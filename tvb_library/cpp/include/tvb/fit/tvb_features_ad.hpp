#pragma once
/// @file tvb_features_ad.hpp
/// @brief Pure C++17 differentiable data features and trajectory losses
///        (double-precision accumulators).
///
/// Zero Python / nanobind dependencies. Do not include from multi-ISA kernel TUs.
/// Supports inputs of shape `(T, C)` row-major (`x[t * C + c]`): trajectory
/// losses (MSE, smooth L1, Huber, z-score MSE, Pearson, cosine, Hilbert envelope/phase),
/// Tier-1 moments & smooth surrogates, Welch PSD / peak freq / coherence via
/// radix-2 + Bluestein FFT, FC Pearson tril / eigenspectrum, FCD Wasserstein,
/// and Kuramoto synchrony/metastability.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace tvb::fit::feat {
/// @addtogroup tvb_fit
/// @{

// ---------------------------------------------------------------------------
// 1. Arbitrary-Length Complex FFT (Radix-2 Cooley-Tukey + Bluestein)
// ---------------------------------------------------------------------------

namespace detail {

inline size_t next_pow2(size_t n) {
  size_t p = 1u;
  while (p < n) p <<= 1u;
  return p;
}

inline bool nan_safe_less(double a, double b) noexcept {
  const bool na = std::isnan(a);
  const bool nb = std::isnan(b);
  if (na != nb) return nb;  // finite < NaN for strict weak ordering in std::sort
  return a < b;
}

inline size_t checked_mul_sz(size_t a, size_t b, const char *ctx) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error(std::string(ctx) + ": size overflow");
  }
  return a * b;
}

inline size_t checked_pair_count(size_t n, const char *ctx) {
  if (n < 2u) return 0u;
  const size_t a = (n % 2u == 0u) ? (n / 2u) : n;
  const size_t b = (n % 2u == 0u) ? (n - 1u) : ((n - 1u) / 2u);
  return checked_mul_sz(a, b, ctx);
}

inline void fft_radix2_inplace(std::vector<std::complex<double>> &a, bool inverse) {
  const size_t n = a.size();
  if (n <= 1u) return;
  for (size_t i = 1u, j = 0u; i < n; ++i) {
    size_t bit = n >> 1u;
    for (; j & bit; bit >>= 1u) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  constexpr double kPi = 3.1415926535897932384626433832795;
  for (size_t len = 2u; len <= n; len <<= 1u) {
    const double ang = (inverse ? 2.0 : -2.0) * kPi / static_cast<double>(len);
    const std::complex<double> wlen(std::cos(ang), std::sin(ang));
    const size_t half = len >> 1u;
    for (size_t i = 0u; i < n; i += len) {
      std::complex<double> w(1.0, 0.0);
      for (size_t j = 0u; j < half; ++j) {
        const std::complex<double> u = a[i + j];
        const std::complex<double> v = a[i + j + half] * w;
        a[i + j] = u + v;
        a[i + j + half] = u - v;
        w *= wlen;
      }
    }
  }
  if (inverse) {
    const double inv_n = 1.0 / static_cast<double>(n);
    for (auto &z : a) z *= inv_n;
  }
}

inline void fft_c2c(const std::vector<std::complex<double>> &in,
                    std::vector<std::complex<double>> &out, bool inverse) {
  const size_t n = in.size();
  if (n == 0u) {
    out.clear();
    return;
  }
  if ((n & (n - 1u)) == 0u) {
    out = in;
    fft_radix2_inplace(out, inverse);
    return;
  }
  // Bluestein chirp-z transform for arbitrary N
  const size_t m = next_pow2(2u * n - 1u);
  constexpr double kPi = 3.1415926535897932384626433832795;
  const double sign = inverse ? 1.0 : -1.0;

  std::vector<std::complex<double>> chirp(n);
  std::vector<std::complex<double>> a(m, {0.0, 0.0});
  std::vector<std::complex<double>> b(m, {0.0, 0.0});

  for (size_t k = 0u; k < n; ++k) {
    const double k2_mod =
        static_cast<double>((static_cast<uint64_t>(k) * k) % (2ull * n));
    const double ang = sign * kPi * k2_mod / static_cast<double>(n);
    chirp[k] = std::complex<double>(std::cos(ang), std::sin(ang));
    a[k] = in[k] * chirp[k];
    b[k] = std::conj(chirp[k]);
    if (k > 0u) b[m - k] = std::conj(chirp[k]);
  }
  fft_radix2_inplace(a, false);
  fft_radix2_inplace(b, false);
  for (size_t i = 0u; i < m; ++i) a[i] *= b[i];
  fft_radix2_inplace(a, true);

  out.resize(n);
  const double scale = inverse ? (1.0 / static_cast<double>(n)) : 1.0;
  for (size_t k = 0u; k < n; ++k) {
    out[k] = (a[k] * chirp[k]) * scale;
  }
}

// Forward real-input FFT returning first (n/2 + 1) complex bins.
inline void rfft_forward(const double *x, size_t n,
                         std::vector<std::complex<double>> &out) {
  if (n == 0u) {
    out.clear();
    return;
  }
  std::vector<std::complex<double>> cin(n);
  for (size_t i = 0u; i < n; ++i) cin[i] = {x[i], 0.0};
  std::vector<std::complex<double>> full;
  fft_c2c(cin, full, false);
  out.assign(full.begin(), full.begin() + static_cast<ptrdiff_t>(n / 2u + 1u));
}

// Exact adjoint of rfft_forward w.r.t. real input x, given cotangents
// dL/dRe(out[k]) + i * dL/dIm(out[k]) packed in grad_bins (size n/2 + 1).
inline void rfft_backward(const std::complex<double> *grad_bins, size_t n,
                          double *grad_x) {
  if (n == 0u) return;
  std::vector<std::complex<double>> w(n, {0.0, 0.0});
  const size_t n_bins = n / 2u + 1u;
  for (size_t k = 0u; k < n_bins; ++k) {
    w[k] = std::conj(grad_bins[k]);
  }
  std::vector<std::complex<double>> back;
  fft_c2c(w, back, false);
  for (size_t i = 0u; i < n; ++i) grad_x[i] += back[i].real();
}

// Discrete Hilbert analytic signal z = x + i * H(x)
inline void hilbert_forward(const double *x, size_t n,
                            std::vector<std::complex<double>> &z) {
  if (n == 0u) {
    z.clear();
    return;
  }
  std::vector<std::complex<double>> cin(n);
  for (size_t i = 0u; i < n; ++i) cin[i] = {x[i], 0.0};
  std::vector<std::complex<double>> spec;
  fft_c2c(cin, spec, false);
  const size_t half = n / 2u;
  for (size_t k = 1u; k < n; ++k) {
    if (k < half || (k == half && (n % 2u) != 0u)) {
      spec[k] *= 2.0;
    } else if (k > half) {
      spec[k] = {0.0, 0.0};
    }
  }
  fft_c2c(spec, z, true);
}

// Exact adjoint of hilbert_forward: accumulates dL/dx into grad_x given
// grad_z[i] = dL/dRe(z[i]) + i * dL/dIm(z[i]).
inline void hilbert_backward(const std::complex<double> *grad_z, size_t n,
                             double *grad_x) {
  if (n == 0u) return;
  std::vector<std::complex<double>> cin(n);
  for (size_t i = 0u; i < n; ++i) cin[i] = grad_z[i];
  std::vector<std::complex<double>> gz;
  fft_c2c(cin, gz, false);
  const size_t half = n / 2u;
  const double inv_n = 1.0 / static_cast<double>(n);
  std::vector<std::complex<double>> w(n, {0.0, 0.0});
  for (size_t k = 0u; k < n; ++k) {
    double mult = 0.0;
    if (k == 0u || (k == half && (n % 2u) == 0u)) {
      mult = 1.0;
    } else if (k < half || (k == half && (n % 2u) != 0u)) {
      mult = 2.0;
    }
    w[k] = std::conj(gz[k]) * (mult * inv_n);
  }
  std::vector<std::complex<double>> back;
  fft_c2c(w, back, false);
  for (size_t i = 0u; i < n; ++i) grad_x[i] += back[i].real();
}

// Cyclic symmetric Jacobi eigensolver: A is (C x C) row-major symmetric.
// Returns sorted ascending eigenvalues evals (C) and eigenvectors U (C x C,
// column k is eigenvector k: U[i * C + k]).
inline void symmetric_jacobi_eigh(std::vector<double> A, size_t C,
                                  std::vector<double> &evals,
                                  std::vector<double> &U) {
  evals.resize(C);
  U.assign(C * C, 0.0);
  for (size_t i = 0u; i < C; ++i) U[i * C + i] = 1.0;
  if (C == 0u) return;
  if (C == 1u) {
    evals[0] = A[0];
    return;
  }

  const size_t max_sweeps = 64u;
  for (size_t sweep = 0u; sweep < max_sweeps; ++sweep) {
    double off_norm = 0.0;
    for (size_t p = 0u; p < C; ++p) {
      for (size_t q = p + 1u; q < C; ++q) {
        off_norm += std::abs(A[p * C + q]);
      }
    }
    if (off_norm <= 1e-14 * static_cast<double>(C * C)) break;

    for (size_t p = 0u; p < C; ++p) {
      for (size_t q = p + 1u; q < C; ++q) {
        const double apq = A[p * C + q];
        if (std::abs(apq) <= 1e-15) continue;
        const double app = A[p * C + p];
        const double aqq = A[q * C + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t =
            (tau >= 0.0)
                ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        A[p * C + p] = app - t * apq;
        A[q * C + q] = aqq + t * apq;
        A[p * C + q] = 0.0;
        A[q * C + p] = 0.0;
        for (size_t r = 0u; r < C; ++r) {
          if (r == p || r == q) continue;
          const double arp = A[r * C + p];
          const double arq = A[r * C + q];
          const double nrp = c * arp - s * arq;
          const double nrq = s * arp + c * arq;
          A[r * C + p] = A[p * C + r] = nrp;
          A[r * C + q] = A[q * C + r] = nrq;
        }
        for (size_t r = 0u; r < C; ++r) {
          const double urp = U[r * C + p];
          const double urq = U[r * C + q];
          U[r * C + p] = c * urp - s * urq;
          U[r * C + q] = s * urp + c * urq;
        }
      }
    }
  }

  std::vector<size_t> order(C);
  std::iota(order.begin(), order.end(), size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return nan_safe_less(A[a * C + a], A[b * C + b]);
  });
  std::vector<double> U_sorted(C * C);
  for (size_t k = 0u; k < C; ++k) {
    evals[k] = A[order[k] * C + order[k]];
    for (size_t r = 0u; r < C; ++r) U_sorted[r * C + k] = U[r * C + order[k]];
  }
  U.swap(U_sorted);
}

// Compute upper/lower triangle Pearson correlation vector of (T x C) block:
// row i > j (matching np.tril_indices(C, -1)), M = C*(C-1)/2.
inline void pearson_tril(const double *x, size_t T, size_t C, double eps,
                         std::vector<double> &tril, std::vector<double> &mean,
                         std::vector<double> &inv_std_norm) {
  mean.assign(C, 0.0);
  for (size_t t = 0u; t < T; ++t) {
    for (size_t c = 0u; c < C; ++c) mean[c] += x[t * C + c];
  }
  const double inv_T = 1.0 / static_cast<double>(T);
  for (size_t c = 0u; c < C; ++c) mean[c] *= inv_T;

  std::vector<double> ss(C, 0.0);
  for (size_t t = 0u; t < T; ++t) {
    for (size_t c = 0u; c < C; ++c) {
      const double d = x[t * C + c] - mean[c];
      ss[c] += d * d;
    }
  }
  inv_std_norm.resize(C);
  for (size_t c = 0u; c < C; ++c) {
    inv_std_norm[c] = 1.0 / std::sqrt(ss[c] + eps * eps);
  }
  const size_t M = checked_pair_count(C, "pearson_tril");
  tril.assign(M, 0.0);
  size_t idx = 0u;
  for (size_t i = 1u; i < C; ++i) {
    for (size_t j = 0u; j < i; ++j) {
      double dot = 0.0;
      for (size_t t = 0u; t < T; ++t) {
        dot += (x[t * C + i] - mean[i]) * (x[t * C + j] - mean[j]);
      }
      tril[idx++] = dot * inv_std_norm[i] * inv_std_norm[j];
    }
  }
}

inline void pearson_tril_vjp(const double *x, size_t T, size_t C,
                             double /*eps*/,
                             const std::vector<double> &mean,
                             const std::vector<double> &inv_std_norm,
                             const std::vector<double> &tril,
                             const double *grad_tril, double *grad_x) {
  if (C < 2u || T == 0u) return;
  const size_t M = checked_pair_count(C, "pearson_tril_vjp");
  std::vector<double> s_diag(C, 0.0);
  std::vector<double> cross(C * C, 0.0);
  size_t idx = 0u;
  for (size_t i = 1u; i < C; ++i) {
    for (size_t j = 0u; j < i; ++j) {
      const double g = grad_tril[idx];
      const double r = tril[idx];
      ++idx;
      if (g == 0.0) continue;
      const double w = g * inv_std_norm[i] * inv_std_norm[j];
      cross[i * C + j] += w;
      cross[j * C + i] += w;
      s_diag[i] += g * r * inv_std_norm[i] * inv_std_norm[i];
      s_diag[j] += g * r * inv_std_norm[j] * inv_std_norm[j];
    }
  }
  (void)M;
  // dL/dx_ti = sum_j cross[i,j] * dx_tj - s_diag[i] * dx_ti (zero-mean invariant!)
  // Wait: note that sum_t dx_ti == 0 => subtracting mean over t is automatic for linear terms in dx!
  for (size_t t = 0u; t < T; ++t) {
    for (size_t i = 0u; i < C; ++i) {
      double acc = -s_diag[i] * (x[t * C + i] - mean[i]);
      for (size_t j = 0u; j < C; ++j) {
        if (i != j) {
          acc += cross[i * C + j] * (x[t * C + j] - mean[j]);
        }
      }
      grad_x[t * C + i] += acc;
    }
  }
}

}  // namespace detail

// ---------------------------------------------------------------------------
// 2. Trajectory Losses + Exact VJPs
// ---------------------------------------------------------------------------

/// @brief Scalar loss value and input gradient `grad[T * C]` returned by VJP loss kernels.
struct LossVjpResult {
  double loss = 0.0;         ///< Scalar loss value.
  std::vector<double> grad;  ///< Gradient d(loss)/d(y), row-major `(T, C)`.
};

/// @brief Compute mean squared error loss and VJP against `target`.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param target Target trajectory, row-major `(T, C)`.
/// @param T Number of time steps.
/// @param C Number of channels.
/// @param weights Optional per-element non-negative weights `(T, C)`, or `nullptr` for uniform weights.
/// @return Loss value and gradient `d(loss)/d(y)`.
/// @throws std::invalid_argument If `T * C == 0`.
inline LossVjpResult loss_mse_vjp(const double *y, const double *target,
                                  size_t T, size_t C,
                                  const double *weights = nullptr) {
  const size_t n = T * C;
  if (n == 0u) throw std::invalid_argument("loss_mse_vjp: empty input");
  LossVjpResult res;
  res.grad.assign(n, 0.0);
  const double inv_n = 1.0 / static_cast<double>(n);
  double acc = 0.0;
  for (size_t i = 0u; i < n; ++i) {
    const double w = (weights != nullptr) ? weights[i] : 1.0;
    const double d = y[i] - target[i];
    acc += w * d * d;
    res.grad[i] = 2.0 * inv_n * w * d;
  }
  res.loss = acc * inv_n;
  return res;
}

/// @brief Compute smooth L1 (Charbonnier) loss and VJP against `target`.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param target Target trajectory, row-major `(T, C)`.
/// @param T Number of time steps.
/// @param C Number of channels.
/// @param eps Positive finite smoothing scale `sqrt(d^2 + eps^2) - eps`.
/// @return Loss value and gradient `d(loss)/d(y)`.
/// @throws std::invalid_argument If `T * C == 0` or `eps` is not finite and positive.
inline LossVjpResult loss_l1_vjp(const double *y, const double *target,
                                 size_t T, size_t C, double eps = 1e-6) {
  const size_t n = T * C;
  if (n == 0u || !(eps > 0.0 && std::isfinite(eps))) {
    throw std::invalid_argument("loss_l1_vjp: invalid shape or eps");
  }
  LossVjpResult res;
  res.grad.assign(n, 0.0);
  const double inv_n = 1.0 / static_cast<double>(n);
  const double eps2 = eps * eps;
  double acc = 0.0;
  for (size_t i = 0u; i < n; ++i) {
    const double d = y[i] - target[i];
    const double s = std::sqrt(d * d + eps2);
    acc += (s - eps);
    res.grad[i] = inv_n * (d / s);
  }
  res.loss = acc * inv_n;
  return res;
}

/// @brief Compute Huber loss and VJP against `target`.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param target Target trajectory, row-major `(T, C)`.
/// @param T Number of time steps.
/// @param C Number of channels.
/// @param delta Positive finite quadratic-to-linear threshold.
/// @return Loss value and gradient `d(loss)/d(y)` (`NaN` is propagated).
/// @throws std::invalid_argument If `T * C == 0` or `delta` is not finite and positive.
inline LossVjpResult loss_huber_vjp(const double *y, const double *target,
                                    size_t T, size_t C, double delta = 1.0) {
  const size_t n = T * C;
  if (n == 0u || !(delta > 0.0 && std::isfinite(delta))) {
    throw std::invalid_argument("loss_huber_vjp: invalid shape or delta");
  }
  LossVjpResult res;
  res.grad.assign(n, 0.0);
  const double inv_n = 1.0 / static_cast<double>(n);
  double acc = 0.0;
  for (size_t i = 0u; i < n; ++i) {
    const double d = y[i] - target[i];
    if (std::isnan(d)) {
      acc += d;
      res.grad[i] = d;
      continue;
    }
    const double ad = std::abs(d);
    if (ad <= delta) {
      acc += 0.5 * d * d;
      res.grad[i] = inv_n * d;
    } else {
      acc += delta * (ad - 0.5 * delta);
      res.grad[i] = inv_n * delta * ((d >= 0.0) ? 1.0 : -1.0);
    }
  }
  res.loss = acc * inv_n;
  return res;
}

/// @brief Compute per-channel z-scored MSE loss and VJP against `target`.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param target Target trajectory, row-major `(T, C)`.
/// @param T Number of time steps (`>= 2`).
/// @param C Number of channels (`>= 1`).
/// @param eps Positive finite variance stabilizer `sqrt(var + eps^2)`.
/// @return Loss value and gradient `d(loss)/d(y)`.
/// @throws std::invalid_argument If `T < 2`, `C == 0`, or `eps` is invalid.
inline LossVjpResult loss_zscore_mse_vjp(const double *y, const double *target,
                                         size_t T, size_t C,
                                         double eps = 1e-6) {
  if (T < 2u || C == 0u || !(eps > 0.0 && std::isfinite(eps))) {
    throw std::invalid_argument(
        "loss_zscore_mse_vjp: requires T >= 2, C >= 1, finite eps > 0");
  }
  const size_t n = T * C;
  LossVjpResult res;
  res.grad.assign(n, 0.0);
  const double inv_T = 1.0 / static_cast<double>(T);
  const double inv_n = 1.0 / static_cast<double>(n);
  const double eps2 = eps * eps;
  double total_sq = 0.0;

  for (size_t c = 0u; c < C; ++c) {
    double my = 0.0, mt = 0.0;
    for (size_t t = 0u; t < T; ++t) {
      my += y[t * C + c];
      mt += target[t * C + c];
    }
    my *= inv_T;
    mt *= inv_T;

    double vy = 0.0, vt = 0.0;
    for (size_t t = 0u; t < T; ++t) {
      const double dy = y[t * C + c] - my;
      const double dt = target[t * C + c] - mt;
      vy += dy * dy;
      vt += dt * dt;
    }
    const double sy = std::sqrt(vy * inv_T + eps2);
    const double st = std::sqrt(vt * inv_T + eps2);
    const double inv_sy = 1.0 / sy;
    const double inv_st = 1.0 / st;

    // g_z = dL/dz_tc = 2 * inv_n * (z_tc - z_target_tc)
    double sum_gz = 0.0;
    double sum_gz_z = 0.0;
    for (size_t t = 0u; t < T; ++t) {
      const double zy = (y[t * C + c] - my) * inv_sy;
      const double zt = (target[t * C + c] - mt) * inv_st;
      const double d = zy - zt;
      total_sq += d * d;
      const double gz = 2.0 * inv_n * d;
      sum_gz += gz;
      sum_gz_z += gz * zy;
    }
    const double mean_gz = sum_gz * inv_T;
    const double mean_gz_z = sum_gz_z * inv_T;
    for (size_t t = 0u; t < T; ++t) {
      const double zy = (y[t * C + c] - my) * inv_sy;
      const double zt = (target[t * C + c] - mt) * inv_st;
      const double gz = 2.0 * inv_n * (zy - zt);
      res.grad[t * C + c] = (gz - mean_gz - zy * mean_gz_z) * inv_sy;
    }
  }
  res.loss = total_sq * inv_n;
  return res;
}

/// @brief Compute `1 - mean_c corr(y[:, c], target[:, c])` loss and VJP.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param target Target trajectory, row-major `(T, C)`.
/// @param T Number of time steps (`>= 2`).
/// @param C Number of channels (`>= 1`).
/// @param eps Positive finite standard-deviation stabilizer.
/// @return Loss value and gradient `d(loss)/d(y)`.
/// @throws std::invalid_argument If `T < 2`, `C == 0`, or `eps` is invalid.
inline LossVjpResult loss_pearson_corr_vjp(const double *y,
                                           const double *target, size_t T,
                                           size_t C, double eps = 1e-6) {
  if (T < 2u || C == 0u || !(eps > 0.0 && std::isfinite(eps))) {
    throw std::invalid_argument(
        "loss_pearson_corr_vjp: requires T >= 2, C >= 1, finite eps > 0");
  }
  LossVjpResult res;
  res.grad.assign(T * C, 0.0);
  const double inv_T = 1.0 / static_cast<double>(T);
  const double inv_C = 1.0 / static_cast<double>(C);
  const double eps2 = eps * eps;
  double sum_corr = 0.0;

  for (size_t c = 0u; c < C; ++c) {
    double my = 0.0, mt = 0.0;
    for (size_t t = 0u; t < T; ++t) {
      my += y[t * C + c];
      mt += target[t * C + c];
    }
    my *= inv_T;
    mt *= inv_T;
    double vy = 0.0, vt = 0.0, dot = 0.0;
    for (size_t t = 0u; t < T; ++t) {
      const double dy = y[t * C + c] - my;
      const double dt = target[t * C + c] - mt;
      vy += dy * dy;
      vt += dt * dt;
      dot += dy * dt;
    }
    const double sy = std::sqrt(vy + eps2);
    const double st = std::sqrt(vt + eps2);
    const double corr = dot / (sy * st);
    sum_corr += corr;

    const double a = -inv_C / (sy * st);
    const double b = -inv_C * corr / (sy * sy);
    for (size_t t = 0u; t < T; ++t) {
      const double dy = y[t * C + c] - my;
      const double dt = target[t * C + c] - mt;
      res.grad[t * C + c] = a * dt - b * dy;
    }
  }
  res.loss = 1.0 - sum_corr * inv_C;
  return res;
}

/// @brief Compute global cosine distance `1 - cos(y, target)` and VJP.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param target Target trajectory, row-major `(T, C)`.
/// @param T Number of time steps.
/// @param C Number of channels.
/// @param eps Positive finite norm stabilizer.
/// @return Loss value and gradient `d(loss)/d(y)`.
/// @throws std::invalid_argument If `T * C == 0` or `eps` is invalid.
inline LossVjpResult loss_cosine_distance_vjp(const double *y,
                                              const double *target, size_t T,
                                              size_t C, double eps = 1e-8) {
  const size_t n = T * C;
  if (n == 0u || !(eps > 0.0 && std::isfinite(eps))) {
    throw std::invalid_argument("loss_cosine_distance_vjp: invalid shape or eps");
  }
  LossVjpResult res;
  res.grad.assign(n, 0.0);
  double yy = 0.0, tt = 0.0, yt = 0.0;
  for (size_t i = 0u; i < n; ++i) {
    yy += y[i] * y[i];
    tt += target[i] * target[i];
    yt += y[i] * target[i];
  }
  const double ny = std::sqrt(yy + eps * eps);
  const double nt = std::sqrt(tt + eps * eps);
  const double cos_sim = yt / (ny * nt);
  res.loss = 1.0 - cos_sim;
  const double inv_ny_nt = 1.0 / (ny * nt);
  const double inv_ny2 = 1.0 / (ny * ny);
  for (size_t i = 0u; i < n; ++i) {
    res.grad[i] = -(target[i] * inv_ny_nt - cos_sim * y[i] * inv_ny2);
  }
  return res;
}

/// @brief Compute Hilbert analytic envelope and instantaneous-phase loss and VJP.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param target Target trajectory, row-major `(T, C)`.
/// @param T Number of time steps (`>= 2`).
/// @param C Number of channels (`>= 1`).
/// @param w_env Weight on analytic envelope MSE term.
/// @param w_phase Weight on phase difference term.
/// @param eps Positive finite amplitude stabilizer.
/// @return Weighted loss value and gradient `d(loss)/d(y)`.
/// @throws std::invalid_argument If `T < 2`, `C == 0`, or scalar weights/`eps` are invalid.
inline LossVjpResult loss_envelope_phase_vjp(const double *y,
                                             const double *target, size_t T,
                                             size_t C, double w_env = 1.0,
                                             double w_phase = 1.0,
                                             double eps = 1e-6) {
  if (T < 2u || C == 0u || !(eps > 0.0 && std::isfinite(eps)) ||
      !std::isfinite(w_env) || !std::isfinite(w_phase)) {
    throw std::invalid_argument("loss_envelope_phase_vjp: invalid arguments");
  }
  const size_t n = T * C;
  LossVjpResult res;
  res.grad.assign(n, 0.0);
  const double inv_n = 1.0 / static_cast<double>(n);
  const double eps2 = eps * eps;
  double env_acc = 0.0;
  double phase_acc = 0.0;

  std::vector<double> col_y(T), col_t(T), gx(T);
  std::vector<std::complex<double>> zy, zt, gz(T);

  for (size_t c = 0u; c < C; ++c) {
    for (size_t t = 0u; t < T; ++t) {
      col_y[t] = y[t * C + c];
      col_t[t] = target[t * C + c];
    }
    detail::hilbert_forward(col_y.data(), T, zy);
    detail::hilbert_forward(col_t.data(), T, zt);

    for (size_t t = 0u; t < T; ++t) {
      const double uy = zy[t].real(), vy = zy[t].imag();
      const double ut = zt[t].real(), vt = zt[t].imag();
      const double ay = std::sqrt(uy * uy + vy * vy + eps2);
      const double at = std::sqrt(ut * ut + vt * vt + eps2);
      const double de = ay - at;
      env_acc += de * de;

      const double dot = uy * ut + vy * vt;
      const double cosphi = dot / (ay * at);
      phase_acc += (1.0 - cosphi);

      // dL/duy, dL/dvy
      const double d_env_du = w_env * 2.0 * inv_n * de * (uy / ay);
      const double d_env_dv = w_env * 2.0 * inv_n * de * (vy / ay);
      const double d_ph_du =
          w_phase * inv_n *
          (-(ut / (ay * at) - cosphi * uy / (ay * ay)));
      const double d_ph_dv =
          w_phase * inv_n *
          (-(vt / (ay * at) - cosphi * vy / (ay * ay)));
      gz[t] = {d_env_du + d_ph_du, d_env_dv + d_ph_dv};
    }
    std::fill(gx.begin(), gx.end(), 0.0);
    detail::hilbert_backward(gz.data(), T, gx.data());
    for (size_t t = 0u; t < T; ++t) res.grad[t * C + c] = gx[t];
  }
  res.loss = (w_env * env_acc + w_phase * phase_acc) * inv_n;
  return res;
}

// ---------------------------------------------------------------------------
// 3. Tier-1 Moments & Smooth Surrogates
// ---------------------------------------------------------------------------

/// @brief Extracted feature vector and input gradient `grad_input[T * C]`.
struct FeatureVjpResult {
  std::vector<double> features;    ///< Extracted feature values.
  std::vector<double> grad_input;  ///< Gradient d(output)/d(y), row-major `(T, C)`.
};

/// @brief Compute channel-wise temporal moments (`mean, std, skew, kurtosis, log_power`) and VJP.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param T Number of time steps (`>= 1`).
/// @param C Number of channels (`>= 1`).
/// @param grad_feat Optional upstream gradient of shape `(5, C)`, or `nullptr` for forward only.
/// @param eps Positive finite variance/power stabilizer.
/// @return Concatenated `(5, C)` features and input gradient `(T, C)`.
/// @throws std::invalid_argument If `T == 0`, `C == 0`, or `eps` is invalid.
inline FeatureVjpResult temporal_moments_vjp(const double *y, size_t T,
                                               size_t C,
                                               const double *grad_feat = nullptr,
                                               double eps = 1e-6) {
  if (T == 0u || C == 0u || !(eps > 0.0 && std::isfinite(eps))) {
    throw std::invalid_argument("temporal_moments_vjp: invalid arguments");
  }
  FeatureVjpResult res;
  res.features.assign(5u * C, 0.0);
  res.grad_input.assign(T * C, 0.0);
  const double inv_T = 1.0 / static_cast<double>(T);
  const double eps2 = eps * eps;
  std::vector<double> d_d;
  if (grad_feat != nullptr) d_d.resize(T);

  for (size_t c = 0u; c < C; ++c) {
    double mean = 0.0, sq_sum = 0.0;
    for (size_t t = 0u; t < T; ++t) {
      const double v = y[t * C + c];
      mean += v;
      sq_sum += v * v;
    }
    mean *= inv_T;
    const double pwr = sq_sum * inv_T;

    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    for (size_t t = 0u; t < T; ++t) {
      const double d = y[t * C + c] - mean;
      const double d2 = d * d;
      m2 += d2;
      m3 += d2 * d;
      m4 += d2 * d2;
    }
    m2 *= inv_T;
    m3 *= inv_T;
    m4 *= inv_T;

    const double v_reg = m2 + eps2;
    const double sig = std::sqrt(v_reg);
    const double skew = m3 / (v_reg * sig);
    const double kurt = m4 / (v_reg * v_reg) - 3.0;
    const double lpwr = std::log(pwr + eps2);

    res.features[0u * C + c] = mean;
    res.features[1u * C + c] = sig;
    res.features[2u * C + c] = skew;
    res.features[3u * C + c] = kurt;
    res.features[4u * C + c] = lpwr;

    if (grad_feat == nullptr) continue;
    const double g_mean = grad_feat[0u * C + c];
    const double g_sig = grad_feat[1u * C + c];
    const double g_skew = grad_feat[2u * C + c];
    const double g_kurt = grad_feat[3u * C + c];
    const double g_lpwr = grad_feat[4u * C + c];

    const double d_m2 =
        g_sig / (2.0 * sig) +
        g_skew * (-1.5 * m3 / (v_reg * v_reg * sig)) +
        g_kurt * (-2.0 * m4 / (v_reg * v_reg * v_reg));
    const double d_m3 = g_skew / (v_reg * sig);
    const double d_m4 = g_kurt / (v_reg * v_reg);
    const double d_pwr = g_lpwr / (pwr + eps2);

    // Since central moments depend on (y - mean), compute raw d/dd_t then
    // subtract its channel average for d/dmean!
    double sum_dd = 0.0;
    for (size_t t = 0u; t < T; ++t) {
      const double d = y[t * C + c] - mean;
      const double dd =
          inv_T * (2.0 * d_m2 * d + 3.0 * d_m3 * d * d + 4.0 * d_m4 * d * d * d);
      d_d[t] = dd;
      sum_dd += dd;
    }
    const double corr_mean = (g_mean - sum_dd) * inv_T;
    for (size_t t = 0u; t < T; ++t) {
      res.grad_input[t * C + c] =
          corr_mean + d_d[t] + 2.0 * inv_T * d_pwr * y[t * C + c];
    }
  }
  return res;
}

/// @brief Compute smooth surrogate statistics (`soft_min, soft_max, soft_zcr, huber_mad`) and VJP.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param T Number of time steps (`>= 1`).
/// @param C Number of channels (`>= 1`).
/// @param grad_feat Optional upstream gradient of shape `(4, C)`, or `nullptr`.
/// @param temp Positive finite LogSumExp / sigmoid smoothing temperature.
/// @param huber_delta Positive finite Huber MAD threshold.
/// @param eps Positive finite smoothing epsilon.
/// @return Concatenated `(4, C)` features and input gradient `(T, C)`.
/// @throws std::invalid_argument If arguments are out of domain.
inline FeatureVjpResult smooth_surrogates_vjp(
    const double *y, size_t T, size_t C, const double *grad_feat = nullptr,
    double temp = 0.05, double huber_delta = 1.0, double eps = 1e-6) {
  if (T == 0u || C == 0u || !(temp > 0.0 && std::isfinite(temp)) ||
      !(huber_delta > 0.0 && std::isfinite(huber_delta)) ||
      !(eps > 0.0 && std::isfinite(eps))) {
    throw std::invalid_argument("smooth_surrogates_vjp: invalid arguments");
  }
  FeatureVjpResult res;
  res.features.assign(4u * C, 0.0);
  res.grad_input.assign(T * C, 0.0);
  const double inv_T = 1.0 / static_cast<double>(T);
  std::vector<double> col(T);
  std::vector<size_t> order(T);

  for (size_t c = 0u; c < C; ++c) {
    double max_v = y[c];
    double min_v = y[c];
    for (size_t t = 0u; t < T; ++t) {
      const double v = y[t * C + c];
      col[t] = v;
      max_v = std::max(max_v, v);
      min_v = std::min(min_v, v);
    }

    double sum_exp_max = 0.0;
    double sum_exp_min = 0.0;
    for (size_t t = 0u; t < T; ++t) {
      sum_exp_max += std::exp((y[t * C + c] - max_v) / temp);
      sum_exp_min += std::exp(-(y[t * C + c] - min_v) / temp);
    }
    const double s_max = max_v + temp * std::log(sum_exp_max);
    const double s_min = min_v - temp * std::log(sum_exp_min);

    double zcr = 0.0;
    if (T >= 2u) {
      for (size_t t = 0u; t + 1u < T; ++t) {
        const double arg = -(y[t * C + c] * y[(t + 1u) * C + c]) / temp;
        double sig = 0.0;
        if (arg >= 0.0) {
          sig = 1.0 / (1.0 + std::exp(-arg));
        } else {
          const double e = std::exp(arg);
          sig = e / (1.0 + e);
        }
        zcr += sig;
      }
      zcr /= static_cast<double>(T - 1u);
    }

    // Subgradient-safe empirical median & Charbonnier-Huber MAD
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return detail::nan_safe_less(col[a], col[b]);
    });
    const bool even = ((T % 2u) == 0u);
    const size_t med_idx_a = order[(T - 1u) / 2u];
    const size_t med_idx_b = even ? order[T / 2u] : med_idx_a;
    const double med = 0.5 * (col[med_idx_a] + col[med_idx_b]);

    double mad = 0.0;
    const double eps2 = eps * eps;
    for (size_t t = 0u; t < T; ++t) {
      const double d = col[t] - med;
      const double r = std::sqrt(d * d + eps2) - eps;
      if (r <= huber_delta) {
        mad += 0.5 * r * r / huber_delta;
      } else {
        mad += r - 0.5 * huber_delta;
      }
    }
    mad *= inv_T;

    res.features[0u * C + c] = s_min;
    res.features[1u * C + c] = s_max;
    res.features[2u * C + c] = zcr;
    res.features[3u * C + c] = mad;

    if (grad_feat == nullptr) continue;
    const double g_min = grad_feat[0u * C + c];
    const double g_max = grad_feat[1u * C + c];
    const double g_zcr = grad_feat[2u * C + c];
    const double g_mad = grad_feat[3u * C + c];

    for (size_t t = 0u; t < T; ++t) {
      const double w_max = std::exp((y[t * C + c] - max_v) / temp) / sum_exp_max;
      const double w_min = std::exp(-(y[t * C + c] - min_v) / temp) / sum_exp_min;
      res.grad_input[t * C + c] += g_max * w_max + g_min * w_min;
    }
    if (T >= 2u && g_zcr != 0.0) {
      const double inv_tm1 = g_zcr / (temp * static_cast<double>(T - 1u));
      for (size_t t = 0u; t + 1u < T; ++t) {
        const double yt = y[t * C + c];
        const double yn = y[(t + 1u) * C + c];
        const double arg = -(yt * yn) / temp;
        const double sig =
            (arg >= 0.0) ? (1.0 / (1.0 + std::exp(-arg)))
                         : (std::exp(arg) / (1.0 + std::exp(arg)));
        const double ds = sig * (1.0 - sig);
        res.grad_input[t * C + c] += -inv_tm1 * ds * yn;
        res.grad_input[(t + 1u) * C + c] += -inv_tm1 * ds * yt;
      }
    }
    if (g_mad != 0.0) {
      double sum_d_med = 0.0;
      for (size_t t = 0u; t < T; ++t) {
        const double d = col[t] - med;
        const double s = std::sqrt(d * d + eps2);
        const double r = s - eps;
        const double dr_dd = d / s;
        const double dmad_dr = (r <= huber_delta) ? (r / huber_delta) : 1.0;
        const double g_d = g_mad * inv_T * dmad_dr * dr_dd;
        res.grad_input[t * C + c] += g_d;
        sum_d_med -= g_d;
      }
      if (med_idx_a == med_idx_b) {
        res.grad_input[med_idx_a * C + c] += sum_d_med;
      } else {
        res.grad_input[med_idx_a * C + c] += 0.5 * sum_d_med;
        res.grad_input[med_idx_b * C + c] += 0.5 * sum_d_med;
      }
    }
  }
  return res;
}

// ---------------------------------------------------------------------------
// 4. Spectral Features: Welch PSD, Softmax Peak Frequency, Coherence
// ---------------------------------------------------------------------------

/// @brief Welch PSD frequency bins, power values `(n_freqs, C)`, and input gradient `(T, C)`.
struct SpectralResult {
  size_t n_freqs = 0u;             ///< Number of one-sided frequency bins `nperseg / 2 + 1`.
  std::vector<double> freqs;       ///< Frequency bin centers in Hz, length `n_freqs`.
  std::vector<double> psd;         ///< Power spectral density, row-major `(n_freqs, C)`.
  std::vector<double> grad_input;  ///< Gradient d(output)/d(y), row-major `(T, C)`.
};

/// @brief Compute Hann-windowed Welch PSD and reverse-mode input VJP.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param T Number of time steps.
/// @param C Number of channels.
/// @param nperseg Segment length (`1 <= nperseg <= T`).
/// @param noverlap Segment overlap (`< nperseg`).
/// @param fs Positive finite sampling rate in Hz.
/// @param grad_psd Optional upstream gradient `(n_freqs, C)`, or `nullptr`.
/// @return Welch frequencies, PSD, and input gradient `(T, C)`.
/// @throws std::invalid_argument If shape, windowing, or sampling rate is invalid.
inline SpectralResult welch_psd_vjp(const double *y, size_t T, size_t C,
                                    size_t nperseg, size_t noverlap, double fs,
                                    const double *grad_psd = nullptr) {
  if (T == 0u || C == 0u || nperseg == 0u || nperseg > T ||
      noverlap >= nperseg || !(fs > 0.0 && std::isfinite(fs))) {
    throw std::invalid_argument("welch_psd_vjp: invalid window/step/fs");
  }
  const size_t step = nperseg - noverlap;
  const size_t n_seg = (T - nperseg) / step + 1u;
  const size_t n_freqs = nperseg / 2u + 1u;

  std::vector<double> win(nperseg);
  constexpr double kPi = 3.1415926535897932384626433832795;
  double win_sq_sum = 0.0;
  for (size_t n = 0u; n < nperseg; ++n) {
    win[n] = (nperseg > 1u)
                 ? (0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(n) /
                                          static_cast<double>(nperseg))))
                 : 1.0;
    win_sq_sum += win[n] * win[n];
  }
  const double base_norm = 1.0 / (fs * win_sq_sum * static_cast<double>(n_seg));

  SpectralResult res;
  res.n_freqs = n_freqs;
  res.freqs.resize(n_freqs);
  for (size_t f = 0u; f < n_freqs; ++f) {
    res.freqs[f] = static_cast<double>(f) * fs / static_cast<double>(nperseg);
  }
  res.psd.assign(n_freqs * C, 0.0);
  res.grad_input.assign(T * C, 0.0);

  std::vector<double> seg(nperseg), seg_grad(nperseg);
  std::vector<std::complex<double>> spec, gspec(n_freqs);

  for (size_t c = 0u; c < C; ++c) {
    for (size_t s = 0u; s < n_seg; ++s) {
      const size_t t0 = s * step;
      for (size_t n = 0u; n < nperseg; ++n) {
        seg[n] = y[(t0 + n) * C + c] * win[n];
      }
      detail::rfft_forward(seg.data(), nperseg, spec);
      for (size_t f = 0u; f < n_freqs; ++f) {
        const double one_sided =
            (f == 0u || (f + 1u == n_freqs && (nperseg % 2u) == 0u)) ? 1.0 : 2.0;
        const double mag2 =
            spec[f].real() * spec[f].real() + spec[f].imag() * spec[f].imag();
        res.psd[f * C + c] += one_sided * base_norm * mag2;
      }
      if (grad_psd != nullptr) {
        for (size_t f = 0u; f < n_freqs; ++f) {
          const double one_sided =
              (f == 0u || (f + 1u == n_freqs && (nperseg % 2u) == 0u)) ? 1.0
                                                                       : 2.0;
          const double w = grad_psd[f * C + c] * one_sided * base_norm * 2.0;
          gspec[f] = w * spec[f];
        }
        std::fill(seg_grad.begin(), seg_grad.end(), 0.0);
        detail::rfft_backward(gspec.data(), nperseg, seg_grad.data());
        for (size_t n = 0u; n < nperseg; ++n) {
          res.grad_input[(t0 + n) * C + c] += seg_grad[n] * win[n];
        }
      }
    }
  }
  return res;
}

/// @brief Compute softmax-weighted smooth peak frequency per channel and VJP.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param T Number of time steps.
/// @param C Number of channels.
/// @param nperseg Welch segment length.
/// @param noverlap Welch segment overlap.
/// @param fs Positive finite sampling rate in Hz.
/// @param temp Positive finite softmax temperature over PSD bins.
/// @param grad_fpeak Optional upstream gradient of length `C`, or `nullptr`.
/// @return Per-channel peak frequencies `C` and input gradient `(T, C)`.
/// @throws std::invalid_argument If `temp` or Welch parameters are invalid.
inline FeatureVjpResult soft_peak_freq_vjp(const double *y, size_t T, size_t C,
                                           size_t nperseg, size_t noverlap,
                                           double fs, double temp = 1.0,
                                           const double *grad_fpeak = nullptr) {
  if (!(temp > 0.0 && std::isfinite(temp))) {
    throw std::invalid_argument("soft_peak_freq_vjp: finite temp > 0 required");
  }
  const SpectralResult fwd =
      welch_psd_vjp(y, T, C, nperseg, noverlap, fs, nullptr);
  const size_t F = fwd.n_freqs;
  FeatureVjpResult out;
  out.features.assign(C, 0.0);
  std::vector<double> grad_psd(F * C, 0.0);

  for (size_t c = 0u; c < C; ++c) {
    double max_p = fwd.psd[c];
    for (size_t f = 0u; f < F; ++f) {
      max_p = std::max(max_p, fwd.psd[f * C + c]);
    }
    double denom = 0.0;
    double fp = 0.0;
    for (size_t f = 0u; f < F; ++f) {
      const double w = std::exp((fwd.psd[f * C + c] - max_p) / temp);
      denom += w;
      fp += w * fwd.freqs[f];
    }
    fp /= denom;
    out.features[c] = fp;
    if (grad_fpeak != nullptr) {
      const double g = grad_fpeak[c] / temp;
      for (size_t f = 0u; f < F; ++f) {
        const double prob =
            std::exp((fwd.psd[f * C + c] - max_p) / temp) / denom;
        grad_psd[f * C + c] = g * prob * (fwd.freqs[f] - fp);
      }
    }
  }
  if (grad_fpeak != nullptr) {
    out.grad_input = welch_psd_vjp(y, T, C, nperseg, noverlap, fs,
                                   grad_psd.data()).grad_input;
  } else {
    out.grad_input.assign(T * C, 0.0);
  }
  return out;
}

/// @brief Pairwise spectral magnitude-squared coherence `(n_freqs, n_pairs)` and VJP.
struct CoherenceResult {
  size_t n_freqs = 0u;             ///< Number of one-sided frequency bins.
  size_t n_pairs = 0u;             ///< Number of unordered channel pairs `C * (C - 1) / 2`.
  std::vector<double> freqs;       ///< Frequency bin centers in Hz, length `n_freqs`.
  std::vector<double> coherence;   ///< Magnitude-squared coherence, row-major `(n_freqs, n_pairs)`.
  std::vector<double> grad_input;  ///< Gradient d(output)/d(y), row-major `(T, C)`.
};

/// @brief Compute pairwise Welch spectral coherence and reverse-mode VJP.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param T Number of time steps.
/// @param C Number of channels (`>= 2`).
/// @param nperseg Welch segment length (`1 <= nperseg <= T`).
/// @param noverlap Welch segment overlap (`< nperseg`).
/// @param fs Positive finite sampling rate in Hz.
/// @param grad_coh Optional upstream gradient `(n_freqs, n_pairs)`, or `nullptr`.
/// @param eps Positive finite denominator stabilizer.
/// @return Frequencies, pairwise coherence, and input gradient `(T, C)`.
/// @throws std::invalid_argument If parameters are invalid.
/// @throws std::overflow_error If channel pair count overflows `size_t`.
inline CoherenceResult spectral_coherence_vjp(
    const double *y, size_t T, size_t C, size_t nperseg, size_t noverlap,
    double fs, const double *grad_coh = nullptr, double eps = 1e-12) {
  if (T == 0u || C < 2u || nperseg == 0u || nperseg > T ||
      noverlap >= nperseg || !(fs > 0.0 && std::isfinite(fs)) ||
      !(eps > 0.0 && std::isfinite(eps))) {
    throw std::invalid_argument("spectral_coherence_vjp: invalid arguments");
  }
  const size_t step = nperseg - noverlap;
  const size_t n_seg = (T - nperseg) / step + 1u;
  const size_t F = nperseg / 2u + 1u;
  const size_t M = detail::checked_pair_count(C, "spectral_coherence_vjp");

  std::vector<double> win(nperseg);
  constexpr double kPi = 3.1415926535897932384626433832795;
  for (size_t n = 0u; n < nperseg; ++n) {
    win[n] = (nperseg > 1u)
                 ? (0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(n) /
                                          static_cast<double>(nperseg))))
                 : 1.0;
  }

  CoherenceResult res;
  res.n_freqs = F;
  res.n_pairs = M;
  res.freqs.resize(F);
  for (size_t f = 0u; f < F; ++f) {
    res.freqs[f] = static_cast<double>(f) * fs / static_cast<double>(nperseg);
  }
  res.coherence.assign(F * M, 0.0);
  res.grad_input.assign(T * C, 0.0);

  // Cache segment spectra (n_seg * C * F)
  std::vector<std::complex<double>> all_spec(n_seg * C * F);
  std::vector<double> pxx(C * F, 0.0);
  std::vector<double> seg(nperseg);
  std::vector<std::complex<double>> spec;

  for (size_t s = 0u; s < n_seg; ++s) {
    const size_t t0 = s * step;
    for (size_t c = 0u; c < C; ++c) {
      for (size_t n = 0u; n < nperseg; ++n) {
        seg[n] = y[(t0 + n) * C + c] * win[n];
      }
      detail::rfft_forward(seg.data(), nperseg, spec);
      for (size_t f = 0u; f < F; ++f) {
        all_spec[(s * C + c) * F + f] = spec[f];
        pxx[c * F + f] +=
            spec[f].real() * spec[f].real() + spec[f].imag() * spec[f].imag();
      }
    }
  }

  std::vector<std::complex<double>> pxy(M * F, {0.0, 0.0});
  for (size_t s = 0u; s < n_seg; ++s) {
    size_t p = 0u;
    for (size_t i = 1u; i < C; ++i) {
      for (size_t j = 0u; j < i; ++j) {
        for (size_t f = 0u; f < F; ++f) {
          const auto &Xi = all_spec[(s * C + i) * F + f];
          const auto &Xj = all_spec[(s * C + j) * F + f];
          pxy[p * F + f] += Xi * std::conj(Xj);
        }
        ++p;
      }
    }
  }

  const double eps2 = eps * eps;
  std::vector<double> g_pxx(C * F, 0.0);
  std::vector<std::complex<double>> g_pxy(M * F, {0.0, 0.0});
  for (size_t f = 0u; f < F; ++f) {
    size_t p = 0u;
    for (size_t i = 1u; i < C; ++i) {
      for (size_t j = 0u; j < i; ++j) {
        const auto &cxy = pxy[p * F + f];
        const double num = cxy.real() * cxy.real() + cxy.imag() * cxy.imag();
        const double pi_reg = pxx[i * F + f] + eps2;
        const double pj_reg = pxx[j * F + f] + eps2;
        const double denom = pi_reg * pj_reg;
        const double coh = num / denom;
        res.coherence[f * M + p] = coh;
        if (grad_coh != nullptr) {
          const double g = grad_coh[f * M + p];
          g_pxy[p * F + f] = (2.0 * g / denom) * cxy;
          const double gd = -g * coh / denom;
          g_pxx[i * F + f] += gd * pj_reg;
          g_pxx[j * F + f] += gd * pi_reg;
        }
        ++p;
      }
    }
  }

  if (grad_coh != nullptr) {
    std::vector<std::complex<double>> g_spec(C * F);
    std::vector<double> seg_grad(nperseg);
    for (size_t s = 0u; s < n_seg; ++s) {
      const size_t t0 = s * step;
      for (size_t c = 0u; c < C; ++c) {
        for (size_t f = 0u; f < F; ++f) {
          g_spec[c * F + f] =
              (2.0 * g_pxx[c * F + f]) * all_spec[(s * C + c) * F + f];
        }
      }
      size_t p = 0u;
      for (size_t i = 1u; i < C; ++i) {
        for (size_t j = 0u; j < i; ++j) {
          for (size_t f = 0u; f < F; ++f) {
            const auto &Xi = all_spec[(s * C + i) * F + f];
            const auto &Xj = all_spec[(s * C + j) * F + f];
            const auto &gp = g_pxy[p * F + f];
            // Pxy = Xi * conj(Xj): dRe(conj(gp) * Xi * conj(Xj))
            g_spec[i * F + f] += gp * Xj;
            g_spec[j * F + f] += std::conj(gp) * Xi;
          }
          ++p;
        }
      }
      for (size_t c = 0u; c < C; ++c) {
        std::fill(seg_grad.begin(), seg_grad.end(), 0.0);
        detail::rfft_backward(g_spec.data() + c * F, nperseg, seg_grad.data());
        for (size_t n = 0u; n < nperseg; ++n) {
          res.grad_input[(t0 + n) * C + c] += seg_grad[n] * win[n];
        }
      }
    }
  }
  return res;
}

// ---------------------------------------------------------------------------
// 5. Functional Connectivity (Pearson / Fisher-z tril) & Eigenspectrum
// ---------------------------------------------------------------------------

/// @brief Compute strict lower-triangular Pearson FC vector (with optional shrinkage and Fisher-z) and VJP.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param T Number of time steps (`>= 2`).
/// @param C Number of channels (`>= 2`).
/// @param grad_fc Optional upstream gradient of length `C * (C - 1) / 2`, or `nullptr`.
/// @param fisher_z If true, apply clamped `atanh` transform.
/// @param shrinkage Off-diagonal shrinkage in `[0, 1)`.
/// @param eps Positive finite variance stabilizer.
/// @return Strict lower-triangular FC features and input gradient `(T, C)`.
/// @throws std::invalid_argument If shapes, `shrinkage`, or `eps` are invalid.
/// @throws std::overflow_error If pair count overflows `size_t`.
inline FeatureVjpResult fc_corrcoef_tril_vjp(
    const double *y, size_t T, size_t C, const double *grad_fc = nullptr,
    bool fisher_z = false, double shrinkage = 0.0, double eps = 1e-6) {
  if (T < 2u || C < 2u || !std::isfinite(shrinkage) || shrinkage < 0.0 ||
      shrinkage >= 1.0 || !(eps > 0.0 && std::isfinite(eps))) {
    throw std::invalid_argument("fc_corrcoef_tril_vjp: invalid arguments");
  }
  std::vector<double> r_tril, mean, inv_sn;
  detail::pearson_tril(y, T, C, eps, r_tril, mean, inv_sn);
  const size_t M = r_tril.size();
  FeatureVjpResult res;
  res.features.resize(M);
  res.grad_input.assign(T * C, 0.0);

  const double scale = 1.0 - shrinkage;
  std::vector<double> grad_r(M, 0.0);
  for (size_t k = 0u; k < M; ++k) {
    const double raw_rs = scale * r_tril[k];
    if (fisher_z) {
      const double rs = std::clamp(raw_rs, -0.999999, 0.999999);
      res.features[k] = std::atanh(rs);
      if (grad_fc != nullptr) {
        grad_r[k] = (std::abs(raw_rs) < 0.999999)
                        ? (grad_fc[k] * scale / (1.0 - rs * rs))
                        : 0.0;
      }
    } else {
      res.features[k] = raw_rs;
      if (grad_fc != nullptr) grad_r[k] = grad_fc[k] * scale;
    }
  }
  if (grad_fc != nullptr) {
    detail::pearson_tril_vjp(y, T, C, eps, mean, inv_sn, r_tril, grad_r.data(),
                             res.grad_input.data());
  }
  return res;
}

/// @brief Compute symmetric FC correlation matrix eigenspectrum (ascending eigenvalues) and VJP.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param T Number of time steps (`>= 2`).
/// @param C Number of channels (`>= 2`).
/// @param grad_evals Optional upstream gradient of length `C`, or `nullptr`.
/// @param eps Positive finite variance stabilizer.
/// @return Sorted eigenvalues of length `C` and input gradient `(T, C)`.
/// @throws std::invalid_argument If `T < 2`, `C < 2`, or `eps` is invalid.
/// @throws std::overflow_error If pair count overflows `size_t`.
inline FeatureVjpResult fc_eigenspectrum_vjp(
    const double *y, size_t T, size_t C, const double *grad_evals = nullptr,
    double eps = 1e-6) {
  if (T < 2u || C < 2u || !(eps > 0.0 && std::isfinite(eps))) {
    throw std::invalid_argument(
        "fc_eigenspectrum_vjp: requires T>=2, C>=2, finite eps > 0");
  }
  std::vector<double> r_tril, mean, inv_sn;
  detail::pearson_tril(y, T, C, eps, r_tril, mean, inv_sn);
  std::vector<double> A(C * C, 0.0);
  for (size_t i = 0u; i < C; ++i) A[i * C + i] = 1.0;
  size_t idx = 0u;
  for (size_t i = 1u; i < C; ++i) {
    for (size_t j = 0u; j < i; ++j) {
      A[i * C + j] = A[j * C + i] = r_tril[idx++];
    }
  }
  std::vector<double> evals, U;
  detail::symmetric_jacobi_eigh(A, C, evals, U);

  FeatureVjpResult res;
  res.features = std::move(evals);
  res.grad_input.assign(T * C, 0.0);
  if (grad_evals != nullptr) {
    // d(sum_k g_k * lambda_k)/dA_ij = sum_k g_k * U_ik * U_jk; for tril i>j factor is 2!
    const size_t M = detail::checked_pair_count(C, "fc_eigenspectrum_vjp");
    std::vector<double> grad_r(M, 0.0);
    idx = 0u;
    for (size_t i = 1u; i < C; ++i) {
      for (size_t j = 0u; j < i; ++j) {
        double gij = 0.0;
        for (size_t k = 0u; k < C; ++k) {
          gij += grad_evals[k] * U[i * C + k] * U[j * C + k];
        }
        grad_r[idx++] = 2.0 * gij;
      }
    }
    detail::pearson_tril_vjp(y, T, C, eps, mean, inv_sn, r_tril, grad_r.data(),
                             res.grad_input.data());
  }
  return res;
}

// ---------------------------------------------------------------------------
// 6. Dynamic FC (FCD) & Exact 1D Sorted Wasserstein-p Loss + VJP
// ---------------------------------------------------------------------------

namespace detail {

struct FcdForwardCache {
  size_t W = 0u;
  size_t M = 0u;
  size_t N_fcd = 0u;
  std::vector<double> w_tril;
  std::vector<double> w_mean;
  std::vector<double> w_inv_sn;
  std::vector<double> F_tr;
  std::vector<double> fcd_vals;
  std::vector<double> fcd_mean;
  std::vector<double> fcd_inv_sn;
};

inline FcdForwardCache fcd_compute_forward(const double *y, size_t T, size_t C,
                                           size_t window_len,
                                           size_t window_step, double eps,
                                           const char *ctx) {
  if (y == nullptr || C < 3u || window_len < 2u || window_step == 0u ||
      window_len > T || !(eps > 0.0 && std::isfinite(eps))) {
    throw std::invalid_argument(
        std::string(ctx) + ": invalid arguments (requires C >= 3 and 2 <= window_len <= T)");
  }
  const size_t W = (T - window_len) / window_step + 1u;
  if (W < 2u) {
    throw std::invalid_argument(std::string(ctx) + ": need >= 2 windows");
  }
  const size_t M = checked_pair_count(C, ctx);
  const size_t N_fcd = checked_pair_count(W, ctx);
  const size_t WM = checked_mul_sz(W, M, ctx);
  const size_t WC = checked_mul_sz(W, C, ctx);
  (void)checked_mul_sz(T, C, ctx);

  FcdForwardCache cache;
  cache.W = W;
  cache.M = M;
  cache.N_fcd = N_fcd;
  cache.w_tril.resize(WM);
  cache.w_mean.resize(WC);
  cache.w_inv_sn.resize(WC);

  std::vector<double> m_tmp, i_tmp, r_tmp;
  for (size_t w = 0u; w < W; ++w) {
    const double *yw = y + (w * window_step) * C;
    pearson_tril(yw, window_len, C, eps, r_tmp, m_tmp, i_tmp);
    std::copy_n(r_tmp.data(), M, cache.w_tril.data() + w * M);
    std::copy_n(m_tmp.data(), C, cache.w_mean.data() + w * C);
    std::copy_n(i_tmp.data(), C, cache.w_inv_sn.data() + w * C);
  }

  // Build transpose view F[m * W + w] so pearson_tril(F, M, W) computes FCD directly.
  cache.F_tr.resize(WM);
  for (size_t w = 0u; w < W; ++w) {
    for (size_t m = 0u; m < M; ++m) {
      cache.F_tr[m * W + w] = cache.w_tril[w * M + m];
    }
  }
  pearson_tril(cache.F_tr.data(), M, W, eps, cache.fcd_vals, cache.fcd_mean,
               cache.fcd_inv_sn);
  return cache;
}

inline void fcd_compute_backward(const double *y, size_t C, size_t window_len,
                                 size_t window_step, double eps,
                                 const FcdForwardCache &cache,
                                 const double *grad_fcd, double *grad_y) {
  const size_t W = cache.W;
  const size_t M = cache.M;
  const size_t WM = checked_mul_sz(W, M, "fcd_compute_backward");
  (void)checked_mul_sz(W, C, "fcd_compute_backward");
  std::vector<double> grad_F_tr(WM, 0.0);
  pearson_tril_vjp(cache.F_tr.data(), M, W, eps, cache.fcd_mean,
                   cache.fcd_inv_sn, cache.fcd_vals, grad_fcd,
                   grad_F_tr.data());

  std::vector<double> r_tmp(M), m_tmp(C), i_tmp(C), gw(M);
  for (size_t w = 0u; w < W; ++w) {
    std::copy_n(cache.w_tril.data() + w * M, M, r_tmp.data());
    std::copy_n(cache.w_mean.data() + w * C, C, m_tmp.data());
    std::copy_n(cache.w_inv_sn.data() + w * C, C, i_tmp.data());
    for (size_t m = 0u; m < M; ++m) gw[m] = grad_F_tr[m * W + w];
    const double *yw = y + (w * window_step) * C;
    double *gyw = grad_y + (w * window_step) * C;
    pearson_tril_vjp(yw, window_len, C, eps, m_tmp, i_tmp, r_tmp, gw.data(),
                     gyw);
  }
}

}  // namespace detail

/// @brief Extract sorted off-diagonal (lower-triangular) FCD values for 1D Wasserstein loss.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param T Number of time steps.
/// @param C Number of channels (`>= 2`).
/// @param window_len Sliding-window length in samples (`>= 2`).
/// @param window_step Sliding-window stride in samples (`>= 1`).
/// @param eps Positive finite correlation stabilizer.
/// @return Sorted strict lower-triangular FCD correlations.
/// @throws std::invalid_argument If windowing or shape parameters are invalid.
inline std::vector<double> fcd_wasserstein_extract(const double *y, size_t T,
                                                   size_t C, size_t window_len,
                                                   size_t window_step,
                                                   double eps = 1e-6) {
  detail::FcdForwardCache cache = detail::fcd_compute_forward(
      y, T, C, window_len, window_step, eps, "fcd_wasserstein_extract");
  std::vector<double> sorted_fcd = std::move(cache.fcd_vals);
  std::stable_sort(sorted_fcd.begin(), sorted_fcd.end(), detail::nan_safe_less);
  return sorted_fcd;
}

/// @brief Compute sorted 1D Wasserstein-p loss between predicted and target FCD distributions and VJP.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param T Number of time steps.
/// @param C Number of channels (`>= 2`).
/// @param window_len Sliding-window length in samples (`>= 2`).
/// @param window_step Sliding-window stride in samples (`>= 1`).
/// @param target_fcd Target FCD distribution samples (length `target_len`).
/// @param target_len Number of finite samples in `target_fcd` (`>= 1`).
/// @param p_order Wasserstein order (`1` for smooth L1, `2` for squared L2).
/// @param eps Positive finite stabilizer.
/// @return Wasserstein loss value and input gradient `(T, C)`.
/// @throws std::invalid_argument If target distribution, `p_order`, or windowing parameters are invalid.
inline LossVjpResult fcd_wasserstein_loss_vjp(
    const double *y, size_t T, size_t C, size_t window_len, size_t window_step,
    const double *target_fcd, size_t target_len, int p_order = 2,
    double eps = 1e-6) {
  if (target_len == 0u || target_fcd == nullptr ||
      (p_order != 1 && p_order != 2)) {
    throw std::invalid_argument(
        "fcd_wasserstein_loss_vjp: invalid target_fcd or p_order");
  }
  for (size_t i = 0u; i < target_len; ++i) {
    if (!std::isfinite(target_fcd[i])) {
      throw std::invalid_argument(
          "fcd_wasserstein_loss_vjp: target_fcd contains non-finite value");
    }
  }
  const detail::FcdForwardCache cache = detail::fcd_compute_forward(
      y, T, C, window_len, window_step, eps, "fcd_wasserstein_loss_vjp");
  const size_t N_fcd = cache.N_fcd;

  // Sort predicted FCD values and sorted target distribution (quantile-resampled if needed)
  std::vector<size_t> order_pred(N_fcd);
  std::iota(order_pred.begin(), order_pred.end(), size_t{0});
  std::stable_sort(order_pred.begin(), order_pred.end(),
                   [&](size_t a, size_t b) {
                     return detail::nan_safe_less(cache.fcd_vals[a],
                                                  cache.fcd_vals[b]);
                   });
  std::vector<double> tgt_sorted(target_fcd, target_fcd + target_len);
  std::stable_sort(tgt_sorted.begin(), tgt_sorted.end(), detail::nan_safe_less);

  std::vector<double> tgt_q(N_fcd);
  if (target_len == N_fcd) {
    tgt_q = std::move(tgt_sorted);
  } else if (target_len == 1u) {
    std::fill(tgt_q.begin(), tgt_q.end(), tgt_sorted[0]);
  } else {
    for (size_t k = 0u; k < N_fcd; ++k) {
      const double u =
          (static_cast<double>(k) + 0.5) / static_cast<double>(N_fcd);
      const double pos =
          std::clamp(u * static_cast<double>(target_len) - 0.5, 0.0,
                     static_cast<double>(target_len - 1u));
      const size_t lo = static_cast<size_t>(std::floor(pos));
      const size_t hi = std::min(lo + 1u, target_len - 1u);
      const double frac = pos - static_cast<double>(lo);
      tgt_q[k] = (1.0 - frac) * tgt_sorted[lo] + frac * tgt_sorted[hi];
    }
  }

  LossVjpResult res;
  res.grad.assign(T * C, 0.0);
  const double inv_N = 1.0 / static_cast<double>(N_fcd);
  const double eps2 = eps * eps;
  std::vector<double> grad_fcd(N_fcd, 0.0);
  double acc = 0.0;
  for (size_t k = 0u; k < N_fcd; ++k) {
    const size_t p_idx = order_pred[k];
    const double d = cache.fcd_vals[p_idx] - tgt_q[k];
    if (p_order == 2) {
      acc += d * d;
      grad_fcd[p_idx] = 2.0 * inv_N * d;
    } else {
      const double s = std::sqrt(d * d + eps2);
      acc += (s - eps);
      grad_fcd[p_idx] = inv_N * (d / s);
    }
  }
  res.loss = acc * inv_N;

  detail::fcd_compute_backward(y, C, window_len, window_step, eps, cache,
                               grad_fcd.data(), res.grad.data());
  return res;
}

// ---------------------------------------------------------------------------
// 7. Kuramoto Synchrony (mean R) & Proxy Metastability (std R) + VJP
// ---------------------------------------------------------------------------

/// @brief Compute Kuramoto mean synchrony `mean(R)` and metastability `std(R)` and VJP.
/// @param y Input trajectory, row-major `(T, C)`.
/// @param T Number of time steps (`>= 2`).
/// @param C Number of channels (`>= 1`).
/// @param grad_mean_r Upstream gradient wrt `mean(R)`.
/// @param grad_std_r Upstream gradient wrt `std(R)`.
/// @param eps Positive finite analytic-amplitude stabilizer.
/// @return Two-element feature vector `[mean(R), std(R)]` and input gradient `(T, C)`.
/// @throws std::invalid_argument If `T < 2`, `C == 0`, `eps`, or upstream gradients are invalid.
inline FeatureVjpResult kuramoto_sync_vjp(const double *y, size_t T, size_t C,
                                            double grad_mean_r = 0.0,
                                            double grad_std_r = 0.0,
                                            double eps = 1e-6) {
  if (T < 2u || C == 0u || !(eps > 0.0 && std::isfinite(eps)) ||
      !std::isfinite(grad_mean_r) || !std::isfinite(grad_std_r)) {
    throw std::invalid_argument(
        "kuramoto_sync_vjp: requires T >= 2, C >= 1, finite eps > 0");
  }
  const double inv_C = 1.0 / static_cast<double>(C);
  const double inv_T = 1.0 / static_cast<double>(T);
  const double eps2 = eps * eps;

  std::vector<std::complex<double>> z_all(T * C);
  std::vector<double> inv_amp(T * C);
  std::vector<double> re_bar(T, 0.0), im_bar(T, 0.0);

  std::vector<double> col(T);
  std::vector<std::complex<double>> zc;
  for (size_t c = 0u; c < C; ++c) {
    double mean_c = 0.0;
    for (size_t t = 0u; t < T; ++t) mean_c += y[t * C + c];
    mean_c *= inv_T;
    for (size_t t = 0u; t < T; ++t) col[t] = y[t * C + c] - mean_c;
    detail::hilbert_forward(col.data(), T, zc);
    for (size_t t = 0u; t < T; ++t) {
      z_all[t * C + c] = zc[t];
      const double u = zc[t].real(), v = zc[t].imag();
      const double ia = 1.0 / std::sqrt(u * u + v * v + eps2);
      inv_amp[t * C + c] = ia;
      re_bar[t] += u * ia * inv_C;
      im_bar[t] += v * ia * inv_C;
    }
  }

  std::vector<double> R(T);
  double mean_R = 0.0;
  for (size_t t = 0u; t < T; ++t) {
    R[t] = std::sqrt(re_bar[t] * re_bar[t] + im_bar[t] * im_bar[t] + eps2);
    mean_R += R[t];
  }
  mean_R *= inv_T;
  double var_R = 0.0;
  for (size_t t = 0u; t < T; ++t) {
    const double d = R[t] - mean_R;
    var_R += d * d;
  }
  const double std_R = std::sqrt(var_R * inv_T + eps2);

  FeatureVjpResult res;
  res.features = {mean_R, std_R};
  res.grad_input.assign(T * C, 0.0);
  if (grad_mean_r == 0.0 && grad_std_r == 0.0) return res;

  std::vector<double> g_R(T, 0.0);
  for (size_t t = 0u; t < T; ++t) {
    g_R[t] = inv_T * (grad_mean_r + grad_std_r * (R[t] - mean_R) / std_R);
  }

  std::vector<std::complex<double>> gz(T);
  std::vector<double> gx(T);
  for (size_t c = 0u; c < C; ++c) {
    for (size_t t = 0u; t < T; ++t) {
      const double gr_t = g_R[t];
      const double g_re = gr_t * (re_bar[t] / R[t]) * inv_C;
      const double g_im = gr_t * (im_bar[t] / R[t]) * inv_C;
      const double u = z_all[t * C + c].real();
      const double v = z_all[t * C + c].imag();
      const double ia = inv_amp[t * C + c];
      const double ia3 = ia * ia * ia;
      const double gu = g_re * (ia - u * u * ia3) - g_im * (u * v * ia3);
      const double gv = g_im * (ia - v * v * ia3) - g_re * (u * v * ia3);
      gz[t] = {gu, gv};
    }
    std::fill(gx.begin(), gx.end(), 0.0);
    detail::hilbert_backward(gz.data(), T, gx.data());
    double mean_gx = 0.0;
    for (size_t t = 0u; t < T; ++t) mean_gx += gx[t];
    mean_gx *= inv_T;
    for (size_t t = 0u; t < T; ++t) res.grad_input[t * C + c] = gx[t] - mean_gx;
  }
  return res;
}

/// @}
}  // namespace tvb::fit::feat
