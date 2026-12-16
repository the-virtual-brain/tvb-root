#pragma once
// Pure C++17 cache-blocked SIMD-friendly linear algebra, LayerNorm, and Adam
// optimizer primitives for TVB CDE & Inference.
//
// Zero external dependencies (no BLAS, OpenMP runtime, PyTorch, or Boost);
// compiles cleanly with GCC, Clang, AppleClang, MSVC, and Emscripten wasm32
// under -O2/-O3 -ffp-contract=off.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace tvb {
namespace cde {
namespace linalg {

namespace detail {

template <typename T>
inline void init_c_tile(int i0, int i1, int j0, int j1, T beta,
                        const T *bias, T *C, int ldc) {
  if (beta == T(0)) {
    if (bias == nullptr) {
      for (int i = i0; i < i1; ++i) {
        T *c_row = C + static_cast<size_t>(i) * ldc + j0;
        const int len = j1 - j0;
        #pragma omp simd
        for (int jj = 0; jj < len; ++jj) {
          c_row[jj] = T(0);
        }
      }
    } else {
      const T *b_ptr = bias + j0;
      const int len = j1 - j0;
      for (int i = i0; i < i1; ++i) {
        T *c_row = C + static_cast<size_t>(i) * ldc + j0;
        #pragma omp simd
        for (int jj = 0; jj < len; ++jj) {
          c_row[jj] = b_ptr[jj];
        }
      }
    }
  } else {
    const int len = j1 - j0;
    if (bias == nullptr) {
      for (int i = i0; i < i1; ++i) {
        T *c_row = C + static_cast<size_t>(i) * ldc + j0;
        #pragma omp simd
        for (int jj = 0; jj < len; ++jj) {
          c_row[jj] *= beta;
        }
      }
    } else {
      const T *b_ptr = bias + j0;
      for (int i = i0; i < i1; ++i) {
        T *c_row = C + static_cast<size_t>(i) * ldc + j0;
        #pragma omp simd
        for (int jj = 0; jj < len; ++jj) {
          c_row[jj] = beta * c_row[jj] + b_ptr[jj];
        }
      }
    }
  }
}

}  // namespace detail

// C[M, N] = alpha * A[M, K] * B[K, N] + beta * C[M, N] (+ optional bias[N])
template <typename T>
inline void gemm_nn(int M, int N, int K, const T *A, int lda, const T *B,
                    int ldb, T *C, int ldc, T alpha = T(1), T beta = T(0),
                    const T *bias = nullptr) {
  if (M <= 0 || N <= 0) return;
  constexpr int kBM = 32;
  constexpr int kBN = 64;
  constexpr int kBK = 64;

  for (int i0 = 0; i0 < M; i0 += kBM) {
    const int i1 = std::min(M, i0 + kBM);
    for (int j0 = 0; j0 < N; j0 += kBN) {
      const int j1 = std::min(N, j0 + kBN);
      const int jlen = j1 - j0;
      detail::init_c_tile(i0, i1, j0, j1, beta, bias, C, ldc);
      if (K <= 0 || alpha == T(0)) continue;

      for (int k0 = 0; k0 < K; k0 += kBK) {
        const int k1 = std::min(K, k0 + kBK);
        int i = i0;
        for (; i + 3 < i1; i += 4) {
          const T *a0 = A + static_cast<size_t>(i + 0) * lda;
          const T *a1 = A + static_cast<size_t>(i + 1) * lda;
          const T *a2 = A + static_cast<size_t>(i + 2) * lda;
          const T *a3 = A + static_cast<size_t>(i + 3) * lda;
          T *c0 = C + static_cast<size_t>(i + 0) * ldc + j0;
          T *c1 = C + static_cast<size_t>(i + 1) * ldc + j0;
          T *c2 = C + static_cast<size_t>(i + 2) * ldc + j0;
          T *c3 = C + static_cast<size_t>(i + 3) * ldc + j0;
          for (int k = k0; k < k1; ++k) {
            const T s0 = alpha * a0[k];
            const T s1 = alpha * a1[k];
            const T s2 = alpha * a2[k];
            const T s3 = alpha * a3[k];
            const T *b_row = B + static_cast<size_t>(k) * ldb + j0;
            #pragma omp simd
            for (int jj = 0; jj < jlen; ++jj) {
              const T bv = b_row[jj];
              c0[jj] += s0 * bv;
              c1[jj] += s1 * bv;
              c2[jj] += s2 * bv;
              c3[jj] += s3 * bv;
            }
          }
        }
        for (; i < i1; ++i) {
          const T *a_row = A + static_cast<size_t>(i) * lda;
          T *c_row = C + static_cast<size_t>(i) * ldc + j0;
          for (int k = k0; k < k1; ++k) {
            const T aik = alpha * a_row[k];
            const T *b_row = B + static_cast<size_t>(k) * ldb + j0;
            #pragma omp simd
            for (int jj = 0; jj < jlen; ++jj) {
              c_row[jj] += aik * b_row[jj];
            }
          }
        }
      }
    }
  }
}

template <typename T>
inline void gemm_nn(int M, int N, int K, const T *A, const T *B, T *C,
                    const T *bias = nullptr, T alpha = T(1), T beta = T(0)) {
  gemm_nn<T>(M, N, K, A, K, B, N, C, N, alpha, beta, bias);
}

// C[M, N] = alpha * A^T[M, K] * B[K, N] + beta * C[M, N] (+ optional bias[N])
// where A is [K, M] row-major (stride lda >= M).
template <typename T>
inline void gemm_tn(int M, int N, int K, const T *A, int lda, const T *B,
                    int ldb, T *C, int ldc, T alpha = T(1), T beta = T(0),
                    const T *bias = nullptr) {
  if (M <= 0 || N <= 0) return;
  constexpr int kBM = 32;
  constexpr int kBN = 64;
  constexpr int kBK = 64;

  for (int i0 = 0; i0 < M; i0 += kBM) {
    const int i1 = std::min(M, i0 + kBM);
    for (int j0 = 0; j0 < N; j0 += kBN) {
      const int j1 = std::min(N, j0 + kBN);
      const int jlen = j1 - j0;
      detail::init_c_tile(i0, i1, j0, j1, beta, bias, C, ldc);
      if (K <= 0 || alpha == T(0)) continue;

      for (int k0 = 0; k0 < K; k0 += kBK) {
        const int k1 = std::min(K, k0 + kBK);
        for (int k = k0; k < k1; ++k) {
          const T *a_row = A + static_cast<size_t>(k) * lda;
          const T *b_row = B + static_cast<size_t>(k) * ldb + j0;
          for (int i = i0; i < i1; ++i) {
            const T aki = alpha * a_row[i];
            T *c_row = C + static_cast<size_t>(i) * ldc + j0;
            #pragma omp simd
            for (int jj = 0; jj < jlen; ++jj) {
              c_row[jj] += aki * b_row[jj];
            }
          }
        }
      }
    }
  }
}

template <typename T>
inline void gemm_tn(int M, int N, int K, const T *A, const T *B, T *C,
                    const T *bias = nullptr, T alpha = T(1), T beta = T(0)) {
  gemm_tn<T>(M, N, K, A, M, B, N, C, N, alpha, beta, bias);
}

// C[M, N] = alpha * A[M, K] * B^T[K, N] + beta * C[M, N] (+ optional bias[N])
// where B is [N, K] row-major (stride ldb >= K).
template <typename T>
inline void gemm_nt(int M, int N, int K, const T *A, int lda, const T *B,
                    int ldb, T *C, int ldc, T alpha = T(1), T beta = T(0),
                    const T *bias = nullptr) {
  if (M <= 0 || N <= 0) return;
  constexpr int kBM = 32;
  constexpr int kBN = 32;
  constexpr int kBK = 64;
  T bp[kBK * kBN];

  for (int j0 = 0; j0 < N; j0 += kBN) {
    const int j1 = std::min(N, j0 + kBN);
    const int jlen = j1 - j0;
    for (int i0 = 0; i0 < M; i0 += kBM) {
      const int i1 = std::min(M, i0 + kBM);
      detail::init_c_tile(i0, i1, j0, j1, beta, bias, C, ldc);
    }
    if (K <= 0 || alpha == T(0)) continue;

    for (int k0 = 0; k0 < K; k0 += kBK) {
      const int k1 = std::min(K, k0 + kBK);
      const int klen = k1 - k0;
      for (int jj = 0; jj < jlen; ++jj) {
        const T *b_row = B + static_cast<size_t>(j0 + jj) * ldb + k0;
        for (int kk = 0; kk < klen; ++kk) {
          bp[kk * kBN + jj] = b_row[kk];
        }
      }

      for (int i0 = 0; i0 < M; i0 += kBM) {
        const int i1 = std::min(M, i0 + kBM);
        int i = i0;
        for (; i + 3 < i1; i += 4) {
          const T *a0 = A + static_cast<size_t>(i + 0) * lda + k0;
          const T *a1 = A + static_cast<size_t>(i + 1) * lda + k0;
          const T *a2 = A + static_cast<size_t>(i + 2) * lda + k0;
          const T *a3 = A + static_cast<size_t>(i + 3) * lda + k0;
          T *c0 = C + static_cast<size_t>(i + 0) * ldc + j0;
          T *c1 = C + static_cast<size_t>(i + 1) * ldc + j0;
          T *c2 = C + static_cast<size_t>(i + 2) * ldc + j0;
          T *c3 = C + static_cast<size_t>(i + 3) * ldc + j0;
          for (int kk = 0; kk < klen; ++kk) {
            const T s0 = alpha * a0[kk];
            const T s1 = alpha * a1[kk];
            const T s2 = alpha * a2[kk];
            const T s3 = alpha * a3[kk];
            const T *bp_row = bp + kk * kBN;
            #pragma omp simd
            for (int jj = 0; jj < jlen; ++jj) {
              const T bv = bp_row[jj];
              c0[jj] += s0 * bv;
              c1[jj] += s1 * bv;
              c2[jj] += s2 * bv;
              c3[jj] += s3 * bv;
            }
          }
        }
        for (; i < i1; ++i) {
          const T *a_row = A + static_cast<size_t>(i) * lda + k0;
          T *c_row = C + static_cast<size_t>(i) * ldc + j0;
          for (int kk = 0; kk < klen; ++kk) {
            const T aik = alpha * a_row[kk];
            const T *bp_row = bp + kk * kBN;
            #pragma omp simd
            for (int jj = 0; jj < jlen; ++jj) {
              c_row[jj] += aik * bp_row[jj];
            }
          }
        }
      }
    }
  }
}

template <typename T>
inline void gemm_nt(int M, int N, int K, const T *A, const T *B, T *C,
                    const T *bias = nullptr, T alpha = T(1), T beta = T(0)) {
  gemm_nt<T>(M, N, K, A, K, B, K, C, N, alpha, beta, bias);
}

// Backward substitution solving L * x = rhs for D x D upper-triangular L
// in O(D^2). Supports in-place x == rhs.
template <typename T>
inline void trsv_upper(int D, const T *L, int ldl, const T *rhs, T *x) {
  if (D <= 0) return;
  for (int i = D - 1; i >= 0; --i) {
    const T *row = L + static_cast<size_t>(i) * ldl;
    T acc = rhs[i];
    for (int j = i + 1; j < D; ++j) {
      acc -= row[j] * x[j];
    }
    const T diag = row[i];
    if (diag == T(0) || !std::isfinite(diag)) {
      throw std::runtime_error("trsv_upper: singular or non-finite diagonal");
    }
    x[i] = acc / diag;
  }
}

template <typename T>
inline void trsv_upper(int D, const T *L, const T *rhs, T *x) {
  trsv_upper<T>(D, L, D, rhs, x);
}

template <typename T>
inline T logsumexp(const T *x, int n) {
  if (n <= 0) return -std::numeric_limits<T>::infinity();
  T m = x[0];
  if (std::isnan(m)) return m;
  for (int i = 1; i < n; ++i) {
    if (std::isnan(x[i])) return x[i];
    if (x[i] > m) m = x[i];
  }
  if (!std::isfinite(m)) return m;
  double acc = 0.0;
  for (int i = 0; i < n; ++i) {
    acc += std::exp(static_cast<double>(x[i]) - static_cast<double>(m));
  }
  return static_cast<T>(static_cast<double>(m) + std::log(acc));
}

template <typename T>
inline void log_softmax_rows(int N, int K, const T *in, T *out_log_pi,
                             T *out_pi = nullptr) {
  if (N <= 0 || K <= 0) return;
  for (int i = 0; i < N; ++i) {
    const T *row_in = in + static_cast<size_t>(i) * K;
    T *row_lp = out_log_pi + static_cast<size_t>(i) * K;
    T *row_p = (out_pi != nullptr) ? (out_pi + static_cast<size_t>(i) * K) : nullptr;
    const T lse = logsumexp(row_in, K);
    if (!std::isfinite(lse)) {
      if (lse == -std::numeric_limits<T>::infinity()) {
        const T uni_lp = -std::log(static_cast<T>(K));
        const T uni_p = T(1) / static_cast<T>(K);
        for (int k = 0; k < K; ++k) {
          row_lp[k] = uni_lp;
          if (row_p != nullptr) row_p[k] = uni_p;
        }
      } else if (lse == std::numeric_limits<T>::infinity()) {
        int n_inf = 0;
        for (int k = 0; k < K; ++k) {
          if (row_in[k] == lse) ++n_inf;
        }
        const T lp_inf = -std::log(static_cast<T>(std::max(1, n_inf)));
        const T p_inf = T(1) / static_cast<T>(std::max(1, n_inf));
        for (int k = 0; k < K; ++k) {
          const bool is_pinf = (row_in[k] == lse);
          row_lp[k] = is_pinf ? lp_inf : -std::numeric_limits<T>::infinity();
          if (row_p != nullptr) row_p[k] = is_pinf ? p_inf : T(0);
        }
      } else {
        for (int k = 0; k < K; ++k) {
          row_lp[k] = lse;
          if (row_p != nullptr) row_p[k] = lse;
        }
      }
      continue;
    }
    if (row_p != nullptr) {
      for (int k = 0; k < K; ++k) {
        const T lp = row_in[k] - lse;
        row_lp[k] = lp;
        row_p[k] = std::exp(lp);
      }
    } else {
      #pragma omp simd
      for (int k = 0; k < K; ++k) {
        row_lp[k] = row_in[k] - lse;
      }
    }
  }
}

template <typename T>
inline void softmax_rows(int N, int K, const T *in, T *out_pi) {
  if (N <= 0 || K <= 0) return;
  for (int i = 0; i < N; ++i) {
    const T *row_in = in + static_cast<size_t>(i) * K;
    T *row_out = out_pi + static_cast<size_t>(i) * K;
    T m = row_in[0];
    if (!std::isnan(m)) {
      for (int k = 1; k < K; ++k) {
        if (std::isnan(row_in[k])) {
          m = row_in[k];
          break;
        }
        if (row_in[k] > m) m = row_in[k];
      }
    }
    if (std::isnan(m)) {
      for (int k = 0; k < K; ++k) row_out[k] = m;
      continue;
    }
    if (m == -std::numeric_limits<T>::infinity()) {
      const T uni = T(1) / static_cast<T>(K);
      for (int k = 0; k < K; ++k) row_out[k] = uni;
      continue;
    }
    if (m == std::numeric_limits<T>::infinity()) {
      int n_inf = 0;
      for (int k = 0; k < K; ++k) {
        if (row_in[k] == m) ++n_inf;
      }
      const T w = T(1) / static_cast<T>(std::max(1, n_inf));
      for (int k = 0; k < K; ++k) {
        row_out[k] = (row_in[k] == m) ? w : T(0);
      }
      continue;
    }
    T sum = T(0);
    for (int k = 0; k < K; ++k) {
      const T e = std::exp(row_in[k] - m);
      row_out[k] = e;
      sum += e;
    }
    if (!(sum > T(0)) || !std::isfinite(sum)) {
      const T uni = T(1) / static_cast<T>(K);
      for (int k = 0; k < K; ++k) row_out[k] = uni;
      continue;
    }
    const T inv = T(1) / sum;
    #pragma omp simd
    for (int k = 0; k < K; ++k) {
      row_out[k] *= inv;
    }
  }
}

template <typename T>
inline void tanh_vec(int n, const T *in, T *out) {
  #pragma omp simd
  for (int i = 0; i < n; ++i) {
    out[i] = std::tanh(in[i]);
  }
}

template <typename T>
inline void sum_cols(int N, int D, const T *X, T *out, bool accum = false) {
  if (D <= 0) return;
  if (!accum) {
    #pragma omp simd
    for (int j = 0; j < D; ++j) out[j] = T(0);
  }
  for (int i = 0; i < N; ++i) {
    const T *row = X + static_cast<size_t>(i) * D;
    #pragma omp simd
    for (int j = 0; j < D; ++j) {
      out[j] += row[j];
    }
  }
}

// LayerNorm over the last axis for N_rows vectors of width D.
template <typename T>
inline void layer_norm_forward(int N_rows, int D, const T *x, const T *gain,
                               const T *bias, T eps, T *y, T *xhat_out,
                               T *rstd_out) {
  if (N_rows <= 0 || D <= 0) return;
  const T inv_d = T(1) / static_cast<T>(D);
  for (int r = 0; r < N_rows; ++r) {
    const T *xr = x + static_cast<size_t>(r) * D;
    T *yr = y + static_cast<size_t>(r) * D;
    T *xh = xhat_out + static_cast<size_t>(r) * D;

    T sum = T(0);
    #pragma omp simd reduction(+ : sum)
    for (int j = 0; j < D; ++j) {
      sum += xr[j];
    }
    const T mu = sum * inv_d;

    T vsum = T(0);
    #pragma omp simd reduction(+ : vsum)
    for (int j = 0; j < D; ++j) {
      const T xc = xr[j] - mu;
      vsum += xc * xc;
    }
    const T var = vsum * inv_d;
    const T rstd = T(1) / std::sqrt(var + eps);
    rstd_out[r] = rstd;

    #pragma omp simd
    for (int j = 0; j < D; ++j) {
      const T xhat = (xr[j] - mu) * rstd;
      xh[j] = xhat;
      yr[j] = xhat * gain[j] + bias[j];
    }
  }
}

// Adjoint of layer_norm_forward.
template <typename T>
inline void layer_norm_backward(int N_rows, int D, const T *bar_y,
                                const T *xhat, const T *rstd, const T *gain,
                                T *bar_x, T *d_gain, T *d_bias,
                                bool accum_param_grads = false) {
  if (D <= 0) return;
  if (!accum_param_grads) {
    #pragma omp simd
    for (int j = 0; j < D; ++j) {
      d_gain[j] = T(0);
      d_bias[j] = T(0);
    }
  }
  const T inv_d = T(1) / static_cast<T>(D);
  for (int r = 0; r < N_rows; ++r) {
    const T *by = bar_y + static_cast<size_t>(r) * D;
    const T *xh = xhat + static_cast<size_t>(r) * D;
    T *bx = bar_x + static_cast<size_t>(r) * D;
    const T rs = rstd[r];

    T s1 = T(0);
    T s2 = T(0);
    #pragma omp simd reduction(+ : s1, s2)
    for (int j = 0; j < D; ++j) {
      const T byj = by[j];
      const T xhj = xh[j];
      d_gain[j] += byj * xhj;
      d_bias[j] += byj;
      const T bxh = byj * gain[j];
      s1 += bxh;
      s2 += bxh * xhj;
    }
    const T m1 = s1 * inv_d;
    const T m2 = s2 * inv_d;

    #pragma omp simd
    for (int j = 0; j < D; ++j) {
      const T bxh = by[j] * gain[j];
      bx[j] = rs * (bxh - m1 - xh[j] * m2);
    }
  }
}

template <typename T>
inline bool all_finite(const std::vector<const T *> &ptrs,
                       const std::vector<size_t> &sizes) {
  if (ptrs.size() != sizes.size()) {
    throw std::invalid_argument("all_finite: ptrs and sizes length mismatch");
  }
  for (size_t i = 0; i < ptrs.size(); ++i) {
    const T *p = ptrs[i];
    const size_t n = sizes[i];
    for (size_t k = 0; k < n; ++k) {
      if (!std::isfinite(p[k])) return false;
    }
  }
  return true;
}

template <typename T>
inline double clip_global_grad_norm(const std::vector<T *> &grads,
                                    const std::vector<size_t> &sizes,
                                    double max_norm) {
  if (grads.size() != sizes.size()) {
    throw std::invalid_argument(
        "clip_global_grad_norm: grads and sizes length mismatch");
  }
  double sq_sum = 0.0;
  for (size_t i = 0; i < grads.size(); ++i) {
    const T *g = grads[i];
    const size_t n = sizes[i];
    double local = 0.0;
    #pragma omp simd reduction(+ : local)
    for (size_t k = 0; k < n; ++k) {
      const double v = static_cast<double>(g[k]);
      local += v * v;
    }
    sq_sum += local;
  }
  const double norm = std::sqrt(sq_sum);
  if (max_norm > 0.0 && norm > max_norm && std::isfinite(norm)) {
    const T scale = static_cast<T>(max_norm / norm);
    for (size_t i = 0; i < grads.size(); ++i) {
      T *g = grads[i];
      const size_t n = sizes[i];
      #pragma omp simd
      for (size_t k = 0; k < n; ++k) {
        g[k] *= scale;
      }
    }
  }
  return norm;
}

template <typename T>
inline void adam_step(const std::vector<T *> &params,
                      const std::vector<const T *> &grads,
                      const std::vector<T *> &m, const std::vector<T *> &v,
                      const std::vector<size_t> &sizes, int64_t step_1based,
                      double lr, double beta1 = 0.9, double beta2 = 0.999,
                      double eps = 1e-8, double weight_decay = 0.0,
                      const std::vector<uint8_t> *is_weight = nullptr) {
  const size_t n_tensors = params.size();
  if (grads.size() != n_tensors || m.size() != n_tensors ||
      v.size() != n_tensors || sizes.size() != n_tensors ||
      (is_weight != nullptr && is_weight->size() != n_tensors)) {
    throw std::invalid_argument("adam_step: span length mismatch");
  }
  const double b1_t = std::pow(beta1, static_cast<double>(step_1based));
  const double b2_t = std::pow(beta2, static_cast<double>(step_1based));
  const double inv_bc1 = 1.0 / (1.0 - b1_t);
  const double inv_bc2 = 1.0 / (1.0 - b2_t);
  const double one_m_b1 = 1.0 - beta1;
  const double one_m_b2 = 1.0 - beta2;

  for (size_t ti = 0; ti < n_tensors; ++ti) {
    T *p = params[ti];
    const T *g = grads[ti];
    T *mt = m[ti];
    T *vt = v[ti];
    const size_t n = sizes[ti];
    const bool apply_wd =
        (weight_decay > 0.0) &&
        (is_weight == nullptr || ((*is_weight)[ti] != 0u));
    if (apply_wd) {
      const double wd_factor = 1.0 - lr * weight_decay;
      #pragma omp simd
      for (size_t k = 0; k < n; ++k) {
        const double gk = static_cast<double>(g[k]);
        const double mk = beta1 * static_cast<double>(mt[k]) + one_m_b1 * gk;
        const double vk =
            beta2 * static_cast<double>(vt[k]) + one_m_b2 * (gk * gk);
        mt[k] = static_cast<T>(mk);
        vt[k] = static_cast<T>(vk);
        const double m_hat = mk * inv_bc1;
        const double v_hat = vk * inv_bc2;
        const double pk = static_cast<double>(p[k]) * wd_factor -
                          lr * m_hat / (std::sqrt(v_hat) + eps);
        p[k] = static_cast<T>(pk);
      }
    } else {
      #pragma omp simd
      for (size_t k = 0; k < n; ++k) {
        const double gk = static_cast<double>(g[k]);
        const double mk = beta1 * static_cast<double>(mt[k]) + one_m_b1 * gk;
        const double vk =
            beta2 * static_cast<double>(vt[k]) + one_m_b2 * (gk * gk);
        mt[k] = static_cast<T>(mk);
        vt[k] = static_cast<T>(vk);
        const double m_hat = mk * inv_bc1;
        const double v_hat = vk * inv_bc2;
        const double pk =
            static_cast<double>(p[k]) - lr * m_hat / (std::sqrt(v_hat) + eps);
        p[k] = static_cast<T>(pk);
      }
    }
  }
}

// Symmetric Jacobi eigendecomposition sorted descending by eigenvalue.
// A_sym is [D, D] row-major symmetric matrix.
// evals_desc has length D; evecs_col_desc is [D, D] row-major where column j
// (evecs_col_desc[r * D + j]) is the unit eigenvector for evals_desc[j].
inline void symmetric_jacobi_eigen_desc(int D, const double *A_sym,
                                        double *evals_desc,
                                        double *evecs_col_desc) {
  if (D <= 0) return;
  if (D == 1) {
    evals_desc[0] = A_sym[0];
    evecs_col_desc[0] = 1.0;
    return;
  }
  const size_t dd = static_cast<size_t>(D) * static_cast<size_t>(D);
  std::vector<double> A(dd);
  for (int i = 0; i < D; ++i) {
    for (int j = i; j < D; ++j) {
      const double avg =
          0.5 * (A_sym[static_cast<size_t>(i) * D + j] +
                 A_sym[static_cast<size_t>(j) * D + i]);
      A[static_cast<size_t>(i) * D + j] = avg;
      A[static_cast<size_t>(j) * D + i] = avg;
    }
  }

  std::vector<double> V(dd, 0.0);
  for (int i = 0; i < D; ++i) {
    V[static_cast<size_t>(i) * D + i] = 1.0;
  }

  double scale = 0.0;
  for (size_t k = 0; k < dd; ++k) {
    scale = std::max(scale, std::fabs(A[k]));
  }
  const double tol = 1e-13 * std::max(1.0, scale);
  constexpr int kMaxSweeps = 128;

  for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
    double max_off = 0.0;
    for (int p = 0; p < D - 1; ++p) {
      for (int q = p + 1; q < D; ++q) {
        const double apq = A[static_cast<size_t>(p) * D + q];
        const double abs_apq = std::fabs(apq);
        if (abs_apq > max_off) max_off = abs_apq;
        if (abs_apq <= tol) continue;

        const double app = A[static_cast<size_t>(p) * D + p];
        const double aqq = A[static_cast<size_t>(q) * D + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t =
            (tau >= 0.0)
                ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        const double s_tau = s / (1.0 + c);

        A[static_cast<size_t>(p) * D + p] = app - t * apq;
        A[static_cast<size_t>(q) * D + q] = aqq + t * apq;
        A[static_cast<size_t>(p) * D + q] = 0.0;
        A[static_cast<size_t>(q) * D + p] = 0.0;

        for (int r = 0; r < D; ++r) {
          if (r == p || r == q) continue;
          const double arp = A[static_cast<size_t>(r) * D + p];
          const double arq = A[static_cast<size_t>(r) * D + q];
          const double nrp = arp - s * (arq + s_tau * arp);
          const double nrq = arq + s * (arp - s_tau * arq);
          A[static_cast<size_t>(r) * D + p] = nrp;
          A[static_cast<size_t>(p) * D + r] = nrp;
          A[static_cast<size_t>(r) * D + q] = nrq;
          A[static_cast<size_t>(q) * D + r] = nrq;
        }

        for (int r = 0; r < D; ++r) {
          const double vrp = V[static_cast<size_t>(r) * D + p];
          const double vrq = V[static_cast<size_t>(r) * D + q];
          V[static_cast<size_t>(r) * D + p] = vrp - s * (vrq + s_tau * vrp);
          V[static_cast<size_t>(r) * D + q] = vrq + s * (vrp - s_tau * vrq);
        }
      }
    }
    if (max_off <= tol) break;
  }

  std::vector<int> order(static_cast<size_t>(D));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    const double va = A[static_cast<size_t>(a) * D + a];
    const double vb = A[static_cast<size_t>(b) * D + b];
    const bool na = std::isnan(va);
    const bool nb = std::isnan(vb);
    if (na != nb) return !na;
    if (na) return a < b;
    if (va != vb) return va > vb;
    return a < b;
  });

  for (int j = 0; j < D; ++j) {
    const int src = order[static_cast<size_t>(j)];
    evals_desc[j] = A[static_cast<size_t>(src) * D + src];
    for (int r = 0; r < D; ++r) {
      evecs_col_desc[static_cast<size_t>(r) * D + j] =
          V[static_cast<size_t>(r) * D + src];
    }
  }
}

}  // namespace linalg
}  // namespace cde
}  // namespace tvb
