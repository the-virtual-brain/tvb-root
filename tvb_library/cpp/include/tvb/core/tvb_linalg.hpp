#pragma once
/// @file tvb_linalg.hpp
/// @brief Pure C++17 cache-blocked SIMD-friendly linear algebra, Cholesky/QR/Jacobi
///        decompositions, LayerNorm, and Adam optimizer primitives for TVB CDE & Inference.
///
/// Zero required external dependencies (no OpenMP runtime, PyTorch, or Boost;
/// optional Apple Accelerate / CBLAS GEMM dispatch when `TVB_HAVE_CBLAS=1`);
/// compiles cleanly with GCC, Clang, AppleClang, MSVC, and Emscripten wasm32
/// under `-O2`/`-O3 -ffp-contract=off`.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace tvb {
namespace cde {
namespace linalg {

/// @addtogroup tvb_core
/// @{

namespace detail {

void cblas_sgemm_row_major(bool trans_a, bool trans_b, int M, int N, int K,
                           float alpha, const float *A, int lda,
                           const float *B, int ldb, float beta, float *C,
                           int ldc) noexcept;

void cblas_dgemm_row_major(bool trans_a, bool trans_b, int M, int N, int K,
                           double alpha, const double *A, int lda,
                           const double *B, int ldb, double beta, double *C,
                           int ldc) noexcept;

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

/// @brief Return `true` when compiled with CBLAS / Apple Accelerate GEMM dispatch.
bool has_cblas_dispatch() noexcept;

/// @brief Row-major GEMM `C = alpha * A * B + beta * C (+ bias)` with optional CBLAS dispatch.
/// @tparam T Scalar type (`float` or `double`).
/// @param M Number of rows of `A` and `C`.
/// @param N Number of columns of `B` and `C`.
/// @param K Inner contraction dimension (columns of `A`, rows of `B`).
/// @param A Input `[M, K]` matrix with leading dimension @p lda.
/// @param lda Row stride of @p A (`>= K`).
/// @param B Input `[K, N]` matrix with leading dimension @p ldb.
/// @param ldb Row stride of @p B (`>= N`).
/// @param C Output `[M, N]` matrix with leading dimension @p ldc (must not alias @p A or @p B).
/// @param ldc Row stride of @p C (`>= N`).
/// @param alpha Scalar multiplier for `A * B`.
/// @param beta Scalar multiplier for existing `C`.
/// @param bias Optional `[N]` row bias added to each row of @p C (or `nullptr`).
/// @throws std::invalid_argument If matrix dimensions, pointers, or strides are invalid.
template <typename T>
inline void gemm_nn(int M, int N, int K, const T *A, int lda, const T *B,
                    int ldb, T *C, int ldc, T alpha = T(1), T beta = T(0),
                    const T *bias = nullptr) {
  if (M <= 0 || N <= 0) return;
  if (K < 0) throw std::invalid_argument("gemm_nn: K must be >= 0");
  if (C == nullptr || ldc < N) {
    throw std::invalid_argument("gemm_nn: invalid C buffer or stride");
  }
  if (K > 0 && alpha != T(0)) {
    if (A == nullptr || B == nullptr || lda < K || ldb < N) {
      throw std::invalid_argument("gemm_nn: invalid A/B buffer or stride");
    }
    if (C == A || C == B) {
      throw std::invalid_argument("gemm_nn: C must not alias A or B");
    }
  }
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
    const uint64_t mn = static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
    const bool large_gemm =
        K > 0 && (mn >= 4096 || mn * static_cast<uint64_t>(K) >= 4096);
    if (has_cblas_dispatch() && large_gemm && alpha != T(0)) {
      T eff_beta = beta;
      if (bias != nullptr) {
        detail::init_c_tile(0, M, 0, N, beta, bias, C, ldc);
        eff_beta = T(1);
      }
      if constexpr (std::is_same_v<T, float>) {
        detail::cblas_sgemm_row_major(false, false, M, N, K, alpha, A, lda, B,
                                      ldb, eff_beta, C, ldc);
      } else {
        detail::cblas_dgemm_row_major(false, false, M, N, K, alpha, A, lda, B,
                                      ldb, eff_beta, C, ldc);
      }
      return;
    }
  }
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

/// @brief Contiguous-stride overload of @ref gemm_nn.
/// @tparam T Scalar type (`float` or `double`).
/// @param M Number of rows of `A` and `C`.
/// @param N Number of columns of `B` and `C`.
/// @param K Inner contraction dimension.
/// @param A Input `[M, K]` contiguous matrix.
/// @param B Input `[K, N]` contiguous matrix.
/// @param C Output `[M, N]` contiguous matrix.
/// @param bias Optional `[N]` row bias (or `nullptr`).
/// @param alpha Scalar multiplier for `A * B`.
/// @param beta Scalar multiplier for existing `C`.
template <typename T>
inline void gemm_nn(int M, int N, int K, const T *A, const T *B, T *C,
                    const T *bias = nullptr, T alpha = T(1), T beta = T(0)) {
  gemm_nn<T>(M, N, K, A, K, B, N, C, N, alpha, beta, bias);
}

// C[M, N] = alpha * A^T[M, K] * B[K, N] + beta * C[M, N] (+ optional bias[N])
// where A is [K, M] row-major (stride lda >= M).
/// @brief Row-major GEMM with transposed A: `C = alpha * A^T * B + beta * C (+ bias)`.
/// @tparam T Scalar type (`float` or `double`).
/// @param M Number of rows of `A^T` and `C` (columns of `A`).
/// @param N Number of columns of `B` and `C`.
/// @param K Inner contraction dimension (rows of `A` and `B`).
/// @param A Input `[K, M]` matrix with leading dimension @p lda.
/// @param lda Row stride of @p A (`>= M`).
/// @param B Input `[K, N]` matrix with leading dimension @p ldb.
/// @param ldb Row stride of @p B (`>= N`).
/// @param C Output `[M, N]` matrix with leading dimension @p ldc (must not alias @p A or @p B).
/// @param ldc Row stride of @p C (`>= N`).
/// @param alpha Scalar multiplier for `A^T * B`.
/// @param beta Scalar multiplier for existing `C`.
/// @param bias Optional `[N]` row bias added to each row of @p C (or `nullptr`).
/// @throws std::invalid_argument If matrix dimensions, pointers, or strides are invalid.
template <typename T>
inline void gemm_tn(int M, int N, int K, const T *A, int lda, const T *B,
                    int ldb, T *C, int ldc, T alpha = T(1), T beta = T(0),
                    const T *bias = nullptr) {
  if (M <= 0 || N <= 0) return;
  if (K < 0) throw std::invalid_argument("gemm_tn: K must be >= 0");
  if (C == nullptr || ldc < N) {
    throw std::invalid_argument("gemm_tn: invalid C buffer or stride");
  }
  if (K > 0 && alpha != T(0)) {
    if (A == nullptr || B == nullptr || lda < M || ldb < N) {
      throw std::invalid_argument("gemm_tn: invalid A/B buffer or stride");
    }
    if (C == A || C == B) {
      throw std::invalid_argument("gemm_tn: C must not alias A or B");
    }
  }
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
    const uint64_t mn = static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
    const bool large_gemm =
        K > 0 && (mn >= 4096 || mn * static_cast<uint64_t>(K) >= 4096);
    if (has_cblas_dispatch() && large_gemm && alpha != T(0)) {
      T eff_beta = beta;
      if (bias != nullptr) {
        detail::init_c_tile(0, M, 0, N, beta, bias, C, ldc);
        eff_beta = T(1);
      }
      if constexpr (std::is_same_v<T, float>) {
        detail::cblas_sgemm_row_major(true, false, M, N, K, alpha, A, lda, B,
                                      ldb, eff_beta, C, ldc);
      } else {
        detail::cblas_dgemm_row_major(true, false, M, N, K, alpha, A, lda, B,
                                      ldb, eff_beta, C, ldc);
      }
      return;
    }
  }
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

/// @brief Contiguous-stride overload of @ref gemm_tn.
/// @tparam T Scalar type (`float` or `double`).
/// @param M Number of rows of `A^T` and `C`.
/// @param N Number of columns of `B` and `C`.
/// @param K Inner contraction dimension.
/// @param A Input `[K, M]` contiguous matrix.
/// @param B Input `[K, N]` contiguous matrix.
/// @param C Output `[M, N]` contiguous matrix.
/// @param bias Optional `[N]` row bias (or `nullptr`).
/// @param alpha Scalar multiplier for `A^T * B`.
/// @param beta Scalar multiplier for existing `C`.
template <typename T>
inline void gemm_tn(int M, int N, int K, const T *A, const T *B, T *C,
                    const T *bias = nullptr, T alpha = T(1), T beta = T(0)) {
  gemm_tn<T>(M, N, K, A, M, B, N, C, N, alpha, beta, bias);
}

// C[M, N] = alpha * A[M, K] * B^T[K, N] + beta * C[M, N] (+ optional bias[N])
// where B is [N, K] row-major (stride ldb >= K).
/// @brief Row-major GEMM with transposed B: `C = alpha * A * B^T + beta * C (+ bias)`.
/// @tparam T Scalar type (`float` or `double`).
/// @param M Number of rows of `A` and `C`.
/// @param N Number of columns of `B^T` and `C` (rows of `B`).
/// @param K Inner contraction dimension (columns of `A` and `B`).
/// @param A Input `[M, K]` matrix with leading dimension @p lda.
/// @param lda Row stride of @p A (`>= K`).
/// @param B Input `[N, K]` matrix with leading dimension @p ldb.
/// @param ldb Row stride of @p B (`>= K`).
/// @param C Output `[M, N]` matrix with leading dimension @p ldc (must not alias @p A or @p B).
/// @param ldc Row stride of @p C (`>= N`).
/// @param alpha Scalar multiplier for `A * B^T`.
/// @param beta Scalar multiplier for existing `C`.
/// @param bias Optional `[N]` row bias added to each row of @p C (or `nullptr`).
/// @throws std::invalid_argument If matrix dimensions, pointers, or strides are invalid.
template <typename T>
inline void gemm_nt(int M, int N, int K, const T *A, int lda, const T *B,
                    int ldb, T *C, int ldc, T alpha = T(1), T beta = T(0),
                    const T *bias = nullptr) {
  if (M <= 0 || N <= 0) return;
  if (K < 0) throw std::invalid_argument("gemm_nt: K must be >= 0");
  if (C == nullptr || ldc < N) {
    throw std::invalid_argument("gemm_nt: invalid C buffer or stride");
  }
  if (K > 0 && alpha != T(0)) {
    if (A == nullptr || B == nullptr || lda < K || ldb < K) {
      throw std::invalid_argument("gemm_nt: invalid A/B buffer or stride");
    }
    if (C == A || C == B) {
      throw std::invalid_argument("gemm_nt: C must not alias A or B");
    }
  }
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
    const uint64_t mn = static_cast<uint64_t>(M) * static_cast<uint64_t>(N);
    const bool large_gemm =
        K > 0 && (mn >= 4096 || mn * static_cast<uint64_t>(K) >= 4096);
    if (has_cblas_dispatch() && large_gemm && alpha != T(0)) {
      T eff_beta = beta;
      if (bias != nullptr) {
        detail::init_c_tile(0, M, 0, N, beta, bias, C, ldc);
        eff_beta = T(1);
      }
      if constexpr (std::is_same_v<T, float>) {
        detail::cblas_sgemm_row_major(false, true, M, N, K, alpha, A, lda, B,
                                      ldb, eff_beta, C, ldc);
      } else {
        detail::cblas_dgemm_row_major(false, true, M, N, K, alpha, A, lda, B,
                                      ldb, eff_beta, C, ldc);
      }
      return;
    }
  }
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

/// @brief Contiguous-stride overload of @ref gemm_nt.
/// @tparam T Scalar type (`float` or `double`).
/// @param M Number of rows of `A` and `C`.
/// @param N Number of columns of `B^T` and `C`.
/// @param K Inner contraction dimension.
/// @param A Input `[M, K]` contiguous matrix.
/// @param B Input `[N, K]` contiguous matrix.
/// @param C Output `[M, N]` contiguous matrix.
/// @param bias Optional `[N]` row bias (or `nullptr`).
/// @param alpha Scalar multiplier for `A * B^T`.
/// @param beta Scalar multiplier for existing `C`.
template <typename T>
inline void gemm_nt(int M, int N, int K, const T *A, const T *B, T *C,
                    const T *bias = nullptr, T alpha = T(1), T beta = T(0)) {
  gemm_nt<T>(M, N, K, A, K, B, K, C, N, alpha, beta, bias);
}

// Backward substitution solving L * x = rhs for D x D upper-triangular L
// in O(D^2). Supports in-place x == rhs.
/// @brief Solve upper-triangular system `L * x = rhs` by back substitution (supports `x == rhs`).
/// @tparam T Scalar type.
/// @param D Matrix dimension (`D >= 0`).
/// @param L Upper-triangular `[D, D]` matrix with stride @p ldl.
/// @param ldl Row stride of @p L (`>= D`).
/// @param rhs Input right-hand side vector of length @p D.
/// @param x Output solution vector of length @p D.
/// @throws std::invalid_argument If dimensions, strides, or pointers are invalid.
/// @throws std::runtime_error If a diagonal entry of @p L is zero or non-finite.
template <typename T>
inline void trsv_upper(int D, const T *L, int ldl, const T *rhs, T *x) {
  if (D < 0) throw std::invalid_argument("trsv_upper: D must be >= 0");
  if (D == 0) return;
  if (ldl < D || L == nullptr || rhs == nullptr || x == nullptr) {
    throw std::invalid_argument("trsv_upper: invalid stride or null buffer");
  }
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

/// @brief Contiguous-stride overload of @ref trsv_upper.
/// @tparam T Scalar type.
/// @param D Matrix dimension.
/// @param L Upper-triangular `[D, D]` contiguous matrix.
/// @param rhs Input right-hand side vector of length @p D.
/// @param x Output solution vector of length @p D.
template <typename T>
inline void trsv_upper(int D, const T *L, const T *rhs, T *x) {
  trsv_upper<T>(D, L, D, rhs, x);
}

// Forward substitution solving L * x = rhs for D x D lower-triangular L
// in O(D^2). Supports in-place x == rhs.
/// @brief Solve lower-triangular system `L * x = rhs` by forward substitution (supports `x == rhs`).
/// @tparam T Scalar type.
/// @param D Matrix dimension (`D >= 0`).
/// @param L Lower-triangular `[D, D]` matrix with stride @p ldl.
/// @param ldl Row stride of @p L (`>= D`).
/// @param rhs Input right-hand side vector of length @p D.
/// @param x Output solution vector of length @p D.
/// @throws std::invalid_argument If dimensions, strides, or pointers are invalid.
/// @throws std::runtime_error If a diagonal entry of @p L is zero or non-finite.
template <typename T>
inline void trsv_lower(int D, const T *L, int ldl, const T *rhs, T *x) {
  if (D < 0) throw std::invalid_argument("trsv_lower: D must be >= 0");
  if (D == 0) return;
  if (ldl < D || L == nullptr || rhs == nullptr || x == nullptr) {
    throw std::invalid_argument("trsv_lower: invalid stride or null buffer");
  }
  for (int i = 0; i < D; ++i) {
    const T *row = L + static_cast<size_t>(i) * ldl;
    T acc = rhs[i];
    for (int j = 0; j < i; ++j) {
      acc -= row[j] * x[j];
    }
    const T diag = row[i];
    if (diag == T(0) || !std::isfinite(diag)) {
      throw std::runtime_error("trsv_lower: singular or non-finite diagonal");
    }
    x[i] = acc / diag;
  }
}

/// @brief Contiguous-stride overload of @ref trsv_lower.
/// @tparam T Scalar type.
/// @param D Matrix dimension.
/// @param L Lower-triangular `[D, D]` contiguous matrix.
/// @param rhs Input right-hand side vector of length @p D.
/// @param x Output solution vector of length @p D.
template <typename T>
inline void trsv_lower(int D, const T *L, const T *rhs, T *x) {
  trsv_lower<T>(D, L, D, rhs, x);
}

/// @brief Symmetric Cholesky decomposition `A = L * L^T` for `D x D` SPD matrix @p A.
///
/// @p L_out receives lower-triangular `L` with upper triangle zeroed (supports `A == L_out` when `lda == ldl`).
/// @param D Matrix dimension (`D >= 0`).
/// @param A Input `[D, D]` symmetric positive-definite matrix with stride @p lda.
/// @param lda Row stride of @p A (`>= D`).
/// @param L_out Output `[D, D]` lower-triangular Cholesky factor with stride @p ldl.
/// @param ldl Row stride of @p L_out (`>= D`).
/// @return `false` without throwing if @p A is not SPD or contains non-finite values.
inline bool llt_cholesky(int D, const double *A, int lda, double *L_out,
                         int ldl) {
  if (D < 0) return false;
  if (D == 0) return true;
  if (A == nullptr || L_out == nullptr || lda < D || ldl < D) return false;
  if (A == L_out && lda != ldl) return false;

  for (int i = 0; i < D; ++i) {
    double *l_row = L_out + static_cast<size_t>(i) * ldl;
    for (int j = 0; j < i; ++j) {
      const double aij = A[static_cast<size_t>(i) * lda + j];
      const double aji = A[static_cast<size_t>(j) * lda + i];
      if (!std::isfinite(aij) || !std::isfinite(aji)) return false;
      double sum = 0.5 * (aij + aji);
      const double *lj_row = L_out + static_cast<size_t>(j) * ldl;
      for (int k = 0; k < j; ++k) {
        sum -= l_row[k] * lj_row[k];
      }
      l_row[j] = sum / lj_row[j];
    }
    double diag = A[static_cast<size_t>(i) * lda + i];
    if (!std::isfinite(diag)) return false;
    for (int k = 0; k < i; ++k) {
      diag -= l_row[k] * l_row[k];
    }
    if (!std::isfinite(diag) || !(diag > 0.0)) return false;
    l_row[i] = std::sqrt(diag);
  }
  // Zero strictly upper triangle after factoring so A == L_out reads untouched aji.
  for (int i = 0; i < D; ++i) {
    double *l_row = L_out + static_cast<size_t>(i) * ldl;
    for (int j = i + 1; j < D; ++j) {
      l_row[j] = 0.0;
    }
  }
  return true;
}

/// @brief Contiguous-stride overload of @ref llt_cholesky.
/// @param D Matrix dimension.
/// @param A Input `[D, D]` contiguous symmetric matrix.
/// @param L_out Output `[D, D]` contiguous lower-triangular Cholesky factor.
/// @return `true` if factorization succeeded.
inline bool llt_cholesky(int D, const double *A, double *L_out) {
  return llt_cholesky(D, A, D, L_out, D);
}

/// @brief Cholesky decomposition with adaptive diagonal jitter fallback (`1e-10..1e-2`).
/// @details Supports in-place factorization (`A == L_out`) by snapshotting @p A before the
///          unregularized attempt so jitter fallback always reads the original matrix.
/// @param D Matrix dimension.
/// @param A Input `[D, D]` symmetric matrix.
/// @param L_out Output `[D, D]` lower-triangular Cholesky factor (may alias @p A).
/// @param jitter_used_out Optional output receiving applied diagonal jitter.
/// @return `true` if factorization succeeded.
inline bool llt_cholesky_regularized(int D, const double *A, double *L_out,
                                     double *jitter_used_out = nullptr) {
  if (jitter_used_out != nullptr) *jitter_used_out = 0.0;
  if (D < 0) return false;
  if (D == 0) return true;
  if (A == nullptr || L_out == nullptr) return false;
  const size_t dd = static_cast<size_t>(D) * static_cast<size_t>(D);
  std::vector<double> orig_A;
  const double *A_src = A;
  if (A == L_out) {
    orig_A.assign(A, A + dd);
    A_src = orig_A.data();
  }
  if (llt_cholesky(D, A_src, D, L_out, D)) return true;

  double mean_diag = 0.0;
  for (int i = 0; i < D; ++i) {
    const double d = A_src[static_cast<size_t>(i) * D + i];
    if (!std::isfinite(d)) return false;
    mean_diag += d / static_cast<double>(D);
  }
  const double base = std::max(1e-12, mean_diag);
  std::vector<double> reg_A(dd);
  static constexpr double kEpsilons[5] = {1e-10, 1e-8, 1e-6, 1e-4, 1e-2};
  for (double eps : kEpsilons) {
    const double jit = eps * base;
    for (int i = 0; i < D; ++i) {
      for (int j = 0; j < D; ++j) {
        const size_t idx = static_cast<size_t>(i) * D + j;
        if (!std::isfinite(A_src[idx])) return false;
        reg_A[idx] = A_src[idx] + (i == j ? jit : 0.0);
      }
    }
    if (llt_cholesky(D, reg_A.data(), D, L_out, D)) {
      if (jitter_used_out != nullptr) *jitter_used_out = jit;
      return true;
    }
  }
  return false;
}

/// @brief Thin Householder QR decomposition `A = Q_out * R_out` for row-major `[M, N]` @p A.
/// @param M Number of rows of @p A (`>= 0`).
/// @param N Number of columns of @p A (`>= 0`).
/// @param A Input `[M, N]` row-major matrix.
/// @param Q_out Output `[M, min(M, N)]` orthonormal factor.
/// @param R_out Output `[min(M, N), N]` upper-triangular factor.
/// @throws std::invalid_argument On negative sizes, null pointers, or non-finite entries.
inline void householder_qr_thin(int M, int N, const double *A, double *Q_out,
                                double *R_out) {
  if (M < 0 || N < 0) {
    throw std::invalid_argument("householder_qr_thin: M and N must be >= 0");
  }
  if (M == 0 || N == 0) return;
  if (A == nullptr || Q_out == nullptr || R_out == nullptr) {
    throw std::invalid_argument("householder_qr_thin: null matrix pointer");
  }

  const int K = std::min(M, N);
  const size_t mn = static_cast<size_t>(M) * static_cast<size_t>(N);
  for (size_t i = 0u; i < mn; ++i) {
    if (!std::isfinite(A[i])) {
      throw std::invalid_argument(
          "householder_qr_thin: input matrix contains non-finite values");
    }
  }

  std::vector<double> W(A, A + mn);
  std::vector<double> V(static_cast<size_t>(K) * static_cast<size_t>(M), 0.0);
  std::vector<double> beta(static_cast<size_t>(K), 0.0);

  for (int k = 0; k < K; ++k) {
    const int m_tail = M - k;
    if (m_tail <= 1) {
      beta[static_cast<size_t>(k)] = 0.0;
      continue;
    }
    double max_abs = 0.0;
    double tail_max = 0.0;
    for (int i = 0; i < m_tail; ++i) {
      const double av =
          std::fabs(W[static_cast<size_t>(k + i) * static_cast<size_t>(N) + k]);
      if (av > max_abs) max_abs = av;
      if (i > 0 && av > tail_max) tail_max = av;
    }
    if (tail_max == 0.0 || max_abs == 0.0) {
      beta[static_cast<size_t>(k)] = 0.0;
      continue;
    }

    double scaled_sq = 0.0;
    for (int i = 0; i < m_tail; ++i) {
      const double q =
          W[static_cast<size_t>(k + i) * static_cast<size_t>(N) + k] / max_abs;
      scaled_sq += q * q;
    }
    const double sigma = max_abs * std::sqrt(scaled_sq);
    const double x0 = W[static_cast<size_t>(k) * static_cast<size_t>(N) + k];
    const double r_kk = (x0 >= 0.0) ? -sigma : sigma;
    const double v0 = x0 - r_kk;

    double *vk = V.data() + static_cast<size_t>(k) * static_cast<size_t>(M);
    vk[0] = 1.0;
    double v_sq = 1.0;
    for (int i = 1; i < m_tail; ++i) {
      const double vi =
          W[static_cast<size_t>(k + i) * static_cast<size_t>(N) + k] / v0;
      vk[i] = vi;
      v_sq += vi * vi;
    }
    const double bk = 2.0 / v_sq;
    beta[static_cast<size_t>(k)] = bk;

    W[static_cast<size_t>(k) * static_cast<size_t>(N) + k] = r_kk;
    for (int i = 1; i < m_tail; ++i) {
      W[static_cast<size_t>(k + i) * static_cast<size_t>(N) + k] = 0.0;
    }
    for (int j = k + 1; j < N; ++j) {
      double dot = 0.0;
      for (int i = 0; i < m_tail; ++i) {
        dot += vk[i] * W[static_cast<size_t>(k + i) * static_cast<size_t>(N) + j];
      }
      const double sc = bk * dot;
      for (int i = 0; i < m_tail; ++i) {
        W[static_cast<size_t>(k + i) * static_cast<size_t>(N) + j] -=
            sc * vk[i];
      }
    }
  }

  for (int i = 0; i < K; ++i) {
    for (int j = 0; j < N; ++j) {
      R_out[static_cast<size_t>(i) * static_cast<size_t>(N) + j] =
          (j < i) ? 0.0
                  : W[static_cast<size_t>(i) * static_cast<size_t>(N) + j];
    }
  }

  std::fill(Q_out,
            Q_out + static_cast<size_t>(M) * static_cast<size_t>(K), 0.0);
  for (int j = 0; j < K; ++j) {
    Q_out[static_cast<size_t>(j) * static_cast<size_t>(K) + j] = 1.0;
  }
  for (int k = K - 1; k >= 0; --k) {
    const double bk = beta[static_cast<size_t>(k)];
    if (bk == 0.0) continue;
    const int m_tail = M - k;
    const double *vk =
        V.data() + static_cast<size_t>(k) * static_cast<size_t>(M);
    for (int j = k; j < K; ++j) {
      double dot = 0.0;
      for (int i = 0; i < m_tail; ++i) {
        dot += vk[i] *
               Q_out[static_cast<size_t>(k + i) * static_cast<size_t>(K) + j];
      }
      const double sc = bk * dot;
      for (int i = 0; i < m_tail; ++i) {
        Q_out[static_cast<size_t>(k + i) * static_cast<size_t>(K) + j] -=
            sc * vk[i];
      }
    }
  }
}

/// @brief Numerically stable log-sum-exp reduction over @p n elements of @p x.
/// @tparam T Scalar floating-point type.
/// @param x Input vector of length @p n.
/// @param n Number of elements.
/// @return `log(sum(exp(x)))` (or `-inf` when `n <= 0`).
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

/// @brief Row-wise log-softmax (and optional softmax probabilities) for `[N, K]` input.
/// @tparam T Scalar floating-point type.
/// @param N Number of rows.
/// @param K Number of classes/columns per row.
/// @param in Input logits `[N, K]`.
/// @param out_log_pi Output log-probabilities `[N, K]`.
/// @param out_pi Optional output probabilities `[N, K]` (or `nullptr`).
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

/// @brief Numerically stable row-wise softmax for `[N, K]` input.
/// @tparam T Scalar floating-point type.
/// @param N Number of rows.
/// @param K Number of classes/columns per row.
/// @param in Input logits `[N, K]`.
/// @param out_pi Output probabilities `[N, K]`.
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

/// @brief Element-wise hyperbolic tangent over @p n scalars.
/// @tparam T Scalar floating-point type.
/// @param n Number of elements.
/// @param in Input array of length @p n.
/// @param out Output array of length @p n.
template <typename T>
inline void tanh_vec(int n, const T *in, T *out) {
  for (int i = 0; i < n; ++i) {
    out[i] = std::tanh(in[i]);
  }
}

/// @brief Column-wise sum across an `[N, D]` row-major matrix into `out[D]`.
/// @tparam T Scalar floating-point type.
/// @param N Number of rows.
/// @param D Number of columns.
/// @param X Input `[N, D]` matrix.
/// @param out Output vector of length @p D.
/// @param accum When `true`, adds into @p out; otherwise zeroes @p out first.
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

/// @brief Forward LayerNorm over the last axis for `N_rows` vectors of width `D`.
/// @tparam T Scalar floating-point type.
/// @param N_rows Number of rows.
/// @param D Feature width per row.
/// @param x Input `[N_rows, D]` tensor.
/// @param gain Affine scale weights `[D]`.
/// @param bias Affine bias weights `[D]`.
/// @param eps Variance stabilization constant.
/// @param y Output normalized `[N_rows, D]` tensor.
/// @param xhat_out Cached normalized activations `[N_rows, D]` for backward pass.
/// @param rstd_out Cached reciprocal standard deviations `[N_rows]` for backward pass.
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

/// @brief Reverse-mode adjoint of @ref layer_norm_forward.
/// @tparam T Scalar floating-point type.
/// @param N_rows Number of rows.
/// @param D Feature width per row.
/// @param bar_y Upstream gradient wrt `y` (`[N_rows, D]`).
/// @param xhat Cached normalized activations `[N_rows, D]`.
/// @param rstd Cached reciprocal standard deviations `[N_rows]`.
/// @param gain Affine scale weights `[D]`.
/// @param bar_x Output gradient wrt `x` (`[N_rows, D]`).
/// @param d_gain Output gradient wrt `gain` (`[D]`).
/// @param d_bias Output gradient wrt `bias` (`[D]`).
/// @param accum_param_grads When `true`, accumulates into `d_gain`/`d_bias` instead of zeroing first.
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

/// @brief Return `true` iff every element across all spans `(ptrs[i], sizes[i])` is finite.
/// @tparam T Scalar floating-point type.
/// @param ptrs Vector of tensor data pointers.
/// @param sizes Corresponding element counts.
/// @return `true` if all elements are finite.
/// @throws std::invalid_argument If `ptrs.size() != sizes.size()`.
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

/// @brief Clip gradient buffers in place to global L2 norm `max_norm`; returns unclipped norm.
/// @tparam T Scalar floating-point type.
/// @param grads Vector of mutable gradient tensor pointers.
/// @param sizes Corresponding element counts.
/// @param max_norm Maximum allowed global L2 norm (non-positive disables scaling).
/// @return Unclipped global L2 norm.
/// @throws std::invalid_argument If `grads.size() != sizes.size()`.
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

/// @brief Perform one bias-corrected Adam / decoupled AdamW update across parameter tensors.
/// @tparam T Scalar floating-point type.
/// @param params Mutable parameter tensor pointers.
/// @param grads Gradient tensor pointers.
/// @param m First-moment buffer pointers (updated in place).
/// @param v Second-moment buffer pointers (updated in place).
/// @param sizes Element counts per tensor.
/// @param step_1based 1-based optimizer step index (`>= 1`).
/// @param lr Learning rate.
/// @param beta1 Exponential decay rate for first moment.
/// @param beta2 Exponential decay rate for second moment.
/// @param eps Numerical stability constant.
/// @param weight_decay Decoupled AdamW weight decay factor.
/// @param is_weight Optional per-tensor mask (`1` applies weight decay, `0` skips; `nullptr` applies to all).
/// @throws std::invalid_argument If `step_1based < 1` or tensor list lengths mismatch.
template <typename T>
inline void adam_step(const std::vector<T *> &params,
                      const std::vector<const T *> &grads,
                      const std::vector<T *> &m, const std::vector<T *> &v,
                      const std::vector<size_t> &sizes, int64_t step_1based,
                      double lr, double beta1 = 0.9, double beta2 = 0.999,
                      double eps = 1e-8, double weight_decay = 0.0,
                      const std::vector<uint8_t> *is_weight = nullptr) {
  if (step_1based < 1) {
    throw std::invalid_argument("adam_step: step_1based must be >= 1");
  }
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

/// @brief Symmetric Jacobi eigendecomposition sorted descending by eigenvalue.
/// @param D Matrix dimension (`[D, D]` row-major).
/// @param A_sym Input symmetric matrix `[D, D]`.
/// @param evals_desc Output eigenvalues of length `D` in descending order.
/// @param evecs_col_desc Output `[D, D]` matrix whose columns are unit eigenvectors.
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
    const double av = std::fabs(A[k]);
    if (std::isnan(av)) {
      const double nan_v = std::numeric_limits<double>::quiet_NaN();
      std::fill(evals_desc, evals_desc + D, nan_v);
      std::fill(evecs_col_desc, evecs_col_desc + dd, nan_v);
      return;
    }
    if (av > scale) scale = av;
  }
  if (scale == 0.0) {
    for (int i = 0; i < D; ++i) {
      evals_desc[i] = 0.0;
      for (int r = 0; r < D; ++r) {
        evecs_col_desc[static_cast<size_t>(r) * D + i] = (r == i) ? 1.0 : 0.0;
      }
    }
    return;
  }
  const double tol = 1e-13 * scale;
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
        const double hypot_tau = std::hypot(1.0, tau);
        const double t =
            (tau >= 0.0)
                ? (1.0 / (tau + hypot_tau))
                : (-1.0 / (-tau + hypot_tau));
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

/// @}

}  // namespace linalg
}  // namespace cde
}  // namespace tvb
