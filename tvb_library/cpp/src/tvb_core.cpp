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

#include "tvb/core/compensated_math.hpp"
#include "tvb/core/execution_context.hpp"
#include "tvb/core/tvb_abi.hpp"
#include "tvb/core/tvb_dual.hpp"
#include "tvb/core/tvb_enums.hpp"
#include "tvb/core/tvb_isa_probe.hpp"
#include "tvb/core/tvb_linalg.hpp"
#include "tvb/core/tvb_rng.hpp"

#include <cstdint>

#if defined(TVB_HAVE_CBLAS) && !defined(__EMSCRIPTEN__)
#ifdef __APPLE__
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif

namespace tvb::cde::linalg::detail {

namespace {

template <typename T>
void fallback_gemm_row_major(bool trans_a, bool trans_b, int M, int N, int K,
                             T alpha, const T *A, int lda, const T *B, int ldb,
                             T beta, T *C, int ldc) noexcept {
  if (M <= 0 || N <= 0) return;
  for (int i = 0; i < M; ++i) {
    T *c_row = C + static_cast<size_t>(i) * ldc;
    if (beta == T(0)) {
      #pragma omp simd
      for (int j = 0; j < N; ++j) c_row[j] = T(0);
    } else if (beta != T(1)) {
      #pragma omp simd
      for (int j = 0; j < N; ++j) c_row[j] *= beta;
    }
  }
  if (K <= 0 || alpha == T(0)) return;
  for (int i = 0; i < M; ++i) {
    T *c_row = C + static_cast<size_t>(i) * ldc;
    for (int j = 0; j < N; ++j) {
      T acc = T(0);
      for (int k = 0; k < K; ++k) {
        const T av = trans_a ? A[static_cast<size_t>(k) * lda + i]
                             : A[static_cast<size_t>(i) * lda + k];
        const T bv = trans_b ? B[static_cast<size_t>(j) * ldb + k]
                             : B[static_cast<size_t>(k) * ldb + j];
        acc += av * bv;
      }
      c_row[j] += alpha * acc;
    }
  }
}

}  // namespace

void cblas_sgemm_row_major(bool trans_a, bool trans_b, int M, int N, int K,
                           float alpha, const float *A, int lda,
                           const float *B, int ldb, float beta, float *C,
                           int ldc) noexcept {
#if defined(TVB_HAVE_CBLAS) && !defined(__EMSCRIPTEN__)
  ::cblas_sgemm(CblasRowMajor, trans_a ? CblasTrans : CblasNoTrans,
                trans_b ? CblasTrans : CblasNoTrans, M, N, K, alpha, A, lda, B,
                ldb, beta, C, ldc);
#else
  fallback_gemm_row_major(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb,
                          beta, C, ldc);
#endif
}

void cblas_dgemm_row_major(bool trans_a, bool trans_b, int M, int N, int K,
                           double alpha, const double *A, int lda,
                           const double *B, int ldb, double beta, double *C,
                           int ldc) noexcept {
#if defined(TVB_HAVE_CBLAS) && !defined(__EMSCRIPTEN__)
  ::cblas_dgemm(CblasRowMajor, trans_a ? CblasTrans : CblasNoTrans,
                trans_b ? CblasTrans : CblasNoTrans, M, N, K, alpha, A, lda, B,
                ldb, beta, C, ldc);
#else
  fallback_gemm_row_major(trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb,
                          beta, C, ldc);
#endif
}

}  // namespace tvb::cde::linalg::detail

namespace tvb::cde::linalg {

bool has_cblas_dispatch() noexcept {
#if defined(TVB_HAVE_CBLAS) && !defined(__EMSCRIPTEN__)
  return true;
#else
  return false;
#endif
}

}  // namespace tvb::cde::linalg

namespace tvb::core {

uint32_t core_abi_version() noexcept {
  return ::tvb::ir::kIrVersion;
}

const char *core_active_isa_name() {
  return ::tvb::active_isa_name();
}

}  // namespace tvb::core
