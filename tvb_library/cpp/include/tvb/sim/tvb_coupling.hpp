#pragma once
/// @file tvb_coupling.hpp
/// @brief Vectorized pre- and post-synaptic coupling functions (`cfun_pre<W>`,
///        `cfun_post<W>`) for the TVB C++ backend. Pure C++17 header.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../models/tvb_dfuns.hpp"

#if defined(_MSC_VER) && !defined(__clang__)
#ifndef TVB_NOINLINE
#define TVB_NOINLINE
#endif
#else
#ifndef TVB_NOINLINE
#define TVB_NOINLINE __attribute__((noinline))
#endif
#endif

namespace tvb {

/// @addtogroup tvb_sim
/// @{

/// @brief Apply post-summation coupling transform @p id in place across `W` SIMD lanes.
/// @tparam W SIMD lane width.
/// @param id Coupling kind (`0` Linear, `1` Scaling, `2` Sigmoidal, `3`/`6` Difference/SJR, `4` Kuramoto, else identity).
/// @param cx Accumulated coupling vector of length `W` (modified in place).
/// @param p Coupling parameter slice `(n_parm, W)`.
template <int W> TVB_NOINLINE inline void cfun_post(int id,
                                              float *cx, const float *p) {
  switch (id) {
  case 0:  // Linear: a*gx + b
#pragma omp simd
    for (int i = 0; i < W; i++) cx[i] = p[0 * W + i] * cx[i] + p[1 * W + i];
    break;
  case 1:  // Scaling: a*gx
#pragma omp simd
    for (int i = 0; i < W; i++) cx[i] = p[0 * W + i] * cx[i];
    break;
  case 2:  // Sigmoidal: cmin + (cmax-cmin)/(1+exp(-a*(gx-midpoint)/sigma))
#pragma omp simd
    for (int i = 0; i < W; i++)
      cx[i] = (float)((double)p[3 * W + i] +
              ((double)p[4 * W + i] - (double)p[3 * W + i]) /
                  (1.0 + exp(-(double)p[0 * W + i] *
                             ((double)cx[i] - (double)p[2 * W + i]) /
                             (double)p[1 * W + i])));
    break;
  case 3: case 6:  // Difference / SJR: a*gx
#pragma omp simd
    for (int i = 0; i < W; i++) cx[i] = p[0 * W + i] * cx[i];
    break;
  case 4:  // Kuramoto: a * inv_N * gx
#pragma omp simd
    for (int i = 0; i < W; i++) cx[i] = p[0 * W + i] * p[1 * W + i] * cx[i];
    break;
  case 5: case 7: case -1: default:  // identity post
    break;
  }
}

/// @brief Apply per-edge pre-summation coupling transform @p id in place on delayed source values @p v.
/// @tparam W SIMD lane width.
/// @param id Coupling kind (`3` Difference, `4` Kuramoto, `5` HyperbolicTangent, `6`/`8` SigmoidalJansenRit, `7`/`9` PreSigmoidal).
/// @param v Delayed source state vector `(n_cvar, W)` (modified in place).
/// @param p Coupling parameter slice `(n_parm, W)`.
/// @param xi Target-node instantaneous state `(W,)` for state-dependent pre-coupling.
template <int W>
TVB_NOINLINE inline void cfun_pre(int id, float *v,
                                               const float *p,
                                               const float *xi) {
  switch (id) {
  case 3:  // Difference: v0 - xi
#pragma omp simd
    for (int i = 0; i < W; i++) v[0 * W + i] = v[0 * W + i] - xi[i];
    break;
  case 4:  // Kuramoto: sin(v0 - xi)
#pragma omp simd
    for (int i = 0; i < W; i++)
      v[0 * W + i] = (float)sin((double)v[0 * W + i] - (double)xi[i]);
    break;
  case 5:  // HyperbolicTangent: a*(1+tanh((b*v0-midpoint)/sigma))
    for (int i = 0; i < W; i++)
      // param order (MosaicLegacy attr map): a=0, midpoint=1, sigma=2, b=3
      v[0 * W + i] = (float)((double)p[0 * W + i] *
                     (1.0 + tanh(((double)p[3 * W + i] * (double)v[0 * W + i] -
                                  (double)p[1 * W + i]) /
                                 (double)p[2 * W + i])));
    break;
  case 6:  // SJR: cmin + (cmax-cmin)/(1+exp(r*(midpoint-(v0-v1))))
    for (int i = 0; i < W; i++)
      v[0 * W + i] = (float)((double)p[4 * W + i] +
          ((double)p[5 * W + i] - (double)p[4 * W + i]) /
              (1.0 + exp((double)p[2 * W + i] *
                         ((double)p[6 * W + i] -
                          ((double)v[0 * W + i] - (double)v[1 * W + i])))));
    break;
  case 7:  // PreSigmoidal static: H*(Q+tanh(G*(P*v0-theta)))
    for (int i = 0; i < W; i++)
      v[0 * W + i] = (float)((double)p[0 * W + i] *
                     ((double)p[1 * W + i] +
                      tanh((double)p[2 * W + i] *
                           ((double)p[3 * W + i] * (double)v[0 * W + i] -
                            (double)p[4 * W + i]))));
    break;
  case 8:  // SigmoidalJansenRit legacy: a*2e0/(1+exp(r*(v0 - x)))
    for (int i = 0; i < W; i++)
      v[0 * W + i] = (float)((double)p[0 * W + i] * 2.0 * (double)p[1 * W + i] /
          (1.0 + exp((double)p[2 * W + i] *
                     ((double)p[3 * W + i] - (double)v[0 * W + i]))));
    break;
  case 9:  // PreSigmoidal dynamic: H*(Q+tanh(G*(P*v0 - v1)))
           // (v1 already replaced by the globalT per-mode mean when globalT)
    for (int i = 0; i < W; i++)
      v[0 * W + i] = (float)((double)p[0 * W + i] *
                     ((double)p[1 * W + i] +
                      tanh((double)p[2 * W + i] *
                           ((double)p[3 * W + i] * (double)v[0 * W + i] -
                            (double)v[1 * W + i]))));
    break;
  default: break;
  }
}

/// @}

}  // namespace tvb

#undef TVB_NOINLINE
