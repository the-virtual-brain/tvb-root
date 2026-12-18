#pragma once
/// @file tvb_adjoint_internal.hpp
/// @brief Internal shared helpers across tvb_adjoint.cpp,
///        tvb_adjoint_projections.cpp, and tvb_adjoint_monitors.cpp.
///        Not part of the public SDK API.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "tvb/core/tvb_dual.hpp"

namespace tvb::ir::ad_detail {

inline size_t checked_mul_sz(size_t a, size_t b, const char *ctx) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::invalid_argument(std::string(ctx) + ": size overflow");
  }
  return a * b;
}

inline size_t checked_add_sz(size_t a, size_t b, const char *ctx) {
  if (b > std::numeric_limits<size_t>::max() - a) {
    throw std::invalid_argument(std::string(ctx) + ": size overflow");
  }
  return a + b;
}

// Saturating binomial coefficient C(n, k) capped at (1ULL << 60).
inline uint64_t binom_sat(uint64_t n, uint64_t k) {
  if (k > n) return 0ULL;
  if (k == 0ULL || k == n) return 1ULL;
  if (k > n - k) k = n - k;
  constexpr uint64_t kCap = (1ULL << 60);
  uint64_t res = 1ULL;
  for (uint64_t i = 1ULL; i <= k; ++i) {
    const uint64_t num = n - k + i;
    if (res > kCap / num) {
      // Fall back to exact double check before saturating to avoid losing small divides
      const long double nxt =
          static_cast<long double>(res) * static_cast<long double>(num) /
          static_cast<long double>(i);
      if (nxt >= static_cast<long double>(kCap)) return kCap;
      res = static_cast<uint64_t>(std::llround(nxt));
    } else {
      res = (res * num) / i;
      if (res >= kCap) return kCap;
    }
  }
  return res;
}

// Exact Griewank-Walther binomial split b in [1, m - 1] for `m >= 2` segments
// given `c >= 2` total slots (1 held anchor at seg_beg + `c - 1` free slots).
inline int gw_binomial_split(int m, int c) {
  if (m <= 1) return 0;
  if (c <= 1) return 1;
  if (c >= m) return 1;

  // Find smallest repetition budget r >= 1 with binom(c + r, c) >= m.
  uint64_t r = 1ULL;
  const uint64_t mu = static_cast<uint64_t>(m);
  const uint64_t cu = static_cast<uint64_t>(c);
  while (binom_sat(cu + r, cu) < mu && r < 1000000ULL) {
    ++r;
  }

  const uint64_t b_lo =
      std::max<uint64_t>(1ULL, binom_sat(cu + r - 2ULL, cu));
  const uint64_t b_hi =
      std::min<uint64_t>(mu - 1ULL, binom_sat(cu + r - 1ULL, cu));
  const uint64_t right_prev = binom_sat(cu + r - 2ULL, cu - 1ULL);
  uint64_t b = (mu > right_prev) ? (mu - right_prev) : 1ULL;
  if (b < b_lo) b = b_lo;
  if (b > b_hi) b = b_hi;
  if (b < 1ULL) b = 1ULL;
  if (b >= mu) b = mu - 1ULL;
  return static_cast<int>(b);
}

template <typename Scalar>
inline void cfun_pre_ad(int id, Scalar *v, const Scalar *p, const Scalar *xi) {
  using ::tvb::ad::tvb_ad_exp;
  using ::tvb::ad::tvb_ad_sin;
  using ::tvb::ad::tvb_ad_tanh;
  switch (id) {
    case 3:  // Difference: v0 - xi
      v[0] = v[0] - xi[0];
      break;
    case 4:  // Kuramoto: sin(v0 - xi)
      v[0] = tvb_ad_sin(v[0] - xi[0]);
      break;
    case 5:  // HyperbolicTangent: a * (1 + tanh((b*v0 - midpoint) / sigma))
      v[0] = p[0] *
             (Scalar(1.0) + tvb_ad_tanh((p[3] * v[0] - p[1]) / p[2]));
      break;
    case 6:  // SigmoidalJansenRit: cmin + (cmax - cmin) / (1 + exp(r*(midpoint - (v0 - v1))))
      v[0] = p[4] + (p[5] - p[4]) /
                        (Scalar(1.0) +
                         tvb_ad_exp(p[2] * (p[6] - (v[0] - v[1]))));
      break;
    case 7:  // PreSigmoidal static: H * (Q + tanh(G * (P * v0 - theta)))
      v[0] = p[0] * (p[1] + tvb_ad_tanh(p[2] * (p[3] * v[0] - p[4])));
      break;
    case 8:  // SigmoidalJansenRitLegacy: a * 2 * c / (1 + exp(r * (x0 - v0)))
      v[0] = (p[0] * Scalar(2.0) * p[1]) /
             (Scalar(1.0) + tvb_ad_exp(p[2] * (p[3] - v[0])));
      break;
    case 9:   // PreSigmoidalMosaicDynamic: H * (Q + tanh(G * (P * v0 - v1)))
    case 10:  // PreSigmoidalClassicDynamic
      v[0] = p[0] * (p[1] + tvb_ad_tanh(p[2] * (p[3] * v[0] - v[1])));
      break;
    default:
      break;
  }
}

template <typename Scalar>
inline void cfun_post_ad(int id, Scalar &cx, const Scalar *p) {
  using ::tvb::ad::tvb_ad_exp;
  switch (id) {
    case 0:  // Linear: a * cx + b
      cx = p[0] * cx + p[1];
      break;
    case 1:  // Scaling: a * cx
    case 3:  // Difference: a * cx
    case 6:  // SigmoidalJansenRit: a * cx
      cx = p[0] * cx;
      break;
    case 2:  // Sigmoidal: cmin + (cmax - cmin) / (1 + exp(-a*(cx - midpoint)/sigma))
      cx = p[3] + (p[4] - p[3]) /
                      (Scalar(1.0) + tvb_ad_exp(-p[0] * (cx - p[2]) / p[1]));
      break;
    case 4:  // Kuramoto: a * inv_N * cx
      cx = p[0] * p[1] * cx;
      break;
    default:  // 5, 7, 8, 9, 10, -1: identity
      break;
  }
}

inline void apply_clamp_mask_adj(size_t n, const uint64_t *mask_words,
                                 double *adj) {
  if (mask_words == nullptr || adj == nullptr) return;
  for (size_t k = 0; k < n; ++k) {
    if (((mask_words[k >> 6] >> (k & 63u)) & uint64_t{1}) == 0u) {
      adj[k] = 0.0;
    }
  }
}

}  // namespace tvb::ir::ad_detail
