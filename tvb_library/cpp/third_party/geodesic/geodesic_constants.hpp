// Copyright (C) 2008 Danil Kirsanov, MIT License
// Hardened and adapted for C++17 in TVB.

#pragma once

#include <algorithm>
#include <cmath>

namespace tvb::geodesic_internal {

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

constexpr double GEODESIC_INF = 1e100;

// Drop intervals smaller than SMALLEST_INTERVAL_RATIO * edge_length
// to avoid floating-point degeneracy.
constexpr double SMALLEST_INTERVAL_RATIO = 1e-6;

inline double cos_from_edges(double const a,
                             double const b,
                             double const c) noexcept {
  if (b <= 1e-50 || c <= 1e-50) {
    return 0.0;
  }
  double result = (b * b + c * c - a * a) / (2.0 * b * c);
  result = std::max(result, -1.0);
  return std::min(result, 1.0);
}

inline double angle_from_edges(double const a,
                               double const b,
                               double const c) noexcept {
  return std::acos(cos_from_edges(a, b, c));
}

}  // namespace tvb::geodesic_internal
