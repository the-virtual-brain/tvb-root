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
// Copyright 2024-2026 The Virtual Brain Developers
// SPDX-License-Identifier: GPL-3.0-or-later

/// @file compensated_math.hpp
/// @brief Neumaier compensated float32 summation primitives for state updates
///        and CSR coupling accumulation.

#pragma once

#ifndef TVB_CPP_COMPENSATED_MATH_HPP
#define TVB_CPP_COMPENSATED_MATH_HPP

#include <cmath>
#include <cstdint>

namespace tvb::math {

/// @addtogroup tvb_core
/// @{

/// @brief Re-absorb compensation into @p sum without losing excess residual.
/// @param sum Primary float32 sum.
/// @param comp Compensation residual.
/// @return Combined float32 value `sum + comp`.
inline float compensated_value_f32(float sum, float comp) noexcept {
  return sum + comp;
}

/// @brief Fold compensation back into @p sum using full TwoSum after resetting or clamping state.
/// @param sum Running sum (updated in place).
/// @param comp Running compensation term (re-centered to new residual, or zeroed if non-finite).
inline void compensated_flush_f32(float &sum, float &comp) noexcept {
  const float total = sum + comp;
  if (!std::isfinite(total)) {
    comp = 0.0f;
    sum = total;
    return;
  }
  if (std::fabs(sum) >= std::fabs(comp)) {
    comp = (sum - total) + comp;
  } else {
    comp = (comp - total) + sum;
  }
  sum = total;
}

/// @brief Accumulate @p delta into @p sum using error-free TwoSum float32 summation.
///
/// Preserves precision when adding tiny increments (e.g., `dt * dfun` or
/// slow recovery currents) to an O(1) float32 state variable, or accumulating
/// large CSR coupling sums, while storing only two float32s (`sum` + `comp`).
/// Uses full TwoSum directly on `(sum, delta)` so @p comp is preserved even
/// under large-magnitude cancellation of @p sum and @p delta, and continuously
/// re-centers @p sum via @ref compensated_flush_f32 so direct reads of @p sum
/// observe accumulated sub-ULP drift.
///
/// @param sum Running compensated sum (updated in place).
/// @param comp Running low-order compensation term (updated in place).
/// @param delta Increment to add to the running sum.
inline void compensated_add_f32(float &sum, float &comp, float delta) noexcept {
  const float t = sum + delta;
  float err;
  if (std::fabs(sum) >= std::fabs(delta)) {
    err = (sum - t) + delta;
  } else {
    err = (delta - t) + sum;
  }
  comp += err;
  if (!std::isfinite(t)) {
    comp = 0.0f;
    sum = t;
    return;
  }
  sum = t;
  compensated_flush_f32(sum, comp);
}

/// @brief Reusable Neumaier/Kahan float32 compensated accumulator.
struct KahanAccumulatorF32 {
  /// Primary accumulated sum.
  float sum = 0.0f;
  /// Low-order compensation term.
  float comp = 0.0f;

  /// @brief Add @p delta to the accumulator.
  /// @param delta Value to accumulate.
  inline void add(float delta) noexcept { compensated_add_f32(sum, comp, delta); }

  /// @brief Return the compensated value (`sum + comp`).
  /// @return Current compensated float32 sum.
  inline float value() const noexcept { return sum + comp; }

  /// @brief Reset accumulator state to @p initial with zero compensation.
  /// @param initial Initial sum value (defaults to `0.0f`).
  inline void reset(float initial = 0.0f) noexcept {
    sum = initial;
    comp = 0.0f;
  }
};

/// @}

}  // namespace tvb::math

#endif  // TVB_CPP_COMPENSATED_MATH_HPP
