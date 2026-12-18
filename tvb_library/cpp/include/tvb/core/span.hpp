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
// CITATION:
// When using The Virtual Brain for scientific publications, please cite it as
// explained here: https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

#pragma once

/// @file span.hpp
/// @brief Lightweight C++17 non-owning contiguous view (`std::span` subset).
///
/// Intentionally omits `std::initializer_list` constructors so braced lists
/// passed to overloaded `std::vector<T>` APIs remain unambiguous.

#include <array>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace tvb {

/// @addtogroup tvb_core
/// @{

/// @brief Non-owning view over a contiguous sequence of @p T elements.
/// @tparam T Element type (may be `const`-qualified).
template <typename T>
class Span {
 public:
  using element_type = T;
  using value_type = std::remove_cv_t<T>;
  using pointer = T *;
  using const_pointer = const T *;
  using reference = T &;
  using iterator = T *;
  using const_iterator = const T *;

  /// @brief Construct an empty span.
  constexpr explicit Span() noexcept = default;

  /// @brief Construct a span from pointer and element count.
  /// @param ptr Pointer to first element (or `nullptr` when `n == 0`).
  /// @param n Number of elements.
  constexpr Span(T *ptr, size_t n) noexcept : data_(ptr), size_(n) {}

  /// @brief Construct a span viewing a C-style array.
  /// @tparam N Compile-time array extent.
  /// @param arr Reference to array.
  template <size_t N>
  constexpr Span(T (&arr)[N]) noexcept : data_(arr), size_(N) {}

  /// @brief Construct a span from a mutable `std::array`.
  template <typename U, size_t N,
            typename = std::enable_if_t<std::is_convertible_v<U (*)[], T (*)[]>>>
  constexpr Span(std::array<U, N> &arr) noexcept
      : data_(arr.data()), size_(N) {}

  /// @brief Construct a span from a const `std::array`.
  template <typename U, size_t N,
            typename = std::enable_if_t<
                std::is_convertible_v<const U (*)[], T (*)[]>>>
  constexpr Span(const std::array<U, N> &arr) noexcept
      : data_(arr.data()), size_(N) {}

  /// @brief Construct a span from a mutable `std::vector`.
  template <typename U, typename Alloc,
            typename = std::enable_if_t<std::is_convertible_v<U (*)[], T (*)[]>>>
  Span(std::vector<U, Alloc> &v) noexcept : data_(v.data()), size_(v.size()) {}

  /// @brief Construct a span from a const `std::vector`.
  template <typename U, typename Alloc,
            typename = std::enable_if_t<
                std::is_convertible_v<const U (*)[], T (*)[]>>>
  Span(const std::vector<U, Alloc> &v) noexcept
      : data_(v.data()), size_(v.size()) {}

  /// @brief Converting constructor from a compatible `Span<U>`.
  template <typename U,
            typename = std::enable_if_t<std::is_convertible_v<U (*)[], T (*)[]>>>
  constexpr Span(const Span<U> &other) noexcept
      : data_(other.data()), size_(other.size()) {}

  /// @brief Return pointer to underlying contiguous storage.
  constexpr T *data() const noexcept { return data_; }
  /// @brief Return number of elements in the span.
  constexpr size_t size() const noexcept { return size_; }
  /// @brief Return `true` when `size() == 0`.
  constexpr bool empty() const noexcept { return size_ == 0u; }

  /// @brief Return iterator to the beginning of the span.
  constexpr iterator begin() const noexcept { return data_; }
  /// @brief Return iterator past the end of the span.
  constexpr iterator end() const noexcept { return data_ + size_; }
  /// @brief Unchecked element access at @p idx.
  constexpr reference operator[](size_t idx) const noexcept {
    return data_[idx];
  }
  /// @brief Reference to first element (requires `!empty()`).
  constexpr reference front() const noexcept { return data_[0]; }
  /// @brief Reference to last element (requires `!empty()`).
  constexpr reference back() const noexcept { return data_[size_ - 1u]; }

  /// @brief Return a sub-view starting at @p offset with at most @p count elements.
  /// @param offset Starting element index (returns empty span if `>= size()`).
  /// @param count Maximum number of elements to include.
  /// @return Clamped subspan.
  constexpr Span<T> subspan(size_t offset, size_t count) const noexcept {
    if (offset >= size_) return Span<T>{};
    const size_t avail = size_ - offset;
    return Span<T>(data_ + offset, count < avail ? count : avail);
  }

 private:
  T *data_ = nullptr;
  size_t size_ = 0u;
};

/// @}

}  // namespace tvb
