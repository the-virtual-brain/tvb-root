#pragma once
#define TVB_HAS_DUAL_HPP 1
/// @file tvb_dual.hpp
/// @brief Pure C++17 forward-mode `Dual<T, K>` and `TvbComplex<Scalar>` arithmetic
///        for TVB C++ autodiff.
///
/// Zero STL container headers; safe inside `TVB_ISA_ISOLATED_TU` anonymous
/// namespaces for SSE4.2 / AVX2 multi-ISA builds.

#ifndef TVB_ISA_ISOLATED_TU
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#endif

namespace tvb::ad {

/// @addtogroup tvb_core
/// @{

/// Single-precision pi constant.
static constexpr float kPiF = 3.14159265358979323846f;
/// Double-precision pi constant.
static constexpr double kPiD = 3.14159265358979323846;

template <typename T, int K>
struct Dual;

/// @brief Type traits describing scalar vs. nested `Dual<T, K>` depth and value types.
template <typename X>
struct DualTraits {
  static constexpr bool is_dual = false;
  static constexpr int depth = 0;
  using value_t = X;
  using primal_t = X;
};

/// @brief Specialization of @ref DualTraits for `Dual<T, K>`.
template <typename T, int K>
struct DualTraits<Dual<T, K>> {
  static constexpr bool is_dual = true;
  static constexpr int depth = 1 + DualTraits<T>::depth;
  using value_t = T;
  using primal_t = typename DualTraits<T>::primal_t;
};

/// Nesting depth of a scalar or nested `Dual` type (`0` for non-dual scalars).
template <typename X>
inline constexpr int kDualDepth = DualTraits<std::decay_t<X>>::depth;

/// @brief Type trait promoting `float` scalars (recursively inside `Dual`) to `double`.
template <typename X>
struct PromoteDouble {
  using type = std::conditional_t<std::is_same_v<X, float>, double, X>;
};

/// @brief Recursive specialization of @ref PromoteDouble for `Dual<T, K>`.
template <typename T, int K>
struct PromoteDouble<Dual<T, K>> {
  using type = Dual<typename PromoteDouble<T>::type, K>;
};

/// Convenience alias for `PromoteDouble<std::decay_t<X>>::type`.
template <typename X>
using PromoteDoubleT = typename PromoteDouble<std::decay_t<X>>::type;

/// @brief Extract the innermost primal scalar value from a possibly nested `Dual`.
template <typename X>
[[maybe_unused]] static inline constexpr auto tvb_primal(const X &x) {
  if constexpr (DualTraits<std::decay_t<X>>::is_dual) {
    return tvb_primal(x.val);
  } else {
    return x;
  }
}

/// @cond
template <typename X>
[[maybe_unused]] static inline constexpr bool is_zero_dual(const X &x) {
  if constexpr (DualTraits<std::decay_t<X>>::is_dual) {
    if (!is_zero_dual(x.val)) return false;
    for (int k = 0; k < std::decay_t<X>::width; ++k) {
      if (!is_zero_dual(x.dot[k])) return false;
    }
    return true;
  } else {
    return x == X(0);
  }
}

template <typename X>
[[maybe_unused]] static inline X canonicalize_signed_zero(const X &x) {
  if constexpr (DualTraits<std::decay_t<X>>::is_dual) {
    X out = x;
    out.val = canonicalize_signed_zero(x.val);
    return out;
  } else {
    return (x == X(0)) ? X(0) : x;
  }
}

template <typename X>
[[maybe_unused]] static inline constexpr bool is_inf_primal(const X &x) {
  const auto p = tvb_primal(x);
  return (p == p) && !((p - p) == decltype(p)(0));
}

template <typename X>
[[maybe_unused]] static inline constexpr bool is_finite_primal(const X &x) {
  const auto p = tvb_primal(x);
  return (p - p) == decltype(p)(0);
}
/// @endcond

template <typename Dst, typename Src>
[[maybe_unused]] static inline Dst tvb_cast_scalar(const Src &x);

/// @brief Forward-mode dual number carrying a primal value and `K` tangent lanes.
/// @tparam T Underlying scalar (or inner `Dual` for higher-order differentiation).
/// @tparam K Number of directional tangent lanes (`K > 0`).
template <typename T, int K>
struct Dual {
  static_assert(K > 0, "Dual tangent width K must be positive");
  using value_type = T;
  static constexpr int width = K;

  /// Primal value.
  T val{};
  /// Directional tangent components.
  T dot[K]{};

  constexpr Dual() = default;
  constexpr Dual(const T &v) : val(v), dot{} {}

  template <typename U,
            std::enable_if_t<(std::is_arithmetic_v<std::decay_t<U>> ||
                              (DualTraits<std::decay_t<U>>::is_dual &&
                               kDualDepth<U> < 1 + kDualDepth<T>)) &&
                                 !std::is_same_v<std::decay_t<U>, T>,
                             int> = 0>
  constexpr Dual(const U &u) : val(static_cast<T>(u)), dot{} {}

  constexpr Dual operator+() const { return *this; }

  constexpr Dual operator-() const {
    Dual r;
    r.val = -val;
    for (int k = 0; k < K; ++k) r.dot[k] = -dot[k];
    return r;
  }

  Dual &operator+=(const Dual &o) {
    val += o.val;
    for (int k = 0; k < K; ++k) dot[k] += o.dot[k];
    return *this;
  }
  Dual &operator-=(const Dual &o) {
    val -= o.val;
    for (int k = 0; k < K; ++k) dot[k] -= o.dot[k];
    return *this;
  }
  Dual &operator*=(const Dual &o) {
    const T v_self = val;
    val = v_self * o.val;
    for (int k = 0; k < K; ++k) {
      dot[k] = dot[k] * o.val + v_self * o.dot[k];
    }
    return *this;
  }
  Dual &operator/=(const Dual &o) {
    if (is_inf_primal(o.val) && is_finite_primal(val)) {
      val /= o.val;
      for (int k = 0; k < K; ++k) dot[k] = T(0);
      return *this;
    }
    const T inv = T(1) / o.val;
    const T v_new = val * inv;
    const T v_inv = v_new * inv;
    if (is_zero_dual(v_inv)) {
      for (int k = 0; k < K; ++k) {
        dot[k] = (is_zero_dual(dot[k]) || is_zero_dual(inv)) ? T(0) : (dot[k] * inv);
      }
    } else {
      for (int k = 0; k < K; ++k) {
        const T corr = is_zero_dual(o.dot[k]) ? T(0) : (v_new * o.dot[k]);
        dot[k] = (dot[k] - corr) * inv;
      }
    }
    val = v_new;
    return *this;
  }

  template <typename U,
            std::enable_if_t<kDualDepth<U> < 1 + kDualDepth<T> &&
                                 (std::is_arithmetic_v<std::decay_t<U>> ||
                                  DualTraits<std::decay_t<U>>::is_dual),
                             int> = 0>
  Dual &operator+=(const U &u) {
    val += static_cast<T>(u);
    return *this;
  }
  template <typename U,
            std::enable_if_t<kDualDepth<U> < 1 + kDualDepth<T> &&
                                 (std::is_arithmetic_v<std::decay_t<U>> ||
                                  DualTraits<std::decay_t<U>>::is_dual),
                             int> = 0>
  Dual &operator-=(const U &u) {
    val -= static_cast<T>(u);
    return *this;
  }
  template <typename U,
            std::enable_if_t<kDualDepth<U> < 1 + kDualDepth<T> &&
                                 (std::is_arithmetic_v<std::decay_t<U>> ||
                                  DualTraits<std::decay_t<U>>::is_dual),
                             int> = 0>
  Dual &operator*=(const U &u) {
    const T s = static_cast<T>(u);
    val *= s;
    for (int k = 0; k < K; ++k) dot[k] *= s;
    return *this;
  }
  template <typename U,
            std::enable_if_t<kDualDepth<U> < 1 + kDualDepth<T> &&
                                 (std::is_arithmetic_v<std::decay_t<U>> ||
                                  DualTraits<std::decay_t<U>>::is_dual),
                             int> = 0>
  Dual &operator/=(const U &u) {
    const T inv = T(1) / static_cast<T>(u);
    val *= inv;
    for (int k = 0; k < K; ++k) dot[k] *= inv;
    return *this;
  }

  explicit constexpr operator float() const {
    return static_cast<float>(tvb_primal(val));
  }
  explicit constexpr operator double() const {
    return static_cast<double>(tvb_primal(val));
  }
};

template <typename Dst, typename Src>
[[maybe_unused]] static inline Dst tvb_cast_scalar(const Src &x) {
  using D = std::decay_t<Dst>;
  using S = std::decay_t<Src>;
  if constexpr (std::is_same_v<D, S>) {
    return x;
  } else if constexpr (DualTraits<D>::is_dual && DualTraits<S>::is_dual) {
    if constexpr (kDualDepth<D> == kDualDepth<S> && D::width == S::width) {
      D out;
      out.val = tvb_cast_scalar<typename D::value_type>(x.val);
      for (int k = 0; k < D::width; ++k) {
        out.dot[k] = tvb_cast_scalar<typename D::value_type>(x.dot[k]);
      }
      return out;
    } else if constexpr (kDualDepth<D> > kDualDepth<S>) {
      return D(tvb_cast_scalar<typename D::value_type>(x));
    } else {
      return tvb_cast_scalar<D>(x.val);
    }
  } else if constexpr (DualTraits<D>::is_dual && !DualTraits<S>::is_dual) {
    return D(tvb_cast_scalar<typename D::value_type>(x));
  } else if constexpr (!DualTraits<D>::is_dual && DualTraits<S>::is_dual) {
    return static_cast<D>(tvb_primal(x));
  } else {
    return static_cast<D>(x);
  }
}

template <typename X>
[[maybe_unused]] static inline PromoteDoubleT<X> promote_double(const X &x) {
  return tvb_cast_scalar<PromoteDoubleT<X>>(x);
}

// Binary Dual arithmetic (homogeneous + mixed scalar-depth)
template <typename T, int K>
[[maybe_unused]] static inline constexpr Dual<T, K> operator+(const Dual<T, K> &a,
                                                              const Dual<T, K> &b) {
  Dual<T, K> r;
  r.val = a.val + b.val;
  for (int k = 0; k < K; ++k) r.dot[k] = a.dot[k] + b.dot[k];
  return r;
}

template <typename T, int K, typename U,
          std::enable_if_t<kDualDepth<U> < 1 + kDualDepth<T> &&
                               (std::is_arithmetic_v<std::decay_t<U>> ||
                                DualTraits<std::decay_t<U>>::is_dual),
                           int> = 0>
[[maybe_unused]] static inline constexpr Dual<T, K> operator+(const Dual<T, K> &a,
                                                              const U &b) {
  Dual<T, K> r = a;
  r.val += static_cast<T>(b);
  return r;
}

template <typename U, typename T, int K,
          std::enable_if_t<kDualDepth<U> < 1 + kDualDepth<T> &&
                               (std::is_arithmetic_v<std::decay_t<U>> ||
                                DualTraits<std::decay_t<U>>::is_dual),
                           int> = 0>
[[maybe_unused]] static inline constexpr Dual<T, K> operator+(const U &a,
                                                              const Dual<T, K> &b) {
  Dual<T, K> r = b;
  r.val = static_cast<T>(a) + b.val;
  return r;
}

template <typename T, int K>
[[maybe_unused]] static inline constexpr Dual<T, K> operator-(const Dual<T, K> &a,
                                                              const Dual<T, K> &b) {
  Dual<T, K> r;
  r.val = a.val - b.val;
  for (int k = 0; k < K; ++k) r.dot[k] = a.dot[k] - b.dot[k];
  return r;
}

template <typename T, int K, typename U,
          std::enable_if_t<kDualDepth<U> < 1 + kDualDepth<T> &&
                               (std::is_arithmetic_v<std::decay_t<U>> ||
                                DualTraits<std::decay_t<U>>::is_dual),
                           int> = 0>
[[maybe_unused]] static inline constexpr Dual<T, K> operator-(const Dual<T, K> &a,
                                                              const U &b) {
  Dual<T, K> r = a;
  r.val -= static_cast<T>(b);
  return r;
}

template <typename U, typename T, int K,
          std::enable_if_t<kDualDepth<U> < 1 + kDualDepth<T> &&
                               (std::is_arithmetic_v<std::decay_t<U>> ||
                                DualTraits<std::decay_t<U>>::is_dual),
                           int> = 0>
[[maybe_unused]] static inline constexpr Dual<T, K> operator-(const U &a,
                                                              const Dual<T, K> &b) {
  Dual<T, K> r;
  r.val = static_cast<T>(a) - b.val;
  for (int k = 0; k < K; ++k) r.dot[k] = -b.dot[k];
  return r;
}

template <typename T, int K>
[[maybe_unused]] static inline constexpr Dual<T, K> operator*(const Dual<T, K> &a,
                                                              const Dual<T, K> &b) {
  Dual<T, K> r;
  r.val = a.val * b.val;
  for (int k = 0; k < K; ++k) {
    r.dot[k] = a.dot[k] * b.val + a.val * b.dot[k];
  }
  return r;
}

template <typename T, int K, typename U,
          std::enable_if_t<kDualDepth<U> < 1 + kDualDepth<T> &&
                               (std::is_arithmetic_v<std::decay_t<U>> ||
                                DualTraits<std::decay_t<U>>::is_dual),
                           int> = 0>
[[maybe_unused]] static inline constexpr Dual<T, K> operator*(const Dual<T, K> &a,
                                                              const U &b) {
  const T s = static_cast<T>(b);
  Dual<T, K> r;
  r.val = a.val * s;
  for (int k = 0; k < K; ++k) r.dot[k] = a.dot[k] * s;
  return r;
}

template <typename U, typename T, int K,
          std::enable_if_t<kDualDepth<U> < 1 + kDualDepth<T> &&
                               (std::is_arithmetic_v<std::decay_t<U>> ||
                                DualTraits<std::decay_t<U>>::is_dual),
                           int> = 0>
[[maybe_unused]] static inline constexpr Dual<T, K> operator*(const U &a,
                                                              const Dual<T, K> &b) {
  const T s = static_cast<T>(a);
  Dual<T, K> r;
  r.val = s * b.val;
  for (int k = 0; k < K; ++k) r.dot[k] = s * b.dot[k];
  return r;
}

template <typename T, int K>
[[maybe_unused]] static inline constexpr Dual<T, K> operator/(const Dual<T, K> &a,
                                                              const Dual<T, K> &b) {
  if (is_inf_primal(b.val) && is_finite_primal(a.val)) {
    return Dual<T, K>(a.val / b.val);
  }
  const T inv = T(1) / b.val;
  const T v = a.val * inv;
  const T v_inv = v * inv;
  Dual<T, K> r;
  r.val = v;
  if (is_zero_dual(v_inv)) {
    for (int k = 0; k < K; ++k) {
      r.dot[k] = (is_zero_dual(a.dot[k]) || is_zero_dual(inv)) ? T(0) : (a.dot[k] * inv);
    }
  } else {
    for (int k = 0; k < K; ++k) {
      const T corr = is_zero_dual(b.dot[k]) ? T(0) : (v * b.dot[k]);
      r.dot[k] = (a.dot[k] - corr) * inv;
    }
  }
  return r;
}

template <typename T, int K, typename U,
          std::enable_if_t<kDualDepth<U> < 1 + kDualDepth<T> &&
                               (std::is_arithmetic_v<std::decay_t<U>> ||
                                DualTraits<std::decay_t<U>>::is_dual),
                           int> = 0>
[[maybe_unused]] static inline constexpr Dual<T, K> operator/(const Dual<T, K> &a,
                                                              const U &b) {
  const T s = static_cast<T>(b);
  if (is_inf_primal(s) && is_finite_primal(a.val)) {
    return Dual<T, K>(a.val / s);
  }
  const T inv = T(1) / s;
  Dual<T, K> r;
  r.val = a.val * inv;
  for (int k = 0; k < K; ++k) r.dot[k] = a.dot[k] * inv;
  return r;
}

template <typename U, typename T, int K,
          std::enable_if_t<kDualDepth<U> < 1 + kDualDepth<T> &&
                               (std::is_arithmetic_v<std::decay_t<U>> ||
                                DualTraits<std::decay_t<U>>::is_dual),
                           int> = 0>
[[maybe_unused]] static inline constexpr Dual<T, K> operator/(const U &a,
                                                              const Dual<T, K> &b) {
  const T sa = static_cast<T>(a);
  if (is_inf_primal(b.val) && is_finite_primal(sa)) {
    return Dual<T, K>(sa / b.val);
  }
  const T inv = T(1) / b.val;
  const T v = sa * inv;
  const T factor = -v * inv;
  Dual<T, K> r;
  r.val = v;
  if (is_zero_dual(factor)) {
    for (int k = 0; k < K; ++k) r.dot[k] = T(0);
  } else {
    for (int k = 0; k < K; ++k) {
      r.dot[k] = is_zero_dual(b.dot[k]) ? T(0) : (factor * b.dot[k]);
    }
  }
  return r;
}

// Primal-based comparisons for branch predicates
template <typename A, typename B,
          std::enable_if_t<DualTraits<std::decay_t<A>>::is_dual ||
                               DualTraits<std::decay_t<B>>::is_dual,
                           int> = 0>
[[maybe_unused]] static inline bool operator<(const A &a, const B &b) {
  return tvb_primal(a) < tvb_primal(b);
}
template <typename A, typename B,
          std::enable_if_t<DualTraits<std::decay_t<A>>::is_dual ||
                               DualTraits<std::decay_t<B>>::is_dual,
                           int> = 0>
[[maybe_unused]] static inline bool operator<=(const A &a, const B &b) {
  return tvb_primal(a) <= tvb_primal(b);
}
template <typename A, typename B,
          std::enable_if_t<DualTraits<std::decay_t<A>>::is_dual ||
                               DualTraits<std::decay_t<B>>::is_dual,
                           int> = 0>
[[maybe_unused]] static inline bool operator>(const A &a, const B &b) {
  return tvb_primal(a) > tvb_primal(b);
}
template <typename A, typename B,
          std::enable_if_t<DualTraits<std::decay_t<A>>::is_dual ||
                               DualTraits<std::decay_t<B>>::is_dual,
                           int> = 0>
[[maybe_unused]] static inline bool operator>=(const A &a, const B &b) {
  return tvb_primal(a) >= tvb_primal(b);
}
template <typename A, typename B,
          std::enable_if_t<DualTraits<std::decay_t<A>>::is_dual ||
                               DualTraits<std::decay_t<B>>::is_dual,
                           int> = 0>
[[maybe_unused]] static inline bool operator==(const A &a, const B &b) {
  return tvb_primal(a) == tvb_primal(b);
}
template <typename A, typename B,
          std::enable_if_t<DualTraits<std::decay_t<A>>::is_dual ||
                               DualTraits<std::decay_t<B>>::is_dual,
                           int> = 0>
[[maybe_unused]] static inline bool operator!=(const A &a, const B &b) {
  return tvb_primal(a) != tvb_primal(b);
}

// ---------------------------------------------------------------------------
// Real math intrinsics (`tvb_ad_*`) supporting float, double, Dual<T, K>
// ---------------------------------------------------------------------------

template <typename S>
[[maybe_unused]] static inline S tvb_ad_exp(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T e = tvb_ad_exp(x.val);
    S r;
    r.val = e;
    for (int k = 0; k < S::width; ++k) {
      r.dot[k] = is_zero_dual(x.dot[k]) ? T(0) : (e * x.dot[k]);
    }
    return r;
  } else {
    return std::exp(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_expm1(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T e = tvb_ad_exp(x.val);
    S r;
    r.val = tvb_ad_expm1(x.val);
    for (int k = 0; k < S::width; ++k) {
      r.dot[k] = is_zero_dual(x.dot[k]) ? T(0) : (e * x.dot[k]);
    }
    return r;
  } else {
    return std::expm1(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_log(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T inv = T(1) / x.val;
    S r;
    r.val = tvb_ad_log(x.val);
    for (int k = 0; k < S::width; ++k) {
      r.dot[k] = is_zero_dual(x.dot[k]) ? T(0) : (inv * x.dot[k]);
    }
    return r;
  } else {
    return std::log(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_log10(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    constexpr double kInvLn10 = 0.434294481903251827651128918916605082;
    const T scale = static_cast<typename DualTraits<S>::primal_t>(kInvLn10) / x.val;
    S r;
    r.val = tvb_ad_log10(x.val);
    for (int k = 0; k < S::width; ++k) {
      r.dot[k] = is_zero_dual(x.dot[k]) ? T(0) : (scale * x.dot[k]);
    }
    return r;
  } else {
    return std::log10(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_log1p(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T inv = T(1) / (T(1) + x.val);
    S r;
    r.val = tvb_ad_log1p(x.val);
    for (int k = 0; k < S::width; ++k) {
      r.dot[k] = is_zero_dual(x.dot[k]) ? T(0) : (inv * x.dot[k]);
    }
    return r;
  } else {
    return std::log1p(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_sqrt(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T v = tvb_ad_sqrt(x.val);
    S r;
    r.val = v;
    if (tvb_primal(v) <= 0.0) {
      return r;
    }
    const T inv2v = T(1) / (T(2) * v);
    for (int k = 0; k < S::width; ++k) r.dot[k] = inv2v * x.dot[k];
    return r;
  } else {
    return std::sqrt(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_cbrt(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T c = tvb_ad_cbrt(x.val);
    S r;
    r.val = c;
    if (tvb_primal(c) == 0.0) {
      return r;
    }
    const T inv3c2 = T(1) / (T(3) * c * c);
    for (int k = 0; k < S::width; ++k) r.dot[k] = inv3c2 * x.dot[k];
    return r;
  } else {
    return std::cbrt(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_sin(const S &x);
template <typename S>
[[maybe_unused]] static inline S tvb_ad_cos(const S &x);

template <typename S>
[[maybe_unused]] static inline S tvb_ad_sin(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T c = tvb_ad_cos(x.val);
    S r;
    r.val = tvb_ad_sin(x.val);
    for (int k = 0; k < S::width; ++k) r.dot[k] = c * x.dot[k];
    return r;
  } else {
    return std::sin(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_cos(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T ns = -tvb_ad_sin(x.val);
    S r;
    r.val = tvb_ad_cos(x.val);
    for (int k = 0; k < S::width; ++k) r.dot[k] = ns * x.dot[k];
    return r;
  } else {
    return std::cos(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_tan(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T c = tvb_ad_cos(x.val);
    const T sec2 = T(1) / (c * c);
    S r;
    r.val = tvb_ad_tan(x.val);
    for (int k = 0; k < S::width; ++k) {
      r.dot[k] = is_zero_dual(x.dot[k]) ? T(0) : (sec2 * x.dot[k]);
    }
    return r;
  } else {
    return std::tan(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_sinh(const S &x);
template <typename S>
[[maybe_unused]] static inline S tvb_ad_cosh(const S &x);

template <typename S>
[[maybe_unused]] static inline S tvb_ad_sinh(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T ch = tvb_ad_cosh(x.val);
    S r;
    r.val = tvb_ad_sinh(x.val);
    for (int k = 0; k < S::width; ++k) {
      r.dot[k] = is_zero_dual(x.dot[k]) ? T(0) : (ch * x.dot[k]);
    }
    return r;
  } else {
    return std::sinh(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_cosh(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T sh = tvb_ad_sinh(x.val);
    S r;
    r.val = tvb_ad_cosh(x.val);
    for (int k = 0; k < S::width; ++k) {
      r.dot[k] = is_zero_dual(x.dot[k]) ? T(0) : (sh * x.dot[k]);
    }
    return r;
  } else {
    return std::cosh(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_tanh(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T th = tvb_ad_tanh(x.val);
    const T sech2 = T(1) - th * th;
    S r;
    r.val = th;
    for (int k = 0; k < S::width; ++k) r.dot[k] = sech2 * x.dot[k];
    return r;
  } else {
    return std::tanh(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_asin(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T inv = T(1) / tvb_ad_sqrt(T(1) - x.val * x.val);
    S r;
    r.val = tvb_ad_asin(x.val);
    for (int k = 0; k < S::width; ++k) {
      r.dot[k] = is_zero_dual(x.dot[k]) ? T(0) : (inv * x.dot[k]);
    }
    return r;
  } else {
    return std::asin(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_acos(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T inv = T(-1) / tvb_ad_sqrt(T(1) - x.val * x.val);
    S r;
    r.val = tvb_ad_acos(x.val);
    for (int k = 0; k < S::width; ++k) {
      r.dot[k] = is_zero_dual(x.dot[k]) ? T(0) : (inv * x.dot[k]);
    }
    return r;
  } else {
    return std::acos(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_atan(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T inv = T(1) / (T(1) + x.val * x.val);
    S r;
    r.val = tvb_ad_atan(x.val);
    for (int k = 0; k < S::width; ++k) r.dot[k] = inv * x.dot[k];
    return r;
  } else {
    return std::atan(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_atan2(const S &y, const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    using P = typename DualTraits<S>::primal_t;
    const P px = tvb_primal(x.val);
    const P py = tvb_primal(y.val);
    const P ax = std::fabs(px);
    const P ay = std::fabs(py);
    const P m = (ax >= ay) ? ax : ay;
    S r;
    r.val = tvb_ad_atan2(y.val, x.val);
    if (!(m > P(0)) || !std::isfinite(m)) return r;
    const T xn = x.val / m;
    const T yn = y.val / m;
    const T inv_n2 = T(1) / (xn * xn + yn * yn);
    for (int k = 0; k < S::width; ++k) {
      const T ty = is_zero_dual(y.dot[k]) ? T(0) : ((xn * inv_n2) * y.dot[k]) / m;
      const T tx = is_zero_dual(x.dot[k]) ? T(0) : ((yn * inv_n2) * x.dot[k]) / m;
      r.dot[k] = ty - tx;
    }
    return r;
  } else {
    return std::atan2(y, x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_erf(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    constexpr double kTwoOverSqrtPi = 1.12837916709551257389615890312154517;
    const T deriv =
        static_cast<typename DualTraits<S>::primal_t>(kTwoOverSqrtPi) *
        tvb_ad_exp(-(x.val * x.val));
    S r;
    r.val = tvb_ad_erf(x.val);
    for (int k = 0; k < S::width; ++k) r.dot[k] = deriv * x.dot[k];
    return r;
  } else {
    return std::erf(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_erfc(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    constexpr double kTwoOverSqrtPi = 1.12837916709551257389615890312154517;
    const T deriv =
        static_cast<typename DualTraits<S>::primal_t>(-kTwoOverSqrtPi) *
        tvb_ad_exp(-(x.val * x.val));
    S r;
    r.val = tvb_ad_erfc(x.val);
    for (int k = 0; k < S::width; ++k) r.dot[k] = deriv * x.dot[k];
    return r;
  } else {
    return std::erfc(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_fabs(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    const double p = static_cast<double>(tvb_primal(x.val));
    S r;
    r.val = tvb_ad_fabs(x.val);
    if (p > 0.0) {
      for (int k = 0; k < S::width; ++k) r.dot[k] = x.dot[k];
    } else if (p < 0.0) {
      for (int k = 0; k < S::width; ++k) r.dot[k] = -x.dot[k];
    }
    return r;
  } else {
    return std::fabs(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_floor(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    return S(tvb_ad_floor(x.val));
  } else {
    return std::floor(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_ceil(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    return S(tvb_ad_ceil(x.val));
  } else {
    return std::ceil(x);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_sign(const S &x) {
  if constexpr (DualTraits<S>::is_dual) {
    return S(tvb_ad_sign(x.val));
  } else {
    if (std::isnan(x)) return x;
    return (x > S(0)) ? S(1) : ((x < S(0)) ? S(-1) : S(0));
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_fmin(const S &a, const S &b) {
  if constexpr (DualTraits<S>::is_dual) {
    if (std::isnan(tvb_primal(a))) return a;
    if (std::isnan(tvb_primal(b))) return b;
    return (tvb_primal(a) <= tvb_primal(b)) ? a : b;
  } else {
    if (std::isnan(a)) return a;
    if (std::isnan(b)) return b;
    return std::fmin(a, b);
  }
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_fmax(const S &a, const S &b) {
  if constexpr (DualTraits<S>::is_dual) {
    if (std::isnan(tvb_primal(a))) return a;
    if (std::isnan(tvb_primal(b))) return b;
    return (tvb_primal(a) >= tvb_primal(b)) ? a : b;
  } else {
    if (std::isnan(a)) return a;
    if (std::isnan(b)) return b;
    return std::fmax(a, b);
  }
}

// Mixed scalar fmin / fmax / atan2 / hypot / pow helpers
template <typename A, typename B,
          std::enable_if_t<DualTraits<std::decay_t<A>>::is_dual ||
                               DualTraits<std::decay_t<B>>::is_dual,
                           int> = 0>
[[maybe_unused]] static inline auto tvb_ad_fmin(const A &a, const B &b) {
  using Out = std::conditional_t<(kDualDepth<A> >= kDualDepth<B>), A, B>;
  return tvb_ad_fmin(tvb_cast_scalar<Out>(a), tvb_cast_scalar<Out>(b));
}

template <typename A, typename B,
          std::enable_if_t<DualTraits<std::decay_t<A>>::is_dual ||
                               DualTraits<std::decay_t<B>>::is_dual,
                           int> = 0>
[[maybe_unused]] static inline auto tvb_ad_fmax(const A &a, const B &b) {
  using Out = std::conditional_t<(kDualDepth<A> >= kDualDepth<B>), A, B>;
  return tvb_ad_fmax(tvb_cast_scalar<Out>(a), tvb_cast_scalar<Out>(b));
}

template <typename A, typename B,
          std::enable_if_t<DualTraits<std::decay_t<A>>::is_dual ||
                               DualTraits<std::decay_t<B>>::is_dual,
                           int> = 0>
[[maybe_unused]] static inline auto tvb_ad_atan2(const A &y, const B &x) {
  using Out = std::conditional_t<(kDualDepth<A> >= kDualDepth<B>), A, B>;
  return tvb_ad_atan2(tvb_cast_scalar<Out>(y), tvb_cast_scalar<Out>(x));
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_hypot(const S &a, const S &b) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T v = tvb_ad_hypot(a.val, b.val);
    S r;
    r.val = v;
    if (tvb_primal(v) == 0.0) return r;
    const T inv = T(1) / v;
    for (int k = 0; k < S::width; ++k) {
      r.dot[k] = (a.val * inv) * a.dot[k] + (b.val * inv) * b.dot[k];
    }
    return r;
  } else {
    return std::hypot(a, b);
  }
}

template <typename A, typename B,
          std::enable_if_t<DualTraits<std::decay_t<A>>::is_dual ||
                               DualTraits<std::decay_t<B>>::is_dual,
                           int> = 0>
[[maybe_unused]] static inline auto tvb_ad_hypot(const A &a, const B &b) {
  using Out = std::conditional_t<(kDualDepth<A> >= kDualDepth<B>), A, B>;
  return tvb_ad_hypot(tvb_cast_scalar<Out>(a), tvb_cast_scalar<Out>(b));
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_pow(const S &b, const S &e) {
  if constexpr (DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const T val = tvb_ad_pow(b.val, e.val);
    S r;
    r.val = val;
    const double pb = static_cast<double>(tvb_primal(b.val));
    const double pe = static_cast<double>(tvb_primal(e.val));
    if (pb > 0.0) {
      const T term_b = e.val * tvb_ad_pow(b.val, e.val - T(1));
      const T term_e = val * tvb_ad_log(b.val);
      for (int k = 0; k < S::width; ++k) {
        const T db = is_zero_dual(b.dot[k]) ? T(0) : (term_b * b.dot[k]);
        const T de = is_zero_dual(e.dot[k]) ? T(0) : (term_e * e.dot[k]);
        r.dot[k] = db + de;
      }
    } else if (pb == 0.0) {
      if (pe == 1.0) {
        for (int k = 0; k < S::width; ++k) {
          r.dot[k] = is_zero_dual(e.dot[k]) ? b.dot[k] : T(0);
        }
      }
      return r;
    } else if (std::isfinite(pe) && std::floor(pe) == pe) {
      const T term_b = e.val * tvb_ad_pow(b.val, e.val - T(1));
      for (int k = 0; k < S::width; ++k) {
        if (is_zero_dual(e.dot[k])) {
          r.dot[k] = is_zero_dual(b.dot[k]) ? T(0) : (term_b * b.dot[k]);
        }
      }
    }
    return r;
  } else {
    return std::pow(b, e);
  }
}

template <typename A, typename B,
          std::enable_if_t<DualTraits<std::decay_t<A>>::is_dual ||
                               DualTraits<std::decay_t<B>>::is_dual,
                           int> = 0>
[[maybe_unused]] static inline auto tvb_ad_pow(const A &b, const B &e) {
  using Out = std::conditional_t<(kDualDepth<A> >= kDualDepth<B>), A, B>;
  if constexpr (DualTraits<A>::is_dual && !DualTraits<B>::is_dual &&
                (kDualDepth<A> > kDualDepth<B>)) {
    using T = typename A::value_type;
    const T e_t = tvb_cast_scalar<T>(e);
    const T val = tvb_ad_pow(b.val, e_t);
    A r;
    r.val = val;
    const double pb = static_cast<double>(tvb_primal(b.val));
    const double pe = static_cast<double>(tvb_primal(e));
    if (pe == 0.0) return r;
    if (pb == 0.0) {
      if (pe == 1.0) {
        for (int k = 0; k < A::width; ++k) r.dot[k] = b.dot[k];
      }
      return r;
    }
    if (pb < 0.0 && (!std::isfinite(pe) || std::floor(pe) != pe)) return r;
    const T factor = e_t * tvb_ad_pow(b.val, e_t - T(1));
    for (int k = 0; k < A::width; ++k) {
      r.dot[k] = is_zero_dual(b.dot[k]) ? T(0) : (factor * b.dot[k]);
    }
    return r;
  } else {
    return tvb_ad_pow(tvb_cast_scalar<Out>(b), tvb_cast_scalar<Out>(e));
  }
}

// Guarded Wong-Wang / Deco firing rate: u / (1 - exp(-d * u))
// Removes the 0/0 derivative singularity at d * u == 0 via 4th-order Taylor
// and avoids exp(-d * u) overflow when d * u << 0.
template <typename S>
[[maybe_unused]] static inline S tvb_ad_u_over_neg_expm1(const S &u, const S &d) {
  const double wu = static_cast<double>(tvb_primal(d)) *
                    static_cast<double>(tvb_primal(u));
  constexpr double kTol =
      std::is_same_v<typename DualTraits<std::decay_t<S>>::primal_t, float>
          ? 2e-2
          : 1e-4;
  if (std::fabs(wu) < kTol) {
    const S u2 = u * u;
    const S d3 = d * d * d;
    return (S(1.0) / d) + (S(0.5) * u) + (d * u2) / S(12.0) -
           (d3 * u2 * u2) / S(720.0);
  }
  if (wu < 0.0) {
    const S w = d * u;
    return (u * tvb_ad_exp(w)) / tvb_ad_expm1(w);
  }
  return u / (-tvb_ad_expm1(-(d * u)));
}

template <typename A, typename B,
          std::enable_if_t<!std::is_same_v<std::decay_t<A>, std::decay_t<B>>, int> = 0>
[[maybe_unused]] static inline auto tvb_ad_u_over_neg_expm1(const A &u,
                                                            const B &d) {
  using Out = std::conditional_t<(kDualDepth<A> >= kDualDepth<B>), A, B>;
  return tvb_ad_u_over_neg_expm1(tvb_cast_scalar<Out>(u),
                                 tvb_cast_scalar<Out>(d));
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_py_mod(const S &a, const S &b) {
  const S q = tvb_ad_floor(a / b);
  return a - q * b;
}

template <typename A, typename B,
          std::enable_if_t<!std::is_same_v<std::decay_t<A>, std::decay_t<B>>, int> = 0>
[[maybe_unused]] static inline auto tvb_ad_py_mod(const A &a, const B &b) {
  using Out = std::conditional_t<(kDualDepth<A> >= kDualDepth<B>), A, B>;
  return tvb_ad_py_mod(tvb_cast_scalar<Out>(a), tvb_cast_scalar<Out>(b));
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_py_floordiv(const S &a, const S &b) {
  return tvb_ad_floor(a / b);
}

template <typename A, typename B,
          std::enable_if_t<!std::is_same_v<std::decay_t<A>, std::decay_t<B>>, int> = 0>
[[maybe_unused]] static inline auto tvb_ad_py_floordiv(const A &a, const B &b) {
  using Out = std::conditional_t<(kDualDepth<A> >= kDualDepth<B>), A, B>;
  return tvb_ad_py_floordiv(tvb_cast_scalar<Out>(a), tvb_cast_scalar<Out>(b));
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_log_ratio(const S &a, const S &b) {
  const auto pa = tvb_primal(a);
  const auto pb = tvb_primal(b);
  using P = std::decay_t<decltype(pa)>;
  if (!(pa > P(0) && pb > P(0)) || !is_finite_primal(a) || !is_finite_primal(b)) {
    return tvb_ad_log(a) - tvb_ad_log(b);
  }
  const P pd = pa - pb;
  if (std::fabs(pd) <= P(0.5) * pb) {
    return tvb_ad_log1p((a - b) / b);
  }
  const P q = pa / pb;
  if (std::isfinite(q) && q > P(0)) {
    return tvb_ad_log(a / b);
  }
  return tvb_ad_log(a) - tvb_ad_log(b);
}

template <typename A, typename B,
          std::enable_if_t<!std::is_same_v<std::decay_t<A>, std::decay_t<B>>, int> = 0>
[[maybe_unused]] static inline auto tvb_ad_log_ratio(const A &a, const B &b) {
  using Out = std::conditional_t<(kDualDepth<A> >= kDualDepth<B>), A, B>;
  return tvb_ad_log_ratio(tvb_cast_scalar<Out>(a), tvb_cast_scalar<Out>(b));
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_pos_log_ratio(const S &a, const S &b) {
  if (!is_finite_primal(a) || !is_finite_primal(b)) {
    return tvb_ad_log(a) - tvb_ad_log(b);
  }
  using P = typename DualTraits<S>::primal_t;
  const P kFloor = static_cast<P>(1.0e-6);
  const S floor_s = tvb_cast_scalar<S>(kFloor);
  const S ap = (tvb_primal(a) > kFloor) ? a : floor_s;
  const S bp = (tvb_primal(b) > kFloor) ? b : floor_s;
  const P pap = tvb_primal(ap);
  const P pbp = tvb_primal(bp);
  const P pd = pap - pbp;
  if (std::fabs(pd) <= P(0.5) * pbp) {
    return tvb_ad_log1p((ap - bp) / bp);
  }
  const P q = pap / pbp;
  if (std::isfinite(q) && q > P(0)) {
    return tvb_ad_log(ap / bp);
  }
  return tvb_ad_log(ap) - tvb_ad_log(bp);
}

template <typename A, typename B,
          std::enable_if_t<!std::is_same_v<std::decay_t<A>, std::decay_t<B>>, int> = 0>
[[maybe_unused]] static inline auto tvb_ad_pos_log_ratio(const A &a, const B &b) {
  using Out = std::conditional_t<(kDualDepth<A> >= kDualDepth<B>), A, B>;
  return tvb_ad_pos_log_ratio(tvb_cast_scalar<Out>(a), tvb_cast_scalar<Out>(b));
}

/// @cond
// Strength-reduction helpers usable across float / double / Dual<T, K>
template <typename T>
[[maybe_unused]] static inline T tvb_sq(const T &x) { return x * x; }
template <typename T>
[[maybe_unused]] static inline T tvb_cb(const T &x) { return x * x * x; }
template <typename T>
[[maybe_unused]] static inline T tvb_p4(const T &x) { const T x2 = x * x; return x2 * x2; }
template <typename T>
[[maybe_unused]] static inline T tvb_p5(const T &x) { const T x2 = x * x; return x2 * x2 * x; }
template <typename T>
[[maybe_unused]] static inline T tvb_p6(const T &x) { const T x2 = x * x; return x2 * x2 * x2; }
template <typename T>
[[maybe_unused]] static inline T tvb_p7(const T &x) { const T x2 = x * x; const T x4 = x2 * x2; return x4 * x2 * x; }
template <typename T>
[[maybe_unused]] static inline T tvb_p8(const T &x) { const T x2 = x * x; const T x4 = x2 * x2; return x4 * x4; }
template <typename T>
[[maybe_unused]] static inline T tvb_inv(const T &x) { return T(1.0) / x; }
template <typename T>
[[maybe_unused]] static inline T tvb_inv_sq(const T &x) { return T(1.0) / (x * x); }
/// @endcond

// ---------------------------------------------------------------------------
// Templated POD TvbComplex<Scalar> for Cardano/EpileptorCodim3 AD
// ---------------------------------------------------------------------------

/// @brief Templated POD complex number supporting `Dual` scalars for Cardano/EpileptorCodim3 AD.
/// @tparam Scalar Real scalar or `Dual` type.
template <typename Scalar>
struct TvbComplex {
  /// Real part.
  Scalar re{};
  /// Imaginary part.
  Scalar im{};

  constexpr TvbComplex() = default;
  explicit constexpr TvbComplex(const Scalar &r) : re(r), im{} {}
  constexpr TvbComplex(const Scalar &r, const Scalar &i) : re(r), im(i) {}

  template <typename U,
            std::enable_if_t<std::is_arithmetic_v<std::decay_t<U>> &&
                                 !std::is_same_v<std::decay_t<U>, Scalar>,
                             int> = 0>
  explicit constexpr TvbComplex(const U &r)
      : re(tvb_cast_scalar<Scalar>(r)), im{} {}

  constexpr const Scalar &real() const { return re; }
  constexpr const Scalar &imag() const { return im; }

  constexpr TvbComplex operator+() const { return *this; }
  constexpr TvbComplex operator-() const { return {-re, -im}; }

  TvbComplex &operator+=(const TvbComplex &o) { re += o.re; im += o.im; return *this; }
  TvbComplex &operator-=(const TvbComplex &o) { re -= o.re; im -= o.im; return *this; }
  TvbComplex &operator+=(const Scalar &o) { re += o; return *this; }
  TvbComplex &operator-=(const Scalar &o) { re -= o; return *this; }
  TvbComplex &operator*=(const Scalar &o) { re *= o; im *= o; return *this; }
  TvbComplex &operator/=(const Scalar &o) { re /= o; im /= o; return *this; }
};

template <typename S>
[[maybe_unused]] static inline constexpr TvbComplex<S> operator+(
    const TvbComplex<S> &a, const TvbComplex<S> &b) {
  return {a.re + b.re, a.im + b.im};
}
template <typename S, typename U,
          std::enable_if_t<!DualTraits<std::decay_t<U>>::is_dual ||
                               std::is_same_v<std::decay_t<U>, S> ||
                               kDualDepth<U> <= kDualDepth<S>,
                           int> = 0>
[[maybe_unused]] static inline constexpr TvbComplex<S> operator+(
    const TvbComplex<S> &a, const U &b) {
  return {a.re + tvb_cast_scalar<S>(b), a.im};
}
template <typename U, typename S,
          std::enable_if_t<!DualTraits<std::decay_t<U>>::is_dual ||
                               std::is_same_v<std::decay_t<U>, S> ||
                               kDualDepth<U> <= kDualDepth<S>,
                           int> = 0>
[[maybe_unused]] static inline constexpr TvbComplex<S> operator+(
    const U &a, const TvbComplex<S> &b) {
  return {tvb_cast_scalar<S>(a) + b.re, b.im};
}

template <typename S>
[[maybe_unused]] static inline constexpr TvbComplex<S> operator-(
    const TvbComplex<S> &a, const TvbComplex<S> &b) {
  return {a.re - b.re, a.im - b.im};
}
template <typename S, typename U,
          std::enable_if_t<!DualTraits<std::decay_t<U>>::is_dual ||
                               std::is_same_v<std::decay_t<U>, S> ||
                               kDualDepth<U> <= kDualDepth<S>,
                           int> = 0>
[[maybe_unused]] static inline constexpr TvbComplex<S> operator-(
    const TvbComplex<S> &a, const U &b) {
  return {a.re - tvb_cast_scalar<S>(b), a.im};
}
template <typename U, typename S,
          std::enable_if_t<!DualTraits<std::decay_t<U>>::is_dual ||
                               std::is_same_v<std::decay_t<U>, S> ||
                               kDualDepth<U> <= kDualDepth<S>,
                           int> = 0>
[[maybe_unused]] static inline constexpr TvbComplex<S> operator-(
    const U &a, const TvbComplex<S> &b) {
  return {tvb_cast_scalar<S>(a) - b.re, -b.im};
}

template <typename S>
[[maybe_unused]] static inline constexpr TvbComplex<S> operator*(
    const TvbComplex<S> &a, const TvbComplex<S> &b) {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
template <typename S, typename U,
          std::enable_if_t<!DualTraits<std::decay_t<U>>::is_dual ||
                               std::is_same_v<std::decay_t<U>, S> ||
                               kDualDepth<U> <= kDualDepth<S>,
                           int> = 0>
[[maybe_unused]] static inline constexpr TvbComplex<S> operator*(
    const TvbComplex<S> &a, const U &b) {
  const S sb = tvb_cast_scalar<S>(b);
  return {a.re * sb, a.im * sb};
}
template <typename U, typename S,
          std::enable_if_t<!DualTraits<std::decay_t<U>>::is_dual ||
                               std::is_same_v<std::decay_t<U>, S> ||
                               kDualDepth<U> <= kDualDepth<S>,
                           int> = 0>
[[maybe_unused]] static inline constexpr TvbComplex<S> operator*(
    const U &a, const TvbComplex<S> &b) {
  const S sa = tvb_cast_scalar<S>(a);
  return {sa * b.re, sa * b.im};
}

template <typename S>
[[maybe_unused]] static inline TvbComplex<S> operator/(
    const TvbComplex<S> &a, const TvbComplex<S> &b) {
  if (std::fabs(static_cast<double>(tvb_primal(b.re))) >=
      std::fabs(static_cast<double>(tvb_primal(b.im)))) {
    const S r = b.im / b.re;
    const S d = b.re + b.im * r;
    return {(a.re + a.im * r) / d, (a.im - a.re * r) / d};
  }
  const S r = b.re / b.im;
  const S d = b.im + b.re * r;
  return {(a.re * r + a.im) / d, (a.im * r - a.re) / d};
}
template <typename S, typename U,
          std::enable_if_t<!DualTraits<std::decay_t<U>>::is_dual ||
                               std::is_same_v<std::decay_t<U>, S> ||
                               kDualDepth<U> <= kDualDepth<S>,
                           int> = 0>
[[maybe_unused]] static inline constexpr TvbComplex<S> operator/(
    const TvbComplex<S> &a, const U &b) {
  const S sb = tvb_cast_scalar<S>(b);
  return {a.re / sb, a.im / sb};
}
template <typename U, typename S,
          std::enable_if_t<!DualTraits<std::decay_t<U>>::is_dual ||
                               std::is_same_v<std::decay_t<U>, S> ||
                               kDualDepth<U> <= kDualDepth<S>,
                           int> = 0>
[[maybe_unused]] static inline TvbComplex<S> operator/(
    const U &a, const TvbComplex<S> &b) {
  return TvbComplex<S>(tvb_cast_scalar<S>(a), S(0)) / b;
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_real(const TvbComplex<S> &v) { return v.re; }
template <typename S>
[[maybe_unused]] static inline S tvb_ad_real(const S &v) { return v; }
template <typename S>
[[maybe_unused]] static inline S tvb_ad_imag(const TvbComplex<S> &v) { return v.im; }
template <typename S>
[[maybe_unused]] static inline S tvb_ad_imag(const S &) { return S(0); }

template <typename TargetS>
[[maybe_unused]] static inline TvbComplex<TargetS> tvb_cplx(const TargetS &v) {
  return {v, TargetS(0)};
}
template <typename TargetS>
[[maybe_unused]] static inline TvbComplex<TargetS> tvb_cplx(
    const TvbComplex<TargetS> &v) {
  return v;
}
template <typename TargetS, typename U,
          std::enable_if_t<!std::is_same_v<std::decay_t<U>, TargetS> &&
                               !std::is_same_v<std::decay_t<U>, TvbComplex<TargetS>>,
                           int> = 0>
[[maybe_unused]] static inline TvbComplex<TargetS> tvb_cplx(const U &v) {
  return {tvb_cast_scalar<TargetS>(v), TargetS(0)};
}

template <typename S>
[[maybe_unused]] static inline bool tvb_ad_bool(const S &v) {
  return static_cast<double>(tvb_primal(v)) != 0.0;
}
template <typename S>
[[maybe_unused]] static inline bool tvb_ad_bool(const TvbComplex<S> &v) {
  return static_cast<double>(tvb_primal(v.re)) != 0.0 ||
         static_cast<double>(tvb_primal(v.im)) != 0.0;
}

template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_sel_c(
    bool cond, const TvbComplex<S> &a, const TvbComplex<S> &b) {
  return cond ? a : b;
}

template <typename S>
[[maybe_unused]] static inline S tvb_ad_cabs(const TvbComplex<S> &v) {
  return tvb_ad_hypot(v.re, v.im);
}
template <typename S>
[[maybe_unused]] static inline S tvb_ad_carg(const TvbComplex<S> &v) {
  return tvb_ad_atan2(canonicalize_signed_zero(v.im), v.re);
}

template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_csqrt(const TvbComplex<S> &z) {
  const double pr = static_cast<double>(tvb_primal(z.re));
  const double pi = static_cast<double>(tvb_primal(z.im));
  if (pi == 0.0 && tvb_primal(z.im) == 0.0) {
    bool im_zero_dot = true;
    if constexpr (DualTraits<S>::is_dual) {
      for (int k = 0; k < S::width; ++k) {
        if (!is_zero_dual(z.im.dot[k])) im_zero_dot = false;
      }
    }
    if (im_zero_dot) {
      if (pr >= 0.0) return {tvb_ad_sqrt(z.re), S(0)};
      return {S(0), tvb_ad_sqrt(-z.re)};
    }
  }
  const S im_canon = canonicalize_signed_zero(z.im);
  const S r = tvb_ad_hypot(z.re, im_canon);
  if (pr >= 0.0) {
    const S u = tvb_ad_sqrt(S(0.5) * (r + z.re));
    if (tvb_primal(u) == 0.0) return {S(0), S(0)};
    return {u, im_canon / (S(2.0) * u)};
  }
  S v = tvb_ad_sqrt(S(0.5) * (r - z.re));
  if (pi < 0.0) v = -v;
  if (tvb_primal(v) == 0.0) return {S(0), S(0)};
  return {im_canon / (S(2.0) * v), v};
}

template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_cexp(const TvbComplex<S> &z) {
  const S er = tvb_ad_exp(z.re);
  return {er * tvb_ad_cos(z.im), er * tvb_ad_sin(z.im)};
}

template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_clog(const TvbComplex<S> &z) {
  const S im_canon = canonicalize_signed_zero(z.im);
  return {tvb_ad_log(tvb_ad_hypot(z.re, im_canon)),
          tvb_ad_atan2(im_canon, z.re)};
}

template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_cpow(const TvbComplex<S> &b_in,
                                                         const S &e) {
  const double br = static_cast<double>(tvb_primal(b_in.re));
  const double bi = static_cast<double>(tvb_primal(b_in.im));
  const double pe = static_cast<double>(tvb_primal(e));
  if (br == 0.0 && bi == 0.0) {
    if (pe == 0.0) return {S(1), S(0)};
    if (pe == 1.0 && is_zero_dual(e - S(1))) return b_in;
    return {S(0), S(0)};
  }
  const S im_canon = canonicalize_signed_zero(b_in.im);
  const S r = tvb_ad_hypot(b_in.re, im_canon);
  const S th = tvb_ad_atan2(im_canon, b_in.re);
  const S rn = tvb_ad_pow(r, e);
  const S ang = th * e;
  return {rn * tvb_ad_cos(ang), rn * tvb_ad_sin(ang)};
}

template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_cpow(const TvbComplex<S> &b,
                                                         const TvbComplex<S> &e) {
  const double pe_im = static_cast<double>(tvb_primal(e.im));
  if (pe_im == 0.0) {
    bool im_zero_dot = true;
    if constexpr (DualTraits<S>::is_dual) {
      for (int k = 0; k < S::width; ++k) {
        if (!is_zero_dual(e.im.dot[k])) im_zero_dot = false;
      }
    }
    if (im_zero_dot) return tvb_ad_cpow(b, e.re);
  }
  const double br = static_cast<double>(tvb_primal(b.re));
  const double bi = static_cast<double>(tvb_primal(b.im));
  if (br == 0.0 && bi == 0.0 && static_cast<double>(tvb_primal(e.re)) > 0.0) {
    return {S(0), S(0)};
  }
  return tvb_ad_cexp(e * tvb_ad_clog(b));
}

template <typename S, typename U,
          std::enable_if_t<std::is_arithmetic_v<std::decay_t<U>>, int> = 0>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_cpow(const TvbComplex<S> &b,
                                                         const U &e) {
  return tvb_ad_cpow(b, tvb_cast_scalar<S>(e));
}

template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_csin(const TvbComplex<S> &z) {
  return {tvb_ad_sin(z.re) * tvb_ad_cosh(z.im),
          tvb_ad_cos(z.re) * tvb_ad_sinh(z.im)};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_ccos(const TvbComplex<S> &z) {
  return {tvb_ad_cos(z.re) * tvb_ad_cosh(z.im),
          -tvb_ad_sin(z.re) * tvb_ad_sinh(z.im)};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_ctan(const TvbComplex<S> &z) {
  return tvb_ad_csin(z) / tvb_ad_ccos(z);
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_csinh(const TvbComplex<S> &z) {
  return {tvb_ad_sinh(z.re) * tvb_ad_cos(z.im),
          tvb_ad_cosh(z.re) * tvb_ad_sin(z.im)};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_ccosh(const TvbComplex<S> &z) {
  return {tvb_ad_cosh(z.re) * tvb_ad_cos(z.im),
          tvb_ad_sinh(z.re) * tvb_ad_sin(z.im)};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_ctanh(const TvbComplex<S> &z) {
  return tvb_ad_csinh(z) / tvb_ad_ccosh(z);
}

template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_casin(const TvbComplex<S> &z) {
  const TvbComplex<S> iz(-z.im, z.re);
  const TvbComplex<S> w = tvb_ad_clog(iz + tvb_ad_csqrt(S(1.0) - z * z));
  return {w.im, -w.re};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_cacos(const TvbComplex<S> &z) {
  const TvbComplex<S> s = tvb_ad_casin(z);
  return {S(0.5 * kPiD) - s.re, -s.im};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_catan(const TvbComplex<S> &z) {
  const TvbComplex<S> num(z.re, S(1.0) + z.im);
  const TvbComplex<S> den(-z.re, S(1.0) - z.im);
  const TvbComplex<S> l = tvb_ad_clog(num / den);
  return {S(-0.5) * l.im, S(0.5) * l.re};
}

// Mixed complex/real helper overloads mirroring tvb::gen
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_clog10(const TvbComplex<S> &z) {
  constexpr double kInvLn10 = 0.434294481903251827651128918916605082;
  const TvbComplex<S> l = tvb_ad_clog(z);
  const S s = tvb_cast_scalar<S>(kInvLn10);
  return {l.re * s, l.im * s};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_log1p_c(const TvbComplex<S> &v) {
  const S p1 = S(1.0) + v.re;
  return {tvb_ad_log(tvb_ad_hypot(p1, v.im)), tvb_ad_atan2(v.im, p1)};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_log1p_c(const S &v) {
  if (static_cast<double>(tvb_primal(v)) >= -1.0) {
    return {tvb_ad_log1p(v), S(0)};
  }
  return {tvb_ad_log(S(-1.0) - v), tvb_cast_scalar<S>(kPiD)};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_expm1_c(const TvbComplex<S> &v) {
  const S s = tvb_ad_sin(S(0.5) * v.im);
  const S re = tvb_ad_expm1(v.re) * tvb_ad_cos(v.im) - S(2.0) * s * s;
  const S im = tvb_ad_exp(v.re) * tvb_ad_sin(v.im);
  return {re, im};
}
template <typename S>
[[maybe_unused]] static inline S tvb_ad_expm1_c(const S &v) {
  return tvb_ad_expm1(v);
}
template <typename S>
[[maybe_unused]] static inline S tvb_ad_sign_c(const TvbComplex<S> &v) {
  return tvb_ad_sign(v.re);
}
template <typename S>
[[maybe_unused]] static inline S tvb_ad_sign_c(const S &v) {
  return tvb_ad_sign(v);
}
template <typename S>
[[maybe_unused]] static inline S tvb_ad_floor_c(const TvbComplex<S> &v) {
  return tvb_ad_floor(v.re);
}
template <typename S>
[[maybe_unused]] static inline S tvb_ad_floor_c(const S &v) {
  return tvb_ad_floor(v);
}
template <typename S>
[[maybe_unused]] static inline S tvb_ad_ceil_c(const TvbComplex<S> &v) {
  return tvb_ad_ceil(v.re);
}
template <typename S>
[[maybe_unused]] static inline S tvb_ad_ceil_c(const S &v) {
  return tvb_ad_ceil(v);
}
template <typename A, typename B>
[[maybe_unused]] static inline auto tvb_ad_fmin_c(const A &a, const B &b) {
  return tvb_ad_fmin(tvb_ad_real(a), tvb_ad_real(b));
}
template <typename A, typename B>
[[maybe_unused]] static inline auto tvb_ad_fmax_c(const A &a, const B &b) {
  return tvb_ad_fmax(tvb_ad_real(a), tvb_ad_real(b));
}
template <typename A, typename B>
[[maybe_unused]] static inline auto tvb_ad_hypot_c(const A &a, const B &b) {
  return tvb_ad_hypot(tvb_ad_real(a), tvb_ad_real(b));
}
template <typename A, typename B>
[[maybe_unused]] static inline auto tvb_ad_atan2_c(const A &y, const B &x) {
  return tvb_ad_atan2(tvb_ad_real(y), tvb_ad_real(x));
}
template <typename S>
[[maybe_unused]] static inline S tvb_ad_cbrt_c(const TvbComplex<S> &v) {
  return tvb_ad_cbrt(v.re);
}
template <typename S>
[[maybe_unused]] static inline S tvb_ad_cbrt_c(const S &v) {
  return tvb_ad_cbrt(v);
}
template <typename S>
[[maybe_unused]] static inline S tvb_ad_erf_c(const TvbComplex<S> &v) {
  return tvb_ad_erf(v.re);
}
template <typename S>
[[maybe_unused]] static inline S tvb_ad_erf_c(const S &v) {
  return tvb_ad_erf(v);
}
template <typename S>
[[maybe_unused]] static inline S tvb_ad_erfc_c(const TvbComplex<S> &v) {
  return tvb_ad_erfc(v.re);
}
template <typename S>
[[maybe_unused]] static inline S tvb_ad_erfc_c(const S &v) {
  return tvb_ad_erfc(v);
}
template <typename S, typename E>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_pow(
    const TvbComplex<S> &b, const E &e) {
  return tvb_ad_cpow(b, e);
}
template <typename B, typename S,
          std::enable_if_t<std::is_arithmetic_v<std::decay_t<B>> ||
                               std::is_same_v<std::decay_t<B>, S>,
                           int> = 0>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_pow(
    const B &b, const TvbComplex<S> &e) {
  return tvb_ad_cpow(tvb_cplx<S>(b), e);
}

// Single-arg wrappers for complex mode when passed real Scalar
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_csqrt(const S &x) {
  return tvb_ad_csqrt(TvbComplex<S>(x, S(0)));
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_cexp(const S &x) {
  return {tvb_ad_exp(x), S(0)};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_clog(const S &x) {
  return tvb_ad_clog(TvbComplex<S>(x, S(0)));
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_csin(const S &x) {
  return {tvb_ad_sin(x), S(0)};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_ccos(const S &x) {
  return {tvb_ad_cos(x), S(0)};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_ctan(const S &x) {
  return {tvb_ad_tan(x), S(0)};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_csinh(const S &x) {
  return {tvb_ad_sinh(x), S(0)};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_ccosh(const S &x) {
  return {tvb_ad_cosh(x), S(0)};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_ctanh(const S &x) {
  return {tvb_ad_tanh(x), S(0)};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_casin(const S &x) {
  return tvb_ad_casin(TvbComplex<S>(x, S(0)));
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_cacos(const S &x) {
  return tvb_ad_cacos(TvbComplex<S>(x, S(0)));
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_catan(const S &x) {
  return {tvb_ad_atan(x), S(0)};
}
template <typename S>
[[maybe_unused]] static inline TvbComplex<S> tvb_ad_clog10(const S &x) {
  return tvb_ad_clog10(TvbComplex<S>(x, S(0)));
}
template <typename S>
[[maybe_unused]] static inline S tvb_ad_cabs(const S &x) {
  return tvb_ad_fabs(x);
}
template <typename S>
[[maybe_unused]] static inline S tvb_ad_carg(const S &x) {
  return tvb_ad_atan2(S(0), x);
}

/// @}

}  // namespace tvb::ad
