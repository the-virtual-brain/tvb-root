#pragma once
/// @file tvb_priors.hpp
/// @brief Pure C++17 native prior distributions, analytic bijections/derivatives,
///        and deterministic counter-based Philox4x32 sampling for TVB SBI / CDE inference.
///
/// Symbols live in `namespace tvb::infer` and are grouped under `@ingroup tvb_fit`.
/// Zero Python / nanobind / Boost dependencies; compiles cleanly with GCC, Clang,
/// AppleClang, MSVC, and Emscripten wasm32.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/tvb_rng.hpp"

/// @cond
#ifndef TVB_M_PI
#define TVB_M_PI 3.14159265358979323846
#endif

#ifndef TVB_M_SQRT1_2
#define TVB_M_SQRT1_2 0.70710678118654752440
#endif
/// @endcond

namespace tvb {
namespace infer {

/// @addtogroup tvb_fit
/// @{

/// @brief Marginal prior distribution family supported by @ref tvb::infer::PriorSpec1D.
enum class PriorKind : uint32_t {
  BoxUniform = 0,       ///< Uniform distribution on `(low, high)`.
  Gamma = 1,            ///< Gamma(shape=param_a, rate=param_b) on `(0, inf)`.
  LogNormal = 2,        ///< LogNormal(mu=param_a, sigma=param_b) on `(0, inf)`.
  Normal = 3,           ///< Normal(mu=param_a, sigma=param_b) on `(-inf, inf)`.
  TruncatedNormal = 4,  ///< Normal(mu=param_a, sigma=param_b) truncated to `(low, high)`.
};

/// @brief Smooth parameter transform applied prior to simulation parameter injection.
enum class ParamTransformKind : uint32_t {
  Identity = 0,  ///< Identity map `phys = theta`.
  Exp = 1,       ///< Exponential map `phys = exp(theta)`.
  Softplus = 2,  ///< Softplus map `phys = log(1 + exp(theta))`.
};

/// @brief Return `true` if @p k is a valid @ref PriorKind enumerator.
/// @param k Prior family enumerator.
/// @return `true` if valid.
inline bool is_valid_prior_kind(PriorKind k) {
  switch (k) {
    case PriorKind::BoxUniform:
    case PriorKind::Gamma:
    case PriorKind::LogNormal:
    case PriorKind::Normal:
    case PriorKind::TruncatedNormal:
      return true;
  }
  return false;
}

/// @brief Return `true` if @p k is a valid @ref ParamTransformKind enumerator.
/// @param k Transform kind enumerator.
/// @return `true` if valid.
inline bool is_valid_param_transform_kind(ParamTransformKind k) {
  switch (k) {
    case ParamTransformKind::Identity:
    case ParamTransformKind::Exp:
    case ParamTransformKind::Softplus:
      return true;
  }
  return false;
}

/// @brief Forward parameter transform `theta -> physical`.
/// @param k Transform family.
/// @param theta Unconstrained or prior-space value.
/// @return Transformed physical parameter value.
/// @throws std::invalid_argument If @p k is invalid.
inline double apply_param_transform(ParamTransformKind k, double theta) {
  switch (k) {
    case ParamTransformKind::Identity:
      return theta;
    case ParamTransformKind::Exp:
      return std::exp(theta);
    case ParamTransformKind::Softplus:
      if (theta > 32.0) return theta;
      if (theta < -32.0) return std::exp(theta);
      return std::log1p(std::exp(theta));
  }
  throw std::invalid_argument("apply_param_transform: invalid transform kind");
}

/// @brief Inverse parameter transform `physical -> theta`.
/// @param k Transform family.
/// @param phys Positive (for `Exp`/`Softplus`) physical parameter value.
/// @return Prior-space value.
/// @throws std::invalid_argument If @p phys <= 0 for `Exp`/`Softplus` or @p k is invalid.
inline double inverse_param_transform(ParamTransformKind k, double phys) {
  switch (k) {
    case ParamTransformKind::Identity:
      return phys;
    case ParamTransformKind::Exp:
      if (!(phys > 0.0)) {
        throw std::invalid_argument(
            "inverse_param_transform(Exp): value must be > 0");
      }
      return std::log(phys);
    case ParamTransformKind::Softplus:
      if (!(phys > 0.0)) {
        throw std::invalid_argument(
            "inverse_param_transform(Softplus): value must be > 0");
      }
      if (phys > 32.0) return phys;
      return std::log(std::expm1(phys));
  }
  throw std::invalid_argument(
      "inverse_param_transform: invalid transform kind");
}

namespace prior_detail {

inline double u64_to_open_uniform01(uint64_t x) {
  // Strictly inside (0, 1): 53-bit midpoint spacing [2^-54, 1 - 2^-54].
  constexpr double kInvTwo53 = 1.0 / 9007199254740992.0;
  return (static_cast<double>(x >> 11) + 0.5) * kInvTwo53;
}

inline std::pair<double, double> philox_open_uniform_pair(
    std::array<uint32_t, 4> ctr, std::array<uint32_t, 2> key) {
  const auto w = tvb::philox4x32_10(ctr, key);
  const uint64_t lo64 =
      static_cast<uint64_t>(w[0]) | (static_cast<uint64_t>(w[1]) << 32);
  const uint64_t hi64 =
      static_cast<uint64_t>(w[2]) | (static_cast<uint64_t>(w[3]) << 32);
  return {u64_to_open_uniform01(lo64), u64_to_open_uniform01(hi64)};
}

inline double philox_standard_normal(std::array<uint32_t, 4> ctr,
                                     std::array<uint32_t, 2> key) {
  const auto uv = philox_open_uniform_pair(ctr, key);
  const double r = std::sqrt(-2.0 * std::log(uv.first));
  const double theta = 2.0 * TVB_M_PI * uv.second;
  return r * std::cos(theta);
}

inline double norm_pdf(double z) {
  constexpr double kInvSqrt2Pi = 0.39894228040143267794;
  return kInvSqrt2Pi * std::exp(-0.5 * z * z);
}

inline double log_norm_pdf(double z) {
  constexpr double kHalfLog2Pi = 0.91893853320467274178;
  if (std::fabs(z) > 1e154) {
    return -std::numeric_limits<double>::infinity();
  }
  return -kHalfLog2Pi - 0.5 * z * z;
}

inline double norm_cdf(double z) {
  return 0.5 * std::erfc(-z * TVB_M_SQRT1_2);
}

inline double asymptotic_mills_factor(double z) {
  const double inv_z = 1.0 / z;
  const double inv_z2 = inv_z * inv_z;
  const double mills =
      1.0 -
      inv_z2 *
          (1.0 -
           inv_z2 *
               (3.0 - inv_z2 * (15.0 - inv_z2 * (105.0 - inv_z2 * 945.0))));
  return std::max(1e-300, mills);
}

inline double log_norm_cdf(double z) {
  if (std::isnan(z)) return z;
  if (z >= -10.0) {
    return std::log(norm_cdf(z));
  }
  if (!std::isfinite(z)) {
    return -std::numeric_limits<double>::infinity();
  }
  const double lpdf = log_norm_pdf(z);
  if (!std::isfinite(lpdf)) {
    return -std::numeric_limits<double>::infinity();
  }
  // Asymptotic log Mills ratio for deep negative tails.
  const double mills = asymptotic_mills_factor(z);
  return lpdf - std::log(-z) + std::log(mills);
}

inline double log_norm_cdf_diff(double alpha, double beta) {
  if (!(alpha < beta)) {
    return -std::numeric_limits<double>::infinity();
  }
  double diff = 0.0;
  if (alpha >= 0.0) {
    diff = 0.5 * (std::erfc(alpha * TVB_M_SQRT1_2) -
                  std::erfc(beta * TVB_M_SQRT1_2));
  } else if (beta <= 0.0) {
    diff = 0.5 * (std::erfc(-beta * TVB_M_SQRT1_2) -
                  std::erfc(-alpha * TVB_M_SQRT1_2));
  } else {
    diff = 0.5 * (std::erf(beta * TVB_M_SQRT1_2) -
                  std::erf(alpha * TVB_M_SQRT1_2));
  }
  if (diff > 1e-300 && std::isfinite(diff)) {
    return std::log(diff);
  }
  // Far-tail asymptotic log difference using symmetry Phi(b)-Phi(a) = Phi(-a)-Phi(-b)
  double a = alpha;
  double b = beta;
  if (a > 0.0) {
    const double tmp_a = -b;
    const double tmp_b = -a;
    a = tmp_a;
    b = tmp_b;
  }
  const double lcb = log_norm_cdf(b);
  if (!std::isfinite(lcb)) {
    return -std::numeric_limits<double>::infinity();
  }
  const double lca = log_norm_cdf(a);
  if (!std::isfinite(lca)) {
    return lcb;
  }
  const double delta = lca - lcb;
  if (!std::isfinite(delta)) {
    return (delta < 0.0) ? lcb : -std::numeric_limits<double>::infinity();
  }
  if (delta >= 0.0) {
    return -std::numeric_limits<double>::infinity();
  }
  if (delta > -1e-12) {
    return lcb + std::log(std::max(1e-300, -std::expm1(delta)));
  }
  return lcb + std::log1p(-std::exp(delta));
}

// High-accuracy inverse standard normal CDF (Wichura AS241 + Halley refinement).
inline double inv_norm_cdf(double p) {
  if (!(p > 0.0 && p < 1.0)) {
    if (p <= 0.0) return -std::numeric_limits<double>::infinity();
    if (p >= 1.0) return std::numeric_limits<double>::infinity();
    return std::numeric_limits<double>::quiet_NaN();
  }
  const double q = p - 0.5;
  double x = 0.0;
  if (std::fabs(q) <= 0.425) {
    const double r = 0.180625 - q * q;
    const double num =
        (((((((2.5090809287301226727e3 * r + 3.3430575583588128105e4) * r +
              6.7265770927008700853e4) *
                 r +
             4.5921953931549871457e4) *
                r +
            1.3731693765509461125e4) *
               r +
           1.9715909503065514427e3) *
              r +
          1.3314166789178437745e2) *
             r +
         3.3871328727963666080e0);
    const double den =
        (((((((5.2264952788528545610e3 * r + 2.8729085735721942674e4) * r +
              3.9307895800092710610e4) *
                 r +
             2.1213794301586595867e4) *
                r +
            5.3941960214247511077e3) *
               r +
           6.8718700749205790830e2) *
              r +
          4.2313330701600911252e1) *
             r +
         1.0);
    x = q * num / den;
  } else {
    double r = (q < 0.0) ? p : (1.0 - p);
    r = std::sqrt(-std::log(r));
    if (r <= 5.0) {
      const double s = r - 1.6;
      const double num =
          (((((((7.74545014278341407640e-4 * s + 2.27238449892691845833e-2) *
                    s +
                2.41780725177450611770e-1) *
                   s +
               1.27045825245236838258e0) *
                  s +
              3.64784832476320460504e0) *
                 s +
             5.76949722146069140550e0) *
                s +
            4.63033784615654529590e0) *
               s +
           1.42343711074968357734e0);
      const double den =
          (((((((1.05075007164441684324e-9 * s + 5.47593808499534494600e-4) *
                    s +
                1.51986665636164571966e-2) *
                   s +
               1.48103976427480074590e-1) *
                  s +
              6.89767334985100004550e-1) *
                 s +
             1.67638483018380384930e0) *
                s +
            2.05319162663775882187e0) *
               s +
           1.0);
      x = num / den;
    } else {
      const double s = r - 5.0;
      const double num =
          (((((((2.01033439929228813265e-7 * s + 2.71155556874348757815e-5) *
                    s +
                1.24266094738807843860e-3) *
                   s +
               2.65321895265761230930e-2) *
                  s +
              2.96560571828504891230e-1) *
                 s +
             1.78482653991729133580e0) *
                s +
            5.46378491116411436990e0) *
               s +
           6.65790464350110377720e0);
      const double den =
          (((((((2.04426310338993978564e-15 * s + 1.42151175831644588870e-7) *
                    s +
                1.84631831751005468180e-5) *
                   s +
               7.86869131145613259100e-4) *
                  s +
              1.48753612908506148525e-2) *
                 s +
             1.36929880922735805310e-1) *
                s +
            5.99832206555887937690e-1) *
               s +
           1.0);
      x = num / den;
    }
    if (q < 0.0) x = -x;
  }

  // Two Halley-Newton steps to achieve full 53-bit double precision.
  for (int it = 0; it < 2; ++it) {
    const double err = norm_cdf(x) - p;
    const double pdf = norm_pdf(x);
    if (pdf > 0.0) {
      const double h = err / pdf;
      x -= h / (1.0 - 0.5 * x * h);
    }
  }
  return x;
}

inline double stable_sigmoid(double u) {
  if (u >= 0.0) {
    return 1.0 / (1.0 + std::exp(-u));
  }
  const double eu = std::exp(u);
  return eu / (1.0 + eu);
}

inline void append_u32(std::vector<uint8_t> &out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

inline void append_u64(std::vector<uint8_t> &out, uint64_t v) {
  for (int b = 0; b < 8; ++b) {
    out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xFFu));
  }
}

inline void append_f64(std::vector<uint8_t> &out, double d) {
  uint64_t bits = 0u;
  std::memcpy(&bits, &d, sizeof(double));
  append_u64(out, bits);
}

inline uint32_t read_u32(const uint8_t *data, size_t len, size_t &off,
                         const char *ctx) {
  if (4u > len - off) {
    throw std::invalid_argument(
        std::string("ProductPrior::deserialize: truncated while reading ") +
        ctx);
  }
  const uint32_t v = static_cast<uint32_t>(data[off]) |
                     (static_cast<uint32_t>(data[off + 1u]) << 8) |
                     (static_cast<uint32_t>(data[off + 2u]) << 16) |
                     (static_cast<uint32_t>(data[off + 3u]) << 24);
  off += 4u;
  return v;
}

inline uint64_t read_u64(const uint8_t *data, size_t len, size_t &off,
                         const char *ctx) {
  if (8u > len - off) {
    throw std::invalid_argument(
        std::string("ProductPrior::deserialize: truncated while reading ") +
        ctx);
  }
  uint64_t v = 0u;
  for (int b = 0; b < 8; ++b) {
    v |= static_cast<uint64_t>(data[off + static_cast<size_t>(b)]) << (8 * b);
  }
  off += 8u;
  return v;
}

inline double read_f64(const uint8_t *data, size_t len, size_t &off,
                       const char *ctx) {
  const uint64_t bits = read_u64(data, len, off, ctx);
  double d = 0.0;
  std::memcpy(&d, &bits, sizeof(double));
  return d;
}

}  // namespace prior_detail

/// @brief Univariate marginal prior specification with analytic density, gradients,
///        unconstrained bijections, and Philox4x32 sampling.
struct PriorSpec1D {
  /// Marginal prior distribution family.
  PriorKind kind = PriorKind::BoxUniform;
  /// Gamma shape `alpha`, or Normal/LogNormal/TruncatedNormal location `mu`.
  double param_a = 0.0;  // Gamma: shape (alpha); (Log)Normal/TruncNormal: mu
  /// Gamma rate `beta`, or Normal/LogNormal/TruncatedNormal scale `sigma`.
  double param_b = 1.0;  // Gamma: rate (beta);   (Log)Normal/TruncNormal: sigma
  /// Lower truncation/support bound for BoxUniform and TruncatedNormal.
  double low = 0.0;      // BoxUniform / TruncatedNormal lower bound
  /// Upper truncation/support bound for BoxUniform and TruncatedNormal.
  double high = 1.0;     // BoxUniform / TruncatedNormal upper bound
  /// Optional parameter transform applied prior to simulation injection.
  ParamTransformKind transform_kind = ParamTransformKind::Identity;
  /// Optional parameter name.
  std::string name;

  /// @brief Construct a validated `BoxUniform(low_, high_)` prior.
  /// @param low_ Lower support bound.
  /// @param high_ Upper support bound (`> low_`).
  /// @param name_ Optional parameter name.
  /// @param tk Optional parameter transform kind.
  /// @param require_f32_interior Require at least one strictly interior float32 value.
  /// @return Validated @ref PriorSpec1D.
  static PriorSpec1D box_uniform(
      double low_, double high_, std::string name_ = "",
      ParamTransformKind tk = ParamTransformKind::Identity,
      bool require_f32_interior = true) {
    PriorSpec1D p;
    p.kind = PriorKind::BoxUniform;
    p.low = low_;
    p.high = high_;
    p.transform_kind = tk;
    p.name = std::move(name_);
    p.validate(require_f32_interior);
    return p;
  }

  /// @brief Construct a validated `Gamma(shape_, rate_)` prior.
  /// @param shape_ Gamma shape parameter (`alpha > 0`).
  /// @param rate_ Gamma rate parameter (`beta > 0`).
  /// @param name_ Optional parameter name.
  /// @param tk Optional parameter transform kind.
  /// @return Validated @ref PriorSpec1D.
  static PriorSpec1D gamma(
      double shape_, double rate_, std::string name_ = "",
      ParamTransformKind tk = ParamTransformKind::Identity) {
    PriorSpec1D p;
    p.kind = PriorKind::Gamma;
    p.param_a = shape_;
    p.param_b = rate_;
    p.transform_kind = tk;
    p.name = std::move(name_);
    p.validate();
    return p;
  }

  /// @brief Construct a validated `LogNormal(mu_, sigma_)` prior.
  /// @param mu_ Log-space mean.
  /// @param sigma_ Log-space standard deviation (`> 0`).
  /// @param name_ Optional parameter name.
  /// @param tk Optional parameter transform kind.
  /// @return Validated @ref PriorSpec1D.
  static PriorSpec1D log_normal(
      double mu_, double sigma_, std::string name_ = "",
      ParamTransformKind tk = ParamTransformKind::Identity) {
    PriorSpec1D p;
    p.kind = PriorKind::LogNormal;
    p.param_a = mu_;
    p.param_b = sigma_;
    p.transform_kind = tk;
    p.name = std::move(name_);
    p.validate();
    return p;
  }

  /// @brief Construct a validated `Normal(mu_, sigma_)` prior.
  /// @param mu_ Mean location parameter.
  /// @param sigma_ Standard deviation (`> 0`).
  /// @param name_ Optional parameter name.
  /// @param tk Optional parameter transform kind.
  /// @return Validated @ref PriorSpec1D.
  static PriorSpec1D normal(
      double mu_, double sigma_, std::string name_ = "",
      ParamTransformKind tk = ParamTransformKind::Identity) {
    PriorSpec1D p;
    p.kind = PriorKind::Normal;
    p.param_a = mu_;
    p.param_b = sigma_;
    p.transform_kind = tk;
    p.name = std::move(name_);
    p.validate();
    return p;
  }

  /// @brief Construct a validated `TruncatedNormal(mu_, sigma_, low_, high_)` prior.
  /// @param mu_ Untruncated Normal mean.
  /// @param sigma_ Untruncated Normal standard deviation (`> 0`).
  /// @param low_ Lower truncation bound.
  /// @param high_ Upper truncation bound (`> low_`).
  /// @param name_ Optional parameter name.
  /// @param tk Optional parameter transform kind.
  /// @param require_f32_interior Require at least one strictly interior float32 value.
  /// @return Validated @ref PriorSpec1D.
  static PriorSpec1D truncated_normal(
      double mu_, double sigma_, double low_, double high_,
      std::string name_ = "",
      ParamTransformKind tk = ParamTransformKind::Identity,
      bool require_f32_interior = true) {
    PriorSpec1D p;
    p.kind = PriorKind::TruncatedNormal;
    p.param_a = mu_;
    p.param_b = sigma_;
    p.low = low_;
    p.high = high_;
    p.transform_kind = tk;
    p.name = std::move(name_);
    p.validate(require_f32_interior);
    return p;
  }

  /// @brief Return `true` if open interval `(lo, hi)` contains at least one finite float32 value.
  /// @param lo Lower interval bound.
  /// @param hi Upper interval bound.
  /// @return `true` if a strictly interior float32 exists.
  static bool has_interior_f32(double lo, double hi) {
    constexpr double fmax =
        static_cast<double>(std::numeric_limits<float>::max());
    if (!std::isfinite(lo) || !std::isfinite(hi) || !(lo < hi)) return false;
    if (lo >= fmax || hi <= -fmax) return false;
    float cand = (lo < -fmax) ? -std::numeric_limits<float>::max()
                              : static_cast<float>(lo);
    if (static_cast<double>(cand) <= lo) {
      cand = std::nextafterf(cand, std::numeric_limits<float>::infinity());
    }
    return std::isfinite(cand) && static_cast<double>(cand) < hi;
  }

  /// @brief Validate prior hyperparameters requiring float32 interior support.
  void validate_f32_support() const { validate(true); }

  /// @brief Validate prior hyperparameters and support bounds.
  /// @param require_f32_interior Require strictly interior float32 value for bounded intervals.
  /// @throws std::invalid_argument On invalid hyperparameters or degenerate support.
  void validate(bool require_f32_interior = true) const {
    if (!is_valid_prior_kind(kind)) {
      throw std::invalid_argument("PriorSpec1D: invalid PriorKind");
    }
    if (!is_valid_param_transform_kind(transform_kind)) {
      throw std::invalid_argument("PriorSpec1D: invalid ParamTransformKind");
    }
    switch (kind) {
      case PriorKind::BoxUniform:
        if (!std::isfinite(low) || !std::isfinite(high) || !(low < high) ||
            !std::isfinite(high - low)) {
          throw std::invalid_argument(
              "PriorSpec1D(BoxUniform): require finite low < high and finite "
              "(high - low)");
        }
        if (require_f32_interior) {
          if (!has_interior_f32(low, high)) {
            throw std::invalid_argument(
                "PriorSpec1D(BoxUniform): interval (low, high) has no strictly interior float32 value");
          }
        } else {
          if (!(std::nextafter(low, std::numeric_limits<double>::infinity()) <
                high)) {
            throw std::invalid_argument(
                "PriorSpec1D(BoxUniform): interval (low, high) has no strictly interior float64 value");
          }
        }
        break;
      case PriorKind::Gamma:
        if (!std::isfinite(param_a) || !(param_a > 0.0) ||
            !std::isfinite(param_b) || !(param_b > 0.0)) {
          throw std::invalid_argument(
              "PriorSpec1D(Gamma): require finite shape > 0 and rate > 0");
        }
        break;
      case PriorKind::LogNormal:
        if (!std::isfinite(param_a) || !std::isfinite(param_b) ||
            !(param_b > 0.0)) {
          throw std::invalid_argument(
              "PriorSpec1D(LogNormal): require finite mu and sigma > 0");
        }
        break;
      case PriorKind::Normal:
        if (!std::isfinite(param_a) || !std::isfinite(param_b) ||
            !(param_b > 0.0)) {
          throw std::invalid_argument(
              "PriorSpec1D(Normal): require finite mu and sigma > 0");
        }
        break;
      case PriorKind::TruncatedNormal:
        if (!std::isfinite(param_a) || !std::isfinite(param_b) ||
            !(param_b > 0.0) || !std::isfinite(low) || !std::isfinite(high) ||
            !(low < high) || !std::isfinite(high - low)) {
          throw std::invalid_argument(
              "PriorSpec1D(TruncatedNormal): require finite mu, sigma > 0, "
              "low < high, and finite (high - low)");
        }
        if (require_f32_interior) {
          if (!has_interior_f32(low, high)) {
            throw std::invalid_argument(
                "PriorSpec1D(TruncatedNormal): interval (low, high) has no strictly interior float32 value");
          }
        } else {
          if (!(std::nextafter(low, std::numeric_limits<double>::infinity()) <
                high)) {
            throw std::invalid_argument(
                "PriorSpec1D(TruncatedNormal): interval (low, high) has no strictly interior float64 value");
          }
        }
        break;
    }
  }

  /// @brief Cast @p theta to float32 clamped strictly inside the prior support.
  /// @param theta Physical parameter value.
  /// @return Float32 value strictly inside support (or `NaN` if input is `NaN`).
  float clamp_f32_in_support(double theta) const {
    if (std::isnan(theta)) {
      return std::numeric_limits<float>::quiet_NaN();
    }
    constexpr double fmin =
        static_cast<double>(std::numeric_limits<float>::min());
    constexpr double fmax =
        static_cast<double>(std::numeric_limits<float>::max());
    switch (kind) {
      case PriorKind::Gamma:
      case PriorKind::LogNormal: {
        if (theta <= fmin) return std::numeric_limits<float>::min();
        if (theta >= fmax) return std::numeric_limits<float>::max();
        float xf = static_cast<float>(theta);
        if (xf < std::numeric_limits<float>::min()) {
          xf = std::numeric_limits<float>::min();
        }
        if (!std::isfinite(xf)) xf = std::numeric_limits<float>::max();
        return xf;
      }
      case PriorKind::Normal: {
        if (theta >= fmax) return std::numeric_limits<float>::max();
        if (theta <= -fmax) return -std::numeric_limits<float>::max();
        return static_cast<float>(theta);
      }
      case PriorKind::BoxUniform:
      case PriorKind::TruncatedNormal: {
        const double lo_c = std::max(low, -fmax);
        const double hi_c = std::min(high, fmax);
        const double tc = std::min(hi_c, std::max(lo_c, theta));
        float xf = static_cast<float>(tc);
        if (static_cast<double>(xf) <= low) {
          xf = std::nextafterf(xf, std::numeric_limits<float>::infinity());
        }
        if (static_cast<double>(xf) >= high) {
          xf = std::nextafterf(xf, -std::numeric_limits<float>::infinity());
        }
        return xf;
      }
    }
    return static_cast<float>(theta);
  }

  /// @brief Test whether @p theta lies in the prior support.
  /// @param theta Physical parameter value.
  /// @param strict Require open interior `(low, high)` when `true` (bounded priors).
  /// @return `true` if @p theta is finite and in support.
  bool in_support(double theta, bool strict = false) const {
    if (!std::isfinite(theta)) return false;
    switch (kind) {
      case PriorKind::BoxUniform:
      case PriorKind::TruncatedNormal:
        return strict ? (theta > low && theta < high)
                      : (theta >= low && theta <= high);
      case PriorKind::Gamma:
      case PriorKind::LogNormal:
        return theta > 0.0;
      case PriorKind::Normal:
        return true;
    }
    return false;
  }

  /// @brief Evaluate normalized log-density `log p(theta)` (`-inf` outside support).
  /// @param theta Physical parameter value.
  /// @return Log-probability density.
  double log_prob(double theta) const {
    if (!in_support(theta, false)) {
      return -std::numeric_limits<double>::infinity();
    }
    switch (kind) {
      case PriorKind::BoxUniform:
        return -std::log(high - low);
      case PriorKind::Gamma:
        return param_a * std::log(param_b) - std::lgamma(param_a) +
               (param_a - 1.0) * std::log(theta) - param_b * theta;
      case PriorKind::LogNormal: {
        const double z = (std::log(theta) - param_a) / param_b;
        return -std::log(theta) - std::log(param_b) +
               prior_detail::log_norm_pdf(z);
      }
      case PriorKind::Normal: {
        const double z = (theta - param_a) / param_b;
        return -std::log(param_b) + prior_detail::log_norm_pdf(z);
      }
      case PriorKind::TruncatedNormal: {
        const double z = (theta - param_a) / param_b;
        const double alpha = (low - param_a) / param_b;
        const double beta = (high - param_a) / param_b;
        if (!(alpha < beta)) {
          return -std::log(high - low);
        }
        const bool flip = (alpha > 0.0);
        const double a = flip ? -beta : alpha;
        const double b = flip ? -alpha : beta;
        const double z_f = flip ? -z : z;
        const double log_z = prior_detail::log_norm_cdf_diff(alpha, beta);
        const double log_pdf = prior_detail::log_norm_pdf(z);
        if (b >= -37.0 && std::isfinite(log_pdf) && std::isfinite(log_z)) {
          return -std::log(param_b) + log_pdf - log_z;
        }
        if (a < b && b < -10.0) {
          const double diff_zb =
              (b == z_f) ? 0.0 : (b - z_f) * (0.5 * z_f + 0.5 * b);
          if (!std::isfinite(diff_zb)) {
            return -std::numeric_limits<double>::infinity();
          }
          const double mb = prior_detail::asymptotic_mills_factor(b);
          const double ma = prior_detail::asymptotic_mills_factor(a);
          const double diff_ab = (b - a) * (0.5 * a + 0.5 * b);
          double log_sub = 0.0;
          if (std::isfinite(diff_ab) && diff_ab > -745.0) {
            const double log_term = diff_ab + std::log((b / a) * (ma / mb));
            if (log_term >= 0.0) {
              return -std::numeric_limits<double>::infinity();
            }
            log_sub = (log_term > -1e-12)
                          ? std::log(std::max(1e-300, -std::expm1(log_term)))
                          : std::log1p(-std::exp(log_term));
          }
          return -std::log(param_b) + diff_zb + std::log(-b) - std::log(mb) -
                 log_sub;
        }
        return -std::numeric_limits<double>::infinity();
      }
    }
    return -std::numeric_limits<double>::infinity();
  }

  /// @brief Evaluate derivative `d/dtheta log p(theta)` (`NaN` outside open support).
  /// @param theta Physical parameter value.
  /// @return Score wrt @p theta.
  double grad_log_prob(double theta) const {
    if (!in_support(theta, true)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    switch (kind) {
      case PriorKind::BoxUniform:
        return 0.0;
      case PriorKind::Gamma:
        return (param_a - 1.0) / theta - param_b;
      case PriorKind::LogNormal: {
        const double z = (std::log(theta) - param_a) / param_b;
        return -(1.0 + z / param_b) / theta;
      }
      case PriorKind::Normal:
      case PriorKind::TruncatedNormal:
        return -(theta - param_a) / (param_b * param_b);
    }
    return std::numeric_limits<double>::quiet_NaN();
  }

  /// @brief Forward bijection mapping physical parameter @p theta to unconstrained `u in R`.
  /// @param theta Physical parameter value in open support.
  /// @return Unconstrained real coordinate `u`.
  /// @throws std::domain_error If @p theta lies outside open support.
  double to_unconstrained(double theta) const {
    if (!in_support(theta, true)) {
      throw std::domain_error(
          "PriorSpec1D::to_unconstrained: theta outside open support");
    }
    switch (kind) {
      case PriorKind::BoxUniform:
      case PriorKind::TruncatedNormal:
        return std::log(theta - low) - std::log(high - theta);
      case PriorKind::Gamma:
      case PriorKind::LogNormal:
        return std::log(theta);
      case PriorKind::Normal:
        return theta;
    }
    return theta;
  }

  /// @brief Inverse bijection mapping unconstrained @p u in `R` to physical `theta`.
  /// @param u Finite unconstrained coordinate.
  /// @return Physical parameter value strictly inside open support.
  /// @throws std::domain_error If @p u is non-finite.
  double from_unconstrained(double u) const {
    if (!std::isfinite(u)) {
      throw std::domain_error(
          "PriorSpec1D::from_unconstrained: u must be finite");
    }
    switch (kind) {
      case PriorKind::BoxUniform:
      case PriorKind::TruncatedNormal: {
        const double span = high - low;
        const double s = prior_detail::stable_sigmoid(u);
        double x = low + span * s;
        // Clamp strictly inside (low, high) against extreme float rounding.
        if (x <= low) x = std::nextafter(low, high);
        if (x >= high) x = std::nextafter(high, low);
        return x;
      }
      case PriorKind::Gamma:
      case PriorKind::LogNormal: {
        const double uc = std::max(-700.0, std::min(700.0, u));
        return std::exp(uc);
      }
      case PriorKind::Normal:
        return u;
    }
    return u;
  }

  /// @brief Evaluate bijection derivative `du / dtheta` (`NaN` outside open support).
  /// @param theta Physical parameter value.
  /// @return Derivative `du / dtheta`.
  double du_dtheta(double theta) const {
    if (!in_support(theta, true)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    switch (kind) {
      case PriorKind::BoxUniform:
      case PriorKind::TruncatedNormal: {
        const double span = high - low;
        return span / ((theta - low) * (high - theta));
      }
      case PriorKind::Gamma:
      case PriorKind::LogNormal:
        return 1.0 / theta;
      case PriorKind::Normal:
        return 1.0;
    }
    return 1.0;
  }

  /// @brief Evaluate `log |du / dtheta|` at physical @p theta (`NaN` outside open support).
  /// @param theta Physical parameter value.
  /// @return Log-determinant Jacobian term.
  double log_abs_det_jacobian(double theta) const {
    if (!in_support(theta, true)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    switch (kind) {
      case PriorKind::BoxUniform:
      case PriorKind::TruncatedNormal:
        return std::log(high - low) - std::log(theta - low) -
               std::log(high - theta);
      case PriorKind::Gamma:
      case PriorKind::LogNormal:
        return -std::log(theta);
      case PriorKind::Normal:
        return 0.0;
    }
    return 0.0;
  }

  /// @brief Evaluate `d/dtheta log |du / dtheta|` at physical @p theta (`NaN` outside open support).
  /// @param theta Physical parameter value.
  /// @return Derivative of log-Jacobian wrt @p theta.
  double d_log_abs_det_jacobian_dtheta(double theta) const {
    if (!in_support(theta, true)) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    switch (kind) {
      case PriorKind::BoxUniform:
      case PriorKind::TruncatedNormal:
        return -1.0 / (theta - low) + 1.0 / (high - theta);
      case PriorKind::Gamma:
      case PriorKind::LogNormal:
        return -1.0 / theta;
      case PriorKind::Normal:
        return 0.0;
    }
    return 0.0;
  }

  /// @brief Apply configured @ref transform_kind to @p theta.
  /// @param theta Prior-space parameter value.
  /// @return Transformed physical simulation parameter.
  double apply_transform(double theta) const {
    return apply_param_transform(transform_kind, theta);
  }

  /// @brief Evaluate exact physical-space negative log-density and derivative wrt @p phys.
  ///
  /// Matches `tvb.simulator.fit.inference_bridge.InferencePrior.nll_and_grad`,
  /// including the inverse-transform Jacobian correction when `transform_kind != Identity`.
  /// @param phys Physical parameter value.
  /// @param weight Non-negative NLL multiplier.
  /// @param out_nll Output weighted negative log-density (`+inf` outside support).
  /// @param out_grad Output weighted derivative `d(out_nll)/d(phys)`.
  /// @throws std::invalid_argument If @p weight is negative or non-finite.
  void physical_nll_and_grad(double phys, double weight, double &out_nll,
                             double &out_grad) const {
    if (!std::isfinite(weight) || weight < 0.0) {
      throw std::invalid_argument(
          "PriorSpec1D::physical_nll_and_grad: weight must be finite >= 0");
    }
    constexpr double kInf = std::numeric_limits<double>::infinity();
    if (!std::isfinite(phys)) {
      out_nll = kInf;
      out_grad = 0.0;
      return;
    }

    double vartheta = 0.0;
    double log_jac_inv = 0.0;
    double dv_dth = 1.0;
    double dlogjac_dth = 0.0;
    switch (transform_kind) {
      case ParamTransformKind::Identity:
        vartheta = phys;
        log_jac_inv = 0.0;
        dv_dth = 1.0;
        dlogjac_dth = 0.0;
        break;
      case ParamTransformKind::Exp:
        if (!(phys > 0.0)) {
          out_nll = kInf;
          out_grad = 0.0;
          return;
        }
        vartheta = std::log(phys);
        log_jac_inv = vartheta;
        dv_dth = 1.0 / phys;
        dlogjac_dth = dv_dth;
        break;
      case ParamTransformKind::Softplus: {
        if (!(phys > 0.0)) {
          out_nll = kInf;
          out_grad = 0.0;
          return;
        }
        const double e_neg = std::exp(-phys);
        if (phys > 32.0) {
          vartheta = phys + std::log1p(-e_neg);
          const double one_minus = 1.0 - e_neg;
          log_jac_inv = std::log(one_minus);
          dv_dth = 1.0 / one_minus;
          dlogjac_dth = e_neg / one_minus;
        } else {
          vartheta = std::log(std::expm1(phys));
          const double one_minus = -std::expm1(-phys);
          log_jac_inv = std::log(one_minus);
          dv_dth = 1.0 / one_minus;
          dlogjac_dth = e_neg / one_minus;
        }
        break;
      }
      default:
        throw std::invalid_argument(
            "PriorSpec1D::physical_nll_and_grad: invalid ParamTransformKind");
    }

    if (!in_support(vartheta, /*strict=*/true)) {
      out_nll = kInf;
      out_grad = 0.0;
      return;
    }
    const double lp = log_prob(vartheta);
    const double glp = grad_log_prob(vartheta);
    if (!std::isfinite(lp) || !std::isfinite(glp)) {
      out_nll = kInf;
      out_grad = 0.0;
      return;
    }
    const double nll = -lp + log_jac_inv;
    const double grad = -glp * dv_dth + dlogjac_dth;
    if (!std::isfinite(nll) || !std::isfinite(grad)) {
      out_nll = kInf;
      out_grad = 0.0;
      return;
    }
    const double w_nll = weight * nll;
    const double w_grad = weight * grad;
    if (!std::isfinite(w_nll) || !std::isfinite(w_grad)) {
      out_nll = kInf;
      out_grad = 0.0;
      return;
    }
    out_nll = w_nll;
    out_grad = w_grad;
  }

  /// @brief Draw a stateless deterministic sample from a Philox4x32 key and `{row_lo, row_hi, dim_idx}` counter prefix.
  /// @param key 2-word Philox key.
  /// @param ctr_prefix 3-word `{row_lo, row_hi, dim_idx}` counter prefix.
  /// @return Sampled scalar in physical prior support.
  double sample(std::array<uint32_t, 2> key,
                std::array<uint32_t, 3> ctr_prefix) const {
    auto make_ctr = [&](uint32_t attempt) -> std::array<uint32_t, 4> {
      return {ctr_prefix[0], ctr_prefix[1], ctr_prefix[2], attempt};
    };

    switch (kind) {
      case PriorKind::BoxUniform: {
        const auto uv =
            prior_detail::philox_open_uniform_pair(make_ctr(0u), key);
        double x = low + (high - low) * uv.first;
        if (x <= low) x = std::nextafter(low, high);
        if (x >= high) x = std::nextafter(high, low);
        return x;
      }
      case PriorKind::Normal: {
        const double z =
            prior_detail::philox_standard_normal(make_ctr(0u), key);
        double x = param_a + param_b * z;
        constexpr double kMax = std::numeric_limits<double>::max();
        if (x > kMax) x = kMax;
        if (x < -kMax) x = -kMax;
        return x;
      }
      case PriorKind::LogNormal: {
        const double z =
            prior_detail::philox_standard_normal(make_ctr(0u), key);
        const double lnx = std::max(-700.0, std::min(700.0, param_a + param_b * z));
        return std::exp(lnx);
      }
      case PriorKind::Gamma: {
        const bool boost = (param_a < 1.0);
        const double a_eff = boost ? (param_a + 1.0) : param_a;
        const double d = a_eff - 1.0 / 3.0;
        const double c = 1.0 / std::sqrt(9.0 * d);
        uint32_t attempt = 0u;
        double log_y = 0.0;
        for (;;) {
          const double z =
              prior_detail::philox_standard_normal(make_ctr(attempt * 2u), key);
          const double u =
              prior_detail::philox_open_uniform_pair(
                  make_ctr(attempt * 2u + 1u), key)
                  .first;
          ++attempt;
          const double t = 1.0 + c * z;
          if (t <= 0.0) continue;
          const double v = t * t * t;
          const double log_v = 3.0 * std::log(t);
          const double rhs =
              (v > 0.0 && std::isfinite(v))
                  ? (0.5 * z * z + d - d * v + d * log_v)
                  : -std::numeric_limits<double>::infinity();
          if (std::log(u) < rhs) {
            log_y = std::log(d) + log_v;
            break;
          }
          if (attempt > 1000000u) {
            throw std::runtime_error(
                "PriorSpec1D(Gamma): exceeded rejection iterations");
          }
        }
        if (boost) {
          const double u_b =
              prior_detail::philox_open_uniform_pair(
                  make_ctr(0x80000000u), key)
                  .first;
          log_y += std::log(u_b) / param_a;
        }
        const double log_x = log_y - std::log(param_b);
        constexpr double kLogMin = -708.3964185322641;  // log(DBL_MIN)
        constexpr double kLogMax = 709.7827128933840;   // log(DBL_MAX)
        double x = 0.0;
        if (log_x <= kLogMin) {
          x = std::numeric_limits<double>::min();
        } else if (log_x >= kLogMax) {
          x = std::numeric_limits<double>::max();
        } else {
          x = std::exp(log_x);
          if (!(x >= std::numeric_limits<double>::min())) {
            x = std::numeric_limits<double>::min();
          }
          if (!std::isfinite(x)) {
            x = std::numeric_limits<double>::max();
          }
        }
        return x;
      }
      case PriorKind::TruncatedNormal: {
        double alpha = (low - param_a) / param_b;
        double beta = (high - param_a) / param_b;
        if (!(alpha < beta)) {
          double x = 0.5 * (low + high);
          if (x <= low) x = std::nextafter(low, high);
          if (x >= high) x = std::nextafter(high, low);
          return x;
        }
        // Reflect upper tail [alpha > 0, beta] to [-beta, -alpha] so we stay
        // in the precision-preserving lower tail for erfc & Robert rejection.
        const bool flip = (alpha > 0.0);
        if (flip) {
          const double a0 = -beta;
          const double b0 = -alpha;
          alpha = a0;
          beta = b0;
        }
        // Check probability mass on [alpha, beta] (now alpha <= 0 or flipped).
        const double log_mass = prior_detail::log_norm_cdf_diff(alpha, beta);
        double z = 0.0;
        if (log_mass >= -14.0) {
          // Direct inverse-CDF via erfc (exact when Phi(beta) - Phi(alpha) >= ~1e-6).
          const double pa = prior_detail::norm_cdf(alpha);
          const double mass = std::exp(log_mass);
          const double u =
              prior_detail::philox_open_uniform_pair(make_ctr(0u), key).first;
          const double p = pa + u * mass;
          z = prior_detail::inv_norm_cdf(
              std::max(1e-300, std::min(1.0 - 1e-16, p)));
          if (z < alpha) z = alpha;
          if (z > beta) z = beta;
        } else {
          // Extreme far-tail or narrow box (mass < ~1e-6): inverse-CDF truncated
          // exponential for bounded positive tails, Robert (1995) when wide,
          // or uniform rejection envelope when straddling zero tightly.
          const double a_pos = (beta <= 0.0) ? -beta : 0.0;
          const double b_pos = (beta <= 0.0) ? -alpha : beta;
          const bool neg_flipped = (beta <= 0.0);
          uint32_t attempt = 0u;
          if (a_pos > 0.0) {
            const double w = b_pos - a_pos;
            if (w > 2.0) {
              const double a_star =
                  0.5 * (a_pos + std::hypot(a_pos, 2.0));
              for (;;) {
                const auto uv =
                    prior_detail::philox_open_uniform_pair(make_ctr(attempt), key);
                ++attempt;
                const double cand = a_pos - std::log(uv.first) / a_star;
                if (cand <= b_pos) {
                  const double diff = cand - a_star;
                  if (std::log(uv.second) <= -0.5 * diff * diff) {
                    z = neg_flipped ? -cand : cand;
                    break;
                  }
                }
                if (attempt > 1000000u) {
                  throw std::runtime_error(
                      "PriorSpec1D(TruncatedNormal): exceeded rejection iterations");
                }
              }
            } else {
              const double e_m_aw = std::expm1(-a_pos * w);
              for (;;) {
                const auto uv =
                    prior_detail::philox_open_uniform_pair(make_ctr(attempt), key);
                ++attempt;
                const double t =
                    (e_m_aw == 0.0)
                        ? (uv.first * w)
                        : std::min(w, -std::log1p(uv.first * e_m_aw) / a_pos);
                if (std::log(uv.second) <= -0.5 * t * t) {
                  const double cand = a_pos + t;
                  z = neg_flipped ? -cand : cand;
                  break;
                }
                if (attempt > 1000000u) {
                  const double mid = a_pos + 0.5 * w;
                  z = neg_flipped ? -mid : mid;
                  break;
                }
              }
            }
          } else {
            // Very narrow interval straddling 0 (alpha, beta): uniform envelope.
            const double z_mode =
                (alpha <= 0.0 && beta >= 0.0)
                    ? 0.0
                    : ((std::fabs(alpha) < std::fabs(beta)) ? alpha : beta);
            const double log_pmax = -0.5 * z_mode * z_mode;
            for (;;) {
              const auto uv =
                  prior_detail::philox_open_uniform_pair(make_ctr(attempt), key);
              ++attempt;
              const double cand = alpha + (beta - alpha) * uv.first;
              if (std::log(uv.second) <= (-0.5 * cand * cand - log_pmax)) {
                z = cand;
                break;
              }
              if (attempt > 1000000u) {
                z = 0.5 * (alpha + beta);
                break;
              }
            }
          }
        }
        if (flip) z = -z;
        double x = param_a + param_b * z;
        if (x <= low) x = std::nextafter(low, high);
        if (x >= high) x = std::nextafter(high, low);
        return x;
      }
    }
    return 0.0;
  }
};

/// @brief Independent product prior over `D` parameters (`dims[0..D-1]`) with
///        vectorized Philox4x32 sampling, log-density, and TVBP serialization.
struct ProductPrior {
  /// Per-dimension marginal prior specifications `[D]`.
  std::vector<PriorSpec1D> dims;

  /// @brief Return number of parameter dimensions `D`.
  int dim() const { return static_cast<int>(dims.size()); }

  /// @brief Validate all marginal prior specifications.
  /// @param require_f32_interior Require strictly interior float32 values on bounded priors.
  void validate(bool require_f32_interior = true) const {
    for (const auto &d : dims) d.validate(require_f32_interior);
  }

  /// @brief Validate all marginal priors requiring float32 interior support.
  void validate_f32_support() const { validate(true); }

  /// @brief Test whether a single parameter row @p theta lies inside product support.
  /// @param theta Parameter vector `[D]`.
  /// @param strict Require strictly open interior on bounded priors when `true`.
  /// @return `true` if every dimension is in support.
  bool in_support(const double *theta, bool strict = false) const {
    for (size_t j = 0; j < dims.size(); ++j) {
      if (!dims[j].in_support(theta[j], strict)) return false;
    }
    return true;
  }

  /// @brief Evaluate joint log-density `sum_j log p_j(theta[j])` for a single row.
  /// @param theta Parameter vector `[D]`.
  /// @return Joint log-density (`-inf` if any coordinate is outside support).
  double log_prob_row(const double *theta) const {
    double lp = 0.0;
    for (size_t j = 0; j < dims.size(); ++j) {
      lp += dims[j].log_prob(theta[j]);
    }
    return lp;
  }

  /// @brief Derive domain-separated 2-word Philox4x32 key from @p master_seed.
  /// @param master_seed 64-bit master RNG seed.
  /// @return 2-word Philox key.
  static std::array<uint32_t, 2> prior_key(uint64_t master_seed) {
    // Domain-separate prior key from sweep noise_seed=0 stream.
    const uint64_t k = tvb::splitmix64_mix(master_seed ^ 0x5456425F5052494Full);
    return {static_cast<uint32_t>(k & 0xFFFFFFFFull),
            static_cast<uint32_t>(k >> 32)};
  }

  /// @brief Draw a single float64 parameter vector deterministically at @p row_idx.
  /// @param master_seed Master 64-bit RNG seed.
  /// @param row_idx Global sample index used to key Philox counters.
  /// @param out_theta Output parameter vector `[D]`.
  void sample_row(uint64_t master_seed, int64_t row_idx,
                  double *out_theta) const {
    const std::array<uint32_t, 2> key = prior_key(master_seed);
    const uint64_t r64 = static_cast<uint64_t>(row_idx);
    const uint32_t r_lo = static_cast<uint32_t>(r64 & 0xFFFFFFFFull);
    const uint32_t r_hi = static_cast<uint32_t>(r64 >> 32);
    for (size_t j = 0; j < dims.size(); ++j) {
      out_theta[j] =
          dims[j].sample(key, {r_lo, r_hi, static_cast<uint32_t>(j)});
    }
  }

  /// @brief Draw a single float32-clamped parameter vector deterministically at @p row_idx.
  /// @param master_seed Master 64-bit RNG seed.
  /// @param row_idx Global sample index used to key Philox counters.
  /// @param out_theta Output float32 parameter vector `[D]`.
  void sample_row_f32(uint64_t master_seed, int64_t row_idx,
                      float *out_theta) const {
    const std::array<uint32_t, 2> key = prior_key(master_seed);
    const uint64_t r64 = static_cast<uint64_t>(row_idx);
    const uint32_t r_lo = static_cast<uint32_t>(r64 & 0xFFFFFFFFull);
    const uint32_t r_hi = static_cast<uint32_t>(r64 >> 32);
    for (size_t j = 0; j < dims.size(); ++j) {
      out_theta[j] = dims[j].clamp_f32_in_support(
          dims[j].sample(key, {r_lo, r_hi, static_cast<uint32_t>(j)}));
    }
  }

  /// @brief Draw a batch of float32-clamped parameter rows starting at @p row_offset.
  /// @param n_sims Number of rows to sample (`>= 0`).
  /// @param master_seed Master 64-bit RNG seed.
  /// @param out_theta_f32 Output buffer `[n_sims, D]`.
  /// @param row_offset Global sample index offset for chunked reproducibility.
  void sample_batch(int64_t n_sims, uint64_t master_seed,
                    float *out_theta_f32, int64_t row_offset = 0) const {
    sample_batch_impl(
        n_sims, out_theta_f32, row_offset, true,
        [this, master_seed](int64_t ridx, float *dst) {
          sample_row_f32(master_seed, ridx, dst);
        });
  }

  /// @brief Draw a batch of float64 parameter rows starting at @p row_offset.
  /// @param n_sims Number of rows to sample (`>= 0`).
  /// @param master_seed Master 64-bit RNG seed.
  /// @param out_theta_f64 Output buffer `[n_sims, D]`.
  /// @param row_offset Global sample index offset for chunked reproducibility.
  void sample_batch(int64_t n_sims, uint64_t master_seed,
                    double *out_theta_f64, int64_t row_offset = 0) const {
    sample_batch_impl(
        n_sims, out_theta_f64, row_offset, false,
        [this, master_seed](int64_t ridx, double *dst) {
          sample_row(master_seed, ridx, dst);
        });
  }

  /// @brief Evaluate per-row support membership for a batch `[n_sims, D]`.
  /// @param n_sims Number of rows (`>= 0`).
  /// @param theta Input parameter matrix `[n_sims, D]`.
  /// @param out_mask Output byte mask `[n_sims]` (`1` = inside support, `0` = outside).
  /// @param strict Require open interior on bounded priors when `true`.
  template <typename T>
  void in_support_batch(int64_t n_sims, const T *theta, uint8_t *out_mask,
                        bool strict = false) const {
    if (n_sims < 0) {
      throw std::invalid_argument(
          "ProductPrior::in_support_batch: negative n_sims");
    }
    if (n_sims == 0) return;
    if (out_mask == nullptr || (!dims.empty() && theta == nullptr)) {
      throw std::invalid_argument(
          "ProductPrior::in_support_batch: null pointer");
    }
    const size_t D = dims.size();
    for (int64_t i = 0; i < n_sims; ++i) {
      const T *row = theta + static_cast<size_t>(i) * D;
      bool ok = true;
      for (size_t j = 0; j < D; ++j) {
        if (!dims[j].in_support(static_cast<double>(row[j]), strict)) {
          ok = false;
          break;
        }
      }
      out_mask[i] = ok ? uint8_t{1} : uint8_t{0};
    }
  }

  /// @brief Evaluate joint log-density `log p(theta)` per row for a batch `[n_sims, D]`.
  /// @param n_sims Number of rows (`>= 0`).
  /// @param theta Input parameter matrix `[n_sims, D]`.
  /// @param out_lp Output log-density vector `[n_sims]`.
  template <typename T>
  void log_prob_batch(int64_t n_sims, const T *theta, double *out_lp) const {
    if (n_sims < 0) {
      throw std::invalid_argument(
          "ProductPrior::log_prob_batch: negative n_sims");
    }
    if (n_sims == 0) return;
    if (out_lp == nullptr || (!dims.empty() && theta == nullptr)) {
      throw std::invalid_argument(
          "ProductPrior::log_prob_batch: null pointer");
    }
    const size_t D = dims.size();
    struct DimLogProbPrecomp {
      bool valid = false;
      bool use_far_tail = false;
      double c0 = 0.0;        // BoxUniform: -log(high-low); Gamma: a*log(b)-lgamma(a)
      double neg_log_b = 0.0; // Normal/LogNormal/TruncatedNormal: -log(param_b)
      double alpha = 0.0;     // TruncatedNormal: (low - param_a) / param_b
      double beta = 0.0;      // TruncatedNormal: (high - param_a) / param_b
      double log_z = 0.0;     // TruncatedNormal: log_norm_cdf_diff(alpha, beta)
    };
    std::vector<DimLogProbPrecomp> precomp(D);
    for (size_t j = 0; j < D; ++j) {
      const PriorSpec1D &d = dims[j];
      DimLogProbPrecomp &pc = precomp[j];
      switch (d.kind) {
        case PriorKind::BoxUniform:
          if (std::isfinite(d.low) && std::isfinite(d.high) && d.low < d.high) {
            pc.c0 = -std::log(d.high - d.low);
            pc.valid = true;
          }
          break;
        case PriorKind::Gamma:
          if (std::isfinite(d.param_a) && std::isfinite(d.param_b) &&
              d.param_a > 0.0 && d.param_b > 0.0) {
            pc.c0 = d.param_a * std::log(d.param_b) - std::lgamma(d.param_a);
            pc.valid = true;
          }
          break;
        case PriorKind::LogNormal:
        case PriorKind::Normal:
          if (std::isfinite(d.param_b) && d.param_b > 0.0) {
            pc.neg_log_b = -std::log(d.param_b);
            pc.valid = true;
          }
          break;
        case PriorKind::TruncatedNormal:
          if (std::isfinite(d.param_a) && std::isfinite(d.param_b) &&
              d.param_b > 0.0 && std::isfinite(d.low) &&
              std::isfinite(d.high) && d.low < d.high) {
            pc.alpha = (d.low - d.param_a) / d.param_b;
            pc.beta = (d.high - d.param_a) / d.param_b;
            pc.log_z = prior_detail::log_norm_cdf_diff(pc.alpha, pc.beta);
            pc.neg_log_b = -std::log(d.param_b);
            const double b_tail = (pc.alpha > 0.0) ? -pc.alpha : pc.beta;
            pc.use_far_tail = !(pc.alpha < pc.beta) ||
                              !std::isfinite(pc.log_z) || b_tail < -37.0;
            pc.valid = true;
          }
          break;
      }
    }

    for (int64_t i = 0; i < n_sims; ++i) {
      double lp = 0.0;
      const T *row = theta + static_cast<size_t>(i) * D;
      for (size_t j = 0; j < D; ++j) {
        const PriorSpec1D &d = dims[j];
        const DimLogProbPrecomp &pc = precomp[j];
        const double th = static_cast<double>(row[j]);
        if (!pc.valid) {
          lp += d.log_prob(th);
          continue;
        }
        if (!d.in_support(th, false)) {
          lp += -std::numeric_limits<double>::infinity();
          continue;
        }
        switch (d.kind) {
          case PriorKind::BoxUniform:
            lp += pc.c0;
            break;
          case PriorKind::Gamma:
            lp += (pc.c0 + (d.param_a - 1.0) * std::log(th)) - d.param_b * th;
            break;
          case PriorKind::LogNormal: {
            const double log_th = std::log(th);
            const double z = (log_th - d.param_a) / d.param_b;
            lp += (-log_th + pc.neg_log_b) + prior_detail::log_norm_pdf(z);
            break;
          }
          case PriorKind::Normal: {
            const double z = (th - d.param_a) / d.param_b;
            lp += pc.neg_log_b + prior_detail::log_norm_pdf(z);
            break;
          }
          case PriorKind::TruncatedNormal: {
            if (pc.use_far_tail) {
              lp += d.log_prob(th);
            } else {
              const double z = (th - d.param_a) / d.param_b;
              const double log_pdf = prior_detail::log_norm_pdf(z);
              if (std::isfinite(log_pdf)) {
                lp += (pc.neg_log_b + log_pdf) - pc.log_z;
              } else {
                lp += d.log_prob(th);
              }
            }
            break;
          }
        }
      }
      out_lp[i] = lp;
    }
  }

  /// @brief Evaluate elementwise score `d/dtheta_j log p_j(theta_j)` over `[n_sims, D]`.
  /// @param n_sims Number of rows.
  /// @param theta Input parameter matrix `[n_sims, D]`.
  /// @param out_grad Output gradient matrix `[n_sims, D]`.
  template <typename T>
  void grad_log_prob_batch(int64_t n_sims, const T *theta,
                           double *out_grad) const {
    map_dims_batch(n_sims, theta, out_grad, "ProductPrior::grad_log_prob_batch",
                   [](const PriorSpec1D &d, double v) {
                     return d.grad_log_prob(v);
                   });
  }

  /// @brief Evaluate elementwise bijection derivative `du_j / dtheta_j` over `[n_sims, D]`.
  /// @param n_sims Number of rows.
  /// @param theta Input parameter matrix `[n_sims, D]`.
  /// @param out_du Output derivative matrix `[n_sims, D]`.
  template <typename T>
  void du_dtheta_batch(int64_t n_sims, const T *theta, double *out_du) const {
    map_dims_batch(
        n_sims, theta, out_du, "ProductPrior::du_dtheta_batch",
        [](const PriorSpec1D &d, double v) { return d.du_dtheta(v); });
  }

  /// @brief Evaluate per-row `sum_j log |du_j / dtheta_j|` over `[n_sims, D]`.
  /// @param n_sims Number of rows.
  /// @param theta Input parameter matrix `[n_sims, D]`.
  /// @param out_ladj Output vector `[n_sims]`.
  template <typename T>
  void log_abs_det_jacobian_batch(int64_t n_sims, const T *theta,
                                  double *out_ladj) const {
    if (n_sims < 0) {
      throw std::invalid_argument(
          "ProductPrior::log_abs_det_jacobian_batch: negative n_sims");
    }
    if (n_sims == 0) return;
    if (out_ladj == nullptr || (!dims.empty() && theta == nullptr)) {
      throw std::invalid_argument(
          "ProductPrior::log_abs_det_jacobian_batch: null pointer");
    }
    const size_t D = dims.size();
    for (int64_t i = 0; i < n_sims; ++i) {
      const T *row = theta + static_cast<size_t>(i) * D;
      double acc = 0.0;
      for (size_t j = 0; j < D; ++j) {
        acc += dims[j].log_abs_det_jacobian(static_cast<double>(row[j]));
      }
      out_ladj[i] = acc;
    }
  }

  /// @brief Evaluate elementwise `d/dtheta_j log |du_j / dtheta_j|` over `[n_sims, D]`.
  /// @param n_sims Number of rows.
  /// @param theta Input parameter matrix `[n_sims, D]`.
  /// @param out_dladj Output matrix `[n_sims, D]`.
  template <typename T>
  void d_log_abs_det_jacobian_dtheta_batch(int64_t n_sims, const T *theta,
                                           double *out_dladj) const {
    map_dims_batch(n_sims, theta, out_dladj,
                   "ProductPrior::d_log_abs_det_jacobian_dtheta_batch",
                   [](const PriorSpec1D &d, double v) {
                     return d.d_log_abs_det_jacobian_dtheta(v);
                   });
  }

  /// @brief Apply per-dimension @ref ParamTransformKind across batch `[n_sims, D]`.
  /// @param n_sims Number of rows.
  /// @param theta Prior-space parameter matrix `[n_sims, D]`.
  /// @param out_phys Transformed physical parameter matrix `[n_sims, D]`.
  template <typename T>
  void apply_transform_batch(int64_t n_sims, const T *theta,
                             double *out_phys) const {
    map_dims_batch(
        n_sims, theta, out_phys, "ProductPrior::apply_transform_batch",
        [](const PriorSpec1D &d, double v) { return d.apply_transform(v); });
  }

  /// @brief Map physical parameter batch `[n_sims, D]` to unconstrained coordinates `u`.
  /// @param n_sims Number of rows.
  /// @param theta Physical parameter matrix `[n_sims, D]`.
  /// @param out_u Output unconstrained matrix `[n_sims, D]`.
  template <typename T>
  void to_unconstrained_batch(int64_t n_sims, const T *theta, T *out_u) const {
    map_dims_batch(n_sims, theta, out_u, "ProductPrior::to_unconstrained_batch",
                   [](const PriorSpec1D &d, double v) {
                     return d.to_unconstrained(v);
                   });
  }

  /// @brief Map unconstrained batch `[n_sims, D]` back to physical support.
  /// @param n_sims Number of rows.
  /// @param u Unconstrained matrix `[n_sims, D]`.
  /// @param out_theta Output physical parameter matrix `[n_sims, D]`.
  template <typename T>
  void from_unconstrained_batch(int64_t n_sims, const T *u, T *out_theta) const {
    map_dims_batch(
        n_sims, u, out_theta, "ProductPrior::from_unconstrained_batch",
        [](const PriorSpec1D &d, double v) { return d.from_unconstrained(v); });
  }

  /// @brief Append TVBP v1 binary encoding of this prior to @p out.
  /// @param out Destination byte vector appended in place.
  void serialize_into(std::vector<uint8_t> &out) const {
    validate(false);
    // Magic "TVBP" + version=1 + dim
    out.push_back('T');
    out.push_back('V');
    out.push_back('B');
    out.push_back('P');
    prior_detail::append_u32(out, 1u);
    prior_detail::append_u32(out, static_cast<uint32_t>(dims.size()));
    for (const auto &d : dims) {
      prior_detail::append_u32(out, static_cast<uint32_t>(d.kind));
      prior_detail::append_u32(out, static_cast<uint32_t>(d.transform_kind));
      prior_detail::append_f64(out, d.param_a);
      prior_detail::append_f64(out, d.param_b);
      prior_detail::append_f64(out, d.low);
      prior_detail::append_f64(out, d.high);
      prior_detail::append_u64(out, static_cast<uint64_t>(d.name.size()));
      out.insert(out.end(), d.name.begin(), d.name.end());
    }
  }

  /// @brief Serialize this product prior into a standalone TVBP v1 byte buffer.
  /// @return Serialized byte vector.
  std::vector<uint8_t> serialize() const {
    std::vector<uint8_t> out;
    serialize_into(out);
    return out;
  }

  /// @brief Deserialize a @ref ProductPrior from @p data at offset @p off.
  /// @param data Serialized TVBP byte buffer.
  /// @param len Byte length of @p data.
  /// @param off Read cursor advanced past the TVBP payload.
  /// @return Reconstructed @ref ProductPrior.
  /// @throws std::invalid_argument On invalid magic, version, or truncated payload.
  static ProductPrior deserialize_from(const uint8_t *data, size_t len,
                                       size_t &off) {
    if (data == nullptr || 4u > len - off) {
      throw std::invalid_argument(
          "ProductPrior::deserialize: truncated magic");
    }
    if (data[off] != 'T' || data[off + 1u] != 'V' ||
        data[off + 2u] != 'B' || data[off + 3u] != 'P') {
      throw std::invalid_argument("ProductPrior::deserialize: invalid magic");
    }
    off += 4u;
    const uint32_t ver = prior_detail::read_u32(data, len, off, "version");
    if (ver != 1u) {
      throw std::invalid_argument(
          "ProductPrior::deserialize: unsupported version");
    }
    const uint32_t n_dim = prior_detail::read_u32(data, len, off, "n_dim");
    // Minimum 48 bytes per dim (2*u32 + 4*f64 + u64).
    if (static_cast<size_t>(n_dim) > (len - off) / 48u) {
      throw std::invalid_argument(
          "ProductPrior::deserialize: n_dim exceeds buffer bounds");
    }
    ProductPrior prior;
    prior.dims.resize(n_dim);
    for (uint32_t j = 0; j < n_dim; ++j) {
      PriorSpec1D &d = prior.dims[j];
      d.kind = static_cast<PriorKind>(
          prior_detail::read_u32(data, len, off, "kind"));
      d.transform_kind = static_cast<ParamTransformKind>(
          prior_detail::read_u32(data, len, off, "transform_kind"));
      d.param_a = prior_detail::read_f64(data, len, off, "param_a");
      d.param_b = prior_detail::read_f64(data, len, off, "param_b");
      d.low = prior_detail::read_f64(data, len, off, "low");
      d.high = prior_detail::read_f64(data, len, off, "high");
      const uint64_t nlen =
          prior_detail::read_u64(data, len, off, "name_len");
      if (nlen > len - off) {
        throw std::invalid_argument(
            "ProductPrior::deserialize: truncated dim name");
      }
      d.name.assign(reinterpret_cast<const char *>(data + off),
                    static_cast<size_t>(nlen));
      off += static_cast<size_t>(nlen);
    }
    prior.validate(false);
    return prior;
  }

  /// @brief Deserialize a standalone @ref ProductPrior from a complete TVBP byte buffer.
  /// @param data Serialized TVBP byte buffer.
  /// @param len Byte length of @p data.
  /// @return Reconstructed @ref ProductPrior.
  /// @throws std::invalid_argument On malformed payload or unexpected trailing bytes.
  static ProductPrior deserialize(const uint8_t *data, size_t len) {
    size_t off = 0u;
    ProductPrior prior = deserialize_from(data, len, off);
    if (off != len) {
      throw std::invalid_argument(
          "ProductPrior::deserialize: unexpected trailing bytes");
    }
    return prior;
  }

 private:
  template <typename T, typename RowFn>
  void sample_batch_impl(int64_t n_sims, T *out_theta, int64_t row_offset,
                         bool require_f32_interior, RowFn &&sample_fn) const {
    if (n_sims < 0) {
      throw std::invalid_argument("ProductPrior::sample_batch: negative n_sims");
    }
    validate(require_f32_interior);
    if (n_sims == 0) return;
    const size_t D = dims.size();
    if (D > 0u && out_theta == nullptr) {
      throw std::invalid_argument("ProductPrior::sample_batch: null pointer");
    }
    for (int64_t i = 0; i < n_sims; ++i) {
      const int64_t ridx = static_cast<int64_t>(
          static_cast<uint64_t>(row_offset) + static_cast<uint64_t>(i));
      sample_fn(ridx, out_theta + static_cast<size_t>(i) * D);
    }
  }

  template <typename InT, typename OutT, typename Fn>
  void map_dims_batch(int64_t n_sims, const InT *theta, OutT *out,
                      const char *ctx, Fn &&fn) const {
    if (n_sims < 0) {
      throw std::invalid_argument(std::string(ctx) + ": negative n_sims");
    }
    if (n_sims == 0) return;
    const size_t D = dims.size();
    if (D > 0u && (theta == nullptr || out == nullptr)) {
      throw std::invalid_argument(std::string(ctx) + ": null pointer");
    }
    for (int64_t i = 0; i < n_sims; ++i) {
      const InT *row = theta + static_cast<size_t>(i) * D;
      OutT *dst = out + static_cast<size_t>(i) * D;
      for (size_t j = 0; j < D; ++j) {
        dst[j] = static_cast<OutT>(fn(dims[j], static_cast<double>(row[j])));
      }
    }
  }
};

/// @}

}  // namespace infer
}  // namespace tvb
