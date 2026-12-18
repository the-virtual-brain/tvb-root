/// @file tvb_equations.hpp
/// @brief Analytic equations for TVB C++ Layer 0 (shared across stimuli,
///        multiplicative noise diffusion `b(x)`, and BOLD HRF kernels).
///
/// Pure C++17 header: no nanobind / Python headers; compiles cleanly under
/// g++ 13, Clang, and Emscripten `em++` (`-msimd128`).
/// All formulas match `tvb/datatypes/equations.py` bit-for-bit in float64.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace tvb::ir {

/// @addtogroup tvb_models
/// @{

/// @brief Built-in analytic equation families matching `tvb/datatypes/equations.py`.
enum class EquationKind : int32_t {
  /// Affine linear equation `a * x + b`.
  Linear = 0,
  /// Linear interval rescaling from `[oldMin, oldMax]` to `[newMin, newMax]`.
  RescaleInterval = 1,
  /// Absolute value `|x|`.
  Absolute = 2,
  /// Identity `x`.
  Identity = 3,
  /// Natural logarithm `log(x)`.
  Logarithm = 4,
  /// Single Gaussian bell curve plus offset.
  Gaussian = 5,
  /// Difference of two Gaussian bell curves.
  DoubleGaussian = 6,
  /// Decreasing logistic sigmoid.
  Sigmoid = 7,
  /// Increasing logistic sigmoid bounded by `[low, high]`.
  GeneralizedSigmoid = 8,
  /// Sinusoidal wave `amp * sin(2 * pi * freq * x)`.
  Sinusoid = 9,
  /// Cosine wave `amp * cos(2 * pi * freq * x)`.
  Cosine = 10,
  /// Alpha post-synaptic potential kernel.
  Alpha = 11,
  /// Periodic rectangular pulse train.
  PulseTrain = 12,
  /// Gamma hemodynamic response kernel.
  Gamma = 13,
  /// Double-exponential damped oscillation HRF kernel.
  DoubleExponential = 14,
  /// First-order Volterra hemodynamic response kernel.
  FirstOrderVolterra = 15,
  /// Mixture of two Gamma HRF kernels.
  MixtureOfGammas = 16,
};

/// @brief Parameterized equation specification (`kind` plus up to 8 float64 parameters).
struct EquationSpec {
  /// Analytic equation family selector.
  EquationKind kind = EquationKind::Linear;
  /// Equation parameter slots (`params[0..7]`, unused slots zero).
  std::array<double, 8> params{1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  /// @brief Equality comparison across equation kind and parameter array.
  bool operator==(const EquationSpec &other) const {
    return kind == other.kind && params == other.params;
  }
  /// @brief Inequality comparison.
  bool operator!=(const EquationSpec &other) const {
    return !(*this == other);
  }
};

/// @brief Metadata describing a stock @ref EquationKind and its parameter names/defaults.
struct EquationInfo {
  /// Equation kind identifier.
  EquationKind kind = EquationKind::Linear;
  /// Canonical TVB equation class name.
  std::string name;
  /// Ordered parameter names matching `EquationSpec::params` slots.
  std::vector<std::string> param_names;
  /// Default float64 parameter values matching @ref param_names.
  std::vector<double> param_defaults;
};

/// @brief Return catalog metadata for all 17 built-in TVB equation kinds.
inline const std::vector<EquationInfo> &list_equations() {
  static const std::vector<EquationInfo> kEquations = {
      {EquationKind::Linear, "Linear", {"a", "b"}, {1.0, 0.0}},
      {EquationKind::RescaleInterval,
       "RescaleInterval",
       {"newMin", "newMax", "oldMin", "oldMax"},
       {0.0, 1.0, 0.0, 1.0}},
      {EquationKind::Absolute, "Absolute", {}, {}},
      {EquationKind::Identity, "Identity", {}, {}},
      {EquationKind::Logarithm, "Logarithm", {}, {}},
      {EquationKind::Gaussian,
       "Gaussian",
       {"amp", "sigma", "midpoint", "offset"},
       {1.0, 1.0, 0.0, 0.0}},
      {EquationKind::DoubleGaussian,
       "DoubleGaussian",
       {"amp_1", "sigma_1", "midpoint_1", "amp_2", "sigma_2", "midpoint_2"},
       {0.5, 20.0, 0.0, 1.0, 10.0, 0.0}},
      {EquationKind::Sigmoid,
       "Sigmoid",
       {"amp", "radius", "sigma", "offset"},
       {1.0, 5.0, 1.0, 0.0}},
      {EquationKind::GeneralizedSigmoid,
       "GeneralizedSigmoid",
       {"low", "high", "midpoint", "sigma"},
       {0.0, 1.0, 1.0, 0.3}},
      {EquationKind::Sinusoid, "Sinusoid", {"amp", "frequency"}, {1.0, 0.01}},
      {EquationKind::Cosine, "Cosine", {"amp", "frequency"}, {1.0, 0.01}},
      {EquationKind::Alpha,
       "Alpha",
       {"onset", "alpha", "beta"},
       {0.5, 13.0, 42.0}},
      {EquationKind::PulseTrain,
       "PulseTrain",
       {"T", "tau", "amp", "onset"},
       {42.0, 13.0, 1.0, 30.0}},
      {EquationKind::Gamma,
       "Gamma",
       {"tau", "n", "factorial", "a"},
       {1.08, 3.0, 2.0, 0.1}},
      {EquationKind::DoubleExponential,
       "DoubleExponential",
       {"tau_1", "f_1", "amp_1", "tau_2", "f_2", "amp_2", "a", "pi"},
       {7.22, 0.03, 0.1, 7.4, 0.12, 0.1, 0.1, 3.141592653589793}},
      {EquationKind::FirstOrderVolterra,
       "FirstOrderVolterra",
       {"tau_s", "tau_f", "k_1", "V_0"},
       {0.8, 0.4, 5.6, 0.02}},
      {EquationKind::MixtureOfGammas,
       "MixtureOfGammas",
       {"a_1", "a_2", "l", "c", "gamma_a_1", "gamma_a_2"},
       {6.0, 13.0, 1.0, 0.4, 1.0, 1.0}},
  };
  return kEquations;
}

// ============================================================================
// Exact Parameter Slot Mapping (`EquationSpec::params[0..7]`)
// ============================================================================
// Parameter order matches `tvb/datatypes/equations.py` default dict order and
// `tvb_stim.hpp` conventions. Unused trailing slots are 0.0.
//
//  0. Linear:
//       params[0] = a (default 1.0)
//       params[1] = b (default 0.0)
//       y = a * x + b
//
//  1. RescaleInterval:
//       params[0] = newMin (default 0.0)
//       params[1] = newMax (default 1.0)
//       params[2] = oldMin (default 0.0)
//       params[3] = oldMax (default 1.0)
//       y = (x - oldMin) * (newMax - newMin) / (oldMax - oldMin) + newMin
//
//  2. Absolute:
//       (no parameters)
//       y = abs(x)
//
//  3. Identity:
//       (no parameters)
//       y = x
//
//  4. Logarithm:
//       (no parameters)
//       y = log(x)
//
//  5. Gaussian:
//       params[0] = amp      (default 1.0)
//       params[1] = sigma    (default 1.0)
//       params[2] = midpoint (default 0.0)
//       params[3] = offset   (default 0.0)
//       y = (amp * exp(-((x - midpoint)^2 / (2.0 * sigma^2)))) + offset
//
//  6. DoubleGaussian:
//       params[0] = amp_1      (default 0.5)
//       params[1] = sigma_1    (default 20.0)
//       params[2] = midpoint_1 (default 0.0)
//       params[3] = amp_2      (default 1.0)
//       params[4] = sigma_2    (default 10.0)
//       params[5] = midpoint_2 (default 0.0)
//       y = (amp_1 * exp(-((x - midpoint_1)^2 / (2.0 * sigma_1^2))))
//         - (amp_2 * exp(-((x - midpoint_2)^2 / (2.0 * sigma_2^2))))
//
//  7. Sigmoid:
//       params[0] = amp    (default 1.0)
//       params[1] = radius (default 5.0)
//       params[2] = sigma  (default 1.0)
//       params[3] = offset (default 0.0)
//       y = (amp / (1.0 + exp(-1.8137993642342178 * (radius - x) / sigma))) + offset
//
//  8. GeneralizedSigmoid:
//       params[0] = low      (default 0.0)
//       params[1] = high     (default 1.0)
//       params[2] = midpoint (default 1.0)
//       params[3] = sigma    (default 0.3)
//       y = low + (high - low) / (1.0 + exp(-1.8137993642342178 * (x - midpoint) / sigma))
//
//  9. Sinusoid:
//       params[0] = amp       (default 1.0)
//       params[1] = frequency (default 0.01)
//       y = amp * sin(6.283185307179586 * frequency * x)
//
// 10. Cosine:
//       params[0] = amp       (default 1.0)
//       params[1] = frequency (default 0.01)
//       y = amp * cos(6.283185307179586 * frequency * x)
//
// 11. Alpha:
//       params[0] = onset (default 0.5)
//       params[1] = alpha (default 13.0)
//       params[2] = beta  (default 42.0)
//       y = (alpha * beta) / (beta - alpha) *
//           (exp(-alpha * (x - onset)) - exp(-beta * (x - onset)))
//           if (x - onset) > 0, else 0.0
//
// 12. PulseTrain:
//       params[0] = T     (default 42.0)
//       params[1] = tau   (default 13.0)
//       params[2] = amp   (default 1.0)
//       params[3] = onset (default 30.0)
//       y = amp if (x > onset) && (((x - onset) mod T) < tau), else 0.0
//
// 13. Gamma (HRFKernelEquation):
//       params[0] = tau       (default 1.08)
//       params[1] = n         (default 3.0)
//       params[2] = factorial (default 2.0; recomputed as (int(n)-1)! matching TVB)
//       params[3] = a         (default 0.1; post-grid normalization factor in eval_equation_grid)
//       pointwise y = ((x / tau)^(n - 1) * exp(-(x / tau))) / (tau * (int(n) - 1)!)
//       grid evaluate (TVB Gamma.evaluate): y_grid = (y_grid / max(y_grid)) * a
//
// 14. DoubleExponential (HRFKernelEquation):
//       params[0] = tau_1 (default 7.22)
//       params[1] = f_1   (default 0.03)
//       params[2] = amp_1 (default 0.1)
//       params[3] = tau_2 (default 7.4)
//       params[4] = f_2   (default 0.12)
//       params[5] = amp_2 (default 0.1)
//       params[6] = a     (default 0.1; post-grid normalization factor in eval_equation_grid)
//       params[7] = pi    (optional; if <= 0.0 uses 3.14159265358979323846)
//       pointwise y = (amp_1 * exp(-x / tau_1) * sin(2 * pi * f_1 * x))
//                   - (amp_2 * exp(-x / tau_2) * sin(2 * pi * f_2 * x))
//       grid evaluate (TVB DoubleExponential.evaluate): y_grid = (y_grid / max(y_grid)) * a
//
// 15. FirstOrderVolterra (HRFKernelEquation):
//       params[0] = tau_s (default 0.8)
//       params[1] = tau_f (default 0.4)
//       params[2] = k_1   (default 5.6; used by Bold monitor scaling, not kernel)
//       params[3] = V_0   (default 0.02; used by Bold monitor scaling, not kernel)
//       omega = sqrt(1 / tau_f - 1 / (4 * tau_s^2))
//       y = (1/3) * exp(-0.5 * (x / tau_s)) * sin(omega * x) / omega
//
// 16. MixtureOfGammas (HRFKernelEquation):
//       params[0] = a_1       (default 6.0)
//       params[1] = a_2       (default 13.0)
//       params[2] = l         (default 1.0)
//       params[3] = c         (default 0.4)
//       params[4] = gamma_a_1 (placeholder; computed via std::tgamma(a_1) matching TVB)
//       params[5] = gamma_a_2 (placeholder; computed via std::tgamma(a_2) matching TVB)
//       y = (l * x)^(a_1 - 1) * exp(-l * x) / Gamma(a_1)
//         - c * (l * x)^(a_2 - 1) * exp(-l * x) / Gamma(a_2)
// ============================================================================

/// @brief Evaluate @p eq pointwise at scalar @p x in float64 precision.
/// @param eq Equation specification.
/// @param x Scalar evaluation coordinate.
/// @return Float64 equation value at @p x.
inline double eval_equation(const EquationSpec &eq, double x) {
  constexpr double kPi = 3.14159265358979323846;
  constexpr double kTwoPi = 6.283185307179586;       // matches equations.py literal
  constexpr double kSigScale = 1.8137993642342178;   // pi / sqrt(3), equations.py literal
  const auto &p = eq.params;

  switch (eq.kind) {
    case EquationKind::Linear:
      return p[0] * x + p[1];

    case EquationKind::RescaleInterval: {
      const double span = p[3] - p[2];
      if (span == 0.0) {
        return std::isnan(x) ? x : p[0];
      }
      return (x - p[2]) * (p[1] - p[0]) / span + p[0];
    }

    case EquationKind::Absolute:
      return std::fabs(x);

    case EquationKind::Identity:
      return x;

    case EquationKind::Logarithm:
      return std::log(x);

    case EquationKind::Gaussian: {
      const double d = x - p[2];
      const double denom = 2.0 * p[1] * p[1];
      if (denom == 0.0) {
        if (std::isnan(d)) return d;
        return (d == 0.0 ? p[0] : 0.0) + p[3];
      }
      return (p[0] * std::exp(-(d * d) / denom)) + p[3];
    }

    case EquationKind::DoubleGaussian: {
      const double d1 = x - p[2];
      const double d2 = x - p[5];
      const double denom1 = 2.0 * p[1] * p[1];
      const double denom2 = 2.0 * p[4] * p[4];
      const double t1 = (denom1 == 0.0)
                            ? (std::isnan(d1) ? d1 : (d1 == 0.0 ? p[0] : 0.0))
                            : (p[0] * std::exp(-(d1 * d1) / denom1));
      const double t2 = (denom2 == 0.0)
                            ? (std::isnan(d2) ? d2 : (d2 == 0.0 ? p[3] : 0.0))
                            : (p[3] * std::exp(-(d2 * d2) / denom2));
      return t1 - t2;
    }

    case EquationKind::Sigmoid: {
      const double u = p[1] - x;
      if (p[2] == 0.0) {
        if (std::isnan(u)) return u;
        if (u > 0.0) return p[0] + p[3];
        if (u < 0.0) return p[3];
        return 0.5 * p[0] + p[3];
      }
      return (p[0] / (1.0 + std::exp(-kSigScale * u / p[2]))) + p[3];
    }

    case EquationKind::GeneralizedSigmoid: {
      const double u = x - p[2];
      if (p[3] == 0.0) {
        if (std::isnan(u)) return u;
        if (u > 0.0) return p[1];
        if (u < 0.0) return p[0];
        return 0.5 * (p[0] + p[1]);
      }
      return p[0] + (p[1] - p[0]) / (1.0 + std::exp(-kSigScale * u / p[3]));
    }

    case EquationKind::Sinusoid:
      return p[0] * std::sin(kTwoPi * p[1] * x);

    case EquationKind::Cosine:
      return p[0] * std::cos(kTwoPi * p[1] * x);

    case EquationKind::Alpha: {
      const double dt = x - p[0];
      if (dt > 0.0) {
        const double alpha = p[1];
        const double beta = p[2];
        if (std::abs(alpha - beta) < 1e-12) {
          return alpha * alpha * dt * std::exp(-alpha * dt);
        }
        return (alpha * beta) / (beta - alpha) *
               (std::exp(-alpha * dt) - std::exp(-beta * dt));
      }
      return 0.0;
    }

    case EquationKind::PulseTrain: {
      const double T = p[0];
      const double tau = p[1];
      const double amp = p[2];
      const double onset = p[3];
      if (x > onset && T > 0.0) {
        double phase = std::fmod(x - onset, T);
        if (phase < 0.0) phase += T;
        if (phase < tau) return amp;
      }
      return 0.0;
    }

    case EquationKind::Gamma: {
      if (std::isnan(x)) return x;
      const double tau = p[0];
      const double n = p[1];
      if (!std::isfinite(x) || !std::isfinite(n) || !std::isfinite(tau) ||
          tau <= 0.0 || n < 1.0 || x <= 0.0) {
        return 0.0;
      }
      const double t = x / tau;
      if (!std::isfinite(t) || t <= 0.0) {
        return 0.0;
      }
      return std::exp((n - 1.0) * std::log(t) - t - std::lgamma(n)) / tau;
    }

    case EquationKind::DoubleExponential: {
      const double tau1 = p[0];
      const double f1 = p[1];
      const double amp1 = p[2];
      const double tau2 = p[3];
      const double f2 = p[4];
      const double amp2 = p[5];
      const double pi = (p[7] > 0.0) ? p[7] : kPi;
      return (amp1 * std::exp(-x / tau1) * std::sin(2.0 * pi * f1 * x)) -
             (amp2 * std::exp(-x / tau2) * std::sin(2.0 * pi * f2 * x));
    }

    case EquationKind::FirstOrderVolterra: {
      if (std::isnan(x)) return x;
      const double tau_s = p[0];
      const double tau_f = p[1];
      if (!std::isfinite(x) || !std::isfinite(tau_s) || !std::isfinite(tau_f) ||
          x < 0.0 || tau_s <= 0.0 || tau_f <= 0.0) {
        return 0.0;
      }
      const double disc = 1.0 / tau_f - 1.0 / (4.0 * tau_s * tau_s);
      const double decay = (1.0 / 3.0) * std::exp(-0.5 * (x / tau_s));
      if (std::abs(disc) < 1e-24) {
        return decay * x;
      }
      if (disc < 0.0) {
        // Overdamped regime: sin(i*beta*x)/(i*beta) = sinh(beta*x)/beta,
        // evaluated in overflow-safe form since beta < 1/(2*tau_s).
        const double beta = std::sqrt(-disc);
        const double half_inv_tau_s = 0.5 / tau_s;
        return (1.0 / (6.0 * beta)) *
               (std::exp((beta - half_inv_tau_s) * x) -
                std::exp((-beta - half_inv_tau_s) * x));
      }
      const double omega = std::sqrt(disc);
      if (std::abs(omega) < 1e-12) {
        return decay * x;
      }
      return decay * (std::sin(omega * x) / omega);
    }

    case EquationKind::MixtureOfGammas: {
      if (std::isnan(x)) return x;
      const double a1 = p[0];
      const double a2 = p[1];
      const double l = p[2];
      const double c = p[3];
      if (!std::isfinite(x) || !std::isfinite(a1) || !std::isfinite(a2) ||
          !std::isfinite(l) || !std::isfinite(c) || x <= 0.0 || a1 <= 0.0 ||
          a2 <= 0.0 || l <= 0.0) {
        return 0.0;
      }
      const double lx = l * x;
      if (!std::isfinite(lx) || lx <= 0.0) {
        return 0.0;
      }
      const double log_lx = std::log(lx);
      const double term1 =
          std::exp((a1 - 1.0) * log_lx - lx - std::lgamma(a1));
      const double term2 =
          std::exp((a2 - 1.0) * log_lx - lx - std::lgamma(a2));
      return term1 - c * term2;
    }
  }
  return 0.0;
}

/// @brief Evaluate an equation across a discrete grid `xs[0..n-1]`, applying
///        TVB post-grid peak normalization (`_pattern /= max(_pattern); _pattern *= a`)
///        for `Gamma` and `DoubleExponential` HRF kernels.
/// @param eq Equation specification.
/// @param xs Input sample coordinates of length @p n.
/// @param out Output buffer of length @p n receiving evaluated values.
/// @param n Number of grid points (no-op if `0` or null pointers).
inline void eval_equation_grid(const EquationSpec &eq, const double *xs,
                               double *out, size_t n) {
  if (!xs || !out || n == 0) return;
  for (size_t i = 0; i < n; ++i) {
    out[i] = eval_equation(eq, xs[i]);
  }
  if (eq.kind == EquationKind::Gamma ||
      eq.kind == EquationKind::DoubleExponential) {
    double max_val = -std::numeric_limits<double>::infinity();
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
      if (std::isfinite(out[i])) {
        if (out[i] > max_val) max_val = out[i];
        const double abs_v = std::fabs(out[i]);
        if (abs_v > max_abs) max_abs = abs_v;
      }
    }
    const double a =
        (eq.kind == EquationKind::Gamma) ? eq.params[3] : eq.params[6];
    const double denom = (max_val > 0.0) ? max_val : max_abs;
    if (std::isfinite(denom) && denom > 0.0) {
      for (size_t i = 0; i < n; ++i) {
        out[i] = (out[i] / denom) * a;
      }
    }
  }
}

/// @}

}  // namespace tvb::ir

#include "../core/tvb_dual.hpp"

namespace tvb::ir {

/// @addtogroup tvb_models
/// @{

/// @brief Forward-mode AD evaluation of @p eq for `float`, `double`, or `Dual<T, K>`.
/// @tparam Scalar Real scalar or `tvb::ad::Dual<T, K>` type.
/// @param eq Equation specification.
/// @param x Input scalar or dual value.
/// @return Evaluated primal and tangent values matching @p Scalar.
template <typename Scalar>
inline Scalar eval_equation_ad(const EquationSpec &eq, const Scalar &x) {
  if constexpr (!::tvb::ad::DualTraits<std::decay_t<Scalar>>::is_dual) {
    return static_cast<Scalar>(
        eval_equation(eq, static_cast<double>(x)));
  } else {
    using Inner = ::tvb::ad::PromoteDoubleT<Scalar>;
    using ::tvb::ad::tvb_ad_fabs;
    using ::tvb::ad::tvb_ad_cos;
    using ::tvb::ad::tvb_ad_exp;
    using ::tvb::ad::tvb_ad_log;
    using ::tvb::ad::tvb_ad_sin;
    using ::tvb::ad::tvb_cast_scalar;

    constexpr double kPi = 3.14159265358979323846;
    constexpr double kTwoPi = 6.283185307179586;
    constexpr double kSigScale = 1.8137993642342178;
    const auto &p = eq.params;
    const Inner xd = tvb_cast_scalar<Inner>(x);
    const double xp = static_cast<double>(::tvb::ad::tvb_primal(xd));
    if (std::isnan(xp)) return tvb_cast_scalar<Scalar>(xd);

    auto wrap_const = [&](double v) -> Scalar {
      return tvb_cast_scalar<Scalar>(Inner(v));
    };

    switch (eq.kind) {
      case EquationKind::Linear:
        return tvb_cast_scalar<Scalar>(p[0] * xd + p[1]);
      case EquationKind::RescaleInterval: {
        const double denom = p[3] - p[2];
        if (denom == 0.0 || !std::isfinite(denom)) {
          return wrap_const(eval_equation(eq, xp));
        }
        return tvb_cast_scalar<Scalar>(
            (xd - p[2]) * ((p[1] - p[0]) / denom) + p[0]);
      }
      case EquationKind::Absolute:
        return tvb_cast_scalar<Scalar>(tvb_ad_fabs(xd));
      case EquationKind::Identity:
        return x;
      case EquationKind::Logarithm:
        return tvb_cast_scalar<Scalar>(tvb_ad_log(xd));
      case EquationKind::Gaussian: {
        const double denom = 2.0 * p[1] * p[1];
        if (denom == 0.0) return wrap_const(eval_equation(eq, xp));
        const Inner d = xd - p[2];
        return tvb_cast_scalar<Scalar>(
            p[0] * tvb_ad_exp(-(d * d) / denom) + p[3]);
      }
      case EquationKind::DoubleGaussian: {
        const double denom1 = 2.0 * p[1] * p[1];
        const double denom2 = 2.0 * p[4] * p[4];
        const Inner d1 = xd - p[2];
        const Inner d2 = xd - p[5];
        const Inner g1 = (denom1 == 0.0)
                             ? tvb_cast_scalar<Inner>((xp - p[2] == 0.0) ? p[0] : 0.0)
                             : (p[0] * tvb_ad_exp(-(d1 * d1) / denom1));
        const Inner g2 = (denom2 == 0.0)
                             ? tvb_cast_scalar<Inner>((xp - p[5] == 0.0) ? p[3] : 0.0)
                             : (p[3] * tvb_ad_exp(-(d2 * d2) / denom2));
        return tvb_cast_scalar<Scalar>(g1 - g2);
      }
      case EquationKind::Sigmoid: {
        if (p[2] == 0.0) return wrap_const(eval_equation(eq, xp));
        const Inner expo = (-kSigScale / p[2]) * (p[1] - xd);
        if (static_cast<double>(::tvb::ad::tvb_primal(expo)) > 0.0) {
          const Inner en = tvb_ad_exp(-expo);
          return tvb_cast_scalar<Scalar>(p[3] + p[0] * (en / (1.0 + en)));
        }
        return tvb_cast_scalar<Scalar>(
            p[3] + p[0] / (1.0 + tvb_ad_exp(expo)));
      }
      case EquationKind::GeneralizedSigmoid: {
        if (p[3] == 0.0) return wrap_const(eval_equation(eq, xp));
        const Inner expo = (-kSigScale / p[3]) * (xd - p[2]);
        if (static_cast<double>(::tvb::ad::tvb_primal(expo)) > 0.0) {
          const Inner en = tvb_ad_exp(-expo);
          return tvb_cast_scalar<Scalar>(
              p[0] + (p[1] - p[0]) * (en / (1.0 + en)));
        }
        return tvb_cast_scalar<Scalar>(
            p[0] + (p[1] - p[0]) / (1.0 + tvb_ad_exp(expo)));
      }
      case EquationKind::Sinusoid:
        return tvb_cast_scalar<Scalar>(p[0] * tvb_ad_sin(kTwoPi * p[1] * xd));
      case EquationKind::Cosine:
        return tvb_cast_scalar<Scalar>(p[0] * tvb_ad_cos(kTwoPi * p[1] * xd));
      case EquationKind::Alpha: {
        const Inner dt = xd - p[0];
        if (xp > p[0]) {
          const double a = p[1], b = p[2];
          if (std::abs(a - b) < 1e-12) {
            return tvb_cast_scalar<Scalar>(a * a * dt * tvb_ad_exp(-a * dt));
          }
          return tvb_cast_scalar<Scalar>(
              ((a * b) / (b - a)) *
              (tvb_ad_exp(-a * dt) - tvb_ad_exp(-b * dt)));
        }
        return wrap_const(0.0);
      }
      case EquationKind::PulseTrain:
        return wrap_const(eval_equation(eq, xp));
      case EquationKind::Gamma: {
        const double tau = p[0], n = p[1];
        if (!std::isfinite(xp) || !std::isfinite(n) || !std::isfinite(tau) ||
            tau <= 0.0 || n < 1.0 || xp <= 0.0) {
          return wrap_const(0.0);
        }
        const Inner t = xd / tau;
        const double pt = static_cast<double>(::tvb::ad::tvb_primal(t));
        if (!std::isfinite(pt) || pt <= 0.0) {
          return wrap_const(0.0);
        }
        return tvb_cast_scalar<Scalar>(
            tvb_ad_exp((n - 1.0) * tvb_ad_log(t) - t - std::lgamma(n)) / tau);
      }
      case EquationKind::DoubleExponential: {
        const double pi = (p[7] > 0.0) ? p[7] : kPi;
        return tvb_cast_scalar<Scalar>(
            (p[2] * tvb_ad_exp(-xd / p[0]) * tvb_ad_sin(2.0 * pi * p[1] * xd)) -
            (p[5] * tvb_ad_exp(-xd / p[3]) * tvb_ad_sin(2.0 * pi * p[4] * xd)));
      }
      case EquationKind::FirstOrderVolterra: {
        const double tau_s = p[0], tau_f = p[1];
        if (!std::isfinite(xp) || !std::isfinite(tau_s) ||
            !std::isfinite(tau_f) || xp < 0.0 || tau_s <= 0.0 || tau_f <= 0.0) {
          return wrap_const(0.0);
        }
        const double disc = 1.0 / tau_f - 1.0 / (4.0 * tau_s * tau_s);
        const Inner decay = (1.0 / 3.0) * tvb_ad_exp(-0.5 * (xd / tau_s));
        if (std::abs(disc) < 1e-24) {
          return tvb_cast_scalar<Scalar>(decay * xd);
        }
        if (disc < 0.0) {
          const double beta = std::sqrt(-disc);
          const double half_inv_ts = 0.5 / tau_s;
          return tvb_cast_scalar<Scalar>(
              (1.0 / (6.0 * beta)) *
              (tvb_ad_exp((beta - half_inv_ts) * xd) -
               tvb_ad_exp((-beta - half_inv_ts) * xd)));
        }
        const double omega = std::sqrt(disc);
        if (std::abs(omega) < 1e-12) {
          return tvb_cast_scalar<Scalar>(decay * xd);
        }
        return tvb_cast_scalar<Scalar>(decay * (tvb_ad_sin(omega * xd) / omega));
      }
      case EquationKind::MixtureOfGammas: {
        const double a1 = p[0], a2 = p[1], l = p[2], c = p[3];
        if (!std::isfinite(xp) || !std::isfinite(a1) || !std::isfinite(a2) ||
            !std::isfinite(l) || !std::isfinite(c) || xp <= 0.0 || a1 <= 0.0 ||
            a2 <= 0.0 || l <= 0.0) {
          return wrap_const(0.0);
        }
        const Inner lx = l * xd;
        const double plx = static_cast<double>(::tvb::ad::tvb_primal(lx));
        if (!std::isfinite(plx) || plx <= 0.0) {
          return wrap_const(0.0);
        }
        const Inner log_lx = tvb_ad_log(lx);
        const Inner t1 = tvb_ad_exp((a1 - 1.0) * log_lx - lx - std::lgamma(a1));
        const Inner t2 = tvb_ad_exp((a2 - 1.0) * log_lx - lx - std::lgamma(a2));
        return tvb_cast_scalar<Scalar>(t1 - c * t2);
      }
    }
    return wrap_const(eval_equation(eq, xp));
  }
}

/// @}

}  // namespace tvb::ir
