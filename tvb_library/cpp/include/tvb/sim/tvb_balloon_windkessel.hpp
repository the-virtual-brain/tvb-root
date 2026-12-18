#pragma once

/// @file tvb_balloon_windkessel.hpp
/// @brief Pure C++17 nonlinear Balloon-Windkessel hemodynamic BOLD model
///        (Friston et al. 2000; Stephan et al. 2007 revised readout).

#include <cmath>

namespace tvb::balloon_windkessel {

/// @addtogroup tvb_sim
/// @{

/// @brief Biophysical Balloon-Windkessel hemodynamic and BOLD signal parameters.
struct Parameters {
  /// Signal decay time constant `tau_s` in seconds.
  double signal_decay_s{};
  /// Feedback denominator `tau_f` in seconds^2 (not a rate).
  double flow_feedback_s2{};
  /// Mean venous transit time `tau_0` in seconds.
  double transit_time_s{};
  /// Grubb's vessel stiffness exponent `alpha` in `(0, 1]`.
  double grubb_exponent{};
  /// Resting net oxygen extraction fraction `E_0` in `(0, 1)`.
  double resting_extraction{};
  /// Intravascular-to-extravascular signal ratio `epsilon`.
  double intravascular_ratio{};
  /// Frequency offset `nu_0` at the outer surface of magnetized vessels in Hz.
  double frequency_offset_hz{};
  /// Intravascular relaxation rate slope `r_0` in `s^-1`.
  double relaxation_rate_per_s{};
  /// Echo time `TE` in seconds.
  double echo_time_s{};
  /// Resting venous blood volume fraction `V_0` in `(0, 1)`.
  double resting_blood_volume{};
};

/// @brief Default Stephan et al. (2007) nominal Balloon-Windkessel parameters (3T).
inline constexpr Parameters kNominalParameters{
    0.65, 0.41, 0.98, 0.32, 0.4, 0.5, 40.3, 25.0, 0.04, 0.04,
};

/// @brief Four-variable hemodynamic state `(signal, inflow, volume, deoxy)` for one region.
struct State {
  /// Vasodilatory signal `s` (`s^-1`).
  double signal = 0.0;
  /// Normalized cerebral blood inflow `f_in`.
  double inflow = 1.0;
  /// Normalized venous blood volume `v`.
  double volume = 1.0;
  /// Normalized deoxyhemoglobin content `q`.
  double deoxy = 1.0;
};

/// @brief Status returned by @ref tvb::balloon_windkessel::advance_10ms without mutating caller state on error.
enum class AdvanceResult {
  ok,             ///< Step succeeded; @p state and @p bold_sum updated.
  invalid_input,  ///< Non-finite or out-of-domain initial state, parameters, or substeps.
  domain_failure  ///< Non-finite intermediate RK4 stage or BOLD readout encountered.
};

namespace detail {

inline bool positive_finite(double x) {
  return std::isfinite(x) && x > 0.0;
}

inline bool valid_state(const State &x) {
  return std::isfinite(x.signal) && positive_finite(x.inflow) &&
         positive_finite(x.volume) && positive_finite(x.deoxy);
}

inline bool valid_parameters(const Parameters &p) {
  return positive_finite(p.signal_decay_s) && positive_finite(p.flow_feedback_s2) &&
         positive_finite(p.transit_time_s) && positive_finite(p.grubb_exponent) &&
         p.grubb_exponent <= 1.0 && positive_finite(p.resting_extraction) &&
         p.resting_extraction < 1.0 && positive_finite(p.intravascular_ratio) &&
         positive_finite(p.frequency_offset_hz) && positive_finite(p.relaxation_rate_per_s) &&
         positive_finite(p.echo_time_s) && positive_finite(p.resting_blood_volume) &&
         p.resting_blood_volume < 1.0;
}

inline State derivative(const State &x, const Parameters &p, double drive_per_s2,
                        double outflow_exponent, double log_unextracted) {
  const double outflow = std::pow(x.volume, outflow_exponent);
  const double extraction = -std::expm1(log_unextracted / x.inflow);
  return {drive_per_s2 - x.signal / p.signal_decay_s - (x.inflow - 1.0) / p.flow_feedback_s2,
          x.signal,
          (x.inflow - outflow) / p.transit_time_s,
          (x.inflow * extraction / p.resting_extraction - outflow * x.deoxy / x.volume) /
              p.transit_time_s};
}

inline State shift(const State &x, double dt_s, const State &slope) {
  return {x.signal + dt_s * slope.signal, x.inflow + dt_s * slope.inflow,
          x.volume + dt_s * slope.volume, x.deoxy + dt_s * slope.deoxy};
}

inline State rk4_slopes(const State &a, const State &b, const State &c, const State &d) {
  return {a.signal + 2.0 * (b.signal + c.signal) + d.signal,
          a.inflow + 2.0 * (b.inflow + c.inflow) + d.inflow,
          a.volume + 2.0 * (b.volume + c.volume) + d.volume,
          a.deoxy + 2.0 * (b.deoxy + c.deoxy) + d.deoxy};
}

}  // namespace detail

/// @brief Advance Balloon-Windkessel ODE by 10 ms using @p substeps RK4 substeps
///        under held @p drive_per_s2, accumulating endpoint BOLD into @p bold_sum.
///
/// Neither @p state nor @p bold_sum is modified on failure; no clipping or retry.
/// @param state In/out hemodynamic state updated on `AdvanceResult::ok`.
/// @param p Validated Balloon-Windkessel parameters.
/// @param drive_per_s2 Held neural drive input (`s^-2`) over the 10 ms interval.
/// @param substeps Number of uniform RK4 substeps dividing 10 ms (`>= 1`).
/// @param bold_sum In/out BOLD signal accumulator incremented by each substep readout.
/// @return @ref AdvanceResult indicating success or domain/input failure.
inline AdvanceResult advance_10ms(State &state, const Parameters &p, double drive_per_s2,
                                  int substeps, double &bold_sum) {
  if (substeps <= 0 || !std::isfinite(drive_per_s2) || !std::isfinite(bold_sum) ||
      !detail::valid_state(state) || !detail::valid_parameters(p)) {
    return AdvanceResult::invalid_input;
  }

  const double h = 0.010 / substeps;
  const double outflow_exponent = 1.0 / p.grubb_exponent;
  const double log_unextracted = std::log1p(-p.resting_extraction);
  const double extraction_echo = p.resting_extraction * p.echo_time_s;
  const double k1 = 4.3 * p.frequency_offset_hz * extraction_echo;
  const double k2 = p.intravascular_ratio * p.relaxation_rate_per_s * extraction_echo;
  const double k3 = 1.0 - p.intravascular_ratio;
  if (!std::isfinite(outflow_exponent) || !std::isfinite(k1) || !std::isfinite(k2)) {
    return AdvanceResult::domain_failure;
  }

  State x = state;
  double sum = bold_sum;
  const auto slope = [&](const State &stage) {
    return detail::derivative(stage, p, drive_per_s2, outflow_exponent, log_unextracted);
  };
  for (int i = 0; i < substeps; ++i) {
    // Classical RK4 for smooth dynamics within each held-drive interval.
    const State a = slope(x);
    const State at_b = detail::shift(x, 0.5 * h, a);
    if (!detail::valid_state(at_b)) return AdvanceResult::domain_failure;
    const State b = slope(at_b);
    const State at_c = detail::shift(x, 0.5 * h, b);
    if (!detail::valid_state(at_c)) return AdvanceResult::domain_failure;
    const State c = slope(at_c);
    const State at_d = detail::shift(x, h, c);
    if (!detail::valid_state(at_d)) return AdvanceResult::domain_failure;
    const State d = slope(at_d);
    x = detail::shift(x, h / 6.0, detail::rk4_slopes(a, b, c, d));
    if (!detail::valid_state(x)) return AdvanceResult::domain_failure;

    // Stephan et al. (2007), revised nonlinear readout (Eq. 12).
    sum += p.resting_blood_volume * (k1 * (1.0 - x.deoxy) +
                                    k2 * (1.0 - x.deoxy / x.volume) +
                                    k3 * (1.0 - x.volume));
    if (!std::isfinite(sum)) return AdvanceResult::domain_failure;
  }
  state = x;
  bold_sum = sum;
  return AdvanceResult::ok;
}

/// @}

}  // namespace tvb::balloon_windkessel
