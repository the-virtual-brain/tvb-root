#pragma once
/// @file tvb_features.hpp
/// @brief Pure C++17 feature extraction kernels for TVB C++ backend.
//
// Zero nanobind / Python / SciPy / FFTW dependencies; compiles cleanly with
// g++ 13, Clang, and Emscripten em++ (-msimd128).
//
// Two tiers:
//   Tier 1 — Online streaming accumulator (`template <int W> OnlineFeatureAccum`)
//     Consumes observed rows `(n_voi, n_node, W)` per sample step in `double`
//     precision with O(n_voi * n_node * W) memory (zero time-series storage).
//     Computes: mean, var (ddof=0), std (ddof=0), min, max, rms, abs_energy,
//     average_power, auc (matches features.py: sum/N), auc_trapz (dt-scaled
//     trapezoidal integral), zero_crossing, burstiness, moments (orders 0..4),
//     skewness (scipy bias=True), kurtosis (scipy Fisher=True, bias=True),
//     and centroid.
//
//   Tier 2 — Batch post-run kernels over contiguous `(n_series, n_time)` arrays
//     * `compute_order_stats`: median, mad (mean_abs_dev), median_abs_dev,
//       iqr (linear-interpolated Q75 - Q25 matching np.percentile),
//       entropy (20-bin Shannon entropy matching features.py:calc_entropy).
//     * `compute_welch_psd`: self-contained radix-2 Cooley-Tukey FFT (+ Bluestein
//       for non-power-of-two nperseg < 256) implementing Hann-windowed
//       50%-overlap Welch PSD (`nperseg = min(256, n_time)`, `detrend=False`,
//       `scaling='density'`).
//     * `compute_batch_features`: unified batch entry point computing all
//       requested Tier-1, order-stat, and spectral features in minimal passes
//       (a single streaming pass + at most one sort + at most one Welch pass
//       per series).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../core/thread_pool.hpp"

#include "tvb_feature_registry.hpp"

/// @cond
#ifndef TVB_M_PI
#define TVB_M_PI 3.14159265358979323846
#endif
/// @endcond

namespace tvb {

/// @addtogroup tvb_sim
/// @{

// ------------------------------------------------------------------ //
// Feature metadata & parameters
// ------------------------------------------------------------------ //

/// @brief Spatial reduction policy applied before computing summary features.
enum class SpatialReduction : int32_t {
  None = 0,      ///< Retain all `n_space` channels without reduction.
  Mean = 1,      ///< Average across `n_space` into a single spatial channel.
  MeanStd = 2,   ///< Reduce `n_space` into 2 channels: spatial mean and spatial std.
  RoiSubset = 3, ///< Gather only the channels indexed by @ref FeatureParams::roi_indices.
};

/// @brief Configuration parameters controlling spectral, FC/FCD, peak, and windowing feature extraction.
struct FeatureParams {
  double fs = 1.0;                                 ///< Sampling frequency in Hz (`> 0` for spectral/STFT features).
  int bins = 20;                                   ///< Histogram bin count for Shannon `entropy`.
  int order = 4;                                   ///< Maximum moment order (`0..4` for `moments`, `0..64` for `spectrum_moments`).
  bool has_band = false;                           ///< True when `[lo, hi]` frequency band selection is active.
  double lo = 0.0;                                 ///< Lower frequency bound in Hz when @ref has_band is true.
  double hi = 0.0;                                 ///< Upper frequency bound in Hz when @ref has_band is true.

  double burn_in_ms = 0.0;                         ///< Initial burn-in duration in ms excluded when `times_ms` is supplied.
  std::vector<std::pair<double, double>> windows_ms; ///< Optional `[start_ms, end_ms)` time windows.
  double peak_threshold = 0.0;                     ///< Minimum local-maximum amplitude for peak detection.
  double peak_min_distance_ms = 10.0;              ///< Minimum refractory interval in ms between consecutive peaks.
  std::vector<double> sc_tril;                     ///< Reference strict lower-triangular SC vector for `fc_sc_corr`.
  int fcd_win_samples = 10;                        ///< FCD sliding window length in samples (`>= 2`).
  int fcd_step_samples = 2;                        ///< FCD sliding window stride in samples (`>= 1`).
  int stft_win_samples = 64;                       ///< STFT Hann window length in samples (`>= 2`).
  int stft_hop_samples = 32;                       ///< STFT hop length in samples (`>= 1`).
  double stft_f_max_hz = 60.0;                     ///< Maximum STFT frequency bin retained in Hz (`> 0`).
  double fc_shrinkage = 0.05;                      ///< Shrinkage applied prior to Fisher-z transform (`[0, 1)`).
  int welch_nperseg = 256;                         ///< Requested Welch segment length in samples (`>= 1`).
  int welch_noverlap = -1;                         ///< Welch segment overlap (`-1` selects 50% overlap).
  bool welch_log = false;                          ///< Apply `log(psd + 1e-12)` to `welch_psd` outputs.
  double soft_peak_temp = 1.0;                     ///< Softmax temperature for `soft_peak_freq` (`> 0`).
  SpatialReduction spatial_reduction = SpatialReduction::None; ///< Spatial aggregation policy.
  std::vector<int32_t> roi_indices;                ///< Selected 0-based channel indices when `spatial_reduction == RoiSubset`.
};

/// @brief Computed feature tensor output with shape metadata for one feature name.
struct BatchFeatureOutput {
  std::string name;               ///< Canonical feature name.
  int n_components = 1;           ///< Leading component count (`1` for scalar features).
  int n_freq = 0;                 ///< Frequency bin count (`> 0` for spectral/STFT outputs).
  std::vector<double> freqs;      ///< Frequency grid in Hz of length @ref n_freq.
  int n_space_out = -1;           ///< Effective output spatial/pair extent (`>= 0` overrides caller `n_space`).
  int n_tokens = 0;               ///< Number of STFT frames when @ref is_stft_tokens is true.
  int d_tok = 0;                  ///< Flattened token width `n_outer * n_space_out * n_modes * n_freq` (`stft_tokens`).
  int n_windows = 1;              ///< Window count (`1` when @ref has_windows is false).
  bool has_windows = false;       ///< True when explicit `windows_ms` axis is present.
  bool is_multi_component = false;///< True when @ref data includes an explicit `n_components` axis.
  bool is_stft_tokens = false;    ///< True for `"stft_tokens"` `(n_tokens, d_tok)` layout.
  bool is_pair_feature = false;   ///< True when @ref n_space_out spans `N*(N-1)/2` lower-triangular pairs.
  /// Flattened float64 feature tensor matching the feature's canonical layout.
  std::vector<double> data;
};

/// @brief Return a double-precision quiet NaN sentinel.
/// @return IEEE 754 quiet NaN.
inline double quiet_nan() {
  return std::numeric_limits<double>::quiet_NaN();
}

namespace detail {

inline size_t checked_mul(size_t a, size_t b, const char *ctx) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error(std::string(ctx) + ": size overflow");
  }
  return a * b;
}

inline size_t pair_count_tril(int N) {
  if (N < 2) return 0u;
  return checked_mul(static_cast<size_t>(N), static_cast<size_t>(N - 1),
                     "pair_count_tril") /
         2u;
}

inline const tvb::ir::FeatureSpec *find_online_feature_spec(
    const std::string &name) {
  const auto *sp = tvb::ir::FeatureRegistry::instance().find(name);
  if (sp == nullptr || !sp->supports_online || sp->canonical_name != name) {
    return nullptr;
  }
  return sp;
}

inline bool is_tier1_scalar_feature(const std::string &name) {
  const auto *sp = find_online_feature_spec(name);
  return sp != nullptr && sp->tier == tvb::ir::FeatureTier::Tier1Scalar;
}

inline bool is_peak_feature(const std::string &name) {
  const auto *sp = find_online_feature_spec(name);
  return sp != nullptr && sp->tier == tvb::ir::FeatureTier::Tier1Peak;
}

inline bool is_fc_feature(const std::string &name) {
  const auto *sp = find_online_feature_spec(name);
  return sp != nullptr && sp->tier == tvb::ir::FeatureTier::Tier1Fc;
}

inline bool is_coherence_feature(const std::string &name) {
  const auto *sp = find_online_feature_spec(name);
  return sp != nullptr && sp->is_coherence;
}

inline bool is_multi_component_feature(const std::string &name) {
  const auto *sp = find_online_feature_spec(name);
  return sp != nullptr && sp->is_multi_component;
}

inline bool is_tier2_sbi_feature(const std::string &name) {
  const auto *sp = find_online_feature_spec(name);
  return sp != nullptr && sp->tier == tvb::ir::FeatureTier::Tier2Sbi;
}

struct FeatureLayout {
  int n_components = 1;
  int n_freq = 0;
  int n_space_out = 0;
  int n_tokens = 0;
  int d_tok = 0;
  bool is_multi_component = false;
  bool is_psd_raw = false;
  bool is_stft_tokens = false;
  bool is_pair_feature = false;
  size_t per_win = 0u;
};

FeatureLayout resolve_feature_layout(
    const std::string &name, int order, int n_sp_eff, size_t n_pairs_eff,
    size_t ns_eff, size_t ng, int max_welch_nfreq, int max_welch_nsel,
    int stft_n_f_tok, int max_stft_tokens, int d_tok);

}  // namespace detail

/// @brief Compute the effective number of spatial channels after applying `SpatialReduction`.
/// @param params Feature configuration specifying `spatial_reduction` and `roi_indices`.
/// @param n_space Input spatial dimension size.
/// @return Reduced spatial channel count.
int effective_spatial_count(const FeatureParams &params, int n_space);

/// @brief Validate `FeatureParams` fields and optional spatial index bounds.
/// @param params Feature parameters to validate.
/// @param n_space Optional spatial dimension (`>= 0` validates `roi_indices` bounds).
/// @throws std::invalid_argument If numeric parameters are out of domain.
/// @throws std::out_of_range If `roi_indices` exceeds `[0, n_space)`.
void validate_feature_params(const FeatureParams &params, int n_space = -1);

// ------------------------------------------------------------------ //
// Tier 1: Online streaming accumulator (template <int W>)
// ------------------------------------------------------------------ //

/// @brief SIMD-width online streaming accumulator for Tier-1 time-series moments, range, and crossings.
/// @tparam W SIMD lane width (number of batched trajectories packed innermost).
template <int W>
struct OnlineFeatureAccum {
  static constexpr int WIDTH = W; ///< Compile-time SIMD lane width.

  int n_voi = 0;            ///< Number of observed variables of interest.
  int n_node = 0;           ///< Number of spatial nodes/channels.
  double dt_sample = 1.0;   ///< Sample interval in ms used by trapezoidal `auc_trapz`.
  uint64_t n = 0;           ///< Number of samples accumulated so far.
  bool has_prev = false;    ///< True after at least one sample has been observed.

  // Struct-of-Arrays sized (n_voi * n_node * W) with W innermost for SIMD.
  std::vector<double> mean;            ///< Running mean `(n_voi * n_node * W)`.
  std::vector<double> M2;              ///< Running 2nd central moment sum `(n_voi * n_node * W)`.
  std::vector<double> M3;              ///< Running 3rd central moment sum `(n_voi * n_node * W)`.
  std::vector<double> M4;              ///< Running 4th central moment sum `(n_voi * n_node * W)`.
  std::vector<double> min_v;           ///< Running minimum `(n_voi * n_node * W)`.
  std::vector<double> max_v;           ///< Running maximum `(n_voi * n_node * W)`.
  std::vector<double> sum_abs;         ///< Sum of absolute values `(n_voi * n_node * W)`.
  std::vector<double> sum_sq;          ///< Sum of squared values `(n_voi * n_node * W)`.
  std::vector<double> sum_t_x;         ///< Weighted sum `sum(t * x)` for centroid `(n_voi * n_node * W)`.
  std::vector<double> prev_x;          ///< Previous sample value `(n_voi * n_node * W)`.
  std::vector<double> zero_crossings;  ///< Sign-change count `(n_voi * n_node * W)`.
  std::vector<double> sum_trapz;       ///< Trapezoidal integral accumulator `(n_voi * n_node * W)`.
  std::vector<uint8_t> nonfinite;      ///< Per-series non-finite poison flags `(n_voi * n_node * W)`.

  /// @brief Reset and size internal buffers for `(n_voi_, n_node_, W)` series with strong exception safety.
  /// @param n_voi_ Number of VOIs (`>= 0`).
  /// @param n_node_ Number of spatial nodes (`>= 0`).
  /// @param dt_sample_ Sampling period in ms for `auc_trapz`.
  /// @throws std::invalid_argument If dimensions are negative.
  /// @throws std::overflow_error If total element count overflows `size_t` or `vector::max_size()`.
  void reset(int n_voi_, int n_node_, double dt_sample_ = 1.0) {
    if (n_voi_ < 0 || n_node_ < 0) {
      throw std::invalid_argument("OnlineFeatureAccum::reset: negative shape");
    }
    const size_t sv = static_cast<size_t>(n_voi_);
    const size_t sn = static_cast<size_t>(n_node_);
    const size_t sw = static_cast<size_t>(W);
    if (sv > 0u && sn > std::numeric_limits<size_t>::max() / sv) {
      throw std::overflow_error(
          "OnlineFeatureAccum::reset: n_voi * n_node size_t overflow");
    }
    const size_t n_sn = sv * sn;
    if (n_sn > std::numeric_limits<size_t>::max() / sw) {
      throw std::overflow_error(
          "OnlineFeatureAccum::reset: n_voi * n_node * W size_t overflow");
    }
    const size_t total = n_sn * sw;
    if (total > mean.max_size() || total > nonfinite.max_size()) {
      throw std::overflow_error(
          "OnlineFeatureAccum::reset: requested allocation exceeds vector::max_size");
    }
    // Stage all allocations in a temporary object so std::bad_alloc leaves
    // *this untouched (strong exception safety; no dangling n_voi/n_node).
    OnlineFeatureAccum<W> tmp;
    tmp.n_voi = n_voi_;
    tmp.n_node = n_node_;
    tmp.dt_sample = dt_sample_;
    tmp.n = 0;
    tmp.has_prev = false;
    tmp.mean.assign(total, 0.0);
    tmp.M2.assign(total, 0.0);
    tmp.M3.assign(total, 0.0);
    tmp.M4.assign(total, 0.0);
    tmp.min_v.assign(total, 0.0);
    tmp.max_v.assign(total, 0.0);
    tmp.sum_abs.assign(total, 0.0);
    tmp.sum_sq.assign(total, 0.0);
    tmp.sum_t_x.assign(total, 0.0);
    tmp.prev_x.assign(total, 0.0);
    tmp.zero_crossings.assign(total, 0.0);
    tmp.sum_trapz.assign(total, 0.0);
    tmp.nonfinite.assign(total, 0);
    *this = std::move(tmp);
  }

  /// @brief Return total number of independent scalar series (`n_voi * n_node * W`).
  /// @return Total series count.
  size_t num_series() const {
    return static_cast<size_t>(n_voi) * static_cast<size_t>(n_node) *
           static_cast<size_t>(W);
  }

  /// @brief Ingest one sample row of shape `(n_voi, n_node, W)` into online statistics.
  /// @tparam T Input scalar type (`float` or `double`).
  /// @param obs_row Row-major sample buffer of length `num_series()`.
  template <typename T>
  void update_typed(const T *obs_row) {
    const size_t n_sn =
        static_cast<size_t>(n_voi) * static_cast<size_t>(n_node);
    if (n_sn == 0) {
      has_prev = true;
      n += 1;
      return;
    }
    if (!has_prev) {
      for (size_t s = 0; s < n_sn; ++s) {
        const size_t base = s * static_cast<size_t>(W);
        const T *xr = obs_row + base;
        double *p_mean = mean.data() + base;
        double *p_min = min_v.data() + base;
        double *p_max = max_v.data() + base;
        double *p_sabs = sum_abs.data() + base;
        double *p_ssq = sum_sq.data() + base;
        double *p_prev = prev_x.data() + base;
        uint8_t *p_nf = nonfinite.data() + base;
#pragma omp simd
        for (int w = 0; w < W; ++w) {
          const double x = static_cast<double>(xr[w]);
          const double x2 = x * x;
          p_nf[w] =
              static_cast<uint8_t>(!std::isfinite(x) || !std::isfinite(x2));
          p_mean[w] = x;
          p_min[w] = x;
          p_max[w] = x;
          p_sabs[w] = std::fabs(x);
          p_ssq[w] = x2;
          p_prev[w] = x;
        }
      }
      has_prev = true;
      n = 1;
      return;
    }

    const double n0 = static_cast<double>(n);
    const double n1 = static_cast<double>(n + 1);
    const double inv_n1 = 1.0 / n1;
    const double t_idx = static_cast<double>(n);
    const double c4 = n1 * n1 - 3.0 * n1 + 3.0;
    const double c3 = n1 - 2.0;
    const double half_dt = 0.5 * dt_sample;

    for (size_t s = 0; s < n_sn; ++s) {
      const size_t base = s * static_cast<size_t>(W);
      const T *xr = obs_row + base;
      double *p_mean = mean.data() + base;
      double *p_M2 = M2.data() + base;
      double *p_M3 = M3.data() + base;
      double *p_M4 = M4.data() + base;
      double *p_min = min_v.data() + base;
      double *p_max = max_v.data() + base;
      double *p_sabs = sum_abs.data() + base;
      double *p_ssq = sum_sq.data() + base;
      double *p_stx = sum_t_x.data() + base;
      double *p_prev = prev_x.data() + base;
      double *p_zc = zero_crossings.data() + base;
      double *p_trapz = sum_trapz.data() + base;
      uint8_t *p_nf = nonfinite.data() + base;

#pragma omp simd
      for (int w = 0; w < W; ++w) {
        const double x = static_cast<double>(xr[w]);
        if (!std::isfinite(x)) {
          p_nf[w] = 1;
        }
        // Pébay / Chan-Golub-LeVeque online central moments (orders 1..4)
        const double mu = p_mean[w];
        const double delta = x - mu;
        const double delta_n = delta * inv_n1;
        const double delta_n2 = delta_n * delta_n;
        const double term1 = delta * delta_n * n0;
        p_mean[w] = mu + delta_n;

        const double m2 = p_M2[w];
        const double m3 = p_M3[w];
        p_M4[w] +=
            term1 * delta_n2 * c4 + 6.0 * delta_n2 * m2 - 4.0 * delta_n * m3;
        p_M3[w] = m3 + term1 * delta_n * c3 - 3.0 * delta_n * m2;
        p_M2[w] = m2 + term1;

        p_min[w] = (x < p_min[w]) ? x : p_min[w];
        p_max[w] = (x > p_max[w]) ? x : p_max[w];
        p_sabs[w] += std::fabs(x);
        p_ssq[w] += x * x;
        p_stx[w] += t_idx * x;

        const double px = p_prev[w];
        p_zc[w] +=
            static_cast<double>(std::signbit(px) != std::signbit(x));
        p_trapz[w] += (px + x) * half_dt;
        p_prev[w] = x;
        if (!std::isfinite(p_M2[w]) || !std::isfinite(p_M3[w]) ||
            !std::isfinite(p_M4[w]) || !std::isfinite(p_ssq[w])) {
          p_nf[w] = 1;
        }
      }
    }
    n += 1;
  }

  /// @brief Ingest one `float` sample row `(n_voi, n_node, W)`.
  /// @param obs_row Row-major sample buffer of length `num_series()`.
  void update(const float *obs_row) { update_typed<float>(obs_row); }
  /// @brief Ingest one `double` sample row `(n_voi, n_node, W)`.
  /// @param obs_row Row-major sample buffer of length `num_series()`.
  void update(const double *obs_row) { update_typed<double>(obs_row); }

  /// @brief Return `true` if @p name is a supported Tier-1 online scalar or moment feature.
  /// @param name Canonical feature name.
  /// @return True when @ref finalize_into supports @p name.
  static bool is_online_feature(const std::string &name) {
    const auto *sp = detail::find_online_feature_spec(name);
    return sp != nullptr &&
           (sp->tier == tvb::ir::FeatureTier::Tier1Scalar ||
            sp->tier == tvb::ir::FeatureTier::Tier1Moments);
  }

  /// @brief Return the number of output components produced by @ref finalize_into for @p name.
  /// @param name Canonical online feature name.
  /// @param order Moment order when @p name is `"moments"` (`0..4`).
  /// @return Component count (`1` for scalars, `5` for `"temporal_moments"`, `order + 1` for `"moments"`).
  /// @throws std::invalid_argument If @p name is `"moments"` and @p order is outside `[0, 4]`.
  static int feature_components(const std::string &name, int order = 4) {
    if (name == "temporal_moments") return 5;
    if (name == "moments") {
      if (order < 0 || order > 4) {
        throw std::invalid_argument(
            "OnlineFeatureAccum: moments order must be in [0, 4]");
      }
      return order + 1;
    }
    return 1;
  }

  /// @brief Finalize online feature @p name into caller-provided buffer @p out.
  /// @param name Canonical online feature name.
  /// @param out Output buffer of length `feature_components(name, order) * num_series()`.
  /// @param order Moment order when @p name is `"moments"` (`0..4`).
  /// @throws std::invalid_argument If @p name is unsupported or @p order is out of range.
  void finalize_into(const std::string &name, double *out,
                     int order = 4) const {
    if (!is_online_feature(name)) {
      throw std::invalid_argument("OnlineFeatureAccum: unknown feature '" +
                                  name + "'");
    }
    const size_t total = num_series();
    const double nan_v = quiet_nan();
    if (name == "temporal_moments") {
      if (n == 0) {
        std::fill(out, out + size_t{5u} * total, nan_v);
        return;
      }
      const double inv_n = 1.0 / static_cast<double>(n);
      constexpr double kEps2 = 1e-12;
      for (size_t idx = 0; idx < total; ++idx) {
        if (nonfinite[idx]) {
          for (int k = 0; k < 5; ++k) out[static_cast<size_t>(k) * total + idx] = nan_v;
          continue;
        }
        const double m2 = M2[idx] * inv_n;
        const double m3 = M3[idx] * inv_n;
        const double m4 = M4[idx] * inv_n;
        const double v_reg = m2 + kEps2;
        const double sig = std::sqrt(v_reg);
        const double pwr = sum_sq[idx] * inv_n;
        out[idx] = mean[idx];
        out[total + idx] = sig;
        out[2 * total + idx] = m3 / (v_reg * sig);
        out[3 * total + idx] = m4 / (v_reg * v_reg) - 3.0;
        out[4 * total + idx] = std::log(pwr + kEps2);
      }
      return;
    }
    if (name == "moments") {
      if (order < 0 || order > 4) {
        throw std::invalid_argument(
            "OnlineFeatureAccum: moments order must be in [0, 4]");
      }
      const int n_comp = order + 1;
      if (n == 0) {
        std::fill(out, out + static_cast<size_t>(n_comp) * total, nan_v);
        return;
      }
      const double inv_n = 1.0 / static_cast<double>(n);
      for (size_t idx = 0; idx < total; ++idx) {
        if (nonfinite[idx]) {
          for (int k = 0; k < n_comp; ++k) out[static_cast<size_t>(k) * total + idx] = nan_v;
          continue;
        }
        out[idx] = 1.0;
        if (order >= 1) out[total + idx] = 0.0;
        if (order >= 2) out[2 * total + idx] = M2[idx] * inv_n;
        if (order >= 3) out[3 * total + idx] = M3[idx] * inv_n;
        if (order >= 4) out[4 * total + idx] = M4[idx] * inv_n;
      }
      return;
    }

    if (n == 0) {
      std::fill(out, out + total, nan_v);
      return;
    }

    const double inv_n = 1.0 / static_cast<double>(n);
    constexpr double kSciPyRes = 1e-15;  // np.finfo(np.float64).resolution

    if (name == "mean" || name == "auc") {
      for (size_t i = 0; i < total; ++i)
        out[i] = nonfinite[i] ? nan_v : mean[i];
    } else if (name == "var") {
      for (size_t i = 0; i < total; ++i)
        out[i] = nonfinite[i] ? nan_v : (M2[i] * inv_n);
    } else if (name == "std") {
      for (size_t i = 0; i < total; ++i) {
        if (nonfinite[i]) {
          out[i] = nan_v;
        } else {
          const double v = M2[i] * inv_n;
          out[i] = std::sqrt(v > 0.0 ? v : 0.0);
        }
      }
    } else if (name == "min") {
      for (size_t i = 0; i < total; ++i)
        out[i] = nonfinite[i] ? nan_v : min_v[i];
    } else if (name == "max") {
      for (size_t i = 0; i < total; ++i)
        out[i] = nonfinite[i] ? nan_v : max_v[i];
    } else if (name == "rms") {
      for (size_t i = 0; i < total; ++i)
        out[i] = nonfinite[i] ? nan_v : std::sqrt(sum_sq[i] * inv_n);
    } else if (name == "abs_energy") {
      for (size_t i = 0; i < total; ++i)
        out[i] = nonfinite[i] ? nan_v : sum_sq[i];
    } else if (name == "average_power") {
      for (size_t i = 0; i < total; ++i)
        out[i] = nonfinite[i] ? nan_v : (sum_sq[i] * inv_n);
    } else if (name == "log_power") {
      for (size_t i = 0; i < total; ++i)
        out[i] = nonfinite[i] ? nan_v : std::log(sum_sq[i] * inv_n + 1e-12);
    } else if (name == "auc_trapz") {
      for (size_t i = 0; i < total; ++i)
        out[i] = nonfinite[i] ? nan_v : sum_trapz[i];
    } else if (name == "zero_crossing") {
      for (size_t i = 0; i < total; ++i)
        out[i] = nonfinite[i] ? nan_v : zero_crossings[i];
    } else if (name == "burstiness") {
      for (size_t i = 0; i < total; ++i) {
        if (nonfinite[i]) {
          out[i] = nan_v;
          continue;
        }
        const double mu = mean[i];
        const double v = M2[i] * inv_n;
        const double sig = std::sqrt(v > 0.0 ? v : 0.0);
        const double den = mu + sig;
        out[i] = (den == 0.0) ? 0.0 : (sig - mu) / den;
      }
    } else if (name == "skewness") {
      for (size_t i = 0; i < total; ++i) {
        if (nonfinite[i] || n <= 1) {
          out[i] = nan_v;
          continue;
        }
        const double m2 = M2[i] * inv_n;
        const double m3 = M3[i] * inv_n;
        const double thr = kSciPyRes * mean[i];
        out[i] = (m2 <= thr * thr) ? nan_v : (m3 / (m2 * std::sqrt(m2)));
      }
    } else if (name == "kurtosis") {
      for (size_t i = 0; i < total; ++i) {
        if (nonfinite[i] || n <= 1) {
          out[i] = nan_v;
          continue;
        }
        const double m2 = M2[i] * inv_n;
        const double m4 = M4[i] * inv_n;
        const double thr = kSciPyRes * mean[i];
        out[i] = (m2 <= thr * thr) ? nan_v : (m4 / (m2 * m2) - 3.0);
      }
    } else if (name == "centroid" || name == "temporal_centroid") {
      for (size_t i = 0; i < total; ++i) {
        if (nonfinite[i]) {
          out[i] = nan_v;
          continue;
        }
        const double s = sum_abs[i];
        out[i] = (s == 0.0) ? 0.0 : (sum_t_x[i] / s);
      }
    } else {
      throw std::invalid_argument("OnlineFeatureAccum: unknown feature '" +
                                  name + "'");
    }
  }
};

// ------------------------------------------------------------------ //
// Tier 1b: Online peak accumulator (zero time-series allocation)
// ------------------------------------------------------------------ //

/// @brief SIMD-width online streaming accumulator for thresholded peak counts and inter-peak intervals.
/// @tparam W SIMD lane width (number of batched trajectories packed innermost).
template <int W>
struct OnlinePeakAccum {
  static constexpr int WIDTH = W; ///< Compile-time SIMD lane width.

  int n_voi = 0;                       ///< Number of observed variables of interest.
  int n_node = 0;                      ///< Number of spatial nodes/channels.
  double peak_threshold = 0.0;         ///< Minimum local-maximum amplitude threshold.
  double peak_min_distance_ms = 10.0;  ///< Refractory distance in ms between consecutive peaks.
  uint64_t n = 0;                      ///< Number of samples processed so far.

  std::vector<double> x_m2;            ///< Sample at `t - 2`.
  std::vector<double> x_m1;            ///< Sample at `t - 1`.
  std::vector<double> t_m1_ms;         ///< Timestamp at `t - 1` in ms.
  std::vector<int64_t> peak_count;     ///< Detected peak count per series.
  std::vector<double> first_peak_ms;   ///< Timestamp of first detected peak (`NaN` if none).
  std::vector<double> last_peak_ms;    ///< Timestamp of most recent detected peak (`NaN` if none).
  std::vector<uint8_t> nonfinite;      ///< Per-series non-finite poison flags.

  /// @brief Reset and size internal buffers for `(n_voi_, n_node_, W)` series.
  /// @param n_voi_ Number of VOIs (`>= 0`).
  /// @param n_node_ Number of spatial nodes (`>= 0`).
  /// @param threshold_ Peak detection amplitude threshold.
  /// @param min_dist_ms_ Minimum inter-peak distance in ms.
  /// @throws std::invalid_argument If dimensions are negative.
  /// @throws std::overflow_error If total element count overflows `size_t` or `vector::max_size()`.
  void reset(int n_voi_, int n_node_, double threshold_ = 0.0,
             double min_dist_ms_ = 10.0) {
    if (n_voi_ < 0 || n_node_ < 0) {
      throw std::invalid_argument("OnlinePeakAccum::reset: negative shape");
    }
    const size_t n_sn = detail::checked_mul(
        static_cast<size_t>(n_voi_), static_cast<size_t>(n_node_),
        "OnlinePeakAccum::reset: n_voi * n_node");
    const size_t total = detail::checked_mul(
        n_sn, static_cast<size_t>(W),
        "OnlinePeakAccum::reset: n_voi * n_node * W");
    if (total > x_m2.max_size() || total > peak_count.max_size() ||
        total > nonfinite.max_size()) {
      throw std::overflow_error(
          "OnlinePeakAccum::reset: requested allocation exceeds vector::max_size");
    }
    OnlinePeakAccum<W> tmp;
    tmp.n_voi = n_voi_;
    tmp.n_node = n_node_;
    tmp.peak_threshold = threshold_;
    tmp.peak_min_distance_ms = min_dist_ms_;
    tmp.n = 0;
    tmp.x_m2.assign(total, 0.0);
    tmp.x_m1.assign(total, 0.0);
    tmp.t_m1_ms.assign(total, 0.0);
    tmp.peak_count.assign(total, 0);
    tmp.first_peak_ms.assign(total, quiet_nan());
    tmp.last_peak_ms.assign(total, quiet_nan());
    tmp.nonfinite.assign(total, 0u);
    *this = std::move(tmp);
  }

  /// @brief Return total number of independent scalar series (`n_voi * n_node * W`).
  /// @return Total series count.
  size_t num_series() const {
    return static_cast<size_t>(n_voi) * static_cast<size_t>(n_node) *
           static_cast<size_t>(W);
  }

  /// @brief Ingest one sample row `(n_voi, n_node, W)` at timestamp @p t_ms.
  /// @tparam T Input scalar type (`float` or `double`).
  /// @param obs_row Row-major sample buffer of length `num_series()`.
  /// @param t_ms Sample timestamp in milliseconds.
  template <typename T>
  void update_typed(const T *obs_row, double t_ms) {
    const size_t total = num_series();
    if (!std::isfinite(t_ms)) {
      std::fill(nonfinite.begin(), nonfinite.end(), uint8_t{1});
      n += 1;
      return;
    }
    if (total == 0u) {
      n += 1;
      return;
    }
    if (n == 0u) {
      for (size_t idx = 0; idx < total; ++idx) {
        const double x = static_cast<double>(obs_row[idx]);
        if (!std::isfinite(x)) nonfinite[idx] = 1u;
        x_m2[idx] = x;
      }
      n = 1u;
      return;
    }
    if (n == 1u) {
      for (size_t idx = 0; idx < total; ++idx) {
        const double x = static_cast<double>(obs_row[idx]);
        if (!std::isfinite(x)) nonfinite[idx] = 1u;
        x_m1[idx] = x;
        t_m1_ms[idx] = t_ms;
      }
      n = 2u;
      return;
    }
    for (size_t idx = 0; idx < total; ++idx) {
      const double x = static_cast<double>(obs_row[idx]);
      if (!std::isfinite(x)) {
        nonfinite[idx] = 1u;
      } else if (!nonfinite[idx]) {
        const double xm2 = x_m2[idx];
        const double xm1 = x_m1[idx];
        if (xm2 < xm1 && xm1 >= x && xm1 >= peak_threshold) {
          const double tp = t_m1_ms[idx];
          if (peak_count[idx] == 0) {
            peak_count[idx] = 1;
            first_peak_ms[idx] = tp;
            last_peak_ms[idx] = tp;
          } else if (tp - last_peak_ms[idx] >= peak_min_distance_ms) {
            peak_count[idx] += 1;
            last_peak_ms[idx] = tp;
          }
        }
      }
      x_m2[idx] = x_m1[idx];
      x_m1[idx] = x;
      t_m1_ms[idx] = t_ms;
    }
    n += 1u;
  }

  /// @brief Ingest one `float` sample row `(n_voi, n_node, W)` at timestamp @p t_ms.
  /// @param obs_row Row-major sample buffer of length `num_series()`.
  /// @param t_ms Sample timestamp in milliseconds.
  void update(const float *obs_row, double t_ms) {
    update_typed<float>(obs_row, t_ms);
  }
  /// @brief Ingest one `double` sample row `(n_voi, n_node, W)` at timestamp @p t_ms.
  /// @param obs_row Row-major sample buffer of length `num_series()`.
  /// @param t_ms Sample timestamp in milliseconds.
  void update(const double *obs_row, double t_ms) {
    update_typed<double>(obs_row, t_ms);
  }

  /// @brief Finalize peak metric (`"n_peaks"`, `"first_peak_time"`, or `"mean_ibi"`) into @p out.
  /// @param name Canonical peak feature name.
  /// @param out Output buffer of length `num_series()`.
  /// @throws std::invalid_argument If @p name is not a supported peak feature.
  void finalize_into(const std::string &name, double *out) const {
    const size_t total = num_series();
    const double nan_v = quiet_nan();
    if (n == 0u) {
      std::fill(out, out + total, nan_v);
      return;
    }
    if (name == "n_peaks") {
      for (size_t idx = 0; idx < total; ++idx) {
        out[idx] =
            nonfinite[idx] ? nan_v : static_cast<double>(peak_count[idx]);
      }
    } else if (name == "first_peak_time") {
      for (size_t idx = 0; idx < total; ++idx) {
        out[idx] = (!nonfinite[idx] && peak_count[idx] >= 1)
                       ? first_peak_ms[idx]
                       : nan_v;
      }
    } else if (name == "mean_ibi") {
      for (size_t idx = 0; idx < total; ++idx) {
        out[idx] = (!nonfinite[idx] && peak_count[idx] >= 2)
                       ? ((last_peak_ms[idx] - first_peak_ms[idx]) /
                          static_cast<double>(peak_count[idx] - 1))
                       : nan_v;
      }
    } else {
      throw std::invalid_argument("OnlinePeakAccum: unknown feature '" + name +
                                  "'");
    }
  }
};

// ------------------------------------------------------------------ //
// Tier 1c: Online Welford covariance / FC helpers & accumulator
// ------------------------------------------------------------------ //

namespace detail {

void jacobi_diagonalize_symmetric(double *A, int N, int max_sweeps = 64);

double max_symmetric_eigenvalue_jacobi(double *A, int N);

double max_symmetric_eigenvalue(const double *A_in, int N);

// Shared FC calculation from unnormalized sums of squares/cross-products
// M2[0..N-1] and strict lower-triangle C_tril[0..N*(N-1)/2-1]
// matching np.tril_indices(N, -1): (1,0), (2,0), (2,1), ..., (N-1, N-2).
void compute_fc_tril_from_cov(int N, uint64_t n, const double *M2,
                              const double *C_tril, uint8_t nf,
                              double *out_tril);

void fc_tril_to_fisher_z(const double *fc_tril, size_t n_pairs, double *out_z,
                         double shrinkage = 0.05);

void fc_tril_to_eigenspectrum(int N, const double *fc_tril, double *out_evals);

void fc_tril_to_summary(int N, const double *fc_tril, double *out_summary_5);

double fc_tril_sc_corr(int N, const double *fc_tril,
                       const std::vector<double> &sc_tril);

}  // namespace detail

/// @brief SIMD-width online streaming accumulator for pairwise spatial covariance and functional connectivity.
/// @tparam W SIMD lane width (number of batched trajectories packed innermost).
template <int W>
struct OnlineCovAccum {
  static constexpr int WIDTH = W; ///< Compile-time SIMD lane width.

  int n_voi = 0;   ///< Number of observed variables of interest.
  int n_space = 0; ///< Number of spatial nodes/channels.
  int n_modes = 1; ///< Number of modes per node.
  uint64_t n = 0;  ///< Number of samples accumulated so far.

  std::vector<double> mean;       ///< Running spatial means `[n_groups * W * n_space]`.
  std::vector<double> M2;         ///< Running sums of squared deviations `[n_groups * W * n_space]`.
  std::vector<double> C_tril;     ///< Running strict lower-triangular cross-products `[n_groups * W * n_pairs]`.
  std::vector<uint8_t> nonfinite; ///< Per-(group, lane) non-finite flags `[n_groups * W]`.

  std::vector<double> dx_pre;     ///< Reusable scratch buffer of length `n_space`.
  std::vector<double> dx_post;    ///< Reusable scratch buffer of length `n_space`.

  /// @brief Return number of `(voi, mode)` groups (`n_voi * n_modes`).
  /// @return Group count.
  size_t n_groups() const {
    return detail::checked_mul(static_cast<size_t>(std::max(0, n_voi)),
                               static_cast<size_t>(std::max(0, n_modes)),
                               "OnlineCovAccum::n_groups");
  }

  /// @brief Return number of strict lower-triangular node pairs `n_space * (n_space - 1) / 2`.
  /// @return Pair count.
  size_t n_pairs() const { return detail::pair_count_tril(n_space); }

  /// @brief Reset and allocate Welford covariance buffers for `(n_voi_, n_space_, n_modes_, W)`.
  /// @param n_voi_ Number of VOIs (`>= 0`).
  /// @param n_space_ Number of spatial channels (`>= 0`).
  /// @param n_modes_ Number of modes per channel (`> 0`).
  /// @throws std::invalid_argument If dimensions are invalid.
  /// @throws std::overflow_error If required allocation exceeds `size_t` or `vector::max_size()`.
  void reset(int n_voi_, int n_space_, int n_modes_) {
    if (n_voi_ < 0 || n_space_ < 0 || n_modes_ <= 0) {
      throw std::invalid_argument("OnlineCovAccum::reset: invalid dimensions");
    }
    const size_t ng = detail::checked_mul(
        static_cast<size_t>(n_voi_), static_cast<size_t>(n_modes_),
        "OnlineCovAccum::reset: n_voi * n_modes");
    const size_t ngw = detail::checked_mul(
        ng, static_cast<size_t>(W), "OnlineCovAccum::reset: n_groups * W");
    const size_t ns = static_cast<size_t>(n_space_);
    const size_t np = detail::pair_count_tril(n_space_);
    const size_t n_mean = detail::checked_mul(
        ngw, ns, "OnlineCovAccum::reset: ngw * n_space");
    const size_t n_cov = detail::checked_mul(
        ngw, np, "OnlineCovAccum::reset: ngw * n_pairs");
    if (n_mean > mean.max_size() || n_cov > C_tril.max_size() ||
        ngw > nonfinite.max_size()) {
      throw std::overflow_error(
          "OnlineCovAccum::reset: requested allocation exceeds vector::max_size");
    }
    OnlineCovAccum<W> tmp;
    tmp.n_voi = n_voi_;
    tmp.n_space = n_space_;
    tmp.n_modes = n_modes_;
    tmp.n = 0;
    tmp.mean.assign(n_mean, 0.0);
    tmp.M2.assign(n_mean, 0.0);
    tmp.C_tril.assign(n_cov, 0.0);
    tmp.nonfinite.assign(ngw, 0u);
    tmp.dx_pre.assign(ns, 0.0);
    tmp.dx_post.assign(ns, 0.0);
    *this = std::move(tmp);
  }

  /// @brief Ingest one sample row of shape `(n_voi, n_space, n_modes, W)`.
  /// @tparam T Input scalar type (`float` or `double`).
  /// @param obs_row Row-major sample buffer.
  template <typename T>
  void update_typed(const T *obs_row) {
    if (n_voi == 0 || n_space == 0 || n_modes == 0) {
      n += 1u;
      return;
    }
    const size_t N = static_cast<size_t>(n_space);
    const size_t np = n_pairs();
    const double n0 = static_cast<double>(n);
    const double n1 = static_cast<double>(n + 1u);
    const double inv_n1 = 1.0 / n1;
    const double scale_post = n0 * inv_n1;

    for (int v = 0; v < n_voi; ++v) {
      for (int m = 0; m < n_modes; ++m) {
        const size_t g = static_cast<size_t>(v) * static_cast<size_t>(n_modes) +
                         static_cast<size_t>(m);
        for (int w = 0; w < W; ++w) {
          const size_t gw = g * static_cast<size_t>(W) + static_cast<size_t>(w);
          double *p_mu = mean.data() + gw * N;
          double *p_m2 = M2.data() + gw * N;
          double *p_c = C_tril.data() + gw * np;

          if (n == 0u) {
            for (size_t i = 0; i < N; ++i) {
              const size_t off =
                  ((static_cast<size_t>(v) * N + i) *
                       static_cast<size_t>(n_modes) +
                   static_cast<size_t>(m)) *
                      static_cast<size_t>(W) +
                  static_cast<size_t>(w);
              const double x = static_cast<double>(obs_row[off]);
              if (!std::isfinite(x)) nonfinite[gw] = 1u;
              p_mu[i] = x;
            }
          } else {
            uint8_t nf = nonfinite[gw];
            for (size_t i = 0; i < N; ++i) {
              const size_t off =
                  ((static_cast<size_t>(v) * N + i) *
                       static_cast<size_t>(n_modes) +
                   static_cast<size_t>(m)) *
                      static_cast<size_t>(W) +
                  static_cast<size_t>(w);
              const double x = static_cast<double>(obs_row[off]);
              if (!std::isfinite(x)) {
                nf = 1u;
              }
              const double pre = x - p_mu[i];
              p_mu[i] += pre * inv_n1;
              const double post = pre * scale_post;
              p_m2[i] += pre * post;
              dx_pre[i] = pre;
              dx_post[i] = post;
              if (!std::isfinite(p_m2[i])) nf = 1u;
            }
            size_t p = 0u;
            for (size_t i = 1; i < N; ++i) {
              const double pre_i = dx_pre[i];
              for (size_t j = 0; j < i; ++j, ++p) {
                p_c[p] += pre_i * dx_post[j];
                if (!std::isfinite(p_c[p])) nf = 1u;
              }
            }
            nonfinite[gw] = nf;
          }
        }
      }
    }
    n += 1u;
  }

  /// @brief Ingest one `float` sample row `(n_voi, n_space, n_modes, W)`.
  /// @param obs_row Row-major sample buffer.
  void update(const float *obs_row) { update_typed<float>(obs_row); }
  /// @brief Ingest one `double` sample row `(n_voi, n_space, n_modes, W)`.
  /// @param obs_row Row-major sample buffer.
  void update(const double *obs_row) { update_typed<double>(obs_row); }

  /// @brief Finalize an FC feature for SIMD lane @p lane into @p out.
  ///
  /// Output layouts:
  /// - `fc_tril` / `fc_fisher_z`: `(n_voi, n_pairs, n_modes)`
  /// - `fc_eigenspectrum`: `(n_voi, n_space, n_modes)`
  /// - `fc_summary`: `(5, n_voi, 1, n_modes)`
  /// - `fc_sc_corr`: `(n_voi, 1, n_modes)`
  /// @param name Canonical FC feature name.
  /// @param lane 0-based SIMD lane index in `[0, W)`.
  /// @param out Destination float64 buffer sized for the requested feature.
  /// @param sc_tril Reference strict lower-triangular SC vector (used by `"fc_sc_corr"`).
  /// @param fc_shrinkage Shrinkage parameter in `[0, 1)` used by `"fc_fisher_z"`.
  /// @throws std::out_of_range If @p lane is outside `[0, W)`.
  /// @throws std::invalid_argument If @p name is not a supported FC feature.
  void finalize_lane_into(const std::string &name, int lane, double *out,
                          const std::vector<double> &sc_tril,
                          double fc_shrinkage = 0.05) const {
    if (lane < 0 || lane >= W) {
      throw std::out_of_range("OnlineCovAccum::finalize_lane_into: bad lane");
    }
    const size_t N = static_cast<size_t>(n_space);
    const size_t np = n_pairs();
    const size_t ng = n_groups();
    std::vector<double> tril_buf(np, quiet_nan());

    for (int v = 0; v < n_voi; ++v) {
      for (int m = 0; m < n_modes; ++m) {
        const size_t g = static_cast<size_t>(v) * static_cast<size_t>(n_modes) +
                         static_cast<size_t>(m);
        const size_t gw =
            g * static_cast<size_t>(W) + static_cast<size_t>(lane);
        const double *p_m2 = (N > 0u) ? (M2.data() + gw * N) : nullptr;
        const double *p_c = (np > 0u) ? (C_tril.data() + gw * np) : nullptr;

        if (np > 0u) {
          detail::compute_fc_tril_from_cov(n_space, n, p_m2, p_c, nonfinite[gw],
                                           tril_buf.data());
        }

        if (name == "fc_tril") {
          for (size_t p = 0; p < np; ++p) {
            out[(static_cast<size_t>(v) * np + p) *
                    static_cast<size_t>(n_modes) +
                static_cast<size_t>(m)] = tril_buf[p];
          }
        } else if (name == "fc_fisher_z") {
          std::vector<double> z_buf(np, quiet_nan());
          if (np > 0u) {
            detail::fc_tril_to_fisher_z(tril_buf.data(), np, z_buf.data(),
                                        fc_shrinkage);
          }
          for (size_t p = 0; p < np; ++p) {
            out[(static_cast<size_t>(v) * np + p) *
                    static_cast<size_t>(n_modes) +
                static_cast<size_t>(m)] = z_buf[p];
          }
        } else if (name == "fc_eigenspectrum") {
          std::vector<double> evals_buf(N, quiet_nan());
          if (N > 0u) {
            detail::fc_tril_to_eigenspectrum(n_space, tril_buf.data(),
                                             evals_buf.data());
          }
          for (size_t i = 0; i < N; ++i) {
            out[(static_cast<size_t>(v) * N + i) *
                    static_cast<size_t>(n_modes) +
                static_cast<size_t>(m)] = evals_buf[i];
          }
        } else if (name == "fc_summary") {
          double sum5[5];
          detail::fc_tril_to_summary(n_space, tril_buf.data(), sum5);
          for (int c = 0; c < 5; ++c) {
            out[(static_cast<size_t>(c) * ng) +
                static_cast<size_t>(v) * static_cast<size_t>(n_modes) +
                static_cast<size_t>(m)] = sum5[c];
          }
        } else if (name == "fc_sc_corr") {
          out[static_cast<size_t>(v) * static_cast<size_t>(n_modes) +
              static_cast<size_t>(m)] =
              detail::fc_tril_sc_corr(n_space, tril_buf.data(), sc_tril);
        } else {
          throw std::invalid_argument("OnlineCovAccum: unknown feature '" +
                                      name + "'");
        }
      }
    }
  }
};

// ------------------------------------------------------------------ //
// Tier 2a: Order statistics & binned Shannon entropy
// ------------------------------------------------------------------ //

/// @brief Bitmask selecting which order-statistic and entropy metrics to compute.
enum OrderStatMask : uint32_t {
  ORDER_MEDIAN = 1u << 0,         ///< Sample median (50th percentile).
  ORDER_MAD = 1u << 1,            ///< Mean absolute deviation around the mean.
  ORDER_MEDIAN_ABS_DEV = 1u << 2, ///< Median absolute deviation around the median.
  ORDER_IQR = 1u << 3,            ///< Interquartile range (`Q75 - Q25`).
  ORDER_ENTROPY = 1u << 4,        ///< Binned Shannon entropy.
  ORDER_ALL = 0x1Fu,              ///< Compute all five order-statistic metrics.
};

/// @brief Output arrays produced by `compute_order_stats`.
struct OrderStatsResult {
  std::vector<double> median;         ///< Per-series median (`length == n_series` when `ORDER_MEDIAN` set).
  std::vector<double> mad;            ///< Per-series mean absolute deviation (`ORDER_MAD`).
  std::vector<double> median_abs_dev; ///< Per-series median absolute deviation (`ORDER_MEDIAN_ABS_DEV`).
  std::vector<double> iqr;            ///< Per-series interquartile range (`ORDER_IQR`).
  std::vector<double> entropy;        ///< Per-series Shannon histogram entropy (`ORDER_ENTROPY`).
};

namespace detail {

inline double sorted_median(const double *sorted, int n) {
  if (n <= 0) return quiet_nan();
  if ((n & 1) != 0) {
    return sorted[n / 2];
  }
  return 0.5 * sorted[n / 2 - 1] + 0.5 * sorted[n / 2];
}

inline double sorted_percentile_linear(const double *sorted, int n, double p) {
  if (n <= 0) return quiet_nan();
  if (n == 1) return sorted[0];
  const double idx = (p / 100.0) * static_cast<double>(n - 1);
  const int lo = static_cast<int>(std::floor(idx));
  const int hi = static_cast<int>(std::ceil(idx));
  const double frac = idx - static_cast<double>(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

template <typename T>
inline bool copy_series_check_finite(const T *row, int n_time, double *dst) {
  bool ok = true;
  for (int t = 0; t < n_time; ++t) {
    const double v = static_cast<double>(row[t]);
    dst[t] = v;
    if (!std::isfinite(v)) ok = false;
  }
  return ok;
}

void compute_order_stats_row(std::vector<double> &work,
                             std::vector<double> &dev, std::vector<int> &hist,
                             int n_time, int bins, uint32_t mask,
                             OrderStatsResult &res, size_t s);

}  // namespace detail

/// @brief Compute median, MAD, median absolute deviation, IQR, and histogram entropy per series.
/// @tparam T Input sample scalar type (`float` or `double`).
/// @param ts Input matrix of shape `(n_series, n_time)`.
/// @param n_series Number of time series.
/// @param n_time Number of time samples per series.
/// @param bins Histogram bin count when `ORDER_ENTROPY` is requested.
/// @param mask Bitmask of `OrderStatMask` values to compute.
/// @return `OrderStatsResult` containing populated vectors for requested metrics.
/// @throws std::invalid_argument If dimensions are negative or `bins <= 0` when entropy is requested.
template <typename T>
OrderStatsResult compute_order_stats(const T *ts, int n_series, int n_time,
                                     int bins = 20,
                                     uint32_t mask = ORDER_ALL) {
  if (n_series < 0 || n_time < 0) {
    throw std::invalid_argument("compute_order_stats: negative dimensions");
  }
  if ((mask & ORDER_ENTROPY) && bins <= 0) {
    throw std::invalid_argument("compute_order_stats: bins must be > 0");
  }

  OrderStatsResult res;
  const size_t ns = static_cast<size_t>(n_series);
  const double nan_v = quiet_nan();
  if (mask & ORDER_MEDIAN) res.median.assign(ns, nan_v);
  if (mask & ORDER_MAD) res.mad.assign(ns, nan_v);
  if (mask & ORDER_MEDIAN_ABS_DEV) res.median_abs_dev.assign(ns, nan_v);
  if (mask & ORDER_IQR) res.iqr.assign(ns, nan_v);
  if (mask & ORDER_ENTROPY) res.entropy.assign(ns, nan_v);

  if (n_series == 0 || n_time == 0) {
    return res;
  }

  std::vector<double> work(static_cast<size_t>(n_time));
  std::vector<double> dev(static_cast<size_t>(n_time));
  std::vector<int> hist(
      (mask & ORDER_ENTROPY) ? static_cast<size_t>(bins) : 0, 0);

  for (int s = 0; s < n_series; ++s) {
    const T *row = ts + static_cast<size_t>(s) * static_cast<size_t>(n_time);
    if (!detail::copy_series_check_finite(row, n_time, work.data())) {
      continue;
    }
    detail::compute_order_stats_row(work, dev, hist, n_time, bins, mask, res,
                                    static_cast<size_t>(s));
  }
  return res;
}

// ------------------------------------------------------------------ //
// Tier 2b: Self-contained Cooley-Tukey radix-2 FFT + Welch PSD
// ------------------------------------------------------------------ //

namespace detail {

// Reusable radix-2 Cooley-Tukey FFT plan with precomputed bit-reversal and
// twiddle factors (power-of-two length N >= 1).
struct Radix2FftPlan {
  int N = 0;
  std::vector<int> bitrev;
  std::vector<double> tw_re;
  std::vector<double> tw_im;

  void init(int n_pow2);
  void transform(double *re, double *im, bool inverse = false) const;
};

// Arbitrary-length real-to-complex DFT using direct radix-2 FFT when M is a
// power of 2, or Bluestein chirp-z convolution via radix-2 FFT otherwise.
struct ArbitraryRealDftPlan {
  int M = 0;
  int L = 0;
  bool is_pow2 = false;
  Radix2FftPlan fft;
  std::vector<double> chirp_re;
  std::vector<double> chirp_im;
  std::vector<double> B_re;
  std::vector<double> B_im;
  std::vector<double> buf_re;
  std::vector<double> buf_im;

  void init(int len);
  void rfft(const double *in, double *out_re, double *out_im);
  void cfft(const double *in_re, const double *in_im, double *out_re,
            double *out_im, bool inverse = false);
};

struct StftPlan {
  int n_win = 64;
  int n_hop = 32;
  int n_freq_full = 0;
  int n_f_tok = 0;
  double fs = 1.0;
  double f_max_hz = 60.0;
  double scale = 1.0;
  std::vector<double> freqs;
  std::vector<double> win;
  std::vector<double> seg_buf;
  std::vector<double> spec_re;
  std::vector<double> spec_im;
  ArbitraryRealDftPlan dft;

  void init(int n_win_, int n_hop_, double fs_, double f_max_hz_);
  int num_tokens(int n_time) const {
    return (n_time >= n_win) ? ((n_time - n_win) / n_hop + 1) : 0;
  }
  void compute_series(const double *series, int n_time, double *out_base,
                      size_t out_tok_stride);
};

struct WelchPlan {
  int nperseg = 0;
  int noverlap = 0;
  int step = 0;
  int n_freq = 0;
  double fs = 1.0;
  double scale = 1.0;
  std::vector<double> freqs;
  std::vector<double> win;
  std::vector<double> seg_buf;
  std::vector<double> spec_re;
  std::vector<double> spec_im;
  ArbitraryRealDftPlan dft;

  void init(int n_time, double fs_, int req_nperseg = 256,
            int req_noverlap = -1);
  void compute_series(const double *series, int n_time, double *psd_out);
  std::vector<int> selected_freq_indices(bool has_band, double lo,
                                         double hi) const;
};

void compute_welch_coherence_group(const double *node_traces, int n_space,
                                   int n_time, WelchPlan &wp,
                                   const std::vector<int> &sel,
                                   double *out_coh_sel);

}  // namespace detail

/// @brief Welch power spectral density output across frequencies and series.
struct WelchPsdResult {
  int n_freq = 0;             ///< Number of one-sided frequency bins `eff_nperseg / 2 + 1`.
  std::vector<double> freqs;  ///< One-sided frequency grid in Hz of length @ref n_freq.
  std::vector<double> psd;    ///< Row-major density estimates `(n_series, n_freq)`.
};

/// @brief Compute Welch periodogram PSD estimates for a batch of time series.
/// @tparam T Input sample scalar type (`float` or `double`).
/// @param ts Input matrix of shape `(n_series, n_time)`.
/// @param n_series Number of time series.
/// @param n_time Number of time samples per series.
/// @param fs Sampling frequency in Hz.
/// @param req_nperseg Segment length per FFT window.
/// @param req_noverlap Overlap sample count (`-1` selects 50% overlap).
/// @return `WelchPsdResult` with frequency grid and PSD array `(n_series, n_freq)`.
/// @throws std::invalid_argument If dimensions or segment parameters are invalid.
template <typename T>
WelchPsdResult compute_welch_psd(const T *ts, int n_series, int n_time,
                                 double fs = 1.0, int req_nperseg = 256,
                                 int req_noverlap = -1) {
  if (n_series < 0 || n_time < 0) {
    throw std::invalid_argument("compute_welch_psd: negative dimensions");
  }
  WelchPsdResult res;
  if (n_series == 0 || n_time == 0) {
    return res;
  }
  detail::WelchPlan plan;
  plan.init(n_time, fs, req_nperseg, req_noverlap);
  res.n_freq = plan.n_freq;
  res.freqs = plan.freqs;
  res.psd.assign(static_cast<size_t>(n_series) *
                     static_cast<size_t>(plan.n_freq),
                 quiet_nan());

  std::vector<double> work(static_cast<size_t>(n_time));
  for (int s = 0; s < n_series; ++s) {
    const T *row = ts + static_cast<size_t>(s) * static_cast<size_t>(n_time);
    if (!detail::copy_series_check_finite(row, n_time, work.data())) {
      continue;  // row stays NaN
    }
    plan.compute_series(
        work.data(), n_time,
        res.psd.data() + static_cast<size_t>(s) * static_cast<size_t>(plan.n_freq));
  }
  return res;
}

// ------------------------------------------------------------------ //
// Unified batch entry point (Tier 1 + Tier 2 in minimal passes)
// ------------------------------------------------------------------ //

namespace detail {

inline bool is_welch_feature(const std::string &name) {
  const auto *sp = find_online_feature_spec(name);
  return sp != nullptr && sp->is_welch;
}

inline bool is_order_feature(const std::string &name) {
  const auto *sp = find_online_feature_spec(name);
  return sp != nullptr && sp->tier == tvb::ir::FeatureTier::Tier2Order;
}

inline bool is_known_feature(const std::string &name) {
  return find_online_feature_spec(name) != nullptr;
}

void compute_fc_tril_slice(const double *node_traces, int n_space, int stride_t,
                           int start_t, int len_t, double *out_tril);

void compute_fcd_summary_group(const double *node_traces, int n_space,
                               int n_time, int win_samples, int step_samples,
                               double *out_5);

void compute_kuramoto_group(const double *node_traces, int n_space, int n_time,
                            ArbitraryRealDftPlan &dft_plan, double *out_2);

// Applies `SpatialReduction` at a single sample index across `(n_outer, n_space,
// n_modes, W)` with `W` innermost, emitting `(n_outer, n_space_eff, n_modes, W)`.
template <int W>
inline void reduce_obs_row_spatial(const float *in_row, int n_outer,
                                   int n_space, int n_modes,
                                   const FeatureParams &params,
                                   float *out_row) {
  const int n_sp_eff = effective_spatial_count(params, n_space);
  if (params.spatial_reduction == SpatialReduction::None) {
    const size_t total = static_cast<size_t>(n_outer) *
                         static_cast<size_t>(n_space) *
                         static_cast<size_t>(n_modes) * static_cast<size_t>(W);
    if (total > 0u) std::memcpy(out_row, in_row, total * sizeof(float));
    return;
  }
  if (params.spatial_reduction == SpatialReduction::RoiSubset) {
    for (int o = 0; o < n_outer; ++o) {
      for (int r = 0; r < n_sp_eff; ++r) {
        const int src_i = params.roi_indices[static_cast<size_t>(r)];
        const float *src =
            in_row + ((static_cast<size_t>(o) * static_cast<size_t>(n_space) +
                       static_cast<size_t>(src_i)) *
                      static_cast<size_t>(n_modes)) *
                         static_cast<size_t>(W);
        float *dst =
            out_row + ((static_cast<size_t>(o) * static_cast<size_t>(n_sp_eff) +
                        static_cast<size_t>(r)) *
                       static_cast<size_t>(n_modes)) *
                          static_cast<size_t>(W);
        std::memcpy(dst, src,
                    static_cast<size_t>(n_modes) * static_cast<size_t>(W) *
                        sizeof(float));
      }
    }
    return;
  }
  // Mean or MeanStd across `n_space`
  if (n_space <= 0) return;
  const double inv_n = 1.0 / static_cast<double>(n_space);
  for (int o = 0; o < n_outer; ++o) {
    for (int m = 0; m < n_modes; ++m) {
      for (int w = 0; w < W; ++w) {
        double sum = 0.0;
        bool all_fin = true;
        for (int i = 0; i < n_space; ++i) {
          const double x = static_cast<double>(
              in_row[((static_cast<size_t>(o) * static_cast<size_t>(n_space) +
                       static_cast<size_t>(i)) *
                          static_cast<size_t>(n_modes) +
                      static_cast<size_t>(m)) *
                         static_cast<size_t>(W) +
                     static_cast<size_t>(w)]);
          if (!std::isfinite(x)) all_fin = false;
          sum += x;
        }
        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        const double mu = all_fin ? (sum * inv_n) : static_cast<double>(nan_f);
        out_row[((static_cast<size_t>(o) * static_cast<size_t>(n_sp_eff) + 0u) *
                     static_cast<size_t>(n_modes) +
                 static_cast<size_t>(m)) *
                    static_cast<size_t>(W) +
                static_cast<size_t>(w)] = static_cast<float>(mu);
        if (params.spatial_reduction == SpatialReduction::MeanStd) {
          double var = 0.0;
          if (all_fin) {
            for (int i = 0; i < n_space; ++i) {
              const double x = static_cast<double>(
                  in_row[((static_cast<size_t>(o) * static_cast<size_t>(n_space) +
                           static_cast<size_t>(i)) *
                              static_cast<size_t>(n_modes) +
                          static_cast<size_t>(m)) *
                             static_cast<size_t>(W) +
                         static_cast<size_t>(w)]);
              const double d = x - mu;
              var += d * d;
            }
            var *= inv_n;
          }
          const double sd = all_fin ? std::sqrt(var > 0.0 ? var : 0.0)
                                    : static_cast<double>(nan_f);
          out_row[((static_cast<size_t>(o) * static_cast<size_t>(n_sp_eff) + 1u) *
                       static_cast<size_t>(n_modes) +
                   static_cast<size_t>(m)) *
                      static_cast<size_t>(W) +
                  static_cast<size_t>(w)] = static_cast<float>(sd);
        }
      }
    }
  }
}

template <typename T>
inline void extract_spatial_reduced_window(
    const T *ts, int n_outer, int n_space, int n_modes, int n_time,
    const std::vector<int> &win_indices, const FeatureParams &params,
    std::vector<double> &out_buf) {
  const int n_sp_eff = effective_spatial_count(params, n_space);
  const int T_w = static_cast<int>(win_indices.size());
  const size_t ns_eff = static_cast<size_t>(n_outer) *
                        static_cast<size_t>(n_sp_eff) *
                        static_cast<size_t>(n_modes);
  out_buf.resize(ns_eff * static_cast<size_t>(T_w));
  if (T_w == 0 || n_outer == 0 || n_sp_eff == 0 || n_modes == 0) return;

  const size_t n_time_sz = static_cast<size_t>(n_time);
  if (params.spatial_reduction == SpatialReduction::None) {
    for (size_t s = 0; s < ns_eff; ++s) {
      const T *src = ts + s * n_time_sz;
      double *dst = out_buf.data() + s * static_cast<size_t>(T_w);
      for (int dt = 0; dt < T_w; ++dt) {
        dst[dt] = static_cast<double>(src[win_indices[static_cast<size_t>(dt)]]);
      }
    }
    return;
  }
  if (params.spatial_reduction == SpatialReduction::RoiSubset) {
    for (int o = 0; o < n_outer; ++o) {
      for (int r = 0; r < n_sp_eff; ++r) {
        const int src_node = params.roi_indices[static_cast<size_t>(r)];
        for (int m = 0; m < n_modes; ++m) {
          const size_t src_s =
              (static_cast<size_t>(o) * static_cast<size_t>(n_space) +
               static_cast<size_t>(src_node)) *
                  static_cast<size_t>(n_modes) +
              static_cast<size_t>(m);
          const size_t dst_s =
              (static_cast<size_t>(o) * static_cast<size_t>(n_sp_eff) +
               static_cast<size_t>(r)) *
                  static_cast<size_t>(n_modes) +
              static_cast<size_t>(m);
          const T *src = ts + src_s * n_time_sz;
          double *dst = out_buf.data() + dst_s * static_cast<size_t>(T_w);
          for (int dt = 0; dt < T_w; ++dt) {
            dst[dt] =
                static_cast<double>(src[win_indices[static_cast<size_t>(dt)]]);
          }
        }
      }
    }
    return;
  }
  // Spatial Mean or MeanStd
  const double inv_n = 1.0 / static_cast<double>(n_space);
  const double nan_v = quiet_nan();
  for (int o = 0; o < n_outer; ++o) {
    for (int m = 0; m < n_modes; ++m) {
      const size_t dst_mean_s =
          (static_cast<size_t>(o) * static_cast<size_t>(n_sp_eff) + 0u) *
              static_cast<size_t>(n_modes) +
          static_cast<size_t>(m);
      double *dst_mean = out_buf.data() + dst_mean_s * static_cast<size_t>(T_w);
      double *dst_std =
          (params.spatial_reduction == SpatialReduction::MeanStd)
              ? (out_buf.data() +
                 ((static_cast<size_t>(o) * static_cast<size_t>(n_sp_eff) + 1u) *
                      static_cast<size_t>(n_modes) +
                  static_cast<size_t>(m)) *
                     static_cast<size_t>(T_w))
              : nullptr;
      for (int dt = 0; dt < T_w; ++dt) {
        const int t = win_indices[static_cast<size_t>(dt)];
        double sum = 0.0;
        bool ok = true;
        for (int i = 0; i < n_space; ++i) {
          const size_t src_s =
              (static_cast<size_t>(o) * static_cast<size_t>(n_space) +
               static_cast<size_t>(i)) *
                  static_cast<size_t>(n_modes) +
              static_cast<size_t>(m);
          const double x = static_cast<double>(ts[src_s * n_time_sz + t]);
          if (!std::isfinite(x)) ok = false;
          sum += x;
        }
        const double mu = ok ? (sum * inv_n) : nan_v;
        dst_mean[dt] = mu;
        if (dst_std != nullptr) {
          double var = 0.0;
          if (ok) {
            for (int i = 0; i < n_space; ++i) {
              const size_t src_s =
                  (static_cast<size_t>(o) * static_cast<size_t>(n_space) +
                   static_cast<size_t>(i)) *
                      static_cast<size_t>(n_modes) +
                  static_cast<size_t>(m);
              const double d =
                  static_cast<double>(ts[src_s * n_time_sz + t]) - mu;
              var += d * d;
            }
            var *= inv_n;
          }
          dst_std[dt] = ok ? std::sqrt(var > 0.0 ? var : 0.0) : nan_v;
        }
      }
    }
  }
}

struct BatchFeaturePlan {
  std::vector<std::string> names;
  int n_outer = 0;
  int n_space = 0;
  int n_modes = 1;
  int n_sp_eff = 0;
  size_t n_pairs_eff = 0u;
  size_t ns_eff = 0u;
  size_t ng = 0u;
  bool has_windows = false;
  int n_win = 1;

  bool need_t1 = false;
  bool need_peaks = false;
  bool need_fc = false;
  uint32_t order_mask = 0u;
  bool need_welch_psd = false;
  bool need_coh = false;
  bool need_fcd = false;
  bool need_kura = false;
  bool need_stft = false;
  bool need_welch = false;

  std::vector<std::vector<int>> win_indices;
  std::vector<std::vector<double>> win_times;

  int max_welch_nfreq = 0;
  int max_welch_nsel = 0;
  std::vector<double> master_welch_freqs;
  std::vector<double> master_welch_sel_freqs;
  std::vector<std::vector<int>> win_welch_sel;

  StftPlan stft_plan;
  int max_stft_tokens = 0;
  int stft_n_f_tok = 0;
  std::vector<double> stft_freqs;
  int d_tok = 0;
};

BatchFeaturePlan prepare_batch_feature_plan(
    int n_outer, int n_space, int n_modes, int n_time,
    const std::vector<std::string> &raw_names, const FeatureParams &params,
    const double *times_ms, std::vector<size_t> &win_strides,
    std::vector<BatchFeatureOutput> &outs);

void compute_window_features(BatchFeaturePlan &plan, int w, const double *wptr,
                             const FeatureParams &params,
                             const std::vector<size_t> &win_strides,
                             std::vector<BatchFeatureOutput> &outs);

}  // namespace detail

/// @brief Compute Tier-1 and Tier-2 summary features over an N-D trace tensor `(n_outer, n_space, n_modes, n_time)`.
/// @tparam T Input sample scalar type (`float` or `double`).
/// @param ts Contiguous trace buffer of shape `(n_outer, n_space, n_modes, n_time)`.
/// @param n_outer Outer batch/VOI dimension.
/// @param n_space Spatial node/sensor dimension.
/// @param n_modes Mode dimension (`>= 1`).
/// @param n_time Time sample dimension.
/// @param raw_names Requested feature names (canonicalized via `FeatureRegistry`).
/// @param params Feature extraction parameters.
/// @param times_ms Optional sample timestamps in milliseconds (length `n_time`), or `nullptr`.
/// @return Vector of `BatchFeatureOutput` aligned with `raw_names`.
/// @throws std::invalid_argument If dimensions, feature names, or parameters are invalid.
template <typename T>
std::vector<BatchFeatureOutput> compute_batch_features_nd(
    const T *ts, int n_outer, int n_space, int n_modes, int n_time,
    const std::vector<std::string> &raw_names,
    const FeatureParams &params = FeatureParams{},
    const double *times_ms = nullptr) {
  std::vector<BatchFeatureOutput> outs;
  std::vector<size_t> win_strides;
  detail::BatchFeaturePlan plan = detail::prepare_batch_feature_plan(
      n_outer, n_space, n_modes, n_time, raw_names, params, times_ms,
      win_strides, outs);

  std::vector<double> win_buf;
  for (int w = 0; w < plan.n_win; ++w) {
    const auto &widx = plan.win_indices[static_cast<size_t>(w)];
    if (widx.empty()) continue;  // Outputs stay NaN (0-length window)
    detail::extract_spatial_reduced_window(ts, n_outer, n_space, n_modes,
                                           n_time, widx, params, win_buf);
    const double *wptr = win_buf.empty() ? nullptr : win_buf.data();
    detail::compute_window_features(plan, w, wptr, params, win_strides, outs);
  }
  return outs;
}

/// @brief Compute summary features over a 2D array `(n_series, n_time)` with full `FeatureParams`.
/// @tparam T Input sample scalar type (`float` or `double`).
/// @param ts Contiguous buffer of shape `(n_series, n_time)`.
/// @param n_series Number of series.
/// @param n_time Number of time samples per series.
/// @param names Requested feature names.
/// @param params Feature extraction parameters.
/// @return Vector of `BatchFeatureOutput`.
/// @throws std::invalid_argument If dimensions or parameters are invalid.
template <typename T>
std::vector<BatchFeatureOutput> compute_batch_features(
    const T *ts, int n_series, int n_time,
    const std::vector<std::string> &names,
    const FeatureParams &params = FeatureParams{}) {
  if (n_series < 0 || n_time < 0) {
    throw std::invalid_argument("compute_batch_features: negative dimensions");
  }
  return compute_batch_features_nd<T>(ts, 1, n_series, 1, n_time, names, params,
                                      nullptr);
}

/// @brief Compute summary features over a 2D `float` array `(n_series, n_time)` at sampling rate `fs`.
/// @param ts Contiguous `float` buffer `(n_series, n_time)`.
/// @param n_series Number of series.
/// @param n_time Number of time samples.
/// @param fs Sampling rate in Hz.
/// @param names Requested feature names.
/// @return Vector of `BatchFeatureOutput`.
/// @throws std::invalid_argument If dimensions, feature names, or `fs` are invalid.
std::vector<BatchFeatureOutput> compute_batch_features(
    const float *ts, int n_series, int n_time, double fs,
    const std::vector<std::string> &names);

/// @brief Compute summary features over a 2D `double` array `(n_series, n_time)` at sampling rate `fs`.
/// @param ts Contiguous `double` buffer `(n_series, n_time)`.
/// @param n_series Number of series.
/// @param n_time Number of time samples.
/// @param fs Sampling rate in Hz.
/// @param names Requested feature names.
/// @return Vector of `BatchFeatureOutput`.
/// @throws std::invalid_argument If dimensions, feature names, or `fs` are invalid.
std::vector<BatchFeatureOutput> compute_batch_features(
    const double *ts, int n_series, int n_time, double fs,
    const std::vector<std::string> &names);

// ------------------------------------------------------------------ //
// Tier 2c: Batched multi-entry FeaturePipeline extraction kernel
// ------------------------------------------------------------------ //

/// @brief Input specification for a single monitor stream within a batched FeaturePipeline extraction call.
struct PipelineBatchEntry {
  /// Contiguous row-major 5D float64 buffer `(n_sims, n_time, n_voi, n_space, n_modes)` (or `nullptr`).
  const double *data_f64 = nullptr;
  /// Contiguous row-major 5D float32 buffer `(n_sims, n_time, n_voi, n_space, n_modes)` (or `nullptr`).
  const float *data_f32 = nullptr;
  int64_t n_sims = 0;                  ///< Number of simulated trajectories in the batch.
  int n_time = 0;                      ///< Time samples per trajectory.
  int n_voi = 0;                       ///< Available VOIs in the input tensor.
  int n_space = 0;                     ///< Spatial channels/nodes/sensors in the input tensor.
  int n_modes = 1;                     ///< Mode count (`>= 1`).
  std::vector<int32_t> voi_indices;    ///< Observed VOI subset (empty selects `[0..n_voi)`).
  bool check_only_finiteness = false;  ///< When true, check finiteness for @ref PipelineBatchResult::sim_finite without extracting features.
  std::vector<std::string> feature_names; ///< Requested feature names or aliases.
  FeatureParams params{};              ///< Extraction parameters for this monitor stream.
  /// Optional timestamps in ms: `nullptr`, `(n_time,)` if @ref times_shared, else `(n_sims, n_time)`.
  const double *times_ms = nullptr;
  bool times_shared = true;            ///< True if @ref times_ms is shared across all `n_sims` rows.
};

/// @brief Flattened float32 feature matrix and finiteness mask produced by `extract_pipeline_batch`.
struct PipelineBatchResult {
  std::vector<float> features;       ///< Row-major float32 feature matrix `(n_sims, feature_dim)`.
  std::vector<uint8_t> sim_finite;   ///< Length `n_sims`: `1` iff every entry's VOI-sliced trace for row `i` is finite.
  int64_t n_sims = 0;                ///< Number of simulated trajectories.
  int64_t feature_dim = 0;           ///< Total flattened feature width per trajectory.
  std::vector<int64_t> entry_offsets;  ///< Starting column offset per entry in @ref features.
  std::vector<int64_t> entry_dims;     ///< Column count per entry (`0` when `check_only_finiteness` is true).
  std::vector<std::vector<int64_t>> entry_feature_widths;  ///< Flattened column width per feature per entry.
  std::vector<std::string> feature_names;                  ///< Flattened output column names of length @ref feature_dim.
  std::pair<int, int> stft_token_shape{0, 0};              ///< STFT token shape `(n_tokens, d_tok)` if present.
  bool has_stft_token_shape = false;                       ///< True when an unwindowed `stft_tokens` entry populated @ref stft_token_shape.
};

namespace detail {

struct PipelineEntryMeta {
  int V_eff = 0;
  size_t sm = 0u;
  size_t vsm = 0u;
  size_t row_stride = 0u;
  size_t work_elems = 0u;
};

inline size_t checked_i64_to_size(int64_t v, const char *ctx) {
  if (v < 0 || static_cast<uint64_t>(v) >
                   static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    throw std::overflow_error(std::string(ctx) + ": size exceeds SIZE_MAX");
  }
  return static_cast<size_t>(v);
}

inline float narrow_double_to_float(double v) noexcept {
  if (std::isfinite(v)) {
    constexpr double kFltMax =
        static_cast<double>(std::numeric_limits<float>::max());
    if (v > kFltMax) return std::numeric_limits<float>::infinity();
    if (v < -kFltMax) return -std::numeric_limits<float>::infinity();
  }
  return static_cast<float>(v);
}

inline int resolve_pipeline_threads(int n_threads) {
#ifdef __EMSCRIPTEN__
  (void)n_threads;
  return 1;
#else
  const int hw = tvb::core::ThreadPool::hardware_threads();
  if (n_threads > 0) {
    return std::min(n_threads, hw);
  }
  return hw;
#endif
}

template <typename Fn>
inline void parallel_for_rows_with_work(int64_t begin, int64_t end,
                                        int n_threads,
                                        std::vector<double> &caller_work_4d,
                                        Fn &&fn) {
  if (begin >= end) return;
#ifdef __EMSCRIPTEN__
  (void)n_threads;
  for (int64_t i = begin; i < end; ++i) {
    fn(i, caller_work_4d);
  }
#else
  const int64_t n_items = end - begin;
  const int eff = resolve_pipeline_threads(n_threads);
  const int n_workers =
      static_cast<int>(std::min<int64_t>(eff, n_items));
  if (n_workers <= 1 || tvb::core::ThreadPool::in_worker_thread()) {
    for (int64_t i = begin; i < end; ++i) {
      fn(i, caller_work_4d);
    }
    return;
  }

  std::atomic<int64_t> cursor{begin};
  tvb::core::ThreadPool::global_default().parallel_workers(
      n_workers, [&](int /*worker_id*/, const std::atomic<bool> &failed) {
        std::vector<double> work_4d;
        while (!failed.load(std::memory_order_acquire)) {
          const int64_t i = cursor.fetch_add(1, std::memory_order_relaxed);
          if (i >= end) break;
          fn(i, work_4d);
        }
      });
#endif
}

PipelineEntryMeta validate_pipeline_entry(const PipelineBatchEntry &e,
                                          int64_t n_sims);

template <typename T>
inline bool check_row_finiteness_typed(const T *src_row,
                                       const PipelineBatchEntry &e,
                                       const PipelineEntryMeta &meta) {
  if (meta.V_eff <= 0 || e.n_time <= 0 || meta.sm == 0u) return true;
  if (e.voi_indices.empty()) {
    const size_t n_elems = static_cast<size_t>(e.n_time) * meta.vsm;
    for (size_t idx = 0; idx < n_elems; ++idx) {
      if (!std::isfinite(static_cast<double>(src_row[idx]))) return false;
    }
    return true;
  }
  for (int t = 0; t < e.n_time; ++t) {
    const size_t t_off = static_cast<size_t>(t) * meta.vsm;
    for (int vi = 0; vi < meta.V_eff; ++vi) {
      const int src_v = e.voi_indices[static_cast<size_t>(vi)];
      const T *sp = src_row + t_off + static_cast<size_t>(src_v) * meta.sm;
      for (size_t k = 0; k < meta.sm; ++k) {
        if (!std::isfinite(static_cast<double>(sp[k]))) return false;
      }
    }
  }
  return true;
}

template <typename T>
inline bool transpose_row_typed(const T *src_row,
                                  const PipelineBatchEntry &e,
                                  const PipelineEntryMeta &meta,
                                  double *dst) {
  if (meta.work_elems == 0u) return true;
  const size_t n_t = static_cast<size_t>(e.n_time);
  const size_t dst_v_stride = meta.sm * n_t;
  const bool all_vois = e.voi_indices.empty();
  uint8_t all_fin = 1u;
  for (int t = 0; t < e.n_time; ++t) {
    const size_t t_off = static_cast<size_t>(t) * meta.vsm;
    const size_t t_dst = static_cast<size_t>(t);
    for (int vi = 0; vi < meta.V_eff; ++vi) {
      const int src_v =
          all_vois ? vi : e.voi_indices[static_cast<size_t>(vi)];
      const T *sp = src_row + t_off + static_cast<size_t>(src_v) * meta.sm;
      double *dp = dst + static_cast<size_t>(vi) * dst_v_stride + t_dst;
      for (size_t s = 0; s < meta.sm; ++s) {
        const double val = static_cast<double>(sp[s]);
        all_fin &= static_cast<uint8_t>(std::isfinite(val));
        dp[s * n_t] = val;
      }
    }
  }
  return all_fin != 0u;
}

bool check_entry_row_finiteness(const PipelineBatchEntry &e,
                                const PipelineEntryMeta &meta,
                                int64_t row_idx);

bool transpose_entry_row_to_4d(const PipelineBatchEntry &e,
                               const PipelineEntryMeta &meta, int64_t row_idx,
                               std::vector<double> &work_4d);

inline const double *entry_row_times_ptr(const PipelineBatchEntry &e,
                                         int64_t row_idx) {
  if (e.times_ms == nullptr) return nullptr;
  if (e.times_shared) return e.times_ms;
  return e.times_ms +
         static_cast<size_t>(row_idx) * static_cast<size_t>(e.n_time);
}

inline void apply_nan_fill_row(float *out_row, int64_t feature_dim,
                               float nan_fill_value) {
  for (int64_t c = 0; c < feature_dim; ++c) {
    if (!std::isfinite(out_row[c])) {
      out_row[c] = nan_fill_value;
    }
  }
}

std::vector<BatchFeatureOutput> compute_pipeline_entry_row(
    const PipelineBatchEntry &e, const PipelineEntryMeta &meta, int64_t row_idx,
    std::vector<double> &work_4d, bool &row_finite);

}  // namespace detail

/// @brief Extract, flatten, and concatenate pipeline features in parallel across `n_sims` trajectories.
/// @param entries Monitor stream entries sharing the batch dimension `n_sims`.
/// @param n_sims Number of simulated trajectories in the batch.
/// @param has_nan_fill If true, replace non-finite feature values with `nan_fill_value`.
/// @param nan_fill_value Replacement value when `has_nan_fill` is true.
/// @param n_threads Worker thread count (`0` selects default thread pool / hardware concurrency).
/// @return `PipelineBatchResult` with `(n_sims, feature_dim)` float32 matrix and metadata.
/// @throws std::invalid_argument If `n_sims < 0`, `n_threads < 0`, or entry metadata is invalid.
/// @throws std::out_of_range If `voi_indices` or `roi_indices` exceed bounds.
/// @throws std::overflow_error If tensor dimensions or output feature width overflow.
PipelineBatchResult extract_pipeline_batch(
    const std::vector<PipelineBatchEntry> &entries, int64_t n_sims,
    bool has_nan_fill = false, float nan_fill_value = 0.0f,
    int n_threads = 0);

/// @}

}  // namespace tvb
