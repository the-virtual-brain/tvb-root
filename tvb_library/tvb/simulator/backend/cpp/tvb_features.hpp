#pragma once
// Pure C++17 feature extraction kernels for TVB C++ backend.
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

#ifndef __EMSCRIPTEN__
#include <thread>
#endif

#include "src/tvb_feature_registry.hpp"

#ifndef TVB_M_PI
#define TVB_M_PI 3.14159265358979323846
#endif

namespace tvb {

// ------------------------------------------------------------------ //
// Feature metadata & parameters
// ------------------------------------------------------------------ //

enum class SpatialReduction : int32_t {
  None = 0,
  Mean = 1,
  MeanStd = 2,
  RoiSubset = 3,
};

struct FeatureParams {
  double fs = 1.0;
  int bins = 20;
  int order = 4;
  bool has_band = false;
  double lo = 0.0;
  double hi = 0.0;

  // Extended SBI / time-frequency / windowing / spatial reduction parameters.
  double burn_in_ms = 0.0;
  std::vector<std::pair<double, double>> windows_ms;
  double peak_threshold = 0.0;
  double peak_min_distance_ms = 10.0;
  std::vector<double> sc_tril;
  int fcd_win_samples = 10;
  int fcd_step_samples = 2;
  int stft_win_samples = 64;
  int stft_hop_samples = 32;
  double stft_f_max_hz = 60.0;
  double fc_shrinkage = 0.05;
  int welch_nperseg = 256;
  int welch_noverlap = -1;
  bool welch_log = false;
  double soft_peak_temp = 1.0;
  SpatialReduction spatial_reduction = SpatialReduction::None;
  std::vector<int32_t> roi_indices;
};

struct BatchFeatureOutput {
  std::string name;
  int n_components = 1;
  int n_freq = 0;             // > 0 for spectral/stft outputs
  std::vector<double> freqs;  // length n_freq for spectral/stft outputs
  int n_space_out = -1;       // >= 0 overrides caller n_space when != caller n_space
  int n_tokens = 0;           // > 0 when "stft_tokens" produces frames
  int d_tok = 0;              // token width for "stft_tokens"
  int n_windows = 1;
  bool has_windows = false;
  bool is_multi_component = false;
  bool is_stft_tokens = false;
  bool is_pair_feature = false;
  // Layout:
  //   scalar features:            ([n_windows,] n_outer, n_space_out, n_modes)
  //   moments / spectrum_* / fc_summary / fcd_summary / kuramoto_sync:
  //                               ([n_windows,] n_components, n_outer, n_space_out, n_modes)
  //   psd_raw:                    ([n_windows,] n_outer, n_space_out, n_modes, n_freq)
  //   stft_tokens:                ([n_windows,] n_tokens, d_tok) where
  //                               d_tok = n_outer * n_space_out * n_modes * n_freq
  std::vector<double> data;
};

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

inline FeatureLayout resolve_feature_layout(
    const std::string &name, int order, int n_sp_eff, size_t n_pairs_eff,
    size_t ns_eff, size_t ng, int max_welch_nfreq, int max_welch_nsel,
    int stft_n_f_tok, int max_stft_tokens, int d_tok) {
  const std::string canon =
      tvb::ir::FeatureRegistry::instance().canonicalize(name);
  if (find_online_feature_spec(canon) == nullptr) {
    throw std::invalid_argument(
        "resolve_feature_layout: unknown or non-pipeline feature '" + name +
        "'");
  }
  if (n_sp_eff < 0 || max_welch_nfreq < 0 || max_welch_nsel < 0 ||
      stft_n_f_tok < 0 || max_stft_tokens < 0 || d_tok < 0) {
    throw std::invalid_argument(
        "resolve_feature_layout: integer dimensions must be >= 0");
  }
  if (order < 0 || order >= std::numeric_limits<int>::max() ||
      (canon == "moments" && order > 4) ||
      (canon == "spectrum_moments" && order > 64)) {
    throw std::invalid_argument(
        "resolve_feature_layout: order out of valid range");
  }
  FeatureLayout fl;
  fl.is_multi_component = is_multi_component_feature(canon);
  fl.is_psd_raw = (canon == "psd_raw");
  fl.is_stft_tokens = (canon == "stft_tokens");
  if (canon == "moments") {
    fl.n_components = order + 1;
    fl.n_space_out = n_sp_eff;
    fl.per_win = checked_mul(static_cast<size_t>(fl.n_components), ns_eff,
                             "resolve_feature_layout: moments per_win");
  } else if (canon == "temporal_moments") {
    fl.n_components = 5;
    fl.n_space_out = n_sp_eff;
    fl.per_win = checked_mul(size_t{5u}, ns_eff,
                             "resolve_feature_layout: temporal_moments per_win");
  } else if (canon == "spectrum_stats") {
    fl.n_components = 3;
    fl.n_space_out = n_sp_eff;
    fl.per_win = checked_mul(size_t{3u}, ns_eff,
                             "resolve_feature_layout: spectrum_stats per_win");
  } else if (canon == "spectrum_moments") {
    fl.n_components = order + 1;
    fl.n_space_out = n_sp_eff;
    fl.per_win = checked_mul(static_cast<size_t>(fl.n_components), ns_eff,
                             "resolve_feature_layout: spectrum_moments per_win");
  } else if (canon == "psd_raw") {
    fl.n_components = 1;
    fl.n_freq = max_welch_nfreq;
    fl.n_space_out = n_sp_eff;
    fl.per_win = checked_mul(ns_eff, static_cast<size_t>(max_welch_nfreq),
                             "resolve_feature_layout: psd_raw per_win");
  } else if (canon == "welch_psd") {
    fl.n_components = max_welch_nsel;
    fl.n_freq = max_welch_nsel;
    fl.n_space_out = n_sp_eff;
    fl.per_win = checked_mul(static_cast<size_t>(max_welch_nsel), ns_eff,
                             "resolve_feature_layout: welch_psd per_win");
  } else if (canon == "spectral_coherence") {
    fl.n_components = max_welch_nsel;
    fl.n_freq = max_welch_nsel;
    fl.n_space_out = static_cast<int>(n_pairs_eff);
    fl.is_pair_feature = true;
    fl.per_win = checked_mul(
        static_cast<size_t>(max_welch_nsel),
        checked_mul(ng, n_pairs_eff,
                    "resolve_feature_layout: spectral_coherence ng*pairs"),
        "resolve_feature_layout: spectral_coherence per_win");
  } else if (canon == "fc_tril" || canon == "fc_fisher_z" ||
             canon == "band_coherence") {
    fl.n_components = 1;
    fl.n_space_out = static_cast<int>(n_pairs_eff);
    fl.is_pair_feature = true;
    fl.per_win = checked_mul(ng, n_pairs_eff,
                             "resolve_feature_layout: pair feat per_win");
  } else if (canon == "fc_eigenspectrum") {
    fl.n_components = 1;
    fl.n_space_out = n_sp_eff;
    fl.per_win = ns_eff;
  } else if (canon == "fc_summary" || canon == "fcd_summary") {
    fl.n_components = 5;
    fl.n_space_out = 1;
    fl.per_win = checked_mul(size_t{5u}, ng,
                             "resolve_feature_layout: fc/fcd_summary per_win");
  } else if (canon == "kuramoto_sync") {
    fl.n_components = 2;
    fl.n_space_out = 1;
    fl.per_win = checked_mul(size_t{2u}, ng,
                             "resolve_feature_layout: kuramoto_sync per_win");
  } else if (canon == "fc_sc_corr") {
    fl.n_components = 1;
    fl.n_space_out = 1;
    fl.per_win = ng;
  } else if (canon == "stft_tokens") {
    fl.n_components = 1;
    fl.n_freq = stft_n_f_tok;
    fl.n_space_out = n_sp_eff;
    fl.n_tokens = max_stft_tokens;
    fl.d_tok = d_tok;
    fl.per_win = checked_mul(static_cast<size_t>(max_stft_tokens),
                             static_cast<size_t>(d_tok),
                             "resolve_feature_layout: stft_tokens per_win");
  } else {
    fl.n_components = 1;
    fl.n_space_out = n_sp_eff;
    fl.per_win = ns_eff;
  }
  return fl;
}

}  // namespace detail

inline int effective_spatial_count(const FeatureParams &params, int n_space) {
  if (n_space < 0) return 0;
  switch (params.spatial_reduction) {
    case SpatialReduction::None:
      return n_space;
    case SpatialReduction::Mean:
      return (n_space > 0) ? 1 : 0;
    case SpatialReduction::MeanStd:
      return (n_space > 0) ? 2 : 0;
    case SpatialReduction::RoiSubset:
      return static_cast<int>(params.roi_indices.size());
  }
  return n_space;
}

inline void validate_feature_params(const FeatureParams &params,
                                    int n_space = -1) {
  if (!std::isfinite(params.burn_in_ms) || params.burn_in_ms < 0.0) {
    throw std::invalid_argument(
        "FeatureParams: burn_in_ms must be finite and >= 0");
  }
  for (size_t wi = 0; wi < params.windows_ms.size(); ++wi) {
    const double w0 = params.windows_ms[wi].first;
    const double w1 = params.windows_ms[wi].second;
    if (!std::isfinite(w0) || w0 < 0.0 || std::isnan(w1) || !(w0 < w1)) {
      throw std::invalid_argument(
          "FeatureParams: each window [start, end) must satisfy 0 <= start < end");
    }
  }
  if (!std::isfinite(params.peak_threshold)) {
    throw std::invalid_argument("FeatureParams: peak_threshold must be finite");
  }
  if (!std::isfinite(params.peak_min_distance_ms) ||
      params.peak_min_distance_ms < 0.0) {
    throw std::invalid_argument(
        "FeatureParams: peak_min_distance_ms must be finite and >= 0");
  }
  for (double sc_v : params.sc_tril) {
    if (!std::isfinite(sc_v)) {
      throw std::invalid_argument("FeatureParams: sc_tril values must be finite");
    }
  }
  if (params.fcd_win_samples < 2) {
    throw std::invalid_argument("FeatureParams: fcd_win_samples must be >= 2");
  }
  if (params.fcd_step_samples < 1) {
    throw std::invalid_argument("FeatureParams: fcd_step_samples must be >= 1");
  }
  if (params.stft_win_samples < 2) {
    throw std::invalid_argument("FeatureParams: stft_win_samples must be >= 2");
  }
  if (params.stft_hop_samples < 1) {
    throw std::invalid_argument("FeatureParams: stft_hop_samples must be >= 1");
  }
  if (!std::isfinite(params.stft_f_max_hz) || params.stft_f_max_hz <= 0.0) {
    throw std::invalid_argument(
        "FeatureParams: stft_f_max_hz must be finite and > 0");
  }
  if (!std::isfinite(params.fc_shrinkage) || params.fc_shrinkage < 0.0 ||
      params.fc_shrinkage >= 1.0) {
    throw std::invalid_argument(
        "FeatureParams: fc_shrinkage must be finite and in [0, 1)");
  }
  if (params.welch_nperseg < 1) {
    throw std::invalid_argument("FeatureParams: welch_nperseg must be >= 1");
  }
  if (params.welch_noverlap < -1 ||
      params.welch_noverlap >= params.welch_nperseg) {
    throw std::invalid_argument(
        "FeatureParams: welch_noverlap must be -1 or in [0, welch_nperseg)");
  }
  if (!std::isfinite(params.soft_peak_temp) || params.soft_peak_temp <= 0.0) {
    throw std::invalid_argument(
        "FeatureParams: soft_peak_temp must be finite and > 0");
  }
  const int sr_raw = static_cast<int>(params.spatial_reduction);
  if (sr_raw < 0 || sr_raw > 3) {
    throw std::invalid_argument("FeatureParams: invalid SpatialReduction");
  }
  if (params.spatial_reduction == SpatialReduction::RoiSubset) {
    if (params.roi_indices.empty()) {
      throw std::invalid_argument(
          "FeatureParams: roi_indices must be non-empty for RoiSubset");
    }
    if (n_space >= 0) {
      for (int32_t idx : params.roi_indices) {
        if (idx < 0 || idx >= n_space) {
          throw std::out_of_range(
              "FeatureParams: roi_indices entry out of [0, n_space) range");
        }
      }
    }
  }
}

// ------------------------------------------------------------------ //
// Tier 1: Online streaming accumulator (template <int W>)
// ------------------------------------------------------------------ //

template <int W>
struct OnlineFeatureAccum {
  static constexpr int WIDTH = W;

  int n_voi = 0;
  int n_node = 0;
  double dt_sample = 1.0;
  uint64_t n = 0;
  bool has_prev = false;

  // Struct-of-Arrays sized (n_voi * n_node * W) with W innermost for SIMD.
  std::vector<double> mean;
  std::vector<double> M2;
  std::vector<double> M3;
  std::vector<double> M4;
  std::vector<double> min_v;
  std::vector<double> max_v;
  std::vector<double> sum_abs;
  std::vector<double> sum_sq;
  std::vector<double> sum_t_x;
  std::vector<double> prev_x;
  std::vector<double> zero_crossings;
  std::vector<double> sum_trapz;
  std::vector<uint8_t> nonfinite;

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

  size_t num_series() const {
    return static_cast<size_t>(n_voi) * static_cast<size_t>(n_node) *
           static_cast<size_t>(W);
  }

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

  void update(const float *obs_row) { update_typed<float>(obs_row); }
  void update(const double *obs_row) { update_typed<double>(obs_row); }

  static bool is_online_feature(const std::string &name) {
    const auto *sp = detail::find_online_feature_spec(name);
    return sp != nullptr &&
           (sp->tier == tvb::ir::FeatureTier::Tier1Scalar ||
            sp->tier == tvb::ir::FeatureTier::Tier1Moments);
  }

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

template <int W>
struct OnlinePeakAccum {
  static constexpr int WIDTH = W;

  int n_voi = 0;
  int n_node = 0;
  double peak_threshold = 0.0;
  double peak_min_distance_ms = 10.0;
  uint64_t n = 0;

  std::vector<double> x_m2;
  std::vector<double> x_m1;
  std::vector<double> t_m1_ms;
  std::vector<int64_t> peak_count;
  std::vector<double> first_peak_ms;
  std::vector<double> last_peak_ms;
  std::vector<uint8_t> nonfinite;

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

  size_t num_series() const {
    return static_cast<size_t>(n_voi) * static_cast<size_t>(n_node) *
           static_cast<size_t>(W);
  }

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

  void update(const float *obs_row, double t_ms) {
    update_typed<float>(obs_row, t_ms);
  }
  void update(const double *obs_row, double t_ms) {
    update_typed<double>(obs_row, t_ms);
  }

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

inline void jacobi_diagonalize_symmetric(double *A, int N,
                                         int max_sweeps = 64) {
  if (N <= 1) return;
  double diag_scale = 0.0;
  for (int i = 0; i < N; ++i) {
    diag_scale = std::max(diag_scale, std::fabs(A[i * N + i]));
  }
  const double tol = 1e-12 * std::max(1.0, diag_scale);
  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    double max_off = 0.0;
    for (int p = 0; p < N - 1; ++p) {
      for (int q = p + 1; q < N; ++q) {
        const double apq = A[p * N + q];
        const double abs_apq = std::fabs(apq);
        if (abs_apq > max_off) max_off = abs_apq;
        if (abs_apq <= tol) continue;
        const double app = A[p * N + p];
        const double aqq = A[q * N + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0)
                             ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                             : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        const double s_tau = s / (1.0 + c);
        A[p * N + p] = app - t * apq;
        A[q * N + q] = aqq + t * apq;
        A[p * N + q] = 0.0;
        A[q * N + p] = 0.0;
        for (int r = 0; r < N; ++r) {
          if (r == p || r == q) continue;
          const double arp = A[r * N + p];
          const double arq = A[r * N + q];
          const double nrp = arp - s * (arq + s_tau * arp);
          const double nrq = arq + s * (arp - s_tau * arq);
          A[r * N + p] = nrp;
          A[p * N + r] = nrp;
          A[r * N + q] = nrq;
          A[q * N + r] = nrq;
        }
      }
    }
    if (max_off <= tol) break;
  }
}

inline double max_symmetric_eigenvalue_jacobi(double *A, int N) {
  if (N <= 0) return quiet_nan();
  if (N == 1) return A[0];
  jacobi_diagonalize_symmetric(A, N, 64);
  double lam_max = A[0];
  for (int i = 1; i < N; ++i) {
    if (A[i * N + i] > lam_max) lam_max = A[i * N + i];
  }
  return lam_max;
}

inline double max_symmetric_eigenvalue(const double *A_in, int N) {
  if (N <= 0) return quiet_nan();
  if (N == 1) return A_in[0];
  const size_t n_sz = static_cast<size_t>(N);
  if (N <= 96) {
    std::vector<double> A(A_in, A_in + n_sz * n_sz);
    return max_symmetric_eigenvalue_jacobi(A.data(), N);
  }
  // Lanczos with full reorthogonalization for larger N.
  const int m = std::min(N, 64);
  std::vector<double> Q(static_cast<size_t>(m) * n_sz, 0.0);
  std::vector<double> w(n_sz, 0.0);
  std::vector<double> alpha(static_cast<size_t>(m), 0.0);
  std::vector<double> beta(static_cast<size_t>(m), 0.0);

  double norm0 = 0.0;
  for (int i = 0; i < N; ++i) {
    const double v = 1.0 + 0.1 * std::cos(1.7320508075688772 * i);
    Q[static_cast<size_t>(i)] = v;
    norm0 += v * v;
  }
  norm0 = std::sqrt(norm0);
  for (int i = 0; i < N; ++i) Q[static_cast<size_t>(i)] /= norm0;

  int m_eff = m;
  for (int k = 0; k < m; ++k) {
    const double *qk = Q.data() + static_cast<size_t>(k) * n_sz;
    for (int i = 0; i < N; ++i) {
      const double *row = A_in + static_cast<size_t>(i) * n_sz;
      double acc = 0.0;
      for (int j = 0; j < N; ++j) acc += row[j] * qk[j];
      w[static_cast<size_t>(i)] = acc;
    }
    double a = 0.0;
    for (int i = 0; i < N; ++i) a += qk[i] * w[static_cast<size_t>(i)];
    alpha[static_cast<size_t>(k)] = a;

    // Full modified Gram-Schmidt reorthogonalization
    for (int j = 0; j <= k; ++j) {
      const double *qj = Q.data() + static_cast<size_t>(j) * n_sz;
      double dot = 0.0;
      for (int i = 0; i < N; ++i) dot += qj[i] * w[static_cast<size_t>(i)];
      for (int i = 0; i < N; ++i) w[static_cast<size_t>(i)] -= dot * qj[i];
    }
    double b = 0.0;
    for (int i = 0; i < N; ++i) {
      b += w[static_cast<size_t>(i)] * w[static_cast<size_t>(i)];
    }
    b = std::sqrt(b);
    if (k + 1 == m || b <= 1e-13) {
      m_eff = k + 1;
      break;
    }
    beta[static_cast<size_t>(k)] = b;
    double *qnext = Q.data() + static_cast<size_t>(k + 1) * n_sz;
    const double inv_b = 1.0 / b;
    for (int i = 0; i < N; ++i) qnext[i] = w[static_cast<size_t>(i)] * inv_b;
  }

  std::vector<double> T(static_cast<size_t>(m_eff) * static_cast<size_t>(m_eff),
                        0.0);
  for (int k = 0; k < m_eff; ++k) {
    T[static_cast<size_t>(k) * static_cast<size_t>(m_eff) +
      static_cast<size_t>(k)] = alpha[static_cast<size_t>(k)];
    if (k + 1 < m_eff) {
      const double bk = beta[static_cast<size_t>(k)];
      T[static_cast<size_t>(k) * static_cast<size_t>(m_eff) +
        static_cast<size_t>(k + 1)] = bk;
      T[static_cast<size_t>(k + 1) * static_cast<size_t>(m_eff) +
        static_cast<size_t>(k)] = bk;
    }
  }
  return max_symmetric_eigenvalue_jacobi(T.data(), m_eff);
}

// Shared FC calculation from unnormalized sums of squares/cross-products
// M2[0..N-1] and strict lower-triangle C_tril[0..N*(N-1)/2-1]
// matching np.tril_indices(N, -1): (1,0), (2,0), (2,1), ..., (N-1, N-2).
inline void compute_fc_tril_from_cov(int N, uint64_t n, const double *M2,
                                     const double *C_tril, uint8_t nf,
                                     double *out_tril) {
  if (N < 2) return;
  const size_t n_pairs = pair_count_tril(N);
  const double nan_v = quiet_nan();
  if (n < 2u || nf != 0u) {
    std::fill(out_tril, out_tril + n_pairs, nan_v);
    return;
  }
  size_t p = 0u;
  for (int i = 1; i < N; ++i) {
    const double m2_i = M2[i];
    for (int j = 0; j < i; ++j, ++p) {
      const double m2_j = M2[j];
      const double denom2 = m2_i * m2_j;
      if (!(m2_i > 0.0 && m2_j > 0.0 && std::isfinite(denom2))) {
        out_tril[p] = nan_v;
      } else {
        double r = C_tril[p] / std::sqrt(denom2);
        if (!std::isfinite(r)) {
          out_tril[p] = nan_v;
        } else {
          if (r > 1.0) r = 1.0;
          if (r < -1.0) r = -1.0;
          out_tril[p] = r;
        }
      }
    }
  }
}

inline void fc_tril_to_fisher_z(const double *fc_tril, size_t n_pairs,
                                double *out_z, double shrinkage = 0.05) {
  const double nan_v = quiet_nan();
  constexpr double kClip = 0.999999;
  const double scale = 1.0 - shrinkage;
  for (size_t p = 0; p < n_pairs; ++p) {
    const double r = fc_tril[p];
    if (!std::isfinite(r)) {
      out_z[p] = nan_v;
    } else {
      const double raw = scale * r;
      const double rc = (raw > kClip) ? kClip : ((raw < -kClip) ? -kClip : raw);
      out_z[p] = std::atanh(rc);
    }
  }
}

inline void fc_tril_to_eigenspectrum(int N, const double *fc_tril,
                                     double *out_evals) {
  const double nan_v = quiet_nan();
  if (N <= 0) return;
  for (int i = 0; i < N; ++i) out_evals[i] = nan_v;
  if (N < 2) return;
  const size_t M = static_cast<size_t>(N) * static_cast<size_t>(N - 1) / 2u;
  for (size_t p = 0; p < M; ++p) {
    if (!std::isfinite(fc_tril[p])) return;
  }
  std::vector<double> R(static_cast<size_t>(N) * static_cast<size_t>(N), 1.0);
  size_t p = 0u;
  for (int i = 1; i < N; ++i) {
    for (int j = 0; j < i; ++j, ++p) {
      const double rij = fc_tril[p];
      R[static_cast<size_t>(i) * static_cast<size_t>(N) +
        static_cast<size_t>(j)] = rij;
      R[static_cast<size_t>(j) * static_cast<size_t>(N) +
        static_cast<size_t>(i)] = rij;
    }
  }
  jacobi_diagonalize_symmetric(R.data(), N, 100);
  for (int i = 0; i < N; ++i) {
    out_evals[i] = R[static_cast<size_t>(i) * static_cast<size_t>(N) +
                     static_cast<size_t>(i)];
  }
  std::sort(out_evals, out_evals + N);
}

inline void fc_tril_to_summary(int N, const double *fc_tril,
                               double *out_summary_5) {
  const double nan_v = quiet_nan();
  for (int c = 0; c < 5; ++c) out_summary_5[c] = nan_v;
  if (N < 2) return;
  const size_t M = static_cast<size_t>(N) * static_cast<size_t>(N - 1) / 2u;
  for (size_t p = 0; p < M; ++p) {
    if (!std::isfinite(fc_tril[p])) return;
  }
  double mean = 0.0;
  for (size_t p = 0; p < M; ++p) mean += fc_tril[p];
  mean /= static_cast<double>(M);

  double m2 = 0.0, m3 = 0.0, m4 = 0.0;
  for (size_t p = 0; p < M; ++p) {
    const double d = fc_tril[p] - mean;
    const double d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  const double inv_m = 1.0 / static_cast<double>(M);
  m2 *= inv_m;
  m3 *= inv_m;
  m4 *= inv_m;

  const double std_v = std::sqrt(m2 > 0.0 ? m2 : 0.0);
  const double skew =
      (M >= 2u && m2 > 1e-30) ? (m3 / (m2 * std::sqrt(m2))) : 0.0;
  const double kurt = (M >= 2u && m2 > 1e-30) ? (m4 / (m2 * m2) - 3.0) : 0.0;

  std::vector<double> R(static_cast<size_t>(N) * static_cast<size_t>(N), 1.0);
  size_t p = 0u;
  for (int i = 1; i < N; ++i) {
    for (int j = 0; j < i; ++j, ++p) {
      const double rij = fc_tril[p];
      R[static_cast<size_t>(i) * static_cast<size_t>(N) +
        static_cast<size_t>(j)] = rij;
      R[static_cast<size_t>(j) * static_cast<size_t>(N) +
        static_cast<size_t>(i)] = rij;
    }
  }
  const double lam_max = max_symmetric_eigenvalue(R.data(), N);

  out_summary_5[0] = mean;
  out_summary_5[1] = std_v;
  out_summary_5[2] = skew;
  out_summary_5[3] = kurt;
  out_summary_5[4] = lam_max / static_cast<double>(N);
}

inline double fc_tril_sc_corr(int N, const double *fc_tril,
                              const std::vector<double> &sc_tril) {
  const double nan_v = quiet_nan();
  if (N < 2) return nan_v;
  const size_t M = static_cast<size_t>(N) * static_cast<size_t>(N - 1) / 2u;
  if (M < 2u || sc_tril.empty() || sc_tril.size() != M) return nan_v;

  double mu_f = 0.0, mu_s = 0.0;
  for (size_t p = 0; p < M; ++p) {
    if (!std::isfinite(fc_tril[p]) || !std::isfinite(sc_tril[p])) return nan_v;
    mu_f += fc_tril[p];
    mu_s += sc_tril[p];
  }
  const double inv_m = 1.0 / static_cast<double>(M);
  mu_f *= inv_m;
  mu_s *= inv_m;

  double num = 0.0, ss_f = 0.0, ss_s = 0.0;
  for (size_t p = 0; p < M; ++p) {
    const double df = fc_tril[p] - mu_f;
    const double ds = sc_tril[p] - mu_s;
    num += df * ds;
    ss_f += df * df;
    ss_s += ds * ds;
  }
  if (!(ss_f > 0.0 && ss_s > 0.0)) return nan_v;
  double r = num / std::sqrt(ss_f * ss_s);
  if (!std::isfinite(r)) return nan_v;
  if (r > 1.0) r = 1.0;
  if (r < -1.0) r = -1.0;
  return r;
}

}  // namespace detail

template <int W>
struct OnlineCovAccum {
  static constexpr int WIDTH = W;

  int n_voi = 0;
  int n_space = 0;
  int n_modes = 1;
  uint64_t n = 0;

  // Per (voi * n_modes + mode, W):
  std::vector<double> mean;       // [n_groups * W * n_space]
  std::vector<double> M2;         // [n_groups * W * n_space]
  std::vector<double> C_tril;     // [n_groups * W * n_pairs]
  std::vector<uint8_t> nonfinite; // [n_groups * W]

  // Scratch vectors for update
  std::vector<double> dx_pre;
  std::vector<double> dx_post;

  size_t n_groups() const {
    return detail::checked_mul(static_cast<size_t>(std::max(0, n_voi)),
                               static_cast<size_t>(std::max(0, n_modes)),
                               "OnlineCovAccum::n_groups");
  }

  size_t n_pairs() const { return detail::pair_count_tril(n_space); }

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

  // `obs_row` is laid out as (n_voi, n_space, n_modes, W).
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

  void update(const float *obs_row) { update_typed<float>(obs_row); }
  void update(const double *obs_row) { update_typed<double>(obs_row); }

  // Writes feature for lane `lane` (0 <= lane < W) in row layout:
  //   fc_tril / fc_fisher_z: (n_voi, n_pairs, n_modes)
  //   fc_eigenspectrum:      (n_voi, n_space, n_modes)
  //   fc_summary:            (5, n_voi, 1, n_modes)
  //   fc_sc_corr:            (n_voi, 1, n_modes)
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

enum OrderStatMask : uint32_t {
  ORDER_MEDIAN = 1u << 0,
  ORDER_MAD = 1u << 1,
  ORDER_MEDIAN_ABS_DEV = 1u << 2,
  ORDER_IQR = 1u << 3,
  ORDER_ENTROPY = 1u << 4,
  ORDER_ALL = 0x1Fu,
};

struct OrderStatsResult {
  std::vector<double> median;
  std::vector<double> mad;
  std::vector<double> median_abs_dev;
  std::vector<double> iqr;
  std::vector<double> entropy;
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

}  // namespace detail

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

  const bool need_sort =
      (mask & (ORDER_MEDIAN | ORDER_MEDIAN_ABS_DEV | ORDER_IQR)) != 0;
  std::vector<double> work(static_cast<size_t>(n_time));
  std::vector<double> dev(static_cast<size_t>(n_time));
  std::vector<int> hist(
      (mask & ORDER_ENTROPY) ? static_cast<size_t>(bins) : 0, 0);

  for (int s = 0; s < n_series; ++s) {
    const T *row = ts + static_cast<size_t>(s) * static_cast<size_t>(n_time);
    if (!detail::copy_series_check_finite(row, n_time, work.data())) {
      continue;  // entries remain NaN
    }

    if (mask & ORDER_MAD) {
      double sum = 0.0;
      for (int t = 0; t < n_time; ++t) sum += work[t];
      double mu = sum / static_cast<double>(n_time);
      if (!std::isfinite(mu)) {
        const double inv_n = 1.0 / static_cast<double>(n_time);
        mu = 0.0;
        for (int t = 0; t < n_time; ++t) mu += work[t] * inv_n;
      }
      if (std::isfinite(mu)) {
        double abs_sum = 0.0;
        for (int t = 0; t < n_time; ++t) abs_sum += std::fabs(work[t] - mu);
        double mad_val = abs_sum / static_cast<double>(n_time);
        if (!std::isfinite(mad_val)) {
          const double inv_n = 1.0 / static_cast<double>(n_time);
          mad_val = 0.0;
          for (int t = 0; t < n_time; ++t) {
            const double d = std::fabs(work[t] - mu);
            if (!std::isfinite(d)) {
              mad_val = nan_v;
              break;
            }
            mad_val += d * inv_n;
          }
        }
        res.mad[static_cast<size_t>(s)] =
            std::isfinite(mad_val) ? mad_val : nan_v;
      }
    }

    if (mask & ORDER_ENTROPY) {
      double lo = work[0];
      double hi = work[0];
      for (int t = 1; t < n_time; ++t) {
        if (work[t] < lo) lo = work[t];
        if (work[t] > hi) hi = work[t];
      }
      double rng = hi - lo;
      double scale = 1.0;
      double lo_eff = lo;
      if (!std::isfinite(rng)) {
        // Rescale by 0.5 when hi - lo overflows double (e.g. [-1e308, 1e308])
        // so bin computation stays finite and never triggers UB on
        // static_cast<int>(NaN/Inf).
        scale = 0.5;
        lo_eff = 0.5 * lo;
        rng = 0.5 * hi - lo_eff;
      }
      if (std::isfinite(rng) && rng >= 0.0) {
        if (rng == 0.0) rng = 1.0;
        std::fill(hist.begin(), hist.end(), 0);
        bool ok_hist = true;
        const double d_bins = static_cast<double>(bins);
        for (int t = 0; t < n_time; ++t) {
          const double pos = (scale * work[t] - lo_eff) / rng * d_bins;
          if (!std::isfinite(pos)) {
            ok_hist = false;
            break;
          }
          int b = 0;
          if (pos <= 0.0) {
            b = 0;
          } else if (pos >= d_bins) {
            b = bins - 1;
          } else {
            b = static_cast<int>(pos);
            if (b < 0) b = 0;
            if (b >= bins) b = bins - 1;
          }
          hist[static_cast<size_t>(b)] += 1;
        }
        if (ok_hist) {
          double H = 0.0;
          const double inv_n = 1.0 / static_cast<double>(n_time);
          for (int b = 0; b < bins; ++b) {
            const int c = hist[static_cast<size_t>(b)];
            if (c > 0) {
              const double p = static_cast<double>(c) * inv_n;
              H -= p * std::log(p + 1e-15);
            }
          }
          res.entropy[static_cast<size_t>(s)] = std::isfinite(H) ? H : nan_v;
        }
      }
    }

    if (need_sort) {
      std::sort(work.begin(), work.end());
      const double med = detail::sorted_median(work.data(), n_time);
      if (mask & ORDER_MEDIAN) {
        res.median[static_cast<size_t>(s)] = std::isfinite(med) ? med : nan_v;
      }
      if (mask & ORDER_IQR) {
        const double q75 =
            detail::sorted_percentile_linear(work.data(), n_time, 75.0);
        const double q25 =
            detail::sorted_percentile_linear(work.data(), n_time, 25.0);
        const double iqr_v = q75 - q25;
        res.iqr[static_cast<size_t>(s)] = std::isfinite(iqr_v) ? iqr_v : nan_v;
      }
      if (mask & ORDER_MEDIAN_ABS_DEV) {
        if (std::isfinite(med)) {
          bool ok_dev = true;
          for (int t = 0; t < n_time; ++t) {
            const double d = std::fabs(work[static_cast<size_t>(t)] - med);
            if (!std::isfinite(d)) {
              ok_dev = false;
              break;
            }
            dev[static_cast<size_t>(t)] = d;
          }
          if (ok_dev) {
            std::sort(dev.begin(), dev.end());
            const double md = detail::sorted_median(dev.data(), n_time);
            res.median_abs_dev[static_cast<size_t>(s)] =
                std::isfinite(md) ? md : nan_v;
          }
        }
      }
    }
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

  void init(int n_pow2) {
    if (n_pow2 <= 0 || (n_pow2 & (n_pow2 - 1)) != 0) {
      throw std::invalid_argument("Radix2FftPlan: N must be a power of 2");
    }
    N = n_pow2;
    bitrev.resize(static_cast<size_t>(N));
    int log_n = 0;
    while ((1 << log_n) < N) ++log_n;
    bitrev[0] = 0;
    for (int i = 1; i < N; ++i) {
      bitrev[static_cast<size_t>(i)] =
          (bitrev[static_cast<size_t>(i >> 1)] >> 1) |
          ((i & 1) << (log_n - 1));
    }
    tw_re.resize(static_cast<size_t>(N / 2));
    tw_im.resize(static_cast<size_t>(N / 2));
    for (int k = 0; k < N / 2; ++k) {
      const double ang =
          -2.0 * TVB_M_PI * static_cast<double>(k) / static_cast<double>(N);
      tw_re[static_cast<size_t>(k)] = std::cos(ang);
      tw_im[static_cast<size_t>(k)] = std::sin(ang);
    }
  }

  void transform(double *re, double *im, bool inverse = false) const {
    if (N <= 1) return;
    for (int i = 0; i < N; ++i) {
      const int j = bitrev[static_cast<size_t>(i)];
      if (i < j) {
        std::swap(re[i], re[j]);
        std::swap(im[i], im[j]);
      }
    }
    const double sign = inverse ? -1.0 : 1.0;
    for (int len = 2; len <= N; len <<= 1) {
      const int half = len >> 1;
      const int step = N / len;
      for (int i = 0; i < N; i += len) {
        for (int j = 0; j < half; ++j) {
          const size_t tw_idx = static_cast<size_t>(j * step);
          const double wr = tw_re[tw_idx];
          const double wi = sign * tw_im[tw_idx];
          const int i0 = i + j;
          const int i1 = i0 + half;
          const double ur = re[i0];
          const double ui = im[i0];
          const double vr = re[i1] * wr - im[i1] * wi;
          const double vi = re[i1] * wi + im[i1] * wr;
          re[i0] = ur + vr;
          im[i0] = ui + vi;
          re[i1] = ur - vr;
          im[i1] = ui - vi;
        }
      }
    }
    if (inverse) {
      const double inv_n = 1.0 / static_cast<double>(N);
      for (int i = 0; i < N; ++i) {
        re[i] *= inv_n;
        im[i] *= inv_n;
      }
    }
  }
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

  void init(int len) {
    if (len <= 0) {
      throw std::invalid_argument("ArbitraryRealDftPlan: len must be > 0");
    }
    M = len;
    is_pow2 = (M & (M - 1)) == 0;
    if (is_pow2) {
      L = M;
      fft.init(L);
      buf_re.resize(static_cast<size_t>(L));
      buf_im.resize(static_cast<size_t>(L));
      return;
    }
    L = 1;
    while (L < 2 * M - 1) L <<= 1;
    fft.init(L);
    chirp_re.resize(static_cast<size_t>(M));
    chirp_im.resize(static_cast<size_t>(M));
    const uint64_t two_m = 2ull * static_cast<uint64_t>(M);
    for (int k = 0; k < M; ++k) {
      const uint64_t kk =
          (static_cast<uint64_t>(k) * static_cast<uint64_t>(k)) % two_m;
      const double ang =
          TVB_M_PI * static_cast<double>(kk) / static_cast<double>(M);
      chirp_re[static_cast<size_t>(k)] = std::cos(ang);
      chirp_im[static_cast<size_t>(k)] = -std::sin(ang);
    }
    B_re.assign(static_cast<size_t>(L), 0.0);
    B_im.assign(static_cast<size_t>(L), 0.0);
    B_re[0] = 1.0;
    for (int k = 1; k < M; ++k) {
      const double br = chirp_re[static_cast<size_t>(k)];
      const double bi = -chirp_im[static_cast<size_t>(k)];
      B_re[static_cast<size_t>(k)] = br;
      B_im[static_cast<size_t>(k)] = bi;
      B_re[static_cast<size_t>(L - k)] = br;
      B_im[static_cast<size_t>(L - k)] = bi;
    }
    fft.transform(B_re.data(), B_im.data(), false);
    buf_re.resize(static_cast<size_t>(L));
    buf_im.resize(static_cast<size_t>(L));
  }

  // Computes X[0 .. M/2] for real input `in` of length M.
  void rfft(const double *in, double *out_re, double *out_im) {
    const int n_freq = M / 2 + 1;
    if (is_pow2) {
      for (int i = 0; i < M; ++i) {
        buf_re[static_cast<size_t>(i)] = in[i];
        buf_im[static_cast<size_t>(i)] = 0.0;
      }
      fft.transform(buf_re.data(), buf_im.data(), false);
      for (int k = 0; k < n_freq; ++k) {
        out_re[k] = buf_re[static_cast<size_t>(k)];
        out_im[k] = buf_im[static_cast<size_t>(k)];
      }
      return;
    }
    for (int i = 0; i < M; ++i) {
      buf_re[static_cast<size_t>(i)] = in[i] * chirp_re[static_cast<size_t>(i)];
      buf_im[static_cast<size_t>(i)] = in[i] * chirp_im[static_cast<size_t>(i)];
    }
    std::fill(buf_re.begin() + M, buf_re.end(), 0.0);
    std::fill(buf_im.begin() + M, buf_im.end(), 0.0);
    fft.transform(buf_re.data(), buf_im.data(), false);
    for (int i = 0; i < L; ++i) {
      const double ar = buf_re[static_cast<size_t>(i)];
      const double ai = buf_im[static_cast<size_t>(i)];
      const double br = B_re[static_cast<size_t>(i)];
      const double bi = B_im[static_cast<size_t>(i)];
      buf_re[static_cast<size_t>(i)] = ar * br - ai * bi;
      buf_im[static_cast<size_t>(i)] = ar * bi + ai * br;
    }
    fft.transform(buf_re.data(), buf_im.data(), true);
    for (int k = 0; k < n_freq; ++k) {
      const double cr = buf_re[static_cast<size_t>(k)];
      const double ci = buf_im[static_cast<size_t>(k)];
      const double wr = chirp_re[static_cast<size_t>(k)];
      const double wi = chirp_im[static_cast<size_t>(k)];
      out_re[k] = cr * wr - ci * wi;
      out_im[k] = cr * wi + ci * wr;
    }
  }

  // Arbitrary-length complex DFT/IDFT using the same Bluestein/radix-2 plan.
  void cfft(const double *in_re, const double *in_im, double *out_re,
            double *out_im, bool inverse = false) {
    if (is_pow2) {
      for (int i = 0; i < M; ++i) {
        buf_re[static_cast<size_t>(i)] = in_re[i];
        buf_im[static_cast<size_t>(i)] = in_im[i];
      }
      fft.transform(buf_re.data(), buf_im.data(), inverse);
      for (int i = 0; i < M; ++i) {
        out_re[i] = buf_re[static_cast<size_t>(i)];
        out_im[i] = buf_im[static_cast<size_t>(i)];
      }
      return;
    }
    const double im_sign = inverse ? -1.0 : 1.0;
    for (int i = 0; i < M; ++i) {
      const double xr = in_re[i];
      const double xi = im_sign * in_im[i];
      const double wr = chirp_re[static_cast<size_t>(i)];
      const double wi = chirp_im[static_cast<size_t>(i)];
      buf_re[static_cast<size_t>(i)] = xr * wr - xi * wi;
      buf_im[static_cast<size_t>(i)] = xr * wi + xi * wr;
    }
    std::fill(buf_re.begin() + M, buf_re.end(), 0.0);
    std::fill(buf_im.begin() + M, buf_im.end(), 0.0);
    fft.transform(buf_re.data(), buf_im.data(), false);
    for (int i = 0; i < L; ++i) {
      const double ar = buf_re[static_cast<size_t>(i)];
      const double ai = buf_im[static_cast<size_t>(i)];
      const double br = B_re[static_cast<size_t>(i)];
      const double bi = B_im[static_cast<size_t>(i)];
      buf_re[static_cast<size_t>(i)] = ar * br - ai * bi;
      buf_im[static_cast<size_t>(i)] = ar * bi + ai * br;
    }
    fft.transform(buf_re.data(), buf_im.data(), true);
    const double inv_m = inverse ? (1.0 / static_cast<double>(M)) : 1.0;
    for (int n = 0; n < M; ++n) {
      const double cr = buf_re[static_cast<size_t>(n)];
      const double ci = buf_im[static_cast<size_t>(n)];
      const double wr = chirp_re[static_cast<size_t>(n)];
      const double wi = chirp_im[static_cast<size_t>(n)];
      out_re[n] = (cr * wr - ci * wi) * inv_m;
      out_im[n] = im_sign * (cr * wi + ci * wr) * inv_m;
    }
  }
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

  void init(int n_win_, int n_hop_, double fs_, double f_max_hz_) {
    if (n_win_ < 2) throw std::invalid_argument("StftPlan: n_win must be >= 2");
    if (n_hop_ < 1) throw std::invalid_argument("StftPlan: n_hop must be >= 1");
    if (!(fs_ > 0.0) || !std::isfinite(fs_)) {
      throw std::invalid_argument("StftPlan: fs must be finite and > 0");
    }
    if (!(f_max_hz_ > 0.0) || !std::isfinite(f_max_hz_)) {
      throw std::invalid_argument("StftPlan: f_max_hz must be finite and > 0");
    }
    n_win = n_win_;
    n_hop = n_hop_;
    fs = fs_;
    f_max_hz = f_max_hz_;
    n_freq_full = n_win / 2 + 1;
    const double df = fs / static_cast<double>(n_win);
    freqs.clear();
    for (int k = 0; k < n_freq_full; ++k) {
      const double fk = static_cast<double>(k) * df;
      if (fk <= f_max_hz + 1e-12) freqs.push_back(fk);
    }
    if (freqs.empty() && n_freq_full > 0) freqs.push_back(0.0);
    n_f_tok = static_cast<int>(freqs.size());

    win.resize(static_cast<size_t>(n_win));
    double sum_w2 = 0.0;
    for (int j = 0; j < n_win; ++j) {
      const double w =
          0.5 - 0.5 * std::cos(2.0 * TVB_M_PI * static_cast<double>(j) /
                               static_cast<double>(n_win));
      win[static_cast<size_t>(j)] = w;
      sum_w2 += w * w;
    }
    scale = 1.0 / (fs * sum_w2);
    seg_buf.resize(static_cast<size_t>(n_win));
    spec_re.resize(static_cast<size_t>(n_freq_full));
    spec_im.resize(static_cast<size_t>(n_freq_full));
    dft.init(n_win);
  }

  int num_tokens(int n_time) const {
    return (n_time >= n_win) ? ((n_time - n_win) / n_hop + 1) : 0;
  }

  // Computes log10-PSD tokens for a finite series of length `n_time`.
  // Writes `(num_tokens(n_time), n_f_tok)` with token stride `out_tok_stride`.
  void compute_series(const double *series, int n_time, double *out_base,
                      size_t out_tok_stride) {
    const int n_tok = num_tokens(n_time);
    const int last_two_sided =
        ((n_win & 1) == 0) ? (n_freq_full - 1) : n_freq_full;
    constexpr double kPsdFloor = 1e-12;
    for (int ti = 0; ti < n_tok; ++ti) {
      const int start = ti * n_hop;
      for (int j = 0; j < n_win; ++j) {
        seg_buf[static_cast<size_t>(j)] =
            series[start + j] * win[static_cast<size_t>(j)];
      }
      dft.rfft(seg_buf.data(), spec_re.data(), spec_im.data());
      double *dst = out_base + static_cast<size_t>(ti) * out_tok_stride;
      for (int k = 0; k < n_f_tok; ++k) {
        const double re = spec_re[static_cast<size_t>(k)];
        const double im = spec_im[static_cast<size_t>(k)];
        const double mult = (k == 0 || k >= last_two_sided) ? scale : (2.0 * scale);
        const double psd = (re * re + im * im) * mult;
        dst[static_cast<size_t>(k)] =
            std::log10(psd > kPsdFloor ? psd : kPsdFloor);
      }
    }
  }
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
            int req_noverlap = -1) {
    if (n_time <= 0) {
      throw std::invalid_argument("WelchPlan: n_time must be > 0");
    }
    if (!(fs_ > 0.0) || !std::isfinite(fs_)) {
      throw std::invalid_argument("WelchPlan: fs must be finite and > 0");
    }
    fs = fs_;
    const std::pair<int, int> eff_win =
        detail::resolve_welch_window(n_time, req_nperseg, req_noverlap);
    nperseg = eff_win.first;
    noverlap = eff_win.second;
    step = nperseg - noverlap;
    if (step < 1) step = 1;
    n_freq = nperseg / 2 + 1;

    freqs.resize(static_cast<size_t>(n_freq));
    const double df = fs / static_cast<double>(nperseg);
    for (int k = 0; k < n_freq; ++k) {
      freqs[static_cast<size_t>(k)] = static_cast<double>(k) * df;
    }

    win.resize(static_cast<size_t>(nperseg));
    if (nperseg == 1) {
      win[0] = 1.0;
    } else {
      for (int j = 0; j < nperseg; ++j) {
        win[static_cast<size_t>(j)] =
            0.5 - 0.5 * std::cos(2.0 * TVB_M_PI * static_cast<double>(j) /
                                 static_cast<double>(nperseg));
      }
    }
    double sum_w2 = 0.0;
    for (int j = 0; j < nperseg; ++j) {
      sum_w2 += win[static_cast<size_t>(j)] * win[static_cast<size_t>(j)];
    }
    scale = 1.0 / (fs * sum_w2);

    seg_buf.resize(static_cast<size_t>(nperseg));
    spec_re.resize(static_cast<size_t>(n_freq));
    spec_im.resize(static_cast<size_t>(n_freq));
    dft.init(nperseg);
  }

  // Computes Welch PSD into `psd_out[0..n_freq-1]` for one finite series of
  // length `n_time`.
  void compute_series(const double *series, int n_time, double *psd_out) {
    std::fill(psd_out, psd_out + n_freq, 0.0);
    int n_seg = 0;
    for (int start = 0; start + nperseg <= n_time; start += step) {
      for (int j = 0; j < nperseg; ++j) {
        seg_buf[static_cast<size_t>(j)] =
            series[start + j] * win[static_cast<size_t>(j)];
      }
      dft.rfft(seg_buf.data(), spec_re.data(), spec_im.data());

      psd_out[0] +=
          (spec_re[0] * spec_re[0] + spec_im[0] * spec_im[0]) * scale;
      const int last_two_sided =
          ((nperseg & 1) == 0) ? (n_freq - 1) : n_freq;
      for (int k = 1; k < last_two_sided; ++k) {
        const double re = spec_re[static_cast<size_t>(k)];
        const double im = spec_im[static_cast<size_t>(k)];
        psd_out[k] += (re * re + im * im) * (2.0 * scale);
      }
      if ((nperseg & 1) == 0 && n_freq > 1) {
        const int last = n_freq - 1;
        const double re = spec_re[static_cast<size_t>(last)];
        const double im = spec_im[static_cast<size_t>(last)];
        psd_out[last] += (re * re + im * im) * scale;
      }
      ++n_seg;
    }
    if (n_seg > 1) {
      const double inv_seg = 1.0 / static_cast<double>(n_seg);
      for (int k = 0; k < n_freq; ++k) {
        psd_out[k] *= inv_seg;
      }
    }
  }

  std::vector<int> selected_freq_indices(bool has_band, double lo,
                                         double hi) const {
    std::vector<int> sel;
    if (!has_band) {
      sel.resize(static_cast<size_t>(n_freq));
      for (int k = 0; k < n_freq; ++k) sel[static_cast<size_t>(k)] = k;
      return sel;
    }
    for (int k = 0; k < n_freq; ++k) {
      const double fk = freqs[static_cast<size_t>(k)];
      if (fk >= lo - 1e-12 && fk <= hi + 1e-12) sel.push_back(k);
    }
    return sel;
  }
};

// Computes magnitude-squared Welch coherence for selected frequencies
// `sel[0..n_sel-1]` over `(n_space, n_time)` traces. Writes `(n_sel, n_pairs)`
// row-major (`ci * n_pairs + p`).
inline void compute_welch_coherence_group(const double *node_traces,
                                          int n_space, int n_time,
                                          WelchPlan &wp,
                                          const std::vector<int> &sel,
                                          double *out_coh_sel) {
  const double nan_v = quiet_nan();
  const size_t n_pairs = pair_count_tril(n_space);
  const size_t n_sel = sel.size();
  const size_t out_elems =
      checked_mul(n_sel, n_pairs, "compute_welch_coherence_group: out_elems");
  std::fill(out_coh_sel, out_coh_sel + out_elems, nan_v);
  if (n_space < 2 || n_time < 1 || n_sel == 0u || wp.nperseg > n_time) {
    return;
  }
  for (int i = 0; i < n_space; ++i) {
    const double *row =
        node_traces + static_cast<size_t>(i) * static_cast<size_t>(n_time);
    for (int t = 0; t < n_time; ++t) {
      if (!std::isfinite(row[t])) return;
    }
  }

  const int n_seg = (n_time - wp.nperseg) / wp.step + 1;
  if (n_seg < 1) return;
  const size_t nf_sel = n_sel;
  const size_t N = static_cast<size_t>(n_space);
  const size_t n_nf =
      checked_mul(N, nf_sel, "compute_welch_coherence_group: seg spec");
  const size_t np_nf =
      checked_mul(n_pairs, nf_sel, "compute_welch_coherence_group: pxy");
  std::vector<double> seg_re(n_nf, 0.0);
  std::vector<double> seg_im(n_nf, 0.0);
  std::vector<double> pxx(n_nf, 0.0);
  std::vector<double> pxy_re(np_nf, 0.0);
  std::vector<double> pxy_im(np_nf, 0.0);

  for (int s = 0; s < n_seg; ++s) {
    const int t0 = s * wp.step;
    for (int c = 0; c < n_space; ++c) {
      const double *src =
          node_traces + static_cast<size_t>(c) * static_cast<size_t>(n_time) + t0;
      for (int j = 0; j < wp.nperseg; ++j) {
        wp.seg_buf[static_cast<size_t>(j)] =
            src[j] * wp.win[static_cast<size_t>(j)];
      }
      wp.dft.rfft(wp.seg_buf.data(), wp.spec_re.data(), wp.spec_im.data());
      double *s_re = seg_re.data() + static_cast<size_t>(c) * nf_sel;
      double *s_im = seg_im.data() + static_cast<size_t>(c) * nf_sel;
      double *pxx_c = pxx.data() + static_cast<size_t>(c) * nf_sel;
      for (size_t ci = 0; ci < nf_sel; ++ci) {
        const size_t k = static_cast<size_t>(sel[ci]);
        const double re = wp.spec_re[k];
        const double im = wp.spec_im[k];
        s_re[ci] = re;
        s_im[ci] = im;
        pxx_c[ci] += re * re + im * im;
      }
    }
    size_t p = 0u;
    for (int i = 1; i < n_space; ++i) {
      const double *ri_row = seg_re.data() + static_cast<size_t>(i) * nf_sel;
      const double *ii_row = seg_im.data() + static_cast<size_t>(i) * nf_sel;
      for (int j = 0; j < i; ++j, ++p) {
        const double *rj_row = seg_re.data() + static_cast<size_t>(j) * nf_sel;
        const double *ij_row = seg_im.data() + static_cast<size_t>(j) * nf_sel;
        double *pre_row = pxy_re.data() + p * nf_sel;
        double *pim_row = pxy_im.data() + p * nf_sel;
        for (size_t ci = 0; ci < nf_sel; ++ci) {
          const double ri = ri_row[ci], ii = ii_row[ci];
          const double rj = rj_row[ci], ij = ij_row[ci];
          pre_row[ci] += ri * rj + ii * ij;
          pim_row[ci] += ii * rj - ri * ij;
        }
      }
    }
  }

  constexpr double kEps2 = 1e-24;
  size_t p = 0u;
  for (int i = 1; i < n_space; ++i) {
    const double *pxx_i = pxx.data() + static_cast<size_t>(i) * nf_sel;
    for (int j = 0; j < i; ++j, ++p) {
      const double *pxx_j = pxx.data() + static_cast<size_t>(j) * nf_sel;
      const double *pre_row = pxy_re.data() + p * nf_sel;
      const double *pim_row = pxy_im.data() + p * nf_sel;
      for (size_t ci = 0; ci < nf_sel; ++ci) {
        const double re_acc = pre_row[ci];
        const double im_acc = pim_row[ci];
        const double num = re_acc * re_acc + im_acc * im_acc;
        const double pi_reg = pxx_i[ci] + kEps2;
        const double pj_reg = pxx_j[ci] + kEps2;
        out_coh_sel[ci * n_pairs + p] = num / (pi_reg * pj_reg);
      }
    }
  }
}

}  // namespace detail

struct WelchPsdResult {
  int n_freq = 0;
  std::vector<double> freqs;  // length n_freq
  std::vector<double> psd;    // (n_series, n_freq) row-major
};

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

// Compute strict lower-triangle Pearson correlation vector
// (np.tril_indices(n_space, -1)) over contiguous `(n_space, len)` matrix.
inline void compute_fc_tril_slice(const double *node_traces, int n_space,
                                  int stride_t, int start_t, int len_t,
                                  double *out_tril) {
  const size_t n_pairs = pair_count_tril(n_space);
  const double nan_v = quiet_nan();
  if (n_space < 2 || len_t < 2) {
    std::fill(out_tril, out_tril + n_pairs, nan_v);
    return;
  }
  const size_t N = static_cast<size_t>(n_space);
  std::vector<double> mean(N, 0.0);
  std::vector<double> M2(N, 0.0);
  std::vector<double> C_tril(n_pairs, 0.0);
  std::vector<double> dx_pre(N, 0.0);
  std::vector<double> dx_post(N, 0.0);
  uint8_t nf = 0u;

  for (int dt = 0; dt < len_t; ++dt) {
    const int t = start_t + dt;
    const double n0 = static_cast<double>(dt);
    const double n1 = static_cast<double>(dt + 1);
    const double inv_n1 = 1.0 / n1;
    const double scale_post = n0 * inv_n1;
    for (size_t i = 0; i < N; ++i) {
      const double x =
          node_traces[i * static_cast<size_t>(stride_t) + static_cast<size_t>(t)];
      if (!std::isfinite(x)) nf = 1u;
      if (dt == 0) {
        mean[i] = x;
      } else {
        const double pre = x - mean[i];
        mean[i] += pre * inv_n1;
        const double post = pre * scale_post;
        M2[i] += pre * post;
        dx_pre[i] = pre;
        dx_post[i] = post;
        if (!std::isfinite(M2[i])) nf = 1u;
      }
    }
    if (dt > 0) {
      size_t p = 0u;
      for (size_t i = 1; i < N; ++i) {
        const double pre_i = dx_pre[i];
        for (size_t j = 0; j < i; ++j, ++p) {
          C_tril[p] += pre_i * dx_post[j];
          if (!std::isfinite(C_tril[p])) nf = 1u;
        }
      }
    }
  }
  compute_fc_tril_from_cov(n_space, static_cast<uint64_t>(len_t), M2.data(),
                           C_tril.data(), nf, out_tril);
}

// Compute sliding-window FCD summary [mean, std, q25, median, q75] over
// `(n_space, n_time)` traces.
inline void compute_fcd_summary_group(const double *node_traces, int n_space,
                                      int n_time, int win_samples,
                                      int step_samples, double *out_5) {
  const double nan_v = quiet_nan();
  for (int c = 0; c < 5; ++c) out_5[c] = nan_v;
  if (n_space < 3 || n_time < win_samples || win_samples < 2 ||
      step_samples < 1) {
    return;
  }
  const int n_win = (n_time - win_samples) / step_samples + 1;
  if (n_win < 2) return;

  for (int i = 0; i < n_space; ++i) {
    const double *row =
        node_traces + static_cast<size_t>(i) * static_cast<size_t>(n_time);
    for (int t = 0; t < n_time; ++t) {
      if (!std::isfinite(row[t])) return;
    }
  }

  const size_t n_pairs =
      static_cast<size_t>(n_space) * static_cast<size_t>(n_space - 1) / 2u;
  if (n_pairs < 2u) return;

  std::vector<double> fc_vecs(static_cast<size_t>(n_win) * n_pairs);
  std::vector<double> fc_mean(static_cast<size_t>(n_win), 0.0);
  std::vector<double> fc_inv_norm(static_cast<size_t>(n_win), 0.0);
  const double inv_p = 1.0 / static_cast<double>(n_pairs);

  for (int wk = 0; wk < n_win; ++wk) {
    double *v = fc_vecs.data() + static_cast<size_t>(wk) * n_pairs;
    compute_fc_tril_slice(node_traces, n_space, n_time, wk * step_samples,
                          win_samples, v);
    double mu = 0.0;
    for (size_t p = 0; p < n_pairs; ++p) {
      if (!std::isfinite(v[p])) return;
      mu += v[p];
    }
    mu *= inv_p;
    double ss = 0.0;
    for (size_t p = 0; p < n_pairs; ++p) {
      const double d = v[p] - mu;
      v[p] = d;
      ss += d * d;
    }
    if (!(ss > 1e-30) || !std::isfinite(ss)) return;
    fc_mean[static_cast<size_t>(wk)] = mu;
    fc_inv_norm[static_cast<size_t>(wk)] = 1.0 / std::sqrt(ss);
  }

  const size_t n_fcd =
      static_cast<size_t>(n_win) * static_cast<size_t>(n_win - 1) / 2u;
  std::vector<double> fcd_vals;
  fcd_vals.reserve(n_fcd);
  for (int a = 1; a < n_win; ++a) {
    const double *va = fc_vecs.data() + static_cast<size_t>(a) * n_pairs;
    const double inv_a = fc_inv_norm[static_cast<size_t>(a)];
    for (int b = 0; b < a; ++b) {
      const double *vb = fc_vecs.data() + static_cast<size_t>(b) * n_pairs;
      double dot = 0.0;
      for (size_t p = 0; p < n_pairs; ++p) dot += va[p] * vb[p];
      double r = dot * inv_a * fc_inv_norm[static_cast<size_t>(b)];
      if (r > 1.0) r = 1.0;
      if (r < -1.0) r = -1.0;
      fcd_vals.push_back(r);
    }
  }

  double mean = 0.0;
  for (double d : fcd_vals) mean += d;
  mean /= static_cast<double>(fcd_vals.size());
  double var = 0.0;
  for (double d : fcd_vals) {
    const double dv = d - mean;
    var += dv * dv;
  }
  var /= static_cast<double>(fcd_vals.size());
  std::sort(fcd_vals.begin(), fcd_vals.end());

  const int nf_int = static_cast<int>(fcd_vals.size());
  out_5[0] = mean;
  out_5[1] = std::sqrt(var > 0.0 ? var : 0.0);
  out_5[2] = sorted_percentile_linear(fcd_vals.data(), nf_int, 25.0);
  out_5[3] = sorted_median(fcd_vals.data(), nf_int);
  out_5[4] = sorted_percentile_linear(fcd_vals.data(), nf_int, 75.0);
}

// Compute Discrete Hilbert Transform Kuramoto order parameter [mean_R, std_R]
// over `(n_space, n_time)` traces, reusing `dft_plan` of length `n_time`.
inline void compute_kuramoto_group(const double *node_traces, int n_space,
                                   int n_time, ArbitraryRealDftPlan &dft_plan,
                                   double *out_2) {
  const double nan_v = quiet_nan();
  out_2[0] = nan_v;
  out_2[1] = nan_v;
  if (n_space < 2 || n_time < 2) return;

  for (int i = 0; i < n_space; ++i) {
    const double *row =
        node_traces + static_cast<size_t>(i) * static_cast<size_t>(n_time);
    for (int t = 0; t < n_time; ++t) {
      if (!std::isfinite(row[t])) return;
    }
  }

  const size_t T = static_cast<size_t>(n_time);
  const int n_freq = n_time / 2 + 1;
  std::vector<double> centered(T);
  std::vector<double> spec_re(static_cast<size_t>(n_freq));
  std::vector<double> spec_im(static_cast<size_t>(n_freq));
  std::vector<double> H_re(T, 0.0);
  std::vector<double> H_im(T, 0.0);
  std::vector<double> ana_re(T);
  std::vector<double> ana_im(T);
  std::vector<double> sum_cos(T, 0.0);
  std::vector<double> sum_sin(T, 0.0);

  const double inv_t = 1.0 / static_cast<double>(n_time);
  const int half_exclusive =
      ((n_time & 1) == 0) ? (n_time / 2) : ((n_time + 1) / 2);

  for (int i = 0; i < n_space; ++i) {
    const double *row = node_traces + static_cast<size_t>(i) * T;
    double mu = 0.0;
    for (int t = 0; t < n_time; ++t) mu += row[t];
    mu *= inv_t;
    double energy = 0.0;
    for (int t = 0; t < n_time; ++t) {
      const double dv = row[t] - mu;
      centered[static_cast<size_t>(t)] = dv;
      energy += dv * dv;
    }
    const double thresh =
        1e-30 * std::max(1.0, static_cast<double>(n_time) * mu * mu);
    if (!(energy > thresh) || !std::isfinite(energy)) {
      return;  // out_2 stays {NaN, NaN} on zero-variance constant trace
    }
    dft_plan.rfft(centered.data(), spec_re.data(), spec_im.data());

    std::fill(H_re.begin(), H_re.end(), 0.0);
    std::fill(H_im.begin(), H_im.end(), 0.0);
    H_re[0] = spec_re[0];
    H_im[0] = 0.0;
    for (int k = 1; k < half_exclusive; ++k) {
      H_re[static_cast<size_t>(k)] = 2.0 * spec_re[static_cast<size_t>(k)];
      H_im[static_cast<size_t>(k)] = 2.0 * spec_im[static_cast<size_t>(k)];
    }
    if ((n_time & 1) == 0) {
      const int nyq = n_time / 2;
      H_re[static_cast<size_t>(nyq)] = spec_re[static_cast<size_t>(nyq)];
      H_im[static_cast<size_t>(nyq)] = 0.0;
    }
    dft_plan.cfft(H_re.data(), H_im.data(), ana_re.data(), ana_im.data(), true);

    for (size_t t = 0; t < T; ++t) {
      const double phi = std::atan2(ana_im[t], ana_re[t]);
      sum_cos[t] += std::cos(phi);
      sum_sin[t] += std::sin(phi);
    }
  }

  const double inv_n = 1.0 / static_cast<double>(n_space);
  double mean_r = 0.0;
  std::vector<double> R(T);
  for (size_t t = 0; t < T; ++t) {
    const double rt = std::hypot(sum_cos[t], sum_sin[t]) * inv_n;
    R[t] = rt;
    mean_r += rt;
  }
  mean_r *= inv_t;
  double var_r = 0.0;
  for (size_t t = 0; t < T; ++t) {
    const double dr = R[t] - mean_r;
    var_r += dr * dr;
  }
  var_r *= inv_t;
  out_2[0] = mean_r;
  out_2[1] = std::sqrt(var_r > 0.0 ? var_r : 0.0);
}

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
        double ssq = 0.0;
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
          ssq += x * x;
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

}  // namespace detail

template <typename T>
std::vector<BatchFeatureOutput> compute_batch_features_nd(
    const T *ts, int n_outer, int n_space, int n_modes, int n_time,
    const std::vector<std::string> &raw_names,
    const FeatureParams &params = FeatureParams{},
    const double *times_ms = nullptr) {
  std::vector<std::string> names;
  names.reserve(raw_names.size());
  for (const auto &raw_name : raw_names) {
    names.push_back(tvb::ir::FeatureRegistry::instance().canonicalize(raw_name));
  }
  if (n_outer < 0 || n_space < 0 || n_modes <= 0 || n_time < 0) {
    throw std::invalid_argument(
        "compute_batch_features_nd: invalid dimensions");
  }
  if (params.order < 0) {
    throw std::invalid_argument(
        "compute_batch_features_nd: order must be >= 0");
  }
  validate_feature_params(params, n_space);

  const int n_sp_eff = effective_spatial_count(params, n_space);
  const size_t n_pairs_eff = detail::pair_count_tril(n_sp_eff);
  if (n_pairs_eff > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "compute_batch_features_nd: n_pairs_eff exceeds INT_MAX");
  }

  bool need_t1 = false;
  bool need_peaks = false;
  bool need_fc = false;
  uint32_t order_mask = 0;
  bool need_welch_psd = false;
  bool need_coh = false;
  bool need_fcd = false;
  bool need_kura = false;
  bool need_stft = false;
  for (const auto &name : names) {
    if (!detail::is_known_feature(name)) {
      throw std::invalid_argument("compute_batch_features_nd: unknown feature '" +
                                  name + "'");
    }
    if (name == "moments" && params.order > 4) {
      throw std::invalid_argument(
          "compute_batch_features_nd: moments order must be <= 4");
    }
    if (name == "spectrum_moments" && params.order > 64) {
      throw std::invalid_argument(
          "compute_batch_features_nd: spectrum_moments order must be <= 64");
    }
    if (name == "entropy" && params.bins <= 0) {
      throw std::invalid_argument(
          "compute_batch_features_nd: entropy bins must be > 0");
    }
    if ((detail::is_welch_feature(name) || detail::is_coherence_feature(name) ||
         name == "stft_tokens") &&
        (!(params.fs > 0.0) || !std::isfinite(params.fs))) {
      throw std::invalid_argument(
          "compute_batch_features_nd: spectral/stft features require fs > 0");
    }
    if (name == "fc_sc_corr" && !params.sc_tril.empty() && n_pairs_eff > 0u &&
        params.sc_tril.size() != n_pairs_eff) {
      throw std::invalid_argument(
          "compute_batch_features_nd: sc_tril size does not match "
          "n_space * (n_space - 1) / 2");
    }

    if (OnlineFeatureAccum<1>::is_online_feature(name)) {
      need_t1 = true;
    } else if (detail::is_peak_feature(name)) {
      need_peaks = true;
    } else if (detail::is_fc_feature(name)) {
      need_fc = true;
    } else if (name == "median") {
      order_mask |= ORDER_MEDIAN;
    } else if (name == "mad") {
      order_mask |= ORDER_MAD;
    } else if (name == "median_abs_dev") {
      order_mask |= ORDER_MEDIAN_ABS_DEV;
    } else if (name == "iqr") {
      order_mask |= ORDER_IQR;
    } else if (name == "entropy") {
      order_mask |= ORDER_ENTROPY;
    } else if (detail::is_welch_feature(name)) {
      need_welch_psd = true;
    } else if (detail::is_coherence_feature(name)) {
      need_coh = true;
    } else if (name == "fcd_summary") {
      need_fcd = true;
    } else if (name == "kuramoto_sync") {
      need_kura = true;
    } else if (name == "stft_tokens") {
      need_stft = true;
    }
  }
  const bool need_welch = need_welch_psd || need_coh;

  const bool has_windows = !params.windows_ms.empty();
  const int n_win =
      has_windows ? static_cast<int>(params.windows_ms.size()) : 1;
  const size_t ns_eff = detail::checked_mul(
      detail::checked_mul(static_cast<size_t>(n_outer),
                          static_cast<size_t>(n_sp_eff),
                          "compute_batch_features_nd: ns_eff"),
      static_cast<size_t>(n_modes), "compute_batch_features_nd: ns_eff");
  const size_t ng = detail::checked_mul(
      static_cast<size_t>(n_outer), static_cast<size_t>(n_modes),
      "compute_batch_features_nd: ng");
  const double nan_v = quiet_nan();

  // Build per-window sample indices and timestamps in ms.
  std::vector<std::vector<int>> win_indices(static_cast<size_t>(n_win));
  std::vector<std::vector<double>> win_times(static_cast<size_t>(n_win));
  const double dt_ms =
      (std::isfinite(params.fs) && params.fs > 0.0) ? (1000.0 / params.fs) : 1.0;
  for (int w = 0; w < n_win; ++w) {
    const double start_ms =
        has_windows ? std::max(params.burn_in_ms,
                               params.windows_ms[static_cast<size_t>(w)].first)
                    : params.burn_in_ms;
    const double end_ms =
        has_windows ? params.windows_ms[static_cast<size_t>(w)].second
                    : std::numeric_limits<double>::infinity();
    for (int t = 0; t < n_time; ++t) {
      const double tm =
          (times_ms != nullptr) ? times_ms[t] : (static_cast<double>(t) * dt_ms);
      if (tm >= start_ms && tm < end_ms) {
        win_indices[static_cast<size_t>(w)].push_back(t);
        win_times[static_cast<size_t>(w)].push_back(tm);
      }
    }
  }

  // Determine uniform Welch n_freq and STFT token dimensions across windows.
  int max_welch_nfreq = 0;
  int max_welch_nsel = 0;
  std::vector<double> master_welch_freqs;
  std::vector<double> master_welch_sel_freqs;
  std::vector<std::vector<int>> win_welch_sel(static_cast<size_t>(n_win));
  if (need_welch) {
    for (int w = 0; w < n_win; ++w) {
      const int T_w = static_cast<int>(win_indices[static_cast<size_t>(w)].size());
      if (T_w > 0) {
        detail::WelchPlan wp;
        wp.init(T_w, params.fs, params.welch_nperseg, params.welch_noverlap);
        if (wp.n_freq > max_welch_nfreq) {
          max_welch_nfreq = wp.n_freq;
          master_welch_freqs = wp.freqs;
        }
        auto sel = wp.selected_freq_indices(params.has_band, params.lo, params.hi);
        if (static_cast<int>(sel.size()) > max_welch_nsel) {
          max_welch_nsel = static_cast<int>(sel.size());
          master_welch_sel_freqs.clear();
          master_welch_sel_freqs.reserve(sel.size());
          for (int k : sel) {
            master_welch_sel_freqs.push_back(wp.freqs[static_cast<size_t>(k)]);
          }
        }
        win_welch_sel[static_cast<size_t>(w)] = std::move(sel);
      }
    }
  }

  detail::StftPlan stft_plan;
  int max_stft_tokens = 0;
  int stft_n_f_tok = 0;
  std::vector<double> stft_freqs;
  if (need_stft) {
    stft_plan.init(params.stft_win_samples, params.stft_hop_samples, params.fs,
                   params.stft_f_max_hz);
    stft_n_f_tok = stft_plan.n_f_tok;
    stft_freqs = stft_plan.freqs;
    for (int w = 0; w < n_win; ++w) {
      const int T_w = static_cast<int>(win_indices[static_cast<size_t>(w)].size());
      const int nt = stft_plan.num_tokens(T_w);
      if (nt > max_stft_tokens) max_stft_tokens = nt;
    }
  }
  const size_t d_tok_sz = detail::checked_mul(
      ns_eff, static_cast<size_t>(std::max(0, stft_n_f_tok)),
      "compute_batch_features_nd: d_tok");
  if (d_tok_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error("compute_batch_features_nd: d_tok exceeds INT_MAX");
  }
  const int d_tok = static_cast<int>(d_tok_sz);

  // Allocate outputs in caller's exact name order.
  std::vector<BatchFeatureOutput> outs(names.size());
  std::vector<size_t> win_strides(names.size(), 0u);
  for (size_t fi = 0; fi < names.size(); ++fi) {
    const std::string &name = names[fi];
    BatchFeatureOutput &out = outs[fi];
    out.name = name;
    out.has_windows = has_windows;
    out.n_windows = n_win;
    const detail::FeatureLayout fl = detail::resolve_feature_layout(
        name, params.order, n_sp_eff, n_pairs_eff, ns_eff, ng, max_welch_nfreq,
        max_welch_nsel, stft_n_f_tok, max_stft_tokens, d_tok);
    out.is_multi_component = fl.is_multi_component;
    out.is_stft_tokens = fl.is_stft_tokens;
    out.is_pair_feature = fl.is_pair_feature;
    out.n_components = fl.n_components;
    out.n_freq = fl.n_freq;
    out.n_space_out = fl.n_space_out;
    out.n_tokens = fl.n_tokens;
    out.d_tok = fl.d_tok;
    if (fl.is_psd_raw) {
      out.freqs = master_welch_freqs;
    } else if (name == "welch_psd" || name == "spectral_coherence") {
      out.freqs = master_welch_sel_freqs;
    } else if (fl.is_stft_tokens) {
      out.freqs = stft_freqs;
    }
    win_strides[fi] = fl.per_win;
    const size_t total_elems = detail::checked_mul(
        static_cast<size_t>(n_win), fl.per_win,
        "compute_batch_features_nd: output elems");
    out.data.assign(total_elems, nan_v);
  }

  std::vector<double> win_buf;
  std::vector<double> s_mean, s_M2, s_M3, s_M4, s_min, s_max, s_abs, s_sq,
      s_tx, s_zc, s_trapz;
  std::vector<uint8_t> s_nf;
  std::vector<double> p_first, p_last;
  std::vector<int64_t> p_count;
  std::vector<uint8_t> p_nf;
  std::vector<double> group_traces;

  constexpr double kSciPyRes = 1e-15;
  const double dt_samp =
      (std::isfinite(params.fs) && params.fs > 0.0) ? (1.0 / params.fs) : 1.0;
  const double half_dt = 0.5 * dt_samp;

  for (int w = 0; w < n_win; ++w) {
    const auto &widx = win_indices[static_cast<size_t>(w)];
    const auto &wtms = win_times[static_cast<size_t>(w)];
    const int T_w = static_cast<int>(widx.size());
    if (T_w == 0) continue;  // Outputs stay NaN (0-length window)

    detail::extract_spatial_reduced_window(ts, n_outer, n_space, n_modes,
                                           n_time, widx, params, win_buf);
    const double *wptr = win_buf.empty() ? nullptr : win_buf.data();

    // 1. Tier-1 single pass over window
    if (need_t1 && ns_eff > 0u) {
      s_mean.assign(ns_eff, 0.0);
      s_M2.assign(ns_eff, 0.0);
      s_M3.assign(ns_eff, 0.0);
      s_M4.assign(ns_eff, 0.0);
      s_min.assign(ns_eff, 0.0);
      s_max.assign(ns_eff, 0.0);
      s_abs.assign(ns_eff, 0.0);
      s_sq.assign(ns_eff, 0.0);
      s_tx.assign(ns_eff, 0.0);
      s_zc.assign(ns_eff, 0.0);
      s_trapz.assign(ns_eff, 0.0);
      s_nf.assign(ns_eff, 0u);
      for (size_t si = 0; si < ns_eff; ++si) {
        const double *row = wptr + si * static_cast<size_t>(T_w);
        const double x0 = row[0];
        const double x0_sq = x0 * x0;
        uint8_t nf =
            static_cast<uint8_t>(!std::isfinite(x0) || !std::isfinite(x0_sq));
        double mu = x0, m2 = 0.0, m3 = 0.0, m4 = 0.0;
        double mn = x0, mx = x0, sab = std::fabs(x0), ssq = x0_sq;
        double stx = 0.0, zc = 0.0, trapz = 0.0, px = x0;
        for (int t = 1; t < T_w; ++t) {
          const double x = row[t];
          if (!std::isfinite(x)) nf = 1u;
          const double n0 = static_cast<double>(t);
          const double n1 = static_cast<double>(t + 1);
          const double delta = x - mu;
          const double delta_n = delta / n1;
          const double delta_n2 = delta_n * delta_n;
          const double term1 = delta * delta_n * n0;
          mu += delta_n;
          m4 += term1 * delta_n2 * (n1 * n1 - 3.0 * n1 + 3.0) +
                6.0 * delta_n2 * m2 - 4.0 * delta_n * m3;
          m3 += term1 * delta_n * (n1 - 2.0) - 3.0 * delta_n * m2;
          m2 += term1;
          if (x < mn) mn = x;
          if (x > mx) mx = x;
          sab += std::fabs(x);
          ssq += x * x;
          stx += static_cast<double>(t) * x;
          if (std::signbit(px) != std::signbit(x)) zc += 1.0;
          trapz += (px + x) * half_dt;
          px = x;
        }
        if (!std::isfinite(m2) || !std::isfinite(m3) || !std::isfinite(m4) ||
            !std::isfinite(ssq)) {
          nf = 1u;
        }
        s_nf[si] = nf;
        s_mean[si] = mu;
        s_M2[si] = m2;
        s_M3[si] = m3;
        s_M4[si] = m4;
        s_min[si] = mn;
        s_max[si] = mx;
        s_abs[si] = sab;
        s_sq[si] = ssq;
        s_tx[si] = stx;
        s_zc[si] = zc;
        s_trapz[si] = trapz;
      }
    }

    // 1b. Peak features pass over window
    if (need_peaks && ns_eff > 0u) {
      p_count.assign(ns_eff, 0);
      p_first.assign(ns_eff, nan_v);
      p_last.assign(ns_eff, nan_v);
      p_nf.assign(ns_eff, 0u);
      for (size_t si = 0; si < ns_eff; ++si) {
        const double *row = wptr + si * static_cast<size_t>(T_w);
        uint8_t nf = 0u;
        for (int t = 0; t < T_w; ++t) {
          if (!std::isfinite(row[t]) || !std::isfinite(wtms[static_cast<size_t>(t)])) {
            nf = 1u;
            break;
          }
        }
        p_nf[si] = nf;
        if (nf || T_w < 3) continue;
        for (int t = 2; t < T_w; ++t) {
          const double xm2 = row[t - 2];
          const double xm1 = row[t - 1];
          const double x = row[t];
          if (xm2 < xm1 && xm1 >= x && xm1 >= params.peak_threshold) {
            const double tp = wtms[static_cast<size_t>(t - 1)];
            if (p_count[si] == 0) {
              p_count[si] = 1;
              p_first[si] = tp;
              p_last[si] = tp;
            } else if (tp - p_last[si] >= params.peak_min_distance_ms) {
              p_count[si] += 1;
              p_last[si] = tp;
            }
          }
        }
      }
    }

    // 1c. FC features per `(outer, mode)`
    std::vector<double> all_fc_tril;
    if (need_fc && ng > 0u && n_pairs_eff > 0u) {
      all_fc_tril.assign(ng * n_pairs_eff, nan_v);
      group_traces.resize(static_cast<size_t>(n_sp_eff) *
                          static_cast<size_t>(T_w));
      for (int o = 0; o < n_outer; ++o) {
        for (int m = 0; m < n_modes; ++m) {
          for (int i = 0; i < n_sp_eff; ++i) {
            const size_t s =
                (static_cast<size_t>(o) * static_cast<size_t>(n_sp_eff) +
                 static_cast<size_t>(i)) *
                    static_cast<size_t>(n_modes) +
                static_cast<size_t>(m);
            std::memcpy(group_traces.data() +
                            static_cast<size_t>(i) * static_cast<size_t>(T_w),
                        wptr + s * static_cast<size_t>(T_w),
                        static_cast<size_t>(T_w) * sizeof(double));
          }
          const size_t g =
              static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
              static_cast<size_t>(m);
          detail::compute_fc_tril_slice(
              group_traces.data(), n_sp_eff, T_w, 0, T_w,
              all_fc_tril.data() + g * n_pairs_eff);
        }
      }
    }

    // 2a. Order stats
    OrderStatsResult ord_res;
    if (order_mask != 0 && ns_eff > 0u) {
      ord_res = compute_order_stats(wptr, static_cast<int>(ns_eff), T_w,
                                    params.bins, order_mask);
    }

    // 2b. Welch PSD
    WelchPsdResult welch_res;
    if (need_welch_psd && ns_eff > 0u) {
      welch_res = compute_welch_psd(wptr, static_cast<int>(ns_eff), T_w,
                                    params.fs, params.welch_nperseg,
                                    params.welch_noverlap);
    }

    // 2b-coh. Welch cross-spectral coherence (reused by spectral_coherence & band_coherence)
    const auto &sel_w = win_welch_sel[static_cast<size_t>(w)];
    std::vector<double> all_coh_grp;
    if (need_coh && n_sp_eff >= 2 && n_pairs_eff > 0u && !sel_w.empty()) {
      detail::WelchPlan coh_wp;
      coh_wp.init(T_w, params.fs, params.welch_nperseg, params.welch_noverlap);
      const size_t n_sel_w = sel_w.size();
      const size_t grp_coh_elems = detail::checked_mul(
          n_sel_w, n_pairs_eff, "compute_batch_features_nd: grp_coh_elems");
      all_coh_grp.assign(
          detail::checked_mul(ng, grp_coh_elems,
                              "compute_batch_features_nd: all_coh_grp"),
          nan_v);
      group_traces.resize(detail::checked_mul(
          static_cast<size_t>(n_sp_eff), static_cast<size_t>(T_w),
          "compute_batch_features_nd: coh group_traces"));
      for (int o = 0; o < n_outer; ++o) {
        for (int m = 0; m < n_modes; ++m) {
          for (int i = 0; i < n_sp_eff; ++i) {
            const size_t s =
                (static_cast<size_t>(o) * static_cast<size_t>(n_sp_eff) +
                 static_cast<size_t>(i)) *
                    static_cast<size_t>(n_modes) +
                static_cast<size_t>(m);
            std::memcpy(group_traces.data() +
                            static_cast<size_t>(i) * static_cast<size_t>(T_w),
                        wptr + s * static_cast<size_t>(T_w),
                        static_cast<size_t>(T_w) * sizeof(double));
          }
          const size_t g =
              static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
              static_cast<size_t>(m);
          detail::compute_welch_coherence_group(
              group_traces.data(), n_sp_eff, T_w, coh_wp, sel_w,
              all_coh_grp.data() + g * grp_coh_elems);
        }
      }
    }

    // 2c. Kuramoto DFT plan reuse across (outer, mode)
    detail::ArbitraryRealDftPlan kura_plan;
    if (need_kura && T_w >= 2 && n_sp_eff >= 2) {
      kura_plan.init(T_w);
    }

    // Write window `w` slice into outputs
    const double inv_n = 1.0 / static_cast<double>(T_w);
    for (size_t fi = 0; fi < names.size(); ++fi) {
      const std::string &name = names[fi];
      BatchFeatureOutput &out = outs[fi];
      double *w_out =
          out.data.data() + static_cast<size_t>(w) * win_strides[fi];

      if (name == "temporal_moments") {
        if (ns_eff > 0u) {
          constexpr double kEps2 = 1e-12;
          for (size_t i = 0; i < ns_eff; ++i) {
            if (s_nf[i]) continue;
            const double m2 = s_M2[i] * inv_n;
            const double m3 = s_M3[i] * inv_n;
            const double m4 = s_M4[i] * inv_n;
            const double v_reg = m2 + kEps2;
            const double sig = std::sqrt(v_reg);
            const double pwr = s_sq[i] * inv_n;
            w_out[i] = s_mean[i];
            w_out[ns_eff + i] = sig;
            w_out[2 * ns_eff + i] = m3 / (v_reg * sig);
            w_out[3 * ns_eff + i] = m4 / (v_reg * v_reg) - 3.0;
            w_out[4 * ns_eff + i] = std::log(pwr + kEps2);
          }
        }
      } else if (name == "moments") {
        if (ns_eff > 0u) {
          for (size_t i = 0; i < ns_eff; ++i) {
            if (s_nf[i]) continue;
            w_out[i] = 1.0;
            if (params.order >= 1) w_out[ns_eff + i] = 0.0;
            if (params.order >= 2) w_out[2 * ns_eff + i] = s_M2[i] * inv_n;
            if (params.order >= 3) w_out[3 * ns_eff + i] = s_M3[i] * inv_n;
            if (params.order >= 4) w_out[4 * ns_eff + i] = s_M4[i] * inv_n;
          }
        }
      } else if (OnlineFeatureAccum<1>::is_online_feature(name)) {
        if (ns_eff > 0u) {
          if (name == "mean" || name == "auc") {
            for (size_t i = 0; i < ns_eff; ++i)
              if (!s_nf[i]) w_out[i] = s_mean[i];
          } else if (name == "var") {
            for (size_t i = 0; i < ns_eff; ++i)
              if (!s_nf[i]) w_out[i] = s_M2[i] * inv_n;
          } else if (name == "std") {
            for (size_t i = 0; i < ns_eff; ++i) {
              if (!s_nf[i]) {
                const double v = s_M2[i] * inv_n;
                w_out[i] = std::sqrt(v > 0.0 ? v : 0.0);
              }
            }
          } else if (name == "min") {
            for (size_t i = 0; i < ns_eff; ++i)
              if (!s_nf[i]) w_out[i] = s_min[i];
          } else if (name == "max") {
            for (size_t i = 0; i < ns_eff; ++i)
              if (!s_nf[i]) w_out[i] = s_max[i];
          } else if (name == "rms") {
            for (size_t i = 0; i < ns_eff; ++i)
              if (!s_nf[i]) w_out[i] = std::sqrt(s_sq[i] * inv_n);
          } else if (name == "abs_energy") {
            for (size_t i = 0; i < ns_eff; ++i)
              if (!s_nf[i]) w_out[i] = s_sq[i];
          } else if (name == "average_power") {
            for (size_t i = 0; i < ns_eff; ++i)
              if (!s_nf[i]) w_out[i] = s_sq[i] * inv_n;
          } else if (name == "log_power") {
            for (size_t i = 0; i < ns_eff; ++i)
              if (!s_nf[i]) w_out[i] = std::log(s_sq[i] * inv_n + 1e-12);
          } else if (name == "auc_trapz") {
            for (size_t i = 0; i < ns_eff; ++i)
              if (!s_nf[i]) w_out[i] = s_trapz[i];
          } else if (name == "zero_crossing") {
            for (size_t i = 0; i < ns_eff; ++i)
              if (!s_nf[i]) w_out[i] = s_zc[i];
          } else if (name == "burstiness") {
            for (size_t i = 0; i < ns_eff; ++i) {
              if (!s_nf[i]) {
                const double mu = s_mean[i];
                const double v = s_M2[i] * inv_n;
                const double sig = std::sqrt(v > 0.0 ? v : 0.0);
                const double den = mu + sig;
                w_out[i] = (den == 0.0) ? 0.0 : (sig - mu) / den;
              }
            }
          } else if (name == "skewness") {
            if (T_w > 1) {
              for (size_t i = 0; i < ns_eff; ++i) {
                if (!s_nf[i]) {
                  const double m2 = s_M2[i] * inv_n;
                  const double m3 = s_M3[i] * inv_n;
                  const double thr = kSciPyRes * s_mean[i];
                  if (m2 > thr * thr) {
                    w_out[i] = m3 / (m2 * std::sqrt(m2));
                  }
                }
              }
            }
          } else if (name == "kurtosis") {
            if (T_w > 1) {
              for (size_t i = 0; i < ns_eff; ++i) {
                if (!s_nf[i]) {
                  const double m2 = s_M2[i] * inv_n;
                  const double m4 = s_M4[i] * inv_n;
                  const double thr = kSciPyRes * s_mean[i];
                  if (m2 > thr * thr) {
                    w_out[i] = m4 / (m2 * m2) - 3.0;
                  }
                }
              }
            }
          } else if (name == "centroid" || name == "temporal_centroid") {
            for (size_t i = 0; i < ns_eff; ++i) {
              if (!s_nf[i]) {
                const double sabs = s_abs[i];
                w_out[i] = (sabs == 0.0) ? 0.0 : (s_tx[i] / sabs);
              }
            }
          }
        }
      } else if (name == "n_peaks") {
        for (size_t i = 0; i < ns_eff; ++i) {
          if (!p_nf[i]) w_out[i] = static_cast<double>(p_count[i]);
        }
      } else if (name == "first_peak_time") {
        for (size_t i = 0; i < ns_eff; ++i) {
          if (!p_nf[i] && p_count[i] >= 1) w_out[i] = p_first[i];
        }
      } else if (name == "mean_ibi") {
        for (size_t i = 0; i < ns_eff; ++i) {
          if (!p_nf[i] && p_count[i] >= 2) {
            w_out[i] =
                (p_last[i] - p_first[i]) / static_cast<double>(p_count[i] - 1);
          }
        }
      } else if (name == "fc_tril") {
        if (n_pairs_eff > 0u) {
          for (int o = 0; o < n_outer; ++o) {
            for (int m = 0; m < n_modes; ++m) {
              const size_t g =
                  static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
                  static_cast<size_t>(m);
              const double *src = all_fc_tril.data() + g * n_pairs_eff;
              for (size_t p = 0; p < n_pairs_eff; ++p) {
                w_out[(static_cast<size_t>(o) * n_pairs_eff + p) *
                          static_cast<size_t>(n_modes) +
                      static_cast<size_t>(m)] = src[p];
              }
            }
          }
        }
      } else if (name == "fc_fisher_z") {
        if (n_pairs_eff > 0u) {
          std::vector<double> z_tmp(n_pairs_eff);
          for (int o = 0; o < n_outer; ++o) {
            for (int m = 0; m < n_modes; ++m) {
              const size_t g =
                  static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
                  static_cast<size_t>(m);
              detail::fc_tril_to_fisher_z(all_fc_tril.data() + g * n_pairs_eff,
                                          n_pairs_eff, z_tmp.data(),
                                          params.fc_shrinkage);
              for (size_t p = 0; p < n_pairs_eff; ++p) {
                w_out[(static_cast<size_t>(o) * n_pairs_eff + p) *
                          static_cast<size_t>(n_modes) +
                      static_cast<size_t>(m)] = z_tmp[p];
              }
            }
          }
        }
      } else if (name == "fc_eigenspectrum") {
        if (n_sp_eff >= 2 && n_pairs_eff > 0u) {
          std::vector<double> eig_tmp(static_cast<size_t>(n_sp_eff));
          for (int o = 0; o < n_outer; ++o) {
            for (int m = 0; m < n_modes; ++m) {
              const size_t g =
                  static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
                  static_cast<size_t>(m);
              detail::fc_tril_to_eigenspectrum(
                  n_sp_eff, all_fc_tril.data() + g * n_pairs_eff,
                  eig_tmp.data());
              for (int i = 0; i < n_sp_eff; ++i) {
                w_out[(static_cast<size_t>(o) * static_cast<size_t>(n_sp_eff) +
                       static_cast<size_t>(i)) *
                          static_cast<size_t>(n_modes) +
                      static_cast<size_t>(m)] = eig_tmp[static_cast<size_t>(i)];
              }
            }
          }
        }
      } else if (name == "fc_summary") {
        if (n_pairs_eff > 0u) {
          for (size_t g = 0; g < ng; ++g) {
            double sum5[5];
            detail::fc_tril_to_summary(
                n_sp_eff, all_fc_tril.data() + g * n_pairs_eff, sum5);
            for (int c = 0; c < 5; ++c) {
              w_out[static_cast<size_t>(c) * ng + g] = sum5[c];
            }
          }
        }
      } else if (name == "fc_sc_corr") {
        if (n_pairs_eff > 0u) {
          for (size_t g = 0; g < ng; ++g) {
            w_out[g] = detail::fc_tril_sc_corr(
                n_sp_eff, all_fc_tril.data() + g * n_pairs_eff, params.sc_tril);
          }
        }
      } else if (name == "median" && ns_eff > 0u) {
        std::memcpy(w_out, ord_res.median.data(), ns_eff * sizeof(double));
      } else if (name == "mad" && ns_eff > 0u) {
        std::memcpy(w_out, ord_res.mad.data(), ns_eff * sizeof(double));
      } else if (name == "median_abs_dev" && ns_eff > 0u) {
        std::memcpy(w_out, ord_res.median_abs_dev.data(),
                    ns_eff * sizeof(double));
      } else if (name == "iqr" && ns_eff > 0u) {
        std::memcpy(w_out, ord_res.iqr.data(), ns_eff * sizeof(double));
      } else if (name == "entropy" && ns_eff > 0u) {
        std::memcpy(w_out, ord_res.entropy.data(), ns_eff * sizeof(double));
      } else if (name == "psd_raw") {
        const int nf = welch_res.n_freq;
        if (nf > 0 && ns_eff > 0u) {
          for (size_t s = 0; s < ns_eff; ++s) {
            std::memcpy(
                w_out + s * static_cast<size_t>(max_welch_nfreq),
                welch_res.psd.data() + s * static_cast<size_t>(nf),
                static_cast<size_t>(nf) * sizeof(double));
          }
        }
      } else if (name == "welch_psd") {
        const int nf = welch_res.n_freq;
        if (nf > 0 && ns_eff > 0u && !sel_w.empty()) {
          for (size_t s = 0; s < ns_eff; ++s) {
            const double *p = welch_res.psd.data() + s * static_cast<size_t>(nf);
            bool all_finite = true;
            for (int k = 0; k < nf; ++k) {
              if (!std::isfinite(p[k])) {
                all_finite = false;
                break;
              }
            }
            if (!all_finite) continue;
            for (size_t ci = 0; ci < sel_w.size(); ++ci) {
              const double pv = p[static_cast<size_t>(sel_w[ci])];
              w_out[ci * ns_eff + s] =
                  params.welch_log ? std::log(pv + 1e-12) : pv;
            }
          }
        }
      } else if (name == "spectral_centroid") {
        const int nf = welch_res.n_freq;
        if (nf > 0 && ns_eff > 0u && !sel_w.empty()) {
          for (size_t s = 0; s < ns_eff; ++s) {
            const double *p = welch_res.psd.data() + s * static_cast<size_t>(nf);
            bool all_finite = true;
            for (int k = 0; k < nf; ++k) {
              if (!std::isfinite(p[k])) {
                all_finite = false;
                break;
              }
            }
            if (!all_finite) continue;
            double total = 0.0, fsum = 0.0;
            for (int k : sel_w) {
              const double pk = p[static_cast<size_t>(k)];
              total += pk;
              fsum += welch_res.freqs[static_cast<size_t>(k)] * pk;
            }
            if (!std::isfinite(total) || !std::isfinite(fsum)) continue;
            const double val = (total == 0.0) ? 0.0 : (fsum / total);
            if (std::isfinite(val)) {
              w_out[s] = val;
            }
          }
        }
      } else if (name == "soft_peak_freq") {
        const int nf = welch_res.n_freq;
        if (nf > 0 && ns_eff > 0u && !sel_w.empty()) {
          for (size_t s = 0; s < ns_eff; ++s) {
            const double *p = welch_res.psd.data() + s * static_cast<size_t>(nf);
            bool all_finite = true;
            for (int k = 0; k < nf; ++k) {
              if (!std::isfinite(p[k])) {
                all_finite = false;
                break;
              }
            }
            if (!all_finite) continue;
            double max_p = p[static_cast<size_t>(sel_w[0])];
            for (size_t ci = 1; ci < sel_w.size(); ++ci) {
              max_p = std::max(max_p, p[static_cast<size_t>(sel_w[ci])]);
            }
            double w_sum = 0.0, f_sum = 0.0;
            for (int k : sel_w) {
              const double wk = std::exp(
                  (p[static_cast<size_t>(k)] - max_p) / params.soft_peak_temp);
              w_sum += wk;
              f_sum += wk * welch_res.freqs[static_cast<size_t>(k)];
            }
            if (w_sum > 0.0 && std::isfinite(f_sum)) {
              w_out[s] = f_sum / w_sum;
            }
          }
        }
      } else if (name == "spectral_coherence") {
        const size_t n_sel_w = sel_w.size();
        if (n_pairs_eff > 0u && n_sel_w > 0u && !all_coh_grp.empty()) {
          for (int o = 0; o < n_outer; ++o) {
            for (int m = 0; m < n_modes; ++m) {
              const size_t g =
                  static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
                  static_cast<size_t>(m);
              const double *src =
                  all_coh_grp.data() + g * (n_sel_w * n_pairs_eff);
              for (size_t ci = 0; ci < n_sel_w; ++ci) {
                for (size_t p = 0; p < n_pairs_eff; ++p) {
                  w_out[ci * (ng * n_pairs_eff) +
                        (static_cast<size_t>(o) * n_pairs_eff + p) *
                            static_cast<size_t>(n_modes) +
                        static_cast<size_t>(m)] = src[ci * n_pairs_eff + p];
                }
              }
            }
          }
        }
      } else if (name == "band_coherence") {
        const size_t n_sel_w = sel_w.size();
        if (n_pairs_eff > 0u && n_sel_w > 0u && !all_coh_grp.empty()) {
          const double inv_sel = 1.0 / static_cast<double>(n_sel_w);
          for (int o = 0; o < n_outer; ++o) {
            for (int m = 0; m < n_modes; ++m) {
              const size_t g =
                  static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
                  static_cast<size_t>(m);
              const double *src =
                  all_coh_grp.data() + g * (n_sel_w * n_pairs_eff);
              for (size_t p = 0; p < n_pairs_eff; ++p) {
                bool ok = true;
                double acc = 0.0;
                for (size_t ci = 0; ci < n_sel_w; ++ci) {
                  const double v = src[ci * n_pairs_eff + p];
                  if (!std::isfinite(v)) {
                    ok = false;
                    break;
                  }
                  acc += v;
                }
                if (ok) {
                  w_out[(static_cast<size_t>(o) * n_pairs_eff + p) *
                            static_cast<size_t>(n_modes) +
                        static_cast<size_t>(m)] = acc * inv_sel;
                }
              }
            }
          }
        }
      } else if (name == "spectrum_stats") {
        const int nf = welch_res.n_freq;
        if (nf > 0) {
          for (size_t s = 0; s < ns_eff; ++s) {
            const double *p = welch_res.psd.data() + s * static_cast<size_t>(nf);
            bool all_finite = true;
            for (int k = 0; k < nf; ++k) {
              if (!std::isfinite(p[k])) {
                all_finite = false;
                break;
              }
            }
            if (!all_finite) continue;
            double total = 0.0, fsum = 0.0;
            int peak_k = 0;
            double peak_v = p[0];
            for (int k = 0; k < nf; ++k) {
              const double pk = p[k];
              total += pk;
              fsum += welch_res.freqs[static_cast<size_t>(k)] * pk;
              if (pk > peak_v) {
                peak_v = pk;
                peak_k = k;
              }
            }
            if (!std::isfinite(total) || !std::isfinite(fsum)) continue;
            const double denom = (total == 0.0) ? 1.0 : total;
            const double mean_f = fsum / denom;
            if (!std::isfinite(mean_f)) continue;
            w_out[s] = mean_f;
            w_out[ns_eff + s] = welch_res.freqs[static_cast<size_t>(peak_k)];
            w_out[2 * ns_eff + s] = total;
          }
        }
      } else if (name == "spectrum_auc") {
        const int nf = welch_res.n_freq;
        if (nf > 0) {
          for (size_t s = 0; s < ns_eff; ++s) {
            const double *p = welch_res.psd.data() + s * static_cast<size_t>(nf);
            bool all_finite = true;
            for (int k = 0; k < nf; ++k) {
              if (!std::isfinite(p[k])) {
                all_finite = false;
                break;
              }
            }
            if (!all_finite) continue;
            double total = 0.0;
            if (params.has_band) {
              for (int k = 0; k < nf; ++k) {
                const double fk = welch_res.freqs[static_cast<size_t>(k)];
                if (fk >= params.lo && fk <= params.hi) total += p[k];
              }
            } else {
              for (int k = 0; k < nf; ++k) total += p[k];
            }
            if (std::isfinite(total)) w_out[s] = total;
          }
        }
      } else if (name == "spectrum_moments") {
        const int nf = welch_res.n_freq;
        if (nf > 0) {
          std::vector<double> fpow(static_cast<size_t>(nf), 1.0);
          std::vector<double> mom_tmp(static_cast<size_t>(params.order + 1),
                                      nan_v);
          for (size_t s = 0; s < ns_eff; ++s) {
            const double *p = welch_res.psd.data() + s * static_cast<size_t>(nf);
            bool all_finite = true;
            for (int k = 0; k < nf; ++k) {
              if (!std::isfinite(p[k])) {
                all_finite = false;
                break;
              }
            }
            if (!all_finite) continue;
            double total = 0.0;
            for (int k = 0; k < nf; ++k) total += p[k];
            if (!std::isfinite(total)) continue;
            mom_tmp[0] = total;
            const double denom = (total == 0.0) ? 1.0 : total;
            std::fill(fpow.begin(), fpow.end(), 1.0);
            bool moms_ok = true;
            for (int m = 1; m <= params.order; ++m) {
              double acc = 0.0;
              for (int k = 0; k < nf; ++k) {
                fpow[static_cast<size_t>(k)] *=
                    welch_res.freqs[static_cast<size_t>(k)];
                acc += fpow[static_cast<size_t>(k)] * p[k];
              }
              const double val = acc / denom;
              if (!std::isfinite(val)) {
                moms_ok = false;
                break;
              }
              mom_tmp[static_cast<size_t>(m)] = val;
            }
            if (!moms_ok) continue;
            for (int m = 0; m <= params.order; ++m) {
              w_out[static_cast<size_t>(m) * ns_eff + s] =
                  mom_tmp[static_cast<size_t>(m)];
            }
          }
        }
      } else if (name == "fcd_summary") {
        if (n_sp_eff >= 3 && T_w >= params.fcd_win_samples) {
          group_traces.resize(static_cast<size_t>(n_sp_eff) *
                              static_cast<size_t>(T_w));
          for (int o = 0; o < n_outer; ++o) {
            for (int m = 0; m < n_modes; ++m) {
              for (int i = 0; i < n_sp_eff; ++i) {
                const size_t s =
                    (static_cast<size_t>(o) * static_cast<size_t>(n_sp_eff) +
                     static_cast<size_t>(i)) *
                        static_cast<size_t>(n_modes) +
                    static_cast<size_t>(m);
                std::memcpy(group_traces.data() +
                                static_cast<size_t>(i) * static_cast<size_t>(T_w),
                            wptr + s * static_cast<size_t>(T_w),
                            static_cast<size_t>(T_w) * sizeof(double));
              }
              double sum5[5];
              detail::compute_fcd_summary_group(
                  group_traces.data(), n_sp_eff, T_w, params.fcd_win_samples,
                  params.fcd_step_samples, sum5);
              const size_t g =
                  static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
                  static_cast<size_t>(m);
              for (int c = 0; c < 5; ++c) {
                w_out[static_cast<size_t>(c) * ng + g] = sum5[c];
              }
            }
          }
        }
      } else if (name == "kuramoto_sync") {
        if (n_sp_eff >= 2 && T_w >= 2) {
          group_traces.resize(static_cast<size_t>(n_sp_eff) *
                              static_cast<size_t>(T_w));
          for (int o = 0; o < n_outer; ++o) {
            for (int m = 0; m < n_modes; ++m) {
              for (int i = 0; i < n_sp_eff; ++i) {
                const size_t s =
                    (static_cast<size_t>(o) * static_cast<size_t>(n_sp_eff) +
                     static_cast<size_t>(i)) *
                        static_cast<size_t>(n_modes) +
                    static_cast<size_t>(m);
                std::memcpy(group_traces.data() +
                                static_cast<size_t>(i) * static_cast<size_t>(T_w),
                            wptr + s * static_cast<size_t>(T_w),
                            static_cast<size_t>(T_w) * sizeof(double));
              }
              double out2[2];
              detail::compute_kuramoto_group(group_traces.data(), n_sp_eff, T_w,
                                             kura_plan, out2);
              const size_t g =
                  static_cast<size_t>(o) * static_cast<size_t>(n_modes) +
                  static_cast<size_t>(m);
              w_out[g] = out2[0];
              w_out[ng + g] = out2[1];
            }
          }
        }
      } else if (name == "stft_tokens") {
        const int n_tok_w = stft_plan.num_tokens(T_w);
        if (n_tok_w > 0 && d_tok > 0) {
          for (size_t s = 0; s < ns_eff; ++s) {
            const double *row = wptr + s * static_cast<size_t>(T_w);
            bool all_fin = true;
            for (int t = 0; t < T_w; ++t) {
              if (!std::isfinite(row[t])) {
                all_fin = false;
                break;
              }
            }
            if (!all_fin) continue;
            stft_plan.compute_series(
                row, T_w,
                w_out + s * static_cast<size_t>(stft_n_f_tok),
                static_cast<size_t>(d_tok));
          }
        }
      }
    }
  }

  return outs;
}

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

inline std::vector<BatchFeatureOutput> compute_batch_features(
    const float *ts, int n_series, int n_time, double fs,
    const std::vector<std::string> &names) {
  FeatureParams p;
  p.fs = fs;
  return compute_batch_features<float>(ts, n_series, n_time, names, p);
}

inline std::vector<BatchFeatureOutput> compute_batch_features(
    const double *ts, int n_series, int n_time, double fs,
    const std::vector<std::string> &names) {
  FeatureParams p;
  p.fs = fs;
  return compute_batch_features<double>(ts, n_series, n_time, names, p);
}

// ------------------------------------------------------------------ //
// Tier 2c: Batched multi-entry FeaturePipeline extraction kernel
// ------------------------------------------------------------------ //

struct PipelineBatchEntry {
  // Contiguous time-first row-major 5D buffer: (n_sims, n_time, n_voi, n_space, n_modes)
  // Either data_f64 != nullptr OR data_f32 != nullptr (or nullptr when n_sims == 0).
  const double *data_f64 = nullptr;
  const float *data_f32 = nullptr;
  int64_t n_sims = 0;
  int n_time = 0;
  int n_voi = 0;
  int n_space = 0;
  int n_modes = 1;
  std::vector<int32_t> voi_indices;  // empty => [0..n_voi)
  bool check_only_finiteness = false;  // true for callable-only monitor entries so sim_finite still checks them
  std::vector<std::string> feature_names;
  FeatureParams params{};
  const double *times_ms = nullptr;  // nullptr, or length n_time if times_shared, or length n_sims*n_time if !times_shared
  bool times_shared = true;
};

struct PipelineBatchResult {
  std::vector<float> features;       // (n_sims, feature_dim) row-major float32
  std::vector<uint8_t> sim_finite;   // (n_sims,) 1 if EVERY entry's VOI-sliced trace for row i is finite
  int64_t n_sims = 0;
  int64_t feature_dim = 0;
  std::vector<int64_t> entry_offsets;  // column offset per entry in `features`
  std::vector<int64_t> entry_dims;     // column count per entry (`0` if check_only_finiteness)
  std::vector<std::vector<int64_t>> entry_feature_widths;  // flattened width per feature per entry
  std::vector<std::string> feature_names;
  std::pair<int, int> stft_token_shape{0, 0};
  bool has_stft_token_shape = false;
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
  const unsigned hc = std::thread::hardware_concurrency();
  const int hw =
      (hc > 0u &&
       hc <= static_cast<unsigned>(std::numeric_limits<int>::max()))
          ? static_cast<int>(hc)
          : 1;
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
  if (n_workers <= 1) {
    for (int64_t i = begin; i < end; ++i) {
      fn(i, caller_work_4d);
    }
    return;
  }

  struct ThreadJoinGuard {
    std::atomic<bool> &failed;
    std::vector<std::thread> threads;
    explicit ThreadJoinGuard(std::atomic<bool> &f, size_t cap) : failed(f) {
      threads.reserve(cap);
    }
    ~ThreadJoinGuard() {
      if (!joined) failed.store(true, std::memory_order_release);
      join_all();
    }
    void join_all() {
      joined = true;
      for (auto &th : threads) {
        if (th.joinable()) th.join();
      }
    }
    ThreadJoinGuard(const ThreadJoinGuard &) = delete;
    ThreadJoinGuard &operator=(const ThreadJoinGuard &) = delete;

   private:
    bool joined = false;
  };

  std::atomic<int64_t> cursor{begin};
  std::atomic<bool> failed{false};
  std::mutex err_mtx;
  std::exception_ptr first_err = nullptr;

  {
    ThreadJoinGuard guard(failed, static_cast<size_t>(n_workers));
    for (int w = 0; w < n_workers; ++w) {
      guard.threads.emplace_back([&]() {
        try {
          std::vector<double> work_4d;
          for (;;) {
            if (failed.load(std::memory_order_acquire)) break;
            const int64_t i = cursor.fetch_add(1, std::memory_order_relaxed);
            if (i >= end) break;
            fn(i, work_4d);
          }
        } catch (...) {
          failed.store(true, std::memory_order_release);
          std::lock_guard<std::mutex> lk(err_mtx);
          if (!first_err) first_err = std::current_exception();
        }
      });
    }
    guard.join_all();
  }
  if (first_err) std::rethrow_exception(first_err);
#endif
}

inline PipelineEntryMeta validate_pipeline_entry(const PipelineBatchEntry &e,
                                                 int64_t n_sims) {
  if (e.n_sims != n_sims) {
    throw std::invalid_argument(
        "extract_pipeline_batch: entry n_sims mismatch");
  }
  if (e.n_time < 0 || e.n_voi < 0 || e.n_space < 0 || e.n_modes < 1) {
    throw std::invalid_argument(
        "extract_pipeline_batch: invalid entry dimensions");
  }
  if (e.voi_indices.size() >
      static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error(
        "extract_pipeline_batch: voi_indices size exceeds INT_MAX");
  }
  for (int32_t v : e.voi_indices) {
    if (v < 0 || v >= e.n_voi) {
      throw std::out_of_range(
          "extract_pipeline_batch: voi_indices entry out of [0, n_voi) range");
    }
  }
  const int V_eff =
      e.voi_indices.empty() ? e.n_voi : static_cast<int>(e.voi_indices.size());
  if (e.data_f64 != nullptr && e.data_f32 != nullptr) {
    throw std::invalid_argument(
        "extract_pipeline_batch: specify at most one of data_f64 or data_f32");
  }
  if (n_sims > 0 && V_eff > 0 && e.n_time > 0 && e.n_space > 0 &&
      (e.data_f64 != nullptr) == (e.data_f32 != nullptr)) {
    throw std::invalid_argument(
        "extract_pipeline_batch: non-empty entry requires exactly one of "
        "data_f64 or data_f32");
  }

  PipelineEntryMeta meta;
  meta.V_eff = V_eff;
  meta.sm = checked_mul(static_cast<size_t>(e.n_space),
                        static_cast<size_t>(e.n_modes),
                        "extract_pipeline_batch: sm");
  meta.vsm = checked_mul(static_cast<size_t>(e.n_voi), meta.sm,
                         "extract_pipeline_batch: vsm");
  meta.row_stride = checked_mul(static_cast<size_t>(e.n_time), meta.vsm,
                                "extract_pipeline_batch: row_stride");
  meta.work_elems = checked_mul(
      static_cast<size_t>(V_eff),
      checked_mul(meta.sm, static_cast<size_t>(e.n_time),
                  "extract_pipeline_batch: sm*n_time"),
      "extract_pipeline_batch: work_elems");
  const size_t n_sims_sz =
      checked_i64_to_size(n_sims, "extract_pipeline_batch: n_sims");
  if (n_sims > 0 && (e.data_f64 != nullptr || e.data_f32 != nullptr)) {
    (void)checked_mul(n_sims_sz, meta.row_stride,
                      "extract_pipeline_batch: total input elems");
  }
  if (n_sims > 0 && !e.times_shared && e.times_ms != nullptr) {
    (void)checked_mul(n_sims_sz, static_cast<size_t>(e.n_time),
                      "extract_pipeline_batch: total times_ms elems");
  }

  if (!e.check_only_finiteness) {
    if (e.feature_names.empty()) {
      throw std::invalid_argument(
          "extract_pipeline_batch: feature_names must not be empty");
    }
    if (e.params.order < 0) {
      throw std::invalid_argument(
          "extract_pipeline_batch: order must be >= 0");
    }
    validate_feature_params(e.params, e.n_space);
    const int n_sp_eff = effective_spatial_count(e.params, e.n_space);
    const size_t n_pairs_eff = pair_count_tril(n_sp_eff);
    if (n_pairs_eff > static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error(
          "extract_pipeline_batch: n_pairs_eff exceeds INT_MAX");
    }
    for (const auto &name : e.feature_names) {
      if (!is_known_feature(name)) {
        throw std::invalid_argument(
            "extract_pipeline_batch: unknown feature '" + name + "'");
      }
      if (name == "moments" && e.params.order > 4) {
        throw std::invalid_argument(
            "extract_pipeline_batch: moments order must be <= 4");
      }
      if (name == "spectrum_moments" && e.params.order > 64) {
        throw std::invalid_argument(
            "extract_pipeline_batch: spectrum_moments order must be <= 64");
      }
      if (name == "entropy" && e.params.bins <= 0) {
        throw std::invalid_argument(
            "extract_pipeline_batch: entropy bins must be > 0");
      }
      if ((is_welch_feature(name) || is_coherence_feature(name) ||
           name == "stft_tokens") &&
          (!(e.params.fs > 0.0) || !std::isfinite(e.params.fs))) {
        throw std::invalid_argument(
            "extract_pipeline_batch: spectral/stft features require fs > 0");
      }
      if (name == "fc_sc_corr" && !e.params.sc_tril.empty() &&
          n_pairs_eff > 0u && e.params.sc_tril.size() != n_pairs_eff) {
        throw std::invalid_argument(
            "extract_pipeline_batch: sc_tril size does not match "
            "n_space * (n_space - 1) / 2");
      }
    }
  }
  return meta;
}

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

inline bool check_entry_row_finiteness(const PipelineBatchEntry &e,
                                       const PipelineEntryMeta &meta,
                                       int64_t row_idx) {
  if (meta.V_eff <= 0 || e.n_time <= 0 || meta.sm == 0u) return true;
  const size_t offset = static_cast<size_t>(row_idx) * meta.row_stride;
  if (e.data_f64 != nullptr) {
    return check_row_finiteness_typed<double>(e.data_f64 + offset, e, meta);
  }
  return check_row_finiteness_typed<float>(e.data_f32 + offset, e, meta);
}

inline bool transpose_entry_row_to_4d(const PipelineBatchEntry &e,
                                      const PipelineEntryMeta &meta,
                                      int64_t row_idx,
                                      std::vector<double> &work_4d) {
  work_4d.resize(meta.work_elems);
  if (meta.work_elems == 0u) return true;
  const size_t offset = static_cast<size_t>(row_idx) * meta.row_stride;
  if (e.data_f64 != nullptr) {
    return transpose_row_typed<double>(e.data_f64 + offset, e, meta,
                                       work_4d.data());
  }
  return transpose_row_typed<float>(e.data_f32 + offset, e, meta,
                                    work_4d.data());
}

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

inline std::vector<BatchFeatureOutput> compute_pipeline_entry_row(
    const PipelineBatchEntry &e, const PipelineEntryMeta &meta, int64_t row_idx,
    std::vector<double> &work_4d, bool &row_finite) {
  if (e.check_only_finiteness) {
    if (!check_entry_row_finiteness(e, meta, row_idx)) {
      row_finite = false;
    }
    return {};
  }
  if (!transpose_entry_row_to_4d(e, meta, row_idx, work_4d)) {
    row_finite = false;
  }
  const double *row_t = entry_row_times_ptr(e, row_idx);
  return compute_batch_features_nd<double>(
      work_4d.empty() ? nullptr : work_4d.data(), meta.V_eff, e.n_space,
      e.n_modes, e.n_time, e.feature_names, e.params, row_t);
}

}  // namespace detail

inline PipelineBatchResult extract_pipeline_batch(
    const std::vector<PipelineBatchEntry> &entries, int64_t n_sims,
    bool has_nan_fill = false, float nan_fill_value = 0.0f,
    int n_threads = 0) {
  if (n_sims < 0) {
    throw std::invalid_argument(
        "extract_pipeline_batch: n_sims must be >= 0");
  }
  if (n_threads < 0) {
    throw std::invalid_argument(
        "extract_pipeline_batch: n_threads must be >= 0");
  }

  const size_t n_sims_sz =
      detail::checked_i64_to_size(n_sims, "extract_pipeline_batch: n_sims");

  const size_t n_entries = entries.size();
  std::vector<detail::PipelineEntryMeta> metas;
  metas.reserve(n_entries);
  for (size_t ei = 0; ei < n_entries; ++ei) {
    metas.push_back(detail::validate_pipeline_entry(entries[ei], n_sims));
  }

  PipelineBatchResult out;
  out.n_sims = n_sims;
  out.entry_offsets.assign(n_entries, 0);
  out.entry_dims.assign(n_entries, 0);
  out.entry_feature_widths.resize(n_entries);

  if (n_sims == 0) {
    return out;
  }

  out.sim_finite.assign(n_sims_sz, uint8_t{0});

  // Compute row 0 sequentially first to discover deterministic column widths,
  // entry offsets, flattened labels, and unwindowed STFT token shape in a
  // single pass with zero wasted probe work.
  std::vector<double> work_4d;
  std::vector<float> row0_buf;
  int64_t running_offset = 0;
  bool row0_finite = true;

  for (size_t ei = 0; ei < n_entries; ++ei) {
    const PipelineBatchEntry &e = entries[ei];
    out.entry_offsets[ei] = running_offset;

    const std::vector<BatchFeatureOutput> bos =
        detail::compute_pipeline_entry_row(e, metas[ei], 0, work_4d,
                                           row0_finite);
    if (e.check_only_finiteness) {
      out.entry_dims[ei] = 0;
      continue;
    }
    if (bos.size() != e.feature_names.size()) {
      throw std::runtime_error(
          "extract_pipeline_batch: unexpected BatchFeatureOutput count");
    }

    int64_t e_dim = 0;
    out.entry_feature_widths[ei].resize(bos.size());
    for (size_t fi = 0; fi < bos.size(); ++fi) {
      const BatchFeatureOutput &bo = bos[fi];
      if (bo.data.size() >
          static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
        throw std::overflow_error(
            "extract_pipeline_batch: feature width exceeds INT64_MAX");
      }
      const int64_t w = static_cast<int64_t>(bo.data.size());
      if (running_offset > std::numeric_limits<int64_t>::max() - w) {
        throw std::overflow_error(
            "extract_pipeline_batch: feature_dim exceeds INT64_MAX");
      }
      out.entry_feature_widths[ei][fi] = w;
      e_dim += w;
      running_offset += w;
      const size_t new_row0_sz = detail::checked_i64_to_size(
          running_offset, "extract_pipeline_batch: feature_dim");

      if (bo.is_stft_tokens && !bo.has_windows) {
        out.stft_token_shape = {bo.n_tokens, bo.d_tok};
        out.has_stft_token_shape = true;
      }
      if (w == 1) {
        out.feature_names.push_back(bo.name);
      } else {
        for (int64_t k = 0; k < w; ++k) {
          out.feature_names.push_back(bo.name + "_" + std::to_string(k));
        }
      }
      const size_t prev_sz = row0_buf.size();
      row0_buf.resize(new_row0_sz);
      for (size_t k = 0; k < bo.data.size(); ++k) {
        row0_buf[prev_sz + k] = detail::narrow_double_to_float(bo.data[k]);
      }
    }
    out.entry_dims[ei] = e_dim;
  }

  out.feature_dim = running_offset;
  const size_t feature_dim_sz = detail::checked_i64_to_size(
      out.feature_dim, "extract_pipeline_batch: feature_dim");
  const size_t total_out_elems = detail::checked_mul(
      n_sims_sz, feature_dim_sz, "extract_pipeline_batch: features");
  out.features.resize(total_out_elems);

  if (out.feature_dim > 0) {
    std::memcpy(out.features.data(), row0_buf.data(),
                row0_buf.size() * sizeof(float));
  }
  out.sim_finite[0] = row0_finite ? uint8_t{1} : uint8_t{0};
  if (has_nan_fill && row0_finite && out.feature_dim > 0) {
    detail::apply_nan_fill_row(out.features.data(), out.feature_dim,
                               nan_fill_value);
  }

  if (n_sims <= 1) {
    return out;
  }

  detail::parallel_for_rows_with_work(
      1, n_sims, n_threads, work_4d,
      [&](int64_t i, std::vector<double> &thr_work_4d) {
        float *out_row =
            (out.feature_dim > 0)
                ? (out.features.data() + static_cast<size_t>(i) * feature_dim_sz)
                : nullptr;
        bool row_finite = true;

        for (size_t ei = 0; ei < n_entries; ++ei) {
          const PipelineBatchEntry &e = entries[ei];
          const std::vector<BatchFeatureOutput> bos =
              detail::compute_pipeline_entry_row(e, metas[ei], i, thr_work_4d,
                                                 row_finite);
          if (e.check_only_finiteness) {
            continue;
          }
          const auto &exp_widths = out.entry_feature_widths[ei];
          if (bos.size() != exp_widths.size()) {
            throw std::invalid_argument(
                "Inconsistent feature width across rows");
          }
          int64_t col = out.entry_offsets[ei];
          for (size_t fi = 0; fi < bos.size(); ++fi) {
            const BatchFeatureOutput &bo = bos[fi];
            const int64_t expected_w = exp_widths[fi];
            if (bo.data.size() >
                    static_cast<size_t>(
                        std::numeric_limits<int64_t>::max()) ||
                static_cast<int64_t>(bo.data.size()) != expected_w) {
              throw std::invalid_argument(
                  "Inconsistent feature width across rows");
            }
            if (expected_w > 0) {
              float *dst = out_row + static_cast<size_t>(col);
              for (size_t k = 0; k < bo.data.size(); ++k) {
                dst[k] = detail::narrow_double_to_float(bo.data[k]);
              }
              col += expected_w;
            }
          }
        }

        out.sim_finite[static_cast<size_t>(i)] =
            row_finite ? uint8_t{1} : uint8_t{0};
        if (has_nan_fill && row_finite && out.feature_dim > 0) {
          detail::apply_nan_fill_row(out_row, out.feature_dim,
                                     nan_fill_value);
        }
      });

  return out;
}

}  // namespace tvb
