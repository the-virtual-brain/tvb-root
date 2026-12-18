#pragma once
/// @file tvb_fit_targets.hpp
/// @brief Pure C++17 Tier-2a & Tier-2b differentiable fitting targets (39+ features,
///        exact 4D slicing / spatial reduction / scatter-add, and loss evaluation).
///
/// Zero Python / nanobind dependencies. Do not include from multi-ISA kernel TUs.

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../sim/tvb_features.hpp"
#include "../sim/tvb_feature_registry.hpp"
#include "tvb_features_ad.hpp"

namespace tvb::fit::feat {

/// @addtogroup tvb_fit
/// @{

using tvb::SpatialReduction;

// ---------------------------------------------------------------------------
// 1. Loss Kinds & Feature Options
// ---------------------------------------------------------------------------

/// @brief Differentiable loss kernel selector for trajectory and feature fitting targets.
enum class LossKind : int32_t {
  Mse = 0,            ///< Mean squared error.
  L1 = 1,             ///< Smoothed L1 (`sqrt(diff^2 + eps^2)`).
  Huber = 2,          ///< Huber loss with transition `delta`.
  ZscoreMse = 3,      ///< Channel-wise z-scored MSE.
  Pearson = 4,        ///< `1 - Pearson correlation`.
  Cosine = 5,         ///< `1 - cosine similarity`.
  EnvelopePhase = 6,  ///< Hilbert envelope + instantaneous phase loss.
};

/// @brief Parse a case-insensitive loss name (e.g., `"mse"`, `"huber"`, `"pearson"`).
/// @param name Loss name string (e.g., `"mse"`, `"l1"`, `"huber"`, `"zscore_mse"`, `"pearson"`, `"cosine"`, `"envelope_phase"`).
/// @return Parsed @ref LossKind enum value.
/// @throws std::invalid_argument If @p name is not a recognized loss kind.
LossKind parse_loss_kind(const std::string &name);

/// @brief Options controlling differentiable feature extraction, band masking, and loss shaping.
struct FeatureOptions {
  // Sampling / timing
  /// Explicit sampling rate in Hz (overrides `dt` when set).
  std::optional<double> fs;
  /// Sample step in ms used when `fs` is unset.
  std::optional<double> dt;  // ms; used when fs is unset
  /// Inclusive crop start time in ms.
  std::optional<double> t_start;
  /// Inclusive crop stop time in ms.
  std::optional<double> t_stop;

  // Spectral band / mask selection
  /// Lower frequency bound in Hz for spectral band masking.
  std::optional<double> lo;
  /// Upper frequency bound in Hz for spectral band masking.
  std::optional<double> hi;
  /// Boolean mask selecting frequency bins.
  std::optional<std::vector<uint8_t>> freq_mask_bool;
  /// Integer bin indices selecting frequency bins.
  std::optional<std::vector<int64_t>> freq_mask_indices;

  // Welch options
  /// Welch FFT segment length.
  int nperseg = tvb::ir::kDefaultWelchNperseg;
  /// Welch segment overlap length.
  int noverlap = tvb::ir::kDefaultWelchNoverlap;
  /// Return `log(psd + log_eps)` when `true`.
  bool log_psd = tvb::ir::kDefaultWelchLog;
  /// Numerical floor for log-PSD evaluation.
  double log_eps = tvb::ir::kDefaultLogEps;
  /// Softmax temperature for differentiable peak frequency.
  double soft_peak_temp = tvb::ir::kDefaultSoftPeakTemp;

  // Periodogram ("psd" / "periodogram_psd") options
  /// Subtract channel mean before periodogram FFT.
  bool detrend_mean = true;
  /// Window taper (`"hann"` or `"rect"`).
  std::optional<std::string> taper;  // default: "hann" for psd, "rect" for periodogram_psd
  /// Normalize periodogram to unit sum when `true`.
  bool normalize = false;

  // Moments / Kurtosis
  /// Central moment order (for `"moment"`).
  int order = 4;
  /// Subtract `3.0` excess kurtosis convention when `true`.
  bool fisher = true;

  // Surrogates
  /// Smooth surrogate temperature.
  double surrogates_temp = 0.05;
  /// Huber slope threshold for smooth MAD surrogate.
  double huber_delta = 1.0;

  // FC / FCD
  /// Apply Fisher `atanh` transform to FC correlations.
  std::optional<bool> fisher_z;
  /// Shrinkage factor toward identity/zero for FC correlations.
  std::optional<double> fc_shrinkage;
  /// Emit full `(C, C)` FC matrix instead of lower-triangular vector.
  std::optional<bool> fc_matrix;
  /// Structural connectivity lower-triangular vector for `fc_sc_corr`.
  std::vector<double> sc_tril;
  /// Sliding window length in samples for FCD.
  std::optional<int> fcd_win_samples;
  /// Sliding window step in samples for FCD.
  std::optional<int> fcd_step_samples;
  /// Wasserstein order `p` (`1` or `2`) for FCD distribution comparison.
  int fcd_p_order = 2;

  // Regularization & feature loss tuning
  /// Per-feature numerical epsilon override (`1e-12` vs `1e-6` default).
  std::optional<double> eps;  // per-feature default when unset (1e-12 vs 1e-6)
  /// Huber loss transition delta.
  double loss_delta = 1.0;
  /// Loss kernel epsilon override.
  std::optional<double> loss_eps;
  /// Optional element-wise loss weights.
  std::vector<double> loss_weights;
  /// Explicit shape of @ref loss_weights.
  std::vector<size_t> loss_weights_shape;

  // Spatial reduction (for 4D / 2D slicing)
  /// Spatial aggregation applied before or during feature extraction.
  SpatialReduction spatial_reduction = SpatialReduction::None;
  /// ROI indices when `spatial_reduction == SpatialReduction::RoiSubset`.
  std::vector<int64_t> roi_indices;
};

/// @brief Output of 2D `(T, C)` differentiable feature extraction and VJP.
struct FeatureVjp2dResult {
  /// Extracted feature values.
  std::vector<double> features;
  /// Explicit shape of @ref features.
  std::vector<size_t> feat_shape;
  /// Reverse-mode gradient wrt input trace `(T, C)` row-major.
  std::vector<double> grad_input;  // row-major (T, C)
};

/// @brief Forward-only feature tensor and shape returned by @ref extract_feature_target.
struct FeatureExtractResult {
  /// Extracted feature values.
  std::vector<double> features;
  /// Explicit tensor shape of @ref features.
  std::vector<size_t> shape;
};

/// @brief Direct trajectory comparison target specification against monitor output.
struct TrajectoryTargetSpec {
  /// Observed target trajectory tensor.
  std::vector<double> target_data;
  /// Explicit shape of @ref target_data.
  std::vector<size_t> target_shape;
  /// Target monitor index in @ref tvb::ir::MonitorPlan.
  int monitor_idx = 0;
  /// Differentiable loss kernel applied to `(pred, target)`.
  LossKind loss = LossKind::Mse;
  /// Scalar loss multiplier.
  double weight = 1.0;
  /// Optional broadcastable element-wise weights.
  std::vector<double> weights;
  /// Explicit shape of @ref weights.
  std::vector<size_t> weights_shape;
  /// Huber loss transition delta.
  double delta = 1.0;
  /// Envelope weight for `LossKind::EnvelopePhase`.
  double w_env = 1.0;
  /// Phase weight for `LossKind::EnvelopePhase`.
  double w_phase = 1.0;
  /// Numerical smoothing epsilon.
  double eps = 1e-6;
  /// Optional variable-of-interest slice index.
  std::optional<int64_t> voi;
  /// Optional mode slice index.
  std::optional<int64_t> mode;
};

/// @brief Differentiable summary-feature fitting target specification against monitor output.
struct FeatureTargetSpec {
  /// Canonical or alias feature name.
  std::string feature;
  /// Observed target feature tensor.
  std::vector<double> target_value;
  /// Explicit shape of @ref target_value.
  std::vector<size_t> target_shape;
  /// Target monitor index in @ref tvb::ir::MonitorPlan.
  int monitor_idx = 0;
  /// Differentiable loss kernel comparing extracted feature to @ref target_value.
  LossKind loss = LossKind::Mse;
  /// Scalar loss multiplier.
  double weight = 1.0;
  /// Feature extraction and loss configuration options.
  FeatureOptions options{};
  /// Optional variable-of-interest indices (`empty` selects all VOIs).
  std::vector<int64_t> voi_indices;  // empty => all VOIs
  /// Optional mode slice index.
  std::optional<int64_t> mode;
};

// ---------------------------------------------------------------------------
// 2. Internal Helpers (Shapes, Broadcasting, Quantiles, Spectral Selection)
// ---------------------------------------------------------------------------

namespace detail {

size_t checked_shape_size(const std::vector<size_t> &shape, const char *ctx);

std::vector<size_t> resolve_explicit_shape(const std::vector<double> &buf,
                                           const std::vector<size_t> &shape,
                                           const char *ctx);

void check_all_finite(const std::vector<double> &vals, const std::string &msg);

void reject_if_non_differentiable_feature(const std::string &fn);

}  // namespace detail

// ---------------------------------------------------------------------------
// 3. Tier-2a Unified 2D Feature + Analytical VJP Dispatch (All 39+ Features)
// ---------------------------------------------------------------------------

/// @brief Evaluate a differentiable 2D feature and optional analytical VJP over `(T, C)`.
/// @param feature Canonical or alias feature name.
/// @param y Row-major `(T, C)` input trace buffer.
/// @param T Number of time samples (`>= 1`).
/// @param C Number of spatial/channel columns (`>= 1`).
/// @param grad_feat Optional upstream cotangent buffer, or `nullptr` for forward-only evaluation.
/// @param grad_feat_len Expected element count of @p grad_feat (`0` skips length check).
/// @param opt Feature extraction and VJP configuration options.
/// @return Feature tensor, shape, and row-major `(T, C)` input gradient.
/// @throws std::invalid_argument If dimensions, feature name, or options are invalid.
FeatureVjp2dResult compute_feature_vjp_2d(
    const std::string &feature, const double *y, size_t T, size_t C,
    const double *grad_feat = nullptr, size_t grad_feat_len = 0u,
    const FeatureOptions &opt = FeatureOptions{});

/// @brief Convenience overload of @ref compute_feature_vjp_2d omitting `grad_feat_len`.
/// @param feature Canonical or alias feature name.
/// @param y Row-major `(T, C)` input trace buffer.
/// @param T Number of time samples (`>= 1`).
/// @param C Number of spatial/channel columns (`>= 1`).
/// @param grad_feat Optional upstream cotangent buffer, or `nullptr`.
/// @param opt Feature extraction and VJP configuration options.
/// @return Feature tensor, shape, and row-major `(T, C)` input gradient.
FeatureVjp2dResult compute_feature_vjp_2d(
    const std::string &feature, const double *y, size_t T, size_t C,
    const double *grad_feat, const FeatureOptions &opt);

// ---------------------------------------------------------------------------
// 4. Tier-2b 4D Slicing, Extraction, Feature & Trajectory Target Evaluation
// ---------------------------------------------------------------------------

/// @brief Extract forward-only feature tensor from float32 monitor trajectory @p data.
/// @param spec Feature target specification.
/// @param times Optional sample timestamps in ms, or `nullptr`.
/// @param n_times Length of @p times.
/// @param data Row-major float32 monitor data buffer.
/// @param data_shape Shape of @p data (`2D` `(T, C)` or `4D` `(T, V, S, M)`).
/// @return Extracted feature tensor and shape.
FeatureExtractResult extract_feature_target(
    const FeatureTargetSpec &spec, const double *times, size_t n_times,
    const float *data, const std::vector<size_t> &data_shape);

/// @brief Extract forward-only feature tensor from float64 monitor trajectory @p data.
/// @param spec Feature target specification.
/// @param times Optional sample timestamps in ms, or `nullptr`.
/// @param n_times Length of @p times.
/// @param data Row-major float64 monitor data buffer.
/// @param data_shape Shape of @p data (`2D` `(T, C)` or `4D` `(T, V, S, M)`).
/// @return Extracted feature tensor and shape.
FeatureExtractResult extract_feature_target(
    const FeatureTargetSpec &spec, const double *times, size_t n_times,
    const double *data, const std::vector<size_t> &data_shape);

/// @brief Evaluate weighted feature loss on float32 monitor @p data; if `cot_out != nullptr`,
///        accumulates weighted float32 cotangents (`+=`) into @p cot_out.
/// @param spec Feature target specification.
/// @param times Optional sample timestamps in ms, or `nullptr`.
/// @param n_times Length of @p times.
/// @param data Row-major float32 monitor data buffer.
/// @param data_shape Shape of @p data (`2D` `(T, C)` or `4D` `(T, V, S, M)`).
/// @param cot_out Optional float32 cotangent output buffer to accumulate into, or `nullptr`.
/// @return Weighted scalar loss value.
double eval_feature_target(
    const FeatureTargetSpec &spec, const double *times, size_t n_times,
    const float *data, const std::vector<size_t> &data_shape,
    float *cot_out = nullptr);

/// @brief Evaluate weighted feature loss on float64 monitor @p data; if `cot_out != nullptr`,
///        accumulates weighted float32 cotangents (`+=`) into @p cot_out.
/// @param spec Feature target specification.
/// @param times Optional sample timestamps in ms, or `nullptr`.
/// @param n_times Length of @p times.
/// @param data Row-major float64 monitor data buffer.
/// @param data_shape Shape of @p data (`2D` `(T, C)` or `4D` `(T, V, S, M)`).
/// @param cot_out Optional float32 cotangent output buffer to accumulate into, or `nullptr`.
/// @return Weighted scalar loss value.
double eval_feature_target(
    const FeatureTargetSpec &spec, const double *times, size_t n_times,
    const double *data, const std::vector<size_t> &data_shape,
    float *cot_out = nullptr);

/// @brief Evaluate weighted trajectory loss on float32 monitor @p data; if `cot_out != nullptr`,
///        accumulates weighted float32 cotangents (`+=`) into @p cot_out.
/// @param spec Trajectory target specification.
/// @param data Row-major float32 monitor data buffer.
/// @param data_shape Shape of @p data.
/// @param cot_out Optional float32 cotangent output buffer to accumulate into, or `nullptr`.
/// @return Weighted scalar loss value.
double eval_trajectory_target(
    const TrajectoryTargetSpec &spec, const float *data,
    const std::vector<size_t> &data_shape, float *cot_out = nullptr);

/// @brief Evaluate weighted trajectory loss on float64 monitor @p data; if `cot_out != nullptr`,
///        accumulates weighted float32 cotangents (`+=`) into @p cot_out.
/// @param spec Trajectory target specification.
/// @param data Row-major float64 monitor data buffer.
/// @param data_shape Shape of @p data.
/// @param cot_out Optional float32 cotangent output buffer to accumulate into, or `nullptr`.
/// @return Weighted scalar loss value.
double eval_trajectory_target(
    const TrajectoryTargetSpec &spec, const double *data,
    const std::vector<size_t> &data_shape, float *cot_out = nullptr);

/// @}

}  // namespace tvb::fit::feat
