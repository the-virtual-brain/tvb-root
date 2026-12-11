#pragma once
// Pure C++17 feature metadata registry for TVB C++ v2 IR.
// Zero Python / nanobind / SIMD template dependencies.
//
// Single source of truth for feature specs, tiers, canonical aliases,
// differentiability metadata, fs requirements, component counts, and Welch
// window resolution, matching `tvb/simulator/backend/feature_schema.py` and
// `tvb_features.hpp` / `tvb_sweep.hpp`.

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tvb::ir {

// ---------------------------------------------------------------------------
// Canonical defaults shared by C++, FeaturePipeline, features.py & Fit
// ---------------------------------------------------------------------------

inline constexpr double kDefaultFcShrinkage = 0.05;
inline constexpr int kDefaultWelchNperseg = 256;
inline constexpr int kDefaultWelchNoverlap = -1;  // < 0 => eff_nperseg / 2
inline constexpr bool kDefaultWelchLog = false;
inline constexpr double kDefaultSoftPeakTemp = 1.0;
inline constexpr int kDefaultFcdWinSamples = 10;
inline constexpr int kDefaultFcdStepSamples = 2;
inline constexpr double kDefaultLogEps = 1e-12;
inline constexpr double kDefaultRegEps = 1e-6;

enum class FeatureTier : int32_t {
  Tier1Scalar = 0,
  Tier1Moments = 1,
  Tier1Peak = 2,
  Tier1Fc = 3,
  Tier2Order = 4,
  Tier2Welch = 5,
  Tier2Coherence = 6,
  Tier2Sbi = 7,
  FitOnly = 8,
};

struct FeatureSpec {
  std::string canonical_name;
  std::vector<std::string> aliases;
  FeatureTier tier = FeatureTier::Tier1Scalar;
  int min_space = 1;
  bool requires_fs = false;
  bool scales_with_fs = false;
  bool is_welch = false;
  bool is_coherence = false;
  bool is_pair_feature = false;
  bool is_multi_component = false;
  int fixed_n_components = 1;
  bool supports_online = true;
  bool supports_pipeline = true;
  bool supports_fit_target = true;
  bool is_differentiable = true;
  std::string differentiable_alternative;
};

inline std::pair<int, int> resolve_welch_window(
    int n_samples, int nperseg = kDefaultWelchNperseg,
    int noverlap = kDefaultWelchNoverlap) {
  const int nt = std::max(1, n_samples);
  const int req_np = (nperseg > 0) ? nperseg : kDefaultWelchNperseg;
  const int eff_nperseg = std::max(1, std::min(nt, req_np));
  const int eff_noverlap =
      (noverlap < 0) ? (eff_nperseg / 2)
                     : std::min(noverlap, std::max(0, eff_nperseg - 1));
  return {eff_nperseg, eff_noverlap};
}

class FeatureRegistry {
 public:
  static const FeatureRegistry &instance() {
    static const FeatureRegistry reg;
    return reg;
  }

  const FeatureSpec *find(const std::string &name_or_alias) const {
    const auto it = by_name_.find(name_or_alias);
    if (it != by_name_.end()) {
      return &entries_[it->second];
    }
    const auto ait = by_alias_.find(name_or_alias);
    if (ait != by_alias_.end()) {
      return &entries_[ait->second];
    }
    return nullptr;
  }

  std::string canonicalize(const std::string &name) const {
    const auto it = alias_targets_.find(name);
    if (it != alias_targets_.end()) {
      return it->second;
    }
    return name;
  }

  std::vector<FeatureSpec> list_features() const { return entries_; }

  std::vector<std::pair<std::string, std::string>> aliases_map() const {
    return aliases_;
  }

 private:
  FeatureRegistry() {
    entries_.reserve(52u);

    auto add = [&](const char *canonical_name,
                   std::vector<std::string> aliases, FeatureTier tier,
                   int min_space, bool requires_fs, bool scales_with_fs,
                   bool is_welch, bool is_coherence, bool is_pair_feature,
                   bool is_multi_component, int fixed_n_components,
                   bool supports_online, bool supports_pipeline,
                   bool supports_fit_target, bool is_differentiable,
                   const char *differentiable_alternative = "") {
      FeatureSpec sp;
      sp.canonical_name = canonical_name;
      sp.aliases = std::move(aliases);
      sp.tier = tier;
      sp.min_space = min_space;
      sp.requires_fs = requires_fs;
      sp.scales_with_fs = scales_with_fs;
      sp.is_welch = is_welch;
      sp.is_coherence = is_coherence;
      sp.is_pair_feature = is_pair_feature;
      sp.is_multi_component = is_multi_component;
      sp.fixed_n_components = fixed_n_components;
      sp.supports_online = supports_online;
      sp.supports_pipeline = supports_pipeline;
      sp.supports_fit_target = supports_fit_target;
      sp.is_differentiable = is_differentiable;
      sp.differentiable_alternative =
          differentiable_alternative ? differentiable_alternative : "";
      const size_t idx = entries_.size();
      by_name_[sp.canonical_name] = idx;
      entries_.push_back(std::move(sp));
    };

    using T = FeatureTier;

    // Registration order mirrors feature_schema.py::_SPECS (52 entries).
    // Tier-1 time-domain scalars & multi-component moments
    add("mean", {}, T::Tier1Scalar, 1, false, false, false, false, false, false, 1, true, true, true, true);
    add("var", {}, T::Tier1Scalar, 1, false, false, false, false, false, false, 1, true, true, true, true);
    add("std", {}, T::Tier1Scalar, 1, false, false, false, false, false, false, 1, true, true, true, true);
    add("min", {}, T::Tier1Scalar, 1, false, false, false, false, false, false, 1, true, true, false, false, "surrogates");
    add("max", {}, T::Tier1Scalar, 1, false, false, false, false, false, false, 1, true, true, false, false, "surrogates");
    add("rms", {}, T::Tier1Scalar, 1, false, false, false, false, false, false, 1, true, true, true, true);
    add("abs_energy", {}, T::Tier1Scalar, 1, false, false, false, false, false, false, 1, true, true, true, true);
    add("average_power", {}, T::Tier1Scalar, 1, false, false, false, false, false, false, 1, true, true, true, true);
    add("log_power", {}, T::Tier1Scalar, 1, false, false, false, false, false, false, 1, true, true, true, true);
    add("auc", {}, T::Tier1Scalar, 1, false, false, false, false, false, false, 1, true, true, true, true);
    add("auc_trapz", {}, T::Tier1Scalar, 1, false, true, false, false, false, false, 1, true, true, true, true);
    add("zero_crossing", {}, T::Tier1Scalar, 1, false, false, false, false, false, false, 1, true, true, false, false, "surrogates");
    add("burstiness", {}, T::Tier1Scalar, 1, false, false, false, false, false, false, 1, true, true, false, false, "temporal_moments");
    add("skewness", {}, T::Tier1Scalar, 1, false, false, false, false, false, false, 1, true, true, true, true);
    add("kurtosis", {}, T::Tier1Scalar, 1, false, false, false, false, false, false, 1, true, true, true, true);
    add("centroid", {}, T::Tier1Scalar, 1, false, false, false, false, false, false, 1, true, true, true, true);
    add("temporal_centroid", {}, T::Tier1Scalar, 1, false, false, false, false, false, false, 1, true, true, true, true);
    add("spectral_centroid", {}, T::Tier2Welch, 1, true, true, true, false, false, false, 1, true, true, true, true);
    add("moments", {}, T::Tier1Moments, 1, false, false, false, false, false, true, 0, true, true, true, true);
    add("temporal_moments", {}, T::Tier1Moments, 1, false, false, false, false, false, true, 5, true, true, true, true);

    // Order / histogram statistics
    add("median", {}, T::Tier2Order, 1, false, false, false, false, false, false, 1, true, true, false, false, "surrogates");
    add("mad", {"mean_abs_dev"}, T::Tier2Order, 1, false, false, false, false, false, false, 1, true, true, true, true);
    add("median_abs_dev", {}, T::Tier2Order, 1, false, false, false, false, false, false, 1, true, true, true, true);
    add("iqr", {}, T::Tier2Order, 1, false, false, false, false, false, false, 1, true, true, true, true);
    add("entropy", {}, T::Tier2Order, 1, false, false, false, false, false, false, 1, true, true, false, false, "temporal_moments or welch_psd");

    // Peak statistics
    add("n_peaks", {}, T::Tier1Peak, 1, false, false, false, false, false, false, 1, true, true, false, false, "soft_peak_freq or surrogates");
    add("first_peak_time", {}, T::Tier1Peak, 1, false, false, false, false, false, false, 1, true, true, false, false, "soft_peak_freq or temporal_centroid");
    add("mean_ibi", {}, T::Tier1Peak, 1, false, false, false, false, false, false, 1, true, true, false, false, "soft_peak_freq");

    // Connectivity / synchrony
    add("fc", {}, T::FitOnly, 2, false, false, false, false, false, false, 1, false, false, true, true);
    add("fc_tril", {"fc_corrcoef_tril"}, T::Tier1Fc, 2, false, false, false, false, true, false, 1, true, true, true, true);
    add("fc_corrcoef_tril", {}, T::FitOnly, 2, false, false, false, false, true, false, 1, false, false, true, true);
    add("fc_fisher_z", {}, T::Tier1Fc, 2, false, false, false, false, true, false, 1, true, true, true, true);
    add("fc_summary", {}, T::Tier1Fc, 2, false, false, false, false, false, true, 5, true, true, true, true);
    add("fc_sc_corr", {}, T::Tier1Fc, 2, false, false, false, false, false, false, 1, true, true, true, true);
    add("fc_eigenspectrum", {}, T::Tier1Fc, 2, false, false, false, false, false, false, 1, true, true, true, true);
    add("fcd_summary", {}, T::Tier2Sbi, 3, false, false, false, false, false, true, 5, true, true, true, true);
    add("fcd_wasserstein", {}, T::FitOnly, 3, false, false, false, false, false, false, 0, false, false, true, true);
    add("kuramoto_sync", {"kuramoto"}, T::Tier2Sbi, 2, false, false, false, false, false, true, 2, true, true, true, true);
    add("kuramoto", {}, T::FitOnly, 2, false, false, false, false, false, true, 2, false, false, true, true);

    // Frequency / time-frequency
    add("welch_psd", {}, T::Tier2Welch, 1, true, true, true, false, false, true, 0, true, true, true, true);
    add("psd_raw", {}, T::Tier2Welch, 1, true, true, true, false, false, false, 0, true, true, true, true);
    add("periodogram_psd", {}, T::FitOnly, 1, true, true, false, false, false, false, 0, false, false, true, true);
    add("psd", {}, T::FitOnly, 1, true, true, false, false, false, false, 0, false, false, true, true);
    add("spectrum_stats", {}, T::Tier2Welch, 1, true, true, true, false, false, true, 3, true, true, false, false, "temporal_moments or welch_psd");
    add("spectrum_auc", {}, T::Tier2Welch, 1, true, true, true, false, false, false, 1, true, true, false, false, "welch_psd");
    add("spectrum_moments", {}, T::Tier2Welch, 1, true, true, true, false, false, true, 0, true, true, false, false, "welch_psd");
    add("soft_peak_freq", {}, T::Tier2Welch, 1, true, true, true, false, false, false, 1, true, true, true, true);
    add("spectral_coherence", {"coherence"}, T::Tier2Coherence, 2, true, true, false, true, true, true, 0, true, true, true, true);
    add("coherence", {}, T::FitOnly, 2, true, true, false, true, true, true, 0, false, false, true, true);
    add("band_coherence", {}, T::Tier2Coherence, 2, true, true, false, true, true, false, 1, true, true, true, true);
    add("stft_tokens", {}, T::Tier2Sbi, 1, true, true, false, false, false, false, 0, true, true, false, false, "welch_psd or spectral_coherence");

    // Fit-only differentiable surrogates
    add("surrogates", {}, T::FitOnly, 1, false, false, false, false, false, true, 4, false, false, true, true);

    aliases_ = {
        {"mean_abs_dev", "mad"},
        {"kuramoto", "kuramoto_sync"},
        {"coherence", "spectral_coherence"},
        {"fc_corrcoef_tril", "fc_tril"},
    };
    for (const auto &kv : aliases_) {
      alias_targets_[kv.first] = kv.second;
      // FitOnly specs keep distinct find() metadata while canonicalize() resolves them.
      if (by_name_.find(kv.first) == by_name_.end()) {
        const auto it = by_name_.find(kv.second);
        if (it != by_name_.end()) {
          by_alias_[kv.first] = it->second;
        }
      }
    }
  }

  std::vector<FeatureSpec> entries_;
  std::unordered_map<std::string, size_t> by_name_;
  std::unordered_map<std::string, size_t> by_alias_;
  std::vector<std::pair<std::string, std::string>> aliases_;
  std::unordered_map<std::string, std::string> alias_targets_;
};

}  // namespace tvb::ir

namespace tvb::detail {

using tvb::ir::resolve_welch_window;

}  // namespace tvb::detail
