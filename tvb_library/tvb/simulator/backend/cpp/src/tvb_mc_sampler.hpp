#pragma once
// Pure C++17 chunked online Monte Carlo simulator sampler for TVB SBI.
//
// Zero Python / nanobind dependencies; compiles cleanly with GCC, Clang,
// AppleClang, MSVC, and Emscripten wasm32.
//
// Guarantees bit-identical (theta[i], features[i]) for every global sample
// index i regardless of chunk_size, n_threads, or SIMD width, by keying
// both prior draws (master_seed, i) and simulation noise seeds (noise_seed, i)
// deterministically on the global sample index i.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#ifndef __EMSCRIPTEN__
#include <thread>
#endif
#include <utility>
#include <vector>

#include "../tvb_features.hpp"
#include "../tvb_rng.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_monitor_plan.hpp"
#include "tvb_priors.hpp"
#include "tvb_sweep.hpp"

namespace tvb {
namespace infer {

struct McOverrideTarget {
  tvb::ir::OverrideTarget target = tvb::ir::OverrideTarget::SubnetParam;
  int32_t target_idx = 0;  // subnet, projection, or monitor index
  int32_t param_idx = -1;
  int32_t node_idx = -1;
  int32_t stim_idx = -1;
  std::vector<int32_t> extra_target_indices;  // optional broadcast targets (e.g. ProjectionCv)
};

struct McFeatureSpec {
  int32_t monitor_idx = 0;
  std::vector<int32_t> voi_indices;  // empty => all monitor VOIs
  std::vector<std::string> feature_names;
  tvb::FeatureParams feature_params{};
  int64_t expected_offset = -1;
  int64_t expected_dim = -1;
};

struct MonteCarloConfig {
  int64_t n_sims = 1024;
  int64_t chunk_size = 0;  // 0 => max(4 * eff_threads * width, 128)
  int width = 8;
  int n_threads = 0;  // 0 => auto hardware_concurrency
  int n_steps = 0;
  uint64_t master_seed = 42u;
  uint64_t noise_seed = 1337u;
  bool shared_noise = false;
  bool discard_invalid = true;
  double state_abs_bound = 0.0;  // > 0 => reject |feat| > state_abs_bound
  std::vector<std::vector<float>> initial_states;
  size_t worker_scratch_budget_bytes = 64ull * 1024ull * 1024ull;
  bool replace_nan_features = false;
  float nan_fill_value = 0.0f;
};

struct MonteCarloResult {
  std::vector<float> theta;          // [n_actual, D] row-major
  std::vector<float> features;       // [n_actual, F] row-major
  std::vector<uint8_t> valid_mask;   // [n_attempted] (1 = valid, 0 = invalid)
  std::vector<std::string> feature_names;
  std::pair<int, int> stft_token_shape{0, 0};
  int64_t n_valid = 0;
  int64_t n_attempted = 0;
  int64_t param_dim = 0;
  int64_t feature_dim = 0;
  int32_t n_chunks = 0;
};

namespace mc_detail {

inline bool feature_params_equal(const tvb::FeatureParams &a,
                                 const tvb::FeatureParams &b) {
  return a.fs == b.fs && a.bins == b.bins && a.order == b.order &&
         a.has_band == b.has_band && a.lo == b.lo && a.hi == b.hi &&
         a.burn_in_ms == b.burn_in_ms && a.windows_ms == b.windows_ms &&
         a.peak_threshold == b.peak_threshold &&
         a.peak_min_distance_ms == b.peak_min_distance_ms &&
         a.sc_tril == b.sc_tril && a.fcd_win_samples == b.fcd_win_samples &&
         a.fcd_step_samples == b.fcd_step_samples &&
         a.stft_win_samples == b.stft_win_samples &&
         a.stft_hop_samples == b.stft_hop_samples &&
         a.stft_f_max_hz == b.stft_f_max_hz &&
         a.fc_shrinkage == b.fc_shrinkage &&
         a.welch_nperseg == b.welch_nperseg &&
         a.welch_noverlap == b.welch_noverlap &&
         a.welch_log == b.welch_log &&
         a.soft_peak_temp == b.soft_peak_temp &&
         a.spatial_reduction == b.spatial_reduction &&
         a.roi_indices == b.roi_indices;
}

inline int64_t resolve_chunk_size(const MonteCarloConfig &cfg) {
  constexpr int64_t kMaxInt =
      static_cast<int64_t>(std::numeric_limits<int>::max());
  if (cfg.chunk_size < 0) {
    throw std::invalid_argument(
        "MonteCarloSweepRunner::run: chunk_size must be >= 0");
  }
  if (cfg.chunk_size > 0) return std::min<int64_t>(cfg.chunk_size, kMaxInt);
  int eff_threads = cfg.n_threads;
  if (eff_threads <= 0) {
#ifdef __EMSCRIPTEN__
    eff_threads = 1;
#else
    const unsigned hc = std::thread::hardware_concurrency();
    eff_threads = (hc > 0u) ? static_cast<int>(hc) : 1;
#endif
  }
  const int64_t prod = static_cast<int64_t>(4) *
                       static_cast<int64_t>(eff_threads) *
                       static_cast<int64_t>(std::max(1, cfg.width));
  return std::min<int64_t>(std::max<int64_t>(prod, 128), kMaxInt);
}

inline bool is_identity_all_vois(const std::vector<int32_t> &voi_indices,
                                 int n_voi) {
  if (voi_indices.empty()) return true;
  if (static_cast<int>(voi_indices.size()) != n_voi) return false;
  for (int k = 0; k < n_voi; ++k) {
    if (voi_indices[static_cast<size_t>(k)] != k) return false;
  }
  return true;
}

inline void validate_voi_indices(const std::vector<int32_t> &voi_indices,
                                 int n_voi) {
  for (int32_t vi : voi_indices) {
    if (vi < 0 || vi >= n_voi) {
      throw std::out_of_range(
          "MonteCarloSweepRunner: voi_index out of [0, n_voi) range");
    }
  }
}

inline int64_t extract_feature_output_slice(
    const tvb::ir::SweepFeatureOutput &fo, int row,
    const std::vector<int32_t> &voi_indices, float *dst) {
  if (fo.n_sweep <= 0 || row < 0 || row >= fo.n_sweep) {
    throw std::out_of_range(
        "MonteCarloSweepRunner: row index out of range for SweepFeatureOutput");
  }
  validate_voi_indices(voi_indices, fo.n_voi);
  const size_t row_elems = fo.data.size() / static_cast<size_t>(fo.n_sweep);
  const double *row_ptr =
      fo.data.data() + static_cast<size_t>(row) * row_elems;

  const bool all_vois = is_identity_all_vois(voi_indices, fo.n_voi);
  if (all_vois) {
    for (size_t k = 0; k < row_elems; ++k) {
      dst[k] = static_cast<float>(row_ptr[k]);
    }
    return static_cast<int64_t>(row_elems);
  }

  const int n_win = std::max(1, fo.n_windows);
  const size_t win_stride = row_elems / static_cast<size_t>(n_win);
  int64_t written = 0;
  for (int w = 0; w < n_win; ++w) {
    const double *w_ptr = row_ptr + static_cast<size_t>(w) * win_stride;
    if (fo.is_stft_tokens) {
      const size_t space_modes_f = static_cast<size_t>(fo.n_space) *
                                   static_cast<size_t>(fo.n_modes) *
                                   static_cast<size_t>(fo.n_freq);
      for (int tk = 0; tk < fo.n_tokens; ++tk) {
        const double *tk_ptr = w_ptr + static_cast<size_t>(tk) *
                                           static_cast<size_t>(fo.d_tok);
        for (int32_t vi : voi_indices) {
          const double *v_ptr = tk_ptr + static_cast<size_t>(vi) * space_modes_f;
          for (size_t k = 0; k < space_modes_f; ++k) {
            dst[written++] = static_cast<float>(v_ptr[k]);
          }
        }
      }
    } else if (fo.is_psd_raw) {
      const size_t smf = static_cast<size_t>(fo.n_space) *
                         static_cast<size_t>(fo.n_modes) *
                         static_cast<size_t>(fo.n_freq);
      for (int32_t vi : voi_indices) {
        const double *v_ptr = w_ptr + static_cast<size_t>(vi) * smf;
        for (size_t k = 0; k < smf; ++k) {
          dst[written++] = static_cast<float>(v_ptr[k]);
        }
      }
    } else if (fo.is_multi_component) {
      const size_t sm = static_cast<size_t>(fo.n_space) *
                        static_cast<size_t>(fo.n_modes);
      const size_t comp_stride = static_cast<size_t>(fo.n_voi) * sm;
      for (int c = 0; c < fo.n_components; ++c) {
        const double *c_ptr = w_ptr + static_cast<size_t>(c) * comp_stride;
        for (int32_t vi : voi_indices) {
          const double *v_ptr = c_ptr + static_cast<size_t>(vi) * sm;
          for (size_t k = 0; k < sm; ++k) {
            dst[written++] = static_cast<float>(v_ptr[k]);
          }
        }
      }
    } else {
      const size_t sm = static_cast<size_t>(fo.n_space) *
                        static_cast<size_t>(fo.n_modes);
      for (int32_t vi : voi_indices) {
        const double *v_ptr = w_ptr + static_cast<size_t>(vi) * sm;
        for (size_t k = 0; k < sm; ++k) {
          dst[written++] = static_cast<float>(v_ptr[k]);
        }
      }
    }
  }
  return written;
}

inline int64_t feature_output_slice_dim(const tvb::ir::SweepFeatureOutput &fo,
                                        const std::vector<int32_t> &voi_indices) {
  if (fo.n_sweep <= 0) return 0;
  validate_voi_indices(voi_indices, fo.n_voi);
  const size_t row_elems = fo.data.size() / static_cast<size_t>(fo.n_sweep);
  if (is_identity_all_vois(voi_indices, fo.n_voi)) {
    return static_cast<int64_t>(row_elems);
  }
  if (fo.n_voi <= 0) return 0;
  return static_cast<int64_t>(
      (row_elems / static_cast<size_t>(fo.n_voi)) * voi_indices.size());
}

}  // namespace mc_detail

class MonteCarloSweepRunner {
 public:
  using ChunkCallback =
      std::function<void(int64_t chunk_idx, const float *theta_chunk,
                         const float *feat_chunk, const uint8_t *valid_chunk,
                         int64_t n_rows)>;

  using ChunkCallbackWithDim =
      std::function<void(int64_t chunk_idx, const float *theta_chunk,
                         const float *feat_chunk, const uint8_t *valid_chunk,
                         int64_t n_rows, int64_t feature_dim)>;

  static MonteCarloResult run(
      const std::shared_ptr<const tvb::ir::CompiledNetwork> &net,
      const std::shared_ptr<const tvb::ir::MonitorPlan> &plan,
      const ProductPrior &prior,
      const std::vector<McOverrideTarget> &targets,
      const std::vector<McFeatureSpec> &feature_specs,
      const MonteCarloConfig &cfg,
      const ChunkCallback &chunk_cb = nullptr) {
    if (!chunk_cb) {
      return run_with_dim(net, plan, prior, targets, feature_specs, cfg,
                          nullptr);
    }
    return run_with_dim(
        net, plan, prior, targets, feature_specs, cfg,
        [&chunk_cb](int64_t chunk_idx, const float *th, const float *feat,
                    const uint8_t *valid, int64_t n_rows, int64_t) {
          chunk_cb(chunk_idx, th, feat, valid, n_rows);
        });
  }

  static MonteCarloResult run_with_dim(
      const std::shared_ptr<const tvb::ir::CompiledNetwork> &net,
      const std::shared_ptr<const tvb::ir::MonitorPlan> &plan,
      const ProductPrior &prior,
      const std::vector<McOverrideTarget> &targets,
      const std::vector<McFeatureSpec> &feature_specs,
      const MonteCarloConfig &cfg,
      const ChunkCallbackWithDim &chunk_cb) {
    if (!net) {
      throw std::invalid_argument(
          "MonteCarloSweepRunner::run: network must not be null");
    }
    if (!plan) {
      throw std::invalid_argument(
          "MonteCarloSweepRunner::run: plan must not be null");
    }
    prior.validate();
    const int64_t D = static_cast<int64_t>(prior.dim());
    if (D <= 0) {
      throw std::invalid_argument(
          "MonteCarloSweepRunner::run: prior dimension must be > 0");
    }
    if (static_cast<int64_t>(targets.size()) != D) {
      throw std::invalid_argument(
          "MonteCarloSweepRunner::run: targets.size() must equal prior.dim()");
    }
    for (const McOverrideTarget &tg : targets) {
      if (tg.target == tvb::ir::OverrideTarget::DerivedData) {
        throw std::invalid_argument(
            "MonteCarloSweepRunner::run: OverrideTarget::DerivedData is not supported");
      }
    }
    if (cfg.n_sims <= 0) {
      throw std::invalid_argument(
          "MonteCarloSweepRunner::run: n_sims must be > 0");
    }
    if (cfg.replace_nan_features && !std::isfinite(cfg.nan_fill_value)) {
      throw std::invalid_argument(
          "MonteCarloSweepRunner::run: nan_fill_value must be finite when replace_nan_features is true");
    }
    if (feature_specs.empty()) {
      throw std::invalid_argument(
          "MonteCarloSweepRunner::run: feature_specs must not be empty");
    }
    (void)tvb::ir::detail::checked_mul(
        static_cast<size_t>(cfg.n_sims), static_cast<size_t>(D),
        "MonteCarloSweepRunner::run: n_sims * param_dim");

    // Validate feature specs and partition into compatible SweepRunner batches.
    // Specs share a SweepRunner pass iff they have identical FeatureParams AND
    // identical monitor n_space whenever sc_tril or SpatialReduction::RoiSubset
    // is active (R1.#4 / R1.#10).
    struct SpecBatch {
      tvb::FeatureParams feature_params;
      int n_space = -1;
      bool needs_same_n_space = false;
      std::vector<int> mon_indices;
      std::vector<std::string> feat_names;
    };
    std::vector<SpecBatch> batches;
    std::vector<size_t> spec_batch_idx(feature_specs.size(), 0u);
    std::vector<size_t> spec_slot_in_batch(feature_specs.size(), 0u);
    std::vector<std::vector<size_t>> spec_feat_indices(feature_specs.size());

    for (size_t si = 0; si < feature_specs.size(); ++si) {
      const McFeatureSpec &sp = feature_specs[si];
      if (sp.monitor_idx < 0 ||
          static_cast<size_t>(sp.monitor_idx) >= plan->monitors.size()) {
        throw std::out_of_range(
            "MonteCarloSweepRunner::run: feature spec monitor_idx out of range");
      }
      if (sp.feature_names.empty()) {
        throw std::invalid_argument(
            "MonteCarloSweepRunner::run: feature_names must not be empty");
      }
      const tvb::ir::CompiledMonitor &cm =
          plan->monitors[static_cast<size_t>(sp.monitor_idx)];
      mc_detail::validate_voi_indices(sp.voi_indices, cm.n_voi);

      const bool sp_needs_same_n_space =
          !sp.feature_params.sc_tril.empty() ||
          sp.feature_params.spatial_reduction ==
              tvb::SpatialReduction::RoiSubset;
      size_t found_bi = batches.size();
      for (size_t bi = 0; bi < batches.size(); ++bi) {
        const auto &b = batches[bi];
        if (!mc_detail::feature_params_equal(b.feature_params,
                                             sp.feature_params)) {
          continue;
        }
        if ((b.needs_same_n_space || sp_needs_same_n_space) &&
            b.n_space != cm.n_space) {
          continue;
        }
        found_bi = bi;
        break;
      }
      if (found_bi == batches.size()) {
        SpecBatch nb;
        nb.feature_params = sp.feature_params;
        nb.n_space = cm.n_space;
        nb.needs_same_n_space = sp_needs_same_n_space;
        batches.push_back(std::move(nb));
      }
      SpecBatch &batch = batches[found_bi];
      spec_batch_idx[si] = found_bi;
      auto mit = std::find(batch.mon_indices.begin(), batch.mon_indices.end(),
                           sp.monitor_idx);
      if (mit == batch.mon_indices.end()) {
        spec_slot_in_batch[si] = batch.mon_indices.size();
        batch.mon_indices.push_back(sp.monitor_idx);
      } else {
        spec_slot_in_batch[si] =
            static_cast<size_t>(mit - batch.mon_indices.begin());
      }
      for (const std::string &fn : sp.feature_names) {
        auto fit = std::find(batch.feat_names.begin(), batch.feat_names.end(),
                             fn);
        if (fit == batch.feat_names.end()) {
          spec_feat_indices[si].push_back(batch.feat_names.size());
          batch.feat_names.push_back(fn);
        } else {
          spec_feat_indices[si].push_back(
              static_cast<size_t>(fit - batch.feat_names.begin()));
        }
      }
    }

    const int64_t chunk_sz = mc_detail::resolve_chunk_size(cfg);
    MonteCarloResult out;
    out.param_dim = D;
    out.n_attempted = cfg.n_sims;
    out.valid_mask.assign(static_cast<size_t>(cfg.n_sims), uint8_t{0});

    std::vector<double> theta_row_f64(static_cast<size_t>(D), 0.0);
    std::vector<float> chunk_theta;
    std::vector<float> chunk_feat;
    std::vector<uint8_t> chunk_valid;
    int64_t F = -1;
    int32_t chunk_idx = 0;

    for (int64_t start = 0; start < cfg.n_sims; start += chunk_sz) {
      const int64_t cur_n = std::min<int64_t>(chunk_sz, cfg.n_sims - start);
      if (cur_n > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error(
            "MonteCarloSweepRunner::run: chunk size exceeds INT_MAX");
      }
      chunk_theta.resize(tvb::ir::detail::checked_mul(
          static_cast<size_t>(cur_n), static_cast<size_t>(D),
          "MonteCarloSweepRunner::run: chunk_theta"));

      tvb::ir::SweepConfig base_sc;
      base_sc.n_sweep = static_cast<int>(cur_n);
      base_sc.width = cfg.width;
      base_sc.n_threads = cfg.n_threads;
      base_sc.n_steps = cfg.n_steps;
      base_sc.retain_traces = false;
      base_sc.shared_noise = cfg.shared_noise;
      base_sc.seed = cfg.noise_seed;
      base_sc.has_seed = true;
      base_sc.initial_states = cfg.initial_states;
      base_sc.worker_scratch_budget_bytes = cfg.worker_scratch_budget_bytes;

      base_sc.row_seeds.resize(static_cast<size_t>(cur_n));
      for (int64_t l = 0; l < cur_n; ++l) {
        const uint64_t gi = static_cast<uint64_t>(start + l);
        base_sc.row_seeds[static_cast<size_t>(l)] =
            cfg.shared_noise ? cfg.noise_seed
                             : tvb::philox4x32_sweep_key(cfg.noise_seed, gi);
      }

      base_sc.overrides.clear();
      std::vector<std::vector<size_t>> dim_override_slots(static_cast<size_t>(D));
      std::vector<float> cv_safe_defaults(static_cast<size_t>(D), 1.0f);
      std::vector<double> cv_min_safe(static_cast<size_t>(D), 0.0);
      auto push_override_slot = [&](int64_t d, const McOverrideTarget &tg,
                                    int32_t idx_val) {
        tvb::ir::SweepOverrideSpec ov;
        ov.target = tg.target;
        ov.index = idx_val;
        ov.param_idx = tg.param_idx;
        ov.node_idx = tg.node_idx;
        ov.stim_idx = tg.stim_idx;
        ov.values.resize(static_cast<size_t>(cur_n));
        dim_override_slots[static_cast<size_t>(d)].push_back(
            base_sc.overrides.size());
        base_sc.overrides.push_back(std::move(ov));
      };
      for (int64_t d = 0; d < D; ++d) {
        const McOverrideTarget &tg = targets[static_cast<size_t>(d)];
        std::vector<int32_t> unique_indices;
        unique_indices.reserve(1u + tg.extra_target_indices.size());
        unique_indices.push_back(tg.target_idx);
        for (int32_t extra_idx : tg.extra_target_indices) {
          if (std::find(unique_indices.begin(), unique_indices.end(),
                        extra_idx) == unique_indices.end()) {
            unique_indices.push_back(extra_idx);
          }
        }
        for (int32_t idx_val : unique_indices) {
          push_override_slot(d, tg, idx_val);
        }
        if (tg.target == tvb::ir::OverrideTarget::ProjectionCv) {
          constexpr uint64_t kMaxHorizonHard = uint64_t{1} << 20;
          size_t total_ring_bytes_per_step = 0u;
          std::vector<int32_t> seen_src_subnets;
          for (int32_t pi : unique_indices) {
            if (pi < 0 ||
                static_cast<size_t>(pi) >= net->projections.size()) {
              continue;
            }
            const auto &p = net->projections[static_cast<size_t>(pi)];
            if (p.src_subnet < 0 ||
                static_cast<size_t>(p.src_subnet) >= net->subnets.size()) {
              continue;
            }
            if (std::find(seen_src_subnets.begin(), seen_src_subnets.end(),
                          p.src_subnet) != seen_src_subnets.end()) {
              continue;
            }
            seen_src_subnets.push_back(p.src_subnet);
            const auto &src = net->subnets[static_cast<size_t>(p.src_subnet)];
            const size_t n_cv = std::max<size_t>(1u, src.hist_cvars.size());
            const size_t h_nodes =
                static_cast<size_t>(std::max(1, src.hist_n_nodes));
            const size_t n_m = static_cast<size_t>(std::max(1, src.n_modes));
            const size_t w_sz = static_cast<size_t>(std::max(1, cfg.width));
            const size_t step_b = tvb::ir::detail::checked_mul(
                tvb::ir::detail::checked_mul(
                    tvb::ir::detail::checked_mul(
                        n_cv, h_nodes,
                        "MonteCarloSweepRunner: cv ring n_cv*nodes"),
                    n_m, "MonteCarloSweepRunner: cv ring modes"),
                tvb::ir::detail::checked_mul(
                    w_sz, sizeof(float),
                    "MonteCarloSweepRunner: cv ring width*f32"),
                "MonteCarloSweepRunner: cv ring step bytes");
            total_ring_bytes_per_step = tvb::ir::sweep_detail::checked_add(
                total_ring_bytes_per_step, step_b,
                "MonteCarloSweepRunner: cv total ring step bytes");
          }
          uint64_t max_h_cap = kMaxHorizonHard;
          if (cfg.worker_scratch_budget_bytes > 0u &&
              total_ring_bytes_per_step > 0u) {
            const size_t ring_budget = cfg.worker_scratch_budget_bytes / 2u;
            const size_t raw_steps = ring_budget / total_ring_bytes_per_step;
            uint64_t pow2_cap = 1u;
            while (pow2_cap <= static_cast<uint64_t>(raw_steps) / 2u &&
                   pow2_cap < kMaxHorizonHard) {
              pow2_cap <<= 1u;
            }
            max_h_cap = std::min<uint64_t>(kMaxHorizonHard, pow2_cap);
          }

          auto consider_proj = [&](int32_t pi) {
            if (pi < 0 ||
                static_cast<size_t>(pi) >= net->projections.size()) {
              return;
            }
            const auto &p = net->projections[static_cast<size_t>(pi)];
            if (p.cv > 0.0f && std::isfinite(p.cv)) {
              cv_safe_defaults[static_cast<size_t>(d)] =
                  std::max(cv_safe_defaults[static_cast<size_t>(d)], p.cv);
            }
            float max_len = 0.0f;
            for (float lv : p.lengths) {
              if (lv > max_len) max_len = lv;
            }
            if (max_len > 0.0f && p.src_subnet >= 0 &&
                static_cast<size_t>(p.src_subnet) < net->subnets.size()) {
              const auto &src =
                  net->subnets[static_cast<size_t>(p.src_subnet)];
              if (src.dt > 0.0) {
                const uint64_t subnet_h_cap = std::min<uint64_t>(
                    kMaxHorizonHard,
                    std::max<uint64_t>(max_h_cap,
                                       static_cast<uint64_t>(src.H_cap)));
                const int margin =
                    (p.delay_interp == tvb::ir::DelayInterp::CubicHermite)
                        ? 2
                        : (p.delay_interp == tvb::ir::DelayInterp::Linear ? 1
                                                                          : 0);
                // Keep SweepRunner's req_horizon < (1 << 20) and
                // next_pow2_u32(req_horizon + 2) <= subnet_h_cap.
                const uint64_t overhead = static_cast<uint64_t>(margin) + 3u;
                const double eff_steps =
                    (subnet_h_cap > overhead)
                        ? static_cast<double>(subnet_h_cap - overhead)
                        : 1.0;
                const double floor_cv =
                    static_cast<double>(max_len) / (src.dt * eff_steps);
                if (floor_cv > cv_min_safe[static_cast<size_t>(d)]) {
                  cv_min_safe[static_cast<size_t>(d)] = floor_cv;
                }
              }
            }
          };
          for (int32_t pi : unique_indices) {
            consider_proj(pi);
          }
          cv_safe_defaults[static_cast<size_t>(d)] = static_cast<float>(
              std::max<double>(cv_safe_defaults[static_cast<size_t>(d)],
                               cv_min_safe[static_cast<size_t>(d)] * 2.0 +
                                   1e-6));
        }
      }

      std::vector<uint8_t> sim_nonfinite(static_cast<size_t>(cur_n), uint8_t{0});
      constexpr double kFloatMax =
          static_cast<double>(std::numeric_limits<float>::max());

      for (int64_t l = 0; l < cur_n; ++l) {
        const int64_t gi = start + l;
        prior.sample_row(cfg.master_seed, gi, theta_row_f64.data());
        for (int64_t d = 0; d < D; ++d) {
          const double th_raw = theta_row_f64[static_cast<size_t>(d)];
          chunk_theta[static_cast<size_t>(l) * static_cast<size_t>(D) +
                      static_cast<size_t>(d)] =
              prior.dims[static_cast<size_t>(d)].clamp_f32_in_support(th_raw);
          const double phys =
              prior.dims[static_cast<size_t>(d)].apply_transform(th_raw);
          const auto tgt = targets[static_cast<size_t>(d)].target;
          const bool needs_nonneg =
              (tgt == tvb::ir::OverrideTarget::SubnetNsig ||
               tgt == tvb::ir::OverrideTarget::SubnetNoiseScale ||
               tgt == tvb::ir::OverrideTarget::MonitorObsNoiseScale);
          const bool needs_pos =
              (tgt == tvb::ir::OverrideTarget::ProjectionCv);
          bool phys_bad =
              !std::isfinite(phys) || phys > kFloatMax || phys < -kFloatMax;
          float phys_f = 0.0f;
          if (!phys_bad) {
            phys_f = static_cast<float>(phys);
            if (!std::isfinite(phys_f) || (needs_nonneg && phys_f < 0.0f) ||
                (needs_pos &&
                 (!(phys_f > 0.0f) ||
                  static_cast<double>(phys_f) <=
                      cv_min_safe[static_cast<size_t>(d)]))) {
              phys_bad = true;
            }
          }
          if (phys_bad) {
            phys_f =
                needs_pos ? cv_safe_defaults[static_cast<size_t>(d)] : 0.0f;
            sim_nonfinite[static_cast<size_t>(l)] = 1u;
          }
          for (size_t ov_slot : dim_override_slots[static_cast<size_t>(d)]) {
            base_sc.overrides[ov_slot].values[static_cast<size_t>(l)] = phys_f;
          }
        }
      }

      std::vector<tvb::ir::SweepResult> batch_results;
      batch_results.reserve(batches.size());
      for (size_t bi = 0; bi < batches.size(); ++bi) {
        const SpecBatch &b = batches[bi];
        tvb::ir::SweepConfig sc_b =
            (bi + 1u == batches.size()) ? std::move(base_sc) : base_sc;
        sc_b.feature_monitor_indices = b.mon_indices;
        sc_b.feature_monitor_idx = b.mon_indices[0];
        sc_b.feature_names = b.feat_names;
        sc_b.feature_params = b.feature_params;
        tvb::ir::SweepRunner runner(net, plan, std::move(sc_b));
        tvb::ir::SweepResult sr = runner.run();
        if (sr.had_non_finite.size() == static_cast<size_t>(cur_n)) {
          for (int64_t l = 0; l < cur_n; ++l) {
            sim_nonfinite[static_cast<size_t>(l)] |=
                sr.had_non_finite[static_cast<size_t>(l)];
          }
        }
        batch_results.push_back(std::move(sr));
      }

      // Compute F, feature column names, and stft_token_shape on chunk 0.
      if (F < 0) {
        int64_t total_f = 0;
        out.feature_names.clear();
        for (size_t si = 0; si < feature_specs.size(); ++si) {
          const McFeatureSpec &sp = feature_specs[si];
          const auto &slot_fvec =
              batch_results[spec_batch_idx[si]]
                  .monitor_features[spec_slot_in_batch[si]];
          int64_t spec_dim = 0;
          for (size_t fj = 0; fj < sp.feature_names.size(); ++fj) {
            const size_t fi = spec_feat_indices[si][fj];
            const auto &fo = slot_fvec[fi];
            const int64_t d_f =
                mc_detail::feature_output_slice_dim(fo, sp.voi_indices);
            if (fo.is_stft_tokens && out.stft_token_shape.second == 0 &&
                fo.n_tokens > 0 && d_f > 0) {
              const int64_t denom =
                  static_cast<int64_t>(std::max(1, fo.n_windows)) *
                  static_cast<int64_t>(std::max(1, fo.n_tokens));
              out.stft_token_shape = {fo.n_tokens,
                                      static_cast<int>(d_f / denom)};
            }
            if (d_f == 1) {
              out.feature_names.push_back(fo.name);
            } else {
              for (int64_t k = 0; k < d_f; ++k) {
                out.feature_names.push_back(
                    fo.name + "_" + std::to_string(k));
              }
            }
            spec_dim += d_f;
          }
          if (sp.expected_offset >= 0 && sp.expected_offset != total_f) {
            throw std::invalid_argument(
                "MonteCarloSweepRunner::run: feature expected_offset mismatch");
          }
          if (sp.expected_dim >= 0 && sp.expected_dim != spec_dim) {
            throw std::invalid_argument(
                "MonteCarloSweepRunner::run: feature expected_dim mismatch");
          }
          total_f += spec_dim;
        }
        if (total_f <= 0) {
          throw std::invalid_argument(
              "MonteCarloSweepRunner::run: feature_dim must be > 0");
        }
        F = total_f;
        out.feature_dim = F;
      }

      chunk_feat.resize(tvb::ir::detail::checked_mul(
          static_cast<size_t>(cur_n), static_cast<size_t>(F),
          "MonteCarloSweepRunner::run: chunk_feat"));
      chunk_valid.assign(static_cast<size_t>(cur_n), uint8_t{1});

      for (int64_t l = 0; l < cur_n; ++l) {
        float *row_f =
            chunk_feat.data() + static_cast<size_t>(l) * static_cast<size_t>(F);
        int64_t col = 0;
        for (size_t si = 0; si < feature_specs.size(); ++si) {
          const McFeatureSpec &sp = feature_specs[si];
          const auto &slot_fvec =
              batch_results[spec_batch_idx[si]]
                  .monitor_features[spec_slot_in_batch[si]];
          for (size_t fj = 0; fj < sp.feature_names.size(); ++fj) {
            const size_t fi = spec_feat_indices[si][fj];
            col += mc_detail::extract_feature_output_slice(
                slot_fvec[fi], static_cast<int>(l), sp.voi_indices,
                row_f + col);
          }
        }

        bool is_ok = (sim_nonfinite[static_cast<size_t>(l)] == 0u);
        if (is_ok) {
          for (int64_t k = 0; k < F; ++k) {
            float fv = row_f[k];
            if (!std::isfinite(fv)) {
              if (cfg.replace_nan_features) {
                fv = cfg.nan_fill_value;
                row_f[k] = fv;
              } else {
                is_ok = false;
                break;
              }
            }
            if (cfg.state_abs_bound > 0.0 &&
                std::fabs(static_cast<double>(fv)) > cfg.state_abs_bound) {
              is_ok = false;
              break;
            }
          }
        }
        for (int64_t d = 0; d < D; ++d) {
          if (!std::isfinite(
                  chunk_theta[static_cast<size_t>(l) * static_cast<size_t>(D) +
                              static_cast<size_t>(d)])) {
            is_ok = false;
            break;
          }
        }
        chunk_valid[static_cast<size_t>(l)] = is_ok ? uint8_t{1} : uint8_t{0};
        out.valid_mask[static_cast<size_t>(start + l)] =
            chunk_valid[static_cast<size_t>(l)];
        if (is_ok) out.n_valid += 1;

        if (!cfg.discard_invalid || is_ok) {
          const float *th_row =
              chunk_theta.data() +
              static_cast<size_t>(l) * static_cast<size_t>(D);
          out.theta.insert(out.theta.end(), th_row, th_row + D);
          out.features.insert(out.features.end(), row_f, row_f + F);
        }
      }

      if (chunk_cb) {
        chunk_cb(chunk_idx, chunk_theta.data(), chunk_feat.data(),
                 chunk_valid.data(), cur_n, F);
      }
      chunk_idx += 1;
    }

    out.n_chunks = chunk_idx;
    return out;
  }
};

}  // namespace infer
}  // namespace tvb
