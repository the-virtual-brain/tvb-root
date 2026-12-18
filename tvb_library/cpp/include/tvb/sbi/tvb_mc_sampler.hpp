#pragma once
/// @file tvb_mc_sampler.hpp
/// @brief Pure C++17 chunked online Monte Carlo simulator sampler for TVB SBI.
///
/// Zero Python / nanobind dependencies; compiles cleanly with GCC, Clang,
/// AppleClang, MSVC, and Emscripten wasm32.
/// Guarantees bit-identical `(theta[i], features[i])` for every global sample
/// index `i` regardless of `chunk_size`, `n_threads`, or SIMD width, by keying
/// both prior draws `(master_seed, i)` and simulation noise seeds
/// `(noise_seed, i)` deterministically on the global sample index `i`.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../core/thread_pool.hpp"
#include "../sim/tvb_features.hpp"
#include "../core/tvb_rng.hpp"
#include "../sim/tvb_compiled_network.hpp"
#include "../sim/tvb_monitor_plan.hpp"
#include "../fit/tvb_priors.hpp"
#include "../sim/tvb_sweep.hpp"
#include "../sim/tvb_sweep_vulkan.hpp"

namespace tvb {
namespace infer {

/// @addtogroup tvb_sbi
/// @{

/// @brief Mapping from a prior dimension to a simulation IR parameter/coupling/monitor slot.
struct McOverrideTarget {
  /// Target IR override category (`SubnetParam`, `ProjectionScale`, `ProjectionCv`, etc.).
  tvb::ir::OverrideTarget target = tvb::ir::OverrideTarget::SubnetParam;
  /// Target subnet, projection, or monitor index.
  int32_t target_idx = 0;  // subnet, projection, or monitor index
  /// Parameter, coupling-param, or stimulus index within the target.
  int32_t param_idx = -1;
  /// Node index (`-1` for global, `-2` for regional).
  int32_t node_idx = -1;
  /// Stimulus index when `target == SubnetStimScale`.
  int32_t stim_idx = -1;
  /// Optional broadcast target indices (e.g., for `ProjectionCv`).
  std::vector<int32_t> extra_target_indices;  // optional broadcast targets (e.g. ProjectionCv)
};

/// @brief Specification of summary features extracted from a monitor during Monte Carlo sampling.
struct McFeatureSpec {
  /// Monitor index inside @ref tvb::ir::MonitorPlan.
  int32_t monitor_idx = 0;
  /// Variable-of-interest indices (`empty` selects all monitor VOIs).
  std::vector<int32_t> voi_indices;  // empty => all monitor VOIs
  /// Canonical summary feature names to extract.
  std::vector<std::string> feature_names;
  /// Feature extraction parameters (bandpass, Welch, FCD, STFT, spatial reduction).
  tvb::FeatureParams feature_params{};
  /// Optional expected offset inside flattened feature vector (`-1` disables check).
  int64_t expected_offset = -1;
  /// Optional expected slice width (`-1` disables check).
  int64_t expected_dim = -1;
};

/// @brief Execution configuration for @ref MonteCarloSweepRunner.
struct MonteCarloConfig {
  /// Total number of prior-predictive simulation attempts.
  int64_t n_sims = 1024;
  /// Chunk size (`0` selects `max(4 * eff_threads * width, 128)` on CPU, or `min(n_sims, 2048)` on GPU).
  int64_t chunk_size = 0;  // 0 => CPU: max(4 * eff_threads * width, 128); GPU: min(n_sims, 2048)
  /// SIMD vector lane width hint (`width` in CPU sweep workers).
  int width = 8;
  /// Worker thread count (`0` selects `hardware_concurrency`).
  int n_threads = 0;  // 0 => auto hardware_concurrency
  /// Simulation step count override (`0` uses network default).
  int n_steps = 0;
  /// Master seed for deterministic Philox4x32 prior sampling.
  uint64_t master_seed = 42u;
  /// Base seed for per-sample simulation noise streams.
  uint64_t noise_seed = 1337u;
  /// Reuse identical noise realization across all simulations when `true`.
  bool shared_noise = false;
  /// Drop non-finite or out-of-bounds samples when `true`.
  bool discard_invalid = true;
  /// Optional magnitude cutoff (`> 0` rejects samples with `|feat| > state_abs_bound`).
  double state_abs_bound = 0.0;  // > 0 => reject |feat| > state_abs_bound
  /// Optional per-subnet initial state overrides.
  std::vector<std::vector<float>> initial_states;
  /// Soft per-worker scratch memory cap in bytes.
  size_t worker_scratch_budget_bytes = 64ull * 1024ull * 1024ull;
  /// Replace `NaN` features with `nan_fill_value` instead of discarding when `true`.
  bool replace_nan_features = false;
  /// Replacement value used when `replace_nan_features` is `true`.
  float nan_fill_value = 0.0f;
  /// Explicit sweep execution device (`""`, `"auto"`, `"cpu"`, `"vulkan"`, `"metal"`, `"webgpu"`).
  std::string device;
  /// Whether @ref device was explicitly requested by the caller (disables CPU fallback on error).
  bool device_explicit = false;
};

/// @brief Aggregated parameter-feature dataset and device diagnostics from Monte Carlo sampling.
struct MonteCarloResult {
  /// Valid parameter vectors `[n_actual, D]` row-major.
  std::vector<float> theta;          // [n_actual, D] row-major
  /// Valid summary features `[n_actual, F]` row-major.
  std::vector<float> features;       // [n_actual, F] row-major
  /// Per-attempt validity flags `[n_attempted]` (`1` = valid, `0` = invalid).
  std::vector<uint8_t> valid_mask;   // [n_attempted] (1 = valid, 0 = invalid)
  /// Flattened feature column names `[feature_dim]`.
  std::vector<std::string> feature_names;
  /// Token shape `(n_tokens, d_tok)` when extracting STFT tokens.
  std::pair<int, int> stft_token_shape{0, 0};
  /// Number of valid simulated samples retained.
  int64_t n_valid = 0;
  /// Total simulation attempts executed.
  int64_t n_attempted = 0;
  /// Prior parameter dimensionality `D`.
  int64_t param_dim = 0;
  /// Extracted summary feature dimensionality `F`.
  int64_t feature_dim = 0;
  /// Number of chunks executed.
  int32_t n_chunks = 0;
  /// Backend device identifier actually used.
  std::string device_used = "cpu-openmp";
  /// Human-readable backend device name.
  std::string device_name = "CPU OpenMP";
  /// GPU batch size used (`0` on CPU).
  int gpu_batch_size = 0;
  /// Whether a supported GPU was available when CPU execution was chosen.
  bool warn_gpu_available = false;
  /// Name of available GPU device when @ref warn_gpu_available is `true`.
  std::string available_gpu_name;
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

inline bool will_use_gpu_device(
    const tvb::ir::CompiledNetwork &net, const MonteCarloConfig &cfg) {
  std::string norm = tvb::ir::gpu_detail::trim_lower_ascii(cfg.device);
  if (norm.empty() && !cfg.device_explicit) {
    if (const char *env = std::getenv("TVB_SWEEP_DEVICE")) {
      norm = tvb::ir::gpu_detail::trim_lower_ascii(env);
    }
  }
  if (norm.empty() || norm == "cpu" || norm == "cpu-openmp") {
    return false;
  }
  if (norm != "auto" && norm.rfind("vulkan", 0) != 0 &&
      norm.rfind("metal", 0) != 0 && norm.rfind("webgpu", 0) != 0) {
    return false;
  }
  tvb::ir::SweepBackendSupport sup;
  sup.vulkan_supported = tvb::ir::vulkan_supports_network(net, &sup.vulkan_reason);
  sup.vulkan_probe_diag = tvb::ir::gpu_detail::cached_vulkan_probe()->diagnostic;
  sup.metal_supported = tvb::ir::metal::metal_supports_network(net, &sup.metal_reason);
  sup.webgpu_supported =
      tvb::ir::webgpu::webgpu_supports_network(net, &sup.webgpu_reason);
  try {
    const auto res = tvb::ir::resolve_sweep_device_from_list(
        tvb::ir::available_sweep_devices(), cfg.device, cfg.device_explicit, sup);
    return res.device.kind == tvb::ir::SweepDeviceKind::Vulkan ||
           res.device.kind == tvb::ir::SweepDeviceKind::Metal ||
           res.device.kind == tvb::ir::SweepDeviceKind::WebGPU;
  } catch (...) {
    return false;
  }
}

inline bool will_use_vulkan_device(
    const tvb::ir::CompiledNetwork &net, const MonteCarloConfig &cfg) {
  return will_use_gpu_device(net, cfg);
}

inline int64_t resolve_chunk_size(
    const MonteCarloConfig &cfg,
    const tvb::ir::CompiledNetwork *net = nullptr) {
  constexpr int64_t kMaxInt =
      static_cast<int64_t>(std::numeric_limits<int>::max());
  if (cfg.chunk_size < 0) {
    throw std::invalid_argument(
        "MonteCarloSweepRunner::run: chunk_size must be >= 0");
  }
  if (cfg.chunk_size > 0) return std::min<int64_t>(cfg.chunk_size, kMaxInt);
  if (net != nullptr && will_use_gpu_device(*net, cfg)) {
    // Saturate GPU lanes and amortize GPU setup across larger chunks;
    // the GPU executor's auto-batcher shrinks B_batch if VRAM is tight.
    constexpr int64_t kGpuDefaultChunk = 2048;
    const int64_t eff =
        (cfg.n_sims > 0) ? std::min<int64_t>(cfg.n_sims, kGpuDefaultChunk)
                         : kGpuDefaultChunk;
    return std::min<int64_t>(std::max<int64_t>(eff, 1), kMaxInt);
  }
  int eff_threads = cfg.n_threads;
  if (eff_threads <= 0) {
    eff_threads = tvb::core::ThreadPool::hardware_threads();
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

/// @brief Chunked CPU/GPU Monte Carlo simulator runner for prior-predictive and SBI dataset generation.
class MonteCarloSweepRunner {
 public:
  /// @brief Streaming per-chunk callback `(chunk_idx, theta_chunk, feat_chunk, valid_chunk, n_rows)`.
  using ChunkCallback =
      std::function<void(int64_t chunk_idx, const float *theta_chunk,
                         const float *feat_chunk, const uint8_t *valid_chunk,
                         int64_t n_rows)>;

  /// @brief Streaming per-chunk callback additionally receiving `feature_dim`.
  using ChunkCallbackWithDim =
      std::function<void(int64_t chunk_idx, const float *theta_chunk,
                         const float *feat_chunk, const uint8_t *valid_chunk,
                         int64_t n_rows, int64_t feature_dim)>;

  /// @brief Execute chunked prior sampling, simulation, and feature extraction.
  /// @param net Compiled brain network model.
  /// @param plan Monitor plan specifying recorded observations.
  /// @param prior Joint product prior over swept parameters.
  /// @param targets Parameter override targets matching `prior.dim()`.
  /// @param feature_specs Summary feature extractors to run per monitor.
  /// @param cfg Execution, seeding, chunking, and device configuration.
  /// @param chunk_cb Optional per-chunk streaming callback (receives `nullptr` feature buffer on empty chunk).
  /// @return Aggregated @ref MonteCarloResult across all chunks.
  /// @throws std::invalid_argument On null network/plan or mismatched prior/targets.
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

  /// @brief Execute chunked Monte Carlo sampling invoking @p chunk_cb with explicit `feature_dim`.
  /// @param net Compiled brain network model.
  /// @param plan Monitor plan specifying recorded observations.
  /// @param prior Joint product prior over swept parameters.
  /// @param targets Parameter override targets matching `prior.dim()`.
  /// @param feature_specs Summary feature extractors to run per monitor.
  /// @param cfg Execution, seeding, chunking, and device configuration.
  /// @param chunk_cb Optional per-chunk streaming callback also receiving `feature_dim`.
  /// @return Aggregated @ref MonteCarloResult across all chunks.
  /// @throws std::invalid_argument On null network/plan, mismatched targets, or invalid `cfg`.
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

    const int64_t chunk_sz = mc_detail::resolve_chunk_size(cfg, net.get());
    const int64_t max_chunk_n = std::min<int64_t>(chunk_sz, cfg.n_sims);

    // Precompute single-row retained-trace bytes so multi-SpecBatch pipelines
    // can run ONE simulation per chunk and evaluate all SpecBatches on host
    // whenever traces fit within a bounded per-chunk budget.
    size_t single_row_trace_bytes = 0u;
    bool trace_bytes_overflow = false;
    if (batches.size() > 1u && cfg.n_steps >= 0) {
      for (size_t mi = 0; mi < plan->monitors.size(); ++mi) {
        const tvb::ir::CompiledMonitor &cm = plan->monitors[mi];
        std::vector<double> tmp_times;
        const int n_em = tvb::ir::sweep_detail::precompute_monitor_schedule(
            cm, cfg.n_steps, tmp_times);
        if (n_em <= 0) continue;
        const size_t nv = static_cast<size_t>(std::max(0, cm.n_voi));
        const size_t ns = static_cast<size_t>(std::max(0, cm.n_space));
        const size_t nm = static_cast<size_t>(std::max(0, cm.n_out_modes));
        if (nv == 0u || ns == 0u || nm == 0u) continue;
        const size_t lim = std::numeric_limits<size_t>::max() / sizeof(float);
        if (nv > lim / ns || (nv * ns) > lim / nm) {
          trace_bytes_overflow = true;
          break;
        }
        const size_t n_ser = nv * ns * nm;
        if (static_cast<size_t>(n_em) > lim / n_ser) {
          trace_bytes_overflow = true;
          break;
        }
        const size_t mon_b =
            static_cast<size_t>(n_em) * n_ser * sizeof(float);
        if (mon_b > std::numeric_limits<size_t>::max() - single_row_trace_bytes) {
          trace_bytes_overflow = true;
          break;
        }
        single_row_trace_bytes += mon_b;
      }
      // Validate all SpecBatches up front so single-pass fails identically to multi-pass.
      for (const SpecBatch &b : batches) {
        for (const std::string &fn : b.feat_names) {
          const auto *sp_reg = tvb::detail::find_online_feature_spec(fn);
          if (sp_reg == nullptr) {
            throw std::invalid_argument(
                "MonteCarloSweepRunner::run: unknown feature '" + fn + "'");
          }
          const std::string &canon = sp_reg->canonical_name;
          if (canon == "moments" &&
              (b.feature_params.order < 0 || b.feature_params.order > 4)) {
            throw std::invalid_argument(
                "MonteCarloSweepRunner::run: moments requires 0 <= order <= 4");
          }
          if (canon == "spectrum_moments" &&
              (b.feature_params.order < 0 || b.feature_params.order > 64)) {
            throw std::invalid_argument(
                "MonteCarloSweepRunner::run: spectrum_moments requires 0 <= order <= 64");
          }
          if (canon == "entropy" && b.feature_params.bins <= 0) {
            throw std::invalid_argument(
                "MonteCarloSweepRunner::run: entropy requires bins > 0");
          }
          if ((sp_reg->tier == tvb::ir::FeatureTier::Tier2Welch ||
               canon == "stft_tokens") &&
              (!std::isfinite(b.feature_params.fs) ||
               b.feature_params.fs <= 0.0)) {
            throw std::invalid_argument(
                "MonteCarloSweepRunner::run: spectral/STFT features require finite fs > 0");
          }
        }
        for (int fmi : b.mon_indices) {
          const tvb::ir::CompiledMonitor &fm =
              plan->monitors[static_cast<size_t>(fmi)];
          tvb::validate_feature_params(b.feature_params, fm.n_space);
          const int n_sp_eff =
              tvb::effective_spatial_count(b.feature_params, fm.n_space);
          const size_t n_pairs_eff =
              (n_sp_eff >= 2)
                  ? (tvb::ir::detail::checked_mul(
                         static_cast<size_t>(n_sp_eff),
                         static_cast<size_t>(n_sp_eff - 1),
                         "MonteCarloSweepRunner: n_pairs_eff") /
                     2u)
                  : 0u;
          if (!b.feature_params.sc_tril.empty() && n_pairs_eff > 0u &&
              b.feature_params.sc_tril.size() != n_pairs_eff &&
              std::find(b.feat_names.begin(), b.feat_names.end(),
                        "fc_sc_corr") != b.feat_names.end()) {
            throw std::invalid_argument(
                "MonteCarloSweepRunner: sc_tril size does not match "
                "n_space * (n_space - 1) / 2");
          }
        }
      }
    }
#ifdef __EMSCRIPTEN__
    const size_t single_pass_trace_budget = std::min<size_t>(
        cfg.worker_scratch_budget_bytes, size_t{32ull * 1024ull * 1024ull});
#else
    constexpr size_t kDefaultScratchBudget = size_t{64ull * 1024ull * 1024ull};
    constexpr size_t kMaxDefaultTraceBudget = size_t{256ull * 1024ull * 1024ull};
    const size_t single_pass_trace_budget =
        (cfg.worker_scratch_budget_bytes < kDefaultScratchBudget)
            ? cfg.worker_scratch_budget_bytes
            : std::max<size_t>(cfg.worker_scratch_budget_bytes,
                               kMaxDefaultTraceBudget);
#endif
    const bool use_single_pass_multi =
        (batches.size() > 1u) && !trace_bytes_overflow &&
        (single_row_trace_bytes == 0u ||
         static_cast<size_t>(max_chunk_n) <=
             single_pass_trace_budget / single_row_trace_bytes);

    MonteCarloResult out;
    out.param_dim = D;
    out.n_attempted = cfg.n_sims;
    out.valid_mask.assign(static_cast<size_t>(cfg.n_sims), uint8_t{0});
    bool recorded_device_info = false;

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
      base_sc.device = cfg.device;
      base_sc.device_explicit = cfg.device_explicit;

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

      auto record_device_meta = [&](const tvb::ir::SweepResult &sr) {
        if (!recorded_device_info) {
          out.device_used = sr.device_used;
          out.device_name = sr.device_name;
          out.gpu_batch_size = sr.gpu_batch_size;
          out.warn_gpu_available = sr.warn_gpu_available;
          out.available_gpu_name = sr.available_gpu_name;
          recorded_device_info = true;
        } else if (sr.gpu_batch_size > out.gpu_batch_size) {
          out.gpu_batch_size = sr.gpu_batch_size;
        }
      };

      std::vector<tvb::ir::SweepResult> batch_results;
      batch_results.reserve(batches.size());
      if (use_single_pass_multi) {
        // Single simulation pass per chunk with retain_traces=true, then
        // evaluate all SpecBatches on host without repeating ODE/SDE integration.
        tvb::ir::SweepConfig sc_sim = std::move(base_sc);
        sc_sim.retain_traces = true;
        sc_sim.feature_names.clear();
        sc_sim.feature_monitor_indices.clear();
        tvb::ir::SweepRunner runner(net, plan, std::move(sc_sim));
        tvb::ir::SweepResult sim_sr = runner.run();
        record_device_meta(sim_sr);
        if (sim_sr.had_non_finite.size() == static_cast<size_t>(cur_n)) {
          for (int64_t l = 0; l < cur_n; ++l) {
            sim_nonfinite[static_cast<size_t>(l)] |=
                sim_sr.had_non_finite[static_cast<size_t>(l)];
          }
        }

        batch_results.resize(batches.size());
        for (size_t bi = 0; bi < batches.size(); ++bi) {
          batch_results[bi].n_sweep = static_cast<int>(cur_n);
          batch_results[bi].n_completed = static_cast<int>(cur_n);
          batch_results[bi].monitor_features.resize(batches[bi].mon_indices.size());
        }

        // Map each referenced monitor -> list of (batch_idx, slot_in_batch)
        // so each (monitor, row) trace is transposed at most ONCE.
        std::vector<std::vector<std::pair<size_t, size_t>>> mon_to_batch_slots(
            plan->monitors.size());
        for (size_t bi = 0; bi < batches.size(); ++bi) {
          for (size_t slot = 0; slot < batches[bi].mon_indices.size(); ++slot) {
            const size_t mi = static_cast<size_t>(batches[bi].mon_indices[slot]);
            mon_to_batch_slots[mi].push_back({bi, slot});
          }
        }

        int eff_feat_threads = cfg.n_threads;
        if (eff_feat_threads <= 0) {
          eff_feat_threads = tvb::core::ThreadPool::hardware_threads();
        }

        for (size_t mi = 0; mi < plan->monitors.size(); ++mi) {
          if (mon_to_batch_slots[mi].empty()) continue;
          const tvb::ir::CompiledMonitor &fm = plan->monitors[mi];
          const tvb::ir::SweepMonitorOutput &mo = sim_sr.monitor_outputs[mi];
          const int n_emit = mo.n_emit;
          const size_t n_emit_sz = static_cast<size_t>(std::max(0, n_emit));
          const size_t n_series_raw =
              static_cast<size_t>(std::max(0, fm.n_voi)) *
              static_cast<size_t>(std::max(0, fm.n_space)) *
              static_cast<size_t>(std::max(0, fm.n_out_modes));
          const double *times_ptr =
              mo.times.empty() ? nullptr : mo.times.data();

          auto process_row = [&](int64_t l, std::vector<float> &row_ts,
                                 bool init_meta) {
            if (n_emit > 0 && n_series_raw > 0u) {
              row_ts.resize(n_series_raw * n_emit_sz);
              const float *src_row =
                  mo.data.data() +
                  static_cast<size_t>(l) * n_emit_sz * n_series_raw;
              for (size_t t = 0; t < n_emit_sz; ++t) {
                const float *src_t = src_row + t * n_series_raw;
                for (size_t s_idx = 0; s_idx < n_series_raw; ++s_idx) {
                  row_ts[s_idx * n_emit_sz + t] = src_t[s_idx];
                }
              }
            }
            const float *ts_ptr =
                (n_emit > 0 && n_series_raw > 0u) ? row_ts.data() : nullptr;

            for (const auto &bs : mon_to_batch_slots[mi]) {
              const size_t bi = bs.first;
              const size_t slot = bs.second;
              const SpecBatch &b = batches[bi];
              const auto b_out = tvb::compute_batch_features_nd<float>(
                  ts_ptr, fm.n_voi, fm.n_space, fm.n_out_modes, n_emit,
                  b.feat_names, b.feature_params, times_ptr);
              auto &slot_feats = batch_results[bi].monitor_features[slot];
              if (init_meta) {
                slot_feats.resize(b_out.size());
                const int n_sp_eff =
                    tvb::effective_spatial_count(b.feature_params, fm.n_space);
                for (size_t fi = 0; fi < b_out.size(); ++fi) {
                  const tvb::BatchFeatureOutput &bo = b_out[fi];
                  tvb::ir::SweepFeatureOutput &fo = slot_feats[fi];
                  fo.name = bo.name;
                  fo.n_sweep = static_cast<int>(cur_n);
                  fo.n_voi = fm.n_voi;
                  fo.n_space = (bo.n_space_out >= 0) ? bo.n_space_out : n_sp_eff;
                  fo.n_modes = fm.n_out_modes;
                  fo.n_components = bo.n_components;
                  fo.n_freq = bo.n_freq;
                  fo.n_windows = bo.n_windows;
                  fo.has_windows = bo.has_windows;
                  fo.n_tokens = bo.n_tokens;
                  fo.d_tok = bo.d_tok;
                  fo.is_multi_component = bo.is_multi_component;
                  fo.is_stft_tokens = bo.is_stft_tokens;
                  fo.is_psd_raw = (bo.name == "psd_raw");
                  fo.data.assign(
                      tvb::ir::detail::checked_mul(
                          static_cast<size_t>(cur_n), bo.data.size(),
                          "MonteCarloSweepRunner: single-pass feat data"),
                      0.0);
                }
              }
              for (size_t fi = 0; fi < b_out.size(); ++fi) {
                const tvb::BatchFeatureOutput &bo = b_out[fi];
                if (bo.data.empty()) continue;
                const size_t row_elems = bo.data.size();
                std::memcpy(
                    slot_feats[fi].data.data() +
                        static_cast<size_t>(l) * row_elems,
                    bo.data.data(), row_elems * sizeof(double));
              }
            }
          };

          // Row 0 initializes all output metadata and allocates flat arrays.
          std::vector<float> row_ts0;
          process_row(0, row_ts0, /*init_meta=*/true);

#ifdef __EMSCRIPTEN__
          const int n_workers = 1;
          (void)eff_feat_threads;
#else
          const int n_workers =
              (cur_n >= 8 && eff_feat_threads > 1)
                  ? static_cast<int>(std::min<int64_t>(eff_feat_threads, cur_n - 1))
                  : 1;
#endif
          if (n_workers > 1) {
            std::atomic<int64_t> next_row{1};
            tvb::core::ThreadPool::global_default().parallel_workers(
                n_workers,
                [&](int /*worker_id*/, const std::atomic<bool> &failed) {
                  std::vector<float> local_ts;
                  while (!failed.load(std::memory_order_acquire)) {
                    const int64_t l =
                        next_row.fetch_add(1, std::memory_order_relaxed);
                    if (l >= cur_n) break;
                    process_row(l, local_ts, /*init_meta=*/false);
                  }
                });
          } else {
            for (int64_t l = 1; l < cur_n; ++l) {
              process_row(l, row_ts0, /*init_meta=*/false);
            }
          }
        }
      } else {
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
          record_device_meta(sr);
          if (sr.had_non_finite.size() == static_cast<size_t>(cur_n)) {
            for (int64_t l = 0; l < cur_n; ++l) {
              sim_nonfinite[static_cast<size_t>(l)] |=
                  sr.had_non_finite[static_cast<size_t>(l)];
            }
          }
          batch_results.push_back(std::move(sr));
        }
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

/// @}

}  // namespace infer
}  // namespace tvb
