// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under the
// terms of the GNU General Public License as published by the Free Software Foundation,
// either version 3 of the License, or (at your option) any later version.
// This program is distributed in the hope that it will be useful, but WITHOUT ANY
// WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
// PARTICULAR PURPOSE.  See the GNU General Public License for more details.
// You should have received a copy of the GNU General Public License along with this
// program.  If not, see <http://www.gnu.org/licenses/>.
//
// CITATION:
// When using The Virtual Brain for scientific publications, please cite it as explained here:
// https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

#pragma once
/// @file tvb_sweep_types.hpp
/// @brief Value types, checkpoint serde, parameter classifiers, and immutable
///        `sweep_detail::SweepPrecomputed` descriptors for @ref tvb::ir::SweepRunner and GPU sweep planners.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../core/tvb_abi.hpp"
#include "../core/tvb_enums.hpp"
#include "../models/tvb_model_registry.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_feature_registry.hpp"
#include "tvb_features.hpp"
#include "tvb_monitor_engines.hpp"
#include "tvb_monitor_plan.hpp"

/// @cond
#define TVB_SWEEP_HAS_PRECOMPUTED 1
/// @endcond

namespace tvb::core {
class ThreadPool;
}

namespace tvb::ir {

/// @addtogroup tvb_sim
/// @{

namespace sweep_detail {

inline size_t checked_add(size_t a, size_t b, const char *ctx) {
  if (b > std::numeric_limits<size_t>::max() - a) {
    throw std::invalid_argument(std::string(ctx) + ": size overflow");
  }
  return a + b;
}

}  // namespace sweep_detail

// ---------------------------------------------------------------------------
// Sweep parameter classification
// ---------------------------------------------------------------------------

/// @brief Classification of how a parameter override affects sweep execution.
enum class SweepParamClass : int32_t {
  LanePatchable = 0,    ///< Can be patched directly into per-lane SIMD buffers without recompiling.
  DerivedRecompute = 1, ///< Requires recomputing model derived quadrature/arc tables per point.
  Structural = 2,       ///< Alters network topology/dimensions and requires full recompilation.
};

/// @brief Classify @p param_name on @p model_name as lane-patchable, derived-recompute, or structural.
/// @param model_name Registered model name.
/// @param param_name Symbolic parameter name.
/// @return Parameter classification (@ref SweepParamClass).
inline SweepParamClass classify_sweep_param(const std::string &model_name,
                                            const std::string &param_name) {
  if (model_name == "ReducedSetFitzHughNagumo") {
    if (param_name == "mu" || param_name == "sigma" || param_name == "a") {
      return SweepParamClass::DerivedRecompute;
    }
    if (param_name == "number_of_modes" || param_name == "nu" ||
        param_name == "nv") {
      return SweepParamClass::Structural;
    }
  } else if (model_name == "ReducedSetHindmarshRose") {
    if (param_name == "a" || param_name == "b" || param_name == "c" ||
        param_name == "d" || param_name == "r" || param_name == "s" ||
        param_name == "xo" || param_name == "mu" || param_name == "sigma") {
      return SweepParamClass::DerivedRecompute;
    }
    if (param_name == "number_of_modes" || param_name == "nu" ||
        param_name == "nv") {
      return SweepParamClass::Structural;
    }
  } else if (model_name == "EpileptorCodim3") {
    if (param_name == "mu1_start" || param_name == "mu2_start" ||
        param_name == "nu_start" || param_name == "mu1_stop" ||
        param_name == "mu2_stop" || param_name == "nu_stop") {
      return SweepParamClass::DerivedRecompute;
    }
  } else if (model_name == "EpileptorCodim3SlowMod") {
    if (param_name == "mu1_Ain" || param_name == "mu2_Ain" ||
        param_name == "nu_Ain" || param_name == "mu1_Bin" ||
        param_name == "mu2_Bin" || param_name == "nu_Bin" ||
        param_name == "mu1_Aend" || param_name == "mu2_Aend" ||
        param_name == "nu_Aend" || param_name == "mu1_Bend" ||
        param_name == "mu2_Bend" || param_name == "nu_Bend") {
      return SweepParamClass::DerivedRecompute;
    }
  } else if (model_name == "Hopfield") {
    if (param_name == "dynamic") {
      return SweepParamClass::Structural;
    }
  }

  const ModelInfo *mi = ModelRegistry::instance().find_by_name(model_name);
  if (mi == nullptr) {
    return SweepParamClass::Structural;
  }
  for (const std::string &pn : mi->parm_names) {
    if (pn == param_name) {
      return SweepParamClass::LanePatchable;
    }
  }
  return SweepParamClass::Structural;
}

// ---------------------------------------------------------------------------
// Sweep specifications, results, and checkpoints
// ---------------------------------------------------------------------------

/// @brief Target slot kind for a per-sweep-point parameter override.
enum class OverrideTarget : int32_t {
  SubnetParam = 0,          ///< Subnetwork model parameter (`index=subnet`, `param_idx`, `node_idx`).
  CouplingParam = 1,        ///< Projection coupling parameter (`index=proj`, `param_idx`).
  CouplingScale = 2,        ///< Projection scalar coupling gain (`index=proj`).
  StimScale = 3,            ///< Stimulus amplitude multiplier (`index=subnet`, `stim_idx`).
  DerivedData = 4,          ///< Precomputed subnetwork derived buffer (`index=subnet`, `n_sweep * derived_size`).
  SubnetNsig = 5,           ///< Per-sweep noise standard deviation override (`index=subnet`, `param_idx`, `node_idx`).
  SubnetNoiseScale = 6,     ///< Multiplicative noise scale factor (`index=subnet`).
  MonitorObsNoiseScale = 7, ///< Projection monitor observation-noise scale (`index=monitor`).
  ProjectionCv = 8,         ///< Projection conduction velocity in mm/ms (`index=proj`).
};

/// @brief Per-sweep-point override values applied to a subnet, coupling, stimulus, or monitor slot.
struct SweepOverrideSpec {
  OverrideTarget target = OverrideTarget::SubnetParam; ///< Target component slot kind.
  int index = 0;      ///< 0-based subnetwork, projection, or monitor index depending on @ref target.
  int param_idx = 0;  ///< Model parameter, coupling parameter, or state-variable index (`-1` for all).
  int node_idx = -1;  ///< Target node index (`-1` broadcasts across all nodes).
  int stim_idx = 0;   ///< 0-based stimulus index within subnetwork (`StimScale` only).
  std::vector<float> values;  ///< Override values of length `n_sweep` (or `n_sweep * derived_size`).
};

/// @brief Configuration for executing a parameter sweep via @ref SweepRunner.
struct SweepConfig {
  int n_sweep = 1;                  ///< Number of sweep parameter points (`>= 1`).
  int width = 8;                    ///< SIMD lane bundle width (`1`, `4`, `8`, or `16`).
  int n_threads = 0;                ///< Worker thread count (`0` selects hardware concurrency on native, `1` on WASM).
  int n_steps = 0;                  ///< Master integration steps per sweep trajectory (`>= 0`).
  bool retain_traces = true;        ///< Retain full monitor trace tensors in @ref SweepResult::monitor_outputs.
  bool shared_noise = false;        ///< Use common random numbers across all sweep trajectories.
  uint64_t seed = 42u;              ///< Base 64-bit PRNG seed (or packed CRN seed when bit 63 is set).
  bool has_seed = false;            ///< True when @ref seed explicitly overrides compiled network seeds.
  std::vector<uint64_t> row_seeds;  ///< Optional explicit per-trajectory 64-bit seeds of length `n_sweep`.
  std::vector<std::string> feature_names; ///< Feature names extracted online/in-worker per trajectory.
  tvb::FeatureParams feature_params{};    ///< Parameters governing feature extraction (fs, windows, Welch, FC).
  int feature_monitor_idx = 0;            ///< Primary monitor index used when @ref feature_monitor_indices is empty.
  std::vector<int> feature_monitor_indices;  ///< Monitor indices for multi-monitor feature extraction.
  std::vector<SweepOverrideSpec> overrides;  ///< Per-point parameter/noise/cv overrides.
  /// Optional initial states per subnetwork: empty (zeros), `(n_svar*n_nodes*n_modes)` broadcast, or `(n_sweep*...)` per-row.
  std::vector<std::vector<float>> initial_states;
  size_t worker_scratch_budget_bytes = 64ull * 1024ull * 1024ull; ///< Soft scratch memory budget per worker (bytes).
  std::string device;               ///< Requested device identifier (e.g. `""`, `"cpu"`, `"vulkan:0"`, `"metal:0"`).
  bool device_explicit = false;     ///< True if @ref device was explicitly selected by caller.
  int64_t feature_t_start = 0;      ///< Inclusive start emission index for feature windowing.
  int64_t feature_t_end = -1;       ///< Exclusive end emission index (`< 0` selects all emissions).
  tvb::core::ThreadPool *thread_pool = nullptr; ///< Optional external thread pool (`nullptr` uses global default).
};

/// @brief Retained monitor trace tensor `(n_sweep, n_emit, n_voi, n_space, n_modes)` for one monitor.
struct SweepMonitorOutput {
  std::vector<double> times;  ///< Emission timestamps in ms of length @ref n_emit.
  /// Flattened float32 trace `(n_sweep, n_emit, n_voi, n_space, n_modes)` when @ref retained is true.
  std::vector<float> data;
  bool retained = true;       ///< True if trace payload @ref data was retained.
  int n_sweep = 0;            ///< Number of sweep trajectories.
  int n_emit = 0;             ///< Number of monitor emissions per trajectory.
  int n_voi = 0;              ///< Number of observed VOIs.
  int n_space = 0;            ///< Number of spatial channels/sensors.
  int n_modes = 1;            ///< Number of output modes.
};

/// @brief Extracted summary feature tensor for one feature across all sweep rows.
struct SweepFeatureOutput {
  std::string name;               ///< Canonical feature name.
  int n_components = 1;           ///< Leading component count (`1` for scalar features).
  int n_freq = 0;                 ///< Frequency bin count (`> 0` for spectral/STFT features).
  bool is_multi_component = false;///< True when @ref data includes an explicit `n_components` axis.
  bool is_psd_raw = false;        ///< True for `"psd_raw"` trailing-frequency layout.
  int n_sweep = 0;                ///< Number of sweep trajectories.
  int n_voi = 0;                  ///< Number of observed VOIs.
  int n_space = 0;                ///< Output spatial/pair dimension size.
  int n_modes = 1;                ///< Number of output modes.
  int n_windows = 1;              ///< Number of time windows (`1` when @ref has_windows is false).
  bool has_windows = false;       ///< True when explicit `windows_ms` axis is present.
  int n_tokens = 0;               ///< STFT token frame count (`is_stft_tokens` only).
  int d_tok = 0;                  ///< STFT token vector width (`is_stft_tokens` only).
  bool is_stft_tokens = false;    ///< True for `"stft_tokens"` flattened frame layout.
  /// Row-major float64 feature tensor (`scalar`, `multi-component`, `psd_raw`, or `stft_tokens` layout).
  std::vector<double> data;
};

/// @brief Complete outputs, extracted features, non-finite flags, and device diagnostics from a sweep.
struct SweepResult {
  int n_sweep = 0;                                  ///< Total number of sweep trajectories.
  int n_completed = 0;                              ///< Number of completed trajectories.
  int width = 1;                                    ///< Effective SIMD lane bundle width used.
  std::vector<SweepMonitorOutput> monitor_outputs;  ///< Retained per-monitor output buffers.
  std::vector<SweepFeatureOutput> features;         ///< Features for primary monitor (@ref SweepConfig::feature_monitor_idx).
  std::vector<double> feature_freqs;                ///< Frequency grid in Hz for primary monitor spectral features.
  std::vector<std::vector<SweepFeatureOutput>> monitor_features;    ///< Per-requested-monitor feature outputs.
  std::vector<std::vector<double>> monitor_feature_freqs;           ///< Per-requested-monitor frequency grids (Hz).
  std::vector<uint8_t> had_non_finite;              ///< Per-trajectory flag (`1` if any state/output became non-finite).
  std::pair<int, int> stft_token_shape{0, 0};       ///< Primary monitor STFT token shape `(n_tokens, d_tok)`.
  std::vector<std::pair<int, int>> monitor_stft_token_shapes; ///< Per-monitor STFT token shapes.
  std::string device_used = "cpu-openmp";           ///< Identifier of the device that executed the sweep.
  std::string device_name = "CPU OpenMP";           ///< Human-readable name of the device that executed the sweep.
  int gpu_batch_size = 0;                           ///< Effective GPU batch size (`0` on CPU).
  bool gpu_hybrid_feature_readback = false;         ///< True when GPU simulated traces and CPU extracted Tier-2 features.
  bool warn_gpu_available = false;                  ///< True when CPU fallback ran despite an available GPU.
  bool gpu_ds64 = false;                            ///< True if GPU path ran with emulated double-single64 precision.
  std::string available_gpu_name;                   ///< Name of detected hardware GPU (if any).
};

/// @brief Partial feature buffer snapshot stored inside @ref SweepCheckpoint.
struct SweepFeatureCheckpoint {
  std::string name;               ///< Canonical feature name.
  int n_components = 1;           ///< Component count.
  int n_freq = 0;                 ///< Frequency bin count.
  int n_space = 0;                ///< Spatial/pair dimension size.
  int n_windows = 1;              ///< Time window count.
  bool has_windows = false;       ///< Whether explicit windows axis is active.
  int n_tokens = 0;               ///< STFT token frame count.
  int d_tok = 0;                  ///< STFT token width.
  bool is_multi_component = false;///< Multi-component layout flag.
  bool is_psd_raw = false;        ///< `psd_raw` layout flag.
  bool is_stft_tokens = false;    ///< `stft_tokens` layout flag.
  std::vector<double> data;       ///< Accumulated float64 feature values.
};

/// @brief Serializable between-group checkpoint for resumable @ref SweepRunner execution.
struct SweepCheckpoint {
  /// Binary serialization format version for `to_bytes()` / `from_bytes()`.
  static constexpr uint32_t kFormatVersion = 4u;

  uint32_t format_version = kFormatVersion;          ///< Checkpoint schema version.
  uint64_t network_hash = 0;                         ///< Structural @ref CompiledNetwork hash.
  uint64_t plan_hash = 0;                            ///< Structural @ref MonitorPlan hash.
  uint64_t config_hash = 0;                          ///< Canonical @ref SweepConfig hash.
  uint64_t sweep_experiment_hash = 0;                ///< Full experiment fingerprint hash.
  int n_sweep = 0;                                   ///< Total sweep trajectories.
  int n_completed = 0;                               ///< Completed trajectory count.
  int width = 1;                                     ///< SIMD bundle width.
  int n_steps = 0;                                   ///< Total master steps per trajectory.
  bool retain_traces = true;                         ///< Whether monitor traces are retained.
  int feature_monitor_idx = 0;                       ///< Primary feature monitor index.
  std::vector<int> feature_monitor_indices;          ///< Requested feature monitor indices.
  std::vector<uint8_t> completed_groups;             ///< Per-group completion bitmask (`0` or `1`).
  std::vector<uint8_t> had_non_finite;               ///< Per-trajectory non-finite flags (`0` or `1`).
  std::pair<int, int> stft_token_shape{0, 0};        ///< Primary STFT token shape `(n_tokens, d_tok)`.
  std::vector<std::pair<int, int>> monitor_stft_token_shapes; ///< Per-monitor STFT token shapes.
  std::vector<std::vector<float>> mon_data;          ///< Retained monitor trace arrays per monitor.
  std::vector<SweepFeatureCheckpoint> features;      ///< Primary monitor feature snapshots.
  std::vector<double> feature_freqs;                 ///< Primary monitor spectral frequency grid.
  std::vector<std::vector<SweepFeatureCheckpoint>> monitor_features;   ///< Per-monitor feature snapshots.
  std::vector<std::vector<double>> monitor_feature_freqs;              ///< Per-monitor frequency grids.

  /// @brief Serialize sweep checkpoint into canonical little-endian TVBS bytes.
  /// @return Canonical little-endian byte buffer.
  std::vector<uint8_t> to_bytes() const {
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) {
      out.push_back(static_cast<uint8_t>(v & 0xFFu));
      out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
      out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
      out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    };
    auto push_i32 = [&](int32_t v) { push_u32(static_cast<uint32_t>(v)); };
    auto push_u64 = [&](uint64_t v) {
      for (int sh = 0; sh < 64; sh += 8) {
        out.push_back(static_cast<uint8_t>((v >> sh) & 0xFFu));
      }
    };
    auto push_f32_vec = [&](const std::vector<float> &vec) {
      push_u64(static_cast<uint64_t>(vec.size()));
      const size_t old_sz = out.size();
      const size_t byte_len = detail::checked_mul(
          vec.size(), size_t{4u}, "SweepCheckpoint::to_bytes: f32_vec bytes");
      const size_t new_sz = sweep_detail::checked_add(
          old_sz, byte_len, "SweepCheckpoint::to_bytes: f32_vec resize");
      out.resize(new_sz);
      uint8_t *dst = out.data() + old_sz;
      for (size_t i = 0; i < vec.size(); ++i) {
        uint32_t bits = 0u;
        std::memcpy(&bits, &vec[i], sizeof(float));
        dst[i * 4u + 0u] = static_cast<uint8_t>(bits & 0xFFu);
        dst[i * 4u + 1u] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
        dst[i * 4u + 2u] = static_cast<uint8_t>((bits >> 16) & 0xFFu);
        dst[i * 4u + 3u] = static_cast<uint8_t>((bits >> 24) & 0xFFu);
      }
    };
    auto push_f64_vec = [&](const std::vector<double> &vec) {
      push_u64(static_cast<uint64_t>(vec.size()));
      const size_t old_sz = out.size();
      const size_t byte_len = detail::checked_mul(
          vec.size(), size_t{8u}, "SweepCheckpoint::to_bytes: f64_vec bytes");
      const size_t new_sz = sweep_detail::checked_add(
          old_sz, byte_len, "SweepCheckpoint::to_bytes: f64_vec resize");
      out.resize(new_sz);
      uint8_t *dst = out.data() + old_sz;
      for (size_t i = 0; i < vec.size(); ++i) {
        uint64_t bits = 0u;
        std::memcpy(&bits, &vec[i], sizeof(double));
        for (int b = 0; b < 8; ++b) {
          dst[i * 8u + static_cast<size_t>(b)] =
              static_cast<uint8_t>((bits >> (8 * b)) & 0xFFu);
        }
      }
    };
    auto push_feat_vec = [&](const std::vector<SweepFeatureCheckpoint> &fvec) {
      push_u32(static_cast<uint32_t>(fvec.size()));
      for (const auto &fc : fvec) {
        push_u64(static_cast<uint64_t>(fc.name.size()));
        out.insert(out.end(), fc.name.begin(), fc.name.end());
        push_i32(static_cast<int32_t>(fc.n_components));
        push_i32(static_cast<int32_t>(fc.n_freq));
        push_i32(static_cast<int32_t>(fc.n_space));
        push_i32(static_cast<int32_t>(fc.n_windows));
        push_i32(static_cast<int32_t>(fc.n_tokens));
        push_i32(static_cast<int32_t>(fc.d_tok));
        const uint32_t flags = (fc.is_multi_component ? 1u : 0u) |
                               (fc.is_psd_raw ? 2u : 0u) |
                               (fc.has_windows ? 4u : 0u) |
                               (fc.is_stft_tokens ? 8u : 0u);
        push_u32(flags);
        push_f64_vec(fc.data);
      }
    };

    // Magic "TVBS"
    out.push_back('T');
    out.push_back('V');
    out.push_back('B');
    out.push_back('S');
    push_u32(format_version);
    push_u64(network_hash);
    push_u64(plan_hash);
    push_u64(config_hash);
    push_u64(sweep_experiment_hash);
    push_i32(static_cast<int32_t>(n_sweep));
    push_i32(static_cast<int32_t>(n_completed));
    push_i32(static_cast<int32_t>(width));
    push_i32(static_cast<int32_t>(n_steps));
    push_u32(retain_traces ? 1u : 0u);
    push_i32(static_cast<int32_t>(feature_monitor_idx));

    push_u32(static_cast<uint32_t>(feature_monitor_indices.size()));
    for (int fmi : feature_monitor_indices) {
      push_i32(static_cast<int32_t>(fmi));
    }

    push_u64(static_cast<uint64_t>(completed_groups.size()));
    out.insert(out.end(), completed_groups.begin(), completed_groups.end());

    push_u64(static_cast<uint64_t>(had_non_finite.size()));
    out.insert(out.end(), had_non_finite.begin(), had_non_finite.end());
    push_i32(static_cast<int32_t>(stft_token_shape.first));
    push_i32(static_cast<int32_t>(stft_token_shape.second));
    push_u32(static_cast<uint32_t>(monitor_stft_token_shapes.size()));
    for (const auto &sh : monitor_stft_token_shapes) {
      push_i32(static_cast<int32_t>(sh.first));
      push_i32(static_cast<int32_t>(sh.second));
    }

    push_u32(static_cast<uint32_t>(mon_data.size()));
    for (const auto &md : mon_data) {
      push_f32_vec(md);
    }

    push_feat_vec(features);
    push_f64_vec(feature_freqs);

    push_u32(static_cast<uint32_t>(monitor_features.size()));
    for (const auto &mf : monitor_features) {
      push_feat_vec(mf);
    }
    push_u32(static_cast<uint32_t>(monitor_feature_freqs.size()));
    for (const auto &mff : monitor_feature_freqs) {
      push_f64_vec(mff);
    }
    return out;
  }

  /// @brief Deserialize a @ref SweepCheckpoint from canonical little-endian TVBS bytes.
  /// @param data Pointer to serialized checkpoint bytes.
  /// @param len Buffer length in bytes.
  /// @return Validated @ref SweepCheckpoint instance.
  /// @throws std::invalid_argument On invalid magic/version, truncated data, or trailing bytes.
  static SweepCheckpoint from_bytes(const uint8_t *data, size_t len) {
    if (data == nullptr || len < 4u) {
      throw std::invalid_argument(
          "SweepCheckpoint::from_bytes: empty or truncated buffer");
    }
    if (data[0] != 'T' || data[1] != 'V' || data[2] != 'B' || data[3] != 'S') {
      throw std::invalid_argument("SweepCheckpoint::from_bytes: invalid magic");
    }
    size_t off = 4u;
    auto require_bytes = [&](size_t need, const char *ctx) {
      if (need > len - off) {
        throw std::invalid_argument(
            std::string("SweepCheckpoint::from_bytes: truncated while reading ") +
            ctx);
      }
    };
    auto read_u32 = [&](const char *ctx) -> uint32_t {
      require_bytes(4u, ctx);
      const uint32_t v =
          static_cast<uint32_t>(data[off]) |
          (static_cast<uint32_t>(data[off + 1u]) << 8) |
          (static_cast<uint32_t>(data[off + 2u]) << 16) |
          (static_cast<uint32_t>(data[off + 3u]) << 24);
      off += 4u;
      return v;
    };
    auto read_i32 = [&](const char *ctx) -> int32_t {
      return static_cast<int32_t>(read_u32(ctx));
    };
    auto read_u64 = [&](const char *ctx) -> uint64_t {
      require_bytes(8u, ctx);
      uint64_t v = 0u;
      for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(data[off + static_cast<size_t>(i)])
             << (8 * i);
      }
      off += 8u;
      return v;
    };
    auto read_f32_vec = [&](const char *ctx) -> std::vector<float> {
      const uint64_t count = read_u64(ctx);
      if (count > (len - off) / 4u) {
        throw std::invalid_argument(
            std::string("SweepCheckpoint::from_bytes: invalid length for ") +
            ctx);
      }
      std::vector<float> vec(static_cast<size_t>(count));
      for (size_t i = 0; i < vec.size(); ++i) {
        const uint32_t bits = read_u32(ctx);
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        vec[i] = f;
      }
      return vec;
    };
    auto read_f64_vec = [&](const char *ctx) -> std::vector<double> {
      const uint64_t count = read_u64(ctx);
      if (count > (len - off) / 8u) {
        throw std::invalid_argument(
            std::string("SweepCheckpoint::from_bytes: invalid length for ") +
            ctx);
      }
      std::vector<double> vec(static_cast<size_t>(count));
      for (size_t i = 0; i < vec.size(); ++i) {
        const uint64_t bits = read_u64(ctx);
        double d = 0.0;
        std::memcpy(&d, &bits, sizeof(double));
        vec[i] = d;
      }
      return vec;
    };
    auto read_feat_vec =
        [&](const char *ctx) -> std::vector<SweepFeatureCheckpoint> {
      const uint32_t n_feat = read_u32(ctx);
      // Each v4 feature record needs at least 44 bytes:
      // u64 name_len (8) + 6*i32 metadata (24) + u32 flags (4) + u64 data_len (8).
      if (static_cast<size_t>(n_feat) > (len - off) / 44u) {
        throw std::invalid_argument(
            std::string("SweepCheckpoint::from_bytes: invalid count for ") +
            ctx);
      }
      std::vector<SweepFeatureCheckpoint> fvec(n_feat);
      for (uint32_t f = 0; f < n_feat; ++f) {
        const uint64_t name_len = read_u64("feature.name_len");
        if (name_len > len - off) {
          throw std::invalid_argument(
              "SweepCheckpoint::from_bytes: truncated feature name");
        }
        fvec[f].name.assign(reinterpret_cast<const char *>(data + off),
                            static_cast<size_t>(name_len));
        off += static_cast<size_t>(name_len);
        fvec[f].n_components =
            static_cast<int>(read_i32("feature.n_components"));
        fvec[f].n_freq = static_cast<int>(read_i32("feature.n_freq"));
        fvec[f].n_space = static_cast<int>(read_i32("feature.n_space"));
        fvec[f].n_windows = static_cast<int>(read_i32("feature.n_windows"));
        fvec[f].n_tokens = static_cast<int>(read_i32("feature.n_tokens"));
        fvec[f].d_tok = static_cast<int>(read_i32("feature.d_tok"));
        const uint32_t flags = read_u32("feature.flags");
        if (flags > 15u) {
          throw std::invalid_argument(
              "SweepCheckpoint::from_bytes: invalid feature flags");
        }
        fvec[f].is_multi_component = ((flags & 1u) != 0u);
        fvec[f].is_psd_raw = ((flags & 2u) != 0u);
        fvec[f].has_windows = ((flags & 4u) != 0u);
        fvec[f].is_stft_tokens = ((flags & 8u) != 0u);
        fvec[f].data = read_f64_vec("feature.data");
      }
      return fvec;
    };

    SweepCheckpoint ckpt;
    ckpt.format_version = read_u32("format_version");
    if (ckpt.format_version != kFormatVersion) {
      throw std::invalid_argument(
          "SweepCheckpoint::from_bytes: unsupported format_version");
    }
    ckpt.network_hash = read_u64("network_hash");
    ckpt.plan_hash = read_u64("plan_hash");
    ckpt.config_hash = read_u64("config_hash");
    ckpt.sweep_experiment_hash = read_u64("sweep_experiment_hash");
    ckpt.n_sweep = static_cast<int>(read_i32("n_sweep"));
    ckpt.n_completed = static_cast<int>(read_i32("n_completed"));
    ckpt.width = static_cast<int>(read_i32("width"));
    ckpt.n_steps = static_cast<int>(read_i32("n_steps"));
    const uint32_t rt_flag = read_u32("retain_traces");
    if (rt_flag > 1u) {
      throw std::invalid_argument(
          "SweepCheckpoint::from_bytes: invalid retain_traces flag");
    }
    ckpt.retain_traces = (rt_flag == 1u);
    ckpt.feature_monitor_idx = static_cast<int>(read_i32("feature_monitor_idx"));

    const uint32_t n_fmi = read_u32("n_feature_monitor_indices");
    if (static_cast<size_t>(n_fmi) > (len - off) / 4u) {
      throw std::invalid_argument(
          "SweepCheckpoint::from_bytes: invalid n_feature_monitor_indices");
    }
    ckpt.feature_monitor_indices.resize(n_fmi);
    for (uint32_t i = 0; i < n_fmi; ++i) {
      ckpt.feature_monitor_indices[i] =
          static_cast<int>(read_i32("feature_monitor_indices"));
    }

    const uint64_t n_grp = read_u64("completed_groups.size");
    if (n_grp > len - off) {
      throw std::invalid_argument(
          "SweepCheckpoint::from_bytes: truncated completed_groups");
    }
    ckpt.completed_groups.assign(data + off,
                                 data + off + static_cast<size_t>(n_grp));
    off += static_cast<size_t>(n_grp);
    for (uint8_t b : ckpt.completed_groups) {
      if (b > 1u) {
        throw std::invalid_argument(
            "SweepCheckpoint::from_bytes: invalid completed_groups bit");
      }
    }

    const uint64_t n_hnf = read_u64("had_non_finite.size");
    if (n_hnf > len - off) {
      throw std::invalid_argument(
          "SweepCheckpoint::from_bytes: truncated had_non_finite");
    }
    ckpt.had_non_finite.assign(data + off,
                               data + off + static_cast<size_t>(n_hnf));
    off += static_cast<size_t>(n_hnf);
    for (uint8_t b : ckpt.had_non_finite) {
      if (b > 1u) {
        throw std::invalid_argument(
            "SweepCheckpoint::from_bytes: invalid had_non_finite bit");
      }
    }
    ckpt.stft_token_shape.first =
        static_cast<int>(read_i32("stft_token_shape.first"));
    ckpt.stft_token_shape.second =
        static_cast<int>(read_i32("stft_token_shape.second"));
    const uint32_t n_msh = read_u32("n_monitor_stft_token_shapes");
    if (static_cast<size_t>(n_msh) > (len - off) / 8u) {
      throw std::invalid_argument(
          "SweepCheckpoint::from_bytes: invalid n_monitor_stft_token_shapes");
    }
    ckpt.monitor_stft_token_shapes.resize(n_msh);
    for (uint32_t i = 0; i < n_msh; ++i) {
      ckpt.monitor_stft_token_shapes[i].first =
          static_cast<int>(read_i32("monitor_stft_token_shape.first"));
      ckpt.monitor_stft_token_shapes[i].second =
          static_cast<int>(read_i32("monitor_stft_token_shape.second"));
    }

    const uint32_t n_mon = read_u32("n_monitors");
    if (static_cast<size_t>(n_mon) > (len - off) / 8u) {
      throw std::invalid_argument(
          "SweepCheckpoint::from_bytes: invalid n_monitors");
    }
    ckpt.mon_data.resize(n_mon);
    for (uint32_t m = 0; m < n_mon; ++m) {
      ckpt.mon_data[m] = read_f32_vec("mon_data");
    }

    ckpt.features = read_feat_vec("n_features");
    ckpt.feature_freqs = read_f64_vec("feature_freqs");

    const uint32_t n_mfeat = read_u32("n_monitor_features");
    if (static_cast<size_t>(n_mfeat) > (len - off) / 4u) {
      throw std::invalid_argument(
          "SweepCheckpoint::from_bytes: invalid n_monitor_features");
    }
    ckpt.monitor_features.resize(n_mfeat);
    for (uint32_t i = 0; i < n_mfeat; ++i) {
      ckpt.monitor_features[i] = read_feat_vec("monitor_features");
    }

    const uint32_t n_mff = read_u32("n_monitor_feature_freqs");
    if (static_cast<size_t>(n_mff) > (len - off) / 8u) {
      throw std::invalid_argument(
          "SweepCheckpoint::from_bytes: invalid n_monitor_feature_freqs");
    }
    ckpt.monitor_feature_freqs.resize(n_mff);
    for (uint32_t i = 0; i < n_mff; ++i) {
      ckpt.monitor_feature_freqs[i] = read_f64_vec("monitor_feature_freqs");
    }

    if (off != len) {
      throw std::invalid_argument(
          "SweepCheckpoint::from_bytes: unexpected trailing bytes");
    }
    return ckpt;
  }
};

// ---------------------------------------------------------------------------
// Internal sweep helpers & immutable precomputed metadata
// ---------------------------------------------------------------------------

namespace sweep_detail {

/// @brief Return `true` if @p t is a valid @ref OverrideTarget enumerator.
inline bool valid_override_target(OverrideTarget t) {
  switch (t) {
    case OverrideTarget::SubnetParam:
    case OverrideTarget::CouplingParam:
    case OverrideTarget::CouplingScale:
    case OverrideTarget::StimScale:
    case OverrideTarget::DerivedData:
    case OverrideTarget::SubnetNsig:
    case OverrideTarget::SubnetNoiseScale:
    case OverrideTarget::MonitorObsNoiseScale:
    case OverrideTarget::ProjectionCv:
      return true;
  }
  return false;
}

/// @brief Mix `(base_seed, row, subnet_idx, sn_seed)` via SplitMix64 into a 32-bit MT19937 seed.
inline uint32_t mix_mt_seed(uint64_t base_seed, uint64_t row,
                            uint64_t subnet_idx, uint64_t sn_seed) {
  auto sm64 = [](uint64_t x) -> uint64_t {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  };
  uint64_t h = sm64(base_seed);
  h = sm64(h ^ (row + 0x9e3779b97f4a7c15ULL));
  h = sm64(h ^ (subnet_idx * 0x9e3779b97f4a7c15ULL));
  h = sm64(h ^ sn_seed);
  return static_cast<uint32_t>(h ^ (h >> 32));
}

inline constexpr uint64_t kCrnSharedBit = 1ull << 63;

struct CrnSeedInfo {
  uint64_t base_seed = 0ull;
  uint64_t eff_row = 0ull;
  bool shared = false;
};

inline bool is_crn_seed(uint64_t raw_seed) {
  return ((raw_seed & kCrnSharedBit) != 0ull) &&
         (((raw_seed >> 56) & 0x7Full) >= 1ull);
}

inline CrnSeedInfo decode_crn_seed(uint64_t raw_seed, uint64_t global_row,
                                   bool cfg_shared_noise) {
  if (is_crn_seed(raw_seed)) {
    const uint64_t k_rep = (raw_seed >> 56) & 0x7Full;
    return CrnSeedInfo{
        raw_seed & 0x00FFFFFFFFFFFFFFull,
        (k_rep <= 1ull) ? 0ull : (global_row % k_rep),
        true,
    };
  }
  return CrnSeedInfo{
      raw_seed,
      cfg_shared_noise ? 0ull : global_row,
      cfg_shared_noise,
  };
}

struct SweepRowSeed {
  uint64_t base_seed = 0ull;
  uint64_t eff_row = 0ull;
  bool crn_active = false;
};

// Explicit row_seeds already carry full 64-bit per-row seeds (whose bit 63
// may legitimately be 1), so CRN bitfield decoding applies only to cfg.seed.
template <typename CfgT>
inline SweepRowSeed resolve_sweep_row_seed(const CfgT &cfg, uint64_t row) {
  if (!cfg.row_seeds.empty()) {
    const uint64_t raw_rseed =
        cfg.shared_noise ? cfg.row_seeds[0]
                         : cfg.row_seeds[static_cast<size_t>(row)];
    return SweepRowSeed{raw_rseed, 0ull, false};
  }
  const bool crn = is_crn_seed(cfg.seed);
  const CrnSeedInfo csi = decode_crn_seed(cfg.seed, row, cfg.shared_noise);
  return SweepRowSeed{csi.base_seed, csi.eff_row, crn};
}

inline bool is_tier1_feature(const std::string &name) {
  const FeatureSpec *sp = FeatureRegistry::instance().find(name);
  if (sp == nullptr || !sp->supports_online || sp->canonical_name != name) {
    return false;
  }
  return sp->tier == FeatureTier::Tier1Scalar ||
         sp->tier == FeatureTier::Tier1Moments ||
         sp->tier == FeatureTier::Tier1Peak ||
         sp->tier == FeatureTier::Tier1Fc;
}

inline bool is_tier2_feature(const std::string &name) {
  const FeatureSpec *sp = FeatureRegistry::instance().find(name);
  if (sp == nullptr || !sp->supports_online || sp->canonical_name != name) {
    return false;
  }
  return sp->tier == FeatureTier::Tier2Order ||
         sp->tier == FeatureTier::Tier2Welch ||
         sp->tier == FeatureTier::Tier2Coherence ||
         sp->tier == FeatureTier::Tier2Sbi;
}

inline bool is_known_feature(const std::string &name) {
  const FeatureSpec *sp = FeatureRegistry::instance().find(name);
  return sp != nullptr && sp->supports_online && sp->canonical_name == name;
}

inline bool is_multi_component_feature(const std::string &name) {
  return tvb::detail::is_multi_component_feature(name);
}

inline bool is_vulkan_gpu_feature(const std::string &name) {
  return is_tier1_feature(name) || tvb::detail::is_order_feature(name) ||
         tvb::detail::is_welch_feature(name) || name == "fcd_summary";
}

inline std::pair<int, int> resolve_feature_window(int n_emit,
                                                  const SweepConfig &cfg) {
  if (cfg.feature_t_start < 0) {
    throw std::invalid_argument("SweepRunner: feature_t_start must be >= 0");
  }
  if (cfg.feature_t_end >= 0 && cfg.feature_t_end < cfg.feature_t_start) {
    throw std::invalid_argument(
        "SweepRunner: feature_t_end must be >= feature_t_start");
  }
  if (n_emit <= 0) return {0, 0};
  const int64_t s =
      std::min<int64_t>(cfg.feature_t_start, static_cast<int64_t>(n_emit));
  const int64_t e = (cfg.feature_t_end < 0)
                        ? static_cast<int64_t>(n_emit)
                        : std::min<int64_t>(cfg.feature_t_end,
                                            static_cast<int64_t>(n_emit));
  return {static_cast<int>(s), static_cast<int>(std::max<int64_t>(s, e))};
}

inline int precompute_monitor_schedule(const CompiledMonitor &cm, int n_steps,
                                       std::vector<double> &times_out) {
  times_out.clear();
  if (n_steps <= 0) return 0;
  const uint64_t total_m_steps =
      static_cast<uint64_t>(n_steps) / static_cast<uint64_t>(cm.cadence_K);
  const int n_full_emit =
      static_cast<int>(total_m_steps / static_cast<uint64_t>(cm.istep));

  const bool is_point =
      (cm.kind == MonitorKind::Raw || cm.kind == MonitorKind::SubSample ||
       cm.kind == MonitorKind::AfferentCoupling ||
       ((cm.kind == MonitorKind::TemporalAverage ||
         cm.kind == MonitorKind::GlobalAverage ||
         cm.kind == MonitorKind::SpatialAverage ||
         cm.kind == MonitorKind::AfferentCouplingTemporalAverage) &&
        cm.sample_mode == SampleMode::Point));
  const bool is_window_avg =
      (cm.kind == MonitorKind::TemporalAverage ||
       cm.kind == MonitorKind::GlobalAverage ||
       cm.kind == MonitorKind::SpatialAverage ||
       cm.kind == MonitorKind::AfferentCouplingTemporalAverage) &&
      cm.sample_mode == SampleMode::WindowAverage;
  const bool is_bold = detail::is_bold_monitor(cm.kind);
  const bool is_bw = (cm.kind == MonitorKind::BalloonWindkessel);

  const uint64_t tail_rem =
      (is_window_avg && cm.flush_partial_tail)
          ? (total_m_steps % static_cast<uint64_t>(cm.istep))
          : 0u;
  const bool has_partial_tail = (tail_rem > 0u);
  const int n_emit = n_full_emit + (has_partial_tail ? 1 : 0);
  times_out.resize(static_cast<size_t>(n_emit));

  for (int e = 0; e < n_full_emit; ++e) {
    const uint64_t ms =
        static_cast<uint64_t>(e + 1) * static_cast<uint64_t>(cm.istep);
    if (is_point) {
      times_out[static_cast<size_t>(e)] = mon_detail::point_timestamp(cm, ms);
    } else if (is_bold) {
      times_out[static_cast<size_t>(e)] =
          static_cast<double>(ms) * cm.clock_dt + cm.t0_offset;
    } else if (is_bw) {
      const uint64_t closed =
          static_cast<uint64_t>(e + 1) * static_cast<uint64_t>(cm.bw_bold_steps);
      times_out[static_cast<size_t>(e)] =
          (static_cast<double>(closed) -
           0.5 * static_cast<double>(cm.bw_bold_steps)) *
              static_cast<double>(BwMon::kDriveMs) +
          cm.t0_offset;
    } else {
      times_out[static_cast<size_t>(e)] =
          mon_detail::window_midpoint_timestamp(cm, ms);
    }
  }
  if (has_partial_tail) {
    const double dt_eff =
        cm.mosaic_legacy_timestamps
            ? static_cast<double>(static_cast<float>(cm.clock_dt))
            : cm.clock_dt;
    times_out[static_cast<size_t>(n_full_emit)] =
        (static_cast<double>(total_m_steps) -
         0.5 * static_cast<double>(tail_rem - 1u)) *
            dt_eff +
        cm.t0_offset;
  }
  return n_emit;
}

/// @brief Precomputed immutable monitor schedule and feature-slice metadata for sweep workers.
struct SweepPrecomputed {
  std::vector<int> mon_n_emit;
  std::vector<std::vector<double>> mon_times;

  std::vector<std::string> unique_feature_names;
  std::vector<int> feature_monitor_indices;
  std::vector<std::vector<size_t>> mon_to_feat_slots;
  std::vector<int> feat_mon_w_start;
  std::vector<int> feat_mon_w_end;
  std::vector<int> feat_mon_w_len;
  std::vector<int> feat_mon_n_freq;
  std::vector<int> feat_mon_n_welch_sel;
  std::vector<int> feat_mon_n_space_eff;
  std::vector<std::pair<int, int>> feat_mon_stft_shapes;
  std::vector<int> feat_mon_stft_n_f_tok;
  std::vector<double> win_start_ms;
  std::vector<double> win_end_ms;
  int n_windows = 1;
  bool has_windows = false;
  bool has_tier1 = false;
  bool has_t1_stats = false;
  bool has_peaks = false;
  bool has_fc = false;
  bool has_fcd = false;
  bool has_kura = false;
  bool has_order = false;
  bool needs_tier2 = false;
  bool has_welch = false;
  bool has_welch_psd = false;
  bool has_coh = false;
  bool has_psd_raw = false;
  bool has_stft = false;
  int max_t1_components = 1;
  int n_freq = 0;

  bool has_pre_step_afferent_mon = false;
  bool has_post_step_afferent_mon = false;

  bool disable_fastpath = false;
  bool net_can_2step_csr = false;
  std::vector<uint8_t> proj_can_2step;
  std::vector<uint8_t> subnet_can_fused_heun;

  std::vector<int> subnet_derived_size;
  std::vector<uint8_t> subnet_has_derived;
  std::vector<uint32_t> eff_H_cap;

  // Noise & RNG precomputed runtime flags (respecting SubnetNsig overrides).
  std::vector<uint8_t> subnet_noise_active;
  std::vector<uint8_t> subnet_has_nsig_ov;
  std::vector<RngKind> subnet_eff_rng_kind;

  // Indexed override lists for fast per-group patching.
  std::vector<std::vector<size_t>> subnet_param_ovs;
  std::vector<std::vector<size_t>> subnet_stim_ovs;
  std::vector<std::vector<size_t>> subnet_derived_ovs;
  std::vector<std::vector<size_t>> subnet_nsig_ovs;
  std::vector<std::vector<size_t>> subnet_noise_scale_ovs;
  std::vector<std::vector<size_t>> proj_param_ovs;
  std::vector<std::vector<size_t>> proj_scale_ovs;
  std::vector<std::vector<size_t>> proj_cv_ovs;
  std::vector<std::vector<size_t>> mon_obsnoise_scale_ovs;
};

}  // namespace sweep_detail

/// @}

}  // namespace tvb::ir
