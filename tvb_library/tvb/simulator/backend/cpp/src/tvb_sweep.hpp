#pragma once
// Pure C++17 native SIMD + multi-threaded parameter SweepRunner for TVB
// C++ v2 (Stage M3b-A).
//
// Zero Python / nanobind dependencies; compiles cleanly with GCC, Clang,
// AppleClang, MSVC, and Emscripten wasm32 (sequential fallback under
// __EMSCRIPTEN__).
//
// Architecture:
//   - Immutable CompiledNetwork and MonitorPlan are shared by const reference
//     across all worker threads (ZERO copies of CSR weights/indices/indptr/
//     idelays or monitor gain/HRF matrices).
//   - Each worker allocates ONE SIMD-width WorkerState<W> (W in {1, 4, 8, 16})
//     and claims sweep groups atomically via std::atomic<size_t>.
//   - Request-driven output allocation:
//       * retain_traces == false -> monitor trace tensors are NOT allocated.
//       * Tier-1 online-only features -> OnlineFeatureAccum<W> streams emissions
//         with O(n_voi * n_space * n_out_modes * W) memory (ZERO time-series
//         buffer anywhere).
//       * Tier-2 features with retain_traces == false -> per-worker series
//         scratch checked against worker_scratch_budget_bytes (throws
//         std::runtime_error if exceeded) and evaluated via
//         tvb::compute_batch_features inside the worker thread (zero nested
//         threads, per-series nonfinite isolation).
//   - Between-group SweepCheckpoint captures completed group bitmask + partial
//     outputs with strict bounds/trailing-byte validation and atomic restore.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#ifndef __EMSCRIPTEN__
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#endif

#include "../tvb_abi.hpp"
#include "../tvb_coupling.hpp"
#include "../tvb_dfuns.hpp"
#include "../tvb_features.hpp"
#include "../tvb_rng.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_enums.hpp"
#include "tvb_equations.hpp"
#include "tvb_gpu_device.hpp"
#include "tvb_isa_dispatch.hpp"
#include "tvb_model_registry.hpp"
#include "tvb_monitor_engines.hpp"
#include "tvb_monitor_plan.hpp"
#include "tvb_sweep_vk_spv.hpp"

namespace tvb::ir {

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

enum class SweepParamClass : int32_t {
  LanePatchable = 0,
  DerivedRecompute = 1,
  Structural = 2,
};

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

enum class OverrideTarget : int32_t {
  SubnetParam = 0,
  CouplingParam = 1,
  CouplingScale = 2,
  StimScale = 3,
  DerivedData = 4,
  SubnetNsig = 5,
  SubnetNoiseScale = 6,
  MonitorObsNoiseScale = 7,
  ProjectionCv = 8,
};

struct SweepOverrideSpec {
  OverrideTarget target = OverrideTarget::SubnetParam;
  int index = 0;      // subnet index or projection index
  int param_idx = 0;  // model param index or coupling param index
  int node_idx = -1;  // -1 = all nodes, else [0, n_nodes) (SubnetParam only)
  int stim_idx = 0;   // stimulus index within subnet (StimScale only)
  std::vector<float> values;  // length n_sweep (or n_sweep * derived_size)
};

struct SweepConfig {
  int n_sweep = 1;
  int width = 8;
  int n_threads = 0;  // 0 = auto (hardware_concurrency on native, 1 on wasm32)
  int n_steps = 0;
  bool retain_traces = true;
  bool shared_noise = false;
  uint64_t seed = 42u;
  bool has_seed = false;
  std::vector<uint64_t> row_seeds;
  std::vector<std::string> feature_names;
  tvb::FeatureParams feature_params{};
  int feature_monitor_idx = 0;
  std::vector<int> feature_monitor_indices;  // empty => {feature_monitor_idx}
  std::vector<SweepOverrideSpec> overrides;
  // Empty, or length n_subnets where each entry has size:
  //   0                                    (all zeros),
  //   n_svar * n_nodes * n_modes           (broadcast across all rows), or
  //   n_sweep * n_svar * n_nodes * n_modes (per-row ICs).
  std::vector<std::vector<float>> initial_states;
  size_t worker_scratch_budget_bytes = 64ull * 1024ull * 1024ull;
  std::string device;
  bool device_explicit = false;
  int64_t feature_t_start = 0;
  int64_t feature_t_end = -1;
};

struct SweepMonitorOutput {
  std::vector<double> times;  // length n_emit
  // When retained == true: (n_sweep, n_emit, n_voi, n_space, n_modes) float32.
  // When retained == false: empty (0 bytes allocated).
  std::vector<float> data;
  bool retained = true;
  int n_sweep = 0;
  int n_emit = 0;
  int n_voi = 0;
  int n_space = 0;
  int n_modes = 1;
};

struct SweepFeatureOutput {
  std::string name;
  int n_components = 1;
  int n_freq = 0;
  bool is_multi_component = false;
  bool is_psd_raw = false;
  int n_sweep = 0;
  int n_voi = 0;
  int n_space = 0;
  int n_modes = 1;
  int n_windows = 1;
  bool has_windows = false;
  int n_tokens = 0;
  int d_tok = 0;
  bool is_stft_tokens = false;
  // Row-major contiguous float64:
  //   scalar:          (n_sweep, [n_windows,] n_voi, n_space, n_modes)
  //   multi-component: (n_sweep, [n_windows,] n_components, n_voi, n_space, n_modes)
  //   psd_raw:         (n_sweep, [n_windows,] n_voi, n_space, n_modes, n_freq)
  //   stft_tokens:     (n_sweep, [n_windows,] n_tokens, d_tok)
  std::vector<double> data;
};

struct SweepResult {
  int n_sweep = 0;
  int n_completed = 0;
  int width = 1;
  std::vector<SweepMonitorOutput> monitor_outputs;
  std::vector<SweepFeatureOutput> features;
  std::vector<double> feature_freqs;
  std::vector<std::vector<SweepFeatureOutput>> monitor_features;
  std::vector<std::vector<double>> monitor_feature_freqs;
  std::vector<uint8_t> had_non_finite;
  std::pair<int, int> stft_token_shape{0, 0};
  std::vector<std::pair<int, int>> monitor_stft_token_shapes;
  std::string device_used = "cpu-openmp";
  std::string device_name = "CPU OpenMP";
  int gpu_batch_size = 0;
  bool gpu_hybrid_feature_readback = false;
  bool warn_gpu_available = false;
  bool gpu_ds64 = false;
  std::string available_gpu_name;
};

struct SweepFeatureCheckpoint {
  std::string name;
  int n_components = 1;
  int n_freq = 0;
  int n_space = 0;
  int n_windows = 1;
  bool has_windows = false;
  int n_tokens = 0;
  int d_tok = 0;
  bool is_multi_component = false;
  bool is_psd_raw = false;
  bool is_stft_tokens = false;
  std::vector<double> data;
};

struct SweepCheckpoint {
  static constexpr uint32_t kFormatVersion = 4u;

  uint32_t format_version = kFormatVersion;
  uint64_t network_hash = 0;
  uint64_t plan_hash = 0;
  uint64_t config_hash = 0;
  uint64_t sweep_experiment_hash = 0;
  int n_sweep = 0;
  int n_completed = 0;
  int width = 1;
  int n_steps = 0;
  bool retain_traces = true;
  int feature_monitor_idx = 0;
  std::vector<int> feature_monitor_indices;
  std::vector<uint8_t> completed_groups;
  std::vector<uint8_t> had_non_finite;
  std::pair<int, int> stft_token_shape{0, 0};
  std::vector<std::pair<int, int>> monitor_stft_token_shapes;
  std::vector<std::vector<float>> mon_data;
  std::vector<SweepFeatureCheckpoint> features;
  std::vector<double> feature_freqs;
  std::vector<std::vector<SweepFeatureCheckpoint>> monitor_features;
  std::vector<std::vector<double>> monitor_feature_freqs;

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

// ---------------------------------------------------------------------------
// SIMD-width WorkerState<W> (W in {1, 4, 8, 16})
// ---------------------------------------------------------------------------

template <int W>
class SweepWorkerState {
  static_assert(W == 1 || W == 4 || W == 8 || W == 16,
                "SweepWorkerState<W> requires W in {1, 4, 8, 16}");

 public:
  SweepWorkerState(const CompiledNetwork &net, const MonitorPlan &plan,
                   const SweepConfig &cfg, const SweepPrecomputed &pre,
                   tvb::IsaKind exec_isa)
      : net_(net), plan_(plan), cfg_(cfg), pre_(pre), exec_isa_(exec_isa) {
    const size_t n_sn = net_.subnets.size();
    subnets_.resize(n_sn);
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net_.subnets[s];
      SubnetWork &sw = subnets_[s];
      const size_t node_modes = detail::checked_mul(
          static_cast<size_t>(sn.n_nodes), static_cast<size_t>(sn.n_modes),
          "SweepWorkerState: node_modes");
      const size_t hist_node_modes = detail::checked_mul(
          static_cast<size_t>(sn.hist_n_nodes), static_cast<size_t>(sn.n_modes),
          "SweepWorkerState: hist_node_modes");
      const size_t state_w = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(sn.n_svar), node_modes,
                              "SweepWorkerState: state"),
          static_cast<size_t>(W), "SweepWorkerState: state_w");
      const size_t c_w = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(sn.n_cvar), node_modes,
                              "SweepWorkerState: c"),
          static_cast<size_t>(W), "SweepWorkerState: c_w");
      const size_t p_w = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(sn.n_nodes),
                              static_cast<size_t>(sn.n_parm),
                              "SweepWorkerState: p"),
          static_cast<size_t>(W), "SweepWorkerState: p_w");
      const uint32_t h_cap = pre_.eff_H_cap.empty()
                                 ? sn.H_cap
                                 : pre_.eff_H_cap[s];
      const size_t ring_w = detail::checked_mul(
          detail::checked_mul(
              detail::checked_mul(sn.hist_cvars.size(), hist_node_modes,
                                  "SweepWorkerState: ring cvars"),
              static_cast<size_t>(h_cap), "SweepWorkerState: ring H_cap"),
          static_cast<size_t>(W), "SweepWorkerState: ring_w");

      sw.x.assign(state_w, 0.0f);
      sw.dx.assign(state_w, 0.0f);
      sw.xi.assign(state_w, 0.0f);
      sw.dxi.assign(state_w, 0.0f);
      if (sn.integrator == IntegratorKind::RK4) {
        sw.rk_k2.assign(state_w, 0.0f);
        sw.rk_k3.assign(state_w, 0.0f);
        sw.rk_k4.assign(state_w, 0.0f);
      }
      sw.stim_dx.assign(state_w, 0.0f);
      sw.c.assign(c_w, 0.0f);
      if (pre_.net_can_2step_csr) {
        sw.c2.assign(c_w, 0.0f);
      }
      if (pre_.has_pre_step_afferent_mon) {
        sw.pre_step_c.assign(c_w, 0.0f);
      }
      if (pre_.has_post_step_afferent_mon) {
        sw.post_c.assign(c_w, 0.0f);
      }
      sw.p.assign(p_w, 0.0f);
      // Pre-broadcast base subnet params once; overrides patch in setup_group.
      for (int n = 0; n < sn.n_nodes; ++n) {
        for (int k = 0; k < sn.n_parm; ++k) {
          const float val =
              sn.params[static_cast<size_t>(n) * static_cast<size_t>(sn.n_parm) +
                        static_cast<size_t>(k)];
          float *dst = sw.p.data() +
                       (static_cast<size_t>(n) * static_cast<size_t>(sn.n_parm) +
                        static_cast<size_t>(k)) *
                           static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) dst[l] = val;
        }
      }

      if (pre_.subnet_has_derived[s] != 0u) {
        const size_t dsz = static_cast<size_t>(pre_.subnet_derived_size[s]);
        const size_t derived_w = detail::checked_mul(
            dsz, static_cast<size_t>(W), "SweepWorkerState: derived_w");
        sw.derived.assign(derived_w, 0.0f);
        if (!sn.derived_data.empty()) {
          for (size_t k = 0; k < sn.derived_data.size(); ++k) {
            const float dv = sn.derived_data[k];
            for (int l = 0; l < W; ++l) {
              sw.derived[k * static_cast<size_t>(W) + static_cast<size_t>(l)] =
                  dv;
            }
          }
        }
      }

      sw.ring.assign(ring_w, 0.0f);
      sw.stim_scale.assign(
          detail::checked_mul(sn.stimuli.size(), static_cast<size_t>(W),
                              "SweepWorkerState: stim_scale"),
          1.0f);

      if (sn.has_local_coupling) {
        const size_t n_lc = std::max(
            sn.lc_sources.size(),
            static_cast<size_t>(std::max(0, sn.n_lc_channels)));
        const size_t nmw = detail::checked_mul(
            node_modes, static_cast<size_t>(W), "SweepWorkerState: lc nmw");
        sw.lc_src_buf.assign(nmw, 0.0f);
        sw.lc_val_buf.assign(
            detail::checked_mul(n_lc, nmw, "SweepWorkerState: lc_val_buf"),
            0.0f);
      }

      sw.noise_active = (pre_.subnet_noise_active[s] != 0u);
      sw.has_nsig_ov = (pre_.subnet_has_nsig_ov[s] != 0u);
      sw.eff_rng_kind = pre_.subnet_eff_rng_kind[s];
      sw.noise_scale.fill(1.0f);
      if (sw.noise_active) {
        sw.noise_buf.assign(state_w, 0.0f);
        const size_t state_sz =
            static_cast<size_t>(sn.n_svar) * node_modes;
        if (sw.has_nsig_ov) {
          sw.g_base_w.assign(state_w, 0.0);
        } else {
          sw.noise_g_base.resize(state_sz);
          for (size_t fi = 0; fi < state_sz; ++fi) {
            const float ns =
                (fi < sn.noise.nsig_full.size()) ? sn.noise.nsig_full[fi] : 0.0f;
            sw.noise_g_base[fi] = std::sqrt(2.0 * static_cast<double>(ns));
          }
        }
        if (sn.noise.ntau > 0.0) {
          sw.E = std::exp(-sn.dt / sn.noise.ntau);
          sw.sqrt_1_E2 = std::sqrt(std::max(0.0, 1.0 - sw.E * sw.E));
          sw.dt_sqrt_lambda = sn.dt * std::sqrt(1.0 / sn.noise.ntau);
          const size_t int_elems = detail::checked_mul(
              static_cast<size_t>(sn.n_int_svar), node_modes,
              "SweepWorkerState: int_elems");
          sw.ou_eta.assign(
              detail::checked_mul(int_elems, static_cast<size_t>(W),
                                  "SweepWorkerState: ou_eta"),
              0.0);
        } else {
          sw.sqrt_dt = std::sqrt(sn.dt);
          if (!sw.has_nsig_ov) {
            sw.noise_g_white_f32.resize(state_sz);
            for (size_t fi = 0; fi < state_sz; ++fi) {
              sw.noise_g_white_f32[fi] =
                  static_cast<float>(sw.noise_g_base[fi] * sw.sqrt_dt);
            }
          }
        }
      }
    }

    const size_t n_proj = net_.projections.size();
    projs_.resize(n_proj);
    for (size_t pi = 0; pi < n_proj; ++pi) {
      const CompiledProjection &p = net_.projections[pi];
      ProjWork &pw = projs_[pi];
      const size_t n_cfp = std::max<size_t>(8u, p.coupling_params.size());
      pw.cfp.assign(detail::checked_mul(n_cfp, static_cast<size_t>(W),
                                        "SweepWorkerState: cfp"),
                    0.0f);
      for (size_t k = 0; k < p.coupling_params.size(); ++k) {
        const float v = p.coupling_params[k];
        for (int l = 0; l < W; ++l) {
          pw.cfp[k * static_cast<size_t>(W) + static_cast<size_t>(l)] = v;
        }
      }
      pw.scale.fill(p.scale);
      pw.cv_w.fill(p.cv);
      pw.has_cv_override =
          (pi < pre_.proj_cv_ovs.size() && !pre_.proj_cv_ovs[pi].empty());
      if (pw.has_cv_override) {
        const size_t n_edges = p.weights.size();
        pw.idelays_w.assign(detail::checked_mul(n_edges, static_cast<size_t>(W),
                                                "SweepWorkerState: idelays_w"),
                            0u);
      }
    }

    const size_t n_mon = plan_.monitors.size();
    mon_engines_.resize(n_mon);
    for (size_t mi = 0; mi < n_mon; ++mi) {
      const CompiledMonitor &cm = plan_.monitors[mi];
      const bool force_obs_rng = !pre_.mon_obsnoise_scale_ovs[mi].empty();
      for (int l = 0; l < W; ++l) {
        MonitorEngine &eng = mon_engines_[mi][static_cast<size_t>(l)];
        eng = make_monitor_engine(cm, force_obs_rng);
        if (auto *bw = std::get_if<BwMon>(&eng)) {
          bw->poison_on_error = true;
        }
      }
    }
    emit_cursors_.assign(n_mon, 0);

    // Feature buffers: strictly request-driven, per requested feature monitor!
    if (!pre_.unique_feature_names.empty()) {
      const size_t n_fslots = pre_.feature_monitor_indices.size();
      const size_t n_win = static_cast<size_t>(pre_.n_windows);
      const bool has_sr = (cfg_.feature_params.spatial_reduction !=
                           tvb::SpatialReduction::None);
      if (!pre_.needs_tier2) {
        // Tier-1 online path: ZERO time-series storage!
        online_accums_.resize(n_fslots);
        peak_accums_.resize(n_fslots);
        cov_accums_.resize(n_fslots);
        online_obs_rows_.resize(n_fslots);
        spatial_obs_rows_.resize(n_fslots);
        for (size_t slot = 0; slot < n_fslots; ++slot) {
          const int fmi = pre_.feature_monitor_indices[slot];
          const CompiledMonitor &fm =
              plan_.monitors[static_cast<size_t>(fmi)];
          const size_t n_series_raw = detail::checked_mul(
              detail::checked_mul(static_cast<size_t>(fm.n_voi),
                                  static_cast<size_t>(fm.n_space),
                                  "SweepWorkerState: feat n_series_raw"),
              static_cast<size_t>(fm.n_out_modes),
              "SweepWorkerState: feat n_series_raw");
          online_obs_rows_[slot].assign(
              detail::checked_mul(n_series_raw, static_cast<size_t>(W),
                                  "SweepWorkerState: online_obs_row"),
              0.0f);
          if (has_sr) {
            const int n_sp_eff = pre_.feat_mon_n_space_eff[slot];
            const size_t n_series_eff = detail::checked_mul(
                detail::checked_mul(static_cast<size_t>(fm.n_voi),
                                    static_cast<size_t>(n_sp_eff),
                                    "SweepWorkerState: feat n_series_eff"),
                static_cast<size_t>(fm.n_out_modes),
                "SweepWorkerState: feat n_series_eff");
            spatial_obs_rows_[slot].assign(
                detail::checked_mul(n_series_eff, static_cast<size_t>(W),
                                    "SweepWorkerState: spatial_obs_row"),
                0.0f);
          }
          if (pre_.has_t1_stats) online_accums_[slot].resize(n_win);
          if (pre_.has_peaks) peak_accums_[slot].resize(n_win);
          if (pre_.has_fc) cov_accums_[slot].resize(n_win);
        }
      } else if (!cfg_.retain_traces) {
        // Tier-2 without trace retention: reusable per-worker (W * n_series_eff, n_emit)
        // buffer per feature monitor (validated against worker_scratch_budget_bytes).
        worker_ts_bufs_.resize(n_fslots);
        size_t max_eff_elems = 0u;
        for (size_t slot = 0; slot < n_fslots; ++slot) {
          const int fmi = pre_.feature_monitor_indices[slot];
          const CompiledMonitor &fm =
              plan_.monitors[static_cast<size_t>(fmi)];
          const int n_sp_eff = pre_.feat_mon_n_space_eff[slot];
          const size_t n_series_eff = detail::checked_mul(
              detail::checked_mul(static_cast<size_t>(fm.n_voi),
                                  static_cast<size_t>(n_sp_eff),
                                  "SweepWorkerState: feat n_series_eff"),
              static_cast<size_t>(fm.n_out_modes),
              "SweepWorkerState: feat n_series_eff");
          if (n_series_eff > max_eff_elems) max_eff_elems = n_series_eff;
          const size_t w_len = static_cast<size_t>(pre_.feat_mon_w_len[slot]);
          const size_t elems = detail::checked_mul(
              detail::checked_mul(static_cast<size_t>(W), n_series_eff,
                                  "SweepWorkerState: worker_ts_buf"),
              w_len, "SweepWorkerState: worker_ts_buf");
          worker_ts_bufs_[slot].assign(elems, 0.0f);
        }
        if (has_sr && max_eff_elems > 0u) {
          lane_reduced_buf_.assign(max_eff_elems, 0.0f);
        }
      } else {
        // Tier-2 with trace retention: single-row transpose scratch (n_series, w_len).
        row_ts_bufs_.resize(n_fslots);
        for (size_t slot = 0; slot < n_fslots; ++slot) {
          const int fmi = pre_.feature_monitor_indices[slot];
          const CompiledMonitor &fm =
              plan_.monitors[static_cast<size_t>(fmi)];
          const size_t n_series = detail::checked_mul(
              detail::checked_mul(static_cast<size_t>(fm.n_voi),
                                  static_cast<size_t>(fm.n_space),
                                  "SweepWorkerState: feat n_series"),
              static_cast<size_t>(fm.n_out_modes),
              "SweepWorkerState: feat n_series");
          const size_t w_len = static_cast<size_t>(pre_.feat_mon_w_len[slot]);
          row_ts_bufs_[slot].assign(
              detail::checked_mul(n_series, w_len,
                                  "SweepWorkerState: row_ts_buf"),
              0.0f);
        }
      }
    }
  }

  void check_lane_states_finite(int active_lanes) {
    const size_t n_sn = net_.subnets.size();
    for (size_t s = 0; s < n_sn; ++s) {
      const float *x = subnets_[s].x.data();
      const size_t n_elems = subnets_[s].x.size() / static_cast<size_t>(W);
      for (int l = 0; l < active_lanes; ++l) {
        if (lane_nonfinite_[static_cast<size_t>(l)]) continue;
        for (size_t k = 0; k < n_elems; ++k) {
          if (!std::isfinite(x[k * static_cast<size_t>(W) +
                               static_cast<size_t>(l)])) {
            lane_nonfinite_[static_cast<size_t>(l)] = 1u;
            break;
          }
        }
      }
    }
  }

  bool run_group(size_t base_row, int active_lanes, SweepResult &result,
                 const std::atomic<bool> *cancel_flag = nullptr,
                 const std::function<void()> *check_interrupt_cb = nullptr) {
    setup_group(base_row, active_lanes);

    uint64_t t_abs = 0u;
    uint64_t stim_step = 0u;
    const bool single_step_fused_ok =
        (net_.coupling_schedule == CouplingStageMode::OncePerStep) &&
        !pre_.disable_fastpath && !pre_.has_pre_step_afferent_mon &&
        !pre_.has_post_step_afferent_mon &&
        std::all_of(pre_.subnet_can_fused_heun.begin(),
                    pre_.subnet_can_fused_heun.end(),
                    [](uint8_t f) { return f != 0u; });

    for (int step = 0; step < cfg_.n_steps; ++step) {
      if ((step & 255) == 0 || ((step + 1) & 255) == 0) {
        if (cancel_flag != nullptr &&
            cancel_flag->load(std::memory_order_acquire)) {
          return false;
        }
        if (check_interrupt_cb != nullptr && *check_interrupt_cb) {
          (*check_interrupt_cb)();
        }
      }

      if (pre_.net_can_2step_csr && (step + 1) < cfg_.n_steps) {
        const size_t n_sn = net_.subnets.size();
        for (size_t s = 0; s < n_sn; ++s) {
          std::fill(subnets_[s].c.begin(), subnets_[s].c.end(), 0.0f);
          std::fill(subnets_[s].c2.begin(), subnets_[s].c2.end(), 0.0f);
        }
        for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
          apply_projection_2step(pi, t_abs);
        }

        const bool all_fused = std::all_of(
            pre_.subnet_can_fused_heun.begin(),
            pre_.subnet_can_fused_heun.end(), [](uint8_t f) { return f != 0u; });
        if (all_fused) {
          const bool store_mid_xi = monitors_need_state_at_next_tick(t_abs);
          for (size_t s = 0; s < n_sn; ++s) {
            run_subnet_heun_fused(s, /*n_sub=*/2, store_mid_xi);
          }
          step_monitors(t_abs, base_row, active_lanes, result,
                        /*read_from_xi=*/true);
          step_monitors(t_abs + 1u, base_row, active_lanes, result,
                        /*read_from_xi=*/false);
        } else {
          for (int sub = 0; sub < 2; ++sub) {
            const uint64_t t_sub = t_abs + static_cast<uint64_t>(sub);
            const uint64_t s_sub = stim_step + static_cast<uint64_t>(sub);
            for (size_t s = 0; s < n_sn; ++s) {
              if (sub == 1) {
                subnets_[s].c.swap(subnets_[s].c2);
              }
              if (pre_.subnet_can_fused_heun[s] != 0u) {
                run_subnet_heun_fused(s, /*n_sub=*/1, /*store_mid_xi=*/false);
              } else {
                const CompiledSubnet &sn = net_.subnets[s];
                integrate_subnet_once_per_step(s, t_sub + 1u, s_sub);
                record_subnet_nonfinite(s);
                ++subnets_[s].subnet_step;
                const uint32_t h_cap =
                    pre_.eff_H_cap.empty() ? sn.H_cap : pre_.eff_H_cap[s];
                const uint32_t slot = static_cast<uint32_t>(
                    (subnets_[s].subnet_step - 1u) &
                    static_cast<uint64_t>(h_cap - 1u));
                push_state_to_ring(s, slot);
              }
            }
            step_monitors(t_sub, base_row, active_lanes, result,
                          /*read_from_xi=*/false);
          }
        }
        t_abs += 2u;
        stim_step += 2u;
        ++step;
        continue;
      }

      if (single_step_fused_ok) {
        const size_t n_sn = net_.subnets.size();
        for (size_t s = 0; s < n_sn; ++s) {
          std::fill(subnets_[s].c.begin(), subnets_[s].c.end(), 0.0f);
        }
        for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
          apply_projection(pi, t_abs, /*stage2=*/false,
                           /*write_post_c=*/false);
        }
        for (size_t s = 0; s < n_sn; ++s) {
          run_subnet_heun_fused(s, /*n_sub=*/1, /*store_mid_xi=*/false);
        }
      } else if (net_.coupling_schedule == CouplingStageMode::OncePerStep) {
        step_once_per_step(t_abs, stim_step);
      } else {
        step_per_stage(t_abs, stim_step);
      }
      step_monitors(t_abs, base_row, active_lanes, result,
                    /*read_from_xi=*/false);
      ++t_abs;
      ++stim_step;
    }

    finalize_monitors(base_row, active_lanes, result);
    for (int l = 0; l < active_lanes; ++l) {
      if (base_row + static_cast<size_t>(l) < result.had_non_finite.size()) {
        result.had_non_finite[base_row + static_cast<size_t>(l)] =
            lane_nonfinite_[static_cast<size_t>(l)];
      }
    }

    if (!pre_.unique_feature_names.empty()) {
      finalize_group_features(base_row, active_lanes, result);
    }
    return true;
  }

 private:
  struct SubnetWork {
    std::vector<float> x;
    std::vector<float> dx;
    std::vector<float> xi;
    std::vector<float> dxi;
    std::vector<float> rk_k2;
    std::vector<float> rk_k3;
    std::vector<float> rk_k4;
    std::vector<float> stim_dx;
    std::vector<float> c;
    std::vector<float> c2;
    std::vector<float> pre_step_c;
    std::vector<float> post_c;
    std::vector<float> p;
    std::vector<float> derived;
    std::vector<float> ring;
    std::vector<float> stim_scale;
    std::vector<float> lc_src_buf;
    std::vector<float> lc_val_buf;

    uint64_t subnet_step = 0u;

    // Noise runtime
    bool noise_active = false;
    bool has_nsig_ov = false;
    RngKind eff_rng_kind = RngKind::None;
    std::vector<float> noise_buf;
    std::vector<double> g_base_w;
    std::array<float, W> noise_scale{};
    std::vector<float> noise_g_white_f32;
    std::vector<double> noise_g_base;
    std::vector<double> ou_eta;
    std::array<tvb::NumPyMT19937, W> mt_lanes;
    std::array<uint64_t, W> lane_seed{};
    std::array<uint64_t, W> lane_sweep_idx{};
    bool group_shared_philox = false;
    double E = 0.0;
    double sqrt_1_E2 = 0.0;
    double dt_sqrt_lambda = 0.0;
    double sqrt_dt = 0.0;
  };

  struct ProjWork {
    std::vector<float> cfp;
    std::array<float, W> scale{};
    std::array<float, W> cv_w{};
    bool has_cv_override = false;
    std::vector<uint32_t> idelays_w;
  };

  void setup_group(size_t base_row, int active_lanes) {
    lane_nonfinite_.fill(0u);
    const size_t n_sn = net_.subnets.size();
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net_.subnets[s];
      SubnetWork &sw = subnets_[s];
      sw.subnet_step = 0u;

      // 1. Patch SubnetParam overrides (padded lanes copy lane 0).
      for (size_t ov_i : pre_.subnet_param_ovs[s]) {
        const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
        const int p_idx = ov.param_idx;
        if (ov.node_idx == -1) {
          for (int n = 0; n < sn.n_nodes; ++n) {
            float *dst = sw.p.data() +
                         (static_cast<size_t>(n) * static_cast<size_t>(sn.n_parm) +
                          static_cast<size_t>(p_idx)) *
                             static_cast<size_t>(W);
            for (int l = 0; l < active_lanes; ++l) {
              dst[l] = ov.values[base_row + static_cast<size_t>(l)];
            }
            for (int l = active_lanes; l < W; ++l) {
              dst[l] = dst[0];
            }
          }
        } else {
          float *dst = sw.p.data() +
                       (static_cast<size_t>(ov.node_idx) *
                            static_cast<size_t>(sn.n_parm) +
                        static_cast<size_t>(p_idx)) *
                           static_cast<size_t>(W);
          for (int l = 0; l < active_lanes; ++l) {
            dst[l] = ov.values[base_row + static_cast<size_t>(l)];
          }
          for (int l = active_lanes; l < W; ++l) {
            dst[l] = dst[0];
          }
        }
      }

      // 2. Patch DerivedData overrides (padded lanes copy lane 0).
      if (!pre_.subnet_derived_ovs[s].empty()) {
        const size_t dsz = static_cast<size_t>(pre_.subnet_derived_size[s]);
        for (size_t ov_i : pre_.subnet_derived_ovs[s]) {
          const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
          for (int l = 0; l < active_lanes; ++l) {
            const float *src_d =
                ov.values.data() +
                (base_row + static_cast<size_t>(l)) * dsz;
            for (size_t k = 0; k < dsz; ++k) {
              sw.derived[k * static_cast<size_t>(W) + static_cast<size_t>(l)] =
                  src_d[k];
            }
          }
          for (int l = active_lanes; l < W; ++l) {
            for (size_t k = 0; k < dsz; ++k) {
              sw.derived[k * static_cast<size_t>(W) + static_cast<size_t>(l)] =
                  sw.derived[k * static_cast<size_t>(W)];
            }
          }
        }
      }

      // 3. Patch StimScale overrides (padded lanes copy lane 0).
      if (!sn.stimuli.empty()) {
        std::fill(sw.stim_scale.begin(), sw.stim_scale.end(), 1.0f);
        for (size_t ov_i : pre_.subnet_stim_ovs[s]) {
          const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
          float *dst = sw.stim_scale.data() +
                       static_cast<size_t>(ov.stim_idx) * static_cast<size_t>(W);
          for (int l = 0; l < active_lanes; ++l) {
            dst[l] = ov.values[base_row + static_cast<size_t>(l)];
          }
          for (int l = active_lanes; l < W; ++l) {
            dst[l] = dst[0];
          }
        }
      }

      // 4. Load initial state x0 and prefill history ring.
      const size_t state_sz = static_cast<size_t>(sn.n_svar) *
                              static_cast<size_t>(sn.n_nodes) *
                              static_cast<size_t>(sn.n_modes);
      if (cfg_.initial_states.empty() || cfg_.initial_states[s].empty()) {
        std::fill(sw.x.begin(), sw.x.end(), 0.0f);
      } else if (cfg_.initial_states[s].size() == state_sz) {
        const float *ic = cfg_.initial_states[s].data();
        for (size_t k = 0; k < state_sz; ++k) {
          float *dst = sw.x.data() + k * static_cast<size_t>(W);
          const float v = ic[k];
          for (int l = 0; l < W; ++l) dst[l] = v;
        }
      } else {
        for (int l = 0; l < W; ++l) {
          const size_t row = (l < active_lanes)
                                 ? (base_row + static_cast<size_t>(l))
                                 : base_row;
          const float *ic = cfg_.initial_states[s].data() + row * state_sz;
          for (size_t k = 0; k < state_sz; ++k) {
            sw.x[k * static_cast<size_t>(W) + static_cast<size_t>(l)] = ic[k];
          }
        }
      }
      prefill_ring_from_state(s);
      std::fill(sw.c.begin(), sw.c.end(), 0.0f);
      if (pre_.has_pre_step_afferent_mon) {
        std::fill(sw.pre_step_c.begin(), sw.pre_step_c.end(), 0.0f);
      }
      if (pre_.has_post_step_afferent_mon) {
        std::fill(sw.post_c.begin(), sw.post_c.end(), 0.0f);
      }

      // 5. Initialize per-lane stochastic RNG, OU state, and noise overrides.
      if (sw.noise_active) {
        const size_t node_modes =
            static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
        if (sw.has_nsig_ov) {
          for (size_t k = 0; k < state_sz; ++k) {
            const double base_nsig =
                (k < sn.noise.nsig_full.size())
                    ? static_cast<double>(sn.noise.nsig_full[k])
                    : 0.0;
            const double g0 = std::sqrt(2.0 * base_nsig);
            double *dst = sw.g_base_w.data() + k * static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) dst[l] = g0;
          }
          for (size_t ov_i : pre_.subnet_nsig_ovs[s]) {
            const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
            const int sv_beg = (ov.param_idx == -1) ? 0 : ov.param_idx;
            const int sv_end =
                (ov.param_idx == -1) ? sn.n_svar : (ov.param_idx + 1);
            const int nd_beg = (ov.node_idx == -1) ? 0 : ov.node_idx;
            const int nd_end =
                (ov.node_idx == -1) ? sn.n_nodes : (ov.node_idx + 1);
            for (int sv = sv_beg; sv < sv_end; ++sv) {
              for (int nd = nd_beg; nd < nd_end; ++nd) {
                for (int md = 0; md < sn.n_modes; ++md) {
                  const size_t flat_idx =
                      static_cast<size_t>(sv) * node_modes +
                      static_cast<size_t>(nd) * static_cast<size_t>(sn.n_modes) +
                      static_cast<size_t>(md);
                  double *dst =
                      sw.g_base_w.data() + flat_idx * static_cast<size_t>(W);
                  for (int l = 0; l < active_lanes; ++l) {
                    const double nv = static_cast<double>(
                        ov.values[base_row + static_cast<size_t>(l)]);
                    dst[l] = std::sqrt(2.0 * (nv > 0.0 ? nv : 0.0));
                  }
                  for (int l = active_lanes; l < W; ++l) {
                    dst[l] = dst[0];
                  }
                }
              }
            }
          }
        }
        sw.noise_scale.fill(1.0f);
        for (size_t ov_i : pre_.subnet_noise_scale_ovs[s]) {
          const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
          for (int l = 0; l < active_lanes; ++l) {
            sw.noise_scale[static_cast<size_t>(l)] *=
                ov.values[base_row + static_cast<size_t>(l)];
          }
          for (int l = active_lanes; l < W; ++l) {
            sw.noise_scale[static_cast<size_t>(l)] = sw.noise_scale[0];
          }
        }

        const bool has_row_seeds = !cfg_.row_seeds.empty();
        const bool cfg_crn_active = sweep_detail::is_crn_seed(cfg_.seed);
        bool all_lanes_stream0 = true;
        for (int l = 0; l < W; ++l) {
          const size_t row = (l < active_lanes)
                                 ? (base_row + static_cast<size_t>(l))
                                 : base_row;
          const sweep_detail::SweepRowSeed rs =
              sweep_detail::resolve_sweep_row_seed(
                  cfg_, static_cast<uint64_t>(row));
          if (sw.eff_rng_kind == RngKind::Philox4x32 && !has_row_seeds &&
              !cfg_.has_seed && !cfg_crn_active) {
            sw.lane_seed[static_cast<size_t>(l)] = sn.noise.seed;
          } else {
            sw.lane_seed[static_cast<size_t>(l)] = rs.base_seed;
          }
          sw.lane_sweep_idx[static_cast<size_t>(l)] = rs.eff_row;
          if (sw.eff_rng_kind == RngKind::NumPyMT19937) {
            if (!has_row_seeds && !cfg_crn_active && !cfg_.has_seed &&
                sn.noise.has_mt_state &&
                (cfg_.n_sweep == 1 || cfg_.shared_noise)) {
              sw.mt_lanes[static_cast<size_t>(l)].set_state(sn.noise.mt_state);
            } else {
              sw.mt_lanes[static_cast<size_t>(l)].seed(
                  sweep_detail::mix_mt_seed(rs.base_seed, rs.eff_row,
                                            static_cast<uint64_t>(s),
                                            sn.noise.seed));
            }
          }
          if (sw.lane_seed[static_cast<size_t>(l)] != sw.lane_seed[0] ||
              sw.lane_sweep_idx[static_cast<size_t>(l)] != 0u) {
            all_lanes_stream0 = false;
          }
        }
        sw.group_shared_philox = all_lanes_stream0;

        if (sn.noise.ntau > 0.0) {
          const size_t int_elems = static_cast<size_t>(sn.n_int_svar) *
                                   static_cast<size_t>(sn.n_nodes) *
                                   static_cast<size_t>(sn.n_modes);
          if (!has_row_seeds && !cfg_.has_seed && !cfg_crn_active &&
              !sn.noise.init_eta.empty()) {
            for (size_t k = 0; k < int_elems; ++k) {
              const double e = sn.noise.init_eta[k];
              double *dst = sw.ou_eta.data() + k * static_cast<size_t>(W);
              for (int l = 0; l < W; ++l) dst[l] = e;
            }
          } else if (int_elems > 0u) {
            if (sw.eff_rng_kind == RngKind::NumPyMT19937) {
              for (int l = 0; l < W; ++l) {
                auto &mt = sw.mt_lanes[static_cast<size_t>(l)];
                for (size_t k = 0; k < int_elems; ++k) {
                  sw.ou_eta[k * static_cast<size_t>(W) + static_cast<size_t>(l)] =
                      mt.next_gauss();
                }
              }
            } else if (sw.eff_rng_kind == RngKind::Philox4x32) {
              if (sw.group_shared_philox) {
                size_t k = 0u;
                while (k < int_elems) {
                  const auto z = tvb::philox4x32_subnet_normals(
                      sw.lane_seed[0], 0u, static_cast<uint32_t>(s),
                      ~uint64_t{0}, static_cast<uint32_t>(k >> 2));
                  for (int q = 0; q < 4 && k < int_elems; ++q, ++k) {
                    const double zv = static_cast<double>(z[static_cast<size_t>(q)]);
                    double *dst = sw.ou_eta.data() + k * static_cast<size_t>(W);
                    for (int l = 0; l < W; ++l) dst[l] = zv;
                  }
                }
              } else {
                for (int l = 0; l < W; ++l) {
                  const uint64_t lseed = sw.lane_seed[static_cast<size_t>(l)];
                  const uint64_t sidx = sw.lane_sweep_idx[static_cast<size_t>(l)];
                  size_t k = 0u;
                  while (k < int_elems) {
                    const auto z = tvb::philox4x32_subnet_normals(
                        lseed, sidx, static_cast<uint32_t>(s), ~uint64_t{0},
                        static_cast<uint32_t>(k >> 2));
                    for (int q = 0; q < 4 && k < int_elems; ++q, ++k) {
                      sw.ou_eta[k * static_cast<size_t>(W) +
                                static_cast<size_t>(l)] =
                          static_cast<double>(z[static_cast<size_t>(q)]);
                    }
                  }
                }
              }
            }
          }
        }
      }
    }

    // 6. Patch Projection overrides (CouplingParam & CouplingScale).
    for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
      ProjWork &pw = projs_[pi];
      for (size_t ov_i : pre_.proj_param_ovs[pi]) {
        const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
        float *dst = pw.cfp.data() +
                     static_cast<size_t>(ov.param_idx) * static_cast<size_t>(W);
        for (int l = 0; l < active_lanes; ++l) {
          dst[l] = ov.values[base_row + static_cast<size_t>(l)];
        }
        for (int l = active_lanes; l < W; ++l) {
          dst[l] = dst[0];
        }
      }
      for (size_t ov_i : pre_.proj_scale_ovs[pi]) {
        const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
        for (int l = 0; l < active_lanes; ++l) {
          pw.scale[static_cast<size_t>(l)] =
              ov.values[base_row + static_cast<size_t>(l)];
        }
        for (int l = active_lanes; l < W; ++l) {
          pw.scale[static_cast<size_t>(l)] = pw.scale[0];
        }
      }
      if (pw.has_cv_override) {
        const CompiledProjection &p = net_.projections[pi];
        const CompiledSubnet &src =
            net_.subnets[static_cast<size_t>(p.src_subnet)];
        for (size_t ov_i : pre_.proj_cv_ovs[pi]) {
          const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
          for (int l = 0; l < active_lanes; ++l) {
            pw.cv_w[static_cast<size_t>(l)] =
                ov.values[base_row + static_cast<size_t>(l)];
          }
          for (int l = active_lanes; l < W; ++l) {
            pw.cv_w[static_cast<size_t>(l)] = pw.cv_w[0];
          }
        }
        const size_t n_edges = p.lengths.size();
        const double inv_dt = 1.0 / src.dt;
        for (size_t e = 0; e < n_edges; ++e) {
          const double len = static_cast<double>(p.lengths[e]);
          uint32_t *dst_d = pw.idelays_w.data() + e * static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) {
            const double raw_d =
                len / static_cast<double>(pw.cv_w[static_cast<size_t>(l)]) *
                inv_dt;
            if (raw_d > 0.0) {
              const double fl = std::floor(raw_d);
              const double frac = raw_d - fl;
              const double rounded =
                  (frac > 0.5 || (frac == 0.5 && std::fmod(fl, 2.0) != 0.0))
                      ? (fl + 1.0)
                      : fl;
              dst_d[l] = static_cast<uint32_t>(rounded);
            } else {
              dst_d[l] = 0u;
            }
          }
        }
      }
    }

    // 7. Reset per-lane monitor engines & per-group feature accumulators.
    for (size_t mi = 0; mi < plan_.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan_.monitors[mi];
      const bool force_obs_rng = !pre_.mon_obsnoise_scale_ovs[mi].empty();
      emit_cursors_[mi] = 0;
      for (int l = 0; l < active_lanes; ++l) {
        MonitorEngine &eng = mon_engines_[mi][static_cast<size_t>(l)];
        reset_monitor_engine(eng, cm, 0u, force_obs_rng);
        if (auto *bw = std::get_if<BwMon>(&eng)) {
          bw->poison_on_error = true;
        }
        // Apply per-row observation noise scaling & seeding for Projection monitors.
        if (auto *pm = std::get_if<ProjectionMon>(&eng)) {
          pm->obsnoise_scale = 1.0;
          for (size_t ov_i : pre_.mon_obsnoise_scale_ovs[mi]) {
            const SweepOverrideSpec &ov = cfg_.overrides[ov_i];
            pm->obsnoise_scale *= static_cast<double>(
                ov.values[base_row + static_cast<size_t>(l)]);
          }
          if (pm->has_obsnoise) {
            const uint64_t row =
                static_cast<uint64_t>(base_row + static_cast<size_t>(l));
            const bool has_rseeds = !cfg_.row_seeds.empty();
            const bool has_cfg_seed = cfg_.has_seed;
            const sweep_detail::SweepRowSeed rs =
                sweep_detail::resolve_sweep_row_seed(cfg_, row);
            const bool row_crn_active = rs.crn_active;
            const uint64_t eff_base_seed = rs.base_seed;
            const uint64_t eff_row_arg = rs.eff_row;
            const bool reseed_proj =
                has_rseeds || !cfg_.shared_noise || has_cfg_seed ||
                row_crn_active;
            if (reseed_proj) {
              const bool ignore_init_eta =
                  has_rseeds || has_cfg_seed || row_crn_active;
              auto reinit_proj_ou_eta = [&]() {
                if (cm.obsnoise.ntau > 0.0 &&
                    (ignore_init_eta || cm.obsnoise.init_eta.empty()) &&
                    !pm->ou_eta.empty()) {
                  const size_t n_sens = static_cast<size_t>(cm.n_sensors);
                  std::vector<double> sens_eta(n_sens, 0.0);
                  if (pm->obs_rng_kind == RngKind::Philox4x32) {
                    mon_detail::fill_philox_normals_f64(
                        sens_eta.data(), n_sens, pm->philox_key,
                        ~uint64_t{0}, 0x80000000u | cm.monitor_idx);
                  } else if (pm->obs_rng_kind == RngKind::NumPyMT19937) {
                    pm->mt_rng.fill_normals_f64(sens_eta.data(), n_sens);
                  }
                  for (int s_i = 0; s_i < cm.n_sensors; ++s_i) {
                    const double e = sens_eta[static_cast<size_t>(s_i)];
                    for (int v_i = 0; v_i < cm.n_voi; ++v_i) {
                      pm->ou_eta[static_cast<size_t>(s_i) *
                                     static_cast<size_t>(cm.n_voi) +
                                 static_cast<size_t>(v_i)] = e;
                    }
                  }
                }
              };
              if (pm->obs_rng_kind == RngKind::Philox4x32) {
                if (has_rseeds || has_cfg_seed || row_crn_active) {
                  pm->philox_key = tvb::philox4x32_sweep_key(
                      eff_base_seed,
                      (cm.obsnoise.seed ^ eff_row_arg) ^
                          (static_cast<uint64_t>(mi) << 32));
                } else {
                  pm->philox_key =
                      tvb::philox4x32_sweep_key(cm.obsnoise.seed, row);
                }
                pm->philox_step = 0u;
                reinit_proj_ou_eta();
              } else if (pm->obs_rng_kind == RngKind::NumPyMT19937 &&
                         (has_rseeds || has_cfg_seed || row_crn_active ||
                          !(cm.obsnoise.has_mt_state &&
                            (cfg_.n_sweep == 1 || cfg_.shared_noise)))) {
                if (has_rseeds || has_cfg_seed || row_crn_active) {
                  pm->mt_rng.seed(sweep_detail::mix_mt_seed(
                      eff_base_seed, eff_row_arg, static_cast<uint64_t>(mi),
                      cm.obsnoise.seed));
                } else {
                  pm->mt_rng.seed(sweep_detail::mix_mt_seed(
                      cm.obsnoise.seed, row, static_cast<uint64_t>(mi), 0u));
                }
                reinit_proj_ou_eta();
              }
            }
          }
        }
      }
    }

    if (!pre_.unique_feature_names.empty() && !pre_.needs_tier2) {
      const double dt_samp =
          (std::isfinite(cfg_.feature_params.fs) && cfg_.feature_params.fs > 0.0)
              ? (1.0 / cfg_.feature_params.fs)
              : 1.0;
      const size_t n_win = static_cast<size_t>(pre_.n_windows);
      for (size_t slot = 0; slot < pre_.feature_monitor_indices.size();
           ++slot) {
        const CompiledMonitor &fm =
            plan_.monitors[static_cast<size_t>(pre_.feature_monitor_indices[slot])];
        const int n_sp_eff = pre_.feat_mon_n_space_eff[slot];
        const size_t n_nodes_modes = detail::checked_mul(
            static_cast<size_t>(std::max(0, n_sp_eff)),
            static_cast<size_t>(std::max(0, fm.n_out_modes)),
            "SweepRunner: feature n_space * n_out_modes");
        if (n_nodes_modes >
            static_cast<size_t>(std::numeric_limits<int>::max())) {
          throw std::overflow_error(
              "SweepRunner: feature n_space * n_out_modes exceeds int::max");
        }
        for (size_t wi = 0; wi < n_win; ++wi) {
          if (pre_.has_t1_stats) {
            online_accums_[slot][wi].reset(
                fm.n_voi, static_cast<int>(n_nodes_modes), dt_samp);
          }
          if (pre_.has_peaks) {
            peak_accums_[slot][wi].reset(
                fm.n_voi, static_cast<int>(n_nodes_modes),
                cfg_.feature_params.peak_threshold,
                cfg_.feature_params.peak_min_distance_ms);
          }
          if (pre_.has_fc) {
            cov_accums_[slot][wi].reset(fm.n_voi, n_sp_eff, fm.n_out_modes);
          }
        }
      }
    }
  }

  // Pool (n_nodes, n_modes, W) state plane to (n_rois, n_modes, W).
  void pool_plane_to_roi_w(const CompiledSubnet &sn, const float *plane,
                           float *roi_out) {
    const int n_rois = sn.n_rois;
    const int n_nodes = sn.n_nodes;
    const int n_modes = sn.n_modes;
    const size_t roi_mw = static_cast<size_t>(n_rois) *
                          static_cast<size_t>(n_modes) * static_cast<size_t>(W);
    roi_acc_buf_.assign(roi_mw, 0.0);
    for (int v = 0; v < n_nodes; ++v) {
      const int r = sn.region_mapping[static_cast<size_t>(v)];
      const float *src_row =
          plane + static_cast<size_t>(v) * static_cast<size_t>(n_modes) *
                      static_cast<size_t>(W);
      double *dst_row =
          roi_acc_buf_.data() + static_cast<size_t>(r) *
                                    static_cast<size_t>(n_modes) *
                                    static_cast<size_t>(W);
      const size_t mw = static_cast<size_t>(n_modes) * static_cast<size_t>(W);
      for (size_t k = 0; k < mw; ++k) {
        dst_row[k] += static_cast<double>(src_row[k]);
      }
    }
    for (int r = 0; r < n_rois; ++r) {
      const double inv =
          static_cast<double>(sn.inv_roi_counts[static_cast<size_t>(r)]);
      const double *src_row =
          roi_acc_buf_.data() + static_cast<size_t>(r) *
                                    static_cast<size_t>(n_modes) *
                                    static_cast<size_t>(W);
      float *dst_row =
          roi_out + static_cast<size_t>(r) * static_cast<size_t>(n_modes) *
                        static_cast<size_t>(W);
      const size_t mw = static_cast<size_t>(n_modes) * static_cast<size_t>(W);
      for (size_t k = 0; k < mw; ++k) {
        dst_row[k] = static_cast<float>(src_row[k] * inv);
      }
    }
  }

  void pool_svar_to_roi_w(size_t s, const float *x_ptr, int sv,
                          float *roi_out) {
    const CompiledSubnet &sn = net_.subnets[s];
    const size_t nmw = static_cast<size_t>(sn.n_nodes) *
                       static_cast<size_t>(sn.n_modes) * static_cast<size_t>(W);
    pool_plane_to_roi_w(sn, x_ptr + static_cast<size_t>(sv) * nmw, roi_out);
  }

  void prefill_ring_from_state(size_t s) {
    const CompiledSubnet &sn = net_.subnets[s];
    const size_t n_hc = sn.hist_cvars.size();
    if (n_hc == 0u) return;
    SubnetWork &sw = subnets_[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t hist_node_modes =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const bool pool_roi = (sn.hist_space == SpaceKind::RoiPooled);
    if (pool_roi) {
      roi_tmp_buf_.resize(hist_node_modes * static_cast<size_t>(W));
    }
    const float *x = sw.x.data();
    float *ring = sw.ring.data();
    const uint32_t h_cap = pre_.eff_H_cap.empty() ? sn.H_cap : pre_.eff_H_cap[s];
    for (size_t c = 0; c < n_hc; ++c) {
      const int sv = sn.hist_cvars[c];
      const float *src = nullptr;
      if (pool_roi) {
        pool_svar_to_roi_w(s, x, sv, roi_tmp_buf_.data());
        src = roi_tmp_buf_.data();
      } else {
        src = x + static_cast<size_t>(sv) * node_modes * static_cast<size_t>(W);
      }
      for (size_t nm = 0; nm < hist_node_modes; ++nm) {
        const float *src_v = src + nm * static_cast<size_t>(W);
        float *dst_base =
            ring + (c * hist_node_modes + nm) * static_cast<size_t>(h_cap) *
                       static_cast<size_t>(W);
        for (uint32_t slot = 0; slot < h_cap; ++slot) {
          float *dst = dst_base + static_cast<size_t>(slot) * static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) dst[l] = src_v[l];
        }
      }
    }
  }

  void push_state_to_ring(size_t s, uint32_t slot) {
    const CompiledSubnet &sn = net_.subnets[s];
    const size_t n_hc = sn.hist_cvars.size();
    if (n_hc == 0u) return;
    SubnetWork &sw = subnets_[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t hist_node_modes =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const bool pool_roi = (sn.hist_space == SpaceKind::RoiPooled);
    if (pool_roi) {
      roi_tmp_buf_.resize(hist_node_modes * static_cast<size_t>(W));
    }
    const uint32_t h_cap = pre_.eff_H_cap.empty() ? sn.H_cap : pre_.eff_H_cap[s];
    const float *x = sw.x.data();
    float *ring = sw.ring.data();
    for (size_t c = 0; c < n_hc; ++c) {
      const int sv = sn.hist_cvars[c];
      const float *src = nullptr;
      if (pool_roi) {
        pool_svar_to_roi_w(s, x, sv, roi_tmp_buf_.data());
        src = roi_tmp_buf_.data();
      } else {
        src = x + static_cast<size_t>(sv) * node_modes * static_cast<size_t>(W);
      }
      for (size_t nm = 0; nm < hist_node_modes; ++nm) {
        const float *src_v = src + nm * static_cast<size_t>(W);
        float *dst = ring + ((c * hist_node_modes + nm) *
                                 static_cast<size_t>(h_cap) +
                             static_cast<size_t>(slot)) *
                                static_cast<size_t>(W);
#pragma omp simd
        for (int l = 0; l < W; ++l) dst[l] = src_v[l];
      }
    }
  }

  void generate_subnet_noise(size_t s, const float *x_cur,
                             uint64_t subnet_local_step,
                             float *out_override = nullptr) {
    const CompiledSubnet &sn = net_.subnets[s];
    SubnetWork &sw = subnets_[s];
    if (!sw.noise_active) return;

    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    float *out = (out_override != nullptr) ? out_override : sw.noise_buf.data();
    const bool coloured = (sn.noise.ntau > 0.0);
    const bool is_mul = (sn.noise.kind == NoiseKind::Multiplicative);
    const bool use_mt = (sw.eff_rng_kind == RngKind::NumPyMT19937);

    // Pure float32 fast path for white additive Philox4x32 noise (no per-lane nsig override).
    if (!coloured && !is_mul && !use_mt && !sw.has_nsig_ov &&
        sn.all_svars_integrated) {
      const uint32_t c0 = static_cast<uint32_t>(subnet_local_step & 0xFFFFFFFFull);
      const uint32_t c1 = static_cast<uint32_t>(subnet_local_step >> 32);
      const uint32_t c3 = static_cast<uint32_t>(s);
      const size_t total_elems = static_cast<size_t>(sn.n_svar) * node_modes;
      const size_t n_full = total_elems >> 2;
      const size_t n_tail = total_elems & 3u;
      const size_t n_blocks = n_full + (n_tail > 0u ? 1u : 0u);
      if (sw.group_shared_philox) {
        const uint64_t k = tvb::philox4x32_sweep_key(sw.lane_seed[0], 0u);
        const std::array<uint32_t, 2> key = {
            static_cast<uint32_t>(k & 0xFFFFFFFFull),
            static_cast<uint32_t>(k >> 32)};
        for (size_t blk = 0; blk < n_blocks; ++blk) {
          const auto quad = tvb::philox4x32_normals(
              {c0, c1, static_cast<uint32_t>(blk), c3}, key);
          const size_t base_e = blk << 2;
          const size_t n_q = (blk < n_full) ? 4u : n_tail;
          for (size_t q = 0; q < n_q; ++q) {
            const float gw = sw.noise_g_white_f32[base_e + q];
            float *dst = out + (base_e + q) * static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              dst[l] = gw * sw.noise_scale[static_cast<size_t>(l)] * quad[q];
            }
          }
        }
      } else {
        std::array<std::array<uint32_t, 2>, W> keys{};
        for (int l = 0; l < W; ++l) {
          const uint64_t k = tvb::philox4x32_sweep_key(
              sw.lane_seed[static_cast<size_t>(l)],
              sw.lane_sweep_idx[static_cast<size_t>(l)]);
          keys[static_cast<size_t>(l)] = {
              static_cast<uint32_t>(k & 0xFFFFFFFFull),
              static_cast<uint32_t>(k >> 32)};
        }
        for (size_t blk = 0; blk < n_blocks; ++blk) {
          const std::array<uint32_t, 4> ctr = {
              c0, c1, static_cast<uint32_t>(blk), c3};
          std::array<std::array<float, 4>, W> quads{};
          for (int l = 0; l < W; ++l) {
            quads[static_cast<size_t>(l)] =
                tvb::philox4x32_normals(ctr, keys[static_cast<size_t>(l)]);
          }
          const size_t base_e = blk << 2;
          const size_t n_q = (blk < n_full) ? 4u : n_tail;
          for (size_t q = 0; q < n_q; ++q) {
            const float gw = sw.noise_g_white_f32[base_e + q];
            float *dst = out + (base_e + q) * static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              dst[l] = gw * sw.noise_scale[static_cast<size_t>(l)] *
                       quads[static_cast<size_t>(l)][q];
            }
          }
        }
      }
      return;
    }

    std::array<std::array<float, 4>, W> philox_quads{};
    std::array<float, 4> shared_quad{};
    size_t elem_idx = 0u;

    for (int sv = 0; sv < sn.n_svar; ++sv) {
      const size_t sv_base = static_cast<size_t>(sv) * node_modes;
      if (sn.state_variable_mask[static_cast<size_t>(sv)] == 0u) {
        std::fill_n(out + sv_base * static_cast<size_t>(W),
                    node_modes * static_cast<size_t>(W), 0.0f);
        continue;
      }
      for (int node = 0; node < sn.n_nodes; ++node) {
        for (int mode = 0; mode < sn.n_modes; ++mode) {
          const size_t flat_idx =
              sv_base +
              static_cast<size_t>(node) * static_cast<size_t>(sn.n_modes) +
              static_cast<size_t>(mode);
          const double g_base_scalar =
              sw.has_nsig_ov ? 0.0 : sw.noise_g_base[flat_idx];
          const double *g_base_lane =
              sw.has_nsig_ov
                  ? (sw.g_base_w.data() + flat_idx * static_cast<size_t>(W))
                  : nullptr;

          if (!use_mt && (elem_idx & 3u) == 0u) {
            const uint32_t qidx = static_cast<uint32_t>(elem_idx >> 2);
            if (sw.group_shared_philox) {
              shared_quad = tvb::philox4x32_subnet_normals(
                  sw.lane_seed[0], 0u, static_cast<uint32_t>(s),
                  subnet_local_step, qidx);
            } else {
              for (int l = 0; l < W; ++l) {
                philox_quads[static_cast<size_t>(l)] =
                    tvb::philox4x32_subnet_normals(
                        sw.lane_seed[static_cast<size_t>(l)],
                        sw.lane_sweep_idx[static_cast<size_t>(l)],
                        static_cast<uint32_t>(s), subnet_local_step, qidx);
              }
            }
          }

          float *dst = out + flat_idx * static_cast<size_t>(W);
          const float *xw = x_cur + flat_idx * static_cast<size_t>(W);
          double *eta_p =
              coloured ? (sw.ou_eta.data() + elem_idx * static_cast<size_t>(W))
                       : nullptr;

          for (int l = 0; l < W; ++l) {
            double z = 0.0;
            if (use_mt) {
              z = sw.mt_lanes[static_cast<size_t>(l)].next_gauss();
            } else if (sw.group_shared_philox) {
              z = static_cast<double>(shared_quad[elem_idx & 3u]);
            } else {
              z = static_cast<double>(
                  philox_quads[static_cast<size_t>(l)][elem_idx & 3u]);
            }

            double dw = 0.0;
            if (coloured) {
              const double eta = eta_p[l] * sw.E + sw.sqrt_1_E2 * z;
              eta_p[l] = eta;
              dw = sw.dt_sqrt_lambda * eta;
            } else {
              dw = sw.sqrt_dt * z;
            }

            double g =
                (g_base_lane != nullptr ? g_base_lane[l] : g_base_scalar) *
                static_cast<double>(sw.noise_scale[static_cast<size_t>(l)]);
            if (is_mul) {
              g *= eval_equation(sn.noise.mul_equation,
                                 static_cast<double>(xw[l]));
            }
            dst[l] = static_cast<float>(g * dw);
          }
          ++elem_idx;
        }
      }
    }
  }

  void eval_local_coupling_w(size_t s, const float *x_in) {
    const CompiledSubnet &sn = net_.subnets[s];
    SubnetWork &sw = subnets_[s];
    const int n_nodes = sn.n_nodes;
    const int n_modes = sn.n_modes;
    const size_t node_modes =
        static_cast<size_t>(n_nodes) * static_cast<size_t>(n_modes);
    const size_t nmw = node_modes * static_cast<size_t>(W);
    const size_t n_lc = sn.lc_sources.size();
    std::fill(sw.lc_val_buf.begin(), sw.lc_val_buf.end(), 0.0f);

    for (size_t ch = 0; ch < n_lc; ++ch) {
      const LocalSourceTerm &term = sn.lc_sources[ch];
      if (term.kind == LocalSourceKind::StateVar) {
        const float *src_a = x_in + static_cast<size_t>(term.svar_a) * nmw;
        std::copy(src_a, src_a + nmw, sw.lc_src_buf.begin());
      } else if (term.kind == LocalSourceKind::StateDiff) {
        const float *src_a = x_in + static_cast<size_t>(term.svar_a) * nmw;
        const float *src_b = x_in + static_cast<size_t>(term.svar_b) * nmw;
#pragma omp simd
        for (size_t k = 0; k < nmw; ++k) {
          sw.lc_src_buf[k] = src_a[k] - src_b[k];
        }
      } else if (term.kind == LocalSourceKind::LarterBreakspearQV) {
        const float *src_v = x_in + static_cast<size_t>(term.svar_a) * nmw;
        for (int v = 0; v < n_nodes; ++v) {
          const float *pk = sw.p.data() + static_cast<size_t>(v) *
                                              static_cast<size_t>(sn.n_parm) *
                                              static_cast<size_t>(W);
          for (int m = 0; m < n_modes; ++m) {
            const size_t off = (static_cast<size_t>(v) *
                                    static_cast<size_t>(n_modes) +
                                static_cast<size_t>(m)) *
                               static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) {
              const double VT = static_cast<double>(pk[25 * W + l]);
              const double d_V = static_cast<double>(pk[26 * W + l]);
              const double QV_max = static_cast<double>(pk[29 * W + l]);
              const double V = static_cast<double>(src_v[off + static_cast<size_t>(l)]);
              sw.lc_src_buf[off + static_cast<size_t>(l)] = static_cast<float>(
                  0.5 * QV_max * (1.0 + std::tanh((V - VT) / d_V)));
            }
          }
        }
      }

      float *dst_ch = sw.lc_val_buf.data() + ch * nmw;
      for (int v = 0; v < n_nodes; ++v) {
        const int i0 = sn.lc_indptr[static_cast<size_t>(v)];
        const int i1 = sn.lc_indptr[static_cast<size_t>(v + 1)];
        for (int m = 0; m < n_modes; ++m) {
          double acc[W];
          for (int l = 0; l < W; ++l) acc[l] = 0.0;
          for (int nz = i0; nz < i1; ++nz) {
            const int col = sn.lc_indices[static_cast<size_t>(nz)];
            const double w = static_cast<double>(sn.lc_weights[static_cast<size_t>(nz)]);
            const float *src_c =
                sw.lc_src_buf.data() +
                (static_cast<size_t>(col) * static_cast<size_t>(n_modes) +
                 static_cast<size_t>(m)) *
                    static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) {
              acc[l] += w * static_cast<double>(src_c[l]);
            }
          }
          float *dst_v =
              dst_ch + (static_cast<size_t>(v) * static_cast<size_t>(n_modes) +
                        static_cast<size_t>(m)) *
                           static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) dst_v[l] = static_cast<float>(acc[l]);
        }
      }
    }
  }

  void eval_dfun(size_t s, float *dx_out, const float *x_in) {
    const CompiledSubnet &sn = net_.subnets[s];
    SubnetWork &sw = subnets_[s];
    if (sn.has_local_coupling) {
      eval_local_coupling_w(s, x_in);
    }
    const float *derived =
        (pre_.subnet_has_derived[s] != 0u) ? sw.derived.data() : nullptr;
    const float *lc = sn.has_local_coupling ? sw.lc_val_buf.data() : nullptr;
    const int n_lc = sn.has_local_coupling ? sn.n_lc_channels : 0;
    const float *p_ptr = sw.p.empty() ? nullptr : sw.p.data();
    const float *c_ptr = sw.c.empty() ? nullptr : sw.c.data();
    if (sn.has_neural_ode) {
      tvb::eval_neural_ode_dfun_with_isa<W>(
          exec_isa_, &sn.neural_ode.desc, sn.neural_ode.weights.data(),
          sn.n_nodes, sn.n_modes, x_in, c_ptr, p_ptr, lc, dx_out);
      return;
    }
    if (sn.custom_kernel != nullptr && sn.custom_kernel->fn != nullptr) {
      const tvb::tvb_generic_fn_t fn = sn.custom_kernel->fn;
      for (int j = 0; j < sn.n_nodes; ++j) {
        for (int m = 0; m < sn.n_modes; ++m) {
          if (!fn(sn.model_id, dx_out, x_in, j, m, sn.n_nodes, sn.n_modes,
                  c_ptr, p_ptr, sn.n_parm, W)) {
            throw std::runtime_error(
                "SweepWorkerState::eval_dfun: custom kernel rejected model_id " +
                std::to_string(sn.model_id));
          }
        }
      }
      return;
    }
    const int handled = tvb::eval_dfun_with_isa<W>(
        exec_isa_, sn.model_id, sn.n_nodes, sn.n_modes, sn.n_parm, sn.n_svar,
        sn.n_cvar, x_in, c_ptr, p_ptr, derived, lc, n_lc, dx_out);
    if (handled == 0) {
      throw std::runtime_error(
          "SweepWorkerState::eval_dfun: unknown model_id " +
          std::to_string(sn.model_id));
    }
  }

  void apply_constraints(size_t s, float *target) const {
    const CompiledSubnet &sn = net_.subnets[s];
    if (sn.custom_kernel == nullptr) {
      tvb::clamp_dispatch<W>(sn.model_id, target, 0, sn.n_nodes, sn.n_modes);
    }
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t stride = node_modes * static_cast<size_t>(W);
    if (sn.sv_lo.size() == static_cast<size_t>(sn.n_svar) &&
        sn.sv_hi.size() == static_cast<size_t>(sn.n_svar)) {
      for (int sv = 0; sv < sn.n_svar; ++sv) {
        const float lo = sn.sv_lo[static_cast<size_t>(sv)];
        const float hi = sn.sv_hi[static_cast<size_t>(sv)];
        const bool has_lo = std::isfinite(lo);
        const bool has_hi = std::isfinite(hi);
        if (!has_lo && !has_hi) continue;
        float *base = target + static_cast<size_t>(sv) * stride;
        for (size_t k = 0; k < stride; ++k) {
          float v = base[k];
          if (has_lo && v < lo) v = lo;
          if (has_hi && v > hi) v = hi;
          base[k] = v;
        }
      }
    }
    if (!sn.clamp_idx.empty()) {
      for (size_t ci = 0; ci < sn.clamp_idx.size(); ++ci) {
        const int sv = sn.clamp_idx[ci];
        float *dst_sv = target + static_cast<size_t>(sv) * stride;
        const float *src_cv = sn.clamp_val.data() + ci * node_modes;
        for (size_t nm = 0; nm < node_modes; ++nm) {
          const float v = src_cv[nm];
          float *dst = dst_sv + nm * static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) dst[l] = v;
        }
      }
    }
  }

  static bool eval_stim_amp(const CompiledStim &st, uint64_t idx,
                            float &amp_out) {
    if (st.use_analytic_temporal) {
      const double t_eval = st.stim_t0 + static_cast<double>(idx) * st.stim_dt;
      amp_out = static_cast<float>(eval_equation(st.temporal_eq, t_eval));
      return amp_out != 0.0f;
    }
    if (idx < st.discrete_step_offset) return false;
    const uint64_t rel_idx = idx - st.discrete_step_offset;
    if (rel_idx >= st.discrete_temporal.size()) return false;
    amp_out = st.discrete_temporal[static_cast<size_t>(rel_idx)];
    return amp_out != 0.0f;
  }

  void apply_coupling_stimuli(size_t s, uint64_t t_abs_cur,
                              uint64_t stim_step_cur) {
    const CompiledSubnet &sn = net_.subnets[s];
    if (sn.stimuli.empty()) return;
    SubnetWork &sw = subnets_[s];
    float *c_dst = sw.c.data();
    const size_t nmw = static_cast<size_t>(sn.n_nodes) *
                       static_cast<size_t>(sn.n_modes) * static_cast<size_t>(W);
    for (size_t st_i = 0; st_i < sn.stimuli.size(); ++st_i) {
      const CompiledStim &st = sn.stimuli[st_i];
      if (st.target != StimTarget::CouplingSlot) continue;
      const uint64_t idx =
          (st.continuous_time ? t_abs_cur : stim_step_cur) + 1u;
      float amp = 0.0f;
      if (!eval_stim_amp(st, idx, amp)) continue;
      const float *sc =
          sw.stim_scale.data() + st_i * static_cast<size_t>(W);
      for (int cv : st.target_indices) {
        float *cv_base = c_dst + static_cast<size_t>(cv) * nmw;
        for (int j = 0; j < sn.n_nodes; ++j) {
          const float add = st.spatial_weights[static_cast<size_t>(j)] * amp;
          for (int m = 0; m < sn.n_modes; ++m) {
            float *dst = cv_base +
                         (static_cast<size_t>(j) * static_cast<size_t>(sn.n_modes) +
                          static_cast<size_t>(m)) *
                             static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) dst[l] += add * sc[l];
          }
        }
      }
    }
  }

  bool compute_state_deriv_stimuli(size_t s, uint64_t subnet_abs_step_0based,
                                   uint64_t stim_step_cur) {
    const CompiledSubnet &sn = net_.subnets[s];
    if (sn.stimuli.empty()) return false;
    SubnetWork &sw = subnets_[s];
    bool has_any = false;
    const size_t nmw = static_cast<size_t>(sn.n_nodes) *
                       static_cast<size_t>(sn.n_modes) * static_cast<size_t>(W);
    for (size_t st_i = 0; st_i < sn.stimuli.size(); ++st_i) {
      const CompiledStim &st = sn.stimuli[st_i];
      if (st.target != StimTarget::StateDerivative) continue;
      const uint64_t idx =
          st.continuous_time ? subnet_abs_step_0based : stim_step_cur;
      float amp = 0.0f;
      if (!eval_stim_amp(st, idx, amp)) continue;
      if (!has_any) {
        std::fill(sw.stim_dx.begin(), sw.stim_dx.end(), 0.0f);
        has_any = true;
      }
      const float *sc =
          sw.stim_scale.data() + st_i * static_cast<size_t>(W);
      for (int sv : st.target_indices) {
        float *sv_base = sw.stim_dx.data() + static_cast<size_t>(sv) * nmw;
        for (int j = 0; j < sn.n_nodes; ++j) {
          const float add = st.spatial_weights[static_cast<size_t>(j)] * amp;
          for (int m = 0; m < sn.n_modes; ++m) {
            float *dst = sv_base +
                         (static_cast<size_t>(j) * static_cast<size_t>(sn.n_modes) +
                          static_cast<size_t>(m)) *
                             static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) dst[l] += add * sc[l];
          }
        }
      }
    }
    return has_any;
  }

  bool monitors_need_state_at_next_tick(uint64_t t_abs_cur) const {
    if (plan_.monitors.empty()) return false;
    const uint64_t t1 = t_abs_cur + 1u;
    for (size_t mi = 0; mi < plan_.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan_.monitors[mi];
      if (cm.cadence_K > 1u &&
          (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
        continue;
      }
      if (const auto *pm0 = std::get_if<PointMon>(&mon_engines_[mi][0])) {
        if (cm.istep > 1 &&
            ((pm0->m_step + 1u) % static_cast<uint64_t>(cm.istep)) != 0u) {
          continue;
        }
      }
      return true;
    }
    return false;
  }

  void run_subnet_heun_fused(size_t s, int n_sub, bool store_mid_xi) {
    const CompiledSubnet &sn = net_.subnets[s];
    SubnetWork &sw = subnets_[s];
    const uint32_t h_cap =
        pre_.eff_H_cap.empty() ? sn.H_cap : pre_.eff_H_cap[s];
    const uint32_t ring_slot0 = static_cast<uint32_t>(
        sw.subnet_step & static_cast<uint64_t>(h_cap - 1u));
    const float *nz0 = nullptr;
    const float *nz1 = nullptr;
    if (sw.noise_active) {
      generate_subnet_noise(s, nullptr, sw.subnet_step + 1u,
                            sw.noise_buf.data());
      nz0 = sw.noise_buf.data();
      if (n_sub == 2) {
        generate_subnet_noise(s, nullptr, sw.subnet_step + 2u, sw.dxi.data());
        nz1 = sw.dxi.data();
      }
    }
    const float *sv_lo = sn.sv_lo.size() == static_cast<size_t>(sn.n_svar)
                             ? sn.sv_lo.data()
                             : nullptr;
    const float *sv_hi = sn.sv_hi.size() == static_cast<size_t>(sn.n_svar)
                             ? sn.sv_hi.data()
                             : nullptr;
    const int n_clamp = static_cast<int>(sn.clamp_idx.size());
    const int *clamp_idx = n_clamp > 0 ? sn.clamp_idx.data() : nullptr;
    const float *clamp_val = n_clamp > 0 ? sn.clamp_val.data() : nullptr;
    const int n_hc = static_cast<int>(sn.hist_cvars.size());
    const int *hist_cvars = n_hc > 0 ? sn.hist_cvars.data() : nullptr;
    float *ring_ptr = sw.ring.empty() ? nullptr : sw.ring.data();
    const float *c0_ptr = sw.c.empty() ? nullptr : sw.c.data();
    const float *c1_ptr =
        (n_sub == 2 && !sw.c2.empty()) ? sw.c2.data() : c0_ptr;
    const float *p_ptr = sw.p.empty() ? nullptr : sw.p.data();

    const int ok = tvb::eval_heun_fused_with_isa<W>(
        exec_isa_, sn.model_id, sn.n_nodes, sn.n_parm, sn.n_svar, sn.n_cvar,
        sn.dt_f32, n_sub, h_cap, ring_slot0, n_hc, hist_cvars,
        store_mid_xi ? 1 : 0, sv_lo, sv_hi, n_clamp, clamp_idx, clamp_val,
        sw.x.data(), sw.xi.data(), c0_ptr, c1_ptr, p_ptr, nz0, nz1, ring_ptr,
        lane_nonfinite_.data());
    if (ok == 0) {
      throw std::runtime_error(
          "SweepWorkerState::run_subnet_heun_fused: unsupported model_id " +
          std::to_string(sn.model_id));
    }
    sw.subnet_step += static_cast<uint64_t>(n_sub);
  }

  void apply_projection_2step(size_t pi, uint64_t t_abs_cur) {
    const CompiledProjection &p = net_.projections[pi];
    const ProjWork &pw = projs_[pi];
    const size_t src_i = static_cast<size_t>(p.src_subnet);
    const size_t tgt_i = static_cast<size_t>(p.tgt_subnet);
    const CompiledSubnet &src = net_.subnets[src_i];
    const CompiledSubnet &tgt = net_.subnets[tgt_i];
    const SubnetWork &src_w = subnets_[src_i];
    SubnetWork &tgt_w = subnets_[tgt_i];

    const float *src_ring = src_w.ring.data();
    float *tgt_c0 = tgt_w.c.data();
    float *tgt_c1 = tgt_w.c2.data();

    const uint32_t src_H_cap =
        pre_.eff_H_cap.empty() ? src.H_cap : pre_.eff_H_cap[src_i];
    const uint64_t Hm1 = static_cast<uint64_t>(src_H_cap - 1u);
    const uint32_t Hm1_u32 = src_H_cap - 1u;
    const uint64_t t0_base = t_abs_cur - 1u;

    const int n_rows = p.n_csr_rows;
    const int n_src_ring = src.hist_n_nodes;
    const int nn_tgt = tgt.n_nodes;
    const int nms = src.n_modes;
    const int nmt = tgt.n_modes;
    const bool roi_rows = (p.csr_row_space == SpaceKind::RoiPooled);
    const int cfun_id = static_cast<int>(p.coupling_kind);
    const float *cfp = pw.cfp.data();

    for (const CompiledChannel &ch : p.channels) {
      const size_t out_off = static_cast<size_t>(ch.tgt_cvar) *
                             static_cast<size_t>(nn_tgt) *
                             static_cast<size_t>(nmt) * static_cast<size_t>(W);
      float *out0 = tgt_c0 + out_off;
      float *out1 = tgt_c1 + out_off;
      const size_t n_scv = ch.src_cvars.size();

      if (nms == 1 && nmt == 1 && n_scv == 1u) {
        const float *sbuf =
            src_ring + static_cast<size_t>(ch.hist_cvar_slots[0]) *
                           static_cast<size_t>(n_src_ring) *
                           static_cast<size_t>(src_H_cap) *
                           static_cast<size_t>(W);
        float ts_scale[W];
        const float common_ts = ch.target_scale * p.mode_map[0];
        for (int l = 0; l < W; ++l) {
          ts_scale[l] = pw.scale[static_cast<size_t>(l)] * common_ts;
        }
        if (roi_rows) {
          roi_c_buf_.resize(static_cast<size_t>(n_rows) *
                            static_cast<size_t>(W));
          roi_c2_buf_.resize(static_cast<size_t>(n_rows) *
                             static_cast<size_t>(W));
        }
        for (int j = 0; j < n_rows; ++j) {
          float cx0[W];
          float cx1[W];
          for (int l = 0; l < W; ++l) {
            cx0[l] = 0.0f;
            cx1[l] = 0.0f;
          }
          const int i0 = p.indptr[static_cast<size_t>(j)];
          const int i1 = p.indptr[static_cast<size_t>(j + 1)];
          for (int nz = i0; nz < i1; ++nz) {
            const uint64_t d =
                static_cast<uint64_t>(p.idelays[static_cast<size_t>(nz)]);
            const uint32_t slot0 = static_cast<uint32_t>((t0_base - d) & Hm1);
            const uint32_t slot1 = (slot0 + 1u) & Hm1_u32;
            const int src_node = p.indices[static_cast<size_t>(nz)];
            const float wgt = p.weights[static_cast<size_t>(nz)];
            const float *src_base = sbuf + static_cast<size_t>(src_node) *
                                               static_cast<size_t>(src_H_cap) *
                                               static_cast<size_t>(W);
            const float *b0 =
                src_base + static_cast<size_t>(slot0) * static_cast<size_t>(W);
            const float *b1 =
                src_base + static_cast<size_t>(slot1) * static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              cx0[l] += wgt * b0[l];
              cx1[l] += wgt * b1[l];
            }
          }
          tvb::cfun_post<W>(cfun_id, cx0, cfp);
          tvb::cfun_post<W>(cfun_id, cx1, cfp);
          if (roi_rows) {
            float *dst0 = roi_c_buf_.data() +
                          static_cast<size_t>(j) * static_cast<size_t>(W);
            float *dst1 = roi_c2_buf_.data() +
                          static_cast<size_t>(j) * static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              dst0[l] = ts_scale[l] * cx0[l];
              dst1[l] = ts_scale[l] * cx1[l];
            }
          } else {
            float *dst0 =
                out0 + static_cast<size_t>(j) * static_cast<size_t>(W);
            float *dst1 =
                out1 + static_cast<size_t>(j) * static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              dst0[l] += ts_scale[l] * cx0[l];
              dst1[l] += ts_scale[l] * cx1[l];
            }
          }
        }
        if (roi_rows) {
          for (int v = 0; v < nn_tgt; ++v) {
            const int r = tgt.region_mapping[static_cast<size_t>(v)];
            const float *src_r0 =
                roi_c_buf_.data() +
                static_cast<size_t>(r) * static_cast<size_t>(W);
            const float *src_r1 =
                roi_c2_buf_.data() +
                static_cast<size_t>(r) * static_cast<size_t>(W);
            float *dst_v0 =
                out0 + static_cast<size_t>(v) * static_cast<size_t>(W);
            float *dst_v1 =
                out1 + static_cast<size_t>(v) * static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              dst_v0[l] += src_r0[l];
              dst_v1[l] += src_r1[l];
            }
          }
        }
        continue;
      }

      // General !has_pre 2-step path (multi-mode or multi-cvar)
      const size_t nms_w = static_cast<size_t>(nms) * static_cast<size_t>(W);
      if (cx_buf_.size() < nms_w) cx_buf_.resize(nms_w);
      if (cx1_buf_.size() < nms_w) cx1_buf_.resize(nms_w);
      if (roi_rows) {
        const size_t rc_sz = static_cast<size_t>(n_rows) *
                             static_cast<size_t>(nmt) * static_cast<size_t>(W);
        roi_c_buf_.resize(rc_sz);
        roi_c2_buf_.resize(rc_sz);
      }

      for (int j = 0; j < n_rows; ++j) {
        std::fill_n(cx_buf_.data(), nms_w, 0.0f);
        std::fill_n(cx1_buf_.data(), nms_w, 0.0f);
        const int i0 = p.indptr[static_cast<size_t>(j)];
        const int i1 = p.indptr[static_cast<size_t>(j + 1)];
        for (int nz = i0; nz < i1; ++nz) {
          const uint64_t d =
              static_cast<uint64_t>(p.idelays[static_cast<size_t>(nz)]);
          const uint32_t slot0 = static_cast<uint32_t>((t0_base - d) & Hm1);
          const uint32_t slot1 = (slot0 + 1u) & Hm1_u32;
          const int src_node = p.indices[static_cast<size_t>(nz)];
          const float wgt = p.weights[static_cast<size_t>(nz)];
          for (int m = 0; m < nms; ++m) {
            float *cx0_m =
                cx_buf_.data() + static_cast<size_t>(m) * static_cast<size_t>(W);
            float *cx1_m =
                cx1_buf_.data() + static_cast<size_t>(m) * static_cast<size_t>(W);
            for (size_t cv = 0; cv < n_scv; ++cv) {
              const size_t hslot =
                  static_cast<size_t>(ch.hist_cvar_slots[cv]);
              const size_t base =
                  ((hslot * static_cast<size_t>(n_src_ring) +
                    static_cast<size_t>(src_node)) *
                       static_cast<size_t>(nms) +
                   static_cast<size_t>(m)) *
                  static_cast<size_t>(src_H_cap);
              const float *b0 =
                  src_ring +
                  (base + static_cast<size_t>(slot0)) * static_cast<size_t>(W);
              const float *b1 =
                  src_ring +
                  (base + static_cast<size_t>(slot1)) * static_cast<size_t>(W);
#pragma omp simd
              for (int l = 0; l < W; ++l) {
                cx0_m[l] += wgt * b0[l];
                cx1_m[l] += wgt * b1[l];
              }
            }
          }
        }

        for (int m = 0; m < nms; ++m) {
          tvb::cfun_post<W>(
              cfun_id,
              cx_buf_.data() + static_cast<size_t>(m) * static_cast<size_t>(W),
              cfp);
          tvb::cfun_post<W>(
              cfun_id,
              cx1_buf_.data() + static_cast<size_t>(m) * static_cast<size_t>(W),
              cfp);
        }

        for (int mt = 0; mt < nmt; ++mt) {
          float acc0[W], acc1[W];
          for (int l = 0; l < W; ++l) {
            acc0[l] = 0.0f;
            acc1[l] = 0.0f;
          }
          for (int m = 0; m < nms; ++m) {
            const float mm =
                p.mode_map[static_cast<size_t>(m) * static_cast<size_t>(nmt) +
                           static_cast<size_t>(mt)];
            const float *cx0_m =
                cx_buf_.data() + static_cast<size_t>(m) * static_cast<size_t>(W);
            const float *cx1_m =
                cx1_buf_.data() + static_cast<size_t>(m) * static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              acc0[l] += cx0_m[l] * mm;
              acc1[l] += cx1_m[l] * mm;
            }
          }
          const size_t el_off =
              (static_cast<size_t>(j) * static_cast<size_t>(nmt) +
               static_cast<size_t>(mt)) *
              static_cast<size_t>(W);
          if (roi_rows) {
            float *dst0 = roi_c_buf_.data() + el_off;
            float *dst1 = roi_c2_buf_.data() + el_off;
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              const float sc = pw.scale[static_cast<size_t>(l)] * ch.target_scale;
              dst0[l] = sc * acc0[l];
              dst1[l] = sc * acc1[l];
            }
          } else {
            float *dst0 = out0 + el_off;
            float *dst1 = out1 + el_off;
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              const float sc = pw.scale[static_cast<size_t>(l)] * ch.target_scale;
              dst0[l] += sc * acc0[l];
              dst1[l] += sc * acc1[l];
            }
          }
        }
      }

      if (roi_rows) {
        const size_t nmtw = static_cast<size_t>(nmt) * static_cast<size_t>(W);
        for (int v = 0; v < nn_tgt; ++v) {
          const int r = tgt.region_mapping[static_cast<size_t>(v)];
          const float *src_r0 = roi_c_buf_.data() + static_cast<size_t>(r) * nmtw;
          const float *src_r1 = roi_c2_buf_.data() + static_cast<size_t>(r) * nmtw;
          float *dst_v0 = out0 + static_cast<size_t>(v) * nmtw;
          float *dst_v1 = out1 + static_cast<size_t>(v) * nmtw;
#pragma omp simd
          for (size_t k = 0; k < nmtw; ++k) {
            dst_v0[k] += src_r0[k];
            dst_v1[k] += src_r1[k];
          }
        }
      }
    }
  }

  void apply_projection(size_t pi, uint64_t t_abs_cur, bool stage2,
                        bool write_post_c = false) {
    const CompiledProjection &p = net_.projections[pi];
    const ProjWork &pw = projs_[pi];
    const size_t src_i = static_cast<size_t>(p.src_subnet);
    const size_t tgt_i = static_cast<size_t>(p.tgt_subnet);
    const CompiledSubnet &src = net_.subnets[src_i];
    const CompiledSubnet &tgt = net_.subnets[tgt_i];
    const SubnetWork &src_w = subnets_[src_i];
    SubnetWork &tgt_w = subnets_[tgt_i];

    const float *src_ring = src_w.ring.data();
    const float *src_xi = src_w.xi.data();
    const float *tgt_x = stage2 ? tgt_w.xi.data() : tgt_w.x.data();
    float *tgt_c = write_post_c ? tgt_w.post_c.data() : tgt_w.c.data();

    const uint32_t src_H_cap =
        pre_.eff_H_cap.empty() ? src.H_cap : pre_.eff_H_cap[src_i];
    const uint64_t Hm1 = static_cast<uint64_t>(src_H_cap - 1u);
    const uint32_t Ksrc = src.K;
    const bool interp = (!stage2) && (Ksrc > 1u) && (!p.is_intra);
    const bool has_delay_interp =
        (p.delay_interp != DelayInterp::Nearest && !p.lengths.empty() &&
         src.dt > 0.0);
    const uint64_t t1 = t_abs_cur + 1u;

    const int n_rows = p.n_csr_rows;
    const int n_src_ring = src.hist_n_nodes;
    const int nn_tgt = tgt.n_nodes;
    const int nms = src.n_modes;
    const int nmt = tgt.n_modes;
    const bool roi_rows = (p.csr_row_space == SpaceKind::RoiPooled);
    const bool src_is_roi = (src.hist_space == SpaceKind::RoiPooled);
    const int cfun_id = static_cast<int>(p.coupling_kind);
    const float *cfp = pw.cfp.data();

    if (stage2 && src_is_roi && !src.hist_cvars.empty()) {
      const size_t roi_mw = static_cast<size_t>(n_src_ring) *
                            static_cast<size_t>(nms) * static_cast<size_t>(W);
      src_xi_roi_buf_.resize(src.hist_cvars.size() * roi_mw);
      for (size_t c = 0; c < src.hist_cvars.size(); ++c) {
        pool_svar_to_roi_w(src_i, src_xi, src.hist_cvars[c],
                           src_xi_roi_buf_.data() + c * roi_mw);
      }
    }

    auto read_src_w = [&](int src_node, int m, int raw_sv, int hslot,
                          uint32_t d, float *dst_w) {
      if (stage2) {
        if (d == 0u) {
          const float *ptr =
              src_is_roi
                  ? (src_xi_roi_buf_.data() +
                     ((static_cast<size_t>(hslot) *
                           static_cast<size_t>(n_src_ring) +
                       static_cast<size_t>(src_node)) *
                          static_cast<size_t>(nms) +
                      static_cast<size_t>(m)) *
                         static_cast<size_t>(W))
                  : (src_xi +
                     ((static_cast<size_t>(raw_sv) *
                           static_cast<size_t>(src.n_nodes) +
                       static_cast<size_t>(src_node)) *
                          static_cast<size_t>(nms) +
                      static_cast<size_t>(m)) *
                         static_cast<size_t>(W));
          for (int l = 0; l < W; ++l) dst_w[l] = ptr[l];
          return;
        }
        const uint32_t slot =
            static_cast<uint32_t>((t_abs_cur - static_cast<uint64_t>(d)) & Hm1);
        const float *ptr =
            src_ring + (((static_cast<size_t>(hslot) *
                              static_cast<size_t>(n_src_ring) +
                          static_cast<size_t>(src_node)) *
                             static_cast<size_t>(nms) +
                         static_cast<size_t>(m)) *
                            static_cast<size_t>(src_H_cap) +
                        static_cast<size_t>(slot)) *
                           static_cast<size_t>(W);
        for (int l = 0; l < W; ++l) dst_w[l] = ptr[l];
        return;
      }

      const size_t base =
          ((static_cast<size_t>(hslot) * static_cast<size_t>(n_src_ring) +
            static_cast<size_t>(src_node)) *
               static_cast<size_t>(nms) +
           static_cast<size_t>(m)) *
          static_cast<size_t>(src_H_cap);
      if (interp) {
        const uint64_t ii = (t1 - 1u) / Ksrc - static_cast<uint64_t>(d);
        const uint32_t s0 = static_cast<uint32_t>((ii - 1u) & Hm1);
        const uint32_t s1 = static_cast<uint32_t>(ii & Hm1);
        const float alpha = (d == 0u)
                                ? 0.0f
                                : static_cast<float>((t1 - 1u) % Ksrc) /
                                      static_cast<float>(Ksrc);
        const float *b0 =
            src_ring + (base + static_cast<size_t>(s0)) * static_cast<size_t>(W);
        const float *b1 =
            src_ring + (base + static_cast<size_t>(s1)) * static_cast<size_t>(W);
#pragma omp simd
        for (int l = 0; l < W; ++l) dst_w[l] = b0[l] + alpha * (b1[l] - b0[l]);
        return;
      }
      const uint64_t intra_base =
          (net_.profile == ScientificProfile::MosaicLegacy && Ksrc > 1u &&
           p.is_intra)
              ? (t1 / Ksrc - 2u)
              : ((t1 - 1u) / Ksrc - 1u);
      const uint32_t slot = static_cast<uint32_t>(
          (intra_base - static_cast<uint64_t>(d)) & Hm1);
      const float *ptr =
          src_ring + (base + static_cast<size_t>(slot)) * static_cast<size_t>(W);
      for (int l = 0; l < W; ++l) dst_w[l] = ptr[l];
    };

    auto read_src_edge_w = [&](int src_node, int m, int raw_sv, int hslot,
                               int nz, float *dst_w) {
      if (!has_delay_interp && !pw.has_cv_override) {
        const uint32_t d = static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)]);
        read_src_w(src_node, m, raw_sv, hslot, d, dst_w);
        return;
      }
      if (!has_delay_interp && pw.has_cv_override) {
        float tmp[W];
        const uint32_t *d_ptr = pw.idelays_w.data() +
                                static_cast<size_t>(nz) * static_cast<size_t>(W);
        for (int l = 0; l < W; ++l) {
          read_src_w(src_node, m, raw_sv, hslot, d_ptr[l], tmp);
          dst_w[l] = tmp[l];
        }
        return;
      }
      if (!pw.has_cv_override && p.cv <= 0.0f) {
        const uint32_t d = static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)]);
        read_src_w(src_node, m, raw_sv, hslot, d, dst_w);
        return;
      }
      // Linear / CubicHermite fractional delay interpolation per lane
      const double len = static_cast<double>(p.lengths[static_cast<size_t>(nz)]);
      const uint32_t d_fallback =
          (static_cast<size_t>(nz) < p.idelays.size())
              ? static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)])
              : 0u;
      for (int l = 0; l < W; ++l) {
        const double cv_l = static_cast<double>(pw.cv_w[static_cast<size_t>(l)]);
        if (cv_l <= 0.0) {
          float tap_w[W];
          read_src_w(src_node, m, raw_sv, hslot, d_fallback, tap_w);
          dst_w[l] = tap_w[l];
          continue;
        }
        const double tau = len / (cv_l * src.dt);
        const int64_t k0 = static_cast<int64_t>(std::floor(tau));
        const double a = tau - static_cast<double>(k0);
        auto sample_tap = [&](int64_t d_tap) -> float {
          const uint32_t dc = (d_tap > 0) ? static_cast<uint32_t>(d_tap) : 0u;
          float tap_w[W];
          read_src_w(src_node, m, raw_sv, hslot, dc, tap_w);
          return tap_w[l];
        };
        if (p.delay_interp == DelayInterp::Linear) {
          const float v0 = sample_tap(k0);
          const float v1 = sample_tap(k0 + 1);
          dst_w[l] = static_cast<float>((1.0 - a) * v0 + a * v1);
        } else {
          const float ym1 = sample_tap(k0 - 1);
          const float y0 = sample_tap(k0);
          const float y1 = sample_tap(k0 + 1);
          const float y2 = sample_tap(k0 + 2);
          const double a2 = a * a;
          const double a3 = a2 * a;
          const double wm1 = -0.5 * a + a2 - 0.5 * a3;
          const double w0 = 1.0 - 2.5 * a2 + 1.5 * a3;
          const double w1 = 0.5 * a + 2.0 * a2 - 1.5 * a3;
          const double w2 = -0.5 * a2 + 0.5 * a3;
          dst_w[l] = static_cast<float>(wm1 * ym1 + w0 * y0 + w1 * y1 + w2 * y2);
        }
      }
    };

    for (const CompiledChannel &ch : p.channels) {
      float *out = tgt_c + static_cast<size_t>(ch.tgt_cvar) *
                               static_cast<size_t>(nn_tgt) *
                               static_cast<size_t>(nmt) * static_cast<size_t>(W);
      const size_t n_scv = ch.src_cvars.size();

      // Exact two-output classic PreSigmoidal(dynamic=True), evaluated per lane.
      if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
        const int N = n_rows;
        float tmp0[W], tmp1[W];
        ps_theta_col_buf_.resize(static_cast<size_t>(N) *
                                 static_cast<size_t>(nms));
        ps_c0_buf_.resize(static_cast<size_t>(N) * static_cast<size_t>(nms));
        diag_ps_buf_.resize(static_cast<size_t>(N));

        for (int l = 0; l < W; ++l) {
          const double H = static_cast<double>(cfp[0 * W + l]);
          const double Q = static_cast<double>(cfp[1 * W + l]);
          const double G = static_cast<double>(cfp[2 * W + l]);
          const double P = static_cast<double>(cfp[3 * W + l]);
          const bool globalT = (cfp[5 * W + l] != 0.0f);

          if (globalT) {
            std::fill(ps_theta_col_buf_.begin(), ps_theta_col_buf_.end(), 0.0f);
            for (int j = 0; j < N; ++j) {
              const int i0 = p.indptr[static_cast<size_t>(j)];
              const int i1 = p.indptr[static_cast<size_t>(j + 1)];
              for (int nz = i0; nz < i1; ++nz) {
                if (p.indices[static_cast<size_t>(nz)] == 0) {
                  for (int m = 0; m < nms; ++m) {
                    read_src_edge_w(0, m, ch.src_cvars[1], ch.hist_cvar_slots[1],
                                    nz, tmp1);
                    ps_theta_col_buf_[static_cast<size_t>(j) *
                                          static_cast<size_t>(nms) +
                                      static_cast<size_t>(m)] = tmp1[l];
                  }
                  break;
                }
              }
            }
          }

          std::fill(ps_c0_buf_.begin(), ps_c0_buf_.end(), 0.0f);
          for (int k = 0; k < N; ++k) {
            if (globalT) {
              const double thr0 = static_cast<double>(
                  ps_theta_col_buf_[static_cast<size_t>(k) *
                                    static_cast<size_t>(nms)]);
              diag_ps_buf_[static_cast<size_t>(k)] =
                  static_cast<float>(H * (Q + std::tanh(G * (0.0 - thr0))));
            } else {
              diag_ps_buf_[static_cast<size_t>(k)] = static_cast<float>(H * Q);
            }
          }

          for (int i = 0; i < N; ++i) {
            const int i0 = p.indptr[static_cast<size_t>(i)];
            const int i1 = p.indptr[static_cast<size_t>(i + 1)];
            for (int nz = i0; nz < i1; ++nz) {
              const int j = p.indices[static_cast<size_t>(nz)];
              const float w = p.weights[static_cast<size_t>(nz)];
              for (int m = 0; m < nms; ++m) {
                read_src_edge_w(j, m, ch.src_cvars[0], ch.hist_cvar_slots[0],
                                nz, tmp0);
                const double x0 = static_cast<double>(tmp0[l]);
                double thr = 0.0;
                if (globalT) {
                  thr = static_cast<double>(
                      ps_theta_col_buf_[static_cast<size_t>(j) *
                                            static_cast<size_t>(nms) +
                                        static_cast<size_t>(m)]);
                } else {
                  read_src_edge_w(j, m, ch.src_cvars[1], ch.hist_cvar_slots[1],
                                  nz, tmp1);
                  thr = static_cast<double>(tmp1[l]);
                }
                const float a_ij =
                    static_cast<float>(H * (Q + std::tanh(G * (P * x0 - thr))));
                ps_c0_buf_[static_cast<size_t>(j) * static_cast<size_t>(nms) +
                           static_cast<size_t>(m)] += w * a_ij;
                if (i == j && m == 0) {
                  diag_ps_buf_[static_cast<size_t>(i)] = a_ij;
                }
              }
            }
          }

          if (globalT && N > 0) {
            double sum_a = 0.0;
            for (int k = 0; k < N; ++k) {
              sum_a += static_cast<double>(diag_ps_buf_[static_cast<size_t>(k)]);
            }
            const float mean_a =
                static_cast<float>(sum_a / static_cast<double>(N));
            std::fill(diag_ps_buf_.begin(), diag_ps_buf_.end(), mean_a);
          }

          const float c_scale =
              pw.scale[static_cast<size_t>(l)] * ch.target_scale;
          if (roi_rows) {
            roi_c_scalar_buf_.resize(static_cast<size_t>(N) *
                                     static_cast<size_t>(nmt));
            for (int r = 0; r < N; ++r) {
              for (int mt = 0; mt < nmt; ++mt) {
                float acc = 0.0f;
                for (int m = 0; m < nms; ++m) {
                  acc += ps_c0_buf_[static_cast<size_t>(r) *
                                        static_cast<size_t>(nms) +
                                    static_cast<size_t>(m)] *
                         p.mode_map[static_cast<size_t>(m) *
                                        static_cast<size_t>(nmt) +
                                    static_cast<size_t>(mt)];
                }
                roi_c_scalar_buf_[static_cast<size_t>(r) *
                                      static_cast<size_t>(nmt) +
                                  static_cast<size_t>(mt)] = c_scale * acc;
              }
            }
            for (int v = 0; v < nn_tgt; ++v) {
              const int r = tgt.region_mapping[static_cast<size_t>(v)];
              for (int mt = 0; mt < nmt; ++mt) {
                out[(static_cast<size_t>(v) * static_cast<size_t>(nmt) +
                     static_cast<size_t>(mt)) *
                        static_cast<size_t>(W) +
                    static_cast<size_t>(l)] +=
                    roi_c_scalar_buf_[static_cast<size_t>(r) *
                                          static_cast<size_t>(nmt) +
                                      static_cast<size_t>(mt)];
              }
            }
          } else {
            for (int r = 0; r < N; ++r) {
              for (int mt = 0; mt < nmt; ++mt) {
                float acc = 0.0f;
                for (int m = 0; m < nms; ++m) {
                  acc += ps_c0_buf_[static_cast<size_t>(r) *
                                        static_cast<size_t>(nms) +
                                    static_cast<size_t>(m)] *
                         p.mode_map[static_cast<size_t>(m) *
                                        static_cast<size_t>(nmt) +
                                    static_cast<size_t>(mt)];
                }
                out[(static_cast<size_t>(r) * static_cast<size_t>(nmt) +
                     static_cast<size_t>(mt)) *
                        static_cast<size_t>(W) +
                    static_cast<size_t>(l)] += c_scale * acc;
              }
            }
          }

          if (tgt.n_cvar >= 2 && ch.tgt_cvar == 0) {
            float *out_c1 = tgt_c + static_cast<size_t>(1) *
                                        static_cast<size_t>(nn_tgt) *
                                        static_cast<size_t>(nmt) *
                                        static_cast<size_t>(W);
            if (roi_rows) {
              for (int v = 0; v < nn_tgt; ++v) {
                const int r = tgt.region_mapping[static_cast<size_t>(v)];
                const float v1 = c_scale * diag_ps_buf_[static_cast<size_t>(r)];
                for (int mt = 0; mt < nmt; ++mt) {
                  out_c1[(static_cast<size_t>(v) * static_cast<size_t>(nmt) +
                          static_cast<size_t>(mt)) *
                             static_cast<size_t>(W) +
                         static_cast<size_t>(l)] += v1;
                }
              }
            } else {
              for (int r = 0; r < N; ++r) {
                const float v1 = c_scale * diag_ps_buf_[static_cast<size_t>(r)];
                for (int mt = 0; mt < nmt; ++mt) {
                  out_c1[(static_cast<size_t>(r) * static_cast<size_t>(nmt) +
                          static_cast<size_t>(mt)) *
                             static_cast<size_t>(W) +
                         static_cast<size_t>(l)] += v1;
                }
              }
            }
          }
        }
        continue;
      }

      const bool is_ps_mosaic_dyn =
          (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic);
      bool any_gT = false;
      if (is_ps_mosaic_dyn && n_scv >= 2u) {
        for (int l = 0; l < W; ++l) {
          if (cfp[5 * W + l] != 0.0f) {
            any_gT = true;
            break;
          }
        }
      }
      if (any_gT) {
        gthr_buf_.assign(static_cast<size_t>(nms) * static_cast<size_t>(W),
                         0.0f);
        const int nnz_total = p.indptr.empty() ? 0 : p.indptr.back();
        if (nnz_total > 0) {
          float tmp_w[W];
          for (int nz = 0; nz < nnz_total; ++nz) {
            const int src_node = p.indices[static_cast<size_t>(nz)];
            for (int m = 0; m < nms; ++m) {
              read_src_edge_w(src_node, m, ch.src_cvars[1],
                              ch.hist_cvar_slots[1], nz, tmp_w);
              float *gt = gthr_buf_.data() +
                          static_cast<size_t>(m) * static_cast<size_t>(W);
              for (int l = 0; l < W; ++l) gt[l] += tmp_w[l];
            }
          }
          const float inv = 1.0f / static_cast<float>(nnz_total);
          for (float &v : gthr_buf_) v *= inv;
        }
      }

      // Fast SIMD path: single mode, no pre, 1 cvar, Ksrc == 1, !stage2, no cv/interp.
      if (!stage2 && !pw.has_cv_override && !has_delay_interp && nms == 1 &&
          nmt == 1 && !p.has_pre && n_scv == 1u && Ksrc == 1u) {
        const float *sbuf =
            src_ring + static_cast<size_t>(ch.hist_cvar_slots[0]) *
                           static_cast<size_t>(n_src_ring) *
                           static_cast<size_t>(src_H_cap) *
                           static_cast<size_t>(W);
        float ts_scale[W];
        const float common_ts = ch.target_scale * p.mode_map[0];
        for (int l = 0; l < W; ++l) {
          ts_scale[l] = pw.scale[static_cast<size_t>(l)] * common_ts;
        }
        if (roi_rows) {
          roi_c_buf_.resize(static_cast<size_t>(n_rows) *
                            static_cast<size_t>(W));
        }
        for (int j = 0; j < n_rows; ++j) {
          float cx[W];
          for (int l = 0; l < W; ++l) cx[l] = 0.0f;
          const int i0 = p.indptr[static_cast<size_t>(j)];
          const int i1 = p.indptr[static_cast<size_t>(j + 1)];
          for (int nz = i0; nz < i1; ++nz) {
            const uint32_t slot = static_cast<uint32_t>(
                (t_abs_cur - 1u -
                 static_cast<uint64_t>(p.idelays[static_cast<size_t>(nz)])) &
                Hm1);
            const int src_node = p.indices[static_cast<size_t>(nz)];
            const float wgt = p.weights[static_cast<size_t>(nz)];
            const float *b =
                sbuf + (static_cast<size_t>(src_node) *
                            static_cast<size_t>(src_H_cap) +
                        static_cast<size_t>(slot)) *
                           static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) cx[l] += wgt * b[l];
          }
          tvb::cfun_post<W>(cfun_id, cx, cfp);
          if (roi_rows) {
            float *dst = roi_c_buf_.data() +
                         static_cast<size_t>(j) * static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) dst[l] = ts_scale[l] * cx[l];
          } else {
            float *dst = out + static_cast<size_t>(j) * static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) dst[l] += ts_scale[l] * cx[l];
          }
        }
        if (roi_rows) {
          for (int v = 0; v < nn_tgt; ++v) {
            const int r = tgt.region_mapping[static_cast<size_t>(v)];
            const float *src_r = roi_c_buf_.data() +
                                 static_cast<size_t>(r) * static_cast<size_t>(W);
            float *dst_v = out + static_cast<size_t>(v) * static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) dst_v[l] += src_r[l];
          }
        }
        continue;
      }

      // General SIMD path.
      const size_t n_v = std::max<size_t>(n_scv, 2u);
      if (xi_tgt_buf_.size() < static_cast<size_t>(nmt) * static_cast<size_t>(W)) {
        xi_tgt_buf_.resize(static_cast<size_t>(nmt) * static_cast<size_t>(W));
      }
      if (cx_buf_.size() < static_cast<size_t>(nms) * static_cast<size_t>(W)) {
        cx_buf_.resize(static_cast<size_t>(nms) * static_cast<size_t>(W));
      }
      if (v_buf_.size() < n_v * static_cast<size_t>(W)) {
        v_buf_.resize(n_v * static_cast<size_t>(W));
      }

      const bool tgt_state_is_roi =
          (p.has_pre && p.tgt_state_space == SpaceKind::RoiPooled);
      if (tgt_state_is_roi) {
        tgt_x_roi_buf_.resize(static_cast<size_t>(tgt.n_rois) *
                              static_cast<size_t>(nmt) * static_cast<size_t>(W));
        pool_svar_to_roi_w(tgt_i, tgt_x, ch.tgt_state_cvar,
                           tgt_x_roi_buf_.data());
      }
      if (roi_rows) {
        roi_c_buf_.resize(static_cast<size_t>(n_rows) *
                          static_cast<size_t>(nmt) * static_cast<size_t>(W));
      }

      for (int j = 0; j < n_rows; ++j) {
        if (p.has_pre) {
          if (tgt_state_is_roi) {
            const float *src_r =
                tgt_x_roi_buf_.data() + static_cast<size_t>(j) *
                                            static_cast<size_t>(nmt) *
                                            static_cast<size_t>(W);
            std::copy(src_r,
                      src_r + static_cast<size_t>(nmt) * static_cast<size_t>(W),
                      xi_tgt_buf_.begin());
          } else {
            const float *src_x =
                tgt_x + (static_cast<size_t>(ch.tgt_state_cvar) *
                             static_cast<size_t>(nn_tgt) +
                         static_cast<size_t>(j)) *
                            static_cast<size_t>(nmt) * static_cast<size_t>(W);
            std::copy(src_x,
                      src_x + static_cast<size_t>(nmt) * static_cast<size_t>(W),
                      xi_tgt_buf_.begin());
          }
        }
        std::fill_n(cx_buf_.data(),
                    static_cast<size_t>(nms) * static_cast<size_t>(W), 0.0f);

        const int i0 = p.indptr[static_cast<size_t>(j)];
        const int i1 = p.indptr[static_cast<size_t>(j + 1)];
        for (int nz = i0; nz < i1; ++nz) {
          const int src_node = p.indices[static_cast<size_t>(nz)];
          const float wgt = p.weights[static_cast<size_t>(nz)];
          for (int m = 0; m < nms; ++m) {
            std::fill_n(v_buf_.data(), n_v * static_cast<size_t>(W), 0.0f);
            for (size_t cv = 0; cv < n_scv; ++cv) {
              read_src_edge_w(src_node, m, ch.src_cvars[cv],
                              ch.hist_cvar_slots[cv], nz,
                              v_buf_.data() + cv * static_cast<size_t>(W));
            }
            float *cx_m =
                cx_buf_.data() + static_cast<size_t>(m) * static_cast<size_t>(W);
            if (p.has_pre) {
              if (any_gT) {
                for (int l = 0; l < W; ++l) {
                  if (cfp[5 * W + l] != 0.0f) {
                    v_buf_[static_cast<size_t>(W) + static_cast<size_t>(l)] =
                        gthr_buf_[static_cast<size_t>(m) *
                                      static_cast<size_t>(W) +
                                  static_cast<size_t>(l)];
                  }
                }
              }
              const int xi_m = (m < nmt) ? m : 0;
              tvb::cfun_pre<W>(
                  cfun_id, v_buf_.data(), cfp,
                  xi_tgt_buf_.data() +
                      static_cast<size_t>(xi_m) * static_cast<size_t>(W));
#pragma omp simd
              for (int l = 0; l < W; ++l) cx_m[l] += wgt * v_buf_[static_cast<size_t>(l)];
            } else {
              for (int l = 0; l < W; ++l) {
                float acc = 0.0f;
                for (size_t cv = 0; cv < n_scv; ++cv) {
                  acc += v_buf_[cv * static_cast<size_t>(W) +
                                static_cast<size_t>(l)];
                }
                cx_m[l] += wgt * acc;
              }
            }
          }
        }

        for (int m = 0; m < nms; ++m) {
          tvb::cfun_post<W>(
              cfun_id,
              cx_buf_.data() + static_cast<size_t>(m) * static_cast<size_t>(W),
              cfp);
        }

        for (int mt = 0; mt < nmt; ++mt) {
          float acc_w[W];
          for (int l = 0; l < W; ++l) acc_w[l] = 0.0f;
          for (int m = 0; m < nms; ++m) {
            const float mm =
                p.mode_map[static_cast<size_t>(m) * static_cast<size_t>(nmt) +
                           static_cast<size_t>(mt)];
            const float *cx_m =
                cx_buf_.data() + static_cast<size_t>(m) * static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) acc_w[l] += cx_m[l] * mm;
          }
          if (roi_rows) {
            float *dst = roi_c_buf_.data() +
                         (static_cast<size_t>(j) * static_cast<size_t>(nmt) +
                          static_cast<size_t>(mt)) *
                             static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              dst[l] = pw.scale[static_cast<size_t>(l)] * ch.target_scale *
                       acc_w[l];
            }
          } else {
            float *dst = out +
                         (static_cast<size_t>(j) * static_cast<size_t>(nmt) +
                          static_cast<size_t>(mt)) *
                             static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) {
              dst[l] += pw.scale[static_cast<size_t>(l)] * ch.target_scale *
                        acc_w[l];
            }
          }
        }
      }

      if (roi_rows) {
        const size_t nmtw = static_cast<size_t>(nmt) * static_cast<size_t>(W);
        for (int v = 0; v < nn_tgt; ++v) {
          const int r = tgt.region_mapping[static_cast<size_t>(v)];
          const float *src_r = roi_c_buf_.data() + static_cast<size_t>(r) * nmtw;
          float *dst_v = out + static_cast<size_t>(v) * nmtw;
#pragma omp simd
          for (size_t k = 0; k < nmtw; ++k) dst_v[k] += src_r[k];
        }
      }
    }
  }

  void integrate_subnet_once_per_step(size_t s, uint64_t subnet_local_step,
                                      uint64_t stim_step_cur) {
    const CompiledSubnet &sn = net_.subnets[s];
    SubnetWork &sw = subnets_[s];
    const float dt = sn.dt_f32;
    const size_t nmw = static_cast<size_t>(sn.n_nodes) *
                       static_cast<size_t>(sn.n_modes) * static_cast<size_t>(W);
    const size_t n = sw.x.size();
    float *x = sw.x.data();
    float *dx = sw.dx.data();
    float *xi = sw.xi.data();
    float *dxi = sw.dxi.data();

    const bool has_sd =
        compute_state_deriv_stimuli(s, sw.subnet_step, stim_step_cur);
    const float *sd = has_sd ? sw.stim_dx.data() : nullptr;

    const float *nz = nullptr;
    if (sw.noise_active) {
      generate_subnet_noise(s, x, subnet_local_step);
      nz = sw.noise_buf.data();
    }

    auto for_int_ranges = [&](auto &&fn_int, auto &&fn_unmasked) {
      if (sn.all_svars_integrated) {
        fn_int(size_t{0}, n);
        return;
      }
      for (int sv = 0; sv < sn.n_svar; ++sv) {
        const size_t beg = static_cast<size_t>(sv) * nmw;
        const size_t end = beg + nmw;
        if (sn.state_variable_mask[static_cast<size_t>(sv)] != 0u) {
          fn_int(beg, end);
        } else {
          fn_unmasked(beg, end);
        }
      }
    };
    auto noop_unmasked = [](size_t, size_t) {};
    auto copy_x_to_xi = [&](size_t beg, size_t end) {
      std::copy(x + beg, x + end, xi + beg);
    };

    switch (sn.integrator) {
      case IntegratorKind::Euler:
      case IntegratorKind::EulerStochastic: {
        eval_dfun(s, dx, x);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              if (sd && nz) {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt * (dx[k] + sd[k]) + nz[k];
                }
              } else if (sd) {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt * (dx[k] + sd[k]);
                }
              } else if (nz) {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt * dx[k] + nz[k];
                }
              } else {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) x[k] += dt * dx[k];
              }
            },
            noop_unmasked);
        apply_constraints(s, x);
        break;
      }
      case IntegratorKind::Heun:
      case IntegratorKind::HeunStochastic: {
        eval_dfun(s, dx, x);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              if (sd && nz) {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) {
                  xi[k] = x[k] + dt * (dx[k] + sd[k]) + nz[k];
                }
              } else if (sd) {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) {
                  xi[k] = x[k] + dt * (dx[k] + sd[k]);
                }
              } else if (nz) {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) {
                  xi[k] = x[k] + dt * dx[k] + nz[k];
                }
              } else {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) xi[k] = x[k] + dt * dx[k];
              }
            },
            copy_x_to_xi);
        apply_constraints(s, xi);
        eval_dfun(s, dxi, xi);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              if (sd && nz) {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt * 0.5f * (dx[k] + dxi[k]) + nz[k] + dt * sd[k];
                }
              } else if (sd) {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt * 0.5f * (dx[k] + dxi[k]) + dt * sd[k];
                }
              } else if (nz) {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt * 0.5f * (dx[k] + dxi[k]) + nz[k];
                }
              } else {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt * 0.5f * (dx[k] + dxi[k]);
                }
              }
            },
            noop_unmasked);
        apply_constraints(s, x);
        break;
      }
      case IntegratorKind::RK4: {
        const float dt2 = 0.5f * dt;
        const float dt6 = dt / 6.0f;
        float *k2 = sw.rk_k2.data();
        float *k3 = sw.rk_k3.data();
        float *k4 = sw.rk_k4.data();

        eval_dfun(s, dx, x);
        for_int_ranges(
            [&](size_t beg, size_t end) {
#pragma omp simd
              for (size_t k = beg; k < end; ++k) xi[k] = x[k] + dt2 * dx[k];
            },
            copy_x_to_xi);
        apply_constraints(s, xi);

        eval_dfun(s, k2, xi);
        for_int_ranges(
            [&](size_t beg, size_t end) {
#pragma omp simd
              for (size_t k = beg; k < end; ++k) xi[k] = x[k] + dt2 * k2[k];
            },
            copy_x_to_xi);
        apply_constraints(s, xi);

        eval_dfun(s, k3, xi);
        for_int_ranges(
            [&](size_t beg, size_t end) {
#pragma omp simd
              for (size_t k = beg; k < end; ++k) xi[k] = x[k] + dt * k3[k];
            },
            copy_x_to_xi);
        apply_constraints(s, xi);

        eval_dfun(s, k4, xi);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              if (sd) {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt6 * (dx[k] + 2.0f * k2[k] + 2.0f * k3[k] + k4[k]) +
                          dt * sd[k];
                }
              } else {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt6 * (dx[k] + 2.0f * k2[k] + 2.0f * k3[k] + k4[k]);
                }
              }
            },
            noop_unmasked);
        apply_constraints(s, x);
        break;
      }
      case IntegratorKind::Identity:
      case IntegratorKind::IdentityStochastic: {
        eval_dfun(s, dx, x);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              if (sd && nz) {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) x[k] = dx[k] + nz[k] + sd[k];
              } else if (sd) {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) x[k] = dx[k] + sd[k];
              } else if (nz) {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) x[k] = dx[k] + nz[k];
              } else {
#pragma omp simd
                for (size_t k = beg; k < end; ++k) x[k] = dx[k];
              }
            },
            noop_unmasked);
        apply_constraints(s, x);
        break;
      }
    }
  }

  void record_subnet_nonfinite(size_t s) {
    const auto &x = subnets_[s].x;
    const size_t n = x.size();
    int any_bad = 0;
    for (size_t k = 0; k < n; ++k) {
      if (!std::isfinite(x[k])) {
        any_bad = 1;
        break;
      }
    }
    if (any_bad == 0) return;
    for (size_t k = 0; k < n; k += static_cast<size_t>(W)) {
      for (int l = 0; l < W; ++l) {
        if (!std::isfinite(x[k + static_cast<size_t>(l)])) {
          lane_nonfinite_[static_cast<size_t>(l)] = 1u;
        }
      }
    }
  }

  void step_once_per_step(uint64_t t_abs_cur, uint64_t stim_step_cur) {
    const size_t n_sn = net_.subnets.size();
    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(subnets_[s].c.begin(), subnets_[s].c.end(), 0.0f);
    }
    for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
      apply_projection(pi, t_abs_cur, /*stage2=*/false, /*write_post_c=*/false);
    }
    const uint64_t t1 = t_abs_cur + 1u;
    for (size_t s = 0; s < n_sn; ++s) {
      apply_coupling_stimuli(s, t_abs_cur, stim_step_cur);
      if (pre_.has_pre_step_afferent_mon) {
        std::copy(subnets_[s].c.begin(), subnets_[s].c.end(),
                  subnets_[s].pre_step_c.begin());
      }
      const CompiledSubnet &sn = net_.subnets[s];
      if ((t1 % static_cast<uint64_t>(sn.K)) == 0u) {
        const uint64_t subnet_local_step = t1 / static_cast<uint64_t>(sn.K);
        integrate_subnet_once_per_step(s, subnet_local_step, stim_step_cur);
        record_subnet_nonfinite(s);
        ++subnets_[s].subnet_step;
        const uint32_t h_cap =
            pre_.eff_H_cap.empty() ? sn.H_cap : pre_.eff_H_cap[s];
        const uint32_t slot = static_cast<uint32_t>(
            (subnets_[s].subnet_step - 1u) &
            static_cast<uint64_t>(h_cap - 1u));
        push_state_to_ring(s, slot);
      } else if (net_.profile == ScientificProfile::MosaicLegacy &&
                 sn.K > 1u && subnets_[s].noise_active &&
                 pre_.subnet_eff_rng_kind[s] == RngKind::NumPyMT19937) {
        // Multi-dt Rule 11 (MosaicLegacy): draw and discard normals on off-ticks
        // so NumPyMT19937 advances on every master tick just like v1.
        const size_t n_discard =
            static_cast<size_t>(sn.n_int_svar) *
            static_cast<size_t>(sn.n_nodes) *
            static_cast<size_t>(sn.n_modes);
        for (int l = 0; l < W; ++l) {
          auto &mt = subnets_[s].mt_lanes[static_cast<size_t>(l)];
          for (size_t k = 0; k < n_discard; ++k) {
            (void)mt.next_gauss();
          }
        }
      }
    }
  }

  void step_per_stage(uint64_t t_abs_cur, uint64_t stim_step_cur) {
    const size_t n_sn = net_.subnets.size();
    has_sd_buf_.assign(n_sn, 0u);
    const uint64_t t1 = t_abs_cur + 1u;

    // Stage 1
    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(subnets_[s].c.begin(), subnets_[s].c.end(), 0.0f);
    }
    for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
      apply_projection(pi, t_abs_cur, /*stage2=*/false, /*write_post_c=*/false);
    }
    for (size_t s = 0; s < n_sn; ++s) {
      apply_coupling_stimuli(s, t_abs_cur, stim_step_cur);
      if (pre_.has_pre_step_afferent_mon) {
        std::copy(subnets_[s].c.begin(), subnets_[s].c.end(),
                  subnets_[s].pre_step_c.begin());
      }
      const CompiledSubnet &sn = net_.subnets[s];
      SubnetWork &sw = subnets_[s];
      const float dt = sn.dt_f32;
      const size_t nmw = static_cast<size_t>(sn.n_nodes) *
                         static_cast<size_t>(sn.n_modes) *
                         static_cast<size_t>(W);
      const size_t n = sw.x.size();
      const float *x = sw.x.data();
      float *dx = sw.dx.data();
      float *xi = sw.xi.data();

      const bool sd_flag =
          compute_state_deriv_stimuli(s, sw.subnet_step, stim_step_cur);
      has_sd_buf_[s] = sd_flag ? 1u : 0u;
      const float *sd = sd_flag ? sw.stim_dx.data() : nullptr;

      const float *nz = nullptr;
      if (sw.noise_active) {
        generate_subnet_noise(s, x, t1);
        nz = sw.noise_buf.data();
      }

      eval_dfun(s, dx, x);
      auto run_stage1_range = [&](size_t beg, size_t end) {
        if (sn.integrator == IntegratorKind::Identity ||
            sn.integrator == IntegratorKind::IdentityStochastic) {
          if (sd && nz) {
#pragma omp simd
            for (size_t k = beg; k < end; ++k) xi[k] = dx[k] + nz[k] + sd[k];
          } else if (sd) {
#pragma omp simd
            for (size_t k = beg; k < end; ++k) xi[k] = dx[k] + sd[k];
          } else if (nz) {
#pragma omp simd
            for (size_t k = beg; k < end; ++k) xi[k] = dx[k] + nz[k];
          } else {
#pragma omp simd
            for (size_t k = beg; k < end; ++k) xi[k] = dx[k];
          }
        } else {
          if (sd && nz) {
#pragma omp simd
            for (size_t k = beg; k < end; ++k) {
              xi[k] = x[k] + dt * (dx[k] + sd[k]) + nz[k];
            }
          } else if (sd) {
#pragma omp simd
            for (size_t k = beg; k < end; ++k) {
              xi[k] = x[k] + dt * (dx[k] + sd[k]);
            }
          } else if (nz) {
#pragma omp simd
            for (size_t k = beg; k < end; ++k) {
              xi[k] = x[k] + dt * dx[k] + nz[k];
            }
          } else {
#pragma omp simd
            for (size_t k = beg; k < end; ++k) xi[k] = x[k] + dt * dx[k];
          }
        }
      };

      if (sn.all_svars_integrated) {
        run_stage1_range(0u, n);
      } else {
        for (int sv = 0; sv < sn.n_svar; ++sv) {
          const size_t beg = static_cast<size_t>(sv) * nmw;
          const size_t end = beg + nmw;
          if (sn.state_variable_mask[static_cast<size_t>(sv)] != 0u) {
            run_stage1_range(beg, end);
          } else {
            std::copy(x + beg, x + end, xi + beg);
          }
        }
      }
      apply_constraints(s, xi);
    }

    // Stage 2
    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(subnets_[s].c.begin(), subnets_[s].c.end(), 0.0f);
    }
    for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
      apply_projection(pi, t_abs_cur, /*stage2=*/true, /*write_post_c=*/false);
    }
    for (size_t s = 0; s < n_sn; ++s) {
      apply_coupling_stimuli(s, t_abs_cur, stim_step_cur);
      const CompiledSubnet &sn = net_.subnets[s];
      SubnetWork &sw = subnets_[s];
      const float dt = sn.dt_f32;
      const size_t nmw = static_cast<size_t>(sn.n_nodes) *
                         static_cast<size_t>(sn.n_modes) *
                         static_cast<size_t>(W);
      const size_t n = sw.x.size();
      float *x = sw.x.data();
      const float *dx = sw.dx.data();
      const float *xi = sw.xi.data();
      float *dxi = sw.dxi.data();
      const float *sd = has_sd_buf_[s] ? sw.stim_dx.data() : nullptr;
      const float *nz = sw.noise_active ? sw.noise_buf.data() : nullptr;

      if (sn.integrator == IntegratorKind::Heun ||
          sn.integrator == IntegratorKind::HeunStochastic) {
        eval_dfun(s, dxi, xi);
        auto run_stage2_range = [&](size_t beg, size_t end) {
          if (sd && nz) {
#pragma omp simd
            for (size_t k = beg; k < end; ++k) {
              x[k] += dt * 0.5f * (dx[k] + dxi[k]) + nz[k] + dt * sd[k];
            }
          } else if (sd) {
#pragma omp simd
            for (size_t k = beg; k < end; ++k) {
              x[k] += dt * 0.5f * (dx[k] + dxi[k]) + dt * sd[k];
            }
          } else if (nz) {
#pragma omp simd
            for (size_t k = beg; k < end; ++k) {
              x[k] += dt * 0.5f * (dx[k] + dxi[k]) + nz[k];
            }
          } else {
#pragma omp simd
            for (size_t k = beg; k < end; ++k) {
              x[k] += dt * 0.5f * (dx[k] + dxi[k]);
            }
          }
        };
        if (sn.all_svars_integrated) {
          run_stage2_range(0u, n);
        } else {
          for (int sv = 0; sv < sn.n_svar; ++sv) {
            if (sn.state_variable_mask[static_cast<size_t>(sv)] == 0u) continue;
            const size_t beg = static_cast<size_t>(sv) * nmw;
            run_stage2_range(beg, beg + nmw);
          }
        }
        apply_constraints(s, x);
      } else {
        std::copy(xi, xi + n, x);
      }
      record_subnet_nonfinite(s);

      ++sw.subnet_step;
      const uint32_t h_cap =
          pre_.eff_H_cap.empty() ? sn.H_cap : pre_.eff_H_cap[s];
      const uint32_t slot = static_cast<uint32_t>(
          (sw.subnet_step - 1u) & static_cast<uint64_t>(h_cap - 1u));
      push_state_to_ring(s, slot);
    }
  }

  float eval_voi_mode_lane(size_t s, const VoiTerm &vt, int local_node,
                           int mode, int lane, bool read_from_xi = false) const {
    const CompiledSubnet &sn = net_.subnets[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t nm =
        static_cast<size_t>(local_node) * static_cast<size_t>(sn.n_modes) +
        static_cast<size_t>(mode);
    const float *x =
        (read_from_xi ? subnets_[s].xi : subnets_[s].x).data();
    const float va =
        x[(static_cast<size_t>(vt.a) * node_modes + nm) *
              static_cast<size_t>(W) +
          static_cast<size_t>(lane)];
    if (vt.op == VoiOp::Select) return va;
    const float vb =
        x[(static_cast<size_t>(vt.b) * node_modes + nm) *
              static_cast<size_t>(W) +
          static_cast<size_t>(lane)];
    return (vt.op == VoiOp::Sum) ? (va + vb) : (va - vb);
  }

  float observe_node_value_lane(size_t s, int voi_idx, int local_node,
                                ModeReduction red, int out_mode,
                                int lane, bool read_from_xi = false) const {
    const CompiledSubnet &sn = net_.subnets[s];
    const VoiTerm &vt = sn.voi_specs[static_cast<size_t>(voi_idx)];
    if (red == ModeReduction::Preserve) {
      return eval_voi_mode_lane(s, vt, local_node, out_mode, lane,
                                read_from_xi);
    }
    float sum = 0.0f;
    for (int m = 0; m < sn.n_modes; ++m) {
      sum += eval_voi_mode_lane(s, vt, local_node, m, lane, read_from_xi);
    }
    return sum;
  }

  float observe_cvar_value_lane(size_t s, int cvar_idx, int local_node,
                                ModeReduction red, int out_mode, bool post_step,
                                int lane) const {
    const CompiledSubnet &sn = net_.subnets[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const float *c =
        (post_step ? subnets_[s].post_c : subnets_[s].pre_step_c).data();
    const size_t base = static_cast<size_t>(cvar_idx) * node_modes +
                        static_cast<size_t>(local_node) *
                            static_cast<size_t>(sn.n_modes);
    if (red == ModeReduction::Preserve) {
      return c[(base + static_cast<size_t>(out_mode)) * static_cast<size_t>(W) +
               static_cast<size_t>(lane)];
    }
    float sum = 0.0f;
    for (int m = 0; m < sn.n_modes; ++m) {
      sum += c[(base + static_cast<size_t>(m)) * static_cast<size_t>(W) +
               static_cast<size_t>(lane)];
    }
    return sum;
  }

  void observe_monitor_sample_lane(const CompiledMonitor &cm, int lane,
                                   std::vector<float> &sample_out,
                                   bool read_from_xi = false) {
    if (detail::is_afferent_monitor(cm.kind)) {
      const size_t sample_elems =
          static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
          static_cast<size_t>(cm.n_out_modes);
      sample_out.assign(sample_elems, 0.0f);
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int cvar_idx = cm.voi_indices[static_cast<size_t>(vi)];
        if (!cm.use_gather_map) {
          const size_t s = static_cast<size_t>(cm.subnet_idx);
          for (int j = 0; j < cm.src_n_nodes; ++j) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) *
                              static_cast<size_t>(cm.src_n_nodes) +
                          static_cast<size_t>(j)) *
                             static_cast<size_t>(cm.n_out_modes) +
                         static_cast<size_t>(om)] =
                  observe_cvar_value_lane(s, cvar_idx, j, cm.mode_reduction, om,
                                          cm.post_step, lane);
            }
          }
        } else {
          for (const GlobalGatherEntry &ge : cm.gather_map) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) *
                              static_cast<size_t>(cm.src_n_nodes) +
                          static_cast<size_t>(ge.global_node)) *
                             static_cast<size_t>(cm.n_out_modes) +
                         static_cast<size_t>(om)] =
                  observe_cvar_value_lane(static_cast<size_t>(ge.subnet_idx),
                                          cvar_idx, ge.local_node,
                                          cm.mode_reduction, om, cm.post_step,
                                          lane);
            }
          }
        }
      }
      return;
    }

    if (cm.kind == MonitorKind::Raw || cm.kind == MonitorKind::SubSample ||
        cm.kind == MonitorKind::TemporalAverage ||
        detail::is_bold_monitor(cm.kind) ||
        cm.kind == MonitorKind::BalloonWindkessel ||
        detail::is_projection_monitor(cm.kind)) {
      const size_t src_elems =
          static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
          static_cast<size_t>(cm.n_out_modes);
      sample_out.assign(src_elems, 0.0f);
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int src_v = cm.voi_indices[static_cast<size_t>(vi)];
        if (!cm.use_gather_map) {
          const size_t s = static_cast<size_t>(cm.subnet_idx);
          for (int j = 0; j < cm.src_n_nodes; ++j) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) *
                              static_cast<size_t>(cm.src_n_nodes) +
                          static_cast<size_t>(j)) *
                             static_cast<size_t>(cm.n_out_modes) +
                         static_cast<size_t>(om)] =
                  observe_node_value_lane(s, src_v, j, cm.mode_reduction, om,
                                          lane, read_from_xi);
            }
          }
        } else {
          for (const GlobalGatherEntry &ge : cm.gather_map) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) *
                              static_cast<size_t>(cm.src_n_nodes) +
                          static_cast<size_t>(ge.global_node)) *
                             static_cast<size_t>(cm.n_out_modes) +
                         static_cast<size_t>(om)] =
                  observe_node_value_lane(static_cast<size_t>(ge.subnet_idx),
                                          src_v, ge.local_node,
                                          cm.mode_reduction, om, lane,
                                          read_from_xi);
            }
          }
        }
      }
      return;
    }

    const size_t sample_elems =
        static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_space) *
        static_cast<size_t>(cm.n_out_modes);
    sample_out.assign(sample_elems, 0.0f);

    if (cm.kind == MonitorKind::GlobalAverage) {
      const double inv_n = 1.0 / static_cast<double>(cm.src_n_nodes);
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int src_v = cm.voi_indices[static_cast<size_t>(vi)];
        for (int om = 0; om < cm.n_out_modes; ++om) {
          double acc = 0.0;
          if (!cm.use_gather_map) {
            const size_t s = static_cast<size_t>(cm.subnet_idx);
            for (int j = 0; j < cm.src_n_nodes; ++j) {
              acc += static_cast<double>(observe_node_value_lane(
                  s, src_v, j, cm.mode_reduction, om, lane, read_from_xi));
            }
          } else {
            for (const GlobalGatherEntry &ge : cm.gather_map) {
              acc += static_cast<double>(observe_node_value_lane(
                  static_cast<size_t>(ge.subnet_idx), src_v, ge.local_node,
                  cm.mode_reduction, om, lane, read_from_xi));
            }
          }
          sample_out[static_cast<size_t>(vi) *
                         static_cast<size_t>(cm.n_out_modes) +
                     static_cast<size_t>(om)] = static_cast<float>(acc * inv_n);
        }
      }
      return;
    }

    // SpatialAverage
    const size_t node_elems =
        static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
        static_cast<size_t>(cm.n_out_modes);
    node_obs_buf_.assign(node_elems, 0.0f);
    for (int vi = 0; vi < cm.n_voi; ++vi) {
      const int src_v = cm.voi_indices[static_cast<size_t>(vi)];
      if (!cm.use_gather_map) {
        const size_t s = static_cast<size_t>(cm.subnet_idx);
        for (int j = 0; j < cm.src_n_nodes; ++j) {
          for (int om = 0; om < cm.n_out_modes; ++om) {
            node_obs_buf_[(static_cast<size_t>(vi) *
                               static_cast<size_t>(cm.src_n_nodes) +
                           static_cast<size_t>(j)) *
                              static_cast<size_t>(cm.n_out_modes) +
                          static_cast<size_t>(om)] =
                observe_node_value_lane(s, src_v, j, cm.mode_reduction, om,
                                        lane, read_from_xi);
          }
        }
      } else {
        for (const GlobalGatherEntry &ge : cm.gather_map) {
          for (int om = 0; om < cm.n_out_modes; ++om) {
            node_obs_buf_[(static_cast<size_t>(vi) *
                               static_cast<size_t>(cm.src_n_nodes) +
                           static_cast<size_t>(ge.global_node)) *
                              static_cast<size_t>(cm.n_out_modes) +
                          static_cast<size_t>(om)] =
                observe_node_value_lane(static_cast<size_t>(ge.subnet_idx),
                                        src_v, ge.local_node, cm.mode_reduction,
                                        om, lane, read_from_xi);
          }
        }
      }
    }

    for (int vi = 0; vi < cm.n_voi; ++vi) {
      for (int area = 0; area < cm.spatial_rows; ++area) {
        const float *w_row = cm.spatial_mean.data() +
                             static_cast<size_t>(area) *
                                 static_cast<size_t>(cm.spatial_cols);
        for (int om = 0; om < cm.n_out_modes; ++om) {
          double acc = 0.0;
          for (int j = 0; j < cm.spatial_cols; ++j) {
            const float w = w_row[static_cast<size_t>(j)];
            if (w == 0.0f) continue;
            const float nv =
                node_obs_buf_[(static_cast<size_t>(vi) *
                                   static_cast<size_t>(cm.src_n_nodes) +
                               static_cast<size_t>(j)) *
                                  static_cast<size_t>(cm.n_out_modes) +
                              static_cast<size_t>(om)];
            acc += static_cast<double>(w) * static_cast<double>(nv);
          }
          sample_out[(static_cast<size_t>(vi) *
                          static_cast<size_t>(cm.n_space) +
                      static_cast<size_t>(area)) *
                         static_cast<size_t>(cm.n_out_modes) +
                     static_cast<size_t>(om)] = static_cast<float>(acc);
        }
      }
    }
  }

  void step_monitors(uint64_t t_abs_cur, size_t base_row, int active_lanes,
                     SweepResult &result, bool read_from_xi = false) {
    if (plan_.monitors.empty()) return;

    if (pre_.has_post_step_afferent_mon) {
      for (size_t s = 0; s < net_.subnets.size(); ++s) {
        std::fill(subnets_[s].post_c.begin(), subnets_[s].post_c.end(), 0.0f);
      }
      for (size_t pi = 0; pi < net_.projections.size(); ++pi) {
        apply_projection(pi, t_abs_cur + 1u, /*stage2=*/false,
                         /*write_post_c=*/true);
      }
    }

    const uint64_t t1 = t_abs_cur + 1u;
    const bool have_features = !pre_.unique_feature_names.empty();
    for (size_t mi = 0; mi < plan_.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan_.monitors[mi];
      if (cm.cadence_K > 1u &&
          (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
        continue;
      }

      // Skip observation for PointMon on non-emitting ticks.
      if (const auto *pm0 = std::get_if<PointMon>(&mon_engines_[mi][0])) {
        if (cm.istep > 1 &&
            ((pm0->m_step + 1u) % static_cast<uint64_t>(cm.istep)) != 0u) {
          for (int l = 0; l < active_lanes; ++l) {
            tmp_drain_.times.clear();
            tmp_drain_.data.clear();
            tmp_drain_.n_emit = 0;
            record_monitor_engine(mon_engines_[mi][static_cast<size_t>(l)], cm,
                                  nullptr, tmp_drain_);
          }
          continue;
        }
      }

      const auto &fslots = pre_.mon_to_feat_slots[mi];
      const bool is_feat_mon = have_features && !fslots.empty();
      const size_t sample_elems = static_cast<size_t>(cm.n_voi) *
                                  static_cast<size_t>(cm.n_space) *
                                  static_cast<size_t>(cm.n_out_modes);
      const size_t n_emit = static_cast<size_t>(pre_.mon_n_emit[mi]);
      const size_t e_idx = static_cast<size_t>(emit_cursors_[mi]);
      const bool has_sr =
          (cfg_.feature_params.spatial_reduction != tvb::SpatialReduction::None);
      bool emitted_any = false;

      for (int l = 0; l < active_lanes; ++l) {
        observe_monitor_sample_lane(cm, l, mon_sample_buf_, read_from_xi);
        tmp_drain_.times.clear();
        tmp_drain_.data.clear();
        tmp_drain_.n_emit = 0;
        record_monitor_engine(mon_engines_[mi][static_cast<size_t>(l)], cm,
                              mon_sample_buf_.data(), tmp_drain_);
        if (tmp_drain_.n_emit > 0) {
          emitted_any = true;
          handle_emitted_lane(mi, fslots, is_feat_mon, has_sr, cm, l,
                              base_row, e_idx, n_emit, sample_elems, result);
        }
      }

      if (emitted_any) {
        flush_emitted_group(mi, fslots, is_feat_mon, has_sr, cm, active_lanes,
                            e_idx, sample_elems);
        emit_cursors_[mi] += 1;
      }
    }
  }

  void handle_emitted_lane(size_t mi, const std::vector<size_t> &fslots,
                           bool is_feat_mon, bool has_sr,
                           const CompiledMonitor &cm, int l, size_t base_row,
                           size_t e_idx, size_t n_emit, size_t sample_elems,
                           SweepResult &result) {
    if (!lane_nonfinite_[static_cast<size_t>(l)]) {
      for (float v : tmp_drain_.data) {
        if (!std::isfinite(v)) {
          lane_nonfinite_[static_cast<size_t>(l)] = 1u;
          break;
        }
      }
    }
    if (cfg_.retain_traces && sample_elems > 0u) {
      const size_t row = base_row + static_cast<size_t>(l);
      float *dst = result.monitor_outputs[mi].data.data() +
                   (row * n_emit + e_idx) * sample_elems;
      std::memcpy(dst, tmp_drain_.data.data(), sample_elems * sizeof(float));
    }
    if (is_feat_mon && sample_elems > 0u) {
      for (size_t slot : fslots) {
        const int w_start = pre_.feat_mon_w_start[slot];
        const int w_end = pre_.feat_mon_w_end[slot];
        if (static_cast<int>(e_idx) < w_start ||
            static_cast<int>(e_idx) >= w_end) {
          continue;
        }
        if (pre_.needs_tier2 && !cfg_.retain_traces) {
          const size_t w_len = static_cast<size_t>(pre_.feat_mon_w_len[slot]);
          const size_t t_rel = e_idx - static_cast<size_t>(w_start);
          const int n_sp_eff = pre_.feat_mon_n_space_eff[slot];
          const size_t eff_elems = static_cast<size_t>(cm.n_voi) *
                                   static_cast<size_t>(n_sp_eff) *
                                   static_cast<size_t>(cm.n_out_modes);
          const float *src_lane = tmp_drain_.data.data();
          if (has_sr) {
            tvb::detail::reduce_obs_row_spatial<1>(
                tmp_drain_.data.data(), cm.n_voi, cm.n_space, cm.n_out_modes,
                cfg_.feature_params, lane_reduced_buf_.data());
            src_lane = lane_reduced_buf_.data();
          }
          float *lane_base = worker_ts_bufs_[slot].data() +
                             static_cast<size_t>(l) * eff_elems * w_len;
          for (size_t s_idx = 0; s_idx < eff_elems; ++s_idx) {
            lane_base[s_idx * w_len + t_rel] = src_lane[s_idx];
          }
        } else if (!pre_.needs_tier2) {
          for (size_t s_idx = 0; s_idx < sample_elems; ++s_idx) {
            online_obs_rows_[slot][s_idx * static_cast<size_t>(W) +
                                   static_cast<size_t>(l)] =
                tmp_drain_.data[s_idx];
          }
        }
      }
    }
  }

  void flush_emitted_group(size_t mi, const std::vector<size_t> &fslots,
                           bool is_feat_mon, bool has_sr,
                           const CompiledMonitor &cm, int active_lanes,
                           size_t e_idx, size_t sample_elems) {
    if (!(is_feat_mon && !pre_.needs_tier2)) return;
    const double t_ms =
        (e_idx < pre_.mon_times[mi].size()) ? pre_.mon_times[mi][e_idx] : 0.0;
    const size_t n_win = static_cast<size_t>(pre_.n_windows);

    for (size_t slot : fslots) {
      if (static_cast<int>(e_idx) < pre_.feat_mon_w_start[slot] ||
          static_cast<int>(e_idx) >= pre_.feat_mon_w_end[slot]) {
        continue;
      }
      if (active_lanes < W && sample_elems > 0u) {
        for (size_t s_idx = 0; s_idx < sample_elems; ++s_idx) {
          const float v0 =
              online_obs_rows_[slot][s_idx * static_cast<size_t>(W)];
          for (int l = active_lanes; l < W; ++l) {
            online_obs_rows_[slot][s_idx * static_cast<size_t>(W) +
                                   static_cast<size_t>(l)] = v0;
          }
        }
      }
      const float *eff_ptr = online_obs_rows_[slot].data();
      if (has_sr) {
        tvb::detail::reduce_obs_row_spatial<W>(
            online_obs_rows_[slot].data(), cm.n_voi, cm.n_space, cm.n_out_modes,
            cfg_.feature_params, spatial_obs_rows_[slot].data());
        eff_ptr = spatial_obs_rows_[slot].data();
      }
      for (size_t wi = 0; wi < n_win; ++wi) {
        if (t_ms >= pre_.win_start_ms[wi] && t_ms < pre_.win_end_ms[wi]) {
          if (pre_.has_t1_stats) online_accums_[slot][wi].update(eff_ptr);
          if (pre_.has_peaks) peak_accums_[slot][wi].update(eff_ptr, t_ms);
          if (pre_.has_fc) cov_accums_[slot][wi].update(eff_ptr);
        }
      }
    }
  }

  void finalize_monitors(size_t base_row, int active_lanes,
                         SweepResult &result) {
    if (plan_.monitors.empty()) return;
    const bool have_features = !pre_.unique_feature_names.empty();
    const bool has_sr =
        (cfg_.feature_params.spatial_reduction != tvb::SpatialReduction::None);
    for (size_t mi = 0; mi < plan_.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan_.monitors[mi];
      if (!cm.flush_partial_tail) continue;

      const auto &fslots = pre_.mon_to_feat_slots[mi];
      const bool is_feat_mon = have_features && !fslots.empty();
      const size_t sample_elems = static_cast<size_t>(cm.n_voi) *
                                  static_cast<size_t>(cm.n_space) *
                                  static_cast<size_t>(cm.n_out_modes);
      const size_t n_emit = static_cast<size_t>(pre_.mon_n_emit[mi]);
      const size_t e_idx = static_cast<size_t>(emit_cursors_[mi]);
      bool emitted_any = false;

      for (int l = 0; l < active_lanes; ++l) {
        tmp_drain_.times.clear();
        tmp_drain_.data.clear();
        tmp_drain_.n_emit = 0;
        finalize_monitor_engine(mon_engines_[mi][static_cast<size_t>(l)], cm,
                                tmp_drain_);
        if (tmp_drain_.n_emit > 0) {
          emitted_any = true;
          handle_emitted_lane(mi, fslots, is_feat_mon, has_sr, cm, l,
                              base_row, e_idx, n_emit, sample_elems, result);
        }
      }

      if (emitted_any) {
        flush_emitted_group(mi, fslots, is_feat_mon, has_sr, cm, active_lanes,
                            e_idx, sample_elems);
        emit_cursors_[mi] += 1;
      }
    }
  }

  void finalize_group_features_for_slot(size_t slot, size_t base_row,
                                        int active_lanes,
                                        SweepResult &result) {
    const int fmi = pre_.feature_monitor_indices[slot];
    const CompiledMonitor &fm = plan_.monitors[static_cast<size_t>(fmi)];
    const int n_sp_eff = pre_.feat_mon_n_space_eff[slot];
    const size_t n_series_raw = static_cast<size_t>(fm.n_voi) *
                                static_cast<size_t>(fm.n_space) *
                                static_cast<size_t>(fm.n_out_modes);
    const size_t n_series_eff = static_cast<size_t>(fm.n_voi) *
                                static_cast<size_t>(n_sp_eff) *
                                static_cast<size_t>(fm.n_out_modes);
    const int n_emit = pre_.mon_n_emit[static_cast<size_t>(fmi)];
    const size_t n_win = static_cast<size_t>(pre_.n_windows);
    const int w_start = pre_.feat_mon_w_start[slot];
    const int w_len = pre_.feat_mon_w_len[slot];
    auto &slot_feats = result.monitor_features[slot];

    auto mirror_primary = [&](size_t fi, size_t row_elems) {
      if (slot == 0u && fi < result.features.size() && row_elems > 0u) {
        std::memcpy(
            result.features[fi].data.data() + base_row * row_elems,
            slot_feats[fi].data.data() + base_row * row_elems,
            static_cast<size_t>(active_lanes) * row_elems * sizeof(double));
      }
    };

    if (!pre_.needs_tier2) {
      // Tier-1 online path (stats, peaks, FC accumulators).
      for (size_t fi = 0; fi < slot_feats.size(); ++fi) {
        SweepFeatureOutput &fo = slot_feats[fi];
        const size_t row_elems =
            (fo.n_sweep > 0) ? (fo.data.size() / static_cast<size_t>(fo.n_sweep))
                             : 0u;
        const size_t win_elems = (n_win > 0u) ? (row_elems / n_win) : 0u;

        if (tvb::detail::is_fc_feature(fo.name)) {
          for (size_t wi = 0; wi < n_win; ++wi) {
            for (int l = 0; l < active_lanes; ++l) {
              const size_t row = base_row + static_cast<size_t>(l);
              if (win_elems > 0u) {
                cov_accums_[slot][wi].finalize_lane_into(
                    fo.name, l, fo.data.data() + row * row_elems + wi * win_elems,
                    cfg_.feature_params.sc_tril,
                    cfg_.feature_params.fc_shrinkage);
              }
            }
          }
        } else if (tvb::detail::is_peak_feature(fo.name)) {
          const size_t total_w = n_series_eff * static_cast<size_t>(W);
          online_tmp_.resize(total_w);
          for (size_t wi = 0; wi < n_win; ++wi) {
            peak_accums_[slot][wi].finalize_into(fo.name, online_tmp_.data());
            for (int l = 0; l < active_lanes; ++l) {
              const size_t row = base_row + static_cast<size_t>(l);
              double *dst = fo.data.data() + row * row_elems + wi * win_elems;
              for (size_t s = 0; s < n_series_eff; ++s) {
                dst[s] = online_tmp_[s * static_cast<size_t>(W) +
                                     static_cast<size_t>(l)];
              }
            }
          }
        } else {
          const size_t n_comp = static_cast<size_t>(fo.n_components);
          const size_t total_w = n_series_eff * static_cast<size_t>(W);
          online_tmp_.resize(n_comp * total_w);
          for (size_t wi = 0; wi < n_win; ++wi) {
            online_accums_[slot][wi].finalize_into(fo.name, online_tmp_.data(),
                                                   cfg_.feature_params.order);
            for (int l = 0; l < active_lanes; ++l) {
              const size_t row = base_row + static_cast<size_t>(l);
              for (size_t c = 0; c < n_comp; ++c) {
                double *dst = fo.data.data() + row * row_elems +
                              wi * win_elems + c * n_series_eff;
                const double *src = online_tmp_.data() + c * total_w;
                for (size_t s = 0; s < n_series_eff; ++s) {
                  dst[s] =
                      src[s * static_cast<size_t>(W) + static_cast<size_t>(l)];
                }
              }
            }
          }
        }
        mirror_primary(fi, row_elems);
      }
      return;
    }

    const auto &mtimes_slot = pre_.mon_times[static_cast<size_t>(fmi)];
    const double *times_ptr =
        (mtimes_slot.empty() || w_len <= 0 ||
         static_cast<size_t>(w_start) >= mtimes_slot.size())
            ? nullptr
            : (mtimes_slot.data() + w_start);

    if (!cfg_.retain_traces) {
      // Tier-2 without trace retention: spatial reduction was already applied
      // while streaming into worker_ts_bufs_[slot] as (active_lanes, n_series_eff, w_len).
      tvb::FeatureParams fp_post = cfg_.feature_params;
      fp_post.spatial_reduction = tvb::SpatialReduction::None;
      fp_post.roi_indices.clear();
      const size_t w_len_sz = static_cast<size_t>(w_len);
      for (int l = 0; l < active_lanes; ++l) {
        const size_t row = base_row + static_cast<size_t>(l);
        const float *lane_ptr =
            (worker_ts_bufs_[slot].empty() || w_len == 0 || n_series_eff == 0u)
                ? nullptr
                : (worker_ts_bufs_[slot].data() +
                   static_cast<size_t>(l) * n_series_eff * w_len_sz);
        const auto batch = tvb::compute_batch_features_nd<float>(
            lane_ptr, fm.n_voi, n_sp_eff, fm.n_out_modes, w_len,
            pre_.unique_feature_names, fp_post, times_ptr);
        for (size_t fi = 0; fi < slot_feats.size(); ++fi) {
          SweepFeatureOutput &fo = slot_feats[fi];
          const tvb::BatchFeatureOutput &bo = batch[fi];
          if (bo.data.empty()) continue;
          const size_t row_elems = bo.data.size();
          std::memcpy(fo.data.data() + row * row_elems, bo.data.data(),
                      row_elems * sizeof(double));
          if (slot == 0u && fi < result.features.size()) {
            std::memcpy(result.features[fi].data.data() + row * row_elems,
                        bo.data.data(), row_elems * sizeof(double));
          }
        }
      }
      return;
    }

    // Tier-2 with retain_traces == true: transpose one row at a time from
    // mon_data[fmi] to keep worker scratch tiny.
    if (n_series_raw > static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument(
          "SweepWorkerState::finalize_group_features: n_series exceeds int max");
    }
    const SweepMonitorOutput &mo =
        result.monitor_outputs[static_cast<size_t>(fmi)];
    const size_t n_emit_sz = static_cast<size_t>(n_emit);
    const size_t w_start_sz = static_cast<size_t>(w_start);
    const size_t w_len_sz = static_cast<size_t>(w_len);
    auto &row_ts = row_ts_bufs_[slot];
    for (int l = 0; l < active_lanes; ++l) {
      const size_t row = base_row + static_cast<size_t>(l);
      if (w_len > 0 && n_series_raw > 0u) {
        const float *src_row = mo.data.data() + row * n_emit_sz * n_series_raw;
        for (size_t t = 0; t < w_len_sz; ++t) {
          const float *src_t = src_row + (w_start_sz + t) * n_series_raw;
          for (size_t s = 0; s < n_series_raw; ++s) {
            row_ts[s * w_len_sz + t] = src_t[s];
          }
        }
      }
      const auto batch = tvb::compute_batch_features_nd<float>(
          row_ts.empty() ? nullptr : row_ts.data(), fm.n_voi, fm.n_space,
          fm.n_out_modes, w_len, pre_.unique_feature_names,
          cfg_.feature_params, times_ptr);
      for (size_t fi = 0; fi < slot_feats.size(); ++fi) {
        SweepFeatureOutput &fo = slot_feats[fi];
        const tvb::BatchFeatureOutput &bo = batch[fi];
        if (bo.data.empty()) continue;
        const size_t row_elems = bo.data.size();
        std::memcpy(fo.data.data() + row * row_elems, bo.data.data(),
                    row_elems * sizeof(double));
        if (slot == 0u && fi < result.features.size()) {
          std::memcpy(result.features[fi].data.data() + row * row_elems,
                      bo.data.data(), row_elems * sizeof(double));
        }
      }
    }
  }

  void finalize_group_features(size_t base_row, int active_lanes,
                               SweepResult &result) {
    for (size_t slot = 0; slot < pre_.feature_monitor_indices.size(); ++slot) {
      finalize_group_features_for_slot(slot, base_row, active_lanes, result);
    }
  }

  const CompiledNetwork &net_;
  const MonitorPlan &plan_;
  const SweepConfig &cfg_;
  const SweepPrecomputed &pre_;
  tvb::IsaKind exec_isa_{};

  std::vector<SubnetWork> subnets_;
  std::vector<ProjWork> projs_;
  std::vector<std::array<MonitorEngine, W>> mon_engines_;
  std::vector<int> emit_cursors_;
  std::array<uint8_t, W> lane_nonfinite_{};

  // Reusable per-worker scratch (zero steady-state heap allocations).
  std::vector<uint8_t> has_sd_buf_;
  std::vector<double> roi_acc_buf_;
  std::vector<float> roi_tmp_buf_;
  std::vector<float> src_xi_roi_buf_;
  std::vector<float> tgt_x_roi_buf_;
  std::vector<float> roi_c_buf_;
  std::vector<float> roi_c2_buf_;
  std::vector<float> roi_c_scalar_buf_;
  std::vector<float> ps_theta_col_buf_;
  std::vector<float> ps_c0_buf_;
  std::vector<float> diag_ps_buf_;
  std::vector<float> gthr_buf_;
  std::vector<float> xi_tgt_buf_;
  std::vector<float> cx_buf_;
  std::vector<float> cx1_buf_;
  std::vector<float> v_buf_;
  std::vector<float> node_obs_buf_;
  std::vector<float> mon_sample_buf_;
  DrainOutput tmp_drain_;

  // Feature accumulators / scratch (per requested feature monitor slot).
  std::vector<std::vector<tvb::OnlineFeatureAccum<W>>> online_accums_;
  std::vector<std::vector<tvb::OnlinePeakAccum<W>>> peak_accums_;
  std::vector<std::vector<tvb::OnlineCovAccum<W>>> cov_accums_;
  std::vector<std::vector<float>> online_obs_rows_;
  std::vector<std::vector<float>> spatial_obs_rows_;
  std::vector<float> lane_reduced_buf_;
  std::vector<double> online_tmp_;
  std::vector<std::vector<float>> worker_ts_bufs_;
  std::vector<std::vector<float>> row_ts_bufs_;
};

}  // namespace sweep_detail

}  // namespace tvb::ir

#define TVB_SWEEP_HAS_PRECOMPUTED 1
#include "tvb_sweep_vulkan.hpp"
#include "tvb_sweep_metal.hpp"
#include "tvb_sweep_webgpu.hpp"

namespace tvb::ir {

// ---------------------------------------------------------------------------
// SweepRunner
// ---------------------------------------------------------------------------

class SweepRunner {
 public:
  SweepRunner(std::shared_ptr<const CompiledNetwork> net,
              std::shared_ptr<const MonitorPlan> plan, SweepConfig cfg)
      : net_(std::move(net)), cfg_(std::move(cfg)) {
    exec_isa_ = tvb::resolve_executor_isa();
    if (!net_) {
      throw std::invalid_argument("SweepRunner: network must not be null");
    }
    if (plan) {
      if (!plan->network || plan->network->network_hash != net_->network_hash) {
        throw std::invalid_argument(
            "SweepRunner: MonitorPlan does not match CompiledNetwork");
      }
      plan_ = std::move(plan);
    } else {
      plan_ = plan_monitors(net_, {});
    }

    validate_and_prepare();
  }

  std::shared_ptr<const CompiledNetwork> network() const { return net_; }
  std::shared_ptr<const MonitorPlan> monitor_plan() const { return plan_; }
  const SweepConfig &config() const { return cfg_; }
  uint64_t config_hash() const { return config_hash_; }
  uint64_t sweep_experiment_hash() const { return sweep_experiment_hash_; }
  const std::string &device_used() const { return result_.device_used; }
  const std::string &device_name() const { return result_.device_name; }
  bool should_warn_gpu_available() const { return resolved_device_.should_warn_gpu_available; }
  const std::string &available_gpu_name() const {
    return resolved_device_.available_gpu_name;
  }
  SweepDeviceKind available_gpu_kind() const {
    return resolved_device_.available_gpu_kind;
  }

  bool is_done() const {
    BusyGuard guard(busy_);
    return done_.load(std::memory_order_acquire);
  }

  SweepResult result() const {
    BusyGuard guard(busy_);
    return result_;
  }

  SweepResult run(
      const std::function<void()> &check_interrupt_cb = nullptr) {
    BusyGuard guard(busy_);
    run_groups_unlocked(-1, check_interrupt_cb);
    return result_;
  }

  int run_groups(int max_groups = 1,
                 const std::function<void()> &check_interrupt_cb = nullptr) {
    BusyGuard guard(busy_);
    return run_groups_unlocked(max_groups, check_interrupt_cb);
  }

  void reset() {
    BusyGuard guard(busy_);
    std::fill(completed_groups_.begin(), completed_groups_.end(), uint8_t{0});
    result_.n_completed = 0;
    result_.gpu_hybrid_feature_readback = false;
    std::fill(result_.had_non_finite.begin(), result_.had_non_finite.end(),
              uint8_t{0});
    done_.store(false, std::memory_order_release);
    for (auto &mo : result_.monitor_outputs) {
      if (mo.retained) {
        std::fill(mo.data.begin(), mo.data.end(), 0.0f);
      }
    }
    const double nan_v = tvb::quiet_nan();
    for (auto &fo : result_.features) {
      std::fill(fo.data.begin(), fo.data.end(), nan_v);
    }
    for (auto &mf : result_.monitor_features) {
      for (auto &fo : mf) {
        std::fill(fo.data.begin(), fo.data.end(), nan_v);
      }
    }
  }

  SweepCheckpoint snapshot() const {
    BusyGuard guard(busy_);
    SweepCheckpoint ckpt;
    ckpt.format_version = SweepCheckpoint::kFormatVersion;
    ckpt.network_hash = net_->network_hash;
    ckpt.plan_hash = plan_->plan_hash;
    ckpt.config_hash = config_hash_;
    ckpt.sweep_experiment_hash = sweep_experiment_hash_;
    ckpt.n_sweep = cfg_.n_sweep;
    ckpt.n_completed = result_.n_completed;
    ckpt.width = cfg_.width;
    ckpt.n_steps = cfg_.n_steps;
    ckpt.retain_traces = cfg_.retain_traces;
    ckpt.feature_monitor_idx = cfg_.feature_monitor_idx;
    ckpt.feature_monitor_indices = pre_.feature_monitor_indices;
    ckpt.completed_groups = completed_groups_;
    ckpt.had_non_finite = result_.had_non_finite;
    ckpt.stft_token_shape = result_.stft_token_shape;
    ckpt.monitor_stft_token_shapes = result_.monitor_stft_token_shapes;

    ckpt.mon_data.resize(result_.monitor_outputs.size());
    for (size_t m = 0; m < result_.monitor_outputs.size(); ++m) {
      ckpt.mon_data[m] = result_.monitor_outputs[m].data;
    }

    auto pack_feats = [](const std::vector<SweepFeatureOutput> &src) {
      std::vector<SweepFeatureCheckpoint> dst(src.size());
      for (size_t f = 0; f < src.size(); ++f) {
        dst[f].name = src[f].name;
        dst[f].n_components = src[f].n_components;
        dst[f].n_freq = src[f].n_freq;
        dst[f].n_space = src[f].n_space;
        dst[f].n_windows = src[f].n_windows;
        dst[f].has_windows = src[f].has_windows;
        dst[f].n_tokens = src[f].n_tokens;
        dst[f].d_tok = src[f].d_tok;
        dst[f].is_multi_component = src[f].is_multi_component;
        dst[f].is_psd_raw = src[f].is_psd_raw;
        dst[f].is_stft_tokens = src[f].is_stft_tokens;
        dst[f].data = src[f].data;
      }
      return dst;
    };

    ckpt.features = pack_feats(result_.features);
    ckpt.feature_freqs = result_.feature_freqs;
    ckpt.monitor_features.resize(result_.monitor_features.size());
    for (size_t slot = 0; slot < result_.monitor_features.size(); ++slot) {
      ckpt.monitor_features[slot] = pack_feats(result_.monitor_features[slot]);
    }
    ckpt.monitor_feature_freqs = result_.monitor_feature_freqs;
    return ckpt;
  }

  // Validates the entire checkpoint BEFORE mutating any member of SweepRunner.
  void restore(const SweepCheckpoint &ckpt) {
    BusyGuard guard(busy_);
    if (ckpt.format_version != SweepCheckpoint::kFormatVersion) {
      throw std::invalid_argument(
          "SweepRunner::restore: unsupported format_version");
    }
    if (ckpt.network_hash != net_->network_hash) {
      throw std::invalid_argument(
          "SweepRunner::restore: network_hash mismatch");
    }
    if (ckpt.plan_hash != plan_->plan_hash) {
      throw std::invalid_argument("SweepRunner::restore: plan_hash mismatch");
    }
    if (ckpt.config_hash != config_hash_) {
      throw std::invalid_argument(
          "SweepRunner::restore: config_hash mismatch");
    }
    if (ckpt.sweep_experiment_hash != sweep_experiment_hash_) {
      throw std::invalid_argument(
          "SweepRunner::restore: sweep_experiment_hash mismatch");
    }
    if (ckpt.n_sweep != cfg_.n_sweep) {
      throw std::invalid_argument("SweepRunner::restore: n_sweep mismatch");
    }
    if (ckpt.width != cfg_.width) {
      throw std::invalid_argument("SweepRunner::restore: width mismatch");
    }
    if (ckpt.n_steps != cfg_.n_steps) {
      throw std::invalid_argument("SweepRunner::restore: n_steps mismatch");
    }
    if (ckpt.retain_traces != cfg_.retain_traces) {
      throw std::invalid_argument(
          "SweepRunner::restore: retain_traces mismatch");
    }
    if (ckpt.completed_groups.size() != completed_groups_.size()) {
      throw std::invalid_argument(
          "SweepRunner::restore: completed_groups size mismatch");
    }
    if (ckpt.had_non_finite.size() != result_.had_non_finite.size()) {
      throw std::invalid_argument(
          "SweepRunner::restore: had_non_finite size mismatch");
    }
    for (uint8_t b : ckpt.had_non_finite) {
      if (b > 1u) {
        throw std::invalid_argument(
            "SweepRunner::restore: invalid had_non_finite bit");
      }
    }
    if (ckpt.stft_token_shape != result_.stft_token_shape ||
        ckpt.monitor_stft_token_shapes != result_.monitor_stft_token_shapes) {
      throw std::invalid_argument(
          "SweepRunner::restore: stft_token_shape mismatch");
    }

    int expected_completed = 0;
    for (size_t g = 0; g < ckpt.completed_groups.size(); ++g) {
      if (ckpt.completed_groups[g] > 1u) {
        throw std::invalid_argument(
            "SweepRunner::restore: invalid completed_groups bit");
      }
      if (ckpt.completed_groups[g] == 1u) {
        expected_completed += group_active_lanes(g);
      }
    }
    if (ckpt.n_completed != expected_completed) {
      throw std::invalid_argument(
          "SweepRunner::restore: n_completed inconsistent with completed_groups");
    }

    if (ckpt.mon_data.size() != result_.monitor_outputs.size()) {
      throw std::invalid_argument(
          "SweepRunner::restore: monitor count mismatch");
    }
    for (size_t m = 0; m < ckpt.mon_data.size(); ++m) {
      if (ckpt.mon_data[m].size() != result_.monitor_outputs[m].data.size()) {
        throw std::invalid_argument(
            "SweepRunner::restore: monitor data size mismatch");
      }
    }

    if (ckpt.feature_monitor_indices != pre_.feature_monitor_indices) {
      throw std::invalid_argument(
          "SweepRunner::restore: feature_monitor_indices mismatch");
    }
    auto check_feat_vec = [](const std::vector<SweepFeatureCheckpoint> &src,
                             const std::vector<SweepFeatureOutput> &dst) {
      if (src.size() != dst.size()) {
        throw std::invalid_argument(
            "SweepRunner::restore: feature count mismatch");
      }
      for (size_t f = 0; f < src.size(); ++f) {
        const auto &src_f = src[f];
        const auto &dst_f = dst[f];
        if (src_f.name != dst_f.name ||
            src_f.n_components != dst_f.n_components ||
            src_f.n_freq != dst_f.n_freq ||
            src_f.n_space != dst_f.n_space ||
            src_f.n_windows != dst_f.n_windows ||
            src_f.has_windows != dst_f.has_windows ||
            src_f.n_tokens != dst_f.n_tokens ||
            src_f.d_tok != dst_f.d_tok ||
            src_f.is_multi_component != dst_f.is_multi_component ||
            src_f.is_psd_raw != dst_f.is_psd_raw ||
            src_f.is_stft_tokens != dst_f.is_stft_tokens ||
            src_f.data.size() != dst_f.data.size()) {
          throw std::invalid_argument(
              "SweepRunner::restore: feature metadata or size mismatch");
        }
      }
    };

    check_feat_vec(ckpt.features, result_.features);
    if (!result_.features.empty() &&
        ckpt.feature_monitor_idx != cfg_.feature_monitor_idx) {
      throw std::invalid_argument(
          "SweepRunner::restore: feature_monitor_idx mismatch");
    }
    if (ckpt.feature_freqs.size() != result_.feature_freqs.size()) {
      throw std::invalid_argument(
          "SweepRunner::restore: feature_freqs size mismatch");
    }
    auto check_freqs_equal = [](const std::vector<double> &a,
                                const std::vector<double> &b,
                                const char *msg) {
      for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || a[i] != b[i]) {
          throw std::invalid_argument(msg);
        }
      }
    };
    check_freqs_equal(ckpt.feature_freqs, result_.feature_freqs,
                      "SweepRunner::restore: feature_freqs value mismatch");
    if (ckpt.monitor_features.size() != result_.monitor_features.size()) {
      throw std::invalid_argument(
          "SweepRunner::restore: monitor_features slot count mismatch");
    }
    for (size_t slot = 0; slot < ckpt.monitor_features.size(); ++slot) {
      check_feat_vec(ckpt.monitor_features[slot],
                     result_.monitor_features[slot]);
    }
    if (!ckpt.features.empty() && !ckpt.monitor_features.empty()) {
      if (ckpt.features.size() != ckpt.monitor_features[0].size()) {
        throw std::invalid_argument(
            "SweepRunner::restore: features count disagrees with monitor_features[0]");
      }
      for (size_t f = 0; f < ckpt.features.size(); ++f) {
        const auto &a = ckpt.features[f].data;
        const auto &b = ckpt.monitor_features[0][f].data;
        if (a.size() != b.size()) {
          throw std::invalid_argument(
              "SweepRunner::restore: features size disagrees with monitor_features[0]");
        }
        for (size_t k = 0; k < a.size(); ++k) {
          const bool both_nan = std::isnan(a[k]) && std::isnan(b[k]);
          if (!both_nan && a[k] != b[k]) {
            throw std::invalid_argument(
                "SweepRunner::restore: features data disagrees with monitor_features[0]");
          }
        }
      }
    }
    if (ckpt.monitor_feature_freqs.size() !=
        result_.monitor_feature_freqs.size()) {
      throw std::invalid_argument(
          "SweepRunner::restore: monitor_feature_freqs slot count mismatch");
    }
    for (size_t slot = 0; slot < ckpt.monitor_feature_freqs.size(); ++slot) {
      if (ckpt.monitor_feature_freqs[slot].size() !=
          result_.monitor_feature_freqs[slot].size()) {
        throw std::invalid_argument(
            "SweepRunner::restore: monitor_feature_freqs size mismatch");
      }
      check_freqs_equal(
          ckpt.monitor_feature_freqs[slot], result_.monitor_feature_freqs[slot],
          "SweepRunner::restore: monitor_feature_freqs value mismatch");
    }

    // Stage copies before mutating any member (atomic commit).
    auto next_completed_groups = ckpt.completed_groups;
    auto next_had_non_finite = ckpt.had_non_finite;
    auto next_mon_data = ckpt.mon_data;
    std::vector<std::vector<double>> next_feat_data(ckpt.features.size());
    for (size_t f = 0; f < ckpt.features.size(); ++f) {
      next_feat_data[f] = ckpt.features[f].data;
    }
    auto next_feature_freqs = ckpt.feature_freqs;
    std::vector<std::vector<std::vector<double>>> next_mfeat_data(
        ckpt.monitor_features.size());
    for (size_t slot = 0; slot < ckpt.monitor_features.size(); ++slot) {
      next_mfeat_data[slot].resize(ckpt.monitor_features[slot].size());
      for (size_t f = 0; f < ckpt.monitor_features[slot].size(); ++f) {
        next_mfeat_data[slot][f] = ckpt.monitor_features[slot][f].data;
      }
    }
    auto next_mfeat_freqs = ckpt.monitor_feature_freqs;

    // All checks and allocations passed; commit non-throwingly.
    completed_groups_ = std::move(next_completed_groups);
    result_.had_non_finite = std::move(next_had_non_finite);
    result_.n_completed = ckpt.n_completed;
    for (size_t m = 0; m < next_mon_data.size(); ++m) {
      result_.monitor_outputs[m].data = std::move(next_mon_data[m]);
    }
    for (size_t f = 0; f < next_feat_data.size(); ++f) {
      result_.features[f].data = std::move(next_feat_data[f]);
    }
    result_.feature_freqs = std::move(next_feature_freqs);
    for (size_t slot = 0; slot < next_mfeat_data.size(); ++slot) {
      for (size_t f = 0; f < next_mfeat_data[slot].size(); ++f) {
        result_.monitor_features[slot][f].data =
            std::move(next_mfeat_data[slot][f]);
      }
    }
    result_.monitor_feature_freqs = std::move(next_mfeat_freqs);
    done_.store(result_.n_completed == cfg_.n_sweep, std::memory_order_release);
  }

 private:
  struct BusyGuard {
    std::atomic<bool> &flag;
    explicit BusyGuard(std::atomic<bool> &f) : flag(f) {
      if (flag.exchange(true, std::memory_order_acq_rel)) {
        throw std::runtime_error(
            "SweepRunner is already executing (concurrent or re-entrant call rejected)");
      }
    }
    ~BusyGuard() { flag.store(false, std::memory_order_release); }
    BusyGuard(const BusyGuard &) = delete;
    BusyGuard &operator=(const BusyGuard &) = delete;
  };

  int run_groups_unlocked(int max_groups,
                          const std::function<void()> &check_interrupt_cb) {
    std::vector<size_t> groups_to_run;
    for (size_t g = 0; g < completed_groups_.size(); ++g) {
      if (completed_groups_[g] == 0u) {
        groups_to_run.push_back(g);
        if (max_groups > 0 &&
            groups_to_run.size() >= static_cast<size_t>(max_groups)) {
          break;
        }
      }
    }
    if (groups_to_run.empty()) {
      return 0;
    }

    auto finish_gpu = [&]() {
      done_.store(result_.n_completed == cfg_.n_sweep,
                  std::memory_order_release);
      return static_cast<int>(groups_to_run.size());
    };
    if (resolved_device_.device.kind == SweepDeviceKind::Vulkan) {
      execute_vulkan_groups(*net_, *plan_, cfg_, pre_, resolved_device_,
                            groups_to_run, completed_groups_, result_,
                            check_interrupt_cb);
      return finish_gpu();
    }
    if (resolved_device_.device.kind == SweepDeviceKind::Metal) {
      metal::execute_metal_groups(*net_, *plan_, cfg_, pre_, resolved_device_,
                                  groups_to_run, completed_groups_, result_,
                                  check_interrupt_cb);
      return finish_gpu();
    }
    if (resolved_device_.device.kind == SweepDeviceKind::WebGPU) {
      webgpu::execute_webgpu_groups(*net_, *plan_, cfg_, pre_, resolved_device_,
                                    groups_to_run, completed_groups_, result_,
                                    check_interrupt_cb);
      return finish_gpu();
    }

    switch (cfg_.width) {
      case 1:
        execute_groups<1>(groups_to_run, check_interrupt_cb);
        break;
      case 4:
        execute_groups<4>(groups_to_run, check_interrupt_cb);
        break;
      case 8:
        execute_groups<8>(groups_to_run, check_interrupt_cb);
        break;
      case 16:
        execute_groups<16>(groups_to_run, check_interrupt_cb);
        break;
      default:
        throw std::invalid_argument("SweepRunner: unsupported SIMD width");
    }
    return static_cast<int>(groups_to_run.size());
  }

  int group_active_lanes(size_t g) const {
    const size_t base = g * static_cast<size_t>(cfg_.width);
    const size_t rem = static_cast<size_t>(cfg_.n_sweep) - base;
    return static_cast<int>(
        std::min<size_t>(static_cast<size_t>(cfg_.width), rem));
  }

  uint64_t compute_config_hash() const {
    detail::Fnv1a64 h;
    h.update_i32(static_cast<int32_t>(cfg_.n_sweep));
    h.update_i32(static_cast<int32_t>(cfg_.width));
    h.update_i32(static_cast<int32_t>(cfg_.n_steps));
    h.update_u64(cfg_.seed);
    h.update_u32(cfg_.has_seed ? 1u : 0u);
    h.update_u64(static_cast<uint64_t>(cfg_.row_seeds.size()));
    for (uint64_t rs : cfg_.row_seeds) h.update_u64(rs);
    h.update_u32(cfg_.shared_noise ? 1u : 0u);
    h.update_u32(cfg_.retain_traces ? 1u : 0u);
    h.update_i32(static_cast<int32_t>(cfg_.feature_monitor_idx));
    h.update_u64(static_cast<uint64_t>(pre_.feature_monitor_indices.size()));
    for (int fmi : pre_.feature_monitor_indices) {
      h.update_i32(static_cast<int32_t>(fmi));
    }
    h.update_u64(static_cast<uint64_t>(cfg_.feature_names.size()));
    for (const std::string &fn : cfg_.feature_names) {
      h.update_str(fn);
    }
    h.update_f64(cfg_.feature_params.fs);
    h.update_i32(static_cast<int32_t>(cfg_.feature_params.bins));
    h.update_i32(static_cast<int32_t>(cfg_.feature_params.order));
    h.update_u32(cfg_.feature_params.has_band ? 1u : 0u);
    h.update_f64(cfg_.feature_params.lo);
    h.update_f64(cfg_.feature_params.hi);
    h.update_f64(cfg_.feature_params.burn_in_ms);
    h.update_u64(static_cast<uint64_t>(cfg_.feature_params.windows_ms.size()));
    for (const auto &win : cfg_.feature_params.windows_ms) {
      h.update_f64(win.first);
      h.update_f64(win.second);
    }
    h.update_f64(cfg_.feature_params.peak_threshold);
    h.update_f64(cfg_.feature_params.peak_min_distance_ms);
    h.update_u64(static_cast<uint64_t>(cfg_.feature_params.sc_tril.size()));
    for (double sc_v : cfg_.feature_params.sc_tril) h.update_f64(sc_v);
    h.update_i32(static_cast<int32_t>(cfg_.feature_params.fcd_win_samples));
    h.update_i32(static_cast<int32_t>(cfg_.feature_params.fcd_step_samples));
    h.update_i32(static_cast<int32_t>(cfg_.feature_params.stft_win_samples));
    h.update_i32(static_cast<int32_t>(cfg_.feature_params.stft_hop_samples));
    h.update_f64(cfg_.feature_params.stft_f_max_hz);
    h.update_f64(cfg_.feature_params.fc_shrinkage);
    h.update_i32(static_cast<int32_t>(cfg_.feature_params.welch_nperseg));
    h.update_i32(static_cast<int32_t>(cfg_.feature_params.welch_noverlap));
    h.update_u32(cfg_.feature_params.welch_log ? 1u : 0u);
    h.update_f64(cfg_.feature_params.soft_peak_temp);
    h.update_i32(static_cast<int32_t>(cfg_.feature_params.spatial_reduction));
    h.update_u64(static_cast<uint64_t>(cfg_.feature_params.roi_indices.size()));
    for (int32_t ridx : cfg_.feature_params.roi_indices) h.update_i32(ridx);
    h.update_u64(static_cast<uint64_t>(cfg_.feature_t_start));
    h.update_u64(static_cast<uint64_t>(cfg_.feature_t_end));
    h.update_u64(static_cast<uint64_t>(cfg_.initial_states.size()));
    for (const auto &ic : cfg_.initial_states) {
      h.update_u64(static_cast<uint64_t>(ic.size()));
      for (float v : ic) h.update_f32(v);
    }
    h.update_u64(static_cast<uint64_t>(cfg_.overrides.size()));
    for (const SweepOverrideSpec &ov : cfg_.overrides) {
      h.update_i32(static_cast<int32_t>(ov.target));
      h.update_i32(static_cast<int32_t>(ov.index));
      h.update_i32(static_cast<int32_t>(ov.param_idx));
      h.update_i32(static_cast<int32_t>(ov.node_idx));
      h.update_i32(static_cast<int32_t>(ov.stim_idx));
      h.update_u64(static_cast<uint64_t>(ov.values.size()));
      for (float v : ov.values) h.update_f32(v);
    }
    return h.digest();
  }

  uint64_t compute_full_sweep_experiment_hash() const {
    detail::Fnv1a64 h;
    h.update_u64(compute_sweep_experiment_hash(*net_));
    h.update_u64(plan_->plan_hash);
    for (const CompiledMonitor &cm : plan_->monitors) {
      h.update_u32(cm.obsnoise.has_mt_state ? 1u : 0u);
      if (cm.obsnoise.has_mt_state) {
        for (uint32_t kw : cm.obsnoise.mt_state.key) h.update_u32(kw);
        h.update_i32(static_cast<int32_t>(cm.obsnoise.mt_state.pos));
        h.update_i32(static_cast<int32_t>(cm.obsnoise.mt_state.has_gauss));
        h.update_f64(cm.obsnoise.mt_state.cached_gauss);
      }
      h.update_u64(static_cast<uint64_t>(cm.obsnoise.init_eta.size()));
      for (double e : cm.obsnoise.init_eta) h.update_f64(e);
    }
    h.update_u64(config_hash_);
    return h.digest();
  }

 public:
  size_t estimate_worker_bytes() const {
    const size_t W = static_cast<size_t>(cfg_.width);
    size_t total = 0u;
    auto add_bytes = [&](size_t bytes) {
      total = sweep_detail::checked_add(
          total, bytes, "SweepRunner: worker_scratch_budget total bytes");
    };

    // 1. SubnetWork allocations
    for (size_t s = 0; s < net_->subnets.size(); ++s) {
      const CompiledSubnet &sn = net_->subnets[s];
      const size_t node_modes = detail::checked_mul(
          static_cast<size_t>(sn.n_nodes), static_cast<size_t>(sn.n_modes),
          "SweepRunner: budget node_modes");
      const size_t hist_node_modes = detail::checked_mul(
          static_cast<size_t>(sn.hist_n_nodes), static_cast<size_t>(sn.n_modes),
          "SweepRunner: budget hist_node_modes");
      const size_t state_w = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(sn.n_svar), node_modes,
                              "SweepRunner: budget state"),
          W, "SweepRunner: budget state_w");
      const size_t state_bytes = detail::checked_mul(
          state_w, sizeof(float), "SweepRunner: budget state_bytes");
      // x, dx, xi, dxi, stim_dx (+ rk_k2, rk_k3, rk_k4 for RK4)
      const size_t n_state_bufs =
          (sn.integrator == IntegratorKind::RK4) ? 8u : 5u;
      add_bytes(detail::checked_mul(n_state_bufs, state_bytes,
                                    "SweepRunner: budget subnet states"));

      const size_t c_w = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(sn.n_cvar), node_modes,
                              "SweepRunner: budget c"),
          W, "SweepRunner: budget c_w");
      const size_t n_c_bufs =
          1u + (pre_.net_can_2step_csr ? 1u : 0u) +
          (pre_.has_pre_step_afferent_mon ? 1u : 0u) +
          (pre_.has_post_step_afferent_mon ? 1u : 0u);
      add_bytes(detail::checked_mul(
          detail::checked_mul(n_c_bufs, c_w, "SweepRunner: budget c bufs"),
          sizeof(float), "SweepRunner: budget c bytes"));

      const size_t p_w = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(sn.n_nodes),
                              static_cast<size_t>(sn.n_parm),
                              "SweepRunner: budget p"),
          W, "SweepRunner: budget p_w");
      add_bytes(detail::checked_mul(p_w, sizeof(float),
                                    "SweepRunner: budget p bytes"));

      if (pre_.subnet_has_derived[s] != 0u) {
        const size_t d_w = detail::checked_mul(
            static_cast<size_t>(pre_.subnet_derived_size[s]), W,
            "SweepRunner: budget derived_w");
        add_bytes(detail::checked_mul(d_w, sizeof(float),
                                      "SweepRunner: budget derived bytes"));
      }

      const uint32_t h_cap =
          pre_.eff_H_cap.empty() ? sn.H_cap : pre_.eff_H_cap[s];
      const size_t ring_w = detail::checked_mul(
          detail::checked_mul(
              detail::checked_mul(sn.hist_cvars.size(), hist_node_modes,
                                  "SweepRunner: budget ring cvars"),
              static_cast<size_t>(h_cap), "SweepRunner: budget ring H_cap"),
          W, "SweepRunner: budget ring_w");
      add_bytes(detail::checked_mul(ring_w, sizeof(float),
                                    "SweepRunner: budget ring bytes"));

      add_bytes(detail::checked_mul(
          detail::checked_mul(sn.stimuli.size(), W,
                              "SweepRunner: budget stim_scale"),
          sizeof(float), "SweepRunner: budget stim_scale bytes"));

      if (sn.has_local_coupling) {
        const size_t n_lc = std::max(
            sn.lc_sources.size(),
            static_cast<size_t>(std::max(0, sn.n_lc_channels)));
        const size_t nmw = detail::checked_mul(node_modes, W,
                                               "SweepRunner: budget lc nmw");
        add_bytes(detail::checked_mul(
            detail::checked_mul(1u + n_lc, nmw, "SweepRunner: budget lc elems"),
            sizeof(float), "SweepRunner: budget lc bytes"));
      }

      // Inline std::array<tvb::NumPyMT19937, W> mt_lanes always lives in SubnetWork.
      add_bytes(detail::checked_mul(W, sizeof(tvb::NumPyMT19937),
                                    "SweepRunner: budget subnet mt_lanes"));
      const bool noise_active = (pre_.subnet_noise_active[s] != 0u);
      if (noise_active) {
        add_bytes(state_bytes);  // noise_buf
        if (pre_.subnet_has_nsig_ov[s] != 0u) {
          add_bytes(detail::checked_mul(
              static_cast<size_t>(sn.n_svar) * node_modes,
              detail::checked_mul(W, sizeof(double),
                                  "SweepRunner: budget g_base_w elem"),
              "SweepRunner: budget g_base_w"));
        } else {
          add_bytes(detail::checked_mul(
              detail::checked_mul(static_cast<size_t>(sn.n_svar), node_modes,
                                  "SweepRunner: budget g_base"),
              sizeof(double), "SweepRunner: budget g_base bytes"));
        }
        if (sn.noise.ntau > 0.0) {
          const size_t ou_w = detail::checked_mul(
              detail::checked_mul(static_cast<size_t>(sn.n_int_svar),
                                  node_modes, "SweepRunner: budget ou"),
              W, "SweepRunner: budget ou_w");
          add_bytes(detail::checked_mul(ou_w, sizeof(double),
                                        "SweepRunner: budget ou bytes"));
        } else if (pre_.subnet_has_nsig_ov[s] == 0u) {
          add_bytes(detail::checked_mul(
              detail::checked_mul(static_cast<size_t>(sn.n_svar), node_modes,
                                  "SweepRunner: budget g_white_f32"),
              sizeof(float), "SweepRunner: budget g_white_f32 bytes"));
        }
      }
    }

    // 2. ProjWork & per-worker coupling scratch allocations
    size_t max_ps_scratch = 0u;
    for (size_t pi = 0; pi < net_->projections.size(); ++pi) {
      const CompiledProjection &p = net_->projections[pi];
      const size_t n_cfp = std::max<size_t>(8u, p.coupling_params.size());
      add_bytes(detail::checked_mul(
          detail::checked_mul(n_cfp, W, "SweepRunner: budget proj cfp"),
          sizeof(float), "SweepRunner: budget proj cfp bytes"));
      if (pi < pre_.proj_cv_ovs.size() && !pre_.proj_cv_ovs[pi].empty()) {
        const size_t n_edges = p.weights.size();
        add_bytes(detail::checked_mul(
            detail::checked_mul(n_edges, W, "SweepRunner: budget idelays_w"),
            sizeof(uint32_t), "SweepRunner: budget idelays_w bytes"));
      }
      if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
        const CompiledSubnet &src =
            net_->subnets[static_cast<size_t>(p.src_subnet)];
        const size_t nm = detail::checked_mul(
            static_cast<size_t>(std::max(0, p.n_csr_rows)),
            static_cast<size_t>(std::max(1, src.n_modes)),
            "SweepRunner: budget ps nm");
        const size_t b = detail::checked_mul(
            detail::checked_mul(size_t{3u}, nm, "SweepRunner: budget ps bufs"),
            sizeof(float), "SweepRunner: budget ps bytes");
        if (b > max_ps_scratch) max_ps_scratch = b;
      }
    }
    add_bytes(max_ps_scratch);

    // 3. W * MonitorEngine internal stocks & accumulators
    for (size_t mi = 0; mi < plan_->monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan_->monitors[mi];
      const size_t sample_elems = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(cm.n_voi),
                              static_cast<size_t>(cm.n_space),
                              "SweepRunner: budget mon sample"),
          static_cast<size_t>(cm.n_out_modes),
          "SweepRunner: budget mon sample");
      const size_t src_elems = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(cm.n_voi),
                              static_cast<size_t>(cm.src_n_nodes),
                              "SweepRunner: budget mon src"),
          static_cast<size_t>(cm.n_out_modes),
          "SweepRunner: budget mon src");
      size_t per_lane_bytes = 0u;
      if (detail::is_bold_monitor(cm.kind)) {
        const size_t interim_b = detail::checked_mul(
            detail::checked_mul(static_cast<size_t>(cm.interim_istep),
                                src_elems, "SweepRunner: budget bold interim"),
            sizeof(double), "SweepRunner: budget bold interim bytes");
        const size_t hrf_b = detail::checked_mul(
            detail::checked_mul(cm.hrf_kernel.size(), src_elems,
                                "SweepRunner: budget bold hrf"),
            sizeof(double), "SweepRunner: budget bold hrf bytes");
        const size_t emit_b = detail::checked_mul(
            sample_elems, sizeof(float), "SweepRunner: budget bold emit bytes");
        per_lane_bytes = sweep_detail::checked_add(
            sweep_detail::checked_add(interim_b, hrf_b,
                                      "SweepRunner: budget bold sum"),
            emit_b, "SweepRunner: budget bold sum");
        if (cm.kind == MonitorKind::BoldRegionROI) {
          per_lane_bytes = sweep_detail::checked_add(
              per_lane_bytes,
              detail::checked_mul(sample_elems, sizeof(double),
                                  "SweepRunner: budget bold roi_acc"),
              "SweepRunner: budget bold roi sum");
        }
      } else if (cm.kind == MonitorKind::BalloonWindkessel) {
        const size_t n_sp = static_cast<size_t>(cm.n_space);
        per_lane_bytes = sweep_detail::checked_add(
            detail::checked_mul(
                detail::checked_mul(size_t{2u}, n_sp, "SweepRunner: budget bw"),
                sizeof(BwNodeState), "SweepRunner: budget bw nodes"),
            detail::checked_mul(n_sp, sizeof(float),
                                "SweepRunner: budget bw emit"),
            "SweepRunner: budget bw sum");
      } else if (detail::is_projection_monitor(cm.kind)) {
        const size_t out_elems = detail::checked_mul(
            static_cast<size_t>(cm.n_voi), static_cast<size_t>(cm.n_sensors),
            "SweepRunner: budget proj out_elems");
        size_t n_dvecs = 2u;  // accum + sample_buf
        const bool has_obs_rng =
            (cm.obsnoise.rng_kind != RngKind::None) ||
            !pre_.mon_obsnoise_scale_ovs[mi].empty();
        if (cm.obsnoise.kind != NoiseKind::None && has_obs_rng) {
          n_dvecs += 1u;  // noise_z_buf
          if (cm.obsnoise.ntau > 0.0) n_dvecs += 1u;  // ou_eta
        }
        per_lane_bytes = sweep_detail::checked_add(
            sweep_detail::checked_add(
                detail::checked_mul(
                    detail::checked_mul(n_dvecs, out_elems,
                                        "SweepRunner: budget proj dvecs"),
                    sizeof(double), "SweepRunner: budget proj double bytes"),
                detail::checked_mul(out_elems, sizeof(float),
                                    "SweepRunner: budget proj emit"),
                "SweepRunner: budget proj sum"),
            sizeof(tvb::NumPyMT19937), "SweepRunner: budget proj mt_rng");
      } else if ((cm.kind == MonitorKind::TemporalAverage ||
                  cm.kind == MonitorKind::GlobalAverage ||
                  cm.kind == MonitorKind::SpatialAverage ||
                  cm.kind == MonitorKind::AfferentCouplingTemporalAverage) &&
                 cm.sample_mode != SampleMode::Point) {
        const size_t emit_b = detail::checked_mul(
            sample_elems, sizeof(float), "SweepRunner: budget win emit");
        if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
          const size_t stock_b = detail::checked_mul(
              detail::checked_mul(static_cast<size_t>(cm.istep), sample_elems,
                                  "SweepRunner: budget classic_stock"),
              sizeof(float), "SweepRunner: budget classic_stock bytes");
          per_lane_bytes = sweep_detail::checked_add(
              stock_b, emit_b, "SweepRunner: budget win sum");
        } else {
          const size_t acc_b = detail::checked_mul(
              sample_elems, sizeof(double), "SweepRunner: budget win accum");
          per_lane_bytes = sweep_detail::checked_add(
              acc_b, emit_b, "SweepRunner: budget win sum");
        }
      }
      if (per_lane_bytes > 0u) {
        add_bytes(detail::checked_mul(W, per_lane_bytes,
                                      "SweepRunner: budget W * mon_engine"));
      }
    }

    // 3b. Per-worker ROI / surface / monitor scratch buffers
    size_t max_roi_acc_bytes = 0u;
    size_t max_roi_tmp_bytes = 0u;
    size_t max_src_xi_roi_bytes = 0u;
    for (const CompiledSubnet &sn : net_->subnets) {
      if (sn.has_surface_map && sn.n_rois > 0) {
        const size_t roi_mw = detail::checked_mul(
            detail::checked_mul(static_cast<size_t>(sn.n_rois),
                                static_cast<size_t>(sn.n_modes),
                                "SweepRunner: budget roi_acc"),
            W, "SweepRunner: budget roi_acc_w");
        const size_t b = detail::checked_mul(
            roi_mw, sizeof(double), "SweepRunner: budget roi_acc bytes");
        if (b > max_roi_acc_bytes) max_roi_acc_bytes = b;
      }
      if (sn.hist_space == SpaceKind::RoiPooled && sn.hist_n_nodes > 0) {
        const size_t h_mw = detail::checked_mul(
            detail::checked_mul(static_cast<size_t>(sn.hist_n_nodes),
                                static_cast<size_t>(sn.n_modes),
                                "SweepRunner: budget roi_tmp"),
            W, "SweepRunner: budget roi_tmp_w");
        const size_t b = detail::checked_mul(
            h_mw, sizeof(float), "SweepRunner: budget roi_tmp bytes");
        if (b > max_roi_tmp_bytes) max_roi_tmp_bytes = b;
        if (net_->coupling_schedule == CouplingStageMode::PerStage &&
            !sn.hist_cvars.empty()) {
          const size_t sb = detail::checked_mul(
              sn.hist_cvars.size(), b, "SweepRunner: budget src_xi_roi bytes");
          if (sb > max_src_xi_roi_bytes) max_src_xi_roi_bytes = sb;
        }
      }
    }
    add_bytes(max_roi_acc_bytes);
    add_bytes(max_roi_tmp_bytes);
    add_bytes(max_src_xi_roi_bytes);

    size_t max_tgt_x_roi_bytes = 0u;
    size_t max_roi_c_bytes = 0u;
    for (const CompiledProjection &p : net_->projections) {
      const CompiledSubnet &tgt =
          net_->subnets[static_cast<size_t>(p.tgt_subnet)];
      if (p.has_pre && p.tgt_state_space == SpaceKind::RoiPooled &&
          tgt.n_rois > 0) {
        const size_t b = detail::checked_mul(
            detail::checked_mul(
                detail::checked_mul(static_cast<size_t>(tgt.n_rois),
                                    static_cast<size_t>(tgt.n_modes),
                                    "SweepRunner: budget tgt_x_roi"),
                W, "SweepRunner: budget tgt_x_roi_w"),
            sizeof(float), "SweepRunner: budget tgt_x_roi bytes");
        if (b > max_tgt_x_roi_bytes) max_tgt_x_roi_bytes = b;
      }
      if (p.csr_row_space == SpaceKind::RoiPooled && p.n_csr_rows > 0) {
        const size_t b = detail::checked_mul(
            detail::checked_mul(
                detail::checked_mul(static_cast<size_t>(p.n_csr_rows),
                                    static_cast<size_t>(tgt.n_modes),
                                    "SweepRunner: budget roi_c"),
                W, "SweepRunner: budget roi_c_w"),
            sizeof(float), "SweepRunner: budget roi_c bytes");
        if (b > max_roi_c_bytes) max_roi_c_bytes = b;
      }
    }
    add_bytes(max_tgt_x_roi_bytes);
    add_bytes(pre_.net_can_2step_csr
                  ? detail::checked_mul(size_t{2u}, max_roi_c_bytes,
                                        "SweepRunner: budget roi_c+roi_c2")
                  : max_roi_c_bytes);

    size_t max_node_obs_bytes = 0u;
    size_t max_mon_sample_bytes = 0u;
    for (const CompiledMonitor &cm : plan_->monitors) {
      const size_t sample_elems = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(cm.n_voi),
                              static_cast<size_t>(cm.n_space),
                              "SweepRunner: budget mon scratch sample"),
          static_cast<size_t>(cm.n_out_modes),
          "SweepRunner: budget mon scratch sample");
      const size_t src_elems = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(cm.n_voi),
                              static_cast<size_t>(cm.src_n_nodes),
                              "SweepRunner: budget mon scratch src"),
          static_cast<size_t>(cm.n_out_modes),
          "SweepRunner: budget mon scratch src");
      const size_t samp_b = detail::checked_mul(
          std::max(sample_elems, src_elems), sizeof(float),
          "SweepRunner: budget mon_sample_buf");
      if (samp_b > max_mon_sample_bytes) max_mon_sample_bytes = samp_b;
      if (cm.kind == MonitorKind::SpatialAverage) {
        const size_t obs_b = detail::checked_mul(
            src_elems, sizeof(float), "SweepRunner: budget node_obs_buf");
        if (obs_b > max_node_obs_bytes) max_node_obs_bytes = obs_b;
      }
    }
    add_bytes(max_node_obs_bytes);
    // mon_sample_buf_ + tmp_drain_.data
    add_bytes(detail::checked_mul(size_t{2u}, max_mon_sample_bytes,
                                  "SweepRunner: budget mon_sample+tmp_drain"));

    // 4. Feature buffers & Tier-2 WelchPsdResult + OrderStatsResult scratch
    if (!pre_.unique_feature_names.empty()) {
      size_t max_t2_temp_bytes = 0u;
      size_t max_online_tmp_bytes = 0u;
      for (size_t slot = 0; slot < pre_.feature_monitor_indices.size();
           ++slot) {
        const int fmi = pre_.feature_monitor_indices[slot];
        const CompiledMonitor &fm = plan_->monitors[static_cast<size_t>(fmi)];
        const int n_sp_eff = pre_.feat_mon_n_space_eff[slot];
        const size_t n_series_raw = detail::checked_mul(
            detail::checked_mul(static_cast<size_t>(fm.n_voi),
                                static_cast<size_t>(fm.n_space),
                                "SweepRunner: budget feat n_series_raw"),
            static_cast<size_t>(fm.n_out_modes),
            "SweepRunner: budget feat n_series_raw");
        const size_t n_series = detail::checked_mul(
            detail::checked_mul(static_cast<size_t>(fm.n_voi),
                                static_cast<size_t>(n_sp_eff),
                                "SweepRunner: budget feat n_series"),
            static_cast<size_t>(fm.n_out_modes),
            "SweepRunner: budget feat n_series");
        const size_t n_emit =
            static_cast<size_t>(pre_.feat_mon_w_len[slot]);
        const size_t n_win = static_cast<size_t>(pre_.n_windows);
        if (!pre_.needs_tier2) {
          const size_t sw_raw = detail::checked_mul(
              n_series_raw, W, "SweepRunner: budget online n_series_raw*W");
          const size_t sw = detail::checked_mul(
              n_series, W, "SweepRunner: budget online n_series*W");
          add_bytes(detail::checked_mul(sw_raw, sizeof(float),
                                        "SweepRunner: budget online_obs_row"));
          if (cfg_.feature_params.spatial_reduction !=
              tvb::SpatialReduction::None) {
            add_bytes(detail::checked_mul(sw, sizeof(float),
                                          "SweepRunner: budget spatial_obs"));
          }
          if (pre_.has_t1_stats) {
            const size_t accum_b = detail::checked_mul(
                n_win,
                sweep_detail::checked_add(
                    detail::checked_mul(
                        detail::checked_mul(size_t{12u}, sw,
                                            "SweepRunner: budget online accum"),
                        sizeof(double), "SweepRunner: budget online accum b"),
                    sw, "SweepRunner: budget online nonfinite"),
                "SweepRunner: budget win t1");
            add_bytes(accum_b);
          }
          if (pre_.has_peaks) {
            const size_t peak_b = detail::checked_mul(
                n_win,
                sweep_detail::checked_add(
                    detail::checked_mul(
                        detail::checked_mul(size_t{6u}, sw,
                                            "SweepRunner: budget peak accum"),
                        sizeof(double), "SweepRunner: budget peak accum b"),
                    sw, "SweepRunner: budget peak nonfinite"),
                "SweepRunner: budget win peak");
            add_bytes(peak_b);
          }
          if (pre_.has_fc) {
            const size_t ngw = detail::checked_mul(
                static_cast<size_t>(fm.n_voi) *
                    static_cast<size_t>(fm.n_out_modes),
                W, "SweepRunner: budget fc ngw");
            const size_t n_pairs =
                (n_sp_eff >= 2)
                    ? (detail::checked_mul(static_cast<size_t>(n_sp_eff),
                                           static_cast<size_t>(n_sp_eff - 1),
                                           "SweepRunner: budget fc n_pairs") /
                       2u)
                    : 0u;
            const size_t fc_elems = sweep_detail::checked_add(
                detail::checked_mul(size_t{2u}, sw,
                                    "SweepRunner: budget fc mean+m2"),
                detail::checked_mul(ngw, n_pairs,
                                    "SweepRunner: budget fc C_tril"),
                "SweepRunner: budget fc elems");
            const size_t fc_b = detail::checked_mul(
                n_win,
                detail::checked_mul(fc_elems, sizeof(double),
                                    "SweepRunner: budget fc bytes"),
                "SweepRunner: budget win fc");
            add_bytes(fc_b);
          }
          const size_t tmp_b = detail::checked_mul(
              detail::checked_mul(
                  static_cast<size_t>(std::max(1, pre_.max_t1_components)), sw,
                  "SweepRunner: budget online_tmp"),
              sizeof(double), "SweepRunner: budget online_tmp bytes");
          if (tmp_b > max_online_tmp_bytes) max_online_tmp_bytes = tmp_b;
        } else {
          const size_t ns_batch = n_series;
          if (!cfg_.retain_traces) {
            const size_t w_ns = detail::checked_mul(
                W, n_series, "SweepRunner: budget tier2 W*n_series");
            const size_t ts_elems = detail::checked_mul(
                w_ns, n_emit, "SweepRunner: budget worker_ts_buf");
            add_bytes(detail::checked_mul(
                ts_elems, sizeof(float),
                "SweepRunner: budget worker_ts_buf bytes"));
          } else {
            const size_t ts_elems = detail::checked_mul(
                n_series_raw, n_emit, "SweepRunner: budget row_ts_buf");
            add_bytes(detail::checked_mul(
                ts_elems, sizeof(float),
                "SweepRunner: budget row_ts_buf bytes"));
          }
          // Temporary compute_batch_features_nd scratch for 1 row at a time.
          size_t slot_temp = 0u;
          if (pre_.has_t1_stats && ns_batch > 0u && n_emit > 0u) {
            const size_t t1_b = sweep_detail::checked_add(
                detail::checked_mul(
                    detail::checked_mul(size_t{12u}, ns_batch,
                                        "SweepRunner: budget t1 temp"),
                    sizeof(double), "SweepRunner: budget t1 temp bytes"),
                ns_batch, "SweepRunner: budget t1 nf");
            slot_temp = sweep_detail::checked_add(
                slot_temp, t1_b, "SweepRunner: budget slot_temp");
          }
          if (pre_.has_order && ns_batch > 0u && n_emit > 0u) {
            const size_t hist_b = detail::checked_mul(
                static_cast<size_t>(std::max(1, cfg_.feature_params.bins)),
                sizeof(int), "SweepRunner: budget entropy hist");
            const size_t ord_b = sweep_detail::checked_add(
                sweep_detail::checked_add(
                    detail::checked_mul(
                        detail::checked_mul(size_t{5u}, ns_batch,
                                            "SweepRunner: budget order res"),
                        sizeof(double), "SweepRunner: budget order res bytes"),
                    detail::checked_mul(
                        detail::checked_mul(size_t{2u}, n_emit,
                                            "SweepRunner: budget order work+dev"),
                        sizeof(double), "SweepRunner: budget order sort buf"),
                    "SweepRunner: budget order sum"),
                hist_b, "SweepRunner: budget order+hist");
            slot_temp = sweep_detail::checked_add(
                slot_temp, ord_b, "SweepRunner: budget slot_temp");
          }
          if (pre_.has_welch_psd && ns_batch > 0u && n_emit > 0u) {
            const size_t nf =
                static_cast<size_t>(std::max(0, pre_.feat_mon_n_freq[slot]));
            const size_t n_sel = static_cast<size_t>(
                std::max(0, pre_.feat_mon_n_welch_sel[slot]));
            const size_t psd_copies =
                pre_.has_psd_raw ? sweep_detail::checked_add(
                                       size_t{1u}, n_win,
                                       "SweepRunner: budget psd_raw copies")
                                 : size_t{1u};
            const size_t psd_b = sweep_detail::checked_add(
                detail::checked_mul(
                    detail::checked_mul(
                        detail::checked_mul(psd_copies, ns_batch,
                                            "SweepRunner: budget welch psd copies"),
                        nf, "SweepRunner: budget welch psd"),
                    sizeof(double), "SweepRunner: budget welch psd bytes"),
                ns_batch, "SweepRunner: budget welch nf");
            slot_temp = sweep_detail::checked_add(
                slot_temp, psd_b, "SweepRunner: budget slot_temp");
            for (const std::string &fn : pre_.unique_feature_names) {
              if (fn == "welch_psd") {
                const size_t wpsd_b = detail::checked_mul(
                    n_win,
                    detail::checked_mul(
                        detail::checked_mul(n_sel, ns_batch,
                                            "SweepRunner: budget welch_psd outs"),
                        sizeof(double),
                        "SweepRunner: budget welch_psd outs bytes"),
                    "SweepRunner: budget welch_psd outs win");
                slot_temp = sweep_detail::checked_add(
                    slot_temp, wpsd_b, "SweepRunner: budget slot_temp welch_psd");
              } else if (fn == "spectrum_moments") {
                const size_t sm_comp =
                    static_cast<size_t>(cfg_.feature_params.order) + 1u;
                const size_t sm_b = detail::checked_mul(
                    detail::checked_mul(sm_comp, ns_batch,
                                        "SweepRunner: budget spectrum_moments"),
                    sizeof(double),
                    "SweepRunner: budget spectrum_moments bytes");
                slot_temp = sweep_detail::checked_add(
                    slot_temp, sm_b, "SweepRunner: budget slot_temp sm");
              }
            }
          }
          if (pre_.has_coh && n_sp_eff >= 2 && ns_batch > 0u && n_emit > 0u) {
            const size_t np_eff =
                detail::checked_mul(static_cast<size_t>(n_sp_eff),
                                    static_cast<size_t>(n_sp_eff - 1),
                                    "SweepRunner: budget coh np_eff") /
                2u;
            const size_t ng = detail::checked_mul(
                static_cast<size_t>(fm.n_voi),
                static_cast<size_t>(fm.n_out_modes),
                "SweepRunner: budget coh ng");
            const size_t n_sel = static_cast<size_t>(
                std::max(0, pre_.feat_mon_n_welch_sel[slot]));
            const size_t coh_traces = detail::checked_mul(
                static_cast<size_t>(n_sp_eff), n_emit,
                "SweepRunner: budget coh traces");
            const size_t coh_pair_sel = detail::checked_mul(
                np_eff, n_sel, "SweepRunner: budget coh pair*sel");
            const size_t coh_grp = detail::checked_mul(
                ng, coh_pair_sel, "SweepRunner: budget coh all_coh_grp");
            // Streaming per-segment buffers in compute_welch_coherence_group:
            // seg_re + seg_im + pxx (3 * n_sp_eff * n_sel) + pxy_re + pxy_im (2 * np_eff * n_sel).
            const size_t coh_stream = sweep_detail::checked_add(
                detail::checked_mul(
                    size_t{3u},
                    detail::checked_mul(static_cast<size_t>(n_sp_eff), n_sel,
                                        "SweepRunner: budget coh sp*sel"),
                    "SweepRunner: budget coh seg+pxx"),
                detail::checked_mul(size_t{2u}, coh_pair_sel,
                                    "SweepRunner: budget coh pxy_re+im"),
                "SweepRunner: budget coh stream");
            size_t coh_outs = 0u;
            for (const std::string &fn : pre_.unique_feature_names) {
              if (fn == "spectral_coherence") {
                coh_outs = sweep_detail::checked_add(
                    coh_outs,
                    detail::checked_mul(n_win, coh_grp,
                                        "SweepRunner: budget spectral_coherence outs"),
                    "SweepRunner: budget coh outs");
              } else if (fn == "band_coherence") {
                coh_outs = sweep_detail::checked_add(
                    coh_outs,
                    detail::checked_mul(
                        n_win,
                        detail::checked_mul(ng, np_eff,
                                            "SweepRunner: budget band_coherence ng*np"),
                        "SweepRunner: budget band_coherence outs"),
                    "SweepRunner: budget coh outs");
              }
            }
            const size_t coh_elems = sweep_detail::checked_add(
                sweep_detail::checked_add(coh_traces, coh_grp,
                                          "SweepRunner: budget coh sum1"),
                sweep_detail::checked_add(coh_stream, coh_outs,
                                          "SweepRunner: budget coh sum2"),
                "SweepRunner: budget coh total");
            const size_t coh_b = detail::checked_mul(
                coh_elems, sizeof(double), "SweepRunner: budget coh bytes");
            slot_temp = sweep_detail::checked_add(
                slot_temp, coh_b, "SweepRunner: budget slot_temp coh");
          }
          if (pre_.has_stft && ns_batch > 0u && n_emit > 0u) {
            const auto &sh = pre_.feat_mon_stft_shapes[slot];
            const size_t stft_b = detail::checked_mul(
                n_win,
                detail::checked_mul(
                    static_cast<size_t>(std::max(0, sh.first)),
                    detail::checked_mul(
                        static_cast<size_t>(std::max(0, sh.second)),
                        sizeof(double), "SweepRunner: budget stft bytes"),
                    "SweepRunner: budget stft row"),
                "SweepRunner: budget stft win");
            slot_temp = sweep_detail::checked_add(
                slot_temp, stft_b, "SweepRunner: budget slot_temp stft");
          }
          if (pre_.has_fc && n_sp_eff >= 2 && n_emit >= 2) {
            const size_t n_pairs =
                detail::checked_mul(static_cast<size_t>(n_sp_eff),
                                    static_cast<size_t>(n_sp_eff - 1),
                                    "SweepRunner: budget tier2 fc n_pairs") /
                2u;
            const size_t ng = detail::checked_mul(
                static_cast<size_t>(fm.n_voi),
                static_cast<size_t>(fm.n_out_modes),
                "SweepRunner: budget tier2 fc ng");
            const size_t grp_tr = detail::checked_mul(
                static_cast<size_t>(n_sp_eff), n_emit,
                "SweepRunner: budget tier2 fc group_traces");
            const size_t all_tril = detail::checked_mul(
                ng, n_pairs, "SweepRunner: budget tier2 all_fc_tril");
            const size_t slice_work = sweep_detail::checked_add(
                detail::checked_mul(size_t{4u}, static_cast<size_t>(n_sp_eff),
                                    "SweepRunner: budget tier2 fc slice"),
                n_pairs, "SweepRunner: budget tier2 fc slice");
            const size_t fc_elems = sweep_detail::checked_add(
                sweep_detail::checked_add(grp_tr, all_tril,
                                          "SweepRunner: budget tier2 fc sum"),
                slice_work, "SweepRunner: budget tier2 fc sum");
            slot_temp = sweep_detail::checked_add(
                slot_temp,
                detail::checked_mul(fc_elems, sizeof(double),
                                    "SweepRunner: budget tier2 fc bytes"),
                "SweepRunner: budget slot_temp fc");
          }
          if (pre_.has_fcd && n_sp_eff >= 3 &&
              n_emit >= static_cast<size_t>(cfg_.feature_params.fcd_win_samples)) {
            const size_t n_pairs =
                detail::checked_mul(static_cast<size_t>(n_sp_eff),
                                    static_cast<size_t>(n_sp_eff - 1),
                                    "SweepRunner: budget fcd n_pairs") /
                2u;
            const size_t fcd_win =
                static_cast<size_t>(cfg_.feature_params.fcd_win_samples);
            const size_t fcd_step =
                static_cast<size_t>(cfg_.feature_params.fcd_step_samples);
            const size_t n_fcd_win = (n_emit - fcd_win) / fcd_step + 1u;
            const size_t n_fcd_pairs =
                (n_fcd_win >= 2u)
                    ? (detail::checked_mul(n_fcd_win, n_fcd_win - 1u,
                                           "SweepRunner: budget fcd pairs") /
                       2u)
                    : 0u;
            const size_t grp_tr = detail::checked_mul(
                static_cast<size_t>(n_sp_eff), n_emit,
                "SweepRunner: budget fcd group_traces");
            const size_t fc_vecs = detail::checked_mul(
                n_fcd_win, n_pairs, "SweepRunner: budget fcd fc_vecs");
            const size_t fcd_elems = sweep_detail::checked_add(
                sweep_detail::checked_add(grp_tr, fc_vecs,
                                          "SweepRunner: budget fcd sum"),
                sweep_detail::checked_add(
                    detail::checked_mul(size_t{2u}, n_fcd_win,
                                        "SweepRunner: budget fcd stats"),
                    n_fcd_pairs, "SweepRunner: budget fcd sum"),
                "SweepRunner: budget fcd elems");
            slot_temp = sweep_detail::checked_add(
                slot_temp,
                detail::checked_mul(fcd_elems, sizeof(double),
                                    "SweepRunner: budget fcd bytes"),
                "SweepRunner: budget slot_temp fcd");
          }
          if (pre_.has_kura && n_sp_eff >= 2 && n_emit >= 2) {
            const size_t grp_tr = detail::checked_mul(
                static_cast<size_t>(n_sp_eff), n_emit,
                "SweepRunner: budget kura group_traces");
            // ArbitraryRealDftPlan (up to ~4*T Bluestein buffers) + Kuramoto vectors
            const size_t dft_elems = detail::checked_mul(
                size_t{24u}, n_emit, "SweepRunner: budget kura dft");
            const size_t kura_elems = sweep_detail::checked_add(
                grp_tr, dft_elems, "SweepRunner: budget kura sum");
            slot_temp = sweep_detail::checked_add(
                slot_temp,
                detail::checked_mul(kura_elems, sizeof(double),
                                    "SweepRunner: budget kura bytes"),
                "SweepRunner: budget slot_temp kura");
          }
          if (slot_temp > max_t2_temp_bytes) {
            max_t2_temp_bytes = slot_temp;
          }
        }
      }
      add_bytes(max_online_tmp_bytes);
      add_bytes(max_t2_temp_bytes);
    }
    return total;
  }

 private:

  void validate_and_prepare() {
    if (cfg_.n_sweep <= 0) {
      throw std::invalid_argument("SweepRunner: n_sweep must be > 0");
    }
    if (cfg_.width != 1 && cfg_.width != 4 && cfg_.width != 8 &&
        cfg_.width != 16) {
      throw std::invalid_argument(
          "SweepRunner: width must be one of {1, 4, 8, 16}");
    }
    if (cfg_.n_steps < 0) {
      throw std::invalid_argument("SweepRunner: n_steps must be >= 0");
    }
    if (cfg_.n_threads < 0) {
      throw std::invalid_argument("SweepRunner: n_threads must be >= 0");
    }
    if (cfg_.worker_scratch_budget_bytes == 0u) {
      throw std::invalid_argument(
          "SweepRunner: worker_scratch_budget_bytes must be > 0");
    }
    if (!cfg_.row_seeds.empty() &&
        cfg_.row_seeds.size() != static_cast<size_t>(cfg_.n_sweep)) {
      throw std::invalid_argument(
          "SweepRunner: row_seeds length must equal n_sweep");
    }

    {
      const std::string norm_dev = gpu_detail::trim_lower_ascii(cfg_.device);
      if (norm_dev == "cpu" || norm_dev == "cpu-openmp" ||
          (norm_dev.empty() && cfg_.device_explicit)) {
        resolved_device_.device = SweepDeviceInfo{};
        resolved_device_.force_ds64 = false;
        resolved_device_.use_ds64 = false;
        resolved_device_.device_explicit = true;
        resolved_device_.should_warn_gpu_available = false;
      } else {
        auto ensure_neural_ode_label = [&](bool &ok, std::string &reason,
                                           const char *backend_name) {
          for (const auto &sn : net_->subnets) {
            if (sn.has_neural_ode) {
              ok = false;
              if (reason.find("NeuralODE") == std::string::npos) {
                const size_t pos = reason.find("neural ODE");
                if (pos != std::string::npos) {
                  reason.replace(pos, 10u, "NeuralODE");
                } else {
                  reason = "subnet '" + sn.name +
                           "' uses a NeuralODE (not supported on " +
                           std::string(backend_name) + " GPU sweep)";
                }
              }
              break;
            }
          }
        };

        SweepBackendSupport sup;
        sup.vulkan_supported =
            vulkan_supports_sweep(*net_, cfg_, &sup.vulkan_reason);
        ensure_neural_ode_label(sup.vulkan_supported, sup.vulkan_reason,
                                "Vulkan");
        sup.vulkan_probe_diag = gpu_detail::cached_vulkan_probe().diagnostic;

        sup.metal_supported =
            metal::metal_supports_sweep(*net_, cfg_, &sup.metal_reason);
        ensure_neural_ode_label(sup.metal_supported, sup.metal_reason, "Metal");

        sup.webgpu_supported =
            webgpu::webgpu_supports_sweep(*net_, cfg_, &sup.webgpu_reason);
        ensure_neural_ode_label(sup.webgpu_supported, sup.webgpu_reason,
                                "WebGPU");
        const auto wg_devs = webgpu::enumerate_webgpu_devices();
        for (const auto &wd : wg_devs) {
          if (!wd.diagnostic.empty()) {
            sup.webgpu_probe_diag = wd.diagnostic;
            break;
          }
        }
        if (sup.webgpu_probe_diag.empty()) {
          sup.webgpu_probe_diag = webgpu::probe_webgpu_diagnostic();
        }

        resolved_device_ = resolve_sweep_device_from_list(
            available_sweep_devices(), cfg_.device, cfg_.device_explicit, sup);
      }
    }

    const size_t n_sn = net_->subnets.size();
    const size_t n_proj = net_->projections.size();
    const size_t n_mon = plan_->monitors.size();
    const auto &reg = ModelRegistry::instance();

    pre_.subnet_derived_size.assign(n_sn, 0);
    pre_.subnet_has_derived.assign(n_sn, 0u);
    pre_.subnet_noise_active.assign(n_sn, 0u);
    pre_.subnet_has_nsig_ov.assign(n_sn, 0u);
    pre_.subnet_eff_rng_kind.resize(n_sn);
    pre_.subnet_param_ovs.resize(n_sn);
    pre_.subnet_stim_ovs.resize(n_sn);
    pre_.subnet_derived_ovs.resize(n_sn);
    pre_.subnet_nsig_ovs.resize(n_sn);
    pre_.subnet_noise_scale_ovs.resize(n_sn);
    pre_.proj_param_ovs.resize(n_proj);
    pre_.proj_scale_ovs.resize(n_proj);
    pre_.proj_cv_ovs.assign(n_proj, {});
    pre_.mon_obsnoise_scale_ovs.resize(n_mon);
    pre_.eff_H_cap.resize(n_sn);
    for (size_t s = 0; s < n_sn; ++s) {
      pre_.eff_H_cap[s] = net_->subnets[s].H_cap;
    }

    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net_->subnets[s];
      pre_.subnet_eff_rng_kind[s] = sn.noise.rng_kind;
      pre_.subnet_noise_active[s] =
          (detail::is_stochastic_integrator(sn.integrator) &&
           sn.noise.kind != NoiseKind::None &&
           sn.noise.rng_kind != RngKind::None)
              ? uint8_t{1u}
              : uint8_t{0u};
      if (!sn.derived_data.empty()) {
        pre_.subnet_derived_size[s] = static_cast<int>(sn.derived_data.size());
        pre_.subnet_has_derived[s] = 1u;
      } else if (sn.derived_size > 0) {
        pre_.subnet_derived_size[s] = sn.derived_size;
      } else if (sn.custom_kernel == nullptr && !sn.has_neural_ode) {
        const ModelInfo *mi = reg.find_by_id(sn.model_id);
        if (mi != nullptr && mi->derived_size > 0) {
          pre_.subnet_derived_size[s] = mi->derived_size;
        }
      }
    }

    // Validate overrides and bucket by target subnet/projection.
    for (size_t oi = 0; oi < cfg_.overrides.size(); ++oi) {
      const SweepOverrideSpec &ov = cfg_.overrides[oi];
      if (!sweep_detail::valid_override_target(ov.target)) {
        throw std::invalid_argument("SweepRunner: invalid OverrideTarget");
      }
      for (float v : ov.values) {
        if (!std::isfinite(v)) {
          throw std::invalid_argument(
              "SweepRunner: override values must be finite");
        }
      }

      switch (ov.target) {
        case OverrideTarget::SubnetParam: {
          if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_sn) {
            throw std::out_of_range(
                "SweepRunner: SubnetParam subnet index out of range");
          }
          const CompiledSubnet &sn = net_->subnets[static_cast<size_t>(ov.index)];
          if (ov.param_idx < 0 || ov.param_idx >= sn.n_parm) {
            throw std::out_of_range(
                "SweepRunner: SubnetParam param_idx out of range");
          }
          if (ov.node_idx != -1 &&
              (ov.node_idx < 0 || ov.node_idx >= sn.n_nodes)) {
            throw std::out_of_range(
                "SweepRunner: SubnetParam node_idx out of range");
          }
          if (ov.values.size() != static_cast<size_t>(cfg_.n_sweep)) {
            throw std::invalid_argument(
                "SweepRunner: SubnetParam values length must equal n_sweep");
          }
          pre_.subnet_param_ovs[static_cast<size_t>(ov.index)].push_back(oi);
          break;
        }
        case OverrideTarget::CouplingParam: {
          if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_proj) {
            throw std::out_of_range(
                "SweepRunner: CouplingParam projection index out of range");
          }
          const CompiledProjection &p =
              net_->projections[static_cast<size_t>(ov.index)];
          if (ov.param_idx < 0 ||
              static_cast<size_t>(ov.param_idx) >= p.coupling_params.size()) {
            throw std::out_of_range(
                "SweepRunner: CouplingParam param_idx out of range");
          }
          if (ov.values.size() != static_cast<size_t>(cfg_.n_sweep)) {
            throw std::invalid_argument(
                "SweepRunner: CouplingParam values length must equal n_sweep");
          }
          pre_.proj_param_ovs[static_cast<size_t>(ov.index)].push_back(oi);
          break;
        }
        case OverrideTarget::CouplingScale: {
          if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_proj) {
            throw std::out_of_range(
                "SweepRunner: CouplingScale projection index out of range");
          }
          if (ov.values.size() != static_cast<size_t>(cfg_.n_sweep)) {
            throw std::invalid_argument(
                "SweepRunner: CouplingScale values length must equal n_sweep");
          }
          pre_.proj_scale_ovs[static_cast<size_t>(ov.index)].push_back(oi);
          break;
        }
        case OverrideTarget::StimScale: {
          if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_sn) {
            throw std::out_of_range(
                "SweepRunner: StimScale subnet index out of range");
          }
          const CompiledSubnet &sn = net_->subnets[static_cast<size_t>(ov.index)];
          if (ov.stim_idx < 0 ||
              static_cast<size_t>(ov.stim_idx) >= sn.stimuli.size()) {
            throw std::out_of_range(
                "SweepRunner: StimScale stim_idx out of range");
          }
          if (ov.values.size() != static_cast<size_t>(cfg_.n_sweep)) {
            throw std::invalid_argument(
                "SweepRunner: StimScale values length must equal n_sweep");
          }
          pre_.subnet_stim_ovs[static_cast<size_t>(ov.index)].push_back(oi);
          break;
        }
        case OverrideTarget::DerivedData: {
          if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_sn) {
            throw std::out_of_range(
                "SweepRunner: DerivedData subnet index out of range");
          }
          const size_t si = static_cast<size_t>(ov.index);
          const int dsz = pre_.subnet_derived_size[si];
          if (dsz <= 0) {
            throw std::invalid_argument(
                "SweepRunner: DerivedData override requires model with derived_size > 0");
          }
          const size_t expected = detail::checked_mul(
              static_cast<size_t>(cfg_.n_sweep), static_cast<size_t>(dsz),
              "SweepRunner: DerivedData values size");
          if (ov.values.size() != expected) {
            throw std::invalid_argument(
                "SweepRunner: DerivedData values length must equal n_sweep * derived_size");
          }
          pre_.subnet_has_derived[si] = 1u;
          pre_.subnet_derived_ovs[si].push_back(oi);
          break;
        }
        case OverrideTarget::ProjectionCv: {
          if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_proj) {
            throw std::out_of_range(
                "SweepRunner: ProjectionCv projection index out of range");
          }
          const CompiledProjection &p =
              net_->projections[static_cast<size_t>(ov.index)];
          if (p.lengths.size() != p.weights.size()) {
            throw std::invalid_argument(
                "SweepRunner: ProjectionCv override requires projection lengths of size nnz");
          }
          if (ov.values.size() != static_cast<size_t>(cfg_.n_sweep)) {
            throw std::invalid_argument(
                "SweepRunner: ProjectionCv values length must equal n_sweep");
          }
          float min_cv = std::numeric_limits<float>::infinity();
          for (float v : ov.values) {
            if (!std::isfinite(v) || v <= 0.0f) {
              throw std::invalid_argument(
                  "SweepRunner: ProjectionCv values must be finite and > 0");
            }
            if (v < min_cv) min_cv = v;
          }
          const size_t src_i = static_cast<size_t>(p.src_subnet);
          const CompiledSubnet &src = net_->subnets[src_i];
          float max_len = 0.0f;
          for (float lv : p.lengths) {
            if (lv > max_len) max_len = lv;
          }
          if (max_len > 0.0f && src.dt > 0.0 && std::isfinite(min_cv)) {
            const double tau_max = static_cast<double>(max_len) /
                                   (static_cast<double>(min_cv) * src.dt);
            const int margin = (p.delay_interp == DelayInterp::CubicHermite)
                                   ? 2
                                   : (p.delay_interp == DelayInterp::Linear ? 1 : 0);
            const uint64_t req_horizon = static_cast<uint64_t>(std::max<int64_t>(
                1, static_cast<int64_t>(std::ceil(tau_max)) + margin + 1));
            if (req_horizon >= (uint64_t{1} << 29)) {
              throw std::invalid_argument(
                  "SweepRunner: ProjectionCv delay exceeds maximum allowed");
            }
            const uint32_t req_h_cap = detail::next_pow2_u32(req_horizon + 2u);
            if (req_h_cap > pre_.eff_H_cap[src_i]) {
              pre_.eff_H_cap[src_i] = req_h_cap;
            }
          }
          pre_.proj_cv_ovs[static_cast<size_t>(ov.index)].push_back(oi);
          break;
        }
        case OverrideTarget::SubnetNsig: {
          if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_sn) {
            throw std::out_of_range(
                "SweepRunner: SubnetNsig subnet index out of range");
          }
          const size_t si = static_cast<size_t>(ov.index);
          const CompiledSubnet &sn = net_->subnets[si];
          if (!detail::is_stochastic_integrator(sn.integrator) ||
              sn.noise.kind == NoiseKind::None) {
            throw std::invalid_argument(
                "SweepRunner: SubnetNsig requires a stochastic integrator "
                "with NoiseKind != None");
          }
          if (ov.param_idx < -1 || ov.param_idx >= sn.n_svar) {
            throw std::out_of_range(
                "SweepRunner: SubnetNsig param_idx out of range");
          }
          if (ov.node_idx < -1 || ov.node_idx >= sn.n_nodes) {
            throw std::out_of_range(
                "SweepRunner: SubnetNsig node_idx out of range");
          }
          if (ov.values.size() != static_cast<size_t>(cfg_.n_sweep)) {
            throw std::invalid_argument(
                "SweepRunner: SubnetNsig values length must equal n_sweep");
          }
          for (float v : ov.values) {
            if (v < 0.0f) {
              throw std::invalid_argument(
                  "SweepRunner: SubnetNsig values must be >= 0");
            }
          }
          pre_.subnet_has_nsig_ov[si] = 1u;
          pre_.subnet_noise_active[si] = 1u;
          if (pre_.subnet_eff_rng_kind[si] == RngKind::None) {
            pre_.subnet_eff_rng_kind[si] = RngKind::Philox4x32;
          }
          pre_.subnet_nsig_ovs[si].push_back(oi);
          break;
        }
        case OverrideTarget::SubnetNoiseScale: {
          if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_sn) {
            throw std::out_of_range(
                "SweepRunner: SubnetNoiseScale subnet index out of range");
          }
          const size_t si = static_cast<size_t>(ov.index);
          const CompiledSubnet &sn = net_->subnets[si];
          if (!detail::is_stochastic_integrator(sn.integrator) ||
              sn.noise.kind == NoiseKind::None) {
            throw std::invalid_argument(
                "SweepRunner: SubnetNoiseScale requires a stochastic integrator "
                "with NoiseKind != None");
          }
          if (ov.values.size() != static_cast<size_t>(cfg_.n_sweep)) {
            throw std::invalid_argument(
                "SweepRunner: SubnetNoiseScale values length must equal n_sweep");
          }
          for (float v : ov.values) {
            if (v < 0.0f) {
              throw std::invalid_argument(
                  "SweepRunner: SubnetNoiseScale values must be >= 0");
            }
          }
          pre_.subnet_noise_active[si] = 1u;
          if (pre_.subnet_eff_rng_kind[si] == RngKind::None) {
            pre_.subnet_eff_rng_kind[si] = RngKind::Philox4x32;
          }
          pre_.subnet_noise_scale_ovs[si].push_back(oi);
          break;
        }
        case OverrideTarget::MonitorObsNoiseScale: {
          if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_mon) {
            throw std::out_of_range(
                "SweepRunner: MonitorObsNoiseScale monitor index out of range");
          }
          const size_t mi = static_cast<size_t>(ov.index);
          const CompiledMonitor &cm = plan_->monitors[mi];
          if (!detail::is_projection_monitor(cm.kind) ||
              cm.obsnoise.kind == NoiseKind::None) {
            throw std::invalid_argument(
                "SweepRunner: MonitorObsNoiseScale requires a projection "
                "monitor with obsnoise");
          }
          if (ov.values.size() != static_cast<size_t>(cfg_.n_sweep)) {
            throw std::invalid_argument(
                "SweepRunner: MonitorObsNoiseScale values length must equal n_sweep");
          }
          for (float v : ov.values) {
            if (v < 0.0f) {
              throw std::invalid_argument(
                  "SweepRunner: MonitorObsNoiseScale values must be >= 0");
            }
          }
          pre_.mon_obsnoise_scale_ovs[mi].push_back(oi);
          break;
        }
      }
    }

    // Validate optional initial_states.
    if (!cfg_.initial_states.empty()) {
      if (cfg_.initial_states.size() != n_sn) {
        throw std::invalid_argument(
            "SweepRunner: initial_states length must equal n_subnets");
      }
      for (size_t s = 0; s < n_sn; ++s) {
        const CompiledSubnet &sn = net_->subnets[s];
        const size_t state_sz = static_cast<size_t>(sn.n_svar) *
                                static_cast<size_t>(sn.n_nodes) *
                                static_cast<size_t>(sn.n_modes);
        const size_t per_row_sz = detail::checked_mul(
            static_cast<size_t>(cfg_.n_sweep), state_sz,
            "SweepRunner: initial_states per-row size");
        const size_t got = cfg_.initial_states[s].size();
        if (got != 0u && got != state_sz && got != per_row_sz) {
          throw std::invalid_argument(
              "SweepRunner: initial_states[s] size must be 0, state_size, or n_sweep * state_size");
        }
      }
    }

    // Precompute exact monitor schedules & afferent flags (deferring trace
    // buffer allocation until after the worker scratch budget check).
    pre_.mon_n_emit.resize(n_mon, 0);
    pre_.mon_times.resize(n_mon);
    pre_.mon_to_feat_slots.assign(n_mon, {});
    pre_.has_pre_step_afferent_mon = false;
    pre_.has_post_step_afferent_mon = false;

    for (size_t m = 0; m < n_mon; ++m) {
      const CompiledMonitor &cm = plan_->monitors[m];
      if (detail::is_afferent_monitor(cm.kind)) {
        if (cm.post_step) {
          pre_.has_post_step_afferent_mon = true;
        } else {
          pre_.has_pre_step_afferent_mon = true;
        }
      }
      pre_.mon_n_emit[m] = sweep_detail::precompute_monitor_schedule(
          cm, cfg_.n_steps, pre_.mon_times[m]);
    }

    // Fast-path eligibility (2-step CSR ring-buffer retrieval + fused MPR/KIonEx Heun)
    {
      const char *dfp = std::getenv("TVB_SWEEP_DISABLE_FASTPATH");
      pre_.disable_fastpath = (dfp != nullptr && std::strcmp(dfp, "1") == 0);

      bool all_sn_k1_node_nostim = true;
      for (size_t s = 0; s < n_sn; ++s) {
        const CompiledSubnet &sn = net_->subnets[s];
        if (sn.K != 1u || sn.hist_space != SpaceKind::Node) {
          all_sn_k1_node_nostim = false;
          break;
        }
        for (const CompiledStim &st : sn.stimuli) {
          if (st.target == StimTarget::CouplingSlot &&
              !st.target_indices.empty()) {
            all_sn_k1_node_nostim = false;
            break;
          }
        }
        if (!all_sn_k1_node_nostim) break;
      }

      pre_.proj_can_2step.assign(n_proj, 0u);
      bool all_proj_2step = true;
      for (size_t pi = 0; pi < n_proj; ++pi) {
        const CompiledProjection &p = net_->projections[pi];
        const bool min_d_ge1 = std::all_of(
            p.idelays.begin(), p.idelays.end(),
            [](int32_t d) { return d >= 1; });
        const bool ok = !pre_.disable_fastpath && all_sn_k1_node_nostim &&
                        !p.has_pre &&
                        p.coupling_kind != CouplingKind::PreSigmoidalMosaicDynamic &&
                        p.coupling_kind != CouplingKind::PreSigmoidalClassicDynamic &&
                        p.delay_interp == DelayInterp::Nearest &&
                        pre_.proj_cv_ovs[pi].empty() && min_d_ge1;
        pre_.proj_can_2step[pi] = ok ? 1u : 0u;
        if (!ok) all_proj_2step = false;
      }
      pre_.net_can_2step_csr =
          !pre_.disable_fastpath &&
          (net_->coupling_schedule == CouplingStageMode::OncePerStep) &&
          !pre_.has_pre_step_afferent_mon && !pre_.has_post_step_afferent_mon &&
          all_sn_k1_node_nostim && all_proj_2step;

      pre_.subnet_can_fused_heun.assign(n_sn, 0u);
      for (size_t s = 0; s < n_sn; ++s) {
        const CompiledSubnet &sn = net_->subnets[s];
        const bool is_target_model =
            (sn.model_id == 0 || sn.model_id == 115 || sn.model_id == 119);
        const bool heun_ok =
            (sn.integrator == IntegratorKind::Heun) ||
            (sn.integrator == IntegratorKind::HeunStochastic &&
             sn.noise.kind != NoiseKind::Multiplicative);
        const bool ok =
            !pre_.disable_fastpath && is_target_model && !sn.has_neural_ode &&
            sn.custom_kernel == nullptr && pre_.subnet_has_derived[s] == 0u &&
            sn.K == 1u && sn.n_modes == 1 && sn.n_svar > 0 && sn.n_svar <= 5 &&
            sn.n_cvar > 0 && sn.n_cvar <= 2 && sn.all_svars_integrated &&
            !sn.has_local_coupling && sn.stimuli.empty() &&
            sn.hist_space == SpaceKind::Node && heun_ok;
        pre_.subnet_can_fused_heun[s] = ok ? 1u : 0u;
      }
    }

    // Validate requested features & precompute Welch/STFT/window plans BEFORE
    // allocating result buffers so budget failures fail fast.
    pre_.unique_feature_names.clear();
    pre_.feature_monitor_indices.clear();
    pre_.feat_mon_n_freq.clear();
    pre_.feat_mon_n_welch_sel.clear();
    pre_.feat_mon_n_space_eff.clear();
    pre_.feat_mon_stft_shapes.clear();
    pre_.feat_mon_stft_n_f_tok.clear();
    pre_.win_start_ms.clear();
    pre_.win_end_ms.clear();
    pre_.n_windows = 1;
    pre_.has_windows = false;
    pre_.has_tier1 = false;
    pre_.has_t1_stats = false;
    pre_.has_peaks = false;
    pre_.has_fc = false;
    pre_.has_fcd = false;
    pre_.has_kura = false;
    pre_.has_order = false;
    pre_.needs_tier2 = false;
    pre_.has_welch = false;
    pre_.has_welch_psd = false;
    pre_.has_coh = false;
    pre_.has_psd_raw = false;
    pre_.has_stft = false;
    pre_.max_t1_components = 1;
    pre_.n_freq = 0;

    std::vector<std::vector<double>> planned_mon_freqs;
    if (!cfg_.feature_names.empty()) {
      if (!cfg_.feature_monitor_indices.empty()) {
        pre_.feature_monitor_indices = cfg_.feature_monitor_indices;
        cfg_.feature_monitor_idx = pre_.feature_monitor_indices[0];
      } else {
        pre_.feature_monitor_indices.push_back(cfg_.feature_monitor_idx);
      }
      for (size_t slot = 0; slot < pre_.feature_monitor_indices.size();
           ++slot) {
        const int fmi = pre_.feature_monitor_indices[slot];
        if (fmi < 0 || static_cast<size_t>(fmi) >= n_mon) {
          throw std::out_of_range(
              "SweepRunner: feature_monitor_idx out of range");
        }
        pre_.mon_to_feat_slots[static_cast<size_t>(fmi)].push_back(slot);
      }

      if (cfg_.feature_params.order < 0) {
        throw std::invalid_argument(
            "SweepRunner: feature_params.order must be >= 0");
      }
      if (cfg_.feature_params.has_band &&
          (!std::isfinite(cfg_.feature_params.lo) ||
           !std::isfinite(cfg_.feature_params.hi))) {
        throw std::invalid_argument(
            "SweepRunner: feature_params band lo/hi must be finite");
      }
      tvb::validate_feature_params(cfg_.feature_params);

      pre_.has_windows = !cfg_.feature_params.windows_ms.empty();
      pre_.n_windows =
          pre_.has_windows
              ? static_cast<int>(cfg_.feature_params.windows_ms.size())
              : 1;
      for (int wi = 0; wi < pre_.n_windows; ++wi) {
        const double w0 =
            pre_.has_windows
                ? std::max(cfg_.feature_params.burn_in_ms,
                           cfg_.feature_params
                               .windows_ms[static_cast<size_t>(wi)]
                               .first)
                : cfg_.feature_params.burn_in_ms;
        const double w1 =
            pre_.has_windows
                ? cfg_.feature_params.windows_ms[static_cast<size_t>(wi)].second
                : std::numeric_limits<double>::infinity();
        pre_.win_start_ms.push_back(w0);
        pre_.win_end_ms.push_back(w1);
      }

      for (const std::string &fn : cfg_.feature_names) {
        if (!sweep_detail::is_known_feature(fn)) {
          throw std::invalid_argument("SweepRunner: unknown feature '" + fn +
                                      "'");
        }
        if (fn == "moments" && cfg_.feature_params.order > 4) {
          throw std::invalid_argument(
              "SweepRunner: moments order must be <= 4");
        }
        if (fn == "spectrum_moments" && cfg_.feature_params.order > 64) {
          throw std::invalid_argument(
              "SweepRunner: spectrum_moments order must be <= 64");
        }
        if (fn == "entropy" && cfg_.feature_params.bins <= 0) {
          throw std::invalid_argument(
              "SweepRunner: entropy bins must be > 0");
        }
        if (tvb::OnlineFeatureAccum<1>::is_online_feature(fn)) {
          pre_.has_t1_stats = true;
          pre_.has_tier1 = true;
          const int nc = tvb::OnlineFeatureAccum<1>::feature_components(
              fn, cfg_.feature_params.order);
          if (nc > pre_.max_t1_components) pre_.max_t1_components = nc;
        }
        if (tvb::detail::is_peak_feature(fn)) {
          pre_.has_peaks = true;
          pre_.has_tier1 = true;
        }
        if (tvb::detail::is_fc_feature(fn)) {
          pre_.has_fc = true;
          pre_.has_tier1 = true;
          if (fn == "fc_summary" && 5 > pre_.max_t1_components) {
            pre_.max_t1_components = 5;
          }
        }
        if (tvb::detail::is_order_feature(fn)) {
          pre_.has_order = true;
        }
        if (tvb::detail::is_welch_feature(fn) ||
            tvb::detail::is_coherence_feature(fn)) {
          if (!std::isfinite(cfg_.feature_params.fs) ||
              cfg_.feature_params.fs <= 0.0) {
            throw std::invalid_argument(
                "SweepRunner: spectral features require finite fs > 0");
          }
          pre_.has_welch = true;
          if (tvb::detail::is_welch_feature(fn)) {
            pre_.has_welch_psd = true;
          }
          if (tvb::detail::is_coherence_feature(fn)) {
            pre_.has_coh = true;
          }
        }
        if (fn == "psd_raw") {
          pre_.has_psd_raw = true;
        }
        if (fn == "stft_tokens") {
          if (!std::isfinite(cfg_.feature_params.fs) ||
              cfg_.feature_params.fs <= 0.0) {
            throw std::invalid_argument(
                "SweepRunner: stft_tokens requires finite fs > 0");
          }
          pre_.has_stft = true;
        }
        if (fn == "fcd_summary") {
          pre_.has_fcd = true;
        }
        if (fn == "kuramoto_sync") {
          pre_.has_kura = true;
        }
        if (sweep_detail::is_tier2_feature(fn)) {
          pre_.needs_tier2 = true;
        }
        if (std::find(pre_.unique_feature_names.begin(),
                      pre_.unique_feature_names.end(),
                      fn) == pre_.unique_feature_names.end()) {
          pre_.unique_feature_names.push_back(fn);
        }
      }

      const size_t n_fslots = pre_.feature_monitor_indices.size();
      pre_.feat_mon_w_start.assign(n_fslots, 0);
      pre_.feat_mon_w_end.assign(n_fslots, 0);
      pre_.feat_mon_w_len.assign(n_fslots, 0);
      pre_.feat_mon_n_freq.assign(n_fslots, 0);
      pre_.feat_mon_n_welch_sel.assign(n_fslots, 0);
      pre_.feat_mon_n_space_eff.assign(n_fslots, 0);
      pre_.feat_mon_stft_shapes.assign(n_fslots, {0, 0});
      pre_.feat_mon_stft_n_f_tok.assign(n_fslots, 0);
      planned_mon_freqs.resize(n_fslots);

      for (size_t slot = 0; slot < n_fslots; ++slot) {
        const int fmi = pre_.feature_monitor_indices[slot];
        const CompiledMonitor &fm = plan_->monitors[static_cast<size_t>(fmi)];
        const int n_emit = pre_.mon_n_emit[static_cast<size_t>(fmi)];
        const auto win = sweep_detail::resolve_feature_window(n_emit, cfg_);
        pre_.feat_mon_w_start[slot] = win.first;
        pre_.feat_mon_w_end[slot] = win.second;
        const int w_len = win.second - win.first;
        pre_.feat_mon_w_len[slot] = w_len;

        tvb::validate_feature_params(cfg_.feature_params, fm.n_space);
        const int n_sp_eff =
            tvb::effective_spatial_count(cfg_.feature_params, fm.n_space);
        pre_.feat_mon_n_space_eff[slot] = n_sp_eff;
        const size_t n_pairs_eff =
            (n_sp_eff >= 2)
                ? (detail::checked_mul(static_cast<size_t>(n_sp_eff),
                                       static_cast<size_t>(n_sp_eff - 1),
                                       "SweepRunner: n_pairs_eff") /
                   2u)
                : 0u;
        if (!cfg_.feature_params.sc_tril.empty() && n_pairs_eff > 0u &&
            cfg_.feature_params.sc_tril.size() != n_pairs_eff &&
            std::find(pre_.unique_feature_names.begin(),
                      pre_.unique_feature_names.end(),
                      "fc_sc_corr") != pre_.unique_feature_names.end()) {
          throw std::invalid_argument(
              "SweepRunner: sc_tril size does not match "
              "n_space * (n_space - 1) / 2");
        }

        const auto &mtimes = pre_.mon_times[static_cast<size_t>(fmi)];
        const size_t w_start_sz =
            std::min(static_cast<size_t>(win.first), mtimes.size());
        const size_t w_end_sz =
            std::min(static_cast<size_t>(win.second), mtimes.size());
        std::vector<int> win_counts(static_cast<size_t>(pre_.n_windows), 0);
        for (int wi = 0; wi < pre_.n_windows; ++wi) {
          int cnt = 0;
          for (size_t ti = w_start_sz; ti < w_end_sz; ++ti) {
            const double tm = mtimes[ti];
            if (tm >= pre_.win_start_ms[static_cast<size_t>(wi)] &&
                tm < pre_.win_end_ms[static_cast<size_t>(wi)]) {
              ++cnt;
            }
          }
          win_counts[static_cast<size_t>(wi)] = cnt;
        }

        if (pre_.has_welch) {
          int max_nf = 0;
          int max_nsel = 0;
          std::vector<double> freqs_w;
          for (int wi = 0; wi < pre_.n_windows; ++wi) {
            const int T_w = win_counts[static_cast<size_t>(wi)];
            if (T_w > 0) {
              tvb::detail::WelchPlan wp;
              wp.init(T_w, cfg_.feature_params.fs,
                      cfg_.feature_params.welch_nperseg,
                      cfg_.feature_params.welch_noverlap);
              if (wp.n_freq > max_nf) {
                max_nf = wp.n_freq;
                freqs_w = wp.freqs;
              }
              const auto sel = wp.selected_freq_indices(
                  cfg_.feature_params.has_band, cfg_.feature_params.lo,
                  cfg_.feature_params.hi);
              if (static_cast<int>(sel.size()) > max_nsel) {
                max_nsel = static_cast<int>(sel.size());
              }
            }
          }
          pre_.feat_mon_n_freq[slot] = max_nf;
          pre_.feat_mon_n_welch_sel[slot] = max_nsel;
          planned_mon_freqs[slot] = std::move(freqs_w);
        }

        if (pre_.has_stft) {
          tvb::detail::StftPlan sp;
          sp.init(cfg_.feature_params.stft_win_samples,
                  cfg_.feature_params.stft_hop_samples, cfg_.feature_params.fs,
                  cfg_.feature_params.stft_f_max_hz);
          int max_tok = 0;
          for (int wi = 0; wi < pre_.n_windows; ++wi) {
            const int nt = sp.num_tokens(win_counts[static_cast<size_t>(wi)]);
            if (nt > max_tok) max_tok = nt;
          }
          const size_t d_tok_sz = detail::checked_mul(
              detail::checked_mul(static_cast<size_t>(std::max(0, fm.n_voi)),
                                  static_cast<size_t>(std::max(0, n_sp_eff)),
                                  "SweepRunner: stft d_tok"),
              detail::checked_mul(static_cast<size_t>(std::max(0, fm.n_out_modes)),
                                  static_cast<size_t>(std::max(0, sp.n_f_tok)),
                                  "SweepRunner: stft d_tok"),
              "SweepRunner: stft d_tok");
          if (d_tok_sz >
              static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error("SweepRunner: stft d_tok exceeds INT_MAX");
          }
          const int d_tok = static_cast<int>(d_tok_sz);
          pre_.feat_mon_stft_shapes[slot] = {max_tok, d_tok};
          pre_.feat_mon_stft_n_f_tok[slot] = sp.n_f_tok;
        }
      }
      pre_.n_freq = pre_.feat_mon_n_freq[0];
    } else if (cfg_.feature_t_start < 0 ||
               (cfg_.feature_t_end >= 0 &&
                cfg_.feature_t_end < cfg_.feature_t_start)) {
      throw std::invalid_argument(
          "SweepRunner: invalid feature_t_start/feature_t_end");
    }

    // Enforce FULL per-worker scratch memory budget unconditionally BEFORE
    // allocating any monitor trace or feature result buffers (G4/G5).
    const size_t estimated_worker_bytes = estimate_worker_bytes();
    if (estimated_worker_bytes > cfg_.worker_scratch_budget_bytes) {
      throw std::runtime_error(
          "SweepRunner: estimated per-worker scratch (" +
          std::to_string(estimated_worker_bytes) +
          " bytes) exceeds worker_scratch_budget_bytes (" +
          std::to_string(cfg_.worker_scratch_budget_bytes) + " bytes)");
    }

    // Allocate result buffers now that all validation & budget checks passed.
    result_.n_sweep = cfg_.n_sweep;
    result_.n_completed = 0;
    result_.width = cfg_.width;
    result_.had_non_finite.assign(static_cast<size_t>(cfg_.n_sweep), uint8_t{0});
    result_.stft_token_shape = {0, 0};
    result_.monitor_stft_token_shapes.clear();
    result_.device_used = resolved_device_.device.id;
    result_.device_name = resolved_device_.device.name;
    result_.gpu_batch_size = 0;
    result_.gpu_hybrid_feature_readback = false;
    result_.warn_gpu_available = resolved_device_.should_warn_gpu_available;
    result_.gpu_ds64 =
        (resolved_device_.device.kind != SweepDeviceKind::CpuOpenMP) &&
        (resolved_device_.use_ds64 || !resolved_device_.device.supports_fp64 ||
         resolved_device_.force_ds64);
    result_.available_gpu_name = resolved_device_.available_gpu_name;
    result_.monitor_outputs.resize(n_mon);
    for (size_t m = 0; m < n_mon; ++m) {
      const CompiledMonitor &cm = plan_->monitors[m];
      SweepMonitorOutput &mo = result_.monitor_outputs[m];
      mo.times = pre_.mon_times[m];
      mo.retained = cfg_.retain_traces;
      mo.n_sweep = cfg_.n_sweep;
      mo.n_emit = pre_.mon_n_emit[m];
      mo.n_voi = cm.n_voi;
      mo.n_space = cm.n_space;
      mo.n_modes = cm.n_out_modes;

      if (cfg_.retain_traces) {
        const size_t sample_elems = detail::checked_mul(
            detail::checked_mul(static_cast<size_t>(cm.n_voi),
                                static_cast<size_t>(cm.n_space),
                                "SweepRunner: mon n_voi*n_space"),
            static_cast<size_t>(cm.n_out_modes),
            "SweepRunner: mon sample_elems");
        const size_t total = detail::checked_mul(
            detail::checked_mul(static_cast<size_t>(cfg_.n_sweep),
                                static_cast<size_t>(mo.n_emit),
                                "SweepRunner: mon n_sweep*n_emit"),
            sample_elems, "SweepRunner: mon total");
        mo.data.assign(total, 0.0f);
      } else {
        // Strictly do NOT allocate monitor trace buffer when retain_traces == false.
        mo.data.clear();
      }
    }

    result_.features.clear();
    result_.feature_freqs.clear();
    result_.monitor_features.clear();
    result_.monitor_feature_freqs.clear();

    if (!pre_.unique_feature_names.empty()) {
      const size_t n_fslots = pre_.feature_monitor_indices.size();
      const size_t n_win = static_cast<size_t>(pre_.n_windows);
      result_.monitor_features.resize(n_fslots);
      result_.monitor_feature_freqs = std::move(planned_mon_freqs);
      result_.monitor_stft_token_shapes = pre_.feat_mon_stft_shapes;
      result_.stft_token_shape = result_.monitor_stft_token_shapes[0];
      const double nan_v = tvb::quiet_nan();

      for (size_t slot = 0; slot < n_fslots; ++slot) {
        const int fmi = pre_.feature_monitor_indices[slot];
        const CompiledMonitor &fm = plan_->monitors[static_cast<size_t>(fmi)];
        const int n_sp_eff = pre_.feat_mon_n_space_eff[slot];
        const size_t n_pairs_sz =
            (n_sp_eff >= 2)
                ? (detail::checked_mul(static_cast<size_t>(n_sp_eff),
                                       static_cast<size_t>(n_sp_eff - 1),
                                       "SweepRunner: n_pairs_eff") /
                   2u)
                : 0u;
        if (n_pairs_sz >
            static_cast<size_t>(std::numeric_limits<int>::max())) {
          throw std::overflow_error(
              "SweepRunner: n_pairs_eff exceeds INT_MAX");
        }
        const size_t n_series_eff = detail::checked_mul(
            detail::checked_mul(static_cast<size_t>(fm.n_voi),
                                static_cast<size_t>(n_sp_eff),
                                "SweepRunner: feat n_series_eff"),
            static_cast<size_t>(fm.n_out_modes),
            "SweepRunner: feat n_series_eff");
        const size_t ng = detail::checked_mul(
            static_cast<size_t>(fm.n_voi),
            static_cast<size_t>(fm.n_out_modes),
            "SweepRunner: feat ng");

        auto &slot_feats = result_.monitor_features[slot];
        slot_feats.resize(pre_.unique_feature_names.size());
        for (size_t fi = 0; fi < pre_.unique_feature_names.size(); ++fi) {
          const std::string &fn = pre_.unique_feature_names[fi];
          SweepFeatureOutput &fo = slot_feats[fi];
          fo.name = fn;
          fo.n_sweep = cfg_.n_sweep;
          fo.n_voi = fm.n_voi;
          fo.n_modes = fm.n_out_modes;
          fo.n_windows = pre_.n_windows;
          fo.has_windows = pre_.has_windows;
          const tvb::detail::FeatureLayout fl =
              tvb::detail::resolve_feature_layout(
                  fn, cfg_.feature_params.order, n_sp_eff, n_pairs_sz,
                  n_series_eff, ng, pre_.feat_mon_n_freq[slot],
                  pre_.feat_mon_n_welch_sel[slot],
                  pre_.feat_mon_stft_n_f_tok[slot],
                  pre_.feat_mon_stft_shapes[slot].first,
                  pre_.feat_mon_stft_shapes[slot].second);
          fo.is_psd_raw = fl.is_psd_raw;
          fo.is_stft_tokens = fl.is_stft_tokens;
          fo.is_multi_component = fl.is_multi_component;
          fo.n_space = fl.n_space_out;
          fo.n_components = fl.n_components;
          fo.n_freq = fl.n_freq;
          fo.n_tokens = fl.n_tokens;
          fo.d_tok = fl.d_tok;
          const size_t per_win = fl.per_win;
          const size_t total = detail::checked_mul(
              detail::checked_mul(static_cast<size_t>(cfg_.n_sweep), n_win,
                                  "SweepRunner: feat n_sweep*n_win"),
              per_win, "SweepRunner: feat total");
          fo.data.assign(total, nan_v);
        }
      }

      // Mirror primary slot (slot 0) metadata/buffers into result_.features
      // and result_.feature_freqs for backward compatibility.
      result_.feature_freqs = result_.monitor_feature_freqs[0];
      result_.features = result_.monitor_features[0];
    }

    config_hash_ = compute_config_hash();
    sweep_experiment_hash_ = compute_full_sweep_experiment_hash();

    const size_t n_groups =
        (static_cast<size_t>(cfg_.n_sweep) + static_cast<size_t>(cfg_.width) -
         1u) /
        static_cast<size_t>(cfg_.width);
    completed_groups_.assign(n_groups, 0u);
    done_.store(false, std::memory_order_release);
  }

  void zero_group_outputs(size_t g) {
    const size_t base = g * static_cast<size_t>(cfg_.width);
    const size_t active = static_cast<size_t>(group_active_lanes(g));
    if (active == 0u) return;
    if (base + active <= result_.had_non_finite.size()) {
      std::fill(result_.had_non_finite.begin() + static_cast<std::ptrdiff_t>(base),
                result_.had_non_finite.begin() +
                    static_cast<std::ptrdiff_t>(base + active),
                uint8_t{0});
    }
    for (auto &mo : result_.monitor_outputs) {
      if (!mo.retained || mo.data.empty()) continue;
      const size_t row_stride =
          static_cast<size_t>(mo.n_emit) * static_cast<size_t>(mo.n_voi) *
          static_cast<size_t>(mo.n_space) * static_cast<size_t>(mo.n_modes);
      if (row_stride == 0u) continue;
      const size_t off = base * row_stride;
      const size_t count = active * row_stride;
      if (off + count <= mo.data.size()) {
        std::fill(mo.data.begin() + static_cast<std::ptrdiff_t>(off),
                  mo.data.begin() + static_cast<std::ptrdiff_t>(off + count),
                  0.0f);
      }
    }
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    auto reset_feat_vec = [&](std::vector<SweepFeatureOutput> &fvec) {
      for (auto &fo : fvec) {
        if (fo.data.empty() || fo.n_sweep <= 0) continue;
        const size_t row_stride = fo.data.size() / static_cast<size_t>(fo.n_sweep);
        if (row_stride == 0u) continue;
        const size_t off = base * row_stride;
        const size_t count = active * row_stride;
        if (off + count <= fo.data.size()) {
          std::fill(fo.data.begin() + static_cast<std::ptrdiff_t>(off),
                    fo.data.begin() + static_cast<std::ptrdiff_t>(off + count),
                    nan_v);
        }
      }
    };
    reset_feat_vec(result_.features);
    for (auto &mf : result_.monitor_features) {
      reset_feat_vec(mf);
    }
    if (base + active <= result_.had_non_finite.size()) {
      std::fill(result_.had_non_finite.begin() + static_cast<std::ptrdiff_t>(base),
                result_.had_non_finite.begin() +
                    static_cast<std::ptrdiff_t>(base + active),
                uint8_t{0});
    }
  }

  template <int W>
  void execute_groups(const std::vector<size_t> &groups_to_run,
                      const std::function<void()> &check_interrupt_cb) {
#ifdef __EMSCRIPTEN__
    sweep_detail::SweepWorkerState<W> ws(*net_, *plan_, cfg_, pre_, exec_isa_);
    for (size_t g : groups_to_run) {
      if (check_interrupt_cb) check_interrupt_cb();
      const size_t base = g * static_cast<size_t>(W);
      const int active = group_active_lanes(g);
      bool ok = false;
      try {
        ok = ws.run_group(base, active, result_, nullptr,
                          check_interrupt_cb ? &check_interrupt_cb : nullptr);
      } catch (...) {
        zero_group_outputs(g);
        throw;
      }
      if (ok) {
        completed_groups_[g] = 1u;
        result_.n_completed += active;
        done_.store(result_.n_completed == cfg_.n_sweep,
                    std::memory_order_release);
      } else {
        zero_group_outputs(g);
      }
    }
#else
    int effective_threads = cfg_.n_threads;
    if (effective_threads == 0) {
      const unsigned hc = std::thread::hardware_concurrency();
      effective_threads = (hc > 0u) ? static_cast<int>(hc) : 1;
    }
    const size_t n_workers = std::min<size_t>(
        static_cast<size_t>(effective_threads), groups_to_run.size());

    if (n_workers <= 1u) {
      sweep_detail::SweepWorkerState<W> ws(*net_, *plan_, cfg_, pre_,
                                           exec_isa_);
      for (size_t g : groups_to_run) {
        if (check_interrupt_cb) check_interrupt_cb();
        const size_t base = g * static_cast<size_t>(W);
        const int active = group_active_lanes(g);
        bool ok = false;
        try {
          ok = ws.run_group(base, active, result_, nullptr,
                            check_interrupt_cb ? &check_interrupt_cb : nullptr);
        } catch (...) {
          zero_group_outputs(g);
          throw;
        }
        if (ok) {
          completed_groups_[g] = 1u;
          result_.n_completed += active;
          done_.store(result_.n_completed == cfg_.n_sweep,
                      std::memory_order_release);
        } else {
          zero_group_outputs(g);
        }
      }
      return;
    }

    struct ThreadJoinGuard {
      std::atomic<bool> &failed_flag;
      std::vector<std::thread> threads;

      ThreadJoinGuard(std::atomic<bool> &f, size_t cap) : failed_flag(f) {
        threads.reserve(cap);
      }
      ~ThreadJoinGuard() {
        if (!joined_) {
          failed_flag.store(true, std::memory_order_release);
        }
        join_all();
      }
      void join_all() {
        joined_ = true;
        for (auto &th : threads) {
          if (th.joinable()) th.join();
        }
      }
      ThreadJoinGuard(const ThreadJoinGuard &) = delete;
      ThreadJoinGuard &operator=(const ThreadJoinGuard &) = delete;

     private:
      bool joined_ = false;
    };

    std::atomic<size_t> cursor{0u};
    std::atomic<bool> failed{false};
    std::mutex err_mtx;
    std::exception_ptr first_err = nullptr;
    std::mutex done_mtx;
    std::condition_variable done_cv;
    size_t done_workers = 0u;
    std::vector<uint8_t> ran_ok(groups_to_run.size(), 0u);

    {
      ThreadJoinGuard guard(failed, n_workers);
      for (size_t wi = 0; wi < n_workers; ++wi) {
        guard.threads.emplace_back([&]() {
          try {
            sweep_detail::SweepWorkerState<W> ws(*net_, *plan_, cfg_, pre_,
                                                 exec_isa_);
            while (!failed.load(std::memory_order_acquire)) {
              const size_t slot =
                  cursor.fetch_add(1u, std::memory_order_relaxed);
              if (slot >= groups_to_run.size()) break;
              const size_t g = groups_to_run[slot];
              const size_t base = g * static_cast<size_t>(W);
              const int active = group_active_lanes(g);
              if (ws.run_group(base, active, result_, &failed, nullptr)) {
                ran_ok[slot] = 1u;
              }
            }
          } catch (...) {
            failed.store(true, std::memory_order_release);
            std::lock_guard<std::mutex> lk(err_mtx);
            if (!first_err) first_err = std::current_exception();
          }
          bool all_done = false;
          {
            std::lock_guard<std::mutex> lk(done_mtx);
            ++done_workers;
            all_done = (done_workers >= n_workers);
          }
          if (all_done) {
            done_cv.notify_one();
          }
        });
      }

      if (check_interrupt_cb) {
        std::unique_lock<std::mutex> lk(done_mtx);
        while (done_workers < n_workers) {
          done_cv.wait_for(lk, std::chrono::milliseconds(10),
                           [&]() { return done_workers >= n_workers; });
          if (done_workers >= n_workers) break;
          lk.unlock();
          try {
            check_interrupt_cb();
          } catch (...) {
            failed.store(true, std::memory_order_release);
            {
              std::lock_guard<std::mutex> elk(err_mtx);
              if (!first_err) first_err = std::current_exception();
            }
            break;
          }
          lk.lock();
        }
      }
      guard.join_all();
    }

    for (size_t slot = 0; slot < groups_to_run.size(); ++slot) {
      const size_t g = groups_to_run[slot];
      if (ran_ok[slot] != 0u) {
        completed_groups_[g] = 1u;
        result_.n_completed += group_active_lanes(g);
      } else {
        zero_group_outputs(g);
      }
    }
    done_.store(result_.n_completed == cfg_.n_sweep, std::memory_order_release);
    if (first_err) {
      std::rethrow_exception(first_err);
    }
#endif
  }

  std::shared_ptr<const CompiledNetwork> net_;
  std::shared_ptr<const MonitorPlan> plan_;
  SweepConfig cfg_;
  tvb::IsaKind exec_isa_{};
  ResolvedSweepDevice resolved_device_;
  sweep_detail::SweepPrecomputed pre_;
  uint64_t config_hash_ = 0u;
  uint64_t sweep_experiment_hash_ = 0u;
  std::vector<uint8_t> completed_groups_;
  SweepResult result_;
  std::atomic<bool> done_{false};
  mutable std::atomic<bool> busy_{false};
};

}  // namespace tvb::ir
