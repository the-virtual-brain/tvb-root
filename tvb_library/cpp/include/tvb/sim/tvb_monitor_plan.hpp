#pragma once
/// @file tvb_monitor_plan.hpp
/// @brief Pure C++17 immutable MonitorPlan compiler and validator for TVB C++ v2.
/// Contains zero mutable accumulators (all runtime state lives in IrRunner /
/// MonitorEngine). Zero Python / nanobind dependencies.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "tvb_balloon_windkessel.hpp"
#include "tvb_compiled_network.hpp"
#include "../core/tvb_enums.hpp"
#include "tvb_ir_specs.hpp"

namespace tvb::ir {

/// @addtogroup tvb_sim
/// @{

namespace detail {

inline bool valid_monitor_kind(MonitorKind k) {
  switch (k) {
    case MonitorKind::Raw:
    case MonitorKind::SubSample:
    case MonitorKind::TemporalAverage:
    case MonitorKind::GlobalAverage:
    case MonitorKind::SpatialAverage:
    case MonitorKind::AfferentCoupling:
    case MonitorKind::AfferentCouplingTemporalAverage:
    case MonitorKind::Projection:
    case MonitorKind::EEG:
    case MonitorKind::MEG:
    case MonitorKind::iEEG:
    case MonitorKind::Bold:
    case MonitorKind::BoldRegionROI:
    case MonitorKind::BalloonWindkessel:
      return true;
  }
  return false;
}

inline bool valid_monitor_scope(MonitorScope s) {
  return s == MonitorScope::Local || s == MonitorScope::Global;
}

inline bool valid_sample_mode(SampleMode m) {
  return m == SampleMode::Point || m == SampleMode::WindowAverage ||
         m == SampleMode::ClassicZeroInitWindow;
}

inline bool valid_mode_reduction(ModeReduction r) {
  return r == ModeReduction::Sum || r == ModeReduction::Preserve;
}

inline bool valid_noise_kind(NoiseKind k) {
  return k == NoiseKind::None || k == NoiseKind::Additive ||
         k == NoiseKind::Multiplicative;
}

inline bool valid_rng_kind(RngKind k) {
  return k == RngKind::None || k == RngKind::NumPyMT19937 ||
         k == RngKind::Philox4x32;
}

inline bool is_afferent_monitor(MonitorKind k) {
  return k == MonitorKind::AfferentCoupling ||
         k == MonitorKind::AfferentCouplingTemporalAverage;
}

inline bool is_projection_monitor(MonitorKind k) {
  return k == MonitorKind::Projection || k == MonitorKind::EEG ||
         k == MonitorKind::MEG || k == MonitorKind::iEEG;
}

inline bool is_bold_monitor(MonitorKind k) {
  return k == MonitorKind::Bold || k == MonitorKind::BoldRegionROI;
}

// Round-half-to-even integer rounding for positive values, matching Python 3's
// round(x) and ReferenceBackend.iround(x).
inline int iround_positive(double x, const char *ctx) {
  if (!std::isfinite(x) || x <= 0.0) {
    throw std::invalid_argument(std::string(ctx) + ": ratio must be finite and > 0");
  }
  const double fl = std::floor(x);
  const double frac = x - fl;
  double r = fl;
  if (frac > 0.5) {
    r = fl + 1.0;
  } else if (frac == 0.5 && std::fmod(fl, 2.0) != 0.0) {
    r = fl + 1.0;
  }
  if (r < 1.0 || r > static_cast<double>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument(std::string(ctx) + ": rounded istep out of range");
  }
  return static_cast<int>(r);
}

inline void hash_noise_spec(Fnv1a64 &h, const NoiseSpec &ns) {
  h.update_i32(static_cast<int32_t>(ns.kind));
  h.update_i32(static_cast<int32_t>(ns.rng_kind));
  h.update_u64(ns.seed);
  // Transient initial RNG state (mt_state, init_eta) is excluded from structural
  // plan_hash so checkpoints restore cleanly across continuation slices.
  h.update_f64(ns.ntau);
  h.update_u64(static_cast<uint64_t>(ns.nsig.size()));
  for (float v : ns.nsig) h.update_f32(v);
  h.update_i32(static_cast<int32_t>(ns.mul_equation.kind));
  for (double p : ns.mul_equation.params) h.update_f64(p);
}

}  // namespace detail

/// @brief Mapping entry from a global node index to a `(subnet_idx, local_node)` pair.
struct GlobalGatherEntry {
  int subnet_idx = 0;   ///< 0-based source subnetwork index.
  int local_node = 0;   ///< 0-based node index within @ref subnet_idx.
  int global_node = 0;  ///< 0-based global node index in the concatenated network space.
};

/// @brief Immutable compiled specification for a single simulation monitor.
struct CompiledMonitor {
  uint32_t monitor_idx = 0u;                           ///< 0-based monitor index in @ref MonitorPlan::monitors.
  MonitorKind kind = MonitorKind::TemporalAverage;     ///< Monitor kind.
  MonitorScope scope = MonitorScope::Global;           ///< Global or subnetwork-local observation scope.
  int subnet_idx = 0;                                  ///< Target subnetwork index (`0` for Global scope).
  double period = 1.0;                                 ///< Configured sampling period in ms.
  double clock_dt = 0.1;                               ///< Monitor input clock tick interval in ms.
  uint32_t cadence_K = 1;                              ///< Master-to-monitor tick cadence ratio (`1` for master clock).
  int istep = 1;                                       ///< Monitor input ticks per emitted sample.
  std::vector<int> voi_indices;                        ///< Resolved 0-based observed VOI indices.
  SampleMode sample_mode = SampleMode::WindowAverage;  ///< Sampling/windowing strategy.
  ModeReduction mode_reduction = ModeReduction::Sum;   ///< Mode reduction policy.
  double t0_offset = 0.0;                              ///< Timestamp offset added to emitted sample times (ms).

  int src_n_voi = 0;                                   ///< Total available VOIs (or cvars for afferent monitors) on source.
  int src_n_nodes = 0;                                 ///< Source spatial node count.
  int src_n_modes = 1;                                 ///< Source mode count per node.

  int n_voi = 0;                                       ///< Number of observed VOIs (`voi_indices.size()`).
  int n_space = 0;                                     ///< Emitted spatial channel/sensor/ROI count.
  int n_out_modes = 1;                                 ///< Emitted mode count (`1` when `mode_reduction == Sum`).

  int spatial_rows = 0;                                ///< Row count of @ref spatial_mean (`SpatialAverage`).
  int spatial_cols = 0;                                ///< Column count of @ref spatial_mean (`SpatialAverage`).
  std::vector<float> spatial_mean;                     ///< Dense row-major `(spatial_rows, spatial_cols)` pooling weights.

  bool post_step = true;                               ///< `AfferentCoupling*`: true = post-step, false = pre-step.
  bool classic_truncate_period = false;                ///< Truncate `period / clock_dt` instead of round-half-even.
  bool mosaic_legacy_timestamps = false;               ///< Quantize timestamps via `float64(float32(clock_dt))`.
  bool flush_partial_tail = false;                     ///< Emit trailing partial `WindowAvgMon` window on finalize.

  int n_sensors = 0;                                   ///< Output sensor count (`Projection`/`EEG`/`MEG`/`iEEG`).
  std::vector<float> gain;                             ///< Sanitized gain matrix `(n_sensors, src_n_nodes)`.
  std::vector<float> ref_vec;                          ///< EEG reference weights `(n_sensors,)` or empty.
  bool has_ref_vec = false;                            ///< True when EEG reference subtraction is active.
  std::vector<uint8_t> finite_row_mask;                ///< Length `n_sensors`: `1` iff finite & included in ref subtraction.
  std::vector<uint8_t> usable_row_mask;                ///< Length `n_sensors`: `1` iff sensor is usable.
  NoiseSpec obsnoise;                                  ///< Observation noise configuration for projection monitors.

  std::vector<double> hrf_kernel;                      ///< Reversed HRF convolution weights (`S >= 1`).
  int interim_istep = 1;                               ///< Monitor steps per 4 ms interim HRF slot.
  bool hrf_first_order = false;                        ///< True for `FirstOrderVolterra`: `(conv - 1.0) * hrf_k1_v0`.
  double hrf_k1_v0 = 1.0;                              ///< `FirstOrderVolterra` baseline multiplier.
  int n_rois = 0;                                      ///< ROI count for `BoldRegionROI`.
  std::vector<int32_t> roi_mapping;                    ///< Vertex-to-ROI map `(src_n_nodes,)` in `[0, n_rois)`.
  std::vector<double> inv_roi_counts;                  ///< Inverse vertex counts `1 / count(roi)` of length `n_rois`.

  int bw_drive_steps = 0;                              ///< Neural steps per 10 ms Balloon-Windkessel window.
  int bw_bold_steps = 0;                               ///< Number of 10 ms windows per emitted BOLD sample.
  double bw_drive_baseline = 0.0;                      ///< `BalloonWindkessel` neural drive baseline.
  double bw_drive_scale = 1.0;                         ///< `BalloonWindkessel` neural drive scale (`s^-2` per unit).
  tvb::balloon_windkessel::Parameters bw_params =
      tvb::balloon_windkessel::kNominalParameters;     ///< Validated Balloon-Windkessel biophysical parameters.

  bool use_gather_map = false;                         ///< True when Global monitor gathers across multiple subnets.
  std::vector<GlobalGatherEntry> gather_map;           ///< Global gather index mapping (`src_n_nodes` entries).
};

/// @brief Immutable compiled collection of monitors bound to a CompiledNetwork.
struct MonitorPlan {
  std::shared_ptr<const CompiledNetwork> network;      ///< Target compiled network IR.
  std::vector<CompiledMonitor> monitors;               ///< Compiled monitor specifications.
  uint64_t plan_hash = 0;                              ///< 64-bit FNV-1a structural hash of network + monitors.
};

/// @brief Validate and compile monitor specifications against a compiled network.
/// @param net Target compiled network IR (must not be null).
/// @param specs Declarative monitor specifications to compile.
/// @return Shared pointer to the immutable MonitorPlan.
/// @throws std::invalid_argument If `net` is null or any monitor specification is invalid.
/// @throws std::out_of_range If `subnet_idx`, `voi_indices`, `node_indices`, or `roi_mapping` entries are out of range.
inline std::shared_ptr<const MonitorPlan> plan_monitors(
    std::shared_ptr<const CompiledNetwork> net,
    const std::vector<MonitorSpec> &specs) {
  if (!net) {
    throw std::invalid_argument("plan_monitors: network must not be null");
  }

  auto plan = std::make_shared<MonitorPlan>();
  plan->network = net;
  plan->monitors.reserve(specs.size());

  const int n_sn = static_cast<int>(net->subnets.size());

  // Pre-validate global gather layout once if any Global monitor exists on
  // a multi-subnet network.
  bool global_layout_checked = false;
  int global_total_nodes = 0;
  int global_n_voi = 0;
  int global_n_cvar = 0;
  int global_n_modes = 0;
  bool global_same_voi = true;
  bool global_same_cvar = true;
  bool global_same_modes = true;
  std::vector<GlobalGatherEntry> global_gather_map;

  auto ensure_global_layout = [&]() {
    if (global_layout_checked) return;
    global_layout_checked = true;
    if (n_sn == 1) {
      global_total_nodes = net->subnets[0].n_nodes;
      global_n_voi = static_cast<int>(net->subnets[0].voi_specs.size());
      global_n_cvar = net->subnets[0].n_cvar;
      global_n_modes = net->subnets[0].n_modes;
      global_same_voi = true;
      global_same_cvar = true;
      global_same_modes = true;
      return;
    }

    global_n_voi = static_cast<int>(net->subnets[0].voi_specs.size());
    global_n_cvar = net->subnets[0].n_cvar;
    global_n_modes = net->subnets[0].n_modes;
    bool any_indices = false;
    bool all_indices = true;
    size_t total = 0;
    for (int s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net->subnets[static_cast<size_t>(s)];
      if (static_cast<int>(sn.voi_specs.size()) != global_n_voi) {
        global_same_voi = false;
      }
      if (sn.n_cvar != global_n_cvar) {
        global_same_cvar = false;
      }
      if (sn.n_modes != global_n_modes) {
        global_same_modes = false;
      }
      if (!sn.node_indices.empty()) {
        any_indices = true;
      } else {
        all_indices = false;
      }
      total += static_cast<size_t>(sn.n_nodes);
      if (total > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("plan_monitors: total global nodes overflow");
      }
    }
    global_total_nodes = static_cast<int>(total);

    if (any_indices && !all_indices) {
      throw std::invalid_argument(
          "plan_monitors: all subnets must provide node_indices when any subnet does");
    }

    global_gather_map.reserve(total);
    if (all_indices) {
      std::vector<uint8_t> seen(total, 0u);
      for (int s = 0; s < n_sn; ++s) {
        const CompiledSubnet &sn = net->subnets[static_cast<size_t>(s)];
        for (int j = 0; j < sn.n_nodes; ++j) {
          const int32_t gn = sn.node_indices[static_cast<size_t>(j)];
          if (gn < 0 || gn >= global_total_nodes) {
            throw std::out_of_range(
                "plan_monitors: node_indices entry outside [0, total_nodes)");
          }
          if (seen[static_cast<size_t>(gn)] != 0u) {
            throw std::invalid_argument(
                "plan_monitors: duplicate node_indices entry in global permutation");
          }
          seen[static_cast<size_t>(gn)] = 1u;
          global_gather_map.push_back(GlobalGatherEntry{s, j, static_cast<int>(gn)});
        }
      }
      for (uint8_t flag : seen) {
        if (flag == 0u) {
          throw std::invalid_argument(
              "plan_monitors: node_indices do not cover 0..total_nodes-1");
        }
      }
    } else {
      int offset = 0;
      for (int s = 0; s < n_sn; ++s) {
        const CompiledSubnet &sn = net->subnets[static_cast<size_t>(s)];
        for (int j = 0; j < sn.n_nodes; ++j) {
          global_gather_map.push_back(GlobalGatherEntry{s, j, offset + j});
        }
        offset += sn.n_nodes;
      }
    }
  };

  for (size_t mi = 0; mi < specs.size(); ++mi) {
    const MonitorSpec &ms = specs[mi];
    if (!detail::valid_monitor_kind(ms.kind)) {
      throw std::invalid_argument("plan_monitors: invalid MonitorKind");
    }
    if (!detail::valid_monitor_scope(ms.scope)) {
      throw std::invalid_argument("plan_monitors: invalid MonitorScope");
    }
    if (!detail::valid_sample_mode(ms.sample_mode)) {
      throw std::invalid_argument("plan_monitors: invalid SampleMode");
    }
    if (!detail::valid_mode_reduction(ms.mode_reduction)) {
      throw std::invalid_argument("plan_monitors: invalid ModeReduction");
    }
    if (!std::isfinite(ms.t0_offset)) {
      throw std::invalid_argument("plan_monitors: t0_offset must be finite");
    }

    const bool is_afferent = detail::is_afferent_monitor(ms.kind);
    const bool is_proj = detail::is_projection_monitor(ms.kind);
    const bool is_bold = detail::is_bold_monitor(ms.kind);
    const bool is_bw = (ms.kind == MonitorKind::BalloonWindkessel);

    CompiledMonitor cm;
    cm.monitor_idx = static_cast<uint32_t>(mi);
    cm.kind = ms.kind;
    cm.scope = ms.scope;
    cm.period = ms.period;
    cm.sample_mode = ms.sample_mode;
    cm.mode_reduction = is_proj || is_bw ? ModeReduction::Sum : ms.mode_reduction;
    cm.t0_offset = ms.t0_offset;
    cm.post_step = ms.post_step;
    cm.classic_truncate_period = ms.classic_truncate_period;
    cm.mosaic_legacy_timestamps = ms.mosaic_legacy_timestamps;
    cm.flush_partial_tail = ms.flush_partial_tail;

    if (ms.scope == MonitorScope::Local) {
      if (ms.subnet_idx < 0 || ms.subnet_idx >= n_sn) {
        throw std::out_of_range("plan_monitors: local monitor subnet_idx out of range");
      }
      const CompiledSubnet &sn = net->subnets[static_cast<size_t>(ms.subnet_idx)];
      cm.subnet_idx = ms.subnet_idx;
      cm.clock_dt = ms.use_master_clock ? net->dt0 : sn.dt;
      cm.cadence_K = ms.use_master_clock ? 1u : sn.K;
      cm.src_n_voi = is_afferent ? sn.n_cvar : static_cast<int>(sn.voi_specs.size());
      cm.src_n_nodes = sn.n_nodes;
      cm.src_n_modes = sn.n_modes;
      cm.use_gather_map = false;
    } else {
      ensure_global_layout();
      if (is_afferent) {
        if (!global_same_cvar) {
          throw std::invalid_argument(
              "plan_monitors: global afferent monitor requires uniform n_cvar across subnets");
        }
      } else {
        if (!global_same_voi) {
          throw std::invalid_argument(
              "plan_monitors: global monitor requires uniform VOI count across subnets");
        }
      }
      if (is_bw && (!global_same_modes || global_n_modes != 1)) {
        throw std::invalid_argument(
            "plan_monitors: BalloonWindkessel requires n_modes == 1 across all subnets");
      }
      if (cm.mode_reduction == ModeReduction::Preserve && !global_same_modes) {
        throw std::invalid_argument(
            "plan_monitors: ModeReduction::Preserve requires matching n_modes across subnets");
      }
      cm.subnet_idx = 0;
      cm.clock_dt = net->dt0;
      cm.cadence_K = 1u;
      cm.src_n_voi = is_afferent ? global_n_cvar : global_n_voi;
      cm.src_n_nodes = global_total_nodes;
      cm.src_n_modes = global_n_modes;
      if (n_sn > 1) {
        cm.use_gather_map = true;
        cm.gather_map = global_gather_map;
      } else {
        cm.use_gather_map = false;
      }
    }

    if (is_bw && cm.src_n_modes != 1) {
      throw std::invalid_argument(
          "plan_monitors: BalloonWindkessel requires n_modes == 1");
    }

    // Compute cadence / istep.
    if (ms.kind == MonitorKind::Raw) {
      cm.istep = 1;
      cm.period = cm.clock_dt;
    } else if (ms.kind == MonitorKind::AfferentCoupling) {
      cm.istep = 1;
      cm.period = cm.clock_dt;
      cm.sample_mode = SampleMode::Point;
    } else if (is_proj) {
      if (!std::isfinite(ms.period) || ms.period <= 0.0) {
        throw std::invalid_argument("plan_monitors: monitor period must be finite and > 0");
      }
      if (ms.classic_truncate_period) {
        const double ratio = ms.period / cm.clock_dt;
        if (!std::isfinite(ratio) || ratio <= 0.0 ||
            ratio > static_cast<double>(std::numeric_limits<int>::max())) {
          throw std::invalid_argument(
              "plan_monitors: truncated period/dt out of range");
        }
        cm.istep = std::max(1, static_cast<int>(ratio));
      } else {
        cm.istep = detail::iround_positive(ms.period / cm.clock_dt,
                                           "plan_monitors: period/dt");
      }
    } else if (is_bold) {
      if (!std::isfinite(ms.period) || ms.period <= 0.0) {
        throw std::invalid_argument("plan_monitors: Bold period must be finite and > 0");
      }
      cm.istep = std::max(
          1, detail::iround_positive(ms.period / cm.clock_dt,
                                     "plan_monitors: Bold period/dt"));
      if (ms.interim_istep < 0) {
        throw std::invalid_argument("plan_monitors: Bold interim_istep must be >= 0");
      }
      cm.interim_istep =
          (ms.interim_istep > 0)
              ? ms.interim_istep
              : std::max(1, detail::iround_positive(
                                4.0 / cm.clock_dt,
                                "plan_monitors: Bold 4ms interim_istep"));
    } else if (is_bw) {
      if (!std::isfinite(cm.clock_dt) || cm.clock_dt <= 0.0) {
        throw std::invalid_argument(
            "plan_monitors: BalloonWindkessel clock_dt must be finite and > 0");
      }
      const double d_ticks = std::round(10.0 / cm.clock_dt);
      if (!std::isfinite(d_ticks) || d_ticks < 1.0 ||
          d_ticks > static_cast<double>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "plan_monitors: BalloonWindkessel drive_steps out of range");
      }
      const int drive_steps = static_cast<int>(d_ticks);
      const float dt_f32 = static_cast<float>(cm.clock_dt);
      if (std::abs(static_cast<double>(drive_steps) * cm.clock_dt - 10.0) > 1e-6 ||
          static_cast<float>(10.0 / static_cast<double>(drive_steps)) != dt_f32 ||
          static_cast<float>(10.0 / static_cast<double>(drive_steps + 1)) == dt_f32 ||
          (drive_steps > 1 &&
           static_cast<float>(10.0 / static_cast<double>(drive_steps - 1)) == dt_f32)) {
        throw std::invalid_argument(
            "plan_monitors: BalloonWindkessel clock_dt must divide 10 ms");
      }
      if (!std::isfinite(ms.period) || ms.period <= 0.0) {
        throw std::invalid_argument(
            "plan_monitors: BalloonWindkessel period must be finite and > 0");
      }
      const double d_bold = ms.period / 10.0;
      const double r_bold = std::round(d_bold);
      // Cap bold_steps so both bold_steps * drive_steps and bold_steps * 2
      // (BwMon::kSubsteps) remain strictly within signed int range.
      const int max_bold_steps =
          std::numeric_limits<int>::max() / std::max(2, drive_steps);
      if (!std::isfinite(r_bold) || r_bold < 1.0 ||
          r_bold > static_cast<double>(max_bold_steps) ||
          std::abs(d_bold - r_bold) > 1e-6 * std::max(1.0, r_bold)) {
        throw std::invalid_argument(
            "plan_monitors: BalloonWindkessel period must be a positive integer multiple of 10 ms");
      }
      const int bold_steps = static_cast<int>(r_bold);
      cm.bw_drive_steps = drive_steps;
      cm.bw_bold_steps = bold_steps;
      cm.istep = bold_steps * drive_steps;
    } else {
      if (!std::isfinite(ms.period) || ms.period <= 0.0) {
        throw std::invalid_argument("plan_monitors: monitor period must be finite and > 0");
      }
      cm.istep = detail::iround_positive(ms.period / cm.clock_dt,
                                         "plan_monitors: period/dt");
    }

    // Validate voi_indices (single VOI selection applied once during observation).
    if (ms.voi_indices.empty()) {
      cm.voi_indices.resize(static_cast<size_t>(cm.src_n_voi));
      for (int v = 0; v < cm.src_n_voi; ++v) {
        cm.voi_indices[static_cast<size_t>(v)] = v;
      }
    } else {
      cm.voi_indices.reserve(ms.voi_indices.size());
      for (int v : ms.voi_indices) {
        if (v < 0 || v >= cm.src_n_voi) {
          throw std::out_of_range("plan_monitors: voi_indices entry out of range");
        }
        cm.voi_indices.push_back(v);
      }
    }
    cm.n_voi = static_cast<int>(cm.voi_indices.size());
    if (cm.n_voi <= 0) {
      throw std::invalid_argument(
          "plan_monitors: monitor observes 0 variables of interest");
    }
    cm.n_out_modes =
        (cm.mode_reduction == ModeReduction::Sum) ? 1 : cm.src_n_modes;

    if (is_bw && cm.n_voi != 1) {
      throw std::invalid_argument(
          "plan_monitors: BalloonWindkessel requires exactly 1 observed VOI");
    }

    // Per-kind spatial extent & payload validation.
    switch (ms.kind) {
      case MonitorKind::Raw:
      case MonitorKind::SubSample:
      case MonitorKind::TemporalAverage:
      case MonitorKind::AfferentCoupling:
      case MonitorKind::AfferentCouplingTemporalAverage:
        cm.n_space = cm.src_n_nodes;
        break;

      case MonitorKind::GlobalAverage:
        cm.n_space = 1;
        break;

      case MonitorKind::SpatialAverage: {
        if (ms.spatial_rows <= 0 || ms.spatial_cols != cm.src_n_nodes) {
          throw std::invalid_argument(
              "plan_monitors: SpatialAverage spatial_rows must be > 0 and spatial_cols == src_n_nodes");
        }
        const size_t expected =
            detail::checked_mul(static_cast<size_t>(ms.spatial_rows),
                                static_cast<size_t>(ms.spatial_cols),
                                "plan_monitors: spatial_mean size");
        if (ms.spatial_mean.size() != expected) {
          throw std::invalid_argument(
              "plan_monitors: spatial_mean size != spatial_rows * spatial_cols");
        }
        for (float sv : ms.spatial_mean) {
          if (!std::isfinite(sv)) {
            throw std::invalid_argument(
                "plan_monitors: spatial_mean entries must be finite");
          }
        }
        cm.spatial_rows = ms.spatial_rows;
        cm.spatial_cols = ms.spatial_cols;
        cm.spatial_mean = ms.spatial_mean;
        cm.n_space = ms.spatial_rows;
        break;
      }

      case MonitorKind::Projection:
      case MonitorKind::EEG:
      case MonitorKind::MEG:
      case MonitorKind::iEEG: {
        if (ms.n_sensors <= 0) {
          throw std::invalid_argument(
              "plan_monitors: Projection/EEG/MEG/iEEG requires n_sensors > 0");
        }
        const size_t expected_gain = detail::checked_mul(
            static_cast<size_t>(ms.n_sensors),
            static_cast<size_t>(cm.src_n_nodes),
            "plan_monitors: projection gain size");
        if (ms.gain.size() != expected_gain) {
          throw std::invalid_argument(
              "plan_monitors: gain size != n_sensors * src_n_nodes");
        }
        if (!ms.usable_sensors.empty() &&
            ms.usable_sensors.size() != static_cast<size_t>(ms.n_sensors)) {
          throw std::invalid_argument(
              "plan_monitors: usable_sensors length != n_sensors");
        }

        cm.n_sensors = ms.n_sensors;
        cm.n_space = ms.n_sensors;
        cm.gain.resize(expected_gain, 0.0f);
        cm.finite_row_mask.assign(static_cast<size_t>(ms.n_sensors), 1u);
        cm.usable_row_mask.assign(static_cast<size_t>(ms.n_sensors), 1u);

        for (int s = 0; s < ms.n_sensors; ++s) {
          const bool usable =
              ms.usable_sensors.empty() ||
              ms.usable_sensors[static_cast<size_t>(s)] != 0u;
          const size_t row_off =
              static_cast<size_t>(s) * static_cast<size_t>(cm.src_n_nodes);
          bool all_finite = true;
          for (int j = 0; j < cm.src_n_nodes; ++j) {
            const float g = ms.gain[row_off + static_cast<size_t>(j)];
            if (!std::isfinite(g)) {
              all_finite = false;
              cm.gain[row_off + static_cast<size_t>(j)] = 0.0f;
            } else {
              cm.gain[row_off + static_cast<size_t>(j)] = usable ? g : 0.0f;
            }
          }
          cm.usable_row_mask[static_cast<size_t>(s)] = usable ? 1u : 0u;
          cm.finite_row_mask[static_cast<size_t>(s)] =
              (usable && all_finite) ? 1u : 0u;
        }

        if (ms.kind == MonitorKind::EEG &&
            net->profile == ScientificProfile::ClassicCompat) {
          // Match TVB Python EEG.config_for_sim: super().config_for_sim zeroes
          // gain[~usable] and gain[~isfinite] before _ref_vec_mask is computed,
          // so all sensor rows (including unusable channels with obsnoise) are
          // included in average/electrode reference subtraction.
          std::fill(cm.finite_row_mask.begin(), cm.finite_row_mask.end(), 1u);
        }

        if (ms.kind == MonitorKind::EEG) {
          if (!ms.ref_vec.empty() &&
              ms.ref_vec.size() != static_cast<size_t>(ms.n_sensors)) {
            throw std::invalid_argument(
                "plan_monitors: EEG ref_vec length must be 0 or n_sensors");
          }
          cm.ref_vec = ms.ref_vec;
          cm.has_ref_vec = false;
          for (size_t s = 0; s < cm.ref_vec.size(); ++s) {
            if (!std::isfinite(cm.ref_vec[s])) {
              throw std::invalid_argument(
                  "plan_monitors: EEG ref_vec entries must be finite");
            }
            if (cm.finite_row_mask[s] != 0u && cm.ref_vec[s] != 0.0f) {
              cm.has_ref_vec = true;
            }
          }
        }

        if (!detail::valid_noise_kind(ms.obsnoise.kind)) {
          throw std::invalid_argument("plan_monitors: invalid obsnoise NoiseKind");
        }
        if (!detail::valid_rng_kind(ms.obsnoise.rng_kind)) {
          throw std::invalid_argument("plan_monitors: invalid obsnoise RngKind");
        }
        if (!std::isfinite(ms.obsnoise.ntau) || ms.obsnoise.ntau < 0.0) {
          throw std::invalid_argument(
              "plan_monitors: obsnoise ntau must be finite and >= 0");
        }
        for (float v : ms.obsnoise.nsig) {
          if (!std::isfinite(v) || v < 0.0f) {
            throw std::invalid_argument(
                "plan_monitors: obsnoise nsig entries must be finite and >= 0");
          }
        }
        if (ms.obsnoise.kind != NoiseKind::None) {
          if (ms.obsnoise.has_mt_state) {
            if (ms.obsnoise.mt_state.pos < 0 || ms.obsnoise.mt_state.pos > 624 ||
                (ms.obsnoise.mt_state.has_gauss != 0 &&
                 ms.obsnoise.mt_state.has_gauss != 1) ||
                !std::isfinite(ms.obsnoise.mt_state.cached_gauss)) {
              throw std::invalid_argument(
                  "plan_monitors: invalid obsnoise NumPyMT19937State");
            }
          }
          const size_t n_vs = detail::checked_mul(
              static_cast<size_t>(cm.n_voi),
              static_cast<size_t>(cm.n_sensors),
              "plan_monitors: obsnoise n_voi*n_sensors");
          const size_t nsig_sz = ms.obsnoise.nsig.size();
          if (nsig_sz != 0u && nsig_sz != 1u &&
              nsig_sz != static_cast<size_t>(cm.n_sensors) &&
              nsig_sz != static_cast<size_t>(cm.n_voi) &&
              nsig_sz != n_vs) {
            throw std::invalid_argument(
                "plan_monitors: obsnoise nsig size incompatible with (n_voi, n_sensors)");
          }
          for (double p : ms.obsnoise.mul_equation.params) {
            if (!std::isfinite(p)) {
              throw std::invalid_argument(
                  "plan_monitors: obsnoise mul_equation params must be finite");
            }
          }
          const size_t eta_sz = ms.obsnoise.init_eta.size();
          if (eta_sz != 0u && eta_sz != static_cast<size_t>(cm.n_sensors) &&
              eta_sz != n_vs) {
            throw std::invalid_argument(
                "plan_monitors: obsnoise init_eta size must be 0, n_sensors, or n_voi*n_sensors");
          }
          for (double e : ms.obsnoise.init_eta) {
            if (!std::isfinite(e)) {
              throw std::invalid_argument(
                  "plan_monitors: obsnoise init_eta entries must be finite");
            }
          }
        }
        cm.obsnoise = ms.obsnoise;
        break;
      }

      case MonitorKind::Bold:
      case MonitorKind::BoldRegionROI: {
        if (ms.hrf_kernel.empty()) {
          throw std::invalid_argument(
              "plan_monitors: Bold/BoldRegionROI requires non-empty hrf_kernel");
        }
        for (double w : ms.hrf_kernel) {
          if (!std::isfinite(w)) {
            throw std::invalid_argument(
                "plan_monitors: Bold hrf_kernel entries must be finite");
          }
        }
        if (!std::isfinite(ms.hrf_k1_v0)) {
          throw std::invalid_argument(
              "plan_monitors: Bold hrf_k1_v0 must be finite");
        }
        cm.hrf_kernel = ms.hrf_kernel;
        cm.hrf_first_order = ms.hrf_first_order;
        cm.hrf_k1_v0 = ms.hrf_k1_v0;

        if (ms.kind == MonitorKind::Bold) {
          cm.n_space = cm.src_n_nodes;
        } else {
          if (ms.n_rois <= 0) {
            throw std::invalid_argument(
                "plan_monitors: BoldRegionROI requires n_rois > 0");
          }
          if (ms.roi_mapping.size() != static_cast<size_t>(cm.src_n_nodes)) {
            throw std::invalid_argument(
                "plan_monitors: BoldRegionROI roi_mapping size != src_n_nodes");
          }
          std::vector<int> counts(static_cast<size_t>(ms.n_rois), 0);
          for (int32_t r : ms.roi_mapping) {
            if (r < 0 || r >= ms.n_rois) {
              throw std::out_of_range(
                  "plan_monitors: BoldRegionROI roi_mapping entry outside [0, n_rois)");
            }
            counts[static_cast<size_t>(r)] += 1;
          }
          cm.n_rois = ms.n_rois;
          cm.roi_mapping = ms.roi_mapping;
          cm.inv_roi_counts.resize(static_cast<size_t>(ms.n_rois), 0.0);
          for (int r = 0; r < ms.n_rois; ++r) {
            const int c = counts[static_cast<size_t>(r)];
            cm.inv_roi_counts[static_cast<size_t>(r)] =
                (c > 0) ? (1.0 / static_cast<double>(c)) : 0.0;
          }
          cm.n_space = ms.n_rois;
        }

        // Overflow-check Bold stock buffers (vertex/node source space).
        const size_t src_elems = detail::checked_mul(
            detail::checked_mul(static_cast<size_t>(cm.n_voi),
                                static_cast<size_t>(cm.src_n_nodes),
                                "plan_monitors: Bold n_voi*src_n_nodes"),
            static_cast<size_t>(cm.n_out_modes),
            "plan_monitors: Bold src_elems");
        (void)detail::checked_mul(static_cast<size_t>(cm.interim_istep),
                                  src_elems,
                                  "plan_monitors: Bold interim_stock size");
        (void)detail::checked_mul(cm.hrf_kernel.size(), src_elems,
                                  "plan_monitors: Bold hrf_stock size");
        break;
      }

      case MonitorKind::BalloonWindkessel: {
        if (!std::isfinite(ms.bw_drive_baseline) ||
            !std::isfinite(ms.bw_drive_scale)) {
          throw std::invalid_argument(
              "plan_monitors: BalloonWindkessel drive calibration must be finite");
        }
        if (ms.bw_params.empty()) {
          cm.bw_params = tvb::balloon_windkessel::kNominalParameters;
        } else if (ms.bw_params.size() == 10u) {
          cm.bw_params = tvb::balloon_windkessel::Parameters{
              ms.bw_params[0], ms.bw_params[1], ms.bw_params[2], ms.bw_params[3],
              ms.bw_params[4], ms.bw_params[5], ms.bw_params[6], ms.bw_params[7],
              ms.bw_params[8], ms.bw_params[9]};
          if (!tvb::balloon_windkessel::detail::valid_parameters(cm.bw_params)) {
            throw std::invalid_argument(
                "plan_monitors: invalid BalloonWindkessel parameters");
          }
        } else {
          throw std::invalid_argument(
              "plan_monitors: bw_params must be empty or have length 10");
        }
        cm.bw_drive_baseline = ms.bw_drive_baseline;
        cm.bw_drive_scale = ms.bw_drive_scale;
        cm.n_space = cm.src_n_nodes;
        break;
      }
    }

    // Checked output sample & classic stock sizes.
    const size_t sample_elems = detail::checked_mul(
        detail::checked_mul(static_cast<size_t>(cm.n_voi),
                            static_cast<size_t>(cm.n_space),
                            "plan_monitors: n_voi*n_space"),
        static_cast<size_t>(cm.n_out_modes),
        "plan_monitors: sample_elems");
    if (cm.sample_mode == SampleMode::ClassicZeroInitWindow &&
        !is_proj && !is_bold && !is_bw) {
      (void)detail::checked_mul(static_cast<size_t>(cm.istep), sample_elems,
                                "plan_monitors: classic_stock size");
    }

    plan->monitors.push_back(std::move(cm));
  }

  // Deterministic 64-bit FNV-1a plan_hash combining network_hash + all monitor fields.
  detail::Fnv1a64 h;
  h.update_u32(2u);  // schema tag (v2 with full M3a monitor kinds)
  h.update_u64(net->network_hash);
  h.update_u64(static_cast<uint64_t>(plan->monitors.size()));
  for (const CompiledMonitor &cm : plan->monitors) {
    h.update_u32(cm.monitor_idx);
    h.update_i32(static_cast<int32_t>(cm.kind));
    h.update_i32(static_cast<int32_t>(cm.scope));
    h.update_i32(cm.subnet_idx);
    h.update_f64(cm.period);
    h.update_f64(cm.clock_dt);
    h.update_u32(cm.cadence_K);
    h.update_i32(cm.istep);
    h.update_i32(static_cast<int32_t>(cm.sample_mode));
    h.update_i32(static_cast<int32_t>(cm.mode_reduction));
    h.update_f64(cm.t0_offset);
    h.update_i32(cm.src_n_voi);
    h.update_i32(cm.src_n_nodes);
    h.update_i32(cm.src_n_modes);
    h.update_i32(cm.n_voi);
    h.update_i32(cm.n_space);
    h.update_i32(cm.n_out_modes);
    h.update_u64(static_cast<uint64_t>(cm.voi_indices.size()));
    for (int v : cm.voi_indices) h.update_i32(v);
    h.update_i32(cm.spatial_rows);
    h.update_i32(cm.spatial_cols);
    h.update_u64(static_cast<uint64_t>(cm.spatial_mean.size()));
    for (float v : cm.spatial_mean) h.update_f32(v);

    h.update_u32(cm.post_step ? 1u : 0u);
    h.update_u32(cm.classic_truncate_period ? 1u : 0u);
    h.update_u32(cm.mosaic_legacy_timestamps ? 1u : 0u);
    h.update_u32(cm.flush_partial_tail ? 1u : 0u);

    h.update_i32(cm.n_sensors);
    h.update_u64(static_cast<uint64_t>(cm.gain.size()));
    for (float v : cm.gain) h.update_f32(v);
    h.update_u64(static_cast<uint64_t>(cm.ref_vec.size()));
    for (float v : cm.ref_vec) h.update_f32(v);
    h.update_u32(cm.has_ref_vec ? 1u : 0u);
    h.update_u64(static_cast<uint64_t>(cm.finite_row_mask.size()));
    if (!cm.finite_row_mask.empty()) {
      h.update_bytes(cm.finite_row_mask.data(), cm.finite_row_mask.size());
    }
    h.update_u64(static_cast<uint64_t>(cm.usable_row_mask.size()));
    if (!cm.usable_row_mask.empty()) {
      h.update_bytes(cm.usable_row_mask.data(), cm.usable_row_mask.size());
    }
    detail::hash_noise_spec(h, cm.obsnoise);

    h.update_u64(static_cast<uint64_t>(cm.hrf_kernel.size()));
    for (double w : cm.hrf_kernel) h.update_f64(w);
    h.update_i32(cm.interim_istep);
    h.update_u32(cm.hrf_first_order ? 1u : 0u);
    h.update_f64(cm.hrf_k1_v0);
    h.update_i32(cm.n_rois);
    h.update_u64(static_cast<uint64_t>(cm.roi_mapping.size()));
    for (int32_t r : cm.roi_mapping) h.update_i32(r);
    h.update_u64(static_cast<uint64_t>(cm.inv_roi_counts.size()));
    for (double ic : cm.inv_roi_counts) h.update_f64(ic);

    h.update_i32(cm.bw_drive_steps);
    h.update_i32(cm.bw_bold_steps);
    h.update_f64(cm.bw_drive_baseline);
    h.update_f64(cm.bw_drive_scale);
    h.update_f64(cm.bw_params.signal_decay_s);
    h.update_f64(cm.bw_params.flow_feedback_s2);
    h.update_f64(cm.bw_params.transit_time_s);
    h.update_f64(cm.bw_params.grubb_exponent);
    h.update_f64(cm.bw_params.resting_extraction);
    h.update_f64(cm.bw_params.intravascular_ratio);
    h.update_f64(cm.bw_params.frequency_offset_hz);
    h.update_f64(cm.bw_params.relaxation_rate_per_s);
    h.update_f64(cm.bw_params.echo_time_s);
    h.update_f64(cm.bw_params.resting_blood_volume);

    h.update_u32(cm.use_gather_map ? 1u : 0u);
    h.update_u64(static_cast<uint64_t>(cm.gather_map.size()));
    for (const GlobalGatherEntry &ge : cm.gather_map) {
      h.update_i32(ge.subnet_idx);
      h.update_i32(ge.local_node);
      h.update_i32(ge.global_node);
    }
  }
  plan->plan_hash = h.digest();

  return plan;
}

/// @}

}  // namespace tvb::ir
