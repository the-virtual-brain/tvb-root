// Backend-agnostic GPU parameter sweep arena planner, chunked command-tape
// recorder, and output scatterer shared across Vulkan 1.1, Metal 2.3, and
// browser WebGPU (Emscripten).

#ifndef TVB_GPU_SWEEP_PLAN_BASE_HPP
#define TVB_GPU_SWEEP_PLAN_BASE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../tvb_features.hpp"
#include "../tvb_rng.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_monitor_engines.hpp"
#include "tvb_monitor_plan.hpp"

namespace tvb::ir::gpu_sweep {

// ---------------------------------------------------------------------------
// Dense Pipeline IDs & Command-Tape Constants (matching tvb_arena.wgsl)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kNumCoreSweepShaders = 18u;
inline constexpr uint32_t kNumSweepPipelines = 52u;
inline constexpr uint32_t kNumDlPipelines = 20u;

inline constexpr uint32_t kCmdBarrierBefore = 1u;
inline constexpr uint32_t kMaxCmdsPerChunk = 4096u;
inline constexpr uint32_t kDlMaxCmdsPerChunk = 2048u;
inline constexpr uint32_t kChunkSteps = 512u;

inline constexpr int32_t sweep_core_to_pid(uint32_t core_id) {
  return (core_id < kNumCoreSweepShaders ||
          (core_id >= 49u && core_id < kNumSweepPipelines))
             ? static_cast<int32_t>(core_id)
             : -1;
}

inline constexpr int32_t sweep_model_id_to_pid(int model_id) {
  switch (model_id) {
    case 0:
      return 18;
    case 10:
      return 19;
    case 11:
      return 20;
    case 12:
      return 21;
    default:
      if (model_id >= 100 && model_id <= 126) {
        return (model_id - 100) + 22;
      }
      return -1;
  }
}

// ---------------------------------------------------------------------------
// Bit-Encoding & Overflow-Checked Sizing Helpers
// ---------------------------------------------------------------------------

inline uint32_t f32_bits(float v) {
  uint32_t u = 0u;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

inline void push_f64_words(std::vector<uint32_t> &dst, double v) {
  uint64_t u = 0u;
  std::memcpy(&u, &v, sizeof(u));
  dst.push_back(static_cast<uint32_t>(u & 0xFFFFFFFFull));
  dst.push_back(static_cast<uint32_t>(u >> 32));
}

inline void write_f64_words(uint32_t *dst, double v) {
  uint64_t u = 0u;
  std::memcpy(&u, &v, sizeof(u));
  dst[0] = static_cast<uint32_t>(u & 0xFFFFFFFFull);
  dst[1] = static_cast<uint32_t>(u >> 32);
}

inline double read_f64_words(const uint32_t *src) {
  const uint64_t u =
      static_cast<uint64_t>(src[0]) | (static_cast<uint64_t>(src[1]) << 32);
  double v = 0.0;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}

inline uint32_t align2(uint32_t w) { return (w + 1u) & ~1u; }

inline size_t checked_mul_sz(size_t a, size_t b, const char *ctx) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error(std::string(ctx) + ": size_t overflow");
  }
  return a * b;
}

inline uint32_t checked_u32(size_t v, const char *ctx) {
  if (v > static_cast<size_t>(std::numeric_limits<uint32_t>::max() - 16u)) {
    throw std::overflow_error(std::string(ctx) + ": uint32 word offset overflow");
  }
  return static_cast<uint32_t>(v);
}

inline size_t checked_add_sz(size_t a, size_t b, const char *ctx) {
  if (b > std::numeric_limits<size_t>::max() - a) {
    throw std::overflow_error(std::string(ctx) + ": size_t overflow");
  }
  return a + b;
}

inline uint32_t checked_mul_u32(size_t a, size_t b, const char *ctx) {
  return checked_u32(checked_mul_sz(a, b, ctx), ctx);
}

inline uint32_t checked_mul3_u32(size_t a, size_t b, size_t c,
                                 const char *ctx) {
  return checked_u32(checked_mul_sz(checked_mul_sz(a, b, ctx), c, ctx), ctx);
}

// ---------------------------------------------------------------------------
// 7-Binding Uniform Structs & Chunked Command-Tape ABI
// ---------------------------------------------------------------------------

struct PushConstants {
  uint32_t idx0 = 0u;
  uint32_t idx1 = 0u;
  uint32_t idx2 = 0u;
  uint32_t idx3 = 0u;
  uint32_t u0 = 0u;
  uint32_t u1 = 0u;
  uint32_t f0 = 0u;
  uint32_t f1 = 0u;
  uint32_t u2 = 0u;
  uint32_t u3 = 0u;
  uint32_t pad0 = 0u;
  uint32_t pad1 = 0u;
  uint32_t pad2 = 0u;
  uint32_t pad3 = 0u;
  uint32_t pad4 = 0u;
  uint32_t pad5 = 0u;
};
static_assert(sizeof(PushConstants) == 64u, "PushConstants must be 64 bytes");

struct DirectoryUbo {
  uint32_t dims[4]{};
  uint32_t counts[4]{};
  uint32_t flags[4]{};
  uint32_t tables_off[4]{};
  uint32_t feat_tables_off[4]{};
  uint32_t scratch_off[4]{};
  uint32_t feat_cfg[4]{};
  uint32_t band_bits[4]{};
};
static_assert(sizeof(DirectoryUbo) == 128u, "DirectoryUbo must be 128 bytes");

struct GpuChunkTape {
  uint32_t n_cmds = 0u;
  std::vector<uint32_t> cmd_meta; /* n_cmds * 4: [pid, wg_x, cmd_idx, flags] */
  std::vector<uint32_t> pc_words; /* n_cmds * 16 */
};

struct GpuPreparedBatchPlan {
  uint32_t n_sweep_rows = 0u;
  uint32_t b_stride = 16u;
  std::vector<uint32_t> static_words;
  std::vector<uint32_t> sim_init_words;
  std::vector<uint32_t> mf_init_words;
  std::array<uint32_t, 32> ubo_words{};
  size_t sim_total_words = 16u;
  size_t mf_total_words = 16u;
  size_t mf_init_total_words = 0u;
  size_t out_total_words = 16u;
  size_t flags_total_words = 16u;
  bool need_hybrid_host_mf_readback = false;
  uint64_t used_pids_mask = 0ull;
  std::vector<GpuChunkTape> chunks;
  std::vector<size_t> batch_rows;
};

// Shared chunk builder for generic 20-op DL forward/backward tapes.
inline uint32_t build_dl_tape_batch_plan(
    const std::vector<uint32_t> &static_words,
    const std::vector<uint32_t> &sim_init_words,
    const std::vector<uint32_t> &mf_init_words, const uint32_t *cmd_meta_ptr,
    size_t n_cmds, const uint32_t *pc_words_ptr, uint32_t sim_total_words,
    uint32_t mf_total_words, uint32_t out_total_words,
    uint32_t flags_total_words, uint32_t max_wg_x, bool insert_barriers,
    GpuPreparedBatchPlan &bp_out) {
  if (max_wg_x == 0u) max_wg_x = 65535u;
  bp_out = GpuPreparedBatchPlan{};
  bp_out.n_sweep_rows = 1u;
  bp_out.b_stride = 0u;
  bp_out.static_words = static_words;
  bp_out.sim_init_words = sim_init_words;
  bp_out.mf_init_words = mf_init_words;
  bp_out.ubo_words.fill(0u);
  bp_out.sim_total_words =
      std::max<size_t>(std::max<size_t>(1u, sim_total_words), sim_init_words.size());
  bp_out.mf_total_words =
      std::max<size_t>(std::max<size_t>(1u, mf_total_words), mf_init_words.size());
  bp_out.mf_init_total_words = mf_init_words.size();
  bp_out.out_total_words = static_cast<size_t>(out_total_words);
  bp_out.flags_total_words = std::max<size_t>(1u, flags_total_words);
  bp_out.need_hybrid_host_mf_readback = false;

  uint32_t used_dl_mask = 0u;
  size_t base_cmd = 0u;
  while (base_cmd < n_cmds) {
    const size_t rem = n_cmds - base_cmd;
    const uint32_t cnt =
        static_cast<uint32_t>(std::min<size_t>(rem, kDlMaxCmdsPerChunk));
    GpuChunkTape ch;
    ch.n_cmds = cnt;
    ch.cmd_meta.resize(static_cast<size_t>(cnt) * 4u);
    ch.pc_words.assign(pc_words_ptr + base_cmd * 16u,
                       pc_words_ptr + (base_cmd + cnt) * 16u);
    for (uint32_t j = 0u; j < cnt; ++j) {
      const size_t g = base_cmd + static_cast<size_t>(j);
      const uint32_t pid = cmd_meta_ptr[g * 4u + 0u];
      if (pid >= kNumDlPipelines) {
        throw std::invalid_argument(
            "DL tape command pid out of range [0, 19]: " + std::to_string(pid));
      }
      used_dl_mask |= (1u << pid);
      const uint32_t raw_wg_x = cmd_meta_ptr[g * 4u + 1u];
      const uint32_t raw_flags = cmd_meta_ptr[g * 4u + 3u];
      ch.cmd_meta[static_cast<size_t>(j) * 4u + 0u] = pid;
      ch.cmd_meta[static_cast<size_t>(j) * 4u + 1u] =
          (raw_wg_x > max_wg_x) ? max_wg_x : raw_wg_x;
      ch.cmd_meta[static_cast<size_t>(j) * 4u + 2u] = j;
      ch.cmd_meta[static_cast<size_t>(j) * 4u + 3u] =
          raw_flags | ((insert_barriers && g > 0u) ? kCmdBarrierBefore : 0u);
    }
    bp_out.chunks.push_back(std::move(ch));
    base_cmd += static_cast<size_t>(cnt);
  }
  return used_dl_mask;
}

// ---------------------------------------------------------------------------
// Arena Layout Metadata
// ---------------------------------------------------------------------------

inline uint32_t feature_code_from_name(const std::string &fn) {
  if (fn == "mean") return 0u;
  if (fn == "var") return 1u;
  if (fn == "std") return 2u;
  if (fn == "min") return 3u;
  if (fn == "max") return 4u;
  if (fn == "rms") return 5u;
  if (fn == "abs_energy") return 6u;
  if (fn == "average_power") return 7u;
  if (fn == "auc") return 8u;
  if (fn == "auc_trapz") return 9u;
  if (fn == "zero_crossing") return 10u;
  if (fn == "burstiness") return 11u;
  if (fn == "moments") return 12u;
  if (fn == "skewness") return 13u;
  if (fn == "kurtosis") return 14u;
  if (fn == "centroid") return 15u;
  if (fn == "median") return 16u;
  if (fn == "mad") return 17u;
  if (fn == "median_abs_dev") return 18u;
  if (fn == "iqr") return 19u;
  if (fn == "entropy") return 20u;
  if (fn == "psd_raw") return 21u;
  if (fn == "spectrum_stats") return 22u;
  if (fn == "spectrum_auc") return 23u;
  if (fn == "spectrum_moments") return 24u;
  if (fn == "fc_tril") return 25u;
  if (fn == "fc_fisher_z") return 26u;
  if (fn == "fc_summary") return 27u;
  if (fn == "fc_sc_corr") return 28u;
  if (fn == "fcd_summary") return 29u;
  return 0xFFFFFFFFu;
}

inline void write_static_eq_block(std::vector<uint32_t> &sw,
                                  const EquationSpec &eq) {
  sw.push_back(static_cast<uint32_t>(eq.kind));
  sw.push_back(0u);
  for (size_t i = 0; i < 8u; ++i) {
    const double v = (i < eq.params.size()) ? eq.params[i] : 0.0;
    push_f64_words(sw, v);
  }
}

struct SubnetLayout {
  uint32_t H_cap = 1u;
  uint32_t mul_eq_off = 0xFFFFFFFFu;
  uint32_t st_hcv_off = 0xFFFFFFFFu;
  uint32_t st_sv_mask_off = 0u;
  uint32_t st_sv_lo_off = 0xFFFFFFFFu;
  uint32_t st_sv_hi_off = 0xFFFFFFFFu;
  uint32_t st_clamp_idx_off = 0xFFFFFFFFu;
  uint32_t st_clamp_val_off = 0xFFFFFFFFu;
  uint32_t st_rmap_off = 0xFFFFFFFFu;
  uint32_t st_inv_roi_off = 0xFFFFFFFFu;
  uint32_t st_roi_ptr_off = 0xFFFFFFFFu;
  uint32_t st_roi_vert_off = 0xFFFFFFFFu;
  uint32_t st_lc_off = 0xFFFFFFFFu;
  uint32_t st_nsig_off = 0xFFFFFFFFu;
  uint32_t stim_start_idx = 0u;

  // Per-row SimArena element counts (multiplied by B_stride to get word off)
  uint32_t x_off = 0u;
  uint32_t xi_off = 0u;
  uint32_t dx_off = 0u;
  uint32_t k2_off = 0u;
  uint32_t k3_off = 0u;
  uint32_t k4_off = 0u;
  uint32_t stim_dx_off = 0xFFFFFFFFu;
  uint32_t c_off = 0u;
  uint32_t c2_off = 0xFFFFFFFFu;
  uint32_t pre_c_off = 0xFFFFFFFFu;
  uint32_t post_c_off = 0xFFFFFFFFu;
  uint32_t p_off = 0u;
  uint32_t derived_off = 0xFFFFFFFFu;
  uint32_t stim_scale_off = 0u;
  uint32_t lc_val_off = 0xFFFFFFFFu;
  uint32_t ring_off = 0xFFFFFFFFu;
  uint32_t noise_off = 0xFFFFFFFFu;
  uint32_t nsig_w_off = 0xFFFFFFFFu;
  uint32_t noise_scale_off = 0xFFFFFFFFu;
  uint32_t ou_eta_off = 0xFFFFFFFFu;
  uint32_t philox_key_off = 0xFFFFFFFFu;
  uint32_t mt_state_off = 0xFFFFFFFFu;

  // Scratch pooled hist buffer in SimArena for hist_is_roi
  uint32_t roi_hist_tmp_off = 0xFFFFFFFFu;
  // Scratch src_xi_roi_buf for stage2 & src_is_roi
  uint32_t src_xi_roi_off = 0xFFFFFFFFu;
  // Scratch tgt_x_roi_buf for has_pre & tgt_state_is_roi (1 cvar * n_rois * n_modes)
  uint32_t tgt_x_roi_off = 0xFFFFFFFFu;

  bool has_sd_stim = false;
  bool noise_active = false;
  bool coloured = false;
  bool has_nsig_ov = false;
  bool has_noise_scale_ov = false;
  RngKind eff_rng_kind = RngKind::None;
  double E = 0.0;
  double sqrt_1_E2 = 0.0;
  double dt_sqrt_lambda = 0.0;
  double sqrt_dt = 0.0;
};

struct ProjLayout {
  uint32_t csc_off = 0xFFFFFFFFu;
  uint32_t indptr_off = 0u;
  uint32_t indices_off = 0u;
  uint32_t weights_off = 0u;
  uint32_t idelays_off = 0u;
  uint32_t lengths_off = 0xFFFFFFFFu;
  uint32_t mode_map_off = 0u;
  uint32_t ch_desc_off = 0u;

  uint32_t cfp_off = 0u;
  uint32_t scale_off = 0u;
  uint32_t cv_w_off = 0xFFFFFFFFu;
  uint32_t idelays_w_off = 0xFFFFFFFFu;
  uint32_t tmp_ps_c0_off = 0xFFFFFFFFu;
  uint32_t roi_c_off = 0xFFFFFFFFu;
  bool has_cv_ov = false;
  bool csr_row_is_roi = false;
  uint32_t cfp_stride_floats = 8u;
};

struct MonLayout {
  uint32_t voi_specs_off = 0u;
  uint32_t gather_off = 0xFFFFFFFFu;
  uint32_t mon_mat_off = 0xFFFFFFFFu;
  uint32_t bwp_off = 0xFFFFFFFFu;
  uint32_t roi_aux_off = 0xFFFFFFFFu;

  uint32_t mf_state_off = 0xFFFFFFFFu;
  uint32_t staging_off = 0xFFFFFFFFu;
  uint32_t out_mon_off = 0xFFFFFFFFu;
  uint32_t bw_pois_off = 0xFFFFFFFFu;

  // Sub-offsets within mf_state_off for ProjectionMon (relative to MonFeatArena 0)
  uint32_t proj_pkey_off = 0xFFFFFFFFu;
  uint32_t proj_mt_off = 0xFFFFFFFFu;
  uint32_t proj_eta_off = 0xFFFFFFFFu;
  uint32_t proj_obs_scale_off = 0xFFFFFFFFu;
  RngKind eff_obs_rng = RngKind::None;
  bool has_obs_scale_ov = false;

  uint32_t n_emit = 0u;
  uint32_t n_elem = 0u;
  uint32_t src_elems = 0u;
  bool is_point = false;
  bool is_window_avg = false;
  bool is_bold = false;
  bool is_bw = false;
  bool is_proj = false;
};

struct FeatEntryMeta {
  uint32_t fi = 0u;
  uint32_t fc = 0u;
  uint32_t param0 = 0u;
  uint32_t out_off = 0xFFFFFFFFu;
  uint32_t n_comp = 1u;
  uint32_t n_freq = 0u;
  uint32_t row_elems = 0u;
  bool is_psd_raw = false;
  bool is_multi_comp = false;
  bool is_pair_feature = false;
  bool on_gpu = true;
};

struct FeatSlotLayout {
  uint32_t mi = 0u;
  uint32_t n_series = 0u;
  uint32_t n_voi = 0u;
  uint32_t n_space = 0u;
  uint32_t n_out_modes = 1u;
  uint32_t n_groups = 0u;
  uint32_t n_pairs = 0u;
  uint32_t n_emit = 0u;
  int w_start = 0;
  int w_end = 0;
  uint32_t w_len = 0u;
  uint32_t n_freq = 0u;
  bool has_tier1 = false;
  bool has_order = false;
  uint32_t order_mask = 0u;
  bool has_welch = false;
  bool has_fc = false;
  bool has_fcd = false;
  bool need_hybrid_host = false;
  double dt_samp = 1.0;

  uint32_t mf_online_off = 0xFFFFFFFFu;
  uint32_t mf_ts_off = 0xFFFFFFFFu;
  uint32_t mf_psd_off = 0xFFFFFFFFu;
  uint32_t mf_order_scratch_off = 0xFFFFFFFFu;
  uint32_t st_welch_off = 0xFFFFFFFFu;
  uint32_t st_fc_desc_off = 0xFFFFFFFFu;
  uint32_t st_sc_tril_off = 0xFFFFFFFFu;
  uint32_t fc_fcd_flags_mask = 0u;
  uint32_t fcd_win_samples = 10u;
  uint32_t fcd_step_samples = 2u;
  uint32_t n_fcd_win = 0u;
  uint32_t mf_fc_scratch_off = 0xFFFFFFFFu;
  uint32_t fc_scratch_stride = 0u;
  uint32_t mf_fcd_scratch_off = 0xFFFFFFFFu;
  uint32_t fcd_scratch_stride = 0u;
  uint32_t feat_entry_base = 0xFFFFFFFFu;
  std::vector<FeatEntryMeta> entries;
};

}  // namespace tvb::ir::gpu_sweep

#endif  // TVB_GPU_SWEEP_PLAN_BASE_HPP

#if defined(TVB_SWEEP_HAS_PRECOMPUTED) && \
    !defined(TVB_GPU_SWEEP_PLAN_PRECOMPUTED_HPP)
#define TVB_GPU_SWEEP_PLAN_PRECOMPUTED_HPP 1

namespace tvb::ir::gpu_sweep {

struct ArenaPlan {
  std::vector<uint32_t> static_words;
  std::vector<SubnetLayout> subnets;
  std::vector<ProjLayout> projs;
  std::vector<MonLayout> mons;
  std::vector<FeatSlotLayout> fslots;

  uint32_t subnet_desc_off = 0u;
  uint32_t proj_desc_off = 0u;
  uint32_t stim_desc_off = 0u;
  uint32_t mon_desc_off = 0u;
  uint32_t feat_slot_desc_off = 0u;
  uint32_t n_total_stims = 0u;

  bool has_hybrid_host_feats = false;
  bool can_skip_zero_c = false;
  bool can_2step_csr = false;
  bool all_subnets_fused_heun = false;
  std::vector<uint8_t> subnet_can_fused_heun;
  std::vector<std::vector<uint8_t>> proj_ch_first_touch;

  size_t sim_words_per_lane = 0u;
  size_t mf_words_per_lane = 0u;
  size_t mf_words_per_row = 0u;
  size_t out_words_per_row = 0u;
  size_t flags_words_per_lane = 1u;

  void build_static(const CompiledNetwork &net, const MonitorPlan &plan,
                    const SweepConfig &cfg,
                    const sweep_detail::SweepPrecomputed &pre) {
    const size_t n_sn = net.subnets.size();
    const size_t n_proj = net.projections.size();
    const size_t n_mon = plan.monitors.size();
    const size_t n_fslots =
        pre.unique_feature_names.empty() ? 0u : pre.feature_monitor_indices.size();

    n_total_stims = 0u;
    for (const CompiledSubnet &sn : net.subnets) {
      n_total_stims += static_cast<uint32_t>(sn.stimuli.size());
    }

    subnets.assign(n_sn, SubnetLayout{});
    projs.assign(n_proj, ProjLayout{});
    mons.assign(n_mon, MonLayout{});
    fslots.assign(n_fslots, FeatSlotLayout{});

    // Reserve descriptor header tables
    static_words.clear();
    subnet_desc_off = 0u;
    static_words.resize(n_sn * 64u, 0u);
    proj_desc_off = checked_u32(static_words.size(), "StaticArena proj_desc");
    static_words.resize(static_words.size() + n_proj * 32u, 0u);
    stim_desc_off = checked_u32(static_words.size(), "StaticArena stim_desc");
    static_words.resize(static_words.size() + n_total_stims * 32u, 0u);
    mon_desc_off = checked_u32(static_words.size(), "StaticArena mon_desc");
    static_words.resize(static_words.size() + n_mon * 48u, 0u);
    feat_slot_desc_off = checked_u32(static_words.size(), "StaticArena fs_desc");
    static_words.resize(static_words.size() + n_fslots * 24u, 0u);

    auto append_u32 = [&](const auto &vec) -> uint32_t {
      const uint32_t off = checked_u32(static_words.size(), "StaticArena");
      for (const auto &v : vec) {
        static_words.push_back(static_cast<uint32_t>(v));
      }
      return off;
    };
    auto append_f32 = [&](const std::vector<float> &vec) -> uint32_t {
      const uint32_t off = checked_u32(static_words.size(), "StaticArena");
      for (float v : vec) {
        static_words.push_back(f32_bits(v));
      }
      return off;
    };

    // Subnets & Stimuli static data
    uint32_t stim_cursor = 0u;
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net.subnets[s];
      SubnetLayout &sl = subnets[s];
      sl.H_cap = pre.eff_H_cap.empty() ? sn.H_cap : pre.eff_H_cap[s];
      sl.stim_start_idx = stim_cursor;

      sl.noise_active = (pre.subnet_noise_active[s] != 0u);
      sl.eff_rng_kind = pre.subnet_eff_rng_kind[s];
      sl.has_nsig_ov = (pre.subnet_has_nsig_ov[s] != 0u);
      sl.has_noise_scale_ov = (s < pre.subnet_noise_scale_ovs.size() &&
                               !pre.subnet_noise_scale_ovs[s].empty());
      sl.coloured = sl.noise_active && (sn.noise.ntau > 0.0);
      if (sl.noise_active) {
        if (sl.coloured) {
          sl.E = std::exp(-sn.dt / sn.noise.ntau);
          sl.sqrt_1_E2 = std::sqrt(std::max(0.0, 1.0 - sl.E * sl.E));
          sl.dt_sqrt_lambda = sn.dt * std::sqrt(1.0 / sn.noise.ntau);
        } else {
          sl.sqrt_dt = std::sqrt(sn.dt);
        }
      }

      if (sl.noise_active && sn.noise.kind == NoiseKind::Multiplicative) {
        sl.mul_eq_off = checked_u32(static_words.size(), "mul_eq");
        write_static_eq_block(static_words, sn.noise.mul_equation);
      }

      if (!sn.hist_cvars.empty()) {
        sl.st_hcv_off = append_u32(sn.hist_cvars);
      }
      {
        std::vector<uint32_t> mask_u(static_cast<size_t>(sn.n_svar), 1u);
        for (int sv = 0; sv < sn.n_svar; ++sv) {
          if (static_cast<size_t>(sv) < sn.state_variable_mask.size()) {
            mask_u[static_cast<size_t>(sv)] =
                sn.state_variable_mask[static_cast<size_t>(sv)] ? 1u : 0u;
          }
        }
        sl.st_sv_mask_off = append_u32(mask_u);
      }
      if (sn.sv_lo.size() == static_cast<size_t>(sn.n_svar)) {
        sl.st_sv_lo_off = append_f32(sn.sv_lo);
      }
      if (sn.sv_hi.size() == static_cast<size_t>(sn.n_svar)) {
        sl.st_sv_hi_off = append_f32(sn.sv_hi);
      }
      if (!sn.clamp_idx.empty()) {
        sl.st_clamp_idx_off = append_u32(sn.clamp_idx);
        sl.st_clamp_val_off = append_f32(sn.clamp_val);
      }
      if (sn.has_surface_map && sn.n_rois > 0 && !sn.region_mapping.empty()) {
        sl.st_rmap_off = append_u32(sn.region_mapping);
        sl.st_inv_roi_off = append_f32(sn.inv_roi_counts);
        std::vector<uint32_t> rptr(static_cast<size_t>(sn.n_rois) + 1u, 0u);
        for (int32_t rm : sn.region_mapping) {
          rptr[static_cast<size_t>(rm) + 1u] += 1u;
        }
        for (int r = 0; r < sn.n_rois; ++r) {
          rptr[static_cast<size_t>(r) + 1u] += rptr[static_cast<size_t>(r)];
        }
        std::vector<uint32_t> rvert(static_cast<size_t>(sn.n_nodes), 0u);
        std::vector<uint32_t> cur = rptr;
        for (int v = 0; v < sn.n_nodes; ++v) {
          const uint32_t rm =
              static_cast<uint32_t>(sn.region_mapping[static_cast<size_t>(v)]);
          rvert[cur[rm]++] = static_cast<uint32_t>(v);
        }
        sl.st_roi_ptr_off = append_u32(rptr);
        sl.st_roi_vert_off = append_u32(rvert);
      }

      if (sn.has_local_coupling) {
        const uint32_t n_src = static_cast<uint32_t>(sn.lc_sources.size());
        const uint32_t n_rows = static_cast<uint32_t>(sn.n_nodes);
        sl.st_lc_off = checked_u32(static_words.size(), "st_lc");
        static_words.resize(sl.st_lc_off + 7u, 0u);
        const uint32_t indptr_o = append_u32(sn.lc_indptr);
        const uint32_t indices_o = append_u32(sn.lc_indices);
        const uint32_t weights_o = append_f32(sn.lc_weights);
        const uint32_t src_terms_o = checked_u32(static_words.size(), "lc_terms");
        for (const LocalSourceTerm &st : sn.lc_sources) {
          static_words.push_back(static_cast<uint32_t>(st.kind));
          static_words.push_back(static_cast<uint32_t>(st.svar_a));
          static_words.push_back(
              st.svar_b >= 0 ? static_cast<uint32_t>(st.svar_b) : 0u);
        }
        static_words[sl.st_lc_off + 0u] = n_src;
        static_words[sl.st_lc_off + 1u] =
            static_cast<uint32_t>(sn.n_lc_channels);
        static_words[sl.st_lc_off + 2u] = n_rows;
        static_words[sl.st_lc_off + 3u] = indptr_o;
        static_words[sl.st_lc_off + 4u] = indices_o;
        static_words[sl.st_lc_off + 5u] = weights_o;
        static_words[sl.st_lc_off + 6u] = src_terms_o;
      }

      if (sl.noise_active) {
        const size_t expected_nsig =
            static_cast<size_t>(sn.n_svar) * static_cast<size_t>(sn.n_nodes) *
            static_cast<size_t>(sn.n_modes);
        if (sn.noise.nsig_full.size() == expected_nsig) {
          sl.st_nsig_off = append_f32(sn.noise.nsig_full);
        } else {
          std::vector<float> z(expected_nsig, 0.0f);
          sl.st_nsig_off = append_f32(z);
        }
      }

      for (size_t st_local = 0; st_local < sn.stimuli.size(); ++st_local) {
        const CompiledStim &st = sn.stimuli[st_local];
        if (st.target == StimTarget::StateDerivative) {
          sl.has_sd_stim = true;
        }
        const uint32_t st_off = stim_desc_off + stim_cursor * 32u;
        const uint32_t targets_o =
            st.target_indices.empty() ? 0xFFFFFFFFu
                                      : append_u32(st.target_indices);
        const uint32_t spatial_o =
            st.spatial_weights.empty() ? 0xFFFFFFFFu
                                       : append_f32(st.spatial_weights);
        const uint32_t temporal_o =
            st.discrete_temporal.empty() ? 0xFFFFFFFFu
                                         : append_f32(st.discrete_temporal);
        uint32_t eq_p_o = 0xFFFFFFFFu;
        if (st.use_analytic_temporal) {
          static_words.resize(align2(checked_u32(static_words.size(), "st_eq")),
                              0u);
          eq_p_o = checked_u32(static_words.size(), "st_eq");
          for (size_t k = 0; k < 8u; ++k) {
            const double pv =
                (k < st.temporal_eq.params.size()) ? st.temporal_eq.params[k] : 0.0;
            push_f64_words(static_words, pv);
          }
        }
        static_words[st_off + 0u] = static_cast<uint32_t>(s);
        static_words[st_off + 1u] = static_cast<uint32_t>(st.target);
        static_words[st_off + 2u] = static_cast<uint32_t>(st.temporal_eq.kind);
        static_words[st_off + 3u] = st.continuous_time ? 1u : 0u;
        static_words[st_off + 4u] = st.use_analytic_temporal ? 1u : 0u;
        static_words[st_off + 5u] =
            static_cast<uint32_t>(st.target_indices.size());
        static_words[st_off + 6u] =
            static_cast<uint32_t>(st.discrete_temporal.size());
        static_words[st_off + 7u] = static_cast<uint32_t>(sn.n_nodes);
        write_f64_words(&static_words[st_off + 8u], st.stim_t0);
        write_f64_words(&static_words[st_off + 10u], st.stim_dt);
        static_words[st_off + 12u] =
            static_cast<uint32_t>(st.discrete_step_offset & 0xFFFFFFFFull);
        static_words[st_off + 13u] =
            static_cast<uint32_t>(st.discrete_step_offset >> 32);
        static_words[st_off + 14u] = targets_o;
        static_words[st_off + 15u] = spatial_o;
        static_words[st_off + 16u] = temporal_o;
        static_words[st_off + 17u] = eq_p_o;
        static_words[st_off + 18u] = static_cast<uint32_t>(st_local);
        ++stim_cursor;
      }
    }

    // Projections static data
    for (size_t pi = 0; pi < n_proj; ++pi) {
      const CompiledProjection &p = net.projections[pi];
      const CompiledSubnet &src = net.subnets[static_cast<size_t>(p.src_subnet)];
      ProjLayout &pl = projs[pi];
      pl.has_cv_ov =
          (pi < pre.proj_cv_ovs.size() && !pre.proj_cv_ovs[pi].empty());
      pl.csr_row_is_roi = (p.csr_row_space == SpaceKind::RoiPooled);
      pl.cfp_stride_floats = static_cast<uint32_t>(
          std::max<size_t>(8u, p.coupling_params.size()));

      pl.indptr_off = append_u32(p.indptr);
      pl.indices_off = append_u32(p.indices);
      pl.weights_off = append_f32(p.weights);
      pl.idelays_off = append_u32(p.idelays);
      if (!p.lengths.empty()) {
        pl.lengths_off = append_f32(p.lengths);
      }
      pl.mode_map_off = append_f32(p.mode_map);

      pl.ch_desc_off = checked_u32(static_words.size(), "ch_desc");
      for (const CompiledChannel &ch : p.channels) {
        const uint32_t slot0 =
            ch.hist_cvar_slots.empty()
                ? 0u
                : static_cast<uint32_t>(ch.hist_cvar_slots[0]);
        const uint32_t slot1 =
            (ch.hist_cvar_slots.size() >= 2u)
                ? static_cast<uint32_t>(ch.hist_cvar_slots[1])
                : 0xFFFFFFFFu;
        const uint32_t raw_sv0 =
            ch.src_cvars.empty() ? 0u : static_cast<uint32_t>(ch.src_cvars[0]);
        const uint32_t raw_sv1 =
            (ch.src_cvars.size() >= 2u)
                ? static_cast<uint32_t>(ch.src_cvars[1])
                : 0u;
        static_words.push_back(slot0);
        static_words.push_back(slot1);
        static_words.push_back(static_cast<uint32_t>(ch.tgt_cvar));
        static_words.push_back(ch.tgt_state_cvar >= 0
                                   ? static_cast<uint32_t>(ch.tgt_state_cvar)
                                   : 0u);
        static_words.push_back(f32_bits(ch.target_scale));
        static_words.push_back(raw_sv0);
        static_words.push_back(raw_sv1);
        static_words.push_back(0u);
      }

      if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
        const uint32_t N = static_cast<uint32_t>(p.n_csr_rows);
        const uint32_t nnz =
            p.indptr.empty() ? 0u : static_cast<uint32_t>(p.indptr.back());
        std::vector<uint32_t> csc_indptr(static_cast<size_t>(N) + 1u, 0u);
        for (uint32_t nz = 0u; nz < nnz; ++nz) {
          const uint32_t col = static_cast<uint32_t>(p.indices[nz]);
          if (col < N) csc_indptr[col + 1u] += 1u;
        }
        for (uint32_t j = 0u; j < N; ++j) {
          csc_indptr[j + 1u] += csc_indptr[j];
        }
        std::vector<uint32_t> csc_rows(nnz, 0u);
        std::vector<float> csc_weights(nnz, 0.0f);
        std::vector<uint32_t> csc_orig_nz(nnz, 0u);
        std::vector<uint32_t> diag_nz(N, 0xFFFFFFFFu);
        std::vector<uint32_t> col0_nz(N, 0xFFFFFFFFu);
        std::vector<uint32_t> cur = csc_indptr;
        for (uint32_t i = 0u; i < N; ++i) {
          const uint32_t eb = static_cast<uint32_t>(p.indptr[i]);
          const uint32_t ee = static_cast<uint32_t>(p.indptr[i + 1u]);
          for (uint32_t nz = eb; nz < ee; ++nz) {
            const uint32_t col = static_cast<uint32_t>(p.indices[nz]);
            if (col < N) {
              const uint32_t pos = cur[col]++;
              csc_rows[pos] = i;
              csc_weights[pos] = p.weights[nz];
              csc_orig_nz[pos] = nz;
            }
            if (col == i && diag_nz[i] == 0xFFFFFFFFu) {
              diag_nz[i] = nz;
            }
            if (col == 0u && col0_nz[i] == 0xFFFFFFFFu) {
              col0_nz[i] = nz;
            }
          }
        }
        pl.csc_off = checked_u32(static_words.size(), "csc_hdr");
        static_words.resize(pl.csc_off + 6u, 0u);
        static_words[pl.csc_off + 0u] = append_u32(csc_indptr);
        static_words[pl.csc_off + 1u] = append_u32(csc_rows);
        static_words[pl.csc_off + 2u] = append_f32(csc_weights);
        static_words[pl.csc_off + 3u] = append_u32(csc_orig_nz);
        static_words[pl.csc_off + 4u] = append_u32(diag_nz);
        static_words[pl.csc_off + 5u] = append_u32(col0_nz);
      }

      const uint32_t po = proj_desc_off + static_cast<uint32_t>(pi) * 32u;
      static_words[po + 0u] = static_cast<uint32_t>(p.src_subnet);
      static_words[po + 1u] = static_cast<uint32_t>(p.tgt_subnet);
      static_words[po + 2u] = static_cast<uint32_t>(p.n_csr_rows);
      static_words[po + 3u] = static_cast<uint32_t>(p.coupling_kind);
      static_words[po + 4u] = static_cast<uint32_t>(p.delay_interp);
      static_words[po + 5u] = p.has_pre ? 1u : 0u;
      static_words[po + 6u] = p.is_intra ? 1u : 0u;
      static_words[po + 7u] = pl.csr_row_is_roi ? 1u : 0u;
      static_words[po + 8u] =
          (src.hist_space == SpaceKind::RoiPooled) ? 1u : 0u;
      static_words[po + 9u] =
          (p.tgt_state_space == SpaceKind::RoiPooled) ? 1u : 0u;
      static_words[po + 10u] = static_cast<uint32_t>(p.channels.size());
      static_words[po + 11u] = pl.has_cv_ov ? 1u : 0u;
      static_words[po + 12u] = f32_bits(p.cv);
      static_words[po + 13u] = pl.cfp_stride_floats;
      static_words[po + 14u] =
          p.indptr.empty() ? 0u : static_cast<uint32_t>(p.indptr.back());
      static_words[po + 15u] = pl.csc_off;
      static_words[po + 16u] = pl.indptr_off;
      static_words[po + 17u] = pl.indices_off;
      static_words[po + 18u] = pl.weights_off;
      static_words[po + 19u] = pl.idelays_off;
      static_words[po + 20u] = pl.lengths_off;
      static_words[po + 21u] = pl.mode_map_off;
      static_words[po + 22u] = pl.ch_desc_off;
      static_words[po + 28u] = static_cast<uint32_t>(src.hist_n_nodes);
    }

    // Fast-path eligibility & first-writer tracking
    {
      bool no_c_stim = true;
      for (size_t s = 0; s < n_sn; ++s) {
        const CompiledSubnet &sn = net.subnets[s];
        for (const CompiledStim &st : sn.stimuli) {
          if (st.target == StimTarget::CouplingSlot &&
              !st.target_indices.empty()) {
            no_c_stim = false;
            break;
          }
        }
        if (!no_c_stim) break;
      }

      bool all_proj_csr_ok = true;
      bool all_proj_2step_ok = true;
      for (size_t pi = 0; pi < n_proj; ++pi) {
        const CompiledProjection &p = net.projections[pi];
        const ProjLayout &pl = projs[pi];
        const bool is_presig =
            (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic ||
             p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic);
        if (is_presig || pl.csr_row_is_roi) {
          all_proj_csr_ok = false;
        }
        const bool p2_ok =
            (pi < pre.proj_can_2step.size() && pre.proj_can_2step[pi] != 0u) &&
            !pl.has_cv_ov && (p.delay_interp == DelayInterp::Nearest) &&
            !pl.csr_row_is_roi;
        if (!p2_ok) all_proj_2step_ok = false;
      }

      can_skip_zero_c =
          !pre.disable_fastpath &&
          (net.coupling_schedule == CouplingStageMode::OncePerStep) &&
          !pre.has_pre_step_afferent_mon && !pre.has_post_step_afferent_mon &&
          no_c_stim && all_proj_csr_ok;

      can_2step_csr =
          can_skip_zero_c && pre.net_can_2step_csr && all_proj_2step_ok;

      subnet_can_fused_heun.assign(n_sn, 0u);
      all_subnets_fused_heun = (n_sn > 0u);
      for (size_t s = 0; s < n_sn; ++s) {
        const CompiledSubnet &sn = net.subnets[s];
        const SubnetLayout &sl = subnets[s];
        const bool vk_noise_ok =
            !sl.noise_active ||
            (sn.noise.kind == NoiseKind::Additive &&
             sl.eff_rng_kind == RngKind::Philox4x32 &&
             !sl.has_nsig_ov && !sl.has_noise_scale_ov);
        const bool fused_ok =
            (s < pre.subnet_can_fused_heun.size() &&
             pre.subnet_can_fused_heun[s] != 0u) &&
            vk_noise_ok;
        subnet_can_fused_heun[s] = fused_ok ? 1u : 0u;
        if (!fused_ok) all_subnets_fused_heun = false;
      }

      proj_ch_first_touch.resize(n_proj);
      std::vector<std::vector<uint8_t>> cvar_seen(n_sn);
      for (size_t s = 0; s < n_sn; ++s) {
        cvar_seen[s].assign(
            static_cast<size_t>(std::max(0, net.subnets[s].n_cvar)), 0u);
      }
      for (size_t pi = 0; pi < n_proj; ++pi) {
        const CompiledProjection &p = net.projections[pi];
        const size_t tgt_s = static_cast<size_t>(p.tgt_subnet);
        proj_ch_first_touch[pi].assign(p.channels.size(), 0u);
        for (size_t ch = 0; ch < p.channels.size(); ++ch) {
          const int tcv = p.channels[ch].tgt_cvar;
          if (tgt_s < cvar_seen.size() && tcv >= 0 &&
              static_cast<size_t>(tcv) < cvar_seen[tgt_s].size() &&
              cvar_seen[tgt_s][static_cast<size_t>(tcv)] == 0u) {
            cvar_seen[tgt_s][static_cast<size_t>(tcv)] = 1u;
            proj_ch_first_touch[pi][ch] = 1u;
          }
        }
      }
    }

    // Monitors static data
    for (size_t mi = 0; mi < n_mon; ++mi) {
      const CompiledMonitor &cm = plan.monitors[mi];
      MonLayout &ml = mons[mi];
      ml.n_emit = static_cast<uint32_t>(pre.mon_n_emit[mi]);
      ml.n_elem = checked_mul3_u32(
          static_cast<size_t>(std::max(0, cm.n_voi)),
          static_cast<size_t>(std::max(0, cm.n_space)),
          static_cast<size_t>(std::max(1, cm.n_out_modes)), "Mon n_elem");
      ml.src_elems = checked_mul3_u32(
          static_cast<size_t>(std::max(0, cm.n_voi)),
          static_cast<size_t>(std::max(0, cm.src_n_nodes)),
          static_cast<size_t>(std::max(1, cm.n_out_modes)), "Mon src_elems");

      const bool is_aff = detail::is_afferent_monitor(cm.kind);
      ml.is_bold = detail::is_bold_monitor(cm.kind);
      ml.is_bw = (cm.kind == MonitorKind::BalloonWindkessel);
      ml.is_proj = detail::is_projection_monitor(cm.kind);
      ml.is_point =
          (cm.kind == MonitorKind::Raw || cm.kind == MonitorKind::SubSample ||
           cm.kind == MonitorKind::AfferentCoupling ||
           ((!ml.is_bold && !ml.is_bw && !ml.is_proj) &&
            cm.sample_mode == SampleMode::Point));
      ml.is_window_avg =
          (!ml.is_point && !ml.is_bold && !ml.is_bw && !ml.is_proj);

      const CompiledSubnet &ref_sn =
          net.subnets[static_cast<size_t>(cm.use_gather_map ? 0 : cm.subnet_idx)];
      ml.voi_specs_off = checked_u32(static_words.size(), "voi_specs");
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int idx = cm.voi_indices[static_cast<size_t>(vi)];
        if (is_aff) {
          static_words.push_back(0u);
          static_words.push_back(static_cast<uint32_t>(idx));
          static_words.push_back(0u);
        } else {
          const VoiTerm &vt = ref_sn.voi_specs[static_cast<size_t>(idx)];
          static_words.push_back(static_cast<uint32_t>(vt.op));
          static_words.push_back(static_cast<uint32_t>(vt.a));
          static_words.push_back(static_cast<uint32_t>(vt.b));
        }
      }

      if (cm.use_gather_map && !cm.gather_map.empty()) {
        std::vector<uint32_t> gbuf(cm.gather_map.size() * 2u, 0u);
        for (const GlobalGatherEntry &ge : cm.gather_map) {
          gbuf[static_cast<size_t>(ge.global_node) * 2u + 0u] =
              static_cast<uint32_t>(ge.subnet_idx);
          gbuf[static_cast<size_t>(ge.global_node) * 2u + 1u] =
              static_cast<uint32_t>(ge.local_node);
        }
        ml.gather_off = append_u32(gbuf);
      }

      if (cm.kind == MonitorKind::SpatialAverage && !cm.spatial_mean.empty()) {
        ml.mon_mat_off = append_f32(cm.spatial_mean);
      } else if (ml.is_bold && !cm.hrf_kernel.empty()) {
        static_words.resize(align2(checked_u32(static_words.size(), "hrf")), 0u);
        ml.mon_mat_off = checked_u32(static_words.size(), "hrf");
        for (double kv : cm.hrf_kernel) {
          push_f64_words(static_words, kv);
        }
      } else if (ml.is_proj && !cm.gain.empty()) {
        ml.mon_mat_off = append_f32(cm.gain);
      }

      if (cm.kind == MonitorKind::BoldRegionROI && cm.n_rois > 0 &&
          !cm.roi_mapping.empty()) {
        // Tightly packed after roi_mapping: inv_off = roi_aux_off + src_nodes
        ml.roi_aux_off = append_u32(cm.roi_mapping);
        static_words.resize(ml.roi_aux_off +
                            static_cast<size_t>(cm.src_n_nodes));
        for (int r = 0; r < cm.n_rois; ++r) {
          push_f64_words(static_words, cm.inv_roi_counts[static_cast<size_t>(r)]);
        }
        std::vector<uint32_t> rptr(static_cast<size_t>(cm.n_rois) + 1u, 0u);
        for (int32_t rm : cm.roi_mapping) {
          rptr[static_cast<size_t>(rm) + 1u] += 1u;
        }
        for (int r = 0; r < cm.n_rois; ++r) {
          rptr[static_cast<size_t>(r) + 1u] += rptr[static_cast<size_t>(r)];
        }
        std::vector<uint32_t> rvert(static_cast<size_t>(cm.src_n_nodes), 0u);
        std::vector<uint32_t> cur = rptr;
        for (int v = 0; v < cm.src_n_nodes; ++v) {
          const uint32_t rm =
              static_cast<uint32_t>(cm.roi_mapping[static_cast<size_t>(v)]);
          rvert[cur[rm]++] = static_cast<uint32_t>(v);
        }
        (void)append_u32(rptr);
        (void)append_u32(rvert);
      } else if (ml.is_bw) {
        static_words.resize(align2(checked_u32(static_words.size(), "bwp")), 0u);
        ml.bwp_off = checked_u32(static_words.size(), "bwp");
        push_f64_words(static_words, cm.bw_params.signal_decay_s);
        push_f64_words(static_words, cm.bw_params.flow_feedback_s2);
        push_f64_words(static_words, cm.bw_params.transit_time_s);
        push_f64_words(static_words, cm.bw_params.grubb_exponent);
        push_f64_words(static_words, cm.bw_params.resting_extraction);
        push_f64_words(static_words, cm.bw_params.intravascular_ratio);
        push_f64_words(static_words, cm.bw_params.frequency_offset_hz);
        push_f64_words(static_words, cm.bw_params.relaxation_rate_per_s);
        push_f64_words(static_words, cm.bw_params.echo_time_s);
        push_f64_words(static_words, cm.bw_params.resting_blood_volume);
      } else if (ml.is_proj) {
        ml.roi_aux_off = checked_u32(static_words.size(), "proj_aux");
        static_words.resize(ml.roi_aux_off + 5u, 0xFFFFFFFFu);
        if (cm.kind == MonitorKind::EEG && cm.has_ref_vec &&
            !cm.ref_vec.empty()) {
          static_words[ml.roi_aux_off + 0u] = append_f32(cm.ref_vec);
          std::vector<uint32_t> fm_u(cm.finite_row_mask.size(), 0u);
          for (size_t k = 0; k < cm.finite_row_mask.size(); ++k) {
            fm_u[k] = cm.finite_row_mask[k] ? 1u : 0u;
          }
          static_words[ml.roi_aux_off + 1u] = append_u32(fm_u);
        }
        ml.has_obs_scale_ov = (mi < pre.mon_obsnoise_scale_ovs.size() &&
                               !pre.mon_obsnoise_scale_ovs[mi].empty());
        ml.eff_obs_rng = (cm.obsnoise.rng_kind != RngKind::None)
                             ? cm.obsnoise.rng_kind
                             : (ml.has_obs_scale_ov ? RngKind::Philox4x32
                                                    : RngKind::None);
        const bool has_obs = (cm.obsnoise.kind != NoiseKind::None &&
                              ml.eff_obs_rng != RngKind::None);
        uint32_t nsig_mode = 0u;
        uint32_t nsig_off = 0xFFFFFFFFu;
        uint32_t mul_off = 0xFFFFFFFFu;
        if (has_obs) {
          const size_t nsig_sz = cm.obsnoise.nsig.size();
          const size_t vs_elems = static_cast<size_t>(cm.n_voi) *
                                  static_cast<size_t>(cm.n_sensors);
          if (nsig_sz > 0u) {
            nsig_off = append_f32(cm.obsnoise.nsig);
            if (nsig_sz == 1u) {
              nsig_mode = 4u;
            } else if (nsig_sz == static_cast<size_t>(cm.n_sensors)) {
              nsig_mode = 1u;
            } else if (nsig_sz == static_cast<size_t>(cm.n_voi)) {
              nsig_mode = 2u;
            } else if (nsig_sz == vs_elems) {
              nsig_mode = 3u;
            }
          }
          if (cm.obsnoise.kind == NoiseKind::Multiplicative) {
            mul_off = checked_u32(static_words.size(), "proj_mul");
            write_static_eq_block(static_words, cm.obsnoise.mul_equation);
          }
        }
        static_words[ml.roi_aux_off + 2u] = nsig_off;
        static_words[ml.roi_aux_off + 3u] = nsig_mode;
        static_words[ml.roi_aux_off + 4u] = mul_off;
      }

      const uint32_t mo = mon_desc_off + static_cast<uint32_t>(mi) * 48u;
      static_words[mo + 0u] = static_cast<uint32_t>(cm.kind);
      static_words[mo + 1u] = static_cast<uint32_t>(cm.sample_mode);
      static_words[mo + 2u] = static_cast<uint32_t>(std::max(1, cm.istep));
      static_words[mo + 3u] = cm.cadence_K;
      static_words[mo + 4u] = cm.flush_partial_tail ? 1u : 0u;
      static_words[mo + 5u] = cm.post_step ? 1u : 0u;
      static_words[mo + 6u] = static_cast<uint32_t>(cm.n_voi);
      static_words[mo + 7u] = static_cast<uint32_t>(cm.n_space);
      static_words[mo + 8u] = static_cast<uint32_t>(cm.src_n_nodes);
      static_words[mo + 9u] = static_cast<uint32_t>(cm.n_out_modes);
      static_words[mo + 10u] = static_cast<uint32_t>(cm.mode_reduction);
      static_words[mo + 11u] = cm.use_gather_map ? 1u : 0u;
      static_words[mo + 12u] = static_cast<uint32_t>(cm.subnet_idx);
      static_words[mo + 13u] =
          static_cast<uint32_t>(std::max(1, cm.interim_istep));
      static_words[mo + 14u] = static_cast<uint32_t>(cm.hrf_kernel.size());
      static_words[mo + 15u] = cm.hrf_first_order ? 1u : 0u;
      static_words[mo + 16u] =
          static_cast<uint32_t>(std::max(1, cm.bw_drive_steps));
      static_words[mo + 17u] =
          static_cast<uint32_t>(std::max(1, cm.bw_bold_steps));
      static_words[mo + 18u] = static_cast<uint32_t>(cm.n_sensors);
      static_words[mo + 19u] = cm.has_ref_vec ? 1u : 0u;
      const bool obs_on = ml.is_proj && cm.obsnoise.kind != NoiseKind::None &&
                          ml.eff_obs_rng != RngKind::None;
      static_words[mo + 20u] = obs_on ? 1u : 0u;
      static_words[mo + 21u] = static_cast<uint32_t>(ml.eff_obs_rng);
      static_words[mo + 22u] = static_cast<uint32_t>(cm.obsnoise.kind);
      static_words[mo + 23u] = static_cast<uint32_t>(cm.src_n_modes);
      write_f64_words(&static_words[mo + 24u], cm.bw_drive_baseline);
      write_f64_words(&static_words[mo + 26u], cm.bw_drive_scale);
      write_f64_words(&static_words[mo + 28u], cm.hrf_k1_v0);
      static_words[mo + 30u] = ml.bwp_off;
      if (obs_on) {
        const bool obs_col = (cm.obsnoise.ntau > 0.0);
        const double E = obs_col ? std::exp(-cm.clock_dt / cm.obsnoise.ntau) : 0.0;
        const double s1e2 = obs_col ? std::sqrt(std::max(0.0, 1.0 - E * E)) : 0.0;
        const double dtsl =
            obs_col ? (cm.clock_dt * std::sqrt(1.0 / cm.obsnoise.ntau)) : 0.0;
        const double sqdt = obs_col ? 0.0 : std::sqrt(cm.clock_dt);
        write_f64_words(&static_words[mo + 31u], E);
        write_f64_words(&static_words[mo + 33u], s1e2);
        write_f64_words(&static_words[mo + 35u], dtsl);
        write_f64_words(&static_words[mo + 37u], sqdt);
      }
      static_words[mo + 39u] = ml.voi_specs_off;
      static_words[mo + 40u] = ml.gather_off;
      static_words[mo + 41u] = ml.mon_mat_off;
      static_words[mo + 43u] = ml.n_emit;
      static_words[mo + 46u] = ml.roi_aux_off;
      static_words[mo + 47u] = cfg.retain_traces ? 1u : 0u;
    }

    // Features static data
    has_hybrid_host_feats = false;
    for (size_t slot = 0; slot < n_fslots; ++slot) {
      const int fmi = pre.feature_monitor_indices[slot];
      const CompiledMonitor &fm = plan.monitors[static_cast<size_t>(fmi)];
      FeatSlotLayout &fsl = fslots[slot];
      fsl.mi = static_cast<uint32_t>(fmi);
      fsl.n_voi = static_cast<uint32_t>(std::max(0, fm.n_voi));
      fsl.n_space = static_cast<uint32_t>(std::max(0, fm.n_space));
      fsl.n_out_modes = static_cast<uint32_t>(std::max(1, fm.n_out_modes));
      fsl.n_groups = checked_mul_u32(fsl.n_voi, fsl.n_out_modes, "FeatSlot n_groups");
      fsl.n_series = checked_mul_u32(fsl.n_groups, fsl.n_space, "FeatSlot n_series");
      fsl.n_pairs =
          (fsl.n_space >= 2u)
              ? static_cast<uint32_t>(
                    (static_cast<uint64_t>(fsl.n_space) *
                     static_cast<uint64_t>(fsl.n_space - 1u)) /
                    2ull)
              : 0u;
      fsl.n_emit = static_cast<uint32_t>(pre.mon_n_emit[static_cast<size_t>(fmi)]);
      fsl.w_start = pre.feat_mon_w_start[slot];
      fsl.w_end = pre.feat_mon_w_end[slot];
      fsl.w_len = static_cast<uint32_t>(pre.feat_mon_w_len[slot]);
      fsl.n_freq = static_cast<uint32_t>(pre.feat_mon_n_freq[slot]);
      fsl.dt_samp =
          (cfg.feature_params.fs > 0.0) ? (1.0 / cfg.feature_params.fs) : 1.0;

      bool burn_in_contiguous_ok =
          !pre.has_windows && std::isfinite(cfg.feature_params.burn_in_ms);
      if (burn_in_contiguous_ok && fsl.w_end > fsl.w_start) {
        const auto &mtimes = pre.mon_times[static_cast<size_t>(fmi)];
        const double dt_ms =
            (std::isfinite(cfg.feature_params.fs) && cfg.feature_params.fs > 0.0)
                ? (1000.0 / cfg.feature_params.fs)
                : 1.0;
        auto time_at = [&](int ti) -> double {
          if (static_cast<size_t>(ti) < mtimes.size()) {
            return mtimes[static_cast<size_t>(ti)];
          }
          return static_cast<double>(ti) * dt_ms;
        };
        int eff_start = fsl.w_start;
        while (eff_start < fsl.w_end &&
               time_at(eff_start) < cfg.feature_params.burn_in_ms) {
          ++eff_start;
        }
        for (int ti = eff_start; ti < fsl.w_end; ++ti) {
          if (!(time_at(ti) >= cfg.feature_params.burn_in_ms)) {
            burn_in_contiguous_ok = false;
            break;
          }
        }
        if (burn_in_contiguous_ok) {
          fsl.w_start = eff_start;
          fsl.w_len =
              static_cast<uint32_t>(std::max(0, fsl.w_end - eff_start));
        }
      }

      const bool gpu_common_params_ok =
          burn_in_contiguous_ok &&
          (cfg.feature_params.spatial_reduction ==
           tvb::SpatialReduction::None) &&
          cfg.feature_params.roi_indices.empty();
      const bool gpu_welch_params_ok =
          (cfg.feature_params.welch_nperseg == 256) &&
          (cfg.feature_params.welch_noverlap < 0);

      for (size_t fi = 0; fi < pre.unique_feature_names.size(); ++fi) {
        const std::string &fn = pre.unique_feature_names[fi];
        FeatEntryMeta meta;
        meta.fi = static_cast<uint32_t>(fi);
        meta.fc = feature_code_from_name(fn);
        const bool is_welch_code = (meta.fc >= 21u && meta.fc <= 24u);
        const bool is_fc_summary_ok = (meta.fc != 27u) || (fm.n_space <= 128);
        meta.on_gpu = gpu_common_params_ok &&
                      (!is_welch_code || gpu_welch_params_ok) &&
                      is_fc_summary_ok &&
                      sweep_detail::is_vulkan_gpu_feature(fn) &&
                      (meta.fc != 0xFFFFFFFFu);
        if (!meta.on_gpu) {
          has_hybrid_host_feats = true;
          fsl.need_hybrid_host = true;
        }
        if (fn == "moments" || fn == "spectrum_moments") {
          meta.param0 = static_cast<uint32_t>(cfg.feature_params.order);
          meta.n_comp = meta.param0 + 1u;
          meta.is_multi_comp = true;
          meta.row_elems = checked_mul_u32(
              meta.n_comp, fsl.n_series, "Feat row_elems multi");
        } else if (fn == "spectrum_stats") {
          meta.n_comp = 3u;
          meta.is_multi_comp = true;
          meta.row_elems = checked_mul_u32(
              meta.n_comp, fsl.n_series, "Feat row_elems stats");
        } else if (fn == "psd_raw") {
          meta.n_freq = fsl.n_freq;
          meta.is_psd_raw = true;
          meta.row_elems = checked_mul_u32(
              fsl.n_series, meta.n_freq, "Feat row_elems psd");
        } else if (fn == "fc_tril" || fn == "fc_fisher_z") {
          meta.n_comp = 1u;
          meta.is_pair_feature = true;
          meta.row_elems = checked_mul_u32(
              fsl.n_groups, fsl.n_pairs, "Feat row_elems fc_pair");
        } else if (fn == "fc_summary" || fn == "fcd_summary") {
          meta.n_comp = 5u;
          meta.is_multi_comp = true;
          meta.row_elems = checked_mul_u32(
              5u, fsl.n_groups, "Feat row_elems fc_summary");
        } else if (fn == "fc_sc_corr") {
          meta.n_comp = 1u;
          meta.row_elems = fsl.n_groups;
        } else {
          meta.row_elems = fsl.n_series;
        }
        if (meta.on_gpu) {
          if (meta.fc <= 15u) fsl.has_tier1 = true;
          else if (meta.fc <= 20u) {
            fsl.has_order = true;
            if (meta.fc == 16u) fsl.order_mask |= 1u;
            else if (meta.fc == 17u) fsl.order_mask |= 2u;
            else if (meta.fc == 18u) fsl.order_mask |= 4u;
            else if (meta.fc == 19u) fsl.order_mask |= 8u;
            else if (meta.fc == 20u) fsl.order_mask |= 16u;
          } else if (meta.fc <= 24u) {
            fsl.has_welch = true;
          } else if (meta.fc <= 28u) {
            fsl.has_fc = true;
            if (meta.fc == 25u) fsl.fc_fcd_flags_mask |= (1u << 0);
            else if (meta.fc == 26u) fsl.fc_fcd_flags_mask |= (1u << 1);
            else if (meta.fc == 27u) fsl.fc_fcd_flags_mask |= (1u << 2);
            else if (meta.fc == 28u) fsl.fc_fcd_flags_mask |= (1u << 3);
          } else if (meta.fc == 29u) {
            fsl.has_fcd = true;
            fsl.fc_fcd_flags_mask |= (1u << 4);
          }
        }
        fsl.entries.push_back(meta);
      }

      if (fsl.has_welch && fsl.w_len > 0u) {
        tvb::detail::WelchPlan wp;
        wp.init(static_cast<int>(fsl.w_len), cfg.feature_params.fs);
        const uint32_t M = static_cast<uint32_t>(wp.nperseg);
        const uint32_t L = static_cast<uint32_t>(wp.dft.L);
        const bool is_pow2 = wp.dft.is_pow2;
        uint32_t n_seg = 0u;
        for (int st = 0; st + wp.nperseg <= static_cast<int>(fsl.w_len);
             st += wp.step) {
          ++n_seg;
        }
        fsl.st_welch_off = checked_u32(static_words.size(), "st_welch");
        static_words.push_back(M);
        static_words.push_back(L);
        static_words.push_back(is_pow2 ? 1u : 0u);
        static_words.push_back(n_seg);
        static_words.push_back(static_cast<uint32_t>(wp.step));
        static_words.push_back(static_cast<uint32_t>(wp.n_freq));
        for (double wv : wp.win) push_f64_words(static_words, wv);
        const uint32_t nf = static_cast<uint32_t>(wp.n_freq);
        const uint32_t last_two = ((M & 1u) == 0u) ? (nf - 1u) : nf;
        push_f64_words(static_words, wp.scale);
        for (uint32_t k = 1u; k < last_two; ++k) {
          push_f64_words(static_words, 2.0 * wp.scale);
        }
        if ((M & 1u) == 0u && nf > 1u) {
          push_f64_words(static_words, wp.scale);
        }
        for (double tr : wp.dft.fft.tw_re) push_f64_words(static_words, tr);
        for (double ti : wp.dft.fft.tw_im) push_f64_words(static_words, ti);
        if (!is_pow2) {
          for (double cr : wp.dft.chirp_re) push_f64_words(static_words, cr);
          for (double ci : wp.dft.chirp_im) push_f64_words(static_words, ci);
          for (double br : wp.dft.B_re) push_f64_words(static_words, br);
          for (double bi : wp.dft.B_im) push_f64_words(static_words, bi);
        }
        for (double fr : wp.freqs) push_f64_words(static_words, fr);
      }

      if (fsl.has_fc || fsl.has_fcd) {
        const bool has_fc_sc_corr =
            ((fsl.fc_fcd_flags_mask & (1u << 3)) != 0u);
        const bool has_fc_summary =
            ((fsl.fc_fcd_flags_mask & (1u << 2)) != 0u);
        const bool need_fc_tril_scratch = has_fc_summary || has_fc_sc_corr;
        if (has_fc_sc_corr && fsl.n_pairs > 0u &&
            cfg.feature_params.sc_tril.size() ==
                static_cast<size_t>(fsl.n_pairs)) {
          static_words.resize(
              align2(checked_u32(static_words.size(), "st_sc_tril")), 0u);
          fsl.st_sc_tril_off =
              checked_u32(static_words.size(), "st_sc_tril");
          for (double sv : cfg.feature_params.sc_tril) {
            push_f64_words(static_words, sv);
          }
        }
        fsl.fcd_win_samples = static_cast<uint32_t>(
            std::max(0, cfg.feature_params.fcd_win_samples));
        fsl.fcd_step_samples = static_cast<uint32_t>(
            std::max(1, cfg.feature_params.fcd_step_samples));
        if (fsl.has_fcd && fsl.n_space >= 3u && fsl.fcd_win_samples >= 2u &&
            fsl.w_len >= fsl.fcd_win_samples) {
          fsl.n_fcd_win =
              (fsl.w_len - fsl.fcd_win_samples) / fsl.fcd_step_samples + 1u;
        } else {
          fsl.n_fcd_win = 0u;
        }
        if (fsl.has_fc && fsl.n_space >= 2u && fsl.w_len >= 2u &&
            fsl.n_groups > 0u) {
          size_t fc_str = 4u * static_cast<size_t>(fsl.n_space) + 2u;
          if (need_fc_tril_scratch) {
            fc_str = checked_add_sz(
                fc_str,
                checked_mul_sz(static_cast<size_t>(fsl.n_pairs), 2u,
                               "fc_scratch tril"),
                "fc_scratch");
          }
          if (has_fc_summary) {
            fc_str = checked_add_sz(
                fc_str,
                checked_mul_sz(
                    checked_mul_sz(static_cast<size_t>(fsl.n_space),
                                   static_cast<size_t>(fsl.n_space),
                                   "fc_scratch R"),
                    2u, "fc_scratch R2"),
                "fc_scratch");
          }
          fsl.fc_scratch_stride = checked_u32(fc_str, "fc_scratch_stride");
        } else {
          fsl.fc_scratch_stride = 0u;
        }
        if (fsl.has_fcd && fsl.n_space >= 3u && fsl.n_pairs >= 2u &&
            fsl.n_fcd_win >= 2u && fsl.n_groups > 0u) {
          const size_t n_fcd_pairs =
              (static_cast<size_t>(fsl.n_fcd_win) *
               static_cast<size_t>(fsl.n_fcd_win - 1u)) /
              2u;
          size_t fcd_str = checked_mul_sz(
              checked_mul_sz(static_cast<size_t>(fsl.n_fcd_win),
                             static_cast<size_t>(fsl.n_pairs),
                             "fcd fc_vecs"),
              2u, "fcd fc_vecs2");
          fcd_str = checked_add_sz(
              fcd_str, static_cast<size_t>(align2(fsl.n_fcd_win)),
              "fcd win_bad");
          fcd_str = checked_add_sz(
              fcd_str, checked_mul_sz(n_fcd_pairs, 2u, "fcd vals"),
              "fcd vals");
          fcd_str = checked_add_sz(
              fcd_str,
              checked_mul_sz(
                  checked_mul_sz(static_cast<size_t>(fsl.n_fcd_win),
                                 static_cast<size_t>(fsl.n_space),
                                 "fcd node_stats"),
                  4u, "fcd node_stats4"),
              "fcd stride");
          fsl.fcd_scratch_stride = checked_u32(fcd_str, "fcd_scratch_stride");
        } else {
          fsl.fcd_scratch_stride = 0u;
        }

        static_words.resize(
            align2(checked_u32(static_words.size(), "st_fc_desc")), 0u);
        fsl.st_fc_desc_off = checked_u32(static_words.size(), "st_fc_desc");
        static_words.push_back(fsl.n_voi);
        static_words.push_back(fsl.n_space);
        static_words.push_back(fsl.n_out_modes);
        static_words.push_back(fsl.n_pairs);
        push_f64_words(static_words, cfg.feature_params.fc_shrinkage);
        static_words.push_back(fsl.st_sc_tril_off);
        static_words.push_back(fsl.fcd_win_samples);
        static_words.push_back(fsl.fcd_step_samples);
        static_words.push_back(fsl.n_fcd_win);
        static_words.push_back(0xFFFFFFFFu);  // mf_fc_scratch_off
        static_words.push_back(fsl.fc_scratch_stride);
        static_words.push_back(0xFFFFFFFFu);  // mf_fcd_scratch_off
        static_words.push_back(fsl.fcd_scratch_stride);
        static_words.push_back(fsl.fc_fcd_flags_mask);
        static_words.push_back(0u);
      }

      fsl.feat_entry_base = checked_u32(static_words.size(), "feat_entries");
      static_words.resize(fsl.feat_entry_base + fsl.entries.size() * 4u, 0u);
      for (size_t ei = 0; ei < fsl.entries.size(); ++ei) {
        static_words[fsl.feat_entry_base + ei * 4u + 0u] = fsl.entries[ei].fc;
        static_words[fsl.feat_entry_base + ei * 4u + 2u] =
            fsl.entries[ei].param0;
        static_words[fsl.feat_entry_base + ei * 4u + 3u] =
            fsl.entries[ei].on_gpu ? 1u : 0u;
      }

      const uint32_t fo =
          feat_slot_desc_off + static_cast<uint32_t>(slot) * 24u;
      static_words[fo + 0u] = fsl.mi;
      static_words[fo + 1u] = fsl.n_series;
      static_words[fo + 2u] = fsl.w_len;
      static_words[fo + 3u] = cfg.retain_traces ? 1u : 0u;
      static_words[fo + 4u] = fsl.has_tier1 ? 1u : 0u;
      static_words[fo + 5u] = fsl.has_order ? 1u : 0u;
      static_words[fo + 6u] = fsl.order_mask;
      static_words[fo + 7u] = fsl.has_welch ? 1u : 0u;
      static_words[fo + 8u] =
          static_cast<uint32_t>(std::max(1, cfg.feature_params.bins));
      static_words[fo + 9u] =
          static_cast<uint32_t>(std::max(0, cfg.feature_params.order));
      static_words[fo + 10u] = fsl.n_freq;
      static_words[fo + 11u] = static_cast<uint32_t>(fsl.w_start);
      static_words[fo + 12u] = static_cast<uint32_t>(fsl.w_end);
      static_words[fo + 15u] = fsl.st_welch_off;
      static_words[fo + 16u] = fsl.st_fc_desc_off;
      write_f64_words(&static_words[fo + 17u], fsl.dt_samp);
      static_words[fo + 20u] = fsl.feat_entry_base;
      static_words[fo + 21u] = static_cast<uint32_t>(fsl.entries.size());
      static_words[fo + 23u] = fsl.fc_fcd_flags_mask;
    }

    // Compute per-lane unit counts for arena sizing estimation
    sim_words_per_lane = 0u;
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net.subnets[s];
      const SubnetLayout &sl = subnets[s];
      const size_t nm = static_cast<size_t>(sn.n_nodes) *
                        static_cast<size_t>(sn.n_modes);
      const size_t hnm = static_cast<size_t>(sn.hist_n_nodes) *
                         static_cast<size_t>(sn.n_modes);
      const size_t state_el = static_cast<size_t>(sn.n_svar) * nm;
      const size_t c_el = static_cast<size_t>(sn.n_cvar) * nm;
      const size_t p_el =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_parm);
      sim_words_per_lane += state_el * 4u;
      if (sn.integrator == IntegratorKind::RK4) sim_words_per_lane += state_el * 2u;
      if (sl.has_sd_stim) sim_words_per_lane += state_el;
      sim_words_per_lane += c_el;
      if (can_2step_csr) sim_words_per_lane += c_el;
      if (pre.has_pre_step_afferent_mon) sim_words_per_lane += c_el;
      if (pre.has_post_step_afferent_mon) sim_words_per_lane += c_el;
      sim_words_per_lane += p_el;
      if (pre.subnet_has_derived[s]) {
        sim_words_per_lane += static_cast<size_t>(pre.subnet_derived_size[s]);
      }
      sim_words_per_lane += sn.stimuli.size();
      if (sn.has_local_coupling) {
        const size_t n_lc = std::max(sn.lc_sources.size(),
                                     static_cast<size_t>(sn.n_lc_channels));
        sim_words_per_lane += n_lc * nm;
      }
      if (!sn.hist_cvars.empty()) {
        sim_words_per_lane += sn.hist_cvars.size() * sl.H_cap * hnm;
        if (sn.hist_space == SpaceKind::RoiPooled) {
          sim_words_per_lane += sn.hist_cvars.size() * hnm;
          if (net.coupling_schedule == CouplingStageMode::PerStage) {
            sim_words_per_lane += sn.hist_cvars.size() * hnm;
          }
        }
      }
      if (sn.has_surface_map && sn.n_rois > 0) {
        sim_words_per_lane +=
            static_cast<size_t>(sn.n_rois) * static_cast<size_t>(sn.n_modes);
      }
      if (sl.noise_active) {
        sim_words_per_lane += state_el;
        if (sl.has_nsig_ov) sim_words_per_lane += state_el;
        if (sl.has_noise_scale_ov) sim_words_per_lane += 1u;
        if (sl.coloured) {
          sim_words_per_lane += static_cast<size_t>(sn.n_int_svar) * nm * 2u;
        }
        if (sl.eff_rng_kind == RngKind::Philox4x32) {
          sim_words_per_lane += 2u;
        } else if (sl.eff_rng_kind == RngKind::NumPyMT19937) {
          sim_words_per_lane += 628u;
        }
      }
    }
    for (size_t pi = 0; pi < n_proj; ++pi) {
      const CompiledProjection &p = net.projections[pi];
      const CompiledSubnet &src = net.subnets[static_cast<size_t>(p.src_subnet)];
      const CompiledSubnet &tgt = net.subnets[static_cast<size_t>(p.tgt_subnet)];
      const ProjLayout &pl = projs[pi];
      sim_words_per_lane += pl.cfp_stride_floats + 1u;
      if (pl.has_cv_ov) {
        sim_words_per_lane +=
            1u + (p.indptr.empty() ? 0u : static_cast<size_t>(p.indptr.back()));
      }
      if (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic) {
        sim_words_per_lane += static_cast<size_t>(src.n_modes);
      } else if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
        sim_words_per_lane += static_cast<size_t>(p.n_csr_rows);
      }
      if (pl.csr_row_is_roi) {
        sim_words_per_lane += p.channels.size() *
                              static_cast<size_t>(p.n_csr_rows) *
                              static_cast<size_t>(tgt.n_modes);
      }
    }

    mf_words_per_lane = 0u;
    mf_words_per_row = 0u;
    out_words_per_row = 0u;
    flags_words_per_lane = 1u;  // [0..B_stride): had_non_finite
    for (size_t mi = 0; mi < n_mon; ++mi) {
      const CompiledMonitor &cm = plan.monitors[mi];
      const MonLayout &ml = mons[mi];
      const bool is_feat_mon = !pre.unique_feature_names.empty() &&
                               !pre.mon_to_feat_slots[mi].empty();
      if (is_feat_mon) mf_words_per_lane += ml.n_elem;
      if (ml.is_window_avg) {
        if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
          mf_words_per_lane +=
              static_cast<size_t>(std::max(1, cm.istep)) * ml.n_elem;
        } else {
          mf_words_per_lane += ml.n_elem * 2u;
        }
      } else if (ml.is_bold) {
        mf_words_per_lane +=
            (static_cast<size_t>(std::max(1, cm.interim_istep)) +
             cm.hrf_kernel.size() + 1u) *
            ml.src_elems * 2u;
      } else if (ml.is_bw) {
        mf_words_per_lane += 12u * static_cast<size_t>(cm.n_space);
        flags_words_per_lane += 1u;
      } else if (ml.is_proj) {
        const size_t vs = static_cast<size_t>(cm.n_voi) *
                          static_cast<size_t>(cm.n_sensors);
        mf_words_per_lane += vs * 6u + 630u + (ml.has_obs_scale_ov ? 1u : 0u);
      }
      if (cfg.retain_traces) {
        out_words_per_row +=
            static_cast<size_t>(ml.n_emit) * static_cast<size_t>(ml.n_elem);
      }
    }
    for (size_t slot = 0; slot < n_fslots; ++slot) {
      const FeatSlotLayout &fsl = fslots[slot];
      if (fsl.has_tier1) {
        mf_words_per_lane += 24u * fsl.n_series + fsl.n_series;
      }
      if (fsl.has_order || fsl.has_welch || fsl.has_fc || fsl.has_fcd ||
          fsl.need_hybrid_host) {
        mf_words_per_row += static_cast<size_t>(fsl.n_series) *
                            static_cast<size_t>(fsl.w_len);
      }
      if (fsl.has_order && fsl.w_len > 0u) {
        mf_words_per_row += static_cast<size_t>(fsl.n_series) *
                            (static_cast<size_t>(fsl.w_len) * 2u +
                             static_cast<size_t>(std::max(1, cfg.feature_params.bins)));
      }
      if (fsl.has_welch && fsl.w_len > 0u) {
        mf_words_per_row += static_cast<size_t>(fsl.n_series) *
                            static_cast<size_t>(fsl.n_freq) * 2u;
      }
      if (fsl.has_fc && fsl.fc_scratch_stride > 0u) {
        mf_words_per_row += static_cast<size_t>(fsl.n_groups) *
                            static_cast<size_t>(fsl.fc_scratch_stride);
      }
      if (fsl.has_fcd && fsl.fcd_scratch_stride > 0u) {
        mf_words_per_row += static_cast<size_t>(fsl.n_groups) *
                            static_cast<size_t>(fsl.fcd_scratch_stride);
      }
      for (const FeatEntryMeta &em : fsl.entries) {
        if (!em.on_gpu || em.row_elems == 0u) continue;
        out_words_per_row += static_cast<size_t>(em.row_elems) * 2u;
      }
    }
  }

  void layout_batch_arenas(const CompiledNetwork &net, const MonitorPlan &plan,
                           const SweepConfig &cfg,
                           const sweep_detail::SweepPrecomputed &pre,
                           uint32_t B_batch, uint32_t B_stride,
                           size_t &sim_total_words, size_t &mf_total_words,
                           size_t &out_total_words, size_t &flags_total_words,
                           size_t *mf_init_words_out = nullptr) {
    size_t sim_cur = 0u;
    auto alloc_sim_lane = [&](size_t elems_per_lane) -> uint32_t {
      if (elems_per_lane == 0u) return 0xFFFFFFFFu;
      sim_cur = checked_add_sz(sim_cur, 1u, "SimArena align") & ~size_t{1u};
      const uint32_t off = checked_u32(sim_cur, "SimArena");
      const size_t span = checked_mul_sz(
          elems_per_lane, static_cast<size_t>(B_stride), "SimArena");
      sim_cur = checked_add_sz(sim_cur, span, "SimArena");
      return off;
    };

    for (size_t s = 0; s < net.subnets.size(); ++s) {
      const CompiledSubnet &sn = net.subnets[s];
      SubnetLayout &sl = subnets[s];
      const size_t nm =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t hnm =
          static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t state_el = static_cast<size_t>(sn.n_svar) * nm;
      const size_t c_el = static_cast<size_t>(sn.n_cvar) * nm;
      const size_t p_el =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_parm);

      sl.x_off = alloc_sim_lane(state_el);
      sl.xi_off = alloc_sim_lane(state_el);
      sl.dx_off = alloc_sim_lane(state_el);
      sl.k2_off = alloc_sim_lane(state_el);
      sl.k3_off = (sn.integrator == IntegratorKind::RK4)
                      ? alloc_sim_lane(state_el)
                      : 0xFFFFFFFFu;
      sl.k4_off = (sn.integrator == IntegratorKind::RK4)
                      ? alloc_sim_lane(state_el)
                      : 0xFFFFFFFFu;
      sl.stim_dx_off = sl.has_sd_stim ? alloc_sim_lane(state_el) : 0xFFFFFFFFu;
      sl.c_off = alloc_sim_lane(c_el);
      sl.c2_off = can_2step_csr ? alloc_sim_lane(c_el) : 0xFFFFFFFFu;
      sl.pre_c_off =
          pre.has_pre_step_afferent_mon ? alloc_sim_lane(c_el) : 0xFFFFFFFFu;
      sl.post_c_off =
          pre.has_post_step_afferent_mon ? alloc_sim_lane(c_el) : 0xFFFFFFFFu;
      sl.p_off = alloc_sim_lane(p_el);
      sl.derived_off = pre.subnet_has_derived[s]
                           ? alloc_sim_lane(static_cast<size_t>(pre.subnet_derived_size[s]))
                           : 0xFFFFFFFFu;
      sl.stim_scale_off = alloc_sim_lane(sn.stimuli.size());
      sl.lc_val_off = sn.has_local_coupling
                          ? alloc_sim_lane(checked_mul_sz(
                                std::max(sn.lc_sources.size(),
                                         static_cast<size_t>(sn.n_lc_channels)),
                                nm, "SimArena lc_val"))
                          : 0xFFFFFFFFu;
      sl.ring_off =
          !sn.hist_cvars.empty()
              ? alloc_sim_lane(checked_mul_sz(
                    checked_mul_sz(sn.hist_cvars.size(),
                                   static_cast<size_t>(sl.H_cap),
                                   "SimArena ring"),
                    hnm, "SimArena ring"))
              : 0xFFFFFFFFu;
      sl.roi_hist_tmp_off = (!sn.hist_cvars.empty() &&
                             sn.hist_space == SpaceKind::RoiPooled)
                                ? alloc_sim_lane(checked_mul_sz(
                                      sn.hist_cvars.size(), hnm,
                                      "SimArena roi_hist"))
                                : 0xFFFFFFFFu;
      sl.src_xi_roi_off = (!sn.hist_cvars.empty() &&
                           sn.hist_space == SpaceKind::RoiPooled &&
                           net.coupling_schedule == CouplingStageMode::PerStage)
                              ? alloc_sim_lane(checked_mul_sz(
                                    sn.hist_cvars.size(), hnm,
                                    "SimArena src_xi_roi"))
                              : 0xFFFFFFFFu;
      sl.tgt_x_roi_off = (sn.has_surface_map && sn.n_rois > 0)
                             ? alloc_sim_lane(static_cast<size_t>(sn.n_rois) *
                                              static_cast<size_t>(sn.n_modes))
                             : 0xFFFFFFFFu;
      sl.noise_off = sl.noise_active ? alloc_sim_lane(state_el) : 0xFFFFFFFFu;
      sl.nsig_w_off = (sl.noise_active && sl.has_nsig_ov)
                          ? alloc_sim_lane(state_el)
                          : 0xFFFFFFFFu;
      sl.noise_scale_off = (sl.noise_active && sl.has_noise_scale_ov)
                               ? alloc_sim_lane(1u)
                               : 0xFFFFFFFFu;
      sl.ou_eta_off = sl.coloured
                          ? alloc_sim_lane(static_cast<size_t>(sn.n_int_svar) *
                                           nm * 2u)
                          : 0xFFFFFFFFu;
      sl.philox_key_off =
          (sl.noise_active && sl.eff_rng_kind == RngKind::Philox4x32)
              ? alloc_sim_lane(2u)
              : 0xFFFFFFFFu;
      sl.mt_state_off =
          (sl.noise_active && sl.eff_rng_kind == RngKind::NumPyMT19937)
              ? alloc_sim_lane(628u)
              : 0xFFFFFFFFu;

      const uint32_t so = subnet_desc_off + static_cast<uint32_t>(s) * 64u;
      static_words[so + 0u] = static_cast<uint32_t>(sn.n_svar);
      static_words[so + 1u] = static_cast<uint32_t>(sn.n_cvar);
      static_words[so + 2u] = static_cast<uint32_t>(sn.n_parm);
      static_words[so + 3u] = static_cast<uint32_t>(sn.n_nodes);
      static_words[so + 4u] = static_cast<uint32_t>(sn.n_modes);
      static_words[so + 5u] = static_cast<uint32_t>(sn.hist_n_nodes);
      static_words[so + 6u] = static_cast<uint32_t>(sn.n_rois);
      static_words[so + 7u] = sl.H_cap;
      static_words[so + 8u] = static_cast<uint32_t>(sn.hist_cvars.size());
      static_words[so + 9u] =
          (sn.hist_space == SpaceKind::RoiPooled) ? 1u : 0u;
      static_words[so + 10u] = static_cast<uint32_t>(sn.integrator);
      static_words[so + 11u] = sn.K;
      static_words[so + 12u] = static_cast<uint32_t>(sn.n_int_svar);
      static_words[so + 13u] =
          static_cast<uint32_t>(pre.subnet_derived_size[s]);
      static_words[so + 14u] = static_cast<uint32_t>(sn.n_lc_channels);
      static_words[so + 15u] = sn.has_local_coupling ? 1u : 0u;
      static_words[so + 16u] = static_cast<uint32_t>(sn.stimuli.size());
      static_words[so + 17u] = static_cast<uint32_t>(sn.noise.kind);
      static_words[so + 18u] = static_cast<uint32_t>(sl.eff_rng_kind);
      static_words[so + 19u] = sn.all_svars_integrated ? 1u : 0u;
      static_words[so + 20u] = static_cast<uint32_t>(sn.clamp_idx.size());
      static_words[so + 21u] = static_cast<uint32_t>(sn.model_id);
      static_words[so + 22u] = f32_bits(sn.dt_f32);
      write_f64_words(&static_words[so + 23u], sl.dt_sqrt_lambda);
      write_f64_words(&static_words[so + 25u], sl.E);
      write_f64_words(&static_words[so + 27u], sl.sqrt_1_E2);
      write_f64_words(&static_words[so + 29u], sl.sqrt_dt);
      static_words[so + 31u] = sl.mul_eq_off;
      static_words[so + 32u] = sl.st_hcv_off;
      static_words[so + 33u] = sl.st_sv_mask_off;
      static_words[so + 34u] = sl.st_sv_lo_off;
      static_words[so + 35u] = sl.st_sv_hi_off;
      static_words[so + 36u] = sl.st_clamp_idx_off;
      static_words[so + 37u] = sl.st_clamp_val_off;
      static_words[so + 38u] = sl.st_rmap_off;
      static_words[so + 39u] = sl.st_inv_roi_off;
      static_words[so + 40u] = sl.st_roi_ptr_off;
      static_words[so + 41u] = sl.st_roi_vert_off;
      static_words[so + 42u] = sl.st_lc_off;
      static_words[so + 43u] = sl.st_nsig_off;
      static_words[so + 44u] = sl.stim_start_idx;
      static_words[so + 45u] = sl.x_off;
      static_words[so + 46u] = sl.xi_off;
      static_words[so + 47u] = sl.dx_off;
      static_words[so + 48u] = sl.k2_off;
      static_words[so + 49u] = sl.k3_off;
      static_words[so + 50u] = sl.k4_off;
      static_words[so + 51u] = sl.stim_dx_off;
      static_words[so + 52u] = sl.c_off;
      static_words[so + 53u] = sl.pre_c_off;
      static_words[so + 54u] = sl.post_c_off;
      static_words[so + 55u] = sl.p_off;
      static_words[so + 56u] = sl.derived_off;
      static_words[so + 57u] = sl.stim_scale_off;
      static_words[so + 58u] = sl.lc_val_off;
      static_words[so + 59u] = sl.ring_off;
      static_words[so + 60u] = sl.noise_off;
      static_words[so + 61u] = sl.ou_eta_off;
      static_words[so + 62u] = sl.philox_key_off;
      static_words[so + 63u] = sl.mt_state_off;
    }

    for (size_t pi = 0; pi < net.projections.size(); ++pi) {
      const CompiledProjection &p = net.projections[pi];
      const CompiledSubnet &src = net.subnets[static_cast<size_t>(p.src_subnet)];
      const CompiledSubnet &tgt = net.subnets[static_cast<size_t>(p.tgt_subnet)];
      ProjLayout &pl = projs[pi];
      pl.cfp_off = alloc_sim_lane(pl.cfp_stride_floats);
      pl.scale_off = alloc_sim_lane(1u);
      if (pl.has_cv_ov) {
        pl.cv_w_off = alloc_sim_lane(1u);
        const size_t nnz =
            p.indptr.empty() ? 0u : static_cast<size_t>(p.indptr.back());
        pl.idelays_w_off = alloc_sim_lane(nnz);
      } else {
        pl.cv_w_off = 0xFFFFFFFFu;
        pl.idelays_w_off = 0xFFFFFFFFu;
      }
      if (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic) {
        pl.tmp_ps_c0_off = alloc_sim_lane(static_cast<size_t>(src.n_modes));
      } else if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
        pl.tmp_ps_c0_off = alloc_sim_lane(static_cast<size_t>(p.n_csr_rows));
      } else {
        pl.tmp_ps_c0_off = 0xFFFFFFFFu;
      }
      pl.roi_c_off = pl.csr_row_is_roi
                         ? alloc_sim_lane(checked_mul_sz(
                               checked_mul_sz(p.channels.size(),
                                              static_cast<size_t>(p.n_csr_rows),
                                              "SimArena roi_c"),
                               static_cast<size_t>(tgt.n_modes),
                               "SimArena roi_c"))
                         : 0xFFFFFFFFu;

      const uint32_t po = proj_desc_off + static_cast<uint32_t>(pi) * 32u;
      static_words[po + 23u] = pl.cfp_off;
      static_words[po + 24u] = pl.scale_off;
      static_words[po + 25u] = pl.cv_w_off;
      static_words[po + 26u] = pl.idelays_w_off;
      static_words[po + 27u] = pl.tmp_ps_c0_off;
    }
    (void)checked_u32(sim_cur, "SimArena end");
    sim_total_words = std::max<size_t>(sim_cur, 16u);

    // MonFeatArena layout
    size_t mf_cur = 0u;
    auto alloc_mf_lane = [&](size_t elems_per_lane) -> uint32_t {
      if (elems_per_lane == 0u) return 0xFFFFFFFFu;
      mf_cur = checked_add_sz(mf_cur, 1u, "MonFeatArena align") & ~size_t{1u};
      const uint32_t off = checked_u32(mf_cur, "MonFeatArena");
      const size_t span = checked_mul_sz(
          elems_per_lane, static_cast<size_t>(B_stride), "MonFeatArena");
      mf_cur = checked_add_sz(mf_cur, span, "MonFeatArena");
      return off;
    };
    auto alloc_mf_flat = [&](size_t total_words) -> uint32_t {
      if (total_words == 0u) return 0xFFFFFFFFu;
      mf_cur = checked_add_sz(mf_cur, 1u, "MonFeatArena align") & ~size_t{1u};
      const uint32_t off = checked_u32(mf_cur, "MonFeatArena");
      mf_cur = checked_add_sz(mf_cur, total_words, "MonFeatArena");
      return off;
    };

    for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan.monitors[mi];
      MonLayout &ml = mons[mi];
      const bool is_feat_mon = !pre.unique_feature_names.empty() &&
                               !pre.mon_to_feat_slots[mi].empty();
      ml.staging_off = is_feat_mon ? alloc_mf_lane(ml.n_elem) : 0xFFFFFFFFu;
      ml.proj_pkey_off = 0xFFFFFFFFu;
      ml.proj_mt_off = 0xFFFFFFFFu;
      ml.proj_eta_off = 0xFFFFFFFFu;
      ml.proj_obs_scale_off = 0xFFFFFFFFu;

      if (ml.is_window_avg) {
        if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
          ml.mf_state_off = alloc_mf_lane(checked_mul_sz(
              static_cast<size_t>(std::max(1, cm.istep)),
              static_cast<size_t>(ml.n_elem), "MonFeatArena win_avg"));
        } else {
          ml.mf_state_off = alloc_mf_lane(checked_mul_sz(
              static_cast<size_t>(ml.n_elem), 2u, "MonFeatArena win_avg"));
        }
      } else if (ml.is_bold) {
        const size_t bold_frames = checked_add_sz(
            static_cast<size_t>(std::max(1, cm.interim_istep)),
            checked_add_sz(cm.hrf_kernel.size(),
                           (cm.kind == MonitorKind::BoldRegionROI ? 1u : 0u),
                           "MonFeatArena bold"),
            "MonFeatArena bold");
        const size_t bold_elems = checked_mul_sz(
            bold_frames,
            checked_mul_sz(static_cast<size_t>(ml.src_elems), 2u,
                           "MonFeatArena bold"),
            "MonFeatArena bold");
        ml.mf_state_off = alloc_mf_lane(bold_elems);
      } else if (ml.is_bw) {
        ml.mf_state_off = alloc_mf_lane(checked_mul_sz(
            12u, static_cast<size_t>(std::max(0, cm.n_space)),
            "MonFeatArena bw"));
      } else if (ml.is_proj) {
        const size_t vs = checked_mul_sz(
            static_cast<size_t>(std::max(0, cm.n_voi)),
            static_cast<size_t>(std::max(0, cm.n_sensors)),
            "MonFeatArena proj vs");
        ml.mf_state_off = alloc_mf_lane(checked_add_sz(
            checked_mul_sz(vs, 6u, "MonFeatArena proj"), 630u,
            "MonFeatArena proj"));
        const uint32_t bs = B_stride;
        const uint32_t acc_w = checked_mul3_u32(
            vs, static_cast<size_t>(bs), 2u, "MonFeatArena proj acc_w");
        const uint32_t eta_off =
            checked_u32(checked_add_sz(ml.mf_state_off, acc_w, "proj eta"),
                        "proj eta");
        const uint32_t pkey_off =
            checked_u32(checked_add_sz(eta_off, acc_w, "proj pkey"),
                        "proj pkey");
        const uint32_t mt_off = checked_u32(
            checked_add_sz(pkey_off,
                           checked_mul_sz(2u, static_cast<size_t>(bs), "proj mt"),
                           "proj mt"),
            "proj mt");
        ml.proj_eta_off = eta_off;
        ml.proj_pkey_off = pkey_off;
        ml.proj_mt_off = mt_off;
        if (ml.has_obs_scale_ov) {
          ml.proj_obs_scale_off = alloc_mf_lane(1u);
        }
      } else {
        ml.mf_state_off = 0xFFFFFFFFu;
      }

      const uint32_t mo = mon_desc_off + static_cast<uint32_t>(mi) * 48u;
      static_words[mo + 42u] = ml.mf_state_off;
      static_words[mo + 45u] = ml.staging_off;
    }

    // Monitor initialization prefix stops here; feature slots can be GPU-zeroed.
    const size_t mf_init_words = mf_cur;
    if (mf_init_words_out != nullptr) {
      *mf_init_words_out = mf_init_words;
    }

    for (size_t slot = 0; slot < fslots.size(); ++slot) {
      FeatSlotLayout &fsl = fslots[slot];
      fsl.mf_online_off = fsl.has_tier1
                              ? alloc_mf_lane(24u * fsl.n_series + fsl.n_series)
                              : 0xFFFFFFFFu;
      const size_t total_ser = checked_mul_sz(
          static_cast<size_t>(B_batch), static_cast<size_t>(fsl.n_series),
          "MonFeatArena total_ser");
      fsl.mf_ts_off = (fsl.has_order || fsl.has_welch || fsl.has_fc ||
                       fsl.has_fcd || fsl.need_hybrid_host)
                          ? alloc_mf_flat(checked_mul_sz(
                                total_ser, static_cast<size_t>(fsl.w_len),
                                "MonFeatArena ts"))
                          : 0xFFFFFFFFu;
      fsl.mf_order_scratch_off =
          (fsl.has_order && fsl.w_len > 0u)
              ? alloc_mf_flat(checked_mul_sz(
                    total_ser,
                    checked_add_sz(
                        checked_mul_sz(static_cast<size_t>(fsl.w_len), 2u,
                                       "MonFeatArena order"),
                        static_cast<size_t>(std::max(1, cfg.feature_params.bins)),
                        "MonFeatArena order"),
                    "MonFeatArena order"))
              : 0xFFFFFFFFu;
      fsl.mf_psd_off = (fsl.has_welch && fsl.w_len > 0u)
                           ? alloc_mf_flat(checked_mul_sz(
                                 total_ser,
                                 checked_mul_sz(static_cast<size_t>(fsl.n_freq),
                                                2u, "MonFeatArena psd"),
                                 "MonFeatArena psd"))
                           : 0xFFFFFFFFu;
      const size_t total_grp = checked_mul_sz(
          static_cast<size_t>(B_batch), static_cast<size_t>(fsl.n_groups),
          "MonFeatArena total_grp");
      fsl.mf_fc_scratch_off =
          (fsl.has_fc && fsl.fc_scratch_stride > 0u)
              ? alloc_mf_flat(checked_mul_sz(
                    total_grp, static_cast<size_t>(fsl.fc_scratch_stride),
                    "MonFeatArena fc_scratch"))
              : 0xFFFFFFFFu;
      fsl.mf_fcd_scratch_off =
          (fsl.has_fcd && fsl.fcd_scratch_stride > 0u)
              ? alloc_mf_flat(checked_mul_sz(
                    total_grp, static_cast<size_t>(fsl.fcd_scratch_stride),
                    "MonFeatArena fcd_scratch"))
              : 0xFFFFFFFFu;
      if (fsl.st_fc_desc_off != 0xFFFFFFFFu) {
        static_words[fsl.st_fc_desc_off + 10u] = fsl.mf_fc_scratch_off;
        static_words[fsl.st_fc_desc_off + 12u] = fsl.mf_fcd_scratch_off;
      }

      const uint32_t fo =
          feat_slot_desc_off + static_cast<uint32_t>(slot) * 24u;
      static_words[fo + 13u] = fsl.mf_online_off;
      static_words[fo + 14u] = fsl.mf_ts_off;
      static_words[fo + 19u] = fsl.mf_psd_off;
      static_words[fo + 22u] = fsl.mf_order_scratch_off;
    }
    (void)checked_u32(mf_cur, "MonFeatArena end");
    mf_total_words = std::max<size_t>(mf_cur, 16u);

    // OutArena layout: monitor traces, then features (starts at word 0)
    size_t out_cur = 0u;
    auto alloc_out = [&](size_t words) -> uint32_t {
      if (words == 0u) return 0xFFFFFFFFu;
      out_cur = checked_add_sz(out_cur, 1u, "OutArena align") & ~size_t{1u};
      const uint32_t off = checked_u32(out_cur, "OutArena");
      out_cur = checked_add_sz(out_cur, words, "OutArena");
      return off;
    };

    for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
      MonLayout &ml = mons[mi];
      if (cfg.retain_traces && ml.n_emit > 0u && ml.n_elem > 0u) {
        ml.out_mon_off = alloc_out(checked_mul_sz(
            checked_mul_sz(static_cast<size_t>(B_batch),
                           static_cast<size_t>(ml.n_emit), "OutArena mon"),
            static_cast<size_t>(ml.n_elem), "OutArena mon"));
      } else {
        ml.out_mon_off = 0xFFFFFFFFu;
      }
      const uint32_t mo = mon_desc_off + static_cast<uint32_t>(mi) * 48u;
      static_words[mo + 44u] = ml.out_mon_off;
    }

    for (size_t slot = 0; slot < fslots.size(); ++slot) {
      FeatSlotLayout &fsl = fslots[slot];
      for (size_t ei = 0; ei < fsl.entries.size(); ++ei) {
        FeatEntryMeta &em = fsl.entries[ei];
        if (!em.on_gpu || em.row_elems == 0u) {
          em.out_off = 0xFFFFFFFFu;
        } else {
          em.out_off = alloc_out(checked_mul_sz(
              static_cast<size_t>(B_batch),
              checked_mul_sz(static_cast<size_t>(em.row_elems), 2u,
                             "OutArena feat"),
              "OutArena feat"));
        }
        static_words[fsl.feat_entry_base + ei * 4u + 1u] = em.out_off;
      }
    }
    (void)checked_u32(out_cur, "OutArena end");
    out_total_words = std::max<size_t>(out_cur, 16u);

    // FlagsArena layout: [0..B_stride): had_non_finite, then B_stride per BW monitor
    size_t flags_cur = static_cast<size_t>(B_stride);
    for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
      MonLayout &ml = mons[mi];
      if (ml.is_bw) {
        ml.bw_pois_off = checked_u32(flags_cur, "FlagsArena bw_pois");
        flags_cur = checked_add_sz(flags_cur, static_cast<size_t>(B_stride),
                                   "FlagsArena bw_pois");
        const uint32_t mo = mon_desc_off + static_cast<uint32_t>(mi) * 48u;
        static_words[mo + 31u] = ml.bw_pois_off;
      } else {
        ml.bw_pois_off = 0xFFFFFFFFu;
      }
    }
    (void)checked_u32(flags_cur, "FlagsArena end");
    flags_total_words = std::max<size_t>(flags_cur, 16u);
  }
};

// ---------------------------------------------------------------------------
// Auto-Batch Sizing
// ---------------------------------------------------------------------------

inline void compute_auto_batch_cap(
    const CompiledNetwork &net, const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, const ArenaPlan &ap,
    uint32_t max_rows, uint64_t max_ssbo_range, uint64_t max_alloc_size,
    uint64_t dev_local_bytes, uint32_t &b_batch_out, uint32_t &b_stride_out) {
  uint32_t cap = std::max<uint32_t>(1u, std::min<uint32_t>(max_rows, 4096u));
  const uint64_t min_sb_limit =
      std::max<uint64_t>(64ull, std::min(max_ssbo_range, max_alloc_size));
  const uint64_t vram_budget = static_cast<uint64_t>(
      std::max<double>(64.0 * 1024.0 * 1024.0,
                       0.70 * static_cast<double>(dev_local_bytes)));
  const uint64_t st_bytes = std::max<uint64_t>(
      static_cast<uint64_t>(ap.static_words.size()) * sizeof(uint32_t), 64ull);

  ArenaPlan probe_ap = ap;
  auto fits_limits = [&](uint32_t b) -> bool {
    try {
      const uint32_t str = (b + 15u) & ~15u;
      size_t sw = 0u, mw = 0u, ow = 0u, fw = 0u, miw = 0u;
      probe_ap = ap;
      probe_ap.layout_batch_arenas(net, plan, cfg, pre, b, str, sw, mw, ow,
                                   fw, &miw);
      const uint64_t sim_b =
          std::max<uint64_t>(static_cast<uint64_t>(sw) * 4ull, 64ull);
      const uint64_t mf_b =
          std::max<uint64_t>(static_cast<uint64_t>(mw) * 4ull, 64ull);
      const uint64_t out_b =
          std::max<uint64_t>(static_cast<uint64_t>(ow) * 4ull, 64ull);
      const uint64_t flg_b =
          std::max<uint64_t>(static_cast<uint64_t>(fw) * 4ull, 64ull);
      if (st_bytes > min_sb_limit || sim_b > min_sb_limit ||
          mf_b > min_sb_limit || out_b > min_sb_limit ||
          flg_b > min_sb_limit) {
        return false;
      }
      return (st_bytes + sim_b + mf_b + out_b + flg_b) <= vram_budget;
    } catch (const std::overflow_error &) {
      return false;
    }
  };

  while (cap > 1u && !fits_limits(cap)) {
    cap = std::max<uint32_t>(1u, cap / 2u);
  }
  b_batch_out = cap;
  b_stride_out = (cap + 15u) & ~15u;
}

// ---------------------------------------------------------------------------
// SimArena & MonFeatArena Host Packing
// ---------------------------------------------------------------------------

inline void populate_sim_arena(
    const CompiledNetwork &net, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, const ArenaPlan &ap,
    uint32_t B_stride, const std::vector<size_t> &batch_rows,
    uint32_t *sim_dst) {
  const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());
  auto write_f = [&](uint32_t word_off, float v) {
    sim_dst[word_off] = f32_bits(v);
  };

  for (size_t s = 0; s < net.subnets.size(); ++s) {
    const CompiledSubnet &sn = net.subnets[s];
    const SubnetLayout &sl = ap.subnets[s];
    const size_t nm =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t state_sz = static_cast<size_t>(sn.n_svar) * nm;

    // 1. Base + overridden p
    for (int n = 0; n < sn.n_nodes; ++n) {
      for (int k = 0; k < sn.n_parm; ++k) {
        const float v = sn.params[static_cast<size_t>(n) * sn.n_parm +
                                  static_cast<size_t>(k)];
        const size_t elem =
            static_cast<size_t>(n) * sn.n_parm + static_cast<size_t>(k);
        for (uint32_t b = 0u; b < B_batch; ++b) {
          write_f(sl.p_off + static_cast<uint32_t>(elem) * B_stride + b, v);
        }
      }
    }
    for (size_t ov_i : pre.subnet_param_ovs[s]) {
      const SweepOverrideSpec &ov = cfg.overrides[ov_i];
      const int n_beg = (ov.node_idx < 0) ? 0 : ov.node_idx;
      const int n_end = (ov.node_idx < 0) ? sn.n_nodes : (ov.node_idx + 1);
      for (uint32_t b = 0u; b < B_batch; ++b) {
        const float v = ov.values[batch_rows[b]];
        for (int n = n_beg; n < n_end; ++n) {
          const size_t elem = static_cast<size_t>(n) * sn.n_parm +
                              static_cast<size_t>(ov.param_idx);
          write_f(sl.p_off + static_cast<uint32_t>(elem) * B_stride + b, v);
        }
      }
    }

    // 2. Derived data
    if (pre.subnet_has_derived[s] != 0u && sl.derived_off != 0xFFFFFFFFu) {
      const size_t dsz = static_cast<size_t>(pre.subnet_derived_size[s]);
      for (size_t k = 0; k < sn.derived_data.size(); ++k) {
        const float dv = sn.derived_data[k];
        for (uint32_t b = 0u; b < B_batch; ++b) {
          write_f(sl.derived_off + static_cast<uint32_t>(k) * B_stride + b,
                  dv);
        }
      }
      for (size_t ov_i : pre.subnet_derived_ovs[s]) {
        const SweepOverrideSpec &ov = cfg.overrides[ov_i];
        if (ov.values.size() == dsz * static_cast<size_t>(cfg.n_sweep)) {
          for (uint32_t b = 0u; b < B_batch; ++b) {
            const float *src_r = ov.values.data() + batch_rows[b] * dsz;
            for (size_t k = 0; k < dsz; ++k) {
              write_f(sl.derived_off + static_cast<uint32_t>(k) * B_stride + b,
                      src_r[k]);
            }
          }
        } else if (ov.values.size() == static_cast<size_t>(cfg.n_sweep) &&
                   ov.param_idx >= 0 &&
                   static_cast<size_t>(ov.param_idx) < dsz) {
          for (uint32_t b = 0u; b < B_batch; ++b) {
            write_f(sl.derived_off +
                        static_cast<uint32_t>(ov.param_idx) * B_stride + b,
                    ov.values[batch_rows[b]]);
          }
        }
      }
    }

    // 3. Stimulus scale
    if (!sn.stimuli.empty()) {
      for (size_t st_i = 0; st_i < sn.stimuli.size(); ++st_i) {
        for (uint32_t b = 0u; b < B_batch; ++b) {
          write_f(
              sl.stim_scale_off + static_cast<uint32_t>(st_i) * B_stride + b,
              1.0f);
        }
      }
      for (size_t ov_i : pre.subnet_stim_ovs[s]) {
        const SweepOverrideSpec &ov = cfg.overrides[ov_i];
        for (uint32_t b = 0u; b < B_batch; ++b) {
          write_f(sl.stim_scale_off +
                      static_cast<uint32_t>(ov.stim_idx) * B_stride + b,
                  ov.values[batch_rows[b]]);
        }
      }
    }

    // 4. Initial state x
    if (!cfg.initial_states.empty() && s < cfg.initial_states.size() &&
        !cfg.initial_states[s].empty()) {
      if (cfg.initial_states[s].size() == state_sz) {
        const float *ic = cfg.initial_states[s].data();
        for (size_t k = 0; k < state_sz; ++k) {
          for (uint32_t b = 0u; b < B_batch; ++b) {
            write_f(sl.x_off + static_cast<uint32_t>(k) * B_stride + b, ic[k]);
          }
        }
      } else {
        for (uint32_t b = 0u; b < B_batch; ++b) {
          const float *ic =
              cfg.initial_states[s].data() + batch_rows[b] * state_sz;
          for (size_t k = 0; k < state_sz; ++k) {
            write_f(sl.x_off + static_cast<uint32_t>(k) * B_stride + b, ic[k]);
          }
        }
      }
    }

    // 5. RNG state & optional OU init_eta
    if (sl.noise_active) {
      const bool has_rseeds = !cfg.row_seeds.empty();
      const bool cfg_crn_active = sweep_detail::is_crn_seed(cfg.seed);
      for (uint32_t b = 0u; b < B_batch; ++b) {
        const size_t row = batch_rows[b];
        const sweep_detail::SweepRowSeed rs =
            sweep_detail::resolve_sweep_row_seed(
                cfg, static_cast<uint64_t>(row));
        const uint64_t l_seed = rs.base_seed;
        const uint64_t l_sidx = rs.eff_row;
        const bool row_crn_active = rs.crn_active;
        if (sl.eff_rng_kind == RngKind::Philox4x32) {
          const uint64_t p_seed =
              (!has_rseeds && !cfg.has_seed && !row_crn_active)
                  ? sn.noise.seed
                  : l_seed;
          const uint64_t key = tvb::philox4x32_sweep_key(p_seed, l_sidx);
          sim_dst[sl.philox_key_off + 0u * B_stride + b] =
              static_cast<uint32_t>(key & 0xFFFFFFFFull);
          sim_dst[sl.philox_key_off + 1u * B_stride + b] =
              static_cast<uint32_t>(key >> 32);
        } else if (sl.eff_rng_kind == RngKind::NumPyMT19937) {
          tvb::NumPyMT19937 mt;
          if (!has_rseeds && !cfg.has_seed && !row_crn_active &&
              sn.noise.has_mt_state && (cfg.n_sweep == 1 || cfg.shared_noise)) {
            mt.set_state(sn.noise.mt_state);
          } else {
            mt.seed(sweep_detail::mix_mt_seed(
                l_seed, l_sidx, static_cast<uint64_t>(s), sn.noise.seed));
          }
          const tvb::NumPyMT19937State mst = mt.get_state();
          for (size_t k = 0; k < 624u; ++k) {
            sim_dst[sl.mt_state_off + static_cast<uint32_t>(k) * B_stride + b] =
                mst.key[k];
          }
          sim_dst[sl.mt_state_off + 624u * B_stride + b] =
              static_cast<uint32_t>(mst.pos);
          sim_dst[sl.mt_state_off + 625u * B_stride + b] =
              static_cast<uint32_t>(mst.has_gauss);
          uint64_t cb_bits = 0u;
          std::memcpy(&cb_bits, &mst.cached_gauss, 8);
          sim_dst[sl.mt_state_off + 626u * B_stride + b] =
              static_cast<uint32_t>(cb_bits & 0xFFFFFFFFull);
          sim_dst[sl.mt_state_off + 627u * B_stride + b] =
              static_cast<uint32_t>(cb_bits >> 32);
        }
      }
      if (sl.coloured && !has_rseeds && !cfg.has_seed && !cfg_crn_active &&
          !sn.noise.init_eta.empty()) {
        const size_t int_elems = static_cast<size_t>(sn.n_int_svar) * nm;
        for (size_t k = 0; k < int_elems; ++k) {
          const double ev = sn.noise.init_eta[k];
          for (uint32_t b = 0u; b < B_batch; ++b) {
            write_f64_words(&sim_dst[sl.ou_eta_off +
                                     (static_cast<uint32_t>(k) * B_stride + b) *
                                         2u],
                            ev);
          }
        }
      }
      if (sl.has_nsig_ov && sl.nsig_w_off != 0xFFFFFFFFu) {
        const size_t node_modes =
            static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
        for (size_t k = 0; k < state_sz; ++k) {
          const float base_nv =
              (k < sn.noise.nsig_full.size()) ? sn.noise.nsig_full[k] : 0.0f;
          for (uint32_t b = 0u; b < B_batch; ++b) {
            write_f(sl.nsig_w_off + static_cast<uint32_t>(k) * B_stride + b,
                    base_nv);
          }
        }
        for (size_t ov_i : pre.subnet_nsig_ovs[s]) {
          const SweepOverrideSpec &ov = cfg.overrides[ov_i];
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
                for (uint32_t b = 0u; b < B_batch; ++b) {
                  write_f(sl.nsig_w_off +
                              static_cast<uint32_t>(flat_idx) * B_stride + b,
                          ov.values[batch_rows[b]]);
                }
              }
            }
          }
        }
      }
      if (sl.has_noise_scale_ov && sl.noise_scale_off != 0xFFFFFFFFu) {
        for (uint32_t b = 0u; b < B_batch; ++b) {
          float sc = 1.0f;
          for (size_t ov_i : pre.subnet_noise_scale_ovs[s]) {
            sc *= cfg.overrides[ov_i].values[batch_rows[b]];
          }
          write_f(sl.noise_scale_off + b, sc);
        }
      }
    }
  }

  // 6. Projections cfp, scale, cv_w, idelays_w
  for (size_t pi = 0; pi < net.projections.size(); ++pi) {
    const CompiledProjection &p = net.projections[pi];
    const CompiledSubnet &src = net.subnets[static_cast<size_t>(p.src_subnet)];
    const ProjLayout &pl = ap.projs[pi];
    for (size_t k = 0; k < p.coupling_params.size(); ++k) {
      const float v = p.coupling_params[k];
      for (uint32_t b = 0u; b < B_batch; ++b) {
        write_f(pl.cfp_off + static_cast<uint32_t>(k) * B_stride + b, v);
      }
    }
    for (size_t ov_i : pre.proj_param_ovs[pi]) {
      const SweepOverrideSpec &ov = cfg.overrides[ov_i];
      for (uint32_t b = 0u; b < B_batch; ++b) {
        write_f(
            pl.cfp_off + static_cast<uint32_t>(ov.param_idx) * B_stride + b,
            ov.values[batch_rows[b]]);
      }
    }
    for (uint32_t b = 0u; b < B_batch; ++b) {
      write_f(pl.scale_off + b, p.scale);
    }
    for (size_t ov_i : pre.proj_scale_ovs[pi]) {
      const SweepOverrideSpec &ov = cfg.overrides[ov_i];
      for (uint32_t b = 0u; b < B_batch; ++b) {
        write_f(pl.scale_off + b, ov.values[batch_rows[b]]);
      }
    }
    if (pl.has_cv_ov) {
      for (uint32_t b = 0u; b < B_batch; ++b) {
        write_f(pl.cv_w_off + b, p.cv);
      }
      for (size_t ov_i : pre.proj_cv_ovs[pi]) {
        const SweepOverrideSpec &ov = cfg.overrides[ov_i];
        for (uint32_t b = 0u; b < B_batch; ++b) {
          write_f(pl.cv_w_off + b, ov.values[batch_rows[b]]);
        }
      }
      const size_t nnz =
          p.indptr.empty() ? 0u : static_cast<size_t>(p.indptr.back());
      const uint32_t h_cap =
          pre.eff_H_cap.empty()
              ? src.H_cap
              : pre.eff_H_cap[static_cast<size_t>(p.src_subnet)];
      const uint32_t max_delay = (h_cap > 0u) ? (h_cap - 1u) : 0u;
      for (uint32_t b = 0u; b < B_batch; ++b) {
        float cv_val = p.cv;
        std::memcpy(&cv_val, &sim_dst[pl.cv_w_off + b], sizeof(float));
        for (size_t nz = 0; nz < nnz; ++nz) {
          uint32_t d = static_cast<uint32_t>(p.idelays[nz]);
          if (!p.lengths.empty() && cv_val > 0.0f && src.dt > 0.0) {
            const double dm = static_cast<double>(p.lengths[nz]) /
                              (static_cast<double>(cv_val) * src.dt);
            d = static_cast<uint32_t>(std::max<double>(0.0, std::rint(dm)));
            if (max_delay > 0u && d > max_delay) d = max_delay;
          }
          sim_dst[pl.idelays_w_off + static_cast<uint32_t>(nz) * B_stride + b] =
              d;
        }
      }
    }
  }
}

inline void populate_mon_feat_arena(
    const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, const ArenaPlan &ap,
    uint32_t B_stride, const std::vector<size_t> &batch_rows,
    uint32_t *mf_dst) {
  const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());

  for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
    const CompiledMonitor &cm = plan.monitors[mi];
    const MonLayout &ml = ap.mons[mi];
    if (ml.is_bw && ml.mf_state_off != 0xFFFFFFFFu) {
      const uint32_t ns = static_cast<uint32_t>(cm.n_space);
      for (uint32_t r = 0u; r < ns; ++r) {
        for (uint32_t b = 0u; b < B_batch; ++b) {
          write_f64_words(
              &mf_dst[ml.mf_state_off + ((1u * ns + r) * B_stride + b) * 2u],
              1.0);
          write_f64_words(
              &mf_dst[ml.mf_state_off + ((2u * ns + r) * B_stride + b) * 2u],
              1.0);
          write_f64_words(
              &mf_dst[ml.mf_state_off + ((3u * ns + r) * B_stride + b) * 2u],
              1.0);
        }
      }
    }
    if (ml.is_proj && cm.obsnoise.kind != NoiseKind::None &&
        ml.eff_obs_rng != RngKind::None) {
      if (ml.has_obs_scale_ov && ml.proj_obs_scale_off != 0xFFFFFFFFu) {
        for (uint32_t b = 0u; b < B_batch; ++b) {
          float sc = 1.0f;
          for (size_t ov_i : pre.mon_obsnoise_scale_ovs[mi]) {
            sc *= cfg.overrides[ov_i].values[batch_rows[b]];
          }
          mf_dst[ml.proj_obs_scale_off + b] = f32_bits(sc);
        }
      }
      const bool has_rseeds = !cfg.row_seeds.empty();
      const bool has_cfg_seed = cfg.has_seed;
      for (uint32_t b = 0u; b < B_batch; ++b) {
        const uint64_t row = static_cast<uint64_t>(batch_rows[b]);
        const sweep_detail::SweepRowSeed rs =
            sweep_detail::resolve_sweep_row_seed(cfg, row);
        const bool row_crn_active = rs.crn_active;
        const uint64_t eff_base_seed = rs.base_seed;
        const uint64_t eff_row_arg = rs.eff_row;
        const bool reseed_proj =
            has_rseeds || !cfg.shared_noise || has_cfg_seed || row_crn_active;
        const bool ignore_init_eta =
            has_rseeds || has_cfg_seed || row_crn_active;
        uint64_t pkey = 0u;
        tvb::NumPyMT19937 mt;
        if (ml.eff_obs_rng == RngKind::Philox4x32) {
          if (!reseed_proj) {
            pkey = cm.obsnoise.seed;
          } else if (has_rseeds || has_cfg_seed || row_crn_active) {
            pkey = tvb::philox4x32_sweep_key(
                eff_base_seed,
                (cm.obsnoise.seed ^ eff_row_arg) ^
                    (static_cast<uint64_t>(mi) << 32));
          } else {
            pkey = tvb::philox4x32_sweep_key(cm.obsnoise.seed, row);
          }
          mf_dst[ml.proj_pkey_off + 0u * B_stride + b] =
              static_cast<uint32_t>(pkey & 0xFFFFFFFFull);
          mf_dst[ml.proj_pkey_off + 1u * B_stride + b] =
              static_cast<uint32_t>(pkey >> 32);
        } else if (ml.eff_obs_rng == RngKind::NumPyMT19937) {
          if (!reseed_proj ||
              (!has_rseeds && !has_cfg_seed && !row_crn_active &&
               cm.obsnoise.has_mt_state &&
               (cfg.n_sweep == 1 || cfg.shared_noise))) {
            if (cm.obsnoise.has_mt_state) {
              mt.set_state(cm.obsnoise.mt_state);
            } else {
              mt.seed(sweep_detail::mix_mt_seed(cm.obsnoise.seed, 0u,
                                                static_cast<uint64_t>(mi), 0u));
            }
          } else if (has_rseeds || has_cfg_seed || row_crn_active) {
            mt.seed(sweep_detail::mix_mt_seed(eff_base_seed, eff_row_arg,
                                              static_cast<uint64_t>(mi),
                                              cm.obsnoise.seed));
          } else {
            mt.seed(sweep_detail::mix_mt_seed(cm.obsnoise.seed, row,
                                              static_cast<uint64_t>(mi), 0u));
          }
          const tvb::NumPyMT19937State mst = mt.get_state();
          for (size_t k = 0; k < 624u; ++k) {
            mf_dst[ml.proj_mt_off + static_cast<uint32_t>(k) * B_stride + b] =
                mst.key[k];
          }
          mf_dst[ml.proj_mt_off + 624u * B_stride + b] =
              static_cast<uint32_t>(mst.pos);
          mf_dst[ml.proj_mt_off + 625u * B_stride + b] =
              static_cast<uint32_t>(mst.has_gauss);
          uint64_t cb_bits = 0u;
          std::memcpy(&cb_bits, &mst.cached_gauss, 8);
          mf_dst[ml.proj_mt_off + 626u * B_stride + b] =
              static_cast<uint32_t>(cb_bits & 0xFFFFFFFFull);
          mf_dst[ml.proj_mt_off + 627u * B_stride + b] =
              static_cast<uint32_t>(cb_bits >> 32);
        }

        if (cm.obsnoise.ntau > 0.0 && cm.n_sensors > 0 && cm.n_voi > 0) {
          const size_t ns_sz = static_cast<size_t>(cm.n_sensors);
          const size_t nv_sz = static_cast<size_t>(cm.n_voi);
          const size_t vs = ns_sz * nv_sz;
          const bool allow_init_eta = (!reseed_proj) || (!ignore_init_eta);
          if (allow_init_eta && cm.obsnoise.init_eta.size() == vs) {
            for (size_t idx_sv = 0; idx_sv < vs; ++idx_sv) {
              write_f64_words(
                  &mf_dst[ml.proj_eta_off +
                          (static_cast<uint32_t>(idx_sv) * B_stride + b) * 2u],
                  cm.obsnoise.init_eta[idx_sv]);
            }
          } else if (allow_init_eta && cm.obsnoise.init_eta.size() == ns_sz) {
            for (size_t s_i = 0; s_i < ns_sz; ++s_i) {
              for (size_t v_i = 0; v_i < nv_sz; ++v_i) {
                const size_t idx_sv = s_i * nv_sz + v_i;
                write_f64_words(
                    &mf_dst[ml.proj_eta_off +
                            (static_cast<uint32_t>(idx_sv) * B_stride + b) *
                                2u],
                    cm.obsnoise.init_eta[s_i]);
              }
            }
          } else {
            std::vector<double> sens_eta(static_cast<size_t>(cm.n_sensors),
                                         0.0);
            if (ml.eff_obs_rng == RngKind::Philox4x32) {
              mon_detail::fill_philox_normals_f64(
                  sens_eta.data(), static_cast<size_t>(cm.n_sensors), pkey,
                  ~uint64_t{0}, 0x80000000u | cm.monitor_idx);
            } else {
              mt.fill_normals_f64(sens_eta.data(),
                                  static_cast<size_t>(cm.n_sensors));
              const tvb::NumPyMT19937State mst2 = mt.get_state();
              for (size_t k = 0; k < 624u; ++k) {
                mf_dst[ml.proj_mt_off + static_cast<uint32_t>(k) * B_stride +
                       b] = mst2.key[k];
              }
              mf_dst[ml.proj_mt_off + 624u * B_stride + b] =
                  static_cast<uint32_t>(mst2.pos);
              mf_dst[ml.proj_mt_off + 625u * B_stride + b] =
                  static_cast<uint32_t>(mst2.has_gauss);
              uint64_t cb_bits = 0u;
              std::memcpy(&cb_bits, &mst2.cached_gauss, 8);
              mf_dst[ml.proj_mt_off + 626u * B_stride + b] =
                  static_cast<uint32_t>(cb_bits & 0xFFFFFFFFull);
              mf_dst[ml.proj_mt_off + 627u * B_stride + b] =
                  static_cast<uint32_t>(cb_bits >> 32);
            }
            for (int s_i = 0; s_i < cm.n_sensors; ++s_i) {
              const double ev = sens_eta[static_cast<size_t>(s_i)];
              for (int v_i = 0; v_i < cm.n_voi; ++v_i) {
                const uint32_t idx_sv =
                    static_cast<uint32_t>(s_i * cm.n_voi + v_i);
                write_f64_words(&mf_dst[ml.proj_eta_off +
                                        (idx_sv * B_stride + b) * 2u],
                                ev);
              }
            }
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Command-Tape Recorder
// ---------------------------------------------------------------------------

namespace detail {

struct SweepTapeRecorder {
  const CompiledNetwork &net;
  const MonitorPlan &plan;
  const SweepConfig &cfg;
  const sweep_detail::SweepPrecomputed &pre;
  const ArenaPlan &ap;
  uint32_t B_batch = 0u;
  uint32_t max_wg_x = 65535u;
  GpuPreparedBatchPlan &out;
  GpuChunkTape cur_chunk;
  bool barrier_pending = false;

  void flush_chunk() {
    if (cur_chunk.n_cmds > 0u) {
      out.chunks.push_back(std::move(cur_chunk));
      cur_chunk = GpuChunkTape{};
    }
    barrier_pending = false;
  }

  void compute_barrier() {
    if (cur_chunk.n_cmds > 0u) {
      barrier_pending = true;
    }
  }

  void emit_pid(uint32_t pid, const PushConstants &pc, uint32_t wg_x) {
    if (wg_x == 0u) return;
    if (pid >= kNumSweepPipelines) {
      throw std::runtime_error("SweepTapeRecorder: invalid pipeline id " +
                               std::to_string(pid));
    }
    if (cur_chunk.n_cmds >= kMaxCmdsPerChunk) {
      flush_chunk();
    }
    const uint32_t eff_max_wg =
        std::min<uint32_t>(max_wg_x > 0u ? max_wg_x : 65535u, 65535u);
    const uint32_t clamped_wg = std::min<uint32_t>(wg_x, eff_max_wg);
    if (clamped_wg == 0u) return;

    const uint32_t cmd_idx = cur_chunk.n_cmds;
    const uint32_t flags = barrier_pending ? kCmdBarrierBefore : 0u;
    barrier_pending = false;

    cur_chunk.cmd_meta.push_back(pid);
    cur_chunk.cmd_meta.push_back(clamped_wg);
    cur_chunk.cmd_meta.push_back(cmd_idx);
    cur_chunk.cmd_meta.push_back(flags);

    cur_chunk.pc_words.push_back(pc.idx0);
    cur_chunk.pc_words.push_back(pc.idx1);
    cur_chunk.pc_words.push_back(pc.idx2);
    cur_chunk.pc_words.push_back(pc.idx3);
    cur_chunk.pc_words.push_back(pc.u0);
    cur_chunk.pc_words.push_back(pc.u1);
    cur_chunk.pc_words.push_back(pc.f0);
    cur_chunk.pc_words.push_back(pc.f1);
    cur_chunk.pc_words.push_back(pc.u2);
    cur_chunk.pc_words.push_back(pc.u3);
    cur_chunk.pc_words.push_back(pc.pad0);
    cur_chunk.pc_words.push_back(pc.pad1);
    cur_chunk.pc_words.push_back(pc.pad2);
    cur_chunk.pc_words.push_back(pc.pad3);
    cur_chunk.pc_words.push_back(pc.pad4);
    cur_chunk.pc_words.push_back(pc.pad5);

    cur_chunk.n_cmds += 1u;
    out.used_pids_mask |= (uint64_t{1} << pid);
  }

  void dispatch_core(uint32_t core_id, const PushConstants &pc,
                     uint32_t total_threads) {
    if (total_threads == 0u) return;
    const uint32_t wg_x =
        (total_threads / 64u) + (((total_threads & 63u) != 0u) ? 1u : 0u);
    emit_pid(core_id, pc, wg_x);
  }

  void dispatch_core_workgroups(uint32_t core_id, const PushConstants &pc,
                                uint32_t num_wg) {
    emit_pid(core_id, pc, num_wg);
  }

  uint32_t subnet_pid(size_t s) const {
    const int32_t pid = sweep_model_id_to_pid(net.subnets[s].model_id);
    if (pid < 0) {
      throw std::runtime_error("SweepTapeRecorder: unsupported model_id " +
                               std::to_string(net.subnets[s].model_id));
    }
    return static_cast<uint32_t>(pid);
  }

  void dispatch_model(size_t s, uint32_t stage) {
    const CompiledSubnet &sn = net.subnets[s];
    const uint32_t nm =
        checked_mul_u32(static_cast<size_t>(sn.n_nodes),
                        static_cast<size_t>(sn.n_modes), "dispatch_model nm");
    const uint32_t total =
        checked_mul_u32(nm, B_batch, "dispatch_model total");
    PushConstants pc{};
    pc.idx0 = static_cast<uint32_t>(s);
    pc.idx1 = stage;
    const uint32_t wg_x =
        (total / 64u) + (((total & 63u) != 0u) ? 1u : 0u);
    emit_pid(subnet_pid(s), pc, wg_x);
  }

  void dispatch_model_fused(size_t s, uint32_t stage, uint32_t ring_slot0,
                            uint64_t step0, uint32_t c0_base, uint32_t c1_base,
                            bool write_mid_xi, bool noise_active) {
    const CompiledSubnet &sn = net.subnets[s];
    const uint32_t nm = checked_mul_u32(static_cast<size_t>(sn.n_nodes),
                                        static_cast<size_t>(sn.n_modes),
                                        "dispatch_model_fused nm");
    const uint32_t total =
        checked_mul_u32(nm, B_batch, "dispatch_model_fused total");
    PushConstants pc{};
    pc.idx0 = static_cast<uint32_t>(s);
    pc.idx1 = stage;
    pc.idx2 = ring_slot0;
    pc.idx3 = c1_base;
    pc.u0 = static_cast<uint32_t>(step0 & 0xFFFFFFFFull);
    pc.u1 = static_cast<uint32_t>(step0 >> 32);
    pc.u2 = c0_base;
    pc.u3 = (write_mid_xi ? 1u : 0u) | (noise_active ? 2u : 0u);
    const uint32_t wg_x =
        (total / 64u) + (((total & 63u) != 0u) ? 1u : 0u);
    emit_pid(subnet_pid(s), pc, wg_x);
  }

  void record_zero_coupling(size_t s, bool post_c) {
    const CompiledSubnet &sn = net.subnets[s];
    const uint32_t c_nm = checked_mul3_u32(
        static_cast<size_t>(sn.n_cvar), static_cast<size_t>(sn.n_nodes),
        static_cast<size_t>(sn.n_modes), "zero_coupling c_nm");
    const uint32_t tot = checked_mul_u32(c_nm, B_batch, "zero_coupling tot");
    if (tot == 0u) return;
    PushConstants pc{};
    pc.idx0 = static_cast<uint32_t>(s);
    pc.u0 = 1u;
    pc.u1 = post_c ? 1u : 0u;
    dispatch_core(2u, pc, tot);
  }

  void record_copy_coupling(size_t s, bool to_post_c) {
    const CompiledSubnet &sn = net.subnets[s];
    const uint32_t c_nm = checked_mul3_u32(
        static_cast<size_t>(sn.n_cvar), static_cast<size_t>(sn.n_nodes),
        static_cast<size_t>(sn.n_modes), "copy_coupling c_nm");
    const uint32_t tot = checked_mul_u32(c_nm, B_batch, "copy_coupling tot");
    if (tot == 0u) return;
    PushConstants pc{};
    pc.idx0 = static_cast<uint32_t>(s);
    pc.u0 = 2u;
    pc.u1 = to_post_c ? 1u : 0u;
    dispatch_core(2u, pc, tot);
  }

  void record_apply_projection(size_t pi, uint64_t t_abs_cur, bool stage2,
                               bool write_post_c) {
    const CompiledProjection &p = net.projections[pi];
    const ProjLayout &pl = ap.projs[pi];
    const size_t src_i = static_cast<size_t>(p.src_subnet);
    const size_t tgt_i = static_cast<size_t>(p.tgt_subnet);
    const CompiledSubnet &src = net.subnets[src_i];
    const CompiledSubnet &tgt = net.subnets[tgt_i];
    const SubnetLayout &src_sl = ap.subnets[src_i];
    const SubnetLayout &tgt_sl = ap.subnets[tgt_i];

    const uint32_t H_cap = src_sl.H_cap;
    const uint64_t Hm1 = static_cast<uint64_t>(H_cap - 1u);
    const uint32_t Ksrc = src.K;
    const bool mr_interp = (!stage2) && (Ksrc > 1u) && (!p.is_intra);
    const uint64_t t1 = t_abs_cur + 1u;

    uint32_t base_slot = 0u;
    float mr_alpha = 0.0f;
    if (stage2) {
      base_slot = static_cast<uint32_t>(t_abs_cur & Hm1);
    } else if (mr_interp) {
      base_slot = static_cast<uint32_t>(((t1 - 1u) / Ksrc) & Hm1);
      mr_alpha =
          static_cast<float>((t1 - 1u) % Ksrc) / static_cast<float>(Ksrc);
    } else {
      const uint64_t intra_base =
          (net.profile == ScientificProfile::MosaicLegacy && Ksrc > 1u &&
           p.is_intra)
              ? (t1 / Ksrc - 2u)
              : ((t1 - 1u) / Ksrc - 1u);
      base_slot = static_cast<uint32_t>(intra_base & Hm1);
    }

    if (stage2 && src.hist_space == SpaceKind::RoiPooled &&
        !src.hist_cvars.empty()) {
      const uint32_t hnm = checked_mul_u32(
          static_cast<size_t>(src.hist_n_nodes),
          static_cast<size_t>(src.n_modes), "apply_proj roi hnm");
      PushConstants pcr{};
      pcr.idx0 = static_cast<uint32_t>(src_i);
      pcr.idx1 = src_sl.xi_off;
      pcr.idx2 = src_sl.src_xi_roi_off;
      pcr.u0 = 1u;
      dispatch_core(
          1u, pcr,
          checked_mul3_u32(src.hist_cvars.size(), hnm, B_batch,
                           "apply_proj roi threads"));
      compute_barrier();
    }

    const bool tgt_state_is_roi =
        (p.has_pre && p.tgt_state_space == SpaceKind::RoiPooled);
    const uint32_t flags_u1 = (stage2 ? 1u : 0u) | (write_post_c ? 2u : 0u);
    const uint32_t nm_tgt = checked_mul_u32(static_cast<size_t>(tgt.n_nodes),
                                            static_cast<size_t>(tgt.n_modes),
                                            "proj nm_tgt");

    if (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic ||
        p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
      for (size_t ch = 0; ch < p.channels.size(); ++ch) {
        if (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic) {
          PushConstants p1{};
          p1.idx0 = static_cast<uint32_t>(pi);
          p1.idx1 = base_slot;
          p1.idx2 = pl.roi_c_off;
          p1.u0 = 1u;
          p1.u1 = flags_u1;
          p1.u2 = mr_interp ? 1u : 0u;
          p1.u3 = src_sl.src_xi_roi_off;
          p1.f0 = f32_bits(mr_alpha);
          p1.f1 = static_cast<uint32_t>(ch);
          dispatch_core(3u, p1,
                        checked_mul_u32(static_cast<size_t>(src.n_modes),
                                        B_batch, "presig mosaic p1"));
          compute_barrier();

          PushConstants p0 = p1;
          p0.u0 = 0u;
          dispatch_core(3u, p0,
                        checked_mul3_u32(static_cast<size_t>(p.n_csr_rows),
                                         static_cast<size_t>(tgt.n_modes),
                                         B_batch, "presig mosaic p0"));
          compute_barrier();
        } else {
          PushConstants p0{};
          p0.idx0 = static_cast<uint32_t>(pi);
          p0.idx1 = base_slot;
          p0.idx2 = pl.roi_c_off;
          p0.u0 = 0u;
          p0.u1 = flags_u1;
          p0.u2 = mr_interp ? 1u : 0u;
          p0.u3 = src_sl.src_xi_roi_off;
          p0.f0 = f32_bits(mr_alpha);
          p0.f1 = static_cast<uint32_t>(ch);
          dispatch_core(3u, p0,
                        checked_mul3_u32(static_cast<size_t>(p.n_csr_rows),
                                         static_cast<size_t>(tgt.n_modes),
                                         B_batch, "presig classic p0"));
          compute_barrier();

          if (tgt.n_cvar >= 2 && p.channels[ch].tgt_cvar == 0) {
            PushConstants p1 = p0;
            p1.u0 = 1u;
            p1.u2 = 1u;
            dispatch_core(
                3u, p1,
                checked_mul_u32(nm_tgt, B_batch, "presig classic p1"));
            compute_barrier();
          }
        }
      }
      if (pl.csr_row_is_roi) {
        for (size_t ch = 0; ch < p.channels.size(); ++ch) {
          PushConstants p3{};
          p3.idx0 = static_cast<uint32_t>(pi);
          p3.idx2 = pl.roi_c_off;
          p3.u0 = 3u;
          p3.u1 = flags_u1;
          p3.f1 = static_cast<uint32_t>(ch);
          dispatch_core(2u, p3,
                        checked_mul_u32(nm_tgt, B_batch, "presig roi expand"));
          compute_barrier();
        }
      }
      return;
    }

    for (size_t ch = 0; ch < p.channels.size(); ++ch) {
      if (tgt_state_is_roi) {
        const uint32_t rm =
            checked_mul_u32(static_cast<size_t>(tgt.n_rois),
                            static_cast<size_t>(tgt.n_modes), "proj tgt roi_rm");
        PushConstants pcr{};
        pcr.idx0 = static_cast<uint32_t>(tgt_i);
        pcr.idx1 = stage2 ? tgt_sl.xi_off : tgt_sl.x_off;
        pcr.idx2 = tgt_sl.tgt_x_roi_off;
        pcr.u0 = 0u;
        pcr.u1 =
            static_cast<uint32_t>(std::max(0, p.channels[ch].tgt_state_cvar));
        dispatch_core(1u, pcr,
                      checked_mul_u32(rm, B_batch, "proj tgt roi pool"));
        compute_barrier();
      }

      PushConstants pc{};
      pc.idx0 = static_cast<uint32_t>(pi);
      pc.idx1 = base_slot;
      pc.idx2 = pl.roi_c_off;
      pc.idx3 = tgt_sl.tgt_x_roi_off;
      pc.u0 = 0u;
      pc.u1 = flags_u1;
      pc.u2 = mr_interp ? 1u : 0u;
      pc.u3 = src_sl.src_xi_roi_off;
      pc.f0 = f32_bits(mr_alpha);
      pc.f1 = static_cast<uint32_t>(ch);
      dispatch_core(2u, pc,
                    checked_mul3_u32(static_cast<size_t>(p.n_csr_rows),
                                     static_cast<size_t>(tgt.n_modes), B_batch,
                                     "proj csr channel"));
      compute_barrier();

      if (pl.csr_row_is_roi) {
        PushConstants p3{};
        p3.idx0 = static_cast<uint32_t>(pi);
        p3.idx2 = pl.roi_c_off;
        p3.u0 = 3u;
        p3.u1 = flags_u1;
        p3.f1 = static_cast<uint32_t>(ch);
        dispatch_core(2u, p3,
                      checked_mul_u32(nm_tgt, B_batch, "proj roi expand"));
        compute_barrier();
      }
    }
  }

  void record_coupling_stimuli(size_t s, uint64_t t_abs_cur,
                               uint64_t stim_step_cur) {
    const CompiledSubnet &sn = net.subnets[s];
    const SubnetLayout &sl = ap.subnets[s];
    const uint32_t nm =
        checked_mul_u32(static_cast<size_t>(sn.n_nodes),
                        static_cast<size_t>(sn.n_modes), "c_stim nm");
    const uint32_t threads = checked_mul_u32(nm, B_batch, "c_stim threads");
    for (size_t st_i = 0; st_i < sn.stimuli.size(); ++st_i) {
      const CompiledStim &st = sn.stimuli[st_i];
      if (st.target != StimTarget::CouplingSlot || st.target_indices.empty()) {
        continue;
      }
      const uint64_t idx =
          (st.continuous_time ? t_abs_cur : stim_step_cur) + 1u;
      PushConstants pc{};
      pc.idx0 = sl.stim_start_idx + static_cast<uint32_t>(st_i);
      pc.u0 = static_cast<uint32_t>(idx & 0xFFFFFFFFull);
      pc.u1 = static_cast<uint32_t>(idx >> 32);
      dispatch_core(5u, pc, threads);
      compute_barrier();
    }
  }

  void record_apply_projections_fast(uint64_t t_abs_cur, bool two_step) {
    if (net.projections.empty()) return;
    std::vector<std::vector<uint8_t>> wrote_since_barrier(net.subnets.size());
    for (size_t s = 0; s < net.subnets.size(); ++s) {
      wrote_since_barrier[s].assign(
          static_cast<size_t>(std::max(0, net.subnets[s].n_cvar)), 0u);
    }
    bool pending = false;

    for (size_t pi = 0; pi < net.projections.size(); ++pi) {
      const CompiledProjection &p = net.projections[pi];
      const ProjLayout &pl = ap.projs[pi];
      const size_t src_i = static_cast<size_t>(p.src_subnet);
      const size_t tgt_i = static_cast<size_t>(p.tgt_subnet);
      const CompiledSubnet &src = net.subnets[src_i];
      const CompiledSubnet &tgt = net.subnets[tgt_i];
      const SubnetLayout &src_sl = ap.subnets[src_i];
      const SubnetLayout &tgt_sl = ap.subnets[tgt_i];
      const uint32_t H_cap = src_sl.H_cap;
      const uint64_t Hm1 = static_cast<uint64_t>(H_cap - 1u);
      const uint32_t Ksrc = src.K;
      const uint64_t t1 = t_abs_cur + 1u;
      const bool mr_interp = (!two_step) && (Ksrc > 1u) && (!p.is_intra);

      uint32_t base_slot = 0u;
      float mr_alpha = 0.0f;
      if (mr_interp) {
        base_slot = static_cast<uint32_t>(((t1 - 1u) / Ksrc) & Hm1);
        mr_alpha =
            static_cast<float>((t1 - 1u) % Ksrc) / static_cast<float>(Ksrc);
      } else {
        const uint64_t intra_base =
            (net.profile == ScientificProfile::MosaicLegacy && Ksrc > 1u &&
             p.is_intra)
                ? (t1 / Ksrc - 2u)
                : ((t1 - 1u) / Ksrc - 1u);
        base_slot = static_cast<uint32_t>(intra_base & Hm1);
      }

      const bool tgt_state_is_roi =
          (!two_step && p.has_pre && p.tgt_state_space == SpaceKind::RoiPooled);
      for (size_t ch = 0; ch < p.channels.size(); ++ch) {
        const size_t tcv = static_cast<size_t>(p.channels[ch].tgt_cvar);
        if (tgt_state_is_roi || wrote_since_barrier[tgt_i][tcv] != 0u) {
          if (pending) {
            compute_barrier();
            for (auto &vec : wrote_since_barrier) {
              std::fill(vec.begin(), vec.end(), 0u);
            }
            pending = false;
          }
        }
        if (tgt_state_is_roi) {
          const uint32_t rm =
              checked_mul_u32(static_cast<size_t>(tgt.n_rois),
                              static_cast<size_t>(tgt.n_modes),
                              "proj_fast tgt roi_rm");
          PushConstants pcr{};
          pcr.idx0 = static_cast<uint32_t>(tgt_i);
          pcr.idx1 = tgt_sl.x_off;
          pcr.idx2 = tgt_sl.tgt_x_roi_off;
          pcr.u0 = 0u;
          pcr.u1 = static_cast<uint32_t>(
              std::max(0, p.channels[ch].tgt_state_cvar));
          dispatch_core(1u, pcr,
                        checked_mul_u32(rm, B_batch, "proj_fast tgt roi pool"));
          compute_barrier();
        }

        const bool first_touch =
            (pi < ap.proj_ch_first_touch.size() &&
             ch < ap.proj_ch_first_touch[pi].size() &&
             ap.proj_ch_first_touch[pi][ch] != 0u);
        PushConstants pc{};
        pc.idx0 = static_cast<uint32_t>(pi);
        pc.idx1 = base_slot;
        pc.idx2 = two_step ? tgt_sl.c2_off : pl.roi_c_off;
        pc.idx3 = tgt_sl.tgt_x_roi_off;
        pc.u0 = two_step ? 4u : 0u;
        pc.u1 = first_touch ? 4u : 0u;
        pc.u2 = mr_interp ? 1u : 0u;
        pc.u3 = src_sl.src_xi_roi_off;
        pc.f0 = f32_bits(mr_alpha);
        pc.f1 = static_cast<uint32_t>(ch);
        dispatch_core(2u, pc,
                      checked_mul3_u32(static_cast<size_t>(p.n_csr_rows),
                                       static_cast<size_t>(tgt.n_modes),
                                       B_batch, "proj_fast csr channel"));
        wrote_since_barrier[tgt_i][tcv] = 1u;
        pending = true;
      }
    }
    if (pending) compute_barrier();
  }

  void record_zero_sd_stim(size_t s, bool emit_barrier = true) {
    const CompiledSubnet &sn = net.subnets[s];
    const SubnetLayout &sl = ap.subnets[s];
    if (!sl.has_sd_stim) return;
    const uint32_t nm =
        checked_mul_u32(static_cast<size_t>(sn.n_nodes),
                        static_cast<size_t>(sn.n_modes), "zero_sd nm");
    PushConstants pz{};
    pz.idx0 = static_cast<uint32_t>(s);
    pz.u0 = 11u;
    dispatch_core(7u, pz,
                  checked_mul3_u32(static_cast<size_t>(sn.n_svar), nm, B_batch,
                                   "zero_sd threads"));
    if (emit_barrier) compute_barrier();
  }

  bool record_apply_sd_stimuli(size_t s, uint64_t sub_step,
                               uint64_t stim_step_cur,
                               bool emit_final_barrier = true) {
    const CompiledSubnet &sn = net.subnets[s];
    const SubnetLayout &sl = ap.subnets[s];
    if (!sl.has_sd_stim) return false;
    const uint32_t nm =
        checked_mul_u32(static_cast<size_t>(sn.n_nodes),
                        static_cast<size_t>(sn.n_modes), "sd_stim nm");
    const uint32_t threads = checked_mul_u32(nm, B_batch, "sd_stim threads");
    bool any_sd = false;
    for (size_t st_i = 0; st_i < sn.stimuli.size(); ++st_i) {
      const CompiledStim &st = sn.stimuli[st_i];
      if (st.target != StimTarget::StateDerivative ||
          st.target_indices.empty()) {
        continue;
      }
      if (any_sd) {
        compute_barrier();
      }
      any_sd = true;
      const uint64_t idx = st.continuous_time ? sub_step : stim_step_cur;
      PushConstants pc{};
      pc.idx0 = sl.stim_start_idx + static_cast<uint32_t>(st_i);
      pc.u0 = static_cast<uint32_t>(idx & 0xFFFFFFFFull);
      pc.u1 = static_cast<uint32_t>(idx >> 32);
      dispatch_core(5u, pc, threads);
    }
    if (any_sd && emit_final_barrier) {
      compute_barrier();
    }
    return any_sd;
  }

  bool record_state_deriv_stimuli(size_t s, uint64_t sub_step,
                                  uint64_t stim_step_cur) {
    if (!ap.subnets[s].has_sd_stim) return false;
    record_zero_sd_stim(s, /*emit_barrier=*/true);
    return record_apply_sd_stimuli(s, sub_step, stim_step_cur,
                                   /*emit_final_barrier=*/true);
  }

  void record_local_coupling(size_t s, bool read_xi,
                             bool emit_barrier = true) {
    const CompiledSubnet &sn = net.subnets[s];
    if (!sn.has_local_coupling) return;
    const size_t n_ch = std::max(sn.lc_sources.size(),
                                 static_cast<size_t>(sn.n_lc_channels));
    const uint32_t nm =
        checked_mul_u32(static_cast<size_t>(sn.n_nodes),
                        static_cast<size_t>(sn.n_modes), "local_coupling nm");
    const uint32_t tot =
        checked_mul3_u32(n_ch, nm, B_batch, "local_coupling tot");
    if (tot == 0u) return;
    PushConstants pc{};
    pc.idx0 = static_cast<uint32_t>(s);
    pc.u0 = read_xi ? 1u : 0u;
    dispatch_core(4u, pc, tot);
    if (emit_barrier) compute_barrier();
  }

  void record_noise(size_t s, uint64_t step_ctr, uint32_t op,
                    bool emit_barrier = true) {
    const CompiledSubnet &sn = net.subnets[s];
    const SubnetLayout &sl = ap.subnets[s];
    if (!sl.noise_active) return;
    const uint32_t nm =
        checked_mul_u32(static_cast<size_t>(sn.n_nodes),
                        static_cast<size_t>(sn.n_modes), "noise nm");
    PushConstants pc{};
    pc.idx0 = static_cast<uint32_t>(s);
    pc.idx1 = static_cast<uint32_t>(step_ctr & 0xFFFFFFFFull);
    pc.idx2 = static_cast<uint32_t>(step_ctr >> 32);
    pc.u0 = op;
    pc.u1 = 0u;
    pc.u2 = sl.nsig_w_off;
    pc.u3 = sl.noise_scale_off;
    const uint32_t n_threads =
        (sl.eff_rng_kind == RngKind::NumPyMT19937)
            ? B_batch
            : checked_mul3_u32(static_cast<size_t>(sn.n_svar), nm, B_batch,
                               "noise threads");
    dispatch_core(6u, pc, n_threads);
    if (emit_barrier) compute_barrier();
  }

  void record_integrate_op(size_t s, uint32_t op, bool use_noise, bool use_sd,
                           bool emit_barrier = true) {
    const CompiledSubnet &sn = net.subnets[s];
    const uint32_t nm =
        checked_mul_u32(static_cast<size_t>(sn.n_nodes),
                        static_cast<size_t>(sn.n_modes), "integrate nm");
    const uint32_t tot = checked_mul3_u32(static_cast<size_t>(sn.n_svar), nm,
                                          B_batch, "integrate tot");
    PushConstants pc{};
    pc.idx0 = static_cast<uint32_t>(s);
    pc.u0 = op;
    pc.u1 = use_noise ? 1u : 0u;
    pc.u2 = use_sd ? 1u : 0u;
    dispatch_core(7u, pc, tot);
    if (emit_barrier) compute_barrier();
  }

  void record_push_ring(size_t s, uint32_t slot) {
    const CompiledSubnet &sn = net.subnets[s];
    const SubnetLayout &sl = ap.subnets[s];
    if (sn.hist_cvars.empty()) return;
    const uint32_t hnm =
        checked_mul_u32(static_cast<size_t>(sn.hist_n_nodes),
                        static_cast<size_t>(sn.n_modes), "push_ring hnm");
    const uint32_t threads = checked_mul3_u32(sn.hist_cvars.size(), hnm,
                                              B_batch, "push_ring threads");
    if (sn.hist_space == SpaceKind::RoiPooled) {
      PushConstants pcr{};
      pcr.idx0 = static_cast<uint32_t>(s);
      pcr.idx1 = sl.x_off;
      pcr.idx2 = sl.roi_hist_tmp_off;
      pcr.u0 = 1u;
      dispatch_core(1u, pcr, threads);
      compute_barrier();
    }
    PushConstants pc{};
    pc.idx0 = static_cast<uint32_t>(s);
    pc.idx1 = slot;
    pc.idx2 = sl.roi_hist_tmp_off;
    pc.u0 = 1u;
    pc.u1 = 0u;
    dispatch_core(0u, pc, threads);
    compute_barrier();
  }

  void record_step_once_per_step(uint64_t t_abs_cur, uint64_t stim_step_cur,
                                 std::vector<uint64_t> &subnet_steps) {
    const size_t n_sn = net.subnets.size();
    for (size_t s = 0; s < n_sn; ++s) {
      record_zero_coupling(s, false);
    }
    if (n_sn > 0u) compute_barrier();
    for (size_t pi = 0; pi < net.projections.size(); ++pi) {
      record_apply_projection(pi, t_abs_cur, false, false);
    }
    const uint64_t t1 = t_abs_cur + 1u;
    for (size_t s = 0; s < n_sn; ++s) {
      record_coupling_stimuli(s, t_abs_cur, stim_step_cur);
      if (pre.has_pre_step_afferent_mon) {
        record_copy_coupling(s, false);
        compute_barrier();
      }
      const CompiledSubnet &sn = net.subnets[s];
      const SubnetLayout &sl = ap.subnets[s];
      if ((t1 % static_cast<uint64_t>(sn.K)) == 0u) {
        const uint64_t sub_local = t1 / static_cast<uint64_t>(sn.K);
        const bool has_sd = record_state_deriv_stimuli(s, subnet_steps[s],
                                                       stim_step_cur);
        if (sl.noise_active) {
          record_noise(s, sub_local, 0u);
        }
        switch (sn.integrator) {
          case IntegratorKind::Euler:
          case IntegratorKind::EulerStochastic: {
            record_local_coupling(s, false);
            dispatch_model(s, 0u);
            compute_barrier();
            record_integrate_op(s, 0u, sl.noise_active, has_sd);
            break;
          }
          case IntegratorKind::Identity:
          case IntegratorKind::IdentityStochastic: {
            record_local_coupling(s, false);
            dispatch_model(s, 0u);
            compute_barrier();
            record_integrate_op(s, 1u, sl.noise_active, has_sd);
            break;
          }
          case IntegratorKind::Heun:
          case IntegratorKind::HeunStochastic: {
            record_local_coupling(s, false);
            dispatch_model(s, 0u);
            compute_barrier();
            record_integrate_op(s, 2u, sl.noise_active, has_sd);
            record_local_coupling(s, true);
            dispatch_model(s, 1u);
            compute_barrier();
            record_integrate_op(s, 3u, sl.noise_active, has_sd);
            break;
          }
          case IntegratorKind::RK4: {
            record_local_coupling(s, false);
            dispatch_model(s, 0u);
            compute_barrier();
            record_integrate_op(s, 4u, false, false);

            record_local_coupling(s, true);
            dispatch_model(s, 2u);
            compute_barrier();
            record_integrate_op(s, 5u, false, false);

            record_local_coupling(s, true);
            dispatch_model(s, 3u);
            compute_barrier();
            record_integrate_op(s, 6u, false, false);

            record_local_coupling(s, true);
            dispatch_model(s, 4u);
            compute_barrier();
            record_integrate_op(s, 7u, false, has_sd);
            break;
          }
        }
        ++subnet_steps[s];
        const uint32_t slot =
            static_cast<uint32_t>((subnet_steps[s] - 1u) & (sl.H_cap - 1u));
        record_push_ring(s, slot);
      } else if (net.profile == ScientificProfile::MosaicLegacy &&
                 sn.K > 1u && sl.noise_active &&
                 sl.eff_rng_kind == RngKind::NumPyMT19937) {
        record_noise(s, 0u, 2u);
      }
    }
  }

  void record_step_per_stage(uint64_t t_abs_cur, uint64_t stim_step_cur,
                             std::vector<uint64_t> &subnet_steps) {
    const size_t n_sn = net.subnets.size();
    const uint64_t t1 = t_abs_cur + 1u;
    std::vector<uint8_t> has_sd(n_sn, 0u);

    // Stage 1: zero coupling -> projections -> grouped stimuli/noise/lc -> model -> integrate
    for (size_t s = 0; s < n_sn; ++s) {
      record_zero_coupling(s, false);
    }
    if (n_sn > 0u) compute_barrier();
    for (size_t pi = 0; pi < net.projections.size(); ++pi) {
      record_apply_projection(pi, t_abs_cur, false, false);
    }

    bool need_p1a_barrier = false;
    for (size_t s = 0; s < n_sn; ++s) {
      record_coupling_stimuli(s, t_abs_cur, stim_step_cur);
      const CompiledSubnet &sn = net.subnets[s];
      const SubnetLayout &sl = ap.subnets[s];
      if (sl.has_sd_stim) {
        record_zero_sd_stim(s, /*emit_barrier=*/false);
        need_p1a_barrier = true;
      }
      if (sl.noise_active) {
        record_noise(s, t1, 0u, /*emit_barrier=*/false);
        need_p1a_barrier = true;
      }
      if (sn.has_local_coupling) {
        record_local_coupling(s, false, /*emit_barrier=*/false);
        need_p1a_barrier = true;
      }
    }
    if (need_p1a_barrier) compute_barrier();

    for (size_t s = 0; s < n_sn; ++s) {
      if (pre.has_pre_step_afferent_mon) {
        record_copy_coupling(s, false);
      }
      if (ap.subnets[s].has_sd_stim) {
        has_sd[s] =
            record_apply_sd_stimuli(s, subnet_steps[s], stim_step_cur,
                                    /*emit_final_barrier=*/false)
                ? 1u
                : 0u;
      }
      dispatch_model(s, 0u);
    }
    if (n_sn > 0u) compute_barrier();

    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net.subnets[s];
      const SubnetLayout &sl = ap.subnets[s];
      const uint32_t op1 =
          (sn.integrator == IntegratorKind::Identity ||
           sn.integrator == IntegratorKind::IdentityStochastic)
              ? 10u
              : 2u;
      record_integrate_op(s, op1, sl.noise_active, has_sd[s] != 0u,
                          /*emit_barrier=*/false);
    }
    if (n_sn > 0u) compute_barrier();

    // Stage 2: zero coupling -> projections -> grouped lc/c_stim -> Heun model -> integrate -> ring
    for (size_t s = 0; s < n_sn; ++s) {
      record_zero_coupling(s, false);
    }
    if (n_sn > 0u) compute_barrier();
    for (size_t pi = 0; pi < net.projections.size(); ++pi) {
      record_apply_projection(pi, t_abs_cur, true, false);
    }

    bool need_p2a_barrier = false;
    for (size_t s = 0; s < n_sn; ++s) {
      record_coupling_stimuli(s, t_abs_cur, stim_step_cur);
      const CompiledSubnet &sn = net.subnets[s];
      if ((sn.integrator == IntegratorKind::Heun ||
           sn.integrator == IntegratorKind::HeunStochastic) &&
          sn.has_local_coupling) {
        record_local_coupling(s, true, /*emit_barrier=*/false);
        need_p2a_barrier = true;
      }
    }
    if (need_p2a_barrier) compute_barrier();

    bool any_heun_model = false;
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net.subnets[s];
      if (sn.integrator == IntegratorKind::Heun ||
          sn.integrator == IntegratorKind::HeunStochastic) {
        dispatch_model(s, 1u);
        any_heun_model = true;
      }
    }
    if (any_heun_model) compute_barrier();

    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net.subnets[s];
      const SubnetLayout &sl = ap.subnets[s];
      if (sn.integrator == IntegratorKind::Heun ||
          sn.integrator == IntegratorKind::HeunStochastic) {
        record_integrate_op(s, 3u, sl.noise_active, has_sd[s] != 0u,
                            /*emit_barrier=*/false);
      } else {
        record_integrate_op(s, 9u, false, false, /*emit_barrier=*/false);
      }
    }
    if (n_sn > 0u) compute_barrier();

    bool need_roi_pool_bar = false;
    for (size_t s = 0; s < n_sn; ++s) {
      ++subnet_steps[s];
      const CompiledSubnet &sn = net.subnets[s];
      const SubnetLayout &sl = ap.subnets[s];
      if (!sn.hist_cvars.empty() && sn.hist_space == SpaceKind::RoiPooled) {
        const uint32_t hnm =
            checked_mul_u32(static_cast<size_t>(sn.hist_n_nodes),
                            static_cast<size_t>(sn.n_modes), "push_ring roi hnm");
        const uint32_t threads = checked_mul3_u32(
            sn.hist_cvars.size(), hnm, B_batch, "push_ring roi threads");
        PushConstants pcr{};
        pcr.idx0 = static_cast<uint32_t>(s);
        pcr.idx1 = sl.x_off;
        pcr.idx2 = sl.roi_hist_tmp_off;
        pcr.u0 = 1u;
        dispatch_core(1u, pcr, threads);
        need_roi_pool_bar = true;
      }
    }
    if (need_roi_pool_bar) compute_barrier();

    bool need_ring_push_bar = false;
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net.subnets[s];
      const SubnetLayout &sl = ap.subnets[s];
      if (!sn.hist_cvars.empty()) {
        const uint32_t hnm =
            checked_mul_u32(static_cast<size_t>(sn.hist_n_nodes),
                            static_cast<size_t>(sn.n_modes), "push_ring hnm");
        const uint32_t threads = checked_mul3_u32(
            sn.hist_cvars.size(), hnm, B_batch, "push_ring threads");
        const uint32_t slot =
            static_cast<uint32_t>((subnet_steps[s] - 1u) & (sl.H_cap - 1u));
        PushConstants pc{};
        pc.idx0 = static_cast<uint32_t>(s);
        pc.idx1 = slot;
        pc.idx2 = sl.roi_hist_tmp_off;
        pc.u0 = 1u;
        pc.u1 = 0u;
        dispatch_core(0u, pc, threads);
        need_ring_push_bar = true;
      }
    }
    if (need_ring_push_bar) compute_barrier();
  }

  void record_feat_online_if_in_window(size_t mi, int e_idx) {
    if (pre.unique_feature_names.empty()) return;
    for (size_t slot : pre.mon_to_feat_slots[mi]) {
      const FeatSlotLayout &fsl = ap.fslots[slot];
      if (e_idx < fsl.w_start || e_idx >= fsl.w_end) continue;
      if (fsl.n_series == 0u || fsl.w_len == 0u) continue;
      PushConstants pc{};
      pc.idx0 = static_cast<uint32_t>(slot);
      pc.u0 = static_cast<uint32_t>(e_idx - fsl.w_start);
      dispatch_core(13u, pc,
                    checked_mul_u32(fsl.n_series, B_batch, "feat_online tot"));
      compute_barrier();
    }
  }

  enum class TwoStepMonMode { ModeA_SkipMid, ModeB_WinAvg2Step, ModeC_Split };

  TwoStepMonMode classify_2step_monitors(
      uint64_t t_abs_cur, const std::vector<uint64_t> &m_steps,
      const std::vector<int> &accum_cnt) const {
    if (plan.monitors.empty()) return TwoStepMonMode::ModeA_SkipMid;
    const uint64_t t1 = t_abs_cur + 1u;
    bool has_winavg_2step = false;
    for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan.monitors[mi];
      const MonLayout &ml = ap.mons[mi];
      if (cm.cadence_K > 1u &&
          (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
        continue;
      }
      if (ml.is_point) {
        const uint64_t next_ms = m_steps[mi] + 1u;
        if (cm.istep > 1 &&
            (next_ms % static_cast<uint64_t>(cm.istep)) != 0u) {
          continue;
        }
        return TwoStepMonMode::ModeC_Split;
      }
      if (ml.is_window_avg && cm.sample_mode == SampleMode::WindowAverage &&
          cm.cadence_K == 1u &&
          (accum_cnt[mi] + 1) < std::max(1, cm.istep)) {
        has_winavg_2step = true;
        continue;
      }
      return TwoStepMonMode::ModeC_Split;
    }
    return has_winavg_2step ? TwoStepMonMode::ModeB_WinAvg2Step
                            : TwoStepMonMode::ModeA_SkipMid;
  }

  void advance_skipped_point_mons(uint64_t t1,
                                  std::vector<uint64_t> &m_steps) const {
    for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
      if (!ap.mons[mi].is_point) continue;
      const CompiledMonitor &cm = plan.monitors[mi];
      if (cm.cadence_K > 1u &&
          (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
        continue;
      }
      m_steps[mi] += 1u;
    }
  }

  void record_single_monitor_tick(size_t mi, std::vector<uint64_t> &m_steps,
                                  std::vector<int> &accum_cnt,
                                  std::vector<int> &bw_drive_cnt,
                                  std::vector<int> &bw_endpoints,
                                  std::vector<uint64_t> &proj_philox_step,
                                  std::vector<int> &emit_cursor) {
    const CompiledMonitor &cm = plan.monitors[mi];
    const MonLayout &ml = ap.mons[mi];
    if (ml.is_point) {
      ++m_steps[mi];
      if (cm.istep <= 1 ||
          (m_steps[mi] % static_cast<uint64_t>(cm.istep)) == 0u) {
        const int e_idx = emit_cursor[mi];
        PushConstants pc{};
        pc.idx0 = static_cast<uint32_t>(mi);
        pc.idx1 = static_cast<uint32_t>(e_idx);
        dispatch_core(8u, pc,
                      checked_mul_u32(ml.n_elem, B_batch, "mon_point tot"));
        compute_barrier();
        record_feat_online_if_in_window(mi, e_idx);
        emit_cursor[mi] += 1;
      }
    } else if (ml.is_window_avg) {
      ++m_steps[mi];
      accum_cnt[mi] += 1;
      if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
        const uint32_t slot = static_cast<uint32_t>(
            (m_steps[mi] - 1u) % static_cast<uint64_t>(std::max(1, cm.istep)));
        const bool ready =
            (m_steps[mi] % static_cast<uint64_t>(std::max(1, cm.istep))) == 0u;
        PushConstants pc{};
        pc.idx0 = static_cast<uint32_t>(mi);
        pc.idx1 = static_cast<uint32_t>(emit_cursor[mi]);
        pc.u0 = ready ? 1u : 0u;
        pc.u1 = slot;
        dispatch_core(9u, pc,
                      checked_mul_u32(ml.n_elem, B_batch, "mon_win_avg tot"));
        compute_barrier();
        if (ready) {
          record_feat_online_if_in_window(mi, emit_cursor[mi]);
          emit_cursor[mi] += 1;
        }
      } else {
        const bool ready = (accum_cnt[mi] == std::max(1, cm.istep));
        PushConstants pc{};
        pc.idx0 = static_cast<uint32_t>(mi);
        pc.idx1 = static_cast<uint32_t>(emit_cursor[mi]);
        pc.u0 = ready ? 1u : 0u;
        dispatch_core(9u, pc,
                      checked_mul_u32(ml.n_elem, B_batch, "mon_win_avg tot"));
        compute_barrier();
        if (ready) {
          accum_cnt[mi] = 0;
          record_feat_online_if_in_window(mi, emit_cursor[mi]);
          emit_cursor[mi] += 1;
        }
      }
    } else if (ml.is_bold) {
      const int ii = std::max(1, cm.interim_istep);
      const int S = std::max(1, static_cast<int>(cm.hrf_kernel.size()));
      const uint32_t slot_i = static_cast<uint32_t>(accum_cnt[mi] % ii);
      accum_cnt[mi] += 1;
      ++m_steps[mi];
      const bool push_hrf = (accum_cnt[mi] >= ii);
      if (push_hrf) accum_cnt[mi] = 0;
      const int srow =
          static_cast<int>((m_steps[mi] / static_cast<uint64_t>(ii)) %
                           static_cast<uint64_t>(S)) -
          1;
      const uint32_t srow_mod =
          static_cast<uint32_t>((srow < 0) ? (srow + S) : srow);
      const bool emit_ready =
          (m_steps[mi] % static_cast<uint64_t>(std::max(1, cm.istep))) == 0u;

      PushConstants p0{};
      p0.idx0 = static_cast<uint32_t>(mi);
      p0.idx2 = srow_mod;
      p0.u0 = 0u;
      p0.u1 = push_hrf ? 1u : 0u;
      p0.u2 = slot_i;
      const uint32_t bold_src_tot =
          checked_mul_u32(ml.src_elems, B_batch, "mon_bold src");
      const uint32_t bold_out_tot =
          checked_mul_u32(ml.n_elem, B_batch, "mon_bold out");
      dispatch_core(10u, p0, bold_src_tot);
      compute_barrier();

      if (emit_ready) {
        const int e_idx = emit_cursor[mi];
        if (cm.kind == MonitorKind::Bold) {
          PushConstants p1{};
          p1.idx0 = static_cast<uint32_t>(mi);
          p1.idx1 = static_cast<uint32_t>(e_idx);
          p1.idx2 = srow_mod;
          p1.u0 = 1u;
          dispatch_core(10u, p1, bold_src_tot);
          compute_barrier();
        } else {
          PushConstants p2{};
          p2.idx0 = static_cast<uint32_t>(mi);
          p2.idx1 = static_cast<uint32_t>(e_idx);
          p2.idx2 = srow_mod;
          p2.u0 = 2u;
          dispatch_core(10u, p2, bold_src_tot);
          compute_barrier();

          PushConstants p3{};
          p3.idx0 = static_cast<uint32_t>(mi);
          p3.idx1 = static_cast<uint32_t>(e_idx);
          p3.u0 = 3u;
          dispatch_core(10u, p3, bold_out_tot);
          compute_barrier();
        }
        record_feat_online_if_in_window(mi, e_idx);
        emit_cursor[mi] += 1;
      }
    } else if (ml.is_bw) {
      const uint32_t total_bw = checked_mul_u32(
          static_cast<size_t>(std::max(0, cm.n_space)), B_batch, "mon_bw tot");
      PushConstants p0{};
      p0.idx0 = static_cast<uint32_t>(mi);
      p0.u0 = 0u;
      dispatch_core(11u, p0, total_bw);
      compute_barrier();

      bw_drive_cnt[mi] += 1;
      if (bw_drive_cnt[mi] >= std::max(1, cm.bw_drive_steps)) {
        bw_drive_cnt[mi] = 0;
        PushConstants p1{};
        p1.idx0 = static_cast<uint32_t>(mi);
        p1.u0 = 1u;
        dispatch_core(11u, p1, total_bw);
        compute_barrier();

        bw_endpoints[mi] += 2;
        if (bw_endpoints[mi] >= std::max(1, cm.bw_bold_steps) * 2) {
          bw_endpoints[mi] = 0;
          const int e_idx = emit_cursor[mi];
          PushConstants p2{};
          p2.idx0 = static_cast<uint32_t>(mi);
          p2.idx1 = static_cast<uint32_t>(e_idx);
          p2.u0 = 2u;
          dispatch_core(11u, p2, total_bw);
          compute_barrier();
          record_feat_online_if_in_window(mi, e_idx);
          emit_cursor[mi] += 1;
        }
      }
    } else if (ml.is_proj) {
      const uint32_t n_vs = checked_mul_u32(
          static_cast<size_t>(std::max(0, cm.n_voi)),
          static_cast<size_t>(std::max(0, cm.n_sensors)), "mon_proj n_vs");
      const uint32_t proj_tot = checked_mul_u32(n_vs, B_batch, "mon_proj tot");
      PushConstants p0{};
      p0.idx0 = static_cast<uint32_t>(mi);
      p0.u0 = 0u;
      dispatch_core(12u, p0, proj_tot);
      compute_barrier();

      ++m_steps[mi];
      accum_cnt[mi] += 1;
      const bool ready =
          (cm.sample_mode == SampleMode::ClassicZeroInitWindow)
              ? ((m_steps[mi] % static_cast<uint64_t>(std::max(1, cm.istep))) ==
                 0u)
              : (accum_cnt[mi] == std::max(1, cm.istep));
      if (ready) {
        accum_cnt[mi] = 0;
        const int e_idx = emit_cursor[mi];
        PushConstants p1{};
        p1.idx0 = static_cast<uint32_t>(mi);
        p1.u0 = 1u;
        dispatch_core(12u, p1, proj_tot);
        compute_barrier();

        if (cm.obsnoise.kind != NoiseKind::None &&
            ml.eff_obs_rng != RngKind::None && n_vs > 0u) {
          PushConstants p3{};
          p3.idx0 = static_cast<uint32_t>(mi);
          p3.idx2 =
              static_cast<uint32_t>(proj_philox_step[mi] & 0xFFFFFFFFull);
          p3.idx3 = static_cast<uint32_t>(proj_philox_step[mi] >> 32);
          p3.u0 = 3u;
          p3.u2 = ml.proj_obs_scale_off;
          const uint32_t obs_threads =
              (ml.eff_obs_rng == RngKind::NumPyMT19937) ? B_batch : proj_tot;
          dispatch_core(12u, p3, obs_threads);
          compute_barrier();
          if (ml.eff_obs_rng == RngKind::Philox4x32) {
            proj_philox_step[mi] += 1u;
          }
        }

        PushConstants p2{};
        p2.idx0 = static_cast<uint32_t>(mi);
        p2.idx1 = static_cast<uint32_t>(e_idx);
        p2.u0 = 2u;
        dispatch_core(12u, p2, proj_tot);
        compute_barrier();
        record_feat_online_if_in_window(mi, e_idx);
        emit_cursor[mi] += 1;
      }
    }
  }

  void record_step_monitors_mode_b(uint64_t t_abs_cur,
                                   std::vector<uint64_t> &m_steps,
                                   std::vector<int> &accum_cnt,
                                   std::vector<int> &bw_drive_cnt,
                                   std::vector<int> &bw_endpoints,
                                   std::vector<uint64_t> &proj_philox_step,
                                   std::vector<int> &emit_cursor) {
    const uint64_t t1_next = t_abs_cur + 2u;
    for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan.monitors[mi];
      const MonLayout &ml = ap.mons[mi];
      if (ml.is_window_avg && cm.sample_mode == SampleMode::WindowAverage &&
          cm.cadence_K == 1u) {
        m_steps[mi] += 2u;
        accum_cnt[mi] += 2;
        const bool ready = (accum_cnt[mi] == std::max(1, cm.istep));
        PushConstants pc{};
        pc.idx0 = static_cast<uint32_t>(mi);
        pc.idx1 = static_cast<uint32_t>(emit_cursor[mi]);
        pc.u0 = ready ? 1u : 0u;
        pc.u2 = 1u;
        dispatch_core(9u, pc,
                      checked_mul_u32(ml.n_elem, B_batch, "mode_b win_avg"));
        compute_barrier();
        if (ready) {
          accum_cnt[mi] = 0;
          record_feat_online_if_in_window(mi, emit_cursor[mi]);
          emit_cursor[mi] += 1;
        }
        continue;
      }
      if (cm.cadence_K > 1u &&
          (t1_next % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
        continue;
      }
      record_single_monitor_tick(mi, m_steps, accum_cnt, bw_drive_cnt,
                                 bw_endpoints, proj_philox_step, emit_cursor);
    }
  }

  void record_step_monitors(uint64_t t_abs_cur, std::vector<uint64_t> &m_steps,
                            std::vector<int> &accum_cnt,
                            std::vector<int> &bw_drive_cnt,
                            std::vector<int> &bw_endpoints,
                            std::vector<uint64_t> &proj_philox_step,
                            std::vector<int> &emit_cursor) {
    if (plan.monitors.empty()) return;
    if (pre.has_post_step_afferent_mon) {
      for (size_t s = 0; s < net.subnets.size(); ++s) {
        record_zero_coupling(s, true);
      }
      if (!net.subnets.empty()) compute_barrier();
      for (size_t pi = 0; pi < net.projections.size(); ++pi) {
        record_apply_projection(pi, t_abs_cur + 1u, false, true);
      }
    }

    const uint64_t t1 = t_abs_cur + 1u;
    for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan.monitors[mi];
      if (cm.cadence_K > 1u &&
          (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
        continue;
      }
      record_single_monitor_tick(mi, m_steps, accum_cnt, bw_drive_cnt,
                                 bw_endpoints, proj_philox_step, emit_cursor);
    }
  }

  void record_finalize_monitors(const std::vector<int> &accum_cnt,
                                std::vector<int> &emit_cursor) {
    for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
      const CompiledMonitor &cm = plan.monitors[mi];
      const MonLayout &ml = ap.mons[mi];
      if (!cm.flush_partial_tail || !ml.is_window_avg ||
          cm.sample_mode != SampleMode::WindowAverage || accum_cnt[mi] <= 0) {
        continue;
      }
      const int e_idx = emit_cursor[mi];
      PushConstants pc{};
      pc.idx0 = static_cast<uint32_t>(mi);
      pc.idx1 = static_cast<uint32_t>(e_idx);
      pc.u0 = 1u;
      pc.u1 = static_cast<uint32_t>(accum_cnt[mi]);
      pc.u2 = 2u;
      dispatch_core(9u, pc,
                    checked_mul_u32(ml.n_elem, B_batch, "finalize win_avg"));
      compute_barrier();
      record_feat_online_if_in_window(mi, e_idx);
      emit_cursor[mi] += 1;
    }
  }

  void record_feature_finalize() {
    if (pre.unique_feature_names.empty()) return;
    for (size_t slot = 0; slot < ap.fslots.size(); ++slot) {
      const FeatSlotLayout &fsl = ap.fslots[slot];
      if (fsl.n_series > 0u) {
        const uint32_t tot =
            checked_mul_u32(fsl.n_series, B_batch, "feat_finalize tot");
        if (fsl.has_tier1) {
          PushConstants pc{};
          pc.idx0 = static_cast<uint32_t>(slot);
          dispatch_core(14u, pc, tot);
          compute_barrier();
        }
        if (fsl.has_order) {
          PushConstants pc{};
          pc.idx0 = static_cast<uint32_t>(slot);
          dispatch_core(15u, pc, tot);
          compute_barrier();
        }
        if (fsl.has_welch) {
          if (fsl.w_len > 0u) {
            PushConstants pw{};
            pw.idx0 = static_cast<uint32_t>(slot);
            dispatch_core_workgroups(16u, pw, tot);
            compute_barrier();
          }
          PushConstants ps{};
          ps.idx0 = static_cast<uint32_t>(slot);
          dispatch_core(17u, ps,
                        checked_mul_u32(tot, std::max<uint32_t>(1u, fsl.n_freq),
                                        "feat_finalize welch"));
          compute_barrier();
        }
      }
      if (fsl.has_fc && fsl.n_groups > 0u) {
        const uint32_t total_grp = checked_mul_u32(
            B_batch, fsl.n_groups, "record_feature_finalize fc grp");
        if (fsl.n_space >= 2u && fsl.n_pairs > 0u) {
          if (fsl.w_len >= 2u) {
            PushConstants pc0{};
            pc0.idx0 = static_cast<uint32_t>(slot);
            pc0.u0 = 0u;
            dispatch_core_workgroups(49u, pc0, total_grp);
            compute_barrier();
          }
          const uint32_t total_pairs = checked_mul_u32(
              total_grp, fsl.n_pairs, "record_feature_finalize fc pairs");
          PushConstants pc1{};
          pc1.idx0 = static_cast<uint32_t>(slot);
          pc1.u0 = 1u;
          dispatch_core(49u, pc1, total_pairs);
          compute_barrier();
        }
        if ((fsl.fc_fcd_flags_mask & ((1u << 2) | (1u << 3))) != 0u) {
          PushConstants pc2{};
          pc2.idx0 = static_cast<uint32_t>(slot);
          pc2.u0 = 2u;
          dispatch_core_workgroups(49u, pc2, total_grp);
          compute_barrier();
        }
      }
      if (fsl.has_fcd && fsl.n_groups > 0u) {
        const uint32_t total_grp = checked_mul_u32(
            B_batch, fsl.n_groups, "record_feature_finalize fcd grp");
        if (fsl.n_space >= 3u && fsl.n_pairs >= 2u && fsl.n_fcd_win >= 2u &&
            fsl.mf_fcd_scratch_off != 0xFFFFFFFFu) {
          const uint32_t total_wins = checked_mul_u32(
              total_grp, fsl.n_fcd_win, "record_feature_finalize fcd wins");
          PushConstants pcf0{};
          pcf0.idx0 = static_cast<uint32_t>(slot);
          dispatch_core_workgroups(50u, pcf0, total_wins);
          compute_barrier();
        }
        PushConstants pcf1{};
        pcf1.idx0 = static_cast<uint32_t>(slot);
        dispatch_core_workgroups(51u, pcf1, total_grp);
        compute_barrier();
      }
    }
  }

  void record_all() {
    // 1. Initial OU eta (when init_eta empty) & ring prefill
    for (size_t s = 0; s < net.subnets.size(); ++s) {
      const CompiledSubnet &sn = net.subnets[s];
      const SubnetLayout &sl = ap.subnets[s];
      const uint32_t nm = static_cast<uint32_t>(sn.n_nodes) *
                          static_cast<uint32_t>(sn.n_modes);
      const uint32_t hnm = static_cast<uint32_t>(sn.hist_n_nodes) *
                           static_cast<uint32_t>(sn.n_modes);

      if (sl.noise_active && sl.coloured) {
        const bool cfg_crn_active = sweep_detail::is_crn_seed(cfg.seed);
        const bool use_init_eta = cfg.row_seeds.empty() && !cfg.has_seed &&
                                  !cfg_crn_active && !sn.noise.init_eta.empty();
        if (!use_init_eta) {
          const uint32_t int_elems = checked_mul_u32(
              static_cast<size_t>(std::max(0, sn.n_int_svar)), nm,
              "record_all int_elems");
          if (int_elems > 0u) {
            PushConstants pc{};
            pc.idx0 = static_cast<uint32_t>(s);
            pc.idx1 = 0xFFFFFFFFu;
            pc.idx2 = 0xFFFFFFFFu;
            pc.u0 = 1u;
            const uint32_t n_threads =
                (sl.eff_rng_kind == RngKind::NumPyMT19937)
                    ? B_batch
                    : checked_mul_u32(int_elems, B_batch, "record_all eta");
            dispatch_core(6u, pc, n_threads);
            compute_barrier();
          }
        }
      }

      if (!sn.hist_cvars.empty()) {
        if (sn.hist_space == SpaceKind::RoiPooled) {
          PushConstants pcr{};
          pcr.idx0 = static_cast<uint32_t>(s);
          pcr.idx1 = sl.x_off;
          pcr.idx2 = sl.roi_hist_tmp_off;
          pcr.u0 = 1u;
          dispatch_core(1u, pcr,
                        checked_mul3_u32(sn.hist_cvars.size(), hnm, B_batch,
                                         "record_all roi_hist"));
          compute_barrier();
        }
        PushConstants pcp{};
        pcp.idx0 = static_cast<uint32_t>(s);
        pcp.idx2 = sl.roi_hist_tmp_off;
        pcp.u0 = 0u;
        const uint32_t ring_elems = checked_mul_u32(
            sn.hist_cvars.size(), static_cast<size_t>(sl.H_cap),
            "record_all ring");
        dispatch_core(
            0u, pcp,
            checked_mul3_u32(ring_elems, hnm, B_batch, "record_all prefill"));
        compute_barrier();
      }
    }

    // 2. Host-side step/monitor schedule (identical across rows)
    std::vector<uint64_t> subnet_steps(net.subnets.size(), 0u);
    std::vector<uint64_t> mon_m_step(plan.monitors.size(), 0u);
    std::vector<int> mon_accum_cnt(plan.monitors.size(), 0);
    std::vector<int> mon_bw_drive_cnt(plan.monitors.size(), 0);
    std::vector<int> mon_bw_endpoints(plan.monitors.size(), 0);
    std::vector<uint64_t> mon_proj_philox_step(plan.monitors.size(), 0u);
    std::vector<int> mon_emit_cursor(plan.monitors.size(), 0);

    uint64_t t_abs = 0u;
    uint64_t stim_step = 0u;
    int steps_since_flush = 0;

    for (int step = 0; step < cfg.n_steps; ++step) {
      if (ap.can_2step_csr && ap.all_subnets_fused_heun &&
          (step + 1) < cfg.n_steps) {
        const TwoStepMonMode mon_mode =
            classify_2step_monitors(t_abs, mon_m_step, mon_accum_cnt);
        record_apply_projections_fast(t_abs, /*two_step=*/true);
        if (mon_mode == TwoStepMonMode::ModeA_SkipMid ||
            mon_mode == TwoStepMonMode::ModeB_WinAvg2Step) {
          const bool write_mid = (mon_mode == TwoStepMonMode::ModeB_WinAvg2Step);
          for (size_t s = 0; s < net.subnets.size(); ++s) {
            const SubnetLayout &sl = ap.subnets[s];
            const uint32_t rslot0 =
                static_cast<uint32_t>(subnet_steps[s] & (sl.H_cap - 1u));
            dispatch_model_fused(s, /*stage=*/11u, rslot0, subnet_steps[s] + 1u,
                                 sl.c_off, sl.c2_off, write_mid,
                                 sl.noise_active);
            subnet_steps[s] += 2u;
          }
          if (!net.subnets.empty()) compute_barrier();
          advance_skipped_point_mons(t_abs + 1u, mon_m_step);
          if (mon_mode == TwoStepMonMode::ModeA_SkipMid) {
            record_step_monitors(t_abs + 1u, mon_m_step, mon_accum_cnt,
                                 mon_bw_drive_cnt, mon_bw_endpoints,
                                 mon_proj_philox_step, mon_emit_cursor);
          } else {
            record_step_monitors_mode_b(t_abs, mon_m_step, mon_accum_cnt,
                                        mon_bw_drive_cnt, mon_bw_endpoints,
                                        mon_proj_philox_step, mon_emit_cursor);
          }
        } else {
          for (int sub = 0; sub < 2; ++sub) {
            const uint64_t t_sub = t_abs + static_cast<uint64_t>(sub);
            for (size_t s = 0; s < net.subnets.size(); ++s) {
              const SubnetLayout &sl = ap.subnets[s];
              const uint32_t rslot0 =
                  static_cast<uint32_t>(subnet_steps[s] & (sl.H_cap - 1u));
              const uint32_t cb = (sub == 0) ? sl.c_off : sl.c2_off;
              dispatch_model_fused(s, /*stage=*/10u, rslot0,
                                   subnet_steps[s] + 1u, cb, cb,
                                   /*write_mid_xi=*/false, sl.noise_active);
              subnet_steps[s] += 1u;
            }
            if (!net.subnets.empty()) compute_barrier();
            record_step_monitors(t_sub, mon_m_step, mon_accum_cnt,
                                 mon_bw_drive_cnt, mon_bw_endpoints,
                                 mon_proj_philox_step, mon_emit_cursor);
          }
        }
        t_abs += 2u;
        stim_step += 2u;
        ++step;
        steps_since_flush += 2;
      } else {
        if (ap.can_skip_zero_c && ap.all_subnets_fused_heun) {
          record_apply_projections_fast(t_abs, /*two_step=*/false);
          for (size_t s = 0; s < net.subnets.size(); ++s) {
            const SubnetLayout &sl = ap.subnets[s];
            const uint32_t rslot0 =
                static_cast<uint32_t>(subnet_steps[s] & (sl.H_cap - 1u));
            dispatch_model_fused(s, /*stage=*/10u, rslot0, subnet_steps[s] + 1u,
                                 sl.c_off, sl.c_off, /*write_mid_xi=*/false,
                                 sl.noise_active);
            subnet_steps[s] += 1u;
          }
          if (!net.subnets.empty()) compute_barrier();
        } else if (net.coupling_schedule == CouplingStageMode::OncePerStep) {
          record_step_once_per_step(t_abs, stim_step, subnet_steps);
        } else {
          record_step_per_stage(t_abs, stim_step, subnet_steps);
        }
        record_step_monitors(t_abs, mon_m_step, mon_accum_cnt, mon_bw_drive_cnt,
                             mon_bw_endpoints, mon_proj_philox_step,
                             mon_emit_cursor);
        ++t_abs;
        ++stim_step;
        steps_since_flush += 1;
      }

      if (steps_since_flush >= static_cast<int>(kChunkSteps) ||
          cur_chunk.n_cmds >= kMaxCmdsPerChunk) {
        flush_chunk();
        steps_since_flush = 0;
      }
    }

    // 3. Partial-tail monitor flush & GPU-resident feature finalization
    record_finalize_monitors(mon_accum_cnt, mon_emit_cursor);
    record_feature_finalize();
    flush_chunk();
  }
};

}  // namespace detail

inline void record_sweep_batch_tape(
    const CompiledNetwork &net, const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, const ArenaPlan &ap,
    uint32_t B_batch, uint32_t max_wg_x, GpuPreparedBatchPlan &batch_out) {
  batch_out.chunks.clear();
  batch_out.used_pids_mask = 0ull;
  if (B_batch == 0u) return;
  detail::SweepTapeRecorder rec{net,     plan,     cfg,       pre,
                                ap,      B_batch,  max_wg_x,  batch_out,
                                {},      false};
  rec.record_all();
}

inline GpuPreparedBatchPlan prepare_gpu_batch_plan(
    const CompiledNetwork &net, const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, ArenaPlan &ap,
    const std::vector<size_t> &batch_rows, uint32_t b_stride,
    uint32_t max_wg_x) {
  const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());
  const uint32_t eff_stride =
      (b_stride >= B_batch && (b_stride & 15u) == 0u && b_stride > 0u)
          ? b_stride
          : ((B_batch + 15u) & ~15u);

  GpuPreparedBatchPlan bp;
  bp.n_sweep_rows = B_batch;
  bp.b_stride = eff_stride;
  bp.batch_rows = batch_rows;
  if (B_batch == 0u) {
    return bp;
  }

  ap.layout_batch_arenas(net, plan, cfg, pre, B_batch, eff_stride,
                         bp.sim_total_words, bp.mf_total_words,
                         bp.out_total_words, bp.flags_total_words,
                         &bp.mf_init_total_words);
  bp.need_hybrid_host_mf_readback = ap.has_hybrid_host_feats;
  bp.static_words = ap.static_words;

  DirectoryUbo ubo{};
  ubo.dims[0] = B_batch;
  ubo.dims[1] = eff_stride;
  ubo.dims[2] = B_batch;
  ubo.dims[3] = static_cast<uint32_t>(net.subnets.size());
  ubo.counts[0] = static_cast<uint32_t>(net.projections.size());
  ubo.counts[1] = static_cast<uint32_t>(plan.monitors.size());
  ubo.counts[2] = static_cast<uint32_t>(ap.fslots.size());
  ubo.counts[3] = static_cast<uint32_t>(cfg.n_steps);
  ubo.flags[0] = static_cast<uint32_t>(net.coupling_schedule);
  ubo.flags[1] = static_cast<uint32_t>(net.profile);
  ubo.flags[2] = 0u;
  ubo.flags[3] = 0u;
  ubo.tables_off[0] = ap.subnet_desc_off;
  ubo.tables_off[1] = ap.proj_desc_off;
  ubo.tables_off[2] = ap.stim_desc_off;
  ubo.tables_off[3] = ap.mon_desc_off;
  ubo.feat_tables_off[0] = ap.feat_slot_desc_off;
  ubo.scratch_off[0] = 0u;  // runtime_zero & had_non_finite at flags_words[0]
  ubo.feat_cfg[0] = 0u;
  ubo.feat_cfg[1] =
      static_cast<uint32_t>(std::max(1, cfg.feature_params.bins));
  ubo.feat_cfg[2] =
      static_cast<uint32_t>(std::max(0, cfg.feature_params.order));
  ubo.feat_cfg[3] = cfg.feature_params.has_band ? 1u : 0u;
  write_f64_words(&ubo.band_bits[0], cfg.feature_params.lo);
  write_f64_words(&ubo.band_bits[2], cfg.feature_params.hi);
  static_assert(sizeof(ubo) == sizeof(bp.ubo_words),
                "DirectoryUbo size mismatch");
  std::memcpy(bp.ubo_words.data(), &ubo, sizeof(ubo));

  bp.sim_init_words.assign(bp.sim_total_words, 0u);
  populate_sim_arena(net, cfg, pre, ap, eff_stride, batch_rows,
                     bp.sim_init_words.data());

  bp.mf_init_words.assign(bp.mf_init_total_words, 0u);
  if (bp.mf_init_total_words > 0u) {
    populate_mon_feat_arena(plan, cfg, pre, ap, eff_stride, batch_rows,
                            bp.mf_init_words.data());
  }

  record_sweep_batch_tape(net, plan, cfg, pre, ap, B_batch, max_wg_x, bp);
  return bp;
}

// ---------------------------------------------------------------------------
// Output Scatter (GPU Arenas -> SweepResult)
// ---------------------------------------------------------------------------

inline void scatter_results(
    const CompiledNetwork & /*net*/, const MonitorPlan &plan,
    const SweepConfig &cfg, const sweep_detail::SweepPrecomputed &pre,
    const ArenaPlan &ap, const std::vector<size_t> &batch_rows,
    const uint32_t *out_src, const uint32_t *flags_src, const uint32_t *mf_src,
    SweepResult &result) {
  const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());
  if (flags_src != nullptr) {
    for (uint32_t b = 0u; b < B_batch; ++b) {
      const size_t row = batch_rows[b];
      if (row < result.had_non_finite.size()) {
        result.had_non_finite[row] = (flags_src[b] != 0u) ? 1u : 0u;
      }
    }
  }

  if (cfg.retain_traces && out_src != nullptr) {
    for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
      const MonLayout &ml = ap.mons[mi];
      if (ml.out_mon_off == 0xFFFFFFFFu || ml.n_emit == 0u ||
          ml.n_elem == 0u) {
        continue;
      }
      const size_t row_floats =
          static_cast<size_t>(ml.n_emit) * static_cast<size_t>(ml.n_elem);
      const float *src_base =
          reinterpret_cast<const float *>(out_src + ml.out_mon_off);
      for (uint32_t b = 0u; b < B_batch; ++b) {
        float *dst = result.monitor_outputs[mi].data.data() +
                     batch_rows[b] * row_floats;
        std::memcpy(dst, src_base + static_cast<size_t>(b) * row_floats,
                    row_floats * sizeof(float));
      }
    }
  }

  for (size_t slot = 0; slot < ap.fslots.size(); ++slot) {
    const FeatSlotLayout &fsl = ap.fslots[slot];
    auto &slot_feats = result.monitor_features[slot];
    const size_t n_series = static_cast<size_t>(fsl.n_series);

    if (out_src != nullptr) {
      for (const FeatEntryMeta &em : fsl.entries) {
        if (!em.on_gpu || em.out_off == 0xFFFFFFFFu || em.row_elems == 0u) {
          continue;
        }
        SweepFeatureOutput &fo = slot_feats[em.fi];
        const size_t row_elems = static_cast<size_t>(em.row_elems);
        const uint32_t *src_w = out_src + em.out_off;
        for (uint32_t b = 0u; b < B_batch; ++b) {
          const size_t g_row = batch_rows[b];
          double *dst = fo.data.data() + g_row * row_elems;
          for (size_t e = 0; e < row_elems; ++e) {
            dst[e] = read_f64_words(
                src_w + (static_cast<size_t>(b) * row_elems + e) * 2u);
          }
          if (slot == 0u && em.fi < result.features.size()) {
            std::memcpy(result.features[em.fi].data.data() + g_row * row_elems,
                        dst, row_elems * sizeof(double));
          }
        }
      }
    }

    if (fsl.need_hybrid_host && n_series > 0u) {
      std::vector<std::string> hybrid_names;
      std::vector<size_t> hybrid_fis;
      for (const FeatEntryMeta &em : fsl.entries) {
        if (!em.on_gpu) {
          hybrid_names.push_back(pre.unique_feature_names[em.fi]);
          hybrid_fis.push_back(em.fi);
        }
      }
      if (!hybrid_names.empty()) {
        const CompiledMonitor &fm = plan.monitors[fsl.mi];
        const auto &mtimes = pre.mon_times[fsl.mi];
        const double *times_ptr =
            (mtimes.empty() || fsl.w_len == 0u ||
             static_cast<size_t>(fsl.w_start) >= mtimes.size())
                ? nullptr
                : (mtimes.data() + fsl.w_start);
        const float *ts_base =
            (mf_src != nullptr && fsl.mf_ts_off != 0xFFFFFFFFu &&
             fsl.w_len > 0u)
                ? reinterpret_cast<const float *>(mf_src + fsl.mf_ts_off)
                : nullptr;
        const size_t row_ts_stride = n_series * static_cast<size_t>(fsl.w_len);
        for (uint32_t b = 0u; b < B_batch; ++b) {
          const size_t g_row = batch_rows[b];
          const float *row_ts_ptr =
              (ts_base != nullptr)
                  ? (ts_base + static_cast<size_t>(b) * row_ts_stride)
                  : nullptr;
          const auto batch_out = tvb::compute_batch_features_nd<float>(
              row_ts_ptr, fm.n_voi, fm.n_space, fm.n_out_modes,
              static_cast<int>(fsl.w_len), hybrid_names, cfg.feature_params,
              times_ptr);
          for (size_t hi = 0; hi < hybrid_names.size(); ++hi) {
            const size_t fi = hybrid_fis[hi];
            SweepFeatureOutput &fo = slot_feats[fi];
            const tvb::BatchFeatureOutput &bo = batch_out[hi];
            if (bo.data.empty()) continue;
            const size_t row_elems = bo.data.size();
            std::memcpy(fo.data.data() + g_row * row_elems, bo.data.data(),
                        row_elems * sizeof(double));
            if (slot == 0u && fi < result.features.size()) {
              std::memcpy(result.features[fi].data.data() + g_row * row_elems,
                          bo.data.data(), row_elems * sizeof(double));
            }
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Generic Batched GPU Group Execution Driver
// ---------------------------------------------------------------------------

template <typename FnRunBatch>
inline void execute_gpu_groups_with_runner(
    const CompiledNetwork &net, const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, uint64_t max_ssbo_range,
    uint64_t max_alloc_size, uint64_t dev_local_bytes, uint32_t max_wg_x,
    const std::vector<size_t> &groups_to_run,
    std::vector<uint8_t> &completed_groups, SweepResult &result,
    const std::function<void()> &check_interrupt_cb, FnRunBatch &&run_batch,
    uint32_t override_b_cap = 0u, const ArenaPlan *prebuilt_ap = nullptr) {
  if (groups_to_run.empty()) return;

  struct GroupSlice {
    size_t group_idx = 0u;
    std::vector<size_t> rows;
  };
  std::vector<GroupSlice> g_slices;
  g_slices.reserve(groups_to_run.size());
  size_t total_rows = 0u;
  for (size_t g : groups_to_run) {
    const size_t base = g * static_cast<size_t>(cfg.width);
    const size_t rem = static_cast<size_t>(cfg.n_sweep) - base;
    const size_t active =
        std::min<size_t>(static_cast<size_t>(cfg.width), rem);
    GroupSlice gs;
    gs.group_idx = g;
    gs.rows.resize(active);
    for (size_t l = 0u; l < active; ++l) {
      gs.rows[l] = base + l;
    }
    total_rows += active;
    g_slices.push_back(std::move(gs));
  }
  if (total_rows == 0u) return;

  ArenaPlan local_ap;
  const ArenaPlan *base_ap_ptr = prebuilt_ap;
  if (base_ap_ptr == nullptr) {
    local_ap.build_static(net, plan, cfg, pre);
    base_ap_ptr = &local_ap;
  }

  uint32_t b_cap = override_b_cap;
  if (b_cap == 0u) {
    uint32_t b_stride_dummy = 16u;
    compute_auto_batch_cap(
        net, plan, cfg, pre, *base_ap_ptr,
        static_cast<uint32_t>(std::min<size_t>(total_rows, 4096u)),
        max_ssbo_range, max_alloc_size, dev_local_bytes, b_cap, b_stride_dummy);
  }
  result.gpu_batch_size = static_cast<int>(b_cap);
  result.gpu_hybrid_feature_readback = base_ap_ptr->has_hybrid_host_feats;

  const uint64_t min_sb_limit =
      std::min(max_ssbo_range > 0u ? max_ssbo_range : UINT64_MAX,
               max_alloc_size > 0u ? max_alloc_size : UINT64_MAX);
  auto check_plan_storage_fits = [&](const GpuPreparedBatchPlan &bp) {
    if (min_sb_limit == UINT64_MAX) return;
    auto check_arena = [&](const char *label, size_t words) {
      const uint64_t bytes =
          static_cast<uint64_t>(words) * static_cast<uint64_t>(sizeof(uint32_t));
      if (bytes > min_sb_limit) {
        throw std::runtime_error(
            std::string("GPU sweep arena '") + label + "' (" +
            std::to_string(bytes) + " B) exceeds device storage buffer limit (" +
            std::to_string(min_sb_limit) + " B) even at B_batch=" +
            std::to_string(bp.batch_rows.size()));
      }
    };
    check_arena("static", bp.static_words.size());
    check_arena("sim", bp.sim_total_words);
    check_arena("mf", bp.mf_total_words);
    check_arena("out", bp.out_total_words);
    check_arena("flags", bp.flags_total_words);
  };

  std::vector<uint32_t> out_buf;
  std::vector<uint32_t> flags_buf;
  std::vector<uint32_t> mf_buf;

  size_t gi = 0u;
  size_t row_off_in_group = 0u;
  while (gi < g_slices.size()) {
    std::vector<size_t> batch_rows;
    std::vector<size_t> finished_groups_in_batch;
    while (gi < g_slices.size()) {
      const GroupSlice &gs = g_slices[gi];
      const size_t rem_in_g = gs.rows.size() - row_off_in_group;
      if (!batch_rows.empty() &&
          batch_rows.size() + rem_in_g > static_cast<size_t>(b_cap)) {
        break;
      }
      const size_t take = std::min<size_t>(
          rem_in_g, static_cast<size_t>(b_cap) - batch_rows.size());
      for (size_t k = 0u; k < take; ++k) {
        batch_rows.push_back(gs.rows[row_off_in_group + k]);
      }
      row_off_in_group += take;
      if (row_off_in_group >= gs.rows.size()) {
        finished_groups_in_batch.push_back(gi);
        ++gi;
        row_off_in_group = 0u;
      } else {
        break;
      }
    }

    ArenaPlan batch_ap = *base_ap_ptr;
    GpuPreparedBatchPlan batch_plan = prepare_gpu_batch_plan(
        net, plan, cfg, pre, batch_ap, batch_rows, /*b_stride=*/0u, max_wg_x);
    check_plan_storage_fits(batch_plan);

    out_buf.assign(batch_plan.out_total_words, 0u);
    flags_buf.assign(batch_plan.flags_total_words, 0u);
    uint32_t *mf_dst_ptr = nullptr;
    if (batch_plan.need_hybrid_host_mf_readback) {
      mf_buf.assign(batch_plan.mf_total_words, 0u);
      mf_dst_ptr = mf_buf.data();
    } else {
      mf_buf.clear();
    }

    run_batch(batch_ap, batch_plan, out_buf.data(), flags_buf.data(),
              mf_dst_ptr);
    if (check_interrupt_cb) check_interrupt_cb();

    scatter_results(net, plan, cfg, pre, batch_ap, batch_plan.batch_rows,
                    out_buf.data(), flags_buf.data(), mf_dst_ptr, result);

    for (size_t fg : finished_groups_in_batch) {
      const GroupSlice &gs = g_slices[fg];
      completed_groups[gs.group_idx] = 1u;
      result.n_completed += static_cast<int>(gs.rows.size());
    }
  }
}

}  // namespace tvb::ir::gpu_sweep

#endif  // TVB_SWEEP_HAS_PRECOMPUTED && !TVB_GPU_SWEEP_PLAN_PRECOMPUTED_HPP
