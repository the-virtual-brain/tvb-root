/// @file tvb_gpu_sweep_plan.hpp
/// @brief Backend-agnostic GPU parameter sweep arena planner, chunked command-tape
/// recorder, and output scatterer shared across Vulkan 1.1, Metal 2.3, and
/// browser WebGPU (Emscripten).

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
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tvb_features.hpp"
#include "../core/tvb_rng.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_monitor_engines.hpp"
#include "tvb_monitor_plan.hpp"
#include "tvb_sweep_types.hpp"

namespace tvb::ir::gpu_sweep {

/// @cond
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
/// @endcond

// ---------------------------------------------------------------------------
// 7-Binding Uniform Structs & Chunked Command-Tape ABI
// ---------------------------------------------------------------------------

/// @brief 64-byte per-dispatch push constants shared across GPU compute pipelines.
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

/// @brief 128-byte uniform buffer directory describing GPU sweep dimensions and table offsets.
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

/// @brief Chunked list of GPU compute dispatches and packed 64-byte push-constant blocks.
struct GpuChunkTape {
  uint32_t n_cmds = 0u;
  std::vector<uint32_t> cmd_meta; /* n_cmds * 4: [pid, wg_x, cmd_idx, flags] */
  std::vector<uint32_t> pc_words; /* n_cmds * 16 */
};

/// Metadata for a runtime ExprVm model assigned a dynamic pipeline ID (>= kNumSweepPipelines).
struct DynamicExprModelInfo {
  uint32_t pid = 0u;
  int model_id = -1;
  int n_svar = 0;
  int n_cvar = 0;
  int n_parm = 0;
  int n_lc_channels = 0;
  uint64_t program_hash = 0ull;
  std::shared_ptr<const tvb::models::ExprProgram> expr_program;
};

/// Generated WGSL source payload for a dynamic ExprVm pipeline ID (>= kNumSweepPipelines).
struct DynamicWgslShader {
  uint32_t pid = 0u;
  uint64_t program_hash = 0ull;
  std::string wgsl_src;
};

/// Prepared per-batch GPU arena buffers, uniform directory, and command chunks.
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
  std::vector<DynamicExprModelInfo> dynamic_expr_models;
  std::vector<DynamicWgslShader> dynamic_wgsl_shaders;
  std::vector<GpuChunkTape> chunks;
  std::vector<size_t> batch_rows;
};

/// @brief Build chunked GPU command tapes for generic 20-op DL forward/backward tapes.
/// @param static_words Packed immutable static arena words.
/// @param sim_init_words Initial simulation arena words.
/// @param mf_init_words Initial monitor/feature arena words.
/// @param cmd_meta_ptr Pointer to 4-word command metadata entries `[pid, wg_x, cmd_idx, flags]`.
/// @param n_cmds Number of recorded commands.
/// @param pc_words_ptr Pointer to 16-word push-constant blocks per command.
/// @param sim_total_words Total size of the simulation arena in 32-bit words.
/// @param mf_total_words Total size of the monitor/feature arena in 32-bit words.
/// @param out_total_words Total size of the output arena in 32-bit words.
/// @param flags_total_words Total size of the status-flags arena in 32-bit words.
/// @param max_wg_x Hardware workgroup count limit along X.
/// @param insert_barriers Whether to emit memory-barrier flags between dependent dispatches.
/// @param bp_out Output prepared batch plan populated with chunk tapes and arenas.
/// @return Bitmask of used DL pipeline IDs.
uint32_t build_dl_tape_batch_plan(
    const std::vector<uint32_t> &static_words,
    const std::vector<uint32_t> &sim_init_words,
    const std::vector<uint32_t> &mf_init_words, const uint32_t *cmd_meta_ptr,
    size_t n_cmds, const uint32_t *pc_words_ptr, uint32_t sim_total_words,
    uint32_t mf_total_words, uint32_t out_total_words,
    uint32_t flags_total_words, uint32_t max_wg_x, bool insert_barriers,
    GpuPreparedBatchPlan &bp_out);

// ---------------------------------------------------------------------------
// Arena Layout Metadata
// ---------------------------------------------------------------------------

/// @brief Map a canonical GPU-supported feature name to its integer shader feature code.
/// @param fn Canonical feature name.
/// @return Numeric shader feature code, or `0xFFFFFFFFu` if host-only / unsupported.
uint32_t feature_code_from_name(const std::string &fn);

/// @brief Serialize an EquationSpec into static arena words (kind + 8 double parameters).
/// @param sw Destination static-word buffer (appended).
/// @param eq Equation specification to encode.
void write_static_eq_block(std::vector<uint32_t> &sw, const EquationSpec &eq);

/// @brief GPU static and per-row SimArena offset layout for a single compiled subnet.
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

/// @brief GPU static and per-row arena offset layout for a compiled projection.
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

/// @brief GPU static, monitor-state, and output arena offset layout for a monitor.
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

/// @brief Per-feature GPU/hybrid output offset and metadata within a `FeatSlotLayout`.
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

/// @brief GPU arena layout for one monitor's online/Welch/FC/FCD feature extraction slot.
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

/// @brief Complete static arena buffer and per-subnet/projection/monitor/feature layout plan.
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

  /// @brief Pack immutable static descriptors and estimate per-row arena footprints.
  /// @param net Compiled network IR.
  /// @param plan Compiled monitor plan.
  /// @param cfg Sweep configuration.
  /// @param pre Precomputed sweep host tables.
  void build_static(const CompiledNetwork &net, const MonitorPlan &plan,
                    const SweepConfig &cfg,
                    const sweep_detail::SweepPrecomputed &pre);

  /// @brief Compute batch-sized SimArena, MonFeatArena, OutArena, and FlagsArena layouts.
  /// @param net Compiled network IR.
  /// @param plan Compiled monitor plan.
  /// @param cfg Sweep configuration.
  /// @param pre Precomputed sweep host tables.
  /// @param B_batch Active rows in the batch.
  /// @param B_stride 16-aligned row stride.
  /// @param sim_total_words Total SimArena size in 32-bit words.
  /// @param mf_total_words Total MonFeatArena size in 32-bit words.
  /// @param out_total_words Total OutArena size in 32-bit words.
  /// @param flags_total_words Total FlagsArena size in 32-bit words.
  /// @param mf_init_words_out Optional prefix length of initialized MonFeatArena words.
  void layout_batch_arenas(const CompiledNetwork &net, const MonitorPlan &plan,
                           const SweepConfig &cfg,
                           const sweep_detail::SweepPrecomputed &pre,
                           uint32_t B_batch, uint32_t B_stride,
                           size_t &sim_total_words, size_t &mf_total_words,
                           size_t &out_total_words, size_t &flags_total_words,
                           size_t *mf_init_words_out = nullptr);
};

// ---------------------------------------------------------------------------
// Auto-Batch Sizing
// ---------------------------------------------------------------------------

/// @brief Compute the largest sweep batch size `b_batch_out` fitting device SSBO and VRAM limits.
/// @param net Compiled network IR.
/// @param plan Compiled monitor plan.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep host tables.
/// @param ap Base arena layout plan.
/// @param max_rows Maximum rows to consider.
/// @param max_ssbo_range Maximum single storage buffer binding size in bytes.
/// @param max_alloc_size Maximum single allocation size in bytes.
/// @param dev_local_bytes Device-local VRAM budget in bytes.
/// @param b_batch_out Computed batch row capacity.
/// @param b_stride_out 16-aligned row stride corresponding to `b_batch_out`.
void compute_auto_batch_cap(
    const CompiledNetwork &net, const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, const ArenaPlan &ap,
    uint32_t max_rows, uint64_t max_ssbo_range, uint64_t max_alloc_size,
    uint64_t dev_local_bytes, uint32_t &b_batch_out, uint32_t &b_stride_out);

// ---------------------------------------------------------------------------
// SimArena & MonFeatArena Host Packing
// ---------------------------------------------------------------------------

/// @brief Pack initial per-row subnet states, parameters, noise seeds, and delay buffers into `sim_dst`.
/// @param net Compiled network IR.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep host tables.
/// @param ap Compiled arena layout plan.
/// @param B_stride 16-aligned batch stride.
/// @param batch_rows Sweep row indices included in this batch.
/// @param sim_dst Host staging buffer for SimArena words.
void populate_sim_arena(
    const CompiledNetwork &net, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, const ArenaPlan &ap,
    uint32_t B_stride, const std::vector<size_t> &batch_rows,
    uint32_t *sim_dst);

/// @brief Pack initial per-row monitor states (Balloon-Windkessel, projection RNG/OU) into `mf_dst`.
/// @param plan Compiled monitor plan.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep host tables.
/// @param ap Compiled arena layout plan.
/// @param B_stride 16-aligned batch stride.
/// @param batch_rows Sweep row indices included in this batch.
/// @param mf_dst Host staging buffer for MonFeatArena words.
void populate_mon_feat_arena(
    const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, const ArenaPlan &ap,
    uint32_t B_stride, const std::vector<size_t> &batch_rows,
    uint32_t *mf_dst);

// ---------------------------------------------------------------------------
// Command-Tape Recorder
// ---------------------------------------------------------------------------

// (SweepTapeRecorder implementation moved to gpu_sweep_plan.cpp)



/// @brief Record the chunked GPU command tape covering time integration, monitors, and features.
/// @param net Compiled network IR.
/// @param plan Compiled monitor plan.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep host tables.
/// @param ap Compiled arena layout plan.
/// @param B_batch Number of active rows in this batch.
/// @param max_wg_x Hardware workgroup count limit along X.
/// @param batch_out Prepared batch plan receiving recorded command chunks and shader masks.
void record_sweep_batch_tape(
    const CompiledNetwork &net, const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, const ArenaPlan &ap,
    uint32_t B_batch, uint32_t max_wg_x, GpuPreparedBatchPlan &batch_out);

/// @brief Build a complete `GpuPreparedBatchPlan` (arenas, UBO, initial staging, and command tape).
/// @param net Compiled network IR.
/// @param plan Compiled monitor plan.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep host tables.
/// @param ap Arena plan updated with batch layout offsets.
/// @param batch_rows Sweep row indices for this batch.
/// @param b_stride Requested batch stride (rounded up to 16 if needed).
/// @param max_wg_x Hardware workgroup count limit along X.
/// @return Self-contained `GpuPreparedBatchPlan` ready for backend submission.
GpuPreparedBatchPlan prepare_gpu_batch_plan(
    const CompiledNetwork &net, const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, ArenaPlan &ap,
    const std::vector<size_t> &batch_rows, uint32_t b_stride,
    uint32_t max_wg_x);

// ---------------------------------------------------------------------------
// Output Scatter (GPU Arenas -> SweepResult)
// ---------------------------------------------------------------------------

/// @brief Scatter GPU output, status flags, and hybrid feature buffers back into `SweepResult`.
/// @param net Compiled network IR (unused).
/// @param plan Compiled monitor plan.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep host tables.
/// @param ap Arena layout plan.
/// @param batch_rows Sweep row indices executed in this batch.
/// @param out_src Readback OutArena words.
/// @param flags_src Readback FlagsArena words.
/// @param mf_src Readback MonFeatArena words (may be `nullptr` if no hybrid host features).
/// @param result Destination sweep result populated in place.
void scatter_results(
    const CompiledNetwork &net, const MonitorPlan &plan,
    const SweepConfig &cfg, const sweep_detail::SweepPrecomputed &pre,
    const ArenaPlan &ap, const std::vector<size_t> &batch_rows,
    const uint32_t *out_src, const uint32_t *flags_src, const uint32_t *mf_src,
    SweepResult &result);

// ---------------------------------------------------------------------------
// Generic Batched GPU Group Execution Driver
// ---------------------------------------------------------------------------

/// @brief Execute pending sweep groups in device-sized batches using a backend `run_batch` functor.
/// @tparam FnRunBatch Callable `(const ArenaPlan&, const GpuPreparedBatchPlan&, uint32_t*, uint32_t*, uint32_t*)`.
/// @param net Compiled network IR.
/// @param plan Compiled monitor plan.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep host tables.
/// @param max_ssbo_range Maximum single SSBO size in bytes.
/// @param max_alloc_size Maximum single allocation size in bytes.
/// @param dev_local_bytes Device VRAM budget in bytes.
/// @param max_wg_x Hardware workgroup count limit along X.
/// @param groups_to_run Indices of sweep groups to execute.
/// @param completed_groups Per-group completion flags updated upon success.
/// @param result Destination `SweepResult`.
/// @param check_interrupt_cb Periodic cancellation callback.
/// @param run_batch Backend batch execution functor.
/// @param override_b_cap Optional override capping batch size (`0` = automatic).
/// @param prebuilt_ap Optional prebuilt `ArenaPlan` (`nullptr` builds one).
/// @throws std::runtime_error If an arena buffer exceeds the device storage buffer limit.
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
