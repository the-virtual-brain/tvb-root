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

/// @file gpu_sweep_plan.cpp
/// @brief Implementation of the backend-agnostic GPU sweep planner: packs
///        immutable descriptor tables and arena buffers, computes nearest-even
///        delay rounding, builds monitor auxiliary layouts (including
///        `BoldRegionROI` and projection observation noise), auto-sizes batches
///        within device SSBO/VRAM budgets, populates initial arenas and the
///        128-byte `DirectoryUBO`, records chunked command tapes, and scatters
///        GPU and hybrid host outputs back into `SweepResult`.

#include "tvb/sim/tvb_sweep_types.hpp"
#include "tvb/sim/tvb_gpu_sweep_plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tvb::ir::gpu_sweep {

namespace {

/// @brief Round a non-negative delay in steps to the nearest integer using
///        round-half-to-even (banker's rounding), clamping non-finite or
///        non-positive inputs to `0u`.
/// @param raw_d Raw delay expressed in simulation steps.
/// @return Rounded integer delay step count.
inline uint32_t round_delay_steps_nearest(double raw_d) {
  if (!std::isfinite(raw_d) || raw_d <= 0.0) return 0u;
  const double fl = std::floor(raw_d);
  const double frac = raw_d - fl;
  // Tie-break exact .5 halves toward the nearest even integer.
  const double rounded =
      (frac > 0.5 || (frac == 0.5 && std::fmod(fl, 2.0) != 0.0)) ? (fl + 1.0)
                                                                 : fl;
  return static_cast<uint32_t>(rounded);
}

}  // namespace

// ---------------------------------------------------------------------------
// DL Tape & Feature Code / Equation Block Helpers
// ---------------------------------------------------------------------------

/// @brief Pack arenas and chunked compute tapes for a 20-op DL forward/backward tape.
/// @throws std::invalid_argument If `n_cmds > 0` with null metadata/push-constant
///         pointers, or if a command's pipeline ID exceeds `kNumDlPipelines`.
uint32_t build_dl_tape_batch_plan(
    const std::vector<uint32_t> &static_words,
    const std::vector<uint32_t> &sim_init_words,
    const std::vector<uint32_t> &mf_init_words, const uint32_t *cmd_meta_ptr,
    size_t n_cmds, const uint32_t *pc_words_ptr, uint32_t sim_total_words,
    uint32_t mf_total_words, uint32_t out_total_words,
    uint32_t flags_total_words, uint32_t max_wg_x, bool insert_barriers,
    GpuPreparedBatchPlan &bp_out) {
  if (n_cmds > 0u && (cmd_meta_ptr == nullptr || pc_words_ptr == nullptr)) {
    throw std::invalid_argument(
        "build_dl_tape_batch_plan: null cmd_meta_ptr or pc_words_ptr with "
        "n_cmds > 0");
  }
  if (max_wg_x == 0u) max_wg_x = 65535u;
  bp_out = GpuPreparedBatchPlan{};
  bp_out.n_sweep_rows = 1u;
  bp_out.b_stride = 0u;
  bp_out.static_words = static_words;
  bp_out.sim_init_words = sim_init_words;
  bp_out.mf_init_words = mf_init_words;
  bp_out.ubo_words.fill(0u);
  // Ensure every arena reports at least 1 word (or init buffer size) to satisfy non-zero SSBO bindings.
  bp_out.sim_total_words = std::max<size_t>(
      std::max<size_t>(1u, sim_total_words), sim_init_words.size());
  bp_out.mf_total_words = std::max<size_t>(
      std::max<size_t>(1u, mf_total_words), mf_init_words.size());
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
      // Chain compute barriers after the first global command when requested.
      ch.cmd_meta[static_cast<size_t>(j) * 4u + 3u] =
          raw_flags | ((insert_barriers && g > 0u) ? kCmdBarrierBefore : 0u);
    }
    bp_out.chunks.push_back(std::move(ch));
    base_cmd += static_cast<size_t>(cnt);
  }
  return used_dl_mask;
}

/// @brief Look up the GPU shader integer feature code for a canonical feature name.
uint32_t feature_code_from_name(const std::string &fn) {
  static const std::unordered_map<std::string, uint32_t> kCodeTable = {
      {"mean", 0u},
      {"var", 1u},
      {"std", 2u},
      {"min", 3u},
      {"max", 4u},
      {"rms", 5u},
      {"abs_energy", 6u},
      {"average_power", 7u},
      {"auc", 8u},
      {"auc_trapz", 9u},
      {"zero_crossing", 10u},
      {"burstiness", 11u},
      {"moments", 12u},
      {"skewness", 13u},
      {"kurtosis", 14u},
      {"centroid", 15u},
      {"median", 16u},
      {"mad", 17u},
      {"median_abs_dev", 18u},
      {"iqr", 19u},
      {"entropy", 20u},
      {"psd_raw", 21u},
      {"spectrum_stats", 22u},
      {"spectrum_auc", 23u},
      {"spectrum_moments", 24u},
      {"fc_tril", 25u},
      {"fc_fisher_z", 26u},
      {"fc_summary", 27u},
      {"fc_sc_corr", 28u},
      {"fcd_summary", 29u},
  };
  const auto it = kCodeTable.find(fn);
  return (it != kCodeTable.end()) ? it->second : 0xFFFFFFFFu;
}

/// @brief Append an `EquationSpec` block (kind, pad word, and 8 fp64 `u32x2` parameters) to `sw`.
void write_static_eq_block(std::vector<uint32_t> &sw, const EquationSpec &eq) {
  // 2-word header (`kind`, reserved 0) followed by 8 fp64 parameter pairs.
  sw.push_back(static_cast<uint32_t>(eq.kind));
  sw.push_back(0u);
  for (size_t i = 0; i < 8u; ++i) {
    const double v = (i < eq.params.size()) ? eq.params[i] : 0.0;
    push_f64_words(sw, v);
  }
}

namespace {

// ---------------------------------------------------------------------------
// Internal Packing Helpers
// ---------------------------------------------------------------------------

/// @brief Append an array of integer values cast to `uint32_t` to `sw`.
/// @tparam Vec Sequence container with elements convertible to `uint32_t`.
/// @param sw Destination static arena word buffer.
/// @param vec Source element sequence.
/// @return Starting 32-bit word offset in `sw`.
/// @throws std::overflow_error If `sw.size()` exceeds `checked_u32` bounds.
template <typename Vec>
uint32_t append_u32_words(std::vector<uint32_t> &sw, const Vec &vec) {
  const uint32_t off = checked_u32(sw.size(), "StaticArena");
  for (const auto &v : vec) {
    sw.push_back(static_cast<uint32_t>(v));
  }
  return off;
}

/// @brief Append raw IEEE-754 float32 bit patterns to `sw`.
/// @param sw Destination static arena word buffer.
/// @param vec Source float32 values.
/// @return Starting 32-bit word offset in `sw`.
/// @throws std::overflow_error If `sw.size()` exceeds `checked_u32` bounds.
uint32_t append_f32_words(std::vector<uint32_t> &sw,
                          const std::vector<float> &vec) {
  const uint32_t off = checked_u32(sw.size(), "StaticArena");
  for (float v : vec) {
    sw.push_back(f32_bits(v));
  }
  return off;
}

/// @brief Build a CSR index mapping each ROI to its member node indices.
/// @param mapping Per-node ROI assignment of length `n_nodes`.
/// @param n_rois Total number of ROIs.
/// @param n_nodes Total number of source nodes.
/// @param rptr Output CSR row pointer array of length `n_rois + 1`.
/// @param rvert Output CSR column/node array of length `n_nodes`.
void build_roi_csr(const std::vector<int32_t> &mapping, int n_rois, int n_nodes,
                   std::vector<uint32_t> &rptr, std::vector<uint32_t> &rvert) {
  rptr.assign(static_cast<size_t>(n_rois) + 1u, 0u);
  for (int32_t rm : mapping) {
    rptr[static_cast<size_t>(rm) + 1u] += 1u;
  }
  for (int r = 0; r < n_rois; ++r) {
    rptr[static_cast<size_t>(r) + 1u] += rptr[static_cast<size_t>(r)];
  }
  rvert.assign(static_cast<size_t>(n_nodes), 0u);
  std::vector<uint32_t> cur = rptr;
  for (int v = 0; v < n_nodes; ++v) {
    const uint32_t rm =
        static_cast<uint32_t>(mapping[static_cast<size_t>(v)]);
    rvert[cur[rm]++] = static_cast<uint32_t>(v);
  }
}

/// @brief Reserve a 2-word-aligned, `B_stride`-SOA region in a GPU arena.
/// @param cur Running word cursor updated in place on success.
/// @param elems_per_lane Element count per sweep row (`0` returns `0xFFFFFFFFu`).
/// @param B_stride 16-aligned row stride in words.
/// @param ctx Context label for overflow diagnostics.
/// @return Starting word offset, or `0xFFFFFFFFu` when `elems_per_lane == 0`.
/// @throws std::overflow_error On `size_t` or `uint32_t` word-offset overflow.
uint32_t alloc_aligned_lane(size_t &cur, size_t elems_per_lane,
                            uint32_t B_stride, const char *ctx) {
  if (elems_per_lane == 0u) return 0xFFFFFFFFu;
  // Align cursor to an even word boundary so u32x2 (fp64) fields remain 8-byte aligned.
  cur = checked_add_sz(cur, 1u, ctx) & ~size_t{1u};
  const uint32_t off = checked_u32(cur, ctx);
  const size_t span = checked_mul_sz(elems_per_lane, B_stride, ctx);
  cur = checked_add_sz(cur, span, ctx);
  return off;
}

/// @brief Reserve a 2-word-aligned flat (non-strided) region in a GPU arena.
/// @param cur Running word cursor updated in place on success.
/// @param total_words Total words to reserve (`0` returns `0xFFFFFFFFu`).
/// @param ctx Context label for overflow diagnostics.
/// @return Starting word offset, or `0xFFFFFFFFu` when `total_words == 0`.
/// @throws std::overflow_error On `size_t` or `uint32_t` word-offset overflow.
uint32_t alloc_aligned_flat(size_t &cur, size_t total_words, const char *ctx) {
  if (total_words == 0u) return 0xFFFFFFFFu;
  // Align cursor to an even word boundary for 8-byte (u32x2 / fp64) safety.
  cur = checked_add_sz(cur, 1u, ctx) & ~size_t{1u};
  const uint32_t off = checked_u32(cur, ctx);
  cur = checked_add_sz(cur, total_words, ctx);
  return off;
}

/// @brief Write a `NumPyMT19937State` into row-innermost SOA arena storage.
/// @param dst_base Base pointer to host arena staging buffer.
/// @param base_off Starting word offset of the 628-element MT19937 block.
/// @param B_stride Row stride in words.
/// @param b Batch row index in `[0, B_batch)`.
/// @param mst Source Mersenne Twister state to serialize.
void write_mt_state_strided(uint32_t *dst_base, uint32_t base_off,
                            uint32_t B_stride, uint32_t b,
                            const tvb::NumPyMT19937State &mst) {
  // 628 words per lane: key[0..623], pos (624), has_gauss (625), cached_gauss lo/hi (626..627).
  for (size_t k = 0; k < 624u; ++k) {
    dst_base[base_off + static_cast<uint32_t>(k) * B_stride + b] = mst.key[k];
  }
  dst_base[base_off + 624u * B_stride + b] = static_cast<uint32_t>(mst.pos);
  dst_base[base_off + 625u * B_stride + b] =
      static_cast<uint32_t>(mst.has_gauss);
  uint64_t cb_bits = 0u;
  std::memcpy(&cb_bits, &mst.cached_gauss, 8);
  dst_base[base_off + 626u * B_stride + b] =
      static_cast<uint32_t>(cb_bits & 0xFFFFFFFFull);
  dst_base[base_off + 627u * B_stride + b] =
      static_cast<uint32_t>(cb_bits >> 32);
}

// ---------------------------------------------------------------------------
// build_static Per-Descriptor Helpers
// ---------------------------------------------------------------------------

/// @brief Reserve zero-initialized static descriptor tables at the start of `StaticArena`.
/// @param ap Arena plan whose `static_words` and table offsets are initialized.
/// @param n_sn Number of compiled subnets.
/// @param n_proj Number of compiled projections.
/// @param n_mon Number of compiled monitors.
/// @param n_fslots Number of feature monitor slots.
void reserve_static_descriptor_tables(ArenaPlan &ap, size_t n_sn, size_t n_proj,
                                      size_t n_mon, size_t n_fslots) {
  // Fixed WGSL descriptor strides (tvb_arena.wgsl): subnet=64, proj=32, stim=32, mon=48, fslot=24.
  auto &sw = ap.static_words;
  sw.clear();
  ap.subnet_desc_off = 0u;
  sw.resize(n_sn * 64u, 0u);
  ap.proj_desc_off = checked_u32(sw.size(), "StaticArena proj_desc");
  sw.resize(sw.size() + n_proj * 32u, 0u);
  ap.stim_desc_off = checked_u32(sw.size(), "StaticArena stim_desc");
  sw.resize(sw.size() + ap.n_total_stims * 32u, 0u);
  ap.mon_desc_off = checked_u32(sw.size(), "StaticArena mon_desc");
  sw.resize(sw.size() + n_mon * 48u, 0u);
  ap.feat_slot_desc_off = checked_u32(sw.size(), "StaticArena fs_desc");
  sw.resize(sw.size() + n_fslots * 24u, 0u);
}

/// @brief Compute subnet noise coefficients and pack static `mul_equation` and `nsig` tables.
/// @param sn Compiled subnet specification.
/// @param pre Precomputed sweep metadata.
/// @param s Subnet index.
/// @param sl Subnet layout populated with noise flags, constants, and static offsets.
/// @param sw Destination static arena word buffer.
void pack_subnet_noise_static(const CompiledSubnet &sn,
                              const sweep_detail::SweepPrecomputed &pre,
                              size_t s, SubnetLayout &sl,
                              std::vector<uint32_t> &sw) {
  sl.noise_active = (pre.subnet_noise_active[s] != 0u);
  sl.eff_rng_kind = pre.subnet_eff_rng_kind[s];
  sl.has_nsig_ov = (pre.subnet_has_nsig_ov[s] != 0u);
  sl.has_noise_scale_ov = (s < pre.subnet_noise_scale_ovs.size() &&
                           !pre.subnet_noise_scale_ovs[s].empty());
  sl.coloured = sl.noise_active && (sn.noise.ntau > 0.0);
  if (!sl.noise_active) return;

  // Precompute Ornstein-Uhlenbeck decay factors for coloured noise or sqrt(dt) for white noise.
  if (sl.coloured) {
    sl.E = std::exp(-sn.dt / sn.noise.ntau);
    sl.sqrt_1_E2 = std::sqrt(std::max(0.0, 1.0 - sl.E * sl.E));
    sl.dt_sqrt_lambda = sn.dt * std::sqrt(1.0 / sn.noise.ntau);
  } else {
    sl.sqrt_dt = std::sqrt(sn.dt);
  }

  if (sn.noise.kind == NoiseKind::Multiplicative) {
    sl.mul_eq_off = checked_u32(sw.size(), "mul_eq");
    write_static_eq_block(sw, sn.noise.mul_equation);
  }

  const size_t expected_nsig = static_cast<size_t>(sn.n_svar) *
                               static_cast<size_t>(sn.n_nodes) *
                               static_cast<size_t>(sn.n_modes);
  if (sn.noise.nsig_full.size() == expected_nsig) {
    sl.st_nsig_off = append_f32_words(sw, sn.noise.nsig_full);
  } else {
    std::vector<float> z(expected_nsig, 0.0f);
    sl.st_nsig_off = append_f32_words(sw, z);
  }
}

/// @brief Pack subnet history cvars, state masks, bounds/clamps, and surface ROI CSR tables.
/// @param sn Compiled subnet specification.
/// @param sl Subnet layout updated with static offsets.
/// @param sw Destination static arena word buffer.
void pack_subnet_masks_and_surface(const CompiledSubnet &sn, SubnetLayout &sl,
                                   std::vector<uint32_t> &sw) {
  if (!sn.hist_cvars.empty()) {
    sl.st_hcv_off = append_u32_words(sw, sn.hist_cvars);
  }
  std::vector<uint32_t> mask_u(static_cast<size_t>(sn.n_svar), 1u);
  for (int sv = 0; sv < sn.n_svar; ++sv) {
    if (static_cast<size_t>(sv) < sn.state_variable_mask.size()) {
      mask_u[static_cast<size_t>(sv)] =
          sn.state_variable_mask[static_cast<size_t>(sv)] ? 1u : 0u;
    }
  }
  sl.st_sv_mask_off = append_u32_words(sw, mask_u);
  if (sn.sv_lo.size() == static_cast<size_t>(sn.n_svar)) {
    sl.st_sv_lo_off = append_f32_words(sw, sn.sv_lo);
  }
  if (sn.sv_hi.size() == static_cast<size_t>(sn.n_svar)) {
    sl.st_sv_hi_off = append_f32_words(sw, sn.sv_hi);
  }
  if (!sn.clamp_idx.empty()) {
    sl.st_clamp_idx_off = append_u32_words(sw, sn.clamp_idx);
    sl.st_clamp_val_off = append_f32_words(sw, sn.clamp_val);
  }
  if (sn.has_surface_map && sn.n_rois > 0 && !sn.region_mapping.empty()) {
    sl.st_rmap_off = append_u32_words(sw, sn.region_mapping);
    sl.st_inv_roi_off = append_f32_words(sw, sn.inv_roi_counts);
    std::vector<uint32_t> rptr;
    std::vector<uint32_t> rvert;
    build_roi_csr(sn.region_mapping, sn.n_rois, sn.n_nodes, rptr, rvert);
    sl.st_roi_ptr_off = append_u32_words(sw, rptr);
    sl.st_roi_vert_off = append_u32_words(sw, rvert);
  }
}

/// @brief Pack local-coupling CSR topology and source-term descriptors into `sw`.
/// @param sn Compiled subnet specification.
/// @param sl Subnet layout updated with `st_lc_off`.
/// @param sw Destination static arena word buffer.
void pack_subnet_lc_static(const CompiledSubnet &sn, SubnetLayout &sl,
                           std::vector<uint32_t> &sw) {
  if (!sn.has_local_coupling) return;
  const uint32_t n_src = static_cast<uint32_t>(sn.lc_sources.size());
  const uint32_t n_rows = static_cast<uint32_t>(sn.n_nodes);
  // Reserve 7-word local-coupling header: [n_src, n_lc_channels, n_rows, indptr_o, indices_o, weights_o, src_terms_o].
  sl.st_lc_off = checked_u32(sw.size(), "st_lc");
  sw.resize(sl.st_lc_off + 7u, 0u);
  const uint32_t indptr_o = append_u32_words(sw, sn.lc_indptr);
  const uint32_t indices_o = append_u32_words(sw, sn.lc_indices);
  const uint32_t weights_o = append_f32_words(sw, sn.lc_weights);
  const uint32_t src_terms_o = checked_u32(sw.size(), "lc_terms");
  for (const LocalSourceTerm &st : sn.lc_sources) {
    sw.push_back(static_cast<uint32_t>(st.kind));
    sw.push_back(static_cast<uint32_t>(st.svar_a));
    sw.push_back(st.svar_b >= 0 ? static_cast<uint32_t>(st.svar_b) : 0u);
  }
  sw[sl.st_lc_off + 0u] = n_src;
  sw[sl.st_lc_off + 1u] = static_cast<uint32_t>(sn.n_lc_channels);
  sw[sl.st_lc_off + 2u] = n_rows;
  sw[sl.st_lc_off + 3u] = indptr_o;
  sw[sl.st_lc_off + 4u] = indices_o;
  sw[sl.st_lc_off + 5u] = weights_o;
  sw[sl.st_lc_off + 6u] = src_terms_o;
}

/// @brief Pack stimulus tables and 32-word stimulus descriptors for one subnet.
/// @param sn Compiled subnet specification.
/// @param s Subnet index.
/// @param stim_desc_off Base word offset of the stimulus descriptor table in `sw`.
/// @param stim_cursor Global stimulus index cursor incremented per stimulus.
/// @param sl Subnet layout updated with `has_sd_stim`.
/// @param sw Destination static arena word buffer.
void pack_subnet_stims_static(const CompiledSubnet &sn, size_t s,
                              uint32_t stim_desc_off, uint32_t &stim_cursor,
                              SubnetLayout &sl, std::vector<uint32_t> &sw) {
  for (size_t st_local = 0; st_local < sn.stimuli.size(); ++st_local) {
    const CompiledStim &st = sn.stimuli[st_local];
    if (st.target == StimTarget::StateDerivative) {
      sl.has_sd_stim = true;
    }
    const uint32_t st_off = stim_desc_off + stim_cursor * 32u;
    const uint32_t targets_o = st.target_indices.empty()
                                   ? 0xFFFFFFFFu
                                   : append_u32_words(sw, st.target_indices);
    const uint32_t spatial_o = st.spatial_weights.empty()
                                   ? 0xFFFFFFFFu
                                   : append_f32_words(sw, st.spatial_weights);
    const uint32_t temporal_o = st.discrete_temporal.empty()
                                    ? 0xFFFFFFFFu
                                    : append_f32_words(sw, st.discrete_temporal);
    uint32_t eq_p_o = 0xFFFFFFFFu;
    if (st.use_analytic_temporal) {
      // Align to an even word offset before pushing 8 fp64 (u32x2) equation parameters.
      sw.resize(align2(checked_u32(sw.size(), "st_eq")), 0u);
      eq_p_o = checked_u32(sw.size(), "st_eq");
      for (size_t k = 0; k < 8u; ++k) {
        const double pv =
            (k < st.temporal_eq.params.size()) ? st.temporal_eq.params[k] : 0.0;
        push_f64_words(sw, pv);
      }
    }
    sw[st_off + 0u] = static_cast<uint32_t>(s);
    sw[st_off + 1u] = static_cast<uint32_t>(st.target);
    sw[st_off + 2u] = static_cast<uint32_t>(st.temporal_eq.kind);
    sw[st_off + 3u] = st.continuous_time ? 1u : 0u;
    sw[st_off + 4u] = st.use_analytic_temporal ? 1u : 0u;
    sw[st_off + 5u] = static_cast<uint32_t>(st.target_indices.size());
    sw[st_off + 6u] = static_cast<uint32_t>(st.discrete_temporal.size());
    sw[st_off + 7u] = static_cast<uint32_t>(sn.n_nodes);
    write_f64_words(&sw[st_off + 8u], st.stim_t0);
    write_f64_words(&sw[st_off + 10u], st.stim_dt);
    sw[st_off + 12u] =
        static_cast<uint32_t>(st.discrete_step_offset & 0xFFFFFFFFull);
    sw[st_off + 13u] = static_cast<uint32_t>(st.discrete_step_offset >> 32);
    sw[st_off + 14u] = targets_o;
    sw[st_off + 15u] = spatial_o;
    sw[st_off + 16u] = temporal_o;
    sw[st_off + 17u] = eq_p_o;
    sw[st_off + 18u] = static_cast<uint32_t>(st_local);
    ++stim_cursor;
  }
}

/// @brief Pack 8-word projection channel descriptors into `sw`.
/// @param p Compiled projection specification.
/// @param pl Projection layout updated with `ch_desc_off`.
/// @param sw Destination static arena word buffer.
void pack_proj_channels_static(const CompiledProjection &p, ProjLayout &pl,
                               std::vector<uint32_t> &sw) {
  pl.ch_desc_off = checked_u32(sw.size(), "ch_desc");
  // 8 words per channel: [slot0, slot1, tgt_cvar, tgt_state_cvar, target_scale, raw_sv0, raw_sv1, pad].
  for (const CompiledChannel &ch : p.channels) {
    const uint32_t slot0 = ch.hist_cvar_slots.empty()
                               ? 0u
                               : static_cast<uint32_t>(ch.hist_cvar_slots[0]);
    const uint32_t slot1 = (ch.hist_cvar_slots.size() >= 2u)
                               ? static_cast<uint32_t>(ch.hist_cvar_slots[1])
                               : 0xFFFFFFFFu;
    const uint32_t raw_sv0 =
        ch.src_cvars.empty() ? 0u : static_cast<uint32_t>(ch.src_cvars[0]);
    const uint32_t raw_sv1 = (ch.src_cvars.size() >= 2u)
                                 ? static_cast<uint32_t>(ch.src_cvars[1])
                                 : 0u;
    sw.push_back(slot0);
    sw.push_back(slot1);
    sw.push_back(static_cast<uint32_t>(ch.tgt_cvar));
    sw.push_back(ch.tgt_state_cvar >= 0
                     ? static_cast<uint32_t>(ch.tgt_state_cvar)
                     : 0u);
    sw.push_back(f32_bits(ch.target_scale));
    sw.push_back(raw_sv0);
    sw.push_back(raw_sv1);
    sw.push_back(0u);
  }
}

/// @brief Build and pack CSC transpose and diagonal/column-0 lookup tables for
///        `PreSigmoidalClassicDynamic` projections.
/// @param p Compiled projection specification.
/// @param pl Projection layout updated with `csc_off`.
/// @param sw Destination static arena word buffer.
void pack_proj_csc_static(const CompiledProjection &p, ProjLayout &pl,
                          std::vector<uint32_t> &sw) {
  if (p.coupling_kind != CouplingKind::PreSigmoidalClassicDynamic) return;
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
  // 6-word CSC header: [csc_indptr, csc_rows, csc_weights, csc_orig_nz, diag_nz, col0_nz].
  pl.csc_off = checked_u32(sw.size(), "csc_hdr");
  sw.resize(pl.csc_off + 6u, 0u);
  sw[pl.csc_off + 0u] = append_u32_words(sw, csc_indptr);
  sw[pl.csc_off + 1u] = append_u32_words(sw, csc_rows);
  sw[pl.csc_off + 2u] = append_f32_words(sw, csc_weights);
  sw[pl.csc_off + 3u] = append_u32_words(sw, csc_orig_nz);
  sw[pl.csc_off + 4u] = append_u32_words(sw, diag_nz);
  sw[pl.csc_off + 5u] = append_u32_words(sw, col0_nz);
}

/// @brief Pack static CSR/CSC/delay/channel data and populate the 32-word projection descriptor.
/// @param net Compiled network IR.
/// @param pre Precomputed sweep metadata.
/// @param pi Projection index.
/// @param ap Arena plan updated with projection layout and static descriptor words.
void pack_projection_static(const CompiledNetwork &net,
                            const sweep_detail::SweepPrecomputed &pre,
                            size_t pi, ArenaPlan &ap) {
  const CompiledProjection &p = net.projections[pi];
  const CompiledSubnet &src = net.subnets[static_cast<size_t>(p.src_subnet)];
  ProjLayout &pl = ap.projs[pi];
  auto &sw = ap.static_words;

  pl.has_cv_ov = (pi < pre.proj_cv_ovs.size() && !pre.proj_cv_ovs[pi].empty());
  pl.csr_row_is_roi = (p.csr_row_space == SpaceKind::RoiPooled);
  pl.cfp_stride_floats =
      static_cast<uint32_t>(std::max<size_t>(8u, p.coupling_params.size()));

  pl.indptr_off = append_u32_words(sw, p.indptr);
  pl.indices_off = append_u32_words(sw, p.indices);
  pl.weights_off = append_f32_words(sw, p.weights);
  pl.idelays_off = append_u32_words(sw, p.idelays);
  if (!p.lengths.empty()) {
    pl.lengths_off = append_f32_words(sw, p.lengths);
  }
  pl.mode_map_off = append_f32_words(sw, p.mode_map);

  pack_proj_channels_static(p, pl, sw);
  pack_proj_csc_static(p, pl, sw);

  // Fill static fields of the 32-word projection descriptor (words [23..27] are patched in layout_sim_proj).
  // Patch dynamic SimArena lane offsets [23..27] into the 32-word projection descriptor.
  const uint32_t po = ap.proj_desc_off + static_cast<uint32_t>(pi) * 32u;
  sw[po + 0u] = static_cast<uint32_t>(p.src_subnet);
  sw[po + 1u] = static_cast<uint32_t>(p.tgt_subnet);
  sw[po + 2u] = static_cast<uint32_t>(p.n_csr_rows);
  sw[po + 3u] = static_cast<uint32_t>(p.coupling_kind);
  sw[po + 4u] = static_cast<uint32_t>(p.delay_interp);
  sw[po + 5u] = p.has_pre ? 1u : 0u;
  sw[po + 6u] = p.is_intra ? 1u : 0u;
  sw[po + 7u] = pl.csr_row_is_roi ? 1u : 0u;
  sw[po + 8u] = (src.hist_space == SpaceKind::RoiPooled) ? 1u : 0u;
  sw[po + 9u] = (p.tgt_state_space == SpaceKind::RoiPooled) ? 1u : 0u;
  sw[po + 10u] = static_cast<uint32_t>(p.channels.size());
  sw[po + 11u] = pl.has_cv_ov ? 1u : 0u;
  sw[po + 12u] = f32_bits(p.cv);
  sw[po + 13u] = pl.cfp_stride_floats;
  sw[po + 14u] =
      p.indptr.empty() ? 0u : static_cast<uint32_t>(p.indptr.back());
  sw[po + 15u] = pl.csc_off;
  sw[po + 16u] = pl.indptr_off;
  sw[po + 17u] = pl.indices_off;
  sw[po + 18u] = pl.weights_off;
  sw[po + 19u] = pl.idelays_off;
  sw[po + 20u] = pl.lengths_off;
  sw[po + 21u] = pl.mode_map_off;
  sw[po + 22u] = pl.ch_desc_off;
  sw[po + 28u] = static_cast<uint32_t>(src.hist_n_nodes);
}

/// @brief Determine fast-path eligibility (`can_skip_zero_c`, `can_2step_csr`,
///        `all_subnets_fused_heun`) and per-channel first-touch write flags.
/// @param net Compiled network IR.
/// @param pre Precomputed sweep metadata.
/// @param ap Arena plan updated with fast-path and first-touch flags.
void compute_fastpath_and_first_touch(
    const CompiledNetwork &net, const sweep_detail::SweepPrecomputed &pre,
    ArenaPlan &ap) {
  const size_t n_sn = net.subnets.size();
  const size_t n_proj = net.projections.size();
  bool no_c_stim = true;
  for (size_t s = 0; s < n_sn && no_c_stim; ++s) {
    for (const CompiledStim &st : net.subnets[s].stimuli) {
      if (st.target == StimTarget::CouplingSlot &&
          !st.target_indices.empty()) {
        no_c_stim = false;
        break;
      }
    }
  }

  bool all_proj_csr_ok = true;
  bool all_proj_2step_ok = true;
  for (size_t pi = 0; pi < n_proj; ++pi) {
    const CompiledProjection &p = net.projections[pi];
    const ProjLayout &pl = ap.projs[pi];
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

  // 2-step CSR fast path requires Nearest delays without cv overrides, non-ROI CSR rows, and OncePerStep coupling.
  ap.can_skip_zero_c =
      !pre.disable_fastpath &&
      (net.coupling_schedule == CouplingStageMode::OncePerStep) &&
      !pre.has_pre_step_afferent_mon && !pre.has_post_step_afferent_mon &&
      no_c_stim && all_proj_csr_ok;
  ap.can_2step_csr =
      ap.can_skip_zero_c && pre.net_can_2step_csr && all_proj_2step_ok;

  ap.subnet_can_fused_heun.assign(n_sn, 0u);
  ap.all_subnets_fused_heun = (n_sn > 0u);
  for (size_t s = 0; s < n_sn; ++s) {
    const CompiledSubnet &sn = net.subnets[s];
    const SubnetLayout &sl = ap.subnets[s];
    // Fused Heun kernels only support built-in Philox4x32 additive noise without nsig/scale overrides.
    const bool vk_noise_ok =
        !sl.noise_active ||
        (sn.noise.kind == NoiseKind::Additive &&
         sl.eff_rng_kind == RngKind::Philox4x32 &&
         !sl.has_nsig_ov && !sl.has_noise_scale_ov);
    const bool fused_ok =
        (sweep_model_id_to_pid(sn.model_id) >= 0) &&
        (s < pre.subnet_can_fused_heun.size() &&
         pre.subnet_can_fused_heun[s] != 0u) &&
        vk_noise_ok;
    ap.subnet_can_fused_heun[s] = fused_ok ? 1u : 0u;
    if (!fused_ok) ap.all_subnets_fused_heun = false;
  }

  // Mark the first projection channel targeting each (tgt_subnet, tgt_cvar) so it overwrites instead of accumulating.
  ap.proj_ch_first_touch.resize(n_proj);
  std::vector<std::vector<uint8_t>> cvar_seen(n_sn);
  for (size_t s = 0; s < n_sn; ++s) {
    cvar_seen[s].assign(static_cast<size_t>(std::max(0, net.subnets[s].n_cvar)),
                        0u);
  }
  for (size_t pi = 0; pi < n_proj; ++pi) {
    const CompiledProjection &p = net.projections[pi];
    const size_t tgt_s = static_cast<size_t>(p.tgt_subnet);
    ap.proj_ch_first_touch[pi].assign(p.channels.size(), 0u);
    for (size_t ch = 0; ch < p.channels.size(); ++ch) {
      const int tcv = p.channels[ch].tgt_cvar;
      if (tgt_s < cvar_seen.size() && tcv >= 0 &&
          static_cast<size_t>(tcv) < cvar_seen[tgt_s].size() &&
          cvar_seen[tgt_s][static_cast<size_t>(tcv)] == 0u) {
        cvar_seen[tgt_s][static_cast<size_t>(tcv)] = 1u;
        ap.proj_ch_first_touch[pi][ch] = 1u;
      }
    }
  }
}

/// @brief Pack projection-monitor auxiliary tables (EEG reference vector/mask and
///        observation-noise sigma/equation descriptors) into `roi_aux_off`.
/// @param cm Compiled monitor specification.
/// @param pre Precomputed sweep metadata.
/// @param mi Monitor index.
/// @param ml Monitor layout updated with `roi_aux_off` and observation-noise flags.
/// @param sw Destination static arena word buffer.
void pack_monitor_proj_aux(const CompiledMonitor &cm,
                           const sweep_detail::SweepPrecomputed &pre,
                           size_t mi, MonLayout &ml,
                           std::vector<uint32_t> &sw) {
  // 5-word header: [ref_vec_off, finite_row_mask_off, nsig_off, nsig_mode, mul_eq_off].
  ml.roi_aux_off = checked_u32(sw.size(), "proj_aux");
  sw.resize(ml.roi_aux_off + 5u, 0xFFFFFFFFu);
  if (cm.kind == MonitorKind::EEG && cm.has_ref_vec && !cm.ref_vec.empty()) {
    sw[ml.roi_aux_off + 0u] = append_f32_words(sw, cm.ref_vec);
    std::vector<uint32_t> fm_u(cm.finite_row_mask.size(), 0u);
    for (size_t k = 0; k < cm.finite_row_mask.size(); ++k) {
      fm_u[k] = cm.finite_row_mask[k] ? 1u : 0u;
    }
    sw[ml.roi_aux_off + 1u] = append_u32_words(sw, fm_u);
  }
  ml.has_obs_scale_ov = (mi < pre.mon_obsnoise_scale_ovs.size() &&
                         !pre.mon_obsnoise_scale_ovs[mi].empty());
  ml.eff_obs_rng =
      (cm.obsnoise.rng_kind != RngKind::None)
          ? cm.obsnoise.rng_kind
          : (ml.has_obs_scale_ov ? RngKind::Philox4x32 : RngKind::None);
  const bool has_obs = (cm.obsnoise.kind != NoiseKind::None &&
                        ml.eff_obs_rng != RngKind::None);
  uint32_t nsig_mode = 0u;
  uint32_t nsig_off = 0xFFFFFFFFu;
  uint32_t mul_off = 0xFFFFFFFFu;
  if (has_obs) {
    const size_t nsig_sz = cm.obsnoise.nsig.size();
    const size_t vs_elems =
        static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_sensors);
    if (nsig_sz > 0u) {
      nsig_off = append_f32_words(sw, cm.obsnoise.nsig);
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
      mul_off = checked_u32(sw.size(), "proj_mul");
      write_static_eq_block(sw, cm.obsnoise.mul_equation);
    }
  }
  sw[ml.roi_aux_off + 2u] = nsig_off;
  sw[ml.roi_aux_off + 3u] = nsig_mode;
  sw[ml.roi_aux_off + 4u] = mul_off;
}

/// @brief Pack VOI specs, gather maps, spatial/HRF/gain matrices, ROI/BW/proj
///        auxiliary tables, and static fields of the 48-word monitor descriptor.
/// @param net Compiled network IR.
/// @param plan Compiled monitor plan.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep metadata.
/// @param mi Monitor index.
/// @param ap Arena plan updated with monitor layout and static descriptor words.
void pack_monitor_static(const CompiledNetwork &net, const MonitorPlan &plan,
                         const SweepConfig &cfg,
                         const sweep_detail::SweepPrecomputed &pre, size_t mi,
                         ArenaPlan &ap) {
  const CompiledMonitor &cm = plan.monitors[mi];
  MonLayout &ml = ap.mons[mi];
  auto &sw = ap.static_words;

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
  ml.is_window_avg = (!ml.is_point && !ml.is_bold && !ml.is_bw && !ml.is_proj);

  const CompiledSubnet &ref_sn =
      net.subnets[static_cast<size_t>(cm.use_gather_map ? 0 : cm.subnet_idx)];
  ml.voi_specs_off = checked_u32(sw.size(), "voi_specs");
  for (int vi = 0; vi < cm.n_voi; ++vi) {
    const int idx = cm.voi_indices[static_cast<size_t>(vi)];
    if (is_aff) {
      sw.push_back(0u);
      sw.push_back(static_cast<uint32_t>(idx));
      sw.push_back(0u);
    } else {
      const VoiTerm &vt = ref_sn.voi_specs[static_cast<size_t>(idx)];
      sw.push_back(static_cast<uint32_t>(vt.op));
      sw.push_back(static_cast<uint32_t>(vt.a));
      sw.push_back(static_cast<uint32_t>(vt.b));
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
    ml.gather_off = append_u32_words(sw, gbuf);
  }

  if (cm.kind == MonitorKind::SpatialAverage && !cm.spatial_mean.empty()) {
    ml.mon_mat_off = append_f32_words(sw, cm.spatial_mean);
  } else if (ml.is_bold && !cm.hrf_kernel.empty()) {
    // Align HRF kernel table to 2 words before writing fp64 (u32x2) entries.
    sw.resize(align2(checked_u32(sw.size(), "hrf")), 0u);
    ml.mon_mat_off = checked_u32(sw.size(), "hrf");
    for (double kv : cm.hrf_kernel) {
      push_f64_words(sw, kv);
    }
  } else if (ml.is_proj && !cm.gain.empty()) {
    ml.mon_mat_off = append_f32_words(sw, cm.gain);
  }

  if (cm.kind == MonitorKind::BoldRegionROI && cm.n_rois > 0 &&
      !cm.roi_mapping.empty()) {
    ml.roi_aux_off = append_u32_words(sw, cm.roi_mapping);
    // WGSL contract (mon_hrf_bold.wgsl): inv_roi_counts sits deliberately at
    // roi_aux_off + src_n_nodes with NO align2 padding, followed immediately by
    // roi_ptr (n_rois + 1 words) and roi_vert (src_n_nodes words).
    sw.resize(ml.roi_aux_off + static_cast<size_t>(cm.src_n_nodes));
    for (int r = 0; r < cm.n_rois; ++r) {
      push_f64_words(sw, cm.inv_roi_counts[static_cast<size_t>(r)]);
    }
    std::vector<uint32_t> rptr;
    std::vector<uint32_t> rvert;
    build_roi_csr(cm.roi_mapping, cm.n_rois, cm.src_n_nodes, rptr, rvert);
    (void)append_u32_words(sw, rptr);
    (void)append_u32_words(sw, rvert);
  } else if (ml.is_bw) {
    // Align Balloon-Windkessel parameter block to 2 words before pushing 10 fp64 values.
    sw.resize(align2(checked_u32(sw.size(), "bwp")), 0u);
    ml.bwp_off = checked_u32(sw.size(), "bwp");
    push_f64_words(sw, cm.bw_params.signal_decay_s);
    push_f64_words(sw, cm.bw_params.flow_feedback_s2);
    push_f64_words(sw, cm.bw_params.transit_time_s);
    push_f64_words(sw, cm.bw_params.grubb_exponent);
    push_f64_words(sw, cm.bw_params.resting_extraction);
    push_f64_words(sw, cm.bw_params.intravascular_ratio);
    push_f64_words(sw, cm.bw_params.frequency_offset_hz);
    push_f64_words(sw, cm.bw_params.relaxation_rate_per_s);
    push_f64_words(sw, cm.bw_params.echo_time_s);
    push_f64_words(sw, cm.bw_params.resting_blood_volume);
  } else if (ml.is_proj) {
    pack_monitor_proj_aux(cm, pre, mi, ml, sw);
  }

  // Populate static fields of the 48-word monitor descriptor (arena offsets are patched in layout_batch_arenas).
  const uint32_t mo = ap.mon_desc_off + static_cast<uint32_t>(mi) * 48u;
  sw[mo + 0u] = static_cast<uint32_t>(cm.kind);
  sw[mo + 1u] = static_cast<uint32_t>(cm.sample_mode);
  sw[mo + 2u] = static_cast<uint32_t>(std::max(1, cm.istep));
  sw[mo + 3u] = cm.cadence_K;
  sw[mo + 4u] = cm.flush_partial_tail ? 1u : 0u;
  sw[mo + 5u] = cm.post_step ? 1u : 0u;
  sw[mo + 6u] = static_cast<uint32_t>(cm.n_voi);
  sw[mo + 7u] = static_cast<uint32_t>(cm.n_space);
  sw[mo + 8u] = static_cast<uint32_t>(cm.src_n_nodes);
  sw[mo + 9u] = static_cast<uint32_t>(cm.n_out_modes);
  sw[mo + 10u] = static_cast<uint32_t>(cm.mode_reduction);
  sw[mo + 11u] = cm.use_gather_map ? 1u : 0u;
  sw[mo + 12u] = static_cast<uint32_t>(cm.subnet_idx);
  sw[mo + 13u] = static_cast<uint32_t>(std::max(1, cm.interim_istep));
  sw[mo + 14u] = static_cast<uint32_t>(cm.hrf_kernel.size());
  sw[mo + 15u] = cm.hrf_first_order ? 1u : 0u;
  sw[mo + 16u] = static_cast<uint32_t>(std::max(1, cm.bw_drive_steps));
  sw[mo + 17u] = static_cast<uint32_t>(std::max(1, cm.bw_bold_steps));
  sw[mo + 18u] = static_cast<uint32_t>(cm.n_sensors);
  sw[mo + 19u] = cm.has_ref_vec ? 1u : 0u;
  const bool obs_on = ml.is_proj && cm.obsnoise.kind != NoiseKind::None &&
                      ml.eff_obs_rng != RngKind::None;
  sw[mo + 20u] = obs_on ? 1u : 0u;
  sw[mo + 21u] = static_cast<uint32_t>(ml.eff_obs_rng);
  sw[mo + 22u] = static_cast<uint32_t>(cm.obsnoise.kind);
  sw[mo + 23u] = static_cast<uint32_t>(cm.src_n_modes);
  write_f64_words(&sw[mo + 24u], cm.bw_drive_baseline);
  write_f64_words(&sw[mo + 26u], cm.bw_drive_scale);
  write_f64_words(&sw[mo + 28u], cm.hrf_k1_v0);
  sw[mo + 30u] = ml.bwp_off;
  // Words [31..38] hold obs-noise OU fp64 constants here, or word [31] is overwritten by bw_pois_off for BW monitors.
  if (obs_on) {
    const bool obs_col = (cm.obsnoise.ntau > 0.0);
    const double E = obs_col ? std::exp(-cm.clock_dt / cm.obsnoise.ntau) : 0.0;
    const double s1e2 = obs_col ? std::sqrt(std::max(0.0, 1.0 - E * E)) : 0.0;
    const double dtsl =
        obs_col ? (cm.clock_dt * std::sqrt(1.0 / cm.obsnoise.ntau)) : 0.0;
    const double sqdt = obs_col ? 0.0 : std::sqrt(cm.clock_dt);
    write_f64_words(&sw[mo + 31u], E);
    write_f64_words(&sw[mo + 33u], s1e2);
    write_f64_words(&sw[mo + 35u], dtsl);
    write_f64_words(&sw[mo + 37u], sqdt);
  }
  sw[mo + 39u] = ml.voi_specs_off;
  sw[mo + 40u] = ml.gather_off;
  sw[mo + 41u] = ml.mon_mat_off;
  sw[mo + 43u] = ml.n_emit;
  sw[mo + 46u] = ml.roi_aux_off;
  sw[mo + 47u] = cfg.retain_traces ? 1u : 0u;
}

/// @brief Verify that burn-in trimming yields a contiguous GPU sample window `[w_start, w_end)` for slot `fmi`.
/// @param cfg Sweep configuration supplying `feature_params.burn_in_ms` and `fs`.
/// @param pre Precomputed sweep metadata with `mon_times` and `has_windows`.
/// @param fmi Monitor index associated with the feature slot.
/// @param fsl Feature slot layout whose `w_start` and `w_len` are trimmed in place.
/// @return `true` if GPU feature extraction can use a contiguous `[w_start, w_end)` slice.
bool compute_feature_slot_window(const SweepConfig &cfg,
                                 const sweep_detail::SweepPrecomputed &pre,
                                 int fmi, FeatSlotLayout &fsl) {
  bool burn_in_contiguous_ok =
      !pre.has_windows && std::isfinite(cfg.feature_params.burn_in_ms);
  if (!burn_in_contiguous_ok || fsl.w_end <= fsl.w_start) {
    return burn_in_contiguous_ok;
  }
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
  // Require monotonic timestamps >= burn_in_ms across the remaining tail so GPU kernels can index contiguously.
  for (int ti = eff_start; ti < fsl.w_end; ++ti) {
    if (!(time_at(ti) >= cfg.feature_params.burn_in_ms)) {
      return false;
    }
  }
  fsl.w_start = eff_start;
  fsl.w_len = static_cast<uint32_t>(std::max(0, fsl.w_end - eff_start));
  return true;
}

/// @brief Classify each requested feature as GPU-resident or hybrid host-computed
///        and populate `fsl.entries` metadata.
/// @param fm Source compiled monitor for this feature slot.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep metadata.
/// @param gpu_common_params_ok Whether general GPU feature preconditions hold.
/// @param gpu_welch_params_ok Whether GPU Welch PSD preconditions hold.
/// @param fsl Feature slot layout populated with `entries` and tier bitmasks.
/// @param has_hybrid_host_feats Flag set to `true` if any feature falls back to host.
void build_feature_slot_entries(const CompiledMonitor &fm,
                                const SweepConfig &cfg,
                                const sweep_detail::SweepPrecomputed &pre,
                                bool gpu_common_params_ok,
                                bool gpu_welch_params_ok, FeatSlotLayout &fsl,
                                bool &has_hybrid_host_feats) {
  for (size_t fi = 0; fi < pre.unique_feature_names.size(); ++fi) {
    const std::string &fn = pre.unique_feature_names[fi];
    FeatEntryMeta meta;
    meta.fi = static_cast<uint32_t>(fi);
    meta.fc = feature_code_from_name(fn);
    const bool is_welch_code = (meta.fc >= 21u && meta.fc <= 24u);
    // fc_summary GPU kernel limits spatial dimension to 128 nodes.
    const bool is_fc_summary_ok = (meta.fc != 27u) || (fm.n_space <= 128);
    meta.on_gpu = gpu_common_params_ok &&
                  (!is_welch_code || gpu_welch_params_ok) && is_fc_summary_ok &&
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
      meta.row_elems =
          checked_mul_u32(meta.n_comp, fsl.n_series, "Feat row_elems multi");
    } else if (fn == "spectrum_stats") {
      meta.n_comp = 3u;
      meta.is_multi_comp = true;
      meta.row_elems =
          checked_mul_u32(meta.n_comp, fsl.n_series, "Feat row_elems stats");
    } else if (fn == "psd_raw") {
      meta.n_freq = fsl.n_freq;
      meta.is_psd_raw = true;
      meta.row_elems =
          checked_mul_u32(fsl.n_series, meta.n_freq, "Feat row_elems psd");
    } else if (fn == "fc_tril" || fn == "fc_fisher_z") {
      meta.n_comp = 1u;
      meta.is_pair_feature = true;
      meta.row_elems =
          checked_mul_u32(fsl.n_groups, fsl.n_pairs, "Feat row_elems fc_pair");
    } else if (fn == "fc_summary" || fn == "fcd_summary") {
      meta.n_comp = 5u;
      meta.is_multi_comp = true;
      meta.row_elems =
          checked_mul_u32(5u, fsl.n_groups, "Feat row_elems fc_summary");
    } else if (fn == "fc_sc_corr") {
      meta.n_comp = 1u;
      meta.row_elems = fsl.n_groups;
    } else {
      meta.row_elems = fsl.n_series;
    }
    if (meta.on_gpu) {
      if (meta.fc <= 15u) {
        fsl.has_tier1 = true;
      } else if (meta.fc <= 20u) {
        fsl.has_order = true;
        fsl.order_mask |= (1u << (meta.fc - 16u));
      } else if (meta.fc <= 24u) {
        fsl.has_welch = true;
      } else if (meta.fc <= 28u) {
        fsl.has_fc = true;
        fsl.fc_fcd_flags_mask |= (1u << (meta.fc - 25u));
      } else if (meta.fc == 29u) {
        fsl.has_fcd = true;
        fsl.fc_fcd_flags_mask |= (1u << 4);
      }
    }
    fsl.entries.push_back(meta);
  }
}

/// @brief Pack Welch PSD window, one-sided scaling, FFT twiddle, Bluestein chirp, and frequency tables.
/// @param fsl Feature slot layout updated with `st_welch_off`.
/// @param fs Sampling frequency in Hz.
/// @param sw Destination static arena word buffer.
void pack_welch_static(FeatSlotLayout &fsl, double fs,
                       std::vector<uint32_t> &sw) {
  if (!fsl.has_welch || fsl.w_len == 0u) return;
  tvb::detail::WelchPlan wp;
  wp.init(static_cast<int>(fsl.w_len), fs);
  const uint32_t M = static_cast<uint32_t>(wp.nperseg);
  const uint32_t L = static_cast<uint32_t>(wp.dft.L);
  const bool is_pow2 = wp.dft.is_pow2;
  uint32_t n_seg = 0u;
  for (int st = 0; st + wp.nperseg <= static_cast<int>(fsl.w_len);
       st += wp.step) {
    ++n_seg;
  }
  fsl.st_welch_off = checked_u32(sw.size(), "st_welch");
  sw.push_back(M);
  sw.push_back(L);
  sw.push_back(is_pow2 ? 1u : 0u);
  sw.push_back(n_seg);
  sw.push_back(static_cast<uint32_t>(wp.step));
  sw.push_back(static_cast<uint32_t>(wp.n_freq));
  for (double wv : wp.win) push_f64_words(sw, wv);
  const uint32_t nf = static_cast<uint32_t>(wp.n_freq);
  const uint32_t last_two = ((M & 1u) == 0u) ? (nf - 1u) : nf;
  push_f64_words(sw, wp.scale);
  for (uint32_t k = 1u; k < last_two; ++k) {
    push_f64_words(sw, 2.0 * wp.scale);
  }
  if ((M & 1u) == 0u && nf > 1u) {
    push_f64_words(sw, wp.scale);
  }
  for (double tr : wp.dft.fft.tw_re) push_f64_words(sw, tr);
  for (double ti : wp.dft.fft.tw_im) push_f64_words(sw, ti);
  if (!is_pow2) {
    for (double cr : wp.dft.chirp_re) push_f64_words(sw, cr);
    for (double ci : wp.dft.chirp_im) push_f64_words(sw, ci);
    for (double br : wp.dft.B_re) push_f64_words(sw, br);
    for (double bi : wp.dft.B_im) push_f64_words(sw, bi);
  }
  for (double fr : wp.freqs) push_f64_words(sw, fr);
}

/// @brief Pack FC/FCD static descriptor, structural-connectivity triangle, and scratch stride sizes.
/// @param cfg Sweep configuration supplying FC shrinkage, SC vector, and FCD window params.
/// @param fsl Feature slot layout updated with FC/FCD offsets and scratch strides.
/// @param sw Destination static arena word buffer.
void pack_fc_fcd_static(const SweepConfig &cfg, FeatSlotLayout &fsl,
                        std::vector<uint32_t> &sw) {
  if (!fsl.has_fc && !fsl.has_fcd) return;
  const bool has_fc_sc_corr = ((fsl.fc_fcd_flags_mask & (1u << 3)) != 0u);
  const bool has_fc_summary = ((fsl.fc_fcd_flags_mask & (1u << 2)) != 0u);
  const bool need_fc_tril_scratch = has_fc_summary || has_fc_sc_corr;
  if (has_fc_sc_corr && fsl.n_pairs > 0u &&
      cfg.feature_params.sc_tril.size() == static_cast<size_t>(fsl.n_pairs)) {
    // Align SC lower-triangle buffer to 2 words before pushing fp64 (u32x2) entries.
    sw.resize(align2(checked_u32(sw.size(), "st_sc_tril")), 0u);
    fsl.st_sc_tril_off = checked_u32(sw.size(), "st_sc_tril");
    for (double sv : cfg.feature_params.sc_tril) {
      push_f64_words(sw, sv);
    }
  }
  fsl.fcd_win_samples =
      static_cast<uint32_t>(std::max(0, cfg.feature_params.fcd_win_samples));
  fsl.fcd_step_samples =
      static_cast<uint32_t>(std::max(1, cfg.feature_params.fcd_step_samples));
  if (fsl.has_fcd && fsl.n_space >= 3u && fsl.fcd_win_samples >= 2u &&
      fsl.w_len >= fsl.fcd_win_samples) {
    fsl.n_fcd_win =
        (fsl.w_len - fsl.fcd_win_samples) / fsl.fcd_step_samples + 1u;
  } else {
    fsl.n_fcd_win = 0u;
  }
  if (fsl.has_fc && fsl.n_space >= 2u && fsl.w_len >= 2u &&
      fsl.n_groups > 0u) {
    // FC per-group scratch: 4*N+2 node/valid fp64 words + optional tril (2*n_pairs) + optional full R (2*N^2).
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
          checked_mul_sz(checked_mul_sz(static_cast<size_t>(fsl.n_space),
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
    // FCD per-group scratch: windowed FC vectors (2*W*n_pairs), align2(W) flags, upper-tri FCD (2*n_fcd_pairs), and node stats (4*W*N).
    const size_t n_fcd_pairs = (static_cast<size_t>(fsl.n_fcd_win) *
                                static_cast<size_t>(fsl.n_fcd_win - 1u)) /
                               2u;
    size_t fcd_str = checked_mul_sz(
        checked_mul_sz(static_cast<size_t>(fsl.n_fcd_win),
                       static_cast<size_t>(fsl.n_pairs), "fcd fc_vecs"),
        2u, "fcd fc_vecs2");
    fcd_str = checked_add_sz(
        fcd_str, static_cast<size_t>(align2(fsl.n_fcd_win)), "fcd win_bad");
    fcd_str = checked_add_sz(
        fcd_str, checked_mul_sz(n_fcd_pairs, 2u, "fcd vals"), "fcd vals");
    fcd_str = checked_add_sz(
        fcd_str,
        checked_mul_sz(checked_mul_sz(static_cast<size_t>(fsl.n_fcd_win),
                                      static_cast<size_t>(fsl.n_space),
                                      "fcd node_stats"),
                       4u, "fcd node_stats4"),
        "fcd stride");
    fsl.fcd_scratch_stride = checked_u32(fcd_str, "fcd_scratch_stride");
  } else {
    fsl.fcd_scratch_stride = 0u;
  }

  // Align FC descriptor block to 2 words because fc_shrinkage at offset +4 is fp64 (u32x2).
  sw.resize(align2(checked_u32(sw.size(), "st_fc_desc")), 0u);
  fsl.st_fc_desc_off = checked_u32(sw.size(), "st_fc_desc");
  sw.push_back(fsl.n_voi);
  sw.push_back(fsl.n_space);
  sw.push_back(fsl.n_out_modes);
  sw.push_back(fsl.n_pairs);
  push_f64_words(sw, cfg.feature_params.fc_shrinkage);
  sw.push_back(fsl.st_sc_tril_off);
  sw.push_back(fsl.fcd_win_samples);
  sw.push_back(fsl.fcd_step_samples);
  sw.push_back(fsl.n_fcd_win);
  sw.push_back(0xFFFFFFFFu);  // mf_fc_scratch_off
  sw.push_back(fsl.fc_scratch_stride);
  sw.push_back(0xFFFFFFFFu);  // mf_fcd_scratch_off
  sw.push_back(fsl.fcd_scratch_stride);
  sw.push_back(fsl.fc_fcd_flags_mask);
  sw.push_back(0u);
}

/// @brief Pack static metadata, feature entry descriptors, and 24-word slot descriptor for one feature slot.
/// @param plan Compiled monitor plan.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep metadata.
/// @param slot Feature slot index.
/// @param ap Arena plan updated with `fslots[slot]` and static descriptor words.
void pack_feature_slot_static(const MonitorPlan &plan, const SweepConfig &cfg,
                              const sweep_detail::SweepPrecomputed &pre,
                              size_t slot, ArenaPlan &ap) {
  const int fmi = pre.feature_monitor_indices[slot];
  const CompiledMonitor &fm = plan.monitors[static_cast<size_t>(fmi)];
  FeatSlotLayout &fsl = ap.fslots[slot];
  auto &sw = ap.static_words;

  fsl.mi = static_cast<uint32_t>(fmi);
  fsl.n_voi = static_cast<uint32_t>(std::max(0, fm.n_voi));
  fsl.n_space = static_cast<uint32_t>(std::max(0, fm.n_space));
  fsl.n_out_modes = static_cast<uint32_t>(std::max(1, fm.n_out_modes));
  fsl.n_groups =
      checked_mul_u32(fsl.n_voi, fsl.n_out_modes, "FeatSlot n_groups");
  fsl.n_series =
      checked_mul_u32(fsl.n_groups, fsl.n_space, "FeatSlot n_series");
  fsl.n_pairs =
      (fsl.n_space >= 2u)
          ? static_cast<uint32_t>((static_cast<uint64_t>(fsl.n_space) *
                                   static_cast<uint64_t>(fsl.n_space - 1u)) /
                                  2ull)
          : 0u;
  fsl.n_emit =
      static_cast<uint32_t>(pre.mon_n_emit[static_cast<size_t>(fmi)]);
  fsl.w_start = pre.feat_mon_w_start[slot];
  fsl.w_end = pre.feat_mon_w_end[slot];
  fsl.w_len = static_cast<uint32_t>(pre.feat_mon_w_len[slot]);
  fsl.n_freq = static_cast<uint32_t>(pre.feat_mon_n_freq[slot]);
  fsl.dt_samp =
      (cfg.feature_params.fs > 0.0) ? (1.0 / cfg.feature_params.fs) : 1.0;

  const bool burn_in_ok = compute_feature_slot_window(cfg, pre, fmi, fsl);
  const bool gpu_common_params_ok =
      burn_in_ok &&
      (cfg.feature_params.spatial_reduction == tvb::SpatialReduction::None) &&
      cfg.feature_params.roi_indices.empty();
  const bool gpu_welch_params_ok =
      (cfg.feature_params.welch_nperseg == 256) &&
      (cfg.feature_params.welch_noverlap < 0);

  build_feature_slot_entries(fm, cfg, pre, gpu_common_params_ok,
                             gpu_welch_params_ok, fsl,
                             ap.has_hybrid_host_feats);
  pack_welch_static(fsl, cfg.feature_params.fs, sw);
  pack_fc_fcd_static(cfg, fsl, sw);

  // 4-word entry descriptor per feature: [fc, out_off (patched in layout_out_and_flags_arenas), param0, on_gpu].
  fsl.feat_entry_base = checked_u32(sw.size(), "feat_entries");
  sw.resize(fsl.feat_entry_base + fsl.entries.size() * 4u, 0u);
  for (size_t ei = 0; ei < fsl.entries.size(); ++ei) {
    sw[fsl.feat_entry_base + ei * 4u + 0u] = fsl.entries[ei].fc;
    sw[fsl.feat_entry_base + ei * 4u + 2u] = fsl.entries[ei].param0;
    sw[fsl.feat_entry_base + ei * 4u + 3u] = fsl.entries[ei].on_gpu ? 1u : 0u;
  }

  const uint32_t fo = ap.feat_slot_desc_off + static_cast<uint32_t>(slot) * 24u;
  sw[fo + 0u] = fsl.mi;
  sw[fo + 1u] = fsl.n_series;
  sw[fo + 2u] = fsl.w_len;
  sw[fo + 3u] = cfg.retain_traces ? 1u : 0u;
  sw[fo + 4u] = fsl.has_tier1 ? 1u : 0u;
  sw[fo + 5u] = fsl.has_order ? 1u : 0u;
  sw[fo + 6u] = fsl.order_mask;
  sw[fo + 7u] = fsl.has_welch ? 1u : 0u;
  sw[fo + 8u] = static_cast<uint32_t>(std::max(1, cfg.feature_params.bins));
  sw[fo + 9u] = static_cast<uint32_t>(std::max(0, cfg.feature_params.order));
  sw[fo + 10u] = fsl.n_freq;
  sw[fo + 11u] = static_cast<uint32_t>(fsl.w_start);
  sw[fo + 12u] = static_cast<uint32_t>(fsl.w_end);
  sw[fo + 15u] = fsl.st_welch_off;
  sw[fo + 16u] = fsl.st_fc_desc_off;
  write_f64_words(&sw[fo + 17u], fsl.dt_samp);
  sw[fo + 20u] = fsl.feat_entry_base;
  sw[fo + 21u] = static_cast<uint32_t>(fsl.entries.size());
  sw[fo + 23u] = fsl.fc_fcd_flags_mask;
}

/// @brief Accumulate per-lane `SimArena` element word estimates across all subnets and projections.
/// @param net Compiled network IR.
/// @param pre Precomputed sweep metadata.
/// @param ap Arena plan whose `sim_words_per_lane` is populated.
void estimate_sim_lane_words(const CompiledNetwork &net,
                             const sweep_detail::SweepPrecomputed &pre,
                             ArenaPlan &ap) {
  ap.sim_words_per_lane = 0u;
  for (size_t s = 0; s < net.subnets.size(); ++s) {
    const CompiledSubnet &sn = net.subnets[s];
    const SubnetLayout &sl = ap.subnets[s];
    const size_t nm =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t hnm =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t state_el = static_cast<size_t>(sn.n_svar) * nm;
    const size_t c_el = static_cast<size_t>(sn.n_cvar) * nm;
    const size_t p_el =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_parm);
    ap.sim_words_per_lane += state_el * 4u;
    if (sn.integrator == IntegratorKind::RK4) {
      ap.sim_words_per_lane += state_el * 2u;
    }
    if (sl.has_sd_stim) ap.sim_words_per_lane += state_el;
    ap.sim_words_per_lane += c_el;
    if (ap.can_2step_csr) ap.sim_words_per_lane += c_el;
    if (pre.has_pre_step_afferent_mon) ap.sim_words_per_lane += c_el;
    if (pre.has_post_step_afferent_mon) ap.sim_words_per_lane += c_el;
    ap.sim_words_per_lane += p_el;
    if (pre.subnet_has_derived[s]) {
      ap.sim_words_per_lane += static_cast<size_t>(pre.subnet_derived_size[s]);
    }
    ap.sim_words_per_lane += sn.stimuli.size();
    if (sn.has_local_coupling) {
      const size_t n_lc = std::max(sn.lc_sources.size(),
                                   static_cast<size_t>(sn.n_lc_channels));
      ap.sim_words_per_lane += n_lc * nm;
    }
    if (!sn.hist_cvars.empty()) {
      ap.sim_words_per_lane += sn.hist_cvars.size() * sl.H_cap * hnm;
      if (sn.hist_space == SpaceKind::RoiPooled) {
        ap.sim_words_per_lane += sn.hist_cvars.size() * hnm;
        if (net.coupling_schedule == CouplingStageMode::PerStage) {
          ap.sim_words_per_lane += sn.hist_cvars.size() * hnm;
        }
      }
    }
    if (sn.has_surface_map && sn.n_rois > 0) {
      ap.sim_words_per_lane +=
          static_cast<size_t>(sn.n_rois) * static_cast<size_t>(sn.n_modes);
    }
    if (sl.noise_active) {
      ap.sim_words_per_lane += state_el;
      if (sl.has_nsig_ov) ap.sim_words_per_lane += state_el;
      if (sl.has_noise_scale_ov) ap.sim_words_per_lane += 1u;
      if (sl.coloured) {
        ap.sim_words_per_lane += static_cast<size_t>(sn.n_int_svar) * nm * 2u;
      }
      if (sl.eff_rng_kind == RngKind::Philox4x32) {
        ap.sim_words_per_lane += 2u;
      } else if (sl.eff_rng_kind == RngKind::NumPyMT19937) {
        ap.sim_words_per_lane += 628u;
      }
    }
  }
  for (size_t pi = 0; pi < net.projections.size(); ++pi) {
    const CompiledProjection &p = net.projections[pi];
    const CompiledSubnet &src = net.subnets[static_cast<size_t>(p.src_subnet)];
    const CompiledSubnet &tgt = net.subnets[static_cast<size_t>(p.tgt_subnet)];
    const ProjLayout &pl = ap.projs[pi];
    ap.sim_words_per_lane += pl.cfp_stride_floats + 1u;
    if (pl.has_cv_ov) {
      ap.sim_words_per_lane +=
          1u + (p.indptr.empty() ? 0u : static_cast<size_t>(p.indptr.back()));
    }
    if (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic) {
      ap.sim_words_per_lane += static_cast<size_t>(src.n_modes);
    } else if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
      ap.sim_words_per_lane += static_cast<size_t>(p.n_csr_rows);
    }
    if (pl.csr_row_is_roi) {
      ap.sim_words_per_lane += p.channels.size() *
                               static_cast<size_t>(p.n_csr_rows) *
                               static_cast<size_t>(tgt.n_modes);
    }
  }
}

/// @brief Accumulate per-lane and per-row word estimates for `MonFeatArena`, `OutArena`, and `FlagsArena`.
/// @param plan Compiled monitor plan.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep metadata.
/// @param ap Arena plan whose `mf_words_per_lane`, `mf_words_per_row`, `out_words_per_row`, and `flags_words_per_lane` are populated.
void estimate_mf_and_out_words(const MonitorPlan &plan, const SweepConfig &cfg,
                               const sweep_detail::SweepPrecomputed &pre,
                               ArenaPlan &ap) {
  ap.mf_words_per_lane = 0u;
  ap.mf_words_per_row = 0u;
  ap.out_words_per_row = 0u;
  ap.flags_words_per_lane = 1u;
  for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
    const CompiledMonitor &cm = plan.monitors[mi];
    const MonLayout &ml = ap.mons[mi];
    const bool is_feat_mon = !pre.unique_feature_names.empty() &&
                             !pre.mon_to_feat_slots[mi].empty();
    if (is_feat_mon) ap.mf_words_per_lane += ml.n_elem;
    if (ml.is_window_avg) {
      if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
        ap.mf_words_per_lane +=
            static_cast<size_t>(std::max(1, cm.istep)) * ml.n_elem;
      } else {
        ap.mf_words_per_lane += ml.n_elem * 2u;
      }
    } else if (ml.is_bold) {
      ap.mf_words_per_lane += (static_cast<size_t>(std::max(1, cm.interim_istep)) +
                               cm.hrf_kernel.size() + 1u) *
                              ml.src_elems * 2u;
    } else if (ml.is_bw) {
      ap.mf_words_per_lane += 12u * static_cast<size_t>(cm.n_space);
      ap.flags_words_per_lane += 1u;
    } else if (ml.is_proj) {
      const size_t vs =
          static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_sensors);
      ap.mf_words_per_lane += vs * 6u + 630u + (ml.has_obs_scale_ov ? 1u : 0u);
    }
    if (cfg.retain_traces) {
      ap.out_words_per_row +=
          static_cast<size_t>(ml.n_emit) * static_cast<size_t>(ml.n_elem);
    }
  }
  for (size_t slot = 0; slot < ap.fslots.size(); ++slot) {
    const FeatSlotLayout &fsl = ap.fslots[slot];
    if (fsl.has_tier1) {
      ap.mf_words_per_lane += size_t{25u} * static_cast<size_t>(fsl.n_series);
    }
    if (fsl.has_order || fsl.has_welch || fsl.has_fc || fsl.has_fcd ||
        fsl.need_hybrid_host) {
      ap.mf_words_per_row +=
          static_cast<size_t>(fsl.n_series) * static_cast<size_t>(fsl.w_len);
    }
    if (fsl.has_order && fsl.w_len > 0u) {
      ap.mf_words_per_row +=
          static_cast<size_t>(fsl.n_series) *
          (static_cast<size_t>(fsl.w_len) * 2u +
           static_cast<size_t>(std::max(1, cfg.feature_params.bins)));
    }
    if (fsl.has_welch && fsl.w_len > 0u) {
      ap.mf_words_per_row += static_cast<size_t>(fsl.n_series) *
                             static_cast<size_t>(fsl.n_freq) * 2u;
    }
    if (fsl.has_fc && fsl.fc_scratch_stride > 0u) {
      ap.mf_words_per_row += static_cast<size_t>(fsl.n_groups) *
                             static_cast<size_t>(fsl.fc_scratch_stride);
    }
    if (fsl.has_fcd && fsl.fcd_scratch_stride > 0u) {
      ap.mf_words_per_row += static_cast<size_t>(fsl.n_groups) *
                             static_cast<size_t>(fsl.fcd_scratch_stride);
    }
    for (const FeatEntryMeta &em : fsl.entries) {
      if (!em.on_gpu || em.row_elems == 0u) continue;
      ap.out_words_per_row += static_cast<size_t>(em.row_elems) * 2u;
    }
  }
}

// ---------------------------------------------------------------------------
// layout_batch_arenas Helpers
// ---------------------------------------------------------------------------

/// @brief Lay out `B_stride`-strided `SimArena` buffers for one subnet and patch words `[45..63]` of its descriptor.
/// @param net Compiled network IR.
/// @param pre Precomputed sweep metadata.
/// @param s Subnet index.
/// @param B_stride 16-aligned batch row stride.
/// @param ap Arena plan updated with subnet arena offsets and descriptor words.
/// @param sim_cur Running `SimArena` word cursor incremented in place.
void layout_sim_subnet(const CompiledNetwork &net,
                       const sweep_detail::SweepPrecomputed &pre, size_t s,
                       uint32_t B_stride, ArenaPlan &ap, size_t &sim_cur) {
  const CompiledSubnet &sn = net.subnets[s];
  SubnetLayout &sl = ap.subnets[s];
  auto &sw = ap.static_words;

  const size_t nm =
      static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
  const size_t hnm =
      static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
  const size_t state_el = static_cast<size_t>(sn.n_svar) * nm;
  const size_t c_el = static_cast<size_t>(sn.n_cvar) * nm;
  const size_t p_el =
      static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_parm);

  auto alloc_lane = [&](size_t el) {
    return alloc_aligned_lane(sim_cur, el, B_stride, "SimArena");
  };

  sl.x_off = alloc_lane(state_el);
  sl.xi_off = alloc_lane(state_el);
  sl.dx_off = alloc_lane(state_el);
  sl.k2_off = alloc_lane(state_el);
  sl.k3_off =
      (sn.integrator == IntegratorKind::RK4) ? alloc_lane(state_el) : 0xFFFFFFFFu;
  sl.k4_off =
      (sn.integrator == IntegratorKind::RK4) ? alloc_lane(state_el) : 0xFFFFFFFFu;
  sl.stim_dx_off = sl.has_sd_stim ? alloc_lane(state_el) : 0xFFFFFFFFu;
  sl.c_off = alloc_lane(c_el);
  sl.c2_off = ap.can_2step_csr ? alloc_lane(c_el) : 0xFFFFFFFFu;
  sl.pre_c_off =
      pre.has_pre_step_afferent_mon ? alloc_lane(c_el) : 0xFFFFFFFFu;
  sl.post_c_off =
      pre.has_post_step_afferent_mon ? alloc_lane(c_el) : 0xFFFFFFFFu;
  sl.p_off = alloc_lane(p_el);
  sl.derived_off =
      pre.subnet_has_derived[s]
          ? alloc_lane(static_cast<size_t>(pre.subnet_derived_size[s]))
          : 0xFFFFFFFFu;
  sl.stim_scale_off = alloc_lane(sn.stimuli.size());
  sl.lc_val_off = sn.has_local_coupling
                      ? alloc_lane(checked_mul_sz(
                            std::max(sn.lc_sources.size(),
                                     static_cast<size_t>(sn.n_lc_channels)),
                            nm, "SimArena lc_val"))
                      : 0xFFFFFFFFu;
  sl.ring_off =
      !sn.hist_cvars.empty()
          ? alloc_lane(checked_mul_sz(
                checked_mul_sz(sn.hist_cvars.size(),
                               static_cast<size_t>(sl.H_cap), "SimArena ring"),
                hnm, "SimArena ring"))
          : 0xFFFFFFFFu;
  sl.roi_hist_tmp_off =
      (!sn.hist_cvars.empty() && sn.hist_space == SpaceKind::RoiPooled)
          ? alloc_lane(
                checked_mul_sz(sn.hist_cvars.size(), hnm, "SimArena roi_hist"))
          : 0xFFFFFFFFu;
  sl.src_xi_roi_off = (!sn.hist_cvars.empty() &&
                       sn.hist_space == SpaceKind::RoiPooled &&
                       net.coupling_schedule == CouplingStageMode::PerStage)
                          ? alloc_lane(checked_mul_sz(sn.hist_cvars.size(), hnm,
                                                      "SimArena src_xi_roi"))
                          : 0xFFFFFFFFu;
  sl.tgt_x_roi_off = (sn.has_surface_map && sn.n_rois > 0)
                         ? alloc_lane(static_cast<size_t>(sn.n_rois) *
                                      static_cast<size_t>(sn.n_modes))
                         : 0xFFFFFFFFu;
  sl.noise_off = sl.noise_active ? alloc_lane(state_el) : 0xFFFFFFFFu;
  sl.nsig_w_off = (sl.noise_active && sl.has_nsig_ov)
                      ? alloc_lane(state_el)
                      : 0xFFFFFFFFu;
  sl.noise_scale_off = (sl.noise_active && sl.has_noise_scale_ov)
                           ? alloc_lane(1u)
                           : 0xFFFFFFFFu;
  sl.ou_eta_off = sl.coloured
                      ? alloc_lane(static_cast<size_t>(sn.n_int_svar) * nm * 2u)
                      : 0xFFFFFFFFu;
  sl.philox_key_off = (sl.noise_active && sl.eff_rng_kind == RngKind::Philox4x32)
                          ? alloc_lane(2u)
                          : 0xFFFFFFFFu;
  sl.mt_state_off =
      (sl.noise_active && sl.eff_rng_kind == RngKind::NumPyMT19937)
          ? alloc_lane(628u)
          : 0xFFFFFFFFu;

  // Patch dynamic SimArena lane offsets [45..63] into the 64-word subnet descriptor.
  const uint32_t so = ap.subnet_desc_off + static_cast<uint32_t>(s) * 64u;
  sw[so + 0u] = static_cast<uint32_t>(sn.n_svar);
  sw[so + 1u] = static_cast<uint32_t>(sn.n_cvar);
  sw[so + 2u] = static_cast<uint32_t>(sn.n_parm);
  sw[so + 3u] = static_cast<uint32_t>(sn.n_nodes);
  sw[so + 4u] = static_cast<uint32_t>(sn.n_modes);
  sw[so + 5u] = static_cast<uint32_t>(sn.hist_n_nodes);
  sw[so + 6u] = static_cast<uint32_t>(sn.n_rois);
  sw[so + 7u] = sl.H_cap;
  sw[so + 8u] = static_cast<uint32_t>(sn.hist_cvars.size());
  sw[so + 9u] = (sn.hist_space == SpaceKind::RoiPooled) ? 1u : 0u;
  sw[so + 10u] = static_cast<uint32_t>(sn.integrator);
  sw[so + 11u] = sn.K;
  sw[so + 12u] = static_cast<uint32_t>(sn.n_int_svar);
  sw[so + 13u] = static_cast<uint32_t>(pre.subnet_derived_size[s]);
  sw[so + 14u] = static_cast<uint32_t>(sn.n_lc_channels);
  sw[so + 15u] = sn.has_local_coupling ? 1u : 0u;
  sw[so + 16u] = static_cast<uint32_t>(sn.stimuli.size());
  sw[so + 17u] = static_cast<uint32_t>(sn.noise.kind);
  sw[so + 18u] = static_cast<uint32_t>(sl.eff_rng_kind);
  sw[so + 19u] = sn.all_svars_integrated ? 1u : 0u;
  sw[so + 20u] = static_cast<uint32_t>(sn.clamp_idx.size());
  sw[so + 21u] = static_cast<uint32_t>(sn.model_id);
  sw[so + 22u] = f32_bits(sn.dt_f32);
  write_f64_words(&sw[so + 23u], sl.dt_sqrt_lambda);
  write_f64_words(&sw[so + 25u], sl.E);
  write_f64_words(&sw[so + 27u], sl.sqrt_1_E2);
  write_f64_words(&sw[so + 29u], sl.sqrt_dt);
  sw[so + 31u] = sl.mul_eq_off;
  sw[so + 32u] = sl.st_hcv_off;
  sw[so + 33u] = sl.st_sv_mask_off;
  sw[so + 34u] = sl.st_sv_lo_off;
  sw[so + 35u] = sl.st_sv_hi_off;
  sw[so + 36u] = sl.st_clamp_idx_off;
  sw[so + 37u] = sl.st_clamp_val_off;
  sw[so + 38u] = sl.st_rmap_off;
  sw[so + 39u] = sl.st_inv_roi_off;
  sw[so + 40u] = sl.st_roi_ptr_off;
  sw[so + 41u] = sl.st_roi_vert_off;
  sw[so + 42u] = sl.st_lc_off;
  sw[so + 43u] = sl.st_nsig_off;
  sw[so + 44u] = sl.stim_start_idx;
  sw[so + 45u] = sl.x_off;
  sw[so + 46u] = sl.xi_off;
  sw[so + 47u] = sl.dx_off;
  sw[so + 48u] = sl.k2_off;
  sw[so + 49u] = sl.k3_off;
  sw[so + 50u] = sl.k4_off;
  sw[so + 51u] = sl.stim_dx_off;
  sw[so + 52u] = sl.c_off;
  sw[so + 53u] = sl.pre_c_off;
  sw[so + 54u] = sl.post_c_off;
  sw[so + 55u] = sl.p_off;
  sw[so + 56u] = sl.derived_off;
  sw[so + 57u] = sl.stim_scale_off;
  sw[so + 58u] = sl.lc_val_off;
  sw[so + 59u] = sl.ring_off;
  sw[so + 60u] = sl.noise_off;
  sw[so + 61u] = sl.ou_eta_off;
  sw[so + 62u] = sl.philox_key_off;
  sw[so + 63u] = sl.mt_state_off;
}

/// @brief Lay out `B_stride`-strided `SimArena` buffers for one projection and patch words `[23..27]` of its descriptor.
/// @param net Compiled network IR.
/// @param pi Projection index.
/// @param B_stride 16-aligned batch row stride.
/// @param ap Arena plan updated with projection arena offsets and descriptor words.
/// @param sim_cur Running `SimArena` word cursor incremented in place.
void layout_sim_proj(const CompiledNetwork &net, size_t pi, uint32_t B_stride,
                     ArenaPlan &ap, size_t &sim_cur) {
  const CompiledProjection &p = net.projections[pi];
  const CompiledSubnet &src = net.subnets[static_cast<size_t>(p.src_subnet)];
  const CompiledSubnet &tgt = net.subnets[static_cast<size_t>(p.tgt_subnet)];
  ProjLayout &pl = ap.projs[pi];
  auto alloc_lane = [&](size_t el) {
    return alloc_aligned_lane(sim_cur, el, B_stride, "SimArena");
  };

  pl.cfp_off = alloc_lane(pl.cfp_stride_floats);
  pl.scale_off = alloc_lane(1u);
  if (pl.has_cv_ov) {
    pl.cv_w_off = alloc_lane(1u);
    const size_t nnz =
        p.indptr.empty() ? 0u : static_cast<size_t>(p.indptr.back());
    pl.idelays_w_off = alloc_lane(nnz);
  } else {
    pl.cv_w_off = 0xFFFFFFFFu;
    pl.idelays_w_off = 0xFFFFFFFFu;
  }
  if (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic) {
    pl.tmp_ps_c0_off = alloc_lane(static_cast<size_t>(src.n_modes));
  } else if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
    pl.tmp_ps_c0_off = alloc_lane(static_cast<size_t>(p.n_csr_rows));
  } else {
    pl.tmp_ps_c0_off = 0xFFFFFFFFu;
  }
  pl.roi_c_off = pl.csr_row_is_roi
                     ? alloc_lane(checked_mul_sz(
                           checked_mul_sz(p.channels.size(),
                                          static_cast<size_t>(p.n_csr_rows),
                                          "SimArena roi_c"),
                           static_cast<size_t>(tgt.n_modes), "SimArena roi_c"))
                     : 0xFFFFFFFFu;

  // Patch dynamic SimArena lane offsets [23..27] into the 32-word projection descriptor.
  const uint32_t po = ap.proj_desc_off + static_cast<uint32_t>(pi) * 32u;
  ap.static_words[po + 23u] = pl.cfp_off;
  ap.static_words[po + 24u] = pl.scale_off;
  ap.static_words[po + 25u] = pl.cv_w_off;
  ap.static_words[po + 26u] = pl.idelays_w_off;
  ap.static_words[po + 27u] = pl.tmp_ps_c0_off;
}

/// @brief Lay out `MonFeatArena` state and staging buffers for one monitor and patch its descriptor.
/// @param cm Compiled monitor specification.
/// @param pre Precomputed sweep metadata.
/// @param mi Monitor index.
/// @param B_stride 16-aligned batch row stride.
/// @param ap Arena plan updated with monitor offsets and descriptor words `[42, 45]`.
/// @param mf_cur Running `MonFeatArena` word cursor incremented in place.
void layout_mf_monitor(const CompiledMonitor &cm,
                       const sweep_detail::SweepPrecomputed &pre, size_t mi,
                       uint32_t B_stride, ArenaPlan &ap, size_t &mf_cur) {
  MonLayout &ml = ap.mons[mi];
  auto alloc_lane = [&](size_t el) {
    return alloc_aligned_lane(mf_cur, el, B_stride, "MonFeatArena");
  };
  const bool is_feat_mon = !pre.unique_feature_names.empty() &&
                           !pre.mon_to_feat_slots[mi].empty();
  ml.staging_off = is_feat_mon ? alloc_lane(ml.n_elem) : 0xFFFFFFFFu;
  ml.proj_pkey_off = 0xFFFFFFFFu;
  ml.proj_mt_off = 0xFFFFFFFFu;
  ml.proj_eta_off = 0xFFFFFFFFu;
  ml.proj_obs_scale_off = 0xFFFFFFFFu;

  if (ml.is_window_avg) {
    if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
      ml.mf_state_off = alloc_lane(checked_mul_sz(
          static_cast<size_t>(std::max(1, cm.istep)),
          static_cast<size_t>(ml.n_elem), "MonFeatArena win_avg"));
    } else {
      ml.mf_state_off = alloc_lane(checked_mul_sz(
          static_cast<size_t>(ml.n_elem), 2u, "MonFeatArena win_avg"));
    }
  } else if (ml.is_bold) {
    // BoldRegionROI reserves 1 extra frame (vtmp) after interim_istep + hrf_kernel for ROI reduction.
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
    ml.mf_state_off = alloc_lane(bold_elems);
  } else if (ml.is_bw) {
    ml.mf_state_off = alloc_lane(checked_mul_sz(
        12u, static_cast<size_t>(std::max(0, cm.n_space)), "MonFeatArena bw"));
  } else if (ml.is_proj) {
    // Projection monitor packs acc(2*vs), eta(2*vs), philox_key(2), and mt_state(628) inside mf_state_off.
    const size_t vs = checked_mul_sz(
        static_cast<size_t>(std::max(0, cm.n_voi)),
        static_cast<size_t>(std::max(0, cm.n_sensors)), "MonFeatArena proj vs");
    ml.mf_state_off = alloc_lane(checked_add_sz(
        checked_mul_sz(vs, 6u, "MonFeatArena proj"), 630u, "MonFeatArena proj"));
    const uint32_t acc_w = checked_mul3_u32(vs, static_cast<size_t>(B_stride),
                                            2u, "MonFeatArena proj acc_w");
    ml.proj_eta_off = checked_u32(
        checked_add_sz(ml.mf_state_off, acc_w, "proj eta"), "proj eta");
    ml.proj_pkey_off = checked_u32(
        checked_add_sz(ml.proj_eta_off, acc_w, "proj pkey"), "proj pkey");
    ml.proj_mt_off = checked_u32(
        checked_add_sz(ml.proj_pkey_off,
                       checked_mul_sz(2u, static_cast<size_t>(B_stride),
                                      "proj mt"),
                       "proj mt"),
        "proj mt");
    if (ml.has_obs_scale_ov) {
      ml.proj_obs_scale_off = alloc_lane(1u);
    }
  } else {
    ml.mf_state_off = 0xFFFFFFFFu;
  }

  // Patch MonFeatArena offsets into the 48-word monitor descriptor.
  const uint32_t mo = ap.mon_desc_off + static_cast<uint32_t>(mi) * 48u;
  ap.static_words[mo + 42u] = ml.mf_state_off;
  ap.static_words[mo + 45u] = ml.staging_off;
}

/// @brief Lay out `MonFeatArena` online stats, time-series cache, and FC/FCD/order/Welch scratch buffers for one feature slot.
/// @param cfg Sweep configuration.
/// @param B_batch Active rows in the batch.
/// @param B_stride 16-aligned batch row stride.
/// @param slot Feature slot index.
/// @param ap Arena plan updated with feature-slot offsets and descriptor words.
/// @param mf_cur Running `MonFeatArena` word cursor incremented in place.
void layout_mf_feature_slot(const SweepConfig &cfg, uint32_t B_batch,
                            uint32_t B_stride, size_t slot, ArenaPlan &ap,
                            size_t &mf_cur) {
  FeatSlotLayout &fsl = ap.fslots[slot];
  auto alloc_lane = [&](size_t el) {
    return alloc_aligned_lane(mf_cur, el, B_stride, "MonFeatArena");
  };
  auto alloc_flat = [&](size_t w) {
    return alloc_aligned_flat(mf_cur, w, "MonFeatArena");
  };

  // Online Tier-1 stats use B_stride SOA; post-run time-series/scratch buffers are packed flat over B_batch.
  fsl.mf_online_off =
      fsl.has_tier1
          ? alloc_lane(checked_mul_sz(size_t{25u},
                                      static_cast<size_t>(fsl.n_series),
                                      "MonFeatArena online"))
          : 0xFFFFFFFFu;
  const size_t total_ser = checked_mul_sz(static_cast<size_t>(B_batch),
                                          static_cast<size_t>(fsl.n_series),
                                          "MonFeatArena total_ser");
  fsl.mf_ts_off = (fsl.has_order || fsl.has_welch || fsl.has_fc ||
                   fsl.has_fcd || fsl.need_hybrid_host)
                      ? alloc_flat(checked_mul_sz(
                            total_ser, static_cast<size_t>(fsl.w_len),
                            "MonFeatArena ts"))
                      : 0xFFFFFFFFu;
  fsl.mf_order_scratch_off =
      (fsl.has_order && fsl.w_len > 0u)
          ? alloc_flat(checked_mul_sz(
                total_ser,
                checked_add_sz(checked_mul_sz(static_cast<size_t>(fsl.w_len),
                                              2u, "MonFeatArena order"),
                               static_cast<size_t>(
                                   std::max(1, cfg.feature_params.bins)),
                               "MonFeatArena order"),
                "MonFeatArena order"))
          : 0xFFFFFFFFu;
  fsl.mf_psd_off = (fsl.has_welch && fsl.w_len > 0u)
                       ? alloc_flat(checked_mul_sz(
                             total_ser,
                             checked_mul_sz(static_cast<size_t>(fsl.n_freq), 2u,
                                            "MonFeatArena psd"),
                             "MonFeatArena psd"))
                       : 0xFFFFFFFFu;
  const size_t total_grp = checked_mul_sz(static_cast<size_t>(B_batch),
                                          static_cast<size_t>(fsl.n_groups),
                                          "MonFeatArena total_grp");
  fsl.mf_fc_scratch_off =
      (fsl.has_fc && fsl.fc_scratch_stride > 0u)
          ? alloc_flat(checked_mul_sz(total_grp,
                                      static_cast<size_t>(fsl.fc_scratch_stride),
                                      "MonFeatArena fc_scratch"))
          : 0xFFFFFFFFu;
  fsl.mf_fcd_scratch_off =
      (fsl.has_fcd && fsl.fcd_scratch_stride > 0u)
          ? alloc_flat(checked_mul_sz(
                total_grp, static_cast<size_t>(fsl.fcd_scratch_stride),
                "MonFeatArena fcd_scratch"))
          : 0xFFFFFFFFu;
  if (fsl.st_fc_desc_off != 0xFFFFFFFFu) {
    ap.static_words[fsl.st_fc_desc_off + 10u] = fsl.mf_fc_scratch_off;
    ap.static_words[fsl.st_fc_desc_off + 12u] = fsl.mf_fcd_scratch_off;
  }

  const uint32_t fo = ap.feat_slot_desc_off + static_cast<uint32_t>(slot) * 24u;
  ap.static_words[fo + 13u] = fsl.mf_online_off;
  ap.static_words[fo + 14u] = fsl.mf_ts_off;
  ap.static_words[fo + 19u] = fsl.mf_psd_off;
  ap.static_words[fo + 22u] = fsl.mf_order_scratch_off;
}

/// @brief Lay out `OutArena` (monitor traces and fp64 feature outputs) and `FlagsArena` (non-finite + BW poison flags).
/// @param plan Compiled monitor plan.
/// @param cfg Sweep configuration.
/// @param B_batch Active rows in the batch.
/// @param B_stride 16-aligned batch row stride.
/// @param ap Arena plan updated with output and flag offsets.
/// @param out_total_words Output total word count for `OutArena` (minimum 16 words).
/// @param flags_total_words Output total word count for `FlagsArena` (minimum 16 words).
/// @throws std::overflow_error If arena word counts exceed `uint32_t` bounds.
void layout_out_and_flags_arenas(const MonitorPlan &plan,
                                 const SweepConfig &cfg, uint32_t B_batch,
                                 uint32_t B_stride, ArenaPlan &ap,
                                 size_t &out_total_words,
                                 size_t &flags_total_words) {
  size_t out_cur = 0u;
  for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
    MonLayout &ml = ap.mons[mi];
    if (cfg.retain_traces && ml.n_emit > 0u && ml.n_elem > 0u) {
      ml.out_mon_off = alloc_aligned_flat(
          out_cur,
          checked_mul_sz(checked_mul_sz(static_cast<size_t>(B_batch),
                                        static_cast<size_t>(ml.n_emit),
                                        "OutArena mon"),
                         static_cast<size_t>(ml.n_elem), "OutArena mon"),
          "OutArena");
    } else {
      ml.out_mon_off = 0xFFFFFFFFu;
    }
    const uint32_t mo = ap.mon_desc_off + static_cast<uint32_t>(mi) * 48u;
    ap.static_words[mo + 44u] = ml.out_mon_off;
  }

  for (size_t slot = 0; slot < ap.fslots.size(); ++slot) {
    FeatSlotLayout &fsl = ap.fslots[slot];
    for (size_t ei = 0; ei < fsl.entries.size(); ++ei) {
      FeatEntryMeta &em = fsl.entries[ei];
      if (!em.on_gpu || em.row_elems == 0u) {
        em.out_off = 0xFFFFFFFFu;
      } else {
        em.out_off = alloc_aligned_flat(
            out_cur,
            checked_mul_sz(static_cast<size_t>(B_batch),
                           checked_mul_sz(static_cast<size_t>(em.row_elems), 2u,
                                          "OutArena feat"),
                           "OutArena feat"),
            "OutArena");
      }
      ap.static_words[fsl.feat_entry_base + ei * 4u + 1u] = em.out_off;
    }
  }
  // Enforce 32-bit word offset bound and a 16-word (64 B) minimum buffer floor for empty outputs.
  (void)checked_u32(out_cur, "OutArena end");
  out_total_words = std::max<size_t>(out_cur, 16u);

  // FlagsArena reserves [0..B_stride) for per-row had_non_finite, followed by B_stride words per BW monitor.
  size_t flags_cur = static_cast<size_t>(B_stride);
  for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
    MonLayout &ml = ap.mons[mi];
    if (ml.is_bw) {
      ml.bw_pois_off = checked_u32(flags_cur, "FlagsArena bw_pois");
      flags_cur = checked_add_sz(flags_cur, static_cast<size_t>(B_stride),
                                 "FlagsArena bw_pois");
      const uint32_t mo = ap.mon_desc_off + static_cast<uint32_t>(mi) * 48u;
      ap.static_words[mo + 31u] = ml.bw_pois_off;
    } else {
      ml.bw_pois_off = 0xFFFFFFFFu;
    }
  }
  (void)checked_u32(flags_cur, "FlagsArena end");
  flags_total_words = std::max<size_t>(flags_cur, 16u);
}

// ---------------------------------------------------------------------------
// SimArena & MonFeatArena Population Helpers
// ---------------------------------------------------------------------------

/// @brief Pack per-row subnet parameters and derived-data arrays (with sweep overrides) into `SimArena`.
/// @param sn Compiled subnet specification.
/// @param sl Subnet layout with `p_off` and `derived_off`.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep metadata.
/// @param s Subnet index.
/// @param B_stride 16-aligned batch row stride.
/// @param batch_rows Global sweep row indices in this batch.
/// @param sim_dst Host staging buffer for `SimArena`.
void populate_subnet_params_and_derived(
    const CompiledSubnet &sn, const SubnetLayout &sl, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, size_t s, uint32_t B_stride,
    const std::vector<size_t> &batch_rows, uint32_t *sim_dst) {
  const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());
  for (int n = 0; n < sn.n_nodes; ++n) {
    for (int k = 0; k < sn.n_parm; ++k) {
      const size_t elem =
          static_cast<size_t>(n) * sn.n_parm + static_cast<size_t>(k);
      const uint32_t bits = f32_bits(sn.params[elem]);
      for (uint32_t b = 0u; b < B_batch; ++b) {
        sim_dst[sl.p_off + static_cast<uint32_t>(elem) * B_stride + b] = bits;
      }
    }
  }
  for (size_t ov_i : pre.subnet_param_ovs[s]) {
    const SweepOverrideSpec &ov = cfg.overrides[ov_i];
    const int n_beg = (ov.node_idx < 0) ? 0 : ov.node_idx;
    const int n_end = (ov.node_idx < 0) ? sn.n_nodes : (ov.node_idx + 1);
    for (uint32_t b = 0u; b < B_batch; ++b) {
      const uint32_t bits = f32_bits(ov.values[batch_rows[b]]);
      for (int n = n_beg; n < n_end; ++n) {
        const size_t elem = static_cast<size_t>(n) * sn.n_parm +
                            static_cast<size_t>(ov.param_idx);
        sim_dst[sl.p_off + static_cast<uint32_t>(elem) * B_stride + b] = bits;
      }
    }
  }

  if (pre.subnet_has_derived[s] == 0u || sl.derived_off == 0xFFFFFFFFu) return;
  const size_t dsz = static_cast<size_t>(pre.subnet_derived_size[s]);
  for (size_t k = 0; k < sn.derived_data.size(); ++k) {
    const uint32_t bits = f32_bits(sn.derived_data[k]);
    for (uint32_t b = 0u; b < B_batch; ++b) {
      sim_dst[sl.derived_off + static_cast<uint32_t>(k) * B_stride + b] = bits;
    }
  }
  for (size_t ov_i : pre.subnet_derived_ovs[s]) {
    const SweepOverrideSpec &ov = cfg.overrides[ov_i];
    if (ov.values.size() == dsz * static_cast<size_t>(cfg.n_sweep)) {
      for (uint32_t b = 0u; b < B_batch; ++b) {
        const float *src_r = ov.values.data() + batch_rows[b] * dsz;
        for (size_t k = 0; k < dsz; ++k) {
          sim_dst[sl.derived_off + static_cast<uint32_t>(k) * B_stride + b] =
              f32_bits(src_r[k]);
        }
      }
    } else if (ov.values.size() == static_cast<size_t>(cfg.n_sweep) &&
               ov.param_idx >= 0 && static_cast<size_t>(ov.param_idx) < dsz) {
      for (uint32_t b = 0u; b < B_batch; ++b) {
        sim_dst[sl.derived_off +
                static_cast<uint32_t>(ov.param_idx) * B_stride + b] =
            f32_bits(ov.values[batch_rows[b]]);
      }
    }
  }
}

/// @brief Pack per-row stimulus scaling overrides and initial state vectors into `SimArena`.
/// @param sn Compiled subnet specification.
/// @param sl Subnet layout with `stim_scale_off` and `x_off`.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep metadata.
/// @param s Subnet index.
/// @param B_stride 16-aligned batch row stride.
/// @param batch_rows Global sweep row indices in this batch.
/// @param sim_dst Host staging buffer for `SimArena`.
void populate_subnet_stims_and_ic(const CompiledSubnet &sn,
                                  const SubnetLayout &sl,
                                  const SweepConfig &cfg,
                                  const sweep_detail::SweepPrecomputed &pre,
                                  size_t s, uint32_t B_stride,
                                  const std::vector<size_t> &batch_rows,
                                  uint32_t *sim_dst) {
  const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());
  if (!sn.stimuli.empty()) {
    const uint32_t one_bits = f32_bits(1.0f);
    for (size_t st_i = 0; st_i < sn.stimuli.size(); ++st_i) {
      for (uint32_t b = 0u; b < B_batch; ++b) {
        sim_dst[sl.stim_scale_off + static_cast<uint32_t>(st_i) * B_stride +
                b] = one_bits;
      }
    }
    for (size_t ov_i : pre.subnet_stim_ovs[s]) {
      const SweepOverrideSpec &ov = cfg.overrides[ov_i];
      for (uint32_t b = 0u; b < B_batch; ++b) {
        sim_dst[sl.stim_scale_off +
                static_cast<uint32_t>(ov.stim_idx) * B_stride + b] =
            f32_bits(ov.values[batch_rows[b]]);
      }
    }
  }

  const size_t state_sz = static_cast<size_t>(sn.n_svar) *
                          static_cast<size_t>(sn.n_nodes) *
                          static_cast<size_t>(sn.n_modes);
  if (!cfg.initial_states.empty() && s < cfg.initial_states.size() &&
      !cfg.initial_states[s].empty()) {
    if (cfg.initial_states[s].size() == state_sz) {
      const float *ic = cfg.initial_states[s].data();
      for (size_t k = 0; k < state_sz; ++k) {
        const uint32_t bits = f32_bits(ic[k]);
        for (uint32_t b = 0u; b < B_batch; ++b) {
          sim_dst[sl.x_off + static_cast<uint32_t>(k) * B_stride + b] = bits;
        }
      }
    } else {
      for (uint32_t b = 0u; b < B_batch; ++b) {
        const float *ic =
            cfg.initial_states[s].data() + batch_rows[b] * state_sz;
        for (size_t k = 0; k < state_sz; ++k) {
          sim_dst[sl.x_off + static_cast<uint32_t>(k) * B_stride + b] =
              f32_bits(ic[k]);
        }
      }
    }
  }
}

/// @brief Initialize per-row RNG state (Philox keys or MT19937), coloured OU state, and `nsig`/scale overrides in `SimArena`.
/// @param sn Compiled subnet specification.
/// @param sl Subnet layout with noise offsets and constants.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep metadata.
/// @param s Subnet index.
/// @param B_stride 16-aligned batch row stride.
/// @param batch_rows Global sweep row indices in this batch.
/// @param sim_dst Host staging buffer for `SimArena`.
void populate_subnet_noise(const CompiledSubnet &sn, const SubnetLayout &sl,
                           const SweepConfig &cfg,
                           const sweep_detail::SweepPrecomputed &pre, size_t s,
                           uint32_t B_stride,
                           const std::vector<size_t> &batch_rows,
                           uint32_t *sim_dst) {
  if (!sl.noise_active) return;
  const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());
  const size_t nm =
      static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
  const size_t state_sz = static_cast<size_t>(sn.n_svar) * nm;
  const bool has_rseeds = !cfg.row_seeds.empty();
  const bool cfg_crn_active = sweep_detail::is_crn_seed(cfg.seed);

  for (uint32_t b = 0u; b < B_batch; ++b) {
    const sweep_detail::SweepRowSeed rs = sweep_detail::resolve_sweep_row_seed(
        cfg, static_cast<uint64_t>(batch_rows[b]));
    if (sl.eff_rng_kind == RngKind::Philox4x32) {
      const uint64_t p_seed =
          (!has_rseeds && !cfg.has_seed && !rs.crn_active) ? sn.noise.seed
                                                           : rs.base_seed;
      const uint64_t key = tvb::philox4x32_sweep_key(p_seed, rs.eff_row);
      sim_dst[sl.philox_key_off + 0u * B_stride + b] =
          static_cast<uint32_t>(key & 0xFFFFFFFFull);
      sim_dst[sl.philox_key_off + 1u * B_stride + b] =
          static_cast<uint32_t>(key >> 32);
    } else if (sl.eff_rng_kind == RngKind::NumPyMT19937) {
      tvb::NumPyMT19937 mt;
      if (!has_rseeds && !cfg.has_seed && !rs.crn_active &&
          sn.noise.has_mt_state && (cfg.n_sweep == 1 || cfg.shared_noise)) {
        mt.set_state(sn.noise.mt_state);
      } else {
        mt.seed(sweep_detail::mix_mt_seed(rs.base_seed, rs.eff_row,
                                          static_cast<uint64_t>(s),
                                          sn.noise.seed));
      }
      write_mt_state_strided(sim_dst, sl.mt_state_off, B_stride, b,
                             mt.get_state());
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
    for (size_t k = 0; k < state_sz; ++k) {
      const uint32_t base_bits = f32_bits(
          (k < sn.noise.nsig_full.size()) ? sn.noise.nsig_full[k] : 0.0f);
      for (uint32_t b = 0u; b < B_batch; ++b) {
        sim_dst[sl.nsig_w_off + static_cast<uint32_t>(k) * B_stride + b] =
            base_bits;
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
                static_cast<size_t>(sv) * nm +
                static_cast<size_t>(nd) * static_cast<size_t>(sn.n_modes) +
                static_cast<size_t>(md);
            for (uint32_t b = 0u; b < B_batch; ++b) {
              sim_dst[sl.nsig_w_off +
                      static_cast<uint32_t>(flat_idx) * B_stride + b] =
                  f32_bits(ov.values[batch_rows[b]]);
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
      sim_dst[sl.noise_scale_off + b] = f32_bits(sc);
    }
  }
}

/// @brief Pack projection coupling parameters, scaling, conduction-velocity overrides, and recomputed integer delays into `SimArena`.
/// @param net Compiled network IR.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep metadata.
/// @param ap Compiled arena layout plan.
/// @param pi Projection index.
/// @param B_stride 16-aligned batch row stride.
/// @param batch_rows Global sweep row indices in this batch.
/// @param sim_dst Host staging buffer for `SimArena`.
/// @throws std::invalid_argument If a `cv`-overridden delay is non-finite, negative, `>= kMaxHorizon`, or exceeds `max_delay`.
void populate_projection_sim_arena(const CompiledNetwork &net,
                                   const SweepConfig &cfg,
                                   const sweep_detail::SweepPrecomputed &pre,
                                   const ArenaPlan &ap, size_t pi,
                                   uint32_t B_stride,
                                   const std::vector<size_t> &batch_rows,
                                   uint32_t *sim_dst) {
  const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());
  const CompiledProjection &p = net.projections[pi];
  const CompiledSubnet &src = net.subnets[static_cast<size_t>(p.src_subnet)];
  const ProjLayout &pl = ap.projs[pi];

  for (size_t k = 0; k < p.coupling_params.size(); ++k) {
    const uint32_t bits = f32_bits(p.coupling_params[k]);
    for (uint32_t b = 0u; b < B_batch; ++b) {
      sim_dst[pl.cfp_off + static_cast<uint32_t>(k) * B_stride + b] = bits;
    }
  }
  for (size_t ov_i : pre.proj_param_ovs[pi]) {
    const SweepOverrideSpec &ov = cfg.overrides[ov_i];
    for (uint32_t b = 0u; b < B_batch; ++b) {
      sim_dst[pl.cfp_off + static_cast<uint32_t>(ov.param_idx) * B_stride + b] =
          f32_bits(ov.values[batch_rows[b]]);
    }
  }
  const uint32_t base_scale_bits = f32_bits(p.scale);
  for (uint32_t b = 0u; b < B_batch; ++b) {
    sim_dst[pl.scale_off + b] = base_scale_bits;
  }
  for (size_t ov_i : pre.proj_scale_ovs[pi]) {
    const SweepOverrideSpec &ov = cfg.overrides[ov_i];
    for (uint32_t b = 0u; b < B_batch; ++b) {
      sim_dst[pl.scale_off + b] = f32_bits(ov.values[batch_rows[b]]);
    }
  }
  if (!pl.has_cv_ov) return;

  const uint32_t base_cv_bits = f32_bits(p.cv);
  for (uint32_t b = 0u; b < B_batch; ++b) {
    sim_dst[pl.cv_w_off + b] = base_cv_bits;
  }
  for (size_t ov_i : pre.proj_cv_ovs[pi]) {
    const SweepOverrideSpec &ov = cfg.overrides[ov_i];
    for (uint32_t b = 0u; b < B_batch; ++b) {
      sim_dst[pl.cv_w_off + b] = f32_bits(ov.values[batch_rows[b]]);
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
        // Recompute integer delay steps from tract length and per-row conduction velocity, rounding half-to-even.
        const double dm = static_cast<double>(p.lengths[nz]) /
                          (static_cast<double>(cv_val) * src.dt);
        if (!std::isfinite(dm) || dm < 0.0 ||
            dm >= static_cast<double>(kMaxHorizon)) {
          throw std::invalid_argument(
              "populate_sim_proj: computed delay out of supported range");
        }
        d = round_delay_steps_nearest(dm);
        if (h_cap == 0u || d > max_delay) {
          throw std::invalid_argument(
              "populate_sim_proj: computed delay exceeds ring buffer max_delay");
        }
      }
      sim_dst[pl.idelays_w_off + static_cast<uint32_t>(nz) * B_stride + b] = d;
    }
  }
}

/// @brief Initialize initial coloured observation-noise OU `eta` values for one projection monitor row.
/// @param cm Compiled monitor specification.
/// @param ml Monitor layout with `proj_eta_off` and `proj_mt_off`.
/// @param B_stride 16-aligned batch row stride.
/// @param b Batch row index in `[0, B_batch)`.
/// @param reseed_proj Whether the row uses a per-row/reseeded RNG state.
/// @param ignore_init_eta Whether explicit `obsnoise.init_eta` must be ignored due to reseeding/CRN.
/// @param pkey Resolved 64-bit Philox key for row `b`.
/// @param mt Mersenne Twister instance updated when `eff_obs_rng == NumPyMT19937`.
/// @param mf_dst Host staging buffer for `MonFeatArena`.
void init_proj_monitor_eta(const CompiledMonitor &cm, const MonLayout &ml,
                           uint32_t B_stride, uint32_t b, bool reseed_proj,
                           bool ignore_init_eta, uint64_t pkey,
                           tvb::NumPyMT19937 &mt, uint32_t *mf_dst) {
  if (!(cm.obsnoise.ntau > 0.0 && cm.n_sensors > 0 && cm.n_voi > 0)) return;
  const size_t ns_sz = static_cast<size_t>(cm.n_sensors);
  const size_t nv_sz = static_cast<size_t>(cm.n_voi);
  const size_t vs = ns_sz * nv_sz;
  const bool allow_init_eta = (!reseed_proj) || (!ignore_init_eta);

  if (allow_init_eta && cm.obsnoise.init_eta.size() == vs) {
    for (size_t idx_sv = 0; idx_sv < vs; ++idx_sv) {
      write_f64_words(&mf_dst[ml.proj_eta_off +
                              (static_cast<uint32_t>(idx_sv) * B_stride + b) *
                                  2u],
                      cm.obsnoise.init_eta[idx_sv]);
    }
    return;
  }
  if (allow_init_eta && cm.obsnoise.init_eta.size() == ns_sz) {
    for (size_t s_i = 0; s_i < ns_sz; ++s_i) {
      for (size_t v_i = 0; v_i < nv_sz; ++v_i) {
        const size_t idx_sv = s_i * nv_sz + v_i;
        write_f64_words(
            &mf_dst[ml.proj_eta_off +
                    (static_cast<uint32_t>(idx_sv) * B_stride + b) * 2u],
            cm.obsnoise.init_eta[s_i]);
      }
    }
    return;
  }

  std::vector<double> sens_eta(ns_sz, 0.0);
  if (ml.eff_obs_rng == RngKind::Philox4x32) {
    mon_detail::fill_philox_normals_f64(sens_eta.data(), ns_sz, pkey,
                                        ~uint64_t{0},
                                        0x80000000u | cm.monitor_idx);
  } else {
    mt.fill_normals_f64(sens_eta.data(), ns_sz);
    write_mt_state_strided(mf_dst, ml.proj_mt_off, B_stride, b, mt.get_state());
  }
  for (int s_i = 0; s_i < cm.n_sensors; ++s_i) {
    const double ev = sens_eta[static_cast<size_t>(s_i)];
    for (int v_i = 0; v_i < cm.n_voi; ++v_i) {
      const uint32_t idx_sv = static_cast<uint32_t>(s_i * cm.n_voi + v_i);
      write_f64_words(
          &mf_dst[ml.proj_eta_off + (idx_sv * B_stride + b) * 2u], ev);
    }
  }
}

/// @brief Initialize observation-noise scale overrides, RNG state, and OU `eta` for a projection monitor.
/// @param cm Compiled monitor specification.
/// @param ml Monitor layout.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep metadata.
/// @param mi Monitor index.
/// @param B_stride 16-aligned batch row stride.
/// @param batch_rows Global sweep row indices in this batch.
/// @param mf_dst Host staging buffer for `MonFeatArena`.
void populate_proj_monitor_obsnoise(const CompiledMonitor &cm,
                                    const MonLayout &ml,
                                    const SweepConfig &cfg,
                                    const sweep_detail::SweepPrecomputed &pre,
                                    size_t mi, uint32_t B_stride,
                                    const std::vector<size_t> &batch_rows,
                                    uint32_t *mf_dst) {
  const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());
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
    const bool reseed_proj =
        has_rseeds || !cfg.shared_noise || has_cfg_seed || rs.crn_active;
    const bool ignore_init_eta = has_rseeds || has_cfg_seed || rs.crn_active;
    uint64_t pkey = 0u;
    tvb::NumPyMT19937 mt;
    if (ml.eff_obs_rng == RngKind::Philox4x32) {
      if (!reseed_proj) {
        pkey = cm.obsnoise.seed;
      } else if (has_rseeds || has_cfg_seed || rs.crn_active) {
        pkey = tvb::philox4x32_sweep_key(
            rs.base_seed,
            (cm.obsnoise.seed ^ rs.eff_row) ^ (static_cast<uint64_t>(mi) << 32));
      } else {
        pkey = tvb::philox4x32_sweep_key(cm.obsnoise.seed, row);
      }
      mf_dst[ml.proj_pkey_off + 0u * B_stride + b] =
          static_cast<uint32_t>(pkey & 0xFFFFFFFFull);
      mf_dst[ml.proj_pkey_off + 1u * B_stride + b] =
          static_cast<uint32_t>(pkey >> 32);
    } else if (ml.eff_obs_rng == RngKind::NumPyMT19937) {
      if (!reseed_proj ||
          (!has_rseeds && !has_cfg_seed && !rs.crn_active &&
           cm.obsnoise.has_mt_state && (cfg.n_sweep == 1 || cfg.shared_noise))) {
        if (cm.obsnoise.has_mt_state) {
          mt.set_state(cm.obsnoise.mt_state);
        } else {
          mt.seed(sweep_detail::mix_mt_seed(cm.obsnoise.seed, 0u,
                                            static_cast<uint64_t>(mi), 0u));
        }
      } else if (has_rseeds || has_cfg_seed || rs.crn_active) {
        mt.seed(sweep_detail::mix_mt_seed(rs.base_seed, rs.eff_row,
                                          static_cast<uint64_t>(mi),
                                          cm.obsnoise.seed));
      } else {
        mt.seed(sweep_detail::mix_mt_seed(cm.obsnoise.seed, row,
                                          static_cast<uint64_t>(mi), 0u));
      }
      write_mt_state_strided(mf_dst, ml.proj_mt_off, B_stride, b,
                             mt.get_state());
    }
    init_proj_monitor_eta(cm, ml, B_stride, b, reseed_proj, ignore_init_eta,
                          pkey, mt, mf_dst);
  }
}

// ---------------------------------------------------------------------------
// Scatter Helpers
// ---------------------------------------------------------------------------

/// @brief Copy retained float32 monitor traces from `OutArena` into `SweepResult::monitor_outputs`.
/// @param plan Compiled monitor plan.
/// @param ap Arena layout plan.
/// @param batch_rows Global sweep row indices executed in this batch.
/// @param out_src Readback `OutArena` buffer.
/// @param result Destination `SweepResult`.
void scatter_monitor_traces(const MonitorPlan &plan, const ArenaPlan &ap,
                            const std::vector<size_t> &batch_rows,
                            const uint32_t *out_src, SweepResult &result) {
  const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());
  for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
    const MonLayout &ml = ap.mons[mi];
    if (ml.out_mon_off == 0xFFFFFFFFu || ml.n_emit == 0u || ml.n_elem == 0u) {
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

/// @brief Decode fp64 (`u32x2`) GPU feature outputs from `OutArena` into `slot_feats` and mirror slot 0 into `result.features`.
/// @param slot Feature slot index.
/// @param fsl Feature slot layout.
/// @param batch_rows Global sweep row indices executed in this batch.
/// @param out_src Readback `OutArena` buffer.
/// @param slot_feats Destination feature output vector for `slot`.
/// @param result Destination `SweepResult` (updated for `slot == 0`).
void scatter_gpu_slot_features(size_t slot, const FeatSlotLayout &fsl,
                               const std::vector<size_t> &batch_rows,
                               const uint32_t *out_src,
                               std::vector<SweepFeatureOutput> &slot_feats,
                               SweepResult &result) {
  const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());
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
        // Reassemble little-endian u32x2 fp64 words written by GPU feature reduction shaders.
        dst[e] = read_f64_words(
            src_w + (static_cast<size_t>(b) * row_elems + e) * 2u);
      }
      if (slot == 0u && em.fi < result.features.size()) {
        std::memcpy(result.features[em.fi].data.data() + g_row * row_elems, dst,
                    row_elems * sizeof(double));
      }
    }
  }
}

/// @brief Compute host-fallback features from GPU-cached monitor time series in `MonFeatArena`.
/// @param slot Feature slot index.
/// @param fsl Feature slot layout.
/// @param plan Compiled monitor plan.
/// @param cfg Sweep configuration.
/// @param pre Precomputed sweep metadata.
/// @param batch_rows Global sweep row indices executed in this batch.
/// @param mf_src Readback `MonFeatArena` buffer (`nullptr` if unavailable).
/// @param slot_feats Destination feature output vector for `slot`.
/// @param result Destination `SweepResult` (updated for `slot == 0`).
void scatter_hybrid_slot_features(size_t slot, const FeatSlotLayout &fsl,
                                  const MonitorPlan &plan,
                                  const SweepConfig &cfg,
                                  const sweep_detail::SweepPrecomputed &pre,
                                  const std::vector<size_t> &batch_rows,
                                  const uint32_t *mf_src,
                                  std::vector<SweepFeatureOutput> &slot_feats,
                                  SweepResult &result) {
  std::vector<std::string> hybrid_names;
  std::vector<size_t> hybrid_fis;
  for (const FeatEntryMeta &em : fsl.entries) {
    if (!em.on_gpu) {
      hybrid_names.push_back(pre.unique_feature_names[em.fi]);
      hybrid_fis.push_back(em.fi);
    }
  }
  if (hybrid_names.empty()) return;

  const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());
  const size_t n_series = static_cast<size_t>(fsl.n_series);
  const CompiledMonitor &fm = plan.monitors[fsl.mi];
  const auto &mtimes = pre.mon_times[fsl.mi];
  const double *times_ptr =
      (mtimes.empty() || fsl.w_len == 0u ||
       static_cast<size_t>(fsl.w_start) >= mtimes.size())
          ? nullptr
          : (mtimes.data() + fsl.w_start);
  const float *ts_base =
      (mf_src != nullptr && fsl.mf_ts_off != 0xFFFFFFFFu && fsl.w_len > 0u)
          ? reinterpret_cast<const float *>(mf_src + fsl.mf_ts_off)
          : nullptr;
  const size_t row_ts_stride = n_series * static_cast<size_t>(fsl.w_len);

  for (uint32_t b = 0u; b < B_batch; ++b) {
    const size_t g_row = batch_rows[b];
    const float *row_ts_ptr =
        (ts_base != nullptr) ? (ts_base + static_cast<size_t>(b) * row_ts_stride)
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

}  // namespace

// ---------------------------------------------------------------------------
// ArenaPlan Methods
// ---------------------------------------------------------------------------

/// @brief Pack immutable static descriptor tables and estimate per-row arena sizes.
void ArenaPlan::build_static(const CompiledNetwork &net,
                             const MonitorPlan &plan, const SweepConfig &cfg,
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

  reserve_static_descriptor_tables(*this, n_sn, n_proj, n_mon, n_fslots);

  uint32_t stim_cursor = 0u;
  for (size_t s = 0; s < n_sn; ++s) {
    const CompiledSubnet &sn = net.subnets[s];
    SubnetLayout &sl = subnets[s];
    sl.H_cap = pre.eff_H_cap.empty() ? sn.H_cap : pre.eff_H_cap[s];
    sl.stim_start_idx = stim_cursor;
    pack_subnet_noise_static(sn, pre, s, sl, static_words);
    pack_subnet_masks_and_surface(sn, sl, static_words);
    pack_subnet_lc_static(sn, sl, static_words);
    pack_subnet_stims_static(sn, s, stim_desc_off, stim_cursor, sl,
                             static_words);
  }

  for (size_t pi = 0; pi < n_proj; ++pi) {
    pack_projection_static(net, pre, pi, *this);
  }

  compute_fastpath_and_first_touch(net, pre, *this);

  for (size_t mi = 0; mi < n_mon; ++mi) {
    pack_monitor_static(net, plan, cfg, pre, mi, *this);
  }

  has_hybrid_host_feats = false;
  for (size_t slot = 0; slot < n_fslots; ++slot) {
    pack_feature_slot_static(plan, cfg, pre, slot, *this);
  }

  estimate_sim_lane_words(net, pre, *this);
  estimate_mf_and_out_words(plan, cfg, pre, *this);
}

/// @brief Compute batch-sized `SimArena`, `MonFeatArena`, `OutArena`, and `FlagsArena` layouts.
void ArenaPlan::layout_batch_arenas(
    const CompiledNetwork &net, const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, uint32_t B_batch,
    uint32_t B_stride, size_t &sim_total_words, size_t &mf_total_words,
    size_t &out_total_words, size_t &flags_total_words,
    size_t *mf_init_words_out) {
  size_t sim_cur = 0u;
  for (size_t s = 0; s < net.subnets.size(); ++s) {
    layout_sim_subnet(net, pre, s, B_stride, *this, sim_cur);
  }
  for (size_t pi = 0; pi < net.projections.size(); ++pi) {
    layout_sim_proj(net, pi, B_stride, *this, sim_cur);
  }
  (void)checked_u32(sim_cur, "SimArena end");
  sim_total_words = std::max<size_t>(sim_cur, 16u);

  size_t mf_cur = 0u;
  for (size_t mi = 0; mi < plan.monitors.size(); ++mi) {
    layout_mf_monitor(plan.monitors[mi], pre, mi, B_stride, *this, mf_cur);
  }
  if (mf_init_words_out != nullptr) {
    // Capture monitor-state prefix length so host only uploads initialized monitor state, leaving feature scratch zeroed on GPU.
    *mf_init_words_out = mf_cur;
  }
  for (size_t slot = 0; slot < fslots.size(); ++slot) {
    layout_mf_feature_slot(cfg, B_batch, B_stride, slot, *this, mf_cur);
  }
  (void)checked_u32(mf_cur, "MonFeatArena end");
  mf_total_words = std::max<size_t>(mf_cur, 16u);

  layout_out_and_flags_arenas(plan, cfg, B_batch, B_stride, *this,
                              out_total_words, flags_total_words);
}

// ---------------------------------------------------------------------------
// Auto-Batch Sizing
// ---------------------------------------------------------------------------

/// @brief Halve candidate batch size until all arenas satisfy device SSBO/allocation limits and 70% VRAM budget.
void compute_auto_batch_cap(
    const CompiledNetwork &net, const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, const ArenaPlan &ap,
    uint32_t max_rows, uint64_t max_ssbo_range, uint64_t max_alloc_size,
    uint64_t dev_local_bytes, uint32_t &b_batch_out, uint32_t &b_stride_out) {
  // Clamp probe start to 4096 rows and enforce at least a 64 MiB VRAM budget floor.
  uint32_t cap = std::max<uint32_t>(1u, std::min<uint32_t>(max_rows, 4096u));
  const uint64_t eff_ssbo = max_ssbo_range > 0u ? max_ssbo_range : UINT64_MAX;
  const uint64_t eff_alloc = max_alloc_size > 0u ? max_alloc_size : UINT64_MAX;
  const uint64_t min_sb_limit =
      std::max<uint64_t>(64ull, std::min(eff_ssbo, eff_alloc));
  const uint64_t vram_budget = static_cast<uint64_t>(
      std::max<double>(64.0 * 1024.0 * 1024.0,
                       0.70 * static_cast<double>(dev_local_bytes)));
  const uint64_t st_bytes = std::max<uint64_t>(
      static_cast<uint64_t>(ap.static_words.size()) * sizeof(uint32_t), 64ull);

  ArenaPlan probe_ap = ap;
  auto fits_limits = [&](uint32_t b) -> bool {
    try {
      // Round stride up to a 16-row warp/SIMD alignment boundary and reject word-offset overflows.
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

/// @brief Pack initial subnet states, parameters, stimuli, noise RNGs, and projection delays into `SimArena`.
void populate_sim_arena(
    const CompiledNetwork &net, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, const ArenaPlan &ap,
    uint32_t B_stride, const std::vector<size_t> &batch_rows,
    uint32_t *sim_dst) {
  for (size_t s = 0; s < net.subnets.size(); ++s) {
    const CompiledSubnet &sn = net.subnets[s];
    const SubnetLayout &sl = ap.subnets[s];
    populate_subnet_params_and_derived(sn, sl, cfg, pre, s, B_stride,
                                       batch_rows, sim_dst);
    populate_subnet_stims_and_ic(sn, sl, cfg, pre, s, B_stride, batch_rows,
                                 sim_dst);
    populate_subnet_noise(sn, sl, cfg, pre, s, B_stride, batch_rows, sim_dst);
  }
  for (size_t pi = 0; pi < net.projections.size(); ++pi) {
    populate_projection_sim_arena(net, cfg, pre, ap, pi, B_stride, batch_rows,
                                  sim_dst);
  }
}

/// @brief Initialize Balloon-Windkessel resting states and projection monitor observation noise in `MonFeatArena`.
void populate_mon_feat_arena(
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
      // Initialize Balloon-Windkessel state variables (f_in, v, q) at slots 1, 2, 3 to 1.0 (s remains 0.0 at slot 0).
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
      populate_proj_monitor_obsnoise(cm, ml, cfg, pre, mi, B_stride, batch_rows,
                                     mf_dst);
    }
  }
}

// ---------------------------------------------------------------------------
// Command-Tape Recorder
// ---------------------------------------------------------------------------

namespace detail {

/// @brief Stateful helper that records chunked GPU command tapes for a single sweep batch.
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
  std::vector<uint32_t> subnet_pids;

  /// @brief Resolve static or dynamic `ExprVm` pipeline IDs for every subnet in `net`.
  /// @throws std::runtime_error If a subnet's `model_id` has neither a static pipeline nor an `ExprProgram`.
  void init_subnet_pids() {
    out.dynamic_expr_models.clear();
    subnet_pids.resize(net.subnets.size(), 0u);
    for (size_t s = 0u; s < net.subnets.size(); ++s) {
      const CompiledSubnet &sn = net.subnets[s];
      const int32_t static_pid = sweep_model_id_to_pid(sn.model_id);
      if (static_pid >= 0) {
        subnet_pids[s] = static_cast<uint32_t>(static_pid);
        continue;
      }
      if (sn.model_id >= kFirstDynamicCustomModelId) {
        const auto expr_prog =
            sn.expr_program
                ? sn.expr_program
                : ModelRegistry::instance().find_expr_program(sn.model_id);
        if (expr_prog != nullptr) {
          const uint64_t phash = expr_prog->structural_hash();
          uint32_t found_pid = UINT32_MAX;
          // Deduplicate identical custom ExprPrograms within this batch by signature and structural hash.
          for (const auto &dm : out.dynamic_expr_models) {
            if (dm.model_id == sn.model_id && dm.n_svar == sn.n_svar &&
                dm.n_cvar == sn.n_cvar && dm.n_parm == sn.n_parm &&
                dm.n_lc_channels == sn.n_lc_channels &&
                dm.program_hash == phash) {
              found_pid = dm.pid;
              break;
            }
          }
          if (found_pid == UINT32_MAX) {
            // Assign dynamic pipeline IDs consecutively above static kNumSweepPipelines.
            found_pid = kNumSweepPipelines +
                        static_cast<uint32_t>(out.dynamic_expr_models.size());
            out.dynamic_expr_models.push_back(DynamicExprModelInfo{
                found_pid, sn.model_id, sn.n_svar, sn.n_cvar, sn.n_parm,
                sn.n_lc_channels, phash, expr_prog});
          }
          subnet_pids[s] = found_pid;
          continue;
        }
      }
      throw std::runtime_error("SweepTapeRecorder: unsupported model_id " +
                               std::to_string(sn.model_id));
    }
  }

  /// @brief Finalize the active `GpuChunkTape` (if non-empty) and reset barrier state.
  void flush_chunk() {
    if (cur_chunk.n_cmds > 0u) {
      out.chunks.push_back(std::move(cur_chunk));
      cur_chunk = GpuChunkTape{};
    }
    barrier_pending = false;
  }

  /// @brief Mark a memory barrier to attach to the next emitted compute dispatch in the current chunk.
  void compute_barrier() {
    if (cur_chunk.n_cmds > 0u) {
      barrier_pending = true;
    }
  }

  /// @brief Append one compute dispatch with packed 64-byte push constants to the command tape.
  /// @param pid Pipeline ID (static `[0, kNumSweepPipelines)` or dynamic `>= kNumSweepPipelines`).
  /// @param pc Push-constant payload for the dispatch.
  /// @param wg_x Requested X workgroup count (`0` is a no-op; clamped to `min(max_wg_x, 65535)`).
  /// @throws std::runtime_error If `pid` exceeds registered static + dynamic pipelines.
  void emit_pid(uint32_t pid, const PushConstants &pc, uint32_t wg_x) {
    if (wg_x == 0u) return;
    const uint32_t max_valid_pid =
        kNumSweepPipelines +
        static_cast<uint32_t>(out.dynamic_expr_models.size());
    if (pid >= max_valid_pid) {
      throw std::runtime_error("SweepTapeRecorder: invalid pipeline id " +
                               std::to_string(pid));
    }
    if (cur_chunk.n_cmds >= kMaxCmdsPerChunk) {
      flush_chunk();
    }
    // Clamp workgroups to hardware X-dimension limit (capped at 65535 for Vulkan/WebGPU portability).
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
    if (pid < kNumSweepPipelines) {
      out.used_pids_mask |= (uint64_t{1} << pid);
    }
  }

  /// @brief Dispatch a core sweep shader using 64-thread workgroups (`ceil(total_threads / 64)`).
  /// @param core_id Core shader pipeline ID.
  /// @param pc Push-constant payload.
  /// @param total_threads Total logical thread count across `(elements * B_batch)`.
  void dispatch_core(uint32_t core_id, const PushConstants &pc,
                     uint32_t total_threads) {
    if (total_threads == 0u) return;
    const uint32_t wg_x =
        (total_threads / 64u) + (((total_threads & 63u) != 0u) ? 1u : 0u);
    emit_pid(core_id, pc, wg_x);
  }

  /// @brief Dispatch a core sweep shader with an explicit workgroup count.
  /// @param core_id Core shader pipeline ID.
  /// @param pc Push-constant payload.
  /// @param num_wg Explicit workgroup count along X.
  void dispatch_core_workgroups(uint32_t core_id, const PushConstants &pc,
                                uint32_t num_wg) {
    emit_pid(core_id, pc, num_wg);
  }

  /// @brief Return the resolved pipeline ID for subnet `s`.
  /// @param s Subnet index.
  /// @return Pipeline ID in `subnet_pids`.
  uint32_t subnet_pid(size_t s) const { return subnet_pids[s]; }

  /// @brief Dispatch a standard `dfun` model evaluation kernel for subnet `s` and integration stage `stage`.
  /// @param s Subnet index.
  /// @param stage Integration stage index (passed in `pc.idx1`).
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

  /// @brief Dispatch a fused 1-step (`stage == 10`) or 2-step (`stage == 11`) Heun model kernel for subnet `s`.
  /// @param s Subnet index.
  /// @param stage Fused stage code (`10` for 1-step, `11` for 2-step).
  /// @param ring_slot0 Base delay-ring slot index for step 0.
  /// @param step0 1-based step counter for Philox RNG keying.
  /// @param c0_base `SimArena` coupling offset for step 0.
  /// @param c1_base `SimArena` coupling offset for step 1 (when `stage == 11`).
  /// @param write_mid_xi Whether to write the midpoint `xi` state (used by Mode B window-average monitors).
  /// @param noise_active Whether additive Philox noise is enabled for this subnet.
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

  /// @brief Record a dispatch clearing a subnet's coupling buffer (`c` or `post_c`).
  /// @param s Target subnet index.
  /// @param post_c If `true`, zero `post_c_off` instead of `c_off`.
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

  /// @brief Record a dispatch copying a subnet's `c` buffer to `pre_c` or `post_c` for afferent monitors.
  /// @param s Subnet index.
  /// @param to_post_c If `true`, copy to `post_c_off`; otherwise copy to `pre_c_off`.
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

  /// @brief Record general projection evaluation (ROI pooling, pre-sigmoidal or CSR coupling, and ROI expansion).
  /// @param pi Projection index.
  /// @param t_abs_cur Current global base step index.
  /// @param stage2 `true` during second-stage `PerStage` coupling evaluation.
  /// @param write_post_c `true` when writing post-step coupling for afferent monitors.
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
    // Compute ring base slot and linear interpolation weight for multirate inter-subnet projections.
    if (stage2) {
      base_slot = static_cast<uint32_t>(t_abs_cur & Hm1);
    } else if (mr_interp) {
      base_slot = static_cast<uint32_t>(((t1 - 1u) / Ksrc) & Hm1);
      mr_alpha =
          static_cast<float>((t1 - 1u) % Ksrc) / static_cast<float>(Ksrc);
    } else {
      // MosaicLegacy with Ksrc > 1 steps intra-subnet history slot by (t1 / Ksrc - 2).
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
      dispatch_core(1u, pcr,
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
                3u, p1, checked_mul_u32(nm_tgt, B_batch, "presig classic p1"));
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

  /// @brief Record coupling-slot stimulus dispatches for subnet `s` at step `t_abs_cur`.
  /// @param s Subnet index.
  /// @param t_abs_cur Current global step index.
  /// @param stim_step_cur Current discrete stimulus step index.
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

  /// @brief Record coalesced fast-path CSR projections (1-step or fused 2-step) with first-touch overwrite and minimal barriers.
  /// @param t_abs_cur Current global base step index.
  /// @param two_step If `true`, invoke 2-step CSR kernel (`u0 = 4u`) computing `c` and `c2` together.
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
        // Only insert a compute barrier when another projection already wrote (tgt_i, tcv) since the last barrier.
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

  /// @brief Record clearing of the state-derivative stimulus accumulator `stim_dx` for subnet `s`.
  /// @param s Subnet index.
  /// @param emit_barrier Whether to emit a compute barrier after the dispatch.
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

  /// @brief Record state-derivative stimulus evaluations into `stim_dx` for subnet `s`.
  /// @param s Subnet index.
  /// @param sub_step Current subnet sub-step counter (for continuous-time stimuli).
  /// @param stim_step_cur Current discrete stimulus step counter.
  /// @param emit_final_barrier Whether to emit a trailing barrier if any stimulus ran.
  /// @return `true` if at least one active state-derivative stimulus was dispatched.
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

  /// @brief Zero `stim_dx` and apply all state-derivative stimuli for subnet `s`.
  /// @param s Subnet index.
  /// @param sub_step Current subnet sub-step counter.
  /// @param stim_step_cur Current discrete stimulus step counter.
  /// @return `true` if at least one state-derivative stimulus was active.
  bool record_state_deriv_stimuli(size_t s, uint64_t sub_step,
                                  uint64_t stim_step_cur) {
    if (!ap.subnets[s].has_sd_stim) return false;
    record_zero_sd_stim(s, /*emit_barrier=*/true);
    return record_apply_sd_stimuli(s, sub_step, stim_step_cur,
                                   /*emit_final_barrier=*/true);
  }

  /// @brief Record local-coupling CSR evaluation for subnet `s` from `x` (`read_xi=false`) or `xi` (`read_xi=true`).
  /// @param s Subnet index.
  /// @param read_xi Whether to read the predictor state `xi` instead of `x`.
  /// @param emit_barrier Whether to emit a trailing compute barrier.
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

  /// @brief Record stochastic noise generation or MT19937 state advance for subnet `s`.
  /// @param s Subnet index.
  /// @param step_ctr 64-bit step counter passed to Philox4x32.
  /// @param op `NoiseGen` operation code (`0` = generate step noise, `1` = init OU eta, `2` = advance MT).
  /// @param emit_barrier Whether to emit a trailing compute barrier.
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

  /// @brief Record one integration-stage update (`IntegrateStage`, pid 7) for subnet `s`.
  /// @param s Subnet index.
  /// @param op Integrator stage opcode.
  /// @param use_noise Whether to fold noise into the update.
  /// @param use_sd Whether to add state-derivative stimuli `stim_dx`.
  /// @param emit_barrier Whether to emit a trailing compute barrier.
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

  /// @brief Record pushing subnet `s`'s current history coupling variables (ROI-pooled if needed) into ring slot `slot`.
  /// @param s Subnet index.
  /// @param slot Circular ring buffer slot index (`< H_cap`).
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

  /// @brief Record one full simulation step under `CouplingStageMode::OncePerStep` (supporting multirate `sn.K`).
  /// @param t_abs_cur Current global step index.
  /// @param stim_step_cur Current discrete stimulus step index.
  /// @param subnet_steps Per-subnet completed step counters updated in place.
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
        const bool has_sd =
            record_state_deriv_stimuli(s, subnet_steps[s], stim_step_cur);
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

  /// @brief Record one full simulation step under `CouplingStageMode::PerStage` (re-evaluating coupling before Heun corrector).
  /// @param t_abs_cur Current global step index.
  /// @param stim_step_cur Current discrete stimulus step index.
  /// @param subnet_steps Per-subnet completed step counters updated in place.
  void record_step_per_stage(uint64_t t_abs_cur, uint64_t stim_step_cur,
                             std::vector<uint64_t> &subnet_steps) {
    const size_t n_sn = net.subnets.size();
    const uint64_t t1 = t_abs_cur + 1u;
    std::vector<uint8_t> has_sd(n_sn, 0u);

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

  /// @brief Update online feature accumulators / time-series cache when emit index `e_idx` lies within `[w_start, w_end)`.
  /// @param mi Monitor index.
  /// @param e_idx Emitted sample index for monitor `mi`.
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

  /// @brief Monitor execution strategy across a fused 2-step simulation block
  ///        (`ModeA_SkipMid` skips midpoint `xi`, `ModeB_WinAvg2Step` writes midpoint
  ///        `xi` for 2-step window-average accumulation, `ModeC_Split` runs two
  ///        1-step fused dispatches with monitor ticks between them).
  enum class TwoStepMonMode { ModeA_SkipMid, ModeB_WinAvg2Step, ModeC_Split };

  /// @brief Classify how monitors can be evaluated around a fused 2-step simulation block starting at `t_abs_cur`.
  /// @param t_abs_cur Starting global step index of the 2-step block.
  /// @param m_steps Current monitor sample step counts.
  /// @param accum_cnt Current window-average accumulation counts.
  /// @return Selected `TwoStepMonMode` for the pair of steps `[t_abs_cur, t_abs_cur + 1]`.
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
          cm.cadence_K == 1u && (accum_cnt[mi] + 1) < std::max(1, cm.istep)) {
        has_winavg_2step = true;
        continue;
      }
      return TwoStepMonMode::ModeC_Split;
    }
    return has_winavg_2step ? TwoStepMonMode::ModeB_WinAvg2Step
                            : TwoStepMonMode::ModeA_SkipMid;
  }

  /// @brief Advance `m_steps` for point monitors on the skipped midpoint step in `ModeA_SkipMid`.
  /// @param t1 1-based step index of the skipped midpoint step (`t_abs_cur + 1`).
  /// @param m_steps Monitor step counters updated in place.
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

  /// @brief Record one monitor sampling/accumulation/emission tick for monitor `mi`.
  /// @param mi Monitor index.
  /// @param m_steps Per-monitor step counters updated in place.
  /// @param accum_cnt Per-monitor window/HRF accumulation counters updated in place.
  /// @param bw_drive_cnt Per-monitor Balloon-Windkessel drive sub-step counters.
  /// @param bw_endpoints Per-monitor Balloon-Windkessel integration endpoint counters.
  /// @param proj_philox_step Per-monitor projection observation-noise Philox step counters.
  /// @param emit_cursor Per-monitor output emission index cursors.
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

  /// @brief Record 2-step fused window-average updates (`ModeB_WinAvg2Step`) plus cadence ticks at `t_abs_cur + 2`.
  /// @param t_abs_cur Starting global step index of the 2-step block.
  /// @param m_steps Per-monitor step counters updated in place.
  /// @param accum_cnt Per-monitor accumulation counters updated in place.
  /// @param bw_drive_cnt Per-monitor Balloon-Windkessel drive counters.
  /// @param bw_endpoints Per-monitor Balloon-Windkessel endpoint counters.
  /// @param proj_philox_step Per-monitor projection Philox counters.
  /// @param emit_cursor Per-monitor output emission cursors.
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

  /// @brief Record post-step afferent projections (if needed) and tick all monitors active at `t_abs_cur + 1`.
  /// @param t_abs_cur Current global step index.
  /// @param m_steps Per-monitor step counters updated in place.
  /// @param accum_cnt Per-monitor accumulation counters updated in place.
  /// @param bw_drive_cnt Per-monitor Balloon-Windkessel drive counters.
  /// @param bw_endpoints Per-monitor Balloon-Windkessel endpoint counters.
  /// @param proj_philox_step Per-monitor projection Philox counters.
  /// @param emit_cursor Per-monitor output emission cursors.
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

  /// @brief Flush partial trailing samples for `WindowAverage` monitors configured with `flush_partial_tail`.
  /// @param accum_cnt Remaining accumulated sample counts per monitor.
  /// @param emit_cursor Per-monitor output emission cursors incremented on flush.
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

  /// @brief Record end-of-simulation feature finalization kernels (Tier-1, order stats, Welch PSD, FC, and FCD).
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

  /// @brief Record initial coloured-noise OU `eta` draws and history ring-buffer prefill dispatches.
  void record_init_noise_and_ring() {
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
  }

  /// @brief Record a fused 2-step simulation and monitor block starting at `t_abs`.
  /// @param t_abs Starting global step index.
  /// @param subnet_steps Per-subnet step counters updated in place.
  /// @param mon_m_step Per-monitor step counters.
  /// @param mon_accum_cnt Per-monitor accumulation counters.
  /// @param mon_bw_drive_cnt Per-monitor Balloon-Windkessel drive counters.
  /// @param mon_bw_endpoints Per-monitor Balloon-Windkessel endpoint counters.
  /// @param mon_proj_philox_step Per-monitor projection Philox counters.
  /// @param mon_emit_cursor Per-monitor output emission cursors.
  void record_2step_block(uint64_t t_abs, std::vector<uint64_t> &subnet_steps,
                          std::vector<uint64_t> &mon_m_step,
                          std::vector<int> &mon_accum_cnt,
                          std::vector<int> &mon_bw_drive_cnt,
                          std::vector<int> &mon_bw_endpoints,
                          std::vector<uint64_t> &mon_proj_philox_step,
                          std::vector<int> &mon_emit_cursor) {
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
                             sl.c_off, sl.c2_off, write_mid, sl.noise_active);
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
      return;
    }

    for (int sub = 0; sub < 2; ++sub) {
      const uint64_t t_sub = t_abs + static_cast<uint64_t>(sub);
      for (size_t s = 0; s < net.subnets.size(); ++s) {
        const SubnetLayout &sl = ap.subnets[s];
        const uint32_t rslot0 =
            static_cast<uint32_t>(subnet_steps[s] & (sl.H_cap - 1u));
        const uint32_t cb = (sub == 0) ? sl.c_off : sl.c2_off;
        dispatch_model_fused(s, /*stage=*/10u, rslot0, subnet_steps[s] + 1u,
                             cb, cb, /*write_mid_xi=*/false, sl.noise_active);
        subnet_steps[s] += 1u;
      }
      if (!net.subnets.empty()) compute_barrier();
      record_step_monitors(t_sub, mon_m_step, mon_accum_cnt, mon_bw_drive_cnt,
                           mon_bw_endpoints, mon_proj_philox_step,
                           mon_emit_cursor);
    }
  }

  /// @brief Record a single simulation step (fused 1-step Heun, `OncePerStep`, or `PerStage`) followed by monitors.
  /// @param t_abs Current global step index.
  /// @param stim_step Current discrete stimulus step index.
  /// @param subnet_steps Per-subnet step counters updated in place.
  /// @param mon_m_step Per-monitor step counters.
  /// @param mon_accum_cnt Per-monitor accumulation counters.
  /// @param mon_bw_drive_cnt Per-monitor Balloon-Windkessel drive counters.
  /// @param mon_bw_endpoints Per-monitor Balloon-Windkessel endpoint counters.
  /// @param mon_proj_philox_step Per-monitor projection Philox counters.
  /// @param mon_emit_cursor Per-monitor output emission cursors.
  void record_1step_block(uint64_t t_abs, uint64_t stim_step,
                          std::vector<uint64_t> &subnet_steps,
                          std::vector<uint64_t> &mon_m_step,
                          std::vector<int> &mon_accum_cnt,
                          std::vector<int> &mon_bw_drive_cnt,
                          std::vector<int> &mon_bw_endpoints,
                          std::vector<uint64_t> &mon_proj_philox_step,
                          std::vector<int> &mon_emit_cursor) {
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
  }

  /// @brief Record initialization, the chunked time-integration loop, monitor tail flush, and feature finalization.
  void record_all() {
    record_init_noise_and_ring();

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
        record_2step_block(t_abs, subnet_steps, mon_m_step, mon_accum_cnt,
                           mon_bw_drive_cnt, mon_bw_endpoints,
                           mon_proj_philox_step, mon_emit_cursor);
        t_abs += 2u;
        stim_step += 2u;
        ++step;
        steps_since_flush += 2;
      } else {
        record_1step_block(t_abs, stim_step, subnet_steps, mon_m_step,
                           mon_accum_cnt, mon_bw_drive_cnt, mon_bw_endpoints,
                           mon_proj_philox_step, mon_emit_cursor);
        ++t_abs;
        ++stim_step;
        steps_since_flush += 1;
      }

      // Flush chunk every kChunkSteps simulation steps or when reaching kMaxCmdsPerChunk dispatches.
      if (steps_since_flush >= static_cast<int>(kChunkSteps) ||
          cur_chunk.n_cmds >= kMaxCmdsPerChunk) {
        flush_chunk();
        steps_since_flush = 0;
      }
    }

    record_finalize_monitors(mon_accum_cnt, mon_emit_cursor);
    record_feature_finalize();
    flush_chunk();
  }
};

}  // namespace detail

/// @brief Record chunked GPU command tapes for simulation, monitors, and features.
void record_sweep_batch_tape(
    const CompiledNetwork &net, const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, const ArenaPlan &ap,
    uint32_t B_batch, uint32_t max_wg_x, GpuPreparedBatchPlan &batch_out) {
  batch_out.chunks.clear();
  batch_out.used_pids_mask = 0ull;
  batch_out.dynamic_expr_models.clear();
  batch_out.dynamic_wgsl_shaders.clear();
  if (B_batch == 0u) return;
  detail::SweepTapeRecorder rec{net, plan, cfg, pre, ap, B_batch, max_wg_x,
                                batch_out, {}, false, {}};
  rec.init_subnet_pids();
  rec.record_all();
}

/// @brief Build a self-contained `GpuPreparedBatchPlan` with laid-out arenas, packed UBO, initial data, and command tape.
GpuPreparedBatchPlan prepare_gpu_batch_plan(
    const CompiledNetwork &net, const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre, ArenaPlan &ap,
    const std::vector<size_t> &batch_rows, uint32_t b_stride,
    uint32_t max_wg_x) {
  const uint32_t B_batch = static_cast<uint32_t>(batch_rows.size());
  // Enforce 16-row alignment on eff_stride when caller omits b_stride or provides an unaligned/too-small value.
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

  // Pack 128-byte DirectoryUbo; scratch_off[0] must remain 0u (WGSL runtime_zero_u32()).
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
  // Signal whether any dynamic ExprVm custom model requires compensated (DS64) float32 arithmetic.
  uint32_t dyn_ds64_flag = 0u;
  for (const CompiledSubnet &sn : net.subnets) {
    if (sn.model_id >= kFirstDynamicCustomModelId &&
        sn.effective_compensated_f32) {
      dyn_ds64_flag = 1u;
      break;
    }
  }
  ubo.flags[3] = dyn_ds64_flag;
  ubo.tables_off[0] = ap.subnet_desc_off;
  ubo.tables_off[1] = ap.proj_desc_off;
  ubo.tables_off[2] = ap.stim_desc_off;
  ubo.tables_off[3] = ap.mon_desc_off;
  ubo.feat_tables_off[0] = ap.feat_slot_desc_off;
  ubo.scratch_off[0] = 0u;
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

/// @brief Scatter GPU readback flags, retained traces, GPU features, and hybrid host features into `SweepResult`.
void scatter_results(
    const CompiledNetwork &net, const MonitorPlan &plan,
    const SweepConfig &cfg, const sweep_detail::SweepPrecomputed &pre,
    const ArenaPlan &ap, const std::vector<size_t> &batch_rows,
    const uint32_t *out_src, const uint32_t *flags_src, const uint32_t *mf_src,
    SweepResult &result) {
  (void)net;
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
    scatter_monitor_traces(plan, ap, batch_rows, out_src, result);
  }

  for (size_t slot = 0; slot < ap.fslots.size(); ++slot) {
    const FeatSlotLayout &fsl = ap.fslots[slot];
    auto &slot_feats = result.monitor_features[slot];
    if (out_src != nullptr) {
      scatter_gpu_slot_features(slot, fsl, batch_rows, out_src, slot_feats,
                                result);
    }
    if (fsl.need_hybrid_host && fsl.n_series > 0u) {
      scatter_hybrid_slot_features(slot, fsl, plan, cfg, pre, batch_rows,
                                   mf_src, slot_feats, result);
    }
  }
}

}  // namespace tvb::ir::gpu_sweep
