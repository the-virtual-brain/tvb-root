// Shared 4-SSBO + 1-UBO Descriptor Set Layout and Push Constants for TVB Vulkan
// 1.1 sweep compute pipelines. Strictly conforms to Vulkan 1.1 baseline limits:
//   - maxPerStageDescriptorStorageBuffers >= 4 (bindings 0..3)
//   - maxUniformBufferRange >= 16384 (binding 4 is 128 bytes)
//   - maxPushConstantsSize >= 128 (Push is 40 bytes)
//   - Zero int64_t required; all binary64 constants/outputs use uvec2 pairs.

#ifndef TVB_SWEEP_ARENA_GLSL
#define TVB_SWEEP_ARENA_GLSL

layout(std430, binding = 0) readonly buffer StaticArena {
  uint static_words[];
};

layout(std430, binding = 1) buffer SimArena {
  uint sim_words[];
};

layout(std430, binding = 2) buffer MonFeatArena {
  uint mf_words[];
};

layout(std430, binding = 3) buffer OutArena {
  uint out_words[];
};

layout(std140, binding = 4) uniform DirectoryUBO {
  // x=B_batch, y=B_stride, z=active_rows, w=n_subnets
  uvec4 dims;
  // x=n_projs, y=n_mons, z=n_fslots, w=n_steps
  uvec4 counts;
  // x=coupling_schedule, y=profile, z=has_obs_mt, w=rng_mode
  uvec4 flags;
  // x=subnet_desc_off, y=proj_desc_off, z=stim_desc_off, w=mon_desc_off (in StaticArena)
  uvec4 tables_off;
  // x=feat_slot_desc_off, y=welch_desc_off, z=out_mon_desc_off, w=out_feat_desc_off
  uvec4 feat_tables_off;
  // x=had_nonfinite_sim_off, y=mf_scratch_off, z=order_work_off, w=psd_work_off
  uvec4 scratch_off;
  // x=hist_bins_off, y=bins, z=order_param, w=has_band
  uvec4 feat_cfg;
  // x=lo_lo, y=lo_hi, z=hi_lo, w=hi_hi
  uvec4 band_bits;
} ubo;

layout(push_constant) uniform PushConstants {
  uint idx0;
  uint idx1;
  uint idx2;
  uint idx3;
  uint u0;
  uint u1;
  uint f0;
  uint f1;
  uint u2;
  uint u3;
} pc;

// Fixed descriptor word strides (must match tvb_sweep_vulkan.hpp constants)
const uint K_SUBNET_DESC_WORDS = 64u;
const uint K_PROJ_DESC_WORDS = 32u;
const uint K_STIM_DESC_WORDS = 32u;
const uint K_MON_DESC_WORDS = 48u;
const uint K_FEAT_SLOT_DESC_WORDS = 24u;

uint sn_desc(uint s, uint field) {
  return static_words[ubo.tables_off.x + s * K_SUBNET_DESC_WORDS + field];
}

uint pr_desc(uint pi, uint field) {
  return static_words[ubo.tables_off.y + pi * K_PROJ_DESC_WORDS + field];
}

uint st_desc(uint st_i, uint field) {
  return static_words[ubo.tables_off.z + st_i * K_STIM_DESC_WORDS + field];
}

uint mn_desc(uint mi, uint field) {
  return static_words[ubo.tables_off.w + mi * K_MON_DESC_WORDS + field];
}

uint fs_desc(uint slot, uint field) {
  return static_words[ubo.feat_tables_off.x + slot * K_FEAT_SLOT_DESC_WORDS + field];
}

// Float32 / fp64 load/store helpers across arenas
float st_f32(uint off) { return uintBitsToFloat(static_words[off]); }
fp64 st_fp64(uint off) {
  return f64_bits_to_fp64(uvec2(static_words[off], static_words[off + 1u]));
}

float sim_f32(uint off) { return uintBitsToFloat(sim_words[off]); }
void sim_store_f32(uint off, float v) { sim_words[off] = floatBitsToUint(v); }
fp64 sim_fp64(uint off) {
  return f64_bits_to_fp64(uvec2(sim_words[off], sim_words[off + 1u]));
}
void sim_store_fp64(uint off, fp64 v) {
  uvec2 b = fp64_to_f64_bits(v);
  sim_words[off] = b.x;
  sim_words[off + 1u] = b.y;
}

float mf_f32(uint off) { return uintBitsToFloat(mf_words[off]); }
void mf_store_f32(uint off, float v) { mf_words[off] = floatBitsToUint(v); }
fp64 mf_fp64(uint off) {
  return f64_bits_to_fp64(uvec2(mf_words[off], mf_words[off + 1u]));
}
void mf_store_fp64(uint off, fp64 v) {
  uvec2 b = fp64_to_f64_bits(v);
  mf_words[off] = b.x;
  mf_words[off + 1u] = b.y;
}

void out_store_f32(uint off, float v) { out_words[off] = floatBitsToUint(v); }
void out_store_fp64(uint off, fp64 v) {
  uvec2 b = fp64_to_f64_bits(v);
  out_words[off] = b.x;
  out_words[off + 1u] = b.y;
}

// Row-innermost element offset helper (matches CPU SIMD layout with W = B_stride)
uint row_elem_off(uint elem_idx, uint row, uint B_stride) {
  return elem_idx * B_stride + row;
}

uint sim_nonfinite_off() { return ubo.scratch_off.x; }

#endif  // TVB_SWEEP_ARENA_GLSL
