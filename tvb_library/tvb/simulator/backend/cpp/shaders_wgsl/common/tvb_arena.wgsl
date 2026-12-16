// Shared 7-binding ABI (5 storage buffers + DirectoryUBO + dynamic PushConstants)
// for TVB WGSL sweep and training compute pipelines (Vulkan 1.1, Metal 2.3, WebGPU).
//
// Binding map (@group(0)):
//   0: StaticArena  (storage, read)       - descriptor tables & static topology/tables
//   1: SimArena     (storage, read_write) - SOA row-innermost states/couplings/rings/RNG
//   2: MonFeatArena (storage, read_write) - host-init monitor prefix + zero-filled feature tail
//   3: OutArena     (storage, read_write) - retained monitor traces & f64 (u32x2) feature outputs
//   4: FlagsArena   (storage, read_write, atomic<u32>) - [0..B_stride): had_non_finite, then BW poison
//   5: DirectoryUBO (uniform, 128 B)      - scratch_off.x is ALWAYS 0u (runtime_zero)
//   6: PushConstants (uniform dynamic, 64 B, stride 256 B)

struct DirectoryUBO {
  // x=B_batch, y=B_stride, z=active_rows, w=n_subnets
  dims: vec4<u32>,
  // x=n_projs, y=n_mons, z=n_fslots, w=n_steps
  counts: vec4<u32>,
  // x=coupling_schedule, y=profile, z=has_obs_mt, w=rng_mode
  flags: vec4<u32>,
  // x=subnet_desc_off, y=proj_desc_off, z=stim_desc_off, w=mon_desc_off (in StaticArena)
  tables_off: vec4<u32>,
  // x=feat_slot_desc_off, y=welch_desc_off, z=out_mon_desc_off, w=out_feat_desc_off
  feat_tables_off: vec4<u32>,
  // x=runtime_zero (MUST be 0u), y=mf_scratch_off, z=order_work_off, w=psd_work_off
  scratch_off: vec4<u32>,
  // x=hist_bins_off, y=bins, z=order_param, w=has_band
  feat_cfg: vec4<u32>,
  // x=lo_lo, y=lo_hi, z=hi_lo, w=hi_hi
  band_bits: vec4<u32>,
};

struct PushConstants {
  idx0: u32,
  idx1: u32,
  idx2: u32,
  idx3: u32,
  u0: u32,
  u1: u32,
  f0: u32,
  f1: u32,
  u2: u32,
  u3: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
  pad3: u32,
  pad4: u32,
  pad5: u32,
};

@group(0) @binding(0) var<storage, read> static_words: array<u32>;
@group(0) @binding(1) var<storage, read_write> sim_words: array<u32>;
@group(0) @binding(2) var<storage, read_write> mf_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_words: array<u32>;
@group(0) @binding(4) var<storage, read_write> flags_words: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> ubo: DirectoryUBO;
@group(0) @binding(6) var<uniform> pc: PushConstants;

// Fixed descriptor word strides (must match tvb_gpu_sweep_plan.hpp constants)
const K_SUBNET_DESC_WORDS: u32 = 64u;
const K_PROJ_DESC_WORDS: u32 = 32u;
const K_STIM_DESC_WORDS: u32 = 32u;
const K_MON_DESC_WORDS: u32 = 48u;
const K_FEAT_SLOT_DESC_WORDS: u32 = 24u;

fn runtime_zero_u32() -> u32 {
  return ubo.scratch_off.x;
}

fn sn_desc(s: u32, field: u32) -> u32 {
  return static_words[ubo.tables_off.x + s * K_SUBNET_DESC_WORDS + field];
}

fn pr_desc(pi: u32, field: u32) -> u32 {
  return static_words[ubo.tables_off.y + pi * K_PROJ_DESC_WORDS + field];
}

fn st_desc(st_i: u32, field: u32) -> u32 {
  return static_words[ubo.tables_off.z + st_i * K_STIM_DESC_WORDS + field];
}

fn mn_desc(mi: u32, field: u32) -> u32 {
  return static_words[ubo.tables_off.w + mi * K_MON_DESC_WORDS + field];
}

fn fs_desc(slot: u32, field: u32) -> u32 {
  return static_words[ubo.feat_tables_off.x + slot * K_FEAT_SLOT_DESC_WORDS + field];
}

// Float32 / fp64 load/store helpers across arenas
fn st_f32(off: u32) -> f32 {
  return bitcast<f32>(static_words[off]);
}

fn st_fp64(off: u32) -> vec2<f32> {
  return f64_bits_to_fp64(vec2<u32>(static_words[off], static_words[off + 1u]));
}

fn sim_f32(off: u32) -> f32 {
  return bitcast<f32>(sim_words[off]);
}

fn sim_store_f32(off: u32, v: f32) {
  sim_words[off] = bitcast<u32>(v);
}

fn sim_fp64(off: u32) -> vec2<f32> {
  return f64_bits_to_fp64(vec2<u32>(sim_words[off], sim_words[off + 1u]));
}

fn sim_store_fp64(off: u32, v: vec2<f32>) {
  let b = fp64_to_f64_bits(v);
  sim_words[off] = b.x;
  sim_words[off + 1u] = b.y;
}

fn mf_f32(off: u32) -> f32 {
  return bitcast<f32>(mf_words[off]);
}

fn mf_store_f32(off: u32, v: f32) {
  mf_words[off] = bitcast<u32>(v);
}

fn mf_fp64(off: u32) -> vec2<f32> {
  return f64_bits_to_fp64(vec2<u32>(mf_words[off], mf_words[off + 1u]));
}

fn mf_store_fp64(off: u32, v: vec2<f32>) {
  let b = fp64_to_f64_bits(v);
  mf_words[off] = b.x;
  mf_words[off + 1u] = b.y;
}

fn out_store_f32(off: u32, v: f32) {
  out_words[off] = bitcast<u32>(v);
}

fn out_store_fp64(off: u32, v: vec2<f32>) {
  let b = fp64_to_f64_bits(v);
  out_words[off] = b.x;
  out_words[off + 1u] = b.y;
}

// Atomic flag helpers in FlagsArena
fn flag_mark_nonfinite(row: u32) {
  atomicOr(&flags_words[ubo.scratch_off.x + row], 1u);
}

fn flag_mark_bw_poison(pois_off: u32, row: u32) {
  atomicOr(&flags_words[pois_off + row], 1u);
}

fn flag_load_bw_poison(pois_off: u32, row: u32) -> u32 {
  return atomicLoad(&flags_words[pois_off + row]);
}

// Row-innermost element offset helper (matches CPU SIMD layout with W = B_stride)
fn row_elem_off(elem_idx: u32, row: u32, B_stride: u32) -> u32 {
  return elem_idx * B_stride + row;
}
