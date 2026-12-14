// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"
// @include "common/tvb_equations.wgsl"

// Engine shader 5 (SweepShaderId::StimApply):
// Applies stimulus descriptor `st_i = pc.idx0`:
//   pc.idx0 = global stimulus index `st_i`
//   pc.u0   = eval idx low 32 bits
//   pc.u1   = eval idx high 32 bits

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let st_i: u32 = pc.idx0;
  let s: u32 = st_desc(st_i, 0u);
  let tgt_kind: u32 = st_desc(st_i, 1u);  // 0 = CouplingSlot, 1 = StateDerivative
  let eq_kind: u32 = st_desc(st_i, 2u);
  let use_analytic: u32 = st_desc(st_i, 4u);
  let n_targets: u32 = st_desc(st_i, 5u);
  let n_temporal: u32 = st_desc(st_i, 6u);
  let n_nodes: u32 = st_desc(st_i, 7u);
  let stim_t0: fp64 = f64_bits_to_fp64(vec2<u32>(st_desc(st_i, 8u), st_desc(st_i, 9u)));
  let stim_dt: fp64 = f64_bits_to_fp64(vec2<u32>(st_desc(st_i, 10u), st_desc(st_i, 11u)));
  let disc_lo: u32 = st_desc(st_i, 12u);
  let disc_hi: u32 = st_desc(st_i, 13u);
  let targets_off: u32 = st_desc(st_i, 14u);
  let spatial_off: u32 = st_desc(st_i, 15u);
  let temporal_off: u32 = st_desc(st_i, 16u);
  let eq_params_off: u32 = st_desc(st_i, 17u);
  let stim_local_idx: u32 = st_desc(st_i, 18u);

  if (n_targets == 0u || n_nodes == 0u) {
    return;
  }

  var amp: fp64 = FP64_ZERO;
  if (use_analytic != 0u) {
    let idx_lo_f: fp64 = fp64_add(fp64_from_float(f32(pc.u0 & 0xFFFFu)),
                                  fp64_ldexp(fp64_from_float(f32(pc.u0 >> 16u)), 16));
    let idx_hi_f: fp64 = fp64_add(fp64_ldexp(fp64_from_float(f32(pc.u1 & 0xFFFFu)), 32),
                                  fp64_ldexp(fp64_from_float(f32(pc.u1 >> 16u)), 48));
    let step_f: fp64 = fp64_add(idx_lo_f, idx_hi_f);
    let eval_t: fp64 = fp64_fma(step_f, stim_dt, stim_t0);
    amp = eval_equation_static(eq_kind, eq_params_off, eval_t);
  } else {
    if (pc.u1 < disc_hi || (pc.u1 == disc_hi && pc.u0 < disc_lo)) {
      return;
    }
    let borrow: u32 = select(0u, 1u, pc.u0 < disc_lo);
    let rel_lo: u32 = pc.u0 - disc_lo;
    let rel_hi: u32 = pc.u1 - disc_hi - borrow;
    if (rel_hi != 0u || rel_lo >= n_temporal) {
      return;
    }
    amp = fp64_from_float(st_f32(temporal_off + rel_lo));
  }
  let amp_f: f32 = fp64_to_float(amp);
  if (amp_f == 0.0) {
    return;
  }

  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let n_modes: u32 = sn_desc(s, 4u);
  let scale_base: u32 = sn_desc(s, 57u);
  var dst_base: u32;
  if (tgt_kind == 0u) {
    dst_base = sn_desc(s, 52u);
  } else {
    dst_base = sn_desc(s, 51u);
  }
  let nm_node: u32 = n_nodes * n_modes;
  let total: u32 = nm_node * B_batch;
  let step_g: u32 = nwg.x * 64u;

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row: u32 = tid % B_batch;
    let nm: u32 = tid / B_batch;
    let node: u32 = nm / n_modes;
    let sp_w: f32 = st_f32(spatial_off + node);
    let sc: f32 = sim_f32(scale_base + stim_local_idx * B_stride + row);
    let delta: f32 = (sp_w * amp_f) * sc;
    for (var ti: u32 = 0u; ti < n_targets; ti += 1u) {
      let tgt_idx: u32 = static_words[targets_off + ti];
      let dst: u32 = dst_base + (tgt_idx * nm_node + nm) * B_stride + row;
      sim_store_f32(dst, sim_f32(dst) + delta);
    }
  }
}
