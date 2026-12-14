// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"
// @include "common/tvb_monitor_common.wgsl"

// Monitor shader 8 (SweepShaderId::MonPoint):
// Point monitors (Raw, SubSample, AfferentCoupling, and Window monitors in Point mode).
//   pc.idx0 = monitor index `mi`
//   pc.idx1 = emit_idx

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mi: u32 = pc.idx0;
  let emit_idx: u32 = pc.idx1;
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let n_voi: u32 = mn_desc(mi, 6u);
  let n_space: u32 = mn_desc(mi, 7u);
  let n_out_m: u32 = mn_desc(mi, 9u);
  let n_elem: u32 = n_voi * n_space * n_out_m;
  let total: u32 = n_elem * B_batch;
  let step_g: u32 = nwg.x * 64u;

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row: u32 = tid % B_batch;
    let e: u32 = tid / B_batch;
    let m_out: u32 = e % n_out_m;
    let rem: u32 = e / n_out_m;
    let sp: u32 = rem % n_space;
    let v: u32 = rem / n_space;
    let val: f32 = mon_eval_sample_elem(mi, v, sp, m_out, row, B_stride);
    mon_emit_elem(mi, emit_idx, e, n_elem, row, B_stride, val);
  }
}
