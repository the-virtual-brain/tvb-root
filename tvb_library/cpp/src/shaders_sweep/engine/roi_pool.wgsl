// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"

// Engine shader 1 (SweepShaderId::RoiPool):
// Pools vertex state buffer `SimArena[pc.idx1]` into ROI buffer `SimArena[pc.idx2]`.
//   pc.idx0 = subnet `s`
//   pc.idx1 = SimArena base offset of source `(n_var, n_nodes, n_modes)`
//   pc.idx2 = SimArena base offset of destination `(n_slots, n_rois, n_modes)`
//   pc.u0   = 0: pool single variable `pc.u1` into slot 0
//             1: pool all `n_hc` history cvars into slots `0 .. n_hc-1`

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let s: u32 = pc.idx0;
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let n_nodes: u32 = sn_desc(s, 3u);
  let n_modes: u32 = sn_desc(s, 4u);
  let n_rois: u32 = sn_desc(s, 6u);
  let n_hc: u32 = sn_desc(s, 8u);
  if (n_rois == 0u || n_nodes == 0u) {
    return;
  }

  let n_slots: u32 = select(1u, n_hc, pc.u0 == 1u);
  if (n_slots == 0u) {
    return;
  }

  let st_hcv: u32 = sn_desc(s, 32u);
  let st_inv_roi: u32 = sn_desc(s, 39u);
  let st_roi_ptr: u32 = sn_desc(s, 40u);
  let st_roi_vert: u32 = sn_desc(s, 41u);
  let nm_roi: u32 = n_rois * n_modes;
  let total: u32 = n_slots * nm_roi * B_batch;
  let step_g: u32 = nwg.x * 64u;

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row: u32 = tid % B_batch;
    let rem: u32 = tid / B_batch;
    let rm: u32 = rem % nm_roi;
    let slot: u32 = rem / nm_roi;
    let roi: u32 = rm / n_modes;
    let mode: u32 = rm - roi * n_modes;

    var src_sv: u32 = pc.u1;
    if (pc.u0 == 1u) {
      src_sv = static_words[st_hcv + slot];
    }
    let e_beg: u32 = static_words[st_roi_ptr + roi];
    let e_end: u32 = static_words[st_roi_ptr + roi + 1u];
    var acc: fp64 = FP64_ZERO;
    for (var e: u32 = e_beg; e < e_end; e += 1u) {
      let v: u32 = static_words[st_roi_vert + e];
      let x: f32 = sim_f32(pc.idx1 + ((src_sv * n_nodes + v) * n_modes + mode) * B_stride + row);
      acc = fp64_add(acc, fp64_from_float(x));
    }
    let inv: fp64 = fp64_from_float(st_f32(st_inv_roi + roi));
    let mean_v: f32 = fp64_to_float(fp64_mul(acc, inv));
    sim_store_f32(pc.idx2 + (slot * nm_roi + rm) * B_stride + row, mean_v);
  }
}
