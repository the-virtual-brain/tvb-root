// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"

// Engine shader 0 (SweepShaderId::RingInitAndPush):
//   pc.idx0 = subnet index `s`
//   pc.idx1 = ring write slot `(t_step) & (H_cap - 1u)` when `pc.u0 == 1u`
//   pc.idx2 = SimArena scratch offset holding pooled hist_cvars when `hist_is_roi != 0`
//   pc.u0   = 0: broadcast slot 0 / current x (or pooled) across all H_cap ring slots
//             1: push single slot `pc.idx1` from x (`pc.u1 == 0`) or xi (`pc.u1 == 1`)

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
  let hist_n_nodes: u32 = sn_desc(s, 5u);
  let H_cap: u32 = sn_desc(s, 7u);
  let n_hc: u32 = sn_desc(s, 8u);
  let hist_is_roi: u32 = sn_desc(s, 9u);
  if (n_hc == 0u || H_cap == 0u || hist_n_nodes == 0u) {
    return;
  }

  let st_hcv: u32 = sn_desc(s, 32u);
  var x_base: u32 = sn_desc(s, 45u);
  if (pc.u0 == 1u && pc.u1 == 1u) {
    x_base = sn_desc(s, 46u);
  }
  let ring_base: u32 = sn_desc(s, 59u);
  let nm_hist: u32 = hist_n_nodes * n_modes;
  let nm_node: u32 = n_nodes * n_modes;
  let step_g: u32 = nwg.x * 64u;

  if (pc.u0 == 0u) {
    let total: u32 = n_hc * H_cap * nm_hist * B_batch;
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let rem: u32 = tid / B_batch;
      let hnm: u32 = rem % nm_hist;
      let rem2: u32 = rem / nm_hist;
      let slot: u32 = rem2 % H_cap;
      let hc: u32 = rem2 / H_cap;
      var val: f32;
      if (hist_is_roi != 0u) {
        val = sim_f32(pc.idx2 + (hc * nm_hist + hnm) * B_stride + row);
      } else {
        let sv: u32 = static_words[st_hcv + hc];
        val = sim_f32(x_base + (sv * nm_node + hnm) * B_stride + row);
      }
      let dst: u32 = ring_base + (((hc * H_cap + slot) * nm_hist) + hnm) * B_stride + row;
      sim_store_f32(dst, val);
    }
  } else {
    let slot: u32 = pc.idx1;
    let total: u32 = n_hc * nm_hist * B_batch;
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let rem: u32 = tid / B_batch;
      let hnm: u32 = rem % nm_hist;
      let hc: u32 = rem / nm_hist;
      var val: f32;
      if (hist_is_roi != 0u) {
        val = sim_f32(pc.idx2 + (hc * nm_hist + hnm) * B_stride + row);
      } else {
        let sv: u32 = static_words[st_hcv + hc];
        val = sim_f32(x_base + (sv * nm_node + hnm) * B_stride + row);
      }
      let dst: u32 = ring_base + (((hc * H_cap + slot) * nm_hist) + hnm) * B_stride + row;
      sim_store_f32(dst, val);
    }
  }
}
