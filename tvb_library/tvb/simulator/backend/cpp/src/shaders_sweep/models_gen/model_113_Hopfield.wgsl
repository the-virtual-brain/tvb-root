// @include "common/tvb_dfun_common.wgsl"
// Auto-generated WGSL kernel for model_id 113: Hopfield (precision=float)

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let s: u32 = pc.idx0;
  let stage: u32 = pc.idx1;
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let n_nodes: u32 = sn_desc(s, 3u);
  let n_modes: u32 = sn_desc(s, 4u);
  let n_parm: u32 = sn_desc(s, 2u);
  let has_lc: u32 = sn_desc(s, 15u);
  let n_lc: u32 = sn_desc(s, 14u);
  var x_base: u32 = 0u;
  var dx_base: u32 = 0u;
  dfun_stage_offsets(s, stage, &x_base, &dx_base);
  let c_base: u32 = sn_desc(s, 52u);
  let p_base: u32 = sn_desc(s, 55u);
  let lc_base: u32 = sn_desc(s, 58u);
  let nm_total: u32 = n_nodes * n_modes;
  let total: u32 = nm_total * B_batch;
  let step_g: u32 = nwg.x * 64u;
  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let nm: u32 = tid / B_batch;
    let row: u32 = tid - nm * B_batch;
    let node: u32 = nm / n_modes;
    let nb: u32 = nm * B_stride + row;
    let stride_sv: u32 = nm_total * B_stride;
    let pk: u32 = p_base + node * n_parm * B_stride + row;
    let v_pi: f32 = TVB_PI_F;
    let v_taux: f32 = sim_f32(pk + 0u * B_stride);
    let v_tauT: f32 = sim_f32(pk + 1u * B_stride);
    let v_dynamic: f32 = sim_f32(pk + 2u * B_stride);
    let v_x: f32 = sim_f32(x_base + 0u * stride_sv + nb);
    let v_theta: f32 = sim_f32(x_base + 1u * stride_sv + nb);
    let v_c_0: f32 = sim_f32(c_base + 0u * stride_sv + nb);
    let hop_dyn: bool = (v_dynamic > 0.5);
    var v_c_1: f32 = 0.0;
    if (hop_dyn) {
      v_c_1 = sim_f32(c_base + 1u * stride_sv + nb);
    }
    let hop_dx0: f32 = ((-v_x + v_c_0) / v_taux);
    var hop_dx1: f32 = hop_dx0;
    if (hop_dyn) {
      hop_dx1 = ((-v_theta + v_c_1) / v_tauT);
    }
    sim_store_f32(dx_base + 0u * stride_sv + nb, hop_dx0);
    sim_store_f32(dx_base + 1u * stride_sv + nb, hop_dx1);
  }
}
