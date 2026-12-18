// @include "common/tvb_dfun_common.wgsl"
// Auto-generated WGSL kernel for model_id 114: JansenRit (precision=float)

fn h_sigm_jr(v_x: f32, v_nu_max: f32, v_r: f32, v_v0: f32) -> f32 {
  let v_pi: f32 = TVB_PI_F;
  return tvb_div_one_plus_exp_f(((2.0) * (v_nu_max)), ((v_r) * (((v_v0) - (v_x)))));
}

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
    var v_lc_0: f32 = 0.0;
    if (has_lc != 0u && n_lc > 0u) {
      v_lc_0 = sim_f32(lc_base + 0u * stride_sv + nb);
    }
    let v_A: f32 = sim_f32(pk + 0u * B_stride);
    let v_B: f32 = sim_f32(pk + 1u * B_stride);
    let v_a: f32 = sim_f32(pk + 2u * B_stride);
    let v_b: f32 = sim_f32(pk + 3u * B_stride);
    let v_v0: f32 = sim_f32(pk + 4u * B_stride);
    let v_nu_max: f32 = sim_f32(pk + 5u * B_stride);
    let v_r: f32 = sim_f32(pk + 6u * B_stride);
    let v_J: f32 = sim_f32(pk + 7u * B_stride);
    let v_a_1: f32 = sim_f32(pk + 8u * B_stride);
    let v_a_2: f32 = sim_f32(pk + 9u * B_stride);
    let v_a_3: f32 = sim_f32(pk + 10u * B_stride);
    let v_a_4: f32 = sim_f32(pk + 11u * B_stride);
    let v_mu: f32 = sim_f32(pk + 12u * B_stride);
    let v_y0: f32 = sim_f32(x_base + 0u * stride_sv + nb);
    let v_y1: f32 = sim_f32(x_base + 1u * stride_sv + nb);
    let v_y2: f32 = sim_f32(x_base + 2u * stride_sv + nb);
    let v_y3: f32 = sim_f32(x_base + 3u * stride_sv + nb);
    let v_y4: f32 = sim_f32(x_base + 4u * stride_sv + nb);
    let v_y5: f32 = sim_f32(x_base + 5u * stride_sv + nb);
    let v_Coupling_Term: f32 = ((sim_f32(c_base + 0u * stride_sv + nb)) + (v_lc_0));
    let v_sigm_y1_y2: f32 = h_sigm_jr(((v_y1) - (v_y2)), v_nu_max, v_r, v_v0);
    let v_sigm_y0_1: f32 = h_sigm_jr(((((v_a_1) * (v_J))) * (v_y0)), v_nu_max, v_r, v_v0);
    let v_sigm_y0_3: f32 = h_sigm_jr(((((v_a_3) * (v_J))) * (v_y0)), v_nu_max, v_r, v_v0);
    sim_store_f32(dx_base + 0u * stride_sv + nb, v_y3);
    sim_store_f32(dx_base + 1u * stride_sv + nb, v_y4);
    sim_store_f32(dx_base + 2u * stride_sv + nb, v_y5);
    sim_store_f32(dx_base + 3u * stride_sv + nb, ((((((((v_A) * (v_a))) * (v_sigm_y1_y2))) - (((((2.0) * (v_a))) * (v_y3))))) - (((tvb_sq_f(v_a)) * (v_y0)))));
    sim_store_f32(dx_base + 4u * stride_sv + nb, ((((((((v_A) * (v_a))) * (((((v_mu) + (((((v_a_2) * (v_J))) * (v_sigm_y0_1))))) + (v_Coupling_Term))))) - (((((2.0) * (v_a))) * (v_y4))))) - (((tvb_sq_f(v_a)) * (v_y1)))));
    sim_store_f32(dx_base + 5u * stride_sv + nb, ((((((((v_B) * (v_b))) * (((((v_a_4) * (v_J))) * (v_sigm_y0_3))))) - (((((2.0) * (v_b))) * (v_y5))))) - (((tvb_sq_f(v_b)) * (v_y2)))));
  }
}
