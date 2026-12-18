// @include "common/tvb_dfun_common.wgsl"
// Auto-generated WGSL kernel for model_id 102: DecoBalancedExcInh (precision=float)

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
    let v_a_e: f32 = sim_f32(pk + 0u * B_stride);
    let v_b_e: f32 = sim_f32(pk + 1u * B_stride);
    let v_d_e: f32 = sim_f32(pk + 2u * B_stride);
    let v_gamma_e: f32 = sim_f32(pk + 3u * B_stride);
    let v_tau_e: f32 = sim_f32(pk + 4u * B_stride);
    let v_w_p: f32 = sim_f32(pk + 5u * B_stride);
    let v_W_e: f32 = sim_f32(pk + 6u * B_stride);
    let v_J_N: f32 = sim_f32(pk + 7u * B_stride);
    let v_a_i: f32 = sim_f32(pk + 8u * B_stride);
    let v_b_i: f32 = sim_f32(pk + 9u * B_stride);
    let v_d_i: f32 = sim_f32(pk + 10u * B_stride);
    let v_gamma_i: f32 = sim_f32(pk + 11u * B_stride);
    let v_tau_i: f32 = sim_f32(pk + 12u * B_stride);
    let v_J_i: f32 = sim_f32(pk + 13u * B_stride);
    let v_W_i: f32 = sim_f32(pk + 14u * B_stride);
    let v_I_o: f32 = sim_f32(pk + 15u * B_stride);
    let v_I_ext: f32 = sim_f32(pk + 16u * B_stride);
    let v_G: f32 = sim_f32(pk + 17u * B_stride);
    let v_lamda: f32 = sim_f32(pk + 18u * B_stride);
    let v_M_i: f32 = sim_f32(pk + 19u * B_stride);
    let v_S_e: f32 = sim_f32(x_base + 0u * stride_sv + nb);
    let v_S_i: f32 = sim_f32(x_base + 1u * stride_sv + nb);
    let v_Coupling_Term: f32 = ((sim_f32(c_base + 0u * stride_sv + nb)) + (v_lc_0));
    let v_cc: f32 = ((((v_G) * (v_J_N))) * (v_Coupling_Term));
    let v_jnSe: f32 = ((v_J_N) * (v_S_e));
    let v_x_e: f32 = ((v_M_i) * (((((v_a_e) * (((((((((((v_w_p) * (v_jnSe))) - (((v_J_i) * (v_S_i))))) + (((v_W_e) * (v_I_o))))) + (v_cc))) + (v_I_ext))))) - (v_b_e))));
    let v_H_e: f32 = ((v_x_e) / ((-tvb_expm1_f((((-(v_d_e))) * (v_x_e))))));
    let v_x_i: f32 = ((v_M_i) * (((((v_a_i) * (((((((v_jnSe) - (v_S_i))) + (((v_W_i) * (v_I_o))))) + (((v_lamda) * (v_cc))))))) - (v_b_i))));
    let v_H_i: f32 = ((v_x_i) / ((-tvb_expm1_f((((-(v_d_i))) * (v_x_i))))));
    sim_store_f32(dx_base + 0u * stride_sv + nb, (((-(((v_S_e) / (v_tau_e))))) + (((((((1.0) - (v_S_e))) * (v_H_e))) * (v_gamma_e)))));
    sim_store_f32(dx_base + 1u * stride_sv + nb, (((-(((v_S_i) / (v_tau_i))))) + (((v_H_i) * (v_gamma_i)))));
  }
}
