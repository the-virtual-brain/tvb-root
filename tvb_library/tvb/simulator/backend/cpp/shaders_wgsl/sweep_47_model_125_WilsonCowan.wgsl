// @include "common/tvb_dfun_common.wgsl"
// Auto-generated WGSL kernel for model_id 125: WilsonCowan (precision=float)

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
    var v_lc_1: f32 = 0.0;
    if (has_lc != 0u && n_lc > 1u) {
      v_lc_1 = sim_f32(lc_base + 1u * stride_sv + nb);
    }
    let v_c_ee: f32 = sim_f32(pk + 0u * B_stride);
    let v_c_ei: f32 = sim_f32(pk + 1u * B_stride);
    let v_c_ie: f32 = sim_f32(pk + 2u * B_stride);
    let v_c_ii: f32 = sim_f32(pk + 3u * B_stride);
    let v_tau_e: f32 = sim_f32(pk + 4u * B_stride);
    let v_tau_i: f32 = sim_f32(pk + 5u * B_stride);
    let v_a_e: f32 = sim_f32(pk + 6u * B_stride);
    let v_b_e: f32 = sim_f32(pk + 7u * B_stride);
    let v_c_e: f32 = sim_f32(pk + 8u * B_stride);
    let v_theta_e: f32 = sim_f32(pk + 9u * B_stride);
    let v_a_i: f32 = sim_f32(pk + 10u * B_stride);
    let v_b_i: f32 = sim_f32(pk + 11u * B_stride);
    let v_c_i: f32 = sim_f32(pk + 12u * B_stride);
    let v_theta_i: f32 = sim_f32(pk + 13u * B_stride);
    let v_r_e: f32 = sim_f32(pk + 14u * B_stride);
    let v_r_i: f32 = sim_f32(pk + 15u * B_stride);
    let v_k_e: f32 = sim_f32(pk + 16u * B_stride);
    let v_k_i: f32 = sim_f32(pk + 17u * B_stride);
    let v_P: f32 = ((sim_f32(pk + 18u * B_stride)) + (((v_lc_0) + (v_lc_1))));
    let v_Q: f32 = ((sim_f32(pk + 19u * B_stride)) + (((v_lc_0) + (v_lc_1))));
    let v_alpha_e: f32 = sim_f32(pk + 20u * B_stride);
    let v_alpha_i: f32 = sim_f32(pk + 21u * B_stride);
    let v_shift_sigmoid: f32 = sim_f32(pk + 22u * B_stride);
    let v_E: f32 = sim_f32(x_base + 0u * stride_sv + nb);
    let v_I: f32 = sim_f32(x_base + 1u * stride_sv + nb);
    let v_Coupling_Term_E: f32 = sim_f32(c_base + 0u * stride_sv + nb);
    let v_x_e: f32 = ((v_alpha_e) * (((((((((((v_c_ee) * (v_E))) - (((v_c_ei) * (v_I))))) + (v_P))) - (v_theta_e))) + (v_Coupling_Term_E))));
    let v_x_i: f32 = ((v_alpha_i) * (((((((((v_c_ie) * (v_E))) - (((v_c_ii) * (v_I))))) + (v_Q))) - (v_theta_i))));
    let v_s_e: f32 = select(tvb_div_one_plus_exp_f(v_c_e, (((-(v_a_e))) * (((v_x_e) - (v_b_e))))), ((v_c_e) * (((tvb_logistic_neg_f((((-(v_a_e))) * (((v_x_e) - (v_b_e)))))) - (tvb_logistic_neg_f(((v_a_e) * (v_b_e))))))), ((v_shift_sigmoid) > (0.5)));
    let v_s_i: f32 = select(tvb_div_one_plus_exp_f(v_c_i, (((-(v_a_i))) * (((v_x_i) - (v_b_i))))), ((v_c_i) * (((tvb_logistic_neg_f((((-(v_a_i))) * (((v_x_i) - (v_b_i)))))) - (tvb_logistic_neg_f(((v_a_i) * (v_b_i))))))), ((v_shift_sigmoid) > (0.5)));
    sim_store_f32(dx_base + 0u * stride_sv + nb, (((((-(v_E))) + (((((v_k_e) - (((v_r_e) * (v_E))))) * (v_s_e))))) / (v_tau_e)));
    sim_store_f32(dx_base + 1u * stride_sv + nb, (((((-(v_I))) + (((((v_k_i) - (((v_r_i) * (v_I))))) * (v_s_i))))) / (v_tau_i)));
  }
}
