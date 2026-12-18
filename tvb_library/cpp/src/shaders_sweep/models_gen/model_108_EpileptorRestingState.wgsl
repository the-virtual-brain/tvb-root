// @include "common/tvb_dfun_common.wgsl"
// Auto-generated WGSL kernel for model_id 108: EpileptorRestingState (precision=float)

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
    let v_x0: f32 = sim_f32(pk + 0u * B_stride);
    let v_Iext: f32 = ((sim_f32(pk + 1u * B_stride)) + (v_lc_0));
    let v_Iext2: f32 = sim_f32(pk + 2u * B_stride);
    let v_a: f32 = sim_f32(pk + 3u * B_stride);
    let v_b: f32 = sim_f32(pk + 4u * B_stride);
    let v_slope: f32 = sim_f32(pk + 5u * B_stride);
    let v_tt: f32 = sim_f32(pk + 6u * B_stride);
    let v_Kvf: f32 = sim_f32(pk + 7u * B_stride);
    let v_c: f32 = sim_f32(pk + 8u * B_stride);
    let v_d: f32 = sim_f32(pk + 9u * B_stride);
    let v_r: f32 = sim_f32(pk + 10u * B_stride);
    let v_Ks: f32 = sim_f32(pk + 11u * B_stride);
    let v_Kf: f32 = sim_f32(pk + 12u * B_stride);
    let v_aa: f32 = sim_f32(pk + 13u * B_stride);
    let v_bb: f32 = sim_f32(pk + 14u * B_stride);
    let v_tau: f32 = sim_f32(pk + 15u * B_stride);
    let v_tau_rs: f32 = sim_f32(pk + 16u * B_stride);
    let v_I_rs: f32 = sim_f32(pk + 17u * B_stride);
    let v_a_rs: f32 = sim_f32(pk + 18u * B_stride);
    let v_b_rs: f32 = sim_f32(pk + 19u * B_stride);
    let v_d_rs: f32 = sim_f32(pk + 20u * B_stride);
    let v_e_rs: f32 = sim_f32(pk + 21u * B_stride);
    let v_f_rs: f32 = sim_f32(pk + 22u * B_stride);
    let v_alpha_rs: f32 = sim_f32(pk + 23u * B_stride);
    let v_beta_rs: f32 = sim_f32(pk + 24u * B_stride);
    let v_gamma_rs: f32 = sim_f32(pk + 25u * B_stride);
    let v_K_rs: f32 = sim_f32(pk + 26u * B_stride);
    let v_modification: f32 = sim_f32(pk + 27u * B_stride);
    let v_x1: f32 = sim_f32(x_base + 0u * stride_sv + nb);
    let v_y1: f32 = sim_f32(x_base + 1u * stride_sv + nb);
    let v_z: f32 = sim_f32(x_base + 2u * stride_sv + nb);
    let v_x2: f32 = sim_f32(x_base + 3u * stride_sv + nb);
    let v_y2: f32 = sim_f32(x_base + 4u * stride_sv + nb);
    let v_g: f32 = sim_f32(x_base + 5u * stride_sv + nb);
    let v_x_rs: f32 = sim_f32(x_base + 6u * stride_sv + nb);
    let v_y_rs: f32 = sim_f32(x_base + 7u * stride_sv + nb);
    let v_Coupling_Term_x1: f32 = sim_f32(c_base + 0u * stride_sv + nb);
    let v_Coupling_Term_x2: f32 = sim_f32(c_base + 1u * stride_sv + nb);
    let v_Coupling_Term_x_rs: f32 = sim_f32(c_base + 2u * stride_sv + nb);
    sim_store_f32(dx_base + 0u * stride_sv + nb, ((v_tt) * (((((((((v_y1) - (v_z))) + (v_Iext))) + (((v_Kvf) * (v_Coupling_Term_x1))))) + (((select(((((v_slope) - (v_x2))) + (((0.6000000238418579) * (tvb_sq_f(((v_z) - (4.0))))))), (((((-(v_a))) * (tvb_sq_f(v_x1)))) + (((v_b) * (v_x1)))), ((v_x1) < (0.0)))) * (v_x1)))))));
    sim_store_f32(dx_base + 1u * stride_sv + nb, ((v_tt) * (((((v_c) - (((v_d) * (tvb_sq_f(v_x1)))))) - (v_y1)))));
    sim_store_f32(dx_base + 2u * stride_sv + nb, ((v_tt) * (((v_r) * (((((((((4.0) * (((v_x1) - (v_x0))))) + (select(0.0, ((-0.10000000149011612) * (tvb_p7_f(v_z))), ((v_z) < (0.0)))))) - (v_z))) + (((v_Ks) * (v_Coupling_Term_x1)))))))));
    sim_store_f32(dx_base + 3u * stride_sv + nb, ((v_tt) * ((((((((((((((-(v_y2))) + (v_x2))) - (tvb_cb_f(v_x2)))) + (v_Iext2))) + (((v_bb) * (v_g))))) - (((0.30000001192092896) * (((v_z) - (3.5))))))) + (((v_Kf) * (v_Coupling_Term_x2)))))));
    sim_store_f32(dx_base + 4u * stride_sv + nb, ((v_tt) * ((((((-(v_y2))) + (select(((v_aa) * (((v_x2) + (0.25)))), 0.0, ((v_x2) < (-0.25)))))) / (v_tau)))));
    sim_store_f32(dx_base + 5u * stride_sv + nb, ((v_tt) * (((-0.009999999776482582) * (((v_g) - (((0.10000000149011612) * (v_x1)))))))));
    sim_store_f32(dx_base + 6u * stride_sv + nb, ((((((v_d_rs) * (v_tau_rs))) * (((((((((((v_alpha_rs) * (v_y_rs))) - (((v_f_rs) * (tvb_cb_f(v_x_rs)))))) + (((v_e_rs) * (tvb_sq_f(v_x_rs)))))) + (((v_gamma_rs) * (v_I_rs))))) + (((((v_gamma_rs) * (v_K_rs))) * (v_Coupling_Term_x_rs))))))) + (((((v_d_rs) * (v_tau_rs))) * (v_lc_1)))));
    sim_store_f32(dx_base + 7u * stride_sv + nb, ((((v_d_rs) * (((((v_a_rs) + (((v_b_rs) * (v_x_rs))))) - (((v_beta_rs) * (v_y_rs))))))) / (v_tau_rs)));
  }
}
