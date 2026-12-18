// @include "common/tvb_dfun_common.wgsl"
// Auto-generated WGSL kernel for model_id 106: EpileptorCodim3 (precision=complex)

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
    let v_pi: fp64 = FP64_PI;
    let v_b: fp64_complex = c_real_only(fp64_from_float(sim_f32(pk + 0u * B_stride)));
    let v_R: fp64_complex = c_real_only(fp64_from_float(sim_f32(pk + 1u * B_stride)));
    let v_c: fp64_complex = c_real_only(fp64_from_float(sim_f32(pk + 2u * B_stride)));
    let v_dstar: fp64_complex = c_real_only(fp64_from_float(sim_f32(pk + 3u * B_stride)));
    let v_Ks: fp64_complex = c_real_only(fp64_from_float(sim_f32(pk + 4u * B_stride)));
    let v_N: fp64_complex = c_real_only(fp64_from_float(sim_f32(pk + 5u * B_stride)));
    let v_modification: fp64_complex = c_real_only(fp64_from_float(sim_f32(pk + 6u * B_stride)));
    let v_E0: fp64_complex = c_real_only(fp64_from_float(sim_f32(pk + 7u * B_stride)));
    let v_E1: fp64_complex = c_real_only(fp64_from_float(sim_f32(pk + 8u * B_stride)));
    let v_E2: fp64_complex = c_real_only(fp64_from_float(sim_f32(pk + 9u * B_stride)));
    let v_F0: fp64_complex = c_real_only(fp64_from_float(sim_f32(pk + 10u * B_stride)));
    let v_F1: fp64_complex = c_real_only(fp64_from_float(sim_f32(pk + 11u * B_stride)));
    let v_F2: fp64_complex = c_real_only(fp64_from_float(sim_f32(pk + 12u * B_stride)));
    let v_x: fp64_complex = c_real_only(fp64_from_float(sim_f32(x_base + 0u * stride_sv + nb)));
    let v_y: fp64_complex = c_real_only(fp64_from_float(sim_f32(x_base + 1u * stride_sv + nb)));
    let v_z: fp64_complex = c_real_only(fp64_from_float(sim_f32(x_base + 2u * stride_sv + nb)));
    let v_Coupling_Term: fp64_complex = c_real_only(fp64_from_float(sim_f32(c_base + 0u * stride_sv + nb)));
    let v_cos_z: fp64_complex = c_cos(v_z);
    let v_sin_z: fp64_complex = c_sin(v_z);
    let v_mu2: fp64_complex = c_mul(v_R, c_add(c_mul(v_E0, v_cos_z), c_mul(v_F0, v_sin_z)));
    let v_mu1: fp64_complex = c_mul(c_neg(v_R), c_add(c_mul(v_E1, v_cos_z), c_mul(v_F1, v_sin_z)));
    let v_nu: fp64_complex = c_mul(v_R, c_add(c_mul(v_E2, v_cos_z), c_mul(v_F2, v_sin_z)));
    let v_disc: fp64_complex = c_sub(c_div(tvb_sq_c(v_mu1), c_real_only(vec2<f32>(4.0, 0.0))), c_div(tvb_cb_c(v_mu2), c_real_only(vec2<f32>(27.0, 0.0))));
    let v_sqrt_disc: fp64_complex = c_sqrt(c_add(v_disc, c_make(vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 0.0))));
    let v_q1: fp64_complex = c_pow_real(c_add(c_div(v_mu1, c_real_only(vec2<f32>(2.0, 0.0))), v_sqrt_disc), fp64_div(vec2<f32>(1.0, 0.0), vec2<f32>(3.0, 0.0)));
    let v_q2: fp64_complex = c_pow_real(c_sub(c_div(v_mu1, c_real_only(vec2<f32>(2.0, 0.0))), v_sqrt_disc), fp64_div(vec2<f32>(1.0, 0.0), vec2<f32>(3.0, 0.0)));
    let v_xs: fp64_complex = c_real_only(fp64_sel(fp64_eq(c_real_val_c(v_N), vec2<f32>(1.0, 0.0)), c_real_val_c(c_add(v_q1, v_q2)), fp64_sel(fp64_eq(c_real_val_c(v_N), vec2<f32>(2.0, 0.0)), fp64_sub(fp64_mul(fp64_neg(vec2<f32>(0.5, 0.0)), fp64_add(c_real_val_c(v_q1), c_real_val_c(v_q2))), fp64_mul(vec2<f32>(0.866025388, 1.55436251e-08), fp64_sub(c_imag_val_c(v_q1), c_imag_val_c(v_q2)))), fp64_add(fp64_mul(fp64_neg(vec2<f32>(0.5, 0.0)), fp64_add(c_real_val_c(v_q1), c_real_val_c(v_q2))), fp64_mul(vec2<f32>(0.866025388, 1.55436251e-08), fp64_sub(c_imag_val_c(v_q1), c_imag_val_c(v_q2)))))));
    let v_dist: fp64_complex = c_sqrt(c_add(tvb_sq_c(c_sub(v_x, v_xs)), tvb_sq_c(v_y)));
    sim_store_f32(dx_base + 0u * stride_sv + nb, fp64_to_float(c_real_val_c(c_neg(v_y))));
    sim_store_f32(dx_base + 1u * stride_sv + nb, fp64_to_float(c_real_val_c(c_sub(c_sub(c_sub(tvb_cb_c(v_x), c_mul(v_mu2, v_x)), v_mu1), c_mul(v_y, c_add(c_add(v_nu, c_mul(v_b, v_x)), tvb_sq_c(v_x)))))));
    sim_store_f32(dx_base + 2u * stride_sv + nb, fp64_to_float(c_real_val_c(c_mul(c_neg(v_c), c_add(c_add(c_sub(v_dist, v_dstar), c_mul(c_mul(v_modification, c_real_only(vec2<f32>(0.100000001, -1.49011614e-09))), tvb_p7_c(c_sub(v_z, c_real_only(vec2<f32>(0.5, 0.0)))))), c_mul(v_Ks, v_Coupling_Term))))));
  }
}
