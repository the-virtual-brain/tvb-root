// @include "common/tvb_dfun_common.wgsl"
// Auto-generated WGSL kernel for model_id 126: ZetterbergJansen (precision=float)

fn h_sigm_zj(v_sv: f32, v_e0: f32, v_rho_1: f32, v_rho_2: f32) -> f32 {
  let v_pi: f32 = TVB_PI_F;
  return tvb_div_one_plus_exp_f(((2.0) * (v_e0)), ((v_rho_1) * (((v_rho_2) - (v_sv)))));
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
    let v_He: f32 = sim_f32(pk + 0u * B_stride);
    let v_Hi: f32 = sim_f32(pk + 1u * B_stride);
    let v_ke: f32 = sim_f32(pk + 2u * B_stride);
    let v_ki: f32 = sim_f32(pk + 3u * B_stride);
    let v_e0: f32 = sim_f32(pk + 4u * B_stride);
    let v_rho_1: f32 = sim_f32(pk + 5u * B_stride);
    let v_rho_2: f32 = sim_f32(pk + 6u * B_stride);
    let v_gamma_1: f32 = sim_f32(pk + 7u * B_stride);
    let v_gamma_2: f32 = sim_f32(pk + 8u * B_stride);
    let v_gamma_3: f32 = sim_f32(pk + 9u * B_stride);
    let v_gamma_4: f32 = sim_f32(pk + 10u * B_stride);
    let v_gamma_5: f32 = sim_f32(pk + 11u * B_stride);
    let v_gamma_1T: f32 = sim_f32(pk + 12u * B_stride);
    let v_gamma_2T: f32 = sim_f32(pk + 13u * B_stride);
    let v_gamma_3T: f32 = sim_f32(pk + 14u * B_stride);
    let v_P: f32 = sim_f32(pk + 15u * B_stride);
    let v_U: f32 = sim_f32(pk + 16u * B_stride);
    let v_Q: f32 = sim_f32(pk + 17u * B_stride);
    let v_v1: f32 = sim_f32(x_base + 0u * stride_sv + nb);
    let v_y1: f32 = sim_f32(x_base + 1u * stride_sv + nb);
    let v_v2: f32 = sim_f32(x_base + 2u * stride_sv + nb);
    let v_y2: f32 = sim_f32(x_base + 3u * stride_sv + nb);
    let v_v3: f32 = sim_f32(x_base + 4u * stride_sv + nb);
    let v_y3: f32 = sim_f32(x_base + 5u * stride_sv + nb);
    let v_v4: f32 = sim_f32(x_base + 6u * stride_sv + nb);
    let v_y4: f32 = sim_f32(x_base + 7u * stride_sv + nb);
    let v_v5: f32 = sim_f32(x_base + 8u * stride_sv + nb);
    let v_y5: f32 = sim_f32(x_base + 9u * stride_sv + nb);
    let v_v6: f32 = sim_f32(x_base + 10u * stride_sv + nb);
    let v_v7: f32 = sim_f32(x_base + 11u * stride_sv + nb);
    let v_Coupling_Term: f32 = ((sim_f32(c_base + 0u * stride_sv + nb)) + (v_lc_0));
    let v_Heke: f32 = ((v_He) * (v_ke));
    let v_Hiki: f32 = ((v_Hi) * (v_ki));
    let v_ke_2: f32 = ((2.0) * (v_ke));
    let v_ki_2: f32 = ((2.0) * (v_ki));
    let v_keke: f32 = ((v_ke) * (v_ke));
    let v_kiki: f32 = ((v_ki) * (v_ki));
    let v_sigm_v2_v3: f32 = h_sigm_zj(((v_v2) - (v_v3)), v_e0, v_rho_1, v_rho_2);
    let v_sigm_v1: f32 = h_sigm_zj(v_v1, v_e0, v_rho_1, v_rho_2);
    let v_sigm_v4_v5: f32 = h_sigm_zj(((v_v4) - (v_v5)), v_e0, v_rho_1, v_rho_2);
    let v_coupled_input: f32 = h_sigm_zj(v_Coupling_Term, v_e0, v_rho_1, v_rho_2);
    sim_store_f32(dx_base + 0u * stride_sv + nb, v_y1);
    sim_store_f32(dx_base + 1u * stride_sv + nb, ((((((v_Heke) * (((((v_gamma_1) * (v_sigm_v2_v3))) + (((v_gamma_1T) * (((v_U) + (v_coupled_input))))))))) - (((v_ke_2) * (v_y1))))) - (((v_keke) * (v_v1)))));
    sim_store_f32(dx_base + 2u * stride_sv + nb, v_y2);
    sim_store_f32(dx_base + 3u * stride_sv + nb, ((((((v_Heke) * (((((v_gamma_2) * (v_sigm_v1))) + (((v_gamma_2T) * (((v_P) + (v_coupled_input))))))))) - (((v_ke_2) * (v_y2))))) - (((v_keke) * (v_v2)))));
    sim_store_f32(dx_base + 4u * stride_sv + nb, v_y3);
    sim_store_f32(dx_base + 5u * stride_sv + nb, ((((((v_Hiki) * (((v_gamma_4) * (v_sigm_v4_v5))))) - (((v_ki_2) * (v_y3))))) - (((v_kiki) * (v_v3)))));
    sim_store_f32(dx_base + 6u * stride_sv + nb, v_y4);
    sim_store_f32(dx_base + 7u * stride_sv + nb, ((((((v_Heke) * (((((v_gamma_3) * (v_sigm_v2_v3))) + (((v_gamma_3T) * (((v_Q) + (v_coupled_input))))))))) - (((v_ke_2) * (v_y4))))) - (((v_keke) * (v_v4)))));
    sim_store_f32(dx_base + 8u * stride_sv + nb, v_y5);
    sim_store_f32(dx_base + 9u * stride_sv + nb, ((((((v_Hiki) * (((v_gamma_5) * (v_sigm_v4_v5))))) - (((v_ki_2) * (v_y5))))) - (((v_kiki) * (v_v5)))));
    sim_store_f32(dx_base + 10u * stride_sv + nb, ((v_y2) - (v_y3)));
    sim_store_f32(dx_base + 11u * stride_sv + nb, ((v_y4) - (v_y5)));
  }
}
