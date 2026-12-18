// @include "common/tvb_dfun_common.wgsl"
// Auto-generated WGSL kernel for model_id 111: GastSollaKennedy (precision=float)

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
    let v_C: f32 = sim_f32(pk + 0u * B_stride);
    let v_k: f32 = sim_f32(pk + 1u * B_stride);
    let v_v_r: f32 = sim_f32(pk + 2u * B_stride);
    let v_v_theta: f32 = sim_f32(pk + 3u * B_stride);
    let v_b: f32 = sim_f32(pk + 4u * B_stride);
    let v_tau_u: f32 = sim_f32(pk + 5u * B_stride);
    let v_tau_s: f32 = sim_f32(pk + 6u * B_stride);
    let v_kappa: f32 = sim_f32(pk + 7u * B_stride);
    let v_Delta: f32 = sim_f32(pk + 8u * B_stride);
    let v_I: f32 = sim_f32(pk + 9u * B_stride);
    let v_C_i: f32 = sim_f32(pk + 10u * B_stride);
    let v_k_i: f32 = sim_f32(pk + 11u * B_stride);
    let v_v_r_i: f32 = sim_f32(pk + 12u * B_stride);
    let v_v_theta_i: f32 = sim_f32(pk + 13u * B_stride);
    let v_b_i: f32 = sim_f32(pk + 14u * B_stride);
    let v_tau_u_i: f32 = sim_f32(pk + 15u * B_stride);
    let v_tau_s_i: f32 = sim_f32(pk + 16u * B_stride);
    let v_kappa_i: f32 = sim_f32(pk + 17u * B_stride);
    let v_Delta_i: f32 = sim_f32(pk + 18u * B_stride);
    let v_I_i: f32 = sim_f32(pk + 19u * B_stride);
    let v_J_rr: f32 = sim_f32(pk + 20u * B_stride);
    let v_J_rf: f32 = sim_f32(pk + 21u * B_stride);
    let v_J_fr: f32 = sim_f32(pk + 22u * B_stride);
    let v_J_ff: f32 = sim_f32(pk + 23u * B_stride);
    let v_E_AMPA: f32 = sim_f32(pk + 24u * B_stride);
    let v_E_GABA: f32 = sim_f32(pk + 25u * B_stride);
    let v_cr: f32 = sim_f32(pk + 26u * B_stride);
    let v_cv: f32 = sim_f32(pk + 27u * B_stride);
    let v_r: f32 = sim_f32(x_base + 0u * stride_sv + nb);
    let v_v: f32 = sim_f32(x_base + 1u * stride_sv + nb);
    let v_u: f32 = sim_f32(x_base + 2u * stride_sv + nb);
    let v_s: f32 = sim_f32(x_base + 3u * stride_sv + nb);
    let v_r_i: f32 = sim_f32(x_base + 4u * stride_sv + nb);
    let v_v_i: f32 = sim_f32(x_base + 5u * stride_sv + nb);
    let v_u_i: f32 = sim_f32(x_base + 6u * stride_sv + nb);
    let v_s_i: f32 = sim_f32(x_base + 7u * stride_sv + nb);
    let v_Coupling_Term_r: f32 = sim_f32(c_base + 0u * stride_sv + nb);
    let v_Coupling_Term_V: f32 = sim_f32(c_base + 1u * stride_sv + nb);
    sim_store_f32(dx_base + 0u * stride_sv + nb, ((((((v_r) * (((((((v_k) * (((((((2.0) * (v_v))) - (v_v_r))) - (v_v_theta))))) - (((v_s) * (v_J_rr))))) - (((v_s_i) * (v_J_rf))))))) + (((((((((v_Delta) * (tvb_sq_f(v_k)))) * (tvb_sign_f(((v_v) - (v_v_r)))))) * (((v_v) - (v_v_r))))) / (((v_pi) * (v_C))))))) / (v_C)));
    sim_store_f32(dx_base + 1u * stride_sv + nb, ((((((((((((((((((((((-3.1415927410125732) * (v_C))) * (v_r))) * (((((v_Delta) * (tvb_sign_f(((v_v) - (v_v_r)))))) + (((((((v_pi) * (v_C))) * (v_r))) / (v_k))))))) + (v_I))) + (((((v_s) * (v_J_rr))) * (((v_E_AMPA) - (v_v))))))) + (((((v_s_i) * (v_J_rf))) * (((v_E_GABA) - (v_v))))))) + (((((v_k) * (((v_v) - (v_v_r))))) * (((v_v) - (v_v_theta))))))) - (v_u))) + (((v_cr) * (v_Coupling_Term_r))))) + (((v_cv) * (v_Coupling_Term_V))))) / (v_C)));
    sim_store_f32(dx_base + 2u * stride_sv + nb, ((((((((v_b) * (((v_v) - (v_v_r))))) / (v_tau_u))) - (((v_u) / (v_tau_u))))) + (((v_kappa) * (v_r)))));
    sim_store_f32(dx_base + 3u * stride_sv + nb, (((((-(v_s))) / (v_tau_s))) + (v_r)));
    sim_store_f32(dx_base + 4u * stride_sv + nb, ((((((v_r_i) * (((((((v_k_i) * (((((((2.0) * (v_v_i))) - (v_v_r_i))) - (v_v_theta_i))))) - (((v_s) * (v_J_fr))))) - (((v_s_i) * (v_J_ff))))))) + (((((((((v_Delta_i) * (tvb_sq_f(v_k_i)))) * (tvb_sign_f(((v_v_i) - (v_v_r_i)))))) * (((v_v_i) - (v_v_r_i))))) / (((v_pi) * (v_C_i))))))) / (v_C_i)));
    sim_store_f32(dx_base + 5u * stride_sv + nb, ((((((((((((((((((-3.1415927410125732) * (v_C_i))) * (v_r_i))) * (((((v_Delta_i) * (tvb_sign_f(((v_v_i) - (v_v_r_i)))))) + (((((((v_pi) * (v_C_i))) * (v_r_i))) / (v_k_i))))))) + (v_I_i))) + (((((v_s) * (v_J_fr))) * (((v_E_AMPA) - (v_v_i))))))) + (((((v_s_i) * (v_J_ff))) * (((v_E_GABA) - (v_v_i))))))) + (((((v_k_i) * (((v_v_i) - (v_v_r_i))))) * (((v_v_i) - (v_v_theta_i))))))) - (v_u_i))) / (v_C_i)));
    sim_store_f32(dx_base + 6u * stride_sv + nb, ((((((((v_b_i) * (((v_v_i) - (v_v_r_i))))) / (v_tau_u_i))) - (((v_u_i) / (v_tau_u_i))))) + (((v_kappa_i) * (v_r_i)))));
    sim_store_f32(dx_base + 7u * stride_sv + nb, (((((-(v_s_i))) / (v_tau_s_i))) + (v_r_i)));
  }
}
