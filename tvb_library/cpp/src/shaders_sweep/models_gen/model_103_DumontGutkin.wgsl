// @include "common/tvb_dfun_common.wgsl"
// Auto-generated WGSL kernel for model_id 103: DumontGutkin (precision=float)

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
    let v_I_e: f32 = sim_f32(pk + 0u * B_stride);
    let v_Delta_e: f32 = sim_f32(pk + 1u * B_stride);
    let v_eta_e: f32 = sim_f32(pk + 2u * B_stride);
    let v_tau_e: f32 = sim_f32(pk + 3u * B_stride);
    let v_I_i: f32 = sim_f32(pk + 4u * B_stride);
    let v_Delta_i: f32 = sim_f32(pk + 5u * B_stride);
    let v_eta_i: f32 = sim_f32(pk + 6u * B_stride);
    let v_tau_i: f32 = sim_f32(pk + 7u * B_stride);
    let v_tau_s: f32 = sim_f32(pk + 8u * B_stride);
    let v_J_ee: f32 = sim_f32(pk + 9u * B_stride);
    let v_J_ei: f32 = sim_f32(pk + 10u * B_stride);
    let v_J_ie: f32 = sim_f32(pk + 11u * B_stride);
    let v_J_ii: f32 = sim_f32(pk + 12u * B_stride);
    let v_Gamma: f32 = sim_f32(pk + 13u * B_stride);
    let v_r_e: f32 = sim_f32(x_base + 0u * stride_sv + nb);
    let v_V_e: f32 = sim_f32(x_base + 1u * stride_sv + nb);
    let v_s_ee: f32 = sim_f32(x_base + 2u * stride_sv + nb);
    let v_s_ei: f32 = sim_f32(x_base + 3u * stride_sv + nb);
    let v_r_i: f32 = sim_f32(x_base + 4u * stride_sv + nb);
    let v_V_i: f32 = sim_f32(x_base + 5u * stride_sv + nb);
    let v_s_ie: f32 = sim_f32(x_base + 6u * stride_sv + nb);
    let v_s_ii: f32 = sim_f32(x_base + 7u * stride_sv + nb);
    let v_Coupling_Term: f32 = sim_f32(c_base + 0u * stride_sv + nb);
    sim_store_f32(dx_base + 0u * stride_sv + nb, ((((1.0) / (v_tau_e))) * (((((v_Delta_e) / (((v_pi) * (v_tau_e))))) + (((((2.0) * (v_V_e))) * (v_r_e)))))));
    sim_store_f32(dx_base + 1u * stride_sv + nb, ((((1.0) / (v_tau_e))) * (((((((((((tvb_sq_f(v_V_e)) + (v_eta_e))) - (((((tvb_sq_f(v_tau_e)) * (9.869604110717773))) * (tvb_sq_f(v_r_e)))))) + (((v_tau_e) * (v_s_ee))))) - (((v_tau_e) * (v_s_ei))))) + (v_I_e)))));
    sim_store_f32(dx_base + 2u * stride_sv + nb, ((((1.0) / (v_tau_s))) * ((((((-(v_s_ee))) + (((v_J_ee) * (v_r_e))))) + (v_Coupling_Term)))));
    sim_store_f32(dx_base + 3u * stride_sv + nb, ((((1.0) / (v_tau_s))) * ((((-(v_s_ei))) + (((v_J_ei) * (v_r_i)))))));
    sim_store_f32(dx_base + 4u * stride_sv + nb, ((((1.0) / (v_tau_i))) * (((((v_Delta_i) / (((v_pi) * (v_tau_i))))) + (((((2.0) * (v_V_i))) * (v_r_i)))))));
    sim_store_f32(dx_base + 5u * stride_sv + nb, ((((1.0) / (v_tau_i))) * (((((((((((tvb_sq_f(v_V_i)) + (v_eta_i))) - (((((tvb_sq_f(v_tau_i)) * (9.869604110717773))) * (tvb_sq_f(v_r_i)))))) + (((v_tau_i) * (v_s_ie))))) - (((v_tau_i) * (v_s_ii))))) + (v_I_i)))));
    sim_store_f32(dx_base + 6u * stride_sv + nb, ((((1.0) / (v_tau_s))) * ((((((-(v_s_ie))) + (((v_J_ie) * (v_r_e))))) + (((v_Gamma) * (v_Coupling_Term)))))));
    sim_store_f32(dx_base + 7u * stride_sv + nb, ((((1.0) / (v_tau_s))) * ((((-(v_s_ii))) + (((v_J_ii) * (v_r_i)))))));
  }
}
