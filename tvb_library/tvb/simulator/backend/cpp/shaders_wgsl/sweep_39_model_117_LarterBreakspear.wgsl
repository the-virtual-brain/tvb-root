// @include "common/tvb_dfun_common.wgsl"
// Auto-generated WGSL kernel for model_id 117: LarterBreakspear (precision=float)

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
    let v_gCa: f32 = sim_f32(pk + 0u * B_stride);
    let v_gK: f32 = sim_f32(pk + 1u * B_stride);
    let v_gL: f32 = sim_f32(pk + 2u * B_stride);
    let v_phi: f32 = sim_f32(pk + 3u * B_stride);
    let v_gNa: f32 = sim_f32(pk + 4u * B_stride);
    let v_TK: f32 = sim_f32(pk + 5u * B_stride);
    let v_TCa: f32 = sim_f32(pk + 6u * B_stride);
    let v_TNa: f32 = sim_f32(pk + 7u * B_stride);
    let v_VCa: f32 = sim_f32(pk + 8u * B_stride);
    let v_VK: f32 = sim_f32(pk + 9u * B_stride);
    let v_VL: f32 = sim_f32(pk + 10u * B_stride);
    let v_VNa: f32 = sim_f32(pk + 11u * B_stride);
    let v_d_K: f32 = sim_f32(pk + 12u * B_stride);
    let v_d_Na: f32 = sim_f32(pk + 13u * B_stride);
    let v_d_Ca: f32 = sim_f32(pk + 14u * B_stride);
    let v_tau_K: f32 = sim_f32(pk + 15u * B_stride);
    let v_aei: f32 = sim_f32(pk + 16u * B_stride);
    let v_aie: f32 = sim_f32(pk + 17u * B_stride);
    let v_b: f32 = sim_f32(pk + 18u * B_stride);
    let v_C: f32 = sim_f32(pk + 19u * B_stride);
    let v_ane: f32 = sim_f32(pk + 20u * B_stride);
    let v_ani: f32 = sim_f32(pk + 21u * B_stride);
    let v_aee: f32 = sim_f32(pk + 22u * B_stride);
    let v_Iext: f32 = sim_f32(pk + 23u * B_stride);
    let v_rNMDA: f32 = sim_f32(pk + 24u * B_stride);
    let v_VT: f32 = sim_f32(pk + 25u * B_stride);
    let v_d_V: f32 = sim_f32(pk + 26u * B_stride);
    let v_ZT: f32 = sim_f32(pk + 27u * B_stride);
    let v_d_Z: f32 = sim_f32(pk + 28u * B_stride);
    let v_QV_max: f32 = sim_f32(pk + 29u * B_stride);
    let v_QZ_max: f32 = sim_f32(pk + 30u * B_stride);
    let v_t_scale: f32 = sim_f32(pk + 31u * B_stride);
    let v_V: f32 = sim_f32(x_base + 0u * stride_sv + nb);
    let v_W: f32 = sim_f32(x_base + 1u * stride_sv + nb);
    let v_Z: f32 = sim_f32(x_base + 2u * stride_sv + nb);
    let v_Coupling_Term: f32 = sim_f32(c_base + 0u * stride_sv + nb);
    let v_m_Ca: f32 = ((0.5) * (((1.0) + (tanh(((((v_V) - (v_TCa))) / (v_d_Ca)))))));
    let v_m_Na: f32 = ((0.5) * (((1.0) + (tanh(((((v_V) - (v_TNa))) / (v_d_Na)))))));
    let v_m_K: f32 = ((0.5) * (((1.0) + (tanh(((((v_V) - (v_TK))) / (v_d_K)))))));
    let v_QV: f32 = ((((0.5) * (v_QV_max))) * (((1.0) + (tanh(((((v_V) - (v_VT))) / (v_d_V)))))));
    let v_QZ: f32 = ((((0.5) * (v_QZ_max))) * (((1.0) + (tanh(((((v_Z) - (v_ZT))) / (v_d_Z)))))));
    sim_store_f32(dx_base + 0u * stride_sv + nb, ((v_t_scale) * ((((((((((((((((-(((((v_gCa) + (((((((((1.0) - (v_C))) * (v_rNMDA))) * (v_aee))) * (((v_QV) + (v_lc_0))))))) + (((((((v_C) * (v_rNMDA))) * (v_aee))) * (v_Coupling_Term))))))) * (v_m_Ca))) * (((v_V) - (v_VCa))))) - (((((v_gK) * (v_W))) * (((v_V) - (v_VK))))))) - (((v_gL) * (((v_V) - (v_VL))))))) - (((((((((v_gNa) * (v_m_Na))) + (((((((1.0) - (v_C))) * (v_aee))) * (((v_QV) + (v_lc_0))))))) + (((((v_C) * (v_aee))) * (v_Coupling_Term))))) * (((v_V) - (v_VNa))))))) - (((((v_aie) * (v_Z))) * (v_QZ))))) + (((v_ane) * (v_Iext)))))));
    sim_store_f32(dx_base + 1u * stride_sv + nb, ((((((v_t_scale) * (v_phi))) * (((v_m_K) - (v_W))))) / (v_tau_K)));
    sim_store_f32(dx_base + 2u * stride_sv + nb, ((((v_t_scale) * (v_b))) * (((((v_ani) * (v_Iext))) + (((((v_aei) * (v_V))) * (v_QV)))))));
  }
}
