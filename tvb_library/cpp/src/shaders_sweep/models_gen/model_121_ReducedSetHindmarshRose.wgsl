// @include "common/tvb_dfun_common.wgsl"
// Auto-generated WGSL kernel for model_id 121: ReducedSetHindmarshRose (precision=float)

var<private> Aik_lit: array<f32, 9> = array<f32, 9>(0.33281657099723816, 0.18525241315364838, 0.33281657099723816, 0.5984538197517395, 0.333111435174942, 0.5984538197517395, 0.33281657099723816, 0.18525241315364838, 0.33281657099723816);
var<private> Bik_lit: array<f32, 9> = array<f32, 9>(0.33281657099723816, 0.5984538197517395, 0.33281657099723816, 0.18525241315364838, 0.333111435174942, 0.18525241315364838, 0.33281657099723816, 0.5984538197517395, 0.33281657099723816);
var<private> Cik_lit: array<f32, 9> = array<f32, 9>(0.33281657099723816, 0.18525241315364838, 0.33281657099723816, 0.5984538197517395, 0.333111435174942, 0.5984538197517395, 0.33281657099723816, 0.18525241315364838, 0.33281657099723816);
var<private> IE_i_lit: array<f32, 3> = array<f32, 3>(2.514455556869507, 1.6770145893096924, 3.5112500190734863);
var<private> II_i_lit: array<f32, 3> = array<f32, 3>(2.514455556869507, 1.6770145893096924, 3.5112500190734863);
var<private> a_i_lit: array<f32, 3> = array<f32, 3>(1.1996982097625732, 3.8721678256988525, 1.1996982097625732);
var<private> b_i_lit: array<f32, 3> = array<f32, 3>(3.285922050476074, 5.903347492218018, 3.285922050476074);
var<private> c_i_lit: array<f32, 3> = array<f32, 3>(0.9129857420921326, 0.5081862807273865, 0.9129857420921326);
var<private> d_i_lit: array<f32, 3> = array<f32, 3>(5.476536750793457, 9.838912010192871, 5.476536750793457);
var<private> e_i_lit: array<f32, 3> = array<f32, 3>(1.1996982097625732, 3.8721678256988525, 1.1996982097625732);
var<private> f_i_lit: array<f32, 3> = array<f32, 3>(3.285922050476074, 5.903347492218018, 3.285922050476074);
var<private> h_i_lit: array<f32, 3> = array<f32, 3>(0.9129857420921326, 0.5081862807273865, 0.9129857420921326);
var<private> m_i_lit: array<f32, 3> = array<f32, 3>(-0.035058651119470596, -0.019514352083206177, -0.035058651119470596);
var<private> n_i_lit: array<f32, 3> = array<f32, 3>(-0.035058651119470596, -0.019514352083206177, -0.035058651119470596);
var<private> p_i_lit: array<f32, 3> = array<f32, 3>(5.476536750793457, 9.838912010192871, 5.476536750793457);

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
  let derived_sz: u32 = sn_desc(s, 13u);
  let derived_base: u32 = sn_desc(s, 56u);
  var x_base: u32 = 0u;
  var dx_base: u32 = 0u;
  dfun_stage_offsets(s, stage, &x_base, &dx_base);
  let c_base: u32 = sn_desc(s, 52u);
  let p_base: u32 = sn_desc(s, 55u);
  let lc_base: u32 = sn_desc(s, 58u);
  let dm_mat_sz: u32 = n_modes * n_modes;
  let dm_vec_sz: u32 = n_modes;
  let off_Aik: u32 = 0u;
  let off_Bik: u32 = off_Aik + dm_mat_sz;
  let off_Cik: u32 = off_Bik + dm_mat_sz;
  let off_IE_i: u32 = off_Cik + dm_mat_sz;
  let off_II_i: u32 = off_IE_i + dm_vec_sz;
  let off_a_i: u32 = off_II_i + dm_vec_sz;
  let off_b_i: u32 = off_a_i + dm_vec_sz;
  let off_c_i: u32 = off_b_i + dm_vec_sz;
  let off_d_i: u32 = off_c_i + dm_vec_sz;
  let off_e_i: u32 = off_d_i + dm_vec_sz;
  let off_f_i: u32 = off_e_i + dm_vec_sz;
  let off_h_i: u32 = off_f_i + dm_vec_sz;
  let off_m_i: u32 = off_h_i + dm_vec_sz;
  let off_n_i: u32 = off_m_i + dm_vec_sz;
  let off_p_i: u32 = off_n_i + dm_vec_sz;
  let nm_total: u32 = n_nodes * n_modes;
  let total: u32 = nm_total * B_batch;
  let step_g: u32 = nwg.x * 64u;
  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let nm: u32 = tid / B_batch;
    let row: u32 = tid - nm * B_batch;
    let node: u32 = nm / n_modes;
    let mode: u32 = nm - node * n_modes;
    let nb0: u32 = node * n_modes * B_stride + row;
    let nb: u32 = nm * B_stride + row;
    let stride_sv: u32 = nm_total * B_stride;
    let pk: u32 = p_base + node * n_parm * B_stride + row;
    let v_pi: f32 = TVB_PI_F;
    var v_lc_0: f32 = 0.0;
    if (has_lc != 0u && n_lc > 0u) {
      v_lc_0 = sim_f32(lc_base + 0u * stride_sv + nb);
    }
    let v_r: f32 = sim_f32(pk + 0u * B_stride);
    let v_a: f32 = sim_f32(pk + 1u * B_stride);
    let v_b: f32 = sim_f32(pk + 2u * B_stride);
    let v_c: f32 = sim_f32(pk + 3u * B_stride);
    let v_d: f32 = sim_f32(pk + 4u * B_stride);
    let v_s: f32 = sim_f32(pk + 5u * B_stride);
    let v_xo: f32 = sim_f32(pk + 6u * B_stride);
    let v_K11: f32 = sim_f32(pk + 7u * B_stride);
    let v_K12: f32 = sim_f32(pk + 8u * B_stride);
    let v_K21: f32 = sim_f32(pk + 9u * B_stride);
    let v_sigma: f32 = sim_f32(pk + 10u * B_stride);
    let v_mu: f32 = sim_f32(pk + 11u * B_stride);
    let v_xi: f32 = sim_f32(x_base + 0u * stride_sv + nb);
    let v_eta: f32 = sim_f32(x_base + 1u * stride_sv + nb);
    let v_tau: f32 = sim_f32(x_base + 2u * stride_sv + nb);
    let v_alpha: f32 = sim_f32(x_base + 3u * stride_sv + nb);
    let v_beta: f32 = sim_f32(x_base + 4u * stride_sv + nb);
    let v_gamma: f32 = sim_f32(x_base + 5u * stride_sv + nb);
    var v_IE_i_f: f32 = 0.0;
    if (derived_base != 0xFFFFFFFFu) {
      v_IE_i_f = sim_f32(derived_base + (off_IE_i + mode) * B_stride + row);
    } else if (n_modes == 3u && mode < 3u) {
      v_IE_i_f = IE_i_lit[mode];
    }
    let v_IE_i: f32 = v_IE_i_f;
    var v_II_i_f: f32 = 0.0;
    if (derived_base != 0xFFFFFFFFu) {
      v_II_i_f = sim_f32(derived_base + (off_II_i + mode) * B_stride + row);
    } else if (n_modes == 3u && mode < 3u) {
      v_II_i_f = II_i_lit[mode];
    }
    let v_II_i: f32 = v_II_i_f;
    var v_a_i_f: f32 = 0.0;
    if (derived_base != 0xFFFFFFFFu) {
      v_a_i_f = sim_f32(derived_base + (off_a_i + mode) * B_stride + row);
    } else if (n_modes == 3u && mode < 3u) {
      v_a_i_f = a_i_lit[mode];
    }
    let v_a_i: f32 = v_a_i_f;
    var v_b_i_f: f32 = 0.0;
    if (derived_base != 0xFFFFFFFFu) {
      v_b_i_f = sim_f32(derived_base + (off_b_i + mode) * B_stride + row);
    } else if (n_modes == 3u && mode < 3u) {
      v_b_i_f = b_i_lit[mode];
    }
    let v_b_i: f32 = v_b_i_f;
    var v_c_i_f: f32 = 0.0;
    if (derived_base != 0xFFFFFFFFu) {
      v_c_i_f = sim_f32(derived_base + (off_c_i + mode) * B_stride + row);
    } else if (n_modes == 3u && mode < 3u) {
      v_c_i_f = c_i_lit[mode];
    }
    let v_c_i: f32 = v_c_i_f;
    var v_d_i_f: f32 = 0.0;
    if (derived_base != 0xFFFFFFFFu) {
      v_d_i_f = sim_f32(derived_base + (off_d_i + mode) * B_stride + row);
    } else if (n_modes == 3u && mode < 3u) {
      v_d_i_f = d_i_lit[mode];
    }
    let v_d_i: f32 = v_d_i_f;
    var v_e_i_f: f32 = 0.0;
    if (derived_base != 0xFFFFFFFFu) {
      v_e_i_f = sim_f32(derived_base + (off_e_i + mode) * B_stride + row);
    } else if (n_modes == 3u && mode < 3u) {
      v_e_i_f = e_i_lit[mode];
    }
    let v_e_i: f32 = v_e_i_f;
    var v_f_i_f: f32 = 0.0;
    if (derived_base != 0xFFFFFFFFu) {
      v_f_i_f = sim_f32(derived_base + (off_f_i + mode) * B_stride + row);
    } else if (n_modes == 3u && mode < 3u) {
      v_f_i_f = f_i_lit[mode];
    }
    let v_f_i: f32 = v_f_i_f;
    var v_h_i_f: f32 = 0.0;
    if (derived_base != 0xFFFFFFFFu) {
      v_h_i_f = sim_f32(derived_base + (off_h_i + mode) * B_stride + row);
    } else if (n_modes == 3u && mode < 3u) {
      v_h_i_f = h_i_lit[mode];
    }
    let v_h_i: f32 = v_h_i_f;
    var v_m_i_f: f32 = 0.0;
    if (derived_base != 0xFFFFFFFFu) {
      v_m_i_f = sim_f32(derived_base + (off_m_i + mode) * B_stride + row);
    } else if (n_modes == 3u && mode < 3u) {
      v_m_i_f = m_i_lit[mode];
    }
    let v_m_i: f32 = v_m_i_f;
    var v_n_i_f: f32 = 0.0;
    if (derived_base != 0xFFFFFFFFu) {
      v_n_i_f = sim_f32(derived_base + (off_n_i + mode) * B_stride + row);
    } else if (n_modes == 3u && mode < 3u) {
      v_n_i_f = n_i_lit[mode];
    }
    let v_n_i: f32 = v_n_i_f;
    var v_p_i_f: f32 = 0.0;
    if (derived_base != 0xFFFFFFFFu) {
      v_p_i_f = sim_f32(derived_base + (off_p_i + mode) * B_stride + row);
    } else if (n_modes == 3u && mode < 3u) {
      v_p_i_f = p_i_lit[mode];
    }
    let v_p_i: f32 = v_p_i_f;
    var v_c_xi_sum: f32 = 0.0;
    for (var jj: u32 = 0u; jj < n_modes; jj += 1u) {
      v_c_xi_sum += sim_f32(c_base + 0u * stride_sv + nb0 + jj * B_stride);
    }
    var v_c_xi: f32 = v_c_xi_sum;
    v_c_xi = (v_c_xi + (v_lc_0));
    var v_c_alpha_sum: f32 = 0.0;
    for (var jj: u32 = 0u; jj < n_modes; jj += 1u) {
      v_c_alpha_sum += sim_f32(c_base + 1u * stride_sv + nb0 + jj * B_stride);
    }
    let v_c_alpha: f32 = v_c_alpha_sum;
    var v_Axi_sum: f32 = 0.0;
    for (var jj: u32 = 0u; jj < n_modes; jj += 1u) {
      var _mval: f32 = 0.0;
      if (derived_base != 0xFFFFFFFFu) {
        _mval = sim_f32(derived_base + (off_Aik + jj * n_modes + mode) * B_stride + row);
      } else if (n_modes == 3u && jj < 3u && mode < 3u) {
        _mval = Aik_lit[jj * 3u + mode];
      }
      v_Axi_sum += _mval * sim_f32(x_base + 0u * stride_sv + nb0 + jj * B_stride);
    }
    let v_Axi: f32 = v_Axi_sum;
    var v_Balpha_sum: f32 = 0.0;
    for (var jj: u32 = 0u; jj < n_modes; jj += 1u) {
      var _mval: f32 = 0.0;
      if (derived_base != 0xFFFFFFFFu) {
        _mval = sim_f32(derived_base + (off_Bik + jj * n_modes + mode) * B_stride + row);
      } else if (n_modes == 3u && jj < 3u && mode < 3u) {
        _mval = Bik_lit[jj * 3u + mode];
      }
      v_Balpha_sum += _mval * sim_f32(x_base + 3u * stride_sv + nb0 + jj * B_stride);
    }
    let v_Balpha: f32 = v_Balpha_sum;
    var v_Cxi_sum: f32 = 0.0;
    for (var jj: u32 = 0u; jj < n_modes; jj += 1u) {
      var _mval: f32 = 0.0;
      if (derived_base != 0xFFFFFFFFu) {
        _mval = sim_f32(derived_base + (off_Cik + jj * n_modes + mode) * B_stride + row);
      } else if (n_modes == 3u && jj < 3u && mode < 3u) {
        _mval = Cik_lit[jj * 3u + mode];
      }
      v_Cxi_sum += _mval * sim_f32(x_base + 0u * stride_sv + nb0 + jj * B_stride);
    }
    let v_Cxi: f32 = v_Cxi_sum;
    sim_store_f32(dx_base + 0u * stride_sv + nb, ((((((((((((((v_eta) - (((v_a_i) * (tvb_cb_f(v_xi)))))) + (((v_b_i) * (tvb_sq_f(v_xi)))))) - (v_tau))) + (((v_K11) * (((v_Axi) - (v_xi))))))) - (((v_K12) * (((v_Balpha) - (v_xi))))))) + (v_IE_i))) + (v_c_xi)));
    sim_store_f32(dx_base + 1u * stride_sv + nb, ((((v_c_i) - (((v_d_i) * (tvb_sq_f(v_xi)))))) - (v_eta)));
    sim_store_f32(dx_base + 2u * stride_sv + nb, ((((((((v_r) * (v_s))) * (v_xi))) - (((v_r) * (v_tau))))) - (v_m_i)));
    sim_store_f32(dx_base + 3u * stride_sv + nb, ((((((((((((v_beta) - (((v_e_i) * (tvb_cb_f(v_alpha)))))) + (((v_f_i) * (tvb_sq_f(v_alpha)))))) - (v_gamma))) + (((v_K21) * (((v_Cxi) - (v_alpha))))))) + (v_II_i))) + (v_c_xi)));
    sim_store_f32(dx_base + 4u * stride_sv + nb, ((((v_h_i) - (((v_p_i) * (tvb_sq_f(v_alpha)))))) - (v_beta)));
    sim_store_f32(dx_base + 5u * stride_sv + nb, ((((((((v_r) * (v_s))) * (v_alpha))) - (((v_r) * (v_gamma))))) - (v_n_i)));
  }
}
