// @include "common/tvb_dfun_common.wgsl"

// Handwritten WGSL model_id 12: CerebellarMF (fp64)

fn crbl_threshold(muV: fp64, sigV: fp64, TvN: fp64, muGn: fp64, P: array<fp64, 5>) -> fp64 {
  let V: fp64 = fp64_div(fp64_add(muV, vec2<f32>(60.0, 0.0)), vec2<f32>(10.0, 0.0));
  let S: fp64 = fp64_div(fp64_sub(sigV, vec2<f32>(4.0, 0.0)), vec2<f32>(6.0, 0.0));
  let T: fp64 = fp64_sub(TvN, FP64_HALF);
  let r: fp64 = fp64_add(P[0], fp64_add(fp64_mul(P[1], V), fp64_add(fp64_mul(P[2], S), fp64_mul(P[3], T))));
  return fp64_add(r, fp64_mul(P[4], fp64_log(muGn)));
}

fn crbl_firing_rate(muV: fp64, sigV: fp64, TvN: fp64, Vthre: fp64,
                    Gl: fp64, Cm: fp64, alpha: fp64) -> fp64 {
  let pre: fp64 = fp64_mul(fp64_div(FP64_HALF, TvN), fp64_div(Gl, Cm));
  let arg: fp64 = fp64_div(fp64_sub(Vthre, muV), fp64_mul(FP64_SQRT2, sigV));
  return fp64_mul(fp64_mul(pre, fp64_erfc(arg)), alpha);
}

fn crbl_TF_2d(Fe: fp64, Fi: fp64, Fe_ext: fp64, Fi_ext: fp64,
              Q_e: fp64, tau_e: fp64, Ee: fp64, Q_i: fp64, tau_i: fp64, Ei: fp64,
              Gl: fp64, Cm: fp64, El: fp64, Ke: fp64, Ki: fp64, alpha: fp64,
              P: array<fp64, 5>) -> fp64 {
  let eps: fp64 = vec2<f32>(9.99999997e-07, 2.52475725e-15);
  var fe: fp64 = fp64_add(fp64_add(Fe, eps), Fe_ext);
  var fi: fp64 = fp64_add(fp64_add(Fi, eps), Fi_ext);
  let mu_Ge: fp64 = fp64_mul(fp64_mul(Q_e, tau_e), fp64_mul(fe, Ke));
  let mu_Gi: fp64 = fp64_mul(fp64_mul(Q_i, tau_i), fp64_mul(fi, Ki));
  let mu_G: fp64 = fp64_add(Gl, fp64_add(mu_Ge, mu_Gi));
  let mu_V: fp64 = fp64_div(fp64_mul(FP64_E, fp64_add(fp64_mul(mu_Ge, Ee),
                                                      fp64_add(fp64_mul(mu_Gi, Ei), fp64_mul(Gl, El)))),
                            mu_G);
  let muGn: fp64 = fp64_div(mu_G, Gl);
  let Tm: fp64 = fp64_div(Cm, mu_G);
  let Ue: fp64 = fp64_mul(fp64_div(Q_e, mu_G), fp64_sub(Ee, mu_V));
  let Ui: fp64 = fp64_mul(fp64_div(Q_i, mu_G), fp64_sub(Ei, mu_V));
  let eUeTe: fp64 = fp64_mul(FP64_E, fp64_mul(Ue, tau_e));
  let eUiTi: fp64 = fp64_mul(FP64_E, fp64_mul(Ui, tau_i));
  let sVe: fp64 = fp64_mul(fp64_mul(fp64_add(fp64_mul(FP64_TWO, Tm), tau_e),
                                    fp64_sq(fp64_div(eUeTe, fp64_mul(FP64_TWO, fp64_add(tau_e, Tm))))),
                           fp64_mul(Ke, fe));
  let sVi: fp64 = fp64_mul(fp64_mul(fp64_add(fp64_mul(FP64_TWO, Tm), tau_i),
                                    fp64_sq(fp64_div(eUiTi, fp64_mul(FP64_TWO, fp64_add(tau_i, Tm))))),
                           fp64_mul(Ki, fi));
  let sig_V: fp64 = fp64_sqrt(fp64_add(sVe, sVi));
  let eps9: fp64 = vec2<f32>(9.99999972e-10, 2.82819305e-17);
  fe = fp64_add(fe, eps9);
  fi = fp64_add(fi, eps9);
  let E2: fp64 = fp64_sq(FP64_E);
  let Tv_num: fp64 = fp64_mul(E2, fp64_add(fp64_mul(Ke, fp64_mul(fe, fp64_mul(fp64_sq(Ue), fp64_sq(tau_e)))),
                                           fp64_mul(Ki, fp64_mul(fi, fp64_mul(fp64_sq(Ui), fp64_sq(tau_i))))));
  let Tv_den: fp64 = fp64_sq(fp64_add(sig_V, vec2<f32>(9.99999968e-21, 3.1734477e-28)));
  let T_V: fp64 = fp64_mul(fp64_div(fp64_mul(FP64_HALF, Tv_num), Tv_den), fp64_div(Gl, Cm));
  let Vth: fp64 = fp64_mul(crbl_threshold(mu_V, sig_V, T_V, muGn, P),
                           vec2<f32>(1000.0, 0.0));
  return crbl_firing_rate(mu_V, sig_V, T_V, Vth, Gl, Cm, alpha);
}

fn crbl_TF_3d(Fe: fp64, Fi: fp64, Fe_ext: fp64,
              Qe_gr: fp64, Te_gr: fp64, Ee: fp64, Qi: fp64, Ti: fp64, Ei: fp64,
              Gl: fp64, Cm: fp64, El: fp64, Ke_grc: fp64, Ki: fp64, Ke_ext: fp64,
              Qe_ext: fp64, Te_ext: fp64, alpha: fp64, P: array<fp64, 5>) -> fp64 {
  let eps: fp64 = vec2<f32>(9.99999997e-07, 2.52475725e-15);
  var fe_g: fp64 = fp64_add(Fe, eps);
  var fe_m: fp64 = Fe_ext;
  var fi: fp64 = fp64_add(Fi, eps);
  let muGe_g: fp64 = fp64_mul(fp64_mul(Qe_gr, Ke_grc), fp64_mul(Te_gr, fe_g));
  let muGe_m: fp64 = fp64_mul(fp64_mul(Qe_ext, Ke_ext), fp64_mul(Te_ext, fe_m));
  let muGi: fp64 = fp64_mul(fp64_mul(Qi, Ki), fp64_mul(Ti, fi));
  let mu_G: fp64 = fp64_add(Gl, fp64_add(muGe_g, fp64_add(muGe_m, muGi)));
  let mu_V: fp64 = fp64_div(fp64_mul(FP64_E, fp64_add(fp64_mul(fp64_add(muGe_g, muGe_m), Ee),
                                                      fp64_add(fp64_mul(muGi, Ei), fp64_mul(Gl, El)))),
                            mu_G);
  let muGn: fp64 = fp64_div(mu_G, Gl);
  let Tm: fp64 = fp64_div(Cm, mu_G);
  let Ue_g: fp64 = fp64_mul(fp64_div(Qe_gr, mu_G), fp64_sub(Ee, mu_V));
  let Ue_m: fp64 = fp64_mul(fp64_div(Qe_ext, mu_G), fp64_sub(Ee, mu_V));
  let Ui: fp64 = fp64_mul(fp64_div(Qi, mu_G), fp64_sub(Ei, mu_V));
  let sVe_g: fp64 = fp64_mul(fp64_mul(fp64_add(fp64_mul(FP64_TWO, Tm), Te_gr),
                                      fp64_sq(fp64_div(fp64_mul(FP64_E, fp64_mul(Ue_g, Te_gr)),
                                                       fp64_mul(FP64_TWO, fp64_add(Te_gr, Tm))))),
                             fp64_mul(Ke_grc, fe_g));
  let sVe_m: fp64 = fp64_mul(fp64_mul(fp64_add(fp64_mul(FP64_TWO, Tm), Te_ext),
                                      fp64_sq(fp64_div(fp64_mul(FP64_E, fp64_mul(Ue_m, Te_ext)),
                                                       fp64_mul(FP64_TWO, fp64_add(Te_ext, Tm))))),
                             fp64_mul(Ke_ext, fe_m));
  let sVi: fp64 = fp64_mul(fp64_mul(fp64_add(fp64_mul(FP64_TWO, Tm), Ti),
                                    fp64_sq(fp64_div(fp64_mul(FP64_E, fp64_mul(Ui, Ti)),
                                                     fp64_mul(FP64_TWO, fp64_add(Ti, Tm))))),
                           fp64_mul(Ki, fi));
  let sig_V: fp64 = fp64_sqrt(fp64_add(sVe_g, fp64_add(sVe_m, sVi)));
  let eps15: fp64 = vec2<f32>(1e-15, -3.62749365e-24);
  fe_m = fp64_add(fe_m, eps15);
  fe_g = fp64_add(fe_g, eps15);
  fi = fp64_add(fi, eps15);
  let E2: fp64 = fp64_sq(FP64_E);
  let tnum: fp64 = fp64_add(fp64_mul(Ke_grc, fp64_mul(fe_g, fp64_mul(fp64_sq(Ue_g), fp64_sq(Te_gr)))),
                            fp64_add(fp64_mul(Ke_ext, fp64_mul(fe_m, fp64_mul(fp64_sq(Ue_m), fp64_sq(Te_ext)))),
                                     fp64_mul(Ki, fp64_mul(fi, fp64_mul(fp64_sq(Ui), fp64_sq(Ti))))));
  let Tv_num: fp64 = fp64_mul(E2, tnum);
  let Tv_den: fp64 = fp64_sq(fp64_add(sig_V, vec2<f32>(9.99999968e-21, 3.1734477e-28)));
  let T_V: fp64 = fp64_mul(fp64_div(fp64_mul(FP64_HALF, Tv_num), Tv_den), fp64_div(Gl, Cm));
  let Vth: fp64 = fp64_mul(crbl_threshold(mu_V, sig_V, T_V, muGn, P),
                           vec2<f32>(1000.0, 0.0));
  return crbl_firing_rate(mu_V, sig_V, T_V, Vth, Gl, Cm, alpha);
}

fn ld_p(pk: u32, k: u32, B_stride: u32) -> fp64 {
  return fp64_from_float(sim_f32(pk + k * B_stride));
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let s: u32 = pc.idx0;
  let stage: u32 = pc.idx1;
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let n_nodes: u32 = sn_desc(s, 3u);
  let n_modes: u32 = sn_desc(s, 4u);
  let n_parm: u32 = sn_desc(s, 2u);

  var x_base: u32 = 0u;
  var dx_base: u32 = 0u;
  dfun_stage_offsets(s, stage, &x_base, &dx_base);
  let c_base: u32 = sn_desc(s, 52u);
  let p_base: u32 = sn_desc(s, 55u);

  let nm_total: u32 = n_nodes * n_modes;
  let total: u32 = nm_total * B_batch;
  let step_g: u32 = nwg.x * 64u;

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let nm: u32 = tid / B_batch;
    let row: u32 = tid - nm * B_batch;
    let node: u32 = nm / n_modes;
    let pk: u32 = p_base + node * n_parm * B_stride + row;
    let nb: u32 = nm * B_stride + row;
    let stride_sv: u32 = nm_total * B_stride;

    let GrC: fp64   = fp64_from_float(sim_f32(x_base + 0u * stride_sv + nb));
    let GoC: fp64   = fp64_from_float(sim_f32(x_base + 1u * stride_sv + nb));
    let MLI: fp64   = fp64_from_float(sim_f32(x_base + 2u * stride_sv + nb));
    let PC: fp64    = fp64_from_float(sim_f32(x_base + 3u * stride_sv + nb));
    let noise: fp64 = fp64_from_float(sim_f32(x_base + 4u * stride_sv + nb));
    let mossy: fp64 = fp64_from_float(sim_f32(c_base + 0u * stride_sv + nb));
    let paral: fp64 = fp64_from_float(sim_f32(c_base + 1u * stride_sv + nb));

    let legacy_ee: bool = (sim_f32(pk + 82u * B_stride) != 0.0);
    let add_nz: bool    = (sim_f32(pk + 83u * B_stride) != 0.0);

    var P_grc: array<fp64, 5>;
    var P_goc: array<fp64, 5>;
    var P_mli: array<fp64, 5>;
    var P_pc: array<fp64, 5>;
    for (var k: u32 = 0u; k < 5u; k += 1u) {
      P_grc[k] = ld_p(pk, 62u + k, B_stride);
      P_goc[k] = ld_p(pk, 67u + k, B_stride);
      P_mli[k] = ld_p(pk, 72u + k, B_stride);
      P_pc[k]  = ld_p(pk, 77u + k, B_stride);
    }

    let gL_grc: fp64 = ld_p(pk, 0u, B_stride);
    let gL_goc: fp64 = ld_p(pk, 1u, B_stride);
    let gL_mli: fp64 = ld_p(pk, 2u, B_stride);
    let gL_pc: fp64 = ld_p(pk, 3u, B_stride);
    let EL_grc: fp64 = ld_p(pk, 4u, B_stride);
    let EL_goc: fp64 = ld_p(pk, 5u, B_stride);
    let EL_mli: fp64 = ld_p(pk, 6u, B_stride);
    let EL_pc: fp64 = ld_p(pk, 7u, B_stride);
    let Cm_grc: fp64 = ld_p(pk, 8u, B_stride);
    let Cm_goc: fp64 = ld_p(pk, 9u, B_stride);
    let Cm_mli: fp64 = ld_p(pk, 10u, B_stride);
    let Cm_pc: fp64 = ld_p(pk, 11u, B_stride);
    let E_e: fp64 = ld_p(pk, 12u, B_stride);
    let E_i: fp64 = ld_p(pk, 13u, B_stride);
    let Q_mf_grc: fp64 = ld_p(pk, 14u, B_stride);
    let Q_mf_goc: fp64 = ld_p(pk, 15u, B_stride);
    let Q_grc_goc: fp64 = ld_p(pk, 16u, B_stride);
    let Q_grc_mli: fp64 = ld_p(pk, 17u, B_stride);
    let Q_grc_pc: fp64 = ld_p(pk, 18u, B_stride);
    let Q_goc_grc: fp64 = ld_p(pk, 19u, B_stride);
    let Q_goc_goc: fp64 = ld_p(pk, 20u, B_stride);
    let Q_mli_mli: fp64 = ld_p(pk, 21u, B_stride);
    let Q_mli_pc: fp64 = ld_p(pk, 22u, B_stride);
    let tau_mf_grc: fp64 = ld_p(pk, 23u, B_stride);
    let tau_mf_goc: fp64 = ld_p(pk, 24u, B_stride);
    let tau_grc_goc: fp64 = ld_p(pk, 25u, B_stride);
    let tau_grc_mli: fp64 = ld_p(pk, 26u, B_stride);
    let tau_grc_pc: fp64 = ld_p(pk, 27u, B_stride);
    let tau_goc_grc: fp64 = ld_p(pk, 28u, B_stride);
    let tau_goc_goc: fp64 = ld_p(pk, 29u, B_stride);
    let tau_mli_mli: fp64 = ld_p(pk, 30u, B_stride);
    let tau_mli_pc: fp64 = ld_p(pk, 31u, B_stride);
    let K_mossy_grc: fp64 = ld_p(pk, 32u, B_stride);
    let K_mossy_goc: fp64 = ld_p(pk, 33u, B_stride);
    let K_grc_goc: fp64 = ld_p(pk, 34u, B_stride);
    let K_grc_mli: fp64 = ld_p(pk, 35u, B_stride);
    let K_grc_pc: fp64 = ld_p(pk, 36u, B_stride);
    let K_goc_goc: fp64 = ld_p(pk, 37u, B_stride);
    let K_mli_mli: fp64 = ld_p(pk, 38u, B_stride);
    let K_mli_pc: fp64 = ld_p(pk, 39u, B_stride);
    let alpha_grc: fp64 = ld_p(pk, 45u, B_stride);
    let alpha_goc: fp64 = ld_p(pk, 46u, B_stride);
    let alpha_mli: fp64 = ld_p(pk, 47u, B_stride);
    let alpha_pc: fp64 = ld_p(pk, 48u, B_stride);
    let T: fp64 = ld_p(pk, 49u, B_stride);
    let tau_OU: fp64 = ld_p(pk, 50u, B_stride);
    let w_nz: fp64 = ld_p(pk, 51u, B_stride);
    let eie: fp64 = ld_p(pk, 52u, B_stride);
    let eiin: fp64 = ld_p(pk, 53u, B_stride);
    let ein_ex: fp64 = ld_p(pk, 54u, B_stride);
    let fm: fp64 = ld_p(pk, 55u, B_stride);
    let fp_: fp64 = ld_p(pk, 56u, B_stride);
    let mf_grc: fp64 = ld_p(pk, 57u, B_stride);
    let mf_goc: fp64 = ld_p(pk, 58u, B_stride);
    let pf_goc: fp64 = ld_p(pk, 59u, B_stride);
    let pf_mli: fp64 = ld_p(pk, 60u, B_stride);
    let pf_pc: fp64 = ld_p(pk, 61u, B_stride);

    let wn: fp64 = fp64_mul(w_nz, noise);
    var Fe_tod1: fp64 = fp64_add(fp64_mul(mossy, fp64_mul(fm, mf_grc)), wn);
    var Fe_tod2: fp64 = fp64_add(fp64_add(fp64_mul(mossy, fp64_mul(fm, mf_goc)),
                                          fp64_mul(paral, fp64_mul(fp_, pf_goc))), wn);
    let nz_mp: fp64 = select(FP64_ZERO, wn, add_nz);
    var Fe_tod3: fp64 = fp64_add(fp64_mul(paral, fp64_mul(fp_, pf_mli)), nz_mp);
    var Fe_tod4: fp64 = fp64_add(fp64_mul(paral, fp64_mul(fp_, pf_pc)), nz_mp);

    if (fp64_lt(fp64_mul(Fe_tod1, K_mossy_grc), FP64_ZERO)) {
      Fe_tod1 = FP64_ZERO;
    }
    if (fp64_lt(fp64_mul(Fe_tod2, K_mossy_goc), FP64_ZERO)) {
      Fe_tod2 = FP64_ZERO;
    }
    if (fp64_lt(fp64_mul(Fe_tod3, K_grc_mli), FP64_ZERO)) {
      Fe_tod3 = FP64_ZERO;
    }
    if (fp64_lt(fp64_mul(Fe_tod4, K_grc_pc), FP64_ZERO)) {
      Fe_tod4 = FP64_ZERO;
    }

    let Fi_ext: fp64 = FP64_ZERO;
    let goc_Ee: fp64 = select(E_e, E_i, legacy_ee);

    let dGrC: fp64 = fp64_div(fp64_sub(crbl_TF_2d(fp64_add(Fe_tod1, eie), GoC, FP64_ZERO, fp64_add(Fi_ext, eiin),
                                                  Q_mf_grc, tau_mf_grc, E_e, Q_goc_grc, tau_goc_grc, E_i,
                                                  gL_grc, Cm_grc, EL_grc, K_mossy_grc, K_mossy_goc, alpha_grc, P_grc),
                                       GrC), T);
    let dGoC: fp64 = fp64_div(fp64_sub(crbl_TF_3d(GrC, GoC, fp64_add(Fe_tod2, ein_ex),
                                                  Q_grc_goc, tau_grc_goc, goc_Ee, Q_goc_goc, tau_goc_goc, E_i,
                                                  gL_goc, Cm_goc, EL_goc, K_grc_goc, K_goc_goc, K_mossy_goc,
                                                  Q_mf_goc, tau_mf_goc, alpha_goc, P_goc),
                                       GoC), T);
    let dMLI: fp64 = fp64_div(fp64_sub(crbl_TF_2d(GrC, MLI, Fe_tod3, Fi_ext,
                                                  Q_grc_mli, tau_grc_mli, E_e, Q_mli_mli, tau_mli_mli, E_i,
                                                  gL_mli, Cm_mli, EL_mli, K_grc_mli, K_mli_mli, alpha_mli, P_mli),
                                       MLI), T);
    let dPC: fp64  = fp64_div(fp64_sub(crbl_TF_2d(GrC, MLI, Fe_tod4, Fi_ext,
                                                  Q_grc_pc, tau_grc_pc, E_e, Q_mli_pc, tau_mli_pc, E_i,
                                                  gL_pc, Cm_pc, EL_pc, K_grc_pc, K_mli_pc, alpha_pc, P_pc),
                                       PC), T);

    sim_store_f32(dx_base + 0u * stride_sv + nb, fp64_to_float(dGrC));
    sim_store_f32(dx_base + 1u * stride_sv + nb, fp64_to_float(dGoC));
    sim_store_f32(dx_base + 2u * stride_sv + nb, fp64_to_float(dMLI));
    sim_store_f32(dx_base + 3u * stride_sv + nb, fp64_to_float(dPC));
    sim_store_f32(dx_base + 4u * stride_sv + nb, fp64_to_float(fp64_div(fp64_neg(noise), tau_OU)));
  }
}
