// @include "common/tvb_dfun_common.wgsl"

// Handwritten WGSL model_id 10: ZerlautAdaptationFirstOrder (fp64)

fn z1_fluct_muV(
    gL: fp64, Cm: fp64, Qe: fp64, te: fp64, Ee: fp64, Qi: fp64, ti: fp64, Ei: fp64,
    Nt: fp64, pce: fp64, pci: fp64, g: fp64, Ke: fp64, Ki: fp64,
    Fe: fp64, Fi: fp64, Fe_ext: fp64, Fi_ext: fp64, wad: fp64, E_L: fp64,
    muV_out: ptr<function, fp64>, sigV_out: ptr<function, fp64>, tV_out: ptr<function, fp64>) {
  let eps: fp64 = vec2<f32>(9.99999997e-07, 2.52475725e-15);
  let fe: fp64 = fp64_add(fp64_mul(fp64_mul(fp64_add(Fe, eps), fp64_sub(FP64_ONE, g)),
                                   fp64_mul(pce, Nt)),
                          fp64_mul(Fe_ext, Ke));
  let fi: fp64 = fp64_add(fp64_mul(fp64_mul(fp64_add(Fi, eps), g),
                                   fp64_mul(pci, Nt)),
                          fp64_mul(Fi_ext, Ki));
  let muGe: fp64 = fp64_mul(Qe, fp64_mul(te, fe));
  let muGi: fp64 = fp64_mul(Qi, fp64_mul(ti, fi));
  let muG: fp64 = fp64_add(gL, fp64_add(muGe, muGi));
  let Tm: fp64 = fp64_div(Cm, muG);
  let muV: fp64 = fp64_div(fp64_sub(fp64_add(fp64_mul(muGe, Ee),
                                             fp64_add(fp64_mul(muGi, Ei), fp64_mul(gL, E_L))),
                                    wad),
                           muG);
  let Ue: fp64 = fp64_mul(fp64_div(Qe, muG), fp64_sub(Ee, muV));
  let Ui: fp64 = fp64_mul(fp64_div(Qi, muG), fp64_sub(Ei, muV));
  let ue_te2: fp64 = fp64_sq(fp64_mul(Ue, te));
  let ui_ti2: fp64 = fp64_sq(fp64_mul(Ui, ti));
  let den_e: fp64 = fp64_add(te, Tm);
  let den_i: fp64 = fp64_add(ti, Tm);
  let sigV: fp64 = fp64_sqrt(fp64_add(fp64_div(fp64_mul(fe, ue_te2), fp64_mul(FP64_TWO, den_e)),
                                      fp64_div(fp64_mul(fi, ui_ti2), fp64_mul(FP64_TWO, den_i))));
  let tvn: fp64 = fp64_add(fp64_mul(fe, ue_te2), fp64_mul(fi, ui_ti2));
  let tvd: fp64 = fp64_add(fp64_div(fp64_mul(fe, ue_te2), den_e),
                           fp64_div(fp64_mul(fi, ui_ti2), den_i));
  *muV_out = muV;
  *sigV_out = sigV;
  if (fp64_ne(tvd, FP64_ZERO)) {
    *tV_out = fp64_div(tvn, tvd);
  } else {
    *tV_out = FP64_ONE;
  }
}

fn z1_TF(
    gL: fp64, Cm: fp64, Qe: fp64, te: fp64, Ee: fp64, Qi: fp64, ti: fp64, Ei: fp64,
    Nt: fp64, pce: fp64, pci: fp64, g: fp64, Ke: fp64, Ki: fp64,
    Fe: fp64, Fi: fp64, Fe_ext: fp64, Fi_ext: fp64, wad: fp64, E_L: fp64,
    P: array<fp64, 10>) -> fp64 {
  var muV: fp64 = FP64_ZERO;
  var sigV: fp64 = FP64_ZERO;
  var tV: fp64 = FP64_ZERO;
  z1_fluct_muV(gL, Cm, Qe, te, Ee, Qi, ti, Ei, Nt, pce, pci, g, Ke, Ki,
               Fe, Fi, Fe_ext, Fi_ext, wad, E_L, &muV, &sigV, &tV);
  let TvN: fp64 = fp64_div(fp64_mul(tV, gL), Cm);
  let V: fp64 = fp64_div(fp64_add(muV, vec2<f32>(60.0, 0.0)), vec2<f32>(10.0, 0.0));
  let S: fp64 = fp64_div(fp64_sub(sigV, vec2<f32>(4.0, 0.0)), vec2<f32>(6.0, 0.0));
  let T: fp64 = fp64_sub(TvN, FP64_HALF);
  var Vth_v: fp64 = fp64_add(P[0], fp64_add(fp64_mul(P[1], V), fp64_add(fp64_mul(P[2], S), fp64_mul(P[3], T))));
  Vth_v = fp64_add(Vth_v, fp64_add(fp64_mul(P[4], fp64_sq(V)), fp64_add(fp64_mul(P[5], fp64_sq(S)), fp64_mul(P[6], fp64_sq(T)))));
  Vth_v = fp64_add(Vth_v, fp64_add(fp64_mul(P[7], fp64_mul(V, S)), fp64_add(fp64_mul(P[8], fp64_mul(V, T)), fp64_mul(P[9], fp64_mul(S, T)))));
  let Vth: fp64 = fp64_mul(Vth_v, vec2<f32>(1000.0, 0.0));
  let arg: fp64 = fp64_div(fp64_sub(Vth, muV), fp64_mul(FP64_SQRT2, sigV));
  return fp64_div(fp64_erfc(arg), fp64_mul(FP64_TWO, tV));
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
    let pk: u32 = p_base + node * n_parm * B_stride + row;
    let nb: u32 = nm * B_stride + row;
    let stride_sv: u32 = nm_total * B_stride;

    let gL: fp64   = fp64_from_float(sim_f32(pk + 0u * B_stride));
    let ELe: fp64  = fp64_from_float(sim_f32(pk + 1u * B_stride));
    let ELi: fp64  = fp64_from_float(sim_f32(pk + 2u * B_stride));
    let Cm: fp64   = fp64_from_float(sim_f32(pk + 3u * B_stride));
    let be: fp64   = fp64_from_float(sim_f32(pk + 4u * B_stride));
    let ae: fp64   = fp64_from_float(sim_f32(pk + 5u * B_stride));
    let bi: fp64   = fp64_from_float(sim_f32(pk + 6u * B_stride));
    let ai: fp64   = fp64_from_float(sim_f32(pk + 7u * B_stride));
    let tw_e: fp64 = fp64_from_float(sim_f32(pk + 8u * B_stride));
    let tw_i: fp64 = fp64_from_float(sim_f32(pk + 9u * B_stride));
    let eE: fp64   = fp64_from_float(sim_f32(pk + 10u * B_stride));
    let eI: fp64   = fp64_from_float(sim_f32(pk + 11u * B_stride));
    let Qe: fp64   = fp64_from_float(sim_f32(pk + 12u * B_stride));
    let Qi: fp64   = fp64_from_float(sim_f32(pk + 13u * B_stride));
    let te: fp64   = fp64_from_float(sim_f32(pk + 14u * B_stride));
    let ti: fp64   = fp64_from_float(sim_f32(pk + 15u * B_stride));
    let Nt: fp64   = fp64_from_float(sim_f32(pk + 16u * B_stride));
    let pce: fp64  = fp64_from_float(sim_f32(pk + 17u * B_stride));
    let pci: fp64  = fp64_from_float(sim_f32(pk + 18u * B_stride));
    let g: fp64    = fp64_from_float(sim_f32(pk + 19u * B_stride));
    let Ke: fp64   = fp64_from_float(sim_f32(pk + 20u * B_stride));
    let Ki: fp64   = fp64_from_float(sim_f32(pk + 21u * B_stride));
    let T: fp64    = fp64_from_float(sim_f32(pk + 22u * B_stride));
    let exex: fp64 = fp64_from_float(sim_f32(pk + 23u * B_stride));
    let exin: fp64 = fp64_from_float(sim_f32(pk + 24u * B_stride));
    let inex: fp64 = fp64_from_float(sim_f32(pk + 25u * B_stride));
    let inin: fp64 = fp64_from_float(sim_f32(pk + 26u * B_stride));
    let tou: fp64  = fp64_from_float(sim_f32(pk + 27u * B_stride));
    let wn: fp64   = fp64_from_float(sim_f32(pk + 28u * B_stride));

    var Pe: array<fp64, 10>;
    var Pi: array<fp64, 10>;
    for (var k: u32 = 0u; k < 10u; k += 1u) {
      Pe[k] = fp64_from_float(sim_f32(pk + (29u + k) * B_stride));
      Pi[k] = fp64_from_float(sim_f32(pk + (39u + k) * B_stride));
    }

    let E: fp64  = fp64_from_float(sim_f32(x_base + 0u * stride_sv + nb));
    let I: fp64  = fp64_from_float(sim_f32(x_base + 1u * stride_sv + nb));
    let We: fp64 = fp64_from_float(sim_f32(x_base + 2u * stride_sv + nb));
    let Wi: fp64 = fp64_from_float(sim_f32(x_base + 3u * stride_sv + nb));
    let ou: fp64 = fp64_from_float(sim_f32(x_base + 4u * stride_sv + nb));

    var lc_E: fp64 = FP64_ZERO;
    if (has_lc != 0u && n_lc >= 1u) {
      lc_E = fp64_from_float(sim_f32(lc_base + 0u * stride_sv + nb));
    }
    var lc_I: fp64 = FP64_ZERO;
    if (has_lc != 0u && n_lc >= 2u) {
      lc_I = fp64_from_float(sim_f32(lc_base + 1u * stride_sv + nb));
    }
    let c0_v: fp64 = fp64_from_float(sim_f32(c_base + 0u * stride_sv + nb));

    var Fe_ext: fp64 = fp64_add(fp64_add(c0_v, lc_E), fp64_mul(wn, ou));
    if (fp64_lt(fp64_mul(Fe_ext, Ke), FP64_ZERO)) {
      Fe_ext = FP64_ZERO;
    }
    let Fi_ext: fp64 = lc_I;

    let tf_e: fp64 = z1_TF(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
                           E, I, fp64_add(Fe_ext, exex), fp64_add(Fi_ext, exin), We, ELe, Pe);
    let tf_i: fp64 = z1_TF(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
                           E, I, fp64_add(Fe_ext, inex), fp64_add(Fi_ext, inin), Wi, ELi, Pi);

    var muV_e: fp64 = FP64_ZERO;
    var muV_i: fp64 = FP64_ZERO;
    var sig_d: fp64 = FP64_ZERO;
    var tv_d: fp64 = FP64_ZERO;
    z1_fluct_muV(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
                 E, I, fp64_add(Fe_ext, exex), fp64_add(Fi_ext, exin), We, ELe,
                 &muV_e, &sig_d, &tv_d);
    z1_fluct_muV(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
                 E, I, fp64_add(Fe_ext, inex), fp64_add(Fi_ext, inin), Wi, ELi,
                 &muV_i, &sig_d, &tv_d);

    sim_store_f32(dx_base + 0u * stride_sv + nb, fp64_to_float(fp64_div(fp64_sub(tf_e, E), T)));
    sim_store_f32(dx_base + 1u * stride_sv + nb, fp64_to_float(fp64_div(fp64_sub(tf_i, I), T)));
    let dWe: fp64 = fp64_add(fp64_div(fp64_neg(We), tw_e),
                             fp64_add(fp64_mul(be, E), fp64_div(fp64_mul(ae, fp64_sub(muV_e, ELe)), tw_e)));
    let dWi: fp64 = fp64_add(fp64_div(fp64_neg(Wi), tw_i),
                             fp64_add(fp64_mul(bi, I), fp64_div(fp64_mul(ai, fp64_sub(muV_i, ELi)), tw_i)));
    sim_store_f32(dx_base + 2u * stride_sv + nb, fp64_to_float(dWe));
    sim_store_f32(dx_base + 3u * stride_sv + nb, fp64_to_float(dWi));
    sim_store_f32(dx_base + 4u * stride_sv + nb, fp64_to_float(fp64_div(fp64_neg(ou), tou)));
  }
}
