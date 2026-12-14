// @include "common/tvb_dfun_common.wgsl"

// Handwritten WGSL model_id 11: ZerlautAdaptationSecondOrder (fp64)
// Evaluates exact analytical 2nd-order Taylor jet of z_TF (eliminating the
// 1e-8 finite-difference cancellation denominator across native fp64 & ds64).

struct ZJet2 {
  v: fp64,
  de: fp64,
  di: fp64,
  hee: fp64,
  hei: fp64,
  hii: fp64,
};

fn zj_const(c: fp64) -> ZJet2 {
  var r: ZJet2;
  r.v = c;
  r.de = FP64_ZERO;
  r.di = FP64_ZERO;
  r.hee = FP64_ZERO;
  r.hei = FP64_ZERO;
  r.hii = FP64_ZERO;
  return r;
}

fn zj_add(a: ZJet2, b: ZJet2) -> ZJet2 {
  var r: ZJet2;
  r.v = fp64_add(a.v, b.v);
  r.de = fp64_add(a.de, b.de);
  r.di = fp64_add(a.di, b.di);
  r.hee = fp64_add(a.hee, b.hee);
  r.hei = fp64_add(a.hei, b.hei);
  r.hii = fp64_add(a.hii, b.hii);
  return r;
}

fn zj_sub(a: ZJet2, b: ZJet2) -> ZJet2 {
  var r: ZJet2;
  r.v = fp64_sub(a.v, b.v);
  r.de = fp64_sub(a.de, b.de);
  r.di = fp64_sub(a.di, b.di);
  r.hee = fp64_sub(a.hee, b.hee);
  r.hei = fp64_sub(a.hei, b.hei);
  r.hii = fp64_sub(a.hii, b.hii);
  return r;
}

fn zj_mul(a: ZJet2, b: ZJet2) -> ZJet2 {
  var r: ZJet2;
  r.v = fp64_mul(a.v, b.v);
  r.de = fp64_add(fp64_mul(a.v, b.de), fp64_mul(a.de, b.v));
  r.di = fp64_add(fp64_mul(a.v, b.di), fp64_mul(a.di, b.v));
  r.hee = fp64_add(fp64_add(fp64_mul(a.v, b.hee), fp64_mul(a.hee, b.v)),
                   fp64_mul(FP64_TWO, fp64_mul(a.de, b.de)));
  r.hei = fp64_add(fp64_add(fp64_mul(a.v, b.hei), fp64_mul(a.hei, b.v)),
                   fp64_add(fp64_mul(a.de, b.di), fp64_mul(a.di, b.de)));
  r.hii = fp64_add(fp64_add(fp64_mul(a.v, b.hii), fp64_mul(a.hii, b.v)),
                   fp64_mul(FP64_TWO, fp64_mul(a.di, b.di)));
  return r;
}

fn zj_div(a: ZJet2, b: ZJet2) -> ZJet2 {
  let inv: fp64 = fp64_div(FP64_ONE, b.v);
  let inv2: fp64 = fp64_sq(inv);
  var r: ZJet2;
  r.v = fp64_mul(a.v, inv);
  r.de = fp64_mul(fp64_sub(fp64_mul(a.de, b.v), fp64_mul(a.v, b.de)), inv2);
  r.di = fp64_mul(fp64_sub(fp64_mul(a.di, b.v), fp64_mul(a.v, b.di)), inv2);
  r.hee = fp64_div(fp64_sub(a.hee, fp64_add(fp64_mul(FP64_TWO, fp64_mul(r.de, b.de)),
                                            fp64_mul(r.v, b.hee))), b.v);
  r.hei = fp64_div(fp64_sub(a.hei, fp64_add(fp64_add(fp64_mul(r.de, b.di), fp64_mul(r.di, b.de)),
                                            fp64_mul(r.v, b.hei))), b.v);
  r.hii = fp64_div(fp64_sub(a.hii, fp64_add(fp64_mul(FP64_TWO, fp64_mul(r.di, b.di)),
                                            fp64_mul(r.v, b.hii))), b.v);
  return r;
}

fn zj_sqrt(a: ZJet2) -> ZJet2 {
  let sv: fp64 = fp64_sqrt(a.v);
  let d1: fp64 = fp64_div(FP64_HALF, sv);
  let d2: fp64 = fp64_neg(fp64_div(d1, fp64_mul(FP64_TWO, a.v)));
  var r: ZJet2;
  r.v = sv;
  r.de = fp64_mul(d1, a.de);
  r.di = fp64_mul(d1, a.di);
  r.hee = fp64_add(fp64_mul(d1, a.hee), fp64_mul(d2, fp64_sq(a.de)));
  r.hei = fp64_add(fp64_mul(d1, a.hei), fp64_mul(d2, fp64_mul(a.de, a.di)));
  r.hii = fp64_add(fp64_mul(d1, a.hii), fp64_mul(d2, fp64_sq(a.di)));
  return r;
}

fn zj_erfc(u: ZJet2) -> ZJet2 {
  let val: fp64 = fp64_erfc(u.v);
  let two_over_sqrt_pi: fp64 = fp64_mul(FP64_TWO, FP64_INV_SQRT_PI);
  let d1: fp64 = fp64_neg(fp64_mul(two_over_sqrt_pi, fp64_exp(fp64_neg(fp64_sq(u.v)))));
  let d2: fp64 = fp64_mul(fp64_neg(fp64_mul(FP64_TWO, u.v)), d1);
  var r: ZJet2;
  r.v = val;
  r.de = fp64_mul(d1, u.de);
  r.di = fp64_mul(d1, u.di);
  r.hee = fp64_add(fp64_mul(d1, u.hee), fp64_mul(d2, fp64_sq(u.de)));
  r.hei = fp64_add(fp64_mul(d1, u.hei), fp64_mul(d2, fp64_mul(u.de, u.di)));
  r.hii = fp64_add(fp64_mul(d1, u.hii), fp64_mul(d2, fp64_sq(u.di)));
  return r;
}

fn z2_TF_jet(
    gL: fp64, Cm: fp64, Qe: fp64, te: fp64, Ee: fp64, Qi: fp64, ti: fp64, Ei: fp64,
    Nt: fp64, pce: fp64, pci: fp64, g: fp64, Ke: fp64, Ki: fp64,
    Fe0: fp64, Fi0: fp64, Fe_ext: fp64, Fi_ext: fp64, wad: fp64, E_L: fp64,
    P: array<fp64, 10>, muV0_out: ptr<function, fp64>) -> ZJet2 {
  let inv_q: fp64 = vec2<f32>(0.00100000005, -4.74974504e-11);
  var Fe: ZJet2 = zj_const(Fe0);
  Fe.de = inv_q;
  var Fi: ZJet2 = zj_const(Fi0);
  Fi.di = inv_q;

  let eps: fp64 = vec2<f32>(9.99999997e-07, 2.52475725e-15);
  let fe: ZJet2 = zj_add(zj_mul(zj_add(Fe, zj_const(eps)), zj_const(fp64_mul(fp64_sub(FP64_ONE, g), fp64_mul(pce, Nt)))),
                         zj_const(fp64_mul(Fe_ext, Ke)));
  let fi: ZJet2 = zj_add(zj_mul(zj_add(Fi, zj_const(eps)), zj_const(fp64_mul(g, fp64_mul(pci, Nt)))),
                         zj_const(fp64_mul(Fi_ext, Ki)));

  let muGe: ZJet2 = zj_mul(fe, zj_const(fp64_mul(Qe, te)));
  let muGi: ZJet2 = zj_mul(fi, zj_const(fp64_mul(Qi, ti)));
  let muG: ZJet2 = zj_add(zj_const(gL), zj_add(muGe, muGi));
  let Tm: ZJet2 = zj_div(zj_const(Cm), muG);
  let numV: ZJet2 = zj_sub(zj_add(zj_mul(muGe, zj_const(Ee)),
                                  zj_add(zj_mul(muGi, zj_const(Ei)), zj_const(fp64_mul(gL, E_L)))),
                           zj_const(wad));
  let muV: ZJet2 = zj_div(numV, muG);
  *muV0_out = muV.v;

  let Ue: ZJet2 = zj_mul(zj_div(zj_const(Qe), muG), zj_sub(zj_const(Ee), muV));
  let Ui: ZJet2 = zj_mul(zj_div(zj_const(Qi), muG), zj_sub(zj_const(Ei), muV));
  let uete: ZJet2 = zj_mul(Ue, zj_const(te));
  let uiti: ZJet2 = zj_mul(Ui, zj_const(ti));
  let uete2: ZJet2 = zj_mul(uete, uete);
  let uiti2: ZJet2 = zj_mul(uiti, uiti);
  let den_e: ZJet2 = zj_add(zj_const(te), Tm);
  let den_i: ZJet2 = zj_add(zj_const(ti), Tm);
  let fe_ue2: ZJet2 = zj_mul(fe, uete2);
  let fi_ui2: ZJet2 = zj_mul(fi, uiti2);

  let sigV: ZJet2 = zj_sqrt(zj_add(zj_div(fe_ue2, zj_mul(zj_const(FP64_TWO), den_e)),
                                   zj_div(fi_ui2, zj_mul(zj_const(FP64_TWO), den_i))));
  let tvn: ZJet2 = zj_add(fe_ue2, fi_ui2);
  let tvd: ZJet2 = zj_add(zj_div(fe_ue2, den_e), zj_div(fi_ui2, den_i));
  var tV: ZJet2;
  if (fp64_ne(tvd.v, FP64_ZERO)) {
    tV = zj_div(tvn, tvd);
  } else {
    tV = zj_const(FP64_ONE);
  }

  let TvN: ZJet2 = zj_mul(tV, zj_const(fp64_div(gL, Cm)));
  let V: ZJet2 = zj_div(zj_add(muV, zj_const(vec2<f32>(60.0, 0.0))),
                        zj_const(vec2<f32>(10.0, 0.0)));
  let S: ZJet2 = zj_div(zj_sub(sigV, zj_const(vec2<f32>(4.0, 0.0))),
                        zj_const(vec2<f32>(6.0, 0.0)));
  let T: ZJet2 = zj_sub(TvN, zj_const(FP64_HALF));

  var Vth: ZJet2 = zj_const(P[0]);
  Vth = zj_add(Vth, zj_mul(zj_const(P[1]), V));
  Vth = zj_add(Vth, zj_mul(zj_const(P[2]), S));
  Vth = zj_add(Vth, zj_mul(zj_const(P[3]), T));
  Vth = zj_add(Vth, zj_mul(zj_const(P[4]), zj_mul(V, V)));
  Vth = zj_add(Vth, zj_mul(zj_const(P[5]), zj_mul(S, S)));
  Vth = zj_add(Vth, zj_mul(zj_const(P[6]), zj_mul(T, T)));
  Vth = zj_add(Vth, zj_mul(zj_const(P[7]), zj_mul(V, S)));
  Vth = zj_add(Vth, zj_mul(zj_const(P[8]), zj_mul(V, T)));
  Vth = zj_add(Vth, zj_mul(zj_const(P[9]), zj_mul(S, T)));
  Vth = zj_mul(Vth, zj_const(vec2<f32>(1000.0, 0.0)));

  let arg: ZJet2 = zj_div(zj_sub(Vth, muV), zj_mul(zj_const(FP64_SQRT2), sigV));
  return zj_div(zj_erfc(arg), zj_mul(zj_const(FP64_TWO), tV));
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
    let Si: fp64   = fp64_from_float(sim_f32(pk + 29u * B_stride));
    let Ne: fp64   = fp64_mul(Nt, fp64_sub(FP64_ONE, g));
    let Ni: fp64   = fp64_mul(Nt, g);

    var Pe: array<fp64, 10>;
    var Pi: array<fp64, 10>;
    for (var k: u32 = 0u; k < 10u; k += 1u) {
      Pe[k] = fp64_from_float(sim_f32(pk + (30u + k) * B_stride));
      Pi[k] = fp64_from_float(sim_f32(pk + (40u + k) * B_stride));
    }

    let E: fp64   = fp64_from_float(sim_f32(x_base + 0u * stride_sv + nb));
    let I: fp64   = fp64_from_float(sim_f32(x_base + 1u * stride_sv + nb));
    let Cee: fp64 = fp64_from_float(sim_f32(x_base + 2u * stride_sv + nb));
    let Cei: fp64 = fp64_from_float(sim_f32(x_base + 3u * stride_sv + nb));
    let Cii: fp64 = fp64_from_float(sim_f32(x_base + 4u * stride_sv + nb));
    let We: fp64  = fp64_from_float(sim_f32(x_base + 5u * stride_sv + nb));
    let Wi: fp64  = fp64_from_float(sim_f32(x_base + 6u * stride_sv + nb));
    let ou: fp64  = fp64_from_float(sim_f32(x_base + 7u * stride_sv + nb));

    let c0_v: fp64 = fp64_from_float(sim_f32(c_base + 0u * stride_sv + nb));
    var lc_E: fp64 = FP64_ZERO;
    if (has_lc != 0u && n_lc >= 1u) {
      lc_E = fp64_from_float(sim_f32(lc_base + 0u * stride_sv + nb));
    }
    var lc_I: fp64 = FP64_ZERO;
    if (has_lc != 0u && n_lc >= 2u) {
      lc_I = fp64_from_float(sim_f32(lc_base + 1u * stride_sv + nb));
    }

    var E_in_ex: fp64 = fp64_add(fp64_add(c0_v, lc_E), fp64_add(exex, fp64_mul(wn, ou)));
    if (fp64_lt(E_in_ex, FP64_ZERO)) {
      E_in_ex = FP64_ZERO;
    }
    var I_in_ex: fp64 = fp64_add(fp64_add(fp64_mul(Si, c0_v), lc_E), fp64_add(inex, fp64_mul(wn, ou)));
    if (fp64_lt(I_in_ex, FP64_ZERO)) {
      I_in_ex = FP64_ZERO;
    }
    let E_in_in: fp64 = fp64_add(lc_I, exin);
    let I_in_in: fp64 = fp64_add(lc_I, inin);

    var muV_e: fp64 = FP64_ZERO;
    var muV_i: fp64 = FP64_ZERO;
    var te_j: ZJet2;
    var ti_j: ZJet2;
    for (var pass_idx: u32 = 0u; pass_idx < 2u; pass_idx += 1u) {
      var P_cur: array<fp64, 10>;
      var in_ex: fp64;
      var in_in: fp64;
      var w_cur: fp64;
      var el_cur: fp64;
      if (pass_idx == 0u) {
        for (var k: u32 = 0u; k < 10u; k += 1u) {
          P_cur[k] = Pe[k];
        }
        in_ex = E_in_ex;
        in_in = E_in_in;
        w_cur = We;
        el_cur = ELe;
      } else {
        for (var k: u32 = 0u; k < 10u; k += 1u) {
          P_cur[k] = Pi[k];
        }
        in_ex = I_in_ex;
        in_in = I_in_in;
        w_cur = Wi;
        el_cur = ELi;
      }
      var muV_tmp: fp64 = FP64_ZERO;
      let j_cur: ZJet2 = z2_TF_jet(
          gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
          E, I, in_ex, in_in, w_cur, el_cur, P_cur, &muV_tmp);
      if (pass_idx == 0u) {
        te_j = j_cur;
        muV_e = muV_tmp;
      } else {
        ti_j = j_cur;
        muV_i = muV_tmp;
      }
    }

    var dE: fp64 = fp64_add(fp64_sub(te_j.v, E),
                            fp64_add(fp64_mul(FP64_HALF, fp64_mul(Cee, te_j.hee)),
                                     fp64_add(fp64_mul(Cei, te_j.hei),
                                              fp64_mul(FP64_HALF, fp64_mul(Cii, te_j.hii)))));
    dE = fp64_div(dE, T);

    var dI: fp64 = fp64_add(fp64_sub(ti_j.v, I),
                            fp64_add(fp64_mul(FP64_HALF, fp64_mul(Cee, ti_j.hee)),
                                     fp64_add(fp64_mul(Cei, ti_j.hei),
                                              fp64_mul(FP64_HALF, fp64_mul(Cii, ti_j.hii)))));
    dI = fp64_div(dI, T);

    let invT: fp64 = fp64_div(FP64_ONE, T);
    var dCee: fp64 = fp64_add(fp64_div(fp64_mul(te_j.v, fp64_sub(invT, te_j.v)), Ne),
                              fp64_add(fp64_sq(fp64_sub(te_j.v, E)),
                                       fp64_sub(fp64_add(fp64_mul(FP64_TWO, fp64_mul(Cee, te_j.de)),
                                                         fp64_mul(FP64_TWO, fp64_mul(Cei, te_j.di))),
                                                fp64_mul(FP64_TWO, Cee))));
    dCee = fp64_div(dCee, T);

    var dCei: fp64 = fp64_add(fp64_mul(fp64_sub(te_j.v, E), fp64_sub(ti_j.v, I)),
                              fp64_add(fp64_mul(Cee, ti_j.de),
                                       fp64_add(fp64_mul(Cei, te_j.de),
                                                fp64_add(fp64_mul(Cei, ti_j.di),
                                                         fp64_sub(fp64_mul(Cii, te_j.di),
                                                                  fp64_mul(FP64_TWO, Cei))))));
    dCei = fp64_div(dCei, T);

    var dCii: fp64 = fp64_add(fp64_div(fp64_mul(ti_j.v, fp64_sub(invT, ti_j.v)), Ni),
                              fp64_add(fp64_sq(fp64_sub(ti_j.v, I)),
                                       fp64_sub(fp64_add(fp64_mul(FP64_TWO, fp64_mul(Cii, ti_j.di)),
                                                         fp64_mul(FP64_TWO, fp64_mul(Cei, ti_j.de))),
                                                fp64_mul(FP64_TWO, Cii))));
    dCii = fp64_div(dCii, T);

    let dWe: fp64 = fp64_add(fp64_div(fp64_neg(We), tw_e),
                             fp64_add(fp64_mul(be, E), fp64_div(fp64_mul(ae, fp64_sub(muV_e, ELe)), tw_e)));
    let dWi: fp64 = fp64_add(fp64_div(fp64_neg(Wi), tw_i),
                             fp64_add(fp64_mul(bi, I), fp64_div(fp64_mul(ai, fp64_sub(muV_i, ELi)), tw_i)));

    sim_store_f32(dx_base + 0u * stride_sv + nb, fp64_to_float(dE));
    sim_store_f32(dx_base + 1u * stride_sv + nb, fp64_to_float(dI));
    sim_store_f32(dx_base + 2u * stride_sv + nb, fp64_to_float(dCee));
    sim_store_f32(dx_base + 3u * stride_sv + nb, fp64_to_float(dCei));
    sim_store_f32(dx_base + 4u * stride_sv + nb, fp64_to_float(dCii));
    sim_store_f32(dx_base + 5u * stride_sv + nb, fp64_to_float(dWe));
    sim_store_f32(dx_base + 6u * stride_sv + nb, fp64_to_float(dWi));
    sim_store_f32(dx_base + 7u * stride_sv + nb, fp64_to_float(fp64_div(fp64_neg(ou), tou)));
  }
}
