// Coupling functions (cfun_pre / cfun_post) matching tvb_coupling.hpp bit-exact.
// Parameters live row-strided in SimArena `cfp_off + k * B_stride + row`.

fn eval_cfun_pre(cfun_id: i32, v0: f32, v1: f32, xi: f32,
                 cfp_off: u32, row: u32, B_stride: u32) -> f32 {
  if (cfun_id == 3) {  // Difference: v0 - xi
    return v0 - xi;
  }
  if (cfun_id == 4) {  // Kuramoto: sin(v0 - xi)
    return fp64_to_float(fp64_sin(fp64_sub(fp64_from_float(v0), fp64_from_float(xi))));
  }
  if (cfun_id == 5) {  // HyperbolicTangent: p0*(1+tanh((p3*v0-p1)/p2))
    let p0: fp64 = fp64_from_float(sim_f32(cfp_off + 0u * B_stride + row));
    let p1: fp64 = fp64_from_float(sim_f32(cfp_off + 1u * B_stride + row));
    let p2: fp64 = fp64_from_float(sim_f32(cfp_off + 2u * B_stride + row));
    let p3: fp64 = fp64_from_float(sim_f32(cfp_off + 3u * B_stride + row));
    let u: fp64 = fp64_div(fp64_sub(fp64_mul(p3, fp64_from_float(v0)), p1), p2);
    return fp64_to_float(fp64_mul(p0, fp64_add(FP64_ONE, fp64_tanh(u))));
  }
  if (cfun_id == 6) {  // SigmoidalJansenRit: p4 + (p5-p4)/(1+exp(p2*(p6-(v0-v1))))
    let p2: fp64 = fp64_from_float(sim_f32(cfp_off + 2u * B_stride + row));
    let p4: fp64 = fp64_from_float(sim_f32(cfp_off + 4u * B_stride + row));
    let p5: fp64 = fp64_from_float(sim_f32(cfp_off + 5u * B_stride + row));
    let p6: fp64 = fp64_from_float(sim_f32(cfp_off + 6u * B_stride + row));
    let diff: fp64 = fp64_sub(fp64_from_float(v0), fp64_from_float(v1));
    let arg: fp64 = fp64_mul(p2, fp64_sub(p6, diff));
    return fp64_to_float(fp64_add(p4, fp64_div(fp64_sub(p5, p4),
                                               fp64_add(FP64_ONE, fp64_exp(arg)))));
  }
  if (cfun_id == 7 || cfun_id == 9) {  // PreSigmoidal static (7) or MosaicDynamic (9)
    let p0: fp64 = fp64_from_float(sim_f32(cfp_off + 0u * B_stride + row));
    let p1: fp64 = fp64_from_float(sim_f32(cfp_off + 1u * B_stride + row));
    let p2: fp64 = fp64_from_float(sim_f32(cfp_off + 2u * B_stride + row));
    let p3: fp64 = fp64_from_float(sim_f32(cfp_off + 3u * B_stride + row));
    var thr: fp64 = fp64_from_float(v1);
    if (cfun_id == 7) {
      thr = fp64_from_float(sim_f32(cfp_off + 4u * B_stride + row));
    }
    let arg: fp64 = fp64_mul(p2, fp64_sub(fp64_mul(p3, fp64_from_float(v0)), thr));
    return fp64_to_float(fp64_mul(p0, fp64_add(p1, fp64_tanh(arg))));
  }
  if (cfun_id == 8) {  // SigmoidalJansenRitLegacy: p0*2*p1/(1+exp(p2*(p3-v0)))
    let p0: fp64 = fp64_from_float(sim_f32(cfp_off + 0u * B_stride + row));
    let p1: fp64 = fp64_from_float(sim_f32(cfp_off + 1u * B_stride + row));
    let p2: fp64 = fp64_from_float(sim_f32(cfp_off + 2u * B_stride + row));
    let p3: fp64 = fp64_from_float(sim_f32(cfp_off + 3u * B_stride + row));
    let arg: fp64 = fp64_mul(p2, fp64_sub(p3, fp64_from_float(v0)));
    return fp64_to_float(fp64_div(fp64_mul(FP64_TWO, fp64_mul(p0, p1)),
                                  fp64_add(FP64_ONE, fp64_exp(arg))));
  }
  return v0;
}

fn eval_cfun_post(cfun_id: i32, gx: f32, cfp_off: u32, row: u32, B_stride: u32) -> f32 {
  if (cfun_id == 0) {  // Linear: a*gx + b
    let a: f32 = sim_f32(cfp_off + 0u * B_stride + row);
    let b: f32 = sim_f32(cfp_off + 1u * B_stride + row);
    return a * gx + b;
  }
  if (cfun_id == 1 || cfun_id == 3 || cfun_id == 6) {  // Scaling / Difference / SJR: a*gx
    let a: f32 = sim_f32(cfp_off + 0u * B_stride + row);
    return a * gx;
  }
  if (cfun_id == 2) {  // Sigmoidal
    let p0: fp64 = fp64_from_float(sim_f32(cfp_off + 0u * B_stride + row));
    let p1: fp64 = fp64_from_float(sim_f32(cfp_off + 1u * B_stride + row));
    let p2: fp64 = fp64_from_float(sim_f32(cfp_off + 2u * B_stride + row));
    let p3: fp64 = fp64_from_float(sim_f32(cfp_off + 3u * B_stride + row));
    let p4: fp64 = fp64_from_float(sim_f32(cfp_off + 4u * B_stride + row));
    let arg: fp64 = fp64_div(fp64_neg(fp64_mul(p0, fp64_sub(fp64_from_float(gx), p2))), p1);
    return fp64_to_float(fp64_add(p3, fp64_div(fp64_sub(p4, p3),
                                               fp64_add(FP64_ONE, fp64_exp(arg)))));
  }
  if (cfun_id == 4) {  // Kuramoto: p0 * p1 * gx
    let a: f32 = sim_f32(cfp_off + 0u * B_stride + row);
    let invN: f32 = sim_f32(cfp_off + 1u * B_stride + row);
    return a * invN * gx;
  }
  return gx;  // 5, 7, 8, 9, 10, -1 -> identity post
}
