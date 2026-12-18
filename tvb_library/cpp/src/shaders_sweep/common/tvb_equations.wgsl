// Analytic equation evaluation in fp64 matching src/tvb_equations.hpp.
// Parameter vector at StaticArena `params_off + 2 * k` (8 binary64 pairs).

fn eval_equation_static(eq_kind: u32, params_off: u32, x: fp64) -> fp64 {
  if (eq_kind == 0u) {  // Linear: p[0] * x + p[1]
    return fp64_fma(st_fp64(params_off + 0u), x, st_fp64(params_off + 2u));
  }
  if (eq_kind == 1u) {  // RescaleInterval
    let p0: fp64 = st_fp64(params_off + 0u);
    let p1: fp64 = st_fp64(params_off + 2u);
    let p2: fp64 = st_fp64(params_off + 4u);
    let p3: fp64 = st_fp64(params_off + 6u);
    let span: fp64 = fp64_sub(p3, p2);
    if (fp64_eq(span, FP64_ZERO)) {
      if (fp64_isnan(x)) {
        return x;
      }
      return p0;
    }
    return fp64_add(fp64_div(fp64_mul(fp64_sub(x, p2), fp64_sub(p1, p0)), span), p0);
  }
  if (eq_kind == 2u) {  // Absolute
    return fp64_abs(x);
  }
  if (eq_kind == 3u) {  // Identity
    return x;
  }
  if (eq_kind == 4u) {  // Logarithm
    return fp64_log(x);
  }
  if (eq_kind == 5u) {  // Gaussian
    let p0: fp64 = st_fp64(params_off + 0u);
    let p1: fp64 = st_fp64(params_off + 2u);
    let p2: fp64 = st_fp64(params_off + 4u);
    let p3: fp64 = st_fp64(params_off + 6u);
    let d: fp64 = fp64_sub(x, p2);
    let denom: fp64 = fp64_mul(FP64_TWO, fp64_sq(p1));
    if (fp64_eq(denom, FP64_ZERO)) {
      if (fp64_isnan(d)) {
        return d;
      }
      return fp64_add(select(FP64_ZERO, p0, fp64_eq(d, FP64_ZERO)), p3);
    }
    return fp64_add(fp64_mul(p0, fp64_exp(fp64_neg(fp64_div(fp64_sq(d), denom)))), p3);
  }
  if (eq_kind == 6u) {  // DoubleGaussian
    let p0: fp64 = st_fp64(params_off + 0u);
    let p1: fp64 = st_fp64(params_off + 2u);
    let p2: fp64 = st_fp64(params_off + 4u);
    let p3: fp64 = st_fp64(params_off + 6u);
    let p4: fp64 = st_fp64(params_off + 8u);
    let p5: fp64 = st_fp64(params_off + 10u);
    let d1: fp64 = fp64_sub(x, p2);
    let d2: fp64 = fp64_sub(x, p5);
    let den1: fp64 = fp64_mul(FP64_TWO, fp64_sq(p1));
    let den2: fp64 = fp64_mul(FP64_TWO, fp64_sq(p4));
    var t1: fp64;
    if (fp64_eq(den1, FP64_ZERO)) {
      if (fp64_isnan(d1)) {
        t1 = d1;
      } else {
        t1 = select(FP64_ZERO, p0, fp64_eq(d1, FP64_ZERO));
      }
    } else {
      t1 = fp64_mul(p0, fp64_exp(fp64_neg(fp64_div(fp64_sq(d1), den1))));
    }
    var t2: fp64;
    if (fp64_eq(den2, FP64_ZERO)) {
      if (fp64_isnan(d2)) {
        t2 = d2;
      } else {
        t2 = select(FP64_ZERO, p3, fp64_eq(d2, FP64_ZERO));
      }
    } else {
      t2 = fp64_mul(p3, fp64_exp(fp64_neg(fp64_div(fp64_sq(d2), den2))));
    }
    return fp64_sub(t1, t2);
  }
  if (eq_kind == 7u) {  // Sigmoid
    let p0: fp64 = st_fp64(params_off + 0u);
    let p1: fp64 = st_fp64(params_off + 2u);
    let p2: fp64 = st_fp64(params_off + 4u);
    let p3: fp64 = st_fp64(params_off + 6u);
    let u: fp64 = fp64_sub(p1, x);
    if (fp64_eq(p2, FP64_ZERO)) {
      if (fp64_isnan(u)) {
        return u;
      }
      if (fp64_gt(u, FP64_ZERO)) {
        return fp64_add(p0, p3);
      }
      if (fp64_lt(u, FP64_ZERO)) {
        return p3;
      }
      return fp64_fma(FP64_HALF, p0, p3);
    }
    let e: fp64 = fp64_exp(fp64_div(fp64_neg(fp64_mul(FP64_SIG_SCALE, u)), p2));
    return fp64_add(fp64_div(p0, fp64_add(FP64_ONE, e)), p3);
  }
  if (eq_kind == 8u) {  // GeneralizedSigmoid
    let p0: fp64 = st_fp64(params_off + 0u);
    let p1: fp64 = st_fp64(params_off + 2u);
    let p2: fp64 = st_fp64(params_off + 4u);
    let p3: fp64 = st_fp64(params_off + 6u);
    let u: fp64 = fp64_sub(x, p2);
    if (fp64_eq(p3, FP64_ZERO)) {
      if (fp64_isnan(u)) {
        return u;
      }
      if (fp64_gt(u, FP64_ZERO)) {
        return p1;
      }
      if (fp64_lt(u, FP64_ZERO)) {
        return p0;
      }
      return fp64_mul(FP64_HALF, fp64_add(p0, p1));
    }
    let e: fp64 = fp64_exp(fp64_div(fp64_neg(fp64_mul(FP64_SIG_SCALE, u)), p3));
    return fp64_add(p0, fp64_div(fp64_sub(p1, p0), fp64_add(FP64_ONE, e)));
  }
  if (eq_kind == 9u) {  // Sinusoid
    return fp64_mul(st_fp64(params_off + 0u),
                    fp64_sin(fp64_mul(FP64_TWO_PI, fp64_mul(st_fp64(params_off + 2u), x))));
  }
  if (eq_kind == 10u) {  // Cosine
    return fp64_mul(st_fp64(params_off + 0u),
                    fp64_cos(fp64_mul(FP64_TWO_PI, fp64_mul(st_fp64(params_off + 2u), x))));
  }
  if (eq_kind == 11u) {  // Alpha
    let p0: fp64 = st_fp64(params_off + 0u);
    let dt: fp64 = fp64_sub(x, p0);
    if (fp64_gt(dt, FP64_ZERO)) {
      let alpha: fp64 = st_fp64(params_off + 2u);
      let beta: fp64 = st_fp64(params_off + 4u);
      if (fp64_lt(fp64_abs(fp64_sub(alpha, beta)), vec2<f32>(9.99999996e-13, 3.99580258e-21))) {
        return fp64_mul(fp64_sq(alpha), fp64_mul(dt, fp64_exp(fp64_neg(fp64_mul(alpha, dt)))));
      }
      return fp64_mul(fp64_div(fp64_mul(alpha, beta), fp64_sub(beta, alpha)),
                      fp64_sub(fp64_exp(fp64_neg(fp64_mul(alpha, dt))),
                               fp64_exp(fp64_neg(fp64_mul(beta, dt)))));
    }
    return FP64_ZERO;
  }
  if (eq_kind == 12u) {  // PulseTrain
    let T: fp64 = st_fp64(params_off + 0u);
    let tau: fp64 = st_fp64(params_off + 2u);
    let amp: fp64 = st_fp64(params_off + 4u);
    let onset: fp64 = st_fp64(params_off + 6u);
    if (fp64_gt(x, onset) && fp64_gt(T, FP64_ZERO)) {
      var phase: fp64 = fp64_fmod(fp64_sub(x, onset), T);
      if (fp64_lt(phase, FP64_ZERO)) {
        phase = fp64_add(phase, T);
      }
      if (fp64_lt(phase, tau)) {
        return amp;
      }
    }
    return FP64_ZERO;
  }
  if (eq_kind == 13u || eq_kind == 16u) {  // Gamma or MixtureOfGammas
    if (fp64_isnan(x)) {
      return x;
    }
    let is_mix: bool = (eq_kind == 16u);
    let p0: fp64 = st_fp64(params_off + 0u);
    let p1: fp64 = st_fp64(params_off + 2u);
    let p2: fp64 = st_fp64(params_off + 4u);
    let p3: fp64 = st_fp64(params_off + 6u);
    var u: fp64 = FP64_ZERO;
    var a_arr: array<fp64, 2>;
    a_arr[0] = FP64_ZERO;
    a_arr[1] = FP64_ZERO;
    var c_mix: fp64 = FP64_ZERO;
    var denom: fp64 = FP64_ONE;
    if (!is_mix) {
      if (!fp64_isfinite(x) || !fp64_isfinite(p1) || !fp64_isfinite(p0) ||
          fp64_le(p0, FP64_ZERO) || fp64_lt(p1, FP64_ONE) || fp64_le(x, FP64_ZERO)) {
        return FP64_ZERO;
      }
      u = fp64_div(x, p0);
      denom = p0;
      a_arr[0] = p1;
    } else {
      if (!fp64_isfinite(x) || !fp64_isfinite(p0) || !fp64_isfinite(p1) ||
          !fp64_isfinite(p2) || !fp64_isfinite(p3) || fp64_le(x, FP64_ZERO) ||
          fp64_le(p0, FP64_ZERO) || fp64_le(p1, FP64_ZERO) || fp64_le(p2, FP64_ZERO)) {
        return FP64_ZERO;
      }
      u = fp64_mul(p2, x);
      a_arr[0] = p0;
      a_arr[1] = p1;
      c_mix = p3;
    }
    if (!fp64_isfinite(u) || fp64_le(u, FP64_ZERO)) {
      return FP64_ZERO;
    }
    let log_u: fp64 = fp64_log(u);
    let n_terms: u32 = select(1u, 2u, is_mix);
    var terms: array<fp64, 2>;
    terms[0] = FP64_ZERO;
    terms[1] = FP64_ZERO;
    for (var ti: u32 = 0u; ti < n_terms; ti += 1u) {
      let av: fp64 = a_arr[ti];
      let ex: fp64 = fp64_sub(fp64_sub(fp64_mul(fp64_sub(av, FP64_ONE), log_u), u), fp64_lgamma(av));
      terms[ti] = fp64_exp(ex);
    }
    if (!is_mix) {
      return fp64_div(terms[0], denom);
    }
    return fp64_sub(terms[0], fp64_mul(c_mix, terms[1]));
  }
  if (eq_kind == 14u) {  // DoubleExponential
    let tau1: fp64 = st_fp64(params_off + 0u);
    let f1: fp64 = st_fp64(params_off + 2u);
    let amp1: fp64 = st_fp64(params_off + 4u);
    let tau2: fp64 = st_fp64(params_off + 6u);
    let f2: fp64 = st_fp64(params_off + 8u);
    let amp2: fp64 = st_fp64(params_off + 10u);
    let p7: fp64 = st_fp64(params_off + 14u);
    let pi_v: fp64 = select(FP64_PI, p7, fp64_gt(p7, FP64_ZERO));
    let t1: fp64 = fp64_mul(fp64_mul(amp1, fp64_exp(fp64_neg(fp64_div(x, tau1)))),
                            fp64_sin(fp64_mul(fp64_mul(FP64_TWO, pi_v), fp64_mul(f1, x))));
    let t2: fp64 = fp64_mul(fp64_mul(amp2, fp64_exp(fp64_neg(fp64_div(x, tau2)))),
                            fp64_sin(fp64_mul(fp64_mul(FP64_TWO, pi_v), fp64_mul(f2, x))));
    return fp64_sub(t1, t2);
  }
  if (eq_kind == 15u) {  // FirstOrderVolterra
    if (fp64_isnan(x)) {
      return x;
    }
    let tau_s: fp64 = st_fp64(params_off + 0u);
    let tau_f: fp64 = st_fp64(params_off + 2u);
    if (!fp64_isfinite(x) || !fp64_isfinite(tau_s) || !fp64_isfinite(tau_f) ||
        fp64_lt(x, FP64_ZERO) || fp64_le(tau_s, FP64_ZERO) || fp64_le(tau_f, FP64_ZERO)) {
      return FP64_ZERO;
    }
    let disc: fp64 = fp64_sub(fp64_div(FP64_ONE, tau_f),
                              fp64_div(FP64_ONE, fp64_mul(vec2<f32>(4.0, 0.0), fp64_sq(tau_s))));
    let decay: fp64 = fp64_mul(vec2<f32>(3.33333343e-1, -9.93410784e-9),
                               fp64_exp(fp64_mul(vec2<f32>(-0.5, 0.0), fp64_div(x, tau_s))));
    if (fp64_lt(fp64_abs(disc), vec2<f32>(1.00000002e-24, -1.95414813e-32))) {
      return fp64_mul(decay, x);
    }
    if (fp64_lt(disc, FP64_ZERO)) {
      let beta: fp64 = fp64_sqrt(fp64_neg(disc));
      let inv2ts: fp64 = fp64_div(FP64_HALF, tau_s);
      return fp64_mul(fp64_div(FP64_ONE, fp64_mul(vec2<f32>(6.0, 0.0), beta)),
                      fp64_sub(fp64_exp(fp64_mul(fp64_sub(beta, inv2ts), x)),
                               fp64_exp(fp64_mul(fp64_sub(fp64_neg(beta), inv2ts), x))));
    }
    let omega: fp64 = fp64_sqrt(disc);
    if (fp64_lt(fp64_abs(omega), vec2<f32>(9.99999996e-13, 3.99580258e-21))) {
      return fp64_mul(decay, x);
    }
    return fp64_mul(decay, fp64_div(fp64_sin(fp64_mul(omega, x)), omega));
  }
  return FP64_ZERO;
}
