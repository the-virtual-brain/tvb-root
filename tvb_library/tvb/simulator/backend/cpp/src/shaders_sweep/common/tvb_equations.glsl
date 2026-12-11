// Analytic equation evaluation in fp64 matching src/tvb_equations.hpp.
// Parameter vector at StaticArena `params_off + 2 * k` (8 binary64 pairs).

#ifndef TVB_SWEEP_EQUATIONS_GLSL
#define TVB_SWEEP_EQUATIONS_GLSL

fp64 eval_equation_static(uint eq_kind, uint params_off, fp64 x) {
  if (eq_kind == 0u) {  // Linear: p[0] * x + p[1]
    return fp64_fma(st_fp64(params_off + 0u), x, st_fp64(params_off + 2u));
  }
  if (eq_kind == 1u) {  // RescaleInterval
    fp64 p0 = st_fp64(params_off + 0u);
    fp64 p1 = st_fp64(params_off + 2u);
    fp64 p2 = st_fp64(params_off + 4u);
    fp64 p3 = st_fp64(params_off + 6u);
    fp64 span = fp64_sub(p3, p2);
    if (fp64_eq(span, FP64_ZERO)) {
      return fp64_isnan(x) ? x : p0;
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
    fp64 p0 = st_fp64(params_off + 0u);
    fp64 p1 = st_fp64(params_off + 2u);
    fp64 p2 = st_fp64(params_off + 4u);
    fp64 p3 = st_fp64(params_off + 6u);
    fp64 d = fp64_sub(x, p2);
    fp64 denom = fp64_mul(FP64_TWO, fp64_sq(p1));
    if (fp64_eq(denom, FP64_ZERO)) {
      if (fp64_isnan(d)) return d;
      return fp64_add(fp64_eq(d, FP64_ZERO) ? p0 : FP64_ZERO, p3);
    }
    return fp64_add(fp64_mul(p0, fp64_exp(fp64_neg(fp64_div(fp64_sq(d), denom)))), p3);
  }
  if (eq_kind == 6u) {  // DoubleGaussian
    fp64 p0 = st_fp64(params_off + 0u);
    fp64 p1 = st_fp64(params_off + 2u);
    fp64 p2 = st_fp64(params_off + 4u);
    fp64 p3 = st_fp64(params_off + 6u);
    fp64 p4 = st_fp64(params_off + 8u);
    fp64 p5 = st_fp64(params_off + 10u);
    fp64 d1 = fp64_sub(x, p2);
    fp64 d2 = fp64_sub(x, p5);
    fp64 den1 = fp64_mul(FP64_TWO, fp64_sq(p1));
    fp64 den2 = fp64_mul(FP64_TWO, fp64_sq(p4));
    fp64 t1 = fp64_eq(den1, FP64_ZERO)
                  ? (fp64_isnan(d1) ? d1 : (fp64_eq(d1, FP64_ZERO) ? p0 : FP64_ZERO))
                  : fp64_mul(p0, fp64_exp(fp64_neg(fp64_div(fp64_sq(d1), den1))));
    fp64 t2 = fp64_eq(den2, FP64_ZERO)
                  ? (fp64_isnan(d2) ? d2 : (fp64_eq(d2, FP64_ZERO) ? p3 : FP64_ZERO))
                  : fp64_mul(p3, fp64_exp(fp64_neg(fp64_div(fp64_sq(d2), den2))));
    return fp64_sub(t1, t2);
  }
  if (eq_kind == 7u) {  // Sigmoid
    fp64 p0 = st_fp64(params_off + 0u);
    fp64 p1 = st_fp64(params_off + 2u);
    fp64 p2 = st_fp64(params_off + 4u);
    fp64 p3 = st_fp64(params_off + 6u);
    fp64 u = fp64_sub(p1, x);
    if (fp64_eq(p2, FP64_ZERO)) {
      if (fp64_isnan(u)) return u;
      if (fp64_gt(u, FP64_ZERO)) return fp64_add(p0, p3);
      if (fp64_lt(u, FP64_ZERO)) return p3;
      return fp64_fma(FP64_HALF, p0, p3);
    }
    fp64 e = fp64_exp(fp64_div(fp64_neg(fp64_mul(FP64_SIG_SCALE, u)), p2));
    return fp64_add(fp64_div(p0, fp64_add(FP64_ONE, e)), p3);
  }
  if (eq_kind == 8u) {  // GeneralizedSigmoid
    fp64 p0 = st_fp64(params_off + 0u);
    fp64 p1 = st_fp64(params_off + 2u);
    fp64 p2 = st_fp64(params_off + 4u);
    fp64 p3 = st_fp64(params_off + 6u);
    fp64 u = fp64_sub(x, p2);
    if (fp64_eq(p3, FP64_ZERO)) {
      if (fp64_isnan(u)) return u;
      if (fp64_gt(u, FP64_ZERO)) return p1;
      if (fp64_lt(u, FP64_ZERO)) return p0;
      return fp64_mul(FP64_HALF, fp64_add(p0, p1));
    }
    fp64 e = fp64_exp(fp64_div(fp64_neg(fp64_mul(FP64_SIG_SCALE, u)), p3));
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
    fp64 p0 = st_fp64(params_off + 0u);
    fp64 dt = fp64_sub(x, p0);
    if (fp64_gt(dt, FP64_ZERO)) {
      fp64 alpha = st_fp64(params_off + 2u);
      fp64 beta = st_fp64(params_off + 4u);
      if (fp64_lt(fp64_abs(fp64_sub(alpha, beta)), FP64_CONST(1e-12LF, 1e-12, 0.0))) {
        return fp64_mul(fp64_sq(alpha), fp64_mul(dt, fp64_exp(fp64_neg(fp64_mul(alpha, dt)))));
      }
      return fp64_mul(fp64_div(fp64_mul(alpha, beta), fp64_sub(beta, alpha)),
                      fp64_sub(fp64_exp(fp64_neg(fp64_mul(alpha, dt))),
                               fp64_exp(fp64_neg(fp64_mul(beta, dt)))));
    }
    return FP64_ZERO;
  }
  if (eq_kind == 12u) {  // PulseTrain
    fp64 T = st_fp64(params_off + 0u);
    fp64 tau = st_fp64(params_off + 2u);
    fp64 amp = st_fp64(params_off + 4u);
    fp64 onset = st_fp64(params_off + 6u);
    if (fp64_gt(x, onset) && fp64_gt(T, FP64_ZERO)) {
      fp64 phase = fp64_fmod(fp64_sub(x, onset), T);
      if (fp64_lt(phase, FP64_ZERO)) phase = fp64_add(phase, T);
      if (fp64_lt(phase, tau)) return amp;
    }
    return FP64_ZERO;
  }
  if (eq_kind == 13u) {  // Gamma
    if (fp64_isnan(x)) return x;
    fp64 tau = st_fp64(params_off + 0u);
    fp64 n = st_fp64(params_off + 2u);
    if (!fp64_isfinite(x) || !fp64_isfinite(n) || !fp64_isfinite(tau) ||
        fp64_le(tau, FP64_ZERO) || fp64_lt(n, FP64_ONE) || fp64_le(x, FP64_ZERO)) {
      return FP64_ZERO;
    }
    fp64 t = fp64_div(x, tau);
    if (!fp64_isfinite(t) || fp64_le(t, FP64_ZERO)) return FP64_ZERO;
    fp64 ex = fp64_sub(fp64_sub(fp64_mul(fp64_sub(n, FP64_ONE), fp64_log(t)), t),
                       fp64_lgamma(n));
    return fp64_div(fp64_exp(ex), tau);
  }
  if (eq_kind == 14u) {  // DoubleExponential
    fp64 tau1 = st_fp64(params_off + 0u);
    fp64 f1 = st_fp64(params_off + 2u);
    fp64 amp1 = st_fp64(params_off + 4u);
    fp64 tau2 = st_fp64(params_off + 6u);
    fp64 f2 = st_fp64(params_off + 8u);
    fp64 amp2 = st_fp64(params_off + 10u);
    fp64 p7 = st_fp64(params_off + 14u);
    fp64 pi_v = fp64_gt(p7, FP64_ZERO) ? p7 : FP64_PI;
    fp64 t1 = fp64_mul(fp64_mul(amp1, fp64_exp(fp64_neg(fp64_div(x, tau1)))),
                       fp64_sin(fp64_mul(fp64_mul(FP64_TWO, pi_v), fp64_mul(f1, x))));
    fp64 t2 = fp64_mul(fp64_mul(amp2, fp64_exp(fp64_neg(fp64_div(x, tau2)))),
                       fp64_sin(fp64_mul(fp64_mul(FP64_TWO, pi_v), fp64_mul(f2, x))));
    return fp64_sub(t1, t2);
  }
  if (eq_kind == 15u) {  // FirstOrderVolterra
    if (fp64_isnan(x)) return x;
    fp64 tau_s = st_fp64(params_off + 0u);
    fp64 tau_f = st_fp64(params_off + 2u);
    if (!fp64_isfinite(x) || !fp64_isfinite(tau_s) || !fp64_isfinite(tau_f) ||
        fp64_lt(x, FP64_ZERO) || fp64_le(tau_s, FP64_ZERO) || fp64_le(tau_f, FP64_ZERO)) {
      return FP64_ZERO;
    }
    fp64 disc = fp64_sub(fp64_div(FP64_ONE, tau_f),
                         fp64_div(FP64_ONE, fp64_mul(FP64_CONST(4.0LF, 4.0, 0.0), fp64_sq(tau_s))));
    fp64 decay = fp64_mul(FP64_CONST(1.0 / 3.0LF, 3.33333343e-1, -9.93410784e-9),
                          fp64_exp(fp64_mul(FP64_CONST(-0.5LF, -0.5, 0.0), fp64_div(x, tau_s))));
    if (fp64_lt(fp64_abs(disc), FP64_CONST(1e-24LF, 1e-24, 0.0))) {
      return fp64_mul(decay, x);
    }
    if (fp64_lt(disc, FP64_ZERO)) {
      fp64 beta = fp64_sqrt(fp64_neg(disc));
      fp64 inv2ts = fp64_div(FP64_HALF, tau_s);
      return fp64_mul(fp64_div(FP64_ONE, fp64_mul(FP64_CONST(6.0LF, 6.0, 0.0), beta)),
                      fp64_sub(fp64_exp(fp64_mul(fp64_sub(beta, inv2ts), x)),
                               fp64_exp(fp64_mul(fp64_sub(fp64_neg(beta), inv2ts), x))));
    }
    fp64 omega = fp64_sqrt(disc);
    if (fp64_lt(fp64_abs(omega), FP64_CONST(1e-12LF, 1e-12, 0.0))) {
      return fp64_mul(decay, x);
    }
    return fp64_mul(decay, fp64_div(fp64_sin(fp64_mul(omega, x)), omega));
  }
  if (eq_kind == 16u) {  // MixtureOfGammas
    if (fp64_isnan(x)) return x;
    fp64 a1 = st_fp64(params_off + 0u);
    fp64 a2 = st_fp64(params_off + 2u);
    fp64 l = st_fp64(params_off + 4u);
    fp64 c = st_fp64(params_off + 6u);
    if (!fp64_isfinite(x) || !fp64_isfinite(a1) || !fp64_isfinite(a2) ||
        !fp64_isfinite(l) || !fp64_isfinite(c) || fp64_le(x, FP64_ZERO) ||
        fp64_le(a1, FP64_ZERO) || fp64_le(a2, FP64_ZERO) || fp64_le(l, FP64_ZERO)) {
      return FP64_ZERO;
    }
    fp64 lx = fp64_mul(l, x);
    if (!fp64_isfinite(lx) || fp64_le(lx, FP64_ZERO)) return FP64_ZERO;
    fp64 log_lx = fp64_log(lx);
    fp64 term1 = fp64_exp(fp64_sub(fp64_sub(fp64_mul(fp64_sub(a1, FP64_ONE), log_lx), lx),
                                   fp64_lgamma(a1)));
    fp64 term2 = fp64_exp(fp64_sub(fp64_sub(fp64_mul(fp64_sub(a2, FP64_ONE), log_lx), lx),
                                   fp64_lgamma(a2)));
    return fp64_sub(term1, fp64_mul(c, term2));
  }
  return FP64_ZERO;
}

#endif  // TVB_SWEEP_EQUATIONS_GLSL
