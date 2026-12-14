// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"
// @include "common/tvb_rng.wgsl"

// Shared float32/fp64 strength-reduction & stage offset helpers for all
// per-model WGSL dfun compute shaders.

// Resolve (in_x_off, out_dx_off) for stage pc.idx1:
//   stage 0: x -> dx
//   stage 1: xi -> k2 (Heun dxi aliases k2)
//   stage 2: xi -> k2
//   stage 3: xi -> k3
//   stage 4: xi -> k4
fn dfun_stage_offsets(s: u32, stage: u32, x_base_out: ptr<function, u32>, dx_base_out: ptr<function, u32>) {
  if (stage == 0u) {
    *x_base_out = sn_desc(s, 45u);
    *dx_base_out = sn_desc(s, 47u);
  } else {
    *x_base_out = sn_desc(s, 46u);
    if (stage == 1u || stage == 2u) {
      *dx_base_out = sn_desc(s, 48u);
    } else if (stage == 3u) {
      *dx_base_out = sn_desc(s, 49u);
    } else {
      *dx_base_out = sn_desc(s, 50u);
    }
  }
}

// Float32 helpers matching dfungen.py
const TVB_PI_F: f32 = 3.14159265358979323846;

fn tvb_sq_f(x: f32) -> f32 { return x * x; }
fn tvb_cb_f(x: f32) -> f32 { return x * x * x; }
fn tvb_p4_f(x: f32) -> f32 { let x2: f32 = x * x; return x2 * x2; }
fn tvb_p5_f(x: f32) -> f32 { let x2: f32 = x * x; return x2 * x2 * x; }
fn tvb_p6_f(x: f32) -> f32 { let x2: f32 = x * x; return x2 * x2 * x2; }
fn tvb_p7_f(x: f32) -> f32 { let x2: f32 = x * x; let x4: f32 = x2 * x2; return x4 * x2 * x; }
fn tvb_p8_f(x: f32) -> f32 { let x2: f32 = x * x; let x4: f32 = x2 * x2; return x4 * x4; }
fn tvb_inv_f(x: f32) -> f32 { return 1.0 / x; }
fn tvb_inv_sq_f(x: f32) -> f32 { return 1.0 / (x * x); }

fn tvb_sq_d(x: fp64) -> fp64 { return fp64_mul(x, x); }
fn tvb_cb_d(x: fp64) -> fp64 { return fp64_mul(x, fp64_mul(x, x)); }
fn tvb_p4_d(x: fp64) -> fp64 { let x2: fp64 = fp64_mul(x, x); return fp64_mul(x2, x2); }
fn tvb_p5_d(x: fp64) -> fp64 { let x2: fp64 = fp64_mul(x, x); return fp64_mul(fp64_mul(x2, x2), x); }
fn tvb_p6_d(x: fp64) -> fp64 { let x2: fp64 = fp64_mul(x, x); return fp64_mul(fp64_mul(x2, x2), x2); }
fn tvb_p7_d(x: fp64) -> fp64 { let x2: fp64 = fp64_mul(x, x); let x4: fp64 = fp64_mul(x2, x2); return fp64_mul(fp64_mul(x4, x2), x); }
fn tvb_p8_d(x: fp64) -> fp64 { let x2: fp64 = fp64_mul(x, x); let x4: fp64 = fp64_mul(x2, x2); return fp64_mul(x4, x4); }
fn tvb_inv_d(x: fp64) -> fp64 { return fp64_div(FP64_ONE, x); }
fn tvb_inv_sq_d(x: fp64) -> fp64 { return fp64_div(FP64_ONE, fp64_mul(x, x)); }

fn tvb_sq_c(x: fp64_complex) -> fp64_complex { return c_mul(x, x); }
fn tvb_cb_c(x: fp64_complex) -> fp64_complex { return c_mul(x, c_mul(x, x)); }
fn tvb_p4_c(x: fp64_complex) -> fp64_complex { let x2: fp64_complex = c_mul(x, x); return c_mul(x2, x2); }
fn tvb_p5_c(x: fp64_complex) -> fp64_complex { let x2: fp64_complex = c_mul(x, x); return c_mul(c_mul(x2, x2), x); }
fn tvb_p6_c(x: fp64_complex) -> fp64_complex { let x2: fp64_complex = c_mul(x, x); return c_mul(c_mul(x2, x2), x2); }
fn tvb_p7_c(x: fp64_complex) -> fp64_complex { let x2: fp64_complex = c_mul(x, x); let x4: fp64_complex = c_mul(x2, x2); return c_mul(c_mul(x4, x2), x); }
fn tvb_p8_c(x: fp64_complex) -> fp64_complex { let x2: fp64_complex = c_mul(x, x); let x4: fp64_complex = c_mul(x2, x2); return c_mul(x4, x4); }
fn tvb_inv_c(x: fp64_complex) -> fp64_complex { return c_div(c_real_only(FP64_ONE), x); }
fn tvb_inv_sq_c(x: fp64_complex) -> fp64_complex { return c_div(c_real_only(FP64_ONE), c_mul(x, x)); }

fn tvb_sign_f(v: f32) -> f32 {
  if (f32_isnan(v)) {
    return v;
  }
  if (v > 0.0) {
    return 1.0;
  }
  if (v < 0.0) {
    return -1.0;
  }
  return 0.0;
}

fn tvb_fmin_f(a: f32, b: f32) -> f32 {
  if (f32_isnan(a) || f32_isnan(b)) {
    return f32_nan();
  }
  return select(b, a, a < b);
}

fn tvb_fmax_f(a: f32, b: f32) -> f32 {
  if (f32_isnan(a) || f32_isnan(b)) {
    return f32_nan();
  }
  return select(b, a, a > b);
}

fn tvb_pow_f(b: f32, e: f32) -> f32 {
  if (e == 0.0) {
    return 1.0;
  }
  if (f32_isnan(b) || f32_isnan(e)) {
    return f32_nan();
  }
  if (b == 1.0) {
    return 1.0;
  }
  if (b == 0.0) {
    if (e > 0.0) {
      return 0.0;
    }
    return f32_pos_inf();
  }
  if (b < 0.0) {
    let ei: f32 = round(e);
    if (ei == e) {
      let r: f32 = exp(e * log(-b));
      let h: f32 = ei * 0.5;
      return select(r, -r, round(h) != h);
    }
    return f32_nan();
  }
  return pow(b, e);
}

fn tvb_expm1_f(x: f32) -> f32 {
  if (f32_isnan(x)) {
    return x;
  }
  if (abs(x) <= 0.25) {
    return x * (1.0 + x * (0.5 + x * (0.1666666716337204 + x * (
        0.0416666679084301 + x * (0.008333333767950535 + x * 0.0013888889225199819)))));
  }
  return exp(x) - 1.0;
}

fn tvb_log1p_f(x: f32) -> f32 {
  if (f32_isnan(x) || x < -1.0) {
    return f32_nan();
  }
  if (x == -1.0) {
    return f32_neg_inf();
  }
  if (abs(x) <= 0.25) {
    let z: f32 = x / (2.0 + x);
    let z2: f32 = z * z;
    return 2.0 * z * (1.0 + z2 * (0.3333333432674408 + z2 * (
        0.20000000298023224 + z2 * 0.1428571492433548)));
  }
  if (f32_isinf(x)) {
    return x;
  }
  if (x >= 1.0e7) {
    return log(x);
  }
  let u: f32 = 1.0 + x;
  return log(u) * (x / (u - 1.0));
}

fn tvb_logistic_neg_f(u: f32) -> f32 {
  if (f32_isnan(u)) {
    return u;
  }
  let e: f32 = exp(-abs(u));
  let denom: f32 = 1.0 + e;
  return select(e / denom, 1.0 / denom, u <= 0.0);
}

fn tvb_div_one_plus_exp_f(num: f32, u: f32) -> f32 {
  if (f32_isnan(num) || f32_isnan(u)) {
    return num + u;
  }
  let e: f32 = exp(-abs(u));
  let denom: f32 = 1.0 + e;
  return select((num * e) / denom, num / denom, u <= 0.0);
}

fn tvb_log_ratio_f(a: f32, b: f32) -> f32 {
  if (f32_isnan(a) || f32_isnan(b) || a < 0.0 || b < 0.0) {
    return f32_nan();
  }
  if (a == 0.0 || b == 0.0 || f32_isinf(a) || f32_isinf(b)) {
    var la: f32;
    if (a == 0.0) {
      la = f32_neg_inf();
    } else if (f32_isinf(a)) {
      la = f32_pos_inf();
    } else {
      la = log(a);
    }
    var lb: f32;
    if (b == 0.0) {
      lb = f32_neg_inf();
    } else if (f32_isinf(b)) {
      lb = f32_pos_inf();
    } else {
      lb = log(b);
    }
    return la - lb;
  }
  let d: f32 = a - b;
  if (abs(d) <= 0.5 * b) {
    return tvb_log1p_f(d / b);
  }
  let q: f32 = a / b;
  if (q > 0.0 && f32_isfinite(q)) {
    return log(q);
  }
  return log(a) - log(b);
}

fn tvb_pos_log_ratio_f(a: f32, b: f32) -> f32 {
  if (f32_isnan(a) || f32_isnan(b)) {
    return f32_nan();
  }
  if (f32_isinf(a) || f32_isinf(b)) {
    if (f32_isinf(a) && a > 0.0 && b >= 0.0 && !f32_isinf(b)) {
      return f32_pos_inf();
    }
    if (f32_isinf(b) && b > 0.0 && a >= 0.0 && !f32_isinf(a)) {
      return f32_neg_inf();
    }
    return f32_nan();
  }
  let ap: f32 = select(1.0e-6, a, a > 1.0e-6);
  let bp: f32 = select(1.0e-6, b, b > 1.0e-6);
  let d: f32 = ap - bp;
  if (abs(d) <= 0.5 * bp) {
    return tvb_log1p_f(d / bp);
  }
  let q: f32 = ap / bp;
  if (q > 0.0 && f32_isfinite(q)) {
    return log(q);
  }
  return log(ap) - log(bp);
}

fn tvb_log10_f(x: f32) -> f32 { return fp64_to_float(fp64_log10(fp64_from_float(x))); }
fn tvb_erf_f(x: f32) -> f32 { return fp64_to_float(fp64_erf(fp64_from_float(x))); }
fn tvb_erfc_f(x: f32) -> f32 { return fp64_to_float(fp64_erfc(fp64_from_float(x))); }
fn tvb_cbrt_f(x: f32) -> f32 { return fp64_to_float(fp64_cbrt(fp64_from_float(x))); }
fn tvb_hypot_f(a: f32, b: f32) -> f32 { return fp64_to_float(fp64_hypot(fp64_from_float(a), fp64_from_float(b))); }

fn tvb_py_mod_f(a: f32, b: f32) -> f32 {
  var r: f32 = a - b * trunc(a / b);
  if (r != 0.0 && ((r < 0.0) != (b < 0.0))) {
    r += b;
  }
  return r;
}

fn tvb_py_floordiv_f(a: f32, b: f32) -> f32 { return floor(a / b); }

fn tvb_py_mod_d(a: fp64, b: fp64) -> fp64 {
  var r: fp64 = fp64_fmod(a, b);
  if (fp64_ne(r, FP64_ZERO) && (fp64_lt(r, FP64_ZERO) != fp64_lt(b, FP64_ZERO))) {
    r = fp64_add(r, b);
  }
  return r;
}

fn tvb_py_floordiv_d(a: fp64, b: fp64) -> fp64 { return fp64_floor(fp64_div(a, b)); }

fn tvb_logistic_neg_d(u: fp64) -> fp64 {
  if (fp64_isnan(u)) {
    return u;
  }
  let e: fp64 = fp64_exp(fp64_neg(fp64_abs(u)));
  let denom: fp64 = fp64_add(FP64_ONE, e);
  if (fp64_le(u, FP64_ZERO)) {
    return fp64_div(FP64_ONE, denom);
  }
  return fp64_div(e, denom);
}

fn tvb_div_one_plus_exp_d(num: fp64, u: fp64) -> fp64 {
  if (fp64_isnan(num) || fp64_isnan(u)) {
    return fp64_add(num, u);
  }
  let e: fp64 = fp64_exp(fp64_neg(fp64_abs(u)));
  let denom: fp64 = fp64_add(FP64_ONE, e);
  if (fp64_le(u, FP64_ZERO)) {
    return fp64_div(num, denom);
  }
  return fp64_div(fp64_mul(num, e), denom);
}

fn tvb_log_ratio_d(a: fp64, b: fp64) -> fp64 {
  if (fp64_isnan(a) || fp64_isnan(b) || fp64_lt(a, FP64_ZERO) || fp64_lt(b, FP64_ZERO)) {
    return fp64_nan();
  }
  if (fp64_eq(a, FP64_ZERO) || fp64_eq(b, FP64_ZERO) || fp64_isinf(a) || fp64_isinf(b)) {
    var la: fp64;
    if (fp64_eq(a, FP64_ZERO)) {
      la = fp64_neg(fp64_pos_inf());
    } else if (fp64_isinf(a)) {
      la = fp64_pos_inf();
    } else {
      la = fp64_log(a);
    }
    var lb: fp64;
    if (fp64_eq(b, FP64_ZERO)) {
      lb = fp64_neg(fp64_pos_inf());
    } else if (fp64_isinf(b)) {
      lb = fp64_pos_inf();
    } else {
      lb = fp64_log(b);
    }
    return fp64_sub(la, lb);
  }
  let d: fp64 = fp64_sub(a, b);
  if (fp64_le(fp64_abs(d), fp64_mul(FP64_HALF, b))) {
    return fp64_log1p(fp64_div(d, b));
  }
  let q: fp64 = fp64_div(a, b);
  if (fp64_gt(q, FP64_ZERO) && fp64_isfinite(q)) {
    return fp64_log(q);
  }
  return fp64_sub(fp64_log(a), fp64_log(b));
}

fn tvb_pos_log_ratio_d(a: fp64, b: fp64) -> fp64 {
  if (fp64_isnan(a) || fp64_isnan(b)) {
    return fp64_nan();
  }
  if (fp64_isinf(a) || fp64_isinf(b)) {
    if (fp64_isinf(a) && fp64_gt(a, FP64_ZERO) && fp64_ge(b, FP64_ZERO) && !fp64_isinf(b)) {
      return fp64_pos_inf();
    }
    if (fp64_isinf(b) && fp64_gt(b, FP64_ZERO) && fp64_ge(a, FP64_ZERO) && !fp64_isinf(a)) {
      return fp64_neg(fp64_pos_inf());
    }
    return fp64_nan();
  }
  let eps6: fp64 = vec2<f32>(9.99999997e-07, 2.52475725e-15);
  let ap: fp64 = select(eps6, a, fp64_gt(a, eps6));
  let bp: fp64 = select(eps6, b, fp64_gt(b, eps6));
  let d: fp64 = fp64_sub(ap, bp);
  if (fp64_le(fp64_abs(d), fp64_mul(FP64_HALF, bp))) {
    return fp64_log1p(fp64_div(d, bp));
  }
  let q: fp64 = fp64_div(ap, bp);
  if (fp64_gt(q, FP64_ZERO) && fp64_isfinite(q)) {
    return fp64_log(q);
  }
  return fp64_sub(fp64_log(ap), fp64_log(bp));
}

fn tvb_bool_f(x: f32) -> bool { return x != 0.0; }
fn tvb_bool_d(x: fp64) -> bool { return fp64_ne(x, FP64_ZERO); }
fn tvb_real_f(x: f32) -> f32 { return x; }
fn tvb_imag_f(x: f32) -> f32 { return 0.0; }
fn tvb_real_d(x: fp64) -> fp64 { return x; }
fn tvb_imag_d(x: fp64) -> fp64 { return FP64_ZERO; }

// Disambiguated complex/fp64 helpers (no function overloading in WGSL)
fn c_real_val_c(z: fp64_complex) -> fp64 { return z.re; }
fn c_real_val_d(x: fp64) -> fp64 { return x; }
fn c_imag_val_c(z: fp64_complex) -> fp64 { return z.im; }
fn c_imag_val_d(x: fp64) -> fp64 { return FP64_ZERO; }
fn c_cplx_d(r: fp64) -> fp64_complex { return c_real_only(r); }
fn c_cplx_c(z: fp64_complex) -> fp64_complex { return z; }
fn c_sel_cc(cond: bool, a: fp64_complex, b: fp64_complex) -> fp64_complex {
  if (cond) {
    return a;
  }
  return b;
}
fn c_sel_dc(cond: bool, a: fp64, b: fp64_complex) -> fp64_complex {
  if (cond) {
    return c_real_only(a);
  }
  return b;
}
fn c_sel_cd(cond: bool, a: fp64_complex, b: fp64) -> fp64_complex {
  if (cond) {
    return a;
  }
  return c_real_only(b);
}
fn c_sel_dd(cond: bool, a: fp64, b: fp64) -> fp64_complex {
  return c_real_only(select(b, a, cond));
}
fn fp64_sel(cond: bool, a: fp64, b: fp64) -> fp64 {
  return select(b, a, cond);
}

fn c_atan2(a: fp64_complex, b: fp64_complex) -> fp64_complex { return c_real_only(fp64_atan2(a.re, b.re)); }
fn c_cbrt(z: fp64_complex) -> fp64_complex { return c_real_only(fp64_cbrt(z.re)); }
fn c_erf(z: fp64_complex) -> fp64_complex { return c_real_only(fp64_erf(z.re)); }
fn c_erfc(z: fp64_complex) -> fp64_complex { return c_real_only(fp64_erfc(z.re)); }
fn c_fmax(a: fp64_complex, b: fp64_complex) -> fp64_complex { return c_real_only(fp64_fmax_nan_safe(a.re, b.re)); }
fn c_fmin(a: fp64_complex, b: fp64_complex) -> fp64_complex { return c_real_only(fp64_fmin_nan_safe(a.re, b.re)); }
fn c_hypot(a: fp64_complex, b: fp64_complex) -> fp64_complex { return c_real_only(fp64_hypot(a.re, b.re)); }
fn c_sign(z: fp64_complex) -> fp64_complex { return c_real_only(fp64_sign(z.re)); }
fn c_floor(z: fp64_complex) -> fp64_complex { return c_real_only(fp64_floor(z.re)); }
fn c_ceil(z: fp64_complex) -> fp64_complex { return c_real_only(fp64_ceil(z.re)); }
fn c_py_mod(a: fp64_complex, b: fp64_complex) -> fp64_complex { return c_real_only(tvb_py_mod_d(a.re, b.re)); }
fn c_py_floordiv(a: fp64_complex, b: fp64_complex) -> fp64_complex { return c_real_only(tvb_py_floordiv_d(a.re, b.re)); }
fn c_pow_real_out(b: fp64, e: fp64) -> fp64 { return fp64_pow(b, e); }

// Fused Heun helpers matching integrate_stage.wgsl & noise_gen.wgsl bit-for-bit
fn dfun_apply_bounds(s: u32, model_id: u32, sv: u32, nm: u32, nm_node: u32, v_in: f32,
                     sv_lo_off: u32, sv_hi_off: u32, n_clamp: u32,
                     clamp_idx_off: u32, clamp_val_off: u32) -> f32 {
  var v: f32 = v_in;
  if (model_id == 0u && sv == 0u) {
    v = f32_clamp_lo_nan_safe(v, 0.0);
  }
  if (sv_lo_off != 0xFFFFFFFFu) {
    v = f32_clamp_lo_nan_safe(v, st_f32(sv_lo_off + sv));
  }
  if (sv_hi_off != 0xFFFFFFFFu) {
    v = f32_clamp_hi_nan_safe(v, st_f32(sv_hi_off + sv));
  }
  for (var ci: u32 = 0u; ci < n_clamp; ci += 1u) {
    if (static_words[clamp_idx_off + ci] == sv) {
      v = st_f32(clamp_val_off + ci * nm_node + nm);
      break;
    }
  }
  return v;
}

fn dfun_philox_coloured_additive_noise(s: u32, sv: u32, nm: u32, nm_total: u32,
                                        row: u32, B_stride: u32, step_lo: u32,
                                        step_hi: u32, pkey: vec2<u32>, eta_base: u32,
                                        nsig_off: u32) -> f32 {
  let elem_idx: u32 = sv * nm_total + nm;
  let ctr: vec4<u32> = vec4<u32>(step_lo, step_hi, elem_idx >> 2u, s);
  let zf: f32 = philox4x32_normal_1_f32(ctr, pkey, elem_idx & 3u);
  let dt_sl: fp64 = f64_bits_to_fp64(vec2<u32>(sn_desc(s, 23u), sn_desc(s, 24u)));
  let ou_E: fp64 = f64_bits_to_fp64(vec2<u32>(sn_desc(s, 25u), sn_desc(s, 26u)));
  let ou_s1e2: fp64 = f64_bits_to_fp64(vec2<u32>(sn_desc(s, 27u), sn_desc(s, 28u)));
  let eo: u32 = eta_base + (elem_idx * B_stride + row) * 2u;
  let eta: fp64 = fp64_fma(sim_fp64(eo), ou_E, fp64_mul(ou_s1e2, fp64_from_float(zf)));
  sim_store_fp64(eo, eta);
  let dw: fp64 = fp64_mul(dt_sl, eta);
  let g: fp64 = fp64_sqrt(fp64_mul(FP64_TWO, fp64_from_float(st_f32(nsig_off + elem_idx))));
  return fp64_to_float(fp64_mul(g, dw));
}
