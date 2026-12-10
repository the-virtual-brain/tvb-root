// Shared float32/fp64 strength-reduction & stage offset helpers for all
// per-model GLSL dfun compute shaders.

#ifndef TVB_SWEEP_DFUN_COMMON_GLSL
#define TVB_SWEEP_DFUN_COMMON_GLSL

#include "common/tvb_fp64.glsl"
#include "common/tvb_arena.glsl"
#include "common/tvb_rng.glsl"

// Resolve (in_x_off, out_dx_off) for stage pc.idx1:
//   stage 0: x -> dx
//   stage 1: xi -> k2 (Heun dxi aliases k2)
//   stage 2: xi -> k2
//   stage 3: xi -> k3
//   stage 4: xi -> k4
void dfun_stage_offsets(uint s, uint stage, out uint x_base, out uint dx_base) {
  x_base = (stage == 0u) ? sn_desc(s, 45u) : sn_desc(s, 46u);
  if (stage == 0u) dx_base = sn_desc(s, 47u);
  else if (stage == 1u || stage == 2u) dx_base = sn_desc(s, 48u);
  else if (stage == 3u) dx_base = sn_desc(s, 49u);
  else dx_base = sn_desc(s, 50u);
}

// Float32 helpers matching dfungen.py
const float TVB_PI_F = 3.14159265358979323846;

float tvb_sq_f(float x) { return x * x; }
float tvb_cb_f(float x) { return x * x * x; }
float tvb_p4_f(float x) { float x2 = x * x; return x2 * x2; }
float tvb_p5_f(float x) { float x2 = x * x; return x2 * x2 * x; }
float tvb_p6_f(float x) { float x2 = x * x; return x2 * x2 * x2; }
float tvb_p7_f(float x) { float x2 = x * x; float x4 = x2 * x2; return x4 * x2 * x; }
float tvb_p8_f(float x) { float x2 = x * x; float x4 = x2 * x2; return x4 * x4; }
float tvb_inv_f(float x) { return 1.0 / x; }
float tvb_inv_sq_f(float x) { return 1.0 / (x * x); }

fp64 tvb_sq_d(fp64 x) { return fp64_mul(x, x); }
fp64 tvb_cb_d(fp64 x) { return fp64_mul(x, fp64_mul(x, x)); }
fp64 tvb_p4_d(fp64 x) { fp64 x2 = fp64_mul(x, x); return fp64_mul(x2, x2); }
fp64 tvb_p5_d(fp64 x) { fp64 x2 = fp64_mul(x, x); return fp64_mul(fp64_mul(x2, x2), x); }
fp64 tvb_p6_d(fp64 x) { fp64 x2 = fp64_mul(x, x); return fp64_mul(fp64_mul(x2, x2), x2); }
fp64 tvb_p7_d(fp64 x) { fp64 x2 = fp64_mul(x, x); fp64 x4 = fp64_mul(x2, x2); return fp64_mul(fp64_mul(x4, x2), x); }
fp64 tvb_p8_d(fp64 x) { fp64 x2 = fp64_mul(x, x); fp64 x4 = fp64_mul(x2, x2); return fp64_mul(x4, x4); }
fp64 tvb_inv_d(fp64 x) { return fp64_div(FP64_ONE, x); }
fp64 tvb_inv_sq_d(fp64 x) { return fp64_div(FP64_ONE, fp64_mul(x, x)); }

fp64_complex tvb_sq_c(fp64_complex x) { return c_mul(x, x); }
fp64_complex tvb_cb_c(fp64_complex x) { return c_mul(x, c_mul(x, x)); }
fp64_complex tvb_p4_c(fp64_complex x) { fp64_complex x2 = c_mul(x, x); return c_mul(x2, x2); }
fp64_complex tvb_p5_c(fp64_complex x) { fp64_complex x2 = c_mul(x, x); return c_mul(c_mul(x2, x2), x); }
fp64_complex tvb_p6_c(fp64_complex x) { fp64_complex x2 = c_mul(x, x); return c_mul(c_mul(x2, x2), x2); }
fp64_complex tvb_p7_c(fp64_complex x) { fp64_complex x2 = c_mul(x, x); fp64_complex x4 = c_mul(x2, x2); return c_mul(c_mul(x4, x2), x); }
fp64_complex tvb_p8_c(fp64_complex x) { fp64_complex x2 = c_mul(x, x); fp64_complex x4 = c_mul(x2, x2); return c_mul(x4, x4); }
fp64_complex tvb_inv_c(fp64_complex x) { return c_div(c_real_only(FP64_ONE), x); }
fp64_complex tvb_inv_sq_c(fp64_complex x) { return c_div(c_real_only(FP64_ONE), c_mul(x, x)); }

float tvb_sign_f(float v) {
  if (isnan(v)) return v;
  return (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
}

float tvb_fmin_f(float a, float b) {
  if (isnan(a) || isnan(b)) return uintBitsToFloat(0x7FC00000u);
  return (a < b) ? a : b;
}

float tvb_fmax_f(float a, float b) {
  if (isnan(a) || isnan(b)) return uintBitsToFloat(0x7FC00000u);
  return (a > b) ? a : b;
}

float tvb_pow_f(float b, float e) {
  if (e == 0.0) return 1.0;
  if (isnan(b) || isnan(e)) return uintBitsToFloat(0x7FC00000u);
  if (b == 1.0) return 1.0;
  if (b == 0.0) return (e > 0.0) ? 0.0 : uintBitsToFloat(0x7F800000u);
  if (b < 0.0) {
    float ei = roundEven(e);
    if (ei == e) {
      float r = exp(e * log(-b));
      float h = ei * 0.5;
      return (roundEven(h) != h) ? -r : r;
    }
    return uintBitsToFloat(0x7FC00000u);
  }
  return pow(b, e);
}

float tvb_expm1_f(float x) {
  if (isnan(x)) return x;
  if (abs(x) <= 0.25) {
    return x * (1.0 + x * (0.5 + x * (0.1666666716337204 + x * (
        0.0416666679084301 + x * (0.008333333767950535 + x * 0.0013888889225199819)))));
  }
  return exp(x) - 1.0;
}

float tvb_log1p_f(float x) {
  if (isnan(x) || x < -1.0) return uintBitsToFloat(0x7FC00000u);
  if (x == -1.0) return uintBitsToFloat(0xFF800000u);
  if (abs(x) <= 0.25) {
    float z = x / (2.0 + x);
    float z2 = z * z;
    return 2.0 * z * (1.0 + z2 * (0.3333333432674408 + z2 * (
        0.20000000298023224 + z2 * 0.1428571492433548)));
  }
  if (isinf(x)) return x;
  if (x >= 1.0e7) return log(x);
  float u = 1.0 + x;
  return log(u) * (x / (u - 1.0));
}

float tvb_logistic_neg_f(float u) {
  if (isnan(u)) return u;
  float e = exp(-abs(u));
  float denom = 1.0 + e;
  return (u <= 0.0) ? (1.0 / denom) : (e / denom);
}

float tvb_div_one_plus_exp_f(float num, float u) {
  if (isnan(num) || isnan(u)) return num + u;
  float e = exp(-abs(u));
  float denom = 1.0 + e;
  return (u <= 0.0) ? (num / denom) : ((num * e) / denom);
}

float tvb_log_ratio_f(float a, float b) {
  if (isnan(a) || isnan(b) || a < 0.0 || b < 0.0) {
    return uintBitsToFloat(0x7FC00000u);
  }
  if (a == 0.0 || b == 0.0 || isinf(a) || isinf(b)) {
    float la = (a == 0.0) ? uintBitsToFloat(0xFF800000u)
                          : (isinf(a) ? uintBitsToFloat(0x7F800000u) : log(a));
    float lb = (b == 0.0) ? uintBitsToFloat(0xFF800000u)
                          : (isinf(b) ? uintBitsToFloat(0x7F800000u) : log(b));
    return la - lb;
  }
  float d = a - b;
  if (abs(d) <= 0.5 * b) {
    return tvb_log1p_f(d / b);
  }
  float q = a / b;
  return (q > 0.0 && !isinf(q)) ? log(q) : (log(a) - log(b));
}

float tvb_pos_log_ratio_f(float a, float b) {
  if (isnan(a) || isnan(b)) return uintBitsToFloat(0x7FC00000u);
  if (isinf(a) || isinf(b)) {
    if (isinf(a) && a > 0.0 && b >= 0.0 && !isinf(b)) return uintBitsToFloat(0x7F800000u);
    if (isinf(b) && b > 0.0 && a >= 0.0 && !isinf(a)) return uintBitsToFloat(0xFF800000u);
    return uintBitsToFloat(0x7FC00000u);
  }
  float ap = (a > 1.0e-6) ? a : 1.0e-6;
  float bp = (b > 1.0e-6) ? b : 1.0e-6;
  float d = ap - bp;
  if (abs(d) <= 0.5 * bp) {
    return tvb_log1p_f(d / bp);
  }
  float q = ap / bp;
  return (q > 0.0 && !isinf(q)) ? log(q) : (log(ap) - log(bp));
}

float tvb_log10_f(float x) { return fp64_to_float(fp64_log10(fp64_from_float(x))); }
float tvb_erf_f(float x) { return fp64_to_float(fp64_erf(fp64_from_float(x))); }
float tvb_erfc_f(float x) { return fp64_to_float(fp64_erfc(fp64_from_float(x))); }
float tvb_cbrt_f(float x) { return fp64_to_float(fp64_cbrt(fp64_from_float(x))); }
float tvb_hypot_f(float a, float b) { return fp64_to_float(fp64_hypot(fp64_from_float(a), fp64_from_float(b))); }

float tvb_py_mod_f(float a, float b) {
  float r = a - b * trunc(a / b);
  if (r != 0.0 && ((r < 0.0) != (b < 0.0))) r += b;
  return r;
}

float tvb_py_floordiv_f(float a, float b) { return floor(a / b); }

fp64 tvb_py_mod_d(fp64 a, fp64 b) {
  fp64 r = fp64_fmod(a, b);
  if (fp64_ne(r, FP64_ZERO) && (fp64_lt(r, FP64_ZERO) != fp64_lt(b, FP64_ZERO))) {
    r = fp64_add(r, b);
  }
  return r;
}

fp64 tvb_py_floordiv_d(fp64 a, fp64 b) { return fp64_floor(fp64_div(a, b)); }

bool tvb_bool_f(float x) { return x != 0.0; }
bool tvb_bool_d(fp64 x) { return fp64_ne(x, FP64_ZERO); }
float tvb_real_f(float x) { return x; }
float tvb_imag_f(float x) { return 0.0; }
fp64 tvb_real_d(fp64 x) { return x; }
fp64 tvb_imag_d(fp64 x) { return FP64_ZERO; }

fp64 c_real_val(fp64_complex z) { return z.re; }
fp64 c_real_val(fp64 x) { return x; }
fp64 c_imag_val(fp64_complex z) { return z.im; }
fp64 c_imag_val(fp64 x) { return FP64_ZERO; }
fp64_complex c_cplx(fp64 r) { return c_real_only(r); }
fp64_complex c_cplx(fp64_complex z) { return z; }
fp64_complex c_sel(bool cond, fp64_complex a, fp64_complex b) { return cond ? a : b; }
fp64_complex c_sel(bool cond, fp64 a, fp64_complex b) { return cond ? c_real_only(a) : b; }
fp64_complex c_sel(bool cond, fp64_complex a, fp64 b) { return cond ? a : c_real_only(b); }
fp64_complex c_sel(bool cond, fp64 a, fp64 b) { return c_real_only(cond ? a : b); }
fp64_complex c_atan2(fp64_complex a, fp64_complex b) { return c_real_only(fp64_atan2(a.re, b.re)); }
fp64_complex c_cbrt(fp64_complex z) { return c_real_only(fp64_cbrt(z.re)); }
fp64_complex c_erf(fp64_complex z) { return c_real_only(fp64_erf(z.re)); }
fp64_complex c_erfc(fp64_complex z) { return c_real_only(fp64_erfc(z.re)); }
fp64_complex c_fmax(fp64_complex a, fp64_complex b) { return c_real_only(fp64_fmax_nan_safe(a.re, b.re)); }
fp64_complex c_fmin(fp64_complex a, fp64_complex b) { return c_real_only(fp64_fmin_nan_safe(a.re, b.re)); }
fp64_complex c_hypot(fp64_complex a, fp64_complex b) { return c_real_only(fp64_hypot(a.re, b.re)); }
fp64_complex c_sign(fp64_complex z) { return c_real_only(fp64_sign(z.re)); }
fp64_complex c_floor(fp64_complex z) { return c_real_only(fp64_floor(z.re)); }
fp64_complex c_ceil(fp64_complex z) { return c_real_only(fp64_ceil(z.re)); }
fp64_complex c_py_mod(fp64_complex a, fp64_complex b) { return c_real_only(tvb_py_mod_d(a.re, b.re)); }
fp64_complex c_py_floordiv(fp64_complex a, fp64_complex b) { return c_real_only(tvb_py_floordiv_d(a.re, b.re)); }
fp64 c_pow_real_out(fp64 b, fp64 e) { return fp64_pow(b, e); }

// Fused Heun helpers matching integrate_stage.comp & noise_gen.comp bit-for-bit
float dfun_apply_bounds(uint s, uint model_id, uint sv, uint nm, uint nm_node, float v,
                        uint sv_lo_off, uint sv_hi_off, uint n_clamp,
                        uint clamp_idx_off, uint clamp_val_off) {
  if (model_id == 0u && sv == 0u) {
    v = f32_clamp_lo_nan_safe(v, 0.0);
  }
  if (sv_lo_off != 0xFFFFFFFFu) {
    v = f32_clamp_lo_nan_safe(v, st_f32(sv_lo_off + sv));
  }
  if (sv_hi_off != 0xFFFFFFFFu) {
    v = f32_clamp_hi_nan_safe(v, st_f32(sv_hi_off + sv));
  }
  for (uint ci = 0u; ci < n_clamp; ++ci) {
    if (static_words[clamp_idx_off + ci] == sv) {
      v = st_f32(clamp_val_off + ci * nm_node + nm);
      break;
    }
  }
  return v;
}

float dfun_philox_coloured_additive_noise(uint s, uint sv, uint nm, uint nm_total,
                                            uint row, uint B_stride, uint step_lo,
                                            uint step_hi, uvec2 pkey, uint eta_base,
                                            uint nsig_off) {
  uint elem_idx = sv * nm_total + nm;
  uvec4 ctr = uvec4(step_lo, step_hi, elem_idx >> 2u, s);
  float zf = philox4x32_normal_1_f32(ctr, pkey, elem_idx & 3u);
  fp64 dt_sl = f64_bits_to_fp64(uvec2(sn_desc(s, 23u), sn_desc(s, 24u)));
  fp64 ou_E = f64_bits_to_fp64(uvec2(sn_desc(s, 25u), sn_desc(s, 26u)));
  fp64 ou_s1e2 = f64_bits_to_fp64(uvec2(sn_desc(s, 27u), sn_desc(s, 28u)));
  uint eo = eta_base + (elem_idx * B_stride + row) * 2u;
  fp64 eta = fp64_fma(sim_fp64(eo), ou_E, fp64_mul(ou_s1e2, fp64_from_float(zf)));
  sim_store_fp64(eo, eta);
  fp64 dw = fp64_mul(dt_sl, eta);
  fp64 g = fp64_sqrt(fp64_mul(FP64_TWO, fp64_from_float(st_f32(nsig_off + elem_idx))));
  return fp64_to_float(fp64_mul(g, dw));
}

#endif  // TVB_SWEEP_DFUN_COMMON_GLSL
