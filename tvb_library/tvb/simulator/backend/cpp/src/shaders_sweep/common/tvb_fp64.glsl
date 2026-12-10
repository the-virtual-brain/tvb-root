// Polymorphic double-precision math runtime for TVB Vulkan 1.1 shaders.
// Supports BOTH hardware native IEEE-754 float64 (`#ifdef TVB_USE_NATIVE_FP64`)
// and pure-float32 Dekker-Knuth double-float emulation (`vec2(hi, lo)` `ds64`)
// when `VkPhysicalDeviceFeatures::shaderFloat64` is unavailable (e.g. MoltenVK).
//
// Zero float64 SPIR-V capabilities are emitted unless `TVB_USE_NATIVE_FP64` is
// defined at compile time. Zero `uint64_t` / `shaderInt64` requirements.

#ifndef TVB_SWEEP_FP64_GLSL
#define TVB_SWEEP_FP64_GLSL

#ifdef TVB_USE_NATIVE_FP64
#define fp64 double
#define FP64_CONST(d_lit, ds_hi, ds_lo) (d_lit)
#define FP64_ZERO 0.0LF
#define FP64_ONE 1.0LF
#define FP64_HALF 0.5LF
#define FP64_TWO 2.0LF
#else
#define fp64 vec2
#define FP64_CONST(d_lit, ds_hi, ds_lo) vec2(ds_hi, ds_lo)
#define FP64_ZERO vec2(0.0, 0.0)
#define FP64_ONE vec2(1.0, 0.0)
#define FP64_HALF vec2(0.5, 0.0)
#define FP64_TWO vec2(2.0, 0.0)
#endif

// ---- Pre-split 53-bit mathematical constants ----
#define FP64_PI               FP64_CONST(3.14159265358979312e+00LF, 3.141592741e+00, -8.742277657e-08)
#define FP64_TWO_PI           FP64_CONST(6.28318530717958623e+00LF, 6.283185482e+00, -1.748455531e-07)
#define FP64_HALF_PI          FP64_CONST(1.57079632679489656e+00LF, 1.570796371e+00, -4.371138829e-08)
#define FP64_QUARTER_PI       FP64_CONST(7.85398163397448279e-01LF, 7.853981853e-01, -2.185569414e-08)
#define FP64_HALF_PI_0        FP64_CONST(1.57079632673412561e+00LF, 1.570796371e+00, -4.377216101e-08)
#define FP64_HALF_PI_1        FP64_CONST(6.07709438327219686e-11LF, 6.077094383e-11, 0.000000000e+00)
#define FP64_INV_PI           FP64_CONST(3.18309886183790691e-01LF, 3.183098733e-01, 1.284127649e-08)
#define FP64_TWO_OVER_PI      FP64_CONST(6.36619772367581382e-01LF, 6.366197467e-01, 2.568255297e-08)
#define FP64_INV_SQRT_PI      FP64_CONST(5.64189583547756279e-01LF, 5.641896129e-01, -2.931769139e-08)
#define FP64_LN2              FP64_CONST(6.93147180559945286e-01LF, 6.931471825e-01, -1.904654212e-09)
#define FP64_LN2_HI           FP64_CONST(6.93147180558298714e-01LF, 6.931471825e-01, -1.906300895e-09)
#define FP64_LN2_LO           FP64_CONST(1.64657176782156967e-12LF, 1.646571768e-12, 0.000000000e+00)
#define FP64_INV_LN2          FP64_CONST(1.44269504088896339e+00LF, 1.442695022e+00, 1.925963034e-08)
#define FP64_LN10             FP64_CONST(2.30258509299404590e+00LF, 2.302585125e+00, -3.197543563e-08)
#define FP64_INV_LN10         FP64_CONST(4.34294481903251761e-01LF, 4.342944920e-01, -1.010304995e-08)
#define FP64_SQRT2            FP64_CONST(1.41421356237309515e+00LF, 1.414213538e+00, 2.420323497e-08)
#define FP64_SQRT_HALF        FP64_CONST(7.07106781186547573e-01LF, 7.071067691e-01, 1.210161749e-08)
#define FP64_E                FP64_CONST(2.71828182845904509e+00LF, 2.718281746e+00, 8.254840367e-08)
#define FP64_SIG_SCALE        FP64_CONST(1.81379936423421784e+00LF, 1.813799381e+00, -1.702188612e-08)

// ---- IEEE-754 float32 NaN-preserving helpers ----
bool f32_signbit(float x) {
  return (floatBitsToUint(x) >> 31u) != 0u;
}

float f32_clamp_lo_nan_safe(float v, float lo) {
  if (isnan(v)) return v;
  return (v < lo) ? lo : v;
}

float f32_clamp_hi_nan_safe(float v, float hi) {
  if (isnan(v)) return v;
  return (v > hi) ? hi : v;
}

#ifdef TVB_USE_NATIVE_FP64

fp64 fp64_nan() { return packDouble2x32(uvec2(0u, 0x7FF80000u)); }
fp64 fp64_pos_inf() { return packDouble2x32(uvec2(0u, 0x7FF00000u)); }
fp64 fp64_from_float(float x) { return double(x); }
float fp64_to_float(fp64 x) { return float(x); }
fp64 fp64_from_int(int i) { return double(i); }
uvec2 fp64_to_f64_bits(fp64 v) { return unpackDouble2x32(v); }
fp64 f64_bits_to_fp64(uvec2 b) { return packDouble2x32(b); }

bool fp64_isnan(fp64 a) { return isnan(a); }
bool fp64_isinf(fp64 a) { return isinf(a); }
bool fp64_isfinite(fp64 a) { return !isnan(a) && !isinf(a); }
bool fp64_signbit(fp64 a) { return (unpackDouble2x32(a).y >> 31u) != 0u; }

fp64 fp64_neg(fp64 a) { return -a; }
fp64 fp64_abs(fp64 a) { return abs(a); }
fp64 fp64_add(fp64 a, fp64 b) { return a + b; }
fp64 fp64_sub(fp64 a, fp64 b) { return a - b; }
fp64 fp64_mul(fp64 a, fp64 b) { return a * b; }
fp64 fp64_div(fp64 a, fp64 b) { return a / b; }
fp64 fp64_fma(fp64 a, fp64 b, fp64 c) { return fma(a, b, c); }
fp64 fp64_sq(fp64 a) { return a * a; }
fp64 fp64_sqrt(fp64 a) { return sqrt(a); }
fp64 fp64_floor(fp64 a) { return floor(a); }
fp64 fp64_ceil(fp64 a) { return ceil(a); }
fp64 fp64_trunc(fp64 a) { return trunc(a); }
fp64 fp64_roundeven(fp64 a) { return roundEven(a); }
fp64 fp64_ldexp(fp64 a, int e) { return ldexp(a, e); }
fp64 fp64_frexp(fp64 a, out int e) { return frexp(a, e); }

bool fp64_lt(fp64 a, fp64 b) { return a < b; }
bool fp64_le(fp64 a, fp64 b) { return a <= b; }
bool fp64_gt(fp64 a, fp64 b) { return a > b; }
bool fp64_ge(fp64 a, fp64 b) { return a >= b; }
bool fp64_eq(fp64 a, fp64 b) { return a == b; }
bool fp64_ne(fp64 a, fp64 b) { return a != b; }

#else  // ds64 (vec2 hi, lo)

fp64 fp64_nan() { return vec2(uintBitsToFloat(0x7FC00000u), 0.0); }
fp64 fp64_pos_inf() { return vec2(uintBitsToFloat(0x7F800000u), 0.0); }
fp64 fp64_from_float(float x) { return vec2(x, 0.0); }
float fp64_to_float(fp64 x) { return x.x + x.y; }
fp64 fp64_from_int(int i) {
  int hi_i = i & ~0xFF;
  int lo_i = i - hi_i;
  float a = float(hi_i);
  float b = float(lo_i);
  precise float s = a + b;
  precise float e = b - (s - a);
  return vec2(s, e);
}

vec2 ds64_quick_two_sum(float a, float b) {
  precise float s = a + b;
  precise float e = b - (s - a);
  return vec2(s, e);
}

vec2 ds64_two_sum(float a, float b) {
  precise float s = a + b;
  precise float bb = s - a;
  precise float e = (a - (s - bb)) + (b - bb);
  return vec2(s, e);
}

vec2 ds64_two_prod(float a, float b) {
  precise float p = a * b;
  float e = fma(a, b, -p);
  return vec2(p, e);
}

bool fp64_isnan(fp64 a) { return isnan(a.x) || isnan(a.y); }
bool fp64_isinf(fp64 a) { return isinf(a.x) || isinf(a.y); }
bool fp64_isfinite(fp64 a) { return !fp64_isnan(a) && !fp64_isinf(a); }
bool fp64_signbit(fp64 a) {
  return (floatBitsToUint(a.x) >> 31u) != 0u;
}

fp64 fp64_neg(fp64 a) { return vec2(-a.x, -a.y); }
fp64 fp64_abs(fp64 a) { return (a.x < 0.0) ? vec2(-a.x, -a.y) : a; }

fp64 fp64_add(fp64 a, fp64 b) {
  if (isnan(a.x) || isnan(b.x) || isnan(a.y) || isnan(b.y)) return fp64_nan();
  if (isinf(a.x) || isinf(b.x)) return vec2(a.x + b.x, 0.0);
  vec2 s = ds64_two_sum(a.x, b.x);
  vec2 t = ds64_two_sum(a.y, b.y);
  s.y += t.x;
  s = ds64_quick_two_sum(s.x, s.y);
  s.y += t.y;
  return ds64_quick_two_sum(s.x, s.y);
}

fp64 fp64_sub(fp64 a, fp64 b) {
  return fp64_add(a, vec2(-b.x, -b.y));
}

fp64 fp64_mul(fp64 a, fp64 b) {
  if (isnan(a.x) || isnan(b.x) || isnan(a.y) || isnan(b.y)) return fp64_nan();
  if (isinf(a.x) || isinf(b.x) || a.x == 0.0 || b.x == 0.0) {
    return vec2(a.x * b.x, 0.0);
  }
  vec2 p = ds64_two_prod(a.x, b.x);
  p.y += a.x * b.y + a.y * b.x;
  return ds64_quick_two_sum(p.x, p.y);
}

fp64 fp64_div(fp64 a, fp64 b) {
  if (isnan(a.x) || isnan(b.x) || isnan(a.y) || isnan(b.y)) return fp64_nan();
  if (b.x == 0.0 || isinf(a.x) || isinf(b.x)) {
    return vec2(a.x / b.x, 0.0);
  }
  float q1 = a.x / b.x;
  vec2 r = fp64_sub(a, fp64_mul(vec2(q1, 0.0), b));
  float q2 = r.x / b.x;
  r = fp64_sub(r, fp64_mul(vec2(q2, 0.0), b));
  float q3 = r.x / b.x;
  vec2 out_v = ds64_quick_two_sum(q1, q2);
  return fp64_add(out_v, vec2(q3, 0.0));
}

fp64 fp64_fma(fp64 a, fp64 b, fp64 c) {
  return fp64_add(fp64_mul(a, b), c);
}

fp64 fp64_sq(fp64 a) { return fp64_mul(a, a); }

fp64 fp64_sqrt(fp64 a) {
  if (isnan(a.x) || isnan(a.y)) return fp64_nan();
  if (a.x <= 0.0) return vec2(sqrt(a.x), 0.0);
  if (isinf(a.x)) return a;
  float x0 = 1.0 / sqrt(a.x);
  float r0 = a.x * x0;
  vec2 r2 = fp64_sub(a, ds64_two_prod(r0, r0));
  vec2 cor = vec2(0.5 * r2.x * x0, 0.0);
  return fp64_add(vec2(r0, 0.0), cor);
}

bool fp64_lt(fp64 a, fp64 b) {
  if (fp64_isnan(a) || fp64_isnan(b)) return false;
  return (a.x < b.x) || (a.x == b.x && a.y < b.y);
}
bool fp64_le(fp64 a, fp64 b) {
  if (fp64_isnan(a) || fp64_isnan(b)) return false;
  return (a.x < b.x) || (a.x == b.x && a.y <= b.y);
}
bool fp64_gt(fp64 a, fp64 b) { return fp64_lt(b, a); }
bool fp64_ge(fp64 a, fp64 b) { return fp64_le(b, a); }
bool fp64_eq(fp64 a, fp64 b) {
  if (fp64_isnan(a) || fp64_isnan(b)) return false;
  return a.x == b.x && a.y == b.y;
}
bool fp64_ne(fp64 a, fp64 b) {
  return (a.x != b.x) || (a.y != b.y);
}

fp64 fp64_floor(fp64 a) {
  if (!fp64_isfinite(a)) return a;
  float fh = floor(a.x);
  if (fh != a.x) return vec2(fh, 0.0);
  return ds64_quick_two_sum(fh, floor(a.y));
}

fp64 fp64_ceil(fp64 a) {
  if (!fp64_isfinite(a)) return a;
  float ch = ceil(a.x);
  if (ch != a.x) return vec2(ch, 0.0);
  return ds64_quick_two_sum(ch, ceil(a.y));
}

fp64 fp64_trunc(fp64 a) {
  return (a.x >= 0.0) ? fp64_floor(a) : fp64_ceil(a);
}

fp64 fp64_roundeven(fp64 a) {
  if (!fp64_isfinite(a)) return a;
  float rh = roundEven(a.x);
  if (abs(rh - a.x) == 0.5 && a.y != 0.0) {
    return vec2((a.y > 0.0) ? floor(a.x + 1.0) : floor(a.x), 0.0);
  }
  if (rh == a.x) return ds64_quick_two_sum(rh, roundEven(a.y));
  return vec2(rh, 0.0);
}

fp64 fp64_ldexp(fp64 a, int e) {
  int e1 = clamp(e, -126, 127);
  int e2 = clamp(e - e1, -126, 127);
  int e3 = clamp(e - e1 - e2, -126, 127);
  float hi = ldexp(ldexp(ldexp(a.x, e1), e2), e3);
  float lo = ldexp(ldexp(ldexp(a.y, e1), e2), e3);
  bool ok = !isinf(hi) && !isnan(hi) && !isinf(lo) && !isnan(lo);
  return vec2(hi, ok ? lo : 0.0);
}

fp64 fp64_frexp(fp64 a, out int e) {
  if (!fp64_isfinite(a) || a.x == 0.0) {
    e = 0;
    return a;
  }
  int e0 = 0;
  float mhi = frexp(a.x, e0);
  int s1 = clamp(-e0, -126, 127);
  float mlo = ldexp(ldexp(a.y, s1), (-e0) - s1);
  vec2 m = ds64_quick_two_sum(mhi, mlo);
  fp64 am = fp64_abs(m);
  if (fp64_ge(am, FP64_ONE)) {
    m *= 0.5;
    e0 += 1;
  } else if (fp64_ne(m, FP64_ZERO) && fp64_lt(am, FP64_HALF)) {
    m *= 2.0;
    e0 -= 1;
  }
  e = e0;
  return m;
}

fp64 f64_bits_to_fp64(uvec2 b) {
  uint lo_w = b.x;
  uint hi_w = b.y;
  uint sbit = hi_w >> 31u;
  int exp64 = int((hi_w >> 20u) & 0x7FFu);
  uint fhi = hi_w & 0xFFFFFu;
  if (exp64 == 0x7FF) {
    if ((fhi | lo_w) != 0u) return fp64_nan();
    return (sbit != 0u) ? fp64_neg(fp64_pos_inf()) : fp64_pos_inf();
  }
  if (exp64 == 0 && fhi == 0u && lo_w == 0u) {
    return vec2(uintBitsToFloat(sbit << 31u), 0.0);
  }
  int e_unb = (exp64 == 0) ? -1022 : (exp64 - 1023);
  if (e_unb > 127) {
    return (sbit != 0u) ? fp64_neg(fp64_pos_inf()) : fp64_pos_inf();
  }
  if (e_unb < -149) {
    return vec2(uintBitsToFloat(sbit << 31u), 0.0);
  }
  uint top21 = ((exp64 == 0) ? 0u : (1u << 20u)) | fhi;
  uint c2 = top21 >> 3u;
  uint c1 = ((top21 & 7u) << 15u) | (lo_w >> 17u);
  uint c0 = lo_w & 0x1FFFFu;
  fp64 acc = fp64_add(vec2(ldexp(float(c2), e_unb - 17), 0.0),
                      fp64_add(vec2(ldexp(float(c1), e_unb - 35), 0.0),
                               vec2(ldexp(float(c0), e_unb - 52), 0.0)));
  return (sbit != 0u) ? fp64_neg(acc) : acc;
}

uvec2 fp64_to_f64_bits(fp64 a_in) {
  if (fp64_isnan(a_in)) return uvec2(0u, 0x7FF80000u);
  if (fp64_isinf(a_in)) {
    uint sb = (a_in.x < 0.0) ? 0x80000000u : 0u;
    return uvec2(0u, 0x7FF00000u | sb);
  }
  fp64 a = ds64_quick_two_sum(a_in.x, a_in.y);
  if (a.x == 0.0 && a.y == 0.0) {
    uint sb = floatBitsToUint(a_in.x) & 0x80000000u;
    return uvec2(0u, sb);
  }
  uint sb = (a.x < 0.0) ? 1u : 0u;
  fp64 p = (sb != 0u) ? vec2(-a.x, -a.y) : a;
  int e = 0;
  fp64 m = fp64_frexp(p, e);
  // Shift frexp [0.5, 1.0) -> [1.0, 2.0) with exact exponent tracking
  m *= 2.0;
  e -= 1;
  if (fp64_ge(m, FP64_TWO)) {
    m *= 0.5;
    e += 1;
  } else if (fp64_lt(m, FP64_ONE)) {
    m *= 2.0;
    e -= 1;
  }
  fp64 frac = fp64_sub(m, vec2(1.0, 0.0));
  if (fp64_lt(frac, FP64_ZERO)) {
    frac = FP64_ZERO;
  }
  float q20_f = floor(clamp(ldexp(frac.x + frac.y, 20), 0.0, 1048575.0));
  uint frac_hi = uint(q20_f);
  fp64 rem = fp64_sub(frac, vec2(ldexp(q20_f, -20), 0.0));
  float lo_f = roundEven(ldexp(rem.x + rem.y, 52));
  if (lo_f < 0.0) {
    lo_f += 4294967296.0;
    if (frac_hi > 0u) {
      frac_hi -= 1u;
    } else {
      frac_hi = 0xFFFFFu;
      e -= 1;
    }
  }
  if (lo_f >= 4294967296.0) {
    lo_f -= 4294967296.0;
    frac_hi += 1u;
    if (frac_hi > 0xFFFFFu) {
      frac_hi = 0u;
      e += 1;
    }
  }
  uint frac_lo = uint(clamp(lo_f, 0.0, 4294967295.0));
  int exp64 = e + 1023;
  if (exp64 >= 2047) return uvec2(0u, 0x7FF00000u | (sb << 31u));
  if (exp64 <= 0) return uvec2(0u, sb << 31u);
  return uvec2(frac_lo, (sb << 31u) | (uint(exp64) << 20u) | frac_hi);
}

#endif  // TVB_USE_NATIVE_FP64 vs ds64

// ---- Polymorphic helpers built atop fp64 primitives ----

fp64 fp64_fmin_nan_safe(fp64 a, fp64 b) {
  if (fp64_isnan(a) || fp64_isnan(b)) return fp64_nan();
  return fp64_lt(a, b) ? a : b;
}
fp64 fp64_fmax_nan_safe(fp64 a, fp64 b) {
  if (fp64_isnan(a) || fp64_isnan(b)) return fp64_nan();
  return fp64_gt(a, b) ? a : b;
}

fp64 fp64_fmod(fp64 a, fp64 b) {
  if (fp64_isnan(a) || fp64_isnan(b) || fp64_eq(b, FP64_ZERO) || fp64_isinf(a)) {
    return fp64_nan();
  }
  if (fp64_isinf(b)) return a;
  fp64 q = fp64_trunc(fp64_div(a, b));
  return fp64_sub(a, fp64_mul(q, b));
}

fp64 fp64_exp(fp64 x) {
  if (fp64_isnan(x)) return x;
#ifdef TVB_USE_NATIVE_FP64
  if (fp64_gt(x, FP64_CONST(7.09782699999999977e+02LF, 7.097827148e+02, -1.484375025e-05))) return fp64_pos_inf();
  if (fp64_lt(x, FP64_CONST(-7.45133199999999988e+02LF, -7.451331787e+02, -2.128906272e-05))) return FP64_ZERO;
#else
  if (fp64_gt(x, FP64_CONST(8.87228300000000000e+01LF, 8.872283173e+01, -1.728534698e-06))) return fp64_pos_inf();
  if (fp64_lt(x, FP64_CONST(-1.03972080000000000e+02LF, -1.039720840e+02, 4.045410156e-06))) return FP64_ZERO;
#endif
  fp64 kf = fp64_roundeven(fp64_mul(x, FP64_INV_LN2));
  int k = int(fp64_to_float(kf));
  fp64 r = fp64_sub(fp64_sub(x, fp64_mul(kf, FP64_LN2_HI)),
                    fp64_mul(kf, FP64_LN2_LO));
  fp64 p = FP64_CONST(2.50521083854417202e-08LF, 2.505210794e-08, 4.417623045e-16);
  p = fp64_fma(p, r, FP64_CONST(2.75573192239858883e-07LF, 2.755731998e-07, -7.575112209e-15));
  p = fp64_fma(p, r, FP64_CONST(2.75573192239858925e-06LF, 2.755731884e-06, 3.793571224e-14));
  p = fp64_fma(p, r, FP64_CONST(2.48015873015873016e-05LF, 2.480158764e-05, -3.406996094e-13));
  p = fp64_fma(p, r, FP64_CONST(1.98412698412698413e-04LF, 1.984127011e-04, -2.725596875e-12));
  p = fp64_fma(p, r, FP64_CONST(1.38888888888888894e-03LF, 1.388888923e-03, -3.363109444e-11));
  p = fp64_fma(p, r, FP64_CONST(8.33333333333333322e-03LF, 8.333333768e-03, -4.346172033e-10));
  p = fp64_fma(p, r, FP64_CONST(4.16666666666666644e-02LF, 4.166666791e-02, -1.241763470e-09));
  p = fp64_fma(p, r, FP64_CONST(1.66666666666666657e-01LF, 1.666666716e-01, -4.967053879e-09));
  p = fp64_fma(p, r, FP64_HALF);
  p = fp64_fma(p, r, FP64_ONE);
  p = fp64_fma(p, r, FP64_ONE);
  return fp64_ldexp(p, k);
}

fp64 fp64_expm1(fp64 x) {
  if (fp64_isnan(x)) return x;
  if (fp64_gt(fp64_abs(x), FP64_CONST(2.50000000000000000e-01LF, 2.500000000e-01, 0.000000000e+00))) {
    return fp64_sub(fp64_exp(x), FP64_ONE);
  }
  fp64 p = FP64_CONST(2.08767569878681002e-09LF, 2.087675588e-09, 1.108283981e-16);
  p = fp64_fma(p, x, FP64_CONST(2.50521083854417202e-08LF, 2.505210794e-08, 4.417623045e-16));
  p = fp64_fma(p, x, FP64_CONST(2.75573192239858883e-07LF, 2.755731998e-07, -7.575112209e-15));
  p = fp64_fma(p, x, FP64_CONST(2.75573192239858925e-06LF, 2.755731884e-06, 3.793571224e-14));
  p = fp64_fma(p, x, FP64_CONST(2.48015873015873016e-05LF, 2.480158764e-05, -3.406996094e-13));
  p = fp64_fma(p, x, FP64_CONST(1.98412698412698413e-04LF, 1.984127011e-04, -2.725596875e-12));
  p = fp64_fma(p, x, FP64_CONST(1.38888888888888894e-03LF, 1.388888923e-03, -3.363109444e-11));
  p = fp64_fma(p, x, FP64_CONST(8.33333333333333322e-03LF, 8.333333768e-03, -4.346172033e-10));
  p = fp64_fma(p, x, FP64_CONST(4.16666666666666644e-02LF, 4.166666791e-02, -1.241763470e-09));
  p = fp64_fma(p, x, FP64_CONST(1.66666666666666657e-01LF, 1.666666716e-01, -4.967053879e-09));
  p = fp64_fma(p, x, FP64_HALF);
  p = fp64_fma(p, x, FP64_ONE);
  return fp64_mul(p, x);
}

fp64 fp64_log(fp64 x) {
  if (fp64_isnan(x) || fp64_lt(x, FP64_ZERO)) return fp64_nan();
  if (fp64_eq(x, FP64_ZERO)) return fp64_neg(fp64_pos_inf());
  if (fp64_isinf(x)) return fp64_pos_inf();
  int e = 0;
  fp64 m = fp64_frexp(x, e);
  if (fp64_lt(m, FP64_SQRT_HALF)) {
    m = fp64_mul(m, FP64_TWO);
    e -= 1;
  }
  fp64 u = fp64_div(fp64_sub(m, FP64_ONE), fp64_add(m, FP64_ONE));
  fp64 u2 = fp64_sq(u);
  fp64 poly = FP64_CONST(5.26315789473684181e-02LF, 5.263157934e-02, -3.921358238e-10);
  poly = fp64_fma(poly, u2, FP64_CONST(5.88235294117647051e-02LF, 5.882352963e-02, -2.191347243e-10));
  poly = fp64_fma(poly, u2, FP64_CONST(6.66666666666666657e-02LF, 6.666667014e-02, -3.476937627e-09));
  poly = fp64_fma(poly, u2, FP64_CONST(7.69230769230769273e-02LF, 7.692307979e-02, -2.865607973e-09));
  poly = fp64_fma(poly, u2, FP64_CONST(9.09090909090909116e-02LF, 9.090909362e-02, -2.709302116e-09));
  poly = fp64_fma(poly, u2, FP64_CONST(1.11111111111111105e-01LF, 1.111111119e-01, -8.278422947e-10));
  poly = fp64_fma(poly, u2, FP64_CONST(1.42857142857142849e-01LF, 1.428571492e-01, -6.386212004e-09));
  poly = fp64_fma(poly, u2, FP64_CONST(2.00000000000000011e-01LF, 2.000000030e-01, -2.980232283e-09));
  poly = fp64_fma(poly, u2, FP64_CONST(3.33333333333333315e-01LF, 3.333333433e-01, -9.934107759e-09));
  poly = fp64_fma(poly, u2, FP64_ONE);
  fp64 ln_m = fp64_mul(FP64_TWO, fp64_mul(u, poly));
  fp64 ef = fp64_from_int(e);
  return fp64_add(fp64_add(fp64_mul(ef, FP64_LN2_HI), ln_m),
                  fp64_mul(ef, FP64_LN2_LO));
}

fp64 fp64_log1p(fp64 x) {
  if (fp64_isnan(x)) return x;
  if (fp64_gt(fp64_abs(x), FP64_CONST(2.50000000000000000e-01LF, 2.500000000e-01, 0.000000000e+00))) {
    return fp64_log(fp64_add(FP64_ONE, x));
  }
  fp64 u = fp64_div(x, fp64_add(FP64_TWO, x));
  fp64 u2 = fp64_sq(u);
  fp64 poly = FP64_CONST(5.88235294117647051e-02LF, 5.882352963e-02, -2.191347243e-10);
  poly = fp64_fma(poly, u2, FP64_CONST(6.66666666666666657e-02LF, 6.666667014e-02, -3.476937627e-09));
  poly = fp64_fma(poly, u2, FP64_CONST(7.69230769230769273e-02LF, 7.692307979e-02, -2.865607973e-09));
  poly = fp64_fma(poly, u2, FP64_CONST(9.09090909090909116e-02LF, 9.090909362e-02, -2.709302116e-09));
  poly = fp64_fma(poly, u2, FP64_CONST(1.11111111111111105e-01LF, 1.111111119e-01, -8.278422947e-10));
  poly = fp64_fma(poly, u2, FP64_CONST(1.42857142857142849e-01LF, 1.428571492e-01, -6.386212004e-09));
  poly = fp64_fma(poly, u2, FP64_CONST(2.00000000000000011e-01LF, 2.000000030e-01, -2.980232283e-09));
  poly = fp64_fma(poly, u2, FP64_CONST(3.33333333333333315e-01LF, 3.333333433e-01, -9.934107759e-09));
  poly = fp64_fma(poly, u2, FP64_ONE);
  return fp64_mul(FP64_TWO, fp64_mul(u, poly));
}

fp64 fp64_log10(fp64 x) {
  return fp64_mul(fp64_log(x), FP64_INV_LN10);
}

fp64 fp64_sin_poly(fp64 x) {
  fp64 x2 = fp64_sq(x);
  fp64 p = FP64_CONST(1.60590438368216133e-10LF, 1.605904437e-10, -5.352526512e-18);
  p = fp64_fma(p, x2, FP64_CONST(-2.50521083854417202e-08LF, -2.505210794e-08, -4.417623045e-16));
  p = fp64_fma(p, x2, FP64_CONST(2.75573192239858925e-06LF, 2.755731884e-06, 3.793571224e-14));
  p = fp64_fma(p, x2, FP64_CONST(-1.98412698412698413e-04LF, -1.984127011e-04, 2.725596875e-12));
  p = fp64_fma(p, x2, FP64_CONST(8.33333333333333322e-03LF, 8.333333768e-03, -4.346172033e-10));
  p = fp64_fma(p, x2, FP64_CONST(-1.66666666666666657e-01LF, -1.666666716e-01, 4.967053879e-09));
  return fp64_add(x, fp64_mul(x, fp64_mul(x2, p)));
}

fp64 fp64_cos_poly(fp64 x) {
  fp64 x2 = fp64_sq(x);
  fp64 p = FP64_CONST(2.08767569878681002e-09LF, 2.087675588e-09, 1.108283981e-16);
  p = fp64_fma(p, x2, FP64_CONST(-2.75573192239858883e-07LF, -2.755731998e-07, 7.575112209e-15));
  p = fp64_fma(p, x2, FP64_CONST(2.48015873015873016e-05LF, 2.480158764e-05, -3.406996094e-13));
  p = fp64_fma(p, x2, FP64_CONST(-1.38888888888888894e-03LF, -1.388888923e-03, 3.363109444e-11));
  p = fp64_fma(p, x2, FP64_CONST(4.16666666666666644e-02LF, 4.166666791e-02, -1.241763470e-09));
  p = fp64_fma(p, x2, FP64_CONST(-5.00000000000000000e-01LF, -5.000000000e-01, 0.000000000e+00));
  return fp64_fma(p, x2, FP64_ONE);
}

void fp64_sincos(fp64 x, out fp64 s_out, out fp64 c_out) {
  if (!fp64_isfinite(x)) {
    s_out = fp64_nan();
    c_out = fp64_nan();
    return;
  }
  fp64 kf = fp64_roundeven(fp64_mul(x, FP64_TWO_OVER_PI));
  int k = int(fp64_to_float(kf)) & 3;
  fp64 r = fp64_sub(fp64_sub(x, fp64_mul(kf, FP64_HALF_PI_0)),
                    fp64_mul(kf, FP64_HALF_PI_1));
  fp64 sp = fp64_sin_poly(r);
  fp64 cp = fp64_cos_poly(r);
  if (k == 0) {
    s_out = sp; c_out = cp;
  } else if (k == 1) {
    s_out = cp; c_out = fp64_neg(sp);
  } else if (k == 2) {
    s_out = fp64_neg(sp); c_out = fp64_neg(cp);
  } else {
    s_out = fp64_neg(cp); c_out = sp;
  }
}

fp64 fp64_sin(fp64 x) { fp64 s, c; fp64_sincos(x, s, c); return s; }
fp64 fp64_cos(fp64 x) { fp64 s, c; fp64_sincos(x, s, c); return c; }
fp64 fp64_tan(fp64 x) {
  fp64 s, c; fp64_sincos(x, s, c); return fp64_div(s, c);
}

fp64 fp64_sinh(fp64 x) {
  if (fp64_isnan(x)) return x;
  fp64 ax = fp64_abs(x);
  if (fp64_lt(ax, FP64_CONST(1.00000000000000000e+00LF, 1.000000000e+00, 0.000000000e+00))) {
    fp64 ep = fp64_expm1(x);
    fp64 em = fp64_expm1(fp64_neg(x));
    return fp64_mul(FP64_HALF, fp64_sub(ep, em));
  }
  fp64 ep = fp64_exp(ax);
  fp64 val = fp64_mul(FP64_HALF, fp64_sub(ep, fp64_div(FP64_ONE, ep)));
  return fp64_signbit(x) ? fp64_neg(val) : val;
}

fp64 fp64_cosh(fp64 x) {
  if (fp64_isnan(x)) return x;
  fp64 ep = fp64_exp(fp64_abs(x));
  return fp64_mul(FP64_HALF, fp64_add(ep, fp64_div(FP64_ONE, ep)));
}

fp64 fp64_tanh(fp64 x) {
  if (fp64_isnan(x)) return x;
  fp64 ax = fp64_abs(x);
  if (fp64_ge(ax, FP64_CONST(2.00000000000000000e+01LF, 2.000000000e+01, 0.000000000e+00))) {
    return fp64_signbit(x) ? fp64_neg(FP64_ONE) : FP64_ONE;
  }
  fp64 e2m1 = fp64_expm1(fp64_mul(FP64_TWO, ax));
  fp64 t = fp64_div(e2m1, fp64_add(e2m1, FP64_TWO));
  return fp64_signbit(x) ? fp64_neg(t) : t;
}

fp64 fp64_atan(fp64 x) {
  if (fp64_isnan(x)) return x;
  bool neg = fp64_signbit(x);
  fp64 ax = fp64_abs(x);
  if (fp64_isinf(ax)) return neg ? fp64_neg(FP64_HALF_PI) : FP64_HALF_PI;
  int region = 0;
  fp64 t = ax;
  if (fp64_gt(ax, FP64_CONST(2.41421356237309492e+00LF, 2.414213657e+00, -9.500605813e-08))) {
    t = fp64_div(FP64_ONE, ax);
    region = 2;
  } else if (fp64_gt(ax, FP64_CONST(4.14213562373095034e-01LF, 4.142135680e-01, -5.599088304e-09))) {
    t = fp64_div(fp64_sub(ax, FP64_ONE), fp64_add(ax, FP64_ONE));
    region = 1;
  }
  fp64 t2 = fp64_sq(t);
  fp64 p = FP64_CONST(-4.34782608695652162e-02LF, -4.347826168e-02, 8.098457460e-10);
  p = fp64_fma(p, t2, FP64_CONST(4.76190476190476164e-02LF, 4.761904851e-02, -8.869738832e-10));
  p = fp64_fma(p, t2, FP64_CONST(-5.26315789473684181e-02LF, -5.263157934e-02, 3.921358238e-10));
  p = fp64_fma(p, t2, FP64_CONST(5.88235294117647051e-02LF, 5.882352963e-02, -2.191347243e-10));
  p = fp64_fma(p, t2, FP64_CONST(-6.66666666666666657e-02LF, -6.666667014e-02, 3.476937627e-09));
  p = fp64_fma(p, t2, FP64_CONST(7.69230769230769273e-02LF, 7.692307979e-02, -2.865607973e-09));
  p = fp64_fma(p, t2, FP64_CONST(-9.09090909090909116e-02LF, -9.090909362e-02, 2.709302116e-09));
  p = fp64_fma(p, t2, FP64_CONST(1.11111111111111105e-01LF, 1.111111119e-01, -8.278422947e-10));
  p = fp64_fma(p, t2, FP64_CONST(-1.42857142857142849e-01LF, -1.428571492e-01, 6.386212004e-09));
  p = fp64_fma(p, t2, FP64_CONST(2.00000000000000011e-01LF, 2.000000030e-01, -2.980232283e-09));
  p = fp64_fma(p, t2, FP64_CONST(-3.33333333333333315e-01LF, -3.333333433e-01, 9.934107759e-09));
  fp64 res = fp64_add(t, fp64_mul(t, fp64_mul(t2, p)));
  if (region == 1) res = fp64_add(FP64_QUARTER_PI, res);
  else if (region == 2) res = fp64_sub(FP64_HALF_PI, res);
  return neg ? fp64_neg(res) : res;
}

fp64 fp64_atan2(fp64 y, fp64 x) {
  if (fp64_isnan(y) || fp64_isnan(x)) return fp64_nan();
  if (fp64_gt(x, FP64_ZERO)) return fp64_atan(fp64_div(y, x));
  if (fp64_lt(x, FP64_ZERO)) {
    fp64 a = fp64_atan(fp64_div(y, x));
    return fp64_ge(y, FP64_ZERO) ? fp64_add(a, FP64_PI) : fp64_sub(a, FP64_PI);
  }
  if (fp64_gt(y, FP64_ZERO)) return FP64_HALF_PI;
  if (fp64_lt(y, FP64_ZERO)) return fp64_neg(FP64_HALF_PI);
  return FP64_ZERO;
}

fp64 fp64_asin(fp64 x) {
  if (fp64_isnan(x) || fp64_gt(fp64_abs(x), FP64_ONE)) return fp64_nan();
  return fp64_atan2(x, fp64_sqrt(fp64_sub(FP64_ONE, fp64_sq(x))));
}

fp64 fp64_acos(fp64 x) {
  return fp64_sub(FP64_HALF_PI, fp64_asin(x));
}

fp64 fp64_hypot(fp64 x, fp64 y) {
  if (fp64_isinf(x) || fp64_isinf(y)) return fp64_pos_inf();
  if (fp64_isnan(x) || fp64_isnan(y)) return fp64_nan();
  fp64 ax = fp64_abs(x);
  fp64 ay = fp64_abs(y);
  if (fp64_lt(ax, ay)) { fp64 tmp = ax; ax = ay; ay = tmp; }
  if (fp64_eq(ax, FP64_ZERO)) return FP64_ZERO;
  fp64 r = fp64_div(ay, ax);
  return fp64_mul(ax, fp64_sqrt(fp64_add(FP64_ONE, fp64_sq(r))));
}

fp64 fp64_cbrt(fp64 x) {
  if (fp64_isnan(x) || fp64_eq(x, FP64_ZERO) || fp64_isinf(x)) return x;
  bool neg = fp64_signbit(x);
  fp64 ax = fp64_abs(x);
  fp64 y = fp64_exp(fp64_div(fp64_log(ax), FP64_CONST(3.00000000000000000e+00LF, 3.000000000e+00, 0.000000000e+00)));
  // 2 Halley refinement steps
  for (int it = 0; it < 2; ++it) {
    fp64 y3 = fp64_mul(y, fp64_sq(y));
    y = fp64_mul(y, fp64_div(fp64_add(y3, fp64_mul(FP64_TWO, ax)),
                             fp64_add(fp64_mul(FP64_TWO, y3), ax)));
  }
  return neg ? fp64_neg(y) : y;
}

fp64 fp64_pow(fp64 b, fp64 e) {
  if (fp64_eq(e, FP64_ZERO)) return FP64_ONE;
  if (fp64_isnan(b) || fp64_isnan(e)) return fp64_nan();
  if (fp64_eq(b, FP64_ONE)) return FP64_ONE;
  if (fp64_eq(b, FP64_ZERO)) {
    if (fp64_gt(e, FP64_ZERO)) return FP64_ZERO;
    return fp64_pos_inf();
  }
  if (fp64_lt(b, FP64_ZERO)) {
    fp64 ei = fp64_roundeven(e);
    if (fp64_eq(ei, e)) {
      fp64 res = fp64_exp(fp64_mul(e, fp64_log(fp64_neg(b))));
      fp64 half_e = fp64_mul(ei, FP64_HALF);
      bool odd = fp64_ne(fp64_roundeven(half_e), half_e);
      return odd ? fp64_neg(res) : res;
    }
    return fp64_nan();
  }
  return fp64_exp(fp64_mul(e, fp64_log(b)));
}

// ---- Cody (1969) Rational Chebyshev erf / erfc (< 1e-15 double accuracy) ----
fp64 fp64_cody_erf_core(fp64 x, bool do_erfc) {
  if (fp64_isnan(x)) return x;
  fp64 y = fp64_abs(x);
  bool xneg = fp64_lt(x, FP64_ZERO);
  if (fp64_le(y, FP64_CONST(4.68750000000000000e-01LF, 4.687500000e-01, 0.000000000e+00))) {
    fp64 z = fp64_sq(y);
    fp64 xnum = fp64_mul(FP64_CONST(1.85777706184603153e-01LF, 1.857777089e-01, -2.703450797e-09), z);
    fp64 xden = z;
    xnum = fp64_mul(fp64_add(xnum, FP64_CONST(3.16112374387056549e+00LF, 3.161123753e+00, -8.723429090e-09)), z);
    xden = fp64_mul(fp64_add(xden, FP64_CONST(2.36012909523441223e+01LF, 2.360129166e+01, -7.041500112e-07)), z);
    xnum = fp64_mul(fp64_add(xnum, FP64_CONST(1.13864154151050158e+02LF, 1.138641510e+02, 3.150073553e-06)), z);
    xden = fp64_mul(fp64_add(xden, FP64_CONST(2.44024637934444172e+02LF, 2.440246429e+02, -5.009891538e-06)), z);
    xnum = fp64_mul(fp64_add(xnum, FP64_CONST(3.77485237685302025e+02LF, 3.774852295e+02, 8.193114809e-06)), z);
    xden = fp64_mul(fp64_add(xden, FP64_CONST(1.28261652607737233e+03LF, 1.282616577e+03, -5.107106699e-05)), z);
    fp64 res = fp64_div(fp64_mul(x, fp64_add(xnum, FP64_CONST(3.20937758913846938e+03LF, 3.209377686e+03, -9.640840290e-05))),
                        fp64_add(xden, FP64_CONST(2.84423683343917082e+03LF, 2.844236816e+03, 1.703292037e-05)));
    return do_erfc ? fp64_sub(FP64_ONE, res) : res;
  }
  if (fp64_le(y, FP64_CONST(4.00000000000000000e+00LF, 4.000000000e+00, 0.000000000e+00))) {
    fp64 xnum = fp64_mul(FP64_CONST(2.15311535474403834e-08LF, 2.153115375e-08, -2.013701586e-16), y);
    fp64 xden = y;
    xnum = fp64_mul(fp64_add(xnum, FP64_CONST(5.64188496988670130e-01LF, 5.641884804e-01, 1.661147309e-08)), y);
    xden = fp64_mul(fp64_add(xden, FP64_CONST(1.57449261107098355e+01LF, 1.574492645e+01, -3.419268921e-07)), y);
    xnum = fp64_mul(fp64_add(xnum, FP64_CONST(8.88314979438837682e+00LF, 8.883150101e+00, -3.063196345e-07)), y);
    xden = fp64_mul(fp64_add(xden, FP64_CONST(1.17693950891312497e+02LF, 1.176939545e+02, -3.576461040e-06)), y);
    xnum = fp64_mul(fp64_add(xnum, FP64_CONST(6.61191906371416280e+01LF, 6.611919403e+01, -3.393620091e-06)), y);
    xden = fp64_mul(fp64_add(xden, FP64_CONST(5.37181101862009882e+02LF, 5.371810913e+02, 1.055341636e-05)), y);
    xnum = fp64_mul(fp64_add(xnum, FP64_CONST(2.98635138197400124e+02LF, 2.986351318e+02, 6.361462511e-06)), y);
    xden = fp64_mul(fp64_add(xden, FP64_CONST(1.62138957456669027e+03LF, 1.621389526e+03, 4.819950118e-05)), y);
    xnum = fp64_mul(fp64_add(xnum, FP64_CONST(8.81952221241769053e+02LF, 8.819522095e+02, 1.176911246e-05)), y);
    xden = fp64_mul(fp64_add(xden, FP64_CONST(3.29079923573345968e+03LF, 3.290799316e+03, -8.067279123e-05)), y);
    xnum = fp64_mul(fp64_add(xnum, FP64_CONST(1.71204761263407067e+03LF, 1.712047607e+03, 5.212195902e-06)), y);
    xden = fp64_mul(fp64_add(xden, FP64_CONST(4.36261909014324738e+03LF, 4.362619141e+03, -5.048175080e-05)), y);
    xnum = fp64_mul(fp64_add(xnum, FP64_CONST(2.05107837782607157e+03LF, 2.051078369e+03, 8.685447028e-06)), y);
    xden = fp64_mul(fp64_add(xden, FP64_CONST(3.43936767414372162e+03LF, 3.439367676e+03, -1.637528385e-06)), y);
    fp64 res = fp64_div(fp64_add(xnum, FP64_CONST(1.23033935479799720e+03LF, 1.230339355e+03, -6.707527973e-07)),
                        fp64_add(xden, FP64_CONST(1.23033935480374953e+03LF, 1.230339355e+03, -6.650004707e-07)));
    fp64 ysq = fp64_ldexp(fp64_trunc(fp64_ldexp(y, 4)), -4);
    fp64 dl = fp64_mul(fp64_sub(y, ysq), fp64_add(y, ysq));
    res = fp64_mul(fp64_mul(fp64_exp(fp64_neg(fp64_sq(ysq))),
                            fp64_exp(fp64_neg(dl))),
                   res);
    if (!do_erfc) {
      fp64 r = fp64_add(fp64_sub(FP64_HALF, res), FP64_HALF);
      return xneg ? fp64_neg(r) : r;
    }
    return xneg ? fp64_sub(FP64_TWO, res) : res;
  }
  if (fp64_ge(y, FP64_CONST(2.71999999999999993e+01LF, 2.720000076e+01, -7.629394645e-07))) {
    if (!do_erfc) return xneg ? fp64_neg(FP64_ONE) : FP64_ONE;
    return xneg ? FP64_TWO : FP64_ZERO;
  }
  fp64 z = fp64_div(FP64_ONE, fp64_sq(y));
  fp64 xnum = fp64_mul(FP64_CONST(1.63153871373020974e-02LF, 1.631538756e-02, -4.246152041e-10), z);
  fp64 xden = z;
  xnum = fp64_mul(fp64_add(xnum, FP64_CONST(3.05326634961232357e-01LF, 3.053266406e-01, -5.644694046e-09)), z);
  xden = fp64_mul(fp64_add(xden, FP64_CONST(2.56852019228982220e+00LF, 2.568520308e+00, -1.152510691e-07)), z);
  xnum = fp64_mul(fp64_add(xnum, FP64_CONST(3.60344899949804454e-01LF, 3.603448868e-01, 1.317001974e-08)), z);
  xden = fp64_mul(fp64_add(xden, FP64_CONST(1.87295284992346045e+00LF, 1.872952819e+00, 3.105291668e-08)), z);
  xnum = fp64_mul(fp64_add(xnum, FP64_CONST(1.25781726111229258e-01LF, 1.257817298e-01, -3.706161156e-09)), z);
  xden = fp64_mul(fp64_add(xden, FP64_CONST(5.27905102951428451e-01LF, 5.279051065e-01, -3.593066289e-09)), z);
  xnum = fp64_mul(fp64_add(xnum, FP64_CONST(1.60837851487422752e-02LF, 1.608378440e-02, 7.473254793e-10)), z);
  xden = fp64_mul(fp64_add(xden, FP64_CONST(6.05183413124413191e-02LF, 6.051834300e-02, -1.689162810e-09)), z);
  fp64 res = fp64_div(fp64_mul(z, fp64_add(xnum, FP64_CONST(6.58749161529837823e-04LF, 6.587491371e-04, 2.445608299e-11))),
                      fp64_add(xden, FP64_CONST(2.33520497626869177e-03LF, 2.335204976e-03, 5.891749762e-13)));
  res = fp64_div(fp64_sub(FP64_INV_SQRT_PI, res), y);
  fp64 ysq = fp64_ldexp(fp64_trunc(fp64_ldexp(y, 4)), -4);
  fp64 dl = fp64_mul(fp64_sub(y, ysq), fp64_add(y, ysq));
  res = fp64_mul(fp64_mul(fp64_exp(fp64_neg(fp64_sq(ysq))),
                          fp64_exp(fp64_neg(dl))),
                 res);
  if (!do_erfc) {
    fp64 r = fp64_add(fp64_sub(FP64_HALF, res), FP64_HALF);
    return xneg ? fp64_neg(r) : r;
  }
  return xneg ? fp64_sub(FP64_TWO, res) : res;
}

fp64 fp64_erf(fp64 x) { return fp64_cody_erf_core(x, false); }
fp64 fp64_erfc(fp64 x) { return fp64_cody_erf_core(x, true); }

fp64 fp64_lgamma(fp64 x_in) {
  if (fp64_isnan(x_in)) return x_in;
  if (fp64_le(x_in, FP64_ZERO)) return fp64_pos_inf();
  bool reflect = fp64_lt(x_in, FP64_HALF);
  fp64 x = reflect ? fp64_sub(FP64_ONE, x_in) : x_in;
  fp64 z = fp64_sub(x, FP64_ONE);
  fp64 a = FP64_CONST(9.99999999999809930e-01LF, 1.000000000e+00, -1.900701818e-13);
  a = fp64_add(a, fp64_div(FP64_CONST(6.76520368121885099e+02LF, 6.765203857e+02, -1.762030297e-05), fp64_add(z, FP64_CONST(1.00000000000000000e+00LF, 1.000000000e+00, 0.000000000e+00))));
  a = fp64_add(a, fp64_div(FP64_CONST(-1.25913921672240281e+03LF, -1.259139160e+03, -5.656615394e-05), fp64_add(z, FP64_CONST(2.00000000000000000e+00LF, 2.000000000e+00, 0.000000000e+00))));
  a = fp64_add(a, fp64_div(FP64_CONST(7.71323428777653135e+02LF, 7.713234253e+02, 3.484684385e-06), fp64_add(z, FP64_CONST(3.00000000000000000e+00LF, 3.000000000e+00, 0.000000000e+00))));
  a = fp64_add(a, fp64_div(FP64_CONST(-1.76615029162140587e+02LF, -1.766150360e+02, 6.848601515e-06), fp64_add(z, FP64_CONST(4.00000000000000000e+00LF, 4.000000000e+00, 0.000000000e+00))));
  a = fp64_add(a, fp64_div(FP64_CONST(1.25073432786869052e+01LF, 1.250734329e+01, -1.354942292e-08), fp64_add(z, FP64_CONST(5.00000000000000000e+00LF, 5.000000000e+00, 0.000000000e+00))));
  a = fp64_add(a, fp64_div(FP64_CONST(-1.38571095265720118e-01LF, -1.385710984e-01, 3.181125807e-09), fp64_add(z, FP64_CONST(6.00000000000000000e+00LF, 6.000000000e+00, 0.000000000e+00))));
  a = fp64_add(a, fp64_div(FP64_CONST(9.98436957801957158e-06LF, 9.984369171e-06, 4.065854912e-13), fp64_add(z, FP64_CONST(7.00000000000000000e+00LF, 7.000000000e+00, 0.000000000e+00))));
  a = fp64_add(a, fp64_div(FP64_CONST(1.50563273514931162e-07LF, 1.505632667e-07, 6.771811149e-15), fp64_add(z, FP64_CONST(8.00000000000000000e+00LF, 8.000000000e+00, 0.000000000e+00))));
  fp64 t = fp64_add(z, FP64_CONST(7.50000000000000000e+00LF, 7.500000000e+00, 0.000000000e+00));
  fp64 lg = fp64_add(fp64_sub(fp64_fma(fp64_add(z, FP64_HALF), fp64_log(t),
                                       FP64_CONST(9.18938533204672670e-01LF, 9.189385176e-01, 1.563417662e-08)),
                              t),
                     fp64_log(a));
  if (reflect) {
    return fp64_sub(fp64_log(fp64_div(FP64_PI, fp64_sin(fp64_mul(FP64_PI, x_in)))),
                    lg);
  }
  return lg;
}

fp64 fp64_sign(fp64 x) {
  if (fp64_isnan(x)) return x;
  if (fp64_gt(x, FP64_ZERO)) return FP64_ONE;
  if (fp64_lt(x, FP64_ZERO)) return fp64_neg(FP64_ONE);
  return FP64_ZERO;
}

// ---- Complex double (`fp64_complex`) matching TvbComplex64 in dfungen.py ----
struct fp64_complex {
  fp64 re;
  fp64 im;
};

fp64_complex c_make(fp64 r, fp64 i) { fp64_complex z; z.re = r; z.im = i; return z; }
fp64_complex c_real_only(fp64 r) { return c_make(r, FP64_ZERO); }
fp64_complex c_add(fp64_complex a, fp64_complex b) {
  return c_make(fp64_add(a.re, b.re), fp64_add(a.im, b.im));
}
fp64_complex c_sub(fp64_complex a, fp64_complex b) {
  return c_make(fp64_sub(a.re, b.re), fp64_sub(a.im, b.im));
}
fp64_complex c_neg(fp64_complex a) {
  return c_make(fp64_neg(a.re), fp64_neg(a.im));
}
fp64_complex c_mul(fp64_complex a, fp64_complex b) {
  return c_make(fp64_sub(fp64_mul(a.re, b.re), fp64_mul(a.im, b.im)),
                fp64_add(fp64_mul(a.re, b.im), fp64_mul(a.im, b.re)));
}
fp64_complex c_div(fp64_complex a, fp64_complex b) {
  if (fp64_ge(fp64_abs(b.re), fp64_abs(b.im))) {
    fp64 r = fp64_div(b.im, b.re);
    fp64 d = fp64_fma(b.im, r, b.re);
    return c_make(fp64_div(fp64_fma(a.im, r, a.re), d),
                  fp64_div(fp64_sub(a.im, fp64_mul(a.re, r)), d));
  }
  fp64 r = fp64_div(b.re, b.im);
  fp64 d = fp64_fma(b.re, r, b.im);
  return c_make(fp64_div(fp64_fma(a.re, r, a.im), d),
                fp64_div(fp64_sub(fp64_mul(a.im, r), a.re), d));
}
fp64 c_abs(fp64_complex z) { return fp64_hypot(z.re, z.im); }
fp64 c_arg(fp64_complex z) { return fp64_atan2(z.im, z.re); }
bool c_bool(fp64_complex z) { return fp64_ne(z.re, FP64_ZERO) || fp64_ne(z.im, FP64_ZERO); }

fp64_complex c_sqrt(fp64_complex z) {
  if (fp64_eq(z.im, FP64_ZERO)) {
    if (fp64_ge(z.re, FP64_ZERO)) return c_make(fp64_sqrt(z.re), FP64_ZERO);
    return c_make(FP64_ZERO, fp64_sqrt(fp64_neg(z.re)));
  }
  fp64 r = fp64_hypot(z.re, z.im);
  if (fp64_ge(z.re, FP64_ZERO)) {
    fp64 u = fp64_sqrt(fp64_mul(FP64_HALF, fp64_add(r, z.re)));
    return c_make(u, fp64_div(z.im, fp64_mul(FP64_TWO, u)));
  }
  fp64 v = fp64_sqrt(fp64_mul(FP64_HALF, fp64_sub(r, z.re)));
  if (fp64_lt(z.im, FP64_ZERO)) v = fp64_neg(v);
  return c_make(fp64_div(z.im, fp64_mul(FP64_TWO, v)), v);
}
fp64_complex c_exp(fp64_complex z) {
  fp64 er = fp64_exp(z.re);
  fp64 s, c;
  fp64_sincos(z.im, s, c);
  return c_make(fp64_mul(er, c), fp64_mul(er, s));
}
fp64_complex c_log(fp64_complex z) {
  return c_make(fp64_log(fp64_hypot(z.re, z.im)), fp64_atan2(z.im, z.re));
}
fp64_complex c_log10(fp64_complex z) {
  fp64_complex l = c_log(z);
  return c_make(fp64_mul(l.re, FP64_INV_LN10), fp64_mul(l.im, FP64_INV_LN10));
}
fp64_complex c_pow_real(fp64_complex b, fp64 e) {
  if (fp64_eq(b.re, FP64_ZERO) && fp64_eq(b.im, FP64_ZERO)) {
    if (fp64_eq(e, FP64_ZERO)) return c_make(FP64_ONE, FP64_ZERO);
    if (fp64_gt(e, FP64_ZERO)) return c_make(FP64_ZERO, FP64_ZERO);
    return c_make(fp64_pos_inf(), FP64_ZERO);
  }
  fp64 r = fp64_hypot(b.re, b.im);
  fp64 th = fp64_atan2(b.im, b.re);
  fp64 rn = fp64_pow(r, e);
  fp64 ang = fp64_mul(th, e);
  fp64 s, c;
  fp64_sincos(ang, s, c);
  return c_make(fp64_mul(rn, c), fp64_mul(rn, s));
}
fp64_complex c_pow(fp64_complex b, fp64_complex e) {
  if (fp64_eq(e.im, FP64_ZERO)) return c_pow_real(b, e.re);
  if (fp64_eq(b.re, FP64_ZERO) && fp64_eq(b.im, FP64_ZERO) &&
      fp64_gt(e.re, FP64_ZERO)) {
    return c_make(FP64_ZERO, FP64_ZERO);
  }
  return c_exp(c_mul(e, c_log(b)));
}
fp64_complex c_sin(fp64_complex z) {
  fp64 s, c; fp64_sincos(z.re, s, c);
  return c_make(fp64_mul(s, fp64_cosh(z.im)), fp64_mul(c, fp64_sinh(z.im)));
}
fp64_complex c_cos(fp64_complex z) {
  fp64 s, c; fp64_sincos(z.re, s, c);
  return c_make(fp64_mul(c, fp64_cosh(z.im)), fp64_neg(fp64_mul(s, fp64_sinh(z.im))));
}
fp64_complex c_tan(fp64_complex z) { return c_div(c_sin(z), c_cos(z)); }
fp64_complex c_sinh(fp64_complex z) {
  fp64 s, c; fp64_sincos(z.im, s, c);
  return c_make(fp64_mul(fp64_sinh(z.re), c), fp64_mul(fp64_cosh(z.re), s));
}
fp64_complex c_cosh(fp64_complex z) {
  fp64 s, c; fp64_sincos(z.im, s, c);
  return c_make(fp64_mul(fp64_cosh(z.re), c), fp64_mul(fp64_sinh(z.re), s));
}
fp64_complex c_tanh(fp64_complex z) { return c_div(c_sinh(z), c_cosh(z)); }
fp64_complex c_asin(fp64_complex z) {
  fp64_complex iz = c_make(fp64_neg(z.im), z.re);
  fp64_complex w = c_log(c_add(iz, c_sqrt(c_sub(c_real_only(FP64_ONE), c_mul(z, z)))));
  return c_make(w.im, fp64_neg(w.re));
}
fp64_complex c_acos(fp64_complex z) {
  fp64_complex s = c_asin(z);
  return c_make(fp64_sub(FP64_HALF_PI, s.re), fp64_neg(s.im));
}
fp64_complex c_atan(fp64_complex z) {
  fp64_complex num = c_make(z.re, fp64_add(FP64_ONE, z.im));
  fp64_complex den = c_make(fp64_neg(z.re), fp64_sub(FP64_ONE, z.im));
  fp64_complex l = c_log(c_div(num, den));
  return c_make(fp64_mul(fp64_neg(FP64_HALF), l.im), fp64_mul(FP64_HALF, l.re));
}
fp64_complex c_expm1(fp64_complex z) {
  fp64 s = fp64_sin(fp64_mul(FP64_HALF, z.im));
  fp64 sc, cc; fp64_sincos(z.im, sc, cc);
  fp64 re = fp64_sub(fp64_mul(fp64_expm1(z.re), cc),
                     fp64_mul(FP64_TWO, fp64_sq(s)));
  fp64 im = fp64_mul(fp64_exp(z.re), sc);
  return c_make(re, im);
}
fp64_complex c_log1p(fp64_complex z) {
  fp64 re = (fp64_lt(fp64_abs(z.re), FP64_HALF) && fp64_lt(fp64_abs(z.im), FP64_HALF))
                ? fp64_mul(FP64_HALF,
                           fp64_log1p(fp64_add(fp64_mul(FP64_TWO, z.re),
                                               fp64_add(fp64_sq(z.re), fp64_sq(z.im)))))
                : fp64_log(fp64_hypot(fp64_add(FP64_ONE, z.re), z.im));
  fp64 im = fp64_atan2(z.im, fp64_add(FP64_ONE, z.re));
  return c_make(re, im);
}

#endif  // TVB_SWEEP_FP64_GLSL
