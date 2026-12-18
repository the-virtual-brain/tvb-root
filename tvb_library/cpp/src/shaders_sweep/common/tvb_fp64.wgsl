// Double-float (ds64 = vec2<f32>(hi, lo)) math runtime for TVB WGSL shaders.
// Zero float64/int64 hardware requirements; Dekker-Knuth error terms and
// IEEE-754 NaN/Inf bitcasts are guarded via runtime_zero_u32() so compilers
// neither collapse two_sum/two_prod nor reject constant NaN/Inf bitcasts.

alias fp64 = vec2<f32>;

const FP64_ZERO: fp64 = vec2<f32>(0.0, 0.0);
const FP64_ONE: fp64 = vec2<f32>(1.0, 0.0);
const FP64_HALF: fp64 = vec2<f32>(0.5, 0.0);
const FP64_TWO: fp64 = vec2<f32>(2.0, 0.0);

// ---- Pre-split 53-bit mathematical constants ----
const FP64_PI: fp64          = vec2<f32>(3.141592741e+00, -8.742277657e-08);
const FP64_TWO_PI: fp64      = vec2<f32>(6.283185482e+00, -1.748455531e-07);
const FP64_HALF_PI: fp64     = vec2<f32>(1.570796371e+00, -4.371138829e-08);
const FP64_QUARTER_PI: fp64  = vec2<f32>(7.853981853e-01, -2.185569414e-08);
const FP64_HALF_PI_0: fp64   = vec2<f32>(1.570796371e+00, -4.377216101e-08);
const FP64_HALF_PI_1: fp64   = vec2<f32>(6.077094383e-11, 0.000000000e+00);
const FP64_INV_PI: fp64      = vec2<f32>(3.183098733e-01, 1.284127649e-08);
const FP64_TWO_OVER_PI: fp64 = vec2<f32>(6.366197467e-01, 2.568255297e-08);
const FP64_INV_SQRT_PI: fp64 = vec2<f32>(5.641896129e-01, -2.931769139e-08);
const FP64_LN2: fp64         = vec2<f32>(6.931471825e-01, -1.904654212e-09);
const FP64_LN2_HI: fp64      = vec2<f32>(6.931471825e-01, -1.906300895e-09);
const FP64_LN2_LO: fp64      = vec2<f32>(1.646571768e-12, 0.000000000e+00);
const FP64_INV_LN2: fp64     = vec2<f32>(1.442695022e+00, 1.925963034e-08);
const FP64_LN10: fp64        = vec2<f32>(2.302585125e+00, -3.197543563e-08);
const FP64_INV_LN10: fp64    = vec2<f32>(4.342944920e-01, -1.010304995e-08);
const FP64_SQRT2: fp64       = vec2<f32>(1.414213538e+00, 2.420323497e-08);
const FP64_SQRT_HALF: fp64   = vec2<f32>(7.071067691e-01, 1.210161749e-08);
const FP64_E: fp64           = vec2<f32>(2.718281746e+00, 8.254840367e-08);
const FP64_SIG_SCALE: fp64   = vec2<f32>(1.813799381e+00, -1.702188612e-08);

// ---- IEEE-754 float32 NaN/Inf/sign helpers (bitcast-based; no core isnan/isinf in WGSL) ----
fn f32_signbit(x: f32) -> bool {
  return (bitcast<u32>(x) >> 31u) != 0u;
}

fn f32_isnan(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

fn f32_isinf(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7FFFFFFFu) == 0x7F800000u;
}

fn f32_isfinite(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7F800000u) != 0x7F800000u;
}

fn f32_nan() -> f32 {
  return bitcast<f32>(0x7FC00000u | runtime_zero_u32());
}

fn f32_pos_inf() -> f32 {
  return bitcast<f32>(0x7F800000u | runtime_zero_u32());
}

fn f32_neg_inf() -> f32 {
  return bitcast<f32>(0xFF800000u | runtime_zero_u32());
}

fn f32_clamp_lo_nan_safe(v: f32, lo: f32) -> f32 {
  if (f32_isnan(v)) {
    return v;
  }
  return select(v, lo, v < lo);
}

fn f32_clamp_hi_nan_safe(v: f32, hi: f32) -> f32 {
  if (f32_isnan(v)) {
    return v;
  }
  return select(v, hi, v > hi);
}

// ---- ds64 core primitives ----
fn fp64_nan() -> fp64 {
  return vec2<f32>(f32_nan(), 0.0);
}

fn fp64_pos_inf() -> fp64 {
  return vec2<f32>(f32_pos_inf(), 0.0);
}

fn fp64_from_float(x: f32) -> fp64 {
  return vec2<f32>(x, 0.0);
}

fn fp64_to_float(x: fp64) -> f32 {
  return x.x + x.y;
}

fn ds64_quick_two_sum(a: f32, b: f32) -> vec2<f32> {
  let z: f32 = bitcast<f32>(runtime_zero_u32());
  let s: f32 = (a + b) + z;
  let e: f32 = b - ((s - a) + z);
  return vec2<f32>(s, e);
}

fn ds64_two_sum(a: f32, b: f32) -> vec2<f32> {
  let z: f32 = bitcast<f32>(runtime_zero_u32());
  let s: f32 = (a + b) + z;
  let bb: f32 = (s - a) + z;
  let e: f32 = (a - ((s - bb) + z)) + (b - bb);
  return vec2<f32>(s, e);
}

fn ds64_two_prod(a: f32, b: f32) -> vec2<f32> {
  let z: f32 = bitcast<f32>(runtime_zero_u32());
  let p: f32 = (a * b) + z;
  let ok: bool = f32_isfinite(a) & f32_isfinite(b) & f32_isfinite(p);
  let ac: f32 = select(0.0, a, ok);
  let bc: f32 = select(0.0, b, ok);
  let scale_a: bool = abs(ac) > 1.0e34;
  let scale_b: bool = abs(bc) > 1.0e34;
  let a_s: f32 = select(ac, ac * 5.9604644775390625e-8, scale_a);
  let b_s: f32 = select(bc, bc * 5.9604644775390625e-8, scale_b);
  let inv_s: f32 = select(1.0, 16777216.0, scale_a) * select(1.0, 16777216.0, scale_b);
  let p_s: f32 = (a_s * b_s) + z;
  let ca: f32 = (4097.0 * a_s) + z;
  let a_hi: f32 = (ca - ((ca - a_s) + z)) + z;
  let a_lo: f32 = a_s - a_hi;
  let cb: f32 = (4097.0 * b_s) + z;
  let b_hi: f32 = (cb - ((cb - b_s) + z)) + z;
  let b_lo: f32 = b_s - b_hi;
  let e_s: f32 = (((((a_hi * b_hi) + z) - p_s) + (a_hi * b_lo)) + (a_lo * b_hi)) + (a_lo * b_lo);
  let e: f32 = select(0.0, e_s * inv_s, ok);
  return vec2<f32>(p, e);
}

fn fp64_from_int(i: i32) -> fp64 {
  let hi_i: i32 = i & (~0xFF);
  let lo_i: i32 = i - hi_i;
  return ds64_quick_two_sum(f32(hi_i), f32(lo_i));
}

fn fp64_isnan(a: fp64) -> bool {
  return f32_isnan(a.x) | f32_isnan(a.y);
}

fn fp64_isinf(a: fp64) -> bool {
  return f32_isinf(a.x) | f32_isinf(a.y);
}

fn fp64_isfinite(a: fp64) -> bool {
  return f32_isfinite(a.x) & f32_isfinite(a.y);
}

fn fp64_signbit(a: fp64) -> bool {
  return (bitcast<u32>(a.x) >> 31u) != 0u;
}

fn fp64_neg(a: fp64) -> fp64 {
  return vec2<f32>(-a.x, -a.y);
}

fn fp64_abs(a: fp64) -> fp64 {
  if (a.x == 0.0) {
    return FP64_ZERO;
  }
  return select(a, vec2<f32>(-a.x, -a.y), a.x < 0.0);
}

fn f32_ldexp_safe(x: f32, exp_in: i32) -> f32 {
  if (x == 0.0 || exp_in < -175) {
    return 0.0;
  }
  if (exp_in < -126) {
    return ldexp(ldexp(x, -126), exp_in + 126);
  }
  if (exp_in > 127) {
    return ldexp(ldexp(x, 127), min(exp_in - 127, 127));
  }
  return ldexp(x, exp_in);
}

fn ds64_raw_add(a: fp64, b: fp64) -> fp64 {
  var s: vec2<f32> = ds64_two_sum(a.x, b.x);
  let t: vec2<f32> = ds64_two_sum(a.y, b.y);
  s.y += t.x;
  let s2: vec2<f32> = ds64_quick_two_sum(s.x, s.y);
  return ds64_quick_two_sum(s2.x, s2.y + t.y);
}

fn ds64_raw_mul(a: fp64, b: fp64) -> fp64 {
  var p: vec2<f32> = ds64_two_prod(a.x, b.x);
  p.y += a.x * b.y + a.y * b.x;
  return ds64_quick_two_sum(p.x, p.y);
}

fn fp64_add(a: fp64, b: fp64) -> fp64 {
  let norm: fp64 = ds64_raw_add(a, b);
  let in_inf: bool = f32_isinf(a.x) | f32_isinf(b.x);
  let inf_res: fp64 = select(vec2<f32>(norm.x, 0.0), vec2<f32>(a.x + b.x, 0.0), in_inf);
  let r1: fp64 = select(norm, inf_res, in_inf | f32_isinf(norm.x));
  return select(r1, fp64_nan(), fp64_isnan(a) | fp64_isnan(b));
}

fn fp64_sub(a: fp64, b: fp64) -> fp64 {
  return fp64_add(a, vec2<f32>(-b.x, -b.y));
}

fn fp64_mul(a: fp64, b: fp64) -> fp64 {
  let norm: fp64 = ds64_raw_mul(a, b);
  let ab: f32 = a.x * b.x;
  let in_spec: bool = f32_isinf(a.x) | f32_isinf(b.x) | (a.x == 0.0) | (b.x == 0.0) | f32_isinf(ab);
  let spec_res: fp64 = select(vec2<f32>(norm.x, 0.0), vec2<f32>(ab, 0.0), in_spec);
  let r1: fp64 = select(norm, spec_res, in_spec | f32_isinf(norm.x));
  return select(r1, fp64_nan(), fp64_isnan(a) | fp64_isnan(b));
}

fn fp64_div(a: fp64, b: fp64) -> fp64 {
  let nan_in: bool = fp64_isnan(a) | fp64_isnan(b);
  let q1_raw: f32 = a.x / b.x;
  let in_spec: bool = (b.x == 0.0) | f32_isinf(a.x) | f32_isinf(b.x) | f32_isinf(q1_raw);
  let bad: bool = nan_in | in_spec;
  let safe_a: fp64 = select(a, FP64_ONE, bad);
  let safe_b: fp64 = select(b, FP64_ONE, bad);
  let q1: f32 = safe_a.x / safe_b.x;
  var p1: vec2<f32> = ds64_two_prod(q1, safe_b.x);
  p1.y += q1 * safe_b.y;
  var r: fp64 = ds64_raw_add(safe_a, vec2<f32>(-p1.x, -p1.y));
  let q2: f32 = r.x / safe_b.x;
  var p2: vec2<f32> = ds64_two_prod(q2, safe_b.x);
  p2.y += q2 * safe_b.y;
  r = ds64_raw_add(r, vec2<f32>(-p2.x, -p2.y));
  let q3: f32 = r.x / safe_b.x;
  let out_v: vec2<f32> = ds64_quick_two_sum(q1, q2);
  let norm: fp64 = ds64_raw_add(out_v, vec2<f32>(q3, 0.0));
  let spec_res: fp64 = select(vec2<f32>(norm.x, 0.0), vec2<f32>(q1_raw, 0.0), in_spec);
  let r1: fp64 = select(norm, spec_res, in_spec | f32_isinf(norm.x));
  return select(r1, fp64_nan(), nan_in);
}

fn fp64_fma(a: fp64, b: fp64, c: fp64) -> fp64 {
  let nan_in: bool = fp64_isnan(a) | fp64_isnan(b) | fp64_isnan(c);
  let p_raw: fp64 = ds64_raw_mul(a, b);
  let ab: f32 = a.x * b.x;
  let mul_spec: bool = f32_isinf(a.x) | f32_isinf(b.x) | (a.x == 0.0) | (b.x == 0.0) | f32_isinf(ab);
  let mul_res: fp64 = select(vec2<f32>(p_raw.x, 0.0), vec2<f32>(ab, 0.0), mul_spec);
  let p: fp64 = select(p_raw, mul_res, mul_spec | f32_isinf(p_raw.x));
  let norm: fp64 = ds64_raw_add(p, c);
  let in_inf: bool = f32_isinf(p.x) | f32_isinf(c.x);
  let add_res: fp64 = select(vec2<f32>(norm.x, 0.0), vec2<f32>(p.x + c.x, 0.0), in_inf);
  let r1: fp64 = select(norm, add_res, in_inf | f32_isinf(norm.x));
  return select(r1, fp64_nan(), nan_in | fp64_isnan(p));
}

fn fp64_sq(a: fp64) -> fp64 {
  return fp64_mul(a, a);
}

fn fp64_sqrt(a: fp64) -> fp64 {
  let nan_in: bool = fp64_isnan(a) | (a.x < 0.0);
  let zero_in: bool = a.x == 0.0;
  let inf_in: bool = f32_isinf(a.x);
  let bad: bool = nan_in | zero_in | inf_in;
  let safe_a: fp64 = select(a, FP64_ONE, bad);
  let x0: f32 = 1.0 / sqrt(safe_a.x);
  let r0: f32 = safe_a.x * x0;
  let p0: vec2<f32> = ds64_two_prod(r0, r0);
  let r2: fp64 = ds64_raw_add(safe_a, vec2<f32>(-p0.x, -p0.y));
  let norm: fp64 = ds64_quick_two_sum(r0, 0.5 * r2.x * x0);
  let r_inf: fp64 = select(norm, a, inf_in);
  let r_zero: fp64 = select(r_inf, vec2<f32>(sqrt(a.x), 0.0), zero_in);
  return select(r_zero, fp64_nan(), nan_in);
}

fn fp64_lt(a: fp64, b: fp64) -> bool {
  return (!(fp64_isnan(a) | fp64_isnan(b))) & ((a.x < b.x) | ((a.x == b.x) & (a.y < b.y)));
}

fn fp64_le(a: fp64, b: fp64) -> bool {
  return (!(fp64_isnan(a) | fp64_isnan(b))) & ((a.x < b.x) | ((a.x == b.x) & (a.y <= b.y)));
}

fn fp64_gt(a: fp64, b: fp64) -> bool {
  return fp64_lt(b, a);
}

fn fp64_ge(a: fp64, b: fp64) -> bool {
  return fp64_le(b, a);
}

fn fp64_eq(a: fp64, b: fp64) -> bool {
  return (!(fp64_isnan(a) | fp64_isnan(b))) & (a.x == b.x) & (a.y == b.y);
}

fn fp64_ne(a: fp64, b: fp64) -> bool {
  return fp64_isnan(a) | fp64_isnan(b) | (a.x != b.x) | (a.y != b.y);
}

fn fp64_floor(a: fp64) -> fp64 {
  if (!fp64_isfinite(a)) {
    return a;
  }
  let fh: f32 = floor(a.x);
  if (fh != a.x) {
    return vec2<f32>(fh, 0.0);
  }
  return ds64_quick_two_sum(fh, floor(a.y));
}

fn fp64_ceil(a: fp64) -> fp64 {
  if (!fp64_isfinite(a)) {
    return a;
  }
  let ch: f32 = ceil(a.x);
  if (ch != a.x) {
    return vec2<f32>(ch, 0.0);
  }
  return ds64_quick_two_sum(ch, ceil(a.y));
}

fn fp64_trunc(a: fp64) -> fp64 {
  if (a.x >= 0.0) {
    return fp64_floor(a);
  }
  return fp64_ceil(a);
}

fn fp64_roundeven(a: fp64) -> fp64 {
  if (!fp64_isfinite(a)) {
    return a;
  }
  let rh: f32 = round(a.x);
  if (abs(rh - a.x) == 0.5 && a.y != 0.0) {
    return vec2<f32>(select(floor(a.x), floor(a.x + 1.0), a.y > 0.0), 0.0);
  }
  if (rh == a.x) {
    return ds64_quick_two_sum(rh, round(a.y));
  }
  return vec2<f32>(rh, 0.0);
}

fn fp64_ldexp(a: fp64, e: i32) -> fp64 {
  let e1: i32 = clamp(e, -126, 127);
  let e2: i32 = clamp(e - e1, -126, 127);
  let e3: i32 = clamp(e - e1 - e2, -126, 127);
  let hi: f32 = ldexp(ldexp(ldexp(a.x, e1), e2), e3);
  let lo: f32 = ldexp(ldexp(ldexp(a.y, e1), e2), e3);
  let ok: bool = f32_isfinite(hi) && f32_isfinite(lo);
  return vec2<f32>(hi, select(0.0, lo, ok));
}

fn fp64_frexp(a: fp64, e_out: ptr<function, i32>) -> fp64 {
  if (!fp64_isfinite(a) || a.x == 0.0) {
    *e_out = 0;
    return a;
  }
  let fr = frexp(a.x);
  var e0: i32 = fr.exp;
  let mhi: f32 = fr.fract;
  let s1: i32 = clamp(-e0, -126, 127);
  let mlo: f32 = ldexp(ldexp(a.y, s1), (-e0) - s1);
  var m: vec2<f32> = ds64_quick_two_sum(mhi, mlo);
  let am: fp64 = fp64_abs(m);
  if (fp64_ge(am, FP64_ONE)) {
    m *= 0.5;
    e0 += 1;
  } else if (fp64_ne(m, FP64_ZERO) && fp64_lt(am, FP64_HALF)) {
    m *= 2.0;
    e0 -= 1;
  }
  *e_out = e0;
  return m;
}

fn f64_bits_to_fp64(b: vec2<u32>) -> fp64 {
  let lo_w: u32 = b.x;
  let hi_w: u32 = b.y;
  let sbit: u32 = hi_w >> 31u;
  let exp64: i32 = i32((hi_w >> 20u) & 0x7FFu);
  let fhi: u32 = hi_w & 0xFFFFFu;
  if (exp64 == 0x7FF) {
    if ((fhi | lo_w) != 0u) {
      return fp64_nan();
    }
    return select(fp64_pos_inf(), fp64_neg(fp64_pos_inf()), sbit != 0u);
  }
  if (exp64 == 0 && fhi == 0u && lo_w == 0u) {
    return vec2<f32>(bitcast<f32>(sbit << 31u), 0.0);
  }
  let e_unb: i32 = select(exp64 - 1023, -1022, exp64 == 0);
  if (e_unb > 127) {
    return select(fp64_pos_inf(), fp64_neg(fp64_pos_inf()), sbit != 0u);
  }
  if (e_unb < -149) {
    return vec2<f32>(bitcast<f32>(sbit << 31u), 0.0);
  }
  let top21: u32 = select(1u << 20u, 0u, exp64 == 0) | fhi;
  let c2: u32 = top21 >> 3u;
  let c1: u32 = ((top21 & 7u) << 15u) | (lo_w >> 17u);
  let c0: u32 = lo_w & 0x1FFFFu;
  let acc: fp64 = fp64_add(
    vec2<f32>(f32_ldexp_safe(f32(c2), e_unb - 17), 0.0),
    fp64_add(
      vec2<f32>(f32_ldexp_safe(f32(c1), e_unb - 35), 0.0),
      vec2<f32>(f32_ldexp_safe(f32(c0), e_unb - 52), 0.0)
    )
  );
  return select(acc, fp64_neg(acc), sbit != 0u);
}

fn fp64_to_f64_bits(a_in: fp64) -> vec2<u32> {
  if (fp64_isnan(a_in)) {
    return vec2<u32>(0u, 0x7FF80000u);
  }
  if (fp64_isinf(a_in)) {
    let sb: u32 = select(0u, 0x80000000u, a_in.x < 0.0);
    return vec2<u32>(0u, 0x7FF00000u | sb);
  }
  let a: fp64 = ds64_two_sum(a_in.x, a_in.y);
  if (a.x == 0.0 && a.y == 0.0) {
    let sb: u32 = bitcast<u32>(a_in.x) & 0x80000000u;
    return vec2<u32>(0u, sb);
  }
  let sb: u32 = select(0u, 1u, a.x < 0.0);
  let p: fp64 = select(a, vec2<f32>(-a.x, -a.y), sb != 0u);
  var e: i32 = 0;
  var m: fp64 = fp64_frexp(p, &e);
  m *= 2.0;
  e -= 1;
  if (fp64_ge(m, FP64_TWO)) {
    m *= 0.5;
    e += 1;
  } else if (fp64_lt(m, FP64_ONE)) {
    m *= 2.0;
    e -= 1;
  }
  var frac: fp64 = fp64_sub(m, vec2<f32>(1.0, 0.0));
  if (fp64_lt(frac, FP64_ZERO)) {
    frac = FP64_ZERO;
  }
  let s20: fp64 = vec2<f32>(ldexp(frac.x, 20), ldexp(frac.y, 20));
  let q20_f: f32 = floor(clamp(fp64_floor(s20).x, 0.0, 1048575.0));
  var frac_hi: u32 = u32(q20_f);
  let rem: fp64 = fp64_sub(frac, vec2<f32>(ldexp(q20_f, -20), 0.0));
  let rem36: fp64 = vec2<f32>(ldexp(rem.x, 36), ldexp(rem.y, 36));
  let q16_hi_f: f32 = floor(fp64_floor(rem36).x);
  let rem2: fp64 = fp64_sub(rem, vec2<f32>(ldexp(q16_hi_f, -36), 0.0));
  let rem52: fp64 = vec2<f32>(ldexp(rem2.x, 52), ldexp(rem2.y, 52));
  let q16_lo_i: i32 = i32(fp64_roundeven(rem52).x);
  var lo_hi: i32 = i32(q16_hi_f) + (q16_lo_i >> 16u);
  let lo_lo: u32 = u32(q16_lo_i) & 0xFFFFu;
  if (lo_hi < 0) {
    lo_hi += 65536;
    if (frac_hi > 0u) {
      frac_hi -= 1u;
    } else {
      frac_hi = 0xFFFFFu;
      e -= 1;
    }
  }
  if (lo_hi >= 65536) {
    lo_hi -= 65536;
    frac_hi += 1u;
    if (frac_hi > 0xFFFFFu) {
      frac_hi = 0u;
      e += 1;
    }
  }
  let frac_lo: u32 = ((u32(lo_hi) & 0xFFFFu) << 16u) | lo_lo;
  let exp64: i32 = e + 1023;
  if (exp64 >= 2047) {
    return vec2<u32>(0u, 0x7FF00000u | (sb << 31u));
  }
  if (exp64 <= 0) {
    return vec2<u32>(0u, sb << 31u);
  }
  return vec2<u32>(frac_lo, (sb << 31u) | (u32(exp64) << 20u) | frac_hi);
}

// ---- Polymorphic helpers built atop fp64 primitives ----
fn fp64_fmin_nan_safe(a: fp64, b: fp64) -> fp64 {
  if (fp64_isnan(a) || fp64_isnan(b)) {
    return fp64_nan();
  }
  return select(b, a, fp64_lt(a, b));
}

fn fp64_fmax_nan_safe(a: fp64, b: fp64) -> fp64 {
  if (fp64_isnan(a) || fp64_isnan(b)) {
    return fp64_nan();
  }
  return select(b, a, fp64_gt(a, b));
}

fn fp64_fmod(a: fp64, b: fp64) -> fp64 {
  if (fp64_isnan(a) || fp64_isnan(b) || fp64_eq(b, FP64_ZERO) || fp64_isinf(a)) {
    return fp64_nan();
  }
  if (fp64_isinf(b)) {
    return a;
  }
  let q: fp64 = fp64_trunc(fp64_div(a, b));
  return fp64_sub(a, fp64_mul(q, b));
}

fn fp64_exp(x: fp64) -> fp64 {
  if (fp64_isnan(x)) {
    return x;
  }
  if (fp64_gt(x, vec2<f32>(8.872283173e+01, -1.728534698e-06))) {
    return fp64_pos_inf();
  }
  if (fp64_lt(x, vec2<f32>(-1.039720840e+02, 4.045410156e-06))) {
    return FP64_ZERO;
  }
  let kf: fp64 = fp64_roundeven(fp64_mul(x, FP64_INV_LN2));
  let k: i32 = i32(fp64_to_float(kf));
  let r: fp64 = fp64_sub(fp64_sub(x, fp64_mul(kf, FP64_LN2_HI)), fp64_mul(kf, FP64_LN2_LO));
  var p: fp64 = vec2<f32>(2.505210794e-08, 4.417623045e-16);
  p = fp64_fma(p, r, vec2<f32>(2.755731998e-07, -7.575112209e-15));
  p = fp64_fma(p, r, vec2<f32>(2.755731884e-06, 3.793571224e-14));
  p = fp64_fma(p, r, vec2<f32>(2.480158764e-05, -3.406996094e-13));
  p = fp64_fma(p, r, vec2<f32>(1.984127011e-04, -2.725596875e-12));
  p = fp64_fma(p, r, vec2<f32>(1.388888923e-03, -3.363109444e-11));
  p = fp64_fma(p, r, vec2<f32>(8.333333768e-03, -4.346172033e-10));
  p = fp64_fma(p, r, vec2<f32>(4.166666791e-02, -1.241763470e-09));
  p = fp64_fma(p, r, vec2<f32>(1.666666716e-01, -4.967053879e-09));
  p = fp64_fma(p, r, FP64_HALF);
  p = fp64_fma(p, r, FP64_ONE);
  p = fp64_fma(p, r, FP64_ONE);
  return fp64_ldexp(p, k);
}

fn fp64_expm1(x: fp64) -> fp64 {
  if (fp64_isnan(x)) {
    return x;
  }
  if (fp64_gt(fp64_abs(x), vec2<f32>(2.500000000e-01, 0.0))) {
    return fp64_sub(fp64_exp(x), FP64_ONE);
  }
  var p: fp64 = vec2<f32>(2.087675588e-09, 1.108283981e-16);
  p = fp64_fma(p, x, vec2<f32>(2.505210794e-08, 4.417623045e-16));
  p = fp64_fma(p, x, vec2<f32>(2.755731998e-07, -7.575112209e-15));
  p = fp64_fma(p, x, vec2<f32>(2.755731884e-06, 3.793571224e-14));
  p = fp64_fma(p, x, vec2<f32>(2.480158764e-05, -3.406996094e-13));
  p = fp64_fma(p, x, vec2<f32>(1.984127011e-04, -2.725596875e-12));
  p = fp64_fma(p, x, vec2<f32>(1.388888923e-03, -3.363109444e-11));
  p = fp64_fma(p, x, vec2<f32>(8.333333768e-03, -4.346172033e-10));
  p = fp64_fma(p, x, vec2<f32>(4.166666791e-02, -1.241763470e-09));
  p = fp64_fma(p, x, vec2<f32>(1.666666716e-01, -4.967053879e-09));
  p = fp64_fma(p, x, FP64_HALF);
  p = fp64_fma(p, x, FP64_ONE);
  return fp64_mul(p, x);
}

fn fp64_log(x: fp64) -> fp64 {
  if (fp64_isnan(x) || fp64_lt(x, FP64_ZERO)) {
    return fp64_nan();
  }
  if (fp64_eq(x, FP64_ZERO)) {
    return fp64_neg(fp64_pos_inf());
  }
  if (fp64_isinf(x)) {
    return fp64_pos_inf();
  }
  var e: i32 = 0;
  var m: fp64 = fp64_frexp(x, &e);
  if (fp64_lt(m, FP64_SQRT_HALF)) {
    m = fp64_mul(m, FP64_TWO);
    e -= 1;
  }
  let u: fp64 = fp64_div(fp64_sub(m, FP64_ONE), fp64_add(m, FP64_ONE));
  let u2: fp64 = fp64_sq(u);
  var poly: fp64 = vec2<f32>(5.263157934e-02, -3.921358238e-10);
  poly = fp64_fma(poly, u2, vec2<f32>(5.882352963e-02, -2.191347243e-10));
  poly = fp64_fma(poly, u2, vec2<f32>(6.666667014e-02, -3.476937627e-09));
  poly = fp64_fma(poly, u2, vec2<f32>(7.692307979e-02, -2.865607973e-09));
  poly = fp64_fma(poly, u2, vec2<f32>(9.090909362e-02, -2.709302116e-09));
  poly = fp64_fma(poly, u2, vec2<f32>(1.111111119e-01, -8.278422947e-10));
  poly = fp64_fma(poly, u2, vec2<f32>(1.428571492e-01, -6.386212004e-09));
  poly = fp64_fma(poly, u2, vec2<f32>(2.000000030e-01, -2.980232283e-09));
  poly = fp64_fma(poly, u2, vec2<f32>(3.333333433e-01, -9.934107759e-09));
  poly = fp64_fma(poly, u2, FP64_ONE);
  let ln_m: fp64 = fp64_mul(FP64_TWO, fp64_mul(u, poly));
  let ef: fp64 = fp64_from_int(e);
  return fp64_add(fp64_add(fp64_mul(ef, FP64_LN2_HI), ln_m), fp64_mul(ef, FP64_LN2_LO));
}

fn fp64_log1p(x: fp64) -> fp64 {
  if (fp64_isnan(x)) {
    return x;
  }
  if (fp64_gt(fp64_abs(x), vec2<f32>(2.500000000e-01, 0.0))) {
    return fp64_log(fp64_add(FP64_ONE, x));
  }
  let u: fp64 = fp64_div(x, fp64_add(FP64_TWO, x));
  let u2: fp64 = fp64_sq(u);
  var poly: fp64 = vec2<f32>(5.882352963e-02, -2.191347243e-10);
  poly = fp64_fma(poly, u2, vec2<f32>(6.666667014e-02, -3.476937627e-09));
  poly = fp64_fma(poly, u2, vec2<f32>(7.692307979e-02, -2.865607973e-09));
  poly = fp64_fma(poly, u2, vec2<f32>(9.090909362e-02, -2.709302116e-09));
  poly = fp64_fma(poly, u2, vec2<f32>(1.111111119e-01, -8.278422947e-10));
  poly = fp64_fma(poly, u2, vec2<f32>(1.428571492e-01, -6.386212004e-09));
  poly = fp64_fma(poly, u2, vec2<f32>(2.000000030e-01, -2.980232283e-09));
  poly = fp64_fma(poly, u2, vec2<f32>(3.333333433e-01, -9.934107759e-09));
  poly = fp64_fma(poly, u2, FP64_ONE);
  return fp64_mul(FP64_TWO, fp64_mul(u, poly));
}

fn fp64_log10(x: fp64) -> fp64 {
  return fp64_mul(fp64_log(x), FP64_INV_LN10);
}

fn fp64_sin_poly(x: fp64) -> fp64 {
  let x2: fp64 = fp64_sq(x);
  var p: fp64 = vec2<f32>(1.605904437e-10, -5.352526512e-18);
  p = fp64_fma(p, x2, vec2<f32>(-2.505210794e-08, -4.417623045e-16));
  p = fp64_fma(p, x2, vec2<f32>(2.755731884e-06, 3.793571224e-14));
  p = fp64_fma(p, x2, vec2<f32>(-1.984127011e-04, 2.725596875e-12));
  p = fp64_fma(p, x2, vec2<f32>(8.333333768e-03, -4.346172033e-10));
  p = fp64_fma(p, x2, vec2<f32>(-1.666666716e-01, 4.967053879e-09));
  return fp64_add(x, fp64_mul(x, fp64_mul(x2, p)));
}

fn fp64_cos_poly(x: fp64) -> fp64 {
  let x2: fp64 = fp64_sq(x);
  var p: fp64 = vec2<f32>(2.087675588e-09, 1.108283981e-16);
  p = fp64_fma(p, x2, vec2<f32>(-2.755731998e-07, 7.575112209e-15));
  p = fp64_fma(p, x2, vec2<f32>(2.480158764e-05, -3.406996094e-13));
  p = fp64_fma(p, x2, vec2<f32>(-1.388888923e-03, 3.363109444e-11));
  p = fp64_fma(p, x2, vec2<f32>(4.166666791e-02, -1.241763470e-09));
  p = fp64_fma(p, x2, vec2<f32>(-5.000000000e-01, 0.0));
  return fp64_fma(p, x2, FP64_ONE);
}

fn fp64_sincos(x: fp64, s_out: ptr<function, fp64>, c_out: ptr<function, fp64>) {
  if (!fp64_isfinite(x)) {
    *s_out = fp64_nan();
    *c_out = fp64_nan();
    return;
  }
  let kf: fp64 = fp64_roundeven(fp64_mul(x, FP64_TWO_OVER_PI));
  let q4: fp64 = fp64_floor(vec2<f32>(kf.x * 0.25, kf.y * 0.25));
  let km4: fp64 = fp64_sub(kf, vec2<f32>(q4.x * 4.0, q4.y * 4.0));
  let k: i32 = i32(round(km4.x + km4.y)) & 3;
  let r: fp64 = fp64_sub(fp64_sub(x, fp64_mul(kf, FP64_HALF_PI_0)), fp64_mul(kf, FP64_HALF_PI_1));
  let sp: fp64 = fp64_sin_poly(r);
  let cp: fp64 = fp64_cos_poly(r);
  if (k == 0) {
    *s_out = sp;
    *c_out = cp;
  } else if (k == 1) {
    *s_out = cp;
    *c_out = fp64_neg(sp);
  } else if (k == 2) {
    *s_out = fp64_neg(sp);
    *c_out = fp64_neg(cp);
  } else {
    *s_out = fp64_neg(cp);
    *c_out = sp;
  }
}

fn fp64_sin(x: fp64) -> fp64 {
  var s: fp64;
  var c: fp64;
  fp64_sincos(x, &s, &c);
  return s;
}

fn fp64_cos(x: fp64) -> fp64 {
  var s: fp64;
  var c: fp64;
  fp64_sincos(x, &s, &c);
  return c;
}

fn fp64_tan(x: fp64) -> fp64 {
  var s: fp64;
  var c: fp64;
  fp64_sincos(x, &s, &c);
  return fp64_div(s, c);
}

fn fp64_sinh(x: fp64) -> fp64 {
  if (fp64_isnan(x)) {
    return x;
  }
  let ax: fp64 = fp64_abs(x);
  if (fp64_lt(ax, vec2<f32>(1.0, 0.0))) {
    let ep: fp64 = fp64_expm1(x);
    let em: fp64 = fp64_expm1(fp64_neg(x));
    return fp64_mul(FP64_HALF, fp64_sub(ep, em));
  }
  let ep: fp64 = fp64_exp(ax);
  let val: fp64 = fp64_mul(FP64_HALF, fp64_sub(ep, fp64_div(FP64_ONE, ep)));
  return select(val, fp64_neg(val), fp64_signbit(x));
}

fn fp64_cosh(x: fp64) -> fp64 {
  if (fp64_isnan(x)) {
    return x;
  }
  let ep: fp64 = fp64_exp(fp64_abs(x));
  return fp64_mul(FP64_HALF, fp64_add(ep, fp64_div(FP64_ONE, ep)));
}

fn fp64_tanh(x: fp64) -> fp64 {
  if (fp64_isnan(x)) {
    return x;
  }
  let ax: fp64 = fp64_abs(x);
  if (fp64_ge(ax, vec2<f32>(20.0, 0.0))) {
    return select(FP64_ONE, fp64_neg(FP64_ONE), fp64_signbit(x));
  }
  let e2m1: fp64 = fp64_expm1(fp64_mul(FP64_TWO, ax));
  let t: fp64 = fp64_div(e2m1, fp64_add(e2m1, FP64_TWO));
  return select(t, fp64_neg(t), fp64_signbit(x));
}

fn fp64_atan(x: fp64) -> fp64 {
  if (fp64_isnan(x)) {
    return x;
  }
  let neg: bool = fp64_signbit(x);
  let ax: fp64 = fp64_abs(x);
  if (fp64_isinf(ax)) {
    return select(FP64_HALF_PI, fp64_neg(FP64_HALF_PI), neg);
  }
  var region: i32 = 0;
  var t: fp64 = ax;
  if (fp64_gt(ax, vec2<f32>(2.414213657e+00, -9.500605813e-08))) {
    t = fp64_div(FP64_ONE, ax);
    region = 2;
  } else if (fp64_gt(ax, vec2<f32>(4.142135680e-01, -5.599088304e-09))) {
    t = fp64_div(fp64_sub(ax, FP64_ONE), fp64_add(ax, FP64_ONE));
    region = 1;
  }
  let t2: fp64 = fp64_sq(t);
  var p: fp64 = vec2<f32>(-4.347826168e-02, 8.098457460e-10);
  p = fp64_fma(p, t2, vec2<f32>(4.761904851e-02, -8.869738832e-10));
  p = fp64_fma(p, t2, vec2<f32>(-5.263157934e-02, 3.921358238e-10));
  p = fp64_fma(p, t2, vec2<f32>(5.882352963e-02, -2.191347243e-10));
  p = fp64_fma(p, t2, vec2<f32>(-6.666667014e-02, 3.476937627e-09));
  p = fp64_fma(p, t2, vec2<f32>(7.692307979e-02, -2.865607973e-09));
  p = fp64_fma(p, t2, vec2<f32>(-9.090909362e-02, 2.709302116e-09));
  p = fp64_fma(p, t2, vec2<f32>(1.111111119e-01, -8.278422947e-10));
  p = fp64_fma(p, t2, vec2<f32>(-1.428571492e-01, 6.386212004e-09));
  p = fp64_fma(p, t2, vec2<f32>(2.000000030e-01, -2.980232283e-09));
  p = fp64_fma(p, t2, vec2<f32>(-3.333333433e-01, 9.934107759e-09));
  var res: fp64 = fp64_add(t, fp64_mul(t, fp64_mul(t2, p)));
  if (region == 1) {
    res = fp64_add(FP64_QUARTER_PI, res);
  } else if (region == 2) {
    res = fp64_sub(FP64_HALF_PI, res);
  }
  return select(res, fp64_neg(res), neg);
}

fn fp64_atan2(y: fp64, x: fp64) -> fp64 {
  if (fp64_isnan(y) || fp64_isnan(x)) {
    return fp64_nan();
  }
  if (fp64_gt(x, FP64_ZERO)) {
    return fp64_atan(fp64_div(y, x));
  }
  if (fp64_lt(x, FP64_ZERO)) {
    let a: fp64 = fp64_atan(fp64_div(y, x));
    return select(fp64_sub(a, FP64_PI), fp64_add(a, FP64_PI), fp64_ge(y, FP64_ZERO));
  }
  if (fp64_gt(y, FP64_ZERO)) {
    return FP64_HALF_PI;
  }
  if (fp64_lt(y, FP64_ZERO)) {
    return fp64_neg(FP64_HALF_PI);
  }
  return FP64_ZERO;
}

fn fp64_asin(x: fp64) -> fp64 {
  if (fp64_isnan(x) || fp64_gt(fp64_abs(x), FP64_ONE)) {
    return fp64_nan();
  }
  return fp64_atan2(x, fp64_sqrt(fp64_sub(FP64_ONE, fp64_sq(x))));
}

fn fp64_acos(x: fp64) -> fp64 {
  return fp64_sub(FP64_HALF_PI, fp64_asin(x));
}

fn fp64_hypot(x: fp64, y: fp64) -> fp64 {
  if (fp64_isinf(x) || fp64_isinf(y)) {
    return fp64_pos_inf();
  }
  if (fp64_isnan(x) || fp64_isnan(y)) {
    return fp64_nan();
  }
  var ax: fp64 = fp64_abs(x);
  var ay: fp64 = fp64_abs(y);
  if (fp64_lt(ax, ay)) {
    let tmp: fp64 = ax;
    ax = ay;
    ay = tmp;
  }
  if (fp64_eq(ax, FP64_ZERO)) {
    return FP64_ZERO;
  }
  let r: fp64 = fp64_div(ay, ax);
  return fp64_mul(ax, fp64_sqrt(fp64_add(FP64_ONE, fp64_sq(r))));
}

fn fp64_cbrt(x: fp64) -> fp64 {
  if (fp64_isnan(x) || fp64_eq(x, FP64_ZERO) || fp64_isinf(x)) {
    return x;
  }
  let neg: bool = fp64_signbit(x);
  let ax: fp64 = fp64_abs(x);
  var y: fp64 = fp64_exp(fp64_div(fp64_log(ax), vec2<f32>(3.0, 0.0)));
  for (var it: i32 = 0; it < 2; it += 1) {
    let y3: fp64 = fp64_mul(y, fp64_sq(y));
    y = fp64_mul(
      y,
      fp64_div(
        fp64_add(y3, fp64_mul(FP64_TWO, ax)),
        fp64_add(fp64_mul(FP64_TWO, y3), ax)
      )
    );
  }
  return select(y, fp64_neg(y), neg);
}

fn fp64_pow(b: fp64, e: fp64) -> fp64 {
  if (fp64_eq(e, FP64_ZERO)) {
    return FP64_ONE;
  }
  if (fp64_isnan(b) || fp64_isnan(e)) {
    return fp64_nan();
  }
  if (fp64_eq(b, FP64_ONE)) {
    return FP64_ONE;
  }
  if (fp64_eq(b, FP64_ZERO)) {
    if (fp64_gt(e, FP64_ZERO)) {
      return FP64_ZERO;
    }
    return fp64_pos_inf();
  }
  if (fp64_lt(b, FP64_ZERO)) {
    let ei: fp64 = fp64_roundeven(e);
    if (fp64_eq(ei, e)) {
      let res: fp64 = fp64_exp(fp64_mul(e, fp64_log(fp64_neg(b))));
      let half_e: fp64 = fp64_mul(ei, FP64_HALF);
      let odd: bool = fp64_ne(fp64_roundeven(half_e), half_e);
      return select(res, fp64_neg(res), odd);
    }
    return fp64_nan();
  }
  return fp64_exp(fp64_mul(e, fp64_log(b)));
}

// ---- Cody (1969) Rational Chebyshev erf / erfc ----
fn fp64_cody_erf_core(x: fp64, do_erfc: bool) -> fp64 {
  if (fp64_isnan(x)) {
    return x;
  }
  let y: fp64 = fp64_abs(x);
  let xneg: bool = fp64_lt(x, FP64_ZERO);
  if (fp64_le(y, vec2<f32>(4.6875e-01, 0.0))) {
    let z: fp64 = fp64_sq(y);
    var xnum: fp64 = fp64_mul(vec2<f32>(1.857777089e-01, -2.703450797e-09), z);
    var xden: fp64 = z;
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(3.161123753e+00, -8.723429090e-09)), z);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(2.360129166e+01, -7.041500112e-07)), z);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(1.138641510e+02, 3.150073553e-06)), z);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(2.440246429e+02, -5.009891538e-06)), z);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(3.774852295e+02, 8.193114809e-06)), z);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(1.282616577e+03, -5.107106699e-05)), z);
    let res: fp64 = fp64_div(
      fp64_mul(x, fp64_add(xnum, vec2<f32>(3.209377686e+03, -9.640840290e-05))),
      fp64_add(xden, vec2<f32>(2.844236816e+03, 1.703292037e-05))
    );
    return select(res, fp64_sub(FP64_ONE, res), do_erfc);
  }
  var res: fp64;
  if (fp64_le(y, vec2<f32>(4.0, 0.0))) {
    var xnum: fp64 = fp64_mul(vec2<f32>(2.153115375e-08, -2.013701586e-16), y);
    var xden: fp64 = y;
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(5.641884804e-01, 1.661147309e-08)), y);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(1.574492645e+01, -3.419268921e-07)), y);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(8.883150101e+00, -3.063196345e-07)), y);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(1.176939545e+02, -3.576461040e-06)), y);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(6.611919403e+01, -3.393620091e-06)), y);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(5.371810913e+02, 1.055341636e-05)), y);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(2.986351318e+02, 6.361462511e-06)), y);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(1.621389526e+03, 4.819950118e-05)), y);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(8.819522095e+02, 1.176911246e-05)), y);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(3.290799316e+03, -8.067279123e-05)), y);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(1.712047607e+03, 5.212195902e-06)), y);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(4.362619141e+03, -5.048175080e-05)), y);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(2.051078369e+03, 8.685447028e-06)), y);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(3.439367676e+03, -1.637528385e-06)), y);
    res = fp64_div(
      fp64_add(xnum, vec2<f32>(1.230339355e+03, -6.707527973e-07)),
      fp64_add(xden, vec2<f32>(1.230339355e+03, -6.650004707e-07))
    );
  } else {
    if (fp64_ge(y, vec2<f32>(2.720000076e+01, -7.629394645e-07))) {
      if (!do_erfc) {
        return select(FP64_ONE, fp64_neg(FP64_ONE), xneg);
      }
      return select(FP64_ZERO, FP64_TWO, xneg);
    }
    let z: fp64 = fp64_div(FP64_ONE, fp64_sq(y));
    var xnum: fp64 = fp64_mul(vec2<f32>(1.631538756e-02, -4.246152041e-10), z);
    var xden: fp64 = z;
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(3.053266406e-01, -5.644694046e-09)), z);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(2.568520308e+00, -1.152510691e-07)), z);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(3.603448868e-01, 1.317001974e-08)), z);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(1.872952819e+00, 3.105291668e-08)), z);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(1.257817298e-01, -3.706161156e-09)), z);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(5.279051065e-01, -3.593066289e-09)), z);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(1.608378440e-02, 7.473254793e-10)), z);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(6.051834300e-02, -1.689162810e-09)), z);
    res = fp64_div(
      fp64_mul(z, fp64_add(xnum, vec2<f32>(6.587491371e-04, 2.445608299e-11))),
      fp64_add(xden, vec2<f32>(2.335204976e-03, 5.891749762e-13))
    );
    res = fp64_div(fp64_sub(FP64_INV_SQRT_PI, res), y);
  }
  let ysq: fp64 = fp64_ldexp(fp64_trunc(fp64_ldexp(y, 4)), -4);
  let dl: fp64 = fp64_mul(fp64_sub(y, ysq), fp64_add(y, ysq));
  res = fp64_mul(
    fp64_mul(fp64_exp(fp64_neg(fp64_sq(ysq))), fp64_exp(fp64_neg(dl))),
    res
  );
  if (!do_erfc) {
    let r: fp64 = fp64_add(fp64_sub(FP64_HALF, res), FP64_HALF);
    return select(r, fp64_neg(r), xneg);
  }
  return select(res, fp64_sub(FP64_TWO, res), xneg);
}

fn fp64_erf(x: fp64) -> fp64 {
  return fp64_cody_erf_core(x, false);
}

fn fp64_erfc(x: fp64) -> fp64 {
  return fp64_cody_erf_core(x, true);
}

fn fp64_lgamma(x_in: fp64) -> fp64 {
  if (fp64_isnan(x_in)) {
    return x_in;
  }
  if (fp64_le(x_in, FP64_ZERO)) {
    return fp64_pos_inf();
  }
  let reflect: bool = fp64_lt(x_in, FP64_HALF);
  let x: fp64 = select(x_in, fp64_sub(FP64_ONE, x_in), reflect);
  let z: fp64 = fp64_sub(x, FP64_ONE);
  var a: fp64 = vec2<f32>(1.000000000e+00, -1.900701818e-13);
  a = fp64_add(a, fp64_div(vec2<f32>(6.765203857e+02, -1.762030297e-05), fp64_add(z, vec2<f32>(1.0, 0.0))));
  a = fp64_add(a, fp64_div(vec2<f32>(-1.259139160e+03, -5.656615394e-05), fp64_add(z, vec2<f32>(2.0, 0.0))));
  a = fp64_add(a, fp64_div(vec2<f32>(7.713234253e+02, 3.484684385e-06), fp64_add(z, vec2<f32>(3.0, 0.0))));
  a = fp64_add(a, fp64_div(vec2<f32>(-1.766150360e+02, 6.848601515e-06), fp64_add(z, vec2<f32>(4.0, 0.0))));
  a = fp64_add(a, fp64_div(vec2<f32>(1.250734329e+01, -1.354942292e-08), fp64_add(z, vec2<f32>(5.0, 0.0))));
  a = fp64_add(a, fp64_div(vec2<f32>(-1.385710984e-01, 3.181125807e-09), fp64_add(z, vec2<f32>(6.0, 0.0))));
  a = fp64_add(a, fp64_div(vec2<f32>(9.984369171e-06, 4.065854912e-13), fp64_add(z, vec2<f32>(7.0, 0.0))));
  a = fp64_add(a, fp64_div(vec2<f32>(1.505632667e-07, 6.771811149e-15), fp64_add(z, vec2<f32>(8.0, 0.0))));
  let t: fp64 = fp64_add(z, vec2<f32>(7.5, 0.0));
  let lg: fp64 = fp64_add(
    fp64_sub(
      fp64_fma(fp64_add(z, FP64_HALF), fp64_log(t), vec2<f32>(9.189385176e-01, 1.563417662e-08)),
      t
    ),
    fp64_log(a)
  );
  if (reflect) {
    return fp64_sub(fp64_log(fp64_div(FP64_PI, fp64_sin(fp64_mul(FP64_PI, x_in)))), lg);
  }
  return lg;
}

fn fp64_sign(x: fp64) -> fp64 {
  if (fp64_isnan(x)) {
    return x;
  }
  if (fp64_gt(x, FP64_ZERO)) {
    return FP64_ONE;
  }
  if (fp64_lt(x, FP64_ZERO)) {
    return fp64_neg(FP64_ONE);
  }
  return FP64_ZERO;
}

// ---- Complex double (`fp64_complex`) matching TvbComplex64 in dfungen.py ----
struct fp64_complex {
  re: fp64,
  im: fp64,
};

fn c_make(r: fp64, i: fp64) -> fp64_complex {
  return fp64_complex(r, i);
}

fn c_real_only(r: fp64) -> fp64_complex {
  return fp64_complex(r, FP64_ZERO);
}

fn c_add(a: fp64_complex, b: fp64_complex) -> fp64_complex {
  return c_make(fp64_add(a.re, b.re), fp64_add(a.im, b.im));
}

fn c_sub(a: fp64_complex, b: fp64_complex) -> fp64_complex {
  return c_make(fp64_sub(a.re, b.re), fp64_sub(a.im, b.im));
}

fn c_neg(a: fp64_complex) -> fp64_complex {
  return c_make(fp64_neg(a.re), fp64_neg(a.im));
}

fn c_mul(a: fp64_complex, b: fp64_complex) -> fp64_complex {
  return c_make(
    fp64_sub(fp64_mul(a.re, b.re), fp64_mul(a.im, b.im)),
    fp64_add(fp64_mul(a.re, b.im), fp64_mul(a.im, b.re))
  );
}

fn c_div(a: fp64_complex, b: fp64_complex) -> fp64_complex {
  if (fp64_ge(fp64_abs(b.re), fp64_abs(b.im))) {
    let r: fp64 = fp64_div(b.im, b.re);
    let d: fp64 = fp64_fma(b.im, r, b.re);
    return c_make(
      fp64_div(fp64_fma(a.im, r, a.re), d),
      fp64_div(fp64_sub(a.im, fp64_mul(a.re, r)), d)
    );
  }
  let r: fp64 = fp64_div(b.re, b.im);
  let d: fp64 = fp64_fma(b.re, r, b.im);
  return c_make(
    fp64_div(fp64_fma(a.re, r, a.im), d),
    fp64_div(fp64_sub(fp64_mul(a.im, r), a.re), d)
  );
}

fn c_abs(z: fp64_complex) -> fp64 {
  return fp64_hypot(z.re, z.im);
}

fn c_arg(z: fp64_complex) -> fp64 {
  return fp64_atan2(z.im, z.re);
}

fn c_bool(z: fp64_complex) -> bool {
  return fp64_ne(z.re, FP64_ZERO) || fp64_ne(z.im, FP64_ZERO);
}

fn c_sqrt(z: fp64_complex) -> fp64_complex {
  if (fp64_eq(z.im, FP64_ZERO)) {
    if (fp64_ge(z.re, FP64_ZERO)) {
      return c_make(fp64_sqrt(z.re), FP64_ZERO);
    }
    return c_make(FP64_ZERO, fp64_sqrt(fp64_neg(z.re)));
  }
  let r: fp64 = fp64_hypot(z.re, z.im);
  if (fp64_ge(z.re, FP64_ZERO)) {
    let u: fp64 = fp64_sqrt(fp64_mul(FP64_HALF, fp64_add(r, z.re)));
    return c_make(u, fp64_div(z.im, fp64_mul(FP64_TWO, u)));
  }
  var v: fp64 = fp64_sqrt(fp64_mul(FP64_HALF, fp64_sub(r, z.re)));
  if (fp64_lt(z.im, FP64_ZERO)) {
    v = fp64_neg(v);
  }
  return c_make(fp64_div(z.im, fp64_mul(FP64_TWO, v)), v);
}

fn c_exp(z: fp64_complex) -> fp64_complex {
  let er: fp64 = fp64_exp(z.re);
  var s: fp64;
  var c: fp64;
  fp64_sincos(z.im, &s, &c);
  return c_make(fp64_mul(er, c), fp64_mul(er, s));
}

fn c_log(z: fp64_complex) -> fp64_complex {
  return c_make(fp64_log(fp64_hypot(z.re, z.im)), fp64_atan2(z.im, z.re));
}

fn c_log10(z: fp64_complex) -> fp64_complex {
  let l: fp64_complex = c_log(z);
  return c_make(fp64_mul(l.re, FP64_INV_LN10), fp64_mul(l.im, FP64_INV_LN10));
}

fn c_pow_real(b: fp64_complex, e: fp64) -> fp64_complex {
  if (fp64_eq(b.re, FP64_ZERO) && fp64_eq(b.im, FP64_ZERO)) {
    if (fp64_eq(e, FP64_ZERO)) {
      return c_make(FP64_ONE, FP64_ZERO);
    }
    if (fp64_gt(e, FP64_ZERO)) {
      return c_make(FP64_ZERO, FP64_ZERO);
    }
    return c_make(fp64_pos_inf(), FP64_ZERO);
  }
  let r: fp64 = fp64_hypot(b.re, b.im);
  let th: fp64 = fp64_atan2(b.im, b.re);
  let rn: fp64 = fp64_pow(r, e);
  let ang: fp64 = fp64_mul(th, e);
  var s: fp64;
  var c: fp64;
  fp64_sincos(ang, &s, &c);
  return c_make(fp64_mul(rn, c), fp64_mul(rn, s));
}

fn c_pow(b: fp64_complex, e: fp64_complex) -> fp64_complex {
  if (fp64_eq(e.im, FP64_ZERO)) {
    return c_pow_real(b, e.re);
  }
  if (fp64_eq(b.re, FP64_ZERO) && fp64_eq(b.im, FP64_ZERO) && fp64_gt(e.re, FP64_ZERO)) {
    return c_make(FP64_ZERO, FP64_ZERO);
  }
  return c_exp(c_mul(e, c_log(b)));
}

fn c_sin(z: fp64_complex) -> fp64_complex {
  var s: fp64;
  var c: fp64;
  fp64_sincos(z.re, &s, &c);
  return c_make(fp64_mul(s, fp64_cosh(z.im)), fp64_mul(c, fp64_sinh(z.im)));
}

fn c_cos(z: fp64_complex) -> fp64_complex {
  var s: fp64;
  var c: fp64;
  fp64_sincos(z.re, &s, &c);
  return c_make(fp64_mul(c, fp64_cosh(z.im)), fp64_neg(fp64_mul(s, fp64_sinh(z.im))));
}

fn c_tan(z: fp64_complex) -> fp64_complex {
  return c_div(c_sin(z), c_cos(z));
}

fn c_sinh(z: fp64_complex) -> fp64_complex {
  var s: fp64;
  var c: fp64;
  fp64_sincos(z.im, &s, &c);
  return c_make(fp64_mul(fp64_sinh(z.re), c), fp64_mul(fp64_cosh(z.re), s));
}

fn c_cosh(z: fp64_complex) -> fp64_complex {
  var s: fp64;
  var c: fp64;
  fp64_sincos(z.im, &s, &c);
  return c_make(fp64_mul(fp64_cosh(z.re), c), fp64_mul(fp64_sinh(z.re), s));
}

fn c_tanh(z: fp64_complex) -> fp64_complex {
  return c_div(c_sinh(z), c_cosh(z));
}

fn c_asin(z: fp64_complex) -> fp64_complex {
  let iz: fp64_complex = c_make(fp64_neg(z.im), z.re);
  let w: fp64_complex = c_log(c_add(iz, c_sqrt(c_sub(c_real_only(FP64_ONE), c_mul(z, z)))));
  return c_make(w.im, fp64_neg(w.re));
}

fn c_acos(z: fp64_complex) -> fp64_complex {
  let s: fp64_complex = c_asin(z);
  return c_make(fp64_sub(FP64_HALF_PI, s.re), fp64_neg(s.im));
}

fn c_atan(z: fp64_complex) -> fp64_complex {
  let num: fp64_complex = c_make(z.re, fp64_add(FP64_ONE, z.im));
  let den: fp64_complex = c_make(fp64_neg(z.re), fp64_sub(FP64_ONE, z.im));
  let l: fp64_complex = c_log(c_div(num, den));
  return c_make(fp64_mul(fp64_neg(FP64_HALF), l.im), fp64_mul(FP64_HALF, l.re));
}

fn c_expm1(z: fp64_complex) -> fp64_complex {
  let s: fp64 = fp64_sin(fp64_mul(FP64_HALF, z.im));
  var sc: fp64;
  var cc: fp64;
  fp64_sincos(z.im, &sc, &cc);
  let re: fp64 = fp64_sub(fp64_mul(fp64_expm1(z.re), cc), fp64_mul(FP64_TWO, fp64_sq(s)));
  let im: fp64 = fp64_mul(fp64_exp(z.re), sc);
  return c_make(re, im);
}

fn c_log1p(z: fp64_complex) -> fp64_complex {
  var re: fp64;
  if (fp64_lt(fp64_abs(z.re), FP64_HALF) && fp64_lt(fp64_abs(z.im), FP64_HALF)) {
    re = fp64_mul(
      FP64_HALF,
      fp64_log1p(fp64_add(fp64_mul(FP64_TWO, z.re), fp64_add(fp64_sq(z.re), fp64_sq(z.im))))
    );
  } else {
    re = fp64_log(fp64_hypot(fp64_add(FP64_ONE, z.re), z.im));
  }
  let im: fp64 = fp64_atan2(z.im, fp64_add(FP64_ONE, z.re));
  return c_make(re, im);
}
