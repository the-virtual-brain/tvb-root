// Bit-exact Philox4x32-10 and NumPy MT19937 PRNGs for TVB WGSL shaders.
// Zero 64-bit integer extensions required (16-bit split umul_extended_u32 + vec2<u32>).

fn umul_extended_u32(a: u32, b: u32) -> vec2<u32> {
  let a_lo: u32 = a & 0xFFFFu;
  let a_hi: u32 = a >> 16u;
  let b_lo: u32 = b & 0xFFFFu;
  let b_hi: u32 = b >> 16u;
  let p0: u32 = a_lo * b_lo;
  let p1: u32 = a_lo * b_hi;
  let p2: u32 = a_hi * b_lo;
  let p3: u32 = a_hi * b_hi;
  let mid: u32 = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
  let lo: u32 = (p0 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
  let hi: u32 = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
  return vec2<u32>(lo, hi);
}

fn philox4x32_10(ctr_in: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
  let W0: u32 = 0x9E3779B9u;
  let W1: u32 = 0xBB67AE85u;
  let M0: u32 = 0xD2511F53u;
  let M1: u32 = 0xCD9E8D57u;
  var ctr: vec4<u32> = ctr_in;
  var key: vec2<u32> = key_in;
  for (var r: i32 = 0; r < 10; r += 1) {
    let p0: vec2<u32> = umul_extended_u32(M0, ctr.x);
    let p1: vec2<u32> = umul_extended_u32(M1, ctr.z);
    let lo0: u32 = p0.x;
    let hi0: u32 = p0.y;
    let lo1: u32 = p1.x;
    let hi1: u32 = p1.y;
    ctr = vec4<u32>(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    if (r < 9) {
      key.x += W0;
      key.y += W1;
    }
  }
  return ctr;
}

fn rng_u32_to_uniform01_f32(x: u32) -> f32 {
  let xh: f32 = f32(x >> 16u);
  let xl: f32 = f32(x & 0xFFFFu) + 1.0;
  return xh * (1.0 / 65536.0) + xl * (1.0 / 4294967296.0);
}

fn rng_box_muller_pair_f32(a: u32, b: u32, z0_out: ptr<function, f32>, z1_out: ptr<function, f32>) {
  let u1: f32 = rng_u32_to_uniform01_f32(a);
  let u2: f32 = rng_u32_to_uniform01_f32(b);
  let rad: f32 = sqrt(-2.0 * log(u1));
  let theta: f32 = 6.28318530717958647692 * u2;
  *z0_out = rad * cos(theta);
  *z1_out = rad * sin(theta);
}

fn philox4x32_normals_f32(ctr: vec4<u32>, key: vec2<u32>) -> vec4<f32> {
  let r: vec4<u32> = philox4x32_10(ctr, key);
  var z0: f32 = 0.0;
  var z1: f32 = 0.0;
  var z2: f32 = 0.0;
  var z3: f32 = 0.0;
  rng_box_muller_pair_f32(r.x, r.y, &z0, &z1);
  rng_box_muller_pair_f32(r.z, r.w, &z2, &z3);
  return vec4<f32>(z0, z1, z2, z3);
}

fn philox4x32_normal_1_f32(ctr: vec4<u32>, key: vec2<u32>, lane: u32) -> f32 {
  let r: vec4<u32> = philox4x32_10(ctr, key);
  let a: u32 = select(r.z, r.x, (lane & 2u) == 0u);
  let b: u32 = select(r.w, r.y, (lane & 2u) == 0u);
  let u1: f32 = rng_u32_to_uniform01_f32(a);
  let u2: f32 = rng_u32_to_uniform01_f32(b);
  let rad: f32 = sqrt(-2.0 * log(u1));
  let theta: f32 = 6.28318530717958647692 * u2;
  return select(rad * sin(theta), rad * cos(theta), (lane & 1u) == 0u);
}

// ---------------------------------------------------------------------------
// Stateful NumPyMT19937 stored row-strided in SimArena or MonFeatArena:
// Per stream `row` (stride B_stride):
//   words [0 .. 623] * B_stride + row : u32 key[624]
//   words 624 * B_stride + row        : i32 pos
//   words 625 * B_stride + row        : i32 has_gauss
//   words (626..627) * B_stride + row : vec2<u32> cached_gauss (IEEE binary64 bits)
// ---------------------------------------------------------------------------

fn mt_next_uint32_sim(base_off: u32, row: u32, B_stride: u32) -> u32 {
  let N: u32 = 624u;
  let M: u32 = 397u;
  let MATRIX_A: u32 = 0x9908b0dfu;
  let UPPER_MASK: u32 = 0x80000000u;
  let LOWER_MASK: u32 = 0x7fffffffu;

  var pos: u32 = sim_words[base_off + 624u * B_stride + row];
  if (pos == N) {
    var y: u32 = 0u;
    var i: u32 = 0u;
    while (i < N - M) {
      let k0: u32 = sim_words[base_off + i * B_stride + row];
      let k1: u32 = sim_words[base_off + (i + 1u) * B_stride + row];
      y = (k0 & UPPER_MASK) | (k1 & LOWER_MASK);
      let km: u32 = sim_words[base_off + (i + M) * B_stride + row];
      sim_words[base_off + i * B_stride + row] =
          km ^ (y >> 1u) ^ select(0u, MATRIX_A, (y & 1u) != 0u);
      i += 1u;
    }
    while (i < N - 1u) {
      let k0: u32 = sim_words[base_off + i * B_stride + row];
      let k1: u32 = sim_words[base_off + (i + 1u) * B_stride + row];
      y = (k0 & UPPER_MASK) | (k1 & LOWER_MASK);
      let km: u32 = sim_words[base_off + (i + M - N) * B_stride + row];
      sim_words[base_off + i * B_stride + row] =
          km ^ (y >> 1u) ^ select(0u, MATRIX_A, (y & 1u) != 0u);
      i += 1u;
    }
    let kn1: u32 = sim_words[base_off + (N - 1u) * B_stride + row];
    let kzero: u32 = sim_words[base_off + row];
    y = (kn1 & UPPER_MASK) | (kzero & LOWER_MASK);
    let km1: u32 = sim_words[base_off + (M - 1u) * B_stride + row];
    sim_words[base_off + (N - 1u) * B_stride + row] =
        km1 ^ (y >> 1u) ^ select(0u, MATRIX_A, (y & 1u) != 0u);
    pos = 0u;
  }

  var y: u32 = sim_words[base_off + pos * B_stride + row];
  sim_words[base_off + 624u * B_stride + row] = pos + 1u;
  y ^= (y >> 11u);
  y ^= (y << 7u) & 0x9d2c5680u;
  y ^= (y << 15u) & 0xefc60000u;
  y ^= (y >> 18u);
  return y;
}

fn mt_next_double_sim(base_off: u32, row: u32, B_stride: u32) -> fp64 {
  var ab: array<u32, 2>;
  for (var j: u32 = 0u; j < 2u; j += 1u) {
    ab[j] = mt_next_uint32_sim(base_off, row, B_stride);
  }
  let fa: fp64 = fp64_ldexp(fp64_from_int(i32(ab[0] >> 5u)), 26);
  let fb: fp64 = fp64_from_int(i32(ab[1] >> 6u));
  return fp64_ldexp(fp64_add(fa, fb), -53);
}

fn mt_next_gauss_sim(base_off: u32, row: u32, B_stride: u32) -> fp64 {
  let hg: u32 = sim_words[base_off + 625u * B_stride + row];
  if (hg != 0u) {
    let cb: vec2<u32> = vec2<u32>(
        sim_words[base_off + 626u * B_stride + row],
        sim_words[base_off + 627u * B_stride + row]);
    sim_words[base_off + 625u * B_stride + row] = 0u;
    sim_words[base_off + 626u * B_stride + row] = 0u;
    sim_words[base_off + 627u * B_stride + row] = 0u;
    return f64_bits_to_fp64(cb);
  }
  var x1: fp64 = FP64_ZERO;
  var x2: fp64 = FP64_ZERO;
  var r2: fp64 = FP64_ZERO;
  for (var guard: i32 = 0; guard < 128; guard += 1) {
    var pair: array<fp64, 2>;
    for (var j: u32 = 0u; j < 2u; j += 1u) {
      pair[j] = fp64_sub(fp64_mul(FP64_TWO, mt_next_double_sim(base_off, row, B_stride)), FP64_ONE);
    }
    x1 = pair[0];
    x2 = pair[1];
    r2 = fp64_add(fp64_sq(x1), fp64_sq(x2));
    if (fp64_lt(r2, FP64_ONE) && fp64_gt(r2, FP64_ZERO)) {
      break;
    }
  }
  let f: fp64 = fp64_sqrt(fp64_div(
      fp64_mul(vec2<f32>(-2.0, 0.0), fp64_log(r2)), r2));
  let cb: vec2<u32> = fp64_to_f64_bits(fp64_mul(f, x1));
  sim_words[base_off + 625u * B_stride + row] = 1u;
  sim_words[base_off + 626u * B_stride + row] = cb.x;
  sim_words[base_off + 627u * B_stride + row] = cb.y;
  return fp64_mul(f, x2);
}

fn mt_next_uint32_mf(base_off: u32, row: u32, B_stride: u32) -> u32 {
  let N: u32 = 624u;
  let M: u32 = 397u;
  let MATRIX_A: u32 = 0x9908b0dfu;
  let UPPER_MASK: u32 = 0x80000000u;
  let LOWER_MASK: u32 = 0x7fffffffu;

  var pos: u32 = mf_words[base_off + 624u * B_stride + row];
  if (pos == N) {
    var y: u32 = 0u;
    var i: u32 = 0u;
    while (i < N - M) {
      let k0: u32 = mf_words[base_off + i * B_stride + row];
      let k1: u32 = mf_words[base_off + (i + 1u) * B_stride + row];
      y = (k0 & UPPER_MASK) | (k1 & LOWER_MASK);
      let km: u32 = mf_words[base_off + (i + M) * B_stride + row];
      mf_words[base_off + i * B_stride + row] =
          km ^ (y >> 1u) ^ select(0u, MATRIX_A, (y & 1u) != 0u);
      i += 1u;
    }
    while (i < N - 1u) {
      let k0: u32 = mf_words[base_off + i * B_stride + row];
      let k1: u32 = mf_words[base_off + (i + 1u) * B_stride + row];
      y = (k0 & UPPER_MASK) | (k1 & LOWER_MASK);
      let km: u32 = mf_words[base_off + (i + M - N) * B_stride + row];
      mf_words[base_off + i * B_stride + row] =
          km ^ (y >> 1u) ^ select(0u, MATRIX_A, (y & 1u) != 0u);
      i += 1u;
    }
    let kn1: u32 = mf_words[base_off + (N - 1u) * B_stride + row];
    let kzero: u32 = mf_words[base_off + row];
    y = (kn1 & UPPER_MASK) | (kzero & LOWER_MASK);
    let km1: u32 = mf_words[base_off + (M - 1u) * B_stride + row];
    mf_words[base_off + (N - 1u) * B_stride + row] =
        km1 ^ (y >> 1u) ^ select(0u, MATRIX_A, (y & 1u) != 0u);
    pos = 0u;
  }

  var y: u32 = mf_words[base_off + pos * B_stride + row];
  mf_words[base_off + 624u * B_stride + row] = pos + 1u;
  y ^= (y >> 11u);
  y ^= (y << 7u) & 0x9d2c5680u;
  y ^= (y << 15u) & 0xefc60000u;
  y ^= (y >> 18u);
  return y;
}

fn mt_next_double_mf(base_off: u32, row: u32, B_stride: u32) -> fp64 {
  var ab: array<u32, 2>;
  for (var j: u32 = 0u; j < 2u; j += 1u) {
    ab[j] = mt_next_uint32_mf(base_off, row, B_stride);
  }
  let fa: fp64 = fp64_ldexp(fp64_from_int(i32(ab[0] >> 5u)), 26);
  let fb: fp64 = fp64_from_int(i32(ab[1] >> 6u));
  return fp64_ldexp(fp64_add(fa, fb), -53);
}

fn mt_next_gauss_mf(base_off: u32, row: u32, B_stride: u32) -> fp64 {
  let hg: u32 = mf_words[base_off + 625u * B_stride + row];
  if (hg != 0u) {
    let cb: vec2<u32> = vec2<u32>(
        mf_words[base_off + 626u * B_stride + row],
        mf_words[base_off + 627u * B_stride + row]);
    mf_words[base_off + 625u * B_stride + row] = 0u;
    mf_words[base_off + 626u * B_stride + row] = 0u;
    mf_words[base_off + 627u * B_stride + row] = 0u;
    return f64_bits_to_fp64(cb);
  }
  var x1: fp64 = FP64_ZERO;
  var x2: fp64 = FP64_ZERO;
  var r2: fp64 = FP64_ZERO;
  for (var guard: i32 = 0; guard < 128; guard += 1) {
    var pair: array<fp64, 2>;
    for (var j: u32 = 0u; j < 2u; j += 1u) {
      pair[j] = fp64_sub(fp64_mul(FP64_TWO, mt_next_double_mf(base_off, row, B_stride)), FP64_ONE);
    }
    x1 = pair[0];
    x2 = pair[1];
    r2 = fp64_add(fp64_sq(x1), fp64_sq(x2));
    if (fp64_lt(r2, FP64_ONE) && fp64_gt(r2, FP64_ZERO)) {
      break;
    }
  }
  let f: fp64 = fp64_sqrt(fp64_div(
      fp64_mul(vec2<f32>(-2.0, 0.0), fp64_log(r2)), r2));
  let cb: vec2<u32> = fp64_to_f64_bits(fp64_mul(f, x1));
  mf_words[base_off + 625u * B_stride + row] = 1u;
  mf_words[base_off + 626u * B_stride + row] = cb.x;
  mf_words[base_off + 627u * B_stride + row] = cb.y;
  return fp64_mul(f, x2);
}
