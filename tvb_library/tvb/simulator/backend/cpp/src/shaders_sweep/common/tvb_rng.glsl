// Bit-exact Philox4x32-10 and NumPy MT19937 PRNGs for TVB Vulkan 1.1 shaders.
// Zero 64-bit integer extensions required (uses GLSL 450 umulExtended + uvec2).

#ifndef TVB_SWEEP_RNG_GLSL
#define TVB_SWEEP_RNG_GLSL

uvec4 philox4x32_10(uvec4 ctr, uvec2 key) {
  const uint W0 = 0x9E3779B9u;
  const uint W1 = 0xBB67AE85u;
  const uint M0 = 0xD2511F53u;
  const uint M1 = 0xCD9E8D57u;
  for (int r = 0; r < 10; ++r) {
    uint hi0, lo0, hi1, lo1;
    umulExtended(M0, ctr.x, hi0, lo0);
    umulExtended(M1, ctr.z, hi1, lo1);
    ctr = uvec4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
    if (r < 9) {
      key.x += W0;
      key.y += W1;
    }
  }
  return ctr;
}

float rng_u32_to_uniform01_f32(uint x) {
  float xh = float(x >> 16u);
  float xl = float(x & 0xFFFFu) + 1.0;
  return xh * (1.0 / 65536.0) + xl * (1.0 / 4294967296.0);
}

void rng_box_muller_pair_f32(uint a, uint b, out float z0, out float z1) {
  float u1 = rng_u32_to_uniform01_f32(a);
  float u2 = rng_u32_to_uniform01_f32(b);
  float rad = sqrt(-2.0 * log(u1));
  float theta = 6.28318530717958647692 * u2;
  z0 = rad * cos(theta);
  z1 = rad * sin(theta);
}

vec4 philox4x32_normals_f32(uvec4 ctr, uvec2 key) {
  uvec4 r = philox4x32_10(ctr, key);
  float z0, z1, z2, z3;
  rng_box_muller_pair_f32(r.x, r.y, z0, z1);
  rng_box_muller_pair_f32(r.z, r.w, z2, z3);
  return vec4(z0, z1, z2, z3);
}

float philox4x32_normal_1_f32(uvec4 ctr, uvec2 key, uint lane) {
  uvec4 r = philox4x32_10(ctr, key);
  uint a = ((lane & 2u) == 0u) ? r.x : r.z;
  uint b = ((lane & 2u) == 0u) ? r.y : r.w;
  float u1 = rng_u32_to_uniform01_f32(a);
  float u2 = rng_u32_to_uniform01_f32(b);
  float rad = sqrt(-2.0 * log(u1));
  float theta = 6.28318530717958647692 * u2;
  return ((lane & 1u) == 0u) ? (rad * cos(theta)) : (rad * sin(theta));
}

// ---------------------------------------------------------------------------
// Stateful NumPyMT19937 stored row-strided in SimArena or MonFeatArena:
// Per stream `row` (stride B_stride):
//   words [0 .. 623] * B_stride + row : uint key[624]
//   words 624 * B_stride + row        : int pos
//   words 625 * B_stride + row        : int has_gauss
//   words (626..627) * B_stride + row : uvec2 cached_gauss (IEEE binary64 bits)
// ---------------------------------------------------------------------------

uint mt_next_uint32_sim(uint base_off, uint row, uint B_stride) {
  const uint N = 624u;
  const uint M = 397u;
  const uint MATRIX_A = 0x9908b0dfu;
  const uint UPPER_MASK = 0x80000000u;
  const uint LOWER_MASK = 0x7fffffffu;

  uint pos = sim_words[base_off + 624u * B_stride + row];
  if (pos == N) {
    uint y = 0u;
    uint i = 0u;
    for (; i < N - M; ++i) {
      uint k0 = sim_words[base_off + i * B_stride + row];
      uint k1 = sim_words[base_off + (i + 1u) * B_stride + row];
      y = (k0 & UPPER_MASK) | (k1 & LOWER_MASK);
      uint km = sim_words[base_off + (i + M) * B_stride + row];
      sim_words[base_off + i * B_stride + row] =
          km ^ (y >> 1u) ^ (((y & 1u) != 0u) ? MATRIX_A : 0u);
    }
    for (; i < N - 1u; ++i) {
      uint k0 = sim_words[base_off + i * B_stride + row];
      uint k1 = sim_words[base_off + (i + 1u) * B_stride + row];
      y = (k0 & UPPER_MASK) | (k1 & LOWER_MASK);
      uint km = sim_words[base_off + (i + M - N) * B_stride + row];
      sim_words[base_off + i * B_stride + row] =
          km ^ (y >> 1u) ^ (((y & 1u) != 0u) ? MATRIX_A : 0u);
    }
    uint kn1 = sim_words[base_off + (N - 1u) * B_stride + row];
    uint kzero = sim_words[base_off + row];
    y = (kn1 & UPPER_MASK) | (kzero & LOWER_MASK);
    uint km1 = sim_words[base_off + (M - 1u) * B_stride + row];
    sim_words[base_off + (N - 1u) * B_stride + row] =
        km1 ^ (y >> 1u) ^ (((y & 1u) != 0u) ? MATRIX_A : 0u);
    pos = 0u;
  }

  uint y = sim_words[base_off + pos * B_stride + row];
  sim_words[base_off + 624u * B_stride + row] = pos + 1u;
  y ^= (y >> 11u);
  y ^= (y << 7u) & 0x9d2c5680u;
  y ^= (y << 15u) & 0xefc60000u;
  y ^= (y >> 18u);
  return y;
}

fp64 mt_next_double_sim(uint base_off, uint row, uint B_stride) {
  int a = int(mt_next_uint32_sim(base_off, row, B_stride) >> 5u);
  int b = int(mt_next_uint32_sim(base_off, row, B_stride) >> 6u);
  fp64 fa = fp64_ldexp(fp64_from_int(a), 26);
  fp64 fb = fp64_from_int(b);
  return fp64_ldexp(fp64_add(fa, fb), -53);
}

fp64 mt_next_gauss_sim(uint base_off, uint row, uint B_stride) {
  uint hg = sim_words[base_off + 625u * B_stride + row];
  if (hg != 0u) {
    uvec2 cb = uvec2(sim_words[base_off + 626u * B_stride + row],
                     sim_words[base_off + 627u * B_stride + row]);
    sim_words[base_off + 625u * B_stride + row] = 0u;
    sim_words[base_off + 626u * B_stride + row] = 0u;
    sim_words[base_off + 627u * B_stride + row] = 0u;
    return f64_bits_to_fp64(cb);
  }
  fp64 x1, x2, r2;
  for (int guard = 0; guard < 128; ++guard) {
    x1 = fp64_sub(fp64_mul(FP64_TWO, mt_next_double_sim(base_off, row, B_stride)),
                  FP64_ONE);
    x2 = fp64_sub(fp64_mul(FP64_TWO, mt_next_double_sim(base_off, row, B_stride)),
                  FP64_ONE);
    r2 = fp64_add(fp64_sq(x1), fp64_sq(x2));
    if (fp64_lt(r2, FP64_ONE) && fp64_gt(r2, FP64_ZERO)) break;
  }
  fp64 f = fp64_sqrt(fp64_div(
      fp64_mul(FP64_CONST(-2.0LF, -2.0, 0.0), fp64_log(r2)), r2));
  uvec2 cb = fp64_to_f64_bits(fp64_mul(f, x1));
  sim_words[base_off + 625u * B_stride + row] = 1u;
  sim_words[base_off + 626u * B_stride + row] = cb.x;
  sim_words[base_off + 627u * B_stride + row] = cb.y;
  return fp64_mul(f, x2);
}

uint mt_next_uint32_mf(uint base_off, uint row, uint B_stride) {
  const uint N = 624u;
  const uint M = 397u;
  const uint MATRIX_A = 0x9908b0dfu;
  const uint UPPER_MASK = 0x80000000u;
  const uint LOWER_MASK = 0x7fffffffu;

  uint pos = mf_words[base_off + 624u * B_stride + row];
  if (pos == N) {
    uint y = 0u;
    uint i = 0u;
    for (; i < N - M; ++i) {
      uint k0 = mf_words[base_off + i * B_stride + row];
      uint k1 = mf_words[base_off + (i + 1u) * B_stride + row];
      y = (k0 & UPPER_MASK) | (k1 & LOWER_MASK);
      uint km = mf_words[base_off + (i + M) * B_stride + row];
      mf_words[base_off + i * B_stride + row] =
          km ^ (y >> 1u) ^ (((y & 1u) != 0u) ? MATRIX_A : 0u);
    }
    for (; i < N - 1u; ++i) {
      uint k0 = mf_words[base_off + i * B_stride + row];
      uint k1 = mf_words[base_off + (i + 1u) * B_stride + row];
      y = (k0 & UPPER_MASK) | (k1 & LOWER_MASK);
      uint km = mf_words[base_off + (i + M - N) * B_stride + row];
      mf_words[base_off + i * B_stride + row] =
          km ^ (y >> 1u) ^ (((y & 1u) != 0u) ? MATRIX_A : 0u);
    }
    uint kn1 = mf_words[base_off + (N - 1u) * B_stride + row];
    uint kzero = mf_words[base_off + row];
    y = (kn1 & UPPER_MASK) | (kzero & LOWER_MASK);
    uint km1 = mf_words[base_off + (M - 1u) * B_stride + row];
    mf_words[base_off + (N - 1u) * B_stride + row] =
        km1 ^ (y >> 1u) ^ (((y & 1u) != 0u) ? MATRIX_A : 0u);
    pos = 0u;
  }

  uint y = mf_words[base_off + pos * B_stride + row];
  mf_words[base_off + 624u * B_stride + row] = pos + 1u;
  y ^= (y >> 11u);
  y ^= (y << 7u) & 0x9d2c5680u;
  y ^= (y << 15u) & 0xefc60000u;
  y ^= (y >> 18u);
  return y;
}

fp64 mt_next_double_mf(uint base_off, uint row, uint B_stride) {
  int a = int(mt_next_uint32_mf(base_off, row, B_stride) >> 5u);
  int b = int(mt_next_uint32_mf(base_off, row, B_stride) >> 6u);
  fp64 fa = fp64_ldexp(fp64_from_int(a), 26);
  fp64 fb = fp64_from_int(b);
  return fp64_ldexp(fp64_add(fa, fb), -53);
}

fp64 mt_next_gauss_mf(uint base_off, uint row, uint B_stride) {
  uint hg = mf_words[base_off + 625u * B_stride + row];
  if (hg != 0u) {
    uvec2 cb = uvec2(mf_words[base_off + 626u * B_stride + row],
                     mf_words[base_off + 627u * B_stride + row]);
    mf_words[base_off + 625u * B_stride + row] = 0u;
    mf_words[base_off + 626u * B_stride + row] = 0u;
    mf_words[base_off + 627u * B_stride + row] = 0u;
    return f64_bits_to_fp64(cb);
  }
  fp64 x1, x2, r2;
  for (int guard = 0; guard < 128; ++guard) {
    x1 = fp64_sub(fp64_mul(FP64_TWO, mt_next_double_mf(base_off, row, B_stride)),
                  FP64_ONE);
    x2 = fp64_sub(fp64_mul(FP64_TWO, mt_next_double_mf(base_off, row, B_stride)),
                  FP64_ONE);
    r2 = fp64_add(fp64_sq(x1), fp64_sq(x2));
    if (fp64_lt(r2, FP64_ONE) && fp64_gt(r2, FP64_ZERO)) break;
  }
  fp64 f = fp64_sqrt(fp64_div(
      fp64_mul(FP64_CONST(-2.0LF, -2.0, 0.0), fp64_log(r2)), r2));
  uvec2 cb = fp64_to_f64_bits(fp64_mul(f, x1));
  mf_words[base_off + 625u * B_stride + row] = 1u;
  mf_words[base_off + 626u * B_stride + row] = cb.x;
  mf_words[base_off + 627u * B_stride + row] = cb.y;
  return fp64_mul(f, x2);
}

#endif  // TVB_SWEEP_RNG_GLSL
