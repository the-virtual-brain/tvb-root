#include <metal_stdlib>
using namespace metal;

struct CopyPC {
  uint src_off;
  uint dst_off;
  uint count;
};

kernel void zero_words(
    device uint *dst [[buffer(0)]],
    constant uint &count [[buffer(15)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid < count) {
    dst[gid] = 0u;
  }
}

kernel void copy_words(
    device const uint *src [[buffer(0)]],
    device uint *dst [[buffer(1)]],
    constant CopyPC &pc [[buffer(15)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid < pc.count) {
    dst[pc.dst_off + gid] = src[pc.src_off + gid];
  }
}

// ---------------------------------------------------------------------------
// 1. ir_ops_test (threadgroup size 64)
// ---------------------------------------------------------------------------
struct IrOpsPC {
  uint mode;  // 0:add, 1:mul, 2:tanh, 3:silu, 4:layernorm, 5:matmul
  uint M;
  uint K;
  uint N;
  float eps;
};

kernel void ir_ops_test(
    device const float *a_in [[buffer(0)]],
    device const float *b_in [[buffer(1)]],
    device float *y_out [[buffer(2)]],
    device const float *gamma_in [[buffer(3)]],
    device const float *beta_in [[buffer(4)]],
    constant IrOpsPC &pc [[buffer(15)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint wg [[threadgroup_position_in_grid]]) {
  threadgroup float sh[64];

  if (pc.mode <= 3u) {
    uint total = pc.M * pc.K;
    if (gid >= total) return;
    float av = a_in[gid];
    if (pc.mode == 0u) y_out[gid] = av + b_in[gid];
    else if (pc.mode == 1u) y_out[gid] = av * b_in[gid];
    else if (pc.mode == 2u) y_out[gid] = tanh(av);
    else y_out[gid] = av / (1.0f + exp(-av));
    return;
  }

  if (pc.mode == 4u) {
    if (wg >= pc.M) return;
    uint row = wg * pc.K;
    float s = 0.0f;
    for (uint k = lid; k < pc.K; k += 64u) s += a_in[row + k];
    sh[lid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 32u; st > 0u; st >>= 1u) {
      if (lid < st) sh[lid] += sh[lid + st];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = sh[0] / float(pc.K);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vs = 0.0f;
    for (uint k = lid; k < pc.K; k += 64u) {
      float d = a_in[row + k] - mean;
      vs += d * d;
    }
    sh[lid] = vs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 32u; st > 0u; st >>= 1u) {
      if (lid < st) sh[lid] += sh[lid + st];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_s = rsqrt(sh[0] / float(pc.K) + pc.eps);
    for (uint k = lid; k < pc.K; k += 64u) {
      float xn = (a_in[row + k] - mean) * inv_s;
      y_out[row + k] = xn * gamma_in[k] + beta_in[k];
    }
    return;
  }

  // mode == 5u: C[M, N] = A[M, K] @ B[K, N]
  uint total = pc.M * pc.N;
  if (gid >= total) return;
  uint m = gid / pc.N;
  uint n = gid - m * pc.N;
  float acc = 0.0f;
  for (uint k = 0u; k < pc.K; ++k) {
    acc += a_in[m * pc.K + k] * b_in[k * pc.N + n];
  }
  y_out[gid] = acc;
}

// ---------------------------------------------------------------------------
// 2. conn_kl (threadgroup size 64)
// ---------------------------------------------------------------------------
struct ConnPC {
  uint mode;
  uint B;
  uint NN;
  uint freeze_conn;
  uint off_cmu;
  uint off_clv;
  uint goff_cmu;
  uint goff_clv;
  float coupling_g;
  float kl_w;
};

kernel void conn_kl(
    device const float *params [[buffer(0)]],
    device const float *graph_f [[buffer(1)]],
    device const float *eps_conn [[buffer(2)]],
    device float *c_ep [[buffer(3)]],
    device float *z_conn [[buffer(4)]],
    device float *dc_ep [[buffer(5)]],
    device float *grads [[buffer(6)]],
    device float *kl_vec [[buffer(7)]],
    constant ConnPC &pc [[buffer(15)]],
    uint gid [[thread_position_in_grid]]) {
  if (pc.mode == 0u) {
    uint total = pc.B * pc.NN;
    if (gid >= total) return;
    uint b = gid / pc.NN;
    uint idx = gid - b * pc.NN;

    float c_anat = graph_f[idx];
    if (pc.freeze_conn != 0u) {
      c_ep[gid] = pc.coupling_g * c_anat;
      z_conn[gid] = 0.0f;
      if (b == 0u) kl_vec[idx] = 0.0f;
      return;
    }

    float mu = params[pc.off_cmu + idx];
    float lv_raw = params[pc.off_clv + idx];
    float lv = clamp(lv_raw, -12.0f, 2.0f);
    float st = exp(0.5f * lv);
    float z = mu + st * eps_conn[gid];
    z_conn[gid] = z;

    float m_new = graph_f[pc.NN + idx];
    float e_a = c_anat * exp(clamp(z, -10.0f, 4.0f));
    float e_n = m_new * exp(clamp(z, -12.0f, 2.0f));
    c_ep[gid] = pc.coupling_g * (e_a + e_n);

    if (b == 0u) {
      float act = graph_f[2u * pc.NN + idx];
      if (act > 0.0f) {
        float mu0 = graph_f[3u * pc.NN + idx];
        float iv0 = graph_f[4u * pc.NN + idx];
        float lv0 = graph_f[5u * pc.NN + idx];
        float diff = mu - mu0;
        kl_vec[idx] = act * 0.5f * ((exp(lv) + diff * diff) * iv0 - 1.0f - lv + lv0);
      } else {
        kl_vec[idx] = 0.0f;
      }
    }
    return;
  }

  uint idx = gid;
  if (idx >= pc.NN || pc.freeze_conn != 0u) return;
  float act = graph_f[2u * pc.NN + idx];
  if (act <= 0.0f) return;

  float c_anat = graph_f[idx];
  float m_new = graph_f[pc.NN + idx];
  float mu0 = graph_f[3u * pc.NN + idx];
  float iv0 = graph_f[4u * pc.NN + idx];
  float mu = params[pc.off_cmu + idx];
  float lv_raw = params[pc.off_clv + idx];
  float lv = clamp(lv_raw, -12.0f, 2.0f);
  float st = exp(0.5f * lv);
  float v = exp(lv);

  float kl_w_eff = pc.kl_w * act;
  float g_mu_acc = kl_w_eff * (mu - mu0) * iv0;
  float g_lv_acc = (lv_raw >= -12.0f && lv_raw <= 2.0f) ? (kl_w_eff * 0.5f * (v * iv0 - 1.0f)) : 0.0f;

  for (uint b = 0u; b < pc.B; ++b) {
    uint b_idx = b * pc.NN + idx;
    float dc = dc_ep[b_idx] * pc.coupling_g;
    float z = z_conn[b_idx];
    float dz = 0.0f;
    if (z >= -10.0f && z <= 4.0f) dz += dc * c_anat * exp(z);
    if (z >= -12.0f && z <= 2.0f) dz += dc * m_new * exp(z);
    g_mu_acc += dz;
    if (lv_raw >= -12.0f && lv_raw <= 2.0f) {
      g_lv_acc += dz * 0.5f * st * eps_conn[b_idx];
    }
    dc_ep[b_idx] = 0.0f;
  }

  if (pc.goff_cmu != 0xFFFFFFFFu) grads[pc.goff_cmu + idx] += g_mu_acc;
  if (pc.goff_clv != 0xFFFFFFFFu) grads[pc.goff_clv + idx] += g_lv_acc;
}

// ---------------------------------------------------------------------------
// 3. conv2d_3x3 (threadgroup size 64)
// ---------------------------------------------------------------------------
struct ConvPC {
  uint mode;
  uint B;
  uint H;
  uint W;
  uint Ci;
  uint Co;
  uint has_gain;
  uint off_w;
  uint off_b;
  uint goff_w;
  uint goff_b;
  uint x_base;
  uint y_base;
  uint gain_base;
};

kernel void conv2d_3x3(
    device const float *params [[buffer(0)]],
    device const float *x_in [[buffer(1)]],
    device float *y_out [[buffer(2)]],
    device const float *td_gain [[buffer(3)]],
    device const float *dy_in [[buffer(4)]],
    device float *dy_scr [[buffer(5)]],
    device float *dx_out [[buffer(6)]],
    device float *dgain_b [[buffer(7)]],
    device float *grads [[buffer(8)]],
    constant ConvPC &pc [[buffer(15)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint wg [[threadgroup_position_in_grid]]) {
  threadgroup float sh[64];
  uint HW = pc.H * pc.W;

  if (pc.mode == 0u) {
    uint total = pc.B * HW * pc.Co;
    if (gid >= total) return;
    uint co = gid % pc.Co;
    uint tmp = gid / pc.Co;
    uint ox = tmp % pc.W;
    tmp /= pc.W;
    uint oy = tmp % pc.H;
    uint b = tmp / pc.H;

    float acc = params[pc.off_b + co];
    uint xb_off = pc.x_base + b * HW * pc.Ci;
    for (uint ky = 0u; ky < 3u; ++ky) {
      int iy = int(oy) + int(ky) - 1;
      if (iy < 0 || iy >= int(pc.H)) continue;
      for (uint kx = 0u; kx < 3u; ++kx) {
        int ix = int(ox) + int(kx) - 1;
        if (ix < 0 || ix >= int(pc.W)) continue;
        uint xp = xb_off + (uint(iy) * pc.W + uint(ix)) * pc.Ci;
        uint k_base = (ky * 3u + kx) * pc.Ci;
        for (uint ci = 0u; ci < pc.Ci; ++ci) {
          acc += x_in[xp + ci] * params[pc.off_w + (k_base + ci) * pc.Co + co];
        }
      }
    }
    float v = max(acc, 0.0f);
    if (pc.has_gain != 0u) v *= td_gain[b * pc.gain_base + co];
    y_out[pc.y_base + gid] = v;
    return;
  }

  if (pc.mode == 1u) {
    uint total_wg = pc.B * pc.Co;
    if (wg >= total_wg) return;
    uint b = wg / pc.Co;
    uint co = wg - b * pc.Co;
    float gval = (pc.has_gain != 0u) ? td_gain[b * pc.gain_base + co] : 1.0f;

    float dg = 0.0f;
    for (uint p = lid; p < HW; p += 64u) {
      uint idx = (b * HW + p) * pc.Co + co;
      float yv = y_out[pc.y_base + idx];
      float dyv = dy_in[idx];
      if (yv > 0.0f) {
        if (pc.has_gain != 0u) {
          dg += dyv * (yv / gval);
          dy_scr[idx] = dyv * gval;
        } else {
          dy_scr[idx] = dyv;
        }
      } else {
        dy_scr[idx] = 0.0f;
      }
    }
    if (pc.has_gain != 0u) {
      sh[lid] = dg;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint st = 32u; st > 0u; st >>= 1u) {
        if (lid < st) sh[lid] += sh[lid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (lid == 0u) dgain_b[b * pc.Co + co] = sh[0];
    }
    return;
  }

  if (pc.mode == 2u) {
    uint total = pc.B * HW * pc.Ci;
    if (gid >= total) return;
    uint ci = gid % pc.Ci;
    uint tmp = gid / pc.Ci;
    uint ix = tmp % pc.W;
    tmp /= pc.W;
    uint iy = tmp % pc.H;
    uint b = tmp / pc.H;

    uint dyb_off = b * HW * pc.Co;
    float acc = 0.0f;
    for (uint ky = 0u; ky < 3u; ++ky) {
      int oy = int(iy) + 1 - int(ky);
      if (oy < 0 || oy >= int(pc.H)) continue;
      for (uint kx = 0u; kx < 3u; ++kx) {
        int ox = int(ix) + 1 - int(kx);
        if (ox < 0 || ox >= int(pc.W)) continue;
        uint dyp = dyb_off + (uint(oy) * pc.W + uint(ox)) * pc.Co;
        uint k_base = ((ky * 3u + kx) * pc.Ci + ci) * pc.Co;
        for (uint co = 0u; co < pc.Co; ++co) {
          acc += dy_scr[dyp + co] * params[pc.off_w + k_base + co];
        }
      }
    }
    dx_out[gid] = acc;
    return;
  }

  uint n_w = 9u * pc.Ci * pc.Co;
  uint n_tot = n_w + pc.Co;
  if (wg >= n_tot) return;
  uint BHW = pc.B * HW;
  float acc = 0.0f;
  if (wg < n_w) {
    uint co = wg % pc.Co;
    uint rem = wg / pc.Co;
    uint ci = rem % pc.Ci;
    rem /= pc.Ci;
    uint kx = rem % 3u;
    uint ky = rem / 3u;
    for (uint m = lid; m < BHW; m += 64u) {
      uint b = m / HW;
      uint p = m - b * HW;
      uint oy = p / pc.W;
      uint ox = p - oy * pc.W;
      int iy = int(oy) + int(ky) - 1;
      int ix = int(ox) + int(kx) - 1;
      if (iy >= 0 && iy < int(pc.H) && ix >= 0 && ix < int(pc.W)) {
        float xv = x_in[pc.x_base + (b * HW + uint(iy) * pc.W + uint(ix)) * pc.Ci + ci];
        float dyv = dy_scr[(b * HW + p) * pc.Co + co];
        acc += xv * dyv;
      }
    }
  } else {
    uint co = wg - n_w;
    for (uint m = lid; m < BHW; m += 64u) {
      acc += dy_scr[m * pc.Co + co];
    }
  }
  sh[lid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = 32u; st > 0u; st >>= 1u) {
    if (lid < st) sh[lid] += sh[lid + st];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lid == 0u) {
    if (wg < n_w) {
      if (pc.goff_w != 0xFFFFFFFFu) grads[pc.goff_w + wg] += sh[0];
    } else {
      if (pc.goff_b != 0xFFFFFFFFu) grads[pc.goff_b + (wg - n_w)] += sh[0];
    }
  }
}

// ---------------------------------------------------------------------------
// 4. maxpool2x2 (threadgroup size 64)
// ---------------------------------------------------------------------------
struct MpPC {
  uint mode;
  uint B;
  uint H;
  uint W;
  uint C;
  uint x_base;
  uint y_base;
  uint win_base;
};

kernel void maxpool2x2(
    device const float *x_in [[buffer(0)]],
    device float *y_out [[buffer(1)]],
    device uint *win_out [[buffer(2)]],
    device const float *dy_in [[buffer(3)]],
    device float *dx_out [[buffer(4)]],
    constant MpPC &pc [[buffer(15)]],
    uint gid [[thread_position_in_grid]]) {
  uint H2 = pc.H >> 1u;
  uint W2 = pc.W >> 1u;
  uint total = pc.B * H2 * W2 * pc.C;
  if (gid >= total) return;

  uint c = gid % pc.C;
  uint tmp = gid / pc.C;
  uint ox = tmp % W2;
  tmp /= W2;
  uint oy = tmp % H2;
  uint b = tmp / H2;

  uint ix0 = 2u * ox;
  uint iy0 = 2u * oy;
  uint b_off = b * pc.H * pc.W * pc.C;
  uint i00 = pc.x_base + b_off + (iy0 * pc.W + ix0) * pc.C + c;
  uint i01 = pc.x_base + b_off + (iy0 * pc.W + (ix0 + 1u)) * pc.C + c;
  uint i10 = pc.x_base + b_off + ((iy0 + 1u) * pc.W + ix0) * pc.C + c;
  uint i11 = pc.x_base + b_off + ((iy0 + 1u) * pc.W + (ix0 + 1u)) * pc.C + c;

  if (pc.mode == 0u) {
    float v00 = x_in[i00];
    float v01 = x_in[i01];
    float v10 = x_in[i10];
    float v11 = x_in[i11];
    float best = v00;
    uint bw = 0u;
    if (v01 > best) { best = v01; bw = 1u; }
    if (v10 > best) { best = v10; bw = 2u; }
    if (v11 > best) { best = v11; bw = 3u; }
    y_out[pc.y_base + gid] = best;
    win_out[pc.win_base + gid] = bw;
  } else {
    float dy = dy_in[gid];
    uint bw = win_out[pc.win_base + gid];
    dx_out[i00] = (bw == 0u) ? dy : 0.0f;
    dx_out[i01] = (bw == 1u) ? dy : 0.0f;
    dx_out[i10] = (bw == 2u) ? dy : 0.0f;
    dx_out[i11] = (bw == 3u) ? dy : 0.0f;
  }
}

// ---------------------------------------------------------------------------
// 5. fovea_pool_ln (threadgroup size 64)
// ---------------------------------------------------------------------------
struct FovPC {
  uint mode;
  uint B;
  uint HW2;
  uint P2;
  uint C2;
  uint D;
  uint use_td;
  uint fov_stride;
  uint sens_stride;
  uint n_tasks;
  uint off_te;
  uint off_cfw;
  uint off_cfb;
  uint off_fow;
  uint off_fob;
  uint off_flng;
  uint off_flnb;
  uint sgoff_fow;
  uint sgoff_fob;
  uint sgoff_flng;
  uint sgoff_flnb;
  uint sgoff_cfw;
  uint sgoff_cfb;
  uint sgoff_te;
};

kernel void fovea_pool_ln(
    device const float *params [[buffer(0)]],
    device const float *ep_f [[buffer(1)]],
    device const float *c2_y [[buffer(2)]],
    device float *fov_work [[buffer(3)]],
    device float *fov_out [[buffer(4)]],
    device float *dc2_y [[buffer(5)]],
    device const float *d_in [[buffer(6)]],
    device float *sens_b_grads [[buffer(7)]],
    constant FovPC &pc [[buffer(15)]],
    uint b [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
  threadgroup float sh_r[64];
  threadgroup float sh_r2[64];
  threadgroup float sh_ff[256];
  threadgroup float sh_d[128];

  if (b >= pc.B) return;

  uint tid_b = uint(ep_f[b * 12u + 0u] + 0.5f);
  bool valid_tid = (tid_b < pc.n_tasks);
  float cue_scale = ep_f[b * 12u + 3u];
  float fpres = ep_f[b * 12u + 4u];
  uint fbase = b * pc.fov_stride;
  uint sbase = b * pc.sens_stride;

  if (pc.mode == 2u) {
    if (pc.use_td == 0u) return;
    for (uint d = lid; d < pc.D; d += 64u) {
      sh_d[d] = valid_tid ? (cue_scale * params[pc.off_te + tid_b * pc.D + d]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < pc.C2) {
      float acc = params[pc.off_cfb + lid];
      for (uint d = 0u; d < pc.D; ++d) {
        acc += sh_d[d] * params[pc.off_cfw + d * pc.C2 + lid];
      }
      fov_work[fbase + lid] = 1.0f + tanh(acc);
    }
    return;
  }

  if (pc.mode == 3u) {
    if (pc.use_td == 0u) return;
    float d_fg_pre = 0.0f;
    if (lid < pc.C2) {
      float tdg = fov_work[fbase + lid];
      float th = tdg - 1.0f;
      d_fg_pre = d_in[b * pc.C2 + lid] * (1.0f - th * th);
      sh_ff[lid] = d_fg_pre;
      sens_b_grads[sbase + pc.sgoff_cfb + lid] += d_fg_pre;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = lid; d < pc.D; d += 64u) {
      float tf_d = valid_tid ? (cue_scale * params[pc.off_te + tid_b * pc.D + d]) : 0.0f;
      float d_tf = 0.0f;
      for (uint c = 0u; c < pc.C2; ++c) {
        float g = sh_ff[c];
        sens_b_grads[sbase + pc.sgoff_cfw + d * pc.C2 + c] += tf_d * g;
        d_tf += g * params[pc.off_cfw + d * pc.C2 + c];
      }
      if (valid_tid) {
        sens_b_grads[sbase + pc.sgoff_te + tid_b * pc.D + d] += d_tf * cue_scale;
      }
    }
    return;
  }

  uint off_feat = fbase + 2u * pc.C2;
  uint off_probs = fbase + 6u * pc.C2;
  uint off_xn = off_probs + pc.HW2 * pc.C2;
  uint off_is = off_xn + pc.D;
  uint off_pre = off_is + 1u;

  float inv_hw2 = 1.0f / float(pc.HW2);
  float denom_g = float(pc.P2 - 1u) + 1e-6f;

  if (pc.mode == 0u) {
    if (lid < pc.C2) {
      float mx = -1e30f;
      float mean_c = 0.0f;
      uint cmax = 0u;
      for (uint p = 0u; p < pc.HW2; ++p) {
        float v = c2_y[(b * pc.HW2 + p) * pc.C2 + lid];
        if (v > mx) { mx = v; cmax = p; }
        mean_c += v;
      }
      float se = 0.0f;
      for (uint p = 0u; p < pc.HW2; ++p) {
        float ev = exp(c2_y[(b * pc.HW2 + p) * pc.C2 + lid] - mx);
        fov_work[off_probs + p * pc.C2 + lid] = ev;
        se += ev;
      }
      float inv_se = 1.0f / (se + 1e-12f);
      float ex = 0.0f, ey = 0.0f;
      for (uint p = 0u; p < pc.HW2; ++p) {
        uint py = p / pc.P2;
        uint px = p - py * pc.P2;
        float gx = (float(px) / denom_g) * 2.0f - 1.0f;
        float gy = (float(py) / denom_g) * 2.0f - 1.0f;
        float pr = fov_work[off_probs + p * pc.C2 + lid] * inv_se;
        fov_work[off_probs + p * pc.C2 + lid] = pr;
        ex += pr * gx;
        ey += pr * gy;
      }
      fov_work[fbase + pc.C2 + lid] = float(cmax);
      sh_ff[0u * pc.C2 + lid] = ex;
      sh_ff[1u * pc.C2 + lid] = ey;
      sh_ff[2u * pc.C2 + lid] = mx;
      sh_ff[3u * pc.C2 + lid] = mean_c * inv_hw2;
      fov_work[off_feat + 0u * pc.C2 + lid] = ex;
      fov_work[off_feat + 1u * pc.C2 + lid] = ey;
      fov_work[off_feat + 2u * pc.C2 + lid] = mx;
      fov_work[off_feat + 3u * pc.C2 + lid] = mean_c * inv_hw2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tmp_d = 0.0f;
    if (lid < pc.D) {
      float acc = params[pc.off_fob + lid];
      uint n_ff = 4u * pc.C2;
      for (uint k = 0u; k < n_ff; ++k) {
        acc += sh_ff[k] * params[pc.off_fow + k * pc.D + lid];
      }
      tmp_d = acc;
      sh_r[lid] = acc;
    } else {
      sh_r[lid] = 0.0f;
    }
    float tmp_d1 = 0.0f;
    if (lid + 64u < pc.D) {
      float acc1 = params[pc.off_fob + lid + 64u];
      uint n_ff = 4u * pc.C2;
      for (uint k = 0u; k < n_ff; ++k) {
        acc1 += sh_ff[k] * params[pc.off_fow + k * pc.D + lid + 64u];
      }
      tmp_d1 = acc1;
      sh_r[lid] += acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 32u; st > 0u; st >>= 1u) {
      if (lid < st) sh_r[lid] += sh_r[lid + st];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = sh_r[0] / float(pc.D);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vs = 0.0f;
    if (lid < pc.D) {
      float d0 = tmp_d - mean;
      vs += d0 * d0;
    }
    if (lid + 64u < pc.D) {
      float d1 = tmp_d1 - mean;
      vs += d1 * d1;
    }
    sh_r[lid] = vs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 32u; st > 0u; st >>= 1u) {
      if (lid < st) sh_r[lid] += sh_r[lid + st];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_s = rsqrt(sh_r[0] / float(pc.D) + 1e-5f);
    if (lid == 0u) fov_work[off_is] = inv_s;

    if (lid < pc.D) {
      float xn = (tmp_d - mean) * inv_s;
      float pre = xn * params[pc.off_flng + lid] + params[pc.off_flnb + lid];
      fov_work[off_xn + lid] = xn;
      fov_work[off_pre + lid] = pre;
      fov_out[b * pc.D + lid] = tanh(pre) * fpres;
    }
    if (lid + 64u < pc.D) {
      uint d = lid + 64u;
      float xn = (tmp_d1 - mean) * inv_s;
      float pre = xn * params[pc.off_flng + d] + params[pc.off_flnb + d];
      fov_work[off_xn + d] = xn;
      fov_work[off_pre + d] = pre;
      fov_out[b * pc.D + d] = tanh(pre) * fpres;
    }
    return;
  }

  float inv_s = fov_work[off_is];
  float sg = 0.0f, sgxn = 0.0f;
  float dp0 = 0.0f, dp1 = 0.0f, xn0 = 0.0f, xn1 = 0.0f;
  if (lid < pc.D) {
    float th = tanh(fov_work[off_pre + lid]);
    dp0 = d_in[b * pc.D + lid] * fpres * (1.0f - th * th);
    xn0 = fov_work[off_xn + lid];
    sens_b_grads[sbase + pc.sgoff_flng + lid] += dp0 * xn0;
    sens_b_grads[sbase + pc.sgoff_flnb + lid] += dp0;
    float g = dp0 * params[pc.off_flng + lid];
    sg += g;
    sgxn += g * xn0;
  }
  if (lid + 64u < pc.D) {
    uint d = lid + 64u;
    float th = tanh(fov_work[off_pre + d]);
    dp1 = d_in[b * pc.D + d] * fpres * (1.0f - th * th);
    xn1 = fov_work[off_xn + d];
    sens_b_grads[sbase + pc.sgoff_flng + d] += dp1 * xn1;
    sens_b_grads[sbase + pc.sgoff_flnb + d] += dp1;
    float g = dp1 * params[pc.off_flng + d];
    sg += g;
    sgxn += g * xn1;
  }
  sh_r[lid] = sg;
  sh_r2[lid] = sgxn;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = 32u; st > 0u; st >>= 1u) {
    if (lid < st) {
      sh_r[lid] += sh_r[lid + st];
      sh_r2[lid] += sh_r2[lid + st];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float sum_g = sh_r[0];
  float sum_gxn = sh_r2[0];
  float inv_d = 1.0f / float(pc.D);

  if (lid < pc.D) {
    float g = dp0 * params[pc.off_flng + lid];
    float dlin = inv_s * (g - inv_d * (sum_g + xn0 * sum_gxn));
    sh_d[lid] = dlin;
    sens_b_grads[sbase + pc.sgoff_fob + lid] += dlin;
  }
  if (lid + 64u < pc.D) {
    uint d = lid + 64u;
    float g = dp1 * params[pc.off_flng + d];
    float dlin = inv_s * (g - inv_d * (sum_g + xn1 * sum_gxn));
    sh_d[d] = dlin;
    sens_b_grads[sbase + pc.sgoff_fob + d] += dlin;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint n_ff = 4u * pc.C2;
  for (uint k = lid; k < n_ff; k += 64u) {
    float fk = fov_work[off_feat + k];
    float dff_k = 0.0f;
    for (uint d = 0u; d < pc.D; ++d) {
      float dl = sh_d[d];
      sens_b_grads[sbase + pc.sgoff_fow + k * pc.D + d] += fk * dl;
      dff_k += params[pc.off_fow + k * pc.D + d] * dl;
    }
    sh_ff[k] = dff_k;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lid < pc.C2) {
    float dex = sh_ff[0u * pc.C2 + lid];
    float dey = sh_ff[1u * pc.C2 + lid];
    float dmx = sh_ff[2u * pc.C2 + lid];
    float dmn = sh_ff[3u * pc.C2 + lid];
    uint cmax = uint(fov_work[fbase + pc.C2 + lid] + 0.5f);

    float sum_dp = 0.0f;
    for (uint p = 0u; p < pc.HW2; ++p) {
      uint py = p / pc.P2;
      uint px = p - py * pc.P2;
      float gx = (float(px) / denom_g) * 2.0f - 1.0f;
      float gy = (float(py) / denom_g) * 2.0f - 1.0f;
      float pr = fov_work[off_probs + p * pc.C2 + lid];
      sum_dp += (dex * gx + dey * gy) * pr;
    }
    for (uint p = 0u; p < pc.HW2; ++p) {
      uint py = p / pc.P2;
      uint px = p - py * pc.P2;
      float gx = (float(px) / denom_g) * 2.0f - 1.0f;
      float gy = (float(py) / denom_g) * 2.0f - 1.0f;
      float pr = fov_work[off_probs + p * pc.C2 + lid];
      float dv = pr * ((dex * gx + dey * gy) - sum_dp) + dmn * inv_hw2;
      if (p == cmax) dv += dmx;
      dc2_y[(b * pc.HW2 + p) * pc.C2 + lid] = dv;
    }
  }
}

// ---------------------------------------------------------------------------
// 6. periph_scatter (threadgroup size 64)
// ---------------------------------------------------------------------------
struct PerPC {
  uint flags;
  uint B;
  uint N;
  uint D;
  uint GG;
  uint cp_in;
  uint pc_ch;
  uint n_tasks;
  uint per_in_stride;
  uint per_work_stride;
  uint sens_stride;
  uint off_te;
  uint off_pew;
  uint off_peb;
  uint off_pcw;
  uint off_pcb;
  uint off_pow;
  uint off_pob;
  uint off_plng;
  uint off_plnb;
  uint off_cpw;
  uint off_cpb;
  uint sgoff_pew;
  uint sgoff_pcw;
  uint sgoff_pow;
  uint sgoff_plng;
  uint sgoff_cpw;
  uint sgoff_te;
  uint roi_pack_r;
  uint roi_pack_l;
};

static inline float sigmoid_f(float x) {
  return (x >= 0.0f) ? (1.0f / (1.0f + exp(-x))) : (exp(x) / (1.0f + exp(x)));
}

kernel void periph_scatter(
    device const float *params [[buffer(0)]],
    device const float *ep_f [[buffer(1)]],
    device const float *per_in_mask [[buffer(2)]],
    device float *per_work [[buffer(3)]],
    device float *fov_out [[buffer(4)]],
    device float *core_in [[buffer(5)]],
    device const float *d_core_in [[buffer(6)]],
    device float *sens_b_grads [[buffer(7)]],
    constant PerPC &pc [[buffer(15)]],
    uint b [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
  threadgroup float sh_r[64];
  threadgroup float sh_r2[64];
  threadgroup float sh_tf[128];
  threadgroup float sh_d[128];
  threadgroup float sh_dl[128];
  threadgroup float sh_pool[128];
  threadgroup float sh_gain[64];

  if (b >= pc.B) return;

  bool is_bwd    = (pc.flags & 1u) != 0u;
  bool use_td    = (pc.flags & 2u) != 0u;
  bool bilat     = (pc.flags & 4u) != 0u;
  bool sym_motor = (pc.flags & 8u) != 0u;
  uint nb = bilat ? 2u : 1u;

  uint tid_b = uint(ep_f[b * 12u + 0u] + 0.5f);
  bool valid_tid = (tid_b < pc.n_tasks);
  float px = ep_f[b * 12u + 1u];
  float cue_scale = ep_f[b * 12u + 3u];

  uint pib = b * pc.per_in_stride;
  uint pwb = b * pc.per_work_stride;
  uint sb = b * pc.sens_stride;
  uint bi_in_stride = pc.GG * (pc.cp_in + 1u);
  uint bi_wk_stride = pc.GG * pc.pc_ch + 4u * pc.pc_ch + 2u * pc.D + 1u;

  if (lid < pc.D) sh_tf[lid] = valid_tid ? (cue_scale * params[pc.off_te + tid_b * pc.D + lid]) : 0.0f;
  if (lid + 64u < pc.D) sh_tf[lid + 64u] = valid_tid ? (cue_scale * params[pc.off_te + tid_b * pc.D + lid + 64u]) : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint r_v1 = ((pc.roi_pack_r & (1u << 30u)) != 0u) ? (pc.roi_pack_r & 0x3FFu) : 35u;
  uint r_pc = ((pc.roi_pack_r & (1u << 30u)) != 0u) ? ((pc.roi_pack_r >> 10u) & 0x3FFu) : 14u;
  uint r_pf = ((pc.roi_pack_r & (1u << 30u)) != 0u) ? ((pc.roi_pack_r >> 20u) & 0x3FFu) : 18u;
  uint l_v1 = ((pc.roi_pack_l & (1u << 30u)) != 0u) ? (pc.roi_pack_l & 0x3FFu) : 73u;
  uint l_pc = ((pc.roi_pack_l & (1u << 30u)) != 0u) ? ((pc.roi_pack_l >> 10u) & 0x3FFu) : 52u;
  uint l_pf = ((pc.roi_pack_l & (1u << 30u)) != 0u) ? ((pc.roi_pack_l >> 20u) & 0x3FFu) : 56u;

  if (!is_bwd) {
    float py = ep_f[b * 12u + 2u];
    for (uint pass = 0u; pass < 2u; ++pass) {
      uint d = lid + pass * 64u;
      if (d < pc.D) {
        float w0 = params[pc.off_pew + d];
        float w1 = params[pc.off_pew + pc.D + d];
        float pb = params[pc.off_peb + d];
        float pr = px * w0 + py * w1 + pb;
        per_work[pwb + d] = pr;
        sh_d[d] = 0.35f * tanh(pr);
        if (bilat && sym_motor) {
          float pr_l = (-px) * w0 + py * w1 + pb;
          per_work[pwb + pc.D + d] = pr_l;
          sh_dl[d] = 0.35f * tanh(pr_l);
        }
      }
    }

    uint cbase = b * pc.N * pc.D;
    uint ND = pc.N * pc.D;
    for (uint i = lid; i < ND; i += 64u) core_in[cbase + i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float per_o[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    for (uint bi = 0u; bi < nb; ++bi) {
      uint ibase = pib + bi * bi_in_stride;
      uint wbase = pwb + 2u * pc.D + bi * bi_wk_stride;
      float per_pres = ep_f[b * 12u + 5u + bi];
      float inv_sum = ep_f[b * 12u + 7u + bi];

      uint o_h1 = wbase;
      uint o_mid = o_h1 + pc.GG * pc.pc_ch;
      uint o_td = o_mid + pc.pc_ch;
      uint o_pool = o_td + pc.pc_ch;
      uint o_xn = o_pool + 2u * pc.pc_ch;
      uint o_is = o_xn + pc.D;
      uint o_pre = o_is + 1u;

      if (use_td && lid < pc.pc_ch) {
        float acc = params[pc.off_cpb + lid];
        for (uint d = 0u; d < pc.D; ++d) {
          acc += sh_tf[d] * params[pc.off_cpw + d * pc.pc_ch + lid];
        }
        float tg = 1.0f + tanh(acc);
        sh_gain[lid] = tg;
        per_work[o_td + lid] = tg;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (lid < pc.pc_ch) {
        float ps = 0.0f, pmx = -1e30f;
        uint pmid = 0u;
        float gn = use_td ? sh_gain[lid] : 1.0f;
        for (uint g = 0u; g < pc.GG; ++g) {
          float acc = params[pc.off_pcb + lid];
          uint xin_off = ibase + g * pc.cp_in;
          for (uint i = 0u; i < pc.cp_in; ++i) {
            acc += per_in_mask[xin_off + i] * params[pc.off_pcw + i * pc.pc_ch + lid];
          }
          float msk = per_in_mask[ibase + pc.GG * pc.cp_in + g];
          float v = max(acc, 0.0f) * gn * msk;
          per_work[o_h1 + g * pc.pc_ch + lid] = v;
          ps += v;
          if (v > pmx) { pmx = v; pmid = g; }
        }
        float av = ps * inv_sum;
        per_work[o_mid + lid] = float(pmid);
        sh_pool[lid] = av;
        sh_pool[pc.pc_ch + lid] = pmx;
        per_work[o_pool + lid] = av;
        per_work[o_pool + pc.pc_ch + lid] = pmx;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      uint n_p2 = 2u * pc.pc_ch;
      float td0 = 0.0f, td1 = 0.0f;
      if (lid < pc.D) {
        float acc = params[pc.off_pob + lid];
        for (uint k = 0u; k < n_p2; ++k) acc += sh_pool[k] * params[pc.off_pow + k * pc.D + lid];
        td0 = acc;
        sh_r[lid] = acc;
      } else {
        sh_r[lid] = 0.0f;
      }
      if (lid + 64u < pc.D) {
        float acc1 = params[pc.off_pob + lid + 64u];
        for (uint k = 0u; k < n_p2; ++k) acc1 += sh_pool[k] * params[pc.off_pow + k * pc.D + lid + 64u];
        td1 = acc1;
        sh_r[lid] += acc1;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint st = 32u; st > 0u; st >>= 1u) {
        if (lid < st) sh_r[lid] += sh_r[lid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      float mean = sh_r[0] / float(pc.D);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      float vs = 0.0f;
      if (lid < pc.D) { float d0 = td0 - mean; vs += d0 * d0; }
      if (lid + 64u < pc.D) { float d1 = td1 - mean; vs += d1 * d1; }
      sh_r[lid] = vs;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint st = 32u; st > 0u; st >>= 1u) {
        if (lid < st) sh_r[lid] += sh_r[lid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      float inv_s = rsqrt(sh_r[0] / float(pc.D) + 1e-5f);
      if (lid == 0u) per_work[o_is] = inv_s;

      if (lid < pc.D) {
        float xn = (td0 - mean) * inv_s;
        float pre = xn * params[pc.off_plng + lid] + params[pc.off_plnb + lid];
        per_work[o_xn + lid] = xn;
        per_work[o_pre + lid] = pre;
        per_o[bi][0] = tanh(pre) * per_pres;
      }
      if (lid + 64u < pc.D) {
        uint d = lid + 64u;
        float xn = (td1 - mean) * inv_s;
        float pre = xn * params[pc.off_plng + d] + params[pc.off_plnb + d];
        per_work[o_xn + d] = xn;
        per_work[o_pre + d] = pre;
        per_o[bi][1] = tanh(pre) * per_pres;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float wfr = bilat ? sigmoid_f(-px / 0.15f) : 1.0f;
    float wfl = bilat ? sigmoid_f(+px / 0.15f) : 0.0f;
    for (uint pass = 0u; pass < 2u; ++pass) {
      uint d = lid + pass * 64u;
      if (d < pc.D) {
        float fv_r = fov_out[b * pc.D + d];
        core_in[cbase + r_v1 * pc.D + d] = wfr * fv_r + per_o[0][pass];
        core_in[cbase + r_pc * pc.D + d] = sh_d[d];
        core_in[cbase + r_pf * pc.D + d] = sh_tf[d];
        if (bilat) {
          float fv_l = sym_motor ? fov_out[(pc.B + b) * pc.D + d] : fv_r;
          core_in[cbase + l_v1 * pc.D + d] = wfl * fv_l + per_o[1][pass];
          core_in[cbase + l_pc * pc.D + d] = sym_motor ? sh_dl[d] : sh_d[d];
          core_in[cbase + l_pf * pc.D + d] = sh_tf[d];
        }
      }
    }
    return;
  }

  float py = ep_f[b * 12u + 2u];
  float wfr = bilat ? sigmoid_f(-px / 0.15f) : 1.0f;
  float wfl = bilat ? sigmoid_f(+px / 0.15f) : 0.0f;
  uint dc_base = b * pc.N * pc.D;

  uint sgoff_peb = pc.sgoff_pew + 2u * pc.D;
  uint sgoff_pcb = pc.sgoff_pcw + pc.cp_in * pc.pc_ch;
  uint sgoff_pob = pc.sgoff_pow + 2u * pc.pc_ch * pc.D;
  uint sgoff_plnb = pc.sgoff_plng + pc.D;
  uint sgoff_cpb = pc.sgoff_cpw + pc.D * pc.pc_ch;

  float d_tf0 = 0.0f, d_tf1 = 0.0f;
  for (uint pass = 0u; pass < 2u; ++pass) {
    uint d = lid + pass * 64u;
    if (d < pc.D) {
      float drv1 = d_core_in[dc_base + r_v1 * pc.D + d];
      float drpc = d_core_in[dc_base + r_pc * pc.D + d];
      float drpf = d_core_in[dc_base + r_pf * pc.D + d];
      float dlv1 = bilat ? d_core_in[dc_base + l_v1 * pc.D + d] : 0.0f;
      float dlpc = bilat ? d_core_in[dc_base + l_pc * pc.D + d] : 0.0f;
      float dlpf = bilat ? d_core_in[dc_base + l_pf * pc.D + d] : 0.0f;

      if (bilat && sym_motor) {
        fov_out[b * pc.D + d] = wfr * drv1;
        fov_out[(pc.B + b) * pc.D + d] = wfl * dlv1;
        float thr = tanh(per_work[pwb + d]);
        float thl = tanh(per_work[pwb + pc.D + d]);
        float dpr = drpc * 0.35f * (1.0f - thr * thr);
        float dpl = dlpc * 0.35f * (1.0f - thl * thl);
        sens_b_grads[sb + pc.sgoff_pew + 0u * pc.D + d] += px * (dpr - dpl);
        sens_b_grads[sb + pc.sgoff_pew + 1u * pc.D + d] += py * (dpr + dpl);
        sens_b_grads[sb + sgoff_peb + d] += dpr + dpl;
      } else {
        fov_out[b * pc.D + d] = bilat ? (wfr * drv1 + wfl * dlv1) : drv1;
        float th = tanh(per_work[pwb + d]);
        float dp_raw = (drpc + dlpc) * 0.35f * (1.0f - th * th);
        sens_b_grads[sb + pc.sgoff_pew + 0u * pc.D + d] += px * dp_raw;
        sens_b_grads[sb + pc.sgoff_pew + 1u * pc.D + d] += py * dp_raw;
        sens_b_grads[sb + sgoff_peb + d] += dp_raw;
      }
      if (pass == 0u) d_tf0 = drpf + dlpf;
      else d_tf1 = drpf + dlpf;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint bi = 0u; bi < nb; ++bi) {
    uint ibase = pib + bi * bi_in_stride;
    uint wbase = pwb + 2u * pc.D + bi * bi_wk_stride;
    float per_pres = ep_f[b * 12u + 5u + bi];
    float inv_sum = ep_f[b * 12u + 7u + bi];
    uint roi_v1 = (bi == 0u) ? r_v1 : l_v1;

    uint o_h1 = wbase;
    uint o_mid = o_h1 + pc.GG * pc.pc_ch;
    uint o_td = o_mid + pc.pc_ch;
    uint o_pool = o_td + pc.pc_ch;
    uint o_xn = o_pool + 2u * pc.pc_ch;
    uint o_is = o_xn + pc.D;
    uint o_pre = o_is + 1u;

    float inv_s = per_work[o_is];
    float sg = 0.0f, sgxn = 0.0f;
    float dp0 = 0.0f, dp1 = 0.0f, xn0 = 0.0f, xn1 = 0.0f;
    if (lid < pc.D) {
      float th = tanh(per_work[o_pre + lid]);
      dp0 = d_core_in[dc_base + roi_v1 * pc.D + lid] * per_pres * (1.0f - th * th);
      xn0 = per_work[o_xn + lid];
      sens_b_grads[sb + pc.sgoff_plng + lid] += dp0 * xn0;
      sens_b_grads[sb + sgoff_plnb + lid] += dp0;
      float g = dp0 * params[pc.off_plng + lid];
      sg += g;
      sgxn += g * xn0;
    }
    if (lid + 64u < pc.D) {
      uint d = lid + 64u;
      float th = tanh(per_work[o_pre + d]);
      dp1 = d_core_in[dc_base + roi_v1 * pc.D + d] * per_pres * (1.0f - th * th);
      xn1 = per_work[o_xn + d];
      sens_b_grads[sb + pc.sgoff_plng + d] += dp1 * xn1;
      sens_b_grads[sb + sgoff_plnb + d] += dp1;
      float g = dp1 * params[pc.off_plng + d];
      sg += g;
      sgxn += g * xn1;
    }
    sh_r[lid] = sg;
    sh_r2[lid] = sgxn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 32u; st > 0u; st >>= 1u) {
      if (lid < st) {
        sh_r[lid] += sh_r[lid + st];
        sh_r2[lid] += sh_r2[lid + st];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum_g = sh_r[0];
    float sum_gxn = sh_r2[0];
    float inv_d = 1.0f / float(pc.D);

    if (lid < pc.D) {
      float dlin = inv_s * (dp0 * params[pc.off_plng + lid] - inv_d * (sum_g + xn0 * sum_gxn));
      sh_d[lid] = dlin;
      sens_b_grads[sb + sgoff_pob + lid] += dlin;
    }
    if (lid + 64u < pc.D) {
      uint d = lid + 64u;
      float dlin = inv_s * (dp1 * params[pc.off_plng + d] - inv_d * (sum_g + xn1 * sum_gxn));
      sh_d[d] = dlin;
      sens_b_grads[sb + sgoff_pob + d] += dlin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_p2 = 2u * pc.pc_ch;
    for (uint k = lid; k < n_p2; k += 64u) {
      float pk = per_work[o_pool + k];
      float dpk = 0.0f;
      for (uint d = 0u; d < pc.D; ++d) {
        float dl = sh_d[d];
        sens_b_grads[sb + pc.sgoff_pow + k * pc.D + d] += pk * dl;
        dpk += params[pc.off_pow + k * pc.D + d] * dl;
      }
      sh_pool[k] = dpk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < pc.pc_ch) {
      float dp_avg = sh_pool[lid];
      float dp_max = sh_pool[pc.pc_ch + lid];
      uint pmid = uint(per_work[o_mid + lid] + 0.5f);
      float tdg = use_td ? per_work[o_td + lid] : 1.0f;

      float d_pg = 0.0f;
      float g_pcb = 0.0f;
      for (uint g = 0u; g < pc.GG; ++g) {
        float msk = per_in_mask[ibase + pc.GG * pc.cp_in + g];
        float yh = per_work[o_h1 + g * pc.pc_ch + lid];
        if (yh > 0.0f && msk > 0.0f) {
          float gm = dp_avg * inv_sum + ((g == pmid) ? dp_max : 0.0f);
          float gpost = gm * msk;
          if (use_td) {
            d_pg += gpost * (yh / (tdg * msk));
            gpost *= tdg;
          }
          g_pcb += gpost;
          uint xin_off = ibase + g * pc.cp_in;
          for (uint i = 0u; i < pc.cp_in; ++i) {
            sens_b_grads[sb + pc.sgoff_pcw + i * pc.pc_ch + lid] += per_in_mask[xin_off + i] * gpost;
          }
        }
      }
      sens_b_grads[sb + sgoff_pcb + lid] += g_pcb;
      if (use_td) {
        float th_g = tdg - 1.0f;
        float dpg_pre = d_pg * (1.0f - th_g * th_g);
        sh_gain[lid] = dpg_pre;
        sens_b_grads[sb + sgoff_cpb + lid] += dpg_pre;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (use_td) {
      for (uint pass = 0u; pass < 2u; ++pass) {
        uint d = lid + pass * 64u;
        if (d < pc.D) {
          float dt_add = 0.0f;
          float tfd = sh_tf[d];
          for (uint c = 0u; c < pc.pc_ch; ++c) {
            float g = sh_gain[c];
            sens_b_grads[sb + pc.sgoff_cpw + d * pc.pc_ch + c] += tfd * g;
            dt_add += g * params[pc.off_cpw + d * pc.pc_ch + c];
          }
          if (pass == 0u) d_tf0 += dt_add;
          else d_tf1 += dt_add;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (valid_tid) {
    if (lid < pc.D) sens_b_grads[sb + pc.sgoff_te + tid_b * pc.D + lid] += d_tf0 * cue_scale;
    if (lid + 64u < pc.D) sens_b_grads[sb + pc.sgoff_te + tid_b * pc.D + lid + 64u] += d_tf1 * cue_scale;
  }
}

// ---------------------------------------------------------------------------
// 7. cort_step_part1 (threadgroup size 64)
// ---------------------------------------------------------------------------
struct P1PC {
  uint mode;
  uint flags;
  uint B;
  uint N;
  uint H;
  uint dk;
  uint dv;
  uint D;
  uint max_lag;
  uint gstep;
  uint ks;
  uint nnz;
  float input_sat;
};

static inline float apply_act(float z, uint kind) {
  if (kind == 0u) return max(z, 0.0f);
  if (kind == 1u) return (z >= 0.0f) ? (z + 1.0f) : exp(z);
  if (kind == 3u) return tanh(z);
  return z;
}

kernel void cort_step_part1(
    device const float *params [[buffer(0)]],
    device const float *A_h [[buffer(1)]],
    device const uint *cort_u [[buffer(2)]],
    device const float *c_or_csrw [[buffer(3)]],
    device const float *core_in [[buffer(4)]],
    device const float *y_tl [[buffer(5)]],
    device float *cort_work [[buffer(6)]],
    constant P1PC &pc [[buffer(15)]],
    uint wg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
  threadgroup float sh_x[128];
  threadgroup float sh_qa[64];
  threadgroup float sh_ka[64];
  threadgroup float sh_qn[64];
  threadgroup float sh_r[64];
  threadgroup float sh_r2[64];

  uint act_kind = (pc.flags >> 5u) & 7u;
  bool norm_kq = (pc.flags & 2u) != 0u;
  bool save_bwd = (pc.flags & 16u) != 0u;

  uint off_qr   = cort_u[11];
  uint off_kr   = cort_u[12];
  uint off_qa   = cort_u[13];
  uint off_ka   = cort_u[14];
  uint off_qn   = cort_u[15];
  uint off_kn   = cort_u[16];
  uint off_Aq   = cort_u[17];
  uint off_v    = cort_u[18];
  uint off_ikiq = cort_u[21];

  if (pc.mode == 1u) {
    uint total_bi = pc.gstep * pc.B * pc.N;
    uint bi = wg;
    if (bi >= total_bi) return;
    uint i = bi % pc.N;
    uint tmp = bi / pc.N;
    uint b = tmp % pc.B;
    uint ks_i = tmp / pc.B;
    uint base_bi = (ks_i * pc.B + b) * pc.N + i;

    for (uint h = 0u; h < pc.H; ++h) {
      uint nh_step = base_bi * pc.H + h;
      uint q_off = nh_step * pc.dk;
      float kv = 0.0f, qv = 0.0f;
      if (lid < pc.dk) {
        kv = apply_act(cort_work[off_kr + q_off + lid], act_kind);
        qv = apply_act(cort_work[off_qr + q_off + lid], act_kind);
        sh_ka[lid] = kv;
        sh_qa[lid] = qv;
        cort_work[off_ka + q_off + lid] = kv;
        cort_work[off_qa + q_off + lid] = qv;
      }
      sh_r[lid] = (lid < pc.dk) ? (kv * kv) : 0.0f;
      sh_r2[lid] = (lid < pc.dk) ? (qv * qv) : 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint st = 32u; st > 0u; st >>= 1u) {
        if (lid < st) {
          sh_r[lid] += sh_r[lid + st];
          sh_r2[lid] += sh_r2[lid + st];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      float nk = sqrt(sh_r[0] + 1e-12f);
      float nq = sqrt(sh_r2[0] + 1e-12f);
      float ik = norm_kq ? (1.0f / (nk + 1e-3f)) : 1.0f;
      float iq = norm_kq ? (1.0f / (nq + 1e-3f)) : 1.0f;
      if (lid == 0u) {
        cort_work[off_ikiq + nh_step * 2u + 0u] = nk;
        cort_work[off_ikiq + nh_step * 2u + 1u] = nq;
      }
      if (lid < pc.dk) {
        cort_work[off_kn + q_off + lid] = sh_ka[lid] * ik;
        float qnv = sh_qa[lid] * iq;
        sh_qn[lid] = qnv;
        cort_work[off_qn + q_off + lid] = qnv;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lid < pc.dk) {
        float aq = 0.0f;
        uint a_base = (h * pc.dk + lid) * pc.dk;
        for (uint k2 = 0u; k2 < pc.dk; ++k2) {
          aq += A_h[a_base + k2] * sh_qn[k2];
        }
        cort_work[off_Aq + q_off + lid] = aq;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }

  uint b = wg / pc.N;
  uint i = wg - b * pc.N;
  if (b >= pc.B || i >= pc.N) return;

  bool per_reg_w  = (pc.flags & 1u) != 0u;
  bool use_csr    = (pc.flags & 4u) != 0u;
  bool ring_mode  = (pc.flags & 8u) != 0u;
  bool has_lesion = (pc.flags & 256u) != 0u;
  bool has_noise  = (pc.flags & 512u) != 0u;
  bool save_xtr   = (pc.flags & 1024u) != 0u;

  uint off_wq = cort_u[0];
  uint off_wk = cort_u[1];
  uint off_wv = cort_u[2];
  uint off_xin = cort_u[10];
  uint in_meta_base = cort_u[32];
  uint off_lesion = cort_u[34];
  uint off_noise  = cort_u[35];
  uint off_xtr    = cort_u[36];
  float lm = has_lesion ? cort_work[off_lesion + i] : 1.0f;

  uint e0 = cort_u[in_meta_base + i];
  uint e1 = cort_u[in_meta_base + i + 1u];
  uint in_srcs_off = in_meta_base + pc.N + 1u;
  uint in_lags_off = in_srcs_off + pc.nnz;
  uint NN = pc.N * pc.N;

  uint base_bi = (pc.ks * pc.B + b) * pc.N + i;
  uint step_bi = (pc.gstep * pc.B + b) * pc.N + i;
  for (uint pass = 0u; pass < 2u; ++pass) {
    uint d = lid + pass * 64u;
    if (d < pc.D) {
      float xr = core_in[(b * pc.N + i) * pc.D + d] * lm;
      for (uint ei = e0; ei < e1; ++ei) {
        uint src = cort_u[in_srcs_off + ei];
        uint lag = cort_u[in_lags_off + ei];
        float c_ij = use_csr ? c_or_csrw[b * pc.nnz + ei] : c_or_csrw[b * NN + i * pc.N + src];
        uint r_slot = ring_mode ? ((pc.gstep + pc.max_lag - lag) % pc.max_lag) : (pc.gstep + pc.max_lag - lag);
        xr += c_ij * y_tl[((r_slot * pc.B + b) * pc.N + src) * pc.D + d];
      }
      if (has_noise) xr += cort_work[off_noise + step_bi * pc.D + d];
      float xin = ((pc.input_sat > 0.0f) ? (pc.input_sat * tanh(xr / pc.input_sat)) : xr) * lm;
      sh_x[d] = xin;
      cort_work[off_xin + base_bi * pc.D + d] = xin;
      if (save_xtr) cort_work[off_xtr + step_bi * pc.D + d] = xin;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint h = 0u; h < pc.H; ++h) {
    uint w_slot = per_reg_w ? (i * pc.H + h) : h;
    uint nh_step = base_bi * pc.H + h;
    uint q_off = nh_step * pc.dk;
    uint v_off = nh_step * pc.dv;

    if (lid < pc.dv) {
      uint wv_base = off_wv + w_slot * pc.D * pc.dv;
      float vv = 0.0f;
      for (uint d = 0u; d < pc.D; ++d) {
        vv += sh_x[d] * params[wv_base + d * pc.dv + lid];
      }
      cort_work[off_v + v_off + lid] = vv;
    }

    float kv = 0.0f, qv = 0.0f;
    if (lid < pc.dk) {
      uint wq_base = off_wq + w_slot * pc.D * pc.dk;
      uint wk_base = off_wk + w_slot * pc.D * pc.dk;
      float qr_val = 0.0f, kr_val = 0.0f;
      for (uint d = 0u; d < pc.D; ++d) {
        float xd = sh_x[d];
        qr_val += xd * params[wq_base + d * pc.dk + lid];
        kr_val += xd * params[wk_base + d * pc.dk + lid];
      }
      if (save_bwd) {
        cort_work[off_qr + q_off + lid] = qr_val;
        cort_work[off_kr + q_off + lid] = kr_val;
      }
      kv = apply_act(kr_val, act_kind);
      qv = apply_act(qr_val, act_kind);
      sh_ka[lid] = kv;
      sh_qa[lid] = qv;
      if (save_bwd) {
        cort_work[off_ka + q_off + lid] = kv;
        cort_work[off_qa + q_off + lid] = qv;
      }
    }
    sh_r[lid] = (lid < pc.dk) ? (kv * kv) : 0.0f;
    sh_r2[lid] = (lid < pc.dk) ? (qv * qv) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 32u; st > 0u; st >>= 1u) {
      if (lid < st) {
        sh_r[lid] += sh_r[lid + st];
        sh_r2[lid] += sh_r2[lid + st];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float nk = sqrt(sh_r[0] + 1e-12f);
    float nq = sqrt(sh_r2[0] + 1e-12f);
    float ik = norm_kq ? (1.0f / (nk + 1e-3f)) : 1.0f;
    float iq = norm_kq ? (1.0f / (nq + 1e-3f)) : 1.0f;
    if (save_bwd && lid == 0u) {
      cort_work[off_ikiq + nh_step * 2u + 0u] = nk;
      cort_work[off_ikiq + nh_step * 2u + 1u] = nq;
    }
    if (lid < pc.dk) {
      cort_work[off_kn + q_off + lid] = sh_ka[lid] * ik;
      float qnv = sh_qa[lid] * iq;
      sh_qn[lid] = qnv;
      if (save_bwd) cort_work[off_qn + q_off + lid] = qnv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < pc.dk) {
      float aq = 0.0f;
      uint a_base = (h * pc.dk + lid) * pc.dk;
      for (uint k2 = 0u; k2 < pc.dk; ++k2) {
        aq += A_h[a_base + k2] * sh_qn[k2];
      }
      cort_work[off_Aq + q_off + lid] = aq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---------------------------------------------------------------------------
// 8. cort_m_update (threadgroup size 64)
// ---------------------------------------------------------------------------
struct MUPC {
  uint mode;
  uint B;
  uint N;
  uint H;
  uint dk;
  uint dv;
  uint ks_or_K;
  uint ckpt_idx;
  uint flags;
  uint s_base;
};

kernel void cort_m_update(
    device const uint *cort_u [[buffer(0)]],
    device float *cort_work [[buffer(1)]],
    device float *M_cur [[buffer(2)]],
    device float *M_ckpts [[buffer(3)]],
    device float *M_fix [[buffer(4)]],
    device const float *lam_leak [[buffer(5)]],
    device float *s_out [[buffer(6)]],
    constant MUPC &pc [[buffer(15)]],
    uint bnh [[threadgroup_position_in_grid]],
    uint iv [[thread_position_in_threadgroup]]) {
  threadgroup float sh_s[64];

  uint total_bnh = pc.B * pc.N * pc.H;
  if (bnh >= total_bnh) return;

  uint mat_sz = pc.dk * pc.dv;
  uint m_stride = total_bnh * mat_sz;

  if (pc.mode == 1u) {
    if (iv < pc.dv) {
      bool load_zero = (pc.flags & 2u) != 0u;
      uint dst0 = bnh * mat_sz + iv;
      uint src0 = pc.ckpt_idx * m_stride + bnh * mat_sz + iv;
      for (uint ki = 0u; ki < pc.dk; ++ki) {
        M_cur[dst0 + ki * pc.dv] = load_zero ? 0.0f : M_ckpts[src0 + ki * pc.dv];
      }
    }
    return;
  }

  uint n = (bnh / pc.H) % pc.N;
  float u = lam_leak[n];
  float leak = lam_leak[pc.N + n];
  bool delta_rule = (pc.flags & 1u) != 0u;
  bool write_sout = (pc.flags & 4u) != 0u;

  uint off_kn  = cort_u[16];
  uint off_Aq  = cort_u[17];
  uint off_v   = cort_u[18];
  uint off_err = cort_u[19];
  uint off_o   = cort_u[20];

  if (pc.mode == 0u) {
    bool save_ckpt = (pc.flags & 2u) != 0u;
    float dmsq_col = 0.0f;
    if (iv < pc.dv) {
      uint nh_step = pc.ks_or_K * total_bnh + bnh;
      uint q_off = nh_step * pc.dk;
      uint v_off = nh_step * pc.dv + iv;
      uint m_base = bnh * mat_sz + iv;
      uint ck_base = pc.ckpt_idx * m_stride + m_base;

      float M_col[64];
      float pred = 0.0f;
      for (uint ki = 0u; ki < pc.dk; ++ki) {
        float m = M_cur[m_base + ki * pc.dv];
        M_col[ki] = m;
        if (save_ckpt) M_ckpts[ck_base + ki * pc.dv] = m;
        if (delta_rule) pred += cort_work[off_kn + q_off + ki] * m;
      }
      float er = cort_work[off_v + v_off] - (delta_rule ? pred : 0.0f);
      float ov = 0.0f;
      for (uint ki = 0u; ki < pc.dk; ++ki) {
        float m_old = M_col[ki];
        float dm = u * cort_work[off_kn + q_off + ki] * er - u * leak * m_old;
        float m_new = m_old + dm;
        M_cur[m_base + ki * pc.dv] = m_new;
        ov += cort_work[off_Aq + q_off + ki] * m_new;
        dmsq_col += dm * dm;
      }
      cort_work[off_o + v_off] = ov;
    }
    if (write_sout) {
      sh_s[iv] = (iv < pc.dv) ? dmsq_col : 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint st = 32u; st > 0u; st >>= 1u) {
        if (iv < st) sh_s[iv] += sh_s[iv + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (iv == 0u) s_out[pc.s_base + bnh] = sqrt(sh_s[0] + 1e-12f);
    }
    return;
  }

  bool init_from_mfix0 = (pc.flags & 2u) != 0u;
  float M_col[64];
  uint m_base = bnh * mat_sz + iv;
  if (iv < pc.dv) {
    for (uint ki = 0u; ki < pc.dk; ++ki) {
      M_col[ki] = init_from_mfix0 ? M_fix[m_base + ki * pc.dv] : M_cur[m_base + ki * pc.dv];
    }
  }

  for (uint ks = 0u; ks < pc.ks_or_K; ++ks) {
    float dmsq_col = 0.0f;
    if (iv < pc.dv) {
      uint nh_step = ks * total_bnh + bnh;
      uint q_off = nh_step * pc.dk;
      uint v_off = nh_step * pc.dv + iv;
      uint mf_base = ks * m_stride + m_base;

      float pred = 0.0f;
      for (uint ki = 0u; ki < pc.dk; ++ki) {
        float m_old = M_col[ki];
        M_fix[mf_base + ki * pc.dv] = m_old;
        if (delta_rule) pred += cort_work[off_kn + q_off + ki] * m_old;
      }
      float er = cort_work[off_v + v_off] - (delta_rule ? pred : 0.0f);
      cort_work[off_err + v_off] = er;

      float ov = 0.0f;
      for (uint ki = 0u; ki < pc.dk; ++ki) {
        float m_old = M_col[ki];
        float dm = u * cort_work[off_kn + q_off + ki] * er - u * leak * m_old;
        float m_new = m_old + dm;
        M_col[ki] = m_new;
        ov += cort_work[off_Aq + q_off + ki] * m_new;
        dmsq_col += dm * dm;
      }
      cort_work[off_o + v_off] = ov;
    }
    if (write_sout) {
      sh_s[iv] = (iv < pc.dv) ? dmsq_col : 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint st = 32u; st > 0u; st >>= 1u) {
        if (iv < st) sh_s[iv] += sh_s[iv + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (iv == 0u) s_out[pc.s_base + ks * total_bnh + bnh] = sqrt(sh_s[0] + 1e-12f);
    }
  }
  if (iv < pc.dv) {
    uint mf_end = pc.ks_or_K * m_stride + m_base;
    for (uint ki = 0u; ki < pc.dk; ++ki) {
      M_fix[mf_end + ki * pc.dv] = M_col[ki];
      M_cur[m_base + ki * pc.dv] = M_col[ki];
    }
  }
}

// ---------------------------------------------------------------------------
// 9. cort_wy_ln (threadgroup size 64)
// ---------------------------------------------------------------------------
struct WYPC {
  uint flags;
  uint B;
  uint N;
  uint H;
  uint dv;
  uint D;
  uint max_lag;
  uint write_slot;
  uint ks;
};

kernel void cort_wy_ln(
    device const float *params [[buffer(0)]],
    device const uint *cort_u [[buffer(1)]],
    device float *cort_work [[buffer(2)]],
    device float *y_tl [[buffer(3)]],
    constant WYPC &pc [[buffer(15)]],
    uint wg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
  threadgroup float sh_o[64];
  threadgroup float sh_r[64];

  uint b = wg / pc.N;
  uint i = wg - b * pc.N;
  if (b >= pc.B || i >= pc.N) return;

  bool per_reg_w     = (pc.flags & 1u) != 0u;
  bool use_block_res = (pc.flags & 2u) != 0u;
  bool use_ln        = (pc.flags & 4u) != 0u;
  bool save_bwd      = (pc.flags & 16u) != 0u;
  bool has_lesion    = (pc.flags & 256u) != 0u;
  float lm = has_lesion ? cort_work[cort_u[34] + i] : 1.0f;

  uint off_wy     = cort_u[3];
  uint off_lng    = cort_u[4];
  uint off_lnb    = cort_u[5];
  uint off_xin    = cort_u[10];
  uint off_o      = cort_u[20];
  uint off_yln_xn = cort_u[22];
  uint off_yln_is = cort_u[23];

  uint base_bi = (pc.ks * pc.B + b) * pc.N + i;
  float y0 = 0.0f, y1 = 0.0f;
  if (use_block_res) {
    if (lid < pc.D) y0 = cort_work[off_xin + base_bi * pc.D + lid];
    if (lid + 64u < pc.D) y1 = cort_work[off_xin + base_bi * pc.D + lid + 64u];
  }

  for (uint h = 0u; h < pc.H; ++h) {
    uint w_slot = per_reg_w ? (i * pc.H + h) : h;
    uint v_off = (base_bi * pc.H + h) * pc.dv;
    if (lid < pc.dv) sh_o[lid] = cort_work[off_o + v_off + lid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint wy_base = off_wy + w_slot * pc.dv * pc.D;
    if (lid < pc.D) {
      float acc = 0.0f;
      for (uint vi = 0u; vi < pc.dv; ++vi) {
        acc += sh_o[vi] * params[wy_base + vi * pc.D + lid];
      }
      y0 += acc;
    }
    if (lid + 64u < pc.D) {
      uint d = lid + 64u;
      float acc = 0.0f;
      for (uint vi = 0u; vi < pc.dv; ++vi) {
        acc += sh_o[vi] * params[wy_base + vi * pc.D + d];
      }
      y1 += acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint y_dst_base = ((pc.write_slot * pc.B + b) * pc.N + i) * pc.D;
  if (!use_ln) {
    if (lid < pc.D) y_tl[y_dst_base + lid] = y0 * lm;
    if (lid + 64u < pc.D) y_tl[y_dst_base + lid + 64u] = y1 * lm;
    return;
  }

  float rs = (lid < pc.D ? y0 : 0.0f) + (lid + 64u < pc.D ? y1 : 0.0f);
  sh_r[lid] = rs;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = 32u; st > 0u; st >>= 1u) {
    if (lid < st) sh_r[lid] += sh_r[lid + st];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float mean = sh_r[0] / float(pc.D);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float vs = 0.0f;
  if (lid < pc.D) { float d0 = y0 - mean; vs += d0 * d0; }
  if (lid + 64u < pc.D) { float d1 = y1 - mean; vs += d1 * d1; }
  sh_r[lid] = vs;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint st = 32u; st > 0u; st >>= 1u) {
    if (lid < st) sh_r[lid] += sh_r[lid + st];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float inv_s = rsqrt(sh_r[0] / float(pc.D) + 1e-5f);
  if (save_bwd && lid == 0u) cort_work[off_yln_is + base_bi] = inv_s;

  if (lid < pc.D) {
    float xn = (y0 - mean) * inv_s;
    if (save_bwd) cort_work[off_yln_xn + base_bi * pc.D + lid] = xn;
    y_tl[y_dst_base + lid] = (xn * params[off_lng + lid] + params[off_lnb + lid]) * lm;
  }
  if (lid + 64u < pc.D) {
    uint d = lid + 64u;
    float xn = (y1 - mean) * inv_s;
    if (save_bwd) cort_work[off_yln_xn + base_bi * pc.D + d] = xn;
    y_tl[y_dst_base + d] = (xn * params[off_lng + d] + params[off_lnb + d]) * lm;
  }
}

// ---------------------------------------------------------------------------
// 10. cort_bwd_wy_ln (threadgroup size 64)
// ---------------------------------------------------------------------------
struct BWYPC {
  uint flags;
  uint B;
  uint N;
  uint H;
  uint dv;
  uint D;
  uint gstep;
  uint ks;
  uint T_tot;
  uint nnz;
};

kernel void cort_bwd_wy_ln(
    device const float *params [[buffer(0)]],
    device const uint *cort_u [[buffer(1)]],
    device const float *c_ep [[buffer(2)]],
    device const float *dx_drive_tl [[buffer(3)]],
    device const float *dy_seed [[buffer(4)]],
    device float *cort_work [[buffer(5)]],
    constant BWYPC &pc [[buffer(15)]],
    uint wg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
  threadgroup float sh_dy[128];
  threadgroup float sh_r[64];
  threadgroup float sh_r2[64];

  uint b = wg / pc.N;
  uint i = wg - b * pc.N;
  if (b >= pc.B || i >= pc.N) return;

  bool per_reg_w     = (pc.flags & 1u) != 0u;
  bool use_block_res = (pc.flags & 2u) != 0u;
  bool use_ln        = (pc.flags & 4u) != 0u;
  bool add_dy_seed   = (pc.flags & 8u) != 0u;
  bool add_dy_tr     = (pc.flags & 16u) != 0u;
  bool has_lesion    = (pc.flags & 256u) != 0u;
  float lm = has_lesion ? cort_work[cort_u[34] + i] : 1.0f;

  uint off_wy     = cort_u[3];
  uint off_lng    = cort_u[4];
  uint off_yln_xn = cort_u[22];
  uint off_yln_is = cort_u[23];
  uint off_do     = cort_u[24];
  uint off_dyp    = cort_u[25];
  uint off_dy_res = cort_u[26];
  uint off_dy_tr  = cort_u[37];

  uint out_meta_base = cort_u[33];
  uint e0 = cort_u[out_meta_base + i];
  uint e1 = cort_u[out_meta_base + i + 1u];
  uint out_dsts_off = out_meta_base + pc.N + 1u;
  uint out_lags_off = out_dsts_off + pc.nnz;
  uint NN = pc.N * pc.N;

  uint bi_off = (b * pc.N + i) * pc.D;
  uint base_bi = (pc.ks * pc.B + b) * pc.N + i;
  uint step_off = ((pc.gstep * pc.B + b) * pc.N + i) * pc.D;

  float dyt0 = 0.0f, dyt1 = 0.0f;
  if (add_dy_seed) {
    if (lid < pc.D) dyt0 = dy_seed[bi_off + lid];
    if (lid + 64u < pc.D) dyt1 = dy_seed[bi_off + lid + 64u];
  }
  if (add_dy_tr) {
    if (lid < pc.D) dyt0 += cort_work[off_dy_tr + step_off + lid];
    if (lid + 64u < pc.D) dyt1 += cort_work[off_dy_tr + step_off + lid + 64u];
  }

  for (uint ei = e0; ei < e1; ++ei) {
    uint dst = cort_u[out_dsts_off + ei];
    uint lag = cort_u[out_lags_off + ei];
    uint fut = pc.gstep + lag;
    if (fut < pc.T_tot) {
      float c_di = c_ep[b * NN + dst * pc.N + i];
      uint src_off = ((fut * pc.B + b) * pc.N + dst) * pc.D;
      if (lid < pc.D) dyt0 += c_di * dx_drive_tl[src_off + lid];
      if (lid + 64u < pc.D) dyt1 += c_di * dx_drive_tl[src_off + lid + 64u];
    }
  }

  dyt0 *= lm;
  dyt1 *= lm;

  if (use_ln) {
    float inv_s = cort_work[off_yln_is + base_bi];
    float sg = 0.0f, sgxn = 0.0f;
    float xn0 = 0.0f, xn1 = 0.0f, g0 = 0.0f, g1 = 0.0f;
    if (lid < pc.D) {
      xn0 = cort_work[off_yln_xn + base_bi * pc.D + lid];
      g0 = dyt0 * params[off_lng + lid];
      sg += g0;
      sgxn += g0 * xn0;
    }
    if (lid + 64u < pc.D) {
      uint d = lid + 64u;
      xn1 = cort_work[off_yln_xn + base_bi * pc.D + d];
      g1 = dyt1 * params[off_lng + d];
      sg += g1;
      sgxn += g1 * xn1;
    }
    sh_r[lid] = sg;
    sh_r2[lid] = sgxn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 32u; st > 0u; st >>= 1u) {
      if (lid < st) {
        sh_r[lid] += sh_r[lid + st];
        sh_r2[lid] += sh_r2[lid + st];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum_g = sh_r[0];
    float sum_gxn = sh_r2[0];
    float inv_d = 1.0f / float(pc.D);
    if (lid < pc.D) dyt0 = inv_s * (g0 - inv_d * (sum_g + xn0 * sum_gxn));
    if (lid + 64u < pc.D) dyt1 = inv_s * (g1 - inv_d * (sum_g + xn1 * sum_gxn));
  }

  if (lid < pc.D) {
    sh_dy[lid] = dyt0;
    cort_work[off_dyp + base_bi * pc.D + lid] = dyt0;
    cort_work[off_dy_res + bi_off + lid] = use_block_res ? dyt0 : 0.0f;
  }
  if (lid + 64u < pc.D) {
    uint d = lid + 64u;
    sh_dy[d] = dyt1;
    cort_work[off_dyp + base_bi * pc.D + d] = dyt1;
    cort_work[off_dy_res + bi_off + d] = use_block_res ? dyt1 : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint h = 0u; h < pc.H; ++h) {
    if (lid < pc.dv) {
      uint w_slot = per_reg_w ? (i * pc.H + h) : h;
      uint wy_base = off_wy + w_slot * pc.dv * pc.D;
      uint row_off = wy_base + lid * pc.D;
      float acc = 0.0f;
      for (uint d = 0u; d < pc.D; ++d) {
        acc += sh_dy[d] * params[row_off + d];
      }
      cort_work[off_do + (base_bi * pc.H + h) * pc.dv + lid] = acc;
    }
  }
}

// ---------------------------------------------------------------------------
// 11. cort_bwd_m_step (threadgroup size 64)
// ---------------------------------------------------------------------------
struct BMSPC {
  uint mode;
  uint B;
  uint N;
  uint H;
  uint dk;
  uint dv;
  uint ks_or_K;
  uint flags;
  uint s_K;
};

kernel void cort_bwd_m_step(
    device const uint *cort_u [[buffer(0)]],
    device float *cort_work [[buffer(1)]],
    device const float *M_fix [[buffer(2)]],
    device float *dM_cur [[buffer(3)]],
    device const float *lam_leak [[buffer(4)]],
    device const float *ds_s [[buffer(5)]],
    constant BMSPC &pc [[buffer(15)]],
    uint bnh [[threadgroup_position_in_grid]],
    uint iv [[thread_position_in_threadgroup]]) {
  threadgroup float sh_mat[8][64];

  uint total_bnh = pc.B * pc.N * pc.H;
  if (bnh >= total_bnh) return;

  uint n = (bnh / pc.H) % pc.N;
  float u = lam_leak[n];
  float leak = lam_leak[pc.N + n];
  bool delta_rule = (pc.flags & 1u) != 0u;
  bool has_ds = (pc.flags & 2u) != 0u;

  uint mat_sz = pc.dk * pc.dv;
  uint m_stride = total_bnh * mat_sz;
  uint m_base = bnh * mat_sz + iv;

  uint off_kn   = cort_u[16];
  uint off_Aq   = cort_u[17];
  uint off_err  = cort_u[19];
  uint off_do   = cort_u[24];
  uint off_dAq  = cort_u[27];
  uint off_dkn  = cort_u[28];
  uint off_dvr  = cort_u[31];

  float dM_col[64];
  if (pc.mode == 0u) {
    if (iv < pc.dv) {
      for (uint ki = 0u; ki < pc.dk; ++ki) dM_col[ki] = dM_cur[m_base + ki * pc.dv];
    }
  } else {
    for (uint ki = 0u; ki < pc.dk; ++ki) dM_col[ki] = 0.0f;
  }

  uint ks_start = (pc.mode == 0u) ? pc.ks_or_K : (pc.ks_or_K - 1u);
  uint ks_count = (pc.mode == 0u) ? 1u : pc.ks_or_K;
  uint s_off_base = ((pc.mode == 0u && pc.s_K > 0u) ? pc.s_K : pc.ks_or_K) * total_bnh;

  for (uint iter = 0u; iter < ks_count; ++iter) {
    uint ks = ks_start - iter;
    uint nh_step = ks * total_bnh + bnh;
    uint q_off = nh_step * pc.dk;
    uint v_off = nh_step * pc.dv + iv;
    uint mf_old = ks * m_stride + m_base;
    uint mf_new = (ks + 1u) * m_stride + m_base;

    float dov = (iv < pc.dv) ? cort_work[off_do + v_off] : 0.0f;
    float erv = (iv < pc.dv) ? cort_work[off_err + v_off] : 0.0f;

    for (uint k0 = 0u; k0 < pc.dk; k0 += 8u) {
      for (uint r = 0u; r < 8u; ++r) {
        uint ki = k0 + r;
        float val = 0.0f;
        if (ki < pc.dk && iv < pc.dv) {
          float mn = M_fix[mf_new + ki * pc.dv];
          val = mn * dov;
          dM_col[ki] += cort_work[off_Aq + q_off + ki] * dov;
        }
        sh_mat[r][iv] = val;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (iv < 8u && (k0 + iv) < pc.dk) {
        float acc = 0.0f;
        for (uint v = 0u; v < pc.dv; ++v) acc += sh_mat[iv][v];
        cort_work[off_dAq + q_off + k0 + iv] = acc;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float dss = 0.0f;
    if (has_ds) {
      dss = ds_s[nh_step] / (ds_s[s_off_base + nh_step] + 1e-12f);
    }

    float derr_v = 0.0f;
    if (iv < pc.dv) {
      for (uint ki = 0u; ki < pc.dk; ++ki) {
        float kv = cort_work[off_kn + q_off + ki];
        float mn = M_fix[mf_new + ki * pc.dv];
        float mo = M_fix[mf_old + ki * pc.dv];
        float gdm = dM_col[ki] + dss * (mn - mo);
        derr_v += u * kv * gdm;
      }
      cort_work[off_dvr + v_off] = derr_v;
    }

    for (uint k0 = 0u; k0 < pc.dk; k0 += 8u) {
      for (uint r = 0u; r < 8u; ++r) {
        uint ki = k0 + r;
        float val = 0.0f;
        if (ki < pc.dk && iv < pc.dv) {
          float kv = cort_work[off_kn + q_off + ki];
          float mo = M_fix[mf_old + ki * pc.dv];
          float mn = M_fix[mf_new + ki * pc.dv];
          float gdm = dM_col[ki] + dss * (mn - mo);
          val = u * gdm * erv - (delta_rule ? (mo * derr_v) : 0.0f);
          dM_col[ki] = dM_col[ki] - u * leak * gdm - (delta_rule ? (kv * derr_v) : 0.0f);
        }
        sh_mat[r][iv] = val;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (iv < 8u && (k0 + iv) < pc.dk) {
        float acc = 0.0f;
        for (uint v = 0u; v < pc.dv; ++v) acc += sh_mat[iv][v];
        cort_work[off_dkn + q_off + k0 + iv] = acc;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (iv < pc.dv) {
    for (uint ki = 0u; ki < pc.dk; ++ki) dM_cur[m_base + ki * pc.dv] = dM_col[ki];
  }
}

// ---------------------------------------------------------------------------
// 12. cort_bwd_qkv_couple (threadgroup size 64)
// ---------------------------------------------------------------------------
struct BQKVPC {
  uint mode;
  uint flags;
  uint B;
  uint N;
  uint H;
  uint dk;
  uint dv;
  uint D;
  uint max_lag;
  uint gstep;
  uint ks;
  uint nnz;
};

static inline float apply_act_bwd(float go, float z_in, float z_act, uint kind) {
  if (kind == 0u) return (z_in > 0.0f) ? go : 0.0f;
  if (kind == 1u) return (z_in >= 0.0f) ? go : (go * z_act);
  if (kind == 3u) return go * (1.0f - z_act * z_act);
  return go;
}

kernel void cort_bwd_qkv_couple(
    device const float *params [[buffer(0)]],
    device const float *A_h [[buffer(1)]],
    device const uint *cort_u [[buffer(2)]],
    device const float *c_ep [[buffer(3)]],
    device const float *y_tl [[buffer(4)]],
    device float *cort_work [[buffer(5)]],
    device float *dx_drive_tl [[buffer(6)]],
    device float *dc_ep [[buffer(7)]],
    device float *d_core_in [[buffer(8)]],
    constant BQKVPC &pc [[buffer(15)]],
    uint wg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
  threadgroup float sh_dqr[64];
  threadgroup float sh_dkr[64];
  threadgroup float sh_dvr[64];
  threadgroup float sh_dx[128];
  threadgroup float sh_r[64];
  threadgroup float sh_r2[64];

  uint act_kind = (pc.flags >> 5u) & 7u;
  bool norm_kq = (pc.flags & 2u) != 0u;
  (void)c_ep;

  uint off_qr   = cort_u[11];
  uint off_kr   = cort_u[12];
  uint off_qa   = cort_u[13];
  uint off_ka   = cort_u[14];
  uint off_ikiq = cort_u[21];
  uint off_dAq  = cort_u[27];
  uint off_dkn  = cort_u[28];
  uint off_dqr  = cort_u[29];
  uint off_dkr  = cort_u[30];
  uint off_dvr  = cort_u[31];

  if (pc.mode == 1u) {
    uint total_bi = pc.gstep * pc.B * pc.N;
    uint bi = wg;
    if (bi >= total_bi) return;
    uint i = bi % pc.N;
    uint tmp = bi / pc.N;
    uint b = tmp % pc.B;
    uint ks_i = tmp / pc.B;
    uint base_bi = (ks_i * pc.B + b) * pc.N + i;

    for (uint h = 0u; h < pc.H; ++h) {
      uint nh_step = base_bi * pc.H + h;
      uint q_off = nh_step * pc.dk;
      float nk = cort_work[off_ikiq + nh_step * 2u + 0u];
      float nq = cort_work[off_ikiq + nh_step * 2u + 1u];
      float ik = norm_kq ? (1.0f / (nk + 1e-3f)) : 1.0f;
      float iq = norm_kq ? (1.0f / (nq + 1e-3f)) : 1.0f;

      float dqn_l = 0.0f, dkn_l = 0.0f, ka_l = 0.0f, qa_l = 0.0f;
      if (lid < pc.dk) {
        for (uint j = 0u; j < pc.dk; ++j) {
          dqn_l += A_h[(h * pc.dk + j) * pc.dk + lid] * cort_work[off_dAq + q_off + j];
        }
        dkn_l = cort_work[off_dkn + q_off + lid];
        ka_l = cort_work[off_ka + q_off + lid];
        qa_l = cort_work[off_qa + q_off + lid];
      }
      if (norm_kq) {
        sh_r[lid]  = (lid < pc.dk) ? (dkn_l * ka_l) : 0.0f;
        sh_r2[lid] = (lid < pc.dk) ? (dqn_l * qa_l) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 32u; st > 0u; st >>= 1u) {
          if (lid < st) {
            sh_r[lid] += sh_r[lid + st];
            sh_r2[lid] += sh_r2[lid + st];
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float ck = -sh_r[0] * ik * ik / nk;
        float cq = -sh_r2[0] * iq * iq / nq;
        if (lid < pc.dk) {
          dkn_l = dkn_l * ik + ck * ka_l;
          dqn_l = dqn_l * iq + cq * qa_l;
        }
      }
      if (lid < pc.dk) {
        cort_work[off_dkr + q_off + lid] = apply_act_bwd(dkn_l, cort_work[off_kr + q_off + lid], ka_l, act_kind);
        cort_work[off_dqr + q_off + lid] = apply_act_bwd(dqn_l, cort_work[off_qr + q_off + lid], qa_l, act_kind);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }

  uint b = wg / pc.N;
  uint i = wg - b * pc.N;
  if (b >= pc.B || i >= pc.N) return;

  bool per_reg_w  = (pc.flags & 1u) != 0u;
  bool has_dx_tr  = (pc.flags & 4u) != 0u;
  bool has_lesion = (pc.flags & 256u) != 0u;
  float lm = has_lesion ? cort_work[cort_u[34] + i] : 1.0f;

  uint off_wq     = cort_u[0];
  uint off_wk     = cort_u[1];
  uint off_wv     = cort_u[2];
  uint off_xin    = cort_u[10];
  uint off_dy_res = cort_u[26];
  uint in_meta_base = cort_u[32];
  uint off_dx_tr  = cort_u[36];

  uint bi_off = (b * pc.N + i) * pc.D;
  uint base_bi = (pc.ks * pc.B + b) * pc.N + i;
  uint step_off = ((pc.gstep * pc.B + b) * pc.N + i) * pc.D;

  float dx0 = (lid < pc.D) ? cort_work[off_dy_res + bi_off + lid] : 0.0f;
  float dx1 = (lid + 64u < pc.D) ? cort_work[off_dy_res + bi_off + lid + 64u] : 0.0f;
  if (has_dx_tr) {
    if (lid < pc.D) dx0 += cort_work[off_dx_tr + step_off + lid];
    if (lid + 64u < pc.D) dx1 += cort_work[off_dx_tr + step_off + lid + 64u];
  }

  for (uint h = 0u; h < pc.H; ++h) {
    uint w_slot = per_reg_w ? (i * pc.H + h) : h;
    uint nh_step = base_bi * pc.H + h;
    uint q_off = nh_step * pc.dk;
    uint v_off = nh_step * pc.dv;

    float nk = cort_work[off_ikiq + nh_step * 2u + 0u];
    float nq = cort_work[off_ikiq + nh_step * 2u + 1u];
    float ik = norm_kq ? (1.0f / (nk + 1e-3f)) : 1.0f;
    float iq = norm_kq ? (1.0f / (nq + 1e-3f)) : 1.0f;

    float dqn_l = 0.0f, dkn_l = 0.0f, ka_l = 0.0f, qa_l = 0.0f;
    if (lid < pc.dk) {
      for (uint j = 0u; j < pc.dk; ++j) {
        dqn_l += A_h[(h * pc.dk + j) * pc.dk + lid] * cort_work[off_dAq + q_off + j];
      }
      dkn_l = cort_work[off_dkn + q_off + lid];
      ka_l = cort_work[off_ka + q_off + lid];
      qa_l = cort_work[off_qa + q_off + lid];
    }
    if (norm_kq) {
      sh_r[lid]  = (lid < pc.dk) ? (dkn_l * ka_l) : 0.0f;
      sh_r2[lid] = (lid < pc.dk) ? (dqn_l * qa_l) : 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint st = 32u; st > 0u; st >>= 1u) {
        if (lid < st) {
          sh_r[lid] += sh_r[lid + st];
          sh_r2[lid] += sh_r2[lid + st];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      float ck = -sh_r[0] * ik * ik / nk;
      float cq = -sh_r2[0] * iq * iq / nq;
      if (lid < pc.dk) {
        dkn_l = dkn_l * ik + ck * ka_l;
        dqn_l = dqn_l * iq + cq * qa_l;
      }
    }
    if (lid < pc.dk) {
      float dkr = apply_act_bwd(dkn_l, cort_work[off_kr + q_off + lid], ka_l, act_kind);
      float dqr = apply_act_bwd(dqn_l, cort_work[off_qr + q_off + lid], qa_l, act_kind);
      sh_dkr[lid] = dkr;
      sh_dqr[lid] = dqr;
      cort_work[off_dkr + q_off + lid] = dkr;
      cort_work[off_dqr + q_off + lid] = dqr;
    }
    if (lid < pc.dv) {
      sh_dvr[lid] = cort_work[off_dvr + v_off + lid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint wq_base = off_wq + w_slot * pc.D * pc.dk;
    uint wk_base = off_wk + w_slot * pc.D * pc.dk;
    uint wv_base = off_wv + w_slot * pc.D * pc.dv;
    if (lid < pc.D) {
      float acc = 0.0f;
      for (uint k = 0u; k < pc.dk; ++k) {
        acc += sh_dqr[k] * params[wq_base + lid * pc.dk + k];
        acc += sh_dkr[k] * params[wk_base + lid * pc.dk + k];
      }
      for (uint v = 0u; v < pc.dv; ++v) {
        acc += sh_dvr[v] * params[wv_base + lid * pc.dv + v];
      }
      dx0 += acc;
    }
    if (lid + 64u < pc.D) {
      uint d = lid + 64u;
      float acc = 0.0f;
      for (uint k = 0u; k < pc.dk; ++k) {
        acc += sh_dqr[k] * params[wq_base + d * pc.dk + k];
        acc += sh_dkr[k] * params[wk_base + d * pc.dk + k];
      }
      for (uint v = 0u; v < pc.dv; ++v) {
        acc += sh_dvr[v] * params[wv_base + d * pc.dv + v];
      }
      dx1 += acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float dr0 = 0.0f, dr1 = 0.0f;
  float inv_3lm = (abs(lm) > 1e-8f) ? (1.0f / (3.0f * lm)) : 0.0f;
  if (lid < pc.D) {
    float th = cort_work[off_xin + base_bi * pc.D + lid] * inv_3lm;
    dr0 = dx0 * lm * (1.0f - th * th);
    sh_dx[lid] = dr0;
    dx_drive_tl[(pc.gstep * pc.B + b) * pc.N * pc.D + i * pc.D + lid] = dr0;
    d_core_in[bi_off + lid] += dr0 * lm;
  }
  if (lid + 64u < pc.D) {
    uint d = lid + 64u;
    float th = cort_work[off_xin + base_bi * pc.D + d] * inv_3lm;
    dr1 = dx1 * lm * (1.0f - th * th);
    sh_dx[d] = dr1;
    dx_drive_tl[(pc.gstep * pc.B + b) * pc.N * pc.D + i * pc.D + d] = dr1;
    d_core_in[bi_off + d] += dr1 * lm;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint e0 = cort_u[in_meta_base + i];
  uint e1 = cort_u[in_meta_base + i + 1u];
  uint in_srcs_off = in_meta_base + pc.N + 1u;
  uint in_lags_off = in_srcs_off + pc.nnz;
  uint NN = pc.N * pc.N;

  for (uint ei = e0; ei < e1; ++ei) {
    uint src = cort_u[in_srcs_off + ei];
    uint lag = cort_u[in_lags_off + ei];
    uint r_slot = pc.gstep + pc.max_lag - lag;
    uint y_base = ((r_slot * pc.B + b) * pc.N + src) * pc.D;
    float psum = 0.0f;
    if (lid < pc.D) psum += sh_dx[lid] * y_tl[y_base + lid];
    if (lid + 64u < pc.D) psum += sh_dx[lid + 64u] * y_tl[y_base + lid + 64u];
    sh_r[lid] = psum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 32u; st > 0u; st >>= 1u) {
      if (lid < st) sh_r[lid] += sh_r[lid + st];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) dc_ep[b * NN + i * pc.N + src] += sh_r[0];
  }
}

// ---------------------------------------------------------------------------
// 13. cort_weight_grad (threadgroup size 64)
// ---------------------------------------------------------------------------
struct WGPC {
  uint which;
  uint K;
  uint B;
  uint N;
  uint H;
  uint dk;
  uint dv;
  uint D;
  uint per_reg_w;
};

kernel void cort_weight_grad(
    device const uint *cort_u [[buffer(0)]],
    device const float *cort_work [[buffer(1)]],
    device float *grads [[buffer(2)]],
    constant WGPC &pc [[buffer(15)]],
    uint gid [[thread_position_in_grid]]) {
  uint goff = cort_u[6u + pc.which];
  if (goff == 0xFFFFFFFFu) return;

  uint nw = (pc.per_reg_w != 0u) ? (pc.N * pc.H) : pc.H;
  uint rows = (pc.which == 3u) ? pc.dv : pc.D;
  uint cols = (pc.which == 3u) ? pc.D : ((pc.which == 2u) ? pc.dv : pc.dk);
  uint total = nw * rows * cols;
  if (gid >= total) return;

  uint c = gid % cols;
  uint tmp = gid / cols;
  uint r = tmp % rows;
  uint w_slot = tmp / rows;

  uint off_a = (pc.which == 3u) ? cort_u[20] : cort_u[10];
  uint off_b = (pc.which == 0u) ? cort_u[29] :
               (pc.which == 1u) ? cort_u[30] :
               (pc.which == 2u) ? cort_u[31] : cort_u[25];

  float acc = 0.0f;
  if (pc.per_reg_w != 0u) {
    uint i = w_slot / pc.H;
    uint h = w_slot - i * pc.H;
    for (uint ks = 0u; ks < pc.K; ++ks) {
      for (uint b = 0u; b < pc.B; ++b) {
        uint base_bi = (ks * pc.B + b) * pc.N + i;
        float av = (pc.which == 3u)
                     ? cort_work[off_a + (base_bi * pc.H + h) * pc.dv + r]
                     : cort_work[off_a + base_bi * pc.D + r];
        float bv = (pc.which == 3u)
                     ? cort_work[off_b + base_bi * pc.D + c]
                     : cort_work[off_b + (base_bi * pc.H + h) * cols + c];
        acc += av * bv;
      }
    }
  } else {
    uint h = w_slot;
    for (uint ks = 0u; ks < pc.K; ++ks) {
      for (uint b = 0u; b < pc.B; ++b) {
        for (uint i = 0u; i < pc.N; ++i) {
          uint base_bi = (ks * pc.B + b) * pc.N + i;
          float av = (pc.which == 3u)
                       ? cort_work[off_a + (base_bi * pc.H + h) * pc.dv + r]
                       : cort_work[off_a + base_bi * pc.D + r];
          float bv = (pc.which == 3u)
                       ? cort_work[off_b + base_bi * pc.D + c]
                       : cort_work[off_b + (base_bi * pc.H + h) * cols + c];
          acc += av * bv;
        }
      }
    }
  }
  grads[goff + gid] += acc;
}

// ---------------------------------------------------------------------------
// 14. grad_reduce_adamw (threadgroup size 256)
// ---------------------------------------------------------------------------
struct OptPC {
  uint mode;
  uint B;
  uint n_tr_slots;
  uint sens_stride;
  uint total_grad_floats;
  uint num_norm_wg;
  float lr;
  float grad_clip;
  float inv_bc1;
  float inv_bc2;
};

kernel void grad_reduce_adamw(
    device float *params [[buffer(0)]],
    device float *grads [[buffer(1)]],
    device float *m_adam [[buffer(2)]],
    device float *v_adam [[buffer(3)]],
    device const float *sens_b_grads [[buffer(4)]],
    device float *norm_partials [[buffer(5)]],
    device const uint *slot_meta [[buffer(6)]],
    constant OptPC &pc [[buffer(15)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint wg [[threadgroup_position_in_grid]]) {
  threadgroup float sh_sq[256];

  if (pc.mode == 0u) {
    if (gid >= pc.sens_stride) return;
    uint dst_off = 0xFFFFFFFFu;
    for (uint s = 0u; s < pc.n_tr_slots; ++s) {
      uint sb_off = slot_meta[s * 4u + 3u];
      if (sb_off == 0xFFFFFFFFu) continue;
      uint nelem = slot_meta[s * 4u + 2u];
      if (gid >= sb_off && gid < sb_off + nelem) {
        dst_off = slot_meta[s * 4u + 1u] + (gid - sb_off);
        break;
      }
    }
    if (dst_off == 0xFFFFFFFFu) return;
    float acc = 0.0f;
    for (uint b = 0u; b < pc.B; ++b) {
      acc += sens_b_grads[b * pc.sens_stride + gid];
    }
    grads[dst_off] += acc;
    return;
  }

  if (pc.mode == 1u) {
    if (wg >= pc.num_norm_wg) return;
    float lsq = 0.0f;
    uint stride = pc.num_norm_wg * 256u;
    for (uint i = gid; i < pc.total_grad_floats; i += stride) {
      float g = grads[i];
      lsq += g * g;
    }
    sh_sq[lid] = lsq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1u) {
      if (lid < st) sh_sq[lid] += sh_sq[lid + st];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) norm_partials[wg] = sh_sq[0];
    return;
  }

  if (pc.mode == 2u) {
    if (wg > 0u) return;
    sh_sq[lid] = (lid < pc.num_norm_wg) ? norm_partials[lid] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1u) {
      if (lid < st) sh_sq[lid] += sh_sq[lid + st];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
      float nrm = sqrt(sh_sq[0]);
      float gs = (pc.grad_clip > 0.0f && nrm > pc.grad_clip) ? (pc.grad_clip / (nrm + 1e-6f)) : 1.0f;
      norm_partials[256] = gs;
      norm_partials[257] = nrm;
    }
    return;
  }

  if (gid >= pc.total_grad_floats) return;
  uint p_off = 0xFFFFFFFFu;
  uint g_off = 0u;
  for (uint s = 0u; s < pc.n_tr_slots; ++s) {
    uint go = slot_meta[s * 4u + 1u];
    uint ne = slot_meta[s * 4u + 2u];
    if (gid >= go && gid < go + ne) {
      p_off = slot_meta[s * 4u + 0u];
      g_off = go;
      break;
    }
  }
  if (p_off == 0xFFFFFFFFu) return;

  float gs = norm_partials[256];
  float gi = grads[gid] * gs;
  float mi = 0.9f * m_adam[gid] + 0.1f * gi;
  float vi = 0.999f * v_adam[gid] + 0.001f * gi * gi;
  m_adam[gid] = mi;
  v_adam[gid] = vi;
  float mh = mi * pc.inv_bc1;
  float vh = vi * pc.inv_bc2;
  uint local_i = gid - g_off;
  params[p_off + local_i] -= pc.lr * mh / (sqrt(vh) + 1e-8f);
}
