// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"

// Feature shader 16 (SweepShaderId::FeatWelchPsd):
// Workgroup-per-series (1 workgroup = 64 threads, grid-stride over `total` series)
// computes exact Welch PSD (`nperseg = M = min(256, n_emit)`, Bluestein L <= 512)
// into `mf_psd_off + ((row * n_series + e) * n_freq + k) * 2u`.
// Shared memory per workgroup: ~9,300 bytes (< 16 KiB limit).

var<workgroup> s_re: array<fp64, 512>;
var<workgroup> s_im: array<fp64, 512>;
var<workgroup> s_psd: array<fp64, 129>;
var<workgroup> s_bad_atomic: atomic<u32>;
var<workgroup> wg_hdr: array<u32, 16>;
var<workgroup> wg_bad: u32;

fn bit_reverse_u(x_in: u32, log_n: u32) -> u32 {
  var x: u32 = x_in;
  var r: u32 = 0u;
  for (var b: u32 = 0u; b < log_n; b += 1u) {
    r = (r << 1u) | (x & 1u);
    x >>= 1u;
  }
  return r;
}

fn wg_radix2_fft(ltid: u32, L: u32, tw_re_off: u32, tw_im_off: u32, inverse: bool) {
  let half_L: u32 = L >> 1u;
  for (var len: u32 = 2u; len <= L; len <<= 1u) {
    let half_len: u32 = len >> 1u;
    let step: u32 = L / len;
    for (var j: u32 = ltid; j < half_L; j += 64u) {
      let blk: u32 = j / half_len;
      let jj: u32 = j - blk * half_len;
      let tw_idx: u32 = jj * step;
      let wr: fp64 = st_fp64(tw_re_off + tw_idx * 2u);
      var wi: fp64 = st_fp64(tw_im_off + tw_idx * 2u);
      if (inverse) {
        wi = fp64_neg(wi);
      }
      let i0: u32 = blk * len + jj;
      let i1: u32 = i0 + half_len;
      let ur: fp64 = s_re[i0];
      let ui: fp64 = s_im[i0];
      let v1r: fp64 = s_re[i1];
      let v1i: fp64 = s_im[i1];
      let vr: fp64 = fp64_sub(fp64_mul(v1r, wr), fp64_mul(v1i, wi));
      let vi: fp64 = fp64_add(fp64_mul(v1r, wi), fp64_mul(v1i, wr));
      s_re[i0] = fp64_add(ur, vr);
      s_im[i0] = fp64_add(ui, vi);
      s_re[i1] = fp64_sub(ur, vr);
      s_im[i1] = fp64_sub(ui, vi);
    }
    workgroupBarrier();
  }
  if (inverse) {
    let inv_L: fp64 = fp64_div(FP64_ONE, fp64_from_int(i32(L)));
    for (var i: u32 = ltid; i < L; i += 64u) {
      s_re[i] = fp64_mul(s_re[i], inv_L);
      s_im[i] = fp64_mul(s_im[i], inv_L);
    }
    workgroupBarrier();
  }
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let ltid: u32 = lid_v.x;
  if (ltid == 0u) {
    let slot: u32 = pc.idx0;
    let n_series_0: u32 = fs_desc(slot, 1u);
    let N_0: u32 = fs_desc(slot, 2u);
    let n_freq_0: u32 = fs_desc(slot, 10u);
    let ts_base_0: u32 = fs_desc(slot, 14u);
    let wdesc_0: u32 = fs_desc(slot, 15u);
    let psd_base_0: u32 = fs_desc(slot, 19u);
    wg_hdr[0] = n_series_0;
    wg_hdr[1] = N_0;
    wg_hdr[2] = n_freq_0;
    wg_hdr[3] = ts_base_0;
    wg_hdr[4] = wdesc_0;
    wg_hdr[5] = psd_base_0;
    if (n_series_0 != 0u && wdesc_0 != 0xFFFFFFFFu) {
      wg_hdr[6] = static_words[wdesc_0 + 0u];   // M
      wg_hdr[7] = static_words[wdesc_0 + 1u];   // L
      wg_hdr[8] = static_words[wdesc_0 + 2u];   // is_pow2
      wg_hdr[9] = static_words[wdesc_0 + 3u];   // n_seg
      wg_hdr[10] = static_words[wdesc_0 + 4u];  // step
    } else {
      wg_hdr[6] = 0u;
      wg_hdr[7] = 0u;
      wg_hdr[8] = 1u;
      wg_hdr[9] = 0u;
      wg_hdr[10] = 0u;
    }
  }

  let n_series: u32 = workgroupUniformLoad(&wg_hdr[0]);
  let wg_N: u32 = workgroupUniformLoad(&wg_hdr[1]);
  let n_freq: u32 = workgroupUniformLoad(&wg_hdr[2]);
  let ts_base: u32 = workgroupUniformLoad(&wg_hdr[3]);
  let wdesc: u32 = workgroupUniformLoad(&wg_hdr[4]);
  let psd_base: u32 = workgroupUniformLoad(&wg_hdr[5]);
  let M: u32 = workgroupUniformLoad(&wg_hdr[6]);
  let L: u32 = workgroupUniformLoad(&wg_hdr[7]);
  let is_pow2: bool = (workgroupUniformLoad(&wg_hdr[8]) != 0u);
  let n_seg: u32 = workgroupUniformLoad(&wg_hdr[9]);
  let step: u32 = workgroupUniformLoad(&wg_hdr[10]);

  if (n_series != 0u && wdesc != 0xFFFFFFFFu) {
    let B_batch: u32 = ubo.dims.x;
    let hann_off: u32 = wdesc + 6u;
    let pscale_off: u32 = hann_off + M * 2u;
    let tw_re_off: u32 = pscale_off + n_freq * 2u;
    let tw_im_off: u32 = tw_re_off + (L >> 1u) * 2u;
    let chirp_re_off: u32 = tw_im_off + (L >> 1u) * 2u;
    var chirp_im_off: u32 = chirp_re_off;
    var B_re_off: u32 = chirp_re_off;
    var B_im_off: u32 = chirp_re_off;
    if (!is_pow2) {
      chirp_im_off = chirp_re_off + M * 2u;
      B_re_off = chirp_im_off + M * 2u;
      B_im_off = B_re_off + L * 2u;
    }

    var log_n: u32 = 0u;
    while ((1u << log_n) < L) {
      log_n += 1u;
    }

    let total: u32 = n_series * B_batch;
    let nan_v: fp64 = fp64_nan();

    for (var sid: u32 = wgid.x; sid < total; sid += nwg.x) {
      let ts_off: u32 = ts_base + sid * wg_N;
      let out_psd_off: u32 = psd_base + sid * n_freq * 2u;

      if (wg_N == 0u) {
        for (var k: u32 = ltid; k < n_freq; k += 64u) {
          mf_store_fp64(out_psd_off + k * 2u, nan_v);
        }
        workgroupBarrier();
      } else {
        if (ltid == 0u) {
          atomicStore(&s_bad_atomic, 0u);
        }
        workgroupBarrier();
        for (var t: u32 = ltid; t < wg_N; t += 64u) {
          let v: fp64 = fp64_from_float(mf_f32(ts_off + t));
          if (!fp64_isfinite(v)) {
            atomicOr(&s_bad_atomic, 1u);
          }
        }
        workgroupBarrier();
        if (ltid == 0u) {
          wg_bad = atomicLoad(&s_bad_atomic);
        }
        let bad_u: u32 = workgroupUniformLoad(&wg_bad);
        if (bad_u != 0u) {
          for (var k: u32 = ltid; k < n_freq; k += 64u) {
            mf_store_fp64(out_psd_off + k * 2u, nan_v);
          }
          workgroupBarrier();
        } else {
          for (var k: u32 = ltid; k < n_freq; k += 64u) {
            s_psd[k] = FP64_ZERO;
          }
          workgroupBarrier();

          for (var seg: u32 = 0u; seg < n_seg; seg += 1u) {
            let off0: u32 = seg * step;
            if (is_pow2) {
              for (var i: u32 = ltid; i < L; i += 64u) {
                let br: u32 = bit_reverse_u(i, log_n);
                var val: fp64 = FP64_ZERO;
                if (i < M) {
                  let xv: fp64 = fp64_from_float(mf_f32(ts_off + off0 + i));
                  val = fp64_mul(xv, st_fp64(hann_off + i * 2u));
                }
                s_re[br] = val;
                s_im[br] = FP64_ZERO;
              }
              workgroupBarrier();
              wg_radix2_fft(ltid, L, tw_re_off, tw_im_off, false);
              for (var k: u32 = ltid; k < n_freq; k += 64u) {
                let mag2: fp64 = fp64_add(fp64_sq(s_re[k]), fp64_sq(s_im[k]));
                s_psd[k] = fp64_fma(mag2, st_fp64(pscale_off + k * 2u), s_psd[k]);
              }
              workgroupBarrier();
            } else {
              for (var i: u32 = ltid; i < L; i += 64u) {
                let br: u32 = bit_reverse_u(i, log_n);
                var ar: fp64 = FP64_ZERO;
                var ai: fp64 = FP64_ZERO;
                if (i < M) {
                  let xv: fp64 = fp64_from_float(mf_f32(ts_off + off0 + i));
                  let wv: fp64 = fp64_mul(xv, st_fp64(hann_off + i * 2u));
                  ar = fp64_mul(wv, st_fp64(chirp_re_off + i * 2u));
                  ai = fp64_mul(wv, st_fp64(chirp_im_off + i * 2u));
                }
                s_re[br] = ar;
                s_im[br] = ai;
              }
              workgroupBarrier();
              wg_radix2_fft(ltid, L, tw_re_off, tw_im_off, false);
              var reg_r: array<fp64, 8>;
              var reg_i: array<fp64, 8>;
              for (var q: u32 = 0u; q < 8u; q += 1u) {
                let k: u32 = q * 64u + ltid;
                if (k < L) {
                  let ar: fp64 = s_re[k];
                  let ai: fp64 = s_im[k];
                  let br_w: fp64 = st_fp64(B_re_off + k * 2u);
                  let bi_w: fp64 = st_fp64(B_im_off + k * 2u);
                  reg_r[q] = fp64_sub(fp64_mul(ar, br_w), fp64_mul(ai, bi_w));
                  reg_i[q] = fp64_add(fp64_mul(ar, bi_w), fp64_mul(ai, br_w));
                }
              }
              workgroupBarrier();
              for (var q: u32 = 0u; q < 8u; q += 1u) {
                let k: u32 = q * 64u + ltid;
                if (k < L) {
                  let br: u32 = bit_reverse_u(k, log_n);
                  s_re[br] = reg_r[q];
                  s_im[br] = reg_i[q];
                }
              }
              workgroupBarrier();
              wg_radix2_fft(ltid, L, tw_re_off, tw_im_off, true);
              for (var k: u32 = ltid; k < n_freq; k += 64u) {
                let cr: fp64 = st_fp64(chirp_re_off + k * 2u);
                let ci: fp64 = st_fp64(chirp_im_off + k * 2u);
                let yr: fp64 = s_re[k];
                let yi: fp64 = s_im[k];
                let xr: fp64 = fp64_sub(fp64_mul(yr, cr), fp64_mul(yi, ci));
                let xi: fp64 = fp64_add(fp64_mul(yr, ci), fp64_mul(yi, cr));
                let mag2: fp64 = fp64_add(fp64_sq(xr), fp64_sq(xi));
                s_psd[k] = fp64_fma(mag2, st_fp64(pscale_off + k * 2u), s_psd[k]);
              }
              workgroupBarrier();
            }
          }

          let inv_seg: fp64 = fp64_div(FP64_ONE, fp64_from_int(i32(n_seg)));
          for (var k: u32 = ltid; k < n_freq; k += 64u) {
            mf_store_fp64(out_psd_off + k * 2u, fp64_mul(s_psd[k], inv_seg));
          }
          workgroupBarrier();
        }
      }
    }
  }
}
