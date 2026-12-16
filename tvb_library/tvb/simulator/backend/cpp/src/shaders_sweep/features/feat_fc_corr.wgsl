// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"

// Feature shader 49: Functional Connectivity (FC) statistics (`feat_code 25..28`):
//   25: fc_tril     (`(row, n_voi, n_pairs, n_out_modes)`)
//   26: fc_fisher_z (`(row, n_voi, n_pairs, n_out_modes)`)
//   27: fc_summary  (`[mean, std, skew, kurt, lam_max / N]` in `(row, 5, n_groups)`, N <= 128)
//   28: fc_sc_corr  (`(row, n_groups)`)
//
// Dispatch phases via `pc.u0`:
//   pc.u0 == 0u: 1 workgroup (64 threads) per `(row, group)` computes node mean[N], M2[N], nf_group
//   pc.u0 == 1u: 1 thread per `(row, group, p)` computes Pearson r, writes fc_tril / fc_fisher_z / tril scratch
//   pc.u0 == 2u: 1 workgroup (64 threads) per `(row, group)` computes fc_sc_corr and/or fc_summary

var<workgroup> wg_cnt: array<u32, 64>;
var<workgroup> wg_u32: array<u32, 64>;
var<workgroup> wg_pair_p: array<u32, 64>;
var<workgroup> wg_pair_q: array<u32, 64>;
var<workgroup> wg_mu: array<fp64, 64>;
var<workgroup> wg_m2: array<fp64, 64>;
var<workgroup> wg_m3: array<fp64, 64>;
var<workgroup> wg_m4: array<fp64, 64>;
var<workgroup> wg_rot_c: array<fp64, 64>;
var<workgroup> wg_rot_s: array<fp64, 64>;
var<workgroup> s_bad_atomic: atomic<u32>;
var<workgroup> wg_bad: u32;
var<workgroup> wg_hdr: array<u32, 20>;

fn tri_count(n: u32) -> u32 {
  if (n < 2u) {
    return 0u;
  }
  if ((n & 1u) == 0u) {
    return (n >> 1u) * (n - 1u);
  }
  return n * ((n - 1u) >> 1u);
}

fn pair_to_ij(p: u32) -> vec2<u32> {
  var i: u32 = u32(max(1.0, floor(0.5 * (1.0 + sqrt(1.0 + 8.0 * f32(p))))));
  while (tri_count(i) > p) {
    i -= 1u;
  }
  while (tri_count(i + 1u) <= p) {
    i += 1u;
  }
  let j: u32 = p - tri_count(i);
  return vec2<u32>(i, j);
}

fn rr_idx(idx: u32, rd: u32, m_even: u32) -> u32 {
  if (idx == 0u) {
    return 0u;
  }
  return 1u + ((idx - 1u + rd) % (m_even - 1u));
}

fn fp64_atanh_clipped(r: fp64, one_minus_shrink: fp64) -> fp64 {
  if (!fp64_isfinite(r)) {
    return fp64_nan();
  }
  let clip: fp64 = vec2<f32>(9.9999898672e-01, 1.3278961042e-08);
  let raw: fp64 = fp64_mul(one_minus_shrink, r);
  var rc: fp64 = raw;
  if (fp64_gt(rc, clip)) {
    rc = clip;
  } else if (fp64_lt(rc, fp64_neg(clip))) {
    rc = fp64_neg(clip);
  }
  let ax: fp64 = fp64_abs(rc);
  let u: fp64 = fp64_div(fp64_mul(FP64_TWO, ax), fp64_sub(FP64_ONE, ax));
  let res: fp64 = fp64_mul(FP64_HALF, fp64_log1p(u));
  return select(res, fp64_neg(res), fp64_signbit(rc));
}

fn wg_reduce_sum_f64(ltid: u32) {
  for (var stride: u32 = 32u; stride > 0u; stride >>= 1u) {
    if (ltid < stride) {
      wg_mu[ltid] = fp64_add(wg_mu[ltid], wg_mu[ltid + stride]);
    }
    workgroupBarrier();
  }
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let slot: u32 = pc.idx0;
  let op: u32 = pc.u0;
  let B_batch: u32 = ubo.dims.x;
  let ltid: u32 = lid_v.x;
  let nan_v: fp64 = fp64_nan();

  // ---- Phase 1: barrier-free per-pair Pearson r ----
  if (op == 1u) {
    let n_series1: u32 = fs_desc(slot, 1u);
    let w_len1: u32 = fs_desc(slot, 2u);
    let ts_base1: u32 = fs_desc(slot, 14u);
    let fc_desc1: u32 = fs_desc(slot, 16u);
    let ent_base1: u32 = fs_desc(slot, 20u);
    let ent_cnt1: u32 = fs_desc(slot, 21u);
    if (fc_desc1 == 0xFFFFFFFFu || ent_cnt1 == 0u || B_batch == 0u) {
      return;
    }
    let n_voi1: u32 = static_words[fc_desc1 + 0u];
    let N1: u32 = static_words[fc_desc1 + 1u];
    let n_modes1: u32 = static_words[fc_desc1 + 2u];
    let n_pairs1: u32 = static_words[fc_desc1 + 3u];
    let shrink1: fp64 = st_fp64(fc_desc1 + 4u);
    let mf_fc_scratch1: u32 = static_words[fc_desc1 + 10u];
    let fc_stride1: u32 = static_words[fc_desc1 + 11u];
    let flags1: u32 = static_words[fc_desc1 + 14u];
    let n_groups1: u32 = n_voi1 * n_modes1;
    if (n_groups1 == 0u || N1 < 2u || n_pairs1 == 0u) {
      return;
    }
    let total_grp1: u32 = B_batch * n_groups1;
    var out_tril_off: u32 = 0xFFFFFFFFu;
    var out_fz_off: u32 = 0xFFFFFFFFu;
    for (var ei: u32 = 0u; ei < ent_cnt1; ei += 1u) {
      let fc: u32 = static_words[ent_base1 + ei * 4u + 0u];
      let on_gpu: u32 = static_words[ent_base1 + ei * 4u + 3u];
      if (on_gpu == 0u) {
        continue;
      }
      if (fc == 25u) {
        out_tril_off = static_words[ent_base1 + ei * 4u + 1u];
      } else if (fc == 26u) {
        out_fz_off = static_words[ent_base1 + ei * 4u + 1u];
      }
    }
    let need_tril_scratch: bool = ((flags1 & ((1u << 2u) | (1u << 3u))) != 0u) && (mf_fc_scratch1 != 0xFFFFFFFFu);
    let one_minus_shrink: fp64 = fp64_sub(FP64_ONE, shrink1);
    let total_pairs: u32 = total_grp1 * n_pairs1;
    let step_g: u32 = nwg.x * 64u;

    for (var tid: u32 = gid.x; tid < total_pairs; tid += step_g) {
      let p: u32 = tid % n_pairs1;
      let rg: u32 = tid / n_pairs1;
      let row: u32 = rg / n_groups1;
      let g: u32 = rg - row * n_groups1;
      let v: u32 = g / n_modes1;
      let m: u32 = g - v * n_modes1;

      var r: fp64 = nan_v;
      if (w_len1 >= 2u && ts_base1 != 0xFFFFFFFFu && mf_fc_scratch1 != 0xFFFFFFFFu) {
        let scratch_base: u32 = mf_fc_scratch1 + rg * fc_stride1;
        if (mf_words[scratch_base + 4u * N1] == 0u) {
          let ij: vec2<u32> = pair_to_ij(p);
          let i: u32 = ij.x;
          let j: u32 = ij.y;
          let sm2_i: fp64 = mf_fp64(scratch_base + (N1 + i) * 2u);
          let sm2_j: fp64 = mf_fp64(scratch_base + (N1 + j) * 2u);
          if (fp64_gt(sm2_i, FP64_ZERO) && fp64_gt(sm2_j, FP64_ZERO) &&
              fp64_isfinite(sm2_i) && fp64_isfinite(sm2_j)) {
            let mu_i: fp64 = mf_fp64(scratch_base + i * 2u);
            let mu_j: fp64 = mf_fp64(scratch_base + j * 2u);
            let e_i: u32 = (v * N1 + i) * n_modes1 + m;
            let e_j: u32 = (v * N1 + j) * n_modes1 + m;
            let ts_i: u32 = ts_base1 + (row * n_series1 + e_i) * w_len1;
            let ts_j: u32 = ts_base1 + (row * n_series1 + e_j) * w_len1;

            var c_ij: fp64 = FP64_ZERO;
            for (var t: u32 = 0u; t < w_len1; t += 1u) {
              let dxi: fp64 = fp64_sub(fp64_from_float(mf_f32(ts_i + t)), mu_i);
              let dxj: fp64 = fp64_sub(fp64_from_float(mf_f32(ts_j + t)), mu_j);
              c_ij = fp64_fma(dxi, dxj, c_ij);
            }
            if (fp64_isfinite(c_ij)) {
              let rv: fp64 = fp64_div(fp64_div(c_ij, sm2_i), sm2_j);
              if (fp64_isfinite(rv)) {
                if (fp64_gt(rv, FP64_ONE)) {
                  r = FP64_ONE;
                } else if (fp64_lt(rv, fp64_neg(FP64_ONE))) {
                  r = fp64_neg(FP64_ONE);
                } else {
                  r = rv;
                }
              }
            }
          }
        }
      }

      let out_pair_idx: u32 = (((row * n_voi1 + v) * n_pairs1 + p) * n_modes1 + m) * 2u;
      if (out_tril_off != 0xFFFFFFFFu) {
        out_store_fp64(out_tril_off + out_pair_idx, r);
      }
      if (out_fz_off != 0xFFFFFFFFu) {
        out_store_fp64(out_fz_off + out_pair_idx, fp64_atanh_clipped(r, one_minus_shrink));
      }
      if (need_tril_scratch) {
        let scratch_base: u32 = mf_fc_scratch1 + rg * fc_stride1;
        mf_store_fp64(scratch_base + 4u * N1 + 2u + p * 2u, r);
      }
    }
    return;
  }

  // ---- Load descriptor header uniformly for Phases 0 & 2 (W3C WGSL S14.4) ----
  if (ltid == 0u) {
    let fc_d0: u32 = fs_desc(slot, 16u);
    let eb0: u32 = fs_desc(slot, 20u);
    let ec0: u32 = fs_desc(slot, 21u);
    wg_hdr[0] = fs_desc(slot, 1u);
    wg_hdr[1] = fs_desc(slot, 2u);
    wg_hdr[2] = fs_desc(slot, 14u);
    wg_hdr[3] = fc_d0;
    wg_hdr[4] = eb0;
    wg_hdr[5] = ec0;
    var nv0: u32 = 0u;
    var n0: u32 = 0u;
    var nm0: u32 = 0u;
    var np0: u32 = 0u;
    var sc0: u32 = 0xFFFFFFFFu;
    var mfc0: u32 = 0xFFFFFFFFu;
    var str0: u32 = 0u;
    var osum0: u32 = 0xFFFFFFFFu;
    var osc0: u32 = 0xFFFFFFFFu;
    if (fc_d0 != 0xFFFFFFFFu) {
      nv0 = static_words[fc_d0 + 0u];
      n0 = static_words[fc_d0 + 1u];
      nm0 = static_words[fc_d0 + 2u];
      np0 = static_words[fc_d0 + 3u];
      sc0 = static_words[fc_d0 + 6u];
      mfc0 = static_words[fc_d0 + 10u];
      str0 = static_words[fc_d0 + 11u];
      if (op != 0u) {
        for (var ei: u32 = 0u; ei < ec0; ei += 1u) {
          let fc: u32 = static_words[eb0 + ei * 4u + 0u];
          let on_gpu: u32 = static_words[eb0 + ei * 4u + 3u];
          if (on_gpu != 0u) {
            if (fc == 27u) {
              osum0 = static_words[eb0 + ei * 4u + 1u];
            } else if (fc == 28u) {
              osc0 = static_words[eb0 + ei * 4u + 1u];
            }
          }
        }
      }
    }
    wg_hdr[6] = nv0;
    wg_hdr[7] = n0;
    wg_hdr[8] = nm0;
    wg_hdr[9] = np0;
    wg_hdr[10] = sc0;
    wg_hdr[11] = mfc0;
    wg_hdr[12] = str0;
    wg_hdr[13] = osum0;
    wg_hdr[14] = osc0;
  }

  let n_series: u32 = workgroupUniformLoad(&wg_hdr[0]);
  let w_len: u32 = workgroupUniformLoad(&wg_hdr[1]);
  let ts_base: u32 = workgroupUniformLoad(&wg_hdr[2]);
  let fc_desc: u32 = workgroupUniformLoad(&wg_hdr[3]);
  let ent_cnt: u32 = workgroupUniformLoad(&wg_hdr[5]);
  let n_voi: u32 = workgroupUniformLoad(&wg_hdr[6]);
  let N: u32 = workgroupUniformLoad(&wg_hdr[7]);
  let n_modes: u32 = workgroupUniformLoad(&wg_hdr[8]);
  let n_pairs: u32 = workgroupUniformLoad(&wg_hdr[9]);
  let st_sc_tril_off: u32 = workgroupUniformLoad(&wg_hdr[10]);
  let mf_fc_scratch_off: u32 = workgroupUniformLoad(&wg_hdr[11]);
  let fc_scratch_stride: u32 = workgroupUniformLoad(&wg_hdr[12]);
  let out_sum_off: u32 = workgroupUniformLoad(&wg_hdr[13]);
  let out_sc_off: u32 = workgroupUniformLoad(&wg_hdr[14]);

  if (fc_desc == 0xFFFFFFFFu || ent_cnt == 0u || B_batch == 0u) {
    return;
  }
  let n_groups: u32 = n_voi * n_modes;
  if (n_groups == 0u) {
    return;
  }
  let total_grp: u32 = B_batch * n_groups;

  // ---- Phase 0: per-node mean[N], M2[N], nf_group ----
  if (op == 0u) {
    if (N < 2u || w_len < 2u || ts_base == 0xFFFFFFFFu || mf_fc_scratch_off == 0xFFFFFFFFu) {
      return;
    }
    for (var rg: u32 = wgid.x; rg < total_grp; rg += nwg.x) {
      let row: u32 = rg / n_groups;
      let g: u32 = rg - row * n_groups;
      let v: u32 = g / n_modes;
      let m: u32 = g - v * n_modes;
      let scratch_base: u32 = mf_fc_scratch_off + rg * fc_scratch_stride;
      var group_bad: u32 = 0u;

      for (var i: u32 = 0u; i < N; i += 1u) {
        let e_i: u32 = (v * N + i) * n_modes + m;
        let ts_off: u32 = ts_base + (row * n_series + e_i) * w_len;

        var cnt: u32 = 0u;
        var mu: fp64 = FP64_ZERO;
        var m2: fp64 = FP64_ZERO;
        var lbad: u32 = 0u;
        for (var t: u32 = ltid; t < w_len; t += 64u) {
          let xf: f32 = mf_f32(ts_off + t);
          if (!f32_isfinite(xf)) {
            lbad = 1u;
          } else {
            let x: fp64 = fp64_from_float(xf);
            cnt += 1u;
            if (cnt == 1u) {
              mu = x;
            } else {
              let delta: fp64 = fp64_sub(x, mu);
              let inv_c: fp64 = fp64_div(FP64_ONE, fp64_from_int(i32(cnt)));
              mu = fp64_add(mu, fp64_mul(delta, inv_c));
              let delta2: fp64 = fp64_sub(x, mu);
              m2 = fp64_fma(delta, delta2, m2);
            }
          }
        }
        if (!fp64_isfinite(mu) || !fp64_isfinite(m2)) {
          lbad = 1u;
        }
        wg_cnt[ltid] = cnt;
        wg_mu[ltid] = mu;
        wg_m2[ltid] = m2;
        wg_u32[ltid] = lbad;
        workgroupBarrier();

        for (var stride: u32 = 32u; stride > 0u; stride >>= 1u) {
          if (ltid < stride) {
            let cb: u32 = wg_cnt[ltid + stride];
            let ca: u32 = wg_cnt[ltid];
            wg_u32[ltid] = wg_u32[ltid] | wg_u32[ltid + stride];
            if (cb > 0u) {
              if (ca == 0u) {
                wg_cnt[ltid] = cb;
                wg_mu[ltid] = wg_mu[ltid + stride];
                wg_m2[ltid] = wg_m2[ltid + stride];
              } else {
                let fa: fp64 = fp64_from_int(i32(ca));
                let fb: fp64 = fp64_from_int(i32(cb));
                let inv_ab: fp64 = fp64_div(FP64_ONE, fp64_from_int(i32(ca + cb)));
                let delta: fp64 = fp64_sub(wg_mu[ltid + stride], wg_mu[ltid]);
                wg_mu[ltid] = fp64_fma(delta, fp64_mul(fb, inv_ab), wg_mu[ltid]);
                let prod: fp64 = fp64_mul(fp64_mul(fa, fb), inv_ab);
                wg_m2[ltid] = fp64_fma(fp64_sq(delta), prod, fp64_add(wg_m2[ltid], wg_m2[ltid + stride]));
                wg_cnt[ltid] = ca + cb;
                if (!fp64_isfinite(wg_mu[ltid]) || !fp64_isfinite(wg_m2[ltid])) {
                  wg_u32[ltid] = 1u;
                }
              }
            }
          }
          workgroupBarrier();
        }

        if (ltid == 0u) {
          mf_store_fp64(scratch_base + i * 2u, wg_mu[0]);
          let raw_m2: fp64 = wg_m2[0];
          var sqrt_m2: fp64 = FP64_ZERO;
          if (fp64_gt(raw_m2, FP64_ZERO) && fp64_isfinite(raw_m2)) {
            sqrt_m2 = fp64_sqrt(raw_m2);
          }
          mf_store_fp64(scratch_base + (N + i) * 2u, sqrt_m2);
          if (wg_u32[0] != 0u) {
            group_bad = 1u;
          }
        }
        workgroupBarrier();
      }

      if (ltid == 0u) {
        mf_words[scratch_base + 4u * N] = group_bad;
      }
      workgroupBarrier();
    }
    return;
  }

  // ---- Phase 2 (op == 2u): fc_sc_corr and/or fc_summary ----
  let do_sum: bool = (out_sum_off != 0xFFFFFFFFu);
  let do_sc: bool = (out_sc_off != 0xFFFFFFFFu);
  if (!do_sum && !do_sc) {
    return;
  }

  let m_even: u32 = (N + 1u) & (~1u);
  let k_pairs: u32 = m_even >> 1u;
  let eps_floor: fp64 = vec2<f32>(1.0e-30, 0.0);
  let eps_rel: fp64 = vec2<f32>(1.0e-26, 0.0);
  let n_pairs_f: fp64 = fp64_from_int(i32(n_pairs));

  for (var rg: u32 = wgid.x; rg < total_grp; rg += nwg.x) {
    let row: u32 = rg / n_groups;
    let g: u32 = rg - row * n_groups;

    if (N < 2u || n_pairs == 0u || w_len < 2u || mf_fc_scratch_off == 0xFFFFFFFFu) {
      if (do_sum && ltid < 5u) {
        out_store_fp64(out_sum_off + ((row * 5u + ltid) * n_groups + g) * 2u, nan_v);
      }
      if (do_sc && ltid == 0u) {
        out_store_fp64(out_sc_off + (row * n_groups + g) * 2u, nan_v);
      }
      workgroupBarrier();
      continue;
    }

    let scratch_base: u32 = mf_fc_scratch_off + rg * fc_scratch_stride;
    let tril_off: u32 = scratch_base + 4u * N + 2u;

    if (ltid == 0u) {
      atomicStore(&s_bad_atomic, 0u);
    }
    workgroupBarrier();
    for (var p: u32 = ltid; p < n_pairs; p += 64u) {
      if (!fp64_isfinite(mf_fp64(tril_off + p * 2u))) {
        atomicOr(&s_bad_atomic, 1u);
      }
    }
    workgroupBarrier();
    if (ltid == 0u) {
      wg_bad = atomicLoad(&s_bad_atomic);
    }
    let bad_tril: u32 = workgroupUniformLoad(&wg_bad);
    if (bad_tril != 0u) {
      if (do_sum && ltid < 5u) {
        out_store_fp64(out_sum_off + ((row * 5u + ltid) * n_groups + g) * 2u, nan_v);
      }
      if (do_sc && ltid == 0u) {
        out_store_fp64(out_sc_off + (row * n_groups + g) * 2u, nan_v);
      }
      workgroupBarrier();
      continue;
    }

    // 2a. fc_sc_corr
    if (do_sc) {
      if (n_pairs < 2u || st_sc_tril_off == 0xFFFFFFFFu) {
        if (ltid == 0u) {
          out_store_fp64(out_sc_off + (row * n_groups + g) * 2u, nan_v);
        }
        workgroupBarrier();
      } else {
        if (ltid == 0u) {
          atomicStore(&s_bad_atomic, 0u);
        }
        workgroupBarrier();
        var sf: fp64 = FP64_ZERO;
        var ss_v: fp64 = FP64_ZERO;
        for (var p: u32 = ltid; p < n_pairs; p += 64u) {
          let fp: fp64 = mf_fp64(tril_off + p * 2u);
          let sp: fp64 = st_fp64(st_sc_tril_off + p * 2u);
          if (!fp64_isfinite(sp)) {
            atomicOr(&s_bad_atomic, 1u);
          } else {
            sf = fp64_add(sf, fp);
            ss_v = fp64_add(ss_v, sp);
          }
        }
        wg_mu[ltid] = sf;
        wg_m2[ltid] = ss_v;
        workgroupBarrier();
        for (var stride: u32 = 32u; stride > 0u; stride >>= 1u) {
          if (ltid < stride) {
            wg_mu[ltid] = fp64_add(wg_mu[ltid], wg_mu[ltid + stride]);
            wg_m2[ltid] = fp64_add(wg_m2[ltid], wg_m2[ltid + stride]);
          }
          workgroupBarrier();
        }
        if (ltid == 0u) {
          wg_bad = atomicLoad(&s_bad_atomic);
        }
        let bad_sc: u32 = workgroupUniformLoad(&wg_bad);
        if (bad_sc != 0u) {
          if (ltid == 0u) {
            out_store_fp64(out_sc_off + (row * n_groups + g) * 2u, nan_v);
          }
          workgroupBarrier();
        } else {
          let mu_f: fp64 = fp64_div(wg_mu[0], n_pairs_f);
          let mu_s: fp64 = fp64_div(wg_m2[0], n_pairs_f);
          workgroupBarrier();
          var num: fp64 = FP64_ZERO;
          var ss_f: fp64 = FP64_ZERO;
          var ss_s: fp64 = FP64_ZERO;
          for (var p: u32 = ltid; p < n_pairs; p += 64u) {
            let df: fp64 = fp64_sub(mf_fp64(tril_off + p * 2u), mu_f);
            let ds: fp64 = fp64_sub(st_fp64(st_sc_tril_off + p * 2u), mu_s);
            num = fp64_fma(df, ds, num);
            ss_f = fp64_fma(df, df, ss_f);
            ss_s = fp64_fma(ds, ds, ss_s);
          }
          wg_mu[ltid] = num;
          wg_m2[ltid] = ss_f;
          wg_m3[ltid] = ss_s;
          workgroupBarrier();
          for (var stride: u32 = 32u; stride > 0u; stride >>= 1u) {
            if (ltid < stride) {
              wg_mu[ltid] = fp64_add(wg_mu[ltid], wg_mu[ltid + stride]);
              wg_m2[ltid] = fp64_add(wg_m2[ltid], wg_m2[ltid + stride]);
              wg_m3[ltid] = fp64_add(wg_m3[ltid], wg_m3[ltid + stride]);
            }
            workgroupBarrier();
          }
          if (ltid == 0u) {
            let tot_num: fp64 = wg_mu[0];
            let tot_f: fp64 = wg_m2[0];
            let tot_s: fp64 = wg_m3[0];
            let floor_f: fp64 = fp64_mul(n_pairs_f, fp64_fmax_nan_safe(eps_floor, fp64_mul(eps_rel, fp64_sq(mu_f))));
            let floor_s: fp64 = fp64_mul(n_pairs_f, fp64_fmax_nan_safe(eps_floor, fp64_mul(eps_rel, fp64_sq(mu_s))));
            var r_sc: fp64 = nan_v;
            if (fp64_gt(tot_f, floor_f) && fp64_gt(tot_s, floor_s) &&
                fp64_isfinite(tot_f) && fp64_isfinite(tot_s)) {
              let rv: fp64 = fp64_div(fp64_div(tot_num, fp64_sqrt(tot_f)), fp64_sqrt(tot_s));
              if (fp64_isfinite(rv)) {
                if (fp64_gt(rv, FP64_ONE)) {
                  r_sc = FP64_ONE;
                } else if (fp64_lt(rv, fp64_neg(FP64_ONE))) {
                  r_sc = fp64_neg(FP64_ONE);
                } else {
                  r_sc = rv;
                }
              }
            }
            out_store_fp64(out_sc_off + (row * n_groups + g) * 2u, r_sc);
          }
          workgroupBarrier();
        }
      }
    }

    // 2b. fc_summary (N <= 128)
    if (do_sum) {
      var s1: fp64 = FP64_ZERO;
      for (var p: u32 = ltid; p < n_pairs; p += 64u) {
        s1 = fp64_add(s1, mf_fp64(tril_off + p * 2u));
      }
      wg_mu[ltid] = s1;
      workgroupBarrier();
      wg_reduce_sum_f64(ltid);
      let mean_v: fp64 = fp64_div(wg_mu[0], n_pairs_f);

      var s2: fp64 = FP64_ZERO;
      var s3: fp64 = FP64_ZERO;
      var s4: fp64 = FP64_ZERO;
      for (var p: u32 = ltid; p < n_pairs; p += 64u) {
        let d: fp64 = fp64_sub(mf_fp64(tril_off + p * 2u), mean_v);
        let d2: fp64 = fp64_sq(d);
        s2 = fp64_add(s2, d2);
        s3 = fp64_fma(d2, d, s3);
        s4 = fp64_fma(d2, d2, s4);
      }
      wg_m2[ltid] = s2;
      wg_m3[ltid] = s3;
      wg_m4[ltid] = s4;
      workgroupBarrier();
      for (var stride: u32 = 32u; stride > 0u; stride >>= 1u) {
        if (ltid < stride) {
          wg_m2[ltid] = fp64_add(wg_m2[ltid], wg_m2[ltid + stride]);
          wg_m3[ltid] = fp64_add(wg_m3[ltid], wg_m3[ltid + stride]);
          wg_m4[ltid] = fp64_add(wg_m4[ltid], wg_m4[ltid + stride]);
        }
        workgroupBarrier();
      }

      if (ltid == 0u) {
        let m2: fp64 = fp64_div(wg_m2[0], n_pairs_f);
        let m3: fp64 = fp64_div(wg_m3[0], n_pairs_f);
        let m4: fp64 = fp64_div(wg_m4[0], n_pairs_f);
        let floor_m2: fp64 = fp64_fmax_nan_safe(eps_floor, fp64_mul(eps_rel, fp64_sq(mean_v)));
        var std_v: fp64 = FP64_ZERO;
        var skew_v: fp64 = FP64_ZERO;
        var kurt_v: fp64 = FP64_ZERO;
        if (fp64_gt(m2, floor_m2)) {
          std_v = fp64_sqrt(m2);
          if (n_pairs >= 2u) {
            skew_v = fp64_div(m3, fp64_mul(m2, std_v));
            kurt_v = fp64_sub(fp64_div(m4, fp64_sq(m2)), vec2<f32>(3.0, 0.0));
          }
        }
        out_store_fp64(out_sum_off + ((row * 5u + 0u) * n_groups + g) * 2u, mean_v);
        out_store_fp64(out_sum_off + ((row * 5u + 1u) * n_groups + g) * 2u, std_v);
        out_store_fp64(out_sum_off + ((row * 5u + 2u) * n_groups + g) * 2u, skew_v);
        out_store_fp64(out_sum_off + ((row * 5u + 3u) * n_groups + g) * 2u, kurt_v);
      }

      // Populate symmetric N x N correlation matrix R in mf_fc_scratch
      let R_off: u32 = tril_off + n_pairs * 2u;
      let NN: u32 = N * N;
      for (var idx: u32 = ltid; idx < NN; idx += 64u) {
        let ri: u32 = idx / N;
        let rj: u32 = idx - ri * N;
        var val: fp64 = FP64_ONE;
        if (ri != rj) {
          let hi_i: u32 = max(ri, rj);
          let lo_j: u32 = min(ri, rj);
          let p_ij: u32 = tri_count(hi_i) + lo_j;
          val = mf_fp64(tril_off + p_ij * 2u);
        }
        mf_store_fp64(R_off + idx * 2u, val);
      }
      workgroupBarrier();

      // Round-robin parallel cyclic Jacobi diagonalization (N <= 128 => k_pairs <= 64)
      let tol: fp64 = vec2<f32>(9.9999999600e-13, 3.9958025777e-21);
      let KN: u32 = k_pairs * N;
      for (var sweep: u32 = 0u; sweep < 64u; sweep += 1u) {
        if (ltid == 0u) {
          atomicStore(&s_bad_atomic, 0u);
        }
        workgroupBarrier();

        for (var rd: u32 = 0u; rd < m_even - 1u; rd += 1u) {
          if (ltid < k_pairs) {
            let a_i: u32 = rr_idx(ltid, rd, m_even);
            let b_i: u32 = rr_idx(m_even - 1u - ltid, rd, m_even);
            let p_k: u32 = min(a_i, b_i);
            let q_k: u32 = max(a_i, b_i);
            wg_pair_p[ltid] = p_k;
            wg_pair_q[ltid] = q_k;
            var c_k: fp64 = FP64_ONE;
            var s_k: fp64 = FP64_ZERO;
            if (q_k < N) {
              let apq: fp64 = mf_fp64(R_off + (p_k * N + q_k) * 2u);
              if (fp64_gt(fp64_abs(apq), tol)) {
                atomicOr(&s_bad_atomic, 1u);
                let app: fp64 = mf_fp64(R_off + (p_k * N + p_k) * 2u);
                let aqq: fp64 = mf_fp64(R_off + (q_k * N + q_k) * 2u);
                let tau: fp64 = fp64_div(fp64_sub(aqq, app), fp64_mul(FP64_TWO, apq));
                let denom_t: fp64 = fp64_add(fp64_abs(tau), fp64_sqrt(fp64_add(FP64_ONE, fp64_sq(tau))));
                let inv_dt: fp64 = fp64_div(FP64_ONE, denom_t);
                let t: fp64 = select(fp64_neg(inv_dt), inv_dt, fp64_ge(tau, FP64_ZERO));
                c_k = fp64_div(FP64_ONE, fp64_sqrt(fp64_add(FP64_ONE, fp64_sq(t))));
                s_k = fp64_mul(t, c_k);
              }
            }
            wg_rot_c[ltid] = c_k;
            wg_rot_s[ltid] = s_k;
          }
          workgroupBarrier();

          // Left rotation: rows p_k, q_k across all columns j
          for (var idx: u32 = ltid; idx < KN; idx += 64u) {
            let k: u32 = idx / N;
            let j: u32 = idx - k * N;
            let q_k: u32 = wg_pair_q[k];
            let s_k: fp64 = wg_rot_s[k];
            if (q_k < N && !fp64_eq(s_k, FP64_ZERO)) {
              let p_k: u32 = wg_pair_p[k];
              let c_k: fp64 = wg_rot_c[k];
              let off_pj: u32 = R_off + (p_k * N + j) * 2u;
              let off_qj: u32 = R_off + (q_k * N + j) * 2u;
              let rpj: fp64 = mf_fp64(off_pj);
              let rqj: fp64 = mf_fp64(off_qj);
              mf_store_fp64(off_pj, fp64_sub(fp64_mul(c_k, rpj), fp64_mul(s_k, rqj)));
              mf_store_fp64(off_qj, fp64_add(fp64_mul(s_k, rpj), fp64_mul(c_k, rqj)));
            }
          }
          workgroupBarrier();

          // Right rotation: columns p_k, q_k across all rows i
          for (var idx: u32 = ltid; idx < KN; idx += 64u) {
            let k: u32 = idx / N;
            let i: u32 = idx - k * N;
            let q_k: u32 = wg_pair_q[k];
            let s_k: fp64 = wg_rot_s[k];
            if (q_k < N && !fp64_eq(s_k, FP64_ZERO)) {
              let p_k: u32 = wg_pair_p[k];
              let c_k: fp64 = wg_rot_c[k];
              let off_ip: u32 = R_off + (i * N + p_k) * 2u;
              let off_iq: u32 = R_off + (i * N + q_k) * 2u;
              let rip: fp64 = mf_fp64(off_ip);
              let riq: fp64 = mf_fp64(off_iq);
              mf_store_fp64(off_ip, fp64_sub(fp64_mul(c_k, rip), fp64_mul(s_k, riq)));
              mf_store_fp64(off_iq, fp64_add(fp64_mul(s_k, rip), fp64_mul(c_k, riq)));
            }
          }
          workgroupBarrier();
        }

        if (ltid == 0u) {
          wg_bad = atomicLoad(&s_bad_atomic);
        }
        let changed: u32 = workgroupUniformLoad(&wg_bad);
        if (changed == 0u) {
          break;
        }
        // Symmetrize off-diagonals once per sweep to prevent fp64 rounding asymmetry drift
        for (var p_idx: u32 = ltid; p_idx < n_pairs; p_idx += 64u) {
          let ij: vec2<u32> = pair_to_ij(p_idx);
          let off_ij: u32 = R_off + (ij.x * N + ij.y) * 2u;
          let off_ji: u32 = R_off + (ij.y * N + ij.x) * 2u;
          let avg: fp64 = fp64_mul(FP64_HALF, fp64_add(mf_fp64(off_ij), mf_fp64(off_ji)));
          mf_store_fp64(off_ij, avg);
          mf_store_fp64(off_ji, avg);
        }
        workgroupBarrier();
      }

      // Max diagonal eigenvalue
      var local_max: fp64 = mf_fp64(R_off);
      for (var i: u32 = ltid; i < N; i += 64u) {
        let d_ii: fp64 = mf_fp64(R_off + (i * N + i) * 2u);
        if (fp64_gt(d_ii, local_max)) {
          local_max = d_ii;
        }
      }
      wg_mu[ltid] = local_max;
      workgroupBarrier();
      for (var stride: u32 = 32u; stride > 0u; stride >>= 1u) {
        if (ltid < stride) {
          if (fp64_gt(wg_mu[ltid + stride], wg_mu[ltid])) {
            wg_mu[ltid] = wg_mu[ltid + stride];
          }
        }
        workgroupBarrier();
      }
      if (ltid == 0u) {
        let lam_over_n: fp64 = fp64_div(wg_mu[0], fp64_from_int(i32(N)));
        out_store_fp64(out_sum_off + ((row * 5u + 4u) * n_groups + g) * 2u, lam_over_n);
      }
      workgroupBarrier();
    }
  }
}
