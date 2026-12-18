// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"

// Feature shader 50: FCD sliding-window FC vectors (`feat_code 29`):
// 1 workgroup (64 threads) per `(row, group, wk)` computes the centered,
// unit-normalized strict lower-triangle FC vector `fc_vecs[wk]` and `win_bad[wk]`
// into `mf_fcd_scratch_off`.

var<workgroup> wg_cnt: array<u32, 64>;
var<workgroup> wg_u32: array<u32, 64>;
var<workgroup> wg_mu: array<fp64, 64>;
var<workgroup> wg_m2: array<fp64, 64>;
var<workgroup> s_bad_atomic: atomic<u32>;
var<workgroup> wg_bad: u32;
var<workgroup> wg_hdr: array<u32, 16>;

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

fn wg_reduce_sum_mu(ltid: u32) {
  for (var stride: u32 = 32u; stride > 0u; stride >>= 1u) {
    if (ltid < stride) {
      wg_mu[ltid] = fp64_add(wg_mu[ltid], wg_mu[ltid + stride]);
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
  let slot: u32 = pc.idx0;
  let B_batch: u32 = ubo.dims.x;
  let ltid: u32 = lid_v.x;

  if (ltid == 0u) {
    let fc_d0: u32 = fs_desc(slot, 16u);
    wg_hdr[0] = fs_desc(slot, 1u);
    wg_hdr[1] = fs_desc(slot, 2u);
    wg_hdr[2] = fs_desc(slot, 14u);
    wg_hdr[3] = fc_d0;
    var nv0: u32 = 0u;
    var n0: u32 = 0u;
    var nm0: u32 = 0u;
    var np0: u32 = 0u;
    var win0: u32 = 0u;
    var step0: u32 = 0u;
    var nwin0: u32 = 0u;
    var mf_fcd0: u32 = 0xFFFFFFFFu;
    var str0: u32 = 0u;
    if (fc_d0 != 0xFFFFFFFFu) {
      nv0 = static_words[fc_d0 + 0u];
      n0 = static_words[fc_d0 + 1u];
      nm0 = static_words[fc_d0 + 2u];
      np0 = static_words[fc_d0 + 3u];
      win0 = static_words[fc_d0 + 7u];
      step0 = static_words[fc_d0 + 8u];
      nwin0 = static_words[fc_d0 + 9u];
      mf_fcd0 = static_words[fc_d0 + 12u];
      str0 = static_words[fc_d0 + 13u];
    }
    wg_hdr[4] = nv0;
    wg_hdr[5] = n0;
    wg_hdr[6] = nm0;
    wg_hdr[7] = np0;
    wg_hdr[8] = win0;
    wg_hdr[9] = step0;
    wg_hdr[10] = nwin0;
    wg_hdr[11] = mf_fcd0;
    wg_hdr[12] = str0;
  }

  let n_series: u32 = workgroupUniformLoad(&wg_hdr[0]);
  let w_len: u32 = workgroupUniformLoad(&wg_hdr[1]);
  let ts_base: u32 = workgroupUniformLoad(&wg_hdr[2]);
  let fc_desc: u32 = workgroupUniformLoad(&wg_hdr[3]);
  let n_voi: u32 = workgroupUniformLoad(&wg_hdr[4]);
  let N: u32 = workgroupUniformLoad(&wg_hdr[5]);
  let n_modes: u32 = workgroupUniformLoad(&wg_hdr[6]);
  let n_pairs: u32 = workgroupUniformLoad(&wg_hdr[7]);
  let fcd_win: u32 = workgroupUniformLoad(&wg_hdr[8]);
  let fcd_step: u32 = workgroupUniformLoad(&wg_hdr[9]);
  let n_fcd_win: u32 = workgroupUniformLoad(&wg_hdr[10]);
  let mf_fcd_scratch_off: u32 = workgroupUniformLoad(&wg_hdr[11]);
  let fcd_scratch_stride: u32 = workgroupUniformLoad(&wg_hdr[12]);

  if (fc_desc == 0xFFFFFFFFu || ts_base == 0xFFFFFFFFu || B_batch == 0u) {
    return;
  }

  let n_groups: u32 = n_voi * n_modes;
  if (n_groups == 0u || N < 3u || n_pairs < 2u || fcd_win < 2u || w_len < fcd_win ||
      n_fcd_win < 2u || mf_fcd_scratch_off == 0xFFFFFFFFu) {
    return;
  }

  let total_wins: u32 = B_batch * n_groups * n_fcd_win;
  let n_fcd_pairs: u32 = tri_count(n_fcd_win);
  let win_bad_rel: u32 = n_fcd_win * n_pairs * 2u;
  let fcd_vals_rel: u32 = win_bad_rel + ((n_fcd_win + 1u) & (~1u));
  let node_stats_rel: u32 = fcd_vals_rel + n_fcd_pairs * 2u;
  let eps_floor: fp64 = vec2<f32>(1.0e-30, 0.0);
  let eps_rel: fp64 = vec2<f32>(1.0e-26, 0.0);
  let n_pairs_f: fp64 = fp64_from_int(i32(n_pairs));

  for (var wid: u32 = wgid.x; wid < total_wins; wid += nwg.x) {
    let wk: u32 = wid % n_fcd_win;
    let rg: u32 = wid / n_fcd_win;
    let row: u32 = rg / n_groups;
    let g: u32 = rg - row * n_groups;
    let v: u32 = g / n_modes;
    let m: u32 = g - v * n_modes;
    let t_start: u32 = wk * fcd_step;

    let rg_base: u32 = mf_fcd_scratch_off + rg * fcd_scratch_stride;
    let fc_vec_off: u32 = rg_base + wk * n_pairs * 2u;
    let win_bad_off: u32 = rg_base + win_bad_rel;
    let nstat_off: u32 = rg_base + node_stats_rel + wk * N * 4u;

    // 1. Node mean[N] and M2[N] over [t_start, t_start + fcd_win)
    var group_bad: u32 = 0u;
    for (var i: u32 = 0u; i < N; i += 1u) {
      let e_i: u32 = (v * N + i) * n_modes + m;
      let ts_off: u32 = ts_base + (row * n_series + e_i) * w_len + t_start;
      var cnt: u32 = 0u;
      var mu: fp64 = FP64_ZERO;
      var m2: fp64 = FP64_ZERO;
      var lbad: u32 = 0u;
      for (var dt: u32 = ltid; dt < fcd_win; dt += 64u) {
        let xf: f32 = mf_f32(ts_off + dt);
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
        mf_store_fp64(nstat_off + i * 2u, wg_mu[0]);
        let raw_m2: fp64 = wg_m2[0];
        var sqrt_m2: fp64 = FP64_ZERO;
        if (fp64_gt(raw_m2, FP64_ZERO) && fp64_isfinite(raw_m2)) {
          sqrt_m2 = fp64_sqrt(raw_m2);
        }
        mf_store_fp64(nstat_off + (N + i) * 2u, sqrt_m2);
        if (wg_u32[0] != 0u) {
          group_bad = 1u;
        }
      }
      workgroupBarrier();
    }

    if (ltid == 0u) {
      wg_bad = group_bad;
    }
    let bad0: u32 = workgroupUniformLoad(&wg_bad);
    if (bad0 != 0u) {
      if (ltid == 0u) {
        mf_words[win_bad_off + wk] = 1u;
      }
      workgroupBarrier();
      continue;
    }

    // 2. Compute pairwise Pearson r into fc_vec_off[0..n_pairs-1]
    if (ltid == 0u) {
      atomicStore(&s_bad_atomic, 0u);
    }
    workgroupBarrier();

    if (n_pairs >= 32u) {
      for (var p: u32 = ltid; p < n_pairs; p += 64u) {
        let ij: vec2<u32> = pair_to_ij(p);
        let i: u32 = ij.x;
        let j: u32 = ij.y;
        let sm2_i: fp64 = mf_fp64(nstat_off + (N + i) * 2u);
        let sm2_j: fp64 = mf_fp64(nstat_off + (N + j) * 2u);
        if (!(fp64_gt(sm2_i, FP64_ZERO) && fp64_gt(sm2_j, FP64_ZERO) &&
              fp64_isfinite(sm2_i) && fp64_isfinite(sm2_j))) {
          atomicOr(&s_bad_atomic, 1u);
          mf_store_fp64(fc_vec_off + p * 2u, FP64_ZERO);
        } else {
          let mu_i: fp64 = mf_fp64(nstat_off + i * 2u);
          let mu_j: fp64 = mf_fp64(nstat_off + j * 2u);
          let e_i: u32 = (v * N + i) * n_modes + m;
          let e_j: u32 = (v * N + j) * n_modes + m;
          let ts_i: u32 = ts_base + (row * n_series + e_i) * w_len + t_start;
          let ts_j: u32 = ts_base + (row * n_series + e_j) * w_len + t_start;
          var c_ij: fp64 = FP64_ZERO;
          for (var dt: u32 = 0u; dt < fcd_win; dt += 1u) {
            let dxi: fp64 = fp64_sub(fp64_from_float(mf_f32(ts_i + dt)), mu_i);
            let dxj: fp64 = fp64_sub(fp64_from_float(mf_f32(ts_j + dt)), mu_j);
            c_ij = fp64_fma(dxi, dxj, c_ij);
          }
          if (!fp64_isfinite(c_ij)) {
            atomicOr(&s_bad_atomic, 1u);
            mf_store_fp64(fc_vec_off + p * 2u, FP64_ZERO);
          } else {
            var rv: fp64 = fp64_div(fp64_div(c_ij, sm2_i), sm2_j);
            if (!fp64_isfinite(rv)) {
              atomicOr(&s_bad_atomic, 1u);
              rv = FP64_ZERO;
            } else {
              if (fp64_gt(rv, FP64_ONE)) {
                rv = FP64_ONE;
              } else if (fp64_lt(rv, fp64_neg(FP64_ONE))) {
                rv = fp64_neg(FP64_ONE);
              }
            }
            mf_store_fp64(fc_vec_off + p * 2u, rv);
          }
        }
      }
      workgroupBarrier();
    } else {
      for (var p: u32 = 0u; p < n_pairs; p += 1u) {
        let ij: vec2<u32> = pair_to_ij(p);
        let i: u32 = ij.x;
        let j: u32 = ij.y;
        let mu_i: fp64 = mf_fp64(nstat_off + i * 2u);
        let mu_j: fp64 = mf_fp64(nstat_off + j * 2u);
        let e_i: u32 = (v * N + i) * n_modes + m;
        let e_j: u32 = (v * N + j) * n_modes + m;
        let ts_i: u32 = ts_base + (row * n_series + e_i) * w_len + t_start;
        let ts_j: u32 = ts_base + (row * n_series + e_j) * w_len + t_start;
        var c_loc: fp64 = FP64_ZERO;
        for (var dt: u32 = ltid; dt < fcd_win; dt += 64u) {
          let dxi: fp64 = fp64_sub(fp64_from_float(mf_f32(ts_i + dt)), mu_i);
          let dxj: fp64 = fp64_sub(fp64_from_float(mf_f32(ts_j + dt)), mu_j);
          c_loc = fp64_fma(dxi, dxj, c_loc);
        }
        wg_mu[ltid] = c_loc;
        workgroupBarrier();
        wg_reduce_sum_mu(ltid);
        if (ltid == 0u) {
          let sm2_i: fp64 = mf_fp64(nstat_off + (N + i) * 2u);
          let sm2_j: fp64 = mf_fp64(nstat_off + (N + j) * 2u);
          let c_ij: fp64 = wg_mu[0];
          if (!(fp64_gt(sm2_i, FP64_ZERO) && fp64_gt(sm2_j, FP64_ZERO) &&
                fp64_isfinite(sm2_i) && fp64_isfinite(sm2_j) && fp64_isfinite(c_ij))) {
            atomicOr(&s_bad_atomic, 1u);
            mf_store_fp64(fc_vec_off + p * 2u, FP64_ZERO);
          } else {
            var rv: fp64 = fp64_div(fp64_div(c_ij, sm2_i), sm2_j);
            if (!fp64_isfinite(rv)) {
              atomicOr(&s_bad_atomic, 1u);
              rv = FP64_ZERO;
            } else {
              if (fp64_gt(rv, FP64_ONE)) {
                rv = FP64_ONE;
              } else if (fp64_lt(rv, fp64_neg(FP64_ONE))) {
                rv = fp64_neg(FP64_ONE);
              }
            }
            mf_store_fp64(fc_vec_off + p * 2u, rv);
          }
        }
        workgroupBarrier();
      }
    }

    if (ltid == 0u) {
      wg_bad = atomicLoad(&s_bad_atomic);
    }
    let bad1: u32 = workgroupUniformLoad(&wg_bad);
    if (bad1 != 0u) {
      if (ltid == 0u) {
        mf_words[win_bad_off + wk] = 1u;
      }
      workgroupBarrier();
      continue;
    }

    // 3. Center and unit-normalize fc_vec_off[0..n_pairs-1]
    var sum_v: fp64 = FP64_ZERO;
    for (var p: u32 = ltid; p < n_pairs; p += 64u) {
      sum_v = fp64_add(sum_v, mf_fp64(fc_vec_off + p * 2u));
    }
    wg_mu[ltid] = sum_v;
    workgroupBarrier();
    wg_reduce_sum_mu(ltid);
    let mu_fc: fp64 = fp64_div(wg_mu[0], n_pairs_f);
    workgroupBarrier();

    var ss_loc: fp64 = FP64_ZERO;
    for (var p: u32 = ltid; p < n_pairs; p += 64u) {
      let d: fp64 = fp64_sub(mf_fp64(fc_vec_off + p * 2u), mu_fc);
      mf_store_fp64(fc_vec_off + p * 2u, d);
      ss_loc = fp64_fma(d, d, ss_loc);
    }
    wg_mu[ltid] = ss_loc;
    workgroupBarrier();
    wg_reduce_sum_mu(ltid);

    if (ltid == 0u) {
      let ss_tot: fp64 = wg_mu[0];
      let floor_ss: fp64 = fp64_mul(n_pairs_f, fp64_fmax_nan_safe(eps_floor, fp64_mul(eps_rel, fp64_sq(mu_fc))));
      if (!fp64_gt(ss_tot, floor_ss) || !fp64_isfinite(ss_tot)) {
        wg_bad = 1u;
        wg_m2[0] = FP64_ZERO;
      } else {
        wg_bad = 0u;
        wg_m2[0] = fp64_div(FP64_ONE, fp64_sqrt(ss_tot));
      }
    }
    let bad2: u32 = workgroupUniformLoad(&wg_bad);
    if (bad2 != 0u) {
      if (ltid == 0u) {
        mf_words[win_bad_off + wk] = 1u;
      }
      workgroupBarrier();
      continue;
    }

    let inv_norm: fp64 = wg_m2[0];
    for (var p: u32 = ltid; p < n_pairs; p += 64u) {
      mf_store_fp64(fc_vec_off + p * 2u, fp64_mul(mf_fp64(fc_vec_off + p * 2u), inv_norm));
    }
    workgroupBarrier();
    if (ltid == 0u) {
      mf_words[win_bad_off + wk] = 0u;
    }
    workgroupBarrier();
  }
}
