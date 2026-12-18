// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"

// Feature shader 51: FCD pairwise correlation & summary (`feat_code 29`):
// Computes FCD lower-triangle correlations across all sliding window pairs (a > b),
// sorts via in-place heapsort in `mf_fcd_scratch`, and writes
// `[mean, std, q25, median, q75]` to `fcd_summary` OutArena (`(row, 5, n_groups)`).

var<workgroup> wg_mu: array<fp64, 64>;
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

fn heap_sift_down(w_off: u32, start: u32, end_sz: u32) {
  var root: u32 = start;
  while (root * 2u + 1u < end_sz) {
    let child: u32 = root * 2u + 1u;
    let v_root: fp64 = mf_fp64(w_off + root * 2u);
    let v_child: fp64 = mf_fp64(w_off + child * 2u);
    var swap_idx: u32 = root;
    var v_swap: fp64 = v_root;
    if (fp64_lt(v_swap, v_child)) {
      swap_idx = child;
      v_swap = v_child;
    }
    if (child + 1u < end_sz) {
      let v_right: fp64 = mf_fp64(w_off + (child + 1u) * 2u);
      if (fp64_lt(v_swap, v_right)) {
        swap_idx = child + 1u;
        v_swap = v_right;
      }
    }
    if (swap_idx == root) {
      break;
    }
    mf_store_fp64(w_off + root * 2u, v_swap);
    mf_store_fp64(w_off + swap_idx * 2u, v_root);
    root = swap_idx;
  }
}

fn heapsort_fp64(w_off: u32, n: u32) {
  if (n <= 1u) {
    return;
  }
  for (var start: u32 = n / 2u; start > 0u; start -= 1u) {
    heap_sift_down(w_off, start - 1u, n);
  }
  for (var end_sz: u32 = n; end_sz > 1u; end_sz -= 1u) {
    let v0: fp64 = mf_fp64(w_off);
    let vlast: fp64 = mf_fp64(w_off + (end_sz - 1u) * 2u);
    mf_store_fp64(w_off, vlast);
    mf_store_fp64(w_off + (end_sz - 1u) * 2u, v0);
    heap_sift_down(w_off, 0u, end_sz - 1u);
  }
}

fn sorted_median(w_off: u32, n: u32) -> fp64 {
  if (n == 0u) {
    return fp64_nan();
  }
  if ((n & 1u) != 0u) {
    return mf_fp64(w_off + (n >> 1u) * 2u);
  }
  let a: fp64 = mf_fp64(w_off + ((n >> 1u) - 1u) * 2u);
  let b: fp64 = mf_fp64(w_off + (n >> 1u) * 2u);
  return fp64_add(fp64_mul(FP64_HALF, a), fp64_mul(FP64_HALF, b));
}

fn sorted_pct(w_off: u32, n: u32, p_frac: fp64) -> fp64 {
  if (n == 0u) {
    return fp64_nan();
  }
  if (n == 1u) {
    return mf_fp64(w_off);
  }
  let idx: fp64 = fp64_mul(p_frac, fp64_from_int(i32(n - 1u)));
  let flo: fp64 = fp64_floor(idx);
  let fhi: fp64 = fp64_ceil(idx);
  let lo: u32 = u32(i32(fp64_to_float(flo)));
  var hi: u32 = u32(i32(fp64_to_float(fhi)));
  if (hi >= n) {
    hi = n - 1u;
  }
  let frac: fp64 = fp64_sub(idx, flo);
  let vlo: fp64 = mf_fp64(w_off + lo * 2u);
  let vhi: fp64 = mf_fp64(w_off + hi * 2u);
  return fp64_add(fp64_mul(vlo, fp64_sub(FP64_ONE, frac)), fp64_mul(vhi, frac));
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
    var win0: u32 = 0u;
    var step0: u32 = 0u;
    var nwin0: u32 = 0u;
    var mf_fcd0: u32 = 0xFFFFFFFFu;
    var str0: u32 = 0u;
    var ofcd0: u32 = 0xFFFFFFFFu;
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
      for (var ei: u32 = 0u; ei < ec0; ei += 1u) {
        let fc: u32 = static_words[eb0 + ei * 4u + 0u];
        let on_gpu: u32 = static_words[eb0 + ei * 4u + 3u];
        if (on_gpu != 0u && fc == 29u) {
          ofcd0 = static_words[eb0 + ei * 4u + 1u];
          break;
        }
      }
    }
    wg_hdr[6] = nv0;
    wg_hdr[7] = n0;
    wg_hdr[8] = nm0;
    wg_hdr[9] = np0;
    wg_hdr[10] = win0;
    wg_hdr[11] = step0;
    wg_hdr[12] = nwin0;
    wg_hdr[13] = mf_fcd0;
    wg_hdr[14] = str0;
    wg_hdr[15] = ofcd0;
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
  let fcd_win: u32 = workgroupUniformLoad(&wg_hdr[10]);
  let fcd_step: u32 = workgroupUniformLoad(&wg_hdr[11]);
  let n_fcd_win: u32 = workgroupUniformLoad(&wg_hdr[12]);
  let mf_fcd_scratch_off: u32 = workgroupUniformLoad(&wg_hdr[13]);
  let fcd_scratch_stride: u32 = workgroupUniformLoad(&wg_hdr[14]);
  let out_fcd_off: u32 = workgroupUniformLoad(&wg_hdr[15]);

  if (fc_desc == 0xFFFFFFFFu || ent_cnt == 0u || B_batch == 0u) {
    return;
  }
  let n_groups: u32 = n_voi * n_modes;
  if (n_groups == 0u || out_fcd_off == 0xFFFFFFFFu) {
    return;
  }

  let total_grp: u32 = B_batch * n_groups;
  let nan_v: fp64 = fp64_nan();
  let invalid_cfg: bool = (N < 3u || n_pairs < 2u || fcd_win < 2u || fcd_step < 1u ||
                           w_len < fcd_win || n_fcd_win < 2u ||
                           ts_base == 0xFFFFFFFFu || mf_fcd_scratch_off == 0xFFFFFFFFu);

  let n_fcd_pairs: u32 = tri_count(n_fcd_win);
  let win_bad_rel: u32 = n_fcd_win * n_pairs * 2u;
  let fcd_vals_rel: u32 = win_bad_rel + ((n_fcd_win + 1u) & (~1u));

  for (var rg: u32 = wgid.x; rg < total_grp; rg += nwg.x) {
    let row: u32 = rg / n_groups;
    let g: u32 = rg - row * n_groups;
    let v: u32 = g / n_modes;
    let m: u32 = g - v * n_modes;

    if (invalid_cfg) {
      if (ltid < 5u) {
        out_store_fp64(out_fcd_off + ((row * 5u + ltid) * n_groups + g) * 2u, nan_v);
      }
      workgroupBarrier();
      continue;
    }

    let rg_base: u32 = mf_fcd_scratch_off + rg * fcd_scratch_stride;
    let win_bad_off: u32 = rg_base + win_bad_rel;
    let fcd_vals_off: u32 = rg_base + fcd_vals_rel;

    // 1. Verify entire trace [0..w_len) is finite and all sliding windows succeeded
    if (ltid == 0u) {
      atomicStore(&s_bad_atomic, 0u);
    }
    workgroupBarrier();
    let total_samp: u32 = N * w_len;
    for (var idx: u32 = ltid; idx < total_samp; idx += 64u) {
      let i: u32 = idx / w_len;
      let t: u32 = idx - i * w_len;
      let e_i: u32 = (v * N + i) * n_modes + m;
      let xf: f32 = mf_f32(ts_base + (row * n_series + e_i) * w_len + t);
      if (!f32_isfinite(xf)) {
        atomicOr(&s_bad_atomic, 1u);
      }
    }
    for (var wk: u32 = ltid; wk < n_fcd_win; wk += 64u) {
      if (mf_words[win_bad_off + wk] != 0u) {
        atomicOr(&s_bad_atomic, 1u);
      }
    }
    workgroupBarrier();
    if (ltid == 0u) {
      wg_bad = atomicLoad(&s_bad_atomic);
    }
    let any_bad: u32 = workgroupUniformLoad(&wg_bad);
    if (any_bad != 0u) {
      if (ltid < 5u) {
        out_store_fp64(out_fcd_off + ((row * 5u + ltid) * n_groups + g) * 2u, nan_v);
      }
      workgroupBarrier();
      continue;
    }

    // 2. Compute FCD lower-triangle Pearson correlations across window pairs (a > b)
    if (ltid == 0u) {
      atomicStore(&s_bad_atomic, 0u);
    }
    workgroupBarrier();

    if (n_fcd_pairs >= 32u) {
      for (var q: u32 = ltid; q < n_fcd_pairs; q += 64u) {
        let ab: vec2<u32> = pair_to_ij(q);
        let ua_off: u32 = rg_base + ab.x * n_pairs * 2u;
        let ub_off: u32 = rg_base + ab.y * n_pairs * 2u;
        var dot: fp64 = FP64_ZERO;
        for (var p: u32 = 0u; p < n_pairs; p += 1u) {
          dot = fp64_fma(mf_fp64(ua_off + p * 2u), mf_fp64(ub_off + p * 2u), dot);
        }
        if (!fp64_isfinite(dot)) {
          atomicOr(&s_bad_atomic, 1u);
          mf_store_fp64(fcd_vals_off + q * 2u, FP64_ZERO);
        } else {
          var rv: fp64 = dot;
          if (fp64_gt(rv, FP64_ONE)) {
            rv = FP64_ONE;
          } else if (fp64_lt(rv, fp64_neg(FP64_ONE))) {
            rv = fp64_neg(FP64_ONE);
          }
          mf_store_fp64(fcd_vals_off + q * 2u, rv);
        }
      }
      workgroupBarrier();
    } else {
      for (var q: u32 = 0u; q < n_fcd_pairs; q += 1u) {
        let ab: vec2<u32> = pair_to_ij(q);
        let ua_off: u32 = rg_base + ab.x * n_pairs * 2u;
        let ub_off: u32 = rg_base + ab.y * n_pairs * 2u;
        var dot_loc: fp64 = FP64_ZERO;
        for (var p: u32 = ltid; p < n_pairs; p += 64u) {
          dot_loc = fp64_fma(mf_fp64(ua_off + p * 2u), mf_fp64(ub_off + p * 2u), dot_loc);
        }
        wg_mu[ltid] = dot_loc;
        workgroupBarrier();
        wg_reduce_sum_mu(ltid);
        if (ltid == 0u) {
          let dot: fp64 = wg_mu[0];
          if (!fp64_isfinite(dot)) {
            atomicOr(&s_bad_atomic, 1u);
            mf_store_fp64(fcd_vals_off + q * 2u, FP64_ZERO);
          } else {
            var rv: fp64 = dot;
            if (fp64_gt(rv, FP64_ONE)) {
              rv = FP64_ONE;
            } else if (fp64_lt(rv, fp64_neg(FP64_ONE))) {
              rv = fp64_neg(FP64_ONE);
            }
            mf_store_fp64(fcd_vals_off + q * 2u, rv);
          }
        }
        workgroupBarrier();
      }
    }

    if (ltid == 0u) {
      wg_bad = atomicLoad(&s_bad_atomic);
    }
    let bad_fcd: u32 = workgroupUniformLoad(&wg_bad);
    if (bad_fcd != 0u) {
      if (ltid < 5u) {
        out_store_fp64(out_fcd_off + ((row * 5u + ltid) * n_groups + g) * 2u, nan_v);
      }
      workgroupBarrier();
      continue;
    }

    // 3. Mean & population std of FCD values
    let n_fcd_pairs_f: fp64 = fp64_from_int(i32(n_fcd_pairs));
    var s1: fp64 = FP64_ZERO;
    for (var q: u32 = ltid; q < n_fcd_pairs; q += 64u) {
      s1 = fp64_add(s1, mf_fp64(fcd_vals_off + q * 2u));
    }
    wg_mu[ltid] = s1;
    workgroupBarrier();
    wg_reduce_sum_mu(ltid);
    let mean_v: fp64 = fp64_div(wg_mu[0], n_fcd_pairs_f);
    workgroupBarrier();

    var s2: fp64 = FP64_ZERO;
    for (var q: u32 = ltid; q < n_fcd_pairs; q += 64u) {
      let dv: fp64 = fp64_sub(mf_fp64(fcd_vals_off + q * 2u), mean_v);
      s2 = fp64_fma(dv, dv, s2);
    }
    wg_mu[ltid] = s2;
    workgroupBarrier();
    wg_reduce_sum_mu(ltid);

    // 4. In-place heapsort & quantiles on thread 0
    if (ltid == 0u) {
      let var_v: fp64 = fp64_div(wg_mu[0], n_fcd_pairs_f);
      let floor_v: fp64 = fp64_fmax_nan_safe(vec2<f32>(1.0e-30, 0.0), fp64_mul(vec2<f32>(1.0e-26, 0.0), fp64_sq(mean_v)));
      var std_v: fp64 = FP64_ZERO;
      if (fp64_gt(var_v, floor_v)) {
        std_v = fp64_sqrt(var_v);
      }
      heapsort_fp64(fcd_vals_off, n_fcd_pairs);
      let q25: fp64 = sorted_pct(fcd_vals_off, n_fcd_pairs, vec2<f32>(0.25, 0.0));
      let med: fp64 = sorted_median(fcd_vals_off, n_fcd_pairs);
      let q75: fp64 = sorted_pct(fcd_vals_off, n_fcd_pairs, vec2<f32>(0.75, 0.0));

      out_store_fp64(out_fcd_off + ((row * 5u + 0u) * n_groups + g) * 2u, mean_v);
      out_store_fp64(out_fcd_off + ((row * 5u + 1u) * n_groups + g) * 2u, std_v);
      out_store_fp64(out_fcd_off + ((row * 5u + 2u) * n_groups + g) * 2u, q25);
      out_store_fp64(out_fcd_off + ((row * 5u + 3u) * n_groups + g) * 2u, med);
      out_store_fp64(out_fcd_off + ((row * 5u + 4u) * n_groups + g) * 2u, q75);
    }
    workgroupBarrier();
  }
}
