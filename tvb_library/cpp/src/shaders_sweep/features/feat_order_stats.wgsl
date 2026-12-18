// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"

// Feature shader 15 (SweepShaderId::FeatOrderStats):
// Tier-2a order statistics & entropy (`feat_code 16..20`):
//   16: median, 17: mad, 18: median_abs_dev, 19: iqr, 20: entropy
// Uses iterative bottom-up in-place heapsort inside MonFeatArena scratch
// (`mf_order_scratch_off`) so shared memory usage is 0 B and arbitrary
// `n_emit_win` & dynamic `bins` are supported uniformly.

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
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let slot: u32 = pc.idx0;
  let B_batch: u32 = ubo.dims.x;
  let n_series: u32 = fs_desc(slot, 1u);
  let n: u32 = fs_desc(slot, 2u);
  let omask: u32 = fs_desc(slot, 6u);
  let bins: u32 = fs_desc(slot, 8u);
  let ts_base: u32 = fs_desc(slot, 14u);
  let ent_base: u32 = fs_desc(slot, 20u);
  let ent_cnt: u32 = fs_desc(slot, 21u);
  let scratch_base: u32 = fs_desc(slot, 22u);
  if (n_series == 0u || ent_cnt == 0u) {
    return;
  }

  let total: u32 = n_series * B_batch;
  let step_g: u32 = nwg.x * 64u;
  let nan_v: fp64 = fp64_nan();
  let hist_base: u32 = scratch_base + total * n * 2u;

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row: u32 = tid / n_series;
    let e: u32 = tid - row * n_series;
    let w_off: u32 = scratch_base + tid * n * 2u;
    let h_off: u32 = hist_base + tid * bins;
    let ts_off: u32 = ts_base + tid * n;

    var v_med: fp64 = nan_v;
    var v_mad: fp64 = nan_v;
    var v_mdad: fp64 = nan_v;
    var v_iqr: fp64 = nan_v;
    var v_ent: fp64 = nan_v;
    var all_fin: bool = (n > 0u);
    var sum_x: fp64 = FP64_ZERO;
    var lo: fp64 = FP64_ZERO;
    var hi: fp64 = FP64_ZERO;

    if (all_fin) {
      for (var t: u32 = 0u; t < n; t += 1u) {
        let xv: fp64 = fp64_from_float(mf_f32(ts_off + t));
        if (!fp64_isfinite(xv)) {
          all_fin = false;
          break;
        }
        mf_store_fp64(w_off + t * 2u, xv);
        sum_x = fp64_add(sum_x, xv);
        if (t == 0u) {
          lo = xv;
          hi = xv;
        } else {
          if (fp64_lt(xv, lo)) {
            lo = xv;
          }
          if (fp64_gt(xv, hi)) {
            hi = xv;
          }
        }
      }
    }

    if (all_fin) {
      let inv_n: fp64 = fp64_div(FP64_ONE, fp64_from_int(i32(n)));

      if ((omask & 2u) != 0u) {  // ORDER_MAD
        var mu: fp64 = fp64_div(sum_x, fp64_from_int(i32(n)));
        if (!fp64_isfinite(mu)) {
          mu = FP64_ZERO;
          for (var t: u32 = 0u; t < n; t += 1u) {
            mu = fp64_fma(mf_fp64(w_off + t * 2u), inv_n, mu);
          }
        }
        var asum: fp64 = FP64_ZERO;
        for (var t: u32 = 0u; t < n; t += 1u) {
          asum = fp64_add(asum, fp64_abs(fp64_sub(mf_fp64(w_off + t * 2u), mu)));
        }
        v_mad = fp64_mul(asum, inv_n);
        if (!fp64_isfinite(v_mad)) {
          v_mad = nan_v;
        }
      }

      if ((omask & 16u) != 0u && bins > 0u) {  // ORDER_ENTROPY
        var rng: fp64 = fp64_sub(hi, lo);
        var scale: fp64 = FP64_ONE;
        var lo_eff: fp64 = lo;
        if (!fp64_isfinite(rng)) {
          scale = FP64_HALF;
          lo_eff = fp64_mul(FP64_HALF, lo);
          rng = fp64_sub(fp64_mul(FP64_HALF, hi), lo_eff);
        }
        if (fp64_isfinite(rng) && fp64_ge(rng, FP64_ZERO)) {
          if (fp64_eq(rng, FP64_ZERO)) {
            rng = FP64_ONE;
          }
          for (var b: u32 = 0u; b < bins; b += 1u) {
            mf_words[h_off + b] = 0u;
          }
          var ok_h: bool = true;
          let d_bins: fp64 = fp64_from_int(i32(bins));
          for (var t: u32 = 0u; t < n; t += 1u) {
            let pos: fp64 = fp64_mul(fp64_div(fp64_sub(fp64_mul(scale, mf_fp64(w_off + t * 2u)), lo_eff), rng), d_bins);
            if (!fp64_isfinite(pos)) {
              ok_h = false;
              break;
            }
            var b: u32 = 0u;
            if (fp64_le(pos, FP64_ZERO)) {
              b = 0u;
            } else if (fp64_ge(pos, d_bins)) {
              b = bins - 1u;
            } else {
              b = u32(i32(fp64_to_float(fp64_floor(pos))));
              if (b >= bins) {
                b = bins - 1u;
              }
            }
            mf_words[h_off + b] += 1u;
          }
          if (ok_h) {
            var H: fp64 = FP64_ZERO;
            let eps: fp64 = vec2<f32>(1.0e-15, 0.0);
            for (var b: u32 = 0u; b < bins; b += 1u) {
              let cnt: u32 = mf_words[h_off + b];
              if (cnt > 0u) {
                let p: fp64 = fp64_mul(fp64_from_int(i32(cnt)), inv_n);
                H = fp64_sub(H, fp64_mul(p, fp64_log(fp64_add(p, eps))));
              }
            }
            v_ent = H;
          }
        }
      }

      if ((omask & (1u | 4u | 8u)) != 0u) {  // MEDIAN | MEDIAN_ABS_DEV | IQR
        heapsort_fp64(w_off, n);
        v_med = sorted_median(w_off, n);
        if ((omask & 8u) != 0u) {
          let q25: fp64 = sorted_pct(w_off, n, vec2<f32>(0.25, 0.0));
          let q75: fp64 = sorted_pct(w_off, n, vec2<f32>(0.75, 0.0));
          v_iqr = fp64_sub(q75, q25);
        }
        if ((omask & 4u) != 0u) {
          for (var t: u32 = 0u; t < n; t += 1u) {
            mf_store_fp64(w_off + t * 2u, fp64_abs(fp64_sub(mf_fp64(w_off + t * 2u), v_med)));
          }
          heapsort_fp64(w_off, n);
          v_mdad = sorted_median(w_off, n);
        }
      }
    }

    for (var ei: u32 = 0u; ei < ent_cnt; ei += 1u) {
      let fc: u32 = static_words[ent_base + ei * 4u + 0u];
      if (fc < 16u || fc > 20u) {
        continue;
      }
      let out_off: u32 = static_words[ent_base + ei * 4u + 1u];
      let dst: u32 = out_off + (row * n_series + e) * 2u;
      var val: fp64 = nan_v;
      if (fc == 16u) {
        val = v_med;
      } else if (fc == 17u) {
        val = v_mad;
      } else if (fc == 18u) {
        val = v_mdad;
      } else if (fc == 19u) {
        val = v_iqr;
      } else if (fc == 20u) {
        val = v_ent;
      }
      out_store_fp64(dst, val);
    }
  }
}
