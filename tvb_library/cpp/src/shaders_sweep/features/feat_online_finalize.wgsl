// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"

// Feature shader 14 (SweepShaderId::FeatOnlineFinalize):
// Finalizes all 16 Tier-1 online features (`feat_code 0..15`) for slot `pc.idx0`.

fn online_unscale(v_in: fp64, mult: i32, k: i32) -> fp64 {
  if (k == 0 || mult == 0 || fp64_eq(v_in, FP64_ZERO)) {
    return v_in;
  }
  var v: fp64 = v_in;
  for (var i: i32 = 0; i < mult; i += 1) {
    v = fp64_ldexp(v, k);
  }
  return v;
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let slot: u32 = pc.idx0;
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let n_series: u32 = fs_desc(slot, 1u);
  let n_emit_win: u32 = fs_desc(slot, 2u);
  let mf_online: u32 = fs_desc(slot, 13u);
  let ent_base: u32 = fs_desc(slot, 20u);
  let ent_cnt: u32 = fs_desc(slot, 21u);
  if (n_series == 0u || ent_cnt == 0u) {
    return;
  }

  let stride_sr: u32 = n_series * B_stride;
  let nf_base: u32 = mf_online + 24u * stride_sr;
  var n_f: fp64 = FP64_ZERO;
  var inv_n: fp64 = FP64_ZERO;
  if (n_emit_win > 0u) {
    n_f = fp64_from_int(i32(n_emit_win));
    inv_n = fp64_div(FP64_ONE, n_f);
  }
  let scipy_res: fp64 = vec2<f32>(1e-15, -3.62749365e-24);
  let nan_v: fp64 = fp64_nan();
  let step_g: u32 = nwg.x * 64u;
  let total: u32 = n_series * B_batch;

  for (var ei: u32 = 0u; ei < ent_cnt; ei += 1u) {
    let fc: u32 = static_words[ent_base + ei * 4u + 0u];
    if (fc > 15u) {
      continue;
    }
    let out_off: u32 = static_words[ent_base + ei * 4u + 1u];
    let param0: u32 = static_words[ent_base + ei * 4u + 2u];

    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let e: u32 = tid / B_batch;
      let sr_idx: u32 = e * B_stride + row;
      let nf_word: u32 = mf_words[nf_base + sr_idx];
      let nf_flags: u32 = nf_word & 31u;
      let scale_set: bool = (nf_word & 0x8000u) != 0u;
      let k: i32 = select(0, clamp(i32(nf_word >> 16u) - 16384, -90, 90), scale_set);
      let bad_x: bool = (n_emit_win == 0u) || ((nf_flags & 1u) != 0u);
      let bad_ssq: bool = bad_x || ((nf_flags & 2u) != 0u);
      let bad_m2: bool = bad_x || ((nf_flags & 4u) != 0u);
      let bad_m3: bool = bad_m2 || ((nf_flags & 8u) != 0u);
      let bad_m4: bool = bad_m2 || ((nf_flags & 16u) != 0u);

      if (fc == 12u) {  // moments (order <= 4)
        let ord: u32 = min(param0, 4u);
        let n_comp: u32 = ord + 1u;
        if (bad_x) {
          for (var c: u32 = 0u; c < n_comp; c += 1u) {
            out_store_fp64(out_off + ((row * n_comp + c) * n_series + e) * 2u, nan_v);
          }
          continue;
        }
        out_store_fp64(out_off + ((row * n_comp + 0u) * n_series + e) * 2u, FP64_ONE);
        if (ord >= 1u) {
          out_store_fp64(out_off + ((row * n_comp + 1u) * n_series + e) * 2u, FP64_ZERO);
        }
        if (ord >= 2u) {
          let v2: fp64 = select(nan_v,
            online_unscale(fp64_div(mf_fp64(mf_online + (1u * stride_sr + sr_idx) * 2u), n_f), 2, k),
            !bad_m2);
          out_store_fp64(out_off + ((row * n_comp + 2u) * n_series + e) * 2u, v2);
        }
        if (ord >= 3u) {
          let v3: fp64 = select(nan_v,
            online_unscale(fp64_div(mf_fp64(mf_online + (2u * stride_sr + sr_idx) * 2u), n_f), 3, k),
            !bad_m3);
          out_store_fp64(out_off + ((row * n_comp + 3u) * n_series + e) * 2u, v3);
        }
        if (ord >= 4u) {
          let v4: fp64 = select(nan_v,
            online_unscale(fp64_div(mf_fp64(mf_online + (3u * stride_sr + sr_idx) * 2u), n_f), 4, k),
            !bad_m4);
          out_store_fp64(out_off + ((row * n_comp + 4u) * n_series + e) * 2u, v4);
        }
        continue;
      }

      let dst: u32 = out_off + (row * n_series + e) * 2u;
      if (bad_x) {
        out_store_fp64(dst, nan_v);
        continue;
      }
      var res: fp64 = nan_v;
      if (fc == 0u || fc == 8u) {  // mean / auc
        res = mf_fp64(mf_online + (0u * stride_sr + sr_idx) * 2u);
      } else if (fc == 1u) {  // var
        if (!bad_m2) {
          res = online_unscale(fp64_div(mf_fp64(mf_online + (1u * stride_sr + sr_idx) * 2u), n_f), 2, k);
        }
      } else if (fc == 2u) {  // std
        if (!bad_m2) {
          let v_s: fp64 = fp64_div(mf_fp64(mf_online + (1u * stride_sr + sr_idx) * 2u), n_f);
          if (fp64_gt(v_s, FP64_ZERO)) {
            res = online_unscale(fp64_sqrt(v_s), 1, k);
          } else {
            res = FP64_ZERO;
          }
        }
      } else if (fc == 3u) {  // min
        res = mf_fp64(mf_online + (4u * stride_sr + sr_idx) * 2u);
      } else if (fc == 4u) {  // max
        res = mf_fp64(mf_online + (5u * stride_sr + sr_idx) * 2u);
      } else if (fc == 5u) {  // rms
        if (!bad_ssq) {
          let ap_s: fp64 = fp64_div(mf_fp64(mf_online + (7u * stride_sr + sr_idx) * 2u), n_f);
          if (fp64_gt(ap_s, FP64_ZERO)) {
            res = online_unscale(fp64_sqrt(ap_s), 1, k);
          } else {
            res = FP64_ZERO;
          }
        }
      } else if (fc == 6u) {  // abs_energy
        if (!bad_ssq) {
          res = online_unscale(mf_fp64(mf_online + (7u * stride_sr + sr_idx) * 2u), 2, k);
        }
      } else if (fc == 7u) {  // average_power
        if (!bad_ssq) {
          res = online_unscale(fp64_div(mf_fp64(mf_online + (7u * stride_sr + sr_idx) * 2u), n_f), 2, k);
        }
      } else if (fc == 9u) {  // auc_trapz
        res = mf_fp64(mf_online + (11u * stride_sr + sr_idx) * 2u);
      } else if (fc == 10u) {  // zero_crossing
        res = mf_fp64(mf_online + (10u * stride_sr + sr_idx) * 2u);
      } else if (fc == 11u) {  // burstiness
        if (!bad_m2) {
          let mu: fp64 = mf_fp64(mf_online + (0u * stride_sr + sr_idx) * 2u);
          let v_s: fp64 = fp64_div(mf_fp64(mf_online + (1u * stride_sr + sr_idx) * 2u), n_f);
          var sig: fp64 = FP64_ZERO;
          if (fp64_gt(v_s, FP64_ZERO)) {
            sig = online_unscale(fp64_sqrt(v_s), 1, k);
          }
          let den: fp64 = fp64_add(mu, sig);
          if (fp64_eq(den, FP64_ZERO)) {
            res = FP64_ZERO;
          } else {
            res = fp64_div(fp64_sub(sig, mu), den);
          }
        }
      } else if (fc == 13u) {  // skewness
        if (!bad_m3 && n_emit_win > 1u) {
          let mu: fp64 = mf_fp64(mf_online + (0u * stride_sr + sr_idx) * 2u);
          let m2_s: fp64 = fp64_mul(mf_fp64(mf_online + (1u * stride_sr + sr_idx) * 2u), inv_n);
          let m3_s: fp64 = fp64_mul(mf_fp64(mf_online + (2u * stride_sr + sr_idx) * 2u), inv_n);
          let thr_s: fp64 = fp64_mul(scipy_res, fp64_ldexp(fp64_abs(mu), -k));
          if (fp64_le(m2_s, fp64_sq(thr_s))) {
            res = nan_v;
          } else {
            res = fp64_div(m3_s, fp64_mul(m2_s, fp64_sqrt(m2_s)));
          }
        }
      } else if (fc == 14u) {  // kurtosis
        if (!bad_m4 && n_emit_win > 1u) {
          let mu: fp64 = mf_fp64(mf_online + (0u * stride_sr + sr_idx) * 2u);
          let m2_s: fp64 = fp64_mul(mf_fp64(mf_online + (1u * stride_sr + sr_idx) * 2u), inv_n);
          let m4_s: fp64 = fp64_mul(mf_fp64(mf_online + (3u * stride_sr + sr_idx) * 2u), inv_n);
          let thr_s: fp64 = fp64_mul(scipy_res, fp64_ldexp(fp64_abs(mu), -k));
          if (fp64_le(m2_s, fp64_sq(thr_s))) {
            res = nan_v;
          } else {
            res = fp64_sub(fp64_div(m4_s, fp64_sq(m2_s)), vec2<f32>(3.0, 0.0));
          }
        }
      } else if (fc == 15u) {  // centroid
        let s: fp64 = mf_fp64(mf_online + (6u * stride_sr + sr_idx) * 2u);
        if (fp64_eq(s, FP64_ZERO)) {
          res = FP64_ZERO;
        } else {
          res = fp64_div(mf_fp64(mf_online + (8u * stride_sr + sr_idx) * 2u), s);
        }
      }
      out_store_fp64(dst, res);
    }
  }
}
