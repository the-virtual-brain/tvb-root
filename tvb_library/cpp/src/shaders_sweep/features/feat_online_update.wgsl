// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"

// Feature shader 13 (SweepShaderId::FeatOnlineUpdate):
// Consumes newly emitted monitor sample in `staging_off` (`[e * B_stride + row]`)
// for feature slot `slot = pc.idx0` at relative window index `t_rel = pc.u0`.

// Bit flags & exponent scale packed in mf_words[nf_base + sr_idx]:
//   bits 0..4: NF_X=1, NF_SSQ=2, NF_M2=4, NF_M3=8, NF_M4=16
//   bit 15   : SCALE_SET = 0x8000u
//   bits 16..31: u32(k + 16384) where k in [-90, 90] (M_p scaled by 2^(-p*k))

fn online_scale_down(v_in: fp64, mult: i32, dk: i32) -> fp64 {
  if (dk == 0 || fp64_eq(v_in, FP64_ZERO)) {
    return v_in;
  }
  let s1: i32 = -(dk / 2);
  let s2: i32 = -(dk - (dk / 2));
  var v: fp64 = v_in;
  for (var i: i32 = 0; i < mult; i += 1) {
    if (s1 != 0) {
      v = fp64_ldexp(v, s1);
    }
    if (s2 != 0) {
      v = fp64_ldexp(v, s2);
    }
  }
  return v;
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let slot: u32 = pc.idx0;
  let t_rel: u32 = pc.u0;
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;

  let mi: u32 = fs_desc(slot, 0u);
  let n_series: u32 = fs_desc(slot, 1u);
  let n_emit_win: u32 = fs_desc(slot, 2u);
  let has_tier1: u32 = fs_desc(slot, 4u);
  let mf_online: u32 = fs_desc(slot, 13u);
  let mf_ts: u32 = fs_desc(slot, 14u);
  let stag_off: u32 = mn_desc(mi, 45u);
  if (n_series == 0u || n_emit_win == 0u || t_rel >= n_emit_win || stag_off == 0xFFFFFFFFu) {
    return;
  }

  let dt_samp: fp64 = f64_bits_to_fp64(vec2<u32>(fs_desc(slot, 17u), fs_desc(slot, 18u)));
  let total: u32 = n_series * B_batch;
  let step_g: u32 = nwg.x * 64u;
  let stride_sr: u32 = n_series * B_stride;
  let nf_base: u32 = mf_online + 24u * stride_sr;

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row: u32 = tid % B_batch;
    let e: u32 = tid / B_batch;
    let xf: f32 = mf_f32(stag_off + e * B_stride + row);

    if (mf_ts != 0xFFFFFFFFu) {
      mf_store_f32(mf_ts + ((row * n_series + e) * n_emit_win + t_rel), xf);
    }

    if (has_tier1 == 0u || mf_online == 0xFFFFFFFFu) {
      continue;
    }

    let sr_idx: u32 = e * B_stride + row;
    let x: fp64 = fp64_from_float(xf);

    if (t_rel == 0u) {
      if (!fp64_isfinite(x)) {
        mf_words[nf_base + sr_idx] = 31u;
        mf_store_fp64(mf_online + (0u * stride_sr + sr_idx) * 2u, x);
        mf_store_fp64(mf_online + (1u * stride_sr + sr_idx) * 2u, FP64_ZERO);
        mf_store_fp64(mf_online + (2u * stride_sr + sr_idx) * 2u, FP64_ZERO);
        mf_store_fp64(mf_online + (3u * stride_sr + sr_idx) * 2u, FP64_ZERO);
        mf_store_fp64(mf_online + (4u * stride_sr + sr_idx) * 2u, x);
        mf_store_fp64(mf_online + (5u * stride_sr + sr_idx) * 2u, x);
        mf_store_fp64(mf_online + (6u * stride_sr + sr_idx) * 2u, fp64_abs(x));
        mf_store_fp64(mf_online + (7u * stride_sr + sr_idx) * 2u, x);
        mf_store_fp64(mf_online + (8u * stride_sr + sr_idx) * 2u, FP64_ZERO);
        mf_store_fp64(mf_online + (9u * stride_sr + sr_idx) * 2u, x);
        mf_store_fp64(mf_online + (10u * stride_sr + sr_idx) * 2u, FP64_ZERO);
        mf_store_fp64(mf_online + (11u * stride_sr + sr_idx) * 2u, FP64_ZERO);
        continue;
      }
      var nf_word: u32 = 0u;
      var k: i32 = 0;
      if (!fp64_eq(x, FP64_ZERO)) {
        var ex: i32 = 0;
        let _mx: fp64 = fp64_frexp(x, &ex);
        if (ex > 16 || ex < -16) {
          k = clamp(ex, -90, 90);
          nf_word = 0x8000u | (u32(k + 16384) << 16u);
        }
      }
      let xs: fp64 = fp64_ldexp(x, -k);
      let xs2: fp64 = fp64_sq(xs);
      if (!fp64_isfinite(xs2)) {
        nf_word |= 2u;
      }
      mf_words[nf_base + sr_idx] = nf_word;
      mf_store_fp64(mf_online + (0u * stride_sr + sr_idx) * 2u, x);           // mean
      mf_store_fp64(mf_online + (1u * stride_sr + sr_idx) * 2u, FP64_ZERO);   // M2_s
      mf_store_fp64(mf_online + (2u * stride_sr + sr_idx) * 2u, FP64_ZERO);   // M3_s
      mf_store_fp64(mf_online + (3u * stride_sr + sr_idx) * 2u, FP64_ZERO);   // M4_s
      mf_store_fp64(mf_online + (4u * stride_sr + sr_idx) * 2u, x);           // min_v
      mf_store_fp64(mf_online + (5u * stride_sr + sr_idx) * 2u, x);           // max_v
      mf_store_fp64(mf_online + (6u * stride_sr + sr_idx) * 2u, fp64_abs(x)); // sum_abs
      mf_store_fp64(mf_online + (7u * stride_sr + sr_idx) * 2u, xs2);         // sum_sq_s
      mf_store_fp64(mf_online + (8u * stride_sr + sr_idx) * 2u, FP64_ZERO);   // sum_t_x
      mf_store_fp64(mf_online + (9u * stride_sr + sr_idx) * 2u, x);           // prev_x
      mf_store_fp64(mf_online + (10u * stride_sr + sr_idx) * 2u, FP64_ZERO);  // zero_crossings
      mf_store_fp64(mf_online + (11u * stride_sr + sr_idx) * 2u, FP64_ZERO);  // sum_trapz
    } else {
      var nf_word: u32 = mf_words[nf_base + sr_idx];
      if ((nf_word & 1u) != 0u || !fp64_isfinite(x)) {
        mf_words[nf_base + sr_idx] = nf_word | 31u;
        continue;
      }

      let scale_set: bool = (nf_word & 0x8000u) != 0u;
      var k: i32 = select(0, i32(nf_word >> 16u) - 16384, scale_set);

      let n0: fp64 = fp64_from_int(i32(t_rel));
      let n1: fp64 = fp64_from_int(i32(t_rel + 1u));
      let inv_n1: fp64 = fp64_div(FP64_ONE, n1);
      let c4: fp64 = fp64_add(fp64_sub(fp64_sq(n1), fp64_mul(vec2<f32>(3.0, 0.0), n1)),
                              vec2<f32>(3.0, 0.0));
      let c3: fp64 = fp64_sub(n1, FP64_TWO);
      let half_dt: fp64 = fp64_mul(FP64_HALF, dt_samp);

      let mu: fp64 = mf_fp64(mf_online + (0u * stride_sr + sr_idx) * 2u);
      var m2: fp64 = mf_fp64(mf_online + (1u * stride_sr + sr_idx) * 2u);
      var m3: fp64 = mf_fp64(mf_online + (2u * stride_sr + sr_idx) * 2u);
      var m4: fp64 = mf_fp64(mf_online + (3u * stride_sr + sr_idx) * 2u);
      var min_v: fp64 = mf_fp64(mf_online + (4u * stride_sr + sr_idx) * 2u);
      var max_v: fp64 = mf_fp64(mf_online + (5u * stride_sr + sr_idx) * 2u);
      var sabs: fp64 = mf_fp64(mf_online + (6u * stride_sr + sr_idx) * 2u);
      var ssq: fp64 = mf_fp64(mf_online + (7u * stride_sr + sr_idx) * 2u);
      var stx: fp64 = mf_fp64(mf_online + (8u * stride_sr + sr_idx) * 2u);
      let px: fp64 = mf_fp64(mf_online + (9u * stride_sr + sr_idx) * 2u);
      var zc: fp64 = mf_fp64(mf_online + (10u * stride_sr + sr_idx) * 2u);
      var trapz: fp64 = mf_fp64(mf_online + (11u * stride_sr + sr_idx) * 2u);

      if (fp64_lt(x, min_v)) {
        min_v = x;
      }
      if (fp64_gt(x, max_v)) {
        max_v = x;
      }
      sabs = fp64_add(sabs, fp64_abs(x));
      stx = fp64_fma(n0, x, stx);
      if (fp64_signbit(px) != fp64_signbit(x)) {
        zc = fp64_add(zc, FP64_ONE);
      }
      trapz = fp64_fma(fp64_add(px, x), half_dt, trapz);

      let delta: fp64 = fp64_sub(x, mu);
      var has_sig: bool = false;
      var e_sig: i32 = 0;
      if (!fp64_eq(x, FP64_ZERO)) {
        var ex: i32 = 0;
        let _mx: fp64 = fp64_frexp(x, &ex);
        e_sig = ex;
        has_sig = true;
      }
      if (!fp64_eq(delta, FP64_ZERO)) {
        var ed: i32 = 0;
        let _md: fp64 = fp64_frexp(delta, &ed);
        e_sig = select(ed, max(e_sig, ed), has_sig);
        has_sig = true;
      }
      if (has_sig) {
        var k_new: i32 = k;
        if (!scale_set && (e_sig > 16 || e_sig < -16)) {
          k_new = clamp(e_sig, -90, 90);
        } else if (e_sig > k + 16 && k < 90) {
          k_new = clamp(e_sig, k, 90);
        }
        if (k_new != k) {
          let dk: i32 = k_new - k;
          if ((nf_word & 2u) == 0u) {
            ssq = online_scale_down(ssq, 2, dk);
          }
          if ((nf_word & 4u) == 0u) {
            m2 = online_scale_down(m2, 2, dk);
          }
          if ((nf_word & 8u) == 0u) {
            m3 = online_scale_down(m3, 3, dk);
          }
          if ((nf_word & 16u) == 0u) {
            m4 = online_scale_down(m4, 4, dk);
          }
          k = k_new;
          nf_word = (nf_word & 0x0000FFFFu) | 0x8000u | (u32(k + 16384) << 16u);
        }
      }

      let delta_n: fp64 = fp64_mul(delta, inv_n1);
      let new_mu: fp64 = fp64_add(mu, delta_n);
      if (!fp64_isfinite(new_mu)) {
        nf_word |= 31u;
      }

      let xs: fp64 = fp64_ldexp(x, -k);
      let xs2: fp64 = fp64_sq(xs);
      ssq = fp64_add(ssq, xs2);
      if (!fp64_isfinite(ssq)) {
        nf_word |= 2u;
      }

      let ds: fp64 = fp64_ldexp(delta, -k);
      let ds_n: fp64 = fp64_mul(ds, inv_n1);
      let ds_n2: fp64 = fp64_sq(ds_n);
      let term1_s: fp64 = fp64_mul(ds, fp64_mul(ds_n, n0));

      let new_m4: fp64 = fp64_add(m4, fp64_sub(fp64_add(fp64_mul(fp64_mul(term1_s, ds_n2), c4),
                                                        fp64_mul(vec2<f32>(6.0, 0.0), fp64_mul(ds_n2, m2))),
                                               fp64_mul(vec2<f32>(4.0, 0.0), fp64_mul(ds_n, m3))));
      let new_m3: fp64 = fp64_sub(fp64_add(m3, fp64_mul(fp64_mul(term1_s, ds_n), c3)),
                                  fp64_mul(vec2<f32>(3.0, 0.0), fp64_mul(ds_n, m2)));
      let new_m2: fp64 = fp64_add(m2, term1_s);

      if (!fp64_isfinite(new_m2)) {
        nf_word |= 4u;
      }
      if (!fp64_isfinite(new_m3)) {
        nf_word |= 8u;
      }
      if (!fp64_isfinite(new_m4)) {
        nf_word |= 16u;
      }

      mf_words[nf_base + sr_idx] = nf_word;
      mf_store_fp64(mf_online + (0u * stride_sr + sr_idx) * 2u, new_mu);
      mf_store_fp64(mf_online + (1u * stride_sr + sr_idx) * 2u, new_m2);
      mf_store_fp64(mf_online + (2u * stride_sr + sr_idx) * 2u, new_m3);
      mf_store_fp64(mf_online + (3u * stride_sr + sr_idx) * 2u, new_m4);
      mf_store_fp64(mf_online + (4u * stride_sr + sr_idx) * 2u, min_v);
      mf_store_fp64(mf_online + (5u * stride_sr + sr_idx) * 2u, max_v);
      mf_store_fp64(mf_online + (6u * stride_sr + sr_idx) * 2u, sabs);
      mf_store_fp64(mf_online + (7u * stride_sr + sr_idx) * 2u, ssq);
      mf_store_fp64(mf_online + (8u * stride_sr + sr_idx) * 2u, stx);
      mf_store_fp64(mf_online + (9u * stride_sr + sr_idx) * 2u, x);
      mf_store_fp64(mf_online + (10u * stride_sr + sr_idx) * 2u, zc);
      mf_store_fp64(mf_online + (11u * stride_sr + sr_idx) * 2u, trapz);
    }
  }
}
