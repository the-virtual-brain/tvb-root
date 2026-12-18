// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"

// Feature shader 17 (SweepShaderId::FeatSpectralReduce):
// Computes Tier-2b spectral outputs (`feat_code 21..24`):
//   21: psd_raw (`(row, e, k)`)
//   22: spectrum_stats (`[fmean, fpeak, total]` per `(row, e)`)
//   23: spectrum_auc (`sum(psd)` over `f in [lo, hi]` or all bins)
//   24: spectrum_moments (`M[0]=total, M[k]=sum(f^k * psd)/total` for `k=1..order`, NO k!)

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let slot: u32 = pc.idx0;
  let B_batch: u32 = ubo.dims.x;
  let n_series: u32 = fs_desc(slot, 1u);
  let n_emit: u32 = fs_desc(slot, 2u);
  let n_freq: u32 = fs_desc(slot, 10u);
  let wdesc: u32 = fs_desc(slot, 15u);
  let psd_base: u32 = fs_desc(slot, 19u);
  let ent_base: u32 = fs_desc(slot, 20u);
  let ent_cnt: u32 = fs_desc(slot, 21u);
  if (n_series == 0u || ent_cnt == 0u) {
    return;
  }

  let nan_v: fp64 = fp64_nan();
  var M: u32 = 0u;
  var L: u32 = 0u;
  var is_pow2: bool = true;
  var freqs_off: u32 = 0u;
  if (wdesc != 0xFFFFFFFFu) {
    M = static_words[wdesc + 0u];
    L = static_words[wdesc + 1u];
    is_pow2 = (static_words[wdesc + 2u] != 0u);
    var extra: u32 = 0u;
    if (!is_pow2) {
      extra = M * 4u + L * 4u;
    }
    freqs_off = wdesc + 6u + M * 2u + n_freq * 2u + (L >> 1u) * 4u + extra;
  }

  let has_band: bool = (ubo.feat_cfg.w != 0u);
  let band_lo: fp64 = f64_bits_to_fp64(vec2<u32>(ubo.band_bits.x, ubo.band_bits.y));
  let band_hi: fp64 = f64_bits_to_fp64(vec2<u32>(ubo.band_bits.z, ubo.band_bits.w));
  let total_ser: u32 = n_series * B_batch;
  let step_g: u32 = nwg.x * 64u;

  for (var ei: u32 = 0u; ei < ent_cnt; ei += 1u) {
    let fc: u32 = static_words[ent_base + ei * 4u + 0u];
    if (fc < 21u || fc > 24u) {
      continue;
    }
    let out_off: u32 = static_words[ent_base + ei * 4u + 1u];
    let param0: u32 = static_words[ent_base + ei * 4u + 2u];

    if (fc == 21u) {  // psd_raw
      if (n_emit == 0u || n_freq == 0u) {
        continue;
      }
      let total_bins: u32 = total_ser * n_freq;
      for (var tid: u32 = gid.x; tid < total_bins; tid += step_g) {
        let p: fp64 = mf_fp64(psd_base + tid * 2u);
        out_store_fp64(out_off + tid * 2u, p);
      }
      continue;
    }

    for (var sid: u32 = gid.x; sid < total_ser; sid += step_g) {
      let row: u32 = sid / n_series;
      let e: u32 = sid - row * n_series;
      let sp_off: u32 = psd_base + sid * n_freq * 2u;

      if (n_emit == 0u || n_freq == 0u || wdesc == 0xFFFFFFFFu) {
        if (fc == 22u) {
          for (var c: u32 = 0u; c < 3u; c += 1u) {
            out_store_fp64(out_off + ((row * 3u + c) * n_series + e) * 2u, nan_v);
          }
        } else if (fc == 23u) {
          out_store_fp64(out_off + (row * n_series + e) * 2u, nan_v);
        } else {
          let nc: u32 = param0 + 1u;
          for (var c: u32 = 0u; c < nc; c += 1u) {
            out_store_fp64(out_off + ((row * nc + c) * n_series + e) * 2u, nan_v);
          }
        }
        continue;
      }

      var bad: bool = false;
      for (var k: u32 = 0u; k < n_freq; k += 1u) {
        if (!fp64_isfinite(mf_fp64(sp_off + k * 2u))) {
          bad = true;
          break;
        }
      }
      if (bad) {
        if (fc == 22u) {
          for (var c: u32 = 0u; c < 3u; c += 1u) {
            out_store_fp64(out_off + ((row * 3u + c) * n_series + e) * 2u, nan_v);
          }
        } else if (fc == 23u) {
          out_store_fp64(out_off + (row * n_series + e) * 2u, nan_v);
        } else {
          let nc: u32 = param0 + 1u;
          for (var c: u32 = 0u; c < nc; c += 1u) {
            out_store_fp64(out_off + ((row * nc + c) * n_series + e) * 2u, nan_v);
          }
        }
        continue;
      }

      if (fc == 23u) {  // spectrum_auc
        var sum_p: fp64 = FP64_ZERO;
        for (var k: u32 = 0u; k < n_freq; k += 1u) {
          let fk: fp64 = st_fp64(freqs_off + k * 2u);
          if (!has_band || (fp64_ge(fk, band_lo) && fp64_le(fk, band_hi))) {
            sum_p = fp64_add(sum_p, mf_fp64(sp_off + k * 2u));
          }
        }
        out_store_fp64(out_off + (row * n_series + e) * 2u, sum_p);
      } else if (fc == 22u) {  // spectrum_stats: [fmean, fpeak, total]
        var total_p: fp64 = FP64_ZERO;
        var fp_sum: fp64 = FP64_ZERO;
        var best_p: fp64 = mf_fp64(sp_off);
        var fpeak: fp64 = st_fp64(freqs_off);
        for (var k: u32 = 0u; k < n_freq; k += 1u) {
          let pk: fp64 = mf_fp64(sp_off + k * 2u);
          let fk: fp64 = st_fp64(freqs_off + k * 2u);
          total_p = fp64_add(total_p, pk);
          fp_sum = fp64_fma(fk, pk, fp_sum);
          if (k > 0u && fp64_gt(pk, best_p)) {
            best_p = pk;
            fpeak = fk;
          }
        }
        var fmean: fp64 = FP64_ZERO;
        if (!fp64_eq(total_p, FP64_ZERO)) {
          fmean = fp64_div(fp_sum, total_p);
        }
        out_store_fp64(out_off + ((row * 3u + 0u) * n_series + e) * 2u, fmean);
        out_store_fp64(out_off + ((row * 3u + 1u) * n_series + e) * 2u, fpeak);
        out_store_fp64(out_off + ((row * 3u + 2u) * n_series + e) * 2u, total_p);
      } else {  // 24: spectrum_moments
        let ord: u32 = param0;
        let nc: u32 = ord + 1u;
        var total_p: fp64 = FP64_ZERO;
        for (var k: u32 = 0u; k < n_freq; k += 1u) {
          total_p = fp64_add(total_p, mf_fp64(sp_off + k * 2u));
        }
        out_store_fp64(out_off + ((row * nc + 0u) * n_series + e) * 2u, total_p);
        let zero_tot: bool = fp64_eq(total_p, FP64_ZERO);
        for (var m: u32 = 1u; m <= ord; m += 1u) {
          if (zero_tot) {
            out_store_fp64(out_off + ((row * nc + m) * n_series + e) * 2u, FP64_ZERO);
            continue;
          }
          var m_acc: fp64 = FP64_ZERO;
          for (var k: u32 = 0u; k < n_freq; k += 1u) {
            let fk: fp64 = st_fp64(freqs_off + k * 2u);
            let pk: fp64 = mf_fp64(sp_off + k * 2u);
            var fpow: fp64 = FP64_ONE;
            for (var p: u32 = 0u; p < m; p += 1u) {
              fpow = fp64_mul(fpow, fk);
            }
            m_acc = fp64_fma(fpow, pk, m_acc);
          }
          out_store_fp64(out_off + ((row * nc + m) * n_series + e) * 2u,
                         fp64_div(m_acc, total_p));
        }
      }
    }
  }
}
