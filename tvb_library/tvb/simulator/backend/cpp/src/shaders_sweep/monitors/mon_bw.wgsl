// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"
// @include "common/tvb_monitor_common.wgsl"

// Monitor shader 11 (SweepShaderId::MonBw):
// Balloon-Windkessel (13): `n_voi == 1`, `n_out_modes == 1` (or reduced).
// Per-row state layout at `mf_state_off`:
//   [0 .. 12*n_space*B_stride): per-(r, row) 6 fp64 values: (signal, inflow, volume, deoxy, drive_sum, bold_sum)
// Poison flags live in FlagsArena at `pois_off = mn_desc(mi, 31u)`.
// Dispatches:
//   pc.u0 == 0: accumulate `sample` into `drive_sum` & set poison flag if !isfinite(sample);
//   pc.u0 == 1: at closed 10 ms boundary (drive_count == bw_drive_steps):
//               advance 2 x 5 ms RK4 in fp64 for every (r, row); on domain failure mark poison flag;
//   pc.u0 == 2: emit mean(bold_sum / (2 * bw_bold_steps)) or NaN if poisoned.

fn bw_pos_fin(x: fp64) -> bool {
  return fp64_isfinite(x) && fp64_gt(x, FP64_ZERO);
}

fn bw_valid_state(s: fp64, f: fp64, v: fp64, q: fp64) -> bool {
  return fp64_isfinite(s) && bw_pos_fin(f) && bw_pos_fin(v) && bw_pos_fin(q);
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mi: u32 = pc.idx0;
  let emit_idx: u32 = pc.idx1;
  let op: u32 = pc.u0;
  let n_space: u32 = mn_desc(mi, 7u);
  let bw_drive_steps: u32 = mn_desc(mi, 16u);
  let bw_bold_steps: u32 = mn_desc(mi, 17u);
  let baseline: fp64 = f64_bits_to_fp64(vec2<u32>(mn_desc(mi, 24u), mn_desc(mi, 25u)));
  let d_scale: fp64 = f64_bits_to_fp64(vec2<u32>(mn_desc(mi, 26u), mn_desc(mi, 27u)));
  let bwp_off: u32 = mn_desc(mi, 30u);
  let pois_off: u32 = mn_desc(mi, 31u);
  let mf_off: u32 = mn_desc(mi, 42u);
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let step_g: u32 = nwg.x * 64u;

  if (op == 0u) {
    // Check finiteness across all nodes of each row and accumulate drive_sum
    let total: u32 = n_space * B_batch;
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let r: u32 = tid / B_batch;
      let s_val: f32 = mon_eval_sample_elem(mi, 0u, r, 0u, row, B_stride);
      if (f32_isnan(s_val) || f32_isinf(s_val)) {
        flag_mark_bw_poison(pois_off, row);
        continue;
      }
      if (flag_load_bw_poison(pois_off, row) != 0u) {
        continue;
      }
      let d_off: u32 = mf_off + ((4u * n_space + r) * B_stride + row) * 2u;
      mf_store_fp64(d_off, fp64_add(mf_fp64(d_off), fp64_from_float(s_val)));
    }
    return;
  }

  // Preload BW parameters
  let p_ts: fp64  = st_fp64(bwp_off + 0u);   // signal_decay_s
  let p_tf: fp64  = st_fp64(bwp_off + 2u);   // flow_feedback_s2
  let p_to: fp64  = st_fp64(bwp_off + 4u);   // transit_time_s
  let p_alp: fp64 = st_fp64(bwp_off + 6u);   // grubb_exponent
  let p_e0: fp64  = st_fp64(bwp_off + 8u);   // resting_extraction
  let p_ir: fp64  = st_fp64(bwp_off + 10u);  // intravascular_ratio
  let p_f0: fp64  = st_fp64(bwp_off + 12u);  // frequency_offset_hz
  let p_r0: fp64  = st_fp64(bwp_off + 14u);  // relaxation_rate_per_s
  let p_te: fp64  = st_fp64(bwp_off + 16u);  // echo_time_s
  let p_v0: fp64  = st_fp64(bwp_off + 18u);  // resting_blood_volume

  let h: fp64 = vec2<f32>(0.005, 0.0);
  let half_h: fp64 = vec2<f32>(0.0025, 0.0);
  let inv_6: fp64 = vec2<f32>(1.66666672e-1, -4.96705392e-9);
  let h_6: fp64 = fp64_mul(h, inv_6);
  let out_exp: fp64 = fp64_div(FP64_ONE, p_alp);
  let log_unex: fp64 = fp64_log1p(fp64_neg(p_e0));
  let ex_echo: fp64 = fp64_mul(p_e0, p_te);
  let k1: fp64 = fp64_mul(vec2<f32>(4.30000019, -1.90734863e-7), fp64_mul(p_f0, ex_echo));
  let k2: fp64 = fp64_mul(p_ir, fp64_mul(p_r0, ex_echo));
  let k3: fp64 = fp64_sub(FP64_ONE, p_ir);
  let inv_ds: fp64 = fp64_div(FP64_ONE, fp64_from_int(i32(bw_drive_steps)));
  let inv_2bs: fp64 = fp64_div(FP64_ONE, fp64_from_int(i32(2u * bw_bold_steps)));

  if (op == 1u) {
    let total: u32 = n_space * B_batch;
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let r: u32 = tid / B_batch;
      if (flag_load_bw_poison(pois_off, row) != 0u) {
        continue;
      }
      let ds_off: u32 = mf_off + ((4u * n_space + r) * B_stride + row) * 2u;
      let d_sum: fp64 = mf_fp64(ds_off);
      mf_store_fp64(ds_off, FP64_ZERO);
      let drive: fp64 = fp64_mul(fp64_sub(fp64_mul(d_sum, inv_ds), baseline), d_scale);

      var s: fp64 = mf_fp64(mf_off + ((0u * n_space + r) * B_stride + row) * 2u);
      var f: fp64 = mf_fp64(mf_off + ((1u * n_space + r) * B_stride + row) * 2u);
      var v: fp64 = mf_fp64(mf_off + ((2u * n_space + r) * B_stride + row) * 2u);
      var q: fp64 = mf_fp64(mf_off + ((3u * n_space + r) * B_stride + row) * 2u);
      var b_sum: fp64 = mf_fp64(mf_off + ((5u * n_space + r) * B_stride + row) * 2u);
      var fail: bool = !fp64_isfinite(drive) || !bw_valid_state(s, f, v, q);

      for (var sub: i32 = 0; sub < 2 && !fail; sub += 1) {
        // stage a
        let out_a: fp64 = fp64_pow(v, out_exp);
        let ex_a: fp64 = fp64_neg(fp64_expm1(fp64_div(log_unex, f)));
        let ds_a: fp64 = fp64_sub(fp64_sub(drive, fp64_div(s, p_ts)), fp64_div(fp64_sub(f, FP64_ONE), p_tf));
        let df_a: fp64 = s;
        let dv_a: fp64 = fp64_div(fp64_sub(f, out_a), p_to);
        let dq_a: fp64 = fp64_div(fp64_sub(fp64_div(fp64_mul(f, ex_a), p_e0), fp64_div(fp64_mul(out_a, q), v)), p_to);

        let sb: fp64 = fp64_fma(half_h, ds_a, s);
        let fb: fp64 = fp64_fma(half_h, df_a, f);
        let vb: fp64 = fp64_fma(half_h, dv_a, v);
        let qb: fp64 = fp64_fma(half_h, dq_a, q);
        if (!bw_valid_state(sb, fb, vb, qb)) {
          fail = true;
          break;
        }
        let out_b: fp64 = fp64_pow(vb, out_exp);
        let ex_b: fp64 = fp64_neg(fp64_expm1(fp64_div(log_unex, fb)));
        let ds_b: fp64 = fp64_sub(fp64_sub(drive, fp64_div(sb, p_ts)), fp64_div(fp64_sub(fb, FP64_ONE), p_tf));
        let df_b: fp64 = sb;
        let dv_b: fp64 = fp64_div(fp64_sub(fb, out_b), p_to);
        let dq_b: fp64 = fp64_div(fp64_sub(fp64_div(fp64_mul(fb, ex_b), p_e0), fp64_div(fp64_mul(out_b, qb), vb)), p_to);

        let sc: fp64 = fp64_fma(half_h, ds_b, s);
        let fc: fp64 = fp64_fma(half_h, df_b, f);
        let vc: fp64 = fp64_fma(half_h, dv_b, v);
        let qc: fp64 = fp64_fma(half_h, dq_b, q);
        if (!bw_valid_state(sc, fc, vc, qc)) {
          fail = true;
          break;
        }
        let out_c: fp64 = fp64_pow(vc, out_exp);
        let ex_c: fp64 = fp64_neg(fp64_expm1(fp64_div(log_unex, fc)));
        let ds_c: fp64 = fp64_sub(fp64_sub(drive, fp64_div(sc, p_ts)), fp64_div(fp64_sub(fc, FP64_ONE), p_tf));
        let df_c: fp64 = sc;
        let dv_c: fp64 = fp64_div(fp64_sub(fc, out_c), p_to);
        let dq_c: fp64 = fp64_div(fp64_sub(fp64_div(fp64_mul(fc, ex_c), p_e0), fp64_div(fp64_mul(out_c, qc), vc)), p_to);

        let sd: fp64 = fp64_fma(h, ds_c, s);
        let fd: fp64 = fp64_fma(h, df_c, f);
        let vd: fp64 = fp64_fma(h, dv_c, v);
        let qd: fp64 = fp64_fma(h, dq_c, q);
        if (!bw_valid_state(sd, fd, vd, qd)) {
          fail = true;
          break;
        }
        let out_d: fp64 = fp64_pow(vd, out_exp);
        let ex_d: fp64 = fp64_neg(fp64_expm1(fp64_div(log_unex, fd)));
        let ds_d: fp64 = fp64_sub(fp64_sub(drive, fp64_div(sd, p_ts)), fp64_div(fp64_sub(fd, FP64_ONE), p_tf));
        let df_d: fp64 = sd;
        let dv_d: fp64 = fp64_div(fp64_sub(fd, out_d), p_to);
        let dq_d: fp64 = fp64_div(fp64_sub(fp64_div(fp64_mul(fd, ex_d), p_e0), fp64_div(fp64_mul(out_d, qd), vd)), p_to);

        s = fp64_fma(h_6, fp64_add(fp64_add(ds_a, ds_d), fp64_mul(FP64_TWO, fp64_add(ds_b, ds_c))), s);
        f = fp64_fma(h_6, fp64_add(fp64_add(df_a, df_d), fp64_mul(FP64_TWO, fp64_add(df_b, df_c))), f);
        v = fp64_fma(h_6, fp64_add(fp64_add(dv_a, dv_d), fp64_mul(FP64_TWO, fp64_add(dv_b, dv_c))), v);
        q = fp64_fma(h_6, fp64_add(fp64_add(dq_a, dq_d), fp64_mul(FP64_TWO, fp64_add(dq_b, dq_c))), q);
        if (!bw_valid_state(s, f, v, q)) {
          fail = true;
          break;
        }

        let b_step: fp64 = fp64_mul(
            p_v0,
            fp64_add(fp64_mul(k1, fp64_sub(FP64_ONE, q)),
                     fp64_add(fp64_mul(k2, fp64_sub(FP64_ONE, fp64_div(q, v))),
                              fp64_mul(k3, fp64_sub(FP64_ONE, v)))));
        b_sum = fp64_add(b_sum, b_step);
        if (!fp64_isfinite(b_sum)) {
          fail = true;
          break;
        }
      }

      if (fail) {
        flag_mark_bw_poison(pois_off, row);
      } else {
        mf_store_fp64(mf_off + ((0u * n_space + r) * B_stride + row) * 2u, s);
        mf_store_fp64(mf_off + ((1u * n_space + r) * B_stride + row) * 2u, f);
        mf_store_fp64(mf_off + ((2u * n_space + r) * B_stride + row) * 2u, v);
        mf_store_fp64(mf_off + ((3u * n_space + r) * B_stride + row) * 2u, q);
        mf_store_fp64(mf_off + ((5u * n_space + r) * B_stride + row) * 2u, b_sum);
      }
    }
    return;
  }

  // op == 2u: emit BOLD sample (after domain failures across all nodes were propagated!)
  let total: u32 = n_space * B_batch;
  let qnan: f32 = f32_nan();
  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row: u32 = tid % B_batch;
    let r: u32 = tid / B_batch;
    if (flag_load_bw_poison(pois_off, row) != 0u) {
      mon_emit_elem(mi, emit_idx, r, n_space, row, B_stride, qnan);
      continue;
    }
    let b_off: u32 = mf_off + ((5u * n_space + r) * B_stride + row) * 2u;
    let b_sum: fp64 = mf_fp64(b_off);
    mf_store_fp64(b_off, FP64_ZERO);
    mon_emit_elem(mi, emit_idx, r, n_space, row, B_stride,
                  fp64_to_float(fp64_mul(b_sum, inv_2bs)));
  }
}
