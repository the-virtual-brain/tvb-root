// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"
// @include "common/tvb_monitor_common.wgsl"

// Monitor shader 9 (SweepShaderId::MonWindowAvg):
// Handles SampleMode::WindowAverage (1) and ClassicZeroInitWindow (2).
//   pc.idx0 = monitor index `mi`
//   pc.idx1 = emit_idx (used when pc.u0 == 1)
//   pc.u0   = 0: accumulate current sample (emit if full window reached)
//             1: emit now (WindowAverage full window emit OR flush_partial_tail!)
//   pc.u1   = window slot (for ClassicZeroInitWindow: `(m_step % istep)` 0-based)
//             OR `accum_count` (>= 1) when emitting

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mi: u32 = pc.idx0;
  let emit_idx: u32 = pc.idx1;
  let mode: u32 = pc.u0;
  let param: u32 = pc.u1;
  let smode: u32 = mn_desc(mi, 1u);
  let istep: u32 = mn_desc(mi, 2u);
  let n_voi: u32 = mn_desc(mi, 6u);
  let n_space: u32 = mn_desc(mi, 7u);
  let n_out_m: u32 = mn_desc(mi, 9u);
  let mf_off: u32 = mn_desc(mi, 42u);
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let n_elem: u32 = n_voi * n_space * n_out_m;
  let total: u32 = n_elem * B_batch;
  let step_g: u32 = nwg.x * 64u;

  if (smode == 2u) {  // ClassicZeroInitWindow
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let e: u32 = tid / B_batch;
      let m_out: u32 = e % n_out_m;
      let rem: u32 = e / n_out_m;
      let sp: u32 = rem % n_space;
      let v: u32 = rem / n_space;

      let s_val: f32 = mon_eval_sample_elem(mi, v, sp, m_out, row, B_stride);
      let slot: u32 = param;  // 0 .. istep-1
      mf_store_f32(mf_off + (slot * n_elem + e) * B_stride + row, s_val);

      if (mode == 1u) {
        var acc: fp64 = FP64_ZERO;
        for (var r: u32 = 0u; r < istep; r += 1u) {
          acc = fp64_add(acc, fp64_from_float(mf_f32(mf_off + (r * n_elem + e) * B_stride + row)));
        }
        let out_v: f32 = fp64_to_float(fp64_div(acc, fp64_from_int(i32(istep))));
        mon_emit_elem(mi, emit_idx, e, n_elem, row, B_stride, out_v);
      }
    }
    return;
  }

  // SampleMode::WindowAverage: `mf_off` stores fp64 `accum` (n_elem * B_stride pairs)
  // Special mode `pc.u2 == 2u`: non-destructive flush_partial_tail ONLY (no sample record)
  if (pc.u2 == 2u) {
    let inv: fp64 = fp64_div(FP64_ONE, fp64_from_int(i32(param)));
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let e: u32 = tid / B_batch;
      let acc: fp64 = mf_fp64(mf_off + (e * B_stride + row) * 2u);
      let out_v: f32 = fp64_to_float(fp64_mul(acc, inv));
      mon_emit_elem(mi, emit_idx, e, n_elem, row, B_stride, out_v);
    }
    return;
  }

  // Special mode `pc.u2 == 1u`: 2-sample accumulation reading step `t` from xi_off (46u)
  // and step `t+1` from x_off (45u), emitting iff `mode == 1u`.
  if (pc.u2 == 1u) {
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let e: u32 = tid / B_batch;
      let m_out: u32 = e % n_out_m;
      let rem: u32 = e / n_out_m;
      let sp: u32 = rem % n_space;
      let v: u32 = rem / n_space;
      let s0: f32 = mon_eval_sample_elem_from(mi, v, sp, m_out, row, B_stride, 46u);
      let s1: f32 = mon_eval_sample_elem_from(mi, v, sp, m_out, row, B_stride, 45u);
      let aoff: u32 = mf_off + (e * B_stride + row) * 2u;
      let acc: fp64 = fp64_add(fp64_add(mf_fp64(aoff), fp64_from_float(s0)),
                               fp64_from_float(s1));
      if (mode == 1u) {
        let out_v: f32 = fp64_to_float(fp64_div(acc, fp64_from_int(i32(istep))));
        mon_emit_elem(mi, emit_idx, e, n_elem, row, B_stride, out_v);
        mf_store_fp64(aoff, FP64_ZERO);
      } else {
        mf_store_fp64(aoff, acc);
      }
    }
    return;
  }

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row: u32 = tid % B_batch;
    let e: u32 = tid / B_batch;
    let m_out: u32 = e % n_out_m;
    let rem: u32 = e / n_out_m;
    let sp: u32 = rem % n_space;
    let v: u32 = rem / n_space;
    let s_val: f32 = mon_eval_sample_elem(mi, v, sp, m_out, row, B_stride);
    let aoff: u32 = mf_off + (e * B_stride + row) * 2u;
    let acc: fp64 = fp64_add(mf_fp64(aoff), fp64_from_float(s_val));
    if (mode == 1u) {
      let out_v: f32 = fp64_to_float(fp64_div(acc, fp64_from_int(i32(istep))));
      mon_emit_elem(mi, emit_idx, e, n_elem, row, B_stride, out_v);
      mf_store_fp64(aoff, FP64_ZERO);
    } else {
      mf_store_fp64(aoff, acc);
    }
  }
}
