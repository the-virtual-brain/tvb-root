// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"
// @include "common/tvb_monitor_common.wgsl"

// Monitor shader 10 (SweepShaderId::MonHrfBold):
// Bold (11) and BoldRegionROI (12):
//   mf_state_off layout:
//     [0 .. ii * src_elems * B_stride * 2u)       : interim_stock (fp64)
//     [+  .. (+ S * src_elems * B_stride * 2u))  : hrf_stock (fp64)
//   Dispatch sequence per Bold step (monitor clock tick `m_step >= 1`):
//     1) pc.u0 == 0: write current sample to `interim_stock[slot_i]`;
//                    if `(pc.u1 & 1u) != 0` push `mean(interim_stock)` -> `hrf_stock[srow]` (`pc.idx2 = srow`).
//     2) if `(pc.u1 & 2u) != 0`:
//        - Bold (kind==11): pc.u0 == 1 emits directly (`pc.idx1 = emit_idx`, `pc.idx2 = r`).
//        - BoldRegionROI (kind==12):
//          pc.u0 == 2 computes vertex BOLD -> `vert_bold_tmp`;
//          pc.u0 == 3 averages `vert_bold_tmp` over ROI (`roi_csr_off`) -> `mon_emit_elem`!

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mi: u32 = pc.idx0;
  let emit_idx: u32 = pc.idx1;
  let srow_or_r: u32 = pc.idx2;
  let op: u32 = pc.u0;
  let flags: u32 = pc.u1;
  let slot_i: u32 = pc.u2;

  let n_voi: u32 = mn_desc(mi, 6u);
  let n_space: u32 = mn_desc(mi, 7u);
  let src_nodes: u32 = mn_desc(mi, 8u);
  let n_out_m: u32 = mn_desc(mi, 9u);
  let ii: u32 = mn_desc(mi, 13u);
  let S: u32 = mn_desc(mi, 14u);
  let first_ord: bool = (mn_desc(mi, 15u) != 0u);
  let k1_v0: fp64 = f64_bits_to_fp64(vec2<u32>(mn_desc(mi, 28u), mn_desc(mi, 29u)));
  let hrf_kern_off: u32 = mn_desc(mi, 41u);
  let mf_off: u32 = mn_desc(mi, 42u);
  let roi_aux_off: u32 = mn_desc(mi, 46u);

  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let src_elems: u32 = n_voi * src_nodes * n_out_m;
  let out_elems: u32 = n_voi * n_space * n_out_m;
  let int_off: u32 = mf_off;
  let hrf_off: u32 = int_off + ii * src_elems * B_stride * 2u;
  let vtmp_off: u32 = hrf_off + S * src_elems * B_stride * 2u;
  let step_g: u32 = nwg.x * 64u;

  if (op == 0u) {
    let total: u32 = src_elems * B_batch;
    let inv_ii: fp64 = fp64_div(FP64_ONE, fp64_from_int(i32(ii)));
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let e: u32 = tid / B_batch;
      let m_out: u32 = e % n_out_m;
      let rem: u32 = e / n_out_m;
      let node: u32 = rem % src_nodes;
      let v: u32 = rem / src_nodes;
      let s_val: f32 = mon_read_src_node_mode(mi, v, node, m_out, row, B_stride);
      mf_store_fp64(int_off + ((slot_i * src_elems + e) * B_stride + row) * 2u,
                    fp64_from_float(s_val));
      if ((flags & 1u) != 0u) {
        var acc: fp64 = FP64_ZERO;
        for (var q: u32 = 0u; q < ii; q += 1u) {
          acc = fp64_add(acc, mf_fp64(int_off + ((q * src_elems + e) * B_stride + row) * 2u));
        }
        mf_store_fp64(hrf_off + ((srow_or_r * src_elems + e) * B_stride + row) * 2u,
                      fp64_mul(acc, inv_ii));
      }
    }
    return;
  }

  if (op == 1u || op == 2u) {
    let total: u32 = src_elems * B_batch;
    var r_mod: u32 = 0u;
    if (S > 0u) {
      r_mod = srow_or_r % S;
    }
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let e: u32 = tid / B_batch;
      var acc: fp64 = FP64_ZERO;
      for (var q: u32 = 0u; q < S; q += 1u) {
        let hk: u32 = (q + S - r_mod) % S;
        let kw: fp64 = st_fp64(hrf_kern_off + hk * 2u);
        let xv: fp64 = mf_fp64(hrf_off + ((q * src_elems + e) * B_stride + row) * 2u);
        acc = fp64_fma(kw, xv, acc);
      }
      if (first_ord) {
        acc = fp64_mul(fp64_sub(acc, FP64_ONE), k1_v0);
      }
      if (op == 1u) {
        mon_emit_elem(mi, emit_idx, e, out_elems, row, B_stride, fp64_to_float(acc));
      } else {
        mf_store_fp64(vtmp_off + (e * B_stride + row) * 2u, acc);
      }
    }
    return;
  }

  // op == 3u: BoldRegionROI ROI reduction
  // roi_aux_off: [0..src_nodes-1]: roi_mapping, [+..+2*n_space]: inv_roi_counts(fp64),
  //              [+..+n_space+1]: roi_ptr, [+..+src_nodes]: roi_vert
  let inv_off: u32 = roi_aux_off + src_nodes;
  let ptr_off: u32 = inv_off + n_space * 2u;
  let vert_off: u32 = ptr_off + (n_space + 1u);
  let total: u32 = out_elems * B_batch;
  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row: u32 = tid % B_batch;
    let e: u32 = tid / B_batch;
    let m_out: u32 = e % n_out_m;
    let rem: u32 = e / n_out_m;
    let roi: u32 = rem % n_space;
    let v: u32 = rem / n_space;
    let eb: u32 = static_words[ptr_off + roi];
    let ee: u32 = static_words[ptr_off + roi + 1u];
    var acc: fp64 = FP64_ZERO;
    for (var q: u32 = eb; q < ee; q += 1u) {
      let node: u32 = static_words[vert_off + q];
      let ve: u32 = (v * src_nodes + node) * n_out_m + m_out;
      acc = fp64_add(acc, mf_fp64(vtmp_off + (ve * B_stride + row) * 2u));
    }
    let inv_cnt: fp64 = st_fp64(inv_off + roi * 2u);
    mon_emit_elem(mi, emit_idx, e, out_elems, row, B_stride,
                  fp64_to_float(fp64_mul(acc, inv_cnt)));
  }
}
