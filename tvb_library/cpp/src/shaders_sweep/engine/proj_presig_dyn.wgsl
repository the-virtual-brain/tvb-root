// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"

// Engine shader 3 (SweepShaderId::ProjPresigDyn):
// Handles CouplingKind::PreSigmoidalMosaicDynamic (9) and
//         CouplingKind::PreSigmoidalClassicDynamic (10)
//   pc.idx0 = pi (projection index)
//   pc.idx1 = base ring slot
//   pc.idx2 = `roi_c_off` when `csr_row_is_roi != 0 && tgt_state_is_roi == 0`
//   pc.u0   = 1 (Mosaic pass1 mean over edges / Classic pass1 write c_1), 0 (main accumulate)
//   pc.u1   = bit0: stage2; bit1: write_post_c
//   pc.u2   = 1u if multirate_interp (`pc.u0 == 0`), OR 1u if write c_1 (`ckind==10 && pc.u0 == 1`)
//   pc.u3   = `src_xi_roi_off`
//   pc.f0   = bitcast alpha
//   pc.f1   = channel index `ch`

fn read_ring_slot(src_s: u32, slot: u32, node: u32, mode: u32,
                  hist_n_nodes: u32, src_modes: u32, H_cap: u32,
                  rs: u32, row: u32, B_stride: u32) -> f32 {
  let ring_base: u32 = sn_desc(src_s, 59u);
  let nm: u32 = hist_n_nodes * src_modes;
  return sim_f32(ring_base + (((slot * H_cap + rs) * nm) + node * src_modes + mode) * B_stride + row);
}

fn read_src_tap(src_s: u32, slot: u32, raw_sv: u32, node: u32, mode: u32,
                hist_n_nodes: u32, src_nodes: u32, src_modes: u32, H_cap: u32,
                src_is_roi: u32, base_slot: u32, stage2: u32, mr_interp: u32,
                mr_alpha: f32, src_xi_roi_off: u32, idelay: u32,
                row: u32, B_stride: u32) -> f32 {
  if (stage2 != 0u) {
    if (idelay == 0u) {
      if (src_is_roi != 0u) {
        return sim_f32(src_xi_roi_off +
                       ((slot * hist_n_nodes + node) * src_modes + mode) * B_stride + row);
      }
      let xi_base: u32 = sn_desc(src_s, 46u);
      return sim_f32(xi_base +
                     ((raw_sv * src_nodes + node) * src_modes + mode) * B_stride + row);
    }
    let rs: u32 = (base_slot - idelay) & (H_cap - 1u);
    return read_ring_slot(src_s, slot, node, mode, hist_n_nodes, src_modes, H_cap, rs, row, B_stride);
  }
  if (mr_interp != 0u) {
    let s0: u32 = (base_slot - idelay - 1u) & (H_cap - 1u);
    let s1: u32 = (base_slot - idelay) & (H_cap - 1u);
    let b0: f32 = read_ring_slot(src_s, slot, node, mode, hist_n_nodes, src_modes, H_cap, s0, row, B_stride);
    let b1: f32 = read_ring_slot(src_s, slot, node, mode, hist_n_nodes, src_modes, H_cap, s1, row, B_stride);
    let a: f32 = select(mr_alpha, 0.0, idelay == 0u);
    return b0 + a * (b1 - b0);
  }
  let rs: u32 = (base_slot - idelay) & (H_cap - 1u);
  return read_ring_slot(src_s, slot, node, mode, hist_n_nodes, src_modes, H_cap, rs, row, B_stride);
}

fn read_edge_delay(src_s: u32, slot: u32, raw_sv: u32, node: u32, mode: u32,
                   hist_n_nodes: u32, src_nodes: u32, src_modes: u32, H_cap: u32,
                   src_is_roi: u32, base_slot: u32, stage2: u32, mr_interp: u32,
                   mr_alpha: f32, src_xi_roi_off: u32, delay_interp: u32,
                   has_cv_ov: u32, cv_const: f32, idelays_off: u32, idelays_w_off: u32,
                   lengths_off: u32, cv_w_off: u32, nz: u32,
                   row: u32, B_stride: u32) -> f32 {
  var cv_val: f32 = cv_const;
  if (has_cv_ov != 0u) {
    cv_val = sim_f32(cv_w_off + row);
  }
  let can_frac: bool = (delay_interp != 0u) && (lengths_off != 0xFFFFFFFFu) && (cv_val > 0.0);
  if (!can_frac) {
    var idelay: u32;
    if (has_cv_ov != 0u) {
      idelay = sim_words[idelays_w_off + nz * B_stride + row];
    } else {
      idelay = static_words[idelays_off + nz];
    }
    return read_src_tap(src_s, slot, raw_sv, node, mode, hist_n_nodes, src_nodes, src_modes,
                        H_cap, src_is_roi, base_slot, stage2, mr_interp, mr_alpha,
                        src_xi_roi_off, idelay, row, B_stride);
  }
  let length: fp64 = fp64_from_float(st_f32(lengths_off + nz));
  let cv: fp64 = fp64_from_float(cv_val);
  let dt_src: fp64 = fp64_from_float(bitcast<f32>(sn_desc(src_s, 22u)));
  var d_exact: fp64 = fp64_div(length, fp64_mul(cv, dt_src));
  if (fp64_lt(d_exact, FP64_ZERO) || !fp64_isfinite(d_exact)) {
    d_exact = FP64_ZERO;
  }
  let flo: fp64 = fp64_floor(d_exact);
  let d0: u32 = u32(i32(fp64_to_float(flo)));
  let frac: fp64 = fp64_sub(d_exact, flo);
  if (delay_interp == 1u) {
    let v0: f32 = read_src_tap(src_s, slot, raw_sv, node, mode, hist_n_nodes, src_nodes, src_modes,
                               H_cap, src_is_roi, base_slot, stage2, mr_interp, mr_alpha,
                               src_xi_roi_off, d0, row, B_stride);
    let v1: f32 = read_src_tap(src_s, slot, raw_sv, node, mode, hist_n_nodes, src_nodes, src_modes,
                               H_cap, src_is_roi, base_slot, stage2, mr_interp, mr_alpha,
                               src_xi_roi_off, d0 + 1u, row, B_stride);
    return fp64_to_float(fp64_add(fp64_mul(fp64_sub(FP64_ONE, frac), fp64_from_float(v0)),
                                  fp64_mul(frac, fp64_from_float(v1))));
  }
  let dm1: u32 = select(0u, d0 - 1u, d0 > 0u);
  let ym1: f32 = read_src_tap(src_s, slot, raw_sv, node, mode, hist_n_nodes, src_nodes, src_modes,
                              H_cap, src_is_roi, base_slot, stage2, mr_interp, mr_alpha,
                              src_xi_roi_off, dm1, row, B_stride);
  let y0: f32  = read_src_tap(src_s, slot, raw_sv, node, mode, hist_n_nodes, src_nodes, src_modes,
                              H_cap, src_is_roi, base_slot, stage2, mr_interp, mr_alpha,
                              src_xi_roi_off, d0, row, B_stride);
  let y1: f32  = read_src_tap(src_s, slot, raw_sv, node, mode, hist_n_nodes, src_nodes, src_modes,
                              H_cap, src_is_roi, base_slot, stage2, mr_interp, mr_alpha,
                              src_xi_roi_off, d0 + 1u, row, B_stride);
  let y2: f32  = read_src_tap(src_s, slot, raw_sv, node, mode, hist_n_nodes, src_nodes, src_modes,
                              H_cap, src_is_roi, base_slot, stage2, mr_interp, mr_alpha,
                              src_xi_roi_off, d0 + 2u, row, B_stride);
  let a: fp64 = frac;
  let a2: fp64 = fp64_sq(a);
  let a3: fp64 = fp64_mul(a2, a);
  let wm1: fp64 = fp64_sub(fp64_sub(a2, fp64_mul(FP64_HALF, a)), fp64_mul(FP64_HALF, a3));
  let w0: fp64  = fp64_add(fp64_sub(FP64_ONE, fp64_mul(vec2<f32>(2.5, 0.0), a2)),
                           fp64_mul(vec2<f32>(1.5, 0.0), a3));
  let w1: fp64  = fp64_sub(fp64_add(fp64_mul(FP64_HALF, a), fp64_mul(FP64_TWO, a2)),
                           fp64_mul(vec2<f32>(1.5, 0.0), a3));
  let w2: fp64  = fp64_sub(fp64_mul(FP64_HALF, a3), fp64_mul(FP64_HALF, a2));
  let res: fp64 = fp64_add(fp64_add(fp64_mul(wm1, fp64_from_float(ym1)), fp64_mul(w0, fp64_from_float(y0))),
                           fp64_add(fp64_mul(w1, fp64_from_float(y1)), fp64_mul(w2, fp64_from_float(y2))));
  return fp64_to_float(res);
}

fn eval_sig_fp64(H: fp64, Q: fp64, G: fp64, P: fp64, x0: fp64, thr: fp64) -> fp64 {
  let arg: fp64 = fp64_mul(G, fp64_sub(fp64_mul(P, x0), thr));
  return fp64_mul(H, fp64_add(Q, fp64_tanh(arg)));
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let pi: u32 = pc.idx0;
  let base_slot: u32 = pc.idx1;
  let stage2: u32 = (pc.u1 & 1u);
  let write_post_c: bool = (pc.u1 & 2u) != 0u;
  let mr_interp: u32 = select(0u, pc.u2, pc.u0 == 0u);
  let mr_alpha: f32 = bitcast<f32>(pc.f0);
  let src_xi_roi_off: u32 = pc.u3;
  let ch: u32 = pc.f1;
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let step_g: u32 = nwg.x * 64u;

  let src_s: u32 = pr_desc(pi, 0u);
  let tgt_s: u32 = pr_desc(pi, 1u);
  let n_rows: u32 = pr_desc(pi, 2u);
  let ckind: u32 = pr_desc(pi, 3u);
  let d_interp: u32 = pr_desc(pi, 4u);
  let csr_row_is_roi: u32 = pr_desc(pi, 7u);
  let src_is_roi: u32 = pr_desc(pi, 8u);
  let has_cv_ov: u32 = pr_desc(pi, 11u);
  let cv_const: f32 = bitcast<f32>(pr_desc(pi, 12u));
  let nnz_total: u32 = pr_desc(pi, 14u);
  let csc_off: u32 = pr_desc(pi, 15u);
  let indptr_off: u32 = pr_desc(pi, 16u);
  let indices_off: u32 = pr_desc(pi, 17u);
  let weights_off: u32 = pr_desc(pi, 18u);
  let idelays_off: u32 = pr_desc(pi, 19u);
  let lengths_off: u32 = pr_desc(pi, 20u);
  let mode_map_off: u32 = pr_desc(pi, 21u);
  let ch_desc_off: u32 = pr_desc(pi, 22u);
  let cfp_off: u32 = pr_desc(pi, 23u);
  let scale_off: u32 = pr_desc(pi, 24u);
  let cv_w_off: u32 = pr_desc(pi, 25u);
  let idelays_w_off: u32 = pr_desc(pi, 26u);
  let tmp_off: u32 = pr_desc(pi, 27u);

  let src_nodes: u32 = sn_desc(src_s, 3u);
  let src_hist_nodes: u32 = sn_desc(src_s, 5u);
  let src_modes: u32 = sn_desc(src_s, 4u);
  let H_cap: u32 = sn_desc(src_s, 7u);
  let tgt_nodes: u32 = sn_desc(tgt_s, 3u);
  let tgt_modes: u32 = sn_desc(tgt_s, 4u);
  var tgt_c_base: u32;
  if (write_post_c) {
    tgt_c_base = sn_desc(tgt_s, 54u);
  } else {
    tgt_c_base = sn_desc(tgt_s, 52u);
  }
  let nm_tgt: u32 = tgt_nodes * tgt_modes;
  let write_to_roi_buf: bool = (csr_row_is_roi != 0u);

  let slot0: u32 = static_words[ch_desc_off + ch * 8u + 0u];
  let slot1: u32 = static_words[ch_desc_off + ch * 8u + 1u];
  let tgt_cvar: u32 = static_words[ch_desc_off + ch * 8u + 2u];
  let tgt_scale: f32 = st_f32(ch_desc_off + ch * 8u + 4u);
  let raw_sv0: u32 = static_words[ch_desc_off + ch * 8u + 5u];
  let raw_sv1: u32 = static_words[ch_desc_off + ch * 8u + 6u];

  if (ckind == 9u) {  // PreSigmoidalMosaicDynamic
    if (pc.u0 == 1u) {
      let mr_p1: u32 = (pc.u2 & 1u);
      let total: u32 = src_modes * B_batch;
      var inv_nnz: fp64 = FP64_ZERO;
      if (nnz_total > 0u) {
        inv_nnz = fp64_div(FP64_ONE, fp64_from_int(i32(nnz_total)));
      }
      for (var tid: u32 = gid.x; tid < total; tid += step_g) {
        let row: u32 = tid % B_batch;
        let ms: u32 = tid / B_batch;
        var acc: fp64 = FP64_ZERO;
        for (var nz: u32 = 0u; nz < nnz_total; nz += 1u) {
          let col: u32 = static_words[indices_off + nz];
          let v1: f32 = read_edge_delay(src_s, slot1, raw_sv1, col, ms, src_hist_nodes, src_nodes, src_modes,
                                        H_cap, src_is_roi, base_slot, stage2, mr_p1, mr_alpha,
                                        src_xi_roi_off, d_interp, has_cv_ov, cv_const, idelays_off,
                                        idelays_w_off, lengths_off, cv_w_off, nz, row, B_stride);
          acc = fp64_add(acc, fp64_from_float(v1));
        }
        sim_store_f32(tmp_off + ms * B_stride + row, fp64_to_float(fp64_mul(acc, inv_nnz)));
      }
      return;
    }

    let total: u32 = n_rows * tgt_modes * B_batch;
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let rem: u32 = tid / B_batch;
      let mt: u32 = rem % tgt_modes;
      let i: u32 = rem / tgt_modes;
      let H: fp64 = fp64_from_float(sim_f32(cfp_off + 0u * B_stride + row));
      let Q: fp64 = fp64_from_float(sim_f32(cfp_off + 1u * B_stride + row));
      let G: fp64 = fp64_from_float(sim_f32(cfp_off + 2u * B_stride + row));
      let P: fp64 = fp64_from_float(sim_f32(cfp_off + 3u * B_stride + row));
      let gT: bool = sim_f32(cfp_off + 5u * B_stride + row) > 0.5;
      let sc: f32 = sim_f32(scale_off + row) * tgt_scale;
      let e_beg: u32 = static_words[indptr_off + i];
      let e_end: u32 = static_words[indptr_off + i + 1u];
      var acc_out: fp64 = FP64_ZERO;

      for (var ms: u32 = 0u; ms < src_modes; ms += 1u) {
        let mm: f32 = st_f32(mode_map_off + ms * tgt_modes + mt);
        if (mm == 0.0) {
          continue;
        }
        var thr_g: fp64 = FP64_ZERO;
        if (gT) {
          thr_g = fp64_from_float(sim_f32(tmp_off + ms * B_stride + row));
        }
        var gx: fp64 = FP64_ZERO;
        for (var nz: u32 = e_beg; nz < e_end; nz += 1u) {
          let col: u32 = static_words[indices_off + nz];
          let w: f32 = st_f32(weights_off + nz);
          let v0: f32 = read_edge_delay(src_s, slot0, raw_sv0, col, ms, src_hist_nodes, src_nodes, src_modes,
                                        H_cap, src_is_roi, base_slot, stage2, mr_interp, mr_alpha,
                                        src_xi_roi_off, d_interp, has_cv_ov, cv_const, idelays_off,
                                        idelays_w_off, lengths_off, cv_w_off, nz, row, B_stride);
          var thr: fp64 = thr_g;
          if (!gT) {
            let v1: f32 = read_edge_delay(src_s, slot1, raw_sv1, col, ms, src_hist_nodes, src_nodes, src_modes,
                                          H_cap, src_is_roi, base_slot, stage2, mr_interp, mr_alpha,
                                          src_xi_roi_off, d_interp, has_cv_ov, cv_const, idelays_off,
                                          idelays_w_off, lengths_off, cv_w_off, nz, row, B_stride);
            thr = fp64_from_float(v1);
          }
          let sig_v: fp64 = eval_sig_fp64(H, Q, G, P, fp64_from_float(v0), thr);
          gx = fp64_add(gx, fp64_mul(fp64_from_float(w), sig_v));
        }
        acc_out = fp64_add(acc_out, fp64_mul(fp64_from_float(mm * sc), gx));
      }
      let contrib: f32 = fp64_to_float(acc_out);
      if (write_to_roi_buf) {
        sim_store_f32(pc.idx2 + ((ch * n_rows + i) * tgt_modes + mt) * B_stride + row, contrib);
      } else {
        let dst_off: u32 = tgt_c_base + (tgt_cvar * nm_tgt + i * tgt_modes + mt) * B_stride + row;
        sim_store_f32(dst_off, sim_f32(dst_off) + contrib);
      }
    }
    return;
  }

  // PreSigmoidalClassicDynamic (10)
  let csc_indptr: u32 = static_words[csc_off + 0u];
  let csc_weights: u32 = static_words[csc_off + 2u];
  let csc_orig_nz: u32 = static_words[csc_off + 3u];
  let diag_nz_off: u32 = static_words[csc_off + 4u];
  let col0_nz_off: u32 = static_words[csc_off + 5u];

  if (pc.u0 == 1u) {
    if (pc.u2 == 0u) {
      return;  // tgt.n_cvar < 2 or tgt_cvar != 0
    }
    let rmap_off: u32 = sn_desc(tgt_s, 38u);
    let total: u32 = tgt_nodes * tgt_modes * B_batch;
    var inv_n: fp64 = FP64_ZERO;
    if (n_rows > 0u) {
      inv_n = fp64_div(FP64_ONE, fp64_from_int(i32(n_rows)));
    }
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let rem: u32 = tid / B_batch;
      let mt: u32 = rem % tgt_modes;
      let v: u32 = rem / tgt_modes;
      var r: u32 = v;
      if (csr_row_is_roi != 0u) {
        r = static_words[rmap_off + v];
      }
      let gT: bool = sim_f32(cfp_off + 5u * B_stride + row) > 0.5;
      let sc: f32 = sim_f32(scale_off + row) * tgt_scale;
      var d_val: f32;
      if (gT) {
        var sum_d: fp64 = FP64_ZERO;
        for (var k: u32 = 0u; k < n_rows; k += 1u) {
          sum_d = fp64_add(sum_d, fp64_from_float(sim_f32(tmp_off + k * B_stride + row)));
        }
        d_val = fp64_to_float(fp64_mul(sum_d, inv_n));
      } else {
        d_val = sim_f32(tmp_off + r * B_stride + row);
      }
      let dst1: u32 = tgt_c_base + (1u * nm_tgt + v * tgt_modes + mt) * B_stride + row;
      sim_store_f32(dst1, sim_f32(dst1) + sc * d_val);
    }
    return;
  }

  // Pass 0: scatter-free CSC gather into col j for c_0, plus ms==0 diag_ps -> tmp_off
  let total: u32 = n_rows * tgt_modes * B_batch;
  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row: u32 = tid % B_batch;
    let rem: u32 = tid / B_batch;
    let mt: u32 = rem % tgt_modes;
    let j: u32 = rem / tgt_modes;

    let H: fp64 = fp64_from_float(sim_f32(cfp_off + 0u * B_stride + row));
    let Q: fp64 = fp64_from_float(sim_f32(cfp_off + 1u * B_stride + row));
    let G: fp64 = fp64_from_float(sim_f32(cfp_off + 2u * B_stride + row));
    let P: fp64 = fp64_from_float(sim_f32(cfp_off + 3u * B_stride + row));
    let gT: bool = sim_f32(cfp_off + 5u * B_stride + row) > 0.5;
    let sc: f32 = sim_f32(scale_off + row) * tgt_scale;

    let e_beg: u32 = static_words[csc_indptr + j];
    let e_end: u32 = static_words[csc_indptr + j + 1u];
    let nz_j0: u32 = static_words[col0_nz_off + j];
    let nz_jj: u32 = static_words[diag_nz_off + j];

    var c0_acc: fp64 = FP64_ZERO;
    for (var ms: u32 = 0u; ms < src_modes; ms += 1u) {
      let mm: f32 = st_f32(mode_map_off + ms * tgt_modes + mt);
      var thr_col: fp64 = FP64_ZERO;
      if (gT && nz_j0 != 0xFFFFFFFFu && (mm != 0.0 || (mt == 0u && ms == 0u))) {
        let t0: f32 = read_edge_delay(src_s, slot1, raw_sv1, 0u, ms, src_hist_nodes, src_nodes, src_modes,
                                      H_cap, src_is_roi, base_slot, stage2, mr_interp, mr_alpha,
                                      src_xi_roi_off, d_interp, has_cv_ov, cv_const, idelays_off,
                                      idelays_w_off, lengths_off, cv_w_off, nz_j0, row, B_stride);
        thr_col = fp64_from_float(t0);
      }

      if (mm != 0.0) {
        var gx: fp64 = FP64_ZERO;
        for (var e: u32 = e_beg; e < e_end; e += 1u) {
          let w: f32 = st_f32(csc_weights + e);
          let orig_nz: u32 = static_words[csc_orig_nz + e];
          let v0: f32 = read_edge_delay(src_s, slot0, raw_sv0, j, ms, src_hist_nodes, src_nodes, src_modes,
                                        H_cap, src_is_roi, base_slot, stage2, mr_interp, mr_alpha,
                                        src_xi_roi_off, d_interp, has_cv_ov, cv_const, idelays_off,
                                        idelays_w_off, lengths_off, cv_w_off, orig_nz, row, B_stride);
          var thr: fp64 = thr_col;
          if (!gT) {
            let v1: f32 = read_edge_delay(src_s, slot1, raw_sv1, j, ms, src_hist_nodes, src_nodes, src_modes,
                                          H_cap, src_is_roi, base_slot, stage2, mr_interp, mr_alpha,
                                          src_xi_roi_off, d_interp, has_cv_ov, cv_const, idelays_off,
                                          idelays_w_off, lengths_off, cv_w_off, orig_nz, row, B_stride);
            thr = fp64_from_float(v1);
          }
          let aij: fp64 = eval_sig_fp64(H, Q, G, P, fp64_from_float(v0), thr);
          gx = fp64_add(gx, fp64_mul(fp64_from_float(w), aij));
        }
        c0_acc = fp64_add(c0_acc, fp64_mul(fp64_from_float(mm * sc), gx));
      }

      if (mt == 0u && ms == 0u) {
        var dval: fp64;
        if (nz_jj != 0xFFFFFFFFu) {
          let v0d: f32 = read_edge_delay(src_s, slot0, raw_sv0, j, 0u, src_hist_nodes, src_nodes, src_modes,
                                         H_cap, src_is_roi, base_slot, stage2, mr_interp, mr_alpha,
                                         src_xi_roi_off, d_interp, has_cv_ov, cv_const, idelays_off,
                                         idelays_w_off, lengths_off, cv_w_off, nz_jj, row, B_stride);
          var thr_d: fp64 = thr_col;
          if (!gT) {
            let v1d: f32 = read_edge_delay(src_s, slot1, raw_sv1, j, 0u, src_hist_nodes, src_nodes, src_modes,
                                           H_cap, src_is_roi, base_slot, stage2, mr_interp, mr_alpha,
                                           src_xi_roi_off, d_interp, has_cv_ov, cv_const, idelays_off,
                                           idelays_w_off, lengths_off, cv_w_off, nz_jj, row, B_stride);
            thr_d = fp64_from_float(v1d);
          }
          dval = eval_sig_fp64(H, Q, G, P, fp64_from_float(v0d), thr_d);
        } else {
          if (gT) {
            dval = eval_sig_fp64(H, Q, G, P, FP64_ZERO, thr_col);
          } else {
            dval = fp64_mul(H, Q);
          }
        }
        sim_store_f32(tmp_off + j * B_stride + row, fp64_to_float(dval));
      }
    }

    let contrib: f32 = fp64_to_float(c0_acc);
    if (write_to_roi_buf) {
      sim_store_f32(pc.idx2 + ((ch * n_rows + j) * tgt_modes + mt) * B_stride + row, contrib);
    } else {
      let dst0: u32 = tgt_c_base + (tgt_cvar * nm_tgt + j * tgt_modes + mt) * B_stride + row;
      sim_store_f32(dst0, sim_f32(dst0) + contrib);
    }
  }
}
