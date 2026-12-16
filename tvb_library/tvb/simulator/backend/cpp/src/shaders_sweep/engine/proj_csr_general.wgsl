// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"
// @include "common/tvb_couplings.wgsl"

// Engine shader 2 (SweepShaderId::ProjCsrGeneral):
//   pc.u0 == 1: Zero `c_off` (`pc.u1 == 0`) or `post_c_off` (`pc.u1 != 0`) for subnet `s = pc.idx0`.
//   pc.u0 == 2: Copy `c_off` -> `pre_c_off` (`pc.u1 == 0`) or `post_c_off` (`pc.u1 != 0`)
//               for subnet `s = pc.idx0`.
//   pc.u0 == 3: Expand ROI coupling buffer `SimArena[pc.idx2]` into target `c_off` (`(pc.u1 & 2u) == 0`)
//               or `post_c_off` (`(pc.u1 & 2u) != 0`) for projection `pi = pc.idx0`, channel `ch = pc.f1`.
//   pc.u0 == 4: 2-step CSR retrieval (`!has_pre && !csr_row_is_roi && !stage2 && !mr_interp`),
//               writing step `t` into `tgt_c_base` and step `t+1` into `pc.idx2` (`c2_off`).
//   pc.u0 == 0: Evaluate general CSR projection `pi = pc.idx0`, channel `ch = pc.f1`:
//               pc.idx1 = base ring slot (`t_abs` in stage2, `(t1-1)/K` in multirate interp, else `intra_base`)
//               pc.idx2 = `roi_c_off` when `csr_row_is_roi != 0`
//               pc.idx3 = `tgt_x_roi_off` when `has_pre != 0 && tgt_state_is_roi != 0`
//               pc.u1   = bit0: stage2; bit1: write_post_c; bit2: overwrite_dst (skip ZeroCoupling)
//               pc.u2   = 1u if multirate_interp (`!stage2 && Ksrc > 1 && !is_intra`), else 0u
//               pc.u3   = `src_xi_roi_off` when `stage2 && src_is_roi != 0`
//               pc.f0   = bitcast alpha for multirate_interp
//               pc.f1   = channel index `ch`

fn read_ring_slot(src_s: u32, slot: u32, node: u32, mode: u32,
                  hist_n_nodes: u32, src_n_modes: u32, H_cap: u32,
                  rs: u32, row: u32, B_stride: u32) -> f32 {
  let ring_base: u32 = sn_desc(src_s, 59u);
  let nm: u32 = hist_n_nodes * src_n_modes;
  let off: u32 = ring_base + (((slot * H_cap + rs) * nm) + node * src_n_modes + mode) * B_stride + row;
  return sim_f32(off);
}

fn read_src_tap(src_s: u32, slot: u32, raw_sv: u32, node: u32, mode: u32,
                hist_n_nodes: u32, src_n_nodes: u32, src_n_modes: u32, H_cap: u32,
                src_is_roi: u32, base_slot: u32, stage2: u32, mr_interp: u32,
                mr_alpha: f32, src_xi_roi_off: u32, idelay: u32,
                row: u32, B_stride: u32) -> f32 {
  if (stage2 != 0u) {
    if (idelay == 0u) {
      if (src_is_roi != 0u) {
        return sim_f32(src_xi_roi_off +
                       ((slot * hist_n_nodes + node) * src_n_modes + mode) * B_stride + row);
      }
      let xi_base: u32 = sn_desc(src_s, 46u);
      return sim_f32(xi_base +
                     ((raw_sv * src_n_nodes + node) * src_n_modes + mode) * B_stride + row);
    }
    let rs: u32 = (base_slot - idelay) & (H_cap - 1u);
    return read_ring_slot(src_s, slot, node, mode, hist_n_nodes, src_n_modes, H_cap, rs, row, B_stride);
  }
  if (mr_interp != 0u) {
    let s0: u32 = (base_slot - idelay - 1u) & (H_cap - 1u);
    let s1: u32 = (base_slot - idelay) & (H_cap - 1u);
    let b0: f32 = read_ring_slot(src_s, slot, node, mode, hist_n_nodes, src_n_modes, H_cap, s0, row, B_stride);
    let b1: f32 = read_ring_slot(src_s, slot, node, mode, hist_n_nodes, src_n_modes, H_cap, s1, row, B_stride);
    let a: f32 = select(mr_alpha, 0.0, idelay == 0u);
    return b0 + a * (b1 - b0);
  }
  let rs: u32 = (base_slot - idelay) & (H_cap - 1u);
  return read_ring_slot(src_s, slot, node, mode, hist_n_nodes, src_n_modes, H_cap, rs, row, B_stride);
}

fn read_ring_interp(src_s: u32, slot: u32, raw_sv: u32, node: u32, mode: u32,
                    hist_n_nodes: u32, src_n_nodes: u32, src_n_modes: u32, H_cap: u32,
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
    return read_src_tap(src_s, slot, raw_sv, node, mode, hist_n_nodes, src_n_nodes,
                        src_n_modes, H_cap, src_is_roi, base_slot, stage2, mr_interp,
                        mr_alpha, src_xi_roi_off, idelay, row, B_stride);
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
    let v0: f32 = read_src_tap(src_s, slot, raw_sv, node, mode, hist_n_nodes, src_n_nodes,
                               src_n_modes, H_cap, src_is_roi, base_slot, stage2, mr_interp,
                               mr_alpha, src_xi_roi_off, d0, row, B_stride);
    let v1: f32 = read_src_tap(src_s, slot, raw_sv, node, mode, hist_n_nodes, src_n_nodes,
                               src_n_modes, H_cap, src_is_roi, base_slot, stage2, mr_interp,
                               mr_alpha, src_xi_roi_off, d0 + 1u, row, B_stride);
    return fp64_to_float(fp64_add(fp64_mul(fp64_sub(FP64_ONE, frac), fp64_from_float(v0)),
                                  fp64_mul(frac, fp64_from_float(v1))));
  }
  let dm1: u32 = select(0u, d0 - 1u, d0 > 0u);
  let ym1: f32 = read_src_tap(src_s, slot, raw_sv, node, mode, hist_n_nodes, src_n_nodes,
                              src_n_modes, H_cap, src_is_roi, base_slot, stage2, mr_interp,
                              mr_alpha, src_xi_roi_off, dm1, row, B_stride);
  let y0: f32  = read_src_tap(src_s, slot, raw_sv, node, mode, hist_n_nodes, src_n_nodes,
                              src_n_modes, H_cap, src_is_roi, base_slot, stage2, mr_interp,
                              mr_alpha, src_xi_roi_off, d0, row, B_stride);
  let y1: f32  = read_src_tap(src_s, slot, raw_sv, node, mode, hist_n_nodes, src_n_nodes,
                              src_n_modes, H_cap, src_is_roi, base_slot, stage2, mr_interp,
                              mr_alpha, src_xi_roi_off, d0 + 1u, row, B_stride);
  let y2: f32  = read_src_tap(src_s, slot, raw_sv, node, mode, hist_n_nodes, src_n_nodes,
                              src_n_modes, H_cap, src_is_roi, base_slot, stage2, mr_interp,
                              mr_alpha, src_xi_roi_off, d0 + 2u, row, B_stride);
  let a: fp64 = frac;
  let a2: fp64 = fp64_sq(a);
  let a3: fp64 = fp64_mul(a2, a);
  let half_f: fp64 = FP64_HALF;
  let wm1: fp64 = fp64_sub(fp64_sub(a2, fp64_mul(half_f, a)), fp64_mul(half_f, a3));
  let w0: fp64  = fp64_add(fp64_sub(FP64_ONE, fp64_mul(vec2<f32>(2.5, 0.0), a2)),
                           fp64_mul(vec2<f32>(1.5, 0.0), a3));
  let w1: fp64  = fp64_sub(fp64_add(fp64_mul(half_f, a), fp64_mul(FP64_TWO, a2)),
                           fp64_mul(vec2<f32>(1.5, 0.0), a3));
  let w2: fp64  = fp64_sub(fp64_mul(half_f, a3), fp64_mul(half_f, a2));
  let res: fp64 = fp64_add(fp64_add(fp64_mul(wm1, fp64_from_float(ym1)), fp64_mul(w0, fp64_from_float(y0))),
                           fp64_add(fp64_mul(w1, fp64_from_float(y1)), fp64_mul(w2, fp64_from_float(y2))));
  return fp64_to_float(res);
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let step_g: u32 = nwg.x * 64u;

  if (pc.u0 == 1u) {
    let s: u32 = pc.idx0;
    let total: u32 = sn_desc(s, 1u) * sn_desc(s, 3u) * sn_desc(s, 4u) * B_batch;
    var c_base: u32;
    if (pc.u1 == 0u) {
      c_base = sn_desc(s, 52u);
    } else {
      c_base = sn_desc(s, 54u);
    }
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let rem: u32 = tid / B_batch;
      sim_store_f32(c_base + rem * B_stride + row, 0.0);
    }
    return;
  }

  if (pc.u0 == 2u) {
    let s: u32 = pc.idx0;
    let total: u32 = sn_desc(s, 1u) * sn_desc(s, 3u) * sn_desc(s, 4u) * B_batch;
    let src: u32 = sn_desc(s, 52u);
    var dst: u32;
    if (pc.u1 == 0u) {
      dst = sn_desc(s, 53u);
    } else {
      dst = sn_desc(s, 54u);
    }
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let rem: u32 = tid / B_batch;
      sim_store_f32(dst + rem * B_stride + row, sim_f32(src + rem * B_stride + row));
    }
    return;
  }

  let pi: u32 = pc.idx0;
  let src_s: u32 = pr_desc(pi, 0u);
  let tgt_s: u32 = pr_desc(pi, 1u);
  let n_csr_rows: u32 = pr_desc(pi, 2u);
  let cfun_id: i32 = i32(pr_desc(pi, 3u));
  let delay_interp: u32 = pr_desc(pi, 4u);
  let has_pre: u32 = pr_desc(pi, 5u);
  let csr_row_is_roi: u32 = pr_desc(pi, 7u);
  let src_is_roi: u32 = pr_desc(pi, 8u);
  let tgt_state_is_roi: u32 = pr_desc(pi, 9u);
  let n_ch: u32 = pr_desc(pi, 10u);
  let has_cv_ov: u32 = pr_desc(pi, 11u);
  let cv_const: f32 = bitcast<f32>(pr_desc(pi, 12u));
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

  let write_post_c: bool = (pc.u1 & 2u) != 0u;
  let tgt_nodes: u32 = sn_desc(tgt_s, 3u);
  let tgt_modes: u32 = sn_desc(tgt_s, 4u);
  var tgt_c_base: u32;
  if (write_post_c) {
    tgt_c_base = sn_desc(tgt_s, 54u);
  } else {
    tgt_c_base = sn_desc(tgt_s, 52u);
  }
  let nm_tgt: u32 = tgt_nodes * tgt_modes;

  let ch: u32 = pc.f1;

  if (pc.u0 == 3u) {
    let rmap_off: u32 = sn_desc(tgt_s, 38u);
    let total: u32 = nm_tgt * B_batch;
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let nm: u32 = tid / B_batch;
      let v: u32 = nm / tgt_modes;
      let mt: u32 = nm - v * tgt_modes;
      let r: u32 = static_words[rmap_off + v];
      let tgt_cvar: u32 = static_words[ch_desc_off + ch * 8u + 2u];
      let add_v: f32 = sim_f32(pc.idx2 + ((ch * n_csr_rows + r) * tgt_modes + mt) * B_stride + row);
      let dst_off: u32 = tgt_c_base + (tgt_cvar * nm_tgt + nm) * B_stride + row;
      sim_store_f32(dst_off, sim_f32(dst_off) + add_v);
    }
    return;
  }

  let src_nodes: u32 = sn_desc(src_s, 3u);
  let src_hist_nodes: u32 = sn_desc(src_s, 5u);
  let src_modes: u32 = sn_desc(src_s, 4u);
  let H_cap: u32 = sn_desc(src_s, 7u);
  let base_slot: u32 = pc.idx1;
  let stage2: u32 = (pc.u1 & 1u);
  let mr_interp: u32 = pc.u2;
  let mr_alpha: f32 = bitcast<f32>(pc.f0);
  let src_xi_roi_off: u32 = pc.u3;
  var tgt_state_base: u32;
  if (stage2 == 0u) {
    tgt_state_base = sn_desc(tgt_s, 45u);
  } else {
    tgt_state_base = sn_desc(tgt_s, 46u);
  }
  let write_to_roi_buf: bool = (csr_row_is_roi != 0u);
  let overwrite_dst: bool = (pc.u1 & 4u) != 0u;
  let total: u32 = n_csr_rows * tgt_modes * B_batch;

  if (pc.u0 == 4u) {
    let ring_base: u32 = sn_desc(src_s, 59u);
    let src_nm: u32 = src_hist_nodes * src_modes;
    let hm1: u32 = H_cap - 1u;
    let tgt_c2_base: u32 = pc.idx2;
    let slot0: u32 = static_words[ch_desc_off + ch * 8u + 0u];
    let slot1: u32 = static_words[ch_desc_off + ch * 8u + 1u];
    let tgt_cvar: u32 = static_words[ch_desc_off + ch * 8u + 2u];
    let tgt_scale: f32 = st_f32(ch_desc_off + ch * 8u + 4u);

    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let rem: u32 = tid / B_batch;
      let mt: u32 = rem % tgt_modes;
      let csr_row: u32 = rem / tgt_modes;
      let proj_scale: f32 = sim_f32(scale_off + row) * tgt_scale;
      let e_beg: u32 = static_words[indptr_off + csr_row];
      let e_end: u32 = static_words[indptr_off + csr_row + 1u];
      var acc_out0: f32 = 0.0;
      var acc_out1: f32 = 0.0;

      for (var ms: u32 = 0u; ms < src_modes; ms += 1u) {
        let mm: f32 = st_f32(mode_map_off + ms * tgt_modes + mt);
        if (mm == 0.0) {
          continue;
        }
        var gx0: f32 = 0.0;
        var gx1: f32 = 0.0;
        for (var nz: u32 = e_beg; nz < e_end; nz += 1u) {
          let col: u32 = static_words[indices_off + nz];
          let w: f32 = st_f32(weights_off + nz);
          let idelay: u32 = static_words[idelays_off + nz];
          let rs0: u32 = (base_slot - idelay) & hm1;
          let rs1: u32 = (rs0 + 1u) & hm1;
          let col_off: u32 = (col * src_modes + ms) * B_stride + row;
          let b0: u32 = ring_base + slot0 * H_cap * src_nm * B_stride;
          var v0_0: f32 = sim_f32(b0 + rs0 * src_nm * B_stride + col_off);
          var v0_1: f32 = sim_f32(b0 + rs1 * src_nm * B_stride + col_off);
          if (slot1 != 0xFFFFFFFFu) {
            let b1: u32 = ring_base + slot1 * H_cap * src_nm * B_stride;
            v0_0 += sim_f32(b1 + rs0 * src_nm * B_stride + col_off);
            v0_1 += sim_f32(b1 + rs1 * src_nm * B_stride + col_off);
          }
          gx0 += w * v0_0;
          gx1 += w * v0_1;
        }
        let py0: f32 = eval_cfun_post(cfun_id, gx0, cfp_off, row, B_stride);
        let py1: f32 = eval_cfun_post(cfun_id, gx1, cfp_off, row, B_stride);
        let ms_sc: f32 = mm * proj_scale;
        acc_out0 += ms_sc * py0;
        acc_out1 += ms_sc * py1;
      }

      let el_off: u32 = (tgt_cvar * nm_tgt + csr_row * tgt_modes + mt) * B_stride + row;
      let dst0: u32 = tgt_c_base + el_off;
      let dst1: u32 = tgt_c2_base + el_off;
      if (overwrite_dst) {
        sim_store_f32(dst0, acc_out0);
        sim_store_f32(dst1, acc_out1);
      } else {
        sim_store_f32(dst0, sim_f32(dst0) + acc_out0);
        sim_store_f32(dst1, sim_f32(dst1) + acc_out1);
      }
    }
    return;
  }

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row: u32 = tid % B_batch;
    let rem: u32 = tid / B_batch;
    let mt: u32 = rem % tgt_modes;
    let csr_row: u32 = rem / tgt_modes;

    let slot0: u32 = static_words[ch_desc_off + ch * 8u + 0u];
    let slot1: u32 = static_words[ch_desc_off + ch * 8u + 1u];
    let tgt_cvar: u32 = static_words[ch_desc_off + ch * 8u + 2u];
    let tgt_scvar: u32 = static_words[ch_desc_off + ch * 8u + 3u];
    let tgt_scale: f32 = st_f32(ch_desc_off + ch * 8u + 4u);
    let raw_sv0: u32 = static_words[ch_desc_off + ch * 8u + 5u];
    let raw_sv1: u32 = static_words[ch_desc_off + ch * 8u + 6u];
    let proj_scale: f32 = sim_f32(scale_off + row) * tgt_scale;

    let e_beg: u32 = static_words[indptr_off + csr_row];
    let e_end: u32 = static_words[indptr_off + csr_row + 1u];
    var acc_out: f32 = 0.0;

    for (var ms: u32 = 0u; ms < src_modes; ms += 1u) {
      let mm: f32 = st_f32(mode_map_off + ms * tgt_modes + mt);
      if (mm == 0.0) {
        continue;
      }

      var xi: f32 = 0.0;
      if (has_pre != 0u) {
        let xi_m: u32 = select(0u, ms, ms < tgt_modes);
        if (tgt_state_is_roi != 0u) {
          xi = sim_f32(pc.idx3 + (csr_row * tgt_modes + xi_m) * B_stride + row);
        } else {
          xi = sim_f32(tgt_state_base + (tgt_scvar * nm_tgt + csr_row * tgt_modes + xi_m) * B_stride + row);
        }
      }

      var gx: f32 = 0.0;
      for (var nz: u32 = e_beg; nz < e_end; nz += 1u) {
        let col: u32 = static_words[indices_off + nz];
        let w: f32 = st_f32(weights_off + nz);
        let v0: f32 = read_ring_interp(src_s, slot0, raw_sv0, col, ms, src_hist_nodes, src_nodes, src_modes,
                                       H_cap, src_is_roi, base_slot, stage2, mr_interp, mr_alpha,
                                       src_xi_roi_off, delay_interp, has_cv_ov, cv_const, idelays_off,
                                       idelays_w_off, lengths_off, cv_w_off, nz, row, B_stride);
        var v1: f32 = 0.0;
        if (slot1 != 0xFFFFFFFFu) {
          v1 = read_ring_interp(src_s, slot1, raw_sv1, col, ms, src_hist_nodes, src_nodes, src_modes,
                                H_cap, src_is_roi, base_slot, stage2, mr_interp, mr_alpha,
                                src_xi_roi_off, delay_interp, has_cv_ov, cv_const, idelays_off,
                                idelays_w_off, lengths_off, cv_w_off, nz, row, B_stride);
        }
        var pre_v: f32;
        if (has_pre != 0u || cfun_id >= 3) {
          pre_v = eval_cfun_pre(cfun_id, v0, v1, xi, cfp_off, row, B_stride);
        } else {
          pre_v = v0 + v1;
        }
        gx += w * pre_v;
      }
      let py: f32 = eval_cfun_post(cfun_id, gx, cfp_off, row, B_stride);
      acc_out += (mm * proj_scale) * py;
    }

    let contrib: f32 = acc_out;
    if (write_to_roi_buf) {
      let roff: u32 = pc.idx2 + ((ch * n_csr_rows + csr_row) * tgt_modes + mt) * B_stride + row;
      sim_store_f32(roff, contrib);
    } else {
      let dst_off: u32 = tgt_c_base + (tgt_cvar * nm_tgt + csr_row * tgt_modes + mt) * B_stride + row;
      if (overwrite_dst) {
        sim_store_f32(dst_off, contrib);
      } else {
        sim_store_f32(dst_off, sim_f32(dst_off) + contrib);
      }
    }
  }
}
