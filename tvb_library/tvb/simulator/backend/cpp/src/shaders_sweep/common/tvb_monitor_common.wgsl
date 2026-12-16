// Shared monitor VOI / Gather / ModeReduction / SpatialReduction helpers.

fn mon_read_src_scalar_from(kind: u32, voi_op: u32, a: u32, b: u32,
                            sn_idx: u32, node: u32, mode: u32, post_step: u32,
                            row: u32, B_stride: u32, state_field: u32) -> f32 {
  let n_nodes: u32 = sn_desc(sn_idx, 3u);
  let n_modes: u32 = sn_desc(sn_idx, 4u);
  let nm: u32 = n_nodes * n_modes;
  let is_aff: bool = (kind == 5u || kind == 6u);
  var base: u32;
  if (is_aff) {
    if (post_step != 0u) {
      base = sn_desc(sn_idx, 54u);
    } else {
      base = sn_desc(sn_idx, 53u);
    }
  } else {
    base = sn_desc(sn_idx, state_field);
  }
  let idx: u32 = node * n_modes + mode;
  let va: f32 = sim_f32(base + (a * nm + idx) * B_stride + row);
  if (is_aff || voi_op == 0u) {
    return va;
  }
  let vb: f32 = sim_f32(base + (b * nm + idx) * B_stride + row);
  if (voi_op == 1u) {
    return va + vb;
  }
  return va - vb;
}

fn mon_read_src_node_mode_from(mi: u32, voi_idx: u32, g_node: u32, m_out: u32,
                               row: u32, B_stride: u32, state_field: u32) -> f32 {
  let kind: u32 = mn_desc(mi, 0u);
  let post_step: u32 = mn_desc(mi, 5u);
  let mode_red: u32 = mn_desc(mi, 10u);  // 0 = Sum, 1 = Preserve
  let use_gm: u32 = mn_desc(mi, 11u);
  var sn_idx: u32 = mn_desc(mi, 12u);
  var src_modes: u32 = mn_desc(mi, 23u);
  let voi_off: u32 = mn_desc(mi, 39u) + voi_idx * 3u;
  let voi_op: u32 = static_words[voi_off + 0u];
  let a: u32 = static_words[voi_off + 1u];
  let b: u32 = static_words[voi_off + 2u];

  var local_node: u32 = g_node;
  if (use_gm != 0u) {
    let gm_off: u32 = mn_desc(mi, 40u) + g_node * 2u;
    sn_idx = static_words[gm_off + 0u];
    local_node = static_words[gm_off + 1u];
    src_modes = sn_desc(sn_idx, 4u);
  }

  if (mode_red == 1u || src_modes <= 1u) {
    return mon_read_src_scalar_from(kind, voi_op, a, b, sn_idx, local_node, m_out,
                                    post_step, row, B_stride, state_field);
  }
  var acc: fp64 = FP64_ZERO;
  for (var m: u32 = 0u; m < src_modes; m += 1u) {
    acc = fp64_add(acc, fp64_from_float(mon_read_src_scalar_from(
                            kind, voi_op, a, b, sn_idx, local_node, m,
                            post_step, row, B_stride, state_field)));
  }
  return fp64_to_float(acc);
}

// Evaluate point sample after optional spatial reduction (SpatialAverage / GlobalAverage)
fn mon_eval_sample_elem_from(mi: u32, v: u32, sp: u32, m_out: u32,
                             row: u32, B_stride: u32, state_field: u32) -> f32 {
  let kind: u32 = mn_desc(mi, 0u);
  let src_nodes: u32 = mn_desc(mi, 8u);
  if (kind == 3u) {  // GlobalAverage
    if (src_nodes == 0u) {
      return 0.0;
    }
    var acc: fp64 = FP64_ZERO;
    for (var j: u32 = 0u; j < src_nodes; j += 1u) {
      acc = fp64_add(acc, fp64_from_float(mon_read_src_node_mode_from(
                              mi, v, j, m_out, row, B_stride, state_field)));
    }
    return fp64_to_float(fp64_div(acc, fp64_from_int(i32(src_nodes))));
  }
  if (kind == 4u) {  // SpatialAverage dense matrix (n_space, src_nodes)
    let mat_off: u32 = mn_desc(mi, 41u) + sp * src_nodes;
    var acc: fp64 = FP64_ZERO;
    for (var j: u32 = 0u; j < src_nodes; j += 1u) {
      let w: f32 = st_f32(mat_off + j);
      if (w == 0.0) {
        continue;
      }
      let x: f32 = mon_read_src_node_mode_from(mi, v, j, m_out, row, B_stride, state_field);
      acc = fp64_add(acc, fp64_mul(fp64_from_float(w), fp64_from_float(x)));
    }
    return fp64_to_float(acc);
  }
  return mon_read_src_node_mode_from(mi, v, sp, m_out, row, B_stride, state_field);
}

fn mon_eval_sample_elem(mi: u32, v: u32, sp: u32, m_out: u32,
                        row: u32, B_stride: u32) -> f32 {
  return mon_eval_sample_elem_from(mi, v, sp, m_out, row, B_stride, 45u);
}

fn mon_read_src_scalar(kind: u32, voi_op: u32, a: u32, b: u32,
                       sn_idx: u32, node: u32, mode: u32, post_step: u32,
                       row: u32, B_stride: u32) -> f32 {
  return mon_read_src_scalar_from(kind, voi_op, a, b, sn_idx, node, mode,
                                  post_step, row, B_stride, 45u);
}

fn mon_read_src_node_mode(mi: u32, voi_idx: u32, g_node: u32, m_out: u32,
                          row: u32, B_stride: u32) -> f32 {
  return mon_read_src_node_mode_from(mi, voi_idx, g_node, m_out, row, B_stride, 45u);
}

fn mon_emit_elem(mi: u32, emit_idx: u32, e: u32, n_elem: u32,
                 row: u32, B_stride: u32, val: f32) {
  if (!f32_isfinite(val)) {
    flag_mark_nonfinite(row);
  }
  let n_emit: u32 = mn_desc(mi, 43u);
  let out_off: u32 = mn_desc(mi, 44u);
  let stag_off: u32 = mn_desc(mi, 45u);
  let retain: u32 = mn_desc(mi, 47u);
  if (retain != 0u && out_off != 0xFFFFFFFFu && emit_idx < n_emit) {
    out_store_f32(out_off + (row * n_emit + emit_idx) * n_elem + e, val);
  }
  if (stag_off != 0xFFFFFFFFu) {
    mf_store_f32(stag_off + e * B_stride + row, val);
  }
}
