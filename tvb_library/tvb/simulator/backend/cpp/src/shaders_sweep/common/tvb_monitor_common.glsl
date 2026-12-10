// Shared monitor VOI / Gather / ModeReduction / SpatialReduction helpers.
#ifndef TVB_SWEEP_MONITOR_COMMON_GLSL
#define TVB_SWEEP_MONITOR_COMMON_GLSL

float mon_read_src_scalar_from(uint kind, uint voi_op, uint a, uint b,
                               uint sn_idx, uint node, uint mode, uint post_step,
                               uint row, uint B_stride, uint state_field) {
  uint n_nodes = sn_desc(sn_idx, 3u);
  uint n_modes = sn_desc(sn_idx, 4u);
  uint nm = n_nodes * n_modes;
  bool is_aff = (kind == 5u || kind == 6u);
  uint base = is_aff
                  ? ((post_step != 0u) ? sn_desc(sn_idx, 54u) : sn_desc(sn_idx, 53u))
                  : sn_desc(sn_idx, state_field);
  uint idx = node * n_modes + mode;
  float va = sim_f32(base + (a * nm + idx) * B_stride + row);
  if (is_aff || voi_op == 0u) return va;
  float vb = sim_f32(base + (b * nm + idx) * B_stride + row);
  return (voi_op == 1u) ? (va + vb) : (va - vb);
}

float mon_read_src_node_mode_from(uint mi, uint voi_idx, uint g_node, uint m_out,
                                  uint row, uint B_stride, uint state_field) {
  uint kind = mn_desc(mi, 0u);
  uint post_step = mn_desc(mi, 5u);
  uint mode_red = mn_desc(mi, 10u);  // 0 = Sum, 1 = Preserve
  uint use_gm = mn_desc(mi, 11u);
  uint sn_idx = mn_desc(mi, 12u);
  uint src_modes = mn_desc(mi, 23u);
  uint voi_off = mn_desc(mi, 39u) + voi_idx * 3u;
  uint voi_op = static_words[voi_off + 0u];
  uint a = static_words[voi_off + 1u];
  uint b = static_words[voi_off + 2u];

  uint local_node = g_node;
  if (use_gm != 0u) {
    uint gm_off = mn_desc(mi, 40u) + g_node * 2u;
    sn_idx = static_words[gm_off + 0u];
    local_node = static_words[gm_off + 1u];
    src_modes = sn_desc(sn_idx, 4u);
  }

  if (mode_red == 1u || src_modes <= 1u) {
    return mon_read_src_scalar_from(kind, voi_op, a, b, sn_idx, local_node, m_out,
                                    post_step, row, B_stride, state_field);
  }
  fp64 acc = FP64_ZERO;
  for (uint m = 0u; m < src_modes; ++m) {
    acc = fp64_add(acc, fp64_from_float(mon_read_src_scalar_from(
                            kind, voi_op, a, b, sn_idx, local_node, m,
                            post_step, row, B_stride, state_field)));
  }
  return fp64_to_float(acc);
}

// Evaluate point sample after optional spatial reduction (SpatialAverage / GlobalAverage)
float mon_eval_sample_elem_from(uint mi, uint v, uint sp, uint m_out,
                                 uint row, uint B_stride, uint state_field) {
  uint kind = mn_desc(mi, 0u);
  uint src_nodes = mn_desc(mi, 8u);
  if (kind == 3u) {  // GlobalAverage
    if (src_nodes == 0u) return 0.0;
    fp64 acc = FP64_ZERO;
    for (uint j = 0u; j < src_nodes; ++j) {
      acc = fp64_add(acc, fp64_from_float(mon_read_src_node_mode_from(
                              mi, v, j, m_out, row, B_stride, state_field)));
    }
    return fp64_to_float(fp64_div(acc, fp64_from_int(int(src_nodes))));
  }
  if (kind == 4u) {  // SpatialAverage dense matrix (n_space, src_nodes)
    uint mat_off = mn_desc(mi, 41u) + sp * src_nodes;
    fp64 acc = FP64_ZERO;
    for (uint j = 0u; j < src_nodes; ++j) {
      float w = st_f32(mat_off + j);
      if (w == 0.0) continue;
      float x = mon_read_src_node_mode_from(mi, v, j, m_out, row, B_stride, state_field);
      acc = fp64_add(acc, fp64_mul(fp64_from_float(w), fp64_from_float(x)));
    }
    return fp64_to_float(acc);
  }
  return mon_read_src_node_mode_from(mi, v, sp, m_out, row, B_stride, state_field);
}

float mon_eval_sample_elem(uint mi, uint v, uint sp, uint m_out,
                           uint row, uint B_stride) {
  return mon_eval_sample_elem_from(mi, v, sp, m_out, row, B_stride, 45u);
}

float mon_read_src_scalar(uint kind, uint voi_op, uint a, uint b,
                          uint sn_idx, uint node, uint mode, uint post_step,
                          uint row, uint B_stride) {
  return mon_read_src_scalar_from(kind, voi_op, a, b, sn_idx, node, mode,
                                  post_step, row, B_stride, 45u);
}

float mon_read_src_node_mode(uint mi, uint voi_idx, uint g_node, uint m_out,
                             uint row, uint B_stride) {
  return mon_read_src_node_mode_from(mi, voi_idx, g_node, m_out, row, B_stride, 45u);
}

void mon_emit_elem(uint mi, uint emit_idx, uint e, uint n_elem,
                   uint row, uint B_stride, float val) {
  uint n_emit = mn_desc(mi, 43u);
  uint out_off = mn_desc(mi, 44u);
  uint stag_off = mn_desc(mi, 45u);
  uint retain = mn_desc(mi, 47u);
  if (retain != 0u && out_off != 0xFFFFFFFFu && emit_idx < n_emit) {
    out_store_f32(out_off + (row * n_emit + emit_idx) * n_elem + e, val);
  }
  if (stag_off != 0xFFFFFFFFu) {
    mf_store_f32(stag_off + e * B_stride + row, val);
  }
}

#endif  // TVB_SWEEP_MONITOR_COMMON_GLSL
