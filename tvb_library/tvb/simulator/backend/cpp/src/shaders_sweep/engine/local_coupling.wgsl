// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"

// Engine shader 4 (SweepShaderId::LocalCoupling):
// Evaluates surface local coupling CSR matrices `st_lc_off` against `x_in`
// (`pc.u0 == 0` -> `x_off`, else `xi_off`) for subnet `s = pc.idx0`.

fn eval_lc_source(kind: u32, sv_a: u32, sv_b: u32, v: u32, m: u32,
                  x_base: u32, p_base: u32, n_parm: u32,
                  nm_node: u32, row: u32, B_stride: u32) -> f32 {
  let n_modes: u32 = sn_desc(pc.idx0, 4u);
  if (kind == 0u) {  // StateVar
    return sim_f32(x_base + (sv_a * nm_node + v * n_modes + m) * B_stride + row);
  }
  if (kind == 1u) {  // StateDiff
    let a: f32 = sim_f32(x_base + (sv_a * nm_node + v * n_modes + m) * B_stride + row);
    let b: f32 = sim_f32(x_base + (sv_b * nm_node + v * n_modes + m) * B_stride + row);
    return a - b;
  }
  // LarterBreakspearQV (2): 0.5 * QV_max * (1 + tanh((V - VT) / d_V))
  // LarterBreakspear canonical params: 25: VT, 26: d_V, 29: QV_max
  let V: f32 = sim_f32(x_base + (sv_a * nm_node + v * n_modes + m) * B_stride + row);
  let pk: u32 = p_base + v * n_parm * B_stride + row;
  let VT: fp64 = fp64_from_float(sim_f32(pk + 25u * B_stride));
  let d_V: fp64 = fp64_from_float(sim_f32(pk + 26u * B_stride));
  let QV_max: fp64 = fp64_from_float(sim_f32(pk + 29u * B_stride));
  let th: fp64 = fp64_tanh(fp64_div(fp64_sub(fp64_from_float(V), VT), d_V));
  return fp64_to_float(fp64_mul(fp64_mul(FP64_HALF, QV_max), fp64_add(FP64_ONE, th)));
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let s: u32 = pc.idx0;
  if (sn_desc(s, 15u) == 0u) {
    return;
  }
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let n_nodes: u32 = sn_desc(s, 3u);
  let n_modes: u32 = sn_desc(s, 4u);
  let n_parm: u32 = sn_desc(s, 2u);
  let st_lc: u32 = sn_desc(s, 42u);
  let n_src: u32 = static_words[st_lc + 0u];
  let n_lc_ch: u32 = static_words[st_lc + 1u];
  let n_rows: u32 = static_words[st_lc + 2u];
  let indptr_off: u32 = static_words[st_lc + 3u];
  let indices_off: u32 = static_words[st_lc + 4u];
  let weights_off: u32 = static_words[st_lc + 5u];
  let src_terms_off: u32 = static_words[st_lc + 6u];

  let n_ch: u32 = select(n_lc_ch, n_src, n_src > 0u);
  if (n_ch == 0u || n_rows == 0u) {
    return;
  }

  var x_base: u32;
  if (pc.u0 == 0u) {
    x_base = sn_desc(s, 45u);
  } else {
    x_base = sn_desc(s, 46u);
  }
  let p_base: u32 = sn_desc(s, 55u);
  let lc_base: u32 = sn_desc(s, 58u);
  let nm_node: u32 = n_nodes * n_modes;
  let total: u32 = n_ch * n_rows * n_modes * B_batch;
  let step_g: u32 = nwg.x * 64u;

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row: u32 = tid % B_batch;
    let rem: u32 = tid / B_batch;
    let m: u32 = rem % n_modes;
    let rem2: u32 = rem / n_modes;
    let i: u32 = rem2 % n_rows;
    let ch: u32 = rem2 / n_rows;

    let t_off: u32 = src_terms_off + ch * 3u;
    let kind: u32 = static_words[t_off + 0u];
    let sv_a: u32 = static_words[t_off + 1u];
    let sv_b: u32 = static_words[t_off + 2u];

    let e_beg: u32 = static_words[indptr_off + i];
    let e_end: u32 = static_words[indptr_off + i + 1u];
    var acc: fp64 = FP64_ZERO;
    for (var nz: u32 = e_beg; nz < e_end; nz += 1u) {
      let col: u32 = static_words[indices_off + nz];
      let w: f32 = st_f32(weights_off + nz);
      let src_v: f32 = eval_lc_source(kind, sv_a, sv_b, col, m, x_base, p_base,
                                      n_parm, nm_node, row, B_stride);
      acc = fp64_add(acc, fp64_mul(fp64_from_float(w), fp64_from_float(src_v)));
    }
    sim_store_f32(lc_base + (ch * nm_node + i * n_modes + m) * B_stride + row,
                  fp64_to_float(acc));
  }
}
