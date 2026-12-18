// @include "dl_common.wgsl"

// DL shader 7: Bulk transfers + embedding gather / deterministic scatter-add.
// pc.v0 = (mode, src_a, src_idx_or_dst, out_off),
// pc.v1 = (n_elems, table_V, dim_D, acc).
// mode 0: static_words[src_a + i] -> sim_words[out_off + i] (total = n_elems)
// mode 1: sim_words[src_a + i] -> out_words[out_off + i] (total = n_elems)
// mode 2: sim_words[src_a + i] -> sim_words[out_off + i] (+= if acc != 0, total = n_elems)
// mode 3: embedding gather table[V, D] at src_a, idx[n_elems] at src_idx_or_dst -> out_off
// mode 4: deterministic embedding scatter-add bwd (total = V * D)

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mode = pc.v0.x;
  let src_a = pc.v0.y;
  let src_b = pc.v0.z;
  let out_off = pc.v0.w;
  let n_elems = pc.v1.x;
  let dim_D = pc.v1.z;
  let acc = pc.v1.w != 0u;
  let total = pc.v3.x;
  let step_g = nwg.x * 64u;

  if (mode == 0u) {
    for (var i: u32 = gid.x; i < total; i += step_g) {
      sim_words[out_off + i] = static_words[src_a + i];
    }
    return;
  }
  if (mode == 1u) {
    for (var i: u32 = gid.x; i < total; i += step_g) {
      out_words[out_off + i] = sim_words[src_a + i];
    }
    return;
  }
  if (mode == 2u) {
    for (var i: u32 = gid.x; i < total; i += step_g) {
      if (acc) {
        W(out_off + i, S(out_off + i) + S(src_a + i));
      } else {
        sim_words[out_off + i] = sim_words[src_a + i];
      }
    }
    return;
  }
  if (dim_D == 0u || total == 0u) {
    return;
  }
  if (mode == 3u) {
    let table_V = pc.v1.y;
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let k = tid / dim_D;
      let d = tid - k * dim_D;
      let idx_i = i32(round(S(src_b + k)));
      var v: f32 = 0.0;
      if (idx_i >= 0 && u32(idx_i) < table_V) {
        v = S(src_a + u32(idx_i) * dim_D + d);
      }
      W_acc(out_off + tid, v, acc);
    }
    return;
  }

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let v = tid / dim_D;
    let d = tid - v * dim_D;
    var sum_g: f32 = 0.0;
    for (var k: u32 = 0u; k < n_elems; k += 1u) {
      let idx_i = i32(round(S(src_b + k)));
      if (idx_i >= 0 && u32(idx_i) == v) {
        sum_g += S(src_a + k * dim_D + d);
      }
    }
    W_acc(out_off + tid, sum_g, acc);
  }
}
