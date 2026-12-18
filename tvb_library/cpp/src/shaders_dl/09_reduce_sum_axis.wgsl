// @include "dl_common.wgsl"

// DL shader 9: Axis sum reduction [outer, axis_len, inner] -> [outer, inner].
// pc.v0 = (oi, oo, outer, axis_len), pc.v1 = (inner, acc, alpha_bits, 0).

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let oi = pc.v0.x;
  let oo = pc.v0.y;
  let axis_len = pc.v0.w;
  let inner = pc.v1.x;
  let acc = pc.v1.y != 0u;
  let alpha = F(pc.v1.z);
  let total = pc.v3.x;
  if (inner == 0u || total == 0u) {
    return;
  }
  let step_g = nwg.x * 64u;

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let o = tid / inner;
    let i = tid - o * inner;
    let base = oi + o * axis_len * inner + i;
    var s: f32 = 0.0;
    for (var k: u32 = 0u; k < axis_len; k += 1u) {
      s += S(base + k * inner);
    }
    W_acc(oo + tid, alpha * s, acc);
  }
}
