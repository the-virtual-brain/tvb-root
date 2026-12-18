// @include "dl_common.wgsl"

// DL shader 10: Transpose axes 1 & 2: (D0, D1, D2, D3) -> (D0, D2, D1, D3).
// pc.v0 = (ox, oy, D0, D1), pc.v1 = (D2, D3, acc, 0).

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let ox = pc.v0.x;
  let oy = pc.v0.y;
  let D1 = pc.v0.w;
  let D2 = pc.v1.x;
  let D3 = pc.v1.y;
  let acc = pc.v1.z != 0u;
  let total = pc.v3.x;
  if (D1 == 0u || D2 == 0u || D3 == 0u || total == 0u) {
    return;
  }
  let step_g = nwg.x * 64u;

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let d3 = tid % D3;
    let t1 = tid / D3;
    let d1 = t1 % D1;
    let t2 = t1 / D1;
    let d2 = t2 % D2;
    let d0 = t2 / D2;

    let in_idx = (((d0 * D1 + d1) * D2 + d2) * D3) + d3;
    W_acc(oy + tid, S(ox + in_idx), acc);
  }
}
