// @include "dl_common.wgsl"

// DL shader 13: MaxPool2D 2x2 (stride = 2) forward & backward.
// pc.v0 = (mode_acc, ox, oy, oidx), pc.v1 = (B_C, H_in, W_in, 0).
// H_out = H_in / 2u, W_out = W_in / 2u.
// mode = mode_acc & 1u (0=fwd, 1=dx), acc = (mode_acc & 256u) != 0u.

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mode_acc = pc.v0.x;
  let ox = pc.v0.y;
  let oy = pc.v0.z;
  let oidx = pc.v0.w;
  let H_in = pc.v1.y;
  let W_in = pc.v1.z;
  let mode = mode_acc & 1u;
  let acc = (mode_acc & 256u) != 0u;
  let H_out = H_in / 2u;
  let W_out = W_in / 2u;
  let total = pc.v3.x;
  if (H_in == 0u || W_in == 0u || total == 0u) {
    return;
  }
  let step_g = nwg.x * 64u;

  if (mode == 0u) {
    if (H_out == 0u || W_out == 0u) {
      return;
    }
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let ow = tid % W_out;
      let t1 = tid / W_out;
      let oh = t1 % H_out;
      let bc = t1 / H_out;

      let h0 = oh * 2u;
      let w0 = ow * 2u;
      let in_plane = ox + bc * H_in * W_in;

      let hw0 = h0 * W_in + w0;
      let hw1 = hw0 + 1u;
      let hw2 = (h0 + 1u) * W_in + w0;
      let hw3 = hw2 + 1u;

      let v0 = S(in_plane + hw0);
      let v1 = S(in_plane + hw1);
      let v2 = S(in_plane + hw2);
      let v3 = S(in_plane + hw3);

      var best_v = v0;
      var best_k: u32 = 0u;
      if (v1 > best_v) {
        best_v = v1;
        best_k = 1u;
      }
      if (v2 > best_v) {
        best_v = v2;
        best_k = 2u;
      }
      if (v3 > best_v) {
        best_v = v3;
        best_k = 3u;
      }

      W_acc(oy + tid, best_v, acc);
      W(oidx + tid, f32(best_k));
    }
    return;
  }

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let wi = tid % W_in;
    let t1 = tid / W_in;
    let hi = t1 % H_in;
    let bc = t1 / H_in;
    let oh = hi >> 1u;
    let ow = wi >> 1u;

    var dv: f32 = 0.0;
    if (oh < H_out && ow < W_out) {
      let out_idx = (bc * H_out + oh) * W_out + ow;
      let local_k = (hi & 1u) * 2u + (wi & 1u);
      if (u32(round(S(oidx + out_idx))) == local_k) {
        dv = S(oy + out_idx);
      }
    }
    W_acc(ox + tid, dv, acc);
  }
}
