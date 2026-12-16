// @include "dl_common.wgsl"

// DL shader 6: Rotary Position Embedding (RoPE) forward & backward.
// Tensor shape: (B, T, H, D) with interleaved complex pairs (2*j, 2*j + 1) for j in 0..D/2-1.
// pc.v0 = (ox, oy, B, T), pc.v1 = (H, D, base_freq_bits, mode_acc), pc.v2 = (t_offset, 0, 0, 0).
// mode = mode_acc & 1u (0=fwd, 1=bwd uses -theta), acc = (mode_acc & 256u) != 0u.
// total = B * T * H * (D / 2u).

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let ox = pc.v0.x;
  let oy = pc.v0.y;
  let B = pc.v0.z;
  let T = pc.v0.w;
  let H = pc.v1.x;
  let D = pc.v1.y;
  let base_freq = select(F(pc.v1.z), 10000.0, pc.v1.z == 0u);
  let mode_acc = pc.v1.w;
  let t_offset = pc.v2.x;
  let half_d = D / 2u;
  let mode = mode_acc & 1u;
  let acc = (mode_acc & 256u) != 0u;
  let total = pc.v3.x;
  if (B == 0u || T == 0u || H == 0u || half_d == 0u || total == 0u) {
    return;
  }
  let step_g = nwg.x * 64u;

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let j = tid % half_d;
    let r1 = tid / half_d;
    let h = r1 % H;
    let r2 = r1 / H;
    let t = r2 % T;
    let b = r2 / T;

    let elem_base = (((b * T + t) * H + h) * D) + 2u * j;
    let x0 = S(ox + elem_base);
    let x1 = S(ox + elem_base + 1u);

    let freq = pow(base_freq, -f32(2u * j) / f32(D));
    let theta = f32(t + t_offset) * freq;
    let signed_theta = select(theta, -theta, mode != 0u);
    let c = cos(signed_theta);
    let s = sin(signed_theta);

    let y0 = x0 * c - x1 * s;
    let y1 = x0 * s + x1 * c;
    W_acc(oy + elem_base, y0, acc);
    W_acc(oy + elem_base + 1u, y1, acc);
  }
}
