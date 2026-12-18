// @include "dl_common.wgsl"

// DL shader 1: Elementwise binary forward & activation backward ops with broadcast.
// pc.v0 = (oa, ob, oc, n), pc.v1 = (op_flags, nb, alpha_bits, na)
// If na == 0u, na = n; if nb == 0u, nb = n.
// Ops: 0=ADD, 1=SUB, 2=MUL, 3=DIV, 4=TANH_BWD, 5=RELU_BWD,
//      6=GELU_BWD, 7=SIG_BWD, 8=SILU_BWD, 9=SOFTPLUS_BWD.

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let oa = pc.v0.x;
  let ob = pc.v0.y;
  let oc = pc.v0.z;
  let n = pc.v0.w;
  let opf = pc.v1.x;
  let nb0 = pc.v1.y;
  let alpha = F(pc.v1.z);
  let na0 = pc.v1.w;
  let op = opf & 255u;
  let acc = (opf & 256u) != 0u;
  let na = select(na0, n, na0 == 0u);
  let nb = select(nb0, n, nb0 == 0u);
  let total = pc.v3.x;
  if (total == 0u || na == 0u || nb == 0u) {
    return;
  }
  let step_g = nwg.x * 64u;

  for (var i: u32 = gid.x; i < total; i += step_g) {
    let x = S(oa + (i % na));
    let y = S(ob + (i % nb));
    var r: f32 = 0.0;
    switch (op) {
      case 0u: { r = x + alpha * y; }
      case 1u: { r = x - alpha * y; }
      case 2u: { r = alpha * x * y; }
      case 3u: { r = alpha * x / y; }
      case 4u: { r = alpha * x * (1.0 - y * y); }
      case 5u: { r = select(0.0, alpha * x, y > 0.0); }
      case 6u: { r = alpha * x * gelu_grad(y); }
      case 7u: { r = alpha * x * y * (1.0 - y); }
      case 8u: {
        let s = sig_f(y);
        r = alpha * x * (s + y * s * (1.0 - s));
      }
      case 9u: { r = alpha * x * sig_f(y); }
      default: { r = 0.0; }
    }
    W_acc(oc + i, r, acc);
  }
}
