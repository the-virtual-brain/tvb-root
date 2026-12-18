// @include "dl_common.wgsl"

// DL shader 0: Elementwise unary forward ops.
// pc.v0 = (oa, oc, n, op_flags), pc.v1 = (alpha_bits, beta_bits, 0, 0)
// op = op_flags & 255u, acc = (op_flags & 256u) != 0u.
// Ops: 0=AFFINE (NaN-safe short-circuit when alpha == 0.0), 1=TANH, 2=RELU,
//      3=GELU, 4=SIGMOID, 5=SILU, 6=EXP, 7=LOG, 8=SQUARE, 9=SQRT, 10=SOFTPLUS.

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let oa = pc.v0.x;
  let oc = pc.v0.y;
  let opf = pc.v0.w;
  let alpha = F(pc.v1.x);
  let beta = F(pc.v1.y);
  let op = opf & 255u;
  let acc = (opf & 256u) != 0u;
  let total = pc.v3.x;
  let step_g = nwg.x * 64u;

  for (var i: u32 = gid.x; i < total; i += step_g) {
    var r: f32 = 0.0;
    if (op == 0u) {
      if (alpha == 0.0) {
        r = beta;
      } else {
        r = alpha * S(oa + i) + beta;
      }
    } else {
      let x = S(oa + i);
      switch (op) {
        case 1u: { r = select(x, tanh(clamp(x, -15.0, 15.0)), x == x); }
        case 2u: { r = max(x, 0.0); }
        case 3u: { r = gelu_f(x); }
        case 4u: { r = sig_f(x); }
        case 5u: { r = x * sig_f(x); }
        case 6u: { r = exp(x); }
        case 7u: { r = log(x); }
        case 8u: { r = x * x; }
        case 9u: { r = sqrt(x); }
        case 10u: { r = softplus_f(x); }
        default: { r = x; }
      }
    }
    W_acc(oc + i, r, acc);
  }
}
