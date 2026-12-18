// @include "dl_common.wgsl"

// DL shader 8: Softmax cross-entropy forward & scaled dlogits (one thread per row).
// pc.v0 = (ol, olab, odl, oloss), pc.v1 = (rows, cols, sc_bits, 0).

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let ol = pc.v0.x;
  let olab = pc.v0.y;
  let odl = pc.v0.z;
  let oloss = pc.v0.w;
  let cols = pc.v1.y;
  let sc = F(pc.v1.z);
  let total = pc.v3.x;
  if (cols == 0u || total == 0u) {
    return;
  }
  let step_g = nwg.x * 64u;

  for (var r: u32 = gid.x; r < total; r += step_g) {
    let b = r * cols;
    let lab_f = S(olab + r);
    var lab_u: u32 = 0u;
    var lab_valid = false;
    if (lab_f == lab_f && lab_f >= -0.5 && lab_f < f32(cols) + 0.5) {
      let lr = round(lab_f);
      if (lr >= 0.0 && lr < f32(cols)) {
        lab_u = u32(lr);
        lab_valid = true;
      }
    }
    if (!lab_valid) {
      W(oloss + r, 0.0);
      for (var c: u32 = 0u; c < cols; c += 1u) {
        W(odl + b + c, 0.0);
      }
      continue;
    }
    var mx: f32 = S(ol + b);
    for (var c: u32 = 1u; c < cols; c += 1u) {
      mx = max(mx, S(ol + b + c));
    }
    var s: f32 = 0.0;
    for (var c: u32 = 0u; c < cols; c += 1u) {
      s += exp(S(ol + b + c) - mx);
    }
    let inv_s = 1.0 / s;
    W(oloss + r, log(s) - (S(ol + b + lab_u) - mx));
    for (var c: u32 = 0u; c < cols; c += 1u) {
      var d = exp(S(ol + b + c) - mx) * inv_s;
      if (c == lab_u) {
        d = d - 1.0;
      }
      W(odl + b + c, d * sc);
    }
  }
}
