// @include "dl_common.wgsl"

// DL shader 4: Softmax forward & backward with optional causal mask (one thread per row).
// pc.v0 = (mode_flags, ox_or_oy, oy_or_ody, odx),
// pc.v1 = (rows, cols, scale_bits, seq_q), pc.v2 = (acc, 0, 0, 0).
// mode = mode_flags & 1u (0=fwd, 1=bwd), causal = (mode_flags & 2u) != 0u.

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mode_flags = pc.v0.x;
  let ox_or_oy = pc.v0.y;
  let oy_or_ody = pc.v0.z;
  let odx = pc.v0.w;
  let cols = pc.v1.y;
  let sc = F(pc.v1.z);
  let seq_q = pc.v1.w;
  let acc = pc.v2.x != 0u;
  let mode = mode_flags & 1u;
  let causal = (mode_flags & 2u) != 0u;
  let total = pc.v3.x;
  if (cols == 0u || total == 0u) {
    return;
  }
  let sq = select(seq_q, cols, seq_q == 0u);
  let step_g = nwg.x * 64u;

  if (mode == 0u) {
    for (var r: u32 = gid.x; r < total; r += step_g) {
      let b = r * cols;
      let valid_cols = select(cols, min((r % sq) + 1u, cols), causal);
      var mx: f32 = sc * S(ox_or_oy + b);
      for (var c: u32 = 1u; c < valid_cols; c += 1u) {
        mx = max(mx, sc * S(ox_or_oy + b + c));
      }
      var s: f32 = 0.0;
      for (var c: u32 = 0u; c < valid_cols; c += 1u) {
        s += exp(sc * S(ox_or_oy + b + c) - mx);
      }
      let inv_s = 1.0 / s;
      for (var c: u32 = 0u; c < valid_cols; c += 1u) {
        W(oy_or_ody + b + c, exp(sc * S(ox_or_oy + b + c) - mx) * inv_s);
      }
      for (var c: u32 = valid_cols; c < cols; c += 1u) {
        W(oy_or_ody + b + c, 0.0);
      }
    }
    return;
  }

  for (var r: u32 = gid.x; r < total; r += step_g) {
    let b = r * cols;
    let valid_cols = select(cols, min((r % sq) + 1u, cols), causal);
    var dot: f32 = 0.0;
    for (var c: u32 = 0u; c < valid_cols; c += 1u) {
      dot += S(oy_or_ody + b + c) * S(ox_or_oy + b + c);
    }
    for (var c: u32 = 0u; c < valid_cols; c += 1u) {
      let v = sc * S(ox_or_oy + b + c) * (S(oy_or_ody + b + c) - dot);
      W_acc(odx + b + c, v, acc);
    }
    for (var c: u32 = valid_cols; c < cols; c += 1u) {
      W_acc(odx + b + c, 0.0, acc);
    }
  }
}
