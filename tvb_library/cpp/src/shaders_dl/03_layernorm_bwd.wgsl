// @include "dl_common.wgsl"

// DL shader 3: LayerNorm backward.
// pc.v0 = (ox, og, ody, odx_or_odg), pc.v1 = (ostats, rows, cols, mode),
// pc.v2 = (acc, odb, 0, 0).
// mode == 0: dx per row (total = rows), mode == 1: dgamma & dbeta per col (total = cols).

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let ox = pc.v0.x;
  let og = pc.v0.y;
  let ody = pc.v0.z;
  let odx_or_odg = pc.v0.w;
  let os = pc.v1.x;
  let rows = pc.v1.y;
  let cols = pc.v1.z;
  let mode = pc.v1.w;
  let acc = pc.v2.x != 0u;
  let odb = pc.v2.y;
  let total = pc.v3.x;
  if (rows == 0u || cols == 0u || total == 0u) {
    return;
  }
  let inv_cols = 1.0 / f32(cols);
  let step_g = nwg.x * 64u;

  if (mode == 0u) {
    for (var r: u32 = gid.x; r < total; r += step_g) {
      let b = r * cols;
      let mu = S(os + 2u * r);
      let rs = S(os + 2u * r + 1u);
      var m1: f32 = 0.0;
      var m2: f32 = 0.0;
      for (var c: u32 = 0u; c < cols; c += 1u) {
        let xh = (S(ox + b + c) - mu) * rs;
        let g = select(1.0, S(og + c), og != 0xFFFFFFFFu);
        let gg = S(ody + b + c) * g;
        m1 += gg;
        m2 += gg * xh;
      }
      m1 = m1 * inv_cols;
      m2 = m2 * inv_cols;
      for (var c: u32 = 0u; c < cols; c += 1u) {
        let xh = (S(ox + b + c) - mu) * rs;
        let g = select(1.0, S(og + c), og != 0xFFFFFFFFu);
        let gg = S(ody + b + c) * g;
        let v = rs * (gg - m1 - xh * m2);
        W_acc(odx_or_odg + b + c, v, acc);
      }
    }
    return;
  }

  for (var c: u32 = gid.x; c < total; c += step_g) {
    var sg: f32 = 0.0;
    var sb: f32 = 0.0;
    for (var r: u32 = 0u; r < rows; r += 1u) {
      let xh = (S(ox + r * cols + c) - S(os + 2u * r)) * S(os + 2u * r + 1u);
      let dy = S(ody + r * cols + c);
      sg += dy * xh;
      sb += dy;
    }
    if (odx_or_odg != 0xFFFFFFFFu) {
      W_acc(odx_or_odg + c, sg, acc);
    }
    if (odb != 0xFFFFFFFFu) {
      W_acc(odb + c, sb, acc);
    }
  }
}
