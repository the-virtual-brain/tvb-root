// @include "dl_common.wgsl"

// DL shader 2: LayerNorm forward (one thread per row).
// pc.v0 = (ox, og, ob, oy), pc.v1 = (ostats, rows, cols, eps_bits)
// stats[row] = (mean, rstd).

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let ox = pc.v0.x;
  let og = pc.v0.y;
  let ob = pc.v0.z;
  let oy = pc.v0.w;
  let os = pc.v1.x;
  let cols = pc.v1.z;
  let eps_bits = pc.v1.w;
  let eps = select(F(eps_bits), 1.0e-5, eps_bits == 0u);
  let total = pc.v3.x;
  if (cols == 0u || total == 0u) {
    return;
  }
  let inv_cols = 1.0 / f32(cols);
  let step_g = nwg.x * 64u;

  for (var r: u32 = gid.x; r < total; r += step_g) {
    let b = r * cols;
    var mu: f32 = 0.0;
    for (var c: u32 = 0u; c < cols; c += 1u) {
      mu += S(ox + b + c);
    }
    mu = mu * inv_cols;

    var v: f32 = 0.0;
    for (var c: u32 = 0u; c < cols; c += 1u) {
      let d = S(ox + b + c) - mu;
      v += d * d;
    }
    v = v * inv_cols;
    let rs = 1.0 / sqrt(v + eps);

    for (var c: u32 = 0u; c < cols; c += 1u) {
      let g = select(1.0, S(og + c), og != 0xFFFFFFFFu);
      let bt = select(0.0, S(ob + c), ob != 0xFFFFFFFFu);
      W(oy + b + c, (S(ox + b + c) - mu) * rs * g + bt);
    }
    W(os + 2u * r, mu);
    W(os + 2u * r + 1u, rs);
  }
}
