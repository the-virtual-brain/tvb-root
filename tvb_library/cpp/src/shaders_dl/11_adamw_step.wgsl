// @include "dl_common.wgsl"

// DL shader 11: Fused AdamW step over a flat parameter block; moments live in `mf_words`.
// pc.v0 = (ow, og, om, ov),
// pc.v1 = (n, lr_bits, b1_bits, b2_bits),
// pc.v2 = (eps_bits, wd_bits, bc1_bits, bc2_bits).

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let ow = pc.v0.x;
  let og = pc.v0.y;
  let om = pc.v0.z;
  let ov = pc.v0.w;
  let lr = F(pc.v1.y);
  let b1 = F(pc.v1.z);
  let b2 = F(pc.v1.w);
  let eps = F(pc.v2.x);
  let wd = F(pc.v2.y);
  let bc1 = F(pc.v2.z);
  let bc2 = F(pc.v2.w);
  let total = pc.v3.x;
  let step_g = nwg.x * 64u;

  for (var i: u32 = gid.x; i < total; i += step_g) {
    let g = S(og + i);
    let m = b1 * bitcast<f32>(mf_words[om + i]) + (1.0 - b1) * g;
    let v = b2 * bitcast<f32>(mf_words[ov + i]) + (1.0 - b2) * g * g;
    mf_words[om + i] = bitcast<u32>(m);
    mf_words[ov + i] = bitcast<u32>(v);
    let w = S(ow + i);
    W(ow + i, w - lr * ((m * bc1) / (sqrt(v * bc2) + eps) + wd * w));
  }
}
