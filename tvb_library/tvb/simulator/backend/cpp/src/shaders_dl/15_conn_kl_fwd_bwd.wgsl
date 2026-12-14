// @include "dl_common.wgsl"

// DL shader 15: Diagonal Gaussian KL divergence KL(N(mu, exp(lv)) || N(mu0, exp(lv0))).
// pc.v0 = (mode_acc, omu, olv, omu0),
// pc.v1 = (olv0, oout_or_odout, odmu, odlv),
// pc.v2 = (n, scale_bits, 0, 0).
// mode = mode_acc & 1u (0=fwd, 1=bwd), acc = (mode_acc & 256u) != 0u.

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mode_acc = pc.v0.x;
  let omu = pc.v0.y;
  let olv = pc.v0.z;
  let omu0 = pc.v0.w;
  let olv0 = pc.v1.x;
  let oout_or_odout = pc.v1.y;
  let odmu = pc.v1.z;
  let odlv = pc.v1.w;
  let sc = F(pc.v2.y);

  let mode = mode_acc & 1u;
  let acc = (mode_acc & 256u) != 0u;
  let total = pc.v3.x;
  let step_g = nwg.x * 64u;

  if (mode == 0u) {
    for (var i: u32 = gid.x; i < total; i += step_g) {
      let mu = S(omu + i);
      let lv = S(olv + i);
      let mu0 = select(S(omu0 + i), 0.0, omu0 == 0xFFFFFFFFu);
      let lv0 = select(S(olv0 + i), 0.0, olv0 == 0xFFFFFFFFu);
      let dmu = mu - mu0;
      let var_ratio = exp(clamp(lv - lv0, -60.0, 60.0));
      let inv_v0 = exp(clamp(-lv0, -60.0, 60.0));
      let kl = 0.5 * (var_ratio + dmu * dmu * inv_v0 - 1.0 + lv0 - lv);
      W_acc(oout_or_odout + i, sc * kl, acc);
    }
    return;
  }

  for (var i: u32 = gid.x; i < total; i += step_g) {
    let mu = S(omu + i);
    let lv = S(olv + i);
    let mu0 = select(S(omu0 + i), 0.0, omu0 == 0xFFFFFFFFu);
    let lv0 = select(S(olv0 + i), 0.0, olv0 == 0xFFFFFFFFu);
    let dout = select(S(oout_or_odout + i), 1.0, oout_or_odout == 0xFFFFFFFFu);
    let w = dout * sc;
    if (odmu != 0xFFFFFFFFu) {
      let inv_v0 = exp(clamp(-lv0, -60.0, 60.0));
      W_acc(odmu + i, w * (mu - mu0) * inv_v0, acc);
    }
    if (odlv != 0xFFFFFFFFu) {
      let var_ratio = exp(clamp(lv - lv0, -60.0, 60.0));
      W_acc(odlv + i, 0.5 * w * (var_ratio - 1.0), acc);
    }
  }
}
