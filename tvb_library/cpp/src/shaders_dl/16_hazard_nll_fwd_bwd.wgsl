// @include "dl_common.wgsl"

// DL shader 16: Discrete-time hazard survival NLL (one thread per batch row).
// pc.v0 = (mode_acc, oz, oobs, oout_or_odout),
// pc.v1 = (odz, B, T, scale_bits).
// obs[b] = (t_obs, censored) as 2 f32s. Overflow-free softplus.

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mode_acc = pc.v0.x;
  let oz = pc.v0.y;
  let oobs = pc.v0.z;
  let oout_or_odout = pc.v0.w;
  let odz = pc.v1.x;
  let T = pc.v1.z;
  let sc = F(pc.v1.w);

  let mode = mode_acc & 1u;
  let acc = (mode_acc & 256u) != 0u;
  let total = pc.v3.x;
  if (T == 0u || total == 0u) {
    return;
  }
  let step_g = nwg.x * 64u;

  if (mode == 0u) {
    for (var b: u32 = gid.x; b < total; b += step_g) {
      let t_obs_i = i32(round(S(oobs + 2u * b)));
      let censored = S(oobs + 2u * b + 1u) > 0.5;
      if (t_obs_i < 0) {
        W_acc(oout_or_odout + b, 0.0, acc);
        continue;
      }
      let t_end = min(u32(t_obs_i), T - 1u);
      var nll: f32 = 0.0;
      for (var t: u32 = 0u; t < t_end; t += 1u) {
        nll += softplus_f(S(oz + b * T + t));
      }
      let z_end = S(oz + b * T + t_end);
      if (censored) {
        nll += softplus_f(z_end);
      } else {
        nll += softplus_f(-z_end);
      }
      W_acc(oout_or_odout + b, sc * nll, acc);
    }
    return;
  }

  for (var b: u32 = gid.x; b < total; b += step_g) {
    let t_obs_i = i32(round(S(oobs + 2u * b)));
    let censored = S(oobs + 2u * b + 1u) > 0.5;
    let dout = select(S(oout_or_odout + b), 1.0, oout_or_odout == 0xFFFFFFFFu);
    if (t_obs_i < 0) {
      for (var t: u32 = 0u; t < T; t += 1u) {
        W_acc(odz + b * T + t, 0.0, acc);
      }
      continue;
    }
    let t_end = min(u32(t_obs_i), T - 1u);
    let w = dout * sc;
    for (var t: u32 = 0u; t < T; t += 1u) {
      var g: f32 = 0.0;
      if (t < t_end) {
        g = w * sig_f(S(oz + b * T + t));
      } else if (t == t_end) {
        let z_t = S(oz + b * T + t);
        g = w * select(-sig_f(-z_t), sig_f(z_t), censored);
      }
      W_acc(odz + b * T + t, g, acc);
    }
  }
}
