// @include "dl_common.wgsl"

// DL shader 18: Policy-gradient likelihood + entropy loss (one thread per batch row).
// L = -adv * log(pi[act]) - ent_coef * (-sum_a pi[a] * log(pi[a])).
// pc.v0 = (mode_acc, ologits, oact_adv, oout_or_odout),
// pc.v1 = (odlogits, B, A, ent_coef_bits),
// pc.v2 = (scale_bits, 0, 0, 0).
// act_adv[b] = (action, advantage) as 2 f32s.

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mode_acc = pc.v0.x;
  let ologits = pc.v0.y;
  let oact_adv = pc.v0.z;
  let oout_or_odout = pc.v0.w;
  let odlogits = pc.v1.x;
  let A = pc.v1.z;
  let ent_coef = F(pc.v1.w);
  let sc = F(pc.v2.x);

  let mode = mode_acc & 1u;
  let acc = (mode_acc & 256u) != 0u;
  let total = pc.v3.x;
  if (A == 0u || total == 0u) {
    return;
  }
  let step_g = nwg.x * 64u;

  for (var b: u32 = gid.x; b < total; b += step_g) {
    let base = b * A;
    let act_f = S(oact_adv + 2u * b);
    var act_u: u32 = 0u;
    var act_valid = false;
    if (act_f == act_f && act_f >= -0.5 && act_f < f32(A) + 0.5) {
      let ar = round(act_f);
      if (ar >= 0.0 && ar < f32(A)) {
        act_u = u32(ar);
        act_valid = true;
      }
    }
    let adv = S(oact_adv + 2u * b + 1u);

    var mx: f32 = S(ologits + base);
    for (var a: u32 = 1u; a < A; a += 1u) {
      mx = max(mx, S(ologits + base + a));
    }
    var s: f32 = 0.0;
    for (var a: u32 = 0u; a < A; a += 1u) {
      s += exp(S(ologits + base + a) - mx);
    }
    let inv_s = 1.0 / s;
    let log_s = log(s);

    var ent: f32 = 0.0;
    for (var a: u32 = 0u; a < A; a += 1u) {
      let d = S(ologits + base + a) - mx;
      let p_a = exp(d) * inv_s;
      let log_p_a = d - log_s;
      ent -= p_a * log_p_a;
    }

    if (mode == 0u) {
      var log_p_act: f32 = 0.0;
      if (act_valid) {
        log_p_act = (S(ologits + base + act_u) - mx) - log_s;
      }
      let loss_b = -adv * log_p_act - ent_coef * ent;
      W_acc(oout_or_odout + b, sc * loss_b, acc);
    } else {
      let dout = select(S(oout_or_odout + b), 1.0, oout_or_odout == 0xFFFFFFFFu);
      let w = dout * sc;
      for (var a: u32 = 0u; a < A; a += 1u) {
        let d = S(ologits + base + a) - mx;
        let p_a = exp(d) * inv_s;
        let log_p_a = d - log_s;
        let ind = select(0.0, 1.0, act_valid && act_u == a);
        let g = w * (adv * (p_a - ind) + ent_coef * p_a * (log_p_a + ent));
        W_acc(odlogits + base + a, g, acc);
      }
    }
  }
}
