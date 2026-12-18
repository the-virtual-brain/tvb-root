// @include "dl_common.wgsl"

// DL shader 19: Differentiable Balloon-Windkessel BOLD step (Euler + smooth positive floor).
// SOA [5, N] layout: input (x, s, f, v, q) -> output (s_n, f_n, v_n, q_n, y_bold).
// pc.v0 = (mode_acc, ostate_in, ostate_out, od_state_in),
// pc.v1 = (N, dt_bits, kappa_bits, gamma_bits),
// pc.v2 = (tau_bits, alpha_bits, E0_bits, V0_bits).
// mode = mode_acc & 1u (0=fwd, 1=bwd), acc = (mode_acc & 256u) != 0u.
// In mode 1: ostate_in = (x, s, f, v, q), ostate_out = d_state_out, od_state_in = d_state_in.

fn pos_floor(u: f32) -> f32 {
  return 0.5 * (u + sqrt(u * u + 1.0e-6)) + 1.0e-3;
}

fn pos_floor_grad(u: f32) -> f32 {
  return 0.5 * (1.0 + u / sqrt(u * u + 1.0e-6));
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mode_acc = pc.v0.x;
  let ostate_in = pc.v0.y;
  let ostate_out = pc.v0.z;
  let od_state_in = pc.v0.w;
  let N = pc.v1.x;
  let dt = F(pc.v1.y);
  let kappa = F(pc.v1.z);
  let gamma = F(pc.v1.w);
  let tau = F(pc.v2.x);
  let alpha = F(pc.v2.y);
  let E0 = F(pc.v2.z);
  let V0 = F(pc.v2.w);

  let mode = mode_acc & 1u;
  let acc = (mode_acc & 256u) != 0u;
  let total = pc.v3.x;
  if (N == 0u || total == 0u) {
    return;
  }

  let inv_tau = 1.0 / tau;
  let inv_alpha = 1.0 / alpha;
  let inv_E0 = 1.0 / E0;
  let log_1mE0 = log(1.0 - E0);
  let k1 = 7.0 * E0;
  let k2 = 2.0;
  let k3 = 2.0 * E0 - 0.2;
  let step_g = nwg.x * 64u;

  for (var i: u32 = gid.x; i < total; i += step_g) {
    let x = S(ostate_in + 0u * N + i);
    let s = S(ostate_in + 1u * N + i);
    let f = S(ostate_in + 2u * N + i);
    let v = S(ostate_in + 3u * N + i);
    let q = S(ostate_in + 4u * N + i);

    let fp = pos_floor(f);
    let vp = pos_floor(v);
    let rho_arg = log_1mE0 / fp;
    let exp_rho = exp(clamp(rho_arg, -60.0, 60.0));
    let rho_e = 1.0 - exp_rho;
    let vout_arg = log(vp) * inv_alpha;
    let v_out = exp(clamp(vout_arg, -60.0, 60.0));

    let dv_dt = (fp - v_out) * inv_tau;
    let v_n = v + dt * dv_dt;
    let v_np = pos_floor(v_n);

    if (mode == 0u) {
      let ds_dt = x - kappa * s - gamma * (f - 1.0);
      let df_dt = s;
      let dq_dt = (fp * rho_e * inv_E0 - v_out * q / vp) * inv_tau;

      let s_n = s + dt * ds_dt;
      let f_n = f + dt * df_dt;
      let q_n = q + dt * dq_dt;
      let y_bold = V0 * (k1 * (1.0 - q_n) + k2 * (1.0 - q_n / v_np) + k3 * (1.0 - v_n));

      W_acc(ostate_out + 0u * N + i, s_n, acc);
      W_acc(ostate_out + 1u * N + i, f_n, acc);
      W_acc(ostate_out + 2u * N + i, v_n, acc);
      W_acc(ostate_out + 3u * N + i, q_n, acc);
      W_acc(ostate_out + 4u * N + i, y_bold, acc);
    } else {
      let g_sn = S(ostate_out + 0u * N + i);
      let g_fn = S(ostate_out + 1u * N + i);
      var g_vn = S(ostate_out + 2u * N + i);
      var g_qn = S(ostate_out + 3u * N + i);
      let g_y = S(ostate_out + 4u * N + i);

      let dq_dt = (fp * rho_e * inv_E0 - v_out * q / vp) * inv_tau;
      let q_n = q + dt * dq_dt;
      let d_vnp = pos_floor_grad(v_n);

      g_qn += g_y * V0 * (-k1 - k2 / v_np);
      g_vn += g_y * V0 * (k2 * (q_n / (v_np * v_np)) * d_vnp - k3);

      var g_s = g_sn;
      var g_f = g_fn;
      var g_v = g_vn;
      var g_q = g_qn;
      var g_x: f32 = 0.0;

      let a_s = dt * g_sn;
      let a_f = dt * g_fn;
      let a_v = dt * g_vn * inv_tau;
      let a_q = dt * g_qn * inv_tau;

      g_x += a_s;
      g_s -= kappa * a_s;
      g_f -= gamma * a_s;
      g_s += a_f;

      let g_rho = a_q * fp * inv_E0;
      let rho_active = select(0.0, 1.0, rho_arg > -60.0 && rho_arg < 60.0);
      let g_fp = a_v + a_q * rho_e * inv_E0 + g_rho * (exp_rho * log_1mE0 / (fp * fp)) * rho_active;

      let g_vout = -a_v - a_q * (q / vp);
      let vout_active = select(0.0, 1.0, vout_arg > -60.0 && vout_arg < 60.0);
      let g_vp = a_q * (v_out * q / (vp * vp)) + g_vout * (v_out * inv_alpha / vp) * vout_active;

      g_q -= a_q * (v_out / vp);
      g_f += g_fp * pos_floor_grad(f);
      g_v += g_vp * pos_floor_grad(v);

      W_acc(od_state_in + 0u * N + i, g_x, acc);
      W_acc(od_state_in + 1u * N + i, g_s, acc);
      W_acc(od_state_in + 2u * N + i, g_f, acc);
      W_acc(od_state_in + 3u * N + i, g_v, acc);
      W_acc(od_state_in + 4u * N + i, g_q, acc);
    }
  }
}
