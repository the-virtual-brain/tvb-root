// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"

// Engine shader 7 (SweepShaderId::IntegrateStage):
// Executes time integration update / RK stage for subnet `s = pc.idx0`.
//   pc.u0 = stage operation:
//     0: Euler / EulerStoch (`x = x + dt * (dx + sd) + noise`, bounds & finite check)
//     1: Identity / IdentityStoch (`x = dx + sd + noise`, bounds & finite check)
//     2: Heun / HeunStoch predictor (`xi = x + dt * (dx + sd) + noise`, bounds)
//     3: Heun / HeunStoch corrector (`x = x + 0.5*dt*(dx + k2) + dt*sd + noise`, bounds & finite check)
//     4: RK4 stage 0 (`xi = x + 0.5*dt*dx`, bounds)
//     5: RK4 stage 1 (`xi = x + 0.5*dt*k2`, bounds)
//     6: RK4 stage 2 (`xi = x + dt*k3`, bounds)
//     7: RK4 stage 3 (`x = x + (dt/6.0)*(dx + 2.0*(k2 + k3) + k4) + dt*sd`, bounds & finite check)
//     8: Clamp & bounds apply only on `x_off`
//     9: PerStage stage 2 copy (`x = xi` for all state variables + finite check)
//    10: PerStage stage 1 Identity predictor (`xi = dx + sd + noise`, bounds)
//    11: Zero `stim_dx_off` for subnet `s`
//   pc.u1 = 1 if noise term active on stochastic step, 0 otherwise
//   pc.u2 = 1 if StateDerivative stimuli wrote into `stim_dx_off`, 0 otherwise

fn apply_bounds(s: u32, sv: u32, nm: u32, nm_node: u32, v_in: f32,
                sv_lo_off: u32, sv_hi_off: u32, n_clamp: u32,
                clamp_idx_off: u32, clamp_val_off: u32) -> f32 {
  var v: f32 = v_in;
  if (sn_desc(s, 21u) == 0u && sv == 0u) {
    v = f32_clamp_lo_nan_safe(v, 0.0);
  }
  if (sv_lo_off != 0xFFFFFFFFu) {
    v = f32_clamp_lo_nan_safe(v, st_f32(sv_lo_off + sv));
  }
  if (sv_hi_off != 0xFFFFFFFFu) {
    v = f32_clamp_hi_nan_safe(v, st_f32(sv_hi_off + sv));
  }
  for (var ci: u32 = 0u; ci < n_clamp; ci += 1u) {
    if (static_words[clamp_idx_off + ci] == sv) {
      v = st_f32(clamp_val_off + ci * nm_node + nm);
      break;
    }
  }
  return v;
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let s: u32 = pc.idx0;
  let op: u32 = pc.u0;
  let use_noise: bool = (pc.u1 != 0u);
  let use_sd: bool = (pc.u2 != 0u);
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let n_svar: u32 = sn_desc(s, 0u);
  let n_nodes: u32 = sn_desc(s, 3u);
  let n_modes: u32 = sn_desc(s, 4u);
  let all_int: u32 = sn_desc(s, 19u);
  let n_clamp: u32 = sn_desc(s, 20u);
  let dt: f32 = bitcast<f32>(sn_desc(s, 22u));

  let sv_mask_off: u32 = sn_desc(s, 33u);
  let sv_lo_off: u32 = sn_desc(s, 34u);
  let sv_hi_off: u32 = sn_desc(s, 35u);
  let clamp_idx_off: u32 = sn_desc(s, 36u);
  let clamp_val_off: u32 = sn_desc(s, 37u);

  let x_base: u32 = sn_desc(s, 45u);
  let xi_base: u32 = sn_desc(s, 46u);
  let dx_base: u32 = sn_desc(s, 47u);
  let k2_base: u32 = sn_desc(s, 48u);
  let k3_base: u32 = sn_desc(s, 49u);
  let k4_base: u32 = sn_desc(s, 50u);
  let sd_base: u32 = sn_desc(s, 51u);
  let noise_base: u32 = sn_desc(s, 60u);

  let nm_node: u32 = n_nodes * n_modes;
  let total: u32 = n_svar * nm_node * B_batch;
  let step_g: u32 = nwg.x * 64u;

  if (op == 11u) {
    if (sd_base == 0xFFFFFFFFu) {
      return;
    }
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let rem: u32 = tid / B_batch;
      sim_store_f32(sd_base + rem * B_stride + row, 0.0);
    }
    return;
  }

  let is_predictor: bool = (op == 2u || op == 4u || op == 5u || op == 6u || op == 10u);

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row: u32 = tid % B_batch;
    let rem: u32 = tid / B_batch;
    let nm: u32 = rem % nm_node;
    let sv: u32 = rem / nm_node;
    let elem: u32 = (sv * nm_node + nm) * B_stride + row;

    if (op == 9u) {
      let out_v: f32 = sim_f32(xi_base + elem);
      if (f32_isnan(out_v) || f32_isinf(out_v)) {
        flag_mark_nonfinite(row);
      }
      sim_store_f32(x_base + elem, out_v);
      continue;
    }

    let integrated: bool = (all_int != 0u) || (static_words[sv_mask_off + sv] != 0u);
    let xv: f32 = sim_f32(x_base + elem);

    if (!integrated && op != 8u) {
      if (is_predictor) {
        sim_store_f32(xi_base + elem, xv);
      }
      continue;
    }

    var sd: f32 = 0.0;
    if (use_sd && sd_base != 0xFFFFFFFFu) {
      sd = sim_f32(sd_base + elem);
    }
    var nz: f32 = 0.0;
    if (use_noise) {
      nz = sim_f32(noise_base + elem);
    }

    if (is_predictor) {
      var xi_v: f32 = xv;
      if (op == 2u) {
        xi_v = xv + dt * (sim_f32(dx_base + elem) + sd) + nz;
      } else if (op == 4u) {
        xi_v = xv + 0.5 * dt * sim_f32(dx_base + elem);
      } else if (op == 5u) {
        xi_v = xv + 0.5 * dt * sim_f32(k2_base + elem);
      } else if (op == 6u) {
        xi_v = xv + dt * sim_f32(k3_base + elem);
      } else {  // op == 10u (Identity PerStage stage 1)
        xi_v = sim_f32(dx_base + elem) + nz + sd;
      }
      xi_v = apply_bounds(s, sv, nm, nm_node, xi_v,
                          sv_lo_off, sv_hi_off, n_clamp, clamp_idx_off, clamp_val_off);
      sim_store_f32(xi_base + elem, xi_v);
      continue;
    }

    var out_v: f32 = xv;
    if (op == 0u) {
      out_v = xv + dt * (sim_f32(dx_base + elem) + sd) + nz;
    } else if (op == 1u) {
      out_v = sim_f32(dx_base + elem) + nz + sd;
    } else if (op == 3u) {
      let d1: f32 = sim_f32(dx_base + elem);
      let d2: f32 = sim_f32(k2_base + elem);
      out_v = xv + dt * 0.5 * (d1 + d2) + nz + dt * sd;
    } else if (op == 7u) {
      let k1: f32 = sim_f32(dx_base + elem);
      let k2: f32 = sim_f32(k2_base + elem);
      let k3: f32 = sim_f32(k3_base + elem);
      let k4: f32 = sim_f32(k4_base + elem);
      out_v = xv + (dt / 6.0) * (k1 + 2.0 * (k2 + k3) + k4) + dt * sd;
    }

    out_v = apply_bounds(s, sv, nm, nm_node, out_v,
                         sv_lo_off, sv_hi_off, n_clamp, clamp_idx_off, clamp_val_off);
    if (f32_isnan(out_v) || f32_isinf(out_v)) {
      flag_mark_nonfinite(row);
    }
    sim_store_f32(x_base + elem, out_v);
  }
}
