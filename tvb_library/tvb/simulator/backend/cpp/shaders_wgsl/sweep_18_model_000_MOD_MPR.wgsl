// @include "common/tvb_dfun_common.wgsl"

// Handwritten WGSL model_id 0: Legacy MontbrioPazoRoxin
// Param order: (tau, I, Delta, J, eta, cr[, cv]); n_cvar 1 or 2; float32.
// Supports both granular stage mode (stage < 10) and fused 1/2-step Heun mode (stage = 10/11).

fn eval_mpr_legacy(tau: f32, I: f32, Delta: f32, J: f32, eta: f32, cr: f32, cv: f32,
                   r: f32, V: f32, c_0: f32, c_1: f32,
                   dr_out: ptr<function, f32>, dV_out: ptr<function, f32>) {
  let inv_tau: f32 = 1.0 / tau;
  *dr_out = inv_tau * (Delta / (tau * TVB_PI_F) + 2.0 * r * V);
  *dV_out = inv_tau * (V * V - (TVB_PI_F * tau * r) * (TVB_PI_F * tau * r)
                       + eta + J * tau * r + I + cr * c_0 + cv * c_1);
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let s: u32 = pc.idx0;
  let stage: u32 = pc.idx1;
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let n_nodes: u32 = sn_desc(s, 3u);
  let n_modes: u32 = sn_desc(s, 4u);
  let n_parm: u32 = sn_desc(s, 2u);
  let n_cvar: u32 = sn_desc(s, 1u);
  let p_base: u32 = sn_desc(s, 55u);
  let nm_total: u32 = n_nodes * n_modes;
  let total: u32 = nm_total * B_batch;
  let step_g: u32 = nwg.x * 64u;

  if (stage >= 10u) {
    let n_sub: u32 = select(1u, 2u, stage == 11u);
    let ring_slot0: u32 = pc.idx2;
    let c0_base: u32 = pc.u2;
    let c1_base: u32 = pc.idx3;
    let write_mid_xi: bool = (pc.u3 & 1u) != 0u;
    let noise_active: bool = (pc.u3 & 2u) != 0u;
    let dt: f32 = bitcast<f32>(sn_desc(s, 22u));
    let x_base: u32 = sn_desc(s, 45u);
    let xi_base: u32 = sn_desc(s, 46u);
    let ring_base: u32 = sn_desc(s, 59u);
    let H_cap: u32 = sn_desc(s, 7u);
    let n_hc: u32 = sn_desc(s, 8u);
    let st_hcv: u32 = sn_desc(s, 32u);
    let sv_lo_off: u32 = sn_desc(s, 34u);
    let sv_hi_off: u32 = sn_desc(s, 35u);
    let n_clamp: u32 = sn_desc(s, 20u);
    let clamp_idx_off: u32 = sn_desc(s, 36u);
    let clamp_val_off: u32 = sn_desc(s, 37u);

    var coloured: bool = false;
    var nsig_off: u32 = 0u;
    var eta_base: u32 = 0u;
    var pkey_base: u32 = 0u;
    var sqrt_dt_f: f32 = 0.0;
    if (noise_active) {
      coloured = ((sn_desc(s, 23u) | sn_desc(s, 24u) | sn_desc(s, 27u) | sn_desc(s, 28u)) != 0u);
      sqrt_dt_f = sqrt(dt);
      nsig_off = sn_desc(s, 43u);
      eta_base = sn_desc(s, 61u);
      pkey_base = sn_desc(s, 62u);
    }

    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let nm: u32 = tid / B_batch;
      let row: u32 = tid - nm * B_batch;
      let node: u32 = nm / n_modes;
      let pk: u32 = p_base + node * n_parm * B_stride + row;
      let tau: f32   = sim_f32(pk + 0u * B_stride);
      let I: f32     = sim_f32(pk + 1u * B_stride);
      let Delta: f32 = sim_f32(pk + 2u * B_stride);
      let J: f32     = sim_f32(pk + 3u * B_stride);
      let eta: f32   = sim_f32(pk + 4u * B_stride);
      let cr: f32    = sim_f32(pk + 5u * B_stride);
      var cv: f32    = 0.0;
      if (n_parm >= 7u) {
        cv = sim_f32(pk + 6u * B_stride);
      }

      let nb: u32 = nm * B_stride + row;
      let stride_sv: u32 = nm_total * B_stride;
      var xr: f32 = sim_f32(x_base + 0u * stride_sv + nb);
      var xV: f32 = sim_f32(x_base + 1u * stride_sv + nb);

      var pkey: vec2<u32> = vec2<u32>(0u, 0u);
      var g_white_r: f32 = 0.0;
      var g_white_V: f32 = 0.0;
      if (noise_active) {
        pkey = vec2<u32>(sim_words[pkey_base + 0u * B_stride + row],
                         sim_words[pkey_base + 1u * B_stride + row]);
        if (!coloured) {
          g_white_r = sqrt(2.0 * st_f32(nsig_off + (0u * nm_total + nm))) * sqrt_dt_f;
          g_white_V = sqrt(2.0 * st_f32(nsig_off + (1u * nm_total + nm))) * sqrt_dt_f;
        }
      }

      for (var sub: u32 = 0u; sub < n_sub; sub += 1u) {
        let cb: u32 = select(c1_base, c0_base, sub == 0u);
        let c_0: f32 = sim_f32(cb + 0u * stride_sv + nb);
        var c_1: f32 = 0.0;
        if (n_cvar >= 2u) {
          c_1 = sim_f32(cb + 1u * stride_sv + nb);
        }

        var nzr: f32 = 0.0;
        var nzV: f32 = 0.0;
        if (noise_active) {
          let slo: u32 = pc.u0 + sub;
          let shi: u32 = pc.u1 + select(0u, 1u, slo < pc.u0);
          if (!coloured) {
            let e0: u32 = 0u * nm_total + nm;
            let e1: u32 = 1u * nm_total + nm;
            nzr = g_white_r * philox4x32_normal_1_f32(vec4<u32>(slo, shi, e0 >> 2u, s), pkey, e0 & 3u);
            nzV = g_white_V * philox4x32_normal_1_f32(vec4<u32>(slo, shi, e1 >> 2u, s), pkey, e1 & 3u);
          } else {
            nzr = dfun_philox_coloured_additive_noise(s, 0u, nm, nm_total, row, B_stride, slo, shi, pkey,
                                                      eta_base, nsig_off);
            nzV = dfun_philox_coloured_additive_noise(s, 1u, nm, nm_total, row, B_stride, slo, shi, pkey,
                                                      eta_base, nsig_off);
          }
        }

        var er: f32 = xr;
        var eV: f32 = xV;
        var d1r: f32 = 0.0;
        var d1V: f32 = 0.0;
        for (var rk: u32 = 0u; rk < 2u; rk += 1u) {
          var dr: f32 = 0.0;
          var dV: f32 = 0.0;
          eval_mpr_legacy(tau, I, Delta, J, eta, cr, cv, er, eV, c_0, c_1, &dr, &dV);
          if (rk == 0u) {
            d1r = dr;
            d1V = dV;
            er = dfun_apply_bounds(s, 0u, 0u, nm, nm_total, xr + dt * d1r + nzr,
                                   sv_lo_off, sv_hi_off, n_clamp, clamp_idx_off, clamp_val_off);
            eV = dfun_apply_bounds(s, 0u, 1u, nm, nm_total, xV + dt * d1V + nzV,
                                   sv_lo_off, sv_hi_off, n_clamp, clamp_idx_off, clamp_val_off);
          } else {
            xr = dfun_apply_bounds(s, 0u, 0u, nm, nm_total, xr + dt * 0.5 * (d1r + dr) + nzr,
                                   sv_lo_off, sv_hi_off, n_clamp, clamp_idx_off, clamp_val_off);
            xV = dfun_apply_bounds(s, 0u, 1u, nm, nm_total, xV + dt * 0.5 * (d1V + dV) + nzV,
                                   sv_lo_off, sv_hi_off, n_clamp, clamp_idx_off, clamp_val_off);
          }
        }
        if (f32_isnan(xr) || f32_isinf(xr) || f32_isnan(xV) || f32_isinf(xV)) {
          flag_mark_nonfinite(row);
        }
        if (n_hc > 0u) {
          let rslot: u32 = (ring_slot0 + sub) & (H_cap - 1u);
          for (var hc: u32 = 0u; hc < n_hc; hc += 1u) {
            let hsv: u32 = static_words[st_hcv + hc];
            let hv: f32 = select(xV, xr, hsv == 0u);
            sim_store_f32(ring_base + (((hc * H_cap + rslot) * nm_total) + nm) * B_stride + row, hv);
          }
        }
        if (n_sub == 2u && sub == 0u && write_mid_xi) {
          sim_store_f32(xi_base + 0u * stride_sv + nb, xr);
          sim_store_f32(xi_base + 1u * stride_sv + nb, xV);
        }
      }
      sim_store_f32(x_base + 0u * stride_sv + nb, xr);
      sim_store_f32(x_base + 1u * stride_sv + nb, xV);
    }
    return;
  }

  let has_lc: u32 = sn_desc(s, 15u);
  var x_base: u32 = 0u;
  var dx_base: u32 = 0u;
  dfun_stage_offsets(s, stage, &x_base, &dx_base);
  let c_base: u32 = sn_desc(s, 52u);
  let lc_base: u32 = sn_desc(s, 58u);

  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let nm: u32 = tid / B_batch;
    let row: u32 = tid - nm * B_batch;
    let node: u32 = nm / n_modes;

    let pk: u32 = p_base + node * n_parm * B_stride + row;
    let tau: f32   = sim_f32(pk + 0u * B_stride);
    let I: f32     = sim_f32(pk + 1u * B_stride);
    let Delta: f32 = sim_f32(pk + 2u * B_stride);
    let J: f32     = sim_f32(pk + 3u * B_stride);
    let eta: f32   = sim_f32(pk + 4u * B_stride);
    let cr: f32    = sim_f32(pk + 5u * B_stride);
    var cv: f32    = 0.0;
    if (n_parm >= 7u) {
      cv = sim_f32(pk + 6u * B_stride);
    }

    let nb: u32 = nm * B_stride + row;
    let stride_sv: u32 = nm_total * B_stride;
    let r: f32 = sim_f32(x_base + 0u * stride_sv + nb);
    let V: f32 = sim_f32(x_base + 1u * stride_sv + nb);
    var c_0: f32 = sim_f32(c_base + 0u * stride_sv + nb);
    var c_1: f32 = 0.0;
    if (n_cvar >= 2u) {
      c_1 = sim_f32(c_base + 1u * stride_sv + nb);
    }
    if (has_lc != 0u) {
      let lc0: f32 = sim_f32(lc_base + nb);
      c_0 += lc0;
      c_1 += lc0;
    }

    var dr: f32 = 0.0;
    var dV: f32 = 0.0;
    eval_mpr_legacy(tau, I, Delta, J, eta, cr, cv, r, V, c_0, c_1, &dr, &dV);

    sim_store_f32(dx_base + 0u * stride_sv + nb, dr);
    sim_store_f32(dx_base + 1u * stride_sv + nb, dV);
  }
}
