// @include "common/tvb_dfun_common.wgsl"
// Auto-generated WGSL kernel for model_id 119: MontbrioPazoRoxin (precision=float)

fn eval_dfun_point(p_arr: array<f32, 7>, x_arr: array<f32, 2>, c_arr: array<f32, 2>, dx_arr: ptr<function, array<f32, 2>>) {
  let v_pi: f32 = TVB_PI_F;
  let v_tau: f32 = p_arr[0];
  let v_Delta: f32 = p_arr[1];
  let v_eta: f32 = p_arr[2];
  let v_J: f32 = p_arr[3];
  let v_I: f32 = p_arr[4];
  let v_cr: f32 = p_arr[5];
  let v_cv: f32 = p_arr[6];
  let v_r: f32 = x_arr[0];
  let v_V: f32 = x_arr[1];
  let v_Coupling_Term_r: f32 = c_arr[0];
  let v_Coupling_Term_V: f32 = c_arr[1];
  (*dx_arr)[0] = ((((1.0) / (v_tau))) * (((((v_Delta) / (((v_pi) * (v_tau))))) + (((((2.0) * (v_V))) * (v_r))))));
  (*dx_arr)[1] = ((((1.0) / (v_tau))) * (((((((((((((((v_V) * (v_V))) - (((((((((9.869604110717773) * (v_tau))) * (v_tau))) * (v_r))) * (v_r))))) + (v_eta))) + (((((v_J) * (v_tau))) * (v_r))))) + (v_I))) + (((v_cr) * (v_Coupling_Term_r))))) + (((v_cv) * (v_Coupling_Term_V))))));
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
  let s: u32 = pc.idx0;
  let stage: u32 = pc.idx1;
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let n_nodes: u32 = sn_desc(s, 3u);
  let n_modes: u32 = sn_desc(s, 4u);
  let n_parm: u32 = sn_desc(s, 2u);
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
      let nb: u32 = nm * B_stride + row;
      let stride_sv: u32 = nm_total * B_stride;
      let pk: u32 = p_base + node * n_parm * B_stride + row;
      var p_vals: array<f32, 7>;
      for (var pi: u32 = 0u; pi < 7u; pi += 1u) { p_vals[pi] = sim_f32(pk + pi * B_stride); }
      var x_cur: array<f32, 2>;
      for (var sv: u32 = 0u; sv < 2u; sv += 1u) { x_cur[sv] = sim_f32(x_base + sv * stride_sv + nb); }
      var pkey: vec2<u32> = vec2<u32>(0u, 0u);
      var g_white: array<f32, 2>;
      if (noise_active) {
        pkey = vec2<u32>(sim_words[pkey_base + 0u * B_stride + row], sim_words[pkey_base + 1u * B_stride + row]);
        if (!coloured) {
          for (var sv: u32 = 0u; sv < 2u; sv += 1u) {
            g_white[sv] = sqrt(2.0 * st_f32(nsig_off + (sv * nm_total + nm))) * sqrt_dt_f;
          }
        }
      }
      for (var sub: u32 = 0u; sub < n_sub; sub += 1u) {
        let cb: u32 = select(c1_base, c0_base, sub == 0u);
        var c_vals: array<f32, 2>;
        for (var cv: u32 = 0u; cv < 2u; cv += 1u) { c_vals[cv] = sim_f32(cb + cv * stride_sv + nb); }
        var nz: array<f32, 2>;
        for (var sv: u32 = 0u; sv < 2u; sv += 1u) { nz[sv] = 0.0; }
        if (noise_active) {
          let slo: u32 = pc.u0 + sub;
          let shi: u32 = pc.u1 + select(0u, 1u, slo < pc.u0);
          if (!coloured) {
            for (var sv: u32 = 0u; sv < 2u; sv += 1u) {
              let elem_idx: u32 = sv * nm_total + nm;
              nz[sv] = g_white[sv] * philox4x32_normal_1_f32(vec4<u32>(slo, shi, elem_idx >> 2u, s), pkey, elem_idx & 3u);
            }
          } else {
            for (var sv: u32 = 0u; sv < 2u; sv += 1u) {
              nz[sv] = dfun_philox_coloured_additive_noise(s, sv, nm, nm_total, row, B_stride, slo, shi, pkey, eta_base, nsig_off);
            }
          }
        }
        var x_eval: array<f32, 2>;
        var dx1: array<f32, 2>;
        for (var sv: u32 = 0u; sv < 2u; sv += 1u) { x_eval[sv] = x_cur[sv]; }
        for (var rk: u32 = 0u; rk < 2u; rk += 1u) {
          var dx_cur: array<f32, 2>;
          eval_dfun_point(p_vals, x_eval, c_vals, &dx_cur);
          if (rk == 0u) {
            for (var sv: u32 = 0u; sv < 2u; sv += 1u) {
              dx1[sv] = dx_cur[sv];
              let v: f32 = x_cur[sv] + dt * dx1[sv] + nz[sv];
              x_eval[sv] = dfun_apply_bounds(s, 119u, sv, nm, nm_total, v, sv_lo_off, sv_hi_off, n_clamp, clamp_idx_off, clamp_val_off);
            }
          } else {
            for (var sv: u32 = 0u; sv < 2u; sv += 1u) {
              var v: f32 = x_cur[sv] + dt * 0.5 * (dx1[sv] + dx_cur[sv]) + nz[sv];
              v = dfun_apply_bounds(s, 119u, sv, nm, nm_total, v, sv_lo_off, sv_hi_off, n_clamp, clamp_idx_off, clamp_val_off);
              if (f32_isnan(v) || f32_isinf(v)) { flag_mark_nonfinite(row); }
              x_cur[sv] = v;
            }
          }
        }
        if (n_hc > 0u) {
          let rslot: u32 = (ring_slot0 + sub) & (H_cap - 1u);
          for (var hc: u32 = 0u; hc < n_hc; hc += 1u) {
            let hsv: u32 = static_words[st_hcv + hc];
            sim_store_f32(ring_base + (((hc * H_cap + rslot) * nm_total) + nm) * B_stride + row, x_cur[hsv]);
          }
        }
        if (n_sub == 2u && sub == 0u && write_mid_xi) {
          for (var sv: u32 = 0u; sv < 2u; sv += 1u) { sim_store_f32(xi_base + sv * stride_sv + nb, x_cur[sv]); }
        }
      }
      for (var sv: u32 = 0u; sv < 2u; sv += 1u) { sim_store_f32(x_base + sv * stride_sv + nb, x_cur[sv]); }
    }
    return;
  }

  let has_lc: u32 = sn_desc(s, 15u);
  let n_lc: u32 = sn_desc(s, 14u);
  var x_base: u32 = 0u;
  var dx_base: u32 = 0u;
  dfun_stage_offsets(s, stage, &x_base, &dx_base);
  let c_base: u32 = sn_desc(s, 52u);
  let lc_base: u32 = sn_desc(s, 58u);
  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let nm: u32 = tid / B_batch;
    let row: u32 = tid - nm * B_batch;
    let node: u32 = nm / n_modes;
    let nb: u32 = nm * B_stride + row;
    let stride_sv: u32 = nm_total * B_stride;
    let pk: u32 = p_base + node * n_parm * B_stride + row;
    var p_vals: array<f32, 7>;
    for (var pi: u32 = 0u; pi < 7u; pi += 1u) { p_vals[pi] = sim_f32(pk + pi * B_stride); }
    var x_vals: array<f32, 2>;
    for (var sv: u32 = 0u; sv < 2u; sv += 1u) { x_vals[sv] = sim_f32(x_base + sv * stride_sv + nb); }
    var c_vals: array<f32, 2>;
    for (var cv: u32 = 0u; cv < 2u; cv += 1u) { c_vals[cv] = sim_f32(c_base + cv * stride_sv + nb); }
    var dx_vals: array<f32, 2>;
    eval_dfun_point(p_vals, x_vals, c_vals, &dx_vals);
    for (var sv: u32 = 0u; sv < 2u; sv += 1u) { sim_store_f32(dx_base + sv * stride_sv + nb, dx_vals[sv]); }
  }
}
