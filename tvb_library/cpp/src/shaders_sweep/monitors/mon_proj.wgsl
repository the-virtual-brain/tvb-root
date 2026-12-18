// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"
// @include "common/tvb_rng.wgsl"
// @include "common/tvb_equations.wgsl"
// @include "common/tvb_monitor_common.wgsl"

// Monitor shader 12 (SweepShaderId::MonProj):
// Handles Projection (7), EEG (8), MEG (9), iEEG (10):
// `roi_aux_off` (46): [ref_vec_off, finite_mask_off, obs_nsig_off, obs_nsig_mode, obs_mul_eq_off]
// `mf_state_off` (42) layout:
//   - accum: `n_voi * n_sensors * B_stride * 2u` fp64 words
//   - ou_eta: `n_sensors * n_voi * B_stride * 2u` fp64 words (`[idx_sv * B_stride + row]`)
//   - obs_philox_key: `2 * B_stride` uints
//   - obs_mt_state: `628 * B_stride` uints
//   - sample_tmp: `n_voi * n_sensors * B_stride * 2u` fp64 words (holds averaged/noised before EEG ref)
// Dispatches:
//   pc.u0 == 0: accumulate `gain @ x` into `accum`;
//   pc.u0 == 1: finish averaging into `sample_tmp`;
//   pc.u0 == 3: additive/OU obsnoise into `sample_tmp` (uses `pc.idx2/pc.idx3 = philox_step` lo/hi);
//   pc.u0 == 2: apply EEG `ref_vec` subtraction (if EEG && has_ref_vec) and call `mon_emit_elem` (`pc.idx1 = emit_idx`).

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mi: u32 = pc.idx0;
  let emit_idx: u32 = pc.idx1;
  let op: u32 = pc.u0;
  let kind: u32 = mn_desc(mi, 0u);
  let istep: u32 = mn_desc(mi, 2u);
  let n_voi: u32 = mn_desc(mi, 6u);
  let src_nodes: u32 = mn_desc(mi, 8u);
  let n_sensors: u32 = mn_desc(mi, 18u);
  let has_ref: bool = (kind == 8u && mn_desc(mi, 19u) != 0u);
  let has_obs: bool = (mn_desc(mi, 20u) != 0u);
  let obs_rng: u32 = mn_desc(mi, 21u);    // 0=None, 1=MT, 2=Philox
  let obs_nkind: u32 = mn_desc(mi, 22u);  // 0=None, 1=Add, 2=Mul
  let gain_off: u32 = mn_desc(mi, 41u);
  let mf_off: u32 = mn_desc(mi, 42u);
  let aux_off: u32 = mn_desc(mi, 46u);

  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let n_vs: u32 = n_voi * n_sensors;
  let accum_off: u32 = mf_off;
  let eta_off: u32 = accum_off + n_vs * B_stride * 2u;
  let pkey_off: u32 = eta_off + n_vs * B_stride * 2u;
  let mt_off: u32 = pkey_off + 2u * B_stride;
  let stmp_off: u32 = mt_off + 628u * B_stride;
  let step_g: u32 = nwg.x * 64u;

  if (op == 0u) {
    // Accumulate gain @ sum_modes(x) into fp64 accum (1 thread per (v, s, row))
    let total: u32 = n_vs * B_batch;
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let vs: u32 = tid / B_batch;
      let s: u32 = vs % n_sensors;
      let v: u32 = vs / n_sensors;
      let go: u32 = gain_off + s * src_nodes;
      var dot: fp64 = FP64_ZERO;
      for (var j: u32 = 0u; j < src_nodes; j += 1u) {
        let g: f32 = st_f32(go + j);
        if (g == 0.0) {
          continue;
        }
        // mon_read_src_node_mode already sums over src_modes because Projection monitors force ModeReduction::Sum
        let xs: fp64 = fp64_from_float(mon_read_src_node_mode(mi, v, j, 0u, row, B_stride));
        dot = fp64_fma(fp64_from_float(g), xs, dot);
      }
      let ao: u32 = accum_off + (vs * B_stride + row) * 2u;
      mf_store_fp64(ao, fp64_add(mf_fp64(ao), dot));
    }
    return;
  }

  if (op == 1u) {
    // Average accum -> stmp_off (pc.u1 > 0 overrides istep for partial-tail flush)
    let eff_den: u32 = select(istep, pc.u1, pc.u1 > 0u);
    let inv_is: fp64 = fp64_div(FP64_ONE, fp64_from_int(i32(eff_den)));
    let total: u32 = n_vs * B_batch;
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let row: u32 = tid % B_batch;
      let vs: u32 = tid / B_batch;
      let ao: u32 = accum_off + (vs * B_stride + row) * 2u;
      let avg: fp64 = fp64_mul(mf_fp64(ao), inv_is);
      mf_store_fp64(ao, FP64_ZERO);
      mf_store_fp64(stmp_off + (vs * B_stride + row) * 2u, avg);
    }
    return;
  }

  if (op == 3u) {
    if (!has_obs || obs_nkind == 0u || obs_rng == 0u || n_vs == 0u) {
      return;
    }
    let ou_E: fp64 = f64_bits_to_fp64(vec2<u32>(mn_desc(mi, 31u), mn_desc(mi, 32u)));
    let ou_s1e2: fp64 = f64_bits_to_fp64(vec2<u32>(mn_desc(mi, 33u), mn_desc(mi, 34u)));
    let dt_sl: fp64 = f64_bits_to_fp64(vec2<u32>(mn_desc(mi, 35u), mn_desc(mi, 36u)));
    let sqdt: fp64 = f64_bits_to_fp64(vec2<u32>(mn_desc(mi, 37u), mn_desc(mi, 38u)));
    let coloured: bool = fp64_gt(ou_s1e2, FP64_ZERO) || fp64_gt(dt_sl, FP64_ZERO);
    let is_mul: bool = (obs_nkind == 2u);
    let nsig_off: u32 = static_words[aux_off + 2u];
    let nsig_mode: u32 = static_words[aux_off + 3u];
    let mul_eq_off: u32 = static_words[aux_off + 4u];
    var mul_kind: u32 = 0u;
    var mul_par: u32 = 0u;
    if (is_mul && mul_eq_off != 0xFFFFFFFFu) {
      mul_kind = static_words[mul_eq_off];
      mul_par = mul_eq_off + 2u;
    }
    let stream_id: u32 = 0x80000000u | mi;

    let is_mt: bool = (obs_rng == 1u);
    let n_outer: u32 = select(n_vs * B_batch, B_batch, is_mt);
    for (var outer: u32 = gid.x; outer < n_outer; outer += step_g) {
      let row: u32 = outer % B_batch;
      let sv_beg: u32 = select(outer / B_batch, 0u, is_mt);
      let sv_end: u32 = select(sv_beg + 1u, n_vs, is_mt);
      for (var idx_sv: u32 = sv_beg; idx_sv < sv_end; idx_sv += 1u) {
        let s: u32 = idx_sv / n_voi;
        let v: u32 = idx_sv - s * n_voi;
        let idx_vs: u32 = v * n_sensors + s;
        var z: fp64;
        if (is_mt) {
          z = mt_next_gauss_mf(mt_off, row, B_stride);
        } else {
          let key: vec2<u32> = vec2<u32>(mf_words[pkey_off + 0u * B_stride + row],
                                         mf_words[pkey_off + 1u * B_stride + row]);
          let ctr: vec4<u32> = vec4<u32>(pc.idx2, pc.idx3, idx_sv >> 2u, stream_id);
          let quad: vec4<f32> = philox4x32_normals_f32(ctr, key);
          z = fp64_from_float(quad[idx_sv & 3u]);
        }
        var rnz: fp64;
        if (coloured) {
          let eo: u32 = eta_off + (idx_sv * B_stride + row) * 2u;
          let eta: fp64 = fp64_fma(mf_fp64(eo), ou_E, fp64_mul(ou_s1e2, z));
          mf_store_fp64(eo, eta);
          rnz = fp64_mul(dt_sl, eta);
        } else {
          rnz = fp64_mul(sqdt, z);
        }
        var ns_v: f32 = 0.0;
        if (nsig_mode == 1u) {
          ns_v = st_f32(nsig_off + s);
        } else if (nsig_mode == 2u) {
          ns_v = st_f32(nsig_off + v);
        } else if (nsig_mode == 3u) {
          ns_v = st_f32(nsig_off + idx_vs);
        } else if (nsig_mode == 4u) {
          ns_v = st_f32(nsig_off);
        }
        var g: fp64 = FP64_ONE;
        if (nsig_mode != 0u) {
          g = fp64_sqrt(fp64_mul(FP64_TWO, fp64_from_float(ns_v)));
        }
        if (pc.u2 != 0xFFFFFFFFu) {
          g = fp64_mul(g, fp64_from_float(mf_f32(pc.u2 + row)));
        }
        let so: u32 = stmp_off + (idx_vs * B_stride + row) * 2u;
        let smp: fp64 = mf_fp64(so);
        if (is_mul && mul_eq_off != 0xFFFFFFFFu) {
          g = fp64_mul(g, eval_equation_static(mul_kind, mul_par, smp));
        }
        mf_store_fp64(so, fp64_fma(g, rnz, smp));
      }
    }
    return;
  }

  // op == 2u: optional EEG reference subtraction + emit
  var ref_vec_off: u32 = 0u;
  var fin_mask_off: u32 = 0u;
  if (has_ref) {
    ref_vec_off = static_words[aux_off + 0u];
    fin_mask_off = static_words[aux_off + 1u];
  }
  let total: u32 = n_vs * B_batch;
  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let row: u32 = tid % B_batch;
    let vs: u32 = tid / B_batch;
    let v: u32 = vs / n_sensors;
    var val: fp64 = mf_fp64(stmp_off + (vs * B_stride + row) * 2u);
    if (has_ref) {
      var ref_val: fp64 = FP64_ZERO;
      for (var k: u32 = 0u; k < n_sensors; k += 1u) {
        if (static_words[fin_mask_off + k] != 0u) {
          let rv: f32 = st_f32(ref_vec_off + k);
          let sv: fp64 = mf_fp64(stmp_off + ((v * n_sensors + k) * B_stride + row) * 2u);
          ref_val = fp64_fma(fp64_from_float(rv), sv, ref_val);
        }
      }
      val = fp64_sub(val, ref_val);
    }
    mon_emit_elem(mi, emit_idx, vs, n_vs, row, B_stride, fp64_to_float(val));
  }
}
