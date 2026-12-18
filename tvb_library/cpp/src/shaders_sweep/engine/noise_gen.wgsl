// @include "common/tvb_fp64.wgsl"
// @include "common/tvb_arena.wgsl"
// @include "common/tvb_rng.wgsl"
// @include "common/tvb_equations.wgsl"

// Engine shader 6 (SweepShaderId::NoiseGen):
//   pc.idx0 = subnet `s`
//   pc.idx1 = subnet_local_step low 32 bits (use 0xFFFFFFFFu for OU init)
//   pc.idx2 = subnet_local_step high 32 bits (use 0xFFFFFFFFu for OU init)
//   pc.u0   = 0: generate noise_off (& update ou_eta_off if ntau > 0)
//             1: initialize ou_eta_off when init_eta was empty
//             2: discard `int_elems` MT19937 normals per row (MosaicLegacy off-tick)
//   pc.u1   = 0: read x_off for multiplicative equation; 1: read xi_off
//   pc.u2   = per-lane nsig SimArena offset (0xFFFFFFFFu => static nsig_off)
//   pc.u3   = per-lane noise_scale SimArena offset (0xFFFFFFFFu => 1.0)

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let s: u32 = pc.idx0;
  let B_batch: u32 = ubo.dims.x;
  let B_stride: u32 = ubo.dims.y;
  let n_svar: u32 = sn_desc(s, 0u);
  let n_nodes: u32 = sn_desc(s, 3u);
  let n_modes: u32 = sn_desc(s, 4u);
  let n_int: u32 = sn_desc(s, 12u);
  let noise_kind: u32 = sn_desc(s, 17u);
  let rng_kind: u32 = sn_desc(s, 18u);
  if (noise_kind == 0u || rng_kind == 0u) {
    return;
  }

  let dt_sl: fp64 = f64_bits_to_fp64(vec2<u32>(sn_desc(s, 23u), sn_desc(s, 24u)));
  let ou_E: fp64 = f64_bits_to_fp64(vec2<u32>(sn_desc(s, 25u), sn_desc(s, 26u)));
  let ou_s1e2: fp64 = f64_bits_to_fp64(vec2<u32>(sn_desc(s, 27u), sn_desc(s, 28u)));
  let sqrt_dt: fp64 = f64_bits_to_fp64(vec2<u32>(sn_desc(s, 29u), sn_desc(s, 30u)));
  let coloured: bool = fp64_gt(ou_s1e2, FP64_ZERO) || fp64_gt(dt_sl, FP64_ZERO);
  let is_mul: bool = (noise_kind == 2u);

  let mul_eq_off: u32 = sn_desc(s, 31u);
  let sv_mask_off: u32 = sn_desc(s, 33u);
  let nsig_off: u32 = sn_desc(s, 43u);
  var x_base: u32;
  if (pc.u1 == 0u) {
    x_base = sn_desc(s, 45u);
  } else {
    x_base = sn_desc(s, 46u);
  }
  let noise_base: u32 = sn_desc(s, 60u);
  let eta_base: u32 = sn_desc(s, 61u);
  let pkey_base: u32 = sn_desc(s, 62u);
  let mt_base: u32 = sn_desc(s, 63u);

  let nm: u32 = n_nodes * n_modes;
  let int_elems: u32 = n_int * nm;
  let step_g: u32 = nwg.x * 64u;

  if (pc.u0 == 1u || pc.u0 == 2u) {
    let is_init: bool = (pc.u0 == 1u);
    if (is_init && (!coloured || int_elems == 0u)) {
      return;
    }
    if (rng_kind == 1u) {
      if (int_elems == 0u) {
        return;
      }
      for (var row: u32 = gid.x; row < B_batch; row += step_g) {
        for (var k: u32 = 0u; k < int_elems; k += 1u) {
          let z: fp64 = mt_next_gauss_sim(mt_base, row, B_stride);
          if (is_init) {
            sim_store_fp64(eta_base + (k * B_stride + row) * 2u, z);
          }
        }
      }
    } else if (is_init) {
      // Philox4x32: parallel with step = ~0u64
      let total: u32 = int_elems * B_batch;
      for (var tid: u32 = gid.x; tid < total; tid += step_g) {
        let row: u32 = tid % B_batch;
        let k: u32 = tid / B_batch;
        let key: vec2<u32> = vec2<u32>(sim_words[pkey_base + 0u * B_stride + row],
                                       sim_words[pkey_base + 1u * B_stride + row]);
        let ctr: vec4<u32> = vec4<u32>(0xFFFFFFFFu, 0xFFFFFFFFu, k >> 2u, s);
        let quad: vec4<f32> = philox4x32_normals_f32(ctr, key);
        let zf: f32 = quad[k & 3u];
        sim_store_fp64(eta_base + (k * B_stride + row) * 2u, fp64_from_float(zf));
      }
    }
    return;
  }

  // pc.u0 == 0: generate noise_buf
  var mul_kind: u32 = 0u;
  var mul_par_off: u32 = 0u;
  if (is_mul && mul_eq_off != 0xFFFFFFFFu) {
    mul_kind = static_words[mul_eq_off];
    mul_par_off = mul_eq_off + 2u;
  }

  // Unified NumPyMT19937 (1 thread per row) and Philox4x32 (1 thread per (sv, nm, row))
  let is_mt: bool = (rng_kind == 1u);
  let n_flat: u32 = n_svar * nm;
  let n_outer: u32 = select(n_flat * B_batch, B_batch, is_mt);
  for (var outer: u32 = gid.x; outer < n_outer; outer += step_g) {
    let row: u32 = outer % B_batch;
    let f_beg: u32 = select(outer / B_batch, 0u, is_mt);
    let f_end: u32 = select(f_beg + 1u, n_flat, is_mt);
    var elem_idx: u32 = 0u;
    if (!is_mt) {
      let sv0: u32 = f_beg / nm;
      var int_sv: u32 = 0u;
      for (var u: u32 = 0u; u < sv0; u += 1u) {
        if (static_words[sv_mask_off + u] != 0u) {
          int_sv += 1u;
        }
      }
      elem_idx = int_sv * nm + (f_beg - sv0 * nm);
    }
    for (var flat_idx: u32 = f_beg; flat_idx < f_end; flat_idx += 1u) {
      let sv: u32 = flat_idx / nm;
      if (static_words[sv_mask_off + sv] == 0u) {
        sim_store_f32(noise_base + flat_idx * B_stride + row, 0.0);
        continue;
      }
      var z: fp64;
      if (is_mt) {
        z = mt_next_gauss_sim(mt_base, row, B_stride);
      } else {
        let key: vec2<u32> = vec2<u32>(sim_words[pkey_base + 0u * B_stride + row],
                                       sim_words[pkey_base + 1u * B_stride + row]);
        let ctr: vec4<u32> = vec4<u32>(pc.idx1, pc.idx2, elem_idx >> 2u, s);
        let quad: vec4<f32> = philox4x32_normals_f32(ctr, key);
        z = fp64_from_float(quad[elem_idx & 3u]);
      }
      var dw: fp64;
      if (coloured) {
        let eo: u32 = eta_base + (elem_idx * B_stride + row) * 2u;
        let eta: fp64 = fp64_fma(sim_fp64(eo), ou_E, fp64_mul(ou_s1e2, z));
        sim_store_fp64(eo, eta);
        dw = fp64_mul(dt_sl, eta);
      } else {
        dw = fp64_mul(sqrt_dt, z);
      }
      var ns_val: f32;
      if (pc.u2 != 0xFFFFFFFFu) {
        ns_val = sim_f32(pc.u2 + flat_idx * B_stride + row);
      } else {
        ns_val = st_f32(nsig_off + flat_idx);
      }
      var g: fp64 = fp64_sqrt(fp64_mul(FP64_TWO, fp64_from_float(max(ns_val, 0.0))));
      if (pc.u3 != 0xFFFFFFFFu) {
        g = fp64_mul(g, fp64_from_float(sim_f32(pc.u3 + row)));
      }
      if (is_mul && mul_eq_off != 0xFFFFFFFFu) {
        let xv: fp64 = fp64_from_float(sim_f32(x_base + flat_idx * B_stride + row));
        g = fp64_mul(g, eval_equation_static(mul_kind, mul_par_off, xv));
      }
      sim_store_f32(noise_base + flat_idx * B_stride + row, fp64_to_float(fp64_mul(g, dw)));
      elem_idx += 1u;
    }
  }
}
