// @include "dl_common_atomic.wgsl"

// DL shader 14: Log-polar fovea bilinear gather & backward scatter (d_gaze, atomic CAS d_img).
// pc.v0 = (mode_acc, oimg, ogaze, oout),
// pc.v1 = (odest, B, C, H_img),
// pc.v2 = (W_img, packed_rr, r_max_bits, alpha_r_bits).
// packed_rr: n_rings = packed_rr & 0xFFFFu, n_rays = packed_rr >> 16u.
// mode = mode_acc & 3u (0=fwd, 1=d_gaze, 2=d_img), acc = (mode_acc & 256u) != 0u.

fn fovea_radius(k: u32, n_rings: u32, r_max: f32, alpha_r: f32) -> f32 {
  let u_k = (f32(k) + 0.5) / f32(n_rings);
  if (abs(alpha_r) > 1.0e-4) {
    let den = exp(clamp(alpha_r, -60.0, 60.0)) - 1.0;
    let num = exp(clamp(alpha_r * u_k, -60.0, 60.0)) - 1.0;
    return r_max * (num / den);
  }
  return r_max * u_k;
}

fn img_sample_zero(base: u32, iy: i32, ix: i32, H_img: u32, W_img: u32) -> f32 {
  if (ix >= 0 && ix < i32(W_img) && iy >= 0 && iy < i32(H_img)) {
    return S(base + u32(iy) * W_img + u32(ix));
  }
  return 0.0;
}

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mode_acc = pc.v0.x;
  let oimg = pc.v0.y;
  let ogaze = pc.v0.z;
  let oout = pc.v0.w;
  let odest = pc.v1.x;
  let C = pc.v1.z;
  let H_img = pc.v1.w;
  let W_img = pc.v2.x;
  let packed_rr = pc.v2.y;
  let r_max = F(pc.v2.z);
  let alpha_r = F(pc.v2.w);

  let n_rings = packed_rr & 0xFFFFu;
  let n_rays = packed_rr >> 16u;
  let mode = mode_acc & 3u;
  let acc = (mode_acc & 256u) != 0u;
  let total = pc.v3.x;
  if (C == 0u || H_img == 0u || W_img == 0u || n_rings == 0u || n_rays == 0u || total == 0u) {
    return;
  }

  let two_pi = 6.283185307179586;
  let w_scale = 0.5 * f32(W_img - 1u);
  let h_scale = 0.5 * f32(H_img - 1u);
  let fw = f32(W_img);
  let fh = f32(H_img);
  let step_g = nwg.x * 64u;

  if (mode == 0u) {
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let m = tid % n_rays;
      let t1 = tid / n_rays;
      let k = t1 % n_rings;
      let t2 = t1 / n_rings;
      let c = t2 % C;
      let b = t2 / C;

      let gx = S(ogaze + b * 2u);
      let gy = S(ogaze + b * 2u + 1u);
      let r_k = fovea_radius(k, n_rings, r_max, alpha_r);
      let theta = two_pi * f32(m) / f32(n_rays);
      let sx = gx + r_k * cos(theta);
      let sy = gy + r_k * sin(theta);
      let px = (sx + 1.0) * w_scale;
      let py = (sy + 1.0) * h_scale;

      var val: f32 = 0.0;
      if (px > -1.0 && px < fw && py > -1.0 && py < fh) {
        let fx = floor(px);
        let fy = floor(py);
        let ix0 = i32(fx);
        let iy0 = i32(fy);
        let ix1 = ix0 + 1;
        let iy1 = iy0 + 1;
        let wx = px - fx;
        let wy = py - fy;

        let plane = oimg + (b * C + c) * H_img * W_img;
        let v00 = img_sample_zero(plane, iy0, ix0, H_img, W_img);
        let v01 = img_sample_zero(plane, iy0, ix1, H_img, W_img);
        let v10 = img_sample_zero(plane, iy1, ix0, H_img, W_img);
        let v11 = img_sample_zero(plane, iy1, ix1, H_img, W_img);
        val = (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) +
              wy * ((1.0 - wx) * v10 + wx * v11);
      }
      W_acc(oout + tid, val, acc);
    }
    return;
  }

  if (mode == 1u) {
    // d_gaze: total = B * 2u (zero atomics)
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let b = tid >> 1u;
      let coord = tid & 1u;
      let dscale = select(w_scale, h_scale, coord != 0u);
      let gx = S(ogaze + b * 2u);
      let gy = S(ogaze + b * 2u + 1u);

      var sum_g: f32 = 0.0;
      for (var k: u32 = 0u; k < n_rings; k += 1u) {
        let r_k = fovea_radius(k, n_rings, r_max, alpha_r);
        for (var m: u32 = 0u; m < n_rays; m += 1u) {
          let theta = two_pi * f32(m) / f32(n_rays);
          let sx = gx + r_k * cos(theta);
          let sy = gy + r_k * sin(theta);
          let px = (sx + 1.0) * w_scale;
          let py = (sy + 1.0) * h_scale;
          if (px > -1.0 && px < fw && py > -1.0 && py < fh) {
            let fx = floor(px);
            let fy = floor(py);
            let ix0 = i32(fx);
            let iy0 = i32(fy);
            let ix1 = ix0 + 1;
            let iy1 = iy0 + 1;
            let wx = px - fx;
            let wy = py - fy;

            for (var c: u32 = 0u; c < C; c += 1u) {
              let plane = oimg + (b * C + c) * H_img * W_img;
              let v00 = img_sample_zero(plane, iy0, ix0, H_img, W_img);
              let v01 = img_sample_zero(plane, iy0, ix1, H_img, W_img);
              let v10 = img_sample_zero(plane, iy1, ix0, H_img, W_img);
              let v11 = img_sample_zero(plane, iy1, ix1, H_img, W_img);
              let d_p = select(
                (1.0 - wy) * (v01 - v00) + wy * (v11 - v10),
                (1.0 - wx) * (v10 - v00) + wx * (v11 - v01),
                coord != 0u
              );
              let dout = S(oout + ((b * C + c) * n_rings + k) * n_rays + m);
              sum_g += dout * d_p * dscale;
            }
          }
        }
      }
      W_acc(odest + tid, sum_g, acc);
    }
    return;
  }

  // mode == 2u: d_img atomic CAS scatter-add (host/tape pre-zeroes d_img when acc == 0)
  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    let m = tid % n_rays;
    let t1 = tid / n_rays;
    let k = t1 % n_rings;
    let t2 = t1 / n_rings;
    let c = t2 % C;
    let b = t2 / C;

    let gx = S(ogaze + b * 2u);
    let gy = S(ogaze + b * 2u + 1u);
    let r_k = fovea_radius(k, n_rings, r_max, alpha_r);
    let theta = two_pi * f32(m) / f32(n_rays);
    let sx = gx + r_k * cos(theta);
    let sy = gy + r_k * sin(theta);
    let px = (sx + 1.0) * w_scale;
    let py = (sy + 1.0) * h_scale;

    if (px > -1.0 && px < fw && py > -1.0 && py < fh) {
      let fx = floor(px);
      let fy = floor(py);
      let ix0 = i32(fx);
      let iy0 = i32(fy);
      let ix1 = ix0 + 1;
      let iy1 = iy0 + 1;
      let wx = px - fx;
      let wy = py - fy;
      let dout = S(oout + tid);
      let plane = odest + (b * C + c) * H_img * W_img;

      if (iy0 >= 0 && iy0 < i32(H_img)) {
        let row0 = plane + u32(iy0) * W_img;
        if (ix0 >= 0 && ix0 < i32(W_img)) {
          atomic_add_f32(row0 + u32(ix0), dout * (1.0 - wy) * (1.0 - wx));
        }
        if (ix1 >= 0 && ix1 < i32(W_img)) {
          atomic_add_f32(row0 + u32(ix1), dout * (1.0 - wy) * wx);
        }
      }
      if (iy1 >= 0 && iy1 < i32(H_img)) {
        let row1 = plane + u32(iy1) * W_img;
        if (ix0 >= 0 && ix0 < i32(W_img)) {
          atomic_add_f32(row1 + u32(ix0), dout * wy * (1.0 - wx));
        }
        if (ix1 >= 0 && ix1 < i32(W_img)) {
          atomic_add_f32(row1 + u32(ix1), dout * wy * wx);
        }
      }
    }
  }
}
