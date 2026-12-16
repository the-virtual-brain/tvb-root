// @include "dl_common.wgsl"

// DL shader 12: Conv2D 3x3 (padding = 1) NCHW forward & backward.
// pc.v0 = (mode_acc, ox, oW, ob), pc.v1 = (oy, B, C_in, H_in),
// pc.v2 = (W_in, C_out, stride, 0).
// mode = mode_acc & 3u (0=fwd, 1=dx, 2=dW+db), acc = (mode_acc & 256u) != 0u.
// H_out = (H_in - 1u) / stride + 1u, W_out = (W_in - 1u) / stride + 1u.

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mode_acc = pc.v0.x;
  let ox = pc.v0.y;
  let oW = pc.v0.z;
  let ob = pc.v0.w;
  let oy = pc.v1.x;
  let B = pc.v1.y;
  let C_in = pc.v1.z;
  let H_in = pc.v1.w;
  let W_in = pc.v2.x;
  let C_out = pc.v2.y;
  let stride = pc.v2.z;

  let mode = mode_acc & 3u;
  let acc = (mode_acc & 256u) != 0u;
  let total = pc.v3.x;
  if (C_in == 0u || C_out == 0u || H_in == 0u || W_in == 0u || stride == 0u || total == 0u) {
    return;
  }

  let H_out = (H_in - 1u) / stride + 1u;
  let W_out = (W_in - 1u) / stride + 1u;
  let step_g = nwg.x * 64u;

  if (mode == 0u) {
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let ow = tid % W_out;
      let t1 = tid / W_out;
      let oh = t1 % H_out;
      let t2 = t1 / H_out;
      let co = t2 % C_out;
      let b = t2 / C_out;

      var s: f32 = 0.0;
      if (ob != 0xFFFFFFFFu) {
        s = S(ob + co);
      }
      for (var ci: u32 = 0u; ci < C_in; ci += 1u) {
        for (var kh: u32 = 0u; kh < 3u; kh += 1u) {
          let hi = i32(oh * stride) + i32(kh) - 1;
          if (hi >= 0 && u32(hi) < H_in) {
            let x_row = ((b * C_in + ci) * H_in + u32(hi)) * W_in;
            let w_row = ((co * C_in + ci) * 3u + kh) * 3u;
            for (var kw: u32 = 0u; kw < 3u; kw += 1u) {
              let wi = i32(ow * stride) + i32(kw) - 1;
              if (wi >= 0 && u32(wi) < W_in) {
                s += S(ox + x_row + u32(wi)) * S(oW + w_row + kw);
              }
            }
          }
        }
      }
      W_acc(oy + tid, s, acc);
    }
    return;
  }

  if (mode == 1u) {
    for (var tid: u32 = gid.x; tid < total; tid += step_g) {
      let wi = tid % W_in;
      let t1 = tid / W_in;
      let hi = t1 % H_in;
      let t2 = t1 / H_in;
      let ci = t2 % C_in;
      let b = t2 / C_in;

      var s: f32 = 0.0;
      for (var kh: u32 = 0u; kh < 3u; kh += 1u) {
        let h_num = i32(hi) + 1 - i32(kh);
        if (h_num < 0 || (u32(h_num) % stride) != 0u) {
          continue;
        }
        let oh = u32(h_num) / stride;
        if (oh >= H_out) {
          continue;
        }
        for (var kw: u32 = 0u; kw < 3u; kw += 1u) {
          let w_num = i32(wi) + 1 - i32(kw);
          if (w_num < 0 || (u32(w_num) % stride) != 0u) {
            continue;
          }
          let ow = u32(w_num) / stride;
          if (ow >= W_out) {
            continue;
          }
          for (var co: u32 = 0u; co < C_out; co += 1u) {
            let dy_idx = ((b * C_out + co) * H_out + oh) * W_out + ow;
            let w_idx = ((co * C_in + ci) * 3u + kh) * 3u + kw;
            s += S(oy + dy_idx) * S(oW + w_idx);
          }
        }
      }
      W_acc(ox + tid, s, acc);
    }
    return;
  }

  // mode == 2u: dW and optional db
  let w_sz = C_out * C_in * 9u;
  for (var tid: u32 = gid.x; tid < total; tid += step_g) {
    if (tid < w_sz) {
      let kw = tid % 3u;
      let t1 = tid / 3u;
      let kh = t1 % 3u;
      let t2 = t1 / 3u;
      let ci = t2 % C_in;
      let co = t2 / C_in;

      var s: f32 = 0.0;
      for (var b: u32 = 0u; b < B; b += 1u) {
        for (var oh: u32 = 0u; oh < H_out; oh += 1u) {
          let hi = i32(oh * stride) + i32(kh) - 1;
          if (hi >= 0 && u32(hi) < H_in) {
            let x_row = ((b * C_in + ci) * H_in + u32(hi)) * W_in;
            let dy_row = ((b * C_out + co) * H_out + oh) * W_out;
            for (var ow: u32 = 0u; ow < W_out; ow += 1u) {
              let wi = i32(ow * stride) + i32(kw) - 1;
              if (wi >= 0 && u32(wi) < W_in) {
                s += S(ox + x_row + u32(wi)) * S(oy + dy_row + ow);
              }
            }
          }
        }
      }
      W_acc(oW + tid, s, acc);
    } else if (ob != 0xFFFFFFFFu) {
      let co = tid - w_sz;
      if (co < C_out) {
        var sb: f32 = 0.0;
        for (var b: u32 = 0u; b < B; b += 1u) {
          for (var oh: u32 = 0u; oh < H_out; oh += 1u) {
            let dy_row = ((b * C_out + co) * H_out + oh) * W_out;
            for (var ow: u32 = 0u; ow < W_out; ow += 1u) {
              sb += S(oy + dy_row + ow);
            }
          }
        }
        W_acc(ob + co, sb, acc);
      }
    }
  }
}
