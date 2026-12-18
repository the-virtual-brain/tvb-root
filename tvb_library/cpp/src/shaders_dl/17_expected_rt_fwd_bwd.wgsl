// @include "dl_common.wgsl"

// DL shader 17: Expected RT from hazard logits via exact telescoping sum + reverse scan.
// E[RT] = t0 + dt_rt * sum_{m=1..T} S_m, where S_m = prod_{k=0..m-1} (1 - sigmoid(z_k)).
// pc.v0 = (mode_acc, oz, oout_or_odout, odz),
// pc.v1 = (B, T, t0_bits, dt_rt_bits).

const RT_BLK: u32 = 64u;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let mode_acc = pc.v0.x;
  let oz = pc.v0.y;
  let oout_or_odout = pc.v0.z;
  let odz = pc.v0.w;
  let T = pc.v1.y;
  let t0 = F(pc.v1.z);
  let dt_rt = F(pc.v1.w);

  let mode = mode_acc & 1u;
  let acc = (mode_acc & 256u) != 0u;
  let total = pc.v3.x;
  if (total == 0u) {
    return;
  }
  let step_g = nwg.x * 64u;

  if (mode == 0u) {
    for (var b: u32 = gid.x; b < total; b += step_g) {
      var surv: f32 = 1.0;
      var sum_s: f32 = 0.0;
      for (var t: u32 = 0u; t < T; t += 1u) {
        let q = sig_f(-S(oz + b * T + t));
        surv = surv * q;
        sum_s += surv;
      }
      W_acc(oout_or_odout + b, t0 + dt_rt * sum_s, acc);
    }
    return;
  }

  if (T == 0u) {
    return;
  }

  for (var b: u32 = gid.x; b < total; b += step_g) {
    var ckpt: array<f32, 64>;
    var s_buf: array<f32, 64>;
    let dout = select(S(oout_or_odout + b), 1.0, oout_or_odout == 0xFFFFFFFFu);
    let n_blk = (T + RT_BLK - 1u) / RT_BLK;
    ckpt[0] = 1.0;

    if (n_blk > 1u) {
      var surv: f32 = 1.0;
      let max_ckpt = min(n_blk, 64u);
      for (var blk: u32 = 0u; blk < max_ckpt; blk += 1u) {
        ckpt[blk] = surv;
        let end_t = min((blk + 1u) * RT_BLK, T);
        for (var t: u32 = blk * RT_BLK; t < end_t; t += 1u) {
          surv = surv * sig_f(-S(oz + b * T + t));
        }
      }
    }

    var tail: f32 = 0.0;
    var bi: u32 = n_blk;
    while (bi > 0u) {
      bi -= 1u;
      let start_t = bi * RT_BLK;
      let end_t = min(start_t + RT_BLK, T);
      var blk_surv: f32 = ckpt[min(bi, 63u)];
      if (bi >= 64u) {
        for (var t: u32 = 63u * RT_BLK; t < start_t; t += 1u) {
          blk_surv = blk_surv * sig_f(-S(oz + b * T + t));
        }
      }
      let len = end_t - start_t;
      for (var j: u32 = 0u; j < len; j += 1u) {
        blk_surv = blk_surv * sig_f(-S(oz + b * T + start_t + j));
        s_buf[j] = blk_surv;
      }
      var jj: u32 = len;
      while (jj > 0u) {
        jj -= 1u;
        let t = start_t + jj;
        tail += s_buf[jj];
        let h = sig_f(S(oz + b * T + t));
        W_acc(odz + b * T + t, -dout * dt_rt * h * tail, acc);
      }
    }
  }
}
