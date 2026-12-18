// @include "dl_common.wgsl"

// DL shader 5: Workgroup-tiled batched GEMM.
// C[b] (+)= alpha * op(A[ba]) * op(B[bb])
// pc.v0 = (oa, ob, oc, M), pc.v1 = (N, K, batch, fl), pc.v2 = (alpha_bits, 0, 0, 0)
// fl: bit 0 = transA, bit 1 = transB, bit 2 = acc, bit 3 = bcastA, bit 4 = bcastB.
// All loops & workgroupBarrier() calls are strictly workgroup-uniform.

var<workgroup> tileA: array<f32, 64>;
var<workgroup> tileB: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let oa = pc.v0.x;
  let ob = pc.v0.y;
  let oc = pc.v0.z;
  let M = pc.v0.w;
  let N = pc.v1.x;
  let K = pc.v1.y;
  let batch = pc.v1.z;
  let fl = pc.v1.w;
  let alpha = F(pc.v2.x);

  let tA = (fl & 1u) != 0u;
  let tB = (fl & 2u) != 0u;
  let acc = (fl & 4u) != 0u;
  let bcastA = (fl & 8u) != 0u;
  let bcastB = (fl & 16u) != 0u;

  let n_tiles_m = (M + 7u) / 8u;
  let n_tiles_n = (N + 7u) / 8u;
  let tm_tn = n_tiles_m * n_tiles_n;
  let total_tiles = batch * tm_tn;

  let lm = lid >> 3u;
  let ln = lid & 7u;

  for (var tile_idx: u32 = wid.x; tile_idx < total_tiles; tile_idx += nwg.x) {
    let b = tile_idx / tm_tn;
    let rem = tile_idx - b * tm_tn;
    let tm = rem / n_tiles_n;
    let tn = rem - tm * n_tiles_n;

    let ba = select(b, 0u, bcastA);
    let bb = select(b, 0u, bcastB);
    let ab = oa + ba * M * K;
    let b_base = ob + bb * K * N;
    let cb = oc + b * M * N;

    let gm = tm * 8u + lm;
    let gn = tn * 8u + ln;

    var acc_v: f32 = 0.0;
    for (var k0: u32 = 0u; k0 < K; k0 += 8u) {
      let ka = k0 + ln;
      var av: f32 = 0.0;
      if (gm < M && ka < K) {
        if (tA) {
          av = S(ab + ka * M + gm);
        } else {
          av = S(ab + gm * K + ka);
        }
      }
      tileA[lid] = av;

      let kb = k0 + lm;
      var bv: f32 = 0.0;
      if (kb < K && gn < N) {
        if (tB) {
          bv = S(b_base + gn * K + kb);
        } else {
          bv = S(b_base + kb * N + gn);
        }
      }
      tileB[lid] = bv;

      workgroupBarrier();

      for (var kk: u32 = 0u; kk < 8u; kk += 1u) {
        acc_v += tileA[lm * 8u + kk] * tileB[kk * 8u + ln];
      }

      workgroupBarrier();
    }

    if (gm < M && gn < N) {
      let ci = cb + gm * N + gn;
      W_acc(ci, alpha * acc_v, acc);
    }
  }
}
