#pragma once
// Standalone Vulkan 1.1 Compute Differentiable Brain-IR Backend (`vulkan`).
// Uses dynamic `dlopen` Vulkan loader (`tvb_trn_vk_api.hpp`) and precompiled
// deterministic SPIR-V compute shaders (`tvb_trn_vk_shaders.hpp`) with zero
// float atomics and zero external tensor/SDK build dependencies.

#include "tvb_trn_ir.hpp"
#include "tvb_trn_vk_api.hpp"
#include "tvb_trn_vk_shaders.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace tvb::trn {

namespace vk_detail {

inline void cmd_barrier_all(vk::VkCtx &ctx, VkCommandBuffer cb) {
  VkMemoryBarrier mb{
      VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      nullptr,
      VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
          VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
  };
  ctx.cmd_barrier(
      cb,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
}

inline void begin_cmd(vk::VkCtx &ctx) {
  vk::check_vk(ctx.reset_cbuf(ctx.cmd_buf, 0u), "vkResetCommandBuffer");
  VkCommandBufferBeginInfo bi{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      nullptr,
      VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      nullptr,
  };
  vk::check_vk(ctx.begin_cbuf(ctx.cmd_buf, &bi), "vkBeginCommandBuffer");
}

inline void submit_and_wait(vk::VkCtx &ctx) {
  vk::check_vk(ctx.end_cbuf(ctx.cmd_buf), "vkEndCommandBuffer");
  vk::check_vk(ctx.reset_fences(ctx.device, 1u, &ctx.fence), "vkResetFences");
  VkSubmitInfo si{
      VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr, 0u, nullptr, nullptr, 1u, &ctx.cmd_buf, 0u, nullptr,
  };
  vk::check_vk(ctx.queue_submit(ctx.queue, 1u, &si, ctx.fence), "vkQueueSubmit");
  vk::check_vk(ctx.wait_fences(ctx.device, 1u, &ctx.fence, 1u, UINT64_MAX), "vkWaitForFences");
}

inline void upload_via_staging(vk::VkCtx &ctx, vk::VkBuf &stage, vk::VkBuf &dev,
                               const void *src, size_t nbytes, size_t dst_off = 0) {
  if (nbytes == 0) return;
  if (stage.bytes < nbytes) {
    stage.create(&ctx, nbytes, 0u, /*host_visible=*/true);
  }
  std::memcpy(stage.mapped, src, nbytes);
  begin_cmd(ctx);
  VkBufferCopy cp{0u, static_cast<VkDeviceSize>(dst_off), static_cast<VkDeviceSize>(nbytes)};
  ctx.cmd_copy(ctx.cmd_buf, stage.buf, dev.buf, 1u, &cp);
  submit_and_wait(ctx);
}

inline void download_via_staging(vk::VkCtx &ctx, vk::VkBuf &dev, vk::VkBuf &stage,
                                 void *dst, size_t nbytes, size_t src_off = 0) {
  if (nbytes == 0) return;
  if (stage.bytes < nbytes) {
    stage.create(&ctx, nbytes, 0u, /*host_visible=*/true);
  }
  begin_cmd(ctx);
  VkBufferCopy cp{static_cast<VkDeviceSize>(src_off), 0u, static_cast<VkDeviceSize>(nbytes)};
  ctx.cmd_copy(ctx.cmd_buf, dev.buf, stage.buf, 1u, &cp);
  submit_and_wait(ctx);
  std::memcpy(dst, stage.mapped, nbytes);
}

inline float sigmoid_f(float x) {
  return (x >= 0.0f) ? (1.0f / (1.0f + std::exp(-x))) : (std::exp(x) / (1.0f + std::exp(x)));
}

inline void host_ln_fwd(const float *x, const float *gamma, const float *beta,
                        float *y, float *xn_out, float *is_out, int D, float eps = 1e-5f) {
  double sum = 0.0;
  for (int d = 0; d < D; ++d) sum += x[d];
  const float mean = static_cast<float>(sum / static_cast<double>(D));
  double vs = 0.0;
  for (int d = 0; d < D; ++d) {
    const double df = static_cast<double>(x[d]) - mean;
    vs += df * df;
  }
  const float is = 1.0f / std::sqrt(static_cast<float>(vs / static_cast<double>(D)) + eps);
  if (is_out) *is_out = is;
  for (int d = 0; d < D; ++d) {
    const float xn = (x[d] - mean) * is;
    if (xn_out) xn_out[d] = xn;
    y[d] = (gamma && beta) ? (xn * gamma[d] + beta[d]) : xn;
  }
}

inline void host_ln_bwd_acc(const float *dy, const float *xn, float is,
                            float *dx_out, int D) {
  double sg = 0.0, sgxn = 0.0;
  for (int d = 0; d < D; ++d) {
    sg += dy[d];
    sgxn += static_cast<double>(dy[d]) * xn[d];
  }
  const float inv_d = 1.0f / static_cast<float>(D);
  for (int d = 0; d < D; ++d) {
    dx_out[d] += is * (dy[d] - inv_d * (static_cast<float>(sg) + xn[d] * static_cast<float>(sgxn)));
  }
}

}  // namespace vk_detail

// ---------------------------------------------------------------------------
// 1. IR ops verification on Vulkan (`verify_ir_ops("vulkan")`)
// ---------------------------------------------------------------------------

inline IrOpsVerifyResult verify_ir_ops_vulkan(int ordinal = -1) {
  vk::VkCtx ctx;
  ctx.init(ordinal);

  vk::VkPipe pipe;
  pipe.create(&ctx, vk_spv::k_ir_ops_test_words, vk_spv::k_ir_ops_test_nwords, 5u, 20u);

  const uint32_t M = 8, K = 32, N = 16;
  std::mt19937 rng(2026);
  std::normal_distribution<float> n01(0.0f, 0.75f);
  std::vector<float> h_a(M * K), h_b(M * K), h_matb(K * N), h_g(K), h_bt(K);
  for (float &v : h_a) v = n01(rng);
  for (float &v : h_b) v = n01(rng);
  for (float &v : h_matb) v = n01(rng);
  for (float &v : h_g) v = 1.0f + 0.1f * n01(rng);
  for (float &v : h_bt) v = 0.1f * n01(rng);

  vk::VkBuf ba, bb, bmb, bout, bg, bbt;
  ba.create(&ctx, h_a.size() * sizeof(float), 0u, true);
  bb.create(&ctx, h_b.size() * sizeof(float), 0u, true);
  bmb.create(&ctx, h_matb.size() * sizeof(float), 0u, true);
  bout.create(&ctx, std::max(M * K, M * N) * sizeof(float), 0u, true);
  bg.create(&ctx, h_g.size() * sizeof(float), 0u, true);
  bbt.create(&ctx, h_bt.size() * sizeof(float), 0u, true);

  std::memcpy(ba.mapped, h_a.data(), h_a.size() * sizeof(float));
  std::memcpy(bb.mapped, h_b.data(), h_b.size() * sizeof(float));
  std::memcpy(bmb.mapped, h_matb.data(), h_matb.size() * sizeof(float));
  std::memcpy(bg.mapped, h_g.data(), h_g.size() * sizeof(float));
  std::memcpy(bbt.mapped, h_bt.data(), h_bt.size() * sizeof(float));

  VkDescriptorSet ds_elem = pipe.alloc_and_bind({&ba, &bb, &bout, &bg, &bbt});
  VkDescriptorSet ds_mm   = pipe.alloc_and_bind({&ba, &bmb, &bout, &bg, &bbt});

  struct PC { uint32_t mode, M, K, N; float eps; } pc{0u, M, K, N, 1e-5f};
  auto run_mode = [&](uint32_t m, uint32_t wgx, VkDescriptorSet ds) {
    pc.mode = m;
    vk_detail::begin_cmd(ctx);
    ctx.cmd_bind_pipe(ctx.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipe);
    ctx.cmd_bind_dsets(ctx.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0u, 1u, &ds, 0u, nullptr);
    ctx.cmd_push(ctx.cmd_buf, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    ctx.cmd_dispatch(ctx.cmd_buf, wgx, 1u, 1u);
    vk_detail::submit_and_wait(ctx);
  };

  IrOpsVerifyResult res;
  const uint32_t n_elem = M * K;
  const uint32_t wgx_e = (n_elem + 63u) / 64u;
  const float *outp = static_cast<const float *>(bout.mapped);

  run_mode(0u, wgx_e, ds_elem);
  for (uint32_t i = 0; i < n_elem; ++i) res.max_add_err = std::max(res.max_add_err, std::abs(outp[i] - (h_a[i] + h_b[i])));

  run_mode(1u, wgx_e, ds_elem);
  for (uint32_t i = 0; i < n_elem; ++i) res.max_mul_err = std::max(res.max_mul_err, std::abs(outp[i] - (h_a[i] * h_b[i])));

  run_mode(2u, wgx_e, ds_elem);
  for (uint32_t i = 0; i < n_elem; ++i) res.max_tanh_err = std::max(res.max_tanh_err, std::abs(outp[i] - std::tanh(h_a[i])));

  run_mode(3u, wgx_e, ds_elem);
  for (uint32_t i = 0; i < n_elem; ++i) {
    const float ref = h_a[i] / (1.0f + std::exp(-h_a[i]));
    res.max_silu_err = std::max(res.max_silu_err, std::abs(outp[i] - ref));
  }

  run_mode(4u, M, ds_elem);
  std::vector<float> ref_ln(K);
  for (uint32_t r = 0; r < M; ++r) {
    vk_detail::host_ln_fwd(h_a.data() + r * K, h_g.data(), h_bt.data(), ref_ln.data(), nullptr, nullptr, static_cast<int>(K), 1e-5f);
    for (uint32_t k = 0; k < K; ++k) res.max_ln_err = std::max(res.max_ln_err, std::abs(outp[r * K + k] - ref_ln[k]));
  }

  run_mode(5u, (M * N + 63u) / 64u, ds_mm);
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (uint32_t k = 0; k < K; ++k) acc += h_a[m * K + k] * h_matb[k * N + n];
      res.max_matmul_err = std::max(res.max_matmul_err, std::abs(outp[m * N + n] - acc));
    }
  }
  return res;
}

// ---------------------------------------------------------------------------
// 2. Standalone CT-MHSA Scan Benchmark on Vulkan (`benchmark_scan_vulkan`)
// ---------------------------------------------------------------------------
inline void benchmark_scan_vulkan(
    int K, int B, int N, int H, int dk, int dv,
    int act_kind, bool delta_rule, bool norm_kq,
    const float *k_in, const float *q_in, const float *v_in,
    const float *A_hdk, const float *lam_n, const float *leak_n,
    const float *M0, const float *do_all, const float *ds_all,
    float *o_out, float *s_out, float *M_last,
    float *dk_in, float *dq_in, float *dv_in, float *dM0,
    double *out_fwd_ms, double *out_bwd_ms,
    int warmup, int iters, int ordinal = -1) {
  if (dk > 64 || dv > 64) {
    throw std::invalid_argument("benchmark_scan_vulkan: dk and dv must be <= 64");
  }
  vk::VkCtx ctx;
  ctx.init(ordinal);

  const uint32_t total_bnh = static_cast<uint32_t>(B * N * H);
  const uint32_t mat_sz = static_cast<uint32_t>(dk * dv);
  const size_t qk_n = static_cast<size_t>(K) * total_bnh * dk;
  const size_t v_n = static_cast<size_t>(K) * total_bnh * dv;
  const size_t m_n = static_cast<size_t>(total_bnh) * mat_sz;
  const size_t s_n = static_cast<size_t>(K) * total_bnh;

  // Cortical work layout matching cort_u[0..31]
  std::vector<uint32_t> cu(36, 0u);
  size_t cur = 0;
  auto alloc_cw = [&](uint32_t idx, size_t cnt) {
    cu[idx] = static_cast<uint32_t>(cur);
    cur += cnt;
  };
  alloc_cw(11, qk_n);         // qr
  alloc_cw(12, qk_n);         // kr
  alloc_cw(13, qk_n);         // qa
  alloc_cw(14, qk_n);         // ka
  alloc_cw(15, qk_n);         // qn
  alloc_cw(16, qk_n);         // kn
  alloc_cw(17, qk_n);         // Aq
  alloc_cw(18, v_n);          // v
  alloc_cw(19, v_n);          // err
  alloc_cw(20, v_n);          // o
  alloc_cw(21, s_n * 2u);     // ik_iq
  alloc_cw(24, v_n);          // do
  alloc_cw(27, qk_n);         // dAq
  alloc_cw(28, qk_n);         // dkn
  alloc_cw(29, qk_n);         // dqr
  alloc_cw(30, qk_n);         // dkr
  alloc_cw(31, v_n);          // dvr

  // Transpose M0[bnh, dv, dk] -> M0_kv[bnh, dk, dv] on host
  std::vector<float> m0_kv(m_n);
  for (uint32_t bnh = 0; bnh < total_bnh; ++bnh) {
    const float *src = M0 + static_cast<size_t>(bnh) * mat_sz;
    float *dst = m0_kv.data() + static_cast<size_t>(bnh) * mat_sz;
    for (int vi = 0; vi < dv; ++vi)
      for (int ki = 0; ki < dk; ++ki)
        dst[static_cast<size_t>(ki) * dv + vi] = src[static_cast<size_t>(vi) * dk + ki];
  }

  vk::VkBuf stage, b_cu, b_ah, b_cw, b_mcur, b_mck, b_mfix, b_ll, b_sout, b_dm, b_dss, b_dummy;
  b_cu.create(&ctx, cu.size() * sizeof(uint32_t), 0u, false);
  b_ah.create(&ctx, static_cast<size_t>(H) * dk * dk * sizeof(float), 0u, false);
  b_cw.create(&ctx, cur * sizeof(float), 0u, false);
  b_mcur.create(&ctx, m_n * sizeof(float), 0u, false);
  b_mck.create(&ctx, 64u, 0u, false);
  b_mfix.create(&ctx, static_cast<size_t>(K + 1) * m_n * sizeof(float), 0u, false);
  b_ll.create(&ctx, static_cast<size_t>(2 * N) * sizeof(float), 0u, false);
  b_sout.create(&ctx, s_n * sizeof(float), 0u, false);
  b_dm.create(&ctx, m_n * sizeof(float), 0u, false);
  b_dss.create(&ctx, s_n * 2u * sizeof(float), 0u, false);
  b_dummy.create(&ctx, 64u, 0u, false);

  vk_detail::upload_via_staging(ctx, stage, b_cu, cu.data(), cu.size() * sizeof(uint32_t));
  vk_detail::upload_via_staging(ctx, stage, b_ah, A_hdk, static_cast<size_t>(H) * dk * dk * sizeof(float));
  {
    std::vector<float> ll(static_cast<size_t>(2 * N));
    std::copy_n(lam_n, N, ll.data());
    std::copy_n(leak_n, N, ll.data() + N);
    vk_detail::upload_via_staging(ctx, stage, b_ll, ll.data(), ll.size() * sizeof(float));
  }
  vk_detail::upload_via_staging(ctx, stage, b_cw, q_in, qk_n * sizeof(float), cu[11] * sizeof(float));
  vk_detail::upload_via_staging(ctx, stage, b_cw, k_in, qk_n * sizeof(float), cu[12] * sizeof(float));
  vk_detail::upload_via_staging(ctx, stage, b_cw, v_in, v_n * sizeof(float), cu[18] * sizeof(float));
  vk_detail::upload_via_staging(ctx, stage, b_cw, do_all, v_n * sizeof(float), cu[24] * sizeof(float));
  vk_detail::upload_via_staging(ctx, stage, b_mfix, m0_kv.data(), m_n * sizeof(float), 0u);

  vk::VkPipe p_p1, p_mu, p_mb, p_qb;
  p_p1.create(&ctx, vk_spv::k_cort_step_part1_words, vk_spv::k_cort_step_part1_nwords, 7u, 52u);
  p_mu.create(&ctx, vk_spv::k_cort_m_update_words, vk_spv::k_cort_m_update_nwords, 7u, 40u);
  p_mb.create(&ctx, vk_spv::k_cort_bwd_m_step_words, vk_spv::k_cort_bwd_m_step_nwords, 6u, 32u);
  p_qb.create(&ctx, vk_spv::k_cort_bwd_qkv_couple_words, vk_spv::k_cort_bwd_qkv_couple_nwords, 9u, 48u);

  VkDescriptorSet ds_p1 = p_p1.alloc_and_bind({&b_dummy, &b_ah, &b_cu, &b_dummy, &b_dummy, &b_dummy, &b_cw});
  VkDescriptorSet ds_mu = p_mu.alloc_and_bind({&b_cu, &b_cw, &b_mcur, &b_mck, &b_mfix, &b_ll, &b_sout});
  VkDescriptorSet ds_mb = p_mb.alloc_and_bind({&b_cu, &b_cw, &b_mfix, &b_dm, &b_ll, &b_dss});
  VkDescriptorSet ds_qb = p_qb.alloc_and_bind({&b_dummy, &b_ah, &b_cu, &b_dummy, &b_dummy, &b_cw, &b_dummy, &b_dummy, &b_dummy});

  struct P1PC {
    uint32_t mode, flags, B, N, H, dk, dv, D, max_lag, gstep, ks, nnz;
    float input_sat;
  } p1_pc{
      1u,
      (norm_kq ? 2u : 0u) | (static_cast<uint32_t>(act_kind & 7) << 5u),
      static_cast<uint32_t>(B), static_cast<uint32_t>(N), static_cast<uint32_t>(H),
      static_cast<uint32_t>(dk), static_cast<uint32_t>(dv), 1u, 1u,
      static_cast<uint32_t>(K), 0u, 0u, 0.0f};

  struct MUPC {
    uint32_t mode, B, N, H, dk, dv, ks_or_K, ckpt_idx, flags, s_base;
  } mu_pc{
      2u,
      static_cast<uint32_t>(B), static_cast<uint32_t>(N), static_cast<uint32_t>(H),
      static_cast<uint32_t>(dk), static_cast<uint32_t>(dv), static_cast<uint32_t>(K),
      0u, (delta_rule ? 1u : 0u) | 2u | 4u, 0u};

  struct MBPC {
    uint32_t mode, B, N, H, dk, dv, ks_or_K, flags;
  } mb_pc{
      1u,
      static_cast<uint32_t>(B), static_cast<uint32_t>(N), static_cast<uint32_t>(H),
      static_cast<uint32_t>(dk), static_cast<uint32_t>(dv), static_cast<uint32_t>(K),
      (delta_rule ? 1u : 0u) | (ds_all ? 2u : 0u)};

  struct QBPC {
    uint32_t mode, flags, B, N, H, dk, dv, D, max_lag, gstep, ks, nnz;
  } qb_pc{
      1u,
      (norm_kq ? 2u : 0u) | (static_cast<uint32_t>(act_kind & 7) << 5u),
      static_cast<uint32_t>(B), static_cast<uint32_t>(N), static_cast<uint32_t>(H),
      static_cast<uint32_t>(dk), static_cast<uint32_t>(dv), 1u, 1u,
      static_cast<uint32_t>(K), 0u, 0u};

  if (ds_all) {
    vk_detail::upload_via_staging(ctx, stage, b_dss, ds_all, s_n * sizeof(float), 0u);
  }

  const uint32_t kbn = static_cast<uint32_t>(K * B * N);
  auto run_once = [&](double &fms, double &bms) {
    const auto t0 = std::chrono::steady_clock::now();
    vk_detail::begin_cmd(ctx);
    ctx.cmd_bind_pipe(ctx.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_p1.pipe);
    ctx.cmd_bind_dsets(ctx.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_p1.layout, 0u, 1u, &ds_p1, 0u, nullptr);
    ctx.cmd_push(ctx.cmd_buf, p_p1.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(p1_pc), &p1_pc);
    ctx.cmd_dispatch(ctx.cmd_buf, kbn, 1u, 1u);
    vk_detail::cmd_barrier_all(ctx, ctx.cmd_buf);

    ctx.cmd_bind_pipe(ctx.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_mu.pipe);
    ctx.cmd_bind_dsets(ctx.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_mu.layout, 0u, 1u, &ds_mu, 0u, nullptr);
    ctx.cmd_push(ctx.cmd_buf, p_mu.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(mu_pc), &mu_pc);
    ctx.cmd_dispatch(ctx.cmd_buf, total_bnh, 1u, 1u);
    if (ds_all) {
      vk_detail::cmd_barrier_all(ctx, ctx.cmd_buf);
      VkBufferCopy scp{0u, static_cast<VkDeviceSize>(s_n * sizeof(float)), static_cast<VkDeviceSize>(s_n * sizeof(float))};
      ctx.cmd_copy(ctx.cmd_buf, b_sout.buf, b_dss.buf, 1u, &scp);
    }
    vk_detail::submit_and_wait(ctx);
    const auto t1 = std::chrono::steady_clock::now();

    vk_detail::begin_cmd(ctx);
    ctx.cmd_bind_pipe(ctx.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_mb.pipe);
    ctx.cmd_bind_dsets(ctx.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_mb.layout, 0u, 1u, &ds_mb, 0u, nullptr);
    ctx.cmd_push(ctx.cmd_buf, p_mb.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(mb_pc), &mb_pc);
    ctx.cmd_dispatch(ctx.cmd_buf, total_bnh, 1u, 1u);
    vk_detail::cmd_barrier_all(ctx, ctx.cmd_buf);

    ctx.cmd_bind_pipe(ctx.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_qb.pipe);
    ctx.cmd_bind_dsets(ctx.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_qb.layout, 0u, 1u, &ds_qb, 0u, nullptr);
    ctx.cmd_push(ctx.cmd_buf, p_qb.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(qb_pc), &qb_pc);
    ctx.cmd_dispatch(ctx.cmd_buf, kbn, 1u, 1u);
    vk_detail::submit_and_wait(ctx);
    const auto t2 = std::chrono::steady_clock::now();

    fms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    bms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  };

  double dummy1, dummy2;
  for (int i = 0; i < warmup; ++i) run_once(dummy1, dummy2);
  double sf = 0.0, sb = 0.0;
  for (int i = 0; i < iters; ++i) {
    double f = 0.0, b = 0.0;
    run_once(f, b);
    sf += f;
    sb += b;
  }
  *out_fwd_ms = sf / std::max(1, iters);
  *out_bwd_ms = sb / std::max(1, iters);

  vk_detail::download_via_staging(ctx, b_cw, stage, o_out, v_n * sizeof(float), cu[20] * sizeof(float));
  vk_detail::download_via_staging(ctx, b_sout, stage, s_out, s_n * sizeof(float), 0u);
  vk_detail::download_via_staging(ctx, b_cw, stage, dq_in, qk_n * sizeof(float), cu[29] * sizeof(float));
  vk_detail::download_via_staging(ctx, b_cw, stage, dk_in, qk_n * sizeof(float), cu[30] * sizeof(float));
  vk_detail::download_via_staging(ctx, b_cw, stage, dv_in, v_n * sizeof(float), cu[31] * sizeof(float));

  std::vector<float> m_tmp(m_n);
  vk_detail::download_via_staging(ctx, b_mfix, stage, m_tmp.data(), m_n * sizeof(float),
                                  static_cast<size_t>(K) * m_n * sizeof(float));
  for (uint32_t bnh = 0; bnh < total_bnh; ++bnh) {
    const float *src = m_tmp.data() + static_cast<size_t>(bnh) * mat_sz;
    float *dst = M_last + static_cast<size_t>(bnh) * mat_sz;
    for (int ki = 0; ki < dk; ++ki)
      for (int vi = 0; vi < dv; ++vi)
        dst[static_cast<size_t>(vi) * dk + ki] = src[static_cast<size_t>(ki) * dv + vi];
  }

  vk_detail::download_via_staging(ctx, b_dm, stage, m_tmp.data(), m_n * sizeof(float), 0u);
  for (uint32_t bnh = 0; bnh < total_bnh; ++bnh) {
    const float *src = m_tmp.data() + static_cast<size_t>(bnh) * mat_sz;
    float *dst = dM0 + static_cast<size_t>(bnh) * mat_sz;
    for (int ki = 0; ki < dk; ++ki)
      for (int vi = 0; vi < dv; ++vi)
        dst[static_cast<size_t>(vi) * dk + ki] = src[static_cast<size_t>(ki) * dv + vi];
  }
}

// ---------------------------------------------------------------------------
// 3. Persistent Vulkan CompiledNetwork Session (`VulkanCtMhsaSession`)
// ---------------------------------------------------------------------------
class VulkanCtMhsaSession : public CtMhsaSessionBase {
 public:
  VulkanCtMhsaSession(const CtMhsaIrConfig &cfg,
                      const std::vector<float> &derived_data,
                      const std::vector<float> &csr_weights,
                      const std::vector<int32_t> &csr_indices,
                      const std::vector<int32_t> &csr_indptr,
                      const std::vector<int32_t> &csr_idelays,
                      int ordinal = -1)
      : cfg_(cfg) {
    if (cfg_.d_k > 64 || cfg_.d_v > 64 || cfg_.d_model > 128) {
      throw std::invalid_argument("VulkanCtMhsaSession: requires d_k <= 64, d_v <= 64, d_model <= 128");
    }
    ctx_.init(ordinal);
    dev_name_ = "Vulkan" + std::to_string(ctx_.dev_ordinal);
    dev_desc_ = ctx_.dev_name;
    primary_cpu_ = ctx_.is_software;

    unpack_and_upload(derived_data, csr_weights, csr_indices, csr_indptr, csr_idelays);
    reset(nullptr, nullptr, nullptr);
  }

  std::string backend_family() const override { return "vulkan"; }
  std::string device_name() const override { return dev_name_; }
  std::string device_desc() const override { return dev_desc_; }
  bool primary_is_cpu() const override { return primary_cpu_; }
  int last_fallback_nodes() const override { return 0; }
  const CtMhsaIrConfig &config() const override { return cfg_; }

  void reset(const std::vector<float> *custom_proj_weights = nullptr,
             const std::vector<float> *y_init = nullptr,
             const std::vector<float> *m_init = nullptr) override {
    const int B = cfg_.batch_size, N = cfg_.n_nodes, D = cfg_.d_model;
    const int H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, L = cfg_.horizon;
    const size_t nnz = csr_weights_.size();

    std::vector<float> pw(static_cast<size_t>(B) * nnz);
    if (custom_proj_weights && !custom_proj_weights->empty()) {
      const bool per_batch = (custom_proj_weights->size() == static_cast<size_t>(B) * nnz);
      if (!per_batch && custom_proj_weights->size() != nnz) {
        throw std::invalid_argument("VulkanCtMhsaSession::reset: custom_proj_weights size mismatch");
      }
      for (int b = 0; b < B; ++b) {
        const float *src = per_batch ? (custom_proj_weights->data() + static_cast<size_t>(b) * nnz) : custom_proj_weights->data();
        for (size_t k = 0; k < nnz; ++k) pw[static_cast<size_t>(b) * nnz + k] = src[k] * cfg_.proj_scale;
      }
    } else {
      for (int b = 0; b < B; ++b) {
        for (size_t k = 0; k < nnz; ++k) pw[static_cast<size_t>(b) * nnz + k] = csr_weights_[k] * cfg_.proj_scale;
      }
    }
    vk_detail::upload_via_staging(ctx_, b_stage_, b_csrw_, pw.data(), pw.size() * sizeof(float));

    std::vector<float> y0(static_cast<size_t>(B) * N * D, 0.0f);
    if (y_init && !y_init->empty()) {
      if (y_init->size() == static_cast<size_t>(N) * D) {
        for (int b = 0; b < B; ++b) std::copy_n(y_init->data(), N * D, y0.data() + static_cast<size_t>(b) * N * D);
      } else if (y_init->size() == y0.size()) {
        std::copy(y_init->begin(), y_init->end(), y0.data());
      } else {
        throw std::invalid_argument("VulkanCtMhsaSession::reset: y_init size mismatch");
      }
    }
    std::vector<float> hist(static_cast<size_t>(L) * B * N * D, 0.0f);
    for (int l = 0; l < L; ++l) {
      std::copy_n(y0.data(), y0.size(), hist.data() + static_cast<size_t>(l) * B * N * D);
    }
    vk_detail::upload_via_staging(ctx_, b_stage_, b_ytl_, hist.data(), hist.size() * sizeof(float));
    ring_pos_ = 0;

    std::vector<float> m_kv(static_cast<size_t>(B) * N * H * dk * dv, 0.0f);
    if (m_init && !m_init->empty()) {
      auto copy_tr = [&](const float *src, float *dst_nh) {
        for (int nh = 0; nh < N * H; ++nh) {
          for (int vi = 0; vi < dv; ++vi)
            for (int ki = 0; ki < dk; ++ki)
              dst_nh[static_cast<size_t>(nh) * dk * dv + ki * dv + vi] =
                  src[static_cast<size_t>(nh) * dv * dk + vi * dk + ki];
        }
      };
      if (m_init->size() == static_cast<size_t>(N) * H * dv * dk) {
        for (int b = 0; b < B; ++b) copy_tr(m_init->data(), m_kv.data() + static_cast<size_t>(b) * N * H * dk * dv);
      } else if (m_init->size() == m_kv.size()) {
        for (int b = 0; b < B; ++b)
          copy_tr(m_init->data() + static_cast<size_t>(b) * N * H * dv * dk,
                  m_kv.data() + static_cast<size_t>(b) * N * H * dk * dv);
      } else {
        throw std::invalid_argument("VulkanCtMhsaSession::reset: m_init size mismatch");
      }
    }
    vk_detail::upload_via_staging(ctx_, b_stage_, b_mcur_, m_kv.data(), m_kv.size() * sizeof(float));
  }

  void step(int n_steps, const float *drive_bnd,
            std::vector<float> &y_out_bnd, std::vector<float> &s_out_bnh) override {
    if (n_steps < 1) throw std::invalid_argument("VulkanCtMhsaSession::step: n_steps >= 1");
    const int B = cfg_.batch_size, N = cfg_.n_nodes, D = cfg_.d_model;
    const int H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, L = cfg_.horizon;
    const uint32_t bn = static_cast<uint32_t>(B * N);
    const uint32_t bnh = static_cast<uint32_t>(B * N * H);

    if (drive_bnd) {
      vk_detail::upload_via_staging(ctx_, b_stage_, b_core_in_, drive_bnd,
                                    static_cast<size_t>(B) * N * D * sizeof(float));
    }

    const uint32_t f_p1 = (cfg_.per_region_weights ? 1u : 0u) |
                          (cfg_.norm_kq ? 2u : 0u) | 4u | 8u |
                          (static_cast<uint32_t>(cfg_.act_kind & 7) << 5u);
    const uint32_t f_mu = (cfg_.delta_rule ? 1u : 0u) | 4u;
    const uint32_t f_wy = (cfg_.per_region_weights ? 1u : 0u) |
                          (cfg_.use_block_residual ? 2u : 0u) |
                          (cfg_.use_ln ? 4u : 0u) | 8u;

    vk_detail::begin_cmd(ctx_);
    if (!drive_bnd) {
      ctx_.cmd_fill(ctx_.cmd_buf, b_core_in_.buf, 0u, b_core_in_.bytes, 0u);
      vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);
    }

    int last_slot = ring_pos_;
    for (int st = 0; st < n_steps; ++st) {
      struct P1PC {
        uint32_t mode, flags, B, N, H, dk, dv, D, max_lag, gstep, ks, nnz;
        float input_sat;
      } p1_pc{0u, f_p1,
              static_cast<uint32_t>(B), static_cast<uint32_t>(N), static_cast<uint32_t>(H),
              static_cast<uint32_t>(dk), static_cast<uint32_t>(dv), static_cast<uint32_t>(D),
              static_cast<uint32_t>(L), static_cast<uint32_t>(ring_pos_), 0u, nnz_, cfg_.input_sat};
      ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_p1_.pipe);
      ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_p1_.layout, 0u, 1u, &ds_p1_, 0u, nullptr);
      ctx_.cmd_push(ctx_.cmd_buf, p_p1_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(p1_pc), &p1_pc);
      ctx_.cmd_dispatch(ctx_.cmd_buf, bn, 1u, 1u);
      vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

      struct MUPC {
        uint32_t mode, B, N, H, dk, dv, ks_or_K, ckpt_idx, flags, s_base;
      } mu_pc{0u,
              static_cast<uint32_t>(B), static_cast<uint32_t>(N), static_cast<uint32_t>(H),
              static_cast<uint32_t>(dk), static_cast<uint32_t>(dv), 0u, 0u,
              (st == n_steps - 1) ? f_mu : (cfg_.delta_rule ? 1u : 0u), 0u};
      ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_mu_.pipe);
      ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_mu_.layout, 0u, 1u, &ds_mu_, 0u, nullptr);
      ctx_.cmd_push(ctx_.cmd_buf, p_mu_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(mu_pc), &mu_pc);
      ctx_.cmd_dispatch(ctx_.cmd_buf, bnh, 1u, 1u);
      vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

      struct WYPC {
        uint32_t flags, B, N, H, dv, D, max_lag, write_slot, ks;
      } wy_pc{f_wy,
              static_cast<uint32_t>(B), static_cast<uint32_t>(N), static_cast<uint32_t>(H),
              static_cast<uint32_t>(dv), static_cast<uint32_t>(D),
              static_cast<uint32_t>(L), static_cast<uint32_t>(ring_pos_), 0u};
      ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_wy_.pipe);
      ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_wy_.layout, 0u, 1u, &ds_wy_, 0u, nullptr);
      ctx_.cmd_push(ctx_.cmd_buf, p_wy_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(wy_pc), &wy_pc);
      ctx_.cmd_dispatch(ctx_.cmd_buf, bn, 1u, 1u);
      vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

      last_slot = ring_pos_;
      ring_pos_ = (ring_pos_ + 1) % L;
    }

    const size_t y_bytes = static_cast<size_t>(B) * N * D * sizeof(float);
    const size_t s_bytes = static_cast<size_t>(B) * N * H * sizeof(float);
    if (b_stage_.bytes < y_bytes + s_bytes) {
      b_stage_.create(&ctx_, y_bytes + s_bytes, 0u, true);
    }
    VkBufferCopy cp_y{static_cast<VkDeviceSize>(last_slot) * y_bytes, 0u, static_cast<VkDeviceSize>(y_bytes)};
    VkBufferCopy cp_s{0u, static_cast<VkDeviceSize>(y_bytes), static_cast<VkDeviceSize>(s_bytes)};
    ctx_.cmd_copy(ctx_.cmd_buf, b_ytl_.buf, b_stage_.buf, 1u, &cp_y);
    ctx_.cmd_copy(ctx_.cmd_buf, b_sout_.buf, b_stage_.buf, 1u, &cp_s);
    vk_detail::submit_and_wait(ctx_);

    y_out_bnd.resize(static_cast<size_t>(B) * N * D);
    s_out_bnh.resize(static_cast<size_t>(B) * N * H);
    std::memcpy(y_out_bnd.data(), b_stage_.mapped, y_bytes);
    std::memcpy(s_out_bnh.data(), static_cast<const uint8_t *>(b_stage_.mapped) + y_bytes, s_bytes);
  }

 private:
  void unpack_and_upload(const std::vector<float> &derived,
                         const std::vector<float> &csr_weights,
                         const std::vector<int32_t> &csr_indices,
                         const std::vector<int32_t> &csr_indptr,
                         const std::vector<int32_t> &csr_idelays) {
    const int N = cfg_.n_nodes, H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, D = cfg_.d_model;
    const int B = cfg_.batch_size, L = cfg_.horizon;
    const bool per_reg = derived.size() > 0 && derived[0] >= 0.5f;
    cfg_.per_region_weights = per_reg;
    const int nw = per_reg ? N : 1;
    const size_t n_q = static_cast<size_t>(nw) * H * D * dk;
    const size_t n_v = static_cast<size_t>(nw) * H * D * dv;
    const size_t n_y = static_cast<size_t>(nw) * H * dv * D;
    const size_t n_A = static_cast<size_t>(H) * dk * dk;
    if (derived.size() < 1u + 2u * n_q + n_v + n_y + n_A + 4u * D) {
      throw std::invalid_argument("VulkanCtMhsaSession: derived_data too small");
    }
    const float *p = derived.data() + 1;
    std::vector<float> h_params(2u * n_q + n_v + n_y + 2u * D);
    std::copy_n(p, n_q, h_params.data());                                           // W_Q
    std::copy_n(p + n_q, n_q, h_params.data() + n_q);                               // W_K
    std::copy_n(p + 2u * n_q, n_v, h_params.data() + 2u * n_q);                     // W_V
    std::copy_n(p + 2u * n_q + n_v, n_y, h_params.data() + 2u * n_q + n_v);         // W_Y
    const float *p_ah = p + 2u * n_q + n_v + n_y;
    const float *p_ln = p_ah + n_A;
    std::copy_n(p_ln, 2u * D, h_params.data() + 2u * n_q + n_v + n_y);

    csr_weights_ = csr_weights;
    nnz_ = static_cast<uint32_t>(csr_weights_.size());

    const uint32_t bn = static_cast<uint32_t>(B * N);
    const uint32_t bnh = static_cast<uint32_t>(B * N * H);
    std::vector<uint32_t> cu(36u + static_cast<size_t>(N + 1) + 2u * nnz_, 0u);
    cu[0] = 0u;
    cu[1] = static_cast<uint32_t>(n_q);
    cu[2] = static_cast<uint32_t>(2u * n_q);
    cu[3] = static_cast<uint32_t>(2u * n_q + n_v);
    cu[4] = static_cast<uint32_t>(2u * n_q + n_v + n_y);
    cu[5] = static_cast<uint32_t>(2u * n_q + n_v + n_y + D);
    cu[10] = 0u;                                                        // x_in [1, B, N, D]
    cu[16] = cu[10] + bn * D;                                           // kn [1, B, N, H, dk]
    cu[17] = cu[16] + bnh * dk;                                         // Aq
    cu[18] = cu[17] + bnh * dk;                                         // v
    cu[20] = cu[18] + bnh * dv;                                         // o
    const uint32_t cw_floats = cu[20] + bnh * dv;
    cu[32] = 36u;
    for (int i = 0; i <= N; ++i) cu[36u + i] = static_cast<uint32_t>(csr_indptr[i]);
    for (size_t k = 0; k < nnz_; ++k) {
      cu[36u + N + 1u + k] = static_cast<uint32_t>(csr_indices[k]);
      cu[36u + N + 1u + nnz_ + k] = static_cast<uint32_t>(csr_idelays[k] + 1);
    }

    b_params_.create(&ctx_, h_params.size() * sizeof(float), 0u, false);
    b_ah_.create(&ctx_, n_A * sizeof(float), 0u, false);
    b_cu_.create(&ctx_, cu.size() * sizeof(uint32_t), 0u, false);
    b_csrw_.create(&ctx_, std::max<size_t>(16u, static_cast<size_t>(B) * nnz_) * sizeof(float), 0u, false);
    b_core_in_.create(&ctx_, static_cast<size_t>(bn) * D * sizeof(float), 0u, false);
    b_ytl_.create(&ctx_, static_cast<size_t>(L) * bn * D * sizeof(float), 0u, false);
    b_cw_.create(&ctx_, cw_floats * sizeof(float), 0u, false);
    b_mcur_.create(&ctx_, static_cast<size_t>(bnh) * dk * dv * sizeof(float), 0u, false);
    b_mck_.create(&ctx_, 64u, 0u, false);
    b_mfix_.create(&ctx_, 64u, 0u, false);
    b_ll_.create(&ctx_, static_cast<size_t>(2 * N) * sizeof(float), 0u, false);
    b_sout_.create(&ctx_, static_cast<size_t>(bnh) * sizeof(float), 0u, false);

    vk_detail::upload_via_staging(ctx_, b_stage_, b_params_, h_params.data(), h_params.size() * sizeof(float));
    vk_detail::upload_via_staging(ctx_, b_stage_, b_ah_, p_ah, n_A * sizeof(float));
    vk_detail::upload_via_staging(ctx_, b_stage_, b_cu_, cu.data(), cu.size() * sizeof(uint32_t));
    {
      std::vector<float> ll(static_cast<size_t>(2 * N));
      for (int i = 0; i < N; ++i) {
        ll[i] = cfg_.lam[i];
        ll[N + i] = cfg_.leak[i];
      }
      vk_detail::upload_via_staging(ctx_, b_stage_, b_ll_, ll.data(), ll.size() * sizeof(float));
    }

    p_p1_.create(&ctx_, vk_spv::k_cort_step_part1_words, vk_spv::k_cort_step_part1_nwords, 7u, 52u);
    p_mu_.create(&ctx_, vk_spv::k_cort_m_update_words, vk_spv::k_cort_m_update_nwords, 7u, 40u);
    p_wy_.create(&ctx_, vk_spv::k_cort_wy_ln_words, vk_spv::k_cort_wy_ln_nwords, 4u, 36u);

    ds_p1_ = p_p1_.alloc_and_bind({&b_params_, &b_ah_, &b_cu_, &b_csrw_, &b_core_in_, &b_ytl_, &b_cw_});
    ds_mu_ = p_mu_.alloc_and_bind({&b_cu_, &b_cw_, &b_mcur_, &b_mck_, &b_mfix_, &b_ll_, &b_sout_});
    ds_wy_ = p_wy_.alloc_and_bind({&b_params_, &b_cu_, &b_cw_, &b_ytl_});
  }

  CtMhsaIrConfig cfg_;
  vk::VkCtx ctx_;
  std::string dev_name_, dev_desc_;
  bool primary_cpu_ = false;
  std::vector<float> csr_weights_;
  uint32_t nnz_ = 0u;
  int ring_pos_ = 0;

  vk::VkBuf b_stage_, b_params_, b_ah_, b_cu_, b_csrw_, b_core_in_, b_ytl_, b_cw_, b_mcur_, b_mck_, b_mfix_, b_ll_, b_sout_;
  vk::VkPipe p_p1_, p_mu_, p_wy_;
  VkDescriptorSet ds_p1_{nullptr}, ds_mu_{nullptr}, ds_wy_{nullptr};
};

// ---------------------------------------------------------------------------
// 4. Full Two-Stage Zero-JAX Visual Search Trainer on Vulkan (`vulkan`)
// ---------------------------------------------------------------------------
class VulkanVisualSearchTrainer : public VisualSearchBackendBase {
 public:
  VulkanVisualSearchTrainer(const VisualSearchConfig &cfg,
                            const float *c_anat_nn,
                            const int32_t *lags_nn,
                            const float *A_hdk,
                            const float *lam_n,
                            const float *leak_n,
                            int ordinal = -1)
      : cfg_(cfg), family_("vulkan") {
    if (cfg_.d_k > 64 || cfg_.d_v > 64 || cfg_.d_model > 128) {
      throw std::invalid_argument("VulkanVisualSearchTrainer: requires d_k <= 64, d_v <= 64, d_model <= 128");
    }
    ctx_.init(ordinal);
    dev_name_ = "Vulkan" + std::to_string(ctx_.dev_ordinal);

    layout_.build(cfg_);
    graph_.build(cfg_, c_anat_nn, lags_nn);
    h_params_.assign(layout_.total_param_floats, 0.0f);

    init_static_offsets();
    init_gpu_static_buffers(A_hdk, lam_n, leak_n);
    create_pipelines_and_dsets();
  }

  const std::string &backend_family() const override { return family_; }
  const std::string &device_name() const override { return dev_name_; }
  const std::string &raw_device_description() const { return ctx_.dev_name; }
  bool is_software_device() const { return ctx_.is_software; }

  void zero_moments() override {
    if (b_madam_.buf) {
      vk_detail::begin_cmd(ctx_);
      ctx_.cmd_fill(ctx_.cmd_buf, b_madam_.buf, 0u, b_madam_.bytes, 0u);
      ctx_.cmd_fill(ctx_.cmd_buf, b_vadam_.buf, 0u, b_vadam_.bytes, 0u);
      vk_detail::submit_and_wait(ctx_);
    }
  }

  void set_params(const std::map<std::string, std::vector<float>> &pdict) override {
    for (const auto &s : layout_.slots) {
      auto it = pdict.find(s.name);
      if (it == pdict.end()) continue;
      if (it->second.size() != s.nelem) {
        throw std::invalid_argument("VulkanVisualSearchTrainer::set_params mismatch for " + s.name);
      }
      std::copy_n(it->second.data(), s.nelem, h_params_.data() + s.offset);
    }
    vk_detail::upload_via_staging(ctx_, b_stage_, b_params_, h_params_.data(),
                                  h_params_.size() * sizeof(float));
  }

  std::map<std::string, std::vector<float>> get_params() const override {
    std::vector<float> tmp(layout_.total_param_floats);
    vk_detail::download_via_staging(const_cast<vk::VkCtx &>(ctx_),
                                    const_cast<vk::VkBuf &>(b_params_),
                                    const_cast<vk::VkBuf &>(b_stage_),
                                    tmp.data(), tmp.size() * sizeof(float));
    std::map<std::string, std::vector<float>> out;
    for (const auto &s : layout_.slots) {
      std::vector<float> v(s.nelem);
      std::copy_n(tmp.data() + s.offset, s.nelem, v.data());
      out[s.name] = std::move(v);
    }
    return out;
  }

  std::pair<std::vector<float>, float> forward_passive(
      const float *images, int B, const int32_t *task_ids,
      const float *scanpaths, int n_fix, const float *eps_conn) override {
    const int n_sacc = n_fix - 1;
    const int F = n_fix + (cfg_.transient_precue ? 1 : 0);
    const int pc_off = cfg_.transient_precue ? 1 : 0;
    const int G = cfg_.periph_grid, GG = G * G;
    const int N = cfg_.n_regions, D = cfg_.d_model, K = cfg_.steps_per_token;
    const int max_lag = graph_.max_lag, NN = N * N;

    ensure_workspace(B, F, /*need_bwd=*/false);
    upload_eps_conn(B, NN, eps_conn);

    // Host preprocess all F fixations
    std::vector<float> vis_prev(static_cast<size_t>(B) * GG, 0.0f);
    std::vector<float> vis_now(static_cast<size_t>(B) * GG, 0.0f);
    for (int f = 0; f < F; ++f) {
      const int search_t = f - pc_off;
      const bool is_blank = (cfg_.transient_precue && f == 0);
      const float cue = is_blank ? 1.0f : (cfg_.transient_precue ? 0.0f : 1.0f);
      prepare_fixation_host_inputs(f, images, B, task_ids,
                                   is_blank ? nullptr : scanpaths, search_t, n_fix,
                                   cue, is_blank, vis_prev, vis_now);
    }
    upload_sensory_fixations(F, B);

    // Single forward command buffer for all F fixations
    const size_t y_bnd = static_cast<size_t>(B) * N * D;
    if (h_y_fin_stage_.bytes < static_cast<size_t>(F) * y_bnd * sizeof(float)) {
      h_y_fin_stage_.create(&ctx_, static_cast<size_t>(F) * y_bnd * sizeof(float), 0u, true);
    }
    vk_detail::begin_cmd(ctx_);
    dispatch_conn_fwd(B);
    ctx_.cmd_fill(ctx_.cmd_buf, b_mcur_.buf, 0u, b_mcur_.bytes, 0u);
    ctx_.cmd_fill(ctx_.cmd_buf, b_ytl_.buf, 0u, b_ytl_.bytes, 0u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    for (int f = 0; f < F; ++f) {
      copy_fixation_inputs(f, B);
      dispatch_sensory_fwd(f, B);
      const int t0_ms = max_lag - 1 + f * K;
      for (int ks = 0; ks < K; ++ks) {
        dispatch_cort_fwd_step(B, f, ks, f * K + ks, /*save_bwd=*/false, /*save_ckpt=*/false);
      }
      VkBufferCopy cp_y{
          static_cast<VkDeviceSize>(t0_ms + K) * y_bnd * sizeof(float),
          static_cast<VkDeviceSize>(f) * y_bnd * sizeof(float),
          static_cast<VkDeviceSize>(y_bnd) * sizeof(float),
      };
      ctx_.cmd_copy(ctx_.cmd_buf, b_ytl_.buf, h_y_fin_stage_.buf, 1u, &cp_y);
    }
    vk_detail::submit_and_wait(ctx_);

    const float kl_val = compute_kl_readback(NN);
    std::vector<float> logits(static_cast<size_t>(n_fix) * B * cfg_.n_classes, 0.0f);
    const float *yfin_all = static_cast<const float *>(h_y_fin_stage_.mapped);
    for (int f = pc_off; f < F; ++f) {
      const int search_t = f - pc_off;
      const float *yf_b = yfin_all + static_cast<size_t>(f) * y_bnd;
      for (int b = 0; b < B; ++b) {
        float s_tmp[64], v_tmp = 0.0f;
        float *dst = logits.data() + (static_cast<size_t>(search_t) * B + b) * cfg_.n_classes;
        host_readouts_fwd(yf_b + static_cast<size_t>(b) * N * D, dst, s_tmp, &v_tmp, true, false, false, nullptr, nullptr);
      }
    }
    (void)n_sacc;
    return {logits, kl_val};
  }

  void passive_loss_and_grads(
      const float *images, int B, const int32_t *task_ids, const int32_t *labels,
      const float *scanpaths, int n_fix, const float *eps_conn, float kl_scale,
      float *out_aux5, std::map<std::string, std::vector<float>> *out_grads) override {
    run_passive_step_impl(images, B, task_ids, labels, scanpaths, n_fix, eps_conn,
                          kl_scale, false, 0.0f, 0, out_aux5, out_grads);
  }

  void active_loss_and_grads(
      const float *images, int B, const int32_t *task_ids, const int32_t *labels,
      int n_saccades, const float *eps_conn, const float *eps_actions,
      float kl_scale, float min_log_std, bool deterministic,
      float *out_aux9, std::map<std::string, std::vector<float>> *out_grads) override {
    run_active_step_impl(images, B, task_ids, labels, n_saccades, eps_conn, eps_actions,
                         kl_scale, min_log_std, deterministic, false, 0.0f, 0, out_aux9, out_grads);
  }

  std::vector<std::array<float, 5>> run_passive_stage(
      int steps, int batch_size, int n_objects, const std::string &search_mode,
      float peak_lr, float end_lr, int warmup_steps, int decay_steps,
      int log_every, uint64_t seed) override {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u_pos(-0.68f, 0.68f);
    std::normal_distribution<float> n01(0.0f, 1.0f);
    const int n_sacc = 8, n_fix = n_sacc + 1, NN = cfg_.n_regions * cfg_.n_regions;

    zero_moments();
    std::vector<float> scanpaths(static_cast<size_t>(batch_size) * n_fix * 2, 0.0f);
    std::vector<float> eps_conn(static_cast<size_t>(batch_size) * NN, 0.0f);
    std::vector<std::array<float, 5>> history;

    for (int step = 0; step < steps; ++step) {
      detail::HostBatch batch = detail::generate_batch_cpp(rng, batch_size, n_objects, search_mode);
      for (int b = 0; b < batch_size; ++b) {
        scanpaths[static_cast<size_t>(b) * n_fix * 2 + 0] = 0.0f;
        scanpaths[static_cast<size_t>(b) * n_fix * 2 + 1] = 0.0f;
        for (int t = 1; t < n_fix; ++t) {
          scanpaths[(static_cast<size_t>(b) * n_fix + t) * 2 + 0] = u_pos(rng);
          scanpaths[(static_cast<size_t>(b) * n_fix + t) * 2 + 1] = u_pos(rng);
        }
      }
      if (!cfg_.freeze_conn) {
        for (float &e : eps_conn) e = n01(rng);
      }
      const float kl_scale = std::min(1.0f, static_cast<float>(step + 1) / 300.0f);
      const float lr = detail::optax_warmup_cosine_lr(step, peak_lr, warmup_steps, decay_steps, end_lr);
      float aux[5] = {};
      run_passive_step_impl(batch.images.data(), batch_size, batch.task_ids.data(), batch.labels.data(),
                            scanpaths.data(), n_fix, eps_conn.data(), kl_scale,
                            true, lr, step + 1, aux, nullptr);
      if (log_every > 0 && (step % log_every == 0 || step == steps - 1)) {
        history.push_back({static_cast<float>(step), aux[1], aux[2], aux[3], aux[4]});
      }
    }
    return history;
  }

  std::vector<std::array<float, 11>> run_active_stage(
      int steps, int batch_size, int n_saccades,
      const std::vector<int> &curriculum, const std::string &search_mode,
      float peak_lr, float end_lr, int warmup_steps, int decay_steps,
      int log_every, uint64_t seed) override {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> n01(0.0f, 1.0f);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    const int NN = cfg_.n_regions * cfg_.n_regions;
    const int steps_per_stage = std::max(1, steps / static_cast<int>(curriculum.size()));
    const int act_per_step = (cfg_.action_mode == "grid64") ? 1 : 2;

    zero_moments();
    std::vector<float> eps_conn(static_cast<size_t>(batch_size) * NN, 0.0f);
    std::vector<float> eps_act(static_cast<size_t>(batch_size) * n_saccades * act_per_step, 0.0f);
    std::vector<std::array<float, 11>> history;

    for (int step = 0; step < steps; ++step) {
      const int stage_idx = std::min(step / steps_per_stage, static_cast<int>(curriculum.size()) - 1);
      const int n_obj = curriculum[stage_idx];
      detail::HostBatch batch = detail::generate_batch_cpp(rng, batch_size, n_obj, search_mode);
      if (!cfg_.freeze_conn) {
        for (float &e : eps_conn) e = n01(rng);
      }
      if (cfg_.action_mode == "grid64") {
        for (float &e : eps_act) e = u01(rng);
      } else {
        for (float &e : eps_act) e = n01(rng);
      }

      const float kl_scale = std::min(1.0f, static_cast<float>(step + 1) / 300.0f);
      const float progress = static_cast<float>(step) / static_cast<float>(std::max(1, steps - 1));
      const float min_std_val = std::max(0.14f, 0.40f * (1.0f - 0.65f * progress));
      const float min_lstd = std::log(min_std_val);
      const float lr = detail::optax_warmup_cosine_lr(step, peak_lr, warmup_steps, decay_steps, end_lr);
      float aux[9] = {};
      run_active_step_impl(batch.images.data(), batch_size, batch.task_ids.data(), batch.labels.data(),
                           n_saccades, eps_conn.data(), eps_act.data(), kl_scale, min_lstd, false,
                           true, lr, step + 1, aux, nullptr);
      if (log_every > 0 && (step % log_every == 0 || step == steps - 1)) {
        history.push_back({
            static_cast<float>(step), static_cast<float>(n_obj),
            aux[0], aux[1], aux[2], aux[3], aux[5], aux[6], aux[7], aux[8], aux[4],
        });
      }
    }
    return history;
  }

 private:
  void init_static_offsets() {
    off_wq_ = static_cast<uint32_t>(layout_.off("core.W_Q"));
    off_wk_ = static_cast<uint32_t>(layout_.off("core.W_K"));
    off_wv_ = static_cast<uint32_t>(layout_.off("core.W_V"));
    off_wy_ = static_cast<uint32_t>(layout_.off("core.W_Y"));
    off_lng_ = static_cast<uint32_t>(layout_.off("core.ln_gamma"));
    off_lnb_ = static_cast<uint32_t>(layout_.off("core.ln_beta"));
    off_cmu_ = static_cast<uint32_t>(layout_.off("conn_mu"));
    off_clv_ = static_cast<uint32_t>(layout_.off("conn_logvar"));
    off_fc1w_ = static_cast<uint32_t>(layout_.off("fovea_conv1_w"));
    off_fc1b_ = static_cast<uint32_t>(layout_.off("fovea_conv1_b"));
    off_fc2w_ = static_cast<uint32_t>(layout_.off("fovea_conv2_w"));
    off_fc2b_ = static_cast<uint32_t>(layout_.off("fovea_conv2_b"));
    off_fow_ = static_cast<uint32_t>(layout_.off("fovea_out_w"));
    off_fob_ = static_cast<uint32_t>(layout_.off("fovea_out_b"));
    off_flng_ = static_cast<uint32_t>(layout_.off("fovea_ln_gamma"));
    off_flnb_ = static_cast<uint32_t>(layout_.off("fovea_ln_beta"));
    off_pcw_ = static_cast<uint32_t>(layout_.off("periph_conv_w"));
    off_pcb_ = static_cast<uint32_t>(layout_.off("periph_conv_b"));
    off_pow_ = static_cast<uint32_t>(layout_.off("periph_out_w"));
    off_pob_ = static_cast<uint32_t>(layout_.off("periph_out_b"));
    off_plng_ = static_cast<uint32_t>(layout_.off("periph_ln_gamma"));
    off_plnb_ = static_cast<uint32_t>(layout_.off("periph_ln_beta"));
    off_pew_ = static_cast<uint32_t>(layout_.off("pos_embed_w"));
    off_peb_ = static_cast<uint32_t>(layout_.off("pos_embed_b"));
    off_te_ = static_cast<uint32_t>(layout_.off("task_embed"));
    off_haw_ = static_cast<uint32_t>(layout_.off("head_answer_w"));
    off_hab_ = static_cast<uint32_t>(layout_.off("head_answer_b"));
    off_hsw_ = static_cast<uint32_t>(layout_.off("head_saccade_w"));
    off_hsb_ = static_cast<uint32_t>(layout_.off("head_saccade_b"));
    off_lstd_ = static_cast<uint32_t>(layout_.off("saccade_log_std"));
    off_hvw_ = static_cast<uint32_t>(layout_.off("head_value_w"));
    off_hvb_ = static_cast<uint32_t>(layout_.off("head_value_b"));
    off_cfw_ = static_cast<uint32_t>(layout_.off("cue_fovea_w"));
    off_cfb_ = static_cast<uint32_t>(layout_.off("cue_fovea_b"));
    off_cpw_ = static_cast<uint32_t>(layout_.off("cue_periph_w"));
    off_cpb_ = static_cast<uint32_t>(layout_.off("cue_periph_b"));
    off_hpw_ = static_cast<uint32_t>(layout_.off("head_priority_w"));
    off_hpb_ = static_cast<uint32_t>(layout_.off("head_priority_b"));

    auto goff_if = [&](const std::string &nm) -> uint32_t {
      const auto &s = layout_.get(nm);
      return s.trainable ? static_cast<uint32_t>(s.grad_offset) : 0xFFFFFFFFu;
    };
    goff_wq_ = goff_if("core.W_Q");   goff_wk_ = goff_if("core.W_K");
    goff_wv_ = goff_if("core.W_V");   goff_wy_ = goff_if("core.W_Y");
    goff_cmu_ = goff_if("conn_mu");   goff_clv_ = goff_if("conn_logvar");
    goff_fc1w_ = goff_if("fovea_conv1_w"); goff_fc1b_ = goff_if("fovea_conv1_b");
    goff_fc2w_ = goff_if("fovea_conv2_w"); goff_fc2b_ = goff_if("fovea_conv2_b");
    goff_haw_ = goff_if("head_answer_w");  goff_hab_ = goff_if("head_answer_b");
    goff_hsw_ = goff_if("head_saccade_w"); goff_hsb_ = goff_if("head_saccade_b");
    goff_lstd_ = goff_if("saccade_log_std");
    goff_hvw_ = goff_if("head_value_w");   goff_hvb_ = goff_if("head_value_b");
    goff_hpw_ = goff_if("head_priority_w"); goff_hpb_ = goff_if("head_priority_b");

    // Tightly pack per-episode sensory/task grad layout (matched with fovea_pool_ln + periph_scatter + grad_reduce_adamw)
    uint32_t sb_cur = 0;
    auto reg_sb = [&](const std::string &nm, uint32_t &dst_off) {
      const auto &s = layout_.get(nm);
      dst_off = sb_cur;
      sb_by_name_[nm] = sb_cur;
      sb_cur += static_cast<uint32_t>(s.nelem);
    };
    reg_sb("fovea_out_w", sgoff_fow_);
    reg_sb("fovea_out_b", sgoff_fob_);
    reg_sb("fovea_ln_gamma", sgoff_flng_);
    reg_sb("fovea_ln_beta", sgoff_flnb_);
    reg_sb("cue_fovea_w", sgoff_cfw_);
    reg_sb("cue_fovea_b", sgoff_cfb_);
    reg_sb("pos_embed_w", sgoff_pew_);
    reg_sb("pos_embed_b", sgoff_peb_);
    reg_sb("periph_conv_w", sgoff_pcw_);
    reg_sb("periph_conv_b", sgoff_pcb_);
    reg_sb("periph_out_w", sgoff_pow_);
    reg_sb("periph_out_b", sgoff_pob_);
    reg_sb("periph_ln_gamma", sgoff_plng_);
    reg_sb("periph_ln_beta", sgoff_plnb_);
    reg_sb("cue_periph_w", sgoff_cpw_);
    reg_sb("cue_periph_b", sgoff_cpb_);
    reg_sb("task_embed", sgoff_te_);
    sens_stride_ = sb_cur;
  }

  void init_gpu_static_buffers(const float *A_hdk, const float *lam_n, const float *leak_n) {
    const int N = cfg_.n_regions, H = cfg_.n_heads, dk = cfg_.d_k;
    const int NN = N * N;

    b_params_.create(&ctx_, layout_.total_param_floats * sizeof(float), 0u, false);
    b_grads_.create(&ctx_, layout_.total_grad_floats * sizeof(float), 0u, false);
    b_madam_.create(&ctx_, layout_.total_grad_floats * sizeof(float), 0u, false);
    b_vadam_.create(&ctx_, layout_.total_grad_floats * sizeof(float), 0u, false);
    b_norm_part_.create(&ctx_, 260u * sizeof(float), 0u, true);

    std::vector<float> gf(static_cast<size_t>(6) * NN);
    std::copy_n(graph_.c_anat_masked.data(), NN, gf.data() + 0u * NN);
    std::copy_n(graph_.m_new.data(),         NN, gf.data() + 1u * NN);
    std::copy_n(graph_.active_mask.data(),   NN, gf.data() + 2u * NN);
    std::copy_n(graph_.mu0.data(),           NN, gf.data() + 3u * NN);
    std::copy_n(graph_.inv_var0.data(),      NN, gf.data() + 4u * NN);
    std::copy_n(graph_.log_var0.data(),      NN, gf.data() + 5u * NN);
    b_graph_f_.create(&ctx_, gf.size() * sizeof(float), 0u, false);
    vk_detail::upload_via_staging(ctx_, b_stage_, b_graph_f_, gf.data(), gf.size() * sizeof(float));

    b_kl_vec_.create(&ctx_, NN * sizeof(float), 0u, true);
    b_ah_.create(&ctx_, static_cast<size_t>(H) * dk * dk * sizeof(float), 0u, false);
    vk_detail::upload_via_staging(ctx_, b_stage_, b_ah_, A_hdk, static_cast<size_t>(H) * dk * dk * sizeof(float));

    std::vector<float> ll(static_cast<size_t>(2) * N);
    std::copy_n(lam_n, N, ll.data());
    std::copy_n(leak_n, N, ll.data() + N);
    b_ll_.create(&ctx_, ll.size() * sizeof(float), 0u, false);
    vk_detail::upload_via_staging(ctx_, b_stage_, b_ll_, ll.data(), ll.size() * sizeof(float));

    std::vector<uint32_t> sm(layout_.trainable_slot_indices.size() * 4u, 0u);
    for (size_t k = 0; k < layout_.trainable_slot_indices.size(); ++k) {
      const auto &s = layout_.slots[layout_.trainable_slot_indices[k]];
      auto it = sb_by_name_.find(s.name);
      sm[k * 4u + 0u] = static_cast<uint32_t>(s.offset);
      sm[k * 4u + 1u] = static_cast<uint32_t>(s.grad_offset);
      sm[k * 4u + 2u] = static_cast<uint32_t>(s.nelem);
      sm[k * 4u + 3u] = (it != sb_by_name_.end()) ? it->second : 0xFFFFFFFFu;
    }
    b_slot_meta_.create(&ctx_, sm.size() * sizeof(uint32_t), 0u, false);
    vk_detail::upload_via_staging(ctx_, b_stage_, b_slot_meta_, sm.data(), sm.size() * sizeof(uint32_t));
  }

  void create_pipelines_and_dsets() {
    p_conn_.create(&ctx_, vk_spv::k_conn_kl_words, vk_spv::k_conn_kl_nwords, 8u, 40u);
    p_conv_.create(&ctx_, vk_spv::k_conv2d_3x3_words, vk_spv::k_conv2d_3x3_nwords, 9u, 56u);
    p_mp_.create(&ctx_, vk_spv::k_maxpool2x2_words, vk_spv::k_maxpool2x2_nwords, 5u, 32u);
    p_fov_.create(&ctx_, vk_spv::k_fovea_pool_ln_words, vk_spv::k_fovea_pool_ln_nwords, 8u, 96u);
    p_per_.create(&ctx_, vk_spv::k_periph_scatter_words, vk_spv::k_periph_scatter_nwords, 8u, 112u);
    p_cp1_.create(&ctx_, vk_spv::k_cort_step_part1_words, vk_spv::k_cort_step_part1_nwords, 7u, 52u);
    p_cmu_.create(&ctx_, vk_spv::k_cort_m_update_words, vk_spv::k_cort_m_update_nwords, 7u, 40u);
    p_cwy_.create(&ctx_, vk_spv::k_cort_wy_ln_words, vk_spv::k_cort_wy_ln_nwords, 4u, 36u);
    p_cbwy_.create(&ctx_, vk_spv::k_cort_bwd_wy_ln_words, vk_spv::k_cort_bwd_wy_ln_nwords, 6u, 40u);
    p_cbms_.create(&ctx_, vk_spv::k_cort_bwd_m_step_words, vk_spv::k_cort_bwd_m_step_nwords, 6u, 32u);
    p_cbqkv_.create(&ctx_, vk_spv::k_cort_bwd_qkv_couple_words, vk_spv::k_cort_bwd_qkv_couple_nwords, 9u, 48u);
    p_cwg_.create(&ctx_, vk_spv::k_cort_weight_grad_words, vk_spv::k_cort_weight_grad_nwords, 3u, 36u);
    p_opt_.create(&ctx_, vk_spv::k_grad_reduce_adamw_words, vk_spv::k_grad_reduce_adamw_nwords, 7u, 40u);

    // Dummy 16-byte buffer for unused descriptor slots during init before ensure_workspace
    b_dummy_.create(&ctx_, 64u, 0u, false);

    ds_conn_   = p_conn_.alloc_and_bind({&b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_});
    ds_conv1_  = p_conv_.alloc_and_bind({&b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_});
    ds_conv2_  = p_conv_.alloc_and_bind({&b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_});
    ds_mp_     = p_mp_.alloc_and_bind({&b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_});
    ds_fov_    = p_fov_.alloc_and_bind({&b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_});
    ds_fov_td_ = p_fov_.alloc_and_bind({&b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_});
    ds_per_    = p_per_.alloc_and_bind({&b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_});
    ds_cp1_    = p_cp1_.alloc_and_bind({&b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_});
    ds_cmu_    = p_cmu_.alloc_and_bind({&b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_});
    ds_cwy_    = p_cwy_.alloc_and_bind({&b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_});
    ds_cbwy_   = p_cbwy_.alloc_and_bind({&b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_});
    ds_cbms_   = p_cbms_.alloc_and_bind({&b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_});
    ds_cbqkv_  = p_cbqkv_.alloc_and_bind({&b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_});
    ds_cwg_    = p_cwg_.alloc_and_bind({&b_dummy_, &b_dummy_, &b_dummy_});
    ds_opt_    = p_opt_.alloc_and_bind({&b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_, &b_dummy_});
  }

  void ensure_workspace(int B, int F, bool need_bwd) {
    if (B == alloc_B_ && F <= alloc_F_ && (!need_bwd || alloc_bwd_)) return;
    alloc_B_ = B;
    alloc_F_ = std::max(alloc_F_, F);
    alloc_bwd_ = alloc_bwd_ || need_bwd;

    const int N = cfg_.n_regions, H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, D = cfg_.d_model;
    const int NN = N * N, K = cfg_.steps_per_token, max_lag = graph_.max_lag;
    const int P = cfg_.patch_size, P2 = P / 2, HW2 = P2 * P2;
    const int c1 = cfg_.fovea_c1, c2 = cfg_.fovea_c2;
    const int G = cfg_.periph_grid, GG = G * G;
    const int cp_in = cfg_.use_periph_radial ? 17 : 15;
    const int pc = cfg_.periph_channels, nb = cfg_.bilateral_mode ? 2 : 1;

    per_in_stride_ = static_cast<uint32_t>(nb * GG * (cp_in + 1));
    fov_stride_ = static_cast<uint32_t>(6 * c2 + HW2 * c2 + 2 * D + 1);
    per_work_stride_ = static_cast<uint32_t>(D + nb * (GG * pc + 4 * pc + 2 * D + 1));

    const size_t T_tot = static_cast<size_t>(alloc_F_) * K;
    const size_t patch_fix = static_cast<size_t>(B) * P * P * 3;
    const size_t c1_cnt = static_cast<size_t>(B) * P * P * c1;
    const size_t mp_cnt = static_cast<size_t>(B) * HW2 * c1;
    const size_t c2_cnt = static_cast<size_t>(B) * HW2 * c2;

    b_eps_conn_.create(&ctx_, static_cast<size_t>(B) * NN * sizeof(float), 0u, false);
    b_cep_.create(&ctx_, static_cast<size_t>(B) * NN * sizeof(float), 0u, false);
    b_zconn_.create(&ctx_, static_cast<size_t>(B) * NN * sizeof(float), 0u, false);
    b_dcep_.create(&ctx_, static_cast<size_t>(B) * NN * sizeof(float), 0u, false);

    b_ep_f_all_.create(&ctx_, static_cast<size_t>(alloc_F_) * B * 12u * sizeof(float), 0u, false);
    b_ep_f_fix_.create(&ctx_, static_cast<size_t>(B) * 12u * sizeof(float), 0u, false);
    b_patches_all_.create(&ctx_, static_cast<size_t>(alloc_F_) * patch_fix * sizeof(float), 0u, false);
    b_per_in_all_.create(&ctx_, static_cast<size_t>(alloc_F_) * B * per_in_stride_ * sizeof(float), 0u, false);
    b_per_in_fix_.create(&ctx_, static_cast<size_t>(B) * per_in_stride_ * sizeof(float), 0u, false);

    b_c1_y_.create(&ctx_, c1_cnt * sizeof(float), 0u, false);
    b_mp_y_.create(&ctx_, mp_cnt * sizeof(float), 0u, false);
    b_mp_win_.create(&ctx_, mp_cnt * sizeof(uint32_t), 0u, false);
    b_c2_y_.create(&ctx_, c2_cnt * sizeof(float), 0u, false);
    b_fov_wk_.create(&ctx_, static_cast<size_t>(B) * fov_stride_ * sizeof(float), 0u, false);
    b_fov_out_.create(&ctx_, static_cast<size_t>(B) * D * sizeof(float), 0u, false);
    b_per_wk_.create(&ctx_, static_cast<size_t>(B) * per_work_stride_ * sizeof(float), 0u, false);
    b_core_in_.create(&ctx_, static_cast<size_t>(B) * N * D * sizeof(float), 0u, false);

    if (alloc_bwd_) {
      b_dc2_y_.create(&ctx_, c2_cnt * sizeof(float), 0u, false);
      b_dmp_y_.create(&ctx_, mp_cnt * sizeof(float), 0u, false);
      b_dc1_y_.create(&ctx_, c1_cnt * sizeof(float), 0u, false);
      b_conv_scr_.create(&ctx_, std::max(c1_cnt, c2_cnt) * sizeof(float), 0u, false);
      b_dgain_b_.create(&ctx_, static_cast<size_t>(B) * c2 * sizeof(float), 0u, false);
      b_sens_bg_.create(&ctx_, static_cast<size_t>(B) * sens_stride_ * sizeof(float), 0u, false);
      b_d_core_in_.create(&ctx_, static_cast<size_t>(B) * N * D * sizeof(float), 0u, false);
      b_dx_tl_.create(&ctx_, T_tot * B * N * D * sizeof(float), 0u, false);
      b_dy_seed_.create(&ctx_, static_cast<size_t>(B) * N * D * sizeof(float), 0u, false);
      b_dm_cur_.create(&ctx_, static_cast<size_t>(B) * N * H * dk * dv * sizeof(float), 0u, false);
      b_m_ckpts_.create(&ctx_, static_cast<size_t>(std::max(1, alloc_F_ - 1)) * B * N * H * dk * dv * sizeof(float), 0u, false);
      b_m_fix_.create(&ctx_, static_cast<size_t>(K + 1) * B * N * H * dk * dv * sizeof(float), 0u, false);
    } else {
      b_dc2_y_.create(&ctx_, 64u, 0u, false);
      b_dmp_y_.create(&ctx_, 64u, 0u, false);
      b_dc1_y_.create(&ctx_, 64u, 0u, false);
      b_conv_scr_.create(&ctx_, 64u, 0u, false);
      b_dgain_b_.create(&ctx_, 64u, 0u, false);
      b_sens_bg_.create(&ctx_, 64u, 0u, false);
      b_d_core_in_.create(&ctx_, 64u, 0u, false);
      b_dx_tl_.create(&ctx_, 64u, 0u, false);
      b_dy_seed_.create(&ctx_, 64u, 0u, false);
      b_dm_cur_.create(&ctx_, 64u, 0u, false);
      b_m_ckpts_.create(&ctx_, 64u, 0u, false);
      b_m_fix_.create(&ctx_, 64u, 0u, false);
    }

    b_ytl_.create(&ctx_, (static_cast<size_t>(max_lag) + T_tot) * B * N * D * sizeof(float), 0u, false);
    b_mcur_.create(&ctx_, static_cast<size_t>(B) * N * H * dk * dv * sizeof(float), 0u, false);

    // Build cort_u + allocate cort_work
    const size_t kbn_d = static_cast<size_t>(alloc_bwd_ ? K : 1) * B * N * D;
    const size_t kbnh_dk = static_cast<size_t>(alloc_bwd_ ? K : 1) * B * N * H * dk;
    const size_t kbnh_dv = static_cast<size_t>(alloc_bwd_ ? K : 1) * B * N * H * dv;
    const size_t kbnh = static_cast<size_t>(alloc_bwd_ ? K : 1) * B * N * H;
    const size_t bn = static_cast<size_t>(B) * N;

    nnz_in_ = static_cast<uint32_t>(graph_.in_srcs.size());
    nnz_out_ = static_cast<uint32_t>(graph_.out_dsts.size());
    std::vector<uint32_t> cu(36u + (N + 1u + 2u * nnz_in_) + (N + 1u + 2u * nnz_out_), 0u);
    cu[0] = off_wq_;  cu[1] = off_wk_;  cu[2] = off_wv_;  cu[3] = off_wy_;
    cu[4] = off_lng_; cu[5] = off_lnb_;
    cu[6] = goff_wq_; cu[7] = goff_wk_; cu[8] = goff_wv_; cu[9] = goff_wy_;

    size_t cur = 0;
    auto cw = [&](uint32_t idx, size_t cnt) {
      cu[idx] = static_cast<uint32_t>(cur);
      cur += std::max<size_t>(cnt, 16u);
    };
    cw(10, kbn_d);                 // x_in
    cw(16, kbnh_dk);               // k_norm
    cw(17, kbnh_dk);               // Aq
    cw(18, kbnh_dv);               // v
    cw(20, kbnh_dv);               // o
    if (alloc_bwd_) {
      cw(11, kbnh_dk);             // qr
      cw(12, kbnh_dk);             // kr
      cw(13, kbnh_dk);             // qa
      cw(14, kbnh_dk);             // ka
      cw(15, kbnh_dk);             // qn
      cw(19, kbnh_dv);             // err
      cw(21, kbnh * 2u);           // ik_iq
      cw(22, cfg_.use_ln ? kbn_d : 16u);
      cw(23, cfg_.use_ln ? kbnh : 16u);
      cw(24, kbnh_dv);             // do
      cw(25, kbn_d);               // dyp
      cw(26, bn * D);              // dy_res
      cw(27, kbnh_dk);             // dAq
      cw(28, kbnh_dk);             // dkn
      cw(29, kbnh_dk);             // dqr
      cw(30, kbnh_dk);             // dkr
      cw(31, kbnh_dv);             // dvr
    }
    cu[32] = 36u;
    const uint32_t out_base = 36u + static_cast<uint32_t>(N + 1u + 2u * nnz_in_);
    cu[33] = out_base;
    for (int i = 0; i <= N; ++i) cu[cu[32] + i] = static_cast<uint32_t>(graph_.in_offsets[i]);
    for (uint32_t k = 0; k < nnz_in_; ++k) {
      cu[cu[32] + N + 1u + k] = static_cast<uint32_t>(graph_.in_srcs[k]);
      cu[cu[32] + N + 1u + nnz_in_ + k] = static_cast<uint32_t>(graph_.in_lags[k]);
    }
    for (int i = 0; i <= N; ++i) cu[out_base + i] = static_cast<uint32_t>(graph_.out_offsets[i]);
    for (uint32_t k = 0; k < nnz_out_; ++k) {
      cu[out_base + N + 1u + k] = static_cast<uint32_t>(graph_.out_dsts[k]);
      cu[out_base + N + 1u + nnz_out_ + k] = static_cast<uint32_t>(graph_.out_lags[k]);
    }
    b_cort_u_.create(&ctx_, cu.size() * sizeof(uint32_t), 0u, false);
    vk_detail::upload_via_staging(ctx_, b_stage_, b_cort_u_, cu.data(), cu.size() * sizeof(uint32_t));
    b_cort_wk_.create(&ctx_, cur * sizeof(float), 0u, false);

    // Host staging arrays for per-step fixation upload
    h_ep_f_buf_.resize(static_cast<size_t>(alloc_F_) * B * 12u);
    h_patch_buf_.resize(static_cast<size_t>(alloc_F_) * patch_fix);
    h_perin_buf_.resize(static_cast<size_t>(alloc_F_) * B * per_in_stride_);

    rebind_all_descriptors();
  }

  void rebind_all_descriptors() {
    p_conn_.update(ds_conn_, {&b_params_, &b_graph_f_, &b_eps_conn_, &b_cep_, &b_zconn_, &b_dcep_, &b_grads_, &b_kl_vec_});
    p_conv_.update(ds_conv1_, {&b_params_, &b_patches_all_, &b_c1_y_, &b_dummy_, &b_dc1_y_, &b_conv_scr_, &b_dummy_, &b_dummy_, &b_grads_});
    p_conv_.update(ds_conv2_, {&b_params_, &b_mp_y_, &b_c2_y_, &b_fov_wk_, &b_dc2_y_, &b_conv_scr_, &b_dmp_y_, &b_dgain_b_, &b_grads_});
    p_mp_.update(ds_mp_, {&b_c1_y_, &b_mp_y_, &b_mp_win_, &b_dmp_y_, &b_dc1_y_});
    p_fov_.update(ds_fov_, {&b_params_, &b_ep_f_fix_, &b_c2_y_, &b_fov_wk_, &b_fov_out_, &b_dc2_y_, &b_fov_out_, &b_sens_bg_});
    p_fov_.update(ds_fov_td_, {&b_params_, &b_ep_f_fix_, &b_c2_y_, &b_fov_wk_, &b_fov_out_, &b_dc2_y_, &b_dgain_b_, &b_sens_bg_});
    p_per_.update(ds_per_, {&b_params_, &b_ep_f_fix_, &b_per_in_fix_, &b_per_wk_, &b_fov_out_, &b_core_in_, &b_d_core_in_, &b_sens_bg_});
    p_cp1_.update(ds_cp1_, {&b_params_, &b_ah_, &b_cort_u_, &b_cep_, &b_core_in_, &b_ytl_, &b_cort_wk_});
    p_cmu_.update(ds_cmu_, {&b_cort_u_, &b_cort_wk_, &b_mcur_, &b_m_ckpts_, &b_m_fix_, &b_ll_, &b_dummy_});
    p_cwy_.update(ds_cwy_, {&b_params_, &b_cort_u_, &b_cort_wk_, &b_ytl_});
    p_cbwy_.update(ds_cbwy_, {&b_params_, &b_cort_u_, &b_cep_, &b_dx_tl_, &b_dy_seed_, &b_cort_wk_});
    p_cbms_.update(ds_cbms_, {&b_cort_u_, &b_cort_wk_, &b_m_fix_, &b_dm_cur_, &b_ll_, &b_dummy_});
    p_cbqkv_.update(ds_cbqkv_, {&b_params_, &b_ah_, &b_cort_u_, &b_cep_, &b_ytl_, &b_cort_wk_, &b_dx_tl_, &b_dcep_, &b_d_core_in_});
    p_cwg_.update(ds_cwg_, {&b_cort_u_, &b_cort_wk_, &b_grads_});
    p_opt_.update(ds_opt_, {&b_params_, &b_grads_, &b_madam_, &b_vadam_, &b_sens_bg_, &b_norm_part_, &b_slot_meta_});
  }

  void upload_eps_conn(int B, int NN, const float *eps_conn) {
    if (eps_conn) {
      vk_detail::upload_via_staging(ctx_, b_stage_, b_eps_conn_, eps_conn,
                                    static_cast<size_t>(B) * NN * sizeof(float));
    } else {
      vk_detail::begin_cmd(ctx_);
      ctx_.cmd_fill(ctx_.cmd_buf, b_eps_conn_.buf, 0u, b_eps_conn_.bytes, 0u);
      vk_detail::submit_and_wait(ctx_);
    }
  }

  void prepare_fixation_host_inputs(
      int f, const float *images, int B, const int32_t *task_ids,
      const float *pos_seq, int pos_stride_t, int pos_stride_N,
      float cue_scale, bool blank_img,
      std::vector<float> &vis_prev, std::vector<float> &vis_now) {
    const int P = cfg_.patch_size, G = cfg_.periph_grid, GG = G * G;
    const int cp_in = cfg_.use_periph_radial ? 17 : 15;
    const int nb = cfg_.bilateral_mode ? 2 : 1;
    const size_t patch_elems = static_cast<size_t>(P) * P * 3;
    const size_t img_elems = static_cast<size_t>(cfg_.image_size) * cfg_.image_size * 3;

    float *ep_dst = h_ep_f_buf_.data() + static_cast<size_t>(f) * B * 12u;
    float *pat_dst = h_patch_buf_.data() + static_cast<size_t>(f) * B * patch_elems;
    float *per_dst = h_perin_buf_.data() + static_cast<size_t>(f) * B * per_in_stride_;

    for (int b = 0; b < B; ++b) {
      float px = 0.0f, py = 0.0f;
      if (!blank_img && pos_seq) {
        const size_t pidx = (static_cast<size_t>(b) * pos_stride_N + pos_stride_t) * 2u;
        px = pos_seq[pidx + 0u];
        py = pos_seq[pidx + 1u];
      }
      float fpres = 0.0f;
      float *pd = pat_dst + static_cast<size_t>(b) * patch_elems;
      if (blank_img) {
        std::fill_n(pd, patch_elems, 0.0f);
      } else {
        detail::extract_patch_one(images + static_cast<size_t>(b) * img_elems,
                                  cfg_.image_size, cfg_.image_size, 3, px, py, P, pd, fpres);
      }

      float *vp = vis_prev.data() + static_cast<size_t>(b) * GG;
      float *vn = vis_now.data() + static_cast<size_t>(b) * GG;
      if (blank_img) {
        std::fill_n(vn, GG, 0.0f);
      } else {
        detail::update_visited_foot_one(G, cfg_.image_size, px, py,
                                        (pos_stride_t == 0) ? nullptr : vp, vn);
        std::copy_n(vn, GG, vp);
      }

      float per_pres[2] = {0.0f, 0.0f}, per_isum[2] = {1.0f / 1e-5f, 1.0f / 1e-5f};
      for (int bi = 0; bi < nb; ++bi) {
        const int hemi = cfg_.bilateral_mode ? (bi == 0 ? -1 : +1) : 0;
        float *pin = per_dst + (static_cast<size_t>(b) * per_in_stride_) + static_cast<size_t>(bi) * GG * (cp_in + 1);
        float *pmsk = pin + static_cast<size_t>(GG) * cp_in;
        if (blank_img) {
          std::fill_n(pin, static_cast<size_t>(GG) * cp_in, 0.0f);
          std::fill_n(pmsk, GG, 0.0f);
        } else {
          detail::compute_periph_features_one(
              images + static_cast<size_t>(b) * img_elems, cfg_.image_size, cfg_.image_size,
              3, G, px, py, vn, cfg_.use_periph_radial, hemi, pin, pmsk, per_isum[bi], per_pres[bi]);
        }
      }

      float *ef = ep_dst + static_cast<size_t>(b) * 12u;
      ef[0] = static_cast<float>(task_ids[b]);
      ef[1] = px;
      ef[2] = py;
      ef[3] = cue_scale;
      ef[4] = fpres;
      ef[5] = per_pres[0];
      ef[6] = per_pres[1];
      ef[7] = per_isum[0];
      ef[8] = per_isum[1];
      ef[9] = 0.0f; ef[10] = 0.0f; ef[11] = 0.0f;
    }
  }

  void upload_sensory_fixations(int F, int B) {
    const size_t ep_cnt = static_cast<size_t>(F) * B * 12u;
    const size_t pat_cnt = static_cast<size_t>(F) * B * cfg_.patch_size * cfg_.patch_size * 3;
    const size_t per_cnt = static_cast<size_t>(F) * B * per_in_stride_;
    vk_detail::upload_via_staging(ctx_, b_stage_, b_ep_f_all_, h_ep_f_buf_.data(), ep_cnt * sizeof(float));
    vk_detail::upload_via_staging(ctx_, b_stage_, b_patches_all_, h_patch_buf_.data(), pat_cnt * sizeof(float));
    vk_detail::upload_via_staging(ctx_, b_stage_, b_per_in_all_, h_perin_buf_.data(), per_cnt * sizeof(float));
  }

  void upload_one_fixation(int f, int B) {
    const size_t ep_cnt = static_cast<size_t>(B) * 12u;
    const size_t pat_cnt = static_cast<size_t>(B) * cfg_.patch_size * cfg_.patch_size * 3;
    const size_t per_cnt = static_cast<size_t>(B) * per_in_stride_;
    vk_detail::upload_via_staging(ctx_, b_stage_, b_ep_f_all_,
                                  h_ep_f_buf_.data() + static_cast<size_t>(f) * ep_cnt,
                                  ep_cnt * sizeof(float),
                                  static_cast<size_t>(f) * ep_cnt * sizeof(float));
    vk_detail::upload_via_staging(ctx_, b_stage_, b_patches_all_,
                                  h_patch_buf_.data() + static_cast<size_t>(f) * pat_cnt,
                                  pat_cnt * sizeof(float),
                                  static_cast<size_t>(f) * pat_cnt * sizeof(float));
    vk_detail::upload_via_staging(ctx_, b_stage_, b_per_in_all_,
                                  h_perin_buf_.data() + static_cast<size_t>(f) * per_cnt,
                                  per_cnt * sizeof(float),
                                  static_cast<size_t>(f) * per_cnt * sizeof(float));
  }

  void copy_fixation_inputs(int f, int B) {
    const size_t ep_bytes = static_cast<size_t>(B) * 12u * sizeof(float);
    const size_t per_bytes = static_cast<size_t>(B) * per_in_stride_ * sizeof(float);
    VkBufferCopy c_ep{static_cast<VkDeviceSize>(f) * ep_bytes, 0u, ep_bytes};
    VkBufferCopy c_per{static_cast<VkDeviceSize>(f) * per_bytes, 0u, per_bytes};
    ctx_.cmd_copy(ctx_.cmd_buf, b_ep_f_all_.buf, b_ep_f_fix_.buf, 1u, &c_ep);
    ctx_.cmd_copy(ctx_.cmd_buf, b_per_in_all_.buf, b_per_in_fix_.buf, 1u, &c_per);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);
  }

  void dispatch_conn_fwd(int B) {
    const uint32_t NN = static_cast<uint32_t>(cfg_.n_regions * cfg_.n_regions);
    struct PC {
      uint32_t mode, B, NN, freeze_conn, off_cmu, off_clv, goff_cmu, goff_clv;
      float coupling_g, kl_w;
    } pc{0u, static_cast<uint32_t>(B), NN, cfg_.freeze_conn ? 1u : 0u,
         off_cmu_, off_clv_, goff_cmu_, goff_clv_, cfg_.coupling_g, 0.0f};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_conn_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_conn_.layout, 0u, 1u, &ds_conn_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_conn_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    ctx_.cmd_dispatch(ctx_.cmd_buf, (static_cast<uint32_t>(B) * NN + 63u) / 64u, 1u, 1u);
  }

  void dispatch_conn_bwd(int B, float kl_scale) {
    if (cfg_.freeze_conn) return;
    const uint32_t NN = static_cast<uint32_t>(cfg_.n_regions * cfg_.n_regions);
    struct PC {
      uint32_t mode, B, NN, freeze_conn, off_cmu, off_clv, goff_cmu, goff_clv;
      float coupling_g, kl_w;
    } pc{1u, static_cast<uint32_t>(B), NN, 0u,
         off_cmu_, off_clv_, goff_cmu_, goff_clv_, cfg_.coupling_g, kl_scale * cfg_.kl_beta};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_conn_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_conn_.layout, 0u, 1u, &ds_conn_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_conn_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    ctx_.cmd_dispatch(ctx_.cmd_buf, (NN + 63u) / 64u, 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);
  }

  void dispatch_sensory_fwd(int f, int B) {
    const uint32_t P = static_cast<uint32_t>(cfg_.patch_size);
    const uint32_t P2 = P >> 1u, HW2 = P2 * P2;
    const uint32_t c1 = static_cast<uint32_t>(cfg_.fovea_c1), c2 = static_cast<uint32_t>(cfg_.fovea_c2);
    const uint32_t D = static_cast<uint32_t>(cfg_.d_model), N = static_cast<uint32_t>(cfg_.n_regions);
    const uint32_t GG = static_cast<uint32_t>(cfg_.periph_grid * cfg_.periph_grid);
    const uint32_t cp_in = cfg_.use_periph_radial ? 17u : 15u;
    const uint32_t pc_ch = static_cast<uint32_t>(cfg_.periph_channels);
    const uint32_t pat_base = static_cast<uint32_t>(f * B) * P * P * 3u;

    struct ConvPC {
      uint32_t mode, B, H, W, Ci, Co, has_gain, off_w, off_b, goff_w, goff_b, x_base, y_base, gain_base;
    };
    ConvPC pc1{0u, static_cast<uint32_t>(B), P, P, 3u, c1, 0u, off_fc1w_, off_fc1b_, goff_fc1w_, goff_fc1b_, pat_base, 0u, 0u};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_conv_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_conv_.layout, 0u, 1u, &ds_conv1_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_conv_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc1), &pc1);
    ctx_.cmd_dispatch(ctx_.cmd_buf, (static_cast<uint32_t>(B) * P * P * c1 + 63u) / 64u, 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    struct MpPC { uint32_t mode, B, H, W, C, x_base, y_base, win_base; } mp{0u, static_cast<uint32_t>(B), P, P, c1, 0u, 0u, 0u};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_mp_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_mp_.layout, 0u, 1u, &ds_mp_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_mp_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(mp), &mp);
    ctx_.cmd_dispatch(ctx_.cmd_buf, (static_cast<uint32_t>(B) * HW2 * c1 + 63u) / 64u, 1u, 1u);

    struct FovPC {
      uint32_t mode, B, HW2, P2, C2, D, use_td, fov_stride, sens_stride, n_tasks;
      uint32_t off_te, off_cfw, off_cfb, off_fow, off_fob, off_flng, off_flnb;
      uint32_t sgoff_fow, sgoff_fob, sgoff_flng, sgoff_flnb, sgoff_cfw, sgoff_cfb, sgoff_te;
    } fpc{2u, static_cast<uint32_t>(B), HW2, P2, c2, D, cfg_.use_topdown_gain ? 1u : 0u,
          fov_stride_, sens_stride_, static_cast<uint32_t>(cfg_.n_tasks),
          off_te_, off_cfw_, off_cfb_, off_fow_, off_fob_, off_flng_, off_flnb_,
          sgoff_fow_, sgoff_fob_, sgoff_flng_, sgoff_flnb_, sgoff_cfw_, sgoff_cfb_, sgoff_te_};
    if (cfg_.use_topdown_gain) {
      ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_fov_.pipe);
      ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_fov_.layout, 0u, 1u, &ds_fov_, 0u, nullptr);
      ctx_.cmd_push(ctx_.cmd_buf, p_fov_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(fpc), &fpc);
      ctx_.cmd_dispatch(ctx_.cmd_buf, static_cast<uint32_t>(B), 1u, 1u);
    }
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    ConvPC pc2{0u, static_cast<uint32_t>(B), P2, P2, c1, c2, cfg_.use_topdown_gain ? 1u : 0u,
               off_fc2w_, off_fc2b_, goff_fc2w_, goff_fc2b_, 0u, 0u, fov_stride_};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_conv_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_conv_.layout, 0u, 1u, &ds_conv2_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_conv_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc2), &pc2);
    ctx_.cmd_dispatch(ctx_.cmd_buf, (static_cast<uint32_t>(B) * HW2 * c2 + 63u) / 64u, 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    fpc.mode = 0u;
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_fov_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_fov_.layout, 0u, 1u, &ds_fov_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_fov_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(fpc), &fpc);
    ctx_.cmd_dispatch(ctx_.cmd_buf, static_cast<uint32_t>(B), 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    struct PerPC {
      uint32_t flags, B, N, D, GG, cp_in, pc_ch, f_idx, per_in_stride, per_work_stride, sens_stride;
      uint32_t off_te, off_pew, off_peb, off_pcw, off_pcb, off_pow, off_pob, off_plng, off_plnb, off_cpw, off_cpb;
      uint32_t sgoff_pew, sgoff_pcw, sgoff_pow, sgoff_plng, sgoff_cpw, sgoff_te;
    } ppc{(cfg_.use_topdown_gain ? 2u : 0u) | (cfg_.bilateral_mode ? 4u : 0u),
          static_cast<uint32_t>(B), N, D, GG, cp_in, pc_ch, static_cast<uint32_t>(f),
          per_in_stride_, per_work_stride_, sens_stride_,
          off_te_, off_pew_, off_peb_, off_pcw_, off_pcb_, off_pow_, off_pob_, off_plng_, off_plnb_, off_cpw_, off_cpb_,
          sgoff_pew_, sgoff_pcw_, sgoff_pow_, sgoff_plng_, sgoff_cpw_, sgoff_te_};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_per_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_per_.layout, 0u, 1u, &ds_per_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_per_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(ppc), &ppc);
    ctx_.cmd_dispatch(ctx_.cmd_buf, static_cast<uint32_t>(B), 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);
  }

  void dispatch_sensory_bwd(int f, int B) {
    const uint32_t P = static_cast<uint32_t>(cfg_.patch_size);
    const uint32_t P2 = P >> 1u, HW2 = P2 * P2;
    const uint32_t c1 = static_cast<uint32_t>(cfg_.fovea_c1), c2 = static_cast<uint32_t>(cfg_.fovea_c2);
    const uint32_t D = static_cast<uint32_t>(cfg_.d_model), N = static_cast<uint32_t>(cfg_.n_regions);
    const uint32_t GG = static_cast<uint32_t>(cfg_.periph_grid * cfg_.periph_grid);
    const uint32_t cp_in = cfg_.use_periph_radial ? 17u : 15u;
    const uint32_t pc_ch = static_cast<uint32_t>(cfg_.periph_channels);
    const uint32_t pat_base = static_cast<uint32_t>(f * B) * P * P * 3u;

    struct PerPC {
      uint32_t flags, B, N, D, GG, cp_in, pc_ch, f_idx, per_in_stride, per_work_stride, sens_stride;
      uint32_t off_te, off_pew, off_peb, off_pcw, off_pcb, off_pow, off_pob, off_plng, off_plnb, off_cpw, off_cpb;
      uint32_t sgoff_pew, sgoff_pcw, sgoff_pow, sgoff_plng, sgoff_cpw, sgoff_te;
    } ppc{1u | (cfg_.use_topdown_gain ? 2u : 0u) | (cfg_.bilateral_mode ? 4u : 0u),
          static_cast<uint32_t>(B), N, D, GG, cp_in, pc_ch, static_cast<uint32_t>(f),
          per_in_stride_, per_work_stride_, sens_stride_,
          off_te_, off_pew_, off_peb_, off_pcw_, off_pcb_, off_pow_, off_pob_, off_plng_, off_plnb_, off_cpw_, off_cpb_,
          sgoff_pew_, sgoff_pcw_, sgoff_pow_, sgoff_plng_, sgoff_cpw_, sgoff_te_};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_per_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_per_.layout, 0u, 1u, &ds_per_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_per_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(ppc), &ppc);
    ctx_.cmd_dispatch(ctx_.cmd_buf, static_cast<uint32_t>(B), 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    struct FovPC {
      uint32_t mode, B, HW2, P2, C2, D, use_td, fov_stride, sens_stride, n_tasks;
      uint32_t off_te, off_cfw, off_cfb, off_fow, off_fob, off_flng, off_flnb;
      uint32_t sgoff_fow, sgoff_fob, sgoff_flng, sgoff_flnb, sgoff_cfw, sgoff_cfb, sgoff_te;
    } fpc{1u, static_cast<uint32_t>(B), HW2, P2, c2, D, cfg_.use_topdown_gain ? 1u : 0u,
          fov_stride_, sens_stride_, static_cast<uint32_t>(cfg_.n_tasks),
          off_te_, off_cfw_, off_cfb_, off_fow_, off_fob_, off_flng_, off_flnb_,
          sgoff_fow_, sgoff_fob_, sgoff_flng_, sgoff_flnb_, sgoff_cfw_, sgoff_cfb_, sgoff_te_};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_fov_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_fov_.layout, 0u, 1u, &ds_fov_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_fov_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(fpc), &fpc);
    ctx_.cmd_dispatch(ctx_.cmd_buf, static_cast<uint32_t>(B), 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    struct ConvPC {
      uint32_t mode, B, H, W, Ci, Co, has_gain, off_w, off_b, goff_w, goff_b, x_base, y_base, gain_base;
    };
    ConvPC pc2{1u, static_cast<uint32_t>(B), P2, P2, c1, c2, cfg_.use_topdown_gain ? 1u : 0u,
               off_fc2w_, off_fc2b_, goff_fc2w_, goff_fc2b_, 0u, 0u, fov_stride_};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_conv_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_conv_.layout, 0u, 1u, &ds_conv2_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_conv_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc2), &pc2);
    ctx_.cmd_dispatch(ctx_.cmd_buf, static_cast<uint32_t>(B) * c2, 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    pc2.mode = 2u;
    ctx_.cmd_push(ctx_.cmd_buf, p_conv_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc2), &pc2);
    ctx_.cmd_dispatch(ctx_.cmd_buf, (static_cast<uint32_t>(B) * HW2 * c1 + 63u) / 64u, 1u, 1u);
    pc2.mode = 3u;
    ctx_.cmd_push(ctx_.cmd_buf, p_conv_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc2), &pc2);
    ctx_.cmd_dispatch(ctx_.cmd_buf, 9u * c1 * c2 + c2, 1u, 1u);

    if (cfg_.use_topdown_gain) {
      fpc.mode = 3u;
      ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_fov_.pipe);
      ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_fov_.layout, 0u, 1u, &ds_fov_td_, 0u, nullptr);
      ctx_.cmd_push(ctx_.cmd_buf, p_fov_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(fpc), &fpc);
      ctx_.cmd_dispatch(ctx_.cmd_buf, static_cast<uint32_t>(B), 1u, 1u);
    }
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    struct MpPC { uint32_t mode, B, H, W, C, x_base, y_base, win_base; } mp{1u, static_cast<uint32_t>(B), P, P, c1, 0u, 0u, 0u};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_mp_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_mp_.layout, 0u, 1u, &ds_mp_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_mp_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(mp), &mp);
    ctx_.cmd_dispatch(ctx_.cmd_buf, (static_cast<uint32_t>(B) * HW2 * c1 + 63u) / 64u, 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    ConvPC pc1{1u, static_cast<uint32_t>(B), P, P, 3u, c1, 0u, off_fc1w_, off_fc1b_, goff_fc1w_, goff_fc1b_, pat_base, 0u, 0u};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_conv_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_conv_.layout, 0u, 1u, &ds_conv1_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_conv_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc1), &pc1);
    ctx_.cmd_dispatch(ctx_.cmd_buf, static_cast<uint32_t>(B) * c1, 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    pc1.mode = 3u;
    ctx_.cmd_push(ctx_.cmd_buf, p_conv_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc1), &pc1);
    ctx_.cmd_dispatch(ctx_.cmd_buf, 9u * 3u * c1 + c1, 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);
  }

  void dispatch_cort_fwd_step(int B, int f, int ks, int gstep, bool save_bwd, bool save_ckpt) {
    const uint32_t N = static_cast<uint32_t>(cfg_.n_regions), H = static_cast<uint32_t>(cfg_.n_heads);
    const uint32_t dk = static_cast<uint32_t>(cfg_.d_k), dv = static_cast<uint32_t>(cfg_.d_v), D = static_cast<uint32_t>(cfg_.d_model);
    const uint32_t bn = static_cast<uint32_t>(B) * N, bnh = bn * H;
    const uint32_t f_p1 = (cfg_.per_region_weights ? 1u : 0u) | (cfg_.norm_kq ? 2u : 0u) |
                          (save_bwd ? 16u : 0u) | (static_cast<uint32_t>(cfg_.act_kind & 7) << 5u);
    const uint32_t ks_use = save_bwd ? static_cast<uint32_t>(ks) : 0u;

    struct P1PC {
      uint32_t mode, flags, B, N, H, dk, dv, D, max_lag, gstep, ks, nnz;
      float input_sat;
    } p1_pc{0u, f_p1, static_cast<uint32_t>(B), N, H, dk, dv, D,
            static_cast<uint32_t>(graph_.max_lag), static_cast<uint32_t>(gstep), ks_use, nnz_in_, 3.0f};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cp1_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cp1_.layout, 0u, 1u, &ds_cp1_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_cp1_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(p1_pc), &p1_pc);
    ctx_.cmd_dispatch(ctx_.cmd_buf, bn, 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    struct MUPC {
      uint32_t mode, B, N, H, dk, dv, ks_or_K, ckpt_idx, flags, s_base;
    } mu_pc{0u, static_cast<uint32_t>(B), N, H, dk, dv, ks_use,
            static_cast<uint32_t>(std::max(0, f - 1)),
            (cfg_.delta_rule ? 1u : 0u) | (save_ckpt ? 2u : 0u), 0u};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cmu_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cmu_.layout, 0u, 1u, &ds_cmu_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_cmu_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(mu_pc), &mu_pc);
    ctx_.cmd_dispatch(ctx_.cmd_buf, bnh, 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    struct WYPC {
      uint32_t flags, B, N, H, dv, D, max_lag, write_slot, ks;
    } wy_pc{(cfg_.per_region_weights ? 1u : 0u) | (cfg_.use_block_residual ? 2u : 0u) |
                (cfg_.use_ln ? 4u : 0u) | (save_bwd ? 16u : 0u),
            static_cast<uint32_t>(B), N, H, dv, D, static_cast<uint32_t>(graph_.max_lag),
            static_cast<uint32_t>(gstep + graph_.max_lag), ks_use};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cwy_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cwy_.layout, 0u, 1u, &ds_cwy_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_cwy_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(wy_pc), &wy_pc);
    ctx_.cmd_dispatch(ctx_.cmd_buf, bn, 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);
  }

  void dispatch_cort_bwd_fixation(int B, int f, int K, int T_tot) {
    const uint32_t N = static_cast<uint32_t>(cfg_.n_regions), H = static_cast<uint32_t>(cfg_.n_heads);
    const uint32_t dk = static_cast<uint32_t>(cfg_.d_k), dv = static_cast<uint32_t>(cfg_.d_v), D = static_cast<uint32_t>(cfg_.d_model);
    const uint32_t bn = static_cast<uint32_t>(B) * N, bnh = bn * H;
    const uint32_t max_lag = static_cast<uint32_t>(graph_.max_lag);

    // 1. Replay M_ckpt[f-1] (or zeros if f==0) + cortical forward across ks=0..K-1
    struct MUPC {
      uint32_t mode, B, N, H, dk, dv, ks_or_K, ckpt_idx, flags, s_base;
    } mu_load{1u, static_cast<uint32_t>(B), N, H, dk, dv, 0u,
              static_cast<uint32_t>(std::max(0, f - 1)), (f == 0) ? 2u : 0u, 0u};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cmu_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cmu_.layout, 0u, 1u, &ds_cmu_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_cmu_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(mu_load), &mu_load);
    ctx_.cmd_dispatch(ctx_.cmd_buf, bnh, 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    const uint32_t f_p1 = (cfg_.per_region_weights ? 1u : 0u) | (cfg_.norm_kq ? 2u : 0u) |
                          16u | (static_cast<uint32_t>(cfg_.act_kind & 7) << 5u);
    struct P1PC {
      uint32_t mode, flags, B, N, H, dk, dv, D, max_lag, gstep, ks, nnz;
      float input_sat;
    };
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cp1_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cp1_.layout, 0u, 1u, &ds_cp1_, 0u, nullptr);
    for (int ks = 0; ks < K; ++ks) {
      P1PC p1_pc{0u, f_p1, static_cast<uint32_t>(B), N, H, dk, dv, D,
                 max_lag, static_cast<uint32_t>(f * K + ks), static_cast<uint32_t>(ks), nnz_in_, 3.0f};
      ctx_.cmd_push(ctx_.cmd_buf, p_cp1_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(p1_pc), &p1_pc);
      ctx_.cmd_dispatch(ctx_.cmd_buf, bn, 1u, 1u);
    }
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    // Run K-step fast M scan saving M_fix[0..K], err_fix, o_fix
    MUPC mu_scan{2u, static_cast<uint32_t>(B), N, H, dk, dv, static_cast<uint32_t>(K), 0u,
                 (cfg_.delta_rule ? 1u : 0u), 0u};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cmu_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cmu_.layout, 0u, 1u, &ds_cmu_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_cmu_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(mu_scan), &mu_scan);
    ctx_.cmd_dispatch(ctx_.cmd_buf, bnh, 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    if (cfg_.use_ln) {
      struct WYPC {
        uint32_t flags, B, N, H, dv, D, max_lag, write_slot, ks;
      };
      ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cwy_.pipe);
      ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cwy_.layout, 0u, 1u, &ds_cwy_, 0u, nullptr);
      for (int ks = 0; ks < K; ++ks) {
        WYPC wy_pc{(cfg_.per_region_weights ? 1u : 0u) | (cfg_.use_block_residual ? 2u : 0u) | 4u | 16u,
                   static_cast<uint32_t>(B), N, H, dv, D, max_lag,
                   static_cast<uint32_t>(f * K + ks) + max_lag, static_cast<uint32_t>(ks)};
        ctx_.cmd_push(ctx_.cmd_buf, p_cwy_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(wy_pc), &wy_pc);
        ctx_.cmd_dispatch(ctx_.cmd_buf, bn, 1u, 1u);
      }
      vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);
    }

    // 2. Reverse scan ks = K-1 .. 0
    ctx_.cmd_fill(ctx_.cmd_buf, b_d_core_in_.buf, 0u, b_d_core_in_.bytes, 0u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    struct BWYPC { uint32_t flags, B, N, H, dv, D, gstep, ks, T_tot, nnz; };
    struct BMSPC { uint32_t mode, B, N, H, dk, dv, ks_or_K, flags; };
    struct BQKVPC { uint32_t mode, flags, B, N, H, dk, dv, D, max_lag, gstep, ks, nnz; };
    const uint32_t qb_flags = (cfg_.per_region_weights ? 1u : 0u) | (cfg_.norm_kq ? 2u : 0u) |
                              (static_cast<uint32_t>(cfg_.act_kind & 7) << 5u);

    for (int ks = K - 1; ks >= 0; --ks) {
      const uint32_t gstep = static_cast<uint32_t>(f * K + ks);
      const uint32_t wy_fl = (cfg_.per_region_weights ? 1u : 0u) | (cfg_.use_block_residual ? 2u : 0u) |
                             (cfg_.use_ln ? 4u : 0u) | ((ks == K - 1) ? 8u : 0u);
      BWYPC bwypc{wy_fl, static_cast<uint32_t>(B), N, H, dv, D, gstep, static_cast<uint32_t>(ks),
                  static_cast<uint32_t>(T_tot), nnz_out_};
      ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cbwy_.pipe);
      ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cbwy_.layout, 0u, 1u, &ds_cbwy_, 0u, nullptr);
      ctx_.cmd_push(ctx_.cmd_buf, p_cbwy_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(bwypc), &bwypc);
      ctx_.cmd_dispatch(ctx_.cmd_buf, bn, 1u, 1u);
      vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

      BMSPC bmspc{0u, static_cast<uint32_t>(B), N, H, dk, dv, static_cast<uint32_t>(ks), cfg_.delta_rule ? 1u : 0u};
      ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cbms_.pipe);
      ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cbms_.layout, 0u, 1u, &ds_cbms_, 0u, nullptr);
      ctx_.cmd_push(ctx_.cmd_buf, p_cbms_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(bmspc), &bmspc);
      ctx_.cmd_dispatch(ctx_.cmd_buf, bnh, 1u, 1u);
      vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

      BQKVPC bqpc{0u, qb_flags, static_cast<uint32_t>(B), N, H, dk, dv, D, max_lag, gstep, static_cast<uint32_t>(ks), nnz_in_};
      ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cbqkv_.pipe);
      ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cbqkv_.layout, 0u, 1u, &ds_cbqkv_, 0u, nullptr);
      ctx_.cmd_push(ctx_.cmd_buf, p_cbqkv_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(bqpc), &bqpc);
      ctx_.cmd_dispatch(ctx_.cmd_buf, bn, 1u, 1u);
      vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);
    }

    // 3. Accumulate cortical weight gradients W_Q, W_K, W_V, W_Y across K*B
    struct WGPC { uint32_t which, K, B, N, H, dk, dv, D, per_reg_w; };
    const uint32_t nw = cfg_.per_region_weights ? (N * H) : H;
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cwg_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_cwg_.layout, 0u, 1u, &ds_cwg_, 0u, nullptr);
    for (uint32_t w = 0u; w < 4u; ++w) {
      if ((w == 1u && goff_wk_ == 0xFFFFFFFFu) || (w == 2u && goff_wv_ == 0xFFFFFFFFu)) continue;
      uint32_t cnt = (w == 3u) ? (nw * dv * D) : (w == 2u ? (nw * D * dv) : (nw * D * dk));
      WGPC wgpc{w, static_cast<uint32_t>(K), static_cast<uint32_t>(B), N, H, dk, dv, D, cfg_.per_region_weights ? 1u : 0u};
      ctx_.cmd_push(ctx_.cmd_buf, p_cwg_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(wgpc), &wgpc);
      ctx_.cmd_dispatch(ctx_.cmd_buf, (cnt + 63u) / 64u, 1u, 1u);
    }
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);
  }

  float compute_kl_readback(int NN) {
    if (cfg_.freeze_conn) return 0.0f;
    const float *kv = static_cast<const float *>(b_kl_vec_.mapped);
    double sum = 0.0;
    for (int i = 0; i < NN; ++i) sum += kv[i];
    return static_cast<float>(sum);
  }

  struct ReadoutCache {
    std::array<std::vector<float>, 10> xn;
    std::array<float, 10> is{};
  };

  void host_readouts_fwd(const float *y_fin, float *logits_out, float *sacc_out, float *val_out,
                         bool need_lo, bool need_act, bool need_val,
                         ReadoutCache *cache_opt, float * /*unused*/) const {
    const int D = cfg_.d_model, hm = cfg_.bilateral_mode ? 2 : 1;
    // Order: [0]=Tci, [1]=Pfc, [2]=Fef, [3]=Pcip, [4]=Cca (matches CpuOmpVisualSearchTrainer)
    const int rois[5] = {kRoiRTci, kRoiRPfc, kRoiRFef, kRoiRPcip, kRoiRCca};
    float feat[10 * 128];
    for (int k = 0; k < 5; ++k) {
      float *xn0 = cache_opt ? cache_opt->xn[k].data() : nullptr;
      float *is0 = cache_opt ? &cache_opt->is[k] : nullptr;
      vk_detail::host_ln_fwd(y_fin + static_cast<size_t>(rois[k]) * D, nullptr, nullptr,
                             feat + static_cast<size_t>(k) * D, xn0, is0, D, 1e-5f);
      if (cfg_.bilateral_mode) {
        float *xn1 = cache_opt ? cache_opt->xn[5 + k].data() : nullptr;
        float *is1 = cache_opt ? &cache_opt->is[5 + k] : nullptr;
        vk_detail::host_ln_fwd(y_fin + static_cast<size_t>(kRoiLOffset + rois[k]) * D, nullptr, nullptr,
                               feat + static_cast<size_t>(5 + k) * D, xn1, is1, D, 1e-5f);
      }
    }
    auto get_pair = [&](int slot, float *dst) {
      std::copy_n(feat + static_cast<size_t>(slot) * D, D, dst);
      if (cfg_.bilateral_mode) std::copy_n(feat + static_cast<size_t>(5 + slot) * D, D, dst + D);
    };
    if (need_lo) {
      float ans_in[512];
      get_pair(0, ans_in);          // Tci
      get_pair(1, ans_in + hm * D); // Pfc
      const float *w = h_params_.data() + off_haw_;
      const float *b = h_params_.data() + off_hab_;
      for (int c = 0; c < cfg_.n_classes; ++c) {
        float acc = b[c];
        for (int i = 0; i < 2 * hm * D; ++i) acc += ans_in[i] * w[static_cast<size_t>(i) * cfg_.n_classes + c];
        logits_out[c] = acc;
      }
    }
    if (need_act) {
      if (cfg_.action_mode == "grid64") {
        const int GG = cfg_.periph_grid * cfg_.periph_grid;
        float pri_in[512];
        get_pair(2, pri_in);          // Fef
        get_pair(3, pri_in + hm * D); // Pcip
        const float *w = h_params_.data() + off_hpw_;
        const float *b = h_params_.data() + off_hpb_;
        for (int g = 0; g < GG; ++g) {
          float acc = b[g];
          for (int i = 0; i < 2 * hm * D; ++i) acc += pri_in[i] * w[static_cast<size_t>(i) * GG + g];
          sacc_out[g] = acc;
        }
      } else {
        float fef[256];
        get_pair(2, fef);             // Fef
        const float *w = h_params_.data() + off_hsw_;
        const float *b = h_params_.data() + off_hsb_;
        for (int a = 0; a < 2; ++a) {
          float acc = b[a];
          for (int i = 0; i < hm * D; ++i) acc += fef[i] * w[static_cast<size_t>(i) * 2 + a];
          if (cfg_.action_mode == "delta") {
            sacc_out[a] = cfg_.saccade_max_step * std::tanh(acc);
          } else {
            sacc_out[a] = std::max(-3.0f, std::min(3.0f, acc));
          }
        }
      }
    }
    if (need_val) {
      float cca[256];
      get_pair(4, cca);               // Cca
      const float *w = h_params_.data() + off_hvw_;
      float acc = h_params_[off_hvb_];
      for (int i = 0; i < hm * D; ++i) acc += cca[i] * w[i];
      *val_out = acc;
    }
  }

  void host_readouts_bwd_acc(
      const float *y_fin, const float *d_logits, const float *d_sacc, const float *d_val,
      bool need_lo, bool need_act, bool need_val,
      std::vector<float> &ro_grads, float *dy_fin_out) const {
    const int D = cfg_.d_model, hm = cfg_.bilateral_mode ? 2 : 1;
    const int rois[5] = {kRoiRTci, kRoiRPfc, kRoiRFef, kRoiRPcip, kRoiRCca};
    std::array<std::vector<float>, 10> xn;
    std::array<float, 10> is{};
    float feat[10 * 128];
    for (int k = 0; k < 5; ++k) {
      xn[k].resize(D);
      vk_detail::host_ln_fwd(y_fin + static_cast<size_t>(rois[k]) * D, nullptr, nullptr,
                             feat + static_cast<size_t>(k) * D, xn[k].data(), &is[k], D, 1e-5f);
      if (cfg_.bilateral_mode) {
        xn[5 + k].resize(D);
        vk_detail::host_ln_fwd(y_fin + static_cast<size_t>(kRoiLOffset + rois[k]) * D, nullptr, nullptr,
                               feat + static_cast<size_t>(5 + k) * D, xn[5 + k].data(), &is[5 + k], D, 1e-5f);
      }
    }
    std::fill_n(dy_fin_out, static_cast<size_t>(cfg_.n_regions) * D, 0.0f);
    auto bwd_slot = [&](int slot, const float *d_pair) {
      vk_detail::host_ln_bwd_acc(d_pair, xn[slot].data(), is[slot],
                                 dy_fin_out + static_cast<size_t>(rois[slot]) * D, D);
      if (cfg_.bilateral_mode) {
        vk_detail::host_ln_bwd_acc(d_pair + D, xn[5 + slot].data(), is[5 + slot],
                                   dy_fin_out + static_cast<size_t>(kRoiLOffset + rois[slot]) * D, D);
      }
    };
    auto get_pair = [&](int slot, float *dst) {
      std::copy_n(feat + static_cast<size_t>(slot) * D, D, dst);
      if (cfg_.bilateral_mode) std::copy_n(feat + static_cast<size_t>(5 + slot) * D, D, dst + D);
    };

    if (need_lo && d_logits) {
      float ans_in[512], d_ans[512] = {};
      get_pair(0, ans_in);          // Tci
      get_pair(1, ans_in + hm * D); // Pfc
      float *g_haw = ro_grads.data() + (goff_haw_ - goff_haw_);
      float *g_hab = ro_grads.data() + (goff_hab_ - goff_haw_);
      const float *w = h_params_.data() + off_haw_;
      for (int c = 0; c < cfg_.n_classes; ++c) g_hab[c] += d_logits[c];
      for (int i = 0; i < 2 * hm * D; ++i) {
        float acc = 0.0f;
        for (int c = 0; c < cfg_.n_classes; ++c) {
          g_haw[static_cast<size_t>(i) * cfg_.n_classes + c] += ans_in[i] * d_logits[c];
          acc += w[static_cast<size_t>(i) * cfg_.n_classes + c] * d_logits[c];
        }
        d_ans[i] = acc;
      }
      bwd_slot(0, d_ans);
      bwd_slot(1, d_ans + hm * D);
    }

    if (need_act && d_sacc) {
      if (cfg_.action_mode == "grid64") {
        const int GG = cfg_.periph_grid * cfg_.periph_grid;
        float pri_in[512], d_pri[512] = {};
        get_pair(2, pri_in);          // Fef
        get_pair(3, pri_in + hm * D); // Pcip
        float *g_hpw = ro_grads.data() + (goff_hpw_ - goff_haw_);
        float *g_hpb = ro_grads.data() + (goff_hpb_ - goff_haw_);
        const float *w = h_params_.data() + off_hpw_;
        for (int g = 0; g < GG; ++g) g_hpb[g] += d_sacc[g];
        for (int i = 0; i < 2 * hm * D; ++i) {
          float acc = 0.0f;
          for (int g = 0; g < GG; ++g) {
            g_hpw[static_cast<size_t>(i) * GG + g] += pri_in[i] * d_sacc[g];
            acc += w[static_cast<size_t>(i) * GG + g] * d_sacc[g];
          }
          d_pri[i] = acc;
        }
        bwd_slot(2, d_pri);
        bwd_slot(3, d_pri + hm * D);
      } else {
        float fef[256], d_fef[256] = {};
        get_pair(2, fef);             // Fef
        float *g_hsw = ro_grads.data() + (goff_hsw_ - goff_haw_);
        float *g_hsb = ro_grads.data() + (goff_hsb_ - goff_haw_);
        const float *w = h_params_.data() + off_hsw_;
        float raw[2] = {h_params_[off_hsb_ + 0], h_params_[off_hsb_ + 1]};
        for (int i = 0; i < hm * D; ++i) {
          raw[0] += fef[i] * w[static_cast<size_t>(i) * 2 + 0];
          raw[1] += fef[i] * w[static_cast<size_t>(i) * 2 + 1];
        }
        float d_raw[2];
        if (cfg_.action_mode == "delta") {
          for (int a = 0; a < 2; ++a) {
            const float th = std::tanh(raw[a]);
            d_raw[a] = d_sacc[a] * cfg_.saccade_max_step * (1.0f - th * th);
          }
        } else {
          for (int a = 0; a < 2; ++a) d_raw[a] = (raw[a] >= -3.0f && raw[a] <= 3.0f) ? d_sacc[a] : 0.0f;
        }
        g_hsb[0] += d_raw[0]; g_hsb[1] += d_raw[1];
        for (int i = 0; i < hm * D; ++i) {
          g_hsw[static_cast<size_t>(i) * 2 + 0] += fef[i] * d_raw[0];
          g_hsw[static_cast<size_t>(i) * 2 + 1] += fef[i] * d_raw[1];
          d_fef[i] = w[static_cast<size_t>(i) * 2 + 0] * d_raw[0] + w[static_cast<size_t>(i) * 2 + 1] * d_raw[1];
        }
        bwd_slot(2, d_fef);
      }
    }

    if (need_val && d_val) {
      const float dv_g = *d_val;
      float cca[256], d_cca[256] = {};
      get_pair(4, cca);               // Cca
      float *g_hvw = ro_grads.data() + (goff_hvw_ - goff_haw_);
      float *g_hvb = ro_grads.data() + (goff_hvb_ - goff_haw_);
      const float *w = h_params_.data() + off_hvw_;
      *g_hvb += dv_g;
      for (int i = 0; i < hm * D; ++i) {
        g_hvw[i] += cca[i] * dv_g;
        d_cca[i] = w[i] * dv_g;
      }
      bwd_slot(4, d_cca);
    }
  }

  void finish_backward_and_opt(
      int B, float kl_scale, bool apply_opt, float lr, int adam_step,
      const std::vector<float> &ro_grads,
      std::map<std::string, std::vector<float>> *out_grads) {
    dispatch_conn_bwd(B, kl_scale);

    // Upload host readout grads cleanly without overwriting cue_* grads in between
    const size_t ro_head1_end = layout_.get("head_value_b").grad_offset + layout_.get("head_value_b").nelem;
    const size_t ro_head1_cnt = ro_head1_end - goff_haw_;
    size_t st_need = ro_grads.size() * sizeof(float);
    if (b_ro_stage_.bytes < std::max<size_t>(st_need, (layout_.total_param_floats - off_haw_) * sizeof(float))) {
      b_ro_stage_.create(&ctx_, std::max<size_t>(st_need, (layout_.total_param_floats - off_haw_) * sizeof(float)), 0u, true);
    }
    std::memcpy(b_ro_stage_.mapped, ro_grads.data(), ro_grads.size() * sizeof(float));
    {
      VkBufferCopy cp1{0u, static_cast<VkDeviceSize>(goff_haw_) * sizeof(float), ro_head1_cnt * sizeof(float)};
      ctx_.cmd_copy(ctx_.cmd_buf, b_ro_stage_.buf, b_grads_.buf, 1u, &cp1);
      if (goff_hpw_ != 0xFFFFFFFFu) {
        const size_t pr_cnt = layout_.total_grad_floats - goff_hpw_;
        VkBufferCopy cp2{static_cast<VkDeviceSize>(goff_hpw_ - goff_haw_) * sizeof(float),
                         static_cast<VkDeviceSize>(goff_hpw_) * sizeof(float),
                         pr_cnt * sizeof(float)};
        ctx_.cmd_copy(ctx_.cmd_buf, b_ro_stage_.buf, b_grads_.buf, 1u, &cp2);
      }
    }
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    struct OptPC {
      uint32_t mode, B, n_tr_slots, sens_stride, total_grad_floats, num_norm_wg;
      float lr, grad_clip, inv_bc1, inv_bc2;
    };
    const uint32_t n_tr = static_cast<uint32_t>(layout_.trainable_slot_indices.size());
    const uint32_t tg = static_cast<uint32_t>(layout_.total_grad_floats);
    const uint32_t n_nwg = std::min(256u, (tg + 255u) / 256u);
    const float inv_bc1 = apply_opt ? (1.0f / (1.0f - std::pow(0.9f, static_cast<float>(adam_step)))) : 1.0f;
    const float inv_bc2 = apply_opt ? (1.0f / (1.0f - std::pow(0.999f, static_cast<float>(adam_step)))) : 1.0f;

    OptPC opc{0u, static_cast<uint32_t>(B), n_tr, sens_stride_, tg, n_nwg, lr, cfg_.grad_clip, inv_bc1, inv_bc2};
    ctx_.cmd_bind_pipe(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_opt_.pipe);
    ctx_.cmd_bind_dsets(ctx_.cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, p_opt_.layout, 0u, 1u, &ds_opt_, 0u, nullptr);
    ctx_.cmd_push(ctx_.cmd_buf, p_opt_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(opc), &opc);
    ctx_.cmd_dispatch(ctx_.cmd_buf, (sens_stride_ + 255u) / 256u, 1u, 1u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    if (apply_opt) {
      opc.mode = 1u;
      ctx_.cmd_push(ctx_.cmd_buf, p_opt_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(opc), &opc);
      ctx_.cmd_dispatch(ctx_.cmd_buf, n_nwg, 1u, 1u);
      vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

      opc.mode = 2u;
      ctx_.cmd_push(ctx_.cmd_buf, p_opt_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(opc), &opc);
      ctx_.cmd_dispatch(ctx_.cmd_buf, 1u, 1u, 1u);
      vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

      opc.mode = 3u;
      ctx_.cmd_push(ctx_.cmd_buf, p_opt_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(opc), &opc);
      ctx_.cmd_dispatch(ctx_.cmd_buf, (tg + 255u) / 256u, 1u, 1u);
      vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

      // Sync updated readout slice [off_haw .. total_param_floats) back to host
      const size_t ro_p_bytes = (layout_.total_param_floats - off_haw_) * sizeof(float);
      VkBufferCopy cp_ro{static_cast<VkDeviceSize>(off_haw_) * sizeof(float), 0u, ro_p_bytes};
      ctx_.cmd_copy(ctx_.cmd_buf, b_params_.buf, b_ro_stage_.buf, 1u, &cp_ro);
    }

    vk_detail::submit_and_wait(ctx_);

    if (apply_opt) {
      const size_t ro_p_cnt = layout_.total_param_floats - off_haw_;
      std::memcpy(h_params_.data() + off_haw_, b_ro_stage_.mapped, ro_p_cnt * sizeof(float));
    }

    if (out_grads) {
      std::vector<float> gflat(layout_.total_grad_floats);
      vk_detail::download_via_staging(ctx_, b_grads_, b_stage_, gflat.data(), gflat.size() * sizeof(float));
      for (const auto &s : layout_.slots) {
        if (!s.trainable) {
          (*out_grads)[s.name] = std::vector<float>(s.nelem, 0.0f);
        } else {
          std::vector<float> gv(s.nelem);
          std::copy_n(gflat.data() + s.grad_offset, s.nelem, gv.data());
          (*out_grads)[s.name] = std::move(gv);
        }
      }
    }
  }

  void run_passive_step_impl(
      const float *images, int B, const int32_t *task_ids, const int32_t *labels,
      const float *scanpaths, int n_fix, const float *eps_conn, float kl_scale,
      bool apply_opt, float lr, int adam_step, float *out_aux5,
      std::map<std::string, std::vector<float>> *out_grads) {
    const int n_sacc = n_fix - 1;
    const int F = n_fix + (cfg_.transient_precue ? 1 : 0);
    const int pc_off = cfg_.transient_precue ? 1 : 0;
    const int P = cfg_.patch_size, G = cfg_.periph_grid, GG = G * G;
    const int N = cfg_.n_regions, D = cfg_.d_model, K = cfg_.steps_per_token;
    const int max_lag = graph_.max_lag, NN = N * N, T_tot = F * K;
    const size_t patch_elems = static_cast<size_t>(P) * P * 3;
    const float inv_p = 1.0f / static_cast<float>(patch_elems);
    const float end_boost = (cfg_.n_classes > 2) ? 2.35f : 1.85f;
    const float mid_boost = (cfg_.n_classes > 2) ? 0.15f : 0.45f;

    std::vector<float> post_w(static_cast<size_t>(B) * n_sacc, 0.0f);
    std::vector<float> blind_m(static_cast<size_t>(B) * n_sacc, 0.0f);
    double pw_sum = 0.0, seen_sum = 0.0;
    std::vector<float> tmp_pat(patch_elems);
    for (int b = 0; b < B; ++b) {
      const float *img_b = images + static_cast<size_t>(b) * cfg_.image_size * cfg_.image_size * 3;
      float acc = 0.0f;
      for (int s = 0; s < n_sacc; ++s) {
        const float px = scanpaths[(static_cast<size_t>(b) * n_fix + s + 1) * 2 + 0];
        const float py = scanpaths[(static_cast<size_t>(b) * n_fix + s + 1) * 2 + 1];
        float fpres_tmp = 0.0f;
        detail::extract_patch_one(img_b, cfg_.image_size, cfg_.image_size, 3, px, py, P, tmp_pat.data(), fpres_tmp);
        double e = 0.0;
        for (size_t k = 0; k < patch_elems; ++k) e += tmp_pat[k];
        if (static_cast<float>(e) * inv_p > 0.01f) acc = 1.0f;
        const float w = (s == n_sacc - 1) ? (0.15f + end_boost * acc) : (0.05f + mid_boost * acc);
        post_w[static_cast<size_t>(b) * n_sacc + s] = w;
        blind_m[static_cast<size_t>(b) * n_sacc + s] = 1.0f - acc;
        pw_sum += w;
        if (s == n_sacc - 1) seen_sum += acc;
      }
    }
    const float inv_pw_sum = 1.0f / (static_cast<float>(pw_sum) + 1e-6f);
    const float breg0_coeff = 0.02f / static_cast<float>(B * cfg_.n_classes);
    const float bregp_coeff = 0.02f / static_cast<float>(B * n_sacc * cfg_.n_classes);

    ensure_workspace(B, F, /*need_bwd=*/true);
    upload_eps_conn(B, NN, eps_conn);

    std::vector<float> vis_prev(static_cast<size_t>(B) * GG, 0.0f);
    std::vector<float> vis_now(static_cast<size_t>(B) * GG, 0.0f);
    for (int f = 0; f < F; ++f) {
      const int search_t = f - pc_off;
      const bool is_blank = (cfg_.transient_precue && f == 0);
      const float cue = is_blank ? 1.0f : (cfg_.transient_precue ? 0.0f : 1.0f);
      prepare_fixation_host_inputs(f, images, B, task_ids,
                                   is_blank ? nullptr : scanpaths, search_t, n_fix,
                                   cue, is_blank, vis_prev, vis_now);
    }
    upload_sensory_fixations(F, B);

    const size_t y_bnd = static_cast<size_t>(B) * N * D;
    if (h_y_fin_stage_.bytes < static_cast<size_t>(F) * y_bnd * sizeof(float)) {
      h_y_fin_stage_.create(&ctx_, static_cast<size_t>(F) * y_bnd * sizeof(float), 0u, true);
    }

    // Command buffer 1: Forward across all F fixations, saving M_ckpts and y_timeline
    vk_detail::begin_cmd(ctx_);
    dispatch_conn_fwd(B);
    ctx_.cmd_fill(ctx_.cmd_buf, b_mcur_.buf, 0u, b_mcur_.bytes, 0u);
    ctx_.cmd_fill(ctx_.cmd_buf, b_ytl_.buf, 0u, b_ytl_.bytes, 0u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    for (int f = 0; f < F; ++f) {
      copy_fixation_inputs(f, B);
      dispatch_sensory_fwd(f, B);
      const int t0_ms = max_lag - 1 + f * K;
      for (int ks = 0; ks < K; ++ks) {
        dispatch_cort_fwd_step(B, f, ks, f * K + ks, /*save_bwd=*/false, /*save_ckpt=*/(f > 0 && ks == 0));
      }
      VkBufferCopy cp_y{
          static_cast<VkDeviceSize>(t0_ms + K) * y_bnd * sizeof(float),
          static_cast<VkDeviceSize>(f) * y_bnd * sizeof(float),
          static_cast<VkDeviceSize>(y_bnd) * sizeof(float),
      };
      ctx_.cmd_copy(ctx_.cmd_buf, b_ytl_.buf, h_y_fin_stage_.buf, 1u, &cp_y);
    }
    vk_detail::submit_and_wait(ctx_);

    const float kl_val = compute_kl_readback(NN);
    const float *yfin_all = static_cast<const float *>(h_y_fin_stage_.mapped);

    std::vector<float> logits(static_cast<size_t>(B) * n_fix * cfg_.n_classes, 0.0f);
    std::vector<float> d_logits(static_cast<size_t>(B) * n_fix * cfg_.n_classes, 0.0f);
    double cls_tot = 0.0, reg_tot = 0.0;
    int c0 = 0, cT = 0;

    for (int f = pc_off; f < F; ++f) {
      const int t = f - pc_off;
      const float *yf_b = yfin_all + static_cast<size_t>(f) * y_bnd;
      for (int b = 0; b < B; ++b) {
        float s_tmp[64], v_tmp = 0.0f;
        float *lp = logits.data() + (static_cast<size_t>(b) * n_fix + t) * cfg_.n_classes;
        host_readouts_fwd(yf_b + static_cast<size_t>(b) * N * D, lp, s_tmp, &v_tmp, true, false, false, nullptr, nullptr);
      }
    }

    for (int b = 0; b < B; ++b) {
      const int lbl_b = labels[b];
      for (int t = 0; t < n_fix; ++t) {
        const float *lp = logits.data() + (static_cast<size_t>(b) * n_fix + t) * cfg_.n_classes;
        float *dlp = d_logits.data() + (static_cast<size_t>(b) * n_fix + t) * cfg_.n_classes;
        float mx = lp[0];
        int argmax_l = 0;
        for (int c = 1; c < cfg_.n_classes; ++c) {
          if (lp[c] > mx) { mx = lp[c]; argmax_l = c; }
        }
        if (t == 0 && argmax_l == lbl_b) ++c0;
        if (t == n_fix - 1 && argmax_l == lbl_b) ++cT;

        float probs[32];
        double se = 0.0;
        for (int c = 0; c < cfg_.n_classes; ++c) { probs[c] = std::exp(lp[c] - mx); se += probs[c]; }
        const float inv_se = 1.0f / static_cast<float>(se + 1e-12);
        for (int c = 0; c < cfg_.n_classes; ++c) probs[c] *= inv_se;

        if (t == 0) {
          for (int c = 0; c < cfg_.n_classes; ++c) {
            reg_tot += breg0_coeff * lp[c] * lp[c];
            dlp[c] += 2.0f * breg0_coeff * lp[c];
          }
        } else {
          const int s = t - 1;
          const float w = post_w[static_cast<size_t>(b) * n_sacc + s];
          const float bm = blind_m[static_cast<size_t>(b) * n_sacc + s];
          const float ce = std::log(static_cast<float>(se) + 1e-12f) + mx - lp[lbl_b];
          cls_tot += static_cast<double>(w) * inv_pw_sum * ce;
          for (int c = 0; c < cfg_.n_classes; ++c) {
            reg_tot += bregp_coeff * bm * lp[c] * lp[c];
            dlp[c] += w * inv_pw_sum * (probs[c] - (c == lbl_b ? 1.0f : 0.0f)) + 2.0f * bregp_coeff * bm * lp[c];
          }
        }
      }
    }

    // Precompute dy_seed[F, B, N, D] and ro_grads on host
    std::vector<float> dy_seeds(static_cast<size_t>(F) * y_bnd, 0.0f);
    std::vector<float> ro_grads(layout_.total_grad_floats - goff_haw_, 0.0f);
    for (int f = F - 1; f >= 0; --f) {
      const int search_t = f - pc_off;
      if (search_t >= 0) {
        const float *yf_b = yfin_all + static_cast<size_t>(f) * y_bnd;
        float *dy_b = dy_seeds.data() + static_cast<size_t>(f) * y_bnd;
        for (int b = 0; b < B; ++b) {
          const float *dlp = d_logits.data() + (static_cast<size_t>(b) * n_fix + search_t) * cfg_.n_classes;
          host_readouts_bwd_acc(yf_b + static_cast<size_t>(b) * N * D, dlp, nullptr, nullptr,
                                true, false, false, ro_grads, dy_b + static_cast<size_t>(b) * N * D);
        }
      }
    }
    if (h_dy_seed_stage_.bytes < static_cast<size_t>(F) * y_bnd * sizeof(float)) {
      h_dy_seed_stage_.create(&ctx_, static_cast<size_t>(F) * y_bnd * sizeof(float), 0u, true);
    }
    std::memcpy(h_dy_seed_stage_.mapped, dy_seeds.data(), dy_seeds.size() * sizeof(float));

    // Command buffer 2: Single backward pass f = F-1..0 + conn bwd + reduce + Adam
    vk_detail::begin_cmd(ctx_);
    ctx_.cmd_fill(ctx_.cmd_buf, b_grads_.buf, 0u, b_grads_.bytes, 0u);
    ctx_.cmd_fill(ctx_.cmd_buf, b_sens_bg_.buf, 0u, b_sens_bg_.bytes, 0u);
    ctx_.cmd_fill(ctx_.cmd_buf, b_dcep_.buf, 0u, b_dcep_.bytes, 0u);
    ctx_.cmd_fill(ctx_.cmd_buf, b_dx_tl_.buf, 0u, b_dx_tl_.bytes, 0u);
    ctx_.cmd_fill(ctx_.cmd_buf, b_dm_cur_.buf, 0u, b_dm_cur_.bytes, 0u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    for (int f = F - 1; f >= 0; --f) {
      copy_fixation_inputs(f, B);
      dispatch_sensory_fwd(f, B);
      VkBufferCopy cp_dy{static_cast<VkDeviceSize>(f) * y_bnd * sizeof(float), 0u, static_cast<VkDeviceSize>(y_bnd) * sizeof(float)};
      ctx_.cmd_copy(ctx_.cmd_buf, h_dy_seed_stage_.buf, b_dy_seed_.buf, 1u, &cp_dy);
      vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

      dispatch_cort_bwd_fixation(B, f, K, T_tot);
      dispatch_sensory_bwd(f, B);
    }
    finish_backward_and_opt(B, kl_scale, apply_opt, lr, adam_step, ro_grads, out_grads);

    const float cls_loss = static_cast<float>(cls_tot + reg_tot);
    out_aux5[0] = cls_loss + kl_scale * cfg_.kl_beta * kl_val;
    out_aux5[1] = cls_loss;
    out_aux5[2] = static_cast<float>(c0) / std::max(1, B);
    out_aux5[3] = static_cast<float>(cT) / std::max(1, B);
    out_aux5[4] = static_cast<float>(seen_sum) / std::max(1, B);
  }

  void run_active_step_impl(
      const float *images, int B, const int32_t *task_ids, const int32_t *labels,
      int n_saccades, const float *eps_conn, const float *eps_actions,
      float kl_scale, float min_log_std_val, bool deterministic,
      bool apply_opt, float lr, int adam_step, float *out_aux9,
      std::map<std::string, std::vector<float>> *out_grads) {
    const int n_fix = n_saccades + 1;
    const int F = n_fix + (cfg_.transient_precue ? 1 : 0);
    const int pc_off = cfg_.transient_precue ? 1 : 0;
    const int P = cfg_.patch_size, G = cfg_.periph_grid, GG = G * G;
    const int N = cfg_.n_regions, D = cfg_.d_model, K = cfg_.steps_per_token;
    const int max_lag = graph_.max_lag, NN = N * N, T_tot = F * K;
    const int act_id = cfg_.action_mode_id();
    const int sacc_out_dim = (act_id == 2) ? GG : 2;
    const size_t patch_elems = static_cast<size_t>(P) * P * 3;
    const float inv_p = 1.0f / static_cast<float>(patch_elems);
    const float cue_search = cfg_.transient_precue ? 0.0f : 1.0f;

    float grid_xy_buf[256][2];
    if (act_id == 2) {
      const int cw = cfg_.image_size / G;
      for (int gy = 0; gy < G; ++gy) {
        const float yv = ((static_cast<float>(gy * cw) + cw * 0.5f + 0.5f) / static_cast<float>(cfg_.image_size)) * 2.0f - 1.0f;
        for (int gx = 0; gx < G; ++gx) {
          const float xv = ((static_cast<float>(gx * cw) + cw * 0.5f + 0.5f) / static_cast<float>(cfg_.image_size)) * 2.0f - 1.0f;
          grid_xy_buf[gy * G + gx][0] = xv;
          grid_xy_buf[gy * G + gx][1] = yv;
        }
      }
    }

    const float lstd_raw[2] = {h_params_[off_lstd_ + 0], h_params_[off_lstd_ + 1]};
    const float log_std_eff[2] = {
        std::max(-2.2f, std::min(-0.5f, std::max(lstd_raw[0], min_log_std_val))),
        std::max(-2.2f, std::min(-0.5f, std::max(lstd_raw[1], min_log_std_val))),
    };
    const float std_eff[2] = {std::exp(log_std_eff[0]), std::exp(log_std_eff[1])};

    ensure_workspace(B, F, /*need_bwd=*/true);
    upload_eps_conn(B, NN, eps_conn);

    // Initialize M_cur=0, y_tl=0, conn_fwd=1
    vk_detail::begin_cmd(ctx_);
    dispatch_conn_fwd(B);
    ctx_.cmd_fill(ctx_.cmd_buf, b_mcur_.buf, 0u, b_mcur_.bytes, 0u);
    ctx_.cmd_fill(ctx_.cmd_buf, b_ytl_.buf, 0u, b_ytl_.bytes, 0u);
    vk_detail::submit_and_wait(ctx_);

    const float kl_val = compute_kl_readback(NN);
    const size_t y_bnd = static_cast<size_t>(B) * N * D;
    if (h_y_fin_stage_.bytes < static_cast<size_t>(F) * y_bnd * sizeof(float)) {
      h_y_fin_stage_.create(&ctx_, static_cast<size_t>(F) * y_bnd * sizeof(float), 0u, true);
    }

    std::vector<float> pos_all(static_cast<size_t>(B) * n_fix * 2, 0.0f);
    std::vector<float> visited_flat_seq(static_cast<size_t>(B) * n_saccades * GG, 0.0f);
    std::vector<float> act_const_seq(static_cast<size_t>(B) * n_saccades * 2, 0.0f);
    std::vector<float> sq_sg_seq(static_cast<size_t>(B) * n_saccades * 2, 0.0f);
    std::vector<int32_t> act_grid_choice(static_cast<size_t>(B) * n_saccades, 0);
    std::vector<float> step_cost_seq(static_cast<size_t>(B) * n_saccades, 0.0f);
    std::vector<float> all_logits(static_cast<size_t>(B) * n_fix * cfg_.n_classes, 0.0f);
    std::vector<float> all_sacc(static_cast<size_t>(B) * n_saccades * sacc_out_dim, 0.0f);
    std::vector<float> all_vals(static_cast<size_t>(B) * n_fix, 0.0f);
    std::vector<float> vis_prev(static_cast<size_t>(B) * GG, 0.0f);
    std::vector<float> vis_now(static_cast<size_t>(B) * GG, 0.0f);

    std::vector<float> cur_pos(static_cast<size_t>(B) * 2, 0.0f);
    for (int f = 0; f < F; ++f) {
      const int search_t = f - pc_off;
      const bool is_blank = (cfg_.transient_precue && f == 0);
      if (is_blank) {
        prepare_fixation_host_inputs(f, images, B, task_ids, nullptr, 0, 1, 1.0f, true, vis_prev, vis_now);
      } else {
        for (int b = 0; b < B; ++b) {
          const float px = cur_pos[b * 2 + 0], py = cur_pos[b * 2 + 1];
          pos_all[(static_cast<size_t>(b) * n_fix + search_t) * 2 + 0] = px;
          pos_all[(static_cast<size_t>(b) * n_fix + search_t) * 2 + 1] = py;
        }
        prepare_fixation_host_inputs(f, images, B, task_ids, pos_all.data(), search_t, n_fix, cue_search, false, vis_prev, vis_now);
        if (search_t < n_saccades) {
          for (int b = 0; b < B; ++b) {
            std::copy_n(vis_now.data() + static_cast<size_t>(b) * GG, GG,
                        visited_flat_seq.data() + (static_cast<size_t>(b) * n_saccades + search_t) * GG);
          }
        }
      }
      upload_one_fixation(f, B);

      const int t0_ms = max_lag - 1 + f * K;
      vk_detail::begin_cmd(ctx_);
      copy_fixation_inputs(f, B);
      dispatch_sensory_fwd(f, B);
      for (int ks = 0; ks < K; ++ks) {
        dispatch_cort_fwd_step(B, f, ks, f * K + ks, /*save_bwd=*/false, /*save_ckpt=*/(f > 0 && ks == 0));
      }
      VkBufferCopy cp_y{
          static_cast<VkDeviceSize>(t0_ms + K) * y_bnd * sizeof(float),
          static_cast<VkDeviceSize>(f) * y_bnd * sizeof(float),
          static_cast<VkDeviceSize>(y_bnd) * sizeof(float),
      };
      ctx_.cmd_copy(ctx_.cmd_buf, b_ytl_.buf, h_y_fin_stage_.buf, 1u, &cp_y);
      vk_detail::submit_and_wait(ctx_);

      if (search_t >= 0) {
        const float *yf_b = static_cast<const float *>(h_y_fin_stage_.mapped) + static_cast<size_t>(f) * y_bnd;
        const bool need_act = (search_t < n_saccades);
        for (int b = 0; b < B; ++b) {
          const size_t bf = static_cast<size_t>(b) * n_fix + search_t;
          float *lp = all_logits.data() + bf * cfg_.n_classes;
          float *sp = need_act ? (all_sacc.data() + (static_cast<size_t>(b) * n_saccades + search_t) * sacc_out_dim) : nullptr;
          host_readouts_fwd(yf_b + static_cast<size_t>(b) * N * D, lp, sp, &all_vals[bf], true, need_act, true, nullptr, nullptr);

          if (need_act) {
            const size_t bt = static_cast<size_t>(b) * n_saccades + search_t;
            float nx = cur_pos[b * 2 + 0], ny = cur_pos[b * 2 + 1];
            if (act_id == 0) {
              float a0 = sp[0] + (deterministic ? 0.0f : (std_eff[0] * eps_actions[bt * 2 + 0]));
              float a1 = sp[1] + (deterministic ? 0.0f : (std_eff[1] * eps_actions[bt * 2 + 1]));
              act_const_seq[bt * 2 + 0] = a0; act_const_seq[bt * 2 + 1] = a1;
              step_cost_seq[bt] = a0 * a0 + a1 * a1;
              nx = std::max(-0.75f, std::min(0.75f, nx + a0));
              ny = std::max(-0.75f, std::min(0.75f, ny + a1));
            } else if (act_id == 1) {
              float u0 = sp[0] + (deterministic ? 0.0f : (std_eff[0] * eps_actions[bt * 2 + 0]));
              float u1 = sp[1] + (deterministic ? 0.0f : (std_eff[1] * eps_actions[bt * 2 + 1]));
              act_const_seq[bt * 2 + 0] = u0; act_const_seq[bt * 2 + 1] = u1;
              const float s0 = std::tanh(u0), s1 = std::tanh(u1);
              sq_sg_seq[bt * 2 + 0] = s0; sq_sg_seq[bt * 2 + 1] = s1;
              const float npx = 0.70f * s0, npy = 0.70f * s1;
              const float ax = npx - nx, ay = npy - ny;
              step_cost_seq[bt] = ax * ax + ay * ay;
              nx = npx; ny = npy;
            } else {
              float eff[256];
              float mx_e = -1e30f;
              const float *vn = vis_now.data() + static_cast<size_t>(b) * GG;
              for (int g = 0; g < GG; ++g) { eff[g] = sp[g] - 5.0f * vn[g]; if (eff[g] > mx_e) mx_e = eff[g]; }
              int chosen = 0;
              if (deterministic) {
                for (int g = 1; g < GG; ++g) if (eff[g] > eff[chosen]) chosen = g;
              } else {
                double psum = 0.0; float exps[256];
                for (int g = 0; g < GG; ++g) { exps[g] = std::exp(eff[g] - mx_e); psum += exps[g]; }
                const double target = std::min(0.999999, std::max(1e-7, static_cast<double>(eps_actions[bt]))) * psum;
                double csum = 0.0; chosen = GG - 1;
                for (int g = 0; g < GG; ++g) { csum += exps[g]; if (csum >= target) { chosen = g; break; } }
              }
              act_grid_choice[bt] = chosen;
              const float npx = grid_xy_buf[chosen][0], npy = grid_xy_buf[chosen][1];
              const float ax = npx - nx, ay = npy - ny;
              step_cost_seq[bt] = ax * ax + ay * ay;
              nx = npx; ny = npy;
            }
            cur_pos[b * 2 + 0] = nx;
            cur_pos[b * 2 + 1] = ny;
          }
        }
      }
    }

    // Photoreceptor gates, rewards, GAE & surrogate loss gradients (exact match to CpuOmp)
    const int BT = B * n_saccades;
    const float end_boost = (cfg_.n_classes > 2) ? 2.35f : 1.85f;
    const float mid_boost = (cfg_.n_classes > 2) ? 0.15f : 0.45f;
    std::vector<float> post_w(BT, 0.0f), blind_m(BT, 0.0f), ever_seen_last(B, 0.0f);
    std::vector<float> center_fov(BT, 0.0f), novel_vis(BT, 0.0f);
    std::vector<float> tmp_pat(patch_elems);
    for (int b = 0; b < B; ++b) {
      const float *img_b = images + static_cast<size_t>(b) * cfg_.image_size * cfg_.image_size * 3;
      float acc = 0.0f;
      for (int s = 0; s < n_saccades; ++s) {
        const float px = pos_all[(static_cast<size_t>(b) * n_fix + s + 1) * 2 + 0];
        const float py = pos_all[(static_cast<size_t>(b) * n_fix + s + 1) * 2 + 1];
        float fp_t = 0.0f;
        detail::extract_patch_one(img_b, cfg_.image_size, cfg_.image_size, 3, px, py, P, tmp_pat.data(), fp_t);
        double e = 0.0;
        for (size_t k = 0; k < patch_elems; ++k) e += tmp_pat[k];
        if (static_cast<float>(e) * inv_p > 0.01f) acc = 1.0f;
        post_w[static_cast<size_t>(b) * n_saccades + s] = (s == n_saccades - 1) ? (0.15f + end_boost * acc) : (0.05f + mid_boost * acc);
        blind_m[static_cast<size_t>(b) * n_saccades + s] = 1.0f - acc;
        if (s == n_saccades - 1) ever_seen_last[b] = acc;

        const int y0 = std::min(6, P), y1 = std::min(18, P), x0 = std::min(6, P), x1 = std::min(18, P);
        double ce = 0.0; int cn = 0;
        for (int yy = y0; yy < y1; ++yy)
          for (int xx = x0; xx < x1; ++xx)
            for (int ch = 0; ch < 3; ++ch) { ce += tmp_pat[(yy * P + xx) * 3 + ch]; ++cn; }
        center_fov[static_cast<size_t>(b) * n_saccades + s] =
            std::max(0.0f, std::min(1.0f, static_cast<float>(ce / std::max(1, cn)) * 8.0f));
        float min_d = 10.0f;
        for (int prev = 0; prev <= s; ++prev) {
          const float dx = std::abs(px - pos_all[(static_cast<size_t>(b) * n_fix + prev) * 2 + 0]);
          const float dy = std::abs(py - pos_all[(static_cast<size_t>(b) * n_fix + prev) * 2 + 1]);
          min_d = std::min(min_d, std::max(dx, dy));
        }
        novel_vis[static_cast<size_t>(b) * n_saccades + s] = (min_d > 0.16f) ? 1.0f : 0.0f;
      }
    }

    std::vector<float> probs_true(static_cast<size_t>(B) * n_fix, 0.0f), final_correct(B, 0.0f);
    double acc0 = 0.0, accT = 0.0, seen_sum = 0.0, rew_tot = 0.0;
    for (int b = 0; b < B; ++b) {
      const int lbl_b = labels[b];
      seen_sum += ever_seen_last[b];
      for (int t = 0; t < n_fix; ++t) {
        const float *lp = all_logits.data() + (static_cast<size_t>(b) * n_fix + t) * cfg_.n_classes;
        float mx = lp[0]; int am = 0;
        for (int c = 1; c < cfg_.n_classes; ++c) if (lp[c] > mx) { mx = lp[c]; am = c; }
        double se = 0.0;
        for (int c = 0; c < cfg_.n_classes; ++c) se += std::exp(lp[c] - mx);
        probs_true[static_cast<size_t>(b) * n_fix + t] = std::exp(lp[lbl_b] - mx) / static_cast<float>(se + 1e-12);
        if (t == 0 && am == lbl_b) acc0 += 1.0;
        if (t == n_fix - 1 && am == lbl_b) { final_correct[b] = 1.0f; accT += 1.0; }
      }
    }

    std::vector<float> rewards(BT, 0.0f), vals_pre(BT, 0.0f), vals_boot(B, 0.0f);
    for (int b = 0; b < B; ++b) {
      vals_boot[b] = all_vals[static_cast<size_t>(b) * n_fix + n_saccades];
      for (int s = 0; s < n_saccades; ++s) {
        const size_t bt = static_cast<size_t>(b) * n_saccades + s;
        const size_t bf = static_cast<size_t>(b) * n_fix + s;
        vals_pre[bt] = all_vals[bf];
        const float ig = probs_true[bf + 1] - probs_true[bf];
        float r = cfg_.info_reward * ig + cfg_.foveate_reward * (center_fov[bt] * novel_vis[bt]) - cfg_.step_cost * step_cost_seq[bt];
        if (s == n_saccades - 1) {
          const float ts = (2.0f * probs_true[static_cast<size_t>(b) * n_fix + n_saccades] - 1.0f) +
                           0.35f * (2.0f * final_correct[b] - 1.0f) * ever_seen_last[b];
          r += cfg_.term_reward * ts;
        }
        rewards[bt] = r; rew_tot += r;
      }
    }

    std::vector<float> norm_adv_bt(BT, 0.0f), v_targets_bt(BT, 0.0f);
    detail::calculate_gae_cpp(rewards.data(), vals_pre.data(), vals_boot.data(), B, n_saccades,
                              cfg_.gamma, cfg_.gae_lam, norm_adv_bt.data(), v_targets_bt.data());

    double pw_sum = 0.0; for (float v : post_w) pw_sum += v;
    const float inv_pw_sum = 1.0f / (static_cast<float>(pw_sum) + 1e-6f);
    const float breg0_coeff = 0.02f / static_cast<float>(B * cfg_.n_classes);
    const float bregp_coeff = 0.02f / static_cast<float>(BT * cfg_.n_classes);
    const float inv_bt = 1.0f / static_cast<float>(BT);

    std::vector<float> d_logits_all(all_logits.size(), 0.0f);
    std::vector<float> d_sacc_all(all_sacc.size(), 0.0f);
    std::vector<float> d_vals_all(all_vals.size(), 0.0f);
    double cls_tot = 0.0, pol_tot = 0.0, val_tot = 0.0, ent_tot = 0.0;
    float g_lstd_total[2] = {0.0f, 0.0f};
    const float pi2_log = std::log(2.0f * 3.14159265358979323846f);
    const float lstd_cl0 = std::max(-2.2f, std::min(-0.5f, std::max(lstd_raw[0], min_log_std_val)));
    const float lstd_cl1 = std::max(-2.2f, std::min(-0.5f, std::max(lstd_raw[1], min_log_std_val)));
    const bool active_l0 = (lstd_raw[0] >= min_log_std_val) && (lstd_raw[0] >= -2.2f && lstd_raw[0] <= -0.5f);
    const bool active_l1 = (lstd_raw[1] >= min_log_std_val) && (lstd_raw[1] >= -2.2f && lstd_raw[1] <= -0.5f);
    const float st0 = std::exp(lstd_cl0), st1 = std::exp(lstd_cl1);

    for (int b = 0; b < B; ++b) {
      const int lbl_b = labels[b];
      for (int t = 0; t < n_fix; ++t) {
        const size_t bf = static_cast<size_t>(b) * n_fix + t;
        const float *lp = all_logits.data() + bf * cfg_.n_classes;
        float *dlp = d_logits_all.data() + bf * cfg_.n_classes;
        float mx = lp[0]; for (int c = 1; c < cfg_.n_classes; ++c) mx = std::max(mx, lp[c]);
        float probs[32]; double se = 0.0;
        for (int c = 0; c < cfg_.n_classes; ++c) { probs[c] = std::exp(lp[c] - mx); se += probs[c]; }
        const float inv_se = 1.0f / static_cast<float>(se + 1e-12);
        for (int c = 0; c < cfg_.n_classes; ++c) probs[c] *= inv_se;

        if (t == 0) {
          for (int c = 0; c < cfg_.n_classes; ++c) {
            cls_tot += breg0_coeff * lp[c] * lp[c];
            dlp[c] += 2.0f * breg0_coeff * lp[c];
          }
        } else {
          const int s = t - 1;
          const float w = post_w[static_cast<size_t>(b) * n_saccades + s];
          const float bm = blind_m[static_cast<size_t>(b) * n_saccades + s];
          cls_tot += static_cast<double>(w) * inv_pw_sum * (std::log(static_cast<float>(se) + 1e-12f) + mx - lp[lbl_b]);
          for (int c = 0; c < cfg_.n_classes; ++c) {
            cls_tot += bregp_coeff * bm * lp[c] * lp[c];
            dlp[c] += w * inv_pw_sum * (probs[c] - (c == lbl_b ? 1.0f : 0.0f)) + 2.0f * bregp_coeff * bm * lp[c];
          }
        }

        if (t < n_saccades) {
          const size_t bt = static_cast<size_t>(b) * n_saccades + t;
          const float adv = norm_adv_bt[bt];
          const float vdiff = all_vals[bf] - v_targets_bt[bt];
          val_tot += 0.5 * inv_bt * vdiff * vdiff;
          d_vals_all[bf] = cfg_.val_coef * inv_bt * vdiff;
          if (act_id == 2) {
            const float *so = all_sacc.data() + bt * GG, *vis = visited_flat_seq.data() + bt * GG;
            float *dso = d_sacc_all.data() + bt * GG;
            float eff[256], p_pi[256], mx_e = -1e30f;
            for (int g = 0; g < GG; ++g) { eff[g] = so[g] - 5.0f * vis[g]; if (eff[g] > mx_e) mx_e = eff[g]; }
            double se_g = 0.0;
            for (int g = 0; g < GG; ++g) { p_pi[g] = std::exp(eff[g] - mx_e); se_g += p_pi[g]; }
            const float inv_sg = 1.0f / static_cast<float>(se_g + 1e-12);
            const float lse_g = mx_e + std::log(static_cast<float>(se_g) + 1e-12f);
            const int ch = act_grid_choice[bt];
            pol_tot += -inv_bt * adv * (eff[ch] - lse_g);
            double H_g = 0.0;
            for (int g = 0; g < GG; ++g) { p_pi[g] *= inv_sg; H_g += -p_pi[g] * (eff[g] - lse_g); }
            ent_tot += inv_bt * H_g;
            for (int g = 0; g < GG; ++g) {
              dso[g] = -cfg_.pol_coef * inv_bt * adv * ((g == ch ? 1.0f : 0.0f) - p_pi[g]) -
                       cfg_.ent_coef * inv_bt * (-p_pi[g] * ((eff[g] - lse_g) + static_cast<float>(H_g)));
            }
          } else {
            const float *mu = all_sacc.data() + bt * 2, *ac = act_const_seq.data() + bt * 2;
            float *dso = d_sacc_all.data() + bt * 2;
            const float z0 = (ac[0] - mu[0]) / st0, z1 = (ac[1] - mu[1]) / st1;
            const float lp = -0.5f * ((z0 * z0 + 2.0f * lstd_cl0 + pi2_log) + (z1 * z1 + 2.0f * lstd_cl1 + pi2_log));
            pol_tot += -inv_bt * adv * lp;
            if (act_id == 1) {
              const float sx = sq_sg_seq[bt * 2 + 0], sy = sq_sg_seq[bt * 2 + 1];
              pol_tot += inv_bt * adv * (std::log(1.0f - sx * sx + 1e-5f) + std::log(1.0f - sy * sy + 1e-5f));
            }
            dso[0] = cfg_.pol_coef * (-inv_bt * adv * (z0 / st0));
            dso[1] = cfg_.pol_coef * (-inv_bt * adv * (z1 / st1));
            if (active_l0) g_lstd_total[0] += cfg_.pol_coef * (-inv_bt * adv * (z0 * z0 - 1.0f));
            if (active_l1) g_lstd_total[1] += cfg_.pol_coef * (-inv_bt * adv * (z1 * z1 - 1.0f));
          }
        }
      }
    }
    if (act_id != 2) {
      const float half_1plog2pi = 0.5f * (1.0f + pi2_log);
      ent_tot = (lstd_cl0 + half_1plog2pi) + (lstd_cl1 + half_1plog2pi);
      if (active_l0) g_lstd_total[0] -= cfg_.ent_coef;
      if (active_l1) g_lstd_total[1] -= cfg_.ent_coef;
    }

    std::vector<float> dy_seeds(static_cast<size_t>(F) * y_bnd, 0.0f);
    std::vector<float> ro_grads(layout_.total_grad_floats - goff_haw_, 0.0f);
    if (goff_lstd_ != 0xFFFFFFFFu) {
      ro_grads[goff_lstd_ - goff_haw_ + 0] += g_lstd_total[0];
      ro_grads[goff_lstd_ - goff_haw_ + 1] += g_lstd_total[1];
    }

    const float *yfin_all = static_cast<const float *>(h_y_fin_stage_.mapped);
    for (int f = F - 1; f >= 0; --f) {
      const int search_t = f - pc_off;
      if (search_t >= 0) {
        const float *yf_b = yfin_all + static_cast<size_t>(f) * y_bnd;
        float *dy_b = dy_seeds.data() + static_cast<size_t>(f) * y_bnd;
        const bool need_act = (search_t < n_saccades);
        for (int b = 0; b < B; ++b) {
          const size_t bf = static_cast<size_t>(b) * n_fix + search_t;
          const size_t bt = static_cast<size_t>(b) * n_saccades + search_t;
          host_readouts_bwd_acc(yf_b + static_cast<size_t>(b) * N * D,
                                d_logits_all.data() + bf * cfg_.n_classes,
                                need_act ? (d_sacc_all.data() + bt * sacc_out_dim) : nullptr,
                                &d_vals_all[bf], true, need_act, true, ro_grads,
                                dy_b + static_cast<size_t>(b) * N * D);
        }
      }
    }
    if (h_dy_seed_stage_.bytes < static_cast<size_t>(F) * y_bnd * sizeof(float)) {
      h_dy_seed_stage_.create(&ctx_, static_cast<size_t>(F) * y_bnd * sizeof(float), 0u, true);
    }
    std::memcpy(h_dy_seed_stage_.mapped, dy_seeds.data(), dy_seeds.size() * sizeof(float));

    // Single Backward + Adam command buffer across F-1..0
    vk_detail::begin_cmd(ctx_);
    ctx_.cmd_fill(ctx_.cmd_buf, b_grads_.buf, 0u, b_grads_.bytes, 0u);
    ctx_.cmd_fill(ctx_.cmd_buf, b_sens_bg_.buf, 0u, b_sens_bg_.bytes, 0u);
    ctx_.cmd_fill(ctx_.cmd_buf, b_dcep_.buf, 0u, b_dcep_.bytes, 0u);
    ctx_.cmd_fill(ctx_.cmd_buf, b_dx_tl_.buf, 0u, b_dx_tl_.bytes, 0u);
    ctx_.cmd_fill(ctx_.cmd_buf, b_dm_cur_.buf, 0u, b_dm_cur_.bytes, 0u);
    vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

    for (int f = F - 1; f >= 0; --f) {
      copy_fixation_inputs(f, B);
      dispatch_sensory_fwd(f, B);
      VkBufferCopy cp_dy{static_cast<VkDeviceSize>(f) * y_bnd * sizeof(float), 0u, static_cast<VkDeviceSize>(y_bnd) * sizeof(float)};
      ctx_.cmd_copy(ctx_.cmd_buf, h_dy_seed_stage_.buf, b_dy_seed_.buf, 1u, &cp_dy);
      vk_detail::cmd_barrier_all(ctx_, ctx_.cmd_buf);

      dispatch_cort_bwd_fixation(B, f, K, T_tot);
      dispatch_sensory_bwd(f, B);
    }
    finish_backward_and_opt(B, kl_scale, apply_opt, lr, adam_step, ro_grads, out_grads);

    const float cls_loss = static_cast<float>(cls_tot);
    const float pol_loss = static_cast<float>(pol_tot);
    const float val_loss = static_cast<float>(val_tot);
    const float kl_loss = kl_scale * cfg_.kl_beta * kl_val;
    const float total_loss = cls_loss + cfg_.pol_coef * pol_loss + cfg_.val_coef * val_loss -
                             cfg_.ent_coef * static_cast<float>(ent_tot) + kl_loss;
    out_aux9[0] = total_loss;
    out_aux9[1] = cls_loss;
    out_aux9[2] = pol_loss;
    out_aux9[3] = val_loss;
    out_aux9[4] = kl_val;
    out_aux9[5] = static_cast<float>(acc0 / std::max(1, B));
    out_aux9[6] = static_cast<float>(accT / std::max(1, B));
    out_aux9[7] = static_cast<float>(seen_sum / std::max(1, B));
    out_aux9[8] = static_cast<float>(rew_tot / std::max(1, B));
  }

  VisualSearchConfig cfg_;
  ParamLayout layout_;
  detail::PrecomputedGraph graph_;
  vk::VkCtx ctx_;
  std::string family_, dev_name_;
  std::vector<float> h_params_;

  std::vector<float> h_ep_f_buf_, h_patch_buf_, h_perin_buf_;
  uint32_t per_in_stride_ = 0u, fov_stride_ = 0u, per_work_stride_ = 0u, sens_stride_ = 0u;
  uint32_t nnz_in_ = 0u, nnz_out_ = 0u;
  int alloc_B_ = 0, alloc_F_ = 0;
  bool alloc_bwd_ = false;

  uint32_t off_wq_ = 0, off_wk_ = 0, off_wv_ = 0, off_wy_ = 0, off_lng_ = 0, off_lnb_ = 0;
  uint32_t off_cmu_ = 0, off_clv_ = 0;
  uint32_t off_fc1w_ = 0, off_fc1b_ = 0, off_fc2w_ = 0, off_fc2b_ = 0;
  uint32_t off_fow_ = 0, off_fob_ = 0, off_flng_ = 0, off_flnb_ = 0;
  uint32_t off_pcw_ = 0, off_pcb_ = 0, off_pow_ = 0, off_pob_ = 0, off_plng_ = 0, off_plnb_ = 0;
  uint32_t off_pew_ = 0, off_peb_ = 0, off_te_ = 0;
  uint32_t off_haw_ = 0, off_hab_ = 0, off_hsw_ = 0, off_hsb_ = 0, off_lstd_ = 0, off_hvw_ = 0, off_hvb_ = 0;
  uint32_t off_cfw_ = 0, off_cfb_ = 0, off_cpw_ = 0, off_cpb_ = 0, off_hpw_ = 0, off_hpb_ = 0;

  uint32_t goff_wq_ = 0xFFFFFFFFu, goff_wk_ = 0xFFFFFFFFu, goff_wv_ = 0xFFFFFFFFu, goff_wy_ = 0xFFFFFFFFu;
  uint32_t goff_cmu_ = 0xFFFFFFFFu, goff_clv_ = 0xFFFFFFFFu;
  uint32_t goff_fc1w_ = 0xFFFFFFFFu, goff_fc1b_ = 0xFFFFFFFFu, goff_fc2w_ = 0xFFFFFFFFu, goff_fc2b_ = 0xFFFFFFFFu;
  uint32_t goff_haw_ = 0xFFFFFFFFu, goff_hab_ = 0xFFFFFFFFu, goff_hsw_ = 0xFFFFFFFFu, goff_hsb_ = 0xFFFFFFFFu;
  uint32_t goff_lstd_ = 0xFFFFFFFFu, goff_hvw_ = 0xFFFFFFFFu, goff_hvb_ = 0xFFFFFFFFu;
  uint32_t goff_hpw_ = 0xFFFFFFFFu, goff_hpb_ = 0xFFFFFFFFu;

  uint32_t sgoff_fow_ = 0, sgoff_fob_ = 0, sgoff_flng_ = 0, sgoff_flnb_ = 0, sgoff_cfw_ = 0, sgoff_cfb_ = 0;
  uint32_t sgoff_pew_ = 0, sgoff_peb_ = 0, sgoff_pcw_ = 0, sgoff_pcb_ = 0, sgoff_pow_ = 0, sgoff_pob_ = 0;
  uint32_t sgoff_plng_ = 0, sgoff_plnb_ = 0, sgoff_cpw_ = 0, sgoff_cpb_ = 0, sgoff_te_ = 0;
  std::map<std::string, uint32_t> sb_by_name_;

  vk::VkBuf b_stage_, b_ro_stage_, h_y_fin_stage_, h_dy_seed_stage_, b_dummy_;
  vk::VkBuf b_params_, b_grads_, b_madam_, b_vadam_, b_norm_part_, b_slot_meta_;
  vk::VkBuf b_graph_f_, b_kl_vec_, b_ah_, b_ll_, b_cort_u_;
  vk::VkBuf b_eps_conn_, b_cep_, b_zconn_, b_dcep_;
  vk::VkBuf b_ep_f_all_, b_ep_f_fix_, b_patches_all_, b_per_in_all_, b_per_in_fix_;
  vk::VkBuf b_c1_y_, b_mp_y_, b_mp_win_, b_c2_y_, b_fov_wk_, b_fov_out_, b_per_wk_, b_core_in_;
  vk::VkBuf b_dc2_y_, b_dmp_y_, b_dc1_y_, b_conv_scr_, b_dgain_b_, b_sens_bg_, b_d_core_in_;
  vk::VkBuf b_dx_tl_, b_dy_seed_, b_dm_cur_, b_m_ckpts_, b_m_fix_, b_ytl_, b_mcur_, b_cort_wk_;

  vk::VkPipe p_conn_, p_conv_, p_mp_, p_fov_, p_per_, p_cp1_, p_cmu_, p_cwy_, p_cbwy_, p_cbms_, p_cbqkv_, p_cwg_, p_opt_;
  VkDescriptorSet ds_conn_{nullptr}, ds_conv1_{nullptr}, ds_conv2_{nullptr}, ds_mp_{nullptr};
  VkDescriptorSet ds_fov_{nullptr}, ds_fov_td_{nullptr}, ds_per_{nullptr};
  VkDescriptorSet ds_cp1_{nullptr}, ds_cmu_{nullptr}, ds_cwy_{nullptr}, ds_cbwy_{nullptr};
  VkDescriptorSet ds_cbms_{nullptr}, ds_cbqkv_{nullptr}, ds_cwg_{nullptr}, ds_opt_{nullptr};
};

}  // namespace tvb::trn
