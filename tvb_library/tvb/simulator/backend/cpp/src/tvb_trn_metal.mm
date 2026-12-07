// Standalone Apple Metal Compute Backend (`metal`) for Differentiable Brain-IR.
// Implements:
//   - Device enumeration & per-device cached MTLLibrary / MTLComputePipelineState
//   - IR ops verification (`verify_ir_ops_metal`)
//   - Standalone cortical scan benchmark (`benchmark_scan_metal`)
//   - Persistent TVB CompiledNetwork IR session (`MetalCtMhsaSession`)
//   - Full two-stage zero-JAX Visual Search trainer (`MetalVisualSearchTrainer`)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "tvb_trn_ir.hpp"
#include "tvb_trn_metal.hpp"
#include "tvb_trn_mtl_shaders.hpp"
#include "tvb_trn_vsearch_host.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tvb::trn {

namespace mtl_detail {

inline std::string ns_to_std(NSString *s) {
  if (!s) return {};
  const char *cstr = [s UTF8String];
  return cstr ? std::string(cstr) : std::string();
}

template <typename Fn>
inline void with_arp(Fn &&fn) {
  std::exception_ptr eptr = nullptr;
  @autoreleasepool {
    try {
      fn();
    } catch (...) {
      eptr = std::current_exception();
    }
  }
  if (eptr) std::rethrow_exception(eptr);
}

struct CopyPC {
  uint32_t src_off;
  uint32_t dst_off;
  uint32_t count;
};

struct MtlSharedPipelines {
  id<MTLLibrary> lib = nil;
  id<MTLComputePipelineState> p_zero = nil;
  id<MTLComputePipelineState> p_copy = nil;
  id<MTLComputePipelineState> p_ir_ops = nil;
  id<MTLComputePipelineState> p_conn = nil;
  id<MTLComputePipelineState> p_conv = nil;
  id<MTLComputePipelineState> p_mp = nil;
  id<MTLComputePipelineState> p_fov = nil;
  id<MTLComputePipelineState> p_per = nil;
  id<MTLComputePipelineState> p_cp1 = nil;
  id<MTLComputePipelineState> p_cmu = nil;
  id<MTLComputePipelineState> p_cwy = nil;
  id<MTLComputePipelineState> p_cbwy = nil;
  id<MTLComputePipelineState> p_cbms = nil;
  id<MTLComputePipelineState> p_cbqkv = nil;
  id<MTLComputePipelineState> p_cwg = nil;
  id<MTLComputePipelineState> p_opt = nil;
};

inline id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
  id<MTLFunction> fn = [lib newFunctionWithName:name];
  if (!fn) {
    throw std::runtime_error("Metal kernel not found: " + ns_to_std(name));
  }
  NSError *err = nil;
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso) {
    std::string msg = err ? ns_to_std([err localizedDescription]) : "unknown error";
    throw std::runtime_error("Metal pipeline creation failed for " + ns_to_std(name) + ": " + msg);
  }
  return pso;
}

inline std::shared_ptr<MtlSharedPipelines> get_or_compile_pipelines(id<MTLDevice> dev) {
  static std::mutex mu;
  static std::map<uint64_t, std::shared_ptr<MtlSharedPipelines>> cache;

  const uint64_t reg_id = static_cast<uint64_t>([dev registryID]);
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache.find(reg_id);
  if (it != cache.end()) return it->second;

  std::shared_ptr<MtlSharedPipelines> out;
  with_arp([&]() {
    auto sp = std::make_shared<MtlSharedPipelines>();
    NSString *src = [NSString stringWithUTF8String:mtl_src::k_tvb_trn_msl_source];
    if (!src) {
      throw std::runtime_error("Failed to create NSString from Metal shader source");
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
    if (@available(macOS 15.0, *)) {
      opts.mathMode = MTLMathModeSafe;
      opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
#else
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
#endif
    NSError *err = nil;
    sp->lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!sp->lib) {
      std::string msg = err ? ns_to_std([err localizedDescription]) : "unknown compile error";
      throw std::runtime_error("Metal shader compilation failed: " + msg);
    }

    sp->p_zero  = make_pso(dev, sp->lib, @"zero_words");
    sp->p_copy  = make_pso(dev, sp->lib, @"copy_words");
    sp->p_ir_ops = make_pso(dev, sp->lib, @"ir_ops_test");
    sp->p_conn  = make_pso(dev, sp->lib, @"conn_kl");
    sp->p_conv  = make_pso(dev, sp->lib, @"conv2d_3x3");
    sp->p_mp    = make_pso(dev, sp->lib, @"maxpool2x2");
    sp->p_fov   = make_pso(dev, sp->lib, @"fovea_pool_ln");
    sp->p_per   = make_pso(dev, sp->lib, @"periph_scatter");
    sp->p_cp1   = make_pso(dev, sp->lib, @"cort_step_part1");
    sp->p_cmu   = make_pso(dev, sp->lib, @"cort_m_update");
    sp->p_cwy   = make_pso(dev, sp->lib, @"cort_wy_ln");
    sp->p_cbwy  = make_pso(dev, sp->lib, @"cort_bwd_wy_ln");
    sp->p_cbms  = make_pso(dev, sp->lib, @"cort_bwd_m_step");
    sp->p_cbqkv = make_pso(dev, sp->lib, @"cort_bwd_qkv_couple");
    sp->p_cwg   = make_pso(dev, sp->lib, @"cort_weight_grad");
    sp->p_opt   = make_pso(dev, sp->lib, @"grad_reduce_adamw");

    cache[reg_id] = sp;
    out = sp;
  });
  return out;
}

inline std::vector<id<MTLDevice>> all_metal_devices() {
  std::vector<id<MTLDevice>> out;
  NSArray<id<MTLDevice>> *arr = MTLCopyAllDevices();
  for (id<MTLDevice> d in arr) {
    if (d) out.push_back(d);
  }
  if (out.empty()) {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (d) out.push_back(d);
  }
  return out;
}

inline int select_metal_device(const std::vector<id<MTLDevice>> &devs, int ordinal) {
  if (devs.empty()) {
    throw std::runtime_error("No Apple Metal compute devices found");
  }
  if (ordinal >= 0) {
    if (ordinal >= static_cast<int>(devs.size())) {
      throw std::invalid_argument("Invalid Metal device ordinal " + std::to_string(ordinal) +
                                  " (found " + std::to_string(devs.size()) + ")");
    }
    return ordinal;
  }
  id<MTLDevice> sys_def = MTLCreateSystemDefaultDevice();
  if (sys_def) {
    const uint64_t def_id = static_cast<uint64_t>([sys_def registryID]);
    for (size_t i = 0; i < devs.size(); ++i) {
      if (static_cast<uint64_t>([devs[i] registryID]) == def_id) {
        return static_cast<int>(i);
      }
    }
  }
  for (size_t i = 0; i < devs.size(); ++i) {
    if (![devs[i] isLowPower]) {
      return static_cast<int>(i);
    }
  }
  return 0;
}

struct MtlBuf {
  id<MTLBuffer> buf = nil;
  size_t bytes = 0;

  void create(id<MTLDevice> dev, size_t nbytes, bool zero_init = false) {
    const size_t sz = std::max<size_t>(64u, (nbytes + 15u) & ~size_t(15u));
    if (buf == nil || bytes < sz) {
      id<MTLBuffer> next = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
      if (!next) {
        throw std::runtime_error("Metal buffer allocation failed (" + std::to_string(sz) + " bytes)");
      }
      buf = next;
      bytes = sz;
    }
    if (zero_init) {
      std::memset([buf contents], 0, bytes);
    }
  }

  void *ptr() const { return [buf contents]; }
  float *f32() const { return static_cast<float *>([buf contents]); }
  uint32_t *u32() const { return static_cast<uint32_t *>([buf contents]); }

  void zero_host() const {
    if (buf && bytes > 0u) std::memset([buf contents], 0, bytes);
  }

  void upload(const void *src, size_t nbytes, size_t dst_byte_off = 0) const {
    if (nbytes == 0u) return;
    if (!buf || !src || dst_byte_off + nbytes > bytes) {
      throw std::runtime_error("Metal MtlBuf::upload out of bounds or null");
    }
    std::memcpy(static_cast<uint8_t *>([buf contents]) + dst_byte_off, src, nbytes);
  }

  void download(void *dst, size_t nbytes, size_t src_byte_off = 0) const {
    if (nbytes == 0u) return;
    if (!buf || !dst || src_byte_off + nbytes > bytes) {
      throw std::runtime_error("Metal MtlBuf::download out of bounds or null");
    }
    std::memcpy(dst, static_cast<const uint8_t *>([buf contents]) + src_byte_off, nbytes);
  }
};

struct MtlCtx {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  std::shared_ptr<MtlSharedPipelines> pipes;
  int dev_ordinal = 0;
  std::string dev_name;

  void init(int ordinal = -1) {
    with_arp([&]() {
      auto devs = all_metal_devices();
      const int chosen = select_metal_device(devs, ordinal);
      dev = devs[static_cast<size_t>(chosen)];
      dev_ordinal = chosen;
      dev_name = ns_to_std([dev name]);
      queue = [dev newCommandQueue];
      if (!queue) {
        throw std::runtime_error("Failed to create Metal command queue on " + dev_name);
      }
      pipes = get_or_compile_pipelines(dev);
    });
  }
};

inline std::pair<id<MTLCommandBuffer>, id<MTLComputeCommandEncoder>>
begin_cb_and_enc(id<MTLCommandQueue> queue, const char *ctx_label) {
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  if (!cb) {
    throw std::runtime_error(std::string(ctx_label) + ": Metal commandBuffer creation failed");
  }
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  if (!enc) {
    throw std::runtime_error(std::string(ctx_label) + ": Metal computeCommandEncoder creation failed");
  }
  return {cb, enc};
}

inline void check_cb_completed(id<MTLCommandBuffer> cb, const char *ctx_label) {
  if ([cb status] != MTLCommandBufferStatusCompleted) {
    NSError *err = [cb error];
    std::string msg = err ? ns_to_std([err localizedDescription]) : "command buffer did not complete";
    throw std::runtime_error(std::string(ctx_label) + ": Metal execution failed: " + msg);
  }
}

template <size_t NBuf, typename PC>
inline void encode_dispatch(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    const std::array<const MtlBuf *, NBuf> &bufs,
    const std::array<size_t, NBuf> &byte_offs,
    const PC &pc,
    uint32_t n_wg,
    uint32_t tg_size) {
  if (n_wg == 0u) return;
  [enc setComputePipelineState:pso];
  for (size_t i = 0; i < NBuf; ++i) {
    [enc setBuffer:bufs[i]->buf offset:static_cast<NSUInteger>(byte_offs[i]) atIndex:static_cast<NSUInteger>(i)];
  }
  [enc setBytes:&pc length:sizeof(PC) atIndex:15];
  [enc dispatchThreadgroups:MTLSizeMake(n_wg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
}

template <size_t NBuf, typename PC>
inline void encode_dispatch(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    const std::array<const MtlBuf *, NBuf> &bufs,
    const PC &pc,
    uint32_t n_wg,
    uint32_t tg_size) {
  std::array<size_t, NBuf> offs{};
  offs.fill(0u);
  encode_dispatch(enc, pso, bufs, offs, pc, n_wg, tg_size);
}

inline void encode_zero_words(
    id<MTLComputeCommandEncoder> enc,
    const MtlSharedPipelines &pipes,
    const MtlBuf &dst,
    uint32_t word_count) {
  if (word_count == 0u) return;
  const uint32_t n_wg = (word_count + 255u) / 256u;
  [enc setComputePipelineState:pipes.p_zero];
  [enc setBuffer:dst.buf offset:0 atIndex:0];
  [enc setBytes:&word_count length:sizeof(word_count) atIndex:15];
  [enc dispatchThreadgroups:MTLSizeMake(n_wg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

inline void encode_copy_words(
    id<MTLComputeCommandEncoder> enc,
    const MtlSharedPipelines &pipes,
    const MtlBuf &src,
    uint32_t src_word_off,
    const MtlBuf &dst,
    uint32_t dst_word_off,
    uint32_t word_count) {
  if (word_count == 0u) return;
  CopyPC pc{src_word_off, dst_word_off, word_count};
  const uint32_t n_wg = (word_count + 255u) / 256u;
  encode_dispatch<2>(enc, pipes.p_copy, {&src, &dst}, pc, n_wg, 256u);
}

}  // namespace mtl_detail

// ---------------------------------------------------------------------------
// 0. Device Enumeration & Info
// ---------------------------------------------------------------------------
std::vector<MetalDeviceSummary> enumerate_metal_devices() {
  std::vector<MetalDeviceSummary> out;
  mtl_detail::with_arp([&]() {
    auto devs = mtl_detail::all_metal_devices();
    for (size_t i = 0; i < devs.size(); ++i) {
      id<MTLDevice> d = devs[i];
      MetalDeviceSummary s;
      s.ordinal = static_cast<int>(i);
      s.name = mtl_detail::ns_to_std([d name]);
      if (@available(macOS 10.15, *)) {
        s.kind = [d hasUnifiedMemory] ? "igpu" : "gpu";
      } else {
        s.kind = [d isLowPower] ? "igpu" : "gpu";
      }
      const size_t total = static_cast<size_t>([d recommendedMaxWorkingSetSize]);
      const size_t used = static_cast<size_t>([d currentAllocatedSize]);
      s.mem_total = total;
      s.mem_free = (total > used) ? (total - used) : 0u;
      out.push_back(std::move(s));
    }
  });
  return out;
}

std::string metal_device_description(int ordinal) {
  std::string out;
  mtl_detail::with_arp([&]() {
    auto devs = mtl_detail::all_metal_devices();
    const int chosen = mtl_detail::select_metal_device(devs, ordinal);
    out = mtl_detail::ns_to_std([devs[static_cast<size_t>(chosen)] name]);
  });
  return out;
}

// ---------------------------------------------------------------------------
// 1. IR ops verification on Metal (`verify_ir_ops("metal")`)
// ---------------------------------------------------------------------------
IrOpsVerifyResult verify_ir_ops_metal(int ordinal) {
  IrOpsVerifyResult res;
  mtl_detail::with_arp([&]() {
    mtl_detail::MtlCtx ctx;
    ctx.init(ordinal);
    res.dev_name = ctx.dev_name;

    const uint32_t M = 8, K = 32, N = 16;
    std::mt19937 rng(2026);
    std::normal_distribution<float> n01(0.0f, 0.75f);
    std::vector<float> h_a(M * K), h_b(M * K), h_matb(K * N), h_g(K), h_bt(K);
    for (float &v : h_a) v = n01(rng);
    for (float &v : h_b) v = n01(rng);
    for (float &v : h_matb) v = n01(rng);
    for (float &v : h_g) v = 1.0f + 0.1f * n01(rng);
    for (float &v : h_bt) v = 0.1f * n01(rng);

    mtl_detail::MtlBuf ba, bb, bmb, bout, bg, bbt;
    ba.create(ctx.dev, h_a.size() * sizeof(float));
    bb.create(ctx.dev, h_b.size() * sizeof(float));
    bmb.create(ctx.dev, h_matb.size() * sizeof(float));
    bout.create(ctx.dev, std::max(M * K, M * N) * sizeof(float));
    bg.create(ctx.dev, h_g.size() * sizeof(float));
    bbt.create(ctx.dev, h_bt.size() * sizeof(float));

    ba.upload(h_a.data(), h_a.size() * sizeof(float));
    bb.upload(h_b.data(), h_b.size() * sizeof(float));
    bmb.upload(h_matb.data(), h_matb.size() * sizeof(float));
    bg.upload(h_g.data(), h_g.size() * sizeof(float));
    bbt.upload(h_bt.data(), h_bt.size() * sizeof(float));

    struct IrOpsPC { uint32_t mode, M, K, N; float eps; } pc{0u, M, K, N, 1e-5f};
    auto run_mode = [&](uint32_t m, uint32_t wgx, const mtl_detail::MtlBuf &rhs) {
      mtl_detail::with_arp([&]() {
        pc.mode = m;
        auto [cb, enc] = mtl_detail::begin_cb_and_enc(ctx.queue, "verify_ir_ops_metal");
        mtl_detail::encode_dispatch<5>(enc, ctx.pipes->p_ir_ops, {&ba, &rhs, &bout, &bg, &bbt}, pc, wgx, 64u);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        mtl_detail::check_cb_completed(cb, "verify_ir_ops_metal");
      });
    };

    const uint32_t n_elem = M * K;
    const uint32_t wgx_e = (n_elem + 63u) / 64u;
    const float *outp = bout.f32();

    run_mode(0u, wgx_e, bb);
    for (uint32_t i = 0; i < n_elem; ++i) res.max_add_err = std::max(res.max_add_err, std::abs(outp[i] - (h_a[i] + h_b[i])));

    run_mode(1u, wgx_e, bb);
    for (uint32_t i = 0; i < n_elem; ++i) res.max_mul_err = std::max(res.max_mul_err, std::abs(outp[i] - (h_a[i] * h_b[i])));

    run_mode(2u, wgx_e, bb);
    for (uint32_t i = 0; i < n_elem; ++i) res.max_tanh_err = std::max(res.max_tanh_err, std::abs(outp[i] - std::tanh(h_a[i])));

    run_mode(3u, wgx_e, bb);
    for (uint32_t i = 0; i < n_elem; ++i) {
      const float ref = h_a[i] / (1.0f + std::exp(-h_a[i]));
      res.max_silu_err = std::max(res.max_silu_err, std::abs(outp[i] - ref));
    }

    run_mode(4u, M, bb);
    std::vector<float> ref_ln(K);
    for (uint32_t r = 0; r < M; ++r) {
      vsearch_host::ln_fwd(h_a.data() + r * K, h_g.data(), h_bt.data(), ref_ln.data(), nullptr, nullptr, static_cast<int>(K), 1e-5f);
      for (uint32_t k = 0; k < K; ++k) res.max_ln_err = std::max(res.max_ln_err, std::abs(outp[r * K + k] - ref_ln[k]));
    }

    run_mode(5u, (M * N + 63u) / 64u, bmb);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < K; ++k) acc += h_a[m * K + k] * h_matb[k * N + n];
        res.max_matmul_err = std::max(res.max_matmul_err, std::abs(outp[m * N + n] - acc));
      }
    }
  });
  return res;
}

// ---------------------------------------------------------------------------
// 2. Standalone CT-MHSA Scan Benchmark on Metal (`benchmark_scan_metal`)
// ---------------------------------------------------------------------------
void benchmark_scan_metal(
    int K, int B, int N, int H, int dk, int dv,
    int act_kind, bool delta_rule, bool norm_kq,
    const float *k_in, const float *q_in, const float *v_in,
    const float *A_hdk, const float *lam_n, const float *leak_n,
    const float *M0, const float *do_all, const float *ds_all,
    float *o_out, float *s_out, float *M_last,
    float *dk_in, float *dq_in, float *dv_in, float *dM0,
    double *out_fwd_ms, double *out_bwd_ms,
    int warmup, int iters, int ordinal,
    std::string *out_dev_name, std::string *out_dev_desc) {
  if (K < 1 || B < 1 || N < 1 || H < 1) {
    throw std::invalid_argument("benchmark_scan_metal: K, B, N, H must be >= 1");
  }
  if (dk < 1 || dk > 64 || dv < 1 || dv > 64) {
    throw std::invalid_argument("benchmark_scan_metal: dk and dv must be in [1, 64]");
  }
  if (warmup < 0 || iters < 0) {
    throw std::invalid_argument("benchmark_scan_metal: warmup and iters must be >= 0");
  }
  if (!k_in || !q_in || !v_in || !A_hdk || !lam_n || !leak_n || !M0 || !do_all ||
      !o_out || !s_out || !M_last || !dk_in || !dq_in || !dv_in || !dM0 ||
      !out_fwd_ms || !out_bwd_ms) {
    throw std::invalid_argument("benchmark_scan_metal: required array or timing pointer is null");
  }
  mtl_detail::with_arp([&]() {
    mtl_detail::MtlCtx ctx;
    ctx.init(ordinal);
    if (out_dev_name) *out_dev_name = "Metal" + std::to_string(ctx.dev_ordinal);
    if (out_dev_desc) *out_dev_desc = ctx.dev_name;

    const uint32_t total_bnh = static_cast<uint32_t>(B * N * H);
    const uint32_t mat_sz = static_cast<uint32_t>(dk * dv);
    const size_t qk_n = static_cast<size_t>(K) * total_bnh * dk;
    const size_t v_n = static_cast<size_t>(K) * total_bnh * dv;
    const size_t m_n = static_cast<size_t>(total_bnh) * mat_sz;
    const size_t s_n = static_cast<size_t>(K) * total_bnh;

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

    std::vector<float> m0_kv(m_n);
    for (uint32_t bnh = 0; bnh < total_bnh; ++bnh) {
      const float *src = M0 + static_cast<size_t>(bnh) * mat_sz;
      float *dst = m0_kv.data() + static_cast<size_t>(bnh) * mat_sz;
      for (int vi = 0; vi < dv; ++vi)
        for (int ki = 0; ki < dk; ++ki)
          dst[static_cast<size_t>(ki) * dv + vi] = src[static_cast<size_t>(vi) * dk + ki];
    }

    mtl_detail::MtlBuf b_cu, b_ah, b_cw, b_mcur, b_mck, b_mfix, b_ll, b_sout, b_dm, b_dss, b_dummy;
    b_cu.create(ctx.dev, cu.size() * sizeof(uint32_t));
    b_ah.create(ctx.dev, static_cast<size_t>(H) * dk * dk * sizeof(float));
    b_cw.create(ctx.dev, cur * sizeof(float), /*zero_init=*/true);
    b_mcur.create(ctx.dev, m_n * sizeof(float));
    b_mck.create(ctx.dev, 64u);
    b_mfix.create(ctx.dev, static_cast<size_t>(K + 1) * m_n * sizeof(float));
    b_ll.create(ctx.dev, static_cast<size_t>(2 * N) * sizeof(float));
    b_sout.create(ctx.dev, s_n * sizeof(float));
    b_dm.create(ctx.dev, m_n * sizeof(float));
    b_dss.create(ctx.dev, s_n * 2u * sizeof(float), /*zero_init=*/true);
    b_dummy.create(ctx.dev, 64u, /*zero_init=*/true);

    b_cu.upload(cu.data(), cu.size() * sizeof(uint32_t));
    b_ah.upload(A_hdk, static_cast<size_t>(H) * dk * dk * sizeof(float));
    {
      float *ll = b_ll.f32();
      std::copy_n(lam_n, N, ll);
      std::copy_n(leak_n, N, ll + N);
    }
    b_cw.upload(q_in, qk_n * sizeof(float), cu[11] * sizeof(float));
    b_cw.upload(k_in, qk_n * sizeof(float), cu[12] * sizeof(float));
    b_cw.upload(v_in, v_n * sizeof(float), cu[18] * sizeof(float));
    b_cw.upload(do_all, v_n * sizeof(float), cu[24] * sizeof(float));
    b_mfix.upload(m0_kv.data(), m_n * sizeof(float), 0u);
    if (ds_all) {
      b_dss.upload(ds_all, s_n * sizeof(float), 0u);
    }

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
      uint32_t mode, B, N, H, dk, dv, ks_or_K, flags, s_K;
    } mb_pc{
        1u,
        static_cast<uint32_t>(B), static_cast<uint32_t>(N), static_cast<uint32_t>(H),
        static_cast<uint32_t>(dk), static_cast<uint32_t>(dv), static_cast<uint32_t>(K),
        (delta_rule ? 1u : 0u) | (ds_all ? 2u : 0u), 0u};

    struct QBPC {
      uint32_t mode, flags, B, N, H, dk, dv, D, max_lag, gstep, ks, nnz;
    } qb_pc{
        1u,
        (norm_kq ? 2u : 0u) | (static_cast<uint32_t>(act_kind & 7) << 5u),
        static_cast<uint32_t>(B), static_cast<uint32_t>(N), static_cast<uint32_t>(H),
        static_cast<uint32_t>(dk), static_cast<uint32_t>(dv), 1u, 1u,
        static_cast<uint32_t>(K), 0u, 0u};

    const uint32_t kbn = static_cast<uint32_t>(K * B * N);
    auto run_once = [&](double &fms, double &bms) {
      mtl_detail::with_arp([&]() {
        const auto t0 = std::chrono::steady_clock::now();
        {
          auto [cb, enc] = mtl_detail::begin_cb_and_enc(ctx.queue, "benchmark_scan_metal(fwd)");
          mtl_detail::encode_dispatch<7>(
              enc, ctx.pipes->p_cp1,
              {&b_dummy, &b_ah, &b_cu, &b_dummy, &b_dummy, &b_dummy, &b_cw},
              p1_pc, kbn, 64u);
          mtl_detail::encode_dispatch<7>(
              enc, ctx.pipes->p_cmu,
              {&b_cu, &b_cw, &b_mcur, &b_mck, &b_mfix, &b_ll, &b_sout},
              mu_pc, total_bnh, 64u);
          if (ds_all) {
            mtl_detail::encode_copy_words(
                enc, *ctx.pipes, b_sout, 0u, b_dss, static_cast<uint32_t>(s_n),
                static_cast<uint32_t>(s_n));
          }
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          mtl_detail::check_cb_completed(cb, "benchmark_scan_metal(fwd)");
        }
        const auto t1 = std::chrono::steady_clock::now();

        {
          auto [cb, enc] = mtl_detail::begin_cb_and_enc(ctx.queue, "benchmark_scan_metal(bwd)");
          mtl_detail::encode_dispatch<6>(
              enc, ctx.pipes->p_cbms,
              {&b_cu, &b_cw, &b_mfix, &b_dm, &b_ll, &b_dss},
              mb_pc, total_bnh, 64u);
          mtl_detail::encode_dispatch<9>(
              enc, ctx.pipes->p_cbqkv,
              {&b_dummy, &b_ah, &b_cu, &b_dummy, &b_dummy, &b_cw, &b_dummy, &b_dummy, &b_dummy},
              qb_pc, kbn, 64u);
          [enc endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          mtl_detail::check_cb_completed(cb, "benchmark_scan_metal(bwd)");
        }
        const auto t2 = std::chrono::steady_clock::now();

        fms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        bms = std::chrono::duration<double, std::milli>(t2 - t1).count();
      });
    };

    const int eff_warmup = (warmup == 0 && iters == 0) ? 1 : warmup;
    double dummy1 = 0.0, dummy2 = 0.0;
    for (int i = 0; i < eff_warmup; ++i) run_once(dummy1, dummy2);
    double sf = 0.0, sb = 0.0;
    for (int i = 0; i < iters; ++i) {
      double f = 0.0, b = 0.0;
      run_once(f, b);
      sf += f;
      sb += b;
    }
    *out_fwd_ms = (iters > 0) ? (sf / iters) : 0.0;
    *out_bwd_ms = (iters > 0) ? (sb / iters) : 0.0;

    b_cw.download(o_out, v_n * sizeof(float), cu[20] * sizeof(float));
    b_sout.download(s_out, s_n * sizeof(float), 0u);
    b_cw.download(dq_in, qk_n * sizeof(float), cu[29] * sizeof(float));
    b_cw.download(dk_in, qk_n * sizeof(float), cu[30] * sizeof(float));
    b_cw.download(dv_in, v_n * sizeof(float), cu[31] * sizeof(float));

    const float *m_last_src = b_mfix.f32() + static_cast<size_t>(K) * m_n;
    for (uint32_t bnh = 0; bnh < total_bnh; ++bnh) {
      const float *src = m_last_src + static_cast<size_t>(bnh) * mat_sz;
      float *dst = M_last + static_cast<size_t>(bnh) * mat_sz;
      for (int ki = 0; ki < dk; ++ki)
        for (int vi = 0; vi < dv; ++vi)
          dst[static_cast<size_t>(vi) * dk + ki] = src[static_cast<size_t>(ki) * dv + vi];
    }

    const float *dm_src = b_dm.f32();
    for (uint32_t bnh = 0; bnh < total_bnh; ++bnh) {
      const float *src = dm_src + static_cast<size_t>(bnh) * mat_sz;
      float *dst = dM0 + static_cast<size_t>(bnh) * mat_sz;
      for (int ki = 0; ki < dk; ++ki)
        for (int vi = 0; vi < dv; ++vi)
          dst[static_cast<size_t>(vi) * dk + ki] = src[static_cast<size_t>(ki) * dv + vi];
    }
  });
}

// ---------------------------------------------------------------------------
// 3. Persistent Metal CompiledNetwork Session (`MetalCtMhsaSession`)
// ---------------------------------------------------------------------------
class MetalCtMhsaSession final : public CtMhsaSessionBase {
 public:
  MetalCtMhsaSession(const CtMhsaIrConfig &cfg,
                     const std::vector<float> &derived_data,
                     const std::vector<float> &csr_weights,
                     const std::vector<int32_t> &csr_indices,
                     const std::vector<int32_t> &csr_indptr,
                     const std::vector<int32_t> &csr_idelays,
                     int ordinal = -1)
      : cfg_(cfg) {
    validate_ct_mhsa_session_config_and_csr(
        cfg_, csr_weights, csr_indices, csr_indptr, csr_idelays, "MetalCtMhsaSession");
    ctx_.init(ordinal);
    dev_name_ = "Metal" + std::to_string(ctx_.dev_ordinal);
    dev_desc_ = ctx_.dev_name;
    unpack_and_upload(derived_data, csr_weights, csr_indices, csr_indptr, csr_idelays);
    reset(nullptr, nullptr, nullptr);
  }

  std::string backend_family() const override { return "metal"; }
  std::string device_name() const override { return dev_name_; }
  std::string device_desc() const override { return dev_desc_; }
  bool primary_is_cpu() const override { return false; }
  int last_fallback_nodes() const override { return 0; }
  const CtMhsaIrConfig &config() const override { return cfg_; }

  void reset(const std::vector<float> *custom_proj_weights = nullptr,
             const std::vector<float> *y_init = nullptr,
             const std::vector<float> *m_init = nullptr) override {
    const int B = cfg_.batch_size, N = cfg_.n_nodes, D = cfg_.d_model;
    const int H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, L = cfg_.horizon;
    const size_t nnz = csr_weights_.size();

    float *pw = b_csrw_.f32();
    if (custom_proj_weights && !custom_proj_weights->empty()) {
      const bool per_batch = (custom_proj_weights->size() == static_cast<size_t>(B) * nnz);
      if (!per_batch && custom_proj_weights->size() != nnz) {
        throw std::invalid_argument("MetalCtMhsaSession::reset: custom_proj_weights size mismatch");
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

    std::vector<float> y0(static_cast<size_t>(B) * N * D, 0.0f);
    if (y_init && !y_init->empty()) {
      if (y_init->size() == static_cast<size_t>(N) * D) {
        for (int b = 0; b < B; ++b) std::copy_n(y_init->data(), N * D, y0.data() + static_cast<size_t>(b) * N * D);
      } else if (y_init->size() == y0.size()) {
        std::copy(y_init->begin(), y_init->end(), y0.data());
      } else {
        throw std::invalid_argument("MetalCtMhsaSession::reset: y_init size mismatch");
      }
    }
    float *hist = b_ytl_.f32();
    for (int l = 0; l < L; ++l) {
      std::copy_n(y0.data(), y0.size(), hist + static_cast<size_t>(l) * B * N * D);
    }
    ring_pos_ = 0;

    float *m_kv = b_mcur_.f32();
    std::fill_n(m_kv, static_cast<size_t>(B) * N * H * dk * dv, 0.0f);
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
        for (int b = 0; b < B; ++b) copy_tr(m_init->data(), m_kv + static_cast<size_t>(b) * N * H * dk * dv);
      } else if (m_init->size() == static_cast<size_t>(B) * N * H * dv * dk) {
        for (int b = 0; b < B; ++b)
          copy_tr(m_init->data() + static_cast<size_t>(b) * N * H * dv * dk,
                  m_kv + static_cast<size_t>(b) * N * H * dk * dv);
      } else {
        throw std::invalid_argument("MetalCtMhsaSession::reset: m_init size mismatch");
      }
    }
  }

  void step(int n_steps, const float *drive_bnd,
            std::vector<float> &y_out_bnd, std::vector<float> &s_out_bnh) override {
    if (n_steps < 1) throw std::invalid_argument("MetalCtMhsaSession::step: n_steps >= 1");
    const int B = cfg_.batch_size, N = cfg_.n_nodes, D = cfg_.d_model;
    const int H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, L = cfg_.horizon;
    const uint32_t bn = static_cast<uint32_t>(B * N);
    const uint32_t bnh = static_cast<uint32_t>(B * N * H);

    if (drive_bnd) {
      b_core_in_.upload(drive_bnd, static_cast<size_t>(B) * N * D * sizeof(float));
    } else {
      b_core_in_.zero_host();
    }

    const uint32_t f_p1 = (cfg_.per_region_weights ? 1u : 0u) |
                          (cfg_.norm_kq ? 2u : 0u) | 4u | 8u |
                          (static_cast<uint32_t>(cfg_.act_kind & 7) << 5u);
    const uint32_t f_mu = (cfg_.delta_rule ? 1u : 0u) | 4u;
    const uint32_t f_wy = (cfg_.per_region_weights ? 1u : 0u) |
                          (cfg_.use_block_residual ? 2u : 0u) |
                          (cfg_.use_ln ? 4u : 0u) | 8u;

    int last_slot = ring_pos_;
    mtl_detail::with_arp([&]() {
      auto [cb, enc] = mtl_detail::begin_cb_and_enc(ctx_.queue, "MetalCtMhsaSession::step");

      for (int st = 0; st < n_steps; ++st) {
        struct P1PC {
          uint32_t mode, flags, B, N, H, dk, dv, D, max_lag, gstep, ks, nnz;
          float input_sat;
        } p1_pc{0u, f_p1,
                static_cast<uint32_t>(B), static_cast<uint32_t>(N), static_cast<uint32_t>(H),
                static_cast<uint32_t>(dk), static_cast<uint32_t>(dv), static_cast<uint32_t>(D),
                static_cast<uint32_t>(L), static_cast<uint32_t>(ring_pos_), 0u, nnz_, cfg_.input_sat};
        mtl_detail::encode_dispatch<7>(
            enc, ctx_.pipes->p_cp1,
            {&b_params_, &b_ah_, &b_cu_, &b_csrw_, &b_core_in_, &b_ytl_, &b_cw_},
            p1_pc, bn, 64u);

        struct MUPC {
          uint32_t mode, B, N, H, dk, dv, ks_or_K, ckpt_idx, flags, s_base;
        } mu_pc{0u,
                static_cast<uint32_t>(B), static_cast<uint32_t>(N), static_cast<uint32_t>(H),
                static_cast<uint32_t>(dk), static_cast<uint32_t>(dv), 0u, 0u,
                (st == n_steps - 1) ? f_mu : (cfg_.delta_rule ? 1u : 0u), 0u};
        mtl_detail::encode_dispatch<7>(
            enc, ctx_.pipes->p_cmu,
            {&b_cu_, &b_cw_, &b_mcur_, &b_mck_, &b_mfix_, &b_ll_, &b_sout_},
            mu_pc, bnh, 64u);

        struct WYPC {
          uint32_t flags, B, N, H, dv, D, max_lag, write_slot, ks;
        } wy_pc{f_wy,
                static_cast<uint32_t>(B), static_cast<uint32_t>(N), static_cast<uint32_t>(H),
                static_cast<uint32_t>(dv), static_cast<uint32_t>(D),
                static_cast<uint32_t>(L), static_cast<uint32_t>(ring_pos_), 0u};
        mtl_detail::encode_dispatch<4>(
            enc, ctx_.pipes->p_cwy,
            {&b_params_, &b_cu_, &b_cw_, &b_ytl_},
            wy_pc, bn, 64u);

        last_slot = ring_pos_;
        ring_pos_ = (ring_pos_ + 1) % L;
      }
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      mtl_detail::check_cb_completed(cb, "MetalCtMhsaSession::step");
    });

    const size_t y_cnt = static_cast<size_t>(B) * N * D;
    const size_t s_cnt = static_cast<size_t>(B) * N * H;
    y_out_bnd.resize(y_cnt);
    s_out_bnh.resize(s_cnt);
    std::copy_n(b_ytl_.f32() + static_cast<size_t>(last_slot) * y_cnt, y_cnt, y_out_bnd.data());
    std::copy_n(b_sout_.f32(), s_cnt, s_out_bnh.data());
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
      throw std::invalid_argument("MetalCtMhsaSession: derived_data too small");
    }
    const float *p = derived.data() + 1;
    std::vector<float> h_params(2u * n_q + n_v + n_y + 2u * D);
    std::copy_n(p, n_q, h_params.data());
    std::copy_n(p + n_q, n_q, h_params.data() + n_q);
    std::copy_n(p + 2u * n_q, n_v, h_params.data() + 2u * n_q);
    std::copy_n(p + 2u * n_q + n_v, n_y, h_params.data() + 2u * n_q + n_v);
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
    cu[10] = 0u;
    cu[16] = cu[10] + bn * D;
    cu[17] = cu[16] + bnh * dk;
    cu[18] = cu[17] + bnh * dk;
    cu[20] = cu[18] + bnh * dv;
    const uint32_t cw_floats = cu[20] + bnh * dv;
    cu[32] = 36u;
    for (int i = 0; i <= N; ++i) cu[36u + i] = static_cast<uint32_t>(csr_indptr[i]);
    for (size_t k = 0; k < nnz_; ++k) {
      cu[36u + N + 1u + k] = static_cast<uint32_t>(csr_indices[k]);
      cu[36u + N + 1u + nnz_ + k] = static_cast<uint32_t>(csr_idelays[k] + 1);
    }

    mtl_detail::with_arp([&]() {
      b_params_.create(ctx_.dev, h_params.size() * sizeof(float));
      b_ah_.create(ctx_.dev, n_A * sizeof(float));
      b_cu_.create(ctx_.dev, cu.size() * sizeof(uint32_t));
      b_csrw_.create(ctx_.dev, std::max<size_t>(16u, static_cast<size_t>(B) * nnz_) * sizeof(float));
      b_core_in_.create(ctx_.dev, static_cast<size_t>(bn) * D * sizeof(float));
      b_ytl_.create(ctx_.dev, static_cast<size_t>(L) * bn * D * sizeof(float));
      b_cw_.create(ctx_.dev, cw_floats * sizeof(float));
      b_mcur_.create(ctx_.dev, static_cast<size_t>(bnh) * dk * dv * sizeof(float));
      b_mck_.create(ctx_.dev, 64u);
      b_mfix_.create(ctx_.dev, 64u);
      b_ll_.create(ctx_.dev, static_cast<size_t>(2 * N) * sizeof(float));
      b_sout_.create(ctx_.dev, static_cast<size_t>(bnh) * sizeof(float));
    });

    b_params_.upload(h_params.data(), h_params.size() * sizeof(float));
    b_ah_.upload(p_ah, n_A * sizeof(float));
    b_cu_.upload(cu.data(), cu.size() * sizeof(uint32_t));
    {
      float *ll = b_ll_.f32();
      for (int i = 0; i < N; ++i) {
        ll[i] = cfg_.lam[i];
        ll[N + i] = cfg_.leak[i];
      }
    }
  }

  CtMhsaIrConfig cfg_;
  mtl_detail::MtlCtx ctx_;
  std::string dev_name_, dev_desc_;
  std::vector<float> csr_weights_;
  uint32_t nnz_ = 0u;
  int ring_pos_ = 0;

  mtl_detail::MtlBuf b_params_, b_ah_, b_cu_, b_csrw_, b_core_in_, b_ytl_, b_cw_;
  mtl_detail::MtlBuf b_mcur_, b_mck_, b_mfix_, b_ll_, b_sout_;
};

std::unique_ptr<CtMhsaSessionBase> create_metal_ct_mhsa_session(
    const CtMhsaIrConfig &cfg,
    const std::vector<float> &derived_data,
    const std::vector<float> &csr_weights,
    const std::vector<int32_t> &csr_indices,
    const std::vector<int32_t> &csr_indptr,
    const std::vector<int32_t> &csr_idelays,
    int ordinal) {
  return std::make_unique<MetalCtMhsaSession>(
      cfg, derived_data, csr_weights, csr_indices, csr_indptr, csr_idelays, ordinal);
}

// ---------------------------------------------------------------------------
// 4. Full Two-Stage Zero-JAX Visual Search Trainer on Metal (`metal`)
// ---------------------------------------------------------------------------
class MetalVisualSearchTrainer final : public VisualSearchBackendBase {
 public:
  MetalVisualSearchTrainer(const VisualSearchConfig &cfg,
                           const float *c_anat_nn,
                           const int32_t *lags_nn,
                           const float *A_hdk,
                           const float *lam_n,
                           const float *leak_n,
                           int ordinal = -1,
                           std::string *out_dev_desc = nullptr)
      : cfg_(cfg), family_("metal") {
    vsearch_host::validate_vsearch_config(cfg_, "MetalVisualSearchTrainer");
    if (cfg_.d_k > 64 || cfg_.d_v > 64 || cfg_.d_model > 128) {
      throw std::invalid_argument("MetalVisualSearchTrainer: requires d_k <= 64, d_v <= 64, d_model <= 128");
    }
    if (!c_anat_nn || !lags_nn || !A_hdk || !lam_n || !leak_n) {
      throw std::invalid_argument("MetalVisualSearchTrainer: static model pointers cannot be null");
    }
    ctx_.init(ordinal);
    dev_name_ = "Metal" + std::to_string(ctx_.dev_ordinal);
    if (out_dev_desc) *out_dev_desc = ctx_.dev_name;

    layout_.build(cfg_);
    graph_.build(cfg_, c_anat_nn, lags_nn);
    lesion_mask_.assign(static_cast<size_t>(cfg_.n_regions), 1.0f);
    slot_frozen_.assign(layout_.slots.size(), 0);
    grad_accum_.assign(layout_.total_grad_floats, 0.0f);
    last_bwd_grads_.assign(layout_.total_grad_floats, 0.0f);

    init_static_offsets();
    init_gpu_static_buffers(A_hdk, lam_n, leak_n);
  }

  const std::string &backend_family() const override { return family_; }
  const std::string &device_name() const override { return dev_name_; }

  void zero_moments() override {
    b_madam_.zero_host();
    b_vadam_.zero_host();
  }

  void set_connectome_schedule(float prior_new_mean, float new_edge_scale) override {
    graph_.update_schedule(cfg_.freeze_conn, prior_new_mean, new_edge_scale);
    upload_graph_f();
  }

  void set_lesion_mask(const float *mask_n) override {
    if (!mask_n) {
      std::fill(lesion_mask_.begin(), lesion_mask_.end(), 1.0f);
      has_lesion_ = false;
    } else {
      std::copy_n(mask_n, static_cast<size_t>(cfg_.n_regions), lesion_mask_.data());
      has_lesion_ = false;
      for (float v : lesion_mask_) {
        if (v != 1.0f) { has_lesion_ = true; break; }
      }
    }
    if (b_cort_wk_.buf && off_lesion_ != 0xFFFFFFFFu) {
      std::copy_n(lesion_mask_.data(), lesion_mask_.size(), b_cort_wk_.f32() + off_lesion_);
    }
  }

  void set_frozen_slots(const std::vector<std::string> &names) override {
    std::fill(slot_frozen_.begin(), slot_frozen_.end(), 0);
    for (const auto &nm : names) {
      auto it = layout_.index_by_name.find(nm);
      if (it == layout_.index_by_name.end()) {
        throw std::invalid_argument("MetalVisualSearchTrainer::set_frozen_slots unknown slot '" + nm + "'");
      }
      slot_frozen_[it->second] = 1;
    }
  }

  void zero_grad_accum() override {
    std::fill(grad_accum_.begin(), grad_accum_.end(), 0.0f);
  }

  void add_param_grad(const std::string &name, const float *grad_data, size_t nelem, float scale) override {
    if (!grad_data || nelem == 0) return;
    for (size_t sidx = 0; sidx < layout_.slots.size(); ++sidx) {
      const auto &s = layout_.slots[sidx];
      if (s.name != name) continue;
      if (!s.trainable || slot_frozen_[sidx] != 0) return;
      if (nelem != s.nelem) {
        throw std::invalid_argument("MetalVisualSearchTrainer::add_param_grad size mismatch for " + name);
      }
      float *dst = grad_accum_.data() + s.grad_offset;
      for (size_t i = 0; i < nelem; ++i) dst[i] += grad_data[i] * scale;
      return;
    }
    throw std::invalid_argument("MetalVisualSearchTrainer::add_param_grad unknown slot " + name);
  }

  float scale_and_commit_last_bwd(float scale, float max_norm) override {
    double sq = 0.0;
    for (size_t sidx : layout_.trainable_slot_indices) {
      if (slot_frozen_[sidx] != 0) continue;
      const auto &s = layout_.slots[sidx];
      const float *gp = last_bwd_grads_.data() + s.grad_offset;
      double lsq = 0.0;
      for (size_t i = 0; i < s.nelem; ++i) {
        const double gi = static_cast<double>(gp[i]) * scale;
        lsq += gi * gi;
      }
      sq += lsq;
    }
    const float norm = static_cast<float>(std::sqrt(sq));
    const float gscale = (max_norm > 0.0f && norm > max_norm) ? (max_norm / (norm + 1e-6f)) : 1.0f;
    const float tot_scale = scale * gscale;
    for (size_t sidx : layout_.trainable_slot_indices) {
      if (slot_frozen_[sidx] != 0) continue;
      const auto &s = layout_.slots[sidx];
      const float *src = last_bwd_grads_.data() + s.grad_offset;
      float *dst = grad_accum_.data() + s.grad_offset;
      for (size_t i = 0; i < s.nelem; ++i) dst[i] += src[i] * tot_scale;
    }
    return norm;
  }

  float step_adam_from_accum(float lr, int adam_step) override {
    float *gdst = b_grads_.f32();
    std::copy_n(grad_accum_.data(), layout_.total_grad_floats, gdst);
    double sq = 0.0;
    for (size_t sidx = 0; sidx < layout_.slots.size(); ++sidx) {
      const auto &s = layout_.slots[sidx];
      if (!s.trainable) continue;
      if (slot_frozen_[sidx] != 0) {
        std::fill_n(gdst + s.grad_offset, s.nelem, 0.0f);
      } else {
        for (size_t i = 0; i < s.nelem; ++i) {
          const double g = gdst[s.grad_offset + i];
          sq += g * g;
        }
      }
    }
    const float norm = static_cast<float>(std::sqrt(sq));

    struct OptPC {
      uint32_t mode, B, n_tr_slots, sens_stride, total_grad_floats, num_norm_wg;
      float lr, grad_clip, inv_bc1, inv_bc2;
    };
    const uint32_t n_tr = static_cast<uint32_t>(layout_.trainable_slot_indices.size());
    const uint32_t tg = static_cast<uint32_t>(layout_.total_grad_floats);
    const uint32_t n_nwg = std::min(256u, (tg + 255u) / 256u);
    const float inv_bc1 = 1.0f / (1.0f - std::pow(0.9f, static_cast<float>(adam_step)));
    const float inv_bc2 = 1.0f / (1.0f - std::pow(0.999f, static_cast<float>(adam_step)));
    OptPC opc{1u, 1u, n_tr, sens_stride_, tg, n_nwg, lr, cfg_.grad_clip, inv_bc1, inv_bc2};

    mtl_detail::with_arp([&]() {
      auto [cb, enc] = mtl_detail::begin_cb_and_enc(ctx_.queue, "MetalVisualSearchTrainer::step_adam_from_accum");
      mtl_detail::encode_dispatch<7>(
          enc, ctx_.pipes->p_opt,
          {&b_params_, &b_grads_, &b_madam_, &b_vadam_, &b_sens_bg_, &b_norm_part_, &b_slot_meta_},
          opc, n_nwg, 256u);
      opc.mode = 2u;
      mtl_detail::encode_dispatch<7>(
          enc, ctx_.pipes->p_opt,
          {&b_params_, &b_grads_, &b_madam_, &b_vadam_, &b_sens_bg_, &b_norm_part_, &b_slot_meta_},
          opc, 1u, 256u);
      opc.mode = 3u;
      mtl_detail::encode_dispatch<7>(
          enc, ctx_.pipes->p_opt,
          {&b_params_, &b_grads_, &b_madam_, &b_vadam_, &b_sens_bg_, &b_norm_part_, &b_slot_meta_},
          opc, (tg + 255u) / 256u, 256u);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      mtl_detail::check_cb_completed(cb, "MetalVisualSearchTrainer::step_adam_from_accum");
    });
    return norm;
  }

  std::map<std::string, std::vector<float>> get_accum_grads() const override {
    std::map<std::string, std::vector<float>> out;
    for (size_t sidx = 0; sidx < layout_.slots.size(); ++sidx) {
      const auto &s = layout_.slots[sidx];
      if (!s.trainable || slot_frozen_[sidx] != 0) {
        out[s.name] = std::vector<float>(s.nelem, 0.0f);
      } else {
        std::vector<float> g(s.nelem);
        std::copy_n(grad_accum_.data() + s.grad_offset, s.nelem, g.data());
        out[s.name] = std::move(g);
      }
    }
    return out;
  }

  void set_params(const std::map<std::string, std::vector<float>> &pdict) override {
    float *params_ptr = b_params_.f32();
    for (const auto &s : layout_.slots) {
      auto it = pdict.find(s.name);
      if (it == pdict.end()) continue;
      if (it->second.size() != s.nelem) {
        throw std::invalid_argument("MetalVisualSearchTrainer::set_params mismatch for " + s.name);
      }
      std::copy_n(it->second.data(), s.nelem, params_ptr + s.offset);
    }
  }

  std::map<std::string, std::vector<float>> get_params() const override {
    const float *tmp = b_params_.f32();
    std::map<std::string, std::vector<float>> out;
    for (const auto &s : layout_.slots) {
      std::vector<float> v(s.nelem);
      std::copy_n(tmp + s.offset, s.nelem, v.data());
      out[s.name] = std::move(v);
    }
    return out;
  }

  std::pair<std::vector<float>, float> forward_passive(
      const float *images, int B, const int32_t *task_ids,
      const float *scanpaths, int n_fix, const float *eps_conn) override {
    if (B < 1 || n_fix < 2 || !images || !task_ids || !scanpaths) {
      throw std::invalid_argument("MetalVisualSearchTrainer::forward_passive: invalid batch/n_fix or null pointer");
    }
    const int F = n_fix + (cfg_.transient_precue ? 1 : 0);
    const int pc_off = cfg_.transient_precue ? 1 : 0;
    const int G = cfg_.periph_grid, GG = G * G;
    const int N = cfg_.n_regions, H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v;
    const int D = cfg_.d_model, K = cfg_.steps_per_token;
    const int max_lag = graph_.max_lag, NN = N * N;

    ensure_workspace(B, F, /*need_bwd=*/false);
    upload_eps_conn(B, NN, eps_conn);

    const size_t patch_elems = static_cast<size_t>(cfg_.patch_size) * cfg_.patch_size * 3u;
    const int B_fov = (cfg_.bilateral_mode && cfg_.symmetric_motor) ? (2 * B) : B;
    std::vector<float> vis_prev(static_cast<size_t>(B) * GG, 0.0f);
    std::vector<float> vis_now(static_cast<size_t>(B) * GG, 0.0f);
    for (int f = 0; f < F; ++f) {
      const int search_t = f - pc_off;
      const bool is_blank = (cfg_.transient_precue && f == 0);
      const float cue = is_blank ? 1.0f : (cfg_.transient_precue ? 0.0f : 1.0f);
      vsearch_host::prepare_fixation_inputs(
          cfg_, per_in_stride_, images, B, task_ids,
          is_blank ? nullptr : scanpaths, search_t, n_fix, cue, is_blank,
          vis_prev, vis_now,
          b_ep_f_all_.f32() + static_cast<size_t>(f) * B_fov * 12u,
          b_patches_all_.f32() + static_cast<size_t>(f) * B_fov * patch_elems,
          b_per_in_all_.f32() + static_cast<size_t>(f) * B * per_in_stride_);
    }

    const uint32_t mcur_words = static_cast<uint32_t>(static_cast<size_t>(B) * N * H * dk * dv);
    const uint32_t ytl_words = static_cast<uint32_t>((static_cast<size_t>(max_lag) + static_cast<size_t>(F) * K) * B * N * D);
    mtl_detail::with_arp([&]() {
      auto [cb, enc] = mtl_detail::begin_cb_and_enc(ctx_.queue, "MetalVisualSearchTrainer::forward_passive");
      dispatch_conn_fwd(enc, B);
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_mcur_, mcur_words);
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_ytl_, ytl_words);

      for (int f = 0; f < F; ++f) {
        dispatch_sensory_fwd(enc, f, B);
        for (int ks = 0; ks < K; ++ks) {
          dispatch_cort_fwd_step(enc, B, f, ks, f * K + ks, /*save_bwd=*/false, /*save_ckpt=*/false);
        }
      }
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      mtl_detail::check_cb_completed(cb, "MetalVisualSearchTrainer::forward_passive");
    });

    const size_t y_bnd = static_cast<size_t>(B) * N * D;
    const float kl_val = compute_kl_readback(NN);
    std::vector<float> logits(static_cast<size_t>(n_fix) * B * cfg_.n_classes, 0.0f);
    const float *ytl_ptr = b_ytl_.f32();
    const float *params_ptr = b_params_.f32();
    for (int f = pc_off; f < F; ++f) {
      const int search_t = f - pc_off;
      const float *yf_b = ytl_ptr + static_cast<size_t>(max_lag - 1 + f * K + K) * y_bnd;
      for (int b = 0; b < B; ++b) {
        float s_tmp[64], v_tmp = 0.0f;
        float *dst = logits.data() + (static_cast<size_t>(search_t) * B + b) * cfg_.n_classes;
        vsearch_host::readouts_fwd(cfg_, params_ptr, ro_off_, yf_b + static_cast<size_t>(b) * N * D,
                                   dst, s_tmp, &v_tmp, true, false, false);
      }
    }
    return {logits, kl_val};
  }

  SegmentOutputs forward_segments(
      const float *images_nb, int n_img, int B, int F,
      const int32_t *seg_img_idx, const float *seg_pos_fb2,
      const int32_t *seg_task_ids_fb, const float *seg_vis_fbg,
      const float *seg_cue_scale_f, const int32_t *seg_K_f,
      const float *eps_conn_bnn, const float *cort_noise_tbnd,
      bool want_traces) override {
    const int N = cfg_.n_regions, H = cfg_.n_heads, D = cfg_.d_model;
    const int max_lag = graph_.max_lag, NN = N * N;
    const int GG = cfg_.periph_grid * cfg_.periph_grid;
    const int act_id = cfg_.action_mode_id();
    const int sacc_out_dim = (act_id == 2) ? GG : 2;
    const size_t img_elems = static_cast<size_t>(cfg_.image_size) * cfg_.image_size * 3;
    const size_t patch_elems = static_cast<size_t>(cfg_.patch_size) * cfg_.patch_size * 3u;
    const size_t y_bnd = static_cast<size_t>(N) * D;

    std::vector<int> k_offs(static_cast<size_t>(F) + 1u, 0);
    int max_K = 1;
    for (int f = 0; f < F; ++f) {
      const int kf = seg_K_f ? seg_K_f[f] : cfg_.steps_per_token;
      k_offs[f + 1] = k_offs[f] + kf;
      if (kf > max_K) max_K = kf;
    }
    const int T_tot = k_offs[F];

    cached_segs_.n_img = n_img;
    cached_segs_.B = B;
    cached_segs_.F = F;
    cached_segs_.max_K = max_K;
    cached_segs_.T_tot = T_tot;
    if (n_img > 0 && images_nb) {
      cached_segs_.images_nb.assign(images_nb, images_nb + static_cast<size_t>(n_img) * img_elems);
    } else {
      cached_segs_.images_nb.clear();
    }
    cached_segs_.seg_img_idx.assign(seg_img_idx, seg_img_idx + static_cast<size_t>(F) * B);
    cached_segs_.seg_pos_fb2.assign(seg_pos_fb2, seg_pos_fb2 + static_cast<size_t>(F) * B * 2u);
    cached_segs_.seg_task_ids_fb.assign(seg_task_ids_fb, seg_task_ids_fb + static_cast<size_t>(F) * B);
    cached_segs_.seg_vis_fbg.assign(seg_vis_fbg, seg_vis_fbg + static_cast<size_t>(F) * B * GG);
    cached_segs_.seg_cue_scale_f.assign(seg_cue_scale_f, seg_cue_scale_f + F);
    cached_segs_.seg_K_f.resize(F);
    for (int f = 0; f < F; ++f) cached_segs_.seg_K_f[f] = seg_K_f ? seg_K_f[f] : cfg_.steps_per_token;
    cached_segs_.k_offs = std::move(k_offs);
    if (eps_conn_bnn) {
      cached_segs_.eps_conn_bnn.assign(eps_conn_bnn, eps_conn_bnn + static_cast<size_t>(B) * NN);
    } else {
      cached_segs_.eps_conn_bnn.clear();
    }
    const bool has_noise = (cort_noise_tbnd != nullptr);
    if (has_noise) {
      cached_segs_.cort_noise_tbnd.assign(
          cort_noise_tbnd, cort_noise_tbnd + static_cast<size_t>(T_tot) * B * y_bnd);
    } else {
      cached_segs_.cort_noise_tbnd.clear();
    }
    cached_segs_.valid = true;

    ensure_workspace_ext(B, F, max_K, T_tot, /*need_bwd=*/false, want_traces, has_noise);
    upload_eps_conn(B, NN, eps_conn_bnn);
    if (has_noise && T_tot > 0) {
      std::copy_n(cached_segs_.cort_noise_tbnd.data(), cached_segs_.cort_noise_tbnd.size(),
                  b_cort_wk_.f32() + off_noise_);
    }

    const int B_fov = (cfg_.bilateral_mode && cfg_.symmetric_motor) ? (2 * B) : B;
    const float *imgs_ptr = cached_segs_.images_nb.empty() ? nullptr : cached_segs_.images_nb.data();
    for (int f = 0; f < F; ++f) {
      vsearch_host::prepare_segment_inputs(
          cfg_, per_in_stride_, imgs_ptr, seg_img_idx + static_cast<size_t>(f) * B, B,
          seg_task_ids_fb + static_cast<size_t>(f) * B,
          seg_pos_fb2 + static_cast<size_t>(f) * B * 2u,
          seg_vis_fbg + static_cast<size_t>(f) * B * GG,
          seg_cue_scale_f[f],
          b_ep_f_all_.f32() + static_cast<size_t>(f) * B_fov * 12u,
          b_patches_all_.f32() + static_cast<size_t>(f) * B_fov * patch_elems,
          b_per_in_all_.f32() + static_cast<size_t>(f) * B * per_in_stride_);
    }

    const uint32_t mcur_words = static_cast<uint32_t>(static_cast<size_t>(B) * N * H * cfg_.d_k * cfg_.d_v);
    const uint32_t ytl_words = static_cast<uint32_t>((static_cast<size_t>(max_lag) + T_tot) * B * y_bnd);
    mtl_detail::with_arp([&]() {
      auto [cb, enc] = mtl_detail::begin_cb_and_enc(ctx_.queue, "MetalVisualSearchTrainer::forward_segments");
      dispatch_conn_fwd(enc, B);
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_mcur_, mcur_words);
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_ytl_, ytl_words);
      for (int f = 0; f < F; ++f) {
        dispatch_sensory_fwd(enc, f, B);
        const int Kf = cached_segs_.seg_K_f[f];
        const int t0_step = cached_segs_.k_offs[f];
        for (int ks = 0; ks < Kf; ++ks) {
          const uint32_t s_base = static_cast<uint32_t>(t0_step + ks) * static_cast<uint32_t>(B) * N * H;
          dispatch_cort_fwd_step(
              enc, B, f, ks, t0_step + ks, false, false,
              has_noise, want_traces, want_traces, s_base);
        }
      }
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      mtl_detail::check_cb_completed(cb, "MetalVisualSearchTrainer::forward_segments");
    });

    SegmentOutputs out;
    out.logits.assign(static_cast<size_t>(F) * B * cfg_.n_classes, 0.0f);
    out.sacc.assign(static_cast<size_t>(F) * B * sacc_out_dim, 0.0f);
    out.values.assign(static_cast<size_t>(F) * B, 0.0f);
    out.kl = compute_kl_readback(NN);

    const float *ytl_ptr = b_ytl_.f32();
    const float *params_ptr = b_params_.f32();
    for (int f = 0; f < F; ++f) {
      const int t_end = max_lag + cached_segs_.k_offs[f + 1] - 1;
      const float *yf = ytl_ptr + static_cast<size_t>(t_end) * B * y_bnd;
      for (int b = 0; b < B; ++b) {
        const size_t fb = static_cast<size_t>(f) * B + b;
        vsearch_host::readouts_fwd(
            cfg_, params_ptr, ro_off_, yf + static_cast<size_t>(b) * y_bnd,
            out.logits.data() + fb * cfg_.n_classes,
            out.sacc.data() + fb * sacc_out_dim,
            out.values.data() + fb, true, true, true);
      }
    }

    if (want_traces && T_tot > 0) {
      const size_t tr_cnt = static_cast<size_t>(T_tot) * B * y_bnd;
      out.x_tr.assign(b_cort_wk_.f32() + off_xtr_dxtr_, b_cort_wk_.f32() + off_xtr_dxtr_ + tr_cnt);
      out.y_tr.assign(
          ytl_ptr + static_cast<size_t>(max_lag) * B * y_bnd,
          ytl_ptr + (static_cast<size_t>(max_lag) + T_tot) * B * y_bnd);
      out.surp_tr.assign(b_ds_s_.f32(), b_ds_s_.f32() + static_cast<size_t>(T_tot) * B * N * H);
    }
    return out;
  }

  void backward_segments(
      const float *d_logits_fbc, const float *d_sacc_fba, const float *d_values_fb,
      const float *dx_tr_tbnd, const float *dy_tr_tbnd, const float *dsurp_tr_tbnh,
      float kl_weight, std::map<std::string, std::vector<float>> *out_grads) override {
    if (!cached_segs_.valid) {
      throw std::runtime_error("MetalVisualSearchTrainer::backward_segments called before forward_segments");
    }
    const int B = cached_segs_.B, F = cached_segs_.F, max_K = cached_segs_.max_K, T_tot = cached_segs_.T_tot;
    const int N = cfg_.n_regions, H = cfg_.n_heads, D = cfg_.d_model;
    const int max_lag = graph_.max_lag, NN = N * N;
    const int GG = cfg_.periph_grid * cfg_.periph_grid;
    const int sacc_out_dim = (cfg_.action_mode == "grid64") ? GG : 2;
    const size_t patch_elems = static_cast<size_t>(cfg_.patch_size) * cfg_.patch_size * 3u;
    const size_t y_bnd = static_cast<size_t>(B) * N * D;
    const bool has_noise = !cached_segs_.cort_noise_tbnd.empty();
    const bool has_dx_tr = (dx_tr_tbnd != nullptr);
    const bool has_dy_tr = (dy_tr_tbnd != nullptr);
    const bool has_ds_tr = (dsurp_tr_tbnh != nullptr);

    ensure_workspace_ext(B, F, max_K, T_tot, /*need_bwd=*/true, has_dx_tr || has_dy_tr, has_noise);
    upload_eps_conn(B, NN, cached_segs_.eps_conn_bnn.empty() ? nullptr : cached_segs_.eps_conn_bnn.data());
    if (has_noise && T_tot > 0) {
      std::copy_n(cached_segs_.cort_noise_tbnd.data(), cached_segs_.cort_noise_tbnd.size(),
                  b_cort_wk_.f32() + off_noise_);
    }
    if (has_dx_tr && T_tot > 0) {
      std::copy_n(dx_tr_tbnd, static_cast<size_t>(T_tot) * y_bnd, b_cort_wk_.f32() + off_xtr_dxtr_);
    }
    if (has_dy_tr && T_tot > 0) {
      std::copy_n(dy_tr_tbnd, static_cast<size_t>(T_tot) * y_bnd, b_cort_wk_.f32() + off_dytr_);
    }

    const int B_fov = (cfg_.bilateral_mode && cfg_.symmetric_motor) ? (2 * B) : B;
    const float *imgs_ptr = cached_segs_.images_nb.empty() ? nullptr : cached_segs_.images_nb.data();
    for (int f = 0; f < F; ++f) {
      vsearch_host::prepare_segment_inputs(
          cfg_, per_in_stride_, imgs_ptr,
          cached_segs_.seg_img_idx.data() + static_cast<size_t>(f) * B, B,
          cached_segs_.seg_task_ids_fb.data() + static_cast<size_t>(f) * B,
          cached_segs_.seg_pos_fb2.data() + static_cast<size_t>(f) * B * 2u,
          cached_segs_.seg_vis_fbg.data() + static_cast<size_t>(f) * B * GG,
          cached_segs_.seg_cue_scale_f[f],
          b_ep_f_all_.f32() + static_cast<size_t>(f) * B_fov * 12u,
          b_patches_all_.f32() + static_cast<size_t>(f) * B_fov * patch_elems,
          b_per_in_all_.f32() + static_cast<size_t>(f) * B * per_in_stride_);
    }

    const uint32_t mcur_words = static_cast<uint32_t>(static_cast<size_t>(B) * N * H * cfg_.d_k * cfg_.d_v);
    const uint32_t ytl_words = static_cast<uint32_t>((static_cast<size_t>(max_lag) + T_tot) * y_bnd);
    mtl_detail::with_arp([&]() {
      auto [cb, enc] = mtl_detail::begin_cb_and_enc(ctx_.queue, "MetalVisualSearchTrainer::backward_segments(fwd)");
      dispatch_conn_fwd(enc, B);
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_mcur_, mcur_words);
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_ytl_, ytl_words);
      for (int f = 0; f < F; ++f) {
        dispatch_sensory_fwd(enc, f, B);
        const int Kf = cached_segs_.seg_K_f[f];
        const int t0_step = cached_segs_.k_offs[f];
        for (int ks = 0; ks < Kf; ++ks) {
          dispatch_cort_fwd_step(
              enc, B, f, ks, t0_step + ks, false, (f > 0 && ks == 0),
              has_noise, false, false, 0u);
        }
      }
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      mtl_detail::check_cb_completed(cb, "MetalVisualSearchTrainer::backward_segments(fwd)");
    });

    const float *ytl_ptr = b_ytl_.f32();
    const float *params_ptr = b_params_.f32();
    float *dy_seeds_ptr = b_dy_seeds_.f32();
    std::fill_n(dy_seeds_ptr, static_cast<size_t>(F) * y_bnd, 0.0f);
    float *ro_grads_ptr = b_ro_grads_.f32();
    std::fill_n(ro_grads_ptr, layout_.total_grad_floats - ro_off_.goff_haw, 0.0f);

    const bool has_lo = (d_logits_fbc != nullptr);
    const bool has_so = (d_sacc_fba != nullptr);
    const bool has_vo = (d_values_fb != nullptr);
    if (has_lo || has_so || has_vo) {
      for (int f = F - 1; f >= 0; --f) {
        const int t_end = max_lag + cached_segs_.k_offs[f + 1] - 1;
        const float *yf = ytl_ptr + static_cast<size_t>(t_end) * y_bnd;
        float *dy_b = dy_seeds_ptr + static_cast<size_t>(f) * y_bnd;
        for (int b = 0; b < B; ++b) {
          const size_t fb = static_cast<size_t>(f) * B + b;
          vsearch_host::readouts_bwd_acc(
              cfg_, params_ptr, ro_off_, yf + static_cast<size_t>(b) * N * D,
              has_lo ? (d_logits_fbc + fb * cfg_.n_classes) : nullptr,
              has_so ? (d_sacc_fba + fb * sacc_out_dim) : nullptr,
              has_vo ? (d_values_fb + fb) : nullptr,
              has_lo, has_so, has_vo, ro_grads_ptr,
              dy_b + static_cast<size_t>(b) * N * D);
        }
      }
    }

    mtl_detail::with_arp([&]() {
      auto [cb, enc] = mtl_detail::begin_cb_and_enc(ctx_.queue, "MetalVisualSearchTrainer::backward_segments(bwd)");
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_grads_, static_cast<uint32_t>(layout_.total_grad_floats));
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_sens_bg_, static_cast<uint32_t>(B_fov) * sens_stride_);
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_dcep_, static_cast<uint32_t>(B) * N * N);
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_dx_tl_, static_cast<uint32_t>(T_tot) * B * N * D);
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_dm_cur_, static_cast<uint32_t>(B) * N * H * cfg_.d_k * cfg_.d_v);

      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    });

    for (int f = F - 1; f >= 0; --f) {
      const int Kf = cached_segs_.seg_K_f[f];
      const int t0_step = cached_segs_.k_offs[f];
      if (has_ds_tr && Kf > 0) {
        std::copy_n(dsurp_tr_tbnh + static_cast<size_t>(t0_step) * B * N * H,
                    static_cast<size_t>(Kf) * B * N * H, b_ds_s_.f32());
      }
      mtl_detail::with_arp([&]() {
        auto [cb, enc] = mtl_detail::begin_cb_and_enc(ctx_.queue, "MetalVisualSearchTrainer::backward_segments(seg)");
        dispatch_sensory_fwd(enc, f, B);
        dispatch_cort_bwd_segment(
            enc, B, f, Kf, t0_step, T_tot, has_noise, has_dx_tr, has_dy_tr, has_ds_tr);
        dispatch_sensory_bwd(enc, f, B);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        mtl_detail::check_cb_completed(cb, "MetalVisualSearchTrainer::backward_segments(seg)");
      });
    }

    mtl_detail::with_arp([&]() {
      auto [cb, enc] = mtl_detail::begin_cb_and_enc(ctx_.queue, "MetalVisualSearchTrainer::backward_segments(opt)");
      dispatch_conn_bwd(enc, B, kl_weight, /*kl_preweighted=*/true);

      const size_t ro_head1_end = layout_.get("head_value_b").grad_offset + layout_.get("head_value_b").nelem;
      const uint32_t ro_head1_cnt = static_cast<uint32_t>(ro_head1_end - ro_off_.goff_haw);
      mtl_detail::encode_copy_words(enc, *ctx_.pipes, b_ro_grads_, 0u, b_grads_, ro_off_.goff_haw, ro_head1_cnt);
      if (ro_off_.goff_hpw != 0xFFFFFFFFu) {
        const uint32_t pr_cnt = static_cast<uint32_t>(layout_.total_grad_floats - ro_off_.goff_hpw);
        mtl_detail::encode_copy_words(enc, *ctx_.pipes, b_ro_grads_, ro_off_.goff_hpw - ro_off_.goff_haw,
                                      b_grads_, ro_off_.goff_hpw, pr_cnt);
      }

      struct OptPC {
        uint32_t mode, B, n_tr_slots, sens_stride, total_grad_floats, num_norm_wg;
        float lr, grad_clip, inv_bc1, inv_bc2;
      };
      const uint32_t n_tr = static_cast<uint32_t>(layout_.trainable_slot_indices.size());
      const uint32_t tg = static_cast<uint32_t>(layout_.total_grad_floats);
      const uint32_t n_nwg = std::min(256u, (tg + 255u) / 256u);
      OptPC opc{0u, static_cast<uint32_t>(B_fov), n_tr, sens_stride_, tg, n_nwg, 0.0f, cfg_.grad_clip, 1.0f, 1.0f};
      mtl_detail::encode_dispatch<7>(
          enc, ctx_.pipes->p_opt,
          {&b_params_, &b_grads_, &b_madam_, &b_vadam_, &b_sens_bg_, &b_norm_part_, &b_slot_meta_},
          opc, (sens_stride_ + 255u) / 256u, 256u);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      mtl_detail::check_cb_completed(cb, "MetalVisualSearchTrainer::backward_segments(opt)");
    });

    const float *gflat = b_grads_.f32();
    std::copy_n(gflat, layout_.total_grad_floats, last_bwd_grads_.data());
    if (out_grads) {
      for (const auto &s : layout_.slots) {
        if (!s.trainable) {
          (*out_grads)[s.name] = std::vector<float>(s.nelem, 0.0f);
        } else {
          std::vector<float> gv(s.nelem);
          std::copy_n(gflat + s.grad_offset, s.nelem, gv.data());
          (*out_grads)[s.name] = std::move(gv);
        }
      }
    }
  }

  void passive_loss_and_grads(
      const float *images, int B, const int32_t *task_ids, const int32_t *labels,
      const float *scanpaths, int n_fix, const float *eps_conn, float kl_scale,
      float *out_aux5, std::map<std::string, std::vector<float>> *out_grads) override {
    if (B < 1 || n_fix < 2 || !images || !task_ids || !labels || !scanpaths || !out_aux5) {
      throw std::invalid_argument("MetalVisualSearchTrainer::passive_loss_and_grads: invalid args or null pointer");
    }
    run_passive_step_impl(images, B, task_ids, labels, scanpaths, n_fix, eps_conn,
                          kl_scale, false, 0.0f, 0, out_aux5, out_grads);
  }

  void active_loss_and_grads(
      const float *images, int B, const int32_t *task_ids, const int32_t *labels,
      int n_saccades, const float *eps_conn, const float *eps_actions,
      float kl_scale, float min_log_std, bool deterministic,
      float *out_aux9, std::map<std::string, std::vector<float>> *out_grads) override {
    if (B < 1 || n_saccades < 1 || !images || !task_ids || !labels || !out_aux9 ||
        (!deterministic && !eps_actions)) {
      throw std::invalid_argument("MetalVisualSearchTrainer::active_loss_and_grads: invalid args or null pointer");
    }
    run_active_step_impl(images, B, task_ids, labels, n_saccades, eps_conn, eps_actions,
                         kl_scale, min_log_std, deterministic, false, 0.0f, 0, out_aux9, out_grads);
  }

  std::vector<std::array<float, 5>> run_passive_stage(
      int steps, int batch_size, int n_objects, const std::string &search_mode,
      float peak_lr, float end_lr, int warmup_steps, int decay_steps,
      int log_every, uint64_t seed) override {
    zero_moments();
    return vsearch_host::run_passive_stage_loop(
        cfg_, steps, batch_size, n_objects, search_mode, peak_lr, end_lr,
        warmup_steps, decay_steps, log_every, seed,
        [&, noise_rng = std::mt19937_64(seed ^ 0x9E3779B97F4A7C15ULL)](
            const float *images, const int32_t *task_ids, const int32_t *labels,
            const float *scanpaths, int n_fix, const float *eps_conn,
            float kl_scale, float lr, int adam_step, float *aux) mutable {
          const float *noise_ptr = nullptr;
          if (cfg_.cortical_noise_std > 0.0f) {
            const int F = n_fix + (cfg_.transient_precue ? 1 : 0);
            const size_t n_cnt = static_cast<size_t>(F) * cfg_.steps_per_token * batch_size * cfg_.n_regions * cfg_.d_model;
            h_stage_noise_.resize(n_cnt);
            std::normal_distribution<float> n01(0.0f, cfg_.cortical_noise_std);
            for (size_t i = 0; i < n_cnt; ++i) h_stage_noise_[i] = n01(noise_rng);
            noise_ptr = h_stage_noise_.data();
          }
          run_passive_step_impl(images, batch_size, task_ids, labels, scanpaths, n_fix,
                                eps_conn, kl_scale, true, lr, adam_step, aux, nullptr, noise_ptr);
        });
  }

  std::vector<std::array<float, 11>> run_active_stage(
      int steps, int batch_size, int n_saccades,
      const std::vector<int> &curriculum, const std::string &search_mode,
      float peak_lr, float end_lr, int warmup_steps, int decay_steps,
      int log_every, uint64_t seed) override {
    zero_moments();
    return vsearch_host::run_active_stage_loop(
        cfg_, steps, batch_size, n_saccades, curriculum, search_mode, peak_lr, end_lr,
        warmup_steps, decay_steps, log_every, seed,
        [&, noise_rng = std::mt19937_64(seed ^ 0xBF58476D1CE4E5B9ULL)](
            const float *images, const int32_t *task_ids, const int32_t *labels,
            const float *eps_conn, const float *eps_act, float kl_scale,
            float min_lstd, float lr, int adam_step, float *aux) mutable {
          const float *noise_ptr = nullptr;
          if (cfg_.cortical_noise_std > 0.0f) {
            const int F = (n_saccades + 1) + (cfg_.transient_precue ? 1 : 0);
            const size_t n_cnt = static_cast<size_t>(F) * cfg_.steps_per_token * batch_size * cfg_.n_regions * cfg_.d_model;
            h_stage_noise_.resize(n_cnt);
            std::normal_distribution<float> n01(0.0f, cfg_.cortical_noise_std);
            for (size_t i = 0; i < n_cnt; ++i) h_stage_noise_[i] = n01(noise_rng);
            noise_ptr = h_stage_noise_.data();
          }
          run_active_step_impl(images, batch_size, task_ids, labels, n_saccades,
                               eps_conn, eps_act, kl_scale, min_lstd, false,
                               true, lr, adam_step, aux, nullptr, noise_ptr);
        });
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
    ro_off_.off_haw = static_cast<uint32_t>(layout_.off("head_answer_w"));
    ro_off_.off_hab = static_cast<uint32_t>(layout_.off("head_answer_b"));
    ro_off_.off_hsw = static_cast<uint32_t>(layout_.off("head_saccade_w"));
    ro_off_.off_hsb = static_cast<uint32_t>(layout_.off("head_saccade_b"));
    ro_off_.off_lstd = static_cast<uint32_t>(layout_.off("saccade_log_std"));
    ro_off_.off_hvw = static_cast<uint32_t>(layout_.off("head_value_w"));
    ro_off_.off_hvb = static_cast<uint32_t>(layout_.off("head_value_b"));
    off_cfw_ = static_cast<uint32_t>(layout_.off("cue_fovea_w"));
    off_cfb_ = static_cast<uint32_t>(layout_.off("cue_fovea_b"));
    off_cpw_ = static_cast<uint32_t>(layout_.off("cue_periph_w"));
    off_cpb_ = static_cast<uint32_t>(layout_.off("cue_periph_b"));
    ro_off_.off_hpw = static_cast<uint32_t>(layout_.off("head_priority_w"));
    ro_off_.off_hpb = static_cast<uint32_t>(layout_.off("head_priority_b"));

    auto goff_if = [&](const std::string &nm) -> uint32_t {
      const auto &s = layout_.get(nm);
      return s.trainable ? static_cast<uint32_t>(s.grad_offset) : 0xFFFFFFFFu;
    };
    goff_wq_ = goff_if("core.W_Q");   goff_wk_ = goff_if("core.W_K");
    goff_wv_ = goff_if("core.W_V");   goff_wy_ = goff_if("core.W_Y");
    goff_cmu_ = goff_if("conn_mu");   goff_clv_ = goff_if("conn_logvar");
    goff_fc1w_ = goff_if("fovea_conv1_w"); goff_fc1b_ = goff_if("fovea_conv1_b");
    goff_fc2w_ = goff_if("fovea_conv2_w"); goff_fc2b_ = goff_if("fovea_conv2_b");
    ro_off_.goff_haw = goff_if("head_answer_w");  ro_off_.goff_hab = goff_if("head_answer_b");
    ro_off_.goff_hsw = goff_if("head_saccade_w"); ro_off_.goff_hsb = goff_if("head_saccade_b");
    ro_off_.goff_lstd = goff_if("saccade_log_std");
    ro_off_.goff_hvw = goff_if("head_value_w");   ro_off_.goff_hvb = goff_if("head_value_b");
    ro_off_.goff_hpw = goff_if("head_priority_w"); ro_off_.goff_hpb = goff_if("head_priority_b");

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

  void upload_graph_f() {
    const int N = cfg_.n_regions, NN = N * N;
    std::vector<float> gf(static_cast<size_t>(6) * NN);
    std::copy_n(graph_.c_anat_masked.data(), NN, gf.data() + 0u * NN);
    std::copy_n(graph_.m_new.data(),         NN, gf.data() + 1u * NN);
    std::copy_n(graph_.active_mask.data(),   NN, gf.data() + 2u * NN);
    std::copy_n(graph_.mu0.data(),           NN, gf.data() + 3u * NN);
    std::copy_n(graph_.inv_var0.data(),      NN, gf.data() + 4u * NN);
    std::copy_n(graph_.log_var0.data(),      NN, gf.data() + 5u * NN);
    if (!b_graph_f_.buf) {
      mtl_detail::with_arp([&]() { b_graph_f_.create(ctx_.dev, gf.size() * sizeof(float)); });
    }
    b_graph_f_.upload(gf.data(), gf.size() * sizeof(float));
  }

  void init_gpu_static_buffers(const float *A_hdk, const float *lam_n, const float *leak_n) {
    const int N = cfg_.n_regions, H = cfg_.n_heads, dk = cfg_.d_k;
    const int NN = N * N;

    mtl_detail::with_arp([&]() {
      b_dummy_.create(ctx_.dev, 64u, true);
      b_ds_s_.create(ctx_.dev, 64u, true);
      b_sens_bg_.create(ctx_.dev, 64u, true);
      b_params_.create(ctx_.dev, layout_.total_param_floats * sizeof(float), true);
      b_grads_.create(ctx_.dev, layout_.total_grad_floats * sizeof(float), true);
      b_madam_.create(ctx_.dev, layout_.total_grad_floats * sizeof(float), true);
      b_vadam_.create(ctx_.dev, layout_.total_grad_floats * sizeof(float), true);
      b_norm_part_.create(ctx_.dev, 260u * sizeof(float), true);
      b_ro_grads_.create(ctx_.dev, std::max<size_t>(16u, layout_.total_grad_floats - ro_off_.goff_haw) * sizeof(float), true);

      upload_graph_f();

      b_kl_vec_.create(ctx_.dev, NN * sizeof(float), true);
      b_ah_.create(ctx_.dev, static_cast<size_t>(H) * dk * dk * sizeof(float));
      b_ah_.upload(A_hdk, static_cast<size_t>(H) * dk * dk * sizeof(float));

      b_ll_.create(ctx_.dev, static_cast<size_t>(2 * N) * sizeof(float));
      {
        float *ll = b_ll_.f32();
        std::copy_n(lam_n, N, ll);
        std::copy_n(leak_n, N, ll + N);
      }

      std::vector<uint32_t> sm(layout_.trainable_slot_indices.size() * 4u, 0u);
      for (size_t k = 0; k < layout_.trainable_slot_indices.size(); ++k) {
        const auto &s = layout_.slots[layout_.trainable_slot_indices[k]];
        auto it = sb_by_name_.find(s.name);
        sm[k * 4u + 0u] = static_cast<uint32_t>(s.offset);
        sm[k * 4u + 1u] = static_cast<uint32_t>(s.grad_offset);
        sm[k * 4u + 2u] = static_cast<uint32_t>(s.nelem);
        sm[k * 4u + 3u] = (it != sb_by_name_.end()) ? it->second : 0xFFFFFFFFu;
      }
      b_slot_meta_.create(ctx_.dev, sm.size() * sizeof(uint32_t));
      b_slot_meta_.upload(sm.data(), sm.size() * sizeof(uint32_t));
    });
  }

  void ensure_workspace(int B, int F, bool need_bwd) {
    ensure_workspace_ext(B, F, cfg_.steps_per_token, F * cfg_.steps_per_token,
                         need_bwd, false, cfg_.cortical_noise_std > 0.0f);
  }

  void ensure_workspace_ext(int B, int F, int K, int T_tot_in, bool need_bwd,
                            bool need_traces, bool need_noise) {
    const int eff_T = std::max(1, T_tot_in);
    const int eff_K = std::max(1, K);
    if (B == alloc_B_ && F <= alloc_F_ && eff_K <= alloc_K_ && eff_T <= alloc_T_tot_ &&
        (!need_bwd || alloc_bwd_) && (!need_traces || alloc_traces_) && (!need_noise || alloc_noise_)) {
      return;
    }
    alloc_B_ = B;
    alloc_F_ = std::max(alloc_F_, F);
    alloc_K_ = std::max(alloc_K_, eff_K);
    alloc_T_tot_ = std::max(alloc_T_tot_, eff_T);
    alloc_bwd_ = alloc_bwd_ || need_bwd;
    alloc_traces_ = alloc_traces_ || need_traces;
    alloc_noise_ = alloc_noise_ || need_noise;

    const int N = cfg_.n_regions, H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, D = cfg_.d_model;
    const int NN = N * N, K_max = alloc_K_, max_lag = graph_.max_lag;
    const int P = cfg_.patch_size, P2 = P / 2, HW2 = P2 * P2;
    const int c1 = cfg_.fovea_c1, c2 = cfg_.fovea_c2;
    const int G = cfg_.periph_grid, GG = G * G;
    const int cp_in = cfg_.use_periph_radial ? 17 : 15;
    const int pc = cfg_.periph_channels, nb = cfg_.bilateral_mode ? 2 : 1;
    const int B_fov = (cfg_.bilateral_mode && cfg_.symmetric_motor) ? (2 * B) : B;

    per_in_stride_ = static_cast<uint32_t>(nb * GG * (cp_in + 1));
    fov_stride_ = static_cast<uint32_t>(6 * c2 + HW2 * c2 + 2 * D + 1);
    per_work_stride_ = static_cast<uint32_t>(2 * D + nb * (GG * pc + 4 * pc + 2 * D + 1));

    const size_t T_tot = static_cast<size_t>(alloc_T_tot_);
    const size_t patch_fix = static_cast<size_t>(B_fov) * P * P * 3;
    const size_t c1_cnt = static_cast<size_t>(B_fov) * P * P * c1;
    const size_t mp_cnt = static_cast<size_t>(B_fov) * HW2 * c1;
    const size_t c2_cnt = static_cast<size_t>(B_fov) * HW2 * c2;

    mtl_detail::with_arp([&]() {
      b_eps_conn_.create(ctx_.dev, static_cast<size_t>(B) * NN * sizeof(float));
      b_cep_.create(ctx_.dev, static_cast<size_t>(B) * NN * sizeof(float));
      b_zconn_.create(ctx_.dev, static_cast<size_t>(B) * NN * sizeof(float));
      b_dcep_.create(ctx_.dev, static_cast<size_t>(B) * NN * sizeof(float));

      b_ep_f_all_.create(ctx_.dev, static_cast<size_t>(alloc_F_) * B_fov * 12u * sizeof(float));
      b_patches_all_.create(ctx_.dev, static_cast<size_t>(alloc_F_) * patch_fix * sizeof(float));
      b_per_in_all_.create(ctx_.dev, static_cast<size_t>(alloc_F_) * B * per_in_stride_ * sizeof(float));

      b_c1_y_.create(ctx_.dev, c1_cnt * sizeof(float));
      b_mp_y_.create(ctx_.dev, mp_cnt * sizeof(float));
      b_mp_win_.create(ctx_.dev, mp_cnt * sizeof(uint32_t));
      b_c2_y_.create(ctx_.dev, c2_cnt * sizeof(float));
      b_fov_wk_.create(ctx_.dev, static_cast<size_t>(B_fov) * fov_stride_ * sizeof(float));
      b_fov_out_.create(ctx_.dev, static_cast<size_t>(B_fov) * D * sizeof(float));
      b_per_wk_.create(ctx_.dev, static_cast<size_t>(B) * per_work_stride_ * sizeof(float));
      b_core_in_.create(ctx_.dev, static_cast<size_t>(B) * N * D * sizeof(float));

      const size_t ds_s_cnt = std::max<size_t>(
          16u, std::max(static_cast<size_t>(2 * K_max), T_tot) * static_cast<size_t>(B) * N * H);
      b_ds_s_.create(ctx_.dev, ds_s_cnt * sizeof(float));

      if (alloc_bwd_) {
        b_dc2_y_.create(ctx_.dev, c2_cnt * sizeof(float));
        b_dmp_y_.create(ctx_.dev, mp_cnt * sizeof(float));
        b_dc1_y_.create(ctx_.dev, c1_cnt * sizeof(float));
        b_conv_scr_.create(ctx_.dev, std::max(c1_cnt, c2_cnt) * sizeof(float));
        b_dgain_b_.create(ctx_.dev, static_cast<size_t>(B_fov) * c2 * sizeof(float));
        b_sens_bg_.create(ctx_.dev, static_cast<size_t>(B_fov) * sens_stride_ * sizeof(float));
        b_d_core_in_.create(ctx_.dev, static_cast<size_t>(B) * N * D * sizeof(float));
        b_dx_tl_.create(ctx_.dev, T_tot * B * N * D * sizeof(float));
        b_dy_seeds_.create(ctx_.dev, static_cast<size_t>(alloc_F_) * B * N * D * sizeof(float));
        b_dm_cur_.create(ctx_.dev, static_cast<size_t>(B) * N * H * dk * dv * sizeof(float));
        b_m_ckpts_.create(ctx_.dev, static_cast<size_t>(std::max(1, alloc_F_ - 1)) * B * N * H * dk * dv * sizeof(float));
        b_m_fix_.create(ctx_.dev, static_cast<size_t>(K_max + 1) * B * N * H * dk * dv * sizeof(float));
      } else {
        b_dc2_y_.create(ctx_.dev, 64u);
        b_dmp_y_.create(ctx_.dev, 64u);
        b_dc1_y_.create(ctx_.dev, 64u);
        b_conv_scr_.create(ctx_.dev, 64u);
        b_dgain_b_.create(ctx_.dev, 64u);
        b_sens_bg_.create(ctx_.dev, 64u);
        b_d_core_in_.create(ctx_.dev, 64u);
        b_dx_tl_.create(ctx_.dev, 64u);
        b_dy_seeds_.create(ctx_.dev, 64u);
        b_dm_cur_.create(ctx_.dev, 64u);
        b_m_ckpts_.create(ctx_.dev, 64u);
        b_m_fix_.create(ctx_.dev, 64u);
      }

      b_ytl_.create(ctx_.dev, (static_cast<size_t>(max_lag) + T_tot) * B * N * D * sizeof(float));
      b_mcur_.create(ctx_.dev, static_cast<size_t>(B) * N * H * dk * dv * sizeof(float));
    });

    const size_t kbn_d = static_cast<size_t>(alloc_bwd_ ? K_max : 1) * B * N * D;
    const size_t kbnh_dk = static_cast<size_t>(alloc_bwd_ ? K_max : 1) * B * N * H * dk;
    const size_t kbnh_dv = static_cast<size_t>(alloc_bwd_ ? K_max : 1) * B * N * H * dv;
    const size_t kbnh = static_cast<size_t>(alloc_bwd_ ? K_max : 1) * B * N * H;
    const size_t bn = static_cast<size_t>(B) * N;
    const size_t tr_tbnd = T_tot * static_cast<size_t>(B) * N * D;

    nnz_in_ = static_cast<uint32_t>(graph_.in_srcs.size());
    nnz_out_ = static_cast<uint32_t>(graph_.out_dsts.size());
    std::vector<uint32_t> cu(38u + (N + 1u + 2u * nnz_in_) + (N + 1u + 2u * nnz_out_), 0u);
    cu[0] = off_wq_;  cu[1] = off_wk_;  cu[2] = off_wv_;  cu[3] = off_wy_;
    cu[4] = off_lng_; cu[5] = off_lnb_;
    cu[6] = goff_wq_; cu[7] = goff_wk_; cu[8] = goff_wv_; cu[9] = goff_wy_;

    size_t cur = 0;
    auto cw = [&](uint32_t idx, size_t cnt) {
      cu[idx] = static_cast<uint32_t>(cur);
      cur += std::max<size_t>(cnt, 16u);
    };
    cw(10, kbn_d);
    cw(16, kbnh_dk);
    cw(17, kbnh_dk);
    cw(18, kbnh_dv);
    cw(20, kbnh_dv);
    if (alloc_bwd_) {
      cw(11, kbnh_dk);
      cw(12, kbnh_dk);
      cw(13, kbnh_dk);
      cw(14, kbnh_dk);
      cw(15, kbnh_dk);
      cw(19, kbnh_dv);
      cw(21, kbnh * 2u);
      cw(22, cfg_.use_ln ? kbn_d : 16u);
      cw(23, cfg_.use_ln ? kbnh : 16u);
      cw(24, kbnh_dv);
      cw(25, kbn_d);
      cw(26, bn * D);
      cw(27, kbnh_dk);
      cw(28, kbnh_dk);
      cw(29, kbnh_dk);
      cw(30, kbnh_dk);
      cw(31, kbnh_dv);
    }
    cw(34, N);
    cw(35, alloc_noise_ ? tr_tbnd : 16u);
    cw(36, alloc_traces_ ? tr_tbnd : 16u);
    cw(37, (alloc_traces_ && alloc_bwd_) ? tr_tbnd : 16u);
    off_lesion_ = cu[34];
    off_noise_ = cu[35];
    off_xtr_dxtr_ = cu[36];
    off_dytr_ = cu[37];
    cu[32] = 38u;
    const uint32_t out_base = 38u + static_cast<uint32_t>(N + 1u + 2u * nnz_in_);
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
    mtl_detail::with_arp([&]() {
      b_cort_u_.create(ctx_.dev, cu.size() * sizeof(uint32_t));
      b_cort_u_.upload(cu.data(), cu.size() * sizeof(uint32_t));
      b_cort_wk_.create(ctx_.dev, cur * sizeof(float));
    });
    if (lesion_mask_.size() == static_cast<size_t>(N)) {
      std::copy_n(lesion_mask_.data(), lesion_mask_.size(), b_cort_wk_.f32() + off_lesion_);
    }
  }

  void upload_eps_conn(int B, int NN, const float *eps_conn) {
    if (eps_conn) {
      b_eps_conn_.upload(eps_conn, static_cast<size_t>(B) * NN * sizeof(float));
    } else {
      std::fill_n(b_eps_conn_.f32(), static_cast<size_t>(B) * NN, 0.0f);
    }
  }

  void dispatch_conn_fwd(id<MTLComputeCommandEncoder> enc, int B) {
    const uint32_t NN = static_cast<uint32_t>(cfg_.n_regions * cfg_.n_regions);
    struct PC {
      uint32_t mode, B, NN, freeze_conn, off_cmu, off_clv, goff_cmu, goff_clv;
      float coupling_g, kl_w;
    } pc{0u, static_cast<uint32_t>(B), NN, cfg_.freeze_conn ? 1u : 0u,
         off_cmu_, off_clv_, goff_cmu_, goff_clv_, cfg_.coupling_g, 0.0f};
    mtl_detail::encode_dispatch<8>(
        enc, ctx_.pipes->p_conn,
        {&b_params_, &b_graph_f_, &b_eps_conn_, &b_cep_, &b_zconn_, &b_dcep_, &b_grads_, &b_kl_vec_},
        pc, (static_cast<uint32_t>(B) * NN + 63u) / 64u, 64u);
  }

  void dispatch_conn_bwd(id<MTLComputeCommandEncoder> enc, int B, float kl_scale,
                         bool kl_preweighted = false) {
    if (cfg_.freeze_conn) return;
    const uint32_t NN = static_cast<uint32_t>(cfg_.n_regions * cfg_.n_regions);
    struct PC {
      uint32_t mode, B, NN, freeze_conn, off_cmu, off_clv, goff_cmu, goff_clv;
      float coupling_g, kl_w;
    } pc{1u, static_cast<uint32_t>(B), NN, 0u,
         off_cmu_, off_clv_, goff_cmu_, goff_clv_, cfg_.coupling_g,
         kl_preweighted ? kl_scale : (kl_scale * cfg_.kl_beta)};
    mtl_detail::encode_dispatch<8>(
        enc, ctx_.pipes->p_conn,
        {&b_params_, &b_graph_f_, &b_eps_conn_, &b_cep_, &b_zconn_, &b_dcep_, &b_grads_, &b_kl_vec_},
        pc, (NN + 63u) / 64u, 64u);
  }

  void dispatch_sensory_fwd(id<MTLComputeCommandEncoder> enc, int f, int B) {
    const uint32_t P = static_cast<uint32_t>(cfg_.patch_size);
    const uint32_t P2 = P >> 1u, HW2 = P2 * P2;
    const uint32_t c1 = static_cast<uint32_t>(cfg_.fovea_c1), c2 = static_cast<uint32_t>(cfg_.fovea_c2);
    const uint32_t D = static_cast<uint32_t>(cfg_.d_model), N = static_cast<uint32_t>(cfg_.n_regions);
    const uint32_t GG = static_cast<uint32_t>(cfg_.periph_grid * cfg_.periph_grid);
    const uint32_t cp_in = cfg_.use_periph_radial ? 17u : 15u;
    const uint32_t pc_ch = static_cast<uint32_t>(cfg_.periph_channels);
    const bool sym_motor = (cfg_.bilateral_mode && cfg_.symmetric_motor);
    const uint32_t B_fov = sym_motor ? static_cast<uint32_t>(2 * B) : static_cast<uint32_t>(B);
    const uint32_t pat_base = static_cast<uint32_t>(f) * B_fov * P * P * 3u;
    const size_t ep_byte_off = static_cast<size_t>(f) * B_fov * 12u * sizeof(float);
    const size_t per_byte_off = static_cast<size_t>(f) * B * per_in_stride_ * sizeof(float);

    struct ConvPC {
      uint32_t mode, B, H, W, Ci, Co, has_gain, off_w, off_b, goff_w, goff_b, x_base, y_base, gain_base;
    };
    ConvPC pc1{0u, B_fov, P, P, 3u, c1, 0u, off_fc1w_, off_fc1b_, goff_fc1w_, goff_fc1b_, pat_base, 0u, 0u};
    mtl_detail::encode_dispatch<9>(
        enc, ctx_.pipes->p_conv,
        {&b_params_, &b_patches_all_, &b_c1_y_, &b_dummy_, &b_dc1_y_, &b_conv_scr_, &b_dummy_, &b_dummy_, &b_grads_},
        pc1, (B_fov * P * P * c1 + 63u) / 64u, 64u);

    struct MpPC { uint32_t mode, B, H, W, C, x_base, y_base, win_base; } mp{0u, B_fov, P, P, c1, 0u, 0u, 0u};
    mtl_detail::encode_dispatch<5>(
        enc, ctx_.pipes->p_mp,
        {&b_c1_y_, &b_mp_y_, &b_mp_win_, &b_dmp_y_, &b_dc1_y_},
        mp, (B_fov * HW2 * c1 + 63u) / 64u, 64u);

    struct FovPC {
      uint32_t mode, B, HW2, P2, C2, D, use_td, fov_stride, sens_stride, n_tasks;
      uint32_t off_te, off_cfw, off_cfb, off_fow, off_fob, off_flng, off_flnb;
      uint32_t sgoff_fow, sgoff_fob, sgoff_flng, sgoff_flnb, sgoff_cfw, sgoff_cfb, sgoff_te;
    } fpc{2u, B_fov, HW2, P2, c2, D, cfg_.use_topdown_gain ? 1u : 0u,
          fov_stride_, sens_stride_, static_cast<uint32_t>(cfg_.n_tasks),
          off_te_, off_cfw_, off_cfb_, off_fow_, off_fob_, off_flng_, off_flnb_,
          sgoff_fow_, sgoff_fob_, sgoff_flng_, sgoff_flnb_, sgoff_cfw_, sgoff_cfb_, sgoff_te_};
    if (cfg_.use_topdown_gain) {
      mtl_detail::encode_dispatch<8>(
          enc, ctx_.pipes->p_fov,
          {&b_params_, &b_ep_f_all_, &b_c2_y_, &b_fov_wk_, &b_fov_out_, &b_dc2_y_, &b_dummy_, &b_sens_bg_},
          {0u, ep_byte_off, 0u, 0u, 0u, 0u, 0u, 0u},
          fpc, B_fov, 64u);
    }

    ConvPC pc2{0u, B_fov, P2, P2, c1, c2, cfg_.use_topdown_gain ? 1u : 0u,
               off_fc2w_, off_fc2b_, goff_fc2w_, goff_fc2b_, 0u, 0u, fov_stride_};
    mtl_detail::encode_dispatch<9>(
        enc, ctx_.pipes->p_conv,
        {&b_params_, &b_mp_y_, &b_c2_y_, &b_fov_wk_, &b_dc2_y_, &b_conv_scr_, &b_dmp_y_, &b_dgain_b_, &b_grads_},
        pc2, (B_fov * HW2 * c2 + 63u) / 64u, 64u);

    fpc.mode = 0u;
    mtl_detail::encode_dispatch<8>(
        enc, ctx_.pipes->p_fov,
        {&b_params_, &b_ep_f_all_, &b_c2_y_, &b_fov_wk_, &b_fov_out_, &b_dc2_y_, &b_dummy_, &b_sens_bg_},
        {0u, ep_byte_off, 0u, 0u, 0u, 0u, 0u, 0u},
        fpc, B_fov, 64u);

    struct PerPC {
      uint32_t flags, B, N, D, GG, cp_in, pc_ch, n_tasks, per_in_stride, per_work_stride, sens_stride;
      uint32_t off_te, off_pew, off_peb, off_pcw, off_pcb, off_pow, off_pob, off_plng, off_plnb, off_cpw, off_cpb;
      uint32_t sgoff_pew, sgoff_pcw, sgoff_pow, sgoff_plng, sgoff_cpw, sgoff_te;
      uint32_t roi_pack_r, roi_pack_l;
    } ppc{(cfg_.use_topdown_gain ? 2u : 0u) | (cfg_.bilateral_mode ? 4u : 0u) | (sym_motor ? 8u : 0u),
          static_cast<uint32_t>(B), N, D, GG, cp_in, pc_ch, static_cast<uint32_t>(cfg_.n_tasks),
          per_in_stride_, per_work_stride_, sens_stride_,
          off_te_, off_pew_, off_peb_, off_pcw_, off_pcb_, off_pow_, off_pob_, off_plng_, off_plnb_, off_cpw_, off_cpb_,
          sgoff_pew_, sgoff_pcw_, sgoff_pow_, sgoff_plng_, sgoff_cpw_, sgoff_te_,
          cfg_.pack_sensory_rois_r(), cfg_.pack_sensory_rois_l()};
    mtl_detail::encode_dispatch<8>(
        enc, ctx_.pipes->p_per,
        {&b_params_, &b_ep_f_all_, &b_per_in_all_, &b_per_wk_, &b_fov_out_, &b_core_in_, &b_dummy_, &b_sens_bg_},
        {0u, ep_byte_off, per_byte_off, 0u, 0u, 0u, 0u, 0u},
        ppc, static_cast<uint32_t>(B), 64u);
  }

  void dispatch_sensory_bwd(id<MTLComputeCommandEncoder> enc, int f, int B) {
    const uint32_t P = static_cast<uint32_t>(cfg_.patch_size);
    const uint32_t P2 = P >> 1u, HW2 = P2 * P2;
    const uint32_t c1 = static_cast<uint32_t>(cfg_.fovea_c1), c2 = static_cast<uint32_t>(cfg_.fovea_c2);
    const uint32_t D = static_cast<uint32_t>(cfg_.d_model), N = static_cast<uint32_t>(cfg_.n_regions);
    const uint32_t GG = static_cast<uint32_t>(cfg_.periph_grid * cfg_.periph_grid);
    const uint32_t cp_in = cfg_.use_periph_radial ? 17u : 15u;
    const uint32_t pc_ch = static_cast<uint32_t>(cfg_.periph_channels);
    const bool sym_motor = (cfg_.bilateral_mode && cfg_.symmetric_motor);
    const uint32_t B_fov = sym_motor ? static_cast<uint32_t>(2 * B) : static_cast<uint32_t>(B);
    const uint32_t pat_base = static_cast<uint32_t>(f) * B_fov * P * P * 3u;
    const size_t ep_byte_off = static_cast<size_t>(f) * B_fov * 12u * sizeof(float);
    const size_t per_byte_off = static_cast<size_t>(f) * B * per_in_stride_ * sizeof(float);

    struct PerPC {
      uint32_t flags, B, N, D, GG, cp_in, pc_ch, n_tasks, per_in_stride, per_work_stride, sens_stride;
      uint32_t off_te, off_pew, off_peb, off_pcw, off_pcb, off_pow, off_pob, off_plng, off_plnb, off_cpw, off_cpb;
      uint32_t sgoff_pew, sgoff_pcw, sgoff_pow, sgoff_plng, sgoff_cpw, sgoff_te;
      uint32_t roi_pack_r, roi_pack_l;
    } ppc{1u | (cfg_.use_topdown_gain ? 2u : 0u) | (cfg_.bilateral_mode ? 4u : 0u) | (sym_motor ? 8u : 0u),
          static_cast<uint32_t>(B), N, D, GG, cp_in, pc_ch, static_cast<uint32_t>(cfg_.n_tasks),
          per_in_stride_, per_work_stride_, sens_stride_,
          off_te_, off_pew_, off_peb_, off_pcw_, off_pcb_, off_pow_, off_pob_, off_plng_, off_plnb_, off_cpw_, off_cpb_,
          sgoff_pew_, sgoff_pcw_, sgoff_pow_, sgoff_plng_, sgoff_cpw_, sgoff_te_,
          cfg_.pack_sensory_rois_r(), cfg_.pack_sensory_rois_l()};
    mtl_detail::encode_dispatch<8>(
        enc, ctx_.pipes->p_per,
        {&b_params_, &b_ep_f_all_, &b_per_in_all_, &b_per_wk_, &b_fov_out_, &b_core_in_, &b_d_core_in_, &b_sens_bg_},
        {0u, ep_byte_off, per_byte_off, 0u, 0u, 0u, 0u, 0u},
        ppc, static_cast<uint32_t>(B), 64u);

    struct FovPC {
      uint32_t mode, B, HW2, P2, C2, D, use_td, fov_stride, sens_stride, n_tasks;
      uint32_t off_te, off_cfw, off_cfb, off_fow, off_fob, off_flng, off_flnb;
      uint32_t sgoff_fow, sgoff_fob, sgoff_flng, sgoff_flnb, sgoff_cfw, sgoff_cfb, sgoff_te;
    } fpc{1u, B_fov, HW2, P2, c2, D, cfg_.use_topdown_gain ? 1u : 0u,
          fov_stride_, sens_stride_, static_cast<uint32_t>(cfg_.n_tasks),
          off_te_, off_cfw_, off_cfb_, off_fow_, off_fob_, off_flng_, off_flnb_,
          sgoff_fow_, sgoff_fob_, sgoff_flng_, sgoff_flnb_, sgoff_cfw_, sgoff_cfb_, sgoff_te_};
    mtl_detail::encode_dispatch<8>(
        enc, ctx_.pipes->p_fov,
        {&b_params_, &b_ep_f_all_, &b_c2_y_, &b_fov_wk_, &b_fov_out_, &b_dc2_y_, &b_fov_out_, &b_sens_bg_},
        {0u, ep_byte_off, 0u, 0u, 0u, 0u, 0u, 0u},
        fpc, B_fov, 64u);

    struct ConvPC {
      uint32_t mode, B, H, W, Ci, Co, has_gain, off_w, off_b, goff_w, goff_b, x_base, y_base, gain_base;
    };
    ConvPC pc2{1u, B_fov, P2, P2, c1, c2, cfg_.use_topdown_gain ? 1u : 0u,
               off_fc2w_, off_fc2b_, goff_fc2w_, goff_fc2b_, 0u, 0u, fov_stride_};
    mtl_detail::encode_dispatch<9>(
        enc, ctx_.pipes->p_conv,
        {&b_params_, &b_mp_y_, &b_c2_y_, &b_fov_wk_, &b_dc2_y_, &b_conv_scr_, &b_dmp_y_, &b_dgain_b_, &b_grads_},
        pc2, B_fov * c2, 64u);

    pc2.mode = 2u;
    mtl_detail::encode_dispatch<9>(
        enc, ctx_.pipes->p_conv,
        {&b_params_, &b_mp_y_, &b_c2_y_, &b_fov_wk_, &b_dc2_y_, &b_conv_scr_, &b_dmp_y_, &b_dgain_b_, &b_grads_},
        pc2, (B_fov * HW2 * c1 + 63u) / 64u, 64u);

    pc2.mode = 3u;
    mtl_detail::encode_dispatch<9>(
        enc, ctx_.pipes->p_conv,
        {&b_params_, &b_mp_y_, &b_c2_y_, &b_fov_wk_, &b_dc2_y_, &b_conv_scr_, &b_dmp_y_, &b_dgain_b_, &b_grads_},
        pc2, 9u * c1 * c2 + c2, 64u);

    if (cfg_.use_topdown_gain) {
      fpc.mode = 3u;
      mtl_detail::encode_dispatch<8>(
          enc, ctx_.pipes->p_fov,
          {&b_params_, &b_ep_f_all_, &b_c2_y_, &b_fov_wk_, &b_fov_out_, &b_dc2_y_, &b_dgain_b_, &b_sens_bg_},
          {0u, ep_byte_off, 0u, 0u, 0u, 0u, 0u, 0u},
          fpc, B_fov, 64u);
    }

    struct MpPC { uint32_t mode, B, H, W, C, x_base, y_base, win_base; } mp{1u, B_fov, P, P, c1, 0u, 0u, 0u};
    mtl_detail::encode_dispatch<5>(
        enc, ctx_.pipes->p_mp,
        {&b_c1_y_, &b_mp_y_, &b_mp_win_, &b_dmp_y_, &b_dc1_y_},
        mp, (B_fov * HW2 * c1 + 63u) / 64u, 64u);

    ConvPC pc1{1u, B_fov, P, P, 3u, c1, 0u, off_fc1w_, off_fc1b_, goff_fc1w_, goff_fc1b_, pat_base, 0u, 0u};
    mtl_detail::encode_dispatch<9>(
        enc, ctx_.pipes->p_conv,
        {&b_params_, &b_patches_all_, &b_c1_y_, &b_dummy_, &b_dc1_y_, &b_conv_scr_, &b_dummy_, &b_dummy_, &b_grads_},
        pc1, B_fov * c1, 64u);

    pc1.mode = 3u;
    mtl_detail::encode_dispatch<9>(
        enc, ctx_.pipes->p_conv,
        {&b_params_, &b_patches_all_, &b_c1_y_, &b_dummy_, &b_dc1_y_, &b_conv_scr_, &b_dummy_, &b_dummy_, &b_grads_},
        pc1, 9u * 3u * c1 + c1, 64u);
  }

  void dispatch_cort_fwd_step(id<MTLComputeCommandEncoder> enc, int B, int f, int ks, int gstep,
                              bool save_bwd, bool save_ckpt,
                              bool has_noise = false, bool save_xtr = false,
                              bool save_s = false, uint32_t s_base = 0u) {
    const uint32_t N = static_cast<uint32_t>(cfg_.n_regions), H = static_cast<uint32_t>(cfg_.n_heads);
    const uint32_t dk = static_cast<uint32_t>(cfg_.d_k), dv = static_cast<uint32_t>(cfg_.d_v), D = static_cast<uint32_t>(cfg_.d_model);
    const uint32_t bn = static_cast<uint32_t>(B) * N, bnh = bn * H;
    const uint32_t f_p1 = (cfg_.per_region_weights ? 1u : 0u) | (cfg_.norm_kq ? 2u : 0u) |
                          (save_bwd ? 16u : 0u) | (static_cast<uint32_t>(cfg_.act_kind & 7) << 5u) |
                          (has_lesion_ ? 256u : 0u) | (has_noise ? 512u : 0u) |
                          (save_xtr ? 1024u : 0u);
    const uint32_t ks_use = save_bwd ? static_cast<uint32_t>(ks) : 0u;

    struct P1PC {
      uint32_t mode, flags, B, N, H, dk, dv, D, max_lag, gstep, ks, nnz;
      float input_sat;
    } p1_pc{0u, f_p1, static_cast<uint32_t>(B), N, H, dk, dv, D,
            static_cast<uint32_t>(graph_.max_lag), static_cast<uint32_t>(gstep), ks_use, nnz_in_, 3.0f};
    mtl_detail::encode_dispatch<7>(
        enc, ctx_.pipes->p_cp1,
        {&b_params_, &b_ah_, &b_cort_u_, &b_cep_, &b_core_in_, &b_ytl_, &b_cort_wk_},
        p1_pc, bn, 64u);

    struct MUPC {
      uint32_t mode, B, N, H, dk, dv, ks_or_K, ckpt_idx, flags, s_base;
    } mu_pc{0u, static_cast<uint32_t>(B), N, H, dk, dv, ks_use,
            static_cast<uint32_t>(std::max(0, f - 1)),
            (cfg_.delta_rule ? 1u : 0u) | (save_ckpt ? 2u : 0u) | (save_s ? 4u : 0u),
            s_base};
    mtl_detail::encode_dispatch<7>(
        enc, ctx_.pipes->p_cmu,
        {&b_cort_u_, &b_cort_wk_, &b_mcur_, &b_m_ckpts_, &b_m_fix_, &b_ll_, &b_ds_s_},
        mu_pc, bnh, 64u);

    struct WYPC {
      uint32_t flags, B, N, H, dv, D, max_lag, write_slot, ks;
    } wy_pc{(cfg_.per_region_weights ? 1u : 0u) | (cfg_.use_block_residual ? 2u : 0u) |
                (cfg_.use_ln ? 4u : 0u) | (save_bwd ? 16u : 0u) | (has_lesion_ ? 256u : 0u),
            static_cast<uint32_t>(B), N, H, dv, D, static_cast<uint32_t>(graph_.max_lag),
            static_cast<uint32_t>(gstep + graph_.max_lag), ks_use};
    mtl_detail::encode_dispatch<4>(
        enc, ctx_.pipes->p_cwy,
        {&b_params_, &b_cort_u_, &b_cort_wk_, &b_ytl_},
        wy_pc, bn, 64u);
  }

  void dispatch_cort_bwd_segment(id<MTLComputeCommandEncoder> enc, int B, int f, int K,
                                 int t0_step, int T_tot,
                                 bool has_noise, bool has_dx_tr, bool add_dy_tr, bool has_ds_tr) {
    if (K <= 0) return;
    const uint32_t N = static_cast<uint32_t>(cfg_.n_regions), H = static_cast<uint32_t>(cfg_.n_heads);
    const uint32_t dk = static_cast<uint32_t>(cfg_.d_k), dv = static_cast<uint32_t>(cfg_.d_v), D = static_cast<uint32_t>(cfg_.d_model);
    const uint32_t bn = static_cast<uint32_t>(B) * N, bnh = bn * H;
    const uint32_t max_lag = static_cast<uint32_t>(graph_.max_lag);
    const size_t dy_seed_byte_off = static_cast<size_t>(f) * B * N * D * sizeof(float);

    struct MUPC {
      uint32_t mode, B, N, H, dk, dv, ks_or_K, ckpt_idx, flags, s_base;
    } mu_load{1u, static_cast<uint32_t>(B), N, H, dk, dv, 0u,
              static_cast<uint32_t>(std::max(0, f - 1)), (f == 0) ? 2u : 0u, 0u};
    mtl_detail::encode_dispatch<7>(
        enc, ctx_.pipes->p_cmu,
        {&b_cort_u_, &b_cort_wk_, &b_mcur_, &b_m_ckpts_, &b_m_fix_, &b_ll_, &b_ds_s_},
        mu_load, bnh, 64u);

    const uint32_t f_p1 = (cfg_.per_region_weights ? 1u : 0u) | (cfg_.norm_kq ? 2u : 0u) |
                          16u | (static_cast<uint32_t>(cfg_.act_kind & 7) << 5u) |
                          (has_lesion_ ? 256u : 0u) | (has_noise ? 512u : 0u);
    struct P1PC {
      uint32_t mode, flags, B, N, H, dk, dv, D, max_lag, gstep, ks, nnz;
      float input_sat;
    };
    for (int ks = 0; ks < K; ++ks) {
      P1PC p1_pc{0u, f_p1, static_cast<uint32_t>(B), N, H, dk, dv, D,
                 max_lag, static_cast<uint32_t>(t0_step + ks), static_cast<uint32_t>(ks), nnz_in_, 3.0f};
      mtl_detail::encode_dispatch<7>(
          enc, ctx_.pipes->p_cp1,
          {&b_params_, &b_ah_, &b_cort_u_, &b_cep_, &b_core_in_, &b_ytl_, &b_cort_wk_},
          p1_pc, bn, 64u);
    }

    MUPC mu_scan{2u, static_cast<uint32_t>(B), N, H, dk, dv, static_cast<uint32_t>(K), 0u,
                 (cfg_.delta_rule ? 1u : 0u) | (has_ds_tr ? 4u : 0u),
                 has_ds_tr ? (static_cast<uint32_t>(K) * bnh) : 0u};
    mtl_detail::encode_dispatch<7>(
        enc, ctx_.pipes->p_cmu,
        {&b_cort_u_, &b_cort_wk_, &b_mcur_, &b_m_ckpts_, &b_m_fix_, &b_ll_, &b_ds_s_},
        mu_scan, bnh, 64u);

    if (cfg_.use_ln) {
      struct WYPC {
        uint32_t flags, B, N, H, dv, D, max_lag, write_slot, ks;
      };
      for (int ks = 0; ks < K; ++ks) {
        WYPC wy_pc{(cfg_.per_region_weights ? 1u : 0u) | (cfg_.use_block_residual ? 2u : 0u) | 4u | 16u |
                       (has_lesion_ ? 256u : 0u),
                   static_cast<uint32_t>(B), N, H, dv, D, max_lag,
                   static_cast<uint32_t>(t0_step + ks) + max_lag, static_cast<uint32_t>(ks)};
        mtl_detail::encode_dispatch<4>(
            enc, ctx_.pipes->p_cwy,
            {&b_params_, &b_cort_u_, &b_cort_wk_, &b_ytl_},
            wy_pc, bn, 64u);
      }
    }

    mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_d_core_in_,
                                  static_cast<uint32_t>(B) * N * D);

    struct BWYPC { uint32_t flags, B, N, H, dv, D, gstep, ks, T_tot, nnz; };
    struct BMSPC { uint32_t mode, B, N, H, dk, dv, ks_or_K, flags, s_K; };
    struct BQKVPC { uint32_t mode, flags, B, N, H, dk, dv, D, max_lag, gstep, ks, nnz; };
    const uint32_t qb_flags = (cfg_.per_region_weights ? 1u : 0u) | (cfg_.norm_kq ? 2u : 0u) |
                              (has_dx_tr ? 4u : 0u) | (static_cast<uint32_t>(cfg_.act_kind & 7) << 5u) |
                              (has_lesion_ ? 256u : 0u);

    for (int ks = K - 1; ks >= 0; --ks) {
      const uint32_t gstep = static_cast<uint32_t>(t0_step + ks);
      const uint32_t wy_fl = (cfg_.per_region_weights ? 1u : 0u) | (cfg_.use_block_residual ? 2u : 0u) |
                             (cfg_.use_ln ? 4u : 0u) | ((ks == K - 1) ? 8u : 0u) |
                             (add_dy_tr ? 16u : 0u) | (has_lesion_ ? 256u : 0u);
      BWYPC bwypc{wy_fl, static_cast<uint32_t>(B), N, H, dv, D, gstep, static_cast<uint32_t>(ks),
                  static_cast<uint32_t>(T_tot), nnz_out_};
      mtl_detail::encode_dispatch<6>(
          enc, ctx_.pipes->p_cbwy,
          {&b_params_, &b_cort_u_, &b_cep_, &b_dx_tl_, &b_dy_seeds_, &b_cort_wk_},
          {0u, 0u, 0u, 0u, dy_seed_byte_off, 0u},
          bwypc, bn, 64u);

      BMSPC bmspc{0u, static_cast<uint32_t>(B), N, H, dk, dv, static_cast<uint32_t>(ks),
                  (cfg_.delta_rule ? 1u : 0u) | (has_ds_tr ? 2u : 0u), static_cast<uint32_t>(K)};
      mtl_detail::encode_dispatch<6>(
          enc, ctx_.pipes->p_cbms,
          {&b_cort_u_, &b_cort_wk_, &b_m_fix_, &b_dm_cur_, &b_ll_, &b_ds_s_},
          bmspc, bnh, 64u);

      BQKVPC bqpc{0u, qb_flags, static_cast<uint32_t>(B), N, H, dk, dv, D, max_lag, gstep, static_cast<uint32_t>(ks), nnz_in_};
      mtl_detail::encode_dispatch<9>(
          enc, ctx_.pipes->p_cbqkv,
          {&b_params_, &b_ah_, &b_cort_u_, &b_cep_, &b_ytl_, &b_cort_wk_, &b_dx_tl_, &b_dcep_, &b_d_core_in_},
          bqpc, bn, 64u);
    }

    struct WGPC { uint32_t which, K, B, N, H, dk, dv, D, per_reg_w; };
    const uint32_t nw = cfg_.per_region_weights ? (N * H) : H;
    for (uint32_t w = 0u; w < 4u; ++w) {
      if ((w == 1u && goff_wk_ == 0xFFFFFFFFu) || (w == 2u && goff_wv_ == 0xFFFFFFFFu)) continue;
      uint32_t cnt = (w == 3u) ? (nw * dv * D) : (w == 2u ? (nw * D * dv) : (nw * D * dk));
      WGPC wgpc{w, static_cast<uint32_t>(K), static_cast<uint32_t>(B), N, H, dk, dv, D, cfg_.per_region_weights ? 1u : 0u};
      mtl_detail::encode_dispatch<3>(
          enc, ctx_.pipes->p_cwg,
          {&b_cort_u_, &b_cort_wk_, &b_grads_},
          wgpc, (cnt + 63u) / 64u, 64u);
    }
  }

  float compute_kl_readback(int NN) const {
    if (cfg_.freeze_conn) return 0.0f;
    const float *kv = b_kl_vec_.f32();
    double sum = 0.0;
    for (int i = 0; i < NN; ++i) sum += kv[i];
    return static_cast<float>(sum);
  }

  void run_bwd_and_opt(
      int B, int F, int K, int T_tot, bool has_noise, float kl_scale,
      bool apply_opt, float lr, int adam_step,
      std::map<std::string, std::vector<float>> *out_grads) {
    const uint32_t B_fov = (cfg_.bilateral_mode && cfg_.symmetric_motor)
                               ? static_cast<uint32_t>(2 * B)
                               : static_cast<uint32_t>(B);
    bool any_frozen = false;
    for (uint8_t fr : slot_frozen_) {
      if (fr) { any_frozen = true; break; }
    }

    struct OptPC {
      uint32_t mode, B, n_tr_slots, sens_stride, total_grad_floats, num_norm_wg;
      float lr, grad_clip, inv_bc1, inv_bc2;
    };
    const uint32_t n_tr = static_cast<uint32_t>(layout_.trainable_slot_indices.size());
    const uint32_t tg = static_cast<uint32_t>(layout_.total_grad_floats);
    const uint32_t n_nwg = std::min(256u, (tg + 255u) / 256u);
    const float inv_bc1 = apply_opt ? (1.0f / (1.0f - std::pow(0.9f, static_cast<float>(adam_step)))) : 1.0f;
    const float inv_bc2 = apply_opt ? (1.0f / (1.0f - std::pow(0.999f, static_cast<float>(adam_step)))) : 1.0f;
    OptPC opc{0u, B_fov, n_tr, sens_stride_, tg, n_nwg, lr, cfg_.grad_clip, inv_bc1, inv_bc2};

    mtl_detail::with_arp([&]() {
      auto [cb, enc] = mtl_detail::begin_cb_and_enc(ctx_.queue, "MetalVisualSearchTrainer::run_bwd_and_opt");

      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_grads_,
                                    static_cast<uint32_t>(layout_.total_grad_floats));
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_sens_bg_,
                                    B_fov * sens_stride_);
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_dcep_,
                                    static_cast<uint32_t>(B) * cfg_.n_regions * cfg_.n_regions);
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_dx_tl_,
                                    static_cast<uint32_t>(T_tot) * B * cfg_.n_regions * cfg_.d_model);
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_dm_cur_,
                                    static_cast<uint32_t>(B) * cfg_.n_regions * cfg_.n_heads * cfg_.d_k * cfg_.d_v);

      for (int f = F - 1; f >= 0; --f) {
        dispatch_sensory_fwd(enc, f, B);
        dispatch_cort_bwd_segment(enc, B, f, K, f * K, T_tot, has_noise, false, false, false);
        dispatch_sensory_bwd(enc, f, B);
      }

      dispatch_conn_bwd(enc, B, kl_scale);

      const size_t ro_head1_end = layout_.get("head_value_b").grad_offset + layout_.get("head_value_b").nelem;
      const uint32_t ro_head1_cnt = static_cast<uint32_t>(ro_head1_end - ro_off_.goff_haw);
      mtl_detail::encode_copy_words(enc, *ctx_.pipes, b_ro_grads_, 0u, b_grads_, ro_off_.goff_haw, ro_head1_cnt);
      if (ro_off_.goff_hpw != 0xFFFFFFFFu) {
        const uint32_t pr_cnt = static_cast<uint32_t>(layout_.total_grad_floats - ro_off_.goff_hpw);
        mtl_detail::encode_copy_words(enc, *ctx_.pipes, b_ro_grads_, ro_off_.goff_hpw - ro_off_.goff_haw,
                                      b_grads_, ro_off_.goff_hpw, pr_cnt);
      }

      mtl_detail::encode_dispatch<7>(
          enc, ctx_.pipes->p_opt,
          {&b_params_, &b_grads_, &b_madam_, &b_vadam_, &b_sens_bg_, &b_norm_part_, &b_slot_meta_},
          opc, (sens_stride_ + 255u) / 256u, 256u);

      if (apply_opt && any_frozen) {
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        mtl_detail::check_cb_completed(cb, "MetalVisualSearchTrainer::run_bwd_and_opt(bwd)");

        float *gdst = b_grads_.f32();
        for (size_t sidx = 0; sidx < layout_.slots.size(); ++sidx) {
          if (slot_frozen_[sidx] != 0 && layout_.slots[sidx].trainable) {
            std::fill_n(gdst + layout_.slots[sidx].grad_offset, layout_.slots[sidx].nelem, 0.0f);
          }
        }

        auto [cb2, enc2] = mtl_detail::begin_cb_and_enc(ctx_.queue, "MetalVisualSearchTrainer::run_bwd_and_opt(opt)");
        opc.mode = 1u;
        mtl_detail::encode_dispatch<7>(
            enc2, ctx_.pipes->p_opt,
            {&b_params_, &b_grads_, &b_madam_, &b_vadam_, &b_sens_bg_, &b_norm_part_, &b_slot_meta_},
            opc, n_nwg, 256u);
        opc.mode = 2u;
        mtl_detail::encode_dispatch<7>(
            enc2, ctx_.pipes->p_opt,
            {&b_params_, &b_grads_, &b_madam_, &b_vadam_, &b_sens_bg_, &b_norm_part_, &b_slot_meta_},
            opc, 1u, 256u);
        opc.mode = 3u;
        mtl_detail::encode_dispatch<7>(
            enc2, ctx_.pipes->p_opt,
            {&b_params_, &b_grads_, &b_madam_, &b_vadam_, &b_sens_bg_, &b_norm_part_, &b_slot_meta_},
            opc, (tg + 255u) / 256u, 256u);
        [enc2 endEncoding];
        [cb2 commit];
        [cb2 waitUntilCompleted];
        mtl_detail::check_cb_completed(cb2, "MetalVisualSearchTrainer::run_bwd_and_opt(opt)");
      } else {
        if (apply_opt) {
          opc.mode = 1u;
          mtl_detail::encode_dispatch<7>(
              enc, ctx_.pipes->p_opt,
              {&b_params_, &b_grads_, &b_madam_, &b_vadam_, &b_sens_bg_, &b_norm_part_, &b_slot_meta_},
              opc, n_nwg, 256u);

          opc.mode = 2u;
          mtl_detail::encode_dispatch<7>(
              enc, ctx_.pipes->p_opt,
              {&b_params_, &b_grads_, &b_madam_, &b_vadam_, &b_sens_bg_, &b_norm_part_, &b_slot_meta_},
              opc, 1u, 256u);

          opc.mode = 3u;
          mtl_detail::encode_dispatch<7>(
              enc, ctx_.pipes->p_opt,
              {&b_params_, &b_grads_, &b_madam_, &b_vadam_, &b_sens_bg_, &b_norm_part_, &b_slot_meta_},
              opc, (tg + 255u) / 256u, 256u);
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        mtl_detail::check_cb_completed(cb, "MetalVisualSearchTrainer::run_bwd_and_opt");
      }
    });

    const float *gflat = b_grads_.f32();
    std::copy_n(gflat, layout_.total_grad_floats, last_bwd_grads_.data());
    if (out_grads) {
      for (const auto &s : layout_.slots) {
        if (!s.trainable) {
          (*out_grads)[s.name] = std::vector<float>(s.nelem, 0.0f);
        } else {
          std::vector<float> gv(s.nelem);
          std::copy_n(gflat + s.grad_offset, s.nelem, gv.data());
          (*out_grads)[s.name] = std::move(gv);
        }
      }
    }
  }

  void run_passive_step_impl(
      const float *images, int B, const int32_t *task_ids, const int32_t *labels,
      const float *scanpaths, int n_fix, const float *eps_conn, float kl_scale,
      bool apply_opt, float lr, int adam_step, float *out_aux5,
      std::map<std::string, std::vector<float>> *out_grads,
      const float *cort_noise_tbnd = nullptr) {
    const int F = n_fix + (cfg_.transient_precue ? 1 : 0);
    const int pc_off = cfg_.transient_precue ? 1 : 0;
    const int G = cfg_.periph_grid, GG = G * G;
    const int N = cfg_.n_regions, H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v;
    const int D = cfg_.d_model, K = cfg_.steps_per_token;
    const int max_lag = graph_.max_lag, NN = N * N, T_tot = F * K;
    const int B_fov = (cfg_.bilateral_mode && cfg_.symmetric_motor) ? (2 * B) : B;
    const size_t patch_elems = static_cast<size_t>(cfg_.patch_size) * cfg_.patch_size * 3u;
    const bool has_noise = (cort_noise_tbnd != nullptr);

    ensure_workspace_ext(B, F, K, T_tot, /*need_bwd=*/true, /*need_traces=*/false, has_noise);
    upload_eps_conn(B, NN, eps_conn);
    if (has_noise && T_tot > 0) {
      std::copy_n(cort_noise_tbnd, static_cast<size_t>(T_tot) * B * N * D, b_cort_wk_.f32() + off_noise_);
    }

    std::vector<float> vis_prev(static_cast<size_t>(B) * GG, 0.0f);
    std::vector<float> vis_now(static_cast<size_t>(B) * GG, 0.0f);
    for (int f = 0; f < F; ++f) {
      const int search_t = f - pc_off;
      const bool is_blank = (cfg_.transient_precue && f == 0);
      const float cue = is_blank ? 1.0f : (cfg_.transient_precue ? 0.0f : 1.0f);
      vsearch_host::prepare_fixation_inputs(
          cfg_, per_in_stride_, images, B, task_ids,
          is_blank ? nullptr : scanpaths, search_t, n_fix, cue, is_blank,
          vis_prev, vis_now,
          b_ep_f_all_.f32() + static_cast<size_t>(f) * B_fov * 12u,
          b_patches_all_.f32() + static_cast<size_t>(f) * B_fov * patch_elems,
          b_per_in_all_.f32() + static_cast<size_t>(f) * B * per_in_stride_);
    }

    const uint32_t mcur_words = static_cast<uint32_t>(static_cast<size_t>(B) * N * H * dk * dv);
    const uint32_t ytl_words = static_cast<uint32_t>((static_cast<size_t>(max_lag) + T_tot) * B * N * D);
    mtl_detail::with_arp([&]() {
      auto [cb, enc] = mtl_detail::begin_cb_and_enc(ctx_.queue, "MetalVisualSearchTrainer::run_passive_step_impl(fwd)");
      dispatch_conn_fwd(enc, B);
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_mcur_, mcur_words);
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_ytl_, ytl_words);
      for (int f = 0; f < F; ++f) {
        dispatch_sensory_fwd(enc, f, B);
        for (int ks = 0; ks < K; ++ks) {
          dispatch_cort_fwd_step(enc, B, f, ks, f * K + ks, /*save_bwd=*/false,
                                 /*save_ckpt=*/(f > 0 && ks == 0), has_noise, false, false, 0u);
        }
      }
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      mtl_detail::check_cb_completed(cb, "MetalVisualSearchTrainer::run_passive_step_impl(fwd)");
    });

    const size_t y_bnd = static_cast<size_t>(B) * N * D;
    const float kl_val = compute_kl_readback(NN);
    const float *ytl_ptr = b_ytl_.f32();
    const float *params_ptr = b_params_.f32();

    std::vector<float> logits(static_cast<size_t>(B) * n_fix * cfg_.n_classes, 0.0f);
    for (int f = pc_off; f < F; ++f) {
      const int t = f - pc_off;
      const float *yf_b = ytl_ptr + static_cast<size_t>(max_lag - 1 + f * K + K) * y_bnd;
      for (int b = 0; b < B; ++b) {
        float s_tmp[64], v_tmp = 0.0f;
        float *lp = logits.data() + (static_cast<size_t>(b) * n_fix + t) * cfg_.n_classes;
        vsearch_host::readouts_fwd(cfg_, params_ptr, ro_off_, yf_b + static_cast<size_t>(b) * N * D,
                                   lp, s_tmp, &v_tmp, true, false, false);
      }
    }

    std::vector<float> d_logits;
    const vsearch_host::PassiveLossSummary summary = vsearch_host::compute_passive_loss_and_dlogits(
        cfg_, images, B, labels, scanpaths, n_fix, logits.data(), d_logits);

    float *dy_seeds_ptr = b_dy_seeds_.f32();
    std::fill_n(dy_seeds_ptr, static_cast<size_t>(F) * y_bnd, 0.0f);
    float *ro_grads_ptr = b_ro_grads_.f32();
    std::fill_n(ro_grads_ptr, layout_.total_grad_floats - ro_off_.goff_haw, 0.0f);
    for (int f = F - 1; f >= 0; --f) {
      const int search_t = f - pc_off;
      if (search_t >= 0) {
        const float *yf_b = ytl_ptr + static_cast<size_t>(max_lag - 1 + f * K + K) * y_bnd;
        float *dy_b = dy_seeds_ptr + static_cast<size_t>(f) * y_bnd;
        for (int b = 0; b < B; ++b) {
          const float *dlp = d_logits.data() + (static_cast<size_t>(b) * n_fix + search_t) * cfg_.n_classes;
          vsearch_host::readouts_bwd_acc(
              cfg_, params_ptr, ro_off_, yf_b + static_cast<size_t>(b) * N * D, dlp, nullptr, nullptr,
              true, false, false, ro_grads_ptr, dy_b + static_cast<size_t>(b) * N * D);
        }
      }
    }

    run_bwd_and_opt(B, F, K, T_tot, has_noise, kl_scale, apply_opt, lr, adam_step, out_grads);

    out_aux5[0] = summary.cls_loss + kl_scale * cfg_.kl_beta * kl_val;
    out_aux5[1] = summary.cls_loss;
    out_aux5[2] = summary.acc0;
    out_aux5[3] = summary.accT;
    out_aux5[4] = summary.seen_rate;
  }

  void run_active_step_impl(
      const float *images, int B, const int32_t *task_ids, const int32_t *labels,
      int n_saccades, const float *eps_conn, const float *eps_actions,
      float kl_scale, float min_log_std_val, bool deterministic,
      bool apply_opt, float lr, int adam_step, float *out_aux9,
      std::map<std::string, std::vector<float>> *out_grads,
      const float *cort_noise_tbnd = nullptr) {
    const int n_fix = n_saccades + 1;
    const int F = n_fix + (cfg_.transient_precue ? 1 : 0);
    const int pc_off = cfg_.transient_precue ? 1 : 0;
    const int G = cfg_.periph_grid, GG = G * G;
    const int N = cfg_.n_regions, H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v;
    const int D = cfg_.d_model, K = cfg_.steps_per_token;
    const int max_lag = graph_.max_lag, NN = N * N, T_tot = F * K;
    const int B_fov = (cfg_.bilateral_mode && cfg_.symmetric_motor) ? (2 * B) : B;
    const int act_id = cfg_.action_mode_id();
    const int sacc_out_dim = (act_id == 2) ? GG : 2;
    const size_t patch_elems = static_cast<size_t>(cfg_.patch_size) * cfg_.patch_size * 3u;
    const size_t img_elems = static_cast<size_t>(cfg_.image_size) * cfg_.image_size * 3u;
    const float cue_search = cfg_.transient_precue ? 0.0f : 1.0f;
    const bool has_noise = (cort_noise_tbnd != nullptr);
    const bool use_dorsal_ior = (act_id == 0 && cfg_.ior_suppression > 0.0f);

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

    ensure_workspace_ext(B, F, K, T_tot, /*need_bwd=*/true, /*need_traces=*/false, has_noise);
    upload_eps_conn(B, NN, eps_conn);
    if (has_noise && T_tot > 0) {
      std::copy_n(cort_noise_tbnd, static_cast<size_t>(T_tot) * B * N * D, b_cort_wk_.f32() + off_noise_);
    }

    const float *params_ptr = b_params_.f32();
    const float lstd_raw[2] = {params_ptr[ro_off_.off_lstd + 0], params_ptr[ro_off_.off_lstd + 1]};
    const float log_std_eff[2] = {
        std::max(-2.2f, std::min(-0.5f, std::max(lstd_raw[0], min_log_std_val))),
        std::max(-2.2f, std::min(-0.5f, std::max(lstd_raw[1], min_log_std_val))),
    };
    const float std_eff[2] = {std::exp(log_std_eff[0]), std::exp(log_std_eff[1])};

    const uint32_t mcur_words = static_cast<uint32_t>(static_cast<size_t>(B) * N * H * dk * dv);
    const uint32_t ytl_words = static_cast<uint32_t>((static_cast<size_t>(max_lag) + T_tot) * B * N * D);
    mtl_detail::with_arp([&]() {
      auto [cb, enc] = mtl_detail::begin_cb_and_enc(ctx_.queue, "MetalVisualSearchTrainer::run_active_step_impl(init)");
      dispatch_conn_fwd(enc, B);
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_mcur_, mcur_words);
      mtl_detail::encode_zero_words(enc, *ctx_.pipes, b_ytl_, ytl_words);
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      mtl_detail::check_cb_completed(cb, "MetalVisualSearchTrainer::run_active_step_impl(init)");
    });

    const float kl_val = compute_kl_readback(NN);
    const size_t y_bnd = static_cast<size_t>(B) * N * D;
    const float *ytl_ptr = b_ytl_.f32();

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
    std::vector<float> vis16_prev(use_dorsal_ior ? static_cast<size_t>(B) * 256u : 0u, 0.0f);
    std::vector<float> vis16_now(use_dorsal_ior ? static_cast<size_t>(B) * 256u : 0u, 0.0f);

    std::vector<float> cur_pos(static_cast<size_t>(B) * 2, 0.0f);
    for (int f = 0; f < F; ++f) {
      const int search_t = f - pc_off;
      const bool is_blank = (cfg_.transient_precue && f == 0);
      if (!is_blank) {
        for (int b = 0; b < B; ++b) {
          pos_all[(static_cast<size_t>(b) * n_fix + search_t) * 2 + 0] = cur_pos[b * 2 + 0];
          pos_all[(static_cast<size_t>(b) * n_fix + search_t) * 2 + 1] = cur_pos[b * 2 + 1];
        }
      }
      vsearch_host::prepare_fixation_inputs(
          cfg_, per_in_stride_, images, B, task_ids,
          is_blank ? nullptr : pos_all.data(), is_blank ? 0 : search_t, is_blank ? 1 : n_fix,
          is_blank ? 1.0f : cue_search, is_blank, vis_prev, vis_now,
          b_ep_f_all_.f32() + static_cast<size_t>(f) * B_fov * 12u,
          b_patches_all_.f32() + static_cast<size_t>(f) * B_fov * patch_elems,
          b_per_in_all_.f32() + static_cast<size_t>(f) * B * per_in_stride_);
      if (!is_blank && search_t < n_saccades) {
        for (int b = 0; b < B; ++b) {
          std::copy_n(vis_now.data() + static_cast<size_t>(b) * GG, GG,
                      visited_flat_seq.data() + (static_cast<size_t>(b) * n_saccades + search_t) * GG);
        }
      }

      mtl_detail::with_arp([&]() {
        auto [cb, enc] = mtl_detail::begin_cb_and_enc(ctx_.queue, "MetalVisualSearchTrainer::run_active_step_impl(fix)");
        dispatch_sensory_fwd(enc, f, B);
        for (int ks = 0; ks < K; ++ks) {
          dispatch_cort_fwd_step(enc, B, f, ks, f * K + ks, /*save_bwd=*/false,
                                 /*save_ckpt=*/(f > 0 && ks == 0), has_noise, false, false, 0u);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        mtl_detail::check_cb_completed(cb, "MetalVisualSearchTrainer::run_active_step_impl(fix)");
      });

      if (search_t >= 0) {
        const float *yf_b = ytl_ptr + static_cast<size_t>(max_lag - 1 + f * K + K) * y_bnd;
        const bool need_act = (search_t < n_saccades);
        for (int b = 0; b < B; ++b) {
          const size_t bf = static_cast<size_t>(b) * n_fix + search_t;
          float *lp = all_logits.data() + bf * cfg_.n_classes;
          float *sp = need_act ? (all_sacc.data() + (static_cast<size_t>(b) * n_saccades + search_t) * sacc_out_dim) : nullptr;
          vsearch_host::readouts_fwd(cfg_, params_ptr, ro_off_, yf_b + static_cast<size_t>(b) * N * D,
                                     lp, sp, &all_vals[bf], true, need_act, true);

          if (need_act) {
            const size_t bt = static_cast<size_t>(b) * n_saccades + search_t;
            float nx = cur_pos[b * 2 + 0], ny = cur_pos[b * 2 + 1];
            if (act_id == 0) {
              if (use_dorsal_ior) {
                float pnx = nx, pny = ny;
                float *v16p = vis16_prev.data() + static_cast<size_t>(b) * 256u;
                float *v16n = vis16_now.data() + static_cast<size_t>(b) * 256u;
                vsearch_host::compute_dorsal_ior_step_one(
                    cfg_.image_size, cfg_.image_size,
                    images + static_cast<size_t>(b) * img_elems, nx, ny,
                    sp[0], sp[1], cfg_.ior_suppression, deterministic,
                    eps_actions[bt * 2 + 0], eps_actions[bt * 2 + 1],
                    (search_t == 0) ? nullptr : v16p, v16n, pnx, pny);
                std::copy_n(v16n, 256u, v16p);
                const float ax = pnx - nx, ay = pny - ny;
                act_const_seq[bt * 2 + 0] = ax; act_const_seq[bt * 2 + 1] = ay;
                step_cost_seq[bt] = ax * ax + ay * ay;
                nx = pnx; ny = pny;
              } else {
                float a0 = sp[0] + (deterministic ? 0.0f : (std_eff[0] * eps_actions[bt * 2 + 0]));
                float a1 = sp[1] + (deterministic ? 0.0f : (std_eff[1] * eps_actions[bt * 2 + 1]));
                act_const_seq[bt * 2 + 0] = a0; act_const_seq[bt * 2 + 1] = a1;
                step_cost_seq[bt] = a0 * a0 + a1 * a1;
                nx = std::max(-0.75f, std::min(0.75f, nx + a0));
                ny = std::max(-0.75f, std::min(0.75f, ny + a1));
              }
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

    std::vector<float> d_logits_all, d_sacc_all, d_vals_all;
    const vsearch_host::ActiveLossSummary summary = vsearch_host::compute_active_rewards_gae_and_grads(
        cfg_, images, B, labels, n_saccades, kl_scale, kl_val, lstd_raw, min_log_std_val,
        pos_all.data(), visited_flat_seq.data(), act_const_seq.data(), sq_sg_seq.data(),
        act_grid_choice.data(), step_cost_seq.data(),
        all_logits.data(), all_sacc.data(), all_vals.data(),
        d_logits_all, d_sacc_all, d_vals_all);

    float *dy_seeds_ptr = b_dy_seeds_.f32();
    std::fill_n(dy_seeds_ptr, static_cast<size_t>(F) * y_bnd, 0.0f);
    float *ro_grads_ptr = b_ro_grads_.f32();
    std::fill_n(ro_grads_ptr, layout_.total_grad_floats - ro_off_.goff_haw, 0.0f);
    if (ro_off_.goff_lstd != 0xFFFFFFFFu) {
      ro_grads_ptr[ro_off_.goff_lstd - ro_off_.goff_haw + 0] += summary.g_lstd_total[0];
      ro_grads_ptr[ro_off_.goff_lstd - ro_off_.goff_haw + 1] += summary.g_lstd_total[1];
    }

    for (int f = F - 1; f >= 0; --f) {
      const int search_t = f - pc_off;
      if (search_t >= 0) {
        const float *yf_b = ytl_ptr + static_cast<size_t>(max_lag - 1 + f * K + K) * y_bnd;
        float *dy_b = dy_seeds_ptr + static_cast<size_t>(f) * y_bnd;
        const bool need_act = (search_t < n_saccades);
        for (int b = 0; b < B; ++b) {
          const size_t bf = static_cast<size_t>(b) * n_fix + search_t;
          const size_t bt = static_cast<size_t>(b) * n_saccades + search_t;
          vsearch_host::readouts_bwd_acc(
              cfg_, params_ptr, ro_off_, yf_b + static_cast<size_t>(b) * N * D,
              d_logits_all.data() + bf * cfg_.n_classes,
              need_act ? (d_sacc_all.data() + bt * sacc_out_dim) : nullptr,
              &d_vals_all[bf], true, need_act, true, ro_grads_ptr,
              dy_b + static_cast<size_t>(b) * N * D);
        }
      }
    }

    run_bwd_and_opt(B, F, K, T_tot, has_noise, kl_scale, apply_opt, lr, adam_step, out_grads);

    out_aux9[0] = summary.total_loss;
    out_aux9[1] = summary.cls_loss;
    out_aux9[2] = summary.pol_loss;
    out_aux9[3] = summary.val_loss;
    out_aux9[4] = kl_val;
    out_aux9[5] = summary.acc0;
    out_aux9[6] = summary.accT;
    out_aux9[7] = summary.seen_rate;
    out_aux9[8] = summary.mean_reward;
  }

  struct CachedSegments {
    bool valid = false;
    int n_img = 0, B = 0, F = 0, max_K = 0, T_tot = 0;
    std::vector<float> images_nb, seg_pos_fb2, seg_vis_fbg, seg_cue_scale_f;
    std::vector<int32_t> seg_img_idx, seg_task_ids_fb, seg_K_f;
    std::vector<int> k_offs;
    std::vector<float> eps_conn_bnn, cort_noise_tbnd;
  };

  VisualSearchConfig cfg_;
  ParamLayout layout_;
  detail::PrecomputedGraph graph_;
  mtl_detail::MtlCtx ctx_;
  std::string family_, dev_name_;

  uint32_t per_in_stride_ = 0u, fov_stride_ = 0u, per_work_stride_ = 0u, sens_stride_ = 0u;
  uint32_t nnz_in_ = 0u, nnz_out_ = 0u;
  int alloc_B_ = 0, alloc_F_ = 0, alloc_K_ = 0, alloc_T_tot_ = 0;
  bool alloc_bwd_ = false, alloc_traces_ = false, alloc_noise_ = false, has_lesion_ = false;
  uint32_t off_lesion_ = 0xFFFFFFFFu, off_noise_ = 0u, off_xtr_dxtr_ = 0u, off_dytr_ = 0u;

  std::vector<float> lesion_mask_;
  std::vector<uint8_t> slot_frozen_;
  std::vector<float> grad_accum_;
  std::vector<float> last_bwd_grads_;
  std::vector<float> h_stage_noise_;
  CachedSegments cached_segs_;

  uint32_t off_wq_ = 0, off_wk_ = 0, off_wv_ = 0, off_wy_ = 0, off_lng_ = 0, off_lnb_ = 0;
  uint32_t off_cmu_ = 0, off_clv_ = 0;
  uint32_t off_fc1w_ = 0, off_fc1b_ = 0, off_fc2w_ = 0, off_fc2b_ = 0;
  uint32_t off_fow_ = 0, off_fob_ = 0, off_flng_ = 0, off_flnb_ = 0;
  uint32_t off_pcw_ = 0, off_pcb_ = 0, off_pow_ = 0, off_pob_ = 0, off_plng_ = 0, off_plnb_ = 0;
  uint32_t off_pew_ = 0, off_peb_ = 0, off_te_ = 0;
  uint32_t off_cfw_ = 0, off_cfb_ = 0, off_cpw_ = 0, off_cpb_ = 0;
  vsearch_host::HostReadoutOffsets ro_off_;

  uint32_t goff_wq_ = 0xFFFFFFFFu, goff_wk_ = 0xFFFFFFFFu, goff_wv_ = 0xFFFFFFFFu, goff_wy_ = 0xFFFFFFFFu;
  uint32_t goff_cmu_ = 0xFFFFFFFFu, goff_clv_ = 0xFFFFFFFFu;
  uint32_t goff_fc1w_ = 0xFFFFFFFFu, goff_fc1b_ = 0xFFFFFFFFu, goff_fc2w_ = 0xFFFFFFFFu, goff_fc2b_ = 0xFFFFFFFFu;

  uint32_t sgoff_fow_ = 0, sgoff_fob_ = 0, sgoff_flng_ = 0, sgoff_flnb_ = 0, sgoff_cfw_ = 0, sgoff_cfb_ = 0;
  uint32_t sgoff_pew_ = 0, sgoff_peb_ = 0, sgoff_pcw_ = 0, sgoff_pcb_ = 0, sgoff_pow_ = 0, sgoff_pob_ = 0;
  uint32_t sgoff_plng_ = 0, sgoff_plnb_ = 0, sgoff_cpw_ = 0, sgoff_cpb_ = 0, sgoff_te_ = 0;
  std::map<std::string, uint32_t> sb_by_name_;

  mtl_detail::MtlBuf b_dummy_, b_ds_s_, b_ro_grads_, b_params_, b_grads_, b_madam_, b_vadam_, b_norm_part_, b_slot_meta_;
  mtl_detail::MtlBuf b_graph_f_, b_kl_vec_, b_ah_, b_ll_, b_cort_u_;
  mtl_detail::MtlBuf b_eps_conn_, b_cep_, b_zconn_, b_dcep_;
  mtl_detail::MtlBuf b_ep_f_all_, b_patches_all_, b_per_in_all_;
  mtl_detail::MtlBuf b_c1_y_, b_mp_y_, b_mp_win_, b_c2_y_, b_fov_wk_, b_fov_out_, b_per_wk_, b_core_in_;
  mtl_detail::MtlBuf b_dc2_y_, b_dmp_y_, b_dc1_y_, b_conv_scr_, b_dgain_b_, b_sens_bg_, b_d_core_in_;
  mtl_detail::MtlBuf b_dx_tl_, b_dy_seeds_, b_dm_cur_, b_m_ckpts_, b_m_fix_, b_ytl_, b_mcur_, b_cort_wk_;
};

std::unique_ptr<VisualSearchBackendBase> create_metal_visual_search_trainer(
    const VisualSearchConfig &cfg,
    const float *c_anat_nn,
    const int32_t *lags_nn,
    const float *A_hdk,
    const float *lam_n,
    const float *leak_n,
    int ordinal,
    std::string *out_dev_desc) {
  return std::make_unique<MetalVisualSearchTrainer>(
      cfg, c_anat_nn, lags_nn, A_hdk, lam_n, leak_n, ordinal, out_dev_desc);
}

}  // namespace tvb::trn
