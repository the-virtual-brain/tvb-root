#pragma once
// Standalone OpenMP SIMD + L3-Cache-Resident Differentiable Brain-IR Backend (`cpu-openmp`).
// Implements:
//   - Elementwise & Layer/Conv/Scan finite-diff verification ops (`verify_ir_ops_cpu_omp`)
//   - Standalone cortical scan benchmark (`benchmark_scan_cpu_omp`)
//   - Persistent TVB CompiledNetwork IR session (`CpuOmpCtMhsaSession`)
//   - Full two-stage zero-JAX Visual Search trainer (`CpuOmpVisualSearchTrainer`)

#include "tvb_trn_ir.hpp"
#include "tvb_trn_vsearch_host.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#define TVB_OMP_SIMD
#define TVB_OMP_SIMD_RED(...)
#else
#define TVB_OMP_STR_IMPL(...) #__VA_ARGS__
#define TVB_OMP_SIMD _Pragma("omp simd")
#define TVB_OMP_SIMD_RED(...) _Pragma(TVB_OMP_STR_IMPL(omp simd reduction(+:__VA_ARGS__)))
#endif

namespace tvb::trn {

namespace cpu_kernels {

inline float apply_act(float z, int act_kind) {
  if (act_kind == 0) return z > 0.0f ? z : 0.0f;
  if (act_kind == 1) return z >= 0.0f ? (z + 1.0f) : std::exp(z);
  if (act_kind == 3) return std::tanh(z);
  return z;
}

inline float apply_act_bwd(float go, float z_in, float z_act, int act_kind) {
  if (act_kind == 0) return z_in > 0.0f ? go : 0.0f;
  if (act_kind == 1) return z_in >= 0.0f ? go : go * z_act;
  if (act_kind == 3) return go * (1.0f - z_act * z_act);
  return go;
}

// Output-contiguous SIMD matvec: out[0..N_out-1] = (add_bias ? bias : 0) + x[0..K_in-1] @ W[K_in, N_out]
inline void vec_mat_simd(const float * __restrict x,
                         const float * __restrict W,
                         const float * __restrict bias,
                         float * __restrict out,
                         int K_in, int N_out) {
  if (bias) {
    TVB_OMP_SIMD
    for (int n = 0; n < N_out; ++n) out[n] = bias[n];
  } else {
    TVB_OMP_SIMD
    for (int n = 0; n < N_out; ++n) out[n] = 0.0f;
  }
  for (int k = 0; k < K_in; ++k) {
    const float xk = x[k];
    const float *wr = W + static_cast<size_t>(k) * N_out;
    TVB_OMP_SIMD
    for (int n = 0; n < N_out; ++n) {
      out[n] += xk * wr[n];
    }
  }
}

// Accumulating SIMD vec_mat: out[0..N_out-1] += x[0..K_in-1] @ W[K_in, N_out]
inline void vec_mat_acc_simd(const float * __restrict x,
                             const float * __restrict W,
                             float * __restrict out,
                             int K_in, int N_out) {
  for (int k = 0; k < K_in; ++k) {
    const float xk = x[k];
    const float *wr = W + static_cast<size_t>(k) * N_out;
    TVB_OMP_SIMD
    for (int n = 0; n < N_out; ++n) {
      out[n] += xk * wr[n];
    }
  }
}

// Accumulating SIMD outer product: dW[K_in, N_out] += x[0..K_in-1] * dy[0..N_out-1]
inline void outer_acc_simd(const float * __restrict x,
                           const float * __restrict dy,
                           float * __restrict dW,
                           int K_in, int N_out) {
  for (int k = 0; k < K_in; ++k) {
    const float xk = x[k];
    float *gr = dW + static_cast<size_t>(k) * N_out;
    TVB_OMP_SIMD
    for (int n = 0; n < N_out; ++n) {
      gr[n] += xk * dy[n];
    }
  }
}

// Transpose helper (rows, cols) -> (cols, rows)
inline void transpose_2d(const float *src, float *dst, int rows, int cols) {
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      dst[static_cast<size_t>(c) * rows + r] = src[static_cast<size_t>(r) * cols + c];
    }
  }
}

inline void transpose_batched(const float *src, float *dst, int count, int rows, int cols) {
  const size_t rc = static_cast<size_t>(rows) * cols;
  for (int b = 0; b < count; ++b) {
    transpose_2d(src + b * rc, dst + b * rc, rows, cols);
  }
}

// LayerNorm forward on vector x[D]: saves inv_std and xn if non-null.
inline void layer_norm_fwd(const float * __restrict x,
                           const float * __restrict gamma,
                           const float * __restrict beta,
                           float * __restrict y,
                           float * __restrict xn_out,
                           float *inv_std_out,
                           int D, float eps = 1e-5f) {
  float sum = 0.0f;
  TVB_OMP_SIMD_RED(sum)
  for (int d = 0; d < D; ++d) sum += x[d];
  const float mean = sum / static_cast<float>(D);
  float var_s = 0.0f;
  TVB_OMP_SIMD_RED(var_s)
  for (int d = 0; d < D; ++d) {
    const float diff = x[d] - mean;
    var_s += diff * diff;
  }
  const float inv_s = 1.0f / std::sqrt(var_s / static_cast<float>(D) + eps);
  if (inv_std_out) *inv_std_out = inv_s;
  for (int d = 0; d < D; ++d) {
    const float xn = (x[d] - mean) * inv_s;
    if (xn_out) xn_out[d] = xn;
    y[d] = (gamma && beta) ? (xn * gamma[d] + beta[d]) : xn;
  }
}

// LayerNorm backward given upstream dy[D], saved xn[D], inv_std, gamma[D] (nullable).
// Adds dx into dx_out, and optionally dgamma, dbeta.
inline void layer_norm_bwd_acc(const float * __restrict dy,
                               const float * __restrict xn,
                               float inv_std,
                               const float * __restrict gamma,
                               float * __restrict dx_out,
                               float * __restrict dgamma,
                               float * __restrict dbeta,
                               int D) {
  float sum_g = 0.0f;
  float sum_gxn = 0.0f;
  if (gamma) {
    for (int d = 0; d < D; ++d) {
      const float g = dy[d] * gamma[d];
      sum_g += g;
      sum_gxn += g * xn[d];
      if (dgamma) dgamma[d] += dy[d] * xn[d];
      if (dbeta) dbeta[d] += dy[d];
    }
    const float inv_d = 1.0f / static_cast<float>(D);
    for (int d = 0; d < D; ++d) {
      const float g = dy[d] * gamma[d];
      dx_out[d] += inv_std * (g - inv_d * (sum_g + xn[d] * sum_gxn));
    }
  } else {
    TVB_OMP_SIMD_RED(sum_g, sum_gxn)
    for (int d = 0; d < D; ++d) {
      sum_g += dy[d];
      sum_gxn += dy[d] * xn[d];
    }
    const float inv_d = 1.0f / static_cast<float>(D);
    TVB_OMP_SIMD
    for (int d = 0; d < D; ++d) {
      dx_out[d] += inv_std * (dy[d] - inv_d * (sum_g + xn[d] * sum_gxn));
    }
  }
}

// 3x3 SAME Conv2D + ReLU in NHWC layout with optional top-down gain [cout]
inline void conv2d_same_3x3_relu_fwd(
    const float * __restrict x, int H, int W, int Cin,
    const float * __restrict w, const float * __restrict bias,
    const float * __restrict gain, float * __restrict y, int Cout) {
  for (int oy = 0; oy < H; ++oy) {
    for (int ox = 0; ox < W; ++ox) {
      float *yp = y + (static_cast<size_t>(oy) * W + ox) * Cout;
      TVB_OMP_SIMD
      for (int c = 0; c < Cout; ++c) yp[c] = bias ? bias[c] : 0.0f;
      for (int ky = 0; ky < 3; ++ky) {
        const int iy = oy + ky - 1;
        if (iy < 0 || iy >= H) continue;
        for (int kx = 0; kx < 3; ++kx) {
          const int ix = ox + kx - 1;
          if (ix < 0 || ix >= W) continue;
          const float *xp = x + (static_cast<size_t>(iy) * W + ix) * Cin;
          const int k_base = (ky * 3 + kx) * Cin;
          for (int ci = 0; ci < Cin; ++ci) {
            const float xv = xp[ci];
            const float *wr = w + static_cast<size_t>(k_base + ci) * Cout;
            TVB_OMP_SIMD
            for (int co = 0; co < Cout; ++co) {
              yp[co] += xv * wr[co];
            }
          }
        }
      }
      if (gain) {
        TVB_OMP_SIMD
        for (int co = 0; co < Cout; ++co) {
          const float v = yp[co] > 0.0f ? yp[co] : 0.0f;
          yp[co] = v * gain[co];
        }
      } else {
        TVB_OMP_SIMD
        for (int co = 0; co < Cout; ++co) {
          yp[co] = yp[co] > 0.0f ? yp[co] : 0.0f;
        }
      }
    }
  }
}

// Backward of 3x3 SAME Conv2D (+ ReLU mask on pre-gain output or y > 0):
// Given upstream dy[H, W, Cout], forward post-relu y[H, W, Cout], computes dx (if non-null), dw, db, dgain (if gain).
inline void conv2d_same_3x3_relu_bwd(
    const float * __restrict x, int H, int W, int Cin,
    const float * __restrict w, const float * __restrict gain,
    const float * __restrict y, const float * __restrict dy_in,
    float * __restrict dx, float * __restrict dw, float * __restrict db,
    float * __restrict dgain, float * __restrict dy_scratch, int Cout) {
  // Compute pre-gain active gradient into dy_scratch[H, W, Cout]
  const size_t n_y = static_cast<size_t>(H) * W * Cout;
  if (gain) {
    for (int p = 0; p < H * W; ++p) {
      const float *yp = y + static_cast<size_t>(p) * Cout;
      const float *dyp = dy_in + static_cast<size_t>(p) * Cout;
      float *dsp = dy_scratch + static_cast<size_t>(p) * Cout;
      for (int c = 0; c < Cout; ++c) {
        if (yp[c] > 0.0f) {
          const float pre = yp[c] / gain[c];
          if (dgain) dgain[c] += dyp[c] * pre;
          dsp[c] = dyp[c] * gain[c];
        } else {
          dsp[c] = 0.0f;
        }
      }
    }
  } else {
    TVB_OMP_SIMD
    for (size_t i = 0; i < n_y; ++i) {
      dy_scratch[i] = (y[i] > 0.0f) ? dy_in[i] : 0.0f;
    }
  }

  if (dx) std::fill_n(dx, static_cast<size_t>(H) * W * Cin, 0.0f);
  for (int oy = 0; oy < H; ++oy) {
    for (int ox = 0; ox < W; ++ox) {
      const float *dsp = dy_scratch + (static_cast<size_t>(oy) * W + ox) * Cout;
      if (db) {
        TVB_OMP_SIMD
        for (int co = 0; co < Cout; ++co) db[co] += dsp[co];
      }
      for (int ky = 0; ky < 3; ++ky) {
        const int iy = oy + ky - 1;
        if (iy < 0 || iy >= H) continue;
        for (int kx = 0; kx < 3; ++kx) {
          const int ix = ox + kx - 1;
          if (ix < 0 || ix >= W) continue;
          const float *xp = x + (static_cast<size_t>(iy) * W + ix) * Cin;
          float *dxp = dx ? (dx + (static_cast<size_t>(iy) * W + ix) * Cin) : nullptr;
          const int k_base = (ky * 3 + kx) * Cin;
          for (int ci = 0; ci < Cin; ++ci) {
            const float xv = xp[ci];
            float *dwr = dw + static_cast<size_t>(k_base + ci) * Cout;
            const float *wr = w + static_cast<size_t>(k_base + ci) * Cout;
            if (dxp) {
              float dacc = 0.0f;
              TVB_OMP_SIMD_RED(dacc)
              for (int co = 0; co < Cout; ++co) {
                dwr[co] += xv * dsp[co];
                dacc += wr[co] * dsp[co];
              }
              dxp[ci] += dacc;
            } else {
              TVB_OMP_SIMD
              for (int co = 0; co < Cout; ++co) {
                dwr[co] += xv * dsp[co];
              }
            }
          }
        }
      }
    }
  }
}

inline void max_pool_2x2_fwd(const float * __restrict x, int H, int W, int C,
                             float * __restrict y, uint8_t * __restrict winner) {
  const int H2 = H / 2, W2 = W / 2;
  for (int oy = 0; oy < H2; ++oy) {
    for (int ox = 0; ox < W2; ++ox) {
      const float *p00 = x + (static_cast<size_t>(2 * oy) * W + 2 * ox) * C;
      const float *p01 = x + (static_cast<size_t>(2 * oy) * W + 2 * ox + 1) * C;
      const float *p10 = x + (static_cast<size_t>(2 * oy + 1) * W + 2 * ox) * C;
      const float *p11 = x + (static_cast<size_t>(2 * oy + 1) * W + 2 * ox + 1) * C;
      float *yp = y + (static_cast<size_t>(oy) * W2 + ox) * C;
      uint8_t *wp = winner + (static_cast<size_t>(oy) * W2 + ox) * C;
      for (int c = 0; c < C; ++c) {
        float best = p00[c];
        uint8_t bw = 0;
        if (p01[c] > best) { best = p01[c]; bw = 1; }
        if (p10[c] > best) { best = p10[c]; bw = 2; }
        if (p11[c] > best) { best = p11[c]; bw = 3; }
        yp[c] = best;
        wp[c] = bw;
      }
    }
  }
}

inline void max_pool_2x2_bwd(const float * __restrict dy, const uint8_t * __restrict winner,
                             int H, int W, int C, float * __restrict dx) {
  const int H2 = H / 2, W2 = W / 2;
  std::fill_n(dx, static_cast<size_t>(H) * W * C, 0.0f);
  for (int oy = 0; oy < H2; ++oy) {
    for (int ox = 0; ox < W2; ++ox) {
      float *p00 = dx + (static_cast<size_t>(2 * oy) * W + 2 * ox) * C;
      float *p01 = dx + (static_cast<size_t>(2 * oy) * W + 2 * ox + 1) * C;
      float *p10 = dx + (static_cast<size_t>(2 * oy + 1) * W + 2 * ox) * C;
      float *p11 = dx + (static_cast<size_t>(2 * oy + 1) * W + 2 * ox + 1) * C;
      const float *dyp = dy + (static_cast<size_t>(oy) * W2 + ox) * C;
      const uint8_t *wp = winner + (static_cast<size_t>(oy) * W2 + ox) * C;
      for (int c = 0; c < C; ++c) {
        const uint8_t w = wp[c];
        if (w == 0) p00[c] = dyp[c];
        else if (w == 1) p01[c] = dyp[c];
        else if (w == 2) p10[c] = dyp[c];
        else p11[c] = dyp[c];
      }
    }
  }
}

}  // namespace cpu_kernels

// ---------------------------------------------------------------------------
// Persistent CompiledNetwork IR Session (`cpu-openmp`)
// ---------------------------------------------------------------------------

class CpuOmpCtMhsaSession : public CtMhsaSessionBase {
 public:
  CpuOmpCtMhsaSession(const CtMhsaIrConfig &cfg,
                      const std::vector<float> &derived_data,
                      const std::vector<float> &csr_weights,
                      const std::vector<int32_t> &csr_indices,
                      const std::vector<int32_t> &csr_indptr,
                      const std::vector<int32_t> &csr_idelays,
                      int n_threads = 0)
      : cfg_(cfg), n_threads_(resolve_num_threads(n_threads)) {
    validate_and_unpack(derived_data, csr_weights, csr_indices, csr_indptr, csr_idelays);
    reset(nullptr, nullptr, nullptr);
  }

  std::string backend_family() const override { return "cpu-openmp"; }
  std::string device_name() const override { return "CPU"; }
  std::string device_desc() const override { return detect_cpu_brand(); }
  bool primary_is_cpu() const override { return true; }
  int last_fallback_nodes() const override { return 0; }
  const CtMhsaIrConfig &config() const override { return cfg_; }

  void reset(const std::vector<float> *custom_proj_weights = nullptr,
             const std::vector<float> *y_init = nullptr,
             const std::vector<float> *m_init = nullptr) override {
    const int B = cfg_.batch_size, N = cfg_.n_nodes, D = cfg_.d_model;
    const int H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, L = cfg_.horizon;
    const size_t nnz = csr_indices_.size();

    if (custom_proj_weights && !custom_proj_weights->empty()) {
      const bool per_batch = (custom_proj_weights->size() == static_cast<size_t>(B) * nnz);
      if (!per_batch && custom_proj_weights->size() != nnz) {
        throw std::invalid_argument("CpuOmpCtMhsaSession::reset: custom_proj_weights size mismatch");
      }
      proj_weights_b_.resize(static_cast<size_t>(B) * nnz);
      for (int b = 0; b < B; ++b) {
        const float *src = per_batch ? (custom_proj_weights->data() + b * nnz) : custom_proj_weights->data();
        for (size_t k = 0; k < nnz; ++k) proj_weights_b_[b * nnz + k] = src[k] * cfg_.proj_scale;
      }
    } else {
      proj_weights_b_.resize(static_cast<size_t>(B) * nnz);
      for (int b = 0; b < B; ++b) {
        for (size_t k = 0; k < nnz; ++k) proj_weights_b_[b * nnz + k] = csr_weights_[k] * cfg_.proj_scale;
      }
    }

    y_cur_.assign(static_cast<size_t>(B) * N * D, 0.0f);
    if (y_init && !y_init->empty()) {
      if (y_init->size() == static_cast<size_t>(N) * D) {
        for (int b = 0; b < B; ++b) std::copy_n(y_init->data(), N * D, y_cur_.data() + b * N * D);
      } else if (y_init->size() == y_cur_.size()) {
        std::copy(y_init->begin(), y_init->end(), y_cur_.data());
      } else {
        throw std::invalid_argument("CpuOmpCtMhsaSession::reset: y_init size mismatch");
      }
    }

    hist_.assign(static_cast<size_t>(B) * L * N * D, 0.0f);
    for (int b = 0; b < B; ++b) {
      const float *yb = y_cur_.data() + static_cast<size_t>(b) * N * D;
      for (int l = 0; l < L; ++l) {
        std::copy_n(yb, N * D, hist_.data() + (static_cast<size_t>(b) * L + l) * N * D);
      }
    }
    ring_pos_ = 0;

    // Store M transposed as [B, N, H, dk, dv] for unit-stride vi SIMD
    m_kv_.assign(static_cast<size_t>(B) * N * H * dk * dv, 0.0f);
    if (m_init && !m_init->empty()) {
      auto copy_tr = [&](const float *src, float *dst_nh) {
        for (int nh = 0; nh < N * H; ++nh) {
          cpu_kernels::transpose_2d(src + static_cast<size_t>(nh) * dv * dk,
                                    dst_nh + static_cast<size_t>(nh) * dk * dv, dv, dk);
        }
      };
      if (m_init->size() == static_cast<size_t>(N) * H * dv * dk) {
        for (int b = 0; b < B; ++b) copy_tr(m_init->data(), m_kv_.data() + static_cast<size_t>(b) * N * H * dk * dv);
      } else if (m_init->size() == m_kv_.size()) {
        for (int b = 0; b < B; ++b) {
          copy_tr(m_init->data() + static_cast<size_t>(b) * N * H * dv * dk,
                  m_kv_.data() + static_cast<size_t>(b) * N * H * dk * dv);
        }
      } else {
        throw std::invalid_argument("CpuOmpCtMhsaSession::reset: m_init size mismatch");
      }
    }
    s_cur_.assign(static_cast<size_t>(B) * N * H, 0.0f);
  }

  void step(int n_steps, const float *drive_bnd,
            std::vector<float> &y_out_bnd, std::vector<float> &s_out_bnh) override {
    if (n_steps < 1) throw std::invalid_argument("CpuOmpCtMhsaSession::step: n_steps >= 1");
    const int B = cfg_.batch_size, N = cfg_.n_nodes, D = cfg_.d_model;
    const int H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, L = cfg_.horizon;
    const size_t nnz = csr_indices_.size();
    const int rp0 = ring_pos_;

    y_out_bnd.resize(static_cast<size_t>(B) * N * D);
    s_out_bnh.resize(static_cast<size_t>(B) * N * H);

    parallel_for_static(0, B, n_threads_, [&](int b, int /*tid*/) {
      const float *wb = proj_weights_b_.data() + static_cast<size_t>(b) * nnz;
      const float *drv_b = drive_bnd ? (drive_bnd + static_cast<size_t>(b) * N * D) : nullptr;
      float *hb = hist_.data() + static_cast<size_t>(b) * L * N * D;
      float *yb = y_cur_.data() + static_cast<size_t>(b) * N * D;
      float *mb = m_kv_.data() + static_cast<size_t>(b) * N * H * dk * dv;
      float *sb = s_cur_.data() + static_cast<size_t>(b) * N * H;

      AlignedVec<float> y_next(static_cast<size_t>(N) * D);
      AlignedVec<float> x_in(D), k_v(dk), q_v(dk), v_v(dv), Aq(dk), pred(dv), o_v(dv), y_acc(D);
      int rp = rp0;

      for (int st = 0; st < n_steps; ++st) {
        for (int i = 0; i < N; ++i) {
          TVB_OMP_SIMD
          for (int d = 0; d < D; ++d) x_in[d] = drv_b ? drv_b[i * D + d] : 0.0f;

          const int nz0 = csr_indptr_[i];
          const int nz1 = csr_indptr_[i + 1];
          for (int nz = nz0; nz < nz1; ++nz) {
            const float wij = wb[nz];
            if (wij == 0.0f) continue;
            const int src = csr_indices_[nz];
            const int lag = csr_idelays_[nz] + 1;
            const int slot = ((rp - lag) % L + L) % L;
            const float *y_del = hb + (static_cast<size_t>(slot) * N + src) * D;
            TVB_OMP_SIMD
            for (int d = 0; d < D; ++d) x_in[d] += wij * y_del[d];
          }
          if (cfg_.input_sat > 0.0f) {
            const float invs = 1.0f / cfg_.input_sat;
            for (int d = 0; d < D; ++d) x_in[d] = cfg_.input_sat * std::tanh(x_in[d] * invs);
          }

          TVB_OMP_SIMD
          for (int d = 0; d < D; ++d) y_acc[d] = cfg_.use_block_residual ? x_in[d] : 0.0f;

          const float u = cfg_.lam[i];
          const float leak = cfg_.leak[i];
          for (int h = 0; h < H; ++h) {
            const int w_slot = cfg_.per_region_weights ? (i * H + h) : h;
            const float *wq = wq_.data() + static_cast<size_t>(w_slot) * D * dk;
            const float *wk = wk_.data() + static_cast<size_t>(w_slot) * D * dk;
            const float *wv = wv_.data() + static_cast<size_t>(w_slot) * D * dv;
            const float *wy = wy_.data() + static_cast<size_t>(w_slot) * dv * D;
            const float *Ah = a_h_.data() + static_cast<size_t>(h) * dk * dk;
            float *M = mb + (static_cast<size_t>(i) * H + h) * dk * dv;

            cpu_kernels::vec_mat_simd(x_in.data(), wq, nullptr, q_v.data(), D, dk);
            cpu_kernels::vec_mat_simd(x_in.data(), wk, nullptr, k_v.data(), D, dk);
            cpu_kernels::vec_mat_simd(x_in.data(), wv, nullptr, v_v.data(), D, dv);

            for (int ki = 0; ki < dk; ++ki) {
              q_v[ki] = cpu_kernels::apply_act(q_v[ki], cfg_.act_kind);
              k_v[ki] = cpu_kernels::apply_act(k_v[ki], cfg_.act_kind);
            }
            if (cfg_.norm_kq) {
              float ksq = 0.0f, qsq = 0.0f;
              TVB_OMP_SIMD_RED(ksq, qsq)
              for (int ki = 0; ki < dk; ++ki) {
                ksq += k_v[ki] * k_v[ki];
                qsq += q_v[ki] * q_v[ki];
              }
              const float ik = 1.0f / (std::sqrt(ksq + 1e-12f) + 1e-3f);
              const float iq = 1.0f / (std::sqrt(qsq + 1e-12f) + 1e-3f);
              TVB_OMP_SIMD
              for (int ki = 0; ki < dk; ++ki) {
                k_v[ki] *= ik;
                q_v[ki] *= iq;
              }
            }
            cpu_kernels::vec_mat_simd(q_v.data(), Ah, nullptr, Aq.data(), dk, dk);

            if (cfg_.delta_rule) {
              TVB_OMP_SIMD
              for (int vi = 0; vi < dv; ++vi) pred[vi] = 0.0f;
              for (int ki = 0; ki < dk; ++ki) {
                const float kv = k_v[ki];
                const float *mr = M + static_cast<size_t>(ki) * dv;
                TVB_OMP_SIMD
                for (int vi = 0; vi < dv; ++vi) pred[vi] += kv * mr[vi];
              }
              TVB_OMP_SIMD
              for (int vi = 0; vi < dv; ++vi) v_v[vi] -= pred[vi];
            }

            TVB_OMP_SIMD
            for (int vi = 0; vi < dv; ++vi) o_v[vi] = 0.0f;
            float dmsq = 0.0f;
            for (int ki = 0; ki < dk; ++ki) {
              const float uk = u * k_v[ki];
              const float aqk = Aq[ki];
              float *mr = M + static_cast<size_t>(ki) * dv;
              TVB_OMP_SIMD_RED(dmsq)
              for (int vi = 0; vi < dv; ++vi) {
                const float m_old = mr[vi];
                const float dm = uk * v_v[vi] - u * leak * m_old;
                const float m_new = m_old + dm;
                mr[vi] = m_new;
                dmsq += dm * dm;
                o_v[vi] += aqk * m_new;
              }
            }
            sb[i * H + h] = std::sqrt(dmsq + 1e-12f);
            cpu_kernels::vec_mat_acc_simd(o_v.data(), wy, y_acc.data(), dv, D);
          }

          float *yn = y_next.data() + static_cast<size_t>(i) * D;
          if (cfg_.use_ln) {
            cpu_kernels::layer_norm_fwd(y_acc.data(), ln_gamma_.data(), ln_beta_.data(),
                                        yn, nullptr, nullptr, D, 1e-5f);
          } else {
            TVB_OMP_SIMD
            for (int d = 0; d < D; ++d) yn[d] = y_acc[d];
          }
        }
        std::copy_n(y_next.data(), static_cast<size_t>(N) * D, yb);
        std::copy_n(y_next.data(), static_cast<size_t>(N) * D, hb + static_cast<size_t>(rp) * N * D);
        rp = (rp + 1) % L;
      }
      std::copy_n(yb, static_cast<size_t>(N) * D, y_out_bnd.data() + static_cast<size_t>(b) * N * D);
      std::copy_n(sb, static_cast<size_t>(N) * H, s_out_bnh.data() + static_cast<size_t>(b) * N * H);
    });
    ring_pos_ = (rp0 + n_steps) % L;
  }

 private:
  void validate_and_unpack(const std::vector<float> &derived,
                           const std::vector<float> &csr_weights,
                           const std::vector<int32_t> &csr_indices,
                           const std::vector<int32_t> &csr_indptr,
                           const std::vector<int32_t> &csr_idelays) {
    validate_ct_mhsa_session_config_and_csr(
        cfg_, csr_weights, csr_indices, csr_indptr, csr_idelays, "CpuOmpCtMhsaSession");
    const int N = cfg_.n_nodes, H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, D = cfg_.d_model;
    const bool per_reg = derived.size() > 0 && derived[0] >= 0.5f;
    cfg_.per_region_weights = per_reg;
    const int N_w = per_reg ? N : 1;
    const size_t n_q = static_cast<size_t>(N_w) * H * D * dk;
    const size_t n_v = static_cast<size_t>(N_w) * H * D * dv;
    const size_t n_y = static_cast<size_t>(N_w) * H * dv * D;
    const size_t n_A = static_cast<size_t>(H) * dk * dk;
    if (derived.size() < 1u + 2u * n_q + n_v + n_y + n_A + 4u * D) {
      throw std::invalid_argument("CpuOmpCtMhsaSession: derived_data too small");
    }
    const float *p = derived.data() + 1;
    wq_.assign(p, p + n_q); p += n_q;
    wk_.assign(p, p + n_q); p += n_q;
    wv_.assign(p, p + n_v); p += n_v;
    wy_.assign(p, p + n_y); p += n_y;
    a_h_.resize(n_A);
    cpu_kernels::transpose_batched(p, a_h_.data(), H, dk, dk);  // store A^T so q @ A^T == A @ q
    p += n_A;
    ln_gamma_.assign(p, p + D); p += D;
    ln_beta_.assign(p, p + D);
    csr_weights_ = csr_weights;
    csr_indices_ = csr_indices;
    csr_indptr_ = csr_indptr;
    csr_idelays_ = csr_idelays;
  }

  CtMhsaIrConfig cfg_;
  int n_threads_ = 1;
  AlignedVec<float> wq_, wk_, wv_, wy_, a_h_, ln_gamma_, ln_beta_;
  std::vector<float> csr_weights_, proj_weights_b_;
  std::vector<int32_t> csr_indices_, csr_indptr_, csr_idelays_;
  AlignedVec<float> y_cur_, hist_, m_kv_, s_cur_;
  int ring_pos_ = 0;
};

// ---------------------------------------------------------------------------
// L3-Cache-Resident Visual Search Trainer (`cpu-openmp`)
// ---------------------------------------------------------------------------

class CpuOmpVisualSearchTrainer : public VisualSearchBackendBase {
 public:
  CpuOmpVisualSearchTrainer(const VisualSearchConfig &cfg,
                            const float *c_anat_nn,
                            const int32_t *lags_nn,
                            const float *A_hdk,
                            const float *lam_n,
                            const float *leak_n,
                            int n_threads = 0)
      : cfg_(cfg),
        n_threads_(resolve_num_threads(n_threads)),
        family_("cpu-openmp"),
        dev_name_("CPU") {
    vsearch_host::validate_vsearch_config(cfg_, "CpuOmpVisualSearchTrainer");
    layout_.build(cfg_);
    graph_.build(cfg_, c_anat_nn, lags_nn);
    lam_.assign(lam_n, lam_n + cfg_.n_regions);
    leak_.assign(leak_n, leak_n + cfg_.n_regions);

    const int H = cfg_.n_heads, dk = cfg_.d_k;
    a_h_.assign(A_hdk, A_hdk + static_cast<size_t>(H) * dk * dk);
    a_h_T_.resize(a_h_.size());
    cpu_kernels::transpose_batched(a_h_.data(), a_h_T_.data(), H, dk, dk);

    const int P2 = cfg_.patch_size / 2;
    const int HW2 = P2 * P2;
    fxg_.resize(HW2);
    fyg_.resize(HW2);
    for (int iy = 0; iy < P2; ++iy) {
      const float yv = (static_cast<float>(iy) / (static_cast<float>(P2 - 1) + 1e-6f)) * 2.0f - 1.0f;
      for (int ix = 0; ix < P2; ++ix) {
        const float xv = (static_cast<float>(ix) / (static_cast<float>(P2 - 1) + 1e-6f)) * 2.0f - 1.0f;
        fxg_[iy * P2 + ix] = xv;
        fyg_[iy * P2 + ix] = yv;
      }
    }

    const int G = cfg_.periph_grid;
    const int GG = G * G;
    const int cw = cfg_.image_size / G;
    grid_xy_.resize(static_cast<size_t>(GG) * 2);
    for (int gy_i = 0; gy_i < G; ++gy_i) {
      const float gy = ((static_cast<float>(gy_i * cw) + cw * 0.5f + 0.5f) / static_cast<float>(cfg_.image_size)) * 2.0f - 1.0f;
      for (int gx_i = 0; gx_i < G; ++gx_i) {
        const float gx = ((static_cast<float>(gx_i * cw) + cw * 0.5f + 0.5f) / static_cast<float>(cfg_.image_size)) * 2.0f - 1.0f;
        grid_xy_[(gy_i * G + gx_i) * 2 + 0] = gx;
        grid_xy_[(gy_i * G + gx_i) * 2 + 1] = gy;
      }
    }

    params_.assign(layout_.total_param_floats, 0.0f);
    m_adam_.assign(layout_.total_grad_floats, 0.0f);
    v_adam_.assign(layout_.total_grad_floats, 0.0f);
    grad_total_.assign(layout_.total_grad_floats, 0.0f);

    const int hn_w = cfg_.per_region_weights ? (H * cfg_.n_regions) : H;
    const int D = cfg_.d_model, dv = cfg_.d_v;
    wq_T_.assign(static_cast<size_t>(hn_w) * D * dk, 0.0f);
    wk_T_.assign(static_cast<size_t>(hn_w) * D * dk, 0.0f);
    wv_T_.assign(static_cast<size_t>(hn_w) * D * dv, 0.0f);
    wy_T_.assign(static_cast<size_t>(hn_w) * dv * D, 0.0f);

    fc1_w_T_.assign(static_cast<size_t>(9 * 3) * cfg_.fovea_c1, 0.0f);
    fc2_w_T_.assign(static_cast<size_t>(9 * cfg_.fovea_c1) * cfg_.fovea_c2, 0.0f);
    fo_w_T_.assign(static_cast<size_t>(4 * cfg_.fovea_c2) * D, 0.0f);
    pc_w_T_.assign(static_cast<size_t>(cfg_.use_periph_radial ? 17 : 15) * cfg_.periph_channels, 0.0f);
    po_w_T_.assign(static_cast<size_t>(2 * cfg_.periph_channels) * D, 0.0f);
    cf_w_T_.assign(static_cast<size_t>(D) * cfg_.fovea_c2, 0.0f);
    cp_w_T_.assign(static_cast<size_t>(D) * cfg_.periph_channels, 0.0f);

    // Precompute parameter index offsets
    off_wq_ = layout_.off("core.W_Q");   off_wk_ = layout_.off("core.W_K");
    off_wv_ = layout_.off("core.W_V");   off_wy_ = layout_.off("core.W_Y");
    off_lng_ = layout_.off("core.ln_gamma"); off_lnb_ = layout_.off("core.ln_beta");
    off_cmu_ = layout_.off("conn_mu");   off_clv_ = layout_.off("conn_logvar");
    off_fc1w_ = layout_.off("fovea_conv1_w"); off_fc1b_ = layout_.off("fovea_conv1_b");
    off_fc2w_ = layout_.off("fovea_conv2_w"); off_fc2b_ = layout_.off("fovea_conv2_b");
    off_fow_ = layout_.off("fovea_out_w");    off_fob_ = layout_.off("fovea_out_b");
    off_flng_ = layout_.off("fovea_ln_gamma"); off_flnb_ = layout_.off("fovea_ln_beta");
    off_pcw_ = layout_.off("periph_conv_w");  off_pcb_ = layout_.off("periph_conv_b");
    off_pow_ = layout_.off("periph_out_w");   off_pob_ = layout_.off("periph_out_b");
    off_plng_ = layout_.off("periph_ln_gamma"); off_plnb_ = layout_.off("periph_ln_beta");
    off_pew_ = layout_.off("pos_embed_w");    off_peb_ = layout_.off("pos_embed_b");
    off_te_ = layout_.off("task_embed");
    off_haw_ = layout_.off("head_answer_w");  off_hab_ = layout_.off("head_answer_b");
    off_hsw_ = layout_.off("head_saccade_w"); off_hsb_ = layout_.off("head_saccade_b");
    off_lstd_ = layout_.off("saccade_log_std");
    off_hvw_ = layout_.off("head_value_w");   off_hvb_ = layout_.off("head_value_b");
    off_cfw_ = layout_.off("cue_fovea_w");    off_cfb_ = layout_.off("cue_fovea_b");
    off_cpw_ = layout_.off("cue_periph_w");   off_cpb_ = layout_.off("cue_periph_b");
    off_hpw_ = layout_.off("head_priority_w"); off_hpb_ = layout_.off("head_priority_b");

    // Gradient offsets for trainable slots (SIZE_MAX if frozen)
    auto goff_if = [&](const std::string &nm) -> size_t {
      const auto &s = layout_.get(nm);
      return s.trainable ? s.grad_offset : SIZE_MAX;
    };
    goff_wq_ = goff_if("core.W_Q"); goff_wk_ = goff_if("core.W_K");
    goff_wv_ = goff_if("core.W_V"); goff_wy_ = goff_if("core.W_Y");
    goff_cmu_ = goff_if("conn_mu"); goff_clv_ = goff_if("conn_logvar");
    goff_fc1w_ = goff_if("fovea_conv1_w"); goff_fc1b_ = goff_if("fovea_conv1_b");
    goff_fc2w_ = goff_if("fovea_conv2_w"); goff_fc2b_ = goff_if("fovea_conv2_b");
    goff_fow_ = goff_if("fovea_out_w"); goff_fob_ = goff_if("fovea_out_b");
    goff_flng_ = goff_if("fovea_ln_gamma"); goff_flnb_ = goff_if("fovea_ln_beta");
    goff_pcw_ = goff_if("periph_conv_w"); goff_pcb_ = goff_if("periph_conv_b");
    goff_pow_ = goff_if("periph_out_w"); goff_pob_ = goff_if("periph_out_b");
    goff_plng_ = goff_if("periph_ln_gamma"); goff_plnb_ = goff_if("periph_ln_beta");
    goff_pew_ = goff_if("pos_embed_w"); goff_peb_ = goff_if("pos_embed_b");
    goff_te_ = goff_if("task_embed");
    goff_haw_ = goff_if("head_answer_w"); goff_hab_ = goff_if("head_answer_b");
    goff_hsw_ = goff_if("head_saccade_w"); goff_hsb_ = goff_if("head_saccade_b");
    goff_lstd_ = goff_if("saccade_log_std");
    goff_hvw_ = goff_if("head_value_w"); goff_hvb_ = goff_if("head_value_b");
    goff_cfw_ = goff_if("cue_fovea_w"); goff_cfb_ = goff_if("cue_fovea_b");
    goff_cpw_ = goff_if("cue_periph_w"); goff_cpb_ = goff_if("cue_periph_b");
    goff_hpw_ = goff_if("head_priority_w"); goff_hpb_ = goff_if("head_priority_b");

    thread_ws_.resize(static_cast<size_t>(n_threads_));
    lesion_mask_.assign(static_cast<size_t>(cfg_.n_regions), 1.0f);
    slot_frozen_.assign(layout_.slots.size(), 0);
    grad_accum_.assign(layout_.total_grad_floats, 0.0f);
    last_bwd_grads_.assign(layout_.total_grad_floats, 0.0f);
  }

  const std::string &backend_family() const override { return family_; }
  const std::string &device_name() const override { return dev_name_; }

  void zero_moments() override {
    std::fill(m_adam_.begin(), m_adam_.end(), 0.0f);
    std::fill(v_adam_.begin(), v_adam_.end(), 0.0f);
  }

  void set_connectome_schedule(float prior_new_mean, float new_edge_scale) override {
    graph_.update_schedule(cfg_.freeze_conn, prior_new_mean, new_edge_scale);
  }

  void set_lesion_mask(const float *mask_n) override {
    if (!mask_n) {
      std::fill(lesion_mask_.begin(), lesion_mask_.end(), 1.0f);
    } else {
      std::copy_n(mask_n, static_cast<size_t>(cfg_.n_regions), lesion_mask_.data());
    }
  }

  void set_frozen_slots(const std::vector<std::string> &names) override {
    std::fill(slot_frozen_.begin(), slot_frozen_.end(), 0);
    for (const auto &nm : names) {
      auto it = layout_.index_by_name.find(nm);
      if (it == layout_.index_by_name.end()) {
        throw std::invalid_argument("CpuOmpVisualSearchTrainer::set_frozen_slots unknown slot '" + nm + "'");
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
        throw std::invalid_argument("CpuOmpVisualSearchTrainer::add_param_grad size mismatch for " + name);
      }
      float *dst = grad_accum_.data() + s.grad_offset;
      TVB_OMP_SIMD
      for (size_t i = 0; i < nelem; ++i) dst[i] += grad_data[i] * scale;
      return;
    }
    throw std::invalid_argument("CpuOmpVisualSearchTrainer::add_param_grad unknown slot " + name);
  }

  float scale_and_commit_last_bwd(float scale, float max_norm) override {
    double sq = 0.0;
    for (size_t sidx : layout_.trainable_slot_indices) {
      if (slot_frozen_[sidx] != 0) continue;
      const auto &s = layout_.slots[sidx];
      const float *gp = last_bwd_grads_.data() + s.grad_offset;
      double lsq = 0.0;
      TVB_OMP_SIMD_RED(lsq)
      for (size_t i = 0; i < s.nelem; ++i) {
        const float gi = gp[i] * scale;
        lsq += static_cast<double>(gi) * gi;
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
      TVB_OMP_SIMD
      for (size_t i = 0; i < s.nelem; ++i) dst[i] += src[i] * tot_scale;
    }
    return norm;
  }

  float step_adam_from_accum(float lr, int adam_step) override {
    double sq = 0.0;
    for (size_t sidx : layout_.trainable_slot_indices) {
      if (slot_frozen_[sidx] != 0) continue;
      const auto &s = layout_.slots[sidx];
      const float *gp = grad_accum_.data() + s.grad_offset;
      double lsq = 0.0;
      TVB_OMP_SIMD_RED(lsq)
      for (size_t i = 0; i < s.nelem; ++i) lsq += static_cast<double>(gp[i]) * gp[i];
      sq += lsq;
    }
    const float norm = static_cast<float>(std::sqrt(sq));
    const float gscale = (cfg_.grad_clip > 0.0f && norm > cfg_.grad_clip) ? (cfg_.grad_clip / (norm + 1e-6f)) : 1.0f;

    const float b1 = 0.9f, b2 = 0.999f, eps_a = 1e-8f;
    const float inv_bc1 = 1.0f / (1.0f - std::pow(b1, static_cast<float>(adam_step)));
    const float inv_bc2 = 1.0f / (1.0f - std::pow(b2, static_cast<float>(adam_step)));

    for (size_t sidx : layout_.trainable_slot_indices) {
      if (slot_frozen_[sidx] != 0) continue;
      const auto &s = layout_.slots[sidx];
      float *p = params_.data() + s.offset;
      float *m = m_adam_.data() + s.grad_offset;
      float *v = v_adam_.data() + s.grad_offset;
      const float *g = grad_accum_.data() + s.grad_offset;
      TVB_OMP_SIMD
      for (size_t i = 0; i < s.nelem; ++i) {
        const float gi = g[i] * gscale;
        const float mi = b1 * m[i] + (1.0f - b1) * gi;
        const float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        const float mh = mi * inv_bc1;
        const float vh = vi * inv_bc2;
        p[i] -= lr * mh / (std::sqrt(vh) + eps_a);
      }
    }
    sync_transposed_weights();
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
    for (const auto &s : layout_.slots) {
      auto it = pdict.find(s.name);
      if (it == pdict.end()) continue;
      if (it->second.size() != s.nelem) {
        throw std::invalid_argument("CpuOmpVisualSearchTrainer::set_params mismatch for " + s.name);
      }
      std::copy_n(it->second.data(), s.nelem, params_.data() + s.offset);
    }
    sync_transposed_weights();
  }

  std::map<std::string, std::vector<float>> get_params() const override {
    std::map<std::string, std::vector<float>> out;
    for (const auto &s : layout_.slots) {
      std::vector<float> v(s.nelem);
      std::copy_n(params_.data() + s.offset, s.nelem, v.data());
      out[s.name] = std::move(v);
    }
    return out;
  }

  std::pair<std::vector<float>, float> forward_passive(
      const float *images, int B, const int32_t *task_ids,
      const float *scanpaths, int n_fix, const float *eps_conn) override {
    const float kl_val = compute_kl_only();
    const int F = n_fix + (cfg_.transient_precue ? 1 : 0);
    const int pc_off = cfg_.transient_precue ? 1 : 0;
    const int P = cfg_.patch_size, G = cfg_.periph_grid, GG = G * G;
    const int N = cfg_.n_regions, H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, D = cfg_.d_model;
    const int K = cfg_.steps_per_token, max_lag = graph_.max_lag;
    const int NN = N * N;

    std::vector<float> logits(static_cast<size_t>(n_fix) * B * cfg_.n_classes, 0.0f);

    parallel_for_static(0, B, n_threads_, [&](int b, int tid) {
      ThreadWorkspace &ws = get_ws(tid);
      ws.ensure(cfg_, max_lag, F, /*need_bwd=*/false, layout_.total_grad_floats);
      sample_connectome_one(eps_conn ? (eps_conn + static_cast<size_t>(b) * NN) : nullptr, ws);

      std::fill(ws.M_cur.begin(), ws.M_cur.end(), 0.0f);
      std::fill(ws.y_hist_ring.begin(), ws.y_hist_ring.end(), 0.0f);
      std::fill(ws.vis_prev.begin(), ws.vis_prev.end(), 0.0f);
      int ring_pos = 0;

      const float *img_b = images + static_cast<size_t>(b) * cfg_.image_size * cfg_.image_size * 3;
      const int tid_b = task_ids[b];

      for (int f = 0; f < F; ++f) {
        float px = 0.0f, py = 0.0f, cue = cfg_.transient_precue ? 0.0f : 1.0f;
        int search_t = f - pc_off;
        if (cfg_.transient_precue && f == 0) {
          cue = 1.0f;
          search_t = -1;
          std::fill(ws.patch.begin(), ws.patch.end(), 0.0f);
          ws.fpres = 0.0f;
          std::fill(ws.vis_now.begin(), ws.vis_now.end(), 0.0f);
          compute_sensory_drive_one(ws, nullptr, 0.0f, 0.0f, tid_b, cue, /*blank_img=*/true, /*save_bwd=*/false, 0);
        } else {
          px = scanpaths[(static_cast<size_t>(b) * n_fix + search_t) * 2 + 0];
          py = scanpaths[(static_cast<size_t>(b) * n_fix + search_t) * 2 + 1];
          detail::update_visited_foot_one(G, cfg_.image_size, px, py,
                                          search_t == 0 ? nullptr : ws.vis_prev.data(),
                                          ws.vis_now.data());
          std::copy_n(ws.vis_now.data(), GG, ws.vis_prev.data());
          compute_sensory_drive_one(ws, img_b, px, py, tid_b, cue, /*blank_img=*/false, /*save_bwd=*/false, 0);
        }

        // Advance K cortical micro-steps in ring buffer
        for (int ks = 0; ks < K; ++ks) {
          cortical_microstep_fwd(ws, ring_pos, /*full_timeline_mode=*/false, 0, nullptr, nullptr);
          ring_pos = (ring_pos + 1) % max_lag;
        }
        const int last_slot = (ring_pos - 1 + max_lag) % max_lag;
        const float *y_fin = ws.y_hist_ring.data() + static_cast<size_t>(last_slot) * N * D;
        if (search_t >= 0) {
          float s_tmp[64];
          float v_tmp = 0.0f;
          float *l_dst = logits.data() + (static_cast<size_t>(search_t) * B + b) * cfg_.n_classes;
          compute_readouts_fwd(y_fin, l_dst, s_tmp, &v_tmp, /*need_lo=*/true, false, false, ws, /*save_bwd=*/false, 0);
        }
      }
    });

    return {logits, kl_val};
  }

  SegmentOutputs forward_segments(
      const float *images_nb, int n_img, int B, int F,
      const int32_t *seg_img_idx, const float *seg_pos_fb2,
      const int32_t *seg_task_ids_fb, const float *seg_vis_fbg,
      const float *seg_cue_scale_f, const int32_t *seg_K_f,
      const float *eps_conn_bnn, const float *cort_noise_tbnd,
      bool want_traces) override {
    const int N = cfg_.n_regions, H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, D = cfg_.d_model;
    const int G = cfg_.periph_grid, GG = G * G;
    const int max_lag = graph_.max_lag;
    const int sacc_out_dim = (cfg_.action_mode == "grid64") ? GG : 2;
    const size_t img_elems = static_cast<size_t>(cfg_.image_size) * cfg_.image_size * 3;

    std::vector<int> k_offs(static_cast<size_t>(F) + 1u, 0);
    int max_K = 1;
    for (int f = 0; f < F; ++f) {
      const int kf = seg_K_f ? seg_K_f[f] : cfg_.steps_per_token;
      k_offs[f + 1] = k_offs[f] + kf;
      if (kf > max_K) max_K = kf;
    }
    const int T_tot = k_offs[F];

    // Cache all rollout inputs so backward_segments() runs deterministic reverse-mode pass.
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
      cached_segs_.eps_conn_bnn.assign(eps_conn_bnn, eps_conn_bnn + static_cast<size_t>(B) * N * N);
    } else {
      cached_segs_.eps_conn_bnn.clear();
    }
    if (cort_noise_tbnd) {
      cached_segs_.cort_noise_tbnd.assign(
          cort_noise_tbnd, cort_noise_tbnd + static_cast<size_t>(T_tot) * B * N * D);
    } else {
      cached_segs_.cort_noise_tbnd.clear();
    }
    cached_segs_.valid = true;

    SegmentOutputs out;
    out.logits.assign(static_cast<size_t>(F) * B * cfg_.n_classes, 0.0f);
    out.sacc.assign(static_cast<size_t>(F) * B * sacc_out_dim, 0.0f);
    out.values.assign(static_cast<size_t>(F) * B, 0.0f);
    out.kl = compute_kl_only();
    if (want_traces) {
      out.x_tr.assign(static_cast<size_t>(T_tot) * B * N * D, 0.0f);
      out.y_tr.assign(static_cast<size_t>(T_tot) * B * N * D, 0.0f);
      out.surp_tr.assign(static_cast<size_t>(T_tot) * B * N * H, 0.0f);
    }

    parallel_for_episodes(0, B, n_threads_, /*deterministic_static=*/false, [&](int b, int tid) {
      ThreadWorkspace &ws = get_ws(tid);
      ws.ensure(cfg_, max_lag, F, /*need_bwd=*/false, layout_.total_grad_floats, max_K, T_tot);
      const float *ec = eps_conn_bnn ? (eps_conn_bnn + static_cast<size_t>(b) * N * N) : nullptr;
      sample_connectome_one(ec, ws);
      std::fill(ws.M_cur.begin(), ws.M_cur.end(), 0.0f);
      std::fill(ws.y_hist_ring.begin(), ws.y_hist_ring.end(), 0.0f);
      int ring_pos = 0;

      for (int f = 0; f < F; ++f) {
        const size_t fb = static_cast<size_t>(f) * B + b;
        const int img_idx = seg_img_idx[fb];
        const bool is_blank = (img_idx < 0) || cached_segs_.images_nb.empty();
        const float *img_b = is_blank ? nullptr : (cached_segs_.images_nb.data() + static_cast<size_t>(img_idx) * img_elems);
        const float px = seg_pos_fb2[fb * 2u + 0u];
        const float py = seg_pos_fb2[fb * 2u + 1u];
        const int tid_b = seg_task_ids_fb[fb];
        const float cue = seg_cue_scale_f[f];
        const int Kf = cached_segs_.seg_K_f[f];
        const int t0_step = cached_segs_.k_offs[f];

        if (is_blank) {
          std::fill(ws.vis_now.begin(), ws.vis_now.end(), 0.0f);
        } else {
          std::copy_n(seg_vis_fbg + fb * GG, GG, ws.vis_now.data());
        }
        compute_sensory_drive_one(ws, img_b, px, py, tid_b, cue, is_blank, false, f);

        for (int ks = 0; ks < Kf; ++ks) {
          const int g_step = t0_step + ks;
          const float *noise_nd = cort_noise_tbnd
                                      ? (cort_noise_tbnd + (static_cast<size_t>(g_step) * B + b) * N * D)
                                      : nullptr;
          float *s_dst = want_traces ? (out.surp_tr.data() + (static_cast<size_t>(g_step) * B + b) * N * H) : nullptr;
          float *x_dst = want_traces ? (out.x_tr.data() + (static_cast<size_t>(g_step) * B + b) * N * D) : nullptr;
          cortical_microstep_fwd(ws, ring_pos, /*full_timeline_mode=*/false, 0,
                                 noise_nd, s_dst, x_dst);
          if (want_traces) {
            const float *y_cur = ws.y_hist_ring.data() + static_cast<size_t>(ring_pos) * N * D;
            std::copy_n(y_cur, static_cast<size_t>(N) * D,
                        out.y_tr.data() + (static_cast<size_t>(g_step) * B + b) * N * D);
          }
          ring_pos = (ring_pos + 1) % max_lag;
        }
        const int last_slot = (ring_pos - 1 + max_lag) % max_lag;
        const float *y_fin = ws.y_hist_ring.data() + static_cast<size_t>(last_slot) * N * D;
        compute_readouts_fwd(
            y_fin,
            out.logits.data() + fb * cfg_.n_classes,
            out.sacc.data() + fb * sacc_out_dim,
            out.values.data() + fb,
            true, true, true, ws, false, f);
      }
    });
    return out;
  }

  void backward_segments(
      const float *d_logits_fbc, const float *d_sacc_fba, const float *d_values_fb,
      const float *dx_tr_tbnd, const float *dy_tr_tbnd, const float *dsurp_tr_tbnh,
      float kl_weight, std::map<std::string, std::vector<float>> *out_grads) override {
    if (!cached_segs_.valid) {
      throw std::runtime_error("CpuOmpVisualSearchTrainer::backward_segments called before forward_segments");
    }
    const int B = cached_segs_.B, F = cached_segs_.F, max_K = cached_segs_.max_K, T_tot = cached_segs_.T_tot;
    const int N = cfg_.n_regions, H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, D = cfg_.d_model;
    const int G = cfg_.periph_grid, GG = G * G, max_lag = graph_.max_lag;
    const int sacc_out_dim = (cfg_.action_mode == "grid64") ? GG : 2;
    const size_t img_elems = static_cast<size_t>(cfg_.image_size) * cfg_.image_size * 3;
    const bool has_noise = !cached_segs_.cort_noise_tbnd.empty();
    const bool has_ec = !cached_segs_.eps_conn_bnn.empty();

    for (auto &ws : thread_ws_) {
      ws.ensure(cfg_, max_lag, F, /*need_bwd=*/true, layout_.total_grad_floats, max_K, T_tot);
      std::fill(ws.grads.begin(), ws.grads.end(), 0.0f);
    }

    parallel_for_episodes(0, B, n_threads_, /*deterministic_static=*/true, [&](int b, int tid) {
      ThreadWorkspace &ws = get_ws(tid);
      ws.ensure(cfg_, max_lag, F, /*need_bwd=*/true, layout_.total_grad_floats, max_K, T_tot);
      const float *ec = has_ec ? (cached_segs_.eps_conn_bnn.data() + static_cast<size_t>(b) * N * N) : nullptr;
      sample_connectome_one(ec, ws);
      std::fill(ws.M_cur.begin(), ws.M_cur.end(), 0.0f);
      std::fill(ws.y_timeline.begin(), ws.y_timeline.end(), 0.0f);
      std::fill(ws.dy_timeline.begin(), ws.dy_timeline.end(), 0.0f);
      std::fill(ws.dM_head.begin(), ws.dM_head.end(), 0.0f);
      std::fill(ws.dc_ep.begin(), ws.dc_ep.end(), 0.0f);

      const size_t m_sz = static_cast<size_t>(N) * H * dk * dv;
      for (int f = 0; f < F; ++f) {
        if (f > 0) {
          std::copy_n(ws.M_cur.data(), m_sz, ws.M_ckpts.data() + static_cast<size_t>(f - 1) * m_sz);
        }
        const size_t fb = static_cast<size_t>(f) * B + b;
        const int img_idx = cached_segs_.seg_img_idx[fb];
        const bool is_blank = (img_idx < 0) || cached_segs_.images_nb.empty();
        const float *img_b = is_blank ? nullptr : (cached_segs_.images_nb.data() + static_cast<size_t>(img_idx) * img_elems);
        const float px = cached_segs_.seg_pos_fb2[fb * 2u + 0u];
        const float py = cached_segs_.seg_pos_fb2[fb * 2u + 1u];
        const int tid_b = cached_segs_.seg_task_ids_fb[fb];
        const float cue = cached_segs_.seg_cue_scale_f[f];
        const int Kf = cached_segs_.seg_K_f[f];
        const int t0_step = cached_segs_.k_offs[f];
        const int t0_ms = max_lag - 1 + t0_step;

        if (is_blank) {
          std::fill(ws.vis_now.begin(), ws.vis_now.end(), 0.0f);
        } else {
          std::copy_n(cached_segs_.seg_vis_fbg.data() + fb * GG, GG, ws.vis_now.data());
        }
        compute_sensory_drive_one(ws, img_b, px, py, tid_b, cue, is_blank, false, f);
        for (int ks = 0; ks < Kf; ++ks) {
          const int g_step = t0_step + ks;
          const float *noise_nd = has_noise
                                      ? (cached_segs_.cort_noise_tbnd.data() + (static_cast<size_t>(g_step) * B + b) * N * D)
                                      : nullptr;
          cortical_microstep_fwd(ws, t0_ms + ks, /*full_timeline_mode=*/true, ks, noise_nd, nullptr, nullptr);
        }
      }

      std::vector<float> dy_ro(static_cast<size_t>(N) * D, 0.0f);
      std::vector<float> dx_tr_ep, dy_tr_ep, ds_tr_ep;
      for (int f = F - 1; f >= 0; --f) {
        const size_t fb = static_cast<size_t>(f) * B + b;
        const int img_idx = cached_segs_.seg_img_idx[fb];
        const bool is_blank = (img_idx < 0) || cached_segs_.images_nb.empty();
        const float *img_b = is_blank ? nullptr : (cached_segs_.images_nb.data() + static_cast<size_t>(img_idx) * img_elems);
        const float px = cached_segs_.seg_pos_fb2[fb * 2u + 0u];
        const float py = cached_segs_.seg_pos_fb2[fb * 2u + 1u];
        const int tid_b = cached_segs_.seg_task_ids_fb[fb];
        const float cue = cached_segs_.seg_cue_scale_f[f];
        const int Kf = cached_segs_.seg_K_f[f];
        const int t0_step = cached_segs_.k_offs[f];
        const int t0_ms = max_lag - 1 + t0_step;

        if (is_blank) {
          std::fill(ws.vis_now.begin(), ws.vis_now.end(), 0.0f);
        } else {
          std::copy_n(cached_segs_.seg_vis_fbg.data() + fb * GG, GG, ws.vis_now.data());
        }

        const bool has_lo = (d_logits_fbc != nullptr);
        const bool has_so = (d_sacc_fba != nullptr);
        const bool has_vo = (d_values_fb != nullptr);
        if (has_lo || has_so || has_vo) {
          const float *y_fin = ws.y_timeline.data() + static_cast<size_t>(t0_ms + Kf) * N * D;
          readouts_bwd_acc(
              y_fin,
              has_lo ? (d_logits_fbc + fb * cfg_.n_classes) : nullptr,
              has_so ? (d_sacc_fba + fb * sacc_out_dim) : nullptr,
              has_vo ? (d_values_fb + fb) : nullptr,
              has_lo, has_so, has_vo, ws, dy_ro.data());
        } else {
          std::fill(dy_ro.begin(), dy_ro.end(), 0.0f);
        }

        const float *dx_ptr = nullptr, *dy_ptr = nullptr, *ds_ptr = nullptr;
        if (dx_tr_tbnd) {
          dx_tr_ep.resize(static_cast<size_t>(Kf) * N * D);
          for (int ks = 0; ks < Kf; ++ks) {
            std::copy_n(dx_tr_tbnd + (static_cast<size_t>(t0_step + ks) * B + b) * N * D,
                        static_cast<size_t>(N) * D, dx_tr_ep.data() + static_cast<size_t>(ks) * N * D);
          }
          dx_ptr = dx_tr_ep.data();
        }
        if (dy_tr_tbnd) {
          dy_tr_ep.resize(static_cast<size_t>(Kf) * N * D);
          for (int ks = 0; ks < Kf; ++ks) {
            std::copy_n(dy_tr_tbnd + (static_cast<size_t>(t0_step + ks) * B + b) * N * D,
                        static_cast<size_t>(N) * D, dy_tr_ep.data() + static_cast<size_t>(ks) * N * D);
          }
          dy_ptr = dy_tr_ep.data();
        }
        if (dsurp_tr_tbnh) {
          ds_tr_ep.resize(static_cast<size_t>(Kf) * N * H);
          for (int ks = 0; ks < Kf; ++ks) {
            std::copy_n(dsurp_tr_tbnh + (static_cast<size_t>(t0_step + ks) * B + b) * N * H,
                        static_cast<size_t>(N) * H, ds_tr_ep.data() + static_cast<size_t>(ks) * N * H);
          }
          ds_ptr = ds_tr_ep.data();
        }

        compute_sensory_drive_one(ws, img_b, px, py, tid_b, cue, is_blank, false, f);
        cortical_segment_bwd(
            ws, f, t0_ms, Kf,
            has_noise ? (cached_segs_.cort_noise_tbnd.data() + static_cast<size_t>(t0_step) * B * N * D) : nullptr,
            b, B,
            (has_lo || has_so || has_vo) ? dy_ro.data() : nullptr,
            dx_ptr, dy_ptr, ds_ptr, ws.tmp_core_in.data());
        sensory_bwd_acc(ws, ws.tmp_core_in.data(), tid_b, px, py, cue, is_blank, img_b);
      }
      connectome_bwd_acc(ws, ec, kl_weight, B, /*kl_preweighted=*/true);
    });

    const size_t G_tot = layout_.total_grad_floats;
    std::fill(last_bwd_grads_.begin(), last_bwd_grads_.end(), 0.0f);
    for (int t = 0; t < static_cast<int>(thread_ws_.size()); ++t) {
      if (thread_ws_[t].grads.size() < G_tot) continue;
      const float *tg = thread_ws_[t].grads.data();
      TVB_OMP_SIMD
      for (size_t i = 0; i < G_tot; ++i) last_bwd_grads_[i] += tg[i];
    }
    if (out_grads) {
      for (const auto &s : layout_.slots) {
        if (!s.trainable) {
          (*out_grads)[s.name] = std::vector<float>(s.nelem, 0.0f);
        } else {
          std::vector<float> g(s.nelem);
          std::copy_n(last_bwd_grads_.data() + s.grad_offset, s.nelem, g.data());
          (*out_grads)[s.name] = std::move(g);
        }
      }
    }
  }

  void passive_loss_and_grads(
      const float *images, int B, const int32_t *task_ids, const int32_t *labels,
      const float *scanpaths, int n_fix, const float *eps_conn, float kl_scale,
      float *out_aux5, std::map<std::string, std::vector<float>> *out_grads) override {
    run_passive_step_impl(images, B, task_ids, labels, scanpaths, n_fix, eps_conn,
                          kl_scale, /*apply_opt=*/false, 0.0f, 0, out_aux5, out_grads);
  }

  void active_loss_and_grads(
      const float *images, int B, const int32_t *task_ids, const int32_t *labels,
      int n_saccades, const float *eps_conn, const float *eps_actions,
      float kl_scale, float min_log_std, bool deterministic,
      float *out_aux9, std::map<std::string, std::vector<float>> *out_grads) override {
    run_active_step_impl(images, B, task_ids, labels, n_saccades, eps_conn,
                         eps_actions, kl_scale, min_log_std, deterministic,
                         /*apply_opt=*/false, 0.0f, 0, out_aux9, out_grads);
  }

  std::vector<std::array<float, 5>> run_passive_stage(
      int steps, int batch_size, int n_objects, const std::string &search_mode,
      float peak_lr, float end_lr, int warmup_steps, int decay_steps,
      int log_every, uint64_t seed) override {
    if (steps < 0) throw std::invalid_argument("run_passive_stage: steps must be >= 0");
    if (batch_size < 1) throw std::invalid_argument("run_passive_stage: batch_size must be >= 1");
    if (cfg_.image_size != 128) throw std::invalid_argument("run_passive_stage: synthetic stage requires image_size == 128");
    if (cfg_.n_tasks < 6) throw std::invalid_argument("run_passive_stage: synthetic stage requires n_tasks >= 6");
    if (cfg_.target_present_prob < 1.0f && cfg_.n_classes < 3) {
      throw std::invalid_argument("run_passive_stage: target_present_prob < 1 requires n_classes >= 3");
    }
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u_pos(-0.68f, 0.68f);
    std::normal_distribution<float> n01(0.0f, 1.0f);
    const int n_sacc = 8, n_fix = n_sacc + 1, NN = cfg_.n_regions * cfg_.n_regions;
    const int T_tot = (n_fix + (cfg_.transient_precue ? 1 : 0)) * cfg_.steps_per_token;

    zero_moments();
    std::vector<float> scanpaths(static_cast<size_t>(batch_size) * n_fix * 2, 0.0f);
    std::vector<float> eps_conn(static_cast<size_t>(batch_size) * NN, 0.0f);
    std::vector<float> cort_noise;
    if (cfg_.cortical_noise_std > 0.0f) {
      cort_noise.resize(static_cast<size_t>(T_tot) * batch_size * cfg_.n_regions * cfg_.d_model, 0.0f);
    }
    std::vector<std::array<float, 5>> history;

    for (int step = 0; step < steps; ++step) {
      detail::HostBatch batch = detail::generate_batch_cpp(rng, batch_size, n_objects, search_mode, cfg_.target_present_prob);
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
      if (!cort_noise.empty()) {
        for (float &x : cort_noise) x = cfg_.cortical_noise_std * n01(rng);
      }
      const float kl_scale = std::min(1.0f, static_cast<float>(step + 1) / 300.0f);
      const float lr = detail::optax_warmup_cosine_lr(step, peak_lr, warmup_steps, decay_steps, end_lr);
      float aux[5] = {};
      run_passive_step_impl(batch.images.data(), batch_size, batch.task_ids.data(), batch.labels.data(),
                            scanpaths.data(), n_fix, eps_conn.data(), kl_scale,
                            /*apply_opt=*/true, lr, step + 1, aux, nullptr,
                            cort_noise.empty() ? nullptr : cort_noise.data());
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
    if (steps < 0) throw std::invalid_argument("run_active_stage: steps must be >= 0");
    if (batch_size < 1) throw std::invalid_argument("run_active_stage: batch_size must be >= 1");
    if (n_saccades < 1) throw std::invalid_argument("run_active_stage: n_saccades must be >= 1");
    if (curriculum.empty()) throw std::invalid_argument("run_active_stage: curriculum must be non-empty");
    if (cfg_.image_size != 128) throw std::invalid_argument("run_active_stage: synthetic stage requires image_size == 128");
    if (cfg_.n_tasks < 6) throw std::invalid_argument("run_active_stage: synthetic stage requires n_tasks >= 6");
    if (cfg_.target_present_prob < 1.0f && cfg_.n_classes < 3) {
      throw std::invalid_argument("run_active_stage: target_present_prob < 1 requires n_classes >= 3");
    }
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> n01(0.0f, 1.0f);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    const int NN = cfg_.n_regions * cfg_.n_regions;
    const int steps_per_stage = std::max(1, steps / static_cast<int>(curriculum.size()));
    const int act_per_step = (cfg_.action_mode == "grid64") ? 1 : 2;
    const int n_fix = n_saccades + 1;
    const int T_tot = (n_fix + (cfg_.transient_precue ? 1 : 0)) * cfg_.steps_per_token;

    zero_moments();
    std::vector<float> eps_conn(static_cast<size_t>(batch_size) * NN, 0.0f);
    std::vector<float> eps_act(static_cast<size_t>(batch_size) * n_saccades * act_per_step, 0.0f);
    std::vector<float> cort_noise;
    if (cfg_.cortical_noise_std > 0.0f) {
      cort_noise.resize(static_cast<size_t>(T_tot) * batch_size * cfg_.n_regions * cfg_.d_model, 0.0f);
    }
    std::vector<std::array<float, 11>> history;

    for (int step = 0; step < steps; ++step) {
      const int stage_idx = std::min(step / steps_per_stage, static_cast<int>(curriculum.size()) - 1);
      const int curr_n = curriculum[stage_idx];
      detail::HostBatch batch = detail::generate_batch_cpp(rng, batch_size, curr_n, search_mode, cfg_.target_present_prob);
      if (!cfg_.freeze_conn) {
        for (float &e : eps_conn) e = n01(rng);
      }
      if (cfg_.action_mode == "grid64") {
        for (float &e : eps_act) e = u01(rng);
      } else {
        for (float &e : eps_act) e = n01(rng);
      }
      if (!cort_noise.empty()) {
        for (float &x : cort_noise) x = cfg_.cortical_noise_std * n01(rng);
      }
      const float kl_scale = std::min(1.0f, static_cast<float>(step + 1) / 300.0f);
      const float progress = static_cast<float>(step) / static_cast<float>(std::max(1, steps - 1));
      const float min_std_val = std::max(0.14f, 0.40f * (1.0f - 0.65f * progress));
      const float min_log_std = std::log(min_std_val);
      const float lr = detail::optax_warmup_cosine_lr(step, peak_lr, warmup_steps, decay_steps, end_lr);

      float aux[9] = {};
      run_active_step_impl(batch.images.data(), batch_size, batch.task_ids.data(), batch.labels.data(),
                           n_saccades, eps_conn.data(), eps_act.data(), kl_scale, min_log_std,
                           /*deterministic=*/false, /*apply_opt=*/true, lr, step + 1,
                           aux, nullptr,
                           cort_noise.empty() ? nullptr : cort_noise.data());
      if (log_every > 0 && (step % log_every == 0 || step == steps - 1)) {
        history.push_back({
            static_cast<float>(step), static_cast<float>(curr_n),
            aux[0], aux[1], aux[2], aux[3], aux[5], aux[6], aux[7], aux[8], aux[4],
        });
      }
    }
    return history;
  }

 private:
  // Per-thread L2/L3-cache-resident workspace (reused across all episodes & steps; zero DRAM O(B) spill!)
  struct ThreadWorkspace {
    // Episode connectome state
    AlignedVec<float> z_conn, c_ep, dc_ep;

    // Cortical forward-only ring / rolling M (Pass 1)
    AlignedVec<float> M_cur, y_hist_ring;

    // Cortical checkpointed BPTT buffers (Pass 2: bounded to F-1 checkpoints & max_K steps of active segment)
    AlignedVec<float> M_ckpts;       // [(F-1) * N * H * dk * dv] (~1.78 MiB)
    AlignedVec<float> y_timeline;    // [(max_lag + T_tot + 1) * N * D] (~0.95 MiB)
    AlignedVec<float> x_in_fix;      // [max_K * N * D] (~95 KiB)
    AlignedVec<float> k_raw_fix;     // [max_K * N * H * dk]
    AlignedVec<float> q_raw_fix;     // [max_K * N * H * dk]
    AlignedVec<float> k_act_fix;     // [max_K * N * H * dk]
    AlignedVec<float> q_act_fix;     // [max_K * N * H * dk]
    AlignedVec<float> k_norm_fix;    // [max_K * N * H * dk]
    AlignedVec<float> q_norm_fix;    // [max_K * N * H * dk]
    AlignedVec<float> Aq_fix;        // [max_K * N * H * dk]
    AlignedVec<float> v_fix;         // [max_K * N * H * dv]
    AlignedVec<float> err_fix;       // [max_K * N * H * dv]
    AlignedVec<float> invk_fix;      // [max_K * N * H]
    AlignedVec<float> invq_fix;      // [max_K * N * H]
    AlignedVec<float> s_fix;         // [max_K * N * H]
    AlignedVec<float> o_fix;         // [max_K * N * H * dv]
    AlignedVec<float> y_acc_fix;     // [max_K * N * D]
    AlignedVec<float> y_ln_xn_fix;   // [max_K * N * D]
    AlignedVec<float> y_ln_is_fix;   // [max_K * N]

    // Per-head L1-resident backward buffers (~40 KiB)
    AlignedVec<float> M_head_hist;   // [(max_K + 1) * dk * dv]
    AlignedVec<float> dM_head;       // [N * H * dk * dv]
    AlignedVec<float> dy_timeline;   // [(max_lag + T_tot + 1) * N * D]
    AlignedVec<float> dy_cur_fix;    // [N * D]

    // Sensory scratch (forward of 1 fixation + saved for backward of active fixation)
    AlignedVec<float> patch, patch_l; // [P * P * 3]
    AlignedVec<float> c1_y;          // [P * P * c1]
    AlignedVec<float> mp_y;          // [P2 * P2 * c1]
    AlignedVec<uint8_t> mp_win;      // [P2 * P2 * c1]
    AlignedVec<float> c2_y;          // [P2 * P2 * c2] (post-gain)
    AlignedVec<float> fov_probs;     // [HW2 * c2]
    AlignedVec<float> fov_feat;      // [4 * c2]
    AlignedVec<float> fov_ln_xn;     // [D]
    AlignedVec<float> fov_ln_is;     // [1]
    AlignedVec<float> fov_td_g;      // [c2]
    AlignedVec<float> fov_out, fov_out_l; // [D]

    // 2 peripheral banks (0=right/unilateral, 1=left if bilateral)
    AlignedVec<float> per_in[2], per_mask[2], per_h1[2], per_pooled[2];
    AlignedVec<float> per_ln_xn[2], per_td_g[2], per_out[2];
    AlignedVec<uint32_t> per_max_idx[2];
    float per_inv_sum[2] = {0.0f, 0.0f}, per_pres[2] = {0.0f, 0.0f};
    float fpres = 0.0f, wfr = 1.0f, wfl = 0.0f;

    // Sensory backward temporaries
    AlignedVec<float> dc2_buf, dmp_buf, dc1_buf, bwd_scr;
    AlignedVec<float> tf_b, pos_feat, pos_raw, pos_feat_l, pos_raw_l;
    AlignedVec<float> ro_xn[10];  // unilateral <= 5, bilateral <= 10
    float ro_is[10] = {};
    AlignedVec<float> vis_prev, vis_now;
    AlignedVec<float> grads;  // [total_grad_floats]

    // Small working scratch vectors
    AlignedVec<float> tmp_d, tmp_dk, tmp_dv, tmp_dM, tmp_core_in;

    void ensure(const VisualSearchConfig &cfg, int max_lag, int F,
                bool need_bwd, size_t total_grad_floats,
                int max_K_arg = -1, int T_tot_arg = -1) {
      const int N = cfg.n_regions, H = cfg.n_heads, dk = cfg.d_k, dv = cfg.d_v, D = cfg.d_model;
      const int P = cfg.patch_size, P2 = P / 2, HW2 = P2 * P2;
      const int c1 = cfg.fovea_c1, c2 = cfg.fovea_c2;
      const int GG = cfg.periph_grid * cfg.periph_grid;
      const int cp_in = cfg.use_periph_radial ? 17 : 15;
      const int pc = cfg.periph_channels;
      const int K = (max_K_arg > 0) ? max_K_arg : cfg.steps_per_token;
      const int T_tot = (T_tot_arg >= 0) ? T_tot_arg : (F * K);

      z_conn.resize(static_cast<size_t>(N) * N);
      c_ep.resize(static_cast<size_t>(N) * N);
      M_cur.resize(static_cast<size_t>(N) * H * dk * dv);
      y_hist_ring.resize(static_cast<size_t>(max_lag) * N * D);
      vis_prev.resize(GG);
      vis_now.resize(GG);

      patch.resize(static_cast<size_t>(P) * P * 3);
      patch_l.resize(static_cast<size_t>(P) * P * 3);
      c1_y.resize(static_cast<size_t>(P) * P * c1);
      mp_y.resize(static_cast<size_t>(HW2) * c1);
      mp_win.resize(static_cast<size_t>(HW2) * c1);
      c2_y.resize(static_cast<size_t>(HW2) * c2);
      fov_probs.resize(static_cast<size_t>(HW2) * c2);
      fov_feat.resize(static_cast<size_t>(4) * c2);
      fov_ln_xn.resize(D);
      fov_ln_is.resize(1);
      fov_td_g.resize(c2);
      fov_out.resize(D);
      fov_out_l.resize(D);

      const int nb = cfg.bilateral_mode ? 2 : 1;
      for (int b = 0; b < 2; ++b) {
        if (b < nb) {
          per_in[b].resize(static_cast<size_t>(GG) * cp_in);
          per_mask[b].resize(GG);
          per_h1[b].resize(static_cast<size_t>(GG) * pc);
          per_pooled[b].resize(static_cast<size_t>(2) * pc);
          per_max_idx[b].resize(pc);
          per_ln_xn[b].resize(D);
          per_td_g[b].resize(pc);
          per_out[b].resize(D);
        }
      }
      tf_b.resize(D);
      pos_feat.resize(D);
      pos_raw.resize(D);
      pos_feat_l.resize(D);
      pos_raw_l.resize(D);
      for (int i = 0; i < (cfg.bilateral_mode ? 10 : 5); ++i) ro_xn[i].resize(D);
      tmp_d.resize(D);
      tmp_dk.resize(dk);
      tmp_dv.resize(dv);
      tmp_core_in.resize(static_cast<size_t>(N) * D);

      if (need_bwd) {
        dc_ep.resize(static_cast<size_t>(N) * N);
        M_ckpts.resize(static_cast<size_t>(std::max(1, F - 1)) * N * H * dk * dv);
        const size_t tlen = static_cast<size_t>(max_lag) + static_cast<size_t>(T_tot) + 1u;
        y_timeline.resize(tlen * N * D);
        dy_timeline.resize(tlen * N * D);
        dy_cur_fix.resize(static_cast<size_t>(N) * D);

        x_in_fix.resize(static_cast<size_t>(K) * N * D);
        k_raw_fix.resize(static_cast<size_t>(K) * N * H * dk);
        q_raw_fix.resize(static_cast<size_t>(K) * N * H * dk);
        k_act_fix.resize(static_cast<size_t>(K) * N * H * dk);
        q_act_fix.resize(static_cast<size_t>(K) * N * H * dk);
        k_norm_fix.resize(static_cast<size_t>(K) * N * H * dk);
        q_norm_fix.resize(static_cast<size_t>(K) * N * H * dk);
        Aq_fix.resize(static_cast<size_t>(K) * N * H * dk);
        v_fix.resize(static_cast<size_t>(K) * N * H * dv);
        err_fix.resize(static_cast<size_t>(K) * N * H * dv);
        invk_fix.resize(static_cast<size_t>(K) * N * H);
        invq_fix.resize(static_cast<size_t>(K) * N * H);
        s_fix.resize(static_cast<size_t>(K) * N * H);
        o_fix.resize(static_cast<size_t>(K) * N * H * dv);
        y_acc_fix.resize(static_cast<size_t>(K) * N * D);
        y_ln_xn_fix.resize(static_cast<size_t>(K) * N * D);
        y_ln_is_fix.resize(static_cast<size_t>(K) * N);

        M_head_hist.resize(static_cast<size_t>(K + 1) * dk * dv);
        dM_head.resize(static_cast<size_t>(N) * H * dk * dv);
        dc2_buf.resize(static_cast<size_t>(HW2) * c2);
        dmp_buf.resize(static_cast<size_t>(HW2) * c1);
        dc1_buf.resize(static_cast<size_t>(P) * P * c1);
        bwd_scr.resize(std::max<size_t>(static_cast<size_t>(P) * P * c1, static_cast<size_t>(HW2) * c2));
        grads.resize(total_grad_floats);
      }
    }
  };

  ThreadWorkspace &get_ws(int tid) const {
    return thread_ws_[static_cast<size_t>(tid) % thread_ws_.size()];
  }

  void sync_transposed_weights() {
    const int N = cfg_.n_regions, H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, D = cfg_.d_model;
    const int hn_w = cfg_.per_region_weights ? (H * N) : H;
    cpu_kernels::transpose_batched(params_.data() + off_wq_, wq_T_.data(), hn_w, D, dk);
    cpu_kernels::transpose_batched(params_.data() + off_wk_, wk_T_.data(), hn_w, D, dk);
    cpu_kernels::transpose_batched(params_.data() + off_wv_, wv_T_.data(), hn_w, D, dv);
    cpu_kernels::transpose_batched(params_.data() + off_wy_, wy_T_.data(), hn_w, dv, D);

    cpu_kernels::transpose_2d(params_.data() + off_fc1w_, fc1_w_T_.data(), 9 * 3, cfg_.fovea_c1);
    cpu_kernels::transpose_2d(params_.data() + off_fc2w_, fc2_w_T_.data(), 9 * cfg_.fovea_c1, cfg_.fovea_c2);
    cpu_kernels::transpose_2d(params_.data() + off_fow_, fo_w_T_.data(), 4 * cfg_.fovea_c2, D);
    const int cp_in = cfg_.use_periph_radial ? 17 : 15;
    cpu_kernels::transpose_2d(params_.data() + off_pcw_, pc_w_T_.data(), cp_in, cfg_.periph_channels);
    cpu_kernels::transpose_2d(params_.data() + off_pow_, po_w_T_.data(), 2 * cfg_.periph_channels, D);
    cpu_kernels::transpose_2d(params_.data() + off_cfw_, cf_w_T_.data(), D, cfg_.fovea_c2);
    cpu_kernels::transpose_2d(params_.data() + off_cpw_, cp_w_T_.data(), D, cfg_.periph_channels);
  }

  float compute_kl_only() const {
    if (cfg_.freeze_conn) return 0.0f;
    const int NN = cfg_.n_regions * cfg_.n_regions;
    const float *mu = params_.data() + off_cmu_;
    const float *clv = params_.data() + off_clv_;
    double kl = 0.0;
    for (int idx = 0; idx < NN; ++idx) {
      const float act = graph_.active_mask[idx];
      if (act <= 0.0f) continue;
      const float lv = std::max(-12.0f, std::min(2.0f, clv[idx]));
      const float var = std::exp(lv);
      const float diff = mu[idx] - graph_.mu0[idx];
      kl += act * 0.5 * ((var + diff * diff) * graph_.inv_var0[idx] - 1.0 - lv + graph_.log_var0[idx]);
    }
    return static_cast<float>(kl);
  }

  void sample_connectome_one(const float *eps_nn, ThreadWorkspace &ws) const {
    const int NN = cfg_.n_regions * cfg_.n_regions;
    if (cfg_.freeze_conn) {
      for (int idx = 0; idx < NN; ++idx) {
        ws.c_ep[idx] = cfg_.coupling_g * graph_.c_anat_masked[idx];
      }
      return;
    }
    const float *mu = params_.data() + off_cmu_;
    const float *clv = params_.data() + off_clv_;
    for (int idx = 0; idx < NN; ++idx) {
      const float lv = std::max(-12.0f, std::min(2.0f, clv[idx]));
      const float st = std::exp(0.5f * lv);
      const float z = mu[idx] + st * (eps_nn ? eps_nn[idx] : 0.0f);
      ws.z_conn[idx] = z;
      const float e_a = graph_.c_anat_masked[idx] * std::exp(std::max(-10.0f, std::min(4.0f, z)));
      const float e_n = graph_.m_new[idx] * std::exp(std::max(-12.0f, std::min(2.0f, z)));
      ws.c_ep[idx] = cfg_.coupling_g * (e_a + e_n);
    }
  }

  static void flip_patch_h(const float *src, int P, float *dst) {
    for (int yy = 0; yy < P; ++yy) {
      for (int xx = 0; xx < P; ++xx) {
        const float *sp = src + (static_cast<size_t>(yy) * P + (P - 1 - xx)) * 3u;
        float *dp = dst + (static_cast<size_t>(yy) * P + xx) * 3u;
        dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
      }
    }
  }

  void fovea_fwd_one(ThreadWorkspace &ws, const float *patch_data, float fpres,
                     const float *fov_gain, float *fov_out_dst) const {
    const int P = cfg_.patch_size, P2 = P / 2, HW2 = P2 * P2;
    const int c1 = cfg_.fovea_c1, c2 = cfg_.fovea_c2, D = cfg_.d_model;
    cpu_kernels::conv2d_same_3x3_relu_fwd(
        patch_data, P, P, 3,
        params_.data() + off_fc1w_, params_.data() + off_fc1b_,
        nullptr, ws.c1_y.data(), c1);
    cpu_kernels::max_pool_2x2_fwd(ws.c1_y.data(), P, P, c1, ws.mp_y.data(), ws.mp_win.data());
    cpu_kernels::conv2d_same_3x3_relu_fwd(
        ws.mp_y.data(), P2, P2, c1,
        params_.data() + off_fc2w_, params_.data() + off_fc2b_,
        fov_gain, ws.c2_y.data(), c2);

    float mx_c[64], sum_e[64], mean_c[64], ex_c[64], ey_c[64];
    for (int c = 0; c < c2; ++c) {
      mx_c[c] = -1e30f; sum_e[c] = 0.0f; mean_c[c] = 0.0f; ex_c[c] = 0.0f; ey_c[c] = 0.0f;
    }
    for (int p = 0; p < HW2; ++p) {
      const float *c2p = ws.c2_y.data() + static_cast<size_t>(p) * c2;
      TVB_OMP_SIMD
      for (int c = 0; c < c2; ++c) {
        if (c2p[c] > mx_c[c]) mx_c[c] = c2p[c];
        mean_c[c] += c2p[c];
      }
    }
    for (int p = 0; p < HW2; ++p) {
      const float *c2p = ws.c2_y.data() + static_cast<size_t>(p) * c2;
      float *pr = ws.fov_probs.data() + static_cast<size_t>(p) * c2;
      for (int c = 0; c < c2; ++c) {
        const float ev = std::exp(c2p[c] - mx_c[c]);
        pr[c] = ev;
        sum_e[c] += ev;
      }
    }
    for (int c = 0; c < c2; ++c) sum_e[c] = 1.0f / (sum_e[c] + 1e-12f);
    for (int p = 0; p < HW2; ++p) {
      float *pr = ws.fov_probs.data() + static_cast<size_t>(p) * c2;
      const float gx = fxg_[p], gy = fyg_[p];
      TVB_OMP_SIMD
      for (int c = 0; c < c2; ++c) {
        pr[c] *= sum_e[c];
        ex_c[c] += pr[c] * gx;
        ey_c[c] += pr[c] * gy;
      }
    }
    const float inv_hw2 = 1.0f / static_cast<float>(HW2);
    for (int c = 0; c < c2; ++c) {
      ws.fov_feat[0 * c2 + c] = ex_c[c];
      ws.fov_feat[1 * c2 + c] = ey_c[c];
      ws.fov_feat[2 * c2 + c] = mx_c[c];
      ws.fov_feat[3 * c2 + c] = mean_c[c] * inv_hw2;
    }
    cpu_kernels::vec_mat_simd(ws.fov_feat.data(), params_.data() + off_fow_, params_.data() + off_fob_, ws.tmp_d.data(), 4 * c2, D);
    cpu_kernels::layer_norm_fwd(ws.tmp_d.data(), params_.data() + off_flng_, params_.data() + off_flnb_,
                                fov_out_dst, ws.fov_ln_xn.data(), ws.fov_ln_is.data(), D, 1e-5f);
    for (int d = 0; d < D; ++d) fov_out_dst[d] = std::tanh(fov_out_dst[d]) * fpres;
  }

  void fovea_bwd_one(ThreadWorkspace &ws, const float *patch_data, float fpres,
                     const float *fov_gain, const float *d_fov, float *d_tf) const {
    const int P = cfg_.patch_size, P2 = P / 2, HW2 = P2 * P2;
    const int c1 = cfg_.fovea_c1, c2 = cfg_.fovea_c2, D = cfg_.d_model;
    cpu_kernels::conv2d_same_3x3_relu_fwd(
        patch_data, P, P, 3, params_.data() + off_fc1w_, params_.data() + off_fc1b_, nullptr, ws.c1_y.data(), c1);
    cpu_kernels::max_pool_2x2_fwd(ws.c1_y.data(), P, P, c1, ws.mp_y.data(), ws.mp_win.data());
    cpu_kernels::conv2d_same_3x3_relu_fwd(
        ws.mp_y.data(), P2, P2, c1, params_.data() + off_fc2w_, params_.data() + off_fc2b_, fov_gain, ws.c2_y.data(), c2);

    float mx_c[64], sum_e[64], mean_c[64], ex_c[64], ey_c[64];
    uint32_t cmax_idx[64];
    for (int c = 0; c < c2; ++c) {
      mx_c[c] = -1e30f; sum_e[c] = 0.0f; mean_c[c] = 0.0f; ex_c[c] = 0.0f; ey_c[c] = 0.0f; cmax_idx[c] = 0;
    }
    for (int p = 0; p < HW2; ++p) {
      const float *c2p = ws.c2_y.data() + static_cast<size_t>(p) * c2;
      for (int c = 0; c < c2; ++c) {
        if (c2p[c] > mx_c[c]) { mx_c[c] = c2p[c]; cmax_idx[c] = static_cast<uint32_t>(p); }
        mean_c[c] += c2p[c];
      }
    }
    for (int p = 0; p < HW2; ++p) {
      const float *c2p = ws.c2_y.data() + static_cast<size_t>(p) * c2;
      float *pr = ws.fov_probs.data() + static_cast<size_t>(p) * c2;
      for (int c = 0; c < c2; ++c) {
        const float ev = std::exp(c2p[c] - mx_c[c]);
        pr[c] = ev;
        sum_e[c] += ev;
      }
    }
    for (int c = 0; c < c2; ++c) sum_e[c] = 1.0f / (sum_e[c] + 1e-12f);
    for (int p = 0; p < HW2; ++p) {
      float *pr = ws.fov_probs.data() + static_cast<size_t>(p) * c2;
      const float gx = fxg_[p], gy = fyg_[p];
      TVB_OMP_SIMD
      for (int c = 0; c < c2; ++c) {
        pr[c] *= sum_e[c];
        ex_c[c] += pr[c] * gx;
        ey_c[c] += pr[c] * gy;
      }
    }
    const float inv_hw2 = 1.0f / static_cast<float>(HW2);
    for (int c = 0; c < c2; ++c) {
      ws.fov_feat[0 * c2 + c] = ex_c[c];
      ws.fov_feat[1 * c2 + c] = ey_c[c];
      ws.fov_feat[2 * c2 + c] = mx_c[c];
      ws.fov_feat[3 * c2 + c] = mean_c[c] * inv_hw2;
    }
    cpu_kernels::vec_mat_simd(ws.fov_feat.data(), params_.data() + off_fow_, params_.data() + off_fob_, ws.tmp_d.data(), 4 * c2, D);
    float fov_is = 0.0f;
    float fov_pre[128];
    cpu_kernels::layer_norm_fwd(ws.tmp_d.data(), params_.data() + off_flng_, params_.data() + off_flnb_,
                                fov_pre, ws.fov_ln_xn.data(), &fov_is, D, 1e-5f);

    float d_fov_pre[128], d_fov_lin[128];
    for (int d = 0; d < D; ++d) {
      const float th = std::tanh(fov_pre[d]);
      d_fov_pre[d] = d_fov[d] * fpres * (1.0f - th * th);
      d_fov_lin[d] = 0.0f;
    }
    cpu_kernels::layer_norm_bwd_acc(d_fov_pre, ws.fov_ln_xn.data(), fov_is, params_.data() + off_flng_,
                                    d_fov_lin,
                                    (goff_flng_ != SIZE_MAX) ? (ws.grads.data() + goff_flng_) : nullptr,
                                    (goff_flnb_ != SIZE_MAX) ? (ws.grads.data() + goff_flnb_) : nullptr, D);
    if (goff_fow_ != SIZE_MAX) {
      cpu_kernels::outer_acc_simd(ws.fov_feat.data(), d_fov_lin, ws.grads.data() + goff_fow_, 4 * c2, D);
    }
    if (goff_fob_ != SIZE_MAX) {
      float *g_fob = ws.grads.data() + goff_fob_;
      TVB_OMP_SIMD
      for (int d = 0; d < D; ++d) g_fob[d] += d_fov_lin[d];
    }

    float d_ff[256] = {};
    cpu_kernels::vec_mat_simd(d_fov_lin, fo_w_T_.data(), nullptr, d_ff, D, 4 * c2);

    float sum_dp_pr[64] = {};
    for (int p = 0; p < HW2; ++p) {
      const float *pr = ws.fov_probs.data() + static_cast<size_t>(p) * c2;
      const float gx = fxg_[p], gy = fyg_[p];
      for (int c = 0; c < c2; ++c) {
        const float d_pr = d_ff[0 * c2 + c] * gx + d_ff[1 * c2 + c] * gy;
        sum_dp_pr[c] += d_pr * pr[c];
      }
    }
    std::fill(ws.dc2_buf.begin(), ws.dc2_buf.end(), 0.0f);
    for (int p = 0; p < HW2; ++p) {
      const float *pr = ws.fov_probs.data() + static_cast<size_t>(p) * c2;
      float *dc2 = ws.dc2_buf.data() + static_cast<size_t>(p) * c2;
      const float gx = fxg_[p], gy = fyg_[p];
      TVB_OMP_SIMD
      for (int c = 0; c < c2; ++c) {
        const float d_pr = d_ff[0 * c2 + c] * gx + d_ff[1 * c2 + c] * gy;
        dc2[c] = pr[c] * (d_pr - sum_dp_pr[c]) + d_ff[3 * c2 + c] * inv_hw2;
      }
    }
    for (int c = 0; c < c2; ++c) {
      ws.dc2_buf[static_cast<size_t>(cmax_idx[c]) * c2 + c] += d_ff[2 * c2 + c];
    }

    float d_fov_gain[64] = {};
    static thread_local std::vector<float> dummy_g;
    auto dummy_or = [&](size_t goff, size_t n) -> float * {
      if (goff != SIZE_MAX) return ws.grads.data() + goff;
      if (dummy_g.size() < n) dummy_g.resize(n);
      return dummy_g.data();
    };
    cpu_kernels::conv2d_same_3x3_relu_bwd(
        ws.mp_y.data(), P2, P2, c1, params_.data() + off_fc2w_, fov_gain,
        ws.c2_y.data(), ws.dc2_buf.data(), ws.dmp_buf.data(),
        dummy_or(goff_fc2w_, static_cast<size_t>(9) * c1 * c2),
        dummy_or(goff_fc2b_, static_cast<size_t>(c2)),
        cfg_.use_topdown_gain ? d_fov_gain : nullptr, ws.bwd_scr.data(), c2);

    if (cfg_.use_topdown_gain) {
      float d_fg_pre[64];
      for (int c = 0; c < c2; ++c) {
        const float th = ws.fov_td_g[c] - 1.0f;
        d_fg_pre[c] = d_fov_gain[c] * (1.0f - th * th);
      }
      if (goff_cfw_ != SIZE_MAX) {
        cpu_kernels::outer_acc_simd(ws.tf_b.data(), d_fg_pre, ws.grads.data() + goff_cfw_, D, c2);
      }
      if (goff_cfb_ != SIZE_MAX) {
        float *g_cfb = ws.grads.data() + goff_cfb_;
        TVB_OMP_SIMD
        for (int c = 0; c < c2; ++c) g_cfb[c] += d_fg_pre[c];
      }
      cpu_kernels::vec_mat_acc_simd(d_fg_pre, cf_w_T_.data(), d_tf, c2, D);
    }

    cpu_kernels::max_pool_2x2_bwd(ws.dmp_buf.data(), ws.mp_win.data(), P, P, c1, ws.dc1_buf.data());
    cpu_kernels::conv2d_same_3x3_relu_bwd(
        patch_data, P, P, 3, params_.data() + off_fc1w_, nullptr,
        ws.c1_y.data(), ws.dc1_buf.data(), nullptr,
        dummy_or(goff_fc1w_, static_cast<size_t>(9) * 3 * c1),
        dummy_or(goff_fc1b_, static_cast<size_t>(c1)),
        nullptr, ws.bwd_scr.data(), c1);
  }

  // Sensory forward for one episode -> populates ws.tmp_core_in[N, D]
  void compute_sensory_drive_one(ThreadWorkspace &ws, const float *img_b,
                                 float px, float py, int task_id, float cue_scale,
                                 bool blank_img, bool /*save_bwd*/, int /*f_idx*/) const {
    const int P = cfg_.patch_size;
    const int c2 = cfg_.fovea_c2;
    const int G = cfg_.periph_grid, GG = G * G, pc = cfg_.periph_channels;
    const int cp_in = cfg_.use_periph_radial ? 17 : 15;
    const int N = cfg_.n_regions, D = cfg_.d_model;
    const bool sym_motor = (cfg_.bilateral_mode && cfg_.symmetric_motor);

    // 1. Task embed & pos embed
    const float *te = params_.data() + off_te_ + static_cast<size_t>(task_id) * D;
    TVB_OMP_SIMD
    for (int d = 0; d < D; ++d) ws.tf_b[d] = te[d] * cue_scale;

    const float pos2[2] = {px, py};
    cpu_kernels::vec_mat_simd(pos2, params_.data() + off_pew_, params_.data() + off_peb_, ws.pos_raw.data(), 2, D);
    for (int d = 0; d < D; ++d) ws.pos_feat[d] = 0.35f * std::tanh(ws.pos_raw[d]);
    if (sym_motor) {
      const float pos2_l[2] = {-px, py};
      cpu_kernels::vec_mat_simd(pos2_l, params_.data() + off_pew_, params_.data() + off_peb_, ws.pos_raw_l.data(), 2, D);
      for (int d = 0; d < D; ++d) ws.pos_feat_l[d] = 0.35f * std::tanh(ws.pos_raw_l[d]);
    }

    // 2. Extract patch + foveal stem
    if (blank_img) {
      std::fill(ws.patch.begin(), ws.patch.end(), 0.0f);
      ws.fpres = 0.0f;
    } else {
      detail::extract_patch_one(img_b, cfg_.image_size, cfg_.image_size, 3,
                                px, py, P, ws.patch.data(), ws.fpres);
    }
    const float *fov_gain = nullptr;
    if (cfg_.use_topdown_gain) {
      cpu_kernels::vec_mat_simd(ws.tf_b.data(), params_.data() + off_cfw_, params_.data() + off_cfb_, ws.fov_td_g.data(), D, c2);
      for (int c = 0; c < c2; ++c) ws.fov_td_g[c] = 1.0f + std::tanh(ws.fov_td_g[c]);
      fov_gain = ws.fov_td_g.data();
    }
    fovea_fwd_one(ws, ws.patch.data(), ws.fpres, fov_gain, ws.fov_out.data());
    if (sym_motor) {
      if (blank_img) {
        std::fill(ws.patch_l.begin(), ws.patch_l.end(), 0.0f);
      } else {
        flip_patch_h(ws.patch.data(), P, ws.patch_l.data());
      }
      fovea_fwd_one(ws, ws.patch_l.data(), ws.fpres, fov_gain, ws.fov_out_l.data());
    }

    // 3. Peripheral stem(s)
    const int nb = cfg_.bilateral_mode ? 2 : 1;
    for (int bi = 0; bi < nb; ++bi) {
      const int hemi = cfg_.bilateral_mode ? (bi == 0 ? -1 : +1) : 0;
      const bool mir = sym_motor && (bi == 1);
      if (blank_img) {
        std::fill(ws.per_in[bi].begin(), ws.per_in[bi].end(), 0.0f);
        std::fill(ws.per_mask[bi].begin(), ws.per_mask[bi].end(), 0.0f);
        ws.per_inv_sum[bi] = 1.0f / 1e-5f;
        ws.per_pres[bi] = 0.0f;
      } else {
        detail::compute_periph_features_one(
            img_b, cfg_.image_size, cfg_.image_size, 3, G, px, py, ws.vis_now.data(),
            cfg_.use_periph_radial, hemi, ws.per_in[bi].data(), ws.per_mask[bi].data(),
            ws.per_inv_sum[bi], ws.per_pres[bi], mir, cfg_.ior_suppression);
      }

      const float *per_gain = nullptr;
      if (cfg_.use_topdown_gain) {
        cpu_kernels::vec_mat_simd(ws.tf_b.data(), params_.data() + off_cpw_, params_.data() + off_cpb_, ws.per_td_g[bi].data(), D, pc);
        for (int c = 0; c < pc; ++c) ws.per_td_g[bi][c] = 1.0f + std::tanh(ws.per_td_g[bi][c]);
        per_gain = ws.per_td_g[bi].data();
      }

      float p_sum[64], p_max[64];
      uint32_t p_mid[64];
      for (int c = 0; c < pc; ++c) {
        p_sum[c] = 0.0f;
        p_max[c] = -1e30f;
        p_mid[c] = 0;
      }
      for (int g = 0; g < GG; ++g) {
        const float *xin = ws.per_in[bi].data() + static_cast<size_t>(g) * cp_in;
        float *yh = ws.per_h1[bi].data() + static_cast<size_t>(g) * pc;
        cpu_kernels::vec_mat_simd(xin, params_.data() + off_pcw_, params_.data() + off_pcb_, yh, cp_in, pc);
        const float msk = ws.per_mask[bi][g];
        for (int c = 0; c < pc; ++c) {
          float v = yh[c] > 0.0f ? yh[c] : 0.0f;
          if (per_gain) v *= per_gain[c];
          v *= msk;
          yh[c] = v;
          p_sum[c] += v;
          if (v > p_max[c]) { p_max[c] = v; p_mid[c] = static_cast<uint32_t>(g); }
        }
      }
      for (int c = 0; c < pc; ++c) {
        ws.per_pooled[bi][c] = p_sum[c] * ws.per_inv_sum[bi];
        ws.per_pooled[bi][pc + c] = p_max[c];
        ws.per_max_idx[bi][c] = p_mid[c];
      }
      cpu_kernels::vec_mat_simd(ws.per_pooled[bi].data(), params_.data() + off_pow_, params_.data() + off_pob_, ws.tmp_d.data(), 2 * pc, D);
      cpu_kernels::layer_norm_fwd(ws.tmp_d.data(), params_.data() + off_plng_, params_.data() + off_plnb_,
                                  ws.per_out[bi].data(), nullptr, nullptr, D, 1e-5f);
      for (int d = 0; d < D; ++d) ws.per_out[bi][d] = std::tanh(ws.per_out[bi][d]) * ws.per_pres[bi];
    }

    // 4. Scatter to cortical core_in[N, D]
    std::fill(ws.tmp_core_in.begin(), ws.tmp_core_in.end(), 0.0f);
    if (cfg_.bilateral_mode) {
      ws.wfr = detail::sigmoid_f(-px / 0.15f);
      ws.wfl = detail::sigmoid_f(+px / 0.15f);
      float *rv1 = ws.tmp_core_in.data() + static_cast<size_t>(cfg_.roi_r_v1) * D;
      float *lv1 = ws.tmp_core_in.data() + static_cast<size_t>(cfg_.roi_l_v1) * D;
      float *rpc = ws.tmp_core_in.data() + static_cast<size_t>(cfg_.roi_r_pcip) * D;
      float *lpc = ws.tmp_core_in.data() + static_cast<size_t>(cfg_.roi_l_pcip) * D;
      float *rpf = ws.tmp_core_in.data() + static_cast<size_t>(cfg_.roi_r_pfc) * D;
      float *lpf = ws.tmp_core_in.data() + static_cast<size_t>(cfg_.roi_l_pfc) * D;
      const float *fov_l = sym_motor ? ws.fov_out_l.data() : ws.fov_out.data();
      const float *pos_l = sym_motor ? ws.pos_feat_l.data() : ws.pos_feat.data();
      TVB_OMP_SIMD
      for (int d = 0; d < D; ++d) {
        rv1[d] = ws.wfr * ws.fov_out[d] + ws.per_out[0][d];
        lv1[d] = ws.wfl * fov_l[d] + ws.per_out[1][d];
        rpc[d] = ws.pos_feat[d];
        lpc[d] = pos_l[d];
        rpf[d] = ws.tf_b[d];
        lpf[d] = ws.tf_b[d];
      }
    } else {
      float *rv1 = ws.tmp_core_in.data() + static_cast<size_t>(cfg_.roi_r_v1) * D;
      float *rpc = ws.tmp_core_in.data() + static_cast<size_t>(cfg_.roi_r_pcip) * D;
      float *rpf = ws.tmp_core_in.data() + static_cast<size_t>(cfg_.roi_r_pfc) * D;
      TVB_OMP_SIMD
      for (int d = 0; d < D; ++d) {
        rv1[d] = ws.fov_out[d] + ws.per_out[0][d];
        rpc[d] = ws.pos_feat[d];
        rpf[d] = ws.tf_b[d];
      }
    }
  }

  // Sensory backward: given d_core_in[N, D] and task_id, px, py, cue_scale, accumulates into ws.grads
  void sensory_bwd_acc(ThreadWorkspace &ws, const float *d_core_in,
                       int task_id, float px, float py, float cue_scale,
                       bool blank_img, const float *img_b) const {
    const int P = cfg_.patch_size;
    const int c2 = cfg_.fovea_c2;
    const int G = cfg_.periph_grid, GG = G * G, pc = cfg_.periph_channels;
    const int cp_in = cfg_.use_periph_radial ? 17 : 15;
    const int D = cfg_.d_model;
    const bool sym_motor = (cfg_.bilateral_mode && cfg_.symmetric_motor);

    // 1. Recompute minimal forward sensory intermediates into ws
    const float *te = params_.data() + off_te_ + static_cast<size_t>(task_id) * D;
    TVB_OMP_SIMD
    for (int d = 0; d < D; ++d) ws.tf_b[d] = te[d] * cue_scale;

    const float pos2[2] = {px, py};
    cpu_kernels::vec_mat_simd(pos2, params_.data() + off_pew_, params_.data() + off_peb_, ws.pos_raw.data(), 2, D);
    for (int d = 0; d < D; ++d) ws.pos_feat[d] = 0.35f * std::tanh(ws.pos_raw[d]);

    // Extract d_fov_r, d_fov_l, d_per[2], d_pos, d_pos_l, d_tf from d_core_in
    float d_fov[128], d_fov_l[128], d_per[2][128], d_pos[128], d_pos_l[128], d_tf[128];
    const float *drv1 = d_core_in + static_cast<size_t>(cfg_.roi_r_v1) * D;
    const float *drpc = d_core_in + static_cast<size_t>(cfg_.roi_r_pcip) * D;
    const float *drpf = d_core_in + static_cast<size_t>(cfg_.roi_r_pfc) * D;
    if (cfg_.bilateral_mode) {
      ws.wfr = detail::sigmoid_f(-px / 0.15f);
      ws.wfl = detail::sigmoid_f(+px / 0.15f);
      const float *dlv1 = d_core_in + static_cast<size_t>(cfg_.roi_l_v1) * D;
      const float *dlpc = d_core_in + static_cast<size_t>(cfg_.roi_l_pcip) * D;
      const float *dlpf = d_core_in + static_cast<size_t>(cfg_.roi_l_pfc) * D;
      TVB_OMP_SIMD
      for (int d = 0; d < D; ++d) {
        if (sym_motor) {
          d_fov[d] = ws.wfr * drv1[d];
          d_fov_l[d] = ws.wfl * dlv1[d];
          d_pos[d] = drpc[d];
          d_pos_l[d] = dlpc[d];
        } else {
          d_fov[d] = ws.wfr * drv1[d] + ws.wfl * dlv1[d];
          d_pos[d] = drpc[d] + dlpc[d];
        }
        d_per[0][d] = drv1[d];
        d_per[1][d] = dlv1[d];
        d_tf[d] = drpf[d] + dlpf[d];
      }
    } else {
      TVB_OMP_SIMD
      for (int d = 0; d < D; ++d) {
        d_fov[d] = drv1[d];
        d_per[0][d] = drv1[d];
        d_pos[d] = drpc[d];
        d_tf[d] = drpf[d];
      }
    }

    // Position embed backward
    float d_pos_raw[128];
    for (int d = 0; d < D; ++d) {
      const float th = std::tanh(ws.pos_raw[d]);
      d_pos_raw[d] = d_pos[d] * 0.35f * (1.0f - th * th);
    }
    if (goff_pew_ != SIZE_MAX) cpu_kernels::outer_acc_simd(pos2, d_pos_raw, ws.grads.data() + goff_pew_, 2, D);
    if (goff_peb_ != SIZE_MAX) {
      float *g_peb = ws.grads.data() + goff_peb_;
      TVB_OMP_SIMD
      for (int d = 0; d < D; ++d) g_peb[d] += d_pos_raw[d];
    }
    if (sym_motor) {
      const float pos2_l[2] = {-px, py};
      cpu_kernels::vec_mat_simd(pos2_l, params_.data() + off_pew_, params_.data() + off_peb_, ws.pos_raw_l.data(), 2, D);
      float d_pos_raw_l[128];
      for (int d = 0; d < D; ++d) {
        const float th = std::tanh(ws.pos_raw_l[d]);
        d_pos_raw_l[d] = d_pos_l[d] * 0.35f * (1.0f - th * th);
      }
      if (goff_pew_ != SIZE_MAX) cpu_kernels::outer_acc_simd(pos2_l, d_pos_raw_l, ws.grads.data() + goff_pew_, 2, D);
      if (goff_peb_ != SIZE_MAX) {
        float *g_peb = ws.grads.data() + goff_peb_;
        TVB_OMP_SIMD
        for (int d = 0; d < D; ++d) g_peb[d] += d_pos_raw_l[d];
      }
    }

    // 2. Foveal stem backward
    if (blank_img) {
      std::fill(ws.patch.begin(), ws.patch.end(), 0.0f);
      ws.fpres = 0.0f;
    } else {
      detail::extract_patch_one(img_b, cfg_.image_size, cfg_.image_size, 3,
                                px, py, P, ws.patch.data(), ws.fpres);
    }
    const float *fov_gain = nullptr;
    if (cfg_.use_topdown_gain) {
      cpu_kernels::vec_mat_simd(ws.tf_b.data(), params_.data() + off_cfw_, params_.data() + off_cfb_, ws.fov_td_g.data(), D, c2);
      for (int c = 0; c < c2; ++c) ws.fov_td_g[c] = 1.0f + std::tanh(ws.fov_td_g[c]);
      fov_gain = ws.fov_td_g.data();
    }
    fovea_bwd_one(ws, ws.patch.data(), ws.fpres, fov_gain, d_fov, d_tf);
    if (sym_motor) {
      if (blank_img) {
        std::fill(ws.patch_l.begin(), ws.patch_l.end(), 0.0f);
      } else {
        flip_patch_h(ws.patch.data(), P, ws.patch_l.data());
      }
      fovea_bwd_one(ws, ws.patch_l.data(), ws.fpres, fov_gain, d_fov_l, d_tf);
    }

    // 3. Peripheral stem(s) backward
    const int nb = cfg_.bilateral_mode ? 2 : 1;
    for (int bi = 0; bi < nb; ++bi) {
      const int hemi = cfg_.bilateral_mode ? (bi == 0 ? -1 : +1) : 0;
      const bool mir = sym_motor && (bi == 1);
      if (blank_img) {
        std::fill(ws.per_in[bi].begin(), ws.per_in[bi].end(), 0.0f);
        std::fill(ws.per_mask[bi].begin(), ws.per_mask[bi].end(), 0.0f);
        ws.per_inv_sum[bi] = 1.0f / 1e-5f;
        ws.per_pres[bi] = 0.0f;
      } else {
        detail::compute_periph_features_one(
            img_b, cfg_.image_size, cfg_.image_size, 3, G, px, py, ws.vis_now.data(),
            cfg_.use_periph_radial, hemi, ws.per_in[bi].data(), ws.per_mask[bi].data(),
            ws.per_inv_sum[bi], ws.per_pres[bi], mir, cfg_.ior_suppression);
      }

      const float *per_gain = nullptr;
      if (cfg_.use_topdown_gain) {
        cpu_kernels::vec_mat_simd(ws.tf_b.data(), params_.data() + off_cpw_, params_.data() + off_cpb_, ws.per_td_g[bi].data(), D, pc);
        for (int c = 0; c < pc; ++c) ws.per_td_g[bi][c] = 1.0f + std::tanh(ws.per_td_g[bi][c]);
        per_gain = ws.per_td_g[bi].data();
      }
      float p_sum[64], p_max[64];
      uint32_t p_mid[64];
      for (int c = 0; c < pc; ++c) { p_sum[c] = 0.0f; p_max[c] = -1e30f; p_mid[c] = 0; }
      for (int g = 0; g < GG; ++g) {
        const float *xin = ws.per_in[bi].data() + static_cast<size_t>(g) * cp_in;
        float *yh = ws.per_h1[bi].data() + static_cast<size_t>(g) * pc;
        cpu_kernels::vec_mat_simd(xin, params_.data() + off_pcw_, params_.data() + off_pcb_, yh, cp_in, pc);
        const float msk = ws.per_mask[bi][g];
        for (int c = 0; c < pc; ++c) {
          float v = yh[c] > 0.0f ? yh[c] : 0.0f;
          if (per_gain) v *= per_gain[c];
          v *= msk;
          yh[c] = v;
          p_sum[c] += v;
          if (v > p_max[c]) { p_max[c] = v; p_mid[c] = static_cast<uint32_t>(g); }
        }
      }
      for (int c = 0; c < pc; ++c) {
        ws.per_pooled[bi][c] = p_sum[c] * ws.per_inv_sum[bi];
        ws.per_pooled[bi][pc + c] = p_max[c];
      }
      cpu_kernels::vec_mat_simd(ws.per_pooled[bi].data(), params_.data() + off_pow_, params_.data() + off_pob_, ws.tmp_d.data(), 2 * pc, D);
      float per_pre[128], per_xn[128], per_is = 0.0f;
      cpu_kernels::layer_norm_fwd(ws.tmp_d.data(), params_.data() + off_plng_, params_.data() + off_plnb_,
                                  per_pre, per_xn, &per_is, D, 1e-5f);

      float d_per_pre[128], d_per_lin[128];
      for (int d = 0; d < D; ++d) {
        const float th = std::tanh(per_pre[d]);
        d_per_pre[d] = d_per[bi][d] * ws.per_pres[bi] * (1.0f - th * th);
        d_per_lin[d] = 0.0f;
      }
      cpu_kernels::layer_norm_bwd_acc(d_per_pre, per_xn, per_is, params_.data() + off_plng_,
                                      d_per_lin,
                                      (goff_plng_ != SIZE_MAX) ? (ws.grads.data() + goff_plng_) : nullptr,
                                      (goff_plnb_ != SIZE_MAX) ? (ws.grads.data() + goff_plnb_) : nullptr, D);
      if (goff_pow_ != SIZE_MAX) {
        cpu_kernels::outer_acc_simd(ws.per_pooled[bi].data(), d_per_lin, ws.grads.data() + goff_pow_, 2 * pc, D);
      }
      if (goff_pob_ != SIZE_MAX) {
        float *g_pob = ws.grads.data() + goff_pob_;
        TVB_OMP_SIMD
        for (int d = 0; d < D; ++d) g_pob[d] += d_per_lin[d];
      }

      float d_pool[128] = {};
      cpu_kernels::vec_mat_simd(d_per_lin, po_w_T_.data(), nullptr, d_pool, D, 2 * pc);
      const float invs = ws.per_inv_sum[bi];
      float d_per_gain[64] = {};
      float *g_pcw = (goff_pcw_ != SIZE_MAX) ? (ws.grads.data() + goff_pcw_) : nullptr;
      float *g_pcb = (goff_pcb_ != SIZE_MAX) ? (ws.grads.data() + goff_pcb_) : nullptr;

      for (int g = 0; g < GG; ++g) {
        const float msk = ws.per_mask[bi][g];
        const float *yh = ws.per_h1[bi].data() + static_cast<size_t>(g) * pc;
        const float *xin = ws.per_in[bi].data() + static_cast<size_t>(g) * cp_in;
        float dh[64];
        bool any_active = false;
        for (int c = 0; c < pc; ++c) {
          float g_masked = d_pool[c] * invs + (p_mid[c] == g ? d_pool[pc + c] : 0.0f);
          if (yh[c] > 0.0f && msk > 0.0f) {
            float g_post = g_masked * msk;
            if (per_gain) {
              d_per_gain[c] += g_post * (yh[c] / (per_gain[c] * msk));
              g_post *= per_gain[c];
            }
            dh[c] = g_post;
            any_active = true;
          } else {
            dh[c] = 0.0f;
          }
        }
        if (any_active) {
          if (g_pcw) cpu_kernels::outer_acc_simd(xin, dh, g_pcw, cp_in, pc);
          if (g_pcb) {
            TVB_OMP_SIMD
            for (int c = 0; c < pc; ++c) g_pcb[c] += dh[c];
          }
        }
      }

      if (cfg_.use_topdown_gain) {
        float d_pg_pre[64];
        for (int c = 0; c < pc; ++c) {
          const float th = ws.per_td_g[bi][c] - 1.0f;
          d_pg_pre[c] = d_per_gain[c] * (1.0f - th * th);
        }
        if (goff_cpw_ != SIZE_MAX) {
          cpu_kernels::outer_acc_simd(ws.tf_b.data(), d_pg_pre, ws.grads.data() + goff_cpw_, D, pc);
        }
        if (goff_cpb_ != SIZE_MAX) {
          float *g_cpb = ws.grads.data() + goff_cpb_;
          TVB_OMP_SIMD
          for (int c = 0; c < pc; ++c) g_cpb[c] += d_pg_pre[c];
        }
        cpu_kernels::vec_mat_acc_simd(d_pg_pre, cp_w_T_.data(), d_tf, pc, D);
      }
    }

    // 4. Task embedding gradient
    if (goff_te_ != SIZE_MAX) {
      float *g_te = ws.grads.data() + goff_te_ + static_cast<size_t>(task_id) * D;
      TVB_OMP_SIMD
      for (int d = 0; d < D; ++d) g_te[d] += d_tf[d] * cue_scale;
    }
  }

  // Forward one cortical micro-step inside Pass 1 (ring buffer) or Pass 2 (full timeline)
  void cortical_microstep_fwd(ThreadWorkspace &ws, int slot_or_ms,
                              bool full_timeline_mode, int ks,
                              const float *cort_noise_nd,
                              float *s_out_nh, float *x_out_nd = nullptr) const {
    const int N = cfg_.n_regions, H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, D = cfg_.d_model;
    const int K = cfg_.steps_per_token, max_lag = graph_.max_lag;
    const float *y_src = full_timeline_mode ? ws.y_timeline.data() : ws.y_hist_ring.data();
    const int write_idx = full_timeline_mode ? (slot_or_ms + 1) : slot_or_ms;

    for (int i = 0; i < N; ++i) {
      const float lm = lesion_mask_[i];
      float x_raw[128], x_in[128], y_acc[128];
      const float *ci = ws.tmp_core_in.data() + static_cast<size_t>(i) * D;
      TVB_OMP_SIMD
      for (int d = 0; d < D; ++d) x_raw[d] = ci[d] * lm;

      const int e0 = graph_.in_offsets[i], e1 = graph_.in_offsets[i + 1];
      for (int ei = e0; ei < e1; ++ei) {
        const int src = graph_.in_srcs[ei];
        const int lag = graph_.in_lags[ei];
        const float c_ij = ws.c_ep[static_cast<size_t>(i) * N + src];
        const int r_slot = full_timeline_mode
                               ? (slot_or_ms + 1 - lag)  // slot_or_ms starts at max_lag-1 -> read max_lag-lag..
                               : ((slot_or_ms - lag + max_lag) % max_lag);
        const float *y_del = y_src + (static_cast<size_t>(r_slot) * N + src) * D;
        TVB_OMP_SIMD
        for (int d = 0; d < D; ++d) x_raw[d] += c_ij * y_del[d];
      }
      if (cort_noise_nd) {
        const float *ni = cort_noise_nd + static_cast<size_t>(i) * D;
        TVB_OMP_SIMD
        for (int d = 0; d < D; ++d) x_raw[d] += ni[d];
      }
      for (int d = 0; d < D; ++d) {
        x_in[d] = 3.0f * std::tanh(x_raw[d] * (1.0f / 3.0f)) * lm;
        y_acc[d] = cfg_.use_block_residual ? x_in[d] : 0.0f;
      }
      if (x_out_nd) {
        std::copy_n(x_in, D, x_out_nd + static_cast<size_t>(i) * D);
      }
      if (full_timeline_mode) {
        std::copy_n(x_in, D, ws.x_in_fix.data() + (static_cast<size_t>(ks) * N + i) * D);
      }

      const float u = lam_[i], leak = leak_[i];
      for (int h = 0; h < H; ++h) {
        const int w_slot = cfg_.per_region_weights ? (i * H + h) : h;
        const float *wq = params_.data() + off_wq_ + static_cast<size_t>(w_slot) * D * dk;
        const float *wk = params_.data() + off_wk_ + static_cast<size_t>(w_slot) * D * dk;
        const float *wv = params_.data() + off_wv_ + static_cast<size_t>(w_slot) * D * dv;
        const float *wy = params_.data() + off_wy_ + static_cast<size_t>(w_slot) * dv * D;
        const float *AhT = a_h_T_.data() + static_cast<size_t>(h) * dk * dk;
        float *M = ws.M_cur.data() + (static_cast<size_t>(i) * H + h) * dk * dv;

        float qv[64], kv[64], vv[64], ka[64], qa[64], Aq[64], pred[64], ov[64];
        cpu_kernels::vec_mat_simd(x_in, wq, nullptr, qv, D, dk);
        cpu_kernels::vec_mat_simd(x_in, wk, nullptr, kv, D, dk);
        cpu_kernels::vec_mat_simd(x_in, wv, nullptr, vv, D, dv);

        float ksq = 0.0f, qsq = 0.0f;
        for (int ki = 0; ki < dk; ++ki) {
          ka[ki] = cpu_kernels::apply_act(kv[ki], cfg_.act_kind);
          qa[ki] = cpu_kernels::apply_act(qv[ki], cfg_.act_kind);
          ksq += ka[ki] * ka[ki];
          qsq += qa[ki] * qa[ki];
        }
        const float nk = std::sqrt(ksq + 1e-12f);
        const float nq = std::sqrt(qsq + 1e-12f);
        const float ik = cfg_.norm_kq ? (1.0f / (nk + 1e-3f)) : 1.0f;
        const float iq = cfg_.norm_kq ? (1.0f / (nq + 1e-3f)) : 1.0f;
        float kn[64], qn[64];
        TVB_OMP_SIMD
        for (int ki = 0; ki < dk; ++ki) {
          kn[ki] = ka[ki] * ik;
          qn[ki] = qa[ki] * iq;
        }
        cpu_kernels::vec_mat_simd(qn, AhT, nullptr, Aq, dk, dk);

        if (cfg_.delta_rule) {
          TVB_OMP_SIMD
          for (int vi = 0; vi < dv; ++vi) pred[vi] = 0.0f;
          for (int ki = 0; ki < dk; ++ki) {
            const float kval = kn[ki];
            const float *mr = M + static_cast<size_t>(ki) * dv;
            TVB_OMP_SIMD
            for (int vi = 0; vi < dv; ++vi) pred[vi] += kval * mr[vi];
          }
          TVB_OMP_SIMD
          for (int vi = 0; vi < dv; ++vi) vv[vi] -= pred[vi];
        }

        TVB_OMP_SIMD
        for (int vi = 0; vi < dv; ++vi) ov[vi] = 0.0f;
        float dmsq = 0.0f;
        for (int ki = 0; ki < dk; ++ki) {
          const float uk = u * kn[ki], aqk = Aq[ki];
          float *mr = M + static_cast<size_t>(ki) * dv;
          TVB_OMP_SIMD_RED(dmsq)
          for (int vi = 0; vi < dv; ++vi) {
            const float m_old = mr[vi];
            const float dm = uk * vv[vi] - u * leak * m_old;
            const float m_new = m_old + dm;
            mr[vi] = m_new;
            dmsq += dm * dm;
            ov[vi] += aqk * m_new;
          }
        }
        if (s_out_nh) s_out_nh[i * H + h] = std::sqrt(dmsq + 1e-12f);
        cpu_kernels::vec_mat_acc_simd(ov, wy, y_acc, dv, D);
      }

      float *y_dst = full_timeline_mode
                         ? (ws.y_timeline.data() + (static_cast<size_t>(write_idx) * N + i) * D)
                         : (ws.y_hist_ring.data() + (static_cast<size_t>(write_idx) * N + i) * D);
      if (cfg_.use_ln) {
        cpu_kernels::layer_norm_fwd(y_acc, params_.data() + off_lng_, params_.data() + off_lnb_,
                                    y_dst, nullptr, nullptr, D, 1e-5f);
      } else {
        TVB_OMP_SIMD
        for (int d = 0; d < D; ++d) y_dst[d] = y_acc[d];
      }
      if (lm != 1.0f) {
        TVB_OMP_SIMD
        for (int d = 0; d < D; ++d) y_dst[d] *= lm;
      }
    }
  }

  void cortical_fixation_bwd(ThreadWorkspace &ws, int f_idx,
                             const float *d_y_fin, float *d_core_in) const {
    const int K = cfg_.steps_per_token, max_lag = graph_.max_lag;
    cortical_segment_bwd(ws, f_idx, max_lag - 1 + f_idx * K, K, nullptr, 0, 1,
                         d_y_fin, nullptr, nullptr, nullptr, d_core_in);
  }

  // Forward + backward of 1 segment of length K_seg in Pass 2:
  // Updates ws.grads, ws.dc_ep, ws.dy_timeline, ws.dM_head across micro-steps ks = K_seg-1..0
  void cortical_segment_bwd(ThreadWorkspace &ws, int f_idx, int t0_ms, int K_seg,
                            const float *cort_noise_seg_tbnd, int b_noise, int B_noise,
                            const float *d_y_fin,
                            const float *dx_tr_knd, const float *dy_tr_knd, const float *ds_tr_knh,
                            float *d_core_in) const {
    const int N = cfg_.n_regions, H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, D = cfg_.d_model;

    // 1. Load M_ckpt[f] into ws.M_cur (if f == 0 -> zeros)
    if (f_idx == 0) {
      std::fill(ws.M_cur.begin(), ws.M_cur.end(), 0.0f);
    } else {
      const size_t m_sz = static_cast<size_t>(N) * H * dk * dv;
      std::copy_n(ws.M_ckpts.data() + static_cast<size_t>(f_idx - 1) * m_sz, m_sz, ws.M_cur.data());
    }

    // 2. Recompute x_in[ks, N, D]
    for (int ks = 0; ks < K_seg; ++ks) {
      const int ms = t0_ms + ks;
      const float *n_step = cort_noise_seg_tbnd
                                ? (cort_noise_seg_tbnd + (static_cast<size_t>(ks) * B_noise + b_noise) * N * D)
                                : nullptr;
      for (int i = 0; i < N; ++i) {
        const float lm = lesion_mask_[i];
        float x_raw[128], x_in[128];
        const float *ci = ws.tmp_core_in.data() + static_cast<size_t>(i) * D;
        TVB_OMP_SIMD
        for (int d = 0; d < D; ++d) x_raw[d] = ci[d] * lm;
        const int e0 = graph_.in_offsets[i], e1 = graph_.in_offsets[i + 1];
        for (int ei = e0; ei < e1; ++ei) {
          const int src = graph_.in_srcs[ei];
          const int lag = graph_.in_lags[ei];
          const float c_ij = ws.c_ep[static_cast<size_t>(i) * N + src];
          const float *y_del = ws.y_timeline.data() + (static_cast<size_t>(ms + 1 - lag) * N + src) * D;
          TVB_OMP_SIMD
          for (int d = 0; d < D; ++d) x_raw[d] += c_ij * y_del[d];
        }
        if (n_step) {
          const float *ni = n_step + static_cast<size_t>(i) * D;
          TVB_OMP_SIMD
          for (int d = 0; d < D; ++d) x_raw[d] += ni[d];
        }
        for (int d = 0; d < D; ++d) x_in[d] = 3.0f * std::tanh(x_raw[d] * (1.0f / 3.0f)) * lm;
        std::copy_n(x_in, D, ws.x_in_fix.data() + (static_cast<size_t>(ks) * N + i) * D);
      }
    }

    // Add d_y_fin into dy_timeline[t0_ms + K_seg]
    if (d_y_fin) {
      float *dy_end = ws.dy_timeline.data() + static_cast<size_t>(t0_ms + K_seg) * N * D;
      TVB_OMP_SIMD
      for (size_t i = 0; i < static_cast<size_t>(N) * D; ++i) dy_end[i] += d_y_fin[i];
    }

    std::fill_n(d_core_in, static_cast<size_t>(N) * D, 0.0f);

    // 3. Forward across ks = 0..K_seg-1 to populate step caches + advance M_cur -> M_end
    for (int ks = 0; ks < K_seg; ++ks) {
      for (int i = 0; i < N; ++i) {
        const float *x_in = ws.x_in_fix.data() + (static_cast<size_t>(ks) * N + i) * D;
        const float u = lam_[i], leak = leak_[i];
        float y_acc[128];
        TVB_OMP_SIMD
        for (int d = 0; d < D; ++d) y_acc[d] = cfg_.use_block_residual ? x_in[d] : 0.0f;

        for (int h = 0; h < H; ++h) {
          const size_t nh_idx = static_cast<size_t>(i) * H + h;
          const size_t nh_step = static_cast<size_t>(ks) * N * H + nh_idx;
          const int w_slot = cfg_.per_region_weights ? static_cast<int>(nh_idx) : h;
          const float *wq = params_.data() + off_wq_ + static_cast<size_t>(w_slot) * D * dk;
          const float *wk = params_.data() + off_wk_ + static_cast<size_t>(w_slot) * D * dk;
          const float *wv = params_.data() + off_wv_ + static_cast<size_t>(w_slot) * D * dv;
          const float *wy = params_.data() + off_wy_ + static_cast<size_t>(w_slot) * dv * D;
          const float *AhT = a_h_T_.data() + static_cast<size_t>(h) * dk * dk;
          float *M = ws.M_cur.data() + nh_idx * dk * dv;

          float *qr = ws.q_raw_fix.data() + nh_step * dk;
          float *kr = ws.k_raw_fix.data() + nh_step * dk;
          float *vv = ws.v_fix.data() + nh_step * dv;
          float *qa = ws.q_act_fix.data() + nh_step * dk;
          float *ka = ws.k_act_fix.data() + nh_step * dk;
          float *qn = ws.q_norm_fix.data() + nh_step * dk;
          float *kn = ws.k_norm_fix.data() + nh_step * dk;
          float *Aq = ws.Aq_fix.data() + nh_step * dk;
          float *er = ws.err_fix.data() + nh_step * dv;
          float *ov = ws.o_fix.data() + nh_step * dv;

          cpu_kernels::vec_mat_simd(x_in, wq, nullptr, qr, D, dk);
          cpu_kernels::vec_mat_simd(x_in, wk, nullptr, kr, D, dk);
          cpu_kernels::vec_mat_simd(x_in, wv, nullptr, vv, D, dv);

          float ksq = 0.0f, qsq = 0.0f;
          for (int ki = 0; ki < dk; ++ki) {
            ka[ki] = cpu_kernels::apply_act(kr[ki], cfg_.act_kind);
            qa[ki] = cpu_kernels::apply_act(qr[ki], cfg_.act_kind);
            ksq += ka[ki] * ka[ki];
            qsq += qa[ki] * qa[ki];
          }
          const float nk = std::sqrt(ksq + 1e-12f);
          const float nq = std::sqrt(qsq + 1e-12f);
          ws.invk_fix[nh_step] = nk;
          ws.invq_fix[nh_step] = nq;
          const float ik = cfg_.norm_kq ? (1.0f / (nk + 1e-3f)) : 1.0f;
          const float iq = cfg_.norm_kq ? (1.0f / (nq + 1e-3f)) : 1.0f;
          TVB_OMP_SIMD
          for (int ki = 0; ki < dk; ++ki) {
            kn[ki] = ka[ki] * ik;
            qn[ki] = qa[ki] * iq;
          }
          cpu_kernels::vec_mat_simd(qn, AhT, nullptr, Aq, dk, dk);

          float pred[64];
          if (cfg_.delta_rule) {
            TVB_OMP_SIMD
            for (int vi = 0; vi < dv; ++vi) pred[vi] = 0.0f;
            for (int ki = 0; ki < dk; ++ki) {
              const float kval = kn[ki];
              const float *mr = M + static_cast<size_t>(ki) * dv;
              TVB_OMP_SIMD
              for (int vi = 0; vi < dv; ++vi) pred[vi] += kval * mr[vi];
            }
            TVB_OMP_SIMD
            for (int vi = 0; vi < dv; ++vi) er[vi] = vv[vi] - pred[vi];
          } else {
            TVB_OMP_SIMD
            for (int vi = 0; vi < dv; ++vi) er[vi] = vv[vi];
          }

          TVB_OMP_SIMD
          for (int vi = 0; vi < dv; ++vi) ov[vi] = 0.0f;
          float dmsq = 0.0f;
          for (int ki = 0; ki < dk; ++ki) {
            const float uk = u * kn[ki], aqk = Aq[ki];
            float *mr = M + static_cast<size_t>(ki) * dv;
            TVB_OMP_SIMD_RED(dmsq)
            for (int vi = 0; vi < dv; ++vi) {
              const float dm_s = uk * er[vi] - u * leak * mr[vi];
              const float m_new = mr[vi] + dm_s;
              mr[vi] = m_new;
              dmsq += dm_s * dm_s;
              ov[vi] += aqk * m_new;
            }
          }
          ws.s_fix[nh_step] = std::sqrt(dmsq + 1e-12f);
          cpu_kernels::vec_mat_acc_simd(ov, wy, y_acc, dv, D);
        }
        if (cfg_.use_ln) {
          float y_tmp[128], is_tmp = 0.0f;
          cpu_kernels::layer_norm_fwd(
              y_acc, params_.data() + off_lng_, params_.data() + off_lnb_, y_tmp,
              ws.y_ln_xn_fix.data() + (static_cast<size_t>(ks) * N + i) * D, &is_tmp, D, 1e-5f);
          ws.y_ln_is_fix[static_cast<size_t>(ks) * N + i] = is_tmp;
        }
      }
    }

    // 4. Reverse scan across ks = K_seg-1..0
    const float *dy_out_tl = ws.dy_timeline.data();
    float *dy_tl_mut = ws.dy_timeline.data();
    for (int ks = K_seg - 1; ks >= 0; --ks) {
      const int ms = t0_ms + ks;
      for (int i = 0; i < N; ++i) {
        const float lm = lesion_mask_[i];
        const float *dy_top_ptr = dy_out_tl + (static_cast<size_t>(ms + 1) * N + i) * D;
        const float *dy_tr_step = dy_tr_knd ? (dy_tr_knd + (static_cast<size_t>(ks) * N + i) * D) : nullptr;
        float dy_top[128];
        TVB_OMP_SIMD
        for (int d = 0; d < D; ++d) {
          dy_top[d] = (dy_top_ptr[d] + (dy_tr_step ? dy_tr_step[d] : 0.0f)) * lm;
        }
        float dy_acc[128];
        if (cfg_.use_ln) {
          TVB_OMP_SIMD
          for (int d = 0; d < D; ++d) dy_acc[d] = 0.0f;
          cpu_kernels::layer_norm_bwd_acc(
              dy_top, ws.y_ln_xn_fix.data() + (static_cast<size_t>(ks) * N + i) * D,
              ws.y_ln_is_fix[static_cast<size_t>(ks) * N + i],
              params_.data() + off_lng_, dy_acc, nullptr, nullptr, D);
        } else {
          TVB_OMP_SIMD
          for (int d = 0; d < D; ++d) dy_acc[d] = dy_top[d];
        }

        const float *x_in = ws.x_in_fix.data() + (static_cast<size_t>(ks) * N + i) * D;
        const float *dx_tr_step = dx_tr_knd ? (dx_tr_knd + (static_cast<size_t>(ks) * N + i) * D) : nullptr;
        float dx_in[128];
        TVB_OMP_SIMD
        for (int d = 0; d < D; ++d) {
          dx_in[d] = (cfg_.use_block_residual ? dy_acc[d] : 0.0f) + (dx_tr_step ? dx_tr_step[d] : 0.0f);
        }

        const float u = lam_[i], leak = leak_[i];
        const float inv_decay = 1.0f / (1.0f - u * leak);

        for (int h = 0; h < H; ++h) {
          const size_t nh_idx = static_cast<size_t>(i) * H + h;
          const size_t nh_step = static_cast<size_t>(ks) * N * H + nh_idx;
          const int w_slot = cfg_.per_region_weights ? static_cast<int>(nh_idx) : h;
          const int wg_slot = cfg_.per_region_weights ? static_cast<int>(nh_idx) : h;

          const float *wy_T = wy_T_.data() + static_cast<size_t>(w_slot) * D * dv;
          const float *wq_T = wq_T_.data() + static_cast<size_t>(w_slot) * dk * D;
          const float *wk_T = wk_T_.data() + static_cast<size_t>(w_slot) * dk * D;
          const float *wv_T = wv_T_.data() + static_cast<size_t>(w_slot) * dv * D;
          const float *Ah = a_h_.data() + static_cast<size_t>(h) * dk * dk;

          float *M = ws.M_cur.data() + nh_idx * dk * dv;
          float *dM = ws.dM_head.data() + nh_idx * dk * dv;

          const float *ov = ws.o_fix.data() + nh_step * dv;
          const float *Aq = ws.Aq_fix.data() + nh_step * dk;
          const float *er = ws.err_fix.data() + nh_step * dv;
          const float *kn = ws.k_norm_fix.data() + nh_step * dk;
          const float *ka = ws.k_act_fix.data() + nh_step * dk;
          const float *qa = ws.q_act_fix.data() + nh_step * dk;
          const float *kr = ws.k_raw_fix.data() + nh_step * dk;
          const float *qr = ws.q_raw_fix.data() + nh_step * dk;
          const float ik = cfg_.norm_kq ? (1.0f / (ws.invk_fix[nh_step] + 1e-3f)) : 1.0f;
          const float iq = cfg_.norm_kq ? (1.0f / (ws.invq_fix[nh_step] + 1e-3f)) : 1.0f;

          if (goff_wy_ != SIZE_MAX) {
            cpu_kernels::outer_acc_simd(ov, dy_acc, ws.grads.data() + goff_wy_ + static_cast<size_t>(wg_slot) * dv * D, dv, D);
          }
          float d_ov[64];
          cpu_kernels::vec_mat_simd(dy_acc, wy_T, nullptr, d_ov, D, dv);

          float dAq[64];
          for (int ki = 0; ki < dk; ++ki) {
            const float aqk = Aq[ki];
            const float *mr = M + static_cast<size_t>(ki) * dv;
            float *dr = dM + static_cast<size_t>(ki) * dv;
            float acc = 0.0f;
            TVB_OMP_SIMD_RED(acc)
            for (int vi = 0; vi < dv; ++vi) {
              acc += mr[vi] * d_ov[vi];
              dr[vi] += aqk * d_ov[vi];
            }
            dAq[ki] = acc;
          }
          float dqn[64];
          cpu_kernels::vec_mat_simd(dAq, Ah, nullptr, dqn, dk, dk);

          const float dss = ds_tr_knh ? (ds_tr_knh[nh_step] / (ws.s_fix[nh_step] + 1e-12f)) : 0.0f;
          float derr[64];
          TVB_OMP_SIMD
          for (int vi = 0; vi < dv; ++vi) derr[vi] = 0.0f;
          for (int ki = 0; ki < dk; ++ki) {
            const float uk = u * kn[ki];
            float *mr = M + static_cast<size_t>(ki) * dv;
            const float *dr = dM + static_cast<size_t>(ki) * dv;
            TVB_OMP_SIMD
            for (int vi = 0; vi < dv; ++vi) {
              const float mn = mr[vi];
              const float mo = (mn - uk * er[vi]) * inv_decay;
              const float dm_step = mn - mo;
              mr[vi] = mo;
              const float gdm = dr[vi] + dss * dm_step;
              derr[vi] += uk * gdm;
            }
          }

          float dkn[64];
          for (int ki = 0; ki < dk; ++ki) {
            const float kv = kn[ki];
            const float uk = u * kv;
            const float *mr = M + static_cast<size_t>(ki) * dv;
            float *dr = dM + static_cast<size_t>(ki) * dv;
            float acc_k = 0.0f;
            TVB_OMP_SIMD_RED(acc_k)
            for (int vi = 0; vi < dv; ++vi) {
              const float mo = mr[vi];
              const float dm_step = uk * er[vi] - u * leak * mo;
              const float gdm = dr[vi] + dss * dm_step;
              acc_k += u * gdm * er[vi];
              if (cfg_.delta_rule) acc_k -= mo * derr[vi];
              dr[vi] = dr[vi] - u * leak * gdm - (cfg_.delta_rule ? kv * derr[vi] : 0.0f);
            }
            dkn[ki] = acc_k;
          }

          float d_kr[64], d_qr[64];
          if (cfg_.norm_kq) {
            float dot_k = 0.0f, dot_q = 0.0f;
            TVB_OMP_SIMD_RED(dot_k, dot_q)
            for (int ki = 0; ki < dk; ++ki) {
              dot_k += dkn[ki] * ka[ki];
              dot_q += dqn[ki] * qa[ki];
            }
            const float ck = -dot_k * ik * ik / ws.invk_fix[nh_step];
            const float cq = -dot_q * iq * iq / ws.invq_fix[nh_step];
            for (int ki = 0; ki < dk; ++ki) {
              d_kr[ki] = cpu_kernels::apply_act_bwd(dkn[ki] * ik + ck * ka[ki], kr[ki], ka[ki], cfg_.act_kind);
              d_qr[ki] = cpu_kernels::apply_act_bwd(dqn[ki] * iq + cq * qa[ki], qr[ki], qa[ki], cfg_.act_kind);
            }
          } else {
            for (int ki = 0; ki < dk; ++ki) {
              d_kr[ki] = cpu_kernels::apply_act_bwd(dkn[ki], kr[ki], ka[ki], cfg_.act_kind);
              d_qr[ki] = cpu_kernels::apply_act_bwd(dqn[ki], qr[ki], qa[ki], cfg_.act_kind);
            }
          }

          if (goff_wq_ != SIZE_MAX) {
            cpu_kernels::outer_acc_simd(x_in, d_qr, ws.grads.data() + goff_wq_ + static_cast<size_t>(wg_slot) * D * dk, D, dk);
          }
          cpu_kernels::vec_mat_acc_simd(d_qr, wq_T, dx_in, dk, D);
          if (goff_wk_ != SIZE_MAX) {
            cpu_kernels::outer_acc_simd(x_in, d_kr, ws.grads.data() + goff_wk_ + static_cast<size_t>(wg_slot) * D * dk, D, dk);
          }
          cpu_kernels::vec_mat_acc_simd(d_kr, wk_T, dx_in, dk, D);
          if (goff_wv_ != SIZE_MAX) {
            cpu_kernels::outer_acc_simd(x_in, derr, ws.grads.data() + goff_wv_ + static_cast<size_t>(wg_slot) * D * dv, D, dv);
          }
          cpu_kernels::vec_mat_acc_simd(derr, wv_T, dx_in, dv, D);
        }

        // Backprop x_in = 3 * tanh(x_raw / 3) * lm
        float dx_raw[128];
        const float inv_3lm = (std::abs(lm) > 1e-8f) ? (1.0f / (3.0f * lm)) : 0.0f;
        TVB_OMP_SIMD
        for (int d = 0; d < D; ++d) {
          const float th = x_in[d] * inv_3lm;
          dx_raw[d] = dx_in[d] * lm * (1.0f - th * th);
        }
        float *dc_i = d_core_in + static_cast<size_t>(i) * D;
        TVB_OMP_SIMD
        for (int d = 0; d < D; ++d) dc_i[d] += dx_raw[d] * lm;

        // Distribute dx_raw across incoming delayed edges (c_ep, y_timeline)
        const int e0 = graph_.in_offsets[i], e1 = graph_.in_offsets[i + 1];
        for (int ei = e0; ei < e1; ++ei) {
          const int src = graph_.in_srcs[ei];
          const int lag = graph_.in_lags[ei];
          const float c_ij = ws.c_ep[static_cast<size_t>(i) * N + src];
          const int r_slot = ms + 1 - lag;
          const float *y_del = ws.y_timeline.data() + (static_cast<size_t>(r_slot) * N + src) * D;
          float *dy_del = dy_tl_mut + (static_cast<size_t>(r_slot) * N + src) * D;
          float dot_c = 0.0f;
          TVB_OMP_SIMD_RED(dot_c)
          for (int d = 0; d < D; ++d) {
            dot_c += dx_raw[d] * y_del[d];
            dy_del[d] += c_ij * dx_raw[d];
          }
          ws.dc_ep[static_cast<size_t>(i) * N + src] += dot_c;
        }
      }
    }
  }

  // Readout forward + saved LayerNorm states for one fixation
  void compute_readouts_fwd(const float *y_fin, float *logits_out, float *sacc_out, float *val_out,
                            bool need_lo, bool need_so, bool need_vo,
                            ThreadWorkspace &ws, bool save_bwd, int /*t_idx*/) const {
    const int D = cfg_.d_model, hm = cfg_.bilateral_mode ? 2 : 1;
    auto norm_roi = [&](int r_idx, int l_idx, float *dst, int slot) {
      cpu_kernels::layer_norm_fwd(y_fin + static_cast<size_t>(r_idx) * D, nullptr, nullptr,
                                  dst, save_bwd ? ws.ro_xn[slot].data() : nullptr,
                                  save_bwd ? &ws.ro_is[slot] : nullptr, D, 1e-5f);
      if (cfg_.bilateral_mode) {
        cpu_kernels::layer_norm_fwd(y_fin + static_cast<size_t>(l_idx) * D, nullptr, nullptr,
                                    dst + D, save_bwd ? ws.ro_xn[slot + 5].data() : nullptr,
                                    save_bwd ? &ws.ro_is[slot + 5] : nullptr, D, 1e-5f);
      }
    };

    float fef[256], pcip[256], tci[256], pfc[256], cca[256];
    float ans_in[512], pri_in[512];
    if (need_lo) {
      norm_roi(cfg_.roi_r_tci, cfg_.roi_l_tci, tci, 0);
      norm_roi(cfg_.roi_r_pfc, cfg_.roi_l_pfc, pfc, 1);
      std::copy_n(tci, hm * D, ans_in);
      std::copy_n(pfc, hm * D, ans_in + hm * D);
      cpu_kernels::vec_mat_simd(ans_in, params_.data() + off_haw_, params_.data() + off_hab_,
                                logits_out, 2 * hm * D, cfg_.n_classes);
    }
    if (need_so) {
      norm_roi(cfg_.roi_r_fef, cfg_.roi_l_fef, fef, 2);
      if (cfg_.action_mode == "grid64") {
        norm_roi(cfg_.roi_r_pcip, cfg_.roi_l_pcip, pcip, 3);
        std::copy_n(fef, hm * D, pri_in);
        std::copy_n(pcip, hm * D, pri_in + hm * D);
        cpu_kernels::vec_mat_simd(pri_in, params_.data() + off_hpw_, params_.data() + off_hpb_,
                                  sacc_out, 2 * hm * D, cfg_.periph_grid * cfg_.periph_grid);
      } else {
        float raw[2];
        cpu_kernels::vec_mat_simd(fef, params_.data() + off_hsw_, params_.data() + off_hsb_, raw, hm * D, 2);
        if (cfg_.bilateral_mode && cfg_.symmetric_motor) {
          const float *yr = y_fin + static_cast<size_t>(cfg_.roi_r_fef) * D;
          const float *yl = y_fin + static_cast<size_t>(cfg_.roi_l_fef) * D;
          double sr = 0.0, sl = 0.0;
          for (int d = 0; d < D; ++d) { sr += yr[d] * yr[d]; sl += yl[d] * yl[d]; }
          const float er = std::sqrt(static_cast<float>(sr / D) + 1e-8f);
          const float el = std::sqrt(static_cast<float>(sl / D) + 1e-8f);
          raw[0] += 0.35f * (el - er);
        }
        if (cfg_.action_mode == "delta") {
          sacc_out[0] = cfg_.saccade_max_step * std::tanh(raw[0]);
          sacc_out[1] = cfg_.saccade_max_step * std::tanh(raw[1]);
        } else {
          sacc_out[0] = std::max(-3.0f, std::min(3.0f, raw[0]));
          sacc_out[1] = std::max(-3.0f, std::min(3.0f, raw[1]));
        }
      }
    }
    if (need_vo) {
      norm_roi(cfg_.roi_r_cca, cfg_.roi_l_cca, cca, 4);
      cpu_kernels::vec_mat_simd(cca, params_.data() + off_hvw_, params_.data() + off_hvb_, val_out, hm * D, 1);
    }
  }

  // Readout backward: adds dL/dy_fin into dy_fin_out[N, D] and weight grads into ws.grads
  void readouts_bwd_acc(const float *y_fin, const float *d_lo, const float *d_so, const float *d_vo,
                        bool need_lo, bool need_so, bool need_vo,
                        ThreadWorkspace &ws, float *dy_fin_out) const {
    const int D = cfg_.d_model, hm = cfg_.bilateral_mode ? 2 : 1;
    std::fill_n(dy_fin_out, static_cast<size_t>(cfg_.n_regions) * D, 0.0f);

    auto norm_roi_bwd = [&](int r_idx, int l_idx, float *xn_buf, float &is_r, float *xn_l, float &is_l, float *out_v) {
      cpu_kernels::layer_norm_fwd(y_fin + static_cast<size_t>(r_idx) * D, nullptr, nullptr, out_v, xn_buf, &is_r, D, 1e-5f);
      if (cfg_.bilateral_mode) {
        cpu_kernels::layer_norm_fwd(y_fin + static_cast<size_t>(l_idx) * D, nullptr, nullptr, out_v + D, xn_l, &is_l, D, 1e-5f);
      }
    };
    auto bwd_roi = [&](int r_idx, int l_idx, const float *dn, const float *xn_r, float is_r, const float *xn_l, float is_l) {
      cpu_kernels::layer_norm_bwd_acc(dn, xn_r, is_r, nullptr, dy_fin_out + static_cast<size_t>(r_idx) * D, nullptr, nullptr, D);
      if (cfg_.bilateral_mode) {
        cpu_kernels::layer_norm_bwd_acc(dn + D, xn_l, is_l, nullptr, dy_fin_out + static_cast<size_t>(l_idx) * D, nullptr, nullptr, D);
      }
    };

    float xr[5][128], xl[5][128], isr[5], isl[5];
    float tci[256], pfc[256], fef[256], pcip[256], cca[256];
    float ans_in[512], pri_in[512];

    if (need_lo && d_lo) {
      norm_roi_bwd(cfg_.roi_r_tci, cfg_.roi_l_tci, xr[0], isr[0], xl[0], isl[0], tci);
      norm_roi_bwd(cfg_.roi_r_pfc, cfg_.roi_l_pfc, xr[1], isr[1], xl[1], isl[1], pfc);
      std::copy_n(tci, hm * D, ans_in);
      std::copy_n(pfc, hm * D, ans_in + hm * D);
      if (goff_haw_ != SIZE_MAX) {
        cpu_kernels::outer_acc_simd(ans_in, d_lo, ws.grads.data() + goff_haw_, 2 * hm * D, cfg_.n_classes);
      }
      if (goff_hab_ != SIZE_MAX) {
        float *g_hab = ws.grads.data() + goff_hab_;
        for (int c = 0; c < cfg_.n_classes; ++c) g_hab[c] += d_lo[c];
      }
      float d_ans[512] = {};
      const float *haw = params_.data() + off_haw_;
      for (int i = 0; i < 2 * hm * D; ++i) {
        float s = 0.0f;
        for (int c = 0; c < cfg_.n_classes; ++c) s += haw[static_cast<size_t>(i) * cfg_.n_classes + c] * d_lo[c];
        d_ans[i] = s;
      }
      bwd_roi(cfg_.roi_r_tci, cfg_.roi_l_tci, d_ans, xr[0], isr[0], xl[0], isl[0]);
      bwd_roi(cfg_.roi_r_pfc, cfg_.roi_l_pfc, d_ans + hm * D, xr[1], isr[1], xl[1], isl[1]);
    }

    if (need_so && d_so) {
      norm_roi_bwd(cfg_.roi_r_fef, cfg_.roi_l_fef, xr[2], isr[2], xl[2], isl[2], fef);
      if (cfg_.action_mode == "grid64") {
        const int GG = cfg_.periph_grid * cfg_.periph_grid;
        norm_roi_bwd(cfg_.roi_r_pcip, cfg_.roi_l_pcip, xr[3], isr[3], xl[3], isl[3], pcip);
        std::copy_n(fef, hm * D, pri_in);
        std::copy_n(pcip, hm * D, pri_in + hm * D);
        if (goff_hpw_ != SIZE_MAX) {
          cpu_kernels::outer_acc_simd(pri_in, d_so, ws.grads.data() + goff_hpw_, 2 * hm * D, GG);
        }
        if (goff_hpb_ != SIZE_MAX) {
          float *g_hpb = ws.grads.data() + goff_hpb_;
          TVB_OMP_SIMD
          for (int g = 0; g < GG; ++g) g_hpb[g] += d_so[g];
        }
        float d_pri[512] = {};
        const float *hpw = params_.data() + off_hpw_;
        for (int i = 0; i < 2 * hm * D; ++i) {
          float s = 0.0f;
          TVB_OMP_SIMD_RED(s)
          for (int g = 0; g < GG; ++g) s += hpw[static_cast<size_t>(i) * GG + g] * d_so[g];
          d_pri[i] = s;
        }
        bwd_roi(cfg_.roi_r_fef, cfg_.roi_l_fef, d_pri, xr[2], isr[2], xl[2], isl[2]);
        bwd_roi(cfg_.roi_r_pcip, cfg_.roi_l_pcip, d_pri + hm * D, xr[3], isr[3], xl[3], isl[3]);
      } else {
        float raw[2];
        cpu_kernels::vec_mat_simd(fef, params_.data() + off_hsw_, params_.data() + off_hsb_, raw, hm * D, 2);
        float er_fef = 1.0f, el_fef = 1.0f;
        if (cfg_.bilateral_mode && cfg_.symmetric_motor) {
          const float *yr = y_fin + static_cast<size_t>(cfg_.roi_r_fef) * D;
          const float *yl = y_fin + static_cast<size_t>(cfg_.roi_l_fef) * D;
          double sr = 0.0, sl = 0.0;
          for (int d = 0; d < D; ++d) { sr += yr[d] * yr[d]; sl += yl[d] * yl[d]; }
          er_fef = std::sqrt(static_cast<float>(sr / D) + 1e-8f);
          el_fef = std::sqrt(static_cast<float>(sl / D) + 1e-8f);
          raw[0] += 0.35f * (el_fef - er_fef);
        }
        float d_raw[2];
        if (cfg_.action_mode == "delta") {
          for (int k = 0; k < 2; ++k) {
            const float th = std::tanh(raw[k]);
            d_raw[k] = d_so[k] * cfg_.saccade_max_step * (1.0f - th * th);
          }
        } else {
          for (int k = 0; k < 2; ++k) d_raw[k] = (raw[k] >= -3.0f && raw[k] <= 3.0f) ? d_so[k] : 0.0f;
        }
        if (goff_hsw_ != SIZE_MAX) {
          cpu_kernels::outer_acc_simd(fef, d_raw, ws.grads.data() + goff_hsw_, hm * D, 2);
        }
        if (goff_hsb_ != SIZE_MAX) {
          float *g_hsb = ws.grads.data() + goff_hsb_;
          g_hsb[0] += d_raw[0]; g_hsb[1] += d_raw[1];
        }
        float d_fef[256] = {};
        const float *hsw = params_.data() + off_hsw_;
        for (int i = 0; i < hm * D; ++i) d_fef[i] = hsw[i * 2 + 0] * d_raw[0] + hsw[i * 2 + 1] * d_raw[1];
        bwd_roi(cfg_.roi_r_fef, cfg_.roi_l_fef, d_fef, xr[2], isr[2], xl[2], isl[2]);
        if (cfg_.bilateral_mode && cfg_.symmetric_motor) {
          const float *yr = y_fin + static_cast<size_t>(cfg_.roi_r_fef) * D;
          const float *yl = y_fin + static_cast<size_t>(cfg_.roi_l_fef) * D;
          float *dyr = dy_fin_out + static_cast<size_t>(cfg_.roi_r_fef) * D;
          float *dyl = dy_fin_out + static_cast<size_t>(cfg_.roi_l_fef) * D;
          const float sr = -0.35f * d_raw[0] / (static_cast<float>(D) * er_fef);
          const float sl = +0.35f * d_raw[0] / (static_cast<float>(D) * el_fef);
          TVB_OMP_SIMD
          for (int d = 0; d < D; ++d) {
            dyr[d] += sr * yr[d];
            dyl[d] += sl * yl[d];
          }
        }
      }
    }

    if (need_vo && d_vo) {
      norm_roi_bwd(cfg_.roi_r_cca, cfg_.roi_l_cca, xr[4], isr[4], xl[4], isl[4], cca);
      const float dv = d_vo[0];
      if (goff_hvw_ != SIZE_MAX) {
        float *g_hvw = ws.grads.data() + goff_hvw_;
        TVB_OMP_SIMD
        for (int i = 0; i < hm * D; ++i) g_hvw[i] += cca[i] * dv;
      }
      if (goff_hvb_ != SIZE_MAX) ws.grads[goff_hvb_] += dv;
      float d_cca[256] = {};
      const float *hvw = params_.data() + off_hvw_;
      TVB_OMP_SIMD
      for (int i = 0; i < hm * D; ++i) d_cca[i] = hvw[i] * dv;
      bwd_roi(cfg_.roi_r_cca, cfg_.roi_l_cca, d_cca, xr[4], isr[4], xl[4], isl[4]);
    }
  }

  void connectome_bwd_acc(ThreadWorkspace &ws, const float *eps_nn,
                          float kl_scale, int B_for_kl_scale,
                          bool kl_preweighted = false) const {
    if (cfg_.freeze_conn) return;
    const int NN = cfg_.n_regions * cfg_.n_regions;
    const float *mu = params_.data() + off_cmu_;
    const float *clv = params_.data() + off_clv_;
    float *g_mu = (goff_cmu_ != SIZE_MAX) ? (ws.grads.data() + goff_cmu_) : nullptr;
    float *g_lv = (goff_clv_ != SIZE_MAX) ? (ws.grads.data() + goff_clv_) : nullptr;
    if (!g_mu || !g_lv) return;
    const float kl_w = (kl_preweighted ? kl_scale : (kl_scale * cfg_.kl_beta)) /
                       static_cast<float>(std::max(1, B_for_kl_scale));

    for (int idx = 0; idx < NN; ++idx) {
      const float act = graph_.active_mask[idx];
      if (act <= 0.0f) continue;
      const float lv_raw = clv[idx];
      const float lv = std::max(-12.0f, std::min(2.0f, lv_raw));
      const float st = std::exp(0.5f * lv);
      const float var = std::exp(lv);
      const float z = ws.z_conn[idx];
      const float eps = eps_nn ? eps_nn[idx] : 0.0f;

      const float dc = ws.dc_ep[idx] * cfg_.coupling_g;
      float dz = 0.0f;
      if (z >= -10.0f && z <= 4.0f) {
        dz += dc * graph_.c_anat_masked[idx] * std::exp(z);
      }
      if (z >= -12.0f && z <= 2.0f) {
        dz += dc * graph_.m_new[idx] * std::exp(z);
      }
      g_mu[idx] += dz + kl_w * act * (mu[idx] - graph_.mu0[idx]) * graph_.inv_var0[idx];
      if (lv_raw >= -12.0f && lv_raw <= 2.0f) {
        g_lv[idx] += dz * 0.5f * st * eps + kl_w * act * 0.5f * (var * graph_.inv_var0[idx] - 1.0f);
      }
    }
  }

  void finalize_grads_and_opt(bool apply_opt, float lr, int adam_step,
                              std::map<std::string, std::vector<float>> *out_grads) {
    const size_t G = layout_.total_grad_floats;
    const int nt = static_cast<int>(thread_ws_.size());
    std::fill(grad_total_.begin(), grad_total_.end(), 0.0f);
    for (int t = 0; t < nt; ++t) {
      if (thread_ws_[t].grads.size() < G) continue;
      const float *tg = thread_ws_[t].grads.data();
      TVB_OMP_SIMD
      for (size_t i = 0; i < G; ++i) grad_total_[i] += tg[i];
    }

    if (out_grads) {
      for (const auto &s : layout_.slots) {
        if (!s.trainable) {
          (*out_grads)[s.name] = std::vector<float>(s.nelem, 0.0f);
        } else {
          std::vector<float> g(s.nelem);
          std::copy_n(grad_total_.data() + s.grad_offset, s.nelem, g.data());
          (*out_grads)[s.name] = std::move(g);
        }
      }
    }

    if (apply_opt) {
      double sq = 0.0;
      for (size_t sidx : layout_.trainable_slot_indices) {
        if (slot_frozen_[sidx] != 0) continue;
        const auto &s = layout_.slots[sidx];
        const float *gp = grad_total_.data() + s.grad_offset;
        double lsq = 0.0;
        TVB_OMP_SIMD_RED(lsq)
        for (size_t i = 0; i < s.nelem; ++i) lsq += static_cast<double>(gp[i]) * gp[i];
        sq += lsq;
      }
      const float norm = static_cast<float>(std::sqrt(sq));
      const float gscale = (cfg_.grad_clip > 0.0f && norm > cfg_.grad_clip) ? (cfg_.grad_clip / (norm + 1e-6f)) : 1.0f;

      const float b1 = 0.9f, b2 = 0.999f, eps_a = 1e-8f;
      const float inv_bc1 = 1.0f / (1.0f - std::pow(b1, static_cast<float>(adam_step)));
      const float inv_bc2 = 1.0f / (1.0f - std::pow(b2, static_cast<float>(adam_step)));

      for (size_t sidx : layout_.trainable_slot_indices) {
        if (slot_frozen_[sidx] != 0) continue;
        const auto &s = layout_.slots[sidx];
        float *p = params_.data() + s.offset;
        float *m = m_adam_.data() + s.grad_offset;
        float *v = v_adam_.data() + s.grad_offset;
        const float *g = grad_total_.data() + s.grad_offset;
        TVB_OMP_SIMD
        for (size_t i = 0; i < s.nelem; ++i) {
          const float gi = g[i] * gscale;
          const float mi = b1 * m[i] + (1.0f - b1) * gi;
          const float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
          m[i] = mi;
          v[i] = vi;
          const float mh = mi * inv_bc1;
          const float vh = vi * inv_bc2;
          p[i] -= lr * mh / (std::sqrt(vh) + eps_a);
        }
      }
      sync_transposed_weights();
    }
  }

  void run_passive_step_impl(
      const float *images, int B, const int32_t *task_ids, const int32_t *labels,
      const float *scanpaths, int n_fix, const float *eps_conn, float kl_scale,
      bool apply_opt, float lr, int adam_step, float *out_aux5,
      std::map<std::string, std::vector<float>> *out_grads,
      const float *cort_noise_tbnd = nullptr) {
    const int n_sacc = n_fix - 1;
    const int F = n_fix + (cfg_.transient_precue ? 1 : 0);
    const int pc_off = cfg_.transient_precue ? 1 : 0;
    const int P = cfg_.patch_size, G = cfg_.periph_grid, GG = G * G;
    const int N = cfg_.n_regions, H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, D = cfg_.d_model;
    const int K = cfg_.steps_per_token, max_lag = graph_.max_lag;
    const size_t patch_elems = static_cast<size_t>(P) * P * 3;
    const float inv_p = 1.0f / static_cast<float>(patch_elems);
    const float end_boost = (cfg_.n_classes > 2) ? 2.35f : 1.85f;
    const float mid_boost = (cfg_.n_classes > 2) ? 0.15f : 0.45f;

    // Precompute batch photoreceptor gates & denominator inv_pw_sum (fast, <0.5ms)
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
    const float kl_val = compute_kl_only();

    for (auto &ws : thread_ws_) {
      ws.ensure(cfg_, max_lag, F, /*need_bwd=*/true, layout_.total_grad_floats);
      std::fill(ws.grads.begin(), ws.grads.end(), 0.0f);
    }
    std::vector<double> cls_acc(n_threads_, 0.0), reg_acc(n_threads_, 0.0);
    std::vector<int> c0_acc(n_threads_, 0), cT_acc(n_threads_, 0);

    // Parallel L3-cache-resident per-episode forward + immediate backward
    parallel_for_episodes(0, B, n_threads_, /*deterministic_static=*/(out_grads != nullptr), [&](int b, int tid) {
      ThreadWorkspace &ws = get_ws(tid);
      ws.ensure(cfg_, max_lag, F, /*need_bwd=*/true, layout_.total_grad_floats);
      const float *ec = eps_conn ? (eps_conn + static_cast<size_t>(b) * N * N) : nullptr;
      sample_connectome_one(ec, ws);

      std::fill(ws.M_cur.begin(), ws.M_cur.end(), 0.0f);
      std::fill(ws.y_timeline.begin(), ws.y_timeline.end(), 0.0f);
      std::fill(ws.dy_timeline.begin(), ws.dy_timeline.end(), 0.0f);
      std::fill(ws.dM_head.begin(), ws.dM_head.end(), 0.0f);
      std::fill(ws.dc_ep.begin(), ws.dc_ep.end(), 0.0f);
      std::fill(ws.vis_prev.begin(), ws.vis_prev.end(), 0.0f);

      const float *img_b = images + static_cast<size_t>(b) * cfg_.image_size * cfg_.image_size * 3;
      const int tid_b = task_ids[b];
      const int lbl_b = labels[b];
      const float cue_search = cfg_.transient_precue ? 0.0f : 1.0f;

      std::vector<float> logits_ep(static_cast<size_t>(n_fix) * cfg_.n_classes, 0.0f);
      std::vector<float> vis_hist_ep(static_cast<size_t>(n_fix) * GG, 0.0f);

      for (int f = 0; f < F; ++f) {
        if (f > 0) {
          const size_t m_sz = static_cast<size_t>(N) * H * dk * dv;
          std::copy_n(ws.M_cur.data(), m_sz, ws.M_ckpts.data() + static_cast<size_t>(f - 1) * m_sz);
        }
        const int search_t = f - pc_off;
        if (cfg_.transient_precue && f == 0) {
          std::fill(ws.vis_now.begin(), ws.vis_now.end(), 0.0f);
          compute_sensory_drive_one(ws, nullptr, 0.0f, 0.0f, tid_b, 1.0f, /*blank_img=*/true, false, 0);
        } else {
          const float px = scanpaths[(static_cast<size_t>(b) * n_fix + search_t) * 2 + 0];
          const float py = scanpaths[(static_cast<size_t>(b) * n_fix + search_t) * 2 + 1];
          detail::update_visited_foot_one(G, cfg_.image_size, px, py,
                                          search_t == 0 ? nullptr : ws.vis_prev.data(),
                                          ws.vis_now.data());
          std::copy_n(ws.vis_now.data(), GG, ws.vis_prev.data());
          std::copy_n(ws.vis_now.data(), GG, vis_hist_ep.data() + static_cast<size_t>(search_t) * GG);
          compute_sensory_drive_one(ws, img_b, px, py, tid_b, cue_search, /*blank_img=*/false, false, f);
        }

        const int t0_ms = max_lag - 1 + f * K;
        for (int ks = 0; ks < K; ++ks) {
          const int g_step = f * K + ks;
          const float *n_nd = cort_noise_tbnd
                                  ? (cort_noise_tbnd + (static_cast<size_t>(g_step) * B + b) * N * D)
                                  : nullptr;
          cortical_microstep_fwd(ws, t0_ms + ks, /*full_timeline_mode=*/true, ks, n_nd, nullptr);
        }
        if (search_t >= 0) {
          const float *y_fin = ws.y_timeline.data() + static_cast<size_t>(t0_ms + K) * N * D;
          float s_tmp[64], v_tmp = 0.0f;
          compute_readouts_fwd(y_fin, logits_ep.data() + static_cast<size_t>(search_t) * cfg_.n_classes,
                               s_tmp, &v_tmp, true, false, false, ws, false, 0);
        }
      }

      // Compute episode CE loss & d_logits_ep analytically
      std::vector<float> d_logits_ep(logits_ep.size(), 0.0f);
      double cls_ep = 0.0, reg_ep = 0.0;
      for (int t = 0; t < n_fix; ++t) {
        const float *lp = logits_ep.data() + static_cast<size_t>(t) * cfg_.n_classes;
        float *dlp = d_logits_ep.data() + static_cast<size_t>(t) * cfg_.n_classes;
        float mx = lp[0];
        int argmax_l = 0;
        for (int c = 1; c < cfg_.n_classes; ++c) {
          if (lp[c] > mx) { mx = lp[c]; argmax_l = c; }
        }
        if (t == 0 && argmax_l == lbl_b) ++c0_acc[tid];
        if (t == n_fix - 1 && argmax_l == lbl_b) ++cT_acc[tid];

        float probs[32];
        double se = 0.0;
        for (int c = 0; c < cfg_.n_classes; ++c) { probs[c] = std::exp(lp[c] - mx); se += probs[c]; }
        const float inv_se = 1.0f / static_cast<float>(se + 1e-12);
        for (int c = 0; c < cfg_.n_classes; ++c) probs[c] *= inv_se;

        if (t == 0) {
          for (int c = 0; c < cfg_.n_classes; ++c) {
            reg_ep += breg0_coeff * lp[c] * lp[c];
            dlp[c] += 2.0f * breg0_coeff * lp[c];
          }
        } else {
          const int s = t - 1;
          const float w = post_w[static_cast<size_t>(b) * n_sacc + s];
          const float bm = blind_m[static_cast<size_t>(b) * n_sacc + s];
          const float ce = std::log(static_cast<float>(se) + 1e-12f) + mx - lp[lbl_b];
          cls_ep += static_cast<double>(w) * inv_pw_sum * ce;
          for (int c = 0; c < cfg_.n_classes; ++c) {
            reg_ep += bregp_coeff * bm * lp[c] * lp[c];
            dlp[c] += w * inv_pw_sum * (probs[c] - (c == lbl_b ? 1.0f : 0.0f)) + 2.0f * bregp_coeff * bm * lp[c];
          }
        }
      }
      cls_acc[tid] += cls_ep;
      reg_acc[tid] += reg_ep;

      // Reverse fixations f = F-1..0
      std::vector<float> dy_ro(static_cast<size_t>(N) * D, 0.0f);
      for (int f = F - 1; f >= 0; --f) {
        const int search_t = f - pc_off;
        const float cue = (cfg_.transient_precue && f == 0) ? 1.0f : cue_search;
        const bool is_blank = (cfg_.transient_precue && f == 0);
        const float px = is_blank ? 0.0f : scanpaths[(static_cast<size_t>(b) * n_fix + search_t) * 2 + 0];
        const float py = is_blank ? 0.0f : scanpaths[(static_cast<size_t>(b) * n_fix + search_t) * 2 + 1];
        if (!is_blank) {
          std::copy_n(vis_hist_ep.data() + static_cast<size_t>(search_t) * GG, GG, ws.vis_now.data());
        } else {
          std::fill(ws.vis_now.begin(), ws.vis_now.end(), 0.0f);
        }

        const int t0_ms = max_lag - 1 + f * K;
        const float *y_fin = ws.y_timeline.data() + static_cast<size_t>(t0_ms + K) * N * D;
        if (search_t >= 0) {
          readouts_bwd_acc(y_fin, d_logits_ep.data() + static_cast<size_t>(search_t) * cfg_.n_classes,
                           nullptr, nullptr, true, false, false, ws, dy_ro.data());
        } else {
          std::fill(dy_ro.begin(), dy_ro.end(), 0.0f);
        }

        compute_sensory_drive_one(ws, is_blank ? nullptr : img_b, px, py, tid_b, cue, is_blank, false, f);
        cortical_segment_bwd(
            ws, f, t0_ms, K,
            cort_noise_tbnd ? (cort_noise_tbnd + static_cast<size_t>(f * K) * B * N * D) : nullptr,
            b, B, (search_t >= 0) ? dy_ro.data() : nullptr, nullptr, nullptr, nullptr, ws.tmp_core_in.data());
        sensory_bwd_acc(ws, ws.tmp_core_in.data(), tid_b, px, py, cue, is_blank, is_blank ? nullptr : img_b);
      }
      connectome_bwd_acc(ws, ec, kl_scale, B);
    });

    finalize_grads_and_opt(apply_opt, lr, adam_step, out_grads);

    double cls_tot = 0.0, reg_tot = 0.0;
    int c0 = 0, cT = 0;
    for (int t = 0; t < n_threads_; ++t) {
      cls_tot += cls_acc[t]; reg_tot += reg_acc[t];
      c0 += c0_acc[t]; cT += cT_acc[t];
    }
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
      std::map<std::string, std::vector<float>> *out_grads,
      const float *cort_noise_tbnd = nullptr) {
    const int n_fix = n_saccades + 1;
    const int F = n_fix + (cfg_.transient_precue ? 1 : 0);
    const int pc_off = cfg_.transient_precue ? 1 : 0;
    const int P = cfg_.patch_size, G = cfg_.periph_grid, GG = G * G;
    const int N = cfg_.n_regions, H = cfg_.n_heads, dk = cfg_.d_k, dv = cfg_.d_v, D = cfg_.d_model;
    const int K = cfg_.steps_per_token, max_lag = graph_.max_lag;
    const int sacc_out_dim = (cfg_.action_mode == "grid64") ? GG : 2;
    const size_t patch_elems = static_cast<size_t>(P) * P * 3;
    const float inv_p = 1.0f / static_cast<float>(patch_elems);
    const int act_id = cfg_.action_mode_id();

    const float *lstd_raw = params_.data() + off_lstd_;
    const float lstd0 = std::max(-2.2f, std::min(-0.5f, std::max(lstd_raw[0], min_log_std_val)));
    const float lstd1 = std::max(-2.2f, std::min(-0.5f, std::max(lstd_raw[1], min_log_std_val)));
    const float std0 = std::exp(lstd0), std1 = std::exp(lstd1);
    const float kl_val = compute_kl_only();

    // Pass 1 outputs stored compactly per episode [B, ...] (~100 KiB total!)
    std::vector<float> pos_all(static_cast<size_t>(B) * n_fix * 2, 0.0f);
    std::vector<float> all_logits(static_cast<size_t>(B) * n_fix * cfg_.n_classes, 0.0f);
    std::vector<float> all_sacc(static_cast<size_t>(B) * n_saccades * sacc_out_dim, 0.0f);
    std::vector<float> all_vals(static_cast<size_t>(B) * n_fix, 0.0f);
    std::vector<float> actions_seq(static_cast<size_t>(B) * n_saccades * 2, 0.0f);
    std::vector<float> act_const_seq(static_cast<size_t>(B) * n_saccades * 2, 0.0f);
    std::vector<float> sq_sg_seq(static_cast<size_t>(B) * n_saccades * 2, 0.0f);
    std::vector<uint8_t> act_grid_choice(static_cast<size_t>(B) * n_saccades, 0);
    std::vector<float> visited_flat_seq(static_cast<size_t>(B) * n_saccades * GG, 0.0f);
    std::vector<float> rewards_bt(static_cast<size_t>(B) * n_saccades, 0.0f);
    std::vector<float> vals_pre_bt(static_cast<size_t>(B) * n_saccades, 0.0f);
    std::vector<float> bootstrap_b(B, 0.0f);
    std::vector<float> post_w(static_cast<size_t>(B) * n_saccades, 0.0f);
    std::vector<float> blind_m(static_cast<size_t>(B) * n_saccades, 0.0f);

    const float end_boost = (cfg_.n_classes > 2) ? 2.35f : 1.85f;
    const float mid_boost = (cfg_.n_classes > 2) ? 0.15f : 0.45f;

    std::vector<double> rew_acc(n_threads_, 0.0), seen_acc(n_threads_, 0.0);
    std::vector<int> c0_acc(n_threads_, 0), cT_acc(n_threads_, 0);

    // Pass 1: Parallel L2-resident rollout (1 rolling M_cur + 1 ring buffer per thread)
    parallel_for_episodes(0, B, n_threads_, /*deterministic_static=*/(out_grads != nullptr), [&](int b, int tid) {
      ThreadWorkspace &ws = get_ws(tid);
      ws.ensure(cfg_, max_lag, F, /*need_bwd=*/false, layout_.total_grad_floats);
      const float *ec = eps_conn ? (eps_conn + static_cast<size_t>(b) * N * N) : nullptr;
      sample_connectome_one(ec, ws);

      std::fill(ws.M_cur.begin(), ws.M_cur.end(), 0.0f);
      std::fill(ws.y_hist_ring.begin(), ws.y_hist_ring.end(), 0.0f);
      std::fill(ws.vis_prev.begin(), ws.vis_prev.end(), 0.0f);
      int ring_pos = 0;

      const float *img_b = images + static_cast<size_t>(b) * cfg_.image_size * cfg_.image_size * 3;
      const int tid_b = task_ids[b];
      const int lbl_b = labels[b];
      const float cue_search = cfg_.transient_precue ? 0.0f : 1.0f;

      if (cfg_.transient_precue) {
        std::fill(ws.vis_now.begin(), ws.vis_now.end(), 0.0f);
        compute_sensory_drive_one(ws, nullptr, 0.0f, 0.0f, tid_b, 1.0f, /*blank_img=*/true, false, 0);
        for (int ks = 0; ks < K; ++ks) {
          const float *n_nd = cort_noise_tbnd
                                  ? (cort_noise_tbnd + (static_cast<size_t>(ks) * B + b) * N * D)
                                  : nullptr;
          cortical_microstep_fwd(ws, ring_pos, false, ks, n_nd, nullptr);
          ring_pos = (ring_pos + 1) % max_lag;
        }
      }

      float px = 0.0f, py = 0.0f;
      std::vector<float> probs_true_t(n_fix, 0.0f);
      std::vector<float> patch_energies(n_fix, 0.0f);
      float vis16_prev[256] = {}, vis16_now[256] = {};
      const bool use_dorsal_ior = (act_id == 0 && cfg_.ior_suppression > 0.0f);

      for (int t = 0; t < n_fix; ++t) {
        pos_all[(static_cast<size_t>(b) * n_fix + t) * 2 + 0] = px;
        pos_all[(static_cast<size_t>(b) * n_fix + t) * 2 + 1] = py;
        detail::update_visited_foot_one(G, cfg_.image_size, px, py,
                                        t == 0 ? nullptr : ws.vis_prev.data(), ws.vis_now.data());
        std::copy_n(ws.vis_now.data(), GG, ws.vis_prev.data());
        if (t < n_saccades) {
          std::copy_n(ws.vis_now.data(), GG, visited_flat_seq.data() + (static_cast<size_t>(b) * n_saccades + t) * GG);
        }

        compute_sensory_drive_one(ws, img_b, px, py, tid_b, cue_search, false, false, pc_off + t);
        // Compute patch energy from ws.patch directly
        double pe_sum = 0.0;
        for (size_t k = 0; k < patch_elems; ++k) pe_sum += ws.patch[k];
        patch_energies[t] = static_cast<float>(pe_sum) * inv_p;
        if (t > 0 && cfg_.foveate_reward != 0.0f) {
          // center fovea [6..min(18, P)) used only when foveate_reward != 0
          const int y0 = std::min(6, P), y1 = std::min(18, P);
          const int x0 = std::min(6, P), x1 = std::min(18, P);
          double cf_s = 0.0;
          int cn = 0;
          for (int ry = y0; ry < y1; ++ry) {
            for (int rx = x0; rx < x1; ++rx) {
              const size_t po = (static_cast<size_t>(ry) * P + rx) * 3;
              cf_s += ws.patch[po] + ws.patch[po + 1] + ws.patch[po + 2];
              cn += 3;
            }
          }
          rewards_bt[static_cast<size_t>(b) * n_saccades + (t - 1)] =
              std::max(0.0f, std::min(1.0f, static_cast<float>(cf_s / std::max(1, cn)) * 8.0f));
        }

        for (int ks = 0; ks < K; ++ks) {
          const int g_step = (pc_off + t) * K + ks;
          const float *n_nd = cort_noise_tbnd
                                  ? (cort_noise_tbnd + (static_cast<size_t>(g_step) * B + b) * N * D)
                                  : nullptr;
          cortical_microstep_fwd(ws, ring_pos, false, ks, n_nd, nullptr);
          ring_pos = (ring_pos + 1) % max_lag;
        }
        const int last_slot = (ring_pos - 1 + max_lag) % max_lag;
        const float *y_fin = ws.y_hist_ring.data() + static_cast<size_t>(last_slot) * N * D;

        float *lo_dst = all_logits.data() + (static_cast<size_t>(b) * n_fix + t) * cfg_.n_classes;
        float *vo_dst = all_vals.data() + static_cast<size_t>(b) * n_fix + t;
        float so_tmp[256] = {};
        const bool need_act = (t < n_saccades);
        compute_readouts_fwd(y_fin, lo_dst, so_tmp, vo_dst, true, need_act, true, ws, false, t);
        if (need_act) {
          std::copy_n(so_tmp, sacc_out_dim, all_sacc.data() + (static_cast<size_t>(b) * n_saccades + t) * sacc_out_dim);
        }

        float mx = lo_dst[0];
        int argmax_l = 0;
        for (int c = 1; c < cfg_.n_classes; ++c) {
          if (lo_dst[c] > mx) { mx = lo_dst[c]; argmax_l = c; }
        }
        double se = 0.0;
        for (int c = 0; c < cfg_.n_classes; ++c) se += std::exp(lo_dst[c] - mx);
        probs_true_t[t] = static_cast<float>(std::exp(lo_dst[lbl_b] - mx) / se);
        if (t == 0 && argmax_l == lbl_b) ++c0_acc[tid];
        if (t == n_saccades && argmax_l == lbl_b) ++cT_acc[tid];

        if (need_act) {
          const size_t tb = static_cast<size_t>(b) * n_saccades + t;
          if (act_id == 0) {
            if (use_dorsal_ior) {
              float nx = px, ny = py;
              vsearch_host::compute_dorsal_ior_step_one(
                  cfg_.image_size, cfg_.image_size, img_b, px, py,
                  so_tmp[0], so_tmp[1], cfg_.ior_suppression, deterministic,
                  eps_actions[tb * 2 + 0], eps_actions[tb * 2 + 1],
                  (t == 0) ? nullptr : vis16_prev, vis16_now, nx, ny);
              std::copy_n(vis16_now, 256, vis16_prev);
              nx = std::max(-0.75f, std::min(0.75f, nx));
              ny = std::max(-0.75f, std::min(0.75f, ny));
              const float ax = nx - px, ay = ny - py;
              actions_seq[tb * 2 + 0] = ax; actions_seq[tb * 2 + 1] = ay;
              act_const_seq[tb * 2 + 0] = ax; act_const_seq[tb * 2 + 1] = ay;
              px = nx; py = ny;
            } else {
              const float ax = deterministic ? so_tmp[0] : (so_tmp[0] + std0 * eps_actions[tb * 2 + 0]);
              const float ay = deterministic ? so_tmp[1] : (so_tmp[1] + std1 * eps_actions[tb * 2 + 1]);
              actions_seq[tb * 2 + 0] = ax; actions_seq[tb * 2 + 1] = ay;
              act_const_seq[tb * 2 + 0] = ax; act_const_seq[tb * 2 + 1] = ay;
              px = std::max(-0.75f, std::min(0.75f, px + ax));
              py = std::max(-0.75f, std::min(0.75f, py + ay));
            }
          } else if (act_id == 1) {
            const float ux = deterministic ? so_tmp[0] : (so_tmp[0] + std0 * eps_actions[tb * 2 + 0]);
            const float uy = deterministic ? so_tmp[1] : (so_tmp[1] + std1 * eps_actions[tb * 2 + 1]);
            const float sx = std::tanh(ux), sy = std::tanh(uy);
            const float nx = 0.70f * sx, ny = 0.70f * sy;
            act_const_seq[tb * 2 + 0] = ux; act_const_seq[tb * 2 + 1] = uy;
            sq_sg_seq[tb * 2 + 0] = sx; sq_sg_seq[tb * 2 + 1] = sy;
            actions_seq[tb * 2 + 0] = nx - px; actions_seq[tb * 2 + 1] = ny - py;
            px = nx; py = ny;
          } else {
            float max_e = -1e30f;
            int best_i = 0;
            float eff[256];
            for (int g = 0; g < GG; ++g) {
              eff[g] = so_tmp[g] - 5.0f * ws.vis_now[g];
              if (eff[g] > max_e) { max_e = eff[g]; best_i = g; }
            }
            int choice = best_i;
            if (!deterministic) {
              double se_g = 0.0;
              for (int g = 0; g < GG; ++g) se_g += std::exp(eff[g] - max_e);
              const double target = std::min(0.999999, std::max(1e-7, static_cast<double>(eps_actions[tb]))) * se_g;
              double cum = 0.0;
              choice = GG - 1;
              for (int g = 0; g < GG; ++g) {
                cum += std::exp(eff[g] - max_e);
                if (cum >= target) { choice = g; break; }
              }
            }
            act_grid_choice[tb] = static_cast<uint8_t>(choice);
            const float nx = grid_xy_[choice * 2 + 0], ny = grid_xy_[choice * 2 + 1];
            actions_seq[tb * 2 + 0] = nx - px; actions_seq[tb * 2 + 1] = ny - py;
            px = nx; py = ny;
          }
        }
      }

      // Compute episode rewards & masks
      bootstrap_b[b] = all_vals[static_cast<size_t>(b) * n_fix + n_saccades];
      const float f_corr = [&]() {
        const float *lp = all_logits.data() + (static_cast<size_t>(b) * n_fix + n_saccades) * cfg_.n_classes;
        int best = 0;
        for (int c = 1; c < cfg_.n_classes; ++c) if (lp[c] > lp[best]) best = c;
        return best == lbl_b ? 1.0f : 0.0f;
      }();

      float es_acc = 0.0f;
      for (int t = 0; t < n_saccades; ++t) {
        const size_t tb = static_cast<size_t>(b) * n_saccades + t;
        vals_pre_bt[tb] = all_vals[static_cast<size_t>(b) * n_fix + t];
        if (patch_energies[t + 1] > 0.01f) es_acc = 1.0f;
        post_w[tb] = (t == n_saccades - 1) ? (0.15f + end_boost * es_acc) : (0.05f + mid_boost * es_acc);
        blind_m[tb] = 1.0f - es_acc;

        const float cf = (cfg_.foveate_reward != 0.0f) ? rewards_bt[tb] : 0.0f;
        float min_prev = 10.0f;
        if (cfg_.foveate_reward != 0.0f) {
          const float pnx = pos_all[(static_cast<size_t>(b) * n_fix + t + 1) * 2 + 0];
          const float pny = pos_all[(static_cast<size_t>(b) * n_fix + t + 1) * 2 + 1];
          for (int pk = 0; pk <= t; ++pk) {
            const float pkx = pos_all[(static_cast<size_t>(b) * n_fix + pk) * 2 + 0];
            const float pky = pos_all[(static_cast<size_t>(b) * n_fix + pk) * 2 + 1];
            min_prev = std::min(min_prev, std::max(std::abs(pnx - pkx), std::abs(pny - pky)));
          }
        }
        const float novel = (min_prev > 0.16f) ? 1.0f : 0.0f;
        const float info_g = probs_true_t[t + 1] - probs_true_t[t];
        const float ax = actions_seq[tb * 2 + 0], ay = actions_seq[tb * 2 + 1];
        float r = cfg_.info_reward * info_g + cfg_.foveate_reward * (cf * novel) - cfg_.step_cost * (ax * ax + ay * ay);
        if (t == n_saccades - 1) {
          r += cfg_.term_reward * ((2.0f * probs_true_t[n_saccades] - 1.0f) + 0.35f * (2.0f * f_corr - 1.0f) * es_acc);
          seen_acc[tid] += es_acc;
        }
        rewards_bt[tb] = r;
        rew_acc[tid] += r;
      }
    });

    // Compute GAE & readout differentials analytically across batch
    const int BT = B * n_saccades;
    std::vector<float> norm_adv_bt(BT), v_targets_bt(BT);
    detail::calculate_gae_cpp(rewards_bt.data(), vals_pre_bt.data(), bootstrap_b.data(),
                              B, n_saccades, cfg_.gamma, cfg_.gae_lam,
                              norm_adv_bt.data(), v_targets_bt.data());

    double pw_sum = 0.0;
    for (float v : post_w) pw_sum += v;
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
    const bool active_l0 = (lstd_raw[0] >= min_log_std_val) && ((lstd_raw[0] >= -2.2f && lstd_raw[0] <= -0.5f));
    const bool active_l1 = (lstd_raw[1] >= min_log_std_val) && ((lstd_raw[1] >= -2.2f && lstd_raw[1] <= -0.5f));
    const float st0 = std::exp(lstd_cl0), st1 = std::exp(lstd_cl1);

    for (int b = 0; b < B; ++b) {
      const int lbl_b = labels[b];
      for (int t = 0; t < n_fix; ++t) {
        const size_t bf = static_cast<size_t>(b) * n_fix + t;
        const float *lp = all_logits.data() + bf * cfg_.n_classes;
        float *dlp = d_logits_all.data() + bf * cfg_.n_classes;
        float mx = lp[0];
        for (int c = 1; c < cfg_.n_classes; ++c) mx = std::max(mx, lp[c]);
        float probs[32];
        double se = 0.0;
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
          const float ce = std::log(static_cast<float>(se) + 1e-12f) + mx - lp[lbl_b];
          cls_tot += static_cast<double>(w) * inv_pw_sum * ce;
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
            const float *so = all_sacc.data() + bt * GG;
            const float *vis = visited_flat_seq.data() + bt * GG;
            float *dso = d_sacc_all.data() + bt * GG;
            float eff[256], p_pi[256];
            float mx_e = -1e30f;
            for (int g = 0; g < GG; ++g) {
              eff[g] = so[g] - 5.0f * vis[g];
              if (eff[g] > mx_e) mx_e = eff[g];
            }
            double se_g = 0.0;
            for (int g = 0; g < GG; ++g) { p_pi[g] = std::exp(eff[g] - mx_e); se_g += p_pi[g]; }
            const float inv_sg = 1.0f / static_cast<float>(se_g + 1e-12);
            const float lse_g = mx_e + std::log(static_cast<float>(se_g) + 1e-12f);
            const int ch = act_grid_choice[bt];
            const float logp_ch = eff[ch] - lse_g;
            pol_tot += -inv_bt * adv * logp_ch;

            double H_g = 0.0;
            for (int g = 0; g < GG; ++g) {
              p_pi[g] *= inv_sg;
              const float lp_g = eff[g] - lse_g;
              H_g += -p_pi[g] * lp_g;
            }
            ent_tot += inv_bt * H_g;

            for (int g = 0; g < GG; ++g) {
              const float d_pol = -cfg_.pol_coef * inv_bt * adv * ((g == ch ? 1.0f : 0.0f) - p_pi[g]);
              const float lp_g = eff[g] - lse_g;
              // d(-sum p log p)/deff_g = -p_pi[g] * (lp_g + H_g)
              const float d_ent = -cfg_.ent_coef * inv_bt * (-p_pi[g] * (lp_g + static_cast<float>(H_g)));
              dso[g] = d_pol + d_ent;
            }
          } else {
            const float *mu = all_sacc.data() + bt * 2;
            const float *ac = act_const_seq.data() + bt * 2;
            float *dso = d_sacc_all.data() + bt * 2;
            const float z0 = (ac[0] - mu[0]) / st0;
            const float z1 = (ac[1] - mu[1]) / st1;
            const float lp = -0.5f * ((z0 * z0 + 2.0f * lstd_cl0 + pi2_log) + (z1 * z1 + 2.0f * lstd_cl1 + pi2_log));
            pol_tot += -inv_bt * adv * lp;
            if (act_id == 1) {
              const float sx = sq_sg_seq[bt * 2 + 0], sy = sq_sg_seq[bt * 2 + 1];
              pol_tot += inv_bt * adv * (std::log(1.0f - sx * sx + 1e-5f) + std::log(1.0f - sy * sy + 1e-5f));
            }
            // d(-inv_bt * adv * lp) / dmu = -inv_bt * adv * (z / st)
            dso[0] = cfg_.pol_coef * (-inv_bt * adv * (z0 / st0));
            dso[1] = cfg_.pol_coef * (-inv_bt * adv * (z1 / st1));
            // d(-inv_bt * adv * lp) / dlstd_cl = -inv_bt * adv * (z^2 - 1), and d(-ent_coef * sum_dims H) / dlstd_cl = -ent_coef
            if (active_l0) {
              g_lstd_total[0] += cfg_.pol_coef * (-inv_bt * adv * (z0 * z0 - 1.0f)) - cfg_.ent_coef * (1.0f / static_cast<float>(BT)) * 0.0f;
            }
            if (active_l1) {
              g_lstd_total[1] += cfg_.pol_coef * (-inv_bt * adv * (z1 * z1 - 1.0f));
            }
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

    for (auto &ws : thread_ws_) {
      ws.ensure(cfg_, max_lag, F, /*need_bwd=*/true, layout_.total_grad_floats);
      std::fill(ws.grads.begin(), ws.grads.end(), 0.0f);
    }
    if (goff_lstd_ != SIZE_MAX && !thread_ws_.empty()) {
      thread_ws_[0].grads[goff_lstd_ + 0] += g_lstd_total[0];
      thread_ws_[0].grads[goff_lstd_ + 1] += g_lstd_total[1];
    }

    // Pass 2: Parallel L3-cache-resident per-episode checkpointed forward + immediate backward
    parallel_for_episodes(0, B, n_threads_, /*deterministic_static=*/(out_grads != nullptr), [&](int b, int tid) {
      ThreadWorkspace &ws = get_ws(tid);
      ws.ensure(cfg_, max_lag, F, /*need_bwd=*/true, layout_.total_grad_floats);
      const float *ec = eps_conn ? (eps_conn + static_cast<size_t>(b) * N * N) : nullptr;
      sample_connectome_one(ec, ws);

      std::fill(ws.M_cur.begin(), ws.M_cur.end(), 0.0f);
      std::fill(ws.y_timeline.begin(), ws.y_timeline.end(), 0.0f);
      std::fill(ws.dy_timeline.begin(), ws.dy_timeline.end(), 0.0f);
      std::fill(ws.dM_head.begin(), ws.dM_head.end(), 0.0f);
      std::fill(ws.dc_ep.begin(), ws.dc_ep.end(), 0.0f);
      std::fill(ws.vis_prev.begin(), ws.vis_prev.end(), 0.0f);

      const float *img_b = images + static_cast<size_t>(b) * cfg_.image_size * cfg_.image_size * 3;
      const int tid_b = task_ids[b];
      const float cue_search = cfg_.transient_precue ? 0.0f : 1.0f;
      std::vector<float> vis_hist_ep(static_cast<size_t>(n_fix) * GG, 0.0f);

      // Re-run light cortical forward saving fixation M_ckpt & full y_timeline for fixed scanpath pos_all[b]
      for (int f = 0; f < F; ++f) {
        if (f > 0) {
          const size_t m_sz = static_cast<size_t>(N) * H * dk * dv;
          std::copy_n(ws.M_cur.data(), m_sz, ws.M_ckpts.data() + static_cast<size_t>(f - 1) * m_sz);
        }
        const int search_t = f - pc_off;
        if (cfg_.transient_precue && f == 0) {
          std::fill(ws.vis_now.begin(), ws.vis_now.end(), 0.0f);
          compute_sensory_drive_one(ws, nullptr, 0.0f, 0.0f, tid_b, 1.0f, true, false, 0);
        } else {
          const float px = pos_all[(static_cast<size_t>(b) * n_fix + search_t) * 2 + 0];
          const float py = pos_all[(static_cast<size_t>(b) * n_fix + search_t) * 2 + 1];
          detail::update_visited_foot_one(G, cfg_.image_size, px, py,
                                          search_t == 0 ? nullptr : ws.vis_prev.data(),
                                          ws.vis_now.data());
          std::copy_n(ws.vis_now.data(), GG, ws.vis_prev.data());
          std::copy_n(ws.vis_now.data(), GG, vis_hist_ep.data() + static_cast<size_t>(search_t) * GG);
          compute_sensory_drive_one(ws, img_b, px, py, tid_b, cue_search, false, false, f);
        }
        const int t0_ms = max_lag - 1 + f * K;
        for (int ks = 0; ks < K; ++ks) {
          const int g_step = f * K + ks;
          const float *n_nd = cort_noise_tbnd
                                  ? (cort_noise_tbnd + (static_cast<size_t>(g_step) * B + b) * N * D)
                                  : nullptr;
          cortical_microstep_fwd(ws, t0_ms + ks, true, ks, n_nd, nullptr);
        }
      }

      // Reverse fixations f = F-1..0
      std::vector<float> dy_ro(static_cast<size_t>(N) * D, 0.0f);
      for (int f = F - 1; f >= 0; --f) {
        const int search_t = f - pc_off;
        const bool is_blank = (cfg_.transient_precue && f == 0);
        const float cue = is_blank ? 1.0f : cue_search;
        const float px = is_blank ? 0.0f : pos_all[(static_cast<size_t>(b) * n_fix + search_t) * 2 + 0];
        const float py = is_blank ? 0.0f : pos_all[(static_cast<size_t>(b) * n_fix + search_t) * 2 + 1];
        if (!is_blank) {
          std::copy_n(vis_hist_ep.data() + static_cast<size_t>(search_t) * GG, GG, ws.vis_now.data());
        } else {
          std::fill(ws.vis_now.begin(), ws.vis_now.end(), 0.0f);
        }

        const int t0_ms = max_lag - 1 + f * K;
        const float *y_fin = ws.y_timeline.data() + static_cast<size_t>(t0_ms + K) * N * D;
        if (search_t >= 0) {
          const bool need_act = (search_t < n_saccades);
          const size_t bf = static_cast<size_t>(b) * n_fix + search_t;
          const size_t bt = static_cast<size_t>(b) * n_saccades + search_t;
          readouts_bwd_acc(y_fin, d_logits_all.data() + bf * cfg_.n_classes,
                           need_act ? (d_sacc_all.data() + bt * sacc_out_dim) : nullptr,
                           &d_vals_all[bf], true, need_act, true, ws, dy_ro.data());
        } else {
          std::fill(dy_ro.begin(), dy_ro.end(), 0.0f);
        }

        compute_sensory_drive_one(ws, is_blank ? nullptr : img_b, px, py, tid_b, cue, is_blank, false, f);
        cortical_segment_bwd(
            ws, f, t0_ms, K,
            cort_noise_tbnd ? (cort_noise_tbnd + static_cast<size_t>(f * K) * B * N * D) : nullptr,
            b, B, (search_t >= 0) ? dy_ro.data() : nullptr, nullptr, nullptr, nullptr, ws.tmp_core_in.data());
        sensory_bwd_acc(ws, ws.tmp_core_in.data(), tid_b, px, py, cue, is_blank, is_blank ? nullptr : img_b);
      }
      connectome_bwd_acc(ws, ec, kl_scale, B);
    });

    finalize_grads_and_opt(apply_opt, lr, adam_step, out_grads);

    double rew_tot = 0.0, seen_tot = 0.0;
    int c0 = 0, cT = 0;
    for (int t = 0; t < n_threads_; ++t) {
      rew_tot += rew_acc[t]; seen_tot += seen_acc[t];
      c0 += c0_acc[t]; cT += cT_acc[t];
    }
    const float ro_loss = static_cast<float>(cls_tot + cfg_.pol_coef * pol_tot + cfg_.val_coef * val_tot - cfg_.ent_coef * ent_tot);
    out_aux9[0] = ro_loss + kl_scale * cfg_.kl_beta * kl_val;
    out_aux9[1] = static_cast<float>(cls_tot);
    out_aux9[2] = static_cast<float>(pol_tot);
    out_aux9[3] = static_cast<float>(val_tot);
    out_aux9[4] = kl_val;
    out_aux9[5] = static_cast<float>(c0) / std::max(1, B);
    out_aux9[6] = static_cast<float>(cT) / std::max(1, B);
    out_aux9[7] = static_cast<float>(seen_tot) / std::max(1, B);
    out_aux9[8] = static_cast<float>(rew_tot) / std::max(1, B);
  }

  VisualSearchConfig cfg_;
  int n_threads_ = 1;
  std::string family_, dev_name_;
  ParamLayout layout_;
  detail::PrecomputedGraph graph_;
  std::vector<float> lam_, leak_, fxg_, fyg_, grid_xy_;
  AlignedVec<float> a_h_, a_h_T_;
  AlignedVec<float> params_, m_adam_, v_adam_, grad_total_;
  AlignedVec<float> wq_T_, wk_T_, wv_T_, wy_T_;
  AlignedVec<float> fc1_w_T_, fc2_w_T_, fo_w_T_, pc_w_T_, po_w_T_, cf_w_T_, cp_w_T_;
  mutable std::vector<ThreadWorkspace> thread_ws_;
  std::vector<float> lesion_mask_;
  std::vector<uint8_t> slot_frozen_;
  AlignedVec<float> grad_accum_, last_bwd_grads_;

  struct CachedSegments {
    bool valid = false;
    int n_img = 0, B = 0, F = 0, max_K = 0, T_tot = 0;
    std::vector<float> images_nb, seg_pos_fb2, seg_vis_fbg, seg_cue_scale_f;
    std::vector<float> eps_conn_bnn, cort_noise_tbnd;
    std::vector<int32_t> seg_img_idx, seg_task_ids_fb, seg_K_f;
    std::vector<int> k_offs;
  } cached_segs_;

  size_t off_wq_ = 0, off_wk_ = 0, off_wv_ = 0, off_wy_ = 0, off_lng_ = 0, off_lnb_ = 0;
  size_t off_cmu_ = 0, off_clv_ = 0;
  size_t off_fc1w_ = 0, off_fc1b_ = 0, off_fc2w_ = 0, off_fc2b_ = 0, off_fow_ = 0, off_fob_ = 0, off_flng_ = 0, off_flnb_ = 0;
  size_t off_pcw_ = 0, off_pcb_ = 0, off_pow_ = 0, off_pob_ = 0, off_plng_ = 0, off_plnb_ = 0;
  size_t off_pew_ = 0, off_peb_ = 0, off_te_ = 0;
  size_t off_haw_ = 0, off_hab_ = 0, off_hsw_ = 0, off_hsb_ = 0, off_lstd_ = 0, off_hvw_ = 0, off_hvb_ = 0;
  size_t off_cfw_ = 0, off_cfb_ = 0, off_cpw_ = 0, off_cpb_ = 0, off_hpw_ = 0, off_hpb_ = 0;

  size_t goff_wq_ = SIZE_MAX, goff_wk_ = SIZE_MAX, goff_wv_ = SIZE_MAX, goff_wy_ = SIZE_MAX;
  size_t goff_cmu_ = SIZE_MAX, goff_clv_ = SIZE_MAX;
  size_t goff_fc1w_ = SIZE_MAX, goff_fc1b_ = SIZE_MAX, goff_fc2w_ = SIZE_MAX, goff_fc2b_ = SIZE_MAX;
  size_t goff_fow_ = SIZE_MAX, goff_fob_ = SIZE_MAX, goff_flng_ = SIZE_MAX, goff_flnb_ = SIZE_MAX;
  size_t goff_pcw_ = SIZE_MAX, goff_pcb_ = SIZE_MAX, goff_pow_ = SIZE_MAX, goff_pob_ = SIZE_MAX;
  size_t goff_plng_ = SIZE_MAX, goff_plnb_ = SIZE_MAX;
  size_t goff_pew_ = SIZE_MAX, goff_peb_ = SIZE_MAX, goff_te_ = SIZE_MAX;
  size_t goff_haw_ = SIZE_MAX, goff_hab_ = SIZE_MAX, goff_hsw_ = SIZE_MAX, goff_hsb_ = SIZE_MAX;
  size_t goff_lstd_ = SIZE_MAX, goff_hvw_ = SIZE_MAX, goff_hvb_ = SIZE_MAX;
  size_t goff_cfw_ = SIZE_MAX, goff_cfb_ = SIZE_MAX, goff_cpw_ = SIZE_MAX, goff_cpb_ = SIZE_MAX;
  size_t goff_hpw_ = SIZE_MAX, goff_hpb_ = SIZE_MAX;
};

// Standalone CT-MHSA scan benchmark (CPU OpenMP SIMD, chunked M checkpoints)
inline void benchmark_scan_cpu_omp(
    int K, int B, int N, int H, int dk, int dv,
    int act_kind, bool delta_rule, bool norm_kq,
    const float *k_in, const float *q_in, const float *v_in,
    const float *A_hdk, const float *lam_n, const float *leak_n,
    const float *M0, const float *do_all, const float *ds_all,
    float *o_out, float *s_out, float *M_last,
    float *dk_in, float *dq_in, float *dv_in, float *dM0,
    double *out_fwd_ms, double *out_bwd_ms,
    int warmup, int iters, int n_threads) {
  if (K < 1 || B < 1 || N < 1 || H < 1 || dk < 1 || dk > 64 || dv < 1 || dv > 64 ||
      act_kind < 0 || act_kind > 3 || warmup < 0 || iters < 0) {
    throw std::invalid_argument(
        "benchmark_scan_cpu_omp: invalid dimensions/parameters (require K,B,N,H >= 1, 1 <= dk,dv <= 64, 0 <= act_kind <= 3, warmup,iters >= 0)");
  }
  if (!k_in || !q_in || !v_in || !A_hdk || !lam_n || !leak_n || !M0 || !do_all ||
      !o_out || !s_out || !M_last || !dk_in || !dq_in || !dv_in || !dM0 ||
      !out_fwd_ms || !out_bwd_ms) {
    throw std::invalid_argument("benchmark_scan_cpu_omp: null pointer argument");
  }
  const int total_bnh = B * N * H;
  const int mat_sz = dk * dv;
  const int nt = resolve_num_threads(n_threads);

  AlignedVec<float> A_T(static_cast<size_t>(H) * dk * dk);
  cpu_kernels::transpose_batched(A_hdk, A_T.data(), H, dk, dk);

  // Convert M0[bnh, dv, dk] -> M0_kv[bnh, dk, dv]
  AlignedVec<float> M0_kv(static_cast<size_t>(total_bnh) * mat_sz);
  for (int i = 0; i < total_bnh; ++i) {
    cpu_kernels::transpose_2d(M0 + static_cast<size_t>(i) * mat_sz, M0_kv.data() + static_cast<size_t>(i) * mat_sz, dv, dk);
  }

  AlignedVec<float> M_all(static_cast<size_t>(K + 1) * total_bnh * mat_sz);
  AlignedVec<float> k_norm_sv(static_cast<size_t>(K) * total_bnh * dk);
  AlignedVec<float> k_act_sv(static_cast<size_t>(K) * total_bnh * dk);
  AlignedVec<float> q_act_sv(static_cast<size_t>(K) * total_bnh * dk);
  AlignedVec<float> err_sv(static_cast<size_t>(K) * total_bnh * dv);
  AlignedVec<float> nk_sv(static_cast<size_t>(K) * total_bnh);
  AlignedVec<float> nq_sv(static_cast<size_t>(K) * total_bnh);

  auto run_once = [&](double &fms, double &bms) {
    const auto t0 = std::chrono::steady_clock::now();
    parallel_for_static(0, total_bnh, nt, [&](int bnh, int /*tid*/) {
      const int h = bnh % H, n = (bnh / H) % N;
      const float u = lam_n[n], leak = leak_n[n];
      const float *AhT = A_T.data() + static_cast<size_t>(h) * dk * dk;
      AlignedVec<float> M(mat_sz), ka(dk), qa(dk), kn(dk), qn(dk), Aq(dk), pred(dv), ov(dv), err(dv);
      std::copy_n(M0_kv.data() + static_cast<size_t>(bnh) * mat_sz, mat_sz, M.data());

      for (int t = 0; t < K; ++t) {
        const size_t sb = static_cast<size_t>(t) * total_bnh + bnh;
        if ((t & 7) == 0) {
          std::copy_n(M.data(), mat_sz, M_all.data() + (static_cast<size_t>(t / 8) * total_bnh + bnh) * mat_sz);
        }
        const float *kt = k_in + sb * dk, *qt = q_in + sb * dk, *vt = v_in + sb * dv;
        float ksq = 0.0f, qsq = 0.0f;
        for (int ki = 0; ki < dk; ++ki) {
          ka[ki] = cpu_kernels::apply_act(kt[ki], act_kind);
          qa[ki] = cpu_kernels::apply_act(qt[ki], act_kind);
          ksq += ka[ki] * ka[ki]; qsq += qa[ki] * qa[ki];
        }
        const float nk = std::sqrt(ksq + 1e-12f), nq = std::sqrt(qsq + 1e-12f);
        nk_sv[sb] = nk; nq_sv[sb] = nq;
        const float ik = norm_kq ? (1.0f / (nk + 1e-3f)) : 1.0f;
        const float iq = norm_kq ? (1.0f / (nq + 1e-3f)) : 1.0f;
        TVB_OMP_SIMD
        for (int ki = 0; ki < dk; ++ki) { kn[ki] = ka[ki] * ik; qn[ki] = qa[ki] * iq; }
        std::copy_n(kn.data(), dk, k_norm_sv.data() + sb * dk);
        std::copy_n(ka.data(), dk, k_act_sv.data() + sb * dk);
        std::copy_n(qa.data(), dk, q_act_sv.data() + sb * dk);
        cpu_kernels::vec_mat_simd(qn.data(), AhT, nullptr, Aq.data(), dk, dk);

        if (delta_rule) {
          TVB_OMP_SIMD
          for (int vi = 0; vi < dv; ++vi) pred[vi] = 0.0f;
          for (int ki = 0; ki < dk; ++ki) {
            const float kv = kn[ki];
            const float *mr = M.data() + static_cast<size_t>(ki) * dv;
            TVB_OMP_SIMD
            for (int vi = 0; vi < dv; ++vi) pred[vi] += kv * mr[vi];
          }
          TVB_OMP_SIMD
          for (int vi = 0; vi < dv; ++vi) err[vi] = vt[vi] - pred[vi];
        } else {
          std::copy_n(vt, dv, err.data());
        }
        std::copy_n(err.data(), dv, err_sv.data() + sb * dv);

        TVB_OMP_SIMD
        for (int vi = 0; vi < dv; ++vi) ov[vi] = 0.0f;
        float dmsq = 0.0f;
        for (int ki = 0; ki < dk; ++ki) {
          const float uk = u * kn[ki], aqk = Aq[ki];
          float *mr = M.data() + static_cast<size_t>(ki) * dv;
          TVB_OMP_SIMD_RED(dmsq)
          for (int vi = 0; vi < dv; ++vi) {
            const float m_old = mr[vi];
            const float dm = uk * err[vi] - u * leak * m_old;
            const float m_new = m_old + dm;
            mr[vi] = m_new; dmsq += dm * dm; ov[vi] += aqk * m_new;
          }
        }
        std::copy_n(ov.data(), dv, o_out + sb * dv);
        s_out[sb] = std::sqrt(dmsq + 1e-12f);
        if ((t + 1) % 8 == 0 || t == K - 1) {
          std::copy_n(M.data(), mat_sz, M_all.data() + (static_cast<size_t>(t / 8 + 1) * total_bnh + bnh) * mat_sz);
        }
      }
      cpu_kernels::transpose_2d(M.data(), M_last + static_cast<size_t>(bnh) * mat_sz, dk, dv);
    });
    const auto t1 = std::chrono::steady_clock::now();

    const int n_ck = (K + 7) / 8;
    parallel_for_static(0, total_bnh, nt, [&](int bnh, int /*tid*/) {
      const int h = bnh % H, n = (bnh / H) % N;
      const float u = lam_n[n], leak = leak_n[n], inv_decay = 1.0f / (1.0f - u * leak);
      const float *Ah = A_hdk + static_cast<size_t>(h) * dk * dk;
      const float *AhT = A_T.data() + static_cast<size_t>(h) * dk * dk;
      AlignedVec<float> M(mat_sz), dM(mat_sz, 0.0f), qn(dk), Aq(dk), dAq(dk), dqn(dk), derr(dv), dkn(dk);

      for (int c = n_ck - 1; c >= 0; --c) {
        const int ts0 = c * 8, ts1 = std::min(K, ts0 + 8);
        std::copy_n(M_all.data() + (static_cast<size_t>(c + 1) * total_bnh + bnh) * mat_sz, mat_sz, M.data());
        for (int t = ts1 - 1; t >= ts0; --t) {
          const size_t sb = static_cast<size_t>(t) * total_bnh + bnh;
          const float ik = norm_kq ? (1.0f / (nk_sv[sb] + 1e-3f)) : 1.0f;
          const float iq = norm_kq ? (1.0f / (nq_sv[sb] + 1e-3f)) : 1.0f;
          const float *kn = k_norm_sv.data() + sb * dk, *ka = k_act_sv.data() + sb * dk;
          const float *qa = q_act_sv.data() + sb * dk, *er = err_sv.data() + sb * dv;
          const float *dov = do_all + sb * dv;
          TVB_OMP_SIMD
          for (int ki = 0; ki < dk; ++ki) qn[ki] = qa[ki] * iq;
          cpu_kernels::vec_mat_simd(qn.data(), AhT, nullptr, Aq.data(), dk, dk);

          for (int ki = 0; ki < dk; ++ki) {
            const float aqk = Aq[ki];
            const float *mr = M.data() + static_cast<size_t>(ki) * dv;
            float *dr = dM.data() + static_cast<size_t>(ki) * dv;
            float acc = 0.0f;
            TVB_OMP_SIMD_RED(acc)
            for (int vi = 0; vi < dv; ++vi) { acc += mr[vi] * dov[vi]; dr[vi] += aqk * dov[vi]; }
            dAq[ki] = acc;
          }
          cpu_kernels::vec_mat_simd(dAq.data(), Ah, nullptr, dqn.data(), dk, dk);

          const float dss = ds_all ? (ds_all[sb] / (s_out[sb] + 1e-12f)) : 0.0f;
          TVB_OMP_SIMD
          for (int vi = 0; vi < dv; ++vi) derr[vi] = 0.0f;
          for (int ki = 0; ki < dk; ++ki) {
            const float uk = u * kn[ki];
            float *mr = M.data() + static_cast<size_t>(ki) * dv;
            const float *dr = dM.data() + static_cast<size_t>(ki) * dv;
            TVB_OMP_SIMD
            for (int vi = 0; vi < dv; ++vi) {
              const float mn = mr[vi], mo = (mn - uk * er[vi]) * inv_decay, dms = mn - mo;
              mr[vi] = mo; derr[vi] += uk * (dr[vi] + dss * dms);
            }
          }
          std::copy_n(derr.data(), dv, dv_in + sb * dv);
          for (int ki = 0; ki < dk; ++ki) {
            const float kv = kn[ki];
            const float *mr = M.data() + static_cast<size_t>(ki) * dv;
            float *dr = dM.data() + static_cast<size_t>(ki) * dv;
            float acck = 0.0f;
            TVB_OMP_SIMD_RED(acck)
            for (int vi = 0; vi < dv; ++vi) {
              const float dm_step = u * (er[vi] * kv - leak * mr[vi]);
              const float gdm = dr[vi] + dss * dm_step;
              acck += u * gdm * er[vi];
              if (delta_rule) acck -= mr[vi] * derr[vi];
              dr[vi] -= u * leak * gdm + (delta_rule ? kv * derr[vi] : 0.0f);
            }
            dkn[ki] = acck;
          }
          float dotk = 0.0f, dotq = 0.0f;
          TVB_OMP_SIMD_RED(dotk, dotq)
          for (int ki = 0; ki < dk; ++ki) { dotk += dkn[ki] * ka[ki]; dotq += dqn[ki] * qa[ki]; }
          const float ck = norm_kq ? (-dotk * ik * ik / nk_sv[sb]) : 0.0f;
          const float cq = norm_kq ? (-dotq * iq * iq / nq_sv[sb]) : 0.0f;
          for (int ki = 0; ki < dk; ++ki) {
            dk_in[sb * dk + ki] = cpu_kernels::apply_act_bwd(dkn[ki] * ik + ck * ka[ki], k_in[sb * dk + ki], ka[ki], act_kind);
            dq_in[sb * dk + ki] = cpu_kernels::apply_act_bwd(dqn[ki] * iq + cq * qa[ki], q_in[sb * dk + ki], qa[ki], act_kind);
          }
        }
      }
      cpu_kernels::transpose_2d(dM.data(), dM0 + static_cast<size_t>(bnh) * mat_sz, dk, dv);
    });
    const auto t2 = std::chrono::steady_clock::now();
    fms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    bms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  };

  double dummy1, dummy2;
  const int eff_warmup = (warmup == 0 && iters == 0) ? 1 : warmup;
  for (int i = 0; i < eff_warmup; ++i) run_once(dummy1, dummy2);
  double sf = 0.0, sb = 0.0;
  for (int i = 0; i < iters; ++i) {
    double f, b;
    run_once(f, b);
    sf += f; sb += b;
  }
  *out_fwd_ms = (iters > 0) ? (sf / iters) : 0.0;
  *out_bwd_ms = (iters > 0) ? (sb / iters) : 0.0;
}

// Standalone IR ops verification on CPU OpenMP + SIMD (`verify_ir_ops("cpu-openmp")`)
inline IrOpsVerifyResult verify_ir_ops_cpu_omp(int n_threads = 0) {
  const int nt = resolve_num_threads(n_threads);
  const int M = 8, D = 64, K = 48, N = 32;
  std::mt19937 rng(2026);
  std::normal_distribution<float> n01(0.0f, 0.75f);

  AlignedVec<float> a(M * D), b(M * D), g(D), bt(D), ln_out(M * D);
  AlignedVec<float> mat_x(M * K), mat_w(K * N), mat_out(M * N);
  for (float &v : a) v = n01(rng);
  for (float &v : b) v = n01(rng);
  for (float &v : g) v = 1.0f + 0.1f * n01(rng);
  for (float &v : bt) v = 0.1f * n01(rng);
  for (float &v : mat_x) v = n01(rng);
  for (float &v : mat_w) v = n01(rng);

  AlignedVec<float> add_out(M * D), mul_out(M * D), tanh_out(M * D), silu_out(M * D);
  parallel_for_static(0, M, nt, [&](int r, int /*tid*/) {
    const float *ar = a.data() + static_cast<size_t>(r) * D;
    const float *br = b.data() + static_cast<size_t>(r) * D;
    float *ao = add_out.data() + static_cast<size_t>(r) * D;
    float *mo = mul_out.data() + static_cast<size_t>(r) * D;
    float *to = tanh_out.data() + static_cast<size_t>(r) * D;
    float *so = silu_out.data() + static_cast<size_t>(r) * D;
    TVB_OMP_SIMD
    for (int d = 0; d < D; ++d) {
      ao[d] = ar[d] + br[d];
      mo[d] = ar[d] * br[d];
      to[d] = std::tanh(ar[d]);
      so[d] = ar[d] / (1.0f + std::exp(-ar[d]));
    }
    cpu_kernels::layer_norm_fwd(ar, g.data(), bt.data(), ln_out.data() + static_cast<size_t>(r) * D,
                                nullptr, nullptr, D, 1e-5f);
    cpu_kernels::vec_mat_simd(mat_x.data() + static_cast<size_t>(r) * K, mat_w.data(), nullptr,
                              mat_out.data() + static_cast<size_t>(r) * N, K, N);
  });

  IrOpsVerifyResult res;
  res.dev_name = detect_cpu_brand();
  for (int i = 0; i < M * D; ++i) {
    res.max_add_err = std::max(res.max_add_err, std::abs(add_out[i] - static_cast<float>(double(a[i]) + double(b[i]))));
    res.max_mul_err = std::max(res.max_mul_err, std::abs(mul_out[i] - static_cast<float>(double(a[i]) * double(b[i]))));
    res.max_tanh_err = std::max(res.max_tanh_err, std::abs(tanh_out[i] - static_cast<float>(std::tanh(double(a[i])))));
    res.max_silu_err = std::max(res.max_silu_err, std::abs(silu_out[i] - static_cast<float>(double(a[i]) / (1.0 + std::exp(-double(a[i]))))));
  }
  for (int r = 0; r < M; ++r) {
    const float *ar = a.data() + static_cast<size_t>(r) * D;
    double mean = 0.0;
    for (int d = 0; d < D; ++d) mean += ar[d];
    mean /= D;
    double var = 0.0;
    for (int d = 0; d < D; ++d) {
      double df = ar[d] - mean;
      var += df * df;
    }
    double inv_s = 1.0 / std::sqrt(var / D + 1e-5);
    for (int d = 0; d < D; ++d) {
      double ref = ((ar[d] - mean) * inv_s) * g[d] + bt[d];
      res.max_ln_err = std::max(res.max_ln_err, std::abs(ln_out[static_cast<size_t>(r) * D + d] - static_cast<float>(ref)));
    }
  }
  for (int r = 0; r < M; ++r) {
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) {
        acc += static_cast<double>(mat_x[static_cast<size_t>(r) * K + k]) * mat_w[static_cast<size_t>(k) * N + n];
      }
      res.max_matmul_err = std::max(res.max_matmul_err, std::abs(mat_out[static_cast<size_t>(r) * N + n] - static_cast<float>(acc)));
    }
  }
  return res;
}

}  // namespace tvb::trn
