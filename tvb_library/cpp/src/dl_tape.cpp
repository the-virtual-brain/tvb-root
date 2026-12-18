// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under the
// terms of the GNU General Public License as published by the Free Software Foundation,
// either version 3 of the License, or (at your option) any later version.
// This program is distributed in the hope that it will be useful, but WITHOUT ANY
// WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
// PARTICULAR PURPOSE.  See the GNU General Public License for more details.
// You should have received a copy of the GNU General Public License along with this
// program.  If not, see <http://www.gnu.org/licenses/>.
//
// CITATION:
// When using The Virtual Brain for scientific publications, please cite it as explained here:
// https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

#if defined(_MSC_VER)
#pragma fp_contract(off)
#else
#pragma STDC FP_CONTRACT OFF
#endif

/// @file dl_tape.cpp
/// @brief Implementation of the 20-op DL tape graph recorder (`DlGraph`),
///        reverse-mode VJP emission, `DlTape` expansion, and CPU executor
///        (`run_dl_tape_cpu`) with CBLAS/Accelerate dispatch via `tvb_linalg.hpp`.

#include "tvb/ml/dl_tape.hpp"
#include "tvb/core/tvb_linalg.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tvb::ml::dl {

namespace {

/// Double-precision pi constant used by polar grid generation.
constexpr double kPi = 3.14159265358979323846;
/// Scalar constant `sqrt(2 / pi)` for the tanh-based GELU approximation.
constexpr float kGeluC = 0.79788456080286535588f;  // sqrt(2 / pi)

/// @brief Compute total element count for a tensor shape with overflow checking.
/// @param shape Dimension sizes (empty shape represents a 1-element scalar).
/// @return Product of all dimensions in @p shape.
/// @throws std::invalid_argument If any dimension is negative.
/// @throws std::overflow_error If the product overflows `size_t`.
inline size_t prod_shape(const std::vector<int64_t> &shape) {
  if (shape.empty()) return 1u;
  size_t p = 1u;
  for (int64_t s : shape) {
    if (s < 0) {
      throw std::invalid_argument("DlTensor: negative shape dimension");
    }
    const size_t su = static_cast<size_t>(s);
    // Pre-multiply overflow check before accumulating dimension product.
    if (su != 0u && p > std::numeric_limits<size_t>::max() / su) {
      throw std::overflow_error("DlTensor: shape size overflow");
    }
    p *= su;
  }
  return p;
}

/// @brief Narrow a `uint64_t` count or offset to `uint32_t`, throwing on overflow.
/// @param n Unsigned 64-bit value to narrow.
/// @param ctx Context label included in the exception message.
/// @return Narrowed `uint32_t` value.
/// @throws std::overflow_error If @p n exceeds `UINT32_MAX`.
inline uint32_t checked_u32(uint64_t n, const char *ctx) {
  if (n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    throw std::overflow_error(std::string("DlGraph: uint32 overflow in ") +
                              ctx);
  }
  return static_cast<uint32_t>(n);
}

/// @brief Validate a strictly positive `int64_t` dimension and narrow to `uint32_t`.
/// @param dim Signed dimension value (must be `> 0`).
/// @param ctx Context label included in the exception message.
/// @return Narrowed `uint32_t` dimension.
/// @throws std::invalid_argument If `dim <= 0`.
/// @throws std::overflow_error If `dim > UINT32_MAX`.
inline uint32_t checked_pos_u32(int64_t dim, const char *ctx) {
  if (dim <= 0) {
    throw std::invalid_argument(
        std::string("DlGraph: positive dimension required in ") + ctx);
  }
  return checked_u32(static_cast<uint64_t>(dim), ctx);
}

/// @brief Validate a non-negative `int64_t` dimension and narrow to `uint32_t`.
/// @param dim Signed dimension value (must be `>= 0`).
/// @param ctx Context label included in the exception message.
/// @return Narrowed `uint32_t` dimension.
/// @throws std::invalid_argument If `dim < 0`.
/// @throws std::overflow_error If `dim > UINT32_MAX`.
inline uint32_t checked_nonneg_u32(int64_t dim, const char *ctx) {
  if (dim < 0) {
    throw std::invalid_argument(
        std::string("DlGraph: non-negative dimension required in ") + ctx);
  }
  return checked_u32(static_cast<uint64_t>(dim), ctx);
}

/// @brief Compute padded 8x8 tile work-item count for GPU `PID_GEMM` dispatch.
/// @param batch Number of batched matrix multiplications.
/// @param M Output row count.
/// @param N Output column count.
/// @return Total padded dispatch thread count (`batch * ceil(M/8) * ceil(N/8) * 64`).
/// @throws std::overflow_error If the padded count exceeds `uint32_t`.
inline uint32_t gemm_total_words(uint32_t batch, uint32_t M, uint32_t N) {
  // Align M and N to 8x8 GPU workgroup tiles (64 threads per tile).
  const uint64_t tm = (static_cast<uint64_t>(M) + 7ull) / 8ull;
  const uint64_t tn = (static_cast<uint64_t>(N) + 7ull) / 8ull;
  return checked_u32(static_cast<uint64_t>(batch) * tm * tn * 64ull,
                     "gemm_total_words");
}

/// @brief Round a float-encoded index to integer and verify it lies in `[0, limit)`.
/// @param raw Raw float32 index stored in the arena.
/// @param limit Exclusive upper bound on the valid index range.
/// @param idx_out Output pointer receiving the validated index on success.
/// @return `true` if @p raw is finite and rounds into `[0, limit)`, `false` otherwise.
inline bool try_round_index(float raw, uint64_t limit,
                            size_t *idx_out) noexcept {
  if (!std::isfinite(raw)) return false;
  const double r = std::nearbyint(static_cast<double>(raw));
  // Negated >= comparison also rejects NaN; upper check enforces [0, limit).
  if (!(r >= 0.0) || r >= static_cast<double>(limit)) return false;
  *idx_out = static_cast<size_t>(r);
  return true;
}

/// @brief Verify that `[off, off + len)` lies within `[0, cap)` without overflow.
/// @param off Starting element offset.
/// @param len Span length in elements.
/// @param cap Total buffer capacity in elements.
/// @param ctx Context label included in the exception message.
/// @throws std::out_of_range If `off > cap` or `len > cap - off`.
inline void check_range(uint64_t off, uint64_t len, size_t cap,
                        const char *ctx) {
  if (off > cap || len > cap - off) {
    throw std::out_of_range(std::string("run_dl_tape_cpu: out-of-bounds access in ") +
                            ctx);
  }
}

/// @brief Evaluate tanh-approximated GELU activation in float32.
/// @param x Input scalar.
/// @return `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.
inline float gelu_f32(float x) noexcept {
  const float u = kGeluC * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(u));
}

/// @brief Evaluate derivative of tanh-approximated GELU in float32.
/// @param x Forward input scalar.
/// @return `d/dx gelu_f32(x)`.
inline float gelu_grad_f32(float x) noexcept {
  const float x2 = x * x;
  const float u = kGeluC * (x + 0.044715f * x * x2);
  const float t = std::tanh(u);
  return 0.5f * (1.0f + t) +
         0.5f * x * (1.0f - t * t) * kGeluC * (1.0f + 3.0f * 0.044715f * x2);
}

/// @brief Numerically stable logistic sigmoid `1 / (1 + exp(-x))`.
/// @param x Input scalar.
/// @return Sigmoid value in `[0, 1]`.
inline float sigmoid_f32(float x) noexcept {
  // Split on sign so exp() always receives a non-positive argument and never overflows.
  if (x >= 0.0f) {
    const float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  const float z = std::exp(x);
  return z / (1.0f + z);
}

/// @brief Numerically stable softplus `log(1 + exp(x))` preserving `NaN`.
/// @param x Input scalar.
/// @return Softplus value.
inline float softplus_f32(float x) noexcept {
  if (std::isnan(x)) return x;
  // Factor out max(x, 0) so exp(-|x|) <= 1 avoids overflow for large positive x.
  const float m = (x > 0.0f) ? x : 0.0f;
  return m + std::log1p(std::exp(-std::fabs(x)));
}

/// @brief Smooth positive floor used by `PID_BOLD_STEP` to keep flow/volume > 0.
/// @param u Raw hemodynamic state value.
/// @return `0.5 * (u + sqrt(u^2 + 1e-6)) + 1e-3`.
inline float pos_floor_f32(float u) noexcept {
  return 0.5f * (u + std::sqrt(u * u + 1.0e-6f)) + 1.0e-3f;
}

/// @brief Derivative of @ref pos_floor_f32 with respect to @p u.
/// @param u Raw hemodynamic state value.
/// @return `0.5 * (1 + u / sqrt(u^2 + 1e-6))`.
inline float pos_floor_grad_f32(float u) noexcept {
  return 0.5f * (1.0f + u / std::sqrt(u * u + 1.0e-6f));
}

/// @brief Write or accumulate @p val into `dst[idx]` based on @p acc.
/// @param dst Destination float32 buffer base pointer.
/// @param idx Element index inside @p dst.
/// @param val Scalar value to store or add.
/// @param acc If `true`, add `+= val`; otherwise overwrite `= val`.
inline void write_or_acc(float *dst, size_t idx, float val, bool acc) noexcept {
  if (acc) {
    dst[idx] += val;
  } else {
    dst[idx] = val;
  }
}

/// @brief Map a unary operation name to its `U_*` sub-op code.
/// @param name Operation name (`"affine"`, `"tanh"`, `"relu"`, `"gelu"`, `"sigmoid"`, `"silu"`, `"exp"`, `"log"`, `"square"`, `"sqrt"`, `"softplus"`).
/// @return Corresponding `U_*` constant.
/// @throws std::invalid_argument If @p name is not a recognized unary op.
uint32_t parse_u_op(const std::string &name) {
  if (name == "affine") return U_AFFINE;
  if (name == "tanh") return U_TANH;
  if (name == "relu") return U_RELU;
  if (name == "gelu") return U_GELU;
  if (name == "sigmoid") return U_SIGMOID;
  if (name == "silu") return U_SILU;
  if (name == "exp") return U_EXP;
  if (name == "log") return U_LOG;
  if (name == "square") return U_SQUARE;
  if (name == "sqrt") return U_SQRT;
  if (name == "softplus") return U_SOFTPLUS;
  throw std::invalid_argument("Unknown unary op: " + name);
}

/// @brief Map a binary operation name to its `B_*` sub-op code.
/// @param name Operation name (`"add"`, `"sub"`, `"mul"`, `"div"`).
/// @return Corresponding `B_*` constant.
/// @throws std::invalid_argument If @p name is not a recognized binary op.
uint32_t parse_b_op(const std::string &name) {
  if (name == "add") return B_ADD;
  if (name == "sub") return B_SUB;
  if (name == "mul") return B_MUL;
  if (name == "div") return B_DIV;
  throw std::invalid_argument("Unknown binary op: " + name);
}

/// @brief Compute NumPy-style right-aligned broadcast shape of @p a and @p b.
/// @param a First tensor shape.
/// @param b Second tensor shape.
/// @return Broadcasted output shape.
/// @throws std::invalid_argument If any aligned dimension pair differs with neither equal to `1`.
std::vector<int64_t> broadcast_shapes_np(const std::vector<int64_t> &a,
                                         const std::vector<int64_t> &b) {
  const size_t nd = std::max(a.size(), b.size());
  std::vector<int64_t> out(nd, 1);
  for (size_t i = 0u; i < nd; ++i) {
    const int64_t da = (i < nd - a.size()) ? 1 : a[i - (nd - a.size())];
    const int64_t db = (i < nd - b.size()) ? 1 : b[i - (nd - b.size())];
    if (da != db && da != 1 && db != 1) {
      throw std::invalid_argument("Incompatible broadcast shapes");
    }
    out[i] = (da == 1) ? db : da;
  }
  return out;
}

/// @brief Execute `PID_UN`: elementwise unary or affine fill/accumulate kernel.
/// @param a Push-constant words `[oa, oc, n, op|ACC, bits(alpha), bits(beta)]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If source or destination slices exceed @p arena.
/// @throws std::invalid_argument If `(a[3] & 0xFF)` is not a valid `U_*` sub-op.
void exec_pid_un(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t oa = a[0];
  const uint32_t oc = a[1];
  const uint32_t n = a[2];
  const uint32_t op_flags = a[3];
  const float alpha = bits_f(a[4]);
  const float beta = bits_f(a[5]);
  const bool acc = (op_flags & ACC) != 0u;
  const uint32_t op = op_flags & 0xFFu;
  if (n == 0u) return;

  check_range(oc, n, arena.size(), "PID_UN dst");
  // Fast constant fill/add path when alpha == 0: source slice oa is not read.
  if (op == U_AFFINE && alpha == 0.0f) {
    float *dst = arena.data() + oc;
    if (acc) {
      #pragma omp simd
      for (uint32_t i = 0u; i < n; ++i) dst[i] += beta;
    } else {
      #pragma omp simd
      for (uint32_t i = 0u; i < n; ++i) dst[i] = beta;
    }
    return;
  }

  check_range(oa, n, arena.size(), "PID_UN src");
  const float *src = arena.data() + oa;
  float *dst = arena.data() + oc;
  switch (op) {
    case U_AFFINE:
      if (acc) {
        #pragma omp simd
        for (uint32_t i = 0u; i < n; ++i) dst[i] += alpha * src[i] + beta;
      } else {
        #pragma omp simd
        for (uint32_t i = 0u; i < n; ++i) dst[i] = alpha * src[i] + beta;
      }
      break;
    case U_TANH:
      for (uint32_t i = 0u; i < n; ++i)
        write_or_acc(dst, i, std::tanh(src[i]), acc);
      break;
    case U_RELU:
      for (uint32_t i = 0u; i < n; ++i) {
        const float v = src[i];
        const float r = std::isnan(v) ? v : (v > 0.0f ? v : 0.0f);
        write_or_acc(dst, i, r, acc);
      }
      break;
    case U_GELU:
      for (uint32_t i = 0u; i < n; ++i)
        write_or_acc(dst, i, gelu_f32(src[i]), acc);
      break;
    case U_SIGMOID:
      for (uint32_t i = 0u; i < n; ++i)
        write_or_acc(dst, i, sigmoid_f32(src[i]), acc);
      break;
    case U_SILU:
      for (uint32_t i = 0u; i < n; ++i) {
        const float v = src[i];
        write_or_acc(dst, i, v * sigmoid_f32(v), acc);
      }
      break;
    case U_EXP:
      for (uint32_t i = 0u; i < n; ++i)
        write_or_acc(dst, i, std::exp(src[i]), acc);
      break;
    case U_LOG:
      for (uint32_t i = 0u; i < n; ++i)
        write_or_acc(dst, i, std::log(src[i]), acc);
      break;
    case U_SQUARE:
      if (acc) {
        #pragma omp simd
        for (uint32_t i = 0u; i < n; ++i) dst[i] += src[i] * src[i];
      } else {
        #pragma omp simd
        for (uint32_t i = 0u; i < n; ++i) dst[i] = src[i] * src[i];
      }
      break;
    case U_SQRT:
      for (uint32_t i = 0u; i < n; ++i)
        write_or_acc(dst, i, std::sqrt(src[i]), acc);
      break;
    case U_SOFTPLUS:
      for (uint32_t i = 0u; i < n; ++i)
        write_or_acc(dst, i, softplus_f32(src[i]), acc);
      break;
    default:
      throw std::invalid_argument("Unknown UN sub-op");
  }
}

/// @brief Execute `PID_BIN`: elementwise binary op or activation VJP with trailing-suffix broadcast.
/// @param a Push-constant words `[oa, ob, oc, n, op|ACC, nb, bits(alpha), na]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If any operand or output slice exceeds @p arena.
/// @throws std::invalid_argument If `(a[4] & 0xFF)` is not a valid `B_*` sub-op.
void exec_pid_bin(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t oa = a[0];
  const uint32_t ob = a[1];
  const uint32_t oc = a[2];
  const uint32_t n = a[3];
  const uint32_t op_flags = a[4];
  const uint32_t nb = (a[5] == 0u) ? n : a[5];
  const float alpha = bits_f(a[6]);
  const uint32_t na = (a[7] == 0u) ? n : a[7];
  const bool acc = (op_flags & ACC) != 0u;
  const uint32_t op = op_flags & 0xFFu;
  if (n == 0u) return;

  check_range(oa, na, arena.size(), "PID_BIN a");
  check_range(ob, nb, arena.size(), "PID_BIN b");
  check_range(oc, n, arena.size(), "PID_BIN c");

  std::vector<float> tmp_a;
  std::vector<float> tmp_b;
  const float *pa = arena.data() + oa;
  const float *pb = arena.data() + ob;
  const uint64_t oa_end = static_cast<uint64_t>(oa) + na;
  const uint64_t ob_end = static_cast<uint64_t>(ob) + nb;
  const uint64_t oc_end = static_cast<uint64_t>(oc) + n;
  // Snapshot aliased inputs when writing to oc could clobber unread broadcast elements.
  if (oa_end > oc && oc_end > oa && (oa != oc || na != n)) {
    tmp_a.assign(pa, pa + na);
    pa = tmp_a.data();
  }
  if (ob_end > oc && oc_end > ob && (ob != oc || nb != n)) {
    tmp_b.assign(pb, pb + nb);
    pb = tmp_b.data();
  }
  float *pc = arena.data() + oc;

  for (uint32_t i = 0u; i < n; ++i) {
    // Modulo indexing implements trailing-suffix broadcast when na < n or nb < n.
    const float x = pa[(na == n) ? i : (i % na)];
    const float y = pb[(nb == n) ? i : (i % nb)];
    float r = 0.0f;
    switch (op) {
      case B_ADD:
        r = x + alpha * y;
        break;
      case B_SUB:
        r = x - alpha * y;
        break;
      case B_MUL:
        r = alpha * x * y;
        break;
      case B_DIV:
        r = alpha * x / y;
        break;
      case B_TANH_BWD:
        r = alpha * x * (1.0f - y * y);
        break;
      case B_RELU_BWD:
        r = std::isnan(y) ? y : ((y > 0.0f) ? (alpha * x) : 0.0f);
        break;
      case B_GELU_BWD:
        r = alpha * x * gelu_grad_f32(y);
        break;
      case B_SIG_BWD:
        r = alpha * x * y * (1.0f - y);
        break;
      case B_SILU_BWD: {
        const float s = sigmoid_f32(y);
        r = alpha * x * s * (1.0f + y * (1.0f - s));
        break;
      }
      case B_SOFTPLUS_BWD:
        r = alpha * x * sigmoid_f32(y);
        break;
      default:
        throw std::invalid_argument("Unknown BIN sub-op");
    }
    write_or_acc(pc, i, r, acc);
  }
}

/// @brief Execute `PID_LN`: forward LayerNorm over `[rows, cols]`, saving `(mu, rstd)` stats.
/// @param a Push-constant words `[ox, ogamma, obeta, oy, ostats, rows, cols, bits(eps)]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If input, output, stats, or affine parameter slices exceed @p arena.
void exec_pid_ln(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t ox = a[0];
  const uint32_t og = a[1];
  const uint32_t ob = a[2];
  const uint32_t oy = a[3];
  const uint32_t ostats = a[4];
  const uint32_t rows = a[5];
  const uint32_t cols = a[6];
  const float eps = (a[7] == 0u) ? LN_EPS : bits_f(a[7]);
  if (rows == 0u || cols == 0u) return;

  const uint64_t rc = static_cast<uint64_t>(rows) * cols;
  check_range(ox, rc, arena.size(), "PID_LN x");
  check_range(oy, rc, arena.size(), "PID_LN y");
  check_range(ostats, static_cast<uint64_t>(rows) * 2ull, arena.size(),
              "PID_LN stats");
  if (og != NO_BIAS) check_range(og, cols, arena.size(), "PID_LN gamma");
  if (ob != NO_BIAS) check_range(ob, cols, arena.size(), "PID_LN beta");

  const float *gamma = (og != NO_BIAS) ? (arena.data() + og) : nullptr;
  const float *beta = (ob != NO_BIAS) ? (arena.data() + ob) : nullptr;
  const float inv_c = 1.0f / static_cast<float>(cols);

  for (uint32_t r = 0u; r < rows; ++r) {
    const float *xr = arena.data() + ox + static_cast<size_t>(r) * cols;
    float *yr = arena.data() + oy + static_cast<size_t>(r) * cols;
    float sum = 0.0f;
    #pragma omp simd reduction(+ : sum)
    for (uint32_t c = 0u; c < cols; ++c) sum += xr[c];
    const float mu = sum * inv_c;
    float vsum = 0.0f;
    #pragma omp simd reduction(+ : vsum)
    for (uint32_t c = 0u; c < cols; ++c) {
      const float d = xr[c] - mu;
      vsum += d * d;
    }
    const float rs = 1.0f / std::sqrt(vsum * inv_c + eps);
    // Persist per-row (mean, inv_std) pair for PID_LN_BWD reuse.
    arena[ostats + static_cast<size_t>(r) * 2u + 0u] = mu;
    arena[ostats + static_cast<size_t>(r) * 2u + 1u] = rs;
    for (uint32_t c = 0u; c < cols; ++c) {
      const float g = gamma ? gamma[c] : 1.0f;
      const float b = beta ? beta[c] : 0.0f;
      yr[c] = (xr[c] - mu) * rs * g + b;
    }
  }
}

/// @brief Execute `PID_LN_BWD`: LayerNorm VJP (`mode == 0` for `dx`, `mode == 1` for `dgamma`/`dbeta`).
/// @param a Push-constant words `[ox, ogamma, ody, odx_or_odg, ostats, rows, cols, mode, acc, odb]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If any active slice exceeds @p arena.
/// @throws std::invalid_argument If `mode` is not `0` or `1`.
void exec_pid_ln_bwd(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t ox = a[0];
  const uint32_t og = a[1];
  const uint32_t ody = a[2];
  const uint32_t odx_or_odg = a[3];
  const uint32_t ostats = a[4];
  const uint32_t rows = a[5];
  const uint32_t cols = a[6];
  const uint32_t mode = a[7];
  const bool acc = (a[8] != 0u);
  const uint32_t odb = a[9];
  if (rows == 0u || cols == 0u) return;

  const uint64_t rc = static_cast<uint64_t>(rows) * cols;
  check_range(ox, rc, arena.size(), "PID_LN_BWD x");
  check_range(ody, rc, arena.size(), "PID_LN_BWD dy");
  check_range(ostats, static_cast<uint64_t>(rows) * 2ull, arena.size(),
              "PID_LN_BWD stats");

  const float inv_c = 1.0f / static_cast<float>(cols);
  if (mode == 0u) {
    if (og != NO_BIAS) check_range(og, cols, arena.size(), "PID_LN_BWD gamma");
    check_range(odx_or_odg, rc, arena.size(), "PID_LN_BWD dx");
    const float *gamma = (og != NO_BIAS) ? (arena.data() + og) : nullptr;
    for (uint32_t r = 0u; r < rows; ++r) {
      const float *xr = arena.data() + ox + static_cast<size_t>(r) * cols;
      const float *dyr = arena.data() + ody + static_cast<size_t>(r) * cols;
      float *dxr = arena.data() + odx_or_odg + static_cast<size_t>(r) * cols;
      const float mu = arena[ostats + static_cast<size_t>(r) * 2u + 0u];
      const float rs = arena[ostats + static_cast<size_t>(r) * 2u + 1u];

      float s1 = 0.0f;
      float s2 = 0.0f;
      for (uint32_t c = 0u; c < cols; ++c) {
        const float xh = (xr[c] - mu) * rs;
        const float g = dyr[c] * (gamma ? gamma[c] : 1.0f);
        s1 += g;
        s2 += g * xh;
      }
      const float m1 = s1 * inv_c;
      const float m2 = s2 * inv_c;
      for (uint32_t c = 0u; c < cols; ++c) {
        const float xh = (xr[c] - mu) * rs;
        const float g = dyr[c] * (gamma ? gamma[c] : 1.0f);
        const float dx = rs * (g - m1 - xh * m2);
        write_or_acc(dxr, c, dx, acc);
      }
    }
  } else if (mode == 1u) {
    // Accumulate dgamma and dbeta into temporary column vectors across rows before writing/accumulating to arena.
    if (odx_or_odg != NO_BIAS) {
      check_range(odx_or_odg, cols, arena.size(), "PID_LN_BWD dgamma");
      std::vector<float> dg(cols, 0.0f);
      for (uint32_t r = 0u; r < rows; ++r) {
        const float *xr = arena.data() + ox + static_cast<size_t>(r) * cols;
        const float *dyr = arena.data() + ody + static_cast<size_t>(r) * cols;
        const float mu = arena[ostats + static_cast<size_t>(r) * 2u + 0u];
        const float rs = arena[ostats + static_cast<size_t>(r) * 2u + 1u];
        for (uint32_t c = 0u; c < cols; ++c) {
          dg[c] += dyr[c] * ((xr[c] - mu) * rs);
        }
      }
      float *dst = arena.data() + odx_or_odg;
      for (uint32_t c = 0u; c < cols; ++c) write_or_acc(dst, c, dg[c], acc);
    }
    if (odb != NO_BIAS) {
      check_range(odb, cols, arena.size(), "PID_LN_BWD dbeta");
      std::vector<float> db(cols, 0.0f);
      for (uint32_t r = 0u; r < rows; ++r) {
        const float *dyr = arena.data() + ody + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0u; c < cols; ++c) db[c] += dyr[c];
      }
      float *dst = arena.data() + odb;
      for (uint32_t c = 0u; c < cols; ++c) write_or_acc(dst, c, db[c], acc);
    }
  } else {
    throw std::invalid_argument("Unknown LN_BWD mode");
  }
}

/// @brief Execute `PID_SMAX`: scaled (optionally causal) rowwise softmax forward and VJP.
/// @param a Push-constant words `[mode_flags, ox_or_oy, oy_or_ody, odx, rows, cols, bits(scale), seq_q, acc]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If input or output slices exceed @p arena.
void exec_pid_smax(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t mode_flags = a[0];
  const uint32_t ox_or_oy = a[1];
  const uint32_t oy_or_ody = a[2];
  const uint32_t odx = a[3];
  const uint32_t rows = a[4];
  const uint32_t cols = a[5];
  const float scale = bits_f(a[6]);
  const uint32_t seq_q = a[7];
  const bool acc = (a[8] != 0u);
  const uint32_t mode = mode_flags & 1u;
  const bool causal = (mode_flags & SMAX_CAUSAL) != 0u;
  const uint32_t sq = (seq_q > 0u) ? seq_q : cols;
  if (rows == 0u || cols == 0u) return;

  const uint64_t rc = static_cast<uint64_t>(rows) * cols;
  check_range(ox_or_oy, rc, arena.size(), "PID_SMAX in0");
  check_range(oy_or_ody, rc, arena.size(), "PID_SMAX in1/out");
  if (mode == 1u) check_range(odx, rc, arena.size(), "PID_SMAX dx");

  std::vector<float> buf(cols);
  for (uint32_t r = 0u; r < rows; ++r) {
    // Causal mask limits active keys to [0, (r % sq) + 1) per query row.
    const uint32_t c_end = causal ? std::min<uint32_t>(cols, (r % sq) + 1u) : cols;
    if (mode == 0u) {
      const float *xr = arena.data() + ox_or_oy + static_cast<size_t>(r) * cols;
      float *yr = arena.data() + oy_or_ody + static_cast<size_t>(r) * cols;
      if (c_end == 0u) {
        std::fill(yr, yr + cols, 0.0f);
        continue;
      }
      float mx = -std::numeric_limits<float>::infinity();
      bool has_nan = false;
      for (uint32_t c = 0u; c < c_end; ++c) {
        const float v = xr[c] * scale;
        buf[c] = v;
        if (std::isnan(v)) {
          mx = v;
          has_nan = true;
          break;
        }
        if (v > mx) mx = v;
      }
      // Handle NaN, all -inf, +inf ties, and underflow/non-finite sums consistently with GPU shaders.
      if (has_nan || std::isnan(mx)) {
        for (uint32_t c = 0u; c < c_end; ++c) yr[c] = mx;
        for (uint32_t c = c_end; c < cols; ++c) yr[c] = 0.0f;
      } else if (mx == -std::numeric_limits<float>::infinity()) {
        const float uni = 1.0f / static_cast<float>(c_end);
        for (uint32_t c = 0u; c < c_end; ++c) yr[c] = uni;
        for (uint32_t c = c_end; c < cols; ++c) yr[c] = 0.0f;
      } else if (mx == std::numeric_limits<float>::infinity()) {
        uint32_t n_inf = 0u;
        for (uint32_t c = 0u; c < c_end; ++c) {
          if (buf[c] == mx) ++n_inf;
        }
        const float w = 1.0f / static_cast<float>(std::max<uint32_t>(1u, n_inf));
        for (uint32_t c = 0u; c < c_end; ++c) {
          yr[c] = (buf[c] == mx) ? w : 0.0f;
        }
        for (uint32_t c = c_end; c < cols; ++c) yr[c] = 0.0f;
      } else {
        float sum = 0.0f;
        for (uint32_t c = 0u; c < c_end; ++c) {
          const float e = std::exp(buf[c] - mx);
          buf[c] = e;
          sum += e;
        }
        if (!(sum > 0.0f) || !std::isfinite(sum)) {
          const float uni = 1.0f / static_cast<float>(c_end);
          for (uint32_t c = 0u; c < c_end; ++c) yr[c] = uni;
        } else {
          const float inv = 1.0f / sum;
          for (uint32_t c = 0u; c < c_end; ++c) yr[c] = buf[c] * inv;
        }
        for (uint32_t c = c_end; c < cols; ++c) yr[c] = 0.0f;
      }
    } else {
      const float *yr = arena.data() + ox_or_oy + static_cast<size_t>(r) * cols;
      const float *dyr = arena.data() + oy_or_ody + static_cast<size_t>(r) * cols;
      float *dxr = arena.data() + odx + static_cast<size_t>(r) * cols;
      float dot = 0.0f;
      for (uint32_t c = 0u; c < c_end; ++c) dot += dyr[c] * yr[c];
      for (uint32_t c = 0u; c < c_end; ++c) {
        write_or_acc(dxr, c, scale * yr[c] * (dyr[c] - dot), acc);
      }
      for (uint32_t c = c_end; c < cols; ++c) {
        write_or_acc(dxr, c, 0.0f, acc);
      }
    }
  }
}

/// @brief Execute `PID_GEMM`: batched row-major `C = alpha * op(A) @ op(B) (+ C)` via `tvb_linalg.hpp`.
/// @param a Push-constant words `[oa, ob, oc, M, N, K, batch, flags, bits(alpha)]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If matrix slices exceed @p arena.
void exec_pid_gemm(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t oa = a[0];
  const uint32_t ob = a[1];
  const uint32_t oc = a[2];
  const uint32_t M = a[3];
  const uint32_t N = a[4];
  const uint32_t K = a[5];
  const uint32_t batch = a[6];
  const uint32_t fl = a[7];
  const float alpha = bits_f(a[8]);
  if (batch == 0u || M == 0u || N == 0u) return;

  const bool tA = (fl & G_TA) != 0u;
  const bool tB = (fl & G_TB) != 0u;
  const bool acc = (fl & G_ACC) != 0u;
  const bool bcast_a = (fl & G_BCAST_A) != 0u;
  const bool bcast_b = (fl & G_BCAST_B) != 0u;
  const uint32_t bA = bcast_a ? 1u : batch;
  const uint32_t bB = bcast_b ? 1u : batch;

  check_range(oa, static_cast<uint64_t>(bA) * M * K, arena.size(), "PID_GEMM A");
  check_range(ob, static_cast<uint64_t>(bB) * K * N, arena.size(), "PID_GEMM B");
  check_range(oc, static_cast<uint64_t>(batch) * M * N, arena.size(),
              "PID_GEMM C");

  const float beta = acc ? 1.0f : 0.0f;
  const int Mi = static_cast<int>(M);
  const int Ni = static_cast<int>(N);
  const int Ki = static_cast<int>(K);
  std::vector<float> bt_buf;
  if (tA && tB) {
    bt_buf.resize(static_cast<size_t>(K) * N);
  }

  for (uint32_t b = 0u; b < batch; ++b) {
    const float *Ap =
        arena.data() + oa + (bcast_a ? 0ull : static_cast<size_t>(b) * M * K);
    const float *Bp =
        arena.data() + ob + (bcast_b ? 0ull : static_cast<size_t>(b) * K * N);
    float *Cp = arena.data() + oc + static_cast<size_t>(b) * M * N;

    // gemm_nn/nt/tn dispatch to CBLAS/Accelerate when K > 0 && (M*N >= 4096 || M*N*K >= 4096) && alpha != 0,
    // otherwise using cache-blocked scalar loops.
    if (!tA && !tB) {
      tvb::cde::linalg::gemm_nn<float>(Mi, Ni, Ki, Ap, Ki, Bp, Ni, Cp, Ni,
                                       alpha, beta, nullptr);
    } else if (!tA && tB) {
      tvb::cde::linalg::gemm_nt<float>(Mi, Ni, Ki, Ap, Ki, Bp, Ki, Cp, Ni,
                                       alpha, beta, nullptr);
    } else if (tA && !tB) {
      tvb::cde::linalg::gemm_tn<float>(Mi, Ni, Ki, Ap, Mi, Bp, Ni, Cp, Ni,
                                       alpha, beta, nullptr);
    } else {
      // tvb_linalg provides no gemm_tt kernel, so materialize B^T [K, N] and call gemm_tn.
      for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t k = 0u; k < K; ++k) {
          bt_buf[static_cast<size_t>(k) * N + n] =
              Bp[static_cast<size_t>(n) * K + k];
        }
      }
      tvb::cde::linalg::gemm_tn<float>(Mi, Ni, Ki, Ap, Mi, bt_buf.data(), Ni,
                                       Cp, Ni, alpha, beta, nullptr);
    }
  }
}

/// @brief Execute `PID_ROPE`: forward or inverse-rotation VJP rotary embedding on `(B, T, H, D)`.
/// @param a Push-constant words `[ox, oy, B, T, H, D, bits(base_freq), mode|ACC, t_offset]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If input or output slices exceed @p arena.
void exec_pid_rope(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t ox = a[0];
  const uint32_t oy = a[1];
  const uint32_t B = a[2];
  const uint32_t T = a[3];
  const uint32_t H = a[4];
  const uint32_t D = a[5];
  const float base_freq = (a[6] == 0u) ? 10000.0f : bits_f(a[6]);
  const uint32_t mode_acc = a[7];
  const uint32_t t_offset = a[8];
  const uint32_t mode = mode_acc & 1u;
  const bool acc = (mode_acc & ACC) != 0u;
  if (B == 0u || T == 0u || H == 0u || D == 0u) return;

  const uint64_t total = static_cast<uint64_t>(B) * T * H * D;
  check_range(ox, total, arena.size(), "PID_ROPE x");
  check_range(oy, total, arena.size(), "PID_ROPE y");

  const uint32_t half = D / 2u;
  std::vector<float> inv_freq(half);
  for (uint32_t k = 0u; k < half; ++k) {
    inv_freq[k] = std::pow(base_freq,
                           -2.0f * static_cast<float>(k) / static_cast<float>(D));
  }

  for (uint32_t b = 0u; b < B; ++b) {
    for (uint32_t t = 0u; t < T; ++t) {
      const float pos = static_cast<float>(t + t_offset);
      for (uint32_t k = 0u; k < half; ++k) {
        const float theta = pos * inv_freq[k];
        const float cs = std::cos(theta);
        const float sn = std::sin(theta);
        for (uint32_t h = 0u; h < H; ++h) {
          // Interleaved adjacent pairs (2*k, 2*k+1) within head dimension D.
          const size_t base =
              (((static_cast<size_t>(b) * T + t) * H + h) * D) + 2u * k;
          const float x0 = arena[ox + base + 0u];
          const float x1 = arena[ox + base + 1u];
          // mode == 0 rotates by +theta (forward); mode == 1 applies transpose rotation by -theta (VJP).
          const float y0 = (mode == 0u) ? (x0 * cs - x1 * sn) : (x0 * cs + x1 * sn);
          const float y1 = (mode == 0u) ? (x0 * sn + x1 * cs) : (-x0 * sn + x1 * cs);
          write_or_acc(arena.data(), oy + base + 0u, y0, acc);
          write_or_acc(arena.data(), oy + base + 1u, y1, acc);
        }
      }
    }
  }
}

/// @brief Execute `PID_XFER_EMB`: buffer transfers (`static->sim`, `sim->out`, `sim->sim`) and embedding gather/scatter-add.
/// @param a Push-constant words `[mode, src_a, src_idx_or_dst, out_off, n_elems, table_V, dim_D, acc]`.
/// @param static_data Host static input buffer for `X_STATIC_TO_SIM`.
/// @param static_len Length of @p static_data in float32 elements.
/// @param arena Shared float32 `sim` arena buffer.
/// @param out Exported host output buffer for `X_SIM_TO_OUT`.
/// @throws std::out_of_range If any source or destination range exceeds its backing buffer.
/// @throws std::invalid_argument If `a[0]` is not a valid `X_*` mode.
void exec_pid_xfer_emb(const uint32_t *a, const float *static_data,
                       size_t static_len, std::vector<float> &arena,
                       std::vector<float> &out) {
  const uint32_t mode = a[0];
  const uint32_t src_a = a[1];
  const uint32_t src_idx_or_dst = a[2];
  const uint32_t out_off = a[3];
  const uint32_t n_elems = a[4];
  const uint32_t table_V = a[5];
  const uint32_t dim_D = a[6];
  const bool acc = (a[7] != 0u);

  if (mode == X_STATIC_TO_SIM) {
    if (n_elems == 0u) return;
    check_range(src_a, n_elems, static_len, "PID_XFER static->sim src");
    check_range(out_off, n_elems, arena.size(), "PID_XFER static->sim dst");
    std::memcpy(arena.data() + out_off, static_data + src_a,
                static_cast<size_t>(n_elems) * sizeof(float));
  } else if (mode == X_SIM_TO_OUT) {
    if (n_elems == 0u) return;
    check_range(src_a, n_elems, arena.size(), "PID_XFER sim->out src");
    check_range(out_off, n_elems, out.size(), "PID_XFER sim->out dst");
    std::memcpy(out.data() + out_off, arena.data() + src_a,
                static_cast<size_t>(n_elems) * sizeof(float));
  } else if (mode == X_SIM_TO_SIM) {
    if (n_elems == 0u) return;
    check_range(src_a, n_elems, arena.size(), "PID_XFER sim->sim src");
    check_range(out_off, n_elems, arena.size(), "PID_XFER sim->sim dst");
    if (acc) {
      for (uint32_t i = 0u; i < n_elems; ++i) {
        arena[out_off + i] += arena[src_a + i];
      }
    } else {
      std::memmove(arena.data() + out_off, arena.data() + src_a,
                   static_cast<size_t>(n_elems) * sizeof(float));
    }
  } else if (mode == X_EMB_GATHER) {
    if (n_elems == 0u || dim_D == 0u) return;
    check_range(src_a, static_cast<uint64_t>(table_V) * dim_D, arena.size(),
                "PID_XFER gather table");
    check_range(src_idx_or_dst, n_elems, arena.size(), "PID_XFER gather idx");
    check_range(out_off, static_cast<uint64_t>(n_elems) * dim_D, arena.size(),
                "PID_XFER gather out");
    for (uint32_t e = 0u; e < n_elems; ++e) {
      const float raw = arena[src_idx_or_dst + e];
      size_t idx = 0u;
      const bool valid = try_round_index(raw, table_V, &idx);
      const size_t dst_row = static_cast<size_t>(out_off) + static_cast<size_t>(e) * dim_D;
      if (valid) {
        const size_t src_row = static_cast<size_t>(src_a) + idx * dim_D;
        for (uint32_t d = 0u; d < dim_D; ++d) {
          write_or_acc(arena.data(), dst_row + d, arena[src_row + d], acc);
        }
      } else if (!acc) {
        for (uint32_t d = 0u; d < dim_D; ++d) {
          arena[dst_row + d] = 0.0f;
        }
      }
    }
  } else if (mode == X_EMB_SCATTER_ADD) {
    if (table_V == 0u || dim_D == 0u) return;
    const uint64_t tab_sz = static_cast<uint64_t>(table_V) * dim_D;
    check_range(src_a, static_cast<uint64_t>(n_elems) * dim_D, arena.size(),
                "PID_XFER scatter dy");
    check_range(src_idx_or_dst, n_elems, arena.size(), "PID_XFER scatter idx");
    check_range(out_off, tab_sz, arena.size(), "PID_XFER scatter dtable");
    if (!acc) {
      std::fill(arena.data() + out_off, arena.data() + out_off + tab_sz, 0.0f);
    }
    for (uint32_t e = 0u; e < n_elems; ++e) {
      const float raw = arena[src_idx_or_dst + e];
      size_t idx = 0u;
      if (!try_round_index(raw, table_V, &idx)) continue;
      const size_t src_row =
          static_cast<size_t>(src_a) + static_cast<size_t>(e) * dim_D;
      const size_t dst_row = static_cast<size_t>(out_off) + idx * dim_D;
      for (uint32_t d = 0u; d < dim_D; ++d) {
        arena[dst_row + d] += arena[src_row + d];
      }
    }
  } else {
    throw std::invalid_argument("Unknown XFER_EMB mode");
  }
}

/// @brief Execute `PID_XENT`: fused rowwise log-softmax cross-entropy loss and scaled logit gradients.
/// @param a Push-constant words `[ologits, olabels, odlogits, oloss, rows, cols, bits(scale)]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If logits, labels, dlogits, or loss slices exceed @p arena.
void exec_pid_xent(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t ol = a[0];
  const uint32_t olab = a[1];
  const uint32_t odl = a[2];
  const uint32_t oloss = a[3];
  const uint32_t rows = a[4];
  const uint32_t cols = a[5];
  const float scale = bits_f(a[6]);
  if (rows == 0u || cols == 0u) return;

  const uint64_t rc = static_cast<uint64_t>(rows) * cols;
  check_range(ol, rc, arena.size(), "PID_XENT logits");
  check_range(olab, rows, arena.size(), "PID_XENT labels");
  check_range(odl, rc, arena.size(), "PID_XENT dlogits");
  check_range(oloss, rows, arena.size(), "PID_XENT loss");

  std::vector<float> exp_row(cols);
  for (uint32_t r = 0u; r < rows; ++r) {
    const float lab_raw = arena[olab + r];
    size_t lab = 0u;
    const bool valid = try_round_index(lab_raw, cols, &lab);

    float *dlr = arena.data() + odl + static_cast<size_t>(r) * cols;
    // Invalid/out-of-range labels produce zero loss and zero gradient for that row.
    if (!valid) {
      arena[oloss + r] = 0.0f;
      std::fill(dlr, dlr + cols, 0.0f);
      continue;
    }

    const float *zr = arena.data() + ol + static_cast<size_t>(r) * cols;
    float mx = zr[0];
    if (!std::isnan(mx)) {
      for (uint32_t c = 1u; c < cols; ++c) {
        if (std::isnan(zr[c])) {
          mx = zr[c];
          break;
        }
        if (zr[c] > mx) mx = zr[c];
      }
    }
    if (std::isnan(mx)) {
      arena[oloss + r] = mx;
      std::fill(dlr, dlr + cols, mx);
      continue;
    }
    if (mx == -std::numeric_limits<float>::infinity()) {
      const float uni = 1.0f / static_cast<float>(cols);
      arena[oloss + r] = std::log(static_cast<float>(cols));
      for (uint32_t c = 0u; c < cols; ++c) {
        dlr[c] = (uni - (c == lab ? 1.0f : 0.0f)) * scale;
      }
      continue;
    }
    if (mx == std::numeric_limits<float>::infinity()) {
      uint32_t n_inf = 0u;
      for (uint32_t c = 0u; c < cols; ++c) {
        if (zr[c] == mx) ++n_inf;
      }
      const float w = 1.0f / static_cast<float>(std::max<uint32_t>(1u, n_inf));
      arena[oloss + r] = (zr[lab] == mx)
                             ? std::log(static_cast<float>(std::max<uint32_t>(1u, n_inf)))
                             : std::numeric_limits<float>::infinity();
      for (uint32_t c = 0u; c < cols; ++c) {
        const float p = (zr[c] == mx) ? w : 0.0f;
        dlr[c] = (p - (c == lab ? 1.0f : 0.0f)) * scale;
      }
      continue;
    }
    float s = 0.0f;
    for (uint32_t c = 0u; c < cols; ++c) {
      const float e = std::exp(zr[c] - mx);
      exp_row[c] = e;
      s += e;
    }
    if (!(s > 0.0f) || !std::isfinite(s)) {
      const float uni = 1.0f / static_cast<float>(cols);
      arena[oloss + r] = std::log(static_cast<float>(cols));
      for (uint32_t c = 0u; c < cols; ++c) {
        dlr[c] = (uni - (c == lab ? 1.0f : 0.0f)) * scale;
      }
      continue;
    }
    arena[oloss + r] = std::log(s) - (zr[lab] - mx);
    const float inv_s = 1.0f / s;
    for (uint32_t c = 0u; c < cols; ++c) {
      const float p = exp_row[c] * inv_s - (c == lab ? 1.0f : 0.0f);
      dlr[c] = p * scale;
    }
  }
}

/// @brief Execute `PID_RED_AXIS`: sum reduction over the middle axis of `(outer, axis_len, inner)` scaled by `alpha`.
/// @param a Push-constant words `[oi, oo, outer, axis_len, inner, acc, bits(alpha)]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If input or output slices exceed @p arena.
void exec_pid_red_axis(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t oi = a[0];
  const uint32_t oo = a[1];
  const uint32_t outer = a[2];
  const uint32_t axis_len = a[3];
  const uint32_t inner = a[4];
  const bool acc = (a[5] != 0u);
  const float alpha = bits_f(a[6]);
  if (outer == 0u || inner == 0u) return;

  check_range(oi, static_cast<uint64_t>(outer) * axis_len * inner, arena.size(),
              "PID_RED_AXIS in");
  check_range(oo, static_cast<uint64_t>(outer) * inner, arena.size(),
              "PID_RED_AXIS out");

  std::vector<float> tmp(inner);
  for (uint32_t o = 0u; o < outer; ++o) {
    std::fill(tmp.begin(), tmp.end(), 0.0f);
    for (uint32_t ax = 0u; ax < axis_len; ++ax) {
      const float *row = arena.data() + oi +
                         (static_cast<size_t>(o) * axis_len + ax) * inner;
      #pragma omp simd
      for (uint32_t in = 0u; in < inner; ++in) {
        tmp[in] += row[in];
      }
    }
    float *dst = arena.data() + oo + static_cast<size_t>(o) * inner;
    for (uint32_t in = 0u; in < inner; ++in) {
      write_or_acc(dst, in, alpha * tmp[in], acc);
    }
  }
}

/// @brief Execute `PID_TRANSPOSE`: swap axes 1 and 2 of `(D0, D1, D2, D3)` with optional accumulation.
/// @param a Push-constant words `[ox, oy, D0, D1, D2, D3, acc]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If input or output slices exceed @p arena.
void exec_pid_transpose(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t ox = a[0];
  const uint32_t oy = a[1];
  const uint32_t D0 = a[2];
  const uint32_t D1 = a[3];
  const uint32_t D2 = a[4];
  const uint32_t D3 = a[5];
  const bool acc = (a[6] != 0u);
  const uint64_t n = static_cast<uint64_t>(D0) * D1 * D2 * D3;
  if (n == 0u) return;

  check_range(ox, n, arena.size(), "PID_TRANSPOSE in");
  check_range(oy, n, arena.size(), "PID_TRANSPOSE out");

  std::vector<float> src_copy;
  const float *src = arena.data() + ox;
  // Copy source first when source and destination arena ranges overlap.
  if (oy < ox + n && ox < oy + n) {
    src_copy.assign(src, src + n);
    src = src_copy.data();
  }
  float *dst = arena.data() + oy;
  for (uint32_t d0 = 0u; d0 < D0; ++d0) {
    for (uint32_t d2 = 0u; d2 < D2; ++d2) {
      for (uint32_t d1 = 0u; d1 < D1; ++d1) {
        const size_t s_base =
            ((static_cast<size_t>(d0) * D1 + d1) * D2 + d2) * D3;
        const size_t d_base =
            ((static_cast<size_t>(d0) * D2 + d2) * D1 + d1) * D3;
        for (uint32_t d3 = 0u; d3 < D3; ++d3) {
          write_or_acc(dst, d_base + d3, src[s_base + d3], acc);
        }
      }
    }
  }
}

/// @brief Execute `PID_ADAMW`: in-place decoupled-weight-decay AdamW parameter and moment update.
/// @param a Push-constant words `[ow, og, om, ov, n, bits(lr), bits(b1), bits(b2), bits(eps), bits(wd), bits(bc1), bits(bc2)]`.
/// @param arena Shared float32 `sim` arena buffer containing weights and gradients.
/// @param mf Adam first- and second-moment buffer of length `>= 2 * n`.
/// @throws std::out_of_range If parameter, gradient, or moment slices exceed their buffers.
void exec_pid_adamw(const uint32_t *a, std::vector<float> &arena,
                    std::vector<float> &mf) {
  const uint32_t ow = a[0];
  const uint32_t og = a[1];
  const uint32_t om = a[2];
  const uint32_t ov = a[3];
  const uint32_t n = a[4];
  const float lr = bits_f(a[5]);
  const float b1 = bits_f(a[6]);
  const float b2 = bits_f(a[7]);
  const float eps = bits_f(a[8]);
  const float wd = bits_f(a[9]);
  const float bc1 = bits_f(a[10]);
  const float bc2 = bits_f(a[11]);
  if (n == 0u) return;

  check_range(ow, n, arena.size(), "PID_ADAMW w");
  check_range(og, n, arena.size(), "PID_ADAMW g");
  check_range(om, n, mf.size(), "PID_ADAMW m");
  check_range(ov, n, mf.size(), "PID_ADAMW v");

  float *w = arena.data() + ow;
  const float *g = arena.data() + og;
  float *m = mf.data() + om;
  float *v = mf.data() + ov;
  const float one_m_b1 = 1.0f - b1;
  const float one_m_b2 = 1.0f - b2;

  #pragma omp simd
  for (uint32_t i = 0u; i < n; ++i) {
    const float gi = g[i];
    const float mi = b1 * m[i] + one_m_b1 * gi;
    const float vi = b2 * v[i] + one_m_b2 * gi * gi;
    m[i] = mi;
    v[i] = vi;
    const float wi = w[i];
    w[i] = wi - lr * ((mi * bc1) / (std::sqrt(vi * bc2) + eps) + wd * wi);
  }
}

/// @brief Execute `PID_CONV2D_3X3`: 2D 3x3 convolution (`pad=1`, `stride >= 1`) forward (`mode=0`), `dx` (`mode=1`), and `dW`/`db` (`mode=2`).
/// @param a Push-constant words `[mode|ACC, ox, oW, ob, oy, B, C_in, H_in, W_in, C_out, stride]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If tensor or bias slices exceed @p arena.
/// @throws std::invalid_argument If `(a[0] & 0xFF)` is not `0`, `1`, or `2`.
void exec_pid_conv2d_3x3(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t mode_acc = a[0];
  const uint32_t ox = a[1];
  const uint32_t oW = a[2];
  const uint32_t ob = a[3];
  const uint32_t oy = a[4];
  const uint32_t B = a[5];
  const uint32_t C_in = a[6];
  const uint32_t H_in = a[7];
  const uint32_t W_in = a[8];
  const uint32_t C_out = a[9];
  const uint32_t stride = a[10];
  if (B == 0u || C_in == 0u || H_in == 0u || W_in == 0u || C_out == 0u ||
      stride == 0u) {
    return;
  }
  const uint32_t mode = mode_acc & 0xFFu;
  const bool acc = (mode_acc & ACC) != 0u;
  const uint32_t H_out = (H_in - 1u) / stride + 1u;
  const uint32_t W_out = (W_in - 1u) / stride + 1u;
  const bool has_bias = (ob != NO_BIAS);

  const uint64_t x_sz = static_cast<uint64_t>(B) * C_in * H_in * W_in;
  const uint64_t w_sz = static_cast<uint64_t>(C_out) * C_in * 9ull;
  const uint64_t y_sz = static_cast<uint64_t>(B) * C_out * H_out * W_out;
  check_range(ox, x_sz, arena.size(), "PID_CONV2D x");
  check_range(oW, w_sz, arena.size(), "PID_CONV2D W");
  check_range(oy, y_sz, arena.size(), "PID_CONV2D y");
  if (has_bias) check_range(ob, C_out, arena.size(), "PID_CONV2D b");

  if (mode == 0u) {
    for (uint32_t b = 0u; b < B; ++b) {
      for (uint32_t oc = 0u; oc < C_out; ++oc) {
        const float bval = has_bias ? arena[ob + oc] : 0.0f;
        for (uint32_t oh = 0u; oh < H_out; ++oh) {
          for (uint32_t ow = 0u; ow < W_out; ++ow) {
            float sum = bval;
            for (uint32_t kh = 0u; kh < 3u; ++kh) {
              // Symmetric 1-pixel zero-padding: input coords shift by -1.
              const int64_t ih =
                  static_cast<int64_t>(oh) * stride + static_cast<int64_t>(kh) - 1;
              if (ih < 0 || ih >= static_cast<int64_t>(H_in)) continue;
              for (uint32_t kw = 0u; kw < 3u; ++kw) {
                const int64_t iw =
                    static_cast<int64_t>(ow) * stride + static_cast<int64_t>(kw) - 1;
                if (iw < 0 || iw >= static_cast<int64_t>(W_in)) continue;
                for (uint32_t ic = 0u; ic < C_in; ++ic) {
                  const size_t x_idx =
                      (((static_cast<size_t>(b) * C_in + ic) * H_in +
                        static_cast<size_t>(ih)) *
                       W_in) +
                      static_cast<size_t>(iw);
                  const size_t w_idx =
                      (((static_cast<size_t>(oc) * C_in + ic) * 3u + kh) * 3u) +
                      kw;
                  sum += arena[ox + x_idx] * arena[oW + w_idx];
                }
              }
            }
            const size_t y_idx =
                (((static_cast<size_t>(b) * C_out + oc) * H_out + oh) * W_out) +
                ow;
            write_or_acc(arena.data(), oy + y_idx, sum, acc);
          }
        }
      }
    }
  } else if (mode == 1u) {
    if (!acc) std::fill(arena.data() + ox, arena.data() + ox + x_sz, 0.0f);
    for (uint32_t b = 0u; b < B; ++b) {
      for (uint32_t oc = 0u; oc < C_out; ++oc) {
        for (uint32_t oh = 0u; oh < H_out; ++oh) {
          for (uint32_t ow = 0u; ow < W_out; ++ow) {
            const size_t y_idx =
                (((static_cast<size_t>(b) * C_out + oc) * H_out + oh) * W_out) +
                ow;
            const float dy = arena[oy + y_idx];
            for (uint32_t kh = 0u; kh < 3u; ++kh) {
              // Symmetric 1-pixel zero-padding: input coords shift by -1.
              const int64_t ih =
                  static_cast<int64_t>(oh) * stride + static_cast<int64_t>(kh) - 1;
              if (ih < 0 || ih >= static_cast<int64_t>(H_in)) continue;
              for (uint32_t kw = 0u; kw < 3u; ++kw) {
                const int64_t iw =
                    static_cast<int64_t>(ow) * stride + static_cast<int64_t>(kw) - 1;
                if (iw < 0 || iw >= static_cast<int64_t>(W_in)) continue;
                for (uint32_t ic = 0u; ic < C_in; ++ic) {
                  const size_t x_idx =
                      (((static_cast<size_t>(b) * C_in + ic) * H_in +
                        static_cast<size_t>(ih)) *
                       W_in) +
                      static_cast<size_t>(iw);
                  const size_t w_idx =
                      (((static_cast<size_t>(oc) * C_in + ic) * 3u + kh) * 3u) +
                      kw;
                  arena[ox + x_idx] += dy * arena[oW + w_idx];
                }
              }
            }
          }
        }
      }
    }
  } else if (mode == 2u) {
    if (!acc) {
      std::fill(arena.data() + oW, arena.data() + oW + w_sz, 0.0f);
      if (has_bias) {
        std::fill(arena.data() + ob, arena.data() + ob + C_out, 0.0f);
      }
    }
    for (uint32_t b = 0u; b < B; ++b) {
      for (uint32_t oc = 0u; oc < C_out; ++oc) {
        for (uint32_t oh = 0u; oh < H_out; ++oh) {
          for (uint32_t ow = 0u; ow < W_out; ++ow) {
            const size_t y_idx =
                (((static_cast<size_t>(b) * C_out + oc) * H_out + oh) * W_out) +
                ow;
            const float dy = arena[oy + y_idx];
            if (has_bias) arena[ob + oc] += dy;
            for (uint32_t kh = 0u; kh < 3u; ++kh) {
              // Symmetric 1-pixel zero-padding: input coords shift by -1.
              const int64_t ih =
                  static_cast<int64_t>(oh) * stride + static_cast<int64_t>(kh) - 1;
              if (ih < 0 || ih >= static_cast<int64_t>(H_in)) continue;
              for (uint32_t kw = 0u; kw < 3u; ++kw) {
                const int64_t iw =
                    static_cast<int64_t>(ow) * stride + static_cast<int64_t>(kw) - 1;
                if (iw < 0 || iw >= static_cast<int64_t>(W_in)) continue;
                for (uint32_t ic = 0u; ic < C_in; ++ic) {
                  const size_t x_idx =
                      (((static_cast<size_t>(b) * C_in + ic) * H_in +
                        static_cast<size_t>(ih)) *
                       W_in) +
                      static_cast<size_t>(iw);
                  const size_t w_idx =
                      (((static_cast<size_t>(oc) * C_in + ic) * 3u + kh) * 3u) +
                      kw;
                  arena[oW + w_idx] += dy * arena[ox + x_idx];
                }
              }
            }
          }
        }
      }
    }
  } else {
    throw std::invalid_argument("Unknown CONV2D_3X3 mode");
  }
}

/// @brief Execute `PID_MAXPOOL2D_2X2`: 2x2 non-overlapping max pooling forward (`mode=0`) and argmax scatter VJP (`mode=1`).
/// @param a Push-constant words `[mode|ACC, ox, oy, oidx, B_C, H_in, W_in]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If input, output, or argmax index slices exceed @p arena.
/// @throws std::invalid_argument If `(a[0] & 0xFF)` is not `0` or `1`.
void exec_pid_maxpool2d_2x2(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t mode_acc = a[0];
  const uint32_t ox = a[1];
  const uint32_t oy = a[2];
  const uint32_t oidx = a[3];
  const uint32_t B_C = a[4];
  const uint32_t H_in = a[5];
  const uint32_t W_in = a[6];
  const uint32_t mode = mode_acc & 0xFFu;
  const bool acc = (mode_acc & ACC) != 0u;
  const uint32_t H_out = H_in / 2u;
  const uint32_t W_out = W_in / 2u;
  if (B_C == 0u) return;

  const uint64_t x_sz = static_cast<uint64_t>(B_C) * H_in * W_in;
  const uint64_t y_sz = static_cast<uint64_t>(B_C) * H_out * W_out;
  check_range(ox, x_sz, arena.size(), "PID_MAXPOOL x");
  if (H_out == 0u || W_out == 0u) {
    // Degenerate 1-pixel spatial dim yields empty pooled output; still zero dx when non-accumulating.
    if (mode == 1u && !acc && x_sz > 0u) {
      std::fill(arena.data() + ox, arena.data() + ox + x_sz, 0.0f);
    }
    return;
  }
  check_range(oy, y_sz, arena.size(), "PID_MAXPOOL y");
  check_range(oidx, y_sz, arena.size(), "PID_MAXPOOL idx");

  if (mode == 0u) {
    for (uint32_t bc = 0u; bc < B_C; ++bc) {
      for (uint32_t oh = 0u; oh < H_out; ++oh) {
        for (uint32_t ow = 0u; ow < W_out; ++ow) {
          float best_val = -std::numeric_limits<float>::infinity();
          uint32_t best_k = 0u;
          bool first = true;
          for (uint32_t dh = 0u; dh < 2u; ++dh) {
            for (uint32_t dw = 0u; dw < 2u; ++dw) {
              const size_t x_i =
                  ((static_cast<size_t>(bc) * H_in + 2u * oh + dh) * W_in) +
                  2u * ow + dw;
              const float v = arena[ox + x_i];
              // Propagate NaN deterministically over finite values inside the 2x2 window.
              if (first || std::isnan(v) ||
                  (!std::isnan(best_val) && v > best_val)) {
                best_val = v;
                best_k = dh * 2u + dw;
                first = false;
              }
            }
          }
          const size_t y_i =
              (static_cast<size_t>(bc) * H_out + oh) * W_out + ow;
          write_or_acc(arena.data(), oy + y_i, best_val, acc);
          arena[oidx + y_i] = static_cast<float>(best_k);
        }
      }
    }
  } else if (mode == 1u) {
    if (!acc) std::fill(arena.data() + ox, arena.data() + ox + x_sz, 0.0f);
    for (uint32_t bc = 0u; bc < B_C; ++bc) {
      for (uint32_t oh = 0u; oh < H_out; ++oh) {
        for (uint32_t ow = 0u; ow < W_out; ++ow) {
          const size_t y_i =
              (static_cast<size_t>(bc) * H_out + oh) * W_out + ow;
          const float raw = arena[oidx + y_i];
          size_t k = 0u;
          if (!try_round_index(raw, 4u, &k)) continue;
          const uint32_t dh = static_cast<uint32_t>(k) / 2u;
          const uint32_t dw = static_cast<uint32_t>(k) % 2u;
          const size_t x_i =
              ((static_cast<size_t>(bc) * H_in + 2u * oh + dh) * W_in) +
              2u * ow + dw;
          arena[ox + x_i] += arena[oy + y_i];
        }
      }
    }
  } else {
    throw std::invalid_argument("Unknown MAXPOOL2D_2X2 mode");
  }
}

/// @brief Execute `PID_FOVEA_POLAR`: log-polar bilinear sampler forward (`mode=0`), `dgaze` (`mode=1`), and `dimg` (`mode=2`).
/// @param a Push-constant words `[mode|ACC, oimg, ogaze, oout, odest, B, C, H_img, W_img, n_rings|(n_rays<<16), bits(r_max), bits(alpha_r)]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If image, gaze, output, or gradient slices exceed @p arena.
/// @throws std::invalid_argument If `(a[0] & 0xFF)` is not `0`, `1`, or `2`.
void exec_pid_fovea_polar(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t mode_acc = a[0];
  const uint32_t oimg = a[1];
  const uint32_t ogaze = a[2];
  const uint32_t oout = a[3];
  const uint32_t odest = a[4];
  const uint32_t B = a[5];
  const uint32_t C = a[6];
  const uint32_t H_img = a[7];
  const uint32_t W_img = a[8];
  const uint32_t n_rr = a[9];
  const float r_max = bits_f(a[10]);
  const float alpha_r = bits_f(a[11]);
  const uint32_t mode = mode_acc & 0xFFu;
  const bool acc = (mode_acc & ACC) != 0u;
  const uint32_t n_rings = n_rr & 0xFFFFu;
  const uint32_t n_rays = (n_rr >> 16) & 0xFFFFu;
  if (B == 0u || C == 0u || H_img == 0u || W_img == 0u || n_rings == 0u ||
      n_rays == 0u) {
    return;
  }

  const uint64_t img_sz = static_cast<uint64_t>(B) * C * H_img * W_img;
  const uint64_t out_sz = static_cast<uint64_t>(B) * C * n_rings * n_rays;
  check_range(ogaze, static_cast<uint64_t>(B) * 2ull, arena.size(),
              "PID_FOVEA gaze");
  check_range(oout, out_sz, arena.size(), "PID_FOVEA out");
  if (mode == 0u || mode == 1u) {
    check_range(oimg, img_sz, arena.size(), "PID_FOVEA img");
  }
  if (mode == 1u) {
    check_range(odest, static_cast<uint64_t>(B) * 2ull, arena.size(),
                "PID_FOVEA dgaze");
  } else if (mode == 2u) {
    check_range(odest, img_sz, arena.size(), "PID_FOVEA dimg");
  } else if (mode != 0u) {
    throw std::invalid_argument("Unknown FOVEA_POLAR mode");
  }

  const size_t rr_sz = static_cast<size_t>(n_rings) * n_rays;
  std::vector<float> dx_off(rr_sz);
  std::vector<float> dy_off(rr_sz);
  const float inv_rings = 1.0f / static_cast<float>(n_rings);
  const float dtheta = static_cast<float>(2.0 * kPi) / static_cast<float>(n_rays);
  const bool use_exp = std::fabs(alpha_r) > 1e-4f;
  const float denom = use_exp ? std::expm1(alpha_r) : 1.0f;

  // Precompute normalized log-polar offsets; fall back to linear spacing when |alpha_r| <= 1e-4.
  for (uint32_t r = 0u; r < n_rings; ++r) {
    const float u = (static_cast<float>(r) + 0.5f) * inv_rings;
    const float rad =
        use_exp ? (r_max * std::expm1(alpha_r * u) / denom) : (r_max * u);
    for (uint32_t ray = 0u; ray < n_rays; ++ray) {
      const float ang = dtheta * static_cast<float>(ray);
      dx_off[static_cast<size_t>(r) * n_rays + ray] = rad * std::cos(ang);
      dy_off[static_cast<size_t>(r) * n_rays + ray] = rad * std::sin(ang);
    }
  }

  // Map normalized [-1, 1] gaze coordinates into [0, W_img-1] x [0, H_img-1] pixel space.
  const float scale_x = (W_img > 1u) ? 0.5f * static_cast<float>(W_img - 1u) : 0.0f;
  const float scale_y = (H_img > 1u) ? 0.5f * static_cast<float>(H_img - 1u) : 0.0f;

  auto sample_corner = [&](int64_t yi, int64_t xi, uint32_t b, uint32_t c) -> float {
    if (yi < 0 || yi >= static_cast<int64_t>(H_img) || xi < 0 ||
        xi >= static_cast<int64_t>(W_img)) {
      return 0.0f;
    }
    const size_t idx = (((static_cast<size_t>(b) * C + c) * H_img +
                         static_cast<size_t>(yi)) *
                        W_img) +
                       static_cast<size_t>(xi);
    return arena[oimg + idx];
  };

  if (mode == 2u && !acc) {
    std::fill(arena.data() + odest, arena.data() + odest + img_sz, 0.0f);
  }

  for (uint32_t b = 0u; b < B; ++b) {
    const float gx = arena[ogaze + static_cast<size_t>(b) * 2u + 0u];
    const float gy = arena[ogaze + static_cast<size_t>(b) * 2u + 1u];
    float dgx = 0.0f;
    float dgy = 0.0f;

    for (size_t k = 0u; k < rr_sz; ++k) {
      const float px = (gx + dx_off[k] + 1.0f) * scale_x;
      const float py = (gy + dy_off[k] + 1.0f) * scale_y;
      const bool in_grid = (px > -1.0f) && (px < static_cast<float>(W_img)) &&
                           (py > -1.0f) && (py < static_cast<float>(H_img));
      const float px_s = in_grid ? px : 0.0f;
      const float py_s = in_grid ? py : 0.0f;
      const int64_t x0 = static_cast<int64_t>(std::floor(px_s));
      const int64_t y0 = static_cast<int64_t>(std::floor(py_s));
      const int64_t x1 = x0 + 1;
      const int64_t y1 = y0 + 1;
      const float fx = px_s - static_cast<float>(x0);
      const float fy = py_s - static_cast<float>(y0);
      const float om_fx = 1.0f - fx;
      const float om_fy = 1.0f - fy;

      for (uint32_t c = 0u; c < C; ++c) {
        const size_t out_idx =
            (static_cast<size_t>(b) * C + c) * rr_sz + k;
        if (mode == 0u) {
          float y_val = 0.0f;
          if (in_grid) {
            const float v00 = sample_corner(y0, x0, b, c);
            const float v01 = sample_corner(y0, x1, b, c);
            const float v10 = sample_corner(y1, x0, b, c);
            const float v11 = sample_corner(y1, x1, b, c);
            y_val = om_fy * om_fx * v00 + om_fy * fx * v01 +
                    fy * om_fx * v10 + fy * fx * v11;
          }
          write_or_acc(arena.data(), oout + out_idx, y_val, acc);
        } else if (mode == 1u) {
          if (in_grid) {
            const float dout = arena[oout + out_idx];
            const float v00 = sample_corner(y0, x0, b, c);
            const float v01 = sample_corner(y0, x1, b, c);
            const float v10 = sample_corner(y1, x0, b, c);
            const float v11 = sample_corner(y1, x1, b, c);
            dgx += dout * (om_fy * (v01 - v00) + fy * (v11 - v10));
            dgy += dout * (om_fx * (v10 - v00) + fx * (v11 - v01));
          }
        } else {
          if (in_grid) {
            const float dout = arena[oout + out_idx];
            auto add_c = [&](int64_t yi, int64_t xi, float wt) {
              if (yi >= 0 && yi < static_cast<int64_t>(H_img) && xi >= 0 &&
                  xi < static_cast<int64_t>(W_img)) {
                const size_t idx =
                    (((static_cast<size_t>(b) * C + c) * H_img +
                      static_cast<size_t>(yi)) *
                     W_img) +
                    static_cast<size_t>(xi);
                arena[odest + idx] += dout * wt;
              }
            };
            add_c(y0, x0, om_fy * om_fx);
            add_c(y0, x1, om_fy * fx);
            add_c(y1, x0, fy * om_fx);
            add_c(y1, x1, fy * fx);
          }
        }
      }
    }

    if (mode == 1u) {
      write_or_acc(arena.data(), odest + static_cast<size_t>(b) * 2u + 0u,
                   dgx * scale_x, acc);
      write_or_acc(arena.data(), odest + static_cast<size_t>(b) * 2u + 1u,
                   dgy * scale_y, acc);
    }
  }
}

/// @brief Execute `PID_CONN_KL`: elementwise diagonal Gaussian KL forward (`mode=0`) and `dmu`/`dlv` VJP (`mode=1`).
/// @param a Push-constant words `[mode|ACC, omu, olv, omu0, olv0, oout_or_odout, odmu, odlv, n, bits(scale)]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If any active buffer slice exceeds @p arena.
void exec_pid_conn_kl(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t mode_acc = a[0];
  const uint32_t omu = a[1];
  const uint32_t olv = a[2];
  const uint32_t omu0 = a[3];
  const uint32_t olv0 = a[4];
  const uint32_t oout_or_odout = a[5];
  const uint32_t odmu = a[6];
  const uint32_t odlv = a[7];
  const uint32_t n = a[8];
  const float scale = bits_f(a[9]);
  const uint32_t mode = mode_acc & 1u;
  const bool acc = (mode_acc & ACC) != 0u;
  if (n == 0u) return;

  check_range(omu, n, arena.size(), "PID_CONN_KL mu");
  check_range(olv, n, arena.size(), "PID_CONN_KL lv");
  if (omu0 != NO_BIAS) check_range(omu0, n, arena.size(), "PID_CONN_KL mu0");
  if (olv0 != NO_BIAS) check_range(olv0, n, arena.size(), "PID_CONN_KL lv0");

  if (mode == 0u) {
    check_range(oout_or_odout, n, arena.size(), "PID_CONN_KL out");
    for (uint32_t i = 0u; i < n; ++i) {
      const float mu = arena[omu + i];
      const float lv = arena[olv + i];
      const float mu0 = (omu0 != NO_BIAS) ? arena[omu0 + i] : 0.0f;
      const float lv0 = (olv0 != NO_BIAS) ? arena[olv0 + i] : 0.0f;
      const float diff = mu - mu0;
      const float kl =
          scale * 0.5f *
          ((lv0 - lv) + std::exp(lv - lv0) + diff * diff * std::exp(-lv0) - 1.0f);
      write_or_acc(arena.data(), oout_or_odout + i, kl, acc);
    }
  } else {
    if (oout_or_odout != NO_BIAS) {
      check_range(oout_or_odout, n, arena.size(), "PID_CONN_KL dout");
    }
    if (odmu != NO_BIAS) check_range(odmu, n, arena.size(), "PID_CONN_KL dmu");
    if (odlv != NO_BIAS) check_range(odlv, n, arena.size(), "PID_CONN_KL dlv");
    for (uint32_t i = 0u; i < n; ++i) {
      const float mu = arena[omu + i];
      const float lv = arena[olv + i];
      const float mu0 = (omu0 != NO_BIAS) ? arena[omu0 + i] : 0.0f;
      const float lv0 = (olv0 != NO_BIAS) ? arena[olv0 + i] : 0.0f;
      const float dout = (oout_or_odout != NO_BIAS) ? arena[oout_or_odout + i] : 1.0f;
      const float w = scale * dout;
      if (odmu != NO_BIAS) {
        write_or_acc(arena.data(), odmu + i, w * (mu - mu0) * std::exp(-lv0), acc);
      }
      if (odlv != NO_BIAS) {
        write_or_acc(arena.data(), odlv + i,
                     w * 0.5f * (std::exp(lv - lv0) - 1.0f), acc);
      }
    }
  }
}

/// @brief Execute `PID_HAZARD_NLL`: discrete-time survival hazard NLL forward (`mode=0`) and logit VJP (`mode=1`).
/// @param a Push-constant words `[mode|ACC, oz, oobs, oout_or_odout, odz, B, T, bits(scale)]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If hazard logits, observations, or outputs exceed @p arena.
void exec_pid_hazard_nll(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t mode_acc = a[0];
  const uint32_t oz = a[1];
  const uint32_t oobs = a[2];
  const uint32_t oout_or_odout = a[3];
  const uint32_t odz = a[4];
  const uint32_t B = a[5];
  const uint32_t T = a[6];
  const float scale = bits_f(a[7]);
  const uint32_t mode = mode_acc & 1u;
  const bool acc = (mode_acc & ACC) != 0u;
  if (B == 0u || T == 0u) return;

  check_range(oz, static_cast<uint64_t>(B) * T, arena.size(), "PID_HAZARD_NLL z");
  check_range(oobs, static_cast<uint64_t>(B) * 2ull, arena.size(),
              "PID_HAZARD_NLL obs");
  if (mode == 0u) {
    check_range(oout_or_odout, B, arena.size(), "PID_HAZARD_NLL out");
  } else {
    if (oout_or_odout != NO_BIAS) {
      check_range(oout_or_odout, B, arena.size(), "PID_HAZARD_NLL dout");
    }
    check_range(odz, static_cast<uint64_t>(B) * T, arena.size(),
                "PID_HAZARD_NLL dz");
  }

  for (uint32_t b = 0u; b < B; ++b) {
    const float t_obs_raw = arena[oobs + static_cast<size_t>(b) * 2u + 0u];
    const bool censored = arena[oobs + static_cast<size_t>(b) * 2u + 1u] > 0.5f;
    // Clamp non-negative rounded event time to [0, T-1]; negative/non-finite rows contribute zero loss/grad.
    const double t_obs_d =
        std::isfinite(t_obs_raw) ? std::nearbyint(static_cast<double>(t_obs_raw))
                                 : -1.0;
    const bool valid_row = (t_obs_d >= 0.0);
    const uint32_t t_end =
        valid_row ? ((t_obs_d >= static_cast<double>(T - 1u))
                         ? (T - 1u)
                         : static_cast<uint32_t>(t_obs_d))
                  : 0u;
    const size_t z_off = static_cast<size_t>(oz) + static_cast<size_t>(b) * T;

    if (mode == 0u) {
      float nll = 0.0f;
      if (valid_row) {
        for (uint32_t t = 0u; t < t_end; ++t) {
          nll += softplus_f32(arena[z_off + t]);
        }
        const float z_end = arena[z_off + t_end];
        nll += censored ? softplus_f32(z_end) : softplus_f32(-z_end);
        nll *= scale;
      }
      write_or_acc(arena.data(), oout_or_odout + b, nll, acc);
    } else {
      const float dout =
          (oout_or_odout != NO_BIAS) ? arena[oout_or_odout + b] : 1.0f;
      const size_t dz_off = static_cast<size_t>(odz) + static_cast<size_t>(b) * T;
      for (uint32_t t = 0u; t < T; ++t) {
        float g = 0.0f;
        if (valid_row) {
          const float zv = arena[z_off + t];
          if (t < t_end) {
            g = scale * dout * sigmoid_f32(zv);
          } else if (t == t_end) {
            g = scale * dout * (censored ? sigmoid_f32(zv) : -sigmoid_f32(-zv));
          }
        }
        write_or_acc(arena.data(), dz_off + t, g, acc);
      }
    }
  }
}

/// @brief Execute `PID_EXPECTED_RT`: expected reaction time from hazard logits forward (`mode=0`) and VJP (`mode=1`).
/// @param a Push-constant words `[mode|ACC, oz, oout_or_odout, odz, B, T, bits(t0), bits(dt_rt)]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If logits or output slices exceed @p arena.
void exec_pid_expected_rt(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t mode_acc = a[0];
  const uint32_t oz = a[1];
  const uint32_t oout_or_odout = a[2];
  const uint32_t odz = a[3];
  const uint32_t B = a[4];
  const uint32_t T = a[5];
  const float t0_v = bits_f(a[6]);
  const float dt_rt = bits_f(a[7]);
  const uint32_t mode = mode_acc & 1u;
  const bool acc = (mode_acc & ACC) != 0u;
  if (B == 0u || T == 0u) return;

  check_range(oz, static_cast<uint64_t>(B) * T, arena.size(), "PID_EXPECTED_RT z");
  if (mode == 0u) {
    check_range(oout_or_odout, B, arena.size(), "PID_EXPECTED_RT out");
  } else {
    if (oout_or_odout != NO_BIAS) {
      check_range(oout_or_odout, B, arena.size(), "PID_EXPECTED_RT dout");
    }
    check_range(odz, static_cast<uint64_t>(B) * T, arena.size(),
                "PID_EXPECTED_RT dz");
  }

  std::vector<float> h(T);
  std::vector<float> S(static_cast<size_t>(T) + 1u);
  for (uint32_t b = 0u; b < B; ++b) {
    const size_t z_off = static_cast<size_t>(oz) + static_cast<size_t>(b) * T;
    S[0] = 1.0f;
    float s_sum = 0.0f;
    for (uint32_t t = 0u; t < T; ++t) {
      h[t] = sigmoid_f32(arena[z_off + t]);
      S[t + 1u] = S[t] * (1.0f - h[t]);
      s_sum += S[t + 1u];
    }
    if (mode == 0u) {
      write_or_acc(arena.data(), oout_or_odout + b, t0_v + dt_rt * s_sum, acc);
    } else {
      const float dout =
          (oout_or_odout != NO_BIAS) ? arena[oout_or_odout + b] : 1.0f;
      const size_t dz_off = static_cast<size_t>(odz) + static_cast<size_t>(b) * T;
      // Reverse suffix sum of survival S[t+1..T] yields d(E[RT])/dz[t] = -dt_rt * h[t] * sum_{k>=t} S[k+1].
      float suf = 0.0f;
      for (uint32_t idx = T; idx > 0u; --idx) {
        const uint32_t t = idx - 1u;
        suf += S[t + 1u];
        write_or_acc(arena.data(), dz_off + t, -dout * dt_rt * h[t] * suf, acc);
      }
    }
  }
}

/// @brief Execute `PID_RL_LIK`: policy-gradient + entropy-regularized action NLL forward (`mode=0`) and logit VJP (`mode=1`).
/// @param a Push-constant words `[mode|ACC, ologits, oact_adv, oout_or_odout, odlogits, B, A, bits(ent_coef), bits(scale)]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If logits, action/advantage pairs, or output slices exceed @p arena.
void exec_pid_rl_lik(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t mode_acc = a[0];
  const uint32_t ologits = a[1];
  const uint32_t oact_adv = a[2];
  const uint32_t oout_or_odout = a[3];
  const uint32_t odlogits = a[4];
  const uint32_t B = a[5];
  const uint32_t A = a[6];
  const float ent_coef = bits_f(a[7]);
  const float scale = bits_f(a[8]);
  const uint32_t mode = mode_acc & 1u;
  const bool acc = (mode_acc & ACC) != 0u;
  if (B == 0u || A == 0u) return;

  check_range(ologits, static_cast<uint64_t>(B) * A, arena.size(),
              "PID_RL_LIK logits");
  check_range(oact_adv, static_cast<uint64_t>(B) * 2ull, arena.size(),
              "PID_RL_LIK act_adv");
  if (mode == 0u) {
    check_range(oout_or_odout, B, arena.size(), "PID_RL_LIK out");
  } else {
    if (oout_or_odout != NO_BIAS) {
      check_range(oout_or_odout, B, arena.size(), "PID_RL_LIK dout");
    }
    check_range(odlogits, static_cast<uint64_t>(B) * A, arena.size(),
                "PID_RL_LIK dlogits");
  }

  std::vector<float> pi(A);
  std::vector<float> log_pi(A);
  for (uint32_t b = 0u; b < B; ++b) {
    const float act_raw = arena[oact_adv + static_cast<size_t>(b) * 2u + 0u];
    const float adv = arena[oact_adv + static_cast<size_t>(b) * 2u + 1u];
    size_t act = 0u;
    const bool valid = try_round_index(act_raw, A, &act);

    const float *zr = arena.data() + ologits + static_cast<size_t>(b) * A;
    float mx = zr[0];
    if (!std::isnan(mx)) {
      for (uint32_t k = 1u; k < A; ++k) {
        if (std::isnan(zr[k])) {
          mx = zr[k];
          break;
        }
        if (zr[k] > mx) mx = zr[k];
      }
    }
    float H_ent = 0.0f;
    bool nan_row = false;
    if (std::isnan(mx)) {
      nan_row = true;
      std::fill(pi.begin(), pi.end(), mx);
      std::fill(log_pi.begin(), log_pi.end(), mx);
      H_ent = mx;
    } else if (mx == -std::numeric_limits<float>::infinity()) {
      const float uni_p = 1.0f / static_cast<float>(A);
      const float uni_lp = -std::log(static_cast<float>(A));
      std::fill(pi.begin(), pi.end(), uni_p);
      std::fill(log_pi.begin(), log_pi.end(), uni_lp);
      H_ent = -uni_lp;
    } else if (mx == std::numeric_limits<float>::infinity()) {
      uint32_t n_inf = 0u;
      for (uint32_t k = 0u; k < A; ++k) {
        if (zr[k] == mx) ++n_inf;
      }
      const uint32_t denom = std::max<uint32_t>(1u, n_inf);
      const float p_inf = 1.0f / static_cast<float>(denom);
      const float lp_inf = -std::log(static_cast<float>(denom));
      for (uint32_t k = 0u; k < A; ++k) {
        const bool is_pinf = (zr[k] == mx);
        pi[k] = is_pinf ? p_inf : 0.0f;
        log_pi[k] = is_pinf ? lp_inf : -std::numeric_limits<float>::infinity();
      }
      H_ent = -lp_inf;
    } else {
      float s = 0.0f;
      for (uint32_t k = 0u; k < A; ++k) {
        const float e = std::exp(zr[k] - mx);
        pi[k] = e;
        s += e;
      }
      if (!(s > 0.0f) || !std::isfinite(s)) {
        const float uni_p = 1.0f / static_cast<float>(A);
        const float uni_lp = -std::log(static_cast<float>(A));
        std::fill(pi.begin(), pi.end(), uni_p);
        std::fill(log_pi.begin(), log_pi.end(), uni_lp);
        H_ent = -uni_lp;
      } else {
        const float inv_s = 1.0f / s;
        const float log_s = std::log(s);
        for (uint32_t k = 0u; k < A; ++k) {
          pi[k] *= inv_s;
          log_pi[k] = (zr[k] - mx) - log_s;
          if (pi[k] > 0.0f && std::isfinite(log_pi[k])) {
            H_ent -= pi[k] * log_pi[k];
          }
        }
      }
    }

    if (mode == 0u) {
      const float chosen_lp = valid ? log_pi[act] : 0.0f;
      const float loss =
          nan_row ? mx : (scale * (-adv * chosen_lp - ent_coef * H_ent));
      write_or_acc(arena.data(), oout_or_odout + b, loss, acc);
    } else {
      const float dout =
          (oout_or_odout != NO_BIAS) ? arena[oout_or_odout + b] : 1.0f;
      const size_t dz_off =
          static_cast<size_t>(odlogits) + static_cast<size_t>(b) * A;
      for (uint32_t k = 0u; k < A; ++k) {
        if (nan_row) {
          write_or_acc(arena.data(), dz_off + k, mx, acc);
          continue;
        }
        const float oh = (valid && k == act) ? 1.0f : 0.0f;
        const float d_pg = adv * (pi[k] - oh);
        const float d_ent =
            (pi[k] > 0.0f && std::isfinite(log_pi[k]))
                ? (ent_coef * pi[k] * (log_pi[k] + H_ent))
                : 0.0f;
        write_or_acc(arena.data(), dz_off + k, scale * dout * (d_pg + d_ent), acc);
      }
    }
  }
}

/// @brief Execute `PID_BOLD_STEP`: Balloon-Windkessel hemodynamic Euler step forward (`mode=0`) and adjoint VJP (`mode=1`).
/// @param a Push-constant words `[mode|ACC, os_in, os_out, od_in, N, bits(dt), bits(kappa), bits(gamma_bw), bits(tau), bits(alpha_bw), bits(E0), bits(V0)]`.
/// @param arena Shared float32 `sim` arena buffer.
/// @throws std::out_of_range If `(5, N)` state or gradient buffers exceed @p arena.
void exec_pid_bold_step(const uint32_t *a, std::vector<float> &arena) {
  const uint32_t mode_acc = a[0];
  const uint32_t os_in = a[1];
  const uint32_t os_out = a[2];
  const uint32_t od_in = a[3];
  const uint32_t N = a[4];
  const float dt_step = bits_f(a[5]);
  const float kappa = bits_f(a[6]);
  const float gamma_bw = bits_f(a[7]);
  const float tau = bits_f(a[8]);
  const float alpha_bw = bits_f(a[9]);
  const float E0 = bits_f(a[10]);
  const float V0 = bits_f(a[11]);
  const uint32_t mode = mode_acc & 1u;
  const bool acc = (mode_acc & ACC) != 0u;
  if (N == 0u) return;

  const uint64_t sz = static_cast<uint64_t>(N) * 5ull;
  check_range(os_in, sz, arena.size(), "PID_BOLD_STEP s_in");
  check_range(os_out, sz, arena.size(), "PID_BOLD_STEP s_out");
  if (mode == 1u) check_range(od_in, sz, arena.size(), "PID_BOLD_STEP d_in");

  const float inv_alpha = 1.0f / alpha_bw;
  const float inv_tau = 1.0f / tau;
  const float inv_E0 = 1.0f / E0;
  const float log_1mE0 = std::log1p(-E0);
  const float k1 = 7.0f * E0;
  const float k2 = 2.0f;
  const float k3 = 2.0f * E0 - 0.2f;

  for (uint32_t i = 0u; i < N; ++i) {
    // SoA (5, N) input layout: neural drive x, vasodilatory signal s, inflow f_v, volume v, deoxy-Hb q.
    const float x = arena[os_in + 0u * N + i];
    const float s = arena[os_in + 1u * N + i];
    const float f_v = arena[os_in + 2u * N + i];
    const float v = arena[os_in + 3u * N + i];
    const float q = arena[os_in + 4u * N + i];

    const float fp = pos_floor_f32(f_v);
    const float vp = pos_floor_f32(v);
    // Clamp exp exponents to [-60, 60] to prevent float32 overflow/underflow in O2 extraction and outflow.
    const float rho_arg = log_1mE0 / fp;
    const float rho_clipped = std::min(60.0f, std::max(-60.0f, rho_arg));
    const float exp_rho = std::exp(rho_clipped);
    const float rho_e = 1.0f - exp_rho;
    const float vout_arg = std::log(vp) * inv_alpha;
    const float vout_clipped = std::min(60.0f, std::max(-60.0f, vout_arg));
    const float v_out = std::exp(vout_clipped);

    const float dv_dt = (fp - v_out) * inv_tau;
    const float v_n = v + dt_step * dv_dt;
    const float v_np = pos_floor_f32(v_n);
    const float dq_dt = (fp * rho_e * inv_E0 - v_out * q / vp) * inv_tau;
    const float q_n = q + dt_step * dq_dt;

    if (mode == 0u) {
      const float ds_dt = x - kappa * s - gamma_bw * (f_v - 1.0f);
      const float df_dt = s;
      const float s_n = s + dt_step * ds_dt;
      const float f_n = f_v + dt_step * df_dt;
      const float y_bold =
          V0 * (k1 * (1.0f - q_n) + k2 * (1.0f - q_n / v_np) + k3 * (1.0f - v_n));
      write_or_acc(arena.data(), os_out + 0u * N + i, s_n, acc);
      write_or_acc(arena.data(), os_out + 1u * N + i, f_n, acc);
      write_or_acc(arena.data(), os_out + 2u * N + i, v_n, acc);
      write_or_acc(arena.data(), os_out + 3u * N + i, q_n, acc);
      write_or_acc(arena.data(), os_out + 4u * N + i, y_bold, acc);
    } else {
      // Adjoint propagation from outputs [s_n, f_n, v_n, q_n, y_bold] back to [x, s, f_v, v, q].
      const float g_sn = arena[os_out + 0u * N + i];
      const float g_fn = arena[os_out + 1u * N + i];
      float g_vn = arena[os_out + 2u * N + i];
      float g_qn = arena[os_out + 3u * N + i];
      const float g_y = arena[os_out + 4u * N + i];

      const float d_vnp = pos_floor_grad_f32(v_n);
      g_qn += g_y * V0 * (-k1 - k2 / v_np);
      g_vn += g_y * V0 * (k2 * (q_n / (v_np * v_np)) * d_vnp - k3);

      const float a_s = dt_step * g_sn;
      const float a_f = dt_step * g_fn;
      const float a_v = dt_step * g_vn * inv_tau;
      const float a_q = dt_step * g_qn * inv_tau;

      const float g_x = a_s;
      const float g_s = g_sn - kappa * a_s + a_f;
      float g_f = g_fn - gamma_bw * a_s;
      float g_v = g_vn;
      const float g_q = g_qn - a_q * (v_out / vp);

      // Zero subgradients when exp arguments hit the [-60, 60] clamp boundaries.
      const float g_rho = a_q * fp * inv_E0;
      const float rho_active =
          (rho_arg > -60.0f && rho_arg < 60.0f) ? 1.0f : 0.0f;
      const float g_fp =
          a_v + a_q * rho_e * inv_E0 +
          g_rho * (exp_rho * log_1mE0 / (fp * fp)) * rho_active;

      const float g_vout = -a_v - a_q * (q / vp);
      const float vout_active =
          (vout_arg > -60.0f && vout_arg < 60.0f) ? 1.0f : 0.0f;
      const float g_vp = a_q * (v_out * q / (vp * vp)) +
                         g_vout * (v_out * inv_alpha / vp) * vout_active;

      g_f += g_fp * pos_floor_grad_f32(f_v);
      g_v += g_vp * pos_floor_grad_f32(v);

      write_or_acc(arena.data(), od_in + 0u * N + i, g_x, acc);
      write_or_acc(arena.data(), od_in + 1u * N + i, g_s, acc);
      write_or_acc(arena.data(), od_in + 2u * N + i, g_f, acc);
      write_or_acc(arena.data(), od_in + 3u * N + i, g_v, acc);
      write_or_acc(arena.data(), od_in + 4u * N + i, g_q, acc);
    }
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// DlTensor
// ---------------------------------------------------------------------------

/// @brief Construct a tensor descriptor pointing to a contiguous slice in the `sim` arena.
DlTensor::DlTensor(uint32_t off, std::vector<int64_t> shape, bool rg,
                   std::string name) {
  auto st = std::make_shared<State>();
  st->off = off;
  st->size = prod_shape(shape);
  st->shape = std::move(shape);
  st->rg = rg;
  st->name = std::move(name);
  state_ = std::move(st);
}

/// @brief Return the tensor shape vector (or an empty vector if invalid).
const std::vector<int64_t> &DlTensor::shape() const {
  static const std::vector<int64_t> kEmpty;
  return state_ ? state_->shape : kEmpty;
}

/// @brief Return the tensor name (or an empty string if invalid).
const std::string &DlTensor::name() const {
  static const std::string kEmpty;
  return state_ ? state_->name : kEmpty;
}

/// @brief Update the tensor shape after verifying the total element count matches `size()`.
void DlTensor::set_shape(std::vector<int64_t> shape) {
  if (!state_) return;
  const size_t sz = prod_shape(shape);
  if (sz != state_->size) {
    throw std::invalid_argument("DlTensor::set_shape: element count mismatch");
  }
  state_->shape = std::move(shape);
}

// ---------------------------------------------------------------------------
// DlTape
// ---------------------------------------------------------------------------

/// @brief Expand `pre + n_iter * iter_cmds + post` while invoking per-iteration patch hooks.
std::vector<Cmd> DlTape::expand() const {
  std::vector<Cmd> out;
  out.reserve(n_cmds());
  out.insert(out.end(), pre.begin(), pre.end());
  for (uint32_t k = 0u; k < n_iter; ++k) {
    for (const Cmd &c : iter_cmds) {
      if (!c.patch) {
        out.push_back(c);
      } else {
        std::array<uint32_t, MAX_ARGS> patched = c.args;
        c.patch(k, patched);
        out.emplace_back(c.pid, patched, c.total);
      }
    }
  }
  out.insert(out.end(), post.begin(), post.end());
  return out;
}

/// @brief Compute total command count across `pre`, `n_iter * iter_cmds`, and `post`.
size_t DlTape::n_cmds() const noexcept {
  return pre.size() + static_cast<size_t>(n_iter) * iter_cmds.size() +
         post.size();
}

// ---------------------------------------------------------------------------
// run_dl_tape_cpu
// ---------------------------------------------------------------------------

/// @brief Execute a packed 20-op command tape on the CPU using C++17 kernels and CBLAS/Accelerate dispatch.
DlCpuResult run_dl_tape_cpu(const float *static_data, size_t static_len,
                            const float *sim_init, size_t sim_init_len,
                            const uint32_t *meta, size_t n_cmds,
                            const uint32_t *pc, uint32_t sim_total,
                            uint32_t mf_total, uint32_t out_total,
                            uint32_t n_iter) {
  (void)n_iter;
  if (n_cmds > 0u && (meta == nullptr || pc == nullptr)) {
    throw std::invalid_argument("run_dl_tape_cpu: null meta or pc buffer");
  }
  if (static_len > 0u && static_data == nullptr) {
    throw std::invalid_argument("run_dl_tape_cpu: null static_data buffer");
  }
  if (sim_init_len > 0u && sim_init == nullptr) {
    throw std::invalid_argument("run_dl_tape_cpu: null sim_init buffer");
  }
  const uint32_t eff_sim = std::max<uint32_t>(1u, sim_total);
  const uint32_t eff_mf = std::max<uint32_t>(1u, mf_total);
  const uint32_t eff_out = std::max<uint32_t>(1u, out_total);
  if (sim_init_len > static_cast<size_t>(eff_sim)) {
    throw std::invalid_argument("run_dl_tape_cpu: sim_total < sim_init_len");
  }

  DlCpuResult res;
  res.device_used = "cpu";
  // Report cpp-blas when tvb_linalg is compiled with CBLAS/Accelerate dispatch for large GEMMs.
  res.device_name =
      tvb::cde::linalg::has_cblas_dispatch() ? "cpp-blas" : "cpp-cpu";
  res.arena.assign(eff_sim, 0.0f);
  if (sim_init_len > 0u) {
    std::memcpy(res.arena.data(), sim_init, sim_init_len * sizeof(float));
  }
  std::vector<float> mf(eff_mf, 0.0f);
  res.out.assign(eff_out, 0.0f);

  for (size_t i = 0u; i < n_cmds; ++i) {
    const uint32_t pid = meta[i * 4u + 0u];
    const uint32_t *a = pc + i * PC_WORDS;
    switch (pid) {
      case PID_UN:
        exec_pid_un(a, res.arena);
        break;
      case PID_BIN:
        exec_pid_bin(a, res.arena);
        break;
      case PID_LN:
        exec_pid_ln(a, res.arena);
        break;
      case PID_LN_BWD:
        exec_pid_ln_bwd(a, res.arena);
        break;
      case PID_SMAX:
        exec_pid_smax(a, res.arena);
        break;
      case PID_GEMM:
        exec_pid_gemm(a, res.arena);
        break;
      case PID_ROPE:
        exec_pid_rope(a, res.arena);
        break;
      case PID_XFER_EMB:
        exec_pid_xfer_emb(a, static_data, static_len, res.arena, res.out);
        break;
      case PID_XENT:
        exec_pid_xent(a, res.arena);
        break;
      case PID_RED_AXIS:
        exec_pid_red_axis(a, res.arena);
        break;
      case PID_TRANSPOSE:
        exec_pid_transpose(a, res.arena);
        break;
      case PID_ADAMW:
        exec_pid_adamw(a, res.arena, mf);
        break;
      case PID_CONV2D_3X3:
        exec_pid_conv2d_3x3(a, res.arena);
        break;
      case PID_MAXPOOL2D_2X2:
        exec_pid_maxpool2d_2x2(a, res.arena);
        break;
      case PID_FOVEA_POLAR:
        exec_pid_fovea_polar(a, res.arena);
        break;
      case PID_CONN_KL:
        exec_pid_conn_kl(a, res.arena);
        break;
      case PID_HAZARD_NLL:
        exec_pid_hazard_nll(a, res.arena);
        break;
      case PID_EXPECTED_RT:
        exec_pid_expected_rt(a, res.arena);
        break;
      case PID_RL_LIK:
        exec_pid_rl_lik(a, res.arena);
        break;
      case PID_BOLD_STEP:
        exec_pid_bold_step(a, res.arena);
        break;
      default:
        throw std::invalid_argument("run_dl_tape_cpu: unknown pipeline id " +
                                    std::to_string(pid));
    }
  }
  return res;
}

/// @brief Pack and execute a compiled `DlTape` on the CPU.
DlCpuResult run_dl_tape_cpu(const DlTape &tape) {
  const std::vector<Cmd> cmds = tape.expand();
  const PackedCmds packed = pack_cmds(cmds);
  const uint32_t sim_tot = std::max<uint32_t>(1u, tape.sim_total);
  const uint32_t mf_tot = std::max<uint32_t>(1u, tape.mf_total);
  const uint32_t out_tot = std::max<uint32_t>(1u, tape.out_total);
  return run_dl_tape_cpu(
      tape.static_data.empty() ? nullptr : tape.static_data.data(),
      tape.static_data.size(),
      tape.sim_init.empty() ? nullptr : tape.sim_init.data(),
      tape.sim_init.size(),
      packed.meta.empty() ? nullptr : packed.meta.data(), packed.n_cmds,
      packed.pc.empty() ? nullptr : packed.pc.data(), sim_tot, mf_tot, out_tot,
      tape.n_iter);
}

// ---------------------------------------------------------------------------
// DlGraph
// ---------------------------------------------------------------------------

/// @brief Bump-allocate `n` float32 words in the `sim` arena, aligned up to 4-word boundaries.
/// @param n Number of float32 elements requested.
/// @return Starting word offset in `sim`.
/// @throws std::overflow_error If alignment or total arena size overflows `uint32_t`.
uint32_t DlGraph::alloc_(size_t n) {
  const uint32_t off = cur_;
  // Guard n + 3 and cur_ + aligned against uint32_t wraparound.
  if (n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - 3u) {
    throw std::overflow_error("DlGraph: arena offset overflow");
  }
  const uint64_t aligned = (static_cast<uint64_t>(n) + 3ull) & ~3ull;
  if (static_cast<uint64_t>(cur_) + aligned >
      static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    throw std::overflow_error("DlGraph: arena offset overflow");
  }
  cur_ += static_cast<uint32_t>(aligned);
  return off;
}

/// @brief Record a copy-on-write boxed offset for a tensor needed during backward VJP emission.
/// @param t Tensor whose forward contents must remain intact until its VJP runs.
/// @return Shared offset box updated by @ref prepare_inplace_write_ if @p t is overwritten.
std::shared_ptr<uint32_t> DlGraph::save_for_bwd_(const DlTensor &t) {
  auto box = std::make_shared<uint32_t>(t.off());
  if (t.size() > 0u) {
    const uint32_t sz = checked_u32(t.size(), "save_for_bwd");
    BwdRef ref;
    ref.orig_lo = t.off();
    ref.orig_hi = checked_u32(static_cast<uint64_t>(t.off()) + sz, "save_for_bwd");
    ref.box = box;
    bwd_refs_.push_back(std::move(ref));
  }
  return box;
}

/// @brief Snapshot any saved backward references overlapping @p t before an in-place write.
/// @param t Destination tensor about to be overwritten in place.
/// @throws std::overflow_error If tensor bounds or snapshot allocation overflow `uint32_t`.
void DlGraph::prepare_inplace_write_(const DlTensor &t) {
  if (t.size() == 0u) return;
  const uint32_t sz = checked_u32(t.size(), "prepare_inplace_write");
  const uint32_t w_lo = t.off();
  const uint32_t w_hi =
      checked_u32(static_cast<uint64_t>(t.off()) + sz, "prepare_inplace_write");
  std::map<std::pair<uint32_t, uint32_t>, uint32_t> snaps;
  for (BwdRef &entry : bwd_refs_) {
    const uint32_t lo = entry.orig_lo;
    const uint32_t hi = entry.orig_hi;
    // Skip entries already snapshotted or disjoint from [w_lo, w_hi).
    if (*entry.box != lo || w_hi <= lo || hi <= w_lo) continue;
    const std::pair<uint32_t, uint32_t> key(lo, hi);
    auto it = snaps.find(key);
    uint32_t snap_off = 0u;
    if (it == snaps.end()) {
      const uint32_t sz = hi - lo;
      snap_off = alloc_(sz);
      emit_(PID_XFER_EMB, {X_SIM_TO_SIM, lo, 0u, snap_off, sz}, sz);
      snaps[key] = snap_off;
    } else {
      snap_off = it->second;
    }
    // Redirect all closures holding this box to the preserved snapshot slice.
    *entry.box = snap_off;
    entry.orig_lo = snap_off;
    entry.orig_hi = snap_off + (hi - lo);
  }
}

/// @brief Append a command to the recorded tape from an initializer-list argument tuple.
void DlGraph::emit_(uint32_t pid, std::initializer_list<uint32_t> args,
                    uint32_t total, Cmd::PatchFn patch) {
  cmds_.emplace_back(pid, args, total, std::move(patch));
}

/// @brief Append a command to the recorded tape from a vector argument tuple.
void DlGraph::emit_(uint32_t pid, const std::vector<uint32_t> &args,
                    uint32_t total, Cmd::PatchFn patch) {
  cmds_.emplace_back(pid, args, total, std::move(patch));
}

/// @brief Emit a zero-fill command over `sim[off : off + n]`.
void DlGraph::zero(uint32_t off, uint32_t n) {
  if (n > 0u) {
    emit_(PID_UN, {off, off, n, U_AFFINE, fbits(0.0f), fbits(0.0f)}, n);
  }
}

/// @brief Emit a constant fill command over `sim[off : off + n]`.
void DlGraph::fill(uint32_t off, uint32_t n, float val) {
  if (n > 0u) {
    emit_(PID_UN, {off, off, n, U_AFFINE, fbits(0.0f), fbits(val)}, n);
  }
}

/// @brief Emit a `PID_GEMM` command with padded 8x8 tile work-item count.
void DlGraph::gemm_(uint32_t oa, uint32_t ob, uint32_t oc, uint32_t M,
                    uint32_t N, uint32_t K, uint32_t batch, uint32_t fl,
                    float alpha) {
  emit_(PID_GEMM, {oa, ob, oc, M, N, K, batch, fl, fbits(alpha)},
        gemm_total_words(batch, M, N));
}

/// @brief Emit an accumulating scaled copy `dst += alpha * src` via `PID_UN`.
void DlGraph::acc_copy_(uint32_t src_off, uint32_t dst_off, size_t n,
                        float alpha) {
  if (n > 0u) {
    const uint32_t nu = checked_u32(n, "acc_copy");
    emit_(PID_UN,
          {src_off, dst_off, nu, U_AFFINE | ACC, fbits(alpha), fbits(0.0f)},
          nu);
  }
}

/// @brief Return or lazily allocate the gradient tensor handle for @p t.
DlTensor DlGraph::g_(const DlTensor &t) {
  if (!t.has_grad()) {
    DlTensor gt(alloc_(t.size()), t.shape(), false, t.name() + ".g");
    const_cast<DlTensor &>(t).set_grad(gt);
  }
  return t.grad();
}

/// @brief Accumulate a gradient tensor @p src into @p dst, reducing leading broadcast axes when `dst.size() < n`.
void DlGraph::emit_bcast_acc_(const DlTensor &src, const DlTensor &dst,
                              size_t n, float alpha) {
  if (dst.size() == n) {
    acc_copy_(src.off(), dst.off(), n, alpha);
  } else if (dst.size() > 0u && n % dst.size() == 0u) {
    // Collapse the leading (n / dst.size()) broadcast prefix into dst via accumulating PID_RED_AXIS.
    const uint32_t axis_len = checked_u32(n / dst.size(), "emit_bcast_acc axis");
    const uint32_t dsz = checked_u32(dst.size(), "emit_bcast_acc dst");
    emit_(PID_RED_AXIS,
          {src.off(), dst.off(), 1u, axis_len, dsz, 1u, fbits(alpha)}, dsz);
  } else {
    throw std::invalid_argument("Cannot reduce gradient into target shape");
  }
}

/// @brief Register a differentiable parameter tensor before `seal()`.
DlTensor DlGraph::param(const std::string &name,
                        const std::vector<int64_t> &shape,
                        const std::vector<float> &init) {
  if (P_.has_value()) {
    throw std::runtime_error("params must precede seal()");
  }
  const size_t sz = prod_shape(shape);
  if (init.size() != sz) {
    throw std::invalid_argument("param init size != shape size");
  }
  DlTensor t(alloc_(sz), shape, true, name);
  params_.push_back(t);
  init_.emplace_back(t.off(), init);
  return t;
}

/// @brief Freeze parameter declarations and allocate the contiguous gradient segment `[P, 2*P)`.
void DlGraph::seal() {
  if (P_.has_value()) return;
  // Ensure [0, P) and [P, 2*P) together fit in uint32_t arena offsets.
  if (static_cast<uint64_t>(cur_) * 2ull >
      static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
    throw std::overflow_error("DlGraph::seal: arena offset overflow");
  }
  P_ = cur_;
  cur_ += *P_;
  for (DlTensor &p : params_) {
    DlTensor gp(p.off() + *P_, p.shape(), false, p.name() + ".g");
    p.set_grad(gp);
  }
}

/// @brief Allocate an activation or scratch tensor in the `sim` arena after `seal()`.
DlTensor DlGraph::tensor(const std::vector<int64_t> &shape,
                         const std::string &name, bool rg) {
  if (!P_.has_value()) {
    throw std::runtime_error("seal() must be called before allocating tensors");
  }
  return DlTensor(alloc_(prod_shape(shape)), shape, rg, name);
}

/// @brief Register a per-iteration static input tensor loaded via `X_STATIC_TO_SIM`.
DlTensor DlGraph::data(const std::string &name,
                       const std::vector<int64_t> &shape) {
  DlTensor t = tensor(shape, name, false);
  const uint32_t off = data_block_;
  const uint32_t sz = checked_u32(t.size(), "data");
  data_block_ = checked_u32(static_cast<uint64_t>(data_block_) + sz, "data");
  data_tensors_.emplace_back(t, off);
  data_cmd_offsets_.emplace_back(cmds_.size(), off);
  emit_(PID_XFER_EMB, {X_STATIC_TO_SIM, off, 0u, t.off(), sz}, sz);
  return t;
}

/// @brief Lock per-iteration static block stride and attach iteration-offset patch hooks to `data()` transfers.
void DlGraph::finalize_data() {
  blk_stride_ = data_block_;
  const uint32_t stride = blk_stride_;
  for (const auto &entry : data_cmd_offsets_) {
    const size_t cmd_idx = entry.first;
    const uint32_t off = entry.second;
    if (cmd_idx < cmds_.size()) {
      cmds_[cmd_idx].patch =
          [off, stride](uint32_t k, std::array<uint32_t, MAX_ARGS> &a) {
            const uint64_t src_off =
                static_cast<uint64_t>(off) +
                static_cast<uint64_t>(k) * static_cast<uint64_t>(stride);
            a[1] = checked_u32(src_off, "finalize_data patch");
          };
    }
  }
}

/// @brief Create a zero-copy differentiable slice view into `t` at `elem_off`.
DlTensor DlGraph::view(const DlTensor &t, size_t elem_off,
                       const std::vector<int64_t> &shape) {
  const size_t v_sz = prod_shape(shape);
  if (elem_off > t.size() || v_sz > t.size() - elem_off ||
      elem_off >
          static_cast<size_t>(std::numeric_limits<uint32_t>::max() - t.off())) {
    throw std::out_of_range("DlGraph::view out of bounds");
  }
  DlTensor v(t.off() + static_cast<uint32_t>(elem_off), shape, t.rg(),
             t.name() + ".view");
  if (t.rg()) {
    nodes_.emplace_back(v, [t, v, elem_off](DlGraph &g) {
      g.acc_copy_(v.grad().off(), g.g_(t).off() + static_cast<uint32_t>(elem_off),
                  v.size());
    });
  }
  return v;
}

/// @brief Concatenate flattened tensors contiguously into a single `sim` tensor.
DlTensor DlGraph::concat(const std::vector<DlTensor> &tensors,
                         std::optional<std::vector<int64_t>> shape,
                         const std::string &name) {
  size_t total_elems = 0u;
  bool any_rg = false;
  for (const DlTensor &t : tensors) {
    if (t.size() > std::numeric_limits<size_t>::max() - total_elems) {
      throw std::overflow_error("DlGraph::concat total size overflow");
    }
    total_elems += t.size();
    any_rg = any_rg || t.rg();
  }
  if (total_elems > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
    throw std::overflow_error("DlGraph::concat shape dimension overflow");
  }
  std::vector<int64_t> out_shape =
      shape.has_value() ? *shape
                        : std::vector<int64_t>{static_cast<int64_t>(total_elems)};
  DlTensor out = tensor(out_shape, name, any_rg);
  if (out.size() != total_elems) {
    throw std::invalid_argument("DlGraph::concat target shape size mismatch");
  }
  uint32_t off = 0u;
  std::vector<uint32_t> offsets;
  offsets.reserve(tensors.size());
  for (const DlTensor &t : tensors) {
    const uint32_t sz = checked_u32(t.size(), "concat");
    const uint32_t dst_off =
        checked_u32(static_cast<uint64_t>(out.off()) + off, "concat");
    emit_(PID_XFER_EMB, {X_SIM_TO_SIM, t.off(), 0u, dst_off, sz}, sz);
    offsets.push_back(off);
    off = checked_u32(static_cast<uint64_t>(off) + sz, "concat");
  }
  nodes_.emplace_back(out, [out, tensors, offsets](DlGraph &g) {
    const DlTensor dy = out.grad();
    for (size_t i = 0u; i < tensors.size(); ++i) {
      if (tensors[i].rg()) {
        g.acc_copy_(dy.off() + offsets[i], g.g_(tensors[i]).off(),
                    tensors[i].size());
      }
    }
  });
  return out;
}

/// @brief Emit a `PID_UN` unary operation and register its reverse-mode VJP closure.
DlTensor DlGraph::unary(const DlTensor &x, uint32_t uop, float alpha,
                        float beta, const std::string &name) {
  DlTensor y = tensor(x.shape(), name, x.rg());
  const uint32_t n = checked_u32(x.size(), "unary");
  emit_(PID_UN, {x.off(), y.off(), n, uop, fbits(alpha), fbits(beta)}, n);
  auto x_ref = x.rg() ? save_for_bwd_(x) : std::make_shared<uint32_t>(x.off());
  auto y_ref = x.rg() ? save_for_bwd_(y) : std::make_shared<uint32_t>(y.off());

  nodes_.emplace_back(y, [x, y, uop, alpha, n, x_ref, y_ref](DlGraph &g) {
    if (!x.rg()) return;
    const DlTensor dx = g.g_(x);
    const DlTensor dy = y.grad();
    const uint32_t xo = *x_ref;
    const uint32_t yo = *y_ref;
    switch (uop) {
      case U_AFFINE:
        if (alpha != 0.0f) g.acc_copy_(dy.off(), dx.off(), n, alpha);
        break;
      // U_TANH, U_SIGMOID, U_EXP, U_SQRT differentiate from saved output y; remaining ops differentiate from saved input x.
      case U_TANH:
        g.emit_(PID_BIN, {dy.off(), yo, dx.off(), n, B_TANH_BWD | ACC, n, fbits(1.0f), n}, n);
        break;
      case U_RELU:
        g.emit_(PID_BIN, {dy.off(), xo, dx.off(), n, B_RELU_BWD | ACC, n, fbits(1.0f), n}, n);
        break;
      case U_GELU:
        g.emit_(PID_BIN, {dy.off(), xo, dx.off(), n, B_GELU_BWD | ACC, n, fbits(1.0f), n}, n);
        break;
      case U_SIGMOID:
        g.emit_(PID_BIN, {dy.off(), yo, dx.off(), n, B_SIG_BWD | ACC, n, fbits(1.0f), n}, n);
        break;
      case U_SILU:
        g.emit_(PID_BIN, {dy.off(), xo, dx.off(), n, B_SILU_BWD | ACC, n, fbits(1.0f), n}, n);
        break;
      case U_SOFTPLUS:
        g.emit_(PID_BIN, {dy.off(), xo, dx.off(), n, B_SOFTPLUS_BWD | ACC, n, fbits(1.0f), n}, n);
        break;
      case U_EXP:
        g.emit_(PID_BIN, {dy.off(), yo, dx.off(), n, B_MUL | ACC, n, fbits(1.0f), n}, n);
        break;
      case U_LOG:
        g.emit_(PID_BIN, {dy.off(), xo, dx.off(), n, B_DIV | ACC, n, fbits(1.0f), n}, n);
        break;
      case U_SQUARE:
        g.emit_(PID_BIN, {dy.off(), xo, dx.off(), n, B_MUL | ACC, n, fbits(2.0f), n}, n);
        break;
      case U_SQRT:
        g.emit_(PID_BIN, {dy.off(), yo, dx.off(), n, B_DIV | ACC, n, fbits(0.5f), n}, n);
        break;
      default:
        throw std::invalid_argument("Unsupported unary op");
    }
  });
  return y;
}

/// @brief Apply a named unary sub-op (`"tanh"`, `"relu"`, `"gelu"`, etc.).
DlTensor DlGraph::unary(const DlTensor &x, const std::string &op, float alpha,
                        float beta, const std::string &name) {
  return unary(x, parse_u_op(op), alpha, beta, name);
}

/// @brief Apply a named activation (`"tanh"`, `"relu"`, `"gelu"`, `"sigmoid"`, `"silu"`, `"softplus"`).
DlTensor DlGraph::act(const DlTensor &x, const std::string &kind,
                      const std::string &name) {
  if (kind == "tanh" || kind == "relu" || kind == "gelu" ||
      kind == "sigmoid" || kind == "silu" || kind == "softplus") {
    return unary(x, parse_u_op(kind), 1.0f, 0.0f, name);
  }
  throw std::invalid_argument("Unknown activation: " + kind);
}

/// @brief Scale tensor `a` by scalar `alpha`.
DlTensor DlGraph::scale(const DlTensor &a, float alpha,
                        const std::string &name) {
  return unary(a, U_AFFINE, alpha, 0.0f, name);
}

/// @brief Compute elementwise `exp(x)`.
DlTensor DlGraph::exp(const DlTensor &x, const std::string &name) {
  return unary(x, U_EXP, 1.0f, 0.0f, name);
}

/// @brief Compute elementwise `log(x)`.
DlTensor DlGraph::log(const DlTensor &x, const std::string &name) {
  return unary(x, U_LOG, 1.0f, 0.0f, name);
}

/// @brief Compute elementwise `x * x`.
DlTensor DlGraph::square(const DlTensor &x, const std::string &name) {
  return unary(x, U_SQUARE, 1.0f, 0.0f, name);
}

/// @brief Compute elementwise `sqrt(x)`.
DlTensor DlGraph::sqrt(const DlTensor &x, const std::string &name) {
  return unary(x, U_SQRT, 1.0f, 0.0f, name);
}

/// @brief Emit a `PID_BIN` elementwise binary op with trailing-suffix broadcast and reverse-mode VJP.
DlTensor DlGraph::binary(const DlTensor &a, const DlTensor &b, uint32_t bop,
                         float alpha, const std::string &name) {
  const std::vector<int64_t> out_shape = broadcast_shapes_np(a.shape(), b.shape());
  const size_t n = prod_shape(out_shape);
  const std::vector<int64_t> &big_shape =
      (a.size() >= b.size()) ? a.shape() : b.shape();
  const std::vector<int64_t> &small_shape =
      (a.size() >= b.size()) ? b.shape() : a.shape();
  size_t trim_start = 0u;
  while (trim_start < small_shape.size() && small_shape[trim_start] == 1) {
    ++trim_start;
  }
  const size_t trimmed_len = small_shape.size() - trim_start;
  // PID_BIN uses modulo indexing (i % na / i % nb), which requires the smaller shape (after stripping leading 1s)
  // to match a contiguous trailing suffix of the larger shape.
  bool suffix_ok = (n == std::max(a.size(), b.size())) &&
                   (a.size() > 0u && n % a.size() == 0u) &&
                   (b.size() > 0u && n % b.size() == 0u);
  if (suffix_ok && trimmed_len > 0u) {
    if (big_shape.size() < trimmed_len) {
      suffix_ok = false;
    } else {
      const size_t off = big_shape.size() - trimmed_len;
      for (size_t i = 0u; i < trimmed_len; ++i) {
        if (big_shape[off + i] != small_shape[trim_start + i]) {
          suffix_ok = false;
          break;
        }
      }
    }
  }
  if (!suffix_ok) {
    throw std::invalid_argument(
        "Incompatible broadcast shapes (expected trailing suffix broadcast)");
  }

  DlTensor c = tensor(out_shape, name, a.rg() || b.rg());
  const uint32_t nu = checked_u32(n, "binary");
  const uint32_t na = checked_u32(a.size(), "binary");
  const uint32_t nb = checked_u32(b.size(), "binary");
  emit_(PID_BIN, {a.off(), b.off(), c.off(), nu, bop, nb, fbits(alpha), na}, nu);

  auto a_ref = ((bop == B_MUL || bop == B_DIV) && b.rg())
                   ? save_for_bwd_(a)
                   : std::make_shared<uint32_t>(a.off());
  auto b_ref = ((bop == B_MUL && a.rg()) || (bop == B_DIV && (a.rg() || b.rg())))
                   ? save_for_bwd_(b)
                   : std::make_shared<uint32_t>(b.off());

  nodes_.emplace_back(
      c, [a, b, c, out_shape, n, nu, na, nb, bop, alpha, name, a_ref, b_ref](DlGraph &g) {
        const DlTensor dc = c.grad();
        const uint32_t ao = *a_ref;
        const uint32_t bo = *b_ref;
        if (bop == B_ADD) {
          if (a.rg()) g.emit_bcast_acc_(dc, g.g_(a), n, 1.0f);
          if (b.rg()) g.emit_bcast_acc_(dc, g.g_(b), n, alpha);
        } else if (bop == B_SUB) {
          if (a.rg()) g.emit_bcast_acc_(dc, g.g_(a), n, 1.0f);
          if (b.rg()) g.emit_bcast_acc_(dc, g.g_(b), n, -alpha);
        } else if (bop == B_MUL) {
          if (a.rg()) {
            if (a.size() == n) {
              g.emit_(PID_BIN, {dc.off(), bo, g.g_(a).off(), nu, B_MUL | ACC, nb, fbits(alpha), nu}, nu);
            } else {
              DlTensor tmp = g.tensor(out_shape, name + ".da");
              g.emit_(PID_BIN, {dc.off(), bo, tmp.off(), nu, B_MUL, nb, fbits(alpha), nu}, nu);
              g.emit_bcast_acc_(tmp, g.g_(a), n, 1.0f);
            }
          }
          if (b.rg()) {
            if (b.size() == n) {
              g.emit_(PID_BIN, {dc.off(), ao, g.g_(b).off(), nu, B_MUL | ACC, na, fbits(alpha), nu}, nu);
            } else {
              DlTensor tmp = g.tensor(out_shape, name + ".db");
              g.emit_(PID_BIN, {dc.off(), ao, tmp.off(), nu, B_MUL, na, fbits(alpha), nu}, nu);
              g.emit_bcast_acc_(tmp, g.g_(b), n, 1.0f);
            }
          }
        } else if (bop == B_DIV) {
          if (a.rg()) {
            if (a.size() == n) {
              g.emit_(PID_BIN, {dc.off(), bo, g.g_(a).off(), nu, B_DIV | ACC, nb, fbits(alpha), nu}, nu);
            } else {
              DlTensor tmp = g.tensor(out_shape, name + ".da");
              g.emit_(PID_BIN, {dc.off(), bo, tmp.off(), nu, B_DIV, nb, fbits(alpha), nu}, nu);
              g.emit_bcast_acc_(tmp, g.g_(a), n, 1.0f);
            }
          }
          if (b.rg()) {
            DlTensor dc_a = g.tensor(out_shape, name + ".dca");
            g.emit_(PID_BIN, {dc.off(), ao, dc_a.off(), nu, B_MUL, na, fbits(-alpha), nu}, nu);
            DlTensor b2 = g.tensor(b.shape(), name + ".b2");
            g.emit_(PID_UN, {bo, b2.off(), nb, U_SQUARE, 0u, 0u}, nb);
            if (b.size() == n) {
              g.emit_(PID_BIN, {dc_a.off(), b2.off(), g.g_(b).off(), nu, B_DIV | ACC, nb, fbits(1.0f), nu}, nu);
            } else {
              DlTensor tmp = g.tensor(out_shape, name + ".db");
              g.emit_(PID_BIN, {dc_a.off(), b2.off(), tmp.off(), nu, B_DIV, nb, fbits(1.0f), nu}, nu);
              g.emit_bcast_acc_(tmp, g.g_(b), n, 1.0f);
            }
          }
        } else {
          throw std::invalid_argument("Unsupported binary op");
        }
      });
  return c;
}

/// @brief Apply a named binary sub-op (`"add"`, `"sub"`, `"mul"`, `"div"`).
DlTensor DlGraph::binary(const DlTensor &a, const DlTensor &b,
                         const std::string &op, float alpha,
                         const std::string &name) {
  return binary(a, b, parse_b_op(op), alpha, name);
}

/// @brief Compute elementwise `a + alpha * b`.
DlTensor DlGraph::add(const DlTensor &a, const DlTensor &b, float alpha,
                      const std::string &name) {
  return binary(a, b, B_ADD, alpha, name);
}

/// @brief Compute elementwise `a - alpha * b`.
DlTensor DlGraph::sub(const DlTensor &a, const DlTensor &b, float alpha,
                      const std::string &name) {
  return binary(a, b, B_SUB, alpha, name);
}

/// @brief Compute elementwise `alpha * a * b`.
DlTensor DlGraph::mul(const DlTensor &a, const DlTensor &b, float alpha,
                      const std::string &name) {
  return binary(a, b, B_MUL, alpha, name);
}

/// @brief Compute elementwise `alpha * a / b`.
DlTensor DlGraph::div(const DlTensor &a, const DlTensor &b, float alpha,
                      const std::string &name) {
  return binary(a, b, B_DIV, alpha, name);
}

/// @brief Emit batched matrix multiplication `alpha * op(A) @ op(B)` (or accumulate into `out`) with VJP.
DlTensor DlGraph::matmul(const DlTensor &A, const DlTensor &B, uint32_t M,
                         uint32_t N, uint32_t K, uint32_t batch, bool tA,
                         bool tB, float alpha, bool bcast_a, bool bcast_b,
                         const std::string &name,
                         std::optional<DlTensor> out) {
  if (!A.valid() || !B.valid()) {
    throw std::invalid_argument("DlGraph::matmul: A and B must be valid");
  }
  const uint32_t bA = bcast_a ? 1u : batch;
  const uint32_t bB = bcast_b ? 1u : batch;
  const size_t expected_a = prod_shape(
      {static_cast<int64_t>(bA), static_cast<int64_t>(M),
       static_cast<int64_t>(K)});
  if (A.size() != expected_a) {
    throw std::invalid_argument(
        "DlGraph::matmul: A tensor size mismatches batch_a * M * K");
  }
  const size_t expected_b = prod_shape(
      {static_cast<int64_t>(bB), static_cast<int64_t>(K),
       static_cast<int64_t>(N)});
  if (B.size() != expected_b) {
    throw std::invalid_argument(
        "DlGraph::matmul: B tensor size mismatches batch_b * K * N");
  }
  DlTensor C;
  if (!out.has_value()) {
    C = tensor({static_cast<int64_t>(batch), static_cast<int64_t>(M),
                static_cast<int64_t>(N)},
               name, A.rg() || B.rg());
  } else {
    C = *out;
    if (!C.valid()) {
      throw std::invalid_argument("DlGraph::matmul: out tensor must be valid");
    }
    const size_t expected_c = prod_shape(
        {static_cast<int64_t>(batch), static_cast<int64_t>(M),
         static_cast<int64_t>(N)});
    if (C.size() != expected_c) {
      throw std::invalid_argument(
          "DlGraph::matmul: out tensor size mismatches batch * M * N");
    }
    const uint64_t c_end =
        static_cast<uint64_t>(C.off()) + static_cast<uint64_t>(C.size());
    const uint64_t a_end =
        static_cast<uint64_t>(A.off()) + static_cast<uint64_t>(A.size());
    const uint64_t b_end =
        static_cast<uint64_t>(B.off()) + static_cast<uint64_t>(B.size());
    if (!(c_end <= static_cast<uint64_t>(A.off()) ||
          a_end <= static_cast<uint64_t>(C.off())) ||
        !(c_end <= static_cast<uint64_t>(B.off()) ||
          b_end <= static_cast<uint64_t>(C.off()))) {
      throw std::invalid_argument(
          "matmul out tensor cannot overlap input A or B");
    }
    // Snapshot any saved backward refs to C before accumulating into C in place.
    prepare_inplace_write_(C);
    C.set_rg(C.rg() || A.rg() || B.rg());
  }
  const uint32_t fl = (tA ? G_TA : 0u) | (tB ? G_TB : 0u) |
                      (out.has_value() ? G_ACC : 0u) |
                      (bcast_a ? G_BCAST_A : 0u) | (bcast_b ? G_BCAST_B : 0u);
  gemm_(A.off(), B.off(), C.off(), M, N, K, batch, fl, alpha);
  auto a_ref = B.rg() ? save_for_bwd_(A) : std::make_shared<uint32_t>(A.off());
  auto b_ref = A.rg() ? save_for_bwd_(B) : std::make_shared<uint32_t>(B.off());

  nodes_.emplace_back(
      C, [A, B, C, M, N, K, batch, tA, tB, alpha, bcast_a, bcast_b, name,
          a_ref, b_ref](DlGraph &g) {
        const DlTensor dC = C.grad();
        const uint32_t ao = *a_ref;
        const uint32_t bo = *b_ref;
        if (A.rg()) {
          const DlTensor dA = g.g_(A);
          std::optional<DlTensor> dA_tmp;
          uint32_t acc_fl = G_ACC;
          uint32_t dst_off = dA.off();
          if (bcast_a && batch > 1u) {
            // Compute per-batch dA into temporary buffer, then reduce over batch into dA.
            dA_tmp = g.tensor({static_cast<int64_t>(batch),
                               static_cast<int64_t>(M), static_cast<int64_t>(K)},
                              name + ".dA_b");
            acc_fl = 0u;
            dst_off = dA_tmp->off();
          }
          if (!tA) {
            const uint32_t gfl =
                acc_fl | (tB ? 0u : G_TB) | (bcast_b ? G_BCAST_B : 0u);
            g.gemm_(dC.off(), bo, dst_off, M, K, N, batch, gfl, alpha);
          } else {
            const uint32_t gfl =
                acc_fl | (tB ? G_TA : 0u) | G_TB | (bcast_b ? G_BCAST_A : 0u);
            g.gemm_(bo, dC.off(), dst_off, K, M, N, batch, gfl, alpha);
          }
          if (dA_tmp.has_value()) {
            const uint32_t mk = checked_u32(static_cast<uint64_t>(M) * K, "matmul dA");
            g.emit_(PID_RED_AXIS,
                    {dA_tmp->off(), dA.off(), 1u, batch, mk, 1u, fbits(1.0f)}, mk);
          }
        }
        if (B.rg()) {
          const DlTensor dB = g.g_(B);
          std::optional<DlTensor> dB_tmp;
          uint32_t acc_fl = G_ACC;
          uint32_t dst_off = dB.off();
          if (bcast_b && batch > 1u) {
            // Compute per-batch dB into temporary buffer, then reduce over batch into dB.
            dB_tmp = g.tensor({static_cast<int64_t>(batch),
                               static_cast<int64_t>(K), static_cast<int64_t>(N)},
                              name + ".dB_b");
            acc_fl = 0u;
            dst_off = dB_tmp->off();
          }
          if (!tB) {
            const uint32_t gfl =
                acc_fl | (tA ? 0u : G_TA) | (bcast_a ? G_BCAST_A : 0u);
            g.gemm_(ao, dC.off(), dst_off, K, N, M, batch, gfl, alpha);
          } else {
            const uint32_t gfl =
                acc_fl | G_TA | (tA ? G_TB : 0u) | (bcast_a ? G_BCAST_B : 0u);
            g.gemm_(dC.off(), ao, dst_off, N, K, M, batch, gfl, alpha);
          }
          if (dB_tmp.has_value()) {
            const uint32_t kn = checked_u32(static_cast<uint64_t>(K) * N, "matmul dB");
            g.emit_(PID_RED_AXIS,
                    {dB_tmp->off(), dB.off(), 1u, batch, kn, 1u, fbits(1.0f)}, kn);
          }
        }
      });
  return C;
}

/// @brief Emit in-place `C += alpha * op(A) @ op(B)` preserving `C` identity for CoW autodiff.
DlTensor DlGraph::matmul_acc(const DlTensor &C, const DlTensor &A,
                             const DlTensor &B, uint32_t M, uint32_t N,
                             uint32_t K, uint32_t batch, bool tA, bool tB,
                             float alpha, bool bcast_a, bool bcast_b) {
  return matmul(A, B, M, N, K, batch, tA, tB, alpha, bcast_a, bcast_b, "", C);
}

/// @brief Emit a linear layer `x @ W (+ b)`, flattening leading dimensions of `x` into `rows`.
DlTensor DlGraph::linear(const DlTensor &x, const DlTensor &W,
                         std::optional<DlTensor> b, const std::string &name) {
  if (x.shape().empty() || W.shape().size() != 2u || x.shape().back() <= 0 ||
      W.shape()[0] != x.shape().back() || W.shape()[1] <= 0) {
    throw std::invalid_argument(
        "DlGraph::linear: incompatible shapes for x and W");
  }
  for (int64_t d : x.shape()) {
    if (d < 0) {
      throw std::invalid_argument("DlGraph::linear: negative x dimension");
    }
  }
  const uint32_t K = checked_pos_u32(x.shape().back(), "linear K");
  const uint32_t rows = checked_u32(static_cast<uint64_t>(x.size() / K), "linear rows");
  const uint32_t N = checked_pos_u32(W.shape()[1], "linear N");
  if (b.has_value() && b->size() != N) {
    throw std::invalid_argument("DlGraph::linear: bias size mismatch");
  }
  DlTensor y = matmul(x, W, rows, N, K, 1u, false, false, 1.0f, false, false,
                      name);
  std::vector<int64_t> y_shape = x.shape();
  y_shape.back() = static_cast<int64_t>(N);
  y.set_shape(std::move(y_shape));
  if (b.has_value()) {
    const uint32_t ysz = checked_u32(y.size(), "linear");
    emit_(PID_BIN, {y.off(), b->off(), y.off(), ysz, B_ADD, N, fbits(1.0f), ysz},
          ysz);
    DlTensor bv = *b;
    // Register bias reduction closure after matmul's node so dy is already populated when bias VJP runs.
    nodes_.emplace_back(y, [y, bv, rows, N](DlGraph &g) {
      if (bv.rg()) {
        g.emit_(PID_RED_AXIS,
                {y.grad().off(), g.g_(bv).off(), 1u, rows, N, 1u, fbits(1.0f)},
                N);
      }
    });
    y.set_rg(y.rg() || bv.rg());
  }
  return y;
}

/// @brief Transpose a 2D tensor or swap axes 1 and 2 of a 4D tensor.
DlTensor DlGraph::transpose(const DlTensor &x, const std::string &name) {
  const auto &sh = x.shape();
  if (sh.size() == 2u) {
    const uint32_t d1 = checked_nonneg_u32(sh[0], "transpose d1");
    const uint32_t d2 = checked_nonneg_u32(sh[1], "transpose d2");
    DlTensor y = tensor({sh[1], sh[0]}, name, x.rg());
    const uint32_t n = checked_u32(x.size(), "transpose");
    emit_(PID_TRANSPOSE, {x.off(), y.off(), 1u, d1, d2, 1u, 0u}, n);
    nodes_.emplace_back(y, [x, y, d1, d2, n](DlGraph &g) {
      if (x.rg()) {
        g.emit_(PID_TRANSPOSE,
                {y.grad().off(), g.g_(x).off(), 1u, d2, d1, 1u, 1u}, n);
      }
    });
    return y;
  }
  if (sh.size() == 4u) {
    return transpose(x, checked_nonneg_u32(sh[0], "transpose D0"),
                     checked_nonneg_u32(sh[1], "transpose D1"),
                     checked_nonneg_u32(sh[2], "transpose D2"),
                     checked_nonneg_u32(sh[3], "transpose D3"), name);
  }
  throw std::invalid_argument(
      "transpose without explicit dims expects 2D or 4D tensor");
}

/// @brief Swap axes 1 and 2 using an explicit 4D decomposition `(D0, D1, D2, D3)`.
DlTensor DlGraph::transpose(const DlTensor &x, uint32_t D0, uint32_t D1,
                            uint32_t D2, uint32_t D3,
                            const std::string &name) {
  if (static_cast<uint64_t>(D0) * D1 * D2 * D3 != x.size()) {
    throw std::invalid_argument("transpose dims != tensor size");
  }
  DlTensor y =
      tensor({static_cast<int64_t>(D0), static_cast<int64_t>(D2),
              static_cast<int64_t>(D1), static_cast<int64_t>(D3)},
             name, x.rg());
  const uint32_t n = checked_u32(x.size(), "transpose 4d");
  emit_(PID_TRANSPOSE, {x.off(), y.off(), D0, D1, D2, D3, 0u}, n);
  nodes_.emplace_back(y, [x, y, D0, D1, D2, D3, n](DlGraph &g) {
    if (x.rg()) {
      g.emit_(PID_TRANSPOSE,
              {y.grad().off(), g.g_(x).off(), D0, D2, D1, D3, 1u}, n);
    }
  });
  return y;
}

/// @brief Emit a scaled sum reduction over `axis` (or all elements when `axis` is `std::nullopt`).
DlTensor DlGraph::reduce_sum(const DlTensor &x, std::optional<int64_t> axis,
                             float scale, bool keepdims,
                             const std::string &name) {
  uint32_t outer = 1u;
  uint32_t axis_len = 1u;
  uint32_t inner = 1u;
  std::vector<int64_t> out_shape;
  const auto &sh = x.shape();

  if (!axis.has_value()) {
    outer = 1u;
    axis_len = static_cast<uint32_t>(x.size());
    inner = 1u;
    out_shape = keepdims ? std::vector<int64_t>(sh.size(), 1)
                         : std::vector<int64_t>{1};
  } else {
    int64_t ax = *axis;
    if (ax < 0) ax += static_cast<int64_t>(sh.size());
    if (ax < 0 || ax >= static_cast<int64_t>(sh.size())) {
      throw std::invalid_argument("reduce_sum axis out of range");
    }
    const size_t axu = static_cast<size_t>(ax);
    size_t o_sz = 1u;
    for (size_t i = 0u; i < axu; ++i) o_sz *= static_cast<size_t>(sh[i]);
    size_t i_sz = 1u;
    for (size_t i = axu + 1u; i < sh.size(); ++i) {
      i_sz *= static_cast<size_t>(sh[i]);
    }
    outer = static_cast<uint32_t>(o_sz);
    axis_len = static_cast<uint32_t>(sh[axu]);
    inner = static_cast<uint32_t>(i_sz);
    for (size_t i = 0u; i < sh.size(); ++i) {
      if (i == axu) {
        if (keepdims) out_shape.push_back(1);
      } else {
        out_shape.push_back(sh[i]);
      }
    }
    if (out_shape.empty()) out_shape.push_back(1);
  }

  DlTensor y = tensor(out_shape, name, x.rg());
  const uint32_t total =
      checked_u32(static_cast<uint64_t>(outer) * inner, "reduce_sum total");
  emit_(PID_RED_AXIS,
        {x.off(), y.off(), outer, axis_len, inner, 0u, fbits(scale)}, total);
  nodes_.emplace_back(
      y, [x, y, outer, axis_len, inner, scale, name](DlGraph &g) {
        if (!x.rg()) return;
        const DlTensor dx = g.g_(x);
        const DlTensor dy = y.grad();
        const uint32_t xsz = checked_u32(x.size(), "reduce_sum bwd");
        if (outer == 1u) {
          g.emit_(PID_BIN,
                  {dx.off(), dy.off(), dx.off(), xsz, B_ADD, inner, fbits(scale),
                   xsz},
                  xsz);
        } else {
          // For outer > 1, broadcast dy to (axis_len, outer * inner) then transpose axes 1<->2 into (outer, axis_len, inner).
          DlTensor dy_s = dy;
          if (scale != 1.0f) {
            dy_s = g.tensor(y.shape(), name + ".dys");
            const uint32_t ysz = checked_u32(y.size(), "reduce_sum bwd dy_s");
            g.emit_(PID_UN,
                    {dy.off(), dy_s.off(), ysz, U_AFFINE, fbits(scale),
                     fbits(0.0f)},
                    ysz);
          }
          const uint32_t oi = checked_u32(
              static_cast<uint64_t>(outer) * inner, "reduce_sum bwd oi");
          DlTensor tmp = g.tensor({static_cast<int64_t>(axis_len),
                                   static_cast<int64_t>(oi)},
                                  name + ".bcast");
          g.emit_(PID_BIN,
                  {dy_s.off(), dy_s.off(), tmp.off(), xsz, B_ADD, oi,
                   fbits(0.0f), oi},
                  xsz);
          g.emit_(PID_TRANSPOSE,
                  {tmp.off(), dx.off(), 1u, axis_len, outer, inner, 1u}, xsz);
        }
      });
  return y;
}

/// @brief Emit forward LayerNorm over the last axis and register `dx` / `dgamma` / `dbeta` VJPs.
DlTensor DlGraph::layernorm(const DlTensor &x, const DlTensor &gamma,
                            const DlTensor &beta, float eps,
                            const std::string &name) {
  if (!x.valid() || !gamma.valid() || !beta.valid()) {
    throw std::invalid_argument(
        "DlGraph::layernorm: x, gamma, and beta must be valid");
  }
  if (x.shape().empty() || x.shape().back() <= 0) {
    throw std::invalid_argument(
        "DlGraph::layernorm: x must have non-empty shape and positive cols");
  }
  const uint32_t cols = checked_u32(static_cast<uint64_t>(x.shape().back()),
                                    "layernorm cols");
  if (gamma.size() != cols || beta.size() != cols) {
    throw std::invalid_argument(
        "DlGraph::layernorm: gamma and beta sizes must equal x.shape().back()");
  }
  const uint32_t rows = checked_u32(x.size() / cols, "layernorm rows");
  const bool rg = x.rg() || gamma.rg() || beta.rg();
  DlTensor y = tensor(x.shape(), name, rg);
  const uint32_t stats = alloc_(2u * static_cast<size_t>(rows));
  emit_(PID_LN,
        {x.off(), gamma.off(), beta.off(), y.off(), stats, rows, cols, fbits(eps)},
        rows);
  auto x_ref = rg ? save_for_bwd_(x) : std::make_shared<uint32_t>(x.off());
  auto g_ref = rg ? save_for_bwd_(gamma) : std::make_shared<uint32_t>(gamma.off());

  nodes_.emplace_back(
      y, [x, gamma, beta, y, stats, rows, cols, x_ref, g_ref](DlGraph &g) {
        const DlTensor dy = y.grad();
        if (x.rg()) {
          g.emit_(PID_LN_BWD,
                  {*x_ref, *g_ref, dy.off(), g.g_(x).off(), stats, rows, cols,
                   0u, 1u, 0u},
                  rows);
        }
        if (gamma.rg() || beta.rg()) {
          const uint32_t odg = gamma.rg() ? g.g_(gamma).off() : NO_BIAS;
          const uint32_t odb = beta.rg() ? g.g_(beta).off() : NO_BIAS;
          g.emit_(PID_LN_BWD,
                  {*x_ref, *g_ref, dy.off(), odg, stats, rows, cols, 1u, 1u,
                   odb},
                  cols);
        }
      });
  return y;
}

/// @brief Emit scaled (optionally causal) softmax over the last axis and register its VJP.
DlTensor DlGraph::softmax(const DlTensor &x, float scale, bool causal,
                          uint32_t seq_q, const std::string &name) {
  if (x.shape().empty() || x.shape().back() <= 0) {
    throw std::invalid_argument(
        "DlGraph::softmax: x must have non-empty shape and positive cols");
  }
  const uint32_t cols =
      checked_u32(static_cast<uint64_t>(x.shape().back()), "softmax cols");
  const uint32_t rows = checked_u32(x.size() / cols, "softmax rows");
  const uint32_t eff_sq =
      (seq_q > 0u)
          ? seq_q
          : ((x.shape().size() >= 2u)
                 ? checked_u32(
                       static_cast<uint64_t>(x.shape()[x.shape().size() - 2u]),
                       "softmax seq_q")
                 : rows);
  const uint32_t cflag = causal ? SMAX_CAUSAL : 0u;
  DlTensor y = tensor(x.shape(), name, x.rg());
  emit_(PID_SMAX,
        {SMAX_FWD | cflag, x.off(), y.off(), 0u, rows, cols, fbits(scale), eff_sq, 0u},
        rows);
  auto y_ref = x.rg() ? save_for_bwd_(y) : std::make_shared<uint32_t>(y.off());
  nodes_.emplace_back(
      y, [x, y, cflag, rows, cols, scale, eff_sq, y_ref](DlGraph &g) {
        if (x.rg()) {
          g.emit_(PID_SMAX,
                  {SMAX_BWD | cflag, *y_ref, y.grad().off(), g.g_(x).off(),
                   rows, cols, fbits(scale), eff_sq, 1u},
                  rows);
        }
      });
  return y;
}

/// @brief Emit rotary position embedding over `(B, T, H, D)` with even `D` and register its VJP.
DlTensor DlGraph::rope(const DlTensor &x, float base_freq, uint32_t t_offset,
                       const std::string &name) {
  if (x.shape().size() != 4u) {
    throw std::invalid_argument("rope expects 4D tensor (B, T, H, D)");
  }
  const uint32_t B = static_cast<uint32_t>(x.shape()[0]);
  const uint32_t T_len = static_cast<uint32_t>(x.shape()[1]);
  const uint32_t H = static_cast<uint32_t>(x.shape()[2]);
  const uint32_t D = static_cast<uint32_t>(x.shape()[3]);
  if (D % 2u != 0u) {
    throw std::invalid_argument("rope head dim D must be even");
  }
  DlTensor y = tensor(x.shape(), name, x.rg());
  const uint32_t tot = checked_u32(
      static_cast<uint64_t>(B) * T_len * H * (D / 2u), "rope tot");
  emit_(PID_ROPE,
        {x.off(), y.off(), B, T_len, H, D, fbits(base_freq), 0u, t_offset},
        tot);
  nodes_.emplace_back(
      y, [x, y, B, T_len, H, D, base_freq, t_offset, tot](DlGraph &g) {
        if (x.rg()) {
          g.emit_(PID_ROPE,
                  {y.grad().off(), g.g_(x).off(), B, T_len, H, D,
                   fbits(base_freq), 1u | ACC, t_offset},
                  tot);
        }
      });
  return y;
}

/// @brief Emit embedding table gather for `(V, D)` weights and scatter-add VJP.
DlTensor DlGraph::embedding(const DlTensor &table, const DlTensor &idx,
                            const std::string &name) {
  if (table.shape().size() != 2u) {
    throw std::invalid_argument("embedding table must be 2D (V, D)");
  }
  const uint32_t V =
      checked_u32(static_cast<uint64_t>(table.shape()[0]), "embedding V");
  const uint32_t D =
      checked_u32(static_cast<uint64_t>(table.shape()[1]), "embedding D");
  const uint32_t n_elems = checked_u32(idx.size(), "embedding n_elems");
  std::vector<int64_t> out_shape = idx.shape();
  out_shape.push_back(static_cast<int64_t>(D));
  DlTensor y = tensor(out_shape, name, table.rg());
  const uint32_t gather_tot =
      checked_u32(static_cast<uint64_t>(n_elems) * D, "embedding gather");
  const uint32_t tab_tot =
      checked_u32(static_cast<uint64_t>(V) * D, "embedding scatter");
  emit_(PID_XFER_EMB,
        {X_EMB_GATHER, table.off(), idx.off(), y.off(), n_elems, V, D, 0u},
        gather_tot);
  nodes_.emplace_back(
      y, [table, idx, y, n_elems, V, D, tab_tot](DlGraph &g) {
        if (table.rg()) {
          g.emit_(PID_XFER_EMB,
                  {X_EMB_SCATTER_ADD, y.grad().off(), idx.off(),
                   g.g_(table).off(), n_elems, V, D, 1u},
                  tab_tot);
        }
      });
  return y;
}

/// @brief Emit weighted mean cross-entropy loss and register logit VJP.
DlTensor DlGraph::xent(const DlTensor &logits, const DlTensor &labels,
                       const std::string &name, float weight) {
  if (!logits.valid() || !labels.valid()) {
    throw std::invalid_argument(
        "DlGraph::xent: logits and labels must be valid");
  }
  if (logits.shape().empty() || logits.shape().back() <= 0) {
    throw std::invalid_argument(
        "DlGraph::xent: logits must have non-empty shape and positive classes");
  }
  const uint32_t cols =
      checked_u32(static_cast<uint64_t>(logits.shape().back()), "xent cols");
  const uint32_t rows = checked_u32(logits.size() / cols, "xent rows");
  if (rows == 0u) {
    throw std::invalid_argument("DlGraph::xent: logits must have rows > 0");
  }
  if (labels.size() != rows) {
    throw std::invalid_argument(
        "DlGraph::xent: labels size must equal logits rows");
  }
  DlTensor dl =
      tensor({static_cast<int64_t>(rows), static_cast<int64_t>(cols)},
             name + ".dlogits");
  DlTensor lrow = tensor({static_cast<int64_t>(rows)}, name + ".rows");
  DlTensor loss = tensor({1}, name, logits.rg());
  // 20-op GPU ABI invariant: both PID_XENT and PID_RED_AXIS carry w_row.
  const float w_row = weight / static_cast<float>(rows);
  emit_(PID_XENT,
        {logits.off(), labels.off(), dl.off(), lrow.off(), rows, cols, fbits(w_row)},
        rows);
  emit_(PID_RED_AXIS, {lrow.off(), loss.off(), 1u, rows, 1u, 0u, fbits(w_row)},
        1u);
  nodes_.emplace_back(loss, [logits, dl, loss, rows, cols](DlGraph &g) {
    if (logits.rg()) {
      const uint32_t rc =
          checked_u32(static_cast<uint64_t>(rows) * cols, "xent bwd rc");
      g.emit_(PID_BIN,
              {dl.off(), loss.grad().off(), g.g_(logits).off(), rc, B_MUL | ACC,
               1u, fbits(1.0f), rc},
              rc);
    }
  });
  return loss;
}

/// @brief Emit 2D 3x3 convolution (`pad=1`) over NCHW input and register `dx` / `dW` / `db` VJPs.
DlTensor DlGraph::conv2d_3x3(const DlTensor &x, const DlTensor &W,
                             std::optional<DlTensor> b, uint32_t stride,
                             const std::string &name) {
  if (x.shape().size() != 4u || W.shape().size() != 4u) {
    throw std::invalid_argument("conv2d_3x3 expects 4D x and W");
  }
  if (stride == 0u || x.shape()[0] <= 0 || x.shape()[1] <= 0 ||
      x.shape()[2] <= 0 || x.shape()[3] <= 0 || W.shape()[0] <= 0) {
    throw std::invalid_argument(
        "conv2d_3x3 requires stride > 0 and positive NCHW / C_out dims");
  }
  const uint32_t B = checked_pos_u32(x.shape()[0], "conv2d_3x3 B");
  const uint32_t C_in = checked_pos_u32(x.shape()[1], "conv2d_3x3 C_in");
  const uint32_t H_in = checked_pos_u32(x.shape()[2], "conv2d_3x3 H_in");
  const uint32_t W_in = checked_pos_u32(x.shape()[3], "conv2d_3x3 W_in");
  const uint32_t C_out = checked_pos_u32(W.shape()[0], "conv2d_3x3 C_out");
  if (W.shape()[1] != x.shape()[1] || W.shape()[2] != 3 ||
      W.shape()[3] != 3) {
    throw std::invalid_argument("conv2d_3x3 weight shape mismatch");
  }
  if (b.has_value() && b->size() != C_out) {
    throw std::invalid_argument("conv2d_3x3 bias size mismatch");
  }
  const uint32_t H_out = (H_in - 1u) / stride + 1u;
  const uint32_t W_out = (W_in - 1u) / stride + 1u;
  const uint32_t ob = b.has_value() ? b->off() : NO_BIAS;
  const bool b_rg = b.has_value() && b->rg();
  const bool rg = x.rg() || W.rg() || b_rg;
  DlTensor y = tensor({static_cast<int64_t>(B), static_cast<int64_t>(C_out),
                       static_cast<int64_t>(H_out),
                       static_cast<int64_t>(W_out)},
                      name, rg);
  const uint32_t conv_fwd_tot = checked_u32(
      static_cast<uint64_t>(B) * C_out * H_out * W_out, "conv2d_3x3 fwd");
  emit_(PID_CONV2D_3X3,
        {0u, x.off(), W.off(), ob, y.off(), B, C_in, H_in, W_in, C_out, stride},
        conv_fwd_tot);
  auto w_ref = x.rg() ? save_for_bwd_(W) : std::make_shared<uint32_t>(W.off());
  auto x_ref = (W.rg() || b_rg) ? save_for_bwd_(x)
                                : std::make_shared<uint32_t>(x.off());

  nodes_.emplace_back(
      y, [x, W, b, y, B, C_in, H_in, W_in, C_out, stride, w_ref,
          x_ref](DlGraph &g) {
        const DlTensor dy = y.grad();
        if (x.rg()) {
          const uint32_t x_tot = checked_u32(
              static_cast<uint64_t>(B) * C_in * H_in * W_in, "conv2d_3x3 dx");
          g.emit_(PID_CONV2D_3X3,
                  {1u | ACC, g.g_(x).off(), *w_ref, NO_BIAS, dy.off(), B, C_in,
                   H_in, W_in, C_out, stride},
                  x_tot);
        }
        const bool b_rg_l = b.has_value() && b->rg();
        if (W.rg() || b_rg_l) {
          // Allocate scratch dW when only bias requires gradients to satisfy the PID_CONV2D_3X3 ABI.
          const uint32_t odW = W.rg() ? g.g_(W).off() : g.alloc_(W.size());
          const uint32_t odb = b_rg_l ? g.g_(*b).off() : NO_BIAS;
          const uint32_t tot = checked_u32(
              static_cast<uint64_t>(C_out) * C_in * 9ull +
                  (odb == NO_BIAS ? 0ull : C_out),
              "conv2d_3x3 dw");
          g.emit_(PID_CONV2D_3X3,
                  {2u | ACC, *x_ref, odW, odb, dy.off(), B, C_in, H_in, W_in,
                   C_out, stride},
                  tot);
        }
      });
  return y;
}

/// @brief Emit 2x2 non-overlapping max pooling over `(B*C, H, W)` or `(B, C, H, W)` and argmax VJP.
DlTensor DlGraph::maxpool2d_2x2(const DlTensor &x, const std::string &name) {
  uint32_t B_C = 0u, H_in = 0u, W_in = 0u;
  std::vector<int64_t> out_shape;
  if (x.shape().size() == 4u) {
    const uint32_t B = checked_nonneg_u32(x.shape()[0], "maxpool2d_2x2 B");
    const uint32_t C = checked_nonneg_u32(x.shape()[1], "maxpool2d_2x2 C");
    H_in = checked_nonneg_u32(x.shape()[2], "maxpool2d_2x2 H_in");
    W_in = checked_nonneg_u32(x.shape()[3], "maxpool2d_2x2 W_in");
    B_C = checked_u32(static_cast<uint64_t>(B) * C, "maxpool2d_2x2 B_C");
    out_shape = {x.shape()[0], x.shape()[1], static_cast<int64_t>(H_in / 2u),
                 static_cast<int64_t>(W_in / 2u)};
  } else if (x.shape().size() == 3u) {
    B_C = checked_nonneg_u32(x.shape()[0], "maxpool2d_2x2 B_C");
    H_in = checked_nonneg_u32(x.shape()[1], "maxpool2d_2x2 H_in");
    W_in = checked_nonneg_u32(x.shape()[2], "maxpool2d_2x2 W_in");
    out_shape = {x.shape()[0], static_cast<int64_t>(H_in / 2u),
                 static_cast<int64_t>(W_in / 2u)};
  } else {
    throw std::invalid_argument("maxpool2d_2x2 expects 3D or 4D tensor");
  }
  DlTensor y = tensor(out_shape, name, x.rg());
  const uint32_t oidx = alloc_(y.size());
  const uint32_t ysz = checked_u32(y.size(), "maxpool2d_2x2 ysz");
  emit_(PID_MAXPOOL2D_2X2, {0u, x.off(), y.off(), oidx, B_C, H_in, W_in}, ysz);
  nodes_.emplace_back(y, [x, y, oidx, B_C, H_in, W_in](DlGraph &g) {
    if (x.rg()) {
      g.emit_(PID_MAXPOOL2D_2X2,
              {1u | ACC, g.g_(x).off(), y.grad().off(), oidx, B_C, H_in, W_in},
              checked_u32(x.size(), "maxpool2d_2x2 xsz"));
    }
  });
  return y;
}

/// @brief Emit differentiable foveated log-polar bilinear sampler around `gaze (B, 2)`.
DlTensor DlGraph::fovea_polar(const DlTensor &img, const DlTensor &gaze,
                              uint32_t n_rings, uint32_t n_rays, float r_max,
                              float alpha_r, const std::string &name) {
  if (img.shape().size() != 4u) {
    throw std::invalid_argument("fovea_polar expects 4D img");
  }
  const uint32_t B = checked_nonneg_u32(img.shape()[0], "fovea_polar B");
  const uint32_t C = checked_nonneg_u32(img.shape()[1], "fovea_polar C");
  const uint32_t H_img = checked_nonneg_u32(img.shape()[2], "fovea_polar H_img");
  const uint32_t W_img = checked_nonneg_u32(img.shape()[3], "fovea_polar W_img");
  if (gaze.shape().size() != 2u || gaze.shape()[0] != static_cast<int64_t>(B) ||
      gaze.shape()[1] != 2) {
    throw std::invalid_argument("fovea_polar expects gaze shape (B, 2)");
  }
  if (n_rings > 0xFFFFu || n_rays > 0xFFFFu) {
    throw std::invalid_argument("fovea_polar n_rings/n_rays exceed 16-bit ABI limit");
  }
  const uint32_t n_rr = (n_rings & 0xFFFFu) | ((n_rays & 0xFFFFu) << 16);
  const bool rg = img.rg() || gaze.rg();
  DlTensor y = tensor({static_cast<int64_t>(B), static_cast<int64_t>(C),
                       static_cast<int64_t>(n_rings),
                       static_cast<int64_t>(n_rays)},
                      name, rg);
  const uint32_t tot = checked_u32(
      static_cast<uint64_t>(B) * C * n_rings * n_rays, "fovea_polar tot");
  emit_(PID_FOVEA_POLAR,
        {0u, img.off(), gaze.off(), y.off(), 0u, B, C, H_img, W_img, n_rr,
         fbits(r_max), fbits(alpha_r)},
        tot);
  auto img_ref = rg ? save_for_bwd_(img) : std::make_shared<uint32_t>(img.off());
  auto gaze_ref =
      rg ? save_for_bwd_(gaze) : std::make_shared<uint32_t>(gaze.off());

  nodes_.emplace_back(
      y, [img, gaze, y, B, C, H_img, W_img, n_rr, r_max, alpha_r, tot,
          img_ref, gaze_ref](DlGraph &g) {
        const DlTensor dy = y.grad();
        if (gaze.rg()) {
          g.emit_(PID_FOVEA_POLAR,
                  {1u | ACC, *img_ref, *gaze_ref, dy.off(), g.g_(gaze).off(), B,
                   C, H_img, W_img, n_rr, fbits(r_max), fbits(alpha_r)},
                  checked_u32(static_cast<uint64_t>(B) * 2ull, "fovea_polar dgaze"));
        }
        if (img.rg()) {
          g.emit_(PID_FOVEA_POLAR,
                  {2u | ACC, *img_ref, *gaze_ref, dy.off(), g.g_(img).off(), B, C,
                   H_img, W_img, n_rr, fbits(r_max), fbits(alpha_r)},
                  tot);
        }
      });
  return y;
}

/// @brief Emit scaled elementwise diagonal Gaussian KL divergence and register `dmu` / `dlv` VJPs.
DlTensor DlGraph::conn_kl(const DlTensor &mu, const DlTensor &lv,
                          const DlTensor &mu0, const DlTensor &lv0, float scale,
                          const std::string &name) {
  const uint32_t n = checked_u32(mu.size(), "conn_kl");
  if (lv.size() != n || mu0.size() != n || lv0.size() != n) {
    throw std::invalid_argument("conn_kl inputs must have matching sizes");
  }
  const bool rg = mu.rg() || lv.rg();
  DlTensor y = tensor(mu.shape(), name, rg);
  emit_(PID_CONN_KL,
        {0u, mu.off(), lv.off(), mu0.off(), lv0.off(), y.off(), 0u, 0u, n,
         fbits(scale)},
        n);
  auto mu_ref = rg ? save_for_bwd_(mu) : std::make_shared<uint32_t>(mu.off());
  auto lv_ref = rg ? save_for_bwd_(lv) : std::make_shared<uint32_t>(lv.off());
  auto mu0_ref = rg ? save_for_bwd_(mu0) : std::make_shared<uint32_t>(mu0.off());
  auto lv0_ref = rg ? save_for_bwd_(lv0) : std::make_shared<uint32_t>(lv0.off());

  nodes_.emplace_back(
      y, [mu, lv, y, n, scale, mu_ref, lv_ref, mu0_ref, lv0_ref](DlGraph &g) {
        if (mu.rg() || lv.rg()) {
          // 20-op GPU ABI invariant: allocate writable scratch when a branch lacks grad.
          const uint32_t odmu = mu.rg() ? g.g_(mu).off() : g.alloc_(n);
          const uint32_t odlv = lv.rg() ? g.g_(lv).off() : g.alloc_(n);
          g.emit_(PID_CONN_KL,
                  {1u | ACC, *mu_ref, *lv_ref, *mu0_ref, *lv0_ref,
                   y.grad().off(), odmu, odlv, n, fbits(scale)},
                  n);
        }
      });
  return y;
}

/// @brief Emit discrete-time survival hazard NLL and register logit VJP.
DlTensor DlGraph::hazard_nll(const DlTensor &z, const DlTensor &obs,
                             float scale, const std::string &name) {
  if (z.shape().size() != 2u || obs.shape().size() != 2u ||
      obs.shape()[0] != z.shape()[0] || obs.shape()[1] != 2) {
    throw std::invalid_argument("hazard_nll shape mismatch");
  }
  const uint32_t B = checked_nonneg_u32(z.shape()[0], "hazard_nll B");
  const uint32_t T_steps = checked_nonneg_u32(z.shape()[1], "hazard_nll T_steps");
  DlTensor y = tensor({static_cast<int64_t>(B)}, name, z.rg());
  emit_(PID_HAZARD_NLL,
        {0u, z.off(), obs.off(), y.off(), 0u, B, T_steps, fbits(scale)}, B);
  auto z_ref = z.rg() ? save_for_bwd_(z) : std::make_shared<uint32_t>(z.off());
  auto obs_ref =
      z.rg() ? save_for_bwd_(obs) : std::make_shared<uint32_t>(obs.off());

  nodes_.emplace_back(y, [z, y, B, T_steps, scale, z_ref, obs_ref](DlGraph &g) {
    if (z.rg()) {
      g.emit_(PID_HAZARD_NLL,
              {1u | ACC, *z_ref, *obs_ref, y.grad().off(), g.g_(z).off(), B,
               T_steps, fbits(scale)},
              B);
    }
  });
  return y;
}

/// @brief Emit expected reaction time from discrete-time hazard logits `z` and register VJP.
DlTensor DlGraph::expected_rt(const DlTensor &z, float t0, float dt_rt,
                              const std::string &name) {
  if (z.shape().size() != 2u) {
    throw std::invalid_argument("expected_rt expects 2D z");
  }
  const uint32_t B = checked_nonneg_u32(z.shape()[0], "expected_rt B");
  const uint32_t T_steps = checked_nonneg_u32(z.shape()[1], "expected_rt T_steps");
  DlTensor y = tensor({static_cast<int64_t>(B)}, name, z.rg());
  emit_(PID_EXPECTED_RT,
        {0u, z.off(), y.off(), 0u, B, T_steps, fbits(t0), fbits(dt_rt)}, B);
  auto z_ref = z.rg() ? save_for_bwd_(z) : std::make_shared<uint32_t>(z.off());
  nodes_.emplace_back(y, [z, y, B, T_steps, t0, dt_rt, z_ref](DlGraph &g) {
    if (z.rg()) {
      g.emit_(PID_EXPECTED_RT,
              {1u | ACC, *z_ref, y.grad().off(), g.g_(z).off(), B, T_steps,
               fbits(t0), fbits(dt_rt)},
              B);
    }
  });
  return y;
}

/// @brief Emit policy-gradient + entropy-regularized RL action NLL and register logit VJP.
DlTensor DlGraph::rl_lik(const DlTensor &logits, const DlTensor &act_adv,
                         float ent_coef, float scale, const std::string &name) {
  if (logits.shape().size() != 2u || act_adv.shape().size() != 2u ||
      act_adv.shape()[0] != logits.shape()[0] || act_adv.shape()[1] != 2) {
    throw std::invalid_argument("rl_lik shape mismatch");
  }
  const uint32_t B = checked_nonneg_u32(logits.shape()[0], "rl_lik B");
  const uint32_t A = checked_nonneg_u32(logits.shape()[1], "rl_lik A");
  DlTensor y = tensor({static_cast<int64_t>(B)}, name, logits.rg());
  emit_(PID_RL_LIK,
        {0u, logits.off(), act_adv.off(), y.off(), 0u, B, A, fbits(ent_coef),
         fbits(scale)},
        B);
  auto l_ref = logits.rg() ? save_for_bwd_(logits)
                           : std::make_shared<uint32_t>(logits.off());
  auto a_ref = logits.rg() ? save_for_bwd_(act_adv)
                           : std::make_shared<uint32_t>(act_adv.off());
  nodes_.emplace_back(
      y, [logits, y, B, A, ent_coef, scale, l_ref, a_ref](DlGraph &g) {
        if (logits.rg()) {
          g.emit_(PID_RL_LIK,
                  {1u | ACC, *l_ref, *a_ref, y.grad().off(), g.g_(logits).off(),
                   B, A, fbits(ent_coef), fbits(scale)},
                  B);
        }
      });
  return y;
}

/// @brief Emit a differentiable Balloon-Windkessel BOLD hemodynamic Euler step over `(5, N)` or `(4, N) + u`.
DlTensor DlGraph::bold_step(const DlTensor &state_in, float dt, float kappa,
                            float gamma_bw, float tau, float alpha_bw, float E0,
                            float V0, std::optional<DlTensor> u,
                            const std::string &name) {
  DlTensor st_in;
  uint32_t N = 0u;
  if (u.has_value()) {
    if (state_in.shape().size() != 2u || state_in.shape()[0] != 4) {
      throw std::invalid_argument("bold_step with u expects state_in (4, N)");
    }
    N = checked_u32(static_cast<uint64_t>(state_in.shape()[1]), "bold_step N");
    if (u->size() != N) {
      throw std::invalid_argument("bold_step u size != N");
    }
    st_in = concat({*u, state_in},
                   std::vector<int64_t>{5, static_cast<int64_t>(N)},
                   (name.empty() ? "bold" : name) + ".in");
  } else {
    if (state_in.shape().size() != 2u || state_in.shape()[0] != 5) {
      throw std::invalid_argument("bold_step expects state_in (5, N)");
    }
    st_in = state_in;
    N = checked_u32(static_cast<uint64_t>(st_in.shape()[1]), "bold_step N");
  }
  DlTensor y = tensor({5, static_cast<int64_t>(N)}, name, st_in.rg());
  emit_(PID_BOLD_STEP,
        {0u, st_in.off(), y.off(), 0u, N, fbits(dt), fbits(kappa),
         fbits(gamma_bw), fbits(tau), fbits(alpha_bw), fbits(E0), fbits(V0)},
        N);
  auto st_ref = st_in.rg() ? save_for_bwd_(st_in)
                           : std::make_shared<uint32_t>(st_in.off());
  nodes_.emplace_back(
      y, [st_in, y, N, dt, kappa, gamma_bw, tau, alpha_bw, E0, V0,
          st_ref](DlGraph &g) {
        if (st_in.rg()) {
          g.emit_(PID_BOLD_STEP,
                  {1u | ACC, *st_ref, y.grad().off(), g.g_(st_in).off(), N,
                   fbits(dt), fbits(kappa), fbits(gamma_bw), fbits(tau),
                   fbits(alpha_bw), fbits(E0), fbits(V0)},
                  N);
        }
      });
  return y;
}

/// @brief Emit reverse-mode VJP commands in reverse topological order starting from `loss` (or last scalar node).
void DlGraph::backward(std::optional<DlTensor> loss) {
  const uint32_t gb = cur_;
  // Reserve slot to zero-initialize all backward buffers [gb, cur_) allocated during VJP emission.
  const size_t zero_idx = cmds_.size();
  emit_(PID_UN, {0u, 0u, 1u, U_AFFINE, 0u, 0u}, 1u);
  if (P_.has_value() && *P_ > 0u) {
    zero(*P_, *P_);
  }
  if (loss.has_value()) {
    // Zero any pre-existing activation gradients in [2*P, gb) before seeding dloss = 1.
    const uint32_t param_grad_hi = P_.has_value() ? (2u * (*P_)) : 0u;
    for (const auto &node : nodes_) {
      const DlTensor &t = node.first;
      if (t.has_grad() && t.grad().off() >= param_grad_hi &&
          t.grad().off() < gb) {
        zero(t.grad().off(), static_cast<uint32_t>(t.grad().size()));
      }
    }
    const DlTensor g_loss = g_(*loss);
    fill(g_loss.off(), static_cast<uint32_t>(loss->size()), 1.0f);
  } else {
    // When loss is omitted and no node already has a gradient seed, seed the latest scalar node.
    bool has_seed = false;
    for (const auto &node : nodes_) {
      if (node.first.has_grad()) {
        has_seed = true;
        break;
      }
    }
    if (!has_seed) {
      std::optional<DlTensor> target;
      for (auto it = nodes_.rbegin(); it != nodes_.rend(); ++it) {
        if (it->first.size() == 1u && it->first.rg()) {
          target = it->first;
          break;
        }
      }
      if (!target.has_value()) {
        for (auto it = nodes_.rbegin(); it != nodes_.rend(); ++it) {
          if (it->first.size() == 1u) {
            target = it->first;
            break;
          }
        }
      }
      if (target.has_value()) {
        const DlTensor g_t = g_(*target);
        fill(g_t.off(), static_cast<uint32_t>(target->size()), 1.0f);
      }
    }
  }
  for (auto it = nodes_.rbegin(); it != nodes_.rend(); ++it) {
    if (it->first.has_grad()) {
      it->second(*this);
    }
  }
  // Patch the leading zero-fill placeholder to span [gb, cur_), or drop it if no grads were allocated.
  const uint32_t n = cur_ - gb;
  if (n > 0u) {
    cmds_[zero_idx] =
        Cmd(PID_UN, {gb, gb, n, U_AFFINE, fbits(0.0f), fbits(0.0f)}, n);
  } else {
    cmds_.erase(cmds_.begin() + static_cast<ptrdiff_t>(zero_idx));
  }
}

/// @brief Emit an AdamW optimizer step over `[0, P)` with a per-iteration LR schedule and bias corrections.
void DlGraph::adam(std::function<float(uint32_t)> lr_fn, float beta1,
                   float beta2, float eps, float wd) {
  if (!P_.has_value() || *P_ == 0u) return;
  const uint32_t P = *P_;
  emit_(PID_ADAMW,
        {0u, P, 0u, P, P, fbits(1e-3f), fbits(beta1), fbits(beta2), fbits(eps),
         fbits(wd), 0u, 0u},
        P,
        [lr_fn = std::move(lr_fn), beta1, beta2](
            uint32_t k, std::array<uint32_t, MAX_ARGS> &a) {
          const double t = static_cast<double>(k + 1u);
          a[5] = fbits(lr_fn(k));
          a[10] = fbits(
              static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta1), t))));
          a[11] = fbits(
              static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta2), t))));
        });
}

/// @brief Emit an AdamW optimizer step over `[0, P)` with a constant learning rate.
void DlGraph::adam(float lr, float beta1, float beta2, float eps, float wd) {
  adam([lr](uint32_t) { return lr; }, beta1, beta2, eps, wd);
}

/// @brief Emit a per-iteration scalar loss export to `out[k]`.
void DlGraph::log_loss(const DlTensor &loss) {
  emit_(PID_XFER_EMB, {X_SIM_TO_OUT, loss.off(), 0u, 0u, 1u}, 1u,
        [](uint32_t k, std::array<uint32_t, MAX_ARGS> &a) { a[3] = k; });
}

/// @brief Package the recorded graph, initial parameters, and per-iteration static data into a `DlTape`.
DlTape DlGraph::build(
    const std::vector<std::map<std::string, std::vector<float>>> &static_blocks,
    uint32_t n_iter, std::optional<DlTensor> final_out, bool store_params) {
  if (!P_.has_value()) {
    throw std::runtime_error("seal() must be called before build()");
  }
  finalize_data();
  DlTape tp;
  tp.n_iter = n_iter;
  if (n_iter > 0u && !data_tensors_.empty() && static_blocks.empty()) {
    throw std::invalid_argument(
        "DlGraph::build: static_blocks must not be empty when data tensors are registered");
  }
  if (n_iter > 0u && !static_blocks.empty() && !data_tensors_.empty()) {
    const uint64_t static_words = static_cast<uint64_t>(n_iter) * data_block_;
    if (static_words >
        static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
      throw std::overflow_error("DlGraph::build: static_data exceeds uint32_t");
    }
    tp.static_data.reserve(static_cast<size_t>(static_words));
    for (uint32_t k = 0u; k < n_iter; ++k) {
      const auto &blk = static_blocks[k % static_blocks.size()];
      for (const auto &dt_pair : data_tensors_) {
        const auto it = blk.find(dt_pair.first.name());
        if (it == blk.end()) {
          throw std::invalid_argument("Missing static block key: " +
                                      dt_pair.first.name());
        }
        if (it->second.size() != dt_pair.first.size()) {
          throw std::invalid_argument("Static block size mismatch for key: " +
                                      dt_pair.first.name());
        }
        tp.static_data.insert(tp.static_data.end(), it->second.begin(),
                              it->second.end());
      }
    }
  } else {
    tp.static_data.assign(1u, 0.0f);
  }
  tp.sim_init.assign(*P_, 0.0f);
  for (const auto &p : init_) {
    std::copy(p.second.begin(), p.second.end(), tp.sim_init.begin() + p.first);
  }
  tp.iter_cmds = cmds_;
  uint64_t out_total = n_iter;
  if (store_params && *P_ > 0u) {
    const uint32_t out_p_off = checked_u32(out_total, "build out_total");
    tp.post.emplace_back(PID_XFER_EMB,
                         std::initializer_list<uint32_t>{X_SIM_TO_OUT, 0u, 0u,
                                                         out_p_off, *P_},
                         *P_);
    out_total += *P_;
  }
  if (final_out.has_value()) {
    const uint32_t fsz = checked_u32(final_out->size(), "build final_out");
    const uint32_t fout_off = checked_u32(out_total, "build final_out_off");
    tp.post.emplace_back(PID_XFER_EMB,
                         std::initializer_list<uint32_t>{
                             X_SIM_TO_OUT, final_out->off(), 0u, fout_off, fsz},
                         fsz);
    tp.final_out_off = fout_off;
    out_total += fsz;
  }
  tp.sim_total = std::max<uint32_t>(1u, cur_);
  tp.mf_total =
      std::max<uint32_t>(1u, checked_u32(2ull * (*P_), "build mf_total"));
  tp.out_total =
      std::max<uint32_t>(checked_u32(out_total, "build out_total"), 1u);
  tp.P = *P_;
  return tp;
}

}  // namespace tvb::ml::dl
