#pragma once
/// @file tvb_cde.hpp
/// @brief Pure C++17 Conditional Density Estimators (MDN, MAF, NSF, AttnMAF),
///        Adam training loop with Philox4x32 minibatching and early stopping,
///        exact analytical parameter/input gradients, and portable TVBC v1 binary serde.
///
/// Zero external dependencies; compiles cleanly with GCC, Clang, AppleClang,
/// MSVC, and Emscripten wasm32 under `-O2`/`-O3 -ffp-contract=off`.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "../core/tvb_rng.hpp"
#include "../core/tvb_linalg.hpp"

/// @cond
#ifndef TVB_M_PI
#define TVB_M_PI 3.14159265358979323846
#endif
/// @endcond

namespace tvb {
namespace cde {

/// @addtogroup tvb_ml
/// @{

/// @brief Conditional density estimator family tag stored in TVBC headers.
enum class CdeKind : uint32_t {
  MDN = 0,      ///< Mixture Density Network.
  MAF = 1,      ///< Masked Autoregressive Flow.
  NSF = 2,      ///< Neural Spline Flow (rational-quadratic splines).
  AttnMAF = 3,  ///< Self-attention sequence encoder + MAF.
};

/// @brief Dimension permutation strategy between autoregressive flow blocks.
enum class PermuteKind : uint32_t {
  Alternating = 0,  ///< Reverse/alternate ordering per block.
  Random = 1,       ///< Deterministic Philox shuffle per block.
  None = 2,         ///< Identity ordering.
};

/// @brief Self-attention kernel variant used by @ref tvb::cde::AttnEncoder and @ref tvb::cde::AttnMafEstimator.
enum class AttnType : uint32_t {
  Softmax = 0,  ///< Standard scaled dot-product softmax attention.
  Linear = 1,   ///< Kernelized linear attention (`elu(x) + 1`).
};

/// @brief Return `true` if @p k is a recognized @ref CdeKind enumerator.
/// @param k Estimator family enumerator to validate.
/// @return `true` if valid.
inline bool is_valid_cde_kind(CdeKind k) {
  switch (k) {
    case CdeKind::MDN:
    case CdeKind::MAF:
    case CdeKind::NSF:
    case CdeKind::AttnMAF:
      return true;
  }
  return false;
}

/// @brief Return `true` if @p k is a recognized @ref PermuteKind enumerator.
/// @param k Permutation strategy enumerator to validate.
/// @return `true` if valid.
inline bool is_valid_permute_kind(PermuteKind k) {
  switch (k) {
    case PermuteKind::Alternating:
    case PermuteKind::Random:
    case PermuteKind::None:
      return true;
  }
  return false;
}

/// @brief Return `true` if @p t is a recognized @ref AttnType enumerator.
/// @param t Attention kernel enumerator to validate.
/// @return `true` if valid.
inline bool is_valid_attn_type(AttnType t) {
  switch (t) {
    case AttnType::Softmax:
    case AttnType::Linear:
      return true;
  }
  return false;
}

/// @brief Hyperparameters controlling CDE maximum-likelihood training and early stopping.
struct TrainConfig {
  /// Hidden layer widths (`empty` keeps estimator's configured dims).
  std::vector<int> hidden_dims;  // empty => keep estimator's configured dims
  /// Maximum number of training epochs.
  int n_epochs = 200;
  /// Minibatch size.
  int batch_size = 256;
  /// Adam learning rate.
  double learning_rate = 1e-3;
  /// Decoupled weight decay coefficient.
  double weight_decay = 0.0;
  /// Global gradient norm clipping threshold (`<= 0` disables clipping).
  double clip_norm = 5.0;
  /// Fraction of samples held out for validation early stopping.
  double validation_fraction = 0.1;
  /// Evaluate validation loss every `eval_every` epochs.
  int eval_every = 1;
  /// Early-stopping patience in evaluation intervals.
  int patience = 10;
  /// Deterministic Philox PRNG seed.
  uint64_t seed = 0u;
  /// Worker thread count (`0` uses default).
  int n_threads = 0;
  /// Emit training progress diagnostics when `true`.
  bool verbose = false;
};

/// @brief Training and validation negative-log-likelihood history returned by `fit()`.
struct TrainHistory {
  /// Per-epoch mean training negative log-likelihood.
  std::vector<double> loss_history;
  /// Per-evaluation validation negative log-likelihood.
  std::vector<double> val_loss_history;
  /// Zero-based epoch index achieving `best_val_loss` (`-1` if uninitialized).
  int best_epoch = -1;
  /// Minimum validation loss observed during training.
  double best_val_loss = std::numeric_limits<double>::infinity();
};

/// @brief Counter-based Philox4x32 PRNG for deterministic initialization, shuffling, and sampling.
class PhiloxRng {
 public:
  /// @brief Construct a deterministic Philox4x32 stream from @p seed and @p stream_id.
  /// @param seed Master 64-bit RNG seed.
  /// @param stream_id Independent substream identifier.
  explicit PhiloxRng(uint64_t seed, uint64_t stream_id = 0u) {
    const uint64_t mixed =
        tvb::splitmix64_mix(seed ^ tvb::splitmix64_mix(stream_id + 1u));
    key_[0] = static_cast<uint32_t>(mixed & 0xFFFFFFFFull);
    key_[1] = static_cast<uint32_t>(mixed >> 32);
    ctr_ = {0u, 0u, static_cast<uint32_t>(stream_id & 0xFFFFFFFFull),
            static_cast<uint32_t>(stream_id >> 32)};
    pos_ = 4;
    has_gauss_ = false;
    cached_gauss_ = 0.0;
  }

  /// @brief Draw next uniformly distributed 32-bit unsigned integer.
  uint32_t next_u32() {
    if (pos_ >= 4) {
      buf_ = tvb::philox4x32_10(ctr_, key_);
      if (++ctr_[0] == 0u) ++ctr_[1];
      pos_ = 0;
    }
    return buf_[static_cast<size_t>(pos_++)];
  }

  /// @brief Draw next uniformly distributed 64-bit unsigned integer.
  uint64_t next_u64() {
    const uint64_t lo = static_cast<uint64_t>(next_u32());
    const uint64_t hi = static_cast<uint64_t>(next_u32());
    return lo | (hi << 32);
  }

  /// @brief Draw uniform float64 strictly inside `(0, 1)`.
  double uniform01() {
    constexpr double kInvTwo53 = 1.0 / 9007199254740992.0;
    return (static_cast<double>(next_u64() >> 11) + 0.5) * kInvTwo53;
  }

  /// @brief Draw standard normal `N(0, 1)` variate via Box-Muller transform.
  double normal() {
    if (has_gauss_) {
      has_gauss_ = false;
      return cached_gauss_;
    }
    const double u1 = uniform01();
    const double u2 = uniform01();
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double theta = 2.0 * TVB_M_PI * u2;
    cached_gauss_ = r * std::sin(theta);
    has_gauss_ = true;
    return r * std::cos(theta);
  }

  /// @brief Draw unbiased uniform integer in `[0, bound)`.
  /// @param bound Exclusive upper bound (`<= 1` returns `0`).
  uint64_t uniform_int(uint64_t bound) {
    if (bound <= 1u) return 0u;
    const uint64_t threshold = (-bound) % bound;
    for (;;) {
      const uint64_t r = next_u64();
      if (r >= threshold) return r % bound;
    }
  }

  /// @brief Perform deterministic in-place Fisher-Yates shuffle on @p vec.
  /// @param vec Vector to shuffle in place.
  template <typename IntT>
  void shuffle(std::vector<IntT> &vec) {
    for (size_t i = vec.size(); i > 1u; --i) {
      const size_t j = static_cast<size_t>(uniform_int(static_cast<uint64_t>(i)));
      std::swap(vec[i - 1u], vec[j]);
    }
  }

 private:
  std::array<uint32_t, 2> key_{};
  std::array<uint32_t, 4> ctr_{};
  std::array<uint32_t, 4> buf_{};
  int pos_ = 4;
  bool has_gauss_ = false;
  double cached_gauss_ = 0.0;
};

/// Maximum supported parameter or feature dimension for CDE models.
inline constexpr int kMaxCdeDim = 65536;

/// @cond
inline int checked_int_from_size(size_t v, const char *ctx) {
  if (v > static_cast<size_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error(std::string(ctx) + ": integer dimension overflow");
  }
  return static_cast<int>(v);
}
/// @endcond

// ---------------------------------------------------------------------------
// Portable Little-Endian Serialization Helpers (TVBC v1)
// ---------------------------------------------------------------------------
namespace serde_detail {

inline size_t checked_mul(size_t a, size_t b, const char *ctx) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::runtime_error(std::string(ctx) + ": size overflow");
  }
  return a * b;
}

inline void append_u32(std::vector<uint8_t> &out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

inline void append_i32(std::vector<uint8_t> &out, int32_t v) {
  append_u32(out, static_cast<uint32_t>(v));
}

inline void append_u64(std::vector<uint8_t> &out, uint64_t v) {
  for (int b = 0; b < 8; ++b) {
    out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xFFu));
  }
}

inline void append_i64(std::vector<uint8_t> &out, int64_t v) {
  append_u64(out, static_cast<uint64_t>(v));
}

inline void append_f64(std::vector<uint8_t> &out, double d) {
  uint64_t bits = 0u;
  std::memcpy(&bits, &d, sizeof(double));
  append_u64(out, bits);
}

inline void append_u8_vec(std::vector<uint8_t> &out,
                          const std::vector<uint8_t> &v) {
  append_u64(out, static_cast<uint64_t>(v.size()));
  out.insert(out.end(), v.begin(), v.end());
}

inline void append_i32_vec(std::vector<uint8_t> &out,
                           const std::vector<int32_t> &v) {
  append_u64(out, static_cast<uint64_t>(v.size()));
  for (int32_t x : v) append_i32(out, x);
}

inline void append_f64_vec(std::vector<uint8_t> &out,
                           const std::vector<double> &v) {
  append_u64(out, static_cast<uint64_t>(v.size()));
  for (double x : v) append_f64(out, x);
}

template <typename T>
inline void append_fp_vec(std::vector<uint8_t> &out, const std::vector<T> &v) {
  append_u64(out, static_cast<uint64_t>(v.size()));
  if constexpr (sizeof(T) == 4u) {
    for (const T &x : v) {
      float fx = static_cast<float>(x);
      uint32_t bits = 0u;
      std::memcpy(&bits, &fx, sizeof(float));
      append_u32(out, bits);
    }
  } else {
    for (const T &x : v) {
      append_f64(out, static_cast<double>(x));
    }
  }
}

inline void require_bytes(size_t len, size_t off, size_t need, const char *ctx) {
  if (off > len || need > len - off) {
    throw std::runtime_error(std::string("TVBC::from_bytes: truncated at ") +
                             ctx);
  }
}

inline uint32_t read_u32(const uint8_t *data, size_t len, size_t &off,
                         const char *ctx) {
  require_bytes(len, off, 4u, ctx);
  const uint32_t v = static_cast<uint32_t>(data[off]) |
                     (static_cast<uint32_t>(data[off + 1u]) << 8) |
                     (static_cast<uint32_t>(data[off + 2u]) << 16) |
                     (static_cast<uint32_t>(data[off + 3u]) << 24);
  off += 4u;
  return v;
}

inline int32_t read_i32(const uint8_t *data, size_t len, size_t &off,
                        const char *ctx) {
  return static_cast<int32_t>(read_u32(data, len, off, ctx));
}

inline uint64_t read_u64(const uint8_t *data, size_t len, size_t &off,
                         const char *ctx) {
  require_bytes(len, off, 8u, ctx);
  uint64_t v = 0u;
  for (int b = 0; b < 8; ++b) {
    v |= static_cast<uint64_t>(data[off + static_cast<size_t>(b)]) << (8 * b);
  }
  off += 8u;
  return v;
}

inline int64_t read_i64(const uint8_t *data, size_t len, size_t &off,
                        const char *ctx) {
  return static_cast<int64_t>(read_u64(data, len, off, ctx));
}

inline double read_f64(const uint8_t *data, size_t len, size_t &off,
                       const char *ctx) {
  const uint64_t bits = read_u64(data, len, off, ctx);
  double d = 0.0;
  std::memcpy(&d, &bits, sizeof(double));
  return d;
}

inline std::vector<uint8_t> read_u8_vec(const uint8_t *data, size_t len,
                                        size_t &off, const char *ctx) {
  const uint64_t cnt = read_u64(data, len, off, ctx);
  if (cnt > len - off) {
    throw std::runtime_error(
        std::string("TVBC::from_bytes: vector exceeds buffer at ") + ctx);
  }
  std::vector<uint8_t> out(data + off, data + off + static_cast<size_t>(cnt));
  off += static_cast<size_t>(cnt);
  return out;
}

inline std::vector<int32_t> read_i32_vec(const uint8_t *data, size_t len,
                                         size_t &off, const char *ctx) {
  const uint64_t cnt = read_u64(data, len, off, ctx);
  if (cnt > (len - off) / 4u) {
    throw std::runtime_error(
        std::string("TVBC::from_bytes: i32 vector exceeds buffer at ") + ctx);
  }
  std::vector<int32_t> out(static_cast<size_t>(cnt));
  for (size_t i = 0; i < out.size(); ++i) {
    out[i] = read_i32(data, len, off, ctx);
  }
  return out;
}

inline std::vector<double> read_f64_vec(const uint8_t *data, size_t len,
                                        size_t &off, const char *ctx) {
  const uint64_t cnt = read_u64(data, len, off, ctx);
  if (cnt > (len - off) / 8u) {
    throw std::runtime_error(
        std::string("TVBC::from_bytes: f64 vector exceeds buffer at ") + ctx);
  }
  std::vector<double> out(static_cast<size_t>(cnt));
  for (size_t i = 0; i < out.size(); ++i) {
    out[i] = read_f64(data, len, off, ctx);
  }
  return out;
}

template <typename T>
inline std::vector<T> read_fp_vec(const uint8_t *data, size_t len, size_t &off,
                                  uint32_t scalar_bytes, const char *ctx) {
  if (scalar_bytes != 4u && scalar_bytes != 8u) {
    throw std::runtime_error("TVBC::from_bytes: invalid scalar_bytes");
  }
  const uint64_t cnt = read_u64(data, len, off, ctx);
  if (cnt > (len - off) / static_cast<size_t>(scalar_bytes)) {
    throw std::runtime_error(
        std::string("TVBC::from_bytes: fp vector exceeds buffer at ") + ctx);
  }
  std::vector<T> out(static_cast<size_t>(cnt));
  if (scalar_bytes == 4u) {
    for (size_t i = 0; i < out.size(); ++i) {
      const uint32_t bits = read_u32(data, len, off, ctx);
      float fx = 0.0f;
      std::memcpy(&fx, &bits, sizeof(float));
      out[i] = static_cast<T>(fx);
    }
  } else {
    for (size_t i = 0; i < out.size(); ++i) {
      out[i] = static_cast<T>(read_f64(data, len, off, ctx));
    }
  }
  return out;
}

inline void append_tvbc_header(std::vector<uint8_t> &out, CdeKind kind,
                               int32_t param_dim, int32_t feature_dim,
                               int32_t seq_len, int32_t token_dim,
                               uint32_t scalar_bytes, bool is_trained) {
  out.push_back('T');
  out.push_back('V');
  out.push_back('B');
  out.push_back('C');
  append_u32(out, 1u);
  append_u32(out, static_cast<uint32_t>(kind));
  append_i32(out, param_dim);
  append_i32(out, feature_dim);
  append_i32(out, seq_len);
  append_i32(out, token_dim);
  append_u32(out, scalar_bytes);
  append_u32(out, is_trained ? 1u : 0u);
}

struct TvbcHeader {
  CdeKind kind = CdeKind::MDN;
  int32_t param_dim = 0;
  int32_t feature_dim = 0;
  int32_t seq_len = 0;
  int32_t token_dim = 0;
  uint32_t scalar_bytes = 4u;
  bool is_trained = false;
};

inline TvbcHeader read_tvbc_header(const uint8_t *data, size_t len, size_t &off) {
  if (data == nullptr) {
    throw std::invalid_argument("TVBC::from_bytes: null buffer");
  }
  require_bytes(len, off, 4u, "magic");
  if (data[off] != 'T' || data[off + 1u] != 'V' ||
      data[off + 2u] != 'B' || data[off + 3u] != 'C') {
    throw std::runtime_error("TVBC::from_bytes: invalid magic");
  }
  off += 4u;
  const uint32_t ver = read_u32(data, len, off, "version");
  if (ver != 1u) {
    throw std::runtime_error("TVBC::from_bytes: unsupported version");
  }
  TvbcHeader h;
  const uint32_t kind_raw = read_u32(data, len, off, "kind");
  h.kind = static_cast<CdeKind>(kind_raw);
  if (!is_valid_cde_kind(h.kind)) {
    throw std::runtime_error("TVBC::from_bytes: invalid CdeKind");
  }
  h.param_dim = read_i32(data, len, off, "param_dim");
  h.feature_dim = read_i32(data, len, off, "feature_dim");
  h.seq_len = read_i32(data, len, off, "seq_len");
  h.token_dim = read_i32(data, len, off, "token_dim");
  h.scalar_bytes = read_u32(data, len, off, "scalar_bytes");
  const uint32_t tr_flag = read_u32(data, len, off, "is_trained");
  if (h.param_dim <= 0 || h.param_dim > kMaxCdeDim ||
      h.feature_dim < 0 || h.feature_dim > kMaxCdeDim ||
      h.seq_len < 0 || h.seq_len > kMaxCdeDim ||
      h.token_dim < 0 || h.token_dim > kMaxCdeDim) {
    throw std::runtime_error("TVBC::from_bytes: invalid dimensions");
  }
  if (h.scalar_bytes != 4u && h.scalar_bytes != 8u) {
    throw std::runtime_error("TVBC::from_bytes: invalid scalar_bytes");
  }
  h.is_trained = (tr_flag != 0u);
  return h;
}

inline void append_history(std::vector<uint8_t> &out, const TrainHistory &hist) {
  append_f64_vec(out, hist.loss_history);
  append_f64_vec(out, hist.val_loss_history);
  append_i32(out, static_cast<int32_t>(hist.best_epoch));
  append_f64(out, hist.best_val_loss);
}

inline TrainHistory read_history(const uint8_t *data, size_t len, size_t &off) {
  TrainHistory h;
  h.loss_history = read_f64_vec(data, len, off, "loss_history");
  h.val_loss_history = read_f64_vec(data, len, off, "val_loss_history");
  h.best_epoch = static_cast<int>(read_i32(data, len, off, "best_epoch"));
  h.best_val_loss = read_f64(data, len, off, "best_val_loss");
  return h;
}

}  // namespace serde_detail

// ---------------------------------------------------------------------------
// Shared Weight-Initialization & Generic Minibatch Adam Training Loop
// ---------------------------------------------------------------------------
namespace train_detail {

template <typename T>
inline void fill_normal(PhiloxRng &rng, std::vector<T> &buf, double std_dev) {
  for (T &v : buf) {
    v = static_cast<T>(rng.normal() * std_dev);
  }
}

template <typename Est, typename T>
inline TrainHistory fit_estimator_loop(Est &est, const T *theta, const T *x,
                                       int64_t N, int64_t x_row_width,
                                       const TrainConfig &cfg) {
  if (N <= 0) {
    throw std::invalid_argument("CDE::fit: N must be > 0");
  }
  if (theta == nullptr || (x_row_width > 0 && x == nullptr)) {
    throw std::invalid_argument("CDE::fit: null input pointer");
  }
  if (!(cfg.learning_rate > 0.0) || !std::isfinite(cfg.learning_rate)) {
    throw std::invalid_argument("CDE::fit: learning_rate must be finite > 0");
  }
  if (cfg.n_epochs <= 0) {
    throw std::invalid_argument("CDE::fit: n_epochs must be > 0");
  }
  if (cfg.validation_fraction < 0.0 || cfg.validation_fraction >= 1.0 ||
      !std::isfinite(cfg.validation_fraction)) {
    throw std::invalid_argument(
        "CDE::fit: validation_fraction must be in [0, 1)");
  }
  if (cfg.eval_every <= 0) {
    throw std::invalid_argument("CDE::fit: eval_every must be >= 1");
  }
  if (cfg.weight_decay < 0.0 || !std::isfinite(cfg.weight_decay)) {
    throw std::invalid_argument("CDE::fit: weight_decay must be >= 0");
  }

  const int D = est.param_dim();
  // Filter non-finite rows.
  std::vector<int64_t> good_rows;
  good_rows.reserve(static_cast<size_t>(N));
  for (int64_t i = 0; i < N; ++i) {
    bool ok = true;
    const T *th_r = theta + static_cast<size_t>(i) * D;
    for (int d = 0; d < D; ++d) {
      if (!std::isfinite(th_r[d])) {
        ok = false;
        break;
      }
    }
    if (ok && x_row_width > 0) {
      const T *x_r = x + static_cast<size_t>(i) * static_cast<size_t>(x_row_width);
      for (int64_t f = 0; f < x_row_width; ++f) {
        if (!std::isfinite(x_r[f])) {
          ok = false;
          break;
        }
      }
    }
    if (ok) good_rows.push_back(i);
  }
  if (good_rows.empty()) {
    throw std::invalid_argument("CDE::fit: all data rows contain non-finite values");
  }

  const int64_t n_total = static_cast<int64_t>(good_rows.size());
  int64_t n_val = 0;
  if (cfg.validation_fraction > 0.0 && n_total >= 4) {
    // Round-half-to-even matching Python's round(n_total * val_frac),
    // clamped to [1, n_total - 1].
    const double prod = cfg.validation_fraction * static_cast<double>(n_total);
    const double fl = std::floor(prod);
    const double frac = prod - fl;
    double r = fl;
    if (frac > 0.5 || (frac == 0.5 && std::fmod(fl, 2.0) != 0.0)) {
      r = fl + 1.0;
    }
    n_val = std::max<int64_t>(1, std::min<int64_t>(n_total - 1, static_cast<int64_t>(r)));
  }
  const int64_t n_train = n_total - n_val;

  // Deterministic train/val split.
  PhiloxRng split_rng(cfg.seed, 1001u);
  split_rng.shuffle(good_rows);

  std::vector<T> train_theta(serde_detail::checked_mul(
      static_cast<size_t>(n_train), static_cast<size_t>(D),
      "fit_estimator_loop: train_theta"));
  std::vector<T> train_x(serde_detail::checked_mul(
      static_cast<size_t>(n_train), static_cast<size_t>(x_row_width),
      "fit_estimator_loop: train_x"));
  std::vector<T> val_theta(serde_detail::checked_mul(
      static_cast<size_t>(n_val), static_cast<size_t>(D),
      "fit_estimator_loop: val_theta"));
  std::vector<T> val_x(serde_detail::checked_mul(
      static_cast<size_t>(n_val), static_cast<size_t>(x_row_width),
      "fit_estimator_loop: val_x"));

  auto copy_subset = [&](int64_t src_off, int64_t count, T *dst_th, T *dst_x) {
    for (int64_t k = 0; k < count; ++k) {
      const int64_t gi = good_rows[static_cast<size_t>(src_off + k)];
      const T *sth = theta + static_cast<size_t>(gi) * D;
      std::copy(sth, sth + D, dst_th + static_cast<size_t>(k) * D);
      if (x_row_width > 0) {
        const T *sx =
            x + static_cast<size_t>(gi) * static_cast<size_t>(x_row_width);
        std::copy(sx, sx + x_row_width,
                  dst_x + static_cast<size_t>(k) * static_cast<size_t>(x_row_width));
      }
    }
  };
  copy_subset(0, n_val, val_theta.data(), val_x.data());
  copy_subset(n_val, n_train, train_theta.data(), train_x.data());

  if (!cfg.hidden_dims.empty()) {
    est.set_hidden_dims(cfg.hidden_dims);
  }
  est.init_weights(cfg.seed);

  std::vector<T *> param_ptrs;
  std::vector<size_t> param_sizes;
  std::vector<uint8_t> param_is_weight;
  est.collect_params(param_ptrs, param_sizes, &param_is_weight);

  const size_t n_tensors = param_ptrs.size();
  std::vector<std::vector<T>> grad_bufs(n_tensors);
  std::vector<std::vector<T>> m_bufs(n_tensors);
  std::vector<std::vector<T>> v_bufs(n_tensors);
  std::vector<std::vector<T>> best_bufs(n_tensors);
  std::vector<T *> grad_ptrs(n_tensors);
  std::vector<const T *> grad_cptrs(n_tensors);
  std::vector<T *> m_ptrs(n_tensors);
  std::vector<T *> v_ptrs(n_tensors);
  for (size_t ti = 0; ti < n_tensors; ++ti) {
    grad_bufs[ti].assign(param_sizes[ti], T(0));
    m_bufs[ti].assign(param_sizes[ti], T(0));
    v_bufs[ti].assign(param_sizes[ti], T(0));
    grad_ptrs[ti] = grad_bufs[ti].data();
    grad_cptrs[ti] = grad_bufs[ti].data();
    m_ptrs[ti] = m_bufs[ti].data();
    v_ptrs[ti] = v_bufs[ti].data();
  }

  const int64_t bs =
      (cfg.batch_size <= 0 || cfg.batch_size >= n_train) ? n_train : cfg.batch_size;
  const bool full_batch = (bs == n_train);

  std::vector<int64_t> order(static_cast<size_t>(n_train));
  std::iota(order.begin(), order.end(), 0);
  std::vector<T> batch_th;
  std::vector<T> batch_x;
  if (!full_batch) {
    batch_th.resize(serde_detail::checked_mul(
        static_cast<size_t>(bs), static_cast<size_t>(D),
        "fit_estimator_loop: batch_th"));
    batch_x.resize(serde_detail::checked_mul(
        static_cast<size_t>(bs), static_cast<size_t>(x_row_width),
        "fit_estimator_loop: batch_x"));
  }

  TrainHistory hist;
  hist.loss_history.reserve(static_cast<size_t>(cfg.n_epochs));
  bool has_best = false;
  int stale = 0;
  int64_t adam_step_idx = 0;
  const int64_t eval_bs = std::max<int64_t>(bs, 512);

  for (int epoch = 0; epoch < cfg.n_epochs; ++epoch) {
    double epoch_loss_sum = 0.0;
    int64_t epoch_count = 0;
    bool stop_nonfinite = false;

    if (full_batch) {
      const double loss = est.loss_and_grad_flat(
          train_theta.data(), train_x.data(), n_train, grad_ptrs);
      if (!std::isfinite(loss) || !linalg::all_finite(grad_cptrs, param_sizes)) {
        stop_nonfinite = true;
      } else {
        if (cfg.clip_norm > 0.0) {
          linalg::clip_global_grad_norm(grad_ptrs, param_sizes, cfg.clip_norm);
        }
        linalg::adam_step(param_ptrs, grad_cptrs, m_ptrs, v_ptrs, param_sizes,
                          ++adam_step_idx, cfg.learning_rate, 0.9, 0.999, 1e-8,
                          cfg.weight_decay, &param_is_weight);
        epoch_loss_sum = loss * static_cast<double>(n_train);
        epoch_count = n_train;
      }
    } else {
      PhiloxRng ep_rng(cfg.seed, 2000003ull + static_cast<uint64_t>(epoch));
      ep_rng.shuffle(order);
      for (int64_t off = 0; off < n_train; off += bs) {
        const int64_t cur_b = std::min<int64_t>(bs, n_train - off);
        for (int64_t k = 0; k < cur_b; ++k) {
          const int64_t idx = order[static_cast<size_t>(off + k)];
          const T *sth = train_theta.data() + static_cast<size_t>(idx) * D;
          std::copy(sth, sth + D, batch_th.data() + static_cast<size_t>(k) * D);
          if (x_row_width > 0) {
            const T *sx = train_x.data() +
                          static_cast<size_t>(idx) * static_cast<size_t>(x_row_width);
            std::copy(sx, sx + x_row_width,
                      batch_x.data() +
                          static_cast<size_t>(k) * static_cast<size_t>(x_row_width));
          }
        }

        const double loss = est.loss_and_grad_flat(
            batch_th.data(), batch_x.data(), cur_b, grad_ptrs);
        if (!std::isfinite(loss) ||
            !linalg::all_finite(grad_cptrs, param_sizes)) {
          stop_nonfinite = true;
          break;
        }
        if (cfg.clip_norm > 0.0) {
          linalg::clip_global_grad_norm(grad_ptrs, param_sizes, cfg.clip_norm);
        }
        linalg::adam_step(param_ptrs, grad_cptrs, m_ptrs, v_ptrs, param_sizes,
                          ++adam_step_idx, cfg.learning_rate, 0.9, 0.999, 1e-8,
                          cfg.weight_decay, &param_is_weight);
        epoch_loss_sum += loss * static_cast<double>(cur_b);
        epoch_count += cur_b;
      }
    }

    if (epoch_count > 0) {
      hist.loss_history.push_back(epoch_loss_sum /
                                  static_cast<double>(epoch_count));
    }
    if (stop_nonfinite) break;

    if (n_val > 0 &&
        ((epoch + 1) % cfg.eval_every == 0 || epoch + 1 == cfg.n_epochs)) {
      double val_sum = 0.0;
      for (int64_t vo = 0; vo < n_val; vo += eval_bs) {
        const int64_t cur_v = std::min<int64_t>(eval_bs, n_val - vo);
        const double vl = est.eval_loss_flat(
            val_theta.data() + static_cast<size_t>(vo) * D,
            val_x.data() + static_cast<size_t>(vo) * static_cast<size_t>(x_row_width),
            cur_v);
        val_sum += vl * static_cast<double>(cur_v);
      }
      const double val_loss = val_sum / static_cast<double>(n_val);
      hist.val_loss_history.push_back(val_loss);
      if (std::isfinite(val_loss) && val_loss < hist.best_val_loss) {
        hist.best_val_loss = val_loss;
        hist.best_epoch = epoch;
        stale = 0;
        has_best = true;
        for (size_t ti = 0; ti < n_tensors; ++ti) {
          best_bufs[ti].assign(param_ptrs[ti],
                               param_ptrs[ti] + param_sizes[ti]);
        }
      } else {
        ++stale;
      }
      if (cfg.patience > 0 && stale >= cfg.patience) break;
    }
  }

  if (has_best) {
    for (size_t ti = 0; ti < n_tensors; ++ti) {
      std::copy(best_bufs[ti].begin(), best_bufs[ti].end(), param_ptrs[ti]);
    }
  } else if (!hist.loss_history.empty()) {
    hist.best_epoch = static_cast<int>(hist.loss_history.size()) - 1;
  }

  est.set_trained(hist);
  return hist;
}

}  // namespace train_detail

// ---------------------------------------------------------------------------
// Shared Context Network + Multi-Layer MADE Conditioner (MAF & NSF)
// ---------------------------------------------------------------------------
namespace made_detail {

template <typename T>
struct ContextNet {
  int feature_dim = 0;
  int context_units = 0;
  std::vector<T> W0, b0, W1, b1;

  int eff_dim() const {
    if (feature_dim <= 0) return 0;
    return (context_units > 0) ? context_units : feature_dim;
  }

  bool enabled() const { return feature_dim > 0 && context_units > 0; }

  void init(int feat_dim, int ctx_units, PhiloxRng &rng) {
    feature_dim = feat_dim;
    context_units = ctx_units;
    W0.clear();
    b0.clear();
    W1.clear();
    b1.clear();
    if (!enabled()) return;
    W0.resize(serde_detail::checked_mul(
        static_cast<size_t>(feature_dim), static_cast<size_t>(context_units),
        "ContextNet::init: W0"));
    b0.assign(static_cast<size_t>(context_units), T(0));
    W1.resize(serde_detail::checked_mul(
        static_cast<size_t>(context_units), static_cast<size_t>(context_units),
        "ContextNet::init: W1"));
    b1.assign(static_cast<size_t>(context_units), T(0));
    train_detail::fill_normal(rng, W0,
                              std::sqrt(2.0 / static_cast<double>(feature_dim)));
    train_detail::fill_normal(
        rng, W1, std::sqrt(2.0 / static_cast<double>(context_units)));
  }

  /// @brief Collect raw pointers and sizes of all trainable parameter buffers.
  /// @param ptrs Output vector of parameter buffer pointers.
  /// @param sizes Output vector of corresponding element counts.
  /// @param is_weight Optional output flags (`1` = weight matrix, `0` = bias vector).
  /// @brief Collect raw pointers and sizes of all trainable encoder parameters.
  /// @param ptrs Output vector of parameter buffer pointers.
  /// @param sizes Output vector of corresponding element counts.
  /// @param is_weight Optional output flags (`1` = weight matrix, `0` = bias/LN/scale).
  void collect_params(std::vector<T *> &ptrs, std::vector<size_t> &sizes,
                      std::vector<uint8_t> *is_weight = nullptr) {
    if (!enabled()) return;
    auto push = [&](std::vector<T> &v, bool w) {
      ptrs.push_back(v.data());
      sizes.push_back(v.size());
      if (is_weight != nullptr) is_weight->push_back(w ? 1u : 0u);
    };
    push(W0, true);
    push(b0, false);
    push(W1, true);
    push(b1, false);
  }

  struct Cache {
    int64_t N = 0;
    std::vector<T> h0;
    std::vector<T> ctx;
  };

  void forward(int64_t N, const T *x, Cache &cache) const {
    cache.N = N;
    if (!enabled()) {
      cache.h0.clear();
      cache.ctx.clear();
      return;
    }
    const int Ni = checked_int_from_size(N, "cde");
    cache.h0.resize(serde_detail::checked_mul(
        N, static_cast<size_t>(context_units), "ContextNet::forward: h0"));
    cache.ctx.resize(serde_detail::checked_mul(
        N, static_cast<size_t>(context_units), "ContextNet::forward: ctx"));
    linalg::gemm_nn<T>(Ni, context_units, feature_dim, x, W0.data(),
                       cache.h0.data(), b0.data());
    linalg::tanh_vec<T>(checked_int_from_size(cache.h0.size(), "ContextNet::forward"),
                        cache.h0.data(),
                        cache.h0.data());
    linalg::gemm_nn<T>(Ni, context_units, context_units, cache.h0.data(),
                       W1.data(), cache.ctx.data(), b1.data());
    linalg::tanh_vec<T>(checked_int_from_size(cache.ctx.size(), "ContextNet::forward"),
                        cache.ctx.data(),
                        cache.ctx.data());
  }

  void backward(const T *x, const Cache &cache, const T *bar_ctx,
                std::vector<T *> &grad_ptrs, size_t &grad_idx,
                T *bar_x_out, bool compute_weight_grads) const {
    if (feature_dim <= 0) return;
    if (!enabled()) {
      if (bar_x_out != nullptr) {
        std::copy(bar_ctx,
                  bar_ctx + static_cast<size_t>(cache.N) * feature_dim,
                  bar_x_out);
      }
      return;
    }
    const int Ni = checked_int_from_size(cache.N, "cde");
    const size_t n_ctx = static_cast<size_t>(cache.N) * context_units;

    std::vector<T> bar_pre1(n_ctx);
    #pragma omp simd
    for (size_t i = 0; i < n_ctx; ++i) {
      const T c = cache.ctx[i];
      bar_pre1[i] = bar_ctx[i] * (T(1) - c * c);
    }

    if (compute_weight_grads) {
      T *dW0 = grad_ptrs[grad_idx++];
      T *db0 = grad_ptrs[grad_idx++];
      T *dW1 = grad_ptrs[grad_idx++];
      T *db1 = grad_ptrs[grad_idx++];
      linalg::gemm_tn<T>(context_units, context_units, Ni, cache.h0.data(),
                         bar_pre1.data(), dW1);
      linalg::sum_cols<T>(Ni, context_units, bar_pre1.data(), db1);

      std::vector<T> bar_h0(n_ctx);
      linalg::gemm_nt<T>(Ni, context_units, context_units, bar_pre1.data(),
                         W1.data(), bar_h0.data());
      std::vector<T> bar_pre0(n_ctx);
      #pragma omp simd
      for (size_t i = 0; i < n_ctx; ++i) {
        const T h = cache.h0[i];
        bar_pre0[i] = bar_h0[i] * (T(1) - h * h);
      }
      linalg::gemm_tn<T>(feature_dim, context_units, Ni, x, bar_pre0.data(), dW0);
      linalg::sum_cols<T>(Ni, context_units, bar_pre0.data(), db0);
      if (bar_x_out != nullptr) {
        linalg::gemm_nt<T>(Ni, feature_dim, context_units, bar_pre0.data(),
                           W0.data(), bar_x_out);
      }
    } else if (bar_x_out != nullptr) {
      std::vector<T> bar_h0(n_ctx);
      linalg::gemm_nt<T>(Ni, context_units, context_units, bar_pre1.data(),
                         W1.data(), bar_h0.data());
      std::vector<T> bar_pre0(n_ctx);
      #pragma omp simd
      for (size_t i = 0; i < n_ctx; ++i) {
        const T h = cache.h0[i];
        bar_pre0[i] = bar_h0[i] * (T(1) - h * h);
      }
      linalg::gemm_nt<T>(Ni, feature_dim, context_units, bar_pre0.data(),
                         W0.data(), bar_x_out);
    }
  }

  void serialize_into(std::vector<uint8_t> &out) const {
    if (!enabled()) return;
    serde_detail::append_fp_vec(out, W0);
    serde_detail::append_fp_vec(out, b0);
    serde_detail::append_fp_vec(out, W1);
    serde_detail::append_fp_vec(out, b1);
  }

  void deserialize_from(int feat_dim, int ctx_units, const uint8_t *data,
                        size_t len, size_t &off, uint32_t scalar_bytes) {
    feature_dim = feat_dim;
    context_units = ctx_units;
    W0.clear();
    b0.clear();
    W1.clear();
    b1.clear();
    if (feature_dim < 0 || feature_dim > kMaxCdeDim ||
        context_units < 0 || context_units > kMaxCdeDim) {
      throw std::runtime_error("TVBC::from_bytes: invalid ContextNet dims");
    }
    if (!enabled()) return;
    W0 = serde_detail::read_fp_vec<T>(data, len, off, scalar_bytes, "ctx.W0");
    b0 = serde_detail::read_fp_vec<T>(data, len, off, scalar_bytes, "ctx.b0");
    W1 = serde_detail::read_fp_vec<T>(data, len, off, scalar_bytes, "ctx.W1");
    b1 = serde_detail::read_fp_vec<T>(data, len, off, scalar_bytes, "ctx.b1");
    const size_t exp_w0 = serde_detail::checked_mul(
        static_cast<size_t>(feature_dim), static_cast<size_t>(context_units),
        "ctx.W0");
    const size_t exp_w1 = serde_detail::checked_mul(
        static_cast<size_t>(context_units), static_cast<size_t>(context_units),
        "ctx.W1");
    if (W0.size() != exp_w0 ||
        b0.size() != static_cast<size_t>(context_units) ||
        W1.size() != exp_w1 ||
        b1.size() != static_cast<size_t>(context_units)) {
      throw std::runtime_error("TVBC::from_bytes: ContextNet weight size mismatch");
    }
  }
};

template <typename T>
struct MadeBlock {
  int D = 0;
  int C_eff = 0;
  int out_per_dim = 2;
  std::vector<int> hidden_dims;
  std::vector<int32_t> perm;
  std::vector<int32_t> inv_perm;
  std::vector<std::vector<uint8_t>> masks;  // L + 1 binary masks

  // Weights:
  // W_in [H0, D], W_ctx_h0 [H0, C_eff], b_h [L][H_l], W_hidden [L-1][H_l, H_{l-1}],
  // W_out [D * P_out, H_{L-1}], W_ctx_out [D * P_out, C_eff], b_out [D * P_out]
  std::vector<T> W_in;
  std::vector<T> W_ctx_h0;
  std::vector<std::vector<T>> W_hidden;
  std::vector<std::vector<T>> b_h;
  std::vector<T> W_out;
  std::vector<T> W_ctx_out;
  std::vector<T> b_out;

  void init(int dim, int ctx_dim, int p_out, const std::vector<int> &hdims,
            int block_idx, PermuteKind perm_kind, PhiloxRng &rng) {
    if (dim <= 0 || hdims.empty()) {
      throw std::invalid_argument("MadeBlock: dim > 0 and non-empty hidden_dims required");
    }
    D = dim;
    C_eff = ctx_dim;
    out_per_dim = p_out;
    hidden_dims = hdims;
    const size_t L = hidden_dims.size();

    perm.resize(static_cast<size_t>(D));
    std::iota(perm.begin(), perm.end(), 0);
    if (perm_kind == PermuteKind::Alternating) {
      if (block_idx % 2 == 1) std::reverse(perm.begin(), perm.end());
    } else if (perm_kind == PermuteKind::Random) {
      rng.shuffle(perm);
    }
    inv_perm.resize(static_cast<size_t>(D));
    for (int d = 0; d < D; ++d) {
      inv_perm[static_cast<size_t>(perm[static_cast<size_t>(d)])] = d;
    }

    // Balanced autoregressive degrees in {0, ..., D-1} for every hidden layer.
    // Degree 0 depends strictly on context (non-linearly) and feeds every output d.
    std::vector<std::vector<int>> deg_h(L);
    for (size_t l = 0; l < L; ++l) {
      const int H = hidden_dims[l];
      if (H <= 0) {
        throw std::invalid_argument("MadeBlock: hidden layer width must be > 0");
      }
      deg_h[l].resize(static_cast<size_t>(H));
      for (int h = 0; h < H; ++h) {
        deg_h[l][static_cast<size_t>(h)] = (D > 1) ? (h % D) : 0;
      }
    }

    masks.resize(L + 1u);
    // Input -> layer 0: [H0, D]
    {
      const int H0 = hidden_dims[0];
      masks[0].resize(serde_detail::checked_mul(
          static_cast<size_t>(H0), static_cast<size_t>(D),
          "MadeBlock::init: masks[0]"));
      for (int h = 0; h < H0; ++h) {
        for (int d = 0; d < D; ++d) {
          masks[0][static_cast<size_t>(h) * D + d] =
              ((d + 1) <= deg_h[0][static_cast<size_t>(h)]) ? uint8_t{1} : uint8_t{0};
        }
      }
    }
    // Hidden -> Hidden: [H_l, H_{l-1}]
    for (size_t l = 1; l < L; ++l) {
      const int H_prev = hidden_dims[l - 1u];
      const int H_cur = hidden_dims[l];
      masks[l].resize(serde_detail::checked_mul(
          static_cast<size_t>(H_cur), static_cast<size_t>(H_prev),
          "MadeBlock::init: masks[l]"));
      for (int h = 0; h < H_cur; ++h) {
        for (int i = 0; i < H_prev; ++i) {
          masks[l][static_cast<size_t>(h) * H_prev + i] =
              (deg_h[l - 1u][static_cast<size_t>(i)] <=
               deg_h[l][static_cast<size_t>(h)])
                  ? uint8_t{1}
                  : uint8_t{0};
        }
      }
    }
    // Last hidden -> Output: [D * P_out, H_{L-1}]
    {
      const int H_last = hidden_dims.back();
      const int out_dim = D * out_per_dim;
      masks[L].resize(serde_detail::checked_mul(
          static_cast<size_t>(out_dim), static_cast<size_t>(H_last),
          "MadeBlock::init: masks[L]"));
      for (int d = 0; d < D; ++d) {
        for (int r = 0; r < out_per_dim; ++r) {
          const int row = d * out_per_dim + r;
          for (int h = 0; h < H_last; ++h) {
            masks[L][static_cast<size_t>(row) * H_last + h] =
                (deg_h.back()[static_cast<size_t>(h)] < (d + 1)) ? uint8_t{1}
                                                                 : uint8_t{0};
          }
        }
      }
    }

    constexpr double kWStd = 0.01;
    W_in.resize(serde_detail::checked_mul(
        static_cast<size_t>(hidden_dims[0]), static_cast<size_t>(D),
        "MadeBlock::init: W_in"));
    train_detail::fill_normal(rng, W_in, kWStd);
    if (C_eff > 0) {
      W_ctx_h0.resize(static_cast<size_t>(hidden_dims[0]) * C_eff);
      train_detail::fill_normal(rng, W_ctx_h0, kWStd);
    } else {
      W_ctx_h0.clear();
    }
    b_h.resize(L);
    for (size_t l = 0; l < L; ++l) {
      b_h[l].assign(static_cast<size_t>(hidden_dims[l]), T(0));
    }
    W_hidden.resize(L - 1u);
    for (size_t l = 1; l < L; ++l) {
      W_hidden[l - 1u].resize(static_cast<size_t>(hidden_dims[l]) *
                              hidden_dims[l - 1u]);
      train_detail::fill_normal(rng, W_hidden[l - 1u], kWStd);
    }
    const int out_dim = D * out_per_dim;
    W_out.resize(serde_detail::checked_mul(
        static_cast<size_t>(out_dim), static_cast<size_t>(hidden_dims.back()),
        "MadeBlock::init: W_out"));
    train_detail::fill_normal(rng, W_out, kWStd);
    if (C_eff > 0) {
      W_ctx_out.resize(static_cast<size_t>(out_dim) * C_eff);
      train_detail::fill_normal(rng, W_ctx_out, kWStd);
    } else {
      W_ctx_out.clear();
    }
    b_out.assign(static_cast<size_t>(out_dim), T(0));
  }

  /// @brief Collect raw pointers and sizes of all trainable parameter buffers.
  /// @param ptrs Output vector of parameter buffer pointers.
  /// @param sizes Output vector of corresponding element counts.
  /// @param is_weight Optional output flags (`1` = weight matrix, `0` = bias vector).
  /// @brief Collect raw pointers and sizes of all trainable encoder parameters.
  /// @param ptrs Output vector of parameter buffer pointers.
  /// @param sizes Output vector of corresponding element counts.
  /// @param is_weight Optional output flags (`1` = weight matrix, `0` = bias/LN/scale).
  void collect_params(std::vector<T *> &ptrs, std::vector<size_t> &sizes,
                      std::vector<uint8_t> *is_weight = nullptr) {
    auto push = [&](std::vector<T> &v, bool w) {
      ptrs.push_back(v.data());
      sizes.push_back(v.size());
      if (is_weight != nullptr) is_weight->push_back(w ? 1u : 0u);
    };
    push(W_in, true);
    if (C_eff > 0) push(W_ctx_h0, true);
    for (auto &wh : W_hidden) push(wh, true);
    for (auto &bh : b_h) push(bh, false);
    push(W_out, true);
    if (C_eff > 0) push(W_ctx_out, true);
    push(b_out, false);
  }

  struct Cache {
    int64_t N = 0;
    const T *p = nullptr;
    const T *ctx = nullptr;
    std::vector<T> W_in_masked;
    std::vector<std::vector<T>> W_hidden_masked;
    std::vector<T> W_out_masked;
    std::vector<std::vector<T>> hs;  // [L][N * H_l]
  };

  void forward(int64_t N, const T *p, const T *ctx, T *out, Cache &cache) const {
    const size_t L = hidden_dims.size();
    const int Ni = checked_int_from_size(N, "cde");
    const int H0 = hidden_dims[0];
    const int out_dim = D * out_per_dim;

    cache.N = N;
    cache.p = p;
    cache.ctx = ctx;

    cache.W_in_masked.resize(W_in.size());
    for (size_t i = 0; i < W_in.size(); ++i) {
      cache.W_in_masked[i] = masks[0][i] ? W_in[i] : T(0);
    }
    cache.W_hidden_masked.resize(L - 1u);
    for (size_t l = 1; l < L; ++l) {
      cache.W_hidden_masked[l - 1u].resize(W_hidden[l - 1u].size());
      for (size_t i = 0; i < W_hidden[l - 1u].size(); ++i) {
        cache.W_hidden_masked[l - 1u][i] =
            masks[l][i] ? W_hidden[l - 1u][i] : T(0);
      }
    }
    cache.W_out_masked.resize(W_out.size());
    for (size_t i = 0; i < W_out.size(); ++i) {
      cache.W_out_masked[i] = masks[L][i] ? W_out[i] : T(0);
    }

    cache.hs.resize(L);
    cache.hs[0].resize(static_cast<size_t>(N) * H0);
    linalg::gemm_nt<T>(Ni, H0, D, p, cache.W_in_masked.data(), cache.hs[0].data(),
                       b_h[0].data());
    if (C_eff > 0) {
      linalg::gemm_nt<T>(Ni, H0, C_eff, ctx, C_eff, W_ctx_h0.data(), C_eff,
                         cache.hs[0].data(), H0, T(1), T(1));
    }
    linalg::tanh_vec<T>(checked_int_from_size(cache.hs[0].size(), "cde"),
                        cache.hs[0].data(), cache.hs[0].data());

    for (size_t l = 1; l < L; ++l) {
      const int H_prev = hidden_dims[l - 1u];
      const int H_cur = hidden_dims[l];
      cache.hs[l].resize(static_cast<size_t>(N) * H_cur);
      linalg::gemm_nt<T>(Ni, H_cur, H_prev, cache.hs[l - 1u].data(),
                         cache.W_hidden_masked[l - 1u].data(),
                         cache.hs[l].data(), b_h[l].data());
      linalg::tanh_vec<T>(checked_int_from_size(cache.hs[l].size(), "cde"),
                          cache.hs[l].data(), cache.hs[l].data());
    }

    const int H_last = hidden_dims.back();
    linalg::gemm_nt<T>(Ni, out_dim, H_last, cache.hs.back().data(),
                       cache.W_out_masked.data(), out, b_out.data());
    if (C_eff > 0) {
      linalg::gemm_nt<T>(Ni, out_dim, C_eff, ctx, C_eff, W_ctx_out.data(), C_eff,
                         out, out_dim, T(1), T(1));
    }
  }

  void backward(const Cache &cache, const T *bar_out,
                std::vector<T *> &grad_ptrs, size_t &grad_idx, T *bar_p,
                T *bar_ctx, bool compute_weight_grads,
                bool compute_ctx_grad) const {
    const size_t L = hidden_dims.size();
    const int Ni = checked_int_from_size(cache.N, "cde");
    const int out_dim = D * out_per_dim;
    const int H_last = hidden_dims.back();

    // Locate gradient slices in exact collect_params order.
    T *dW_in = nullptr;
    T *dW_ctx_h0 = nullptr;
    std::vector<T *> dW_hidden(L - 1u, nullptr);
    std::vector<T *> db_h(L, nullptr);
    T *dW_out = nullptr;
    T *dW_ctx_out = nullptr;
    T *db_out = nullptr;
    if (compute_weight_grads) {
      dW_in = grad_ptrs[grad_idx++];
      if (C_eff > 0) dW_ctx_h0 = grad_ptrs[grad_idx++];
      for (size_t l = 0; l < L - 1u; ++l) dW_hidden[l] = grad_ptrs[grad_idx++];
      for (size_t l = 0; l < L; ++l) db_h[l] = grad_ptrs[grad_idx++];
      dW_out = grad_ptrs[grad_idx++];
      if (C_eff > 0) dW_ctx_out = grad_ptrs[grad_idx++];
      db_out = grad_ptrs[grad_idx++];

      linalg::gemm_tn<T>(out_dim, H_last, Ni, bar_out, cache.hs.back().data(),
                         dW_out);
      for (size_t i = 0; i < W_out.size(); ++i) {
        if (!masks[L][i]) dW_out[i] = T(0);
      }
      if (C_eff > 0) {
        linalg::gemm_tn<T>(out_dim, C_eff, Ni, bar_out, cache.ctx, dW_ctx_out);
      }
      linalg::sum_cols<T>(Ni, out_dim, bar_out, db_out);
    }

    if (compute_ctx_grad && C_eff > 0 && bar_ctx != nullptr) {
      linalg::gemm_nn<T>(Ni, C_eff, out_dim, bar_out, W_ctx_out.data(), bar_ctx);
    }

    std::vector<T> bar_h(static_cast<size_t>(cache.N) * H_last);
    linalg::gemm_nn<T>(Ni, H_last, out_dim, bar_out, cache.W_out_masked.data(),
                       bar_h.data());

    std::vector<T> bar_pre;
    for (size_t l = L - 1u; l >= 1u; --l) {
      const int H_cur = hidden_dims[l];
      const int H_prev = hidden_dims[l - 1u];
      const size_t n_cur = static_cast<size_t>(cache.N) * H_cur;
      bar_pre.resize(n_cur);
      const T *hl = cache.hs[l].data();
      #pragma omp simd
      for (size_t i = 0; i < n_cur; ++i) {
        const T hv = hl[i];
        bar_pre[i] = bar_h[i] * (T(1) - hv * hv);
      }
      if (compute_weight_grads) {
        linalg::gemm_tn<T>(H_cur, H_prev, Ni, bar_pre.data(),
                           cache.hs[l - 1u].data(), dW_hidden[l - 1u]);
        for (size_t i = 0; i < W_hidden[l - 1u].size(); ++i) {
          if (!masks[l][i]) dW_hidden[l - 1u][i] = T(0);
        }
        linalg::sum_cols<T>(Ni, H_cur, bar_pre.data(), db_h[l]);
      }
      bar_h.resize(static_cast<size_t>(cache.N) * H_prev);
      linalg::gemm_nn<T>(Ni, H_prev, H_cur, bar_pre.data(),
                         cache.W_hidden_masked[l - 1u].data(), bar_h.data());
    }

    // Layer 0
    const int H0 = hidden_dims[0];
    const size_t n_h0 = static_cast<size_t>(cache.N) * H0;
    bar_pre.resize(n_h0);
    const T *h0 = cache.hs[0].data();
    #pragma omp simd
    for (size_t i = 0; i < n_h0; ++i) {
      const T hv = h0[i];
      bar_pre[i] = bar_h[i] * (T(1) - hv * hv);
    }
    if (compute_weight_grads) {
      linalg::gemm_tn<T>(H0, D, Ni, bar_pre.data(), cache.p, dW_in);
      for (size_t i = 0; i < W_in.size(); ++i) {
        if (!masks[0][i]) dW_in[i] = T(0);
      }
      if (C_eff > 0) {
        linalg::gemm_tn<T>(H0, C_eff, Ni, bar_pre.data(), cache.ctx, dW_ctx_h0);
      }
      linalg::sum_cols<T>(Ni, H0, bar_pre.data(), db_h[0]);
    }
    if (bar_p != nullptr) {
      linalg::gemm_nn<T>(Ni, D, H0, bar_pre.data(), cache.W_in_masked.data(),
                         bar_p);
    }
    if (compute_ctx_grad && C_eff > 0 && bar_ctx != nullptr) {
      linalg::gemm_nn<T>(Ni, C_eff, H0, bar_pre.data(), H0, W_ctx_h0.data(),
                         C_eff, bar_ctx, C_eff, T(1), T(1));
    }
  }

  void serialize_into(std::vector<uint8_t> &out) const {
    serde_detail::append_i32_vec(out, perm);
    serde_detail::append_i32_vec(out, inv_perm);
    serde_detail::append_u32(out, static_cast<uint32_t>(masks.size()));
    for (const auto &m : masks) serde_detail::append_u8_vec(out, m);
    serde_detail::append_fp_vec(out, W_in);
    if (C_eff > 0) serde_detail::append_fp_vec(out, W_ctx_h0);
    for (const auto &wh : W_hidden) serde_detail::append_fp_vec(out, wh);
    for (const auto &bh : b_h) serde_detail::append_fp_vec(out, bh);
    serde_detail::append_fp_vec(out, W_out);
    if (C_eff > 0) serde_detail::append_fp_vec(out, W_ctx_out);
    serde_detail::append_fp_vec(out, b_out);
  }

  void deserialize_from(int dim, int ctx_dim, int p_out,
                        const std::vector<int> &hdims, const uint8_t *data,
                        size_t len, size_t &off, uint32_t scalar_bytes) {
    D = dim;
    C_eff = ctx_dim;
    out_per_dim = p_out;
    hidden_dims = hdims;
    const size_t L = hidden_dims.size();

    perm = serde_detail::read_i32_vec(data, len, off, "made.perm");
    inv_perm = serde_detail::read_i32_vec(data, len, off, "made.inv_perm");
    if (perm.size() != static_cast<size_t>(D) ||
        inv_perm.size() != static_cast<size_t>(D)) {
      throw std::runtime_error("TVBC::from_bytes: invalid MADE permutation length");
    }
    std::vector<uint8_t> seen(static_cast<size_t>(D), 0u);
    for (int d = 0; d < D; ++d) {
      const int32_t pd = perm[static_cast<size_t>(d)];
      if (pd < 0 || pd >= D || seen[static_cast<size_t>(pd)] != 0u ||
          inv_perm[static_cast<size_t>(pd)] != d) {
        throw std::runtime_error("TVBC::from_bytes: invalid MADE permutation");
      }
      seen[static_cast<size_t>(pd)] = 1u;
    }

    const uint32_t n_masks =
        serde_detail::read_u32(data, len, off, "made.n_masks");
    if (n_masks != L + 1u) {
      throw std::runtime_error("TVBC::from_bytes: invalid MADE mask count");
    }
    masks.resize(n_masks);
    for (uint32_t m = 0; m < n_masks; ++m) {
      masks[m] = serde_detail::read_u8_vec(data, len, off, "made.mask");
    }

    auto read_w = [&](const char *nm) {
      return serde_detail::read_fp_vec<T>(data, len, off, scalar_bytes, nm);
    };
    W_in = read_w("made.W_in");
    if (C_eff > 0) W_ctx_h0 = read_w("made.W_ctx_h0");
    else W_ctx_h0.clear();
    W_hidden.resize(L - 1u);
    for (size_t l = 1; l < L; ++l) W_hidden[l - 1u] = read_w("made.W_hidden");
    b_h.resize(L);
    for (size_t l = 0; l < L; ++l) b_h[l] = read_w("made.b_h");
    W_out = read_w("made.W_out");
    if (C_eff > 0) W_ctx_out = read_w("made.W_ctx_out");
    else W_ctx_out.clear();
    b_out = read_w("made.b_out");

    // Validate exact shapes.
    const int out_dim = checked_int_from_size(
        serde_detail::checked_mul(static_cast<size_t>(D),
                                  static_cast<size_t>(out_per_dim),
                                  "MadeBlock::from_bytes: out_dim"),
        "MadeBlock::from_bytes: out_dim");
    const size_t exp_m0 = serde_detail::checked_mul(
        static_cast<size_t>(hidden_dims[0]), static_cast<size_t>(D),
        "MadeBlock::from_bytes: masks[0]");
    const size_t exp_ctx0 = serde_detail::checked_mul(
        static_cast<size_t>(hidden_dims[0]), static_cast<size_t>(C_eff),
        "MadeBlock::from_bytes: W_ctx_h0");
    if (masks[0].size() != exp_m0 ||
        W_in.size() != masks[0].size() ||
        (C_eff > 0 && W_ctx_h0.size() != exp_ctx0)) {
      throw std::runtime_error("TVBC::from_bytes: MADE input shape mismatch");
    }
    for (size_t l = 1; l < L; ++l) {
      const size_t exp = serde_detail::checked_mul(
          static_cast<size_t>(hidden_dims[l]),
          static_cast<size_t>(hidden_dims[l - 1u]),
          "MadeBlock::from_bytes: hidden");
      if (masks[l].size() != exp || W_hidden[l - 1u].size() != exp) {
        throw std::runtime_error("TVBC::from_bytes: MADE hidden shape mismatch");
      }
    }
    for (size_t l = 0; l < L; ++l) {
      if (b_h[l].size() != static_cast<size_t>(hidden_dims[l])) {
        throw std::runtime_error("TVBC::from_bytes: MADE bias shape mismatch");
      }
    }
    const size_t exp_mL = serde_detail::checked_mul(
        static_cast<size_t>(out_dim), static_cast<size_t>(hidden_dims.back()),
        "MadeBlock::from_bytes: masks[L]");
    const size_t exp_ctx_out = serde_detail::checked_mul(
        static_cast<size_t>(out_dim), static_cast<size_t>(C_eff),
        "MadeBlock::from_bytes: W_ctx_out");
    if (masks[L].size() != exp_mL ||
        W_out.size() != masks[L].size() ||
        (C_eff > 0 && W_ctx_out.size() != exp_ctx_out) ||
        b_out.size() != static_cast<size_t>(out_dim)) {
      throw std::runtime_error("TVBC::from_bytes: MADE output shape mismatch");
    }
  }
};

}  // namespace made_detail

// ---------------------------------------------------------------------------
// 1. Mixture Density Network (MdnEstimator<T>)
// ---------------------------------------------------------------------------
/// @brief Full-covariance Mixture Density Network conditional density estimator `q(theta | x)`.
/// @tparam T Floating-point scalar type (`float` or `double`).
template <typename T>
class MdnEstimator {
 public:
  /// @brief Default-construct an unconfigured MDN estimator.
  MdnEstimator() = default;
  /// @brief Construct and validate an MDN estimator.
  /// @param param_dim Target parameter dimension (`>= 1`).
  /// @param feature_dim Conditioning feature dimension (`>= 0`).
  /// @param n_components Number of Gaussian mixture components (`>= 1`).
  /// @param hidden_dims MLP hidden layer widths.
  /// @param diag_floor Minimum precision Cholesky diagonal floor (`> 0`).
  /// @param log_diag_limit Clamping bound on raw log-diagonal outputs (`> 0`).
  MdnEstimator(int param_dim, int feature_dim, int n_components = 5,
               std::vector<int> hidden_dims = {32, 32},
               double diag_floor = 1e-4, double log_diag_limit = 20.0)
      : param_dim_(param_dim),
        feature_dim_(feature_dim),
        n_components_(n_components),
        hidden_dims_(std::move(hidden_dims)),
        diag_floor_(diag_floor),
        log_diag_limit_(log_diag_limit) {
    validate_config();
  }

  /// @brief Return target parameter dimension.
  int param_dim() const { return param_dim_; }
  /// @brief Return conditioning feature dimension.
  int feature_dim() const { return feature_dim_; }
  /// @brief Return number of Gaussian mixture components.
  int n_components() const { return n_components_; }
  /// @brief Return configured MLP hidden layer widths.
  const std::vector<int> &hidden_dims() const { return hidden_dims_; }
  /// @brief Return `true` if weights are initialized or trained.
  bool is_trained() const { return is_trained_; }
  /// @brief Return recorded training history.
  const TrainHistory &history() const { return history_; }
  /// @brief Return training loss curve across epochs.
  const std::vector<double> &loss_history() const { return history_.loss_history; }
  /// @brief Return validation loss curve across evaluation checkpoints.
  const std::vector<double> &val_loss_history() const {
    return history_.val_loss_history;
  }

  /// @brief Replace MLP hidden layer widths and mark estimator untrained.
  /// @param hd New hidden layer widths.
  void set_hidden_dims(const std::vector<int> &hd) {
    auto old = std::move(hidden_dims_);
    hidden_dims_ = hd;
    try {
      validate_config();
    } catch (...) {
      hidden_dims_ = std::move(old);
      throw;
    }
    is_trained_ = false;
  }
  /// @brief Record external training history @p h and mark estimator trained.
  /// @param h Training history to store.
  void set_trained(const TrainHistory &h) {
    history_ = h;
    is_trained_ = true;
  }

  /// @brief Initialize network weights deterministically from @p seed.
  /// @param seed Deterministic Philox4x32 RNG seed.
  void init_weights(uint64_t seed) {
    is_trained_ = false;
    validate_config();
    PhiloxRng rng(seed, 11u);
    const size_t L = hidden_dims_.size();
    W_h_.resize(L);
    b_h_.resize(L);
    int in_sz = feature_dim_;
    for (size_t l = 0; l < L; ++l) {
      const int out_sz = hidden_dims_[l];
      W_h_[l].resize(serde_detail::checked_mul(
          static_cast<size_t>(in_sz), static_cast<size_t>(out_sz),
          "MdnEstimator::init: W_h"));
      b_h_[l].assign(static_cast<size_t>(out_sz), T(0));
      train_detail::fill_normal(
          rng, W_h_[l], std::sqrt(2.0 / static_cast<double>(std::max(1, in_sz))));
      in_sz = out_sz;
    }

    const int K = n_components_;
    const int D = param_dim_;
    const int n_off = static_cast<int>(
        static_cast<int64_t>(D) * static_cast<int64_t>(D - 1) / 2);

    W_logits_.resize(serde_detail::checked_mul(
        static_cast<size_t>(in_sz), static_cast<size_t>(K),
        "MdnEstimator::init: W_logits"));
    b_logits_.assign(static_cast<size_t>(K), T(0));
    W_mu_.resize(serde_detail::checked_mul(
        serde_detail::checked_mul(static_cast<size_t>(in_sz),
                                  static_cast<size_t>(K),
                                  "MdnEstimator::init: K"),
        static_cast<size_t>(D), "MdnEstimator::init: W_mu"));
    b_mu_.assign(static_cast<size_t>(K) * D, T(0));
    W_ld_.resize(serde_detail::checked_mul(
        serde_detail::checked_mul(static_cast<size_t>(in_sz),
                                  static_cast<size_t>(K),
                                  "MdnEstimator::init: K"),
        static_cast<size_t>(D), "MdnEstimator::init: W_ld"));
    b_ld_.assign(static_cast<size_t>(K) * D, T(0));

    train_detail::fill_normal(rng, W_logits_, 0.01);
    train_detail::fill_normal(rng, W_mu_, 0.01);
    train_detail::fill_normal(rng, W_ld_, 0.01);

    if (n_off > 0) {
      W_off_.resize(serde_detail::checked_mul(
          serde_detail::checked_mul(static_cast<size_t>(in_sz),
                                    static_cast<size_t>(K),
                                    "MdnEstimator::init: K"),
          static_cast<size_t>(n_off), "MdnEstimator::init: W_off"));
      b_off_.assign(static_cast<size_t>(K) * n_off, T(0));
      train_detail::fill_normal(rng, W_off_, 0.01);
    } else {
      W_off_.clear();
      b_off_.clear();
    }
    is_trained_ = true;
  }

  /// @brief Collect raw pointers and sizes of all trainable MDN parameter buffers.
  /// @param ptrs Output vector of parameter buffer pointers.
  /// @param sizes Output vector of corresponding element counts.
  /// @param is_weight Optional output flags (`1` = weight matrix, `0` = bias vector).
  void collect_params(std::vector<T *> &ptrs, std::vector<size_t> &sizes,
                      std::vector<uint8_t> *is_weight = nullptr) {
    auto push = [&](std::vector<T> &v, bool w) {
      ptrs.push_back(v.data());
      sizes.push_back(v.size());
      if (is_weight != nullptr) is_weight->push_back(w ? 1u : 0u);
    };
    for (size_t l = 0; l < W_h_.size(); ++l) {
      push(W_h_[l], true);
      push(b_h_[l], false);
    }
    push(W_logits_, true);
    push(b_logits_, false);
    push(W_mu_, true);
    push(b_mu_, false);
    push(W_ld_, true);
    push(b_ld_, false);
    if (param_dim_ > 1) {
      push(W_off_, true);
      push(b_off_, false);
    }
  }

  /// @brief Fit MDN weights on `(theta, x)` dataset via Adam and early stopping.
  /// @param theta Contiguous `[N, param_dim]` parameter matrix.
  /// @param x Contiguous `[N, feature_dim]` conditioning feature matrix.
  /// @param N Number of samples.
  /// @param cfg Training configuration.
  /// @return Optimization loss history.
  TrainHistory fit(const T *theta, const T *x, int64_t N,
                   const TrainConfig &cfg = TrainConfig{}) {
    return train_detail::fit_estimator_loop(*this, theta, x, N, feature_dim_,
                                              cfg);
  }

  /// @brief Compute mean NLL and accumulate parameter gradients into @p grad_ptrs.
  /// @param theta Contiguous `[N, param_dim]` parameter matrix.
  /// @param x Contiguous `[N, feature_dim]` feature matrix.
  /// @param N Batch size.
  /// @param grad_ptrs Gradient buffers aligned with @ref collect_params.
  /// @return Mean negative log-likelihood over the batch.
  double loss_and_grad_flat(const T *theta, const T *x, int64_t N,
                            std::vector<T *> &grad_ptrs) const {
    std::vector<T> lp(static_cast<size_t>(N));
    std::vector<T> bar_lp(static_cast<size_t>(N),
                          static_cast<T>(-1.0 / static_cast<double>(N)));
    forward_and_backward_impl(theta, x, N, bar_lp.data(), lp.data(), nullptr,
                              nullptr, &grad_ptrs, true);
    double sum = 0.0;
    for (T v : lp) sum += static_cast<double>(v);
    return -sum / static_cast<double>(N);
  }

  /// @brief Evaluate mean negative log-likelihood over a batch without gradients.
  /// @param theta Contiguous `[N, param_dim]` parameter matrix.
  /// @param x Contiguous `[N, feature_dim]` feature matrix.
  /// @param N Batch size.
  /// @return Mean negative log-likelihood.
  double eval_loss_flat(const T *theta, const T *x, int64_t N) const {
    std::vector<T> lp(static_cast<size_t>(N));
    log_prob(theta, x, N, lp.data());
    double sum = 0.0;
    for (T v : lp) sum += static_cast<double>(v);
    return -sum / static_cast<double>(N);
  }

  /// @brief Evaluate conditional log-density `log q(theta | x)` for @p N queries.
  /// @param theta Contiguous `[N, param_dim]` query parameters.
  /// @param x Contiguous `[N, feature_dim]` conditioning features.
  /// @param N Number of queries.
  /// @param out_lp Output buffer of length @p N.
  void log_prob(const T *theta, const T *x, int64_t N, T *out_lp) const {
    ensure_ready();
    forward_and_backward_impl(theta, x, N, nullptr, out_lp, nullptr, nullptr,
                              nullptr, false);
  }

  /// @brief Evaluate `log q(theta | x)` and `grad_theta log q(theta | x)`.
  /// @param theta Contiguous `[N, param_dim]` query parameters.
  /// @param x Contiguous `[N, feature_dim]` conditioning features.
  /// @param N Number of queries.
  /// @param out_lp Output log-probability buffer of length @p N.
  /// @param out_grad_theta Output gradient buffer `[N, param_dim]`.
  void log_prob_and_grad_theta(const T *theta, const T *x, int64_t N,
                               T *out_lp, T *out_grad_theta) const {
    ensure_ready();
    std::vector<T> bar_lp(static_cast<size_t>(N), T(1));
    forward_and_backward_impl(theta, x, N, bar_lp.data(), out_lp,
                              out_grad_theta, nullptr, nullptr, false);
  }

  /// @brief Evaluate `log q(theta | x)` along with gradients wrt both `theta` and `x`.
  /// @param theta Contiguous `[N, param_dim]` query parameters.
  /// @param x Contiguous `[N, feature_dim]` conditioning features.
  /// @param N Number of queries.
  /// @param out_lp Output log-probability buffer of length @p N.
  /// @param out_grad_theta Output gradient buffer `[N, param_dim]`.
  /// @param out_grad_x Output gradient buffer `[N, feature_dim]`.
  void log_prob_and_grad_theta_x(const T *theta, const T *x, int64_t N,
                                 T *out_lp, T *out_grad_theta,
                                 T *out_grad_x) const {
    ensure_ready();
    std::vector<T> bar_lp(static_cast<size_t>(N), T(1));
    forward_and_backward_impl(theta, x, N, bar_lp.data(), out_lp,
                              out_grad_theta, out_grad_x, nullptr, false);
  }

  /// @brief Draw conditional posterior samples from `q(theta | x_cond)`.
  /// @param x_cond Conditioning feature matrix `[n_cond, feature_dim]`.
  /// @param n_cond Number of conditioning contexts.
  /// @param n_samples Number of posterior samples per context.
  /// @param seed Deterministic Philox4x32 RNG seed.
  /// @param out_samples Output buffer `[n_cond * n_samples, param_dim]`.
  void sample(const T *x_cond, int64_t n_cond, int64_t n_samples, uint64_t seed,
              T *out_samples) const {
    ensure_ready();
    if (n_cond <= 0 || n_samples <= 0) return;

    const int K = n_components_;
    const int D = param_dim_;
    const int n_off = static_cast<int>(
        static_cast<int64_t>(D) * static_cast<int64_t>(D - 1) / 2);

    std::vector<std::vector<T>> hs;
    std::vector<T> log_pi, pi, mu, diag, off;
    forward_params(x_cond, n_cond, hs, log_pi, pi, mu, diag, off);

    const size_t total_out = serde_detail::checked_mul(
        serde_detail::checked_mul(static_cast<size_t>(n_cond),
                                  static_cast<size_t>(n_samples),
                                  "MdnEstimator::sample: total"),
        static_cast<size_t>(D), "MdnEstimator::sample: out_samples");
    (void)total_out;
    PhiloxRng rng(seed, 31u);
    std::vector<T> L_mat(
        serde_detail::checked_mul(static_cast<size_t>(D), static_cast<size_t>(D),
                                  "MdnEstimator::sample: L_mat"),
        T(0));
    std::vector<T> z(static_cast<size_t>(D));
    std::vector<T> delta(static_cast<size_t>(D));

    for (int64_t n = 0; n < n_cond; ++n) {
      const T *pi_n = pi.data() + static_cast<size_t>(n) * K;
      const T *mu_n = mu.data() + static_cast<size_t>(n) * K * D;
      const T *diag_n = diag.data() + static_cast<size_t>(n) * K * D;
      const T *off_n =
          (n_off > 0) ? (off.data() + static_cast<size_t>(n) * K * n_off) : nullptr;

      for (int64_t s = 0; s < n_samples; ++s) {
        const double u = rng.uniform01();
        int chosen = K - 1;
        double cdf = 0.0;
        for (int k = 0; k < K; ++k) {
          cdf += static_cast<double>(pi_n[k]);
          if (u <= cdf) {
            chosen = k;
            break;
          }
        }

        // Build upper-triangular L_prec for component `chosen`.
        std::fill(L_mat.begin(), L_mat.end(), T(0));
        const T *dk = diag_n + static_cast<size_t>(chosen) * D;
        for (int i = 0; i < D; ++i) {
          L_mat[static_cast<size_t>(i) * D + i] = dk[i];
        }
        if (n_off > 0) {
          const T *ok = off_n + static_cast<size_t>(chosen) * n_off;
          int idx = 0;
          for (int i = 0; i < D; ++i) {
            for (int j = i + 1; j < D; ++j) {
              L_mat[static_cast<size_t>(i) * D + j] = ok[idx++];
            }
          }
        }

        for (int d = 0; d < D; ++d) z[static_cast<size_t>(d)] = static_cast<T>(rng.normal());
        linalg::trsv_upper<T>(D, L_mat.data(), z.data(), delta.data());

        const T *mk = mu_n + static_cast<size_t>(chosen) * D;
        T *dst = out_samples +
                 (static_cast<size_t>(n) * static_cast<size_t>(n_samples) +
                  static_cast<size_t>(s)) *
                     D;
        for (int d = 0; d < D; ++d) dst[d] = mk[d] + delta[static_cast<size_t>(d)];
      }
    }
  }

  /// @brief Serialize MDN configuration, weights, and training history to TVBC v1 bytes.
  /// @return Serialized byte buffer.
  std::vector<uint8_t> to_bytes() const {
    validate_config();
    std::vector<uint8_t> out;
    serde_detail::append_tvbc_header(out, CdeKind::MDN, param_dim_,
                                     feature_dim_, 0, 0,
                                     static_cast<uint32_t>(sizeof(T)),
                                     is_trained_);
    serde_detail::append_i32(out, static_cast<int32_t>(n_components_));
    serde_detail::append_f64(out, diag_floor_);
    serde_detail::append_f64(out, log_diag_limit_);
    serde_detail::append_u32(out, static_cast<uint32_t>(hidden_dims_.size()));
    for (int h : hidden_dims_) serde_detail::append_i32(out, static_cast<int32_t>(h));

    if (is_trained_) {
      for (size_t l = 0; l < W_h_.size(); ++l) {
        serde_detail::append_fp_vec(out, W_h_[l]);
        serde_detail::append_fp_vec(out, b_h_[l]);
      }
      serde_detail::append_fp_vec(out, W_logits_);
      serde_detail::append_fp_vec(out, b_logits_);
      serde_detail::append_fp_vec(out, W_mu_);
      serde_detail::append_fp_vec(out, b_mu_);
      serde_detail::append_fp_vec(out, W_ld_);
      serde_detail::append_fp_vec(out, b_ld_);
      if (param_dim_ > 1) {
        serde_detail::append_fp_vec(out, W_off_);
        serde_detail::append_fp_vec(out, b_off_);
      }
    }
    serde_detail::append_history(out, history_);
    return out;
  }

  /// @brief Deserialize an @ref MdnEstimator from @p data at offset @p off using pre-read @p hdr.
  /// @param data Serialized TVBC byte buffer.
  /// @param len Byte length of @p data.
  /// @param off Read offset updated past the MDN payload.
  /// @param hdr Parsed TVBC header.
  /// @return Reconstructed estimator.
  static MdnEstimator<T> from_bytes_at(const uint8_t *data, size_t len,
                                       size_t &off,
                                       const serde_detail::TvbcHeader &hdr) {
    if (hdr.kind != CdeKind::MDN) {
      throw std::runtime_error("TVBC::from_bytes: expected MDN kind");
    }
    if (hdr.seq_len != 0 || hdr.token_dim != 0) {
      throw std::runtime_error("TVBC::from_bytes: unexpected token dims for MDN");
    }
    const int K = static_cast<int>(serde_detail::read_i32(data, len, off, "mdn.K"));
    if (K <= 0 || K > kMaxCdeDim) {
      throw std::runtime_error("TVBC::from_bytes: invalid mdn.K");
    }
    const double dfloor = serde_detail::read_f64(data, len, off, "mdn.diag_floor");
    const double ldlim = serde_detail::read_f64(data, len, off, "mdn.ld_limit");
    const uint32_t n_h = serde_detail::read_u32(data, len, off, "mdn.n_hidden");
    if (n_h > static_cast<uint32_t>(kMaxCdeDim) || n_h > (len - off) / 4u) {
      throw std::runtime_error("TVBC::from_bytes: mdn.n_hidden exceeds buffer");
    }
    std::vector<int> hdims(n_h);
    for (uint32_t i = 0; i < n_h; ++i) {
      hdims[i] = static_cast<int>(serde_detail::read_i32(data, len, off, "mdn.hdim"));
    }
    MdnEstimator<T> est(hdr.param_dim, hdr.feature_dim, K, std::move(hdims),
                        dfloor, ldlim);
    est.is_trained_ = hdr.is_trained;
    if (est.is_trained_) {
      const size_t L = est.hidden_dims_.size();
      est.W_h_.resize(L);
      est.b_h_.resize(L);
      int in_sz = est.feature_dim_;
      for (size_t l = 0; l < L; ++l) {
        const int out_sz = est.hidden_dims_[l];
        est.W_h_[l] = serde_detail::read_fp_vec<T>(data, len, off, hdr.scalar_bytes, "mdn.Wh");
        est.b_h_[l] = serde_detail::read_fp_vec<T>(data, len, off, hdr.scalar_bytes, "mdn.bh");
        const size_t expected_w = serde_detail::checked_mul(
            static_cast<size_t>(in_sz), static_cast<size_t>(out_sz), "mdn.Wh");
        if (est.W_h_[l].size() != expected_w ||
            est.b_h_[l].size() != static_cast<size_t>(out_sz)) {
          throw std::runtime_error("TVBC::from_bytes: MDN hidden weight size mismatch");
        }
        in_sz = out_sz;
      }
      auto read_w = [&](const char *nm) {
        return serde_detail::read_fp_vec<T>(data, len, off, hdr.scalar_bytes, nm);
      };
      est.W_logits_ = read_w("mdn.W_logits");
      est.b_logits_ = read_w("mdn.b_logits");
      est.W_mu_ = read_w("mdn.W_mu");
      est.b_mu_ = read_w("mdn.b_mu");
      est.W_ld_ = read_w("mdn.W_ld");
      est.b_ld_ = read_w("mdn.b_ld");
      const int D = est.param_dim_;
      const size_t n_off =
          static_cast<size_t>(D) * static_cast<size_t>(D - 1) / 2u;
      const size_t k_sz = static_cast<size_t>(K);
      const size_t kd_sz = serde_detail::checked_mul(k_sz, static_cast<size_t>(D), "mdn.KD");
      const size_t in_k_sz = serde_detail::checked_mul(static_cast<size_t>(in_sz), k_sz, "mdn.inK");
      const size_t in_kd_sz = serde_detail::checked_mul(static_cast<size_t>(in_sz), kd_sz, "mdn.inKD");
      if (est.W_logits_.size() != in_k_sz ||
          est.b_logits_.size() != k_sz ||
          est.W_mu_.size() != in_kd_sz ||
          est.b_mu_.size() != kd_sz ||
          est.W_ld_.size() != in_kd_sz ||
          est.b_ld_.size() != kd_sz) {
        throw std::runtime_error("TVBC::from_bytes: MDN output weight size mismatch");
      }
      if (n_off > 0u) {
        est.W_off_ = read_w("mdn.W_off");
        est.b_off_ = read_w("mdn.b_off");
        const size_t ko_sz = serde_detail::checked_mul(k_sz, n_off, "mdn.Koff");
        const size_t in_ko_sz = serde_detail::checked_mul(static_cast<size_t>(in_sz), ko_sz, "mdn.inKoff");
        if (est.W_off_.size() != in_ko_sz ||
            est.b_off_.size() != ko_sz) {
          throw std::runtime_error("TVBC::from_bytes: MDN offdiag weight size mismatch");
        }
      }
    }
    est.history_ = serde_detail::read_history(data, len, off);
    return est;
  }

  /// @brief Deserialize a standalone @ref MdnEstimator from a complete TVBC byte buffer.
  /// @param data Serialized TVBC byte buffer.
  /// @param len Byte length of @p data.
  /// @return Reconstructed estimator.
  static MdnEstimator<T> from_bytes(const uint8_t *data, size_t len) {
    size_t off = 0u;
    const auto hdr = serde_detail::read_tvbc_header(data, len, off);
    auto est = from_bytes_at(data, len, off, hdr);
    if (off != len) {
      throw std::runtime_error("TVBC::from_bytes: unexpected trailing bytes");
    }
    return est;
  }

 private:
  int param_dim_ = 0;
  int feature_dim_ = 0;
  int n_components_ = 5;
  std::vector<int> hidden_dims_{32, 32};
  double diag_floor_ = 1e-4;
  double log_diag_limit_ = 20.0;

  std::vector<std::vector<T>> W_h_;
  std::vector<std::vector<T>> b_h_;
  std::vector<T> W_logits_, b_logits_;
  std::vector<T> W_mu_, b_mu_;
  std::vector<T> W_ld_, b_ld_;
  std::vector<T> W_off_, b_off_;

  bool is_trained_ = false;
  TrainHistory history_;

 public:
  /// @brief Validate MDN dimensions, component count, and hyperparameter bounds.
  /// @throws std::invalid_argument On invalid dimensions or hyperparameters.
  void validate_config() const {
    if (param_dim_ <= 0 || param_dim_ > kMaxCdeDim ||
        feature_dim_ < 0 || feature_dim_ > kMaxCdeDim) {
      throw std::invalid_argument(
          "MdnEstimator: param_dim in [1, 65536] and feature_dim in [0, 65536] required");
    }
    if (n_components_ <= 0 || n_components_ > kMaxCdeDim) {
      throw std::invalid_argument("MdnEstimator: n_components must be in [1, 65536]");
    }
    const size_t n_off_sz =
        static_cast<size_t>(param_dim_) * static_cast<size_t>(param_dim_ - 1) / 2u;
    (void)checked_int_from_size(
        serde_detail::checked_mul(static_cast<size_t>(n_components_),
                                  static_cast<size_t>(param_dim_), "MdnEstimator: K*D"),
        "MdnEstimator: K*D");
    if (n_off_sz > 0u) {
      (void)checked_int_from_size(
          serde_detail::checked_mul(static_cast<size_t>(n_components_), n_off_sz,
                                    "MdnEstimator: K*n_off"),
          "MdnEstimator: K*n_off");
    }
    int prev_dim = feature_dim_;
    for (int h : hidden_dims_) {
      if (h <= 0 || h > kMaxCdeDim) {
        throw std::invalid_argument("MdnEstimator: hidden_dims must be in [1, 65536]");
      }
      (void)serde_detail::checked_mul(
          static_cast<size_t>(prev_dim), static_cast<size_t>(h), "MdnEstimator: hidden weight");
      prev_dim = h;
    }
    if (diag_floor_ < 0.0 || !std::isfinite(diag_floor_) ||
        !(log_diag_limit_ > 0.0) || !std::isfinite(log_diag_limit_)) {
      throw std::invalid_argument("MdnEstimator: invalid diag_floor or log_diag_limit");
    }
  }

  /// @brief Ensure model weights are initialized or loaded; throws otherwise.
  /// @throws std::runtime_error If model is not trained.
  void ensure_ready() const {
    if (!is_trained_) {
      throw std::runtime_error("MdnEstimator: model is not trained");
    }
  }

  /// @brief Run forward pass to compute MDN mixture weights, means, diagonals, and Cholesky off-diagonals.
  /// @param x Conditioning feature matrix `[N, feature_dim]`.
  /// @param N Batch size.
  /// @param hs Hidden activation stack `[L + 1]`.
  /// @param log_pi Output log mixture weights `[N, K]`.
  /// @param pi Output normalized mixture weights `[N, K]`.
  /// @param mu Output component means `[N, K, D]`.
  /// @param diag Output component Cholesky diagonals `[N, K, D]`.
  /// @param off Output component Cholesky strict lower triangles `[N, K, n_off]`.
  /// @param exp_ld_out Optional exponentiated clamped log-diagonals `[N, K, D]`.
  /// @param ld_mask_out Optional clamp-interior indicator flags (`1` inside, `0` clamped/NaN).
  void forward_params(const T *x, int64_t N, std::vector<std::vector<T>> &hs,
                      std::vector<T> &log_pi, std::vector<T> &pi,
                      std::vector<T> &mu, std::vector<T> &diag,
                      std::vector<T> &off,
                      std::vector<T> *exp_ld_out = nullptr,
                      std::vector<uint8_t> *ld_mask_out = nullptr) const {
    const size_t L = hidden_dims_.size();
    const int Ni = checked_int_from_size(N, "cde");
    hs.resize(L + 1u);
    hs[0].assign(x, x + static_cast<size_t>(N) * feature_dim_);
    int in_sz = feature_dim_;
    for (size_t l = 0; l < L; ++l) {
      const int out_sz = hidden_dims_[l];
      hs[l + 1u].resize(static_cast<size_t>(N) * out_sz);
      linalg::gemm_nn<T>(Ni, out_sz, in_sz, hs[l].data(), W_h_[l].data(),
                         hs[l + 1u].data(), b_h_[l].data());
      linalg::tanh_vec<T>(checked_int_from_size(hs[l + 1u].size(), "cde"),
                          hs[l + 1u].data(), hs[l + 1u].data());
      in_sz = out_sz;
    }

    const T *h = hs.back().data();
    const int K = n_components_;
    const int D = param_dim_;
    const int n_off = static_cast<int>(
        static_cast<int64_t>(D) * static_cast<int64_t>(D - 1) / 2);

    std::vector<T> logits(static_cast<size_t>(N) * K);
    linalg::gemm_nn<T>(Ni, K, in_sz, h, W_logits_.data(), logits.data(),
                       b_logits_.data());
    log_pi.resize(logits.size());
    pi.resize(logits.size());
    linalg::log_softmax_rows<T>(Ni, K, logits.data(), log_pi.data(), pi.data());

    mu.resize(static_cast<size_t>(N) * K * D);
    linalg::gemm_nn<T>(Ni, K * D, in_sz, h, W_mu_.data(), mu.data(),
                       b_mu_.data());

    std::vector<T> ld_raw(static_cast<size_t>(N) * K * D);
    linalg::gemm_nn<T>(Ni, K * D, in_sz, h, W_ld_.data(), ld_raw.data(),
                       b_ld_.data());
    diag.resize(ld_raw.size());
    if (exp_ld_out != nullptr) exp_ld_out->resize(ld_raw.size());
    if (ld_mask_out != nullptr) ld_mask_out->resize(ld_raw.size());

    const T lim = static_cast<T>(log_diag_limit_);
    const T dfloor = static_cast<T>(diag_floor_);
    for (size_t i = 0; i < ld_raw.size(); ++i) {
      const T r = ld_raw[i];
      if (std::isnan(r)) {
        diag[i] = r;
        if (exp_ld_out != nullptr) (*exp_ld_out)[i] = r;
        if (ld_mask_out != nullptr) (*ld_mask_out)[i] = uint8_t{0};
        continue;
      }
      const bool inside = (r > -lim && r < lim);
      const T lc = std::max(-lim, std::min(lim, r));
      const T el = std::exp(lc);
      diag[i] = el + dfloor;
      if (exp_ld_out != nullptr) (*exp_ld_out)[i] = el;
      if (ld_mask_out != nullptr) (*ld_mask_out)[i] = inside ? uint8_t{1} : uint8_t{0};
    }

    if (n_off > 0) {
      off.resize(static_cast<size_t>(N) * K * n_off);
      linalg::gemm_nn<T>(Ni, K * n_off, in_sz, h, W_off_.data(), off.data(),
                         b_off_.data());
    } else {
      off.clear();
    }
  }

  /// @brief Fused MDN forward pass and optional backward pass (theta, x, and/or weight gradients).
  /// @param theta Parameter matrix `[N, param_dim]`.
  /// @param x Conditioning feature matrix `[N, feature_dim]`.
  /// @param N Batch size.
  /// @param bar_lp Optional upstream scalar cotangent `[N]`.
  /// @param out_lp Output log-probabilities `[N]` (if non-null).
  /// @param out_grad_theta Output `d(loss)/d(theta)` `[N, param_dim]` (if non-null).
  /// @param out_grad_x Output `d(loss)/d(x)` `[N, feature_dim]` (if non-null).
  /// @param grad_ptrs Optional parameter gradient accumulators matching `collect_params`.
  /// @param compute_weight_grads Whether to accumulate parameter gradients into `grad_ptrs`.
  void forward_and_backward_impl(const T *theta, const T *x, int64_t N,
                                 const T *bar_lp, T *out_lp,
                                 T *out_grad_theta, T *out_grad_x,
                                 std::vector<T *> *grad_ptrs,
                                 bool compute_weight_grads) const {
    const int K = n_components_;
    const int D = param_dim_;
    const int n_off = static_cast<int>(
        static_cast<int64_t>(D) * static_cast<int64_t>(D - 1) / 2);
    const bool need_bwd = (bar_lp != nullptr) &&
                          (compute_weight_grads || out_grad_theta != nullptr ||
                           out_grad_x != nullptr);

    std::vector<std::vector<T>> hs;
    std::vector<T> log_pi, pi, mu, diag, off, exp_ld;
    std::vector<uint8_t> ld_mask;
    forward_params(x, N, hs, log_pi, pi, mu, diag, off,
                   need_bwd ? &exp_ld : nullptr,
                   need_bwd ? &ld_mask : nullptr);

    const T half_d_log2pi =
        static_cast<T>(0.5 * static_cast<double>(D) * std::log(2.0 * TVB_M_PI));

    std::vector<T> delta, z_buf, resp_buf;
    if (need_bwd) {
      delta.resize(static_cast<size_t>(N) * K * D);
      z_buf.resize(static_cast<size_t>(N) * K * D);
      resp_buf.resize(static_cast<size_t>(N) * K);
    }

    std::vector<T> log_joint(static_cast<size_t>(K));
    std::vector<T> d_row(static_cast<size_t>(D));
    std::vector<T> z_row(static_cast<size_t>(D));

    for (int64_t n = 0; n < N; ++n) {
      const T *th_n = theta + static_cast<size_t>(n) * D;
      for (int k = 0; k < K; ++k) {
        const size_t base_kd = (static_cast<size_t>(n) * K + k) * D;
        const T *mk = mu.data() + base_kd;
        const T *dk = diag.data() + base_kd;
        const T *ok =
            (n_off > 0)
                ? (off.data() + (static_cast<size_t>(n) * K + k) * n_off)
                : nullptr;

        for (int i = 0; i < D; ++i) d_row[static_cast<size_t>(i)] = th_n[i] - mk[i];
        int off_idx = 0;
        T quad = T(0);
        T log_det = T(0);
        for (int i = 0; i < D; ++i) {
          T zi = dk[i] * d_row[static_cast<size_t>(i)];
          for (int j = i + 1; j < D; ++j) {
            zi += ok[off_idx++] * d_row[static_cast<size_t>(j)];
          }
          z_row[static_cast<size_t>(i)] = zi;
          quad -= T(0.5) * zi * zi;
          log_det += std::log(dk[i]);
        }
        log_joint[static_cast<size_t>(k)] =
            log_pi[static_cast<size_t>(n) * K + k] + quad + log_det -
            half_d_log2pi;
        if (need_bwd) {
          std::copy(d_row.begin(), d_row.end(), delta.data() + base_kd);
          std::copy(z_row.begin(), z_row.end(), z_buf.data() + base_kd);
        }
      }
      const T lp_n = linalg::logsumexp(log_joint.data(), K);
      out_lp[n] = lp_n;
      if (need_bwd) {
        T *rn = resp_buf.data() + static_cast<size_t>(n) * K;
        if (lp_n == -std::numeric_limits<T>::infinity() ||
            !std::isfinite(lp_n)) {
          const T uniform_r = T(1) / static_cast<T>(K);
          for (int k = 0; k < K; ++k) rn[k] = uniform_r;
        } else {
          for (int k = 0; k < K; ++k) {
            rn[k] = std::exp(log_joint[static_cast<size_t>(k)] - lp_n);
          }
        }
      }
    }

    if (!need_bwd) return;

    const bool need_h_grad = compute_weight_grads || (out_grad_x != nullptr);
    std::vector<T> bar_logits, bar_mu, bar_ld, bar_off;
    if (need_h_grad) {
      bar_logits.resize(static_cast<size_t>(N) * K);
      bar_mu.resize(static_cast<size_t>(N) * K * D);
      bar_ld.resize(static_cast<size_t>(N) * K * D);
      if (n_off > 0) bar_off.resize(static_cast<size_t>(N) * K * n_off);
    }
    if (out_grad_theta != nullptr) {
      std::fill(out_grad_theta, out_grad_theta + static_cast<size_t>(N) * D, T(0));
    }

    std::vector<T> bz_row(static_cast<size_t>(D));
    std::vector<T> bd_row(static_cast<size_t>(D));

    for (int64_t n = 0; n < N; ++n) {
      const T blp = bar_lp[n];
      T *gth_n =
          (out_grad_theta != nullptr) ? (out_grad_theta + static_cast<size_t>(n) * D)
                                      : nullptr;
      for (int k = 0; k < K; ++k) {
        const size_t idx_nk = static_cast<size_t>(n) * K + k;
        const T rk = resp_buf[idx_nk];
        const T ba = blp * rk;
        const size_t base_kd = idx_nk * D;
        const T *dk = diag.data() + base_kd;
        const T *del_k = delta.data() + base_kd;
        const T *zk = z_buf.data() + base_kd;
        const T *ok =
            (n_off > 0) ? (off.data() + idx_nk * n_off) : nullptr;

        for (int i = 0; i < D; ++i) {
          bz_row[static_cast<size_t>(i)] = -ba * zk[i];
        }
        // bar_delta = L_prec^T @ bar_z
        for (int j = 0; j < D; ++j) {
          bd_row[static_cast<size_t>(j)] = dk[j] * bz_row[static_cast<size_t>(j)];
        }
        if (n_off > 0) {
          int off_idx = 0;
          for (int i = 0; i < D; ++i) {
            const T bzi = bz_row[static_cast<size_t>(i)];
            for (int j = i + 1; j < D; ++j) {
              bd_row[static_cast<size_t>(j)] += ok[off_idx++] * bzi;
            }
          }
        }
        if (gth_n != nullptr) {
          for (int j = 0; j < D; ++j) gth_n[j] += bd_row[static_cast<size_t>(j)];
        }
        if (need_h_grad) {
          bar_logits[idx_nk] = blp * (rk - pi[idx_nk]);
          T *bmk = bar_mu.data() + base_kd;
          T *bldk = bar_ld.data() + base_kd;
          for (int i = 0; i < D; ++i) {
            bmk[i] = -bd_row[static_cast<size_t>(i)];
            const T bdiag =
                ba / dk[i] + bz_row[static_cast<size_t>(i)] * del_k[i];
            bldk[i] = ld_mask[base_kd + i] ? (bdiag * exp_ld[base_kd + i]) : T(0);
          }
          if (n_off > 0) {
            T *bok = bar_off.data() + idx_nk * n_off;
            int off_idx = 0;
            for (int i = 0; i < D; ++i) {
              const T bzi = bz_row[static_cast<size_t>(i)];
              for (int j = i + 1; j < D; ++j) {
                bok[off_idx++] = bzi * del_k[j];
              }
            }
          }
        }
      }
    }

    if (!need_h_grad) return;

    const size_t L = hidden_dims_.size();
    const int Ni = checked_int_from_size(N, "cde");
    const int last_h = hidden_dims_.empty() ? feature_dim_ : hidden_dims_.back();
    const T *h = hs.back().data();

    std::vector<T> bar_h(static_cast<size_t>(N) * last_h, T(0));
    if (last_h > 0) {
      linalg::gemm_nt<T>(Ni, last_h, K, bar_logits.data(), W_logits_.data(),
                         bar_h.data());
      linalg::gemm_nt<T>(Ni, last_h, K * D, bar_mu.data(), K * D, W_mu_.data(),
                         K * D, bar_h.data(), last_h, T(1), T(1));
      linalg::gemm_nt<T>(Ni, last_h, K * D, bar_ld.data(), K * D, W_ld_.data(),
                         K * D, bar_h.data(), last_h, T(1), T(1));
      if (n_off > 0) {
        linalg::gemm_nt<T>(Ni, last_h, K * n_off, bar_off.data(), K * n_off,
                           W_off_.data(), K * n_off, bar_h.data(), last_h,
                           T(1), T(1));
      }
    }

    // Reserve gradient slots matching collect_params() order.
    size_t g_off = L * 2u;
    if (compute_weight_grads) {
      auto &gp = *grad_ptrs;
      linalg::gemm_tn<T>(last_h, K, Ni, h, bar_logits.data(), gp[g_off + 0u]);
      linalg::sum_cols<T>(Ni, K, bar_logits.data(), gp[g_off + 1u]);
      linalg::gemm_tn<T>(last_h, K * D, Ni, h, bar_mu.data(), gp[g_off + 2u]);
      linalg::sum_cols<T>(Ni, K * D, bar_mu.data(), gp[g_off + 3u]);
      linalg::gemm_tn<T>(last_h, K * D, Ni, h, bar_ld.data(), gp[g_off + 4u]);
      linalg::sum_cols<T>(Ni, K * D, bar_ld.data(), gp[g_off + 5u]);
      if (n_off > 0) {
        linalg::gemm_tn<T>(last_h, K * n_off, Ni, h, bar_off.data(),
                           gp[g_off + 6u]);
        linalg::sum_cols<T>(Ni, K * n_off, bar_off.data(), gp[g_off + 7u]);
      }
    }

    std::vector<T> bar_pre;
    for (size_t l = L; l-- > 0;) {
      const int out_sz = hidden_dims_[l];
      const int in_sz = (l == 0) ? feature_dim_ : hidden_dims_[l - 1u];
      const size_t n_cur = static_cast<size_t>(N) * out_sz;
      bar_pre.resize(n_cur);
      const T *hl1 = hs[l + 1u].data();
      #pragma omp simd
      for (size_t i = 0; i < n_cur; ++i) {
        const T hv = hl1[i];
        bar_pre[i] = bar_h[i] * (T(1) - hv * hv);
      }
      if (compute_weight_grads) {
        auto &gp = *grad_ptrs;
        linalg::gemm_tn<T>(in_sz, out_sz, Ni, hs[l].data(), bar_pre.data(),
                           gp[l * 2u]);
        linalg::sum_cols<T>(Ni, out_sz, bar_pre.data(), gp[l * 2u + 1u]);
      }
      if (l > 0 || out_grad_x != nullptr) {
        std::vector<T> next_bh(static_cast<size_t>(N) * in_sz);
        if (in_sz > 0) {
          linalg::gemm_nt<T>(Ni, in_sz, out_sz, bar_pre.data(), W_h_[l].data(),
                             next_bh.data());
        }
        bar_h = std::move(next_bh);
      }
    }
    if (out_grad_x != nullptr && feature_dim_ > 0) {
      std::copy(bar_h.begin(), bar_h.end(), out_grad_x);
    }
  }
};

// ---------------------------------------------------------------------------
// 2. Masked Autoregressive Flow (MafEstimator<T>)
// ---------------------------------------------------------------------------
/// @brief Masked Autoregressive Flow conditional density estimator `q(theta | x)`.
/// @tparam T Floating-point scalar type (`float` or `double`).
template <typename T>
class MafEstimator {
 public:
  /// @brief Default-construct an unconfigured MAF estimator.
  MafEstimator() = default;
  /// @brief Construct and validate a Masked Autoregressive Flow estimator.
  /// @param param_dim Target parameter dimension (`>= 1`).
  /// @param feature_dim Conditioning feature dimension (`>= 0`).
  /// @param n_blocks Number of autoregressive MADE blocks (`>= 1`).
  /// @param hidden_dims Hidden widths inside each MADE block.
  /// @param context_units Context projection width (`0` uses raw features).
  /// @param alpha_limit Tanh log-scale clamping limit (`> 0`).
  /// @param permute Inter-block variable permutation strategy.
  MafEstimator(int param_dim, int feature_dim, int n_blocks = 5,
               std::vector<int> hidden_dims = {32, 32}, int context_units = 16,
               double alpha_limit = 7.0,
               PermuteKind permute = PermuteKind::Alternating)
      : param_dim_(param_dim),
        feature_dim_(feature_dim),
        n_blocks_(n_blocks),
        hidden_dims_(std::move(hidden_dims)),
        context_units_(context_units),
        alpha_limit_(alpha_limit),
        permute_(permute) {
    validate_config();
  }

  /// @brief Return target parameter dimension.
  int param_dim() const { return param_dim_; }
  /// @brief Return conditioning feature dimension.
  int feature_dim() const { return feature_dim_; }
  /// @brief Return number of autoregressive flow blocks.
  int n_blocks() const { return n_blocks_; }
  /// @brief Return MADE block hidden layer widths.
  const std::vector<int> &hidden_dims() const { return hidden_dims_; }
  /// @brief Return context MLP projection width.
  int context_units() const { return context_units_; }
  /// @brief Return log-scale clamping bound `alpha_limit`.
  double alpha_limit() const { return alpha_limit_; }
  /// @brief Return inter-block permutation strategy.
  PermuteKind permute() const { return permute_; }
  /// @brief Return `true` if weights are initialized or trained.
  bool is_trained() const { return is_trained_; }
  /// @brief Return recorded training history.
  const TrainHistory &history() const { return history_; }
  /// @brief Return training loss curve across epochs.
  const std::vector<double> &loss_history() const { return history_.loss_history; }
  /// @brief Return validation loss curve across evaluation checkpoints.
  const std::vector<double> &val_loss_history() const {
    return history_.val_loss_history;
  }

  /// @brief Replace MADE hidden layer widths and mark estimator untrained.
  /// @param hd New hidden layer widths.
  void set_hidden_dims(const std::vector<int> &hd) {
    auto old = std::move(hidden_dims_);
    hidden_dims_ = hd;
    try {
      validate_config();
    } catch (...) {
      hidden_dims_ = std::move(old);
      throw;
    }
    is_trained_ = false;
  }
  /// @brief Record external training history @p h and mark estimator trained.
  /// @param h Training history to store.
  void set_trained(const TrainHistory &h) {
    history_ = h;
    is_trained_ = true;
  }

  /// @brief Initialize context net and MADE block weights deterministically from @p seed.
  /// @param seed Deterministic Philox4x32 RNG seed.
  void init_weights(uint64_t seed) {
    is_trained_ = false;
    validate_config();
    PhiloxRng rng(seed, 23u);
    ctx_net_.init(feature_dim_, context_units_, rng);
    const int c_eff = ctx_net_.eff_dim();
    blocks_.resize(static_cast<size_t>(n_blocks_));
    for (int b = 0; b < n_blocks_; ++b) {
      blocks_[static_cast<size_t>(b)].init(param_dim_, c_eff, 2, hidden_dims_,
                                           b, permute_, rng);
    }
    is_trained_ = true;
  }

  /// @brief Collect raw pointers and sizes of all trainable MAF parameter buffers.
  /// @param ptrs Output vector of parameter buffer pointers.
  /// @param sizes Output vector of corresponding element counts.
  /// @param is_weight Optional output flags (`1` = weight matrix, `0` = bias vector).
  void collect_params(std::vector<T *> &ptrs, std::vector<size_t> &sizes,
                      std::vector<uint8_t> *is_weight = nullptr) {
    ctx_net_.collect_params(ptrs, sizes, is_weight);
    for (auto &blk : blocks_) blk.collect_params(ptrs, sizes, is_weight);
  }

  /// @brief Fit flow weights on `(theta, x)` dataset via Adam and early stopping.
  /// @param theta Contiguous `[N, param_dim]` parameter matrix.
  /// @param x Contiguous `[N, feature_dim]` conditioning feature matrix.
  /// @param N Number of samples.
  /// @param cfg Training configuration.
  /// @return Optimization loss history.
  TrainHistory fit(const T *theta, const T *x, int64_t N,
                   const TrainConfig &cfg = TrainConfig{}) {
    return train_detail::fit_estimator_loop(*this, theta, x, N, feature_dim_,
                                              cfg);
  }

  /// @brief Compute mean NLL and accumulate parameter gradients into @p grad_ptrs.
  /// @param theta Contiguous `[N, param_dim]` parameter matrix.
  /// @param x Contiguous `[N, feature_dim]` feature matrix.
  /// @param N Batch size.
  /// @param grad_ptrs Gradient buffers aligned with @ref collect_params.
  /// @return Mean negative log-likelihood over the batch.
  double loss_and_grad_flat(const T *theta, const T *x, int64_t N,
                            std::vector<T *> &grad_ptrs) const {
    std::vector<T> lp(static_cast<size_t>(N));
    std::vector<T> bar_lp(static_cast<size_t>(N),
                          static_cast<T>(-1.0 / static_cast<double>(N)));
    forward_and_backward_impl(theta, x, N, bar_lp.data(), lp.data(), nullptr,
                              nullptr, &grad_ptrs, true, false);
    double sum = 0.0;
    for (T v : lp) sum += static_cast<double>(v);
    return -sum / static_cast<double>(N);
  }

  /// @brief Evaluate mean negative log-likelihood over a batch without gradients.
  /// @param theta Contiguous `[N, param_dim]` parameter matrix.
  /// @param x Contiguous `[N, feature_dim]` feature matrix.
  /// @param N Batch size.
  /// @return Mean negative log-likelihood.
  double eval_loss_flat(const T *theta, const T *x, int64_t N) const {
    std::vector<T> lp(static_cast<size_t>(N));
    log_prob(theta, x, N, lp.data());
    double sum = 0.0;
    for (T v : lp) sum += static_cast<double>(v);
    return -sum / static_cast<double>(N);
  }

  /// @brief Compute mean NLL and joint gradients wrt flow weights and encoder context @p ctx_in.
  /// @param theta Contiguous `[N, param_dim]` parameter matrix.
  /// @param ctx_in Pre-encoded conditioning context `[N, feature_dim]`.
  /// @param N Batch size.
  /// @param flow_grad_ptrs Gradient buffers for flow weights.
  /// @param out_bar_ctx Output gradient wrt @p ctx_in `[N, feature_dim]`.
  /// @return Mean negative log-likelihood over the batch.
  double loss_and_grad_with_ctx(const T *theta, const T *ctx_in, int64_t N,
                                std::vector<T *> &flow_grad_ptrs,
                                T *out_bar_ctx) const {
    std::vector<T> lp(static_cast<size_t>(N));
    std::vector<T> bar_lp(static_cast<size_t>(N),
                          static_cast<T>(-1.0 / static_cast<double>(N)));
    forward_and_backward_impl(theta, ctx_in, N, bar_lp.data(), lp.data(),
                              nullptr, out_bar_ctx, &flow_grad_ptrs, true, true);
    double sum = 0.0;
    for (T v : lp) sum += static_cast<double>(v);
    return -sum / static_cast<double>(N);
  }

  /// @brief Evaluate conditional log-density `log q(theta | x)` for @p N queries.
  /// @param theta Contiguous `[N, param_dim]` query parameters.
  /// @param x Contiguous `[N, feature_dim]` conditioning features.
  /// @param N Number of queries.
  /// @param out_lp Output buffer of length @p N.
  void log_prob(const T *theta, const T *x, int64_t N, T *out_lp) const {
    ensure_ready();
    forward_and_backward_impl(theta, x, N, nullptr, out_lp, nullptr, nullptr,
                              nullptr, false, false);
  }

  /// @brief Evaluate `log q(theta | x)` and `grad_theta log q(theta | x)`.
  /// @param theta Contiguous `[N, param_dim]` query parameters.
  /// @param x Contiguous `[N, feature_dim]` conditioning features.
  /// @param N Number of queries.
  /// @param out_lp Output log-probability buffer of length @p N.
  /// @param out_grad_theta Output gradient buffer `[N, param_dim]`.
  void log_prob_and_grad_theta(const T *theta, const T *x, int64_t N,
                               T *out_lp, T *out_grad_theta) const {
    ensure_ready();
    std::vector<T> bar_lp(static_cast<size_t>(N), T(1));
    forward_and_backward_impl(theta, x, N, bar_lp.data(), out_lp,
                              out_grad_theta, nullptr, nullptr, false, false);
  }

  /// @brief Evaluate `log q(theta | x)` along with gradients wrt both `theta` and `x`.
  /// @param theta Contiguous `[N, param_dim]` query parameters.
  /// @param x Contiguous `[N, feature_dim]` conditioning features.
  /// @param N Number of queries.
  /// @param out_lp Output log-probability buffer of length @p N.
  /// @param out_grad_theta Output gradient buffer `[N, param_dim]`.
  /// @param out_grad_x Output gradient buffer `[N, feature_dim]`.
  void log_prob_and_grad_theta_x(const T *theta, const T *x, int64_t N,
                                 T *out_lp, T *out_grad_theta,
                                 T *out_grad_x) const {
    ensure_ready();
    std::vector<T> bar_lp(static_cast<size_t>(N), T(1));
    forward_and_backward_impl(theta, x, N, bar_lp.data(), out_lp,
                              out_grad_theta, out_grad_x, nullptr, false, true);
  }

  /// @brief Draw conditional posterior samples from `q(theta | x_cond)`.
  /// @param x_cond Conditioning feature matrix `[n_cond, feature_dim]`.
  /// @param n_cond Number of conditioning contexts.
  /// @param n_samples Number of posterior samples per context.
  /// @param seed Deterministic Philox4x32 RNG seed.
  /// @param out_samples Output buffer `[n_cond * n_samples, param_dim]`.
  void sample(const T *x_cond, int64_t n_cond, int64_t n_samples, uint64_t seed,
              T *out_samples) const {
    ensure_ready();
    if (n_cond <= 0 || n_samples <= 0) return;

    const size_t total_sz = serde_detail::checked_mul(
        static_cast<size_t>(n_cond), static_cast<size_t>(n_samples),
        "MafEstimator::sample: total");
    const int64_t total = static_cast<int64_t>(
        checked_int_from_size(total_sz, "MafEstimator::sample: total"));
    const int D = param_dim_;
    const int c_eff = ctx_net_.eff_dim();

    made_detail::ContextNet<T> const &cn = ctx_net_;
    typename made_detail::ContextNet<T>::Cache ctx_cache;
    cn.forward(n_cond, x_cond, ctx_cache);
    const T *ctx_cond = cn.enabled() ? ctx_cache.ctx.data() : x_cond;

    std::vector<T> ctx_rep;
    if (c_eff > 0) {
      ctx_rep.resize(serde_detail::checked_mul(
          total_sz, static_cast<size_t>(c_eff), "MafEstimator::sample: ctx_rep"));
      for (int64_t n = 0; n < n_cond; ++n) {
        const T *src = ctx_cond + static_cast<size_t>(n) * c_eff;
        for (int64_t s = 0; s < n_samples; ++s) {
          T *dst = ctx_rep.data() +
                   (static_cast<size_t>(n) * n_samples + s) * c_eff;
          std::copy(src, src + c_eff, dst);
        }
      }
    }

    PhiloxRng rng(seed, 41u);
    const size_t total_d = serde_detail::checked_mul(
        total_sz, static_cast<size_t>(D), "MafEstimator::sample: x");
    std::vector<T> x(total_d);
    for (T &v : x) v = static_cast<T>(rng.normal());

    std::vector<T> u(total_d);
    std::vector<T> made_out(serde_detail::checked_mul(
        total_d, size_t{2}, "MafEstimator::sample: made_out"));
    typename made_detail::MadeBlock<T>::Cache blk_cache;
    const T alim = static_cast<T>(alpha_limit_);

    for (int b = n_blocks_ - 1; b >= 0; --b) {
      const auto &blk = blocks_[static_cast<size_t>(b)];
      std::fill(u.begin(), u.end(), T(0));
      for (int d = 0; d < D; ++d) {
        blk.forward(total, u.data(), c_eff > 0 ? ctx_rep.data() : nullptr,
                    made_out.data(), blk_cache);
        for (int64_t row = 0; row < total; ++row) {
          const T mu = made_out[static_cast<size_t>(row) * 2 * D + 2 * d];
          const T pre = made_out[static_cast<size_t>(row) * 2 * D + 2 * d + 1];
          const T alpha = alim * std::tanh(pre / alim);
          u[static_cast<size_t>(row) * D + d] =
              x[static_cast<size_t>(row) * D + d] * std::exp(alpha) + mu;
        }
      }
      for (int64_t row = 0; row < total; ++row) {
        const T *ur = u.data() + static_cast<size_t>(row) * D;
        T *xr = x.data() + static_cast<size_t>(row) * D;
        for (int d = 0; d < D; ++d) {
          xr[d] = ur[blk.inv_perm[static_cast<size_t>(d)]];
        }
      }
    }
    std::copy(x.begin(), x.end(), out_samples);
  }

  /// @brief Serialize MDN configuration, weights, and training history to TVBC v1 bytes.
  /// @return Serialized byte buffer.
  std::vector<uint8_t> to_bytes() const {
    validate_config();
    std::vector<uint8_t> out;
    serde_detail::append_tvbc_header(out, CdeKind::MAF, param_dim_,
                                     feature_dim_, 0, 0,
                                     static_cast<uint32_t>(sizeof(T)),
                                     is_trained_);
    serde_detail::append_i32(out, static_cast<int32_t>(n_blocks_));
    serde_detail::append_i32(out, static_cast<int32_t>(context_units_));
    serde_detail::append_f64(out, alpha_limit_);
    serde_detail::append_u32(out, static_cast<uint32_t>(permute_));
    serde_detail::append_u32(out, static_cast<uint32_t>(hidden_dims_.size()));
    for (int h : hidden_dims_) serde_detail::append_i32(out, static_cast<int32_t>(h));

    if (is_trained_) {
      ctx_net_.serialize_into(out);
      for (const auto &blk : blocks_) blk.serialize_into(out);
    }
    serde_detail::append_history(out, history_);
    return out;
  }

  /// @brief Deserialize a `MafEstimator` payload starting at @p off given parsed header @p hdr.
  /// @param data Serialized TVBC byte buffer.
  /// @param len Total length of `data` in bytes.
  /// @param off In/out cursor offset within `data`.
  /// @param hdr Already-parsed TVBC header.
  /// @return Reconstructed `MafEstimator`.
  /// @throws std::runtime_error On invalid payload or truncation.
  static MafEstimator<T> from_bytes_at(const uint8_t *data, size_t len,
                                       size_t &off,
                                       const serde_detail::TvbcHeader &hdr) {
    if (hdr.kind != CdeKind::MAF) {
      throw std::runtime_error("TVBC::from_bytes: expected MAF kind");
    }
    if (hdr.seq_len != 0 || hdr.token_dim != 0) {
      throw std::runtime_error("TVBC::from_bytes: unexpected token dims for MAF");
    }
    const int nb = static_cast<int>(serde_detail::read_i32(data, len, off, "maf.n_blocks"));
    const int cu = static_cast<int>(serde_detail::read_i32(data, len, off, "maf.ctx_units"));
    if (nb <= 0 || nb > kMaxCdeDim || cu < 0 || cu > kMaxCdeDim) {
      throw std::runtime_error("TVBC::from_bytes: invalid maf config");
    }
    const double alim = serde_detail::read_f64(data, len, off, "maf.alpha_limit");
    const auto pkind = static_cast<PermuteKind>(
        serde_detail::read_u32(data, len, off, "maf.permute"));
    const uint32_t n_h = serde_detail::read_u32(data, len, off, "maf.n_hidden");
    if (n_h == 0u || n_h > static_cast<uint32_t>(kMaxCdeDim) || n_h > (len - off) / 4u) {
      throw std::runtime_error("TVBC::from_bytes: invalid maf.n_hidden");
    }
    std::vector<int> hdims(n_h);
    for (uint32_t i = 0; i < n_h; ++i) {
      hdims[i] = static_cast<int>(serde_detail::read_i32(data, len, off, "maf.hdim"));
    }

    MafEstimator<T> est(hdr.param_dim, hdr.feature_dim, nb, std::move(hdims),
                        cu, alim, pkind);
    est.is_trained_ = hdr.is_trained;
    if (est.is_trained_) {
      est.ctx_net_.deserialize_from(est.feature_dim_, est.context_units_, data,
                                    len, off, hdr.scalar_bytes);
      const int c_eff = est.ctx_net_.eff_dim();
      est.blocks_.resize(static_cast<size_t>(est.n_blocks_));
      for (int b = 0; b < est.n_blocks_; ++b) {
        est.blocks_[static_cast<size_t>(b)].deserialize_from(
            est.param_dim_, c_eff, 2, est.hidden_dims_, data, len, off,
            hdr.scalar_bytes);
      }
    }
    est.history_ = serde_detail::read_history(data, len, off);
    return est;
  }

  /// @brief Deserialize a standalone `MafEstimator` from TVBC binary bytes.
  /// @param data Serialized TVBC byte buffer.
  /// @param len Total length of `data` in bytes.
  /// @return Deserialized `MafEstimator`.
  /// @throws std::runtime_error On header mismatch, truncation, or trailing bytes.
  static MafEstimator<T> from_bytes(const uint8_t *data, size_t len) {
    size_t off = 0u;
    const auto hdr = serde_detail::read_tvbc_header(data, len, off);
    auto est = from_bytes_at(data, len, off, hdr);
    if (off != len) {
      throw std::runtime_error("TVBC::from_bytes: unexpected trailing bytes");
    }
    return est;
  }

 private:
  int param_dim_ = 0;
  int feature_dim_ = 0;
  int n_blocks_ = 5;
  std::vector<int> hidden_dims_{32, 32};
  int context_units_ = 16;
  double alpha_limit_ = 7.0;
  PermuteKind permute_ = PermuteKind::Alternating;

  made_detail::ContextNet<T> ctx_net_;
  std::vector<made_detail::MadeBlock<T>> blocks_;
  bool is_trained_ = false;
  TrainHistory history_;

 public:
  /// @brief Validate MAF dimensions, block count, and hyperparameter bounds.
  /// @throws std::invalid_argument On invalid dimensions or hyperparameters.
  void validate_config() const {
    if (param_dim_ <= 0 || param_dim_ > kMaxCdeDim ||
        feature_dim_ < 0 || feature_dim_ > kMaxCdeDim) {
      throw std::invalid_argument(
          "MafEstimator: param_dim in [1, 65536] and feature_dim in [0, 65536] required");
    }
    if (n_blocks_ <= 0 || n_blocks_ > kMaxCdeDim ||
        context_units_ < 0 || context_units_ > kMaxCdeDim) {
      throw std::invalid_argument(
          "MafEstimator: n_blocks in [1, 65536] and context_units in [0, 65536] required");
    }
    (void)checked_int_from_size(
        serde_detail::checked_mul(static_cast<size_t>(param_dim_), size_t{2},
                                  "MafEstimator: 2*D"),
        "MafEstimator: 2*D");
    if (hidden_dims_.empty()) {
      throw std::invalid_argument("MafEstimator: hidden_dims must not be empty");
    }
    for (int h : hidden_dims_) {
      if (h <= 0 || h > kMaxCdeDim) {
        throw std::invalid_argument("MafEstimator: hidden_dims must be in [1, 65536]");
      }
    }
    if (!(alpha_limit_ > 0.0) || !std::isfinite(alpha_limit_)) {
      throw std::invalid_argument("MafEstimator: alpha_limit must be > 0");
    }
    if (!is_valid_permute_kind(permute_)) {
      throw std::invalid_argument("MafEstimator: invalid PermuteKind");
    }
  }

  /// @brief Ensure MAF model weights are initialized or loaded; throws otherwise.
  /// @throws std::runtime_error If model is not trained.
  void ensure_ready() const {
    if (!is_trained_) throw std::runtime_error("MafEstimator: model is not trained");
  }

  /// @brief Fused MAF forward pass and optional backward pass (theta, x, and/or weight gradients).
  /// @param theta Parameter matrix `[N, param_dim]`.
  /// @param x Conditioning feature matrix `[N, feature_dim]`.
  /// @param N Batch size.
  /// @param bar_lp Optional upstream scalar cotangent `[N]`.
  /// @param out_lp Output log-probabilities `[N]` (if non-null).
  /// @param out_grad_theta Output `d(loss)/d(theta)` `[N, param_dim]` (if non-null).
  /// @param out_grad_x Output `d(loss)/d(x)` `[N, feature_dim]` (if non-null).
  /// @param grad_ptrs Optional parameter gradient accumulators matching `collect_params`.
  /// @param compute_weight_grads Whether to accumulate parameter gradients into `grad_ptrs`.
  /// @param compute_x_grad Whether to compute and write gradients wrt `x`.
  void forward_and_backward_impl(const T *theta, const T *x, int64_t N,
                                 const T *bar_lp, T *out_lp,
                                 T *out_grad_theta, T *out_grad_x,
                                 std::vector<T *> *grad_ptrs,
                                 bool compute_weight_grads,
                                 bool compute_x_grad) const {
    const int D = param_dim_;
    const int c_eff = ctx_net_.eff_dim();
    const bool need_bwd = (bar_lp != nullptr) &&
                          (compute_weight_grads || out_grad_theta != nullptr ||
                           (compute_x_grad && out_grad_x != nullptr));

    typename made_detail::ContextNet<T>::Cache ctx_cache;
    ctx_net_.forward(N, x, ctx_cache);
    const T *ctx_ptr = ctx_net_.enabled() ? ctx_cache.ctx.data() : x;

    struct BlockFlowCache {
      typename made_detail::MadeBlock<T>::Cache made;
      std::vector<T> u_in;
      std::vector<T> p;
      std::vector<T> exp_neg_alpha;
      std::vector<T> alpha_deriv;
      std::vector<T> u_out;
    };
    std::vector<BlockFlowCache> fcaches(static_cast<size_t>(n_blocks_));

    std::vector<T> u_cur(theta, theta + static_cast<size_t>(N) * D);
    std::vector<double> log_det(static_cast<size_t>(N), 0.0);
    std::vector<T> made_out(static_cast<size_t>(N) * 2 * D);
    const T alim = static_cast<T>(alpha_limit_);

    for (int b = 0; b < n_blocks_; ++b) {
      const auto &blk = blocks_[static_cast<size_t>(b)];
      auto &fc = fcaches[static_cast<size_t>(b)];
      if (need_bwd) fc.u_in = u_cur;
      fc.p.resize(static_cast<size_t>(N) * D);
      for (int64_t row = 0; row < N; ++row) {
        const T *ur = u_cur.data() + static_cast<size_t>(row) * D;
        T *pr = fc.p.data() + static_cast<size_t>(row) * D;
        for (int d = 0; d < D; ++d) pr[d] = ur[blk.perm[static_cast<size_t>(d)]];
      }

      blk.forward(N, fc.p.data(), c_eff > 0 ? ctx_ptr : nullptr, made_out.data(),
                  fc.made);

      if (need_bwd) {
        fc.exp_neg_alpha.resize(static_cast<size_t>(N) * D);
        fc.alpha_deriv.resize(static_cast<size_t>(N) * D);
        fc.u_out.resize(static_cast<size_t>(N) * D);
      }

      for (int64_t row = 0; row < N; ++row) {
        double ld_row = 0.0;
        for (int d = 0; d < D; ++d) {
          const size_t idx = static_cast<size_t>(row) * D + d;
          const T mu = made_out[static_cast<size_t>(row) * 2 * D + 2 * d];
          const T pre = made_out[static_cast<size_t>(row) * 2 * D + 2 * d + 1];
          const T th = std::tanh(pre / alim);
          const T alpha = alim * th;
          const T ena = std::exp(-alpha);
          const T uo = (fc.p[idx] - mu) * ena;
          u_cur[idx] = uo;
          ld_row -= static_cast<double>(alpha);
          if (need_bwd) {
            fc.exp_neg_alpha[idx] = ena;
            fc.alpha_deriv[idx] = T(1) - th * th;
            fc.u_out[idx] = uo;
          }
        }
        log_det[static_cast<size_t>(row)] += ld_row;
      }
    }

    const double base_const =
        -0.5 * static_cast<double>(D) * std::log(2.0 * TVB_M_PI);
    for (int64_t row = 0; row < N; ++row) {
      double sq = 0.0;
      for (int d = 0; d < D; ++d) {
        const double v = static_cast<double>(u_cur[static_cast<size_t>(row) * D + d]);
        sq += v * v;
      }
      out_lp[row] = static_cast<T>(base_const - 0.5 * sq +
                                   log_det[static_cast<size_t>(row)]);
    }

    if (!need_bwd) return;

    const size_t n_nd = static_cast<size_t>(N) * D;
    std::vector<T> bar_u(n_nd);
    for (int64_t row = 0; row < N; ++row) {
      const T blp = bar_lp[row];
      for (int d = 0; d < D; ++d) {
        const size_t idx = static_cast<size_t>(row) * D + d;
        bar_u[idx] = -blp * u_cur[idx];
      }
    }

    const bool need_ctx_grad =
        (compute_weight_grads && ctx_net_.enabled()) ||
        (compute_x_grad && out_grad_x != nullptr);
    std::vector<T> bar_ctx_total;
    std::vector<T> bar_ctx_blk;
    if (need_ctx_grad && c_eff > 0) {
      bar_ctx_total.assign(static_cast<size_t>(N) * c_eff, T(0));
      bar_ctx_blk.resize(static_cast<size_t>(N) * c_eff);
    }

    // Compute gradient tensor start offsets per block.
    const size_t ctx_g_count = ctx_net_.enabled() ? 4u : 0u;
    const size_t blk_g_count =
        blocks_[0].hidden_dims.size() * 2u + (c_eff > 0 ? 4u : 2u);

    std::vector<T> bar_out(static_cast<size_t>(N) * 2 * D);
    std::vector<T> g_flow(n_nd);
    std::vector<T> bar_p_net(n_nd);
    std::vector<T> bar_u_next(n_nd);

    for (int b = n_blocks_ - 1; b >= 0; --b) {
      const auto &blk = blocks_[static_cast<size_t>(b)];
      const auto &fc = fcaches[static_cast<size_t>(b)];

      for (int64_t row = 0; row < N; ++row) {
        const T blp = bar_lp[row];
        for (int d = 0; d < D; ++d) {
          const size_t idx = static_cast<size_t>(row) * D + d;
          const T g = bar_u[idx] * fc.exp_neg_alpha[idx];
          g_flow[idx] = g;
          const T bar_mu = -g;
          const T bar_alpha = -bar_u[idx] * fc.u_out[idx] - blp;
          bar_out[static_cast<size_t>(row) * 2 * D + 2 * d] = bar_mu;
          bar_out[static_cast<size_t>(row) * 2 * D + 2 * d + 1] =
              bar_alpha * fc.alpha_deriv[idx];
        }
      }

      size_t g_idx = ctx_g_count + static_cast<size_t>(b) * blk_g_count;
      std::vector<T *> empty_g;
      blk.backward(fc.made, bar_out.data(),
                   compute_weight_grads ? *grad_ptrs : empty_g, g_idx,
                   bar_p_net.data(),
                   (need_ctx_grad && c_eff > 0) ? bar_ctx_blk.data() : nullptr,
                   compute_weight_grads, need_ctx_grad);
      if (need_ctx_grad && c_eff > 0) {
        for (size_t i = 0; i < bar_ctx_total.size(); ++i) {
          bar_ctx_total[i] += bar_ctx_blk[i];
        }
      }

      for (int64_t row = 0; row < N; ++row) {
        const T *gf = g_flow.data() + static_cast<size_t>(row) * D;
        const T *bp = bar_p_net.data() + static_cast<size_t>(row) * D;
        T *un = bar_u_next.data() + static_cast<size_t>(row) * D;
        for (int d = 0; d < D; ++d) {
          un[blk.perm[static_cast<size_t>(d)]] = gf[d] + bp[d];
        }
      }
      bar_u.swap(bar_u_next);
    }

    if (out_grad_theta != nullptr) {
      std::copy(bar_u.begin(), bar_u.end(), out_grad_theta);
    }
    if (need_ctx_grad && c_eff > 0) {
      if (ctx_net_.enabled()) {
        size_t cg = 0u;
        std::vector<T *> empty_g;
        ctx_net_.backward(x, ctx_cache, bar_ctx_total.data(),
                          compute_weight_grads ? *grad_ptrs : empty_g, cg,
                          (compute_x_grad && out_grad_x != nullptr) ? out_grad_x
                                                                    : nullptr,
                          compute_weight_grads);
      } else if (compute_x_grad && out_grad_x != nullptr) {
        std::copy(bar_ctx_total.begin(), bar_ctx_total.end(), out_grad_x);
      }
    }
  }
};

// ---------------------------------------------------------------------------
// 3. Rational-Quadratic Neural Spline Flow (NsfEstimator<T>)
// ---------------------------------------------------------------------------
namespace rqs_detail {

template <typename T>
struct RqsParams1D {
  T tail_bound = T(4);
  int K = 8;
  T min_w = T(1e-3);
  T min_h = T(1e-3);
  T min_d = T(1e-3);
};

// Softplus shift so raw derivative 0 maps to slope 1.0 (exact identity spline at init).
inline double rqs_softplus_shift(double min_d) {
  return std::log(std::expm1(std::max(1e-6, 1.0 - min_d)));
}

template <typename T>
inline T sigmoid_t(T x) {
  if (x >= T(0)) return T(1) / (T(1) + std::exp(-x));
  const T ex = std::exp(x);
  return ex / (T(1) + ex);
}

template <typename T>
inline T softplus_t(T x) {
  if (x > T(30)) return x;
  if (x < T(-30)) return std::exp(x);
  return std::log1p(std::exp(x));
}

template <typename T>
inline void decode_rqs_knots(const T *raw, const RqsParams1D<T> &cfg,
                             std::vector<T> &pw, std::vector<T> &ph,
                             std::vector<T> &W, std::vector<T> &H,
                             std::vector<T> &xk, std::vector<T> &yk,
                             std::vector<T> &dk, std::vector<T> &sig_s) {
  const int K = cfg.K;
  const T B = cfg.tail_bound;
  const T span = T(2) * B;

  pw.resize(static_cast<size_t>(K));
  ph.resize(static_cast<size_t>(K));
  linalg::softmax_rows<T>(1, K, raw, pw.data());
  linalg::softmax_rows<T>(1, K, raw + K, ph.data());

  W.resize(static_cast<size_t>(K));
  H.resize(static_cast<size_t>(K));
  xk.resize(static_cast<size_t>(K + 1));
  yk.resize(static_cast<size_t>(K + 1));

  const T sw = span * (T(1) - static_cast<T>(K) * cfg.min_w);
  const T sh = span * (T(1) - static_cast<T>(K) * cfg.min_h);
  const T mw = span * cfg.min_w;
  const T mh = span * cfg.min_h;

  xk[0] = -B;
  yk[0] = -B;
  for (int k = 0; k < K; ++k) {
    W[static_cast<size_t>(k)] = mw + sw * pw[static_cast<size_t>(k)];
    H[static_cast<size_t>(k)] = mh + sh * ph[static_cast<size_t>(k)];
    xk[static_cast<size_t>(k + 1)] = xk[static_cast<size_t>(k)] + W[static_cast<size_t>(k)];
    yk[static_cast<size_t>(k + 1)] = yk[static_cast<size_t>(k)] + H[static_cast<size_t>(k)];
  }
  xk[static_cast<size_t>(K)] = B;
  yk[static_cast<size_t>(K)] = B;

  dk.resize(static_cast<size_t>(K + 1));
  sig_s.resize(static_cast<size_t>(std::max(0, K - 1)));
  dk[0] = T(1);
  dk[static_cast<size_t>(K)] = T(1);
  const T c0 = static_cast<T>(rqs_softplus_shift(static_cast<double>(cfg.min_d)));
  for (int k = 1; k < K; ++k) {
    const T s_shift = raw[2 * K + k - 1] + c0;
    dk[static_cast<size_t>(k)] = cfg.min_d + softplus_t(s_shift);
    sig_s[static_cast<size_t>(k - 1)] = sigmoid_t(s_shift);
  }
}

template <typename T>
inline void rqs_forward_scalar(T x, const T *raw, const RqsParams1D<T> &cfg,
                               T &y_out, T &log_deriv_out, int &bin_out,
                               std::vector<T> &pw, std::vector<T> &ph,
                               std::vector<T> &W, std::vector<T> &H,
                               std::vector<T> &xk, std::vector<T> &yk,
                               std::vector<T> &dk, std::vector<T> &sig_s) {
  if (std::isnan(x)) {
    y_out = x;
    log_deriv_out = x;
    bin_out = -1;
    return;
  }
  const T B = cfg.tail_bound;
  if (x <= -B || x >= B) {
    y_out = x;
    log_deriv_out = T(0);
    bin_out = -1;
    return;
  }
  decode_rqs_knots(raw, cfg, pw, ph, W, H, xk, yk, dk, sig_s);
  const int K = cfg.K;
  int bin = 0;
  for (int k = 0; k < K; ++k) {
    if (x < xk[static_cast<size_t>(k + 1)]) {
      bin = k;
      break;
    }
    bin = k;
  }
  bin_out = bin;
  const T w = W[static_cast<size_t>(bin)];
  const T h = H[static_cast<size_t>(bin)];
  const T s = h / w;
  const T d_k = dk[static_cast<size_t>(bin)];
  const T d_k1 = dk[static_cast<size_t>(bin + 1)];
  T xi = (x - xk[static_cast<size_t>(bin)]) / w;
  xi = std::max(T(0), std::min(T(1), xi));
  const T xi1 = T(1) - xi;
  const T t = xi * xi1;

  const T num = h * (s * xi * xi + d_k * t);
  const T den = s + (d_k1 + d_k - T(2) * s) * t;
  y_out = yk[static_cast<size_t>(bin)] + num / den;

  const T q = d_k1 * xi * xi + T(2) * s * t + d_k * xi1 * xi1;
  log_deriv_out = T(2) * std::log(s) + std::log(q) - T(2) * std::log(den);
}

template <typename T>
inline T rqs_inverse_scalar(T y, const T *raw, const RqsParams1D<T> &cfg,
                            std::vector<T> &pw, std::vector<T> &ph,
                            std::vector<T> &W, std::vector<T> &H,
                            std::vector<T> &xk, std::vector<T> &yk,
                            std::vector<T> &dk, std::vector<T> &sig_s) {
  if (std::isnan(y)) return y;
  const T B = cfg.tail_bound;
  if (y <= -B || y >= B) return y;

  decode_rqs_knots(raw, cfg, pw, ph, W, H, xk, yk, dk, sig_s);
  const int K = cfg.K;
  int bin = 0;
  for (int k = 0; k < K; ++k) {
    if (y < yk[static_cast<size_t>(k + 1)]) {
      bin = k;
      break;
    }
    bin = k;
  }

  const T w = W[static_cast<size_t>(bin)];
  const T h = H[static_cast<size_t>(bin)];
  const T s = h / w;
  const T d_k = dk[static_cast<size_t>(bin)];
  const T d_k1 = dk[static_cast<size_t>(bin + 1)];
  const T dy = std::max(T(0), std::min(h, y - yk[static_cast<size_t>(bin)]));
  const T dsum = d_k1 + d_k - T(2) * s;

  const T a = h * (s - d_k) + dy * dsum;
  const T b = h * d_k - dy * dsum;
  const T c = -s * dy;
  const T disc = std::max(T(0), b * b - T(4) * a * c);
  const T sqrt_disc = std::sqrt(disc);

  T xi = T(0);
  if (b >= T(0)) {
    const T denom = -b - sqrt_disc;
    xi = (denom == T(0)) ? T(0) : (T(2) * c / denom);
  } else {
    // Guaranteed a > 0 strictly when b < 0 since a + b = s * h > 0.
    xi = (-b + sqrt_disc) / (T(2) * a);
  }
  xi = std::max(T(0), std::min(T(1), xi));
  return xk[static_cast<size_t>(bin)] + w * xi;
}

template <typename T>
inline void rqs_backward_scalar(T x, const T *raw, const RqsParams1D<T> &cfg,
                                T bar_y, T bar_ld, T &bar_x, T *bar_raw,
                                std::vector<T> &pw, std::vector<T> &ph,
                                std::vector<T> &W, std::vector<T> &H,
                                std::vector<T> &xk, std::vector<T> &yk,
                                std::vector<T> &dk, std::vector<T> &sig_s) {
  const int K = cfg.K;
  const int p_dim = 3 * K - 1;
  if (std::isnan(x)) {
    bar_x = x;
    std::fill(bar_raw, bar_raw + p_dim, T(0));
    return;
  }
  const T B = cfg.tail_bound;
  if (x <= -B || x >= B) {
    bar_x = bar_y;
    std::fill(bar_raw, bar_raw + p_dim, T(0));
    return;
  }

  decode_rqs_knots(raw, cfg, pw, ph, W, H, xk, yk, dk, sig_s);
  int bin = 0;
  for (int k = 0; k < K; ++k) {
    if (x < xk[static_cast<size_t>(k + 1)]) {
      bin = k;
      break;
    }
    bin = k;
  }

  const T w = W[static_cast<size_t>(bin)];
  const T h = H[static_cast<size_t>(bin)];
  const T s = h / w;
  const T d_k = dk[static_cast<size_t>(bin)];
  const T d_k1 = dk[static_cast<size_t>(bin + 1)];
  const T xi =
      std::clamp((x - xk[static_cast<size_t>(bin)]) / w, T(0), T(1));
  const T xi1 = T(1) - xi;
  const T t = xi * xi1;
  const T num = h * (s * xi * xi + d_k * t);
  const T den = s + (d_k1 + d_k - T(2) * s) * t;
  const T q = d_k1 * xi * xi + T(2) * s * t + d_k * xi1 * xi1;

  // Step 8: ld = 2 log(s) + log(q) - 2 log(den)
  T bar_s = T(2) * bar_ld / s;
  const T bar_q = bar_ld / q;
  T bar_den = -T(2) * bar_ld / den;

  // Step 7: q = d_{k+1}*xi^2 + 2*s*t + d_k*(1-xi)^2
  T bar_dk1 = bar_q * (xi * xi);
  T bar_dk = bar_q * (xi1 * xi1);
  bar_s += bar_q * (T(2) * t);
  T bar_t = bar_q * (T(2) * s);
  T bar_xi = bar_q * (T(2) * d_k1 * xi - T(2) * d_k * xi1);

  // Step 6: y = y_k + num / den
  const T bar_yk = bar_y;
  const T bar_num = bar_y / den;
  bar_den -= bar_y * (num / (den * den));

  // Step 5: den = s + (d_{k+1} + d_k - 2s) * t
  bar_s += bar_den * (T(1) - T(2) * t);
  bar_dk1 += bar_den * t;
  bar_dk += bar_den * t;
  bar_t += bar_den * (d_k1 + d_k - T(2) * s);

  // Step 4: num = h * (s*xi^2 + d_k*t)
  T bar_h = bar_num * (s * xi * xi + d_k * t);
  bar_s += bar_num * h * (xi * xi);
  bar_dk += bar_num * h * t;
  bar_t += bar_num * h * d_k;
  bar_xi += bar_num * (T(2) * h * s * xi);

  // Step 3: t = xi * (1 - xi)
  bar_xi += bar_t * (T(1) - T(2) * xi);

  // Step 2: s = h / w
  bar_h += bar_s / w;
  T bar_w = -bar_s * s / w;

  // Step 1: xi = (x - x_k) / w
  bar_x = bar_xi / w;
  const T bar_xk = -bar_xi / w;
  bar_w += -bar_xi * xi / w;

  // Map (bar_xk, bar_w, bar_yk, bar_h) -> softmax raw widths/heights
  const T span = T(2) * B;
  const T sw = span * (T(1) - static_cast<T>(K) * cfg.min_w);
  const T sh = span * (T(1) - static_cast<T>(K) * cfg.min_h);

  T dot_pw = T(0);
  T dot_ph = T(0);
  for (int j = 0; j < K; ++j) {
    const T gW = (j < bin) ? bar_xk : ((j == bin) ? bar_w : T(0));
    const T gH = (j < bin) ? bar_yk : ((j == bin) ? bar_h : T(0));
    dot_pw += pw[static_cast<size_t>(j)] * (sw * gW);
    dot_ph += ph[static_cast<size_t>(j)] * (sh * gH);
  }
  for (int j = 0; j < K; ++j) {
    const T gW = (j < bin) ? bar_xk : ((j == bin) ? bar_w : T(0));
    const T gH = (j < bin) ? bar_yk : ((j == bin) ? bar_h : T(0));
    bar_raw[j] = pw[static_cast<size_t>(j)] * (sw * gW - dot_pw);
    bar_raw[K + j] = ph[static_cast<size_t>(j)] * (sh * gH - dot_ph);
  }
  for (int j = 0; j < K - 1; ++j) bar_raw[2 * K + j] = T(0);
  if (bin >= 1 && bin <= K - 1) {
    bar_raw[2 * K + bin - 1] =
        bar_dk * sig_s[static_cast<size_t>(bin - 1)];
  }
  if (bin + 1 >= 1 && bin + 1 <= K - 1) {
    bar_raw[2 * K + bin] = bar_dk1 * sig_s[static_cast<size_t>(bin)];
  }
}

}  // namespace rqs_detail

/// @brief Neural Spline Flow (rational-quadratic spline) conditional density estimator.
/// @tparam T Floating-point scalar type (`float` or `double`).
template <typename T>
class NsfEstimator {
 public:
  /// @brief Default-construct an unconfigured NSF estimator.
  NsfEstimator() = default;
  /// @brief Construct and validate a Neural Spline Flow estimator.
  /// @param param_dim Target parameter dimension (`>= 1`).
  /// @param feature_dim Conditioning feature dimension (`>= 0`).
  /// @param n_blocks Number of spline flow blocks (`>= 1`).
  /// @param hidden_dims Hidden widths inside each MADE spline conditioner.
  /// @param context_units Context projection width (`0` uses raw features).
  /// @param n_bins Number of rational-quadratic spline bins (`>= 2`).
  /// @param tail_bound Linear tail boundary `B` (`[-B, B]` spline support).
  /// @param permute Inter-block variable permutation strategy.
  /// @param min_bin_width Minimum normalized spline bin width.
  /// @param min_bin_height Minimum normalized spline bin height.
  /// @param min_derivative Minimum knot derivative floor (`> 0`).
  NsfEstimator(int param_dim, int feature_dim, int n_blocks = 4,
               std::vector<int> hidden_dims = {32, 32}, int context_units = 16,
               int n_bins = 8, double tail_bound = 4.0,
               PermuteKind permute = PermuteKind::Alternating,
               double min_bin_width = 1e-3, double min_bin_height = 1e-3,
               double min_derivative = 1e-3)
      : param_dim_(param_dim),
        feature_dim_(feature_dim),
        n_blocks_(n_blocks),
        hidden_dims_(std::move(hidden_dims)),
        context_units_(context_units),
        n_bins_(n_bins),
        tail_bound_(tail_bound),
        permute_(permute),
        min_bin_width_(min_bin_width),
        min_bin_height_(min_bin_height),
        min_derivative_(min_derivative) {
    validate_config();
  }

  /// @brief Return target parameter dimension.
  int param_dim() const { return param_dim_; }
  /// @brief Return conditioning feature dimension.
  int feature_dim() const { return feature_dim_; }
  /// @brief Return number of spline flow blocks.
  int n_blocks() const { return n_blocks_; }
  /// @brief Return conditioner hidden layer widths.
  const std::vector<int> &hidden_dims() const { return hidden_dims_; }
  /// @brief Return context MLP projection width.
  int context_units() const { return context_units_; }
  /// @brief Return number of spline bins per block.
  int n_bins() const { return n_bins_; }
  /// @brief Return spline linear tail boundary `B`.
  double tail_bound() const { return tail_bound_; }
  /// @brief Return inter-block permutation strategy.
  PermuteKind permute() const { return permute_; }
  /// @brief Return `true` if weights are initialized or trained.
  bool is_trained() const { return is_trained_; }
  /// @brief Return recorded training history.
  const TrainHistory &history() const { return history_; }
  /// @brief Return training loss curve across epochs.
  const std::vector<double> &loss_history() const { return history_.loss_history; }
  /// @brief Return validation loss curve across evaluation checkpoints.
  const std::vector<double> &val_loss_history() const {
    return history_.val_loss_history;
  }

  /// @brief Replace conditioner hidden layer widths and mark estimator untrained.
  /// @param hd New hidden layer widths.
  void set_hidden_dims(const std::vector<int> &hd) {
    auto old = std::move(hidden_dims_);
    hidden_dims_ = hd;
    try {
      validate_config();
    } catch (...) {
      hidden_dims_ = std::move(old);
      throw;
    }
    is_trained_ = false;
  }
  /// @brief Record external training history @p h and mark estimator trained.
  /// @param h Training history to store.
  void set_trained(const TrainHistory &h) {
    history_ = h;
    is_trained_ = true;
  }

  /// @brief Initialize context net and spline block weights deterministically from @p seed.
  /// @param seed Deterministic Philox4x32 RNG seed.
  void init_weights(uint64_t seed) {
    is_trained_ = false;
    validate_config();
    PhiloxRng rng(seed, 53u);
    ctx_net_.init(feature_dim_, context_units_, rng);
    const int c_eff = ctx_net_.eff_dim();
    const int p_out = 3 * n_bins_ - 1;
    blocks_.resize(static_cast<size_t>(n_blocks_));
    for (int b = 0; b < n_blocks_; ++b) {
      blocks_[static_cast<size_t>(b)].init(param_dim_, c_eff, p_out,
                                           hidden_dims_, b, permute_, rng);
    }
    is_trained_ = true;
  }

  /// @brief Collect raw pointers and sizes of all trainable NSF parameter buffers.
  /// @param ptrs Output vector of parameter buffer pointers.
  /// @param sizes Output vector of corresponding element counts.
  /// @param is_weight Optional output flags (`1` = weight matrix, `0` = bias vector).
  void collect_params(std::vector<T *> &ptrs, std::vector<size_t> &sizes,
                      std::vector<uint8_t> *is_weight = nullptr) {
    ctx_net_.collect_params(ptrs, sizes, is_weight);
    for (auto &blk : blocks_) blk.collect_params(ptrs, sizes, is_weight);
  }

  /// @brief Fit flow weights on `(theta, x)` dataset via Adam and early stopping.
  /// @param theta Contiguous `[N, param_dim]` parameter matrix.
  /// @param x Contiguous `[N, feature_dim]` conditioning feature matrix.
  /// @param N Number of samples.
  /// @param cfg Training configuration.
  /// @return Training history with train/val NLL curves.
  TrainHistory fit(const T *theta, const T *x, int64_t N,
                   const TrainConfig &cfg = TrainConfig{}) {
    return train_detail::fit_estimator_loop(*this, theta, x, N, feature_dim_,
                                              cfg);
  }

  /// @brief Compute mean negative log-likelihood and accumulate parameter gradients.
  /// @param theta Batch parameter matrix `[N, param_dim]`.
  /// @param x Batch feature matrix `[N, feature_dim]`.
  /// @param N Batch size.
  /// @param grad_ptrs Parameter gradient accumulators matching `collect_params`.
  /// @return Scalar mean NLL over the batch.
  double loss_and_grad_flat(const T *theta, const T *x, int64_t N,
                            std::vector<T *> &grad_ptrs) const {
    std::vector<T> lp(static_cast<size_t>(N));
    std::vector<T> bar_lp(static_cast<size_t>(N),
                          static_cast<T>(-1.0 / static_cast<double>(N)));
    forward_and_backward_impl(theta, x, N, bar_lp.data(), lp.data(), nullptr,
                              nullptr, &grad_ptrs, true, false);
    double sum = 0.0;
    for (T v : lp) sum += static_cast<double>(v);
    return -sum / static_cast<double>(N);
  }

  /// @brief Compute mean negative log-likelihood on `(theta, x)` without gradients.
  /// @param theta Batch parameter matrix `[N, param_dim]`.
  /// @param x Batch feature matrix `[N, feature_dim]`.
  /// @param N Batch size.
  /// @return Scalar mean NLL over the batch.
  double eval_loss_flat(const T *theta, const T *x, int64_t N) const {
    std::vector<T> lp(static_cast<size_t>(N));
    log_prob(theta, x, N, lp.data());
    double sum = 0.0;
    for (T v : lp) sum += static_cast<double>(v);
    return -sum / static_cast<double>(N);
  }

  /// @brief Evaluate conditional log-density `log q(theta | x)`.
  /// @param theta Query parameters `[N, param_dim]`.
  /// @param x Conditioning features `[N, feature_dim]`.
  /// @param N Batch size.
  /// @param out_lp Output log-probabilities `[N]`.
  void log_prob(const T *theta, const T *x, int64_t N, T *out_lp) const {
    ensure_ready();
    forward_and_backward_impl(theta, x, N, nullptr, out_lp, nullptr, nullptr,
                              nullptr, false, false);
  }

  /// @brief Evaluate `log q(theta | x)` and gradient `d(log q)/d(theta)`.
  /// @param theta Query parameters `[N, param_dim]`.
  /// @param x Conditioning features `[N, feature_dim]`.
  /// @param N Batch size.
  /// @param out_lp Output log-probabilities `[N]`.
  /// @param out_grad_theta Output gradients wrt `theta` `[N, param_dim]`.
  void log_prob_and_grad_theta(const T *theta, const T *x, int64_t N,
                               T *out_lp, T *out_grad_theta) const {
    ensure_ready();
    std::vector<T> bar_lp(static_cast<size_t>(N), T(1));
    forward_and_backward_impl(theta, x, N, bar_lp.data(), out_lp,
                              out_grad_theta, nullptr, nullptr, false, false);
  }

  /// @brief Evaluate `log q(theta | x)` and gradients wrt both `theta` and `x`.
  /// @param theta Query parameters `[N, param_dim]`.
  /// @param x Conditioning features `[N, feature_dim]`.
  /// @param N Batch size.
  /// @param out_lp Output log-probabilities `[N]`.
  /// @param out_grad_theta Output gradients wrt `theta` `[N, param_dim]`.
  /// @param out_grad_x Output gradients wrt `x` `[N, feature_dim]`.
  void log_prob_and_grad_theta_x(const T *theta, const T *x, int64_t N,
                                 T *out_lp, T *out_grad_theta,
                                 T *out_grad_x) const {
    ensure_ready();
    std::vector<T> bar_lp(static_cast<size_t>(N), T(1));
    forward_and_backward_impl(theta, x, N, bar_lp.data(), out_lp,
                              out_grad_theta, out_grad_x, nullptr, false, true);
  }

  /// @brief Draw conditional posterior samples from `q(theta | x_cond)`.
  /// @param x_cond Conditioning feature matrix `[n_cond, feature_dim]`.
  /// @param n_cond Number of conditioning contexts.
  /// @param n_samples Number of posterior samples per context.
  /// @param seed Deterministic Philox4x32 RNG seed.
  /// @param out_samples Output buffer `[n_cond * n_samples, param_dim]`.
  void sample(const T *x_cond, int64_t n_cond, int64_t n_samples, uint64_t seed,
              T *out_samples) const {
    ensure_ready();
    if (n_cond <= 0 || n_samples <= 0) return;

    const size_t total_sz = serde_detail::checked_mul(
        static_cast<size_t>(n_cond), static_cast<size_t>(n_samples),
        "NsfEstimator::sample: total");
    const int64_t total = static_cast<int64_t>(
        checked_int_from_size(total_sz, "NsfEstimator::sample: total"));
    const int D = param_dim_;
    const int p_out = 3 * n_bins_ - 1;
    const int c_eff = ctx_net_.eff_dim();

    typename made_detail::ContextNet<T>::Cache ctx_cache;
    ctx_net_.forward(n_cond, x_cond, ctx_cache);
    const T *ctx_cond = ctx_net_.enabled() ? ctx_cache.ctx.data() : x_cond;

    std::vector<T> ctx_rep;
    if (c_eff > 0) {
      ctx_rep.resize(serde_detail::checked_mul(
          total_sz, static_cast<size_t>(c_eff), "NsfEstimator::sample: ctx_rep"));
      for (int64_t n = 0; n < n_cond; ++n) {
        const T *src = ctx_cond + static_cast<size_t>(n) * c_eff;
        for (int64_t s = 0; s < n_samples; ++s) {
          T *dst = ctx_rep.data() +
                   (static_cast<size_t>(n) * n_samples + s) * c_eff;
          std::copy(src, src + c_eff, dst);
        }
      }
    }

    PhiloxRng rng(seed, 67u);
    const size_t total_d = serde_detail::checked_mul(
        total_sz, static_cast<size_t>(D), "NsfEstimator::sample: x");
    std::vector<T> x(total_d);
    for (T &v : x) v = static_cast<T>(rng.normal());

    std::vector<T> u(total_d);
    std::vector<T> made_out(serde_detail::checked_mul(
        total_d, static_cast<size_t>(p_out), "NsfEstimator::sample: made_out"));
    typename made_detail::MadeBlock<T>::Cache blk_cache;
    const auto rcfg = make_rqs_cfg();
    std::vector<T> pw, ph, W, H, xk, yk, dk, sig_s;

    for (int b = n_blocks_ - 1; b >= 0; --b) {
      const auto &blk = blocks_[static_cast<size_t>(b)];
      std::fill(u.begin(), u.end(), T(0));
      for (int d = 0; d < D; ++d) {
        blk.forward(total, u.data(), c_eff > 0 ? ctx_rep.data() : nullptr,
                    made_out.data(), blk_cache);
        for (int64_t row = 0; row < total; ++row) {
          const T *raw =
              made_out.data() + (static_cast<size_t>(row) * D + d) * p_out;
          const T y = x[static_cast<size_t>(row) * D + d];
          u[static_cast<size_t>(row) * D + d] = rqs_detail::rqs_inverse_scalar(
              y, raw, rcfg, pw, ph, W, H, xk, yk, dk, sig_s);
        }
      }
      for (int64_t row = 0; row < total; ++row) {
        const T *ur = u.data() + static_cast<size_t>(row) * D;
        T *xr = x.data() + static_cast<size_t>(row) * D;
        for (int d = 0; d < D; ++d) {
          xr[d] = ur[blk.inv_perm[static_cast<size_t>(d)]];
        }
      }
    }
    std::copy(x.begin(), x.end(), out_samples);
  }

  /// @brief Serialize MDN configuration, weights, and training history to TVBC v1 bytes.
  /// @return Serialized byte buffer.
  std::vector<uint8_t> to_bytes() const {
    validate_config();
    std::vector<uint8_t> out;
    serde_detail::append_tvbc_header(out, CdeKind::NSF, param_dim_,
                                     feature_dim_, 0, 0,
                                     static_cast<uint32_t>(sizeof(T)),
                                     is_trained_);
    serde_detail::append_i32(out, static_cast<int32_t>(n_blocks_));
    serde_detail::append_i32(out, static_cast<int32_t>(context_units_));
    serde_detail::append_i32(out, static_cast<int32_t>(n_bins_));
    serde_detail::append_f64(out, tail_bound_);
    serde_detail::append_f64(out, min_bin_width_);
    serde_detail::append_f64(out, min_bin_height_);
    serde_detail::append_f64(out, min_derivative_);
    serde_detail::append_u32(out, static_cast<uint32_t>(permute_));
    serde_detail::append_u32(out, static_cast<uint32_t>(hidden_dims_.size()));
    for (int h : hidden_dims_) serde_detail::append_i32(out, static_cast<int32_t>(h));

    if (is_trained_) {
      ctx_net_.serialize_into(out);
      for (const auto &blk : blocks_) blk.serialize_into(out);
    }
    serde_detail::append_history(out, history_);
    return out;
  }

  /// @brief Deserialize an `NsfEstimator` payload starting at @p off given parsed header @p hdr.
  /// @param data Serialized TVBC byte buffer.
  /// @param len Total length of `data` in bytes.
  /// @param off In/out cursor offset within `data`.
  /// @param hdr Already-parsed TVBC header.
  /// @return Reconstructed `NsfEstimator`.
  /// @throws std::runtime_error On invalid payload or truncation.
  static NsfEstimator<T> from_bytes_at(const uint8_t *data, size_t len,
                                       size_t &off,
                                       const serde_detail::TvbcHeader &hdr) {
    if (hdr.kind != CdeKind::NSF) {
      throw std::runtime_error("TVBC::from_bytes: expected NSF kind");
    }
    if (hdr.seq_len != 0 || hdr.token_dim != 0) {
      throw std::runtime_error("TVBC::from_bytes: unexpected token dims for NSF");
    }
    const int nb = static_cast<int>(serde_detail::read_i32(data, len, off, "nsf.n_blocks"));
    const int cu = static_cast<int>(serde_detail::read_i32(data, len, off, "nsf.ctx_units"));
    const int nbins = static_cast<int>(serde_detail::read_i32(data, len, off, "nsf.n_bins"));
    if (nb <= 0 || nb > kMaxCdeDim || cu < 0 || cu > kMaxCdeDim ||
        nbins < 2 || nbins > kMaxCdeDim) {
      throw std::runtime_error("TVBC::from_bytes: invalid nsf config");
    }
    const double tb = serde_detail::read_f64(data, len, off, "nsf.tail_bound");
    const double mw = serde_detail::read_f64(data, len, off, "nsf.min_w");
    const double mh = serde_detail::read_f64(data, len, off, "nsf.min_h");
    const double md = serde_detail::read_f64(data, len, off, "nsf.min_d");
    const auto pkind = static_cast<PermuteKind>(
        serde_detail::read_u32(data, len, off, "nsf.permute"));
    const uint32_t n_h = serde_detail::read_u32(data, len, off, "nsf.n_hidden");
    if (n_h == 0u || n_h > static_cast<uint32_t>(kMaxCdeDim) || n_h > (len - off) / 4u) {
      throw std::runtime_error("TVBC::from_bytes: invalid nsf.n_hidden");
    }
    std::vector<int> hdims(n_h);
    for (uint32_t i = 0; i < n_h; ++i) {
      hdims[i] = static_cast<int>(serde_detail::read_i32(data, len, off, "nsf.hdim"));
    }

    NsfEstimator<T> est(hdr.param_dim, hdr.feature_dim, nb, std::move(hdims),
                        cu, nbins, tb, pkind, mw, mh, md);
    est.is_trained_ = hdr.is_trained;
    if (est.is_trained_) {
      est.ctx_net_.deserialize_from(est.feature_dim_, est.context_units_, data,
                                    len, off, hdr.scalar_bytes);
      const int c_eff = est.ctx_net_.eff_dim();
      const int p_out = 3 * est.n_bins_ - 1;
      est.blocks_.resize(static_cast<size_t>(est.n_blocks_));
      for (int b = 0; b < est.n_blocks_; ++b) {
        est.blocks_[static_cast<size_t>(b)].deserialize_from(
            est.param_dim_, c_eff, p_out, est.hidden_dims_, data, len, off,
            hdr.scalar_bytes);
      }
    }
    est.history_ = serde_detail::read_history(data, len, off);
    return est;
  }

  /// @brief Deserialize a standalone `NsfEstimator` from TVBC binary bytes.
  /// @param data Serialized TVBC byte buffer.
  /// @param len Total length of `data` in bytes.
  /// @return Deserialized `NsfEstimator`.
  /// @throws std::runtime_error On header mismatch, truncation, or trailing bytes.
  static NsfEstimator<T> from_bytes(const uint8_t *data, size_t len) {
    size_t off = 0u;
    const auto hdr = serde_detail::read_tvbc_header(data, len, off);
    auto est = from_bytes_at(data, len, off, hdr);
    if (off != len) {
      throw std::runtime_error("TVBC::from_bytes: unexpected trailing bytes");
    }
    return est;
  }

 private:
  int param_dim_ = 0;
  int feature_dim_ = 0;
  int n_blocks_ = 4;
  std::vector<int> hidden_dims_{32, 32};
  int context_units_ = 16;
  int n_bins_ = 8;
  double tail_bound_ = 4.0;
  PermuteKind permute_ = PermuteKind::Alternating;
  double min_bin_width_ = 1e-3;
  double min_bin_height_ = 1e-3;
  double min_derivative_ = 1e-3;

  made_detail::ContextNet<T> ctx_net_;
  std::vector<made_detail::MadeBlock<T>> blocks_;
  bool is_trained_ = false;
  TrainHistory history_;

  rqs_detail::RqsParams1D<T> make_rqs_cfg() const {
    return {static_cast<T>(tail_bound_), n_bins_,
            static_cast<T>(min_bin_width_), static_cast<T>(min_bin_height_),
            static_cast<T>(min_derivative_)};
  }

  void validate_config() const {
    if (param_dim_ <= 0 || param_dim_ > kMaxCdeDim ||
        feature_dim_ < 0 || feature_dim_ > kMaxCdeDim) {
      throw std::invalid_argument(
          "NsfEstimator: param_dim in [1, 65536] and feature_dim in [0, 65536] required");
    }
    if (n_blocks_ <= 0 || n_blocks_ > kMaxCdeDim ||
        context_units_ < 0 || context_units_ > kMaxCdeDim ||
        n_bins_ < 2 || n_bins_ > kMaxCdeDim) {
      throw std::invalid_argument(
          "NsfEstimator: n_blocks in [1, 65536], context_units in [0, 65536], n_bins in [2, 65536] required");
    }
    (void)checked_int_from_size(
        serde_detail::checked_mul(static_cast<size_t>(param_dim_),
                                  static_cast<size_t>(3 * n_bins_ - 1),
                                  "NsfEstimator: D*p_out"),
        "NsfEstimator: D*p_out");
    if (hidden_dims_.empty()) {
      throw std::invalid_argument("NsfEstimator: hidden_dims must not be empty");
    }
    for (int h : hidden_dims_) {
      if (h <= 0 || h > kMaxCdeDim) {
        throw std::invalid_argument("NsfEstimator: hidden_dims must be in [1, 65536]");
      }
    }
    if (!(tail_bound_ > 0.0) || !std::isfinite(tail_bound_)) {
      throw std::invalid_argument("NsfEstimator: tail_bound must be > 0");
    }
    if (!(min_bin_width_ > 0.0) || n_bins_ * min_bin_width_ >= 1.0 ||
        !(min_bin_height_ > 0.0) || n_bins_ * min_bin_height_ >= 1.0 ||
        !(min_derivative_ > 0.0) || min_derivative_ >= 1.0) {
      throw std::invalid_argument("NsfEstimator: invalid RQS bin/slope bounds");
    }
    if (!is_valid_permute_kind(permute_)) {
      throw std::invalid_argument("NsfEstimator: invalid PermuteKind");
    }
  }

  void ensure_ready() const {
    if (!is_trained_) throw std::runtime_error("NsfEstimator: model is not trained");
  }

  void forward_and_backward_impl(const T *theta, const T *x, int64_t N,
                                 const T *bar_lp, T *out_lp,
                                 T *out_grad_theta, T *out_grad_x,
                                 std::vector<T *> *grad_ptrs,
                                 bool compute_weight_grads,
                                 bool compute_x_grad) const {
    const int D = param_dim_;
    const int p_out = 3 * n_bins_ - 1;
    const int c_eff = ctx_net_.eff_dim();
    const bool need_bwd = (bar_lp != nullptr) &&
                          (compute_weight_grads || out_grad_theta != nullptr ||
                           (compute_x_grad && out_grad_x != nullptr));

    typename made_detail::ContextNet<T>::Cache ctx_cache;
    ctx_net_.forward(N, x, ctx_cache);
    const T *ctx_ptr = ctx_net_.enabled() ? ctx_cache.ctx.data() : x;

    struct NsfBlockCache {
      typename made_detail::MadeBlock<T>::Cache made;
      std::vector<T> p;
      std::vector<T> made_out;
    };
    std::vector<NsfBlockCache> fcaches(static_cast<size_t>(n_blocks_));
    std::vector<T> u_cur(theta, theta + static_cast<size_t>(N) * D);
    std::vector<double> log_det(static_cast<size_t>(N), 0.0);

    const auto rcfg = make_rqs_cfg();
    std::vector<T> pw, ph, W, H, xk, yk, dk, sig_s;

    for (int b = 0; b < n_blocks_; ++b) {
      const auto &blk = blocks_[static_cast<size_t>(b)];
      auto &fc = fcaches[static_cast<size_t>(b)];
      fc.p.resize(static_cast<size_t>(N) * D);
      for (int64_t row = 0; row < N; ++row) {
        const T *ur = u_cur.data() + static_cast<size_t>(row) * D;
        T *pr = fc.p.data() + static_cast<size_t>(row) * D;
        for (int d = 0; d < D; ++d) pr[d] = ur[blk.perm[static_cast<size_t>(d)]];
      }
      fc.made_out.resize(static_cast<size_t>(N) * D * p_out);
      blk.forward(N, fc.p.data(), c_eff > 0 ? ctx_ptr : nullptr,
                  fc.made_out.data(), fc.made);

      for (int64_t row = 0; row < N; ++row) {
        double ld_row = 0.0;
        for (int d = 0; d < D; ++d) {
          const size_t idx = static_cast<size_t>(row) * D + d;
          const T *raw = fc.made_out.data() + idx * p_out;
          T y_val = T(0), ld_val = T(0);
          int bin = -1;
          rqs_detail::rqs_forward_scalar(fc.p[idx], raw, rcfg, y_val, ld_val,
                                         bin, pw, ph, W, H, xk, yk, dk, sig_s);
          u_cur[idx] = y_val;
          ld_row += static_cast<double>(ld_val);
        }
        log_det[static_cast<size_t>(row)] += ld_row;
      }
    }

    const double base_const =
        -0.5 * static_cast<double>(D) * std::log(2.0 * TVB_M_PI);
    for (int64_t row = 0; row < N; ++row) {
      double sq = 0.0;
      for (int d = 0; d < D; ++d) {
        const double v = static_cast<double>(u_cur[static_cast<size_t>(row) * D + d]);
        sq += v * v;
      }
      out_lp[row] = static_cast<T>(base_const - 0.5 * sq +
                                   log_det[static_cast<size_t>(row)]);
    }

    if (!need_bwd) return;

    const size_t n_nd = static_cast<size_t>(N) * D;
    std::vector<T> bar_u(n_nd);
    for (int64_t row = 0; row < N; ++row) {
      const T blp = bar_lp[row];
      for (int d = 0; d < D; ++d) {
        const size_t idx = static_cast<size_t>(row) * D + d;
        bar_u[idx] = -blp * u_cur[idx];
      }
    }

    const bool need_ctx_grad =
        (compute_weight_grads && ctx_net_.enabled()) ||
        (compute_x_grad && out_grad_x != nullptr);
    std::vector<T> bar_ctx_total;
    std::vector<T> bar_ctx_blk;
    if (need_ctx_grad && c_eff > 0) {
      bar_ctx_total.assign(static_cast<size_t>(N) * c_eff, T(0));
      bar_ctx_blk.resize(static_cast<size_t>(N) * c_eff);
    }

    const size_t ctx_g_count = ctx_net_.enabled() ? 4u : 0u;
    const size_t blk_g_count =
        blocks_[0].hidden_dims.size() * 2u + (c_eff > 0 ? 4u : 2u);

    std::vector<T> bar_out(static_cast<size_t>(N) * D * p_out);
    std::vector<T> g_flow(n_nd);
    std::vector<T> bar_p_net(n_nd);
    std::vector<T> bar_u_next(n_nd);

    for (int b = n_blocks_ - 1; b >= 0; --b) {
      const auto &blk = blocks_[static_cast<size_t>(b)];
      const auto &fc = fcaches[static_cast<size_t>(b)];

      for (int64_t row = 0; row < N; ++row) {
        const T blp = bar_lp[row];
        for (int d = 0; d < D; ++d) {
          const size_t idx = static_cast<size_t>(row) * D + d;
          const T *raw = fc.made_out.data() + idx * p_out;
          T *braw = bar_out.data() + idx * p_out;
          T bx = T(0);
          rqs_detail::rqs_backward_scalar(fc.p[idx], raw, rcfg, bar_u[idx], blp,
                                          bx, braw, pw, ph, W, H, xk, yk, dk,
                                          sig_s);
          g_flow[idx] = bx;
        }
      }

      size_t g_idx = ctx_g_count + static_cast<size_t>(b) * blk_g_count;
      std::vector<T *> empty_g;
      blk.backward(fc.made, bar_out.data(),
                   compute_weight_grads ? *grad_ptrs : empty_g, g_idx,
                   bar_p_net.data(),
                   (need_ctx_grad && c_eff > 0) ? bar_ctx_blk.data() : nullptr,
                   compute_weight_grads, need_ctx_grad);
      if (need_ctx_grad && c_eff > 0) {
        for (size_t i = 0; i < bar_ctx_total.size(); ++i) {
          bar_ctx_total[i] += bar_ctx_blk[i];
        }
      }

      for (int64_t row = 0; row < N; ++row) {
        const T *gf = g_flow.data() + static_cast<size_t>(row) * D;
        const T *bp = bar_p_net.data() + static_cast<size_t>(row) * D;
        T *un = bar_u_next.data() + static_cast<size_t>(row) * D;
        for (int d = 0; d < D; ++d) {
          un[blk.perm[static_cast<size_t>(d)]] = gf[d] + bp[d];
        }
      }
      bar_u.swap(bar_u_next);
    }

    if (out_grad_theta != nullptr) {
      std::copy(bar_u.begin(), bar_u.end(), out_grad_theta);
    }
    if (need_ctx_grad && c_eff > 0) {
      if (ctx_net_.enabled()) {
        size_t cg = 0u;
        std::vector<T *> empty_g;
        ctx_net_.backward(x, ctx_cache, bar_ctx_total.data(),
                          compute_weight_grads ? *grad_ptrs : empty_g, cg,
                          (compute_x_grad && out_grad_x != nullptr) ? out_grad_x
                                                                    : nullptr,
                          compute_weight_grads);
      } else if (compute_x_grad && out_grad_x != nullptr) {
        std::copy(bar_ctx_total.begin(), bar_ctx_total.end(), out_grad_x);
      }
    }
  }
};

// ---------------------------------------------------------------------------
// 4. Self-Attention Encoder & AttnMafEstimator<T>
// ---------------------------------------------------------------------------
/// @brief Multi-head self-attention sequence encoder (softmax or linear attention) for `AttnMafEstimator`.
/// @tparam T Floating-point scalar type (`float` or `double`).
template <typename T>
class AttnEncoder {
 public:
  /// @brief LayerNorm epsilon used across all transformer encoder blocks.
  static constexpr double kLnEps = 1e-5;

  /// @brief Default-construct an unconfigured attention encoder.
  AttnEncoder() = default;
  /// @brief Construct and validate a multi-head self-attention sequence encoder.
  /// @param n_tokens Number of input sequence tokens (`>= 1`).
  /// @param token_dim Input feature dimensionality per token (`>= 1`).
  /// @param d_model Transformer embedding width (divisible by @p n_heads).
  /// @param n_heads Number of attention heads (`>= 1`).
  /// @param n_blocks Number of transformer encoder layers (`>= 0`).
  /// @param ffn_mult Feed-forward expansion multiplier (`>= 1`).
  /// @param attn_type Attention kernel variant (`Softmax` or `Linear`).
  /// @param attn_bias Optional structural attention bias matrix.
  /// @param attn_bias_heads Number of heads in @p attn_bias (`0`, `1`, or `n_heads`).
  AttnEncoder(int n_tokens, int token_dim, int d_model = 32, int n_heads = 2,
              int n_blocks = 2, int ffn_mult = 2,
              AttnType attn_type = AttnType::Softmax,
              std::vector<T> attn_bias = {}, int attn_bias_heads = 0)
      : n_tokens_(n_tokens),
        token_dim_(token_dim),
        d_model_(d_model),
        n_heads_(n_heads),
        n_blocks_(n_blocks),
        ffn_mult_(ffn_mult),
        attn_type_(attn_type),
        attn_bias_(std::move(attn_bias)),
        attn_bias_heads_(attn_bias_heads) {
    validate_config();
  }

  /// @brief Return number of input sequence tokens.
  int n_tokens() const { return n_tokens_; }
  /// @brief Return input feature width per token.
  int token_dim() const { return token_dim_; }
  /// @brief Return transformer embedding width.
  int d_model() const { return d_model_; }
  /// @brief Return number of attention heads.
  int n_heads() const { return n_heads_; }
  /// @brief Return number of transformer encoder blocks.
  int n_blocks() const { return n_blocks_; }
  /// @brief Return feed-forward expansion multiplier.
  int ffn_mult() const { return ffn_mult_; }
  /// @brief Return per-head projection dimension `d_model / n_heads`.
  int head_dim() const { return d_model_ / n_heads_; }
  /// @brief Return hidden FFN width `ffn_mult * d_model`.
  int d_ff() const { return ffn_mult_ * d_model_; }
  /// @brief Return attention kernel variant.
  AttnType attn_type() const { return attn_type_; }
  /// @brief Return stored bias head count (`0`, `1`, or `n_heads`).
  int attn_bias_heads() const { return attn_bias_heads_; }
  /// @brief Return stored structural attention bias buffer.
  const std::vector<T> &attn_bias() const { return attn_bias_; }

  /// @brief Update structural attention bias and validate dimensions.
  /// @param bias Flattened attention bias tensor.
  /// @param n_bias_heads Head count (`0`, `1`, or `n_heads`).
  void set_attn_bias(std::vector<T> bias, int n_bias_heads) {
    auto old_bias = std::move(attn_bias_);
    const int old_heads = attn_bias_heads_;
    attn_bias_ = std::move(bias);
    attn_bias_heads_ = n_bias_heads;
    try {
      validate_config();
    } catch (...) {
      attn_bias_ = std::move(old_bias);
      attn_bias_heads_ = old_heads;
      throw;
    }
    if (attn_type_ == AttnType::Softmax && n_blocks_ > 0) {
      const size_t exp_bs =
          static_cast<size_t>(n_blocks_) * static_cast<size_t>(n_heads_);
      if (bias_scale_.size() != exp_bs) bias_scale_.assign(exp_bs, T(1));
    } else {
      bias_scale_.clear();
    }
  }

  /// @brief Validate optional runtime override attention bias compatibility.
  /// @param override_bias Optional attention bias pointer (`nullptr` disables override).
  /// @param override_bias_heads Head count (`0` when null, `1` or `n_heads` otherwise).
  /// @throws std::invalid_argument On incompatible bias shape or linear attention.
  void validate_override_bias(const T *override_bias,
                            int override_bias_heads) const {
    if (override_bias == nullptr) {
      if (override_bias_heads != 0) {
        throw std::invalid_argument(
            "AttnEncoder: non-zero override_bias_heads with null override_bias");
      }
      return;
    }
    if (attn_type_ == AttnType::Linear) {
      throw std::invalid_argument(
          "AttnEncoder: attn_bias requires attn_type=Softmax");
    }
    if (override_bias_heads != 1 && override_bias_heads != n_heads_) {
      throw std::invalid_argument(
          "AttnEncoder: override_bias_heads must be 1 or n_heads");
    }
  }

  /// @brief Initialize transformer encoder parameters deterministically from @p rng.
  /// @param rng Philox4x32 RNG stream.
  void init(PhiloxRng &rng) {
    validate_config();
    const int d = d_model_;
    const int dff = d_ff();

    Win_.resize(serde_detail::checked_mul(
        static_cast<size_t>(token_dim_), static_cast<size_t>(d),
        "AttnEncoder::init: Win"));
    bin_.assign(static_cast<size_t>(d), T(0));
    pos_.resize(serde_detail::checked_mul(
        static_cast<size_t>(n_tokens_), static_cast<size_t>(d),
        "AttnEncoder::init: pos"));
    train_detail::fill_normal(rng, Win_,
                              std::sqrt(2.0 / static_cast<double>(token_dim_ + d)));
    train_detail::fill_normal(rng, pos_, 0.02);

    blocks_.resize(static_cast<size_t>(n_blocks_));
    for (int l = 0; l < n_blocks_; ++l) {
      auto &b = blocks_[static_cast<size_t>(l)];
      b.ln1_g.assign(static_cast<size_t>(d), T(1));
      b.ln1_b.assign(static_cast<size_t>(d), T(0));
      b.Wqkv.resize(serde_detail::checked_mul(
          static_cast<size_t>(d),
          serde_detail::checked_mul(3u, static_cast<size_t>(d),
                                    "AttnEncoder::init: 3d"),
          "AttnEncoder::init: Wqkv"));
      b.bqkv.assign(static_cast<size_t>(3 * d), T(0));
      b.Wo.resize(serde_detail::checked_mul(
          static_cast<size_t>(d), static_cast<size_t>(d),
          "AttnEncoder::init: Wo"));
      b.bo.assign(static_cast<size_t>(d), T(0));
      b.ln2_g.assign(static_cast<size_t>(d), T(1));
      b.ln2_b.assign(static_cast<size_t>(d), T(0));
      b.Wf1.resize(serde_detail::checked_mul(
          static_cast<size_t>(d), static_cast<size_t>(dff),
          "AttnEncoder::init: Wf1"));
      b.bf1.assign(static_cast<size_t>(dff), T(0));
      b.Wf2.resize(serde_detail::checked_mul(
          static_cast<size_t>(dff), static_cast<size_t>(d),
          "AttnEncoder::init: Wf2"));
      b.bf2.assign(static_cast<size_t>(d), T(0));

      train_detail::fill_normal(rng, b.Wqkv, std::sqrt(1.0 / d));
      train_detail::fill_normal(rng, b.Wo, std::sqrt(0.5 / d));
      train_detail::fill_normal(rng, b.Wf1, std::sqrt(2.0 / (d + dff)));
      train_detail::fill_normal(rng, b.Wf2, std::sqrt(0.5 / dff));
    }

    lnf_g_.assign(static_cast<size_t>(d), T(1));
    lnf_b_.assign(static_cast<size_t>(d), T(0));
    if (attn_type_ == AttnType::Softmax && n_blocks_ > 0) {
      bias_scale_.assign(
          static_cast<size_t>(n_blocks_) * static_cast<size_t>(n_heads_), T(1));
    } else {
      bias_scale_.clear();
    }
  }

  /// @brief Collect raw pointers and sizes of all trainable encoder parameters.
  /// @param ptrs Output vector of parameter buffer pointers.
  /// @param sizes Output vector of corresponding element counts.
  /// @param is_weight Optional output flags (`1` = weight matrix, `0` = bias/LN/scale).
  void collect_params(std::vector<T *> &ptrs, std::vector<size_t> &sizes,
                      std::vector<uint8_t> *is_weight = nullptr) {
    auto push = [&](std::vector<T> &v, bool w) {
      ptrs.push_back(v.data());
      sizes.push_back(v.size());
      if (is_weight != nullptr) is_weight->push_back(w ? 1u : 0u);
    };
    push(Win_, true);
    push(bin_, false);
    push(pos_, false);
    for (auto &b : blocks_) {
      push(b.ln1_g, false);
      push(b.ln1_b, false);
      push(b.Wqkv, true);
      push(b.bqkv, false);
      push(b.Wo, true);
      push(b.bo, false);
      push(b.ln2_g, false);
      push(b.ln2_b, false);
      push(b.Wf1, true);
      push(b.bf1, false);
      push(b.Wf2, true);
      push(b.bf2, false);
    }
    push(lnf_g_, false);
    push(lnf_b_, false);
    if (!bias_scale_.empty()) push(bias_scale_, false);
  }

  /// @cond
  struct BlockCache {
    std::vector<T> a1, ln1_xhat, ln1_rstd;
    std::vector<T> qh, kh, vh;  // [N * H * T * dh]
    std::vector<T> probs;       // softmax: [N * H * T * T]
    std::vector<T> qp, kp, state, zsum, num, den;  // linear attn
    std::vector<T> o;
    std::vector<T> a2, ln2_xhat, ln2_rstd;
    std::vector<T> fh;
  };

  struct Cache {
    int64_t N = 0;
    const T *tokens = nullptr;
    const T *eff_bias_ptr = nullptr;
    int eff_bias_heads = 0;
    std::vector<BlockCache> blocks;
    std::vector<T> hn, lnf_xhat, lnf_rstd;
  };
  /// @endcond

  /// @brief Encode batched token sequences `[N, n_tokens, token_dim]` into mean-pooled context `[N, d_model]`.
  /// @param N Batch size.
  /// @param tokens Input token sequence buffer `[N, n_tokens, token_dim]`.
  /// @param out_ctx Output pooled context buffer `[N, d_model]`.
  /// @param cache Forward activation cache populated for @ref backward.
  /// @param override_bias Optional runtime attention bias override.
  /// @param override_bias_heads Head count of @p override_bias (`0`, `1`, or `n_heads`).
  void forward(int64_t N, const T *tokens, T *out_ctx, Cache &cache,
               const T *override_bias = nullptr,
               int override_bias_heads = 0) const {
    validate_override_bias(override_bias, override_bias_heads);
    const int TS = n_tokens_;
    const int F = token_dim_;
    const int d = d_model_;
    const int H = n_heads_;
    const int dh = head_dim();
    const int dff = d_ff();
    const int NT = checked_int_from_size(
        serde_detail::checked_mul(N, static_cast<size_t>(TS), "AttnEncoder: NT"),
        "AttnEncoder: NT");
    const T scale = static_cast<T>(1.0 / std::sqrt(static_cast<double>(dh)));

    const T *eff_bias =
        override_bias ? override_bias
                      : (!attn_bias_.empty() ? attn_bias_.data() : nullptr);
    const int eff_bias_heads =
        override_bias ? override_bias_heads : attn_bias_heads_;

    cache.N = N;
    cache.tokens = tokens;
    cache.eff_bias_ptr = eff_bias;
    cache.eff_bias_heads = eff_bias_heads;

    std::vector<T> h(static_cast<size_t>(NT) * d);
    linalg::gemm_nn<T>(NT, d, F, tokens, Win_.data(), h.data(), bin_.data());
    for (int64_t n = 0; n < N; ++n) {
      T *hn_ptr = h.data() + static_cast<size_t>(n) * TS * d;
      for (size_t i = 0; i < static_cast<size_t>(TS) * d; ++i) {
        hn_ptr[i] += pos_[i];
      }
    }

    const bool has_bias = (eff_bias != nullptr && eff_bias_heads > 0);

    cache.blocks.resize(static_cast<size_t>(n_blocks_));
    std::vector<T> qkv(static_cast<size_t>(NT) * 3 * d);
    std::vector<T> oh(static_cast<size_t>(N) * H * TS * dh);
    std::vector<T> attn_out(static_cast<size_t>(NT) * d);
    std::vector<T> ffn_out(static_cast<size_t>(NT) * d);
    std::vector<T> logits;
    if (attn_type_ == AttnType::Softmax) {
      logits.resize(static_cast<size_t>(TS) * TS);
    }

    for (int l = 0; l < n_blocks_; ++l) {
      const auto &bw = blocks_[static_cast<size_t>(l)];
      auto &bc = cache.blocks[static_cast<size_t>(l)];

      bc.a1.resize(static_cast<size_t>(NT) * d);
      bc.ln1_xhat.resize(static_cast<size_t>(NT) * d);
      bc.ln1_rstd.resize(static_cast<size_t>(NT));
      linalg::layer_norm_forward<T>(NT, d, h.data(), bw.ln1_g.data(),
                                    bw.ln1_b.data(), static_cast<T>(kLnEps),
                                    bc.a1.data(), bc.ln1_xhat.data(),
                                    bc.ln1_rstd.data());

      linalg::gemm_nn<T>(NT, 3 * d, d, bc.a1.data(), bw.Wqkv.data(), qkv.data(),
                         bw.bqkv.data());

      bc.qh.resize(static_cast<size_t>(N) * H * TS * dh);
      bc.kh.resize(static_cast<size_t>(N) * H * TS * dh);
      bc.vh.resize(static_cast<size_t>(N) * H * TS * dh);

      for (int64_t n = 0; n < N; ++n) {
        for (int t = 0; t < TS; ++t) {
          const T *qkv_row =
              qkv.data() + (static_cast<size_t>(n) * TS + t) * 3 * d;
          for (int head = 0; head < H; ++head) {
            const size_t dst_off =
                ((static_cast<size_t>(n) * H + head) * TS + t) * dh;
            std::copy(qkv_row + head * dh, qkv_row + (head + 1) * dh,
                      bc.qh.data() + dst_off);
            std::copy(qkv_row + d + head * dh, qkv_row + d + (head + 1) * dh,
                      bc.kh.data() + dst_off);
            std::copy(qkv_row + 2 * d + head * dh,
                      qkv_row + 2 * d + (head + 1) * dh, bc.vh.data() + dst_off);
          }
        }
      }

      if (attn_type_ == AttnType::Softmax) {
        bc.probs.resize(static_cast<size_t>(N) * H * TS * TS);
        for (int64_t n = 0; n < N; ++n) {
          for (int head = 0; head < H; ++head) {
            const size_t nh = static_cast<size_t>(n) * H + head;
            const T *qh_p = bc.qh.data() + nh * TS * dh;
            const T *kh_p = bc.kh.data() + nh * TS * dh;
            const T *vh_p = bc.vh.data() + nh * TS * dh;
            T *pr_p = bc.probs.data() + nh * TS * TS;
            T *oh_p = oh.data() + nh * TS * dh;

            linalg::gemm_nt<T>(TS, TS, dh, qh_p, dh, kh_p, dh, logits.data(),
                               TS, scale, T(0));
            if (has_bias) {
              const size_t bs_idx = static_cast<size_t>(l) * static_cast<size_t>(H) +
                                    static_cast<size_t>(head);
              const T bscale =
                  (bs_idx < bias_scale_.size()) ? bias_scale_[bs_idx] : T(1);
              const int bh = (eff_bias_heads == 1) ? 0 : head;
              const T *bptr = eff_bias + static_cast<size_t>(bh) * TS * TS;
              const size_t tt = static_cast<size_t>(TS) * TS;
              #pragma omp simd
              for (size_t i = 0; i < tt; ++i) {
                const T bv = bptr[i];
                logits[i] += std::isfinite(bv) ? (bscale * bv) : bv;
              }
            }
            linalg::softmax_rows<T>(TS, TS, logits.data(), pr_p);
            linalg::gemm_nn<T>(TS, dh, TS, pr_p, vh_p, oh_p);
          }
        }
      } else {
        const size_t nh_td = static_cast<size_t>(N) * H * TS * dh;
        const size_t nh_dd = static_cast<size_t>(N) * H * dh * dh;
        const size_t nh_d = static_cast<size_t>(N) * H * dh;
        const size_t nh_t = static_cast<size_t>(N) * H * TS;
        bc.qp.resize(nh_td);
        bc.kp.resize(nh_td);
        bc.state.resize(nh_dd);
        bc.zsum.resize(nh_d);
        bc.num.resize(nh_td);
        bc.den.resize(nh_t);

        for (size_t i = 0; i < nh_td; ++i) {
          bc.qp[i] = elu_plus1(bc.qh[i]);
          bc.kp[i] = elu_plus1(bc.kh[i]);
        }

        for (int64_t n = 0; n < N; ++n) {
          for (int head = 0; head < H; ++head) {
            const size_t nh = static_cast<size_t>(n) * H + head;
            const T *qp_p = bc.qp.data() + nh * TS * dh;
            const T *kp_p = bc.kp.data() + nh * TS * dh;
            const T *vh_p = bc.vh.data() + nh * TS * dh;
            T *st_p = bc.state.data() + nh * dh * dh;
            T *zs_p = bc.zsum.data() + nh * dh;
            T *num_p = bc.num.data() + nh * TS * dh;
            T *den_p = bc.den.data() + nh * TS;
            T *oh_p = oh.data() + nh * TS * dh;

            linalg::gemm_tn<T>(dh, dh, TS, kp_p, vh_p, st_p);
            linalg::sum_cols<T>(TS, dh, kp_p, zs_p);
            linalg::gemm_nn<T>(TS, dh, dh, qp_p, st_p, num_p);
            constexpr T kLinEps = T(1e-6);
            for (int t = 0; t < TS; ++t) {
              T dt = T(0);
              const T *qpt = qp_p + static_cast<size_t>(t) * dh;
              for (int j = 0; j < dh; ++j) dt += qpt[j] * zs_p[j];
              const T den = dt + kLinEps;
              den_p[t] = den;
              const T inv = T(1) / den;
              T *oht = oh_p + static_cast<size_t>(t) * dh;
              const T *numt = num_p + static_cast<size_t>(t) * dh;
              for (int j = 0; j < dh; ++j) oht[j] = numt[j] * inv;
            }
          }
        }
      }

      bc.o.resize(static_cast<size_t>(NT) * d);
      for (int64_t n = 0; n < N; ++n) {
        for (int t = 0; t < TS; ++t) {
          T *o_row = bc.o.data() + (static_cast<size_t>(n) * TS + t) * d;
          for (int head = 0; head < H; ++head) {
            const T *oh_ptr =
                oh.data() +
                ((static_cast<size_t>(n) * H + head) * TS + t) * dh;
            std::copy(oh_ptr, oh_ptr + dh, o_row + head * dh);
          }
        }
      }

      linalg::gemm_nn<T>(NT, d, d, bc.o.data(), bw.Wo.data(), attn_out.data(),
                         bw.bo.data());
      for (size_t i = 0; i < h.size(); ++i) h[i] += attn_out[i];

      bc.a2.resize(static_cast<size_t>(NT) * d);
      bc.ln2_xhat.resize(static_cast<size_t>(NT) * d);
      bc.ln2_rstd.resize(static_cast<size_t>(NT));
      linalg::layer_norm_forward<T>(NT, d, h.data(), bw.ln2_g.data(),
                                    bw.ln2_b.data(), static_cast<T>(kLnEps),
                                    bc.a2.data(), bc.ln2_xhat.data(),
                                    bc.ln2_rstd.data());

      bc.fh.resize(static_cast<size_t>(NT) * dff);
      linalg::gemm_nn<T>(NT, dff, d, bc.a2.data(), bw.Wf1.data(), bc.fh.data(),
                         bw.bf1.data());
      linalg::tanh_vec<T>(checked_int_from_size(bc.fh.size(), "cde"),
                          bc.fh.data(), bc.fh.data());

      linalg::gemm_nn<T>(NT, d, dff, bc.fh.data(), bw.Wf2.data(),
                         ffn_out.data(), bw.bf2.data());
      for (size_t i = 0; i < h.size(); ++i) h[i] += ffn_out[i];
    }

    cache.hn.resize(static_cast<size_t>(NT) * d);
    cache.lnf_xhat.resize(static_cast<size_t>(NT) * d);
    cache.lnf_rstd.resize(static_cast<size_t>(NT));
    linalg::layer_norm_forward<T>(NT, d, h.data(), lnf_g_.data(), lnf_b_.data(),
                                  static_cast<T>(kLnEps), cache.hn.data(),
                                  cache.lnf_xhat.data(), cache.lnf_rstd.data());

    const T inv_t = T(1) / static_cast<T>(TS);
    for (int64_t n = 0; n < N; ++n) {
      T *c_row = out_ctx + static_cast<size_t>(n) * d;
      std::fill(c_row, c_row + d, T(0));
      for (int t = 0; t < TS; ++t) {
        const T *hn_row =
            cache.hn.data() + (static_cast<size_t>(n) * TS + t) * d;
        for (int j = 0; j < d; ++j) c_row[j] += hn_row[j];
      }
      for (int j = 0; j < d; ++j) c_row[j] *= inv_t;
    }
  }

  /// @brief Backpropagate context gradients through the attention encoder.
  /// @param cache Forward activation cache from @ref forward.
  /// @param bar_ctx Upstream gradients wrt pooled context `[N, d_model]`.
  /// @param grad_ptrs Weight gradient buffers aligned with @ref collect_params.
  /// @param bar_tokens_out Optional output gradient buffer wrt input tokens (`nullptr` skips).
  /// @param compute_weight_grads Whether to accumulate parameter gradients.
  void backward(const Cache &cache, const T *bar_ctx,
                std::vector<T *> &grad_ptrs, T *bar_tokens_out,
                bool compute_weight_grads) const {
    const int64_t N = cache.N;
    const int TS = n_tokens_;
    const int F = token_dim_;
    const int d = d_model_;
    const int H = n_heads_;
    const int dh = head_dim();
    const int dff = d_ff();
    const int NT = checked_int_from_size(
        serde_detail::checked_mul(N, static_cast<size_t>(TS), "AttnEncoder: NT"),
        "AttnEncoder: NT");
    const T scale = static_cast<T>(1.0 / std::sqrt(static_cast<double>(dh)));

    // Map gradient pointers matching collect_params() order.
    T *dWin = nullptr, *dbin = nullptr, *dpos = nullptr;
    T *dlnf_g = nullptr, *dlnf_b = nullptr;
    T *dbias_scale = nullptr;
    const size_t blk_stride = 12u;
    const size_t lnf_base = 3u + static_cast<size_t>(n_blocks_) * blk_stride;
    if (compute_weight_grads) {
      dWin = grad_ptrs[0];
      dbin = grad_ptrs[1];
      dpos = grad_ptrs[2];
      dlnf_g = grad_ptrs[lnf_base + 0u];
      dlnf_b = grad_ptrs[lnf_base + 1u];
      if (!bias_scale_.empty()) {
        dbias_scale = grad_ptrs[lnf_base + 2u];
        std::fill(dbias_scale, dbias_scale + bias_scale_.size(), T(0));
      }
    }

    std::vector<T> bar_hn(static_cast<size_t>(NT) * d);
    const T inv_t = T(1) / static_cast<T>(TS);
    for (int64_t n = 0; n < N; ++n) {
      const T *bc = bar_ctx + static_cast<size_t>(n) * d;
      for (int t = 0; t < TS; ++t) {
        T *dst = bar_hn.data() + (static_cast<size_t>(n) * TS + t) * d;
        for (int j = 0; j < d; ++j) dst[j] = bc[j] * inv_t;
      }
    }

    std::vector<T> bar_h(static_cast<size_t>(NT) * d);
    std::vector<T> tmp_lnf_g(static_cast<size_t>(d));
    std::vector<T> tmp_lnf_b(static_cast<size_t>(d));
    linalg::layer_norm_backward<T>(
        NT, d, bar_hn.data(), cache.lnf_xhat.data(), cache.lnf_rstd.data(),
        lnf_g_.data(), bar_h.data(), compute_weight_grads ? dlnf_g : tmp_lnf_g.data(),
        compute_weight_grads ? dlnf_b : tmp_lnf_b.data(), false);

    std::vector<T> bar_pre(static_cast<size_t>(NT) * dff);
    std::vector<T> bar_a(static_cast<size_t>(NT) * d);
    std::vector<T> bar_ln(static_cast<size_t>(NT) * d);
    std::vector<T> bar_o_flat(static_cast<size_t>(NT) * d);
    std::vector<T> bar_oh(static_cast<size_t>(N) * H * TS * dh);
    std::vector<T> bar_qkv(static_cast<size_t>(NT) * 3 * d);
    std::vector<T> bar_q(static_cast<size_t>(TS) * dh);
    std::vector<T> bar_k(static_cast<size_t>(TS) * dh);
    std::vector<T> bar_v(static_cast<size_t>(TS) * dh);
    std::vector<T> bar_p, d_logits, bar_num, bar_den, bar_qp, bar_kp, bar_state,
        bar_zsum;
    if (attn_type_ == AttnType::Softmax) {
      bar_p.resize(static_cast<size_t>(TS) * TS);
      d_logits.resize(static_cast<size_t>(TS) * TS);
    } else {
      bar_num.resize(static_cast<size_t>(TS) * dh);
      bar_den.resize(static_cast<size_t>(TS));
      bar_qp.resize(static_cast<size_t>(TS) * dh);
      bar_kp.resize(static_cast<size_t>(TS) * dh);
      bar_state.resize(static_cast<size_t>(dh) * dh);
      bar_zsum.resize(static_cast<size_t>(dh));
    }

    for (int l = n_blocks_ - 1; l >= 0; --l) {
      const auto &bw = blocks_[static_cast<size_t>(l)];
      const auto &bc = cache.blocks[static_cast<size_t>(l)];
      const size_t bg = 3u + static_cast<size_t>(l) * blk_stride;

      // FFN backward
      if (compute_weight_grads) {
        linalg::gemm_tn<T>(dff, d, NT, bc.fh.data(), bar_h.data(),
                           grad_ptrs[bg + 10u]);
        linalg::sum_cols<T>(NT, d, bar_h.data(), grad_ptrs[bg + 11u]);
      }
      linalg::gemm_nt<T>(NT, dff, d, bar_h.data(), bw.Wf2.data(), bar_pre.data());
      for (size_t i = 0; i < bar_pre.size(); ++i) {
        const T fv = bc.fh[i];
        bar_pre[i] *= (T(1) - fv * fv);
      }
      if (compute_weight_grads) {
        linalg::gemm_tn<T>(d, dff, NT, bc.a2.data(), bar_pre.data(),
                           grad_ptrs[bg + 8u]);
        linalg::sum_cols<T>(NT, dff, bar_pre.data(), grad_ptrs[bg + 9u]);
      }
      linalg::gemm_nt<T>(NT, d, dff, bar_pre.data(), bw.Wf1.data(), bar_a.data());
      linalg::layer_norm_backward<T>(
          NT, d, bar_a.data(), bc.ln2_xhat.data(), bc.ln2_rstd.data(),
          bw.ln2_g.data(), bar_ln.data(),
          compute_weight_grads ? grad_ptrs[bg + 6u] : tmp_lnf_g.data(),
          compute_weight_grads ? grad_ptrs[bg + 7u] : tmp_lnf_b.data(), false);
      for (size_t i = 0; i < bar_h.size(); ++i) bar_h[i] += bar_ln[i];

      // Attention output projection backward
      if (compute_weight_grads) {
        linalg::gemm_tn<T>(d, d, NT, bc.o.data(), bar_h.data(),
                           grad_ptrs[bg + 4u]);
        linalg::sum_cols<T>(NT, d, bar_h.data(), grad_ptrs[bg + 5u]);
      }
      linalg::gemm_nt<T>(NT, d, d, bar_h.data(), bw.Wo.data(), bar_o_flat.data());

      for (int64_t n = 0; n < N; ++n) {
        for (int t = 0; t < TS; ++t) {
          const T *bo_row =
              bar_o_flat.data() + (static_cast<size_t>(n) * TS + t) * d;
          for (int head = 0; head < H; ++head) {
            T *dst = bar_oh.data() +
                     ((static_cast<size_t>(n) * H + head) * TS + t) * dh;
            std::copy(bo_row + head * dh, bo_row + (head + 1) * dh, dst);
          }
        }
      }

      for (int64_t n = 0; n < N; ++n) {
        for (int head = 0; head < H; ++head) {
          const size_t nh = static_cast<size_t>(n) * H + head;
          const T *qh_p = bc.qh.data() + nh * TS * dh;
          const T *kh_p = bc.kh.data() + nh * TS * dh;
          const T *vh_p = bc.vh.data() + nh * TS * dh;
          const T *bo_p = bar_oh.data() + nh * TS * dh;

          if (attn_type_ == AttnType::Softmax) {
            const T *pr_p = bc.probs.data() + nh * TS * TS;
            const T *bptr = nullptr;
            if (cache.eff_bias_ptr != nullptr && cache.eff_bias_heads > 0) {
              const int bh = (cache.eff_bias_heads == 1) ? 0 : head;
              bptr = cache.eff_bias_ptr + static_cast<size_t>(bh) * TS * TS;
            }
            linalg::gemm_nt<T>(TS, TS, dh, bo_p, vh_p, bar_p.data());
            linalg::gemm_tn<T>(TS, dh, TS, pr_p, bo_p, bar_v.data());
            for (int i = 0; i < TS; ++i) {
              const T *pr_i = pr_p + static_cast<size_t>(i) * TS;
              const T *bp_i = bar_p.data() + static_cast<size_t>(i) * TS;
              T *dl_i = d_logits.data() + static_cast<size_t>(i) * TS;
              bool row_const = false;
              if (bptr != nullptr) {
                const T *b_i = bptr + static_cast<size_t>(i) * TS;
                bool any_finite = false;
                bool any_pos_inf = false;
                for (int j = 0; j < TS; ++j) {
                  if (std::isfinite(b_i[j])) {
                    any_finite = true;
                  } else if (b_i[j] > T(0)) {
                    any_pos_inf = true;
                  }
                }
                row_const = (!any_finite || any_pos_inf);
              }
              if (row_const) {
                std::fill(dl_i, dl_i + TS, T(0));
                continue;
              }
              T dot = T(0);
              for (int j = 0; j < TS; ++j) dot += bp_i[j] * pr_i[j];
              for (int j = 0; j < TS; ++j) dl_i[j] = pr_i[j] * (bp_i[j] - dot);
            }
            if (bptr != nullptr && compute_weight_grads &&
                dbias_scale != nullptr && !bias_scale_.empty()) {
              T acc = T(0);
              const size_t tt = static_cast<size_t>(TS) * TS;
              for (size_t i = 0; i < tt; ++i) {
                if (std::isfinite(bptr[i])) acc += d_logits[i] * bptr[i];
              }
              const size_t bs_idx = static_cast<size_t>(l) * static_cast<size_t>(H) +
                                    static_cast<size_t>(head);
              if (bs_idx < bias_scale_.size()) {
                dbias_scale[bs_idx] += acc;
              }
            }
            linalg::gemm_nn<T>(TS, dh, TS, d_logits.data(), TS, kh_p, dh,
                               bar_q.data(), dh, scale, T(0));
            linalg::gemm_tn<T>(TS, dh, TS, d_logits.data(), TS, qh_p, dh,
                               bar_k.data(), dh, scale, T(0));
          } else {
            const T *qp_p = bc.qp.data() + nh * TS * dh;
            const T *kp_p = bc.kp.data() + nh * TS * dh;
            const T *st_p = bc.state.data() + nh * dh * dh;
            const T *zs_p = bc.zsum.data() + nh * dh;
            const T *num_p = bc.num.data() + nh * TS * dh;
            const T *den_p = bc.den.data() + nh * TS;

            for (int t = 0; t < TS; ++t) {
              const T inv = T(1) / den_p[t];
              const T *bot = bo_p + static_cast<size_t>(t) * dh;
              const T *numt = num_p + static_cast<size_t>(t) * dh;
              T *bnt = bar_num.data() + static_cast<size_t>(t) * dh;
              T bd = T(0);
              for (int j = 0; j < dh; ++j) {
                bnt[j] = bot[j] * inv;
                const T oht_j = numt[j] * inv;
                bd -= bot[j] * oht_j * inv;
              }
              bar_den[static_cast<size_t>(t)] = bd;
            }
            linalg::gemm_nt<T>(TS, dh, dh, bar_num.data(), st_p, bar_qp.data());
            for (int t = 0; t < TS; ++t) {
              const T bd = bar_den[static_cast<size_t>(t)];
              T *bqp = bar_qp.data() + static_cast<size_t>(t) * dh;
              for (int j = 0; j < dh; ++j) bqp[j] += bd * zs_p[j];
            }
            linalg::gemm_tn<T>(dh, dh, TS, qp_p, bar_num.data(), bar_state.data());
            std::fill(bar_zsum.begin(), bar_zsum.end(), T(0));
            for (int t = 0; t < TS; ++t) {
              const T bd = bar_den[static_cast<size_t>(t)];
              const T *qpt = qp_p + static_cast<size_t>(t) * dh;
              for (int j = 0; j < dh; ++j) bar_zsum[j] += bd * qpt[j];
            }
            linalg::gemm_nt<T>(TS, dh, dh, vh_p, bar_state.data(),
                               bar_kp.data());
            for (int t = 0; t < TS; ++t) {
              T *bkp = bar_kp.data() + static_cast<size_t>(t) * dh;
              for (int j = 0; j < dh; ++j) bkp[j] += bar_zsum[j];
            }
            linalg::gemm_nn<T>(TS, dh, dh, kp_p, bar_state.data(), bar_v.data());
            for (size_t i = 0; i < static_cast<size_t>(TS) * dh; ++i) {
              bar_q[i] = bar_qp[i] * elu_plus1_grad(qh_p[i]);
              bar_k[i] = bar_kp[i] * elu_plus1_grad(kh_p[i]);
            }
          }

          for (int t = 0; t < TS; ++t) {
            T *qkv_row =
                bar_qkv.data() + (static_cast<size_t>(n) * TS + t) * 3 * d;
            const size_t t_off = static_cast<size_t>(t) * dh;
            std::copy(bar_q.data() + t_off, bar_q.data() + t_off + dh,
                      qkv_row + head * dh);
            std::copy(bar_k.data() + t_off, bar_k.data() + t_off + dh,
                      qkv_row + d + head * dh);
            std::copy(bar_v.data() + t_off, bar_v.data() + t_off + dh,
                      qkv_row + 2 * d + head * dh);
          }
        }
      }

      if (compute_weight_grads) {
        linalg::gemm_tn<T>(d, 3 * d, NT, bc.a1.data(), bar_qkv.data(),
                           grad_ptrs[bg + 2u]);
        linalg::sum_cols<T>(NT, 3 * d, bar_qkv.data(), grad_ptrs[bg + 3u]);
      }
      linalg::gemm_nt<T>(NT, d, 3 * d, bar_qkv.data(), bw.Wqkv.data(),
                         bar_a.data());
      linalg::layer_norm_backward<T>(
          NT, d, bar_a.data(), bc.ln1_xhat.data(), bc.ln1_rstd.data(),
          bw.ln1_g.data(), bar_ln.data(),
          compute_weight_grads ? grad_ptrs[bg + 0u] : tmp_lnf_g.data(),
          compute_weight_grads ? grad_ptrs[bg + 1u] : tmp_lnf_b.data(), false);
      for (size_t i = 0; i < bar_h.size(); ++i) bar_h[i] += bar_ln[i];
    }

    if (compute_weight_grads) {
      linalg::gemm_tn<T>(F, d, NT, cache.tokens, bar_h.data(), dWin);
      linalg::sum_cols<T>(NT, d, bar_h.data(), dbin);
      std::fill(dpos, dpos + static_cast<size_t>(TS) * d, T(0));
      for (int64_t n = 0; n < N; ++n) {
        const T *bh = bar_h.data() + static_cast<size_t>(n) * TS * d;
        for (size_t i = 0; i < static_cast<size_t>(TS) * d; ++i) dpos[i] += bh[i];
      }
    }
    if (bar_tokens_out != nullptr) {
      linalg::gemm_nt<T>(NT, F, d, bar_h.data(), Win_.data(), bar_tokens_out);
    }
  }

  /// @brief Serialize encoder configuration and optional weights to @p out.
  void serialize_into(std::vector<uint8_t> &out,
                      bool write_weights = true) const {
    serde_detail::append_i32(out, static_cast<int32_t>(d_model_));
    serde_detail::append_i32(out, static_cast<int32_t>(n_heads_));
    serde_detail::append_i32(out, static_cast<int32_t>(n_blocks_));
    serde_detail::append_i32(out, static_cast<int32_t>(ffn_mult_));
    serde_detail::append_u32(out, static_cast<uint32_t>(attn_type_));
    serde_detail::append_i32(out, static_cast<int32_t>(attn_bias_heads_));
    serde_detail::append_fp_vec(out, attn_bias_);

    if (!write_weights) return;
    serde_detail::append_fp_vec(out, Win_);
    serde_detail::append_fp_vec(out, bin_);
    serde_detail::append_fp_vec(out, pos_);
    for (const auto &b : blocks_) {
      serde_detail::append_fp_vec(out, b.ln1_g);
      serde_detail::append_fp_vec(out, b.ln1_b);
      serde_detail::append_fp_vec(out, b.Wqkv);
      serde_detail::append_fp_vec(out, b.bqkv);
      serde_detail::append_fp_vec(out, b.Wo);
      serde_detail::append_fp_vec(out, b.bo);
      serde_detail::append_fp_vec(out, b.ln2_g);
      serde_detail::append_fp_vec(out, b.ln2_b);
      serde_detail::append_fp_vec(out, b.Wf1);
      serde_detail::append_fp_vec(out, b.bf1);
      serde_detail::append_fp_vec(out, b.Wf2);
      serde_detail::append_fp_vec(out, b.bf2);
    }
    serde_detail::append_fp_vec(out, lnf_g_);
    serde_detail::append_fp_vec(out, lnf_b_);
    serde_detail::append_fp_vec(out, bias_scale_);
  }

  /// @brief Deserialize encoder configuration and optional weights from @p data.
  void deserialize_from(int n_tokens, int token_dim, bool read_weights,
                        const uint8_t *data, size_t len, size_t &off,
                        uint32_t scalar_bytes) {
    n_tokens_ = n_tokens;
    token_dim_ = token_dim;
    d_model_ = static_cast<int>(serde_detail::read_i32(data, len, off, "enc.d_model"));
    n_heads_ = static_cast<int>(serde_detail::read_i32(data, len, off, "enc.n_heads"));
    n_blocks_ = static_cast<int>(serde_detail::read_i32(data, len, off, "enc.n_blocks"));
    ffn_mult_ = static_cast<int>(serde_detail::read_i32(data, len, off, "enc.ffn_mult"));
    if (d_model_ <= 0 || d_model_ > kMaxCdeDim || n_heads_ <= 0 ||
        n_heads_ > kMaxCdeDim || n_blocks_ < 0 || n_blocks_ > kMaxCdeDim ||
        ffn_mult_ <= 0 || ffn_mult_ > kMaxCdeDim) {
      throw std::runtime_error("TVBC::from_bytes: invalid enc config");
    }
    attn_type_ = static_cast<AttnType>(
        serde_detail::read_u32(data, len, off, "enc.attn_type"));
    attn_bias_heads_ = static_cast<int>(
        serde_detail::read_i32(data, len, off, "enc.attn_bias_heads"));
    attn_bias_ = serde_detail::read_fp_vec<T>(data, len, off, scalar_bytes,
                                             "enc.attn_bias");
    validate_config();

    if (!read_weights) return;
    auto rw = [&](const char *nm) {
      return serde_detail::read_fp_vec<T>(data, len, off, scalar_bytes, nm);
    };
    Win_ = rw("enc.Win");
    bin_ = rw("enc.bin");
    pos_ = rw("enc.pos");
    const int d = d_model_;
    const int dff = d_ff();
    const size_t exp_win = serde_detail::checked_mul(
        static_cast<size_t>(token_dim_), static_cast<size_t>(d), "enc.Win");
    const size_t exp_pos = serde_detail::checked_mul(
        static_cast<size_t>(n_tokens_), static_cast<size_t>(d), "enc.pos");
    if (Win_.size() != exp_win ||
        bin_.size() != static_cast<size_t>(d) ||
        pos_.size() != exp_pos) {
      throw std::runtime_error("TVBC::from_bytes: AttnEncoder input weight mismatch");
    }
    blocks_.resize(static_cast<size_t>(n_blocks_));
    const size_t exp_qkv = serde_detail::checked_mul(
        static_cast<size_t>(d), static_cast<size_t>(3 * d), "enc.Wqkv");
    const size_t exp_wo = serde_detail::checked_mul(
        static_cast<size_t>(d), static_cast<size_t>(d), "enc.Wo");
    const size_t exp_wf1 = serde_detail::checked_mul(
        static_cast<size_t>(d), static_cast<size_t>(dff), "enc.Wf1");
    const size_t exp_wf2 = serde_detail::checked_mul(
        static_cast<size_t>(dff), static_cast<size_t>(d), "enc.Wf2");
    for (int l = 0; l < n_blocks_; ++l) {
      auto &b = blocks_[static_cast<size_t>(l)];
      b.ln1_g = rw("enc.ln1_g");
      b.ln1_b = rw("enc.ln1_b");
      b.Wqkv = rw("enc.Wqkv");
      b.bqkv = rw("enc.bqkv");
      b.Wo = rw("enc.Wo");
      b.bo = rw("enc.bo");
      b.ln2_g = rw("enc.ln2_g");
      b.ln2_b = rw("enc.ln2_b");
      b.Wf1 = rw("enc.Wf1");
      b.bf1 = rw("enc.bf1");
      b.Wf2 = rw("enc.Wf2");
      b.bf2 = rw("enc.bf2");
      if (b.ln1_g.size() != static_cast<size_t>(d) ||
          b.ln1_b.size() != static_cast<size_t>(d) ||
          b.Wqkv.size() != exp_qkv ||
          b.bqkv.size() != static_cast<size_t>(3 * d) ||
          b.Wo.size() != exp_wo ||
          b.bo.size() != static_cast<size_t>(d) ||
          b.ln2_g.size() != static_cast<size_t>(d) ||
          b.ln2_b.size() != static_cast<size_t>(d) ||
          b.Wf1.size() != exp_wf1 ||
          b.bf1.size() != static_cast<size_t>(dff) ||
          b.Wf2.size() != exp_wf2 ||
          b.bf2.size() != static_cast<size_t>(d)) {
        throw std::runtime_error("TVBC::from_bytes: AttnEncoder block weight mismatch");
      }
    }
    lnf_g_ = rw("enc.lnf_g");
    lnf_b_ = rw("enc.lnf_b");
    auto raw_bs = rw("enc.bias_scale");
    const size_t exp_bs =
        (attn_type_ == AttnType::Softmax && n_blocks_ > 0)
            ? serde_detail::checked_mul(static_cast<size_t>(n_blocks_),
                                        static_cast<size_t>(n_heads_),
                                        "enc.bias_scale")
            : size_t{0};
    if (lnf_g_.size() != static_cast<size_t>(d) ||
        lnf_b_.size() != static_cast<size_t>(d)) {
      throw std::runtime_error("TVBC::from_bytes: AttnEncoder tail weight mismatch");
    }
    if (raw_bs.size() == exp_bs) {
      bias_scale_ = std::move(raw_bs);
    } else if (attn_type_ == AttnType::Softmax && n_blocks_ > 0 &&
               raw_bs.size() == 1u && attn_bias_heads_ > 0) {
      // Legacy scalar bias_scale format: broadcast to per-block per-head.
      bias_scale_.assign(exp_bs, raw_bs[0]);
    } else if (attn_type_ == AttnType::Softmax && n_blocks_ > 0 &&
               raw_bs.empty() && attn_bias_heads_ == 0) {
      // Legacy format without stored bias_scale: default to unit scale.
      bias_scale_.assign(exp_bs, T(1));
    } else {
      throw std::runtime_error("TVBC::from_bytes: AttnEncoder tail weight mismatch");
    }
  }

 private:
  struct BlockWeights {
    std::vector<T> ln1_g, ln1_b, Wqkv, bqkv, Wo, bo;
    std::vector<T> ln2_g, ln2_b, Wf1, bf1, Wf2, bf2;
  };

  int n_tokens_ = 0;
  int token_dim_ = 0;
  int d_model_ = 32;
  int n_heads_ = 2;
  int n_blocks_ = 2;
  int ffn_mult_ = 2;
  AttnType attn_type_ = AttnType::Softmax;
  std::vector<T> attn_bias_;
  int attn_bias_heads_ = 0;  // 0 = none, 1 = [T, T], n_heads = [H, T, T]

  std::vector<T> Win_, bin_, pos_;
  std::vector<BlockWeights> blocks_;
  std::vector<T> lnf_g_, lnf_b_;
  std::vector<T> bias_scale_;

  static T elu_plus1(T x) {
    return (x > T(0)) ? (x + T(1)) : std::exp(std::min(x, T(0)));
  }
  static T elu_plus1_grad(T x) {
    return (x > T(0)) ? T(1) : std::exp(std::min(x, T(0)));
  }

 public:
  /// @brief Validate encoder dimensions, head divisibility, and attention bias shape.
  /// @throws std::invalid_argument On invalid dimensions or bias shape.
  void validate_config() const {
    if (n_tokens_ < 1 || n_tokens_ > kMaxCdeDim ||
        token_dim_ < 1 || token_dim_ > kMaxCdeDim ||
        d_model_ < 1 || d_model_ > kMaxCdeDim ||
        n_heads_ < 1 || n_heads_ > kMaxCdeDim ||
        n_blocks_ < 0 || n_blocks_ > kMaxCdeDim ||
        ffn_mult_ < 1 || ffn_mult_ > kMaxCdeDim) {
      throw std::invalid_argument("AttnEncoder: invalid architecture dimensions");
    }
    (void)checked_int_from_size(
        serde_detail::checked_mul(static_cast<size_t>(d_model_), size_t{3},
                                  "AttnEncoder: 3*d"),
        "AttnEncoder: 3*d");
    (void)checked_int_from_size(
        serde_detail::checked_mul(static_cast<size_t>(d_model_),
                                  static_cast<size_t>(ffn_mult_),
                                  "AttnEncoder: d_ff"),
        "AttnEncoder: d_ff");
    if (d_model_ % n_heads_ != 0) {
      throw std::invalid_argument("AttnEncoder: d_model must be divisible by n_heads");
    }
    if (!is_valid_attn_type(attn_type_)) {
      throw std::invalid_argument("AttnEncoder: invalid AttnType");
    }
    if (attn_bias_heads_ > 0) {
      if (attn_type_ == AttnType::Linear) {
        throw std::invalid_argument(
            "AttnEncoder: attn_bias requires attn_type=Softmax");
      }
      if (attn_bias_heads_ != 1 && attn_bias_heads_ != n_heads_) {
        throw std::invalid_argument(
            "AttnEncoder: attn_bias_heads must be 0, 1, or n_heads");
      }
      const size_t expected = serde_detail::checked_mul(
          static_cast<size_t>(attn_bias_heads_),
          serde_detail::checked_mul(static_cast<size_t>(n_tokens_),
                                    static_cast<size_t>(n_tokens_),
                                    "AttnEncoder: T*T"),
          "AttnEncoder: attn_bias");
      if (attn_bias_.size() != expected) {
        throw std::invalid_argument("AttnEncoder: attn_bias size mismatch");
      }
    } else if (!attn_bias_.empty()) {
      throw std::invalid_argument(
          "AttnEncoder: non-empty attn_bias with attn_bias_heads == 0");
    }
  }
};

/// @brief Attention-encoded Masked Autoregressive Flow for structured sequential features.
/// @tparam T Floating-point scalar type (`float` or `double`).
template <typename T>
class AttnMafEstimator {
 public:
  /// @brief Default-construct an unconfigured `AttnMafEstimator`.
  AttnMafEstimator() = default;
  /// @brief Construct and validate an attention-encoded MAF estimator.
  /// @param param_dim Target parameter dimension (`>= 1`).
  /// @param seq_len Number of input observation tokens (`>= 1`).
  /// @param token_dim Feature width per token (`>= 1`).
  /// @param d_model Transformer embedding width.
  /// @param n_heads Number of attention heads.
  /// @param enc_blocks Number of transformer encoder layers.
  /// @param ffn_mult Encoder FFN width multiplier.
  /// @param flow_blocks Number of autoregressive flow blocks.
  /// @param flow_hidden_dims Hidden widths inside each MADE block.
  /// @param attn_type Attention kernel variant (`Softmax` or `Linear`).
  /// @param attn_bias Optional structural attention bias matrix.
  /// @param attn_bias_heads Number of heads in @p attn_bias (`0`, `1`, or `n_heads`).
  /// @param alpha_limit Tanh log-scale clamping limit (`> 0`).
  /// @param permute Inter-block variable permutation strategy.
  AttnMafEstimator(int param_dim, int seq_len, int token_dim, int d_model = 32,
                   int n_heads = 2, int enc_blocks = 2, int ffn_mult = 2,
                   int flow_blocks = 4, std::vector<int> flow_hidden_dims = {32, 32},
                   AttnType attn_type = AttnType::Softmax,
                   std::vector<T> attn_bias = {}, int attn_bias_heads = 0,
                   double alpha_limit = 7.0,
                   PermuteKind permute = PermuteKind::Alternating)
      : param_dim_(param_dim),
        seq_len_(seq_len),
        token_dim_(token_dim),
        encoder_(seq_len, token_dim, d_model, n_heads, enc_blocks, ffn_mult,
                 attn_type, std::move(attn_bias), attn_bias_heads),
        flow_(param_dim, d_model, flow_blocks, std::move(flow_hidden_dims),
              /*context_units=*/0, alpha_limit, permute) {
    validate_config();
  }

  /// @brief Validate encoder, flow, and joint parameter/token dimensions.
  /// @throws std::invalid_argument On invalid dimensions or configuration.
  void validate_config() const {
    if (param_dim_ <= 0 || param_dim_ > kMaxCdeDim ||
        seq_len_ <= 0 || seq_len_ > kMaxCdeDim ||
        token_dim_ <= 0 || token_dim_ > kMaxCdeDim) {
      throw std::invalid_argument(
          "AttnMafEstimator: param_dim, seq_len, token_dim must be in [1, 65536]");
    }
    const size_t f_sz = serde_detail::checked_mul(
        static_cast<size_t>(seq_len_), static_cast<size_t>(token_dim_),
        "AttnMafEstimator: feature_dim");
    if (f_sz > static_cast<size_t>(kMaxCdeDim)) {
      throw std::invalid_argument(
          "AttnMafEstimator: seq_len * token_dim must be <= 65536");
    }
    encoder_.validate_config();
    flow_.validate_config();
  }

  /// @brief Return target parameter dimension.
  int param_dim() const { return param_dim_; }
  /// @brief Return flattened conditioning feature dimension `seq_len * token_dim`.
  int feature_dim() const { return seq_len_ * token_dim_; }
  /// @brief Return input sequence length (number of tokens).
  int seq_len() const { return seq_len_; }
  /// @brief Return feature width per token.
  int token_dim() const { return token_dim_; }
  /// @brief Return number of attention heads.
  int n_heads() const { return encoder_.n_heads(); }
  /// @brief Return attention kernel variant.
  AttnType attn_type() const { return encoder_.attn_type(); }
  /// @brief Return stored attention bias head count.
  int attn_bias_heads() const { return encoder_.attn_bias_heads(); }
  /// @brief Return stored structural attention bias buffer.
  const std::vector<T> &attn_bias() const { return encoder_.attn_bias(); }
  /// @brief Return const reference to underlying @ref AttnEncoder.
  const AttnEncoder<T> &encoder() const { return encoder_; }
  /// @brief Return const reference to underlying @ref MafEstimator.
  const MafEstimator<T> &flow() const { return flow_; }
  /// @brief Return `true` if weights are initialized or trained.
  bool is_trained() const { return is_trained_; }
  /// @brief Return recorded training history.
  const TrainHistory &history() const { return history_; }
  /// @brief Return training loss curve across epochs.
  const std::vector<double> &loss_history() const { return history_.loss_history; }
  /// @brief Return validation loss curve across evaluation checkpoints.
  const std::vector<double> &val_loss_history() const {
    return history_.val_loss_history;
  }

  /// @brief Update structural attention bias and mark estimator untrained.
  /// @param bias Flattened attention bias tensor.
  /// @param n_bias_heads Head count (`0`, `1`, or `n_heads`).
  void set_attn_bias(std::vector<T> bias, int n_bias_heads) {
    encoder_.set_attn_bias(std::move(bias), n_bias_heads);
    is_trained_ = false;
  }
  /// @brief Replace flow MADE hidden layer widths and mark estimator untrained.
  /// @param hd New hidden layer widths.
  void set_hidden_dims(const std::vector<int> &hd) {
    flow_.set_hidden_dims(hd);
    is_trained_ = false;
  }
  /// @brief Record external training history @p h and mark estimator trained.
  /// @param h Training history to store.
  void set_trained(const TrainHistory &h) {
    history_ = h;
    is_trained_ = true;
    flow_.set_trained(h);
  }

  /// @brief Initialize encoder and flow weights deterministically from @p seed.
  /// @param seed Deterministic Philox4x32 RNG seed.
  void init_weights(uint64_t seed) {
    is_trained_ = false;
    validate_config();
    PhiloxRng rng(seed, 89u);
    encoder_.init(rng);
    flow_.init_weights(seed ^ 0x9E3779B97F4A7C15ull);
    is_trained_ = true;
  }

  /// @brief Collect raw pointers and sizes of all trainable encoder + flow parameters.
  /// @param ptrs Output vector of parameter buffer pointers.
  /// @param sizes Output vector of corresponding element counts.
  /// @param is_weight Optional output flags (`1` = weight matrix, `0` = bias/LN).
  void collect_params(std::vector<T *> &ptrs, std::vector<size_t> &sizes,
                      std::vector<uint8_t> *is_weight = nullptr) {
    encoder_.collect_params(ptrs, sizes, is_weight);
    flow_.collect_params(ptrs, sizes, is_weight);
  }

  /// @brief Fit encoder and flow jointly on `(theta, x_seq)` via Adam and early stopping.
  /// @param theta Contiguous `[N, param_dim]` parameter matrix.
  /// @param x_seq Contiguous `[N, seq_len, token_dim]` sequence observations.
  /// @param N Number of samples.
  /// @param cfg Training configuration.
  /// @param override_bias Optional structural attention bias override.
  /// @param override_bias_heads Head count of @p override_bias (`0`, `1`, or `n_heads`).
  /// @return Optimization loss history.
  TrainHistory fit(const T *theta, const T *x_seq, int64_t N,
                   const TrainConfig &cfg = TrainConfig{},
                   const T *override_bias = nullptr,
                   int override_bias_heads = 0) {
    encoder_.validate_override_bias(override_bias, override_bias_heads);
    if (override_bias != nullptr) {
      auto old_bias = encoder_.attn_bias();
      const int old_heads = encoder_.attn_bias_heads();
      const bool old_trained = is_trained_;
      const size_t expected = serde_detail::checked_mul(
          static_cast<size_t>(override_bias_heads),
          serde_detail::checked_mul(static_cast<size_t>(seq_len_),
                                    static_cast<size_t>(seq_len_),
                                    "AttnMafEstimator::fit: T*T"),
          "AttnMafEstimator::fit: attn_bias");
      std::vector<T> ab(override_bias, override_bias + expected);
      set_attn_bias(std::move(ab), override_bias_heads);
      try {
        return train_detail::fit_estimator_loop(*this, theta, x_seq, N,
                                                feature_dim(), cfg);
      } catch (...) {
        set_attn_bias(std::move(old_bias), old_heads);
        is_trained_ = old_trained && flow_.is_trained();
        throw;
      }
    }
    return train_detail::fit_estimator_loop(*this, theta, x_seq, N,
                                              feature_dim(), cfg);
  }

  /// @brief Compute mean NLL and accumulate encoder + flow parameter gradients into @p grad_ptrs.
  double loss_and_grad_flat(const T *theta, const T *x_seq, int64_t N,
                            std::vector<T *> &grad_ptrs) const {
    std::vector<T *> enc_p;
    std::vector<size_t> enc_s;
    const_cast<AttnEncoder<T> &>(encoder_).collect_params(enc_p, enc_s);
    const size_t n_enc_g = enc_p.size();

    std::vector<T *> enc_grads(grad_ptrs.begin(), grad_ptrs.begin() + n_enc_g);
    std::vector<T *> flow_grads(grad_ptrs.begin() + n_enc_g, grad_ptrs.end());

    const int d = encoder_.d_model();
    std::vector<T> ctx(static_cast<size_t>(N) * d);
    typename AttnEncoder<T>::Cache enc_cache;
    encoder_.forward(N, x_seq, ctx.data(), enc_cache);

    std::vector<T> bar_ctx(static_cast<size_t>(N) * d);
    const double loss = flow_.loss_and_grad_with_ctx(
        theta, ctx.data(), N, flow_grads, bar_ctx.data());

    encoder_.backward(enc_cache, bar_ctx.data(), enc_grads, nullptr, true);
    return loss;
  }

  /// @brief Evaluate mean negative log-likelihood over `(theta, x_seq)` without gradients.
  double eval_loss_flat(const T *theta, const T *x_seq, int64_t N) const {
    const int d = encoder_.d_model();
    std::vector<T> ctx(static_cast<size_t>(N) * d);
    typename AttnEncoder<T>::Cache enc_cache;
    encoder_.forward(N, x_seq, ctx.data(), enc_cache);
    return flow_.eval_loss_flat(theta, ctx.data(), N);
  }

  /// @brief Evaluate conditional log-density `log q(theta | x_seq)` for @p N queries.
  void log_prob(const T *theta, const T *x_seq, int64_t N, T *out_lp,
                const T *override_bias = nullptr,
                int override_bias_heads = 0) const {
    ensure_ready();
    const int d = encoder_.d_model();
    std::vector<T> ctx(static_cast<size_t>(N) * d);
    typename AttnEncoder<T>::Cache enc_cache;
    encoder_.forward(N, x_seq, ctx.data(), enc_cache, override_bias,
                     override_bias_heads);
    flow_.log_prob(theta, ctx.data(), N, out_lp);
  }

  /// @brief Evaluate `log q(theta | x_seq)` and `grad_theta log q(theta | x_seq)`.
  void log_prob_and_grad_theta(const T *theta, const T *x_seq, int64_t N,
                               T *out_lp, T *out_grad_theta,
                               const T *override_bias = nullptr,
                               int override_bias_heads = 0) const {
    ensure_ready();
    const int d = encoder_.d_model();
    std::vector<T> ctx(static_cast<size_t>(N) * d);
    typename AttnEncoder<T>::Cache enc_cache;
    encoder_.forward(N, x_seq, ctx.data(), enc_cache, override_bias,
                     override_bias_heads);
    flow_.log_prob_and_grad_theta(theta, ctx.data(), N, out_lp, out_grad_theta);
  }

  /// @brief Evaluate `log q(theta | x_seq)` along with gradients wrt `theta` and `x_seq`.
  void log_prob_and_grad_theta_x(const T *theta, const T *x_seq, int64_t N,
                                 T *out_lp, T *out_grad_theta,
                                 T *out_grad_x_seq,
                                 const T *override_bias = nullptr,
                                 int override_bias_heads = 0) const {
    ensure_ready();
    const int d = encoder_.d_model();
    std::vector<T> ctx(static_cast<size_t>(N) * d);
    typename AttnEncoder<T>::Cache enc_cache;
    encoder_.forward(N, x_seq, ctx.data(), enc_cache, override_bias,
                     override_bias_heads);
    std::vector<T> bar_ctx(static_cast<size_t>(N) * d);
    flow_.log_prob_and_grad_theta_x(theta, ctx.data(), N, out_lp,
                                    out_grad_theta, bar_ctx.data());
    std::vector<T *> empty_g;
    encoder_.backward(enc_cache, bar_ctx.data(), empty_g, out_grad_x_seq, false);
  }

  /// @brief Draw conditional posterior samples from `q(theta | x_seq_cond)`.
  void sample(const T *x_seq_cond, int64_t n_cond, int64_t n_samples,
              uint64_t seed, T *out_samples,
              const T *override_bias = nullptr,
              int override_bias_heads = 0) const {
    ensure_ready();
    encoder_.validate_override_bias(override_bias, override_bias_heads);
    if (n_cond <= 0 || n_samples <= 0) return;
    const int d = encoder_.d_model();
    std::vector<T> ctx(serde_detail::checked_mul(
        static_cast<size_t>(n_cond), static_cast<size_t>(d),
        "AttnMafEstimator::sample: ctx"));
    typename AttnEncoder<T>::Cache enc_cache;
    encoder_.forward(n_cond, x_seq_cond, ctx.data(), enc_cache, override_bias,
                     override_bias_heads);
    flow_.sample(ctx.data(), n_cond, n_samples, seed, out_samples);
  }

  /// @brief Serialize MDN configuration, weights, and training history to TVBC v1 bytes.
  /// @return Serialized byte buffer.
  std::vector<uint8_t> to_bytes() const {
    std::vector<uint8_t> out;
    serde_detail::append_tvbc_header(out, CdeKind::AttnMAF, param_dim_,
                                     feature_dim(), seq_len_, token_dim_,
                                     static_cast<uint32_t>(sizeof(T)),
                                     is_trained_);
    encoder_.serialize_into(out, is_trained_);
    const std::vector<uint8_t> flow_bytes = flow_.to_bytes();
    serde_detail::append_u64(out, static_cast<uint64_t>(flow_bytes.size()));
    out.insert(out.end(), flow_bytes.begin(), flow_bytes.end());
    serde_detail::append_history(out, history_);
    return out;
  }

  /// @brief Deserialize an `AttnMafEstimator` payload starting at @p off given parsed header @p hdr.
  /// @param data Serialized TVBC byte buffer.
  /// @param len Total length of `data` in bytes.
  /// @param off In/out cursor offset within `data`.
  /// @param hdr Already-parsed TVBC header.
  /// @return Reconstructed `AttnMafEstimator`.
  /// @throws std::runtime_error On invalid payload, mismatch, or truncation.
  static AttnMafEstimator<T> from_bytes_at(
      const uint8_t *data, size_t len, size_t &off,
      const serde_detail::TvbcHeader &hdr) {
    if (hdr.kind != CdeKind::AttnMAF) {
      throw std::runtime_error("TVBC::from_bytes: expected AttnMAF kind");
    }
    if (hdr.seq_len <= 0 || hdr.token_dim <= 0 ||
        serde_detail::checked_mul(static_cast<size_t>(hdr.seq_len),
                                  static_cast<size_t>(hdr.token_dim),
                                  "TVBC::from_bytes: AttnMAF feature_dim") !=
            static_cast<size_t>(hdr.feature_dim)) {
      throw std::runtime_error("TVBC::from_bytes: invalid AttnMAF token dimensions");
    }
    AttnMafEstimator<T> est;
    est.param_dim_ = hdr.param_dim;
    est.seq_len_ = hdr.seq_len;
    est.token_dim_ = hdr.token_dim;
    est.is_trained_ = hdr.is_trained;
    est.encoder_.deserialize_from(hdr.seq_len, hdr.token_dim, hdr.is_trained,
                                  data, len, off, hdr.scalar_bytes);
    const uint64_t flow_len =
        serde_detail::read_u64(data, len, off, "attn_maf.flow_len");
    if (flow_len > len - off) {
      throw std::runtime_error(
          "TVBC::from_bytes: nested flow chunk exceeds buffer");
    }
    est.flow_ = MafEstimator<T>::from_bytes(data + off,
                                            static_cast<size_t>(flow_len));
    off += static_cast<size_t>(flow_len);
    if (est.flow_.param_dim() != est.param_dim_ ||
        est.flow_.feature_dim() != est.encoder_.d_model() ||
        est.flow_.is_trained() != est.is_trained_) {
      throw std::runtime_error(
          "TVBC::from_bytes: AttnMAF encoder/flow dimension/state mismatch");
    }
    est.validate_config();
    est.history_ = serde_detail::read_history(data, len, off);
    return est;
  }

  /// @brief Deserialize a standalone `AttnMafEstimator` from TVBC binary bytes.
  /// @param data Serialized TVBC byte buffer.
  /// @param len Total length of `data` in bytes.
  /// @return Deserialized `AttnMafEstimator`.
  /// @throws std::runtime_error On header mismatch, truncation, or trailing bytes.
  static AttnMafEstimator<T> from_bytes(const uint8_t *data, size_t len) {
    size_t off = 0u;
    const auto hdr = serde_detail::read_tvbc_header(data, len, off);
    auto est = from_bytes_at(data, len, off, hdr);
    if (off != len) {
      throw std::runtime_error("TVBC::from_bytes: unexpected trailing bytes");
    }
    return est;
  }

 private:
  int param_dim_ = 0;
  int seq_len_ = 0;
  int token_dim_ = 0;
  AttnEncoder<T> encoder_;
  MafEstimator<T> flow_;
  bool is_trained_ = false;
  TrainHistory history_;

  void ensure_ready() const {
    if (!is_trained_) {
      throw std::runtime_error("AttnMafEstimator: model is not trained");
    }
  }
};

// ---------------------------------------------------------------------------
// 5. Variant Wrapper CdeModel<T> (Polymorphic Dispatch & TVBC Serde)
// ---------------------------------------------------------------------------
/// @brief Polymorphic value wrapper over MDN, MAF, NSF, and AttnMAF with TVBC v1 binary serialization.
/// @tparam T Floating-point scalar type (`float` or `double`).
template <typename T>
class CdeModel {
 public:
  /// @brief Variant type holding any supported conditional density estimator.
  using Variant = std::variant<MdnEstimator<T>, MafEstimator<T>,
                               NsfEstimator<T>, AttnMafEstimator<T>>;

  /// @brief Default-construct a `CdeModel` holding an uninitialized @ref MdnEstimator.
  CdeModel() = default;
  /// @brief Construct a `CdeModel` wrapping @ref MdnEstimator.
  explicit CdeModel(MdnEstimator<T> m) : var_(std::move(m)) {}
  /// @brief Construct a `CdeModel` wrapping @ref MafEstimator.
  explicit CdeModel(MafEstimator<T> m) : var_(std::move(m)) {}
  /// @brief Construct a `CdeModel` wrapping @ref NsfEstimator.
  explicit CdeModel(NsfEstimator<T> m) : var_(std::move(m)) {}
  /// @brief Construct a `CdeModel` wrapping @ref AttnMafEstimator.
  explicit CdeModel(AttnMafEstimator<T> m) : var_(std::move(m)) {}

  /// @brief Return estimator family enumerator (@ref CdeKind).
  CdeKind kind() const {
    switch (var_.index()) {
      case 0: return CdeKind::MDN;
      case 1: return CdeKind::MAF;
      case 2: return CdeKind::NSF;
      case 3: return CdeKind::AttnMAF;
    }
    return CdeKind::MDN;
  }

  /// @brief Return target parameter dimension.
  int param_dim() const {
    return std::visit([](const auto &m) { return m.param_dim(); }, var_);
  }
  /// @brief Return conditioning feature dimension.
  int feature_dim() const {
    return std::visit([](const auto &m) { return m.feature_dim(); }, var_);
  }
  /// @brief Return token sequence length (`0` for non-attention estimators).
  int seq_len() const {
    return std::visit(
        [](const auto &m) -> int {
          using M = std::decay_t<decltype(m)>;
          if constexpr (std::is_same_v<M, AttnMafEstimator<T>>) {
            return m.seq_len();
          } else {
            return 0;
          }
        },
        var_);
  }
  /// @brief Return per-token feature dimension (`0` for non-attention estimators).
  int token_dim() const {
    return std::visit(
        [](const auto &m) -> int {
          using M = std::decay_t<decltype(m)>;
          if constexpr (std::is_same_v<M, AttnMafEstimator<T>>) {
            return m.token_dim();
          } else {
            return 0;
          }
        },
        var_);
  }
  /// @brief Return number of attention heads (`0` for non-attention estimators).
  int n_heads() const {
    return std::visit(
        [](const auto &m) -> int {
          using M = std::decay_t<decltype(m)>;
          if constexpr (std::is_same_v<M, AttnMafEstimator<T>>) {
            return m.n_heads();
          } else {
            return 0;
          }
        },
        var_);
  }
  /// @brief Return attention kernel variant (`Softmax` for non-attention estimators).
  AttnType attn_type() const {
    return std::visit(
        [](const auto &m) -> AttnType {
          using M = std::decay_t<decltype(m)>;
          if constexpr (std::is_same_v<M, AttnMafEstimator<T>>) {
            return m.attn_type();
          } else {
            return AttnType::Softmax;
          }
        },
        var_);
  }
  /// @brief Return `true` if underlying estimator is trained or initialized.
  bool is_trained() const {
    return std::visit([](const auto &m) { return m.is_trained(); }, var_);
  }
  /// @brief Return training history of the wrapped estimator.
  const TrainHistory &history() const {
    return std::visit(
        [](const auto &m) -> const TrainHistory & { return m.history(); }, var_);
  }

  /// @brief Fit estimator parameters to `(theta, x)` samples by maximum likelihood.
  /// @param theta Contiguous `[N, param_dim]` parameter matrix.
  /// @param x Contiguous `[N, feature_dim]` observation feature matrix.
  /// @param N Number of training examples.
  /// @param cfg Optimization and validation split configuration.
  /// @return Epoch loss history produced by training.
  TrainHistory fit(const T *theta, const T *x, int64_t N,
                   const TrainConfig &cfg = TrainConfig{}) {
    return std::visit([&](auto &m) { return m.fit(theta, x, N, cfg); }, var_);
  }

  /// @brief Evaluate conditional log-density `log q(theta | x)` at `N` pairs.
  /// @param theta Contiguous `[N, param_dim]` query parameters.
  /// @param x Contiguous `[N, feature_dim]` conditioning features.
  /// @param N Number of queries.
  /// @param out_lp Output buffer of length `N`.
  /// @param override_bias Optional attention bias (AttnMAF only).
  /// @param override_bias_heads Number of heads in @p override_bias (AttnMAF only).
  /// @throws std::invalid_argument If `override_bias` is supplied for non-AttnMAF estimators.
  void log_prob(const T *theta, const T *x, int64_t N, T *out_lp,
                const T *override_bias = nullptr,
                int override_bias_heads = 0) const {
    std::visit(
        [&](const auto &m) {
          using M = std::decay_t<decltype(m)>;
          if constexpr (std::is_same_v<M, AttnMafEstimator<T>>) {
            m.log_prob(theta, x, N, out_lp, override_bias, override_bias_heads);
          } else {
            if (override_bias != nullptr || override_bias_heads != 0) {
              throw std::invalid_argument(
                  "CdeModel::log_prob: attn_bias is only supported for AttnMAF");
            }
            m.log_prob(theta, x, N, out_lp);
          }
        },
        var_);
  }
  /// @brief Evaluate `log q(theta | x)` and `grad_theta log q(theta | x)`.
  /// @param theta Contiguous `[N, param_dim]` query parameters.
  /// @param x Contiguous `[N, feature_dim]` conditioning features.
  /// @param N Number of queries.
  /// @param out_lp Output log-probability buffer of length `N`.
  /// @param out_grad_theta Output gradient buffer `[N, param_dim]`.
  /// @param override_bias Optional attention bias (AttnMAF only).
  /// @param override_bias_heads Number of heads in @p override_bias (AttnMAF only).
  /// @throws std::invalid_argument If `override_bias` is supplied for non-AttnMAF estimators.
  void log_prob_and_grad_theta(const T *theta, const T *x, int64_t N,
                               T *out_lp, T *out_grad_theta,
                               const T *override_bias = nullptr,
                               int override_bias_heads = 0) const {
    std::visit(
        [&](const auto &m) {
          using M = std::decay_t<decltype(m)>;
          if constexpr (std::is_same_v<M, AttnMafEstimator<T>>) {
            m.log_prob_and_grad_theta(theta, x, N, out_lp, out_grad_theta,
                                      override_bias, override_bias_heads);
          } else {
            if (override_bias != nullptr || override_bias_heads != 0) {
              throw std::invalid_argument(
                  "CdeModel::log_prob_and_grad_theta: attn_bias is only supported for AttnMAF");
            }
            m.log_prob_and_grad_theta(theta, x, N, out_lp, out_grad_theta);
          }
        },
        var_);
  }
  /// @brief Evaluate `log q(theta | x)` and gradients wrt both `theta` and `x`.
  /// @param theta Contiguous `[N, param_dim]` query parameters.
  /// @param x Contiguous `[N, feature_dim]` conditioning features.
  /// @param N Number of queries.
  /// @param out_lp Output log-probability buffer of length `N`.
  /// @param out_grad_theta Output gradient buffer `[N, param_dim]`.
  /// @param out_grad_x Output gradient buffer `[N, feature_dim]`.
  /// @param override_bias Optional attention bias (AttnMAF only).
  /// @param override_bias_heads Number of heads in @p override_bias (AttnMAF only).
  /// @throws std::invalid_argument If `override_bias` is supplied for non-AttnMAF estimators.
  void log_prob_and_grad_theta_x(const T *theta, const T *x, int64_t N,
                                 T *out_lp, T *out_grad_theta, T *out_grad_x,
                                 const T *override_bias = nullptr,
                                 int override_bias_heads = 0) const {
    std::visit(
        [&](const auto &m) {
          using M = std::decay_t<decltype(m)>;
          if constexpr (std::is_same_v<M, AttnMafEstimator<T>>) {
            m.log_prob_and_grad_theta_x(theta, x, N, out_lp, out_grad_theta,
                                        out_grad_x, override_bias,
                                        override_bias_heads);
          } else {
            if (override_bias != nullptr || override_bias_heads != 0) {
              throw std::invalid_argument(
                  "CdeModel::log_prob_and_grad_theta_x: attn_bias is only supported for AttnMAF");
            }
            m.log_prob_and_grad_theta_x(theta, x, N, out_lp, out_grad_theta,
                                        out_grad_x);
          }
        },
        var_);
  }
  /// @brief Draw conditional posterior samples from `q(theta | x_cond)`.
  /// @param x_cond Conditioning feature matrix `[n_cond, feature_dim]`.
  /// @param n_cond Number of conditioning contexts.
  /// @param n_samples Number of posterior samples per context.
  /// @param seed Deterministic Philox4x32 RNG seed.
  /// @param out_samples Output buffer `[n_cond * n_samples, param_dim]`.
  /// @param override_bias Optional attention bias (AttnMAF only).
  /// @param override_bias_heads Number of heads in @p override_bias (AttnMAF only).
  /// @throws std::invalid_argument If `override_bias` is supplied for non-AttnMAF estimators.
  void sample(const T *x_cond, int64_t n_cond, int64_t n_samples, uint64_t seed,
              T *out_samples, const T *override_bias = nullptr,
              int override_bias_heads = 0) const {
    std::visit(
        [&](const auto &m) {
          using M = std::decay_t<decltype(m)>;
          if constexpr (std::is_same_v<M, AttnMafEstimator<T>>) {
            m.sample(x_cond, n_cond, n_samples, seed, out_samples,
                     override_bias, override_bias_heads);
          } else {
            if (override_bias != nullptr || override_bias_heads != 0) {
              throw std::invalid_argument(
                  "CdeModel::sample: attn_bias is only supported for AttnMAF");
            }
            m.sample(x_cond, n_cond, n_samples, seed, out_samples);
          }
        },
        var_);
  }
  /// @brief Serialize the trained estimator into a portable TVBC v1 byte buffer.
  /// @return Serialized byte vector.
  /// @brief Serialize MDN configuration, weights, and training history to TVBC v1 bytes.
  /// @return Serialized byte buffer.
  std::vector<uint8_t> to_bytes() const {
    return std::visit([](const auto &m) { return m.to_bytes(); }, var_);
  }

  /// @brief Deserialize a @ref CdeModel from a TVBC v1 byte buffer.
  /// @param data Pointer to serialized TVBC byte buffer.
  /// @param len Byte length of @p data.
  /// @return Reconstructed estimator instance.
  /// @throws std::runtime_error On invalid header, corrupted payload, or trailing bytes.
  static CdeModel<T> from_bytes(const uint8_t *data, size_t len) {
    size_t off = 0u;
    const auto hdr = serde_detail::read_tvbc_header(data, len, off);
    CdeModel<T> model;
    switch (hdr.kind) {
      case CdeKind::MDN:
        model = CdeModel<T>(MdnEstimator<T>::from_bytes_at(data, len, off, hdr));
        break;
      case CdeKind::MAF:
        model = CdeModel<T>(MafEstimator<T>::from_bytes_at(data, len, off, hdr));
        break;
      case CdeKind::NSF:
        model = CdeModel<T>(NsfEstimator<T>::from_bytes_at(data, len, off, hdr));
        break;
      case CdeKind::AttnMAF:
        model = CdeModel<T>(
            AttnMafEstimator<T>::from_bytes_at(data, len, off, hdr));
        break;
    }
    if (off != len) {
      throw std::runtime_error("TVBC::from_bytes: unexpected trailing bytes");
    }
    return model;
  }

 private:
  Variant var_{MdnEstimator<T>{}};
};

/// @}

}  // namespace cde
}  // namespace tvb
