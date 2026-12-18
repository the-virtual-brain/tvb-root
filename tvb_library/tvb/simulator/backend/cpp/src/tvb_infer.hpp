#pragma once
// Pure C++17 Inference Engine: Standardizer, Amortized Neural Posterior
// Estimation (NpePosterior w/ deep ensembles + exact analytical score/gradient
// + Active Subspace Jacobi eigendecomposition + TVBN v1 binary serde),
// and parallel SBC / HPD / shrinkage-zscore / rank-normalized R-hat & ESS.
//
// Zero Python / nanobind / external dependencies; compiles cleanly with GCC,
// Clang, AppleClang, MSVC, and Emscripten wasm32.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef __EMSCRIPTEN__
#include <thread>
#endif

#include "../tvb_features.hpp"
#include "../tvb_rng.hpp"
#include "tvb_cde.hpp"
#include "tvb_linalg.hpp"
#include "tvb_priors.hpp"

namespace tvb {
namespace infer {

namespace infer_detail {

inline int resolve_threads(int n_threads) {
  if (n_threads > 0) {
#ifdef __EMSCRIPTEN__
    return 1;
#else
    return n_threads;
#endif
  }
#ifdef __EMSCRIPTEN__
  return 1;
#else
  const unsigned hc = std::thread::hardware_concurrency();
  return (hc > 0u) ? static_cast<int>(hc) : 1;
#endif
}

template <typename Fn>
inline void parallel_for_index(int64_t n_items, int n_threads, Fn &&fn) {
  if (n_items <= 0) return;
#ifdef __EMSCRIPTEN__
  (void)n_threads;
  for (int64_t i = 0; i < n_items; ++i) fn(i);
#else
  const int eff = resolve_threads(n_threads);
  const int n_workers =
      static_cast<int>(std::min<int64_t>(eff, n_items));
  if (n_workers <= 1) {
    for (int64_t i = 0; i < n_items; ++i) fn(i);
    return;
  }

  struct ThreadJoinGuard {
    std::atomic<bool> &failed;
    std::vector<std::thread> threads;
    explicit ThreadJoinGuard(std::atomic<bool> &f, size_t cap) : failed(f) {
      threads.reserve(cap);
    }
    ~ThreadJoinGuard() {
      if (!joined) failed.store(true, std::memory_order_release);
      join_all();
    }
    void join_all() {
      joined = true;
      for (auto &th : threads) {
        if (th.joinable()) th.join();
      }
    }
    ThreadJoinGuard(const ThreadJoinGuard &) = delete;
    ThreadJoinGuard &operator=(const ThreadJoinGuard &) = delete;

   private:
    bool joined = false;
  };

  std::atomic<int64_t> cursor{0};
  std::atomic<bool> failed{false};
  std::mutex err_mtx;
  std::exception_ptr first_err = nullptr;

  {
    ThreadJoinGuard guard(failed, static_cast<size_t>(n_workers));
    for (int w = 0; w < n_workers; ++w) {
      guard.threads.emplace_back([&]() {
        try {
          for (;;) {
            if (failed.load(std::memory_order_acquire)) break;
            const int64_t i = cursor.fetch_add(1, std::memory_order_relaxed);
            if (i >= n_items) break;
            fn(i);
          }
        } catch (...) {
          failed.store(true, std::memory_order_release);
          std::lock_guard<std::mutex> lk(err_mtx);
          if (!first_err) first_err = std::current_exception();
        }
      });
    }
    guard.join_all();
  }
  if (first_err) std::rethrow_exception(first_err);
#endif
}

inline void append_tvbn_magic(std::vector<uint8_t> &out) {
  out.push_back('T');
  out.push_back('V');
  out.push_back('B');
  out.push_back('N');
}

}  // namespace infer_detail

// ---------------------------------------------------------------------------
// 1. Standardizer
// ---------------------------------------------------------------------------
struct Standardizer {
  std::vector<double> theta_mean;
  std::vector<double> theta_std;
  std::vector<double> x_mean;
  std::vector<double> x_std;
  int param_dim = 0;
  int feature_dim = 0;
  int seq_len = 0;
  int token_dim = 0;
  bool token_mode = false;
  double min_std = 1e-8;

  template <typename T>
  void fit(const T *theta, const T *x, int64_t N, int D, int F) {
    if (N <= 0 || D <= 0 || F < 0) {
      throw std::invalid_argument("Standardizer::fit: invalid dimensions");
    }
    if (theta == nullptr || (F > 0 && x == nullptr)) {
      throw std::invalid_argument("Standardizer::fit: null input pointer");
    }
    param_dim = D;
    feature_dim = F;
    seq_len = 0;
    token_dim = 0;
    token_mode = false;

    std::vector<int64_t> good;
    good.reserve(static_cast<size_t>(N));
    for (int64_t i = 0; i < N; ++i) {
      bool ok = true;
      const T *tr = theta + static_cast<size_t>(i) * D;
      for (int d = 0; d < D; ++d) {
        if (!std::isfinite(tr[d])) {
          ok = false;
          break;
        }
      }
      if (ok && F > 0) {
        const T *xr = x + static_cast<size_t>(i) * F;
        for (int f = 0; f < F; ++f) {
          if (!std::isfinite(xr[f])) {
            ok = false;
            break;
          }
        }
      }
      if (ok) good.push_back(i);
    }
    if (good.empty()) {
      throw std::invalid_argument(
          "Standardizer::fit: all rows contain non-finite values");
    }

    const double inv_n = 1.0 / static_cast<double>(good.size());
    theta_mean.assign(static_cast<size_t>(D), 0.0);
    theta_std.assign(static_cast<size_t>(D), 0.0);
    for (int64_t gi : good) {
      const T *tr = theta + static_cast<size_t>(gi) * D;
      for (int d = 0; d < D; ++d) {
        theta_mean[static_cast<size_t>(d)] += static_cast<double>(tr[d]);
      }
    }
    for (int d = 0; d < D; ++d) theta_mean[static_cast<size_t>(d)] *= inv_n;
    for (int64_t gi : good) {
      const T *tr = theta + static_cast<size_t>(gi) * D;
      for (int d = 0; d < D; ++d) {
        const double dv =
            static_cast<double>(tr[d]) - theta_mean[static_cast<size_t>(d)];
        theta_std[static_cast<size_t>(d)] += dv * dv;
      }
    }
    for (int d = 0; d < D; ++d) {
      const double sd = std::sqrt(theta_std[static_cast<size_t>(d)] * inv_n);
      theta_std[static_cast<size_t>(d)] = (sd > min_std) ? sd : 1.0;
    }

    x_mean.assign(static_cast<size_t>(F), 0.0);
    x_std.assign(static_cast<size_t>(F), 0.0);
    if (F > 0) {
      for (int64_t gi : good) {
        const T *xr = x + static_cast<size_t>(gi) * F;
        for (int f = 0; f < F; ++f) {
          x_mean[static_cast<size_t>(f)] += static_cast<double>(xr[f]);
        }
      }
      for (int f = 0; f < F; ++f) x_mean[static_cast<size_t>(f)] *= inv_n;
      for (int64_t gi : good) {
        const T *xr = x + static_cast<size_t>(gi) * F;
        for (int f = 0; f < F; ++f) {
          const double dv =
              static_cast<double>(xr[f]) - x_mean[static_cast<size_t>(f)];
          x_std[static_cast<size_t>(f)] += dv * dv;
        }
      }
      for (int f = 0; f < F; ++f) {
        const double sd = std::sqrt(x_std[static_cast<size_t>(f)] * inv_n);
        x_std[static_cast<size_t>(f)] = (sd > min_std) ? sd : 1.0;
      }
    }
  }

  template <typename T>
  void fit_tokens(const T *theta, const T *tokens, int64_t N, int D, int T_seq,
                  int d_tok) {
    if (N <= 0 || D <= 0 || T_seq <= 0 || d_tok <= 0) {
      throw std::invalid_argument("Standardizer::fit_tokens: invalid dimensions");
    }
    if (theta == nullptr || tokens == nullptr) {
      throw std::invalid_argument(
          "Standardizer::fit_tokens: null input pointer");
    }
    param_dim = D;
    seq_len = T_seq;
    token_dim = d_tok;
    feature_dim = T_seq * d_tok;
    token_mode = true;

    const int F = feature_dim;
    std::vector<int64_t> good;
    good.reserve(static_cast<size_t>(N));
    for (int64_t i = 0; i < N; ++i) {
      bool ok = true;
      const T *tr = theta + static_cast<size_t>(i) * D;
      for (int d = 0; d < D; ++d) {
        if (!std::isfinite(tr[d])) {
          ok = false;
          break;
        }
      }
      if (ok) {
        const T *xr = tokens + static_cast<size_t>(i) * F;
        for (int f = 0; f < F; ++f) {
          if (!std::isfinite(xr[f])) {
            ok = false;
            break;
          }
        }
      }
      if (ok) good.push_back(i);
    }
    if (good.empty()) {
      throw std::invalid_argument(
          "Standardizer::fit_tokens: all rows contain non-finite values");
    }

    const double inv_n = 1.0 / static_cast<double>(good.size());
    theta_mean.assign(static_cast<size_t>(D), 0.0);
    theta_std.assign(static_cast<size_t>(D), 0.0);
    for (int64_t gi : good) {
      const T *tr = theta + static_cast<size_t>(gi) * D;
      for (int d = 0; d < D; ++d) {
        theta_mean[static_cast<size_t>(d)] += static_cast<double>(tr[d]);
      }
    }
    for (int d = 0; d < D; ++d) theta_mean[static_cast<size_t>(d)] *= inv_n;
    for (int64_t gi : good) {
      const T *tr = theta + static_cast<size_t>(gi) * D;
      for (int d = 0; d < D; ++d) {
        const double dv =
            static_cast<double>(tr[d]) - theta_mean[static_cast<size_t>(d)];
        theta_std[static_cast<size_t>(d)] += dv * dv;
      }
    }
    for (int d = 0; d < D; ++d) {
      const double sd = std::sqrt(theta_std[static_cast<size_t>(d)] * inv_n);
      theta_std[static_cast<size_t>(d)] = (sd > min_std) ? sd : 1.0;
    }

    const double inv_nt =
        1.0 / (static_cast<double>(good.size()) * static_cast<double>(T_seq));
    x_mean.assign(static_cast<size_t>(d_tok), 0.0);
    x_std.assign(static_cast<size_t>(d_tok), 0.0);
    for (int64_t gi : good) {
      const T *xr = tokens + static_cast<size_t>(gi) * F;
      for (int t = 0; t < T_seq; ++t) {
        const T *tr = xr + static_cast<size_t>(t) * d_tok;
        for (int f = 0; f < d_tok; ++f) {
          x_mean[static_cast<size_t>(f)] += static_cast<double>(tr[f]);
        }
      }
    }
    for (int f = 0; f < d_tok; ++f) x_mean[static_cast<size_t>(f)] *= inv_nt;
    for (int64_t gi : good) {
      const T *xr = tokens + static_cast<size_t>(gi) * F;
      for (int t = 0; t < T_seq; ++t) {
        const T *tr = xr + static_cast<size_t>(t) * d_tok;
        for (int f = 0; f < d_tok; ++f) {
          const double dv =
              static_cast<double>(tr[f]) - x_mean[static_cast<size_t>(f)];
          x_std[static_cast<size_t>(f)] += dv * dv;
        }
      }
    }
    for (int f = 0; f < d_tok; ++f) {
      const double sd = std::sqrt(x_std[static_cast<size_t>(f)] * inv_nt);
      x_std[static_cast<size_t>(f)] = (sd > min_std) ? sd : 1.0;
    }
  }

  // log |d(theta_std) / du| = -sum_d log(theta_std[d])
  double log_abs_det_jacobian_theta() const {
    double acc = 0.0;
    for (double s : theta_std) acc -= std::log(s);
    return acc;
  }

  template <typename InT, typename OutT>
  void transform_theta(const InT *u, int64_t N, OutT *out) const {
    const int D = param_dim;
    for (int64_t i = 0; i < N; ++i) {
      const InT *src = u + static_cast<size_t>(i) * D;
      OutT *dst = out + static_cast<size_t>(i) * D;
      for (int d = 0; d < D; ++d) {
        dst[d] = static_cast<OutT>(
            (static_cast<double>(src[d]) - theta_mean[static_cast<size_t>(d)]) /
            theta_std[static_cast<size_t>(d)]);
      }
    }
  }

  template <typename InT, typename OutT>
  void inverse_theta(const InT *u_std, int64_t N, OutT *out) const {
    const int D = param_dim;
    for (int64_t i = 0; i < N; ++i) {
      const InT *src = u_std + static_cast<size_t>(i) * D;
      OutT *dst = out + static_cast<size_t>(i) * D;
      for (int d = 0; d < D; ++d) {
        dst[d] = static_cast<OutT>(
            static_cast<double>(src[d]) * theta_std[static_cast<size_t>(d)] +
            theta_mean[static_cast<size_t>(d)]);
      }
    }
  }

  template <typename InT, typename OutT>
  void transform_x(const InT *x, int64_t N, OutT *out) const {
    if (token_mode) {
      transform_tokens(x, N, seq_len, token_dim, out);
      return;
    }
    const int F = feature_dim;
    if (F <= 0) return;
    for (int64_t i = 0; i < N; ++i) {
      const InT *src = x + static_cast<size_t>(i) * F;
      OutT *dst = out + static_cast<size_t>(i) * F;
      for (int f = 0; f < F; ++f) {
        dst[f] = static_cast<OutT>(
            (static_cast<double>(src[f]) - x_mean[static_cast<size_t>(f)]) /
            x_std[static_cast<size_t>(f)]);
      }
    }
  }

  template <typename InT, typename OutT>
  void transform_tokens(const InT *tokens, int64_t N, int T_seq, int d_tok,
                        OutT *out) const {
    if (T_seq <= 0 || d_tok <= 0) return;
    if (token_mode) {
      if (static_cast<int>(x_mean.size()) != d_tok) {
        throw std::invalid_argument(
            "Standardizer::transform_tokens: token_dim mismatch");
      }
      for (int64_t i = 0; i < N; ++i) {
        for (int t = 0; t < T_seq; ++t) {
          const size_t base = (static_cast<size_t>(i) * T_seq + t) * d_tok;
          for (int f = 0; f < d_tok; ++f) {
            out[base + f] = static_cast<OutT>(
                (static_cast<double>(tokens[base + f]) -
                 x_mean[static_cast<size_t>(f)]) /
                x_std[static_cast<size_t>(f)]);
          }
        }
      }
    } else {
      const int F = T_seq * d_tok;
      if (static_cast<int>(x_mean.size()) != F) {
        throw std::invalid_argument(
            "Standardizer::transform_tokens: feature_dim mismatch");
      }
      for (int64_t i = 0; i < N; ++i) {
        const InT *src = tokens + static_cast<size_t>(i) * F;
        OutT *dst = out + static_cast<size_t>(i) * F;
        for (int f = 0; f < F; ++f) {
          dst[f] = static_cast<OutT>(
              (static_cast<double>(src[f]) - x_mean[static_cast<size_t>(f)]) /
              x_std[static_cast<size_t>(f)]);
        }
      }
    }
  }

  void serialize_into(std::vector<uint8_t> &out) const {
    using namespace cde::serde_detail;
    append_i32(out, static_cast<int32_t>(param_dim));
    append_i32(out, static_cast<int32_t>(feature_dim));
    append_i32(out, static_cast<int32_t>(seq_len));
    append_i32(out, static_cast<int32_t>(token_dim));
    append_u32(out, token_mode ? 1u : 0u);
    append_f64(out, min_std);
    append_f64_vec(out, theta_mean);
    append_f64_vec(out, theta_std);
    append_f64_vec(out, x_mean);
    append_f64_vec(out, x_std);
  }

  static Standardizer deserialize_from(const uint8_t *data, size_t len,
                                       size_t &off) {
    using namespace cde::serde_detail;
    Standardizer sc;
    sc.param_dim = static_cast<int>(read_i32(data, len, off, "std.param_dim"));
    sc.feature_dim =
        static_cast<int>(read_i32(data, len, off, "std.feature_dim"));
    sc.seq_len = static_cast<int>(read_i32(data, len, off, "std.seq_len"));
    sc.token_dim = static_cast<int>(read_i32(data, len, off, "std.token_dim"));
    sc.token_mode = (read_u32(data, len, off, "std.token_mode") != 0u);
    sc.min_std = read_f64(data, len, off, "std.min_std");
    sc.theta_mean = read_f64_vec(data, len, off, "std.theta_mean");
    sc.theta_std = read_f64_vec(data, len, off, "std.theta_std");
    sc.x_mean = read_f64_vec(data, len, off, "std.x_mean");
    sc.x_std = read_f64_vec(data, len, off, "std.x_std");

    if (sc.param_dim <= 0 || sc.param_dim > cde::kMaxCdeDim ||
        sc.feature_dim < 0 || sc.feature_dim > cde::kMaxCdeDim ||
        sc.seq_len < 0 || sc.seq_len > cde::kMaxCdeDim ||
        sc.token_dim < 0 || sc.token_dim > cde::kMaxCdeDim ||
        !std::isfinite(sc.min_std) || sc.min_std < 0.0 ||
        sc.theta_mean.size() != static_cast<size_t>(sc.param_dim) ||
        sc.theta_std.size() != static_cast<size_t>(sc.param_dim) ||
        sc.x_mean.size() != sc.x_std.size()) {
      throw std::runtime_error(
          "TVBN::from_bytes: invalid Standardizer dimensions");
    }
    if (sc.token_mode) {
      if (sc.seq_len <= 0 || sc.token_dim <= 0 ||
          checked_mul(static_cast<size_t>(sc.seq_len),
                      static_cast<size_t>(sc.token_dim),
                      "TVBN::from_bytes: std dims") !=
              static_cast<size_t>(sc.feature_dim)) {
        throw std::runtime_error(
            "TVBN::from_bytes: invalid Standardizer token_mode dims");
      }
    } else if (sc.seq_len != 0 || sc.token_dim != 0) {
      throw std::runtime_error(
          "TVBN::from_bytes: unexpected token dims when token_mode is false");
    }
    const size_t exp_x =
        sc.token_mode ? static_cast<size_t>(sc.token_dim)
                      : static_cast<size_t>(sc.feature_dim);
    if (sc.x_mean.size() != exp_x) {
      throw std::runtime_error(
          "TVBN::from_bytes: Standardizer x_mean size mismatch");
    }
    for (double m : sc.theta_mean) {
      if (!std::isfinite(m)) {
        throw std::runtime_error("TVBN::from_bytes: non-finite theta_mean");
      }
    }
    for (double s : sc.theta_std) {
      if (!(s > 0.0) || !std::isfinite(s)) {
        throw std::runtime_error("TVBN::from_bytes: non-positive theta_std");
      }
    }
    for (double m : sc.x_mean) {
      if (!std::isfinite(m)) {
        throw std::runtime_error("TVBN::from_bytes: non-finite x_mean");
      }
    }
    for (double s : sc.x_std) {
      if (!(s > 0.0) || !std::isfinite(s)) {
        throw std::runtime_error("TVBN::from_bytes: non-positive x_std");
      }
    }
    return sc;
  }
};

// ---------------------------------------------------------------------------
// 2. EstimatorParams & NpePosterior (Single or Deep Ensemble)
// ---------------------------------------------------------------------------
struct EstimatorParams {
  int n_components = 5;
  int n_blocks = 5;
  std::vector<int> hidden_dims{32, 32};
  int context_units = 16;
  double alpha_limit = 7.0;
  cde::PermuteKind permute = cde::PermuteKind::Alternating;
  int n_bins = 8;
  double tail_bound = 4.0;
  int d_model = 32;
  int n_heads = 2;
  int enc_n_blocks = 2;
  int ffn_mult = 2;
  cde::AttnType attn_type = cde::AttnType::Softmax;
  int seq_len = 0;
  int token_dim = 0;
  std::vector<float> attn_bias;
  int attn_bias_heads = 0;
  int ensemble_size = 1;
};

class NpePosterior {
 public:
  NpePosterior() = default;

  const ProductPrior &prior() const { return prior_; }
  const Standardizer &standardizer() const { return scaler_; }
  const std::vector<cde::CdeModel<float>> &members() const { return members_; }
  int ensemble_size() const { return static_cast<int>(members_.size()); }
  int64_t n_train() const { return n_train_; }
  int param_dim() const { return prior_.dim(); }
  int feature_dim() const { return scaler_.feature_dim; }
  int seq_len() const { return scaler_.seq_len; }
  int token_dim() const { return scaler_.token_dim; }
  bool is_token_mode() const { return scaler_.token_mode; }
  bool is_trained() const { return !members_.empty(); }

  cde::CdeKind est_kind() const {
    if (members_.empty()) {
      throw std::runtime_error("NpePosterior: model is not trained");
    }
    return members_[0].kind();
  }

  std::vector<std::vector<double>> loss_histories() const {
    std::vector<std::vector<double>> out;
    out.reserve(members_.size());
    for (const auto &m : members_) out.push_back(m.history().loss_history);
    return out;
  }

  std::vector<std::vector<double>> val_loss_histories() const {
    std::vector<std::vector<double>> out;
    out.reserve(members_.size());
    for (const auto &m : members_) out.push_back(m.history().val_loss_history);
    return out;
  }

  template <typename T>
  void fit(const ProductPrior &prior, const T *theta_phys, const T *x,
           int64_t N, int F_in, cde::CdeKind est_kind,
           EstimatorParams est_params = EstimatorParams{},
           cde::TrainConfig train_cfg = cde::TrainConfig{}) {
    prior.validate(false);
    const int D = prior.dim();
    if (D <= 0 || N <= 0 || F_in < 0) {
      throw std::invalid_argument("NpePosterior::fit: invalid dimensions");
    }
    if (theta_phys == nullptr || (F_in > 0 && x == nullptr)) {
      throw std::invalid_argument("NpePosterior::fit: null input pointer");
    }
    if (!cde::is_valid_cde_kind(est_kind)) {
      throw std::invalid_argument("NpePosterior::fit: invalid CdeKind");
    }
    if (est_params.ensemble_size <= 0) {
      throw std::invalid_argument(
          "NpePosterior::fit: ensemble_size must be >= 1");
    }

    if (!train_cfg.hidden_dims.empty()) {
      est_params.hidden_dims = train_cfg.hidden_dims;
    }

    const bool token_mode = (est_kind == cde::CdeKind::AttnMAF);
    if (token_mode) {
      if (est_params.seq_len <= 0 || est_params.token_dim <= 0 ||
          est_params.seq_len * est_params.token_dim != F_in) {
        throw std::invalid_argument(
            "NpePosterior::fit(AttnMAF): seq_len * token_dim must equal F_in");
      }
    } else if (!est_params.attn_bias.empty() || est_params.attn_bias_heads != 0) {
      throw std::invalid_argument(
          "NpePosterior::fit: attn_bias is only supported for AttnMAF");
    }

    // Filter rows: all finite AND strictly inside prior support.
    std::vector<double> th_ok;
    std::vector<double> x_ok;
    std::vector<double> th_row(static_cast<size_t>(D));
    for (int64_t i = 0; i < N; ++i) {
      bool ok = true;
      const T *tr = theta_phys + static_cast<size_t>(i) * D;
      for (int d = 0; d < D; ++d) {
        const double v = static_cast<double>(tr[d]);
        if (!std::isfinite(v)) {
          ok = false;
          break;
        }
        th_row[static_cast<size_t>(d)] = v;
      }
      if (ok && !prior.in_support(th_row.data(), /*strict=*/true)) ok = false;
      if (ok && F_in > 0) {
        const T *xr = x + static_cast<size_t>(i) * F_in;
        for (int f = 0; f < F_in; ++f) {
          if (!std::isfinite(xr[f])) {
            ok = false;
            break;
          }
        }
      }
      if (ok) {
        th_ok.insert(th_ok.end(), th_row.begin(), th_row.end());
        if (F_in > 0) {
          const T *xr = x + static_cast<size_t>(i) * F_in;
          for (int f = 0; f < F_in; ++f) {
            x_ok.push_back(static_cast<double>(xr[f]));
          }
        }
      }
    }

    const int64_t n_ok = static_cast<int64_t>(th_ok.size()) / D;
    if (n_ok <= 0) {
      throw std::invalid_argument(
          "NpePosterior::fit: no valid finite in-support samples");
    }

    std::vector<double> u_ok(static_cast<size_t>(n_ok) * D);
    prior.to_unconstrained_batch(n_ok, th_ok.data(), u_ok.data());

    Standardizer sc;
    if (token_mode) {
      sc.fit_tokens(u_ok.data(), x_ok.data(), n_ok, D, est_params.seq_len,
                    est_params.token_dim);
    } else {
      sc.fit(u_ok.data(), x_ok.empty() ? nullptr : x_ok.data(), n_ok, D, F_in);
    }

    std::vector<float> u_std(static_cast<size_t>(n_ok) * D);
    std::vector<float> x_std(static_cast<size_t>(n_ok) * F_in);
    sc.transform_theta(u_ok.data(), n_ok, u_std.data());
    if (F_in > 0) sc.transform_x(x_ok.data(), n_ok, x_std.data());

    const int M = est_params.ensemble_size;
    std::vector<cde::CdeModel<float>> trained_members(static_cast<size_t>(M));
    for (int m = 0; m < M; ++m) {
      switch (est_kind) {
        case cde::CdeKind::MDN:
          trained_members[static_cast<size_t>(m)] =
              cde::CdeModel<float>(cde::MdnEstimator<float>(
                  D, F_in, est_params.n_components, est_params.hidden_dims));
          break;
        case cde::CdeKind::MAF:
          trained_members[static_cast<size_t>(m)] =
              cde::CdeModel<float>(cde::MafEstimator<float>(
                  D, F_in, est_params.n_blocks, est_params.hidden_dims,
                  est_params.context_units, est_params.alpha_limit,
                  est_params.permute));
          break;
        case cde::CdeKind::NSF:
          trained_members[static_cast<size_t>(m)] =
              cde::CdeModel<float>(cde::NsfEstimator<float>(
                  D, F_in, est_params.n_blocks, est_params.hidden_dims,
                  est_params.context_units, est_params.n_bins,
                  est_params.tail_bound, est_params.permute));
          break;
        case cde::CdeKind::AttnMAF:
          trained_members[static_cast<size_t>(m)] =
              cde::CdeModel<float>(cde::AttnMafEstimator<float>(
                  D, est_params.seq_len, est_params.token_dim,
                  est_params.d_model, est_params.n_heads,
                  est_params.enc_n_blocks, est_params.ffn_mult,
                  est_params.n_blocks, est_params.hidden_dims,
                  est_params.attn_type, est_params.attn_bias,
                  est_params.attn_bias_heads, est_params.alpha_limit,
                  est_params.permute));
          break;
      }
    }

    infer_detail::parallel_for_index(M, train_cfg.n_threads, [&](int64_t m) {
      cde::TrainConfig cfg_m = train_cfg;
      cfg_m.hidden_dims.clear();
      cfg_m.seed =
          tvb::philox4x32_sweep_key(train_cfg.seed, static_cast<uint64_t>(m));
      trained_members[static_cast<size_t>(m)].fit(
          u_std.data(), x_std.empty() ? nullptr : x_std.data(), n_ok, cfg_m);
    });

    prior_ = prior;
    scaler_ = std::move(sc);
    members_ = std::move(trained_members);
    n_train_ = n_ok;
  }

  void validate_override_bias(const double *override_bias,
                              int override_bias_heads) const {
    if (override_bias == nullptr) {
      if (override_bias_heads != 0) {
        throw std::invalid_argument(
            "NpePosterior: non-zero override_bias_heads with null override_bias");
      }
      return;
    }
    ensure_ready();
    if (est_kind() != cde::CdeKind::AttnMAF) {
      throw std::invalid_argument(
          "NpePosterior: attn_bias is only supported for AttnMAF");
    }
    if (members_[0].attn_type() == cde::AttnType::Linear) {
      throw std::invalid_argument(
          "NpePosterior: attn_bias requires attn_type=Softmax");
    }
    const int H = members_[0].n_heads();
    if (override_bias_heads != 1 && override_bias_heads != H) {
      throw std::invalid_argument(
          "NpePosterior: override_bias_heads must be 1 or n_heads");
    }
  }

  void sample(const double *x_obs, int64_t n_cond, int64_t n_samples,
              uint64_t seed, double *out_theta_phys,
              const double *override_bias = nullptr,
              int override_bias_heads = 0) const {
    ensure_ready();
    std::vector<float> bias_f;
    prepare_override_bias(override_bias, override_bias_heads, bias_f);
    const float *bias_ptr = bias_f.empty() ? nullptr : bias_f.data();
    if (n_cond <= 0 || n_samples <= 0) return;
    const int F = scaler_.feature_dim;
    const int D = prior_.dim();
    if ((F > 0 && x_obs == nullptr) || out_theta_phys == nullptr) {
      throw std::invalid_argument("NpePosterior::sample: null pointer");
    }

    std::vector<float> x_std(cde::serde_detail::checked_mul(
        static_cast<size_t>(n_cond), static_cast<size_t>(F),
        "NpePosterior::sample: x_std"));
    if (F > 0) scaler_.transform_x(x_obs, n_cond, x_std.data());

    const int M = static_cast<int>(members_.size());
    const size_t total_sz = cde::serde_detail::checked_mul(
        static_cast<size_t>(n_cond), static_cast<size_t>(n_samples),
        "NpePosterior::sample: total");
    const size_t total_d_sz = cde::serde_detail::checked_mul(
        total_sz, static_cast<size_t>(D), "NpePosterior::sample: total_d");
    std::vector<float> u_std(total_d_sz);

    if (M == 1) {
      members_[0].sample(x_std.empty() ? nullptr : x_std.data(), n_cond,
                         n_samples, seed, u_std.data(), bias_ptr,
                         override_bias_heads);
    } else {
      const int64_t base_cnt = n_samples / M;
      const int64_t rem = n_samples % M;
      std::vector<int> member_order(static_cast<size_t>(M));
      std::iota(member_order.begin(), member_order.end(), 0);
      if (rem != 0) {
        cde::PhiloxRng ord_rng(seed, 997ull);
        ord_rng.shuffle(member_order);
      }
      int64_t s_off = 0;
      std::vector<float> tmp;
      for (int idx = 0; idx < M; ++idx) {
        const int m = member_order[static_cast<size_t>(idx)];
        const int64_t cnt = base_cnt + (idx < rem ? 1 : 0);
        if (cnt <= 0) continue;
        tmp.resize(cde::serde_detail::checked_mul(
            cde::serde_detail::checked_mul(static_cast<size_t>(n_cond),
                                           static_cast<size_t>(cnt),
                                           "NpePosterior::sample: tmp_rows"),
            static_cast<size_t>(D), "NpePosterior::sample: tmp"));
        const uint64_t m_seed = tvb::philox4x32_sweep_key(
            seed, static_cast<uint64_t>(m) + 1000ull);
        members_[static_cast<size_t>(m)].sample(
            x_std.empty() ? nullptr : x_std.data(), n_cond, cnt, m_seed,
            tmp.data(), bias_ptr, override_bias_heads);
        for (int64_t n = 0; n < n_cond; ++n) {
          const float *src = tmp.data() + static_cast<size_t>(n) * cnt * D;
          float *dst = u_std.data() +
                       (static_cast<size_t>(n) * n_samples + s_off) * D;
          std::copy(src, src + static_cast<size_t>(cnt) * D, dst);
        }
        s_off += cnt;
      }

      // Shuffle along sample axis per condition so prefix slices stay unbiased.
      std::vector<int64_t> perm(static_cast<size_t>(n_samples));
      std::vector<float> row_buf(cde::serde_detail::checked_mul(
          static_cast<size_t>(n_samples), static_cast<size_t>(D),
          "NpePosterior::sample: row_buf"));
      for (int64_t n = 0; n < n_cond; ++n) {
        std::iota(perm.begin(), perm.end(), 0);
        cde::PhiloxRng rng(seed, 500ull + static_cast<uint64_t>(n));
        rng.shuffle(perm);
        float *cond_dst = u_std.data() + static_cast<size_t>(n) * n_samples * D;
        std::copy(cond_dst, cond_dst + static_cast<size_t>(n_samples) * D,
                  row_buf.begin());
        for (int64_t s = 0; s < n_samples; ++s) {
          const float *src =
              row_buf.data() + static_cast<size_t>(perm[static_cast<size_t>(s)]) * D;
          std::copy(src, src + D, cond_dst + static_cast<size_t>(s) * D);
        }
      }
    }

    const int64_t total = n_cond * n_samples;
    std::vector<double> u_unstd(total_d_sz);
    scaler_.inverse_theta(u_std.data(), total, u_unstd.data());
    prior_.from_unconstrained_batch(total, u_unstd.data(), out_theta_phys);
  }

  void log_prob(const double *theta_phys, const double *x_obs, int64_t n_eval,
                bool x_is_single, double *out_lp,
                const double *override_bias = nullptr,
                int override_bias_heads = 0) const {
    ensure_ready();
    std::vector<float> bias_f;
    prepare_override_bias(override_bias, override_bias_heads, bias_f);
    const float *bias_ptr = bias_f.empty() ? nullptr : bias_f.data();
    if (n_eval <= 0) return;
    const int D = prior_.dim();
    const int F = scaler_.feature_dim;
    if (theta_phys == nullptr || (F > 0 && x_obs == nullptr) || out_lp == nullptr) {
      throw std::invalid_argument("NpePosterior::log_prob: null pointer");
    }

    std::vector<int64_t> ok_idx;
    ok_idx.reserve(static_cast<size_t>(n_eval));
    std::vector<double> th_ok;
    std::vector<double> x_ok;

    for (int64_t i = 0; i < n_eval; ++i) {
      out_lp[i] = -std::numeric_limits<double>::infinity();
      const double *tr = theta_phys + static_cast<size_t>(i) * D;
      bool ok = prior_.in_support(tr, /*strict=*/true);
      const double *xr =
          (F > 0) ? (x_is_single ? x_obs : (x_obs + static_cast<size_t>(i) * F))
                  : nullptr;
      if (ok && F > 0) {
        for (int f = 0; f < F; ++f) {
          if (!std::isfinite(xr[f])) {
            ok = false;
            break;
          }
        }
      }
      if (ok) {
        ok_idx.push_back(i);
        th_ok.insert(th_ok.end(), tr, tr + D);
        if (F > 0) x_ok.insert(x_ok.end(), xr, xr + F);
      }
    }

    if (ok_idx.empty()) return;
    const int64_t n_ok = static_cast<int64_t>(ok_idx.size());

    std::vector<double> u_ok(static_cast<size_t>(n_ok) * D);
    prior_.to_unconstrained_batch(n_ok, th_ok.data(), u_ok.data());
    std::vector<float> u_std(static_cast<size_t>(n_ok) * D);
    std::vector<float> x_std(static_cast<size_t>(n_ok) * F);
    scaler_.transform_theta(u_ok.data(), n_ok, u_std.data());
    if (F > 0) scaler_.transform_x(x_ok.data(), n_ok, x_std.data());

    const int M = static_cast<int>(members_.size());
    std::vector<std::vector<float>> lp_m(static_cast<size_t>(M),
                                         std::vector<float>(static_cast<size_t>(n_ok)));
    for (int m = 0; m < M; ++m) {
      members_[static_cast<size_t>(m)].log_prob(
          u_std.data(), x_std.empty() ? nullptr : x_std.data(), n_ok,
          lp_m[static_cast<size_t>(m)].data(), bias_ptr, override_bias_heads);
    }

    const double log_M = std::log(static_cast<double>(M));
    const double std_log_jac = scaler_.log_abs_det_jacobian_theta();
    std::vector<double> row_m(static_cast<size_t>(M));
    for (int64_t k = 0; k < n_ok; ++k) {
      for (int m = 0; m < M; ++m) {
        row_m[static_cast<size_t>(m)] =
            static_cast<double>(lp_m[static_cast<size_t>(m)][static_cast<size_t>(k)]);
      }
      const double mix_lp =
          cde::linalg::logsumexp(row_m.data(), M) - log_M;
      const double *tr = th_ok.data() + static_cast<size_t>(k) * D;
      double prior_jac = 0.0;
      for (int d = 0; d < D; ++d) {
        prior_jac += prior_.dims[static_cast<size_t>(d)].log_abs_det_jacobian(tr[d]);
      }
      out_lp[ok_idx[static_cast<size_t>(k)]] = mix_lp + std_log_jac + prior_jac;
    }
  }

  void grad_log_prob(const double *theta_phys, const double *x_obs,
                     int64_t n_eval, bool x_is_single, double *out_grad_theta,
                     double *out_lp_opt = nullptr,
                     const double *override_bias = nullptr,
                     int override_bias_heads = 0) const {
    ensure_ready();
    std::vector<float> bias_f;
    prepare_override_bias(override_bias, override_bias_heads, bias_f);
    const float *bias_ptr = bias_f.empty() ? nullptr : bias_f.data();
    if (n_eval <= 0) return;
    const int D = prior_.dim();
    const int F = scaler_.feature_dim;
    if (theta_phys == nullptr || (F > 0 && x_obs == nullptr) ||
        out_grad_theta == nullptr) {
      throw std::invalid_argument("NpePosterior::grad_log_prob: null pointer");
    }

    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    std::fill(out_grad_theta, out_grad_theta + static_cast<size_t>(n_eval) * D,
              nan_v);
    if (out_lp_opt != nullptr) {
      std::fill(out_lp_opt, out_lp_opt + n_eval,
                -std::numeric_limits<double>::infinity());
    }

    std::vector<int64_t> ok_idx;
    ok_idx.reserve(static_cast<size_t>(n_eval));
    std::vector<double> th_ok;
    std::vector<double> x_ok;

    for (int64_t i = 0; i < n_eval; ++i) {
      const double *tr = theta_phys + static_cast<size_t>(i) * D;
      bool ok = prior_.in_support(tr, /*strict=*/true);
      const double *xr =
          (F > 0) ? (x_is_single ? x_obs : (x_obs + static_cast<size_t>(i) * F))
                  : nullptr;
      if (ok && F > 0) {
        for (int f = 0; f < F; ++f) {
          if (!std::isfinite(xr[f])) {
            ok = false;
            break;
          }
        }
      }
      if (ok) {
        ok_idx.push_back(i);
        th_ok.insert(th_ok.end(), tr, tr + D);
        if (F > 0) x_ok.insert(x_ok.end(), xr, xr + F);
      }
    }

    if (ok_idx.empty()) return;
    const int64_t n_ok = static_cast<int64_t>(ok_idx.size());

    std::vector<double> u_ok(static_cast<size_t>(n_ok) * D);
    prior_.to_unconstrained_batch(n_ok, th_ok.data(), u_ok.data());
    std::vector<float> u_std(static_cast<size_t>(n_ok) * D);
    std::vector<float> x_std(static_cast<size_t>(n_ok) * F);
    scaler_.transform_theta(u_ok.data(), n_ok, u_std.data());
    if (F > 0) scaler_.transform_x(x_ok.data(), n_ok, x_std.data());

    const int M = static_cast<int>(members_.size());
    std::vector<std::vector<float>> lp_m(static_cast<size_t>(M),
                                         std::vector<float>(static_cast<size_t>(n_ok)));
    std::vector<std::vector<float>> g_m(static_cast<size_t>(M),
                                        std::vector<float>(static_cast<size_t>(n_ok) * D));
    for (int m = 0; m < M; ++m) {
      members_[static_cast<size_t>(m)].log_prob_and_grad_theta(
          u_std.data(), x_std.empty() ? nullptr : x_std.data(), n_ok,
          lp_m[static_cast<size_t>(m)].data(),
          g_m[static_cast<size_t>(m)].data(), bias_ptr, override_bias_heads);
    }

    const double log_M = std::log(static_cast<double>(M));
    const double std_log_jac = scaler_.log_abs_det_jacobian_theta();
    std::vector<double> row_m(static_cast<size_t>(M));
    std::vector<double> w_m(static_cast<size_t>(M));

    for (int64_t k = 0; k < n_ok; ++k) {
      for (int m = 0; m < M; ++m) {
        row_m[static_cast<size_t>(m)] =
            static_cast<double>(lp_m[static_cast<size_t>(m)][static_cast<size_t>(k)]);
      }
      const double lse = cde::linalg::logsumexp(row_m.data(), M);
      if (lse == -std::numeric_limits<double>::infinity()) {
        const double uniform_w = 1.0 / static_cast<double>(M);
        for (int m = 0; m < M; ++m) {
          w_m[static_cast<size_t>(m)] = uniform_w;
        }
      } else {
        for (int m = 0; m < M; ++m) {
          w_m[static_cast<size_t>(m)] =
              std::exp(row_m[static_cast<size_t>(m)] - lse);
        }
      }

      const double *tr = th_ok.data() + static_cast<size_t>(k) * D;
      double *gdst =
          out_grad_theta + static_cast<size_t>(ok_idx[static_cast<size_t>(k)]) * D;
      double prior_jac = 0.0;
      for (int d = 0; d < D; ++d) {
        double g_ustd = 0.0;
        for (int m = 0; m < M; ++m) {
          g_ustd += w_m[static_cast<size_t>(m)] *
                    static_cast<double>(
                        g_m[static_cast<size_t>(m)][static_cast<size_t>(k) * D + d]);
        }
        const auto &pdim = prior_.dims[static_cast<size_t>(d)];
        const double inv_sd = 1.0 / scaler_.theta_std[static_cast<size_t>(d)];
        gdst[d] = g_ustd * inv_sd * pdim.du_dtheta(tr[d]) +
                  pdim.d_log_abs_det_jacobian_dtheta(tr[d]);
        prior_jac += pdim.log_abs_det_jacobian(tr[d]);
      }
      if (out_lp_opt != nullptr) {
        out_lp_opt[ok_idx[static_cast<size_t>(k)]] =
            (lse - log_M) + std_log_jac + prior_jac;
      }
    }
  }

  void log_prob_and_score(const double *theta_phys, const double *x_obs,
                          int64_t n_eval, bool x_is_single, double *out_lp,
                          double *out_grad_theta,
                          const double *override_bias = nullptr,
                          int override_bias_heads = 0) const {
    grad_log_prob(theta_phys, x_obs, n_eval, x_is_single, out_grad_theta,
                  out_lp, override_bias, override_bias_heads);
  }

  // Computes H = (1/S) sum_s grad log q(theta_s | x_obs) grad^T + Jacobi eigen
  // sorted descending.
  void active_subspace_matrix(const double *x_obs, const double *theta_samples,
                              int64_t n_samples, std::vector<double> &out_H,
                              std::vector<double> &out_evals_desc,
                              std::vector<double> &out_evecs_col_desc,
                              const double *override_bias = nullptr,
                              int override_bias_heads = 0) const {
    ensure_ready();
    validate_override_bias(override_bias, override_bias_heads);
    if (n_samples <= 0) {
      throw std::invalid_argument(
          "NpePosterior::active_subspace_matrix: n_samples must be > 0");
    }
    const int D = prior_.dim();
    std::vector<double> grads(static_cast<size_t>(n_samples) * D);
    grad_log_prob(theta_samples, x_obs, n_samples, /*x_is_single=*/true,
                  grads.data(), nullptr, override_bias, override_bias_heads);

    out_H.assign(static_cast<size_t>(D) * D, 0.0);
    int64_t n_ok = 0;
    for (int64_t s = 0; s < n_samples; ++s) {
      const double *g = grads.data() + static_cast<size_t>(s) * D;
      bool ok = true;
      for (int d = 0; d < D; ++d) {
        if (!std::isfinite(g[d])) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      ++n_ok;
      for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
          out_H[static_cast<size_t>(i) * D + j] += g[i] * g[j];
        }
      }
    }
    if (n_ok == 0) {
      throw std::runtime_error(
          "NpePosterior::active_subspace_matrix: no finite gradient rows");
    }
    const double inv_s = 1.0 / static_cast<double>(n_ok);
    for (double &v : out_H) v *= inv_s;

    out_evals_desc.resize(static_cast<size_t>(D));
    out_evecs_col_desc.resize(static_cast<size_t>(D) * D);
    cde::linalg::symmetric_jacobi_eigen_desc(
        D, out_H.data(), out_evals_desc.data(), out_evecs_col_desc.data());
  }

  std::vector<uint8_t> to_bytes() const {
    ensure_ready();
    using namespace cde::serde_detail;
    std::vector<uint8_t> out;
    infer_detail::append_tvbn_magic(out);
    append_u32(out, 1u);
    prior_.serialize_into(out);
    scaler_.serialize_into(out);
    append_u32(out, static_cast<uint32_t>(members_.size()));
    append_i64(out, n_train_);
    for (const auto &m : members_) {
      const auto mb = m.to_bytes();
      append_u64(out, static_cast<uint64_t>(mb.size()));
      out.insert(out.end(), mb.begin(), mb.end());
    }
    return out;
  }

  static NpePosterior from_bytes(const uint8_t *data, size_t len) {
    using namespace cde::serde_detail;
    if (data == nullptr) {
      throw std::invalid_argument("TVBN::from_bytes: null buffer");
    }
    size_t off = 0u;
    require_bytes(len, off, 4u, "magic");
    if (data[0] != 'T' || data[1] != 'V' || data[2] != 'B' || data[3] != 'N') {
      throw std::runtime_error("TVBN::from_bytes: invalid magic");
    }
    off += 4u;
    const uint32_t ver = read_u32(data, len, off, "version");
    if (ver != 1u) {
      throw std::runtime_error("TVBN::from_bytes: unsupported version");
    }

    ProductPrior pr = ProductPrior::deserialize_from(data, len, off);
    Standardizer sc = Standardizer::deserialize_from(data, len, off);
    if (pr.dim() != sc.param_dim) {
      throw std::runtime_error(
          "TVBN::from_bytes: prior/standardizer param_dim mismatch");
    }

    const uint32_t ens_sz = read_u32(data, len, off, "ensemble_size");
    if (ens_sz == 0u || ens_sz > static_cast<uint32_t>(cde::kMaxCdeDim) ||
        static_cast<size_t>(ens_sz) > (len - off) / 8u) {
      throw std::runtime_error("TVBN::from_bytes: invalid ensemble_size");
    }
    const int64_t n_tr = read_i64(data, len, off, "n_train");
    if (n_tr <= 0) {
      throw std::runtime_error("TVBN::from_bytes: n_train must be > 0");
    }

    NpePosterior post;
    post.prior_ = std::move(pr);
    post.scaler_ = std::move(sc);
    post.n_train_ = n_tr;
    post.members_.resize(ens_sz);
    for (uint32_t m = 0; m < ens_sz; ++m) {
      const uint64_t clen = read_u64(data, len, off, "member_len");
      if (clen > len - off) {
        throw std::runtime_error(
            "TVBN::from_bytes: member chunk exceeds buffer");
      }
      post.members_[m] =
          cde::CdeModel<float>::from_bytes(data + off, static_cast<size_t>(clen));
      off += static_cast<size_t>(clen);
      if (post.members_[m].param_dim() != post.prior_.dim() ||
          post.members_[m].feature_dim() != post.scaler_.feature_dim ||
          !post.members_[m].is_trained() ||
          post.members_[m].kind() != post.members_[0].kind()) {
        throw std::runtime_error(
            "TVBN::from_bytes: member dimension/state/kind mismatch");
      }
      if (post.scaler_.token_mode) {
        if (post.members_[m].kind() != cde::CdeKind::AttnMAF ||
            post.members_[m].seq_len() != post.scaler_.seq_len ||
            post.members_[m].token_dim() != post.scaler_.token_dim) {
          throw std::runtime_error(
              "TVBN::from_bytes: token_mode requires matching AttnMAF member");
        }
      } else if (post.members_[m].kind() == cde::CdeKind::AttnMAF) {
        throw std::runtime_error(
            "TVBN::from_bytes: non-token_mode cannot contain AttnMAF member");
      }
    }
    if (off != len) {
      throw std::runtime_error("TVBN::from_bytes: unexpected trailing bytes");
    }
    return post;
  }

 private:
  ProductPrior prior_;
  Standardizer scaler_;
  std::vector<cde::CdeModel<float>> members_;
  int64_t n_train_ = 0;

  void ensure_ready() const {
    if (members_.empty()) {
      throw std::runtime_error("NpePosterior: model is not trained");
    }
  }

  void prepare_override_bias(const double *override_bias,
                             int override_bias_heads,
                             std::vector<float> &out_bias_f) const {
    validate_override_bias(override_bias, override_bias_heads);
    if (override_bias == nullptr) {
      out_bias_f.clear();
      return;
    }
    const size_t n_bias = cde::serde_detail::checked_mul(
        static_cast<size_t>(override_bias_heads),
        cde::serde_detail::checked_mul(static_cast<size_t>(seq_len()),
                                       static_cast<size_t>(seq_len()),
                                       "NpePosterior: T*T"),
        "NpePosterior: attn_bias");
    out_bias_f.resize(n_bias);
    for (size_t i = 0; i < n_bias; ++i) {
      out_bias_f[i] = static_cast<float>(override_bias[i]);
    }
  }
};

// ---------------------------------------------------------------------------
// 3. Parallel Calibration Diagnostics & ArviZ-compatible MCMC Metrics
// ---------------------------------------------------------------------------

// Returns [n_cal, D] row-major rank matrix.
inline std::vector<int64_t> sbc_ranks_parallel(
    const NpePosterior &posterior, const double *theta_true,
    const double *x_obs, int64_t n_cal, int64_t n_posterior_samples,
    uint64_t seed, int n_threads = 0, const double *override_bias = nullptr,
    int override_bias_heads = 0) {
  if (!posterior.is_trained()) {
    throw std::runtime_error("sbc_ranks_parallel: posterior not trained");
  }
  posterior.validate_override_bias(override_bias, override_bias_heads);
  if (n_cal <= 0 || n_posterior_samples <= 0) {
    throw std::invalid_argument(
        "sbc_ranks_parallel: n_cal and n_posterior_samples must be > 0");
  }
  const int D = posterior.param_dim();
  const int F = posterior.feature_dim();
  if (theta_true == nullptr || (F > 0 && x_obs == nullptr)) {
    throw std::invalid_argument("sbc_ranks_parallel: null pointer");
  }

  std::vector<int64_t> ranks(static_cast<size_t>(n_cal) * D, 0);
  infer_detail::parallel_for_index(n_cal, n_threads, [&](int64_t i) {
    std::vector<double> draws(static_cast<size_t>(n_posterior_samples) * D);
    const double *xi = (F > 0) ? (x_obs + static_cast<size_t>(i) * F) : nullptr;
    const uint64_t row_seed =
        tvb::philox4x32_sweep_key(seed, static_cast<uint64_t>(i) + 1ull);
    posterior.sample(xi, 1, n_posterior_samples, row_seed, draws.data(),
                     override_bias, override_bias_heads);
    const double *th_i = theta_true + static_cast<size_t>(i) * D;
    int64_t *r_i = ranks.data() + static_cast<size_t>(i) * D;
    for (int64_t s = 0; s < n_posterior_samples; ++s) {
      const double *ds = draws.data() + static_cast<size_t>(s) * D;
      for (int d = 0; d < D; ++d) {
        if (ds[d] < th_i[d]) ++r_i[d];
      }
    }
  });
  return ranks;
}

// Central coverage from SBC ranks: returns [n_levels, D] row-major.
inline std::vector<double> central_coverage_from_ranks(
    const int64_t *ranks, int64_t n_cal, int dim, int64_t n_posterior_samples,
    const double *levels, int n_levels) {
  if (n_cal <= 0 || dim <= 0 || n_posterior_samples <= 0 || n_levels <= 0 ||
      ranks == nullptr || levels == nullptr) {
    throw std::invalid_argument("central_coverage_from_ranks: invalid inputs");
  }
  std::vector<double> out(cde::serde_detail::checked_mul(
      static_cast<size_t>(n_levels), static_cast<size_t>(dim),
      "central_coverage_from_ranks: out"), 0.0);
  const double denom = static_cast<double>(n_posterior_samples) + 1.0;
  for (int l = 0; l < n_levels; ++l) {
    const double half_lvl = 0.5 * levels[l];
    for (int d = 0; d < dim; ++d) {
      int64_t cnt = 0;
      for (int64_t i = 0; i < n_cal; ++i) {
        const double q =
            (static_cast<double>(ranks[static_cast<size_t>(i) * dim + d]) +
             0.5) /
            denom;
        if (std::fabs(q - 0.5) <= half_lvl) ++cnt;
      }
      out[static_cast<size_t>(l) * dim + d] =
          static_cast<double>(cnt) / static_cast<double>(n_cal);
    }
  }
  return out;
}

// Central coverage directly from posterior samples [n_cal, n_samples, dim]:
// returns [n_levels, dim] row-major.
inline std::vector<double> central_coverage(const double *samples,
                                            const double *theta_true,
                                            int64_t n_cal, int64_t n_samples,
                                            int dim, const double *levels,
                                            int n_levels) {
  if (n_cal <= 0 || n_samples <= 0 || dim <= 0 || n_levels <= 0 ||
      samples == nullptr || theta_true == nullptr || levels == nullptr) {
    throw std::invalid_argument("central_coverage: invalid inputs");
  }
  std::vector<int64_t> ranks(cde::serde_detail::checked_mul(
      static_cast<size_t>(n_cal), static_cast<size_t>(dim),
      "central_coverage: ranks"), 0);
  for (int64_t i = 0; i < n_cal; ++i) {
    const double *th_i = theta_true + static_cast<size_t>(i) * dim;
    int64_t *r_i = ranks.data() + static_cast<size_t>(i) * dim;
    for (int64_t s = 0; s < n_samples; ++s) {
      const double *ds =
          samples + (static_cast<size_t>(i) * n_samples + s) * dim;
      for (int d = 0; d < dim; ++d) {
        if (ds[d] < th_i[d]) ++r_i[d];
      }
    }
  }
  return central_coverage_from_ranks(ranks.data(), n_cal, dim, n_samples,
                                     levels, n_levels);
}

// Joint HPD expected coverage in parallel: returns [n_levels].
inline std::vector<double> hpd_coverage_parallel(
    const NpePosterior &posterior, const double *theta_true,
    const double *x_obs, int64_t n_cal, const double *levels, int n_levels,
    int64_t n_samples, uint64_t seed, int n_threads = 0,
    const double *override_bias = nullptr, int override_bias_heads = 0) {
  if (!posterior.is_trained()) {
    throw std::runtime_error("hpd_coverage_parallel: posterior not trained");
  }
  posterior.validate_override_bias(override_bias, override_bias_heads);
  if (n_cal <= 0 || n_samples <= 0 || n_levels <= 0) {
    throw std::invalid_argument("hpd_coverage_parallel: invalid sizes");
  }
  const int D = posterior.param_dim();
  const int F = posterior.feature_dim();
  if (theta_true == nullptr || (F > 0 && x_obs == nullptr) || levels == nullptr) {
    throw std::invalid_argument("hpd_coverage_parallel: null pointer");
  }

  auto eval_hpd_row = [](std::vector<double> &lp_draws, double lp_true,
                         const double *lvls, int n_lvls, uint8_t *out_inside) {
    bool has_nan = false;
    for (double v : lp_draws) {
      if (std::isnan(v)) {
        has_nan = true;
        break;
      }
    }
    if (has_nan || lp_draws.empty() || std::isnan(lp_true)) {
      for (int l = 0; l < n_lvls; ++l) out_inside[l] = 0u;
      return;
    }
    std::sort(lp_draws.begin(), lp_draws.end());
    const size_t n = lp_draws.size();
    for (int l = 0; l < n_lvls; ++l) {
      const double q = 1.0 - lvls[l];
      double thresh = lp_draws[0];
      if (n > 1u) {
        const double pos = q * static_cast<double>(n - 1u);
        const size_t lo = static_cast<size_t>(std::floor(pos));
        const size_t hi = (lo + 1u < n) ? (lo + 1u) : (n - 1u);
        const double frac = pos - static_cast<double>(lo);
        thresh = lp_draws[lo] + frac * (lp_draws[hi] - lp_draws[lo]);
      }
      out_inside[l] = (lp_true >= thresh) ? 1u : 0u;
    }
  };

  std::vector<uint8_t> inside(
      static_cast<size_t>(n_cal) * static_cast<size_t>(n_levels), 0u);
  infer_detail::parallel_for_index(n_cal, n_threads, [&](int64_t i) {
    const double *xi = (F > 0) ? (x_obs + static_cast<size_t>(i) * F) : nullptr;
    const double *th_i = theta_true + static_cast<size_t>(i) * D;
    std::vector<double> draws(static_cast<size_t>(n_samples) * D);
    const uint64_t row_seed =
        tvb::philox4x32_sweep_key(seed, static_cast<uint64_t>(i) + 100001ull);
    posterior.sample(xi, 1, n_samples, row_seed, draws.data(),
                     override_bias, override_bias_heads);

    std::vector<double> lp_draws(static_cast<size_t>(n_samples));
    posterior.log_prob(draws.data(), xi, n_samples, true, lp_draws.data(),
                       override_bias, override_bias_heads);
    double lp_true = 0.0;
    posterior.log_prob(th_i, xi, 1, true, &lp_true,
                       override_bias, override_bias_heads);

    eval_hpd_row(lp_draws, lp_true, levels, n_levels,
                 inside.data() + static_cast<size_t>(i) * static_cast<size_t>(n_levels));
  });

  std::vector<double> cov(static_cast<size_t>(n_levels), 0.0);
  for (int l = 0; l < n_levels; ++l) {
    int64_t cnt = 0;
    for (int64_t i = 0; i < n_cal; ++i) {
      if (inside[static_cast<size_t>(i) * static_cast<size_t>(n_levels) +
                 static_cast<size_t>(l)] != 0u) {
        ++cnt;
      }
    }
    cov[static_cast<size_t>(l)] =
        static_cast<double>(cnt) / static_cast<double>(n_cal);
  }
  return cov;
}

struct CalibrationCoreResult {
  std::vector<int64_t> sbc_ranks;        // [n_cal * D]
  std::vector<double> central_coverage;  // [n_levels * D]
  std::vector<double> hpd_coverage;      // [n_levels]
  std::vector<double> shrinkage;         // [n_cal * D]
  std::vector<double> zscore;            // [n_cal * D]
};

inline CalibrationCoreResult evaluate_calibration_core(
    const NpePosterior &posterior, const double *theta_true,
    const double *x_obs, int64_t n_cal, const double *levels, int n_levels,
    int64_t n_samples, const double *prior_std, uint64_t seed,
    int n_threads = 0, const double *override_bias = nullptr,
    int override_bias_heads = 0) {
  if (!posterior.is_trained()) {
    throw std::runtime_error("evaluate_calibration_core: posterior not trained");
  }
  posterior.validate_override_bias(override_bias, override_bias_heads);
  if (n_cal <= 0 || n_samples <= 0 || n_levels <= 0) {
    throw std::invalid_argument(
        "evaluate_calibration_core: n_cal, n_samples, and n_levels must be > 0");
  }
  const int D = posterior.param_dim();
  const int F = posterior.feature_dim();
  if (D <= 0) {
    throw std::invalid_argument(
        "evaluate_calibration_core: param_dim must be > 0");
  }
  if (theta_true == nullptr || (F > 0 && x_obs == nullptr) ||
      levels == nullptr || prior_std == nullptr) {
    throw std::invalid_argument("evaluate_calibration_core: null pointer");
  }
  for (int l = 0; l < n_levels; ++l) {
    if (!(std::isfinite(levels[l]) && levels[l] > 0.0 && levels[l] < 1.0)) {
      throw std::invalid_argument(
          "evaluate_calibration_core: levels must be finite and in (0, 1)");
    }
  }
  for (int d = 0; d < D; ++d) {
    if (!(std::isfinite(prior_std[d]) && prior_std[d] >= 0.0)) {
      throw std::invalid_argument(
          "evaluate_calibration_core: prior_std must be finite and >= 0");
    }
  }

  const size_t cal_d = cde::serde_detail::checked_mul(
      static_cast<size_t>(n_cal), static_cast<size_t>(D),
      "evaluate_calibration_core: n_cal * D");
  const size_t draw_d = cde::serde_detail::checked_mul(
      static_cast<size_t>(n_samples), static_cast<size_t>(D),
      "evaluate_calibration_core: n_samples * D");

  CalibrationCoreResult res;
  res.sbc_ranks.assign(cal_d, 0);
  res.shrinkage.resize(cal_d);
  res.zscore.resize(cal_d);
  std::vector<uint8_t> inside(
      static_cast<size_t>(n_cal) * static_cast<size_t>(n_levels), 0u);

  const double inv_s = 1.0 / static_cast<double>(n_samples);
  infer_detail::parallel_for_index(n_cal, n_threads, [&](int64_t i) {
    const double *xi = (F > 0) ? (x_obs + static_cast<size_t>(i) * F) : nullptr;
    const double *th_i = theta_true + static_cast<size_t>(i) * D;
    std::vector<double> draws(draw_d);
    const uint64_t row_seed =
        tvb::philox4x32_sweep_key(seed, static_cast<uint64_t>(i) + 1ull);
    posterior.sample(xi, 1, n_samples, row_seed, draws.data(),
                     override_bias, override_bias_heads);

    int64_t *r_i = res.sbc_ranks.data() + static_cast<size_t>(i) * D;
    for (int64_t s = 0; s < n_samples; ++s) {
      const double *ds = draws.data() + static_cast<size_t>(s) * D;
      for (int d = 0; d < D; ++d) {
        if (ds[d] < th_i[d]) ++r_i[d];
      }
    }

    for (int d = 0; d < D; ++d) {
      double sum = 0.0;
      for (int64_t s = 0; s < n_samples; ++s) {
        sum += draws[static_cast<size_t>(s) * D + d];
      }
      const double mean = sum * inv_s;
      double var_acc = 0.0;
      for (int64_t s = 0; s < n_samples; ++s) {
        const double dv = draws[static_cast<size_t>(s) * D + d] - mean;
        var_acc += dv * dv;
      }
      const double var_post = var_acc * inv_s;
      const double std_post = std::max(1e-12, std::sqrt(var_post));
      const double pstd = (prior_std[d] > 0.0) ? prior_std[d] : 1.0;
      const size_t out_idx = static_cast<size_t>(i) * D + d;
      res.shrinkage[out_idx] = 1.0 - var_post / (pstd * pstd);
      res.zscore[out_idx] = (mean - th_i[d]) / std_post;
    }

    std::vector<double> lp_draws(static_cast<size_t>(n_samples));
    posterior.log_prob(draws.data(), xi, n_samples, true, lp_draws.data(),
                       override_bias, override_bias_heads);
    double lp_true = 0.0;
    posterior.log_prob(th_i, xi, 1, true, &lp_true,
                       override_bias, override_bias_heads);
    uint8_t *row_in =
        inside.data() + static_cast<size_t>(i) * static_cast<size_t>(n_levels);
    bool has_nan = std::isnan(lp_true) || lp_draws.empty();
    if (!has_nan) {
      for (double v : lp_draws) {
        if (std::isnan(v)) {
          has_nan = true;
          break;
        }
      }
    }
    if (!has_nan) {
      std::sort(lp_draws.begin(), lp_draws.end());
      const size_t n = lp_draws.size();
      for (int l = 0; l < n_levels; ++l) {
        const double q = 1.0 - levels[l];
        double thresh = lp_draws[0];
        if (n > 1u) {
          const double pos = q * static_cast<double>(n - 1u);
          const size_t lo = static_cast<size_t>(std::floor(pos));
          const size_t hi = (lo + 1u < n) ? (lo + 1u) : (n - 1u);
          const double frac = pos - static_cast<double>(lo);
          thresh = lp_draws[lo] + frac * (lp_draws[hi] - lp_draws[lo]);
        }
        row_in[l] = (lp_true >= thresh) ? 1u : 0u;
      }
    }
  });

  res.central_coverage = central_coverage_from_ranks(
      res.sbc_ranks.data(), n_cal, D, n_samples, levels, n_levels);
  res.hpd_coverage.assign(static_cast<size_t>(n_levels), 0.0);
  for (int l = 0; l < n_levels; ++l) {
    int64_t cnt = 0;
    for (int64_t i = 0; i < n_cal; ++i) {
      if (inside[static_cast<size_t>(i) * static_cast<size_t>(n_levels) +
                 static_cast<size_t>(l)] != 0u) {
        ++cnt;
      }
    }
    res.hpd_coverage[static_cast<size_t>(l)] =
        static_cast<double>(cnt) / static_cast<double>(n_cal);
  }
  return res;
}

// Posterior shrinkage = 1 - var_post / prior_std^2 and z-score = (mean - true) / std_post
// samples: [n_cal, n_samples, dim], theta_true: [n_cal, dim], prior_std: [dim].
inline void shrinkage_zscore(const double *samples, const double *theta_true,
                             const double *prior_std, int64_t n_cal,
                             int64_t n_samples, int dim,
                             std::vector<double> &out_shrinkage,
                             std::vector<double> &out_zscore) {
  if (n_cal <= 0 || n_samples <= 0 || dim <= 0 || samples == nullptr ||
      theta_true == nullptr || prior_std == nullptr) {
    throw std::invalid_argument("shrinkage_zscore: invalid inputs");
  }
  for (int d = 0; d < dim; ++d) {
    if (!(std::isfinite(prior_std[d]) && prior_std[d] >= 0.0)) {
      throw std::invalid_argument(
          "shrinkage_zscore: prior_std must be finite and >= 0");
    }
  }
  const size_t n_out = cde::serde_detail::checked_mul(
      static_cast<size_t>(n_cal), static_cast<size_t>(dim),
      "shrinkage_zscore: out");
  out_shrinkage.resize(n_out);
  out_zscore.resize(n_out);
  const double inv_s = 1.0 / static_cast<double>(n_samples);

  for (int64_t i = 0; i < n_cal; ++i) {
    for (int d = 0; d < dim; ++d) {
      double sum = 0.0;
      for (int64_t s = 0; s < n_samples; ++s) {
        sum += samples[(static_cast<size_t>(i) * n_samples + s) * dim + d];
      }
      const double mean = sum * inv_s;
      double var_acc = 0.0;
      for (int64_t s = 0; s < n_samples; ++s) {
        const double dv =
            samples[(static_cast<size_t>(i) * n_samples + s) * dim + d] - mean;
        var_acc += dv * dv;
      }
      const double var_post = var_acc * inv_s;
      const double std_post = std::max(1e-12, std::sqrt(var_post));
      const double pstd = (prior_std[d] > 0.0) ? prior_std[d] : 1.0;
      const size_t out_idx = static_cast<size_t>(i) * dim + d;
      out_shrinkage[out_idx] = 1.0 - var_post / (pstd * pstd);
      out_zscore[out_idx] =
          (mean - theta_true[static_cast<size_t>(i) * dim + d]) / std_post;
    }
  }
}

namespace mcmc_detail {

inline std::vector<double> split_chains(const double *x, int m, int n,
                                        int &m_out, int &n_out) {
  const int half = n / 2;
  m_out = 2 * m;
  n_out = half;
  std::vector<double> out(static_cast<size_t>(m_out) * n_out);
  for (int c = 0; c < m; ++c) {
    const double *row = x + static_cast<size_t>(c) * n;
    std::copy(row, row + half, out.data() + static_cast<size_t>(c) * half);
    std::copy(row + (n - half), row + n,
              out.data() + static_cast<size_t>(c + m) * half);
  }
  return out;
}

inline std::vector<double> z_scale(const std::vector<double> &x) {
  const size_t N = x.size();
  std::vector<double> out(N);
  if (N == 0u) return out;
  for (double v : x) {
    if (!std::isfinite(v)) {
      std::fill(out.begin(), out.end(),
                std::numeric_limits<double>::quiet_NaN());
      return out;
    }
  }
  std::vector<size_t> idx(N);
  std::iota(idx.begin(), idx.end(), size_t{0});
  std::sort(idx.begin(), idx.end(),
            [&](size_t a, size_t b) { return x[a] < x[b]; });

  const double denom = static_cast<double>(N) + 0.25;
  size_t i = 0;
  while (i < N) {
    size_t j = i + 1u;
    while (j < N && x[idx[j]] == x[idx[i]]) ++j;
    const double avg_rank = 0.5 * (static_cast<double>(i + 1u) +
                                   static_cast<double>(j));
    const double z = prior_detail::inv_norm_cdf((avg_rank - 0.375) / denom);
    for (size_t k = i; k < j; ++k) out[idx[k]] = z;
    i = j;
  }
  return out;
}

inline double rhat_basic(const std::vector<double> &x, int m, int n) {
  if (m < 2 || n < 2) return std::numeric_limits<double>::quiet_NaN();
  for (double v : x) {
    if (!std::isfinite(v)) return std::numeric_limits<double>::quiet_NaN();
  }
  std::vector<double> cmeans(static_cast<size_t>(m), 0.0);
  double within = 0.0;
  for (int c = 0; c < m; ++c) {
    const double *row = x.data() + static_cast<size_t>(c) * n;
    double sum = 0.0;
    for (int t = 0; t < n; ++t) sum += row[t];
    const double mu = sum / static_cast<double>(n);
    cmeans[static_cast<size_t>(c)] = mu;
    double vsum = 0.0;
    for (int t = 0; t < n; ++t) {
      const double dv = row[t] - mu;
      vsum += dv * dv;
    }
    within += vsum / static_cast<double>(n - 1);
  }
  within /= static_cast<double>(m);
  if (!std::isfinite(within) || within <= 0.0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  double gmean = 0.0;
  for (double cm : cmeans) gmean += cm;
  gmean /= static_cast<double>(m);
  double bsum = 0.0;
  for (double cm : cmeans) {
    const double dv = cm - gmean;
    bsum += dv * dv;
  }
  const double between =
      static_cast<double>(n) * (bsum / static_cast<double>(m - 1));
  return std::sqrt((between / within + static_cast<double>(n - 1)) /
                   static_cast<double>(n));
}

inline double ess_basic(const std::vector<double> &x, int m, int n) {
  if (m < 1 || n < 4) return std::numeric_limits<double>::quiet_NaN();
  for (double v : x) {
    if (!std::isfinite(v)) return std::numeric_limits<double>::quiet_NaN();
  }

  int fft_sz = 1;
  while (fft_sz < 2 * n) fft_sz <<= 1;
  tvb::detail::Radix2FftPlan fft;
  fft.init(fft_sz);

  std::vector<double> re(static_cast<size_t>(fft_sz));
  std::vector<double> im(static_cast<size_t>(fft_sz));
  std::vector<double> acov_mean(static_cast<size_t>(n), 0.0);
  std::vector<double> cmeans(static_cast<size_t>(m), 0.0);

  for (int c = 0; c < m; ++c) {
    const double *row = x.data() + static_cast<size_t>(c) * n;
    double sum = 0.0;
    for (int t = 0; t < n; ++t) sum += row[t];
    const double mu = sum / static_cast<double>(n);
    cmeans[static_cast<size_t>(c)] = mu;

    std::fill(re.begin(), re.end(), 0.0);
    std::fill(im.begin(), im.end(), 0.0);
    for (int t = 0; t < n; ++t) re[static_cast<size_t>(t)] = row[t] - mu;
    fft.transform(re.data(), im.data(), false);
    for (int k = 0; k < fft_sz; ++k) {
      const double rk = re[static_cast<size_t>(k)];
      const double ik = im[static_cast<size_t>(k)];
      re[static_cast<size_t>(k)] = rk * rk + ik * ik;
      im[static_cast<size_t>(k)] = 0.0;
    }
    fft.transform(re.data(), im.data(), true);
    for (int t = 0; t < n; ++t) {
      acov_mean[static_cast<size_t>(t)] +=
          re[static_cast<size_t>(t)] / static_cast<double>(n);
    }
  }
  for (int t = 0; t < n; ++t) acov_mean[static_cast<size_t>(t)] /= m;

  const double mean_var =
      acov_mean[0] * static_cast<double>(n) / static_cast<double>(n - 1);
  double var_plus = mean_var * static_cast<double>(n - 1) / static_cast<double>(n);
  if (m > 1) {
    double gmean = 0.0;
    for (double cm : cmeans) gmean += cm;
    gmean /= static_cast<double>(m);
    double bsum = 0.0;
    for (double cm : cmeans) {
      const double dv = cm - gmean;
      bsum += dv * dv;
    }
    var_plus += bsum / static_cast<double>(m - 1);
  }
  if (!(var_plus > 0.0) || !std::isfinite(var_plus)) {
    return std::numeric_limits<double>::quiet_NaN();
  }

  std::vector<double> rho(static_cast<size_t>(n), 0.0);
  double rho_even = 1.0;
  rho[0] = rho_even;
  double rho_odd = 1.0 - (mean_var - acov_mean[1]) / var_plus;
  rho[1] = rho_odd;
  // Track max_t explicitly so loops exiting via t < n - 3 (including n == 4)
  // do not drop the initial or last accepted Geyer IPS pair.
  int max_t = (rho_even + rho_odd > 0.0) ? 1 : -1;
  double rho_next_even = (max_t < 0) ? 1.0 : 0.0;
  int t = 1;
  while (t < n - 3 && rho_even + rho_odd > 0.0) {
    rho_even =
        1.0 - (mean_var - acov_mean[static_cast<size_t>(t + 1)]) / var_plus;
    rho_odd =
        1.0 - (mean_var - acov_mean[static_cast<size_t>(t + 2)]) / var_plus;
    if (rho_even + rho_odd >= 0.0) {
      rho[static_cast<size_t>(t + 1)] = rho_even;
      rho[static_cast<size_t>(t + 2)] = rho_odd;
      max_t = t + 2;
      t += 2;
    } else {
      rho_next_even = rho_even;
      break;
    }
  }
  if (rho_next_even > 0.0 && max_t + 1 < n) {
    rho[static_cast<size_t>(max_t + 1)] = rho_next_even;
  }
  t = 1;
  while (t <= max_t - 2) {
    if (rho[static_cast<size_t>(t + 1)] + rho[static_cast<size_t>(t + 2)] >
        rho[static_cast<size_t>(t - 1)] + rho[static_cast<size_t>(t)]) {
      const double avg =
          0.5 * (rho[static_cast<size_t>(t - 1)] + rho[static_cast<size_t>(t)]);
      rho[static_cast<size_t>(t + 1)] = avg;
      rho[static_cast<size_t>(t + 2)] = avg;
    }
    t += 2;
  }
  double tau = -1.0;
  for (int k = 0; k <= max_t; ++k) tau += 2.0 * rho[static_cast<size_t>(k)];
  if (max_t + 1 >= 0 && max_t + 1 < n) {
    tau += rho[static_cast<size_t>(max_t + 1)];
  }
  const double mn = static_cast<double>(m) * static_cast<double>(n);
  tau = std::max(tau, 1.0 / std::log10(mn));
  return mn / tau;
}

inline std::vector<double> extract_param_matrix(const double *chains,
                                                int64_t n_chains,
                                                int64_t n_draws, int dim,
                                                int k) {
  std::vector<double> mat(static_cast<size_t>(n_chains) * n_draws);
  for (int64_t c = 0; c < n_chains; ++c) {
    for (int64_t t = 0; t < n_draws; ++t) {
      mat[static_cast<size_t>(c) * n_draws + t] =
          chains[(static_cast<size_t>(c) * n_draws + t) * dim + k];
    }
  }
  return mat;
}

}  // namespace mcmc_detail

// chains shape: [n_chains, n_draws, dim] row-major -> returns [dim].
inline std::vector<double> rhat(const double *chains, int64_t n_chains,
                                int64_t n_draws, int dim) {
  if (n_chains < 1 || n_draws < 1 || dim <= 0 || chains == nullptr) {
    throw std::invalid_argument(
        "rhat: require n_chains >= 1, n_draws >= 1, dim > 0");
  }
  if (n_draws < 4) {
    return std::vector<double>(static_cast<size_t>(dim),
                               std::numeric_limits<double>::quiet_NaN());
  }
  const int m = static_cast<int>(n_chains);
  const int n = static_cast<int>(n_draws);
  std::vector<double> out(static_cast<size_t>(dim));
  for (int k = 0; k < dim; ++k) {
    auto mat = mcmc_detail::extract_param_matrix(chains, n_chains, n_draws, dim, k);
    int ms = 0, ns = 0;
    auto sp_bulk = mcmc_detail::split_chains(mat.data(), m, n, ms, ns);
    const auto z_bulk = mcmc_detail::z_scale(sp_bulk);
    const double bulk = mcmc_detail::rhat_basic(z_bulk, ms, ns);

    std::vector<double> sorted = mat;
    bool all_fin = true;
    for (double v : sorted) {
      if (!std::isfinite(v)) {
        all_fin = false;
        break;
      }
    }
    if (!all_fin) {
      out[static_cast<size_t>(k)] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    std::sort(sorted.begin(), sorted.end());
    const size_t sz = sorted.size();
    const double med =
        (sz % 2u == 1u) ? sorted[sz / 2u]
                        : 0.5 * (sorted[sz / 2u - 1u] + sorted[sz / 2u]);
    std::vector<double> folded(sz);
    for (size_t i = 0; i < sz; ++i) folded[i] = std::fabs(mat[i] - med);
    auto sp_tail = mcmc_detail::split_chains(folded.data(), m, n, ms, ns);
    const auto z_tail = mcmc_detail::z_scale(sp_tail);
    const double tail = mcmc_detail::rhat_basic(z_tail, ms, ns);
    out[static_cast<size_t>(k)] =
        std::isnan(bulk)
            ? std::numeric_limits<double>::quiet_NaN()
            : (std::isnan(tail) ? bulk : std::max(bulk, tail));
  }
  return out;
}

inline std::vector<double> ess_bulk(const double *chains, int64_t n_chains,
                                    int64_t n_draws, int dim) {
  if (n_chains < 1 || n_draws < 1 || dim <= 0 || chains == nullptr) {
    throw std::invalid_argument(
        "ess_bulk: require n_chains >= 1, n_draws >= 1, dim > 0");
  }
  if (n_draws < 4) {
    return std::vector<double>(static_cast<size_t>(dim),
                               std::numeric_limits<double>::quiet_NaN());
  }
  const int m = static_cast<int>(n_chains);
  const int n = static_cast<int>(n_draws);
  std::vector<double> out(static_cast<size_t>(dim));
  for (int k = 0; k < dim; ++k) {
    auto mat = mcmc_detail::extract_param_matrix(chains, n_chains, n_draws, dim, k);
    int ms = 0, ns = 0;
    auto sp = mcmc_detail::split_chains(mat.data(), m, n, ms, ns);
    const auto zp = mcmc_detail::z_scale(sp);
    out[static_cast<size_t>(k)] = mcmc_detail::ess_basic(zp, ms, ns);
  }
  return out;
}

inline std::vector<double> ess_tail(const double *chains, int64_t n_chains,
                                    int64_t n_draws, int dim) {
  if (n_chains < 1 || n_draws < 1 || dim <= 0 || chains == nullptr) {
    throw std::invalid_argument(
        "ess_tail: require n_chains >= 1, n_draws >= 1, dim > 0");
  }
  if (n_draws < 4) {
    return std::vector<double>(static_cast<size_t>(dim),
                               std::numeric_limits<double>::quiet_NaN());
  }
  const int m = static_cast<int>(n_chains);
  const int n = static_cast<int>(n_draws);
  std::vector<double> out(static_cast<size_t>(dim));
  for (int k = 0; k < dim; ++k) {
    auto mat = mcmc_detail::extract_param_matrix(chains, n_chains, n_draws, dim, k);
    bool all_fin = true;
    for (double v : mat) {
      if (!std::isfinite(v)) {
        all_fin = false;
        break;
      }
    }
    if (!all_fin) {
      out[static_cast<size_t>(k)] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    std::vector<double> sorted = mat;
    std::sort(sorted.begin(), sorted.end());
    const size_t sz = sorted.size();

    auto quantile_val = [&](double q) {
      const double pos = q * static_cast<double>(sz - 1u);
      const size_t lo = static_cast<size_t>(std::floor(pos));
      const size_t hi = static_cast<size_t>(std::ceil(pos));
      const double frac = pos - static_cast<double>(lo);
      return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
    };

    const double q05 = quantile_val(0.05);
    const double q95 = quantile_val(0.95);
    std::vector<double> ind(sz);
    int ms = 0, ns = 0;

    for (size_t i = 0; i < sz; ++i) ind[i] = (mat[i] <= q05) ? 1.0 : 0.0;
    auto sp05 = mcmc_detail::split_chains(ind.data(), m, n, ms, ns);
    const double e05 = mcmc_detail::ess_basic(sp05, ms, ns);

    for (size_t i = 0; i < sz; ++i) ind[i] = (mat[i] <= q95) ? 1.0 : 0.0;
    auto sp95 = mcmc_detail::split_chains(ind.data(), m, n, ms, ns);
    const double e95 = mcmc_detail::ess_basic(sp95, ms, ns);

    out[static_cast<size_t>(k)] =
        std::isnan(e05) ? e95 : (std::isnan(e95) ? e05 : std::min(e05, e95));
  }
  return out;
}

}  // namespace infer
}  // namespace tvb
