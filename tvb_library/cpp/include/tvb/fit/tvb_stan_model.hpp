#pragma once
// -*- coding: utf-8 -*-
//
/// @file tvb_stan_model.hpp
/// @brief Pure C++17 @ref tvb::fit::bayes::PosteriorModel abstraction, deterministic
///        Philox4x32-10 RNG stream (@ref tvb::fit::bayes::PhiloxStream), Stan-style bounded
///        retry initialization, and forward-mode `Dual<double, 8>` posterior adapter.
///
/// Initialization logic adapted from `stan-dev/stan` (BSD-3-Clause); see
/// `third_party/stan/THIRD_PARTY_LICENSES.md`. Zero Python / nanobind / Eigen /
/// Boost / TBB dependencies; WASM32-safe.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/errors.hpp"
#include "../core/tvb_rng.hpp"
#include "../core/tvb_dual.hpp"

namespace tvb::fit::bayes {

/// @addtogroup tvb_fit
/// @{

using tvb::CancelledError;

/// @brief Exception thrown when unconstrained initialization fails to locate a finite point.
struct InitializationError : public tvb::Error {
  using tvb::Error::Error;
};

/// @brief Deterministic stateful PRNG stream backed by counter-based Philox4x32-10.
class PhiloxStream {
 public:
  /// @brief Construct a deterministic Philox4x32 stream from @p seed and @p stream_id.
  /// @param seed Master 64-bit RNG seed.
  /// @param stream_id Independent substream identifier.
  explicit PhiloxStream(uint64_t seed = 0u, uint64_t stream_id = 0u)
      : stream_id_(stream_id) {
    const uint64_t k = tvb::splitmix64_mix(
        seed ^ tvb::splitmix64_mix(stream_id ^ 0x5354414E5F524E47ull));
    key_[0] = static_cast<uint32_t>(k & 0xFFFFFFFFull);
    key_[1] = static_cast<uint32_t>(k >> 32);
  }

  /// @brief Draw 64-bit unsigned random word.
  uint64_t next_u64() {
    if (word_idx_ >= 2) {
      const std::array<uint32_t, 4> ctr = {
          static_cast<uint32_t>(ctr64_ & 0xFFFFFFFFull),
          static_cast<uint32_t>(ctr64_ >> 32),
          static_cast<uint32_t>(stream_id_ & 0xFFFFFFFFull),
          static_cast<uint32_t>(stream_id_ >> 32)};
      const auto w = tvb::philox4x32_10(ctr, key_);
      words_[0] = static_cast<uint64_t>(w[0]) |
                  (static_cast<uint64_t>(w[1]) << 32);
      words_[1] = static_cast<uint64_t>(w[2]) |
                  (static_cast<uint64_t>(w[3]) << 32);
      ++ctr64_;
      word_idx_ = 0;
    }
    return words_[static_cast<size_t>(word_idx_++)];
  }

  /// @brief Draw uniform float64 strictly inside `(0, 1)` with 52-bit midpoint spacing.
  double uniform01() {
    constexpr double kInvTwo52 = 1.0 / 4503599627370496.0;
    return (static_cast<double>(next_u64() >> 12) + 0.5) * kInvTwo52;
  }

  /// @brief Draw uniform float64 in `(lo, hi)`.
  double uniform_range(double lo, double hi) {
    return lo + (hi - lo) * uniform01();
  }

  /// @brief Draw standard normal `N(0, 1)` float64 via Box-Muller transform.
  double standard_normal() {
    if (has_spare_) {
      has_spare_ = false;
      return spare_;
    }
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const double u1 = uniform01();
    const double u2 = uniform01();
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double ang = kTwoPi * u2;
    spare_ = r * std::sin(ang);
    has_spare_ = true;
    return r * std::cos(ang);
  }

  /// @brief Sample an index in `[0, n)` proportional to a non-decreasing cumulative sum @p cdf.
  /// @throws std::invalid_argument If `n == 0`, `cdf == nullptr`, or total weight is non-positive/non-finite.
  size_t categorical_cdf(const double *cdf, size_t n) {
    if (n == 0u || cdf == nullptr) {
      throw std::invalid_argument(
          "PhiloxStream::categorical_cdf: empty cdf");
    }
    const double total = cdf[n - 1u];
    if (!(total > 0.0 && std::isfinite(total))) {
      throw std::invalid_argument(
          "PhiloxStream::categorical_cdf: non-positive or non-finite total");
    }
    const double u = uniform01() * total;
    const double *it = std::upper_bound(cdf, cdf + n, u);
    const size_t idx = static_cast<size_t>(it - cdf);
    return (idx < n) ? idx : (n - 1u);
  }

 private:
  uint64_t stream_id_ = 0u;
  std::array<uint32_t, 2> key_{};
  uint64_t ctr64_ = 0u;
  std::array<uint64_t, 2> words_{};
  int word_idx_ = 2;
  bool has_spare_ = false;
  double spare_ = 0.0;
};

/// @brief Abstract thread-safe unconstrained log-posterior interface for Pathfinder, Laplace, and NUTS.
///
/// Both evaluation methods must be thread-safe (`const`) and return `false`
/// when `u` lies outside domain or yields non-finite `log_prob` / gradient,
/// reserving exceptions for cooperative cancellation (@ref CancelledError).
class PosteriorModel {
 public:
  virtual ~PosteriorModel() = default;
  /// @brief Unconstrained parameter dimensionality `D`.
  virtual int dim() const = 0;
  /// @brief Return `true` if primal evaluation uses float32 internally (guides FD step sizing).
  virtual bool has_f32_primal() const noexcept { return false; }
  /// @brief Evaluate `log p(u)` into @p lp_out; return `false` if outside domain or non-finite.
  virtual bool eval_log_prob(const double *u, double &lp_out) const = 0;
  /// @brief Evaluate `log p(u)` and `grad_u log p(u)` into @p lp_out and @p grad_out.
  virtual bool eval_log_prob_and_grad(const double *u, double &lp_out,
                                      double *grad_out) const = 0;
};

/// @brief Forward-mode AD adapter wrapping a templated `LogProbFn` using `Dual<double, 8>`.
/// @tparam LogProbFn Functor with signature `template <typename Scalar> Scalar fn(const Scalar *u, int dim)`.
template <typename LogProbFn>
class DualPosteriorAdapter : public PosteriorModel {
 public:
  /// @brief Construct forward-mode AD posterior wrapper from @p fn and @p dim.
  /// @param fn Templated scalar log-posterior functor.
  /// @param dim Unconstrained parameter dimensionality (`> 0`).
  DualPosteriorAdapter(LogProbFn fn, int dim)
      : fn_(std::move(fn)), dim_(dim) {
    if (dim_ <= 0) {
      throw std::invalid_argument(
          "DualPosteriorAdapter: dim must be positive");
    }
  }

  int dim() const override { return dim_; }

  bool eval_log_prob(const double *u, double &lp_out) const override {
    try {
      const double lp = fn_(u, dim_);
      if (!std::isfinite(lp)) {
        lp_out = -std::numeric_limits<double>::infinity();
        return false;
      }
      lp_out = lp;
      return true;
    } catch (const CancelledError &) {
      throw;
    } catch (const std::domain_error &) {
      lp_out = -std::numeric_limits<double>::infinity();
      return false;
    }
  }

  bool eval_log_prob_and_grad(const double *u, double &lp_out,
                              double *grad_out) const override {
    constexpr int K = 8;
    constexpr int kStackMax = 32;
    using D = tvb::ad::Dual<double, K>;
    try {
      std::array<D, kStackMax> ud_stack{};
      std::vector<D> ud_heap;
      D *ud = nullptr;
      if (dim_ <= kStackMax) {
        ud = ud_stack.data();
      } else {
        ud_heap.resize(static_cast<size_t>(dim_));
        ud = ud_heap.data();
      }
      for (int base = 0; base < dim_; base += K) {
        const int chunk = std::min(K, dim_ - base);
        for (int d = 0; d < dim_; ++d) {
          ud[static_cast<size_t>(d)] = D(u[d]);
        }
        for (int k = 0; k < chunk; ++k) {
          ud[static_cast<size_t>(base + k)].dot[k] = 1.0;
        }
        const D out = fn_(ud, dim_);
        if (base == 0) {
          if (!std::isfinite(out.val)) {
            lp_out = -std::numeric_limits<double>::infinity();
            return false;
          }
          lp_out = out.val;
        }
        for (int k = 0; k < chunk; ++k) {
          const double gk = out.dot[k];
          if (!std::isfinite(gk)) {
            lp_out = -std::numeric_limits<double>::infinity();
            return false;
          }
          grad_out[base + k] = gk;
        }
      }
      return true;
    } catch (const CancelledError &) {
      throw;
    } catch (const std::domain_error &) {
      lp_out = -std::numeric_limits<double>::infinity();
      return false;
    }
  }

 private:
  LogProbFn fn_;
  int dim_;
};

/// @brief Factory helper constructing a @ref DualPosteriorAdapter from @p fn and @p dim.
/// @param fn Templated scalar log-posterior functor.
/// @param dim Unconstrained parameter dimensionality (`> 0`).
/// @return Wrapped @ref DualPosteriorAdapter instance.
template <typename LogProbFn>
inline DualPosteriorAdapter<LogProbFn> make_dual_posterior(LogProbFn fn,
                                                           int dim) {
  return DualPosteriorAdapter<LogProbFn>(std::move(fn), dim);
}

/// @brief Stan-style bounded retry initialization in unconstrained space.
///
/// Draws uniform perturbations in `[-init_radius, init_radius]` around
/// @p u_center (or `0` if null) up to @p max_tries attempts until both
/// `log_prob` and gradient are finite.
/// @param model Target @ref PosteriorModel.
/// @param u_center Optional center point `[dim]` (null uses origin).
/// @param init_radius Perturbation half-width (`0` evaluates @p u_center directly).
/// @param max_tries Maximum jittered retry attempts (`> 0`).
/// @param rng Deterministic RNG stream.
/// @param u_out Output valid initial point `[dim]`.
/// @param lp_out Optional output log-posterior at @p u_out.
/// @param grad_out Optional output gradient `[dim]` at @p u_out.
/// @param n_evals_out Optional counter incremented per objective evaluation.
/// @throws std::invalid_argument On invalid `dim`, `init_radius`, `max_tries`, or `u_center`.
/// @throws InitializationError If no finite point is found within @p max_tries.
inline void initialize_unconstrained(const PosteriorModel &model,
                                     const double *u_center,
                                     double init_radius, int max_tries,
                                     PhiloxStream &rng, double *u_out,
                                     double *lp_out = nullptr,
                                     double *grad_out = nullptr,
                                     uint64_t *n_evals_out = nullptr) {
  const int D = model.dim();
  if (D <= 0 || u_out == nullptr) {
    throw std::invalid_argument(
        "initialize_unconstrained: invalid dim or null u_out");
  }
  if (!std::isfinite(init_radius) || init_radius < 0.0) {
    throw std::invalid_argument(
        "initialize_unconstrained: init_radius must be finite >= 0");
  }
  if (max_tries <= 0) {
    throw std::invalid_argument(
        "initialize_unconstrained: max_tries must be > 0");
  }
  if (u_center != nullptr) {
    for (int d = 0; d < D; ++d) {
      if (!std::isfinite(u_center[d])) {
        throw std::invalid_argument(
            "initialize_unconstrained: u_center contains non-finite values");
      }
    }
  }

  std::vector<double> u_try(static_cast<size_t>(D));
  std::vector<double> g_try(static_cast<size_t>(D));
  double lp = 0.0;

  auto accept_if_valid = [&]() -> bool {
    if (n_evals_out != nullptr) ++(*n_evals_out);
    if (!model.eval_log_prob_and_grad(u_try.data(), lp, g_try.data()) ||
        !std::isfinite(lp)) {
      return false;
    }
    for (int d = 0; d < D; ++d) {
      if (!std::isfinite(g_try[static_cast<size_t>(d)])) return false;
    }
    std::copy(u_try.begin(), u_try.end(), u_out);
    if (lp_out != nullptr) *lp_out = lp;
    if (grad_out != nullptr) std::copy(g_try.begin(), g_try.end(), grad_out);
    return true;
  };

  if (init_radius == 0.0) {
    for (int d = 0; d < D; ++d) {
      u_try[static_cast<size_t>(d)] = (u_center != nullptr) ? u_center[d] : 0.0;
    }
    if (accept_if_valid()) return;
    throw InitializationError(
        "initialize_unconstrained: initial point has non-finite log_prob or gradient");
  }

  for (int attempt = 0; attempt < max_tries; ++attempt) {
    for (int d = 0; d < D; ++d) {
      const double c = (u_center != nullptr) ? u_center[d] : 0.0;
      u_try[static_cast<size_t>(d)] =
          c + rng.uniform_range(-init_radius, init_radius);
    }
    if (accept_if_valid()) return;
  }

  // Final exact fallback at u_center when jittered retries all hit domain boundaries.
  if (u_center != nullptr) {
    for (int d = 0; d < D; ++d) u_try[static_cast<size_t>(d)] = u_center[d];
    if (accept_if_valid()) return;
  }

  throw InitializationError(
      "initialize_unconstrained: failed to find valid initial point after max_tries");
}

/// @}

}  // namespace tvb::fit::bayes
