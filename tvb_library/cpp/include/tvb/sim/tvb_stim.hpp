/// @file tvb_stim.hpp
/// @brief Separable and analytic C++17 stimulus engine for the TVB C++ backend.
///
/// Pure C++17 header: no nanobind / Python headers; compiles cleanly under
/// g++ 13, Clang, and Emscripten `em++` 4.0.9 (`-msimd128`), templated over
/// SIMD lane width `W` in `{1, 4, 8, 16}`. All analytic equations match
/// `tvb/datatypes/equations.py` in float64.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tvb {

/// @addtogroup tvb_sim
/// @{

/// @brief Temporal equation family identifier for vectorized stimulus application.
enum StimEqKind {
  STIM_DISCRETE_1D     = 0,  ///< Pre-sampled discrete 1D temporal envelope.
  STIM_LINEAR          = 1,  ///< Linear ramp `a * t + b`.
  STIM_SINUSOID        = 2,  ///< Sinusoidal oscillation `amp * sin(2 * pi * freq * t)`.
  STIM_COSINE          = 3,  ///< Cosine oscillation `amp * cos(2 * pi * freq * t)`.
  STIM_PULSETRAIN      = 4,  ///< Periodic rectangular pulse train.
  STIM_ALPHA           = 5,  ///< Bi-exponential alpha function.
  STIM_GENSIGMOID      = 6,  ///< Generalized logistic sigmoid.
  STIM_GAUSSIAN        = 7,  ///< Single Gaussian bell curve.
  STIM_DOUBLE_GAUSSIAN = 8,  ///< Difference of two Gaussian curves.
  STIM_SIGMOID         = 9   ///< Inverted logistic sigmoid.
};

/// @brief Separable spatiotemporal stimulus specification vectorized over `W` SIMD lanes.
/// @tparam W SIMD lane width in `{1, 4, 8, 16}`.
template <int W>
struct stim_spec {
  static_assert(W == 1 || W == 4 || W == 8 || W == 16,
                "stim_spec<W> supports W in {1, 4, 8, 16}");

  /// Target 0-based subnetwork index.
  int subnet_idx = 0;
  /// Target coupling variable slot indices on the target subnetwork.
  std::vector<int> target_cvars;
  /// Number of spatial nodes covered by @ref spatial.
  int n_node = 0;

  /// Spatial weights: `(n_node,)` when `lane_varying == false`, or `(n_node, W)` row-major.
  std::vector<float> spatial;
  /// True when @ref spatial carries independent per-lane weights of width `W`.
  bool lane_varying = false;

  /// Temporal equation kind (@ref StimEqKind).
  int eq_kind = STIM_DISCRETE_1D;
  /// Temporal onset time offset `t0` in milliseconds.
  double onset_t0 = 0.0;
  /// Discrete step interval `dt` in milliseconds for `STIM_DISCRETE_1D`.
  float dt0 = 0.001f;
  /// Analytic equation parameter vector (up to 12 parameters).
  std::array<double, 12> eq_params{};

  /// For `STIM_DISCRETE_1D`: 1D temporal values indexed by `(step_idx_1based - step_offset)`.
  std::vector<float> temporal_1d;
  /// Integer step index offset subtracted from `step_idx_1based` for discrete lookup.
  int64_t step_offset = 0;

  /// Global scalar stimulus amplitude multiplier.
  float scale = 1.0f;
  /// Optional per-lane scale factor of length `W` (empty implies `1.0f` for all lanes).
  std::vector<float> lane_scale;

  /// @brief Evaluate analytic temporal equation in float64 at time @p t_ms (ms).
  /// @param t_ms Evaluation timestamp in milliseconds.
  /// @return Temporal envelope scalar at @p t_ms.
  double evaluate_temporal(double t_ms) const {
    const double var = t_ms - onset_t0;
    switch (eq_kind) {
      case STIM_DISCRETE_1D: {
        if (temporal_1d.empty() || dt0 <= 0.0f) return 0.0;
        const int64_t step_approx =
            static_cast<int64_t>(std::llround(t_ms / static_cast<double>(dt0)));
        const int64_t idx = step_approx - step_offset;
        if (idx < 0 || idx >= static_cast<int64_t>(temporal_1d.size())) {
          return 0.0;
        }
        return static_cast<double>(temporal_1d[static_cast<size_t>(idx)]);
      }
      case STIM_LINEAR:
        // a * var + b
        return eq_params[0] * var + eq_params[1];

      case STIM_SINUSOID:
        // amp * sin(2 * pi * frequency * var)
        return eq_params[0] * std::sin(6.283185307179586 * eq_params[1] * var);

      case STIM_COSINE:
        // amp * cos(2 * pi * frequency * var)
        return eq_params[0] * std::cos(6.283185307179586 * eq_params[1] * var);

      case STIM_PULSETRAIN: {
        // where((var > onset) & (((var - onset) % T) < tau), amp, 0)
        const double T = eq_params[0];
        const double tau = eq_params[1];
        const double amp = eq_params[2];
        const double onset = eq_params[3];
        if (var > onset && T > 0.0) {
          double phase = std::fmod(var - onset, T);
          if (phase < 0.0) phase += T;
          if (phase < tau) return amp;
        }
        return 0.0;
      }

      case STIM_ALPHA: {
        // where((var - onset) > 0,
        //       (alpha * beta) / (beta - alpha) * (exp(-alpha*(var-onset)) - exp(-beta*(var-onset))),
        //       0)
        const double onset = eq_params[0];
        const double alpha = eq_params[1];
        const double beta = eq_params[2];
        const double dt = var - onset;
        if (dt > 0.0) {
          return (alpha * beta) / (beta - alpha) *
                 (std::exp(-alpha * dt) - std::exp(-beta * dt));
        }
        return 0.0;
      }

      case STIM_GENSIGMOID: {
        // low + (high - low) / (1.0 + exp(-1.8137993642342178 * (var - midpoint) / sigma))
        const double low = eq_params[0];
        const double high = eq_params[1];
        const double midpoint = eq_params[2];
        const double sigma = eq_params[3];
        return low + (high - low) /
               (1.0 + std::exp(-1.8137993642342178 * (var - midpoint) / sigma));
      }

      case STIM_GAUSSIAN: {
        // (amp * exp(-((var - midpoint)^2 / (2.0 * sigma^2)))) + offset
        const double amp = eq_params[0];
        const double sigma = eq_params[1];
        const double midpoint = eq_params[2];
        const double offset = eq_params[3];
        const double d = var - midpoint;
        return (amp * std::exp(-(d * d) / (2.0 * sigma * sigma))) + offset;
      }

      case STIM_DOUBLE_GAUSSIAN: {
        // (amp_1 * exp(-((var - midpoint_1)^2 / (2.0 * sigma_1^2))))
        // - (amp_2 * exp(-((var - midpoint_2)^2 / (2.0 * sigma_2^2))))
        const double amp1 = eq_params[0];
        const double sig1 = eq_params[1];
        const double mid1 = eq_params[2];
        const double amp2 = eq_params[3];
        const double sig2 = eq_params[4];
        const double mid2 = eq_params[5];
        const double d1 = var - mid1;
        const double d2 = var - mid2;
        return (amp1 * std::exp(-(d1 * d1) / (2.0 * sig1 * sig1))) -
               (amp2 * std::exp(-(d2 * d2) / (2.0 * sig2 * sig2)));
      }

      case STIM_SIGMOID: {
        // (amp / (1.0 + exp(-1.8137993642342178 * (radius - var) / sigma))) + offset
        const double amp = eq_params[0];
        const double radius = eq_params[1];
        const double sigma = eq_params[2];
        const double offset = eq_params[3];
        return (amp / (1.0 + std::exp(-1.8137993642342178 * (radius - var) / sigma))) +
               offset;
      }

      default:
        return 0.0;
    }
  }

  /// @brief Evaluate temporal factor for a given 1-based master step and time @p t_ms.
  /// @param step_idx_1based 1-based master integration step index.
  /// @param t_ms Simulation timestamp in milliseconds.
  /// @return Temporal envelope scalar for the requested step/time.
  double evaluate_step(int64_t step_idx_1based, double t_ms) const {
    if (eq_kind == STIM_DISCRETE_1D) {
      const int64_t idx = step_idx_1based - step_offset;
      if (idx < 0 || idx >= static_cast<int64_t>(temporal_1d.size())) {
        return 0.0;
      }
      return static_cast<double>(temporal_1d[static_cast<size_t>(idx)]);
    }
    return evaluate_temporal(t_ms);
  }

  /// @brief Accumulate stimulus contribution into target subnet coupling buffer @p sub_c
  ///        of shape `(n_cvar, sub_n_node, n_modes, W)`.
  /// @param sub_c Target coupling buffer of shape `(n_cvar, sub_n_node, n_modes, W)`.
  /// @param n_cvar Number of coupling variables in @p sub_c.
  /// @param sub_n_node Number of spatial nodes in the target subnetwork.
  /// @param n_modes Number of modes per node.
  /// @param step_idx_1based 1-based master integration step index.
  /// @param t_ms Simulation timestamp in milliseconds.
  void apply_step(float *sub_c, int n_cvar, int sub_n_node, int n_modes,
                  int64_t step_idx_1based, double t_ms) const {
    if (!sub_c || n_cvar <= 0 || sub_n_node <= 0 || n_node <= 0 ||
        n_node > sub_n_node || n_modes <= 0 || target_cvars.empty())
      return;

    const double tv = evaluate_step(step_idx_1based, t_ms);
    if (tv == 0.0) return;

    const bool has_lane_scale =
        (lane_scale.size() >= static_cast<size_t>(W));
    const double base_t = tv * static_cast<double>(scale);
    if (base_t == 0.0) return;

    std::array<float, W> t_lane{};
    if (has_lane_scale) {
      for (int w = 0; w < W; w++) {
        t_lane[w] = static_cast<float>(base_t * static_cast<double>(lane_scale[w]));
      }
    } else {
      const float tf = static_cast<float>(base_t);
      for (int w = 0; w < W; w++) {
        t_lane[w] = tf;
      }
    }

    if (lane_varying) {
      if (spatial.size() < static_cast<size_t>(n_node) * W) return;
      for (int cv : target_cvars) {
        if (cv < 0 || cv >= n_cvar) continue;
        float *c_cv =
            sub_c + static_cast<size_t>(cv) * sub_n_node * n_modes * W;
        for (int j = 0; j < n_node; j++) {
          const float *sp = spatial.data() + static_cast<size_t>(j) * W;
          std::array<float, W> val{};
          #pragma omp simd
          for (int w = 0; w < W; w++) {
            val[w] = sp[w] * t_lane[w];
          }
          for (int m = 0; m < n_modes; m++) {
            float *dst = c_cv + (static_cast<size_t>(j) * n_modes + m) * W;
            #pragma omp simd
            for (int w = 0; w < W; w++) {
              dst[w] += val[w];
            }
          }
        }
      }
    } else {
      if (spatial.size() < static_cast<size_t>(n_node)) return;
      for (int cv : target_cvars) {
        if (cv < 0 || cv >= n_cvar) continue;
        float *c_cv =
            sub_c + static_cast<size_t>(cv) * sub_n_node * n_modes * W;
        for (int j = 0; j < n_node; j++) {
          const float sp_j = spatial[static_cast<size_t>(j)];
          if (sp_j == 0.0f) continue;
          std::array<float, W> val{};
          #pragma omp simd
          for (int w = 0; w < W; w++) {
            val[w] = sp_j * t_lane[w];
          }
          for (int m = 0; m < n_modes; m++) {
            float *dst = c_cv + (static_cast<size_t>(j) * n_modes + m) * W;
            #pragma omp simd
            for (int w = 0; w < W; w++) {
              dst[w] += val[w];
            }
          }
        }
      }
    }
  }
};

/// @brief Apply all stimulus specs targeting @p subnet_idx in a single pass.
/// @tparam W SIMD lane width in `{1, 4, 8, 16}`.
/// @param stims Vector of stimulus specifications.
/// @param subnet_idx Target 0-based subnetwork index.
/// @param sub_c Target coupling buffer `(n_cvar, sub_n_node, n_modes, W)`.
/// @param n_cvar Number of coupling variables.
/// @param sub_n_node Number of spatial nodes in target subnetwork.
/// @param n_modes Number of modes per node.
/// @param step_idx_1based 1-based master integration step index.
/// @param t_ms Simulation timestamp in milliseconds.
template <int W>
inline void apply_subnet_stims(const std::vector<stim_spec<W>> &stims,
                               int subnet_idx, float *sub_c, int n_cvar,
                               int sub_n_node, int n_modes,
                               int64_t step_idx_1based, double t_ms) {
  for (const auto &st : stims) {
    if (st.subnet_idx == subnet_idx) {
      st.apply_step(sub_c, n_cvar, sub_n_node, n_modes, step_idx_1based, t_ms);
    }
  }
}

/// @brief Accumulate one step of legacy 5D dense stimulus `(n_cvar, n_node, n_modes, W)` into @p sub_c.
/// @tparam W SIMD lane width.
/// @param sub_c Target coupling buffer `(n_cvar, n_node, n_modes, W)`.
/// @param stim_step_ptr Dense stimulus slice for a single step.
/// @param n_cvar Number of coupling variables.
/// @param n_node Number of spatial nodes.
/// @param n_modes Number of modes per node.
template <int W>
inline void apply_legacy_dense_stim_step(float *sub_c,
                                         const float *stim_step_ptr,
                                         int n_cvar, int n_node, int n_modes) {
  if (!sub_c || !stim_step_ptr || n_cvar <= 0 || n_node <= 0 || n_modes <= 0) {
    return;
  }
  const size_t total =
      static_cast<size_t>(n_cvar) * n_node * n_modes * static_cast<size_t>(W);
  #pragma omp simd
  for (size_t k = 0; k < total; k++) {
    sub_c[k] += stim_step_ptr[k];
  }
}

/// @brief Apply step @p step_0based from legacy 5D dense stimulus `(nstep, n_cvar, n_node, n_modes, W)`.
/// @tparam W SIMD lane width.
/// @param sub_c Target coupling buffer `(n_cvar, n_node, n_modes, W)`.
/// @param stim_base Base pointer to the 5D dense stimulus tensor.
/// @param step_0based 0-based step index into @p stim_base.
/// @param n_cvar Number of coupling variables.
/// @param n_node Number of spatial nodes.
/// @param n_modes Number of modes per node.
template <int W>
inline void apply_legacy_dense_stim(float *sub_c, const float *stim_base,
                                    int64_t step_0based, int n_cvar, int n_node,
                                    int n_modes) {
  if (!stim_base || step_0based < 0) return;
  const size_t stride =
      static_cast<size_t>(n_cvar) * n_node * n_modes * static_cast<size_t>(W);
  apply_legacy_dense_stim_step<W>(
      sub_c, stim_base + static_cast<size_t>(step_0based) * stride,
      n_cvar, n_node, n_modes);
}

/// @}

}  // namespace tvb
