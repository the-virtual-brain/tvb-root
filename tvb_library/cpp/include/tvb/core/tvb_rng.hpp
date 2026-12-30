/// @file tvb_rng.hpp
/// @brief Vectorized counter-based SIMD PRNG (Philox4x32-10), bit-exact NumPy
///        legacy MT19937, and colored Ornstein-Uhlenbeck noise generators for
///        the TVB C++ backend.
///
/// Pure C++17 header: no nanobind / Python headers; compiles cleanly under
/// g++ 13, Clang, and Emscripten `em++` 4.0.9 (`-msimd128`), templated over
/// SIMD lane width `W` in `{1, 4, 8, 16}`.
//
// ============================================================================
// Wave 2 Integration Contract (src/nb_ir.cpp & backend.py)
// ============================================================================
//
// Include:
//   #include "tvb_rng.hpp"
//
// 1. Low-level Philox4x32-10 primitives (Salmon et al. 2011):
//      tvb::philox4x32_10(std::array<uint32_t, 4> ctr,
//                         std::array<uint32_t, 2> key) -> std::array<uint32_t, 4>
//      tvb::u32_to_uniform01_f(uint32_t x) -> float  in (0, 1]
//      tvb::u32_to_uniform01_d(uint32_t x) -> double in (0, 1]
//      tvb::u64_to_uniform01_d(uint64_t x) -> double in (0, 1]
//      tvb::box_muller_pair(uint32_t a, uint32_t b, float &z0, float &z1)
//      tvb::philox4x32_normals(ctr, key) -> std::array<float, 4>  // 2 N(0,1) pairs
//
// 2. Serializable state struct `tvb::rng_state<W>`:
//      std::array<uint64_t, W> lane_keys{};
//      uint64_t step_counter = 0;
//      std::vector<float> ou_state;
//
// 3. Struct `tvb::rng_engine<W>`:
//      std::array<uint64_t, W> lane_keys{};  // 64-bit seed/key per SIMD lane
//      uint64_t step_counter = 0;            // monotonic step counter
//      uint32_t subnet_id = 0;               // subnetwork id in counter
//      bool enabled = false;
//      std::vector<float> gfun;              // empty, (n_svar,), (n_svar, n_node, W),
//                                            // or (n_svar, n_node, n_modes, W);
//                                            // stores sqrt(2 * nsig * dt) for Additive
//      bool is_multiplicative = false;       // optional Linear(mul_a, mul_b) * x_state
//      float mul_a = 1.0f;
//      float mul_b = 0.0f;
//      std::vector<float> ou_state;          // (n_svar, n_node, n_modes, W) if ntau > 0
//      float ntau = 0.0f;                    // colored OU correlation time (ms); 0 = white
//      float dt = 0.001f;                    // subnet integration step dt (ms)
//
//    Key methods:
//      void set_uniform_seed(uint64_t seed);
//      void set_lane_seeds(const uint64_t *seeds, size_t count);
//      void fill_step_noise(float *out, int n_svar, int n_node, int n_modes,
//                           uint64_t step_idx, const float *x_state = nullptr);
//      void fill_next_step_noise(float *out, int n_svar, int n_node, int n_modes,
//                                const float *x_state = nullptr);
//      rng_state<W> export_state() const;
//      void import_state(const rng_state<W> &state);
//
//    Determinism & Invariance Guarantee:
//      `fill_step_noise` computes raw N(0, 1) draws as a pure function of
//      `(lane_keys[w], subnet_id, step_idx, flat_elem_idx)` using Philox counter
//      `{lo32(step_idx), hi32(step_idx), elem_idx / 4, subnet_id}` and taking
//      component `elem_idx % 4`. Thus every lane `w` is 100% bit-for-bit
//      invariant to `chunk_size`, thread scheduling, and SIMD width `W`.
//
//    Colored OU Noise (`ntau > 0.0f`):
//      Uses TVB's Fox-Vemuri exact OU discretization (`tvb/simulator/noise.py`):
//        E = exp(-dt / ntau)
//        eta = eta * E + sqrt(1 - E^2) * z
//        noise = gfun * sqrt(0.5 * dt / ntau) * eta
//      where `gfun = sqrt(2 * nsig * dt)` so `gfun * sqrt(0.5 * dt / ntau) * eta`
//      equals `x * dt` with `x = sqrt(nsig / ntau) * eta`, matching
//      `Noise.coloured(...) * Additive.gfun(...)`
//      (`x` solves `dx = (-x/ntau)*dt + (sqrt(2*nsig)/ntau)*dW`).
//      When `ou_state` is empty on first colored step, it is deterministically
//      initialized from N(0, 1) using reserved counter `step_idx = UINT64_MAX`.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace tvb {

/// @addtogroup tvb_core
/// @{

/// @name Salmon et al. (2011) Philox4x32-10 constants
/// @{
inline constexpr uint32_t PHILOX_W32_0   = 0x9E3779B9u;
inline constexpr uint32_t PHILOX_W32_1   = 0xBB67AE85u;
inline constexpr uint32_t PHILOX_M4x32_0 = 0xD2511F53u;
inline constexpr uint32_t PHILOX_M4x32_1 = 0xCD9E8D57u;
/// @}

/// @brief Evaluate 10-round Philox4x32-10 counter-based bijection.
/// @param ctr 128-bit counter as four 32-bit words.
/// @param key 64-bit key as two 32-bit words.
/// @return Four pseudorandom `uint32_t` words.
inline std::array<uint32_t, 4> philox4x32_10(std::array<uint32_t, 4> ctr,
                                             std::array<uint32_t, 2> key) {
  for (int round = 0; round < 10; round++) {
    const uint64_t p0 =
        static_cast<uint64_t>(PHILOX_M4x32_0) * static_cast<uint64_t>(ctr[0]);
    const uint64_t p1 =
        static_cast<uint64_t>(PHILOX_M4x32_1) * static_cast<uint64_t>(ctr[2]);
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
    const uint32_t lo0 = static_cast<uint32_t>(p0);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
    const uint32_t lo1 = static_cast<uint32_t>(p1);

    ctr[0] = hi1 ^ ctr[1] ^ key[0];
    ctr[1] = lo1;
    ctr[2] = hi0 ^ ctr[3] ^ key[1];
    ctr[3] = lo0;

    if (round < 9) {
      key[0] += PHILOX_W32_0;
      key[1] += PHILOX_W32_1;
    }
  }
  return ctr;
}

/// @brief Convert `uint32_t` to open-interval `(0, 1]` float32 (uniform spacing 2^-24).
inline float u32_to_uniform01_f(uint32_t x) {
  return static_cast<float>((x >> 8) + 1u) * (1.0f / 16777216.0f);
}

/// @brief Convert `uint32_t` to open-interval `(0, 1]` float64 (uniform spacing 2^-32).
inline double u32_to_uniform01_d(uint32_t x) {
  return (static_cast<double>(x) + 1.0) * (1.0 / 4294967296.0);
}

/// @brief Convert `uint64_t` to open-interval `(0, 1]` float64 (uniform spacing 2^-53).
inline double u64_to_uniform01_d(uint64_t x) {
  return (static_cast<double>(x >> 11) + 1.0) * (1.0 / 9007199254740992.0);
}

/// @brief Convert `uint32_t` to `(0, 1]` float32 using high+low 16-bit split
///        so tail values near `0` retain full 32-bit resolution without exceeding `1.0f`.
inline float u32_to_uniform01_f32_full(uint32_t x) {
  const float xh = static_cast<float>(x >> 16);
  const float xl = static_cast<float>(x & 0xFFFFu) + 1.0f;
  return xh * (1.0f / 65536.0f) + xl * (1.0f / 4294967296.0f);
}

/// @brief Box-Muller transform mapping two uniform `uint32_t` words to a pair of
///        independent standard normal `N(0, 1)` float32 values.
/// @param a First 32-bit uniform word.
/// @param b Second 32-bit uniform word.
/// @param z0 Output first standard normal variate.
/// @param z1 Output second standard normal variate.
inline void box_muller_pair(uint32_t a, uint32_t b, float &z0, float &z1) {
  const float u1 = u32_to_uniform01_f32_full(a);
  const float u2 = u32_to_uniform01_f32_full(b);
  const float r = std::sqrt(-2.0f * std::log(u1));
  const float theta = 6.283185307179586476925286766559f * u2;
  z0 = r * std::cos(theta);
  z1 = r * std::sin(theta);
}

/// @brief Generate 4 independent `N(0, 1)` float32 draws from one Philox4x32-10 call.
/// @param ctr 128-bit Philox counter.
/// @param key 64-bit Philox key.
/// @return Four standard normal float32 samples.
inline std::array<float, 4> philox4x32_normals(std::array<uint32_t, 4> ctr,
                                               std::array<uint32_t, 2> key) {
  const auto r = philox4x32_10(ctr, key);
  std::array<float, 4> z{};
  box_muller_pair(r[0], r[1], z[0], z[1]);
  box_muller_pair(r[2], r[3], z[2], z[3]);
  return z;
}

/// @brief SplitMix64 mixing helper for deriving independent 64-bit Philox keys.
inline uint64_t splitmix64_mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

/// @brief Derive a deterministic 64-bit Philox key from `(seed, logical_sweep_idx)`.
///
/// When `logical_sweep_idx == 0` (single run or `shared_noise` sweep), preserves
/// `seed` directly so single-run and shared-noise streams match `rng_engine`.
inline uint64_t philox4x32_sweep_key(uint64_t seed,
                                     uint64_t logical_sweep_idx) {
  if (logical_sweep_idx == 0) return seed;
  return splitmix64_mix(seed ^ splitmix64_mix(logical_sweep_idx));
}

/// @brief Generate 4 independent `N(0, 1)` float32 draws keyed strictly on
///        `(seed, logical_sweep_idx, subnet_idx, subnet_local_step, elem_quad_idx)`.
inline std::array<float, 4> philox4x32_subnet_normals(
    uint64_t seed,
    uint64_t logical_sweep_idx,
    uint32_t subnet_idx,
    uint64_t subnet_local_step,
    uint32_t elem_quad_idx) {
  const uint64_t k = philox4x32_sweep_key(seed, logical_sweep_idx);
  const std::array<uint32_t, 2> key = {
      static_cast<uint32_t>(k & 0xFFFFFFFFull),
      static_cast<uint32_t>(k >> 32)};
  const std::array<uint32_t, 4> ctr = {
      static_cast<uint32_t>(subnet_local_step & 0xFFFFFFFFull),
      static_cast<uint32_t>(subnet_local_step >> 32),
      elem_quad_idx,
      subnet_idx};
  return philox4x32_normals(ctr, key);
}

// ============================================================================
// Exact Bit-for-Bit NumPy Legacy MT19937 (`numpy.random.RandomState`)
// ============================================================================
// Matches NumPy's `mt19937_seed` / `mt19937_next32` / `legacy_double` /
// `legacy_gauss` (Marsaglia polar method with cached_gauss = f * x1 and
// returned value = f * x2) bit-for-bit, with zero Python callbacks in hot path.

/// @brief Serializable snapshot of `NumPyMT19937` state matching `numpy.random.RandomState`.
struct NumPyMT19937State {
  /// 624-word Mersenne Twister state vector.
  std::array<uint32_t, 624> key{};
  /// Current twist index in `[0, 624]`.
  int pos = 624;
  /// Whether a spare Marsaglia Gaussian variate is cached (`0` or `1`).
  int has_gauss = 0;
  /// Cached spare Gaussian variate.
  double cached_gauss = 0.0;

  /// @brief Equality comparison across state words and cached Gaussian fields.
  bool operator==(const NumPyMT19937State &other) const {
    return key == other.key && pos == other.pos &&
           has_gauss == other.has_gauss &&
           cached_gauss == other.cached_gauss;
  }
  /// @brief Inequality comparison.
  bool operator!=(const NumPyMT19937State &other) const {
    return !(*this == other);
  }
};

/// @brief Bit-exact C++17 implementation of `numpy.random.RandomState` (MT19937).
class NumPyMT19937 {
 public:
  /// @brief Construct and seed the generator with @p seed_val.
  explicit NumPyMT19937(uint32_t seed_val = 42u) { seed(seed_val); }

  /// @brief Initialize MT19937 state using NumPy's `mt19937_seed` recurrence.
  void seed(uint32_t seed_val) {
    key_[0] = seed_val;
    for (int i = 1; i < 624; ++i) {
      const uint32_t prev = key_[static_cast<size_t>(i - 1)];
      key_[static_cast<size_t>(i)] = static_cast<uint32_t>(
          1812433253u * (prev ^ (prev >> 30)) + static_cast<uint32_t>(i));
    }
    pos_ = 624;
    has_gauss_ = 0;
    cached_gauss_ = 0.0;
  }

  /// @brief Restore generator state from @p st.
  /// @throws std::invalid_argument If `pos`, `has_gauss`, or `cached_gauss` is invalid.
  void set_state(const NumPyMT19937State &st) {
    if (st.pos < 0 || st.pos > 624) {
      throw std::invalid_argument(
          "NumPyMT19937::set_state: pos must be in [0, 624]");
    }
    if (st.has_gauss != 0 && st.has_gauss != 1) {
      throw std::invalid_argument(
          "NumPyMT19937::set_state: has_gauss must be 0 or 1");
    }
    if (!std::isfinite(st.cached_gauss)) {
      throw std::invalid_argument(
          "NumPyMT19937::set_state: cached_gauss must be finite");
    }
    key_ = st.key;
    pos_ = st.pos;
    has_gauss_ = st.has_gauss;
    cached_gauss_ = st.cached_gauss;
  }

  /// @brief Capture a snapshot of the current MT19937 state.
  NumPyMT19937State get_state() const {
    NumPyMT19937State st;
    st.key = key_;
    st.pos = pos_;
    st.has_gauss = has_gauss_;
    st.cached_gauss = cached_gauss_;
    return st;
  }

  /// @brief Draw one tempered 32-bit unsigned integer.
  uint32_t next_uint32() {
    constexpr int kN = 624;
    constexpr int kM = 397;
    constexpr uint32_t kMatrixA = 0x9908b0dfu;
    constexpr uint32_t kUpperMask = 0x80000000u;
    constexpr uint32_t kLowerMask = 0x7fffffffu;

    if (pos_ == kN) {
      uint32_t y = 0;
      int i = 0;
      for (; i < kN - kM; ++i) {
        y = (key_[static_cast<size_t>(i)] & kUpperMask) |
            (key_[static_cast<size_t>(i + 1)] & kLowerMask);
        key_[static_cast<size_t>(i)] =
            key_[static_cast<size_t>(i + kM)] ^ (y >> 1) ^
            ((y & 1u) ? kMatrixA : 0u);
      }
      for (; i < kN - 1; ++i) {
        y = (key_[static_cast<size_t>(i)] & kUpperMask) |
            (key_[static_cast<size_t>(i + 1)] & kLowerMask);
        key_[static_cast<size_t>(i)] =
            key_[static_cast<size_t>(i + (kM - kN))] ^ (y >> 1) ^
            ((y & 1u) ? kMatrixA : 0u);
      }
      y = (key_[kN - 1] & kUpperMask) | (key_[0] & kLowerMask);
      key_[kN - 1] =
          key_[kM - 1] ^ (y >> 1) ^ ((y & 1u) ? kMatrixA : 0u);
      pos_ = 0;
    }

    uint32_t y = key_[static_cast<size_t>(pos_++)];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= (y >> 18);
    return y;
  }

  /// @brief Draw one IEEE-754 float64 in `[0, 1)` matching NumPy's `legacy_double`.
  double next_double() {
    const int32_t a = static_cast<int32_t>(next_uint32() >> 5);
    const int32_t b = static_cast<int32_t>(next_uint32() >> 6);
    return (static_cast<double>(a) * 67108864.0 + static_cast<double>(b)) /
           9007199254740992.0;
  }

  /// @brief Draw one standard normal float64 using NumPy's Marsaglia polar method.
  double next_gauss() {
    if (has_gauss_) {
      const double tmp = cached_gauss_;
      has_gauss_ = 0;
      cached_gauss_ = 0.0;
      return tmp;
    }
    double f = 0.0;
    double x1 = 0.0;
    double x2 = 0.0;
    double r2 = 0.0;
    do {
      x1 = 2.0 * next_double() - 1.0;
      x2 = 2.0 * next_double() - 1.0;
      r2 = x1 * x1 + x2 * x2;
    } while (r2 >= 1.0 || r2 == 0.0);
    f = std::sqrt(-2.0 * std::log(r2) / r2);
    cached_gauss_ = f * x1;
    has_gauss_ = 1;
    return f * x2;
  }

  /// @brief Fill @p out with @p n standard normal float64 draws.
  void fill_normals_f64(double *out, size_t n) {
    if (!out) return;
    for (size_t i = 0; i < n; ++i) {
      out[i] = next_gauss();
    }
  }

  /// @brief Fill @p out with @p n standard normal float32 draws (cast from float64).
  void fill_normals_f32(float *out, size_t n) {
    if (!out) return;
    for (size_t i = 0; i < n; ++i) {
      out[i] = static_cast<float>(next_gauss());
    }
  }

 private:
  std::array<uint32_t, 624> key_{};
  int pos_ = 624;
  int has_gauss_ = 0;
  double cached_gauss_ = 0.0;
};

/// @brief Serializable checkpoint state for @ref rng_engine.
/// @tparam W SIMD lane width in `{1, 4, 8, 16}`.
template <int W>
struct rng_state {
  static_assert(W == 1 || W == 4 || W == 8 || W == 16,
                "rng_state<W> supports W in {1, 4, 8, 16}");
  /// Per-lane 64-bit Philox keys.
  std::array<uint64_t, W> lane_keys{};
  /// Monotonic step counter.
  uint64_t step_counter = 0;
  /// Colored Ornstein-Uhlenbeck internal state when `ntau > 0`.
  std::vector<float> ou_state;
};

/// @brief Vectorized Philox4x32-10 + Fox-Vemuri colored OU noise engine.
/// @tparam W SIMD lane width in `{1, 4, 8, 16}`.
template <int W>
struct rng_engine {
  static_assert(W == 1 || W == 4 || W == 8 || W == 16,
                "rng_engine<W> supports W in {1, 4, 8, 16}");

  /// 64-bit Philox seed/key per SIMD lane.
  std::array<uint64_t, W> lane_keys{};
  /// Monotonic step counter advanced by `fill_step_noise`.
  uint64_t step_counter = 0;
  /// Subnetwork identifier folded into the Philox counter.
  uint32_t subnet_id = 0;
  /// Whether stochastic noise injection is active.
  bool enabled = false;

  /// Diffusion amplitude `gfun` (`sqrt(2 * nsig * dt)` for Additive noise):
  /// empty (unit scale), `(n_svar,)`, `(n_svar, n_node, W)`, or
  /// `(n_svar, n_node, n_modes, W)`.
  std::vector<float> gfun;

  /// Enables multiplicative diffusion `b(x) = mul_a * x + mul_b` when `x_state != nullptr`.
  bool is_multiplicative = false;
  /// Multiplicative slope coefficient.
  float mul_a = 1.0f;
  /// Multiplicative offset coefficient.
  float mul_b = 0.0f;

  /// Colored OU noise state `(n_svar, n_node, n_modes, W)` when `ntau > 0`.
  std::vector<float> ou_state;
  /// Colored OU correlation time (ms); `0` selects white noise.
  float ntau = 0.0f;
  /// Subnetwork integration step size `dt` (ms).
  float dt = 0.001f;

  /// @brief Assign the same 64-bit @p seed to all @p W SIMD lanes.
  void set_uniform_seed(uint64_t seed) {
    for (int w = 0; w < W; w++) lane_keys[w] = seed;
  }

  /// @brief Assign independent per-lane seeds (clamping to the last seed if `count < W`).
  void set_lane_seeds(const uint64_t *seeds, size_t count) {
    if (!seeds || count == 0) return;
    for (int w = 0; w < W; w++) {
      lane_keys[w] = (static_cast<size_t>(w) < count) ? seeds[w] : seeds[count - 1];
    }
  }

  /// @brief Export current keys, counter, and OU state into a @ref rng_state.
  rng_state<W> export_state() const {
    return rng_state<W>{lane_keys, step_counter, ou_state};
  }

  /// @brief Restore keys, counter, and OU state from @p st.
  void import_state(const rng_state<W> &st) {
    lane_keys = st.lane_keys;
    step_counter = st.step_counter;
    ou_state = st.ou_state;
  }

  /// @brief Fill @p out of shape `(n_svar, n_node, n_modes, W)` with deterministic
  ///        noise at step @p step_idx, invariant to chunking, threads, and @p W.
  void fill_step_noise(float *out, int n_svar, int n_node, int n_modes,
                       uint64_t step_idx, const float *x_state = nullptr) {
    if (!out || n_svar <= 0 || n_node <= 0 || n_modes <= 0) return;

    const size_t n_elem =
        static_cast<size_t>(n_svar) * n_node * n_modes;

    // 1. Generate raw N(0, 1) draws into `out`.
    fill_raw_normals(out, n_elem, step_idx);

    // 2. Optional colored OU update (Fox-Vemuri exact transition).
    if (ntau > 0.0f && dt > 0.0f) {
      const size_t total = n_elem * static_cast<size_t>(W);
      if (ou_state.size() != total) {
        ou_state.resize(total);
        fill_raw_normals(ou_state.data(), n_elem, ~uint64_t{0});
      }
      const double E =
          std::exp(-static_cast<double>(dt) / static_cast<double>(ntau));
      const double sqrt_1_E2 = std::sqrt(std::max(0.0, 1.0 - E * E));
      const double out_scale =
          std::sqrt(0.5 * static_cast<double>(dt) / static_cast<double>(ntau));

      for (size_t e = 0; e < n_elem; e++) {
        float *o = out + e * static_cast<size_t>(W);
        float *eta_p = ou_state.data() + e * static_cast<size_t>(W);
        #pragma omp simd
        for (int w = 0; w < W; w++) {
          const double eta = static_cast<double>(eta_p[w]) * E +
                             sqrt_1_E2 * static_cast<double>(o[w]);
          eta_p[w] = static_cast<float>(eta);
          o[w] = static_cast<float>(out_scale * eta);
        }
      }
    }

    // 3. Apply gfun diffusion scale.
    const size_t gs = gfun.size();
    if (gs == static_cast<size_t>(n_svar)) {
      const size_t stride_sv = static_cast<size_t>(n_node) * n_modes;
      for (int sv = 0; sv < n_svar; sv++) {
        const float g = gfun[static_cast<size_t>(sv)];
        float *base = out + static_cast<size_t>(sv) * stride_sv * W;
        const size_t n = stride_sv * static_cast<size_t>(W);
        #pragma omp simd
        for (size_t k = 0; k < n; k++) {
          base[k] *= g;
        }
      }
    } else if (gs == static_cast<size_t>(n_svar) * n_node * static_cast<size_t>(W)) {
      for (int sv = 0; sv < n_svar; sv++) {
        for (int j = 0; j < n_node; j++) {
          const float *g =
              gfun.data() + (static_cast<size_t>(sv) * n_node + j) * W;
          for (int m = 0; m < n_modes; m++) {
            float *dst =
                out + ((static_cast<size_t>(sv) * n_node + j) * n_modes + m) * W;
            #pragma omp simd
            for (int w = 0; w < W; w++) {
              dst[w] *= g[w];
            }
          }
        }
      }
    } else if (gs == n_elem * static_cast<size_t>(W)) {
      const size_t total = n_elem * static_cast<size_t>(W);
      #pragma omp simd
      for (size_t k = 0; k < total; k++) {
        out[k] *= gfun[k];
      }
    }

    // 4. Optional multiplicative state scaling: b(x) = mul_a * x + mul_b.
    if (is_multiplicative && x_state != nullptr) {
      const size_t total = n_elem * static_cast<size_t>(W);
      const float a = mul_a;
      const float b = mul_b;
      #pragma omp simd
      for (size_t k = 0; k < total; k++) {
        out[k] *= (a * x_state[k] + b);
      }
    }

    if (step_idx != ~uint64_t{0}) {
      step_counter = step_idx + 1;
    }
  }

  /// @brief Convenience wrapper calling @ref fill_step_noise with `step_counter`.
  void fill_next_step_noise(float *out, int n_svar, int n_node, int n_modes,
                            const float *x_state = nullptr) {
    fill_step_noise(out, n_svar, n_node, n_modes, step_counter, x_state);
  }

 private:
  void fill_raw_normals(float *dst, size_t n_elem, uint64_t step_idx) const {
    bool all_same_key = true;
    for (int w = 1; w < W; w++) {
      if (lane_keys[w] != lane_keys[0]) {
        all_same_key = false;
        break;
      }
    }

    const uint32_t c0 = static_cast<uint32_t>(step_idx & 0xFFFFFFFFull);
    const uint32_t c1 = static_cast<uint32_t>(step_idx >> 32);
    const uint32_t c3 = subnet_id;
    const size_t full_blocks = n_elem / 4;
    const size_t tail = n_elem % 4;

    if (all_same_key) {
      const std::array<uint32_t, 2> key = {
          static_cast<uint32_t>(lane_keys[0] & 0xFFFFFFFFull),
          static_cast<uint32_t>(lane_keys[0] >> 32)};
      for (size_t blk = 0; blk < full_blocks; blk++) {
        const std::array<uint32_t, 4> ctr = {
            c0, c1, static_cast<uint32_t>(blk), c3};
        const auto z = philox4x32_normals(ctr, key);
        const size_t base = blk * 4;
        for (int q = 0; q < 4; q++) {
          float *p = dst + (base + static_cast<size_t>(q)) * W;
          const float zq = z[static_cast<size_t>(q)];
          #pragma omp simd
          for (int w = 0; w < W; w++) p[w] = zq;
        }
      }
      if (tail > 0) {
        const std::array<uint32_t, 4> ctr = {
            c0, c1, static_cast<uint32_t>(full_blocks), c3};
        const auto z = philox4x32_normals(ctr, key);
        const size_t base = full_blocks * 4;
        for (size_t q = 0; q < tail; q++) {
          float *p = dst + (base + q) * W;
          const float zq = z[q];
          #pragma omp simd
          for (int w = 0; w < W; w++) p[w] = zq;
        }
      }
      return;
    }

    // Per-lane independent keys: vectorize across W lanes.
    std::array<uint32_t, W> k0{}, k1{};
    for (int w = 0; w < W; w++) {
      k0[w] = static_cast<uint32_t>(lane_keys[w] & 0xFFFFFFFFull);
      k1[w] = static_cast<uint32_t>(lane_keys[w] >> 32);
    }

    for (size_t blk = 0; blk < full_blocks; blk++) {
      const uint32_t c2 = static_cast<uint32_t>(blk);
      const size_t base = blk * 4;
      float *p0 = dst + (base + 0) * W;
      float *p1 = dst + (base + 1) * W;
      float *p2 = dst + (base + 2) * W;
      float *p3 = dst + (base + 3) * W;
      for (int w = 0; w < W; w++) {
        const auto z = philox4x32_normals({c0, c1, c2, c3}, {k0[w], k1[w]});
        p0[w] = z[0];
        p1[w] = z[1];
        p2[w] = z[2];
        p3[w] = z[3];
      }
    }
    if (tail > 0) {
      const uint32_t c2 = static_cast<uint32_t>(full_blocks);
      const size_t base = full_blocks * 4;
      std::array<float, W> z0{}, z1{}, z2{};
      for (int w = 0; w < W; w++) {
        const auto z = philox4x32_normals({c0, c1, c2, c3}, {k0[w], k1[w]});
        z0[w] = z[0];
        z1[w] = z[1];
        z2[w] = z[2];
      }
      if (tail >= 1) {
        float *p0 = dst + (base + 0) * W;
        #pragma omp simd
        for (int w = 0; w < W; w++) p0[w] = z0[w];
      }
      if (tail >= 2) {
        float *p1 = dst + (base + 1) * W;
        #pragma omp simd
        for (int w = 0; w < W; w++) p1[w] = z1[w];
      }
      if (tail >= 3) {
        float *p2 = dst + (base + 2) * W;
        #pragma omp simd
        for (int w = 0; w < W; w++) p2[w] = z2[w];
      }
    }
  }
};

/// @}

}  // namespace tvb
