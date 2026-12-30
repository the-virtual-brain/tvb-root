// Standalone pure-C++17 unit tests for TVB C++ backend core headers.
// Zero Python / nanobind / external test-framework dependencies.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "tvb/core/compensated_math.hpp"
#include "tvb/core/tvb_abi.hpp"
#include "tvb/core/tvb_dual.hpp"
#include "tvb/core/tvb_isa_probe.hpp"
#include "tvb/core/tvb_linalg.hpp"
#include "tvb/core/tvb_rng.hpp"
#include "tvb/models/expr_vm.hpp"
#include "tvb/models/tvb_equations.hpp"
#include "tvb/models/tvb_model_configure.hpp"
#include "tvb/models/tvb_model_node_ad.hpp"
#include "tvb/models/tvb_model_registry.hpp"
#include "tvb/sim/tvb_balloon_windkessel.hpp"
#include "tvb/sim/tvb_feature_registry.hpp"
#include "tvb/sim/tvb_features.hpp"
#include "tvb/sim/tvb_stim.hpp"
#include "tvb/fit/tvb_priors.hpp"

// ---------------------------------------------------------------------------
// Minimal self-contained test runner (~35 lines)
// ---------------------------------------------------------------------------
namespace {

struct TestCase {
  const char *name;
  void (*fn)();
};

std::vector<TestCase> &registry() {
  static std::vector<TestCase> r;
  return r;
}

int g_failures = 0;

struct TestRegistrar {
  TestRegistrar(const char *name, void (*fn)()) {
    registry().push_back({name, fn});
  }
};

void record_failure(const char *expr, const char *file, int line) {
  std::cerr << "  FAIL " << file << ":" << line << ": " << expr << "\n";
  ++g_failures;
}

#define CHECK(cond)                                             \
  do {                                                          \
    if (!(cond)) record_failure(#cond, __FILE__, __LINE__);     \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                             \
  do {                                                                    \
    const double _va = static_cast<double>(a);                            \
    const double _vb = static_cast<double>(b);                            \
    if (!(std::isfinite(_va) && std::isfinite(_vb) &&                     \
          std::fabs(_va - _vb) <= (tol))) {                               \
      std::cerr << "  FAIL " << __FILE__ << ":" << __LINE__ << ": "       \
                << #a << " (" << _va << ") != " << #b << " (" << _vb      \
                << ") within " << (tol) << "\n";                          \
      ++g_failures;                                                       \
    }                                                                     \
  } while (0)

#define CHECK_THROWS(expr, ExcType)                                       \
  do {                                                                    \
    bool _caught = false;                                                 \
    try {                                                                 \
      (void)(expr);                                                       \
    } catch (const ExcType &) {                                           \
      _caught = true;                                                     \
    } catch (const std::exception &e) {                                   \
      std::cerr << "  FAIL " << __FILE__ << ":" << __LINE__ << ": "       \
                << #expr << " threw unexpected exception: " << e.what()   \
                << "\n";                                                  \
      ++g_failures;                                                       \
      _caught = true;                                                     \
    }                                                                     \
    if (!_caught) {                                                       \
      record_failure("expected throw " #ExcType " from " #expr, __FILE__, \
                     __LINE__);                                           \
    }                                                                     \
  } while (0)

#define TEST(name)                                      \
  static void test_##name();                            \
  static TestRegistrar reg_##name(#name, &test_##name); \
  static void test_##name()

inline bool float_bit_equal(float a, float b) {
  uint32_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(float));
  std::memcpy(&ub, &b, sizeof(float));
  return ua == ub;
}

inline bool double_bit_equal(double a, double b) {
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(double));
  std::memcpy(&ub, &b, sizeof(double));
  return ua == ub;
}

// ---------------------------------------------------------------------------
// 1. ABI & multi-ISA probe tests
// ---------------------------------------------------------------------------
TEST(abi_and_isa_probe) {
  const char *isa = tvb::active_isa_name();
  CHECK(isa != nullptr);
  const std::string s(isa);
  CHECK(!s.empty());
  CHECK(s == "avx2" || s == "sse42" || s == "sse2" ||
        s == "neon" || s == "wasm128" || s == "generic");
#if defined(__EMSCRIPTEN__)
  CHECK(s == "wasm128");
#endif

  constexpr int N = 257;
  std::vector<float> a(N), b(N);
  float ref = 0.0f;
  for (int i = 0; i < N; ++i) {
    a[i] = static_cast<float>(i - 128) * 0.015625f;
    b[i] = static_cast<float>((i % 17) - 8) * 0.125f;
    float prod = a[i] * b[i];
    ref += prod;
  }

  const float got = tvb::isa_dot_probe_dispatch(a.data(), b.data(), N);
  CHECK(std::isfinite(got));
  CHECK(float_bit_equal(got, ref));

#ifdef TVB_MULTI_ISA_X86
  if (tvb::hardware_supports_sse42()) {
    const float v_sse = tvb::isa_dot_probe_sse42(a.data(), b.data(), N);
    CHECK(float_bit_equal(v_sse, ref));
    if (tvb::hardware_supports_avx2()) {
      const float v_avx = tvb::isa_dot_probe_avx2(a.data(), b.data(), N);
      CHECK(float_bit_equal(v_sse, v_avx));
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// 2. Balloon-Windkessel ODE tests
// ---------------------------------------------------------------------------
TEST(balloon_windkessel_rest_impulse_and_nonfinite) {
  namespace bw = tvb::balloon_windkessel;

  // Rest equilibrium: zero drive stays at (0, 1, 1, 1) and dS/S == 0.
  {
    bw::State st{};
    double bold_sum = 0.0;
    for (int step = 0; step < 50; ++step) {
      const auto rc = bw::advance_10ms(st, bw::kNominalParameters, 0.0, 2, bold_sum);
      CHECK(rc == bw::AdvanceResult::ok);
    }
    CHECK_NEAR(st.signal, 0.0, 1e-15);
    CHECK_NEAR(st.inflow, 1.0, 1e-15);
    CHECK_NEAR(st.volume, 1.0, 1e-15);
    CHECK_NEAR(st.deoxy, 1.0, 1e-15);
    CHECK_NEAR(bold_sum, 0.0, 1e-15);
  }

  // Positive impulse response: finite, rises positive, then undershoots negative.
  {
    bw::State st{};
    double max_bold = -1e9;
    double min_bold = 1e9;
    bool saw_positive = false;
    bool saw_undershoot_after_peak = false;

    for (int step = 0; step < 2500; ++step) {
      const double drive = (step < 50) ? 0.5 : 0.0;  // 500 ms pulse, 24.5 s decay
      double step_sum = 0.0;
      const auto rc = bw::advance_10ms(st, bw::kNominalParameters, drive, 2, step_sum);
      CHECK(rc == bw::AdvanceResult::ok);
      const double bold = 0.5 * step_sum;
      CHECK(std::isfinite(bold));
      if (bold > max_bold) max_bold = bold;
      if (bold < min_bold) min_bold = bold;
      if (bold > 1e-4) saw_positive = true;
      if (saw_positive && bold < -1e-5) saw_undershoot_after_peak = true;
    }
    CHECK(max_bold > 1e-3);
    CHECK(min_bold < -1e-5);
    CHECK(saw_positive);
    CHECK(saw_undershoot_after_peak);
  }

  // Non-finite drive and invalid substeps rejected cleanly without mutation.
  {
    bw::State st{0.1, 1.05, 1.02, 0.98};
    const bw::State before = st;
    double bold_sum = 0.25;
    const double bad_drives[] = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
    };
    for (double d : bad_drives) {
      CHECK(bw::advance_10ms(st, bw::kNominalParameters, d, 2, bold_sum) ==
            bw::AdvanceResult::invalid_input);
      CHECK(st.signal == before.signal && st.inflow == before.inflow &&
            st.volume == before.volume && st.deoxy == before.deoxy);
      CHECK(bold_sum == 0.25);
    }
    CHECK(bw::advance_10ms(st, bw::kNominalParameters, 0.0, 0, bold_sum) ==
          bw::AdvanceResult::invalid_input);
  }
}

// ---------------------------------------------------------------------------
// 3. Philox4x32-10 PRNG & colored OU noise tests
// ---------------------------------------------------------------------------
TEST(rng_philox_determinism_lanes_ou_and_width_invariance) {
  // Low-level determinism & distinct keys.
  const auto r1 = tvb::philox4x32_10({1u, 2u, 3u, 4u}, {0x12345678u, 0x9ABCDEF0u});
  const auto r2 = tvb::philox4x32_10({1u, 2u, 3u, 4u}, {0x12345678u, 0x9ABCDEF0u});
  const auto r3 = tvb::philox4x32_10({1u, 2u, 3u, 4u}, {0x12345679u, 0x9ABCDEF0u});
  CHECK(r1 == r2);
  CHECK(r1 != r3);

  // Distinct lane keys produce distinct streams.
  constexpr int n_svar = 2, n_node = 5, n_modes = 1;
  constexpr size_t n_elem = n_svar * n_node * n_modes;
  const uint64_t keys[4] = {101ull, 202ull, 303ull, 404ull};

  tvb::rng_engine<4> rng4;
  rng4.enabled = true;
  rng4.subnet_id = 3;
  rng4.set_lane_seeds(keys, 4);

  std::vector<float> out4_a(n_elem * 4, 0.0f);
  std::vector<float> out4_b(n_elem * 4, 0.0f);
  rng4.fill_step_noise(out4_a.data(), n_svar, n_node, n_modes, 7);
  rng4.fill_step_noise(out4_b.data(), n_svar, n_node, n_modes, 7);
  CHECK(out4_a == out4_b);

  for (int w1 = 0; w1 < 4; ++w1) {
    for (int w2 = w1 + 1; w2 < 4; ++w2) {
      bool any_diff = false;
      for (size_t e = 0; e < n_elem; ++e) {
        if (!float_bit_equal(out4_a[e * 4 + w1], out4_a[e * 4 + w2])) {
          any_diff = true;
          break;
        }
      }
      CHECK(any_diff);
    }
  }

  // W=1 vs W=4 lane-0 bit-exactness (white noise).
  tvb::rng_engine<1> rng1;
  rng1.enabled = true;
  rng1.subnet_id = 3;
  rng1.set_uniform_seed(keys[0]);

  std::vector<float> out1(n_elem, 0.0f);
  rng1.fill_step_noise(out1.data(), n_svar, n_node, n_modes, 7);
  for (size_t e = 0; e < n_elem; ++e) {
    CHECK(float_bit_equal(out1[e], out4_a[e * 4 + 0]));
  }

  // Colored OU noise: persistence (export/import), W=1 vs W=4 lane-0 exactness,
  // and stationary variance sanity.
  tvb::rng_engine<4> ou4_cont;
  ou4_cont.enabled = true;
  ou4_cont.subnet_id = 1;
  ou4_cont.ntau = 0.1f;
  ou4_cont.dt = 0.01f;
  ou4_cont.set_lane_seeds(keys, 4);

  tvb::rng_engine<1> ou1;
  ou1.enabled = true;
  ou1.subnet_id = 1;
  ou1.ntau = 0.1f;
  ou1.dt = 0.01f;
  ou1.set_uniform_seed(keys[0]);

  std::vector<float> buf4(n_elem * 4, 0.0f);
  std::vector<float> buf1(n_elem, 0.0f);
  for (uint64_t step = 0; step < 25; ++step) {
    ou4_cont.fill_next_step_noise(buf4.data(), n_svar, n_node, n_modes);
    ou1.fill_next_step_noise(buf1.data(), n_svar, n_node, n_modes);
    for (size_t e = 0; e < n_elem; ++e) {
      CHECK(float_bit_equal(buf1[e], buf4[e * 4 + 0]));
    }
  }

  // Snapshot and restore mid-stream must match uninterrupted continuation bit-for-bit.
  const auto snap = ou4_cont.export_state();
  tvb::rng_engine<4> ou4_resumed;
  ou4_resumed.enabled = true;
  ou4_resumed.subnet_id = 1;
  ou4_resumed.ntau = 0.1f;
  ou4_resumed.dt = 0.01f;
  ou4_resumed.import_state(snap);

  std::vector<float> buf4_res(n_elem * 4, 0.0f);
  for (int k = 0; k < 20; ++k) {
    ou4_cont.fill_next_step_noise(buf4.data(), n_svar, n_node, n_modes);
    ou4_resumed.fill_next_step_noise(buf4_res.data(), n_svar, n_node, n_modes);
    CHECK(buf4 == buf4_res);
  }

  // Variance sanity over 4000 OU steps: eta ~ N(0, 1), out = sqrt(0.5*dt/ntau) * eta.
  double sum = 0.0, sum_sq = 0.0;
  int count = 0;
  for (int k = 0; k < 4000; ++k) {
    ou4_cont.fill_next_step_noise(buf4.data(), n_svar, n_node, n_modes);
    for (float v : ou4_cont.ou_state) {
      sum += static_cast<double>(v);
      sum_sq += static_cast<double>(v) * static_cast<double>(v);
      ++count;
    }
  }
  const double mean = sum / static_cast<double>(count);
  const double var = sum_sq / static_cast<double>(count) - mean * mean;
  CHECK(std::fabs(mean) < 0.08);
  CHECK(var > 0.75 && var < 1.25);
}

// ---------------------------------------------------------------------------
// 4. Stimulus engine exactness & ASan-exercised OOB bounds checks
// ---------------------------------------------------------------------------
TEST(stim_sinusoid_pulsetrain_and_oob_safety) {
  // Analytic STIM_SINUSOID exactness + apply_step accumulation.
  {
    tvb::stim_spec<4> st;
    st.subnet_idx = 0;
    st.target_cvars = {0};
    st.n_node = 3;
    st.spatial = {1.0f, -2.0f, 0.5f};
    st.eq_kind = tvb::STIM_SINUSOID;
    st.eq_params[0] = 2.5;   // amp
    st.eq_params[1] = 0.05;  // frequency (cycles/ms)
    st.scale = 2.0f;
    st.lane_scale = {1.0f, 2.0f, 3.0f, 4.0f};

    const double t_ms = 5.0;  // 2*pi*0.05*5 = pi/2 -> sin = 1.0
    const double expected_t = 2.5 * std::sin(6.283185307179586 * 0.05 * t_ms);
    CHECK_NEAR(st.evaluate_temporal(t_ms), expected_t, 1e-12);

    constexpr int n_cvar = 2, sub_n_node = 3, n_modes = 2, W = 4;
    std::vector<float> sub_c(n_cvar * sub_n_node * n_modes * W, 0.0f);
    st.apply_step(sub_c.data(), n_cvar, sub_n_node, n_modes, 1, t_ms);

    for (int j = 0; j < sub_n_node; ++j) {
      for (int m = 0; m < n_modes; ++m) {
        for (int w = 0; w < W; ++w) {
          const float want = st.spatial[j] *
              static_cast<float>(expected_t * st.scale * st.lane_scale[w]);
          const size_t idx0 = ((0 * sub_n_node + j) * n_modes + m) * W + w;
          const size_t idx1 = ((1 * sub_n_node + j) * n_modes + m) * W + w;
          CHECK_NEAR(sub_c[idx0], want, 1e-5);
          CHECK(sub_c[idx1] == 0.0f);
        }
      }
    }
  }

  // Analytic STIM_PULSETRAIN exactness.
  {
    tvb::stim_spec<1> pt;
    pt.eq_kind = tvb::STIM_PULSETRAIN;
    pt.eq_params[0] = 10.0;  // T
    pt.eq_params[1] = 3.0;   // tau
    pt.eq_params[2] = 4.25;  // amp
    pt.eq_params[3] = 5.0;   // onset

    CHECK(pt.evaluate_temporal(4.9) == 0.0);
    CHECK(pt.evaluate_temporal(5.0) == 0.0);
    CHECK(pt.evaluate_temporal(5.1) == 4.25);
    CHECK(pt.evaluate_temporal(7.9) == 4.25);
    CHECK(pt.evaluate_temporal(8.1) == 0.0);
    CHECK(pt.evaluate_temporal(15.5) == 4.25);
    CHECK(pt.evaluate_temporal(18.5) == 0.0);
  }

  // OOB cv >= n_cvar, cv < 0, and n_node > sub_n_node safely ignored (ASan!).
  {
    constexpr int n_cvar = 1, sub_n_node = 3, n_modes = 1, W = 4;
    std::vector<float> sub_c(n_cvar * sub_n_node * n_modes * W, 1.25f);
    const std::vector<float> expected = sub_c;

    tvb::stim_spec<4> oob_cv;
    oob_cv.n_node = sub_n_node;
    oob_cv.target_cvars = {-1, n_cvar, n_cvar + 5};
    oob_cv.spatial.assign(sub_n_node, 3.0f);
    oob_cv.eq_kind = tvb::STIM_LINEAR;
    oob_cv.eq_params[0] = 0.0;
    oob_cv.eq_params[1] = 2.0;
    oob_cv.apply_step(sub_c.data(), n_cvar, sub_n_node, n_modes, 1, 1.0);
    CHECK(sub_c == expected);

    // Same with lane_varying = true
    oob_cv.lane_varying = true;
    oob_cv.spatial.assign(sub_n_node * W, 3.0f);
    oob_cv.apply_step(sub_c.data(), n_cvar, sub_n_node, n_modes, 1, 1.0);
    CHECK(sub_c == expected);

    // OOB n_node > sub_n_node safely ignored without writing past sub_c
    tvb::stim_spec<4> oob_node;
    oob_node.n_node = sub_n_node + 4;
    oob_node.target_cvars = {0};
    oob_node.spatial.assign(oob_node.n_node, 7.0f);
    oob_node.eq_kind = tvb::STIM_LINEAR;
    oob_node.eq_params[0] = 0.0;
    oob_node.eq_params[1] = 2.0;
    oob_node.apply_step(sub_c.data(), n_cvar, sub_n_node, n_modes, 1, 1.0);
    CHECK(sub_c == expected);
  }
}

// ---------------------------------------------------------------------------
// 5. Tier-1 & Tier-2 features + nonfinite isolation tests
// ---------------------------------------------------------------------------
TEST(features_tier1_tier2_and_nonfinite_isolation) {
  // Tier-1 OnlineFeatureAccum<4> with 1 NaN-contaminated lane and 3 clean lanes.
  {
    tvb::OnlineFeatureAccum<4> acc;
    acc.reset(/*n_voi=*/1, /*n_node=*/1, /*dt_sample=*/1.0);

    // Lane 0: [1, 2, 3, 4] -> mean=2.5, var=1.25, std=sqrt(1.25), min=1, max=4, rms=sqrt(7.5)
    // Lane 1: [2, NaN, 2, 2] -> NaN everywhere (must not poison lanes 0, 2, 3!)
    // Lane 2: [-2, 0, 2, 4] -> mean=1.0, var=5.0, min=-2, max=4, rms=sqrt(6.0)
    // Lane 3: [5, 5, 5, 5] -> mean=5.0, var=0.0, std=0.0, min=5, max=5, rms=5.0
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float rows[4][4] = {
        {1.0f, 2.0f, -2.0f, 5.0f},
        {2.0f, nan_f, 0.0f, 5.0f},
        {3.0f, 2.0f, 2.0f, 5.0f},
        {4.0f, 2.0f, 4.0f, 5.0f},
    };
    for (int t = 0; t < 4; ++t) acc.update(rows[t]);

    double mean[4], var[4], std_v[4], mn[4], mx[4], rms[4];
    acc.finalize_into("mean", mean);
    acc.finalize_into("var", var);
    acc.finalize_into("std", std_v);
    acc.finalize_into("min", mn);
    acc.finalize_into("max", mx);
    acc.finalize_into("rms", rms);

    // Lane 0
    CHECK_NEAR(mean[0], 2.5, 1e-12);
    CHECK_NEAR(var[0], 1.25, 1e-12);
    CHECK_NEAR(std_v[0], std::sqrt(1.25), 1e-12);
    CHECK_NEAR(mn[0], 1.0, 1e-12);
    CHECK_NEAR(mx[0], 4.0, 1e-12);
    CHECK_NEAR(rms[0], std::sqrt(7.5), 1e-12);

    // Lane 1 (nonfinite isolated)
    CHECK(std::isnan(mean[1]));
    CHECK(std::isnan(var[1]));
    CHECK(std::isnan(std_v[1]));
    CHECK(std::isnan(mn[1]));
    CHECK(std::isnan(mx[1]));
    CHECK(std::isnan(rms[1]));

    // Lane 2 & Lane 3 unaffected by Lane 1's NaN
    CHECK_NEAR(mean[2], 1.0, 1e-12);
    CHECK_NEAR(var[2], 5.0, 1e-12);
    CHECK_NEAR(mn[2], -2.0, 1e-12);
    CHECK_NEAR(mx[2], 4.0, 1e-12);
    CHECK_NEAR(rms[2], std::sqrt(6.0), 1e-12);

    CHECK_NEAR(mean[3], 5.0, 1e-12);
    CHECK_NEAR(var[3], 0.0, 1e-12);
    CHECK_NEAR(std_v[3], 0.0, 1e-12);
    CHECK_NEAR(mn[3], 5.0, 1e-12);
    CHECK_NEAR(mx[3], 5.0, 1e-12);
    CHECK_NEAR(rms[3], 5.0, 1e-12);
  }

  // Tier-2 compute_batch_features: median, iqr, entropy, spectrum_stats + NaN isolation.
  {
    constexpr int n_series = 3;
    constexpr int n_time = 512;
    const double fs = 100.0;
    const double f0 = 12.5;  // exact bin: 12.5 / (100/256) = 32
    std::vector<double> ts(n_series * n_time, 0.0);

    // Series 0: pure 12.5 Hz sine wave
    for (int t = 0; t < n_time; ++t) {
      ts[0 * n_time + t] = std::sin(2.0 * TVB_M_PI * f0 * static_cast<double>(t) / fs);
    }
    // Series 1: NaN-contaminated series
    for (int t = 0; t < n_time; ++t) {
      ts[1 * n_time + t] = static_cast<double>(t);
    }
    ts[1 * n_time + 100] = std::numeric_limits<double>::quiet_NaN();
    // Series 2: linear ramp 0 .. n_time-1 -> median = 255.5, iqr = 255.5
    for (int t = 0; t < n_time; ++t) {
      ts[2 * n_time + t] = static_cast<double>(t);
    }

    const std::vector<std::string> names = {
        "mean", "median", "iqr", "entropy", "spectrum_stats"};
    const auto outs = tvb::compute_batch_features(ts.data(), n_series, n_time, fs, names);
    CHECK(outs.size() == names.size());

    // outs[0] = mean
    CHECK_NEAR(outs[0].data[0], 0.0, 1e-10);
    CHECK(std::isnan(outs[0].data[1]));
    CHECK_NEAR(outs[0].data[2], 255.5, 1e-12);

    // outs[1] = median
    CHECK_NEAR(outs[1].data[0], 0.0, 1e-10);
    CHECK(std::isnan(outs[1].data[1]));
    CHECK_NEAR(outs[1].data[2], 255.5, 1e-12);

    // outs[2] = iqr (for 0..511: Q75 - Q25 = 0.5 * 511 = 255.5)
    CHECK(outs[2].data[0] > 1.0 && outs[2].data[0] < 1.5);
    CHECK(std::isnan(outs[2].data[1]));
    CHECK_NEAR(outs[2].data[2], 255.5, 1e-12);

    // outs[3] = entropy (12.5 Hz at 100 Hz lands in 5-6 bins -> H in [1.4, 2.0];
    // linear ramp across 20 bins -> H ~= log(20) ~= 2.9957)
    CHECK(outs[3].data[0] > 1.4 && outs[3].data[0] < 2.0 && std::isfinite(outs[3].data[0]));
    CHECK(std::isnan(outs[3].data[1]));
    CHECK_NEAR(outs[3].data[2], std::log(20.0), 0.05);

    // outs[4] = spectrum_stats: layout (3, n_series) -> [centroid, peak_freq, total_power]
    CHECK(outs[4].n_components == 3);
    CHECK_NEAR(outs[4].data[0 * n_series + 0], f0, 0.5);   // centroid near 12.5 Hz
    CHECK_NEAR(outs[4].data[1 * n_series + 0], f0, 1e-9);  // exact peak bin 12.5 Hz
    CHECK(outs[4].data[2 * n_series + 0] > 0.0);           // positive total power

    CHECK(std::isnan(outs[4].data[0 * n_series + 1]));
    CHECK(std::isnan(outs[4].data[1 * n_series + 1]));
    CHECK(std::isnan(outs[4].data[2 * n_series + 1]));

    CHECK(std::isfinite(outs[4].data[0 * n_series + 2]));
    CHECK(std::isfinite(outs[4].data[1 * n_series + 2]));
    CHECK(outs[4].data[2 * n_series + 2] > 0.0);
  }
}

// ---------------------------------------------------------------------------
// 6. NumPyMT19937 bit-for-bit parity, state round-trip, OU & Philox subnet key
// ---------------------------------------------------------------------------
TEST(numpy_mt19937_golden_state_ou_and_philox_subnet) {
  // 6a. Initial state for seed(42) matches np.random.RandomState(42).get_state().
  {
    tvb::NumPyMT19937 mt(42u);
    const auto st = mt.get_state();
    CHECK(st.pos == 624);
    CHECK(st.has_gauss == 0);
    CHECK(st.cached_gauss == 0.0);
    CHECK(st.key[0] == 42u);
    CHECK(st.key[1] == 3107752595u);
    CHECK(st.key[2] == 1895908407u);
    CHECK(st.key[3] == 3900362577u);
    CHECK(st.key[4] == 3030691166u);
    CHECK(st.key[621] == 1329389532u);
    CHECK(st.key[622] == 836540831u);
    CHECK(st.key[623] == 26719530u);
  }

  // 6b. Raw uint32 words match np.random.RandomState(42) bit-for-bit.
  {
    tvb::NumPyMT19937 mt(42u);
    const uint32_t expected_u32[8] = {
        0x5fe1dc66u, 0xcbea3db3u, 0xf362035cu, 0x2ef5950eu,
        0xbb63f46au, 0xc799d447u, 0x9941aebcu, 0x98cb2c14u,
    };
    for (int i = 0; i < 8; ++i) {
      CHECK(mt.next_uint32() == expected_u32[i]);
    }
    CHECK(mt.get_state().pos == 8);
  }

  // 6c. legacy_double matches np.random.RandomState(42).random_sample(6) bit-for-bit.
  {
    tvb::NumPyMT19937 mt(42u);
    const double expected_d[6] = {
        0x1.7f8771e5f51ecp-2, 0x1.e6c4068bbd654p-1, 0x1.76c7e8f1e6751p-1,
        0x1.32835d6632cb0p-1, 0x1.3f86b37222184p-3, 0x1.3f7a0e1997f4cp-3,
    };
    for (int i = 0; i < 6; ++i) {
      CHECK(double_bit_equal(mt.next_double(), expected_d[i]));
    }
    CHECK(mt.get_state().pos == 12);
  }

  // 6d. Odd normal(size=7) draws + cached_gauss + get_state/set_state round-trip.
  {
    tvb::NumPyMT19937 mt(42u);
    double n7[7] = {};
    mt.fill_normals_f64(n7, 7);
    const double expected_n7[7] = {
        0x1.fca2a28a9307cp-2,  -0x1.1b2a505de052ap-3, 0x1.4b9dd50245e68p-1,
        0x1.85e548e01aa2bp+0,  -0x1.df8bcdf57a640p-3, -0x1.df8332670db3bp-3,
        0x1.94474a8407408p+0,
    };
    for (int i = 0; i < 7; ++i) {
      CHECK(double_bit_equal(n7[i], expected_n7[i]));
    }

    const auto snap = mt.get_state();
    CHECK(snap.pos == 20);
    CHECK(snap.has_gauss == 1);
    CHECK(double_bit_equal(snap.cached_gauss, 0x1.88ed346f0d7f3p-1));

    // Restore into a differently seeded generator and verify next 3 draws.
    tvb::NumPyMT19937 restored(999u);
    restored.set_state(snap);
    CHECK(restored.get_state() == snap);

    double next3_orig[3] = {};
    double next3_rest[3] = {};
    mt.fill_normals_f64(next3_orig, 3);
    restored.fill_normals_f64(next3_rest, 3);
    const double expected_next3[3] = {
        0x1.88ed346f0d7f3p-1, -0x1.e0bde4b799e8bp-2, 0x1.15ca6e16a2d7dp-1,
    };
    for (int i = 0; i < 3; ++i) {
      CHECK(double_bit_equal(next3_orig[i], expected_next3[i]));
      CHECK(double_bit_equal(next3_rest[i], expected_next3[i]));
    }
    const auto st2 = restored.get_state();
    CHECK(st2.pos == 28);
    CHECK(st2.has_gauss == 0);
    CHECK(st2.cached_gauss == 0.0);

    // fill_normals_f32 matches static_cast<float>(fill_normals_f64).
    tvb::NumPyMT19937 mt_f32(42u);
    float f7[7] = {};
    mt_f32.fill_normals_f32(f7, 7);
    for (int i = 0; i < 7; ++i) {
      CHECK(float_bit_equal(f7[i], static_cast<float>(expected_n7[i])));
    }
  }

  // 6e. Twist boundary (> 624 uint32 draws) and edge seeds (0, 0xffffffff).
  {
    tvb::NumPyMT19937 mt(42u);
    std::vector<double> big(700, 0.0);
    mt.fill_normals_f64(big.data(), big.size());
    CHECK(double_bit_equal(big[699], -0x1.7aadf8a7dd870p-3));
    const auto st = mt.get_state();
    CHECK(st.pos == 564);
    CHECK(st.has_gauss == 0);
    CHECK(st.cached_gauss == 0.0);

    tvb::NumPyMT19937 mt0(0u);
    double z0[3] = {};
    mt0.fill_normals_f64(z0, 3);
    CHECK(double_bit_equal(z0[0], 0x1.c398ef3e5cfa5p+0));
    CHECK(double_bit_equal(z0[1], 0x1.99c2cfacc8953p-2));
    CHECK(double_bit_equal(z0[2], 0x1.f51d25222c9abp-1));

    tvb::NumPyMT19937 mt_max(0xffffffffu);
    double zmax[3] = {};
    mt_max.fill_normals_f64(zmax, 3);
    CHECK(double_bit_equal(zmax[0], 0x1.4bfc38c486d8ap-1));
    CHECK(double_bit_equal(zmax[1], 0x1.56b192e507eeep-1));
    CHECK(double_bit_equal(zmax[2], -0x1.149e836f192fdp+0));
  }

  // 6f. set_state validation throws std::invalid_argument without mutating state.
  {
    tvb::NumPyMT19937 mt(42u);
    const auto before = mt.get_state();

    auto expect_throw = [&](tvb::NumPyMT19937State bad) {
      bool threw = false;
      try {
        mt.set_state(bad);
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      CHECK(threw);
      CHECK(mt.get_state() == before);
    };

    auto bad_pos_lo = before;
    bad_pos_lo.pos = -1;
    expect_throw(bad_pos_lo);

    auto bad_pos_hi = before;
    bad_pos_hi.pos = 625;
    expect_throw(bad_pos_hi);

    auto bad_hg_hi = before;
    bad_hg_hi.has_gauss = 2;
    expect_throw(bad_hg_hi);

    auto bad_hg_lo = before;
    bad_hg_lo.has_gauss = -1;
    expect_throw(bad_hg_lo);
  }

  // 6g. TVB Noise.configure_coloured + Noise.coloured OU recurrence exact parity.
  {
    const double dt = 0.5;
    const double ntau = 10.0;
    const double E = std::exp(-dt / ntau);
    const double sqrt_1_E2 = std::sqrt(1.0 - E * E);
    const double dt_sqrt_lambda = dt * std::sqrt(0.5 / ntau);
    CHECK_NEAR(E, 0x1.e7078b0a726a6p-1, 1e-15);
    CHECK_NEAR(sqrt_1_E2, 0x1.3be350f5bc224p-2, 1e-15);
    CHECK_NEAR(dt_sqrt_lambda, 0x1.c9f25c5bfedd9p-4, 1e-15);

    tvb::NumPyMT19937 mt(42u);
    double eta[6] = {};
    mt.fill_normals_f64(eta, 6);

    const double expected_steps[3][6] = {
        {0x1.b7782216fb53ep-4, 0x1.817bae1faa38dp-7, 0x1.afa339660b343p-5,
         0x1.720c8512795ecp-3, -0x1.4eef06800331cp-5, -0x1.4f929848d1928p-5},
        {0x1.c437cc6abfdd4p-4, -0x1.c0e7b6e4c348ap-5, -0x1.331444374336dp-7,
         0x1.3848ce6f481a5p-3, -0x1.2e61a504ad38ap-4, -0x1.ccd6c9e3c3c56p-6},
        {0x1.2de3143a7eaccp-4, -0x1.9d056b1ad4c69p-4, 0x1.5513b14830a77p-5,
         0x1.191b41a11342fp-3, -0x1.16182d3896470p-4, -0x1.36dd3d0686ce5p-4},
    };
    double draw[6] = {};
    for (int step = 0; step < 3; ++step) {
      mt.fill_normals_f64(draw, 6);
      for (int k = 0; k < 6; ++k) {
        const double h = sqrt_1_E2 * draw[k];
        eta[k] = eta[k] * E + h;
        const double out = dt_sqrt_lambda * eta[k];
        CHECK_NEAR(out, expected_steps[step][k], 1e-15);
      }
    }
    const auto st = mt.get_state();
    CHECK(st.pos == 56);
    CHECK(st.has_gauss == 0);
    CHECK(st.cached_gauss == 0.0);
  }

  // 6h. philox4x32_subnet_normals: logical_sweep_idx=0 matches rng_engine<1>,
  // and distinct (seed, logical_sweep_idx, subnet_idx, subnet_local_step, quad)
  // yield independent streams.
  {
    const uint64_t seed = 0xCAFEBABE12345678ull;
    const uint32_t subnet = 2u;
    const uint64_t local_step = 19ull;
    const auto q0 = tvb::philox4x32_subnet_normals(seed, 0ull, subnet, local_step, 0u);
    const auto q0_again = tvb::philox4x32_subnet_normals(seed, 0ull, subnet, local_step, 0u);
    CHECK(q0 == q0_again);

    tvb::rng_engine<1> eng1;
    eng1.enabled = true;
    eng1.subnet_id = subnet;
    eng1.set_uniform_seed(seed);
    float buf[4] = {};
    eng1.fill_step_noise(buf, 1, 4, 1, local_step);
    for (int i = 0; i < 4; ++i) {
      CHECK(float_bit_equal(q0[static_cast<size_t>(i)], buf[i]));
    }

    CHECK(q0 != tvb::philox4x32_subnet_normals(seed + 1, 0ull, subnet, local_step, 0u));
    CHECK(q0 != tvb::philox4x32_subnet_normals(seed, 1ull, subnet, local_step, 0u));
    CHECK(tvb::philox4x32_subnet_normals(seed, 1ull, subnet, local_step, 0u) !=
          tvb::philox4x32_subnet_normals(seed, 2ull, subnet, local_step, 0u));
    CHECK(q0 != tvb::philox4x32_subnet_normals(seed, 0ull, subnet + 1, local_step, 0u));
    CHECK(q0 != tvb::philox4x32_subnet_normals(seed, 0ull, subnet, local_step + 1, 0u));
    CHECK(q0 != tvb::philox4x32_subnet_normals(seed, 0ull, subnet, local_step, 1u));
  }
}

// ---------------------------------------------------------------------------
// 7. Analytic equations (`src/tvb_equations.hpp`) parity across all 17 kinds
// ---------------------------------------------------------------------------
TEST(equations_all_17_kinds_and_hrf_grids) {
  using tvb::ir::EquationKind;
  using tvb::ir::EquationSpec;
  using tvb::ir::eval_equation;
  using tvb::ir::eval_equation_grid;

  // Default EquationSpec is Linear(a=1.0, b=0.0).
  {
    EquationSpec def_eq;
    CHECK(def_eq.kind == EquationKind::Linear);
    CHECK_NEAR(eval_equation(def_eq, 3.25), 3.25, 1e-15);
  }

  // 0. Linear
  {
    EquationSpec eq{EquationKind::Linear, {2.5, -1.25}};
    CHECK_NEAR(eval_equation(eq, 3.0), 6.25, 1e-15);
  }

  // 1. RescaleInterval: newMin=-2, newMax=6, oldMin=1, oldMax=5 at x=2.5 -> 1.0
  {
    EquationSpec eq{EquationKind::RescaleInterval, {-2.0, 6.0, 1.0, 5.0}};
    CHECK_NEAR(eval_equation(eq, 2.5), 1.0, 1e-15);
  }

  // 2. Absolute
  {
    EquationSpec eq{EquationKind::Absolute, {}};
    CHECK_NEAR(eval_equation(eq, -3.75), 3.75, 1e-15);
  }

  // 3. Identity
  {
    EquationSpec eq{EquationKind::Identity, {}};
    CHECK_NEAR(eval_equation(eq, -3.75), -3.75, 1e-15);
  }

  // 4. Logarithm
  {
    EquationSpec eq{EquationKind::Logarithm, {}};
    CHECK_NEAR(eval_equation(eq, 2.5), 0x1.d5240f0e0e078p-1, 1e-15);
  }

  // 5. Gaussian
  {
    EquationSpec eq{EquationKind::Gaussian, {2.0, 1.5, 1.0, 0.25}};
    CHECK_NEAR(eval_equation(eq, 2.5), 0x1.768b2fc6f960ap+0, 1e-15);
  }

  // 6. DoubleGaussian
  {
    EquationSpec eq{EquationKind::DoubleGaussian, {0.5, 20.0, 0.0, 1.0, 10.0, 1.0}};
    CHECK_NEAR(eval_equation(eq, 5.0), -0x1.c10612affd732p-2, 1e-15);
  }

  // 7. Sigmoid
  {
    EquationSpec eq{EquationKind::Sigmoid, {1.5, 5.0, 2.0, 0.1}};
    CHECK_NEAR(eval_equation(eq, 3.5), 0x1.4b318b89b99b8p+0, 1e-15);
  }

  // 8. GeneralizedSigmoid
  {
    EquationSpec eq{EquationKind::GeneralizedSigmoid, {-1.0, 3.0, 1.0, 0.5}};
    CHECK_NEAR(eval_equation(eq, 1.25), 0x1.d9764b960f8c6p+0, 1e-15);
  }

  // 9. Sinusoid
  {
    EquationSpec eq{EquationKind::Sinusoid, {2.5, 0.05}};
    CHECK_NEAR(eval_equation(eq, 3.0), 0x1.02e2ac13ef8e9p+1, 1e-15);
  }

  // 10. Cosine
  {
    EquationSpec eq{EquationKind::Cosine, {2.5, 0.05}};
    CHECK_NEAR(eval_equation(eq, 3.0), 0x1.782ebc592b0f6p+0, 1e-15);
  }

  // 11. Alpha (before/at/after onset)
  {
    EquationSpec eq{EquationKind::Alpha, {0.5, 13.0, 42.0}};
    CHECK(eval_equation(eq, 0.25) == 0.0);
    CHECK(eval_equation(eq, 0.5) == 0.0);
    CHECK_NEAR(eval_equation(eq, 0.6), 0x1.36527fa142e0ap+2, 1e-14);
  }

  // 12. PulseTrain (before/at/in-pulse/after-pulse/second-period)
  {
    EquationSpec eq{EquationKind::PulseTrain, {42.0, 13.0, 2.25, 30.0}};
    CHECK(eval_equation(eq, 29.9) == 0.0);
    CHECK(eval_equation(eq, 30.0) == 0.0);
    CHECK(eval_equation(eq, 30.1) == 2.25);
    CHECK(eval_equation(eq, 42.9) == 2.25);
    CHECK(eval_equation(eq, 43.0) == 0.0);
    CHECK(eval_equation(eq, 75.0) == 2.25);
    CHECK(eval_equation(eq, 86.0) == 0.0);
  }

  // 13. Gamma (pointwise, stale factorial recompute for n=4, and grid normalization)
  {
    EquationSpec eq{EquationKind::Gamma, {1.08, 3.0, 2.0, 0.1}};
    CHECK_NEAR(eval_equation(eq, 2.0), 0x1.fe51087c1a446p-3, 1e-15);

    const double xs[5] = {0.0, 1.0, 2.0, 3.0, 4.0};
    double out[5] = {};
    eval_equation_grid(eq, xs, out, 5);
    const double expected_grid[5] = {
        0x0.0p+0, 0x1.027a81030f98fp-4, 0x1.999999999999ap-4,
        0x1.6d1aea62d6fd1p-4, 0x1.012407e645003p-4,
    };
    for (int i = 0; i < 5; ++i) {
      CHECK_NEAR(out[i], expected_grid[i], 1e-15);
    }

    // Recomputes factorial = (int(4)-1)! = 6 even when params[2] is stale.
    EquationSpec eq_n4{EquationKind::Gamma, {1.0, 4.0, 2.0, 0.1}};
    CHECK_NEAR(eval_equation(eq_n4, 2.0), (8.0 * std::exp(-2.0)) / 6.0, 1e-15);
  }

  // 14. DoubleExponential (pointwise + grid normalization)
  {
    EquationSpec eq{EquationKind::DoubleExponential,
                    {7.22, 0.03, 0.1, 7.4, 0.12, 0.1, 0.1, 0.0}};
    CHECK_NEAR(eval_equation(eq, 2.0), -0x1.8b5ae23cd9706p-5, 1e-15);

    const double xs[5] = {0.0, 1.0, 2.0, 5.0, 10.0};
    double out[5] = {};
    eval_equation_grid(eq, xs, out, 5);
    const double expected_grid[5] = {
        0x0.0p+0, -0x1.fa27578a5f320p-5, -0x1.18dba320b104bp-4,
        0x1.999999999999ap-4, -0x1.2fceeef791517p-10,
    };
    for (int i = 0; i < 5; ++i) {
      CHECK_NEAR(out[i], expected_grid[i], 1e-15);
    }
  }

  // 15. FirstOrderVolterra
  {
    EquationSpec eq{EquationKind::FirstOrderVolterra, {0.8, 0.4, 5.6, 0.02}};
    CHECK_NEAR(eval_equation(eq, 1.5), 0x1.2e3748663b9fbp-4, 1e-15);
  }

  // 16. MixtureOfGammas (computes true Gamma(a_1), Gamma(a_2) via std::tgamma)
  {
    EquationSpec eq{EquationKind::MixtureOfGammas, {6.0, 13.0, 1.0, 0.4, 1.0, 1.0}};
    CHECK_NEAR(eval_equation(eq, 5.0), 0x1.648b3956432dep-3, 1e-15);
  }
}

// ---------------------------------------------------------------------------
// 8. FeatureRegistry, tvb_features predicates, resolve_welch_window & EquationInfo
// ---------------------------------------------------------------------------
TEST(feature_registry_and_equation_info) {
  using tvb::ir::FeatureRegistry;
  using tvb::ir::FeatureSpec;
  using tvb::ir::FeatureTier;

  const auto &reg = FeatureRegistry::instance();
  const auto all_feats = reg.list_features();
  CHECK(all_feats.size() == 52u);

  // Lookup & alias behavior
  const FeatureSpec *sp_mad = reg.find("mad");
  const FeatureSpec *sp_med_ad = reg.find("median_abs_dev");
  const FeatureSpec *sp_mean_ad = reg.find("mean_abs_dev");
  CHECK(sp_mad != nullptr);
  CHECK(sp_med_ad != nullptr);
  CHECK(sp_mean_ad != nullptr);
  CHECK(sp_mad != sp_med_ad);
  CHECK(sp_mad->canonical_name == "mad");
  CHECK(sp_med_ad->canonical_name == "median_abs_dev");
  CHECK(sp_mean_ad == sp_mad);
  CHECK(reg.canonicalize("mean_abs_dev") == "mad");
  CHECK(reg.canonicalize("mad") == "mad");
  CHECK(reg.canonicalize("median_abs_dev") == "median_abs_dev");
  CHECK(reg.canonicalize("coherence") == "spectral_coherence");
  CHECK(reg.canonicalize("kuramoto") == "kuramoto_sync");
  CHECK(reg.canonicalize("fc_corrcoef_tril") == "fc_tril");
  CHECK(reg.canonicalize("custom_unknown") == "custom_unknown");
  CHECK(reg.find("nonexistent_feature") == nullptr);

  const auto aliases = reg.aliases_map();
  CHECK(aliases.size() == 4u);

  // Distinct FitOnly vs pipeline specs
  const FeatureSpec *sp_coh = reg.find("coherence");
  const FeatureSpec *sp_scoh = reg.find("spectral_coherence");
  CHECK(sp_coh != nullptr && sp_scoh != nullptr);
  CHECK(sp_coh->canonical_name == "coherence");
  CHECK(!sp_coh->supports_online);
  CHECK(!sp_coh->supports_pipeline);
  CHECK(sp_coh->supports_fit_target);
  CHECK(sp_coh->requires_fs);
  CHECK(sp_scoh->canonical_name == "spectral_coherence");
  CHECK(sp_scoh->supports_online);
  CHECK(sp_scoh->supports_pipeline);
  CHECK(sp_scoh->is_coherence);
  CHECK(sp_scoh->is_pair_feature);
  CHECK(sp_scoh->is_multi_component);
  CHECK(sp_scoh->fixed_n_components == 0);
  CHECK(sp_scoh->min_space == 2);

  // requires_fs vs scales_with_fs for auc_trapz
  const FeatureSpec *sp_trapz = reg.find("auc_trapz");
  CHECK(sp_trapz != nullptr);
  CHECK(!sp_trapz->requires_fs);
  CHECK(sp_trapz->scales_with_fs);

  // Count online / pipeline / differentiable / fs flags across all 52 specs
  int n_online = 0;
  int n_pipeline = 0;
  int n_nondiff = 0;
  int n_req_fs = 0;
  int n_scales_fs = 0;
  for (const auto &sp : all_feats) {
    if (sp.supports_online) ++n_online;
    if (sp.supports_pipeline) ++n_pipeline;
    if (!sp.is_differentiable) {
      ++n_nondiff;
      CHECK(!sp.supports_fit_target);
      CHECK(!sp.differentiable_alternative.empty());
    }
    if (sp.requires_fs) ++n_req_fs;
    if (sp.scales_with_fs) ++n_scales_fs;
  }
  CHECK(n_online == 44);
  CHECK(n_pipeline == 44);
  CHECK(n_nondiff == 13);
  CHECK(n_req_fs == 13);
  CHECK(n_scales_fs == 14);

  // Exact predicate preservation on tvb::detail & OnlineFeatureAccum
  const std::vector<std::string> online_44 = {
      "mean", "var", "std", "min", "max", "rms", "abs_energy", "average_power",
      "log_power", "auc", "auc_trapz", "zero_crossing", "burstiness",
      "skewness", "kurtosis", "centroid", "temporal_centroid", "moments",
      "temporal_moments", "n_peaks", "first_peak_time", "mean_ibi", "fc_tril",
      "fc_fisher_z", "fc_summary", "fc_sc_corr", "fc_eigenspectrum", "median",
      "mad", "median_abs_dev", "iqr", "entropy", "welch_psd", "psd_raw",
      "spectrum_stats", "spectrum_auc", "spectrum_moments", "spectral_centroid",
      "soft_peak_freq", "spectral_coherence", "band_coherence", "fcd_summary",
      "kuramoto_sync", "stft_tokens",
  };
  for (const auto &fn : online_44) {
    CHECK(tvb::detail::is_known_feature(fn));
  }
  const std::vector<std::string> non_online = {
      "fc", "fc_corrcoef_tril", "fcd_wasserstein", "kuramoto",
      "periodogram_psd", "psd", "coherence", "surrogates", "mean_abs_dev",
      "unknown_feature",
  };
  for (const auto &fn : non_online) {
    CHECK(!tvb::detail::is_known_feature(fn));
    CHECK(!tvb::detail::is_order_feature(fn));
    CHECK(!tvb::detail::is_welch_feature(fn));
    CHECK(!tvb::detail::is_coherence_feature(fn));
    CHECK(!tvb::detail::is_fc_feature(fn));
    CHECK(!tvb::detail::is_multi_component_feature(fn));
  }

  CHECK(tvb::detail::is_tier1_scalar_feature("mean"));
  CHECK(tvb::detail::is_tier1_scalar_feature("temporal_centroid"));
  CHECK(!tvb::detail::is_tier1_scalar_feature("spectral_centroid"));
  CHECK(!tvb::detail::is_tier1_scalar_feature("moments"));
  CHECK(!tvb::detail::is_tier1_scalar_feature("temporal_moments"));
  CHECK(!tvb::detail::is_tier1_scalar_feature("fc_fisher_z"));

  CHECK(tvb::OnlineFeatureAccum<1>::is_online_feature("mean"));
  CHECK(tvb::OnlineFeatureAccum<1>::is_online_feature("moments"));
  CHECK(tvb::OnlineFeatureAccum<1>::is_online_feature("temporal_moments"));
  CHECK(!tvb::OnlineFeatureAccum<1>::is_online_feature("spectral_centroid"));
  CHECK(!tvb::OnlineFeatureAccum<1>::is_online_feature("fc_fisher_z"));

  CHECK(tvb::detail::is_peak_feature("n_peaks"));
  CHECK(tvb::detail::is_peak_feature("first_peak_time"));
  CHECK(tvb::detail::is_peak_feature("mean_ibi"));
  CHECK(!tvb::detail::is_peak_feature("soft_peak_freq"));

  CHECK(tvb::detail::is_fc_feature("fc_tril"));
  CHECK(tvb::detail::is_fc_feature("fc_fisher_z"));
  CHECK(tvb::detail::is_fc_feature("fc_summary"));
  CHECK(tvb::detail::is_fc_feature("fc_sc_corr"));
  CHECK(tvb::detail::is_fc_feature("fc_eigenspectrum"));

  CHECK(tvb::detail::is_order_feature("median"));
  CHECK(tvb::detail::is_order_feature("mad"));
  CHECK(tvb::detail::is_order_feature("median_abs_dev"));
  CHECK(tvb::detail::is_order_feature("iqr"));
  CHECK(tvb::detail::is_order_feature("entropy"));

  CHECK(tvb::detail::is_welch_feature("psd_raw"));
  CHECK(tvb::detail::is_welch_feature("welch_psd"));
  CHECK(tvb::detail::is_welch_feature("spectrum_stats"));
  CHECK(tvb::detail::is_welch_feature("spectrum_auc"));
  CHECK(tvb::detail::is_welch_feature("spectrum_moments"));
  CHECK(tvb::detail::is_welch_feature("spectral_centroid"));
  CHECK(tvb::detail::is_welch_feature("soft_peak_freq"));

  CHECK(tvb::detail::is_coherence_feature("spectral_coherence"));
  CHECK(tvb::detail::is_coherence_feature("band_coherence"));

  CHECK(tvb::detail::is_tier2_sbi_feature("fcd_summary"));
  CHECK(tvb::detail::is_tier2_sbi_feature("kuramoto_sync"));
  CHECK(tvb::detail::is_tier2_sbi_feature("stft_tokens"));

  CHECK(tvb::detail::is_multi_component_feature("moments"));
  CHECK(tvb::detail::is_multi_component_feature("temporal_moments"));
  CHECK(tvb::detail::is_multi_component_feature("spectrum_stats"));
  CHECK(tvb::detail::is_multi_component_feature("spectrum_moments"));
  CHECK(tvb::detail::is_multi_component_feature("fc_summary"));
  CHECK(tvb::detail::is_multi_component_feature("fcd_summary"));
  CHECK(tvb::detail::is_multi_component_feature("kuramoto_sync"));
  CHECK(tvb::detail::is_multi_component_feature("welch_psd"));
  CHECK(tvb::detail::is_multi_component_feature("spectral_coherence"));
  CHECK(!tvb::detail::is_multi_component_feature("psd_raw"));
  CHECK(!tvb::detail::is_multi_component_feature("stft_tokens"));
  CHECK(!tvb::detail::is_multi_component_feature("fc_fisher_z"));

  // Component counts
  CHECK(reg.find("temporal_moments")->fixed_n_components == 5);
  CHECK(reg.find("fc_summary")->fixed_n_components == 5);
  CHECK(reg.find("fcd_summary")->fixed_n_components == 5);
  CHECK(reg.find("spectrum_stats")->fixed_n_components == 3);
  CHECK(reg.find("kuramoto_sync")->fixed_n_components == 2);
  CHECK(reg.find("moments")->fixed_n_components == 0);
  CHECK(reg.find("spectrum_moments")->fixed_n_components == 0);
  CHECK(reg.find("welch_psd")->fixed_n_components == 0);
  CHECK(reg.find("psd_raw")->fixed_n_components == 0);
  CHECK(reg.find("stft_tokens")->fixed_n_components == 0);
  CHECK(reg.find("mean")->tier == FeatureTier::Tier1Scalar);

  // resolve_welch_window edge cases
  CHECK((tvb::ir::resolve_welch_window(100, 64, -1) ==
         std::pair<int, int>{64, 32}));
  CHECK((tvb::ir::resolve_welch_window(30, 64, -1) ==
         std::pair<int, int>{30, 15}));
  CHECK((tvb::ir::resolve_welch_window(30, 64, 40) ==
         std::pair<int, int>{30, 29}));
  CHECK((tvb::ir::resolve_welch_window(1, 16, 8) ==
         std::pair<int, int>{1, 0}));
  CHECK((tvb::ir::resolve_welch_window(0, 16, -1) ==
         std::pair<int, int>{1, 0}));
  CHECK((tvb::ir::resolve_welch_window(-5, 16, -1) ==
         std::pair<int, int>{1, 0}));
  CHECK((tvb::ir::resolve_welch_window(500, 0, -1) ==
         std::pair<int, int>{256, 128}));

  // list_equations(): 17 equations with exact names & defaults
  const auto &eqs = tvb::ir::list_equations();
  CHECK(eqs.size() == 17u);
  const std::vector<std::string> expected_names = {
      "Linear",
      "RescaleInterval",
      "Absolute",
      "Identity",
      "Logarithm",
      "Gaussian",
      "DoubleGaussian",
      "Sigmoid",
      "GeneralizedSigmoid",
      "Sinusoid",
      "Cosine",
      "Alpha",
      "PulseTrain",
      "Gamma",
      "DoubleExponential",
      "FirstOrderVolterra",
      "MixtureOfGammas",
  };
  for (size_t i = 0; i < eqs.size(); ++i) {
    CHECK(static_cast<size_t>(eqs[i].kind) == i);
    CHECK(eqs[i].name == expected_names[i]);
    CHECK(eqs[i].param_names.size() == eqs[i].param_defaults.size());
  }
  CHECK((eqs[0].param_names == std::vector<std::string>{"a", "b"}));
  CHECK((eqs[0].param_defaults == std::vector<double>{1.0, 0.0}));
  CHECK(eqs[2].param_names.empty());
  CHECK(eqs[3].param_names.empty());
  CHECK(eqs[4].param_names.empty());
  CHECK((eqs[14].param_names == std::vector<std::string>{
                                    "tau_1", "f_1", "amp_1", "tau_2", "f_2",
                                    "amp_2", "a", "pi"}));
  CHECK_NEAR(eqs[14].param_defaults[7], 3.141592653589793, 1e-15);
  CHECK((eqs[16].param_names == std::vector<std::string>{
                                    "a_1", "a_2", "l", "c", "gamma_a_1",
                                    "gamma_a_2"}));
  CHECK((eqs[16].param_defaults ==
         std::vector<double>{6.0, 13.0, 1.0, 0.4, 1.0, 1.0}));
}

TEST(resolve_feature_layout_and_registry_invariants) {
  using tvb::ir::FeatureRegistry;
  using tvb::ir::FeatureTier;

  const auto &reg = FeatureRegistry::instance();
  const int n_outer = 2;
  const int n_sp = 4;
  const int n_modes = 3;
  const size_t ng = static_cast<size_t>(n_outer) * static_cast<size_t>(n_modes);
  const size_t ns_eff = ng * static_cast<size_t>(n_sp);
  const size_t n_pairs_eff = tvb::detail::pair_count_tril(n_sp);
  const int max_welch_nfreq = 17;
  const int max_welch_nsel = 5;
  const int stft_n_f_tok = 9;
  const int max_stft_tokens = 7;
  const int d_tok = static_cast<int>(ns_eff) * stft_n_f_tok;

  auto layout_of = [&](const std::string &name, int order = 4) {
    return tvb::detail::resolve_feature_layout(
        name, order, n_sp, n_pairs_eff, ns_eff, ng, max_welch_nfreq,
        max_welch_nsel, stft_n_f_tok, max_stft_tokens, d_tok);
  };

  // 1) Matrix across every layout type
  {
    const auto fl = layout_of("mean");
    CHECK(fl.n_components == 1);
    CHECK(fl.n_freq == 0);
    CHECK(fl.n_space_out == n_sp);
    CHECK(fl.n_tokens == 0);
    CHECK(fl.d_tok == 0);
    CHECK(!fl.is_multi_component);
    CHECK(!fl.is_psd_raw);
    CHECK(!fl.is_stft_tokens);
    CHECK(!fl.is_pair_feature);
    CHECK(fl.per_win == ns_eff);
  }
  for (int ord = 0; ord <= 4; ++ord) {
    const auto fl = layout_of("moments", ord);
    CHECK(fl.n_components == ord + 1);
    CHECK(fl.n_freq == 0);
    CHECK(fl.n_space_out == n_sp);
    CHECK(fl.is_multi_component);
    CHECK(!fl.is_psd_raw);
    CHECK(!fl.is_stft_tokens);
    CHECK(!fl.is_pair_feature);
    CHECK(fl.per_win == static_cast<size_t>(ord + 1) * ns_eff);
  }
  {
    const auto fl = layout_of("temporal_moments");
    CHECK(fl.n_components == 5);
    CHECK(fl.n_space_out == n_sp);
    CHECK(fl.is_multi_component);
    CHECK(fl.per_win == 5u * ns_eff);
  }
  {
    const auto fl = layout_of("spectrum_stats");
    CHECK(fl.n_components == 3);
    CHECK(fl.n_space_out == n_sp);
    CHECK(fl.is_multi_component);
    CHECK(fl.per_win == 3u * ns_eff);
  }
  for (int ord : {0, 4, 64}) {
    const auto fl = layout_of("spectrum_moments", ord);
    CHECK(fl.n_components == ord + 1);
    CHECK(fl.n_space_out == n_sp);
    CHECK(fl.is_multi_component);
    CHECK(fl.per_win == static_cast<size_t>(ord + 1) * ns_eff);
  }
  {
    const auto fl = layout_of("psd_raw");
    CHECK(fl.n_components == 1);
    CHECK(fl.n_freq == max_welch_nfreq);
    CHECK(fl.n_space_out == n_sp);
    CHECK(!fl.is_multi_component);
    CHECK(fl.is_psd_raw);
    CHECK(!fl.is_stft_tokens);
    CHECK(!fl.is_pair_feature);
    CHECK(fl.per_win == ns_eff * static_cast<size_t>(max_welch_nfreq));
  }
  {
    const auto fl = layout_of("welch_psd");
    CHECK(fl.n_components == max_welch_nsel);
    CHECK(fl.n_freq == max_welch_nsel);
    CHECK(fl.n_space_out == n_sp);
    CHECK(fl.is_multi_component);
    CHECK(!fl.is_psd_raw);
    CHECK(fl.per_win == static_cast<size_t>(max_welch_nsel) * ns_eff);
  }
  {
    const auto fl = layout_of("spectral_coherence");
    CHECK(fl.n_components == max_welch_nsel);
    CHECK(fl.n_freq == max_welch_nsel);
    CHECK(fl.n_space_out == static_cast<int>(n_pairs_eff));
    CHECK(fl.is_multi_component);
    CHECK(fl.is_pair_feature);
    CHECK(fl.per_win == static_cast<size_t>(max_welch_nsel) * ng * n_pairs_eff);
  }
  for (const char *pf : {"band_coherence", "fc_tril", "fc_fisher_z"}) {
    const auto fl = layout_of(pf);
    CHECK(fl.n_components == 1);
    CHECK(fl.n_freq == 0);
    CHECK(fl.n_space_out == static_cast<int>(n_pairs_eff));
    CHECK(!fl.is_multi_component);
    CHECK(fl.is_pair_feature);
    CHECK(fl.per_win == ng * n_pairs_eff);
  }
  {
    const auto fl = layout_of("fc_eigenspectrum");
    CHECK(fl.n_components == 1);
    CHECK(fl.n_space_out == n_sp);
    CHECK(!fl.is_multi_component);
    CHECK(!fl.is_pair_feature);
    CHECK(fl.per_win == ns_eff);
  }
  for (const char *sf : {"fc_summary", "fcd_summary"}) {
    const auto fl = layout_of(sf);
    CHECK(fl.n_components == 5);
    CHECK(fl.n_space_out == 1);
    CHECK(fl.is_multi_component);
    CHECK(!fl.is_pair_feature);
    CHECK(fl.per_win == 5u * ng);
  }
  {
    const auto fl = layout_of("kuramoto_sync");
    CHECK(fl.n_components == 2);
    CHECK(fl.n_space_out == 1);
    CHECK(fl.is_multi_component);
    CHECK(!fl.is_pair_feature);
    CHECK(fl.per_win == 2u * ng);
  }
  {
    const auto fl = layout_of("fc_sc_corr");
    CHECK(fl.n_components == 1);
    CHECK(fl.n_space_out == 1);
    CHECK(!fl.is_multi_component);
    CHECK(!fl.is_pair_feature);
    CHECK(fl.per_win == ng);
  }
  {
    const auto fl = layout_of("stft_tokens");
    CHECK(fl.n_components == 1);
    CHECK(fl.n_freq == stft_n_f_tok);
    CHECK(fl.n_space_out == n_sp);
    CHECK(fl.n_tokens == max_stft_tokens);
    CHECK(fl.d_tok == d_tok);
    CHECK(!fl.is_multi_component);
    CHECK(fl.is_stft_tokens);
    CHECK(!fl.is_pair_feature);
    CHECK(fl.per_win ==
          static_cast<size_t>(max_stft_tokens) * static_cast<size_t>(d_tok));
  }

  // Canonical alias resolution in resolve_feature_layout while FitOnly specs
  // retain distinct find() metadata.
  {
    const auto fl_mad = layout_of("mean_abs_dev");
    CHECK(fl_mad.n_components == 1 && fl_mad.per_win == ns_eff);

    const auto fl_coh = layout_of("coherence");
    CHECK(fl_coh.n_components == max_welch_nsel && fl_coh.is_pair_feature);
    CHECK(fl_coh.per_win ==
          static_cast<size_t>(max_welch_nsel) * ng * n_pairs_eff);
    CHECK(reg.find("coherence")->tier == FeatureTier::FitOnly);
    CHECK(!reg.find("coherence")->supports_online);

    const auto fl_kura = layout_of("kuramoto");
    CHECK(fl_kura.n_components == 2 && fl_kura.per_win == 2u * ng);
    CHECK(reg.find("kuramoto")->tier == FeatureTier::FitOnly);

    const auto fl_fc = layout_of("fc_corrcoef_tril");
    CHECK(fl_fc.is_pair_feature && fl_fc.per_win == ng * n_pairs_eff);
    CHECK(reg.find("fc_corrcoef_tril")->tier == FeatureTier::FitOnly);
  }

  // 2) Spatial reductions & parity with compute_batch_features_nd
  {
    const int b_outer = 2, b_space = 5, b_modes = 2, b_time = 32;
    std::vector<double> ts(
        static_cast<size_t>(b_outer) * b_space * b_modes * b_time, 0.0);
    for (size_t i = 0; i < ts.size(); ++i) {
      ts[i] = std::sin(0.13 * static_cast<double>(i)) +
              0.2 * std::cos(0.07 * static_cast<double>(i));
    }

    struct SrCase {
      tvb::SpatialReduction sr;
      std::vector<int32_t> roi;
      int expected_n_sp;
    };
    const std::vector<SrCase> sr_cases = {
        {tvb::SpatialReduction::None, {}, 5},
        {tvb::SpatialReduction::Mean, {}, 1},
        {tvb::SpatialReduction::MeanStd, {}, 2},
        {tvb::SpatialReduction::RoiSubset, {0, 2, 4}, 3},
    };
    const std::vector<std::string> b_names = {"mean", "moments", "fc_tril",
                                              "fc_summary"};
    for (const auto &sc : sr_cases) {
      tvb::FeatureParams fp;
      fp.fs = 100.0;
      fp.order = 3;
      fp.spatial_reduction = sc.sr;
      fp.roi_indices = sc.roi;
      CHECK(tvb::effective_spatial_count(fp, b_space) == sc.expected_n_sp);
      const size_t b_ng = static_cast<size_t>(b_outer) * b_modes;
      const size_t b_ns = b_ng * static_cast<size_t>(sc.expected_n_sp);
      const size_t b_pairs = tvb::detail::pair_count_tril(sc.expected_n_sp);
      const auto outs = tvb::compute_batch_features_nd(
          ts.data(), b_outer, b_space, b_modes, b_time, b_names, fp);
      CHECK(outs.size() == b_names.size());
      for (size_t fi = 0; fi < b_names.size(); ++fi) {
        const auto fl = tvb::detail::resolve_feature_layout(
            b_names[fi], fp.order, sc.expected_n_sp, b_pairs, b_ns, b_ng, 0, 0,
            0, 0, 0);
        CHECK(outs[fi].n_components == fl.n_components);
        CHECK(outs[fi].n_space_out == fl.n_space_out);
        CHECK(outs[fi].is_multi_component == fl.is_multi_component);
        CHECK(outs[fi].is_pair_feature == fl.is_pair_feature);
        CHECK(outs[fi].data.size() == fl.per_win);
      }
    }

    tvb::FeatureParams fp_zero;
    fp_zero.spatial_reduction = tvb::SpatialReduction::Mean;
    CHECK(tvb::effective_spatial_count(fp_zero, 0) == 0);
    fp_zero.spatial_reduction = tvb::SpatialReduction::MeanStd;
    CHECK(tvb::effective_spatial_count(fp_zero, 0) == 0);

    tvb::FeatureParams fp_bad_roi;
    fp_bad_roi.spatial_reduction = tvb::SpatialReduction::RoiSubset;
    CHECK_THROWS(tvb::validate_feature_params(fp_bad_roi, b_space),
                 std::invalid_argument);
    fp_bad_roi.roi_indices = {0, b_space};
    CHECK_THROWS(tvb::validate_feature_params(fp_bad_roi, b_space),
                 std::out_of_range);
  }

  // 3) Reject FitOnly (non-aliased), unknown, out-of-range order, and <0 dims
  for (const char *bad_name :
       {"fc", "psd", "periodogram_psd", "fcd_wasserstein", "surrogates", "",
        "unknown_feature"}) {
    CHECK_THROWS(layout_of(bad_name), std::invalid_argument);
  }
  CHECK_THROWS(layout_of("mean", -1), std::invalid_argument);
  CHECK_THROWS(layout_of("moments", -1), std::invalid_argument);
  CHECK_THROWS(layout_of("moments", 5), std::invalid_argument);
  CHECK_THROWS(layout_of("spectrum_moments", 65), std::invalid_argument);
  CHECK_THROWS(layout_of("mean", std::numeric_limits<int>::max()),
               std::invalid_argument);
  CHECK_THROWS(layout_of("moments", std::numeric_limits<int>::max()),
               std::invalid_argument);
  CHECK_THROWS(layout_of("spectrum_moments", std::numeric_limits<int>::max()),
               std::invalid_argument);
  CHECK_THROWS(tvb::detail::resolve_feature_layout(
                   "mean", 4, -1, n_pairs_eff, ns_eff, ng, max_welch_nfreq,
                   max_welch_nsel, stft_n_f_tok, max_stft_tokens, d_tok),
               std::invalid_argument);

  // 4) 52-spec structural invariants loop
  const auto all_feats = reg.list_features();
  CHECK(all_feats.size() == 52u);
  std::unordered_set<std::string> seen_names;
  for (const auto &sp : all_feats) {
    CHECK(!sp.canonical_name.empty());
    CHECK(seen_names.insert(sp.canonical_name).second);
    const auto *found = reg.find(sp.canonical_name);
    CHECK(found != nullptr && found->canonical_name == sp.canonical_name);
    CHECK(sp.min_space >= 1 && sp.min_space <= 3);
    CHECK(sp.fixed_n_components >= 0);
    CHECK(sp.supports_online == sp.supports_pipeline);
    if (sp.tier == FeatureTier::FitOnly) {
      CHECK(!sp.supports_online);
      CHECK(!sp.supports_pipeline);
    } else {
      CHECK(sp.supports_online);
      CHECK(sp.supports_pipeline);
    }
    if (sp.is_coherence) {
      CHECK(sp.requires_fs && sp.scales_with_fs && sp.is_pair_feature);
      CHECK(sp.tier == FeatureTier::Tier2Coherence ||
            sp.tier == FeatureTier::FitOnly);
    }
    if (sp.requires_fs) {
      CHECK(sp.scales_with_fs);
    }
    if (sp.is_differentiable) {
      CHECK(sp.supports_fit_target);
      CHECK(sp.differentiable_alternative.empty());
    } else {
      CHECK(!sp.supports_fit_target);
      CHECK(!sp.differentiable_alternative.empty());
    }
    if (!sp.is_multi_component) {
      CHECK(sp.fixed_n_components == 0 || sp.fixed_n_components == 1);
    }
    if (sp.supports_online) {
      const auto fl = layout_of(sp.canonical_name);
      CHECK(fl.per_win > 0u);
      CHECK(fl.is_multi_component == sp.is_multi_component);
      CHECK(fl.is_pair_feature == sp.is_pair_feature);
      if (sp.fixed_n_components > 0) {
        CHECK(fl.n_components == sp.fixed_n_components);
      }
    } else if (reg.canonicalize(sp.canonical_name) == sp.canonical_name) {
      CHECK_THROWS(layout_of(sp.canonical_name), std::invalid_argument);
    }
  }
}

// ---------------------------------------------------------------------------
// 9. Batched FeaturePipeline extraction kernel (`extract_pipeline_batch`)
// ---------------------------------------------------------------------------
TEST(extract_pipeline_batch_parallel_and_nan_fill) {
  const double nan_d = std::numeric_limits<double>::quiet_NaN();
  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const double inf_d = std::numeric_limits<double>::infinity();

  // Helper to manually transpose row `sim_i` from (n_sims, n_time, n_voi, n_space, n_modes)
  // with VOI selection into (V_eff, n_space, n_modes, n_time) double for reference check.
  auto manual_slice_row = [](const auto *buf, int64_t sim_i, int n_time,
                             int n_voi, int n_space, int n_modes,
                             const std::vector<int32_t> &vois) {
    const int V_eff = vois.empty() ? n_voi : static_cast<int>(vois.size());
    const size_t sm = static_cast<size_t>(n_space) * static_cast<size_t>(n_modes);
    const size_t vsm = static_cast<size_t>(n_voi) * sm;
    const size_t row_stride = static_cast<size_t>(n_time) * vsm;
    std::vector<double> out(static_cast<size_t>(V_eff) * sm *
                                static_cast<size_t>(n_time),
                            0.0);
    for (int vi = 0; vi < V_eff; ++vi) {
      const int src_v = vois.empty() ? vi : vois[static_cast<size_t>(vi)];
      for (size_t s = 0; s < sm; ++s) {
        for (int t = 0; t < n_time; ++t) {
          const size_t src_idx = static_cast<size_t>(sim_i) * row_stride +
                                 static_cast<size_t>(t) * vsm +
                                 static_cast<size_t>(src_v) * sm + s;
          const size_t dst_idx =
              (static_cast<size_t>(vi) * sm + s) * static_cast<size_t>(n_time) +
              static_cast<size_t>(t);
          out[dst_idx] = static_cast<double>(buf[src_idx]);
        }
      }
    }
    return out;
  };

  // 1) Multi-entry heterogeneous monitors (double + float), explicit VOI
  //    subset/reorder/duplicate, windows_ms + burn_in_ms, RoiSubset, multi-
  //    component, pair, Welch PSD, psd_raw, and unwindowed stft_tokens,
  //    checking bit-for-bit n_threads=1 vs n_threads=4 and reference parity.
  {
    const int64_t n_sims = 6;
    const int t0 = 160, v0 = 3, s0 = 4, m0 = 2;
    std::vector<double> buf0(
        static_cast<size_t>(n_sims) * t0 * v0 * s0 * m0, 0.0);
    for (int64_t i = 0; i < n_sims; ++i) {
      for (int t = 0; t < t0; ++t) {
        for (int v = 0; v < v0; ++v) {
          for (int s = 0; s < s0; ++s) {
            for (int m = 0; m < m0; ++m) {
              const size_t idx =
                  (((static_cast<size_t>(i) * t0 + t) * v0 + v) * s0 + s) *
                      m0 +
                  m;
              const double phase = 0.09 * static_cast<double>(t) +
                                   0.4 * static_cast<double>(i + 1) +
                                   0.3 * static_cast<double>(s) +
                                   0.2 * static_cast<double>(v) +
                                   0.15 * static_cast<double>(m);
              buf0[idx] = std::sin(phase) + 0.35 * std::cos(2.3 * phase);
            }
          }
        }
      }
    }
    // Contaminate unselected VOI 1 on row 2 with NaN; must NOT taint row 2!
    {
      const size_t idx_unsel =
          (((static_cast<size_t>(2) * t0 + 17) * v0 + 1) * s0 + 2) * m0 + 1;
      buf0[idx_unsel] = nan_d;
    }

    const int t1 = 128, v1 = 2, s1 = 2, m1 = 1;
    std::vector<float> buf1(
        static_cast<size_t>(n_sims) * t1 * v1 * s1 * m1, 0.0f);
    for (size_t idx = 0; idx < buf1.size(); ++idx) {
      buf1[idx] = static_cast<float>(
          std::sin(0.11 * static_cast<double>(idx)) +
          0.25 * std::cos(0.05 * static_cast<double>(idx)));
    }

    tvb::PipelineBatchEntry e0;
    e0.data_f64 = buf0.data();
    e0.n_sims = n_sims;
    e0.n_time = t0;
    e0.n_voi = v0;
    e0.n_space = s0;
    e0.n_modes = m0;
    e0.voi_indices = {2, 0};
    e0.feature_names = {"mean",          "temporal_moments", "fc_tril",
                        "band_coherence", "welch_psd",        "psd_raw"};
    e0.params.fs = 200.0;
    e0.params.burn_in_ms = 50.0;
    e0.params.windows_ms = {{50.0, 450.0}, {400.0, 800.0}};
    e0.params.spatial_reduction = tvb::SpatialReduction::RoiSubset;
    e0.params.roi_indices = {3, 1, 0};
    e0.params.welch_nperseg = 32;
    e0.params.welch_noverlap = 16;
    e0.params.has_band = true;
    e0.params.lo = 5.0;
    e0.params.hi = 40.0;

    tvb::PipelineBatchEntry e1;
    e1.data_f32 = buf1.data();
    e1.n_sims = n_sims;
    e1.n_time = t1;
    e1.n_voi = v1;
    e1.n_space = s1;
    e1.n_modes = m1;
    e1.voi_indices = {1, 0, 1};  // duplicate + reorder -> V_eff = 3
    e1.feature_names = {"stft_tokens"};
    e1.params.fs = 250.0;
    e1.params.stft_win_samples = 32;
    e1.params.stft_hop_samples = 16;
    e1.params.stft_f_max_hz = 60.0;

    const std::vector<tvb::PipelineBatchEntry> entries = {e0, e1};
    const auto res1 = tvb::extract_pipeline_batch(entries, n_sims, false, 0.0f, 1);
    const auto res4 = tvb::extract_pipeline_batch(entries, n_sims, false, 0.0f, 4);

    CHECK(res1.n_sims == n_sims);
    CHECK(res1.feature_dim > 0);
    CHECK(res1.entry_offsets.size() == 2u);
    CHECK(res1.entry_dims.size() == 2u);
    CHECK(res1.entry_feature_widths.size() == 2u);
    CHECK(res1.entry_offsets[0] == 0);
    CHECK(res1.entry_offsets[1] == res1.entry_dims[0]);
    CHECK(res1.entry_dims[0] + res1.entry_dims[1] == res1.feature_dim);
    CHECK(res1.feature_names.size() == static_cast<size_t>(res1.feature_dim));
    CHECK(res1.sim_finite == std::vector<uint8_t>(static_cast<size_t>(n_sims), 1u));
    CHECK(res1.has_stft_token_shape);
    CHECK(res1.stft_token_shape.first == 7);  // (128 - 32)/16 + 1
    CHECK(res1.stft_token_shape.second > 0);
    CHECK(static_cast<int64_t>(res1.stft_token_shape.first) *
              static_cast<int64_t>(res1.stft_token_shape.second) ==
          res1.entry_dims[1]);

    // Bit-for-bit equality between n_threads = 1 and n_threads = 4.
    CHECK(res4.n_sims == res1.n_sims);
    CHECK(res4.feature_dim == res1.feature_dim);
    CHECK(res4.sim_finite == res1.sim_finite);
    CHECK(res4.entry_offsets == res1.entry_offsets);
    CHECK(res4.entry_dims == res1.entry_dims);
    CHECK(res4.entry_feature_widths == res1.entry_feature_widths);
    CHECK(res4.feature_names == res1.feature_names);
    CHECK(res4.stft_token_shape == res1.stft_token_shape);
    CHECK(res4.has_stft_token_shape == res1.has_stft_token_shape);
    CHECK(res4.features.size() == res1.features.size());
    for (size_t k = 0; k < res1.features.size(); ++k) {
      CHECK(float_bit_equal(res1.features[k], res4.features[k]));
    }

    // Direct row-by-row parity vs compute_batch_features_nd<double>.
    for (int64_t i = 0; i < n_sims; ++i) {
      const auto ref0_in =
          manual_slice_row(buf0.data(), i, t0, v0, s0, m0, e0.voi_indices);
      const auto ref0 = tvb::compute_batch_features_nd<double>(
          ref0_in.data(), 2, s0, m0, t0, e0.feature_names, e0.params, nullptr);
      int64_t col = res1.entry_offsets[0];
      for (size_t fi = 0; fi < ref0.size(); ++fi) {
        CHECK(static_cast<int64_t>(ref0[fi].data.size()) ==
              res1.entry_feature_widths[0][fi]);
        for (size_t k = 0; k < ref0[fi].data.size(); ++k) {
          const float got =
              res1.features[static_cast<size_t>(i) *
                                static_cast<size_t>(res1.feature_dim) +
                            static_cast<size_t>(col++)];
          const float want = static_cast<float>(ref0[fi].data[k]);
          CHECK(float_bit_equal(got, want));
        }
      }
      CHECK(col == res1.entry_offsets[0] + res1.entry_dims[0]);

      const auto ref1_in =
          manual_slice_row(buf1.data(), i, t1, v1, s1, m1, e1.voi_indices);
      const auto ref1 = tvb::compute_batch_features_nd<double>(
          ref1_in.data(), 3, s1, m1, t1, e1.feature_names, e1.params, nullptr);
      CHECK(ref1.size() == 1u);
      CHECK(static_cast<int64_t>(ref1[0].data.size()) == res1.entry_dims[1]);
      for (size_t k = 0; k < ref1[0].data.size(); ++k) {
        const float got =
            res1.features[static_cast<size_t>(i) *
                              static_cast<size_t>(res1.feature_dim) +
                          static_cast<size_t>(res1.entry_offsets[1] + k)];
        const float want = static_cast<float>(ref1[0].data[k]);
        CHECK(float_bit_equal(got, want));
      }
    }

    // Windowed stft_tokens must NOT report unwindowed stft_token_shape.
    auto e1_win = e1;
    e1_win.params.windows_ms = {{0.0, 256.0}, {128.0, 512.0}};
    const auto res_win = tvb::extract_pipeline_batch({e1_win}, n_sims, false, 0.0f, 2);
    CHECK(!res_win.has_stft_token_shape);
    CHECK((res_win.stft_token_shape == std::pair<int, int>{0, 0}));
  }

  // 2) check_only_finiteness + nan_fill_value semantics:
  //    NaN in entry B forces sim_finite[i] = 0, preventing nan_fill_value on
  //    entry A's NaN features (e.g., mean_ibi) for row i while finite rows fill.
  {
    const int64_t n_sims = 4;
    const int tA = 32, vA = 1, sA = 2, mA = 1;
    std::vector<double> bufA(
        static_cast<size_t>(n_sims) * tA * vA * sA * mA, 0.0);
    // Row 0: flat 0.0 -> mean=0, mean_ibi=NaN (no peaks)
    // Row 1: flat 1.0 -> mean=1, mean_ibi=NaN (entry B will poison row 1)
    for (int t = 0; t < tA; ++t) {
      for (int s = 0; s < sA; ++s) {
        bufA[(static_cast<size_t>(1) * tA + t) * sA + s] = 1.0;
      }
    }
    // Row 2: +Inf at sample 3 -> entry A itself non-finite
    bufA[(static_cast<size_t>(2) * tA + 3) * sA + 0] = inf_d;
    // Row 3: flat 2.0 -> mean=2, mean_ibi=NaN (entry B has NaN only in unselected VOI 1)
    for (int t = 0; t < tA; ++t) {
      for (int s = 0; s < sA; ++s) {
        bufA[(static_cast<size_t>(3) * tA + t) * sA + s] = 2.0;
      }
    }

    const int tB = 16, vB = 2, sB = 2, mB = 1;
    std::vector<float> bufB(
        static_cast<size_t>(n_sims) * tB * vB * sB * mB, 0.5f);
    // Row 1: NaN in selected VOI 0
    bufB[((static_cast<size_t>(1) * tB + 4) * vB + 0) * sB + 1] = nan_f;
    // Row 3: NaN only in unselected VOI 1 -> row 3 remains sim_finite=1
    bufB[((static_cast<size_t>(3) * tB + 4) * vB + 1) * sB + 0] = nan_f;

    tvb::PipelineBatchEntry eA;
    eA.data_f64 = bufA.data();
    eA.n_sims = n_sims;
    eA.n_time = tA;
    eA.n_voi = vA;
    eA.n_space = sA;
    eA.n_modes = mA;
    eA.feature_names = {"mean", "mean_ibi"};
    eA.params.fs = 1000.0;
    eA.params.peak_threshold = 50.0;

    tvb::PipelineBatchEntry eB;
    eB.data_f32 = bufB.data();
    eB.n_sims = n_sims;
    eB.n_time = tB;
    eB.n_voi = vB;
    eB.n_space = sB;
    eB.n_modes = mB;
    eB.voi_indices = {0};
    eB.check_only_finiteness = true;

    const auto res_fill =
        tvb::extract_pipeline_batch({eA, eB}, n_sims, true, -77.5f, 2);
    CHECK(res_fill.feature_dim == 4);
    CHECK((res_fill.entry_offsets == std::vector<int64_t>{0, 4}));
    CHECK((res_fill.entry_dims == std::vector<int64_t>{4, 0}));
    CHECK(res_fill.entry_feature_widths[0] == (std::vector<int64_t>{2, 2}));
    CHECK(res_fill.entry_feature_widths[1].empty());
    CHECK((res_fill.sim_finite == std::vector<uint8_t>{1u, 0u, 0u, 1u}));

    // Row 0 (sim_finite=1): mean=[0,0], mean_ibi filled to [-77.5, -77.5]
    CHECK(res_fill.features[0 * 4 + 0] == 0.0f);
    CHECK(res_fill.features[0 * 4 + 1] == 0.0f);
    CHECK(res_fill.features[0 * 4 + 2] == -77.5f);
    CHECK(res_fill.features[0 * 4 + 3] == -77.5f);
    // Row 1 (sim_finite=0 from check_only_finiteness entry B): mean=[1,1], mean_ibi stays NaN
    CHECK(res_fill.features[1 * 4 + 0] == 1.0f);
    CHECK(res_fill.features[1 * 4 + 1] == 1.0f);
    CHECK(std::isnan(res_fill.features[1 * 4 + 2]));
    CHECK(std::isnan(res_fill.features[1 * 4 + 3]));
    // Row 2 (sim_finite=0 from entry A): non-finite values stay NaN
    CHECK(std::isnan(res_fill.features[2 * 4 + 0]));
    CHECK(res_fill.features[2 * 4 + 1] == 0.0f);
    CHECK(std::isnan(res_fill.features[2 * 4 + 2]));
    CHECK(std::isnan(res_fill.features[2 * 4 + 3]));
    // Row 3 (sim_finite=1, unselected VOI NaN ignored): mean=[2,2], mean_ibi filled
    CHECK(res_fill.features[3 * 4 + 0] == 2.0f);
    CHECK(res_fill.features[3 * 4 + 1] == 2.0f);
    CHECK(res_fill.features[3 * 4 + 2] == -77.5f);
    CHECK(res_fill.features[3 * 4 + 3] == -77.5f);

    // Without nan_fill: rows 0 & 3 still sim_finite=1, but mean_ibi remains NaN.
    const auto res_nofill =
        tvb::extract_pipeline_batch({eA, eB}, n_sims, false, -77.5f, 2);
    CHECK((res_nofill.sim_finite == std::vector<uint8_t>{1u, 0u, 0u, 1u}));
    CHECK(std::isnan(res_nofill.features[0 * 4 + 2]));
    CHECK(std::isnan(res_nofill.features[3 * 4 + 2]));
  }

  // 3) times_shared = false per-row times_ms vs times_shared = true
  {
    const int64_t n_sims = 4;
    const int n_t = 30;
    std::vector<double> buf(static_cast<size_t>(n_sims) * n_t, 0.0);
    std::vector<double> times(static_cast<size_t>(n_sims) * n_t, 0.0);
    for (int64_t i = 0; i < n_sims; ++i) {
      // Peaks at sample 5 and sample 20
      buf[static_cast<size_t>(i) * n_t + 5] = 3.0;
      buf[static_cast<size_t>(i) * n_t + 20] = 4.0;
      const double t0_ms = 10.0 * static_cast<double>(i);
      const double dt_ms = 1.0 + 0.5 * static_cast<double>(i);
      for (int t = 0; t < n_t; ++t) {
        times[static_cast<size_t>(i) * n_t + t] =
            t0_ms + static_cast<double>(t) * dt_ms;
      }
    }

    tvb::PipelineBatchEntry e;
    e.data_f64 = buf.data();
    e.n_sims = n_sims;
    e.n_time = n_t;
    e.n_voi = 1;
    e.n_space = 1;
    e.n_modes = 1;
    e.feature_names = {"first_peak_time", "mean_ibi", "mean"};
    e.params.fs = 1000.0;
    e.params.peak_threshold = 1.0;
    e.params.peak_min_distance_ms = 5.0;
    e.params.burn_in_ms = 12.0;  // drops peak@5 for row 0 (5ms), keeps for rows >= 1 (17.5ms+)
    e.times_ms = times.data();
    e.times_shared = false;

    const auto res_t1 = tvb::extract_pipeline_batch({e}, n_sims, false, 0.0f, 1);
    const auto res_t4 = tvb::extract_pipeline_batch({e}, n_sims, false, 0.0f, 4);
    CHECK(res_t1.feature_dim == 3);
    for (size_t k = 0; k < res_t1.features.size(); ++k) {
      CHECK(float_bit_equal(res_t1.features[k], res_t4.features[k]));
    }

    for (int64_t i = 0; i < n_sims; ++i) {
      auto e_single = e;
      e_single.n_sims = 1;
      e_single.data_f64 = buf.data() + static_cast<size_t>(i) * n_t;
      e_single.times_ms = times.data() + static_cast<size_t>(i) * n_t;
      e_single.times_shared = true;
      const auto r_single =
          tvb::extract_pipeline_batch({e_single}, 1, false, 0.0f, 1);
      CHECK(r_single.feature_dim == 3);
      for (int c = 0; c < 3; ++c) {
        CHECK(float_bit_equal(
            res_t1.features[static_cast<size_t>(i) * 3u + static_cast<size_t>(c)],
            r_single.features[static_cast<size_t>(c)]));
      }
    }
    // Row 0 had peak@5ms cut off by burn_in_ms=12 => first_peak=20ms, mean_ibi=NaN
    CHECK_NEAR(res_t1.features[0], 20.0f, 1e-5);
    CHECK(std::isnan(res_t1.features[1]));
    // Row 2: t0=20ms, dt=2.0ms => peaks at 30ms & 60ms => ibi=30ms
    CHECK_NEAR(res_t1.features[2 * 3 + 0], 30.0f, 1e-5);
    CHECK_NEAR(res_t1.features[2 * 3 + 1], 30.0f, 1e-5);
  }

  // 4) n_sims == 0 & upfront validation / cross-row consistency guards
  {
    tvb::PipelineBatchEntry e;
    e.n_sims = 0;
    e.n_time = 16;
    e.n_voi = 2;
    e.n_space = 2;
    e.n_modes = 1;
    e.feature_names = {"mean", "stft_tokens"};
    e.params.fs = 100.0;
    const auto r0 = tvb::extract_pipeline_batch({e}, 0);
    CHECK(r0.n_sims == 0);
    CHECK(r0.feature_dim == 0);
    CHECK(r0.features.empty());
    CHECK(r0.sim_finite.empty());
    CHECK((r0.entry_offsets == std::vector<int64_t>{0}));
    CHECK((r0.entry_dims == std::vector<int64_t>{0}));
    CHECK(!r0.has_stft_token_shape);

    CHECK_THROWS(tvb::extract_pipeline_batch({e}, -1), std::invalid_argument);
    CHECK_THROWS(tvb::extract_pipeline_batch({e}, 0, false, 0.0f, -1),
                 std::invalid_argument);

    auto e_bad_sims = e;
    e_bad_sims.n_sims = 1;
    CHECK_THROWS(tvb::extract_pipeline_batch({e_bad_sims}, 0),
                 std::invalid_argument);

    auto e_bad_feat = e;
    e_bad_feat.feature_names = {"unknown_feat"};
    CHECK_THROWS(tvb::extract_pipeline_batch({e_bad_feat}, 0),
                 std::invalid_argument);

    auto e_empty_feat = e;
    e_empty_feat.feature_names.clear();
    CHECK_THROWS(tvb::extract_pipeline_batch({e_empty_feat}, 0),
                 std::invalid_argument);

    auto e_bad_voi = e;
    e_bad_voi.voi_indices = {0, 2};
    CHECK_THROWS(tvb::extract_pipeline_batch({e_bad_voi}, 0),
                 std::out_of_range);

    double dummy_d[4] = {};
    float dummy_f[4] = {};
    tvb::PipelineBatchEntry e_both;
    e_both.data_f64 = dummy_d;
    e_both.data_f32 = dummy_f;
    e_both.n_sims = 1;
    e_both.n_time = 2;
    e_both.n_voi = 1;
    e_both.n_space = 2;
    e_both.feature_names = {"mean"};
    CHECK_THROWS(tvb::extract_pipeline_batch({e_both}, 1),
                 std::invalid_argument);

    tvb::PipelineBatchEntry e_none;
    e_none.n_sims = 1;
    e_none.n_time = 2;
    e_none.n_voi = 1;
    e_none.n_space = 2;
    e_none.feature_names = {"mean"};
    CHECK_THROWS(tvb::extract_pipeline_batch({e_none}, 1),
                 std::invalid_argument);

    // Variable window sample counts with welch_psd across rows throws
    const int n_t_var = 16;
    std::vector<double> b_var(2 * n_t_var, 1.0);
    std::vector<double> t_var(2 * n_t_var, 0.0);
    for (int t = 0; t < n_t_var; ++t) {
      t_var[0 * n_t_var + t] = static_cast<double>(t) * 1.0;   // 16 samples in [0, 20)
      t_var[1 * n_t_var + t] = static_cast<double>(t) * 3.0;   // 7 samples in [0, 20)
    }
    tvb::PipelineBatchEntry e_var;
    e_var.data_f64 = b_var.data();
    e_var.n_sims = 2;
    e_var.n_time = n_t_var;
    e_var.n_voi = 1;
    e_var.n_space = 1;
    e_var.feature_names = {"welch_psd"};
    e_var.params.fs = 1000.0;
    e_var.params.windows_ms = {{0.0, 20.0}};
    e_var.params.welch_nperseg = 16;
    e_var.times_ms = t_var.data();
    e_var.times_shared = false;
    CHECK_THROWS(tvb::extract_pipeline_batch({e_var}, 2, false, 0.0f, 1),
                 std::invalid_argument);
  }
}

TEST(extract_pipeline_batch_edge_cases_and_validation) {
  const double nan_d = std::numeric_limits<double>::quiet_NaN();
  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const double inf_d = std::numeric_limits<double>::infinity();

  // 1) Worker-thread exception propagation under n_threads = 4
  //    (cross-row width mismatch triggered on a worker row > 0).
  {
    const int64_t n_sims = 8;
    const int n_t = 16;
    std::vector<double> buf(static_cast<size_t>(n_sims) * n_t, 1.0);
    std::vector<double> times(static_cast<size_t>(n_sims) * n_t, 0.0);
    for (int64_t i = 0; i < n_sims; ++i) {
      const double step = (i == 5) ? 3.0 : 1.0;  // row 5 has 7 samples in [0,20) vs 16
      for (int t = 0; t < n_t; ++t) {
        times[static_cast<size_t>(i) * n_t + t] = static_cast<double>(t) * step;
      }
    }
    tvb::PipelineBatchEntry e_var;
    e_var.data_f64 = buf.data();
    e_var.n_sims = n_sims;
    e_var.n_time = n_t;
    e_var.n_voi = 1;
    e_var.n_space = 1;
    e_var.n_modes = 1;
    e_var.feature_names = {"welch_psd"};
    e_var.params.fs = 1000.0;
    e_var.params.windows_ms = {{0.0, 20.0}};
    e_var.params.welch_nperseg = 16;
    e_var.times_ms = times.data();
    e_var.times_shared = false;
    CHECK_THROWS(tvb::extract_pipeline_batch({e_var}, n_sims, false, 0.0f, 4),
                 std::invalid_argument);
  }

  // 2) Zero-size inputs with n_sims > 0:
  //    entries.empty(), n_time == 0, n_space == 0, n_voi == 0.
  {
    const int64_t n_sims = 3;
    const auto r_empty = tvb::extract_pipeline_batch({}, n_sims, true, -1.0f, 2);
    CHECK(r_empty.n_sims == n_sims);
    CHECK(r_empty.feature_dim == 0);
    CHECK(r_empty.features.empty());
    CHECK(r_empty.entry_offsets.empty());
    CHECK(r_empty.entry_dims.empty());
    CHECK(r_empty.feature_names.empty());
    CHECK((r_empty.sim_finite == std::vector<uint8_t>{1u, 1u, 1u}));

    tvb::PipelineBatchEntry e_t0;
    e_t0.n_sims = n_sims;
    e_t0.n_time = 0;
    e_t0.n_voi = 1;
    e_t0.n_space = 2;
    e_t0.n_modes = 1;
    e_t0.feature_names = {"mean"};
    const auto r_t0 = tvb::extract_pipeline_batch({e_t0}, n_sims, false, 0.0f, 2);
    CHECK(r_t0.n_sims == n_sims);
    CHECK(r_t0.feature_dim == 2);
    CHECK(r_t0.features.size() == static_cast<size_t>(n_sims) * 2u);
    CHECK((r_t0.sim_finite == std::vector<uint8_t>{1u, 1u, 1u}));
    for (float v : r_t0.features) CHECK(std::isnan(v));

    const auto r_t0_fill =
        tvb::extract_pipeline_batch({e_t0}, n_sims, true, -5.0f, 2);
    for (float v : r_t0_fill.features) CHECK(v == -5.0f);

    tvb::PipelineBatchEntry e_s0;
    e_s0.n_sims = n_sims;
    e_s0.n_time = 8;
    e_s0.n_voi = 1;
    e_s0.n_space = 0;
    e_s0.n_modes = 1;
    e_s0.feature_names = {"mean"};
    const auto r_s0 = tvb::extract_pipeline_batch({e_s0}, n_sims, false, 0.0f, 2);
    CHECK(r_s0.n_sims == n_sims);
    CHECK(r_s0.feature_dim == 0);
    CHECK(r_s0.features.empty());
    CHECK((r_s0.sim_finite == std::vector<uint8_t>{1u, 1u, 1u}));

    tvb::PipelineBatchEntry e_v0;
    e_v0.n_sims = n_sims;
    e_v0.n_time = 8;
    e_v0.n_voi = 0;
    e_v0.n_space = 2;
    e_v0.n_modes = 1;
    e_v0.feature_names = {"mean"};
    const auto r_v0 = tvb::extract_pipeline_batch({e_v0}, n_sims, false, 0.0f, 2);
    CHECK(r_v0.n_sims == n_sims);
    CHECK(r_v0.feature_dim == 0);
    CHECK(r_v0.features.empty());
    CHECK((r_v0.sim_finite == std::vector<uint8_t>{1u, 1u, 1u}));
  }

  // 3) Thread-count edge cases: n_threads == 0, n_threads = 10000 clamped,
  //    and n_sims == 1 with has_nan_fill = true & n_threads = 4.
  {
#ifdef __EMSCRIPTEN__
    CHECK(tvb::detail::resolve_pipeline_threads(0) == 1);
    CHECK(tvb::detail::resolve_pipeline_threads(10000) == 1);
#else
    const unsigned hc = std::thread::hardware_concurrency();
    const int hw = (hc > 0u) ? static_cast<int>(hc) : 1;
    CHECK(tvb::detail::resolve_pipeline_threads(0) == hw);
    CHECK(tvb::detail::resolve_pipeline_threads(10000) == hw);
    CHECK(tvb::detail::resolve_pipeline_threads(1) == 1);
#endif

    const int64_t n_sims = 6;
    const int n_t = 24, n_v = 1, n_s = 2, n_m = 1;
    std::vector<double> buf(static_cast<size_t>(n_sims) * n_t * n_v * n_s * n_m);
    for (size_t k = 0; k < buf.size(); ++k) {
      buf[k] = std::sin(0.17 * static_cast<double>(k)) + 0.5;
    }
    tvb::PipelineBatchEntry e;
    e.data_f64 = buf.data();
    e.n_sims = n_sims;
    e.n_time = n_t;
    e.n_voi = n_v;
    e.n_space = n_s;
    e.n_modes = n_m;
    e.feature_names = {"mean", "std"};

    const auto r1 = tvb::extract_pipeline_batch({e}, n_sims, false, 0.0f, 1);
    const auto r0 = tvb::extract_pipeline_batch({e}, n_sims, false, 0.0f, 0);
    const auto r_big =
        tvb::extract_pipeline_batch({e}, n_sims, false, 0.0f, 10000);
    CHECK(r0.features.size() == r1.features.size());
    CHECK(r_big.features.size() == r1.features.size());
    for (size_t k = 0; k < r1.features.size(); ++k) {
      CHECK(float_bit_equal(r0.features[k], r1.features[k]));
      CHECK(float_bit_equal(r_big.features[k], r1.features[k]));
    }

    // n_sims == 1 with has_nan_fill = true & n_threads = 4
    std::vector<double> b1(static_cast<size_t>(n_t) * n_s, 1.5);
    tvb::PipelineBatchEntry e1;
    e1.data_f64 = b1.data();
    e1.n_sims = 1;
    e1.n_time = n_t;
    e1.n_voi = 1;
    e1.n_space = n_s;
    e1.n_modes = 1;
    e1.feature_names = {"mean", "mean_ibi"};
    e1.params.fs = 1000.0;
    e1.params.peak_threshold = 50.0;
    const auto r_s1 = tvb::extract_pipeline_batch({e1}, 1, true, -33.25f, 4);
    CHECK(r_s1.n_sims == 1);
    CHECK(r_s1.feature_dim == 4);
    CHECK((r_s1.sim_finite == std::vector<uint8_t>{1u}));
    CHECK(r_s1.features[0] == 1.5f);
    CHECK(r_s1.features[1] == 1.5f);
    CHECK(r_s1.features[2] == -33.25f);
    CHECK(r_s1.features[3] == -33.25f);
  }

  // 4) All-check_only_finiteness batch (feature_dim == 0, n_sims > 0)
  //    AND check_row_finiteness_typed empty-voi_indices fast path (double & float).
  {
    const int64_t n_sims = 5;
    const int n_t = 8, n_v = 2, n_s = 2, n_m = 2;
    const size_t row_sz = static_cast<size_t>(n_t) * n_v * n_s * n_m;
    std::vector<double> buf_d(static_cast<size_t>(n_sims) * row_sz, 0.25);
    std::vector<float> buf_f(static_cast<size_t>(n_sims) * row_sz, -0.5f);

    // Row 0: both finite
    // Row 1: NaN in buf_d VOI 1
    buf_d[1 * row_sz + (3 * n_v + 1) * n_s * n_m + 1] = nan_d;
    // Row 2: -Inf in buf_f VOI 0
    buf_f[2 * row_sz + (5 * n_v + 0) * n_s * n_m + 2] =
        -std::numeric_limits<float>::infinity();
    // Row 3: NaN in buf_f VOI 1
    buf_f[3 * row_sz + (6 * n_v + 1) * n_s * n_m + 0] = nan_f;
    // Row 4: both finite

    tvb::PipelineBatchEntry ed;
    ed.data_f64 = buf_d.data();
    ed.n_sims = n_sims;
    ed.n_time = n_t;
    ed.n_voi = n_v;
    ed.n_space = n_s;
    ed.n_modes = n_m;
    ed.check_only_finiteness = true;  // voi_indices empty -> fast path

    tvb::PipelineBatchEntry ef;
    ef.data_f32 = buf_f.data();
    ef.n_sims = n_sims;
    ef.n_time = n_t;
    ef.n_voi = n_v;
    ef.n_space = n_s;
    ef.n_modes = n_m;
    ef.check_only_finiteness = true;  // voi_indices empty -> fast path

    // Direct check_row_finiteness_typed empty-voi_indices fast path checks
    const auto meta_d = tvb::detail::validate_pipeline_entry(ed, n_sims);
    const auto meta_f = tvb::detail::validate_pipeline_entry(ef, n_sims);
    CHECK(tvb::detail::check_row_finiteness_typed<double>(buf_d.data(), ed, meta_d));
    CHECK(!tvb::detail::check_row_finiteness_typed<double>(buf_d.data() + row_sz, ed, meta_d));
    CHECK(tvb::detail::check_row_finiteness_typed<float>(buf_f.data(), ef, meta_f));
    CHECK(!tvb::detail::check_row_finiteness_typed<float>(buf_f.data() + 2 * row_sz, ef, meta_f));
    CHECK(!tvb::detail::check_row_finiteness_typed<float>(buf_f.data() + 3 * row_sz, ef, meta_f));

    for (int nt : {1, 4}) {
      const auto r_cof =
          tvb::extract_pipeline_batch({ed, ef}, n_sims, true, -9.0f, nt);
      CHECK(r_cof.n_sims == n_sims);
      CHECK(r_cof.feature_dim == 0);
      CHECK(r_cof.features.empty());
      CHECK(r_cof.feature_names.empty());
      CHECK((r_cof.entry_offsets == std::vector<int64_t>{0, 0}));
      CHECK((r_cof.entry_dims == std::vector<int64_t>{0, 0}));
      CHECK((r_cof.sim_finite == std::vector<uint8_t>{1u, 0u, 0u, 0u, 1u}));
    }
  }

  // 5) Row-0 non-finite + has_nan_fill = true: row 0 must NOT be nan-filled,
  //    while finite row 1 IS nan-filled.
  {
    const int64_t n_sims = 2;
    const int n_t = 16, n_s = 2;
    std::vector<double> buf(static_cast<size_t>(n_sims) * n_t * n_s, 1.0);
    // Poison row 0 channel 0 with +Inf; channel 1 remains finite 1.0, mean_ibi is NaN on both.
    buf[0 * n_t * n_s + 2 * n_s + 0] = inf_d;

    tvb::PipelineBatchEntry e;
    e.data_f64 = buf.data();
    e.n_sims = n_sims;
    e.n_time = n_t;
    e.n_voi = 1;
    e.n_space = n_s;
    e.n_modes = 1;
    e.feature_names = {"mean", "mean_ibi"};
    e.params.fs = 1000.0;
    e.params.peak_threshold = 50.0;

    const auto res = tvb::extract_pipeline_batch({e}, n_sims, true, -42.0f, 2);
    CHECK(res.feature_dim == 4);
    CHECK((res.sim_finite == std::vector<uint8_t>{0u, 1u}));
    // Row 0 (non-finite): mean[0] is non-finite (not replaced), mean_ibi stays NaN!
    CHECK(!std::isfinite(res.features[0 * 4 + 0]));
    CHECK(res.features[0 * 4 + 1] == 1.0f);
    CHECK(std::isnan(res.features[0 * 4 + 2]));
    CHECK(std::isnan(res.features[0 * 4 + 3]));
    // Row 1 (finite): mean=[1, 1], mean_ibi filled to [-42, -42]
    CHECK(res.features[1 * 4 + 0] == 1.0f);
    CHECK(res.features[1 * 4 + 1] == 1.0f);
    CHECK(res.features[1 * 4 + 2] == -42.0f);
    CHECK(res.features[1 * 4 + 3] == -42.0f);

    // Safe double->float narrowing for out-of-FLT_MAX finite doubles
    CHECK(std::isinf(tvb::detail::narrow_double_to_float(1e300)) &&
          tvb::detail::narrow_double_to_float(1e300) > 0.0f);
    CHECK(std::isinf(tvb::detail::narrow_double_to_float(-1e300)) &&
          tvb::detail::narrow_double_to_float(-1e300) < 0.0f);
    CHECK(std::isnan(tvb::detail::narrow_double_to_float(nan_d)));
  }

  // 6) Entry validation errors
  {
    tvb::PipelineBatchEntry base;
    base.n_sims = 0;
    base.n_time = 16;
    base.n_voi = 2;
    base.n_space = 3;
    base.n_modes = 1;
    base.feature_names = {"mean"};
    base.params.fs = 100.0;

    // voi_indices = {-1}
    {
      auto e = base;
      e.voi_indices = {-1};
      CHECK_THROWS(tvb::extract_pipeline_batch({e}, 0), std::out_of_range);
    }
    // negative dims
    {
      auto e = base;
      e.n_time = -1;
      CHECK_THROWS(tvb::extract_pipeline_batch({e}, 0), std::invalid_argument);
    }
    {
      auto e = base;
      e.n_voi = -1;
      CHECK_THROWS(tvb::extract_pipeline_batch({e}, 0), std::invalid_argument);
    }
    {
      auto e = base;
      e.n_space = -1;
      CHECK_THROWS(tvb::extract_pipeline_batch({e}, 0), std::invalid_argument);
    }
    // n_modes == 0
    {
      auto e = base;
      e.n_modes = 0;
      CHECK_THROWS(tvb::extract_pipeline_batch({e}, 0), std::invalid_argument);
    }
    // fs <= 0 / NaN for spectral and STFT features
    for (const char *feat : {"welch_psd", "band_coherence", "stft_tokens"}) {
      for (double bad_fs : {0.0, -50.0, nan_d}) {
        auto e = base;
        e.feature_names = {feat};
        e.params.fs = bad_fs;
        CHECK_THROWS(tvb::extract_pipeline_batch({e}, 0), std::invalid_argument);
      }
    }
    // moments order > 4
    {
      auto e = base;
      e.feature_names = {"moments"};
      e.params.order = 5;
      CHECK_THROWS(tvb::extract_pipeline_batch({e}, 0), std::invalid_argument);
    }
    // entropy bins <= 0
    for (int bad_bins : {0, -4}) {
      auto e = base;
      e.feature_names = {"entropy"};
      e.params.bins = bad_bins;
      CHECK_THROWS(tvb::extract_pipeline_batch({e}, 0), std::invalid_argument);
    }
    // mismatched sc_tril for fc_sc_corr (n_space=3 -> n_pairs=3, pass 2)
    {
      auto e = base;
      e.feature_names = {"fc_sc_corr"};
      e.params.sc_tril = {0.5, 0.25};
      CHECK_THROWS(tvb::extract_pipeline_batch({e}, 0), std::invalid_argument);
    }
  }
}

// ---------------------------------------------------------------------------
// 10. ProductPrior::log_prob_batch hoisted constants bit-exact parity
// ---------------------------------------------------------------------------
TEST(product_prior_log_prob_batch_bit_exact_parity) {
  using tvb::infer::PriorKind;
  using tvb::infer::PriorSpec1D;
  using tvb::infer::ProductPrior;

  const double nan_d = std::numeric_limits<double>::quiet_NaN();
  const double inf_d = std::numeric_limits<double>::infinity();

  ProductPrior prior;
  prior.dims.push_back(PriorSpec1D::gamma(2.5, 1.7, "g"));
  prior.dims.push_back(PriorSpec1D::truncated_normal(0.3, 0.8, -1.2, 2.4, "tn"));
  prior.dims.push_back(PriorSpec1D::box_uniform(-3.0, 5.5, "bu"));
  prior.dims.push_back(PriorSpec1D::normal(-0.7, 1.9, "n"));
  prior.dims.push_back(PriorSpec1D::log_normal(0.2, 0.6, "ln"));
  // Extreme-tail TruncatedNormal exercising Mills-ratio fallback
  prior.dims.push_back(
      PriorSpec1D::truncated_normal(0.0, 1.0, 15.0, 16.0, "tn_tail"));

  const size_t D = prior.dims.size();
  const std::vector<std::vector<double>> rows = {
      {1.2, 0.1, 0.0, -0.7, 1.5, 15.25},             // interior
      {0.05, -1.19, -2.99, 4.2, 0.2, 15.99},          // near lower/upper bounds
      {3.7, 2.4, 5.5, -12.3, 8.1, 15.0},              // on closed bounds
      {1e-6, -1.2, -3.0, 0.0, 1.0, 16.0},             // Gamma small, LogNormal=1.0
      {-0.1, 0.3, 1.0, 0.0, 1.0, 15.5},               // Gamma out-of-support
      {1.0, -2.0, 1.0, 0.0, 1.0, 15.5},               // TruncatedNormal < low
      {1.0, 0.3, 6.0, 0.0, 1.0, 15.5},                // BoxUniform > high
      {1.0, 0.3, 1.0, 0.0, 0.0, 15.5},                // LogNormal at 0 (out-of-support)
      {1.0, 0.3, 1.0, nan_d, 1.0, 15.5},              // NaN in Normal
      {nan_d, nan_d, nan_d, nan_d, nan_d, nan_d},     // all NaN
      {inf_d, 0.3, 1.0, -inf_d, 1.0, 15.5},           // infinities
  };

  const int64_t n_sims = static_cast<int64_t>(rows.size());
  std::vector<double> theta_f64(static_cast<size_t>(n_sims) * D);
  std::vector<float> theta_f32(static_cast<size_t>(n_sims) * D);
  for (int64_t i = 0; i < n_sims; ++i) {
    for (size_t j = 0; j < D; ++j) {
      theta_f64[static_cast<size_t>(i) * D + j] = rows[static_cast<size_t>(i)][j];
      theta_f32[static_cast<size_t>(i) * D + j] =
          static_cast<float>(rows[static_cast<size_t>(i)][j]);
    }
  }

  std::vector<double> lp_f64(static_cast<size_t>(n_sims), 0.0);
  std::vector<double> lp_f32(static_cast<size_t>(n_sims), 0.0);
  prior.log_prob_batch(n_sims, theta_f64.data(), lp_f64.data());
  prior.log_prob_batch(n_sims, theta_f32.data(), lp_f32.data());

  for (int64_t i = 0; i < n_sims; ++i) {
    double ref64 = 0.0;
    double ref32 = 0.0;
    for (size_t j = 0; j < D; ++j) {
      ref64 += prior.dims[j].log_prob(theta_f64[static_cast<size_t>(i) * D + j]);
      ref32 += prior.dims[j].log_prob(
          static_cast<double>(theta_f32[static_cast<size_t>(i) * D + j]));
    }
    if (std::isnan(ref64)) {
      CHECK(std::isnan(lp_f64[static_cast<size_t>(i)]));
    } else {
      CHECK(double_bit_equal(lp_f64[static_cast<size_t>(i)], ref64));
    }
    if (std::isnan(ref32)) {
      CHECK(std::isnan(lp_f32[static_cast<size_t>(i)]));
    } else {
      CHECK(double_bit_equal(lp_f32[static_cast<size_t>(i)], ref32));
    }
  }

  // Unvalidated / invalid spec dims must fall back to PriorSpec1D::log_prob identically.
  {
    ProductPrior bad_prior;
    PriorSpec1D bad_norm;
    bad_norm.kind = PriorKind::Normal;
    bad_norm.param_a = 0.0;
    bad_norm.param_b = -1.0;  // invalid sigma <= 0
    bad_prior.dims.push_back(bad_norm);

    PriorSpec1D bad_unif;
    bad_unif.kind = PriorKind::BoxUniform;
    bad_unif.low = 2.0;
    bad_unif.high = 1.0;  // invalid low > high
    bad_prior.dims.push_back(bad_unif);

    PriorSpec1D bad_gamma;
    bad_gamma.kind = PriorKind::Gamma;
    bad_gamma.param_a = -0.5;
    bad_gamma.param_b = 1.0;
    bad_prior.dims.push_back(bad_gamma);

    const std::vector<double> th = {0.5, 1.5, 1.0,  -2.0, 2.5, -1.0};
    std::vector<double> out_lp(2, 0.0);
    bad_prior.log_prob_batch(2, th.data(), out_lp.data());
    for (int i = 0; i < 2; ++i) {
      double ref = 0.0;
      for (size_t j = 0; j < bad_prior.dims.size(); ++j) {
        ref += bad_prior.dims[j].log_prob(th[static_cast<size_t>(i) * 3u + j]);
      }
      if (std::isnan(ref)) {
        CHECK(std::isnan(out_lp[static_cast<size_t>(i)]));
      } else {
        CHECK(double_bit_equal(out_lp[static_cast<size_t>(i)], ref));
      }
    }
  }
}

TEST(llt_cholesky_regularized_inplace_and_nan_eigen) {
  // Construct a 3x3 symmetric matrix whose unregularized Cholesky overwrites
  // rows 0 and 1 before failing at row 2 (diag = -1e-7 <= 0).
  const std::vector<double> A_orig = {
      4.0, 2.0, 2.0,
      2.0, 5.0, 3.0,
      2.0, 3.0, 2.0 - 1e-7,
  };
  std::vector<double> L_oop(9, 0.0);
  double jit_oop = 0.0;
  CHECK(tvb::cde::linalg::llt_cholesky_regularized(3, A_orig.data(),
                                                   L_oop.data(), &jit_oop));
  CHECK(jit_oop > 0.0);

  std::vector<double> A_inplace = A_orig;
  double jit_inp = 0.0;
  CHECK(tvb::cde::linalg::llt_cholesky_regularized(3, A_inplace.data(),
                                                   A_inplace.data(), &jit_inp));
  CHECK(double_bit_equal(jit_inp, jit_oop));
  for (size_t i = 0; i < 9u; ++i) {
    CHECK(double_bit_equal(A_inplace[i], L_oop[i]));
  }
  // Verify L * L^T == A_orig + jit * I
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double dot = 0.0;
      for (int k = 0; k < 3; ++k) {
        dot += A_inplace[static_cast<size_t>(i) * 3u + static_cast<size_t>(k)] *
               A_inplace[static_cast<size_t>(j) * 3u + static_cast<size_t>(k)];
      }
      const double expected =
          A_orig[static_cast<size_t>(i) * 3u + static_cast<size_t>(j)] +
          (i == j ? jit_inp : 0.0);
      CHECK_NEAR(dot, expected, 1e-12);
    }
  }

  // symmetric_jacobi_eigen_desc must propagate NaN rather than returning zeros.
  const double nan_d = std::numeric_limits<double>::quiet_NaN();
  const std::vector<double> A_nan = {1.0, nan_d, nan_d, 1.0};
  std::vector<double> evals(2, 0.0);
  std::vector<double> evecs(4, 0.0);
  tvb::cde::linalg::symmetric_jacobi_eigen_desc(2, A_nan.data(), evals.data(),
                                                evecs.data());
  CHECK(std::isnan(evals[0]) && std::isnan(evals[1]));

  // adam_step validates step_1based >= 1.
  float p_val = 1.0f, g_val = 0.1f, m_val = 0.0f, v_val = 0.0f;
  CHECK_THROWS(tvb::cde::linalg::adam_step<float>(
                   {&p_val}, {&g_val}, {&m_val}, {&v_val}, {1u}, 0, 1e-3),
               std::invalid_argument);
}

TEST(compensated_add_f32_large_cancellation_and_flush) {
  float sum = 1e8f;
  float comp = 1e-3f;
  tvb::math::compensated_add_f32(sum, comp, -1e8f);
  CHECK_NEAR(sum, 1e-3f, 1e-9);
  CHECK_NEAR(comp, 0.0f, 1e-9);

  // Sub-ULP drift at 4096.0f: sum must stay continuously re-centered past 4096.008f.
  float drift_sum = 4096.0f;
  float drift_comp = 0.0f;
  for (int i = 0; i < 250; ++i) {
    tvb::math::compensated_add_f32(drift_sum, drift_comp, 4.096e-5f);
  }
  CHECK(drift_sum > 4096.008f);
  CHECK_NEAR(static_cast<double>(drift_sum) + static_cast<double>(drift_comp),
             4096.01024, 1e-4);

  float s_inf = std::numeric_limits<float>::infinity();
  float c_inf = 1.0f;
  tvb::math::compensated_add_f32(s_inf, c_inf,
                                 -std::numeric_limits<float>::infinity());
  CHECK(std::isnan(s_inf));
  CHECK(c_inf == 0.0f);
}

TEST(dual_pow_inf_atan2_and_hypot_edge_cases) {
  using DualD = tvb::ad::Dual<double, 1>;
  using DualF = tvb::ad::Dual<float, 1>;

  const double inf_d = std::numeric_limits<double>::infinity();
  const float inf_f = std::numeric_limits<float>::infinity();

  const auto make_d = [](double v, double d) {
    DualD r(v);
    r.dot[0] = d;
    return r;
  };
  const auto make_f = [](float v, float d) {
    DualF r(v);
    r.dot[0] = d;
    return r;
  };

  DualD bd = make_d(-0.5, 1.0);
  DualD ed = make_d(inf_d, 0.0);
  DualD pd = tvb::ad::tvb_ad_pow(bd, ed);
  CHECK(pd.val == 0.0);
  CHECK(pd.dot[0] == 0.0);
  DualD pd_mix = tvb::ad::tvb_ad_pow(bd, inf_d);
  CHECK(pd_mix.val == 0.0);
  CHECK(pd_mix.dot[0] == 0.0);

  DualF bf = make_f(-0.5f, 1.0f);
  DualF ef = make_f(inf_f, 0.0f);
  DualF pf = tvb::ad::tvb_ad_pow(bf, ef);
  CHECK(pf.val == 0.0f);
  CHECK(pf.dot[0] == 0.0f);
  DualF pf_mix = tvb::ad::tvb_ad_pow(bf, inf_f);
  CHECK(pf_mix.val == 0.0f);
  CHECK(pf_mix.dot[0] == 0.0f);

  // atan2 under extreme magnitudes (no x*x+y*y overflow/underflow).
  DualD y_huge = make_d(1e200, 1e200);
  DualD x_huge = make_d(1e200, 0.0);
  DualD a_huge = tvb::ad::tvb_ad_atan2(y_huge, x_huge);
  CHECK_NEAR(a_huge.dot[0], 0.5, 1e-12);

  DualD y_tiny = make_d(1e-200, 1e-200);
  DualD x_tiny = make_d(1e-200, 0.0);
  DualD a_tiny = tvb::ad::tvb_ad_atan2(y_tiny, x_tiny);
  CHECK_NEAR(a_tiny.dot[0], 0.5, 1e-12);

  // hypot with large primal & tangent (no intermediate overflow).
  DualD ha = make_d(3e200, 1e200);
  DualD hb = make_d(4e200, 0.0);
  DualD h_res = tvb::ad::tvb_ad_hypot(ha, hb);
  CHECK_NEAR(h_res.val, 5e200, 1e188);
  CHECK_NEAR(h_res.dot[0], 0.6e200, 1e188);
}

TEST(codim3_arc_collinear_rejection_and_rsfhn_nu_validation) {
  // Collinear endpoints must return false and leave dst params untouched.
  std::vector<float> params(19, -999.0f);
  const float collinear[6] = {1.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f};
  CHECK(!tvb::models::configure_codim3_arc_from_endpoints(
      "EpileptorCodim3", -1, params.data(), 13u, collinear, 6u));
  for (int i = 7; i < 13; ++i) {
    CHECK(params[static_cast<size_t>(i)] == -999.0f);
  }

  const float valid_ep[6] = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
  CHECK(tvb::models::configure_codim3_arc_from_endpoints(
      "EpileptorCodim3", -1, params.data(), 13u, valid_ep, 6u));
  CHECK(std::isfinite(params[7]) && std::isfinite(params[12]));

  // ReducedSet* requires nu >= 2 and nv >= 2.
  double rs_params[12] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
                          1.0, 0.0, 1.0, 1.0, 1.0, 0.0};
  double drv_out[64] = {};
  CHECK_THROWS(tvb::ir::ad::recompute_rsfhn_derived<double>(rs_params, 1, 1, 2,
                                                            drv_out),
               std::invalid_argument);
  CHECK_THROWS(tvb::ir::ad::recompute_rsfhn_derived<double>(rs_params, 1, 2, 1,
                                                            drv_out),
               std::invalid_argument);
  CHECK_THROWS(tvb::ir::ad::recompute_rshr_derived<double>(rs_params, 1, 1, 2,
                                                           true, drv_out),
               std::invalid_argument);
  CHECK_THROWS(tvb::ir::ad::cached_norm_quantile_grid(0),
               std::invalid_argument);
  const auto &q1 = tvb::ir::ad::cached_norm_quantile_grid(1);
  CHECK(q1.n == 1 && q1.q.size() == 1u);
  CHECK_NEAR(q1.q[0], 0.0, 1e-12);
}

TEST(expr_program_eval_simd_throw_and_opcode_constant_parity) {
  tvb::models::CustomExprModelSpec spec;
  spec.name = "UnitTestEdgeParityModel";
  spec.svar_names = {"x0", "x1"};
  spec.parm_names = {"p0", "p1"};
  spec.cvar_names = {"c0"};
  spec.cvar_indices = {0};
  spec.constants = {{"big_c", 1e300}};
  spec.dfun_exprs = {
      "where(x0 > 0.0, log1p(abs(x0)) + expm1(0.1 * x1) + cbrt(x0) + "
      "tanh(p0) + sinh(0.2 * p1) + cosh(0.1 * p0) + atan(x0) + "
      "asin(clip(x1, -0.5, 0.5)) + acos(clip(x1, -0.5, 0.5)) + "
      "erf(x0) + erfc(x1) + atan2(x0, p0) + hypot(x0, x1) + "
      "copysign(x0, p1) + fmod(x0, 2.5), min(x0, max(x1, p0)))",
      "isfinite(big_c) + isinf(big_c) + isnan(big_c) + p1 * x1 + c0"};
  auto prog = tvb::models::ExprProgram::compile(spec);
  CHECK(prog != nullptr);
  CHECK(prog->consts_f64().size() == prog->consts_f32().size());

  // eval_simd<0> with Wn <= 0 must throw even when n_node == 0.
  float dummy = 0.0f;
  CHECK_THROWS(
      prog->eval_simd<0>(&dummy, &dummy, 0, 1, nullptr, nullptr, 2, nullptr, 0, 0),
      std::invalid_argument);
  CHECK_THROWS(
      prog->eval_simd<0>(&dummy, &dummy, 2, 1, nullptr, nullptr, 2, nullptr, 0, -2),
      std::invalid_argument);

  // Verify WGSL/MSL literal emission handles 1e300 without overflow UB.
  const std::string wgsl = prog->emit_wgsl_sweep_kernel(2, 1, 2, 0);
  const std::string msl = prog->emit_msl_sweep_kernel(2, 1, 2, 0);
  CHECK(!wgsl.empty() && !msl.empty());

  // Multi-mode (n_modes=3, n_node=7 -> 21 node-modes across <16>, <4>, <1> tiles)
  // parity between eval_simd<1>, eval_simd<0>(Wn=3), and eval_scalar<float>.
  const int n_node = 7;
  const int n_modes = 3;
  const int n_svar = 2;
  const int n_cvar = 1;
  const int n_parm = 2;
  const size_t x_sz = static_cast<size_t>(n_svar * n_node * n_modes);
  const size_t c_sz = static_cast<size_t>(n_cvar * n_node * n_modes);
  const size_t p_sz = static_cast<size_t>(n_node * n_parm);

  std::vector<float> x(x_sz), c(c_sz), p(p_sz);
  for (size_t i = 0; i < x_sz; ++i) x[i] = 0.15f + 0.03f * static_cast<float>(i % 11u);
  for (size_t i = 0; i < c_sz; ++i) c[i] = -0.2f + 0.05f * static_cast<float>(i % 7u);
  for (size_t i = 0; i < p_sz; ++i) p[i] = 0.4f + 0.1f * static_cast<float>(i % 5u);

  std::vector<float> dx_w1(x_sz, 0.0f);
  std::vector<float> dx_ref(x_sz, 0.0f);
  prog->eval_simd<1>(dx_w1.data(), x.data(), n_node, n_modes, c.data(), p.data(),
                     n_parm, nullptr, 0);
  for (int j = 0; j < n_node; ++j) {
    for (int m = 0; m < n_modes; ++m) {
      prog->eval_scalar<float>(dx_ref.data(), x.data(), j, m, n_node, n_modes,
                               c.data(), p.data(), n_parm, nullptr);
    }
  }
  for (size_t i = 0; i < x_sz; ++i) {
    CHECK_NEAR(dx_w1[i], dx_ref[i], 1e-5);
  }

  // Test Wn=3 lane broadcast parity and fmod(x, +Inf) AD derivative.
  const int Wn = 3;
  std::vector<float> x_w3(x_sz * static_cast<size_t>(Wn));
  std::vector<float> c_w3(c_sz * static_cast<size_t>(Wn));
  std::vector<float> p_w3(p_sz * static_cast<size_t>(Wn));
  std::vector<float> dx_w3(x_sz * static_cast<size_t>(Wn), 0.0f);
  for (size_t i = 0; i < x_sz; ++i) {
    for (int w = 0; w < Wn; ++w) x_w3[i * static_cast<size_t>(Wn) + static_cast<size_t>(w)] = x[i];
  }
  for (size_t i = 0; i < c_sz; ++i) {
    for (int w = 0; w < Wn; ++w) c_w3[i * static_cast<size_t>(Wn) + static_cast<size_t>(w)] = c[i];
  }
  for (size_t i = 0; i < p_sz; ++i) {
    for (int w = 0; w < Wn; ++w) p_w3[i * static_cast<size_t>(Wn) + static_cast<size_t>(w)] = p[i];
  }
  prog->eval_simd<0>(dx_w3.data(), x_w3.data(), n_node, n_modes, c_w3.data(),
                     p_w3.data(), n_parm, nullptr, 0, Wn);
  for (size_t i = 0; i < x_sz; ++i) {
    for (int w = 0; w < Wn; ++w) {
      CHECK_NEAR(dx_w3[i * static_cast<size_t>(Wn) + static_cast<size_t>(w)],
                 dx_ref[i], 1e-5);
    }
  }

  // fmod(x, +Inf) AD tangent must equal dx/dx == 1.0.
  tvb::models::CustomExprModelSpec fmod_spec;
  fmod_spec.name = "UnitTestFmodInf";
  fmod_spec.svar_names = {"x"};
  fmod_spec.parm_names = {"m"};
  fmod_spec.cvar_indices = {0};
  fmod_spec.dfun_exprs = {"fmod(x, m)"};
  auto fmod_prog = tvb::models::ExprProgram::compile(fmod_spec);
  using DualD = tvb::ad::Dual<double, 1>;
  DualD x_d(1.75);
  x_d.dot[0] = 1.0;
  DualD m_d(std::numeric_limits<double>::infinity());
  DualD dx_d(0.0);
  fmod_prog->eval_scalar<DualD>(&dx_d, &x_d, 0, 0, 1, 1, nullptr, &m_d, 1, nullptr);
  CHECK_NEAR(dx_d.val, 1.75, 1e-12);
  CHECK_NEAR(dx_d.dot[0], 1.0, 1e-12);
}

TEST(group2_expr_vm_and_features_fixes) {
  // 1. expr_vm: 0 * NaN (constant and runtime) must NOT fold to 0.0.
  {
    tvb::models::CustomExprModelSpec spec;
    spec.name = "UnitTestMulZeroNan";
    spec.svar_names = {"x", "y"};
    spec.cvar_indices = {0};
    spec.dfun_exprs = {"0.0 * sqrt(-1.0)", "0.0 * y"};
    auto prog = tvb::models::ExprProgram::compile(spec);
    double x[2] = {1.0, std::numeric_limits<double>::quiet_NaN()};
    double dx[2] = {0.0, 0.0};
    double c[1] = {0.0};
    prog->eval_scalar<double>(&dx[0], x, 0, 0, 1, 1, c, nullptr, 0, nullptr);
    CHECK(std::isnan(dx[0]));
    CHECK(std::isnan(dx[1]));
  }

  // 2. expr_vm: n_lc_channels == 0 must override prog.n_lc() (not fall back to prog.n_lc()).
  {
    tvb::models::CustomExprModelSpec spec;
    spec.name = "UnitTestLcZeroOverride";
    spec.svar_names = {"x"};
    spec.cvar_indices = {0};
    spec.n_lc_channels = 1;
    spec.lc_names = {"lc0"};
    spec.dfun_exprs = {"-x + lc0"};
    auto prog = tvb::models::ExprProgram::compile(spec);
    CHECK(prog->n_lc() == 1);
    const std::string wgsl_zero = prog->emit_wgsl_sweep_kernel(1, 1, 0, 0);
    const std::string wgsl_auto = prog->emit_wgsl_sweep_kernel(1, 1, 0, -1);
    CHECK(wgsl_zero.find("lc_base + 0u") == std::string::npos);
    CHECK(wgsl_auto.find("lc_base + 0u") != std::string::npos);
    const std::string msl_zero = prog->emit_msl_sweep_kernel(1, 1, 0, 0);
    const std::string msl_auto = prog->emit_msl_sweep_kernel(1, 1, 0, -1);
    CHECK(msl_zero.find("lc_base + 0u") == std::string::npos);
    CHECK(msl_auto.find("lc_base + 0u") != std::string::npos);
  }

  // 3. spectrum_auc boundary tolerance (1e-12) and psd_raw non-finite row guard.
  {
    constexpr int N_t = 32;
    std::vector<double> ts(2u * N_t, 0.0);
    for (int t = 0; t < N_t; ++t) {
      const double phase = 2.0 * 3.14159265358979323846 * 4.0 *
                           static_cast<double>(t) / 32.0;
      ts[static_cast<size_t>(t)] = std::sin(phase);
      ts[static_cast<size_t>(N_t + t)] = std::sin(phase);
    }

    tvb::FeatureParams fp_exact;
    fp_exact.fs = 32.0;
    fp_exact.welch_nperseg = 32;
    fp_exact.welch_noverlap = 0;
    fp_exact.has_band = true;
    fp_exact.lo = 4.0;
    fp_exact.hi = 5.0;

    tvb::FeatureParams fp_eps = fp_exact;
    fp_eps.lo = 4.0 + 5e-13;
    fp_eps.hi = 5.0 - 5e-13;

    const auto out_exact = tvb::compute_batch_features_nd<double>(
        ts.data(), 1, 2, 1, N_t, {"spectrum_auc"}, fp_exact);
    const auto out_eps = tvb::compute_batch_features_nd<double>(
        ts.data(), 1, 2, 1, N_t, {"spectrum_auc"}, fp_eps);
    CHECK(out_exact.size() == 1u && out_eps.size() == 1u);
    CHECK(out_exact[0].data.size() == 2u && out_eps[0].data.size() == 2u);
    CHECK(out_exact[0].data[0] > 0.0);
    CHECK_NEAR(out_eps[0].data[0], out_exact[0].data[0], 1e-12);
    CHECK_NEAR(out_eps[0].data[1], out_exact[0].data[1], 1e-12);

    // Non-finite sample in series 0 should yield NaN in psd_raw for series 0 only.
    ts[3] = std::numeric_limits<double>::infinity();
    const auto out_psd = tvb::compute_batch_features_nd<double>(
        ts.data(), 1, 2, 1, N_t, {"psd_raw"}, fp_exact);
    CHECK(out_psd.size() == 1u);
    const int nf = out_psd[0].n_freq;
    CHECK(nf > 0);
    for (int k = 0; k < nf; ++k) {
      CHECK(std::isnan(out_psd[0].data[static_cast<size_t>(k)]));
      CHECK(std::isfinite(out_psd[0].data[static_cast<size_t>(nf + k)]));
    }
  }

  // 4. extract_pipeline_batch rejects mismatched stft_token_shape across entries.
  {
    std::vector<float> buf0(64u, 0.1f);
    std::vector<float> buf1(128u, 0.2f);
    tvb::PipelineBatchEntry e0;
    e0.data_f32 = buf0.data();
    e0.n_sims = 1;
    e0.n_time = 64;
    e0.n_voi = 1;
    e0.n_space = 1;
    e0.n_modes = 1;
    e0.params.fs = 64.0;
    e0.params.stft_win_samples = 32;
    e0.params.stft_hop_samples = 16;
    e0.params.stft_f_max_hz = 16.0;
    e0.feature_names = {"stft_tokens"};

    tvb::PipelineBatchEntry e1 = e0;
    e1.data_f32 = buf1.data();
    e1.n_time = 128;

    bool threw = false;
    try {
      (void)tvb::extract_pipeline_batch({e0, e1}, 1);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    CHECK(threw);
  }
}

}  // namespace

int main() {
  int passed = 0;
  for (const auto &tc : registry()) {
    const int before = g_failures;
    tc.fn();
    if (g_failures == before) {
      std::cout << "[PASS] " << tc.name << "\n";
      ++passed;
    } else {
      std::cerr << "[FAIL] " << tc.name << "\n";
    }
  }
  std::cout << passed << "/" << registry().size() << " tests passed";
  if (g_failures > 0) {
    std::cout << " (" << g_failures << " assertion failures)";
  }
  std::cout << "\n";
  return (g_failures == 0) ? 0 : 1;
}
