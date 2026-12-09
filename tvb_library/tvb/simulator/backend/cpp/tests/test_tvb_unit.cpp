// Standalone pure-C++17 unit tests for TVB C++ backend core headers.
// Zero Python / nanobind / external test-framework dependencies.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "../tvb_abi.hpp"
#include "../tvb_balloon_windkessel.hpp"
#include "../tvb_features.hpp"
#include "../tvb_isa_probe.hpp"
#include "../tvb_rng.hpp"
#include "../tvb_stim.hpp"
#include "../src/tvb_equations.hpp"
#include "../src/tvb_feature_registry.hpp"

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

  // Variance sanity over 4000 OU steps: eta ~ N(0, 1), out = sqrt(dt/ntau) * eta.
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
    const double dt_sqrt_lambda = dt * std::sqrt(1.0 / ntau);
    CHECK_NEAR(E, 0x1.e7078b0a726a6p-1, 1e-15);
    CHECK_NEAR(sqrt_1_E2, 0x1.3be350f5bc224p-2, 1e-15);
    CHECK_NEAR(dt_sqrt_lambda, 0x1.43d136248490fp-3, 1e-15);

    tvb::NumPyMT19937 mt(42u);
    double eta[6] = {};
    mt.fill_normals_f64(eta, 6);

    const double expected_steps[3][6] = {
        {0x1.36c06f7b0a4a8p-3, 0x1.1093e641c604cp-6, 0x1.3136c0319dd12p-4,
         0x1.05aa01d528189p-2, -0x1.d9aaf30affeb0p-5, -0x1.da9245844b34dp-5},
        {0x1.3fc4320372dcap-3, -0x1.3d6c8265b0915p-4, -0x1.b246888d71ccbp-7,
         0x1.b9a30788d5f53p-3, -0x1.aba1c4eded8d7p-4, -0x1.45dcc5e6a3345p-5},
        {0x1.aaeec74b0725ap-4, -0x1.240cd12fa4bbap-3, 0x1.e25b095b8146ep-5,
         0x1.8d8b69c3b678bp-3, -0x1.8948f116409ecp-4, -0x1.b7a0dddb5fab3p-4},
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
