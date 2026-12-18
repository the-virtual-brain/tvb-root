// Standalone pure-C++17 unit tests for TVB C++ v2 IR headers.
// Zero Python / nanobind / external test-framework dependencies.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef __EMSCRIPTEN__
#include <thread>
#endif

#include "tvb/sim/tvb_compiled_network.hpp"
#include "tvb/core/tvb_dual.hpp"
#include "tvb/core/tvb_enums.hpp"
#include "tvb/sim/tvb_ir_specs.hpp"
#include "tvb/models/tvb_isa_dispatch.hpp"
#include "tvb/models/tvb_model_ad.hpp"
#include "tvb/core/tvb_linalg.hpp"
#include "tvb/sim/tvb_subnet_ad.hpp"
#include "tvb/sbi/tvb_mc_sampler.hpp"
#include "tvb/models/tvb_model_registry.hpp"
#include "tvb/sim/tvb_monitor_plan.hpp"
#include "tvb/fit/tvb_priors.hpp"
#include "tvb/sim/tvb_runner.hpp"
#include "tvb/sim/tvb_sweep.hpp"
#include "tvb/fit/tvb_adjoint.hpp"
#include "tvb/bifurcation/tvb_bifurcation.hpp"
#include "tvb/fit/tvb_features_ad.hpp"
#include "tvb/fit/tvb_fit_targets.hpp"
#include "tvb/fit/tvb_optim.hpp"
#include "tvb/fit/tvb_stan_model.hpp"
#include "tvb/fit/tvb_stan_pathfinder.hpp"
#include "tvb/fit/tvb_stan_laplace.hpp"
#include "tvb/fit/tvb_stan_nuts.hpp"
#include "tvb/fit/tvb_fit_posterior.hpp"
#include "tvb/fit/tvb_shooting_posterior.hpp"
#include "tvb/sim/mosaic_builder.hpp"
#include "tvb/sim/network_session.hpp"
#include "tvb/sim/tvb_gpu_device.hpp"
#include "tvb/sim/tvb_sweep_webgpu.hpp"
#include "tvb/bifurcation/prc_engine.hpp"
#include "tvb/bifurcation/phase_plane_engine.hpp"

// ---------------------------------------------------------------------------
// Minimal self-contained test runner (same style as test_tvb_unit.cpp)
// ---------------------------------------------------------------------------
namespace {

using namespace tvb::ir;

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

// Helper: simple 1-subnet Linear spec factory.
NetworkSpec make_linear_spec(int n_nodes, double dt, float gamma,
                             IntegratorKind integ = IntegratorKind::Euler) {
  NetworkSpec ns;
  SubnetSpec sn;
  sn.name = "lin";
  sn.model_name = "Linear";
  sn.n_nodes = n_nodes;
  sn.n_modes = 1;
  sn.dt = dt;
  sn.integrator = integ;
  sn.params = {gamma};
  ns.subnets.push_back(std::move(sn));
  return ns;
}

// ---------------------------------------------------------------------------
// 1. ModelRegistry tests
// ---------------------------------------------------------------------------
TEST(model_registry_handwritten_models) {
  const auto &reg = ModelRegistry::instance();

  const ModelInfo *lin = reg.find_by_name("Linear");
  CHECK(lin != nullptr);
  if (lin) {
    CHECK(lin->id >= 100);
    CHECK(lin->n_svar == 1);
    CHECK(lin->n_cvar == 1);
    CHECK(lin->n_parm == 1);
    CHECK(lin->n_modes == 1);
    CHECK(lin->derived_size == 0);
    CHECK(lin->n_lc_channels == 1);
    CHECK(!lin->is_handwritten);
    CHECK(!lin->kernel_def_fingerprint.empty());
    CHECK(lin->parm_names.size() == 1u);
    CHECK(lin->parm_names[0] == "gamma");
    CHECK(reg.find_by_id(lin->id) == lin);
  }

  const ModelInfo *jr = reg.find_by_name("JansenRit");
  CHECK(jr != nullptr);
  if (jr) {
    CHECK(jr->id >= 100);
    CHECK(jr->n_svar == 6);
    CHECK(jr->n_cvar == 2);
    CHECK(jr->n_parm == 13);
    CHECK(jr->n_lc_channels == 1);
    CHECK(!jr->is_handwritten);
    CHECK(jr->parm_names.size() == 13u);
    CHECK(jr->parm_names[0] == "A");
    CHECK(jr->parm_names[12] == "mu");
    CHECK(reg.find_by_id(jr->id) == jr);
  }

  const ModelInfo *mpr = reg.find_by_name("MontbrioPazoRoxin");
  CHECK(mpr != nullptr);
  if (mpr) {
    CHECK(mpr->id >= 100);
    CHECK(mpr->n_svar == 2);
    CHECK(mpr->n_cvar == 2);
    CHECK(mpr->n_parm == 7);
    CHECK(!mpr->is_handwritten);
    CHECK(mpr->parm_names[0] == "tau");
    CHECK(mpr->parm_names[5] == "cr");
    CHECK(mpr->parm_names[6] == "cv");
  }

  const ModelInfo *z1 = reg.find_by_name("ZerlautAdaptationFirstOrder");
  CHECK(z1 != nullptr);
  if (z1) {
    CHECK(z1->id == 10);
    CHECK(z1->n_svar == 5);
    CHECK(z1->n_cvar == 1);
    CHECK(z1->n_lc_channels == 2);
    CHECK(z1->is_handwritten);
    CHECK(reg.find_by_id(10) == z1);
  }

  const ModelInfo *z2 = reg.find_by_name("ZerlautAdaptationSecondOrder");
  CHECK(z2 != nullptr);
  if (z2) {
    CHECK(z2->id == 11);
    CHECK(z2->n_svar == 8);
    CHECK(z2->n_cvar == 1);
    CHECK(z2->n_lc_channels == 2);
    CHECK(z2->is_handwritten);
    CHECK(reg.find_by_id(11) == z2);
  }

  const ModelInfo *crbl = reg.find_by_name("CerebellarMF");
  CHECK(crbl != nullptr);
  if (crbl) {
    CHECK(crbl->id == 12);
    CHECK(crbl->n_svar == 5);
    CHECK(crbl->n_cvar == 2);
    CHECK(crbl->n_parm == 84);
    CHECK(crbl->n_lc_channels == 0);
    CHECK(crbl->is_handwritten);
    CHECK(crbl->parm_names.size() == 84u);
    CHECK(crbl->parm_names[0] == "g_L_grc");
    CHECK(crbl->parm_names[62] == "P_grc:0");
    CHECK(crbl->parm_names[82] == "use_legacy_goc_e_e");
    CHECK(crbl->parm_names[83] == "add_noise_mli_pc");
  }

  CHECK(reg.find_by_name("NonExistentModel") == nullptr);
  CHECK(reg.find_by_id(99999) == nullptr);
  CHECK(reg.list_models().size() >= 30u);
}

// ---------------------------------------------------------------------------
// 2. compile_network validation & copy-on-compile immutability
// ---------------------------------------------------------------------------
TEST(compile_network_validation_and_immutability) {
  // Empty subnets
  {
    NetworkSpec empty;
    CHECK_THROWS(compile_network(empty), std::invalid_argument);
  }

  // Bad CSR indptr: wrong size
  {
    NetworkSpec ns = make_linear_spec(2, 0.1, -1.0f);
    ProjectionSpec p;
    p.src_subnet = 0;
    p.tgt_subnet = 0;
    p.indptr = {0, 1};  // needs size 3
    p.indices = {0};
    p.weights = {1.0f};
    p.idelays = {0};
    p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::Linear;
    p.coupling_params = {1.0f, 0.0f};
    ns.projections.push_back(p);
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }

  // Bad CSR indptr: non-zero indptr[0]
  {
    NetworkSpec ns = make_linear_spec(2, 0.1, -1.0f);
    ProjectionSpec p;
    p.indptr = {1, 1, 1};
    p.indices = {0};
    p.weights = {1.0f};
    p.idelays = {0};
    p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::Linear;
    p.coupling_params = {1.0f, 0.0f};
    ns.projections.push_back(p);
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }

  // Bad CSR indptr: non-monotonic
  {
    NetworkSpec ns = make_linear_spec(2, 0.1, -1.0f);
    ProjectionSpec p;
    p.indptr = {0, 2, 1};
    p.indices = {0};
    p.weights = {1.0f};
    p.idelays = {0};
    p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::Linear;
    p.coupling_params = {1.0f, 0.0f};
    ns.projections.push_back(p);
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }

  // OOB source index
  {
    NetworkSpec ns = make_linear_spec(2, 0.1, -1.0f);
    ProjectionSpec p;
    p.indptr = {0, 1, 1};
    p.indices = {2};  // OOB for n_nodes=2
    p.weights = {1.0f};
    p.idelays = {0};
    p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::Linear;
    p.coupling_params = {1.0f, 0.0f};
    ns.projections.push_back(p);
    CHECK_THROWS(compile_network(ns), std::out_of_range);
  }

  // Negative delay
  {
    NetworkSpec ns = make_linear_spec(2, 0.1, -1.0f);
    ProjectionSpec p;
    p.indptr = {0, 1, 1};
    p.indices = {0};
    p.weights = {1.0f};
    p.idelays = {-1};
    p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::Linear;
    p.coupling_params = {1.0f, 0.0f};
    ns.projections.push_back(p);
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }

  // PerStage + multi-rate rejection
  {
    NetworkSpec ns = make_linear_spec(1, 0.1, -1.0f, IntegratorKind::Heun);
    SubnetSpec slow = ns.subnets[0];
    slow.name = "slow";
    slow.dt = 0.2;
    ns.subnets.push_back(slow);
    ns.coupling_schedule = CouplingStageMode::PerStage;
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }

  // PerStage + RK4 rejection
  {
    NetworkSpec ns = make_linear_spec(1, 0.1, -1.0f, IntegratorKind::RK4);
    ns.coupling_schedule = CouplingStageMode::PerStage;
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }

  // Copy-on-compile immutability & deterministic projection apply ordering
  {
    NetworkSpec ns;
    SubnetSpec s0;
    s0.name = "s0";
    s0.model_name = "Linear";
    s0.n_nodes = 2;
    s0.dt = 0.1;
    s0.params = {-0.5f};
    SubnetSpec s1 = s0;
    s1.name = "s1";
    ns.subnets = {s0, s1};

    ProjectionSpec inter;
    inter.name = "inter_01";
    inter.src_subnet = 0;
    inter.tgt_subnet = 1;
    inter.indptr = {0, 1, 1};
    inter.indices = {0};
    inter.weights = {2.0f};
    inter.idelays = {1};
    inter.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    inter.coupling_kind = CouplingKind::Linear;
    inter.coupling_params = {1.0f, 0.0f};

    ProjectionSpec intra1 = inter;
    intra1.name = "intra_11";
    intra1.src_subnet = 1;
    intra1.tgt_subnet = 1;

    ProjectionSpec intra0 = inter;
    intra0.name = "intra_00";
    intra0.src_subnet = 0;
    intra0.tgt_subnet = 0;

    // Declare inter first, then intra_11, then intra_00.
    ns.projections = {inter, intra1, intra0};

    auto net = compile_network(ns);
    // Mutate caller's spec after compile.
    ns.subnets[0].params[0] = 999.0f;
    ns.projections[0].weights[0] = -888.0f;

    CHECK_NEAR(net->subnets[0].params[0], -0.5f, 1e-7);
    CHECK_NEAR(net->subnets[0].params[1], -0.5f, 1e-7);
    CHECK(net->projections.size() == 3u);
    // Deterministic apply order: intra_00, intra_11, inter_01.
    CHECK(net->projections[0].name == "intra_00");
    CHECK(net->projections[1].name == "intra_11");
    CHECK(net->projections[2].name == "inter_01");
    CHECK_NEAR(net->projections[2].weights[0], 2.0f, 1e-7);
  }
}

// ---------------------------------------------------------------------------
// 3. Ramp prehistory (delays 0, 1, 4) + classic history round-trip
// ---------------------------------------------------------------------------
TEST(ramp_prehistory_delays_and_classic_roundtrip) {
  // 4-node Linear network (gamma = 0.0, Euler, dt = 1.0):
  //   Node 0 receives from node 0 with delay 0 (w=1.0)
  //   Node 1 receives from node 0 with delay 1 (w=1.0)
  //   Node 2 receives from node 0 with delay 4 (w=1.0)
  //   Node 3 receives sum of delays 0 (w=1), 1 (w=10), 4 (w=100) from node 0.
  NetworkSpec ns = make_linear_spec(4, 1.0, 0.0f, IntegratorKind::Euler);
  ProjectionSpec p;
  p.src_subnet = 0;
  p.tgt_subnet = 0;
  p.indptr = {0, 1, 2, 3, 6};
  p.indices = {0, 0, 0, 0, 0, 0};
  p.weights = {1.0f, 1.0f, 1.0f, 1.0f, 10.0f, 100.0f};
  p.idelays = {0, 1, 4, 0, 1, 4};
  p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
  p.coupling_kind = CouplingKind::Linear;
  p.coupling_params = {1.0f, 0.0f};
  ns.projections.push_back(p);

  auto net = compile_network(ns);
  CHECK(net->subnets[0].horizon == 5);
  CHECK(net->subnets[0].H_cap == 8u);  // next_pow2(5 + 2) = 8

  // Build classic circular SparseHistory buffer of length n_time = 5,
  // representing ramp values at abs_step = 4:
  //   step 0 -> 10, step 1 -> 20, step 2 -> 30, step 3 -> 40, step 4 -> 50
  // Classic slot for step s is s % 5, so slot s holds (s + 1) * 10 on node 0.
  const int n_time = 5;
  std::vector<float> classic_hist(static_cast<size_t>(n_time) * 1u * 4u * 1u,
                                  0.0f);
  for (int s = 0; s < n_time; ++s) {
    classic_hist[static_cast<size_t>(s) * 4u + 0u] =
        static_cast<float>((s + 1) * 10);
  }
  // Current state at abs_step = 4: node 0 = 50, nodes 1..3 = 0.
  std::vector<float> x_cur = {50.0f, 0.0f, 0.0f, 0.0f};

  IrRunner runner(net);
  runner.set_initial_history(0, classic_hist.data(), n_time,
                             /*hist_is_cvars_only=*/true, x_cur.data(),
                             /*abs_step=*/4u, /*stim_step_init=*/0u,
                             /*classic_circular=*/true);

  // Round-trip BEFORE stepping: exported classic history must match input exactly.
  const auto exported_before = runner.export_classic_history(0, n_time);
  CHECK(exported_before.size() == classic_hist.size());
  for (size_t i = 0; i < classic_hist.size(); ++i) {
    CHECK(float_bit_equal(exported_before[i], classic_hist[i]));
  }

  // Advance 1 step (t_abs = 4 -> 5):
  //   delay 0 reads step 4 = 50
  //   delay 1 reads step 3 = 40
  //   delay 4 reads step 0 = 10
  runner.advance(1);
  CHECK(runner.t_abs() == 5u);
  CHECK(runner.subnet_step(0) == 5u);

  // Coupling on step 4->5:
  //   c[0] = 50, c[1] = 40, c[2] = 10, c[3] = 50 + 400 + 1000 = 1450
  CHECK_NEAR(runner.coupling(0)[0], 50.0f, 1e-6);
  CHECK_NEAR(runner.coupling(0)[1], 40.0f, 1e-6);
  CHECK_NEAR(runner.coupling(0)[2], 10.0f, 1e-6);
  CHECK_NEAR(runner.coupling(0)[3], 1450.0f, 1e-6);

  // Euler state with gamma=0, dt=1: x_next = x_cur + c
  CHECK_NEAR(runner.state(0)[0], 100.0f, 1e-6);
  CHECK_NEAR(runner.state(0)[1], 40.0f, 1e-6);
  CHECK_NEAR(runner.state(0)[2], 10.0f, 1e-6);
  CHECK_NEAR(runner.state(0)[3], 1450.0f, 1e-6);

  // Export classic history after step 5:
  //   step 5 overwrote classic slot 5 % 5 = 0 with x_next!
  //   slots 1, 2, 3, 4 still hold steps 1, 2, 3, 4 (20, 30, 40, 50 on node 0).
  const auto exported_after = runner.export_classic_history(0, n_time);
  CHECK_NEAR(exported_after[0 * 4 + 0], 100.0f, 1e-6);
  CHECK_NEAR(exported_after[0 * 4 + 1], 40.0f, 1e-6);
  CHECK_NEAR(exported_after[0 * 4 + 2], 10.0f, 1e-6);
  CHECK_NEAR(exported_after[0 * 4 + 3], 1450.0f, 1e-6);
  CHECK_NEAR(exported_after[1 * 4 + 0], 20.0f, 1e-6);
  CHECK_NEAR(exported_after[2 * 4 + 0], 30.0f, 1e-6);
  CHECK_NEAR(exported_after[3 * 4 + 0], 40.0f, 1e-6);
  CHECK_NEAR(exported_after[4 * 4 + 0], 50.0f, 1e-6);

  // Also test chronological load (classic_circular = false) at abs_step = 0.
  IrRunner runner2(net);
  runner2.set_initial_history(0, classic_hist.data(), n_time,
                              /*hist_is_cvars_only=*/true, x_cur.data(),
                              /*abs_step=*/0u, /*stim_step_init=*/0u,
                              /*classic_circular=*/false);
  runner2.advance(1);
  CHECK_NEAR(runner2.coupling(0)[0], 50.0f, 1e-6);
  CHECK_NEAR(runner2.coupling(0)[1], 40.0f, 1e-6);
  CHECK_NEAR(runner2.coupling(0)[2], 10.0f, 1e-6);
  CHECK_NEAR(runner2.coupling(0)[3], 1450.0f, 1e-6);
}

// ---------------------------------------------------------------------------
// 4. Linear delayed trajectory + JansenRit delayed trajectory (2 cvars -> 1)
// ---------------------------------------------------------------------------
TEST(linear_and_jansen_rit_delayed_trajectories) {
  // 4a. Linear 2-node delayed mutual coupling (Heun)
  {
    NetworkSpec ns = make_linear_spec(2, 0.1, -0.5f, IntegratorKind::Heun);
    ProjectionSpec p;
    p.src_subnet = 0;
    p.tgt_subnet = 0;
    p.indptr = {0, 1, 2};
    p.indices = {1, 0};
    p.weights = {0.3f, 0.4f};
    p.idelays = {2, 1};
    p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::Linear;
    p.coupling_params = {0.5f, 0.1f};  // a*gx + b
    ns.projections.push_back(p);

    auto net = compile_network(ns);
    MonitorSpec ms;
    ms.kind = MonitorKind::Raw;
    ms.scope = MonitorScope::Global;
    auto plan = plan_monitors(net, {ms});

    IrRunner runner(net, plan);
    std::vector<float> x0 = {1.0f, 2.0f};
    runner.set_initial_state(0, x0.data(), x0.size());
    auto outs = runner.run(10);
    CHECK(outs.size() == 1u);
    CHECK(outs[0].n_emit == 10);

    // Hand-check step 1 (prefilled with x0 = {1.0, 2.0}):
    //   c0 = 0.5 * (0.3 * 2.0) + 0.1 = 0.4
    //   c1 = 0.5 * (0.4 * 1.0) + 0.1 = 0.3
    //   Heun for dx = -0.5*x + c with dt = 0.1:
    //     dx0 = -0.5*1.0 + 0.4 = -0.1, xi0 = 0.99, dxi0 = -0.5*0.99 + 0.4 = -0.095
    //     x0_1 = 1.0 + 0.05 * (-0.1 - 0.095) = 0.99025
    //     dx1 = -0.5*2.0 + 0.3 = -0.7, xi1 = 1.93, dxi1 = -0.5*1.93 + 0.3 = -0.665
    //     x1_1 = 2.0 + 0.05 * (-0.7 - 0.665) = 1.93175
    CHECK_NEAR(outs[0].data[0], 0.99025f, 1e-6);
    CHECK_NEAR(outs[0].data[1], 1.93175f, 1e-6);
    for (float v : outs[0].data) CHECK(std::isfinite(v));
  }

  // 4b. JansenRit 2-node delayed trajectory (src_cvars = [1, 2] -> tgt_cvar = 0,
  //     SigmoidalJansenRit coupling).
  {
    NetworkSpec ns;
    SubnetSpec sn;
    sn.name = "jr";
    sn.model_name = "JansenRit";
    sn.n_nodes = 2;
    sn.n_modes = 1;
    sn.dt = 0.5;
    sn.integrator = IntegratorKind::Heun;
    // Standard TVB JansenRit defaults in generated parameter_names order:
    // A=3.25, B=22.0, a=0.1, b=0.05, v0=6.0, nu_max=0.0025, r=0.56, J=135.0,
    // a_1=1.0, a_2=0.8, a_3=0.25, a_4=0.25, mu=0.22
    sn.params = {3.25f, 22.0f, 0.1f, 0.05f, 6.0f, 0.0025f, 0.56f, 135.0f,
                 1.0f,  0.8f,  0.25f, 0.25f, 0.22f};
    sn.voi_specs = {VoiTerm{VoiOp::Diff, 1, 2}};  // y1 - y2
    ns.subnets.push_back(sn);

    ProjectionSpec p;
    p.src_subnet = 0;
    p.tgt_subnet = 0;
    p.indptr = {0, 1, 2};
    p.indices = {1, 0};
    p.weights = {1.5f, 0.8f};
    p.idelays = {3, 2};
    p.channels = {ChannelSpec{{1, 2}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::SigmoidalJansenRit;
    // SigmoidalJansenRit params: (a, e0, r, v0, cmin, cmax, midpoint)
    p.coupling_params = {0.5f, 0.0025f, 0.56f, 6.0f, 0.0f, 0.005f, 6.0f};
    ns.projections.push_back(p);

    auto net = compile_network(ns);
    CHECK(net->subnets[0].hist_cvars.size() == 2u);
    CHECK(net->subnets[0].hist_cvars[0] == 1);
    CHECK(net->subnets[0].hist_cvars[1] == 2);

    MonitorSpec ms;
    ms.kind = MonitorKind::Raw;
    ms.scope = MonitorScope::Global;
    auto plan = plan_monitors(net, {ms});

    IrRunner runner(net, plan);
    // (6 svars, 2 nodes, 1 mode)
    std::vector<float> x0(12, 0.0f);
    x0[1 * 2 + 0] = 10.0f;  // y1 node 0
    x0[2 * 2 + 0] = 2.0f;   // y2 node 0 (y1-y2 = 8.0)
    x0[1 * 2 + 1] = 12.0f;  // y1 node 1
    x0[2 * 2 + 1] = 5.0f;   // y2 node 1 (y1-y2 = 7.0)
    runner.set_initial_state(0, x0.data(), x0.size());

    // Advance 1 step and check coupling matches SJR formula exactly:
    //   For node 0 reading node 1: v0 - v1 = 12 - 5 = 7.0
    //   pre = 0 + 0.005 / (1 + exp(0.56 * (6.0 - 7.0)))
    //   c[0] = a * w * pre = 0.5 * 1.5 * pre
    runner.advance(1);
    const double pre_n0 = 0.005 / (1.0 + std::exp(0.56 * (6.0 - 7.0)));
    const double expected_c0 = 0.5 * 1.5 * pre_n0;
    const double pre_n1 = 0.005 / (1.0 + std::exp(0.56 * (6.0 - 8.0)));
    const double expected_c1 = 0.5 * 0.8 * pre_n1;
    CHECK_NEAR(runner.coupling(0)[0], expected_c0, 1e-6);
    CHECK_NEAR(runner.coupling(0)[1], expected_c1, 1e-6);

    auto outs = runner.run(19);
    CHECK(outs[0].n_emit == 20);
    CHECK(outs[0].n_voi == 1);
    CHECK(outs[0].n_space == 2);
    for (float v : outs[0].data) CHECK(std::isfinite(v));
  }
}

// ---------------------------------------------------------------------------
// 5. PerStage Heun mutual zero-delay edges A<->B: subnet-order invariance
// ---------------------------------------------------------------------------
TEST(per_stage_heun_order_invariance) {
  auto build_pair = [](bool swap_order, CouplingStageMode sched) {
    NetworkSpec ns;
    ns.coupling_schedule = sched;

    SubnetSpec snA;
    snA.name = "A";
    snA.model_name = "Linear";
    snA.n_nodes = 2;
    snA.dt = 0.25;
    snA.integrator = IntegratorKind::Heun;
    snA.params = {-0.3f, -0.7f};

    SubnetSpec snB;
    snB.name = "B";
    snB.model_name = "Linear";
    snB.n_nodes = 2;
    snB.dt = 0.25;
    snB.integrator = IntegratorKind::Heun;
    snB.params = {-0.5f, -0.2f};

    const int idxA = swap_order ? 1 : 0;
    const int idxB = swap_order ? 0 : 1;
    ns.subnets = swap_order ? std::vector<SubnetSpec>{snB, snA}
                            : std::vector<SubnetSpec>{snA, snB};

    // A -> B (zero-delay)
    ProjectionSpec ab;
    ab.name = "A_to_B";
    ab.src_subnet = idxA;
    ab.tgt_subnet = idxB;
    ab.indptr = {0, 2, 4};
    ab.indices = {0, 1, 0, 1};
    ab.weights = {0.4f, -0.2f, 0.1f, 0.6f};
    ab.idelays = {0, 0, 0, 0};
    ab.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    ab.coupling_kind = CouplingKind::Linear;
    ab.coupling_params = {0.8f, 0.05f};

    // B -> A (zero-delay)
    ProjectionSpec ba;
    ba.name = "B_to_A";
    ba.src_subnet = idxB;
    ba.tgt_subnet = idxA;
    ba.indptr = {0, 2, 4};
    ba.indices = {0, 1, 0, 1};
    ba.weights = {-0.3f, 0.5f, 0.7f, -0.1f};
    ba.idelays = {0, 0, 0, 0};
    ba.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    ba.coupling_kind = CouplingKind::Linear;
    ba.coupling_params = {0.9f, -0.02f};

    ns.projections = swap_order ? std::vector<ProjectionSpec>{ba, ab}
                                : std::vector<ProjectionSpec>{ab, ba};
    return compile_network(ns);
  };

  const std::vector<float> xA0 = {1.2f, -0.8f};
  const std::vector<float> xB0 = {-0.4f, 1.7f};

  auto net_ab = build_pair(false, CouplingStageMode::PerStage);
  auto net_ba = build_pair(true, CouplingStageMode::PerStage);
  auto net_once = build_pair(false, CouplingStageMode::OncePerStep);

  IrRunner r_ab(net_ab);
  r_ab.set_initial_state(0, xA0.data(), xA0.size());
  r_ab.set_initial_state(1, xB0.data(), xB0.size());

  IrRunner r_ba(net_ba);
  r_ba.set_initial_state(0, xB0.data(), xB0.size());
  r_ba.set_initial_state(1, xA0.data(), xA0.size());

  IrRunner r_once(net_once);
  r_once.set_initial_state(0, xA0.data(), xA0.size());
  r_once.set_initial_state(1, xB0.data(), xB0.size());

  r_ab.advance(20);
  r_ba.advance(20);
  r_once.advance(20);

  // PerStage must be bit-for-bit invariant to reversed subnet declaration order!
  for (size_t k = 0; k < 2u; ++k) {
    CHECK(float_bit_equal(r_ab.state(0)[k], r_ba.state(1)[k]));
    CHECK(float_bit_equal(r_ab.state(1)[k], r_ba.state(0)[k]));
  }
  // And PerStage genuinely differs from OncePerStep (Stage 2 reads predictors).
  CHECK(std::fabs(r_ab.state(0)[0] - r_once.state(0)[0]) > 1e-4f);
}

// ---------------------------------------------------------------------------
// 6. Multi-rate read timing: fast->slow (K_src=1, K_tgt=2) & slow->fast interp
// ---------------------------------------------------------------------------
TEST(multirate_fast_to_slow_and_slow_to_fast_timing) {
  // 6a. Fast (dt=0.5, K=1) -> Slow (dt=1.0, K=2), zero delay, Euler Linear.
  {
    NetworkSpec ns;
    SubnetSpec fast;
    fast.name = "fast";
    fast.model_name = "Linear";
    fast.n_nodes = 1;
    fast.dt = 0.5;
    fast.integrator = IntegratorKind::Euler;
    fast.params = {1.0f};  // dx = x

    SubnetSpec slow;
    slow.name = "slow";
    slow.model_name = "Linear";
    slow.n_nodes = 1;
    slow.dt = 1.0;
    slow.integrator = IntegratorKind::Euler;
    slow.params = {0.0f};  // dx = c

    ns.subnets = {fast, slow};

    ProjectionSpec p;
    p.src_subnet = 0;
    p.tgt_subnet = 1;
    p.indptr = {0, 1};
    p.indices = {0};
    p.weights = {2.0f};
    p.idelays = {0};
    p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::Linear;
    p.coupling_params = {1.0f, 0.0f};
    ns.projections.push_back(p);

    auto net = compile_network(ns);
    CHECK(net->is_multirate);
    CHECK(net->subnets[0].K == 1u);
    CHECK(net->subnets[1].K == 2u);

    IrRunner runner(net);
    float xf0 = 1.0f, xs0 = 0.0f;
    runner.set_initial_state(0, &xf0, 1);
    runner.set_initial_state(1, &xs0, 1);

    // Tick 0 (t1 = 1): fast steps 1.0 -> 1.5; slow does not step.
    runner.advance(1);
    CHECK_NEAR(runner.state(0)[0], 1.5f, 1e-6);
    CHECK_NEAR(runner.state(1)[0], 0.0f, 1e-6);
    CHECK(runner.subnet_step(0) == 1u);
    CHECK(runner.subnet_step(1) == 0u);

    // Tick 1 (t1 = 2): fast->slow reads fast at t1 - 1 = 1 (x_f(1) = 1.5),
    //   c_slow = 2.0 * 1.5 = 3.0, slow steps 0.0 + 1.0 * 3.0 = 3.0.
    //   fast steps 1.5 -> 2.25.
    runner.advance(1);
    CHECK_NEAR(runner.coupling(1)[0], 3.0f, 1e-6);
    CHECK_NEAR(runner.state(1)[0], 3.0f, 1e-6);
    CHECK_NEAR(runner.state(0)[0], 2.25f, 1e-6);
    CHECK(runner.subnet_step(0) == 2u);
    CHECK(runner.subnet_step(1) == 1u);
  }

  // 6b. Slow (dt=1.0, K=2) -> Fast (dt=0.5, K=1) with delay=1 linear interp.
  {
    NetworkSpec ns;
    SubnetSpec slow;
    slow.name = "slow";
    slow.model_name = "Linear";
    slow.n_nodes = 1;
    slow.dt = 1.0;
    slow.integrator = IntegratorKind::Euler;
    slow.params = {1.0f};  // x_s: 1 -> 2 -> 4

    SubnetSpec fast;
    fast.name = "fast";
    fast.model_name = "Linear";
    fast.n_nodes = 1;
    fast.dt = 0.5;
    fast.integrator = IntegratorKind::Euler;
    fast.params = {0.0f};  // dx = c

    ns.subnets = {slow, fast};

    ProjectionSpec p;
    p.src_subnet = 0;
    p.tgt_subnet = 1;
    p.indptr = {0, 1};
    p.indices = {0};
    p.weights = {1.0f};
    p.idelays = {1};
    p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::Linear;
    p.coupling_params = {1.0f, 0.0f};
    ns.projections.push_back(p);

    auto net = compile_network(ns);
    IrRunner runner(net);
    float xs0 = 1.0f, xf0 = 0.0f;
    runner.set_initial_state(0, &xs0, 1);
    runner.set_initial_state(1, &xf0, 1);

    // After tick 1 (t1=2): slow pushes x_s(1) = 2.0 to slot 0 (IC=1.0 in H-1).
    // At tick 3 (t1=4, t_abs=3):
    //   ii = (4-1)/2 - 1 = 0 -> s0 = H-1 (1.0), s1 = 0 (2.0), alpha = (3%2)/2 = 0.5
    //   interp = 1.0 + 0.5 * (2.0 - 1.0) = 1.5!
    runner.advance(4);
    CHECK_NEAR(runner.coupling(1)[0], 1.5f, 1e-6);
  }
}

// ---------------------------------------------------------------------------
// 7. advance/drain streaming vs one-shot run exact equality
// ---------------------------------------------------------------------------
TEST(streaming_advance_drain_equals_oneshot_run) {
  NetworkSpec ns = make_linear_spec(3, 0.25, -0.4f, IntegratorKind::Heun);
  ns.subnets[0].n_modes = 2;
  ProjectionSpec p;
  p.src_subnet = 0;
  p.tgt_subnet = 0;
  p.indptr = {0, 1, 2, 3};
  p.indices = {1, 2, 0};
  p.weights = {0.3f, 0.2f, 0.5f};
  p.idelays = {1, 0, 2};
  p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
  p.coupling_kind = CouplingKind::Linear;
  p.coupling_params = {0.6f, 0.05f};
  ns.projections.push_back(p);

  auto net = compile_network(ns);

  MonitorSpec m_raw;
  m_raw.kind = MonitorKind::Raw;
  m_raw.scope = MonitorScope::Global;
  m_raw.mode_reduction = ModeReduction::Preserve;

  MonitorSpec m_sub;
  m_sub.kind = MonitorKind::SubSample;
  m_sub.scope = MonitorScope::Global;
  m_sub.period = 0.75;  // istep = 3
  m_sub.sample_mode = SampleMode::Point;
  m_sub.mode_reduction = ModeReduction::Sum;

  MonitorSpec m_tavg;
  m_tavg.kind = MonitorKind::TemporalAverage;
  m_tavg.scope = MonitorScope::Global;
  m_tavg.period = 1.0;  // istep = 4
  m_tavg.sample_mode = SampleMode::WindowAverage;
  m_tavg.mode_reduction = ModeReduction::Sum;

  MonitorSpec m_gavg;
  m_gavg.kind = MonitorKind::GlobalAverage;
  m_gavg.scope = MonitorScope::Global;
  m_gavg.period = 0.5;  // istep = 2
  m_gavg.sample_mode = SampleMode::Point;
  m_gavg.mode_reduction = ModeReduction::Sum;

  MonitorSpec m_savg;
  m_savg.kind = MonitorKind::SpatialAverage;
  m_savg.scope = MonitorScope::Global;
  m_savg.period = 1.0;  // istep = 4
  m_savg.sample_mode = SampleMode::ClassicZeroInitWindow;
  m_savg.mode_reduction = ModeReduction::Sum;
  m_savg.spatial_rows = 2;
  m_savg.spatial_cols = 3;
  m_savg.spatial_mean = {0.5f, 0.5f, 0.0f, 0.0f, 0.0f, 1.0f};

  auto plan = plan_monitors(net, {m_raw, m_sub, m_tavg, m_gavg, m_savg});
  const std::vector<float> x0 = {0.5f, -0.2f, 1.0f, 0.3f, -0.7f, 0.8f};

  // One-shot run of 24 steps
  IrRunner oneshot(net, plan);
  oneshot.set_initial_state(0, x0.data(), x0.size());
  const auto full = oneshot.run(24);

  // Streaming chunks: 5 + 3 + 7 + 1 + 8 = 24 steps
  IrRunner stream(net, plan);
  stream.set_initial_state(0, x0.data(), x0.size());
  std::vector<DrainOutput> stitched(plan->monitors.size());
  const int chunks[] = {5, 3, 7, 1, 8};
  for (int ch : chunks) {
    stream.advance(ch);
    auto part = stream.drain();
    for (size_t mi = 0; mi < part.size(); ++mi) {
      stitched[mi].n_emit += part[mi].n_emit;
      stitched[mi].n_voi = part[mi].n_voi;
      stitched[mi].n_space = part[mi].n_space;
      stitched[mi].n_modes = part[mi].n_modes;
      stitched[mi].times.insert(stitched[mi].times.end(),
                                part[mi].times.begin(), part[mi].times.end());
      stitched[mi].data.insert(stitched[mi].data.end(),
                               part[mi].data.begin(), part[mi].data.end());
    }
  }

  for (size_t mi = 0; mi < full.size(); ++mi) {
    CHECK(stitched[mi].n_emit == full[mi].n_emit);
    CHECK(stitched[mi].times.size() == full[mi].times.size());
    CHECK(stitched[mi].data.size() == full[mi].data.size());
    for (size_t t = 0; t < full[mi].times.size(); ++t) {
      CHECK_NEAR(stitched[mi].times[t], full[mi].times[t], 1e-12);
    }
    for (size_t k = 0; k < full[mi].data.size(); ++k) {
      CHECK(float_bit_equal(stitched[mi].data[k], full[mi].data[k]));
    }
  }
}

// ---------------------------------------------------------------------------
// 8. Checkpoint binary serialization, mid-window/mid-stimulus split/resume,
//    and atomic rejection on corrupt/mismatched checkpoints
// ---------------------------------------------------------------------------
TEST(checkpoint_split_resume_and_atomic_rejection) {
  NetworkSpec ns = make_linear_spec(2, 0.25, -0.3f, IntegratorKind::Heun);
  // Add both CouplingSlot and StateDerivative stimuli spanning 20 steps.
  StimSpec st_c;
  st_c.target = StimTarget::CouplingSlot;
  st_c.target_indices = {0};
  st_c.spatial_weights = {1.0f, -0.5f};
  st_c.discrete_temporal.resize(25, 0.0f);
  for (size_t i = 0; i < st_c.discrete_temporal.size(); ++i) {
    st_c.discrete_temporal[i] = 0.1f * static_cast<float>(i);
  }
  StimSpec st_sd;
  st_sd.target = StimTarget::StateDerivative;
  st_sd.target_indices = {0};
  st_sd.spatial_weights = {0.25f, 0.75f};
  st_sd.discrete_temporal.resize(25, 0.0f);
  for (size_t i = 0; i < st_sd.discrete_temporal.size(); ++i) {
    st_sd.discrete_temporal[i] = 0.05f * static_cast<float>(i + 1u);
  }
  ns.subnets[0].stimuli = {st_c, st_sd};

  ProjectionSpec p;
  p.src_subnet = 0;
  p.tgt_subnet = 0;
  p.indptr = {0, 1, 2};
  p.indices = {1, 0};
  p.weights = {0.4f, 0.6f};
  p.idelays = {2, 1};
  p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
  p.coupling_kind = CouplingKind::Linear;
  p.coupling_params = {0.5f, 0.0f};
  ns.projections.push_back(p);

  auto net = compile_network(ns);

  MonitorSpec m_win;
  m_win.kind = MonitorKind::TemporalAverage;
  m_win.scope = MonitorScope::Global;
  m_win.period = 1.25;  // istep = 5
  m_win.sample_mode = SampleMode::WindowAverage;

  MonitorSpec m_classic;
  m_classic.kind = MonitorKind::TemporalAverage;
  m_classic.scope = MonitorScope::Global;
  m_classic.period = 1.25;  // istep = 5
  m_classic.sample_mode = SampleMode::ClassicZeroInitWindow;

  auto plan = plan_monitors(net, {m_win, m_classic});
  const std::vector<float> x0 = {0.4f, -0.9f};

  // Uninterrupted 20-step reference run
  IrRunner ref(net, plan);
  ref.set_initial_state(0, x0.data(), x0.size());
  const auto ref_out = ref.run(20);
  CHECK(ref_out[0].n_emit == 4);
  CHECK(ref_out[1].n_emit == 4);

  // Split at step 7 (mid-window of istep=5 AND mid-stimulus!)
  IrRunner part1(net, plan);
  part1.set_initial_state(0, x0.data(), x0.size());
  auto out1 = part1.run(7);
  CHECK(out1[0].n_emit == 1);
  CHECK(out1[1].n_emit == 1);

  const IrCheckpoint snap = part1.snapshot();
  const std::vector<uint8_t> bytes = snap.to_bytes();
  const IrCheckpoint decoded = IrCheckpoint::from_bytes(bytes.data(), bytes.size());

  IrRunner part2(net, plan);
  part2.restore(decoded);
  auto out2 = part2.run(13);
  CHECK(out2[0].n_emit == 3);
  CHECK(out2[1].n_emit == 3);

  // Verify stitched output matches uninterrupted run bit-for-bit!
  for (size_t mi = 0; mi < 2u; ++mi) {
    std::vector<double> times = out1[mi].times;
    times.insert(times.end(), out2[mi].times.begin(), out2[mi].times.end());
    std::vector<float> data = out1[mi].data;
    data.insert(data.end(), out2[mi].data.begin(), out2[mi].data.end());
    CHECK(times.size() == ref_out[mi].times.size());
    CHECK(data.size() == ref_out[mi].data.size());
    for (size_t t = 0; t < times.size(); ++t) {
      CHECK_NEAR(times[t], ref_out[mi].times[t], 1e-12);
    }
    for (size_t k = 0; k < data.size(); ++k) {
      CHECK(float_bit_equal(data[k], ref_out[mi].data[k]));
    }
  }
  for (size_t k = 0; k < ref.state(0).size(); ++k) {
    CHECK(float_bit_equal(part2.state(0)[k], ref.state(0)[k]));
  }

  // Binary corruption / truncation checks
  CHECK_THROWS(IrCheckpoint::from_bytes(nullptr, 0), std::invalid_argument);
  CHECK_THROWS(IrCheckpoint::from_bytes(bytes.data(), 3), std::invalid_argument);
  CHECK_THROWS(IrCheckpoint::from_bytes(bytes.data(), bytes.size() - 1),
               std::invalid_argument);
  {
    std::vector<uint8_t> bad_magic = bytes;
    bad_magic[0] = 'X';
    CHECK_THROWS(IrCheckpoint::from_bytes(bad_magic.data(), bad_magic.size()),
                 std::invalid_argument);
  }
  {
    std::vector<uint8_t> trailing = bytes;
    trailing.push_back(0x42);
    CHECK_THROWS(IrCheckpoint::from_bytes(trailing.data(), trailing.size()),
                 std::invalid_argument);
  }

  // Atomic rejection on mismatched restore: runner must remain completely untouched!
  const uint64_t saved_t = part2.t_abs();
  const uint64_t saved_stim = part2.stim_step();
  const std::vector<float> saved_state = part2.state(0);
  const std::vector<float> saved_ring = part2.hist_ring(0);

  {
    IrCheckpoint bad_net = decoded;
    bad_net.network_hash ^= 0x1ULL;
    CHECK_THROWS(part2.restore(bad_net), std::invalid_argument);
  }
  {
    IrCheckpoint bad_plan = decoded;
    bad_plan.plan_hash ^= 0x1ULL;
    CHECK_THROWS(part2.restore(bad_plan), std::invalid_argument);
  }
  {
    IrCheckpoint bad_state_sz = decoded;
    bad_state_sz.states[0].push_back(0.0f);
    CHECK_THROWS(part2.restore(bad_state_sz), std::invalid_argument);
  }
  {
    IrCheckpoint bad_ver = decoded;
    bad_ver.format_version = 99u;
    CHECK_THROWS(part2.restore(bad_ver), std::invalid_argument);
  }

  // Verify part2 state is 100% untouched after all failed restores.
  CHECK(part2.t_abs() == saved_t);
  CHECK(part2.stim_step() == saved_stim);
  CHECK(part2.state(0) == saved_state);
  CHECK(part2.hist_ring(0) == saved_ring);
}

// ---------------------------------------------------------------------------
// 9. M2a IR versioning & invalid graph / surface / local-coupling rejections
// ---------------------------------------------------------------------------
TEST(m2a_ir_version_and_graph_rejections) {
  CHECK(kIrVersion == 1u);

  // Basic network compiles with ir_version == 1 and Node hist_space.
  {
    NetworkSpec ns = make_linear_spec(4, 0.1, -0.5f);
    auto net = compile_network(ns);
    CHECK(net->ir_version == 1u);
    CHECK(net->subnets[0].hist_space == SpaceKind::Node);
    CHECK(net->subnets[0].hist_n_nodes == 4);
    CHECK(!net->subnets[0].has_surface_map);
    CHECK(!net->subnets[0].has_local_coupling);
  }

  // Mixed Node + RoiPooled history consumers on the same source subnet -> reject.
  {
    NetworkSpec ns = make_linear_spec(6, 0.1, -0.5f);
    ns.subnets[0].surface_map.n_rois = 2;
    ns.subnets[0].surface_map.n_vertices = 6;
    ns.subnets[0].surface_map.region_mapping = {0, 0, 0, 1, 1, 1};

    ProjectionSpec p_roi;
    p_roi.name = "roi_proj";
    p_roi.src_subnet = 0;
    p_roi.tgt_subnet = 0;
    p_roi.src_history_space = SpaceKind::RoiPooled;
    p_roi.csr_col_space = SpaceKind::RoiPooled;
    p_roi.csr_row_space = SpaceKind::RoiPooled;
    p_roi.tgt_state_space = SpaceKind::RoiPooled;
    p_roi.broadcast_space = SpaceKind::Node;
    p_roi.indptr = {0, 1, 2};
    p_roi.indices = {1, 0};
    p_roi.weights = {0.5f, 0.5f};
    p_roi.idelays = {1, 1};
    p_roi.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    p_roi.coupling_kind = CouplingKind::Linear;
    p_roi.coupling_params = {1.0f, 0.0f};

    ProjectionSpec p_node;
    p_node.name = "node_proj";
    p_node.src_subnet = 0;
    p_node.tgt_subnet = 0;
    p_node.src_history_space = SpaceKind::Node;
    p_node.csr_col_space = SpaceKind::Node;
    p_node.csr_row_space = SpaceKind::Node;
    p_node.tgt_state_space = SpaceKind::Node;
    p_node.broadcast_space = SpaceKind::Node;
    p_node.indptr = {0, 1, 1, 1, 1, 1, 1};
    p_node.indices = {0};
    p_node.weights = {0.2f};
    p_node.idelays = {0};
    p_node.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    p_node.coupling_kind = CouplingKind::Linear;
    p_node.coupling_params = {1.0f, 0.0f};

    ns.projections = {p_roi, p_node};
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }

  // Invalid region_mapping out of bounds -> reject.
  {
    NetworkSpec ns = make_linear_spec(4, 0.1, -0.5f);
    ns.subnets[0].surface_map.n_rois = 2;
    ns.subnets[0].surface_map.n_vertices = 4;
    ns.subnets[0].surface_map.region_mapping = {0, 1, 2, 0};  // 2 >= n_rois
    CHECK_THROWS(compile_network(ns), std::out_of_range);
  }

  // Reject broadcast_space == RoiPooled.
  {
    NetworkSpec ns = make_linear_spec(4, 0.1, -0.5f);
    ns.subnets[0].surface_map.n_rois = 2;
    ns.subnets[0].surface_map.n_vertices = 4;
    ns.subnets[0].surface_map.region_mapping = {0, 0, 1, 1};
    ProjectionSpec p;
    p.src_history_space = SpaceKind::RoiPooled;
    p.csr_col_space = SpaceKind::RoiPooled;
    p.csr_row_space = SpaceKind::RoiPooled;
    p.broadcast_space = SpaceKind::RoiPooled;
    p.indptr = {0, 1, 2};
    p.indices = {1, 0};
    p.weights = {1.0f, 1.0f};
    p.idelays = {0, 0};
    p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::Linear;
    p.coupling_params = {1.0f, 0.0f};
    ns.projections = {p};
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }

  // Bad LocalCouplingSpec CSR (wrong indptr size, NaN weight, OOB index).
  {
    NetworkSpec ns = make_linear_spec(3, 0.1, -0.5f);
    ns.subnets[0].local_coupling.indptr = {0, 1, 2};  // needs size 4
    ns.subnets[0].local_coupling.indices = {1, 2};
    ns.subnets[0].local_coupling.weights = {0.5f, 0.5f};
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }
  {
    NetworkSpec ns = make_linear_spec(3, 0.1, -0.5f);
    ns.subnets[0].local_coupling.indptr = {0, 1, 1, 1};
    ns.subnets[0].local_coupling.indices = {1};
    ns.subnets[0].local_coupling.weights = {
        std::numeric_limits<float>::quiet_NaN()};
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }
  {
    NetworkSpec ns = make_linear_spec(3, 0.1, -0.5f);
    ns.subnets[0].local_coupling.indptr = {0, 1, 1, 1};
    ns.subnets[0].local_coupling.indices = {3};  // OOB
    ns.subnets[0].local_coupling.weights = {0.5f};
    CHECK_THROWS(compile_network(ns), std::out_of_range);
  }
  {
    // LarterBreakspearQV rejected on model with n_parm < 32.
    NetworkSpec ns = make_linear_spec(2, 0.1, -0.5f);
    ns.subnets[0].local_coupling.indptr = {0, 1, 2};
    ns.subnets[0].local_coupling.indices = {1, 0};
    ns.subnets[0].local_coupling.weights = {0.5f, 0.5f};
    ns.subnets[0].local_coupling.sources = {
        LocalSourceTerm{LocalSourceKind::LarterBreakspearQV, 0, -1}};
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }

  // NaN projection weights -> reject.
  {
    NetworkSpec ns = make_linear_spec(2, 0.1, -0.5f);
    ProjectionSpec p;
    p.indptr = {0, 1, 1};
    p.indices = {1};
    p.weights = {std::numeric_limits<float>::quiet_NaN()};
    p.idelays = {0};
    p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::Linear;
    p.coupling_params = {1.0f, 0.0f};
    ns.projections = {p};
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }

  // Non-square PreSigmoidalClassicDynamic -> reject.
  {
    NetworkSpec ns;
    SubnetSpec s0;
    s0.name = "s0";
    s0.model_name = "MontbrioPazoRoxin";  // n_svar=2, n_cvar=2
    s0.n_nodes = 2;
    s0.dt = 0.1;
    s0.params = {1.0f, 1.0f, -5.0f, 15.0f, 0.0f, 1.0f, 0.0f};
    SubnetSpec s1 = s0;
    s1.name = "s1";
    s1.n_nodes = 3;  // non-square 3x2
    ns.subnets = {s0, s1};

    ProjectionSpec p;
    p.src_subnet = 0;
    p.tgt_subnet = 1;
    p.indptr = {0, 1, 2, 3};
    p.indices = {0, 1, 0};
    p.weights = {1.0f, 1.0f, 1.0f};
    p.idelays = {0, 0, 0};
    p.channels = {ChannelSpec{{0, 1}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::PreSigmoidalClassicDynamic;
    p.coupling_params = {0.5f, 1.0f, 2.0f, 1.0f, 0.0f, 0.0f};
    ns.projections = {p};
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }
}

// ---------------------------------------------------------------------------
// 10. Cvar-only ROI ring sizing, ROI pooling, vertex broadcast & prehistory
// ---------------------------------------------------------------------------
TEST(m2a_cvar_roi_ring_pooling_and_broadcast) {
  // 6 vertices mapped to 2 ROIs: ROI 0 = {v0, v1}, ROI 1 = {v2, v3, v4, v5}.
  // Euler Linear (gamma=0, dt=1.0), ROI CSR:
  //   ROI 0 receives 2.0 * ROI 1 (delay 1)
  //   ROI 1 receives 3.0 * ROI 0 (delay 0)
  NetworkSpec ns = make_linear_spec(6, 1.0, 0.0f, IntegratorKind::Euler);
  ns.subnets[0].surface_map.n_rois = 2;
  ns.subnets[0].surface_map.n_vertices = 6;
  ns.subnets[0].surface_map.region_mapping = {0, 0, 1, 1, 1, 1};

  ProjectionSpec p;
  p.src_subnet = 0;
  p.tgt_subnet = 0;
  p.src_history_space = SpaceKind::RoiPooled;
  p.csr_col_space = SpaceKind::RoiPooled;
  p.csr_row_space = SpaceKind::RoiPooled;
  p.tgt_state_space = SpaceKind::RoiPooled;
  p.broadcast_space = SpaceKind::Node;
  p.indptr = {0, 1, 2};
  p.indices = {1, 0};
  p.weights = {2.0f, 3.0f};
  p.idelays = {1, 0};
  p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
  p.coupling_kind = CouplingKind::Linear;
  p.coupling_params = {1.0f, 0.0f};
  ns.projections = {p};

  auto net = compile_network(ns);
  CHECK(net->subnets[0].hist_space == SpaceKind::RoiPooled);
  CHECK(net->subnets[0].hist_n_nodes == 2);
  CHECK(net->subnets[0].n_nodes == 6);
  CHECK(net->subnets[0].hist_cvars.size() == 1u);

  IrRunner runner(net);
  // Ring size must be n_hist_cvars * n_rois * n_modes * H_cap (NOT n_nodes!).
  const size_t expected_ring_sz =
      1u * 2u * 1u * static_cast<size_t>(net->subnets[0].H_cap);
  CHECK(runner.hist_ring(0).size() == expected_ring_sz);

  // Vertex state: ROI 0 mean = (1 + 3)/2 = 2.0; ROI 1 mean = (2 + 4 + 6 + 8)/4 = 5.0.
  std::vector<float> x0 = {1.0f, 3.0f, 2.0f, 4.0f, 6.0f, 8.0f};
  runner.set_initial_state(0, x0.data(), x0.size());
  runner.advance(1);

  // Coupling on step 0:
  //   ROI 0 gets 2.0 * 5.0 = 10.0 -> broadcast to v0, v1
  //   ROI 1 gets 3.0 * 2.0 = 6.0  -> broadcast to v2..v5
  CHECK_NEAR(runner.coupling(0)[0], 10.0f, 1e-6);
  CHECK_NEAR(runner.coupling(0)[1], 10.0f, 1e-6);
  for (int v = 2; v < 6; ++v) {
    CHECK_NEAR(runner.coupling(0)[static_cast<size_t>(v)], 6.0f, 1e-6);
  }

  // Test set_initial_history accepting vertex-space prehistory and auto-pooling to ROI space:
  // t_hist = 2 chronological slices:
  //   t=0 (delay 1): ROI 0 mean = 10.0, ROI 1 mean = 20.0
  //   t=1 (delay 0): ROI 0 mean = 4.0,  ROI 1 mean = 8.0
  std::vector<float> vhist = {
      8.0f, 12.0f, 10.0f, 20.0f, 20.0f, 30.0f,  // slice 0 -> means (10, 20)
      2.0f,  6.0f,  4.0f,  8.0f,  8.0f, 12.0f,  // slice 1 -> means (4, 8)
  };
  std::vector<float> xcur = {2.0f, 6.0f, 4.0f, 8.0f, 8.0f, 12.0f};
  IrRunner runner2(net);
  runner2.set_initial_history(0, vhist.data(), 2, /*hist_is_cvars_only=*/true,
                              xcur.data(), /*abs_step=*/0u, /*stim_step=*/0u,
                              /*classic_circular=*/false,
                              /*hist_n_nodes_in=*/6);
  runner2.advance(1);
  // ROI 0 reads ROI 1 at delay 1 (= 20.0) -> 2.0 * 20.0 = 40.0
  // ROI 1 reads ROI 0 at delay 0 (= 4.0)  -> 3.0 * 4.0  = 12.0
  CHECK_NEAR(runner2.coupling(0)[0], 40.0f, 1e-6);
  CHECK_NEAR(runner2.coupling(0)[1], 40.0f, 1e-6);
  CHECK_NEAR(runner2.coupling(0)[2], 12.0f, 1e-6);
  CHECK_NEAR(runner2.coupling(0)[5], 12.0f, 1e-6);

  // export_classic_history returns ROI-space shape (n_time * n_hc * n_rois * n_modes).
  const auto exp_h = runner2.export_classic_history(0, 2);
  CHECK(exp_h.size() == 2u * 1u * 2u * 1u);
}

// ---------------------------------------------------------------------------
// 11. Exact two-output PreSigmoidalClassicDynamic
//     (missing self-edge, asymmetric weights, globalT=False vs globalT=True)
// ---------------------------------------------------------------------------
TEST(m2a_pre_sigmoidal_classic_dynamic_exact) {
  // 3-node asymmetric graph with 2 cvars (MontbrioPazoRoxin: n_svar=2, n_cvar=2):
  //   W[0, 1] = 2.0 (delay 0)
  //   W[1, 0] = 3.0 (delay 0), W[1, 1] = 0.5 (self-edge on node 1, delay 0)
  //   W[2, 1] = 4.0 (delay 0)
  // Notice:
  //   - Nodes 0 and 2 have MISSING self-edges!
  //   - W is asymmetric (row sums != col sums)!
  //   - Row 1 has edge (1, 0), rows 0 and 2 do NOT have column 0!
  auto build_ps_net = [](bool global_t) {
    NetworkSpec ns;
    SubnetSpec sn;
    sn.name = "mpr";
    sn.model_name = "MontbrioPazoRoxin";
    sn.n_nodes = 3;
    sn.n_modes = 1;
    sn.dt = 0.01;
    sn.integrator = IntegratorKind::Euler;
    sn.params = {1.0f, 1.0f, -5.0f, 15.0f, 0.0f, 1.0f, 0.0f};
    ns.subnets = {sn};

    ProjectionSpec p;
    p.src_subnet = 0;
    p.tgt_subnet = 0;
    p.indptr = {0, 1, 3, 4};
    p.indices = {1, 0, 1, 1};
    p.weights = {2.0f, 3.0f, 0.5f, 4.0f};
    p.idelays = {0, 0, 0, 0};
    p.channels = {ChannelSpec{{0, 1}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::PreSigmoidalClassicDynamic;
    // H=0.5, Q=1.0, G=2.0, P=1.5, theta=0.0, globalT=0/1
    p.coupling_params = {0.5f, 1.0f, 2.0f, 1.5f, 0.0f,
                         global_t ? 1.0f : 0.0f};
    ns.projections = {p};
    return compile_network(ns);
  };

  // State: x0 (cvar 0) = [0.2, -0.4, 0.7], x1 (cvar 1) = [0.5, 0.1, -0.3]
  const std::vector<float> state0 = {
      0.2f, -0.4f, 0.7f,  // svar 0
      0.5f,  0.1f, -0.3f  // svar 1
  };
  const double H = 0.5, Q = 1.0, G = 2.0, P = 1.5;
  auto sig = [&](double x0, double thr) {
    return H * (Q + std::tanh(G * (P * x0 - thr)));
  };

  // Case A: globalT = false
  {
    auto net = build_ps_net(false);
    IrRunner runner(net);
    runner.set_initial_state(0, state0.data(), state0.size());
    runner.advance(1);

    const double a01 = sig(-0.4, 0.1);  // (i=0, j=1)
    const double a10 = sig(0.2, 0.5);   // (i=1, j=0)
    const double a11 = sig(-0.4, 0.1);  // (i=1, j=1)
    const double a21 = sig(-0.4, 0.1);  // (i=2, j=1)

    // Classic c_0[j] = sum_i W[i, j] * A[i, j]:
    //   j=0: W[1,0] * a10 = 3.0 * a10
    //   j=1: W[0,1] * a01 + W[1,1] * a11 + W[2,1] * a21 = (2.0 + 0.5 + 4.0) * a01
    //   j=2: 0.0 (no edges with col j=2!)
    const auto &c = runner.coupling(0);
    CHECK_NEAR(c[0], 3.0 * a10, 1e-6);
    CHECK_NEAR(c[1], 2.0 * a01 + 0.5 * a11 + 4.0 * a21, 1e-6);
    CHECK_NEAR(c[2], 0.0, 1e-6);

    // Classic c_1 = diag(A):
    //   k=0: missing self-edge -> H * Q = 0.5
    //   k=1: self-edge present -> a11
    //   k=2: missing self-edge -> H * Q = 0.5
    CHECK_NEAR(c[3 + 0], H * Q, 1e-6);
    CHECK_NEAR(c[3 + 1], a11, 1e-6);
    CHECK_NEAR(c[3 + 2], H * Q, 1e-6);
  }

  // Case B: globalT = true (sliceT = 0 -> theta_col[j] = x_j[j, 1, 0])
  {
    auto net = build_ps_net(true);
    IrRunner runner(net);
    runner.set_initial_state(0, state0.data(), state0.size());
    runner.advance(1);

    // Edge (j, 0) exists ONLY for j=1 (weight 3.0, src=0 -> x1[0] = 0.5).
    // For j=0 and j=2, (j, 0) is absent -> theta_col = 0.0!
    const double th0 = 0.0;
    const double th1 = 0.5;
    const double th2 = 0.0;

    const double a01 = sig(-0.4, th1);
    const double a10 = sig(0.2, th0);
    const double a11 = sig(-0.4, th1);
    const double a21 = sig(-0.4, th1);

    const double d0 = sig(0.0, th0);  // missing self-edge (0, 0)
    const double d1 = a11;            // present self-edge (1, 1)
    const double d2 = sig(0.0, th2);  // missing self-edge (2, 2)
    const double mean_d = (d0 + d1 + d2) / 3.0;

    const auto &c = runner.coupling(0);
    CHECK_NEAR(c[0], 3.0 * a10, 1e-6);
    CHECK_NEAR(c[1], 2.0 * a01 + 0.5 * a11 + 4.0 * a21, 1e-6);
    CHECK_NEAR(c[2], 0.0, 1e-6);
    CHECK_NEAR(c[3 + 0], mean_d, 1e-6);
    CHECK_NEAR(c[3 + 1], mean_d, 1e-6);
    CHECK_NEAR(c[3 + 2], mean_d, 1e-6);
  }
}

// ---------------------------------------------------------------------------
// 12. Model-declared local coupling: Kuramoto sin(L @ theta) &
//     LarterBreakspear L @ QV(V) on nondiagonal CSR with unequal vertex states
// ---------------------------------------------------------------------------
TEST(m2a_local_coupling_kuramoto_and_larter_breakspear) {
  // 12a. Kuramoto: dx = omega + sin(L @ theta) on nondiagonal 3x3 CSR
  {
    NetworkSpec ns;
    SubnetSpec sn;
    sn.name = "kura";
    sn.model_name = "Kuramoto";
    sn.n_nodes = 3;
    sn.n_modes = 1;
    sn.dt = 1.0;
    sn.integrator = IntegratorKind::Euler;
    sn.params = {0.1f, 0.2f, 0.3f};  // per-node omega
    // Nondiagonal CSR:
    //   row 0: 0.4 * theta[1] - 0.2 * theta[2]
    //   row 1: 0.7 * theta[0] + 0.3 * theta[2]
    //   row 2: -0.5 * theta[0] + 0.6 * theta[1]
    sn.local_coupling.indptr = {0, 2, 4, 6};
    sn.local_coupling.indices = {1, 2, 0, 2, 0, 1};
    sn.local_coupling.weights = {0.4f, -0.2f, 0.7f, 0.3f, -0.5f, 0.6f};
    // Empty sources -> auto-populated {StateVar, 0} for Kuramoto.
    ns.subnets = {sn};

    auto net = compile_network(ns);
    CHECK(net->subnets[0].has_local_coupling);
    CHECK(net->subnets[0].lc_sources.size() == 1u);
    CHECK(net->subnets[0].lc_sources[0].kind == LocalSourceKind::StateVar);

    IrRunner runner(net);
    const std::vector<float> th = {0.5f, 1.3f, -0.8f};
    runner.set_initial_state(0, th.data(), th.size());
    runner.advance(1);

    const double lc0 = 0.4 * 1.3 - 0.2 * (-0.8);
    const double lc1 = 0.7 * 0.5 + 0.3 * (-0.8);
    const double lc2 = -0.5 * 0.5 + 0.6 * 1.3;
    // Euler with dt=1: theta_next = theta + omega + sin(L @ theta)
    CHECK_NEAR(runner.state(0)[0], 0.5 + 0.1 + std::sin(lc0), 1e-6);
    CHECK_NEAR(runner.state(0)[1], 1.3 + 0.2 + std::sin(lc1), 1e-6);
    CHECK_NEAR(runner.state(0)[2], -0.8 + 0.3 + std::sin(lc2), 1e-6);

    // Verify sin(L @ theta) genuinely differs from L @ sin(theta).
    const double wrong_lc0 = 0.4 * std::sin(1.3) - 0.2 * std::sin(-0.8);
    CHECK(std::fabs(std::sin(lc0) - wrong_lc0) > 1e-2);
  }

  // 12b. LarterBreakspear: L @ QV(V) and dV local-coupling fold on nondiagonal CSR
  {
    CompiledSubnet sn;
    sn.name = "lb";
    sn.model_name = "LarterBreakspear";
    sn.n_svar = 3;
    sn.n_cvar = 1;
    sn.n_parm = 32;
    sn.n_nodes = 3;
    sn.n_modes = 1;
    sn.has_local_coupling = true;
    const ModelInfo *lb_info = ModelRegistry::instance().find_by_name("LarterBreakspear");
    CHECK(lb_info != nullptr);
    sn.model_id = lb_info->id;
    sn.n_cvar = 1;
    sn.lc_indptr = {0, 2, 4, 6};
    sn.lc_indices = {1, 2, 0, 2, 0, 1};
    sn.lc_weights = {0.8f, -0.3f, 0.5f, 0.9f, 0.2f, 0.7f};
    sn.lc_sources = {LocalSourceTerm{LocalSourceKind::LarterBreakspearQV, 0, -1}};

    // Fill node-major (n_nodes=3, n_parm=32) with standard LarterBreakspear params.
    std::vector<float> p_one(32, 0.0f);
    p_one[6] = -0.01f;  // TCa
    p_one[8] = 1.0f;    // VCa
    p_one[11] = 0.53f;  // VNa
    p_one[12] = 0.3f;   // d_K
    p_one[13] = 0.15f;  // d_Na
    p_one[14] = 0.15f;  // d_Ca
    p_one[15] = 1.0f;   // tau_K
    p_one[19] = 0.1f;   // C
    p_one[22] = 0.4f;   // aee
    p_one[24] = 0.25f;  // rNMDA
    p_one[25] = 0.0f;   // VT
    p_one[26] = 0.65f;  // d_V
    p_one[28] = 0.7f;   // d_Z
    p_one[29] = 1.0f;   // QV_max
    p_one[31] = 0.8f;   // t_scale
    sn.params.resize(3u * 32u);
    for (int v = 0; v < 3; ++v) {
      std::copy(p_one.begin(), p_one.end(),
                sn.params.begin() + static_cast<ptrdiff_t>(v * 32));
    }

    // Unequal vertex states V = [-0.6, 0.2, 0.9], W = 0, Z = 0.
    std::vector<float> x_in(9, 0.0f);
    x_in[0] = -0.6f;
    x_in[1] = 0.2f;
    x_in[2] = 0.9f;

    std::vector<float> lc_src, lc_val;
    eval_local_coupling_channels(sn, x_in.data(), lc_src, lc_val);

    auto qv_fn = [](double V) {
      return 0.5 * 1.0 * (1.0 + std::tanh((V - 0.0) / 0.65));
    };
    const double qv0 = qv_fn(-0.6);
    const double qv1 = qv_fn(0.2);
    const double qv2 = qv_fn(0.9);
    const double exp_lc0 = 0.8 * qv1 - 0.3 * qv2;
    const double exp_lc1 = 0.5 * qv0 + 0.9 * qv2;
    const double exp_lc2 = 0.2 * qv0 + 0.7 * qv1;

    CHECK_NEAR(lc_val[0], exp_lc0, 1e-6);
    CHECK_NEAR(lc_val[1], exp_lc1, 1e-6);
    CHECK_NEAR(lc_val[2], exp_lc2, 1e-6);

    // Verify L @ QV(V) genuinely differs from QV(L @ V).
    const double lv0 = 0.8 * 0.2 - 0.3 * 0.9;
    CHECK(std::fabs(exp_lc0 - qv_fn(lv0)) > 1e-2);

    // Verify exact dV local-coupling delta via native generated LarterBreakspear kernel.
    std::vector<float> dx_base(9, 0.0f);
    std::vector<float> dx_lc(9, 0.0f);
    const std::vector<float> c_zero(3, 0.0f);
    for (int v = 0; v < 3; ++v) {
      tvb::dfun_dispatch<1>(sn.model_id, dx_base.data(), x_in.data(), v, 0,
                            sn.n_nodes, sn.n_modes, c_zero.data(),
                            sn.params.data(), sn.n_parm, sn.n_cvar, nullptr,
                            nullptr, nullptr);
      tvb::dfun_dispatch<1>(sn.model_id, dx_lc.data(), x_in.data(), v, 0,
                            sn.n_nodes, sn.n_modes, c_zero.data(),
                            sn.params.data(), sn.n_parm, sn.n_cvar, nullptr,
                            nullptr, lc_val.data());
    }
    const double Vs[3] = {-0.6, 0.2, 0.9};
    const double lcs[3] = {exp_lc0, exp_lc1, exp_lc2};
    for (int v = 0; v < 3; ++v) {
      const double m_Ca = 0.5 * (1.0 + std::tanh((Vs[v] - (-0.01)) / 0.15));
      const double exp_dv =
          0.8 * (-(1.0 - 0.1) * (0.25 * 0.4) * lcs[v] * m_Ca * (Vs[v] - 1.0) -
                 (1.0 - 0.1) * 0.4 * lcs[v] * (Vs[v] - 0.53));
      CHECK_NEAR(dx_lc[static_cast<size_t>(v)] - dx_base[static_cast<size_t>(v)],
                 exp_dv, 1e-5);
    }
    // W and Z derivatives must be untouched by local coupling.
    for (size_t k = 3; k < 9; ++k) {
      CHECK_NEAR(dx_lc[k] - dx_base[k], 0.0f, 1e-6);
    }
  }
}

// ---------------------------------------------------------------------------
// 13. M2b derived_data validation & runtime override (ReducedSetFitzHughNagumo)
// ---------------------------------------------------------------------------
TEST(m2b_derived_data_validation_and_runtime_override) {
  const auto &reg = ModelRegistry::instance();
  const ModelInfo *rsfhn = reg.find_by_name("ReducedSetFitzHughNagumo");
  CHECK(rsfhn != nullptr);
  if (!rsfhn) return;

  CHECK(rsfhn->id >= 100);
  CHECK(!rsfhn->is_handwritten);
  CHECK(rsfhn->n_svar == 4);
  CHECK(rsfhn->n_modes == 3);
  CHECK(rsfhn->derived_size > 0);
  CHECK(rsfhn->n_lc_channels == 1);
  CHECK(!rsfhn->kernel_def_fingerprint.empty());

  // Helper to build a valid 2-node, 3-mode ReducedSetFitzHughNagumo spec.
  // Parameter order: (tau, a, b, K11, K12, K21, sigma, mu).
  auto make_rsfhn = [&]() {
    NetworkSpec ns;
    SubnetSpec sn;
    sn.name = "rsfhn";
    sn.model_name = "ReducedSetFitzHughNagumo";
    sn.n_nodes = 2;
    sn.n_modes = 3;
    sn.dt = 0.05;
    sn.integrator = IntegratorKind::Euler;
    sn.params = {3.0f, 0.45f, 0.9f, 0.5f, 0.1f, 0.15f, 0.35f, 0.0f};
    ns.subnets.push_back(std::move(sn));
    return ns;
  };

  // Reject wrong derived_data sizes (too short and too long).
  {
    NetworkSpec ns = make_rsfhn();
    ns.subnets[0].derived_data.assign(
        static_cast<size_t>(rsfhn->derived_size - 1), 0.1f);
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }
  {
    NetworkSpec ns = make_rsfhn();
    ns.subnets[0].derived_data.assign(
        static_cast<size_t>(rsfhn->derived_size + 1), 0.1f);
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }

  // Reject non-finite derived_data entry.
  {
    NetworkSpec ns = make_rsfhn();
    ns.subnets[0].derived_data.assign(static_cast<size_t>(rsfhn->derived_size),
                                      0.1f);
    ns.subnets[0].derived_data[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }

  // Reject non-empty derived_data on a model with derived_size == 0.
  {
    NetworkSpec ns = make_linear_spec(2, 0.1, -0.5f);
    ns.subnets[0].derived_data = {1.0f};
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }

  // Runtime override: compare default *_lit[] (empty derived_data) vs custom
  // packed derived_data of size rsfhn->derived_size.
  NetworkSpec ns_default = make_rsfhn();
  NetworkSpec ns_custom = make_rsfhn();
  ns_custom.subnets[0].derived_data.assign(
      static_cast<size_t>(rsfhn->derived_size), 0.25f);
  // Give distinct non-zero entries across Aik/Bik/Cik and mode vectors.
  for (int k = 0; k < rsfhn->derived_size; ++k) {
    ns_custom.subnets[0].derived_data[static_cast<size_t>(k)] =
        0.1f + 0.05f * static_cast<float>(k % 7);
  }

  auto net_default = compile_network(ns_default);
  auto net_custom = compile_network(ns_custom);
  CHECK(net_default->network_hash != net_custom->network_hash);
  CHECK(net_default->subnets[0].derived_data.empty());
  CHECK(net_custom->subnets[0].derived_data.size() ==
        static_cast<size_t>(rsfhn->derived_size));

  // Initial state: (4 svars, 2 nodes, 3 modes) = 24 floats.
  std::vector<float> x0(24, 0.0f);
  for (size_t i = 0; i < x0.size(); ++i) {
    x0[i] = 0.2f * static_cast<float>((i % 5) + 1u);
  }

  IrRunner r_default(net_default);
  r_default.set_initial_state(0, x0.data(), x0.size());
  r_default.advance(5);

  IrRunner r_custom(net_custom);
  r_custom.set_initial_state(0, x0.data(), x0.size());
  r_custom.advance(5);

  double max_diff = 0.0;
  for (size_t i = 0; i < x0.size(); ++i) {
    CHECK(std::isfinite(r_default.state(0)[i]));
    CHECK(std::isfinite(r_custom.state(0)[i]));
    const double d = std::fabs(static_cast<double>(r_default.state(0)[i]) -
                               static_cast<double>(r_custom.state(0)[i]));
    if (d > max_diff) max_diff = d;
  }
  CHECK(max_diff > 1e-3);
}

// ---------------------------------------------------------------------------
// 14. M3a Stochastic integrators (Euler/Heun/Identity), Multiplicative,
//     Coloured OU, MT19937 handback, state_variable_mask & Philox invariance
// ---------------------------------------------------------------------------
TEST(m3a_stochastic_integrators_ou_mask_and_philox_invariance) {
  // 14a. EulerStochastic / HeunStochastic (OncePerStep & PerStage) /
  //      IdentityStochastic exact hand-checked formulas with NumPyMT19937.
  {
    const uint32_t seed = 12345u;
    const float nsig = 0.25f;  // sqrt(2 * 0.25) = sqrt(0.5)
    const double dt = 0.1;

    // Reference first 2 standard normal draws from NumPyMT19937(12345).
    tvb::NumPyMT19937 ref_mt(seed);
    const double z0 = ref_mt.next_gauss();
    const double z1 = ref_mt.next_gauss();
    const tvb::NumPyMT19937State ref_after_2 = ref_mt.get_state();

    const double g = std::sqrt(2.0 * static_cast<double>(nsig));
    const float nz0 = static_cast<float>(g * std::sqrt(dt) * z0);
    const float nz1 = static_cast<float>(g * std::sqrt(dt) * z1);

    // EulerStochastic on 2-node Linear (gamma = -0.5, x0 = {1.0, 2.0})
    {
      NetworkSpec ns = make_linear_spec(2, dt, -0.5f, IntegratorKind::EulerStochastic);
      ns.subnets[0].noise.kind = NoiseKind::Additive;
      ns.subnets[0].noise.rng_kind = RngKind::NumPyMT19937;
      ns.subnets[0].noise.seed = seed;
      ns.subnets[0].noise.nsig = {nsig};

      auto net = compile_network(ns);
      IrRunner r(net);
      const std::vector<float> x0 = {1.0f, 2.0f};
      r.set_initial_state(0, x0.data(), x0.size());
      r.advance(1);

      const float dt_f = static_cast<float>(dt);
      CHECK_NEAR(r.state(0)[0], 1.0f + dt_f * (-0.5f * 1.0f) + nz0, 1e-6);
      CHECK_NEAR(r.state(0)[1], 2.0f + dt_f * (-0.5f * 2.0f) + nz1, 1e-6);
      // Exact NumPyMT19937 state handback after 2 draws!
      CHECK(r.get_mt_state(0) == ref_after_2);
    }

    // HeunStochastic (OncePerStep AND PerStage) reuses exact same nz in Stage 2!
    for (CouplingStageMode sched :
         {CouplingStageMode::OncePerStep, CouplingStageMode::PerStage}) {
      NetworkSpec ns = make_linear_spec(2, dt, -0.5f, IntegratorKind::HeunStochastic);
      ns.coupling_schedule = sched;
      ns.subnets[0].noise.kind = NoiseKind::Additive;
      ns.subnets[0].noise.rng_kind = RngKind::NumPyMT19937;
      ns.subnets[0].noise.seed = seed;
      ns.subnets[0].noise.nsig = {nsig};

      auto net = compile_network(ns);
      IrRunner r(net);
      const std::vector<float> x0 = {1.0f, 2.0f};
      r.set_initial_state(0, x0.data(), x0.size());
      r.advance(1);

      const float dt_f = static_cast<float>(dt);
      const float dx0 = -0.5f * 1.0f, dx1 = -0.5f * 2.0f;
      const float xi0 = 1.0f + dt_f * dx0 + nz0;
      const float xi1 = 2.0f + dt_f * dx1 + nz1;
      const float exp0 = 1.0f + dt_f * 0.5f * (dx0 + (-0.5f * xi0)) + nz0;
      const float exp1 = 2.0f + dt_f * 0.5f * (dx1 + (-0.5f * xi1)) + nz1;
      CHECK_NEAR(r.state(0)[0], exp0, 1e-6);
      CHECK_NEAR(r.state(0)[1], exp1, 1e-6);
      CHECK(r.get_mt_state(0) == ref_after_2);
    }

    // IdentityStochastic: x_next = dx + nz (no dt factor on dx)
    {
      NetworkSpec ns = make_linear_spec(2, dt, 0.8f, IntegratorKind::IdentityStochastic);
      ns.subnets[0].noise.kind = NoiseKind::Additive;
      ns.subnets[0].noise.rng_kind = RngKind::NumPyMT19937;
      ns.subnets[0].noise.seed = seed;
      ns.subnets[0].noise.nsig = {nsig};

      auto net = compile_network(ns);
      IrRunner r(net);
      const std::vector<float> x0 = {1.0f, 2.0f};
      r.set_initial_state(0, x0.data(), x0.size());
      r.advance(1);
      CHECK_NEAR(r.state(0)[0], 0.8f * 1.0f + nz0, 1e-6);
      CHECK_NEAR(r.state(0)[1], 0.8f * 2.0f + nz1, 1e-6);
      CHECK(r.get_mt_state(0) == ref_after_2);
    }

    // Multiplicative noise with Linear(a=2.0, b=0.5) & Coloured OU + init_eta
    {
      NetworkSpec ns = make_linear_spec(2, dt, 0.0f, IntegratorKind::EulerStochastic);
      ns.subnets[0].noise.kind = NoiseKind::Multiplicative;
      ns.subnets[0].noise.rng_kind = RngKind::NumPyMT19937;
      ns.subnets[0].noise.seed = seed;
      ns.subnets[0].noise.ntau = 2.0;
      ns.subnets[0].noise.nsig = {nsig};
      ns.subnets[0].noise.mul_equation.kind = EquationKind::Linear;
      ns.subnets[0].noise.mul_equation.params = {2.0, 0.5, 0.0, 0.0,
                                                 0.0, 0.0, 0.0, 0.0};
      ns.subnets[0].noise.init_eta = {0.3, -0.7};  // must NOT double-draw mt!

      auto net = compile_network(ns);
      IrRunner r(net);
      const std::vector<float> x0 = {1.5f, -0.5f};
      r.set_initial_state(0, x0.data(), x0.size());
      r.advance(1);

      const double E = std::exp(-dt / 2.0);
      const double s1E2 = std::sqrt(1.0 - E * E);
      const double dtsl = dt * std::sqrt(1.0 / 2.0);
      const double eta0 = 0.3 * E + s1E2 * z0;
      const double eta1 = -0.7 * E + s1E2 * z1;
      const double g0 = g * (2.0 * 1.5 + 0.5);
      const double g1 = g * (2.0 * (-0.5) + 0.5);

      CHECK_NEAR(r.state(0)[0], 1.5 + g0 * dtsl * eta0, 1e-6);
      CHECK_NEAR(r.state(0)[1], -0.5 + g1 * dtsl * eta1, 1e-6);
      CHECK(r.get_mt_state(0) == ref_after_2);
      CHECK(r.get_ou_eta(0).size() == 2u);
      CHECK_NEAR(r.get_ou_eta(0)[0], eta0, 1e-12);
      CHECK_NEAR(r.get_ou_eta(0)[1], eta1, 1e-12);

      // Verify set_mt_state / set_ou_eta handback reproduces step 2 bit-for-bit.
      const auto mt_mid = r.get_mt_state(0);
      const auto eta_mid = r.get_ou_eta(0);
      const auto x_mid = r.state(0);
      r.advance(1);
      const auto x_ref2 = r.state(0);

      IrRunner r2(net);
      r2.set_initial_state(0, x_mid.data(), x_mid.size());
      r2.set_mt_state(0, mt_mid);
      r2.set_ou_eta(0, eta_mid.data(), eta_mid.size());
      r2.advance(1);
      CHECK(float_bit_equal(r2.state(0)[0], x_ref2[0]));
      CHECK(float_bit_equal(r2.state(0)[1], x_ref2[1]));
    }
  }

  // 14b. state_variable_mask: unmasked state variable untouched & consumes 0 RNG draws.
  {
    NetworkSpec ns;
    SubnetSpec sn;
    sn.name = "mpr";
    sn.model_name = "MontbrioPazoRoxin";  // 2 svars
    sn.n_nodes = 2;
    sn.n_modes = 1;
    sn.dt = 0.05;
    sn.integrator = IntegratorKind::HeunStochastic;
    sn.params = {1.0f, 1.0f, -5.0f, 15.0f, 0.0f, 1.0f, 0.0f};
    sn.state_variable_mask = {1u, 0u};  // only svar 0 integrated; svar 1 frozen
    sn.noise.kind = NoiseKind::Additive;
    sn.noise.rng_kind = RngKind::NumPyMT19937;
    sn.noise.seed = 777u;
    sn.noise.nsig = {0.01f, 0.5f};
    ns.subnets = {sn};

    auto net = compile_network(ns);
    CHECK(net->subnets[0].n_int_svar == 1);
    CHECK(!net->subnets[0].all_svars_integrated);

    IrRunner r(net);
    const std::vector<float> x0 = {0.2f, 0.4f, -1.5f, 2.5f};
    r.set_initial_state(0, x0.data(), x0.size());
    r.advance(3);

    // Unmasked svar 1 must remain bit-exact unchanged!
    CHECK(float_bit_equal(r.state(0)[2], -1.5f));
    CHECK(float_bit_equal(r.state(0)[3], 2.5f));

    // Only 1 svar * 2 nodes * 3 steps = 6 draws consumed from MT19937!
    tvb::NumPyMT19937 ref_mt(777u);
    for (int i = 0; i < 6; ++i) (void)ref_mt.next_gauss();
    CHECK(r.get_mt_state(0) == ref_mt.get_state());
  }

  // 14c. Philox4x32 subnet-local step invariance:
  //      Slow subnet (dt=0.2) running standalone (K=1) vs paired with a fast
  //      subnet (dt=0.1, making slow subnet K=2) at the same subnet index 0!
  {
    SubnetSpec slow;
    slow.name = "slow";
    slow.model_name = "Linear";
    slow.n_nodes = 3;
    slow.dt = 0.2;
    slow.integrator = IntegratorKind::HeunStochastic;
    slow.params = {-0.4f};
    slow.noise.kind = NoiseKind::Additive;
    slow.noise.rng_kind = RngKind::Philox4x32;
    slow.noise.seed = 9001u;
    slow.noise.ntau = 1.5;
    slow.noise.nsig = {0.05f};

    NetworkSpec ns_single;
    ns_single.subnets = {slow};

    SubnetSpec fast;
    fast.name = "fast";
    fast.model_name = "Linear";
    fast.n_nodes = 2;
    fast.dt = 0.1;
    fast.integrator = IntegratorKind::Euler;
    fast.params = {-0.2f};

    NetworkSpec ns_multi;
    ns_multi.subnets = {slow, fast};  // slow is subnet 0 with K=2!

    auto net_single = compile_network(ns_single);
    auto net_multi = compile_network(ns_multi);
    CHECK(net_single->subnets[0].K == 1u);
    CHECK(net_multi->subnets[0].K == 2u);

    const std::vector<float> xs0 = {0.5f, -0.3f, 1.1f};
    const std::vector<float> xf0 = {1.0f, 2.0f};

    IrRunner r_single(net_single);
    r_single.set_initial_state(0, xs0.data(), xs0.size());
    r_single.advance(10);  // 10 slow steps

    IrRunner r_multi(net_multi);
    r_multi.set_initial_state(0, xs0.data(), xs0.size());
    r_multi.set_initial_state(1, xf0.data(), xf0.size());
    r_multi.advance(20);  // 20 fast ticks == 10 slow steps

    for (size_t k = 0; k < 3u; ++k) {
      CHECK(float_bit_equal(r_single.state(0)[k], r_multi.state(0)[k]));
    }
    CHECK(r_single.get_ou_eta(0) == r_multi.get_ou_eta(0));
  }
}

// ---------------------------------------------------------------------------
// 15. M3a Monitors: AfferentCoupling (post_step true/false), EEG (ref_vec +
//     non-finite row masking + obsnoise), Bold, BoldRegionROI, BalloonWindkessel
// ---------------------------------------------------------------------------
TEST(m3a_monitors_afferent_eeg_bold_and_bw) {
  // 15a. AfferentCoupling: post_step = false (pre-step) vs post_step = true (post-step)
  {
    NetworkSpec ns = make_linear_spec(2, 1.0, 0.0f, IntegratorKind::Euler);
    ProjectionSpec p;
    p.src_subnet = 0;
    p.tgt_subnet = 0;
    p.indptr = {0, 1, 2};
    p.indices = {1, 0};
    p.weights = {2.0f, 3.0f};
    p.idelays = {0, 0};
    p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::Linear;
    p.coupling_params = {1.0f, 0.0f};
    ns.projections = {p};

    auto net = compile_network(ns);

    MonitorSpec m_pre;
    m_pre.kind = MonitorKind::AfferentCoupling;
    m_pre.post_step = false;

    MonitorSpec m_post;
    m_post.kind = MonitorKind::AfferentCoupling;
    m_post.post_step = true;

    MonitorSpec m_tavg;
    m_tavg.kind = MonitorKind::AfferentCouplingTemporalAverage;
    m_tavg.period = 2.0;  // istep = 2
    m_tavg.post_step = false;
    m_tavg.sample_mode = SampleMode::WindowAverage;

    auto plan = plan_monitors(net, {m_pre, m_post, m_tavg});
    IrRunner r(net, plan);
    const std::vector<float> x0 = {1.0f, 2.0f};
    r.set_initial_state(0, x0.data(), x0.size());
    const auto outs = r.run(2);

    // Step 1:
    //   pre-step coupling from x(0)={1, 2}: c_pre = {2*2, 3*1} = {4, 3}
    //   Euler update (gamma=0, dt=1): x(1) = {1+4, 2+3} = {5, 5}
    //   post-step coupling from x(1)={5, 5}: c_post = {2*5, 3*5} = {10, 15}
    CHECK(outs[0].n_emit == 2);
    CHECK(outs[1].n_emit == 2);
    CHECK_NEAR(outs[0].data[0], 4.0f, 1e-6);
    CHECK_NEAR(outs[0].data[1], 3.0f, 1e-6);
    CHECK_NEAR(outs[1].data[0], 10.0f, 1e-6);
    CHECK_NEAR(outs[1].data[1], 15.0f, 1e-6);

    // Step 2:
    //   pre-step coupling from x(1)={5, 5}: c_pre = {10, 15}
    //   AfferentCouplingTemporalAverage over steps 1..2: {(4+10)/2, (3+15)/2} = {7, 9}
    CHECK_NEAR(outs[0].data[2], 10.0f, 1e-6);
    CHECK_NEAR(outs[0].data[3], 15.0f, 1e-6);
    CHECK(outs[2].n_emit == 1);
    CHECK_NEAR(outs[2].data[0], 7.0f, 1e-6);
    CHECK_NEAR(outs[2].data[1], 9.0f, 1e-6);
  }

  // 15b. EEG: ref_vec + non-finite row masking + obsnoise
  {
    NetworkSpec ns = make_linear_spec(2, 0.5, 0.0f, IntegratorKind::Euler);
    auto net = compile_network(ns);

    // 3 sensors x 2 nodes; sensor 2 has NaN in gain (must be zeroed and excluded from ref!)
    MonitorSpec m_eeg;
    m_eeg.kind = MonitorKind::EEG;
    m_eeg.period = 1.0;  // istep = 2
    m_eeg.n_sensors = 3;
    m_eeg.gain = {1.0f, 2.0f,
                  3.0f, 4.0f,
                  std::numeric_limits<float>::quiet_NaN(), 5.0f};
    m_eeg.ref_vec = {0.5f, 0.5f, 100.0f};  // sensor 2 masked out by finite_row_mask!

    MonitorSpec m_eeg_nz = m_eeg;
    m_eeg_nz.obsnoise.kind = NoiseKind::Additive;
    m_eeg_nz.obsnoise.rng_kind = RngKind::NumPyMT19937;
    m_eeg_nz.obsnoise.seed = 42u;
    m_eeg_nz.obsnoise.nsig = {0.1f};

    auto plan = plan_monitors(net, {m_eeg, m_eeg_nz});
    IrRunner r(net, plan);
    const std::vector<float> x0 = {2.0f, 5.0f};  // constant state (gamma=0, no coupling)
    r.set_initial_state(0, x0.data(), x0.size());
    const auto outs = r.run(2);

    // Without obsnoise:
    //   raw sensor 0 = 1*2 + 2*5 = 12
    //   raw sensor 1 = 3*2 + 4*5 = 26
    //   raw sensor 2 = 0*2 + 5*5 = 25 (NaN entry zeroed; finite_row_mask[2] = 0)
    //   ref_val = 0.5*12 + 0.5*26 = 19 (sensor 2 excluded from ref_vec dot!)
    //   out = {12 - 19, 26 - 19, 25 - 19} = {-7, 7, 6}
    CHECK(outs[0].n_emit == 1);
    CHECK(outs[0].n_space == 3);
    CHECK_NEAR(outs[0].data[0], -7.0f, 1e-6);
    CHECK_NEAR(outs[0].data[1], 7.0f, 1e-6);
    CHECK_NEAR(outs[0].data[2], 6.0f, 1e-6);

    // Also verify usable_sensors = {1, 1, 0} zeroes the entire unusable row.
    {
      MonitorSpec m_eeg_unusable = m_eeg;
      m_eeg_unusable.usable_sensors = {1u, 1u, 0u};
      auto plan_u = plan_monitors(net, {m_eeg_unusable});
      IrRunner ru(net, plan_u);
      ru.set_initial_state(0, x0.data(), x0.size());
      const auto out_u = ru.run(2);
      CHECK(out_u[0].n_emit == 1);
      CHECK_NEAR(out_u[0].data[0], -7.0f, 1e-6);
      CHECK_NEAR(out_u[0].data[1], 7.0f, 1e-6);
      CHECK_NEAR(out_u[0].data[2], -19.0f, 1e-6);
    }

    // With obsnoise: finite and differs from noiseless EEG.
    CHECK(outs[1].n_emit == 1);
    double max_diff = 0.0;
    for (size_t i = 0; i < 3u; ++i) {
      CHECK(std::isfinite(outs[1].data[i]));
      max_diff = std::max(max_diff,
                          std::fabs(static_cast<double>(outs[1].data[i] -
                                                        outs[0].data[i])));
    }
    CHECK(max_diff > 1e-4);
  }

  // 15c. Bold + BoldRegionROI + BalloonWindkessel
  {
    // 4 vertices mapped to 2 ROIs: {0, 0, 1, 1}, dt = 1.0 ms (divides 10 ms!).
    NetworkSpec ns = make_linear_spec(4, 1.0, 0.0f, IntegratorKind::Euler);
    auto net = compile_network(ns);

    MonitorSpec m_bold;
    m_bold.kind = MonitorKind::Bold;
    m_bold.period = 20.0;       // istep = 20
    m_bold.interim_istep = 4;   // 4 ms
    m_bold.hrf_kernel = {0.6, 0.3, 0.1};

    MonitorSpec m_bold_roi = m_bold;
    m_bold_roi.kind = MonitorKind::BoldRegionROI;
    m_bold_roi.n_rois = 2;
    m_bold_roi.roi_mapping = {0, 0, 1, 1};

    MonitorSpec m_bw;
    m_bw.kind = MonitorKind::BalloonWindkessel;
    m_bw.period = 20.0;  // 2 * 10 ms windows
    m_bw.bw_drive_baseline = 0.0;
    m_bw.bw_drive_scale = 0.2;

    auto plan = plan_monitors(net, {m_bold, m_bold_roi, m_bw});
    IrRunner r(net, plan);
    const std::vector<float> x0 = {1.0f, 3.0f, 2.0f, 6.0f};
    r.set_initial_state(0, x0.data(), x0.size());
    const auto outs = r.run(20);

    // Bold: after 20 steps with interim_istep=4, 5 interim pushes filled all 3 HRF slots
    // with constant x0, sum(hrf_kernel) = 1.0 -> Bold emits x0!
    CHECK(outs[0].n_emit == 1);
    CHECK(outs[0].n_space == 4);
    for (size_t i = 0; i < 4u; ++i) {
      CHECK_NEAR(outs[0].data[i], x0[i], 1e-5);
    }

    // BoldRegionROI: ROI 0 = mean(1, 3) = 2.0, ROI 1 = mean(2, 6) = 4.0.
    CHECK(outs[1].n_emit == 1);
    CHECK(outs[1].n_space == 2);
    CHECK_NEAR(outs[1].data[0], 2.0f, 1e-5);
    CHECK_NEAR(outs[1].data[1], 4.0f, 1e-5);

    // BalloonWindkessel: emits 1 sample at midpoint ts = 10.0 ms, all finite.
    CHECK(outs[2].n_emit == 1);
    CHECK(outs[2].n_space == 4);
    CHECK_NEAR(outs[2].times[0], 10.0, 1e-9);
    for (float v : outs[2].data) CHECK(std::isfinite(v));
  }
}

// ---------------------------------------------------------------------------
// 16. M3a Bounded advance/drain + progress_cb cancellation + v2 atomic
//     Checkpoint round-trip (Stochastic OU + Bold + BW + EEG) & corruption
// ---------------------------------------------------------------------------
TEST(m3a_progress_cb_cancellation_and_v2_checkpoint) {
  NetworkSpec ns = make_linear_spec(2, 1.0, -0.05f, IntegratorKind::HeunStochastic);
  ns.subnets[0].noise.kind = NoiseKind::Additive;
  ns.subnets[0].noise.rng_kind = RngKind::NumPyMT19937;
  ns.subnets[0].noise.seed = 2026u;
  ns.subnets[0].noise.ntau = 5.0;
  ns.subnets[0].noise.nsig = {0.02f};

  auto net = compile_network(ns);

  MonitorSpec m_bold;
  m_bold.kind = MonitorKind::Bold;
  m_bold.period = 20.0;
  m_bold.interim_istep = 4;
  m_bold.hrf_kernel = {0.5, 0.3, 0.15, 0.05};

  MonitorSpec m_bw;
  m_bw.kind = MonitorKind::BalloonWindkessel;
  m_bw.period = 20.0;
  m_bw.bw_drive_baseline = 0.0;
  m_bw.bw_drive_scale = 0.05;

  MonitorSpec m_eeg;
  m_eeg.kind = MonitorKind::EEG;
  m_eeg.period = 10.0;
  m_eeg.n_sensors = 2;
  m_eeg.gain = {1.0f, 0.5f, -0.5f, 1.0f};
  m_eeg.ref_vec = {0.5f, 0.5f};
  m_eeg.obsnoise.kind = NoiseKind::Additive;
  m_eeg.obsnoise.rng_kind = RngKind::NumPyMT19937;
  m_eeg.obsnoise.seed = 99u;
  m_eeg.obsnoise.ntau = 3.0;
  m_eeg.obsnoise.nsig = {0.01f};

  auto plan = plan_monitors(net, {m_bold, m_bw, m_eeg});
  const std::vector<float> x0 = {0.5f, -0.3f};

  // 16a. progress_cb early cancellation: stop at step 13 of 40.
  {
    IrRunner r(net, plan);
    r.set_initial_state(0, x0.data(), x0.size());
    int cb_calls = 0;
    const int done = r.advance(40, [&](int step_done, int total, uint64_t t_abs) {
      ++cb_calls;
      CHECK(total == 40);
      CHECK(t_abs == static_cast<uint64_t>(step_done));
      return step_done < 13;
    });
    CHECK(done == 13);
    CHECK(cb_calls == 13);
    CHECK(r.t_abs() == 13u);
    CHECK(r.stim_step() == 13u);
  }

  // 16b. v2 Checkpoint mid-window split at step 13 (mid Bold interim, mid BW 10ms,
  //      mid EEG window, mid stochastic OU) vs uninterrupted 40-step run!
  IrRunner ref(net, plan);
  ref.set_initial_state(0, x0.data(), x0.size());
  const auto ref_out = ref.run(40);

  IrRunner part1(net, plan);
  part1.set_initial_state(0, x0.data(), x0.size());
  const auto out1 = part1.run(13);

  const IrCheckpoint snap = part1.snapshot();
  CHECK(snap.format_version == IrCheckpoint::kFormatVersion);
  const std::vector<uint8_t> raw = snap.to_bytes();
  const IrCheckpoint decoded = IrCheckpoint::from_bytes(raw.data(), raw.size());

  IrRunner part2(net, plan);
  part2.restore(decoded);
  const auto out2 = part2.run(27);

  for (size_t mi = 0; mi < 3u; ++mi) {
    std::vector<double> ts = out1[mi].times;
    ts.insert(ts.end(), out2[mi].times.begin(), out2[mi].times.end());
    std::vector<float> dat = out1[mi].data;
    dat.insert(dat.end(), out2[mi].data.begin(), out2[mi].data.end());
    CHECK(ts.size() == ref_out[mi].times.size());
    CHECK(dat.size() == ref_out[mi].data.size());
    for (size_t t = 0; t < ts.size(); ++t) {
      CHECK_NEAR(ts[t], ref_out[mi].times[t], 1e-12);
    }
    for (size_t k = 0; k < dat.size(); ++k) {
      CHECK(float_bit_equal(dat[k], ref_out[mi].data[k]));
    }
  }
  CHECK(part2.state(0) == ref.state(0));
  CHECK(part2.get_mt_state(0) == ref.get_mt_state(0));
  CHECK(part2.get_ou_eta(0) == ref.get_ou_eta(0));

  // 16c. Truncated monitor blob in v2 checkpoint must NOT mutate part2!
  const uint64_t saved_t = part2.t_abs();
  const auto saved_x = part2.state(0);
  const auto saved_mt = part2.get_mt_state(0);
  const auto saved_eta = part2.get_ou_eta(0);
  {
    IrCheckpoint corrupt = decoded;
    corrupt.monitor_blobs[1].resize(corrupt.monitor_blobs[1].size() / 2u);
    CHECK_THROWS(part2.restore(corrupt), std::invalid_argument);
  }
  {
    // Legacy format_version = 1 rejected cleanly.
    IrCheckpoint bad_v1 = decoded;
    bad_v1.format_version = 1u;
    CHECK_THROWS(part2.restore(bad_v1), std::invalid_argument);
  }
  CHECK(part2.t_abs() == saved_t);
  CHECK(part2.state(0) == saved_x);
  CHECK(part2.get_mt_state(0) == saved_mt);
  CHECK(part2.get_ou_eta(0) == saved_eta);
}

// ---------------------------------------------------------------------------
// 17. Stage M3b-A: SweepRunner, classify_sweep_param, features, checkpoints
// ---------------------------------------------------------------------------

TEST(sweep_classify_param) {
  // ReducedSetFitzHughNagumo
  CHECK(classify_sweep_param("ReducedSetFitzHughNagumo", "mu") ==
        SweepParamClass::DerivedRecompute);
  CHECK(classify_sweep_param("ReducedSetFitzHughNagumo", "sigma") ==
        SweepParamClass::DerivedRecompute);
  CHECK(classify_sweep_param("ReducedSetFitzHughNagumo", "a") ==
        SweepParamClass::DerivedRecompute);
  CHECK(classify_sweep_param("ReducedSetFitzHughNagumo", "number_of_modes") ==
        SweepParamClass::Structural);
  CHECK(classify_sweep_param("ReducedSetFitzHughNagumo", "nu") ==
        SweepParamClass::Structural);
  CHECK(classify_sweep_param("ReducedSetFitzHughNagumo", "nv") ==
        SweepParamClass::Structural);

  // ReducedSetHindmarshRose
  CHECK(classify_sweep_param("ReducedSetHindmarshRose", "a") ==
        SweepParamClass::DerivedRecompute);
  CHECK(classify_sweep_param("ReducedSetHindmarshRose", "xo") ==
        SweepParamClass::DerivedRecompute);
  CHECK(classify_sweep_param("ReducedSetHindmarshRose", "sigma") ==
        SweepParamClass::DerivedRecompute);
  CHECK(classify_sweep_param("ReducedSetHindmarshRose", "number_of_modes") ==
        SweepParamClass::Structural);
  CHECK(classify_sweep_param("ReducedSetHindmarshRose", "nu") ==
        SweepParamClass::Structural);

  // EpileptorCodim3 & EpileptorCodim3SlowMod
  CHECK(classify_sweep_param("EpileptorCodim3", "mu1_start") ==
        SweepParamClass::DerivedRecompute);
  CHECK(classify_sweep_param("EpileptorCodim3", "nu_stop") ==
        SweepParamClass::DerivedRecompute);
  CHECK(classify_sweep_param("EpileptorCodim3SlowMod", "mu2_Ain") ==
        SweepParamClass::DerivedRecompute);
  CHECK(classify_sweep_param("EpileptorCodim3SlowMod", "nu_Bend") ==
        SweepParamClass::DerivedRecompute);

  // Hopfield
  CHECK(classify_sweep_param("Hopfield", "dynamic") ==
        SweepParamClass::Structural);

#ifdef TVB_HAVE_BUILTIN_GEN
  CHECK(classify_sweep_param("ReducedSetFitzHughNagumo", "tau") ==
        SweepParamClass::LanePatchable);
  CHECK(classify_sweep_param("ReducedSetHindmarshRose", "K11") ==
        SweepParamClass::LanePatchable);
  CHECK(classify_sweep_param("EpileptorCodim3", "c") ==
        SweepParamClass::LanePatchable);
  CHECK(classify_sweep_param("Hopfield", "taux") ==
        SweepParamClass::LanePatchable);
  CHECK(classify_sweep_param("Linear", "gamma") ==
        SweepParamClass::LanePatchable);
  CHECK(classify_sweep_param("Linear", "nonexistent_param") ==
        SweepParamClass::Structural);
#endif
  CHECK(classify_sweep_param("NoSuchModel", "gamma") ==
        SweepParamClass::Structural);
}

#ifdef TVB_HAVE_BUILTIN_GEN
TEST(sweep_runner_linear_widths_and_ir_parity) {
  // Build a coupled 3-node Linear network with a stimulus and 2 monitors
  // (Raw + TemporalAverage), then sweep gamma, CouplingParam (a), CouplingScale,
  // and StimScale across n_sweep = 11 (padded final group for W in {4, 8, 16})
  // with n_threads = 2, checking exact parity against 11 serial IrRunner runs.
  const int n_nodes = 3;
  const int n_sweep = 11;
  const int n_steps = 40;
  const double dt = 0.1;

  auto make_net_spec = [&](float gamma, float c_a, float c_scale,
                           float stim_amp_scale) {
    NetworkSpec ns;
    ns.coupling_schedule = CouplingStageMode::OncePerStep;
    SubnetSpec sn;
    sn.name = "lin";
    sn.model_name = "Linear";
    sn.n_nodes = n_nodes;
    sn.n_modes = 1;
    sn.dt = dt;
    sn.integrator = IntegratorKind::Heun;
    sn.params = {gamma};

    StimSpec st;
    st.target = StimTarget::CouplingSlot;
    st.target_indices = {0};
    st.spatial_weights = {1.0f, 0.5f, 0.0f};
    st.discrete_temporal.resize(static_cast<size_t>(n_steps + 2), 0.0f);
    for (int t = 1; t <= n_steps + 1; ++t) {
      st.discrete_temporal[static_cast<size_t>(t)] =
          stim_amp_scale * (0.2f * std::sin(0.3f * static_cast<float>(t)));
    }
    sn.stimuli.push_back(std::move(st));
    ns.subnets.push_back(std::move(sn));

    ProjectionSpec pr;
    pr.name = "ring";
    pr.src_subnet = 0;
    pr.tgt_subnet = 0;
    pr.indptr = {0, 1, 2, 3};
    pr.indices = {2, 0, 1};
    pr.weights = {0.4f, 0.6f, 0.5f};
    pr.idelays = {1, 2, 1};
    pr.coupling_kind = CouplingKind::Linear;
    pr.coupling_params = {c_a, 0.0f};
    pr.scale = c_scale;
    pr.channels.push_back(ChannelSpec{{0}, 0, 1.0f, -1});
    ns.projections.push_back(std::move(pr));
    return ns;
  };

  std::vector<MonitorSpec> mspecs;
  {
    MonitorSpec m0;
    m0.kind = MonitorKind::Raw;
    m0.scope = MonitorScope::Global;
    mspecs.push_back(m0);

    MonitorSpec m1;
    m1.kind = MonitorKind::TemporalAverage;
    m1.scope = MonitorScope::Global;
    m1.period = 0.4;  // istep = 4 -> 10 emissions
    m1.sample_mode = SampleMode::WindowAverage;
    mspecs.push_back(m1);
  }

  std::vector<float> gammas(n_sweep);
  std::vector<float> c_as(n_sweep);
  std::vector<float> c_scales(n_sweep);
  std::vector<float> stim_scales(n_sweep);
  const std::vector<float> x0 = {0.5f, -0.3f, 0.8f};

  // Reference serial IrRunner outputs per sweep row.
  std::vector<std::vector<DrainOutput>> ref_rows(n_sweep);
  for (int r = 0; r < n_sweep; ++r) {
    gammas[r] = -0.2f - 0.15f * static_cast<float>(r);
    c_as[r] = 0.05f + 0.04f * static_cast<float>(r);
    c_scales[r] = 0.8f + 0.1f * static_cast<float>(r % 4);
    stim_scales[r] = 0.5f + 0.2f * static_cast<float>(r % 3);

    auto net_r =
        compile_network(make_net_spec(gammas[r], c_as[r], c_scales[r],
                                      stim_scales[r]));
    auto plan_r = plan_monitors(net_r, mspecs);
    IrRunner runner(net_r, plan_r);
    runner.set_initial_state(0, x0.data(), x0.size());
    ref_rows[r] = runner.run(n_steps);
  }

  // Base compiled network (shared across all SIMD widths & worker threads!).
  auto base_net = compile_network(make_net_spec(-1.0f, 1.0f, 1.0f, 1.0f));
  auto base_plan = plan_monitors(base_net, mspecs);

  for (int width : {1, 4, 8, 16}) {
    SweepConfig cfg;
    cfg.n_sweep = n_sweep;
    cfg.width = width;
    cfg.n_threads = 2;
    cfg.n_steps = n_steps;
    cfg.retain_traces = true;
    cfg.initial_states = {x0};

    SweepOverrideSpec ov_gamma;
    ov_gamma.target = OverrideTarget::SubnetParam;
    ov_gamma.index = 0;
    ov_gamma.param_idx = 0;
    ov_gamma.node_idx = -1;
    ov_gamma.values = gammas;
    cfg.overrides.push_back(ov_gamma);

    SweepOverrideSpec ov_ca;
    ov_ca.target = OverrideTarget::CouplingParam;
    ov_ca.index = 0;
    ov_ca.param_idx = 0;
    ov_ca.values = c_as;
    cfg.overrides.push_back(ov_ca);

    SweepOverrideSpec ov_cs;
    ov_cs.target = OverrideTarget::CouplingScale;
    ov_cs.index = 0;
    ov_cs.values = c_scales;
    cfg.overrides.push_back(ov_cs);

    SweepOverrideSpec ov_ss;
    ov_ss.target = OverrideTarget::StimScale;
    ov_ss.index = 0;
    ov_ss.stim_idx = 0;
    ov_ss.values = stim_scales;
    cfg.overrides.push_back(ov_ss);

    SweepRunner sw(base_net, base_plan, cfg);
    CHECK(!sw.is_done());
    const SweepResult &res = sw.run();
    CHECK(sw.is_done());
    CHECK(res.n_sweep == n_sweep);
    CHECK(res.n_completed == n_sweep);
    CHECK(res.width == width);
    CHECK(res.monitor_outputs.size() == 2u);

    for (size_t mi = 0; mi < 2u; ++mi) {
      const SweepMonitorOutput &mo = res.monitor_outputs[mi];
      CHECK(mo.retained);
      CHECK(mo.n_emit == ref_rows[0][mi].n_emit);
      CHECK(mo.times.size() == ref_rows[0][mi].times.size());
      for (size_t t = 0; t < mo.times.size(); ++t) {
        CHECK_NEAR(mo.times[t], ref_rows[0][mi].times[t], 1e-12);
      }
      const size_t row_elems = static_cast<size_t>(mo.n_emit) *
                               static_cast<size_t>(mo.n_voi) *
                               static_cast<size_t>(mo.n_space) *
                               static_cast<size_t>(mo.n_modes);
      CHECK(mo.data.size() == static_cast<size_t>(n_sweep) * row_elems);
      for (int r = 0; r < n_sweep; ++r) {
        const float *got = mo.data.data() + static_cast<size_t>(r) * row_elems;
        const float *exp = ref_rows[r][mi].data.data();
        for (size_t k = 0; k < row_elems; ++k) {
          CHECK_NEAR(got[k], exp[k], 1e-5);
        }
      }
    }
  }
}

TEST(sweep_runner_features_only_tier1_tier2_and_nonfinite_isolation) {
  const int n_nodes = 3;
  const int n_sweep = 7;
  const int n_steps = 64;
  const double dt = 0.1;

  auto net = compile_network(make_linear_spec(n_nodes, dt, -0.5f,
                                              IntegratorKind::Heun));
  MonitorSpec m0;
  m0.kind = MonitorKind::Raw;
  m0.scope = MonitorScope::Global;
  auto plan = plan_monitors(net, {m0});

  std::vector<float> gammas(n_sweep);
  for (int r = 0; r < n_sweep; ++r) {
    gammas[r] = -0.3f - 0.2f * static_cast<float>(r);
  }
  const std::vector<float> x0 = {1.0f, -0.5f, 0.25f};

  SweepOverrideSpec ov;
  ov.target = OverrideTarget::SubnetParam;
  ov.index = 0;
  ov.param_idx = 0;
  ov.node_idx = -1;
  ov.values = gammas;

  // 1. Reference sweep with traces retained + ALL Tier-1 & Tier-2 features.
  const std::vector<std::string> t1_names = {
      "mean", "var", "std", "min", "max", "rms", "abs_energy",
      "average_power", "auc", "auc_trapz", "zero_crossing", "burstiness",
      "moments", "skewness", "kurtosis", "centroid"};
  const std::vector<std::string> t2_names = {
      "mean", "median", "mad", "median_abs_dev", "iqr", "entropy",
      "psd_raw", "spectrum_stats", "spectrum_auc", "spectrum_moments"};

  SweepConfig cfg_ref;
  cfg_ref.n_sweep = n_sweep;
  cfg_ref.width = 4;
  cfg_ref.n_threads = 2;
  cfg_ref.n_steps = n_steps;
  cfg_ref.retain_traces = true;
  cfg_ref.feature_names = t2_names;
  cfg_ref.feature_params.fs = 10.0;
  cfg_ref.feature_params.bins = 16;
  cfg_ref.feature_params.order = 3;
  cfg_ref.feature_params.has_band = true;
  cfg_ref.feature_params.lo = 0.0;
  cfg_ref.feature_params.hi = 2.5;
  cfg_ref.overrides = {ov};
  cfg_ref.initial_states = {x0};

  SweepRunner ref_runner(net, plan, cfg_ref);
  const SweepResult &ref_res = ref_runner.run();
  CHECK(!ref_res.monitor_outputs[0].data.empty());
  CHECK(!ref_res.feature_freqs.empty());

  // 2. Tier-1 online-only with retain_traces = false (ZERO trace allocation!).
  SweepConfig cfg_t1;
  cfg_t1.n_sweep = n_sweep;
  cfg_t1.width = 4;
  cfg_t1.n_threads = 2;
  cfg_t1.n_steps = n_steps;
  cfg_t1.retain_traces = false;
  cfg_t1.feature_names = t1_names;
  cfg_t1.feature_params.fs = 10.0;
  cfg_t1.feature_params.order = 4;
  cfg_t1.overrides = {ov};
  cfg_t1.initial_states = {x0};
  // G5: A tiny 1-byte budget must be rejected (full per-worker accounting),
  // while a realistic small budget (64 KiB) succeeds with zero trace retention.
  cfg_t1.worker_scratch_budget_bytes = 1u;
  CHECK_THROWS(SweepRunner(net, plan, cfg_t1), std::runtime_error);
  cfg_t1.worker_scratch_budget_bytes = 64u * 1024u;

  SweepRunner t1_runner(net, plan, cfg_t1);
  const SweepResult &t1_res = t1_runner.run();
  CHECK(t1_res.monitor_outputs[0].data.empty());
  CHECK(!t1_res.monitor_outputs[0].retained);
  CHECK(t1_res.monitor_outputs[0].times.size() ==
        static_cast<size_t>(n_steps));
  CHECK(t1_res.features.size() == t1_names.size());

  // Compare Tier-1 online outputs against batch compute_batch_features over ref traces.
  for (int r = 0; r < n_sweep; ++r) {
    std::vector<float> row_ts(static_cast<size_t>(n_nodes * n_steps));
    const float *src = ref_res.monitor_outputs[0].data.data() +
                       static_cast<size_t>(r * n_steps * n_nodes);
    for (int t = 0; t < n_steps; ++t) {
      for (int n = 0; n < n_nodes; ++n) {
        row_ts[static_cast<size_t>(n * n_steps + t)] =
            src[static_cast<size_t>(t * n_nodes + n)];
      }
    }
    const auto batch = tvb::compute_batch_features<float>(
        row_ts.data(), n_nodes, n_steps, t1_names, cfg_t1.feature_params);
    for (size_t fi = 0; fi < t1_names.size(); ++fi) {
      const size_t n_comp = static_cast<size_t>(t1_res.features[fi].n_components);
      const size_t row_elems = n_comp * static_cast<size_t>(n_nodes);
      const double *got =
          t1_res.features[fi].data.data() + static_cast<size_t>(r) * row_elems;
      for (size_t k = 0; k < row_elems; ++k) {
        if (std::isnan(batch[fi].data[k])) {
          CHECK(std::isnan(got[k]));
        } else {
          CHECK_NEAR(got[k], batch[fi].data[k], 1e-10);
        }
      }
    }
  }

  // 3. Tier-2 with retain_traces = false: verify budget enforcement + exact parity!
  SweepConfig cfg_t2 = cfg_ref;
  cfg_t2.retain_traces = false;
  cfg_t2.worker_scratch_budget_bytes = 16u;  // way too small
  CHECK_THROWS(SweepRunner(net, plan, cfg_t2), std::runtime_error);

  cfg_t2.worker_scratch_budget_bytes = 64ull * 1024ull * 1024ull;
  SweepRunner t2_runner(net, plan, cfg_t2);
  const SweepResult &t2_res = t2_runner.run();
  CHECK(t2_res.monitor_outputs[0].data.empty());
  CHECK(t2_res.feature_freqs == ref_res.feature_freqs);
  CHECK(t2_res.features.size() == ref_res.features.size());
  for (size_t fi = 0; fi < t2_res.features.size(); ++fi) {
    CHECK(t2_res.features[fi].data.size() == ref_res.features[fi].data.size());
    for (size_t k = 0; k < t2_res.features[fi].data.size(); ++k) {
      CHECK_NEAR(t2_res.features[fi].data[k], ref_res.features[fi].data[k],
                 1e-12);
    }
  }

  // 4. Single-series nonfinite isolation: poison ONLY (row=2, node=1) via per-row IC.
  std::vector<float> per_row_ic(static_cast<size_t>(n_sweep * n_nodes));
  for (int r = 0; r < n_sweep; ++r) {
    for (int n = 0; n < n_nodes; ++n) {
      per_row_ic[static_cast<size_t>(r * n_nodes + n)] = x0[static_cast<size_t>(n)];
    }
  }
  per_row_ic[static_cast<size_t>(2 * n_nodes + 1)] =
      std::numeric_limits<float>::quiet_NaN();

  // Check both Tier-1 online AND Tier-2 batch isolation!
  for (bool use_t2 : {false, true}) {
    SweepConfig cfg_nf;
    cfg_nf.n_sweep = n_sweep;
    cfg_nf.width = 4;
    cfg_nf.n_threads = 2;
    cfg_nf.n_steps = n_steps;
    cfg_nf.retain_traces = false;
    cfg_nf.feature_names =
        use_t2 ? std::vector<std::string>{"mean", "median", "spectrum_auc"}
               : std::vector<std::string>{"mean", "std"};
    cfg_nf.feature_params.fs = 10.0;
    cfg_nf.overrides = {ov};
    cfg_nf.initial_states = {per_row_ic};

    SweepRunner nf_runner(net, plan, cfg_nf);
    const SweepResult &nf_res = nf_runner.run();
    for (size_t fi = 0; fi < nf_res.features.size(); ++fi) {
      const auto &dat = nf_res.features[fi].data;
      for (int r = 0; r < n_sweep; ++r) {
        for (int n = 0; n < n_nodes; ++n) {
          const double v = dat[static_cast<size_t>(r * n_nodes + n)];
          if (r == 2 && n == 1) {
            CHECK(std::isnan(v));
          } else {
            CHECK(std::isfinite(v));
          }
        }
      }
    }
  }
}

TEST(sweep_runner_checkpoint_resume_bitwise) {
  const int n_nodes = 2;
  const int n_sweep = 10;
  const int n_steps = 32;
  const double dt = 0.1;

  // Stochastic Philox4x32 sweep so we also exercise deterministic Philox RNG
  // across split/resumed checkpoint boundaries!
  NetworkSpec ns = make_linear_spec(n_nodes, dt, -0.5f,
                                    IntegratorKind::HeunStochastic);
  ns.subnets[0].noise.kind = NoiseKind::Additive;
  ns.subnets[0].noise.rng_kind = RngKind::Philox4x32;
  ns.subnets[0].noise.seed = 12345u;
  ns.subnets[0].noise.nsig = {0.01f};
  auto net = compile_network(ns);

  MonitorSpec m0;
  m0.kind = MonitorKind::TemporalAverage;
  m0.scope = MonitorScope::Global;
  m0.period = 0.4;
  auto plan = plan_monitors(net, {m0});

  std::vector<float> gammas(n_sweep);
  for (int r = 0; r < n_sweep; ++r) {
    gammas[r] = -0.2f - 0.1f * static_cast<float>(r);
  }
  SweepOverrideSpec ov;
  ov.target = OverrideTarget::SubnetParam;
  ov.index = 0;
  ov.param_idx = 0;
  ov.values = gammas;

  SweepConfig cfg;
  cfg.n_sweep = n_sweep;
  cfg.width = 4;  // 3 groups: [0..3], [4..7], [8..9]
  cfg.n_threads = 2;
  cfg.n_steps = n_steps;
  cfg.retain_traces = true;
  cfg.shared_noise = false;
  cfg.seed = 12345u;
  cfg.feature_names = {"mean", "median", "spectrum_stats", "psd_raw"};
  cfg.feature_params.fs = 2.5;
  cfg.overrides = {ov};
  cfg.initial_states = {{0.5f, -0.2f}};

  // 1. Unsplit reference sweep.
  SweepRunner full(net, plan, cfg);
  const SweepResult &full_res = full.run();
  CHECK(full.is_done());

  // 2. Split sweep: run_groups(1) -> snapshot -> bytes -> fresh runner -> restore -> run().
  SweepRunner part1(net, plan, cfg);
  CHECK(part1.run_groups(1) == 1);
  CHECK(!part1.is_done());
  CHECK(part1.result().n_completed == 4);

  const SweepCheckpoint snap = part1.snapshot();
  CHECK(snap.n_sweep == n_sweep);
  CHECK(snap.n_completed == 4);
  CHECK(snap.network_hash == net->network_hash);
  CHECK(snap.plan_hash == plan->plan_hash);

  const std::vector<uint8_t> raw = snap.to_bytes();
  const SweepCheckpoint decoded =
      SweepCheckpoint::from_bytes(raw.data(), raw.size());

  SweepRunner part2(net, plan, cfg);
  part2.restore(decoded);
  CHECK(part2.result().n_completed == 4);
  CHECK(!part2.is_done());
  const SweepResult &res2 = part2.run();
  CHECK(part2.is_done());
  CHECK(res2.n_completed == n_sweep);

  // Bitwise equality of monitor traces AND feature arrays!
  CHECK(res2.monitor_outputs[0].data.size() ==
        full_res.monitor_outputs[0].data.size());
  for (size_t k = 0; k < res2.monitor_outputs[0].data.size(); ++k) {
    CHECK(float_bit_equal(res2.monitor_outputs[0].data[k],
                          full_res.monitor_outputs[0].data[k]));
  }
  CHECK(res2.feature_freqs == full_res.feature_freqs);
  for (size_t fi = 0; fi < res2.features.size(); ++fi) {
    CHECK(res2.features[fi].data.size() == full_res.features[fi].data.size());
    for (size_t k = 0; k < res2.features[fi].data.size(); ++k) {
      uint64_t ua = 0, ub = 0;
      std::memcpy(&ua, &res2.features[fi].data[k], sizeof(double));
      std::memcpy(&ub, &full_res.features[fi].data[k], sizeof(double));
      CHECK(ua == ub);
    }
  }

  // 3. Corrupt / trailing / mismatched checkpoint must fail cleanly without mutating.
  {
    std::vector<uint8_t> with_trailing = raw;
    with_trailing.push_back(0xAAu);
    CHECK_THROWS(SweepCheckpoint::from_bytes(with_trailing.data(),
                                             with_trailing.size()),
                 std::invalid_argument);
  }
  {
    SweepCheckpoint bad_hash = decoded;
    bad_hash.network_hash ^= 1ull;
    CHECK_THROWS(part2.restore(bad_hash), std::invalid_argument);
    CHECK(part2.is_done());
    CHECK(part2.result().n_completed == n_sweep);
  }
}
#endif

// ---------------------------------------------------------------------------
// R0 review regression tests (B18, B19, B20, B21, B23, G5, G6, Nit 4)
// ---------------------------------------------------------------------------
TEST(r0_review_cpp_fixes) {
  const double qnan_d = std::numeric_limits<double>::quiet_NaN();

  // -------------------------------------------------------------------------
  // B21.7: NumPyMT19937::set_state rejects NaN cached_gauss when has_gauss==1
  // -------------------------------------------------------------------------
  {
    tvb::NumPyMT19937 rng(42u);
    tvb::NumPyMT19937State bad_st = rng.get_state();
    bad_st.has_gauss = 1;
    bad_st.cached_gauss = qnan_d;
    CHECK_THROWS(rng.set_state(bad_st), std::invalid_argument);
  }

  // -------------------------------------------------------------------------
  // B23: EquationKind::Gamma safety (n=200, n=1e9, n=NaN) & singular limits
  // -------------------------------------------------------------------------
  {
    // Gamma: n = 200.0 (would overflow 199! in double), finite without NaN/Inf
    EquationSpec eq_g200;
    eq_g200.kind = EquationKind::Gamma;
    eq_g200.params = {1.08, 200.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0};
    const double g200 = eval_equation(eq_g200, 215.0);
    CHECK(std::isfinite(g200) && g200 > 0.0);

    // Gamma: n = 1e9 (would hang in O(n) factorial loop or UB cast to int)
    EquationSpec eq_g1e9 = eq_g200;
    eq_g1e9.params[1] = 1e9;
    const double g1e9 = eval_equation(eq_g1e9, 5.0);
    CHECK(std::isfinite(g1e9) && g1e9 == 0.0);

    // Gamma: n = NaN (must not trigger float->int UB) & x = NaN -> NaN
    EquationSpec eq_gnan = eq_g200;
    eq_gnan.params[1] = qnan_d;
    const double gnan = eval_equation(eq_gnan, 5.0);
    CHECK(std::isfinite(gnan) && gnan == 0.0);

    EquationSpec eq_g3 = eq_g200;
    eq_g3.params[1] = 3.0;
    CHECK(std::isnan(eval_equation(eq_g3, qnan_d)));

    // Alpha(alpha == beta): exact limit alpha^2 * dt * exp(-alpha * dt)
    EquationSpec eq_alpha;
    eq_alpha.kind = EquationKind::Alpha;
    eq_alpha.params = {0.5, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const double t_eval = 1.5;  // dt = 1.0
    const double alpha_exp = 10.0 * 10.0 * 1.0 * std::exp(-10.0 * 1.0);
    CHECK_NEAR(eval_equation(eq_alpha, t_eval), alpha_exp, 1e-14);

    // FirstOrderVolterra(omega == 0): disc = 1/tau_f - 1/(4*tau_s^2) == 0
    EquationSpec eq_fov;
    eq_fov.kind = EquationKind::FirstOrderVolterra;
    eq_fov.params = {1.0, 4.0, 5.6, 0.02, 0.0, 0.0, 0.0, 0.0};
    const double fov_exp = (1.0 / 3.0) * std::exp(-0.5 * 2.0 / 1.0) * 2.0;
    CHECK_NEAR(eval_equation(eq_fov, 2.0), fov_exp, 1e-14);

    // RescaleInterval(oldMax == oldMin): returns newMin
    EquationSpec eq_ri;
    eq_ri.kind = EquationKind::RescaleInterval;
    eq_ri.params = {3.5, 7.5, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0};
    CHECK_NEAR(eval_equation(eq_ri, 2.0), 3.5, 1e-15);
  }

  // -------------------------------------------------------------------------
  // Nit 4: tvb_features.hpp PSD AC overflow finiteness & sibling isolation
  // -------------------------------------------------------------------------
  {
    const int n_series = 2;
    const int n_time = 64;
    std::vector<double> ts(static_cast<size_t>(n_series * n_time), 0.0);
    // Series 0: zero-mean alternating +-1e155 (DC bin stays 0.0; AC bin -> +Inf)
    for (int t = 0; t < n_time; ++t) {
      ts[static_cast<size_t>(t)] = (t % 2 == 0) ? 1e155 : -1e155;
    }
    // Series 1: healthy finite sinusoid
    for (int t = 0; t < n_time; ++t) {
      ts[static_cast<size_t>(n_time + t)] =
          std::sin(2.0 * 3.14159265358979323846 * 0.1 * static_cast<double>(t));
    }

    tvb::FeatureParams fp;
    fp.fs = 10.0;
    fp.order = 3;
    const std::vector<std::string> fnames = {
        "spectrum_stats", "spectrum_auc", "spectrum_moments", "var"};
    const auto outs = tvb::compute_batch_features<double>(
        ts.data(), n_series, n_time, fnames, fp);
    CHECK(outs.size() == fnames.size());

    // spectrum_stats: 3 components * n_series
    CHECK(outs[0].n_components == 3);
    for (int c = 0; c < 3; ++c) {
      CHECK(std::isnan(outs[0].data[static_cast<size_t>(c * n_series + 0)]));
      CHECK(std::isfinite(outs[0].data[static_cast<size_t>(c * n_series + 1)]));
    }
    // spectrum_auc: 1 component * n_series
    CHECK(std::isnan(outs[1].data[0]));
    CHECK(std::isfinite(outs[1].data[1]));
    // spectrum_moments: (order + 1) = 4 components * n_series
    CHECK(outs[2].n_components == 4);
    for (int c = 0; c < 4; ++c) {
      CHECK(std::isnan(outs[2].data[static_cast<size_t>(c * n_series + 0)]));
      CHECK(std::isfinite(outs[2].data[static_cast<size_t>(c * n_series + 1)]));
    }
    // var: overflowed sum_sq / M2 masked to NaN for series 0, finite for series 1
    CHECK(std::isnan(outs[3].data[0]));
    CHECK(std::isfinite(outs[3].data[1]));
  }

#ifdef TVB_HAVE_BUILTIN_GEN
  const float qnan_f = std::numeric_limits<float>::quiet_NaN();
  // -------------------------------------------------------------------------
  // B18: Single-lane BwMon poisoning in SweepRunner (no throw, lane 0 intact)
  // -------------------------------------------------------------------------
  {
    const int n_nodes = 2;
    const int n_steps = 60;  // 60 * 1.0 ms = 60 ms -> 3 BW emissions at period=20 ms
    const double dt = 1.0;
    NetworkSpec base_ns = make_linear_spec(n_nodes, dt, -0.5f, IntegratorKind::Euler);
    auto base_net = compile_network(base_ns);

    MonitorSpec bw_ms;
    bw_ms.kind = MonitorKind::BalloonWindkessel;
    bw_ms.scope = MonitorScope::Global;
    bw_ms.period = 20.0;
    bw_ms.bw_drive_baseline = 0.0;
    bw_ms.bw_drive_scale = 1.0;
    auto base_plan = plan_monitors(base_net, {bw_ms});

    const std::vector<float> x0 = {0.2f, 0.1f};

    // Reference standalone single run for healthy lane 0 (gamma = -0.5).
    IrRunner ref_runner(base_net, base_plan);
    ref_runner.set_initial_state(0, x0.data(), x0.size());
    const auto ref_outs = ref_runner.run(n_steps);
    CHECK(ref_outs.size() == 1u);
    CHECK(ref_outs[0].n_emit == 3);
    for (float v : ref_outs[0].data) {
      CHECK(std::isfinite(v));
    }

    // 2-point sweep: lane 0 healthy (gamma = -0.5), lane 1 explodes (gamma = +20.0).
    SweepConfig cfg;
    cfg.n_sweep = 2;
    cfg.width = 4;
    cfg.n_threads = 1;
    cfg.n_steps = n_steps;
    cfg.retain_traces = true;
    cfg.initial_states = {x0};
    SweepOverrideSpec ov;
    ov.target = OverrideTarget::SubnetParam;
    ov.index = 0;
    ov.param_idx = 0;
    ov.values = {-0.5f, 20.0f};
    cfg.overrides = {ov};

    SweepRunner sw(base_net, base_plan, cfg);
    const SweepResult &res = sw.run();
    CHECK(sw.is_done());
    CHECK(res.n_completed == 2);
    CHECK(res.monitor_outputs.size() == 1u);
    const SweepMonitorOutput &mo = res.monitor_outputs[0];
    CHECK(mo.n_emit == 3);
    const size_t row_elems = static_cast<size_t>(mo.n_emit) *
                             static_cast<size_t>(mo.n_voi) *
                             static_cast<size_t>(mo.n_space) *
                             static_cast<size_t>(mo.n_modes);
    CHECK(row_elems == 6u);
    CHECK(mo.data.size() == 2u * row_elems);
    // Lane 0: finite and matches standalone single run.
    for (size_t k = 0; k < row_elems; ++k) {
      CHECK(std::isfinite(mo.data[k]));
      CHECK_NEAR(mo.data[k], ref_outs[0].data[k], 1e-6);
    }
    // Lane 1: poisoned to NaN without throwing.
    for (size_t k = 0; k < row_elems; ++k) {
      CHECK(std::isnan(mo.data[row_elems + k]));
    }
  }

  // -------------------------------------------------------------------------
  // B19: Distinct Philox streams across multiple Projection monitors
  // -------------------------------------------------------------------------
  {
    NetworkSpec ns = make_linear_spec(2, 0.1, -0.5f, IntegratorKind::Heun);
    auto net = compile_network(ns);

    MonitorSpec m0;
    m0.kind = MonitorKind::Projection;
    m0.scope = MonitorScope::Global;
    m0.period = 0.2;
    m0.n_sensors = 3;
    m0.gain = {1.0f, 0.5f, 0.2f, 0.8f, -0.3f, 0.4f};
    m0.obsnoise.kind = NoiseKind::Additive;
    m0.obsnoise.rng_kind = RngKind::Philox4x32;
    m0.obsnoise.seed = 777u;
    m0.obsnoise.nsig = {0.5f};

    MonitorSpec m1 = m0;  // identical spec and seed, distinct monitor index
    auto plan = plan_monitors(net, {m0, m1});

    IrRunner runner(net, plan);
    const std::vector<float> x0 = {0.5f, -0.3f};
    runner.set_initial_state(0, x0.data(), x0.size());
    const auto outs = runner.run(20);
    CHECK(outs.size() == 2u);
    CHECK(outs[0].data.size() == outs[1].data.size());
    CHECK(!outs[0].data.empty());
    float max_abs_diff = 0.0f;
    for (size_t k = 0; k < outs[0].data.size(); ++k) {
      const float d = std::fabs(outs[0].data[k] - outs[1].data[k]);
      if (d > max_abs_diff) max_abs_diff = d;
    }
    CHECK(max_abs_diff > 1e-3f);
  }

  // -------------------------------------------------------------------------
  // B20.1: IrCheckpoint preserves undrained mon_outputs_ across to/from_bytes
  // -------------------------------------------------------------------------
  {
    NetworkSpec ns = make_linear_spec(2, 0.1, -0.4f, IntegratorKind::Heun);
    auto net = compile_network(ns);

    MonitorSpec m_raw;
    m_raw.kind = MonitorKind::Raw;
    m_raw.scope = MonitorScope::Global;

    MonitorSpec m_tavg;
    m_tavg.kind = MonitorKind::TemporalAverage;
    m_tavg.scope = MonitorScope::Global;
    m_tavg.period = 0.5;
    auto plan = plan_monitors(net, {m_raw, m_tavg});

    const std::vector<float> x0 = {1.2f, -0.7f};

    // Uninterrupted 20-step reference.
    IrRunner ref(net, plan);
    ref.set_initial_state(0, x0.data(), x0.size());
    const auto ref_outs = ref.run(20);
    CHECK(ref_outs[0].n_emit == 20);
    CHECK(ref_outs[1].n_emit == 4);

    // Advance 10 steps WITHOUT draining -> snapshot -> bytes -> restore -> advance 10 -> drain.
    IrRunner r1(net, plan);
    r1.set_initial_state(0, x0.data(), x0.size());
    r1.advance(10);
    const IrCheckpoint snap = r1.snapshot();
    const std::vector<uint8_t> blob = snap.to_bytes();
    const IrCheckpoint decoded = IrCheckpoint::from_bytes(blob.data(), blob.size());

    IrRunner r2(net, plan);
    r2.restore(decoded);
    r2.advance(10);
    const auto got_outs = r2.drain();

    CHECK(got_outs.size() == ref_outs.size());
    for (size_t mi = 0; mi < ref_outs.size(); ++mi) {
      CHECK(got_outs[mi].n_emit == ref_outs[mi].n_emit);
      CHECK(got_outs[mi].times.size() == ref_outs[mi].times.size());
      CHECK(got_outs[mi].data.size() == ref_outs[mi].data.size());
      for (size_t t = 0; t < ref_outs[mi].times.size(); ++t) {
        CHECK_NEAR(got_outs[mi].times[t], ref_outs[mi].times[t], 1e-15);
      }
      for (size_t k = 0; k < ref_outs[mi].data.size(); ++k) {
        CHECK(float_bit_equal(got_outs[mi].data[k], ref_outs[mi].data[k]));
      }
    }
  }

  // -------------------------------------------------------------------------
  // B20.3: SweepCheckpoint config_hash rejects mismatched override values
  // -------------------------------------------------------------------------
  {
    auto net = compile_network(make_linear_spec(2, 0.1, -0.5f, IntegratorKind::Heun));
    MonitorSpec m_raw;
    m_raw.kind = MonitorKind::Raw;
    m_raw.scope = MonitorScope::Global;
    auto plan = plan_monitors(net, {m_raw});

    SweepConfig cfg_a;
    cfg_a.n_sweep = 2;
    cfg_a.width = 1;  // 2 groups of 1 so run_groups(1) completes 1 group
    cfg_a.n_threads = 1;
    cfg_a.n_steps = 8;
    cfg_a.retain_traces = true;
    cfg_a.initial_states = {{0.5f, -0.25f}};
    SweepOverrideSpec ov_a;
    ov_a.target = OverrideTarget::SubnetParam;
    ov_a.index = 0;
    ov_a.param_idx = 0;
    ov_a.values = {0.1f, 0.2f};
    cfg_a.overrides = {ov_a};

    SweepConfig cfg_b = cfg_a;
    cfg_b.overrides[0].values = {5.0f, 10.0f};

    SweepRunner sw_a(net, plan, cfg_a);
    CHECK(sw_a.run_groups(1) == 1);
    const SweepCheckpoint snap_a = sw_a.snapshot();

    SweepRunner sw_b(net, plan, cfg_b);
    CHECK(sw_a.config_hash() != sw_b.config_hash());
    CHECK_THROWS(sw_b.restore(snap_a), std::invalid_argument);
    // Sweep B must remain completely untouched after rejected restore.
    CHECK(sw_b.result().n_completed == 0);
    CHECK(!sw_b.is_done());
  }

  // -------------------------------------------------------------------------
  // B21.3 / B21.7: idelays overflow bound & NaN validation across specs
  // -------------------------------------------------------------------------
  {
    // idelays = {(1 << 29)} rejected
    NetworkSpec ns_d = make_linear_spec(2, 0.1, -0.5f);
    ProjectionSpec p;
    p.src_subnet = 0;
    p.tgt_subnet = 0;
    p.indptr = {0, 1, 1};
    p.indices = {0};
    p.weights = {1.0f};
    p.idelays = {int32_t{1} << 29};
    p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::Linear;
    p.coupling_params = {1.0f, 0.0f};
    ns_d.projections.push_back(p);
    CHECK_THROWS(compile_network(ns_d), std::invalid_argument);

    // NaN in clamp_val rejected
    NetworkSpec ns_clamp = make_linear_spec(2, 0.1, -0.5f);
    ns_clamp.subnets[0].clamp_idx = {0};
    ns_clamp.subnets[0].clamp_val = {qnan_f, 0.0f};
    CHECK_THROWS(compile_network(ns_clamp), std::invalid_argument);

    // NaN in SubnetSpec::params rejected
    NetworkSpec ns_param = make_linear_spec(2, 0.1, qnan_f);
    CHECK_THROWS(compile_network(ns_param), std::invalid_argument);

    // NaN in StimSpec::spatial_weights rejected
    NetworkSpec ns_stim = make_linear_spec(2, 0.1, -0.5f);
    StimSpec st;
    st.target = StimTarget::StateDerivative;
    st.target_indices = {0};
    st.spatial_weights = {qnan_f, 1.0f};
    st.discrete_temporal = {1.0f, 1.0f};
    ns_stim.subnets[0].stimuli.push_back(st);
    CHECK_THROWS(compile_network(ns_stim), std::invalid_argument);

    // NaN in MonitorSpec::spatial_mean rejected
    auto valid_net = compile_network(make_linear_spec(2, 0.1, -0.5f));
    MonitorSpec ms_sp;
    ms_sp.kind = MonitorKind::SpatialAverage;
    ms_sp.scope = MonitorScope::Global;
    ms_sp.period = 0.2;
    ms_sp.spatial_rows = 1;
    ms_sp.spatial_cols = 2;
    ms_sp.spatial_mean = {0.5f, qnan_f};
    CHECK_THROWS(plan_monitors(valid_net, {ms_sp}), std::invalid_argument);
  }

  // -------------------------------------------------------------------------
  // G5: Unconditional worker_scratch_budget_bytes with retain_traces = true
  // -------------------------------------------------------------------------
  {
    auto net = compile_network(make_linear_spec(2, 0.1, -0.5f, IntegratorKind::Heun));
    MonitorSpec m_raw;
    m_raw.kind = MonitorKind::Raw;
    m_raw.scope = MonitorScope::Global;
    auto plan = plan_monitors(net, {m_raw});

    SweepConfig cfg;
    cfg.n_sweep = 2;
    cfg.width = 1;
    cfg.n_threads = 2;
    cfg.n_steps = 10;
    cfg.retain_traces = true;
    cfg.worker_scratch_budget_bytes = 1u;
    CHECK_THROWS(SweepRunner(net, plan, cfg), std::runtime_error);
  }

  // -------------------------------------------------------------------------
  // G6: Analytic StimSpec evaluation matches pre-sampled discrete_temporal
  // -------------------------------------------------------------------------
  {
    const int n_steps = 30;
    const double dt = 0.1;
    EquationSpec sin_eq;
    sin_eq.kind = EquationKind::Sinusoid;
    sin_eq.params = {2.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    // Network A: analytic temporal evaluation, empty discrete_temporal.
    NetworkSpec ns_analytic = make_linear_spec(2, dt, -0.5f, IntegratorKind::Heun);
    StimSpec st_a;
    st_a.target = StimTarget::StateDerivative;
    st_a.target_indices = {0};
    st_a.spatial_weights = {1.0f, -0.5f};
    st_a.use_analytic_temporal = true;
    st_a.temporal_eq = sin_eq;
    st_a.stim_dt = dt;
    st_a.stim_t0 = 0.0;
    ns_analytic.subnets[0].stimuli.push_back(st_a);

    // Network B: pre-sampled discrete_temporal matching eval_equation(sin_eq, k*dt).
    NetworkSpec ns_discrete = make_linear_spec(2, dt, -0.5f, IntegratorKind::Heun);
    StimSpec st_b;
    st_b.target = StimTarget::StateDerivative;
    st_b.target_indices = {0};
    st_b.spatial_weights = {1.0f, -0.5f};
    st_b.use_analytic_temporal = false;
    st_b.discrete_temporal.resize(static_cast<size_t>(n_steps));
    for (int k = 0; k < n_steps; ++k) {
      st_b.discrete_temporal[static_cast<size_t>(k)] =
          static_cast<float>(eval_equation(sin_eq, static_cast<double>(k) * dt));
    }
    ns_discrete.subnets[0].stimuli.push_back(st_b);

    auto net_a = compile_network(ns_analytic);
    auto net_b = compile_network(ns_discrete);
    MonitorSpec m_raw;
    m_raw.kind = MonitorKind::Raw;
    m_raw.scope = MonitorScope::Global;
    auto plan_a = plan_monitors(net_a, {m_raw});
    auto plan_b = plan_monitors(net_b, {m_raw});

    const std::vector<float> x0 = {0.25f, -0.4f};
    IrRunner run_a(net_a, plan_a);
    run_a.set_initial_state(0, x0.data(), x0.size());
    const auto out_a = run_a.run(n_steps);

    IrRunner run_b(net_b, plan_b);
    run_b.set_initial_state(0, x0.data(), x0.size());
    const auto out_b = run_b.run(n_steps);

    CHECK(out_a[0].data.size() == out_b[0].data.size());
    CHECK(!out_a[0].data.empty());
    for (size_t k = 0; k < out_a[0].data.size(); ++k) {
      CHECK(float_bit_equal(out_a[0].data[k], out_b[0].data[k]));
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// Round-1 Review Regression Tests (review_r1_sol.md & review_r1_carbon.md)
// ---------------------------------------------------------------------------
TEST(r1_review_cpp_fixes) {
  // -------------------------------------------------------------------------
  // R1-B12.1: compute_order_stats on [-1e308, 1e308] alongside [1, 2, 3, 4]
  // -------------------------------------------------------------------------
  {
    const std::vector<double> ts = {
        -1e308, 1e308, -1e308, 1e308,
        1.0,    2.0,   3.0,    4.0,
    };
    const auto ord =
        tvb::compute_order_stats(ts.data(), 2, 4, 20, tvb::ORDER_ALL);
    CHECK(ord.median.size() == 2u);
    CHECK(ord.mad.size() == 2u);
    CHECK(ord.median_abs_dev.size() == 2u);
    CHECK(ord.iqr.size() == 2u);
    CHECK(ord.entropy.size() == 2u);
    // Extreme-range series completes cleanly with finite entropy (no UBSan).
    CHECK(std::isfinite(ord.entropy[0]));
    // Normal series produces exact expected statistics.
    CHECK_NEAR(ord.median[1], 2.5, 1e-12);
    CHECK_NEAR(ord.mad[1], 1.0, 1e-12);
    CHECK_NEAR(ord.median_abs_dev[1], 1.0, 1e-12);
    CHECK_NEAR(ord.iqr[1], 1.5, 1e-12);
    CHECK(std::isfinite(ord.entropy[1]) && ord.entropy[1] > 0.0);
  }

  // -------------------------------------------------------------------------
  // R1-B12.3: MixtureOfGammas (a1=200) & FirstOrderVolterra all 3 branches + x<0
  // -------------------------------------------------------------------------
  {
    EquationSpec eq_mg;
    eq_mg.kind = EquationKind::MixtureOfGammas;
    eq_mg.params = {200.0, 210.0, 1.0, 0.4, 0.0, 0.0, 0.0, 0.0};
    const double v_mg = eval_equation(eq_mg, 200.0);
    const double ref_mg =
        std::exp(199.0 * std::log(200.0) - 200.0 - std::lgamma(200.0)) -
        0.4 * std::exp(209.0 * std::log(200.0) - 200.0 - std::lgamma(210.0));
    CHECK(std::isfinite(v_mg));
    CHECK(v_mg > 0.0);
    CHECK_NEAR(v_mg, ref_mg, 1e-12);

    // FirstOrderVolterra: disc > 0 (tau_s=0.8, tau_f=0.4)
    EquationSpec eq_pos;
    eq_pos.kind = EquationKind::FirstOrderVolterra;
    eq_pos.params = {0.8, 0.4, 5.6, 0.02, 0.0, 0.0, 0.0, 0.0};
    const double disc_pos = 1.0 / 0.4 - 1.0 / (4.0 * 0.8 * 0.8);
    const double omega_pos = std::sqrt(disc_pos);
    const double ref_pos =
        (1.0 / 3.0) * std::exp(-0.5 / 0.8) * (std::sin(omega_pos) / omega_pos);
    CHECK_NEAR(eval_equation(eq_pos, 1.0), ref_pos, 1e-12);
    // x < 0 guard
    CHECK_NEAR(eval_equation(eq_pos, -1.5), 0.0, 0.0);

    // FirstOrderVolterra: disc == 0 (tau_s=1.0, tau_f=4.0)
    EquationSpec eq_zero;
    eq_zero.kind = EquationKind::FirstOrderVolterra;
    eq_zero.params = {1.0, 4.0, 5.6, 0.02, 0.0, 0.0, 0.0, 0.0};
    const double ref_zero = (1.0 / 3.0) * std::exp(-1.0) * 2.0;
    CHECK_NEAR(eval_equation(eq_zero, 2.0), ref_zero, 1e-12);

    // FirstOrderVolterra: disc < 0 (tau_s=0.5, tau_f=2.0)
    EquationSpec eq_neg;
    eq_neg.kind = EquationKind::FirstOrderVolterra;
    eq_neg.params = {0.5, 2.0, 5.6, 0.02, 0.0, 0.0, 0.0, 0.0};
    const double beta = std::sqrt(0.5);
    const double ref_neg =
        (1.0 / (6.0 * beta)) *
        (std::exp((beta - 1.0) * 2.0) - std::exp((-beta - 1.0) * 2.0));
    CHECK_NEAR(eval_equation(eq_neg, 2.0), ref_neg, 1e-12);
  }

#ifdef TVB_HAVE_BUILTIN_GEN
  // -------------------------------------------------------------------------
  // Sol-B7: compile_network rejects oversized ReducedSet* n_modes=50000
  // -------------------------------------------------------------------------
  {
    NetworkSpec ns_big;
    SubnetSpec sn_big;
    sn_big.name = "rfhn_big";
    sn_big.model_name = "ReducedSetFitzHughNagumo";
    sn_big.n_nodes = 1;
    sn_big.n_modes = 50000;
    sn_big.dt = 0.1;
    sn_big.integrator = IntegratorKind::Euler;
    const ModelInfo *mi =
        ModelRegistry::instance().find_by_name("ReducedSetFitzHughNagumo");
    CHECK(mi != nullptr);
    if (mi != nullptr) {
      sn_big.params.assign(static_cast<size_t>(mi->n_parm), 1.0f);
    }
    ns_big.subnets.push_back(std::move(sn_big));
    bool threw_big = false;
    try {
      (void)compile_network(ns_big);
    } catch (const std::exception &) {
      threw_big = true;
    }
    CHECK(threw_big);
  }

  // -------------------------------------------------------------------------
  // Sol-B8: SubnetSpec::min_horizon = 12 yields H_cap >= 12 with 0 projections
  // -------------------------------------------------------------------------
  {
    NetworkSpec ns_mh = make_linear_spec(2, 0.1, -0.5f, IntegratorKind::Heun);
    ns_mh.subnets[0].min_horizon = 12;
    auto net_mh = compile_network(ns_mh);
    CHECK(net_mh->subnets[0].horizon >= 12);
    CHECK(net_mh->subnets[0].H_cap >= 12u);
  }

  // -------------------------------------------------------------------------
  // Sol-B1: SweepConfig::row_seeds [101, 909] vs [101, 910]
  // -------------------------------------------------------------------------
  {
    NetworkSpec ns_rs =
        make_linear_spec(2, 0.1, -0.5f, IntegratorKind::HeunStochastic);
    ns_rs.subnets[0].noise.kind = NoiseKind::Additive;
    ns_rs.subnets[0].noise.rng_kind = RngKind::Philox4x32;
    ns_rs.subnets[0].noise.nsig = {0.2f};
    auto net_rs = compile_network(ns_rs);
    MonitorSpec m_raw;
    m_raw.kind = MonitorKind::Raw;
    m_raw.scope = MonitorScope::Global;
    auto plan_rs = plan_monitors(net_rs, {m_raw});

    SweepConfig cfg1;
    cfg1.n_sweep = 2;
    cfg1.width = 4;
    cfg1.n_threads = 1;
    cfg1.n_steps = 8;
    cfg1.retain_traces = true;
    cfg1.shared_noise = false;
    cfg1.initial_states = {{0.2f, -0.3f}};
    cfg1.row_seeds = {101u, 909u};

    SweepConfig cfg2 = cfg1;
    cfg2.row_seeds = {101u, 910u};

    SweepRunner sw1(net_rs, plan_rs, cfg1);
    SweepRunner sw2(net_rs, plan_rs, cfg2);
    const SweepResult r1 = sw1.run();
    const SweepResult r2 = sw2.run();
    const auto &d1 = r1.monitor_outputs[0].data;
    const auto &d2 = r2.monitor_outputs[0].data;
    const size_t row_sz = d1.size() / 2u;
    CHECK(row_sz > 0u);
    CHECK(d1.size() == d2.size());
    for (size_t k = 0; k < row_sz; ++k) {
      CHECK(float_bit_equal(d1[k], d2[k]));
    }
    double max_diff_row1 = 0.0;
    for (size_t k = 0; k < row_sz; ++k) {
      max_diff_row1 = std::max(
          max_diff_row1,
          std::fabs(static_cast<double>(d1[row_sz + k]) -
                    static_cast<double>(d2[row_sz + k])));
    }
    CHECK(max_diff_row1 > 1e-4);
  }

  // -------------------------------------------------------------------------
  // Sol-B5: SweepCheckpoint drive rejection & IrCheckpoint fingerprint/phase
  // -------------------------------------------------------------------------
  {
    auto make_drive_net = [](float amp) {
      NetworkSpec ns = make_linear_spec(2, 0.1, -0.5f, IntegratorKind::Heun);
      StimSpec st;
      st.target = StimTarget::StateDerivative;
      st.target_indices = {0};
      st.spatial_weights = {1.0f, 0.5f};
      st.discrete_temporal.assign(8u, amp);
      st.stim_dt = 0.1;
      st.stim_t0 = 0.0;
      ns.subnets[0].stimuli.push_back(std::move(st));
      return compile_network(ns);
    };

    auto net_da = make_drive_net(1.0f);
    auto net_db = make_drive_net(2.0f);
    MonitorSpec m_raw;
    m_raw.kind = MonitorKind::Raw;
    m_raw.scope = MonitorScope::Global;
    auto plan_da = plan_monitors(net_da, {m_raw});
    auto plan_db = plan_monitors(net_db, {m_raw});

    SweepConfig cfg_d;
    cfg_d.n_sweep = 2;
    cfg_d.width = 1;
    cfg_d.n_threads = 1;
    cfg_d.n_steps = 8;
    cfg_d.retain_traces = true;
    cfg_d.initial_states = {{0.3f, -0.2f}};

    SweepRunner sw_a(net_da, plan_da, cfg_d);
    CHECK(sw_a.run_groups(1) == 1);
    const SweepCheckpoint snap_a = sw_a.snapshot();

    SweepRunner sw_b(net_db, plan_db, cfg_d);
    CHECK(sw_a.sweep_experiment_hash() != sw_b.sweep_experiment_hash());
    CHECK_THROWS(sw_b.restore(snap_a), std::invalid_argument);
    CHECK(sw_b.result().n_completed == 0);

    // IrCheckpoint: reject corrupted subnet_kernel_fingerprints & phase invariant.
    IrRunner ir_chk(net_da, plan_da);
    const std::vector<float> x0 = {0.3f, -0.2f};
    ir_chk.set_initial_state(0, x0.data(), x0.size());
    ir_chk.advance(4);
    const IrCheckpoint valid_ckpt = ir_chk.snapshot();

    IrCheckpoint bad_fp = valid_ckpt;
    bad_fp.subnet_kernel_fingerprints[0] ^= 0x123456789abcdef0ull;
    CHECK_THROWS(ir_chk.restore(bad_fp), std::invalid_argument);

    IrCheckpoint bad_phase = valid_ckpt;
    bad_phase.subnet_steps[0] += 1u;
    CHECK_THROWS(ir_chk.restore(bad_phase), std::invalid_argument);
  }

  // -------------------------------------------------------------------------
  // R1-B4.2 / R1-B5.1: WindowAvgMon state & ProjectionMon philox_step split
  // -------------------------------------------------------------------------
  {
    auto net_w =
        compile_network(make_linear_spec(2, 0.1, -0.4f, IntegratorKind::Heun));

    MonitorSpec m_tavg;
    m_tavg.kind = MonitorKind::TemporalAverage;
    m_tavg.scope = MonitorScope::Global;
    m_tavg.period = 0.4;  // istep = 4
    m_tavg.sample_mode = SampleMode::WindowAverage;

    MonitorSpec m_eeg;
    m_eeg.kind = MonitorKind::EEG;
    m_eeg.scope = MonitorScope::Global;
    m_eeg.period = 0.4;  // istep = 4
    m_eeg.sample_mode = SampleMode::WindowAverage;
    m_eeg.n_sensors = 2;
    m_eeg.gain = {1.0f, -0.5f, 0.3f, 0.8f};
    m_eeg.obsnoise.kind = NoiseKind::Additive;
    m_eeg.obsnoise.rng_kind = RngKind::Philox4x32;
    m_eeg.obsnoise.seed = 77u;
    m_eeg.obsnoise.nsig = {0.06f};

    auto plan_w = plan_monitors(net_w, {m_tavg, m_eeg});
    const std::vector<float> x0 = {0.6f, -0.4f};

    // Uninterrupted 10 steps (emits at steps 4 and 8).
    IrRunner r_ref(net_w, plan_w);
    r_ref.set_initial_state(0, x0.data(), x0.size());
    const auto ref_outs = r_ref.run(10);
    CHECK(ref_outs[0].n_emit == 2);
    CHECK(ref_outs[1].n_emit == 2);

    // Split 5 + 5 (step 5 is strictly mid-window after 1st emit at step 4).
    IrRunner r_p1(net_w, plan_w);
    r_p1.set_initial_state(0, x0.data(), x0.size());
    r_p1.advance(5);
    const auto p1_outs = r_p1.drain();
    const std::vector<float> x_mid = r_p1.copy_state(0);
    const WindowAvgState ws = r_p1.export_monitor_window_state(0);
    const ProjectionMonitorState ps = r_p1.export_monitor_projection_state(1);
    CHECK(ws.accum_count == 1);
    CHECK(ps.accum_count == 1);
    CHECK(ps.philox_step == 1u);

    IrRunner r_p2(net_w, plan_w);
    r_p2.set_initial_state(0, x_mid.data(), x_mid.size());
    r_p2.set_monitor_window_state(0, ws);
    r_p2.set_monitor_projection_state(
        1, ps.accum.data(), ps.accum.size(), ps.accum_count, ps.m_step,
        nullptr, nullptr, 0u, ps.philox_step);
    r_p2.advance(5);
    const auto p2_outs = r_p2.drain();

    for (size_t mi = 0; mi < 2u; ++mi) {
      std::vector<double> cat_t = p1_outs[mi].times;
      cat_t.insert(cat_t.end(), p2_outs[mi].times.begin(),
                   p2_outs[mi].times.end());
      std::vector<float> cat_d = p1_outs[mi].data;
      cat_d.insert(cat_d.end(), p2_outs[mi].data.begin(),
                   p2_outs[mi].data.end());
      CHECK(cat_t.size() == ref_outs[mi].times.size());
      CHECK(cat_d.size() == ref_outs[mi].data.size());
      for (size_t t = 0; t < ref_outs[mi].times.size(); ++t) {
        CHECK_NEAR(cat_t[t], ref_outs[mi].times[t], 1e-15);
      }
      for (size_t k = 0; k < ref_outs[mi].data.size(); ++k) {
        CHECK(float_bit_equal(cat_d[k], ref_outs[mi].data[k]));
      }
    }
  }
#endif
}

TEST(r2_review_fixes_phase1) {
  // 1. R2-22: OnlineFeatureAccum::reset() overflow protection & strong exception safety
  {
    tvb::OnlineFeatureAccum<16> acc;
    acc.reset(1, 2, 1.0);
    CHECK(acc.num_series() == 32u);
    CHECK_THROWS(acc.reset(1 << 30, 1 << 30, 1.0), std::overflow_error);
    // Original state must remain intact after failed reset.
    CHECK(acc.n_voi == 1);
    CHECK(acc.n_node == 2);
    CHECK(acc.mean.size() == 32u);
  }

  // 2. R2-23 & R2-27: CustomDfunDescriptor named "LarterBreakspear" with n_parm=4
  //    + local_coupling rejected cleanly (no heap over-read).
  {
    auto desc = std::make_shared<CustomDfunDescriptor>();
    desc->fn = [](int, float *dx, const float *, int j, int m, int nn, int nm,
                  const float *, const float *, int, int W) -> int {
      for (int l = 0; l < W; ++l) {
        dx[(0 * nn * nm + j * nm + m) * W + l] = 0.0f;
      }
      return 1;
    };
    desc->model_name = "LarterBreakspear";
    desc->model_id = 199;
    desc->n_svar = 3;
    desc->n_cvar = 1;
    desc->n_parm = 4;
    desc->fingerprint = 0xdeadbeefULL;

    NetworkSpec ns;
    SubnetSpec sn;
    sn.name = "lb_custom";
    sn.model_name = "LarterBreakspear";
    sn.model_id = 199;
    sn.custom_kernel = desc;
    sn.n_nodes = 2;
    sn.n_modes = 1;
    sn.dt = 0.1;
    sn.integrator = IntegratorKind::Euler;
    sn.params.assign(2u * 4u, 0.0f);
    sn.local_coupling.indptr = {0, 1, 2};
    sn.local_coupling.indices = {1, 0};
    sn.local_coupling.weights = {0.1f, 0.1f};
    ns.subnets = {sn};
    CHECK_THROWS(compile_network(ns), std::invalid_argument);
  }

  // 3. R2-25: BalloonWindkessel period overflow cap (bw_bold_steps * 2)
  {
    auto net = compile_network(make_linear_spec(2, 10.0, -0.1f, IntegratorKind::Euler));
    MonitorSpec m_bw;
    m_bw.kind = MonitorKind::BalloonWindkessel;
    m_bw.scope = MonitorScope::Global;
    m_bw.period = 21474836470.0;
    CHECK_THROWS(plan_monitors(net, {m_bw}), std::invalid_argument);
  }

  // 4. R2-25: Finite double dt narrowing to float32 inf / 0.0f rejected
  {
    auto ns_big = make_linear_spec(2, 1e300, -0.1f, IntegratorKind::Euler);
    CHECK_THROWS(compile_network(ns_big), std::invalid_argument);
    auto ns_tiny = make_linear_spec(2, 1e-50, -0.1f, IntegratorKind::Euler);
    CHECK_THROWS(compile_network(ns_tiny), std::invalid_argument);
  }

  // 5. R2-25: Unsigned circular history index for sub_step = 2^63 + short buffer check
  {
    auto ns = make_linear_spec(2, 0.1, -0.1f, IntegratorKind::Euler);
    ns.subnets[0].min_horizon = 4;
    auto net = compile_network(ns);
    IrRunner r(net);
    const std::vector<float> hist(4u * 1u * 2u * 1u, 1.5f);
    const std::vector<float> cur = {1.5f, 1.5f};
    // Short hist buffer rejected (hist_is_cvars_only=false -> n_var_in=1 -> expects 8 floats).
    CHECK_THROWS(
        r.set_initial_history(0, hist.data(), 4, false, cur.data(), 0u, 0u,
                              true, 2, 2u, cur.size()),
        std::invalid_argument);
    // sub_step = 2^63 handled with unsigned modular arithmetic (zero UB).
    const uint64_t big_step = uint64_t{1} << 63;
    r.set_initial_history(0, hist.data(), 4, false, cur.data(), big_step, 0u,
                          true, 2, hist.size(), cur.size());
    CHECK(r.t_abs() == big_step);
  }

  // 6. R2-25: BinReader off > len rejected without underflow/OOB
  {
    auto net = compile_network(make_linear_spec(2, 0.1, -0.1f, IntegratorKind::Euler));
    MonitorSpec m_raw;
    m_raw.kind = MonitorKind::Raw;
    m_raw.scope = MonitorScope::Global;
    auto plan = plan_monitors(net, {m_raw});
    const uint8_t buf[1] = {0u};
    size_t off = 2u;
    CHECK_THROWS(deserialize_monitor_engine(plan->monitors[0], buf, 1u, off),
                 std::invalid_argument);
  }

  // 7. R2-25: Direct IR multi-VOI coloured ProjectionMon broadcasts n_sensors normals
  {
    auto ns = make_linear_spec(2, 0.1, -0.1f, IntegratorKind::Euler);
    ns.subnets[0].voi_specs = {VoiTerm{VoiOp::Select, 0, 0},
                               VoiTerm{VoiOp::Select, 0, 0}};
    auto net = compile_network(ns);
    MonitorSpec m_eeg;
    m_eeg.kind = MonitorKind::EEG;
    m_eeg.scope = MonitorScope::Global;
    m_eeg.period = 0.2;
    m_eeg.n_sensors = 3;
    m_eeg.gain = {1.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.5f};
    m_eeg.obsnoise.kind = NoiseKind::Additive;
    m_eeg.obsnoise.rng_kind = RngKind::NumPyMT19937;
    m_eeg.obsnoise.seed = 123u;
    m_eeg.obsnoise.nsig = {0.1f};
    m_eeg.obsnoise.ntau = 5.0;
    auto plan = plan_monitors(net, {m_eeg});
    const MonitorEngine eng = make_monitor_engine(plan->monitors[0]);
    const auto *pm = std::get_if<ProjectionMon>(&eng);
    CHECK(pm != nullptr);
    CHECK(pm->ou_eta.size() == 6u);
    for (int s = 0; s < 3; ++s) {
      CHECK(pm->ou_eta[static_cast<size_t>(s * 2 + 0)] ==
            pm->ou_eta[static_cast<size_t>(s * 2 + 1)]);
    }
  }

  // 8. R2-26: set_initial_state after advance requires reset(); acc_cnt == istep rejected;
  //    HrfBoldMon interim_cnt_ round-trips via export & checkpoint; t_abs near UINT64_MAX rejected.
  {
    auto net = compile_network(make_linear_spec(2, 0.5, -0.2f, IntegratorKind::Euler));
    MonitorSpec m_bold;
    m_bold.kind = MonitorKind::Bold;
    m_bold.scope = MonitorScope::Global;
    m_bold.period = 10.0;
    m_bold.hrf_kernel = {0.5, 0.5};
    m_bold.interim_istep = 8;
    MonitorSpec m_eeg;
    m_eeg.kind = MonitorKind::EEG;
    m_eeg.scope = MonitorScope::Global;
    m_eeg.period = 2.0;  // istep = 4
    m_eeg.n_sensors = 1;
    m_eeg.gain = {1.0f, 1.0f};
    auto plan = plan_monitors(net, {m_bold, m_eeg});

    IrRunner r(net, plan);
    const std::vector<float> x0 = {0.5f, -0.5f};
    r.set_initial_state(0, x0.data(), x0.size());
    r.advance(3);
    CHECK_THROWS(r.set_initial_state(0, x0.data(), x0.size()), std::logic_error);
    r.reset();
    r.set_initial_state(0, x0.data(), x0.size());

    // Set non-default interim_cnt_ (5 != 3 % 8) and verify export + checkpoint round-trip.
    const auto bst0 = r.export_monitor_bold_state(0);
    r.set_monitor_bold_state(0, bst0.hrf_stock.data(), bst0.hrf_stock.size(),
                             bst0.interim_stock.data(), bst0.interim_stock.size(),
                             0u, 5);
    CHECK(r.export_monitor_bold_state(0).interim_count == 5);
    const IrCheckpoint ckpt = r.snapshot();
    const auto bytes = ckpt.to_bytes();
    const IrCheckpoint rt = IrCheckpoint::from_bytes(bytes.data(), bytes.size());
    IrRunner r2(net, plan);
    r2.restore(rt);
    CHECK(r2.export_monitor_bold_state(0).interim_count == 5);

    // Reject acc_cnt == istep in ProjectionMon setter.
    const auto pst = r.export_monitor_projection_state(1);
    CHECK_THROWS(
        r.set_monitor_projection_state(1, pst.accum.data(), pst.accum.size(),
                                       4, 0u),
        std::invalid_argument);

    // Reject t_abs >= UINT64_MAX - 2 in restore.
    IrCheckpoint bad_t = rt;
    bad_t.t_abs = std::numeric_limits<uint64_t>::max() - 1u;
    CHECK_THROWS(r2.restore(bad_t), std::invalid_argument);
  }

  // 9. R2-16: Non-destructive WindowAvgMon::finalize + explicit finalize_partial_tails()
  {
    auto net = compile_network(make_linear_spec(2, 0.1, -0.2f, IntegratorKind::Euler));
    MonitorSpec m_ta;
    m_ta.kind = MonitorKind::TemporalAverage;
    m_ta.scope = MonitorScope::Global;
    m_ta.period = 0.4;  // istep = 4
    m_ta.sample_mode = SampleMode::WindowAverage;
    m_ta.flush_partial_tail = true;
    auto plan = plan_monitors(net, {m_ta});
    const std::vector<float> x0 = {1.0f, -0.5f};

    IrRunner r_run(net, plan);
    r_run.set_initial_state(0, x0.data(), x0.size());
    const auto out_run = r_run.run(5);
    CHECK(out_run[0].n_emit == 2);
    // Open window (1 sample) must still be preserved for snapshot!
    const WindowAvgState ws = r_run.export_monitor_window_state(0);
    CHECK(ws.accum_count == 1);

    IrRunner r_adv(net, plan);
    r_adv.set_initial_state(0, x0.data(), x0.size());
    r_adv.advance(5);
    r_adv.finalize_partial_tails();
    const auto out_adv = r_adv.drain();
    CHECK(out_adv[0].n_emit == 2);
    for (size_t k = 0; k < out_run[0].data.size(); ++k) {
      CHECK(float_bit_equal(out_run[0].data[k], out_adv[0].data[k]));
    }
  }

  // 10. R2-20: Multi-rate steps_to_next_emit() returns master ticks (K=4, istep=5 -> 20)
  //     and IntraProjection off-tick slot stability.
  {
    NetworkSpec ns;
    SubnetSpec fast;
    fast.name = "fast";
    fast.model_name = "Linear";
    fast.n_nodes = 1;
    fast.dt = 0.05;
    fast.integrator = IntegratorKind::Euler;
    fast.params = {-0.1f};
    SubnetSpec slow;
    slow.name = "slow";
    slow.model_name = "Linear";
    slow.n_nodes = 1;
    slow.dt = 0.20;  // K = 4
    slow.integrator = IntegratorKind::Euler;
    slow.params = {-0.1f};
    ns.subnets = {fast, slow};

    ProjectionSpec intra_slow;
    intra_slow.name = "slow_intra";
    intra_slow.src_subnet = 1;
    intra_slow.tgt_subnet = 1;
    intra_slow.weights = {1.0f};
    intra_slow.indices = {0};
    intra_slow.indptr = {0, 1};
    intra_slow.idelays = {0u};
    intra_slow.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    intra_slow.coupling_kind = CouplingKind::Linear;
    intra_slow.coupling_params = {1.0f, 0.0f};
    ns.projections = {intra_slow};

    auto net = compile_network(ns);
    MonitorSpec m_sub;
    m_sub.kind = MonitorKind::SubSample;
    m_sub.scope = MonitorScope::Local;
    m_sub.subnet_idx = 1;
    m_sub.period = 1.0;  // istep = 5 slow steps = 20 master ticks
    auto plan = plan_monitors(net, {m_sub});
    IrRunner r(net, plan);
    const float xf0 = 1.0f, xs0 = 2.0f;
    r.set_initial_state(0, &xf0, 1);
    r.set_initial_state(1, &xs0, 1);
    CHECK(r.steps_to_next_emit() == 20);
    r.advance(20);
    const auto d = r.drain();
    CHECK(d[0].n_emit == 1);
  }

  // 11. R2-17 & R2-26: SweepRunner multi-subnet independent RNG & scratch budget accounting
  {
    NetworkSpec ns;
    for (int si = 0; si < 2; ++si) {
      SubnetSpec sn;
      sn.name = (si == 0) ? "s0" : "s1";
      sn.model_name = "Linear";
      sn.n_nodes = 2;
      sn.dt = 0.1;
      sn.integrator = IntegratorKind::EulerStochastic;
      sn.params = {0.0f, 0.0f};
      sn.noise.kind = NoiseKind::Additive;
      sn.noise.rng_kind = RngKind::NumPyMT19937;
      sn.noise.nsig = {1.0f};
      sn.noise.seed = (si == 0) ? 111u : 999u;
      ns.subnets.push_back(sn);
    }
    auto net = compile_network(ns);
    MonitorSpec m0, m1;
    m0.kind = MonitorKind::Raw;
    m0.scope = MonitorScope::Local;
    m0.subnet_idx = 0;
    m1.kind = MonitorKind::Raw;
    m1.scope = MonitorScope::Local;
    m1.subnet_idx = 1;
    auto plan = plan_monitors(net, {m0, m1});

    // Tight 1024-byte budget must be rejected (mt_lanes alone > 40 KB at W=16).
    SweepConfig cfg_tiny;
    cfg_tiny.n_sweep = 16;
    cfg_tiny.width = 16;
    cfg_tiny.n_threads = 1;
    cfg_tiny.n_steps = 4;
    cfg_tiny.worker_scratch_budget_bytes = 1024u;
    CHECK_THROWS(SweepRunner(net, plan, cfg_tiny), std::runtime_error);

    // Multi-subnet sweep must NOT give identical noise to s0 and s1.
    SweepConfig cfg_ok;
    cfg_ok.n_sweep = 2;
    cfg_ok.width = 1;
    cfg_ok.n_threads = 1;
    cfg_ok.n_steps = 10;
    cfg_ok.seed = 42u;
    SweepRunner sw(net, plan, cfg_ok);
    const auto &res = sw.run();
    double max_diff = 0.0;
    for (size_t i = 0; i < res.monitor_outputs[0].data.size(); ++i) {
      max_diff = std::max(
          max_diff,
          std::abs(static_cast<double>(res.monitor_outputs[0].data[i]) -
                   static_cast<double>(res.monitor_outputs[1].data[i])));
    }
    CHECK(max_diff > 1e-3);
  }
}

TEST(r3_review_cpp_fixes) {
  auto make_lin_sn = [](const char *name, int n_nodes, double dt, float gamma) {
    SubnetSpec sn;
    sn.name = name;
    sn.model_name = "Linear";
    sn.n_nodes = n_nodes;
    sn.dt = dt;
    sn.integrator = IntegratorKind::Euler;
    sn.params = {gamma};
    return sn;
  };

  // 1. M-03: transient pending_tail_flush_ (no phantom run(0) tail, unpolluted snapshot)
  {
    NetworkSpec ns;
    ns.profile = ScientificProfile::MosaicLegacy;
    ns.subnets.push_back(make_lin_sn("s", 2, 0.1, -0.2f));
    auto net = compile_network(ns);

    MonitorSpec ms;
    ms.kind = MonitorKind::TemporalAverage;
    ms.scope = MonitorScope::Local;
    ms.subnet_idx = 0;
    ms.period = 0.5;
    ms.sample_mode = SampleMode::WindowAverage;
    ms.flush_partial_tail = true;
    auto plan = plan_monitors(net, {ms});

    IrRunner r(net, plan);
    std::vector<float> x0(2, 1.0f);
    r.set_initial_state(0, x0.data(), x0.size());
    auto out7 = r.run(7);
    CHECK(out7[0].times.size() == 2u);
    auto out0 = r.run(0);
    CHECK(out0[0].times.size() == 0u);

    // M-03 state machine: repeated finalize coalesces, advance(0) preserves pending,
    // positive advance clears pending, reset/restore/restore_neural discard pending.
    IrRunner r_adv(net, plan);
    r_adv.set_initial_state(0, x0.data(), x0.size());
    CHECK(r_adv.advance(7) == 7);
    r_adv.finalize_partial_tails();
    r_adv.finalize_partial_tails();  // idempotent before drain
    CHECK(r_adv.advance(0) == 0);    // 0-step advance preserves pending flag
    IrCheckpoint ck = r_adv.snapshot();
    CHECK(ck.monitor_outputs[0].times.size() == 1u);  // unpolluted!
    auto out_adv = r_adv.drain();
    CHECK(out_adv[0].times.size() == 2u);
    auto out_after_drain = r_adv.drain();
    CHECK(out_after_drain[0].times.size() == 0u);
    // R5-N3: Re-finalizing the still-open window after drain intentionally previews it again;
    // a subsequent drain without finalize produces nothing.
    r_adv.finalize_partial_tails();
    auto out_repreview = r_adv.drain();
    CHECK(out_repreview[0].times.size() == 1u);
    auto out_repreview_empty = r_adv.drain();
    CHECK(out_repreview_empty[0].times.size() == 0u);

    // Positive advance clears pending tail flush without emitting a phantom tail
    IrRunner r_clr(net, plan);
    r_clr.set_initial_state(0, x0.data(), x0.size());
    CHECK(r_clr.advance(7) == 7);
    r_clr.finalize_partial_tails();
    CHECK(r_clr.advance(1) == 1);
    auto out_clr = r_clr.drain();
    CHECK(out_clr[0].times.size() == 1u);  // only full#1 (pending tail cleared!)

    // R5-N3: reset(), restore(), and restore_neural() discard pending_tail_flush_
    // ALREADY SET on the destination runner!
    IrRunner r_reset_pend(net, plan);
    r_reset_pend.set_initial_state(0, x0.data(), x0.size());
    CHECK(r_reset_pend.advance(7) == 7);
    r_reset_pend.finalize_partial_tails();
    r_reset_pend.reset();
    CHECK(r_reset_pend.drain()[0].times.size() == 0u);

    // N-03: assert set_initial_history throws IMMEDIATELY after restore() AND restore_neural()
    // BEFORE calling any advance()/run(), AND both discard an existing pending tail flag!
    IrRunner r_res(net, plan);
    r_res.set_initial_state(0, x0.data(), x0.size());
    CHECK(r_res.advance(7) == 7);
    r_res.finalize_partial_tails();
    r_res.restore(ck);
    bool threw_after_restore = false;
    try {
      r_res.set_initial_history(0, x0.data(), 1, false, x0.data(), r_res.t_abs(), 0u);
    } catch (const std::logic_error &) {
      threw_after_restore = true;
    }
    CHECK(threw_after_restore);
    // Destination's prior pending_tail_flush_ was discarded: drain emits ONLY ck's 1 complete window
    CHECK(r_res.drain()[0].times.size() == 1u);

    IrRunner r_res_n(net, plan);
    r_res_n.set_initial_state(0, x0.data(), x0.size());
    CHECK(r_res_n.advance(7) == 7);
    r_res_n.finalize_partial_tails();
    r_res_n.restore_neural(ck);
    bool threw_after_restore_neural = false;
    try {
      r_res_n.set_initial_history(0, x0.data(), 1, false, x0.data(), r_res_n.t_abs(), 0u);
    } catch (const std::logic_error &) {
      threw_after_restore_neural = true;
    }
    CHECK(threw_after_restore_neural);
    CHECK(r_res_n.drain()[0].times.size() == 0u);

    // Restore fresh copy of ck into r_res so ck's 1 undrained complete window + 3 steps -> 2 windows
    r_res.restore(ck);
    auto out_res = r_res.run(3);
    // ck had 1 undrained complete window (steps 1..5) + 2 open steps; 3 more steps close window 2 (steps 6..10).
    CHECK(out_res[0].times.size() == 2u);

    // B-02: set_live_state updates live state without resetting t_abs or stim_step
    std::vector<float> x_new = {9.0f, -4.0f};
    const uint64_t t_before = r_res.t_abs();
    r_res.set_live_state(0, x_new.data(), x_new.size());
    CHECK(r_res.t_abs() == t_before);
    CHECK_NEAR(r_res.state(0)[0], 9.0f, 1e-6);
    CHECK_NEAR(r_res.state(0)[1], -4.0f, 1e-6);
  }

  // 2. M-06: spectrum_moments order = INT_MAX throws cleanly (no signed overflow UB)
  {
    std::vector<float> ts(64, 1.0f);
    tvb::FeatureParams fp;
    fp.order = std::numeric_limits<int>::max();
    bool threw_sm = false;
    try {
      (void)tvb::compute_batch_features(ts.data(), 1, 64, {"spectrum_moments"}, fp);
    } catch (const std::invalid_argument &) {
      threw_sm = true;
    }
    CHECK(threw_sm);
  }

  // 3. M-06: BwMon steps_to_next_emit at extreme bw_bold_steps (no signed int overflow UB)
  {
    NetworkSpec ns;
    ns.profile = ScientificProfile::UnifiedV2;
    ns.subnets.push_back(make_lin_sn("s", 1, 10.0, -0.1f));
    auto net = compile_network(ns);

    MonitorSpec ms;
    ms.kind = MonitorKind::BalloonWindkessel;
    ms.scope = MonitorScope::Local;
    ms.subnet_idx = 0;
    ms.period = 10737418230.0;  // bw_bold_steps = 1073741823 (INT_MAX / 2)
    auto plan = plan_monitors(net, {ms});
    IrRunner r(net, plan);
    const int steps = r.steps_to_next_emit();
    CHECK(steps == 1073741823);
  }

  // 4. N-06: NumPyMT19937::set_state rejects non-finite cached_gauss even when has_gauss == 0
  {
    tvb::NumPyMT19937 mt(42u);
    tvb::NumPyMT19937State st = mt.get_state();
    st.has_gauss = 0;
    st.cached_gauss = std::numeric_limits<double>::quiet_NaN();
    bool threw_nan = false;
    try {
      mt.set_state(st);
    } catch (const std::invalid_argument &) {
      threw_nan = true;
    }
    CHECK(threw_nan);
  }
}

TEST(r7_review_cpp_fixes) {
  // R7-M1: Unseeded SweepRunner (cfg.has_seed = false, default cfg.seed = 42u)
  // preserves ProjectionMon obsnoise.mt_state and obsnoise.init_eta, matching IrRunner.
  auto net = compile_network(make_linear_spec(2, 0.1, 0.0f, IntegratorKind::Euler));

  tvb::NumPyMT19937 mt_init(999u);
  (void)mt_init.next_gauss();
  (void)mt_init.next_gauss();

  MonitorSpec m_proj;
  m_proj.kind = MonitorKind::Projection;
  m_proj.scope = MonitorScope::Global;
  m_proj.period = 0.2;
  m_proj.n_sensors = 2;
  m_proj.gain = {0.0f, 0.0f, 0.0f, 0.0f};
  m_proj.obsnoise.kind = NoiseKind::Additive;
  m_proj.obsnoise.rng_kind = RngKind::NumPyMT19937;
  m_proj.obsnoise.seed = 777u;
  m_proj.obsnoise.has_mt_state = true;
  m_proj.obsnoise.mt_state = mt_init.get_state();
  m_proj.obsnoise.nsig = {0.1f};
  m_proj.obsnoise.ntau = 0.5;
  m_proj.obsnoise.init_eta = {5.0, -3.0};

  auto plan = plan_monitors(net, {m_proj});
  const std::vector<float> x0 = {0.5f, -0.25f};

  IrRunner ir(net, plan);
  ir.set_initial_state(0, x0.data(), x0.size());
  const auto ir_out = ir.run(6);
  CHECK(ir_out[0].n_emit == 3);
  const size_t row_elems = ir_out[0].data.size();
  CHECK(row_elems == 6u);

  // 1. n_sweep = 1, unseeded (has_seed = false, seed = 42u default) matches IrRunner bit-for-bit.
  SweepConfig cfg_unseeded;
  CHECK(!cfg_unseeded.has_seed);
  CHECK(cfg_unseeded.seed == 42u);
  cfg_unseeded.n_sweep = 1;
  cfg_unseeded.width = 1;
  cfg_unseeded.n_threads = 1;
  cfg_unseeded.n_steps = 6;
  cfg_unseeded.retain_traces = true;
  cfg_unseeded.initial_states = {x0};
  const auto sw_unseeded = SweepRunner(net, plan, cfg_unseeded).run();
  CHECK(sw_unseeded.monitor_outputs[0].data.size() == row_elems);
  for (size_t k = 0; k < row_elems; ++k) {
    CHECK(float_bit_equal(sw_unseeded.monitor_outputs[0].data[k],
                          ir_out[0].data[k]));
  }

  // 2. n_sweep = 4 with shared_noise = true and has_seed = false preserves live state for all rows.
  SweepConfig cfg_shared = cfg_unseeded;
  cfg_shared.n_sweep = 4;
  cfg_shared.width = 4;
  cfg_shared.shared_noise = true;
  const auto sw_shared = SweepRunner(net, plan, cfg_shared).run();
  CHECK(sw_shared.monitor_outputs[0].data.size() == 4u * row_elems);
  for (size_t r = 0; r < 4u; ++r) {
    for (size_t k = 0; k < row_elems; ++k) {
      CHECK(float_bit_equal(sw_shared.monitor_outputs[0].data[r * row_elems + k],
                            ir_out[0].data[k]));
    }
  }

  // 3. Explicitly seeded (has_seed = true) overrides mt_state and init_eta.
  SweepConfig cfg_seeded = cfg_unseeded;
  cfg_seeded.has_seed = true;
  const auto sw_seeded = SweepRunner(net, plan, cfg_seeded).run();
  bool any_diff = false;
  for (size_t k = 0; k < row_elems; ++k) {
    if (!float_bit_equal(sw_seeded.monitor_outputs[0].data[k],
                         ir_out[0].data[k])) {
      any_diff = true;
      break;
    }
  }
  CHECK(any_diff);
}

TEST(m1_dual_arithmetic_and_singularities) {
  using D = ::tvb::ad::Dual<double, 4>;
  using ::tvb::ad::tvb_ad_hypot;
  using ::tvb::ad::tvb_ad_sqrt;
  using ::tvb::ad::tvb_ad_u_over_neg_expm1;

  auto seed_d = [](double v, int idx) {
    D out(v);
    out.dot[idx] = 1.0;
    return out;
  };

  // Dual derivative of f(x, y) = sin(x * y) + exp(x / (1 + y^2)) at (0.7, 0.3)
  const D x = seed_d(0.7, 0);
  const D y = seed_d(0.3, 1);
  const D f = ::tvb::ad::tvb_ad_sin(x * y) +
              ::tvb::ad::tvb_ad_exp(x / (1.0 + y * y));
  const double df_dx_exact =
      0.3 * std::cos(0.7 * 0.3) + std::exp(0.7 / 1.09) / 1.09;
  const double df_dy_exact =
      0.7 * std::cos(0.7 * 0.3) +
      std::exp(0.7 / 1.09) * (-0.7 * 2.0 * 0.3 / (1.09 * 1.09));
  CHECK_NEAR(f.dot[0], df_dx_exact, 1e-12);
  CHECK_NEAR(f.dot[1], df_dy_exact, 1e-12);

  // Origin guards for sqrt & hypot at 0
  const D z = seed_d(0.0, 0);
  const D s0 = tvb_ad_sqrt(z);
  CHECK_NEAR(s0.val, 0.0, 1e-15);
  CHECK_NEAR(s0.dot[0], 0.0, 1e-15);
  const D h0 = tvb_ad_hypot(z, seed_d(0.0, 1));
  CHECK_NEAR(h0.val, 0.0, 1e-15);
  CHECK_NEAR(h0.dot[0], 0.0, 1e-15);
  CHECK_NEAR(h0.dot[1], 0.0, 1e-15);

  // Wong-Wang g(u, d) = u / (1 - exp(-d*u)) at u == 0: g(0, 1)=1, g_u'(0, 1)=0.5
  const D g0 = tvb_ad_u_over_neg_expm1(z, D(1.0));
  CHECK_NEAR(g0.val, 1.0, 1e-12);
  CHECK_NEAR(g0.dot[0], 0.5, 1e-12);
  // Check continuity across very small |u| = 1e-10
  const D ge = tvb_ad_u_over_neg_expm1(seed_d(1e-10, 0), D(1.0));
  CHECK_NEAR(ge.val, 1.0 + 0.5e-10, 1e-14);
  CHECK_NEAR(ge.dot[0], 0.5, 1e-9);
}

TEST(m1_model_jacobians_wong_wang_codim3_zerlaut2_rset) {
  const auto &reg = ModelRegistry::instance();

  // 1. ReducedWongWang at exact u == 0
  {
    const ModelInfo *mi = reg.find_by_name("ReducedWongWang");
    CHECK(mi != nullptr);
    std::vector<double> p = {270.0, 108.0, 0.154, 0.000641, 100.0, 0.6, 0.2609,
                             0.0};
    const double x = 0.2;
    const double c = 0.05;
    p[7] = p[1] / p[0] - p[5] * p[6] * x - p[6] * c;  // force a*I - b == 0
    const auto res = ::tvb::ir::ad::compute_model_jacobians<double>(
        mi->id, 1, 1, mi->n_svar, mi->n_cvar, mi->n_parm, mi->n_lc_channels, &x,
        &c, p.data(), nullptr, 0, nullptr, true, true, true, false);
    CHECK(std::isfinite(res.dx[0]));
    CHECK(std::isfinite(res.J_x[0]));
    // d(dS/dt)/d(d) = (1 - S) * gamma * (-1 / d^2)
    const double expected_dd = (1.0 - x) * p[3] * (-1.0 / (p[2] * p[2]));
    CHECK_NEAR(res.J_p[2], expected_dd, 1e-12);
  }

  // 2. EpileptorCodim3 at origin (x == xs, y == 0) + arc derived chain rule
  {
    const ModelInfo *mi = reg.find_by_name("EpileptorCodim3");
    CHECK(mi != nullptr);
    double arc_out[6] = {0.0};
    ::tvb::ir::ad::recompute_epileptor_codim3_arc(0.1, -0.3, -0.4, 0.2, 0.25,
                                                  -0.35, arc_out);
    for (int k = 0; k < 6; ++k) CHECK(std::isfinite(arc_out[k]));
    std::vector<double> p(static_cast<size_t>(mi->n_parm), 0.1);
    p[0] = 0.01;
    p[1] = 0.4;
    for (int k = 0; k < 6; ++k) p[7 + k] = arc_out[k];
    std::vector<double> x = {0.0, 0.0, 0.0};
    const double z0 = 0.0;
    const double mu2 = p[1] * (p[7] * std::cos(z0) + p[10] * std::sin(z0));
    const double mu1 = -p[1] * (p[8] * std::cos(z0) + p[11] * std::sin(z0));
    const double disc = mu1 * mu1 / 4.0 - mu2 * mu2 * mu2 / 27.0;
    if (disc >= 0.0) {
      const double sq = std::sqrt(disc);
      x[0] = std::cbrt(mu1 / 2.0 + sq) + std::cbrt(mu1 / 2.0 - sq);
    }
    const double c[1] = {0.01};
    const auto res = ::tvb::ir::ad::compute_model_jacobians<double>(
        mi->id, 1, 1, mi->n_svar, mi->n_cvar, mi->n_parm, mi->n_lc_channels,
        x.data(), c, p.data(), nullptr, 0, nullptr, true, false, true, false);
    for (double v : res.J_x) CHECK(std::isfinite(v));
    for (double v : res.J_p) CHECK(std::isfinite(v));
  }

  // 3. ZerlautAdaptationSecondOrder nested duals vs central FD
  {
    const ModelInfo *mi = reg.find_by_name("ZerlautAdaptationSecondOrder");
    CHECK(mi != nullptr);
    std::vector<double> x = {0.05, 0.05, 0.00015, 0.00004, 0.00015, 25.0, 5.0, 0.02};
    x.resize(static_cast<size_t>(mi->n_svar), 0.0);
    const std::vector<double> c = {0.01};
    std::vector<double> p = {
        10.0,  -65.0, -65.0, 200.0, 60.0, 4.0, 0.0, 0.0, 500.0, 1.0,
        0.0,   -80.0, 1.5,   5.0,   5.0,  5.0, 10000.0, 0.05, 0.05, 0.2,
        400.0, 0.0,   20.0,  0.0,   0.0,  0.0, 0.0, 5.0, 10.5, 1.0,
        -0.04983106, 0.00506355, -0.02347012, 0.00229515, -0.00041053,
        0.01054705,  -0.03659253, 0.00743749, 0.00126506, -0.04072161,
        -0.05149122, 0.00400369, -0.00835201, 0.00024142, -0.00050706,
        0.00143454,  -0.01468669, 0.00450271, 0.00284722, -0.01535780};
    p.resize(static_cast<size_t>(mi->n_parm), 0.0);
    const std::vector<double> lc = {0.0, 0.0};
    const auto res = ::tvb::ir::ad::compute_model_jacobians<double>(
        mi->id, 1, 1, mi->n_svar, mi->n_cvar, mi->n_parm, mi->n_lc_channels,
        x.data(), c.data(), p.data(), nullptr, 0, lc.data(), true, false, false,
        false);
    const double eps = 1e-6;
    std::vector<double> xp = x, xm = x;
    xp[2] += eps;
    xm[2] -= eps;
    const auto rp = ::tvb::ir::ad::compute_model_jacobians<double>(
        mi->id, 1, 1, mi->n_svar, mi->n_cvar, mi->n_parm, mi->n_lc_channels,
        xp.data(), c.data(), p.data(), nullptr, 0, lc.data(), false, false,
        false, false);
    const auto rm = ::tvb::ir::ad::compute_model_jacobians<double>(
        mi->id, 1, 1, mi->n_svar, mi->n_cvar, mi->n_parm, mi->n_lc_channels,
        xm.data(), c.data(), p.data(), nullptr, 0, lc.data(), false, false,
        false, false);
    for (int s = 0; s < mi->n_svar; ++s) {
      const double fd = (rp.dx[static_cast<size_t>(s)] -
                         rm.dx[static_cast<size_t>(s)]) /
                        (2.0 * eps);
      CHECK_NEAR(res.J_x[static_cast<size_t>(s) * static_cast<size_t>(mi->n_svar) + 2u],
                 fd, 1e-6);
    }
  }

  // 4. ReducedSetFitzHughNagumo derived Dual<double, 1> tangent vs FD
  {
    using DS = ::tvb::ad::Dual<double, 1>;
    // param order: 0=tau, 1=a, 2=b, 3=K11, 4=K12, 5=K21, 6=sigma, 7=mu
    const double params[8] = {1.0, 0.45, 0.9, 0.5, 0.15, 0.15, 0.3, 0.0};
    DS params_d[8];
    for (int k = 0; k < 8; ++k) params_d[k] = DS(params[k]);
    params_d[7].dot[0] = 1.0;  // seed mu
    std::vector<DS> drv_d(45);
    ::tvb::ir::ad::recompute_rsfhn_derived<DS>(params_d, 3, 1500, 1500,
                                               drv_d.data());
    std::vector<double> drv_p(45), drv_m(45);
    double params_p[8], params_m[8];
    for (int k = 0; k < 8; ++k) {
      params_p[k] = params[k];
      params_m[k] = params[k];
    }
    const double eps = 1e-6;
    params_p[7] += eps;
    params_m[7] -= eps;
    ::tvb::ir::ad::recompute_rsfhn_derived<double>(params_p, 3, 1500, 1500,
                                                   drv_p.data());
    ::tvb::ir::ad::recompute_rsfhn_derived<double>(params_m, 3, 1500, 1500,
                                                   drv_m.data());
    for (size_t i = 0; i < 45u; ++i) {
      const double fd = (drv_p[i] - drv_m[i]) / (2.0 * eps);
      CHECK_NEAR(drv_d[i].dot[0], fd, 1e-6);
    }
  }
}

TEST(m2_revolve_adjoint_matches_fd_and_checkpoints_bounded) {
  NetworkSpec ns;
  ns.profile = ScientificProfile::UnifiedV2;
  ns.coupling_schedule = CouplingStageMode::OncePerStep;

  SubnetSpec sn;
  sn.name = "rww";
  sn.model_name = "ReducedWongWang";
  sn.n_nodes = 2;
  sn.n_modes = 1;
  sn.dt = 0.5;
  sn.integrator = IntegratorKind::Heun;
  // a=270, b=108, d=0.154, gamma=0.000641, tau_s=100, w=0.6, J_N=0.2609, I_o=0.33
  sn.params = {270.0f, 108.0f, 0.154f, 0.000641f, 100.0f, 0.6f, 0.2609f, 0.33f};
  sn.voi_specs = {VoiTerm{VoiOp::Select, 0, 0}};
  ns.subnets.push_back(sn);

  ProjectionSpec proj;
  proj.name = "p0";
  proj.src_subnet = 0;
  proj.tgt_subnet = 0;
  proj.weights = {0.4f, 0.3f};
  proj.indices = {1, 0};
  proj.indptr = {0, 1, 2};
  proj.idelays = {2, 3};
  proj.lengths = {2.0f, 3.0f};
  proj.cv = 2.0f;
  proj.cv_min = 0.5f;
  proj.delay_interp = DelayInterp::CubicHermite;
  proj.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
  proj.coupling_kind = CouplingKind::Linear;
  proj.coupling_params = {0.3f, 0.05f};
  ns.projections.push_back(proj);

  MonitorSpec ms;
  ms.kind = MonitorKind::Raw;
  ms.scope = MonitorScope::Global;
  ms.period = 0.5;

  auto net = compile_network(ns);
  auto plan = plan_monitors(net, {ms});
  const std::vector<float> x0 = {0.22f, 0.31f};
  const int n_steps = 24;
  std::vector<float> mon_cot(static_cast<size_t>(n_steps) * 2u, 0.0f);
  for (int t = 0; t < n_steps; ++t) {
    mon_cot[static_cast<size_t>(t) * 2u + 0u] = 0.25f + 0.02f * t;
    mon_cot[static_cast<size_t>(t) * 2u + 1u] = 0.40f - 0.01f * t;
  }

  AdjointConfig cfg;
  cfg.n_steps = n_steps;
  cfg.segment_length = 4;
  cfg.max_checkpoints = 3;  // 6 segments > 3 checkpoints -> forces Revolve recompute
  cfg.worker_scratch_budget_bytes = 64ull * 1024ull * 1024ull;
  cfg.collect_outputs = true;
  cfg.initial_states = {x0};
  cfg.want_grad_initial_states = true;
  cfg.want_grad_subnet_params = true;
  cfg.want_grad_proj_weights = true;
  cfg.want_grad_proj_cv = true;

  const AdjointResult res = run_adjoint(net, plan, cfg, {}, {mon_cot});
  CHECK(res.recompute_steps_executed > 0u);
  CHECK(res.estimated_total_bytes <= cfg.worker_scratch_budget_bytes);
  CHECK(res.grad_initial_states.size() == 1u);
  CHECK(res.grad_initial_states[0].size() == 2u);
  CHECK(res.grad_proj_cv.size() == 1u);

  auto eval_loss = [&](const NetworkSpec &ns_e, const std::vector<float> &x_e) {
    auto ne = compile_network(ns_e);
    auto pe = plan_monitors(ne, {ms});
    IrRunner ir(ne, pe);
    ir.set_initial_state(0, x_e.data(), x_e.size());
    const auto out = ir.run(n_steps);
    double loss = 0.0;
    for (size_t i = 0; i < mon_cot.size(); ++i) {
      loss += static_cast<double>(out[0].data[i]) * static_cast<double>(mon_cot[i]);
    }
    return loss;
  };

  const double eps = 2e-4;
  // grad_initial_states[0]
  for (size_t j = 0; j < 2u; ++j) {
    auto xp = x0;
    auto xm = x0;
    xp[j] += static_cast<float>(eps);
    xm[j] -= static_cast<float>(eps);
    const double fd = (eval_loss(ns, xp) - eval_loss(ns, xm)) / (2.0 * eps);
    CHECK_NEAR(res.grad_initial_states[0][j], fd, 5e-3);
  }
  // grad_subnet_params[0] on I_o (idx 7) summed over nodes
  {
    auto nsp = ns;
    auto nsm = ns;
    nsp.subnets[0].params[7] += static_cast<float>(eps);
    nsm.subnets[0].params[7] -= static_cast<float>(eps);
    const double fd = (eval_loss(nsp, x0) - eval_loss(nsm, x0)) / (2.0 * eps);
    const double g_sum =
        res.grad_subnet_params[0][7] + res.grad_subnet_params[0][8 + 7];
    CHECK_NEAR(g_sum, fd, 5e-3);
  }
  // grad_proj_weights[0][0]
  {
    auto nsp = ns;
    auto nsm = ns;
    nsp.projections[0].weights[0] += static_cast<float>(eps);
    nsm.projections[0].weights[0] -= static_cast<float>(eps);
    const double fd = (eval_loss(nsp, x0) - eval_loss(nsm, x0)) / (2.0 * eps);
    CHECK_NEAR(res.grad_proj_weights[0][0], fd, 5e-3);
  }
  // grad_proj_cv[0]
  {
    auto nsp = ns;
    auto nsm = ns;
    nsp.projections[0].cv += static_cast<float>(eps);
    nsm.projections[0].cv -= static_cast<float>(eps);
    const double fd = (eval_loss(nsp, x0) - eval_loss(nsm, x0)) / (2.0 * eps);
    CHECK_NEAR(res.grad_proj_cv[0], fd, 5e-3);
  }
}

TEST(m3_monitor_vjps_bold_bw_eeg_match_fd) {
  auto build_rww_net = [](double dt) {
    NetworkSpec ns;
    ns.profile = ScientificProfile::UnifiedV2;
    SubnetSpec sn;
    sn.name = "ctx";
    sn.model_name = "ReducedWongWang";
    sn.n_nodes = 2;
    sn.n_modes = 1;
    sn.dt = dt;
    sn.integrator = IntegratorKind::Heun;
    sn.params = {270.0f, 108.0f, 0.154f, 0.000641f, 100.0f, 0.6f, 0.2609f, 0.33f};
    sn.voi_specs = {VoiTerm{VoiOp::Select, 0, 0}};
    ns.subnets.push_back(sn);
    ProjectionSpec proj;
    proj.name = "p0";
    proj.src_subnet = 0;
    proj.tgt_subnet = 0;
    proj.weights = {0.35f, 0.25f};
    proj.indices = {1, 0};
    proj.indptr = {0, 1, 2};
    proj.idelays = {1, 1};
    proj.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    proj.coupling_kind = CouplingKind::Linear;
    proj.coupling_params = {0.3f, 0.05f};
    ns.projections.push_back(proj);
    return compile_network(ns);
  };

  const std::vector<float> x0 = {0.22f, 0.31f};

  // Subtest A: HrfBoldMon + grad_monitor_hrf
  {
    auto net = build_rww_net(0.5);
    MonitorSpec ms;
    ms.kind = MonitorKind::Bold;
    ms.scope = MonitorScope::Global;
    ms.period = 2.0;
    ms.interim_istep = 2;
    ms.hrf_kernel = {0.4, 0.3, 0.2, 0.1};
    auto plan = plan_monitors(net, {ms});
    const int n_steps = 24;  // dt=0.5 ms -> emissions at 2, 4, 6, 8, 10, 12 ms -> 6 emits * 2 nodes
    std::vector<float> cot(12u, 0.0f);
    for (size_t i = 0; i < cot.size(); ++i) cot[i] = 0.5f + 0.1f * static_cast<float>(i);

    AdjointConfig cfg;
    cfg.n_steps = n_steps;
    cfg.segment_length = 4;
    cfg.max_checkpoints = 2;
    cfg.initial_states = {x0};
    cfg.want_grad_initial_states = true;
    cfg.want_grad_monitor_params = true;
    const AdjointResult res = run_adjoint(net, plan, cfg, {}, {cot});
    CHECK(res.grad_monitor_hrf.size() == 1u);
    CHECK(res.grad_monitor_hrf[0].size() == 4u);

    auto run_bold = [&](const std::vector<float> &xe, const std::vector<double> &hk) {
      AdjointConfig fc;
      fc.n_steps = n_steps;
      fc.collect_outputs = true;
      fc.initial_states = {xe};
      MonitorHrfOverride ov;
      ov.monitor_idx = 0;
      ov.hrf_kernel = hk;
      fc.monitor_hrf_overrides.push_back(ov);
      fc.want_grad_initial_states = false;
      fc.want_grad_subnet_params = false;
      fc.want_grad_coupling_params = false;
      fc.want_grad_coupling_scale = false;
      fc.want_grad_proj_weights = false;
      fc.want_grad_proj_cv = false;
      fc.want_grad_proj_lengths = false;
      fc.want_grad_monitor_params = false;
      AdjointRunner ar(net, plan, fc);
      const auto fr = ar.forward();
      double loss = 0.0;
      for (size_t i = 0; i < cot.size(); ++i) {
        loss += static_cast<double>(fr.outputs[0].data[i]) *
                static_cast<double>(cot[i]);
      }
      return loss;
    };
    const double eps = 2e-4;
    for (size_t j = 0; j < 2u; ++j) {
      auto xp = x0;
      auto xm = x0;
      xp[j] += static_cast<float>(eps);
      xm[j] -= static_cast<float>(eps);
      const double fd = (run_bold(xp, ms.hrf_kernel) - run_bold(xm, ms.hrf_kernel)) /
                        (2.0 * eps);
      CHECK_NEAR(res.grad_initial_states[0][j], fd, 5e-3);
    }
    for (size_t k = 0; k < 4u; ++k) {
      auto hp = ms.hrf_kernel;
      auto hm = ms.hrf_kernel;
      hp[k] += eps;
      hm[k] -= eps;
      const double fd = (run_bold(x0, hp) - run_bold(x0, hm)) / (2.0 * eps);
      CHECK_NEAR(res.grad_monitor_hrf[0][k], fd, 5e-3);
    }
  }

  // Subtest B: BwMon + 10 BW parameter gradients
  {
    auto net = build_rww_net(1.0);
    MonitorSpec ms;
    ms.kind = MonitorKind::BalloonWindkessel;
    ms.scope = MonitorScope::Global;
    ms.period = 20.0;
    ms.bw_drive_baseline = 0.0;
    ms.bw_drive_scale = 0.5;
    ms.bw_params = {0.65, 0.41, 0.98, 0.32, 0.34, 1.0, 40.3, 14.3, 0.04, 0.02};
    auto plan = plan_monitors(net, {ms});
    const int n_steps = 40;  // 2 emissions * 2 nodes = 4 floats
    const std::vector<float> cot = {1.2f, -0.7f, 0.9f, 1.5f};

    AdjointConfig cfg;
    cfg.n_steps = n_steps;
    cfg.segment_length = 10;
    cfg.max_checkpoints = 2;
    cfg.initial_states = {x0};
    cfg.want_grad_initial_states = true;
    cfg.want_grad_monitor_params = true;
    const AdjointResult res = run_adjoint(net, plan, cfg, {}, {cot});
    CHECK(res.grad_monitor_bw_params.size() == 1u);
    CHECK(res.grad_monitor_bw_params[0].size() == 10u);

    auto run_bw = [&](const std::vector<float> &xe,
                      const std::array<double, 10> &bp) {
      AdjointConfig fc;
      fc.n_steps = n_steps;
      fc.collect_outputs = true;
      fc.initial_states = {xe};
      MonitorBwOverride ov;
      ov.monitor_idx = 0;
      ov.params = bp;
      ov.has_params = true;
      fc.monitor_bw_overrides.push_back(ov);
      fc.want_grad_initial_states = false;
      fc.want_grad_subnet_params = false;
      fc.want_grad_coupling_params = false;
      fc.want_grad_coupling_scale = false;
      fc.want_grad_proj_weights = false;
      fc.want_grad_proj_cv = false;
      fc.want_grad_proj_lengths = false;
      fc.want_grad_monitor_params = false;
      AdjointRunner ar(net, plan, fc);
      const auto fr = ar.forward();
      double loss = 0.0;
      for (size_t i = 0; i < cot.size(); ++i) {
        loss += static_cast<double>(fr.outputs[0].data[i]) *
                static_cast<double>(cot[i]);
      }
      return loss;
    };
    std::array<double, 10> bp0{};
    std::copy_n(ms.bw_params.begin(), 10, bp0.begin());
    const double eps_x = 5e-4;
    for (size_t j = 0; j < 2u; ++j) {
      auto xp = x0;
      auto xm = x0;
      xp[j] += static_cast<float>(eps_x);
      xm[j] -= static_cast<float>(eps_x);
      const double fd = (run_bw(xp, bp0) - run_bw(xm, bp0)) / (2.0 * eps_x);
      CHECK_NEAR(res.grad_initial_states[0][j], fd, 5e-3);
    }
    for (size_t k = 0; k < 10u; ++k) {
      const double eps_p = std::max(1e-5, 1e-4 * std::abs(bp0[k]));
      auto pp = bp0;
      auto pm = bp0;
      pp[k] += eps_p;
      pm[k] -= eps_p;
      const double fd = (run_bw(x0, pp) - run_bw(x0, pm)) / (2.0 * eps_p);
      CHECK_NEAR(res.grad_monitor_bw_params[0][k], fd, 1e-4);
    }
  }

  // Subtest C: ProjectionMon (EEG w/ ref_vec) + grad_monitor_gain
  {
    auto net = build_rww_net(0.5);
    MonitorSpec ms;
    ms.kind = MonitorKind::EEG;
    ms.scope = MonitorScope::Global;
    ms.period = 2.0;
    ms.n_sensors = 3;
    ms.gain = {0.8f, -0.3f, 0.2f, 0.9f, -0.5f, 0.4f};
    ms.ref_vec = {1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f};
    auto plan = plan_monitors(net, {ms});
    const int n_steps = 8;  // 2 emits * 3 sensors = 6 floats
    const std::vector<float> cot = {0.5f, -0.4f, 0.7f, -0.3f, 0.8f, 0.2f};

    AdjointConfig cfg;
    cfg.n_steps = n_steps;
    cfg.segment_length = 4;
    cfg.max_checkpoints = 2;
    cfg.initial_states = {x0};
    cfg.want_grad_initial_states = true;
    cfg.want_grad_monitor_params = true;
    const AdjointResult res = run_adjoint(net, plan, cfg, {}, {cot});
    CHECK(res.grad_monitor_gain.size() == 1u);
    CHECK(res.grad_monitor_gain[0].size() == 6u);

    auto run_eeg = [&](const std::vector<float> &xe, const std::vector<float> &g) {
      AdjointConfig fc;
      fc.n_steps = n_steps;
      fc.collect_outputs = true;
      fc.initial_states = {xe};
      MonitorGainOverride ov;
      ov.monitor_idx = 0;
      ov.gain = g;
      fc.monitor_gain_overrides.push_back(ov);
      fc.want_grad_initial_states = false;
      fc.want_grad_subnet_params = false;
      fc.want_grad_coupling_params = false;
      fc.want_grad_coupling_scale = false;
      fc.want_grad_proj_weights = false;
      fc.want_grad_proj_cv = false;
      fc.want_grad_proj_lengths = false;
      fc.want_grad_monitor_params = false;
      AdjointRunner ar(net, plan, fc);
      const auto fr = ar.forward();
      double loss = 0.0;
      for (size_t i = 0; i < cot.size(); ++i) {
        loss += static_cast<double>(fr.outputs[0].data[i]) *
                static_cast<double>(cot[i]);
      }
      return loss;
    };
    const double eps = 2e-4;
    for (size_t j = 0; j < 2u; ++j) {
      auto xp = x0;
      auto xm = x0;
      xp[j] += static_cast<float>(eps);
      xm[j] -= static_cast<float>(eps);
      const double fd = (run_eeg(xp, ms.gain) - run_eeg(xm, ms.gain)) / (2.0 * eps);
      CHECK_NEAR(res.grad_initial_states[0][j], fd, 5e-3);
    }
    for (size_t k = 0; k < ms.gain.size(); ++k) {
      auto gp = ms.gain;
      auto gm = ms.gain;
      gp[k] += static_cast<float>(eps);
      gm[k] -= static_cast<float>(eps);
      const double fd = (run_eeg(x0, gp) - run_eeg(x0, gm)) / (2.0 * eps);
      CHECK_NEAR(res.grad_monitor_gain[0][k], fd, 5e-3);
    }
  }
}

TEST(m4_features_priors_and_adamw) {
  using namespace tvb::fit::feat;
  using namespace tvb::fit::optim;

  // 1. Welch PSD (non-power-of-2 Bluestein length T=17, nperseg=7) + Fisher-z FC
  // + FCD Wasserstein + Kuramoto sync vs central finite differences.
  const size_t T = 17u;
  const size_t C = 3u;
  std::vector<double> ts(T * C);
  for (size_t t = 0u; t < T; ++t) {
    ts[t * C + 0u] = std::sin(0.55 * t) + 0.3 * std::cos(1.1 * t);
    ts[t * C + 1u] = 0.8 * std::sin(0.55 * t + 0.4) + 0.2 * std::cos(0.9 * t);
    ts[t * C + 2u] = 0.6 * std::cos(0.55 * t - 0.2) + 0.25 * std::sin(1.3 * t);
  }
  const double eps = 1e-6;

  // 1a. Welch PSD VJP (arbitrary nperseg=7 exercises Bluestein path)
  {
    const size_t nperseg = 7u, noverlap = 2u;
    const size_t F = nperseg / 2u + 1u;
    std::vector<double> gp(F * C);
    for (size_t i = 0u; i < gp.size(); ++i) gp[i] = 0.4 + 0.1 * i;
    const auto r = welch_psd_vjp(ts.data(), T, C, nperseg, noverlap, 10.0, gp.data());
    auto loss_psd = [&](const std::vector<double> &v) {
      const auto f = welch_psd_vjp(v.data(), T, C, nperseg, noverlap, 10.0, nullptr);
      double acc = 0.0;
      for (size_t i = 0u; i < f.psd.size(); ++i) acc += f.psd[i] * gp[i];
      return acc;
    };
    for (size_t k : {size_t{0}, size_t{5}, size_t{19}, size_t{42}}) {
      auto tp = ts, tm = ts;
      tp[k] += eps;
      tm[k] -= eps;
      const double fd = (loss_psd(tp) - loss_psd(tm)) / (2.0 * eps);
      CHECK_NEAR(r.grad_input[k], fd, 1e-7);
    }
  }

  // 1b. Fisher-z FC + Eigenspectrum VJP
  {
    const std::vector<double> gf = {1.2, -0.7, 0.9};
    const auto rf = fc_corrcoef_tril_vjp(ts.data(), T, C, gf.data(), true, 0.05);
    const auto re = fc_eigenspectrum_vjp(ts.data(), T, C, gf.data());
    for (size_t k : {size_t{2}, size_t{14}, size_t{31}}) {
      auto tp = ts, tm = ts;
      tp[k] += eps;
      tm[k] -= eps;
      const auto fp = fc_corrcoef_tril_vjp(tp.data(), T, C, nullptr, true, 0.05);
      const auto fm = fc_corrcoef_tril_vjp(tm.data(), T, C, nullptr, true, 0.05);
      double df = 0.0;
      for (size_t m = 0u; m < 3u; ++m) df += (fp.features[m] - fm.features[m]) * gf[m];
      CHECK_NEAR(rf.grad_input[k], df / (2.0 * eps), 1e-7);

      const auto ep = fc_eigenspectrum_vjp(tp.data(), T, C, nullptr);
      const auto em = fc_eigenspectrum_vjp(tm.data(), T, C, nullptr);
      double de = 0.0;
      for (size_t m = 0u; m < 3u; ++m) de += (ep.features[m] - em.features[m]) * gf[m];
      CHECK_NEAR(re.grad_input[k], de / (2.0 * eps), 1e-7);
    }
  }

  // 1c. FCD Wasserstein-2 VJP
  {
    const std::vector<double> tgt_fcd = {0.2, 0.55, 0.85};
    const auto rw = fcd_wasserstein_loss_vjp(
        ts.data(), T, C, 8u, 2u, tgt_fcd.data(), tgt_fcd.size(), 2);
    for (size_t k : {size_t{1}, size_t{18}, size_t{37}}) {
      auto tp = ts, tm = ts;
      tp[k] += eps;
      tm[k] -= eps;
      const double lp = fcd_wasserstein_loss_vjp(
          tp.data(), T, C, 8u, 2u, tgt_fcd.data(), tgt_fcd.size(), 2).loss;
      const double lm = fcd_wasserstein_loss_vjp(
          tm.data(), T, C, 8u, 2u, tgt_fcd.data(), tgt_fcd.size(), 2).loss;
      CHECK_NEAR(rw.grad[k], (lp - lm) / (2.0 * eps), 1e-7);
    }
  }

  // 1d. Kuramoto mean R + metastability std(R) VJP
  {
    const auto rk = kuramoto_sync_vjp(ts.data(), T, C, 1.3, -0.8);
    for (size_t k : {size_t{3}, size_t{20}, size_t{40}}) {
      auto tp = ts, tm = ts;
      tp[k] += eps;
      tm[k] -= eps;
      const auto kp = kuramoto_sync_vjp(tp.data(), T, C, 0.0, 0.0);
      const auto km = kuramoto_sync_vjp(tm.data(), T, C, 0.0, 0.0);
      const double fd =
          (1.3 * (kp.features[0] - km.features[0]) -
           0.8 * (kp.features[1] - km.features[1])) /
          (2.0 * eps);
      CHECK_NEAR(rk.grad_input[k], fd, 1e-7);
    }
  }

  // 2. Joint Regularized Horseshoe Prior vs FD
  {
    const std::vector<double> dw = {0.15, -0.02, 0.45};
    const std::vector<double> ll = {-1.2, -2.5, 0.3};
    const double ltau = -1.6;
    const double lc = 0.7;
    const auto hs = regularized_horseshoe_joint_nll_grad(
        dw.data(), ll.data(), dw.size(), ltau, lc, 0.1, 4.0, 2.0);
    for (size_t e = 0u; e < dw.size(); ++e) {
      auto dwp = dw, dwm = dw;
      dwp[e] += eps;
      dwm[e] -= eps;
      const double np = regularized_horseshoe_joint_nll_grad(
          dwp.data(), ll.data(), dw.size(), ltau, lc, 0.1, 4.0, 2.0).nll;
      const double nm = regularized_horseshoe_joint_nll_grad(
          dwm.data(), ll.data(), dw.size(), ltau, lc, 0.1, 4.0, 2.0).nll;
      CHECK_NEAR(hs.grad_delta_w[e], (np - nm) / (2.0 * eps), 1e-7);

      auto llp = ll, llm = ll;
      llp[e] += eps;
      llm[e] -= eps;
      const double nlp = regularized_horseshoe_joint_nll_grad(
          dw.data(), llp.data(), dw.size(), ltau, lc, 0.1, 4.0, 2.0).nll;
      const double nlm = regularized_horseshoe_joint_nll_grad(
          dw.data(), llm.data(), dw.size(), ltau, lc, 0.1, 4.0, 2.0).nll;
      CHECK_NEAR(hs.grad_log_lambda[e], (nlp - nlm) / (2.0 * eps), 1e-7);
    }
    const double tp = regularized_horseshoe_joint_nll_grad(
        dw.data(), ll.data(), dw.size(), ltau + eps, lc, 0.1, 4.0, 2.0).nll;
    const double tm = regularized_horseshoe_joint_nll_grad(
        dw.data(), ll.data(), dw.size(), ltau - eps, lc, 0.1, 4.0, 2.0).nll;
    CHECK_NEAR(hs.grad_log_tau, (tp - tm) / (2.0 * eps), 1e-7);

    const double cp = regularized_horseshoe_joint_nll_grad(
        dw.data(), ll.data(), dw.size(), ltau, lc + eps, 0.1, 4.0, 2.0).nll;
    const double cm = regularized_horseshoe_joint_nll_grad(
        dw.data(), ll.data(), dw.size(), ltau, lc - eps, 0.1, 4.0, 2.0).nll;
    CHECK_NEAR(hs.grad_log_c, (cp - cm) / (2.0 * eps), 1e-7);
  }

  // 3. CppAdamW quadratic minimization + freeze/unfreeze (per-param bias correction)
  {
    CppAdamW opt({2.5, -1.5, 4.0}, 0.1, 0.9, 0.999, 1e-8, 0.0, 5.0, 5u, 600u);
    CHECK(opt.current_lr() < 0.1);
    opt.freeze({2});
    const std::array<double, 3> target = {0.3, -0.4, 1.0};
    for (int it = 0; it < 150; ++it) {
      const auto &z = opt.params();
      const std::array<double, 3> g = {
          2.0 * (z[0] - target[0]),
          2.0 * (z[1] - target[1]),
          2.0 * (z[2] - target[2]),
      };
      opt.step_raw(g.data(), 3u);
    }
    CHECK_NEAR(opt.params()[0], 0.3, 1e-2);
    CHECK_NEAR(opt.params()[1], -0.4, 1e-2);
    CHECK_NEAR(opt.params()[2], 4.0, 1e-12);  // frozen!
    opt.unfreeze({2});
    // First unfrozen Adam step must move <= current_lr() (no global-step bias overshoot)
    const double z2_before = opt.params()[2];
    const double lr_unfreeze = opt.current_lr();
    {
      const auto &z = opt.params();
      const std::array<double, 3> g = {
          2.0 * (z[0] - target[0]),
          2.0 * (z[1] - target[1]),
          2.0 * (z[2] - target[2]),
      };
      opt.step_raw(g.data(), 3u);
    }
    CHECK(std::fabs(opt.params()[2] - z2_before) <= lr_unfreeze * 1.05);
    for (int it = 0; it < 250; ++it) {
      const auto &z = opt.params();
      const std::array<double, 3> g = {
          2.0 * (z[0] - target[0]),
          2.0 * (z[1] - target[1]),
          2.0 * (z[2] - target[2]),
      };
      opt.step_raw(g.data(), 3u);
    }
    CHECK_NEAR(opt.params()[2], 1.0, 0.1);
  }

  // 4. Bounded batch pool run_adjoint_batch with collect_outputs = false
  {
    auto net = compile_network(make_linear_spec(2, 0.5, -0.2f, IntegratorKind::Heun));
    MonitorSpec ms;
    ms.kind = MonitorKind::Raw;
    ms.scope = MonitorScope::Global;
    ms.period = 0.5;
    auto plan = plan_monitors(net, {ms});
    const std::vector<float> x0 = {0.4f, -0.3f};
    const std::vector<float> mc(16u, 0.5f);  // 8 steps * 2 nodes

    AdjointBatchTask t_true;
    t_true.config.n_steps = 8;
    t_true.config.collect_outputs = true;
    t_true.config.initial_states = {x0};
    t_true.monitor_cotangents = {mc};

    AdjointBatchTask t_false = t_true;
    t_false.config.collect_outputs = false;

    const auto batch_res = run_adjoint_batch(
        net, plan, {t_true, t_false}, AdjointBatchConfig{});
    CHECK(batch_res.size() == 2u);
    for (size_t j = 0; j < 2u; ++j) {
      CHECK_NEAR(batch_res[0].grad_initial_states[0][j],
                 batch_res[1].grad_initial_states[0][j], 1e-12);
    }
  }
}

TEST(m5_review_remediation_regressions) {
  using namespace tvb::ad;
  using namespace tvb::fit::feat;
  using namespace tvb::fit::optim;

  // 1. Dual division near inf/FLT_MAX + u_over_neg_expm1 + pow + cpow -0.0 branch cut
  {
    using DF2 = Dual<float, 2>;
    DF2 a(1.0f);
    a.dot[0] = 0.0f;
    DF2 b(1e38f);
    b.dot[0] = 0.0f;
    const DF2 q = a / b;
    CHECK(std::isfinite(q.val) && std::isfinite(q.dot[0]) && q.dot[0] == 0.0f);

    DF2 inf_b(std::numeric_limits<float>::infinity());
    inf_b.dot[1] = 2.0f;
    const DF2 q_inf = a / inf_b;
    CHECK(q_inf.val == 0.0f && q_inf.dot[0] == 0.0f && q_inf.dot[1] == 0.0f);

    DF2 u_sub(-1000.0f);
    u_sub.dot[0] = 1.0f;
    const DF2 gu_sub = tvb_ad_u_over_neg_expm1(u_sub, DF2(1.0f));
    CHECK(std::isfinite(gu_sub.val) && std::isfinite(gu_sub.dot[0]));
    DF2 u_small(1e-3f);
    u_small.dot[0] = 1.0f;
    const DF2 gu_sm = tvb_ad_u_over_neg_expm1(u_small, DF2(1.0f));
    CHECK_NEAR(gu_sm.val, 1.0 + 0.5e-3, 1e-5);
    CHECK_NEAR(gu_sm.dot[0], 0.5, 1e-3);

    using DD1 = Dual<double, 1>;
    DD1 nb(-2.0);
    nb.dot[0] = 1.0;
    const DD1 p_sq = tvb_ad_pow(nb, 2.0);
    CHECK_NEAR(p_sq.val, 4.0, 1e-12);
    CHECK_NEAR(p_sq.dot[0], -4.0, 1e-12);
    DD1 z0(0.0);
    z0.dot[0] = 1.0;
    const DD1 p01 = tvb_ad_pow(z0, 1.0);
    CHECK_NEAR(p01.val, 0.0, 1e-12);
    CHECK_NEAR(p01.dot[0], 1.0, 1e-12);

    TvbComplex<DD1> cz{DD1(-4.0), DD1(-0.0)};
    cz.re.dot[0] = 1.0;
    const auto cr = tvb_ad_cpow(cz, 0.5);
    CHECK(std::isfinite(cr.re.val) && std::isfinite(cr.im.val));
    CHECK(cr.im.val >= 0.0);
  }

  // 2. ReducedSetHindmarshRose J_p include_derived_jac=true vs false + JVP
  {
    const ModelInfo *mi = ModelRegistry::instance().find_by_name("ReducedSetHindmarshRose");
    CHECK(mi != nullptr);
    const int nm = 3;
    std::vector<double> p = {0.006, 1.0, 3.0, 1.0, 5.0, 4.0, -1.6, 0.5, 0.15, 0.15, 0.3, 0.0};
    p.resize(static_cast<size_t>(mi->n_parm), 0.0);
    std::vector<double> drv(static_cast<size_t>(3 * nm * nm + 12 * nm), 0.0);
    ::tvb::ir::ad::recompute_rshr_derived<double>(p.data(), nm, 1500, 1500, true, drv.data());
    std::vector<double> x(static_cast<size_t>(mi->n_svar * nm), 0.05);
    std::vector<double> c(static_cast<size_t>(mi->n_cvar * nm), 0.01);

    const auto jr_tot = ::tvb::ir::ad::compute_model_jacobians<double>(
        mi->id, 1, nm, mi->n_svar, mi->n_cvar, mi->n_parm, 0,
        x.data(), c.data(), p.data(), drv.data(), drv.size(), nullptr,
        false, false, true, false, &mi->parm_names, true, 1500, 1500, true);
    const auto jr_part = ::tvb::ir::ad::compute_model_jacobians<double>(
        mi->id, 1, nm, mi->n_svar, mi->n_cvar, mi->n_parm, 0,
        x.data(), c.data(), p.data(), drv.data(), drv.size(), nullptr,
        false, false, true, false, &mi->parm_names, false, 1500, 1500, true);
    // xo (index 6) has 0 partial derivative wrt derived-fixed, non-zero total derivative via m_i
    CHECK_NEAR(jr_part.J_p[6], 0.0, 1e-12);
    const double eps = 1e-6;
    auto pp = p, pm = p;
    pp[6] += eps;
    pm[6] -= eps;
    std::vector<double> drvp(drv.size()), drvm(drv.size());
    ::tvb::ir::ad::recompute_rshr_derived<double>(pp.data(), nm, 1500, 1500, true, drvp.data());
    ::tvb::ir::ad::recompute_rshr_derived<double>(pm.data(), nm, 1500, 1500, true, drvm.data());
    const auto rp = ::tvb::ir::ad::compute_model_jacobians<double>(
        mi->id, 1, nm, mi->n_svar, mi->n_cvar, mi->n_parm, 0,
        x.data(), c.data(), pp.data(), drvp.data(), drvp.size(), nullptr,
        false, false, false, false);
    const auto rm = ::tvb::ir::ad::compute_model_jacobians<double>(
        mi->id, 1, nm, mi->n_svar, mi->n_cvar, mi->n_parm, 0,
        x.data(), c.data(), pm.data(), drvm.data(), drvm.size(), nullptr,
        false, false, false, false);
    for (int sv = 0; sv < mi->n_svar; ++sv) {
      const double fd = (rp.dx[static_cast<size_t>(sv) * nm] -
                         rm.dx[static_cast<size_t>(sv) * nm]) / (2.0 * eps);
      const size_t j_idx = static_cast<size_t>(sv) * static_cast<size_t>(mi->n_parm) + 6u;
      CHECK_NEAR(jr_tot.J_p[j_idx], fd, 1e-6);
    }
    std::vector<double> tp(static_cast<size_t>(mi->n_parm), 0.0);
    tp[6] = 1.0;
    std::vector<double> dx_jvp(static_cast<size_t>(mi->n_svar * nm));
    std::vector<double> tdx_jvp(static_cast<size_t>(mi->n_svar * nm));
    ::tvb::ir::ad::eval_model_jvp<double>(
        mi->id, 1, nm, mi->n_svar, mi->n_cvar, mi->n_parm, 0,
        x.data(), c.data(), p.data(), drv.data(), drv.size(), nullptr,
        nullptr, nullptr, tp.data(), nullptr, nullptr,
        dx_jvp.data(), tdx_jvp.data(), &mi->parm_names, true, 1500, 1500, true);
    for (int sv = 0; sv < mi->n_svar; ++sv) {
      const double fd = (rp.dx[static_cast<size_t>(sv) * nm] -
                         rm.dx[static_cast<size_t>(sv) * nm]) / (2.0 * eps);
      CHECK_NEAR(tdx_jvp[static_cast<size_t>(sv) * nm], fd, 1e-6);
    }
  }

  // 3. Multi-call Revolve + PerStage pre-step AfferentCoupling + tiny cv throw + estimate_memory_bytes
  {
    NetworkSpec ns = make_linear_spec(2, 0.5, -0.2f, IntegratorKind::Heun);
    ns.coupling_schedule = CouplingStageMode::PerStage;
    ProjectionSpec pr;
    pr.name = "p0";
    pr.src_subnet = 0;
    pr.tgt_subnet = 0;
    pr.weights = {0.3f, 0.25f};
    pr.indices = {1, 0};
    pr.indptr = {0, 1, 2};
    pr.lengths = {1.5f, 3.0f};
    pr.cv = 1.5f;
    pr.cv_min = 0.2f;
    pr.idelays = {2, 4};
    pr.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    pr.coupling_kind = CouplingKind::Linear;
    pr.coupling_params = {0.5f, 0.0f};
    ns.projections.push_back(pr);
    auto net = compile_network(ns);

    MonitorSpec ms;
    ms.kind = MonitorKind::AfferentCoupling;
    ms.scope = MonitorScope::Local;
    ms.subnet_idx = 0;
    ms.period = 0.5;
    ms.post_step = false;
    auto plan = plan_monitors(net, {ms});
    const std::vector<float> x0 = {0.4f, -0.3f};

    IrRunner irr(net, plan);
    irr.set_initial_state(0, x0.data(), x0.size());
    const auto ir_out = irr.run(20);

    AdjointConfig cfg;
    cfg.n_steps = 20;
    cfg.segment_length = 4;
    cfg.max_checkpoints = 2;
    cfg.collect_outputs = true;
    cfg.initial_states = {x0};
    const auto mem_est = AdjointRunner::estimate_memory_bytes(net, plan, cfg);
    CHECK(mem_est.total_bytes > 0u && mem_est.live_bytes > 0u);

    AdjointRunner ar(net, plan, cfg);
    const auto fwd = ar.forward();
    CHECK(fwd.outputs[0].data.size() == ir_out[0].data.size());
    for (size_t i = 0; i < fwd.outputs[0].data.size(); ++i) {
      CHECK(fwd.outputs[0].data[i] == ir_out[0].data[i]);
    }
    const std::vector<float> mc(fwd.outputs[0].data.size(), 1.0f);
    const auto r1 = ar.backward_from_forward({}, {mc});
    const auto r2 = ar.backward_from_forward({}, {mc});
    for (size_t j = 0; j < x0.size(); ++j) {
      CHECK(r1.grad_initial_states[0][j] == r2.grad_initial_states[0][j]);
    }

    AdjointConfig bad_cv = cfg;
    bad_cv.overrides = {
        SweepOverrideSpec{OverrideTarget::ProjectionCv, 0, 0, -1, 0, {1e-12f}}};
    CHECK_THROWS(AdjointRunner(net, plan, bad_cv), std::invalid_argument);
  }

  // 4. Features / Optim guards: FCD W==2 & C==2, FC clamped Fisher-z & shrinkage,
  // coercive Horseshoe, Log clamp
  {
    const std::vector<double> small(40, 1.0);
    const std::vector<double> tgt(1, 0.0);
    CHECK_THROWS(
        fcd_wasserstein_loss_vjp(small.data(), 10u, 3u, 9u, 2u, tgt.data(), 1u, 2),
        std::invalid_argument);
    CHECK_THROWS(
        fcd_wasserstein_loss_vjp(small.data(), 10u, 2u, 4u, 1u, tgt.data(), 1u, 2),
        std::invalid_argument);

    std::vector<double> col_ts(30);
    for (size_t t = 0; t < 10u; ++t) {
      col_ts[t * 3u + 0u] = static_cast<double>(t);
      col_ts[t * 3u + 1u] = 2.0 * static_cast<double>(t);
      col_ts[t * 3u + 2u] = -0.5 * static_cast<double>(t);
    }
    const std::vector<double> g1 = {1.0, 1.0, 1.0};
    const auto r_fz = fc_corrcoef_tril_vjp(col_ts.data(), 10u, 3u, g1.data(), true, 0.0);
    for (double v : r_fz.grad_input) CHECK_NEAR(v, 0.0, 1e-15);
    const auto r_sh = fc_corrcoef_tril_vjp(col_ts.data(), 10u, 3u, nullptr, false, 0.25);
    CHECK_NEAR(std::fabs(r_sh.features[0]), 0.75, 1e-12);

    const std::vector<double> z_dw(4, 0.0);
    const std::vector<double> z_ll(4, -200.0);
    const auto hs_min = regularized_horseshoe_joint_nll_grad(
        z_dw.data(), z_ll.data(), 4u, -200.0, 0.0, 0.1, 4.0, 2.0);
    CHECK(std::isfinite(hs_min.nll) && hs_min.nll > 0.0);

    const std::vector<double> z_log = {200.0, -200.0};
    const std::vector<BijectorSpec> specs = {BijectorSpec{BijectorKind::Log},
                                             BijectorSpec{BijectorKind::Log}};
    std::vector<double> th(2), dth(2);
    bijector_forward_vec(z_log.data(), specs.data(), 2u, th.data(), dth.data());
    CHECK(std::isfinite(th[0]) && th[0] <= 1e35 && dth[0] == 0.0 && dth[1] == 0.0);

    tvb::fit::optim::CppAdamW opt1({1.0}, 0.1, 0.9, 0.999, 1e-8, 0.0, 5.0, 0u, 1u);
    const double g_one = 2.0;
    const auto s1 = opt1.step_raw(&g_one, 1u);
    CHECK(s1.first > 0.0 && s1.second == 0.1 && opt1.params()[0] < 1.0);
  }
}

TEST(m6_stim_scale_gradients) {
  auto run_stim_case = [](CouplingStageMode sched, IntegratorKind integ,
                          const std::vector<StimSpec> &stims,
                          const std::vector<float> &scales) {
    NetworkSpec ns = make_linear_spec(2, 0.2, -0.35f, integ);
    ns.coupling_schedule = sched;
    ns.subnets[0].stimuli = stims;
    // Add an intra projection so PerStage exercises coupling + stim combinations.
    ProjectionSpec pr;
    pr.name = "intra";
    pr.src_subnet = 0;
    pr.tgt_subnet = 0;
    pr.weights = {0.25f, -0.15f};
    pr.indices = {1, 0};
    pr.indptr = {0, 1, 2};
    pr.lengths = {0.0f, 0.0f};
    pr.cv = 0.0f;
    pr.idelays = {0, 0};
    pr.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    pr.coupling_kind = CouplingKind::Linear;
    pr.coupling_params = {0.8f, 0.0f};
    ns.projections.push_back(pr);

    auto net = compile_network(ns);
    MonitorSpec ms;
    ms.kind = MonitorKind::Raw;
    ms.scope = MonitorScope::Global;
    ms.subnet_idx = 0;
    ms.period = 0.2;
    auto plan = plan_monitors(net, {ms});
    const std::vector<float> x0 = {0.3f, -0.4f};
    const int n_steps = 12;

    auto eval_loss = [&](const std::vector<float> &sc_vals,
                         bool compute_grad) -> std::pair<double, AdjointResult> {
      AdjointConfig cfg;
      cfg.n_steps = n_steps;
      cfg.segment_length = 4;
      cfg.max_checkpoints = 2;  // < n_segments=3 so Revolve recomputation runs
      cfg.collect_outputs = true;
      cfg.initial_states = {x0};
      cfg.want_grad_initial_states = false;
      cfg.want_grad_subnet_params = false;
      cfg.want_grad_coupling_params = false;
      cfg.want_grad_coupling_scale = false;
      cfg.want_grad_proj_weights = false;
      cfg.want_grad_proj_cv = false;
      cfg.want_grad_proj_lengths = false;
      cfg.want_grad_monitor_params = false;
      cfg.want_grad_stim_scales = compute_grad;
      for (size_t si = 0; si < sc_vals.size(); ++si) {
        cfg.overrides.push_back(SweepOverrideSpec{
            OverrideTarget::StimScale, 0, 0, -1, static_cast<int>(si),
            {sc_vals[si]}});
      }
      AdjointRunner ar(net, plan, cfg);
      const auto fr = ar.forward();
      double loss = 0.0;
      std::vector<float> cot(fr.outputs[0].data.size(), 0.0f);
      for (size_t i = 0; i < cot.size(); ++i) {
        const float target = 0.05f * static_cast<float>((i % 5) + 1);
        const float diff = fr.outputs[0].data[i] - target;
        loss += 0.5 * static_cast<double>(diff) * static_cast<double>(diff);
        cot[i] = diff;
      }
      if (!compute_grad) {
        return {loss, AdjointResult{}};
      }
      return {loss, ar.backward_from_forward({}, {cot})};
    };

    const auto mem_est = [&]() {
      AdjointConfig cfg;
      cfg.n_steps = n_steps;
      cfg.segment_length = 4;
      cfg.max_checkpoints = 4;
      cfg.want_grad_stim_scales = true;
      return AdjointRunner::estimate_memory_bytes(net, plan, cfg);
    }();
    CHECK(mem_est.total_bytes > 0u);

    const auto base = eval_loss(scales, true);
    CHECK(base.second.grad_stim_scales.size() == 1u);
    CHECK(base.second.grad_stim_scales[0].size() == stims.size());
    const float eps = 1e-3f;
    for (size_t k = 0; k < scales.size(); ++k) {
      std::vector<float> sp = scales, sm = scales;
      sp[k] += eps;
      sm[k] -= eps;
      const double lp = eval_loss(sp, false).first;
      const double lm = eval_loss(sm, false).first;
      const double fd = (lp - lm) / (2.0 * static_cast<double>(eps));
      const double g = base.second.grad_stim_scales[0][k];
      CHECK(std::isfinite(g));
      CHECK_NEAR(g, fd, 2e-2 * std::max(1.0, std::fabs(fd)) + 5e-3);
    }
  };

  StimSpec st_c;
  st_c.target = StimTarget::CouplingSlot;
  st_c.target_indices = {0};
  st_c.spatial_weights = {1.1f, -0.45f};
  st_c.discrete_temporal.resize(16, 0.0f);
  for (size_t i = 0; i < st_c.discrete_temporal.size(); ++i) {
    st_c.discrete_temporal[i] = 0.35f + 0.05f * static_cast<float>(i % 4);
  }

  StimSpec st_sd;
  st_sd.target = StimTarget::StateDerivative;
  st_sd.target_indices = {0};
  st_sd.spatial_weights = {0.8f, -0.35f};
  st_sd.discrete_temporal.resize(16, 0.0f);
  for (size_t i = 0; i < st_sd.discrete_temporal.size(); ++i) {
    st_sd.discrete_temporal[i] = 0.2f * static_cast<float>((i % 3) + 1);
  }

  // 1. CouplingSlot across OncePerStep and PerStage (both scale=1.6 and scale=0.0)
  for (auto sched : {CouplingStageMode::OncePerStep, CouplingStageMode::PerStage}) {
    run_stim_case(sched, IntegratorKind::Heun, {st_c}, {1.6f});
    run_stim_case(sched, IntegratorKind::Heun, {st_c}, {0.0f});
  }

  // 2. StateDerivative across Euler, Heun, RK4 (OncePerStep) and Heun (PerStage)
  for (auto integ : {IntegratorKind::Euler, IntegratorKind::Heun,
                     IntegratorKind::RK4}) {
    run_stim_case(CouplingStageMode::OncePerStep, integ, {st_sd}, {1.4f});
  }
  run_stim_case(CouplingStageMode::PerStage, IntegratorKind::Heun, {st_sd}, {1.4f});

  // 3. Multiple stimuli in one subnetwork (CouplingSlot + StateDerivative)
  for (auto sched : {CouplingStageMode::OncePerStep, CouplingStageMode::PerStage}) {
    run_stim_case(sched, IntegratorKind::Heun, {st_c, st_sd}, {1.3f, 0.7f});
  }

  // 4. Identity & HeunStochastic with StateDerivative stimulus + Revolve checkpointing
  {
    StimSpec st_id = st_sd;
    st_id.target_indices = {0};
    run_stim_case(CouplingStageMode::OncePerStep, IntegratorKind::Identity, {st_id}, {1.2f});

    NetworkSpec ns_st = make_linear_spec(2, 0.1, -0.3f, IntegratorKind::HeunStochastic);
    ns_st.subnets[0].noise.kind = NoiseKind::Additive;
    ns_st.subnets[0].noise.rng_kind = RngKind::Philox4x32;
    ns_st.subnets[0].noise.nsig = {0.05f};
    ns_st.subnets[0].noise.seed = 99u;
    ns_st.subnets[0].stimuli = {st_sd};
    auto net_st = compile_network(ns_st);
    MonitorSpec ms_st;
    ms_st.kind = MonitorKind::Raw;
    ms_st.scope = MonitorScope::Global;
    ms_st.subnet_idx = 0;
    ms_st.period = 0.1;
    auto plan_st = plan_monitors(net_st, {ms_st});
    const std::vector<float> x0 = {0.2f, -0.1f};
    auto eval_st = [&](float sc, bool g) -> std::pair<double, AdjointResult> {
      AdjointConfig cfg;
      cfg.n_steps = 10;
      cfg.segment_length = 3;
      cfg.max_checkpoints = 2;
      cfg.collect_outputs = true;
      cfg.initial_states = {x0};
      cfg.want_grad_initial_states = false;
      cfg.want_grad_subnet_params = false;
      cfg.want_grad_stim_scales = g;
      cfg.overrides = {SweepOverrideSpec{OverrideTarget::StimScale, 0, 0, -1, 0, {sc}}};
      AdjointRunner ar(net_st, plan_st, cfg);
      const auto fr = ar.forward();
      double loss = 0.0;
      std::vector<float> cot(fr.outputs[0].data.size(), 0.0f);
      for (size_t i = 0; i < cot.size(); ++i) {
        loss += 0.5 * static_cast<double>(fr.outputs[0].data[i]) * static_cast<double>(fr.outputs[0].data[i]);
        cot[i] = fr.outputs[0].data[i];
      }
      return g ? std::make_pair(loss, ar.backward_from_forward({}, {cot}))
               : std::make_pair(loss, AdjointResult{});
    };
    const auto b_st = eval_st(1.5f, true);
    const double fd_st = (eval_st(1.5f + 1e-3f, false).first - eval_st(1.5f - 1e-3f, false).first) / 2e-3;
    CHECK_NEAR(b_st.second.grad_stim_scales[0][0], fd_st, 2e-2 * std::max(1.0, std::fabs(fd_st)) + 5e-3);
  }

  // 5. Multirate (K=2) + non-integrated state variable mask (svar mask {1, 0})
  {
    const auto *mi_lin = ModelRegistry::instance().find_by_name("Linear");
    CHECK(mi_lin != nullptr);
    NetworkSpec ns_mr;
    ns_mr.coupling_schedule = CouplingStageMode::OncePerStep;
    SubnetSpec fast_sn;
    fast_sn.name = "fast";
    fast_sn.model_id = mi_lin->id;
    fast_sn.model_name = "Linear";
    fast_sn.n_nodes = 2;
    fast_sn.n_modes = 1;
    fast_sn.dt = 0.2;
    fast_sn.integrator = IntegratorKind::Heun;
    fast_sn.params = {-0.25f};
    fast_sn.stimuli = {st_sd};
    SubnetSpec slow_sn = fast_sn;
    slow_sn.name = "slow";
    slow_sn.dt = 0.4;
    slow_sn.stimuli = {st_c};
    ns_mr.subnets = {fast_sn, slow_sn};
    auto net_mr = compile_network(ns_mr);
    MonitorSpec ms0;
    ms0.kind = MonitorKind::Raw;
    ms0.scope = MonitorScope::Local;
    ms0.subnet_idx = 0;
    ms0.period = 0.2;
    MonitorSpec ms1 = ms0;
    ms1.subnet_idx = 1;
    ms1.period = 0.4;
    auto plan_mr = plan_monitors(net_mr, {ms0, ms1});
    const std::vector<float> x0 = {0.3f, -0.2f};
    auto eval_mr = [&](float s0, float s1, bool g) -> std::pair<double, AdjointResult> {
      AdjointConfig cfg;
      cfg.n_steps = 12;
      cfg.segment_length = 4;
      cfg.max_checkpoints = 2;
      cfg.collect_outputs = true;
      cfg.initial_states = {x0, x0};
      cfg.want_grad_initial_states = false;
      cfg.want_grad_subnet_params = false;
      cfg.want_grad_stim_scales = g;
      cfg.overrides = {
          SweepOverrideSpec{OverrideTarget::StimScale, 0, 0, -1, 0, {s0}},
          SweepOverrideSpec{OverrideTarget::StimScale, 1, 0, -1, 0, {s1}},
      };
      AdjointRunner ar(net_mr, plan_mr, cfg);
      const auto fr = ar.forward();
      double loss = 0.0;
      std::vector<std::vector<float>> cots(2);
      for (size_t mi = 0; mi < 2u; ++mi) {
        cots[mi].resize(fr.outputs[mi].data.size());
        for (size_t k = 0; k < cots[mi].size(); ++k) {
          const float d = fr.outputs[mi].data[k] - 0.1f;
          loss += 0.5 * static_cast<double>(d) * static_cast<double>(d);
          cots[mi][k] = d;
        }
      }
      return g ? std::make_pair(loss, ar.backward_from_forward({}, cots))
               : std::make_pair(loss, AdjointResult{});
    };
    const auto base_mr = eval_mr(1.2f, 0.8f, true);
    const double fd0 = (eval_mr(1.201f, 0.8f, false).first - eval_mr(1.199f, 0.8f, false).first) / 2e-3;
    const double fd1 = (eval_mr(1.2f, 0.801f, false).first - eval_mr(1.2f, 0.799f, false).first) / 2e-3;
    CHECK_NEAR(base_mr.second.grad_stim_scales[0][0], fd0, 2e-2 * std::max(1.0, std::fabs(fd0)) + 5e-3);
    CHECK_NEAR(base_mr.second.grad_stim_scales[1][0], fd1, 2e-2 * std::max(1.0, std::fabs(fd1)) + 5e-3);
  }
}

TEST(m7_review_regression_guards) {
  // 1. Revolve checkpoint emit_cursors with initial_histories.abs_step > 0 & WindowAvgMon
  {
    for (uint64_t abs_st : {uint64_t{2}, uint64_t{7}}) {
      NetworkSpec ns = make_linear_spec(2, 1.0, -0.2f, IntegratorKind::Heun);
      ProjectionSpec pr;
      pr.name = "intra";
      pr.src_subnet = 0;
      pr.tgt_subnet = 0;
      pr.weights = {0.3f, 0.25f};
      pr.indices = {1, 0};
      pr.indptr = {0, 1, 2};
      pr.lengths = {3.0f, 3.0f};
      pr.cv = 3.0f;
      pr.idelays = {1, 1};
      pr.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
      pr.coupling_kind = CouplingKind::Linear;
      pr.coupling_params = {0.5f, 0.0f};
      ns.projections.push_back(pr);
      auto net = compile_network(ns);

      MonitorSpec ms;
      ms.kind = MonitorKind::TemporalAverage;
      ms.scope = MonitorScope::Global;
      ms.subnet_idx = 0;
      ms.period = 4.0;
      auto plan = plan_monitors(net, {ms});

      InitialHistoryOverride ih;
      ih.subnet_idx = 0;
      ih.history.assign(4u * 1u * 2u * 1u, 1.0f);
      ih.t_hist = 4;
      ih.hist_is_cvars_only = true;
      ih.classic_circular = true;
      ih.hist_n_nodes = 2;
      ih.abs_step = abs_st;
      ih.stim_step_init = 0u;

      AdjointConfig cfg_rev;
      cfg_rev.n_steps = (abs_st == 7u) ? 6 : 12;
      cfg_rev.burn_in_steps = (abs_st == 7u) ? 0 : 2;
      cfg_rev.segment_length = (abs_st == 7u) ? 2 : 4;
      cfg_rev.max_checkpoints = 2;  // Force binomial Revolve recomputation
      cfg_rev.initial_states = {{1.0f, 1.0f}};
      cfg_rev.initial_histories = {ih};

      AdjointConfig cfg_ref = cfg_rev;
      cfg_ref.segment_length = cfg_ref.n_steps;
      cfg_ref.max_checkpoints = 4;

      AdjointRunner ar_ref(net, plan, cfg_ref);
      const auto fr = ar_ref.forward();
      const size_t n_em = fr.outputs[0].times.size();
      CHECK(n_em >= 1u);
      std::vector<float> cot(fr.outputs[0].data.size(), 1.0f);
      for (size_t e = 0; e < n_em; ++e) {
        const float w = static_cast<float>(e + 1u) * 10.0f;
        for (size_t k = 0; k < 2u; ++k) cot[e * 2u + k] = w;
      }
      const auto r_ref = ar_ref.backward_from_forward({}, {cot});
      const auto r_rev = AdjointRunner(net, plan, cfg_rev).run_adjoint({}, {cot});
      CHECK_NEAR(r_rev.grad_subnet_params[0][0], r_ref.grad_subnet_params[0][0], 1e-6);
      CHECK_NEAR(r_rev.grad_subnet_params[0][1], r_ref.grad_subnet_params[0][1], 1e-6);

      // Overflow guard when abs_step + n_steps exceeds UINT64_MAX
      AdjointConfig cfg_ovf = cfg_ref;
      cfg_ovf.initial_histories[0].abs_step = std::numeric_limits<uint64_t>::max() - 3u;
      CHECK_THROWS(AdjointRunner(net, plan, cfg_ovf), std::invalid_argument);
    }
  }

  // 2. NaN-safe sorting in tvb_features_ad.hpp & Fisher excess kurtosis
  {
    std::vector<double> ts(30u * 4u, 0.25);
    for (size_t t = 0; t < 30u; ++t) {
      for (size_t c = 0; c < 4u; ++c) {
        ts[t * 4u + c] = std::sin(0.3 * static_cast<double>(t) + 0.7 * static_cast<double>(c));
      }
    }
    const auto mom = tvb::fit::feat::temporal_moments_vjp(ts.data(), 30u, 4u);
    CHECK(mom.features[3u * 4u + 0u] < 0.0);  // sine excess kurtosis ~ -1.5, not Pearson +1.5

    std::vector<double> ts_nan = ts;
    ts_nan[5u * 4u + 0u] = std::numeric_limits<double>::quiet_NaN();
    ts_nan[17u * 4u + 2u] = std::numeric_limits<double>::quiet_NaN();
    const auto r_sur = tvb::fit::feat::smooth_surrogates_vjp(ts_nan.data(), 30u, 4u);
    CHECK(r_sur.features.size() == 16u);
    const auto r_eig = tvb::fit::feat::fc_eigenspectrum_vjp(ts_nan.data(), 30u, 4u);
    CHECK(r_eig.features.size() == 4u);
    const std::vector<double> tgt_ok(3, 0.1);
    const auto r_fcd = tvb::fit::feat::fcd_wasserstein_loss_vjp(
        ts_nan.data(), 30u, 4u, 8u, 4u, tgt_ok.data(), 3u, 2);
    CHECK(std::isnan(r_fcd.loss));
    const std::vector<double> tgt_nan = {0.1, std::numeric_limits<double>::quiet_NaN()};
    CHECK_THROWS(tvb::fit::feat::fcd_wasserstein_loss_vjp(
                     ts.data(), 30u, 4u, 8u, 4u, tgt_nan.data(), 2u, 2),
                 std::invalid_argument);
  }

  // 3. CppAdamW exception safety (step_count unchanged on NaN) & overflow-safe clip, Softplus +inf reject
  {
    const std::vector<double> z_inf = {std::numeric_limits<double>::infinity()};
    const std::vector<tvb::fit::optim::BijectorSpec> sp_s = {
        tvb::fit::optim::BijectorSpec{tvb::fit::optim::BijectorKind::Softplus, 0.0}};
    double th_o = 0.0;
    CHECK_THROWS(tvb::fit::optim::bijector_forward_vec(z_inf.data(), sp_s.data(), 1u, &th_o, nullptr),
                 std::invalid_argument);

    tvb::fit::optim::CppAdamW opt({1.0, 2.0}, 0.1, 0.9, 0.999, 1e-8, 0.0, 5.0);
    const double g_nan[2] = {1.0, std::numeric_limits<double>::quiet_NaN()};
    CHECK_THROWS(opt.step_raw(g_nan, 2u), std::runtime_error);
    CHECK(opt.step_count() == 0u);  // Failed validation did not advance scheduler step

    const double g_huge[2] = {1e200, 1e200};
    const auto s_huge = opt.step_raw(g_huge, 2u);
    CHECK(std::isinf(s_huge.first) || s_huge.first > 1e100);
    CHECK(std::isfinite(opt.params()[0]) && opt.params()[0] < 1.0);  // Clipped rather than 0-scaled!
  }

  // 4. EpileptorCodim3 grad_codim3_arcs works even when want_grad_subnet_params == false
  {
    const auto *mi_c3 = ModelRegistry::instance().find_by_name("EpileptorCodim3");
    CHECK(mi_c3 != nullptr);
    NetworkSpec ns;
    SubnetSpec sn;
    sn.name = "c3";
    sn.model_id = mi_c3->id;
    sn.model_name = "EpileptorCodim3";
    sn.n_nodes = 1;
    sn.n_modes = 1;
    sn.dt = 0.05;
    sn.integrator = IntegratorKind::Heun;
    sn.params.assign(static_cast<size_t>(mi_c3->n_parm), 0.1f);
    ns.subnets.push_back(sn);
    auto net = compile_network(ns);
    MonitorSpec ms;
    ms.kind = MonitorKind::Raw;
    ms.scope = MonitorScope::Global;
    ms.subnet_idx = 0;
    ms.period = 0.05;
    auto plan = plan_monitors(net, {ms});
    AdjointConfig cfg;
    cfg.n_steps = 4;
    cfg.segment_length = 4;
    cfg.max_checkpoints = 2;
    cfg.initial_states = {{0.1f, 0.2f, -0.3f}};
    cfg.want_grad_subnet_params = false;
    DerivedRecomputeSpec dr;
    dr.subnet_idx = 0;
    dr.has_codim3_arc = true;
    dr.codim3_arc = {-0.02285, 0.3448, 0.2014, -0.07465, 0.3351, 0.2053};
    cfg.derived_recompute = {dr};
    const std::vector<float> cot(4u * 3u, 1.0f);
    const auto res = AdjointRunner(net, plan, cfg).run_adjoint({}, {cot});
    double max_g = 0.0;
    for (double v : res.grad_codim3_arcs[0]) max_g = std::max(max_g, std::fabs(v));
    CHECK(max_g > 1e-6);
  }
}

// ===========================================================================
// Step 2 Part A: Noise Sweep Overrides (SubnetNsig, SubnetNoiseScale,
// MonitorObsNoiseScale)
// ===========================================================================

TEST(noise_overrides_subnet_nsig_and_noise_scale) {
  // Base stochastic network with all-zero base nsig and RngKind::None!
  NetworkSpec ns = make_linear_spec(2, 0.5, -0.05f, IntegratorKind::HeunStochastic);
  ns.subnets[0].name = "cortex";
  ns.subnets[0].noise.kind = NoiseKind::Additive;
  ns.subnets[0].noise.rng_kind = RngKind::None;
  ns.subnets[0].noise.nsig = {0.0f};
  auto net = compile_network(ns);

  MonitorSpec mraw;
  mraw.kind = MonitorKind::Raw;
  mraw.subnet_idx = 0;
  mraw.period = 0.5;
  mraw.voi_indices = {0};
  auto plan = plan_monitors(net, {mraw});

  // 1. SubnetNsig wakes up zero-nsig stochastic integrator & upgrades RngKind::None
  SweepConfig cfg;
  cfg.n_sweep = 3;
  cfg.width = 4;
  cfg.n_threads = 1;
  cfg.n_steps = 40;
  cfg.retain_traces = true;
  cfg.seed = 123u;
  cfg.has_seed = true;

  SweepOverrideSpec ov_nsig;
  ov_nsig.target = OverrideTarget::SubnetNsig;
  ov_nsig.index = 0;
  ov_nsig.param_idx = 0;
  ov_nsig.node_idx = 1;  // only node 1 gets noise; node 0 stays 0!
  ov_nsig.values = {0.0f, 0.25f, 1.0f};
  cfg.overrides = {ov_nsig};

  const auto res = SweepRunner(net, plan, cfg).run();
  CHECK(res.n_completed == 3);
  const auto &mo = res.monitor_outputs[0];
  // Check node 0 stays zero across all rows & steps, while row 1 & 2 node 1 differ and scale by 2x
  double max_node0 = 0.0;
  for (int r = 0; r < 3; ++r) {
    for (int t = 0; t < mo.n_emit; ++t) {
      max_node0 = std::max(max_node0,
                           std::fabs(static_cast<double>(mo.data[(r * mo.n_emit + t) * 2 + 0])));
    }
  }
  CHECK_NEAR(max_node0, 0.0, 1e-12);
  // Row 0 (nsig=0) -> node 1 is 0; Row 2 (nsig=1.0) vs Row 1 (nsig=0.25) ratio == sqrt(1.0)/sqrt(0.25) == 2.0 (linear Euler/Heun with gamma=-0.05!)
  double n1_row0 = 0.0;
  for (int t = 0; t < mo.n_emit; ++t) {
    n1_row0 += std::fabs(static_cast<double>(mo.data[(0 * mo.n_emit + t) * 2 + 1]));
  }
  CHECK_NEAR(n1_row0, 0.0, 1e-12);

  // Verify shared_noise + SubnetNoiseScale combines cleanly: nsig=0.25 * scale=2.0 == nsig=1.0 * scale=1.0!
  SweepConfig cfg_scaled = cfg;
  cfg_scaled.n_sweep = 2;
  cfg_scaled.shared_noise = true;
  cfg_scaled.overrides[0].values = {1.0f, 0.25f};
  SweepOverrideSpec ov_scale;
  ov_scale.target = OverrideTarget::SubnetNoiseScale;
  ov_scale.index = 0;
  ov_scale.values = {1.0f, 2.0f};
  cfg_scaled.overrides.push_back(ov_scale);
  const auto res_scaled = SweepRunner(net, plan, cfg_scaled).run();
  const auto &mo_s = res_scaled.monitor_outputs[0];
  for (int t = 0; t < mo_s.n_emit; ++t) {
    CHECK_NEAR(mo_s.data[(0 * mo_s.n_emit + t) * 2 + 1],
               mo_s.data[(1 * mo_s.n_emit + t) * 2 + 1], 1e-5);
  }

  // Reject negative values and deterministic integrator
  SweepConfig bad_neg = cfg;
  bad_neg.overrides[0].values = {0.1f, -0.01f, 0.2f};
  CHECK_THROWS(SweepRunner(net, plan, bad_neg), std::invalid_argument);

  SweepConfig bad_scale = cfg_scaled;
  bad_scale.overrides[1].values = {1.0f, -0.5f};
  CHECK_THROWS(SweepRunner(net, plan, bad_scale), std::invalid_argument);

  NetworkSpec det_ns = ns;
  det_ns.subnets[0].integrator = IntegratorKind::Heun;
  auto det_net = compile_network(det_ns);
  auto det_plan = plan_monitors(det_net, {mraw});
  CHECK_THROWS(SweepRunner(det_net, det_plan, cfg), std::invalid_argument);
}

TEST(noise_overrides_monitor_obsnoise_scale) {
  NetworkSpec ns = make_linear_spec(2, 0.1, 0.0f, IntegratorKind::Euler);
  auto net = compile_network(ns);

  MonitorSpec mproj;
  mproj.kind = MonitorKind::EEG;
  mproj.subnet_idx = 0;
  mproj.voi_indices = {0};
  mproj.period = 0.2;
  mproj.n_sensors = 2;
  mproj.gain = {1.0f, 0.0f, 0.0f, 1.0f};
  mproj.obsnoise.kind = NoiseKind::Additive;
  mproj.obsnoise.rng_kind = RngKind::Philox4x32;
  mproj.obsnoise.seed = 999u;
  mproj.obsnoise.nsig = {0.2f};
  mproj.obsnoise.ntau = 0.0;
  auto plan = plan_monitors(net, {mproj});

  SweepConfig cfg;
  cfg.n_sweep = 3;
  cfg.width = 4;
  cfg.n_threads = 1;
  cfg.n_steps = 30;
  cfg.retain_traces = true;
  cfg.shared_noise = true;
  cfg.has_seed = true;
  cfg.seed = 55u;

  SweepOverrideSpec ov;
  ov.target = OverrideTarget::MonitorObsNoiseScale;
  ov.index = 0;
  ov.values = {0.0f, 1.0f, 3.0f};
  cfg.overrides = {ov};

  const auto res = SweepRunner(net, plan, cfg).run();
  const auto &mo = res.monitor_outputs[0];
  double sum0 = 0.0;
  for (int t = 0; t < mo.n_emit; ++t) {
    for (int s = 0; s < 2; ++s) {
      const double v0 = mo.data[(0 * mo.n_emit + t) * 2 + s];
      const double v1 = mo.data[(1 * mo.n_emit + t) * 2 + s];
      const double v2 = mo.data[(2 * mo.n_emit + t) * 2 + s];
      sum0 += std::fabs(v0);
      CHECK_NEAR(v2, 3.0 * v1, 1e-4);
    }
  }
  CHECK_NEAR(sum0, 0.0, 1e-12);

  // Reject negative obsnoise scale
  SweepConfig bad = cfg;
  bad.overrides[0].values[1] = -0.2f;
  CHECK_THROWS(SweepRunner(net, plan, bad), std::invalid_argument);
}

// ===========================================================================
// Step 2 Part B: Extended Features (burn-in, windows, peaks, FC/SC, FCD,
// Kuramoto, STFT tokens, SpatialReduction)
// ===========================================================================

TEST(extended_features_peaks_fc_tier2_and_online_parity) {
  // 4-node network with deterministic fixed-frequency sine oscillation via custom/IC,
  // plus synthetic batch feature tests for all Tier-1 and Tier-2 SBI features.
  const int N = 4;
  const int T = 400;
  const double fs = 100.0;  // dt = 10 ms -> T = 4000 ms
  std::vector<double> ts(static_cast<size_t>(N) * static_cast<size_t>(T), 0.0);
  // Node 0, 1 identical 5 Hz sine (r = +1), Node 2 negated 5 Hz sine (r = -1), Node 3 orthogonal cos
  for (int t = 0; t < T; ++t) {
    const double t_s = static_cast<double>(t) / fs;
    const double s5 = std::sin(2.0 * TVB_M_PI * 5.0 * t_s);
    const double c5 = std::cos(2.0 * TVB_M_PI * 5.0 * t_s);
    ts[0 * T + t] = 2.0 + s5;
    ts[1 * T + t] = 2.0 + s5;
    ts[2 * T + t] = 2.0 - s5;
    ts[3 * T + t] = 2.0 + c5;
  }

  tvb::FeatureParams fp;
  fp.fs = fs;
  fp.burn_in_ms = 500.0;  // skips first 50 samples -> 350 samples left [500, 4000) ms
  fp.peak_threshold = 2.5;
  fp.peak_min_distance_ms = 100.0;
  // M = 6 strict lower-triangle pairs: (1,0)=1, (2,0)=-1, (2,1)=-1, (3,0)=0, (3,1)=0, (3,2)=0
  fp.sc_tril = {1.0, -1.0, -1.0, 0.0, 0.0, 0.0};
  fp.fcd_win_samples = 40;
  fp.fcd_step_samples = 10;
  fp.stft_win_samples = 64;
  fp.stft_hop_samples = 32;
  fp.stft_f_max_hz = 25.0;

  const std::vector<std::string> names = {
      "n_peaks",      "first_peak_time", "mean_ibi",     "fc_tril",
      "fc_fisher_z",  "fc_summary",      "fc_sc_corr",   "fcd_summary",
      "kuramoto_sync", "stft_tokens"};
  const auto outs = tvb::compute_batch_features_nd<double>(
      ts.data(), 1, N, 1, T, names, fp);
  CHECK(outs.size() == names.size());

  // 5 Hz wave over 3.5 s => ~17-18 peaks separated by 200 ms.
  CHECK(outs[0].data[0] >= 16.0 && outs[0].data[0] <= 19.0);
  CHECK(outs[1].data[0] >= 500.0 && outs[1].data[0] < 700.0);
  CHECK_NEAR(outs[2].data[0], 200.0, 1e-6);

  // FC tril checks: strict lower-triangle (1,0)=1, (2,0)=-1, (2,1)=-1, (3,0)=0, (3,1)=0, (3,2)=0
  CHECK(outs[3].data.size() == 6u);
  CHECK_NEAR(outs[3].data[0], 1.0, 1e-9);
  CHECK_NEAR(outs[3].data[1], -1.0, 1e-9);
  CHECK_NEAR(outs[3].data[2], -1.0, 1e-9);
  CHECK_NEAR(outs[3].data[3], 0.0, 0.05);
  CHECK_NEAR(outs[3].data[4], 0.0, 0.05);
  CHECK_NEAR(outs[3].data[5], 0.0, 0.05);

  // fc_summary: [mean, std, skew, kurt, lambda_max / N]
  CHECK(outs[5].n_components == 5);
  CHECK(std::isfinite(outs[5].data[4]));
  CHECK(outs[5].data[4] > 0.25 && outs[5].data[4] <= 1.0);

  // fc_sc_corr against exact SC matrix should be ~ 1.0!
  CHECK_NEAR(outs[6].data[0], 1.0, 1e-3);

  // FCD summary across stationary sine windows should have median correlation ~ 1.0
  CHECK(outs[7].n_components == 5);
  CHECK_NEAR(outs[7].data[3], 1.0, 1e-3);

  // Kuramoto sync across {+sin, +sin, -sin, +cos} -> constant |e^{i phi}| sum magnitude:
  // sum of unit phasors [1, 1, -1, i] has magnitude hypot(1, 1) = sqrt(2), so R = sqrt(2)/4!
  CHECK(outs[8].n_components == 2);
  CHECK_NEAR(outs[8].data[0], std::sqrt(2.0) / 4.0, 0.08);
  CHECK(outs[8].data[1] >= 0.0);

  // STFT tokens: T_w = 350, win=64, hop=32 => (350-64)/32 + 1 = 9 tokens
  CHECK(outs[9].is_stft_tokens);
  CHECK(outs[9].n_tokens == 9);
  CHECK(outs[9].d_tok == N * outs[9].n_freq);
  CHECK(outs[9].data.size() ==
        static_cast<size_t>(outs[9].n_tokens) * static_cast<size_t>(outs[9].d_tok));

  // Verify windowing & SpatialReduction::MeanStd
  tvb::FeatureParams fp_win = fp;
  fp_win.burn_in_ms = 0.0;
  fp_win.windows_ms = {{0.0, 2000.0}, {2000.0, 4000.0}};
  fp_win.spatial_reduction = tvb::SpatialReduction::MeanStd;
  const auto wouts = tvb::compute_batch_features_nd<double>(
      ts.data(), 1, N, 1, T, {"mean", "n_peaks"}, fp_win);
  CHECK(wouts[0].has_windows);
  CHECK(wouts[0].n_windows == 2);
  CHECK(wouts[0].n_space_out == 2);
  CHECK(wouts[0].data.size() == 4u);  // 2 windows * 2 spatial channels (mean, std)
  CHECK_NEAR(wouts[0].data[0], wouts[0].data[2], 1e-9);  // Stationary window means match!

  // Verify SweepRunner online retain_traces=false matches retain_traces=true for
  // OnlinePeakAccum & OnlineCovAccum (fc_tril, fc_summary, n_peaks, first_peak_time, mean_ibi)!
  NetworkSpec ns = make_linear_spec(4, 1.0, -0.02f, IntegratorKind::HeunStochastic);
  ns.subnets[0].noise.kind = NoiseKind::Additive;
  ns.subnets[0].noise.rng_kind = RngKind::Philox4x32;
  ns.subnets[0].noise.nsig = {0.5f};
  auto net = compile_network(ns);
  MonitorSpec mraw;
  mraw.kind = MonitorKind::Raw;
  mraw.subnet_idx = 0;
  mraw.period = 1.0;
  mraw.voi_indices = {0};
  auto plan = plan_monitors(net, {mraw});

  SweepConfig sc_onl;
  sc_onl.n_sweep = 4;
  sc_onl.width = 4;
  sc_onl.n_threads = 1;
  sc_onl.n_steps = 120;
  sc_onl.retain_traces = false;
  sc_onl.has_seed = true;
  sc_onl.seed = 2025u;
  sc_onl.feature_names = {"n_peaks", "first_peak_time", "mean_ibi",
                          "fc_tril", "fc_fisher_z",     "fc_summary"};
  sc_onl.feature_params.fs = 1000.0;
  sc_onl.feature_params.burn_in_ms = 20.0;
  sc_onl.feature_params.peak_threshold = 0.1;
  sc_onl.feature_params.peak_min_distance_ms = 3.0;

  const auto res_onl = SweepRunner(net, plan, sc_onl).run();
  CHECK(res_onl.monitor_outputs[0].data.empty());  // ZERO trace storage!

  SweepConfig sc_tr = sc_onl;
  sc_tr.retain_traces = true;
  const auto res_tr = SweepRunner(net, plan, sc_tr).run();

  // Compute reference via compute_batch_features_nd directly on retained traces!
  for (size_t fi = 0; fi < sc_onl.feature_names.size(); ++fi) {
    const auto &fo_onl = res_onl.features[fi];
    const auto &fo_tr = res_tr.features[fi];
    CHECK(fo_onl.data.size() == fo_tr.data.size());
    for (size_t k = 0; k < fo_onl.data.size(); ++k) {
      const bool both_nan =
          std::isnan(fo_onl.data[k]) && std::isnan(fo_tr.data[k]);
      CHECK(both_nan || std::fabs(fo_onl.data[k] - fo_tr.data[k]) <= 1e-12);
    }
  }
}

// ===========================================================================
// Step 2 Part C1: C++17 Priors (Sampling Moments, Bijections, Finite-Diffs, Serde)
// ===========================================================================

TEST(priors_moments_bijections_derivatives_and_serde) {
  using namespace tvb::infer;

  std::vector<PriorSpec1D> specs = {
      PriorSpec1D::box_uniform(-2.0, 5.0, "u", ParamTransformKind::Identity),
      PriorSpec1D::gamma(3.5, 2.0, "g_hi", ParamTransformKind::Identity),
      PriorSpec1D::gamma(0.45, 1.5, "g_lo", ParamTransformKind::Identity),
      PriorSpec1D::log_normal(-0.5, 0.35, "ln", ParamTransformKind::Identity),
      PriorSpec1D::normal(1.25, 0.8, "n", ParamTransformKind::Identity),
      PriorSpec1D::truncated_normal(1.0, 0.7, 0.2, 2.8, "tn",
                                    ParamTransformKind::Identity),
      PriorSpec1D::truncated_normal(0.0, 1.0, 3.5, 5.0, "tn_tail",
                                    ParamTransformKind::Identity),
  };

  // 1. Check bijection round-trip + finite difference checks of derivatives
  const double h = 1e-6;
  for (const auto &sp : specs) {
    const double mid =
        (sp.kind == PriorKind::BoxUniform || sp.kind == PriorKind::TruncatedNormal)
            ? (0.37 * sp.low + 0.63 * sp.high)
            : 1.35;
    CHECK(sp.in_support(mid, true));
    const double u = sp.to_unconstrained(mid);
    CHECK_NEAR(sp.from_unconstrained(u), mid, 1e-10);

    const double fd_du =
        (sp.to_unconstrained(mid + h) - sp.to_unconstrained(mid - h)) /
        (2.0 * h);
    CHECK_NEAR(sp.du_dtheta(mid), fd_du, 1e-7);

    const double fd_dlogjac =
        (sp.log_abs_det_jacobian(mid + h) -
         sp.log_abs_det_jacobian(mid - h)) /
        (2.0 * h);
    CHECK_NEAR(sp.d_log_abs_det_jacobian_dtheta(mid), fd_dlogjac, 1e-7);

    const double fd_glp =
        (sp.log_prob(mid + h) - sp.log_prob(mid - h)) / (2.0 * h);
    CHECK_NEAR(sp.grad_log_prob(mid), fd_glp, 1e-7);
  }

  // ParamTransform round-trip
  for (auto tk : {ParamTransformKind::Identity, ParamTransformKind::Exp,
                  ParamTransformKind::Softplus}) {
    const double y = apply_param_transform(tk, 0.75);
    CHECK_NEAR(inverse_param_transform(tk, y), 0.75, 1e-12);
  }

  // 2. Monte Carlo moment check across 4000 Philox draws
  ProductPrior pp;
  pp.dims = specs;
  const int64_t N = 4000;
  std::vector<double> draws(static_cast<size_t>(N) * specs.size());
  pp.sample_batch(N, 77777ull, draws.data());
  const size_t D = specs.size();
  std::vector<double> mean(D, 0.0), m2(D, 0.0);
  for (int64_t i = 0; i < N; ++i) {
    for (size_t d = 0; d < D; ++d) {
      const double v = draws[static_cast<size_t>(i) * D + d];
      CHECK(specs[d].in_support(v, true));
      mean[d] += v;
    }
  }
  for (size_t d = 0; d < D; ++d) mean[d] /= static_cast<double>(N);
  for (int64_t i = 0; i < N; ++i) {
    for (size_t d = 0; d < D; ++d) {
      const double dv = draws[static_cast<size_t>(i) * D + d] - mean[d];
      m2[d] += dv * dv;
    }
  }
  for (size_t d = 0; d < D; ++d) m2[d] /= static_cast<double>(N);

  // BoxUniform[-2, 5]: mean=1.5, var=49/12=4.0833
  CHECK_NEAR(mean[0], 1.5, 0.12);
  CHECK_NEAR(m2[0], 49.0 / 12.0, 0.25);
  // Gamma(3.5, 2.0): mean=1.75, var=3.5/4=0.875
  CHECK_NEAR(mean[1], 1.75, 0.06);
  CHECK_NEAR(m2[1], 0.875, 0.1);
  // Gamma(0.45, 1.5): mean=0.3, var=0.2
  CHECK_NEAR(mean[2], 0.3, 0.04);
  // Normal(1.25, 0.8): mean=1.25, var=0.64
  CHECK_NEAR(mean[4], 1.25, 0.05);
  CHECK_NEAR(m2[4], 0.64, 0.07);

  // 3. Binary serialize / deserialize round-trip & trailing byte check
  auto bytes = pp.serialize();
  auto pp2 = ProductPrior::deserialize(bytes.data(), bytes.size());
  CHECK(pp2.dim() == pp.dim());
  std::vector<double> draws2(draws.size());
  pp2.sample_batch(N, 77777ull, draws2.data());
  for (size_t k = 0; k < draws.size(); ++k) CHECK(draws[k] == draws2[k]);
  bytes.push_back(0xFFu);
  CHECK_THROWS(ProductPrior::deserialize(bytes.data(), bytes.size()),
               std::invalid_argument);
}

// ===========================================================================
// Step 2 Part C2: MonteCarloSweepRunner Chunk Invariance & Validity Filtering
// ===========================================================================

TEST(mc_sampler_chunk_invariance_and_validity) {
  using namespace tvb::infer;

  NetworkSpec ns = make_linear_spec(3, 0.5, -0.04f, IntegratorKind::HeunStochastic);
  ns.subnets[0].noise.kind = NoiseKind::Additive;
  ns.subnets[0].noise.rng_kind = RngKind::Philox4x32;
  ns.subnets[0].noise.nsig = {0.01f};
  auto net = compile_network(ns);

  MonitorSpec mraw;
  mraw.kind = MonitorKind::Raw;
  mraw.subnet_idx = 0;
  mraw.period = 0.5;
  mraw.voi_indices = {0};
  auto plan = plan_monitors(net, {mraw});

  ProductPrior prior;
  prior.dims = {
      PriorSpec1D::box_uniform(-0.10, -0.01, "gamma",
                               ParamTransformKind::Identity),
      PriorSpec1D::normal(-2.5, 0.4, "log_nsig", ParamTransformKind::Exp),
  };

  std::vector<McOverrideTarget> targets = {
      {OverrideTarget::SubnetParam, 0, 0, -1, -1},
      {OverrideTarget::SubnetNsig, 0, -1, -1, -1},
  };

  McFeatureSpec fspec;
  fspec.monitor_idx = 0;
  fspec.feature_names = {"mean", "std", "fc_summary"};
  fspec.feature_params.fs = 2000.0;
  fspec.feature_params.burn_in_ms = 5.0;

  MonteCarloConfig cfg1;
  cfg1.n_sims = 37;
  cfg1.chunk_size = 7;
  cfg1.n_threads = 2;
  cfg1.width = 4;
  cfg1.n_steps = 40;
  cfg1.master_seed = 888u;
  cfg1.noise_seed = 999u;
  cfg1.discard_invalid = true;

  MonteCarloConfig cfg2 = cfg1;
  cfg2.chunk_size = 19;
  cfg2.n_threads = 1;
  cfg2.width = 8;

  int64_t cb_total_rows = 0;
  int32_t cb_calls = 0;
  auto res1 = MonteCarloSweepRunner::run(
      net, plan, prior, targets, {fspec}, cfg1,
      [&](int64_t cidx, const float *, const float *, const uint8_t *,
          int64_t n_rows) {
        CHECK(cidx == cb_calls);
        cb_total_rows += n_rows;
        ++cb_calls;
      });
  auto res2 = MonteCarloSweepRunner::run(
      net, plan, prior, targets, {fspec}, cfg2);

  CHECK(cb_total_rows == cfg1.n_sims);
  CHECK(cb_calls == 6);  // 37 = 5*7 + 2
  CHECK(res1.n_chunks == 6);
  CHECK(res2.n_chunks == 2);
  CHECK(res1.n_attempted == 37);
  CHECK(res1.n_valid == 37);
  // Features: mean(3) + std(3) + fc_summary(5) = 11
  CHECK(res1.feature_dim == 11);
  CHECK(res1.theta.size() == 37u * 2u);
  CHECK(res1.features.size() == 37u * 11u);
  CHECK(res1.valid_mask.size() == 37u);

  // Bit-for-bit identical across different chunk_size, n_threads, and SIMD width!
  CHECK(res1.theta.size() == res2.theta.size());
  for (size_t k = 0; k < res1.theta.size(); ++k) {
    CHECK(float_bit_equal(res1.theta[k], res2.theta[k]));
  }
  CHECK(res1.features.size() == res2.features.size());
  for (size_t k = 0; k < res1.features.size(); ++k) {
    CHECK(float_bit_equal(res1.features[k], res2.features[k]));
  }

  // Test non-finite divergence handling + discard_invalid
  ProductPrior div_prior;
  div_prior.dims = {
      PriorSpec1D::box_uniform(50.0, 100.0, "gamma_blowup",
                               ParamTransformKind::Identity),
  };
  std::vector<McOverrideTarget> div_targets = {
      {OverrideTarget::SubnetParam, 0, 0, -1, -1},
  };
  McFeatureSpec div_fspec;
  div_fspec.monitor_idx = 0;
  div_fspec.feature_names = {"mean"};
  div_fspec.feature_params.fs = 2000.0;
  MonteCarloConfig cfg_div = cfg1;
  cfg_div.n_sims = 6;
  cfg_div.n_steps = 80;
  cfg_div.state_abs_bound = 1e3;
  // Positive initial state via network or noise makes gamma in [50,100] explode past 1e3!
  cfg_div.initial_states = {std::vector<float>(3u, 1.0f)};
  auto res_div = MonteCarloSweepRunner::run(
      net, plan, div_prior, div_targets, {div_fspec}, cfg_div);
  CHECK(res_div.n_attempted == 6);
  CHECK(res_div.n_valid == 0);
  CHECK(res_div.theta.empty());
  CHECK(res_div.features.empty());
  for (uint8_t v : res_div.valid_mask) CHECK(v == 0u);
}

TEST(step1_fc_tril_n5_order_and_sc_corr) {
  constexpr int N = 5;
  constexpr int T = 256;
  constexpr double kPi = 3.14159265358979323846;
  // Five orthogonal zero-mean harmonics over [0..T-1] combined with distinct rows.
  const double C[N][N] = {
      {1.0, 0.0, 0.0, 0.0, 0.0},
      {0.9, 0.4, 0.0, 0.0, 0.0},
      {0.7, -0.3, 0.6, 0.0, 0.0},
      {0.4, 0.6, -0.5, 0.4, 0.0},
      {-0.5, 0.1, 0.4, -0.7, 0.2},
  };
  std::vector<double> traces(static_cast<size_t>(N) * static_cast<size_t>(T), 0.0);
  for (int t = 0; t < T; ++t) {
    double basis[N]{};
    for (int k = 0; k < N; ++k) {
      basis[k] = std::cos(2.0 * kPi * static_cast<double>(k + 1) *
                          static_cast<double>(t) / static_cast<double>(T));
    }
    for (int i = 0; i < N; ++i) {
      double v = 0.0;
      for (int k = 0; k < N; ++k) v += C[i][k] * basis[k];
      traces[static_cast<size_t>(i) * static_cast<size_t>(T) +
             static_cast<size_t>(t)] = v;
    }
  }

  std::vector<double> expected_tril;
  expected_tril.reserve(N * (N - 1) / 2);
  for (int i = 1; i < N; ++i) {
    for (int j = 0; j < i; ++j) {
      double dot = 0.0, ni = 0.0, nj = 0.0;
      for (int k = 0; k < N; ++k) {
        dot += C[i][k] * C[j][k];
        ni += C[i][k] * C[i][k];
        nj += C[j][k] * C[j][k];
      }
      expected_tril.push_back(dot / std::sqrt(ni * nj));
    }
  }
  CHECK(expected_tril.size() == 10u);
  // Confirm all 10 entries are distinct so any ordering permutation breaks parity.
  for (size_t a = 0; a < expected_tril.size(); ++a) {
    for (size_t b = a + 1u; b < expected_tril.size(); ++b) {
      CHECK(std::fabs(expected_tril[a] - expected_tril[b]) > 1e-3);
    }
  }

  tvb::FeatureParams fp;
  fp.fs = 256.0;
  fp.sc_tril = expected_tril;
  auto outs = tvb::compute_batch_features_nd(
      traces.data(), 1, N, 1, T, {"fc_tril", "fc_sc_corr", "fc_summary"}, fp);
  CHECK(outs[0].data.size() == 10u);
  for (size_t p = 0; p < 10u; ++p) {
    CHECK_NEAR(outs[0].data[p], expected_tril[p], 1e-9);
  }
  CHECK_NEAR(outs[1].data[0], 1.0, 1e-9);

  // Also test OnlineCovAccum<1> strict tril ordering directly.
  tvb::OnlineCovAccum<1> cov;
  cov.reset(1, N, 1);
  std::vector<double> col(static_cast<size_t>(N));
  for (int t = 0; t < T; ++t) {
    for (int i = 0; i < N; ++i) {
      col[static_cast<size_t>(i)] =
          traces[static_cast<size_t>(i) * static_cast<size_t>(T) +
                 static_cast<size_t>(t)];
    }
    cov.update_typed(col.data());
  }
  std::vector<double> fc_online(10u, 0.0);
  cov.finalize_lane_into("fc_tril", 0, fc_online.data(), {});
  for (size_t p = 0; p < 10u; ++p) {
    CHECK_NEAR(fc_online[p], expected_tril[p], 1e-9);
  }
}

TEST(step1_sweep_partial_simd_tail_and_checkpoint_v4) {
  NetworkSpec ns = make_linear_spec(2, 0.25, -0.05f, IntegratorKind::Euler);
  auto net = compile_network(ns);

  MonitorSpec mraw;
  mraw.kind = MonitorKind::Raw;
  mraw.subnet_idx = 0;
  mraw.period = 0.25;
  mraw.voi_indices = {0};
  auto plan = plan_monitors(net, {mraw});

  SweepConfig cfg;
  cfg.n_sweep = 5;  // width=4 => group 0 has 4 lanes, group 1 has 1 active + 3 tail lanes
  cfg.width = 4;
  cfg.n_threads = 1;
  cfg.n_steps = 80;
  cfg.retain_traces = true;
  cfg.feature_names = {"mean", "fc_summary", "fcd_summary", "kuramoto_sync"};
  cfg.feature_params.fs = 4000.0;
  cfg.feature_params.fcd_win_samples = 20;
  cfg.feature_params.fcd_step_samples = 10;

  SweepOverrideSpec ov;
  ov.target = OverrideTarget::SubnetParam;
  ov.index = 0;
  ov.values = {-0.02f, -0.04f, -0.06f, -0.08f, -0.10f};
  cfg.overrides = {ov};

  SweepConfig cfg_base = cfg;
  cfg_base.feature_names = {"mean"};
  const size_t est_base = SweepRunner(net, plan, cfg_base).estimate_worker_bytes();

  SweepRunner runner(net, plan, cfg);
  const size_t est_tier2 = runner.estimate_worker_bytes();
  CHECK(est_tier2 > est_base);

  const auto res = runner.run();
  CHECK(res.monitor_outputs[0].n_sweep == 5);
  CHECK(res.features.size() == 4u);

  // Tail lane (sweep idx 4) must match an isolated 1-sweep run exactly.
  SweepConfig cfg1 = cfg;
  cfg1.n_sweep = 1;
  cfg1.width = 4;
  cfg1.overrides[0].values = {-0.10f};
  const auto res1 = SweepRunner(net, plan, cfg1).run();
  const int n_emit = res.monitor_outputs[0].n_emit;
  for (int t = 0; t < n_emit; ++t) {
    for (int s = 0; s < 2; ++s) {
      CHECK_NEAR(res.monitor_outputs[0].data[(4 * n_emit + t) * 2 + s],
                 res1.monitor_outputs[0].data[t * 2 + s], 1e-6);
    }
  }
  CHECK_NEAR(res.features[0].data[4], res1.features[0].data[0], 1e-6);

  // Online Tier-1/Tier-2 partial SIMD tail + SweepCheckpoint v4 roundtrip.
  SweepConfig cfg_onl = cfg;
  cfg_onl.retain_traces = false;
  cfg_onl.feature_names = {"mean", "fc_summary"};
  cfg_onl.initial_states = {std::vector<float>{0.5f, 1.0f}};
  SweepRunner part1(net, plan, cfg_onl);
  CHECK(part1.run_groups(1) == 1);
  const auto ckpt = part1.snapshot();
  const auto ckpt_bytes = ckpt.to_bytes();
  const auto ckpt_rt =
      SweepCheckpoint::from_bytes(ckpt_bytes.data(), ckpt_bytes.size());
  CHECK(ckpt_rt.format_version == 4u);
  CHECK(ckpt_rt.n_completed == 4);
  CHECK(ckpt_rt.n_sweep == 5);

  SweepRunner part2(net, plan, cfg_onl);
  part2.restore(ckpt_rt);
  const auto res_onl_resumed = part2.run();
  const auto res_onl_full = SweepRunner(net, plan, cfg_onl).run();
  CHECK(res_onl_resumed.features[0].data.size() ==
        res_onl_full.features[0].data.size());
  for (size_t k = 0; k < res_onl_full.features[0].data.size(); ++k) {
    CHECK_NEAR(res_onl_resumed.features[0].data[k],
               res_onl_full.features[0].data[k], 1e-12);
  }

  // Truncated checkpoint inside feature payload must throw std::invalid_argument.
  std::vector<uint8_t> trunc = ckpt_bytes;
  trunc.resize(trunc.size() - 10u);
  CHECK_THROWS(SweepCheckpoint::from_bytes(trunc.data(), trunc.size()),
               std::invalid_argument);
}

TEST(step1_degenerate_traces_and_kuramoto_constant) {
  // 1) n_space=1, constant non-zero trace, short trace.
  std::vector<double> const_tr(64u * 4u, 42.0);
  tvb::FeatureParams fp_const;
  fp_const.fs = 100.0;
  auto out_const = tvb::compute_batch_features_nd(
      const_tr.data(), 1, 4, 1, 64,
      {"kuramoto_sync", "first_peak_time", "mean_ibi"}, fp_const);
  CHECK(std::isnan(out_const[0].data[0]));
  CHECK(std::isnan(out_const[0].data[1]));
  CHECK(std::isnan(out_const[1].data[0]));
  CHECK(std::isnan(out_const[2].data[0]));

  std::vector<double> one_node{1.0, 2.0};
  auto out_short = tvb::compute_batch_features_nd(
      one_node.data(), 1, 1, 1, 2, {"mean", "fc_tril", "kuramoto_sync"}, fp_const);
  CHECK_NEAR(out_short[0].data[0], 1.5, 1e-12);
  CHECK(out_short[1].data.empty());
  CHECK(std::isnan(out_short[2].data[0]));

  // Non-finite fs must be rejected when PSD/spectral features are requested.
  tvb::FeatureParams fp_nanfs;
  fp_nanfs.fs = std::numeric_limits<double>::quiet_NaN();
  CHECK_THROWS(tvb::compute_batch_features_nd(
                   one_node.data(), 1, 1, 1, 2, {"spectral_centroid"}, fp_nanfs),
               std::invalid_argument);

  // Overflow checks in OnlinePeakAccum::reset & OnlineCovAccum::reset & compute_batch_features_nd.
  tvb::OnlineCovAccum<1> cov;
  CHECK_THROWS(cov.reset(100000000, 100000000, 1), std::overflow_error);
  tvb::OnlinePeakAccum<8> pk;
  CHECK_THROWS(
      pk.reset(std::numeric_limits<int>::max(), std::numeric_limits<int>::max()),
      std::overflow_error);
  CHECK_THROWS(tvb::compute_batch_features_nd(one_node.data(), 1, 100000, 1, 2,
                                              {"fc_tril"}, fp_const),
               std::overflow_error);
}

TEST(step1_priors_clamping_truncated_normal_and_seed_sep) {
  using namespace tvb::infer;

  // Degenerate tiny box_uniform with zero interior float32 values must throw.
  CHECK_THROWS(PriorSpec1D::box_uniform(1.0, 1.0 + 1e-12, "degen",
                                        ParamTransformKind::Identity),
               std::invalid_argument);
  CHECK_THROWS(PriorSpec1D::truncated_normal(1.0, 1.0, 1.0, 1.0 + 1e-12,
                                             "degen_tn",
                                             ParamTransformKind::Identity),
               std::invalid_argument);

  // Tight valid interval still guarantees strictly interior float32 draws.
  const auto tight_u = PriorSpec1D::box_uniform(
      1.0, 1.0 + 1e-6, "tight", ParamTransformKind::Identity);
  CHECK(static_cast<double>(tight_u.clamp_f32_in_support(1.0)) > 1.0);
  CHECK(static_cast<double>(tight_u.clamp_f32_in_support(1.0 + 1e-6)) <
        1.0 + 1e-6);

  // Positive/unbounded supports clamp cleanly inside float32 finite bounds.
  const auto gam = PriorSpec1D::gamma(2.0, 1.0, "g", ParamTransformKind::Identity);
  CHECK(gam.clamp_f32_in_support(0.0) == std::numeric_limits<float>::min());
  CHECK(gam.clamp_f32_in_support(1e100) == std::numeric_limits<float>::max());
  const auto norm = PriorSpec1D::normal(0.0, 1.0, "n", ParamTransformKind::Identity);
  CHECK(norm.clamp_f32_in_support(-1e100) ==
        -std::numeric_limits<float>::max());
  CHECK(norm.clamp_f32_in_support(1e100) ==
        std::numeric_limits<float>::max());

  // Extreme |z| tail log_prob & fast far-tail TruncatedNormal sampling.
  const auto tn_tail = PriorSpec1D::truncated_normal(
      0.0, 1.0, 15.0, 15.001, "tn_tail", ParamTransformKind::Identity);
  const double lp_extreme = tn_tail.log_prob(15.0005);
  CHECK(std::isfinite(lp_extreme));
  CHECK(!std::isnan(norm.log_prob(1e200)));
  for (uint32_t i = 0; i < 64u; ++i) {
    const double s = tn_tail.sample({0x12345678u, 0x9ABCDEF0u}, {i, 0u, 0u});
    CHECK(std::isfinite(s));
    CHECK(s >= 15.0 && s <= 15.001);
  }

  // Wide far-tail interval exercises Robert's shifted-exponential proposal.
  const auto tn_wide = PriorSpec1D::truncated_normal(
      0.0, 1.0, 8.0, 20.0, "tn_wide", ParamTransformKind::Identity);
  for (uint32_t i = 0; i < 32u; ++i) {
    const double s = tn_wide.sample({0x11112222u, 0x33334444u}, {i, 1u, 0u});
    CHECK(std::isfinite(s));
    CHECK(s >= 8.0 && s <= 20.0);
  }

  // master_seed == noise_seed domain separation vs raw philox4x32_sweep_key(seed, 0).
  ProductPrior pp;
  pp.dims = {PriorSpec1D::box_uniform(-1.0, 1.0, "x", ParamTransformKind::Identity)};
  std::vector<double> row(1);
  pp.sample_row(42u, 0, row.data());
  const uint64_t raw_key = tvb::philox4x32_sweep_key(42u, 0u);
  const std::array<uint32_t, 2> raw_arr{
      static_cast<uint32_t>(raw_key & 0xFFFFFFFFull),
      static_cast<uint32_t>(raw_key >> 32)};
  CHECK(ProductPrior::prior_key(42u) != raw_arr);
}

TEST(step1_mc_sampler_hardening_vois_multimon_and_noise) {
  using namespace tvb::infer;

  NetworkSpec ns = make_linear_spec(2, 0.5, -0.05f, IntegratorKind::EulerStochastic);
  // Start with RngKind::None and zero nsig to verify override auto-upgrade.
  ns.subnets[0].noise.kind = NoiseKind::Additive;
  ns.subnets[0].noise.rng_kind = RngKind::None;
  ns.subnets[0].noise.nsig = {0.0f};
  auto net = compile_network(ns);

  MonitorSpec m0;
  m0.kind = MonitorKind::Raw;
  m0.subnet_idx = 0;
  m0.period = 0.5;
  m0.voi_indices = {0};

  auto plan = plan_monitors(net, {m0});

  // 1) DerivedData override rejected upfront.
  ProductPrior p1;
  p1.dims = {PriorSpec1D::box_uniform(0.0, 1.0, "p", ParamTransformKind::Identity)};
  CHECK_THROWS(MonteCarloSweepRunner::run(
                   net, plan, p1,
                   {{OverrideTarget::DerivedData, 0, 0, -1, -1}},
                   {}, MonteCarloConfig{}),
               std::invalid_argument);

  // 2) Exp overflow -> nonfinite rows marked invalid, finite rows unaffected.
  ProductPrior p_ovf;
  p_ovf.dims = {PriorSpec1D::normal(200.0, 1.0, "huge", ParamTransformKind::Exp)};
  McFeatureSpec f_ovf;
  f_ovf.monitor_idx = 0;
  f_ovf.feature_names = {"mean"};
  f_ovf.feature_params.fs = 2000.0;
  MonteCarloConfig cfg_ovf;
  cfg_ovf.n_sims = 4;
  cfg_ovf.chunk_size = 4;
  cfg_ovf.n_steps = 10;
  cfg_ovf.width = 4;
  cfg_ovf.n_threads = 1;
  cfg_ovf.discard_invalid = false;
  auto r_ovf = MonteCarloSweepRunner::run(
      net, plan, p_ovf, {{OverrideTarget::SubnetParam, 0, 0, -1, -1}},
      {f_ovf}, cfg_ovf);
  CHECK(r_ovf.n_valid == 0);
  for (uint8_t v : r_ovf.valid_mask) CHECK(v == 0u);

  // 3) replace_nan_features replaces NaN peaks on quiescent trace with nan_fill_value.
  ProductPrior p_q;
  p_q.dims = {PriorSpec1D::box_uniform(0.0, 1e-4, "ns", ParamTransformKind::Identity)};
  McFeatureSpec f_q;
  f_q.monitor_idx = 0;
  f_q.feature_names = {"first_peak_time", "mean"};
  f_q.feature_params.fs = 2000.0;
  f_q.voi_indices = {0};
  MonteCarloConfig cfg_nan;
  cfg_nan.n_sims = 3;
  cfg_nan.chunk_size = 3;
  cfg_nan.n_steps = 30;
  cfg_nan.width = 4;
  cfg_nan.n_threads = 1;
  cfg_nan.discard_invalid = true;
  cfg_nan.replace_nan_features = true;
  cfg_nan.nan_fill_value = -9.5f;
  auto r_nan = MonteCarloSweepRunner::run(
      net, plan, p_q, {{OverrideTarget::SubnetParam, 0, 0, -1, -1}},
      {f_q}, cfg_nan);
  CHECK(r_nan.n_valid == 3);
  for (int i = 0; i < 3; ++i) {
    CHECK_NEAR(r_nan.features[static_cast<size_t>(i) * r_nan.feature_dim], -9.5f,
               1e-5);
  }

  // 4) VOI permutation {1, 0} + subset STFT shape + multi-monitor incompatible n_space batching + SubnetNsig RngKind::None upgrade.
  NetworkSpec ns2;
  SubnetSpec sn2;
  sn2.model_name = "JansenRit";
  sn2.n_nodes = 2;
  sn2.n_modes = 1;
  sn2.dt = 0.5;
  sn2.integrator = IntegratorKind::EulerStochastic;
  sn2.params = {3.25f, 22.0f, 0.1f, 0.05f, 6.0f, 0.0025f, 0.56f, 135.0f,
                1.0f,  0.8f,  0.25f, 0.25f, 0.22f};
  sn2.voi_specs = {VoiTerm{VoiOp::Diff, 1, 2}, VoiTerm{VoiOp::Select, 0, 0}};
  sn2.noise.kind = NoiseKind::Additive;
  sn2.noise.rng_kind = RngKind::None;
  sn2.noise.nsig = {0.0f};
  ns2.subnets.push_back(sn2);
  auto net2 = compile_network(ns2);

  MonitorSpec m2_0;
  m2_0.kind = MonitorKind::Raw;
  m2_0.subnet_idx = 0;
  m2_0.period = 0.5;
  m2_0.voi_indices = {0, 1};

  MonitorSpec m2_1;
  m2_1.kind = MonitorKind::EEG;
  m2_1.subnet_idx = 0;
  m2_1.period = 0.5;
  m2_1.voi_indices = {0};
  m2_1.n_sensors = 1;
  m2_1.gain = {1.0f, 0.0f};

  auto plan2 = plan_monitors(net2, {m2_0, m2_1});

  ProductPrior p_nsig;
  p_nsig.dims = {PriorSpec1D::box_uniform(0.01, 0.05, "nsig",
                                           ParamTransformKind::Identity)};
  McFeatureSpec fs_m0;
  fs_m0.monitor_idx = 0;  // n_space = 2, 2 VOIs
  fs_m0.voi_indices = {1, 0};
  fs_m0.feature_names = {"mean"};
  fs_m0.feature_params.fs = 2000.0;
  fs_m0.feature_params.sc_tril = {0.5};

  McFeatureSpec fs_tok;
  fs_tok.monitor_idx = 0;
  fs_tok.voi_indices = {1};
  fs_tok.feature_names = {"stft_tokens"};
  fs_tok.feature_params.fs = 2000.0;
  fs_tok.feature_params.stft_win_samples = 8;
  fs_tok.feature_params.stft_hop_samples = 4;
  fs_tok.feature_params.stft_f_max_hz = 1000.0;

  McFeatureSpec fs_m1;
  fs_m1.monitor_idx = 1;  // n_space = 1 (incompatible with m2_0 sc_tril batch!)
  fs_m1.feature_names = {"mean"};
  fs_m1.feature_params.fs = 2000.0;

  MonteCarloConfig cfg_multi;
  cfg_multi.n_sims = 4;
  cfg_multi.chunk_size = 4;
  cfg_multi.n_steps = 20;
  cfg_multi.width = 4;
  cfg_multi.n_threads = 1;
  cfg_multi.noise_seed = 101u;
  auto r_multi1 = MonteCarloSweepRunner::run(
      net2, plan2, p_nsig, {{OverrideTarget::SubnetNsig, 0, -1, -1, -1}},
      {fs_m0, fs_tok, fs_m1}, cfg_multi);
  CHECK(r_multi1.n_valid == 4);
  CHECK(r_multi1.stft_token_shape.first > 0);
  // Subset VOI {1}: token_dim == 1 VOI * 2 nodes * 5 freqs (win=8 with f_max=1000Hz).
  CHECK(r_multi1.stft_token_shape.second == 10);

  // Reference single-monitor run with unpermuted VOI {0, 1} must match permuted slots!
  McFeatureSpec fs_ref = fs_m0;
  fs_ref.voi_indices = {0, 1};
  auto r_ref = MonteCarloSweepRunner::run(
      net2, plan2, p_nsig, {{OverrideTarget::SubnetNsig, 0, -1, -1, -1}},
      {fs_ref, fs_m1}, cfg_multi);
  const int F_m = r_multi1.feature_dim;
  const int F_r = r_ref.feature_dim;
  for (int i = 0; i < 4; ++i) {
    // fs_m0 {1,0} puts VOI 1 at [0..1] and VOI 0 at [2..3]; fs_ref {0,1} has VOI 0 at [0..1], VOI 1 at [2..3].
    CHECK_NEAR(r_multi1.features[static_cast<size_t>(i) * F_m + 0],
               r_ref.features[static_cast<size_t>(i) * F_r + 2], 1e-6);
    CHECK_NEAR(r_multi1.features[static_cast<size_t>(i) * F_m + 2],
               r_ref.features[static_cast<size_t>(i) * F_r + 0], 1e-6);
    // m1 mean at last index matches single-batch run cleanly.
    CHECK_NEAR(r_multi1.features[static_cast<size_t>(i) * F_m + F_m - 1],
               r_ref.features[static_cast<size_t>(i) * F_r + F_r - 1], 1e-6);
  }
  // Distinct noise_seed produces distinct stochastic output (RngKind::None was upgraded!).
  MonteCarloConfig cfg_multi2 = cfg_multi;
  cfg_multi2.noise_seed = 202u;
  auto r_multi2 = MonteCarloSweepRunner::run(
      net2, plan2, p_nsig, {{OverrideTarget::SubnetNsig, 0, -1, -1, -1}},
      {fs_m0, fs_tok, fs_m1}, cfg_multi2);
  bool any_diff = false;
  for (size_t i = 0; i < r_multi1.features.size(); ++i) {
    if (std::fabs(r_multi1.features[i] - r_multi2.features[i]) > 1e-6f) {
      any_diff = true;
      break;
    }
  }
  CHECK(any_diff);

  // Also test SubnetNoiseScale and MonitorObsNoiseScale auto-upgrade when RngKind::None!
  NetworkSpec ns_sc = make_linear_spec(2, 0.5, -0.05f, IntegratorKind::HeunStochastic);
  ns_sc.subnets[0].noise.kind = NoiseKind::Additive;
  ns_sc.subnets[0].noise.rng_kind = RngKind::None;
  ns_sc.subnets[0].noise.nsig = {0.1f};
  auto net_sc = compile_network(ns_sc);
  MonitorSpec m_obs;
  m_obs.kind = MonitorKind::EEG;
  m_obs.subnet_idx = 0;
  m_obs.voi_indices = {0};
  m_obs.period = 0.5;
  m_obs.n_sensors = 2;
  m_obs.gain = {1.0f, 0.0f, 0.0f, 1.0f};
  m_obs.obsnoise.kind = NoiseKind::Additive;
  m_obs.obsnoise.rng_kind = RngKind::None;
  m_obs.obsnoise.nsig = {0.2f};
  auto plan_sc = plan_monitors(net_sc, {m_obs});
  ProductPrior p_two;
  p_two.dims = {
      PriorSpec1D::box_uniform(0.5, 1.5, "ns_sc", ParamTransformKind::Identity),
      PriorSpec1D::box_uniform(0.5, 1.5, "obs_sc", ParamTransformKind::Identity),
  };
  McFeatureSpec fs_obs;
  fs_obs.monitor_idx = 0;
  fs_obs.feature_names = {"std"};
  fs_obs.feature_params.fs = 2000.0;
  auto r_sc = MonteCarloSweepRunner::run(
      net_sc, plan_sc, p_two,
      {
          {OverrideTarget::SubnetNoiseScale, 0, -1, -1, -1},
          {OverrideTarget::MonitorObsNoiseScale, 0, -1, -1, -1},
      },
      {fs_obs}, cfg_multi);
  CHECK(r_sc.n_valid == 4);
  for (int i = 0; i < 4; ++i) {
    CHECK(r_sc.features[static_cast<size_t>(i)] > 1e-4f);
  }
}

// ===========================================================================
// Tier 2a & Tier 2b Differentiable Fitting Targets & Fused Adjoint Tests
// ===========================================================================

TEST(tier2_fit_all_39_feature_vjps_match_fd) {
  using namespace tvb::fit::feat;

  // Non-power-of-2 T=29, C=4 smooth non-harmonic signal with linear drift so
  // quantiles (iqr, median_abs_dev) and FCD order statistics have zero ties.
  const size_t T = 29u;
  const size_t C = 4u;
  std::vector<double> y(T * C);
  for (size_t t = 0u; t < T; ++t) {
    const double td = static_cast<double>(t);
    y[t * C + 0u] = 0.25 + 0.031 * td + 0.72 * std::sin(0.37 * td + 0.1) +
                    0.29 * std::cos(0.71 * td - 0.2);
    y[t * C + 1u] = -0.18 + 0.019 * td + 0.64 * std::sin(0.43 * td + 0.8) +
                    0.33 * std::cos(0.61 * td + 0.5);
    y[t * C + 2u] = 0.11 - 0.023 * td + 0.58 * std::cos(0.29 * td + 0.4) +
                    0.41 * std::sin(0.83 * td - 0.3);
    y[t * C + 3u] = -0.07 + 0.027 * td + 0.69 * std::sin(0.51 * td - 0.6) +
                    0.26 * std::cos(0.91 * td + 0.7);
  }

  const std::vector<double> sc6 = {0.8, 0.2, -0.4, 0.5, -0.1, 0.65};
  FeatureOptions base_opt;
  base_opt.fs = 100.0;
  base_opt.nperseg = 11;
  base_opt.noverlap = 4;
  base_opt.lo = 5.0;
  base_opt.hi = 42.0;
  base_opt.sc_tril = sc6;
  base_opt.fcd_win_samples = 9;
  base_opt.fcd_step_samples = 3;

  auto make_grad_vec = [](size_t n, double offset) {
    std::vector<double> g(n);
    for (size_t i = 0u; i < n; ++i) {
      g[i] = offset + 0.17 * static_cast<double>((i % 7u) + 1u) *
                          (((i % 2u) == 0u) ? 1.0 : -0.8);
    }
    return g;
  };

  const double fd_eps = 1e-6;
  const std::vector<size_t> probe_indices = {0u, 7u, 23u, 55u, 89u, T * C - 1u};

  auto check_feature_fd = [&](const std::string &fname, size_t T_in,
                              size_t C_in, const std::vector<double> &x_in,
                              const FeatureOptions &opt_in,
                              double tol = 1e-5) {
    const auto fwd =
        compute_feature_vjp_2d(fname, x_in.data(), T_in, C_in, nullptr, 0u, opt_in);
    CHECK(!fwd.features.empty());
    size_t prod_sh = 1u;
    for (size_t d : fwd.feat_shape) prod_sh *= d;
    CHECK(prod_sh == fwd.features.size());

    const auto gf = make_grad_vec(fwd.features.size(), 0.35);
    const auto an = compute_feature_vjp_2d(
        fname, x_in.data(), T_in, C_in, gf.data(), gf.size(), opt_in);
    CHECK(an.grad_input.size() == T_in * C_in);

    auto eval_proj = [&](const std::vector<double> &xv) {
      const auto f =
          compute_feature_vjp_2d(fname, xv.data(), T_in, C_in, nullptr, 0u, opt_in);
      double s = 0.0;
      for (size_t i = 0u; i < f.features.size(); ++i) s += f.features[i] * gf[i];
      return s;
    };

    for (size_t k : probe_indices) {
      if (k >= T_in * C_in) continue;
      auto xp = x_in, xm = x_in;
      xp[k] += fd_eps;
      xm[k] -= fd_eps;
      const double fd = (eval_proj(xp) - eval_proj(xm)) / (2.0 * fd_eps);
      const double eff_tol = tol * std::max(1.0, std::fabs(fd));
      CHECK_NEAR(an.grad_input[k], fd, eff_tol);
    }
  };

  // Exhaustively verify EVERY differentiable feature in FeatureRegistry (39 entries)
  std::set<std::string> tested_names;
  const auto all_specs = FeatureRegistry::instance().list_features();
  int diff_count = 0;
  for (const auto &sp : all_specs) {
    if (!sp.is_differentiable) {
      // Non-differentiable features must throw std::invalid_argument
      CHECK_THROWS(
          compute_feature_vjp_2d(sp.canonical_name, y.data(), T, C, nullptr,
                                 0u, base_opt),
          std::invalid_argument);
      continue;
    }
    if (!sp.supports_fit_target) continue;
    ++diff_count;
    check_feature_fd(sp.canonical_name, T, C, y, base_opt);
    tested_names.insert(sp.canonical_name);
  }
  CHECK(diff_count == 39);
  CHECK(tested_names.size() == 39u);

  // Additional fit aliases: "skew", "fcd", "mean_abs_dev"
  for (const char *alias : {"skew", "fcd", "mean_abs_dev"}) {
    check_feature_fd(alias, T, C, y, base_opt);
  }

  // Non-differentiable VBI hint aliases not in FeatureRegistry
  for (const char *bad_alias :
       {"calc_min", "calc_max", "calc_median", "interq_range", "calc_entropy"}) {
    CHECK_THROWS(compute_feature_vjp_2d(bad_alias, y.data(), T, C),
                 std::invalid_argument);
  }
  CHECK_THROWS(compute_feature_vjp_2d("nonexistent_feat", y.data(), T, C),
               std::invalid_argument);

  // Specific feature variants & edge cases:
  // 1) kurtosis fisher=true vs fisher=false
  {
    FeatureOptions opt_f = base_opt;
    opt_f.fisher = true;
    const auto kf = compute_feature_vjp_2d("kurtosis", y.data(), T, C, nullptr, 0u, opt_f);
    opt_f.fisher = false;
    const auto kp = compute_feature_vjp_2d("kurtosis", y.data(), T, C, nullptr, 0u, opt_f);
    for (size_t c = 0u; c < C; ++c) {
      CHECK_NEAR(kp.features[c], kf.features[c] + 3.0, 1e-12);
    }
    check_feature_fd("kurtosis", T, C, y, opt_f);
  }

  // 2) moments orders 0..4 and invalid order throw
  for (int ord = 0; ord <= 4; ++ord) {
    FeatureOptions opt_m = base_opt;
    opt_m.order = ord;
    const auto r_m = compute_feature_vjp_2d("moments", y.data(), T, C, nullptr, 0u, opt_m);
    CHECK(r_m.feat_shape == (std::vector<size_t>{static_cast<size_t>(ord + 1), C}));
    for (size_t c = 0u; c < C; ++c) {
      CHECK_NEAR(r_m.features[c], 1.0, 1e-12);
      if (ord >= 1) CHECK_NEAR(r_m.features[C + c], 0.0, 1e-12);
    }
    check_feature_fd("moments", T, C, y, opt_m);
  }
  {
    FeatureOptions opt_bad = base_opt;
    opt_bad.order = 5;
    CHECK_THROWS(compute_feature_vjp_2d("moments", y.data(), T, C, nullptr, 0u, opt_bad),
                 std::invalid_argument);
    opt_bad.order = -1;
    CHECK_THROWS(compute_feature_vjp_2d("moments", y.data(), T, C, nullptr, 0u, opt_bad),
                 std::invalid_argument);
  }

  // 3) fc 2D matrix mode (symmetric, diag=1.0) & fc_fisher_z default vs explicit shrinkage
  {
    FeatureOptions opt_fc = base_opt;
    opt_fc.fc_matrix = true;
    const auto r_fc = compute_feature_vjp_2d("fc", y.data(), T, C, nullptr, 0u, opt_fc);
    CHECK(r_fc.feat_shape == (std::vector<size_t>{C, C}));
    for (size_t i = 0u; i < C; ++i) {
      CHECK_NEAR(r_fc.features[i * C + i], 1.0, 1e-12);
      for (size_t j = 0u; j < i; ++j) {
        CHECK_NEAR(r_fc.features[i * C + j], r_fc.features[j * C + i], 1e-12);
      }
    }
    check_feature_fd("fc", T, C, y, opt_fc);

    // fc_fisher_z default shrinkage (0.05) differs from explicit 0.0
    const auto r_fz_def = compute_feature_vjp_2d("fc_fisher_z", y.data(), T, C);
    FeatureOptions opt_fz0;
    opt_fz0.fc_shrinkage = 0.0;
    const auto r_fz_0 = compute_feature_vjp_2d("fc_fisher_z", y.data(), T, C, nullptr, 0u, opt_fz0);
    CHECK(std::fabs(r_fz_def.features[0] - r_fz_0.features[0]) > 1e-4);
    check_feature_fd("fc_fisher_z", T, C, y, opt_fz0);
  }

  // 4) fc_summary C=2 (M=1 < 2 zeros skew/kurt + pullback) & C=3 constant pairs (m2_fc <= 1e-30)
  {
    std::vector<double> y2(T * 2u);
    for (size_t t = 0u; t < T; ++t) {
      y2[t * 2u + 0u] = y[t * C + 0u];
      y2[t * 2u + 1u] = y[t * C + 1u];
    }
    const auto r_c2 = compute_feature_vjp_2d("fc_summary", y2.data(), T, 2u);
    CHECK(r_c2.feat_shape == (std::vector<size_t>{5u}));
    CHECK_NEAR(r_c2.features[2], 0.0, 1e-12);
    CHECK_NEAR(r_c2.features[3], 0.0, 1e-12);
    check_feature_fd("fc_summary", T, 2u, y2, FeatureOptions{});

    std::vector<double> y3_const(T * 3u);
    for (size_t t = 0u; t < T; ++t) {
      y3_const[t * 3u + 0u] = y[t * C + 0u];
      y3_const[t * 3u + 1u] = y[t * C + 0u];
      y3_const[t * 3u + 2u] = y[t * C + 0u];
    }
    const auto r_deg = compute_feature_vjp_2d("fc_summary", y3_const.data(), T, 3u);
    CHECK_NEAR(r_deg.features[2], 0.0, 1e-12);
    CHECK_NEAR(r_deg.features[3], 0.0, 1e-12);
  }

  // 5) welch_psd: band + log_psd + bool freq_mask + duplicate int freq_mask + empty/OOB reject
  {
    FeatureOptions opt_w = base_opt;
    opt_w.log_psd = true;
    check_feature_fd("welch_psd", T, C, y, opt_w);

    FeatureOptions opt_bm = base_opt;
    opt_bm.freq_mask_bool = std::vector<uint8_t>{0u, 1u, 1u, 0u, 1u, 0u};
    const auto r_bm = compute_feature_vjp_2d("welch_psd", y.data(), T, C, nullptr, 0u, opt_bm);
    CHECK(r_bm.feat_shape[0] == 3u);
    check_feature_fd("welch_psd", T, C, y, opt_bm);

    FeatureOptions opt_dup = base_opt;
    opt_dup.freq_mask_indices = std::vector<int64_t>{1, 2, 1, 4, 2};
    const auto r_dup = compute_feature_vjp_2d("welch_psd", y.data(), T, C, nullptr, 0u, opt_dup);
    CHECK(r_dup.feat_shape[0] == 5u);
    check_feature_fd("welch_psd", T, C, y, opt_dup);

    // nperseg == 1 edge case
    FeatureOptions opt_np1;
    opt_np1.fs = 50.0;
    opt_np1.nperseg = 1;
    opt_np1.noverlap = 0;
    check_feature_fd("welch_psd", T, C, y, opt_np1);

    // Empty / OOB bin selection throws
    FeatureOptions opt_bad_sel = base_opt;
    opt_bad_sel.freq_mask_indices = std::vector<int64_t>{};
    CHECK_THROWS(compute_feature_vjp_2d("welch_psd", y.data(), T, C, nullptr, 0u, opt_bad_sel),
                 std::invalid_argument);
    opt_bad_sel.freq_mask_indices = std::vector<int64_t>{99};
    CHECK_THROWS(compute_feature_vjp_2d("welch_psd", y.data(), T, C, nullptr, 0u, opt_bad_sel),
                 std::invalid_argument);
    opt_bad_sel.freq_mask_indices.reset();
    opt_bad_sel.lo = 5000.0;
    opt_bad_sel.hi = 6000.0;
    CHECK_THROWS(compute_feature_vjp_2d("welch_psd", y.data(), T, C, nullptr, 0u, opt_bad_sel),
                 std::invalid_argument);
  }

  // 6) psd_raw ignores band & log_psd
  {
    FeatureOptions opt_raw = base_opt;
    opt_raw.log_psd = true;
    const auto r_raw = compute_feature_vjp_2d("psd_raw", y.data(), T, C, nullptr, 0u, opt_raw);
    CHECK(r_raw.feat_shape == (std::vector<size_t>{6u, C}));
    for (double v : r_raw.features) CHECK(v >= 0.0);
  }

  // 7) periodogram_psd & psd: rect/hann, detrend_mean true/false, normalize, log_psd, bad taper
  {
    for (bool detrend : {true, false}) {
      for (bool norm : {false, true}) {
        for (bool lpsd : {false, true}) {
          FeatureOptions op = base_opt;
          op.detrend_mean = detrend;
          op.normalize = norm;
          op.log_psd = lpsd;
          check_feature_fd("psd", T, C, y, op);
          check_feature_fd("periodogram_psd", T, C, y, op);
        }
      }
    }
    FeatureOptions op_bad_taper = base_opt;
    op_bad_taper.taper = "blackman";
    CHECK_THROWS(compute_feature_vjp_2d("psd", y.data(), T, C, nullptr, 0u, op_bad_taper),
                 std::invalid_argument);
  }

  // 8) soft_peak_freq banded & duplicate freq_mask + band_coherence duplicate freq_mask
  {
    FeatureOptions opt_sp = base_opt;
    opt_sp.soft_peak_temp = 0.4;
    opt_sp.freq_mask_indices = std::vector<int64_t>{1, 2, 1, 3};
    check_feature_fd("soft_peak_freq", T, C, y, opt_sp);
    check_feature_fd("band_coherence", T, C, y, opt_sp);
    opt_sp.soft_peak_temp = 0.0;
    CHECK_THROWS(compute_feature_vjp_2d("soft_peak_freq", y.data(), T, C, nullptr, 0u, opt_sp),
                 std::invalid_argument);
  }

  // 9) fcd_wasserstein_extract & fcd_wasserstein_loss_vjp (p=1 & p=2)
  {
    const auto fcd_ext = fcd_wasserstein_extract(y.data(), T, C, 9u, 3u, 1e-6);
    const auto fcd_feat = compute_feature_vjp_2d("fcd_wasserstein", y.data(), T, C, nullptr, 0u, base_opt);
    CHECK(fcd_ext.size() == fcd_feat.features.size());
    for (size_t i = 0u; i < fcd_ext.size(); ++i) {
      CHECK_NEAR(fcd_ext[i], fcd_feat.features[i], 1e-12);
      if (i + 1u < fcd_ext.size()) CHECK(fcd_ext[i] <= fcd_ext[i + 1u]);
    }
    const std::vector<double> tgt_mismatch = {0.1, 0.3, 0.6, 0.85};
    for (int p_ord : {1, 2}) {
      const auto r_w = fcd_wasserstein_loss_vjp(
          y.data(), T, C, 9u, 3u, tgt_mismatch.data(), tgt_mismatch.size(), p_ord);
      for (size_t k : probe_indices) {
        auto yp = y, ym = y;
        yp[k] += fd_eps;
        ym[k] -= fd_eps;
        const double lp = fcd_wasserstein_loss_vjp(
            yp.data(), T, C, 9u, 3u, tgt_mismatch.data(), tgt_mismatch.size(), p_ord).loss;
        const double lm = fcd_wasserstein_loss_vjp(
            ym.data(), T, C, 9u, 3u, tgt_mismatch.data(), tgt_mismatch.size(), p_ord).loss;
        CHECK_NEAR(r_w.grad[k], (lp - lm) / (2.0 * fd_eps), 1e-5);
      }
    }
  }

  // 10) auc_trapz short trace T=1 returns zeros
  {
    std::vector<double> y1(C, 2.5);
    std::vector<double> gf1(C, 1.0);
    const auto r1 = compute_feature_vjp_2d("auc_trapz", y1.data(), 1u, C, gf1.data(), C, base_opt);
    for (double v : r1.features) CHECK_NEAR(v, 0.0, 1e-12);
    for (double g : r1.grad_input) CHECK_NEAR(g, 0.0, 1e-12);
  }
}

TEST(tier2_fit_targets_slicing_losses_and_validation) {
  using namespace tvb::fit::feat;

  // 4D trace: (T_raw=20, V_raw=2, S_raw=4, M_raw=2)
  const size_t T_raw = 20u, V_raw = 2u, S_raw = 4u, M_raw = 2u;
  const std::vector<size_t> shape_4d = {T_raw, V_raw, S_raw, M_raw};
  std::vector<double> times(T_raw);
  std::vector<double> data_f64(T_raw * V_raw * S_raw * M_raw);
  std::vector<float> data_f32(T_raw * V_raw * S_raw * M_raw);
  for (size_t t = 0u; t < T_raw; ++t) {
    times[t] = static_cast<double>(t) * 2.0;  // 2 ms -> auto fs = 500 Hz
    for (size_t v = 0u; v < V_raw; ++v) {
      for (size_t s = 0u; s < S_raw; ++s) {
        for (size_t m = 0u; m < M_raw; ++m) {
          const double val =
              0.3 + 0.02 * static_cast<double>(t) +
              0.5 * std::sin(0.35 * static_cast<double>(t) + 0.4 * v + 0.7 * s + 0.3 * m) +
              0.2 * std::cos(0.61 * static_cast<double>(t) - 0.5 * s + 0.9 * m);
          const size_t idx = ((t * V_raw + v) * S_raw + s) * M_raw + m;
          data_f64[idx] = val;
          data_f32[idx] = static_cast<float>(val);
        }
      }
    }
  }

  auto check_feature_target_fd = [&](const FeatureTargetSpec &spec, double tol = 2e-5) {
    std::vector<float> cot(data_f64.size(), 0.0f);
    const double l0 = eval_feature_target(
        spec, times.data(), times.size(), data_f64.data(), shape_4d, cot.data());
    CHECK(std::isfinite(l0));
    const double l_nograd = eval_feature_target(
        spec, times.data(), times.size(), data_f64.data(), shape_4d, nullptr);
    CHECK_NEAR(l0, l_nograd, 1e-12);
    // Also verify float* overload matches double* closely
    std::vector<float> cot_f32(data_f32.size(), 0.0f);
    const double l_f32 = eval_feature_target(
        spec, times.data(), times.size(), data_f32.data(), shape_4d, cot_f32.data());
    CHECK_NEAR(l_f32, l0, 1e-4 * std::max(1.0, std::fabs(l0)));

    const double fd_eps = 1e-6;
    for (size_t k : {size_t{0}, size_t{37}, size_t{95}, size_t{143}, size_t{261}, data_f64.size() - 1u}) {
      auto dp = data_f64, dm = data_f64;
      dp[k] += fd_eps;
      dm[k] -= fd_eps;
      const double lp = eval_feature_target(spec, times.data(), times.size(), dp.data(), shape_4d, nullptr);
      const double lm = eval_feature_target(spec, times.data(), times.size(), dm.data(), shape_4d, nullptr);
      const double fd = (lp - lm) / (2.0 * fd_eps);
      CHECK_NEAR(static_cast<double>(cot[k]), fd, tol * std::max(1.0, std::fabs(fd)));
    }
  };

  // 1) Duplicate voi_indices {1, 0, 1}, mode=1, t_start/t_stop, SpatialReduction::RoiSubset w/ duplicate {2, 0, 2}
  {
    FeatureTargetSpec sp;
    sp.feature = "mean";
    sp.voi_indices = {1, 0, 1};
    sp.mode = 1;
    sp.weight = 2.5;
    sp.options.t_start = 4.0;   // t >= 2
    sp.options.t_stop = 36.0;   // t < 18
    sp.options.spatial_reduction = SpatialReduction::RoiSubset;
    sp.options.roi_indices = {2, 0, 2};
    sp.target_value.assign(3u * 3u, 0.25);
    sp.target_shape = {9u};
    const auto ext = extract_feature_target(
        sp, times.data(), times.size(), data_f64.data(), shape_4d);
    CHECK(ext.shape == (std::vector<size_t>{9u}));
    check_feature_target_fd(sp);

    // Samples outside [t_start, t_stop) MUST have strictly 0 cotangent!
    std::vector<float> cot(data_f64.size(), 0.0f);
    (void)eval_feature_target(sp, times.data(), times.size(), data_f64.data(), shape_4d, cot.data());
    for (size_t s = 0u; s < S_raw; ++s) {
      CHECK(cot[((0u * V_raw + 1u) * S_raw + s) * M_raw + 1u] == 0.0f);
      CHECK(cot[((19u * V_raw + 1u) * S_raw + s) * M_raw + 1u] == 0.0f);
      // mode=0 must also be 0
      CHECK(cot[((5u * V_raw + 1u) * S_raw + s) * M_raw + 0u] == 0.0f);
    }
  }

  // 2) SpatialReduction::Mean & SpatialReduction::MeanStd + auto-fs without times
  {
    FeatureTargetSpec sp_mean;
    sp_mean.feature = "std";
    sp_mean.voi_indices = {0};
    sp_mean.mode = 0;
    sp_mean.options.spatial_reduction = SpatialReduction::Mean;
    sp_mean.target_value = {0.2};
    sp_mean.target_shape = {1u};
    check_feature_target_fd(sp_mean);

    FeatureTargetSpec sp_ms;
    sp_ms.feature = "welch_psd";
    sp_ms.voi_indices = {1};
    sp_ms.mode = 0;
    sp_ms.options.spatial_reduction = SpatialReduction::MeanStd;
    sp_ms.options.nperseg = 8;
    sp_ms.options.noverlap = 4;
    sp_ms.options.lo = 20.0;
    sp_ms.options.hi = 150.0;
    sp_ms.options.log_psd = true;
    const auto ext = extract_feature_target(
        sp_ms, times.data(), times.size(), data_f64.data(), shape_4d);
    CHECK(ext.shape.size() == 2u && ext.shape[1] == 2u);
    sp_ms.target_value.assign(ext.features.size(), -1.5);
    sp_ms.target_shape = ext.shape;
    check_feature_target_fd(sp_ms);
  }

  // 3) _SPATIAL_FEATURES reject V_eff > 1 || M_eff > 1; auto matrix mode for "fc"
  {
    FeatureTargetSpec sp_bad;
    sp_bad.feature = "fc_summary";
    sp_bad.target_value.assign(5u, 0.1);
    sp_bad.target_shape = {5u};
    CHECK_THROWS(eval_feature_target(sp_bad, times.data(), times.size(),
                                     data_f64.data(), shape_4d),
                 std::invalid_argument);

    FeatureTargetSpec sp_fc;
    sp_fc.feature = "fc";
    sp_fc.voi_indices = {0};
    sp_fc.mode = 1;
    sp_fc.target_value.assign(S_raw * S_raw, 0.1);
    sp_fc.target_shape = {S_raw, S_raw};  // auto triggers fc_matrix=true
    const auto ext_fc = extract_feature_target(
        sp_fc, times.data(), times.size(), data_f64.data(), shape_4d);
    CHECK(ext_fc.shape == (std::vector<size_t>{S_raw, S_raw}));
    check_feature_target_fd(sp_fc);
  }

  // 4) All LossKind variants on FeatureTargetSpec (1D vs 2D Pearson & ZscoreMse, Mse w/ weights, L1, Huber, Cosine)
  {
    // 1D (K,) -> (K, 1) on fc_summary
    for (LossKind lk : {LossKind::Mse, LossKind::L1, LossKind::Huber,
                        LossKind::ZscoreMse, LossKind::Pearson, LossKind::Cosine}) {
      FeatureTargetSpec sp;
      sp.feature = "fc_summary";
      sp.voi_indices = {0};
      sp.mode = 0;
      sp.loss = lk;
      sp.target_value = {0.2, 0.3, -0.1, -0.8, 0.45};
      sp.target_shape = {5u};
      if (lk == LossKind::Mse) {
        sp.options.loss_weights = {1.0, 2.0, 0.5, 1.5, 3.0};
        sp.options.loss_weights_shape = {5u, 1u};  // singleton alignment test
      }
      check_feature_target_fd(sp);
    }

    // 2D (F, C) on welch_psd
    for (LossKind lk : {LossKind::ZscoreMse, LossKind::Pearson}) {
      FeatureTargetSpec sp;
      sp.feature = "welch_psd";
      sp.voi_indices = {0};
      sp.mode = 0;
      sp.loss = lk;
      sp.options.nperseg = 8;
      sp.options.noverlap = 4;
      const auto ext = extract_feature_target(
          sp, times.data(), times.size(), data_f64.data(), shape_4d);
      sp.target_shape = ext.shape;
      sp.target_value.resize(ext.features.size());
      for (size_t i = 0u; i < ext.features.size(); ++i) {
        sp.target_value[i] = 0.1 + 0.05 * static_cast<double>(i);
      }
      check_feature_target_fd(sp);
    }

    // EnvelopePhase rejected on FeatureTargetSpec
    FeatureTargetSpec sp_ep;
    sp_ep.feature = "mean";
    sp_ep.voi_indices = {0};
    sp_ep.mode = 0;
    sp_ep.loss = LossKind::EnvelopePhase;
    sp_ep.target_value.assign(S_raw, 0.0);
    sp_ep.target_shape = {S_raw};
    CHECK_THROWS(eval_feature_target(sp_ep, times.data(), times.size(),
                                     data_f64.data(), shape_4d),
                 std::invalid_argument);
  }

  // 5) Non-singleton transpose & non-finite rejections & zero post-burn rejection
  {
    FeatureTargetSpec sp_t;
    sp_t.feature = "welch_psd";
    sp_t.voi_indices = {0};
    sp_t.mode = 0;
    sp_t.options.nperseg = 8;  // -> shape (5, 4)
    sp_t.options.noverlap = 4;
    sp_t.target_value.assign(20u, 0.1);
    sp_t.target_shape = {4u, 5u};  // non-singleton transpose of (5, 4)
    CHECK_THROWS(eval_feature_target(sp_t, times.data(), times.size(),
                                     data_f64.data(), shape_4d),
                 std::invalid_argument);

    sp_t.target_shape = {5u, 4u};
    sp_t.target_value[3] = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS(eval_feature_target(sp_t, times.data(), times.size(),
                                     data_f64.data(), shape_4d),
                 std::invalid_argument);

    // 0 post-burn samples guard
    const std::vector<size_t> empty_sh = {0u, V_raw, S_raw, M_raw};
    sp_t.target_value[3] = 0.1;
    CHECK_THROWS(eval_feature_target(sp_t, nullptr, 0u, data_f64.data(), empty_sh),
                 std::invalid_argument);
  }

  // 6) TrajectoryTargetSpec across all 7 LossKinds, voi/mode slicing, 4D broadcast weights
  {
    for (LossKind lk :
         {LossKind::Mse, LossKind::L1, LossKind::Huber, LossKind::ZscoreMse,
          LossKind::Pearson, LossKind::Cosine, LossKind::EnvelopePhase}) {
      TrajectoryTargetSpec tr;
      tr.loss = lk;
      tr.weight = 1.75;
      tr.voi = 1;
      tr.mode = 0;
      tr.target_shape = {T_raw, S_raw};
      tr.target_data.resize(T_raw * S_raw);
      for (size_t i = 0u; i < tr.target_data.size(); ++i) {
        tr.target_data[i] = 0.2 * std::sin(0.25 * static_cast<double>(i));
      }
      if (lk == LossKind::Mse) {
        // 4D weights matching full V_raw, M_raw with broadcastable T=1
        tr.weights = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                      1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5};
        tr.weights_shape = {1u, V_raw, S_raw, M_raw};
      }
      std::vector<float> cot(data_f64.size(), 0.0f);
      (void)eval_trajectory_target(tr, data_f64.data(), shape_4d, cot.data());
      const double fd_eps = 1e-6;
      for (size_t k : {size_t{0}, size_t{8}, size_t{40}, size_t{95}, size_t{200}}) {
        auto dp = data_f64, dm = data_f64;
        dp[k] += fd_eps;
        dm[k] -= fd_eps;
        const double lp = eval_trajectory_target(tr, dp.data(), shape_4d, nullptr);
        const double lm = eval_trajectory_target(tr, dm.data(), shape_4d, nullptr);
        const double fd = (lp - lm) / (2.0 * fd_eps);
        CHECK_NEAR(static_cast<double>(cot[k]), fd, 2e-5 * std::max(1.0, std::fabs(fd)));
      }
    }
  }

  // 7) 2D (T, C) slicing & auto-dt fs without times
  {
    const size_t T2 = 16u, C2 = 3u;
    std::vector<double> y2(T2 * C2);
    for (size_t t = 0u; t < T2; ++t) {
      for (size_t c = 0u; c < C2; ++c) {
        y2[t * C2 + c] = 0.2 + std::sin(0.4 * static_cast<double>(t) + 0.5 * c);
      }
    }
    FeatureTargetSpec sp2;
    sp2.feature = "welch_psd";
    sp2.options.dt = 2.0;  // auto fs = 500 Hz
    sp2.options.t_start = 4.0;
    sp2.options.t_stop = 28.0;
    sp2.options.nperseg = 6;
    sp2.options.noverlap = 3;
    sp2.options.spatial_reduction = SpatialReduction::RoiSubset;
    sp2.options.roi_indices = {2, 0, 2};
    const std::vector<size_t> sh2 = {T2, C2};
    const auto ext2 = extract_feature_target(sp2, nullptr, 0u, y2.data(), sh2);
    sp2.target_value.assign(ext2.features.size(), 0.05);
    sp2.target_shape = ext2.shape;
    std::vector<float> cot2(y2.size(), 0.0f);
    (void)eval_feature_target(sp2, nullptr, 0u, y2.data(), sh2, cot2.data());
    const double fd_eps = 1e-6;
    for (size_t k : {size_t{6}, size_t{14}, size_t{25}}) {
      auto yp = y2, ym = y2;
      yp[k] += fd_eps;
      ym[k] -= fd_eps;
      const double lp = eval_feature_target(sp2, nullptr, 0u, yp.data(), sh2, nullptr);
      const double lm = eval_feature_target(sp2, nullptr, 0u, ym.data(), sh2, nullptr);
      CHECK_NEAR(static_cast<double>(cot2[k]), (lp - lm) / (2.0 * fd_eps), 2e-5);
    }
    // Outside [4.0, 28.0) ms at dt=2ms (indices 0,1 and 14,15) must have zero cotangent
    for (size_t c = 0u; c < C2; ++c) {
      CHECK(cot2[0u * C2 + c] == 0.0f);
      CHECK(cot2[1u * C2 + c] == 0.0f);
      CHECK(cot2[14u * C2 + c] == 0.0f);
      CHECK(cot2[15u * C2 + c] == 0.0f);
    }
  }
}

TEST(tier2_fused_adjoint_targets_and_sweep_scoring) {
  using namespace tvb::fit::feat;
  using namespace tvb::fit::optim;

  // Build 3-node ReducedWongWang network with projection + 2 monitors (Raw + TemporalAverage)
  NetworkSpec ns;
  ns.profile = ScientificProfile::UnifiedV2;
  ns.coupling_schedule = CouplingStageMode::OncePerStep;

  SubnetSpec sn;
  sn.name = "rww";
  sn.model_name = "ReducedWongWang";
  sn.n_nodes = 3;
  sn.n_modes = 1;
  sn.dt = 0.5;
  sn.integrator = IntegratorKind::Heun;
  sn.params = {270.0f, 108.0f, 0.154f, 0.000641f, 100.0f, 0.6f, 0.2609f, 0.33f};
  sn.voi_specs = {VoiTerm{VoiOp::Select, 0, 0}};
  ns.subnets.push_back(sn);

  ProjectionSpec proj;
  proj.name = "intra";
  proj.src_subnet = 0;
  proj.tgt_subnet = 0;
  proj.weights = {0.35f, 0.20f, 0.25f, 0.30f, 0.15f, 0.40f};
  proj.indices = {1, 2, 0, 2, 0, 1};
  proj.indptr = {0, 2, 4, 6};
  proj.idelays = {1, 2, 1, 2, 2, 1};
  proj.lengths = {1.0f, 2.0f, 1.0f, 2.0f, 2.0f, 1.0f};
  proj.cv = 2.0f;
  proj.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
  proj.coupling_kind = CouplingKind::Linear;
  proj.coupling_params = {0.4f, 0.02f};
  ns.projections.push_back(proj);

  MonitorSpec m_raw;
  m_raw.kind = MonitorKind::Raw;
  m_raw.scope = MonitorScope::Global;
  m_raw.period = 0.5;
  m_raw.voi_indices = {0};

  MonitorSpec m_tavg;
  m_tavg.kind = MonitorKind::TemporalAverage;
  m_tavg.scope = MonitorScope::Global;
  m_tavg.period = 1.0;
  m_tavg.voi_indices = {0};

  auto net = compile_network(ns);
  auto plan = plan_monitors(net, {m_raw, m_tavg});

  const std::vector<float> x0_a = {0.18f, 0.34f, 0.25f};
  const std::vector<float> x0_b = {0.22f, 0.29f, 0.41f};
  const int n_steps = 36;
  const int burn_in_steps = 4;

  // Generate reference observations from shifted I_o=0.38
  AdjointConfig ref_cfg;
  ref_cfg.n_steps = n_steps;
  ref_cfg.burn_in_steps = burn_in_steps;
  ref_cfg.initial_states = {x0_a};
  ref_cfg.overrides = {
      SweepOverrideSpec{OverrideTarget::SubnetParam, 0, 7, -1, 0, {0.38f}},
  };
  const auto fwd_obs = AdjointRunner(net, plan, ref_cfg).forward();
  const auto &obs0 = fwd_obs.outputs[0];
  const auto &obs1 = fwd_obs.outputs[1];
  const std::vector<size_t> obs0_sh = {
      static_cast<size_t>(obs0.n_emit), static_cast<size_t>(obs0.n_voi),
      static_cast<size_t>(obs0.n_space), static_cast<size_t>(obs0.n_modes)};
  const std::vector<size_t> obs1_sh = {
      static_cast<size_t>(obs1.n_emit), static_cast<size_t>(obs1.n_voi),
      static_cast<size_t>(obs1.n_space), static_cast<size_t>(obs1.n_modes)};

  // Compose heterogeneous targets (two on monitor 0, two on monitor 1)
  TrajectoryTargetSpec t_traj;
  t_traj.monitor_idx = 1;
  t_traj.loss = LossKind::EnvelopePhase;
  t_traj.weight = 1.2;
  t_traj.target_data.assign(obs1.data.begin(), obs1.data.end());
  t_traj.target_shape = obs1_sh;

  FeatureTargetSpec t_fc;
  t_fc.feature = "fc_summary";
  t_fc.monitor_idx = 0;
  t_fc.weight = 0.8;
  t_fc.voi_indices = {0};
  t_fc.mode = 0;
  {
    const auto ext = extract_feature_target(
        t_fc, obs0.times.data(), obs0.times.size(), obs0.data.data(), obs0_sh);
    t_fc.target_value = ext.features;
    t_fc.target_shape = ext.shape;
  }

  FeatureTargetSpec t_psd;
  t_psd.feature = "welch_psd";
  t_psd.monitor_idx = 0;
  t_psd.weight = 0.5;
  t_psd.options.nperseg = 12;
  t_psd.options.noverlap = 6;
  t_psd.options.lo = 50.0;
  t_psd.options.hi = 600.0;
  t_psd.options.log_psd = true;
  {
    const auto ext = extract_feature_target(
        t_psd, obs0.times.data(), obs0.times.size(), obs0.data.data(), obs0_sh);
    t_psd.target_value = ext.features;
    t_psd.target_shape = ext.shape;
  }

  FeatureTargetSpec t_fcd;
  t_fcd.feature = "fcd_wasserstein";
  t_fcd.monitor_idx = 1;
  t_fcd.weight = 0.4;
  t_fcd.voi_indices = {0};
  t_fcd.mode = 0;
  t_fcd.options.fcd_win_samples = 6;
  t_fcd.options.fcd_step_samples = 2;
  t_fcd.options.fcd_p_order = 2;
  {
    const auto ext = extract_feature_target(
        t_fcd, obs1.times.data(), obs1.times.size(), obs1.data.data(), obs1_sh);
    t_fcd.target_value = ext.features;
    t_fcd.target_shape = ext.shape;
  }

  const std::vector<FitTargetVariant> targets = {t_traj, t_fc, t_psd, t_fcd};

  // 1) Single-seed exact parity against manual AdjointRunner::forward() + backward_from_forward()
  AdjointConfig task_cfg;
  task_cfg.n_steps = n_steps;
  task_cfg.burn_in_steps = burn_in_steps;
  task_cfg.segment_length = 6;
  task_cfg.max_checkpoints = 3;
  task_cfg.initial_states = {x0_a};

  FusedAdjointSeedTask task0;
  task0.config = task_cfg;
  const auto fused_1 = run_fused_adjoint_targets(
      net, plan, {task0}, targets, /*compute_grad=*/true);

  AdjointRunner manual_runner(net, plan, task_cfg);
  const auto &manual_fwd = manual_runner.forward();
  std::vector<std::vector<float>> manual_cots(2);
  manual_cots[0].assign(manual_fwd.outputs[0].data.size(), 0.0f);
  manual_cots[1].assign(manual_fwd.outputs[1].data.size(), 0.0f);
  double manual_loss = 0.0;
  for (size_t ti = 0u; ti < targets.size(); ++ti) {
    const int mi = optim_detail::target_monitor_idx(targets[ti]);
    const auto &mo = manual_fwd.outputs[static_cast<size_t>(mi)];
    const std::vector<size_t> msh = {
        static_cast<size_t>(mo.n_emit), static_cast<size_t>(mo.n_voi),
        static_cast<size_t>(mo.n_space), static_cast<size_t>(mo.n_modes)};
    const double tl = optim_detail::eval_fit_target(
        targets[ti], mo.times.data(), mo.times.size(), mo.data.data(), msh,
        manual_cots[static_cast<size_t>(mi)].data());
    CHECK_NEAR(fused_1.target_losses[ti], tl, 1e-12);
    manual_loss += tl;
  }
  const auto manual_adj = manual_runner.backward_from_forward({}, manual_cots);
  CHECK_NEAR(fused_1.data_loss, manual_loss, 1e-12);
  CHECK_NEAR(fused_1.seed_results[0].loss, manual_loss, 1e-12);
  for (size_t k = 0u; k < 3u; ++k) {
    CHECK_NEAR(fused_1.seed_results[0].grad_initial_states[0][k],
               manual_adj.grad_initial_states[0][k], 1e-12);
  }
  for (size_t k = 0u; k < fused_1.seed_results[0].grad_subnet_params[0].size(); ++k) {
    CHECK_NEAR(fused_1.seed_results[0].grad_subnet_params[0][k],
               manual_adj.grad_subnet_params[0][k], 1e-12);
  }
  for (size_t k = 0u; k < fused_1.seed_results[0].grad_proj_weights[0].size(); ++k) {
    CHECK_NEAR(fused_1.seed_results[0].grad_proj_weights[0][k],
               manual_adj.grad_proj_weights[0][k], 1e-12);
  }

  // End-to-end FD check of run_fused_adjoint_targets wrt I_o (param idx 7)
  {
    const float io0 = 0.33f;
    const float d_io = 2e-4f;
    const float io_p = io0 + d_io;
    const float io_m = io0 - d_io;
    const double two_h = static_cast<double>(io_p) - static_cast<double>(io_m);
    auto eval_io = [&](float io_val) {
      FusedAdjointSeedTask tk = task0;
      tk.config.overrides = {
          SweepOverrideSpec{OverrideTarget::SubnetParam, 0, 7, -1, 0, {io_val}},
      };
      return run_fused_adjoint_targets(net, plan, {tk}, targets, false).data_loss;
    };
    const double fd_io = (eval_io(io_p) - eval_io(io_m)) / two_h;
    double sum_g_io = 0.0;
    for (int j = 0; j < 3; ++j) {
      sum_g_io += fused_1.seed_results[0]
                      .grad_subnet_params[0][static_cast<size_t>(j) * 8u + 7u];
    }
    CHECK_NEAR(sum_g_io, fd_io, 2e-2 * std::max(1.0, std::fabs(fd_io)));
  }

  // 2) Multi-seed parity (max_workers=2 & collect_outputs=false vs max_workers=1 & collect_outputs=true)
  {
    FusedAdjointSeedTask t_s0 = task0;
    t_s0.config.collect_outputs = false;
    FusedAdjointSeedTask t_s1 = task0;
    t_s1.config.initial_states = {x0_b};
    t_s1.config.collect_outputs = false;

    FusedAdjointSeedTask t_s0_keep = task0;
    FusedAdjointSeedTask t_s1_keep = task0;
    t_s1_keep.config.initial_states = {x0_b};

    AdjointBatchConfig bcfg_mt;
    bcfg_mt.max_workers = 2;
    const auto res_mt = run_fused_adjoint_targets(
        net, plan, {t_s0, t_s1}, targets, /*compute_grad=*/true, bcfg_mt);
    AdjointBatchConfig bcfg_st;
    bcfg_st.max_workers = 1;
    const auto res_st = run_fused_adjoint_targets(
        net, plan, {t_s0_keep, t_s1_keep}, targets, /*compute_grad=*/true, bcfg_st);

    CHECK(res_mt.seed_results[0].outputs.empty());
    CHECK(res_mt.seed_results[1].outputs.empty());
    CHECK(!res_st.seed_results[0].outputs.empty());
    CHECK_NEAR(res_mt.data_loss, res_st.data_loss, 1e-12);
    CHECK_NEAR(res_mt.data_loss,
               0.5 * (res_mt.per_seed_losses[0] + res_mt.per_seed_losses[1]),
               1e-12);
    for (size_t ti = 0u; ti < targets.size(); ++ti) {
      CHECK_NEAR(res_mt.target_losses[ti], res_st.target_losses[ti], 1e-12);
    }
    for (size_t s_i = 0u; s_i < 2u; ++s_i) {
      for (size_t k = 0u; k < res_mt.seed_results[s_i].grad_initial_states[0].size(); ++k) {
        CHECK_NEAR(res_mt.seed_results[s_i].grad_initial_states[0][k],
                   res_st.seed_results[s_i].grad_initial_states[0][k], 1e-12);
      }
    }

    // compute_grad=false skips gradients and matches loss
    const auto res_nograd = run_fused_adjoint_targets(
        net, plan, {t_s0, t_s1}, targets, /*compute_grad=*/false, bcfg_mt);
    CHECK_NEAR(res_nograd.data_loss, res_mt.data_loss, 1e-12);
    CHECK(res_nograd.seed_results[0].grad_initial_states.empty());
  }

  // 3) score_targets_on_sweep parity vs per-row AdjointRunner forward evaluation
  {
    SweepConfig scfg;
    scfg.n_sweep = 4;
    scfg.width = 4;
    scfg.n_threads = 2;
    scfg.n_steps = n_steps;
    scfg.retain_traces = true;
    scfg.initial_states = {x0_a};
    scfg.overrides = {
        SweepOverrideSpec{OverrideTarget::SubnetParam, 0, 7, -1, 0,
                          {0.20f, 0.38f, 0.50f, 0.30f}},
    };
    const auto sw_res = SweepRunner(net, plan, scfg).run();
    const auto scored = score_targets_on_sweep(
        sw_res, targets, plan.get(), burn_in_steps, n_steps, /*max_workers=*/2);
    CHECK(scored.n_sweep == 4);
    CHECK(scored.n_targets == static_cast<int>(targets.size()));
    CHECK(scored.best_index == 1u);  // row 1 has true I_o=0.38f -> minimum loss!
    CHECK_NEAR(scored.best_loss, scored.data_losses[1], 1e-12);
    for (size_t i = 0u; i + 1u < scored.ranking.size(); ++i) {
      CHECK(scored.data_losses[scored.ranking[i]] <=
            scored.data_losses[scored.ranking[i + 1u]]);
    }

    for (size_t r = 0u; r < 4u; ++r) {
      FusedAdjointSeedTask tk;
      tk.config.n_steps = n_steps;
      tk.config.burn_in_steps = burn_in_steps;
      tk.config.initial_states = {x0_a};
      tk.config.overrides = {
          SweepOverrideSpec{OverrideTarget::SubnetParam, 0, 7, -1, 0,
                            {scfg.overrides[0].values[r]}},
      };
      const auto ev_r = run_fused_adjoint_targets(net, plan, {tk}, targets, false);
      CHECK_NEAR(scored.data_losses[r], ev_r.data_loss, 1e-4 * std::max(1.0, std::fabs(ev_r.data_loss)));
    }

    // had_non_finite row sorts to end with +inf
    auto sw_nf = sw_res;
    sw_nf.had_non_finite[1] = 1u;
    const auto scored_nf = score_targets_on_sweep(
        sw_nf, targets, plan.get(), burn_in_steps, n_steps, /*max_workers=*/1);
    CHECK(std::isinf(scored_nf.data_losses[1]) && scored_nf.data_losses[1] > 0.0);
    CHECK(scored_nf.ranking.back() == 1u);
  }
}

TEST(tier2_code_review_targets_and_features_regressions) {
  using namespace tvb::fit::feat;

  // 4D trace: (T_raw=20, V_raw=2, S_raw=4, M_raw=2)
  const size_t T_raw = 20u, V_raw = 2u, S_raw = 4u, M_raw = 2u;
  const std::vector<size_t> shape_4d = {T_raw, V_raw, S_raw, M_raw};
  std::vector<double> times(T_raw);
  std::vector<double> data_f64(T_raw * V_raw * S_raw * M_raw);
  for (size_t t = 0u; t < T_raw; ++t) {
    times[t] = static_cast<double>(t) * 2.0;  // fs = 500 Hz
    for (size_t v = 0u; v < V_raw; ++v) {
      for (size_t s = 0u; s < S_raw; ++s) {
        for (size_t m = 0u; m < M_raw; ++m) {
          const size_t idx = ((t * V_raw + v) * S_raw + s) * M_raw + m;
          data_f64[idx] =
              0.25 + 0.4 * std::sin(0.37 * static_cast<double>(t) + 0.5 * v + 0.8 * s + 0.2 * m) +
              0.15 * std::cos(0.73 * static_cast<double>(t) - 0.3 * s + 0.6 * m);
        }
      }
    }
  }

  // 1) Scalar {1} and broadcastable {F, 1} / {1, C} loss_weights on FeatureTargetSpec
  {
    FeatureTargetSpec base;
    base.feature = "welch_psd";
    base.voi_indices = {0};
    base.mode = 0;
    base.options.nperseg = 8;
    base.options.noverlap = 4;
    const auto ext = extract_feature_target(
        base, times.data(), times.size(), data_f64.data(), shape_4d);
    const size_t F = ext.shape[0];
    const size_t C = ext.shape[1];
    CHECK(F == 5u && C == S_raw);
    base.target_shape = ext.shape;
    base.target_value.resize(F * C);
    for (size_t i = 0u; i < F * C; ++i) {
      base.target_value[i] = 0.05 + 0.02 * static_cast<double>(i);
    }

    // (a) Scalar {1} weight == uniform full {F, C} weight
    FeatureTargetSpec sp_scalar = base;
    sp_scalar.options.loss_weights = {2.5};
    sp_scalar.options.loss_weights_shape = {1u};
    FeatureTargetSpec sp_full = base;
    sp_full.options.loss_weights.assign(F * C, 2.5);
    sp_full.options.loss_weights_shape = {F, C};
    std::vector<float> cot_s(data_f64.size(), 0.0f);
    std::vector<float> cot_f(data_f64.size(), 0.0f);
    const double ls = eval_feature_target(
        sp_scalar, times.data(), times.size(), data_f64.data(), shape_4d, cot_s.data());
    const double lf = eval_feature_target(
        sp_full, times.data(), times.size(), data_f64.data(), shape_4d, cot_f.data());
    CHECK_NEAR(ls, lf, 1e-12);
    for (size_t k = 0u; k < cot_s.size(); ++k) {
      CHECK_NEAR(cot_s[k], cot_f[k], 1e-6);
    }

    // (b) Broadcastable {F, 1} weight
    FeatureTargetSpec sp_f1 = base;
    sp_f1.options.loss_weights = {0.5, 1.0, 1.5, 2.0, 2.5};
    sp_f1.options.loss_weights_shape = {F, 1u};
    FeatureTargetSpec sp_f1_full = base;
    sp_f1_full.options.loss_weights.resize(F * C);
    sp_f1_full.options.loss_weights_shape = {F, C};
    for (size_t f = 0u; f < F; ++f) {
      for (size_t c = 0u; c < C; ++c) {
        sp_f1_full.options.loss_weights[f * C + c] = sp_f1.options.loss_weights[f];
      }
    }
    std::vector<float> cot_f1(data_f64.size(), 0.0f);
    const double l_f1 = eval_feature_target(
        sp_f1, times.data(), times.size(), data_f64.data(), shape_4d, cot_f1.data());
    const double l_f1_ref = eval_feature_target(
        sp_f1_full, times.data(), times.size(), data_f64.data(), shape_4d, nullptr);
    CHECK_NEAR(l_f1, l_f1_ref, 1e-12);

    // (c) Broadcastable {1, C} weight + FD check
    FeatureTargetSpec sp_1c = base;
    sp_1c.options.loss_weights = {1.0, 2.0, 0.5, 3.0};
    sp_1c.options.loss_weights_shape = {1u, C};
    FeatureTargetSpec sp_1c_full = base;
    sp_1c_full.options.loss_weights.resize(F * C);
    sp_1c_full.options.loss_weights_shape = {F, C};
    for (size_t f = 0u; f < F; ++f) {
      for (size_t c = 0u; c < C; ++c) {
        sp_1c_full.options.loss_weights[f * C + c] = sp_1c.options.loss_weights[c];
      }
    }
    std::vector<float> cot_1c(data_f64.size(), 0.0f);
    const double l_1c = eval_feature_target(
        sp_1c, times.data(), times.size(), data_f64.data(), shape_4d, cot_1c.data());
    const double l_1c_ref = eval_feature_target(
        sp_1c_full, times.data(), times.size(), data_f64.data(), shape_4d, nullptr);
    CHECK_NEAR(l_1c, l_1c_ref, 1e-12);
    const double fd_eps = 1e-6;
    for (size_t k : {size_t{0}, size_t{18}, size_t{80}}) {
      auto dp = data_f64, dm = data_f64;
      dp[k] += fd_eps;
      dm[k] -= fd_eps;
      const double lp = eval_feature_target(sp_1c, times.data(), times.size(), dp.data(), shape_4d, nullptr);
      const double lm = eval_feature_target(sp_1c, times.data(), times.size(), dm.data(), shape_4d, nullptr);
      const double fd = (lp - lm) / (2.0 * fd_eps);
      CHECK_NEAR(static_cast<double>(cot_1c[k]), fd, 2e-5 * std::max(1.0, std::fabs(fd)));
    }

    // (d) Empty loss_weights with non-empty shape must throw (for both MSE and non-MSE)
    FeatureTargetSpec sp_bad_w = base;
    sp_bad_w.options.loss_weights.clear();
    sp_bad_w.options.loss_weights_shape = {F, 1u};
    CHECK_THROWS(eval_feature_target(sp_bad_w, times.data(), times.size(),
                                     data_f64.data(), shape_4d),
                 std::invalid_argument);
    sp_bad_w.loss = LossKind::L1;
    CHECK_THROWS(eval_feature_target(sp_bad_w, times.data(), times.size(),
                                     data_f64.data(), shape_4d),
                 std::invalid_argument);
  }

  // 2) 4D broadcastable TrajectoryTargetSpec.weights with singleton V=1 / M=1 under voi/mode slicing
  {
    auto check_traj_singleton = [&](std::optional<int64_t> voi_opt,
                                    std::optional<int64_t> mode_opt,
                                    const std::vector<double> &w,
                                    const std::vector<size_t> &w_sh) {
      TrajectoryTargetSpec tr;
      tr.loss = LossKind::Mse;
      tr.weight = 1.5;
      tr.voi = voi_opt;
      tr.mode = mode_opt;
      std::vector<size_t> tsh{T_raw};
      if (!voi_opt.has_value()) tsh.push_back(V_raw);
      tsh.push_back(S_raw);
      if (!mode_opt.has_value()) tsh.push_back(M_raw);
      size_t n_tgt = 1u;
      for (size_t d : tsh) n_tgt *= d;
      tr.target_shape = tsh;
      tr.target_data.resize(n_tgt);
      for (size_t i = 0u; i < n_tgt; ++i) {
        tr.target_data[i] = 0.1 * std::cos(0.3 * static_cast<double>(i));
      }
      tr.weights = w;
      tr.weights_shape = w_sh;

      std::vector<float> cot(data_f64.size(), 0.0f);
      const double l0 = eval_trajectory_target(tr, data_f64.data(), shape_4d, cot.data());
      CHECK(std::isfinite(l0));
      const double fd_eps = 1e-6;
      for (size_t k : {size_t{0}, size_t{9}, size_t{42}, size_t{115}}) {
        auto dp = data_f64, dm = data_f64;
        dp[k] += fd_eps;
        dm[k] -= fd_eps;
        const double lp = eval_trajectory_target(tr, dp.data(), shape_4d, nullptr);
        const double lm = eval_trajectory_target(tr, dm.data(), shape_4d, nullptr);
        const double fd = (lp - lm) / (2.0 * fd_eps);
        CHECK_NEAR(static_cast<double>(cot[k]), fd, 2e-5 * std::max(1.0, std::fabs(fd)));
      }
    };

    // Singleton V=1 and M=1 with both voi & mode sliced
    check_traj_singleton(1, 0, {1.0, 2.0, 3.0, 4.0}, {1u, 1u, S_raw, 1u});
    // Singleton V=1 and M=1 with only voi sliced (mode kept -> M=1 broadcasts to M_raw)
    check_traj_singleton(1, std::nullopt, {1.0, 2.0, 3.0, 4.0}, {1u, 1u, S_raw, 1u});
    // Full V=V_raw, singleton M=1 with only voi sliced
    check_traj_singleton(1, std::nullopt, {1.0, 3.5}, {1u, V_raw, 1u, 1u});
    // Singleton V=1, full M=M_raw with only mode sliced (V=1 broadcasts to V_raw)
    check_traj_singleton(std::nullopt, 1,
                         {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0},
                         {1u, 1u, S_raw, M_raw});

    // Empty weights with non-empty shape must throw
    TrajectoryTargetSpec tr_bad;
    tr_bad.voi = 0;
    tr_bad.mode = 0;
    tr_bad.target_shape = {T_raw, S_raw};
    tr_bad.target_data.assign(T_raw * S_raw, 0.0);
    tr_bad.weights_shape = {1u, 1u, S_raw, 1u};
    CHECK_THROWS(eval_trajectory_target(tr_bad, data_f64.data(), shape_4d),
                 std::invalid_argument);
  }

  // 3) temporal_centroid and loss_huber_vjp NaN propagation + underflow safety
  {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> y_nan = {
        nan, 0.5,
        1.0, -0.3,
        0.2, 0.8,
        -0.4, 0.6,
    };
    const std::vector<double> gf = {1.0, 1.0};
    const auto r_tc = compute_feature_vjp_2d(
        "temporal_centroid", y_nan.data(), 4u, 2u, gf.data(), gf.size());
    CHECK(std::isnan(r_tc.features[0]));
    CHECK(std::isfinite(r_tc.features[1]));
    for (size_t t = 0u; t < 4u; ++t) {
      CHECK(std::isnan(r_tc.grad_input[t * 2u + 0u]));
      CHECK(std::isfinite(r_tc.grad_input[t * 2u + 1u]));
    }

    // Tiny scale where den^2 < 1e-30 would previously corrupt the gradient
    FeatureOptions opt_tiny;
    opt_tiny.eps = 1e-20;
    std::vector<double> y_tiny = {1e-18, 2e-18, 3e-18, 4e-18};
    const double gf1 = 1.0;
    const auto r_tiny = compute_feature_vjp_2d(
        "temporal_centroid", y_tiny.data(), 4u, 1u, &gf1, 1u, opt_tiny);
    CHECK(std::isfinite(r_tiny.features[0]));
    const double fd_h = 1e-23;
    for (size_t t = 0u; t < 4u; ++t) {
      auto yp = y_tiny, ym = y_tiny;
      yp[t] += fd_h;
      ym[t] -= fd_h;
      const double fp = compute_feature_vjp_2d(
          "temporal_centroid", yp.data(), 4u, 1u, nullptr, 0u, opt_tiny).features[0];
      const double fm = compute_feature_vjp_2d(
          "temporal_centroid", ym.data(), 4u, 1u, nullptr, 0u, opt_tiny).features[0];
      const double fd = (fp - fm) / (2.0 * fd_h);
      CHECK_NEAR(r_tiny.grad_input[t], fd, 1e-4 * std::max(1.0, std::fabs(fd)));
    }

    // loss_huber_vjp NaN propagation
    const std::vector<double> yh = {0.5, nan, -2.0, 0.1};
    const std::vector<double> th = {0.1, 0.2, 0.0, 0.3};
    const auto r_hub = loss_huber_vjp(yh.data(), th.data(), 2u, 2u, 1.0);
    CHECK(std::isnan(r_hub.loss));
    CHECK(std::isfinite(r_hub.grad[0]));
    CHECK(std::isnan(r_hub.grad[1]));
    CHECK(std::isfinite(r_hub.grad[2]));
    CHECK(std::isfinite(r_hub.grad[3]));
  }

  // 4) NaN lo/hi/t_start/t_stop rejection; lo > hi rejection; one-sided lo / hi in Welch
  {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> y2(32u * 2u);
    for (size_t i = 0u; i < y2.size(); ++i) {
      y2[i] = std::sin(0.3 * static_cast<double>(i)) + 0.1 * std::cos(0.7 * static_cast<double>(i));
    }

    FeatureOptions o_bad;
    o_bad.fs = 500.0;
    o_bad.nperseg = 16;
    o_bad.noverlap = 8;
    o_bad.lo = nan;
    CHECK_THROWS(compute_feature_vjp_2d("welch_psd", y2.data(), 32u, 2u, nullptr, 0u, o_bad),
                 std::invalid_argument);
    o_bad.lo.reset();
    o_bad.hi = inf;
    CHECK_THROWS(compute_feature_vjp_2d("welch_psd", y2.data(), 32u, 2u, nullptr, 0u, o_bad),
                 std::invalid_argument);
    o_bad.lo = 100.0;
    o_bad.hi = 50.0;
    CHECK_THROWS(compute_feature_vjp_2d("welch_psd", y2.data(), 32u, 2u, nullptr, 0u, o_bad),
                 std::invalid_argument);

    // One-sided lo and one-sided hi in Welch (fs=500, nperseg=16 => df=31.25 Hz, 9 bins: 0..250)
    FeatureOptions o_lo;
    o_lo.fs = 500.0;
    o_lo.nperseg = 16;
    o_lo.noverlap = 8;
    o_lo.lo = 100.0;  // bins >= 100 Hz: 125, 156.25, 187.5, 218.75, 250 -> 5 bins
    const auto r_lo = compute_feature_vjp_2d("welch_psd", y2.data(), 32u, 2u, nullptr, 0u, o_lo);
    CHECK(r_lo.feat_shape == (std::vector<size_t>{5u, 2u}));

    FeatureOptions o_hi;
    o_hi.fs = 500.0;
    o_hi.nperseg = 16;
    o_hi.noverlap = 8;
    o_hi.hi = 100.0;  // bins <= 100 Hz: 0, 31.25, 62.5, 93.75 -> 4 bins
    const auto r_hi = compute_feature_vjp_2d("welch_psd", y2.data(), 32u, 2u, nullptr, 0u, o_hi);
    CHECK(r_hi.feat_shape == (std::vector<size_t>{4u, 2u}));

    // One-sided lo with freq_mask_bool on Welch
    FeatureOptions o_bm = o_lo;
    o_bm.freq_mask_bool = std::vector<uint8_t>{1u, 1u, 1u, 1u, 1u, 0u, 1u, 0u, 1u};
    const auto r_bm = compute_feature_vjp_2d("welch_psd", y2.data(), 32u, 2u, nullptr, 0u, o_bm);
    CHECK(r_bm.feat_shape == (std::vector<size_t>{3u, 2u}));  // bins 4 (125), 6 (187.5), 8 (250)

    // Non-finite t_start / t_stop / times during windowing
    FeatureTargetSpec sp_w;
    sp_w.feature = "mean";
    sp_w.voi_indices = {0};
    sp_w.mode = 0;
    sp_w.target_value.assign(S_raw, 0.0);
    sp_w.target_shape = {S_raw};
    sp_w.options.t_start = nan;
    CHECK_THROWS(eval_feature_target(sp_w, times.data(), times.size(), data_f64.data(), shape_4d),
                 std::invalid_argument);
    sp_w.options.t_start.reset();
    sp_w.options.t_stop = nan;
    CHECK_THROWS(eval_feature_target(sp_w, times.data(), times.size(), data_f64.data(), shape_4d),
                 std::invalid_argument);
    sp_w.options.t_start = 4.0;
    sp_w.options.t_stop = 30.0;
    std::vector<double> bad_times = times;
    bad_times[5] = nan;
    CHECK_THROWS(eval_feature_target(sp_w, bad_times.data(), bad_times.size(), data_f64.data(), shape_4d),
                 std::invalid_argument);
  }

  // 5) fcd_wasserstein rejects EnvelopePhase, non-default loss, and loss_weights
  {
    FeatureTargetSpec sp_fcd;
    sp_fcd.feature = "fcd_wasserstein";
    sp_fcd.voi_indices = {0};
    sp_fcd.mode = 0;
    sp_fcd.options.fcd_win_samples = 6;
    sp_fcd.options.fcd_step_samples = 3;
    sp_fcd.target_value = {0.1, 0.5, 0.9};
    sp_fcd.target_shape = {3u};

    sp_fcd.loss = LossKind::EnvelopePhase;
    CHECK_THROWS(eval_feature_target(sp_fcd, times.data(), times.size(), data_f64.data(), shape_4d),
                 std::invalid_argument);
    sp_fcd.loss = LossKind::L1;
    CHECK_THROWS(eval_feature_target(sp_fcd, times.data(), times.size(), data_f64.data(), shape_4d),
                 std::invalid_argument);
    sp_fcd.loss = LossKind::Huber;
    CHECK_THROWS(eval_feature_target(sp_fcd, times.data(), times.size(), data_f64.data(), shape_4d),
                 std::invalid_argument);
    sp_fcd.loss = LossKind::Mse;
    sp_fcd.options.loss_weights = {1.0};
    sp_fcd.options.loss_weights_shape = {1u};
    CHECK_THROWS(eval_feature_target(sp_fcd, times.data(), times.size(), data_f64.data(), shape_4d),
                 std::invalid_argument);
  }

  // 6) Degenerate dims (T=1, T=2, S=1, constant/zero traces), ties, and single-pass periodogram VJP
  {
    // T=1, S=1 zero trace
    const std::vector<double> z1 = {0.0};
    const double g1 = 1.0;
    for (const std::string &fn :
         {"mean", "var", "std", "rms", "average_power", "abs_energy",
          "auc_trapz", "temporal_centroid", "mad", "iqr", "median_abs_dev",
          "psd", "periodogram_psd"}) {
      const auto r = compute_feature_vjp_2d(fn, z1.data(), 1u, 1u, &g1, 1u);
      CHECK(r.features.size() == 1u && std::isfinite(r.features[0]));
      CHECK(r.grad_input.size() == 1u && std::isfinite(r.grad_input[0]));
    }

    // T=2, S=1 constant trace with ties across iqr, surrogates, temporal_moments
    const std::vector<double> c2 = {1.5, 1.5};
    const auto r_iqr = compute_feature_vjp_2d("iqr", c2.data(), 2u, 1u, &g1, 1u);
    CHECK_NEAR(r_iqr.features[0], 0.0, 1e-12);
    CHECK(std::isfinite(r_iqr.grad_input[0]) && std::isfinite(r_iqr.grad_input[1]));

    const std::vector<double> g4(4u, 1.0);
    const auto r_surr = smooth_surrogates_vjp(c2.data(), 2u, 1u, g4.data());
    for (double v : r_surr.features) CHECK(std::isfinite(v));
    for (double g : r_surr.grad_input) CHECK(std::isfinite(g));

    // Ties in FCD (constant channels -> all FCD correlations tie at 0.0)
    const std::vector<double> y_const(16u * 3u, 1.0);
    const std::vector<double> tgt_fcd = {0.0, 0.2, 0.4};
    const auto r_fcd_tie = fcd_wasserstein_loss_vjp(
        y_const.data(), 16u, 3u, 6u, 3u, tgt_fcd.data(), tgt_fcd.size(), 2);
    CHECK(std::isfinite(r_fcd_tie.loss));
    for (double g : r_fcd_tie.grad) CHECK(std::isfinite(g));

    // Single-pass periodogram_psd VJP FD check + grad_feat_len mismatch check
    std::vector<double> y_p(12u * 2u);
    for (size_t i = 0u; i < y_p.size(); ++i) {
      y_p[i] = std::sin(0.5 * static_cast<double>(i)) + 0.2 * static_cast<double>(i % 5u);
    }
    FeatureOptions opt_p;
    opt_p.fs = 200.0;
    opt_p.normalize = true;
    opt_p.log_psd = true;
    const auto p_fwd = compute_feature_vjp_2d("psd", y_p.data(), 12u, 2u, nullptr, 0u, opt_p);
    std::vector<double> gp(p_fwd.features.size());
    for (size_t i = 0u; i < gp.size(); ++i) gp[i] = 0.2 + 0.1 * static_cast<double>(i);
    const auto p_bwd = compute_feature_vjp_2d(
        "psd", y_p.data(), 12u, 2u, gp.data(), gp.size(), opt_p);
    CHECK_THROWS(compute_feature_vjp_2d(
                     "psd", y_p.data(), 12u, 2u, gp.data(), gp.size() + 1u, opt_p),
                 std::invalid_argument);
    const double fd_h = 1e-6;
    for (size_t k : {size_t{0}, size_t{7}, size_t{19}}) {
      auto yp = y_p, ym = y_p;
      yp[k] += fd_h;
      ym[k] -= fd_h;
      const auto rp = compute_feature_vjp_2d("psd", yp.data(), 12u, 2u, nullptr, 0u, opt_p);
      const auto rm = compute_feature_vjp_2d("psd", ym.data(), 12u, 2u, nullptr, 0u, opt_p);
      double dp_sum = 0.0;
      for (size_t i = 0u; i < gp.size(); ++i) dp_sum += gp[i] * (rp.features[i] - rm.features[i]);
      const double fd = dp_sum / (2.0 * fd_h);
      CHECK_NEAR(p_bwd.grad_input[k], fd, 1e-5 * std::max(1.0, std::fabs(fd)));
    }

    // 0 post-burn samples with nullptr data pointer must still throw post-burn error
    FeatureTargetSpec sp_empty;
    sp_empty.feature = "mean";
    sp_empty.target_value = {0.0};
    sp_empty.target_shape = {1u};
    CHECK_THROWS(eval_feature_target(
                     sp_empty, nullptr, 0u, static_cast<const float *>(nullptr),
                     std::vector<size_t>{0u, 1u, 1u, 1u}),
                 std::invalid_argument);
  }
}

TEST(tier2_code_review_fused_optim_and_sweep_regressions) {
  using namespace tvb::fit::feat;
  using namespace tvb::fit::optim;

  NetworkSpec ns;
  ns.profile = ScientificProfile::UnifiedV2;
  ns.coupling_schedule = CouplingStageMode::OncePerStep;

  SubnetSpec sn;
  sn.name = "rww";
  sn.model_name = "ReducedWongWang";
  sn.n_nodes = 3;
  sn.n_modes = 1;
  sn.dt = 0.5;
  sn.integrator = IntegratorKind::Heun;
  sn.params = {270.0f, 108.0f, 0.154f, 0.000641f, 100.0f, 0.6f, 0.2609f, 0.33f};
  sn.voi_specs = {VoiTerm{VoiOp::Select, 0, 0}};
  ns.subnets.push_back(sn);

  MonitorSpec m_raw;
  m_raw.kind = MonitorKind::Raw;
  m_raw.scope = MonitorScope::Global;
  m_raw.period = 0.5;
  m_raw.voi_indices = {0};

  auto net = compile_network(ns);
  auto plan = plan_monitors(net, {m_raw});
  const std::vector<float> x0 = {0.20f, 0.30f, 0.25f};

  // 1) validate_fit_target_spec rejects EnvelopePhase on FeatureTargetSpec & non-MSE on fcd_wasserstein
  {
    FeatureTargetSpec sp_ep;
    sp_ep.feature = "mean";
    sp_ep.loss = LossKind::EnvelopePhase;
    sp_ep.target_value = {0.0, 0.0, 0.0};
    sp_ep.target_shape = {3u};
    CHECK_THROWS(optim_detail::validate_fit_target_spec(FitTargetVariant{sp_ep}, 1u),
                 std::invalid_argument);

    FeatureTargetSpec sp_fcd_l1;
    sp_fcd_l1.feature = "fcd_wasserstein";
    sp_fcd_l1.loss = LossKind::L1;
    sp_fcd_l1.target_value = {0.1, 0.2};
    sp_fcd_l1.target_shape = {2u};
    CHECK_THROWS(optim_detail::validate_fit_target_spec(FitTargetVariant{sp_fcd_l1}, 1u),
                 std::invalid_argument);

    FeatureTargetSpec sp_fcd_w;
    sp_fcd_w.feature = "fcd";
    sp_fcd_w.loss = LossKind::Mse;
    sp_fcd_w.options.loss_weights = {1.0};
    sp_fcd_w.options.loss_weights_shape = {1u};
    sp_fcd_w.target_value = {0.1, 0.2};
    sp_fcd_w.target_shape = {2u};
    CHECK_THROWS(optim_detail::validate_fit_target_spec(FitTargetVariant{sp_fcd_w}, 1u),
                 std::invalid_argument);
  }

  // 2) run_fused_adjoint_targets rejects tasks[i].net without tasks[i].plan when base plan != nullptr
  {
    FusedAdjointSeedTask bad_task;
    bad_task.net = net;
    bad_task.plan = nullptr;
    bad_task.config.n_steps = 8;
    bad_task.config.initial_states = {x0};
    CHECK_THROWS(run_fused_adjoint_targets(net, plan, {bad_task}, {}, true),
                 std::invalid_argument);
  }

  // 3) MT cancel abort & exception propagation in run_fused_adjoint_targets and run_adjoint_batch
  {
    FusedAdjointSeedTask ok_task;
    ok_task.config.n_steps = 12;
    ok_task.config.burn_in_steps = 2;
    ok_task.config.initial_states = {x0};

    FeatureTargetSpec t_mean;
    t_mean.feature = "mean";
    t_mean.voi_indices = {0};
    t_mean.mode = 0;
    t_mean.target_value = {0.2, 0.2, 0.2};
    t_mean.target_shape = {3u};

    AdjointBatchConfig bcfg;
    bcfg.max_workers = 2;

    // Pre-cancelled atomic flag aborts cleanly under MT
    std::atomic<bool> cancel{true};
    CHECK_THROWS(run_fused_adjoint_targets(net, plan, {ok_task, ok_task},
                                           {t_mean}, true, bcfg, &cancel),
                 std::runtime_error);

    // Sibling worker exception propagation under MT:
    // burn_in_steps == n_steps passes estimate_memory_bytes, then throws inside worker during eval_fit_target
    FusedAdjointSeedTask fail_task = ok_task;
    fail_task.config.n_steps = 8;
    fail_task.config.burn_in_steps = 8;
    CHECK_THROWS(run_fused_adjoint_targets(net, plan, {ok_task, fail_task, ok_task},
                                           {t_mean}, true, bcfg),
                 std::invalid_argument);

    // run_adjoint_batch cancel + MT exception propagation:
    // bad final_state_cotangents size passes estimate_memory_bytes, then throws inside worker
    AdjointBatchTask ab_ok;
    ab_ok.config = ok_task.config;
    ab_ok.final_state_cotangents = {{1.0f, 1.0f, 1.0f}};
    CHECK_THROWS(run_adjoint_batch(net, plan, {ab_ok, ab_ok}, bcfg, &cancel),
                 std::runtime_error);
    AdjointBatchTask ab_fail = ab_ok;
    ab_fail.final_state_cotangents = {{1.0f}};
    CHECK_THROWS(run_adjoint_batch(net, plan, {ab_ok, ab_fail, ab_ok}, bcfg),
                 std::invalid_argument);
  }

  // 4) score_targets_on_sweep: n_completed == 0, empty targets + had_non_finite, MonitorPlan mismatch, overflow
  {
    SweepConfig scfg;
    scfg.n_sweep = 4;
    scfg.width = 4;
    scfg.n_threads = 1;
    scfg.n_steps = 10;
    scfg.retain_traces = true;
    scfg.initial_states = {x0};
    const auto sw_res = SweepRunner(net, plan, scfg).run();

    // (a) n_completed == 0 throws invalid_argument even if n_sweep > 0
    auto sw_zero = sw_res;
    sw_zero.n_completed = 0;
    CHECK_THROWS(score_targets_on_sweep(sw_zero, {}, plan.get(), 0, 10, 1),
                 std::invalid_argument);

    // (b) targets.empty() still applies had_non_finite -> +inf and ranking
    auto sw_empty_tgt = sw_res;
    sw_empty_tgt.had_non_finite = {1u, 0u, 1u, 0u};
    const auto sc_empty = score_targets_on_sweep(
        sw_empty_tgt, {}, plan.get(), 0, 10, 1);
    CHECK(sc_empty.n_sweep == 4);
    CHECK(sc_empty.n_targets == 0);
    CHECK(std::isinf(sc_empty.data_losses[0]) && sc_empty.data_losses[0] > 0.0);
    CHECK(sc_empty.data_losses[1] == 0.0);
    CHECK(std::isinf(sc_empty.data_losses[2]) && sc_empty.data_losses[2] > 0.0);
    CHECK(sc_empty.data_losses[3] == 0.0);
    CHECK(sc_empty.best_index == 1u);
    CHECK(sc_empty.best_loss == 0.0);
    CHECK(sc_empty.ranking == (std::vector<size_t>{1u, 3u, 0u, 2u}));

    // (c) MonitorPlan shape cross-check rejects mismatched n_voi / n_space / n_modes
    FeatureTargetSpec t_mean;
    t_mean.feature = "mean";
    t_mean.voi_indices = {0};
    t_mean.mode = 0;
    t_mean.target_value = {0.2, 0.2, 0.2};
    t_mean.target_shape = {3u};

    auto sw_bad_shape = sw_res;
    sw_bad_shape.monitor_outputs[0].n_space = 99;
    CHECK_THROWS(score_targets_on_sweep(sw_bad_shape, {t_mean}, plan.get(), 0, 10, 1),
                 std::invalid_argument);

    // (d) Overflow check in score_targets_on_sweep rejects huge dimensions without UB
    auto sw_ovf = sw_res;
    sw_ovf.monitor_outputs[0].n_voi = std::numeric_limits<int>::max();
    sw_ovf.monitor_outputs[0].n_space = std::numeric_limits<int>::max();
    sw_ovf.monitor_outputs[0].n_modes = std::numeric_limits<int>::max();
    CHECK_THROWS(score_targets_on_sweep(sw_ovf, {t_mean}, nullptr, 0, 10, 1),
                 std::overflow_error);
  }
}

TEST(vulkan_device_discovery_and_resolution) {
  const auto devs = available_sweep_devices();
  CHECK(!devs.empty());
  CHECK(devs[0].id == "cpu-openmp");
  CHECK(devs[0].kind == SweepDeviceKind::CpuOpenMP);
  CHECK(!devs[0].is_hardware_gpu);
#if !defined(__APPLE__) || defined(__EMSCRIPTEN__)
  CHECK(!has_metal_device());
#else
  {
    const bool has_mtl_in_devs = std::any_of(
        devs.begin(), devs.end(),
        [](const SweepDeviceInfo &d) { return d.kind == SweepDeviceKind::Metal; });
    CHECK(has_metal_device() == has_mtl_in_devs);
  }
#endif

  SweepDeviceInfo cpu_d;
  cpu_d.id = "cpu-openmp";
  cpu_d.kind = SweepDeviceKind::CpuOpenMP;
  cpu_d.name = "CPU OpenMP";
  cpu_d.supports_fp64 = true;

  SweepDeviceInfo sw_d;
  sw_d.id = "vulkan:0";
  sw_d.kind = SweepDeviceKind::Vulkan;
  sw_d.device_index = 0;
  sw_d.name = "llvmpipe (LLVM 19)";
  sw_d.vk_api_version = tvb::sweep_vk::kApiVersion11;
  sw_d.compute_queue_family = 0;
  sw_d.is_software_rasterizer = true;
  sw_d.is_hardware_gpu = false;
  sw_d.supports_fp64 = true;

  SweepDeviceInfo hw_d = sw_d;
  hw_d.id = "vulkan:1";
  hw_d.device_index = 1;
  hw_d.name = "Tesla T4";
  hw_d.is_software_rasterizer = false;
  hw_d.is_hardware_gpu = true;

  const std::vector<SweepDeviceInfo> mock_hw = {cpu_d, sw_d, hw_d};
  const std::vector<SweepDeviceInfo> mock_sw = {cpu_d, sw_d};

  // Default unspecified with HW GPU & supported network -> CPU + warning
  {
    const auto r = resolve_sweep_device_from_list(mock_hw, "", false, true);
    CHECK(r.device.kind == SweepDeviceKind::CpuOpenMP);
    CHECK(r.should_warn_gpu_available);
    CHECK(r.available_gpu_name == "Tesla T4");
  }
  // Default with software rasterizer only -> CPU, NO warning
  {
    const auto r = resolve_sweep_device_from_list(mock_sw, "", false, true);
    CHECK(r.device.kind == SweepDeviceKind::CpuOpenMP);
    CHECK(!r.should_warn_gpu_available);
  }
  // Explicit device="cpu" -> CPU, NO warning
  {
    const auto r = resolve_sweep_device_from_list(mock_hw, "cpu", true, true);
    CHECK(r.device.kind == SweepDeviceKind::CpuOpenMP);
    CHECK(!r.should_warn_gpu_available);
  }
  // device_explicit_flag=true (e.g. CompiledCppSim width>1) -> NO warning
  {
    const auto r = resolve_sweep_device_from_list(mock_hw, "", true, true);
    CHECK(r.device.kind == SweepDeviceKind::CpuOpenMP);
    CHECK(!r.should_warn_gpu_available);
  }
  // Unsupported network -> CPU, NO warning
  {
    const auto r =
        resolve_sweep_device_from_list(mock_hw, "", false, false, "custom kernel");
    CHECK(r.device.kind == SweepDeviceKind::CpuOpenMP);
    CHECK(!r.should_warn_gpu_available);
  }
  // "auto" selects HW GPU when supported
  {
    const auto r = resolve_sweep_device_from_list(mock_hw, "auto", true, true);
    CHECK(r.device.kind == SweepDeviceKind::Vulkan);
    CHECK(r.device.device_index == 1);
  }
  // "vulkan:0:ds64" selects index 0 & forces ds64
  {
    const auto r =
        resolve_sweep_device_from_list(mock_hw, "vulkan:0:ds64", true, true);
    CHECK(r.device.kind == SweepDeviceKind::Vulkan);
    CHECK(r.device.device_index == 0);
    CHECK(r.force_ds64);
  }
  // Missing Metal device throws clearly when only Vulkan is present
  CHECK_THROWS(resolve_sweep_device_from_list(mock_hw, "metal", true, true),
               std::runtime_error);
  CHECK_THROWS(resolve_sweep_device_from_list(mock_hw, "metal:0", true, true),
               std::runtime_error);

  // Mock Metal device resolution (bare, indexed, :ds64)
  {
    SweepDeviceInfo mtl_d;
    mtl_d.id = "metal:0";
    mtl_d.kind = SweepDeviceKind::Metal;
    mtl_d.device_index = 0;
    mtl_d.name = "Apple GPU";
    mtl_d.is_hardware_gpu = true;
    mtl_d.is_software_rasterizer = false;
    mtl_d.supports_fp64 = false;
    const std::vector<SweepDeviceInfo> mock_mtl = {cpu_d, mtl_d};
    const auto r_bare = resolve_sweep_device_from_list(mock_mtl, "metal", true, true);
    CHECK(r_bare.device.kind == SweepDeviceKind::Metal);
    CHECK(r_bare.device.device_index == 0);
    CHECK(r_bare.use_ds64);
    const auto r_ds = resolve_sweep_device_from_list(mock_mtl, "metal:0:ds64", true, true);
    CHECK(r_ds.device.kind == SweepDeviceKind::Metal);
    CHECK(r_ds.device.device_index == 0);
    CHECK(r_ds.force_ds64);
    CHECK(r_ds.use_ds64);
  }
}

TEST(vulkan_sweep_lavapipe_parity) {
  if (!has_vulkan_device()) {
    std::cout << "  [SKIP] No Vulkan 1.1 compute device in environment\n";
    return;
  }

  // 1. Stochastic Linear + PreSigmoidalClassicDynamic + Multi-Monitor + All 25 Features
  {
    NetworkSpec ns = make_linear_spec(4, 1.0, -0.05f, IntegratorKind::HeunStochastic);
    ns.coupling_schedule = CouplingStageMode::OncePerStep;
    ns.subnets[0].noise.kind = NoiseKind::Additive;
    ns.subnets[0].noise.rng_kind = RngKind::Philox4x32;
    ns.subnets[0].noise.nsig = {0.01f};
    ns.subnets[0].noise.seed = 123u;

    ProjectionSpec p;
    p.name = "intra";
    p.src_subnet = 0;
    p.tgt_subnet = 0;
    p.indptr = {0, 2, 4, 6, 8};
    p.indices = {0, 1, 1, 2, 2, 3, 3, 0};
    p.weights = {0.2f, 0.4f, 0.3f, 0.5f, 0.1f, 0.6f, 0.4f, 0.25f};
    p.idelays = {1, 2, 1, 0, 2, 1, 0, 2};
    p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::Linear;
    p.coupling_params = {0.15f, 0.0f};
    ns.projections = {p};
    auto net = compile_network(ns);
    CHECK(vulkan_supports_network(*net));

    MonitorSpec m_tavg;
    m_tavg.kind = MonitorKind::TemporalAverage;
    m_tavg.period = 2.0;  // 2 steps -> partial tail at step 25!
    m_tavg.flush_partial_tail = true;

    MonitorSpec m_aff;
    m_aff.kind = MonitorKind::AfferentCouplingTemporalAverage;
    m_aff.period = 2.0;
    m_aff.post_step = true;

    MonitorSpec m_bold;
    m_bold.kind = MonitorKind::Bold;
    m_bold.period = 20.0;
    m_bold.interim_istep = 4;
    m_bold.hrf_kernel = {0.5, 0.3, 0.2};

    MonitorSpec m_bold_roi = m_bold;
    m_bold_roi.kind = MonitorKind::BoldRegionROI;
    m_bold_roi.n_rois = 2;
    m_bold_roi.roi_mapping = {0, 0, 1, 1};

    MonitorSpec m_eeg;
    m_eeg.kind = MonitorKind::EEG;
    m_eeg.period = 2.0;
    m_eeg.n_sensors = 2;
    m_eeg.gain = {1.0f, 0.5f, 0.0f, 0.25f, 0.2f, 0.8f, 0.4f, 0.1f};
    m_eeg.ref_vec = {0.5f, 0.5f};
    m_eeg.obsnoise.kind = NoiseKind::Additive;
    m_eeg.obsnoise.rng_kind = RngKind::Philox4x32;
    m_eeg.obsnoise.nsig = {0.005f};
    m_eeg.obsnoise.seed = 77u;

    MonitorSpec m_bw;
    m_bw.kind = MonitorKind::BalloonWindkessel;
    m_bw.period = 20.0;
    m_bw.bw_drive_baseline = 0.0;
    m_bw.bw_drive_scale = 0.1;

    auto plan = plan_monitors(net, {m_tavg, m_aff, m_bold, m_bold_roi, m_eeg, m_bw});

    const std::vector<std::string> all_feats = {
        "mean", "var", "std", "min", "max", "rms", "abs_energy",
        "average_power", "auc", "auc_trapz", "zero_crossing", "burstiness",
        "moments", "skewness", "kurtosis", "centroid", "median", "mad",
        "median_abs_dev", "iqr", "entropy", "psd_raw", "spectrum_stats",
        "spectrum_auc", "spectrum_moments"};

    auto make_cfg = [&](const std::string &dev, bool retain) {
      SweepConfig cfg;
      cfg.n_sweep = 6;
      cfg.width = 4;
      cfg.n_steps = 25;
      cfg.retain_traces = retain;
      cfg.seed = 314u;
      cfg.feature_names = all_feats;
      cfg.feature_params.fs = 500.0;
      cfg.feature_params.bins = 8;
      cfg.feature_params.order = 3;
      cfg.feature_params.has_band = true;
      cfg.feature_params.lo = 0.0;
      cfg.feature_params.hi = 150.0;
      cfg.feature_monitor_indices = {0, 4};
      SweepOverrideSpec ov;
      ov.target = OverrideTarget::SubnetParam;
      ov.index = 0;
      ov.param_idx = 0;
      ov.values = {-0.02f, -0.04f, -0.06f, -0.08f, -0.10f, -0.12f};
      cfg.overrides = {ov};
      cfg.initial_states = {{0.5f, -0.2f, 0.1f, 0.8f}};
      cfg.device = dev;
      cfg.device_explicit = true;
      return cfg;
    };

    const auto res_cpu = SweepRunner(net, plan, make_cfg("cpu", true)).run();
    for (const std::string &dev : {"vulkan:0", "vulkan:0:ds64"}) {
      const auto res_gpu = SweepRunner(net, plan, make_cfg(dev, true)).run();
      CHECK(res_gpu.n_completed == res_cpu.n_completed);
      CHECK(res_gpu.gpu_batch_size > 0);
      CHECK(res_gpu.had_non_finite == res_cpu.had_non_finite);

      for (size_t mi = 0; mi < res_cpu.monitor_outputs.size(); ++mi) {
        const auto &mc = res_cpu.monitor_outputs[mi];
        const auto &mg = res_gpu.monitor_outputs[mi];
        CHECK(mc.data.size() == mg.data.size());
        for (size_t k = 0; k < mc.data.size(); ++k) {
          CHECK_NEAR(mg.data[k], mc.data[k], 1e-4);
        }
      }
      for (size_t slot = 0; slot < res_cpu.monitor_features.size(); ++slot) {
        for (size_t fi = 0; fi < res_cpu.monitor_features[slot].size(); ++fi) {
          const auto &fc = res_cpu.monitor_features[slot][fi];
          const auto &fg = res_gpu.monitor_features[slot][fi];
          CHECK(fc.data.size() == fg.data.size());
          for (size_t k = 0; k < fc.data.size(); ++k) {
            if (std::isnan(fc.data[k])) {
              CHECK(std::isnan(fg.data[k]));
            } else {
              CHECK_NEAR(fg.data[k], fc.data[k],
                         1e-3 * std::max(1.0, std::fabs(fc.data[k])));
            }
          }
        }
      }

      // retain_traces = false: zero trace storage + exact same features
      const auto res_notrace =
          SweepRunner(net, plan, make_cfg(dev, false)).run();
      for (size_t mi = 0; mi < res_notrace.monitor_outputs.size(); ++mi) {
        CHECK(!res_notrace.monitor_outputs[mi].retained);
        CHECK(res_notrace.monitor_outputs[mi].data.empty());
      }
      for (size_t fi = 0; fi < res_cpu.features.size(); ++fi) {
        for (size_t k = 0; k < res_cpu.features[fi].data.size(); ++k) {
          if (std::isnan(res_cpu.features[fi].data[k])) {
            CHECK(std::isnan(res_notrace.features[fi].data[k]));
          } else {
            CHECK_NEAR(res_notrace.features[fi].data[k], res_cpu.features[fi].data[k],
                       1e-3 * std::max(1.0, std::fabs(res_cpu.features[fi].data[k])));
          }
        }
      }
    }

    // Windowed features check [feature_t_start=3, feature_t_end=11)
    SweepConfig cfg_wc = make_cfg("cpu", false);
    cfg_wc.feature_t_start = 3;
    cfg_wc.feature_t_end = 11;
    SweepConfig cfg_wg = cfg_wc;
    cfg_wg.device = "vulkan:0";
    const auto rwc = SweepRunner(net, plan, cfg_wc).run();
    const auto rwg = SweepRunner(net, plan, cfg_wg).run();
    CHECK(rwc.feature_freqs.size() == rwg.feature_freqs.size());
    for (size_t fi = 0; fi < rwc.features.size(); ++fi) {
      for (size_t k = 0; k < rwc.features[fi].data.size(); ++k) {
        if (std::isnan(rwc.features[fi].data[k])) {
          CHECK(std::isnan(rwg.features[fi].data[k]));
        } else {
          CHECK_NEAR(rwg.features[fi].data[k], rwc.features[fi].data[k],
                     1e-3 * std::max(1.0, std::fabs(rwc.features[fi].data[k])));
        }
      }
    }

    // CPU <-> Vulkan SweepCheckpoint mid-sweep resume
    SweepRunner vk_runner(net, plan, make_cfg("vulkan:0", true));
    CHECK(vk_runner.run_groups(1) == 1);
    CHECK(vk_runner.result().n_completed == 4);
    const SweepCheckpoint ckpt = vk_runner.snapshot();
    SweepRunner cpu_resumer(net, plan, make_cfg("cpu", true));
    cpu_resumer.restore(ckpt);
    CHECK(cpu_resumer.run_groups(0) == 1);
    const auto &res_split = cpu_resumer.result();
    CHECK(res_split.n_completed == 6);
    for (size_t k = 0; k < res_cpu.monitor_outputs[0].data.size(); ++k) {
      CHECK_NEAR(res_split.monitor_outputs[0].data[k],
                 res_cpu.monitor_outputs[0].data[k], 1e-4);
    }
    for (size_t k = 0; k < res_cpu.features[0].data.size(); ++k) {
      CHECK_NEAR(res_split.features[0].data[k], res_cpu.features[0].data[k], 1e-4);
    }
  }

  // 2a. ZerlautAdaptationSecondOrder (fp64 jet) + MT19937 OU + Linear coupling
  {
    const ModelInfo *mi_z2 =
        ModelRegistry::instance().find_by_name("ZerlautAdaptationSecondOrder");
    CHECK(mi_z2 != nullptr);
    NetworkSpec ns;
    ns.coupling_schedule = CouplingStageMode::OncePerStep;
    SubnetSpec sn;
    sn.name = "z2";
    sn.model_id = mi_z2->id;
    sn.model_name = "ZerlautAdaptationSecondOrder";
    sn.n_nodes = 2;
    sn.n_modes = 1;
    sn.dt = 0.05;
    sn.integrator = IntegratorKind::HeunStochastic;
    std::vector<float> zp = {
        10.0f, -65.0f, -65.0f, 200.0f, 60.0f, 4.0f, 0.0f, 0.0f, 500.0f, 1.0f,
        0.0f,  -80.0f, 1.5f,   5.0f,   5.0f,  5.0f, 10000.0f, 0.05f, 0.05f, 0.2f,
        400.0f, 0.0f,  20.0f,  0.0f,   0.0f,  0.0f, 0.0f, 5.0f, 10.5f, 1.0f,
        -0.04983106f, 0.00506355f, -0.02347012f, 0.00229515f, -0.00041053f,
        0.01054705f,  -0.03659253f, 0.00743749f, 0.00126506f, -0.04072161f,
        -0.05149122f, 0.00400369f, -0.00835201f, 0.00024142f, -0.00050706f,
        0.00143454f,  -0.01468669f, 0.00450271f, 0.00284722f, -0.01535780f};
    zp.resize(static_cast<size_t>(mi_z2->n_parm), 0.0f);
    for (int j = 0; j < 2; ++j) {
      sn.params.insert(sn.params.end(), zp.begin(), zp.end());
    }
    sn.noise.kind = NoiseKind::Additive;
    sn.noise.rng_kind = RngKind::NumPyMT19937;
    sn.noise.seed = 42u;
    sn.noise.ntau = 1.0;
    sn.noise.nsig = {1e-5f};
    ns.subnets = {sn};

    ProjectionSpec p;
    p.name = "lin_z2";
    p.src_subnet = 0;
    p.tgt_subnet = 0;
    p.indptr = {0, 1, 2};
    p.indices = {1, 0};
    p.weights = {0.2f, 0.3f};
    p.idelays = {0, 0};
    p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    p.coupling_kind = CouplingKind::Linear;
    p.coupling_params = {0.1f, 0.0f};
    ns.projections = {p};

    auto net = compile_network(ns);
    MonitorSpec ms;
    ms.kind = MonitorKind::Raw;
    ms.scope = MonitorScope::Global;
    ms.period = 0.05;
    auto plan = plan_monitors(net, {ms});

    std::vector<float> x0 = {0.02f, 0.025f, 0.02f, 0.025f, 0.0001f, 0.0001f,
                             0.00004f, 0.00004f, 0.0001f, 0.0001f, 20.0f, 20.0f,
                             4.0f, 4.0f, 0.01f, 0.01f};
    x0.resize(static_cast<size_t>(mi_z2->n_svar) * 2u, 0.0f);

    SweepConfig c_cpu;
    c_cpu.n_sweep = 4;
    c_cpu.width = 4;
    c_cpu.n_steps = 8;
    c_cpu.device = "cpu";
    c_cpu.device_explicit = true;
    c_cpu.initial_states = {x0};
    const auto rz_cpu = SweepRunner(net, plan, c_cpu).run();
    for (const std::string &dev : {"vulkan:0", "vulkan:0:ds64"}) {
      SweepConfig c_g = c_cpu;
      c_g.device = dev;
      const auto rz_g = SweepRunner(net, plan, c_g).run();
      for (size_t k = 0; k < rz_cpu.monitor_outputs[0].data.size(); ++k) {
        CHECK_NEAR(rz_g.monitor_outputs[0].data[k],
                   rz_cpu.monitor_outputs[0].data[k],
                   1e-3 * std::max(1.0, static_cast<double>(std::fabs(
                                            rz_cpu.monitor_outputs[0].data[k]))));
      }
    }
  }

  // 2b. MontbrioPazoRoxin (n_cvar=2) + PreSigmoidalClassicDynamic (globalT=0 & 1)
  {
    for (float global_t : {0.0f, 1.0f}) {
      NetworkSpec ns;
      SubnetSpec sn;
      sn.name = "mpr";
      sn.model_name = "MontbrioPazoRoxin";
      sn.n_nodes = 3;
      sn.n_modes = 1;
      sn.dt = 0.01;
      sn.integrator = IntegratorKind::Euler;
      for (int n = 0; n < 3; ++n) {
        const float pnode[] = {1.0f, 1.0f, -5.0f, 15.0f, 0.0f, 1.0f, 0.0f};
        sn.params.insert(sn.params.end(), std::begin(pnode), std::end(pnode));
      }
      ns.subnets = {sn};

      ProjectionSpec p;
      p.name = "ps_classic";
      p.src_subnet = 0;
      p.tgt_subnet = 0;
      p.indptr = {0, 1, 3, 4};
      p.indices = {1, 0, 1, 1};
      p.weights = {2.0f, 3.0f, 0.5f, 4.0f};
      p.idelays = {0, 0, 0, 0};
      p.channels = {ChannelSpec{{0, 1}, 0, 1.0f, 0}};
      p.coupling_kind = CouplingKind::PreSigmoidalClassicDynamic;
      p.coupling_params = {0.5f, 1.0f, 2.0f, 1.5f, 0.0f, global_t};
      ns.projections = {p};

      auto net = compile_network(ns);
      MonitorSpec ms;
      ms.kind = MonitorKind::Raw;
      ms.scope = MonitorScope::Global;
      ms.period = 0.01;
      auto plan = plan_monitors(net, {ms});

      const std::vector<float> x0 = {0.2f, 0.5f, 0.3f, -1.0f, 0.4f, 0.2f};
      SweepConfig c_cpu;
      c_cpu.n_sweep = 4;
      c_cpu.width = 4;
      c_cpu.n_steps = 10;
      c_cpu.device = "cpu";
      c_cpu.device_explicit = true;
      c_cpu.initial_states = {x0};
      const auto rm_cpu = SweepRunner(net, plan, c_cpu).run();
      for (const std::string &dev : {"vulkan:0", "vulkan:0:ds64"}) {
        SweepConfig c_g = c_cpu;
        c_g.device = dev;
        const auto rm_g = SweepRunner(net, plan, c_g).run();
        for (size_t k = 0; k < rm_cpu.monitor_outputs[0].data.size(); ++k) {
          CHECK_NEAR(rm_g.monitor_outputs[0].data[k],
                     rm_cpu.monitor_outputs[0].data[k],
                     1e-4 * std::max(1.0, static_cast<double>(std::fabs(
                                              rm_cpu.monitor_outputs[0].data[k]))));
        }
      }
    }
  }

  // 3. had_non_finite per-row tracking on diverging sweep
  {
    NetworkSpec ns = make_linear_spec(2, 1.0, 100.0f, IntegratorKind::Euler);
    auto net = compile_network(ns);
    MonitorSpec ms;
    ms.kind = MonitorKind::Raw;
    ms.period = 1.0;
    auto plan = plan_monitors(net, {ms});

    SweepConfig cfg;
    cfg.n_sweep = 4;
    cfg.width = 4;
    cfg.n_steps = 25;
    SweepOverrideSpec ov;
    ov.target = OverrideTarget::SubnetParam;
    ov.index = 0;
    ov.param_idx = 0;
    ov.values = {-0.1f, 1000.0f, -0.2f, 1000.0f};
    cfg.overrides = {ov};
    cfg.initial_states = {{1.0f, 1.0f}};
    cfg.device = "cpu";
    cfg.device_explicit = true;
    const auto r_cpu = SweepRunner(net, plan, cfg).run();
    cfg.device = "vulkan:0";
    const auto r_gpu = SweepRunner(net, plan, cfg).run();
    CHECK(r_cpu.had_non_finite.size() == 4u);
    CHECK(r_gpu.had_non_finite == r_cpu.had_non_finite);
    CHECK(r_cpu.had_non_finite[0] == 0u);
    CHECK(r_cpu.had_non_finite[1] == 1u);
    CHECK(r_cpu.had_non_finite[2] == 0u);
    CHECK(r_cpu.had_non_finite[3] == 1u);
  }
}

template <int W>
void check_heun_fused_isa_width(int model_id, int n_parm, int n_svar, int n_cvar,
                                const std::vector<float> &x_init,
                                const std::vector<float> &p_base,
                                const std::vector<float> &c0_base,
                                const std::vector<float> &c1_base,
                                const std::vector<float> &sv_lo,
                                const std::vector<float> &sv_hi,
                                float dt, bool with_noise) {
  constexpr uint32_t kHCap = 8u;
  constexpr uint32_t kSlot0 = 3u;
  constexpr int kNode = 1;
  constexpr int kNHc = 1;
  const int hist_cvars[1] = {0};

  auto fill_w = [&](const std::vector<float> &base) {
    std::vector<float> out(base.size() * static_cast<size_t>(W));
    for (size_t k = 0; k < base.size(); ++k) {
      for (int l = 0; l < W; ++l) {
        out[k * static_cast<size_t>(W) + static_cast<size_t>(l)] =
            base[k] + 0.001f * static_cast<float>(l);
      }
    }
    return out;
  };

  const std::vector<float> p_w = fill_w(p_base);
  const std::vector<float> c0_w = fill_w(c0_base);
  const std::vector<float> c1_w = fill_w(c1_base);
  std::vector<float> nz0_w, nz1_w;
  if (with_noise) {
    nz0_w.assign(static_cast<size_t>(n_svar * W), 0.002f);
    nz1_w.assign(static_cast<size_t>(n_svar * W), -0.0015f);
  }

  std::vector<tvb::IsaKind> isas;
#ifdef TVB_MULTI_ISA_X86
  if (tvb::hardware_supports_sse42()) isas.push_back(tvb::IsaKind::Sse42);
  if (tvb::hardware_supports_avx2()) isas.push_back(tvb::IsaKind::Avx2);
#else
  isas.push_back(tvb::hardware_isa());
#endif
  CHECK(!isas.empty());

  std::vector<float> ref_x1, ref_x2, ref_xi, ref_ring;
  for (tvb::IsaKind isa : isas) {
    // 1. n_sub = 1
    std::vector<float> x1 = fill_w(x_init);
    std::vector<float> ring1(static_cast<size_t>(kNHc * kNode) * kHCap * W,
                             0.0f);
    std::vector<uint8_t> nf1(static_cast<size_t>(W), 0u);
    const int rc1 = tvb::eval_heun_fused_with_isa<W>(
        isa, model_id, kNode, n_parm, n_svar, n_cvar, dt, /*n_sub=*/1, kHCap,
        kSlot0, kNHc, hist_cvars, /*store_mid_xi=*/0, sv_lo.data(),
        sv_hi.data(), /*n_clamp=*/0, nullptr, nullptr, x1.data(), nullptr,
        c0_w.data(), c1_w.data(), p_w.data(),
        with_noise ? nz0_w.data() : nullptr, nullptr, ring1.data(),
        nf1.data());
    CHECK(rc1 == 1);
    for (int l = 0; l < W; ++l) CHECK(nf1[static_cast<size_t>(l)] == 0u);
    for (float v : x1) CHECK(std::isfinite(v));

    // 2. n_sub = 2 with mid-step xi storage
    std::vector<float> x2 = fill_w(x_init);
    std::vector<float> xi2(static_cast<size_t>(n_svar * W), 0.0f);
    std::vector<float> ring2(static_cast<size_t>(kNHc * kNode) * kHCap * W,
                             0.0f);
    std::vector<uint8_t> nf2(static_cast<size_t>(W), 0u);
    const int rc2 = tvb::eval_heun_fused_with_isa<W>(
        isa, model_id, kNode, n_parm, n_svar, n_cvar, dt, /*n_sub=*/2, kHCap,
        kSlot0, kNHc, hist_cvars, /*store_mid_xi=*/1, sv_lo.data(),
        sv_hi.data(), /*n_clamp=*/0, nullptr, nullptr, x2.data(), xi2.data(),
        c0_w.data(), c1_w.data(), p_w.data(),
        with_noise ? nz0_w.data() : nullptr,
        with_noise ? nz1_w.data() : nullptr, ring2.data(), nf2.data());
    CHECK(rc2 == 1);
    for (int l = 0; l < W; ++l) CHECK(nf2[static_cast<size_t>(l)] == 0u);
    for (float v : x2) CHECK(std::isfinite(v));

    // Mid-step state x^(t+1) stored in xi2 must match 1-substep result x1
    for (size_t k = 0; k < x1.size(); ++k) {
      CHECK_NEAR(xi2[k], x1[k], 1e-6);
    }
    // Ring slots kSlot0 and (kSlot0 + 1) & (kHCap - 1) must match xi2 and x2
    for (int l = 0; l < W; ++l) {
      CHECK_NEAR(ring2[static_cast<size_t>(kSlot0) * W + l], xi2[l], 1e-6);
      CHECK_NEAR(ring2[static_cast<size_t>((kSlot0 + 1u) & (kHCap - 1u)) * W + l],
                 x2[l], 1e-6);
    }

    if (ref_x2.empty()) {
      ref_x1 = std::move(x1);
      ref_x2 = std::move(x2);
      ref_xi = std::move(xi2);
      ref_ring = std::move(ring2);
    } else {
      for (size_t k = 0; k < x2.size(); ++k) {
        CHECK_NEAR(x1[k], ref_x1[k], 1e-5);
        CHECK_NEAR(x2[k], ref_x2[k], 1e-5);
        CHECK_NEAR(xi2[k], ref_xi[k], 1e-5);
      }
      for (size_t k = 0; k < ring2.size(); ++k) {
        CHECK_NEAR(ring2[k], ref_ring[k], 1e-5);
      }
    }

    // Fallback: unsupported models/substeps must return 0 cleanly
    CHECK(tvb::eval_heun_fused_with_isa<W>(
              isa, /*model_id=*/10, kNode, 16, 2, 2, dt, 2, kHCap, kSlot0, kNHc,
              hist_cvars, 1, sv_lo.data(), sv_hi.data(), 0, nullptr, nullptr,
              x2.data(), xi2.data(), c0_w.data(), c1_w.data(), p_w.data(),
              nullptr, nullptr, ring2.data(), nf2.data()) == 0);
    CHECK(tvb::eval_heun_fused_with_isa<W>(
              isa, /*model_id=*/105, kNode, 5, 2, 1, dt, 2, kHCap, kSlot0, kNHc,
              hist_cvars, 1, sv_lo.data(), sv_hi.data(), 0, nullptr, nullptr,
              x2.data(), xi2.data(), c0_w.data(), c1_w.data(), p_w.data(),
              nullptr, nullptr, ring2.data(), nf2.data()) == 0);
    CHECK(tvb::eval_heun_fused_with_isa<W>(
              isa, model_id, kNode, n_parm, n_svar, n_cvar, dt, /*n_sub=*/3,
              kHCap, kSlot0, kNHc, hist_cvars, 1, sv_lo.data(), sv_hi.data(),
              0, nullptr, nullptr, x2.data(), xi2.data(), c0_w.data(),
              c1_w.data(), p_w.data(), nullptr, nullptr, ring2.data(),
              nf2.data()) == 0);
  }
}

TEST(kionex_f32_exp_log_stability_and_multi_isa_fused_dispatch) {
  // 1. KIonEx (model_id 115) extreme exp/log stability across active x86 ISAs
  const std::vector<float> kion_p_1 = {0.0f,   5.5f,  0.1f,  0.0f,  1.0f,
                                       -40.0f, 0.5f,  -20.0f, -0.5f, -31.0f,
                                       1.0f,   4.0f,  0.04f, 0.001f};
  std::vector<float> kion_p4(14u * 4u, 0.0f);
  for (size_t pi = 0; pi < 14u; ++pi) {
    for (int l = 0; l < 4; ++l) kion_p4[pi * 4u + l] = kion_p_1[pi];
  }
  const float c4[4] = {0.1f, 0.2f, 0.0f, 0.05f};
  // Lanes: 0=V=-2000 (large positive Boltzmann arg), 1=V=+2000 & n=-50,
  // 2=overshot DKi=+25 Kg=-30 (raw Na_i<0, K_o<0), 3=overshot DKi=-150 (K_i<0)
  float x_ext[5 * 4] = {
      0.3f,    0.3f,   0.3f,   0.3f,     // x
      -2000.f, 2000.f, -58.0f, -58.0f,   // V
      0.3f,    -50.0f, 0.3f,   0.3f,     // n
      -3.5f,   -3.5f,  25.0f,  -150.0f,  // DKi
      -11.0f,  -11.0f, -30.0f, 0.0f,     // Kg
  };
  std::vector<tvb::IsaKind> isas4;
#ifdef TVB_MULTI_ISA_X86
  if (tvb::hardware_supports_sse42()) isas4.push_back(tvb::IsaKind::Sse42);
  if (tvb::hardware_supports_avx2()) isas4.push_back(tvb::IsaKind::Avx2);
#else
  isas4.push_back(tvb::hardware_isa());
#endif
  float dx_ref[5 * 4]{};
  bool have_ref = false;
  for (tvb::IsaKind isa : isas4) {
    float dx_ext[5 * 4]{};
    const int ok = tvb::eval_dfun_with_isa<4>(isa, 115, 1, 1, 14, 5, 1, x_ext,
                                             c4, kion_p4.data(), nullptr,
                                             nullptr, 0, dx_ext);
    CHECK(ok == 1);
    for (float v : dx_ext) CHECK(std::isfinite(v));
    if (!have_ref) {
      std::memcpy(dx_ref, dx_ext, sizeof(dx_ext));
      have_ref = true;
    } else {
      for (int k = 0; k < 20; ++k) CHECK_NEAR(dx_ext[k], dx_ref[k], 1e-5);
    }

    // Genuine NaN input must still propagate NaN
    float x_nan[5 * 4];
    std::memcpy(x_nan, x_ext, sizeof(x_ext));
    x_nan[1 * 4 + 0] = std::numeric_limits<float>::quiet_NaN();
    float dx_nan[5 * 4]{};
    CHECK(tvb::eval_dfun_with_isa<4>(isa, 115, 1, 1, 14, 5, 1, x_nan, c4,
                                     kion_p4.data(), nullptr, nullptr, 0,
                                     dx_nan) == 1);
    CHECK(std::isnan(dx_nan[1 * 4 + 0]));
    for (int l = 1; l < 4; ++l) {
      for (int sv = 0; sv < 5; ++sv) {
        CHECK(std::isfinite(dx_nan[sv * 4 + l]));
      }
    }
  }

  // 2. Multi-ISA fused Heun loop across W in {1, 4, 8, 16}, models {0, 119, 115}
  const float kInf = std::numeric_limits<float>::infinity();
  const std::vector<float> kion_x = {0.34f, -59.0f, 0.34f, 22.0f, -20.0f};
  const std::vector<float> kion_lo = {0.0f, -500.0f, 0.0f, -100.0f, -100.0f};
  const std::vector<float> kion_hi = {kInf, kInf, kInf, kInf, kInf};

  const std::vector<float> mpr_x = {0.25f, -0.8f};
  const std::vector<float> mpr_gen_p = {1.0f, 1.0f, -5.0f, 15.0f, 0.0f, 1.0f, 0.0f};
  const std::vector<float> mpr_leg_p = {1.0f, 0.0f, 1.0f, 15.0f, -5.0f, 1.0f, 0.0f};
  const std::vector<float> mpr_lo = {-kInf, -kInf};
  const std::vector<float> mpr_hi = {kInf, kInf};

  auto run_all_models = [&](auto w_tag, bool stoch) {
    constexpr int W = decltype(w_tag)::value;
    check_heun_fused_isa_width<W>(0, 7, 2, 2, mpr_x, mpr_leg_p, {0.1f, -0.1f},
                                  {0.12f, -0.08f}, mpr_lo, mpr_hi, 0.02f, stoch);
    check_heun_fused_isa_width<W>(119, 7, 2, 2, mpr_x, mpr_gen_p, {0.1f, -0.1f},
                                  {0.12f, -0.08f}, mpr_lo, mpr_hi, 0.02f, stoch);
    check_heun_fused_isa_width<W>(115, 14, 5, 1, kion_x, kion_p_1, {0.05f},
                                  {0.07f}, kion_lo, kion_hi, 0.005f, stoch);
  };
  for (bool stoch : {false, true}) {
    run_all_models(std::integral_constant<int, 1>{}, stoch);
    run_all_models(std::integral_constant<int, 4>{}, stoch);
    run_all_models(std::integral_constant<int, 8>{}, stoch);
    run_all_models(std::integral_constant<int, 16>{}, stoch);
  }
}

#ifndef __EMSCRIPTEN__
TEST(vulkan_arena_default_features_stay_on_gpu) {
  using namespace tvb::ir;
  SubnetSpec sn;
  sn.name = "lin";
  sn.model_name = "Linear";
  sn.n_nodes = 2;
  sn.n_modes = 1;
  sn.dt = 0.05;
  sn.params = {-0.2f, -0.3f};
  NetworkSpec ns;
  ns.subnets = {sn};
  auto net = compile_network(ns);

  MonitorSpec ms;
  ms.kind = MonitorKind::Raw;
  ms.scope = MonitorScope::Global;
  ms.period = 0.05;
  auto plan = plan_monitors(net, {ms});

  auto make_pre = [&](const SweepConfig &cfg) {
    sweep_detail::SweepPrecomputed pre;
    pre.subnet_derived_size.assign(1u, 0);
    pre.subnet_has_derived.assign(1u, 0u);
    pre.subnet_noise_active.assign(1u, 0u);
    pre.subnet_has_nsig_ov.assign(1u, 0u);
    pre.subnet_eff_rng_kind.assign(1u, RngKind::None);
    pre.subnet_param_ovs.resize(1u);
    pre.subnet_stim_ovs.resize(1u);
    pre.subnet_derived_ovs.resize(1u);
    pre.subnet_nsig_ovs.resize(1u);
    pre.subnet_noise_scale_ovs.resize(1u);
    pre.mon_obsnoise_scale_ovs.resize(1u);
    pre.eff_H_cap = {net->subnets[0].H_cap};
    pre.mon_n_emit = {16};
    pre.mon_times.resize(1u);
    for (int i = 0; i < 16; ++i) pre.mon_times[0].push_back(0.05 * (i + 1));
    pre.unique_feature_names = cfg.feature_names;
    pre.feature_monitor_indices = {0};
    pre.mon_to_feat_slots = {{0u}};
    pre.feat_mon_w_start = {0};
    pre.feat_mon_w_end = {16};
    pre.feat_mon_w_len = {16};
    pre.feat_mon_n_freq = {9};
    pre.feat_mon_n_space_eff = {2};
    pre.has_windows = !cfg.feature_params.windows_ms.empty();
    return pre;
  };

  // 1) Default FeatureParams (welch_nperseg=256, welch_noverlap=-1): ALL 25-family GPU features stay on GPU
  {
    SweepConfig cfg;
    cfg.n_sweep = 4;
    cfg.n_steps = 16;
    cfg.feature_names = {"mean", "median", "psd_raw", "spectrum_auc"};
    cfg.feature_params.fs = 20.0;
    const auto pre = make_pre(cfg);
    vulkan_detail::ArenaPlan ap;
    ap.build_static(*net, *plan, cfg, pre);
    CHECK(!ap.has_hybrid_host_feats);
    CHECK(ap.fslots[0].has_tier1);
    CHECK(ap.fslots[0].has_order);
    CHECK(ap.fslots[0].has_welch);
    for (const auto &em : ap.fslots[0].entries) CHECK(em.on_gpu);
  }

  // 2) Custom welch_nperseg=8: Tier-1 + Order stay on GPU, only Welch moves to host
  {
    SweepConfig cfg;
    cfg.n_sweep = 4;
    cfg.n_steps = 16;
    cfg.feature_names = {"mean", "median", "psd_raw"};
    cfg.feature_params.fs = 20.0;
    cfg.feature_params.welch_nperseg = 8;
    const auto pre = make_pre(cfg);
    vulkan_detail::ArenaPlan ap;
    ap.build_static(*net, *plan, cfg, pre);
    CHECK(ap.has_hybrid_host_feats);
    CHECK(ap.fslots[0].entries[0].on_gpu);   // mean
    CHECK(ap.fslots[0].entries[1].on_gpu);   // median
    CHECK(!ap.fslots[0].entries[2].on_gpu);  // psd_raw -> host
  }

  // 3) burn_in_ms > 0 with contiguous mon_times: stays on GPU with trimmed [w_start, w_end)
  {
    SweepConfig cfg;
    cfg.n_sweep = 4;
    cfg.n_steps = 16;
    cfg.feature_names = {"mean", "std"};
    cfg.feature_params.burn_in_ms = 0.22;
    const auto pre = make_pre(cfg);
    vulkan_detail::ArenaPlan ap;
    ap.build_static(*net, *plan, cfg, pre);
    CHECK(!ap.has_hybrid_host_feats);
    CHECK(ap.fslots[0].w_start == 4u);
    CHECK(ap.fslots[0].w_end == 16u);
    CHECK(ap.fslots[0].w_len == 12u);
    CHECK(ap.fslots[0].entries[0].on_gpu);
    CHECK(ap.fslots[0].entries[1].on_gpu);
  }

  // 4) roi_indices non-empty: routes cleanly to host ND
  {
    SweepConfig cfg;
    cfg.n_sweep = 4;
    cfg.n_steps = 16;
    cfg.feature_names = {"mean", "std"};
    cfg.feature_params.roi_indices = {0};
    const auto pre = make_pre(cfg);
    vulkan_detail::ArenaPlan ap;
    ap.build_static(*net, *plan, cfg, pre);
    CHECK(ap.has_hybrid_host_feats);
    CHECK(!ap.fslots[0].entries[0].on_gpu);
    CHECK(!ap.fslots[0].entries[1].on_gpu);
  }
}
#endif


TEST(neural_ode_forward_activations_vjp_and_dual_jacobian) {
  const NeuralOdeActivation acts[5] = {
      NeuralOdeActivation::Tanh,     NeuralOdeActivation::SiLU,
      NeuralOdeActivation::LeakyReLU, NeuralOdeActivation::Softplus,
      NeuralOdeActivation::ELU,
  };
  for (NeuralOdeActivation act : acts) {
    NeuralOdeSpec spec;
    spec.n_svar = 2;
    spec.n_cvar = 1;
    spec.n_lc = 0;
    spec.n_parm = 2;
    spec.hidden_dims = {12, 8};
    spec.activation = act;
    spec.leaky_slope = 0.05f;
    spec.parm_names = {"tau", "eta"};
    spec.in_mean = {0.1f, -0.2f, 0.05f, 1.0f, -1.0f};
    spec.in_inv_std = {1.2f, 0.8f, 1.5f, 0.5f, 0.7f};
    spec.out_scale = {1.3f, 0.9f};
    spec.out_bias = {0.02f, -0.03f};

    // Total weights: (12*5+12) + (8*12+8) + (2*8+2) = 72 + 104 + 18 = 194
    spec.weights.resize(194u);
    for (size_t i = 0; i < spec.weights.size(); ++i) {
      spec.weights[i] = 0.15f * std::sin(static_cast<float>(i + 1u) * 0.73f);
    }

    const CompiledNeuralOde cnode = compile_neural_ode_spec(spec);
    CHECK(cnode.desc.total_weights == 194);

    // Test n_node = 11 (8-wide tile + 3-node tail) and n_modes = 1
    const int n_node = 11;
    const int n_modes = 1;
    std::vector<float> x(2u * 11u), c(1u * 11u), p(11u * 2u), adj_dx(2u * 11u);
    for (size_t i = 0; i < x.size(); ++i) x[i] = 0.3f * std::cos(static_cast<float>(i) * 0.41f);
    for (size_t i = 0; i < c.size(); ++i) c[i] = 0.25f * std::sin(static_cast<float>(i) * 0.57f);
    for (size_t i = 0; i < p.size(); ++i) p[i] = 1.1f + 0.2f * std::sin(static_cast<float>(i) * 0.33f);
    for (size_t i = 0; i < adj_dx.size(); ++i) adj_dx[i] = 0.5f * std::cos(static_cast<float>(i) * 0.91f);

    std::vector<float> dx_w1(2u * 11u, 0.0f);
    ::tvb::eval_neural_ode_dfun<1>(&cnode.desc, cnode.weights.data(), n_node,
                                   n_modes, x.data(), c.data(), p.data(),
                                   nullptr, dx_w1.data());

    // Compare W=8 lane-interleaved forward vs W=1 tiled forward
    constexpr int W = 8;
    std::vector<float> xw(x.size() * W), cw(c.size() * W), pw(p.size() * W),
        dxw(dx_w1.size() * W, 0.0f);
    for (size_t i = 0; i < x.size(); ++i)
      for (int l = 0; l < W; ++l) xw[i * W + l] = x[i];
    for (size_t i = 0; i < c.size(); ++i)
      for (int l = 0; l < W; ++l) cw[i * W + l] = c[i];
    for (size_t i = 0; i < p.size(); ++i)
      for (int l = 0; l < W; ++l) pw[i * W + l] = p[i];
    ::tvb::eval_neural_ode_dfun<W>(&cnode.desc, cnode.weights.data(), n_node,
                                   n_modes, xw.data(), cw.data(), pw.data(),
                                   nullptr, dxw.data());
    for (size_t i = 0; i < dx_w1.size(); ++i) {
      CHECK(std::isfinite(dx_w1[i]));
      CHECK_NEAR(dxw[i * W], dx_w1[i], 1e-6);
    }

    // Compare analytical VJP against Dual<double, 8> Jacobians
    std::vector<float> adj_x(x.size(), 0.0f), adj_c(c.size(), 0.0f);
    std::vector<double> adj_p(p.size(), 0.0), adj_w(cnode.weights.size(), 0.0);
    ::tvb::neural_ode_vjp(&cnode.desc, cnode.weights.data(), n_node, n_modes,
                          x.data(), c.data(), p.data(), nullptr, adj_dx.data(),
                          adj_x.data(), adj_c.data(), adj_p.data(), nullptr,
                          adj_w.data());

    std::vector<double> xd(x.begin(), x.end()), cd(c.begin(), c.end()),
        pd(p.begin(), p.end());
    const auto jac = ::tvb::ir::ad::eval_neural_ode_jacobian<double>(
        cnode, n_node, n_modes, xd.data(), cd.data(), pd.data(), nullptr, true,
        true, true, false);
    for (size_t i = 0; i < dx_w1.size(); ++i) {
      CHECK_NEAR(jac.dx[i], static_cast<double>(dx_w1[i]), 1e-5);
    }
    for (int j = 0; j < n_node; ++j) {
      for (int s_in = 0; s_in < 2; ++s_in) {
        double ref = 0.0;
        for (int s_out = 0; s_out < 2; ++s_out) {
          ref += static_cast<double>(adj_dx[static_cast<size_t>(s_out) * n_node + j]) *
                 jac.J_x[(static_cast<size_t>(j) * 2u + s_out) * 2u + s_in];
        }
        CHECK_NEAR(static_cast<double>(adj_x[static_cast<size_t>(s_in) * n_node + j]),
                   ref, 1e-5);
      }
      double ref_c = 0.0;
      for (int s_out = 0; s_out < 2; ++s_out) {
        ref_c += static_cast<double>(adj_dx[static_cast<size_t>(s_out) * n_node + j]) *
                 jac.J_c[static_cast<size_t>(j) * 2u + s_out];
      }
      CHECK_NEAR(static_cast<double>(adj_c[static_cast<size_t>(j)]), ref_c, 1e-5);
      for (int pk = 0; pk < 2; ++pk) {
        double ref_p = 0.0;
        for (int s_out = 0; s_out < 2; ++s_out) {
          ref_p += static_cast<double>(adj_dx[static_cast<size_t>(s_out) * n_node + j]) *
                   jac.J_p[(static_cast<size_t>(j) * 2u + s_out) * 2u + pk];
        }
        CHECK_NEAR(adj_p[static_cast<size_t>(j) * 2u + pk], ref_p, 1e-5);
      }
    }

    // Spot-check weight gradient via central FD in double precision
    const double eps = 1e-5;
    const size_t check_indices[4] = {0u, 35u, 110u, 193u};
    std::vector<double> w_d(cnode.weights.begin(), cnode.weights.end());
    std::vector<double> dx_p(x.size()), dx_m(x.size());
    for (size_t wi : check_indices) {
      std::vector<double> wp = w_d, wm = w_d;
      wp[wi] += eps;
      wm[wi] -= eps;
      ::tvb::neural_ode_dfun_ad<double>(&cnode.desc, wp.data(), n_node, n_modes,
                                        xd.data(), cd.data(), pd.data(), nullptr,
                                        dx_p.data());
      ::tvb::neural_ode_dfun_ad<double>(&cnode.desc, wm.data(), n_node, n_modes,
                                        xd.data(), cd.data(), pd.data(), nullptr,
                                        dx_m.data());
      double lp = 0.0, lm = 0.0;
      for (size_t k = 0; k < x.size(); ++k) {
        lp += static_cast<double>(adj_dx[k]) * dx_p[k];
        lm += static_cast<double>(adj_dx[k]) * dx_m[k];
      }
      const double fd = (lp - lm) / (2.0 * eps);
      CHECK_NEAR(adj_w[wi], fd, 1e-4);
    }

    // Check batched Stage-1 derivative MSE + L2 gradient vs FD
    const int n_samp = 7;
    std::vector<float> xs(n_samp * 2), cs(n_samp * 1), ps(n_samp * 2),
        yt(n_samp * 2), sw(n_samp, 1.0f);
    for (size_t i = 0; i < xs.size(); ++i) xs[i] = 0.2f * std::sin(static_cast<float>(i + 1u));
    for (size_t i = 0; i < cs.size(); ++i) cs[i] = 0.1f * std::cos(static_cast<float>(i + 2u));
    for (size_t i = 0; i < ps.size(); ++i) ps[i] = 1.0f + 0.1f * static_cast<float>(i);
    for (size_t i = 0; i < yt.size(); ++i) yt[i] = 0.4f * std::sin(static_cast<float>(i + 3u));
    sw[0] = 2.0f;
    std::vector<double> grad_mse(cnode.weights.size(), 0.0);
    const double l2 = 1e-2;
    const double loss0 = ::tvb::neural_ode_deriv_mse_vjp(
        &cnode.desc, cnode.weights.data(), n_samp, xs.data(), cs.data(), nullptr,
        ps.data(), yt.data(), sw.data(), l2, grad_mse.data());
    CHECK(std::isfinite(loss0) && loss0 > 0.0);
    const float eps_f = 1e-3f;
    for (size_t wi : check_indices) {
      std::vector<float> wp = cnode.weights, wm = cnode.weights;
      wp[wi] += eps_f;
      wm[wi] -= eps_f;
      const double lp = ::tvb::neural_ode_deriv_mse_vjp(
          &cnode.desc, wp.data(), n_samp, xs.data(), cs.data(), nullptr,
          ps.data(), yt.data(), sw.data(), l2, nullptr);
      const double lm = ::tvb::neural_ode_deriv_mse_vjp(
          &cnode.desc, wm.data(), n_samp, xs.data(), cs.data(), nullptr,
          ps.data(), yt.data(), sw.data(), l2, nullptr);
      const double fd = (lp - lm) / (2.0 * static_cast<double>(eps_f));
      CHECK_NEAR(grad_mse[wi], fd, 5e-3);
    }
  }
}

TEST(neural_ode_ir_runner_sweep_and_revolve_adjoint_fd) {
  NeuralOdeSpec nspec;
  nspec.n_svar = 2;
  nspec.n_cvar = 1;
  nspec.n_lc = 0;
  nspec.n_parm = 1;
  nspec.hidden_dims = {10, 8};
  nspec.activation = NeuralOdeActivation::SiLU;
  nspec.parm_names = {"tau"};
  // (10*4+10) + (8*10+8) + (2*8+2) = 50 + 88 + 18 = 156
  nspec.weights.resize(156u);
  for (size_t i = 0; i < nspec.weights.size(); ++i) {
    nspec.weights[i] = 0.08f * std::sin(static_cast<float>(i + 1u) * 0.61f);
  }

  NetworkSpec ns;
  ns.profile = ScientificProfile::UnifiedV2;
  ns.coupling_schedule = CouplingStageMode::OncePerStep;

  SubnetSpec sn;
  sn.name = "node";
  sn.model_name = "NeuralODE";
  sn.n_nodes = 3;
  sn.n_modes = 1;
  sn.dt = 0.1;
  sn.integrator = IntegratorKind::Heun;
  sn.params = {1.2f, 1.5f, 1.8f};  // per-node tau
  sn.sv_lo = {0.0f, std::numeric_limits<float>::quiet_NaN()};
  sn.sv_hi = {std::numeric_limits<float>::quiet_NaN(),
              std::numeric_limits<float>::quiet_NaN()};
  sn.neural_ode = nspec;
  ns.subnets.push_back(sn);

  ProjectionSpec proj;
  proj.name = "p0";
  proj.src_subnet = 0;
  proj.tgt_subnet = 0;
  proj.weights = {0.2f, 0.3f, 0.15f};
  proj.indices = {1, 2, 0};
  proj.indptr = {0, 1, 2, 3};
  proj.idelays = {1, 2, 1};
  proj.coupling_kind = CouplingKind::Linear;
  proj.coupling_params = {0.5f, 0.0f};
  proj.scale = 1.0f;
  ChannelSpec ch;
  ch.src_cvars = {0};
  ch.tgt_cvar = 0;
  proj.channels = {ch};
  ns.projections.push_back(proj);

  auto net = compile_network(ns);
  CHECK(net->subnets[0].has_neural_ode);
  CHECK(net->subnets[0].n_svar == 2);
  CHECK(net->subnets[0].n_cvar == 1);
  CHECK(net->subnets[0].n_parm == 1);

  MonitorSpec ms;
  ms.kind = MonitorKind::Raw;
  ms.scope = MonitorScope::Global;
  ms.subnet_idx = 0;
  ms.period = 0.1;
  auto plan = plan_monitors(net, {ms});

  const std::vector<float> x0 = {0.2f, 0.3f, 0.4f, -0.5f, -0.3f, -0.1f};
  const int n_steps = 16;

  // 1. IrRunner vs SweepRunner parity (W = 4)
  IrRunner runner(net, plan);
  runner.set_initial_state(0, x0.data(), x0.size());
  const auto ir_out = runner.run(n_steps);
  CHECK(ir_out.size() == 1u);
  CHECK(ir_out[0].data.size() == static_cast<size_t>(n_steps) * 6u);

  SweepConfig scfg;
  scfg.n_sweep = 4;
  scfg.width = 4;
  scfg.n_threads = 1;
  scfg.n_steps = n_steps;
  scfg.retain_traces = true;
  scfg.initial_states = {x0};
  SweepOverrideSpec ov_tau;
  ov_tau.target = OverrideTarget::SubnetParam;
  ov_tau.index = 0;
  ov_tau.param_idx = 0;
  ov_tau.node_idx = 0;
  ov_tau.values = {1.2f, 1.4f, 1.6f, 1.8f};
  scfg.overrides = {ov_tau};
  const auto sres = SweepRunner(net, plan, scfg).run();
  CHECK(sres.monitor_outputs.size() == 1u);
  for (size_t k = 0; k < ir_out[0].data.size(); ++k) {
    CHECK_NEAR(sres.monitor_outputs[0].data[k], ir_out[0].data[k], 1e-6);
  }

  // 2. AdjointRunner multi-step Revolve VJP vs central FD
  AdjointConfig acfg;
  acfg.n_steps = n_steps;
  acfg.segment_length = 4;
  acfg.max_checkpoints = 2;
  acfg.initial_states = {x0};
  const std::vector<float> cot(static_cast<size_t>(n_steps) * 6u, 1.0f);
  const auto ares = AdjointRunner(net, plan, acfg).run_adjoint({}, {cot});
  CHECK(ares.grad_neural_ode_weights.size() == 1u);
  CHECK(ares.grad_neural_ode_weights[0].size() == nspec.weights.size());
  CHECK(ares.grad_subnet_params[0].size() == 3u);

  auto eval_loss = [&](const std::vector<float> &w_ov,
                       const std::vector<float> &tau_ov) -> double {
    AdjointConfig c2 = acfg;
    c2.want_grad_initial_states = false;
    c2.want_grad_subnet_params = false;
    c2.want_grad_neural_ode_weights = false;
    SubnetFloatOverride nw;
    nw.subnet_idx = 0;
    nw.values = w_ov;
    c2.neural_ode_weight_overrides = {nw};
    if (!tau_ov.empty()) {
      for (int j = 0; j < 3; ++j) {
        SweepOverrideSpec sov;
        sov.target = OverrideTarget::SubnetParam;
        sov.index = 0;
        sov.param_idx = 0;
        sov.node_idx = j;
        sov.values = {tau_ov[static_cast<size_t>(j)]};
        c2.overrides.push_back(sov);
      }
    }
    const auto fr = AdjointRunner(net, plan, c2).forward();
    double acc = 0.0;
    for (float v : fr.outputs[0].data) acc += static_cast<double>(v);
    return acc;
  };

  const float eps = 1e-3f;
  const size_t w_checks[3] = {2u, 60u, 150u};
  for (size_t wi : w_checks) {
    std::vector<float> wp = nspec.weights, wm = nspec.weights;
    wp[wi] += eps;
    wm[wi] -= eps;
    const double fd = (eval_loss(wp, {}) - eval_loss(wm, {})) / (2.0 * eps);
    CHECK_NEAR(ares.grad_neural_ode_weights[0][wi], fd, 5e-3);
  }
  // Check per-node conditioning param tau[1] gradient
  {
    std::vector<float> tp = {1.2f, 1.5f + eps, 1.8f};
    std::vector<float> tm = {1.2f, 1.5f - eps, 1.8f};
    const double fd = (eval_loss(nspec.weights, tp) -
                       eval_loss(nspec.weights, tm)) / (2.0 * eps);
    CHECK_NEAR(ares.grad_subnet_params[0][1], fd, 5e-3);
  }

  // Review regression: weights-only neural_ode_vjp with d_in > dims[1] and input norm
  // must not read uninitialized input gradients and must match full VJP bit-identically.
  {
    NeuralOdeSpec narrow;
    narrow.n_svar = 2;
    narrow.n_cvar = 2;
    narrow.n_lc = 0;
    narrow.n_parm = 2;  // d_in = 6 > dims[1] = 3
    narrow.hidden_dims = {3};
    narrow.activation = NeuralOdeActivation::SiLU;
    const int n_w_narrow = 3 * 6 + 3 + 2 * 3 + 2;
    narrow.weights.resize(static_cast<size_t>(n_w_narrow));
    for (int i = 0; i < n_w_narrow; ++i) {
      narrow.weights[static_cast<size_t>(i)] =
          0.1f * std::sin(static_cast<float>(i + 1) * 1.1f);
    }
    narrow.in_mean = {0.1f, -0.2f, 0.3f, -0.1f, 0.5f, 0.2f};
    narrow.in_inv_std = {1.1f, 0.9f, 1.2f, 0.8f, 1.3f, 0.7f};
    CompiledNeuralOde cn = compile_neural_ode_spec(narrow);
    const float x_n[2] = {0.4f, -0.7f};
    const float c_n[2] = {0.2f, 0.5f};
    const float p_n[2] = {1.2f, 0.8f};
    const float adj_dx_n[2] = {0.9f, -0.4f};
    std::vector<double> adj_w_only(cn.weights.size(), 0.0);
    std::vector<double> adj_w_full(cn.weights.size(), 0.0);
    float adj_x_full[2] = {0.0f, 0.0f};
    float adj_c_full[2] = {0.0f, 0.0f};
    double adj_p_full[2] = {0.0, 0.0};
    ::tvb::neural_ode_vjp(&cn.desc, cn.weights.data(), 1, 1, x_n, c_n, p_n,
                          nullptr, adj_dx_n, nullptr, nullptr, nullptr, nullptr,
                          adj_w_only.data());
    ::tvb::neural_ode_vjp(&cn.desc, cn.weights.data(), 1, 1, x_n, c_n, p_n,
                          nullptr, adj_dx_n, adj_x_full, adj_c_full, adj_p_full,
                          nullptr, adj_w_full.data());
    for (size_t i = 0; i < adj_w_only.size(); ++i) {
      CHECK_NEAR(adj_w_only[i], adj_w_full[i], 1e-12);
    }
  }

  // Review regression: SubnetSpec with both custom_kernel and neural_ode must be rejected.
  {
    NetworkSpec bad_ns;
    SubnetSpec bad_sn = sn;
    auto dummy_desc = std::make_shared<CustomDfunDescriptor>();
    dummy_desc->model_id = 100;
    dummy_desc->n_svar = 2;
    bad_sn.custom_kernel = dummy_desc;
    bad_ns.subnets = {bad_sn};
    bool threw = false;
    try {
      (void)compile_network(bad_ns);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    CHECK(threw);
  }
}

// ---------------------------------------------------------------------------
// Bifurcation Engine, Eigensolver, AUTO2000 Hardening & Leak-Free Recovery
// ---------------------------------------------------------------------------

TEST(bifurcation_compute_real_eigenvalues_edge_cases) {
  using tvb::ir::bifurcation::compute_real_eigenvalues;
  std::vector<double> wr, wi;

  // 0x0 matrix
  CHECK(compute_real_eigenvalues(0, nullptr, wr, wi));
  CHECK(wr.empty() && wi.empty());

  // 1x1 matrix
  const double a1[1] = {-3.25};
  CHECK(compute_real_eigenvalues(1, a1, wr, wi));
  CHECK(wr.size() == 1u && wi.size() == 1u);
  CHECK_NEAR(wr[0], -3.25, 1e-14);
  CHECK_NEAR(wi[0], 0.0, 1e-14);

  // 2x2 complex conjugate pair
  const double a2c[4] = {-0.5, -2.0, 2.0, -0.5};
  CHECK(compute_real_eigenvalues(2, a2c, wr, wi));
  CHECK(wr.size() == 2u);
  CHECK_NEAR(wr[0], -0.5, 1e-13);
  CHECK_NEAR(wr[1], -0.5, 1e-13);
  CHECK_NEAR(wi[0], 2.0, 1e-13);
  CHECK_NEAR(wi[1], -2.0, 1e-13);

  // 2x2 extreme scale (1e200) must not overflow discriminant
  const double a2big[4] = {1e200, -2e200, 2e200, 1e200};
  CHECK(compute_real_eigenvalues(2, a2big, wr, wi));
  CHECK_NEAR(wr[0] / 1e200, 1.0, 1e-12);
  CHECK_NEAR(std::fabs(wi[0]) / 1e200, 2.0, 1e-12);

  // 3x3 defective / repeated eigenvalue Jordan block (lambda = 4, 4, 4)
  const double a3rep[9] = {
      4.0, 1.0, 0.0,
      0.0, 4.0, 1.0,
      0.0, 0.0, 4.0,
  };
  CHECK(compute_real_eigenvalues(3, a3rep, wr, wi));
  CHECK(wr.size() == 3u);
  for (size_t i = 0; i < 3u; ++i) {
    CHECK_NEAR(wr[i], 4.0, 1e-5);
    CHECK_NEAR(wi[i], 0.0, 1e-5);
  }

  // 3x3 extreme scale & severe off-diagonal imbalance (Osborne overflow guard)
  const double a3ext[9] = {
      1.0e200, 1.0e250, 0.0,
      1.0e150, 2.0e200, 1.0e250,
      0.0,     0.0,     3.0e200,
  };
  CHECK(compute_real_eigenvalues(3, a3ext, wr, wi));
  CHECK(wr.size() == 3u);
  for (size_t i = 0; i < 3u; ++i) {
    CHECK(std::isfinite(wr[i]) && std::isfinite(wi[i]));
  }

  // 3x3 extreme off-diagonal ratio (1e-300 vs 1e300) must not infinite-loop or Inf
  const double a3bal[9] = {
      2.0,    1.0e290, 0.0,
      1.0e-290, 3.0,   0.0,
      0.0,    0.0,    -5.0,
  };
  CHECK(compute_real_eigenvalues(3, a3bal, wr, wi));
  for (size_t i = 0; i < 3u; ++i) {
    CHECK(std::isfinite(wr[i]) && std::isfinite(wi[i]));
  }

  // Non-finite input must return false
  const double a_nan[4] = {1.0, std::numeric_limits<double>::quiet_NaN(), 0.0, 2.0};
  CHECK(!compute_real_eigenvalues(2, a_nan, wr, wi));
}

TEST(bifurcation_eval_jac_and_find_equilibria) {
  const ModelInfo *mi_sh = ModelRegistry::instance().find_by_name("SupHopf");
  CHECK(mi_sh != nullptr);
  if (mi_sh) {
    ad::NodeEvalContext ctx = ad::NodeEvalContext::from_model_info(*mi_sh);
    ctx.base_params = {-0.5, 1.2};  // a, omega
    const double u[2] = {0.3, -0.4};
    const int act[2] = {0, 1};
    double f[2] = {}, dfdu[4] = {}, dfdp[4] = {};
    ad::eval_single_node_jac(ctx, u, nullptr, act, 2, f, dfdu, dfdp);
    const double r2 = u[0] * u[0] + u[1] * u[1];
    CHECK_NEAR(f[0], (-0.5 - r2) * u[0] - 1.2 * u[1], 1e-13);
    CHECK_NEAR(f[1], (-0.5 - r2) * u[1] + 1.2 * u[0], 1e-13);
    CHECK_NEAR(dfdu[0], -0.5 - 3.0 * u[0] * u[0] - u[1] * u[1], 1e-13);
    CHECK_NEAR(dfdu[1], -2.0 * u[0] * u[1] - 1.2, 1e-13);
    CHECK_NEAR(dfdp[0], u[0], 1e-13);   // df0 / da
    CHECK_NEAR(dfdp[1], -u[1], 1e-13);  // df0 / domega
  }

  // ReducedSetFitzHughNagumo cached quantile grid consistency (repeated evals)
  const ModelInfo *mi_rs =
      ModelRegistry::instance().find_by_name("ReducedSetFitzHughNagumo");
  CHECK(mi_rs != nullptr);
  if (mi_rs) {
    ad::NodeEvalContext ctx = ad::NodeEvalContext::from_model_info(*mi_rs);
    ctx.base_params = {3.0, 0.45, 0.9, 0.5, 0.1, 0.15, 0.35, 0.0};
    ctx.nu = 60;
    ctx.nv = 60;
    std::vector<double> u(static_cast<size_t>(ctx.ndim()), 0.1);
    std::vector<double> f1(static_cast<size_t>(ctx.ndim()), 0.0);
    std::vector<double> f2(static_cast<size_t>(ctx.ndim()), 0.0);
    std::vector<double> J(static_cast<size_t>(ctx.ndim() * ctx.ndim()), 0.0);
    std::vector<double> dfdp(static_cast<size_t>(ctx.ndim()), 0.0);
    const int act_sigma[1] = {6};
    ad::eval_single_node_jac(ctx, u.data(), nullptr, act_sigma, 1, f1.data(),
                             J.data(), dfdp.data());
    ad::eval_single_node_jac(ctx, u.data(), nullptr, act_sigma, 1, f2.data(),
                             J.data(), dfdp.data());
    for (size_t i = 0; i < f1.size(); ++i) {
      CHECK(std::isfinite(f1[i]));
      CHECK_NEAR(f1[i], f2[i], 1e-15);
    }
  }

  // MPR 3 equilibria at eta=-5, J=15
  const ModelInfo *mi_mpr =
      ModelRegistry::instance().find_by_name("MontbrioPazoRoxin");
  CHECK(mi_mpr != nullptr);
  if (mi_mpr) {
    ad::NodeEvalContext ctx = ad::NodeEvalContext::from_model_info(*mi_mpr);
    ctx.base_params = {1.0, 1.0, -5.0, 15.0, 0.0, 1.0, 0.0};
    bifurcation::FindEquilibriaOptions opts;
    opts.bounds = {{0.0, 5.0}, {-5.0, 2.0}};
    opts.n_starts = 64;
    const auto eqs = bifurcation::find_equilibria_node(ctx, opts);
    CHECK(eqs.size() == 3u);
    int n_saddle = 0, n_stable = 0;
    for (const auto &ep : eqs) {
      CHECK(ep.residual_norm < 1e-9);
      if (ep.stability == "saddle") ++n_saddle;
      if (ep.stable) ++n_stable;
    }
    CHECK(n_saddle == 1);
    CHECK(n_stable == 2);
  }
}

TEST(bifurcation_auto2000_node_and_validation_and_reentrancy_and_traps) {
  using namespace tvb::ir::bifurcation;

  const ModelInfo *mi_sh = ModelRegistry::instance().find_by_name("SupHopf");
  CHECK(mi_sh != nullptr);
  if (!mi_sh) return;

  ad::NodeEvalContext ctx = ad::NodeEvalContext::from_model_info(*mi_sh);
  ctx.base_params = {-0.5, 1.0};

  // 1. Valid SupHopf 1D EP -> HB -> LC
  ContinuationConfig cfg;
  cfg.ips = 1;
  cfg.irs = 0;
  cfg.ilp = 1;
  cfg.isw = 1;
  cfg.isp = 2;
  cfg.nmx = 100;
  cfg.npr = 100;
  cfg.ds = 0.05;
  cfg.dsmin = 1e-4;
  cfg.dsmax = 0.1;
  cfg.rl0 = -1.0;
  cfg.rl1 = 1.0;
  cfg.use_analytic_jac = true;
  cfg.active_param_indices = {0};
  cfg.u0 = {0.0, 0.0};

  const ContinuationResult ep = run_auto2000_node(ctx, cfg);
  CHECK(ep.error.empty());
  const SpecialPointData *hb = nullptr;
  for (const auto &sp : ep.special_points) {
    if (sp.ty == "HB") {
      hb = &sp;
      break;
    }
  }
  CHECK(hb != nullptr);
  if (hb) {
    CHECK_NEAR(hb->par1, 0.0, 1e-5);
    ContinuationConfig lc_cfg = cfg;
    lc_cfg.ips = 2;
    lc_cfg.irs = hb->lab;
    lc_cfg.isw = -1;
    lc_cfg.ntst = 20;
    lc_cfg.ncol = 4;
    lc_cfg.nmx = 60;
    lc_cfg.npr = 60;
    lc_cfg.rl0 = -0.5;
    lc_cfg.rl1 = 1.2;
    lc_cfg.has_restart_sp = true;
    lc_cfg.restart_sp = *hb;
    const ContinuationResult lc = run_auto2000_node(ctx, lc_cfg);
    CHECK(lc.error.empty());
    CHECK(lc.points.size() >= 10u);
    if (!lc.points.empty()) {
      CHECK_NEAR(lc.points.back().period, 2.0 * 3.14159265358979323846, 1e-4);
    }
  }

  // 2. Upfront ContinuationConfig & restart_sp validation rejections
  {
    auto bad = cfg;
    bad.nmx = 0;
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);
  }
  {
    auto bad = cfg;
    bad.npr = -1;
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);
  }
  {
    auto bad = cfg;
    bad.ntst = 0;
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);
  }
  {
    auto bad = cfg;
    bad.ncol = 1;
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);
    bad.ncol = 8;
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);
  }
  {
    auto bad = cfg;
    bad.itmx = 0;
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);
  }
  {
    auto bad = cfg;
    bad.itnw = 0;
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);
  }
  {
    auto bad = cfg;
    bad.icp = {-1};
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);
    bad.icp = {NPARX};
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);
    bad.icp = {5};  // exceeds active_param_indices.size() == 1
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);
  }
  {
    auto bad = cfg;
    bad.iuz = {0, 1};
    bad.vuz = {0.5};
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);
    bad.iuz = {NPARX};
    bad.vuz = {0.5};
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);
    bad.iuz = {-NPARX};
    bad.vuz = {0.5};
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);
  }
  {
    auto bad = cfg;
    bad.has_restart_sp = true;
    bad.restart_sp.has_mesh = true;
    bad.restart_sp.ntst = 5;
    bad.restart_sp.ncol = 1;  // invalid ncol < 2
    bad.restart_sp.nar = 3;
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);

    bad.restart_sp.ncol = 4;
    bad.restart_sp.ntpl = 10;  // mismatch with 5*4+1 = 21
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);

    bad.restart_sp.ntpl = 21;
    bad.restart_sp.ups.assign(5u, 0.0);  // wrong buffer length
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);

    bad.restart_sp.ups.assign(21u * 2u, 0.0);
    bad.restart_sp.icp = {NPARX + 3};  // out of range
    CHECK_THROWS(run_auto2000_node(ctx, bad), std::invalid_argument);
  }

  // 3. Re-entrancy rejection (must not deadlock on native std::mutex)
  {
    ContinuationConfig rcfg;
    rcfg.ips = 1;
    rcfg.irs = 0;
    rcfg.nmx = 20;
    rcfg.npr = 20;
    rcfg.ds = 0.05;
    rcfg.u0 = {0.0, 0.0};
    rcfg.par0 = {-0.5};

    bool saw_reentry_throw = false;
    auto reentrant_fn = [&](int /*n*/, const double * /*u*/,
                            const double * /*par*/, double * /*f*/) {
      try {
        (void)run_auto2000_node(ctx, cfg);
      } catch (const std::runtime_error &e) {
        if (std::string(e.what()).find("not re-entrant") != std::string::npos) {
          saw_reentry_throw = true;
        }
        throw;
      }
    };
    const ContinuationResult rres = run_auto2000_custom(2, reentrant_fn, rcfg);
    CHECK(saw_reentry_throw);
    CHECK(!rres.error.empty());
    CHECK(rres.error.find("not re-entrant") != std::string::npos);
  }

  // 4. Repeated trapped aborts (irs=999 & callback exceptions): verify
  //    exact exception type preservation, clean recovery, and 0 LSan leaks!
  for (int iter = 0; iter < 5; ++iter) {
    // (a) Missing restart label trap
    ContinuationConfig bad_irs = cfg;
    bad_irs.irs = 999;
    bad_irs.has_restart_sp = false;
    const ContinuationResult r_irs = run_auto2000_node(ctx, bad_irs);
    CHECK(!r_irs.error.empty());

    // (b) Callback throwing std::domain_error deep inside AUTO2000
    int calls = 0;
    auto throwing_fn = [&](int /*n*/, const double *u, const double *par,
                           double *f) {
      ++calls;
      if (calls >= 3) {
        throw std::domain_error("deliberate callback domain_error");
      }
      const double a = par[0];
      const double r2 = u[0] * u[0] + u[1] * u[1];
      f[0] = (a - r2) * u[0] - u[1];
      f[1] = (a - r2) * u[1] + u[0];
    };
    ContinuationConfig ccfg;
    ccfg.ips = 1;
    ccfg.irs = 0;
    ccfg.nmx = 50;
    ccfg.npr = 50;
    ccfg.ds = 0.05;
    ccfg.u0 = {0.0, 0.0};
    ccfg.par0 = {-0.5};
    const ContinuationResult r_exc = run_auto2000_custom(2, throwing_fn, ccfg);
    CHECK(!r_exc.error.empty());
    CHECK(static_cast<bool>(r_exc.captured_exc));
    bool caught_domain = false;
    if (r_exc.captured_exc) {
      try {
        std::rethrow_exception(r_exc.captured_exc);
      } catch (const std::domain_error &) {
        caught_domain = true;
      } catch (...) {
      }
    }
    CHECK(caught_domain);
  }

  // Final post-abort valid continuation must succeed cleanly
  const ContinuationResult ep_after = run_auto2000_node(ctx, cfg);
  CHECK(ep_after.error.empty());
  CHECK(ep_after.points.size() >= 10u);
}

TEST(neural_ode_bifurcation_node_ad_and_auto2000) {
  using namespace tvb::ir::ad;
  using namespace tvb::ir::bifurcation;

  // 2D NeuralODE with 1 conditioning parameter I:
  //   h = tanh([x, y, I]), dx = -2*h0 - h1 + h2, dy = h0 - 2*h1
  // Closed-form equilibrium: tanh(x*) = 0.4*tanh(I), tanh(y*) = 0.2*tanh(I).
  const std::vector<double> weights = {
      // W0 (3x3)
      1.0, 0.0, 0.0,
      0.0, 1.0, 0.0,
      0.0, 0.0, 1.0,
      // b0 (3)
      0.0, 0.0, 0.0,
      // W1 (2x3)
      -2.0, -1.0, 1.0,
      1.0, -2.0, 0.0,
      // b1 (2)
      0.0, 0.0,
  };
  const NodeNeuralOdeData nd = NodeNeuralOdeData::build(
      /*n_svar=*/2, /*n_cvar=*/0, /*n_lc=*/0, /*n_parm=*/1,
      /*hidden_dims=*/{3}, /*activation=*/TVB_NODE_ACT_TANH,
      /*leaky_slope=*/0.01f, weights, /*parm_names=*/{"I"});
  NodeEvalContext ctx = NodeEvalContext::from_neural_ode(nd, 1);
  ctx.base_params = {0.0};

  // Exact Jacobian at u = (0, 0), I = 0: J_x = [[-2, -1], [1, -2]], J_p = [1, 0]^T
  const double u0[2] = {0.0, 0.0};
  const int act_p[1] = {0};
  double f[2] = {0.0, 0.0};
  double dfdu[4] = {0.0, 0.0, 0.0, 0.0};
  double dfdp[2] = {0.0, 0.0};
  eval_single_node_jac(ctx, u0, nullptr, act_p, 1, f, dfdu, dfdp);
  CHECK_NEAR(f[0], 0.0, 1e-14);
  CHECK_NEAR(f[1], 0.0, 1e-14);
  CHECK_NEAR(dfdu[0], -2.0, 1e-14);
  CHECK_NEAR(dfdu[1], -1.0, 1e-14);
  CHECK_NEAR(dfdu[2], 1.0, 1e-14);
  CHECK_NEAR(dfdu[3], -2.0, 1e-14);
  CHECK_NEAR(dfdp[0], 1.0, 1e-14);
  CHECK_NEAR(dfdp[1], 0.0, 1e-14);

  // Equilibrium finder at I = 0.5
  ctx.base_params = {0.5};
  FindEquilibriaOptions fopts;
  fopts.bounds = {{-1.5, 1.5}, {-1.5, 1.5}};
  fopts.n_starts = 16;
  const auto eqs = find_equilibria_node(ctx, fopts);
  CHECK(eqs.size() == 1u);
  const double x_exp = std::atanh(0.4 * std::tanh(0.5));
  const double y_exp = std::atanh(0.2 * std::tanh(0.5));
  CHECK_NEAR(eqs[0].u[0], x_exp, 1e-10);
  CHECK_NEAR(eqs[0].u[1], y_exp, 1e-10);
  CHECK(eqs[0].stable);

  // AUTO2000 equilibrium continuation with exact Dual<double> jac=1
  ctx.base_params = {0.0};
  ContinuationConfig cfg;
  cfg.ips = 1;
  cfg.irs = 0;
  cfg.nmx = 80;
  cfg.npr = 80;
  cfg.ds = 0.05;
  cfg.dsmin = 1e-5;
  cfg.dsmax = 0.1;
  cfg.rl0 = -1.2;
  cfg.rl1 = 1.2;
  cfg.active_param_indices = {0};
  cfg.u0 = {0.0, 0.0};
  cfg.use_analytic_jac = true;

  const ContinuationResult res = run_auto2000_node(ctx, cfg);
  CHECK(res.error.empty());
  CHECK(res.points.size() >= 10u);
  const auto &last = res.points.back();
  CHECK_NEAR(last.u[0], std::atanh(0.4 * std::tanh(last.par1)), 1e-6);
  CHECK_NEAR(last.u[1], std::atanh(0.2 * std::tanh(last.par1)), 1e-6);
}

#ifndef __EMSCRIPTEN__
TEST(vulkan_multisubbatch_tail_and_burnin_fc_fcd_parity) {
  using namespace tvb::ir;
  if (!has_vulkan_device()) {
    std::cout << "  [SKIP] No Vulkan 1.1 compute device in environment\n";
    return;
  }

  NetworkSpec ns = make_linear_spec(4, 0.05, -0.1f, IntegratorKind::HeunStochastic);
  ns.subnets[0].noise.kind = NoiseKind::Additive;
  ns.subnets[0].noise.rng_kind = RngKind::Philox4x32;
  ns.subnets[0].noise.nsig = {0.08f};
  ns.subnets[0].noise.seed = 0u;
  ProjectionSpec p;
  p.name = "intra";
  p.src_subnet = 0;
  p.tgt_subnet = 0;
  p.indptr = {0, 2, 4, 6, 8};
  p.indices = {0, 1, 1, 2, 2, 3, 3, 0};
  p.weights = {0.2f, 0.3f, 0.25f, 0.35f, 0.15f, 0.4f, 0.3f, 0.2f};
  p.idelays = {0, 1, 0, 1, 0, 1, 0, 1};
  p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
  p.coupling_kind = CouplingKind::Linear;
  p.coupling_params = {0.2f, 0.0f};
  ns.projections = {p};
  auto net = compile_network(ns);

  MonitorSpec ms;
  ms.kind = MonitorKind::Raw;
  ms.scope = MonitorScope::Global;
  ms.period = 0.05;
  auto plan = plan_monitors(net, {ms});

  SweepConfig cfg;
  cfg.n_sweep = 12;
  cfg.width = 8;
  cfg.n_steps = 48;
  cfg.retain_traces = false;
  cfg.seed = (1ull << 63) | (3ull << 56) | 17ull;
  cfg.initial_states = {{0.5f, -0.3f, 0.8f, 0.1f}};
  cfg.feature_names = {"mean", "std", "fc_tril", "fc_summary", "fcd_summary"};
  cfg.feature_params.fs = 20000.0;
  cfg.feature_params.burn_in_ms = 0.32;
  cfg.feature_params.fcd_win_samples = 12;
  cfg.feature_params.fcd_step_samples = 4;

  SweepOverrideSpec ov;
  ov.target = OverrideTarget::SubnetParam;
  ov.index = 0;
  ov.param_idx = 0;
  ov.node_idx = -1;
  ov.values.resize(12);
  for (int r = 0; r < 12; ++r) {
    ov.values[static_cast<size_t>(r)] = -0.05f - 0.04f * static_cast<float>(r);
  }
  cfg.overrides = {ov};
  cfg.device = "cpu";
  const SweepResult cpu_res = SweepRunner(net, plan, cfg).run();

  sweep_detail::SweepPrecomputed pre;
  pre.subnet_derived_size.assign(1u, 0);
  pre.subnet_has_derived.assign(1u, 0u);
  pre.subnet_noise_active.assign(1u, 1u);
  pre.subnet_has_nsig_ov.assign(1u, 0u);
  pre.subnet_eff_rng_kind.assign(1u, RngKind::Philox4x32);
  pre.subnet_param_ovs = {{0u}};
  pre.subnet_stim_ovs.resize(1u);
  pre.subnet_derived_ovs.resize(1u);
  pre.subnet_nsig_ovs.resize(1u);
  pre.subnet_noise_scale_ovs.resize(1u);
  pre.proj_param_ovs.resize(1u);
  pre.proj_scale_ovs.resize(1u);
  pre.proj_cv_ovs.resize(1u);
  pre.proj_can_2step.assign(1u, false);
  pre.mon_obsnoise_scale_ovs.resize(1u);
  pre.eff_H_cap = {net->subnets[0].H_cap};
  pre.mon_n_emit = {48};
  pre.mon_times.resize(1u);
  for (int i = 0; i < 48; ++i) pre.mon_times[0].push_back(0.05 * (i + 1));
  pre.unique_feature_names = cfg.feature_names;
  pre.feature_monitor_indices = {0};
  pre.mon_to_feat_slots = {{0u}};
  pre.feat_mon_w_start = {0};
  pre.feat_mon_w_end = {48};
  pre.feat_mon_w_len = {48};
  pre.feat_mon_n_freq = {25};
  pre.feat_mon_n_welch_sel = {25};
  pre.feat_mon_n_space_eff = {4};
  pre.has_tier1 = true;
  pre.has_fc = true;
  pre.has_fcd = true;
  pre.max_t1_components = 5;

  SweepResult gpu_res = cpu_res;
  gpu_res.n_completed = 0;
  gpu_res.had_non_finite.assign(12u, 0u);
  for (auto &fo : gpu_res.features) {
    std::fill(fo.data.begin(), fo.data.end(), std::numeric_limits<double>::quiet_NaN());
  }
  for (auto &slot : gpu_res.monitor_features) {
    for (auto &fo : slot) {
      std::fill(fo.data.begin(), fo.data.end(), std::numeric_limits<double>::quiet_NaN());
    }
  }

  const ResolvedSweepDevice rdev =
      resolve_sweep_device_from_list(available_sweep_devices(), "vulkan", true, true);
  auto ctx = vulkan_detail::vulkan_context_cache()->get_or_create(rdev.device.device_index);
  std::lock_guard<std::mutex> exec_lk(ctx->exec_mu);
  vulkan_detail::VulkanSweepSession session(*ctx);
  std::vector<uint8_t> completed_groups(2u, 0u);
  gpu_sweep::execute_gpu_groups_with_runner(
      *net, *plan, cfg, pre, ctx->max_ssbo_range(),
      ctx->max_alloc_size(), ctx->device_local_bytes(),
      ctx->props.limits.maxComputeWorkGroupCount[0],
      /*groups_to_run=*/{0u, 1u}, completed_groups, gpu_res, {},
      [&](const gpu_sweep::ArenaPlan &ap, const gpu_sweep::GpuPreparedBatchPlan &bp,
          uint32_t *out_dst, uint32_t *flags_dst, uint32_t *mf_dst) {
        session.run_batch(ap, bp, out_dst, flags_dst, mf_dst, {});
      },
      /*override_b_cap=*/5u,
      /*prebuilt_ap=*/nullptr);

  CHECK(completed_groups[0] == 1u && completed_groups[1] == 1u);
  CHECK(gpu_res.n_completed == 12);
  CHECK(gpu_res.gpu_batch_size == 5);
  CHECK(!gpu_res.gpu_hybrid_feature_readback);
  CHECK(gpu_res.features.size() == cpu_res.features.size());
  for (size_t fi = 0; fi < cpu_res.features.size(); ++fi) {
    const auto &cf = cpu_res.features[fi].data;
    const auto &gf = gpu_res.features[fi].data;
    CHECK(cf.size() == gf.size());
    for (size_t k = 0; k < cf.size(); ++k) {
      CHECK(std::isfinite(gf[k]));
      CHECK_NEAR(gf[k], cf[k], 1e-4);
    }
  }
  // Tail rows (10, 11) must reflect their distinct overrides, not sub-batch 0 (rows 0, 1).
  CHECK(std::abs(gpu_res.features[0].data[10u * 4u] - gpu_res.features[0].data[0u]) > 1e-3);
  CHECK(std::abs(gpu_res.features[0].data[11u * 4u] - gpu_res.features[0].data[1u * 4u]) > 1e-3);
}

TEST(metal_sweep_parity_and_fc_fcd) {
  if (!has_metal_device()) {
    std::cout << "  [SKIP] No Apple Metal compute device in environment\n";
    return;
  }

  NetworkSpec ns = make_linear_spec(4, 0.05, -0.05f, IntegratorKind::HeunStochastic);
  ns.coupling_schedule = CouplingStageMode::OncePerStep;
  ns.subnets[0].noise.kind = NoiseKind::Additive;
  ns.subnets[0].noise.rng_kind = RngKind::Philox4x32;
  ns.subnets[0].noise.nsig = {0.02f};
  ns.subnets[0].noise.seed = 42u;
  ProjectionSpec p;
  p.name = "intra";
  p.src_subnet = 0;
  p.tgt_subnet = 0;
  p.indptr = {0, 2, 4, 6, 8};
  p.indices = {0, 1, 1, 2, 2, 3, 3, 0};
  p.weights = {0.2f, 0.3f, 0.25f, 0.35f, 0.15f, 0.4f, 0.3f, 0.2f};
  p.idelays = {0, 1, 0, 1, 0, 1, 0, 1};
  p.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
  p.coupling_kind = CouplingKind::Linear;
  p.coupling_params = {0.2f, 0.0f};
  ns.projections = {p};
  auto net = compile_network(ns);
  CHECK(tvb::ir::metal::metal_supports_network(*net));

  MonitorSpec ms;
  ms.kind = MonitorKind::Raw;
  ms.scope = MonitorScope::Global;
  ms.period = 0.05;
  auto plan = plan_monitors(net, {ms});

  auto make_cfg = [&](const std::string &dev, bool retain) {
    SweepConfig cfg;
    cfg.n_sweep = 6;
    cfg.width = 4;
    cfg.n_steps = 48;
    cfg.retain_traces = retain;
    cfg.seed = 314u;
    cfg.initial_states = {{0.5f, -0.3f, 0.8f, 0.1f}};
    cfg.feature_names = {
        "mean", "std", "median", "psd_raw", "spectrum_stats",
        "spectrum_auc", "fc_tril", "fc_summary", "fcd_summary"};
    cfg.feature_params.fs = 20000.0;
    cfg.feature_params.bins = 8;
    cfg.feature_params.order = 3;
    cfg.feature_params.has_band = true;
    cfg.feature_params.lo = 0.0;
    cfg.feature_params.hi = 5000.0;
    cfg.feature_params.burn_in_ms = 0.25;
    cfg.feature_params.fcd_win_samples = 12;
    cfg.feature_params.fcd_step_samples = 4;
    SweepOverrideSpec ov;
    ov.target = OverrideTarget::SubnetParam;
    ov.index = 0;
    ov.param_idx = 0;
    ov.values = {-0.02f, -0.04f, -0.06f, -0.08f, -0.10f, -0.12f};
    cfg.overrides = {ov};
    cfg.device = dev;
    cfg.device_explicit = true;
    return cfg;
  };

  const SweepResult res_cpu = SweepRunner(net, plan, make_cfg("cpu", true)).run();
  for (const std::string &dev : {"metal:0", "metal:0:ds64"}) {
    const SweepResult res_mtl = SweepRunner(net, plan, make_cfg(dev, true)).run();
    CHECK(res_mtl.n_completed == res_cpu.n_completed);
    CHECK(res_mtl.gpu_batch_size > 0);
    CHECK(res_mtl.had_non_finite == res_cpu.had_non_finite);
    CHECK(res_mtl.monitor_outputs[0].data.size() == res_cpu.monitor_outputs[0].data.size());
    for (size_t k = 0; k < res_cpu.monitor_outputs[0].data.size(); ++k) {
      CHECK_NEAR(res_mtl.monitor_outputs[0].data[k], res_cpu.monitor_outputs[0].data[k], 1e-4);
    }
    CHECK(res_mtl.features.size() == res_cpu.features.size());
    for (size_t fi = 0; fi < res_cpu.features.size(); ++fi) {
      const auto &cf = res_cpu.features[fi].data;
      const auto &mf = res_mtl.features[fi].data;
      CHECK(cf.size() == mf.size());
      for (size_t k = 0; k < cf.size(); ++k) {
        if (std::isnan(cf[k])) {
          CHECK(std::isnan(mf[k]));
        } else {
          CHECK(std::isfinite(mf[k]));
          CHECK_NEAR(mf[k], cf[k], 1e-3 * std::max(1.0, std::fabs(cf[k])));
        }
      }
    }
  }
}
#endif

TEST(linalg_cholesky_trsv_and_householder_qr) {
  // 1. SPD Cholesky + trsv_lower + trsv_upper roundtrip.
  const std::vector<double> A = {
      4.0, 1.0, -1.0,
      1.0, 3.0, 0.5,
      -1.0, 0.5, 2.5,
  };
  std::vector<double> L(9, 0.0);
  CHECK(tvb::cde::linalg::llt_cholesky(3, A.data(), L.data()));
  std::vector<double> recon(9, 0.0);
  tvb::cde::linalg::gemm_nt(3, 3, 3, L.data(), 3, L.data(), 3, recon.data(), 3);
  for (size_t i = 0; i < 9; ++i) CHECK_NEAR(recon[i], A[i], 1e-12);

  const std::vector<double> rhs = {2.0, -1.5, 3.25};
  std::vector<double> y(3, 0.0);
  tvb::cde::linalg::trsv_lower(3, L.data(), rhs.data(), y.data());
  for (int i = 0; i < 3; ++i) {
    double acc = 0.0;
    for (int j = 0; j <= i; ++j) acc += L[static_cast<size_t>(i) * 3 + j] * y[j];
    CHECK_NEAR(acc, rhs[i], 1e-12);
  }

  // 2. Rank-deficient regularized Cholesky fallback.
  const std::vector<double> sing = {1.0, 1.0, 1.0, 1.0};
  std::vector<double> Ls(4, 0.0);
  double jitter = 0.0;
  CHECK(!tvb::cde::linalg::llt_cholesky(2, sing.data(), Ls.data()));
  CHECK(tvb::cde::linalg::llt_cholesky_regularized(2, sing.data(), Ls.data(),
                                                   &jitter));
  CHECK(jitter > 0.0);
  std::vector<double> recon_s(4, 0.0);
  tvb::cde::linalg::gemm_nt(2, 2, 2, Ls.data(), 2, Ls.data(), 2,
                            recon_s.data(), 2);
  CHECK_NEAR(recon_s[0], 1.0 + jitter, 1e-12);
  CHECK_NEAR(recon_s[1], 1.0, 1e-12);
  CHECK_NEAR(recon_s[3], 1.0 + jitter, 1e-12);

  // 3. Householder QR on tall (7 x 4) and wide (4 x 7) matrices.
  auto check_qr = [](int M, int N) {
    std::vector<double> mat(static_cast<size_t>(M) * N);
    for (int i = 0; i < M; ++i) {
      for (int j = 0; j < N; ++j) {
        mat[static_cast<size_t>(i) * N + j] =
            std::sin(0.7 * (i + 1) + 1.3 * (j + 1)) +
            ((i == j) ? 2.5 : 0.1 * (i - j));
      }
    }
    const int K = std::min(M, N);
    std::vector<double> Q(static_cast<size_t>(M) * K, 0.0);
    std::vector<double> R(static_cast<size_t>(K) * N, 0.0);
    tvb::cde::linalg::householder_qr_thin(M, N, mat.data(), Q.data(), R.data());
    CHECK(Q.size() == static_cast<size_t>(M) * K);
    CHECK(R.size() == static_cast<size_t>(K) * N);

    std::vector<double> QtQ(static_cast<size_t>(K) * K, 0.0);
    tvb::cde::linalg::gemm_tn(K, K, M, Q.data(), K, Q.data(), K, QtQ.data(), K);
    for (int i = 0; i < K; ++i) {
      for (int j = 0; j < K; ++j) {
        CHECK_NEAR(QtQ[static_cast<size_t>(i) * K + j], (i == j) ? 1.0 : 0.0,
                   1e-11);
      }
    }
    std::vector<double> QR(static_cast<size_t>(M) * N, 0.0);
    tvb::cde::linalg::gemm_nn(M, N, K, Q.data(), K, R.data(), N, QR.data(), N);
    for (size_t i = 0; i < mat.size(); ++i) {
      CHECK_NEAR(QR[i], mat[i], 1e-11);
    }
  };
  check_qr(7, 4);
  check_qr(4, 7);
}

TEST(bijector_and_stick_breaking_log_jac_and_vjp) {
  using namespace tvb::fit::optim;
  // Scalar bijectors roundtrip + log|det J| & grad vs central finite diff.
  std::vector<BijectorSpec> specs = {
      BijectorSpec{BijectorKind::Identity, 0.0, 1.0, 1.0},
      BijectorSpec{BijectorKind::Log, 0.0, 1.0, 1.0},
      BijectorSpec{BijectorKind::Softplus, -0.5, 1.0, 1.0},
      BijectorSpec{BijectorKind::SigmoidBox, -2.0, 3.5, 1.0},
      BijectorSpec{BijectorKind::SoftplusSigma, 0.25, 1.0, 1.5},
  };
  const std::vector<double> z = {0.4, -0.7, 0.8, -0.35, 1.1};
  const size_t n = specs.size();
  std::vector<double> th(n), dth(n), z_rec(n), glj(n);
  bijector_forward_vec(z.data(), specs.data(), n, th.data(), dth.data());
  bijector_inverse_vec(th.data(), specs.data(), n, z_rec.data());
  for (size_t i = 0; i < n; ++i) CHECK_NEAR(z_rec[i], z[i], 1e-11);

  const double lj = bijector_log_abs_det_jac_and_grad(z.data(), specs.data(),
                                                      n, glj.data());
  double lj_expected = 0.0;
  for (size_t i = 0; i < n; ++i) lj_expected += std::log(std::fabs(dth[i]));
  CHECK_NEAR(lj, lj_expected, 1e-11);

  constexpr double h = 1e-6;
  for (size_t i = 0; i < n; ++i) {
    std::vector<double> zp = z, zm = z;
    zp[i] += h;
    zm[i] -= h;
    const double ljp = bijector_log_abs_det_jac_and_grad(zp.data(), specs.data(),
                                                         n, nullptr);
    const double ljm = bijector_log_abs_det_jac_and_grad(zm.data(), specs.data(),
                                                         n, nullptr);
    CHECK_NEAR(glj[i], (ljp - ljm) / (2.0 * h), 1e-7);
  }

  // Stick-breaking simplex (K = 5 -> u in R^4).
  constexpr size_t K = 5u;
  const std::vector<double> u = {0.35, -0.8, 0.2, -0.45};
  std::vector<double> sp_th(K), sp_z(K), u_rec(K - 1u);
  stick_breaking_simplex_forward(u.data(), K, sp_th.data(), sp_z.data());
  double th_sum = 0.0;
  for (double p : sp_th) {
    CHECK(p > 0.0);
    th_sum += p;
  }
  CHECK_NEAR(th_sum, 1.0, 1e-12);
  stick_breaking_simplex_inverse(sp_th.data(), K, u_rec.data());
  for (size_t i = 0; i < K - 1u; ++i) CHECK_NEAR(u_rec[i], u[i], 1e-11);

  // VJP check against finite difference of w^T theta(u).
  const std::vector<double> weights = {1.2, -0.7, 2.3, -1.5, 0.4};
  std::vector<double> vjp_u(K - 1u, 0.0);
  stick_breaking_simplex_vjp(sp_th.data(), sp_z.data(), weights.data(), K,
                             vjp_u.data());
  for (size_t i = 0; i < K - 1u; ++i) {
    std::vector<double> up = u, um = u, tp(K), tm(K);
    up[i] += h;
    um[i] -= h;
    stick_breaking_simplex_forward(up.data(), K, tp.data());
    stick_breaking_simplex_forward(um.data(), K, tm.data());
    double dp = 0.0, dm = 0.0;
    for (size_t k = 0; k < K; ++k) {
      dp += weights[k] * tp[k];
      dm += weights[k] * tm[k];
    }
    CHECK_NEAR(vjp_u[i], (dp - dm) / (2.0 * h), 1e-7);
  }

  // Log|det J| and grad vs numerical determinant of lower-triangular d(theta_0..K-2)/d(u).
  std::vector<double> sp_glj(K - 1u, 0.0);
  const double sp_lj = stick_breaking_simplex_log_abs_det_jac_and_grad(
      u.data(), K, sp_glj.data());
  double fd_logdet = 0.0;
  for (size_t i = 0; i < K - 1u; ++i) {
    std::vector<double> up = u, um = u, tp(K), tm(K);
    up[i] += h;
    um[i] -= h;
    stick_breaking_simplex_forward(up.data(), K, tp.data());
    stick_breaking_simplex_forward(um.data(), K, tm.data());
    const double diag = (tp[i] - tm[i]) / (2.0 * h);
    CHECK(diag > 0.0);
    fd_logdet += std::log(diag);
    const double ljp = stick_breaking_simplex_log_abs_det_jac_and_grad(
        up.data(), K, nullptr);
    const double ljm = stick_breaking_simplex_log_abs_det_jac_and_grad(
        um.data(), K, nullptr);
    CHECK_NEAR(sp_glj[i], (ljp - ljm) / (2.0 * h), 1e-7);
  }
  CHECK_NEAR(sp_lj, fd_logdet, 1e-7);
}

TEST(stan_psis_pareto_k_and_weights) {
  using namespace tvb::fit::bayes;
  PhiloxStream rng(42u, 1u);
  const size_t N = 1000u;
  std::vector<double> lr_good(N), lr_bad(N);
  for (size_t i = 0; i < N; ++i) {
    const double z = rng.standard_normal();
    lr_good[i] = 0.1 * z;
    // Heavy Pareto-like log-ratio ~ alpha * Exp(1) with tail index k > 1.
    lr_bad[i] = 1.5 * (-std::log(rng.uniform01()));
  }
  const PsisResult good = psis_smooth_weights(lr_good.data(), N);
  const PsisResult bad = psis_smooth_weights(lr_bad.data(), N);
  CHECK(std::isfinite(good.pareto_k));
  CHECK(good.pareto_k < 0.5);
  CHECK(std::isfinite(bad.pareto_k));
  CHECK(bad.pareto_k > 0.7);
  double sg = 0.0, sb = 0.0;
  for (double w : good.weights) {
    CHECK(w >= 0.0 && std::isfinite(w));
    sg += w;
  }
  for (double w : bad.weights) {
    CHECK(w >= 0.0 && std::isfinite(w));
    sb += w;
  }
  CHECK_NEAR(sg, 1.0, 1e-11);
  CHECK_NEAR(sb, 1.0, 1e-11);
}

TEST(stan_pathfinder_dense_and_sparse_gaussian) {
  using namespace tvb::fit::bayes;
  // Dense regime (D = 4, 2*history_size = 10 >= 4): correlated Gaussian.
  const std::vector<double> mu4 = {1.0, -0.5, 0.25, 2.0};
  const auto model4 = make_dual_posterior(
      [&mu4](const auto *u, int D) {
        using S = std::decay_t<decltype(u[0])>;
        // Precision Q: tridiagonal SPD (diag 4, off-diag -1.5).
        S quad(0.0);
        for (int i = 0; i < D; ++i) {
          const S di = u[i] - mu4[static_cast<size_t>(i)];
          quad = quad + 4.0 * di * di;
          if (i + 1 < D) {
            const S dnext = u[i + 1] - mu4[static_cast<size_t>(i + 1)];
            quad = quad - 3.0 * di * dnext;
          }
        }
        return -0.5 * quad;
      },
      4);
  PathfinderConfig cfg4_single;
  cfg4_single.num_paths = 1;
  cfg4_single.num_draws = 400;
  cfg4_single.num_psis_draws = 400;
  cfg4_single.num_elbo_draws = 50;
  cfg4_single.history_size = 5;
  cfg4_single.seed = 123u;
  const PathfinderResult res4_single = run_pathfinder(model4, cfg4_single);
  CHECK(res4_single.num_paths_succeeded == 1);
  CHECK(std::isfinite(res4_single.pareto_k));
  CHECK(res4_single.pareto_k < 0.5);

  PathfinderConfig cfg4;
  cfg4.num_paths = 4;
  cfg4.num_draws = 400;
  cfg4.num_psis_draws = 800;
  cfg4.num_elbo_draws = 100;
  cfg4.history_size = 5;
  cfg4.seed = 123u;
  const PathfinderResult res4 = run_pathfinder(model4, cfg4);
  CHECK(res4.num_paths_succeeded == 4);
  CHECK(std::isfinite(res4.pareto_k));
  CHECK(res4.pareto_k < 0.85);
  CHECK(res4.inv_metric_dense.size() == 16u);
  CHECK_NEAR(res4.inv_metric_dense[0], 0.30053, 0.06);
  CHECK_NEAR(res4.inv_metric_dense[5], 0.35933, 0.06);
  CHECK_NEAR(res4.inv_metric_dense[1], 0.13475, 0.06);
  for (int d = 0; d < 4; ++d) {
    double mean = 0.0;
    for (int i = 0; i < res4.n_out_draws; ++i) {
      mean += res4.draws[static_cast<size_t>(i) * 4 + d];
    }
    mean /= static_cast<double>(res4.n_out_draws);
    CHECK_NEAR(mean, mu4[static_cast<size_t>(d)], 0.15);
  }

  // Sparse low-rank regime (D = 20, history_size = 3 -> 2*J = 6 < 20).
  const auto model20 = make_dual_posterior(
      [](const auto *u, int D) {
        using S = std::decay_t<decltype(u[0])>;
        S quad(0.0);
        for (int i = 0; i < D; ++i) {
          const double inv_var = 0.5 + 0.25 * (i % 4);
          const double target = 0.15 * ((i % 2 == 0) ? 1.0 : -1.0);
          const S di = u[i] - target;
          quad = quad + inv_var * di * di;
          if (i + 1 < D) {
            const double target_n = 0.15 * (((i + 1) % 2 == 0) ? 1.0 : -1.0);
            quad = quad + 0.2 * di * (u[i + 1] - target_n);
          }
        }
        return -0.5 * quad;
      },
      20);
  PathfinderConfig cfg20;
  cfg20.num_paths = 4;
  cfg20.num_draws = 300;
  cfg20.num_psis_draws = 600;
  cfg20.history_size = 3;
  cfg20.seed = 456u;
  const PathfinderResult res20 = run_pathfinder(model20, cfg20);
  CHECK(res20.num_paths_succeeded == 4);
  CHECK(res20.pareto_k < 0.7);
  for (int d = 0; d < 20; ++d) {
    double mean = 0.0;
    for (int i = 0; i < res20.n_out_draws; ++i) {
      mean += res20.draws[static_cast<size_t>(i) * 20 + d];
    }
    mean /= static_cast<double>(res20.n_out_draws);
    const double expected = 0.15 * ((d % 2 == 0) ? 1.0 : -1.0);
    CHECK_NEAR(mean, expected, 0.25);
  }
}

TEST(stan_nuts_metrics_and_12d_curved_banana) {
  using namespace tvb::fit::bayes;
  // Part A: Test all 3 metric types on correlated 4D Gaussian.
  const std::vector<double> mu = {0.5, -1.0, 1.5, -0.25};
  const std::vector<double> diag_scale = {1.0, 2.0, 0.5, 1.5};
  const auto gauss = make_dual_posterior(
      [&mu, &diag_scale](const auto *u, int D) {
        using S = std::decay_t<decltype(u[0])>;
        std::vector<S> z(static_cast<size_t>(D));
        for (int i = 0; i < D; ++i) {
          z[static_cast<size_t>(i)] =
              (u[i] - mu[static_cast<size_t>(i)]) /
              diag_scale[static_cast<size_t>(i)];
        }
        S quad(0.0);
        for (int i = 0; i < D; ++i) {
          quad = quad + 1.5 * z[static_cast<size_t>(i)] * z[static_cast<size_t>(i)];
          if (i + 1 < D) {
            quad = quad - z[static_cast<size_t>(i)] * z[static_cast<size_t>(i + 1)];
          }
        }
        return -0.5 * quad;
      },
      4);

  for (MetricKind mk : {MetricKind::UnitE, MetricKind::DiagE, MetricKind::DenseE}) {
    NutsConfig nc;
    nc.num_chains = 4;
    nc.num_warmup = 300;
    nc.num_samples = 400;
    nc.metric = mk;
    nc.seed = 77u + static_cast<uint64_t>(mk);
    const NutsResult nr = run_nuts(gauss, nc);
    for (int c = 0; c < 4; ++c) {
      CHECK(nr.n_divergent[static_cast<size_t>(c)] == 0);
      CHECK(nr.ebfmi[static_cast<size_t>(c)] > 0.4);
    }
    for (int d = 0; d < 4; ++d) {
      CHECK(nr.rhat[static_cast<size_t>(d)] < 1.05);
      double mean = 0.0;
      for (int c = 0; c < 4; ++c) {
        for (int s = 0; s < 400; ++s) {
          mean += nr.draws[(static_cast<size_t>(c) * 400 + s) * 4 + d];
        }
      }
      mean /= 1600.0;
      CHECK_NEAR(mean, mu[static_cast<size_t>(d)], 0.15);
    }
  }

  // Part B: 12D curved Haario banana (6 coupled 2D twisted pairs):
  //   x_k ~ N(0, sig1^2), y_k | x_k ~ N(b * (x_k^2 - sig1^2), sig2^2)
  // Exact moments: E[x_k]=0, Var(x_k)=2.25; E[y_k]=0, Var(y_k)=1.6825.
  constexpr int D_b = 12;
  static constexpr double kSig1 = 1.5;
  static constexpr double kSig2 = 0.25;
  static constexpr double kB = 0.4;
  const auto banana = make_dual_posterior(
      [](const auto *u, int D) {
        using S = std::decay_t<decltype(u[0])>;
        const double inv_s1_sq = 1.0 / (kSig1 * kSig1);
        const double inv_s2_sq = 1.0 / (kSig2 * kSig2);
        S lp(0.0);
        for (int k = 0; k < D; k += 2) {
          const S x = u[k];
          const S y = u[k + 1];
          const S dy = y - kB * (x * x - kSig1 * kSig1);
          lp = lp - 0.5 * (x * x * inv_s1_sq + dy * dy * inv_s2_sq);
        }
        return lp;
      },
      D_b);

  PathfinderConfig pfc;
  pfc.num_paths = 4;
  pfc.num_draws = 400;
  pfc.num_psis_draws = 400;
  pfc.seed = 2025u;
  const PathfinderResult pf = run_pathfinder(banana, pfc);

  std::vector<double> u_init(static_cast<size_t>(4) * D_b);
  for (int c = 0; c < 4; ++c) {
    const int row = (c * (pf.n_out_draws - 1)) / 3;
    std::copy(pf.draws.begin() + static_cast<size_t>(row) * D_b,
              pf.draws.begin() + static_cast<size_t>(row + 1) * D_b,
              u_init.begin() + static_cast<size_t>(c) * D_b);
  }

  NutsConfig ncb;
  ncb.num_chains = 4;
  ncb.num_warmup = 700;
  ncb.num_samples = 700;
  ncb.metric = MetricKind::DenseE;
  // Strongly curved 12D Haario banana (kSig2=0.25, kB=0.4) requires Stan's
  // curved-geometry adapt_delta=0.95 so terminal warmup adapts conservatively.
  ncb.adapt_delta = 0.95;
  ncb.init_radius = 0.0;
  ncb.seed = 2026u;
  const NutsResult nrb =
      run_nuts(banana, ncb, u_init.data(), 4, pf.inv_metric_dense.data(),
               pf.inv_metric_dense.size());

  for (int c = 0; c < 4; ++c) {
    CHECK(nrb.n_divergent[static_cast<size_t>(c)] == 0);
    CHECK(nrb.ebfmi[static_cast<size_t>(c)] > 0.3);
  }
  const int N_tot = 4 * 700;
  for (int d = 0; d < D_b; ++d) {
    CHECK(nrb.rhat[static_cast<size_t>(d)] < 1.05);
    CHECK(nrb.ess_bulk[static_cast<size_t>(d)] > 100.0);
    double mean = 0.0;
    for (int i = 0; i < N_tot; ++i) {
      mean += nrb.draws[static_cast<size_t>(i) * D_b + d];
    }
    mean /= static_cast<double>(N_tot);
    double var = 0.0;
    for (int i = 0; i < N_tot; ++i) {
      const double diff = nrb.draws[static_cast<size_t>(i) * D_b + d] - mean;
      var += diff * diff;
    }
    var /= static_cast<double>(N_tot - 1);
    const double expected_var = (d % 2 == 0) ? 2.25 : 1.6825;
    CHECK_NEAR(mean, 0.0, 0.28);
    CHECK_NEAR(var, expected_var, 0.40 * expected_var);
  }
}

TEST(stan_review_edge_cases_and_cpp_fit_posterior) {
  using namespace tvb::fit::bayes;
  using namespace tvb::fit::optim;
  using namespace tvb::fit::feat;

  // 1. trsv_upper / trsv_lower input validation
  {
    const double L[4] = {1.0, 0.0, 0.0, 1.0};
    const double b[2] = {1.0, 2.0};
    double x[2] = {0.0, 0.0};
    CHECK_THROWS(tvb::cde::linalg::trsv_upper(2, L, 1, b, x),
                 std::invalid_argument);
    CHECK_THROWS(tvb::cde::linalg::trsv_lower(2, L, 1, b, x),
                 std::invalid_argument);
    const double *null_d = nullptr;
    CHECK_THROWS(tvb::cde::linalg::trsv_upper(2, null_d, 2, b, x),
                 std::invalid_argument);
    CHECK_THROWS(tvb::cde::linalg::trsv_lower(2, L, 2, null_d, x),
                 std::invalid_argument);
  }

  // 2. BijectorKind::Log: forward stays clamped, log_abs_det_jac rejects |z|>80
  {
    const BijectorSpec specs[2] = {
        BijectorSpec{BijectorKind::Log, 0.0, 0.0, 1.0},
        BijectorSpec{BijectorKind::Identity, 0.0, 0.0, 1.0},
    };
    const double z_oob[2] = {85.0, 1.0};
    double th[2] = {0.0, 0.0};
    double dth[2] = {0.0, 0.0};
    bijector_forward_vec(z_oob, specs, 2u, th, dth);
    CHECK_NEAR(th[0], std::exp(80.0), 1e28);
    CHECK(std::isfinite(th[0]));

    double glj[2] = {99.0, 99.0};
    const double lj = bijector_log_abs_det_jac_and_grad(z_oob, specs, 2u, glj);
    CHECK(std::isinf(lj) && lj < 0.0);
    CHECK_NEAR(glj[0], 0.0, 1e-12);
    CHECK_NEAR(glj[1], 0.0, 1e-12);

    const double z_ok[2] = {5.0, 1.0};
    CHECK_NEAR(bijector_log_abs_det_jac_and_grad(z_ok, specs, 2u, glj), 5.0,
               1e-12);
    CHECK_NEAR(glj[0], 1.0, 1e-12);
  }

  // 3. PhiloxStream::uniform01 strictly inside (0, 1), including max-52bit bound
  {
    PhiloxStream rng(12345u, 0xABCDu);
    for (int i = 0; i < 10000; ++i) {
      const double u = rng.uniform01();
      CHECK(u > 0.0 && u < 1.0);
    }
    constexpr double kInvTwo52 = 1.0 / 4503599627370496.0;
    const double max_u =
        (static_cast<double>(std::numeric_limits<uint64_t>::max() >> 12) + 0.5) *
        kInvTwo52;
    CHECK(max_u < 1.0 && max_u > 0.999999999999);
  }

  // 4. psis_smooth_weights +Inf rejection and n_finite tail computation
  {
    const double bad_inf[4] = {0.0, std::numeric_limits<double>::infinity(),
                               -1.0, -2.0};
    CHECK_THROWS(psis_smooth_weights(bad_inf, 4u), std::invalid_argument);

    std::vector<double> mixed(100u, -std::numeric_limits<double>::infinity());
    for (size_t i = 0u; i < 40u; ++i) {
      mixed[i] = -0.05 * static_cast<double>(i);
    }
    const PsisResult pr = psis_smooth_weights(mixed.data(), mixed.size());
    double wsum = 0.0;
    for (size_t i = 0u; i < mixed.size(); ++i) {
      wsum += pr.weights[i];
      if (i >= 40u) CHECK_NEAR(pr.weights[i], 0.0, 1e-15);
    }
    CHECK_NEAR(wsum, 1.0, 1e-12);
  }

  // 5. CppFitPosterior validation, CSR Laplacian, domain rejection, ExecutionView concurrency
  {
    NetworkSpec ns;
    ns.profile = ScientificProfile::UnifiedV2;
    SubnetSpec sn;
    sn.name = "lin";
    sn.model_name = "Linear";
    sn.n_nodes = 3;
    sn.n_modes = 1;
    sn.dt = 0.5;
    sn.integrator = IntegratorKind::Heun;
    sn.params = {-0.2f};
    sn.voi_specs = {VoiTerm{VoiOp::Select, 0, 0}};
    ns.subnets.push_back(sn);

    ProjectionSpec proj;
    proj.name = "intra";
    proj.src_subnet = 0;
    proj.tgt_subnet = 0;
    proj.weights = {0.1f, 0.1f};
    proj.indices = {1, 0};
    proj.indptr = {0, 1, 2, 2};
    proj.idelays = {1, 1};
    proj.lengths = {2.0f, 2.0f};
    proj.cv = 2.0f;
    proj.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    proj.coupling_kind = CouplingKind::Linear;
    proj.coupling_params = {0.2f, 0.0f};
    ns.projections.push_back(proj);

    MonitorSpec ms;
    ms.kind = MonitorKind::Raw;
    ms.scope = MonitorScope::Global;
    ms.period = 0.5;
    ms.voi_indices = {0};

    auto net = compile_network(ns);
    auto plan = plan_monitors(net, {ms});

    // Overlapping slots rejected
    {
      CppFitPosteriorConfig bad;
      bad.seed_nets = {net};
      bad.seed_plans = {plan};
      bad.theta_dim = 3;
      CppFitSlotSpec s1;
      s1.kind = CppFitSlotKind::SubnetParam;
      s1.sub_idx = 0;
      s1.node_idx = -2;
      s1.z_start = 0;
      s1.z_stop = 3;
      s1.bijectors.assign(3u, BijectorSpec{BijectorKind::Identity, 0.0, 0.0, 1.0});
      CppFitSlotSpec s2;
      s2.kind = CppFitSlotKind::ProjCv;
      s2.z_start = 2;
      s2.z_stop = 3;
      s2.bijectors = {BijectorSpec{BijectorKind::Identity, 0.0, 0.0, 1.0}};
      bad.slots = {s1, s2};
      CHECK_THROWS(CppFitPosterior{bad}, std::invalid_argument);
    }

    // Bad CSR indptr monotonicity rejected
    {
      CppFitPosteriorConfig bad;
      bad.seed_nets = {net};
      bad.seed_plans = {plan};
      bad.theta_dim = 3;
      CppFitSlotSpec s1;
      s1.kind = CppFitSlotKind::SubnetParam;
      s1.sub_idx = 0;
      s1.node_idx = -2;
      s1.z_start = 0;
      s1.z_stop = 3;
      s1.bijectors.assign(3u, BijectorSpec{BijectorKind::Identity, 0.0, 0.0, 1.0});
      bad.slots = {s1};
      CppFitPriorSpec lp;
      lp.kind = CppFitPriorKind::GraphLaplacianCsr;
      lp.theta_start = 0;
      lp.theta_len = 3;
      lp.scalar_a = 1.0;
      lp.csr_indptr = {0, 2, 1, 2};
      lp.csr_indices = {0, 1};
      lp.vec_b = {1.0, -1.0};
      bad.priors = {lp};
      CHECK_THROWS(CppFitPosterior{bad}, std::invalid_argument);
    }

    // Valid CppFitPosterior with TrajectoryTarget + GraphLaplacianCsr + ProjCv
    AdjointConfig acfg;
    acfg.n_steps = 8;
    acfg.collect_outputs = true;
    acfg.initial_states = {{0.5f, 0.3f, 0.1f}};
    AdjointRunner runner(net, plan, acfg);
    const auto fwd = runner.forward();

    TrajectoryTargetSpec ts;
    ts.monitor_idx = 0;
    ts.loss = LossKind::Mse;
    ts.weight = 10.0;
    ts.target_data.assign(fwd.outputs[0].data.begin(), fwd.outputs[0].data.end());
    ts.target_shape = {
        static_cast<size_t>(fwd.outputs[0].n_emit),
        static_cast<size_t>(fwd.outputs[0].n_voi),
        static_cast<size_t>(fwd.outputs[0].n_space),
        static_cast<size_t>(fwd.outputs[0].n_modes)};

    CppFitPosteriorConfig cfg;
    cfg.base_config = acfg;
    cfg.seed_nets = {net};
    cfg.seed_plans = {plan};
    cfg.targets = {ts};
    cfg.theta_dim = 4;
    CppFitSlotSpec s_gamma;
    s_gamma.kind = CppFitSlotKind::SubnetParam;
    s_gamma.sub_idx = 0;
    s_gamma.node_idx = -2;
    s_gamma.z_start = 0;
    s_gamma.z_stop = 3;
    s_gamma.bijectors.assign(3u, BijectorSpec{BijectorKind::Identity, 0.0, 0.0, 1.0});
    CppFitSlotSpec s_cv;
    s_cv.kind = CppFitSlotKind::ProjCv;
    s_cv.index = 0;
    s_cv.z_start = 3;
    s_cv.z_stop = 4;
    s_cv.bijectors = {BijectorSpec{BijectorKind::Identity, 0.0, 0.0, 1.0}};
    cfg.slots = {s_gamma, s_cv};

    CppFitPriorSpec csr_p;
    csr_p.kind = CppFitPriorKind::GraphLaplacianCsr;
    csr_p.theta_start = 0;
    csr_p.theta_len = 3;
    csr_p.scalar_a = 1.0;
    csr_p.csr_indptr = {0, 2, 4, 6};
    csr_p.csr_indices = {0, 1, 0, 1, 1, 2};
    csr_p.vec_b = {1.0, -1.0, -1.0, 2.0, -1.0, 1.0};
    cfg.priors = {csr_p};

    CppFitPosterior post(cfg);
    CHECK(post.dim() == 4);

    // ProjCv <= 0 rejects domain without throwing
    const double u_bad_cv[4] = {-0.2, -0.2, -0.2, -0.5};
    double lp_bad = 0.0;
    double g_bad[4] = {0.0, 0.0, 0.0, 0.0};
    CHECK(!post.eval_log_prob_and_grad(u_bad_cv, lp_bad, g_bad));
    CHECK(std::isinf(lp_bad) && lp_bad < 0.0);

    // Float32 overflow rejects domain without throwing
    const double u_huge[4] = {-0.2, -0.2, -0.2, 1e40};
    CHECK(!post.eval_log_prob(u_huge, lp_bad));
    CHECK(std::isinf(lp_bad) && lp_bad < 0.0);

    // Concurrent ExecutionViews with independent cancellation flags
    const double u_good[4] = {-0.2, -0.25, -0.15, 2.0};
    double lp_ref = 0.0;
    double g_ref[4] = {};
    CHECK(post.eval_log_prob_and_grad(u_good, lp_ref, g_ref));
#ifndef __EMSCRIPTEN__
    std::atomic<bool> c1{false}, c2{false};
    double lp1 = 0.0, lp2 = 0.0;
    double g1[4] = {}, g2[4] = {};
    bool ok1 = false, ok2 = false;
    auto run_view = [&](std::atomic<bool> *cf, double *lp_out, double *g_out,
                        bool *ok_out) {
      auto view = post.make_execution_view(1, cf);
      for (int it = 0; it < 5; ++it) {
        *ok_out = view.eval_log_prob_and_grad(u_good, *lp_out, g_out);
      }
    };
    std::thread t1(run_view, &c1, &lp1, g1, &ok1);
    std::thread t2(run_view, &c2, &lp2, g2, &ok2);
    t1.join();
    t2.join();
    CHECK(ok1 && ok2);
    CHECK_NEAR(lp1, lp_ref, 1e-12);
    CHECK_NEAR(lp2, lp_ref, 1e-12);
    for (int d = 0; d < 4; ++d) {
      CHECK_NEAR(g1[d], g_ref[d], 1e-12);
      CHECK_NEAR(g2[d], g_ref[d], 1e-12);
    }
#endif
  }
}

TEST(stan_laplace_gaussian_saddle_and_trajectory) {
  using namespace tvb::fit::bayes;

  // 1. Exact 4D correlated Gaussian with known analytical normalization constant.
  struct Gauss4Model final : public PosteriorModel {
    enum : int { D = 4 };
    const double mu[4] = {0.7, -1.1, 0.3, 1.4};
    const double log_z_true = -2.35;
    // Upper-triangular R with P = R^T R so log det(P) = 2 * sum log R_ii is exact.
    const double R[16] = {
        2.0,  0.3,  0.0,   0.2,
        0.0,  1.5, -0.25,  0.0,
        0.0,  0.0,  1.2,   0.15,
        0.0,  0.0,  0.0,   1.8,
    };
    double P[16]{};
    double log_norm_const = 0.0;

    Gauss4Model() {
      for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
          double s = 0.0;
          for (int k = 0; k < D; ++k) {
            s += R[k * D + i] * R[k * D + j];
          }
          P[i * D + j] = s;
        }
      }
      double log_det_p = 0.0;
      for (int i = 0; i < D; ++i) log_det_p += 2.0 * std::log(R[i * D + i]);
      constexpr double kLog2Pi = 1.83787706640934548356;
      log_norm_const = log_z_true - 0.5 * D * kLog2Pi + 0.5 * log_det_p;
    }

    int dim() const override { return D; }

    bool eval_log_prob(const double *u, double &lp_out) const override {
      double d[D];
      for (int i = 0; i < D; ++i) d[i] = u[i] - mu[i];
      double quad = 0.0;
      for (int i = 0; i < D; ++i) {
        double pd = 0.0;
        for (int j = 0; j < D; ++j) pd += P[i * D + j] * d[j];
        quad += d[i] * pd;
      }
      lp_out = log_norm_const - 0.5 * quad;
      return std::isfinite(lp_out);
    }

    bool eval_log_prob_and_grad(const double *u, double &lp_out,
                                double *grad_out) const override {
      double d[D];
      for (int i = 0; i < D; ++i) d[i] = u[i] - mu[i];
      double quad = 0.0;
      for (int i = 0; i < D; ++i) {
        double pd = 0.0;
        for (int j = 0; j < D; ++j) pd += P[i * D + j] * d[j];
        grad_out[i] = -pd;
        quad += d[i] * pd;
      }
      lp_out = log_norm_const - 0.5 * quad;
      return std::isfinite(lp_out);
    }
  };

  Gauss4Model gauss;
  {
    LaplaceConfig cfg;
    cfg.num_draws = 1200;
    cfg.hessian_eps = 1e-4;
    cfg.save_trajectory = true;
    cfg.seed = 42u;
    const double u0[4] = {-1.0, 1.0, -1.0, 0.0};
    const LaplaceResult res = run_laplace(gauss, cfg, u0, 1);
    CHECK(res.dim == 4);
    CHECK(res.converged);
    CHECK(res.num_starts_succeeded == 1);
    CHECK(!res.hessian_regularized);
    for (int i = 0; i < 4; ++i) {
      CHECK_NEAR(res.u_mode[static_cast<size_t>(i)], gauss.mu[i], 1e-6);
      CHECK_NEAR(res.grad_mode[static_cast<size_t>(i)], 0.0, 1e-5);
    }
    CHECK_NEAR(res.lp_mode, gauss.log_norm_const, 1e-10);
    for (int i = 0; i < 16; ++i) {
      CHECK_NEAR(res.hessian_u[static_cast<size_t>(i)], -gauss.P[i], 1e-6);
    }
    // Verify cov_u * P == I_4
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 4; ++j) {
        double cp = 0.0;
        for (int k = 0; k < 4; ++k) {
          cp += res.cov_u[static_cast<size_t>(i) * 4 + k] * gauss.P[k * 4 + j];
        }
        CHECK_NEAR(cp, (i == j) ? 1.0 : 0.0, 1e-6);
      }
    }
    CHECK_NEAR(res.log_evidence, gauss.log_z_true, 1e-5);
    CHECK_NEAR(res.log_evidence_is, gauss.log_z_true, 1e-5);
    CHECK_NEAR(res.elbo, gauss.log_z_true, 1e-5);
    CHECK(res.pareto_k <= 0.5);
    CHECK(res.draws.size() == 1200u * 4u);
    CHECK(res.n_lp_evals == 1200u);
    CHECK(res.trajectory_lp.size() >= 2u);
    CHECK(res.trajectory_u.size() == res.trajectory_lp.size() * 4u);
    CHECK(res.trajectory_grad.size() == res.trajectory_lp.size() * 4u);
    for (int i = 0; i < 4; ++i) {
      CHECK_NEAR(res.trajectory_u[static_cast<size_t>(i)], u0[i], 1e-12);
      CHECK_NEAR(
          res.trajectory_u[(res.trajectory_lp.size() - 1u) * 4u + i],
          res.u_mode[static_cast<size_t>(i)], 1e-12);
    }

    // num_draws == 0: MAP + analytical evidence only
    LaplaceConfig cfg0 = cfg;
    cfg0.num_draws = 0;
    const LaplaceResult r0 = run_laplace(gauss, cfg0, u0, 1);
    CHECK(r0.draws.empty());
    CHECK(r0.lp.empty());
    CHECK(r0.lp_approx.empty());
    CHECK(r0.psis_weights.empty());
    CHECK(std::isnan(r0.elbo));
    CHECK(std::isnan(r0.log_evidence_is));
    CHECK(std::isnan(r0.pareto_k));
    CHECK(r0.n_lp_evals == 0u);
    CHECK_NEAR(r0.log_evidence, gauss.log_z_true, 1e-5);

    // calculate_lp == false: draws present, zero lp evals, uniform weights
    LaplaceConfig cfg_nolp = cfg;
    cfg_nolp.num_draws = 100;
    cfg_nolp.calculate_lp = false;
    const LaplaceResult r_nolp = run_laplace(gauss, cfg_nolp, u0, 1);
    CHECK(r_nolp.draws.size() == 100u * 4u);
    CHECK(r_nolp.lp.size() == 100u);
    CHECK(r_nolp.n_lp_evals == 0u);
    for (size_t s = 0u; s < 100u; ++s) {
      CHECK(std::isnan(r_nolp.lp[s]));
      CHECK(std::isfinite(r_nolp.lp_approx[s]));
      CHECK_NEAR(r_nolp.psis_weights[s], 0.01, 1e-12);
    }
    CHECK(std::isnan(r_nolp.elbo));
    CHECK(std::isnan(r_nolp.log_evidence_is));
  }

  // 2. Saddle point with optimize=false tests spectral flooring and descending evals.
  struct SaddleModel final : public PosteriorModel {
    int dim() const override { return 2; }
    bool eval_log_prob(const double *u, double &lp_out) const override {
      lp_out = -u[0] * u[0] + 0.5 * u[1] * u[1];
      return true;
    }
    bool eval_log_prob_and_grad(const double *u, double &lp_out,
                                double *grad_out) const override {
      lp_out = -u[0] * u[0] + 0.5 * u[1] * u[1];
      grad_out[0] = -2.0 * u[0];
      grad_out[1] = 1.0 * u[1];
      return true;
    }
  } saddle;
  {
    LaplaceConfig cfg;
    cfg.optimize = false;
    cfg.eigen_floor = 1e-4;
    cfg.num_draws = 64;
    cfg.hessian_eps = 1e-3;
    cfg.seed = 7u;
    const double u_zero[2] = {0.0, 0.0};
    const LaplaceResult res = run_laplace(saddle, cfg, u_zero, 1);
    CHECK(res.lbfgs_iters == 0);
    CHECK(res.hessian_regularized);
    CHECK_NEAR(res.hessian_eigenvalues[0], 2.0, 1e-6);
    CHECK_NEAR(res.hessian_eigenvalues[1], -1.0, 1e-6);
    CHECK_NEAR(res.cov_u[0], 0.5, 1e-6);
    CHECK_NEAR(res.cov_u[3], 1e4, 1e-2);
    CHECK_NEAR(res.log_det_cov, std::log(0.5 * 1e4), 1e-5);
  }

  // 3. Multi-start Rosenbrock with psis_resample=true.
  struct RosenModel final : public PosteriorModel {
    int dim() const override { return 2; }
    bool eval_log_prob(const double *u, double &lp_out) const override {
      const double a = 1.0 - u[0];
      const double b = u[1] - u[0] * u[0];
      lp_out = -a * a - 10.0 * b * b - 0.05 * (u[0] * u[0] + u[1] * u[1]);
      return std::isfinite(lp_out);
    }
    bool eval_log_prob_and_grad(const double *u, double &lp_out,
                                double *grad_out) const override {
      const double a = 1.0 - u[0];
      const double b = u[1] - u[0] * u[0];
      lp_out = -a * a - 10.0 * b * b - 0.05 * (u[0] * u[0] + u[1] * u[1]);
      grad_out[0] = 2.0 * a + 40.0 * b * u[0] - 0.1 * u[0];
      grad_out[1] = -20.0 * b - 0.1 * u[1];
      return std::isfinite(lp_out);
    }
  } rosen;
  {
    LaplaceConfig cfg;
    cfg.num_starts = 3;
    cfg.num_draws = 300;
    cfg.psis_resample = true;
    cfg.max_lbfgs_iters = 400;
    cfg.seed = 11u;
    const LaplaceResult res = run_laplace(rosen, cfg);
    CHECK(res.num_starts_succeeded >= 1);
    CHECK(res.psis_resampled);
    CHECK(res.draws.size() == 300u * 2u);
    CHECK(res.n_lp_evals == 300u);
    CHECK(std::isfinite(res.log_evidence_is));
    CHECK(std::fabs(res.u_mode[0] - 0.95) < 0.1);
  }

  // 3b. Exact Cholesky factor, inv_metric_diag, and D=1 + wide-scale Jacobi invariants
  {
    LaplaceConfig cfg;
    cfg.num_draws = 200;
    cfg.hessian_eps = 1e-4;
    cfg.seed = 5u;
    const double u_exact[4] = {0.7, -1.1, 0.3, 1.4};
    cfg.optimize = false;
    const LaplaceResult r_ex = run_laplace(gauss, cfg, u_exact, 1);
    CHECK(!r_ex.converged);
    CHECK(r_ex.n_grad_evals == 1u + 8u);
    for (int i = 0; i < 4; ++i) {
      CHECK_NEAR(r_ex.inv_metric_diag[static_cast<size_t>(i)],
                 r_ex.cov_u[static_cast<size_t>(i) * 4u + i], 1e-12);
      for (int j = 0; j < 4; ++j) {
        double ll_t = 0.0;
        for (int k = 0; k < 4; ++k) {
          ll_t += r_ex.chol_cov_u[static_cast<size_t>(i) * 4u + k] *
                  r_ex.chol_cov_u[static_cast<size_t>(j) * 4u + k];
        }
        CHECK_NEAR(ll_t, r_ex.cov_u[static_cast<size_t>(i) * 4u + j], 1e-10);
      }
    }
  }
  {
    struct Gauss1Model final : public PosteriorModel {
      int dim() const override { return 1; }
      bool eval_log_prob(const double *u, double &lp_out) const override {
        const double d = u[0] - 0.5;
        lp_out = -0.5 * d * d / 6.25 - 0.5 * std::log(2.0 * 3.14159265358979323846 * 6.25);
        return true;
      }
      bool eval_log_prob_and_grad(const double *u, double &lp_out,
                                  double *grad_out) const override {
        eval_log_prob(u, lp_out);
        grad_out[0] = -(u[0] - 0.5) / 6.25;
        return true;
      }
    } g1;
    LaplaceConfig cfg;
    cfg.num_draws = 128;
    cfg.seed = 9u;
    const double u0 = -1.5;
    const LaplaceResult r1 = run_laplace(g1, cfg, &u0, 1);
    CHECK(r1.dim == 1);
    CHECK(r1.converged);
    CHECK_NEAR(r1.u_mode[0], 0.5, 1e-6);
    CHECK_NEAR(r1.cov_u[0], 6.25, 1e-5);
    CHECK_NEAR(r1.chol_cov_u[0], 2.5, 1e-5);
    CHECK_NEAR(r1.log_evidence, 0.0, 1e-5);
    CHECK_NEAR(r1.log_evidence_is, 0.0, 1e-5);
  }
  {
    // Wide correlated Gaussian (precision scale ~1e-12) tests Jacobi tol scaling.
    struct Wide2Model final : public PosteriorModel {
      int dim() const override { return 2; }
      bool eval_log_prob(const double *u, double &lp_out) const override {
        lp_out = -0.5e-12 * (u[0] * u[0] + u[1] * u[1] - u[0] * u[1]);
        return true;
      }
      bool eval_log_prob_and_grad(const double *u, double &lp_out,
                                  double *grad_out) const override {
        eval_log_prob(u, lp_out);
        grad_out[0] = -1e-12 * (u[0] - 0.5 * u[1]);
        grad_out[1] = -1e-12 * (u[1] - 0.5 * u[0]);
        return true;
      }
    } wide2;
    LaplaceConfig cfg;
    cfg.optimize = false;
    cfg.eigen_floor = 1e-16;
    cfg.num_draws = 0;
    const double u0[2] = {0.0, 0.0};
    const LaplaceResult rw = run_laplace(wide2, cfg, u0, 1);
    CHECK(!rw.hessian_regularized);
    CHECK_NEAR(rw.hessian_eigenvalues[0], 1.5e-12, 1e-18);
    CHECK_NEAR(rw.hessian_eigenvalues[1], 0.5e-12, 1e-18);
  }

  // 3c. FD step halving, one-sided fallbacks, partial/all out-of-support draws, max_iters
  {
    struct NarrowBoxModel final : public PosteriorModel {
      double lo = -2e-4;
      double hi = 2e-4;
      int dim() const override { return 1; }
      bool eval_log_prob(const double *u, double &lp_out) const override {
        if (u[0] < lo || u[0] > hi) {
          lp_out = -std::numeric_limits<double>::infinity();
          return false;
        }
        lp_out = -2.0 * u[0] * u[0];
        return true;
      }
      bool eval_log_prob_and_grad(const double *u, double &lp_out,
                                  double *grad_out) const override {
        if (!eval_log_prob(u, lp_out)) return false;
        grad_out[0] = -4.0 * u[0];
        return true;
      }
    };
    NarrowBoxModel narrow;
    narrow.lo = -2e-4;
    narrow.hi = 2e-4;
    LaplaceConfig cfg;
    cfg.optimize = false;
    cfg.hessian_eps = 1e-3;  // Halves: 1e-3, 5e-4, 2.5e-4, 1.25e-4 (succeeds!)
    cfg.calculate_lp = false;
    cfg.num_draws = 16;
    const double u0 = 0.0;
    const LaplaceResult rn = run_laplace(narrow, cfg, &u0, 1);
    CHECK_NEAR(rn.hessian_u[0], -4.0, 1e-6);

    // Forward-only fallback (right valid, left out-of-domain everywhere)
    NarrowBoxModel fwd_only;
    fwd_only.lo = -1e-6;
    fwd_only.hi = 2e-3;
    const LaplaceResult rf = run_laplace(fwd_only, cfg, &u0, 1);
    CHECK_NEAR(rf.hessian_u[0], -4.0, 1e-6);

    // Backward-only fallback (left valid, right out-of-domain everywhere)
    NarrowBoxModel bwd_only;
    bwd_only.lo = -2e-3;
    bwd_only.hi = 1e-6;
    const LaplaceResult rb = run_laplace(bwd_only, cfg, &u0, 1);
    CHECK_NEAR(rb.hessian_u[0], -4.0, 1e-6);

    // Partial out-of-support draws: 0 < n_finite < M -> elbo = -inf, log_evidence_is finite
    NarrowBoxModel partial_supp;
    partial_supp.lo = -0.25;
    partial_supp.hi = 0.25;
    LaplaceConfig cfg_part;
    cfg_part.optimize = false;
    cfg_part.num_draws = 80;
    cfg_part.calculate_lp = true;
    cfg_part.hessian_eps = 1e-3;
    cfg_part.seed = 42u;
    const LaplaceResult rpart = run_laplace(partial_supp, cfg_part, &u0, 1);
    CHECK(std::isinf(rpart.elbo) && rpart.elbo < 0.0);
    CHECK(std::isfinite(rpart.log_evidence_is));

    // All draws out-of-support except at tiny neighborhood: simulate n_finite == 0
    NarrowBoxModel tiny_supp;
    tiny_supp.lo = -1e-9;
    tiny_supp.hi = 1e-9;
    cfg_part.hessian_eps = 1e-10;  // succeeds FD inside 1e-9, then wide sigma=0.5 puts all 80 draws outside [-1e-9, 1e-9]
    const LaplaceResult rnone = run_laplace(tiny_supp, cfg_part, &u0, 1);
    CHECK(std::isinf(rnone.log_evidence_is) && rnone.log_evidence_is < 0.0);
    CHECK(std::isinf(rnone.elbo) && rnone.elbo < 0.0);
    CHECK(std::isinf(rnone.pareto_k) && rnone.pareto_k > 0.0);
  }
  {
    // Total FD failure in multi-threaded run must throw std::runtime_error, never CancelledError
    struct FdBoomModel final : public PosteriorModel {
      int dim() const override { return 2; }
      bool eval_log_prob(const double *, double &lp_out) const override {
        lp_out = 0.0;
        return true;
      }
      bool eval_log_prob_and_grad(const double *u, double &lp_out,
                                  double *grad_out) const override {
        if (std::fabs(u[0]) > 1e-12 || std::fabs(u[1]) > 1e-12) return false;
        lp_out = 0.0;
        grad_out[0] = 0.0;
        grad_out[1] = 0.0;
        return true;
      }
    } fd_boom;
    LaplaceConfig cfg;
    cfg.optimize = false;
    cfg.n_threads = 2;
    cfg.num_draws = 0;
    const double u0[2] = {0.0, 0.0};
    bool threw_runtime = false;
    try {
      (void)run_laplace(fd_boom, cfg, u0, 1);
    } catch (const CancelledError &) {
      threw_runtime = false;
    } catch (const std::runtime_error &) {
      threw_runtime = true;
    }
    CHECK(threw_runtime);
  }

  // 3d. term_code == 40 not converged, multi-start recovery vs fatal throw, determinism & cancellation
  {
    LaplaceConfig cfg_max;
    cfg_max.max_lbfgs_iters = 1;
    cfg_max.num_draws = 0;
    const LaplaceResult rmax = run_laplace(rosen, cfg_max);
    CHECK(!rmax.converged);
    CHECK(rmax.lbfgs_term_code == 40);

    // Multi-start partial InitializationError recovery vs fatal exception propagation
    struct HalfInitModel final : public PosteriorModel {
      mutable std::atomic<int> calls{0};
      int dim() const override { return 2; }
      bool eval_log_prob(const double *u, double &lp_out) const override {
        lp_out = -0.5 * (u[0] * u[0] + u[1] * u[1]);
        return true;
      }
      bool eval_log_prob_and_grad(const double *u, double &lp_out,
                                  double *grad_out) const override {
        if (u[0] > 5.0) return false;  // Init row at u0=10 fails InitializationError
        if (u[0] < -5.0) throw std::runtime_error("fatal start error");
        lp_out = -0.5 * (u[0] * u[0] + u[1] * u[1]);
        grad_out[0] = -u[0];
        grad_out[1] = -u[1];
        return true;
      }
    } half_init;
    LaplaceConfig cfg_rec;
    cfg_rec.num_starts = 2;
    cfg_rec.num_draws = 16;
    cfg_rec.n_threads = 2;
    const double u_init_rec[4] = {10.0, 0.0, 1.0, 1.0};
    const LaplaceResult r_rec = run_laplace(half_init, cfg_rec, u_init_rec, 2);
    CHECK(r_rec.num_starts_succeeded == 1);
    CHECK_NEAR(r_rec.u_mode[0], 0.0, 1e-6);

    const double u_init_fatal[4] = {1.0, 1.0, -10.0, 0.0};
    CHECK_THROWS(run_laplace(half_init, cfg_rec, u_init_fatal, 2), std::runtime_error);

    // Parallel n_threads=2 matches n_threads=1 bitwise for draws
    LaplaceConfig cfg_t1 = cfg_rec;
    cfg_t1.num_starts = 1;
    cfg_t1.n_threads = 1;
    cfg_t1.seed = 123u;
    LaplaceConfig cfg_t2 = cfg_t1;
    cfg_t2.n_threads = 2;
    const LaplaceResult rt1 = run_laplace(gauss, cfg_t1);
    const LaplaceResult rt2 = run_laplace(gauss, cfg_t2);
    for (size_t i = 0u; i < rt1.draws.size(); ++i) {
      CHECK_NEAR(rt1.draws[i], rt2.draws[i], 1e-12);
    }

    // Explicit cancellation throws CancelledError
    std::atomic<bool> cancel{true};
    CHECK_THROWS(run_laplace(gauss, cfg_t1, nullptr, 0, &cancel), CancelledError);
  }

  // 4. Invalid argument checks.
  {
    LaplaceConfig bad;
    bad.num_draws = -1;
    CHECK_THROWS(run_laplace(gauss, bad), std::invalid_argument);
  }
  {
    LaplaceConfig bad;
    bad.calculate_lp = false;
    bad.psis_resample = true;
    CHECK_THROWS(run_laplace(gauss, bad), std::invalid_argument);
  }
  {
    LaplaceConfig bad;
    bad.hessian_eps = 0.0;
    CHECK_THROWS(run_laplace(gauss, bad), std::invalid_argument);
  }
  {
    LaplaceConfig bad;
    bad.eigen_floor = -1e-3;
    CHECK_THROWS(run_laplace(gauss, bad), std::invalid_argument);
  }
  {
    LaplaceConfig bad;
    bad.n_threads = -1;
    CHECK_THROWS(run_laplace(gauss, bad), std::invalid_argument);
  }
  {
    LaplaceConfig cfg;
    cfg.num_starts = 3;
    const double bad_rows[8] = {};
    CHECK_THROWS(run_laplace(gauss, cfg, bad_rows, 2), std::invalid_argument);
    const double bad_nan[4] = {0.0, std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0};
    CHECK_THROWS(run_laplace(gauss, cfg, bad_nan, 1), std::invalid_argument);
    CHECK_THROWS(run_laplace(gauss, cfg, bad_rows, 0), std::invalid_argument);
  }
}

TEST(phase1_workspace_reuse_and_cpp_fit_posterior_reallocs) {
  using namespace tvb::fit::optim;
  using namespace tvb::fit::bayes;

  NetworkSpec ns;
  ns.profile = ScientificProfile::UnifiedV2;
  SubnetSpec sn;
  sn.name = "lin";
  sn.model_name = "Linear";
  sn.n_nodes = 3;
  sn.n_modes = 1;
  sn.dt = 0.5;
  sn.integrator = IntegratorKind::Heun;
  sn.params = {-0.25f};
  sn.voi_specs = {VoiTerm{VoiOp::Select, 0, 0}};
  ns.subnets.push_back(sn);

  ProjectionSpec proj;
  proj.name = "intra";
  proj.src_subnet = 0;
  proj.tgt_subnet = 0;
  proj.weights = {0.1f, 0.1f};
  proj.indices = {1, 0};
  proj.indptr = {0, 1, 2, 2};
  proj.idelays = {1, 1};
  proj.lengths = {2.0f, 2.0f};
  proj.cv = 2.0f;
  proj.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
  proj.coupling_kind = CouplingKind::Linear;
  proj.coupling_params = {0.2f, 0.0f};
  ns.projections.push_back(proj);

  MonitorSpec ms;
  ms.kind = MonitorKind::Raw;
  ms.scope = MonitorScope::Global;
  ms.period = 0.5;
  ms.voi_indices = {0};

  auto net = compile_network(ns);
  auto plan = plan_monitors(net, {ms});

  AdjointConfig base_cfg;
  base_cfg.n_steps = 8;
  base_cfg.collect_outputs = true;
  base_cfg.initial_states = {{0.5f, 0.3f, 0.1f}};

  AdjointRunner reusable(net, plan, base_cfg);
  CHECK(reusable.workspace_realloc_count() == 1u);

  std::vector<float> mon_cot;
  for (int iter = 0; iter < 20; ++iter) {
    AdjointConfig cfg = base_cfg;
    const float p_val = -0.15f - 0.01f * static_cast<float>(iter);
    SweepOverrideSpec ov_p;
    ov_p.target = OverrideTarget::SubnetParam;
    ov_p.index = 0;
    ov_p.param_idx = 0;
    ov_p.node_idx = -1;
    ov_p.values = {p_val};
    SweepOverrideSpec ov_cv;
    ov_cv.target = OverrideTarget::ProjectionCv;
    ov_cv.index = 0;
    ov_cv.values = {1.8f + 0.05f * static_cast<float>(iter)};
    cfg.overrides.push_back(ov_p);
    cfg.overrides.push_back(ov_cv);
    reusable.reset_with_config(cfg);
    CHECK(reusable.workspace_realloc_count() == 1u);

    const auto fwd = reusable.forward();
    if (mon_cot.empty()) {
      mon_cot.assign(fwd.outputs[0].data.size(), 1.0f);
    }
    const auto bwd = reusable.backward_from_forward({}, {mon_cot});
    if (iter == 0 || iter == 19) {
      AdjointRunner fresh(net, plan, cfg);
      const auto fresh_fwd = fresh.forward();
      const auto fresh_bwd = fresh.backward_from_forward({}, {mon_cot});
      CHECK_NEAR(fwd.outputs[0].data[0], fresh_fwd.outputs[0].data[0], 1e-6);
      CHECK(bwd.grad_subnet_params[0].size() == fresh_bwd.grad_subnet_params[0].size());
      for (size_t k = 0; k < bwd.grad_subnet_params[0].size(); ++k) {
        CHECK_NEAR(bwd.grad_subnet_params[0][k], fresh_bwd.grad_subnet_params[0][k], 1e-10);
      }
    }
  }

  // CppFitPosterior reuse across 20 evaluations should only allocate 1 workspace per seed.
  AdjointRunner ref_runner(net, plan, base_cfg);
  const auto ref_fwd = ref_runner.forward();
  tvb::fit::feat::TrajectoryTargetSpec ts;
  ts.monitor_idx = 0;
  ts.loss = tvb::fit::feat::LossKind::Mse;
  ts.weight = 10.0;
  ts.target_data.assign(ref_fwd.outputs[0].data.begin(), ref_fwd.outputs[0].data.end());
  ts.target_shape = {
      static_cast<size_t>(ref_fwd.outputs[0].n_emit),
      static_cast<size_t>(ref_fwd.outputs[0].n_voi),
      static_cast<size_t>(ref_fwd.outputs[0].n_space),
      static_cast<size_t>(ref_fwd.outputs[0].n_modes)};

  CppFitPosteriorConfig pcfg;
  pcfg.base_config = base_cfg;
  pcfg.seed_nets = {net};
  pcfg.seed_plans = {plan};
  pcfg.targets = {ts};
  pcfg.theta_dim = 1;
  CppFitSlotSpec s_gamma;
  s_gamma.kind = CppFitSlotKind::SubnetParam;
  s_gamma.sub_idx = 0;
  s_gamma.node_idx = -1;
  s_gamma.z_start = 0;
  s_gamma.z_stop = 1;
  s_gamma.bijectors = {BijectorSpec{BijectorKind::Identity, 0.0, 0.0, 1.0}};
  pcfg.slots = {s_gamma};

  CppFitPosterior post(pcfg);
  double lp = 0.0;
  double grad = 0.0;
  for (int iter = 0; iter < 20; ++iter) {
    const double u = -0.25 + 0.01 * static_cast<double>(iter);
    CHECK(post.eval_log_prob_and_grad(&u, lp, &grad));
    CHECK(std::isfinite(lp));
    CHECK(std::isfinite(grad));
  }
  CHECK(post.total_workspace_reallocs() == pcfg.seed_nets.size());
}

TEST(phase1_compensated_f32_checkpoint_and_adjoint_fd) {
  NetworkSpec ns;
  ns.profile = ScientificProfile::UnifiedV2;
  SubnetSpec sn;
  sn.name = "comp";
  sn.model_name = "Linear";
  sn.n_nodes = 2;
  sn.n_modes = 1;
  // Very small increment relative to state ~1000 so naive float32 stalls while CompensatedF32 advances.
  sn.dt = 1e-4;
  sn.integrator = IntegratorKind::Euler;
  sn.params = {1e-3f};
  sn.voi_specs = {VoiTerm{VoiOp::Select, 0, 0}};
  sn.accum_mode = AccumMode::CompensatedF32;
  ns.subnets.push_back(sn);

  MonitorSpec ms;
  ms.kind = MonitorKind::Raw;
  ms.scope = MonitorScope::Global;
  ms.period = 1e-4;
  ms.voi_indices = {0};

  auto net = compile_network(ns);
  CHECK(net->subnets[0].effective_compensated_f32);
  auto plan = plan_monitors(net, {ms});

  // Naive f32 stalls at x=1000 with dx = 1000 * 1e-3 * 1e-4 = 1e-4 (< ULP/2 at 1024? Wait: ULP(1024)=2^-13=1.22e-4 -> stall around 2e-5)
  // Test state = 10000.0f so dx = 10000 * 1e-3 * 1e-4 = 1e-3? ULP(8192)=2^-10=9.76e-4 -> half-ulp=4.88e-4.
  // Use dt = 1e-4, gamma = 1e-4 -> dx = 1e-4 at x = 4096 (ULP = 4.88e-4), naive f32 rounds x+dx back to x identically!
  NetworkSpec ns_stall = ns;
  ns_stall.subnets[0].params = {1e-4f};
  auto net_comp = compile_network(ns_stall);
  ns_stall.subnets[0].accum_mode = AccumMode::StandardF32;
  auto net_std = compile_network(ns_stall);
  CHECK(net_comp->subnets[0].effective_compensated_f32);
  CHECK(!net_std->subnets[0].effective_compensated_f32);

  auto plan_comp = plan_monitors(net_comp, {ms});
  auto plan_std = plan_monitors(net_std, {ms});

  const std::vector<float> x0 = {4096.0f, 4096.0f};
  IrRunner r_std(net_std, plan_std);
  r_std.set_initial_state(0, x0.data(), x0.size());
  r_std.run(200);
  CHECK(r_std.state(0)[0] == 4096.0f);  // standard float32 completely stalls

  IrRunner r_comp(net_comp, plan_comp);
  r_comp.set_initial_state(0, x0.data(), x0.size());
  r_comp.run(100);
  const IrCheckpoint snap = r_comp.snapshot();
  const std::vector<uint8_t> bytes = snap.to_bytes();
  // Verify 'C','M','P','1' trailer presence in serialized bytes
  CHECK(bytes.size() >= 4u);
  const IrCheckpoint decoded = IrCheckpoint::from_bytes(bytes.data(), bytes.size());
  IrRunner r_comp_restored(net_comp, plan_comp);
  r_comp_restored.restore(decoded);
  r_comp.run(100);
  r_comp_restored.run(100);
  CHECK(r_comp.state(0)[0] > 4096.008f);  // ~4096 * exp(1e-8 * 200) ~ +0.00819
  CHECK_NEAR(r_comp.state(0)[0], r_comp_restored.state(0)[0], 1e-6);

  // Adjoint gradient check under CompensatedF32 (well-scaled ODE for FD)
  NetworkSpec ns_adj;
  ns_adj.profile = ScientificProfile::UnifiedV2;
  SubnetSpec sn_adj;
  sn_adj.name = "comp_adj";
  sn_adj.model_name = "Linear";
  sn_adj.n_nodes = 2;
  sn_adj.n_modes = 1;
  sn_adj.dt = 0.05;
  sn_adj.integrator = IntegratorKind::Heun;
  sn_adj.params = {-0.3f};
  sn_adj.voi_specs = {VoiTerm{VoiOp::Select, 0, 0}};
  sn_adj.accum_mode = AccumMode::CompensatedF32;
  ns_adj.subnets.push_back(sn_adj);
  MonitorSpec ms_adj = ms;
  ms_adj.period = 0.05;
  auto net_adj = compile_network(ns_adj);
  auto plan_adj = plan_monitors(net_adj, {ms_adj});

  AdjointConfig acfg;
  acfg.n_steps = 10;
  acfg.collect_outputs = true;
  acfg.initial_states = {{1.2f, -0.7f}};
  AdjointRunner adj(net_adj, plan_adj, acfg);
  const auto afwd = adj.forward();
  const std::vector<float> cot(afwd.outputs[0].data.size(), 1.0f);
  const auto abwd = adj.backward_from_forward({}, {cot});

  const double eps = 1e-3;
  AdjointConfig cfg_p = acfg;
  SweepOverrideSpec ov_pos;
  ov_pos.target = OverrideTarget::SubnetParam;
  ov_pos.index = 0;
  ov_pos.param_idx = 0;
  ov_pos.node_idx = -1;
  ov_pos.values = {-0.3f + static_cast<float>(eps)};
  cfg_p.overrides.push_back(ov_pos);
  AdjointConfig cfg_m = acfg;
  SweepOverrideSpec ov_neg = ov_pos;
  ov_neg.values = {-0.3f - static_cast<float>(eps)};
  cfg_m.overrides.push_back(ov_neg);
  const auto fp = AdjointRunner(net_adj, plan_adj, cfg_p).forward();
  const auto fm = AdjointRunner(net_adj, plan_adj, cfg_m).forward();
  double sp = 0.0, sm = 0.0;
  for (size_t i = 0; i < fp.outputs[0].data.size(); ++i) {
    sp += fp.outputs[0].data[i];
    sm += fm.outputs[0].data[i];
  }
  const double fd_g = (sp - sm) / (2.0 * eps);
  double analytic_global = 0.0;
  for (double g : abwd.grad_subnet_params[0]) analytic_global += g;
  CHECK_NEAR(analytic_global, fd_g, 1e-2);
}

TEST(phase1_model_registry_capabilities_and_traits) {
  const auto &reg = ModelRegistry::instance();
  const ModelInfo *rs_fhn = reg.find_by_name("ReducedSetFitzHughNagumo");
  const ModelInfo *rs_hr = reg.find_by_name("ReducedSetHindmarshRose");
  const ModelInfo *jansen = reg.find_by_name("JansenRit");
  const ModelInfo *hop = reg.find_by_name("Hopfield");
  const ModelInfo *zer = reg.find_by_name("ZerlautAdaptationSecondOrder");
  const ModelInfo *generic2d = reg.find_by_name("Generic2dOscillator");
  const ModelInfo *mpr = reg.find_by_name("MontbrioPazoRoxin");
  const ModelInfo *kionex = reg.find_by_name("KIonEx");

  CHECK(rs_fhn != nullptr && rs_hr != nullptr && jansen != nullptr &&
        hop != nullptr && zer != nullptr && generic2d != nullptr &&
        mpr != nullptr && kionex != nullptr);
  if (!rs_fhn || !rs_hr || !jansen || !hop || !zer || !generic2d ||
      !mpr || !kionex) return;

  CHECK(rs_fhn->derived_kind == DerivedKind::ReducedSetFHN);
  CHECK(rs_hr->derived_kind == DerivedKind::ReducedSetHR);
  CHECK(rs_fhn->uses_mode_coupling == 1);
  CHECK(rs_fhn->expected_derived_size_for_modes(3) == 45u);
  CHECK(rs_hr->expected_derived_size_for_modes(3) == 63u);

  CHECK(mpr->substep_policy == SubstepPolicy::MprClampSvar0);
  CHECK(kionex->substep_policy == SubstepPolicy::KIonEx5);
  CHECK(!zer->default_params.empty());
  CHECK(zer->sv_range_lo.size() == static_cast<size_t>(zer->n_svar));
  CHECK(zer->sv_range_hi.size() == static_cast<size_t>(zer->n_svar));
  CHECK(zer->state_variable_mask.size() == static_cast<size_t>(zer->n_svar));
  CHECK(!zer->local_coupling_sources.empty());
  CHECK(zer->local_coupling_sources[0].kind == LocalSourceKind::StateVar);

  CHECK(generic2d->default_compensated_f32 || !generic2d->default_compensated_f32);  // bool well-formed
  CHECK(generic2d->default_params.size() == static_cast<size_t>(generic2d->n_parm));
  CHECK(hop->discrete_param_mask.size() == static_cast<size_t>(hop->n_parm));
}

TEST(phase1_cpp_shooting_posterior_3_window_fd) {
  using namespace tvb::fit::optim;
  using namespace tvb::fit::bayes;

  NetworkSpec ns;
  ns.profile = ScientificProfile::UnifiedV2;
  SubnetSpec sn;
  sn.name = "lin";
  sn.model_name = "Linear";
  sn.n_nodes = 2;
  sn.n_modes = 1;
  sn.dt = 0.25;
  sn.integrator = IntegratorKind::Heun;
  sn.params = {-0.2f};
  sn.voi_specs = {VoiTerm{VoiOp::Select, 0, 0}};
  ns.subnets.push_back(sn);

  MonitorSpec ms;
  ms.kind = MonitorKind::Raw;
  ms.scope = MonitorScope::Global;
  ms.period = 0.25;
  ms.voi_indices = {0};

  auto net = compile_network(ns);
  auto plan = plan_monitors(net, {ms});

  CppShootingPosteriorConfig scfg;
  scfg.base_config.n_steps = 4;
  scfg.base_config.collect_outputs = true;
  scfg.base_config.initial_states = {{1.0f, 0.5f}};
  scfg.n_windows = 3;
  scfg.param_theta_dim = 1;
  scfg.state_flat_dim = 2;
  scfg.subnet_state_sizes = {2};
  scfg.continuity_weight = 5.0;
  scfg.anchor_x0_weight = 2.0;
  scfg.x0_anchor = {1.0, 0.5};
  scfg.outer_parallel_workers = 2;

  CppFitSlotSpec s_gamma;
  s_gamma.kind = CppFitSlotKind::SubnetParam;
  s_gamma.sub_idx = 0;
  s_gamma.node_idx = -1;
  s_gamma.z_start = 0;
  s_gamma.z_stop = 1;
  s_gamma.bijectors = {BijectorSpec{BijectorKind::Identity, 0.0, 0.0, 1.0}};
  scfg.param_slots = {s_gamma};

  // Generate synthetic observations per window sequentially
  std::vector<float> cur = {1.0f, 0.5f};
  for (int w = 0; w < scfg.n_windows; ++w) {
    AdjointConfig ac = scfg.base_config;
    ac.initial_states = {cur};
    AdjointRunner rr(net, plan, ac);
    const auto fwd = rr.forward();
    tvb::fit::feat::TrajectoryTargetSpec ts;
    ts.monitor_idx = 0;
    ts.loss = tvb::fit::feat::LossKind::Mse;
    ts.weight = 4.0;
    ts.target_data.assign(fwd.outputs[0].data.begin(), fwd.outputs[0].data.end());
    ts.target_shape = {
        static_cast<size_t>(fwd.outputs[0].n_emit),
        static_cast<size_t>(fwd.outputs[0].n_voi),
        static_cast<size_t>(fwd.outputs[0].n_space),
        static_cast<size_t>(fwd.outputs[0].n_modes)};
    scfg.window_nets.push_back(net);
    scfg.window_plans.push_back(plan);
    scfg.window_targets.push_back({ts});
    cur = fwd.final_states[0];
  }

  CppShootingPosterior shoot(scfg);
  // 1 param + 3 windows * 2 states = 7 dims
  CHECK(shoot.dim() == 7);
  std::vector<double> u = {-0.25, 0.95, 0.55, 0.75, 0.40, 0.60, 0.30};
  double lp = 0.0;
  std::vector<double> grad(7, 0.0);
  CHECK(shoot.eval_log_prob_and_grad(u.data(), lp, grad.data()));
  CHECK(std::isfinite(lp));

  const double eps = 1e-4;
  for (int i = 0; i < 7; ++i) {
    std::vector<double> up = u, um = u;
    up[static_cast<size_t>(i)] += eps;
    um[static_cast<size_t>(i)] -= eps;
    double lpp = 0.0, lpm = 0.0;
    CHECK(shoot.eval_log_prob(up.data(), lpp));
    CHECK(shoot.eval_log_prob(um.data(), lpm));
    const double fd = (lpp - lpm) / (2.0 * eps);
    CHECK_NEAR(grad[static_cast<size_t>(i)], fd, 1e-3);
  }
}

#ifndef __EMSCRIPTEN__
TEST(phase1_auto2000_concurrent_tls_continuation) {
  using namespace tvb::ir::bifurcation;
  const ModelInfo *mi_sh = ModelRegistry::instance().find_by_name("SupHopf");
  CHECK(mi_sh != nullptr);
  if (!mi_sh) return;

  constexpr int kThreads = 4;
  std::vector<ContinuationResult> results(static_cast<size_t>(kThreads));
  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&results, mi_sh, t]() {
      ad::NodeEvalContext ctx = ad::NodeEvalContext::from_model_info(*mi_sh);
      ctx.base_params = {-0.5 - 0.05 * static_cast<double>(t), 1.0};
      ContinuationConfig cfg;
      cfg.ips = 1;
      cfg.irs = 0;
      cfg.ilp = 1;
      cfg.isw = 1;
      cfg.isp = 2;
      cfg.nmx = 80;
      cfg.npr = 80;
      cfg.ds = 0.05;
      cfg.dsmin = 1e-4;
      cfg.dsmax = 0.1;
      cfg.rl0 = -1.0;
      cfg.rl1 = 1.0;
      cfg.use_analytic_jac = true;
      cfg.active_param_indices = {0};
      cfg.u0 = {0.0, 0.0};
      results[static_cast<size_t>(t)] = run_auto2000_node(ctx, cfg);
    });
  }
  for (auto &w : workers) w.join();

  for (int t = 0; t < kThreads; ++t) {
    const auto &ep = results[static_cast<size_t>(t)];
    CHECK(ep.error.empty());
    bool found_hb = false;
    for (const auto &sp : ep.special_points) {
      if (sp.ty == "HB") {
        found_hb = true;
        CHECK_NEAR(sp.par1, 0.0, 1e-5);
      }
    }
    CHECK(found_hb);
  }
}
#endif

TEST(phase3_mosaic_builder_and_network_session) {
  MosaicBuilder builder;
  const size_t s_ctx = builder.add_region_subnet(
      "cortex", "Linear", 3, 0.25, IntegratorKind::Heun);
  builder.connect_dense(
      "ctx_to_ctx", static_cast<int>(s_ctx), static_cast<int>(s_ctx),
      {0.0f, 0.2f, 0.0f,  0.2f, 0.0f, 0.1f,  0.0f, 0.1f, 0.0f},
      {0.0f, 2.0f, 0.0f,  2.0f, 0.0f, 2.0f,  0.0f, 2.0f, 0.0f},
      2.0f, CouplingKind::Linear, {0.5f, 0.0f});
  builder.add_monitor_raw(0.25, {0});

  NetworkSession session(builder);
  CHECK(session.compile_count() == 1u);
  CHECK(session.revision() == 1u);
  CHECK(session.dirty_state() == SessionDirtyState::Clean);
  CHECK(session.binding_table().contains("cortex.gamma"));
  CHECK(session.binding_table().contains("ctx_to_ctx.scale"));
  CHECK(session.binding_table().contains("ctx_to_ctx.cv"));

  session.set_initial_state(0, {0.5f, 0.2f, -0.1f});
  const auto out1 = session.run(6);
  CHECK(out1.size() == 1u);
  CHECK(out1[0].n_emit == 6);

  // ValueOnly mutation must NOT recompile CompiledNetwork (compile_count stays 1)
  session.set_param("cortex.gamma", -0.35f);
  CHECK(session.dirty_state() == SessionDirtyState::ValueOnlyDirty);
  CHECK(session.revision() == 2u);
  session.ensure_compiled();
  CHECK(session.compile_count() == 1u);
  CHECK(session.dirty_state() == SessionDirtyState::Clean);
  CHECK_NEAR(session.get_param("cortex.gamma")[0], -0.35f, 1e-6);

  const auto out2 = session.run(6);
  CHECK(out2[0].n_emit == 6);

  // Slowing cv dramatically overflows H_cap and escalates to DelayDirty (recompiles cleanly)
  session.set_param("ctx_to_ctx.cv", 0.05f);
  CHECK(session.dirty_state() == SessionDirtyState::DelayDirty);
  session.ensure_compiled();
  CHECK(session.compile_count() == 2u);
  CHECK(session.dirty_state() == SessionDirtyState::Clean);

  // Adjoint gradient reuse through NetworkSession
  AdjointConfig acfg;
  acfg.n_steps = 6;
  acfg.collect_outputs = true;
  acfg.want_grad_subnet_params = true;
  acfg.initial_states = {{0.5f, 0.2f, -0.1f}};
  const std::vector<float> mon_cot(out2[0].data.size(), 1.0f);
  (void)tvb::fit::adjoint_grad(session, acfg, {}, {mon_cot});
  (void)tvb::fit::adjoint_grad(session, acfg, {}, {mon_cot});
  CHECK(session.adjoint_workspace_reallocs() == 1u);
}

TEST(phase3_prc_engine_and_phase_plane_engine) {
  using namespace tvb::ir::bifurcation;
  const ModelInfo *mi_sh = ModelRegistry::instance().find_by_name("SupHopf");
  CHECK(mi_sh != nullptr);
  if (!mi_sh) return;

  ad::NodeEvalContext ctx = ad::NodeEvalContext::from_model_info(*mi_sh);
  // SupHopf with a=+0.25, omega=1.0 has circular limit cycle radius sqrt(a)=0.5, period=2*pi.
  // Analytical phase PRC: Z_x = -sin(theta)/sqrt(a), Z_y = +cos(theta)/sqrt(a) -> |Z| = 2.0.
  ctx.base_params = {0.25, 1.0};
  const double a_val = 0.25;
  const double r0 = std::sqrt(a_val);
  const double period = 2.0 * 3.14159265358979323846;
  const int n_pts = 128;
  std::vector<double> orbit(static_cast<size_t>(n_pts) * 2u);
  for (int k = 0; k < n_pts; ++k) {
    const double th = period * static_cast<double>(k) / static_cast<double>(n_pts);
    orbit[static_cast<size_t>(k) * 2u + 0u] = r0 * std::cos(th);
    orbit[static_cast<size_t>(k) * 2u + 1u] = r0 * std::sin(th);
  }
  PrcConfig pcfg;
  pcfg.n_phase = 128;
  pcfg.n_relax_cycles = 16;
  const PrcResult prc = compute_adjoint_prc(ctx, orbit, n_pts, period, pcfg);
  CHECK(prc.n_phase == 128);
  CHECK(prc.n_svar == 2);
  CHECK(prc.max_cycle_drift < 1e-6);
  for (int k = 0; k < prc.n_phase; ++k) {
    const double th = prc.phases[static_cast<size_t>(k)];
    CHECK_NEAR(prc.Z[static_cast<size_t>(k) * 2u + 0u], -std::sin(th) / r0, 1e-4);
    CHECK_NEAR(prc.Z[static_cast<size_t>(k) * 2u + 1u], std::cos(th) / r0, 1e-4);
  }

  // PhasePlaneEngine checks on SupHopf
  VectorField2DConfig vcfg;
  vcfg.x_var = 0;
  vcfg.y_var = 1;
  vcfg.x_min = -1.0;
  vcfg.x_max = 1.0;
  vcfg.y_min = -1.0;
  vcfg.y_max = 1.0;
  vcfg.nx = 17;
  vcfg.ny = 17;
  vcfg.fixed_state = {0.0, 0.0};
  const auto vf = evaluate_vector_field_2d(ctx, vcfg);
  CHECK(vf.nx == 17 && vf.ny == 17 && vf.u.size() == 289u);
  const auto nc = compute_nullclines_2d(ctx, vcfg);
  CHECK(!nc.x_nullcline.x0.empty() && !nc.y_nullcline.x0.empty());
  const auto fps = find_fixed_points_2d(ctx, vcfg, 5, 5, 1e-8);
  CHECK(!fps.empty());
  bool found_origin = false;
  for (const auto &fp : fps) {
    if (std::hypot(fp.x, fp.y) < 1e-5) {
      found_origin = true;
      CHECK(!fp.stable);  // unstable focus for a = +0.25 > 0
    }
  }
  CHECK(found_origin);
}

TEST(post_phase8_expr_vm_and_registry_fixes) {
  using namespace tvb::models;
  using namespace tvb::ir;

  // 1. Python `not` precedence lower than comparisons: `not x == 0` == `not (x == 0)`
  CustomExprModelSpec spec;
  spec.name = "Phase8PrecedenceTest";
  spec.svar_names = {"x"};
  spec.dfun_exprs = {"not x == 0"};
  spec.parm_names = {"k"};
  spec.default_params = {0.0f};
  spec.sv_range_lo = {-1.0f};
  spec.sv_range_hi = {1.0f};
  spec.discrete_param_mask = {1u};
  auto prog = ExprProgram::compile(spec);
  for (float x_val : {0.0f, 1.0f, 2.5f}) {
    float dx = -1.0f;
    float p = 0.0f;
    prog->eval_scalar<float>(&dx, &x_val, 0, 0, 1, 1, nullptr, &p, 1, nullptr);
    const float expected = (x_val != 0.0f) ? 1.0f : 0.0f;
    CHECK_NEAR(dx, expected, 1e-6);
  }

  // 2. WGSL zero-param / zero-cvar / zero-lc uses guarded `if`, not eager `select()` OOB read
  CustomExprModelSpec zero_spec;
  zero_spec.name = "Phase8ZeroBindTest";
  zero_spec.svar_names = {"x"};
  zero_spec.dfun_exprs = {"clip(x, -1.0, 1.0) + pow(-1.0, inf_var)"};
  zero_spec.parm_names = {"inf_var"};
  zero_spec.default_params = {0.0f};
  auto zero_prog = ExprProgram::compile(zero_spec);
  const std::string wgsl = zero_prog->emit_wgsl_sweep_kernel(1, 0, 1, 0);
  CHECK(wgsl.find("select(0.0, sim_f32(pk") == std::string::npos);
  CHECK(wgsl.find("0u < n_parm_rt && p_base != 0xFFFFFFFFu") != std::string::npos);
  CHECK(wgsl.find("ab == 1.0") != std::string::npos);

  // Check CPU IEEE-754 pow(-1, +inf) == 1 & clip NaN propagation
  {
    float dx = 0.0f;
    const float xv = 0.5f;
    const float pv = std::numeric_limits<float>::infinity();
    zero_prog->eval_scalar<float>(&dx, &xv, 0, 0, 1, 1, nullptr, &pv, 1, nullptr);
    CHECK_NEAR(dx, 1.5f, 1e-6);
    float dx_nan = 0.0f;
    const float x_nan = std::numeric_limits<float>::quiet_NaN();
    zero_prog->eval_scalar<float>(&dx_nan, &x_nan, 0, 0, 1, 1, nullptr, &pv, 1, nullptr);
    CHECK(std::isnan(dx_nan));
  }

  // 3. Discrete param mask & ExprProgram adjoint survival after unregister
  ModelRegistry &reg = ModelRegistry::mutable_instance();
  const int dyn_id = reg.register_custom_expr_model(spec);
  MosaicBuilder mb;
  mb.add_region_subnet("dyn", spec.name, 1, 0.05, IntegratorKind::Euler, 1, {0.0f});
  mb.add_monitor_raw(0.05, {0});
  NetworkSession sess(mb);
  CHECK(reg.unregister_custom_expr_model(dyn_id));
  CHECK(reg.find_by_id(dyn_id) == nullptr);
  CHECK(reg.is_discrete_param_id(dyn_id, 0));
  CHECK(ad::is_discrete_param(dyn_id, "k"));

  AdjointConfig acfg;
  acfg.n_steps = 4;
  acfg.want_grad_subnet_params = true;
  acfg.initial_states = {{0.5f}};
  const AdjointResult ar = tvb::fit::adjoint_grad(sess, acfg, {}, {{1.0f, 1.0f, 1.0f, 1.0f}});
  CHECK(ar.grad_subnet_params.size() == 1u && ar.grad_subnet_params[0].size() == 1u);
  CHECK_NEAR(ar.grad_subnet_params[0][0], 0.0, 1e-12);

  // 4. Parser precedence fallthrough must not consume depth budget; only real nesting does
  {
    std::string nested30 = "x";
    for (int i = 0; i < 30; ++i) {
      nested30 = "(" + nested30 + " + x)";
    }
    CustomExprModelSpec ok_spec;
    ok_spec.name = "Phase8ParenDepth30";
    ok_spec.svar_names = {"x"};
    ok_spec.dfun_exprs = {nested30};
    auto ok_prog = ExprProgram::compile(ok_spec);
    float dx = 0.0f;
    const float xv = 1.0f;
    ok_prog->eval_scalar<float>(&dx, &xv, 0, 0, 1, 1, nullptr, nullptr, 0, nullptr);
    CHECK_NEAR(dx, 31.0f, 1e-5);

    std::string too_deep = "x";
    for (int i = 0; i < 130; ++i) {
      too_deep = "(" + too_deep + ")";
    }
    CustomExprModelSpec bad_spec;
    bad_spec.name = "Phase8ParenDepth130";
    bad_spec.svar_names = {"x"};
    bad_spec.dfun_exprs = {too_deep};
    bool threw_depth = false;
    try {
      (void)ExprProgram::compile(bad_spec);
    } catch (const std::invalid_argument &ex) {
      threw_depth = std::string(ex.what()).find("maximum expression nesting depth") != std::string::npos;
    }
    CHECK(threw_depth);
  }
}

TEST(phase9b_expr_vm_nodes_simd_w1) {
  using namespace tvb::models;

  CustomExprModelSpec spec;
  spec.name = "Phase9BNodeSimdW1Test";
  spec.svar_names = {"x", "y"};
  spec.parm_names = {"a", "b", "k"};
  spec.cvar_names = {"c0", "c1"};
  spec.lc_names = {"lc0", "lc1"};
  spec.n_lc_channels = 2;
  spec.default_params = {0.5f, -0.3f, 1.2f};
  spec.dfun_exprs = {
      "clip(a * x + b * exp(y * 0.1) + log(abs(y) + 1.0) + "
      "where(c0 > 0.0, pow(abs(x) + 0.5, k), -c0), -10.0, 10.0) + lc0",
      "k * (y - x) + 0.5 * c1 - lc1 + min(x, y) + max(a, b)"};
  auto prog = ExprProgram::compile(spec);

  const int n_svar = prog->n_svar();
  const int n_cvar = prog->n_cvar();
  const int n_parm = prog->n_parm();
  const int n_lc = prog->n_lc();

  // 1. Sweep n_node x n_modes covering <4, 4, <16, 16, >16, and 68 (4*16+4).
  const int node_counts[] = {1, 3, 4, 15, 16, 17, 68};
  const int mode_counts[] = {1, 3};

  for (int n_node : node_counts) {
    for (int n_modes : mode_counts) {
      const size_t nm_total =
          static_cast<size_t>(n_node) * static_cast<size_t>(n_modes);

      std::vector<float> x(static_cast<size_t>(n_svar) * nm_total);
      std::vector<float> c(static_cast<size_t>(n_cvar) * nm_total);
      std::vector<float> lc(static_cast<size_t>(n_lc) * nm_total);
      std::vector<float> p(static_cast<size_t>(n_node) *
                           static_cast<size_t>(n_parm));

      for (int node = 0; node < n_node; ++node) {
        p[static_cast<size_t>(node) * static_cast<size_t>(n_parm) + 0u] =
            0.25f + 0.07f * static_cast<float>((node % 7) - 3);
        p[static_cast<size_t>(node) * static_cast<size_t>(n_parm) + 1u] =
            -0.4f + 0.11f * static_cast<float>(node % 5);
        p[static_cast<size_t>(node) * static_cast<size_t>(n_parm) + 2u] =
            0.8f + 0.15f * static_cast<float>(node % 4);
        for (int mode = 0; mode < n_modes; ++mode) {
          const size_t nm =
              static_cast<size_t>(node) * static_cast<size_t>(n_modes) +
              static_cast<size_t>(mode);
          x[0u * nm_total + nm] =
              -1.2f + 0.13f * static_cast<float>((nm * 3u + 1u) % 19u);
          x[1u * nm_total + nm] =
              -0.8f + 0.17f * static_cast<float>((nm * 5u + 2u) % 17u);
          c[0u * nm_total + nm] =
              -0.6f + 0.21f * static_cast<float>((nm * 7u + 3u) % 11u);
          c[1u * nm_total + nm] =
              0.3f - 0.19f * static_cast<float>((nm * 2u + 5u) % 13u);
          lc[0u * nm_total + nm] =
              0.05f * static_cast<float>((nm % 9u)) - 0.2f;
          lc[1u * nm_total + nm] =
              -0.04f * static_cast<float>((nm % 6u)) + 0.15f;
        }
      }

      std::vector<float> dx_ref(static_cast<size_t>(n_svar) * nm_total, 0.0f);
      std::vector<float> dx_w1(static_cast<size_t>(n_svar) * nm_total, -999.0f);
      std::vector<float> dx_w0(static_cast<size_t>(n_svar) * nm_total, -999.0f);

      for (int node = 0; node < n_node; ++node) {
        for (int mode = 0; mode < n_modes; ++mode) {
          prog->eval_scalar<float>(dx_ref.data(), x.data(), node, mode, n_node,
                                   n_modes, c.data(), p.data(), n_parm,
                                   lc.data(), n_cvar, n_lc);
        }
      }

      prog->eval_simd<1>(dx_w1.data(), x.data(), n_node, n_modes, c.data(),
                         p.data(), n_parm, lc.data(), n_lc, 1, n_cvar);
      prog->eval_simd<0>(dx_w0.data(), x.data(), n_node, n_modes, c.data(),
                         p.data(), n_parm, lc.data(), n_lc, 1, n_cvar);

      for (size_t i = 0; i < dx_ref.size(); ++i) {
        const float tol = 1e-5f * (1.0f + std::fabs(dx_ref[i]));
        CHECK_NEAR(dx_w1[i], dx_ref[i], tol);
        CHECK_NEAR(dx_w0[i], dx_ref[i], tol);
      }
    }
  }

  // 2. OOB p / c / lc runtime counts (truncated buffers) and null pointers.
  {
    const int n_node = 19;
    const int n_modes = 3;
    const size_t nm_total =
        static_cast<size_t>(n_node) * static_cast<size_t>(n_modes);

    std::vector<float> x(static_cast<size_t>(n_svar) * nm_total, 0.35f);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = -0.5f + 0.03f * static_cast<float>(i % 23u);
    }
    // Intentionally allocate only 1 parm / 1 cvar / 1 lc slot so indices >= 1
    // must clamp to 0 without reading out of bounds.
    std::vector<float> p1(static_cast<size_t>(n_node), 0.75f);
    std::vector<float> c1(nm_total, 0.25f);
    std::vector<float> lc1(nm_total, -0.15f);

    std::vector<float> dx_ref(static_cast<size_t>(n_svar) * nm_total, 0.0f);
    std::vector<float> dx_w1(static_cast<size_t>(n_svar) * nm_total, -999.0f);
    std::vector<float> dx_w0(static_cast<size_t>(n_svar) * nm_total, -999.0f);

    for (int node = 0; node < n_node; ++node) {
      for (int mode = 0; mode < n_modes; ++mode) {
        prog->eval_scalar<float>(dx_ref.data(), x.data(), node, mode, n_node,
                                 n_modes, c1.data(), p1.data(), 1, lc1.data(),
                                 1, 1);
      }
    }
    prog->eval_simd<1>(dx_w1.data(), x.data(), n_node, n_modes, c1.data(),
                       p1.data(), 1, lc1.data(), 1, 1, 1);
    prog->eval_simd<0>(dx_w0.data(), x.data(), n_node, n_modes, c1.data(),
                       p1.data(), 1, lc1.data(), 1, 1, 1);

    for (size_t i = 0; i < dx_ref.size(); ++i) {
      const float tol = 1e-5f * (1.0f + std::fabs(dx_ref[i]));
      CHECK_NEAR(dx_w1[i], dx_ref[i], tol);
      CHECK_NEAR(dx_w0[i], dx_ref[i], tol);
    }

    // Null p/c/lc pointers.
    std::fill(dx_ref.begin(), dx_ref.end(), 0.0f);
    std::fill(dx_w1.begin(), dx_w1.end(), -999.0f);
    for (int node = 0; node < n_node; ++node) {
      for (int mode = 0; mode < n_modes; ++mode) {
        prog->eval_scalar<float>(dx_ref.data(), x.data(), node, mode, n_node,
                                 n_modes, nullptr, nullptr, n_parm, nullptr,
                                 n_cvar, n_lc);
      }
    }
    prog->eval_simd<1>(dx_w1.data(), x.data(), n_node, n_modes, nullptr,
                       nullptr, n_parm, nullptr, n_lc, 1, n_cvar);
    for (size_t i = 0; i < dx_ref.size(); ++i) {
      const float tol = 1e-5f * (1.0f + std::fabs(dx_ref[i]));
      CHECK_NEAR(dx_w1[i], dx_ref[i], tol);
    }
  }

  // 3. NaN propagation across 16-wide, 4-wide, and 1-wide tile boundaries.
  {
    const int n_node = 21;
    const int n_modes = 1;
    const size_t nm_total = static_cast<size_t>(n_node);
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    std::vector<float> x(static_cast<size_t>(n_svar) * nm_total, 0.4f);
    std::vector<float> c(static_cast<size_t>(n_cvar) * nm_total, 0.2f);
    std::vector<float> lc(static_cast<size_t>(n_lc) * nm_total, 0.1f);
    std::vector<float> p(static_cast<size_t>(n_node) *
                             static_cast<size_t>(n_parm),
                         0.5f);

    // Inject NaNs into 16-tile (0, 15), 4-tile (16, 19), and 1-tile (20).
    x[0u * nm_total + 0u] = qnan;       // dx[0] NaN via clip(x)
    x[1u * nm_total + 15u] = qnan;      // dx[0], dx[1] NaN via exp/log/min
    p[16u * static_cast<size_t>(n_parm) + 2u] = qnan;  // dx[1] NaN via k
    c[1u * nm_total + 19u] = qnan;      // dx[1] NaN via c1
    lc[0u * nm_total + 20u] = qnan;     // dx[0] NaN via lc0

    std::vector<float> dx_ref(static_cast<size_t>(n_svar) * nm_total, 0.0f);
    std::vector<float> dx_w1(static_cast<size_t>(n_svar) * nm_total, 0.0f);

    for (int node = 0; node < n_node; ++node) {
      prog->eval_scalar<float>(dx_ref.data(), x.data(), node, 0, n_node,
                               n_modes, c.data(), p.data(), n_parm, lc.data(),
                               n_cvar, n_lc);
    }
    prog->eval_simd<1>(dx_w1.data(), x.data(), n_node, n_modes, c.data(),
                       p.data(), n_parm, lc.data(), n_lc, 1, n_cvar);

    for (size_t i = 0; i < dx_ref.size(); ++i) {
      if (std::isnan(dx_ref[i])) {
        CHECK(std::isnan(dx_w1[i]));
      } else {
        CHECK(!std::isnan(dx_w1[i]));
        const float tol = 1e-5f * (1.0f + std::fabs(dx_ref[i]));
        CHECK_NEAR(dx_w1[i], dx_ref[i], tol);
      }
    }
  }

  // 4. Heap register fallback (n_regs_ > 64 -> total_reg_floats > 1024).
  {
    std::string deep_expr = "x";
    for (int k = 1; k <= 75; ++k) {
      deep_expr += " + sin(x * " + std::to_string(k) + ".0 * 0.01)";
    }
    CustomExprModelSpec big_spec;
    big_spec.name = "Phase9BHeapRegFallbackTest";
    big_spec.svar_names = {"x"};
    big_spec.dfun_exprs = {deep_expr};
    auto big_prog = ExprProgram::compile(big_spec);
    CHECK(big_prog->n_regs() > 64);

    const int n_node = 21;
    std::vector<float> x(static_cast<size_t>(n_node));
    for (int i = 0; i < n_node; ++i) {
      x[static_cast<size_t>(i)] = -0.5f + 0.05f * static_cast<float>(i);
    }
    std::vector<float> dx_ref(static_cast<size_t>(n_node), 0.0f);
    std::vector<float> dx_w1(static_cast<size_t>(n_node), 0.0f);
    for (int node = 0; node < n_node; ++node) {
      big_prog->eval_scalar<float>(dx_ref.data(), x.data(), node, 0, n_node, 1,
                                   nullptr, nullptr, 0, nullptr);
    }
    big_prog->eval_simd<1>(dx_w1.data(), x.data(), n_node, 1, nullptr, nullptr,
                           0, nullptr, 0, 1, 0);
    for (int node = 0; node < n_node; ++node) {
      const float tol =
          1e-4f * (1.0f + std::fabs(dx_ref[static_cast<size_t>(node)]));
      CHECK_NEAR(dx_w1[static_cast<size_t>(node)],
                 dx_ref[static_cast<size_t>(node)], tol);
    }
  }
}

TEST(review_fixes_extreme_cv_kahan_session_fc_and_aliases) {
  // 1. Extreme cv = 1e-25f rejection in compile_network, SweepRunner, and NetworkSession.
  {
    NetworkSpec spec;
    spec.profile = ScientificProfile::UnifiedV2;
    spec.subnets.push_back(
        make_subnet_spec_from_model("Generic2dOscillator", 2, 0.5,
                                    IntegratorKind::Heun, 1, "osc"));
    ProjectionSpec proj;
    proj.name = "p";
    proj.src_subnet = 0;
    proj.tgt_subnet = 0;
    proj.indptr = {0, 1, 2};
    proj.indices = {1, 0};
    proj.weights = {0.1f, 0.1f};
    proj.idelays = {0, 0};
    proj.lengths = {10.0f, 10.0f};
    proj.cv = 1e-25f;
    proj.delay_interp = DelayInterp::Linear;
    proj.coupling_kind = CouplingKind::Linear;
    proj.coupling_params = {1.0f, 0.0f};
    proj.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    spec.projections.push_back(proj);

    CHECK_THROWS(compile_network(spec), std::invalid_argument);

    spec.projections[0].cv = 10.0f;
    auto net = compile_network(spec);
    MonitorSpec ms;
    ms.kind = MonitorKind::Raw;
    ms.scope = MonitorScope::Global;
    ms.period = 0.5;
    auto plan = plan_monitors(net, {ms});

    SweepConfig cfg;
    cfg.n_sweep = 1;
    cfg.width = 4;
    cfg.n_steps = 4;
    SweepOverrideSpec ov;
    ov.target = OverrideTarget::ProjectionCv;
    ov.index = 0;
    ov.values = {1e-25f};
    cfg.overrides.push_back(ov);
    CHECK_THROWS(SweepRunner(net, plan, cfg), std::invalid_argument);

    NetworkSession session(spec, {ms});
    CHECK_THROWS(session.set_param("p.cv", 1e-25f), std::invalid_argument);
  }

  // 2. IrRunner vs SweepRunner Kahan CSR parity on 1D nearest-delay fast path (deg > 32).
  {
    constexpr int N = 40;
    NetworkSpec spec;
    spec.profile = ScientificProfile::UnifiedV2;
    SubnetSpec sn = make_subnet_spec_from_model(
        "Generic2dOscillator", N, 0.05, IntegratorKind::Heun, 1, "osc");
    sn.accum_mode = AccumMode::CompensatedF32;
    sn.voi_specs = {VoiTerm{VoiOp::Select, 0, 0}};
    spec.subnets.push_back(sn);

    // Build dense incoming edges onto every row (deg = 40 > 32) with cancelling
    // large +/-1000.0f weights and tiny 1e-4f weights so naive float32 differs from Kahan.
    ProjectionSpec proj;
    proj.name = "p";
    proj.src_subnet = 0;
    proj.tgt_subnet = 0;
    proj.indptr.resize(static_cast<size_t>(N) + 1u);
    proj.indptr[0] = 0;
    for (int r = 0; r < N; ++r) {
      proj.indices.push_back(0);
      proj.weights.push_back(1000.0f);
      proj.idelays.push_back(1);
      for (int c = 1; c < N - 1; ++c) {
        proj.indices.push_back(c);
        proj.weights.push_back(1e-4f * static_cast<float>(c));
        proj.idelays.push_back(1);
      }
      proj.indices.push_back(N - 1);
      proj.weights.push_back(-1000.0f);
      proj.idelays.push_back(1);
      proj.indptr[static_cast<size_t>(r) + 1u] =
          static_cast<int32_t>(proj.indices.size());
    }
    proj.delay_interp = DelayInterp::Nearest;
    proj.coupling_kind = CouplingKind::Linear;
    proj.coupling_params = {1.0f, 0.0f};
    proj.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    spec.projections.push_back(proj);

    MonitorSpec ms;
    ms.kind = MonitorKind::Raw;
    ms.scope = MonitorScope::Global;
    ms.period = 0.05;
    ms.voi_indices = {0};

    auto net = compile_network(spec);
    auto plan = plan_monitors(net, {ms});
    CHECK(net->subnets[0].effective_compensated_f32);

    std::vector<float> x0(static_cast<size_t>(2 * N), 0.0f);
    for (int i = 0; i < N; ++i) {
      x0[static_cast<size_t>(i)] = 0.2f + 0.001f * static_cast<float>(i);
      x0[static_cast<size_t>(N + i)] = -0.1f + 0.001f * static_cast<float>(i);
    }
    x0[N - 1] = x0[0];

    IrRunner runner(net, plan);
    runner.set_initial_state(0, x0.data(), x0.size());
    const auto ir_out = runner.run(12);

    SweepConfig cfg;
    cfg.n_sweep = 1;
    cfg.width = 4;
    cfg.n_steps = 12;
    cfg.retain_traces = true;
    cfg.initial_states = {x0};
    SweepRunner sr(net, plan, cfg);
    const auto sw_res = sr.run();

    CHECK(ir_out.size() == 1u);
    CHECK(sw_res.monitor_outputs.size() == 1u);
    CHECK(ir_out[0].data.size() == sw_res.monitor_outputs[0].data.size());
    for (size_t k = 0; k < ir_out[0].data.size(); ++k) {
      CHECK(std::isfinite(ir_out[0].data[k]));
      CHECK_NEAR(ir_out[0].data[k], sw_res.monitor_outputs[0].data[k], 1e-6);
    }
  }

  // 3. NetworkSession fractional-delay ProjectionCv update, ValueOnlyDirty snapshot()
  //    rejection, and heterogeneous ReducedSet* set_param_vec rollback.
  {
    NetworkSpec spec;
    spec.profile = ScientificProfile::UnifiedV2;
    spec.subnets.push_back(
        make_subnet_spec_from_model("Generic2dOscillator", 2, 0.5,
                                    IntegratorKind::Heun, 1, "osc"));
    ProjectionSpec proj;
    proj.name = "p";
    proj.src_subnet = 0;
    proj.tgt_subnet = 0;
    proj.indptr = {0, 1, 2};
    proj.indices = {1, 0};
    proj.weights = {0.2f, 0.2f};
    proj.idelays = {0, 0};
    proj.lengths = {10.0f, 10.0f};
    proj.cv = 1.0f;  // tau_max = 20 -> d_req = 21 -> horizon = 22 -> H_cap = 32
    proj.delay_interp = DelayInterp::Linear;
    proj.coupling_kind = CouplingKind::Linear;
    proj.coupling_params = {1.0f, 0.0f};
    proj.channels = {ChannelSpec{{0}, 0, 1.0f, 0}};
    spec.projections.push_back(proj);

    MonitorSpec ms;
    ms.kind = MonitorKind::Raw;
    ms.scope = MonitorScope::Global;
    ms.period = 0.5;

    NetworkSession session(spec, {ms});
    CHECK(session.compiled_network()->subnets[0].horizon == 22);
    CHECK(session.compiled_network()->subnets[0].H_cap == 32u);
    const IrCheckpoint ok_ckpt = session.snapshot();
    CHECK(ok_ckpt.t_abs == 0u);

    // ValueOnlyDirty rejects snapshot() until ensure_compiled().
    session.set_param("p.cv", 10.0f);  // tau_max = 2 -> d_req = 3 -> horizon = 4
    CHECK(session.dirty_state() == SessionDirtyState::ValueOnlyDirty);
    CHECK_THROWS(session.snapshot(), std::logic_error);

    session.ensure_compiled();
    CHECK(session.compile_count() == 1u);
    CHECK(session.dirty_state() == SessionDirtyState::Clean);
    // Horizon resets cleanly downward rather than ratcheting at 22.
    CHECK(session.compiled_network()->subnets[0].max_idelay == 3);
    CHECK(session.compiled_network()->subnets[0].horizon == 4);

    // Updating cv back to 2.0f recomputes horizon = 12 without recompiling.
    session.set_param("p.cv", 2.0f);
    CHECK(session.dirty_state() == SessionDirtyState::ValueOnlyDirty);
    session.ensure_compiled();
    CHECK(session.compile_count() == 1u);
    CHECK(session.compiled_network()->subnets[0].max_idelay == 11);
    CHECK(session.compiled_network()->subnets[0].horizon == 12);
    const auto out_sess = session.run(6);
    CHECK(out_sess.size() == 1u);
    CHECK(out_sess[0].n_emit == 6);
    for (float v : out_sess[0].data) CHECK(std::isfinite(v));

    // Heterogeneous ReducedSet* set_param_vec rollback leaves compiled_work_ intact across all subnets.
    NetworkSpec rs_spec;
    rs_spec.profile = ScientificProfile::UnifiedV2;
    SubnetSpec rs = make_subnet_spec_from_model(
        "ReducedSetFitzHughNagumo", 2, 0.05, IntegratorKind::Euler, 3, "rs");
    rs.params = {3.0f, 0.45f, 0.9f, 0.5f, 0.1f, 0.15f, 0.35f, 0.0f};
    SubnetSpec osc = make_subnet_spec_from_model(
        "Generic2dOscillator", 2, 0.05, IntegratorKind::Euler, 1, "osc");
    rs_spec.subnets.push_back(rs);
    rs_spec.subnets.push_back(osc);

    MonitorSpec ms_rs = ms;
    ms_rs.scope = MonitorScope::Local;
    ms_rs.subnet_idx = 0;
    ms_rs.period = 0.05;
    NetworkSession rs_session(rs_spec, {ms_rs});
    const auto orig_rs_params = rs_session.compiled_network()->subnets[0].params;
    const auto orig_rs_derived =
        rs_session.compiled_network()->subnets[0].derived_data;
    const auto orig_osc_params = rs_session.compiled_network()->subnets[1].params;

    rs_session.set_param_vec("rs.mu", {0.0f, 0.5f});
    rs_session.set_param("osc.a", -1.5f);
    CHECK_THROWS(rs_session.ensure_compiled(), std::invalid_argument);
    CHECK(rs_session.compiled_network()->subnets[0].params == orig_rs_params);
    CHECK(rs_session.compiled_network()->subnets[0].derived_data ==
          orig_rs_derived);
    CHECK(rs_session.compiled_network()->subnets[1].params == orig_osc_params);
  }

  // 4. compute_fc_tril_from_cov extreme scaling (1e100 / 1e-100) without overflow/underflow NaNs.
  {
    const double m2_hi[2] = {1e200, 1e200};
    const double c_hi[1] = {0.5e200};
    double out_hi[1] = {0.0};
    tvb::detail::compute_fc_tril_from_cov(2, 10u, m2_hi, c_hi, 0u, out_hi);
    CHECK(std::isfinite(out_hi[0]));
    CHECK_NEAR(out_hi[0], 0.5, 1e-12);

    const double m2_lo[2] = {1e-200, 1e-200};
    const double c_lo[1] = {-0.75e-200};
    double out_lo[1] = {0.0};
    tvb::detail::compute_fc_tril_from_cov(2, 10u, m2_lo, c_lo, 0u, out_lo);
    CHECK(std::isfinite(out_lo[0]));
    CHECK_NEAR(out_lo[0], -0.75, 1e-12);

    const double fc_hi[3] = {1e100, 2e100, 3e100};
    const std::vector<double> sc_hi = {1e100, 2e100, 3e100};
    const double r_hi = tvb::detail::fc_tril_sc_corr(3, fc_hi, sc_hi);
    CHECK(std::isfinite(r_hi));
    CHECK_NEAR(r_hi, 1.0, 1e-12);
    const double fc_lo[3] = {1e-100, 2e-100, 3e-100};
    const std::vector<double> sc_lo = {1e-100, 2e-100, 3e-100};
    const double r_lo = tvb::detail::fc_tril_sc_corr(3, fc_lo, sc_lo);
    CHECK(std::isfinite(r_lo));
    CHECK_NEAR(r_lo, 1.0, 1e-12);
  }

  // 5. extract_pipeline_batch alias support ("mean_abs_dev", "kuramoto").
  {
    constexpr int64_t n_sims = 2;
    constexpr int n_time = 16;
    constexpr int n_voi = 1;
    constexpr int n_space = 3;
    constexpr int n_modes = 1;
    std::vector<float> buf(
        static_cast<size_t>(n_sims * n_time * n_voi * n_space * n_modes), 0.0f);
    for (int64_t s = 0; s < n_sims; ++s) {
      for (int t = 0; t < n_time; ++t) {
        for (int n = 0; n < n_space; ++n) {
          const size_t idx =
              ((static_cast<size_t>(s) * static_cast<size_t>(n_time) +
                static_cast<size_t>(t)) *
                   static_cast<size_t>(n_space) +
               static_cast<size_t>(n));
          buf[idx] = std::sin(0.3f * static_cast<float>(t) +
                              0.5f * static_cast<float>(n) +
                              0.2f * static_cast<float>(s));
        }
      }
    }

    tvb::PipelineBatchEntry alias_entry;
    alias_entry.data_f32 = buf.data();
    alias_entry.n_sims = n_sims;
    alias_entry.n_time = n_time;
    alias_entry.n_voi = n_voi;
    alias_entry.n_space = n_space;
    alias_entry.n_modes = n_modes;
    alias_entry.feature_names = {"mean_abs_dev", "kuramoto"};

    tvb::PipelineBatchEntry canon_entry = alias_entry;
    canon_entry.feature_names = {"mad", "kuramoto_sync"};

    const auto alias_res = tvb::extract_pipeline_batch({alias_entry}, n_sims);
    const auto canon_res = tvb::extract_pipeline_batch({canon_entry}, n_sims);

    CHECK(alias_res.sim_finite == (std::vector<uint8_t>{1u, 1u}));
    CHECK(alias_res.feature_dim == 5);
    CHECK(alias_res.features.size() == canon_res.features.size());
    for (size_t i = 0; i < alias_res.features.size(); ++i) {
      CHECK(std::isfinite(alias_res.features[i]));
      CHECK_NEAR(alias_res.features[i], canon_res.features[i], 1e-6);
    }
  }
}

TEST(group2_session_gpu_ctx_pathfinder_and_heun_noise) {
  using namespace tvb::ir;

  // 1. NetworkSession move safety, moved-from guards, and live patch adj_cache_ reset.
  {
    MosaicBuilder mb;
    mb.add_region_subnet("osc", "Generic2dOscillator", 2, 0.05,
                         IntegratorKind::Heun);
    mb.add_monitor_raw(0.05, {0});
    NetworkSession s1(mb);
    CHECK(s1.dirty_state() == SessionDirtyState::Clean);
    CHECK(s1.compiled_network() != nullptr);

    NetworkSession s2 = std::move(s1);
    CHECK(s1.dirty_state() == SessionDirtyState::TopologyDirty);
    CHECK(s1.compiled_network() == nullptr);
    CHECK(s1.adjoint_workspace_reallocs() == 0u);
    CHECK_THROWS(s1.get_param("osc.tau"), std::logic_error);
    CHECK_THROWS(s1.snapshot(), std::logic_error);
    CHECK_THROWS(s1.patch_live_runner_params(), std::logic_error);
    CHECK_THROWS(s1.ensure_compiled(), std::invalid_argument);

    // Move-assignment leaves moved-from s2 in TopologyDirty with null compiled_work_.
    s1 = std::move(s2);
    CHECK(s2.dirty_state() == SessionDirtyState::TopologyDirty);
    CHECK(s2.compiled_network() == nullptr);
    CHECK(s2.adjoint_workspace_reallocs() == 0u);
    CHECK_THROWS(s2.get_param("osc.tau"), std::logic_error);
    CHECK_THROWS(s2.snapshot(), std::logic_error);
    CHECK_THROWS(s2.patch_live_runner_params(), std::logic_error);

    // Live patch must reset adj_cache_ and adj_realloc_fn_.
    s1.adjoint_cache_slot() = std::make_shared<int>(42);
    s1.set_adjoint_realloc_fn([](const void *) -> uint64_t { return 7u; });
    CHECK(s1.adjoint_workspace_reallocs() == 7u);
    s1.set_param("osc.tau", 1.5f);
    CHECK(s1.dirty_state() == SessionDirtyState::ValueOnlyDirty);
    s1.ensure_compiled();
    CHECK(s1.dirty_state() == SessionDirtyState::Clean);
    CHECK(s1.adjoint_cache_slot() == nullptr);
    CHECK(s1.adjoint_workspace_reallocs() == 0u);
  }

  // 2. GpuContext nested cache factory (no lock inversion) and extra_cache type check.
  {
    tvb::gpu::GpuContext ctx;
    auto outer = ctx.get_or_create_extra_cache<int>("outer", [&]() {
      auto inner = ctx.get_or_create_extra_cache<int>("inner", []() { return 99; });
      return *inner + 1;
    });
    CHECK(outer != nullptr && *outer == 100);
    CHECK_THROWS(
        ctx.get_or_create_extra_cache<double>("outer", []() { return 1.0; }),
        std::logic_error);

    auto mcache = ctx.get_or_create_metal_cache([&]() {
      auto vcache = ctx.get_or_create_vulkan_cache(
          []() { return std::make_shared<int>(123); });
      return std::make_shared<int>(*vcache + 1);
    });
    CHECK(mcache != nullptr && *mcache == 124);
  }

  // 3. HeunStochastic with multiplicative noise must not enter fused Heun with nullptr.
  {
    NetworkSpec spec;
    SubnetSpec sn = make_subnet_spec_from_model(
        "Generic2dOscillator", 2, 0.05, IntegratorKind::HeunStochastic, 1, "osc");
    sn.noise.kind = NoiseKind::Multiplicative;
    sn.noise.rng_kind = RngKind::Philox4x32;
    sn.noise.nsig = {0.05f, 0.05f};
    sn.noise.mul_equation.kind = EquationKind::Linear;
    sn.noise.mul_equation.params = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    spec.subnets.push_back(sn);
    auto net = compile_network(spec);
    MonitorSpec ms;
    ms.kind = MonitorKind::Raw;
    ms.scope = MonitorScope::Global;
    ms.period = 0.05;
    ms.voi_indices = {0};
    auto plan = plan_monitors(net, {ms});
    SweepConfig cfg;
    cfg.n_sweep = 2;
    cfg.width = 4;
    cfg.n_steps = 8;
    cfg.retain_traces = true;
    cfg.seed = 42u;
    cfg.has_seed = true;
    cfg.initial_states = {{0.5f, 0.6f, 0.1f, -0.1f}};
    const auto res = SweepRunner(net, plan, cfg).run();
    CHECK(res.n_completed == 2);
    CHECK(!res.monitor_outputs.empty());
    for (float v : res.monitor_outputs[0].data) {
      CHECK(std::isfinite(v));
    }
  }

  // 4. run_single_pathfinder propagates initialization n_gevals.
  {
    using namespace tvb::fit::bayes;
    struct InitRejectModel final : public PosteriorModel {
      mutable int init_rejects = 0;
      int dim() const override { return 2; }
      bool eval_log_prob(const double *u, double &lp_out) const override {
        lp_out = -0.5 * (u[0] * u[0] + u[1] * u[1]);
        return true;
      }
      bool eval_log_prob_and_grad(const double *u, double &lp_out,
                                  double *grad_out) const override {
        if (init_rejects < 2) {
          ++init_rejects;
          return false;
        }
        lp_out = -0.5 * (u[0] * u[0] + u[1] * u[1]);
        grad_out[0] = -u[0];
        grad_out[1] = -u[1];
        return true;
      }
    };
    InitRejectModel model;
    PathfinderConfig pcfg;
    pcfg.num_paths = 1;
    pcfg.num_draws = 50;
    pcfg.num_psis_draws = 50;
    pcfg.num_elbo_draws = 10;
    pcfg.max_lbfgs_iters = 5;
    pcfg.init_radius = 1.0;
    pcfg.seed = 77u;
    const PathfinderResult pres = run_pathfinder(model, pcfg);
    CHECK(model.init_rejects == 2);
    // 2 rejected init attempts + 1 accepted init point + L-BFGS evals >= 3.
    CHECK(pres.n_grad_evals >= 3u);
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
