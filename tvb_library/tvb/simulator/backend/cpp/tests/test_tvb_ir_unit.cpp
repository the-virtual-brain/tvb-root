// Standalone pure-C++17 unit tests for TVB C++ v2 IR headers.
// Zero Python / nanobind / external test-framework dependencies.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/tvb_compiled_network.hpp"
#include "../src/tvb_enums.hpp"
#include "../src/tvb_ir_specs.hpp"
#include "../src/tvb_model_registry.hpp"
#include "../src/tvb_monitor_plan.hpp"
#include "../src/tvb_batch_runner.hpp"
#include "../src/tvb_runner.hpp"
#include "../src/tvb_sweep.hpp"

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

// ---------------------------------------------------------------------------
// CorticoThalamicMHSA, contiguous CSR fast path, & IrBatchRunner tests
// ---------------------------------------------------------------------------

inline std::vector<float> make_ct_mhsa_derived(int n_nodes, int H, int d_k,
                                               int d_v, int D, bool per_region,
                                               float seed_scale = 0.05f) {
  const int N_w = per_region ? n_nodes : 1;
  const size_t n_q = static_cast<size_t>(N_w) * H * D * d_k;
  const size_t n_v = static_cast<size_t>(N_w) * H * D * d_v;
  const size_t n_y = static_cast<size_t>(N_w) * H * d_v * D;
  const size_t n_A = static_cast<size_t>(H) * d_k * d_k;
  const size_t total = 1u + 2u * n_q + n_v + n_y + n_A + 4u * D;
  std::vector<float> d(total, 0.0f);
  d[0] = per_region ? 1.0f : 0.0f;
  for (size_t idx = 1; idx < 1u + 2u * n_q + n_v + n_y; ++idx) {
    const int signed_k = static_cast<int>(idx % 17u) - 8;
    d[idx] = seed_scale * static_cast<float>(signed_k);
  }
  const size_t A_off = 1u + 2u * n_q + n_v + n_y;
  for (int h = 0; h < H; ++h) {
    for (int k = 0; k < d_k; ++k) {
      d[A_off + (static_cast<size_t>(h) * d_k + k) * d_k + k] = 1.0f;
    }
  }
  const size_t lg_off = A_off + n_A;
  const size_t lb_off = lg_off + D;
  const size_t weeg_off = lb_off + D;
  const size_t wbw_off = weeg_off + D;
  for (int i = 0; i < D; ++i) {
    d[lg_off + i] = 1.0f;
    d[lb_off + i] = 0.0f;
    d[weeg_off + i] = (i % 2 == 0 ? 0.25f : -0.15f);
    d[wbw_off + i] = (i % 3 == 0 ? 0.1f : 0.0f);
  }
  return d;
}

inline NetworkSpec make_ct_mhsa_spec(int n_nodes, int H, int d_k, int d_v, int D,
                                     bool per_region, bool identity_channels,
                                     double dt = 5.0,
                                     IntegratorKind integ = IntegratorKind::Identity) {
  NetworkSpec ns;
  SubnetSpec sn;
  sn.name = "ctx";
  sn.model_name = "CorticoThalamicMHSA";
  sn.n_nodes = n_nodes;
  sn.n_modes = 1;
  sn.dt = dt;
  sn.integrator = integ;
  sn.params = {static_cast<float>(H),
               static_cast<float>(d_k),
               static_cast<float>(d_v),
               static_cast<float>(D),
               0.4f,  // lam
               0.05f, // leak
               0.0f,  // tau
               0.0f,  // tau_y
               0.0f,  // act_kind = relu
               1.0f,  // delta_rule
               1.0f,  // norm_kq
               1.0f,  // use_block_residual
               0.0f,  // use_ln
               3.0f,  // input_sat
               0.5f,  // bw_alpha
               0.2f}; // bw_beta
  sn.derived_data = make_ct_mhsa_derived(n_nodes, H, d_k, d_v, D, per_region);
  ns.subnets.push_back(std::move(sn));

  ProjectionSpec pr;
  pr.src_subnet = 0;
  pr.tgt_subnet = 0;
  pr.coupling_kind = CouplingKind::Linear;
  pr.coupling_params = {1.0f, 0.0f};
  pr.scale = 1.0f;
  for (int i = 0; i < n_nodes; ++i) {
    pr.indptr.push_back(static_cast<int32_t>(pr.indices.size()));
    for (int j = 0; j < n_nodes; ++j) {
      if (i != j) {
        pr.indices.push_back(j);
        pr.weights.push_back(0.08f * static_cast<float>((i + j) % 3 + 1));
        pr.idelays.push_back((i + j) % 2);
      }
    }
  }
  pr.indptr.push_back(static_cast<int32_t>(pr.indices.size()));
  for (int k = 0; k < D; ++k) {
    const int c = identity_channels ? k : (D - 1 - k);
    pr.channels.push_back(ChannelSpec{{c}, c, 1.0f, c});
  }
  ns.projections.push_back(std::move(pr));
  return ns;
}

TEST(ct_mhsa_registry_and_dynamic_compile) {
  const ModelInfo *mi =
      ModelRegistry::instance().find_by_name("CorticoThalamicMHSA");
  CHECK(mi != nullptr);
  CHECK(mi->id == 13);
  CHECK(mi->n_parm == 16);

  // Shared derived layout.
  auto net_s = compile_network(make_ct_mhsa_spec(3, 2, 4, 3, 6, false, true));
  CHECK(net_s->subnets[0].n_cvar == 6);
  CHECK(net_s->subnets[0].n_svar == 6 + 2 * 3 * 4 + 2 + 2);
  CHECK(net_s->projections[0].is_contiguous_identity_channels);

  // Per-region derived layout & non-identity channel ordering.
  auto net_p = compile_network(make_ct_mhsa_spec(3, 2, 4, 3, 6, true, false));
  CHECK(net_p->subnets[0].derived_size ==
        static_cast<int>(net_p->subnets[0].derived_data.size()));
  CHECK(!net_p->projections[0].is_contiguous_identity_channels);

  // Sweep classification marks structural dims as Structural.
  CHECK(classify_sweep_param("CorticoThalamicMHSA", "n_heads") ==
        SweepParamClass::Structural);
  CHECK(classify_sweep_param("CorticoThalamicMHSA", "d_model") ==
        SweepParamClass::Structural);
  CHECK(classify_sweep_param("CorticoThalamicMHSA", "lam") ==
        SweepParamClass::LanePatchable);

  // Validation failures.
  {
    auto bad = make_ct_mhsa_spec(2, 2, 4, 3, 6, false, true);
    bad.subnets[0].derived_data.pop_back();
    CHECK_THROWS(compile_network(bad), std::invalid_argument);
  }
  {
    auto bad = make_ct_mhsa_spec(2, 2, 4, 3, 6, false, true);
    auto p1 = bad.subnets[0].params;
    bad.subnets[0].params.insert(bad.subnets[0].params.end(), p1.begin(),
                                 p1.end());
    bad.subnets[0].params[16 + 0] = 3.0f;  // non-uniform H across nodes
    CHECK_THROWS(compile_network(bad), std::invalid_argument);
  }
  {
    auto bad = make_ct_mhsa_spec(2, 2, 4, 3, 6, false, true);
    bad.subnets[0].n_modes = 2;
    CHECK_THROWS(compile_network(bad), std::invalid_argument);
  }
}

TEST(ct_mhsa_multi_isa_and_options_parity) {
  const int N = 2, H = 2, d_k = 4, d_v = 3, D = 6;
  const int n_svar = D + H * d_v * d_k + H + 2;
  auto derived = make_ct_mhsa_derived(N, H, d_k, d_v, D, true);

  for (int act_kind : {0, 1, 2, 3}) {
    for (int use_ln : {0, 1}) {
      for (int delta : {0, 1}) {
        std::vector<float> p1 = {
            static_cast<float>(H),   static_cast<float>(d_k),
            static_cast<float>(d_v), static_cast<float>(D),
            0.35f,                   0.05f,
            (use_ln ? 2.0f : 0.0f),  (use_ln ? 4.0f : 0.0f),
            static_cast<float>(act_kind),
            static_cast<float>(delta),
            1.0f,
            1.0f,
            static_cast<float>(use_ln),
            (delta ? 3.0f : 0.0f),
            0.7f,
            0.3f};
        std::vector<float> p_all;
        for (int n = 0; n < N; ++n) p_all.insert(p_all.end(), p1.begin(), p1.end());

        std::vector<float> x1(static_cast<size_t>(n_svar) * N);
        std::vector<float> c1(static_cast<size_t>(D) * N);
        for (size_t i = 0; i < x1.size(); ++i) {
          x1[i] = 0.03f * static_cast<float>(static_cast<int>(i % 13u) - 6);
        }
        for (size_t i = 0; i < c1.size(); ++i) {
          c1[i] = 0.1f * static_cast<float>(static_cast<int>(i % 9u) - 4);
        }

        std::vector<float> dx_ref(x1.size(), 0.0f);
        CHECK(tvb::eval_dfun_with_isa<1>(
                  tvb::IsaKind::Sse42, 13, N, 1, 16, n_svar, D, x1.data(),
                  c1.data(), p_all.data(), derived.data(), nullptr, 0,
                  dx_ref.data()) == 1);

        auto check_width = [&](int W, tvb::IsaKind isa) {
          std::vector<float> xw(x1.size() * W);
          std::vector<float> cw(c1.size() * W);
          std::vector<float> pw(p_all.size() * W);
          std::vector<float> dxw(x1.size() * W, 0.0f);
          for (size_t k = 0; k < x1.size(); ++k)
            for (int l = 0; l < W; ++l) xw[k * W + l] = x1[k];
          for (size_t k = 0; k < c1.size(); ++k)
            for (int l = 0; l < W; ++l) cw[k * W + l] = c1[k];
          for (size_t k = 0; k < p_all.size(); ++k)
            for (int l = 0; l < W; ++l) pw[k * W + l] = p_all[k];

          int handled = 0;
          if (W == 1)
            handled = tvb::eval_dfun_with_isa<1>(
                isa, 13, N, 1, 16, n_svar, D, xw.data(), cw.data(), pw.data(),
                derived.data(), nullptr, 0, dxw.data());
          else if (W == 4)
            handled = tvb::eval_dfun_with_isa<4>(
                isa, 13, N, 1, 16, n_svar, D, xw.data(), cw.data(), pw.data(),
                derived.data(), nullptr, 0, dxw.data());
          else if (W == 8)
            handled = tvb::eval_dfun_with_isa<8>(
                isa, 13, N, 1, 16, n_svar, D, xw.data(), cw.data(), pw.data(),
                derived.data(), nullptr, 0, dxw.data());
          else if (W == 16)
            handled = tvb::eval_dfun_with_isa<16>(
                isa, 13, N, 1, 16, n_svar, D, xw.data(), cw.data(), pw.data(),
                derived.data(), nullptr, 0, dxw.data());
          CHECK(handled == 1);
          for (size_t k = 0; k < dx_ref.size(); ++k) {
            for (int l = 0; l < W; ++l) {
              CHECK_NEAR(dxw[k * W + l], dx_ref[k], 1e-6);
            }
          }
        };

        for (tvb::IsaKind isa : {tvb::IsaKind::Sse42, tvb::IsaKind::Avx2}) {
          if (isa == tvb::IsaKind::Avx2 &&
              tvb::detect_isa() != tvb::IsaKind::Avx2) {
            continue;
          }
          check_width(1, isa);
          check_width(4, isa);
          check_width(8, isa);
          check_width(16, isa);
        }
      }
    }
  }
}

TEST(ct_mhsa_contiguous_csr_fast_path_parity) {
  auto net_fast = compile_network(make_ct_mhsa_spec(4, 2, 4, 4, 8, false, true));
  auto net_gen = compile_network(make_ct_mhsa_spec(4, 2, 4, 4, 8, false, false));
  CHECK(net_fast->projections[0].is_contiguous_identity_channels);
  CHECK(!net_gen->projections[0].is_contiguous_identity_channels);

  const int n_svar = net_fast->subnets[0].n_svar;
  const int n_nodes = net_fast->subnets[0].n_nodes;
  const int D = net_fast->subnets[0].n_cvar;
  std::vector<float> x0(static_cast<size_t>(n_svar) * n_nodes, 0.0f);
  std::vector<float> drv(static_cast<size_t>(D) * n_nodes, 0.0f);
  for (int i = 0; i < D * n_nodes; ++i) {
    x0[static_cast<size_t>(i)] = 0.05f * static_cast<float>((i % 7) - 3);
    drv[static_cast<size_t>(i)] = 0.2f * static_cast<float>((i % 5) - 2);
  }

  IrRunner r_fast(net_fast);
  IrRunner r_gen(net_gen);
  r_fast.set_initial_state(0, x0.data(), x0.size());
  r_gen.set_initial_state(0, x0.data(), x0.size());
  r_fast.set_coupling_drive(0, drv.data(), drv.size());
  r_gen.set_coupling_drive(0, drv.data(), drv.size());
  r_fast.advance(12);
  r_gen.advance(12);

  const auto &sf = r_fast.state(0);
  const auto &sg = r_gen.state(0);
  CHECK(sf.size() == sg.size());
  for (size_t k = 0; k < sf.size(); ++k) {
    CHECK(float_bit_equal(sf[k], sg[k]));
  }
}

TEST(ir_runner_closed_loop_mutators) {
  auto net = compile_network(make_ct_mhsa_spec(3, 2, 4, 4, 6, true, true));
  const int n_svar = net->subnets[0].n_svar;
  const int n_nodes = net->subnets[0].n_nodes;
  const int D = net->subnets[0].n_cvar;

  IrRunner runner(net);
  std::vector<float> drv(static_cast<size_t>(D) * n_nodes, 0.35f);
  runner.set_coupling_drive(0, drv.data(), drv.size());
  runner.advance(3);

  std::vector<float> slice_y(static_cast<size_t>(D) * n_nodes, 0.0f);
  runner.copy_svar_slice(0, 0, D, slice_y.data(), slice_y.size());
  const auto &full_x = runner.state(0);
  double norm_y = 0.0;
  for (size_t k = 0; k < slice_y.size(); ++k) {
    CHECK(float_bit_equal(slice_y[k], full_x[k]));
    norm_y += std::abs(slice_y[k]);
  }
  CHECK(norm_y > 0.0);

  // Update derived weights and clear external drive mid-session.
  auto new_derived = make_ct_mhsa_derived(n_nodes, 2, 4, 4, D, true, 0.08f);
  runner.update_derived_data(0, new_derived.data(), new_derived.size());
  runner.clear_coupling_drive(0);
  runner.advance(4);

  const int sv_tail = n_svar - 4;
  std::vector<float> tail_s(static_cast<size_t>(4) * n_nodes, 0.0f);
  runner.copy_svar_slice(0, sv_tail, n_svar, tail_s.data(), tail_s.size());
  const auto &full_x2 = runner.state(0);
  for (size_t k = 0; k < tail_s.size(); ++k) {
    CHECK(float_bit_equal(tail_s[k],
                          full_x2[static_cast<size_t>(sv_tail) * n_nodes + k]));
  }
}

TEST(ir_batch_runner_multithread_bw_eeg_parity) {
  const int N = 3, H = 2, d_k = 4, d_v = 4, D = 6;
  auto net = compile_network(make_ct_mhsa_spec(N, H, d_k, d_v, D, true, true, 5.0));
  const int n_svar = net->subnets[0].n_svar;
  const int sv_eeg = D + H * d_v * d_k + H;
  const int sv_bw = sv_eeg + 1;

  MonitorSpec m_bw;
  m_bw.kind = MonitorKind::BalloonWindkessel;
  m_bw.scope = MonitorScope::Global;
  m_bw.period = 20.0;
  m_bw.voi_indices = {sv_bw};
  m_bw.bw_drive_baseline = 0.0;
  m_bw.bw_drive_scale = 1.0;

  MonitorSpec m_eeg;
  m_eeg.kind = MonitorKind::Projection;
  m_eeg.scope = MonitorScope::Global;
  m_eeg.period = 10.0;
  m_eeg.voi_indices = {sv_eeg};
  m_eeg.n_sensors = 2;
  m_eeg.gain = {1.0f, -0.5f, 0.25f, 0.3f, 0.6f, -0.4f};

  auto plan = plan_monitors(net, {m_bw, m_eeg});

  const int B = 5;
  const size_t ep_state_sz = static_cast<size_t>(n_svar) * N;
  const size_t ep_drv_sz = static_cast<size_t>(D) * N;
  const size_t nnz = net->projections[0].weights.size();

  std::vector<float> x0_batch(static_cast<size_t>(B) * ep_state_sz, 0.0f);
  std::vector<float> drv1_batch(static_cast<size_t>(B) * ep_drv_sz, 0.0f);
  std::vector<float> drv2_batch(static_cast<size_t>(B) * ep_drv_sz, 0.0f);
  std::vector<float> w_batch(static_cast<size_t>(B) * nnz, 0.0f);

  for (int b = 0; b < B; ++b) {
    for (size_t k = 0; k < ep_state_sz; ++k) {
      x0_batch[static_cast<size_t>(b) * ep_state_sz + k] =
          0.01f * static_cast<float>(b + 1) *
          static_cast<float>(static_cast<int>(k % 5u) - 2);
    }
    for (size_t k = 0; k < ep_drv_sz; ++k) {
      drv1_batch[static_cast<size_t>(b) * ep_drv_sz + k] =
          0.05f * static_cast<float>(b + 1) +
          0.02f * static_cast<float>(k % 4u);
      drv2_batch[static_cast<size_t>(b) * ep_drv_sz + k] =
          -0.03f * static_cast<float>(b + 1) +
          0.01f * static_cast<float>(k % 3u);
    }
    for (size_t nz = 0; nz < nnz; ++nz) {
      w_batch[static_cast<size_t>(b) * nnz + nz] =
          net->projections[0].weights[nz] * (0.6f + 0.15f * static_cast<float>(b));
    }
  }

  // Reference: B independent IrRunners with per-episode projection weights.
  std::vector<std::unique_ptr<IrRunner>> ref_runners;
  for (int b = 0; b < B; ++b) {
    auto spec_b = make_ct_mhsa_spec(N, H, d_k, d_v, D, true, true, 5.0);
    spec_b.projections[0].weights.assign(
        w_batch.begin() + static_cast<ptrdiff_t>(b * nnz),
        w_batch.begin() + static_cast<ptrdiff_t>((b + 1) * nnz));
    auto net_b = compile_network(spec_b);
    auto plan_b = plan_monitors(net_b, {m_bw, m_eeg});
    auto r = std::make_unique<IrRunner>(net_b, plan_b);
    r->set_initial_state(0, x0_batch.data() + b * ep_state_sz, ep_state_sz);
    r->set_coupling_drive(0, drv1_batch.data() + b * ep_drv_sz, ep_drv_sz);
    ref_runners.push_back(std::move(r));
  }
  for (auto &r : ref_runners) r->advance(4);
  std::vector<std::vector<DrainOutput>> ref_d1(static_cast<size_t>(B));
  for (int b = 0; b < B; ++b) {
    ref_d1[static_cast<size_t>(b)] = ref_runners[static_cast<size_t>(b)]->drain();
    ref_runners[static_cast<size_t>(b)]->set_coupling_drive(
        0, drv2_batch.data() + b * ep_drv_sz, ep_drv_sz);
  }
  for (auto &r : ref_runners) r->advance(6);
  std::vector<std::vector<DrainOutput>> ref_d2(static_cast<size_t>(B));
  for (int b = 0; b < B; ++b) {
    ref_d2[static_cast<size_t>(b)] = ref_runners[static_cast<size_t>(b)]->drain();
  }

  for (int width : {1, 4, 8, 16}) {
    BatchConfig cfg;
    cfg.batch_size = B;
    cfg.width = width;
    cfg.n_threads = 2;
    IrBatchRunner batch(net, plan, cfg);
    CHECK(batch.width() == width);

    batch.set_initial_states(0, x0_batch.data(), x0_batch.size());
    batch.set_projection_weights_batch(0, w_batch.data(), w_batch.size());
    batch.set_coupling_drive(0, drv1_batch.data(), drv1_batch.size());
    batch.advance(4);
    auto d1 = batch.drain();

    batch.set_coupling_drive(0, drv2_batch.data(), drv2_batch.size());
    batch.advance(6);
    auto d2 = batch.drain();

    std::vector<float> states_out(static_cast<size_t>(B) * ep_state_sz, 0.0f);
    batch.copy_states(0, states_out.data(), states_out.size());
    std::vector<float> y_slice(static_cast<size_t>(B) * ep_drv_sz, 0.0f);
    batch.copy_svar_slice(0, 0, D, y_slice.data(), y_slice.size());

    for (int b = 0; b < B; ++b) {
      const auto &r_st = ref_runners[static_cast<size_t>(b)]->state(0);
      for (size_t k = 0; k < ep_state_sz; ++k) {
        CHECK(float_bit_equal(states_out[static_cast<size_t>(b) * ep_state_sz + k],
                              r_st[k]));
      }
      for (size_t k = 0; k < ep_drv_sz; ++k) {
        CHECK(float_bit_equal(y_slice[static_cast<size_t>(b) * ep_drv_sz + k],
                              r_st[k]));
      }
      for (size_t mi = 0; mi < 2u; ++mi) {
        CHECK(d1[mi].n_emit == ref_d1[static_cast<size_t>(b)][mi].n_emit);
        CHECK(d2[mi].n_emit == ref_d2[static_cast<size_t>(b)][mi].n_emit);
        const size_t sz1 = ref_d1[static_cast<size_t>(b)][mi].data.size();
        for (size_t k = 0; k < sz1; ++k) {
          CHECK(float_bit_equal(
              d1[mi].data[static_cast<size_t>(b) * sz1 + k],
              ref_d1[static_cast<size_t>(b)][mi].data[k]));
        }
        const size_t sz2 = ref_d2[static_cast<size_t>(b)][mi].data.size();
        for (size_t k = 0; k < sz2; ++k) {
          CHECK(float_bit_equal(
              d2[mi].data[static_cast<size_t>(b) * sz2 + k],
              ref_d2[static_cast<size_t>(b)][mi].data[k]));
        }
      }
    }
  }
}

TEST(ir_batch_runner_presigmoidal_classic_and_hybrid_parity) {
  auto build_mpr_ps_net = [](CouplingKind kind, bool global_t) {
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
    p.idelays = {0, 1, 0, 1};
    p.channels = {ChannelSpec{{0, 1}, 0, 1.0f, 0}};
    p.coupling_kind = kind;
    p.coupling_params = {0.5f, 1.0f, 2.0f, 1.5f, 0.0f,
                         global_t ? 1.0f : 0.0f};
    ns.projections = {p};
    return ns;
  };

  const int B = 5;
  const size_t ep_sz = 6u;  // 2 * 3
  std::vector<float> x0_batch(static_cast<size_t>(B) * ep_sz, 0.0f);
  for (int b = 0; b < B; ++b) {
    const float off = 0.05f * static_cast<float>(b);
    x0_batch[static_cast<size_t>(b) * ep_sz + 0] = 0.2f + off;
    x0_batch[static_cast<size_t>(b) * ep_sz + 1] = -0.4f + off;
    x0_batch[static_cast<size_t>(b) * ep_sz + 2] = 0.7f - off;
    x0_batch[static_cast<size_t>(b) * ep_sz + 3] = 0.5f - off;
    x0_batch[static_cast<size_t>(b) * ep_sz + 4] = 0.1f + off;
    x0_batch[static_cast<size_t>(b) * ep_sz + 5] = -0.3f + off;
  }

  for (const auto &cfg_case :
       std::vector<std::pair<CouplingKind, bool>>{
           {CouplingKind::PreSigmoidalClassicDynamic, false},
           {CouplingKind::PreSigmoidalClassicDynamic, true},
           {CouplingKind::PreSigmoidalMosaicDynamic, true}}) {
    const NetworkSpec ns = build_mpr_ps_net(cfg_case.first, cfg_case.second);
    const size_t nnz = ns.projections[0].weights.size();
    std::vector<float> w_batch(static_cast<size_t>(B) * nnz, 0.0f);
    for (int b = 0; b < B; ++b) {
      for (size_t nz = 0; nz < nnz; ++nz) {
        w_batch[static_cast<size_t>(b) * nnz + nz] =
            ns.projections[0].weights[nz] * (0.5f + 0.2f * static_cast<float>(b));
      }
    }

    std::vector<std::unique_ptr<IrRunner>> refs;
    for (int b = 0; b < B; ++b) {
      auto ns_b = ns;
      ns_b.projections[0].weights.assign(
          w_batch.begin() + static_cast<ptrdiff_t>(b * nnz),
          w_batch.begin() + static_cast<ptrdiff_t>((b + 1) * nnz));
      auto r = std::make_unique<IrRunner>(compile_network(ns_b));
      r->set_initial_state(0, x0_batch.data() + b * ep_sz, ep_sz);
      r->advance(4);
      refs.push_back(std::move(r));
    }

    auto net = compile_network(ns);
    for (int width : {1, 4, 8, 16}) {
      BatchConfig cfg;
      cfg.batch_size = B;
      cfg.width = width;
      IrBatchRunner batch(net, nullptr, cfg);
      CHECK(batch.width() == width);
      batch.set_initial_states(0, x0_batch.data(), x0_batch.size());
      batch.set_projection_weights_batch(0, w_batch.data(), w_batch.size());
      batch.advance(4);

      std::vector<float> st_out(static_cast<size_t>(B) * ep_sz, 0.0f);
      batch.copy_states(0, st_out.data(), st_out.size());
      for (int b = 0; b < B; ++b) {
        const auto &ref_st = refs[static_cast<size_t>(b)]->state(0);
        for (size_t k = 0; k < ep_sz; ++k) {
          CHECK(float_bit_equal(st_out[static_cast<size_t>(b) * ep_sz + k],
                                ref_st[k]));
        }
      }
    }
  }
}

TEST(ir_batch_runner_tail_lane_mul_noise_guard) {
  const int B = 5;
  const int N = 2;
  for (double ntau : {0.0, 2.0}) {
    NetworkSpec ns =
        make_linear_spec(N, 0.05, -0.5f, IntegratorKind::EulerStochastic);
    ns.subnets[0].noise.kind = NoiseKind::Multiplicative;
    ns.subnets[0].noise.rng_kind = RngKind::NumPyMT19937;
    ns.subnets[0].noise.seed = 99u;
    ns.subnets[0].noise.ntau = ntau;
    ns.subnets[0].noise.nsig = {0.05};
    // Inactive tail lanes have state 0.0 -> log(0.0) would be -inf if unguarded.
    ns.subnets[0].noise.mul_equation.kind = EquationKind::Logarithm;

    auto net = compile_network(ns);
    std::vector<float> x0(static_cast<size_t>(B) * static_cast<size_t>(N), 0.0f);
    for (int b = 0; b < B; ++b) {
      x0[static_cast<size_t>(b) * 2u + 0u] = 2.0f + 0.3f * static_cast<float>(b);
      x0[static_cast<size_t>(b) * 2u + 1u] = 3.0f + 0.2f * static_cast<float>(b);
    }

    BatchConfig cfg_ref;
    cfg_ref.batch_size = B;
    cfg_ref.width = 1;
    IrBatchRunner ref_batch(net, nullptr, cfg_ref);
    ref_batch.set_initial_states(0, x0.data(), x0.size());
    ref_batch.advance(5);
    std::vector<float> ref_out(static_cast<size_t>(B) * static_cast<size_t>(N),
                               0.0f);
    ref_batch.copy_states(0, ref_out.data(), ref_out.size());
    for (float v : ref_out) CHECK(std::isfinite(v));

    for (int width : {4, 8, 16}) {
      BatchConfig cfg;
      cfg.batch_size = B;
      cfg.width = width;
      IrBatchRunner batch(net, nullptr, cfg);
      CHECK(batch.width() == width);
      batch.set_initial_states(0, x0.data(), x0.size());
      batch.advance(5);
      std::vector<float> out(static_cast<size_t>(B) * static_cast<size_t>(N),
                             0.0f);
      batch.copy_states(0, out.data(), out.size());
      for (size_t k = 0; k < out.size(); ++k) {
        CHECK(std::isfinite(out[k]));
        CHECK(float_bit_equal(out[k], ref_out[k]));
      }
    }
  }
}

TEST(ct_mhsa_compile_validation_and_node_mask) {
  {
    auto bad_act = make_ct_mhsa_spec(2, 2, 4, 3, 6, false, true);
    bad_act.subnets[0].params[8] = 4.0f;
    CHECK_THROWS(compile_network(bad_act), std::invalid_argument);
    bad_act.subnets[0].params[8] = -1.0f;
    CHECK_THROWS(compile_network(bad_act), std::invalid_argument);
  }
  {
    auto bad_mix = make_ct_mhsa_spec(2, 2, 4, 3, 6, false, true);
    bad_mix.subnets[0].params[6] = 0.0f;
    bad_mix.subnets[0].params[7] = 2.0f;
    CHECK_THROWS(compile_network(bad_mix), std::invalid_argument);
  }
  {
    auto bad_nonunif = make_ct_mhsa_spec(2, 2, 4, 3, 6, false, true);
    std::vector<float> p2 = bad_nonunif.subnets[0].params;
    p2.insert(p2.end(), bad_nonunif.subnets[0].params.begin(),
              bad_nonunif.subnets[0].params.end());
    p2[16 + 6] = 2.0f;
    p2[16 + 7] = 2.0f;
    bad_nonunif.subnets[0].params = std::move(p2);
    CHECK_THROWS(compile_network(bad_nonunif), std::invalid_argument);
  }
  {
    auto bad_integ1 = make_ct_mhsa_spec(2, 2, 4, 3, 6, false, true, 5.0,
                                        IntegratorKind::Euler);
    CHECK_THROWS(compile_network(bad_integ1), std::invalid_argument);
    auto bad_integ2 = make_ct_mhsa_spec(2, 2, 4, 3, 6, false, true, 5.0,
                                        IntegratorKind::Identity);
    bad_integ2.subnets[0].params[6] = 2.0f;
    bad_integ2.subnets[0].params[7] = 2.0f;
    CHECK_THROWS(compile_network(bad_integ2), std::invalid_argument);
  }

  // IrRunner + IrBatchRunner set_node_mask / clear_node_mask parity
  const int N = 3, H = 2, d_k = 4, d_v = 4, D = 6;
  auto ns = make_ct_mhsa_spec(N, H, d_k, d_v, D, true, true, 5.0);
  auto net = compile_network(ns);
  const int n_svar = net->subnets[0].n_svar;
  const int sv_eeg = n_svar - 2;
  const int sv_bw = n_svar - 1;
  const size_t ep_sz = static_cast<size_t>(n_svar) * N;
  const size_t drv_sz = static_cast<size_t>(D) * N;
  const int B = 5;

  std::vector<float> x0_batch(static_cast<size_t>(B) * ep_sz, 0.0f);
  std::vector<float> drv1_batch(static_cast<size_t>(B) * drv_sz, 0.0f);
  std::vector<float> drv2_batch(static_cast<size_t>(B) * drv_sz, 0.0f);
  std::vector<float> masks1(static_cast<size_t>(B) * N, 1.0f);
  std::vector<float> masks2(static_cast<size_t>(B) * N, 1.0f);

  for (int b = 0; b < B; ++b) {
    for (size_t k = 0; k < ep_sz; ++k) {
      x0_batch[static_cast<size_t>(b) * ep_sz + k] =
          0.02f * static_cast<float>(b + 1) *
          static_cast<float>(static_cast<int>(k % 5u) - 2);
    }
    for (size_t k = 0; k < drv_sz; ++k) {
      drv1_batch[static_cast<size_t>(b) * drv_sz + k] =
          0.1f * static_cast<float>(k % 4u + 1);
      drv2_batch[static_cast<size_t>(b) * drv_sz + k] =
          0.08f * static_cast<float>(k % 3u + 1);
    }
    masks1[static_cast<size_t>(b) * N + static_cast<size_t>(b % N)] = 0.0f;
    masks2[static_cast<size_t>(b) * N + static_cast<size_t>((b + 1) % N)] = 0.0f;
  }

  std::vector<std::unique_ptr<IrRunner>> refs;
  for (int b = 0; b < B; ++b) {
    auto r = std::make_unique<IrRunner>(net);
    r->set_initial_state(0, x0_batch.data() + b * ep_sz, ep_sz);
    r->set_node_mask(0, masks1.data() + b * N, N);
    const auto &st0 = r->state(0);
    const int les0 = b % N;
    for (int d = 0; d < D; ++d) CHECK_NEAR(st0[static_cast<size_t>(d) * N + les0], 0.0, 1e-12);
    CHECK_NEAR(st0[static_cast<size_t>(sv_eeg) * N + les0], 0.0, 1e-12);
    CHECK_NEAR(st0[static_cast<size_t>(sv_bw) * N + les0], 0.0, 1e-12);

    r->set_coupling_drive(0, drv1_batch.data() + b * drv_sz, drv_sz);
    r->advance(3);
    const auto &st1 = r->state(0);
    for (int d = 0; d < D; ++d) CHECK_NEAR(st1[static_cast<size_t>(d) * N + les0], 0.0, 1e-12);
    CHECK_NEAR(st1[static_cast<size_t>(sv_eeg) * N + les0], 0.0, 1e-12);
    CHECK_NEAR(st1[static_cast<size_t>(sv_bw) * N + les0], 0.0, 1e-12);

    r->set_node_mask(0, masks2.data() + b * N, N);
    r->set_coupling_drive(0, drv2_batch.data() + b * drv_sz, drv_sz);
    r->advance(2);
    const auto &st2 = r->state(0);
    const int les1 = (b + 1) % N;
    for (int d = 0; d < D; ++d) CHECK_NEAR(st2[static_cast<size_t>(d) * N + les1], 0.0, 1e-12);

    r->clear_node_mask(0);
    r->advance(2);
    refs.push_back(std::move(r));
  }

  for (int width : {1, 4, 8}) {
    BatchConfig cfg;
    cfg.batch_size = B;
    cfg.width = width;
    IrBatchRunner batch(net, nullptr, cfg);
    batch.set_initial_states(0, x0_batch.data(), x0_batch.size());
    batch.set_node_mask(0, masks1.data(), masks1.size());
    batch.set_coupling_drive(0, drv1_batch.data(), drv1_batch.size());
    batch.advance(3);
    batch.set_node_mask(0, masks2.data(), masks2.size());
    batch.set_coupling_drive(0, drv2_batch.data(), drv2_batch.size());
    batch.advance(2);
    batch.clear_node_mask(0);
    batch.advance(2);

    std::vector<float> out(static_cast<size_t>(B) * ep_sz, 0.0f);
    batch.copy_states(0, out.data(), out.size());
    for (int b = 0; b < B; ++b) {
      const auto &ref_st = refs[static_cast<size_t>(b)]->state(0);
      for (size_t k = 0; k < ep_sz; ++k) {
        CHECK(float_bit_equal(out[static_cast<size_t>(b) * ep_sz + k],
                              ref_st[k]));
      }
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
