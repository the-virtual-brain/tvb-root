// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under
// the terms of the GNU General Public License as published by the Free Software
// Foundation, either version 3 of the License, or (at your option) any later
// version.
// This program is distributed in the hope that it will be useful, but WITHOUT
// ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
// FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
// details.
// You should have received a copy of the GNU General Public License along with
// this program.  If not, see <http://www.gnu.org/licenses/>.
//
// CITATION:
// When using The Virtual Brain for scientific publications, please cite it as
// explained here: https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

// Standalone pure-C++17 end-to-end 6-stage scientific workflow tests
// verifying the full freestanding engine without any Python runtime.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "tvb/tvb.hpp"

#include "tvb/bifurcation/phase_plane_engine.hpp"
#include "tvb/bifurcation/prc_engine.hpp"
#include "tvb/bifurcation/tvb_bifurcation.hpp"
#include "tvb/core/execution_context.hpp"
#include "tvb/core/thread_pool.hpp"
#include "tvb/fit/tvb_adjoint.hpp"
#include "tvb/fit/tvb_fit_posterior.hpp"
#include "tvb/fit/tvb_stan_nuts.hpp"
#include "tvb/fit/tvb_stan_pathfinder.hpp"
#include "tvb/gpu/gpu_context.hpp"
#include "tvb/gpu/shader_archive.hpp"
#include "tvb/models/expr_vm.hpp"
#include "tvb/models/tvb_model_configure.hpp"
#include "tvb/models/tvb_model_node_ad.hpp"
#include "tvb/models/tvb_model_registry.hpp"
#include "tvb/sim/mosaic_builder.hpp"
#include "tvb/sim/network_session.hpp"
#include "tvb/sim/tvb_sweep.hpp"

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

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      ++g_failures;                                                          \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond   \
                << "\n";                                                     \
    }                                                                        \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                \
  do {                                                                       \
    const double _a = static_cast<double>(a);                                \
    const double _b = static_cast<double>(b);                                \
    if (!std::isfinite(_a) || !std::isfinite(_b) ||                          \
        std::fabs(_a - _b) > (tol)) {                                        \
      ++g_failures;                                                          \
      std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #a " ("  \
                << _a << ") != " #b " (" << _b << "), tol=" << (tol)         \
                << "\n";                                                     \
    }                                                                        \
  } while (0)

#define TEST(name)                                                           \
  static void test_##name();                                                 \
  struct Reg_##name {                                                        \
    Reg_##name() { registry().push_back({#name, test_##name}); }             \
  } reg_##name;                                                              \
  static void test_##name()

struct CustomModelGuard {
  int mid = -1;
  ~CustomModelGuard() {
    if (mid >= kFirstDynamicCustomModelId) {
      ModelRegistry::mutable_instance().unregister_custom_expr_model(mid);
    }
  }
};

TEST(workflow_6stage_freestanding_scientific_pipeline) {
  using namespace tvb::ir::bifurcation;
  using namespace tvb::fit::feat;
  using namespace tvb::fit::optim;
  using namespace tvb::fit::bayes;

  // -------------------------------------------------------------------------
  // Stage 1: Single-node phase-plane + AUTO2000 bifurcation + Adjoint PRC
  // -------------------------------------------------------------------------
  const ModelInfo *mi_sh = ModelRegistry::instance().find_by_name("SupHopf");
  CHECK(mi_sh != nullptr);
  if (mi_sh == nullptr) return;

  ad::NodeEvalContext ctx = ad::NodeEvalContext::from_model_info(*mi_sh);
  ctx.base_params = {0.25, 1.0};

  VectorField2DConfig vcfg;
  vcfg.x_var = 0;
  vcfg.y_var = 1;
  vcfg.x_min = -1.0;
  vcfg.x_max = 1.0;
  vcfg.y_min = -1.0;
  vcfg.y_max = 1.0;
  vcfg.nx = 21;
  vcfg.ny = 21;
  vcfg.fixed_state = {0.0, 0.0};
  const auto vf = evaluate_vector_field_2d(ctx, vcfg);
  CHECK(vf.u.size() == 441u);
  const auto nc = compute_nullclines_2d(ctx, vcfg);
  CHECK(!nc.x_nullcline.x0.empty() && !nc.y_nullcline.x0.empty());
  const auto fps = find_fixed_points_2d(ctx, vcfg, 5, 5, 1e-8);
  CHECK(!fps.empty());

  ad::NodeEvalContext cont_ctx = ad::NodeEvalContext::from_model_info(*mi_sh);
  cont_ctx.base_params = {-0.5, 1.0};
  ContinuationConfig ccfg;
  ccfg.ips = 1;
  ccfg.irs = 0;
  ccfg.ilp = 1;
  ccfg.isw = 1;
  ccfg.isp = 2;
  ccfg.nmx = 80;
  ccfg.npr = 80;
  ccfg.ds = 0.05;
  ccfg.dsmin = 1e-4;
  ccfg.dsmax = 0.1;
  ccfg.rl0 = -1.0;
  ccfg.rl1 = 1.0;
  ccfg.use_analytic_jac = true;
  ccfg.active_param_indices = {0};
  ccfg.u0 = {0.0, 0.0};
  const ContinuationResult cres = run_auto2000_node(cont_ctx, ccfg);
  CHECK(cres.error.empty());
  bool found_hb = false;
  for (const auto &sp : cres.special_points) {
    if (sp.ty == "HB") {
      found_hb = true;
      CHECK_NEAR(sp.par1, 0.0, 1e-4);
    }
  }
  CHECK(found_hb);

  // Stage 1b: Malkin Adjoint PRC along the supercritical limit cycle (a = 0.25)
  {
    const double r0 = 0.5;
    const double period = 2.0 * 3.14159265358979323846;
    const int n_pts = 128;
    std::vector<double> orbit(static_cast<size_t>(n_pts) * 2u);
    for (int k = 0; k < n_pts; ++k) {
      const double th = period * static_cast<double>(k) / static_cast<double>(n_pts);
      orbit[static_cast<size_t>(k) * 2u + 0u] = r0 * std::cos(th);
      orbit[static_cast<size_t>(k) * 2u + 1u] = r0 * std::sin(th);
    }
    PrcConfig prc_cfg;
    prc_cfg.n_phase = n_pts;
    prc_cfg.n_relax_cycles = 16;
    const PrcResult prc = compute_adjoint_prc(ctx, orbit, n_pts, period, prc_cfg);
    CHECK(prc.max_cycle_drift < 1e-6);
    CHECK_NEAR(prc.Z[0], 0.0, 1e-4);
    CHECK_NEAR(prc.Z[1], 1.0 / r0, 1e-4);
  }

  // -------------------------------------------------------------------------
  // Stage 2: 1D Single-Node Regime Sweep via SweepRunner
  // -------------------------------------------------------------------------
  {
    MosaicBuilder b1;
    b1.add_region_subnet("node", "SupHopf", 1, 0.05, IntegratorKind::Heun);
    b1.add_monitor_raw(0.05, {0});
    auto built1 = b1.build();

    SweepConfig sc;
    sc.n_sweep = 4;
    sc.width = 4;
    sc.n_threads = 1;
    sc.n_steps = 400;
    sc.retain_traces = false;
    sc.feature_names = {"mean", "var"};
    sc.feature_monitor_indices = {0};
    SweepOverrideSpec ov_a;
    ov_a.target = OverrideTarget::SubnetParam;
    ov_a.index = 0;
    ov_a.param_idx = 0;  // a
    ov_a.values = {-0.25f, -0.05f, 0.10f, 0.30f};
    sc.overrides = {ov_a};
    sc.initial_states = {{0.2f, 0.0f}};

    const SweepResult sw1 = SweepRunner(built1.compiled, built1.plan, sc).run();
    CHECK(sw1.n_completed == 4);
    CHECK(sw1.monitor_features.size() == 1u);
    CHECK(sw1.monitor_features[0].size() == 2u);
    const auto &vars = sw1.monitor_features[0][1].data;
    CHECK(vars.size() == 4u);
    // Supercritical regime (a = 0.30) must have strictly larger variance than damped (a = -0.25)
    CHECK(vars[3] > vars[0] * 4.0);
  }

  // -------------------------------------------------------------------------
  // Stage 3: 4-Region Delayed Mosaic Network & Stateful NetworkSession
  // -------------------------------------------------------------------------
  MosaicBuilder mosaic;
  const size_t s_ctx = mosaic.add_region_subnet(
      "cortex", "SupHopf", 4, 0.1, IntegratorKind::Heun);
  const std::vector<float> W = {
      0.0f, 0.35f, 0.10f, 0.05f,
      0.35f, 0.0f, 0.30f, 0.10f,
      0.10f, 0.30f, 0.0f, 0.35f,
      0.05f, 0.10f, 0.35f, 0.0f,
  };
  const std::vector<float> L = {
      0.0f, 4.0f, 8.0f, 12.0f,
      4.0f, 0.0f, 4.0f, 8.0f,
      8.0f, 4.0f, 0.0f, 4.0f,
      12.0f, 8.0f, 4.0f, 0.0f,
  };
  mosaic.connect_dense("ctx_to_ctx", static_cast<int>(s_ctx),
                       static_cast<int>(s_ctx), W, L, 2.0f,
                       CouplingKind::Linear, {0.4f, 0.0f});
  mosaic.add_monitor_raw(0.1, {0});

  tvb::ExecutionContext exec_ctx;
  exec_ctx.n_threads = 2;
  NetworkSession session(mosaic, exec_ctx);
  CHECK(session.compile_count() == 1u);
  CHECK(session.binding_table().contains("cortex.a"));
  CHECK(session.binding_table().contains("ctx_to_ctx.scale"));
  CHECK(session.binding_table().contains("ctx_to_ctx.cv"));

  session.set_initial_state(0, {0.4f, 0.3f, 0.2f, 0.1f,
                                0.0f, 0.1f, -0.1f, 0.0f});
  const auto out_init = session.run(20);
  CHECK(out_init.size() == 1u);
  CHECK(out_init[0].n_emit == 20);

  // Live ValueOnly update (compile_count remains 1)
  session.set_param("cortex.a", 0.2f);
  CHECK(session.dirty_state() == SessionDirtyState::ValueOnlyDirty);
  session.ensure_compiled();
  CHECK(session.compile_count() == 1u);
  const auto out_live = session.run(20);
  CHECK(out_live[0].n_emit == 20);

  // Delay escalation (cv reduction -> DelayDirty -> compile_count becomes 2)
  session.set_param("ctx_to_ctx.cv", 0.2f);
  CHECK(session.dirty_state() == SessionDirtyState::DelayDirty);
  session.ensure_compiled();
  CHECK(session.compile_count() == 2u);

  // Restore nominal cv for Stage 4 sweep
  session.set_param("ctx_to_ctx.cv", 2.0f);
  session.ensure_compiled();

  // -------------------------------------------------------------------------
  // Stage 4: 2D (G, a) Network Sweep with FC & PSD Features
  // -------------------------------------------------------------------------
  {
    SweepConfig sc2;
    sc2.n_sweep = 4;
    sc2.width = 4;
    sc2.n_threads = 2;
    sc2.n_steps = 256;
    sc2.retain_traces = false;
    sc2.feature_names = {"fc_tril", "mean"};
    sc2.feature_monitor_indices = {0};
    SweepOverrideSpec ov_g;
    ov_g.target = OverrideTarget::CouplingScale;
    ov_g.index = 0;
    ov_g.values = {0.0f, 1.5f, 0.0f, 1.5f};
    SweepOverrideSpec ov_a;
    ov_a.target = OverrideTarget::SubnetParam;
    ov_a.index = 0;
    ov_a.param_idx = 0;
    ov_a.values = {0.1f, 0.1f, 0.25f, 0.25f};
    sc2.overrides = {ov_g, ov_a};
    sc2.initial_states = {{0.4f, 0.2f, -0.3f, 0.1f,
                           0.0f, 0.1f, 0.2f, -0.1f}};

    const SweepResult sw2 = SweepRunner(
        session.compiled_network(), session.monitor_plan(), sc2).run();
    CHECK(sw2.n_completed == 4);
    CHECK(sw2.monitor_features.size() == 1u);
    CHECK(sw2.monitor_features[0].size() == 2u);
    // 4 nodes -> n_tril = 4 * 3 / 2 = 6 entries per sweep row
    const auto &fc_out = sw2.monitor_features[0][0];
    CHECK(fc_out.data.size() == 24u);
    for (double v : fc_out.data) {
      CHECK(std::isfinite(v));
      CHECK(v >= -1.0001 && v <= 1.0001);
    }
  }

  // -------------------------------------------------------------------------
  // Stage 5: Synthetic Target Fit via CppFitPosterior + L-BFGS & Pathfinder/NUTS
  // -------------------------------------------------------------------------
  {
    MosaicBuilder fit_b;
    const size_t fs = fit_b.add_region_subnet(
        "lin", "Linear", 2, 0.25, IntegratorKind::Heun, 1, {-0.35f});
    fit_b.connect_dense("c", static_cast<int>(fs), static_cast<int>(fs),
                        {0.0f, 0.3f, 0.3f, 0.0f}, {0.0f, 1.0f, 1.0f, 0.0f},
                        2.0f, CouplingKind::Linear, {1.0f, 0.0f}, 0.25f);
    fit_b.add_monitor_raw(0.25, {0});
    auto fit_built = fit_b.build();

    AdjointConfig acfg;
    acfg.n_steps = 24;
    acfg.collect_outputs = true;
    acfg.initial_states = {{1.2f, -0.8f}};
    const auto fwd_true = AdjointRunner(fit_built.compiled, fit_built.plan, acfg).forward();

    TrajectoryTargetSpec ts;
    ts.monitor_idx = 0;
    ts.loss = LossKind::Mse;
    ts.weight = 50.0;
    ts.target_data.assign(fwd_true.outputs[0].data.begin(),
                          fwd_true.outputs[0].data.end());
    ts.target_shape = {
        static_cast<size_t>(fwd_true.outputs[0].n_emit),
        static_cast<size_t>(fwd_true.outputs[0].n_voi),
        static_cast<size_t>(fwd_true.outputs[0].n_space),
        static_cast<size_t>(fwd_true.outputs[0].n_modes)};

    CppFitPosteriorConfig pcfg;
    pcfg.base_config = acfg;
    pcfg.seed_nets = {fit_built.compiled};
    pcfg.seed_plans = {fit_built.plan};
    pcfg.targets = {ts};
    pcfg.theta_dim = 2;

    CppFitSlotSpec s_gamma;
    s_gamma.kind = CppFitSlotKind::SubnetParam;
    s_gamma.sub_idx = 0;
    s_gamma.node_idx = -1;
    s_gamma.z_start = 0;
    s_gamma.z_stop = 1;
    s_gamma.bijectors = {BijectorSpec{BijectorKind::Identity, 0.0, 0.0, 1.0}};

    CppFitSlotSpec s_scale;
    s_scale.kind = CppFitSlotKind::ProjScale;
    s_scale.index = 0;
    s_scale.z_start = 1;
    s_scale.z_stop = 2;
    s_scale.bijectors = {BijectorSpec{BijectorKind::Identity, 0.0, 0.0, 1.0}};
    pcfg.slots = {s_gamma, s_scale};

    CppFitPriorSpec gprior;
    gprior.kind = CppFitPriorKind::Gaussian;
    gprior.theta_start = 0;
    gprior.theta_len = 2;
    gprior.vec_a = {0.0, 0.0};
    gprior.vec_b = {10.0, 10.0};
    pcfg.priors = {gprior};

    CppFitPosterior post(pcfg);
    const double u_start[2] = {-0.65, 0.55};
    LbfgsConfig lcfg;
    lcfg.max_iters = 60;
    lcfg.history_size = 8;
    lcfg.tol_grad = 1e-6;
    const LbfgsResult lres = run_lbfgs(post, lcfg, u_start);
    CHECK(lres.u_opt.size() == 2u);
    CHECK_NEAR(lres.u_opt[0], -0.35, 1e-2);
    CHECK_NEAR(lres.u_opt[1], 0.25, 1e-2);

    // Also exercise C++ AdamW on the same posterior from u_start
    CppAdamWRunConfig aw_cfg;
    aw_cfg.n_steps = 80;
    aw_cfg.lr = 0.05;
    const CppAdamWRunResult aw_res = run_adamw_on_model(post, aw_cfg, u_start, 2u);
    CHECK(aw_res.z_opt.size() == 2u);
    CHECK(std::isfinite(aw_res.loss) && aw_res.n_iter > 0);

    // Quick Pathfinder + NUTS posterior sampling seeded near MAP
    PathfinderConfig pf_cfg;
    pf_cfg.num_paths = 2;
    pf_cfg.num_draws = 40;
    pf_cfg.num_psis_draws = 40;
    pf_cfg.seed = 2026u;
    const PathfinderResult pf_res = run_pathfinder(post, pf_cfg);
    CHECK(pf_res.n_out_draws > 0);

    NutsConfig nuts_cfg;
    nuts_cfg.num_chains = 2;
    nuts_cfg.num_warmup = 40;
    nuts_cfg.num_samples = 40;
    nuts_cfg.seed = 2027u;
    const NutsResult nr = run_nuts(post, nuts_cfg, lres.u_opt.data(), 1);
    CHECK(nr.draws.size() == static_cast<size_t>(2 * 40 * 2));
    for (double d : nr.draws) CHECK(std::isfinite(d));
  }

  // -------------------------------------------------------------------------
  // Stage 6: Runtime ExprVm Custom ODE -> NetworkSession + Adjoint VJP + AUTO2000
  // -------------------------------------------------------------------------
  {
    tvb::models::CustomExprModelSpec spec;
    spec.name = "WorkflowCustomHarmonic";
    spec.svar_names = {"x", "y"};
    spec.parm_names = {"a", "omega", "sat"};
    spec.cvar_names = {"c_0"};
    spec.cvar_indices = {0};
    spec.stvar_indices = {0, 1};
    spec.n_cvar = 1;
    spec.intermediates = {{"r2", "x * x + y * y"}};
    spec.dfun_exprs = {
        "a * x - omega * y - sat * r2 * x + c_0",
        "omega * x + a * y - sat * r2 * y",
    };
    spec.default_params = {0.2f, 1.0f, 1.0f};
    spec.sv_range_lo = {-1.0f, -1.0f};
    spec.sv_range_hi = {1.0f, 1.0f};

    CustomModelGuard guard;
    guard.mid = ModelRegistry::mutable_instance().register_custom_expr_model(spec);
    CHECK(guard.mid >= kFirstDynamicCustomModelId);

    MosaicBuilder cb;
    const size_t cs = cb.add_region_subnet(
        "custom_net", spec.name, 2, 0.05, IntegratorKind::Heun);
    cb.connect_dense("c", static_cast<int>(cs), static_cast<int>(cs),
                     {0.0f, 0.15f, 0.15f, 0.0f}, {0.0f, 0.5f, 0.5f, 0.0f},
                     2.0f, CouplingKind::Linear, {0.1f, 0.0f});
    cb.add_monitor_raw(0.05, {0, 1});
    NetworkSession custom_sess(cb);
    custom_sess.set_initial_state(0, {0.4f, 0.2f, -0.1f, 0.3f});
    const auto custom_out = custom_sess.run(10);
    CHECK(custom_out.size() == 1u);
    CHECK(custom_out[0].n_emit == 10);
    for (float v : custom_out[0].data) CHECK(std::isfinite(v));

    // Verify Adjoint VJP matches central finite differences on ExprVm model
    AdjointConfig acfg;
    acfg.n_steps = 8;
    acfg.collect_outputs = true;
    acfg.want_grad_subnet_params = true;
    acfg.initial_states = {{0.4f, 0.2f, -0.1f, 0.3f}};
    const std::vector<float> mon_cot(
        static_cast<size_t>(8 * 2 * 2), 1.0f);
    const auto ag = tvb::fit::adjoint_grad(custom_sess, acfg, {}, {mon_cot});
    CHECK(ag.grad_subnet_params[0].size() == 6u);
    const double analytic_a =
        ag.grad_subnet_params[0][0] + ag.grad_subnet_params[0][3];

    const double eps = 1e-3;
    custom_sess.set_param("custom_net.a", 0.2f + static_cast<float>(eps));
    custom_sess.ensure_compiled();
    const auto fp = AdjointRunner(custom_sess.compiled_network(),
                                  custom_sess.monitor_plan(), acfg).forward();
    custom_sess.set_param("custom_net.a", 0.2f - static_cast<float>(eps));
    custom_sess.ensure_compiled();
    const auto fm = AdjointRunner(custom_sess.compiled_network(),
                                  custom_sess.monitor_plan(), acfg).forward();
    double sp = 0.0, sm = 0.0;
    for (size_t i = 0; i < fp.outputs[0].data.size(); ++i) {
      sp += fp.outputs[0].data[i];
      sm += fm.outputs[0].data[i];
    }
    const double fd_a = (sp - sm) / (2.0 * eps);
    CHECK_NEAR(analytic_a, fd_a, 2e-3);

    // Verify AUTO2000 Hopf detection works directly on the runtime ExprVm model!
    ad::NodeEvalContext cnode = ad::NodeEvalContext::from_model_id(guard.mid);
    cnode.base_params = {-0.5, 1.0, 1.0};
    ContinuationConfig ccfg2;
    ccfg2.ips = 1;
    ccfg2.irs = 0;
    ccfg2.ilp = 1;
    ccfg2.isw = 1;
    ccfg2.isp = 2;
    ccfg2.nmx = 80;
    ccfg2.npr = 80;
    ccfg2.ds = 0.05;
    ccfg2.dsmin = 1e-4;
    ccfg2.dsmax = 0.1;
    ccfg2.rl0 = -1.0;
    ccfg2.rl1 = 1.0;
    ccfg2.use_analytic_jac = true;
    ccfg2.active_param_indices = {0};
    ccfg2.u0 = {0.0, 0.0};
    const ContinuationResult cres2 = run_auto2000_node(cnode, ccfg2);
    CHECK(cres2.error.empty());
    bool found_custom_hb = false;
    for (const auto &sp : cres2.special_points) {
      if (sp.ty == "HB") {
        found_custom_hb = true;
        CHECK_NEAR(sp.par1, 0.0, 1e-4);
      }
    }
    CHECK(found_custom_hb);
  }
}

TEST(workflow_shader_archive_integrity_and_gpu_context) {
#if !defined(__EMSCRIPTEN__)
  auto &arch = tvb::gpu::ShaderArchive::default_archive();
  CHECK(arch.is_loaded());
  CHECK(arch.entry_count() == 144u);

  for (uint32_t pid = 0u; pid < tvb::gpu::ShaderArchive::kNumSweepPipelines; ++pid) {
    const auto spv = arch.lookup_sweep_spv(pid);
    CHECK(spv.words != nullptr && spv.word_count > 16u);
    if (spv.words != nullptr && spv.word_count > 0u) {
      CHECK(spv.words[0] == 0x07230203u);  // SPIR-V magic
    }
    const auto msl = arch.lookup_sweep_msl(pid);
    CHECK(msl.src != nullptr && msl.src[0] != '\0');
    CHECK(msl.entry != nullptr && std::strcmp(msl.entry, "main_") == 0);
  }

  for (uint32_t pid = 0u; pid < tvb::gpu::ShaderArchive::kNumDlPipelines; ++pid) {
    const auto spv = arch.lookup_dl_spv(pid);
    CHECK(spv.words != nullptr && spv.word_count > 16u);
    if (spv.words != nullptr && spv.word_count > 0u) {
      CHECK(spv.words[0] == 0x07230203u);
    }
    const auto msl = arch.lookup_dl_msl(pid);
    CHECK(msl.src != nullptr && msl.src[0] != '\0');
    CHECK(msl.entry != nullptr && std::strcmp(msl.entry, "main_") == 0);
  }

  tvb::gpu::GpuContext custom_gpu_ctx(
      tvb::gpu::ShaderArchive::default_archive_shared());
  CHECK(custom_gpu_ctx.shader_archive().entry_count() == 144u);
#else
  CHECK(tvb::gpu::ShaderArchive::try_default_archive() == nullptr);
#endif

  // Verify corrupted / truncated shader archive payloads are safely rejected
  {
    auto bad_arch = std::make_shared<tvb::gpu::ShaderArchive>();
    const std::vector<uint8_t> trunc_buf = {'T', 'V', 'B', 'S'};
    bool threw = false;
    try {
      bad_arch->load_from_memory(trunc_buf);
    } catch (const std::runtime_error &) {
      threw = true;
    }
    CHECK(threw);
    CHECK(!bad_arch->is_loaded());
  }
}

TEST(phase5b_thread_pool_nested_cancel_span_and_umbrellas) {
  // 1. Nested ThreadPool execution via ExecutionContext must not deadlock.
  auto pool = std::make_shared<tvb::core::ThreadPool>(2);
  tvb::ExecutionContext ctx;
  ctx.n_threads = 2;
  ctx.thread_pool = pool;

  std::atomic<int64_t> sum{0};
  std::atomic<int> nested_saw_worker{0};
  ctx.parallel_for(6, [&](int64_t outer_i) {
    if (tvb::core::ThreadPool::in_worker_thread()) {
      nested_saw_worker.fetch_add(1, std::memory_order_relaxed);
    }
    ctx.parallel_for(4, [&](int64_t inner_j) {
      CHECK(tvb::core::ThreadPool::in_worker_thread());
      sum.fetch_add((outer_i + 1) * (inner_j + 1), std::memory_order_relaxed);
    });
  });
  // sum(1..6) * sum(1..4) = 21 * 10 = 210
  CHECK(sum.load() == 210);
  CHECK(nested_saw_worker.load() >= 1);

  // 2. Zero-copy Span<const float> overloads + typed tvb::CancelledError.
  const std::array<float, 4> dense_w = {0.0f, 0.25f, 0.25f, 0.0f};
  const float raw_l[4] = {0.0f, 2.0f, 2.0f, 0.0f};
  const std::array<float, 2> lin_p = {0.4f, 0.0f};
  MosaicBuilder mb;
  const int si = static_cast<int>(mb.add_region_subnet(
      "cx", "SupHopf", 2, 0.1f, IntegratorKind::Heun));
  mb.connect_dense("c", si, si, tvb::Span<const float>(dense_w),
                   tvb::Span<const float>(raw_l), 2.0f, CouplingKind::Linear,
                   tvb::Span<const float>(lin_p));
  mb.add_monitor_raw(0.1f, {0});

  std::atomic<bool> cancel{false};
  tvb::ExecutionContext cancel_ctx;
  cancel_ctx.cancel_flag = &cancel;
  cancel_ctx.n_threads = 2;
  NetworkSession sess(mb, cancel_ctx);

  const float init_x0[4] = {0.4f, 0.2f, -0.1f, 0.3f};
  const std::array<float, 2> param_a_vec = {0.25f, -0.15f};
  const std::array<float, 2> upd_w = {0.35f, 0.35f};
  sess.set_initial_state(0, tvb::Span<const float>(init_x0));
  bool empty_x0_threw = false;
  try {
    sess.set_initial_state(0, tvb::Span<const float>{});
  } catch (const std::invalid_argument &) {
    empty_x0_threw = true;
  }
  CHECK(empty_x0_threw);
  sess.set_param_vec("cx.a", tvb::Span<const float>(param_a_vec));
  sess.update_projection_weights(0, tvb::Span<const float>(upd_w));
  auto out = sess.run(6);
  CHECK(out.size() == 1u && out[0].n_emit == 6);

  cancel.store(true, std::memory_order_release);
  bool run_cancelled = false;
  try {
    (void)sess.run(4);
  } catch (const tvb::CancelledError &) {
    run_cancelled = true;
  }
  CHECK(run_cancelled);

  bool sweep_cancelled = false;
  try {
    SweepConfig sc;
    sc.n_sweep = 4;
    sc.n_steps = 8;
    sc.width = 1;
    (void)sess.sweep(sc);
  } catch (const tvb::CancelledError &) {
    sweep_cancelled = true;
  }
  CHECK(sweep_cancelled);

  bool adj_cancelled = false;
  try {
    AdjointConfig acfg;
    acfg.n_steps = 4;
    (void)tvb::fit::adjoint_grad(sess, acfg, {{0.1f, 0.1f, 0.1f, 0.1f}});
  } catch (const tvb::CancelledError &) {
    adj_cancelled = true;
  }
  CHECK(adj_cancelled);
}

TEST(phase7_configure_diagnostics_and_expr_gpu) {
  using namespace tvb::ir;
  // 1. ReducedSetFHN pure-C++ configure for non-default n_modes = 5 (dividing nu=1500)
  MosaicBuilder mb_rs;
  mb_rs.add_region_subnet("rs", "ReducedSetFitzHughNagumo", 1, 0.05,
                          IntegratorKind::Heun, 5, {});
  mb_rs.add_monitor_raw(0.05, {0});
  NetworkSession sess_rs(mb_rs);
  sess_rs.set_initial_state(0, std::vector<float>(4 * 5, 0.1f));
  auto rs_out = sess_rs.run(4);
  CHECK(rs_out.size() == 1u && rs_out[0].n_emit == 4);

  // 2. DiagnosticEvent telemetry callback fires on adjoint workspace realloc & CPU default sweep
  std::vector<tvb::DiagnosticEvent> events;
  tvb::ExecutionContext diag_ctx;
  diag_ctx.diagnostic_callback = [&](const tvb::DiagnosticEvent &ev) {
    events.push_back(ev);
  };
  MosaicBuilder mb_diag;
  mb_diag.add_region_subnet("sh", "SupHopf", 1, 0.05, IntegratorKind::Heun);
  mb_diag.add_monitor_raw(0.05, {0});
  NetworkSession sess_diag(mb_diag, diag_ctx);
  AdjointConfig acfg;
  acfg.n_steps = 4;
  acfg.want_grad_subnet_params = true;
  acfg.initial_states = {{0.2f, 0.1f}};
  const std::vector<float> cot(4, 1.0f);
  (void)tvb::fit::adjoint_grad(sess_diag, acfg, {}, {cot});
  bool saw_realloc = false;
  for (const auto &e : events) {
    if (e.code == "fit.adjoint.workspace_realloc") saw_realloc = true;
  }
  CHECK(saw_realloc);
}

TEST(post_phase8_configure_and_sweep_threadpool) {
  using namespace tvb::ir;

  // 1. ReducedSet* rejects heterogeneous per-node derived-recompute parameters
  {
    const ModelInfo *rsfhn = ModelRegistry::instance().find_by_name(
        "ReducedSetFitzHughNagumo");
    CHECK(rsfhn != nullptr);
    NetworkSpec ns;
    SubnetSpec sn;
    sn.name = "rs_het";
    sn.model_name = "ReducedSetFitzHughNagumo";
    sn.n_nodes = 2;
    sn.n_modes = 3;
    sn.dt = 0.05;
    sn.integrator = IntegratorKind::Euler;
    // Duplicate defaults for 2 nodes, then perturb mu (index 7) on node 1 only.
    sn.params.reserve(static_cast<size_t>(rsfhn->n_parm) * 2u);
    sn.params.insert(sn.params.end(), rsfhn->default_params.begin(),
                     rsfhn->default_params.end());
    sn.params.insert(sn.params.end(), rsfhn->default_params.begin(),
                     rsfhn->default_params.end());
    sn.params[static_cast<size_t>(rsfhn->n_parm) + 7u] = 0.25f;
    ns.subnets.push_back(std::move(sn));
    bool threw = false;
    try {
      (void)compile_network(ns);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    CHECK(threw);
  }

  // 2. configure_codim3_arc_from_endpoints works on stock 13-param EpileptorCodim3
  {
    const ModelInfo *codim3 =
        ModelRegistry::instance().find_by_name("EpileptorCodim3");
    CHECK(codim3 != nullptr && codim3->n_parm == 13);
    std::vector<float> p = codim3->default_params;
    const float endpoints[6] = {-0.2f, 0.3f, 1.0f, 0.4f, -0.5f, 0.8f};
    const bool ok = tvb::models::configure_codim3_arc_from_endpoints(
        "EpileptorCodim3", codim3->id, p.data(), p.size(), endpoints, 6u);
    CHECK(ok);
    bool any_nonzero = false;
    for (size_t k = 7u; k < 13u; ++k) {
      CHECK(std::isfinite(p[k]));
      if (std::abs(p[k]) > 1e-6f) any_nonzero = true;
    }
    CHECK(any_nonzero);
  }

  // 3. NetworkSession::sweep honors ExecutionContext::thread_pool
  {
    tvb::ExecutionContext ctx;
    ctx.n_threads = 2;
    ctx.thread_pool = std::make_shared<tvb::core::ThreadPool>(2);
    MosaicBuilder mb;
    mb.add_region_subnet("sh", "SupHopf", 1, 0.05, IntegratorKind::Euler);
    mb.add_monitor_raw(0.05, {0});
    NetworkSession sess(mb, ctx);
    SweepConfig scfg;
    scfg.n_sweep = 4;
    scfg.n_steps = 4;
    scfg.device = "cpu";
    scfg.device_explicit = true;
    scfg.initial_states = {{0.2f, 0.1f}};
    const SweepResult sres = sess.sweep(scfg);
    CHECK(sres.n_completed == 4);
  }
}

TEST(review_fixes_optim_adjoint_and_shooting) {
  using namespace tvb::ir;
  using namespace tvb::fit::optim;
  using namespace tvb::fit::feat;
  using namespace tvb::fit::bayes;

  // Build small 2-node Linear network for adjoint & shooting tests.
  MosaicBuilder mb;
  const size_t fs = mb.add_region_subnet(
      "lin", "Linear", 2, 0.25, IntegratorKind::Heun, 1, {-0.35f});
  mb.connect_dense("c", static_cast<int>(fs), static_cast<int>(fs),
                   {0.0f, 0.3f, 0.3f, 0.0f}, {0.0f, 1.0f, 1.0f, 0.0f},
                   2.0f, CouplingKind::Linear, {1.0f, 0.0f}, 0.25f);
  mb.add_monitor_raw(0.25, {0});
  auto built = mb.build();

  AdjointConfig acfg;
  acfg.n_steps = 12;
  acfg.collect_outputs = true;
  acfg.initial_states = {{1.0f, -0.5f}};
  const auto fwd_ref = AdjointRunner(built.compiled, built.plan, acfg).forward();

  TrajectoryTargetSpec ts;
  ts.monitor_idx = 0;
  ts.loss = LossKind::Mse;
  ts.weight = 10.0;
  ts.target_data.assign(fwd_ref.outputs[0].data.begin(),
                        fwd_ref.outputs[0].data.end());
  ts.target_shape = {
      static_cast<size_t>(fwd_ref.outputs[0].n_emit),
      static_cast<size_t>(fwd_ref.outputs[0].n_voi),
      static_cast<size_t>(fwd_ref.outputs[0].n_space),
      static_cast<size_t>(fwd_ref.outputs[0].n_modes)};
  // Perturb target slightly so loss is positive & non-zero.
  ts.target_data[0] += 0.25;
  const std::vector<FitTargetVariant> targets = {ts};

  // 1) FusedAdjointRunnerPool mismatched nets/plans & collect_outputs=false/loss parity
  {
    bool threw_mismatch = false;
    try {
      FusedAdjointRunnerPool bad_pool({built.compiled}, {}, 1u);
    } catch (const std::invalid_argument &) {
      threw_mismatch = true;
    }
    CHECK(threw_mismatch);

    FusedAdjointRunnerPool pool({built.compiled}, {built.plan}, 1u);
    FusedAdjointSeedTask task_no_out;
    task_no_out.config = acfg;
    task_no_out.config.collect_outputs = false;
    task_no_out.config.want_grad_subnet_params = true;

    FusedAdjointEvalResult pool_res;
    pool.eval_shared_targets({task_no_out}, targets, true, nullptr, pool_res);
    const FusedAdjointEvalResult direct_res = run_fused_adjoint_targets(
        built.compiled, built.plan, {task_no_out}, targets, true);

    CHECK(pool_res.seed_results.size() == 1u);
    CHECK(pool_res.seed_results[0].outputs.empty());
    CHECK(direct_res.seed_results[0].outputs.empty());
    CHECK_NEAR(pool_res.seed_results[0].loss, direct_res.seed_results[0].loss,
               1e-12);
    CHECK_NEAR(pool_res.seed_results[0].loss, pool_res.per_seed_losses[0],
               1e-12);
    CHECK(pool_res.seed_results[0].loss > 0.0);

    // collect_outputs = true retains outputs cleanly
    FusedAdjointSeedTask task_with_out = task_no_out;
    task_with_out.config.collect_outputs = true;
    FusedAdjointEvalResult pool_out_res;
    pool.eval_shared_targets({task_with_out}, targets, true, nullptr,
                             pool_out_res);
    CHECK(!pool_out_res.seed_results[0].outputs.empty());
    CHECK_NEAR(pool_out_res.seed_results[0].loss, pool_res.seed_results[0].loss,
               1e-12);
  }

  // 2) AdjointRunner mid-forward throw clears forward_done_ & in_initial_forward_
  {
    AdjointConfig rc = acfg;
    rc.want_grad_subnet_params = true;
    rc.n_steps = 8;
    AdjointRunner runner(built.compiled, built.plan, rc);

    bool threw_sig = false;
    try {
      (void)runner.forward([&]() { throw std::runtime_error("abort_fwd"); });
    } catch (const std::runtime_error &) {
      threw_sig = true;
    }
    CHECK(threw_sig);

    bool threw_bwd = false;
    try {
      (void)runner.backward_from_forward();
    } catch (const std::logic_error &) {
      threw_bwd = true;
    }
    CHECK(threw_bwd);

    // Subsequent forward() + backward_from_forward() must succeed cleanly
    const auto fwd_ok = runner.forward();
    CHECK(fwd_ok.outputs.size() == 1u);
    const std::vector<float> cot(
        static_cast<size_t>(fwd_ok.outputs[0].n_emit) *
            static_cast<size_t>(fwd_ok.outputs[0].n_voi) *
            static_cast<size_t>(fwd_ok.outputs[0].n_space) *
            static_cast<size_t>(fwd_ok.outputs[0].n_modes),
        1.0f);
    const auto bwd_ok = runner.backward_from_forward({}, {cot});
    CHECK(bwd_ok.grad_subnet_params.size() == 1u);
    CHECK(std::isfinite(bwd_ok.grad_subnet_params[0][0]));
  }

  // 3) CppShootingPosterior validation (subnet_state_sizes, param_slots, active_dim, null u_batch)
  {
    CppFitSlotSpec s_gamma;
    s_gamma.kind = CppFitSlotKind::SubnetParam;
    s_gamma.sub_idx = 0;
    s_gamma.node_idx = -1;
    s_gamma.z_start = 0;
    s_gamma.z_stop = 1;
    s_gamma.bijectors = {BijectorSpec{BijectorKind::Identity, 0.0, 0.0, 1.0}};

    auto make_base_shoot_cfg = [&]() {
      CppShootingPosteriorConfig scfg;
      scfg.base_config = acfg;
      scfg.window_nets = {built.compiled};
      scfg.window_plans = {built.plan};
      scfg.window_targets = {targets};
      scfg.param_slots = {s_gamma};
      scfg.param_theta_dim = 1;
      scfg.n_windows = 1;
      scfg.state_flat_dim = 2;
      scfg.subnet_state_sizes = {2};
      return scfg;
    };

    // Malformed subnet_state_sizes length or value
    {
      auto bad = make_base_shoot_cfg();
      bad.subnet_state_sizes = {2, 2};
      bool threw = false;
      try {
        CppShootingPosterior p(bad);
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      CHECK(threw);
    }
    {
      auto bad = make_base_shoot_cfg();
      bad.subnet_state_sizes = {99};
      bad.state_flat_dim = 99;
      bool threw = false;
      try {
        CppShootingPosterior p(bad);
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      CHECK(threw);
    }
    // Invalid param_slot sub_idx
    {
      auto bad = make_base_shoot_cfg();
      bad.param_slots[0].sub_idx = 5;
      bool threw = false;
      try {
        CppShootingPosterior p(bad);
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      CHECK(threw);
    }
    // active_dim == 0 (freeze_x0=true, n_windows=1, param_theta_dim=0, no slots)
    {
      auto bad = make_base_shoot_cfg();
      bad.param_slots.clear();
      bad.param_theta_dim = 0;
      bad.freeze_x0 = true;
      bad.frozen_x0_win0 = {1.0, -0.5};
      bool threw = false;
      try {
        CppShootingPosterior p(bad);
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      CHECK(threw);
    }
    // Valid CppShootingPosterior rejects null u_batch and evaluates finite log_prob_and_grad
    {
      auto ok = make_base_shoot_cfg();
      CppShootingPosterior post(ok);
      CHECK(post.dim() == 3);
      bool threw_null = false;
      try {
        (void)post.u_batch_to_theta(nullptr, 1);
      } catch (const std::invalid_argument &) {
        threw_null = true;
      }
      CHECK(threw_null);

      const double u_pt[3] = {-0.35, 1.0, -0.5};
      double lp = 0.0;
      double grad[3]{};
      CHECK(post.eval_log_prob_and_grad(u_pt, lp, grad));
      CHECK(std::isfinite(lp));
      for (double g : grad) CHECK(std::isfinite(g));
    }
  }
}

TEST(group2_rsfhn_heterogeneous_override_rejected) {
  using namespace tvb::ir;
  const ModelInfo *rsfhn = ModelRegistry::instance().find_by_name(
      "ReducedSetFitzHughNagumo");
  CHECK(rsfhn != nullptr);
  NetworkSpec ns;
  SubnetSpec sn;
  sn.name = "rs";
  sn.model_name = "ReducedSetFitzHughNagumo";
  sn.n_nodes = 2;
  sn.n_modes = 3;
  sn.dt = 0.05;
  sn.integrator = IntegratorKind::Euler;
  sn.params = rsfhn->default_params;
  ns.subnets.push_back(std::move(sn));
  auto net = compile_network(ns);

  MonitorSpec ms;
  ms.kind = MonitorKind::Raw;
  ms.scope = MonitorScope::Global;
  ms.subnet_idx = 0;
  ms.period = 0.05;
  auto plan = plan_monitors(net, {ms});

  AdjointConfig cfg;
  cfg.n_steps = 2;
  cfg.segment_length = 2;
  cfg.max_checkpoints = 2;
  cfg.initial_states = {std::vector<float>(4u * 2u * 3u, 0.1f)};
  DerivedRecomputeSpec dr;
  dr.subnet_idx = 0;
  dr.nu = 1500;
  dr.nv = 1500;
  cfg.derived_recompute = {dr};
  SweepOverrideSpec ov;
  ov.target = OverrideTarget::SubnetParam;
  ov.index = 0;
  ov.param_idx = 7;  // mu
  ov.node_idx = 1;   // node 1 only -> heterogeneous
  ov.values = {0.25f};
  cfg.overrides = {ov};

  bool threw = false;
  try {
    AdjointRunner ar(net, plan, cfg);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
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
  std::cout << passed << "/" << registry().size() << " workflow tests passed\n";
  return (g_failures == 0) ? 0 : 1;
}
