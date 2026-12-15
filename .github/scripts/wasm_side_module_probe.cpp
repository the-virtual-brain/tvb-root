#include <emscripten.h>
#include <vector>
#include "src/tvb_compiled_network.hpp"
#include "src/tvb_model_registry.hpp"
#include "src/tvb_monitor_plan.hpp"
#include "src/tvb_runner.hpp"
#include "src/tvb_sweep.hpp"

extern "C" EMSCRIPTEN_KEEPALIVE int tvb_wasm_side_smoke(void) {
  using namespace tvb::ir;
  const auto models = ModelRegistry::instance().list_models();
  if (models.size() < 30u) return -1;

  SubnetSpec sn;
  sn.name = "mpr";
  sn.model_name = "MontbrioPazoRoxin";
  sn.n_nodes = 2;
  sn.n_modes = 1;
  sn.dt = 0.01;
  sn.integrator = IntegratorKind::Heun;
  sn.params = {1.0f, 1.0f, -5.0f, 15.0f, 0.0f, 0.5f, 0.5f,
               1.0f, 1.0f, -5.0f, 15.0f, 0.0f, 0.5f, 0.5f};

  NetworkSpec ns;
  ns.subnets.push_back(sn);
  ns.coupling_schedule = CouplingStageMode::OncePerStep;
  ns.profile = ScientificProfile::ClassicCompat;
  auto compiled = compile_network(ns);

  MonitorSpec ms;
  ms.kind = MonitorKind::Raw;
  ms.scope = MonitorScope::Local;
  ms.subnet_idx = 0;
  auto plan = plan_monitors(compiled, {ms});

  std::vector<float> x0 = {0.25f, 0.4f, -0.8f, -0.4f};
  IrRunner runner(compiled, plan);
  runner.set_initial_state(0, x0.data(), x0.size());
  auto outs = runner.run(4);
  if (outs.size() != 1u || outs[0].n_emit != 4) return -2;

  SweepConfig cfg;
  cfg.n_sweep = 4;
  cfg.width = 4;
  cfg.n_threads = 1;
  cfg.n_steps = 4;
  cfg.retain_traces = true;
  cfg.initial_states = {x0};
  SweepRunner sw(compiled, plan, cfg);
  const SweepResult &sres = sw.run();
  if (sres.n_completed != 4 || sres.monitor_outputs.empty()) return -3;
  return static_cast<int>(models.size());
}
