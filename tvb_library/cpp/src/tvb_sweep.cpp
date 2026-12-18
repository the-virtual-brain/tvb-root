// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under the
// terms of the GNU General Public License as published by the Free Software Foundation,
// either version 3 of the License, or (at your option) any later version.
// This program is distributed in the hope that it will be useful, but WITHOUT ANY
// WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
// PARTICULAR PURPOSE.  See the GNU General Public License for more details.
// You should have received a copy of the GNU General Public License along with this
// program.  If not, see <http://www.gnu.org/licenses/>.
//
// CITATION:
// When using The Virtual Brain for scientific publications, please cite it as explained here:
// https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

#include "tvb/sim/tvb_sweep.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tvb/core/tvb_abi.hpp"
#include "tvb/core/tvb_enums.hpp"
#include "tvb/core/tvb_rng.hpp"
#include "tvb/models/tvb_model_registry.hpp"
#include "tvb/sim/tvb_compiled_network.hpp"
#include "tvb/sim/tvb_features.hpp"
#include "tvb/sim/tvb_gpu_device.hpp"
#include "tvb/sim/tvb_monitor_engines.hpp"
#include "tvb/sim/tvb_monitor_plan.hpp"
#include "tvb/sim/tvb_sweep_metal.hpp"
#include "tvb/sim/tvb_sweep_types.hpp"
#include "tvb/sim/tvb_sweep_vulkan.hpp"
#include "tvb/sim/tvb_sweep_webgpu.hpp"

#include "tvb_sweep_internal.hpp"

namespace tvb::ir {

namespace sweep_detail {

static void validate_sweep_config_basic(const SweepConfig &cfg) {
  if (cfg.n_sweep <= 0) {
    throw std::invalid_argument("SweepRunner: n_sweep must be > 0");
  }
  if (cfg.width != 1 && cfg.width != 4 && cfg.width != 8 && cfg.width != 16) {
    throw std::invalid_argument(
        "SweepRunner: width must be one of {1, 4, 8, 16}");
  }
  if (cfg.n_steps < 0) {
    throw std::invalid_argument("SweepRunner: n_steps must be >= 0");
  }
  if (cfg.n_threads < 0) {
    throw std::invalid_argument("SweepRunner: n_threads must be >= 0");
  }
  if (cfg.worker_scratch_budget_bytes == 0u) {
    throw std::invalid_argument(
        "SweepRunner: worker_scratch_budget_bytes must be > 0");
  }
  if (!cfg.row_seeds.empty() &&
      cfg.row_seeds.size() != static_cast<size_t>(cfg.n_sweep)) {
    throw std::invalid_argument(
        "SweepRunner: row_seeds length must equal n_sweep");
  }
}

static ResolvedSweepDevice resolve_sweep_execution_device(
    const CompiledNetwork &net, const SweepConfig &cfg,
    tvb::gpu::GpuContext &gpu_ctx) {
  const std::string norm_dev = gpu_detail::trim_lower_ascii(cfg.device);
  if (norm_dev == "cpu" || norm_dev == "cpu-openmp" ||
      (norm_dev.empty() && cfg.device_explicit)) {
    ResolvedSweepDevice rd;
    rd.device = SweepDeviceInfo{};
    rd.force_ds64 = false;
    rd.use_ds64 = false;
    rd.device_explicit = true;
    rd.should_warn_gpu_available = false;
    return rd;
  }

  auto ensure_neural_ode_label = [&](bool &ok, std::string &reason,
                                     const char *backend_name) {
    for (const auto &sn : net.subnets) {
      if (sn.has_neural_ode) {
        ok = false;
        if (reason.find("NeuralODE") == std::string::npos) {
          const size_t pos = reason.find("neural ODE");
          if (pos != std::string::npos) {
            reason.replace(pos, 10u, "NeuralODE");
          } else {
            reason = "subnet '" + sn.name +
                     "' uses a NeuralODE (not supported on " +
                     std::string(backend_name) + " GPU sweep)";
          }
        }
        break;
      }
    }
  };

  SweepBackendSupport sup;
  sup.vulkan_supported =
      vulkan_supports_sweep(net, cfg, gpu_ctx, &sup.vulkan_reason);
  ensure_neural_ode_label(sup.vulkan_supported, sup.vulkan_reason, "Vulkan");
  sup.vulkan_probe_diag = gpu_detail::cached_vulkan_probe(gpu_ctx)->diagnostic;

  sup.metal_supported =
      metal::metal_supports_sweep(net, cfg, gpu_ctx, &sup.metal_reason);
  ensure_neural_ode_label(sup.metal_supported, sup.metal_reason, "Metal");

  sup.webgpu_supported =
      webgpu::webgpu_supports_sweep(net, cfg, &sup.webgpu_reason);
  ensure_neural_ode_label(sup.webgpu_supported, sup.webgpu_reason, "WebGPU");
  const auto wg_devs = webgpu::enumerate_webgpu_devices();
  for (const auto &wd : wg_devs) {
    if (!wd.diagnostic.empty()) {
      sup.webgpu_probe_diag = wd.diagnostic;
      break;
    }
  }
  if (sup.webgpu_probe_diag.empty()) {
    sup.webgpu_probe_diag = webgpu::probe_webgpu_diagnostic();
  }

  return resolve_sweep_device_from_list(available_sweep_devices(gpu_ctx),
                                        cfg.device, cfg.device_explicit, sup);
}

static void init_precomputed_subnet_metadata(const CompiledNetwork &net,
                                             const MonitorPlan &plan,
                                             SweepPrecomputed &pre) {
  const size_t n_sn = net.subnets.size();
  const size_t n_proj = net.projections.size();
  const size_t n_mon = plan.monitors.size();
  const auto &reg = ModelRegistry::instance();

  pre.subnet_derived_size.assign(n_sn, 0);
  pre.subnet_has_derived.assign(n_sn, 0u);
  pre.subnet_noise_active.assign(n_sn, 0u);
  pre.subnet_has_nsig_ov.assign(n_sn, 0u);
  pre.subnet_eff_rng_kind.resize(n_sn);
  pre.subnet_param_ovs.resize(n_sn);
  pre.subnet_stim_ovs.resize(n_sn);
  pre.subnet_derived_ovs.resize(n_sn);
  pre.subnet_nsig_ovs.resize(n_sn);
  pre.subnet_noise_scale_ovs.resize(n_sn);
  pre.proj_param_ovs.resize(n_proj);
  pre.proj_scale_ovs.resize(n_proj);
  pre.proj_cv_ovs.assign(n_proj, {});
  pre.mon_obsnoise_scale_ovs.resize(n_mon);
  pre.eff_H_cap.resize(n_sn);

  for (size_t s = 0; s < n_sn; ++s) {
    const CompiledSubnet &sn = net.subnets[s];
    pre.eff_H_cap[s] = sn.H_cap;
    pre.subnet_eff_rng_kind[s] = sn.noise.rng_kind;
    pre.subnet_noise_active[s] =
        (detail::is_stochastic_integrator(sn.integrator) &&
         sn.noise.kind != NoiseKind::None &&
         sn.noise.rng_kind != RngKind::None)
            ? uint8_t{1u}
            : uint8_t{0u};
    if (!sn.derived_data.empty()) {
      pre.subnet_derived_size[s] = static_cast<int>(sn.derived_data.size());
      pre.subnet_has_derived[s] = 1u;
    } else if (sn.derived_size > 0) {
      pre.subnet_derived_size[s] = sn.derived_size;
    } else if (sn.custom_kernel == nullptr && !sn.has_neural_ode) {
      const ModelInfo *mi = reg.find_by_id(sn.model_id);
      if (mi != nullptr && mi->derived_size > 0) {
        pre.subnet_derived_size[s] = mi->derived_size;
      }
    }
  }
}

static void validate_and_bucket_overrides(const CompiledNetwork &net,
                                          const MonitorPlan &plan,
                                          const SweepConfig &cfg,
                                          SweepPrecomputed &pre) {
  const size_t n_sn = net.subnets.size();
  const size_t n_proj = net.projections.size();
  const size_t n_mon = plan.monitors.size();

  for (size_t oi = 0; oi < cfg.overrides.size(); ++oi) {
    const SweepOverrideSpec &ov = cfg.overrides[oi];
    if (!valid_override_target(ov.target)) {
      throw std::invalid_argument("SweepRunner: invalid OverrideTarget");
    }
    for (float v : ov.values) {
      if (!std::isfinite(v)) {
        throw std::invalid_argument(
            "SweepRunner: override values must be finite");
      }
    }

    switch (ov.target) {
      case OverrideTarget::SubnetParam: {
        if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_sn) {
          throw std::out_of_range(
              "SweepRunner: SubnetParam subnet index out of range");
        }
        const CompiledSubnet &sn = net.subnets[static_cast<size_t>(ov.index)];
        if (ov.param_idx < 0 || ov.param_idx >= sn.n_parm) {
          throw std::out_of_range(
              "SweepRunner: SubnetParam param_idx out of range");
        }
        if (ov.node_idx != -1 &&
            (ov.node_idx < 0 || ov.node_idx >= sn.n_nodes)) {
          throw std::out_of_range(
              "SweepRunner: SubnetParam node_idx out of range");
        }
        if (ov.values.size() != static_cast<size_t>(cfg.n_sweep)) {
          throw std::invalid_argument(
              "SweepRunner: SubnetParam values length must equal n_sweep");
        }
        pre.subnet_param_ovs[static_cast<size_t>(ov.index)].push_back(oi);
        break;
      }
      case OverrideTarget::CouplingParam: {
        if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_proj) {
          throw std::out_of_range(
              "SweepRunner: CouplingParam projection index out of range");
        }
        const CompiledProjection &p =
            net.projections[static_cast<size_t>(ov.index)];
        if (ov.param_idx < 0 ||
            static_cast<size_t>(ov.param_idx) >= p.coupling_params.size()) {
          throw std::out_of_range(
              "SweepRunner: CouplingParam param_idx out of range");
        }
        if (ov.values.size() != static_cast<size_t>(cfg.n_sweep)) {
          throw std::invalid_argument(
              "SweepRunner: CouplingParam values length must equal n_sweep");
        }
        pre.proj_param_ovs[static_cast<size_t>(ov.index)].push_back(oi);
        break;
      }
      case OverrideTarget::CouplingScale: {
        if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_proj) {
          throw std::out_of_range(
              "SweepRunner: CouplingScale projection index out of range");
        }
        if (ov.values.size() != static_cast<size_t>(cfg.n_sweep)) {
          throw std::invalid_argument(
              "SweepRunner: CouplingScale values length must equal n_sweep");
        }
        pre.proj_scale_ovs[static_cast<size_t>(ov.index)].push_back(oi);
        break;
      }
      case OverrideTarget::StimScale: {
        if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_sn) {
          throw std::out_of_range(
              "SweepRunner: StimScale subnet index out of range");
        }
        const CompiledSubnet &sn = net.subnets[static_cast<size_t>(ov.index)];
        if (ov.stim_idx < 0 ||
            static_cast<size_t>(ov.stim_idx) >= sn.stimuli.size()) {
          throw std::out_of_range(
              "SweepRunner: StimScale stim_idx out of range");
        }
        if (ov.values.size() != static_cast<size_t>(cfg.n_sweep)) {
          throw std::invalid_argument(
              "SweepRunner: StimScale values length must equal n_sweep");
        }
        pre.subnet_stim_ovs[static_cast<size_t>(ov.index)].push_back(oi);
        break;
      }
      case OverrideTarget::DerivedData: {
        if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_sn) {
          throw std::out_of_range(
              "SweepRunner: DerivedData subnet index out of range");
        }
        const size_t si = static_cast<size_t>(ov.index);
        const int dsz = pre.subnet_derived_size[si];
        if (dsz <= 0) {
          throw std::invalid_argument(
              "SweepRunner: DerivedData override requires model with derived_size > 0");
        }
        const size_t expected = detail::checked_mul(
            static_cast<size_t>(cfg.n_sweep), static_cast<size_t>(dsz),
            "SweepRunner: DerivedData values size");
        if (ov.values.size() != expected) {
          throw std::invalid_argument(
              "SweepRunner: DerivedData values length must equal n_sweep * derived_size");
        }
        pre.subnet_has_derived[si] = 1u;
        pre.subnet_derived_ovs[si].push_back(oi);
        break;
      }
      case OverrideTarget::ProjectionCv: {
        if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_proj) {
          throw std::out_of_range(
              "SweepRunner: ProjectionCv projection index out of range");
        }
        const CompiledProjection &p =
            net.projections[static_cast<size_t>(ov.index)];
        if (p.lengths.size() != p.weights.size()) {
          throw std::invalid_argument(
              "SweepRunner: ProjectionCv override requires projection lengths of size nnz");
        }
        if (ov.values.size() != static_cast<size_t>(cfg.n_sweep)) {
          throw std::invalid_argument(
              "SweepRunner: ProjectionCv values length must equal n_sweep");
        }
        float min_cv = std::numeric_limits<float>::infinity();
        for (float v : ov.values) {
          if (!std::isfinite(v) || v <= 0.0f) {
            throw std::invalid_argument(
                "SweepRunner: ProjectionCv values must be finite and > 0");
          }
          if (v < min_cv) min_cv = v;
        }
        const size_t src_i = static_cast<size_t>(p.src_subnet);
        const CompiledSubnet &src = net.subnets[src_i];
        float max_len = 0.0f;
        for (float lv : p.lengths) {
          if (lv > max_len) max_len = lv;
        }
        if (max_len > 0.0f && src.dt > 0.0 && std::isfinite(min_cv)) {
          const double tau_max = static_cast<double>(max_len) /
                                 (static_cast<double>(min_cv) * src.dt);
          const int margin = (p.delay_interp == DelayInterp::CubicHermite)
                                 ? 2
                                 : (p.delay_interp == DelayInterp::Linear ? 1 : 0);
          if (!std::isfinite(tau_max) || tau_max < 0.0 ||
              tau_max >= static_cast<double>(kMaxHorizon - margin)) {
            throw std::invalid_argument(
                "SweepRunner: ProjectionCv delay exceeds maximum allowed");
          }
          const uint64_t req_horizon = static_cast<uint64_t>(std::max<int64_t>(
              1, static_cast<int64_t>(std::ceil(tau_max)) + margin + 1));
          if (req_horizon >= static_cast<uint64_t>(kMaxHorizon)) {
            throw std::invalid_argument(
                "SweepRunner: ProjectionCv delay exceeds maximum allowed");
          }
          const uint32_t req_h_cap = detail::next_pow2_u32(req_horizon + 2u);
          if (req_h_cap > pre.eff_H_cap[src_i]) {
            pre.eff_H_cap[src_i] = req_h_cap;
          }
        }
        pre.proj_cv_ovs[static_cast<size_t>(ov.index)].push_back(oi);
        break;
      }
      case OverrideTarget::SubnetNsig: {
        if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_sn) {
          throw std::out_of_range(
              "SweepRunner: SubnetNsig subnet index out of range");
        }
        const size_t si = static_cast<size_t>(ov.index);
        const CompiledSubnet &sn = net.subnets[si];
        if (!detail::is_stochastic_integrator(sn.integrator) ||
            sn.noise.kind == NoiseKind::None) {
          throw std::invalid_argument(
              "SweepRunner: SubnetNsig requires a stochastic integrator "
              "with NoiseKind != None");
        }
        if (ov.param_idx < -1 || ov.param_idx >= sn.n_svar) {
          throw std::out_of_range(
              "SweepRunner: SubnetNsig param_idx out of range");
        }
        if (ov.node_idx < -1 || ov.node_idx >= sn.n_nodes) {
          throw std::out_of_range(
              "SweepRunner: SubnetNsig node_idx out of range");
        }
        if (ov.values.size() != static_cast<size_t>(cfg.n_sweep)) {
          throw std::invalid_argument(
              "SweepRunner: SubnetNsig values length must equal n_sweep");
        }
        for (float v : ov.values) {
          if (v < 0.0f) {
            throw std::invalid_argument(
                "SweepRunner: SubnetNsig values must be >= 0");
          }
        }
        pre.subnet_has_nsig_ov[si] = 1u;
        pre.subnet_noise_active[si] = 1u;
        if (pre.subnet_eff_rng_kind[si] == RngKind::None) {
          pre.subnet_eff_rng_kind[si] = RngKind::Philox4x32;
        }
        pre.subnet_nsig_ovs[si].push_back(oi);
        break;
      }
      case OverrideTarget::SubnetNoiseScale: {
        if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_sn) {
          throw std::out_of_range(
              "SweepRunner: SubnetNoiseScale subnet index out of range");
        }
        const size_t si = static_cast<size_t>(ov.index);
        const CompiledSubnet &sn = net.subnets[si];
        if (!detail::is_stochastic_integrator(sn.integrator) ||
            sn.noise.kind == NoiseKind::None) {
          throw std::invalid_argument(
              "SweepRunner: SubnetNoiseScale requires a stochastic integrator "
              "with NoiseKind != None");
        }
        if (ov.values.size() != static_cast<size_t>(cfg.n_sweep)) {
          throw std::invalid_argument(
              "SweepRunner: SubnetNoiseScale values length must equal n_sweep");
        }
        for (float v : ov.values) {
          if (v < 0.0f) {
            throw std::invalid_argument(
                "SweepRunner: SubnetNoiseScale values must be >= 0");
          }
        }
        pre.subnet_noise_active[si] = 1u;
        if (pre.subnet_eff_rng_kind[si] == RngKind::None) {
          pre.subnet_eff_rng_kind[si] = RngKind::Philox4x32;
        }
        pre.subnet_noise_scale_ovs[si].push_back(oi);
        break;
      }
      case OverrideTarget::MonitorObsNoiseScale: {
        if (ov.index < 0 || static_cast<size_t>(ov.index) >= n_mon) {
          throw std::out_of_range(
              "SweepRunner: MonitorObsNoiseScale monitor index out of range");
        }
        const size_t mi = static_cast<size_t>(ov.index);
        const CompiledMonitor &cm = plan.monitors[mi];
        if (!detail::is_projection_monitor(cm.kind) ||
            cm.obsnoise.kind == NoiseKind::None) {
          throw std::invalid_argument(
              "SweepRunner: MonitorObsNoiseScale requires a projection "
              "monitor with obsnoise");
        }
        if (ov.values.size() != static_cast<size_t>(cfg.n_sweep)) {
          throw std::invalid_argument(
              "SweepRunner: MonitorObsNoiseScale values length must equal n_sweep");
        }
        for (float v : ov.values) {
          if (v < 0.0f) {
            throw std::invalid_argument(
                "SweepRunner: MonitorObsNoiseScale values must be >= 0");
          }
        }
        pre.mon_obsnoise_scale_ovs[mi].push_back(oi);
        break;
      }
    }
  }
}

static void validate_initial_states_and_monitors(const CompiledNetwork &net,
                                                 const MonitorPlan &plan,
                                                 const SweepConfig &cfg,
                                                 SweepPrecomputed &pre) {
  const size_t n_sn = net.subnets.size();
  if (!cfg.initial_states.empty()) {
    if (cfg.initial_states.size() != n_sn) {
      throw std::invalid_argument(
          "SweepRunner: initial_states length must equal n_subnets");
    }
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net.subnets[s];
      const size_t state_sz = static_cast<size_t>(sn.n_svar) *
                              static_cast<size_t>(sn.n_nodes) *
                              static_cast<size_t>(sn.n_modes);
      const size_t per_row_sz = detail::checked_mul(
          static_cast<size_t>(cfg.n_sweep), state_sz,
          "SweepRunner: initial_states per-row size");
      const size_t got = cfg.initial_states[s].size();
      if (got != 0u && got != state_sz && got != per_row_sz) {
        throw std::invalid_argument(
            "SweepRunner: initial_states[s] size must be 0, state_size, or n_sweep * state_size");
      }
    }
  }

  const size_t n_mon = plan.monitors.size();
  pre.mon_n_emit.resize(n_mon, 0);
  pre.mon_times.resize(n_mon);
  pre.mon_to_feat_slots.assign(n_mon, {});
  pre.has_pre_step_afferent_mon = false;
  pre.has_post_step_afferent_mon = false;

  for (size_t m = 0; m < n_mon; ++m) {
    const CompiledMonitor &cm = plan.monitors[m];
    if (detail::is_afferent_monitor(cm.kind)) {
      if (cm.post_step) {
        pre.has_post_step_afferent_mon = true;
      } else {
        pre.has_pre_step_afferent_mon = true;
      }
    }
    pre.mon_n_emit[m] = precompute_monitor_schedule(cm, cfg.n_steps,
                                                    pre.mon_times[m]);
  }
}

static void compute_fastpath_eligibility(const CompiledNetwork &net,
                                         SweepPrecomputed &pre) {
  const size_t n_sn = net.subnets.size();
  const size_t n_proj = net.projections.size();
  const char *dfp = std::getenv("TVB_SWEEP_DISABLE_FASTPATH");
  pre.disable_fastpath = (dfp != nullptr && std::strcmp(dfp, "1") == 0);

  bool all_sn_k1_node_nostim = true;
  for (size_t s = 0; s < n_sn; ++s) {
    const CompiledSubnet &sn = net.subnets[s];
    if (sn.K != 1u || sn.hist_space != SpaceKind::Node) {
      all_sn_k1_node_nostim = false;
      break;
    }
    for (const CompiledStim &st : sn.stimuli) {
      if (st.target == StimTarget::CouplingSlot && !st.target_indices.empty()) {
        all_sn_k1_node_nostim = false;
        break;
      }
    }
    if (!all_sn_k1_node_nostim) break;
  }

  pre.proj_can_2step.assign(n_proj, 0u);
  bool all_proj_2step = true;
  for (size_t pi = 0; pi < n_proj; ++pi) {
    const CompiledProjection &p = net.projections[pi];
    const bool min_d_ge1 = std::all_of(
        p.idelays.begin(), p.idelays.end(), [](int32_t d) { return d >= 1; });
    const bool ok = !pre.disable_fastpath && all_sn_k1_node_nostim &&
                    !p.has_pre &&
                    p.coupling_kind != CouplingKind::PreSigmoidalMosaicDynamic &&
                    p.coupling_kind != CouplingKind::PreSigmoidalClassicDynamic &&
                    p.delay_interp == DelayInterp::Nearest &&
                    pre.proj_cv_ovs[pi].empty() && min_d_ge1;
    pre.proj_can_2step[pi] = ok ? 1u : 0u;
    if (!ok) all_proj_2step = false;
  }
  pre.net_can_2step_csr =
      !pre.disable_fastpath &&
      (net.coupling_schedule == CouplingStageMode::OncePerStep) &&
      !pre.has_pre_step_afferent_mon && !pre.has_post_step_afferent_mon &&
      all_sn_k1_node_nostim && all_proj_2step;

  pre.subnet_can_fused_heun.assign(n_sn, 0u);
  for (size_t s = 0; s < n_sn; ++s) {
    const CompiledSubnet &sn = net.subnets[s];
    const bool is_target_model =
        (sn.substep_policy != SubstepPolicy::None || sn.model_id == 0);
    const bool heun_ok = (sn.integrator == IntegratorKind::Heun) ||
                         (sn.integrator == IntegratorKind::HeunStochastic &&
                          sn.noise.kind != NoiseKind::Multiplicative);
    const bool ok = !pre.disable_fastpath && is_target_model &&
                    !sn.has_neural_ode && sn.custom_kernel == nullptr &&
                    sn.expr_program == nullptr &&
                    pre.subnet_has_derived[s] == 0u && sn.K == 1u &&
                    sn.n_modes == 1 && sn.n_svar > 0 && sn.n_svar <= 5 &&
                    sn.n_cvar > 0 && sn.n_cvar <= 2 &&
                    sn.all_svars_integrated && !sn.has_local_coupling &&
                    sn.stimuli.empty() && sn.hist_space == SpaceKind::Node &&
                    heun_ok && !sn.effective_compensated_f32;
    pre.subnet_can_fused_heun[s] = ok ? 1u : 0u;
  }
}

static void plan_sweep_features(
    const MonitorPlan &plan, SweepConfig &cfg, SweepPrecomputed &pre,
    std::vector<std::vector<double>> &planned_mon_freqs) {
  const size_t n_mon = plan.monitors.size();
  pre.unique_feature_names.clear();
  pre.feature_monitor_indices.clear();
  pre.feat_mon_n_freq.clear();
  pre.feat_mon_n_welch_sel.clear();
  pre.feat_mon_n_space_eff.clear();
  pre.feat_mon_stft_shapes.clear();
  pre.feat_mon_stft_n_f_tok.clear();
  pre.win_start_ms.clear();
  pre.win_end_ms.clear();
  pre.n_windows = 1;
  pre.has_windows = false;
  pre.has_tier1 = false;
  pre.has_t1_stats = false;
  pre.has_peaks = false;
  pre.has_fc = false;
  pre.has_fcd = false;
  pre.has_kura = false;
  pre.has_order = false;
  pre.needs_tier2 = false;
  pre.has_welch = false;
  pre.has_welch_psd = false;
  pre.has_coh = false;
  pre.has_psd_raw = false;
  pre.has_stft = false;
  pre.max_t1_components = 1;
  pre.n_freq = 0;

  if (cfg.feature_names.empty()) {
    if (cfg.feature_t_start < 0 ||
        (cfg.feature_t_end >= 0 && cfg.feature_t_end < cfg.feature_t_start)) {
      throw std::invalid_argument(
          "SweepRunner: invalid feature_t_start/feature_t_end");
    }
    return;
  }

  if (!cfg.feature_monitor_indices.empty()) {
    pre.feature_monitor_indices = cfg.feature_monitor_indices;
    cfg.feature_monitor_idx = pre.feature_monitor_indices[0];
  } else {
    pre.feature_monitor_indices.push_back(cfg.feature_monitor_idx);
  }
  for (size_t slot = 0; slot < pre.feature_monitor_indices.size(); ++slot) {
    const int fmi = pre.feature_monitor_indices[slot];
    if (fmi < 0 || static_cast<size_t>(fmi) >= n_mon) {
      throw std::out_of_range("SweepRunner: feature_monitor_idx out of range");
    }
    pre.mon_to_feat_slots[static_cast<size_t>(fmi)].push_back(slot);
  }

  if (cfg.feature_params.order < 0) {
    throw std::invalid_argument(
        "SweepRunner: feature_params.order must be >= 0");
  }
  if (cfg.feature_params.has_band &&
      (!std::isfinite(cfg.feature_params.lo) ||
       !std::isfinite(cfg.feature_params.hi))) {
    throw std::invalid_argument(
        "SweepRunner: feature_params band lo/hi must be finite");
  }
  tvb::validate_feature_params(cfg.feature_params);

  pre.has_windows = !cfg.feature_params.windows_ms.empty();
  pre.n_windows =
      pre.has_windows ? static_cast<int>(cfg.feature_params.windows_ms.size())
                      : 1;
  for (int wi = 0; wi < pre.n_windows; ++wi) {
    const double w0 =
        pre.has_windows
            ? std::max(cfg.feature_params.burn_in_ms,
                       cfg.feature_params.windows_ms[static_cast<size_t>(wi)].first)
            : cfg.feature_params.burn_in_ms;
    const double w1 =
        pre.has_windows
            ? cfg.feature_params.windows_ms[static_cast<size_t>(wi)].second
            : std::numeric_limits<double>::infinity();
    pre.win_start_ms.push_back(w0);
    pre.win_end_ms.push_back(w1);
  }

  for (const std::string &fn : cfg.feature_names) {
    if (!is_known_feature(fn)) {
      throw std::invalid_argument("SweepRunner: unknown feature '" + fn + "'");
    }
    if (fn == "moments" && cfg.feature_params.order > 4) {
      throw std::invalid_argument("SweepRunner: moments order must be <= 4");
    }
    if (fn == "spectrum_moments" && cfg.feature_params.order > 64) {
      throw std::invalid_argument(
          "SweepRunner: spectrum_moments order must be <= 64");
    }
    if (fn == "entropy" && cfg.feature_params.bins <= 0) {
      throw std::invalid_argument("SweepRunner: entropy bins must be > 0");
    }
    if (tvb::OnlineFeatureAccum<1>::is_online_feature(fn)) {
      pre.has_t1_stats = true;
      pre.has_tier1 = true;
      const int nc = tvb::OnlineFeatureAccum<1>::feature_components(
          fn, cfg.feature_params.order);
      if (nc > pre.max_t1_components) pre.max_t1_components = nc;
    }
    if (tvb::detail::is_peak_feature(fn)) {
      pre.has_peaks = true;
      pre.has_tier1 = true;
    }
    if (tvb::detail::is_fc_feature(fn)) {
      pre.has_fc = true;
      pre.has_tier1 = true;
      if (fn == "fc_summary" && 5 > pre.max_t1_components) {
        pre.max_t1_components = 5;
      }
    }
    if (tvb::detail::is_order_feature(fn)) pre.has_order = true;
    if (tvb::detail::is_welch_feature(fn) ||
        tvb::detail::is_coherence_feature(fn)) {
      if (!std::isfinite(cfg.feature_params.fs) ||
          cfg.feature_params.fs <= 0.0) {
        throw std::invalid_argument(
            "SweepRunner: spectral features require finite fs > 0");
      }
      pre.has_welch = true;
      if (tvb::detail::is_welch_feature(fn)) pre.has_welch_psd = true;
      if (tvb::detail::is_coherence_feature(fn)) pre.has_coh = true;
    }
    if (fn == "psd_raw") pre.has_psd_raw = true;
    if (fn == "stft_tokens") {
      if (!std::isfinite(cfg.feature_params.fs) ||
          cfg.feature_params.fs <= 0.0) {
        throw std::invalid_argument(
            "SweepRunner: stft_tokens requires finite fs > 0");
      }
      pre.has_stft = true;
    }
    if (fn == "fcd_summary") pre.has_fcd = true;
    if (fn == "kuramoto_sync") pre.has_kura = true;
    if (is_tier2_feature(fn)) pre.needs_tier2 = true;
    if (std::find(pre.unique_feature_names.begin(),
                  pre.unique_feature_names.end(),
                  fn) == pre.unique_feature_names.end()) {
      pre.unique_feature_names.push_back(fn);
    }
  }

  const size_t n_fslots = pre.feature_monitor_indices.size();
  pre.feat_mon_w_start.assign(n_fslots, 0);
  pre.feat_mon_w_end.assign(n_fslots, 0);
  pre.feat_mon_w_len.assign(n_fslots, 0);
  pre.feat_mon_n_freq.assign(n_fslots, 0);
  pre.feat_mon_n_welch_sel.assign(n_fslots, 0);
  pre.feat_mon_n_space_eff.assign(n_fslots, 0);
  pre.feat_mon_stft_shapes.assign(n_fslots, {0, 0});
  pre.feat_mon_stft_n_f_tok.assign(n_fslots, 0);
  planned_mon_freqs.resize(n_fslots);

  for (size_t slot = 0; slot < n_fslots; ++slot) {
    const int fmi = pre.feature_monitor_indices[slot];
    const CompiledMonitor &fm = plan.monitors[static_cast<size_t>(fmi)];
    const int n_emit = pre.mon_n_emit[static_cast<size_t>(fmi)];
    const auto win = resolve_feature_window(n_emit, cfg);
    pre.feat_mon_w_start[slot] = win.first;
    pre.feat_mon_w_end[slot] = win.second;
    pre.feat_mon_w_len[slot] = win.second - win.first;

    tvb::validate_feature_params(cfg.feature_params, fm.n_space);
    const int n_sp_eff =
        tvb::effective_spatial_count(cfg.feature_params, fm.n_space);
    pre.feat_mon_n_space_eff[slot] = n_sp_eff;
    const size_t n_pairs_eff =
        (n_sp_eff >= 2)
            ? (detail::checked_mul(static_cast<size_t>(n_sp_eff),
                                   static_cast<size_t>(n_sp_eff - 1),
                                   "SweepRunner: n_pairs_eff") /
               2u)
            : 0u;
    if (!cfg.feature_params.sc_tril.empty() && n_pairs_eff > 0u &&
        cfg.feature_params.sc_tril.size() != n_pairs_eff &&
        std::find(pre.unique_feature_names.begin(),
                  pre.unique_feature_names.end(),
                  "fc_sc_corr") != pre.unique_feature_names.end()) {
      throw std::invalid_argument(
          "SweepRunner: sc_tril size does not match "
          "n_space * (n_space - 1) / 2");
    }

    const auto &mtimes = pre.mon_times[static_cast<size_t>(fmi)];
    const size_t w_start_sz =
        std::min(static_cast<size_t>(win.first), mtimes.size());
    const size_t w_end_sz =
        std::min(static_cast<size_t>(win.second), mtimes.size());
    std::vector<int> win_counts(static_cast<size_t>(pre.n_windows), 0);
    for (int wi = 0; wi < pre.n_windows; ++wi) {
      int cnt = 0;
      for (size_t ti = w_start_sz; ti < w_end_sz; ++ti) {
        const double tm = mtimes[ti];
        if (tm >= pre.win_start_ms[static_cast<size_t>(wi)] &&
            tm < pre.win_end_ms[static_cast<size_t>(wi)]) {
          ++cnt;
        }
      }
      win_counts[static_cast<size_t>(wi)] = cnt;
    }

    if (pre.has_welch) {
      int max_nf = 0;
      int max_nsel = 0;
      std::vector<double> freqs_w;
      for (int wi = 0; wi < pre.n_windows; ++wi) {
        const int T_w = win_counts[static_cast<size_t>(wi)];
        if (T_w > 0) {
          tvb::detail::WelchPlan wp;
          wp.init(T_w, cfg.feature_params.fs, cfg.feature_params.welch_nperseg,
                  cfg.feature_params.welch_noverlap);
          if (wp.n_freq > max_nf) {
            max_nf = wp.n_freq;
            freqs_w = wp.freqs;
          }
          const auto sel = wp.selected_freq_indices(
              cfg.feature_params.has_band, cfg.feature_params.lo,
              cfg.feature_params.hi);
          if (static_cast<int>(sel.size()) > max_nsel) {
            max_nsel = static_cast<int>(sel.size());
          }
        }
      }
      pre.feat_mon_n_freq[slot] = max_nf;
      pre.feat_mon_n_welch_sel[slot] = max_nsel;
      planned_mon_freqs[slot] = std::move(freqs_w);
    }

    if (pre.has_stft) {
      tvb::detail::StftPlan sp;
      sp.init(cfg.feature_params.stft_win_samples,
              cfg.feature_params.stft_hop_samples, cfg.feature_params.fs,
              cfg.feature_params.stft_f_max_hz);
      int max_tok = 0;
      for (int wi = 0; wi < pre.n_windows; ++wi) {
        const int nt = sp.num_tokens(win_counts[static_cast<size_t>(wi)]);
        if (nt > max_tok) max_tok = nt;
      }
      const size_t d_tok_sz = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(std::max(0, fm.n_voi)),
                              static_cast<size_t>(std::max(0, n_sp_eff)),
                              "SweepRunner: stft d_tok"),
          detail::checked_mul(static_cast<size_t>(std::max(0, fm.n_out_modes)),
                              static_cast<size_t>(std::max(0, sp.n_f_tok)),
                              "SweepRunner: stft d_tok"),
          "SweepRunner: stft d_tok");
      if (d_tok_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("SweepRunner: stft d_tok exceeds INT_MAX");
      }
      pre.feat_mon_stft_shapes[slot] = {max_tok, static_cast<int>(d_tok_sz)};
      pre.feat_mon_stft_n_f_tok[slot] = sp.n_f_tok;
    }
  }
  pre.n_freq = pre.feat_mon_n_freq[0];
}

static void allocate_sweep_result_buffers(
    const MonitorPlan &plan, const SweepConfig &cfg,
    const SweepPrecomputed &pre, const ResolvedSweepDevice &resolved_device,
    std::vector<std::vector<double>> &&planned_mon_freqs, SweepResult &result) {
  const size_t n_mon = plan.monitors.size();
  result.n_sweep = cfg.n_sweep;
  result.n_completed = 0;
  result.width = cfg.width;
  result.had_non_finite.assign(static_cast<size_t>(cfg.n_sweep), uint8_t{0});
  result.stft_token_shape = {0, 0};
  result.monitor_stft_token_shapes.clear();
  result.device_used = resolved_device.device.id;
  result.device_name = resolved_device.device.name;
  result.gpu_batch_size = 0;
  result.gpu_hybrid_feature_readback = false;
  result.warn_gpu_available = resolved_device.should_warn_gpu_available;
  result.gpu_ds64 =
      (resolved_device.device.kind != SweepDeviceKind::CpuOpenMP) &&
      (resolved_device.use_ds64 || !resolved_device.device.supports_fp64 ||
       resolved_device.force_ds64);
  result.available_gpu_name = resolved_device.available_gpu_name;
  result.monitor_outputs.resize(n_mon);
  for (size_t m = 0; m < n_mon; ++m) {
    const CompiledMonitor &cm = plan.monitors[m];
    SweepMonitorOutput &mo = result.monitor_outputs[m];
    mo.times = pre.mon_times[m];
    mo.retained = cfg.retain_traces;
    mo.n_sweep = cfg.n_sweep;
    mo.n_emit = pre.mon_n_emit[m];
    mo.n_voi = cm.n_voi;
    mo.n_space = cm.n_space;
    mo.n_modes = cm.n_out_modes;

    if (cfg.retain_traces) {
      const size_t sample_elems = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(cm.n_voi),
                              static_cast<size_t>(cm.n_space),
                              "SweepRunner: mon n_voi*n_space"),
          static_cast<size_t>(cm.n_out_modes),
          "SweepRunner: mon sample_elems");
      const size_t total = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(cfg.n_sweep),
                              static_cast<size_t>(mo.n_emit),
                              "SweepRunner: mon n_sweep*n_emit"),
          sample_elems, "SweepRunner: mon total");
      mo.data.assign(total, 0.0f);
    } else {
      // Strictly do NOT allocate monitor trace buffer when retain_traces == false.
      mo.data.clear();
    }
  }

  result.features.clear();
  result.feature_freqs.clear();
  result.monitor_features.clear();
  result.monitor_feature_freqs.clear();

  if (pre.unique_feature_names.empty()) return;

  const size_t n_fslots = pre.feature_monitor_indices.size();
  const size_t n_win = static_cast<size_t>(pre.n_windows);
  result.monitor_features.resize(n_fslots);
  result.monitor_feature_freqs = std::move(planned_mon_freqs);
  result.monitor_stft_token_shapes = pre.feat_mon_stft_shapes;
  result.stft_token_shape = result.monitor_stft_token_shapes[0];
  const double nan_v = tvb::quiet_nan();

  for (size_t slot = 0; slot < n_fslots; ++slot) {
    const int fmi = pre.feature_monitor_indices[slot];
    const CompiledMonitor &fm = plan.monitors[static_cast<size_t>(fmi)];
    const int n_sp_eff = pre.feat_mon_n_space_eff[slot];
    const size_t n_pairs_sz =
        (n_sp_eff >= 2)
            ? (detail::checked_mul(static_cast<size_t>(n_sp_eff),
                                   static_cast<size_t>(n_sp_eff - 1),
                                   "SweepRunner: n_pairs_eff") /
               2u)
            : 0u;
    if (n_pairs_sz > static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::overflow_error("SweepRunner: n_pairs_eff exceeds INT_MAX");
    }
    const size_t n_series_eff = detail::checked_mul(
        detail::checked_mul(static_cast<size_t>(fm.n_voi),
                            static_cast<size_t>(n_sp_eff),
                            "SweepRunner: feat n_series_eff"),
        static_cast<size_t>(fm.n_out_modes),
        "SweepRunner: feat n_series_eff");
    const size_t ng = detail::checked_mul(static_cast<size_t>(fm.n_voi),
                                          static_cast<size_t>(fm.n_out_modes),
                                          "SweepRunner: feat ng");

    auto &slot_feats = result.monitor_features[slot];
    slot_feats.resize(pre.unique_feature_names.size());
    for (size_t fi = 0; fi < pre.unique_feature_names.size(); ++fi) {
      const std::string &fn = pre.unique_feature_names[fi];
      SweepFeatureOutput &fo = slot_feats[fi];
      fo.name = fn;
      fo.n_sweep = cfg.n_sweep;
      fo.n_voi = fm.n_voi;
      fo.n_modes = fm.n_out_modes;
      fo.n_windows = pre.n_windows;
      fo.has_windows = pre.has_windows;
      const tvb::detail::FeatureLayout fl = tvb::detail::resolve_feature_layout(
          fn, cfg.feature_params.order, n_sp_eff, n_pairs_sz, n_series_eff, ng,
          pre.feat_mon_n_freq[slot], pre.feat_mon_n_welch_sel[slot],
          pre.feat_mon_stft_n_f_tok[slot],
          pre.feat_mon_stft_shapes[slot].first,
          pre.feat_mon_stft_shapes[slot].second);
      fo.is_psd_raw = fl.is_psd_raw;
      fo.is_stft_tokens = fl.is_stft_tokens;
      fo.is_multi_component = fl.is_multi_component;
      fo.n_space = fl.n_space_out;
      fo.n_components = fl.n_components;
      fo.n_freq = fl.n_freq;
      fo.n_tokens = fl.n_tokens;
      fo.d_tok = fl.d_tok;
      const size_t total = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(cfg.n_sweep), n_win,
                              "SweepRunner: feat n_sweep*n_win"),
          fl.per_win, "SweepRunner: feat total");
      fo.data.assign(total, nan_v);
    }
  }

  result.feature_freqs = result.monitor_feature_freqs[0];
  result.features = result.monitor_features[0];
}

}  // namespace sweep_detail

SweepRunner::SweepRunner(std::shared_ptr<const CompiledNetwork> net,
                         std::shared_ptr<const MonitorPlan> plan,
                         SweepConfig cfg, tvb::gpu::GpuContext *gpu_ctx)
    : net_(std::move(net)),
      cfg_(std::move(cfg)),
      gpu_ctx_(gpu_ctx ? gpu_ctx : &tvb::gpu::GpuContext::default_context()) {
  exec_isa_ = sweep_detail::resolve_sweep_executor_isa();
  if (!net_) {
    throw std::invalid_argument("SweepRunner: network must not be null");
  }
  if (plan) {
    if (!plan->network || plan->network->network_hash != net_->network_hash) {
      throw std::invalid_argument(
          "SweepRunner: MonitorPlan does not match CompiledNetwork");
    }
    plan_ = std::move(plan);
  } else {
    plan_ = plan_monitors(net_, {});
  }

  validate_and_prepare();
}

const std::string &SweepRunner::available_gpu_name() const {
  return resolved_device_.available_gpu_name;
}

SweepDeviceKind SweepRunner::available_gpu_kind() const {
  return resolved_device_.available_gpu_kind;
}

bool SweepRunner::is_done() const {
  BusyGuard guard(busy_);
  return done_.load(std::memory_order_acquire);
}

SweepResult SweepRunner::result() const {
  BusyGuard guard(busy_);
  return result_;
}

SweepResult SweepRunner::run(
    const std::function<void()> &check_interrupt_cb) {
  BusyGuard guard(busy_);
  run_groups_unlocked(-1, check_interrupt_cb);
  return result_;
}

int SweepRunner::run_groups(int max_groups,
                            const std::function<void()> &check_interrupt_cb) {
  BusyGuard guard(busy_);
  return run_groups_unlocked(max_groups, check_interrupt_cb);
}

void SweepRunner::reset() {
  BusyGuard guard(busy_);
  std::fill(completed_groups_.begin(), completed_groups_.end(), uint8_t{0});
  result_.n_completed = 0;
  result_.gpu_hybrid_feature_readback = false;
  std::fill(result_.had_non_finite.begin(), result_.had_non_finite.end(),
            uint8_t{0});
  done_.store(false, std::memory_order_release);
  for (auto &mo : result_.monitor_outputs) {
    if (mo.retained) {
      std::fill(mo.data.begin(), mo.data.end(), 0.0f);
    }
  }
  const double nan_v = tvb::quiet_nan();
  for (auto &fo : result_.features) {
    std::fill(fo.data.begin(), fo.data.end(), nan_v);
  }
  for (auto &mf : result_.monitor_features) {
    for (auto &fo : mf) {
      std::fill(fo.data.begin(), fo.data.end(), nan_v);
    }
  }
}

SweepCheckpoint SweepRunner::snapshot() const {
  BusyGuard guard(busy_);
  SweepCheckpoint ckpt;
  ckpt.format_version = SweepCheckpoint::kFormatVersion;
  ckpt.network_hash = net_->network_hash;
  ckpt.plan_hash = plan_->plan_hash;
  ckpt.config_hash = config_hash_;
  ckpt.sweep_experiment_hash = sweep_experiment_hash_;
  ckpt.n_sweep = cfg_.n_sweep;
  ckpt.n_completed = result_.n_completed;
  ckpt.width = cfg_.width;
  ckpt.n_steps = cfg_.n_steps;
  ckpt.retain_traces = cfg_.retain_traces;
  ckpt.feature_monitor_idx = cfg_.feature_monitor_idx;
  ckpt.feature_monitor_indices = pre_.feature_monitor_indices;
  ckpt.completed_groups = completed_groups_;
  ckpt.had_non_finite = result_.had_non_finite;
  ckpt.stft_token_shape = result_.stft_token_shape;
  ckpt.monitor_stft_token_shapes = result_.monitor_stft_token_shapes;

  ckpt.mon_data.resize(result_.monitor_outputs.size());
  for (size_t m = 0; m < result_.monitor_outputs.size(); ++m) {
    ckpt.mon_data[m] = result_.monitor_outputs[m].data;
  }

  auto pack_feats = [](const std::vector<SweepFeatureOutput> &src) {
    std::vector<SweepFeatureCheckpoint> dst(src.size());
    for (size_t f = 0; f < src.size(); ++f) {
      dst[f].name = src[f].name;
      dst[f].n_components = src[f].n_components;
      dst[f].n_freq = src[f].n_freq;
      dst[f].n_space = src[f].n_space;
      dst[f].n_windows = src[f].n_windows;
      dst[f].has_windows = src[f].has_windows;
      dst[f].n_tokens = src[f].n_tokens;
      dst[f].d_tok = src[f].d_tok;
      dst[f].is_multi_component = src[f].is_multi_component;
      dst[f].is_psd_raw = src[f].is_psd_raw;
      dst[f].is_stft_tokens = src[f].is_stft_tokens;
      dst[f].data = src[f].data;
    }
    return dst;
  };

  ckpt.features = pack_feats(result_.features);
  ckpt.feature_freqs = result_.feature_freqs;
  ckpt.monitor_features.resize(result_.monitor_features.size());
  for (size_t slot = 0; slot < result_.monitor_features.size(); ++slot) {
    ckpt.monitor_features[slot] = pack_feats(result_.monitor_features[slot]);
  }
  ckpt.monitor_feature_freqs = result_.monitor_feature_freqs;
  return ckpt;
}

void SweepRunner::restore(const SweepCheckpoint &ckpt) {
  BusyGuard guard(busy_);
  if (ckpt.format_version != SweepCheckpoint::kFormatVersion) {
    throw std::invalid_argument(
        "SweepRunner::restore: unsupported format_version");
  }
  if (ckpt.network_hash != net_->network_hash) {
    throw std::invalid_argument(
        "SweepRunner::restore: network_hash mismatch");
  }
  if (ckpt.plan_hash != plan_->plan_hash) {
    throw std::invalid_argument("SweepRunner::restore: plan_hash mismatch");
  }
  if (ckpt.config_hash != config_hash_) {
    throw std::invalid_argument("SweepRunner::restore: config_hash mismatch");
  }
  if (ckpt.sweep_experiment_hash != sweep_experiment_hash_) {
    throw std::invalid_argument(
        "SweepRunner::restore: sweep_experiment_hash mismatch");
  }
  if (ckpt.n_sweep != cfg_.n_sweep) {
    throw std::invalid_argument("SweepRunner::restore: n_sweep mismatch");
  }
  if (ckpt.width != cfg_.width) {
    throw std::invalid_argument("SweepRunner::restore: width mismatch");
  }
  if (ckpt.n_steps != cfg_.n_steps) {
    throw std::invalid_argument("SweepRunner::restore: n_steps mismatch");
  }
  if (ckpt.retain_traces != cfg_.retain_traces) {
    throw std::invalid_argument(
        "SweepRunner::restore: retain_traces mismatch");
  }
  if (ckpt.completed_groups.size() != completed_groups_.size()) {
    throw std::invalid_argument(
        "SweepRunner::restore: completed_groups size mismatch");
  }
  if (ckpt.had_non_finite.size() != result_.had_non_finite.size()) {
    throw std::invalid_argument(
        "SweepRunner::restore: had_non_finite size mismatch");
  }
  for (uint8_t b : ckpt.had_non_finite) {
    if (b > 1u) {
      throw std::invalid_argument(
          "SweepRunner::restore: invalid had_non_finite bit");
    }
  }
  if (ckpt.stft_token_shape != result_.stft_token_shape ||
      ckpt.monitor_stft_token_shapes != result_.monitor_stft_token_shapes) {
    throw std::invalid_argument(
        "SweepRunner::restore: stft_token_shape mismatch");
  }

  int expected_completed = 0;
  for (size_t g = 0; g < ckpt.completed_groups.size(); ++g) {
    if (ckpt.completed_groups[g] > 1u) {
      throw std::invalid_argument(
          "SweepRunner::restore: invalid completed_groups bit");
    }
    if (ckpt.completed_groups[g] == 1u) {
      expected_completed += group_active_lanes(g);
    }
  }
  if (ckpt.n_completed != expected_completed) {
    throw std::invalid_argument(
        "SweepRunner::restore: n_completed inconsistent with completed_groups");
  }

  if (ckpt.mon_data.size() != result_.monitor_outputs.size()) {
    throw std::invalid_argument(
        "SweepRunner::restore: monitor count mismatch");
  }
  for (size_t m = 0; m < ckpt.mon_data.size(); ++m) {
    if (ckpt.mon_data[m].size() != result_.monitor_outputs[m].data.size()) {
      throw std::invalid_argument(
          "SweepRunner::restore: monitor data size mismatch");
    }
  }

  if (ckpt.feature_monitor_indices != pre_.feature_monitor_indices) {
    throw std::invalid_argument(
        "SweepRunner::restore: feature_monitor_indices mismatch");
  }
  auto check_feat_vec = [](const std::vector<SweepFeatureCheckpoint> &src,
                           const std::vector<SweepFeatureOutput> &dst) {
    if (src.size() != dst.size()) {
      throw std::invalid_argument(
          "SweepRunner::restore: feature count mismatch");
    }
    for (size_t f = 0; f < src.size(); ++f) {
      const auto &src_f = src[f];
      const auto &dst_f = dst[f];
      if (src_f.name != dst_f.name ||
          src_f.n_components != dst_f.n_components ||
          src_f.n_freq != dst_f.n_freq || src_f.n_space != dst_f.n_space ||
          src_f.n_windows != dst_f.n_windows ||
          src_f.has_windows != dst_f.has_windows ||
          src_f.n_tokens != dst_f.n_tokens || src_f.d_tok != dst_f.d_tok ||
          src_f.is_multi_component != dst_f.is_multi_component ||
          src_f.is_psd_raw != dst_f.is_psd_raw ||
          src_f.is_stft_tokens != dst_f.is_stft_tokens ||
          src_f.data.size() != dst_f.data.size()) {
        throw std::invalid_argument(
            "SweepRunner::restore: feature metadata or size mismatch");
      }
    }
  };

  check_feat_vec(ckpt.features, result_.features);
  if (!result_.features.empty() &&
      ckpt.feature_monitor_idx != cfg_.feature_monitor_idx) {
    throw std::invalid_argument(
        "SweepRunner::restore: feature_monitor_idx mismatch");
  }
  if (ckpt.feature_freqs.size() != result_.feature_freqs.size()) {
    throw std::invalid_argument(
        "SweepRunner::restore: feature_freqs size mismatch");
  }
  auto check_freqs_equal = [](const std::vector<double> &a,
                              const std::vector<double> &b, const char *msg) {
    for (size_t i = 0; i < a.size(); ++i) {
      if (!std::isfinite(a[i]) || a[i] != b[i]) {
        throw std::invalid_argument(msg);
      }
    }
  };
  check_freqs_equal(ckpt.feature_freqs, result_.feature_freqs,
                    "SweepRunner::restore: feature_freqs value mismatch");
  if (ckpt.monitor_features.size() != result_.monitor_features.size()) {
    throw std::invalid_argument(
        "SweepRunner::restore: monitor_features slot count mismatch");
  }
  for (size_t slot = 0; slot < ckpt.monitor_features.size(); ++slot) {
    check_feat_vec(ckpt.monitor_features[slot], result_.monitor_features[slot]);
  }
  if (!ckpt.features.empty() && !ckpt.monitor_features.empty()) {
    if (ckpt.features.size() != ckpt.monitor_features[0].size()) {
      throw std::invalid_argument(
          "SweepRunner::restore: features count disagrees with monitor_features[0]");
    }
    for (size_t f = 0; f < ckpt.features.size(); ++f) {
      const auto &a = ckpt.features[f].data;
      const auto &b = ckpt.monitor_features[0][f].data;
      if (a.size() != b.size()) {
        throw std::invalid_argument(
            "SweepRunner::restore: features size disagrees with monitor_features[0]");
      }
      for (size_t k = 0; k < a.size(); ++k) {
        const bool both_nan = std::isnan(a[k]) && std::isnan(b[k]);
        if (!both_nan && a[k] != b[k]) {
          throw std::invalid_argument(
              "SweepRunner::restore: features data disagrees with monitor_features[0]");
        }
      }
    }
  }
  if (ckpt.monitor_feature_freqs.size() !=
      result_.monitor_feature_freqs.size()) {
    throw std::invalid_argument(
        "SweepRunner::restore: monitor_feature_freqs slot count mismatch");
  }
  for (size_t slot = 0; slot < ckpt.monitor_feature_freqs.size(); ++slot) {
    if (ckpt.monitor_feature_freqs[slot].size() !=
        result_.monitor_feature_freqs[slot].size()) {
      throw std::invalid_argument(
          "SweepRunner::restore: monitor_feature_freqs size mismatch");
    }
    check_freqs_equal(
        ckpt.monitor_feature_freqs[slot], result_.monitor_feature_freqs[slot],
        "SweepRunner::restore: monitor_feature_freqs value mismatch");
  }

  // Stage copies before mutating any member (atomic commit).
  auto next_completed_groups = ckpt.completed_groups;
  auto next_had_non_finite = ckpt.had_non_finite;
  auto next_mon_data = ckpt.mon_data;
  std::vector<std::vector<double>> next_feat_data(ckpt.features.size());
  for (size_t f = 0; f < ckpt.features.size(); ++f) {
    next_feat_data[f] = ckpt.features[f].data;
  }
  auto next_feature_freqs = ckpt.feature_freqs;
  std::vector<std::vector<std::vector<double>>> next_mfeat_data(
      ckpt.monitor_features.size());
  for (size_t slot = 0; slot < ckpt.monitor_features.size(); ++slot) {
    next_mfeat_data[slot].resize(ckpt.monitor_features[slot].size());
    for (size_t f = 0; f < ckpt.monitor_features[slot].size(); ++f) {
      next_mfeat_data[slot][f] = ckpt.monitor_features[slot][f].data;
    }
  }
  auto next_mfeat_freqs = ckpt.monitor_feature_freqs;

  // All checks and allocations passed; commit non-throwingly.
  completed_groups_ = std::move(next_completed_groups);
  result_.had_non_finite = std::move(next_had_non_finite);
  result_.n_completed = ckpt.n_completed;
  for (size_t m = 0; m < next_mon_data.size(); ++m) {
    result_.monitor_outputs[m].data = std::move(next_mon_data[m]);
  }
  for (size_t f = 0; f < next_feat_data.size(); ++f) {
    result_.features[f].data = std::move(next_feat_data[f]);
  }
  result_.feature_freqs = std::move(next_feature_freqs);
  for (size_t slot = 0; slot < next_mfeat_data.size(); ++slot) {
    for (size_t f = 0; f < next_mfeat_data[slot].size(); ++f) {
      result_.monitor_features[slot][f].data =
          std::move(next_mfeat_data[slot][f]);
    }
  }
  result_.monitor_feature_freqs = std::move(next_mfeat_freqs);
  done_.store(result_.n_completed == cfg_.n_sweep, std::memory_order_release);
}

int SweepRunner::run_groups_unlocked(
    int max_groups, const std::function<void()> &check_interrupt_cb) {
  std::vector<size_t> groups_to_run;
  for (size_t g = 0; g < completed_groups_.size(); ++g) {
    if (completed_groups_[g] == 0u) {
      groups_to_run.push_back(g);
      if (max_groups > 0 &&
          groups_to_run.size() >= static_cast<size_t>(max_groups)) {
        break;
      }
    }
  }
  if (groups_to_run.empty()) {
    return 0;
  }

  auto finish_gpu = [&]() {
    done_.store(result_.n_completed == cfg_.n_sweep, std::memory_order_release);
    return static_cast<int>(groups_to_run.size());
  };
  if (resolved_device_.device.kind == SweepDeviceKind::Vulkan) {
    execute_vulkan_groups(*gpu_ctx_, *net_, *plan_, cfg_, pre_,
                          resolved_device_, groups_to_run, completed_groups_,
                          result_, check_interrupt_cb);
    return finish_gpu();
  }
  if (resolved_device_.device.kind == SweepDeviceKind::Metal) {
    metal::execute_metal_groups(*gpu_ctx_, *net_, *plan_, cfg_, pre_,
                                resolved_device_, groups_to_run,
                                completed_groups_, result_, check_interrupt_cb);
    return finish_gpu();
  }
  if (resolved_device_.device.kind == SweepDeviceKind::WebGPU) {
    webgpu::execute_webgpu_groups(*net_, *plan_, cfg_, pre_, resolved_device_,
                                  groups_to_run, completed_groups_, result_,
                                  check_interrupt_cb);
    return finish_gpu();
  }

  switch (cfg_.width) {
    case 1:
      execute_groups<1>(groups_to_run, check_interrupt_cb);
      break;
    case 4:
      execute_groups<4>(groups_to_run, check_interrupt_cb);
      break;
    case 8:
      execute_groups<8>(groups_to_run, check_interrupt_cb);
      break;
    case 16:
      execute_groups<16>(groups_to_run, check_interrupt_cb);
      break;
    default:
      throw std::invalid_argument("SweepRunner: unsupported SIMD width");
  }
  return static_cast<int>(groups_to_run.size());
}

int SweepRunner::group_active_lanes(size_t g) const {
  const size_t base = g * static_cast<size_t>(cfg_.width);
  const size_t rem = static_cast<size_t>(cfg_.n_sweep) - base;
  return static_cast<int>(
      std::min<size_t>(static_cast<size_t>(cfg_.width), rem));
}

uint64_t SweepRunner::compute_config_hash() const {
  detail::Fnv1a64 h;
  h.update_i32(static_cast<int32_t>(cfg_.n_sweep));
  h.update_i32(static_cast<int32_t>(cfg_.width));
  h.update_i32(static_cast<int32_t>(cfg_.n_steps));
  h.update_u64(cfg_.seed);
  h.update_u32(cfg_.has_seed ? 1u : 0u);
  h.update_u64(static_cast<uint64_t>(cfg_.row_seeds.size()));
  for (uint64_t rs : cfg_.row_seeds) h.update_u64(rs);
  h.update_u32(cfg_.shared_noise ? 1u : 0u);
  h.update_u32(cfg_.retain_traces ? 1u : 0u);
  h.update_i32(static_cast<int32_t>(cfg_.feature_monitor_idx));
  h.update_u64(static_cast<uint64_t>(pre_.feature_monitor_indices.size()));
  for (int fmi : pre_.feature_monitor_indices) {
    h.update_i32(static_cast<int32_t>(fmi));
  }
  h.update_u64(static_cast<uint64_t>(cfg_.feature_names.size()));
  for (const std::string &fn : cfg_.feature_names) {
    h.update_str(fn);
  }
  h.update_f64(cfg_.feature_params.fs);
  h.update_i32(static_cast<int32_t>(cfg_.feature_params.bins));
  h.update_i32(static_cast<int32_t>(cfg_.feature_params.order));
  h.update_u32(cfg_.feature_params.has_band ? 1u : 0u);
  h.update_f64(cfg_.feature_params.lo);
  h.update_f64(cfg_.feature_params.hi);
  h.update_f64(cfg_.feature_params.burn_in_ms);
  h.update_u64(static_cast<uint64_t>(cfg_.feature_params.windows_ms.size()));
  for (const auto &win : cfg_.feature_params.windows_ms) {
    h.update_f64(win.first);
    h.update_f64(win.second);
  }
  h.update_f64(cfg_.feature_params.peak_threshold);
  h.update_f64(cfg_.feature_params.peak_min_distance_ms);
  h.update_u64(static_cast<uint64_t>(cfg_.feature_params.sc_tril.size()));
  for (double sc_v : cfg_.feature_params.sc_tril) h.update_f64(sc_v);
  h.update_i32(static_cast<int32_t>(cfg_.feature_params.fcd_win_samples));
  h.update_i32(static_cast<int32_t>(cfg_.feature_params.fcd_step_samples));
  h.update_i32(static_cast<int32_t>(cfg_.feature_params.stft_win_samples));
  h.update_i32(static_cast<int32_t>(cfg_.feature_params.stft_hop_samples));
  h.update_f64(cfg_.feature_params.stft_f_max_hz);
  h.update_f64(cfg_.feature_params.fc_shrinkage);
  h.update_i32(static_cast<int32_t>(cfg_.feature_params.welch_nperseg));
  h.update_i32(static_cast<int32_t>(cfg_.feature_params.welch_noverlap));
  h.update_u32(cfg_.feature_params.welch_log ? 1u : 0u);
  h.update_f64(cfg_.feature_params.soft_peak_temp);
  h.update_i32(static_cast<int32_t>(cfg_.feature_params.spatial_reduction));
  h.update_u64(static_cast<uint64_t>(cfg_.feature_params.roi_indices.size()));
  for (int32_t ridx : cfg_.feature_params.roi_indices) h.update_i32(ridx);
  h.update_u64(static_cast<uint64_t>(cfg_.feature_t_start));
  h.update_u64(static_cast<uint64_t>(cfg_.feature_t_end));
  h.update_u64(static_cast<uint64_t>(cfg_.initial_states.size()));
  for (const auto &ic : cfg_.initial_states) {
    h.update_u64(static_cast<uint64_t>(ic.size()));
    for (float v : ic) h.update_f32(v);
  }
  h.update_u64(static_cast<uint64_t>(cfg_.overrides.size()));
  for (const SweepOverrideSpec &ov : cfg_.overrides) {
    h.update_i32(static_cast<int32_t>(ov.target));
    h.update_i32(static_cast<int32_t>(ov.index));
    h.update_i32(static_cast<int32_t>(ov.param_idx));
    h.update_i32(static_cast<int32_t>(ov.node_idx));
    h.update_i32(static_cast<int32_t>(ov.stim_idx));
    h.update_u64(static_cast<uint64_t>(ov.values.size()));
    for (float v : ov.values) h.update_f32(v);
  }
  return h.digest();
}

uint64_t SweepRunner::compute_full_sweep_experiment_hash() const {
  detail::Fnv1a64 h;
  h.update_u64(compute_sweep_experiment_hash(*net_));
  h.update_u64(plan_->plan_hash);
  for (const CompiledMonitor &cm : plan_->monitors) {
    h.update_u32(cm.obsnoise.has_mt_state ? 1u : 0u);
    if (cm.obsnoise.has_mt_state) {
      for (uint32_t kw : cm.obsnoise.mt_state.key) h.update_u32(kw);
      h.update_i32(static_cast<int32_t>(cm.obsnoise.mt_state.pos));
      h.update_i32(static_cast<int32_t>(cm.obsnoise.mt_state.has_gauss));
      h.update_f64(cm.obsnoise.mt_state.cached_gauss);
    }
    h.update_u64(static_cast<uint64_t>(cm.obsnoise.init_eta.size()));
    for (double e : cm.obsnoise.init_eta) h.update_f64(e);
  }
  h.update_u64(config_hash_);
  return h.digest();
}

size_t SweepRunner::estimate_worker_bytes() const {
  const size_t W = static_cast<size_t>(cfg_.width);
  size_t total = 0u;
  auto add_bytes = [&](size_t bytes) {
    total = sweep_detail::checked_add(
        total, bytes, "SweepRunner: worker_scratch_budget total bytes");
  };

  // 1. SubnetWork allocations
  for (size_t s = 0; s < net_->subnets.size(); ++s) {
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t node_modes = detail::checked_mul(
        static_cast<size_t>(sn.n_nodes), static_cast<size_t>(sn.n_modes),
        "SweepRunner: budget node_modes");
    const size_t hist_node_modes = detail::checked_mul(
        static_cast<size_t>(sn.hist_n_nodes), static_cast<size_t>(sn.n_modes),
        "SweepRunner: budget hist_node_modes");
    const size_t state_w = detail::checked_mul(
        detail::checked_mul(static_cast<size_t>(sn.n_svar), node_modes,
                            "SweepRunner: budget state"),
        W, "SweepRunner: budget state_w");
    const size_t state_bytes = detail::checked_mul(
        state_w, sizeof(float), "SweepRunner: budget state_bytes");
    // x, dx, xi, dxi, stim_dx (+ rk_k2, rk_k3, rk_k4 for RK4) (+ x_comp when compensated f32)
    const size_t n_state_bufs =
        ((sn.integrator == IntegratorKind::RK4) ? 8u : 5u) +
        (sn.effective_compensated_f32 ? 1u : 0u);
    add_bytes(detail::checked_mul(n_state_bufs, state_bytes,
                                  "SweepRunner: budget subnet states"));

    const size_t c_w = detail::checked_mul(
        detail::checked_mul(static_cast<size_t>(sn.n_cvar), node_modes,
                            "SweepRunner: budget c"),
        W, "SweepRunner: budget c_w");
    const size_t n_c_bufs =
        1u + (pre_.net_can_2step_csr ? 1u : 0u) +
        (pre_.has_pre_step_afferent_mon ? 1u : 0u) +
        (pre_.has_post_step_afferent_mon ? 1u : 0u);
    add_bytes(detail::checked_mul(
        detail::checked_mul(n_c_bufs, c_w, "SweepRunner: budget c bufs"),
        sizeof(float), "SweepRunner: budget c bytes"));

    const size_t p_w = detail::checked_mul(
        detail::checked_mul(static_cast<size_t>(sn.n_nodes),
                            static_cast<size_t>(sn.n_parm),
                            "SweepRunner: budget p"),
        W, "SweepRunner: budget p_w");
    add_bytes(detail::checked_mul(p_w, sizeof(float),
                                  "SweepRunner: budget p bytes"));

    if (pre_.subnet_has_derived[s] != 0u) {
      const size_t d_w = detail::checked_mul(
          static_cast<size_t>(pre_.subnet_derived_size[s]), W,
          "SweepRunner: budget derived_w");
      add_bytes(detail::checked_mul(d_w, sizeof(float),
                                    "SweepRunner: budget derived bytes"));
    }

    const uint32_t h_cap =
        pre_.eff_H_cap.empty() ? sn.H_cap : pre_.eff_H_cap[s];
    const size_t ring_w = detail::checked_mul(
        detail::checked_mul(
            detail::checked_mul(sn.hist_cvars.size(), hist_node_modes,
                                "SweepRunner: budget ring cvars"),
            static_cast<size_t>(h_cap), "SweepRunner: budget ring H_cap"),
        W, "SweepRunner: budget ring_w");
    add_bytes(detail::checked_mul(ring_w, sizeof(float),
                                  "SweepRunner: budget ring bytes"));

    add_bytes(detail::checked_mul(
        detail::checked_mul(sn.stimuli.size(), W,
                            "SweepRunner: budget stim_scale"),
        sizeof(float), "SweepRunner: budget stim_scale bytes"));

    if (sn.has_local_coupling) {
      const size_t n_lc = std::max(
          sn.lc_sources.size(),
          static_cast<size_t>(std::max(0, sn.n_lc_channels)));
      const size_t nmw = detail::checked_mul(node_modes, W,
                                             "SweepRunner: budget lc nmw");
      add_bytes(detail::checked_mul(
          detail::checked_mul(1u + n_lc, nmw, "SweepRunner: budget lc elems"),
          sizeof(float), "SweepRunner: budget lc bytes"));
    }

    // Inline std::array<tvb::NumPyMT19937, W> mt_lanes always lives in SubnetWork.
    add_bytes(detail::checked_mul(W, sizeof(tvb::NumPyMT19937),
                                  "SweepRunner: budget subnet mt_lanes"));
    const bool noise_active = (pre_.subnet_noise_active[s] != 0u);
    if (noise_active) {
      add_bytes(state_bytes);  // noise_buf
      if (pre_.subnet_has_nsig_ov[s] != 0u) {
        add_bytes(detail::checked_mul(
            static_cast<size_t>(sn.n_svar) * node_modes,
            detail::checked_mul(W, sizeof(double),
                                "SweepRunner: budget g_base_w elem"),
            "SweepRunner: budget g_base_w"));
      } else {
        add_bytes(detail::checked_mul(
            detail::checked_mul(static_cast<size_t>(sn.n_svar), node_modes,
                                "SweepRunner: budget g_base"),
            sizeof(double), "SweepRunner: budget g_base bytes"));
      }
      if (sn.noise.ntau > 0.0) {
        const size_t ou_w = detail::checked_mul(
            detail::checked_mul(static_cast<size_t>(sn.n_int_svar),
                                node_modes, "SweepRunner: budget ou"),
            W, "SweepRunner: budget ou_w");
        add_bytes(detail::checked_mul(ou_w, sizeof(double),
                                      "SweepRunner: budget ou bytes"));
      } else if (pre_.subnet_has_nsig_ov[s] == 0u) {
        add_bytes(detail::checked_mul(
            detail::checked_mul(static_cast<size_t>(sn.n_svar), node_modes,
                                "SweepRunner: budget g_white_f32"),
            sizeof(float), "SweepRunner: budget g_white_f32 bytes"));
      }
    }
  }

  // 2. ProjWork & per-worker coupling scratch allocations
  size_t max_ps_scratch = 0u;
  for (size_t pi = 0; pi < net_->projections.size(); ++pi) {
    const CompiledProjection &p = net_->projections[pi];
    const size_t n_cfp = std::max<size_t>(8u, p.coupling_params.size());
    add_bytes(detail::checked_mul(
        detail::checked_mul(n_cfp, W, "SweepRunner: budget proj cfp"),
        sizeof(float), "SweepRunner: budget proj cfp bytes"));
    if (pi < pre_.proj_cv_ovs.size() && !pre_.proj_cv_ovs[pi].empty()) {
      const size_t n_edges = p.weights.size();
      add_bytes(detail::checked_mul(
          detail::checked_mul(n_edges, W, "SweepRunner: budget idelays_w"),
          sizeof(uint32_t), "SweepRunner: budget idelays_w bytes"));
    }
    if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
      const CompiledSubnet &src =
          net_->subnets[static_cast<size_t>(p.src_subnet)];
      const size_t nm = detail::checked_mul(
          static_cast<size_t>(std::max(0, p.n_csr_rows)),
          static_cast<size_t>(std::max(1, src.n_modes)),
          "SweepRunner: budget ps nm");
      const size_t b = detail::checked_mul(
          detail::checked_mul(size_t{3u}, nm, "SweepRunner: budget ps bufs"),
          sizeof(float), "SweepRunner: budget ps bytes");
      if (b > max_ps_scratch) max_ps_scratch = b;
    }
  }
  add_bytes(max_ps_scratch);

  // 3. W * MonitorEngine internal stocks & accumulators
  for (size_t mi = 0; mi < plan_->monitors.size(); ++mi) {
    const CompiledMonitor &cm = plan_->monitors[mi];
    const size_t sample_elems = detail::checked_mul(
        detail::checked_mul(static_cast<size_t>(cm.n_voi),
                            static_cast<size_t>(cm.n_space),
                            "SweepRunner: budget mon sample"),
        static_cast<size_t>(cm.n_out_modes),
        "SweepRunner: budget mon sample");
    const size_t src_elems = detail::checked_mul(
        detail::checked_mul(static_cast<size_t>(cm.n_voi),
                            static_cast<size_t>(cm.src_n_nodes),
                            "SweepRunner: budget mon src"),
        static_cast<size_t>(cm.n_out_modes), "SweepRunner: budget mon src");
    size_t per_lane_bytes = 0u;
    if (detail::is_bold_monitor(cm.kind)) {
      const size_t interim_b = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(cm.interim_istep),
                              src_elems, "SweepRunner: budget bold interim"),
          sizeof(double), "SweepRunner: budget bold interim bytes");
      const size_t hrf_b = detail::checked_mul(
          detail::checked_mul(cm.hrf_kernel.size(), src_elems,
                              "SweepRunner: budget bold hrf"),
          sizeof(double), "SweepRunner: budget bold hrf bytes");
      const size_t emit_b = detail::checked_mul(
          sample_elems, sizeof(float), "SweepRunner: budget bold emit bytes");
      per_lane_bytes = sweep_detail::checked_add(
          sweep_detail::checked_add(interim_b, hrf_b,
                                    "SweepRunner: budget bold sum"),
          emit_b, "SweepRunner: budget bold sum");
      if (cm.kind == MonitorKind::BoldRegionROI) {
        per_lane_bytes = sweep_detail::checked_add(
            per_lane_bytes,
            detail::checked_mul(sample_elems, sizeof(double),
                                "SweepRunner: budget bold roi_acc"),
            "SweepRunner: budget bold roi sum");
      }
    } else if (cm.kind == MonitorKind::BalloonWindkessel) {
      const size_t n_sp = static_cast<size_t>(cm.n_space);
      per_lane_bytes = sweep_detail::checked_add(
          detail::checked_mul(
              detail::checked_mul(size_t{2u}, n_sp, "SweepRunner: budget bw"),
              sizeof(BwNodeState), "SweepRunner: budget bw nodes"),
          detail::checked_mul(n_sp, sizeof(float), "SweepRunner: budget bw emit"),
          "SweepRunner: budget bw sum");
    } else if (detail::is_projection_monitor(cm.kind)) {
      const size_t out_elems = detail::checked_mul(
          static_cast<size_t>(cm.n_voi), static_cast<size_t>(cm.n_sensors),
          "SweepRunner: budget proj out_elems");
      size_t n_dvecs = 2u;  // accum + sample_buf
      const bool has_obs_rng =
          (cm.obsnoise.rng_kind != RngKind::None) ||
          !pre_.mon_obsnoise_scale_ovs[mi].empty();
      if (cm.obsnoise.kind != NoiseKind::None && has_obs_rng) {
        n_dvecs += 1u;  // noise_z_buf
        if (cm.obsnoise.ntau > 0.0) n_dvecs += 1u;  // ou_eta
      }
      per_lane_bytes = sweep_detail::checked_add(
          sweep_detail::checked_add(
              detail::checked_mul(
                  detail::checked_mul(n_dvecs, out_elems,
                                      "SweepRunner: budget proj dvecs"),
                  sizeof(double), "SweepRunner: budget proj double bytes"),
              detail::checked_mul(out_elems, sizeof(float),
                                  "SweepRunner: budget proj emit"),
              "SweepRunner: budget proj sum"),
          sizeof(tvb::NumPyMT19937), "SweepRunner: budget proj mt_rng");
    } else if ((cm.kind == MonitorKind::TemporalAverage ||
                cm.kind == MonitorKind::GlobalAverage ||
                cm.kind == MonitorKind::SpatialAverage ||
                cm.kind == MonitorKind::AfferentCouplingTemporalAverage) &&
               cm.sample_mode != SampleMode::Point) {
      const size_t emit_b = detail::checked_mul(
          sample_elems, sizeof(float), "SweepRunner: budget win emit");
      if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
        const size_t stock_b = detail::checked_mul(
            detail::checked_mul(static_cast<size_t>(cm.istep), sample_elems,
                                "SweepRunner: budget classic_stock"),
            sizeof(float), "SweepRunner: budget classic_stock bytes");
        per_lane_bytes = sweep_detail::checked_add(
            stock_b, emit_b, "SweepRunner: budget win sum");
      } else {
        const size_t acc_b = detail::checked_mul(
            sample_elems, sizeof(double), "SweepRunner: budget win accum");
        per_lane_bytes = sweep_detail::checked_add(
            acc_b, emit_b, "SweepRunner: budget win sum");
      }
    }
    if (per_lane_bytes > 0u) {
      add_bytes(detail::checked_mul(W, per_lane_bytes,
                                    "SweepRunner: budget W * mon_engine"));
    }
  }

  // 3b. Per-worker ROI / surface / monitor scratch buffers
  size_t max_roi_acc_bytes = 0u;
  size_t max_roi_tmp_bytes = 0u;
  size_t max_src_xi_roi_bytes = 0u;
  for (const CompiledSubnet &sn : net_->subnets) {
    if (sn.has_surface_map && sn.n_rois > 0) {
      const size_t roi_mw = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(sn.n_rois),
                              static_cast<size_t>(sn.n_modes),
                              "SweepRunner: budget roi_acc"),
          W, "SweepRunner: budget roi_acc_w");
      const size_t b = detail::checked_mul(
          roi_mw, sizeof(double), "SweepRunner: budget roi_acc bytes");
      if (b > max_roi_acc_bytes) max_roi_acc_bytes = b;
    }
    if (sn.hist_space == SpaceKind::RoiPooled && sn.hist_n_nodes > 0) {
      const size_t h_mw = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(sn.hist_n_nodes),
                              static_cast<size_t>(sn.n_modes),
                              "SweepRunner: budget roi_tmp"),
          W, "SweepRunner: budget roi_tmp_w");
      const size_t b = detail::checked_mul(
          h_mw, sizeof(float), "SweepRunner: budget roi_tmp bytes");
      if (b > max_roi_tmp_bytes) max_roi_tmp_bytes = b;
      if (net_->coupling_schedule == CouplingStageMode::PerStage &&
          !sn.hist_cvars.empty()) {
        const size_t sb = detail::checked_mul(
            sn.hist_cvars.size(), b, "SweepRunner: budget src_xi_roi bytes");
        if (sb > max_src_xi_roi_bytes) max_src_xi_roi_bytes = sb;
      }
    }
  }
  add_bytes(max_roi_acc_bytes);
  add_bytes(max_roi_tmp_bytes);
  add_bytes(max_src_xi_roi_bytes);

  size_t max_tgt_x_roi_bytes = 0u;
  size_t max_roi_c_bytes = 0u;
  for (const CompiledProjection &p : net_->projections) {
    const CompiledSubnet &tgt =
        net_->subnets[static_cast<size_t>(p.tgt_subnet)];
    if (p.has_pre && p.tgt_state_space == SpaceKind::RoiPooled &&
        tgt.n_rois > 0) {
      const size_t b = detail::checked_mul(
          detail::checked_mul(
              detail::checked_mul(static_cast<size_t>(tgt.n_rois),
                                  static_cast<size_t>(tgt.n_modes),
                                  "SweepRunner: budget tgt_x_roi"),
              W, "SweepRunner: budget tgt_x_roi_w"),
          sizeof(float), "SweepRunner: budget tgt_x_roi bytes");
      if (b > max_tgt_x_roi_bytes) max_tgt_x_roi_bytes = b;
    }
    if (p.csr_row_space == SpaceKind::RoiPooled && p.n_csr_rows > 0) {
      const size_t b = detail::checked_mul(
          detail::checked_mul(
              detail::checked_mul(static_cast<size_t>(p.n_csr_rows),
                                  static_cast<size_t>(tgt.n_modes),
                                  "SweepRunner: budget roi_c"),
              W, "SweepRunner: budget roi_c_w"),
          sizeof(float), "SweepRunner: budget roi_c bytes");
      if (b > max_roi_c_bytes) max_roi_c_bytes = b;
    }
  }
  add_bytes(max_tgt_x_roi_bytes);
  add_bytes(pre_.net_can_2step_csr
                ? detail::checked_mul(size_t{2u}, max_roi_c_bytes,
                                      "SweepRunner: budget roi_c+roi_c2")
                : max_roi_c_bytes);

  size_t max_node_obs_bytes = 0u;
  size_t max_mon_sample_bytes = 0u;
  for (const CompiledMonitor &cm : plan_->monitors) {
    const size_t sample_elems = detail::checked_mul(
        detail::checked_mul(static_cast<size_t>(cm.n_voi),
                            static_cast<size_t>(cm.n_space),
                            "SweepRunner: budget mon scratch sample"),
        static_cast<size_t>(cm.n_out_modes),
        "SweepRunner: budget mon scratch sample");
    const size_t src_elems = detail::checked_mul(
        detail::checked_mul(static_cast<size_t>(cm.n_voi),
                            static_cast<size_t>(cm.src_n_nodes),
                            "SweepRunner: budget mon scratch src"),
        static_cast<size_t>(cm.n_out_modes),
        "SweepRunner: budget mon scratch src");
    const size_t samp_b = detail::checked_mul(
        std::max(sample_elems, src_elems), sizeof(float),
        "SweepRunner: budget mon_sample_buf");
    if (samp_b > max_mon_sample_bytes) max_mon_sample_bytes = samp_b;
    if (cm.kind == MonitorKind::SpatialAverage) {
      const size_t obs_b = detail::checked_mul(
          src_elems, sizeof(float), "SweepRunner: budget node_obs_buf");
      if (obs_b > max_node_obs_bytes) max_node_obs_bytes = obs_b;
    }
  }
  add_bytes(max_node_obs_bytes);
  add_bytes(detail::checked_mul(size_t{2u}, max_mon_sample_bytes,
                                "SweepRunner: budget mon_sample+tmp_drain"));

  // 4. Feature buffers & Tier-2 WelchPsdResult + OrderStatsResult scratch
  if (!pre_.unique_feature_names.empty()) {
    size_t max_t2_temp_bytes = 0u;
    size_t max_online_tmp_bytes = 0u;
    for (size_t slot = 0; slot < pre_.feature_monitor_indices.size(); ++slot) {
      const int fmi = pre_.feature_monitor_indices[slot];
      const CompiledMonitor &fm = plan_->monitors[static_cast<size_t>(fmi)];
      const int n_sp_eff = pre_.feat_mon_n_space_eff[slot];
      const size_t n_series_raw = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(fm.n_voi),
                              static_cast<size_t>(fm.n_space),
                              "SweepRunner: budget feat n_series_raw"),
          static_cast<size_t>(fm.n_out_modes),
          "SweepRunner: budget feat n_series_raw");
      const size_t n_series = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(fm.n_voi),
                              static_cast<size_t>(n_sp_eff),
                              "SweepRunner: budget feat n_series"),
          static_cast<size_t>(fm.n_out_modes),
          "SweepRunner: budget feat n_series");
      const size_t n_emit = static_cast<size_t>(pre_.feat_mon_w_len[slot]);
      const size_t n_win = static_cast<size_t>(pre_.n_windows);
      if (!pre_.needs_tier2) {
        const size_t sw_raw = detail::checked_mul(
            n_series_raw, W, "SweepRunner: budget online n_series_raw*W");
        const size_t sw = detail::checked_mul(
            n_series, W, "SweepRunner: budget online n_series*W");
        add_bytes(detail::checked_mul(sw_raw, sizeof(float),
                                      "SweepRunner: budget online_obs_row"));
        if (cfg_.feature_params.spatial_reduction !=
            tvb::SpatialReduction::None) {
          add_bytes(detail::checked_mul(sw, sizeof(float),
                                        "SweepRunner: budget spatial_obs"));
        }
        if (pre_.has_t1_stats) {
          const size_t accum_b = detail::checked_mul(
              n_win,
              sweep_detail::checked_add(
                  detail::checked_mul(
                      detail::checked_mul(size_t{12u}, sw,
                                          "SweepRunner: budget online accum"),
                      sizeof(double), "SweepRunner: budget online accum b"),
                  sw, "SweepRunner: budget online nonfinite"),
              "SweepRunner: budget win t1");
          add_bytes(accum_b);
        }
        if (pre_.has_peaks) {
          const size_t peak_b = detail::checked_mul(
              n_win,
              sweep_detail::checked_add(
                  detail::checked_mul(
                      detail::checked_mul(size_t{6u}, sw,
                                          "SweepRunner: budget peak accum"),
                      sizeof(double), "SweepRunner: budget peak accum b"),
                  sw, "SweepRunner: budget peak nonfinite"),
              "SweepRunner: budget win peak");
          add_bytes(peak_b);
        }
        if (pre_.has_fc) {
          const size_t ngw = detail::checked_mul(
              static_cast<size_t>(fm.n_voi) *
                  static_cast<size_t>(fm.n_out_modes),
              W, "SweepRunner: budget fc ngw");
          const size_t n_pairs =
              (n_sp_eff >= 2)
                  ? (detail::checked_mul(static_cast<size_t>(n_sp_eff),
                                         static_cast<size_t>(n_sp_eff - 1),
                                         "SweepRunner: budget fc n_pairs") /
                     2u)
                  : 0u;
          const size_t fc_elems = sweep_detail::checked_add(
              detail::checked_mul(size_t{2u}, sw,
                                  "SweepRunner: budget fc mean+m2"),
              detail::checked_mul(ngw, n_pairs,
                                  "SweepRunner: budget fc C_tril"),
              "SweepRunner: budget fc elems");
          const size_t fc_b = detail::checked_mul(
              n_win,
              detail::checked_mul(fc_elems, sizeof(double),
                                  "SweepRunner: budget fc bytes"),
              "SweepRunner: budget win fc");
          add_bytes(fc_b);
        }
        const size_t tmp_b = detail::checked_mul(
            detail::checked_mul(
                static_cast<size_t>(std::max(1, pre_.max_t1_components)), sw,
                "SweepRunner: budget online_tmp"),
            sizeof(double), "SweepRunner: budget online_tmp bytes");
        if (tmp_b > max_online_tmp_bytes) max_online_tmp_bytes = tmp_b;
      } else {
        const size_t ns_batch = n_series;
        if (!cfg_.retain_traces) {
          const size_t w_ns = detail::checked_mul(
              W, n_series, "SweepRunner: budget tier2 W*n_series");
          const size_t ts_elems = detail::checked_mul(
              w_ns, n_emit, "SweepRunner: budget worker_ts_buf");
          add_bytes(detail::checked_mul(ts_elems, sizeof(float),
                                        "SweepRunner: budget worker_ts_buf bytes"));
        } else {
          const size_t ts_elems = detail::checked_mul(
              n_series_raw, n_emit, "SweepRunner: budget row_ts_buf");
          add_bytes(detail::checked_mul(ts_elems, sizeof(float),
                                        "SweepRunner: budget row_ts_buf bytes"));
        }
        size_t slot_temp = 0u;
        if (pre_.has_t1_stats && ns_batch > 0u && n_emit > 0u) {
          const size_t t1_b = sweep_detail::checked_add(
              detail::checked_mul(
                  detail::checked_mul(size_t{12u}, ns_batch,
                                      "SweepRunner: budget t1 temp"),
                  sizeof(double), "SweepRunner: budget t1 temp bytes"),
              ns_batch, "SweepRunner: budget t1 nf");
          slot_temp = sweep_detail::checked_add(
              slot_temp, t1_b, "SweepRunner: budget slot_temp");
        }
        if (pre_.has_order && ns_batch > 0u && n_emit > 0u) {
          const size_t hist_b = detail::checked_mul(
              static_cast<size_t>(std::max(1, cfg_.feature_params.bins)),
              sizeof(int), "SweepRunner: budget entropy hist");
          const size_t ord_b = sweep_detail::checked_add(
              sweep_detail::checked_add(
                  detail::checked_mul(
                      detail::checked_mul(size_t{5u}, ns_batch,
                                          "SweepRunner: budget order res"),
                      sizeof(double), "SweepRunner: budget order res bytes"),
                  detail::checked_mul(
                      detail::checked_mul(size_t{2u}, n_emit,
                                          "SweepRunner: budget order work+dev"),
                      sizeof(double), "SweepRunner: budget order sort buf"),
                  "SweepRunner: budget order sum"),
              hist_b, "SweepRunner: budget order+hist");
          slot_temp = sweep_detail::checked_add(
              slot_temp, ord_b, "SweepRunner: budget slot_temp");
        }
        if (pre_.has_welch_psd && ns_batch > 0u && n_emit > 0u) {
          const size_t nf =
              static_cast<size_t>(std::max(0, pre_.feat_mon_n_freq[slot]));
          const size_t n_sel =
              static_cast<size_t>(std::max(0, pre_.feat_mon_n_welch_sel[slot]));
          const size_t psd_copies =
              pre_.has_psd_raw ? sweep_detail::checked_add(
                                     size_t{1u}, n_win,
                                     "SweepRunner: budget psd_raw copies")
                               : size_t{1u};
          const size_t psd_b = sweep_detail::checked_add(
              detail::checked_mul(
                  detail::checked_mul(
                      detail::checked_mul(psd_copies, ns_batch,
                                          "SweepRunner: budget welch psd copies"),
                      nf, "SweepRunner: budget welch psd"),
                  sizeof(double), "SweepRunner: budget welch psd bytes"),
              ns_batch, "SweepRunner: budget welch nf");
          slot_temp = sweep_detail::checked_add(
              slot_temp, psd_b, "SweepRunner: budget slot_temp");
          for (const std::string &fn : pre_.unique_feature_names) {
            if (fn == "welch_psd") {
              const size_t wpsd_b = detail::checked_mul(
                  n_win,
                  detail::checked_mul(
                      detail::checked_mul(n_sel, ns_batch,
                                          "SweepRunner: budget welch_psd outs"),
                      sizeof(double),
                      "SweepRunner: budget welch_psd outs bytes"),
                  "SweepRunner: budget welch_psd outs win");
              slot_temp = sweep_detail::checked_add(
                  slot_temp, wpsd_b, "SweepRunner: budget slot_temp welch_psd");
            } else if (fn == "spectrum_moments") {
              const size_t sm_comp =
                  static_cast<size_t>(cfg_.feature_params.order) + 1u;
              const size_t sm_b = detail::checked_mul(
                  detail::checked_mul(sm_comp, ns_batch,
                                      "SweepRunner: budget spectrum_moments"),
                  sizeof(double), "SweepRunner: budget spectrum_moments bytes");
              slot_temp = sweep_detail::checked_add(
                  slot_temp, sm_b, "SweepRunner: budget slot_temp sm");
            }
          }
        }
        if (pre_.has_coh && n_sp_eff >= 2 && ns_batch > 0u && n_emit > 0u) {
          const size_t np_eff =
              detail::checked_mul(static_cast<size_t>(n_sp_eff),
                                  static_cast<size_t>(n_sp_eff - 1),
                                  "SweepRunner: budget coh np_eff") /
              2u;
          const size_t ng = detail::checked_mul(
              static_cast<size_t>(fm.n_voi),
              static_cast<size_t>(fm.n_out_modes),
              "SweepRunner: budget coh ng");
          const size_t n_sel =
              static_cast<size_t>(std::max(0, pre_.feat_mon_n_welch_sel[slot]));
          const size_t coh_traces = detail::checked_mul(
              static_cast<size_t>(n_sp_eff), n_emit,
              "SweepRunner: budget coh traces");
          const size_t coh_pair_sel =
              detail::checked_mul(np_eff, n_sel, "SweepRunner: budget coh pair*sel");
          const size_t coh_grp =
              detail::checked_mul(ng, coh_pair_sel, "SweepRunner: budget coh all_coh_grp");
          const size_t coh_stream = sweep_detail::checked_add(
              detail::checked_mul(
                  size_t{3u},
                  detail::checked_mul(static_cast<size_t>(n_sp_eff), n_sel,
                                      "SweepRunner: budget coh sp*sel"),
                  "SweepRunner: budget coh seg+pxx"),
              detail::checked_mul(size_t{2u}, coh_pair_sel,
                                  "SweepRunner: budget coh pxy_re+im"),
              "SweepRunner: budget coh stream");
          size_t coh_outs = 0u;
          for (const std::string &fn : pre_.unique_feature_names) {
            if (fn == "spectral_coherence") {
              coh_outs = sweep_detail::checked_add(
                  coh_outs,
                  detail::checked_mul(n_win, coh_grp,
                                      "SweepRunner: budget spectral_coherence outs"),
                  "SweepRunner: budget coh outs");
            } else if (fn == "band_coherence") {
              coh_outs = sweep_detail::checked_add(
                  coh_outs,
                  detail::checked_mul(
                      n_win,
                      detail::checked_mul(ng, np_eff,
                                          "SweepRunner: budget band_coherence ng*np"),
                      "SweepRunner: budget band_coherence outs"),
                  "SweepRunner: budget coh outs");
            }
          }
          const size_t coh_elems = sweep_detail::checked_add(
              sweep_detail::checked_add(coh_traces, coh_grp,
                                        "SweepRunner: budget coh sum1"),
              sweep_detail::checked_add(coh_stream, coh_outs,
                                        "SweepRunner: budget coh sum2"),
              "SweepRunner: budget coh total");
          const size_t coh_b = detail::checked_mul(
              coh_elems, sizeof(double), "SweepRunner: budget coh bytes");
          slot_temp = sweep_detail::checked_add(
              slot_temp, coh_b, "SweepRunner: budget slot_temp coh");
        }
        if (pre_.has_stft && ns_batch > 0u && n_emit > 0u) {
          const auto &sh = pre_.feat_mon_stft_shapes[slot];
          const size_t stft_b = detail::checked_mul(
              n_win,
              detail::checked_mul(
                  static_cast<size_t>(std::max(0, sh.first)),
                  detail::checked_mul(static_cast<size_t>(std::max(0, sh.second)),
                                      sizeof(double),
                                      "SweepRunner: budget stft bytes"),
                  "SweepRunner: budget stft row"),
              "SweepRunner: budget stft win");
          slot_temp = sweep_detail::checked_add(
              slot_temp, stft_b, "SweepRunner: budget slot_temp stft");
        }
        if (pre_.has_fc && n_sp_eff >= 2 && n_emit >= 2) {
          const size_t n_pairs =
              detail::checked_mul(static_cast<size_t>(n_sp_eff),
                                  static_cast<size_t>(n_sp_eff - 1),
                                  "SweepRunner: budget tier2 fc n_pairs") /
              2u;
          const size_t ng = detail::checked_mul(
              static_cast<size_t>(fm.n_voi),
              static_cast<size_t>(fm.n_out_modes),
              "SweepRunner: budget tier2 fc ng");
          const size_t grp_tr = detail::checked_mul(
              static_cast<size_t>(n_sp_eff), n_emit,
              "SweepRunner: budget tier2 fc group_traces");
          const size_t all_tril =
              detail::checked_mul(ng, n_pairs, "SweepRunner: budget tier2 all_fc_tril");
          const size_t slice_work = sweep_detail::checked_add(
              detail::checked_mul(size_t{4u}, static_cast<size_t>(n_sp_eff),
                                  "SweepRunner: budget tier2 fc slice"),
              n_pairs, "SweepRunner: budget tier2 fc slice");
          const size_t fc_elems = sweep_detail::checked_add(
              sweep_detail::checked_add(grp_tr, all_tril,
                                        "SweepRunner: budget tier2 fc sum"),
              slice_work, "SweepRunner: budget tier2 fc sum");
          slot_temp = sweep_detail::checked_add(
              slot_temp,
              detail::checked_mul(fc_elems, sizeof(double),
                                  "SweepRunner: budget tier2 fc bytes"),
              "SweepRunner: budget slot_temp fc");
        }
        if (pre_.has_fcd && n_sp_eff >= 3 &&
            n_emit >= static_cast<size_t>(cfg_.feature_params.fcd_win_samples)) {
          const size_t n_pairs =
              detail::checked_mul(static_cast<size_t>(n_sp_eff),
                                  static_cast<size_t>(n_sp_eff - 1),
                                  "SweepRunner: budget fcd n_pairs") /
              2u;
          const size_t fcd_win =
              static_cast<size_t>(cfg_.feature_params.fcd_win_samples);
          const size_t fcd_step =
              static_cast<size_t>(cfg_.feature_params.fcd_step_samples);
          const size_t n_fcd_win = (n_emit - fcd_win) / fcd_step + 1u;
          const size_t n_fcd_pairs =
              (n_fcd_win >= 2u)
                  ? (detail::checked_mul(n_fcd_win, n_fcd_win - 1u,
                                         "SweepRunner: budget fcd pairs") /
                     2u)
                  : 0u;
          const size_t grp_tr = detail::checked_mul(
              static_cast<size_t>(n_sp_eff), n_emit,
              "SweepRunner: budget fcd group_traces");
          const size_t fc_vecs =
              detail::checked_mul(n_fcd_win, n_pairs, "SweepRunner: budget fcd fc_vecs");
          const size_t fcd_elems = sweep_detail::checked_add(
              sweep_detail::checked_add(grp_tr, fc_vecs,
                                        "SweepRunner: budget fcd sum"),
              sweep_detail::checked_add(
                  detail::checked_mul(size_t{2u}, n_fcd_win,
                                      "SweepRunner: budget fcd stats"),
                  n_fcd_pairs, "SweepRunner: budget fcd sum"),
              "SweepRunner: budget fcd elems");
          slot_temp = sweep_detail::checked_add(
              slot_temp,
              detail::checked_mul(fcd_elems, sizeof(double),
                                  "SweepRunner: budget fcd bytes"),
              "SweepRunner: budget slot_temp fcd");
        }
        if (pre_.has_kura && n_sp_eff >= 2 && n_emit >= 2) {
          const size_t grp_tr = detail::checked_mul(
              static_cast<size_t>(n_sp_eff), n_emit,
              "SweepRunner: budget kura group_traces");
          const size_t dft_elems = detail::checked_mul(
              size_t{24u}, n_emit, "SweepRunner: budget kura dft");
          const size_t kura_elems = sweep_detail::checked_add(
              grp_tr, dft_elems, "SweepRunner: budget kura sum");
          slot_temp = sweep_detail::checked_add(
              slot_temp,
              detail::checked_mul(kura_elems, sizeof(double),
                                  "SweepRunner: budget kura bytes"),
              "SweepRunner: budget slot_temp kura");
        }
        if (slot_temp > max_t2_temp_bytes) {
          max_t2_temp_bytes = slot_temp;
        }
      }
    }
    add_bytes(max_online_tmp_bytes);
    add_bytes(max_t2_temp_bytes);
  }
  return total;
}

void SweepRunner::validate_and_prepare() {
  sweep_detail::validate_sweep_config_basic(cfg_);
  resolved_device_ =
      sweep_detail::resolve_sweep_execution_device(*net_, cfg_, *gpu_ctx_);
  sweep_detail::init_precomputed_subnet_metadata(*net_, *plan_, pre_);
  sweep_detail::validate_and_bucket_overrides(*net_, *plan_, cfg_, pre_);
  sweep_detail::validate_initial_states_and_monitors(*net_, *plan_, cfg_, pre_);
  sweep_detail::compute_fastpath_eligibility(*net_, pre_);

  std::vector<std::vector<double>> planned_mon_freqs;
  sweep_detail::plan_sweep_features(*plan_, cfg_, pre_, planned_mon_freqs);

  // Enforce FULL per-worker scratch memory budget unconditionally BEFORE
  // allocating any monitor trace or feature result buffers (G4/G5).
  const size_t estimated_worker_bytes = estimate_worker_bytes();
  if (estimated_worker_bytes > cfg_.worker_scratch_budget_bytes) {
    throw std::runtime_error(
        "SweepRunner: estimated per-worker scratch (" +
        std::to_string(estimated_worker_bytes) +
        " bytes) exceeds worker_scratch_budget_bytes (" +
        std::to_string(cfg_.worker_scratch_budget_bytes) + " bytes)");
  }

  sweep_detail::allocate_sweep_result_buffers(
      *plan_, cfg_, pre_, resolved_device_, std::move(planned_mon_freqs),
      result_);

  config_hash_ = compute_config_hash();
  sweep_experiment_hash_ = compute_full_sweep_experiment_hash();

  const size_t n_groups =
      (static_cast<size_t>(cfg_.n_sweep) + static_cast<size_t>(cfg_.width) - 1u) /
      static_cast<size_t>(cfg_.width);
  completed_groups_.assign(n_groups, 0u);
  done_.store(false, std::memory_order_release);
}

void SweepRunner::zero_group_outputs(size_t g) {
  const size_t base = g * static_cast<size_t>(cfg_.width);
  const size_t active = static_cast<size_t>(group_active_lanes(g));
  if (active == 0u) return;
  if (base + active <= result_.had_non_finite.size()) {
    std::fill(result_.had_non_finite.begin() + static_cast<std::ptrdiff_t>(base),
              result_.had_non_finite.begin() +
                  static_cast<std::ptrdiff_t>(base + active),
              uint8_t{0});
  }
  for (auto &mo : result_.monitor_outputs) {
    if (!mo.retained || mo.data.empty()) continue;
    const size_t row_stride =
        static_cast<size_t>(mo.n_emit) * static_cast<size_t>(mo.n_voi) *
        static_cast<size_t>(mo.n_space) * static_cast<size_t>(mo.n_modes);
    if (row_stride == 0u) continue;
    const size_t off = base * row_stride;
    const size_t count = active * row_stride;
    if (off + count <= mo.data.size()) {
      std::fill(mo.data.begin() + static_cast<std::ptrdiff_t>(off),
                mo.data.begin() + static_cast<std::ptrdiff_t>(off + count),
                0.0f);
    }
  }
  const double nan_v = std::numeric_limits<double>::quiet_NaN();
  auto reset_feat_vec = [&](std::vector<SweepFeatureOutput> &fvec) {
    for (auto &fo : fvec) {
      if (fo.data.empty() || fo.n_sweep <= 0) continue;
      const size_t row_stride = fo.data.size() / static_cast<size_t>(fo.n_sweep);
      if (row_stride == 0u) continue;
      const size_t off = base * row_stride;
      const size_t count = active * row_stride;
      if (off + count <= fo.data.size()) {
        std::fill(fo.data.begin() + static_cast<std::ptrdiff_t>(off),
                  fo.data.begin() + static_cast<std::ptrdiff_t>(off + count),
                  nan_v);
      }
    }
  };
  reset_feat_vec(result_.features);
  for (auto &mf : result_.monitor_features) {
    reset_feat_vec(mf);
  }
}

}  // namespace tvb::ir
