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

#include "tvb/sim/tvb_compiled_network.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tvb::ir {

namespace {

int validate_neural_ode_dims(const NeuralOdeSpec &spec) {
  if (spec.n_svar < 1 || spec.n_svar > TVB_NEURAL_ODE_MAX_OUT) {
    throw std::invalid_argument(
        "NeuralOdeSpec: n_svar must be in [1, " +
        std::to_string(TVB_NEURAL_ODE_MAX_OUT) + "]");
  }
  if (spec.n_cvar < 0 || spec.n_cvar > TVB_NEURAL_ODE_MAX_IN) {
    throw std::invalid_argument(
        "NeuralOdeSpec: n_cvar must be in [0, " +
        std::to_string(TVB_NEURAL_ODE_MAX_IN) + "]");
  }
  if (spec.n_lc < 0 || spec.n_lc > 8) {
    throw std::invalid_argument("NeuralOdeSpec: n_lc must be in [0, 8]");
  }
  if (spec.n_parm < 0 || spec.n_parm > TVB_NEURAL_ODE_MAX_IN) {
    throw std::invalid_argument(
        "NeuralOdeSpec: n_parm must be in [0, " +
        std::to_string(TVB_NEURAL_ODE_MAX_IN) + "]");
  }
  const int d_in = spec.n_svar + spec.n_cvar + spec.n_lc + spec.n_parm;
  if (d_in < 1 || d_in > TVB_NEURAL_ODE_MAX_IN) {
    throw std::invalid_argument(
        "NeuralOdeSpec: total input dim (n_svar + n_cvar + n_lc + n_parm) must be in [1, " +
        std::to_string(TVB_NEURAL_ODE_MAX_IN) + "]");
  }
  if (spec.hidden_dims.empty() ||
      static_cast<int>(spec.hidden_dims.size()) >
          TVB_NEURAL_ODE_MAX_LAYERS - 1) {
    throw std::invalid_argument(
        "NeuralOdeSpec: hidden_dims length must be in [1, " +
        std::to_string(TVB_NEURAL_ODE_MAX_LAYERS - 1) + "]");
  }
  if (!detail::is_valid_neural_ode_activation(spec.activation)) {
    throw std::invalid_argument("NeuralOdeSpec: invalid activation");
  }
  if (!std::isfinite(spec.leaky_slope)) {
    throw std::invalid_argument("NeuralOdeSpec: leaky_slope must be finite");
  }
  if (!spec.parm_names.empty() &&
      spec.parm_names.size() != static_cast<size_t>(spec.n_parm)) {
    throw std::invalid_argument(
        "NeuralOdeSpec: parm_names length must be 0 or n_parm");
  }
  return d_in;
}

void pack_neural_ode_norms(const NeuralOdeSpec &spec, int d_in,
                           CompiledNeuralOde &out) {
  const bool has_in_m = !spec.in_mean.empty();
  const bool has_in_s = !spec.in_inv_std.empty();
  if (has_in_m || has_in_s) {
    if (spec.in_mean.size() != static_cast<size_t>(d_in) ||
        spec.in_inv_std.size() != static_cast<size_t>(d_in)) {
      throw std::invalid_argument(
          "NeuralOdeSpec: in_mean and in_inv_std must both have length d_in");
    }
    for (size_t k = 0; k < static_cast<size_t>(d_in); ++k) {
      if (!std::isfinite(spec.in_mean[k]) ||
          !std::isfinite(spec.in_inv_std[k]) || spec.in_inv_std[k] <= 0.0f) {
        throw std::invalid_argument(
            "NeuralOdeSpec: in_mean must be finite and in_inv_std must be finite and > 0");
      }
    }
    out.in_mean = spec.in_mean;
    out.in_inv_std = spec.in_inv_std;
  }

  const bool has_out_s = !spec.out_scale.empty();
  const bool has_out_b = !spec.out_bias.empty();
  if (has_out_s || has_out_b) {
    if (spec.out_scale.size() != static_cast<size_t>(spec.n_svar) ||
        spec.out_bias.size() != static_cast<size_t>(spec.n_svar)) {
      throw std::invalid_argument(
          "NeuralOdeSpec: out_scale and out_bias must both have length n_svar");
    }
    for (size_t k = 0; k < static_cast<size_t>(spec.n_svar); ++k) {
      if (!std::isfinite(spec.out_scale[k]) ||
          !std::isfinite(spec.out_bias[k])) {
        throw std::invalid_argument(
            "NeuralOdeSpec: out_scale and out_bias must be finite");
      }
    }
    out.out_scale = spec.out_scale;
    out.out_bias = spec.out_bias;
  }
}

void validate_subnet_basics(const SubnetSpec &in) {
  if (in.n_nodes <= 0) {
    throw std::invalid_argument("compile_network: subnet n_nodes must be > 0");
  }
  if (in.n_modes <= 0) {
    throw std::invalid_argument("compile_network: subnet n_modes must be > 0");
  }
  if (!std::isfinite(in.dt) || in.dt <= 0.0) {
    throw std::invalid_argument(
        "compile_network: subnet dt must be finite and > 0");
  }
  const float dt_f32_check = static_cast<float>(in.dt);
  if (!std::isfinite(dt_f32_check) || dt_f32_check <= 0.0f) {
    throw std::invalid_argument(
        "compile_network: subnet dt narrows to non-finite or non-positive float32");
  }
  if (!detail::valid_integrator(in.integrator)) {
    throw std::invalid_argument("compile_network: invalid integrator kind");
  }
  if (!detail::valid_accum_mode(in.accum_mode)) {
    throw std::invalid_argument("compile_network: invalid accum_mode");
  }
  if (in.min_horizon < 0 || in.min_horizon > kMaxHorizon) {
    throw std::invalid_argument(
        "compile_network: subnet min_horizon must be in [0, kMaxHorizon]");
  }
  if (in.custom_kernel != nullptr && in.neural_ode.has_value()) {
    throw std::invalid_argument(
        "compile_network: subnet cannot specify both custom_kernel and neural_ode");
  }
}

void resolve_custom_kernel_model(const SubnetSpec &in, CompiledSubnet &out,
                                 uint64_t &kernel_fp_out) {
  const CustomDfunDescriptor &ck = *in.custom_kernel;
  if (ck.fn == nullptr) {
    throw std::invalid_argument(
        "compile_network: custom_kernel has null function pointer");
  }
  if (ck.model_id < 100) {
    throw std::invalid_argument(
        "compile_network: custom_kernel model_id must be >= 100");
  }
  if (ck.n_svar < 1 || ck.n_svar > 64) {
    throw std::invalid_argument(
        "compile_network: custom_kernel n_svar must be in [1, 64]");
  }
  if (ck.n_cvar < 0 || ck.n_cvar > 64) {
    throw std::invalid_argument(
        "compile_network: custom_kernel n_cvar must be in [0, 64]");
  }
  if (ck.n_parm < 0) {
    throw std::invalid_argument(
        "compile_network: custom_kernel n_parm must be >= 0");
  }
  if (in.model_id >= 0 && in.model_id != ck.model_id) {
    throw std::invalid_argument(
        "compile_network: subnet model_id mismatches custom_kernel.model_id");
  }
  if (!in.model_name.empty() && !ck.model_name.empty() &&
      in.model_name != ck.model_name) {
    throw std::invalid_argument(
        "compile_network: subnet model_name mismatches custom_kernel.model_name");
  }

  kernel_fp_out = ck.fingerprint;
  out.custom_kernel = in.custom_kernel;
  out.name = in.name;
  out.model_name = !ck.model_name.empty() ? ck.model_name : in.model_name;
  out.model_id = ck.model_id;
  out.n_svar = ck.n_svar;
  out.n_cvar = ck.n_cvar;
  out.n_parm = ck.n_parm;
  out.n_lc_channels = 0;
}

void resolve_neural_ode_model(const SubnetSpec &in, CompiledSubnet &out,
                              uint64_t &kernel_fp_out) {
  CompiledNeuralOde cnode = compile_neural_ode_spec(*in.neural_ode);
  if (in.model_id >= 0 && in.model_id != 13) {
    throw std::invalid_argument(
        "compile_network: subnet model_id must be -1 or 13 (MOD_NEURAL_ODE) for neural_ode");
  }
  if (!in.model_name.empty() && in.model_name != "NeuralODE") {
    throw std::invalid_argument(
        "compile_network: subnet model_name must be empty or 'NeuralODE' for neural_ode");
  }
  detail::Fnv1a64 kfp;
  kfp.update_i32(13);
  kfp.update_str("NeuralODE");
  kfp.update_i32(cnode.desc.n_svar);
  kfp.update_i32(cnode.desc.n_cvar);
  kfp.update_i32(cnode.desc.n_lc);
  kfp.update_i32(cnode.desc.n_parm);
  kfp.update_i32(cnode.desc.n_layers);
  for (int l = 0; l <= cnode.desc.n_layers; ++l) {
    kfp.update_i32(cnode.desc.dims[l]);
  }
  kfp.update_i32(cnode.desc.activation);
  kfp.update_f32(cnode.desc.leaky_slope);
  kfp.update_i32(cnode.desc.has_in_norm);
  kfp.update_i32(cnode.desc.has_out_norm);
  kernel_fp_out = kfp.digest();

  out.name = in.name;
  out.model_name = "NeuralODE";
  out.model_id = 13;
  out.n_svar = cnode.desc.n_svar;
  out.n_cvar = cnode.desc.n_cvar;
  out.n_parm = cnode.desc.n_parm;
  out.n_lc_channels = cnode.desc.n_lc;
  out.has_neural_ode = true;
  out.neural_ode = std::move(cnode);
}

const ModelInfo *resolve_registry_model(const SubnetSpec &in,
                                        const ModelRegistry &reg,
                                        CompiledSubnet &out,
                                        uint64_t &kernel_fp_out) {
  const ModelInfo *mi = nullptr;
  if (in.model_id >= 0) {
    mi = reg.find_by_id(in.model_id);
    if (mi == nullptr) {
      throw std::invalid_argument("compile_network: unknown model_id " +
                                  std::to_string(in.model_id));
    }
    if (!in.model_name.empty() && mi->name != in.model_name) {
      throw std::invalid_argument(
          "compile_network: model_id and model_name mismatch");
    }
  } else if (!in.model_name.empty()) {
    mi = reg.find_by_name(in.model_name);
    if (mi == nullptr) {
      throw std::invalid_argument("compile_network: unknown model_name '" +
                                  in.model_name + "'");
    }
  } else {
    throw std::invalid_argument(
        "compile_network: subnet must specify model_id, model_name, or custom_kernel");
  }

  detail::Fnv1a64 kfp;
  kfp.update_i32(mi->id);
  kfp.update_str(mi->name);
  kfp.update_str(!mi->kernel_def_fingerprint.empty() ? mi->kernel_def_fingerprint
                                                    : mi->signature);
  kernel_fp_out = kfp.digest();

  out.name = in.name;
  out.model_name = mi->name;
  out.model_id = mi->id;
  out.n_svar = mi->n_svar;
  out.n_cvar = mi->n_cvar;
  out.n_parm = mi->n_parm;
  out.n_lc_channels = mi->n_lc_channels;
  if (out.model_id >= kFirstDynamicCustomModelId) {
    out.expr_program = reg.find_expr_program(out.model_id);
    if (out.expr_program == nullptr) {
      throw std::invalid_argument(
          "compile_network: missing ExprProgram for dynamic model_id " +
          std::to_string(out.model_id));
    }
  }
  return mi;
}

void populate_subnet_params(const SubnetSpec &in, size_t total_parm,
                            CompiledSubnet &out) {
  for (float pv : in.params) {
    if (!std::isfinite(pv)) {
      throw std::invalid_argument(
          "compile_network: subnet params must be finite");
    }
  }
  if (out.n_parm == 0) {
    if (!in.params.empty()) {
      throw std::invalid_argument(
          "compile_network: model takes 0 parameters but params is non-empty");
    }
    return;
  }
  if (in.params.size() == static_cast<size_t>(out.n_parm)) {
    out.params.resize(total_parm);
    for (int n = 0; n < out.n_nodes; ++n) {
      std::copy(in.params.begin(), in.params.end(),
                out.params.begin() +
                    static_cast<ptrdiff_t>(static_cast<size_t>(n) *
                                           static_cast<size_t>(out.n_parm)));
    }
    return;
  }
  if (in.params.size() == total_parm) {
    out.params = in.params;
    return;
  }
  throw std::invalid_argument(
      "compile_network: params size must be n_parm or n_nodes * n_parm");
}

void populate_subnet_derived(const SubnetSpec &in, const ModelInfo *mi,
                             CompiledSubnet &out) {
  int expected_derived_size = (mi != nullptr) ? mi->derived_size : 0;
  const bool is_rs_fhn = (out.derived_kind == DerivedKind::ReducedSetFHN);
  const bool is_rs_hr = (out.derived_kind == DerivedKind::ReducedSetHR);
  if (is_rs_fhn || is_rs_hr) {
    const size_t nm = static_cast<size_t>(out.n_modes);
    const size_t nm2 =
        detail::checked_mul(nm, nm, "compile_network: ReducedSet n_modes^2");
    const size_t vec_part = detail::checked_mul(
        is_rs_fhn ? 6u : 12u, nm, "compile_network: ReducedSet derived vec size");
    const size_t mat_part = detail::checked_mul(
        3u, nm2, "compile_network: ReducedSet derived mat size");
    const size_t total_derived = detail::checked_add(
        vec_part, mat_part, "compile_network: ReducedSet derived total size");
    if (total_derived > kMaxDerivedDataFloats ||
        total_derived > static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument(
          "compile_network: ReducedSet derived_size exceeds maximum allowed");
    }
    expected_derived_size = static_cast<int>(total_derived);
  }
  out.derived_size = expected_derived_size;
  if (!in.derived_data.empty()) {
    if (expected_derived_size <= 0 ||
        in.derived_data.size() != static_cast<size_t>(expected_derived_size)) {
      throw std::invalid_argument(
          "compile_network: derived_data size must match model derived_size");
    }
    for (float dv : in.derived_data) {
      if (!std::isfinite(dv)) {
        throw std::invalid_argument(
            "compile_network: derived_data entries must be finite");
      }
    }
    out.derived_data = in.derived_data;
    return;
  }
  if (!is_rs_fhn && !is_rs_hr) {
    return;
  }
  if (mi != nullptr && out.n_nodes > 1 && out.n_parm > 0 &&
      out.params.size() >=
          static_cast<size_t>(out.n_nodes) * static_cast<size_t>(out.n_parm)) {
    for (int n = 1; n < out.n_nodes; ++n) {
      const size_t base =
          static_cast<size_t>(n) * static_cast<size_t>(out.n_parm);
      for (int p = 0; p < out.n_parm; ++p) {
        if (mi->is_derived_recompute_param_idx(p) &&
            out.params[base + static_cast<size_t>(p)] !=
                out.params[static_cast<size_t>(p)]) {
          throw std::invalid_argument(
              "compile_network: ReducedSet* derived parameters must be homogeneous across nodes");
        }
      }
    }
  }
  bool need_derived_compute = (out.n_modes != 3);
  if (!need_derived_compute && mi != nullptr &&
      mi->default_params.size() == static_cast<size_t>(out.n_parm)) {
    for (int n = 0; n < out.n_nodes && !need_derived_compute; ++n) {
      const size_t base =
          static_cast<size_t>(n) * static_cast<size_t>(out.n_parm);
      for (int p = 0; p < out.n_parm; ++p) {
        if (mi->is_derived_recompute_param_idx(p) &&
            out.params[base + static_cast<size_t>(p)] !=
                mi->default_params[static_cast<size_t>(p)]) {
          need_derived_compute = true;
          break;
        }
      }
    }
  } else if (!need_derived_compute) {
    need_derived_compute = true;
  }
  if (need_derived_compute) {
    const float *p0 = out.params.empty() ? nullptr : out.params.data();
    if (!tvb::models::compute_reduced_set_derived(
            out.model_id, out.n_modes, p0, static_cast<size_t>(out.n_parm),
            tvb::models::kDefaultReducedSetNu,
            tvb::models::kDefaultReducedSetNv, true, out.derived_data)) {
      throw std::invalid_argument(
          "compile_network: failed to compute ReducedSet* derived_data");
    }
  }
}

void configure_subnet_codim3_and_hopfield(
    const ModelInfo *mi, const std::vector<ProjectionSpec> &projections,
    size_t subnet_idx, size_t node_modes, CompiledSubnet &out) {
  if ((out.codim3_arc_kind == Codim3ArcKind::Codim3_6 ||
       out.codim3_arc_kind == Codim3ArcKind::Codim3SlowMod_12) &&
      out.n_parm > 0 && !out.params.empty()) {
    const int arc_beg =
        (out.codim3_arc_kind == Codim3ArcKind::Codim3_6) ? 7 : 9;
    const int arc_end =
        (out.codim3_arc_kind == Codim3ArcKind::Codim3_6) ? 13 : 21;
    if (out.n_parm >= arc_end) {
      for (int n = 0; n < out.n_nodes; ++n) {
        float *np = out.params.data() +
                    static_cast<size_t>(n) * static_cast<size_t>(out.n_parm);
        bool all_zero = true;
        for (int k = arc_beg; k < arc_end; ++k) {
          if (np[k] != 0.0f) {
            all_zero = false;
            break;
          }
        }
        if (all_zero) {
          (void)tvb::models::configure_codim3_arc_params(
              out.model_name, out.model_id, np, static_cast<size_t>(out.n_parm));
        }
      }
    }
  }

  // Hopfield(dynamic=True) uses two coupling slots (c_0, c_1).
  if (mi == nullptr || out.model_name != "Hopfield" || out.n_cvar >= 2) {
    return;
  }
  bool need_two_cvars = false;
  for (size_t k = 0; k < mi->parm_names.size(); ++k) {
    if (mi->parm_names[k] == "dynamic") {
      for (int n = 0; n < out.n_nodes; ++n) {
        if (out.params[static_cast<size_t>(n) *
                           static_cast<size_t>(out.n_parm) +
                       k] > 0.5f) {
          need_two_cvars = true;
          break;
        }
      }
      break;
    }
  }
  if (!need_two_cvars) {
    for (const ProjectionSpec &pin : projections) {
      if (pin.tgt_subnet != static_cast<int>(subnet_idx)) continue;
      if (pin.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
        need_two_cvars = true;
        break;
      }
      for (const ChannelSpec &ch : pin.channels) {
        if (ch.tgt_cvar == 1) {
          need_two_cvars = true;
          break;
        }
      }
      if (need_two_cvars) break;
    }
  }
  if (need_two_cvars) {
    out.n_cvar = 2;
    (void)detail::checked_mul(static_cast<size_t>(out.n_cvar), node_modes,
                              "compile_network: coupling size");
  }
}

void compile_subnet_bounds_and_voi(const SubnetSpec &in, size_t node_modes,
                                   CompiledSubnet &out) {
  if (!in.sv_lo.empty() && in.sv_lo.size() != static_cast<size_t>(out.n_svar)) {
    throw std::invalid_argument(
        "compile_network: sv_lo size must be 0 or n_svar");
  }
  if (!in.sv_hi.empty() && in.sv_hi.size() != static_cast<size_t>(out.n_svar)) {
    throw std::invalid_argument(
        "compile_network: sv_hi size must be 0 or n_svar");
  }
  if (!in.sv_lo.empty() || !in.sv_hi.empty()) {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    out.sv_lo = in.sv_lo.empty()
                    ? std::vector<float>(static_cast<size_t>(out.n_svar), qnan)
                    : in.sv_lo;
    out.sv_hi = in.sv_hi.empty()
                    ? std::vector<float>(static_cast<size_t>(out.n_svar), qnan)
                    : in.sv_hi;
    for (int sv = 0; sv < out.n_svar; ++sv) {
      const float lo = out.sv_lo[static_cast<size_t>(sv)];
      const float hi = out.sv_hi[static_cast<size_t>(sv)];
      if ((std::isinf(lo) && lo > 0.0f) || (std::isinf(hi) && hi < 0.0f)) {
        throw std::invalid_argument(
            "compile_network: invalid infinite sv_lo / sv_hi bound");
      }
      if (std::isfinite(lo) && std::isfinite(hi) && lo > hi) {
        throw std::invalid_argument("compile_network: sv_lo > sv_hi");
      }
    }
  }

  for (int cidx : in.clamp_idx) {
    if (cidx < 0 || cidx >= out.n_svar) {
      throw std::out_of_range("compile_network: clamp_idx out of range");
    }
  }
  const size_t expected_clamp = detail::checked_mul(
      in.clamp_idx.size(), node_modes, "compile_network: clamp_val size");
  if (in.clamp_val.size() != expected_clamp) {
    throw std::invalid_argument(
        "compile_network: clamp_val size must equal clamp_idx.size() * n_nodes * n_modes");
  }
  for (float cv : in.clamp_val) {
    if (!std::isfinite(cv)) {
      throw std::invalid_argument(
          "compile_network: clamp_val entries must be finite");
    }
  }
  out.clamp_idx = in.clamp_idx;
  out.clamp_val = in.clamp_val;

  if (in.voi_specs.empty()) {
    out.voi_specs.reserve(static_cast<size_t>(out.n_svar));
    for (int sv = 0; sv < out.n_svar; ++sv) {
      out.voi_specs.push_back(VoiTerm{VoiOp::Select, sv, 0});
    }
  } else {
    out.voi_specs.reserve(in.voi_specs.size());
    for (const VoiTerm &vt : in.voi_specs) {
      if (!detail::valid_voi_op(vt.op)) {
        throw std::invalid_argument("compile_network: invalid VoiOp");
      }
      if (vt.a < 0 || vt.a >= out.n_svar) {
        throw std::out_of_range("compile_network: voi_specs.a out of range");
      }
      if ((vt.op == VoiOp::Sum || vt.op == VoiOp::Diff) &&
          (vt.b < 0 || vt.b >= out.n_svar)) {
        throw std::out_of_range("compile_network: voi_specs.b out of range");
      }
      out.voi_specs.push_back(vt);
    }
  }
}

void compile_subnet_stimuli(const SubnetSpec &in, CompiledSubnet &out) {
  out.stimuli.reserve(in.stimuli.size());
  for (const StimSpec &st : in.stimuli) {
    if (!detail::valid_stim_target(st.target)) {
      throw std::invalid_argument("compile_network: invalid StimTarget");
    }
    if (st.spatial_weights.size() != static_cast<size_t>(out.n_nodes)) {
      throw std::invalid_argument(
          "compile_network: stimulus spatial_weights size != n_nodes");
    }
    for (float sw : st.spatial_weights) {
      if (!std::isfinite(sw)) {
        throw std::invalid_argument(
            "compile_network: stimulus spatial_weights must be finite");
      }
    }
    for (float tv : st.discrete_temporal) {
      if (!std::isfinite(tv)) {
        throw std::invalid_argument(
            "compile_network: stimulus discrete_temporal must be finite");
      }
    }
    if (st.use_analytic_temporal) {
      if (!std::isfinite(st.stim_dt) || st.stim_dt <= 0.0) {
        throw std::invalid_argument(
            "compile_network: analytic stimulus stim_dt must be finite and > 0");
      }
      if (!std::isfinite(st.stim_t0)) {
        throw std::invalid_argument(
            "compile_network: analytic stimulus stim_t0 must be finite");
      }
      if (!detail::is_valid_equation_kind(st.temporal_eq.kind)) {
        throw std::invalid_argument(
            "compile_network: invalid analytic stimulus temporal_eq EquationKind");
      }
      for (double ep : st.temporal_eq.params) {
        if (!std::isfinite(ep)) {
          throw std::invalid_argument(
              "compile_network: analytic stimulus temporal_eq params must be finite");
        }
      }
    }
    const int idx_limit =
        (st.target == StimTarget::CouplingSlot) ? out.n_cvar : out.n_svar;
    for (int tidx : st.target_indices) {
      if (tidx < 0 || tidx >= idx_limit) {
        throw std::out_of_range(
            "compile_network: stimulus target_indices out of range");
      }
    }
    CompiledStim cs;
    cs.target = st.target;
    cs.target_indices = st.target_indices;
    cs.spatial_weights = st.spatial_weights;
    cs.discrete_temporal = st.discrete_temporal;
    cs.discrete_step_offset = st.discrete_step_offset;
    cs.continuous_time = st.continuous_time;
    cs.use_analytic_temporal = st.use_analytic_temporal;
    cs.temporal_eq = st.temporal_eq;
    cs.stim_dt = st.stim_dt;
    cs.stim_t0 = st.stim_t0;
    out.stimuli.push_back(std::move(cs));
  }
}

void compile_subnet_surface_map(const SubnetSpec &in, CompiledSubnet &out) {
  if (!in.node_indices.empty()) {
    if (in.node_indices.size() != static_cast<size_t>(out.n_nodes)) {
      throw std::invalid_argument(
          "compile_network: node_indices size != n_nodes");
    }
    for (int32_t gn : in.node_indices) {
      if (gn < 0) {
        throw std::out_of_range("compile_network: negative node_indices entry");
      }
    }
    out.node_indices = in.node_indices;
  }

  if (in.surface_map.n_rois == 0 && in.surface_map.n_vertices == 0 &&
      in.surface_map.region_mapping.empty()) {
    return;
  }
  if (in.surface_map.n_rois <= 0) {
    throw std::invalid_argument(
        "compile_network: surface_map.n_rois must be > 0");
  }
  if (in.surface_map.n_vertices < 0 ||
      in.surface_map.n_vertices > out.n_nodes) {
    throw std::invalid_argument(
        "compile_network: surface_map.n_vertices must be in [0, n_nodes]");
  }
  if (in.surface_map.region_mapping.size() !=
      static_cast<size_t>(out.n_nodes)) {
    throw std::invalid_argument(
        "compile_network: surface_map.region_mapping size != n_nodes");
  }
  std::vector<int> roi_counts(static_cast<size_t>(in.surface_map.n_rois), 0);
  for (int32_t rm : in.surface_map.region_mapping) {
    if (rm < 0 || rm >= in.surface_map.n_rois) {
      throw std::out_of_range(
          "compile_network: surface_map.region_mapping entry out of range");
    }
    roi_counts[static_cast<size_t>(rm)] += 1;
  }
  out.has_surface_map = true;
  out.n_rois = in.surface_map.n_rois;
  out.n_vertices = in.surface_map.n_vertices;
  out.region_mapping = in.surface_map.region_mapping;
  out.inv_roi_counts.resize(static_cast<size_t>(out.n_rois));
  for (int r = 0; r < out.n_rois; ++r) {
    const int cnt = roi_counts[static_cast<size_t>(r)];
    out.inv_roi_counts[static_cast<size_t>(r)] =
        (cnt > 0) ? (1.0f / static_cast<float>(cnt)) : 0.0f;
  }
}

void compile_subnet_local_coupling(const SubnetSpec &in, const ModelInfo *mi,
                                   CompiledSubnet &out) {
  if (in.local_coupling.indptr.empty() && in.local_coupling.weights.empty() &&
      in.local_coupling.indices.empty() && in.local_coupling.sources.empty()) {
    return;
  }
  if (in.custom_kernel != nullptr) {
    throw std::invalid_argument(
        "compile_network: local_coupling is not supported with custom_kernel");
  }
  if (in.local_coupling.indptr.size() !=
      static_cast<size_t>(out.n_nodes) + 1u) {
    throw std::invalid_argument(
        "compile_network: local_coupling indptr size must be n_nodes + 1");
  }
  if (in.local_coupling.indptr[0] != 0) {
    throw std::invalid_argument(
        "compile_network: local_coupling indptr[0] must be 0");
  }
  for (size_t r = 0; r < static_cast<size_t>(out.n_nodes); ++r) {
    if (in.local_coupling.indptr[r + 1] < in.local_coupling.indptr[r]) {
      throw std::invalid_argument(
          "compile_network: local_coupling indptr must be monotonic");
    }
  }
  const size_t lc_nnz = static_cast<size_t>(in.local_coupling.indptr.back());
  if (in.local_coupling.weights.size() != lc_nnz ||
      in.local_coupling.indices.size() != lc_nnz) {
    throw std::invalid_argument(
        "compile_network: local_coupling weights/indices size must match indptr.back()");
  }
  for (size_t e = 0; e < lc_nnz; ++e) {
    if (in.local_coupling.indices[e] < 0 ||
        in.local_coupling.indices[e] >= out.n_nodes) {
      throw std::out_of_range(
          "compile_network: local_coupling column index out of range");
    }
    if (!std::isfinite(in.local_coupling.weights[e])) {
      throw std::invalid_argument(
          "compile_network: local_coupling weights must be finite");
    }
  }

  std::vector<LocalSourceTerm> lc_sources = in.local_coupling.sources;
  if (lc_sources.empty()) {
    if (mi != nullptr && !mi->local_coupling_sources.empty()) {
      lc_sources.reserve(mi->local_coupling_sources.size());
      for (const auto &m : mi->local_coupling_sources) {
        lc_sources.push_back(LocalSourceTerm{m.kind, m.svar_a, m.svar_b});
      }
    } else if (out.has_neural_ode) {
      if (out.n_lc_channels <= 0) {
        throw std::invalid_argument(
            "compile_network: NeuralODE subnet with local_coupling requires n_lc > 0");
      }
      for (int l = 0; l < out.n_lc_channels; ++l) {
        lc_sources.push_back(LocalSourceTerm{
            LocalSourceKind::StateVar, (l < out.n_svar) ? l : 0, -1});
      }
    } else {
      throw std::invalid_argument(
          "compile_network: local_coupling sources required for model '" +
          out.model_name + "'");
    }
  }

  for (const LocalSourceTerm &st : lc_sources) {
    if (!detail::valid_local_source_kind(st.kind)) {
      throw std::invalid_argument("compile_network: invalid LocalSourceKind");
    }
    if (st.svar_a < 0 || st.svar_a >= out.n_svar) {
      throw std::out_of_range(
          "compile_network: local_coupling source svar_a out of range");
    }
    if (st.kind == LocalSourceKind::StateDiff &&
        (st.svar_b < 0 || st.svar_b >= out.n_svar)) {
      throw std::out_of_range(
          "compile_network: local_coupling source svar_b out of range");
    }
    if (st.kind == LocalSourceKind::LarterBreakspearQV && out.n_parm < 32) {
      throw std::invalid_argument(
          "compile_network: LarterBreakspearQV requires n_parm >= 32");
    }
  }

  if (out.has_neural_ode &&
      static_cast<int>(lc_sources.size()) != out.n_lc_channels) {
    throw std::invalid_argument(
        "compile_network: NeuralODE local_coupling sources count must match n_lc");
  }

  out.has_local_coupling = true;
  out.lc_weights = in.local_coupling.weights;
  out.lc_indices = in.local_coupling.indices;
  out.lc_indptr = in.local_coupling.indptr;
  out.lc_sources = std::move(lc_sources);
}

void compile_subnet_mask_and_noise(const SubnetSpec &in, size_t node_modes,
                                   CompiledSubnet &out) {
  if (in.state_variable_mask.empty()) {
    out.state_variable_mask.assign(static_cast<size_t>(out.n_svar), 1u);
    out.n_int_svar = out.n_svar;
    out.all_svars_integrated = true;
  } else {
    if (in.state_variable_mask.size() != static_cast<size_t>(out.n_svar)) {
      throw std::invalid_argument(
          "compile_network: state_variable_mask size must equal n_svar");
    }
    out.state_variable_mask.resize(static_cast<size_t>(out.n_svar));
    int n_int = 0;
    for (int sv = 0; sv < out.n_svar; ++sv) {
      const uint8_t bit =
          (in.state_variable_mask[static_cast<size_t>(sv)] != 0u) ? 1u : 0u;
      out.state_variable_mask[static_cast<size_t>(sv)] = bit;
      n_int += static_cast<int>(bit);
    }
    if (n_int <= 0) {
      throw std::invalid_argument(
          "compile_network: state_variable_mask must have at least one integrated variable");
    }
    out.n_int_svar = n_int;
    out.all_svars_integrated = (n_int == out.n_svar);
  }

  if (!detail::is_valid_noise_kind(in.noise.kind)) {
    throw std::invalid_argument("compile_network: invalid NoiseKind");
  }
  if (!detail::is_valid_rng_kind(in.noise.rng_kind)) {
    throw std::invalid_argument("compile_network: invalid RngKind");
  }
  if (!detail::is_valid_equation_kind(in.noise.mul_equation.kind)) {
    throw std::invalid_argument(
        "compile_network: invalid noise mul_equation EquationKind");
  }
  for (double p : in.noise.mul_equation.params) {
    if (!std::isfinite(p)) {
      throw std::invalid_argument(
          "compile_network: noise mul_equation params must be finite");
    }
  }
  if (!std::isfinite(in.noise.ntau) || in.noise.ntau < 0.0) {
    throw std::invalid_argument(
        "compile_network: noise ntau must be finite and >= 0");
  }
  for (float v : in.noise.nsig) {
    if (!std::isfinite(v) || v < 0.0f) {
      throw std::invalid_argument(
          "compile_network: noise nsig entries must be finite and >= 0");
    }
  }

  out.noise.kind = in.noise.kind;
  out.noise.rng_kind = in.noise.rng_kind;
  out.noise.seed = in.noise.seed;
  out.noise.has_mt_state = in.noise.has_mt_state;
  out.noise.mt_state = in.noise.mt_state;
  out.noise.ntau = in.noise.ntau;
  out.noise.mul_equation = in.noise.mul_equation;

  if (in.noise.kind == NoiseKind::None) {
    return;
  }
  if (in.noise.has_mt_state && !detail::is_valid_mt_state(in.noise.mt_state)) {
    throw std::invalid_argument(
        "compile_network: invalid noise NumPyMT19937State");
  }

  const size_t state_sz = static_cast<size_t>(out.n_svar) * node_modes;
  const size_t svar_nodes =
      static_cast<size_t>(out.n_svar) * static_cast<size_t>(out.n_nodes);
  const size_t nsig_sz = in.noise.nsig.size();
  out.noise.nsig_full.resize(state_sz, 0.0f);

  if (nsig_sz == state_sz) {
    out.noise.nsig_full = in.noise.nsig;
  } else if (nsig_sz == svar_nodes) {
    for (int sv = 0; sv < out.n_svar; ++sv) {
      for (int j = 0; j < out.n_nodes; ++j) {
        const float v = in.noise.nsig[static_cast<size_t>(sv) *
                                          static_cast<size_t>(out.n_nodes) +
                                      static_cast<size_t>(j)];
        const size_t base =
            (static_cast<size_t>(sv) * static_cast<size_t>(out.n_nodes) +
             static_cast<size_t>(j)) *
            static_cast<size_t>(out.n_modes);
        std::fill_n(out.noise.nsig_full.data() + base, out.n_modes, v);
      }
    }
  } else if (nsig_sz == static_cast<size_t>(out.n_svar)) {
    for (int sv = 0; sv < out.n_svar; ++sv) {
      const float v = in.noise.nsig[static_cast<size_t>(sv)];
      std::fill_n(out.noise.nsig_full.data() +
                      static_cast<size_t>(sv) * node_modes,
                  node_modes, v);
    }
  } else if (nsig_sz == 1u) {
    std::fill(out.noise.nsig_full.begin(), out.noise.nsig_full.end(),
              in.noise.nsig[0]);
  } else if (nsig_sz != 0u) {
    throw std::invalid_argument(
        "compile_network: noise nsig size must be 0, 1, n_svar, n_svar*n_nodes, or n_svar*n_nodes*n_modes");
  }

  const size_t int_state_sz = static_cast<size_t>(out.n_int_svar) * node_modes;
  if (!in.noise.init_eta.empty()) {
    if (in.noise.init_eta.size() != int_state_sz) {
      throw std::invalid_argument(
          "compile_network: noise init_eta size must be 0 or n_int_svar*n_nodes*n_modes");
    }
    for (double e : in.noise.init_eta) {
      if (!std::isfinite(e)) {
        throw std::invalid_argument(
            "compile_network: noise init_eta entries must be finite");
      }
    }
    out.noise.init_eta = in.noise.init_eta;
  }
}

void compile_subnet(size_t subnet_idx, const SubnetSpec &in,
                    const std::vector<ProjectionSpec> &projections,
                    const ModelRegistry &reg, CompiledSubnet &out,
                    uint64_t &kernel_fp_out) {
  validate_subnet_basics(in);

  const ModelInfo *mi = nullptr;
  if (in.custom_kernel != nullptr) {
    resolve_custom_kernel_model(in, out, kernel_fp_out);
  } else if (in.neural_ode.has_value()) {
    resolve_neural_ode_model(in, out, kernel_fp_out);
  } else {
    mi = resolve_registry_model(in, reg, out, kernel_fp_out);
  }

  out.n_nodes = in.n_nodes;
  out.n_modes = in.n_modes;
  out.dt = in.dt;
  out.dt_f32 = static_cast<float>(in.dt);
  out.integrator = in.integrator;
  out.accum_mode = in.accum_mode;
  if (mi != nullptr) {
    out.derived_kind = mi->derived_kind;
    out.codim3_arc_kind = mi->codim3_arc_kind;
    out.substep_policy = mi->substep_policy;
    out.uses_mode_coupling = mi->uses_mode_coupling;
  } else if (out.model_id == 0) {
    out.substep_policy = SubstepPolicy::MprClampSvar0;
  }
  if (in.accum_mode == AccumMode::CompensatedF32) {
    out.effective_compensated_f32 = true;
  } else if (in.accum_mode == AccumMode::Auto) {
    out.effective_compensated_f32 =
        ((mi != nullptr && mi->default_compensated_f32) || out.dt < 0.05);
  } else {
    out.effective_compensated_f32 = false;
  }
  out.min_horizon = in.min_horizon;

  const size_t node_modes =
      detail::checked_mul(static_cast<size_t>(out.n_nodes),
                          static_cast<size_t>(out.n_modes),
                          "compile_network: n_nodes*n_modes");
  (void)detail::checked_mul(static_cast<size_t>(out.n_svar), node_modes,
                            "compile_network: state size");
  (void)detail::checked_mul(static_cast<size_t>(out.n_cvar), node_modes,
                            "compile_network: coupling size");
  const size_t total_parm =
      detail::checked_mul(static_cast<size_t>(out.n_nodes),
                          static_cast<size_t>(out.n_parm),
                          "compile_network: param size");

  populate_subnet_params(in, total_parm, out);
  populate_subnet_derived(in, mi, out);
  configure_subnet_codim3_and_hopfield(mi, projections, subnet_idx, node_modes,
                                       out);
  compile_subnet_bounds_and_voi(in, node_modes, out);
  compile_subnet_stimuli(in, out);
  compile_subnet_surface_map(in, out);
  compile_subnet_local_coupling(in, mi, out);
  compile_subnet_mask_and_noise(in, node_modes, out);
}

void resolve_multirate_and_schedule(CompiledNetwork &net, double dt0) {
  net.dt0 = dt0;
  bool any_multirate = false;
  for (CompiledSubnet &sn : net.subnets) {
    const double ratio = sn.dt / dt0;
    const double rounded = std::round(ratio);
    const double tol = 1e-12 + 1e-9 * std::fabs(rounded);
    if (!std::isfinite(ratio) || rounded < 1.0 ||
        rounded > static_cast<double>(std::numeric_limits<uint32_t>::max()) ||
        std::fabs(ratio - rounded) > tol) {
      throw std::invalid_argument(
          "compile_network: subnet dt must be an exact integer multiple of dt0");
    }
    sn.K = static_cast<uint32_t>(rounded);
    if (sn.K > 1u) any_multirate = true;
  }
  net.is_multirate = any_multirate;

  if (net.coupling_schedule == CouplingStageMode::PerStage) {
    if (any_multirate) {
      throw std::invalid_argument(
          "compile_network: PerStage coupling is incompatible with multi-rate subnets");
    }
    for (const CompiledSubnet &sn : net.subnets) {
      if (sn.integrator == IntegratorKind::RK4) {
        throw std::invalid_argument(
            "compile_network: PerStage coupling is incompatible with RK4 integrator");
      }
    }
  }
}

void validate_projection_basics(const ProjectionSpec &pin, int n_sn) {
  if (pin.src_subnet < 0 || pin.src_subnet >= n_sn) {
    throw std::out_of_range(
        "compile_network: projection src_subnet out of range");
  }
  if (pin.tgt_subnet < 0 || pin.tgt_subnet >= n_sn) {
    throw std::out_of_range(
        "compile_network: projection tgt_subnet out of range");
  }
  if (!detail::valid_coupling_kind(pin.coupling_kind)) {
    throw std::invalid_argument("compile_network: invalid CouplingKind");
  }
  if (!std::isfinite(pin.scale)) {
    throw std::invalid_argument(
        "compile_network: projection scale must be finite");
  }
  if (!std::isfinite(pin.cv) || pin.cv < 0.0f) {
    throw std::invalid_argument(
        "compile_network: projection cv must be finite and >= 0");
  }
  if (!std::isfinite(pin.cv_min) || pin.cv_min < 0.0f) {
    throw std::invalid_argument(
        "compile_network: projection cv_min must be finite and >= 0");
  }
  if (pin.delay_interp != DelayInterp::Nearest &&
      pin.delay_interp != DelayInterp::Linear &&
      pin.delay_interp != DelayInterp::CubicHermite) {
    throw std::invalid_argument("compile_network: invalid DelayInterp");
  }
  if (!detail::valid_space_kind(pin.src_history_space) ||
      !detail::valid_space_kind(pin.tgt_state_space) ||
      !detail::valid_space_kind(pin.csr_row_space) ||
      !detail::valid_space_kind(pin.csr_col_space) ||
      !detail::valid_space_kind(pin.broadcast_space)) {
    throw std::invalid_argument(
        "compile_network: invalid projection SpaceKind");
  }
}

void validate_projection_csr_and_delays(const ProjectionSpec &pin,
                                        CompiledSubnet &src,
                                        const CompiledSubnet &tgt,
                                        int n_csr_rows, int n_csr_cols) {
  if (pin.indptr.size() != static_cast<size_t>(n_csr_rows) + 1u) {
    throw std::invalid_argument(
        "compile_network: projection indptr size must be n_csr_rows + 1");
  }
  if (pin.indptr[0] != 0) {
    throw std::invalid_argument(
        "compile_network: projection indptr[0] must be 0");
  }
  for (size_t r = 0; r < static_cast<size_t>(n_csr_rows); ++r) {
    if (pin.indptr[r + 1] < pin.indptr[r]) {
      throw std::invalid_argument(
          "compile_network: projection indptr must be monotonic");
    }
  }
  const size_t nnz = static_cast<size_t>(pin.indptr.back());
  if (pin.weights.size() != nnz || pin.indices.size() != nnz ||
      pin.idelays.size() != nnz) {
    throw std::invalid_argument(
        "compile_network: projection weights/indices/idelays size must match indptr.back()");
  }
  const bool has_lengths = !pin.lengths.empty();
  if (has_lengths && pin.lengths.size() != nnz) {
    throw std::invalid_argument(
        "compile_network: projection lengths must be empty or match indptr.back()");
  }
  float max_len = 0.0f;
  for (float lv : pin.lengths) {
    if (!std::isfinite(lv) || lv < 0.0f) {
      throw std::invalid_argument(
          "compile_network: projection lengths must be finite and >= 0");
    }
    if (lv > max_len) max_len = lv;
  }
  for (size_t e = 0; e < nnz; ++e) {
    if (pin.indices[e] < 0 || pin.indices[e] >= n_csr_cols) {
      throw std::out_of_range(
          "compile_network: projection source index out of range");
    }
    if (!std::isfinite(pin.weights[e])) {
      throw std::invalid_argument(
          "compile_network: projection weights must be finite");
    }
    if (pin.idelays[e] < 0) {
      throw std::invalid_argument(
          "compile_network: negative projection idelay");
    }
    if (pin.idelays[e] >= (1 << 29)) {
      throw std::invalid_argument(
          "compile_network: projection idelay exceeds maximum allowed (2^29 - 1)");
    }
    if (pin.idelays[e] > src.max_idelay) {
      src.max_idelay = pin.idelays[e];
    }
  }
  if (has_lengths &&
      (pin.delay_interp != DelayInterp::Nearest || pin.cv_min > 0.0f)) {
    const float cv_eff =
        (pin.cv_min > 0.0f)
            ? ((pin.cv > 0.0f) ? std::min(pin.cv, pin.cv_min) : pin.cv_min)
            : pin.cv;
    if (max_len > 0.0f && cv_eff <= 0.0f) {
      throw std::invalid_argument(
          "compile_network: non-zero lengths with cv_min/DelayInterp require cv > 0 or cv_min > 0");
    }
    if (cv_eff > 0.0f && src.dt > 0.0) {
      const double tau_max = static_cast<double>(max_len) /
                             (static_cast<double>(cv_eff) * src.dt);
      const int margin = (pin.delay_interp == DelayInterp::CubicHermite) ? 2
                       : (pin.delay_interp == DelayInterp::Linear) ? 1 : 0;
      if (!std::isfinite(tau_max) || tau_max < 0.0 ||
          tau_max >= static_cast<double>(kMaxHorizon - margin)) {
        throw std::invalid_argument(
            "compile_network: interpolated/min-cv delay exceeds maximum allowed");
      }
      const int d_req = static_cast<int>(std::ceil(tau_max)) + margin;
      if (d_req >= kMaxHorizon) {
        throw std::invalid_argument(
            "compile_network: interpolated/min-cv delay exceeds maximum allowed");
      }
      if (d_req > src.max_idelay) {
        src.max_idelay = d_req;
      }
    }
  }
  (void)tgt;
}

CompiledProjection compile_projection(
    const ProjectionSpec &pin, std::vector<CompiledSubnet> &subnets,
    std::vector<bool> &src_uses_node_hist,
    std::vector<bool> &src_uses_roi_hist,
    std::vector<std::vector<int>> &raw_hist_cvars) {
  const int n_sn = static_cast<int>(subnets.size());
  validate_projection_basics(pin, n_sn);

  CompiledSubnet &src = subnets[static_cast<size_t>(pin.src_subnet)];
  const CompiledSubnet &tgt = subnets[static_cast<size_t>(pin.tgt_subnet)];

  if ((pin.src_history_space == SpaceKind::RoiPooled ||
       pin.csr_col_space == SpaceKind::RoiPooled) &&
      !src.has_surface_map) {
    throw std::invalid_argument(
        "compile_network: RoiPooled source space requires surface_map on source subnet");
  }
  if ((pin.tgt_state_space == SpaceKind::RoiPooled ||
       pin.csr_row_space == SpaceKind::RoiPooled) &&
      !tgt.has_surface_map) {
    throw std::invalid_argument(
        "compile_network: RoiPooled target space requires surface_map on target subnet");
  }
  if (pin.csr_col_space != pin.src_history_space) {
    throw std::invalid_argument(
        "compile_network: projection csr_col_space must match src_history_space");
  }
  if (pin.broadcast_space == SpaceKind::RoiPooled) {
    throw std::invalid_argument(
        "compile_network: projection broadcast_space cannot be RoiPooled");
  }

  const bool has_pre = detail::coupling_has_pre(pin.coupling_kind);
  if (has_pre && pin.csr_row_space != pin.tgt_state_space) {
    throw std::invalid_argument(
        "compile_network: projection csr_row_space must match tgt_state_space when coupling has pre-op");
  }

  const size_t src_idx = static_cast<size_t>(pin.src_subnet);
  if (pin.src_history_space == SpaceKind::RoiPooled) {
    src_uses_roi_hist[src_idx] = true;
  } else {
    src_uses_node_hist[src_idx] = true;
  }
  if (src_uses_node_hist[src_idx] && src_uses_roi_hist[src_idx]) {
    throw std::invalid_argument(
        "compile_network: mixed Node and RoiPooled history consumers on same subnet are not supported");
  }

  const int n_csr_rows =
      (pin.csr_row_space == SpaceKind::RoiPooled) ? tgt.n_rois : tgt.n_nodes;
  const int n_csr_cols =
      (pin.csr_col_space == SpaceKind::RoiPooled) ? src.n_rois : src.n_nodes;

  validate_projection_csr_and_delays(pin, src, tgt, n_csr_rows, n_csr_cols);

  if (pin.channels.empty()) {
    throw std::invalid_argument(
        "compile_network: projection channels must be non-empty");
  }
  const size_t min_cp = detail::min_coupling_params(pin.coupling_kind);
  if (pin.coupling_params.size() < min_cp) {
    throw std::invalid_argument(
        "compile_network: insufficient coupling_params for CouplingKind");
  }
  for (float cpv : pin.coupling_params) {
    if (!std::isfinite(cpv)) {
      throw std::invalid_argument(
          "compile_network: projection coupling_params must be finite");
    }
  }
  if (pin.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
    if (n_csr_rows != n_csr_cols) {
      throw std::invalid_argument(
          "compile_network: PreSigmoidalClassicDynamic requires square CSR (n_csr_rows == n_csr_cols)");
    }
    if (tgt.n_cvar < 2) {
      throw std::invalid_argument(
          "compile_network: PreSigmoidalClassicDynamic requires target subnet n_cvar >= 2");
    }
  }

  CompiledProjection pout;
  pout.name = pin.name;
  pout.src_subnet = pin.src_subnet;
  pout.tgt_subnet = pin.tgt_subnet;
  pout.is_intra = (pin.src_subnet == pin.tgt_subnet);
  pout.src_history_space = pin.src_history_space;
  pout.tgt_state_space = pin.tgt_state_space;
  pout.csr_row_space = pin.csr_row_space;
  pout.csr_col_space = pin.csr_col_space;
  pout.broadcast_space = pin.broadcast_space;
  pout.n_csr_rows = n_csr_rows;
  pout.n_csr_cols = n_csr_cols;
  pout.weights = pin.weights;
  pout.indices = pin.indices;
  pout.indptr = pin.indptr;
  pout.idelays = pin.idelays;
  pout.lengths = pin.lengths;
  pout.cv = pin.cv;
  pout.cv_min = pin.cv_min;
  pout.delay_interp = pin.delay_interp;
  pout.coupling_kind = pin.coupling_kind;
  pout.has_pre = has_pre;
  pout.scale = pin.scale;
  pout.n_coupling_params_spec = pin.coupling_params.size();

  const size_t cfp_len = std::max<size_t>(pin.coupling_params.size(), 8u);
  pout.coupling_params.assign(cfp_len, 0.0f);
  std::copy(pin.coupling_params.begin(), pin.coupling_params.end(),
            pout.coupling_params.begin());
  if (pin.coupling_kind == CouplingKind::Kuramoto &&
      pin.coupling_params.size() == 1u) {
    pout.coupling_params[1] = 1.0f / static_cast<float>(n_csr_cols);
  }

  const size_t mm_len = detail::checked_mul(
      static_cast<size_t>(src.n_modes), static_cast<size_t>(tgt.n_modes),
      "compile_network: mode_map size");
  if (pin.mode_map.empty()) {
    pout.mode_map.assign(mm_len, 0.0f);
    const int m_min = std::min(src.n_modes, tgt.n_modes);
    for (int m = 0; m < m_min; ++m) {
      pout.mode_map[static_cast<size_t>(m) * static_cast<size_t>(tgt.n_modes) +
                    static_cast<size_t>(m)] = 1.0f;
    }
  } else if (pin.mode_map.size() == mm_len) {
    for (float mv : pin.mode_map) {
      if (!std::isfinite(mv)) {
        throw std::invalid_argument(
            "compile_network: projection mode_map must be finite");
      }
    }
    pout.mode_map = pin.mode_map;
  } else {
    throw std::invalid_argument(
        "compile_network: mode_map size must equal src.n_modes * tgt.n_modes");
  }

  pout.channels.reserve(pin.channels.size());
  for (const ChannelSpec &ch : pin.channels) {
    if (ch.src_cvars.empty()) {
      throw std::invalid_argument(
          "compile_network: channel src_cvars must be non-empty");
    }
    if (pin.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic &&
        ch.src_cvars.size() < 2u) {
      throw std::invalid_argument(
          "compile_network: PreSigmoidalClassicDynamic requires channel src_cvars.size() >= 2");
    }
    if (ch.tgt_cvar < 0 || ch.tgt_cvar >= tgt.n_cvar) {
      throw std::out_of_range(
          "compile_network: channel tgt_cvar out of range");
    }
    if (!std::isfinite(ch.target_scale)) {
      throw std::invalid_argument(
          "compile_network: channel target_scale must be finite");
    }
    int resolved_tgt_state = ch.tgt_state_cvar;
    if (resolved_tgt_state < 0) {
      resolved_tgt_state = 0;
    } else if (resolved_tgt_state >= tgt.n_svar) {
      throw std::out_of_range(
          "compile_network: channel tgt_state_cvar out of range");
    }
    for (int scv : ch.src_cvars) {
      if (scv < 0 || scv >= src.n_svar) {
        throw std::out_of_range(
            "compile_network: channel src_cvar out of range");
      }
      raw_hist_cvars[static_cast<size_t>(pin.src_subnet)].push_back(scv);
    }
    CompiledChannel cch;
    cch.src_cvars = ch.src_cvars;
    cch.tgt_cvar = ch.tgt_cvar;
    cch.target_scale = ch.target_scale;
    cch.tgt_state_cvar = resolved_tgt_state;
    pout.channels.push_back(std::move(cch));
  }
  return pout;
}

void resolve_delays_and_horizons(
    CompiledNetwork &net, const std::vector<bool> &src_uses_roi_hist,
    std::vector<std::vector<int>> &raw_hist_cvars,
    std::vector<CompiledProjection> &validated_projs) {
  std::vector<std::unordered_map<int, int>> svar_to_hist_slot(
      net.subnets.size());
  for (size_t s = 0; s < net.subnets.size(); ++s) {
    CompiledSubnet &sn = net.subnets[s];
    sn.hist_space =
        src_uses_roi_hist[s] ? SpaceKind::RoiPooled : SpaceKind::Node;
    sn.hist_n_nodes =
        (sn.hist_space == SpaceKind::RoiPooled) ? sn.n_rois : sn.n_nodes;
    auto &hc = raw_hist_cvars[s];
    std::sort(hc.begin(), hc.end());
    hc.erase(std::unique(hc.begin(), hc.end()), hc.end());
    sn.hist_cvars = std::move(hc);
    for (size_t slot = 0; slot < sn.hist_cvars.size(); ++slot) {
      svar_to_hist_slot[s][sn.hist_cvars[slot]] = static_cast<int>(slot);
    }
    sn.horizon = std::max(1, std::max(sn.max_idelay + 1, sn.min_horizon));
    sn.H_cap = detail::next_pow2_u32(static_cast<uint64_t>(sn.horizon) + 2u);
    if (sn.min_horizon > 0 &&
        sn.H_cap < static_cast<uint32_t>(sn.min_horizon)) {
      sn.H_cap = detail::next_pow2_u32(static_cast<uint64_t>(sn.min_horizon));
    }
    const size_t hist_node_modes =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t ring_plane = detail::checked_mul(
        sn.hist_cvars.size(), hist_node_modes,
        "compile_network: hist ring plane");
    (void)detail::checked_mul(ring_plane, static_cast<size_t>(sn.H_cap),
                              "compile_network: hist ring size");
  }

  for (CompiledProjection &p : validated_projs) {
    const auto &slot_map = svar_to_hist_slot[static_cast<size_t>(p.src_subnet)];
    for (CompiledChannel &ch : p.channels) {
      ch.hist_cvar_slots.reserve(ch.src_cvars.size());
      for (int scv : ch.src_cvars) {
        ch.hist_cvar_slots.push_back(slot_map.at(scv));
      }
    }
  }
}

void order_compiled_projections(std::vector<CompiledProjection> &validated_projs,
                                int n_sn,
                                std::vector<CompiledProjection> &out_projs) {
  out_projs.reserve(validated_projs.size());
  for (int s = 0; s < n_sn; ++s) {
    for (CompiledProjection &p : validated_projs) {
      if (p.is_intra && p.src_subnet == s) {
        out_projs.push_back(std::move(p));
      }
    }
  }
  for (CompiledProjection &p : validated_projs) {
    if (!p.is_intra) {
      out_projs.push_back(std::move(p));
    }
  }
}

void hash_compiled_subnet(detail::Fnv1a64 &h, const CompiledSubnet &sn,
                          uint64_t kernel_fp) {
  h.update_u64(kernel_fp);
  h.update_u32(sn.custom_kernel ? 1u : 0u);
  h.update_u32(sn.has_neural_ode ? 1u : 0u);
  if (sn.has_neural_ode) {
    h.update_u64(static_cast<uint64_t>(sn.neural_ode.weights.size()));
    for (float v : sn.neural_ode.weights) h.update_f32(v);
    h.update_u64(static_cast<uint64_t>(sn.neural_ode.in_mean.size()));
    for (float v : sn.neural_ode.in_mean) h.update_f32(v);
    h.update_u64(static_cast<uint64_t>(sn.neural_ode.in_inv_std.size()));
    for (float v : sn.neural_ode.in_inv_std) h.update_f32(v);
    h.update_u64(static_cast<uint64_t>(sn.neural_ode.out_scale.size()));
    for (float v : sn.neural_ode.out_scale) h.update_f32(v);
    h.update_u64(static_cast<uint64_t>(sn.neural_ode.out_bias.size()));
    for (float v : sn.neural_ode.out_bias) h.update_f32(v);
  }
  h.update_str(sn.name);
  h.update_str(sn.model_name);
  h.update_i32(sn.model_id);
  h.update_i32(sn.n_svar);
  h.update_i32(sn.n_cvar);
  h.update_i32(sn.n_parm);
  h.update_i32(sn.n_nodes);
  h.update_i32(sn.n_modes);
  h.update_f64(sn.dt);
  h.update_u32(sn.K);
  h.update_i32(static_cast<int32_t>(sn.integrator));
  h.update_i32(static_cast<int32_t>(sn.accum_mode));
  h.update_u32(sn.effective_compensated_f32 ? 1u : 0u);
  h.update_u64(static_cast<uint64_t>(sn.params.size()));
  for (float v : sn.params) h.update_f32(v);
  h.update_u64(static_cast<uint64_t>(sn.derived_data.size()));
  for (float v : sn.derived_data) h.update_f32(v);
  h.update_u64(static_cast<uint64_t>(sn.sv_lo.size()));
  for (float v : sn.sv_lo) h.update_f32(v);
  h.update_u64(static_cast<uint64_t>(sn.sv_hi.size()));
  for (float v : sn.sv_hi) h.update_f32(v);
  h.update_u64(static_cast<uint64_t>(sn.clamp_idx.size()));
  for (int v : sn.clamp_idx) h.update_i32(v);
  h.update_u64(static_cast<uint64_t>(sn.clamp_val.size()));
  for (float v : sn.clamp_val) h.update_f32(v);
  h.update_u64(static_cast<uint64_t>(sn.voi_specs.size()));
  for (const VoiTerm &vt : sn.voi_specs) {
    h.update_i32(static_cast<int32_t>(vt.op));
    h.update_i32(vt.a);
    h.update_i32(vt.b);
  }
  h.update_u64(static_cast<uint64_t>(sn.stimuli.size()));
  for (const CompiledStim &st : sn.stimuli) {
    h.update_i32(static_cast<int32_t>(st.target));
    h.update_u32(st.continuous_time ? 1u : 0u);
    h.update_u32(st.use_analytic_temporal ? 1u : 0u);
    if (st.use_analytic_temporal) {
      h.update_i32(static_cast<int32_t>(st.temporal_eq.kind));
      for (double p : st.temporal_eq.params) h.update_f64(p);
      h.update_f64(st.stim_dt);
      h.update_f64(st.stim_t0);
    }
    h.update_u64(static_cast<uint64_t>(st.target_indices.size()));
    for (int v : st.target_indices) h.update_i32(v);
    h.update_u64(static_cast<uint64_t>(st.spatial_weights.size()));
    for (float v : st.spatial_weights) h.update_f32(v);
  }
  h.update_u64(static_cast<uint64_t>(sn.node_indices.size()));
  for (int32_t v : sn.node_indices) h.update_i32(v);
  h.update_i32(static_cast<int32_t>(sn.hist_space));
  h.update_i32(sn.hist_n_nodes);
  h.update_u64(static_cast<uint64_t>(sn.hist_cvars.size()));
  for (int v : sn.hist_cvars) h.update_i32(v);
  h.update_i32(sn.min_horizon);
  h.update_i32(sn.horizon);
  h.update_u32(sn.H_cap);
  h.update_u32(sn.has_surface_map ? 1u : 0u);
  h.update_i32(sn.n_rois);
  h.update_i32(sn.n_vertices);
  h.update_u64(static_cast<uint64_t>(sn.region_mapping.size()));
  for (int32_t v : sn.region_mapping) h.update_i32(v);
  h.update_u32(sn.has_local_coupling ? 1u : 0u);
  h.update_u64(static_cast<uint64_t>(sn.lc_indptr.size()));
  for (int32_t v : sn.lc_indptr) h.update_i32(v);
  h.update_u64(static_cast<uint64_t>(sn.lc_indices.size()));
  for (int32_t v : sn.lc_indices) h.update_i32(v);
  h.update_u64(static_cast<uint64_t>(sn.lc_weights.size()));
  for (float v : sn.lc_weights) h.update_f32(v);
  h.update_u64(static_cast<uint64_t>(sn.lc_sources.size()));
  for (const LocalSourceTerm &st : sn.lc_sources) {
    h.update_i32(static_cast<int32_t>(st.kind));
    h.update_i32(st.svar_a);
    h.update_i32(st.svar_b);
  }
  h.update_u64(static_cast<uint64_t>(sn.state_variable_mask.size()));
  if (!sn.state_variable_mask.empty()) {
    h.update_bytes(sn.state_variable_mask.data(),
                   sn.state_variable_mask.size());
  }
  h.update_i32(static_cast<int32_t>(sn.noise.kind));
  h.update_i32(static_cast<int32_t>(sn.noise.rng_kind));
  h.update_u64(sn.noise.seed);
  h.update_f64(sn.noise.ntau);
  h.update_u64(static_cast<uint64_t>(sn.noise.nsig_full.size()));
  for (float v : sn.noise.nsig_full) h.update_f32(v);
  h.update_i32(static_cast<int32_t>(sn.noise.mul_equation.kind));
  for (double p : sn.noise.mul_equation.params) h.update_f64(p);
}

void hash_compiled_projection(detail::Fnv1a64 &h, const CompiledProjection &p) {
  h.update_str(p.name);
  h.update_i32(p.src_subnet);
  h.update_i32(p.tgt_subnet);
  h.update_i32(static_cast<int32_t>(p.src_history_space));
  h.update_i32(static_cast<int32_t>(p.tgt_state_space));
  h.update_i32(static_cast<int32_t>(p.csr_row_space));
  h.update_i32(static_cast<int32_t>(p.csr_col_space));
  h.update_i32(static_cast<int32_t>(p.broadcast_space));
  h.update_i32(static_cast<int32_t>(p.coupling_kind));
  h.update_f32(p.scale);
  h.update_u64(static_cast<uint64_t>(p.n_coupling_params_spec));
  for (float v : p.coupling_params) h.update_f32(v);
  h.update_u64(static_cast<uint64_t>(p.mode_map.size()));
  for (float v : p.mode_map) h.update_f32(v);
  h.update_u64(static_cast<uint64_t>(p.channels.size()));
  for (const CompiledChannel &ch : p.channels) {
    h.update_u64(static_cast<uint64_t>(ch.src_cvars.size()));
    for (int v : ch.src_cvars) h.update_i32(v);
    h.update_i32(ch.tgt_cvar);
    h.update_f32(ch.target_scale);
    h.update_i32(ch.tgt_state_cvar);
  }
  h.update_u64(static_cast<uint64_t>(p.indptr.size()));
  for (int32_t v : p.indptr) h.update_i32(v);
  h.update_u64(static_cast<uint64_t>(p.indices.size()));
  for (int32_t v : p.indices) h.update_i32(v);
  h.update_u64(static_cast<uint64_t>(p.idelays.size()));
  for (int32_t v : p.idelays) h.update_i32(v);
  h.update_u64(static_cast<uint64_t>(p.lengths.size()));
  for (float v : p.lengths) h.update_f32(v);
  h.update_f32(p.cv);
  h.update_f32(p.cv_min);
  h.update_i32(static_cast<int32_t>(p.delay_interp));
  h.update_u64(static_cast<uint64_t>(p.weights.size()));
  for (float v : p.weights) h.update_f32(v);
}

uint64_t compute_network_hash(const CompiledNetwork &net) {
  detail::Fnv1a64 h;
  h.update_u32(net.ir_version);
  h.update_i32(static_cast<int32_t>(net.coupling_schedule));
  h.update_i32(static_cast<int32_t>(net.profile));
  h.update_f64(net.dt0);
  h.update_u64(static_cast<uint64_t>(net.subnets.size()));
  for (size_t s = 0; s < net.subnets.size(); ++s) {
    hash_compiled_subnet(h, net.subnets[s], net.subnet_kernel_fingerprints[s]);
  }
  h.update_u64(static_cast<uint64_t>(net.projections.size()));
  for (const CompiledProjection &p : net.projections) {
    hash_compiled_projection(h, p);
  }
  return h.digest();
}

}  // namespace

CompiledNeuralOde compile_neural_ode_spec(const NeuralOdeSpec &spec) {
  const int d_in = validate_neural_ode_dims(spec);

  CompiledNeuralOde out;
  std::memset(&out.desc, 0, sizeof(out.desc));
  out.desc.n_svar = static_cast<int32_t>(spec.n_svar);
  out.desc.n_cvar = static_cast<int32_t>(spec.n_cvar);
  out.desc.n_lc = static_cast<int32_t>(spec.n_lc);
  out.desc.n_parm = static_cast<int32_t>(spec.n_parm);
  out.desc.n_layers = static_cast<int32_t>(spec.hidden_dims.size() + 1u);
  out.desc.dims[0] = static_cast<int32_t>(d_in);
  for (size_t i = 0; i < spec.hidden_dims.size(); ++i) {
    const int h = spec.hidden_dims[i];
    if (h < 1 || h > TVB_NEURAL_ODE_MAX_WIDTH) {
      throw std::invalid_argument(
          "NeuralOdeSpec: hidden layer width must be in [1, " +
          std::to_string(TVB_NEURAL_ODE_MAX_WIDTH) + "]");
    }
    out.desc.dims[i + 1u] = static_cast<int32_t>(h);
  }
  out.desc.dims[out.desc.n_layers] = static_cast<int32_t>(spec.n_svar);

  int32_t off = 0;
  for (int l = 0; l < out.desc.n_layers; ++l) {
    const int32_t in_d = out.desc.dims[l];
    const int32_t out_d = out.desc.dims[l + 1];
    out.desc.w_offsets[l] = off;
    off += out_d * in_d;
    out.desc.b_offsets[l] = off;
    off += out_d;
  }
  out.desc.total_weights = off;
  out.desc.activation = static_cast<int32_t>(spec.activation);
  out.desc.leaky_slope = spec.leaky_slope;

  if (spec.weights.size() != static_cast<size_t>(off)) {
    throw std::invalid_argument(
        "NeuralOdeSpec: weights size (" + std::to_string(spec.weights.size()) +
        ") != expected (" + std::to_string(off) + ")");
  }
  for (float w : spec.weights) {
    if (!std::isfinite(w)) {
      throw std::invalid_argument("NeuralOdeSpec: weights must be finite");
    }
  }
  out.weights = spec.weights;
  if (!spec.parm_names.empty()) {
    out.parm_names = spec.parm_names;
  } else {
    out.parm_names.reserve(static_cast<size_t>(spec.n_parm));
    for (int k = 0; k < spec.n_parm; ++k) {
      out.parm_names.push_back("p" + std::to_string(k));
    }
  }

  pack_neural_ode_norms(spec, d_in, out);
  out.refresh_desc_ptrs();
  return out;
}

void recompute_compiled_subnet_derived(const SubnetSpec &spec_sn,
                                       CompiledSubnet &compiled_sn) {
  (void)spec_sn;
  const bool is_rs_fhn =
      (compiled_sn.derived_kind == DerivedKind::ReducedSetFHN);
  const bool is_rs_hr =
      (compiled_sn.derived_kind == DerivedKind::ReducedSetHR);
  if (is_rs_fhn || is_rs_hr) {
    if (compiled_sn.n_parm <= 0 ||
        compiled_sn.params.size() < static_cast<size_t>(compiled_sn.n_parm)) {
      throw std::invalid_argument(
          "recompute_compiled_subnet_derived: insufficient params for ReducedSet*");
    }
    const ModelInfo *mi = ModelRegistry::instance().find_any_by_id(compiled_sn.model_id);
    if (mi != nullptr && compiled_sn.n_nodes > 1 &&
        compiled_sn.params.size() >= static_cast<size_t>(compiled_sn.n_nodes) *
                                         static_cast<size_t>(compiled_sn.n_parm)) {
      for (int n = 1; n < compiled_sn.n_nodes; ++n) {
        const size_t base =
            static_cast<size_t>(n) * static_cast<size_t>(compiled_sn.n_parm);
        for (int p = 0; p < compiled_sn.n_parm; ++p) {
          if (mi->is_derived_recompute_param_idx(p) &&
              compiled_sn.params[base + static_cast<size_t>(p)] !=
                  compiled_sn.params[static_cast<size_t>(p)]) {
            throw std::invalid_argument(
                "recompute_compiled_subnet_derived: ReducedSet* derived parameters must be homogeneous across nodes");
          }
        }
      }
    }
    if (!tvb::models::compute_reduced_set_derived(
            compiled_sn.model_id, compiled_sn.n_modes,
            compiled_sn.params.data(),
            static_cast<size_t>(compiled_sn.n_parm),
            tvb::models::kDefaultReducedSetNu,
            tvb::models::kDefaultReducedSetNv, true,
            compiled_sn.derived_data)) {
      throw std::invalid_argument(
          "recompute_compiled_subnet_derived: failed to recompute ReducedSet* derived_data");
    }
    compiled_sn.derived_size = static_cast<int>(compiled_sn.derived_data.size());
    return;
  }

  if ((compiled_sn.codim3_arc_kind == Codim3ArcKind::Codim3_6 ||
       compiled_sn.codim3_arc_kind == Codim3ArcKind::Codim3SlowMod_12) &&
      compiled_sn.n_parm > 0 &&
      compiled_sn.params.size() >=
          static_cast<size_t>(compiled_sn.n_nodes) *
              static_cast<size_t>(compiled_sn.n_parm)) {
    for (int n = 0; n < compiled_sn.n_nodes; ++n) {
      float *np = compiled_sn.params.data() +
                  static_cast<size_t>(n) *
                      static_cast<size_t>(compiled_sn.n_parm);
      (void)tvb::models::configure_codim3_arc_params(
          compiled_sn.model_name, compiled_sn.model_id, np,
          static_cast<size_t>(compiled_sn.n_parm));
    }
  }
}

std::shared_ptr<const CompiledNetwork> compile_network(const NetworkSpec &spec) {
  if (spec.subnets.empty()) {
    throw std::invalid_argument("compile_network: subnets must be non-empty");
  }
  if (!detail::valid_schedule(spec.coupling_schedule)) {
    throw std::invalid_argument(
        "compile_network: invalid coupling_schedule");
  }
  if (!detail::valid_profile(spec.profile)) {
    throw std::invalid_argument(
        "compile_network: invalid scientific profile");
  }

  auto net = std::make_shared<CompiledNetwork>();
  net->coupling_schedule = spec.coupling_schedule;
  net->profile = spec.profile;
  net->subnets.resize(spec.subnets.size());
  net->subnet_kernel_fingerprints.resize(spec.subnets.size(), 0u);

  const auto &reg = ModelRegistry::instance();
  double dt0 = std::numeric_limits<double>::infinity();
  for (size_t s = 0; s < spec.subnets.size(); ++s) {
    compile_subnet(s, spec.subnets[s], spec.projections, reg, net->subnets[s],
                   net->subnet_kernel_fingerprints[s]);
    if (net->subnets[s].dt < dt0) {
      dt0 = net->subnets[s].dt;
    }
  }

  resolve_multirate_and_schedule(*net, dt0);

  std::vector<std::vector<int>> raw_hist_cvars(net->subnets.size());
  std::vector<bool> src_uses_node_hist(net->subnets.size(), false);
  std::vector<bool> src_uses_roi_hist(net->subnets.size(), false);
  std::vector<CompiledProjection> validated_projs;
  validated_projs.reserve(spec.projections.size());
  for (const ProjectionSpec &pin : spec.projections) {
    validated_projs.push_back(
        compile_projection(pin, net->subnets, src_uses_node_hist,
                           src_uses_roi_hist, raw_hist_cvars));
  }

  resolve_delays_and_horizons(*net, src_uses_roi_hist, raw_hist_cvars,
                              validated_projs);
  order_compiled_projections(validated_projs,
                             static_cast<int>(net->subnets.size()),
                             net->projections);
  net->network_hash = compute_network_hash(*net);
  return net;
}

uint64_t compute_sweep_experiment_hash(const CompiledNetwork &net) {
  detail::Fnv1a64 h;
  h.update_str("tvb::sweep_experiment_hash::v1");
  h.update_u64(net.network_hash);
  h.update_u64(static_cast<uint64_t>(net.subnet_kernel_fingerprints.size()));
  for (uint64_t fp : net.subnet_kernel_fingerprints) {
    h.update_u64(fp);
  }
  h.update_u64(static_cast<uint64_t>(net.subnets.size()));
  for (const CompiledSubnet &sn : net.subnets) {
    h.update_u64(static_cast<uint64_t>(sn.params.size()));
    for (float v : sn.params) h.update_f32(v);
    h.update_u64(static_cast<uint64_t>(sn.derived_data.size()));
    for (float v : sn.derived_data) h.update_f32(v);

    h.update_i32(static_cast<int32_t>(sn.noise.kind));
    h.update_i32(static_cast<int32_t>(sn.noise.rng_kind));
    h.update_u64(sn.noise.seed);
    h.update_f64(sn.noise.ntau);
    h.update_u64(static_cast<uint64_t>(sn.noise.nsig_full.size()));
    for (float v : sn.noise.nsig_full) h.update_f32(v);
    h.update_i32(static_cast<int32_t>(sn.noise.mul_equation.kind));
    for (double p : sn.noise.mul_equation.params) h.update_f64(p);
    h.update_u32(sn.noise.has_mt_state ? 1u : 0u);
    if (sn.noise.has_mt_state) {
      for (uint32_t kw : sn.noise.mt_state.key) h.update_u32(kw);
      h.update_i32(static_cast<int32_t>(sn.noise.mt_state.pos));
      h.update_i32(static_cast<int32_t>(sn.noise.mt_state.has_gauss));
      h.update_f64(sn.noise.mt_state.cached_gauss);
    }
    h.update_u64(static_cast<uint64_t>(sn.noise.init_eta.size()));
    for (double e : sn.noise.init_eta) h.update_f64(e);

    h.update_u64(static_cast<uint64_t>(sn.stimuli.size()));
    for (const CompiledStim &st : sn.stimuli) {
      h.update_i32(static_cast<int32_t>(st.target));
      h.update_u32(st.continuous_time ? 1u : 0u);
      h.update_u32(st.use_analytic_temporal ? 1u : 0u);
      h.update_f64(st.stim_dt);
      h.update_f64(st.stim_t0);
      h.update_u64(st.discrete_step_offset);
      h.update_i32(static_cast<int32_t>(st.temporal_eq.kind));
      for (double p : st.temporal_eq.params) h.update_f64(p);
      h.update_u64(static_cast<uint64_t>(st.target_indices.size()));
      for (int idx : st.target_indices) h.update_i32(idx);
      h.update_u64(static_cast<uint64_t>(st.spatial_weights.size()));
      for (float w : st.spatial_weights) h.update_f32(w);
      h.update_u64(static_cast<uint64_t>(st.discrete_temporal.size()));
      for (float tv : st.discrete_temporal) h.update_f32(tv);
    }
  }
  return h.digest();
}

}  // namespace tvb::ir
