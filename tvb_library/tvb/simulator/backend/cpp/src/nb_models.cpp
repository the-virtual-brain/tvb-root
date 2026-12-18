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

// Nanobind bindings for TVB C++ IR Layer 0-1 model registry, ExprVm,
// equations, noise, stimuli, coupling, and NeuralODE specs.

#include "nb_binding_common.hpp"

#include "../tvb_rng.hpp"
#include "tvb/models/expr_vm.hpp"
#include "tvb_enums.hpp"
#include "tvb_equations.hpp"
#include "tvb_ir_specs.hpp"
#include "tvb_isa_dispatch.hpp"
#include "tvb_model_registry.hpp"

namespace tvb::ir {

namespace nb = nanobind;

void bind_models(nanobind::module_ &m_ir) {
  using namespace nb_detail;
  using ::tvb::make_owned_array;
  using ::tvb::make_owned_ndarray;
  auto &m = m_ir;

  m.attr("IR_VERSION") = kIrVersion;
  m.def("cpp_executor_supported", &tvb::cpp_executor_supported);

  // -------------------------------------------------------------------------
  // Layer 0: Enums & Model Registry
  // -------------------------------------------------------------------------

  nb::enum_<SpaceKind>(m, "SpaceKind")
      .value("Node", SpaceKind::Node)
      .value("RoiPooled", SpaceKind::RoiPooled);

  nb::enum_<LocalSourceKind>(m, "LocalSourceKind")
      .value("StateVar", LocalSourceKind::StateVar)
      .value("StateDiff", LocalSourceKind::StateDiff)
      .value("LarterBreakspearQV", LocalSourceKind::LarterBreakspearQV);

  nb::enum_<ScientificProfile>(m, "ScientificProfile")
      .value("ClassicCompat", ScientificProfile::ClassicCompat)
      .value("MosaicLegacy", ScientificProfile::MosaicLegacy)
      .value("UnifiedV2", ScientificProfile::UnifiedV2);

  nb::enum_<IntegratorKind>(m, "IntegratorKind")
      .value("Euler", IntegratorKind::Euler)
      .value("EulerStochastic", IntegratorKind::EulerStochastic)
      .value("Heun", IntegratorKind::Heun)
      .value("HeunStochastic", IntegratorKind::HeunStochastic)
      .value("RK4", IntegratorKind::RK4)
      .value("Identity", IntegratorKind::Identity)
      .value("IdentityStochastic", IntegratorKind::IdentityStochastic);

  nb::enum_<CouplingStageMode>(m, "CouplingStageMode")
      .value("OncePerStep", CouplingStageMode::OncePerStep)
      .value("PerStage", CouplingStageMode::PerStage);

  nb::enum_<CouplingKind>(m, "CouplingKind")
      .value("None", CouplingKind::None)
      .value("Linear", CouplingKind::Linear)
      .value("Scaling", CouplingKind::Scaling)
      .value("Sigmoidal", CouplingKind::Sigmoidal)
      .value("Difference", CouplingKind::Difference)
      .value("Kuramoto", CouplingKind::Kuramoto)
      .value("HyperbolicTangent", CouplingKind::HyperbolicTangent)
      .value("SigmoidalJansenRit", CouplingKind::SigmoidalJansenRit)
      .value("PreSigmoidal", CouplingKind::PreSigmoidal)
      .value("SigmoidalJansenRitLegacy", CouplingKind::SigmoidalJansenRitLegacy)
      .value("PreSigmoidalMosaicDynamic",
             CouplingKind::PreSigmoidalMosaicDynamic)
      .value("PreSigmoidalClassicDynamic",
             CouplingKind::PreSigmoidalClassicDynamic);

  nb::enum_<StimTarget>(m, "StimTarget")
      .value("CouplingSlot", StimTarget::CouplingSlot)
      .value("StateDerivative", StimTarget::StateDerivative);

  nb::enum_<ModeReduction>(m, "ModeReduction")
      .value("Sum", ModeReduction::Sum)
      .value("Preserve", ModeReduction::Preserve);

  nb::enum_<SampleMode>(m, "SampleMode")
      .value("Point", SampleMode::Point)
      .value("WindowAverage", SampleMode::WindowAverage)
      .value("ClassicZeroInitWindow", SampleMode::ClassicZeroInitWindow);

  nb::enum_<RngKind>(m, "RngKind")
      .value("Disabled", RngKind::None)
      .value("NumPyMT19937", RngKind::NumPyMT19937)
      .value("Philox4x32", RngKind::Philox4x32);

  nb::enum_<NoiseKind>(m, "NoiseKind")
      .value("Disabled", NoiseKind::None)
      .value("Additive", NoiseKind::Additive)
      .value("Multiplicative", NoiseKind::Multiplicative);

  nb::enum_<EquationKind>(m, "EquationKind")
      .value("Linear", EquationKind::Linear)
      .value("RescaleInterval", EquationKind::RescaleInterval)
      .value("Absolute", EquationKind::Absolute)
      .value("Identity", EquationKind::Identity)
      .value("Logarithm", EquationKind::Logarithm)
      .value("Gaussian", EquationKind::Gaussian)
      .value("DoubleGaussian", EquationKind::DoubleGaussian)
      .value("Sigmoid", EquationKind::Sigmoid)
      .value("GeneralizedSigmoid", EquationKind::GeneralizedSigmoid)
      .value("Sinusoid", EquationKind::Sinusoid)
      .value("Cosine", EquationKind::Cosine)
      .value("Alpha", EquationKind::Alpha)
      .value("PulseTrain", EquationKind::PulseTrain)
      .value("Gamma", EquationKind::Gamma)
      .value("DoubleExponential", EquationKind::DoubleExponential)
      .value("FirstOrderVolterra", EquationKind::FirstOrderVolterra)
      .value("MixtureOfGammas", EquationKind::MixtureOfGammas);

  nb::enum_<MonitorKind>(m, "MonitorKind")
      .value("Raw", MonitorKind::Raw)
      .value("SubSample", MonitorKind::SubSample)
      .value("TemporalAverage", MonitorKind::TemporalAverage)
      .value("GlobalAverage", MonitorKind::GlobalAverage)
      .value("SpatialAverage", MonitorKind::SpatialAverage)
      .value("AfferentCoupling", MonitorKind::AfferentCoupling)
      .value("AfferentCouplingTemporalAverage",
             MonitorKind::AfferentCouplingTemporalAverage)
      .value("Projection", MonitorKind::Projection)
      .value("EEG", MonitorKind::EEG)
      .value("MEG", MonitorKind::MEG)
      .value("iEEG", MonitorKind::iEEG)
      .value("Bold", MonitorKind::Bold)
      .value("BoldRegionROI", MonitorKind::BoldRegionROI)
      .value("BalloonWindkessel", MonitorKind::BalloonWindkessel);

  nb::enum_<MonitorScope>(m, "MonitorScope")
      .value("Local", MonitorScope::Local)
      .value("Global", MonitorScope::Global);

  nb::enum_<VoiOp>(m, "VoiOp")
      .value("Select", VoiOp::Select)
      .value("Sum", VoiOp::Sum)
      .value("Diff", VoiOp::Diff);

  nb::enum_<DelayInterp>(m, "DelayInterp")
      .value("Nearest", DelayInterp::Nearest)
      .value("Linear", DelayInterp::Linear)
      .value("CubicHermite", DelayInterp::CubicHermite);

  nb::enum_<NeuralOdeActivation>(m, "NeuralOdeActivation")
      .value("Tanh", NeuralOdeActivation::Tanh)
      .value("SiLU", NeuralOdeActivation::SiLU)
      .value("LeakyReLU", NeuralOdeActivation::LeakyReLU)
      .value("Softplus", NeuralOdeActivation::Softplus)
      .value("ELU", NeuralOdeActivation::ELU);

  nb::enum_<AccumMode>(m, "AccumMode")
      .value("StandardF32", AccumMode::StandardF32)
      .value("CompensatedF32", AccumMode::CompensatedF32)
      .value("Auto", AccumMode::Auto);

  nb::enum_<DerivedKind>(m, "DerivedKind")
      .value("None", DerivedKind::None)
      .value("ReducedSetFHN", DerivedKind::ReducedSetFHN)
      .value("ReducedSetHR", DerivedKind::ReducedSetHR);

  nb::enum_<Codim3ArcKind>(m, "Codim3ArcKind")
      .value("None", Codim3ArcKind::None)
      .value("Codim3_6", Codim3ArcKind::Codim3_6)
      .value("Codim3SlowMod_12", Codim3ArcKind::Codim3SlowMod_12);

  nb::enum_<SubstepPolicy>(m, "SubstepPolicy")
      .value("None", SubstepPolicy::None)
      .value("MprClampSvar0", SubstepPolicy::MprClampSvar0)
      .value("KIonEx5", SubstepPolicy::KIonEx5);

  nb::class_<LocalSourceTermMeta>(m, "LocalSourceTermMeta")
      .def_ro("kind", &LocalSourceTermMeta::kind)
      .def_ro("svar_a", &LocalSourceTermMeta::svar_a)
      .def_ro("svar_b", &LocalSourceTermMeta::svar_b);

  nb::class_<ModelInfo>(m, "ModelInfo")
      .def_ro("id", &ModelInfo::id)
      .def_ro("name", &ModelInfo::name)
      .def_ro("n_svar", &ModelInfo::n_svar)
      .def_ro("n_cvar", &ModelInfo::n_cvar)
      .def_ro("n_parm", &ModelInfo::n_parm)
      .def_ro("n_modes", &ModelInfo::n_modes)
      .def_ro("derived_size", &ModelInfo::derived_size)
      .def_ro("n_lc_channels", &ModelInfo::n_lc_channels)
      .def_ro("is_handwritten", &ModelInfo::is_handwritten)
      .def_ro("svar_names", &ModelInfo::svar_names)
      .def_ro("parm_names", &ModelInfo::parm_names)
      .def_ro("signature", &ModelInfo::signature)
      .def_ro("kernel_def_fingerprint", &ModelInfo::kernel_def_fingerprint)
      .def_ro("derived_kind", &ModelInfo::derived_kind)
      .def_ro("codim3_arc_kind", &ModelInfo::codim3_arc_kind)
      .def_ro("substep_policy", &ModelInfo::substep_policy)
      .def_ro("default_compensated_f32", &ModelInfo::default_compensated_f32)
      .def_ro("uses_mode_coupling", &ModelInfo::uses_mode_coupling)
      .def_ro("cvar_indices", &ModelInfo::cvar_indices)
      .def_ro("stvar_indices", &ModelInfo::stvar_indices)
      .def_ro("default_params", &ModelInfo::default_params)
      .def_ro("sv_range_lo", &ModelInfo::sv_range_lo)
      .def_ro("sv_range_hi", &ModelInfo::sv_range_hi)
      .def_ro("sv_bound_lo", &ModelInfo::sv_bound_lo)
      .def_ro("sv_bound_hi", &ModelInfo::sv_bound_hi)
      .def_ro("state_variable_mask", &ModelInfo::state_variable_mask)
      .def_ro("discrete_param_mask", &ModelInfo::discrete_param_mask)
      .def_ro("local_coupling_sources", &ModelInfo::local_coupling_sources);

  m.def("list_models", []() { return ModelRegistry::instance().list_models(); });
  m.def(
      "find_model_by_name",
      [](const std::string &name) -> std::optional<ModelInfo> {
        const ModelInfo *mi = ModelRegistry::instance().find_by_name(name);
        if (mi == nullptr) return std::nullopt;
        return *mi;
      },
      nb::arg("name"));
  m.def(
      "find_model_by_id",
      [](int model_id) -> std::optional<ModelInfo> {
        const ModelInfo *mi = ModelRegistry::instance().find_by_id(model_id);
        if (mi == nullptr) return std::nullopt;
        return *mi;
      },
      nb::arg("model_id"));

  m.attr("FIRST_DYNAMIC_CUSTOM_MODEL_ID") = kFirstDynamicCustomModelId;

  auto parse_constants = [](nb::handle h) -> std::map<std::string, double> {
    std::map<std::string, double> out;
    if (h.is_none()) return out;
    nb::dict d = nb::cast<nb::dict>(h);
    for (auto item : d) {
      out[nb::cast<std::string>(item.first)] = nb::cast<double>(item.second);
    }
    return out;
  };

  auto parse_intermediates =
      [](nb::handle h) -> std::vector<std::pair<std::string, std::string>> {
    std::vector<std::pair<std::string, std::string>> out;
    if (h.is_none()) return out;
    if (nb::isinstance<nb::dict>(h)) {
      nb::dict d = nb::cast<nb::dict>(h);
      for (auto item : d) {
        out.emplace_back(nb::cast<std::string>(item.first),
                         nb::cast<std::string>(item.second));
      }
      return out;
    }
    for (nb::handle item : h) {
      out.push_back(nb::cast<std::pair<std::string, std::string>>(item));
    }
    return out;
  };

  auto parse_lc_sources =
      [](nb::handle h) -> std::vector<tvb::models::CustomExprLocalSource> {
    std::vector<tvb::models::CustomExprLocalSource> out;
    if (h.is_none()) return out;
    for (nb::handle item : h) {
      if (nb::isinstance<tvb::models::CustomExprLocalSource>(item)) {
        out.push_back(nb::cast<tvb::models::CustomExprLocalSource>(item));
      } else if (nb::isinstance<LocalSourceTerm>(item)) {
        const auto st = nb::cast<LocalSourceTerm>(item);
        out.push_back(
            tvb::models::CustomExprLocalSource{st.kind, st.svar_a, st.svar_b});
      } else if (nb::isinstance<nb::dict>(item)) {
        nb::dict d = nb::cast<nb::dict>(item);
        tvb::models::CustomExprLocalSource src;
        if (d.contains("kind")) src.kind = nb::cast<LocalSourceKind>(d["kind"]);
        if (d.contains("svar_a")) src.svar_a = nb::cast<int>(d["svar_a"]);
        if (d.contains("svar_b")) src.svar_b = nb::cast<int>(d["svar_b"]);
        out.push_back(src);
      } else {
        auto tup = nb::cast<std::tuple<LocalSourceKind, int, int>>(item);
        out.push_back(tvb::models::CustomExprLocalSource{
            std::get<0>(tup), std::get<1>(tup), std::get<2>(tup)});
      }
    }
    return out;
  };

  auto build_custom_spec =
      [parse_constants, parse_intermediates, parse_lc_sources](
          std::string name, nb::object svar_names, nb::object dfun_exprs,
          nb::object parm_names, nb::object cvar_names, nb::object cvar_indices,
          nb::object stvar_indices, int n_cvar, nb::object lc_names,
          int n_lc_channels, nb::object constants, nb::object intermediates,
          nb::object default_params, nb::object sv_range_lo,
          nb::object sv_range_hi, nb::object sv_bound_lo,
          nb::object sv_bound_hi, nb::object state_variable_mask,
          nb::object discrete_param_mask, nb::object local_coupling_sources,
          bool default_compensated_f32, int n_modes) {
        tvb::models::CustomExprModelSpec spec;
        spec.name = std::move(name);
        spec.svar_names = to_str_vec(svar_names);
        spec.dfun_exprs = to_str_vec(dfun_exprs);
        spec.parm_names = to_str_vec(parm_names);
        spec.cvar_names = to_str_vec(cvar_names);
        spec.cvar_indices = to_int_vec(cvar_indices);
        spec.stvar_indices = to_int_vec(stvar_indices);
        spec.n_cvar = n_cvar;
        spec.lc_names = to_str_vec(lc_names);
        spec.n_lc_channels = n_lc_channels;
        spec.constants = parse_constants(constants);
        spec.intermediates = parse_intermediates(intermediates);
        spec.default_params = to_float_vec(default_params);
        spec.sv_range_lo = to_float_vec(sv_range_lo);
        spec.sv_range_hi = to_float_vec(sv_range_hi);
        spec.sv_bound_lo = to_float_vec(sv_bound_lo);
        spec.sv_bound_hi = to_float_vec(sv_bound_hi);
        spec.state_variable_mask = to_u8_vec(state_variable_mask);
        spec.discrete_param_mask = to_u8_vec(discrete_param_mask);
        spec.local_coupling_sources = parse_lc_sources(local_coupling_sources);
        spec.default_compensated_f32 = default_compensated_f32;
        spec.n_modes = n_modes;
        return spec;
      };

  nb::class_<tvb::models::CustomExprLocalSource>(m, "CustomExprLocalSource")
      .def(
          "__init__",
          [](tvb::models::CustomExprLocalSource *self, LocalSourceKind kind,
             int svar_a, int svar_b) {
            new (self) tvb::models::CustomExprLocalSource{kind, svar_a, svar_b};
          },
          nb::arg("kind") = LocalSourceKind::StateVar, nb::arg("svar_a") = 0,
          nb::arg("svar_b") = -1)
      .def_rw("kind", &tvb::models::CustomExprLocalSource::kind)
      .def_rw("svar_a", &tvb::models::CustomExprLocalSource::svar_a)
      .def_rw("svar_b", &tvb::models::CustomExprLocalSource::svar_b);

  nb::class_<tvb::models::CustomExprModelSpec>(m, "CustomExprModelSpec")
      .def(
          "__init__",
          [build_custom_spec](tvb::models::CustomExprModelSpec *self, std::string name,
              nb::object svar_names, nb::object dfun_exprs,
              nb::object parm_names, nb::object cvar_names,
              nb::object cvar_indices, nb::object stvar_indices, int n_cvar,
              nb::object lc_names, int n_lc_channels, nb::object constants,
              nb::object intermediates, nb::object default_params,
              nb::object sv_range_lo, nb::object sv_range_hi,
              nb::object sv_bound_lo, nb::object sv_bound_hi,
              nb::object state_variable_mask, nb::object discrete_param_mask,
              nb::object local_coupling_sources, bool default_compensated_f32,
              int n_modes) {
            new (self) tvb::models::CustomExprModelSpec(build_custom_spec(
                std::move(name), svar_names, dfun_exprs, parm_names, cvar_names,
                cvar_indices, stvar_indices, n_cvar, lc_names, n_lc_channels,
                constants, intermediates, default_params, sv_range_lo,
                sv_range_hi, sv_bound_lo, sv_bound_hi, state_variable_mask,
                discrete_param_mask, local_coupling_sources,
                default_compensated_f32, n_modes));
          },
          nb::arg("name"), nb::arg("svar_names"), nb::arg("dfun_exprs"),
          nb::arg("parm_names") = nb::none(),
          nb::arg("cvar_names") = nb::none(),
          nb::arg("cvar_indices") = nb::none(),
          nb::arg("stvar_indices") = nb::none(), nb::arg("n_cvar") = -1,
          nb::arg("lc_names") = nb::none(), nb::arg("n_lc_channels") = -1,
          nb::arg("constants") = nb::none(),
          nb::arg("intermediates") = nb::none(),
          nb::arg("default_params") = nb::none(),
          nb::arg("sv_range_lo") = nb::none(),
          nb::arg("sv_range_hi") = nb::none(),
          nb::arg("sv_bound_lo") = nb::none(),
          nb::arg("sv_bound_hi") = nb::none(),
          nb::arg("state_variable_mask") = nb::none(),
          nb::arg("discrete_param_mask") = nb::none(),
          nb::arg("local_coupling_sources") = nb::none(),
          nb::arg("default_compensated_f32") = false, nb::arg("n_modes") = 1)
      .def_rw("name", &tvb::models::CustomExprModelSpec::name)
      .def_rw("svar_names", &tvb::models::CustomExprModelSpec::svar_names)
      .def_rw("parm_names", &tvb::models::CustomExprModelSpec::parm_names)
      .def_rw("cvar_names", &tvb::models::CustomExprModelSpec::cvar_names)
      .def_rw("cvar_indices", &tvb::models::CustomExprModelSpec::cvar_indices)
      .def_rw("stvar_indices", &tvb::models::CustomExprModelSpec::stvar_indices)
      .def_rw("n_cvar", &tvb::models::CustomExprModelSpec::n_cvar)
      .def_rw("lc_names", &tvb::models::CustomExprModelSpec::lc_names)
      .def_rw("n_lc_channels", &tvb::models::CustomExprModelSpec::n_lc_channels)
      .def_rw("intermediates", &tvb::models::CustomExprModelSpec::intermediates)
      .def_rw("dfun_exprs", &tvb::models::CustomExprModelSpec::dfun_exprs)
      .def_rw("default_params",
              &tvb::models::CustomExprModelSpec::default_params)
      .def_rw("sv_range_lo", &tvb::models::CustomExprModelSpec::sv_range_lo)
      .def_rw("sv_range_hi", &tvb::models::CustomExprModelSpec::sv_range_hi)
      .def_rw("sv_bound_lo", &tvb::models::CustomExprModelSpec::sv_bound_lo)
      .def_rw("sv_bound_hi", &tvb::models::CustomExprModelSpec::sv_bound_hi)
      .def_rw("state_variable_mask",
              &tvb::models::CustomExprModelSpec::state_variable_mask)
      .def_rw("discrete_param_mask",
              &tvb::models::CustomExprModelSpec::discrete_param_mask)
      .def_rw("default_compensated_f32",
              &tvb::models::CustomExprModelSpec::default_compensated_f32)
      .def_rw("n_modes", &tvb::models::CustomExprModelSpec::n_modes);

  m.def(
      "register_custom_expr_model",
      [](const tvb::models::CustomExprModelSpec &spec) {
        return ModelRegistry::mutable_instance().register_custom_expr_model(
            spec);
      },
      nb::arg("spec"));

  m.def(
      "register_custom_expr_model",
      [build_custom_spec](std::string name, nb::object svar_names, nb::object dfun_exprs,
          nb::object parm_names, nb::object cvar_names, nb::object cvar_indices,
          nb::object stvar_indices, int n_cvar, nb::object lc_names,
          int n_lc_channels, nb::object constants, nb::object intermediates,
          nb::object default_params, nb::object sv_range_lo,
          nb::object sv_range_hi, nb::object sv_bound_lo,
          nb::object sv_bound_hi, nb::object state_variable_mask,
          nb::object discrete_param_mask, nb::object local_coupling_sources,
          bool default_compensated_f32, int n_modes) {
        const auto spec = build_custom_spec(
            std::move(name), svar_names, dfun_exprs, parm_names, cvar_names,
            cvar_indices, stvar_indices, n_cvar, lc_names, n_lc_channels,
            constants, intermediates, default_params, sv_range_lo, sv_range_hi,
            sv_bound_lo, sv_bound_hi, state_variable_mask, discrete_param_mask,
            local_coupling_sources, default_compensated_f32, n_modes);
        return ModelRegistry::mutable_instance().register_custom_expr_model(
            spec);
      },
      nb::arg("name"), nb::arg("svar_names"), nb::arg("dfun_exprs"),
      nb::arg("parm_names") = nb::none(), nb::arg("cvar_names") = nb::none(),
      nb::arg("cvar_indices") = nb::none(),
      nb::arg("stvar_indices") = nb::none(), nb::arg("n_cvar") = -1,
      nb::arg("lc_names") = nb::none(), nb::arg("n_lc_channels") = -1,
      nb::arg("constants") = nb::none(), nb::arg("intermediates") = nb::none(),
      nb::arg("default_params") = nb::none(),
      nb::arg("sv_range_lo") = nb::none(), nb::arg("sv_range_hi") = nb::none(),
      nb::arg("sv_bound_lo") = nb::none(), nb::arg("sv_bound_hi") = nb::none(),
      nb::arg("state_variable_mask") = nb::none(),
      nb::arg("discrete_param_mask") = nb::none(),
      nb::arg("local_coupling_sources") = nb::none(),
      nb::arg("default_compensated_f32") = false, nb::arg("n_modes") = 1);

  m.def(
      "unregister_custom_expr_model",
      [](int model_id) {
        return ModelRegistry::mutable_instance().unregister_custom_expr_model(
            model_id);
      },
      nb::arg("model_id"));

  m.def("clear_custom_expr_models", []() {
    ModelRegistry::mutable_instance().clear_custom_expr_models();
  });
  m.def(
      "eval_model_dfun",
      [](int model_id,
         nb::ndarray<const float, nb::c_contig, nb::device::cpu> x,
         nb::ndarray<const float, nb::c_contig, nb::device::cpu> c,
         nb::ndarray<const float, nb::c_contig, nb::device::cpu> params,
         std::optional<nb::ndarray<const float, nb::c_contig, nb::device::cpu>>
             derived,
         std::optional<nb::ndarray<const float, nb::c_contig, nb::device::cpu>>
             lc) {
        const ModelInfo *mi = ModelRegistry::instance().find_by_id(model_id);
        if (mi == nullptr) {
          throw std::invalid_argument(
              "eval_model_dfun: unknown model_id " + std::to_string(model_id));
        }
        if (x.ndim() != 3 || x.shape(0) != static_cast<size_t>(mi->n_svar) ||
            x.shape(2) < 1) {
          throw std::invalid_argument(
              "eval_model_dfun: x must have shape (n_svar, n_node, n_modes>=1)");
        }
        const size_t n_svar_s = x.shape(0);
        const size_t n_node_s = x.shape(1);
        const size_t n_modes_s = x.shape(2);
        if (n_node_s > static_cast<size_t>(std::numeric_limits<int>::max()) ||
            n_modes_s > static_cast<size_t>(std::numeric_limits<int>::max())) {
          throw std::overflow_error("eval_model_dfun: dimension overflow");
        }
        const int n_node = static_cast<int>(n_node_s);
        const int n_modes = static_cast<int>(n_modes_s);
        if (c.ndim() != 3 || c.shape(0) != static_cast<size_t>(mi->n_cvar) ||
            c.shape(1) != n_node_s || c.shape(2) != n_modes_s) {
          throw std::invalid_argument(
              "eval_model_dfun: c must have shape (n_cvar, n_node, n_modes)");
        }
        if (params.ndim() != 2 || params.shape(0) != n_node_s ||
            params.shape(1) != static_cast<size_t>(mi->n_parm)) {
          throw std::invalid_argument(
              "eval_model_dfun: params must have shape (n_node, n_parm)");
        }

        size_t expected_derived =
            static_cast<size_t>(std::max(0, mi->derived_size));
        const bool is_rs_fhn = (mi->name == "ReducedSetFitzHughNagumo");
        const bool is_rs_hr = (mi->name == "ReducedSetHindmarshRose");
        if (is_rs_fhn || is_rs_hr) {
          const size_t nm2 = tvb::checked_mul_size(n_modes_s, n_modes_s,
                                                   "eval_model_dfun: n_modes");
          const size_t vec_part = tvb::checked_mul_size(
              is_rs_fhn ? size_t{6} : size_t{12}, n_modes_s,
              "eval_model_dfun: derived vec");
          const size_t mat_part =
              tvb::checked_mul_size(size_t{3}, nm2, "eval_model_dfun: derived");
          if (vec_part > std::numeric_limits<size_t>::max() - mat_part) {
            throw std::overflow_error("eval_model_dfun: derived overflow");
          }
          expected_derived = vec_part + mat_part;
        }
        const float *derived_ptr = nullptr;
        if (derived.has_value()) {
          if (derived->ndim() != 1) {
            throw std::invalid_argument(
                "eval_model_dfun: derived must be 1D float32 array");
          }
          if (expected_derived == 0) {
            if (derived->size() != 0) {
              throw std::invalid_argument(
                  "eval_model_dfun: derived must be empty when derived_size=0");
            }
          } else if (derived->size() != expected_derived) {
            throw std::invalid_argument(
                "eval_model_dfun: derived length mismatch");
          }
          derived_ptr = derived->size() > 0 ? derived->data() : nullptr;
        } else if (expected_derived > 0 && !((is_rs_fhn || is_rs_hr) && n_modes == 3)) {
          throw std::invalid_argument(
              "eval_model_dfun: derived array required for this model / n_modes");
        }

        const float *lc_ptr = nullptr;
        int n_lc = 0;
        if (lc.has_value()) {
          if (lc->ndim() != 3 || lc->shape(1) != n_node_s ||
              lc->shape(2) != n_modes_s) {
            throw std::invalid_argument(
                "eval_model_dfun: lc must have shape (n_lc, n_node, n_modes)");
          }
          if (mi->n_lc_channels > 0 &&
              lc->shape(0) < static_cast<size_t>(mi->n_lc_channels)) {
            throw std::invalid_argument(
                "eval_model_dfun: lc channel count is smaller than model n_lc_channels");
          }
          if (lc->shape(0) > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error("eval_model_dfun: lc channel overflow");
          }
          n_lc = static_cast<int>(lc->shape(0));
          lc_ptr = (n_lc > 0 && n_node > 0) ? lc->data() : nullptr;
        }

        const size_t total = tvb::checked_mul_size(
            n_svar_s,
            tvb::checked_mul_size(n_node_s, n_modes_s, "eval_model_dfun"),
            "eval_model_dfun");
        std::unique_ptr<float[]> dx_guard(new float[total > 0 ? total : 1]());
        float *dx = dx_guard.get();
        if (n_node > 0) {
          int ok = 0;
          {
            nb::gil_scoped_release nogil;
            const tvb::IsaKind isa = tvb::resolve_executor_isa();
            ok = tvb::dispatch_dfun_isa_with_isa<1>(
                isa, model_id, n_node, n_modes, mi->n_parm, mi->n_svar,
                mi->n_cvar, x.data(), c.data(), params.data(), derived_ptr,
                lc_ptr, n_lc, dx);
          }
          if (ok == 0) {
            throw std::runtime_error(
                "eval_model_dfun: dispatch failed for model '" + mi->name +
                "'");
          }
        }
        nb::capsule owner(
            dx, [](void *p) noexcept { delete[] static_cast<float *>(p); });
        dx_guard.release();
        return nb::ndarray<nb::numpy, float, nb::shape<-1, -1, -1>>(
            dx, {n_svar_s, n_node_s, n_modes_s}, owner);
      },
      nb::arg("model_id"), nb::arg("x"), nb::arg("c"), nb::arg("params"),
      nb::arg("derived") = nb::none(), nb::arg("lc") = nb::none());

  // -------------------------------------------------------------------------
  // Layer 1: Declarative IR Specs
  // -------------------------------------------------------------------------

  nb::class_<EquationInfo>(m, "EquationInfo")
      .def_ro("kind", &EquationInfo::kind)
      .def_ro("name", &EquationInfo::name)
      .def_ro("param_names", &EquationInfo::param_names)
      .def_ro("param_defaults", &EquationInfo::param_defaults);

  m.def("list_equations", []() { return list_equations(); });

  nb::class_<EquationSpec>(m, "EquationSpec")
      .def(
          "__init__",
          [](EquationSpec *self, EquationKind kind, nb::object params) {
            EquationSpec tmp;
            tmp.kind = kind;
            if (!params.is_none()) {
              std::vector<double> p = to_double_vec(params);
              if (p.size() > 8u) {
                throw std::invalid_argument(
                    "EquationSpec: params length must be <= 8");
              }
              tmp.params.fill(0.0);
              for (size_t i = 0; i < p.size(); ++i) tmp.params[i] = p[i];
            }
            new (self) EquationSpec(std::move(tmp));
          },
          nb::arg("kind") = EquationKind::Linear,
          nb::arg("params") = nb::none())
      .def_rw("kind", &EquationSpec::kind)
      .def_prop_rw(
          "params",
          [](const EquationSpec &eq) -> nb::object {
            auto arr = make_owned_array<double>({8u});
            std::memcpy(arr.data(), eq.params.data(), 8u * sizeof(double));
            return nb::cast(arr, nb::rv_policy::move);
          },
          [](EquationSpec &eq, nb::handle v) {
            if (v.is_none()) {
              eq.params = {1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
              return;
            }
            std::vector<double> p = to_double_vec(v);
            if (p.size() > 8u) {
              throw std::invalid_argument(
                  "EquationSpec.params: length must be <= 8");
            }
            eq.params.fill(0.0);
            for (size_t i = 0; i < p.size(); ++i) eq.params[i] = p[i];
          });

  nb::class_<tvb::NumPyMT19937State>(m, "NumPyMT19937State")
      .def(
          "__init__",
          [](tvb::NumPyMT19937State *self, nb::object key, int pos,
             int has_gauss, double cached_gauss) {
            tvb::NumPyMT19937State tmp;
            if (!key.is_none()) {
              std::vector<uint32_t> kv = to_u32_vec(key);
              if (kv.size() != 624u) {
                throw std::invalid_argument(
                    "NumPyMT19937State: key must have length 624");
              }
              std::copy(kv.begin(), kv.end(), tmp.key.begin());
            }
            tmp.pos = pos;
            tmp.has_gauss = has_gauss;
            tmp.cached_gauss = cached_gauss;
            new (self) tvb::NumPyMT19937State(std::move(tmp));
          },
          nb::arg("key") = nb::none(), nb::arg("pos") = 624,
          nb::arg("has_gauss") = 0, nb::arg("cached_gauss") = 0.0)
      .def_prop_rw(
          "key",
          [](const tvb::NumPyMT19937State &st) -> nb::object {
            auto arr = make_owned_array<uint32_t>({624u});
            std::memcpy(arr.data(), st.key.data(), 624u * sizeof(uint32_t));
            return nb::cast(arr, nb::rv_policy::move);
          },
          [](tvb::NumPyMT19937State &st, nb::handle v) {
            std::vector<uint32_t> kv = to_u32_vec(v);
            if (kv.size() != 624u) {
              throw std::invalid_argument(
                  "NumPyMT19937State.key: must have length 624");
            }
            std::copy(kv.begin(), kv.end(), st.key.begin());
          })
      .def_rw("pos", &tvb::NumPyMT19937State::pos)
      .def_rw("has_gauss", &tvb::NumPyMT19937State::has_gauss)
      .def_rw("cached_gauss", &tvb::NumPyMT19937State::cached_gauss);

  nb::class_<NoiseSpec>(m, "NoiseSpec")
      .def(
          "__init__",
          [](NoiseSpec *self, NoiseKind kind, RngKind rng_kind, uint64_t seed,
             std::optional<bool> has_mt_state, nb::object mt_state,
             double ntau, nb::object nsig, nb::object mul_equation,
             nb::object init_eta) {
            NoiseSpec tmp;
            tmp.kind = kind;
            tmp.rng_kind = rng_kind;
            tmp.seed = seed;
            if (!mt_state.is_none()) {
              tmp.mt_state = nb::cast<tvb::NumPyMT19937State>(mt_state);
            }
            tmp.has_mt_state =
                has_mt_state.has_value() ? *has_mt_state : !mt_state.is_none();
            tmp.ntau = ntau;
            tmp.nsig = to_float_vec(nsig);
            if (!mul_equation.is_none()) {
              tmp.mul_equation = nb::cast<EquationSpec>(mul_equation);
            }
            tmp.init_eta = to_double_vec(init_eta);
            new (self) NoiseSpec(std::move(tmp));
          },
          nb::arg("kind") = NoiseKind::None,
          nb::arg("rng_kind") = RngKind::NumPyMT19937,
          nb::arg("seed") = uint64_t{42},
          nb::arg("has_mt_state") = nb::none(),
          nb::arg("mt_state") = nb::none(), nb::arg("ntau") = 0.0,
          nb::arg("nsig") = nb::none(), nb::arg("mul_equation") = nb::none(),
          nb::arg("init_eta") = nb::none())
      .def_rw("kind", &NoiseSpec::kind)
      .def_rw("rng_kind", &NoiseSpec::rng_kind)
      .def_rw("seed", &NoiseSpec::seed)
      .def_rw("has_mt_state", &NoiseSpec::has_mt_state)
      .def_rw("mt_state", &NoiseSpec::mt_state)
      .def_rw("ntau", &NoiseSpec::ntau)
      .def_prop_rw(
          "nsig", [](const NoiseSpec &ns) { return ns.nsig; },
          [](NoiseSpec &ns, nb::handle v) { ns.nsig = to_float_vec(v); })
      .def_rw("mul_equation", &NoiseSpec::mul_equation)
      .def_prop_rw(
          "init_eta", [](const NoiseSpec &ns) { return ns.init_eta; },
          [](NoiseSpec &ns, nb::handle v) { ns.init_eta = to_double_vec(v); });

  nb::class_<VoiTerm>(m, "VoiTerm")
      .def(
          "__init__",
          [](VoiTerm *self, VoiOp op, int a, int b) {
            new (self) VoiTerm{op, a, b};
          },
          nb::arg("op") = VoiOp::Select, nb::arg("a") = 0, nb::arg("b") = 0)
      .def_rw("op", &VoiTerm::op)
      .def_rw("a", &VoiTerm::a)
      .def_rw("b", &VoiTerm::b);

  nb::class_<ChannelSpec>(m, "ChannelSpec")
      .def(
          "__init__",
          [](ChannelSpec *self, nb::object src_cvars, int tgt_cvar,
             float target_scale, int tgt_state_cvar) {
            ChannelSpec tmp;
            tmp.src_cvars = to_int_vec(src_cvars);
            tmp.tgt_cvar = tgt_cvar;
            tmp.target_scale = target_scale;
            tmp.tgt_state_cvar = tgt_state_cvar;
            new (self) ChannelSpec(std::move(tmp));
          },
          nb::arg("src_cvars") = nb::none(), nb::arg("tgt_cvar") = 0,
          nb::arg("target_scale") = 1.0f, nb::arg("tgt_state_cvar") = -1)
      .def_prop_rw(
          "src_cvars", [](const ChannelSpec &c) { return c.src_cvars; },
          [](ChannelSpec &c, nb::handle v) { c.src_cvars = to_int_vec(v); })
      .def_rw("tgt_cvar", &ChannelSpec::tgt_cvar)
      .def_rw("target_scale", &ChannelSpec::target_scale)
      .def_rw("tgt_state_cvar", &ChannelSpec::tgt_state_cvar);

  nb::class_<StimSpec>(m, "StimSpec")
      .def(
          "__init__",
          [](StimSpec *self, StimTarget target, nb::object target_indices,
             nb::object spatial_weights, nb::object discrete_temporal,
             bool continuous_time, bool use_analytic_temporal,
             nb::object temporal_eq, double stim_dt, double stim_t0,
             uint64_t discrete_step_offset) {
            StimSpec tmp;
            tmp.target = target;
            tmp.target_indices = to_int_vec(target_indices);
            tmp.spatial_weights = to_float_vec(spatial_weights);
            tmp.discrete_temporal = to_float_vec(discrete_temporal);
            tmp.continuous_time = continuous_time;
            tmp.use_analytic_temporal = use_analytic_temporal;
            if (!temporal_eq.is_none()) {
              tmp.temporal_eq = nb::cast<EquationSpec>(temporal_eq);
            }
            tmp.stim_dt = stim_dt;
            tmp.stim_t0 = stim_t0;
            tmp.discrete_step_offset = discrete_step_offset;
            new (self) StimSpec(std::move(tmp));
          },
          nb::arg("target") = StimTarget::CouplingSlot,
          nb::arg("target_indices") = nb::none(),
          nb::arg("spatial_weights") = nb::none(),
          nb::arg("discrete_temporal") = nb::none(),
          nb::arg("continuous_time") = false,
          nb::arg("use_analytic_temporal") = false,
          nb::arg("temporal_eq") = nb::none(), nb::arg("stim_dt") = 0.0,
          nb::arg("stim_t0") = 0.0,
          nb::arg("discrete_step_offset") = uint64_t{0})
      .def_rw("target", &StimSpec::target)
      .def_prop_rw(
          "target_indices", [](const StimSpec &s) { return s.target_indices; },
          [](StimSpec &s, nb::handle v) { s.target_indices = to_int_vec(v); })
      .def_prop_rw(
          "spatial_weights",
          [](const StimSpec &s) { return s.spatial_weights; },
          [](StimSpec &s, nb::handle v) {
            s.spatial_weights = to_float_vec(v);
          })
      .def_prop_rw(
          "discrete_temporal",
          [](const StimSpec &s) { return s.discrete_temporal; },
          [](StimSpec &s, nb::handle v) {
            s.discrete_temporal = to_float_vec(v);
          })
      .def_rw("continuous_time", &StimSpec::continuous_time)
      .def_rw("use_analytic_temporal", &StimSpec::use_analytic_temporal)
      .def_rw("temporal_eq", &StimSpec::temporal_eq)
      .def_rw("stim_dt", &StimSpec::stim_dt)
      .def_rw("stim_t0", &StimSpec::stim_t0)
      .def_rw("discrete_step_offset", &StimSpec::discrete_step_offset);

  nb::class_<LocalSourceTerm>(m, "LocalSourceTerm")
      .def(
          "__init__",
          [](LocalSourceTerm *self, LocalSourceKind kind, int svar_a,
             int svar_b) {
            new (self) LocalSourceTerm{kind, svar_a, svar_b};
          },
          nb::arg("kind") = LocalSourceKind::StateVar, nb::arg("svar_a") = 0,
          nb::arg("svar_b") = -1)
      .def_rw("kind", &LocalSourceTerm::kind)
      .def_rw("svar_a", &LocalSourceTerm::svar_a)
      .def_rw("svar_b", &LocalSourceTerm::svar_b);

  nb::class_<LocalCouplingSpec>(m, "LocalCouplingSpec")
      .def(
          "__init__",
          [](LocalCouplingSpec *self, nb::object weights, nb::object indices,
             nb::object indptr, nb::object sources) {
            LocalCouplingSpec tmp;
            tmp.weights = to_float_vec(weights);
            tmp.indices = to_i32_vec(indices);
            tmp.indptr = to_i32_vec(indptr);
            tmp.sources = to_obj_vec<LocalSourceTerm>(sources);
            new (self) LocalCouplingSpec(std::move(tmp));
          },
          nb::arg("weights") = nb::none(), nb::arg("indices") = nb::none(),
          nb::arg("indptr") = nb::none(), nb::arg("sources") = nb::none())
      .def_prop_rw(
          "weights", [](const LocalCouplingSpec &lc) { return lc.weights; },
          [](LocalCouplingSpec &lc, nb::handle v) {
            lc.weights = to_float_vec(v);
          })
      .def_prop_rw(
          "indices", [](const LocalCouplingSpec &lc) { return lc.indices; },
          [](LocalCouplingSpec &lc, nb::handle v) {
            lc.indices = to_i32_vec(v);
          })
      .def_prop_rw(
          "indptr", [](const LocalCouplingSpec &lc) { return lc.indptr; },
          [](LocalCouplingSpec &lc, nb::handle v) {
            lc.indptr = to_i32_vec(v);
          })
      .def_prop_rw(
          "sources", [](const LocalCouplingSpec &lc) { return lc.sources; },
          [](LocalCouplingSpec &lc, nb::handle v) {
            lc.sources = to_obj_vec<LocalSourceTerm>(v);
          });

  nb::class_<SurfaceRegionMapSpec>(m, "SurfaceRegionMapSpec")
      .def(
          "__init__",
          [](SurfaceRegionMapSpec *self, int n_rois, int n_vertices,
             nb::object region_mapping) {
            SurfaceRegionMapSpec tmp;
            tmp.n_rois = n_rois;
            tmp.n_vertices = n_vertices;
            tmp.region_mapping = to_i32_vec(region_mapping);
            new (self) SurfaceRegionMapSpec(std::move(tmp));
          },
          nb::arg("n_rois") = 0, nb::arg("n_vertices") = 0,
          nb::arg("region_mapping") = nb::none())
      .def_rw("n_rois", &SurfaceRegionMapSpec::n_rois)
      .def_rw("n_vertices", &SurfaceRegionMapSpec::n_vertices)
      .def_prop_rw(
          "region_mapping",
          [](const SurfaceRegionMapSpec &sm) { return sm.region_mapping; },
          [](SurfaceRegionMapSpec &sm, nb::handle v) {
            sm.region_mapping = to_i32_vec(v);
          });

  nb::class_<CustomDfunHandle>(m, "CustomDfunHandle")
      .def_static("load", &CustomDfunHandle::load, nb::arg("lib_path"),
                  nb::arg("symbol_name"), nb::arg("model_name"),
                  nb::arg("model_id"), nb::arg("n_svar"), nb::arg("n_cvar"),
                  nb::arg("n_parm"), nb::arg("signature") = "")
      .def_prop_ro("model_name", &CustomDfunHandle::model_name)
      .def_prop_ro("model_id", &CustomDfunHandle::model_id)
      .def_prop_ro("n_svar", &CustomDfunHandle::n_svar)
      .def_prop_ro("n_cvar", &CustomDfunHandle::n_cvar)
      .def_prop_ro("n_parm", &CustomDfunHandle::n_parm)
      .def_prop_ro("signature", &CustomDfunHandle::signature)
      .def_prop_ro("fingerprint", &CustomDfunHandle::fingerprint);

  nb::class_<NeuralOdeSpec>(m, "NeuralOdeSpec")
      .def(
          "__init__",
          [](NeuralOdeSpec *self, int n_svar, int n_cvar, int n_lc, int n_parm,
             nb::object hidden_dims, NeuralOdeActivation activation,
             float leaky_slope, nb::object weights, nb::object parm_names,
             nb::object in_mean, nb::object in_inv_std, nb::object out_scale,
             nb::object out_bias) {
            NeuralOdeSpec tmp;
            tmp.n_svar = n_svar;
            tmp.n_cvar = n_cvar;
            tmp.n_lc = n_lc;
            tmp.n_parm = n_parm;
            tmp.hidden_dims = to_int_vec(hidden_dims);
            tmp.activation = activation;
            tmp.leaky_slope = leaky_slope;
            tmp.weights = to_float_vec(weights);
            if (!parm_names.is_none()) {
              for (nb::handle item : parm_names) {
                tmp.parm_names.push_back(nb::cast<std::string>(item));
              }
            }
            tmp.in_mean = to_float_vec(in_mean);
            tmp.in_inv_std = to_float_vec(in_inv_std);
            tmp.out_scale = to_float_vec(out_scale);
            tmp.out_bias = to_float_vec(out_bias);
            new (self) NeuralOdeSpec(std::move(tmp));
          },
          nb::arg("n_svar") = 0, nb::arg("n_cvar") = 0, nb::arg("n_lc") = 0,
          nb::arg("n_parm") = 0, nb::arg("hidden_dims") = nb::none(),
          nb::arg("activation") = NeuralOdeActivation::SiLU,
          nb::arg("leaky_slope") = 0.01f, nb::arg("weights") = nb::none(),
          nb::arg("parm_names") = nb::none(), nb::arg("in_mean") = nb::none(),
          nb::arg("in_inv_std") = nb::none(), nb::arg("out_scale") = nb::none(),
          nb::arg("out_bias") = nb::none())
      .def_rw("n_svar", &NeuralOdeSpec::n_svar)
      .def_rw("n_cvar", &NeuralOdeSpec::n_cvar)
      .def_rw("n_lc", &NeuralOdeSpec::n_lc)
      .def_rw("n_parm", &NeuralOdeSpec::n_parm)
      .def_prop_rw(
          "hidden_dims", [](const NeuralOdeSpec &s) { return s.hidden_dims; },
          [](NeuralOdeSpec &s, nb::handle v) { s.hidden_dims = to_int_vec(v); })
      .def_rw("activation", &NeuralOdeSpec::activation)
      .def_rw("leaky_slope", &NeuralOdeSpec::leaky_slope)
      .def_prop_rw(
          "weights", [](const NeuralOdeSpec &s) { return s.weights; },
          [](NeuralOdeSpec &s, nb::handle v) { s.weights = to_float_vec(v); })
      .def_rw("parm_names", &NeuralOdeSpec::parm_names)
      .def_prop_rw(
          "in_mean", [](const NeuralOdeSpec &s) { return s.in_mean; },
          [](NeuralOdeSpec &s, nb::handle v) { s.in_mean = to_float_vec(v); })
      .def_prop_rw(
          "in_inv_std", [](const NeuralOdeSpec &s) { return s.in_inv_std; },
          [](NeuralOdeSpec &s, nb::handle v) { s.in_inv_std = to_float_vec(v); })
      .def_prop_rw(
          "out_scale", [](const NeuralOdeSpec &s) { return s.out_scale; },
          [](NeuralOdeSpec &s, nb::handle v) { s.out_scale = to_float_vec(v); })
      .def_prop_rw(
          "out_bias", [](const NeuralOdeSpec &s) { return s.out_bias; },
          [](NeuralOdeSpec &s, nb::handle v) { s.out_bias = to_float_vec(v); });


}

}  // namespace tvb::ir
