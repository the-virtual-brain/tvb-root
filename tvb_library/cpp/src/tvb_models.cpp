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

#include "tvb/models/tvb_dfuns.hpp"
#include "tvb/models/tvb_equations.hpp"
#include "tvb/models/tvb_isa_dispatch.hpp"
#include "tvb/models/tvb_model_ad.hpp"
#include "tvb/models/tvb_model_configure.hpp"
#include "tvb/models/tvb_model_node_ad.hpp"
#include "tvb/models/tvb_model_registry.hpp"
#include "tvb/models/tvb_neural_ode_desc.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace tvb::models {

namespace {

constexpr size_t kMaxConfiguredDerivedFloats = 64ULL * 1024ULL * 1024ULL;

bool vec3_nonzero_finite(double x, double y, double z) noexcept {
  if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
    return false;
  }
  const double n2 = x * x + y * y + z * z;
  return std::isfinite(n2) && n2 > 0.0;
}

bool compute_codim3_arc_pair(const float *src6, float *dst6) {
  for (int i = 0; i < 6; ++i) {
    if (!std::isfinite(src6[i])) return false;
  }
  const double mu1_a = static_cast<double>(src6[0]);
  const double mu2_a = static_cast<double>(src6[1]);
  const double nu_a = static_cast<double>(src6[2]);
  const double mu1_b = static_cast<double>(src6[3]);
  const double mu2_b = static_cast<double>(src6[4]);
  const double nu_b = static_cast<double>(src6[5]);
  if (!vec3_nonzero_finite(mu2_a, -mu1_a, nu_a) ||
      !vec3_nonzero_finite(mu2_b, -mu1_b, nu_b)) {
    return false;
  }
  double ef[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  ::tvb::ir::ad::recompute_epileptor_codim3_arc<double>(
      mu1_a, mu2_a, nu_a, mu1_b, mu2_b, nu_b, ef);
  if (!vec3_nonzero_finite(ef[0], ef[1], ef[2]) ||
      !vec3_nonzero_finite(ef[3], ef[4], ef[5])) {
    return false;
  }
  std::array<float, 6> tmp{};
  for (int i = 0; i < 6; ++i) {
    const float v = static_cast<float>(ef[i]);
    if (!std::isfinite(v)) return false;
    tmp[static_cast<size_t>(i)] = v;
  }
  for (int i = 0; i < 6; ++i) {
    dst6[i] = tmp[static_cast<size_t>(i)];
  }
  return true;
}

::tvb::ir::Codim3ArcKind resolve_codim3_arc_kind(const std::string &model_name,
                                                 int model_id) {
  const ::tvb::ir::ModelInfo *mi = nullptr;
  if (model_id >= 0) {
    mi = ::tvb::ir::ModelRegistry::instance().find_any_by_id(model_id);
  }
  if (mi == nullptr && !model_name.empty()) {
    mi = ::tvb::ir::ModelRegistry::instance().find_by_name(model_name);
  }
  if (mi != nullptr) {
    return mi->codim3_arc_kind;
  }
  if (model_name == "EpileptorCodim3") {
    return ::tvb::ir::Codim3ArcKind::Codim3_6;
  }
  if (model_name == "EpileptorCodim3SlowMod") {
    return ::tvb::ir::Codim3ArcKind::Codim3SlowMod_12;
  }
  return ::tvb::ir::Codim3ArcKind::None;
}

bool configure_codim3_arc_from_endpoints_kind(
    ::tvb::ir::Codim3ArcKind kind, float *params, size_t n_parm,
    const float *endpoints, size_t n_endpoints) {
  if (params == nullptr || endpoints == nullptr) {
    return false;
  }
  if (kind == ::tvb::ir::Codim3ArcKind::Codim3_6) {
    if (n_parm < 13u || n_endpoints < 6u) {
      return false;
    }
    return compute_codim3_arc_pair(endpoints, params + 7u);
  }
  if (kind == ::tvb::ir::Codim3ArcKind::Codim3SlowMod_12) {
    if (n_parm < 21u || n_endpoints < 12u) {
      return false;
    }
    std::array<float, 6> gh{};
    std::array<float, 6> lm{};
    if (!compute_codim3_arc_pair(endpoints, gh.data()) ||
        !compute_codim3_arc_pair(endpoints + 6u, lm.data())) {
      return false;
    }
    for (size_t k = 0; k < 6u; ++k) {
      params[9u + k] = gh[k];
      params[15u + k] = lm[k];
    }
    return true;
  }
  return false;
}

}  // namespace

uint32_t models_abi_version() noexcept {
  return ::tvb::ir::kIrVersion;
}

size_t models_registered_count() {
  return ::tvb::ir::ModelRegistry::instance().list_models().size();
}

bool models_executor_supported() noexcept {
  return ::tvb::cpp_executor_supported();
}

bool compute_reduced_set_derived(int model_id, int n_modes, const float *params,
                                 size_t n_parm, int nu, int nv,
                                 bool corrected_d_p,
                                 std::vector<float> &derived_out) {
  if (params == nullptr || n_modes <= 0 || nu < 2 || nv < 2 ||
      (nu % n_modes) != 0 || (nv % n_modes) != 0) {
    return false;
  }
  const ::tvb::ir::ModelInfo *mi =
      ::tvb::ir::ModelRegistry::instance().find_by_id(model_id);
  if (mi == nullptr) {
    return false;
  }
  const bool is_fhn =
      (mi->derived_kind == ::tvb::ir::DerivedKind::ReducedSetFHN);
  const bool is_hr =
      (mi->derived_kind == ::tvb::ir::DerivedKind::ReducedSetHR);
  if (!is_fhn && !is_hr) {
    return false;
  }
  const size_t req_parm = is_fhn ? 8u : 12u;
  if (n_parm < req_parm) {
    return false;
  }

  const size_t nm = static_cast<size_t>(n_modes);
  if (nm > std::numeric_limits<size_t>::max() / nm) return false;
  const size_t nm2 = nm * nm;
  if (nm2 > kMaxConfiguredDerivedFloats / 3u) return false;
  const size_t mat_part = 3u * nm2;
  const size_t vec_mult = is_fhn ? 6u : 12u;
  if (nm > (kMaxConfiguredDerivedFloats - mat_part) / vec_mult) return false;
  const size_t total = mat_part + vec_mult * nm;
  if (total > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return false;
  }

  if (is_fhn) {
    if (!std::isfinite(params[1]) || !std::isfinite(params[6]) ||
        !std::isfinite(params[7]) || !(params[6] > 0.0f)) {
      return false;
    }
    std::array<double, 8> p_d{};
    for (size_t k = 0; k < 8u; ++k) {
      p_d[k] = static_cast<double>(params[k]);
    }
    std::vector<double> drv_d(total);
    ::tvb::ir::ad::recompute_rsfhn_derived<double>(p_d.data(), n_modes, nu, nv,
                                                   drv_d.data());
    std::vector<float> drv_f(total);
    for (size_t i = 0; i < total; ++i) {
      const float v = static_cast<float>(drv_d[i]);
      if (!std::isfinite(v)) return false;
      drv_f[i] = v;
    }
    derived_out = std::move(drv_f);
    return true;
  }

  // ReducedSetHindmarshRose: r(0), a(1), b(2), c(3), d(4), s(5), xo(6), sigma(10), mu(11).
  for (size_t idx : {size_t{0}, size_t{1}, size_t{2}, size_t{3}, size_t{4},
                     size_t{5}, size_t{6}, size_t{10}, size_t{11}}) {
    if (!std::isfinite(params[idx])) return false;
  }
  if (!(params[10] > 0.0f)) {
    return false;
  }
  std::array<double, 12> p_d{};
  for (size_t k = 0; k < 12u; ++k) {
    p_d[k] = static_cast<double>(params[k]);
  }
  std::vector<double> drv_d(total);
  ::tvb::ir::ad::recompute_rshr_derived<double>(
      p_d.data(), n_modes, nu, nv, corrected_d_p, drv_d.data());
  std::vector<float> drv_f(total);
  for (size_t i = 0; i < total; ++i) {
    const float v = static_cast<float>(drv_d[i]);
    if (!std::isfinite(v)) return false;
    drv_f[i] = v;
  }
  derived_out = std::move(drv_f);
  return true;
}

bool configure_codim3_arc_from_endpoints(const std::string &model_name,
                                         int model_id, float *params,
                                         size_t n_parm, const float *endpoints,
                                         size_t n_endpoints) {
  if (params == nullptr || endpoints == nullptr) {
    return false;
  }
  const ::tvb::ir::Codim3ArcKind kind =
      resolve_codim3_arc_kind(model_name, model_id);
  return configure_codim3_arc_from_endpoints_kind(
      kind, params, n_parm, endpoints, n_endpoints);
}

bool configure_codim3_arc_params(const std::string &model_name, int model_id,
                                 float *params, size_t n_parm) {
  if (params == nullptr) {
    return false;
  }
  const ::tvb::ir::Codim3ArcKind kind =
      resolve_codim3_arc_kind(model_name, model_id);
  if (kind == ::tvb::ir::Codim3ArcKind::Codim3_6) {
    if (n_parm < 19u) {
      return false;
    }
    return configure_codim3_arc_from_endpoints_kind(
        kind, params, 13u, params + 13u, 6u);
  }
  if (kind == ::tvb::ir::Codim3ArcKind::Codim3SlowMod_12) {
    if (n_parm < 33u) {
      return false;
    }
    return configure_codim3_arc_from_endpoints_kind(
        kind, params, 21u, params + 21u, 12u);
  }
  return false;
}

bool subnet_needs_derived_recompute(int model_id,
                                    const std::string &param_name) noexcept {
  try {
    const ::tvb::ir::ModelInfo *mi =
        ::tvb::ir::ModelRegistry::instance().find_by_id(model_id);
    if (mi == nullptr) {
      return false;
    }
    if (mi->derived_kind == ::tvb::ir::DerivedKind::ReducedSetFHN) {
      return param_name == "a" || param_name == "sigma" ||
             param_name == "mu" || param_name == "nu" ||
             param_name == "nv" || param_name == "number_of_modes";
    }
    if (mi->derived_kind == ::tvb::ir::DerivedKind::ReducedSetHR) {
      return param_name == "r" || param_name == "a" || param_name == "b" ||
             param_name == "c" || param_name == "d" || param_name == "s" ||
             param_name == "xo" || param_name == "sigma" ||
             param_name == "mu" || param_name == "nu" ||
             param_name == "nv" || param_name == "number_of_modes";
    }
    if (mi->codim3_arc_kind == ::tvb::ir::Codim3ArcKind::Codim3_6) {
      return param_name == "mu1_start" || param_name == "mu2_start" ||
             param_name == "nu_start" || param_name == "mu1_stop" ||
             param_name == "mu2_stop" || param_name == "nu_stop";
    }
    if (mi->codim3_arc_kind == ::tvb::ir::Codim3ArcKind::Codim3SlowMod_12) {
      return param_name == "mu1_Ain" || param_name == "mu2_Ain" ||
             param_name == "nu_Ain" || param_name == "mu1_Aend" ||
             param_name == "mu2_Aend" || param_name == "nu_Aend" ||
             param_name == "mu1_Bin" || param_name == "mu2_Bin" ||
             param_name == "nu_Bin" || param_name == "mu1_Bend" ||
             param_name == "mu2_Bend" || param_name == "nu_Bend";
    }
    return false;
  } catch (...) {
    return false;
  }
}

}  // namespace tvb::models
