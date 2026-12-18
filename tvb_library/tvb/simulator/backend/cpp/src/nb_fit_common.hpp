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
#pragma once

// Shared helpers and common headers for TVB C++ fit/adjoint/optim/bayes
// nanobind binding translation units.

#include "nb_binding_common.hpp"

#include "../tvb_features.hpp"
#include "tvb/sim/tvb_subnet_ad.hpp"
#include "tvb_adjoint.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_dual.hpp"
#include "tvb_enums.hpp"
#include "tvb_features_ad.hpp"
#include "tvb_fit_posterior.hpp"
#include "tvb_ir_specs.hpp"
#include "tvb_isa_dispatch.hpp"
#include "tvb_model_ad.hpp"
#include "tvb_model_registry.hpp"
#include "tvb_monitor_plan.hpp"
#include "tvb_optim.hpp"
#include "tvb_runner.hpp"
#include "tvb_shooting_posterior.hpp"
#include "tvb_stan_laplace.hpp"
#include "tvb_stan_model.hpp"
#include "tvb_stan_nuts.hpp"
#include "tvb_stan_pathfinder.hpp"
#include "tvb_sweep.hpp"

namespace tvb::ir::fit_nb {

namespace nb = nanobind;
using namespace nb_detail;
using ::tvb::make_owned_array;
using ::tvb::make_owned_ndarray;

inline nb::module_ get_or_create_fit_submodule(nb::module_ &parent) {
  if (nb::hasattr(parent, "fit")) {
    return nb::borrow<nb::module_>(parent.attr("fit"));
  }
  return parent.def_submodule(
      "fit", "Differentiable C++ features, priors, batch pool & CppAdamW");
}

inline std::vector<double> parse_tc(nb::handle h, size_t &T, size_t &C,
                                    std::vector<size_t> &orig_shape) {
  auto v = to_double_vec(h, &orig_shape);
  if (orig_shape.empty()) {
    T = 1u;
    C = v.size();
    orig_shape = {v.size()};
  } else if (orig_shape.size() == 1u) {
    T = orig_shape[0];
    C = 1u;
  } else {
    T = orig_shape[0];
    C = 1u;
    for (size_t i = 1u; i < orig_shape.size(); ++i) {
      C = tvb::checked_mul_size(C, orig_shape[i], "parse_tc");
    }
  }
  return v;
}

inline nb::object vec_to_f64_shaped(const std::vector<double> &v,
                                    const std::vector<size_t> &shape) {
  auto arr = make_owned_array<double>(shape);
  if (v.size() != static_cast<size_t>(arr.size())) {
    throw std::invalid_argument("vec_to_f64_shaped: shape size mismatch");
  }
  if (!v.empty()) {
    std::memcpy(arr.data(), v.data(), v.size() * sizeof(double));
  }
  return nb::cast(arr, nb::rv_policy::move);
}

inline nb::object vec_to_i32_shaped(const std::vector<int32_t> &v,
                                    const std::vector<size_t> &shape) {
  size_t expected = 1u;
  for (size_t s : shape) {
    expected = tvb::checked_mul_size(expected, s, "vec_to_i32_shaped");
  }
  if (v.size() != expected) {
    throw std::invalid_argument("vec_to_i32_shaped: shape size mismatch");
  }
  auto arr = make_owned_array<int32_t>(shape);
  if (!v.empty()) {
    std::memcpy(arr.data(), v.data(), v.size() * sizeof(int32_t));
  }
  return nb::cast(arr, nb::rv_policy::move);
}

inline nb::object vec_to_u8_shaped(const std::vector<uint8_t> &v,
                                   const std::vector<size_t> &shape) {
  size_t expected = 1u;
  for (size_t s : shape) {
    expected = tvb::checked_mul_size(expected, s, "vec_to_u8_shaped");
  }
  if (v.size() != expected) {
    throw std::invalid_argument("vec_to_u8_shaped: shape size mismatch");
  }
  auto arr = make_owned_array<uint8_t>(shape);
  if (!v.empty()) {
    std::memcpy(arr.data(), v.data(), v.size() * sizeof(uint8_t));
  }
  return nb::cast(arr, nb::rv_policy::move);
}

inline nb::object vec_to_i64_shaped(const std::vector<int64_t> &v,
                                    const std::vector<size_t> &shape) {
  size_t expected = 1u;
  for (size_t s : shape) {
    expected = tvb::checked_mul_size(expected, s, "vec_to_i64_shaped");
  }
  if (v.size() != expected) {
    throw std::invalid_argument("vec_to_i64_shaped: shape size mismatch");
  }
  auto arr = make_owned_array<int64_t>(shape);
  if (!v.empty()) {
    std::memcpy(arr.data(), v.data(), v.size() * sizeof(int64_t));
  }
  return nb::cast(arr, nb::rv_policy::move);
}

inline std::vector<double> opt_f64_expected(nb::object h, size_t expected_len,
                                            const char *name) {
  if (h.is_none()) return {};
  std::vector<size_t> sh;
  auto v = to_double_vec(h, &sh);
  if (v.size() != expected_len) {
    throw std::invalid_argument(
        std::string(name) + ": size mismatch (" + std::to_string(v.size()) +
        " vs expected " + std::to_string(expected_len) + ")");
  }
  return v;
}

inline std::vector<double> req_f64_expected(nb::handle h, size_t expected_len,
                                            const char *name) {
  if (h.is_none()) {
    throw std::invalid_argument(std::string(name) + " must not be None");
  }
  std::vector<size_t> sh;
  auto v = to_double_vec(h, &sh);
  if (v.size() != expected_len) {
    throw std::invalid_argument(
        std::string(name) + ": size mismatch (" + std::to_string(v.size()) +
        " vs expected " + std::to_string(expected_len) + ")");
  }
  return v;
}

inline std::vector<double> req_f64_shaped(
    nb::handle h, const std::vector<size_t> &expected_shape,
    const char *name) {
  if (h.is_none()) {
    throw std::invalid_argument(std::string(name) + " must not be None");
  }
  std::vector<size_t> sh;
  auto v = to_double_vec(h, &sh);
  size_t expected_len = 1u;
  for (size_t d : expected_shape) {
    expected_len = tvb::checked_mul_size(expected_len, d, "req_f64_shaped");
  }
  if (v.size() != expected_len || (!sh.empty() && sh != expected_shape)) {
    throw std::invalid_argument(std::string(name) +
                                ": shape mismatch vs input y");
  }
  return v;
}

inline std::vector<double> opt_f64_shaped(
    nb::object h, const std::vector<size_t> &expected_shape,
    const char *name) {
  if (h.is_none()) return {};
  std::vector<size_t> sh;
  auto v = to_double_vec(h, &sh);
  size_t expected_len = 1u;
  for (size_t d : expected_shape) {
    expected_len = tvb::checked_mul_size(expected_len, d, "opt_f64_shaped");
  }
  if (v.size() != expected_len || (!sh.empty() && sh != expected_shape)) {
    throw std::invalid_argument(std::string(name) +
                                ": shape mismatch vs input y");
  }
  return v;
}

inline nb::object vec_to_f64_shaped_checked(const std::vector<double> &v,
                                            const std::vector<size_t> &shape,
                                            const char *ctx) {
  const std::vector<size_t> eff_sh =
      shape.empty() ? std::vector<size_t>{v.size()} : shape;
  const size_t expected =
      tvb::fit::feat::detail::checked_shape_size(eff_sh, ctx);
  if (v.size() != expected) {
    throw std::invalid_argument(
        std::string(ctx) + ": buffer size (" + std::to_string(v.size()) +
        ") does not match shape product (" + std::to_string(expected) + ")");
  }
  return vec_to_f64_shaped(v, eff_sh);
}

inline std::vector<tvb::fit::optim::FitTargetVariant> extract_fit_targets(
    nb::handle targets_h) {
  using tvb::fit::feat::FeatureTargetSpec;
  using tvb::fit::feat::TrajectoryTargetSpec;
  using tvb::fit::optim::FitTargetVariant;
  std::vector<FitTargetVariant> out;
  if (targets_h.is_none()) return out;
  if (!is_non_string_sequence(targets_h)) {
    throw std::invalid_argument(
        "targets must be a sequence of TrajectoryTargetSpec or "
        "FeatureTargetSpec");
  }
  nb::sequence seq = nb::borrow<nb::sequence>(targets_h);
  out.reserve(nb::len(seq));
  for (nb::handle item : seq) {
    if (nb::isinstance<TrajectoryTargetSpec>(item)) {
      out.emplace_back(nb::cast<TrajectoryTargetSpec>(item));
    } else if (nb::isinstance<FeatureTargetSpec>(item)) {
      out.emplace_back(nb::cast<FeatureTargetSpec>(item));
    } else {
      throw std::invalid_argument(
          "targets elements must be TrajectoryTargetSpec or "
          "FeatureTargetSpec");
    }
  }
  return out;
}

}  // namespace tvb::ir::fit_nb
