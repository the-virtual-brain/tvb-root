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
// ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
// FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for
// more details.
// You should have received a copy of the GNU General Public License along with
// this program.  If not, see <http://www.gnu.org/licenses/>.
//
// CITATION:
// When using The Virtual Brain for scientific publications, please cite it as
// explained here:
// https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

#pragma once

/// @file tvb_model_configure.hpp
/// Pure C++17 model `.configure()` derived-parameter computations for
/// ReducedSet* quadrature tables and EpileptorCodim3* great-arc frames.
/// Resides strictly in `tvb::models` with zero dependencies on `tvb::sim`.

#include <cstddef>
#include <string>
#include <vector>

namespace tvb::models {

/// @addtogroup tvb_models
/// @{

/// Default quadrature grid size `nu` for ReducedSet* models.
inline constexpr int kDefaultReducedSetNu = 1500;

/// Default quadrature grid size `nv` for ReducedSet* models.
inline constexpr int kDefaultReducedSetNv = 1500;

/// Compute the packed `derived_data` buffer for `ReducedSetFitzHughNagumo`
/// or `ReducedSetHindmarshRose` directly in C++ from node parameters and mode/grid
/// configuration (`nu`, `nv`, `n_modes`, `corrected_d_p`).
///
/// @param model_id Registered model identifier.
/// @param n_modes Number of modes (must divide both `nu` and `nv`).
/// @param params Pointer to a single node's parameter slice of length `n_parm`.
/// @param n_parm Number of parameters in `params` (>= 8 for RSFHN, >= 12 for RSHR).
/// @param nu Inhibitory quadrature grid count (>= 2, divisible by `n_modes`).
/// @param nv Excitatory quadrature grid count (>= 2, divisible by `n_modes`).
/// @param corrected_d_p Whether to use the corrected `d_i`/`p_i` quadrature for RSHR.
/// @param derived_out Output buffer populated with packed float32 derived arrays.
/// @return `true` if `model_id` is a ReducedSet* model and `derived_out` was
///         computed with finite values; `false` otherwise.
bool compute_reduced_set_derived(int model_id, int n_modes, const float *params,
                                 size_t n_parm, int nu, int nv,
                                 bool corrected_d_p,
                                 std::vector<float> &derived_out);

/// Recompute great-arc basis vectors (`E0..F2` at slots `7..12` for
/// `EpileptorCodim3`, or `G0..H2` at `9..14` and `L0..M2` at `15..20` for
/// `EpileptorCodim3SlowMod`) across a single node's parameter slice when trailing
/// arc endpoints (`13..18` or `21..32`) are present with finite non-zero norms.
///
/// @param model_name Model name (used if `model_id < 0` or unregistered).
/// @param model_id Registered model identifier (or `-1` to resolve by name).
/// @param params Mutable pointer to a single node's parameter slice of length `n_parm`.
/// @param n_parm Length of the parameter slice (`>= 19` for Codim3, `>= 33` for SlowMod).
/// @return `true` if arc inputs were valid and derived slots were updated; `false` otherwise.
bool configure_codim3_arc_params(const std::string &model_name, int model_id,
                                 float *params, size_t n_parm);

/// @brief Recompute great-arc basis vectors on stock `EpileptorCodim3` (13 params)
///        or `EpileptorCodim3SlowMod` (21 params) from explicit arc endpoint coordinates.
/// @param model_name Model name (used if `model_id < 0` or unregistered).
/// @param model_id Registered model identifier (or `-1` to resolve by name).
/// @param params Mutable pointer to a single node's parameter slice of length `n_parm`.
/// @param n_parm Length of @p params (`>= 13` for Codim3, `>= 21` for SlowMod).
/// @param endpoints Endpoint coordinates (`6` floats `[mu1_start..nu_stop]` for
///        Codim3, `12` floats `[mu1_Ain..nu_Bend]` for SlowMod).
/// @param n_endpoints Number of floats in @p endpoints.
/// @return `true` if endpoints were valid and derived basis slots were updated; `false` otherwise.
bool configure_codim3_arc_from_endpoints(const std::string &model_name,
                                         int model_id, float *params,
                                         size_t n_parm, const float *endpoints,
                                         size_t n_endpoints);

/// Return `true` when mutating `param_name` on model `model_id` requires
/// recomputing derived model tables or arc basis parameters.
///
/// @param model_id Registered model identifier.
/// @param param_name Parameter name being updated.
/// @return `true` if derived recomputation is required, `false` otherwise.
bool subnet_needs_derived_recompute(int model_id,
                                    const std::string &param_name) noexcept;

/// @}

}  // namespace tvb::models
