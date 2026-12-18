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

#pragma once

/// @file ml.hpp
/// @brief Curated umbrella header for `tvb::ml` (Conditional Density Estimators,
///        20-op DL tape ABI, reverse-mode autodiff graph, and CPU tape executor).

/// @defgroup tvb_ml ML Tape & Density Estimators (tvb::ml)
/// @brief Peer tier: 20-op reverse-mode DlGraph / DlTape, CPU/GPU runners, and CDE estimators.

#include <cstdint>

#include "ml/dl_ops.hpp"
#include "ml/dl_tape.hpp"
#include "ml/tvb_cde.hpp"

namespace tvb::ml {

/// @addtogroup tvb_ml
/// @{

/// Convenience namespace alias exposing `tvb::cde` estimators under `tvb::ml::cde`.
namespace cde = ::tvb::cde;

/// @brief Return the compiled ABI version of `tvb::ml`.
/// @return Monotonic integer ABI version token.
uint32_t ml_abi_version() noexcept;

/// @}

}  // namespace tvb::ml
