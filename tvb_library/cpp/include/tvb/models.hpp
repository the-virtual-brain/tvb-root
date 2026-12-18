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

/// @file models.hpp
/// @brief Curated umbrella header for `tvb::models` (Tier 1).

/// @defgroup tvb_models Neural Mass Models & ExprVm (tvb::models)
/// @brief ModelRegistry, ExprVm bytecode/GPU emitters, `.configure()` math, and node AD/VJP.

#include "core.hpp"
#include "models/expr_vm.hpp"
#include "models/tvb_dfuns.hpp"
#include "models/tvb_equations.hpp"
#include "models/tvb_isa_dispatch.hpp"
#include "models/tvb_model_ad.hpp"
#include "models/tvb_model_configure.hpp"
#include "models/tvb_model_node_ad.hpp"
#include "models/tvb_model_registry.hpp"
#include "models/tvb_neural_ode_desc.hpp"
