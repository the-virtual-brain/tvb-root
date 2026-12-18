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

/// @file core.hpp
/// @brief Curated umbrella header for `tvb::core` (Tier 0).

/// @defgroup tvb_core Core Primitives (tvb::core)
/// @brief Foundational runtime utilities: execution context, thread pool, spans,
///        errors, forward-mode `Dual`, PRNGs, CBLAS/Accelerate linalg, and compensated math.

#include "core/compensated_math.hpp"
#include "core/errors.hpp"
#include "core/execution_context.hpp"
#include "core/parallel_for.hpp"
#include "core/span.hpp"
#include "core/thread_pool.hpp"
#include "core/tvb_abi.hpp"
#include "core/tvb_dual.hpp"
#include "core/tvb_enums.hpp"
#include "core/tvb_isa_probe.hpp"
#include "core/tvb_linalg.hpp"
#include "core/tvb_rng.hpp"
