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

/// @file tvb.hpp
/// @brief Top-level freestanding TVB C++17 SDK umbrella header.
///
/// Transitive entry point exposing all 9 SDK tiers: `tvb::core`,
/// `tvb::models`, `tvb::gpu`, `tvb::gdist`, `tvb::bifurcation`, `tvb::sim`,
/// `tvb::ml`, `tvb::fit`, and `tvb::sbi`.

#include "core.hpp"
#include "models.hpp"
#include "gpu.hpp"
#include "gdist.hpp"
#include "bifurcation.hpp"
#include "sim.hpp"
#include "ml.hpp"
#include "fit.hpp"
#include "sbi.hpp"
