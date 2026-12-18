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

/// @file sim.hpp
/// @brief Curated umbrella header for `tvb::sim` (Tier 3).

/// @defgroup tvb_sim Simulation & Parameter Sweeps (tvb::sim)
/// @brief MosaicBuilder, NetworkSession, IrRunner, CPU/GPU SweepRunner, monitors, and features.

#include "models.hpp"
#include "gdist/tvb_gdist.hpp"
#include "gpu/gpu_context.hpp"
#include "gpu/shader_archive.hpp"
#include "sim/mosaic_builder.hpp"
#include "sim/network_session.hpp"
#include "sim/tvb_adjoint_types.hpp"
#include "sim/tvb_balloon_windkessel.hpp"
#include "sim/tvb_compiled_network.hpp"
#include "sim/tvb_coupling.hpp"
#include "sim/tvb_feature_registry.hpp"
#include "sim/tvb_features.hpp"
#include "sim/tvb_gpu_device_types.hpp"
#include "sim/tvb_ir_specs.hpp"
#include "sim/tvb_monitor_ad.hpp"
#include "sim/tvb_monitor_engines.hpp"
#include "sim/tvb_monitor_plan.hpp"
#include "sim/tvb_runner.hpp"
#include "sim/tvb_runner_types.hpp"
#include "sim/tvb_stim.hpp"
#include "sim/tvb_subnet_ad.hpp"
#include "sim/tvb_sweep_types.hpp"
#include "sim/tvb_sweep.hpp"
#include "sim/tvb_gpu_device.hpp"
