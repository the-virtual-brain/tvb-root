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

#include "tvb/sim/tvb_balloon_windkessel.hpp"
#include "tvb/sim/tvb_compiled_network.hpp"
#include "tvb/sim/tvb_coupling.hpp"
#include "tvb/sim/tvb_feature_registry.hpp"
#include "tvb/sim/tvb_features.hpp"
#include "tvb/sim/tvb_ir_specs.hpp"
#include "tvb/sim/tvb_monitor_ad.hpp"
#include "tvb/sim/tvb_monitor_engines.hpp"
#include "tvb/sim/tvb_monitor_plan.hpp"
#include "tvb/sim/tvb_runner.hpp"
#include "tvb/sim/tvb_stim.hpp"
#include "tvb/sim/tvb_subnet_ad.hpp"
#include "tvb/sim/tvb_sweep.hpp"

#include <cstddef>
#include <cstdint>

namespace tvb::sim {

uint32_t sim_abi_version() noexcept {
  return ::tvb::ir::kIrVersion;
}

size_t sim_registered_feature_count() {
  return ::tvb::ir::FeatureRegistry::instance().list_features().size();
}

}  // namespace tvb::sim
