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

#include "tvb/core/tvb_enums.hpp"
#include "tvb/gpu/gpu_context.hpp"
#include "tvb/gpu/shader_archive.hpp"
#include "tvb/gpu/tvb_dl_metal_msl.hpp"
#include "tvb/gpu/tvb_dl_vk_spv.hpp"
#include "tvb/gpu/tvb_sweep_metal_msl.hpp"
#include "tvb/gpu/tvb_sweep_vk_spv.hpp"
#include "tvb/gpu/tvb_vk_api.hpp"

#include <cstdint>

namespace tvb::gpu {

/// Return the TVB GPU IR ABI version number.
uint32_t gpu_abi_version() noexcept {
  return ::tvb::ir::kIrVersion;
}

/// Return true if core sweep shaders (SPIR-V or Metal MSL) are available.
bool gpu_has_core_sweep_shaders() noexcept {
  return ::tvb::sweep_vk::has_core_sweep_spv() ||
         ::tvb::sweep_metal::has_core_sweep_msl();
}

/// Return true if `gpu_ctx` has a loaded ShaderArchive with core sweep shaders.
bool gpu_has_core_sweep_shaders(GpuContext &gpu_ctx) noexcept {
  auto arch = gpu_ctx.try_shader_archive_ptr();
  if (arch == nullptr) return false;
  return arch->has_core_sweep_spv() || arch->has_core_sweep_msl();
}

}  // namespace tvb::gpu
