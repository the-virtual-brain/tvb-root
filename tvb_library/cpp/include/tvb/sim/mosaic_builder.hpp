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

/// @file mosaic_builder.hpp
/// @brief Pure C++17 fluent @ref tvb::ir::MosaicBuilder for declarative multi-subnet
///        TVB C++ v2 IR networks, projections, and monitors. Zero Python / nanobind deps.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../core/span.hpp"
#include "../core/tvb_enums.hpp"
#include "../gdist/tvb_gdist.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_ir_specs.hpp"
#include "tvb_monitor_plan.hpp"

namespace tvb::ir {

/// @addtogroup tvb_sim
/// @{

/// @brief Build a validated @ref SubnetSpec populated from @ref ModelRegistry defaults.
/// @param model_name Registered TVB model name (e.g., `"MontbrioPazoRoxin"`).
/// @param n_nodes Number of nodes/regions (`> 0`).
/// @param dt Integration step size in milliseconds (`> 0`).
/// @param integrator Numerical integration scheme.
/// @param n_modes Number of modes per node (`> 0`; matches model or valid `ReducedSet*` divisor).
/// @param name Optional symbolic subnetwork name used in @ref ParamBindingTable paths.
/// @return Validated @ref SubnetSpec with default parameters and VOIs.
/// @throws std::invalid_argument If @p model_name is unregistered or dimensions/dt/integrator are invalid.
SubnetSpec make_subnet_spec_from_model(
    const std::string &model_name, int n_nodes, double dt,
    IntegratorKind integrator = IntegratorKind::Heun, int n_modes = 1,
    const std::string &name = "");

/// @brief Fluent builder for declarative multi-subnet TVB IR networks and monitors.
/// @code
/// tvb::ir::MosaicBuilder mb;
/// mb.add_region_subnet("ctx", "MontbrioPazoRoxin", 4, 0.05);
/// mb.add_monitor_temporal_average(1.0);
/// auto built = mb.build();
/// @endcode
class MosaicBuilder {
 public:
  /// @brief Immutable specification and compiled network/plan bundle produced by @ref build.
  struct BuiltSpec {
    NetworkSpec network;                             ///< Declarative multi-subnet network specification.
    std::vector<MonitorSpec> monitors;               ///< Declarative monitor specifications.
    std::shared_ptr<const CompiledNetwork> compiled; ///< Compiled immutable network IR.
    std::shared_ptr<const MonitorPlan> plan;         ///< Compiled immutable monitor plan.
  };

  MosaicBuilder() = default;

  /// @brief Append a region-level subnetwork and return its 0-based subnet index.
  /// @param name Symbolic subnetwork name.
  /// @param model_name Registered TVB model name.
  /// @param n_nodes Number of brain regions (`> 0`).
  /// @param dt Integration time step in milliseconds (`> 0`).
  /// @param integrator Numerical integration scheme.
  /// @param n_modes Number of modes per node (`> 0`).
  /// @param params Optional parameter array (empty uses model defaults, else `n_parm` or `n_nodes * n_parm`).
  /// @return 0-based index of the newly appended subnetwork.
  /// @throws std::invalid_argument On invalid model, dimensions, or non-finite/mismatched @p params.
  size_t add_region_subnet(
      const std::string &name, const std::string &model_name, int n_nodes,
      double dt, IntegratorKind integrator = IntegratorKind::Heun,
      int n_modes = 1, const std::vector<float> &params = {});

  /// @brief Append a cortical-surface subnetwork and return its 0-based subnet index.
  /// @param name Symbolic subnetwork name.
  /// @param model_name Registered TVB model name.
  /// @param n_vertices Number of surface mesh vertices (`> 0`).
  /// @param dt Integration time step in milliseconds (`> 0`).
  /// @param integrator Numerical integration scheme.
  /// @param region_mapping Optional vertex-to-ROI map of length `n_vertices` with entries `>= 0`.
  /// @param n_modes Number of modes per vertex (`> 0`).
  /// @param params Optional parameter array (empty uses defaults, else `n_parm` or `n_vertices * n_parm`).
  /// @return 0-based index of the newly appended surface subnetwork.
  /// @throws std::invalid_argument On invalid model, dimensions, or mismatched @p region_mapping / @p params.
  /// @throws std::out_of_range If any entry in @p region_mapping is negative.
  size_t add_surface_subnet(
      const std::string &name, const std::string &model_name, int n_vertices,
      double dt, IntegratorKind integrator = IntegratorKind::Heun,
      const std::vector<int32_t> &region_mapping = {}, int n_modes = 1,
      const std::vector<float> &params = {});

  /// @brief Add a dense connectivity projection from @p src_subnet to @p tgt_subnet (Span overload).
  /// @param name Symbolic projection name.
  /// @param src_subnet 0-based source subnetwork index.
  /// @param tgt_subnet 0-based target subnetwork index.
  /// @param weights Row-major dense weight matrix `(tgt_n, src_n)`.
  /// @param lengths Optional row-major dense tract lengths in mm `(tgt_n, src_n)`, or empty.
  /// @param cv Conduction velocity in mm/ms (`0` disables length-based integer delays).
  /// @param coupling Coupling function family.
  /// @param coupling_params Coupling parameters (empty selects defaults for @p coupling).
  /// @param scale Global scalar multiplier applied to projection output.
  /// @param weight_threshold Minimum `|w|` kept when sparsifying to CSR (`>= 0`).
  /// @return 0-based index of the newly appended projection.
  /// @throws std::out_of_range If @p src_subnet or @p tgt_subnet is out of range.
  /// @throws std::invalid_argument On shape mismatch, non-finite inputs, or delay overflow.
  size_t connect_dense(
      const std::string &name, int src_subnet, int tgt_subnet,
      tvb::Span<const float> weights, tvb::Span<const float> lengths,
      float cv, CouplingKind coupling = CouplingKind::Linear,
      tvb::Span<const float> coupling_params = tvb::Span<const float>{}, float scale = 1.0f,
      float weight_threshold = 0.0f);

  /// @brief Add a dense connectivity projection from @p src_subnet to @p tgt_subnet (vector overload).
  /// @copydetails connect_dense
  size_t connect_dense(
      const std::string &name, int src_subnet, int tgt_subnet,
      const std::vector<float> &weights, const std::vector<float> &lengths,
      float cv, CouplingKind coupling = CouplingKind::Linear,
      const std::vector<float> &coupling_params = {}, float scale = 1.0f,
      float weight_threshold = 0.0f) {
    return connect_dense(name, src_subnet, tgt_subnet,
                         tvb::Span<const float>(weights),
                         tvb::Span<const float>(lengths), cv, coupling,
                         tvb::Span<const float>(coupling_params), scale,
                         weight_threshold);
  }

  /// @brief Add a pre-compressed CSR connectivity projection from @p src_subnet to @p tgt_subnet.
  /// @param name Symbolic projection name.
  /// @param src_subnet 0-based source subnetwork index.
  /// @param tgt_subnet 0-based target subnetwork index.
  /// @param indptr Monotonic CSR row pointer array of length `tgt_n + 1` starting at `0`.
  /// @param indices CSR column indices of length `nnz` in `[0, src_n)`.
  /// @param weights CSR nonzero edge weights of length `nnz`.
  /// @param lengths Optional CSR tract lengths in mm of length `nnz`, or empty.
  /// @param cv Conduction velocity in mm/ms (`>= 0`).
  /// @param coupling Coupling function family.
  /// @param coupling_params Coupling parameters (empty selects defaults for @p coupling).
  /// @param scale Global scalar multiplier applied to projection output.
  /// @return 0-based index of the newly appended projection.
  /// @throws std::out_of_range If subnet or CSR column indices are out of range.
  /// @throws std::invalid_argument On invalid CSR structure, coupling parameters, or delay overflow.
  size_t connect_csr(
      const std::string &name, int src_subnet, int tgt_subnet,
      std::vector<int32_t> indptr, std::vector<int32_t> indices,
      std::vector<float> weights, std::vector<float> lengths, float cv,
      CouplingKind coupling = CouplingKind::Linear,
      const std::vector<float> &coupling_params = {}, float scale = 1.0f);

  /// @brief Compute geodesic local surface coupling on @p mesh and attach to @p subnet_idx.
  /// @param subnet_idx 0-based target surface subnetwork index.
  /// @param mesh Cortical triangle mesh matching `sn.n_nodes` vertices.
  /// @param cutoff_mm Geodesic truncation radius in mm (`> 0`).
  /// @param sigma_mm Gaussian kernel width `sigma` in mm (`> 0`).
  /// @param amplitude Row-normalized coupling amplitude multiplier.
  /// @param coupling Local coupling kind (currently reserved; linear weighted sum is applied).
  /// @param local_order Spatial neighborhood order (`>= 1`; reserved, order-1 kernel applied).
  /// @throws std::out_of_range If @p subnet_idx or CSC row indices are out of range.
  /// @throws std::invalid_argument On non-positive cutoffs, non-finite amplitude, or vertex mismatch.
  void connect_surface_local(
      int subnet_idx, const tvb::gdist::GeodesicMesh &mesh, double cutoff_mm,
      double sigma_mm, float amplitude = 1.0f,
      CouplingKind coupling = CouplingKind::Linear, int local_order = 1);

  /// @brief Append a `Raw` monitor and return its 0-based monitor index.
  /// @param period Sampling period in ms (`>= 0`; `Raw` always samples every step `dt`).
  /// @param voi_indices Observed VOI indices (empty selects all VOIs).
  /// @param scope Global or subnetwork-local observation scope.
  /// @param subnet_idx Target subnetwork index when `scope == MonitorScope::Local`.
  /// @return 0-based index of the newly appended monitor.
  /// @throws std::invalid_argument If @p period is non-finite or negative.
  size_t add_monitor_raw(double period = 0.0,
                         const std::vector<int> &voi_indices = {},
                         MonitorScope scope = MonitorScope::Global,
                         int subnet_idx = 0);

  /// @brief Append a `TemporalAverage` monitor and return its 0-based monitor index.
  /// @param period Averaging period in ms (`> 0`).
  /// @param voi_indices Observed VOI indices (empty selects all VOIs).
  /// @param scope Global or subnetwork-local observation scope.
  /// @param subnet_idx Target subnetwork index when `scope == MonitorScope::Local`.
  /// @return 0-based index of the newly appended monitor.
  /// @throws std::invalid_argument If @p period is not finite and `> 0`.
  size_t add_monitor_temporal_average(
      double period, const std::vector<int> &voi_indices = {},
      MonitorScope scope = MonitorScope::Global, int subnet_idx = 0);

  /// @brief Append a `Bold` hemodynamic monitor and return its 0-based monitor index.
  /// @param period BOLD sampling period in ms (`> 0`, default `2000.0`).
  /// @param voi_indices Observed VOI indices (empty selects all VOIs).
  /// @param scope Global or subnetwork-local observation scope.
  /// @param subnet_idx Target subnetwork index when `scope == MonitorScope::Local`.
  /// @return 0-based index of the newly appended monitor.
  /// @throws std::invalid_argument If @p period is not finite and `> 0`.
  size_t add_monitor_bold(double period = 2000.0,
                          const std::vector<int> &voi_indices = {},
                          MonitorScope scope = MonitorScope::Global,
                          int subnet_idx = 0);

  /// @brief Append an `EEG` sensor-projection monitor and return its 0-based monitor index.
  /// @param period Sampling period in ms (`> 0`).
  /// @param gain Row-major lead-field gain matrix of shape `(n_sensors, n_nodes)`.
  /// @param n_sensors Number of EEG sensor channels (`> 0`).
  /// @param voi_indices Observed VOI indices (empty selects all VOIs).
  /// @return 0-based index of the newly appended monitor.
  /// @throws std::invalid_argument If @p period `<= 0` or @p n_sensors `<= 0`.
  size_t add_monitor_eeg(double period, const std::vector<float> &gain,
                         int n_sensors,
                         const std::vector<int> &voi_indices = {});

  /// @brief Inspect the accumulated @ref NetworkSpec.
  /// @return Const reference to the declarative @ref NetworkSpec.
  const NetworkSpec &network_spec() const noexcept { return spec_; }
  /// @brief Inspect the accumulated @ref MonitorSpec list.
  /// @return Const reference to the declarative @ref MonitorSpec vector.
  const std::vector<MonitorSpec> &monitor_specs() const noexcept {
    return monitors_;
  }

  /// @brief Compile the network and monitor plan into a ready-to-run @ref BuiltSpec.
  /// @return Compiled @ref BuiltSpec bundle.
  /// @throws std::invalid_argument If network or monitor compilation fails.
  BuiltSpec build() const;

 private:
  NetworkSpec spec_;
  std::vector<MonitorSpec> monitors_;
};

/// @}

}  // namespace tvb::ir
