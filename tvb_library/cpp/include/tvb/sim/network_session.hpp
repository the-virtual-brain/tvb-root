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

/// @file network_session.hpp
/// @brief Pure C++17 stateful @ref tvb::ir::NetworkSession and @ref tvb::ir::ParamBindingTable
///        for TVB C++ v2 IR. Zero Python / nanobind dependencies.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../core/execution_context.hpp"
#include "../core/span.hpp"
#include "../core/tvb_enums.hpp"
#include "mosaic_builder.hpp"
#include "tvb_adjoint_types.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_ir_specs.hpp"
#include "tvb_monitor_plan.hpp"
#include "tvb_runner_types.hpp"
#include "tvb_sweep_types.hpp"

namespace tvb::ir {

/// @addtogroup tvb_sim
/// @{

class IrRunner;

/// @brief Dirty-tracking level determining whether parameter edits require recompilation.
enum class SessionDirtyState : int32_t {
  Clean = 0,          ///< Live compiled network and runner match the declarative specification.
  ValueOnlyDirty = 1, ///< Numeric parameters/weights changed; can be patched without recompiling.
  DelayDirty = 2,     ///< Conduction velocity changes exceeded current ring capacity; recompile needed.
  TopologyDirty = 3,  ///< Structural/topology changes require full recompilation.
};

/// @brief Resolved target reference for a symbolic parameter path in @ref ParamBindingTable.
struct ParamSlotRef {
  /// Owning component kind.
  enum class Kind {
    SubnetParam,     ///< Subnetwork model parameter (`"<subnet>.<param>"`).
    CouplingParam,   ///< Projection coupling parameter (`"<proj>.<param>"` or `"<proj>.cparam[k]"`).
    ProjectionScale, ///< Projection scalar coupling gain (`"<proj>.scale"`).
    ProjectionCv,    ///< Projection conduction velocity (`"<proj>.cv"`).
  };

  Kind kind = Kind::SubnetParam; ///< Owning component kind.
  int owner_idx = 0;             ///< 0-based index of the owning subnetwork or projection.
  int param_idx = 0;             ///< 0-based parameter slot index within the owning component.
  std::string param_name;        ///< Symbolic parameter leaf name.
};

/// @brief Symbolic path-to-parameter index lookup table built from a @ref NetworkSpec.
///
/// Registers canonical `"subnet.param"` paths (defaulting unnamed subnets/projections
/// to `"subnet_<i>"` and `"proj_<i>"`), `"proj.scale"`, `"proj.cv"`, `"proj.cparam[k]"`,
/// and named coupling parameter aliases.
class ParamBindingTable {
 public:
  ParamBindingTable() = default;
  /// @brief Index all named subnet, coupling, and projection parameters in @p spec.
  /// @param spec Declarative network specification to index.
  explicit ParamBindingTable(const NetworkSpec &spec);

  /// @brief Return `true` if @p path resolves unambiguously in the table.
  /// @param path Canonical `"subnet.param"` or `"proj.param"` path.
  /// @return True when registered and unambiguous.
  bool contains(const std::string &path) const;
  /// @brief Look up @p path, returning `std::nullopt` if absent or ambiguous.
  /// @param path Canonical `"subnet.param"` or `"proj.param"` path.
  /// @return Optional @ref ParamSlotRef.
  std::optional<ParamSlotRef> find(const std::string &path) const;
  /// @brief Resolve @p path or throw if missing or ambiguous.
  /// @param path Canonical `"subnet.param"` or `"proj.param"` path.
  /// @return Const reference to the resolved @ref ParamSlotRef.
  /// @throws std::invalid_argument If @p path collides across multiple components.
  /// @throws std::out_of_range If @p path is not registered.
  const ParamSlotRef &resolve(const std::string &path) const;
  /// @brief Return all registered canonical parameter paths.
  /// @return Const reference to the list of registered paths.
  const std::vector<std::string> &list_paths() const noexcept { return paths_; }
  /// @brief Return total number of registered paths.
  /// @return Number of paths in the table.
  size_t size() const noexcept { return paths_.size(); }

 private:
  void register_path(const std::string &path, ParamSlotRef ref);

  std::vector<std::string> paths_;
  std::unordered_map<std::string, ParamSlotRef> map_;
  std::unordered_set<std::string> ambiguous_;
};

/// @brief High-level stateful session managing live simulation, parameter patching,
///        checkpointing, sweeps, and cached adjoint workspaces.
/// @note Not internally synchronized; serialize mutations (`set_param`, `run`, `sweep`) per instance.
///       Holds shared immutable `CompiledNetwork` and `MonitorPlan` snapshots across recompiles.
class NetworkSession {
 public:
  /// @brief Construct a session from a declarative @p network and @p monitors.
  /// @param network Declarative multi-subnet network specification.
  /// @param monitors Declarative monitor specifications.
  /// @param ctx Execution context controlling thread pool, GPU preference, and cancellation.
  /// @throws std::invalid_argument If compilation or monitor planning fails.
  explicit NetworkSession(NetworkSpec network,
                          std::vector<MonitorSpec> monitors = {},
                          tvb::ExecutionContext ctx = {});

  /// @brief Construct a session from a @ref MosaicBuilder.
  /// @param builder Builder providing network and monitor specifications.
  /// @param ctx Execution context controlling thread pool, GPU preference, and cancellation.
  /// @throws std::invalid_argument If compilation or monitor planning fails.
  explicit NetworkSession(const MosaicBuilder &builder,
                          tvb::ExecutionContext ctx = {});

  ~NetworkSession();
  NetworkSession(const NetworkSession &) = delete;
  NetworkSession &operator=(const NetworkSession &) = delete;
  NetworkSession(NetworkSession &&) noexcept;
  NetworkSession &operator=(NetworkSession &&) noexcept;

  /// @brief Current dirty state wrt compiled network and live runner.
  /// @return Active @ref SessionDirtyState.
  SessionDirtyState dirty_state() const noexcept { return dirty_; }
  /// @brief Monotonic mutation revision counter.
  /// @return Revision counter incremented on parameter or weight edits.
  uint64_t revision() const noexcept { return revision_; }
  /// @brief Total number of full network compilations performed.
  /// @return Cumulative full compilation count.
  uint64_t compile_count() const noexcept { return compile_count_; }

  /// @brief Return declarative @ref NetworkSpec.
  /// @return Const reference to the session's @ref NetworkSpec.
  const NetworkSpec &network_spec() const noexcept { return spec_; }
  /// @brief Return configured @ref MonitorSpec list.
  /// @return Const reference to the session's @ref MonitorSpec vector.
  const std::vector<MonitorSpec> &monitor_specs() const noexcept {
    return monitor_specs_;
  }
  /// @brief Return symbolic @ref ParamBindingTable.
  /// @return Const reference to the session's @ref ParamBindingTable.
  const ParamBindingTable &binding_table() const noexcept {
    return binding_table_;
  }
  /// @brief Return current compiled network snapshot (or `nullptr` before first compilation).
  /// @return Shared pointer to the compiled network.
  std::shared_ptr<const CompiledNetwork> compiled_network() const noexcept {
    return compiled_work_;
  }
  /// @brief Return current compiled monitor plan.
  /// @return Shared pointer to the compiled @ref MonitorPlan.
  std::shared_ptr<const MonitorPlan> monitor_plan() const noexcept {
    return plan_;
  }
  /// @brief Return attached @ref tvb::ExecutionContext.
  /// @return Const reference to the attached execution context.
  const tvb::ExecutionContext &execution_context() const noexcept {
    return ctx_;
  }
  /// @brief Replace the attached @ref tvb::ExecutionContext.
  /// @param ctx New execution context.
  void set_execution_context(tvb::ExecutionContext ctx) {
    ctx_ = std::move(ctx);
  }

  /// @brief Set scalar parameter at symbolic @p path (broadcast across nodes).
  /// @param path Canonical `"subnet.param"` or `"proj.param"` path.
  /// @param value Finite scalar parameter value.
  /// @throws std::invalid_argument If @p value is non-finite or out of domain (e.g., negative `cv` or excessive delay).
  /// @throws std::out_of_range If @p path is unknown or index is out of range.
  void set_param(const std::string &path, float value);
  /// @brief Set per-node/per-element parameter values at symbolic @p path (Span overload).
  /// @param path Canonical `"subnet.param"` or `"proj.param"` path.
  /// @param values Parameter values of length `1` or `n_nodes` (for subnet parameters).
  /// @throws std::invalid_argument If @p values is empty, non-finite, or wrong length.
  /// @throws std::out_of_range If @p path is unknown.
  void set_param_vec(const std::string &path, tvb::Span<const float> values);
  /// @brief Set per-node/per-element parameter values at symbolic @p path (vector overload).
  /// @copydetails set_param_vec
  void set_param_vec(const std::string &path, const std::vector<float> &values) {
    set_param_vec(path, tvb::Span<const float>(values));
  }
  /// @brief Read current parameter values at symbolic @p path.
  /// @param path Canonical `"subnet.param"` or `"proj.param"` path.
  /// @return Vector of length `1` (uniform/projection) or `n_nodes` (heterogeneous subnet param).
  /// @throws std::out_of_range If @p path is unknown.
  /// @throws std::logic_error If the session has no compiled network (e.g. moved-from).
  std::vector<float> get_param(const std::string &path) const;

  /// @brief Update sparse weights for projection @p proj_idx in place (Span overload).
  /// @param proj_idx 0-based projection index in `network_spec().projections`.
  /// @param weights Replacement CSR nonzero weights matching `ProjectionSpec::weights.size()`.
  /// @throws std::out_of_range If @p proj_idx is out of range.
  /// @throws std::invalid_argument If weights contain non-finite values or size mismatches `nnz`.
  void update_projection_weights(int proj_idx, tvb::Span<const float> weights);
  /// @brief Update sparse weights for projection @p proj_idx in place (vector overload).
  /// @copydetails update_projection_weights
  void update_projection_weights(int proj_idx,
                                 const std::vector<float> &weights) {
    update_projection_weights(proj_idx, tvb::Span<const float>(weights));
  }

  /// @brief Synchronize value-only parameter edits into the live runner without recompiling.
  /// @throws std::invalid_argument If derived-table recomputation or delay recomputation fails.
  /// @throws std::logic_error If the session has no compiled network or runner (e.g. moved-from).
  void patch_live_runner_params();
  /// @brief Ensure compiled network, monitor plan, and runner reflect all pending edits.
  /// @throws std::invalid_argument If live patching or full recompilation fails.
  void ensure_compiled();

  /// @brief Set initial state for subnetwork @p subnet_idx (Span overload).
  /// @param subnet_idx 0-based subnetwork index.
  /// @param x0 Initial state vector `(n_svar, n_nodes, n_modes)`.
  /// @throws std::out_of_range If @p subnet_idx is out of range.
  /// @throws std::invalid_argument If @p x0 length mismatches subnetwork state size.
  void set_initial_state(int subnet_idx, tvb::Span<const float> x0);
  /// @brief Set initial state for subnetwork @p subnet_idx (vector overload).
  /// @copydetails set_initial_state
  void set_initial_state(int subnet_idx, const std::vector<float> &x0) {
    set_initial_state(subnet_idx, tvb::Span<const float>(x0));
  }
  /// @brief Reset runner state, history, and monitors to initial conditions.
  void reset();
  /// @brief Advance simulation by @p n_steps master ticks and drain monitor outputs.
  /// @param n_steps Number of master integration ticks (`>= 0`).
  /// @return Vector of @ref DrainOutput buffers aligned with `monitor_specs()`.
  /// @throws std::runtime_error If cancelled via `ExecutionContext` or runner encounters a terminal error.
  std::vector<DrainOutput> run(int n_steps);

  /// @brief Capture a serializable checkpoint of the live runner state.
  /// @return Serializable @ref IrCheckpoint.
  /// @throws std::logic_error If uncompiled edits (`dirty_state() != SessionDirtyState::Clean`) are pending.
  IrCheckpoint snapshot() const;
  /// @brief Restore runner state from @p ckpt.
  /// @param ckpt Checkpoint produced by @ref snapshot.
  /// @throws std::invalid_argument If @p ckpt is incompatible with the compiled network or plan.
  void restore(const IrCheckpoint &ckpt);

  /// @brief Execute a parameter sweep configured by @p cfg over the current network.
  /// @param cfg Sweep configuration.
  /// @return Completed @ref SweepResult with retained traces and/or extracted features.
  /// @throws std::invalid_argument If @p cfg is invalid.
  /// @throws std::runtime_error If cancelled via `ExecutionContext`.
  SweepResult sweep(const SweepConfig &cfg);

  /// @brief Return cumulative workspace reallocations from cached adjoint runs.
  /// @return Number of adjoint workspace reallocations since last full recompile.
  uint64_t adjoint_workspace_reallocs() const noexcept {
    return (adj_cache_ && adj_realloc_fn_) ? adj_realloc_fn_(adj_cache_.get())
                                            : 0u;
  }

  /// @cond
  std::shared_ptr<void> &adjoint_cache_slot() noexcept { return adj_cache_; }

  void set_adjoint_realloc_fn(uint64_t (*fn)(const void *)) noexcept {
    adj_realloc_fn_ = fn;
  }
  /// @endcond

 private:
  void full_compile();
  void rebuild_spec_to_compiled_proj_map();
  void escalate_dirty(SessionDirtyState next_state) noexcept;

  NetworkSpec spec_;
  std::vector<MonitorSpec> monitor_specs_;
  tvb::ExecutionContext ctx_;

  ParamBindingTable binding_table_;
  std::shared_ptr<CompiledNetwork> compiled_work_;
  std::shared_ptr<const MonitorPlan> plan_;
  std::vector<int> spec_to_compiled_proj_;

  std::unique_ptr<IrRunner> runner_;
  std::shared_ptr<void> adj_cache_;
  uint64_t (*adj_realloc_fn_)(const void *) = nullptr;

  SessionDirtyState dirty_ = SessionDirtyState::Clean;
  uint64_t revision_ = 0u;
  uint64_t compile_count_ = 0u;
};

/// @}

}  // namespace tvb::ir
