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
/// @file tvb_adjoint_types.hpp
/// @brief Value types (@ref tvb::ir::AdjointConfig, @ref tvb::ir::AdjointResult,
///        @ref tvb::ir::AdjointMemoryEstimate, and parameter/monitor overrides) shared
///        by @ref tvb::ir::NetworkSession (`tvb::sim`) and @ref tvb::ir::AdjointRunner (`tvb::fit`).

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "tvb_monitor_engines.hpp"
#include "tvb_sweep_types.hpp"

namespace tvb::ir {

/// @addtogroup tvb_fit
/// @{

/// @brief Dense float override vector targeting a projection's weights or lengths.
struct ProjFloatOverride {
  /// Target 0-based projection index.
  int proj_idx = 0;
  /// Dense override values aligned with the projection's CSR nonzeros.
  std::vector<float> values;
};

/// @brief Dense float override vector targeting a subnetwork (e.g. NeuralODE weights).
struct SubnetFloatOverride {
  /// Target 0-based subnetwork index.
  int subnet_idx = 0;
  /// Dense override vector for the subnetwork slot.
  std::vector<float> values;
};

/// @brief Quadrature / great-arc recomputation directive for differentiable `ReducedSet*` and `Codim3` models.
struct DerivedRecomputeSpec {
  /// Target 0-based subnetwork index.
  int subnet_idx = 0;
  /// First quadrature grid resolution (`0` uses model default).
  int nu = 0;
  /// Second quadrature grid resolution (`0` uses model default).
  int nv = 0;
  /// Whether `ReducedSet*` uses corrected `d` and `p` parameterization.
  bool corrected_d_p = false;
  /// Whether @ref codim3_arc contains valid start/stop control-point coordinates.
  bool has_codim3_arc = false;
  /// Great-arc endpoints `(mu1_start, mu2_start, nu_start, mu1_stop, mu2_stop, nu_stop)` for `EpileptorCodim3*`.
  std::array<double, 6> codim3_arc{};
};

/// @brief Override for a projection monitor gain matrix `(n_sensors, src_n_nodes)`.
struct MonitorGainOverride {
  /// Target 0-based monitor index.
  int monitor_idx = 0;
  /// Row-major gain matrix of shape `(n_sensors, src_n_nodes)`.
  std::vector<float> gain;
};

/// @brief Override for a BOLD HRF convolution kernel on monitor `monitor_idx`.
struct MonitorHrfOverride {
  /// Target 0-based monitor index.
  int monitor_idx = 0;
  /// Replacement HRF kernel weights in reverse-convolution order.
  std::vector<double> hrf_kernel;
};

/// @brief Override for Balloon-Windkessel hemodynamic parameters on monitor `monitor_idx`.
struct MonitorBwOverride {
  /// Target 0-based monitor index.
  int monitor_idx = 0;
  /// Ten Balloon-Windkessel biophysical parameters matching `tvb::balloon_windkessel::Parameters`.
  std::array<double, 10> params{};
  /// True when @ref params should replace the monitor's compiled parameters.
  bool has_params = false;
};

/// @brief Custom pre-simulation delay history buffer override for subnetwork `subnet_idx`.
struct InitialHistoryOverride {
  /// Target 0-based subnetwork index.
  int subnet_idx = 0;
  /// Flattened prehistory array of shape `(t_hist, n_var, n_nodes_in, n_modes)`.
  std::vector<float> history;
  /// Number of prehistory time slices in @ref history.
  int t_hist = 0;
  /// True if `n_var == hist_cvars.size()`, false if `n_var == n_svar`.
  bool hist_is_cvars_only = true;
  /// True if @ref history is in classic TVB `SparseHistory` circular layout.
  bool classic_circular = false;
  /// Source history node count (`-1` uses `CompiledSubnet::hist_n_nodes`).
  int hist_n_nodes = -1;
  /// Initial global master step counter at the start of the adjoint run.
  uint64_t abs_step = 0u;
  /// Initial global stimulus step counter.
  uint64_t stim_step_init = 0u;
};

/// @brief Pre-run Revolve schedule and memory footprint estimate returned by `AdjointRunner::estimate_memory_bytes`.
struct AdjointMemoryEstimate {
  /// Resolved checkpoint segment length `L` in master steps.
  int effective_segment_length = 0;
  /// Total number of Revolve segments covering `n_steps`.
  int effective_n_segments = 0;
  /// Effective number of live checkpoint slots allocated.
  int effective_n_checkpoints = 0;
  /// Bytes occupied by live forward/reverse state and history buffers.
  size_t live_bytes = 0;
  /// Bytes occupied by recorded monitor output buffers.
  size_t obs_bytes = 0;
  /// Bytes required per segment tape during replay.
  size_t tape_bytes = 0;
  /// Total bytes occupied by Revolve checkpoint slots.
  size_t chk_bytes = 0;
  /// Minimum bytes required to execute with a single checkpoint slot.
  size_t min_bytes = 0;
  /// Estimated total peak byte footprint (`live + obs + tape + chk`).
  size_t total_bytes = 0;
};

/// @brief Configuration for bounded-memory forward + reverse-mode adjoint runs.
struct AdjointConfig {
  /// Total number of master integration steps to execute.
  int n_steps = 0;
  /// Leading master steps excluded from loss evaluation.
  int burn_in_steps = 0;
  /// Checkpoint segment length (`<= 0` selects automatic `L` in `[32, 256]`).
  int segment_length = 64;
  /// Maximum Revolve checkpoint slots (`<= 0` derives count from @ref worker_scratch_budget_bytes).
  int max_checkpoints = 0;
  /// Memory budget in bytes governing automatic Revolve checkpoint allocation (default 256 MiB).
  size_t worker_scratch_budget_bytes = 256ULL * 1024ULL * 1024ULL;

  /// Whether to collect and return forward monitor outputs in @ref AdjointResult::outputs.
  bool collect_outputs = true;
  /// Whether to collect and return terminal subnetwork states in @ref AdjointResult::final_states.
  bool collect_final_states = true;

  /// Optional per-subnetwork initial states overriding default zero states.
  std::vector<std::vector<float>> initial_states;
  /// Optional per-subnetwork prehistory overrides.
  std::vector<InitialHistoryOverride> initial_histories;
  /// Scalar/vector parameter overrides applied prior to forward/reverse integration.
  std::vector<SweepOverrideSpec> overrides;
  /// Dense projection CSR weight overrides.
  std::vector<ProjFloatOverride> proj_weight_overrides;
  /// Dense projection CSR tract length overrides.
  std::vector<ProjFloatOverride> proj_length_overrides;
  /// Neural ODE MLP weight overrides per subnetwork.
  std::vector<SubnetFloatOverride> neural_ode_weight_overrides;
  /// Derived-table recomputation specs for differentiable `ReducedSet*` and `Codim3` models.
  std::vector<DerivedRecomputeSpec> derived_recompute;

  /// Projection/EEG/MEG/iEEG monitor gain matrix overrides.
  std::vector<MonitorGainOverride> monitor_gain_overrides;
  /// HRF BOLD monitor kernel overrides.
  std::vector<MonitorHrfOverride> monitor_hrf_overrides;
  /// Balloon-Windkessel hemodynamic parameter overrides.
  std::vector<MonitorBwOverride> monitor_bw_overrides;

  /// Enable gradient accumulation wrt subnetwork initial states.
  bool want_grad_initial_states = true;
  /// Enable gradient accumulation wrt subnetwork model parameters.
  bool want_grad_subnet_params = true;
  /// Enable gradient accumulation wrt Neural ODE MLP weights.
  bool want_grad_neural_ode_weights = true;
  /// Enable gradient accumulation wrt projection coupling parameters.
  bool want_grad_coupling_params = true;
  /// Enable gradient accumulation wrt projection global coupling scales.
  bool want_grad_coupling_scale = true;
  /// Enable gradient accumulation wrt projection CSR weights.
  bool want_grad_proj_weights = true;
  /// Enable gradient accumulation wrt projection conduction velocities.
  bool want_grad_proj_cv = true;
  /// Enable gradient accumulation wrt projection CSR tract lengths.
  bool want_grad_proj_lengths = true;
  /// Enable gradient accumulation wrt differentiable monitor parameters.
  bool want_grad_monitor_params = true;
  /// Enable gradient accumulation wrt stimulus scaling factors.
  bool want_grad_stim_scales = true;
};

/// @brief Forward outputs, final states, exact gradients, and Revolve diagnostics from adjoint execution.
struct AdjointResult {
  /// Scalar objective loss value evaluated over forward monitor outputs.
  double loss = 0.0;
  /// Forward monitor drain outputs (populated when @ref AdjointConfig::collect_outputs is true).
  std::vector<DrainOutput> outputs;
  /// Terminal subnetwork state vectors (populated when @ref AdjointConfig::collect_final_states is true).
  std::vector<std::vector<float>> final_states;

  /// Gradients wrt initial subnetwork states, indexed `[subnet_idx]`.
  std::vector<std::vector<double>> grad_initial_states;
  /// Gradients wrt subnetwork model parameters, indexed `[subnet_idx]`.
  std::vector<std::vector<double>> grad_subnet_params;
  /// Gradients wrt subnetwork derived-data buffers, indexed `[subnet_idx]`.
  std::vector<std::vector<double>> grad_subnet_derived;
  /// Gradients wrt Neural ODE weights, indexed `[subnet_idx]`.
  std::vector<std::vector<double>> grad_neural_ode_weights;
  /// Gradients wrt `EpileptorCodim3*` great-arc endpoints, indexed `[subnet_idx]`.
  std::vector<std::array<double, 6>> grad_codim3_arcs;

  /// Gradients wrt projection coupling parameters, indexed `[proj_idx]`.
  std::vector<std::vector<double>> grad_coupling_params;
  /// Gradients wrt projection global scales, indexed `[proj_idx]`.
  std::vector<double> grad_coupling_scale;
  /// Gradients wrt projection CSR weights, indexed `[proj_idx]`.
  std::vector<std::vector<double>> grad_proj_weights;
  /// Gradients wrt projection conduction velocities, indexed `[proj_idx]`.
  std::vector<double> grad_proj_cv;
  /// Gradients wrt projection CSR tract lengths, indexed `[proj_idx]`.
  std::vector<std::vector<double>> grad_proj_lengths;

  /// Gradients wrt per-subnetwork stimulus scales, indexed `[subnet_idx][stim_idx]`.
  std::vector<std::vector<double>> grad_stim_scales;

  /// Gradients wrt projection monitor gain matrices, indexed `[monitor_idx]`.
  std::vector<std::vector<double>> grad_monitor_gain;
  /// Gradients wrt HRF BOLD monitor kernels, indexed `[monitor_idx]`.
  std::vector<std::vector<double>> grad_monitor_hrf;
  /// Gradients wrt Balloon-Windkessel parameters, indexed `[monitor_idx]`.
  std::vector<std::vector<double>> grad_monitor_bw_params;

  /// Per-subnetwork `(n_svar, n_nodes, n_modes)` shapes for @ref grad_initial_states.
  std::vector<std::array<int, 3>> subnet_state_shapes;
  /// Per-subnetwork `(n_nodes, n_parm)` shapes for @ref grad_subnet_params.
  std::vector<std::array<int, 2>> subnet_parm_shapes;
  /// Per-monitor `(n_sensors, src_n_nodes)` shapes for @ref grad_monitor_gain.
  std::vector<std::array<int, 2>> monitor_gain_shapes;

  /// Resolved Revolve segment length `L`.
  int effective_segment_length = 0;
  /// Number of Revolve segments executed.
  int effective_n_segments = 0;
  /// Number of Revolve checkpoint slots used.
  int effective_n_checkpoints = 0;
  /// Estimated live state/history byte footprint.
  size_t estimated_live_bytes = 0;
  /// Estimated monitor output byte footprint.
  size_t estimated_obs_bytes = 0;
  /// Estimated per-segment tape byte footprint.
  size_t estimated_segment_tape_bytes = 0;
  /// Estimated single checkpoint slot byte footprint.
  size_t estimated_checkpoint_slot_bytes = 0;
  /// Estimated total peak byte footprint.
  size_t estimated_total_bytes = 0;
  /// Total forward integration steps executed in the initial forward pass.
  uint64_t forward_steps_executed = 0;
  /// Total forward steps re-executed during Revolve checkpoint recovery.
  uint64_t recompute_steps_executed = 0;
  /// Total forward steps executed while recording segment tapes.
  uint64_t tape_replay_steps_executed = 0;
  /// Total reverse-mode adjoint steps executed.
  uint64_t reverse_steps_executed = 0;
};

/// @}

}  // namespace tvb::ir
