#pragma once
/// @file tvb_adjoint.hpp
/// @brief Pure C++17 bounded-memory reverse-mode adjoint engine (binomial
///        Revolve checkpointing + ring overwrite undo tape + FP32-mixed master
///        accumulation) for TVB C++ v2 IR. Zero Python / nanobind dependencies.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../core/tvb_rng.hpp"
#include "../sim/tvb_compiled_network.hpp"
#include "../core/tvb_dual.hpp"
#include "../core/tvb_enums.hpp"
#include "../sim/tvb_ir_specs.hpp"
#include "../sim/tvb_monitor_ad.hpp"
#include "../sim/tvb_monitor_engines.hpp"
#include "../sim/tvb_monitor_plan.hpp"
#include "../sim/tvb_adjoint_types.hpp"
#include "../sim/tvb_runner.hpp"

namespace tvb::ir {

/// @addtogroup tvb_fit
/// @{

/// @cond
struct AdjointCheckpointSlot {
  bool valid = false;
  int seg_idx = -1;
  uint64_t t_abs = 0u;
  uint64_t stim_step = 0u;
  std::vector<std::vector<float>> states;
  std::vector<std::vector<float>> state_comps;
  std::vector<std::vector<float>> hist_rings;
  std::vector<uint64_t> subnet_steps;
  std::vector<uint8_t> has_noise;
  std::vector<tvb::NumPyMT19937State> mt_states;
  std::vector<std::vector<double>> ou_etas;
  std::vector<std::vector<uint8_t>> monitor_blobs;
  std::vector<int> emit_cursors;
};

struct StepSubnetRecord {
  bool active = false;
  uint32_t ring_slot = 0u;
  std::vector<float> x_pre;
  std::vector<float> c_stage1;
  std::vector<float> c_stage2;  // PerStage only
  std::vector<float> xi1;       // Heun / RK4 / PerStage
  std::vector<float> xi2;       // RK4
  std::vector<float> xi3;       // RK4
  std::vector<float> nz;        // active noise
  std::vector<float> dw;        // active Multiplicative noise only
  std::vector<float> ring_prev_slot;
  std::vector<uint64_t> mask_x;
  std::vector<uint64_t> mask_xi1;
  std::vector<uint64_t> mask_xi2;
  std::vector<uint64_t> mask_xi3;
};

struct StepRecord {
  uint64_t t_abs = 0u;
  uint64_t stim_step = 0u;
  std::vector<StepSubnetRecord> subnets;
  std::vector<mon_ad::MonitorStepRecord> mons;
};
/// @endcond

// ---------------------------------------------------------------------------
// AdjointRunner: Bounded-Memory Forward + Binomial-Revolve Reverse Executor
// ---------------------------------------------------------------------------

/// @brief Bounded-memory forward + binomial-Revolve reverse-mode adjoint executor.
/// @ingroup tvb_fit
/// @note Owns mutable tape/checkpoint buffers; use `tvb::fit::optim::FusedAdjointRunnerPool` for
///       concurrent multi-seed evaluations.
class AdjointRunner {
 public:
  /// @brief Construct an adjoint runner bound to @p net, optional @p plan, and @p cfg.
  explicit AdjointRunner(std::shared_ptr<const CompiledNetwork> net,
                         std::shared_ptr<const MonitorPlan> plan = nullptr,
                         AdjointConfig cfg = AdjointConfig{});

  /// @brief Return the working (possibly overridden) compiled network.
  const CompiledNetwork &working_network() const { return work_net_; }
  /// @brief Return the working (possibly overridden) monitor plan.
  const MonitorPlan &working_plan() const { return work_plan_; }
  /// @brief Return the original base compiled network shared pointer.
  const std::shared_ptr<const CompiledNetwork> &base_network() const noexcept;
  /// @brief Return the original base monitor plan shared pointer.
  const std::shared_ptr<const MonitorPlan> &base_plan() const noexcept;
  /// @brief Return estimated workspace byte footprint.
  size_t estimated_total_bytes() const noexcept { return est_total_bytes_; }

  /// @brief Execute the forward pass only and save root-spine checkpoints for @ref backward_from_forward.
  /// @param check_signals Optional periodic cooperative cancellation callback.
  /// @return Reference to internal @ref AdjointResult populated with forward outputs and diagnostics.
  const AdjointResult &forward(
      const std::function<void()> &check_signals = nullptr);

  /// @brief Execute forward and reverse-mode adjoint passes in one call.
  /// @param final_state_cotangents Per-subnet terminal state cotangents (empty skips).
  /// @param monitor_cotangents Per-monitor output cotangents (empty skips).
  /// @param check_signals Optional periodic cooperative cancellation callback.
  /// @return @ref AdjointResult containing outputs and accumulated parameter/state gradients.
  AdjointResult run_adjoint(
      const std::vector<std::vector<float>> &final_state_cotangents = {},
      const std::vector<std::vector<float>> &monitor_cotangents = {},
      const std::function<void()> &check_signals = nullptr);

  /// @brief Return active @ref AdjointConfig.
  const AdjointConfig &config() const noexcept { return cfg_; }
  /// @brief Return cumulative number of workspace reallocations.
  uint64_t workspace_realloc_count() const noexcept;

  /// @brief Reconfigure runner in place for a new @p cfg, reusing buffers when shapes match.
  /// @param cfg New adjoint configuration.
  void reset_with_config(const AdjointConfig &cfg);

  /// @brief Execute reverse-mode pass starting from an already-completed @ref forward run.
  /// @param final_state_cotangents Per-subnet terminal state cotangents (empty skips).
  /// @param monitor_cotangents Per-monitor output cotangents (empty skips).
  /// @param check_signals Optional periodic cooperative cancellation callback.
  /// @return @ref AdjointResult containing accumulated parameter/state gradients.
  AdjointResult backward_from_forward(
      const std::vector<std::vector<float>> &final_state_cotangents = {},
      const std::vector<std::vector<float>> &monitor_cotangents = {},
      const std::function<void()> &check_signals = nullptr);

  /// @brief Estimate memory usage in bytes for an adjoint run without allocating workspaces.
  /// @param net Compiled network model.
  /// @param plan Optional monitor plan.
  /// @param cfg Adjoint configuration.
  /// @return Breakdown of live, observation, tape, checkpoint, and total bytes.
  static AdjointMemoryEstimate estimate_memory_bytes(
      const std::shared_ptr<const CompiledNetwork> &net,
      const std::shared_ptr<const MonitorPlan> &plan,
      const AdjointConfig &cfg);

 private:
  struct BusyGuard {
    std::atomic<bool> &flag;
    explicit BusyGuard(std::atomic<bool> &f) : flag(f) {
      if (flag.exchange(true, std::memory_order_acq_rel)) {
        throw std::runtime_error(
            "AdjointRunner is already executing (concurrent or re-entrant call rejected)");
      }
    }
    ~BusyGuard() { flag.store(false, std::memory_order_release); }
    BusyGuard(const BusyGuard &) = delete;
    BusyGuard &operator=(const BusyGuard &) = delete;
  };
  struct SubnetNoiseRuntime {
    bool active = false;
    tvb::NumPyMT19937 mt{42u};
    std::vector<double> ou_eta;
    double E = 0.0;
    double sqrt_1_E2 = 0.0;
    double dt_sqrt_lambda = 0.0;
    double sqrt_dt = 0.0;
  };

  static void validate_config_shapes(
      const CompiledNetwork &net, const MonitorPlan &plan,
      const AdjointConfig &cfg, uint64_t *init_abs_out,
      uint64_t *init_stim_out);

  static AdjointMemoryEstimate compute_memory_estimate_with_hcaps(
      const CompiledNetwork &net, const MonitorPlan &plan,
      const AdjointConfig &cfg, const std::vector<uint32_t> &h_caps);

  void reset_workspace_in_place();

  void validate_and_prepare(bool allow_reuse = false);

  void apply_runtime_overrides();

  void allocate_working_storage();

  // ------------------------- Noise Initialization -------------------------

  void init_noise_runtime(size_t s);

  void generate_subnet_noise(size_t s, const float *x_cur,
                             uint64_t subnet_local_step);

  // ---------------------- Ring & ROI Pooling Helpers ----------------------

  void pool_plane_to_roi(const CompiledSubnet &sn, const float *plane,
                         float *roi_out) const;

  void pool_svar_to_roi(size_t s, const float *x_ptr, int sv,
                        float *roi_out) const;

  void scatter_roi_adj_to_svar(const CompiledSubnet &sn, const double *adj_roi,
                               double *adj_svar_plane) const;

  void prefill_ring_from_state(size_t s);

  void push_state_to_ring(size_t s, uint32_t slot, float *save_prev_slot);

  void undo_push_state_to_ring(size_t s, uint32_t slot,
                               const float *prev_slot_vals);

  void drain_initial_ring_adjoint(size_t s);

  // ----------------------- Forward Dfun & Stimuli -------------------------

  void eval_dfun(size_t s, float *dx_out, const float *x_in,
                 const float *c_in) const;

  void eval_dfun_vjp(size_t s, const float *x_in, const float *c_in,
                     const double *adj_dx_in, double *adj_x_out,
                     double *adj_c_out);

  static bool eval_stim_amp(const CompiledStim &st, uint64_t idx,
                            float &amp_out);

  void apply_coupling_stimuli(size_t s, uint64_t t_abs_cur,
                              uint64_t stim_step_cur);

  bool compute_state_deriv_stimuli(size_t s, uint64_t subnet_abs_step_0based,
                                   uint64_t stim_step_cur);

  void accumulate_coupling_stimuli_vjp(size_t s, uint64_t t_abs_cur,
                                       uint64_t stim_step_cur,
                                       const double *adj_c);

  void accumulate_state_deriv_stimuli_vjp(size_t s,
                                          uint64_t subnet_abs_step_0based,
                                          uint64_t stim_step_cur,
                                          const double *adj_sd);

  void accumulate_stim_sd_masked(size_t s, const CompiledSubnet &sn,
                                 uint64_t sub_step_0, uint64_t stim_step_cur,
                                 const double *adj_vec_a,
                                 const double *adj_vec_b, double scale);

  // ---------------------- Projections: Forward & VJP ----------------------

  void apply_projection(const CompiledProjection &p, uint64_t t_abs_cur,
                        bool stage2,
                        std::vector<std::vector<float>> *dst_coupling = nullptr);

  void apply_projection_vjp(size_t p_idx, const CompiledProjection &p,
                            uint64_t t_abs_cur, bool stage2,
                            const std::vector<std::vector<double>> &adj_c_src,
                            std::vector<std::vector<double>> &adj_tgt_x_dst);

  // ----------------------- Step Forward (With / Without Tape) -------------

  void integrate_subnet_once_per_step(size_t s, uint64_t subnet_local_step,
                                      StepSubnetRecord *rec);

  void step_forward(StepRecord *rec, bool record_outputs);

  // ----------------------- Forward Monitor Observation --------------------

  float eval_voi_mode(size_t s, const VoiTerm &vt, int local_node,
                      int mode) const;

  float observe_node_value(size_t s, int voi_idx, int local_node,
                           ModeReduction red, int out_mode) const;

  void observe_monitor_sample(const CompiledMonitor &cm,
                              std::vector<float> &sample_out);

  void scatter_monitor_sample_vjp(const CompiledMonitor &cm,
                                  const double *adj_sample);

  void step_monitors_forward(uint64_t t1, StepRecord *rec,
                             bool record_outputs);

  void step_monitors_backward(
      const StepRecord &rec,
      const std::vector<std::vector<float>> &monitor_cotangents);

  // ----------------------- Reverse One Master Tick ------------------------

  void reverse_one_tick(
      const StepRecord &rec,
      const std::vector<std::vector<float>> &monitor_cotangents);

  // ------------------ Checkpointing & Binomial Revolve --------------------

  void save_checkpoint(int slot_idx, int seg_idx);

  void restore_checkpoint(int slot_idx, int expected_seg_idx);

  void plan_root_spine_segments(std::vector<int> &spine_segs_out) const;

  void run_initial_forward(const std::function<void()> &check_signals);

  void advance_segment_no_tape(int seg_idx,
                               const std::function<void()> &check_signals);

  void tape_and_reverse_segment(
      int seg_idx, const std::vector<std::vector<float>> &monitor_cotangents,
      const std::function<void()> &check_signals);

  void revolve_subrange(
      int seg_beg, int seg_end, int anchor_slot, std::vector<int> &free_slots,
      const std::vector<std::vector<float>> &monitor_cotangents,
      const std::function<void()> &check_signals);

  void validate_cotangents(
      const std::vector<std::vector<float>> &final_state_cotangents,
      const std::vector<std::vector<float>> &monitor_cotangents) const;

  void run_reverse_revolve(
      const std::vector<std::vector<float>> &final_state_cotangents,
      const std::vector<std::vector<float>> &monitor_cotangents,
      const std::function<void()> &check_signals);

  // ------------------------- Member Variables -----------------------------

  std::shared_ptr<const CompiledNetwork> base_net_;
  std::shared_ptr<const MonitorPlan> base_plan_;
  AdjointConfig cfg_;
  tvb::IsaKind exec_isa_{};

  CompiledNetwork work_net_;
  MonitorPlan work_plan_;
  std::vector<std::optional<DerivedRecomputeSpec>> derived_specs_;

  int eff_L_ = 1;
  int eff_n_seg_ = 0;
  int eff_C_ = 0;
  size_t est_live_bytes_ = 0;
  size_t est_obs_bytes_ = 0;
  size_t est_tape_bytes_ = 0;
  size_t est_chk_bytes_ = 0;
  size_t est_total_bytes_ = 0;

  bool forward_done_ = false;
  bool spine_dirty_ = false;
  uint64_t init_abs_step_ = 0u;
  uint64_t init_stim_step_ = 0u;
  mutable std::atomic<bool> busy_{false};
  uint64_t t_abs_ = 0u;
  uint64_t stim_step_ = 0u;
  uint64_t forward_steps_executed_ = 0u;
  uint64_t recompute_steps_executed_ = 0u;
  uint64_t tape_replay_steps_executed_ = 0u;
  uint64_t reverse_steps_executed_ = 0u;

  std::vector<uint32_t> allocated_h_caps_;
  bool allocated_want_node_grad_ = false;
  bool allocated_want_stim_grad_ = false;
  bool allocated_want_pw_grad_ = false;
  bool allocated_want_pl_grad_ = false;
  std::atomic<uint64_t> workspace_realloc_count_{0u};

  std::vector<std::vector<float>> states_, state_comps_, dx_, xi_, dxi_, rk_k2_, rk_k3_,
      rk_k4_, stim_dx_, noise_buf_, dw_buf_, coupling_, hist_rings_;
  std::vector<SubnetNoiseRuntime> noise_rt_;
  std::vector<uint64_t> subnet_steps_;

  std::vector<std::vector<double>> adj_states_, adj_x_pre_, adj_xi_, adj_dx_,
      adj_dxi_, adj_k2_, adj_k3_, adj_k4_, adj_nz_, adj_coupling_,
      adj_hist_rings_;
  std::vector<std::vector<float>> adj_lc_;

  std::vector<std::vector<double>> grad_subnet_params_, grad_subnet_derived_,
      grad_neural_ode_weights_;
  std::vector<std::array<double, 6>> grad_codim3_arcs_;
  std::vector<std::vector<double>> grad_coupling_params_, grad_proj_weights_,
      grad_proj_lengths_;
  std::vector<double> grad_coupling_scale_, grad_proj_cv_;
  std::vector<std::vector<double>> grad_stim_scales_;
  std::vector<std::vector<double>> grad_monitor_gain_, grad_monitor_hrf_,
      grad_monitor_bw_params_;
  std::vector<double> adj_sd_buf_;

  bool has_pre_step_afferent_mon_ = false;
  bool has_post_step_afferent_mon_ = false;
  std::vector<std::vector<float>> pre_step_coupling_, post_coupling_;
  std::vector<std::vector<double>> adj_pre_coupling_, adj_post_coupling_;

  std::vector<MonitorEngine> mon_engines_;
  std::vector<DrainOutput> mon_outputs_;
  std::vector<mon_ad::MonitorAdjointState> mon_ad_;
  std::vector<uint8_t> mon_step_active_;
  std::vector<int> post_burn_emit_counts_;
  std::vector<int> recompute_emit_cursor_;
  std::vector<bool> partial_tail_emitted_;
  std::vector<int> partial_tail_count_;
  bool in_initial_forward_ = false;

  std::vector<int> root_spine_segs_;
  std::vector<AdjointCheckpointSlot> checkpoints_;
  std::vector<StepRecord> segment_tape_;
  AdjointResult result_;

  // Reusable scratch buffers
  mutable std::vector<double> roi_acc_buf_;
  mutable std::vector<float> roi_tmp_buf_;
  mutable std::vector<double> roi_adj_tmp_buf_;
  mutable std::vector<float> lc_src_buf_, lc_val_buf_;
  std::vector<float> src_xi_roi_buf_, tgt_x_roi_buf_, roi_c_buf_,
      ps_theta_col_buf_, ps_c0_buf_, gthr_buf_, xi_tgt_buf_, cx_buf_,
      cx_comp_buf_, v_buf_, diag_ps_buf_, node_obs_buf_, mon_sample_buf_;
  std::vector<uint64_t> tmp_mask_words_;
  std::vector<double> adj_src_xi_roi_buf_, adj_tgt_x_roi_buf_, roi_adj_buf_,
      adj_node_obs_buf_, adj_mon_sample_buf_;
  std::vector<float> tmp_adj_dx_f32_, tmp_adj_x_f32_, tmp_adj_c_f32_;
  std::vector<std::vector<uint8_t>> fixed_hist_slot_mask_;
  std::vector<uint8_t> has_sd_buf_, has_self_diag_buf_;
  std::vector<double> adj_ps_c0_buf_, adj_diag_ps_buf_, adj_theta_col_buf_,
      adj_gthr_buf_, adj_cx_buf_, cx_pre_d_buf_, cx_post_d_buf_,
      xi_tgt_d_buf_, adj_xi_tgt_buf_, v_d_buf_;
};

/// @brief One-shot convenience entry point running forward + adjoint sensitivity on @p net.
/// @param net Compiled network model.
/// @param plan Optional monitor plan.
/// @param cfg Adjoint configuration.
/// @param final_state_cotangents Per-subnet terminal state cotangents.
/// @param monitor_cotangents Per-monitor output cotangents.
/// @param check_signals Optional periodic cooperative cancellation callback.
/// @return @ref AdjointResult containing outputs and gradients.
AdjointResult run_adjoint(
    std::shared_ptr<const CompiledNetwork> net,
    std::shared_ptr<const MonitorPlan> plan = nullptr,
    AdjointConfig cfg = AdjointConfig{},
    const std::vector<std::vector<float>> &final_state_cotangents = {},
    const std::vector<std::vector<float>> &monitor_cotangents = {},
    const std::function<void()> &check_signals = nullptr);

class NetworkSession;

/// @}

}  // namespace tvb::ir

namespace tvb::fit {

/// @addtogroup tvb_fit
/// @{

/// @brief Execute reverse-mode adjoint sensitivity on a stateful `NetworkSession`,
///        reusing its opaque cached workspace across calls.
/// @param session Active stateful @ref tvb::ir::NetworkSession.
/// @param cfg Adjoint configuration.
/// @param final_state_cots Per-subnet terminal state cotangents.
/// @param mon_cots Per-monitor output cotangents.
/// @return @ref tvb::ir::AdjointResult containing outputs and gradients.
tvb::ir::AdjointResult adjoint_grad(
    tvb::ir::NetworkSession &session,
    const tvb::ir::AdjointConfig &cfg,
    const std::vector<std::vector<float>> &final_state_cots = {},
    const std::vector<std::vector<float>> &mon_cots = {});

/// @}

}  // namespace tvb::fit
