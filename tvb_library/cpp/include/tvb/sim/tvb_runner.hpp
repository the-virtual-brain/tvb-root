#pragma once
/// @file tvb_runner.hpp
/// @brief Pure C++17 scalar (`W = 1`) IR simulation runner and checkpoint engine
///        for TVB C++ v2. Zero Python / nanobind dependencies.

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

#include "../core/tvb_abi.hpp"
#include "../core/tvb_rng.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_monitor_engines.hpp"
#include "tvb_monitor_plan.hpp"
#include "tvb_runner_types.hpp"

namespace tvb::ir {

/// @addtogroup tvb_sim
/// @{

// ---------------------------------------------------------------------------
// Per-stage model-declared local coupling helpers
// ---------------------------------------------------------------------------

/// @brief Evaluate model-declared local surface coupling channels for @p sn at state @p x_in.
/// @param sn Compiled subnetwork containing local coupling CSR matrices and source terms.
/// @param x_in Current state buffer `(n_svar, n_nodes, n_modes)`.
/// @param lc_src_buf Reusable scratch buffer resized to `n_nodes * n_modes`.
/// @param lc_val_buf Output local coupling channels `(n_lc_alloc, n_nodes, n_modes)`.
inline void eval_local_coupling_channels(const CompiledSubnet &sn,
                                         const float *x_in,
                                         std::vector<float> &lc_src_buf,
                                         std::vector<float> &lc_val_buf) {
  const int n_nodes = sn.n_nodes;
  const int n_modes = sn.n_modes;
  const size_t node_modes =
      static_cast<size_t>(n_nodes) * static_cast<size_t>(n_modes);
  const size_t n_lc = sn.lc_sources.size();
  const size_t n_lc_alloc =
      std::max(n_lc, static_cast<size_t>(std::max(0, sn.n_lc_channels)));
  lc_src_buf.resize(node_modes);
  lc_val_buf.assign(n_lc_alloc * node_modes, 0.0f);

  for (size_t ch = 0; ch < n_lc; ++ch) {
    const LocalSourceTerm &term = sn.lc_sources[ch];
    if (term.kind == LocalSourceKind::StateVar) {
      const float *src_a = x_in + static_cast<size_t>(term.svar_a) * node_modes;
      std::copy(src_a, src_a + node_modes, lc_src_buf.begin());
    } else if (term.kind == LocalSourceKind::StateDiff) {
      const float *src_a = x_in + static_cast<size_t>(term.svar_a) * node_modes;
      const float *src_b = x_in + static_cast<size_t>(term.svar_b) * node_modes;
      for (size_t k = 0; k < node_modes; ++k) {
        lc_src_buf[k] = src_a[k] - src_b[k];
      }
    } else if (term.kind == LocalSourceKind::LarterBreakspearQV) {
      // LarterBreakspear parameter indices: VT=25, d_V=26, QV_max=29.
      // sn.params layout: node-major (n_nodes, n_parm).
      const float *src_v = x_in + static_cast<size_t>(term.svar_a) * node_modes;
      for (int v = 0; v < n_nodes; ++v) {
        const float *pk =
            sn.params.data() +
            static_cast<size_t>(v) * static_cast<size_t>(sn.n_parm);
        const double VT = static_cast<double>(pk[25]);
        const double d_V = static_cast<double>(pk[26]);
        const double QV_max = static_cast<double>(pk[29]);
        for (int m = 0; m < n_modes; ++m) {
          const size_t off =
              static_cast<size_t>(v) * static_cast<size_t>(n_modes) +
              static_cast<size_t>(m);
          const double V = static_cast<double>(src_v[off]);
          lc_src_buf[off] = static_cast<float>(
              0.5 * QV_max * (1.0 + std::tanh((V - VT) / d_V)));
        }
      }
    }

    float *dst_ch = lc_val_buf.data() + ch * node_modes;
    for (int v = 0; v < n_nodes; ++v) {
      const int i0 = sn.lc_indptr[static_cast<size_t>(v)];
      const int i1 = sn.lc_indptr[static_cast<size_t>(v + 1)];
      for (int m = 0; m < n_modes; ++m) {
        double acc = 0.0;
        for (int nz = i0; nz < i1; ++nz) {
          const int col = sn.lc_indices[static_cast<size_t>(nz)];
          const float w = sn.lc_weights[static_cast<size_t>(nz)];
          acc += static_cast<double>(w) *
                 static_cast<double>(
                     lc_src_buf[static_cast<size_t>(col) *
                                    static_cast<size_t>(n_modes) +
                                static_cast<size_t>(m)]);
        }
        dst_ch[static_cast<size_t>(v) * static_cast<size_t>(n_modes) +
               static_cast<size_t>(m)] = static_cast<float>(acc);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Scalar (W=1) IR simulation runner
// ---------------------------------------------------------------------------

/// @brief Scalar (`W = 1`) single-trajectory simulation runner for a @ref CompiledNetwork and @ref MonitorPlan.
/// @note Rejects re-entrant/concurrent stepping (`advance`, `run`) on the same instance; share the
///       underlying `CompiledNetwork` across independent `IrRunner` instances for parallel runs.
class IrRunner {
 public:
  /// @brief Construct a simulation runner bound to @p net and optional @p plan.
  /// @param net Immutable compiled network IR (must not be null).
  /// @param plan Optional immutable monitor plan (`nullptr` creates an empty plan).
  /// @throws std::invalid_argument If @p net is null or inconsistent with @p plan.
  explicit IrRunner(std::shared_ptr<const CompiledNetwork> net,
                    std::shared_ptr<const MonitorPlan> plan = nullptr);

  /// @brief Return bound compiled network.
  /// @return Shared pointer to the immutable @ref CompiledNetwork.
  std::shared_ptr<const CompiledNetwork> network() const { return net_; }
  /// @brief Return bound monitor plan (may be `nullptr` if none was supplied).
  /// @return Shared pointer to the immutable @ref MonitorPlan.
  std::shared_ptr<const MonitorPlan> monitor_plan() const { return plan_; }
  /// @brief Return `true` if a non-finite divergence or runtime error latched in this runner.
  /// @return True when the runner is latched in a terminal error state until `reset()` or `restore()`.
  bool has_terminal_error() const;
  /// @brief Return current global master step counter.
  /// @return Elapsed master ticks `t_abs`.
  uint64_t t_abs() const;
  /// @brief Return current global stimulus step counter.
  /// @return Elapsed stimulus ticks `stim_step`.
  uint64_t stim_step() const;

  /// @brief Borrow live state buffer `(n_svar, n_nodes, n_modes)` for subnetwork @p si.
  /// @param si 0-based subnetwork index.
  /// @return Const reference to the live state buffer.
  /// @throws std::out_of_range If @p si is out of range.
  const std::vector<float> &state(int si) const;

  /// @brief Return a copy of live state buffer for subnetwork @p si.
  /// @param si 0-based subnetwork index.
  /// @return Copy of the live state buffer.
  /// @throws std::out_of_range If @p si is out of range.
  std::vector<float> copy_state(int si) const;

  /// @brief Borrow live afferent coupling buffer for subnetwork @p si.
  /// @param si 0-based subnetwork index.
  /// @return Const reference to the live coupling buffer `(n_cvar, n_nodes, n_modes)`.
  /// @throws std::out_of_range If @p si is out of range.
  const std::vector<float> &coupling(int si) const;

  /// @brief Return a copy of live afferent coupling buffer for subnetwork @p si.
  /// @param si 0-based subnetwork index.
  /// @return Copy of the live coupling buffer.
  /// @throws std::out_of_range If @p si is out of range.
  std::vector<float> copy_coupling(int si) const;

  /// @brief Borrow circular delay history ring buffer for subnetwork @p si.
  /// @param si 0-based subnetwork index.
  /// @return Const reference to the history ring buffer `(n_hist_cvars, hist_n_nodes, n_modes, H_cap)`.
  /// @throws std::out_of_range If @p si is out of range.
  const std::vector<float> &hist_ring(int si) const;

  /// @brief Return a copy of circular delay history ring buffer for subnetwork @p si.
  /// @param si 0-based subnetwork index.
  /// @return Copy of the history ring buffer.
  /// @throws std::out_of_range If @p si is out of range.
  std::vector<float> copy_hist_ring(int si) const;

  /// @brief Return local integration step count for subnetwork @p si.
  /// @param si 0-based subnetwork index.
  /// @return Local step counter for subnetwork @p si.
  /// @throws std::out_of_range If @p si is out of range.
  uint64_t subnet_step(int si) const;

  /// @brief Export NumPy MT19937 PRNG state for subnetwork @p si.
  /// @param si 0-based subnetwork index.
  /// @return Snapshot of the subnetwork's @ref tvb::NumPyMT19937State.
  /// @throws std::out_of_range If @p si is out of range.
  tvb::NumPyMT19937State get_mt_state(int si) const;

  /// @brief Restore NumPy MT19937 PRNG state for subnetwork @p si.
  /// @param si 0-based subnetwork index.
  /// @param st Validated PRNG state to install.
  /// @throws std::out_of_range If @p si is out of range.
  /// @throws std::invalid_argument If @p st is invalid.
  void set_mt_state(int si, const tvb::NumPyMT19937State &st);

  /// @brief Borrow colored Ornstein-Uhlenbeck state vector for subnetwork @p si.
  /// @param si 0-based subnetwork index.
  /// @return Const reference to the OU `eta` buffer.
  /// @throws std::out_of_range If @p si is out of range.
  const std::vector<double> &get_ou_eta(int si) const;

  /// @brief Return a copy of colored Ornstein-Uhlenbeck state vector for subnetwork @p si.
  /// @param si 0-based subnetwork index.
  /// @return Copy of the OU `eta` buffer.
  /// @throws std::out_of_range If @p si is out of range.
  std::vector<double> copy_ou_eta(int si) const;

  /// @brief Overwrite colored Ornstein-Uhlenbeck state vector for subnetwork @p si.
  /// @param si 0-based subnetwork index.
  /// @param data Pointer to finite OU `eta` values.
  /// @param len Element count matching subnetwork `ou_eta` size.
  /// @throws std::out_of_range If @p si is out of range.
  /// @throws std::invalid_argument On size mismatch or non-finite values.
  void set_ou_eta(int si, const double *data, size_t len);

  /// @brief Reset all subnetworks, history rings, RNGs, and monitors to t=0 initial conditions.
  void reset();

  /// @brief Overwrite the live state buffer of subnetwork @p si without resetting history/time.
  /// @param si 0-based subnetwork index.
  /// @param x State buffer of length `n_svar * n_nodes * n_modes`.
  /// @param len Number of floats in @p x.
  /// @throws std::out_of_range If @p si is out of range.
  /// @throws std::invalid_argument On null pointer or length mismatch.
  void set_live_state(int si, const float *x, size_t len);

  /// @brief Set initial state for subnetwork @p si (used to populate initial delay history).
  /// @param si 0-based subnetwork index.
  /// @param x0 Initial state buffer of length `n_svar * n_nodes * n_modes`.
  /// @param len Number of floats in @p x0.
  /// @throws std::out_of_range If @p si is out of range.
  /// @throws std::invalid_argument On null pointer or length mismatch.
  void set_initial_state(int si, const float *x0, size_t len);

  /// @brief Load explicit prehistory for subnetwork @p si.
  ///
  /// @p hist layout is `(t_hist, n_var, n_node, n_modes)` contiguous float32,
  /// where `n_var = hist_is_cvars_only ? hist_cvars.size() : n_svar`. Supports
  /// both chronological (`classic_circular == false`) and TVB `SparseHistory`
  /// circular layouts (`classic_circular == true`).
  /// @param si 0-based subnetwork index.
  /// @param hist Flattened prehistory buffer.
  /// @param t_hist Number of prehistory time slices.
  /// @param hist_is_cvars_only True if @p hist stores only coupling variables, false for all state variables.
  /// @param current_state Optional current state buffer overriding the last history slice.
  /// @param abs_step Initial global master step counter.
  /// @param stim_step_init Initial stimulus step counter.
  /// @param classic_circular True if @p hist uses TVB `SparseHistory` circular indexing.
  /// @param hist_n_nodes_in Spatial node count in @p hist (`-1` uses `sn.hist_n_nodes`).
  /// @param hist_len Explicit element count for bounds validation (`size_t(-1)` skips length check).
  /// @param current_state_len Explicit element count for @p current_state validation.
  /// @throws std::out_of_range If @p si is out of range.
  /// @throws std::invalid_argument On invalid dimensions, layout mismatch, or truncated buffers.
  void set_initial_history(int si, const float *hist, int t_hist,
                           bool hist_is_cvars_only, const float *current_state,
                           uint64_t abs_step, uint64_t stim_step_init,
                           bool classic_circular = false,
                           int hist_n_nodes_in = -1,
                           size_t hist_len = static_cast<size_t>(-1),
                           size_t current_state_len = static_cast<size_t>(-1));

  /// @brief Export the last @p n_time committed cvar-only samples in classic TVB `SparseHistory` circular layout.
  /// @param si 0-based subnetwork index.
  /// @param n_time Number of recent history ticks to export.
  /// @return Flattened circular history buffer `(n_time, hist_cvars.size(), hist_n_nodes, n_modes)`.
  /// @throws std::out_of_range If @p si is out of range.
  /// @throws std::invalid_argument If @p n_time is negative or exceeds ring capacity.
  std::vector<float> export_classic_history(int si, int n_time) const;

  /// @brief Restore classic stock buffer and `m_step` for monitor @p mi.
  /// @param mi 0-based monitor index.
  /// @param stock Classic zero-init window buffer `(istep * sample_elems)`.
  /// @param len Element count of @p stock.
  /// @param m_step Monitor step counter to restore.
  /// @throws std::out_of_range If @p mi is out of range.
  /// @throws std::invalid_argument If monitor type or buffer length mismatches.
  void set_monitor_classic_stock(int mi, const float *stock, size_t len,
                                 uint64_t m_step);

  /// @brief Export classic stock buffer for monitor @p mi.
  /// @param mi 0-based monitor index.
  /// @return Copy of the monitor's classic stock buffer.
  /// @throws std::out_of_range If @p mi is out of range.
  std::vector<float> export_monitor_classic_stock(int mi) const;

  /// @brief Restore @ref WindowAvgState for monitor @p mon_idx.
  /// @param mon_idx 0-based monitor index.
  /// @param st Windowed accumulator state to restore.
  /// @throws std::out_of_range If @p mon_idx is out of range.
  /// @throws std::invalid_argument On monitor kind mismatch or invalid accumulator state.
  void set_monitor_window_state(int mon_idx, const WindowAvgState &st);

  /// @brief Export @ref WindowAvgState for monitor @p mon_idx.
  /// @param mon_idx 0-based monitor index.
  /// @return Snapshot of the monitor's @ref WindowAvgState.
  /// @throws std::out_of_range If @p mon_idx is out of range.
  WindowAvgState export_monitor_window_state(int mon_idx) const;

  /// @brief Return number of master steps until the next scheduled monitor emission.
  /// @return Positive step count until the earliest pending monitor emit (or `0` if no monitors).
  int steps_to_next_emit() const;

  /// @brief Restore HRF BOLD monitor stock and interim buffers (float64 overload).
  /// @param mon_idx 0-based monitor index.
  /// @param hrf_stock HRF convolution stock buffer `(hrf_len, n_voi, src_n_nodes, n_out_modes)`.
  /// @param hrf_len Element count of @p hrf_stock.
  /// @param interim_stock 4 ms interim stock buffer `(interim_istep, n_voi, src_n_nodes, n_out_modes)`.
  /// @param interim_len Element count of @p interim_stock.
  /// @param m_step Monitor step counter to restore.
  /// @param interim_count Optional explicit interim slot counter (`-1` derives from `m_step % interim_istep`).
  /// @throws std::out_of_range If @p mon_idx is out of range.
  /// @throws std::invalid_argument On monitor kind mismatch or buffer size error.
  void set_monitor_bold_state(size_t mon_idx, const double *hrf_stock,
                              size_t hrf_len, const double *interim_stock,
                              size_t interim_len, uint64_t m_step,
                              int interim_count = -1);

  /// @brief Restore HRF BOLD monitor stock and interim buffers (float32 overload).
  /// @copydetails set_monitor_bold_state
  void set_monitor_bold_state(size_t mon_idx, const float *hrf_stock,
                              size_t hrf_len, const float *interim_stock,
                              size_t interim_len, uint64_t m_step,
                              int interim_count = -1);

  /// @brief Export @ref BoldMonitorState for monitor @p mon_idx.
  /// @param mon_idx 0-based monitor index.
  /// @return Snapshot of the HRF BOLD monitor state.
  /// @throws std::out_of_range If @p mon_idx is out of range.
  /// @throws std::invalid_argument If monitor @p mon_idx is not an HRF BOLD monitor.
  BoldMonitorState export_monitor_bold_state(size_t mon_idx) const;

  /// @brief Restore accumulator and observation-noise RNG state for projection monitor @p mon_idx.
  /// @param mon_idx 0-based monitor index.
  /// @param accum Window accumulator buffer `(n_voi, n_sensors)` (or `nullptr`).
  /// @param accum_len Element count of @p accum.
  /// @param accum_count Number of samples accumulated in current window.
  /// @param m_step Monitor step counter to restore.
  /// @param mt_state Optional MT19937 PRNG state (or `nullptr`).
  /// @param ou_eta Optional colored observation-noise OU state `(n_sensors, n_voi)` (or `nullptr`).
  /// @param ou_eta_len Element count of @p ou_eta.
  /// @param philox_step Optional Philox counter to restore.
  /// @throws std::out_of_range If @p mon_idx is out of range.
  /// @throws std::invalid_argument On monitor kind mismatch or invalid buffer/state arguments.
  void set_monitor_projection_state(
      size_t mon_idx, const double *accum, size_t accum_len, int accum_count,
      uint64_t m_step, const tvb::NumPyMT19937State *mt_state = nullptr,
      const double *ou_eta = nullptr, size_t ou_eta_len = 0u,
      std::optional<uint64_t> philox_step = std::nullopt);

  /// @brief Export @ref ProjectionMonitorState for monitor @p mon_idx.
  /// @param mon_idx 0-based monitor index.
  /// @return Snapshot of the projection monitor state.
  /// @throws std::out_of_range If @p mon_idx is out of range.
  /// @throws std::invalid_argument If monitor @p mon_idx is not a projection monitor.
  ProjectionMonitorState export_monitor_projection_state(size_t mon_idx) const;

  /// @brief Advance simulation by @p n_steps master ticks with optional progress/cancel callback.
  ///
  /// When @p progress_cb is non-null, it is invoked after each completed master step as
  /// `progress_cb(step_1based, n_steps, t_abs)`. Returning `false` stops stepping
  /// immediately and returns the number of master steps executed so far.
  /// @param n_steps Number of master integration ticks (`>= 0`).
  /// @param progress_cb Optional callback `(step_1based, n_steps, t_abs) -> bool` (`false` cancels).
  /// @return Number of master steps actually executed.
  /// @throws std::invalid_argument If @p n_steps `< 0`.
  /// @throws std::runtime_error On re-entrant invocation (`BusyGuard`) or terminal error state.
  int advance(
      int n_steps,
      const std::function<bool(int, int, uint64_t)> &progress_cb = nullptr);

  /// @brief Drain and return all accumulated monitor output buffers since last drain.
  /// @return Vector of @ref DrainOutput buffers aligned with `monitor_plan()->monitors`.
  /// @throws std::runtime_error On re-entrant invocation (`BusyGuard`).
  std::vector<DrainOutput> drain();

  /// @brief Flush trailing partial window samples on monitors configured with `flush_partial_tail`.
  /// @throws std::runtime_error On re-entrant invocation (`BusyGuard`) or terminal error state.
  void finalize_partial_tails();

  /// @brief Advance @p n_steps master ticks and return drained monitor outputs.
  /// @param n_steps Number of master integration ticks (`>= 0`).
  /// @return Vector of @ref DrainOutput buffers aligned with `monitor_plan()->monitors`.
  /// @throws std::invalid_argument If @p n_steps `< 0`.
  /// @throws std::runtime_error On re-entrant invocation (`BusyGuard`) or terminal error state.
  std::vector<DrainOutput> run(int n_steps);

  /// @brief Capture a complete serializable @ref IrCheckpoint of the runner state.
  /// @return Serializable @ref IrCheckpoint snapshot.
  /// @throws std::runtime_error On re-entrant invocation (`BusyGuard`) or terminal error state.
  IrCheckpoint snapshot() const;

  /// @brief Validate and atomically restore full neural and monitor state from @p ckpt.
  /// @param ckpt Checkpoint produced by @ref snapshot.
  /// @throws std::invalid_argument If hashes, dimensions, or monitor blobs mismatch.
  /// @throws std::runtime_error On re-entrant invocation (`BusyGuard`).
  void restore(const IrCheckpoint &ckpt);

  /// @brief Validate and restore neural state from @p ckpt without requiring `plan_hash` match,
  ///        resetting monitor engines cleanly.
  /// @param ckpt Checkpoint produced by @ref snapshot.
  /// @throws std::invalid_argument If `network_hash` or subnetwork dimensions mismatch.
  /// @throws std::runtime_error On re-entrant invocation (`BusyGuard`).
  void restore_neural(const IrCheckpoint &ckpt);

 private:
  void require_not_terminal_error(const char *ctx) const;

  struct BusyGuard {
    std::atomic<bool> &flag;
    explicit BusyGuard(std::atomic<bool> &f) : flag(f) {
      if (flag.exchange(true, std::memory_order_acq_rel)) {
        throw std::runtime_error(
            "IrRunner is already executing (concurrent or re-entrant call rejected)");
      }
    }
    ~BusyGuard() { flag.store(false, std::memory_order_release); }
    BusyGuard(const BusyGuard &) = delete;
    BusyGuard &operator=(const BusyGuard &) = delete;
  };

  int advance_unlocked(
      int n_steps,
      const std::function<bool(int, int, uint64_t)> &progress_cb);

  std::vector<DrainOutput> drain_unlocked();
  struct SubnetNoiseRuntime {
    bool active = false;
    bool dirty = false;
    tvb::NumPyMT19937 mt{42u};
    std::vector<double> ou_eta;
    double E = 0.0;
    double sqrt_1_E2 = 0.0;
    double dt_sqrt_lambda = 0.0;
    double sqrt_dt = 0.0;
  };

  void check_subnet_idx(int si, const char *ctx) const;

  void check_monitor_idx(int mi, const char *ctx) const;

  void init_noise_runtime(size_t s);

  void generate_subnet_noise(size_t s, const float *x_cur,
                             uint64_t subnet_local_step);

  void init_monitors();

  void reset_monitors(uint64_t abs_step);

  void reset_drain_buffers();

  // Pool a single (n_nodes, n_modes) state plane to (n_rois, n_modes) using
  // sn.region_mapping and sn.inv_roi_counts (matching ReferenceBackend.surface_state_to_rois).
  void pool_plane_to_roi(const CompiledSubnet &sn, const float *plane,
                         float *roi_out) const;

  void pool_svar_to_roi(size_t s, const float *x_ptr, int sv,
                        float *roi_out) const;

  void prefill_ring_from_state(size_t s);

  void push_state_to_ring(size_t s, uint32_t slot);

  void apply_constraints(size_t s, float *target);

  void eval_dfun(size_t s, float *dx_out, const float *x_in) const;

  static bool eval_stim_amp(const CompiledStim &st, uint64_t idx,
                            float &amp_out);

  void apply_coupling_stimuli(size_t s, uint64_t t_abs_cur,
                              uint64_t stim_step_cur);

  bool compute_state_deriv_stimuli(size_t s, uint64_t subnet_abs_step_0based,
                                   uint64_t stim_step_cur);

  void apply_projection(const CompiledProjection &p, uint64_t t_abs_cur,
                        bool stage2,
                        std::vector<std::vector<float>> *dst_coupling = nullptr);

  void integrate_subnet_once_per_step(size_t s, uint64_t subnet_local_step);

  void step_once_per_step();

  // Rule A single-rate PerStage Heun:
  //   Stage 1: evaluate coupling from committed history, compute ALL predictors
  //            `xi[s]` across every subnet before ANY Stage 2 read.
  //   Stage 2: evaluate coupling reading `xi[src]` for idelay == 0 and history
  //            at `t_abs - idelay` for idelay > 0, then compute all correctors.
  void step_per_stage();

  float eval_voi_mode(size_t s, const VoiTerm &vt, int local_node,
                      int mode) const;

  float observe_node_value(size_t s, int voi_idx, int local_node,
                           ModeReduction red, int out_mode) const;

  float observe_cvar_value(size_t s, int cvar_idx, int local_node,
                           ModeReduction red, int out_mode,
                           bool post_step) const;

  void observe_monitor_sample(const CompiledMonitor &cm,
                              std::vector<float> &sample_out);

  void step_monitors();

  std::shared_ptr<const CompiledNetwork> net_;
  std::shared_ptr<const MonitorPlan> plan_;
  tvb::IsaKind exec_isa_{};
  mutable std::atomic<bool> busy_{false};
  bool terminal_error_ = false;
  bool has_stepped_ = false;
  bool pending_tail_flush_ = false;

  uint64_t t_abs_ = 0;
  uint64_t stim_step_ = 0;

  std::vector<int> mon_prev_emit_;
  std::vector<size_t> mon_prev_times_;
  std::vector<size_t> mon_prev_data_;

  std::vector<std::vector<float>> states_;
  std::vector<std::vector<float>> state_comps_;
  std::vector<float> clamp_pre_buf_;
  std::vector<std::vector<float>> dx_;
  std::vector<std::vector<float>> xi_;
  std::vector<std::vector<float>> dxi_;
  std::vector<std::vector<float>> rk_k2_;
  std::vector<std::vector<float>> rk_k3_;
  std::vector<std::vector<float>> rk_k4_;
  std::vector<std::vector<float>> stim_dx_;
  std::vector<std::vector<float>> noise_buf_;
  std::vector<SubnetNoiseRuntime> noise_rt_;
  std::vector<std::vector<float>> coupling_;
  std::vector<std::vector<float>> pre_step_coupling_;
  std::vector<std::vector<float>> post_coupling_;
  std::vector<std::vector<float>> hist_rings_;
  std::vector<uint64_t> subnet_steps_;

  bool has_pre_step_afferent_mon_ = false;
  bool has_post_step_afferent_mon_ = false;
  std::vector<MonitorEngine> mon_engines_;
  std::vector<DrainOutput> mon_outputs_;

  // Reusable scratch buffers (zero steady-state allocations).
  mutable std::vector<double> roi_acc_buf_;
  mutable std::vector<float> roi_tmp_buf_;
  mutable std::vector<float> lc_src_buf_;
  mutable std::vector<float> lc_val_buf_;
  std::vector<float> src_xi_roi_buf_;
  std::vector<float> tgt_x_roi_buf_;
  std::vector<float> roi_c_buf_;
  std::vector<float> ps_theta_col_buf_;
  std::vector<float> ps_c0_buf_;
  std::vector<float> gthr_buf_;
  std::vector<float> xi_tgt_buf_;
  std::vector<float> cx_buf_;
  std::vector<float> cx_comp_buf_;
  std::vector<float> v_buf_;
  std::vector<float> diag_ps_buf_;
  std::vector<float> node_obs_buf_;
  std::vector<float> mon_sample_buf_;
};

/// @}

}  // namespace tvb::ir
