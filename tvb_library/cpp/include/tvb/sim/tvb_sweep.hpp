#pragma once
/// @file tvb_sweep.hpp
/// @brief Pure C++17 native SIMD + multi-threaded and GPU parameter
///        @ref tvb::ir::SweepRunner for TVB C++ v2.
///
/// Zero Python / nanobind dependencies; compiles cleanly with GCC, Clang,
/// AppleClang, MSVC, and Emscripten wasm32 (sequential fallback under `__EMSCRIPTEN__`).
/// Shares immutable @ref tvb::ir::CompiledNetwork and @ref tvb::ir::MonitorPlan by const reference
/// across workers, supports Tier-1 online streaming and Tier-2 batch features,
/// GPU dispatch (Vulkan, Metal, WebGPU), and atomic between-group checkpointing.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


#include "../core/tvb_abi.hpp"
#include "tvb_compiled_network.hpp"
#include "../core/tvb_enums.hpp"
#include "tvb_gpu_device.hpp"
#include "tvb_monitor_engines.hpp"
#include "tvb_monitor_plan.hpp"
#include "tvb_sweep_types.hpp"

namespace tvb::ir {

/// @addtogroup tvb_sim
/// @{

/// @brief Multi-threaded SIMD and GPU parameter sweep executor over a @ref CompiledNetwork.
/// @note Enforces non-reentrant execution via `BusyGuard`; safe to construct multiple runners sharing
///       the same immutable `CompiledNetwork` and `MonitorPlan`.
class SweepRunner {
 public:
  /// @brief Construct a sweep runner bound to @p net, @p plan, @p cfg, and optional @p gpu_ctx.
  /// @param net Immutable compiled network IR (must not be null).
  /// @param plan Immutable compiled monitor plan (must not be null).
  /// @param cfg Sweep configuration (override specs, width, steps, features, device).
  /// @param gpu_ctx Optional GPU execution context for hardware acceleration.
  /// @throws std::invalid_argument If @p net / @p plan are null or @p cfg contains invalid overrides/options.
  /// @throws std::out_of_range If override indices exceed network or monitor bounds.
  SweepRunner(std::shared_ptr<const CompiledNetwork> net,
              std::shared_ptr<const MonitorPlan> plan, SweepConfig cfg,
              tvb::gpu::GpuContext *gpu_ctx = nullptr);

  /// @brief Return immutable compiled network.
  /// @return Shared pointer to the compiled @ref CompiledNetwork.
  std::shared_ptr<const CompiledNetwork> network() const { return net_; }
  /// @brief Return immutable compiled monitor plan.
  /// @return Shared pointer to the compiled @ref MonitorPlan.
  std::shared_ptr<const MonitorPlan> monitor_plan() const { return plan_; }
  /// @brief Return sweep configuration.
  /// @return Const reference to the validated @ref SweepConfig.
  const SweepConfig &config() const { return cfg_; }
  /// @brief Return canonical hash of the sweep configuration.
  /// @return 64-bit FNV-1a configuration hash.
  uint64_t config_hash() const { return config_hash_; }
  /// @brief Return full experiment hash covering network, plan, and sweep config.
  /// @return 64-bit FNV-1a experiment hash.
  uint64_t sweep_experiment_hash() const { return sweep_experiment_hash_; }
  /// @brief Return identifier of the resolved execution device (e.g., `"cpu-openmp"`, `"vulkan:0"`).
  /// @return Const reference to the resolved device string.
  const std::string &device_used() const { return result_.device_used; }
  /// @brief Return human-readable name of the resolved execution device.
  /// @return Const reference to the device display name.
  const std::string &device_name() const { return result_.device_name; }
  /// @brief Return `true` when CPU fallback ran despite an available hardware GPU.
  /// @return True when an unused hardware GPU was detected.
  bool should_warn_gpu_available() const { return resolved_device_.should_warn_gpu_available; }
  /// @brief Return name of the best available hardware GPU (if any).
  /// @return Const reference to the detected GPU name (empty if none).
  const std::string &available_gpu_name() const;
  /// @brief Return device kind of the best available hardware GPU.
  /// @return Best available @ref SweepDeviceKind.
  SweepDeviceKind available_gpu_kind() const;

  /// @brief Return `true` if all sweep groups have completed.
  /// @return True when all `n_sweep` trajectories have finished.
  bool is_done() const;

  /// @brief Return current @ref SweepResult snapshot.
  /// @return Copy of the current @ref SweepResult (partial or completed).
  /// @throws std::runtime_error On concurrent/re-entrant call (`BusyGuard`).
  SweepResult result() const;

  /// @brief Execute all remaining sweep groups and return the completed @ref SweepResult.
  /// @param check_interrupt_cb Optional callback invoked between groups/batches; may throw to cancel.
  /// @return Completed @ref SweepResult.
  /// @throws std::runtime_error On concurrent/re-entrant call (`BusyGuard`) or execution failure.
  SweepResult run(
      const std::function<void()> &check_interrupt_cb = nullptr);

  /// @brief Execute at most @p max_groups remaining SIMD sweep groups; return count completed.
  /// @param max_groups Maximum number of SIMD groups to execute (`< 0` runs all remaining).
  /// @param check_interrupt_cb Optional callback invoked between groups; may throw to cancel.
  /// @return Number of sweep groups newly completed in this call.
  /// @throws std::runtime_error On concurrent/re-entrant call (`BusyGuard`) or execution failure.
  int run_groups(int max_groups = 1,
                 const std::function<void()> &check_interrupt_cb = nullptr);

  /// @brief Reset group completion state and clear partial outputs.
  /// @throws std::runtime_error On concurrent/re-entrant call (`BusyGuard`).
  void reset();

  /// @brief Capture a serializable between-group @ref SweepCheckpoint.
  /// @return Serializable @ref SweepCheckpoint snapshot.
  /// @throws std::runtime_error On concurrent/re-entrant call (`BusyGuard`).
  SweepCheckpoint snapshot() const;

  /// @brief Validate and atomically restore sweep progress and outputs from @p ckpt.
  /// @param ckpt Checkpoint previously produced by @ref snapshot.
  /// @throws std::invalid_argument If checkpoint hashes, shapes, or metadata mismatch.
  /// @throws std::runtime_error On concurrent/re-entrant call (`BusyGuard`).
  void restore(const SweepCheckpoint &ckpt);

 private:
  struct BusyGuard {
    std::atomic<bool> &flag;
    explicit BusyGuard(std::atomic<bool> &f) : flag(f) {
      if (flag.exchange(true, std::memory_order_acq_rel)) {
        throw std::runtime_error(
            "SweepRunner is already executing (concurrent or re-entrant call rejected)");
      }
    }
    ~BusyGuard() { flag.store(false, std::memory_order_release); }
    BusyGuard(const BusyGuard &) = delete;
    BusyGuard &operator=(const BusyGuard &) = delete;
  };

  int run_groups_unlocked(int max_groups,
                          const std::function<void()> &check_interrupt_cb);

  int group_active_lanes(size_t g) const;

  uint64_t compute_config_hash() const;

  uint64_t compute_full_sweep_experiment_hash() const;

 public:
  /// @brief Estimate per-worker heap scratch footprint in bytes.
  /// @return Estimated scratch bytes required per worker thread.
  size_t estimate_worker_bytes() const;

 private:

  void validate_and_prepare();

  void zero_group_outputs(size_t g);

  template <int W>
  void execute_groups(const std::vector<size_t> &groups_to_run,
                      const std::function<void()> &check_interrupt_cb);

  std::shared_ptr<const CompiledNetwork> net_;
  std::shared_ptr<const MonitorPlan> plan_;
  SweepConfig cfg_;
  tvb::gpu::GpuContext *gpu_ctx_ = nullptr;
  tvb::IsaKind exec_isa_{};
  ResolvedSweepDevice resolved_device_;
  sweep_detail::SweepPrecomputed pre_;
  uint64_t config_hash_ = 0u;
  uint64_t sweep_experiment_hash_ = 0u;
  std::vector<uint8_t> completed_groups_;
  SweepResult result_;
  std::atomic<bool> done_{false};
  mutable std::atomic<bool> busy_{false};
};

/// @}

}  // namespace tvb::ir
