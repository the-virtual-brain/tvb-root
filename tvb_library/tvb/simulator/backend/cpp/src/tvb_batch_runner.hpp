#pragma once
// Pure C++17 persistent multi-threaded SIMD (W in {1, 4, 8, 16}) batched IR
// runner for TVB cpp v2 (closed-loop active inference & RL episodes).
// Zero Python / nanobind dependencies.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "../tvb_abi.hpp"
#include "../tvb_coupling.hpp"
#include "../tvb_dfuns.hpp"
#include "../tvb_rng.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_equations.hpp"
#include "tvb_isa_dispatch.hpp"
#include "tvb_monitor_engines.hpp"
#include "tvb_monitor_plan.hpp"

namespace tvb::ir {

struct BatchConfig {
  int batch_size = 1;
  int width = 0;      // 0 => auto-select from ISA & batch_size; else {1,4,8,16}
  int n_threads = 0;  // 0 => hardware_concurrency
  uint64_t seed = 42u;
  bool has_seed = false;
  bool shared_noise = false;
};

struct BatchMonitorOutput {
  std::vector<double> times;  // (n_emit,)
  std::vector<float> data;    // (n_batch, n_emit, n_voi, n_space, n_modes)
  int n_batch = 0;
  int n_emit = 0;
  int n_voi = 0;
  int n_space = 0;
  int n_modes = 1;
};

namespace batch_detail {

struct ThreadJoinGuard {
  explicit ThreadJoinGuard(std::vector<std::thread> &threads)
      : threads_(threads) {}
  ~ThreadJoinGuard() {
    for (auto &th : threads_) {
      if (th.joinable()) th.join();
    }
  }
  ThreadJoinGuard(const ThreadJoinGuard &) = delete;
  ThreadJoinGuard &operator=(const ThreadJoinGuard &) = delete;
  std::vector<std::thread> &threads_;
};

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline uint32_t mix_mt_seed(uint64_t base_seed, uint64_t row, uint64_t subnet,
                            uint64_t net_seed) {
  uint64_t h = splitmix64(base_seed ^ (row * 0xD2B74407B1CE6E93ULL));
  h = splitmix64(h ^ (subnet * 0xCA5A826395121157ULL) ^ net_seed);
  uint32_t s = static_cast<uint32_t>(h ^ (h >> 32));
  return (s == 0u) ? 1u : s;
}

inline bool eval_stim_amp(const CompiledStim &st, uint64_t idx, float &amp_out) {
  if (st.use_analytic_temporal) {
    const double t_eval = st.stim_t0 + static_cast<double>(idx) * st.stim_dt;
    amp_out = static_cast<float>(eval_equation(st.temporal_eq, t_eval));
    return amp_out != 0.0f;
  }
  if (idx < st.discrete_step_offset) return false;
  const uint64_t rel_idx = idx - st.discrete_step_offset;
  if (rel_idx >= st.discrete_temporal.size()) return false;
  amp_out = st.discrete_temporal[static_cast<size_t>(rel_idx)];
  return amp_out != 0.0f;
}

inline int resolve_batch_width(tvb::IsaKind isa, int batch_size, int requested) {
  if (requested != 0 && requested != 1 && requested != 4 && requested != 8 &&
      requested != 16) {
    throw std::invalid_argument(
        "IrBatchRunner: width must be 0 or one of {1, 4, 8, 16}");
  }
  if (requested != 0) return requested;
  int max_w = 1;
  if (isa == tvb::IsaKind::Avx2) {
    max_w = 8;
  } else if (isa == tvb::IsaKind::Sse42) {
    max_w = 4;
  }
  if (batch_size <= 1) return 1;
  if (batch_size <= 4) return std::min(max_w, 4);
  return max_w;
}

class IBatchRunnerImpl {
 public:
  virtual ~IBatchRunnerImpl() = default;
  virtual int width() const = 0;
  virtual uint64_t t_abs() const = 0;
  virtual uint64_t stim_step() const = 0;
  virtual bool has_terminal_error() const = 0;
  virtual void reset() = 0;
  virtual void set_initial_states(int si, const float *x0, size_t len) = 0;
  virtual void set_live_states(int si, const float *x, size_t len) = 0;
  virtual void set_coupling_drive(int si, const float *drive, size_t len) = 0;
  virtual void clear_coupling_drive(int si) = 0;
  virtual void set_projection_weights_batch(int pi, const float *b_nnz,
                                            size_t len) = 0;
  virtual void clear_projection_weights_batch(int pi) = 0;
  virtual void set_node_mask(int si, const float *mask, size_t len) = 0;
  virtual void clear_node_mask(int si) = 0;
  virtual void update_derived_data(int si, const float *data, size_t len) = 0;
  virtual int advance(int n_steps) = 0;
  virtual std::vector<BatchMonitorOutput> drain() = 0;
  virtual void copy_states(int si, float *dst, size_t len) const = 0;
  virtual void copy_svar_slice(int si, int sv_begin, int sv_end, float *dst,
                               size_t len) const = 0;
};

template <int W>
class BatchRunnerImpl final : public IBatchRunnerImpl {
 public:
  BatchRunnerImpl(std::shared_ptr<const CompiledNetwork> net,
                  std::shared_ptr<const MonitorPlan> plan,
                  BatchConfig cfg, tvb::IsaKind isa)
      : net_(std::move(net)),
        plan_(std::move(plan)),
        cfg_(cfg),
        exec_isa_(isa) {
    const int B = cfg_.batch_size;
    const int G = (B + W - 1) / W;
    n_groups_ = G;
    eff_threads_ = (cfg_.n_threads > 0)
                       ? cfg_.n_threads
                       : static_cast<int>(
                             std::max(1u, std::thread::hardware_concurrency()));
    if (eff_threads_ < 1) eff_threads_ = 1;

    const size_t n_sn = net_->subnets.size();
    const size_t n_proj = net_->projections.size();
    const size_t n_mon = plan_->monitors.size();

    for (size_t mi = 0; mi < n_mon; ++mi) {
      const CompiledMonitor &cm = plan_->monitors[mi];
      if (detail::is_afferent_monitor(cm.kind)) {
        if (cm.post_step) {
          has_post_step_afferent_mon_ = true;
        } else {
          has_pre_step_afferent_mon_ = true;
        }
      }
    }

    shared_derived_.resize(n_sn);
    shared_derived_w_.resize(n_sn);
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net_->subnets[s];
      if (!sn.derived_data.empty()) {
        shared_derived_[s] = sn.derived_data;
        rebuild_derived_w(s);
      }
    }

    has_custom_proj_weights_.assign(n_proj, false);
    custom_proj_weights_w_.resize(n_proj);

    groups_.resize(static_cast<size_t>(G));
    for (int g = 0; g < G; ++g) {
      init_group(g);
    }
  }

  int width() const override { return W; }
  uint64_t t_abs() const override { return t_abs_; }
  uint64_t stim_step() const override { return stim_step_; }
  bool has_terminal_error() const override { return terminal_error_; }

  void reset() override {
    terminal_error_ = false;
    has_stepped_ = false;
    t_abs_ = 0u;
    stim_step_ = 0u;
    for (int g = 0; g < n_groups_; ++g) {
      reset_group(g);
    }
  }

  void set_initial_states(int si, const float *x0, size_t len) override {
    if (terminal_error_ || has_stepped_ || t_abs_ != 0u) {
      throw std::logic_error(
          "IrBatchRunner::set_initial_states: requires t_abs == 0 and no "
          "terminal error (call reset() first)");
    }
    check_subnet_idx(si, "set_initial_states");
    const size_t s = static_cast<size_t>(si);
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t ep_elems = static_cast<size_t>(sn.n_svar) * node_modes;
    const size_t B = static_cast<size_t>(cfg_.batch_size);
    const bool broadcast = (len == ep_elems);
    if (!broadcast && len != B * ep_elems) {
      throw std::invalid_argument(
          "IrBatchRunner::set_initial_states: expected (n_svar, n_nodes, "
          "n_modes) or (batch_size, n_svar, n_nodes, n_modes)");
    }
    if (ep_elems > 0u && x0 == nullptr) {
      throw std::invalid_argument(
          "IrBatchRunner::set_initial_states: x0 must not be null");
    }

    for (int g = 0; g < n_groups_; ++g) {
      GroupState &gs = groups_[static_cast<size_t>(g)];
      GroupSubnet &sw = gs.subnets[s];
      const int active = gs.active_lanes;
      for (int l = 0; l < active; ++l) {
        const size_t b =
            static_cast<size_t>(g) * static_cast<size_t>(W) +
            static_cast<size_t>(l);
        const float *src = broadcast ? x0 : (x0 + b * ep_elems);
        for (size_t k = 0; k < ep_elems; ++k) {
          sw.x[k * static_cast<size_t>(W) + static_cast<size_t>(l)] = src[k];
        }
      }
      for (int l = active; l < W; ++l) {
        for (size_t k = 0; k < ep_elems; ++k) {
          sw.x[k * static_cast<size_t>(W) + static_cast<size_t>(l)] = 0.0f;
        }
      }
      apply_node_mask_to_state(gs, s, sw.x.data());
      prefill_ring_from_state(gs, s);
      std::fill(sw.c.begin(), sw.c.end(), 0.0f);
      if (!sw.pre_c.empty()) std::fill(sw.pre_c.begin(), sw.pre_c.end(), 0.0f);
      if (!sw.post_c.empty()) {
        std::fill(sw.post_c.begin(), sw.post_c.end(), 0.0f);
      }
      if (sw.noise_dirty) {
        init_group_subnet_noise(gs, s);
      }
      gs.subnet_steps[s] = 0u;
    }
    for (int g = 0; g < n_groups_; ++g) {
      reset_group_monitors(groups_[static_cast<size_t>(g)], 0u);
    }
  }

  void set_live_states(int si, const float *x, size_t len) override {
    if (terminal_error_) {
      throw std::logic_error(
          "IrBatchRunner::set_live_states: runner in terminal error state");
    }
    check_subnet_idx(si, "set_live_states");
    const size_t s = static_cast<size_t>(si);
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t ep_elems = static_cast<size_t>(sn.n_svar) *
                            static_cast<size_t>(sn.n_nodes) *
                            static_cast<size_t>(sn.n_modes);
    const size_t B = static_cast<size_t>(cfg_.batch_size);
    const bool broadcast = (len == ep_elems);
    if (!broadcast && len != B * ep_elems) {
      throw std::invalid_argument(
          "IrBatchRunner::set_live_states: length mismatch");
    }
    if (ep_elems > 0u && x == nullptr) {
      throw std::invalid_argument(
          "IrBatchRunner::set_live_states: x must not be null");
    }
    for (int g = 0; g < n_groups_; ++g) {
      GroupState &gs = groups_[static_cast<size_t>(g)];
      GroupSubnet &sw = gs.subnets[s];
      const int active = gs.active_lanes;
      for (int l = 0; l < active; ++l) {
        const size_t b =
            static_cast<size_t>(g) * static_cast<size_t>(W) +
            static_cast<size_t>(l);
        const float *src = broadcast ? x : (x + b * ep_elems);
        for (size_t k = 0; k < ep_elems; ++k) {
          sw.x[k * static_cast<size_t>(W) + static_cast<size_t>(l)] = src[k];
        }
      }
    }
  }

  void set_coupling_drive(int si, const float *drive, size_t len) override {
    if (terminal_error_) {
      throw std::logic_error(
          "IrBatchRunner::set_coupling_drive: runner in terminal error state");
    }
    check_subnet_idx(si, "set_coupling_drive");
    const size_t s = static_cast<size_t>(si);
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t ep_elems = static_cast<size_t>(sn.n_cvar) *
                            static_cast<size_t>(sn.n_nodes) *
                            static_cast<size_t>(sn.n_modes);
    const size_t B = static_cast<size_t>(cfg_.batch_size);
    const bool broadcast = (len == ep_elems);
    if (!broadcast && len != B * ep_elems) {
      throw std::invalid_argument(
          "IrBatchRunner::set_coupling_drive: expected (n_cvar, n_nodes, "
          "n_modes) or (batch_size, n_cvar, n_nodes, n_modes)");
    }
    if (len > 0u) {
      if (drive == nullptr) {
        throw std::invalid_argument(
            "IrBatchRunner::set_coupling_drive: drive must not be null");
      }
      for (size_t i = 0; i < len; ++i) {
        if (!std::isfinite(drive[i])) {
          throw std::invalid_argument(
              "IrBatchRunner::set_coupling_drive: entries must be finite");
        }
      }
    }
    for (int g = 0; g < n_groups_; ++g) {
      GroupState &gs = groups_[static_cast<size_t>(g)];
      GroupSubnet &sw = gs.subnets[s];
      if (ep_elems == 0u) {
        sw.has_ext_drive = false;
        sw.ext_drive.clear();
        continue;
      }
      sw.has_ext_drive = true;
      sw.ext_drive.assign(ep_elems * static_cast<size_t>(W), 0.0f);
      const int active = gs.active_lanes;
      for (int l = 0; l < active; ++l) {
        const size_t b =
            static_cast<size_t>(g) * static_cast<size_t>(W) +
            static_cast<size_t>(l);
        const float *src = broadcast ? drive : (drive + b * ep_elems);
        for (size_t k = 0; k < ep_elems; ++k) {
          sw.ext_drive[k * static_cast<size_t>(W) + static_cast<size_t>(l)] =
              src[k];
        }
      }
    }
  }

  void clear_coupling_drive(int si) override {
    if (terminal_error_) {
      throw std::logic_error(
          "IrBatchRunner::clear_coupling_drive: runner in terminal error state");
    }
    check_subnet_idx(si, "clear_coupling_drive");
    const size_t s = static_cast<size_t>(si);
    for (GroupState &gs : groups_) {
      gs.subnets[s].has_ext_drive = false;
      gs.subnets[s].ext_drive.clear();
    }
  }

  void set_projection_weights_batch(int pi, const float *b_nnz,
                                    size_t len) override {
    if (terminal_error_) {
      throw std::logic_error(
          "IrBatchRunner::set_projection_weights_batch: runner in terminal "
          "error state");
    }
    if (pi < 0 || static_cast<size_t>(pi) >= net_->projections.size()) {
      throw std::out_of_range(
          "IrBatchRunner::set_projection_weights_batch: proj index out of "
          "range");
    }
    const size_t p_idx = static_cast<size_t>(pi);
    const CompiledProjection &p = net_->projections[p_idx];
    const size_t nnz = p.weights.size();
    const size_t B = static_cast<size_t>(cfg_.batch_size);
    const size_t expected = detail::checked_mul(
        B, nnz, "IrBatchRunner::set_projection_weights_batch");
    if (len != expected) {
      throw std::invalid_argument(
          "IrBatchRunner::set_projection_weights_batch: expected B * nnz "
          "floats");
    }
    if (expected > 0u) {
      if (b_nnz == nullptr) {
        throw std::invalid_argument(
            "IrBatchRunner::set_projection_weights_batch: data must not be "
            "null");
      }
      for (size_t i = 0; i < expected; ++i) {
        if (!std::isfinite(b_nnz[i])) {
          throw std::invalid_argument(
              "IrBatchRunner::set_projection_weights_batch: weights must be "
              "finite");
        }
      }
    }

    has_custom_proj_weights_[p_idx] = true;
    auto &pw_buf = custom_proj_weights_w_[p_idx];
    pw_buf.resize(static_cast<size_t>(n_groups_));
    for (int g = 0; g < n_groups_; ++g) {
      const int active = groups_[static_cast<size_t>(g)].active_lanes;
      auto &gw = pw_buf[static_cast<size_t>(g)];
      gw.assign(nnz * static_cast<size_t>(W), 0.0f);
      for (int l = 0; l < active; ++l) {
        const size_t b =
            static_cast<size_t>(g) * static_cast<size_t>(W) +
            static_cast<size_t>(l);
        const float *src = b_nnz + b * nnz;
        for (size_t nz = 0; nz < nnz; ++nz) {
          gw[nz * static_cast<size_t>(W) + static_cast<size_t>(l)] = src[nz];
        }
      }
    }
  }

  void clear_projection_weights_batch(int pi) override {
    if (terminal_error_) {
      throw std::logic_error(
          "IrBatchRunner::clear_projection_weights_batch: runner in terminal "
          "error state");
    }
    if (pi < 0 || static_cast<size_t>(pi) >= net_->projections.size()) {
      throw std::out_of_range(
          "IrBatchRunner::clear_projection_weights_batch: proj index out of "
          "range");
    }
    const size_t p_idx = static_cast<size_t>(pi);
    has_custom_proj_weights_[p_idx] = false;
    custom_proj_weights_w_[p_idx].clear();
  }

  void set_node_mask(int si, const float *mask, size_t len) override {
    if (terminal_error_) {
      throw std::logic_error(
          "IrBatchRunner::set_node_mask: runner in terminal error state");
    }
    check_subnet_idx(si, "set_node_mask");
    const size_t s = static_cast<size_t>(si);
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t N = static_cast<size_t>(sn.n_nodes);
    const size_t B = static_cast<size_t>(cfg_.batch_size);
    const bool broadcast = (len == N);
    if (!broadcast && len != B * N) {
      throw std::invalid_argument(
          "IrBatchRunner::set_node_mask: expected (n_nodes,) or (batch_size, n_nodes)");
    }
    if (len > 0u) {
      if (mask == nullptr) {
        throw std::invalid_argument(
            "IrBatchRunner::set_node_mask: mask must not be null");
      }
      for (size_t i = 0; i < len; ++i) {
        if (!std::isfinite(mask[i])) {
          throw std::invalid_argument(
              "IrBatchRunner::set_node_mask: entries must be finite");
        }
      }
    }
    for (int g = 0; g < n_groups_; ++g) {
      GroupState &gs = groups_[static_cast<size_t>(g)];
      GroupSubnet &sw = gs.subnets[s];
      sw.node_mask_w.assign(N * static_cast<size_t>(W), 0.0f);
      const int active = gs.active_lanes;
      for (int l = 0; l < active; ++l) {
        const size_t b =
            static_cast<size_t>(g) * static_cast<size_t>(W) +
            static_cast<size_t>(l);
        const float *src = broadcast ? mask : (mask + b * N);
        for (size_t n = 0; n < N; ++n) {
          sw.node_mask_w[n * static_cast<size_t>(W) + static_cast<size_t>(l)] =
              src[n];
        }
      }
      sw.has_node_mask = true;
      apply_node_mask_to_state(gs, s, sw.x.data());

      const size_t n_hc = sn.hist_cvars.size();
      if (n_hc > 0u) {
        if (t_abs_ == 0u && !has_stepped_) {
          if (sn.hist_space == SpaceKind::Node) {
            const size_t node_modes =
                N * static_cast<size_t>(sn.n_modes);
            const size_t H_cap = static_cast<size_t>(sn.H_cap);
            for (size_t c = 0; c < n_hc; ++c) {
              float *ring_c = sw.ring.data() +
                              c * node_modes * H_cap * static_cast<size_t>(W);
              for (int n = 0; n < sn.n_nodes; ++n) {
                const float *mw = sw.node_mask_w.data() +
                                  static_cast<size_t>(n) * static_cast<size_t>(W);
                for (int m = 0; m < sn.n_modes; ++m) {
                  const size_t nm =
                      static_cast<size_t>(n) * static_cast<size_t>(sn.n_modes) +
                      static_cast<size_t>(m);
                  for (size_t sl = 0; sl < H_cap; ++sl) {
                    float *drow =
                        ring_c + (nm * H_cap + sl) * static_cast<size_t>(W);
                    for (int l = 0; l < W; ++l) drow[l] *= mw[l];
                  }
                }
              }
            }
          } else {
            prefill_ring_from_state(gs, s);
          }
        } else if (gs.subnet_steps[s] > 0u) {
          const uint32_t slot = static_cast<uint32_t>(
              (gs.subnet_steps[s] - 1u) & static_cast<uint64_t>(sn.H_cap - 1u));
          if (sn.hist_space == SpaceKind::Node) {
            const size_t node_modes =
                N * static_cast<size_t>(sn.n_modes);
            const size_t H_cap = static_cast<size_t>(sn.H_cap);
            for (size_t c = 0; c < n_hc; ++c) {
              float *ring_c = sw.ring.data() +
                              c * node_modes * H_cap * static_cast<size_t>(W);
              for (int n = 0; n < sn.n_nodes; ++n) {
                const float *mw = sw.node_mask_w.data() +
                                  static_cast<size_t>(n) * static_cast<size_t>(W);
                for (int m = 0; m < sn.n_modes; ++m) {
                  const size_t nm =
                      static_cast<size_t>(n) * static_cast<size_t>(sn.n_modes) +
                      static_cast<size_t>(m);
                  float *drow = ring_c +
                                (nm * H_cap + static_cast<size_t>(slot)) *
                                    static_cast<size_t>(W);
                  for (int l = 0; l < W; ++l) drow[l] *= mw[l];
                }
              }
            }
          } else {
            push_state_to_ring(gs, s, slot);
          }
        }
      }
    }
  }

  void clear_node_mask(int si) override {
    if (terminal_error_) {
      throw std::logic_error(
          "IrBatchRunner::clear_node_mask: runner in terminal error state");
    }
    check_subnet_idx(si, "clear_node_mask");
    const size_t s = static_cast<size_t>(si);
    for (int g = 0; g < n_groups_; ++g) {
      GroupSubnet &sw = groups_[static_cast<size_t>(g)].subnets[s];
      sw.has_node_mask = false;
      sw.node_mask_w.clear();
    }
  }

  void update_derived_data(int si, const float *data, size_t len) override {
    if (terminal_error_) {
      throw std::logic_error(
          "IrBatchRunner::update_derived_data: runner in terminal error state");
    }
    check_subnet_idx(si, "update_derived_data");
    const size_t s = static_cast<size_t>(si);
    const CompiledSubnet &sn = net_->subnets[s];
    if (sn.derived_size <= 0 || len != static_cast<size_t>(sn.derived_size)) {
      throw std::invalid_argument(
          "IrBatchRunner::update_derived_data: length must match derived_size");
    }
    if (data == nullptr) {
      throw std::invalid_argument(
          "IrBatchRunner::update_derived_data: data must not be null");
    }
    for (size_t i = 0; i < len; ++i) {
      if (!std::isfinite(data[i])) {
        throw std::invalid_argument(
            "IrBatchRunner::update_derived_data: entries must be finite");
      }
    }
    shared_derived_[s].assign(data, data + len);
    rebuild_derived_w(s);
  }

  int advance(int n_steps) override {
    if (terminal_error_) {
      throw std::logic_error(
          "IrBatchRunner::advance: runner in terminal error state; call "
          "reset()");
    }
    if (n_steps < 0) {
      throw std::invalid_argument(
          "IrBatchRunner::advance: n_steps must be >= 0");
    }
    if (n_steps == 0) return 0;

    const int n_workers = std::min(n_groups_, eff_threads_);
    if (n_workers <= 1) {
      try {
        for (int g = 0; g < n_groups_; ++g) {
          run_group(g, n_steps);
        }
      } catch (...) {
        terminal_error_ = true;
        throw;
      }
    } else {
      std::atomic<int> next_group{0};
      std::vector<std::exception_ptr> worker_errs(
          static_cast<size_t>(n_workers));
      std::vector<std::thread> threads;
      threads.reserve(static_cast<size_t>(n_workers));
      batch_detail::ThreadJoinGuard join_guard(threads);
      for (int t = 0; t < n_workers; ++t) {
        threads.emplace_back([&, t]() {
          try {
            for (;;) {
              const int g = next_group.fetch_add(1, std::memory_order_relaxed);
              if (g >= n_groups_) break;
              run_group(g, n_steps);
            }
          } catch (...) {
            worker_errs[static_cast<size_t>(t)] = std::current_exception();
          }
        });
      }
      for (auto &th : threads) {
        th.join();
      }
      for (const std::exception_ptr &ep : worker_errs) {
        if (ep) {
          terminal_error_ = true;
          std::rethrow_exception(ep);
        }
      }
    }

    t_abs_ += static_cast<uint64_t>(n_steps);
    stim_step_ += static_cast<uint64_t>(n_steps);
    has_stepped_ = true;
    return n_steps;
  }

  std::vector<BatchMonitorOutput> drain() override {
    if (terminal_error_) {
      throw std::logic_error(
          "IrBatchRunner::drain: runner in terminal error state; call reset()");
    }
    const size_t n_mon = plan_->monitors.size();
    const size_t B = static_cast<size_t>(cfg_.batch_size);
    std::vector<BatchMonitorOutput> out(n_mon);
    for (size_t mi = 0; mi < n_mon; ++mi) {
      const CompiledMonitor &cm = plan_->monitors[mi];
      const DrainOutput &ref = groups_[0].mon_outputs[0][mi];
      BatchMonitorOutput &bm = out[mi];
      bm.n_batch = cfg_.batch_size;
      bm.n_emit = ref.n_emit;
      bm.n_voi = cm.n_voi;
      bm.n_space = cm.n_space;
      bm.n_modes = cm.n_out_modes;
      bm.times = ref.times;
      const size_t row_elems =
          static_cast<size_t>(ref.n_emit) * static_cast<size_t>(cm.n_voi) *
          static_cast<size_t>(cm.n_space) * static_cast<size_t>(cm.n_out_modes);
      bm.data.assign(B * row_elems, 0.0f);
      for (int g = 0; g < n_groups_; ++g) {
        GroupState &gs = groups_[static_cast<size_t>(g)];
        for (int l = 0; l < gs.active_lanes; ++l) {
          const size_t b =
              static_cast<size_t>(g) * static_cast<size_t>(W) +
              static_cast<size_t>(l);
          DrainOutput &ep_out = gs.mon_outputs[static_cast<size_t>(l)][mi];
          if (!ep_out.data.empty()) {
            const size_t copy_n = std::min(row_elems, ep_out.data.size());
            std::memcpy(bm.data.data() + b * row_elems, ep_out.data.data(),
                        copy_n * sizeof(float));
          }
          ep_out = init_drain_output(cm);
        }
      }
    }
    return out;
  }

  void copy_states(int si, float *dst, size_t len) const override {
    copy_svar_slice(si, 0, net_->subnets[static_cast<size_t>(si)].n_svar, dst,
                    len);
  }

  void copy_svar_slice(int si, int sv_begin, int sv_end, float *dst,
                       size_t len) const override {
    if (terminal_error_) {
      throw std::logic_error(
          "IrBatchRunner::copy_svar_slice: runner in terminal error state");
    }
    check_subnet_idx(si, "copy_svar_slice");
    const size_t s = static_cast<size_t>(si);
    const CompiledSubnet &sn = net_->subnets[s];
    if (sv_begin < 0 || sv_begin > sv_end || sv_end > sn.n_svar) {
      throw std::out_of_range(
          "IrBatchRunner::copy_svar_slice: svar range out of range");
    }
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t slice_elems =
        static_cast<size_t>(sv_end - sv_begin) * node_modes;
    const size_t B = static_cast<size_t>(cfg_.batch_size);
    const size_t expected = B * slice_elems;
    if (len != expected) {
      throw std::invalid_argument(
          "IrBatchRunner::copy_svar_slice: destination length mismatch");
    }
    if (expected == 0u) return;
    if (dst == nullptr) {
      throw std::invalid_argument(
          "IrBatchRunner::copy_svar_slice: dst must not be null");
    }

    const size_t base_off = static_cast<size_t>(sv_begin) * node_modes;
    for (int g = 0; g < n_groups_; ++g) {
      const GroupState &gs = groups_[static_cast<size_t>(g)];
      const GroupSubnet &sw = gs.subnets[s];
      for (int l = 0; l < gs.active_lanes; ++l) {
        const size_t b =
            static_cast<size_t>(g) * static_cast<size_t>(W) +
            static_cast<size_t>(l);
        float *ep_dst = dst + b * slice_elems;
        for (size_t k = 0; k < slice_elems; ++k) {
          ep_dst[k] = sw.x[(base_off + k) * static_cast<size_t>(W) +
                           static_cast<size_t>(l)];
        }
      }
    }
  }

 private:
  struct GroupSubnet {
    std::vector<float> x, dx, xi, dxi, rk_k2, rk_k3, rk_k4, stim_dx, nz_buf;
    std::vector<float> c, ext_drive, pre_c, post_c, node_mask_w;
    std::vector<float> ring, p;
    bool has_ext_drive = false;
    bool has_node_mask = false;
    bool noise_active = false;
    bool noise_dirty = false;
    std::array<tvb::NumPyMT19937, W> mt_lanes;
    std::array<uint64_t, W> lane_seed{};
    std::vector<double> ou_eta;
    double E = 0.0, sqrt_1_E2 = 0.0, dt_sqrt_lambda = 0.0, sqrt_dt = 0.0;
  };

  struct GroupState {
    int group_idx = 0;
    int active_lanes = 0;
    uint64_t t_abs = 0u;
    uint64_t stim_step = 0u;
    std::vector<uint64_t> subnet_steps;
    std::vector<GroupSubnet> subnets;
    std::vector<std::vector<float>> cfp_projs;
    std::vector<std::array<float, W>> proj_scale;
    std::array<std::vector<MonitorEngine>, W> mon_engines;
    std::array<std::vector<DrainOutput>, W> mon_outputs;

    // Reusable per-group scratch buffers.
    std::vector<uint8_t> has_sd;
    std::vector<double> roi_acc_buf;
    std::vector<float> roi_tmp_buf;
    std::vector<float> lc_src_buf;
    std::vector<float> lc_val_buf;
    std::vector<float> src_xi_roi_buf;
    std::vector<float> tgt_x_roi_buf;
    std::vector<float> roi_c_buf;
    std::vector<float> csr_vec_buf;
    std::vector<float> ps_c0_buf;
    std::vector<float> ps_theta_col_buf;
    std::vector<float> diag_ps_buf;
    std::vector<float> gthr_buf;
    std::vector<float> xi_tgt_buf;
    std::vector<float> cx_buf;
    std::vector<float> v_buf;
    std::vector<float> node_obs_buf;
    std::vector<float> mon_sample_buf;
  };

  void check_subnet_idx(int si, const char *ctx) const {
    if (si < 0 || static_cast<size_t>(si) >= net_->subnets.size()) {
      throw std::out_of_range(std::string("IrBatchRunner::") + ctx +
                              ": subnet index out of range");
    }
  }

  void rebuild_derived_w(size_t s) {
    const CompiledSubnet &sn = net_->subnets[s];
    if (sn.model_id == 13 || shared_derived_[s].empty()) {
      shared_derived_w_[s].clear();
      return;
    }
    const size_t dsz = shared_derived_[s].size();
    shared_derived_w_[s].resize(dsz * static_cast<size_t>(W));
    for (size_t k = 0; k < dsz; ++k) {
      const float v = shared_derived_[s][k];
      float *dst = shared_derived_w_[s].data() + k * static_cast<size_t>(W);
      for (int l = 0; l < W; ++l) dst[l] = v;
    }
  }

  void init_group(int g) {
    GroupState &gs = groups_[static_cast<size_t>(g)];
    gs.group_idx = g;
    gs.active_lanes = std::min(W, cfg_.batch_size - g * W);
    const size_t n_sn = net_->subnets.size();
    const size_t n_proj = net_->projections.size();
    const size_t n_mon = plan_->monitors.size();

    gs.subnets.resize(n_sn);
    gs.subnet_steps.assign(n_sn, 0u);
    gs.has_sd.assign(n_sn, 0u);

    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net_->subnets[s];
      GroupSubnet &sw = gs.subnets[s];
      const size_t node_modes =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t hist_node_modes =
          static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t state_w =
          static_cast<size_t>(sn.n_svar) * node_modes * static_cast<size_t>(W);
      const size_t c_w =
          static_cast<size_t>(sn.n_cvar) * node_modes * static_cast<size_t>(W);
      const size_t ring_w = sn.hist_cvars.size() * hist_node_modes *
                            static_cast<size_t>(sn.H_cap) *
                            static_cast<size_t>(W);
      const size_t p_w = static_cast<size_t>(sn.n_nodes) *
                         static_cast<size_t>(sn.n_parm) *
                         static_cast<size_t>(W);

      sw.x.assign(state_w, 0.0f);
      sw.dx.assign(state_w, 0.0f);
      sw.xi.assign(state_w, 0.0f);
      sw.dxi.assign(state_w, 0.0f);
      if (sn.integrator == IntegratorKind::RK4) {
        sw.rk_k2.assign(state_w, 0.0f);
        sw.rk_k3.assign(state_w, 0.0f);
        sw.rk_k4.assign(state_w, 0.0f);
      }
      sw.stim_dx.assign(state_w, 0.0f);
      sw.c.assign(c_w, 0.0f);
      if (has_pre_step_afferent_mon_) sw.pre_c.assign(c_w, 0.0f);
      if (has_post_step_afferent_mon_) sw.post_c.assign(c_w, 0.0f);
      sw.ring.assign(ring_w, 0.0f);
      sw.p.assign(p_w, 0.0f);
      for (size_t k = 0; k < sn.params.size(); ++k) {
        const float pv = sn.params[k];
        float *dst = sw.p.data() + k * static_cast<size_t>(W);
        for (int l = 0; l < W; ++l) dst[l] = pv;
      }
      init_group_subnet_noise(gs, s);
    }

    gs.cfp_projs.resize(n_proj);
    gs.proj_scale.resize(n_proj);
    for (size_t pi = 0; pi < n_proj; ++pi) {
      const CompiledProjection &p = net_->projections[pi];
      gs.cfp_projs[pi].assign(p.coupling_params.size() * static_cast<size_t>(W),
                              0.0f);
      for (size_t k = 0; k < p.coupling_params.size(); ++k) {
        const float cv = p.coupling_params[k];
        for (int l = 0; l < W; ++l) {
          gs.cfp_projs[pi][k * static_cast<size_t>(W) +
                           static_cast<size_t>(l)] = cv;
        }
      }
      gs.proj_scale[pi].fill(p.scale);
    }

    for (int l = 0; l < gs.active_lanes; ++l) {
      gs.mon_engines[static_cast<size_t>(l)].reserve(n_mon);
      gs.mon_outputs[static_cast<size_t>(l)].reserve(n_mon);
      for (size_t mi = 0; mi < n_mon; ++mi) {
        const CompiledMonitor &cm = plan_->monitors[mi];
        gs.mon_engines[static_cast<size_t>(l)].push_back(
            make_monitor_engine(cm));
        gs.mon_outputs[static_cast<size_t>(l)].push_back(init_drain_output(cm));
      }
    }
    reset_group_monitors(gs, 0u);
  }

  void init_group_subnet_noise(GroupState &gs, size_t s) {
    const CompiledSubnet &sn = net_->subnets[s];
    GroupSubnet &sw = gs.subnets[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t state_w =
        static_cast<size_t>(sn.n_svar) * node_modes * static_cast<size_t>(W);

    sw.noise_active = detail::is_stochastic_integrator(sn.integrator) &&
                      sn.noise.kind != NoiseKind::None &&
                      sn.noise.rng_kind != RngKind::None;
    sw.noise_dirty = false;
    sw.ou_eta.clear();
    if (!sw.noise_active) {
      sw.nz_buf.clear();
      return;
    }
    sw.nz_buf.assign(state_w, 0.0f);

    const uint64_t base_seed = cfg_.has_seed ? cfg_.seed : sn.noise.seed;
    for (int l = 0; l < W; ++l) {
      const int eff_b =
          cfg_.shared_noise
              ? 0
              : (l < gs.active_lanes ? (gs.group_idx * W + l) : 0);
      sw.lane_seed[static_cast<size_t>(l)] =
          (cfg_.batch_size == 1 || cfg_.shared_noise) && !cfg_.has_seed
              ? sn.noise.seed
              : static_cast<uint64_t>(batch_detail::mix_mt_seed(
                    base_seed, static_cast<uint64_t>(eff_b),
                    static_cast<uint64_t>(s), sn.noise.seed));
      if (sn.noise.rng_kind == RngKind::NumPyMT19937) {
        if (sn.noise.has_mt_state && !cfg_.has_seed &&
            (cfg_.shared_noise || cfg_.batch_size == 1)) {
          sw.mt_lanes[static_cast<size_t>(l)].set_state(sn.noise.mt_state);
        } else {
          sw.mt_lanes[static_cast<size_t>(l)].seed(
              static_cast<uint32_t>(sw.lane_seed[static_cast<size_t>(l)]));
        }
      }
    }

    if (sn.noise.ntau > 0.0) {
      sw.E = std::exp(-sn.dt / sn.noise.ntau);
      sw.sqrt_1_E2 = std::sqrt(std::max(0.0, 1.0 - sw.E * sw.E));
      sw.dt_sqrt_lambda = sn.dt * std::sqrt(1.0 / sn.noise.ntau);
      const size_t int_elems = static_cast<size_t>(sn.n_int_svar) * node_modes;
      sw.ou_eta.assign(int_elems * static_cast<size_t>(W), 0.0);
      if (!cfg_.has_seed && (cfg_.shared_noise || cfg_.batch_size == 1) &&
          !sn.noise.init_eta.empty()) {
        for (size_t k = 0; k < int_elems; ++k) {
          const double e = sn.noise.init_eta[k];
          for (int l = 0; l < W; ++l) {
            sw.ou_eta[k * static_cast<size_t>(W) + static_cast<size_t>(l)] = e;
          }
        }
      } else if (int_elems > 0u) {
        if (sn.noise.rng_kind == RngKind::NumPyMT19937) {
          for (int l = 0; l < W; ++l) {
            auto &mt = sw.mt_lanes[static_cast<size_t>(l)];
            for (size_t k = 0; k < int_elems; ++k) {
              sw.ou_eta[k * static_cast<size_t>(W) + static_cast<size_t>(l)] =
                  mt.next_gauss();
            }
          }
        } else if (sn.noise.rng_kind == RngKind::Philox4x32) {
          for (int l = 0; l < W; ++l) {
            const uint64_t sidx =
                cfg_.shared_noise
                    ? 0u
                    : static_cast<uint64_t>(gs.group_idx * W + l);
            size_t k = 0u;
            while (k < int_elems) {
              const auto z = tvb::philox4x32_subnet_normals(
                  sw.lane_seed[static_cast<size_t>(l)], sidx,
                  static_cast<uint32_t>(s), ~uint64_t{0},
                  static_cast<uint32_t>(k >> 2));
              for (int q = 0; q < 4 && k < int_elems; ++q, ++k) {
                sw.ou_eta[k * static_cast<size_t>(W) +
                          static_cast<size_t>(l)] =
                    static_cast<double>(z[static_cast<size_t>(q)]);
              }
            }
          }
        }
      }
    } else {
      sw.sqrt_dt = std::sqrt(sn.dt);
    }
  }

  void reset_group(int g) {
    GroupState &gs = groups_[static_cast<size_t>(g)];
    gs.t_abs = 0u;
    gs.stim_step = 0u;
    for (size_t s = 0; s < net_->subnets.size(); ++s) {
      GroupSubnet &sw = gs.subnets[s];
      std::fill(sw.x.begin(), sw.x.end(), 0.0f);
      std::fill(sw.dx.begin(), sw.dx.end(), 0.0f);
      std::fill(sw.xi.begin(), sw.xi.end(), 0.0f);
      std::fill(sw.dxi.begin(), sw.dxi.end(), 0.0f);
      std::fill(sw.rk_k2.begin(), sw.rk_k2.end(), 0.0f);
      std::fill(sw.rk_k3.begin(), sw.rk_k3.end(), 0.0f);
      std::fill(sw.rk_k4.begin(), sw.rk_k4.end(), 0.0f);
      std::fill(sw.stim_dx.begin(), sw.stim_dx.end(), 0.0f);
      std::fill(sw.c.begin(), sw.c.end(), 0.0f);
      sw.has_ext_drive = false;
      sw.ext_drive.clear();
      sw.has_node_mask = false;
      sw.node_mask_w.clear();
      if (!sw.pre_c.empty()) std::fill(sw.pre_c.begin(), sw.pre_c.end(), 0.0f);
      if (!sw.post_c.empty()) {
        std::fill(sw.post_c.begin(), sw.post_c.end(), 0.0f);
      }
      std::fill(sw.ring.begin(), sw.ring.end(), 0.0f);
      gs.subnet_steps[s] = 0u;
      init_group_subnet_noise(gs, s);
    }
    reset_group_monitors(gs, 0u);
  }

  void reset_group_monitors(GroupState &gs, uint64_t abs_step) {
    const size_t n_mon = plan_->monitors.size();
    for (int l = 0; l < gs.active_lanes; ++l) {
      const int b = gs.group_idx * W + l;
      for (size_t mi = 0; mi < n_mon; ++mi) {
        const CompiledMonitor &cm = plan_->monitors[mi];
        MonitorEngine &eng = gs.mon_engines[static_cast<size_t>(l)][mi];
        const uint64_t init_step = abs_step / static_cast<uint64_t>(cm.cadence_K);
        reset_monitor_engine(eng, cm, init_step);
        if (auto *pm = std::get_if<ProjectionMon>(&eng)) {
          if (pm->has_obsnoise) {
            if (cfg_.has_seed || (!cfg_.shared_noise && cfg_.batch_size > 1)) {
              const uint64_t base =
                  cfg_.has_seed ? cfg_.seed : cm.obsnoise.seed;
              const uint64_t eff_b =
                  cfg_.shared_noise ? 0u : static_cast<uint64_t>(b);
              pm->philox_key = static_cast<uint64_t>(
                  batch_detail::mix_mt_seed(base, eff_b,
                                            0x9000u + static_cast<uint64_t>(mi),
                                            cm.obsnoise.seed));
              if (cm.obsnoise.rng_kind == RngKind::NumPyMT19937) {
                pm->mt_rng.seed(static_cast<uint32_t>(pm->philox_key));
              }
            }
          }
        }
        gs.mon_outputs[static_cast<size_t>(l)][mi] = init_drain_output(cm);
      }
    }
  }

  void prefill_ring_from_state(GroupState &gs, size_t s) {
    const CompiledSubnet &sn = net_->subnets[s];
    GroupSubnet &sw = gs.subnets[s];
    const size_t n_hc = sn.hist_cvars.size();
    if (n_hc == 0u) return;

    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t hist_node_modes =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t H_cap = static_cast<size_t>(sn.H_cap);

    if (sn.hist_space == SpaceKind::Node) {
      for (size_t c = 0; c < n_hc; ++c) {
        const float *src_c =
            sw.x.data() +
            static_cast<size_t>(sn.hist_cvars[c]) * node_modes *
                static_cast<size_t>(W);
        float *dst_c =
            sw.ring.data() + c * hist_node_modes * H_cap * static_cast<size_t>(W);
        for (size_t nm = 0; nm < node_modes; ++nm) {
          const float *srow = src_c + nm * static_cast<size_t>(W);
          for (size_t slot = 0; slot < H_cap; ++slot) {
            float *drow =
                dst_c + (nm * H_cap + slot) * static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) drow[l] = srow[l];
          }
        }
      }
    } else {
      gs.roi_tmp_buf.resize(hist_node_modes * static_cast<size_t>(W));
      for (size_t c = 0; c < n_hc; ++c) {
        pool_svar_to_roi_w(gs, s, sw.x.data(), sn.hist_cvars[c],
                           gs.roi_tmp_buf.data());
        float *dst_c =
            sw.ring.data() + c * hist_node_modes * H_cap * static_cast<size_t>(W);
        for (size_t rm = 0; rm < hist_node_modes; ++rm) {
          const float *srow = gs.roi_tmp_buf.data() + rm * static_cast<size_t>(W);
          for (size_t slot = 0; slot < H_cap; ++slot) {
            float *drow =
                dst_c + (rm * H_cap + slot) * static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) drow[l] = srow[l];
          }
        }
      }
    }
  }

  void push_state_to_ring(GroupState &gs, size_t s, uint32_t slot) {
    const CompiledSubnet &sn = net_->subnets[s];
    GroupSubnet &sw = gs.subnets[s];
    const size_t n_hc = sn.hist_cvars.size();
    if (n_hc == 0u) return;

    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t hist_node_modes =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t H_cap = static_cast<size_t>(sn.H_cap);

    if (sn.hist_space == SpaceKind::Node) {
      for (size_t c = 0; c < n_hc; ++c) {
        const float *src_c =
            sw.x.data() +
            static_cast<size_t>(sn.hist_cvars[c]) * node_modes *
                static_cast<size_t>(W);
        float *dst_c =
            sw.ring.data() + c * hist_node_modes * H_cap * static_cast<size_t>(W);
        for (size_t nm = 0; nm < node_modes; ++nm) {
          const float *srow = src_c + nm * static_cast<size_t>(W);
          float *drow =
              dst_c + (nm * H_cap + static_cast<size_t>(slot)) *
                          static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) drow[l] = srow[l];
        }
      }
    } else {
      gs.roi_tmp_buf.resize(hist_node_modes * static_cast<size_t>(W));
      for (size_t c = 0; c < n_hc; ++c) {
        pool_svar_to_roi_w(gs, s, sw.x.data(), sn.hist_cvars[c],
                           gs.roi_tmp_buf.data());
        float *dst_c =
            sw.ring.data() + c * hist_node_modes * H_cap * static_cast<size_t>(W);
        for (size_t rm = 0; rm < hist_node_modes; ++rm) {
          const float *srow = gs.roi_tmp_buf.data() + rm * static_cast<size_t>(W);
          float *drow =
              dst_c + (rm * H_cap + static_cast<size_t>(slot)) *
                          static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) drow[l] = srow[l];
        }
      }
    }
  }

  void pool_plane_to_roi_w(GroupState &gs, const CompiledSubnet &sn,
                           const float *plane, float *roi_out) const {
    const int n_rois = sn.n_rois;
    const int n_nodes = sn.n_nodes;
    const int n_modes = sn.n_modes;
    const size_t roi_mw =
        static_cast<size_t>(n_rois) * static_cast<size_t>(n_modes) *
        static_cast<size_t>(W);
    gs.roi_acc_buf.assign(roi_mw, 0.0);
    for (int v = 0; v < n_nodes; ++v) {
      const int r = sn.region_mapping[static_cast<size_t>(v)];
      const float *src_v =
          plane +
          static_cast<size_t>(v) * static_cast<size_t>(n_modes) *
              static_cast<size_t>(W);
      double *dst_r =
          gs.roi_acc_buf.data() +
          static_cast<size_t>(r) * static_cast<size_t>(n_modes) *
              static_cast<size_t>(W);
      for (int m = 0; m < n_modes; ++m) {
        for (int l = 0; l < W; ++l) {
          dst_r[static_cast<size_t>(m) * static_cast<size_t>(W) +
                static_cast<size_t>(l)] +=
              static_cast<double>(
                  src_v[static_cast<size_t>(m) * static_cast<size_t>(W) +
                        static_cast<size_t>(l)]);
        }
      }
    }
    for (int r = 0; r < n_rois; ++r) {
      const double inv =
          static_cast<double>(sn.inv_roi_counts[static_cast<size_t>(r)]);
      const double *src_r =
          gs.roi_acc_buf.data() +
          static_cast<size_t>(r) * static_cast<size_t>(n_modes) *
              static_cast<size_t>(W);
      float *dst_r =
          roi_out +
          static_cast<size_t>(r) * static_cast<size_t>(n_modes) *
              static_cast<size_t>(W);
      for (int m = 0; m < n_modes; ++m) {
        for (int l = 0; l < W; ++l) {
          const size_t idx =
              static_cast<size_t>(m) * static_cast<size_t>(W) +
              static_cast<size_t>(l);
          dst_r[idx] = static_cast<float>(src_r[idx] * inv);
        }
      }
    }
  }

  void pool_svar_to_roi_w(GroupState &gs, size_t s, const float *x_ptr, int sv,
                          float *roi_out) const {
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t node_modes_w =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes) *
        static_cast<size_t>(W);
    pool_plane_to_roi_w(gs, sn, x_ptr + static_cast<size_t>(sv) * node_modes_w,
                        roi_out);
  }

  void eval_local_coupling_w(GroupState &gs, size_t s, const float *x_ptr) {
    const CompiledSubnet &sn = net_->subnets[s];
    GroupSubnet &sw = gs.subnets[s];
    const int n_nodes = sn.n_nodes;
    const int n_modes = sn.n_modes;
    const size_t n_lc = sn.lc_sources.size();
    const size_t nmw = static_cast<size_t>(n_nodes) *
                       static_cast<size_t>(n_modes) * static_cast<size_t>(W);
    gs.lc_src_buf.resize(nmw);
    gs.lc_val_buf.assign(n_lc * nmw, 0.0f);

    for (size_t ch = 0; ch < n_lc; ++ch) {
      const LocalSourceTerm &term = sn.lc_sources[ch];
      if (term.kind == LocalSourceKind::StateVar) {
        const float *src_a = x_ptr + static_cast<size_t>(term.svar_a) * nmw;
        std::copy(src_a, src_a + nmw, gs.lc_src_buf.begin());
      } else if (term.kind == LocalSourceKind::StateDiff) {
        const float *src_a = x_ptr + static_cast<size_t>(term.svar_a) * nmw;
        const float *src_b = x_ptr + static_cast<size_t>(term.svar_b) * nmw;
#pragma omp simd
        for (size_t k = 0; k < nmw; ++k) {
          gs.lc_src_buf[k] = src_a[k] - src_b[k];
        }
      } else if (term.kind == LocalSourceKind::LarterBreakspearQV) {
        const float *src_v = x_ptr + static_cast<size_t>(term.svar_a) * nmw;
        for (int v = 0; v < n_nodes; ++v) {
          const float *pk =
              sw.p.data() + static_cast<size_t>(v) *
                                static_cast<size_t>(sn.n_parm) *
                                static_cast<size_t>(W);
          for (int m = 0; m < n_modes; ++m) {
            const size_t off = (static_cast<size_t>(v) *
                                    static_cast<size_t>(n_modes) +
                                static_cast<size_t>(m)) *
                               static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) {
              const double VT = static_cast<double>(pk[25 * W + l]);
              const double d_V = static_cast<double>(pk[26 * W + l]);
              const double QV_max = static_cast<double>(pk[29 * W + l]);
              const double V =
                  static_cast<double>(src_v[off + static_cast<size_t>(l)]);
              gs.lc_src_buf[off + static_cast<size_t>(l)] = static_cast<float>(
                  0.5 * QV_max * (1.0 + std::tanh((V - VT) / d_V)));
            }
          }
        }
      }

      float *dst_ch = gs.lc_val_buf.data() + ch * nmw;
      for (int v = 0; v < n_nodes; ++v) {
        const int i0 = sn.lc_indptr[static_cast<size_t>(v)];
        const int i1 = sn.lc_indptr[static_cast<size_t>(v + 1)];
        for (int m = 0; m < n_modes; ++m) {
          double acc[W];
          for (int l = 0; l < W; ++l) acc[l] = 0.0;
          for (int nz = i0; nz < i1; ++nz) {
            const int col = sn.lc_indices[static_cast<size_t>(nz)];
            const double w =
                static_cast<double>(sn.lc_weights[static_cast<size_t>(nz)]);
            const float *src_c =
                gs.lc_src_buf.data() +
                (static_cast<size_t>(col) * static_cast<size_t>(n_modes) +
                 static_cast<size_t>(m)) *
                    static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) {
              acc[l] += w * static_cast<double>(src_c[l]);
            }
          }
          float *dst_v =
              dst_ch +
              (static_cast<size_t>(v) * static_cast<size_t>(n_modes) +
               static_cast<size_t>(m)) *
                  static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) dst_v[l] = static_cast<float>(acc[l]);
        }
      }
    }
  }

  void eval_dfun(GroupState &gs, size_t s, float *dx_out, const float *x_in) {
    const CompiledSubnet &sn = net_->subnets[s];
    GroupSubnet &sw = gs.subnets[s];
    if (sn.has_local_coupling) {
      eval_local_coupling_w(gs, s, x_in);
    }
    const float *derived =
        (sn.model_id == 13)
            ? (shared_derived_[s].empty() ? nullptr : shared_derived_[s].data())
            : (shared_derived_w_[s].empty() ? nullptr
                                            : shared_derived_w_[s].data());
    const float *lc = sn.has_local_coupling ? gs.lc_val_buf.data() : nullptr;
    const int n_lc = sn.has_local_coupling ? sn.n_lc_channels : 0;
    const float *p_ptr = sw.p.empty() ? nullptr : sw.p.data();
    const float *c_ptr = sw.c.empty() ? nullptr : sw.c.data();
    if (sn.custom_kernel != nullptr && sn.custom_kernel->fn != nullptr) {
      const tvb::tvb_generic_fn_t fn = sn.custom_kernel->fn;
      for (int j = 0; j < sn.n_nodes; ++j) {
        for (int m = 0; m < sn.n_modes; ++m) {
          if (!fn(sn.model_id, dx_out, x_in, j, m, sn.n_nodes, sn.n_modes,
                  c_ptr, p_ptr, sn.n_parm, W)) {
            throw std::runtime_error(
                "IrBatchRunner::eval_dfun: custom kernel rejected model_id " +
                std::to_string(sn.model_id));
          }
        }
      }
      return;
    }
    const int handled = tvb::eval_dfun_with_isa<W>(
        exec_isa_, sn.model_id, sn.n_nodes, sn.n_modes, sn.n_parm, sn.n_svar,
        sn.n_cvar, x_in, c_ptr, p_ptr, derived, lc, n_lc, dx_out);
    if (handled == 0) {
      throw std::runtime_error(
          "IrBatchRunner::eval_dfun: unknown model_id " +
          std::to_string(sn.model_id));
    }
  }

  void apply_constraints(size_t s, float *target) const {
    const CompiledSubnet &sn = net_->subnets[s];
    if (sn.custom_kernel == nullptr) {
      tvb::clamp_dispatch<W>(sn.model_id, target, 0, sn.n_nodes, sn.n_modes);
    }
    if (sn.sv_lo.size() == static_cast<size_t>(sn.n_svar) &&
        sn.sv_hi.size() == static_cast<size_t>(sn.n_svar)) {
      const size_t node_modes =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
      for (int sv = 0; sv < sn.n_svar; ++sv) {
        const float lo = sn.sv_lo[static_cast<size_t>(sv)];
        const float hi = sn.sv_hi[static_cast<size_t>(sv)];
        const bool has_lo = std::isfinite(lo);
        const bool has_hi = std::isfinite(hi);
        if (!has_lo && !has_hi) continue;
        float *plane = target + static_cast<size_t>(sv) * node_modes *
                                    static_cast<size_t>(W);
        const size_t total = node_modes * static_cast<size_t>(W);
        for (size_t k = 0; k < total; ++k) {
          float v = plane[k];
          if (has_lo && v < lo) v = lo;
          if (has_hi && v > hi) v = hi;
          plane[k] = v;
        }
      }
    }
  }

  void apply_node_mask_to_coupling(const GroupState &gs, size_t s,
                                   float *buf) const {
    const GroupSubnet &sw = gs.subnets[s];
    if (!sw.has_node_mask) return;
    const CompiledSubnet &sn = net_->subnets[s];
    const float *mw = sw.node_mask_w.data();
    for (int cv = 0; cv < sn.n_cvar; ++cv) {
      float *cv_base =
          buf + static_cast<size_t>(cv) * static_cast<size_t>(sn.n_nodes) *
                    static_cast<size_t>(sn.n_modes) * static_cast<size_t>(W);
      for (int n = 0; n < sn.n_nodes; ++n) {
        const float *nw =
            mw + static_cast<size_t>(n) * static_cast<size_t>(W);
        for (int m = 0; m < sn.n_modes; ++m) {
          float *row =
              cv_base + (static_cast<size_t>(n) * static_cast<size_t>(sn.n_modes) +
                         static_cast<size_t>(m)) *
                            static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) row[l] *= nw[l];
        }
      }
    }
  }

  void apply_node_mask_to_state(const GroupState &gs, size_t s,
                                float *x) const {
    const GroupSubnet &sw = gs.subnets[s];
    if (!sw.has_node_mask) return;
    const CompiledSubnet &sn = net_->subnets[s];
    const float *mw = sw.node_mask_w.data();
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    auto mask_svar = [&](int sv) {
      if (sv < 0 || sv >= sn.n_svar) return;
      float *sv_base = x + static_cast<size_t>(sv) * node_modes *
                               static_cast<size_t>(W);
      for (int n = 0; n < sn.n_nodes; ++n) {
        const float *nw =
            mw + static_cast<size_t>(n) * static_cast<size_t>(W);
        for (int m = 0; m < sn.n_modes; ++m) {
          float *row =
              sv_base + (static_cast<size_t>(n) * static_cast<size_t>(sn.n_modes) +
                         static_cast<size_t>(m)) *
                            static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) row[l] *= nw[l];
        }
      }
    };
    for (int sv : sn.hist_cvars) {
      mask_svar(sv);
    }
    if (sn.model_id == 13 && sn.n_svar >= 2) {
      mask_svar(sn.n_svar - 2);
      mask_svar(sn.n_svar - 1);
    }
  }

  void apply_coupling_stimuli(GroupState &gs, size_t s) {
    const CompiledSubnet &sn = net_->subnets[s];
    GroupSubnet &sw = gs.subnets[s];
    if (sw.has_ext_drive && !sw.ext_drive.empty()) {
      const size_t n = sw.c.size();
      float *c_dst = sw.c.data();
      const float *drv = sw.ext_drive.data();
#pragma omp simd
      for (size_t k = 0; k < n; ++k) {
        c_dst[k] += drv[k];
      }
    }
    if (!sn.stimuli.empty()) {
      float *c_dst = sw.c.data();
      for (const CompiledStim &st : sn.stimuli) {
        if (st.target != StimTarget::CouplingSlot) continue;
        const uint64_t idx =
            (st.continuous_time ? gs.t_abs : gs.stim_step) + 1u;
        float amp = 0.0f;
        if (!batch_detail::eval_stim_amp(st, idx, amp)) continue;
        for (int cv : st.target_indices) {
          float *cv_base =
              c_dst + static_cast<size_t>(cv) * static_cast<size_t>(sn.n_nodes) *
                          static_cast<size_t>(sn.n_modes) *
                          static_cast<size_t>(W);
          for (int j = 0; j < sn.n_nodes; ++j) {
            const float add = st.spatial_weights[static_cast<size_t>(j)] * amp;
            float *row = cv_base + static_cast<size_t>(j) *
                                       static_cast<size_t>(sn.n_modes) *
                                       static_cast<size_t>(W);
            const size_t mw =
                static_cast<size_t>(sn.n_modes) * static_cast<size_t>(W);
            for (size_t km = 0; km < mw; ++km) row[km] += add;
          }
        }
      }
    }
    apply_node_mask_to_coupling(gs, s, sw.c.data());
  }

  bool compute_state_deriv_stimuli(GroupState &gs, size_t s,
                                   uint64_t subnet_abs_step_0based) {
    const CompiledSubnet &sn = net_->subnets[s];
    GroupSubnet &sw = gs.subnets[s];
    bool has_any = false;
    for (const CompiledStim &st : sn.stimuli) {
      if (st.target != StimTarget::StateDerivative) continue;
      const uint64_t idx =
          st.continuous_time ? subnet_abs_step_0based : gs.stim_step;
      float amp = 0.0f;
      if (!batch_detail::eval_stim_amp(st, idx, amp)) continue;
      if (!has_any) {
        std::fill(sw.stim_dx.begin(), sw.stim_dx.end(), 0.0f);
        has_any = true;
      }
      for (int sv : st.target_indices) {
        float *sv_base = sw.stim_dx.data() +
                         static_cast<size_t>(sv) *
                             static_cast<size_t>(sn.n_nodes) *
                             static_cast<size_t>(sn.n_modes) *
                             static_cast<size_t>(W);
        for (int j = 0; j < sn.n_nodes; ++j) {
          const float add = st.spatial_weights[static_cast<size_t>(j)] * amp;
          float *row = sv_base + static_cast<size_t>(j) *
                                     static_cast<size_t>(sn.n_modes) *
                                     static_cast<size_t>(W);
          const size_t mw =
              static_cast<size_t>(sn.n_modes) * static_cast<size_t>(W);
          for (size_t km = 0; km < mw; ++km) row[km] += add;
        }
      }
    }
    return has_any;
  }

  void generate_subnet_noise(GroupState &gs, size_t s, const float *x_cur,
                             uint64_t subnet_local_step) {
    const CompiledSubnet &sn = net_->subnets[s];
    GroupSubnet &sw = gs.subnets[s];
    if (!sw.noise_active) return;

    sw.noise_dirty = true;
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    float *out = sw.nz_buf.data();
    const bool coloured = (sn.noise.ntau > 0.0);
    const bool is_mul = (sn.noise.kind == NoiseKind::Multiplicative);
    const bool use_mt = (sn.noise.rng_kind == RngKind::NumPyMT19937);
    const bool use_philox = (sn.noise.rng_kind == RngKind::Philox4x32);

    size_t int_idx = 0u;
    std::array<std::array<float, 4>, W> pquad{};

    for (int sv = 0; sv < sn.n_svar; ++sv) {
      if (sn.state_variable_mask[static_cast<size_t>(sv)] == 0u) {
        float *plane =
            out + static_cast<size_t>(sv) * node_modes * static_cast<size_t>(W);
        std::fill(plane, plane + node_modes * static_cast<size_t>(W), 0.0f);
        continue;
      }
      const size_t plane_off =
          static_cast<size_t>(sv) * node_modes * static_cast<size_t>(W);
      for (size_t nm = 0; nm < node_modes; ++nm) {
        const size_t elem_off = plane_off + nm * static_cast<size_t>(W);
        const float nsig_val =
            sn.noise.nsig_full.empty()
                ? 0.0f
                : sn.noise.nsig_full[static_cast<size_t>(sv) * node_modes + nm];

        double zv[W];
        if (use_mt) {
          if (cfg_.shared_noise) {
            const double z0 = sw.mt_lanes[0].next_gauss();
            for (int l = 0; l < W; ++l) zv[l] = z0;
          } else {
            for (int l = 0; l < W; ++l) {
              zv[l] = sw.mt_lanes[static_cast<size_t>(l)].next_gauss();
            }
          }
        } else if (use_philox) {
          const int q = static_cast<int>(int_idx & 3u);
          if (q == 0) {
            const uint32_t block = static_cast<uint32_t>(int_idx >> 2);
            if (cfg_.shared_noise) {
              const auto zq = tvb::philox4x32_subnet_normals(
                  sw.lane_seed[0], 0u, static_cast<uint32_t>(s),
                  subnet_local_step, block);
              for (int l = 0; l < W; ++l) pquad[static_cast<size_t>(l)] = zq;
            } else {
              for (int l = 0; l < W; ++l) {
                const uint64_t sidx =
                    static_cast<uint64_t>(gs.group_idx * W + l);
                pquad[static_cast<size_t>(l)] = tvb::philox4x32_subnet_normals(
                    sw.lane_seed[static_cast<size_t>(l)], sidx,
                    static_cast<uint32_t>(s), subnet_local_step, block);
              }
            }
          }
          for (int l = 0; l < W; ++l) {
            zv[l] = static_cast<double>(
                pquad[static_cast<size_t>(l)][static_cast<size_t>(q)]);
          }
        } else {
          for (int l = 0; l < W; ++l) zv[l] = 0.0;
        }

        const double g_base = std::sqrt(2.0 * static_cast<double>(nsig_val));
        if (coloured) {
          double *eta = sw.ou_eta.data() + int_idx * static_cast<size_t>(W);
          for (int l = 0; l < gs.active_lanes; ++l) {
            eta[l] = sw.E * eta[l] + sw.sqrt_1_E2 * zv[l];
            const double g_val =
                is_mul ? (g_base *
                          eval_equation(sn.noise.mul_equation,
                                        static_cast<double>(
                                            x_cur[elem_off +
                                                  static_cast<size_t>(l)])))
                       : g_base;
            out[elem_off + static_cast<size_t>(l)] =
                static_cast<float>(sw.dt_sqrt_lambda * g_val * eta[l]);
          }
          for (int l = gs.active_lanes; l < W; ++l) {
            eta[l] = 0.0;
            out[elem_off + static_cast<size_t>(l)] = 0.0f;
          }
        } else {
          for (int l = 0; l < gs.active_lanes; ++l) {
            const double g_val =
                is_mul ? (g_base *
                          eval_equation(sn.noise.mul_equation,
                                        static_cast<double>(
                                            x_cur[elem_off +
                                                  static_cast<size_t>(l)])))
                       : g_base;
            out[elem_off + static_cast<size_t>(l)] =
                static_cast<float>(sw.sqrt_dt * g_val * zv[l]);
          }
          for (int l = gs.active_lanes; l < W; ++l) {
            out[elem_off + static_cast<size_t>(l)] = 0.0f;
          }
        }
        ++int_idx;
      }
    }
  }

  void apply_projection(GroupState &gs, size_t pi, uint64_t t_abs_cur,
                        bool stage2, bool write_post_c = false) {
    const CompiledProjection &p = net_->projections[pi];
    const size_t src_i = static_cast<size_t>(p.src_subnet);
    const size_t tgt_i = static_cast<size_t>(p.tgt_subnet);
    const CompiledSubnet &src = net_->subnets[src_i];
    const CompiledSubnet &tgt = net_->subnets[tgt_i];
    const GroupSubnet &src_w = gs.subnets[src_i];
    GroupSubnet &tgt_w = gs.subnets[tgt_i];

    const float *src_ring = src_w.ring.data();
    const float *src_xi = src_w.xi.data();
    const float *tgt_x = stage2 ? tgt_w.xi.data() : tgt_w.x.data();
    float *tgt_c = write_post_c ? tgt_w.post_c.data() : tgt_w.c.data();

    const uint64_t Hm1 = static_cast<uint64_t>(src.H_cap - 1u);
    const uint32_t Ksrc = src.K;
    const bool interp = (!stage2) && (Ksrc > 1u) && (!p.is_intra);
    const uint64_t t1 = t_abs_cur + 1u;

    const int n_rows = p.n_csr_rows;
    const int n_src_ring = src.hist_n_nodes;
    const int nn_tgt = tgt.n_nodes;
    const int nms = src.n_modes;
    const int nmt = tgt.n_modes;
    const bool roi_rows = (p.csr_row_space == SpaceKind::RoiPooled);
    const bool src_is_roi = (src.hist_space == SpaceKind::RoiPooled);
    const int cfun_id = static_cast<int>(p.coupling_kind);
    const float *cfp = gs.cfp_projs[pi].data();
    const float *scale_w = gs.proj_scale[pi].data();
    const bool use_custom_w = has_custom_proj_weights_[pi];
    const float *custom_w =
        use_custom_w
            ? custom_proj_weights_w_[pi][static_cast<size_t>(gs.group_idx)]
                  .data()
            : nullptr;

    if (!stage2 && p.is_contiguous_identity_channels && Ksrc == 1u) {
      const size_t D = p.channels.size();
      const size_t dw = D * static_cast<size_t>(W);
      const size_t src_ch_stride = static_cast<size_t>(n_src_ring) *
                                   static_cast<size_t>(src.H_cap) *
                                   static_cast<size_t>(W);
      gs.csr_vec_buf.resize(dw);
      if (roi_rows) {
        gs.roi_c_buf.resize(static_cast<size_t>(n_rows) * dw);
      }
      float ts_scale[W];
      const float mm0 = p.mode_map[0];
      for (int l = 0; l < W; ++l) {
        ts_scale[l] = scale_w[static_cast<size_t>(l)] * mm0;
      }
      for (int j = 0; j < n_rows; ++j) {
        std::fill(gs.csr_vec_buf.begin(), gs.csr_vec_buf.end(), 0.0f);
        const int i0 = p.indptr[static_cast<size_t>(j)];
        const int i1 = p.indptr[static_cast<size_t>(j + 1)];
        for (int nz = i0; nz < i1; ++nz) {
          const uint32_t slot = static_cast<uint32_t>(
              (t_abs_cur - 1u -
               static_cast<uint64_t>(p.idelays[static_cast<size_t>(nz)])) &
              Hm1);
          const int src_node = p.indices[static_cast<size_t>(nz)];
          const size_t node_off =
              (static_cast<size_t>(src_node) * static_cast<size_t>(src.H_cap) +
               static_cast<size_t>(slot)) *
              static_cast<size_t>(W);
          if (use_custom_w) {
            const float *w_w =
                custom_w + static_cast<size_t>(nz) * static_cast<size_t>(W);
            for (size_t cv = 0; cv < D; ++cv) {
              const float *b = src_ring + cv * src_ch_stride + node_off;
              float *acc = gs.csr_vec_buf.data() + cv * static_cast<size_t>(W);
#pragma omp simd
              for (int l = 0; l < W; ++l) acc[l] += w_w[l] * b[l];
            }
          } else {
            const float wgt = p.weights[static_cast<size_t>(nz)];
            for (size_t cv = 0; cv < D; ++cv) {
              const float *b = src_ring + cv * src_ch_stride + node_off;
              float *acc = gs.csr_vec_buf.data() + cv * static_cast<size_t>(W);
#pragma omp simd
              for (int l = 0; l < W; ++l) acc[l] += wgt * b[l];
            }
          }
        }
        for (size_t cv = 0; cv < D; ++cv) {
          float *cx = gs.csr_vec_buf.data() + cv * static_cast<size_t>(W);
          tvb::cfun_post<W>(cfun_id, cx, cfp);
          if (roi_rows) {
            float *dst = gs.roi_c_buf.data() +
                         (static_cast<size_t>(j) * D + cv) *
                             static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) dst[l] = ts_scale[l] * cx[l];
          } else {
            float *dst = tgt_c + (cv * static_cast<size_t>(nn_tgt) +
                                  static_cast<size_t>(j)) *
                                     static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) dst[l] += ts_scale[l] * cx[l];
          }
        }
      }
      if (roi_rows) {
        for (int v = 0; v < nn_tgt; ++v) {
          const int r = tgt.region_mapping[static_cast<size_t>(v)];
          for (size_t cv = 0; cv < D; ++cv) {
            const float *src_r = gs.roi_c_buf.data() +
                                 (static_cast<size_t>(r) * D + cv) *
                                     static_cast<size_t>(W);
            float *dst_v = tgt_c + (cv * static_cast<size_t>(nn_tgt) +
                                    static_cast<size_t>(v)) *
                                       static_cast<size_t>(W);
#pragma omp simd
            for (int l = 0; l < W; ++l) dst_v[l] += src_r[l];
          }
        }
      }
      return;
    }

    if (stage2 && src_is_roi && !src.hist_cvars.empty()) {
      const size_t roi_mw = static_cast<size_t>(n_src_ring) *
                            static_cast<size_t>(nms) * static_cast<size_t>(W);
      gs.src_xi_roi_buf.resize(src.hist_cvars.size() * roi_mw);
      for (size_t c = 0; c < src.hist_cvars.size(); ++c) {
        pool_svar_to_roi_w(gs, src_i, src_xi, src.hist_cvars[c],
                           gs.src_xi_roi_buf.data() + c * roi_mw);
      }
    }

    auto read_src_w = [&](int src_node, int m, int raw_sv, int hslot,
                          uint32_t d, float *dst_w) {
      if (stage2) {
        if (d == 0u) {
          const float *ptr =
              src_is_roi
                  ? (gs.src_xi_roi_buf.data() +
                     ((static_cast<size_t>(hslot) *
                           static_cast<size_t>(n_src_ring) +
                       static_cast<size_t>(src_node)) *
                          static_cast<size_t>(nms) +
                      static_cast<size_t>(m)) *
                         static_cast<size_t>(W))
                  : (src_xi +
                     ((static_cast<size_t>(raw_sv) *
                           static_cast<size_t>(src.n_nodes) +
                       static_cast<size_t>(src_node)) *
                          static_cast<size_t>(nms) +
                      static_cast<size_t>(m)) *
                         static_cast<size_t>(W));
          for (int l = 0; l < W; ++l) dst_w[l] = ptr[l];
          return;
        }
        const uint32_t slot =
            static_cast<uint32_t>((t_abs_cur - static_cast<uint64_t>(d)) & Hm1);
        const float *ptr =
            src_ring + (((static_cast<size_t>(hslot) *
                              static_cast<size_t>(n_src_ring) +
                          static_cast<size_t>(src_node)) *
                             static_cast<size_t>(nms) +
                         static_cast<size_t>(m)) *
                            static_cast<size_t>(src.H_cap) +
                        static_cast<size_t>(slot)) *
                           static_cast<size_t>(W);
        for (int l = 0; l < W; ++l) dst_w[l] = ptr[l];
        return;
      }

      const size_t base =
          ((static_cast<size_t>(hslot) * static_cast<size_t>(n_src_ring) +
            static_cast<size_t>(src_node)) *
               static_cast<size_t>(nms) +
           static_cast<size_t>(m)) *
          static_cast<size_t>(src.H_cap);
      if (interp) {
        const uint64_t ii = (t1 - 1u) / Ksrc - static_cast<uint64_t>(d);
        const uint32_t s0 = static_cast<uint32_t>((ii - 1u) & Hm1);
        const uint32_t s1 = static_cast<uint32_t>(ii & Hm1);
        const float alpha =
            (d == 0u) ? 0.0f
                      : static_cast<float>((t1 - 1u) % Ksrc) /
                            static_cast<float>(Ksrc);
        const float *b0 =
            src_ring + (base + static_cast<size_t>(s0)) * static_cast<size_t>(W);
        const float *b1 =
            src_ring + (base + static_cast<size_t>(s1)) * static_cast<size_t>(W);
        for (int l = 0; l < W; ++l) dst_w[l] = b0[l] + alpha * (b1[l] - b0[l]);
        return;
      }
      const uint64_t intra_base =
          (net_->profile == ScientificProfile::MosaicLegacy && Ksrc > 1u &&
           p.is_intra)
              ? (t1 / Ksrc - 2u)
              : ((t1 - 1u) / Ksrc - 1u);
      const uint32_t slot = static_cast<uint32_t>(
          (intra_base - static_cast<uint64_t>(d)) & Hm1);
      const float *ptr =
          src_ring + (base + static_cast<size_t>(slot)) * static_cast<size_t>(W);
      for (int l = 0; l < W; ++l) dst_w[l] = ptr[l];
    };

    for (const CompiledChannel &ch : p.channels) {
      float *out = tgt_c + static_cast<size_t>(ch.tgt_cvar) *
                               static_cast<size_t>(nn_tgt) *
                               static_cast<size_t>(nmt) *
                               static_cast<size_t>(W);
      const size_t n_scv = ch.src_cvars.size();
      const size_t n_v = std::max<size_t>(n_scv, 2u);
      gs.v_buf.resize(n_v * static_cast<size_t>(W));

      if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
        const int N = n_rows;
        const int sv_theta = (n_scv >= 2u) ? ch.src_cvars[1] : ch.src_cvars[0];
        const int slot_theta =
            (n_scv >= 2u) ? ch.hist_cvar_slots[1] : ch.hist_cvar_slots[0];

        bool any_globalT = false;
        for (int l = 0; l < W; ++l) {
          if (cfp[5 * W + l] != 0.0f) {
            any_globalT = true;
            break;
          }
        }
        if (any_globalT) {
          gs.ps_theta_col_buf.assign(
              static_cast<size_t>(N) * static_cast<size_t>(nms) *
                  static_cast<size_t>(W),
              0.0f);
          for (int j = 0; j < N; ++j) {
            const int i0 = p.indptr[static_cast<size_t>(j)];
            const int i1 = p.indptr[static_cast<size_t>(j + 1)];
            for (int nz = i0; nz < i1; ++nz) {
              if (p.indices[static_cast<size_t>(nz)] == 0) {
                const uint32_t d =
                    static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)]);
                for (int m = 0; m < nms; ++m) {
                  read_src_w(0, m, sv_theta, slot_theta, d,
                             gs.ps_theta_col_buf.data() +
                                 (static_cast<size_t>(j) *
                                      static_cast<size_t>(nms) +
                                  static_cast<size_t>(m)) *
                                     static_cast<size_t>(W));
                }
                break;
              }
            }
          }
        }

        gs.ps_c0_buf.assign(
            static_cast<size_t>(N) * static_cast<size_t>(nms) *
                static_cast<size_t>(W),
            0.0f);
        gs.diag_ps_buf.assign(static_cast<size_t>(N) * static_cast<size_t>(W),
                              0.0f);

        for (int k = 0; k < N; ++k) {
          for (int l = 0; l < W; ++l) {
            const double H = static_cast<double>(cfp[0 * W + l]);
            const double Q = static_cast<double>(cfp[1 * W + l]);
            const double G = static_cast<double>(cfp[2 * W + l]);
            const bool globalT = (cfp[5 * W + l] != 0.0f);
            if (globalT) {
              const double thr0 = static_cast<double>(
                  gs.ps_theta_col_buf[static_cast<size_t>(k) *
                                          static_cast<size_t>(nms) *
                                          static_cast<size_t>(W) +
                                      static_cast<size_t>(l)]);
              gs.diag_ps_buf[static_cast<size_t>(k) * static_cast<size_t>(W) +
                             static_cast<size_t>(l)] =
                  static_cast<float>(H * (Q + std::tanh(G * (0.0 - thr0))));
            } else {
              gs.diag_ps_buf[static_cast<size_t>(k) * static_cast<size_t>(W) +
                             static_cast<size_t>(l)] = static_cast<float>(H * Q);
            }
          }
        }

        for (int i = 0; i < N; ++i) {
          const int i0 = p.indptr[static_cast<size_t>(i)];
          const int i1 = p.indptr[static_cast<size_t>(i + 1)];
          for (int nz = i0; nz < i1; ++nz) {
            const int j = p.indices[static_cast<size_t>(nz)];
            const uint32_t d =
                static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)]);
            for (int m = 0; m < nms; ++m) {
              read_src_w(j, m, ch.src_cvars[0], ch.hist_cvar_slots[0], d,
                         gs.v_buf.data());
              read_src_w(j, m, sv_theta, slot_theta, d,
                         gs.v_buf.data() + static_cast<size_t>(W));
              for (int l = 0; l < W; ++l) {
                const double H = static_cast<double>(cfp[0 * W + l]);
                const double Q = static_cast<double>(cfp[1 * W + l]);
                const double G = static_cast<double>(cfp[2 * W + l]);
                const double P = static_cast<double>(cfp[3 * W + l]);
                const bool globalT = (cfp[5 * W + l] != 0.0f);
                const float w =
                    use_custom_w
                        ? custom_w[static_cast<size_t>(nz) *
                                       static_cast<size_t>(W) +
                                   static_cast<size_t>(l)]
                        : p.weights[static_cast<size_t>(nz)];
                const double x0 =
                    static_cast<double>(gs.v_buf[static_cast<size_t>(l)]);
                const double thr =
                    globalT
                        ? static_cast<double>(
                              gs.ps_theta_col_buf[(static_cast<size_t>(j) *
                                                       static_cast<size_t>(nms) +
                                                   static_cast<size_t>(m)) *
                                                      static_cast<size_t>(W) +
                                                  static_cast<size_t>(l)])
                        : static_cast<double>(
                              gs.v_buf[static_cast<size_t>(W) +
                                       static_cast<size_t>(l)]);
                const float a_ij =
                    static_cast<float>(H * (Q + std::tanh(G * (P * x0 - thr))));
                gs.ps_c0_buf[(static_cast<size_t>(j) *
                                  static_cast<size_t>(nms) +
                              static_cast<size_t>(m)) *
                                 static_cast<size_t>(W) +
                             static_cast<size_t>(l)] += w * a_ij;
                if (i == j && m == 0) {
                  gs.diag_ps_buf[static_cast<size_t>(i) *
                                     static_cast<size_t>(W) +
                                 static_cast<size_t>(l)] = a_ij;
                }
              }
            }
          }
        }

        if (N > 0) {
          for (int l = 0; l < W; ++l) {
            if (cfp[5 * W + l] != 0.0f) {
              double sum_a = 0.0;
              for (int k = 0; k < N; ++k) {
                sum_a += static_cast<double>(
                    gs.diag_ps_buf[static_cast<size_t>(k) *
                                       static_cast<size_t>(W) +
                                   static_cast<size_t>(l)]);
              }
              const float mean_a =
                  static_cast<float>(sum_a / static_cast<double>(N));
              for (int k = 0; k < N; ++k) {
                gs.diag_ps_buf[static_cast<size_t>(k) * static_cast<size_t>(W) +
                               static_cast<size_t>(l)] = mean_a;
              }
            }
          }
        }

        if (roi_rows) {
          gs.roi_c_buf.resize(static_cast<size_t>(N) *
                              static_cast<size_t>(nmt) * static_cast<size_t>(W));
          for (int r = 0; r < N; ++r) {
            for (int mt = 0; mt < nmt; ++mt) {
              float acc_w[W];
              for (int l = 0; l < W; ++l) acc_w[l] = 0.0f;
              for (int m = 0; m < nms; ++m) {
                const float mm =
                    p.mode_map[static_cast<size_t>(m) *
                                   static_cast<size_t>(nmt) +
                               static_cast<size_t>(mt)];
                const float *src_pm =
                    gs.ps_c0_buf.data() +
                    (static_cast<size_t>(r) * static_cast<size_t>(nms) +
                     static_cast<size_t>(m)) *
                        static_cast<size_t>(W);
                for (int l = 0; l < W; ++l) acc_w[l] += src_pm[l] * mm;
              }
              float *dst = gs.roi_c_buf.data() +
                           (static_cast<size_t>(r) * static_cast<size_t>(nmt) +
                            static_cast<size_t>(mt)) *
                               static_cast<size_t>(W);
              for (int l = 0; l < W; ++l) {
                dst[l] = scale_w[l] * ch.target_scale * acc_w[l];
              }
            }
          }
          for (int v = 0; v < nn_tgt; ++v) {
            const int r = tgt.region_mapping[static_cast<size_t>(v)];
            const float *src_r = gs.roi_c_buf.data() +
                                 static_cast<size_t>(r) *
                                     static_cast<size_t>(nmt) *
                                     static_cast<size_t>(W);
            float *dst_v = out +
                           static_cast<size_t>(v) * static_cast<size_t>(nmt) *
                               static_cast<size_t>(W);
            const size_t nmtw =
                static_cast<size_t>(nmt) * static_cast<size_t>(W);
            for (size_t k = 0; k < nmtw; ++k) dst_v[k] += src_r[k];
          }
        } else {
          for (int r = 0; r < N; ++r) {
            for (int mt = 0; mt < nmt; ++mt) {
              float acc_w[W];
              for (int l = 0; l < W; ++l) acc_w[l] = 0.0f;
              for (int m = 0; m < nms; ++m) {
                const float mm =
                    p.mode_map[static_cast<size_t>(m) *
                                   static_cast<size_t>(nmt) +
                               static_cast<size_t>(mt)];
                const float *src_pm =
                    gs.ps_c0_buf.data() +
                    (static_cast<size_t>(r) * static_cast<size_t>(nms) +
                     static_cast<size_t>(m)) *
                        static_cast<size_t>(W);
                for (int l = 0; l < W; ++l) acc_w[l] += src_pm[l] * mm;
              }
              float *dst = out +
                           (static_cast<size_t>(r) * static_cast<size_t>(nmt) +
                            static_cast<size_t>(mt)) *
                               static_cast<size_t>(W);
              for (int l = 0; l < W; ++l) {
                dst[l] += scale_w[l] * ch.target_scale * acc_w[l];
              }
            }
          }
        }

        if (tgt.n_cvar >= 2 && ch.tgt_cvar == 0) {
          float *out_c1 = tgt_c + static_cast<size_t>(1) *
                                      static_cast<size_t>(nn_tgt) *
                                      static_cast<size_t>(nmt) *
                                      static_cast<size_t>(W);
          if (roi_rows) {
            for (int v = 0; v < nn_tgt; ++v) {
              const int r = tgt.region_mapping[static_cast<size_t>(v)];
              const float *dw = gs.diag_ps_buf.data() +
                                static_cast<size_t>(r) * static_cast<size_t>(W);
              float *dst_v = out_c1 +
                             static_cast<size_t>(v) * static_cast<size_t>(nmt) *
                                 static_cast<size_t>(W);
              for (int mt = 0; mt < nmt; ++mt) {
                float *dm = dst_v +
                            static_cast<size_t>(mt) * static_cast<size_t>(W);
                for (int l = 0; l < W; ++l) {
                  dm[l] += scale_w[l] * ch.target_scale * dw[l];
                }
              }
            }
          } else {
            for (int r = 0; r < N; ++r) {
              const float *dw = gs.diag_ps_buf.data() +
                                static_cast<size_t>(r) * static_cast<size_t>(W);
              float *dst_r = out_c1 +
                             static_cast<size_t>(r) * static_cast<size_t>(nmt) *
                                 static_cast<size_t>(W);
              for (int mt = 0; mt < nmt; ++mt) {
                float *dm = dst_r +
                            static_cast<size_t>(mt) * static_cast<size_t>(W);
                for (int l = 0; l < W; ++l) {
                  dm[l] += scale_w[l] * ch.target_scale * dw[l];
                }
              }
            }
          }
        }
        continue;
      }

      const bool is_ps_mosaic_dyn =
          (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic);
      bool any_gT = false;
      if (is_ps_mosaic_dyn && n_scv >= 2u) {
        for (int l = 0; l < W; ++l) {
          if (cfp[5 * W + l] != 0.0f) {
            any_gT = true;
            break;
          }
        }
      }
      if (any_gT) {
        gs.gthr_buf.assign(
            static_cast<size_t>(nms) * static_cast<size_t>(W), 0.0f);
        const int nnz_total = p.indptr.empty() ? 0 : p.indptr.back();
        if (nnz_total > 0) {
          for (int nz = 0; nz < nnz_total; ++nz) {
            const int src_node = p.indices[static_cast<size_t>(nz)];
            const uint32_t d =
                static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)]);
            for (int m = 0; m < nms; ++m) {
              read_src_w(src_node, m, ch.src_cvars[1], ch.hist_cvar_slots[1], d,
                         gs.v_buf.data());
              float *gd = gs.gthr_buf.data() +
                          static_cast<size_t>(m) * static_cast<size_t>(W);
              for (int l = 0; l < W; ++l) {
                gd[l] += gs.v_buf[static_cast<size_t>(l)];
              }
            }
          }
          const float inv = 1.0f / static_cast<float>(nnz_total);
          for (float &gv : gs.gthr_buf) gv *= inv;
        }
      }

      if (roi_rows && p.has_pre) {
        const size_t roi_mw = static_cast<size_t>(n_rows) *
                              static_cast<size_t>(nmt) * static_cast<size_t>(W);
        gs.tgt_x_roi_buf.resize(roi_mw);
        pool_svar_to_roi_w(gs, tgt_i, tgt_x, ch.tgt_state_cvar,
                           gs.tgt_x_roi_buf.data());
      }
      if (roi_rows) {
        gs.roi_c_buf.resize(static_cast<size_t>(n_rows) *
                            static_cast<size_t>(nmt) * static_cast<size_t>(W));
      }

      gs.xi_tgt_buf.resize(static_cast<size_t>(nmt) * static_cast<size_t>(W));
      gs.cx_buf.resize(static_cast<size_t>(nms) * static_cast<size_t>(W));

      int tgt_hist_slot = -1;
      if (p.has_pre && net_->profile == ScientificProfile::ClassicCompat &&
          p.is_intra && !stage2 && Ksrc == 1u) {
        for (size_t hc = 0; hc < src.hist_cvars.size(); ++hc) {
          if (src.hist_cvars[hc] == ch.tgt_state_cvar) {
            tgt_hist_slot = static_cast<int>(hc);
            break;
          }
        }
      }
      const bool use_hist_xi = (tgt_hist_slot >= 0);

      for (int j = 0; j < n_rows; ++j) {
        if (p.has_pre && !use_hist_xi) {
          const float *tptr =
              roi_rows
                  ? (gs.tgt_x_roi_buf.data() +
                     static_cast<size_t>(j) * static_cast<size_t>(nmt) *
                         static_cast<size_t>(W))
                  : (tgt_x +
                     (static_cast<size_t>(ch.tgt_state_cvar) *
                          static_cast<size_t>(nn_tgt) +
                      static_cast<size_t>(j)) *
                         static_cast<size_t>(nmt) * static_cast<size_t>(W));
          for (size_t mw = 0;
               mw < static_cast<size_t>(nmt) * static_cast<size_t>(W); ++mw) {
            gs.xi_tgt_buf[mw] = tptr[mw];
          }
        }
        std::fill(gs.cx_buf.begin(), gs.cx_buf.end(), 0.0f);

        const int i0 = p.indptr[static_cast<size_t>(j)];
        const int i1 = p.indptr[static_cast<size_t>(j + 1)];
        for (int nz = i0; nz < i1; ++nz) {
          const int src_node = p.indices[static_cast<size_t>(nz)];
          const uint32_t d =
              static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)]);
          for (int m = 0; m < nms; ++m) {
            if (p.has_pre && use_hist_xi) {
              const int xm = (m < nmt) ? m : 0;
              read_src_w(j, xm, ch.tgt_state_cvar, tgt_hist_slot, d,
                         gs.xi_tgt_buf.data() +
                             static_cast<size_t>(xm) * static_cast<size_t>(W));
            }
            std::fill(gs.v_buf.begin(), gs.v_buf.end(), 0.0f);
            for (size_t cv = 0; cv < n_scv; ++cv) {
              read_src_w(src_node, m, ch.src_cvars[cv], ch.hist_cvar_slots[cv],
                         d,
                         gs.v_buf.data() + cv * static_cast<size_t>(W));
            }
            if (p.has_pre && any_gT) {
              const float *gd = gs.gthr_buf.data() +
                                static_cast<size_t>(m) * static_cast<size_t>(W);
              for (int l = 0; l < W; ++l) {
                if (cfp[5 * W + l] != 0.0f) {
                  gs.v_buf[static_cast<size_t>(W) + static_cast<size_t>(l)] =
                      gd[l];
                }
              }
            }
            float *cx_m =
                gs.cx_buf.data() + static_cast<size_t>(m) * static_cast<size_t>(W);
            if (p.has_pre) {
              const float *xi_m =
                  gs.xi_tgt_buf.data() +
                  static_cast<size_t>((m < nmt) ? m : 0) * static_cast<size_t>(W);
              tvb::cfun_pre<W>(cfun_id, gs.v_buf.data(), cfp, xi_m);
              if (use_custom_w) {
                const float *w_w =
                    custom_w + static_cast<size_t>(nz) * static_cast<size_t>(W);
                for (int l = 0; l < W; ++l) cx_m[l] += w_w[l] * gs.v_buf[l];
              } else {
                const float wgt = p.weights[static_cast<size_t>(nz)];
                for (int l = 0; l < W; ++l) cx_m[l] += wgt * gs.v_buf[l];
              }
            } else {
              for (int l = 0; l < W; ++l) {
                float acc = 0.0f;
                for (size_t cv = 0; cv < n_scv; ++cv) {
                  acc += gs.v_buf[cv * static_cast<size_t>(W) +
                                  static_cast<size_t>(l)];
                }
                const float w =
                    use_custom_w
                        ? custom_w[static_cast<size_t>(nz) *
                                       static_cast<size_t>(W) +
                                   static_cast<size_t>(l)]
                        : p.weights[static_cast<size_t>(nz)];
                cx_m[l] += w * acc;
              }
            }
          }
        }
        for (int m = 0; m < nms; ++m) {
          tvb::cfun_post<W>(
              cfun_id,
              gs.cx_buf.data() + static_cast<size_t>(m) * static_cast<size_t>(W),
              cfp);
        }
        for (int mt = 0; mt < nmt; ++mt) {
          float acc_w[W];
          for (int l = 0; l < W; ++l) acc_w[l] = 0.0f;
          for (int m = 0; m < nms; ++m) {
            const float mm =
                p.mode_map[static_cast<size_t>(m) * static_cast<size_t>(nmt) +
                           static_cast<size_t>(mt)];
            const float *cx_m = gs.cx_buf.data() +
                                static_cast<size_t>(m) * static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) acc_w[l] += cx_m[l] * mm;
          }
          if (roi_rows) {
            float *dst = gs.roi_c_buf.data() +
                         (static_cast<size_t>(j) * static_cast<size_t>(nmt) +
                          static_cast<size_t>(mt)) *
                             static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) {
              dst[l] = scale_w[l] * ch.target_scale * acc_w[l];
            }
          } else {
            float *dst = out +
                         (static_cast<size_t>(j) * static_cast<size_t>(nmt) +
                          static_cast<size_t>(mt)) *
                             static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) {
              dst[l] += scale_w[l] * ch.target_scale * acc_w[l];
            }
          }
        }
      }
      if (roi_rows) {
        const size_t nmtw = static_cast<size_t>(nmt) * static_cast<size_t>(W);
        for (int v = 0; v < nn_tgt; ++v) {
          const int r = tgt.region_mapping[static_cast<size_t>(v)];
          const float *src_r = gs.roi_c_buf.data() + static_cast<size_t>(r) * nmtw;
          float *dst_v = out + static_cast<size_t>(v) * nmtw;
          for (size_t k = 0; k < nmtw; ++k) dst_v[k] += src_r[k];
        }
      }
    }
  }

  template <typename FnInt, typename FnNonInt>
  static void for_integrated_ranges(const CompiledSubnet &sn,
                                    const FnInt &fn_int,
                                    const FnNonInt &fn_non_int) {
    const size_t node_modes_w =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes) *
        static_cast<size_t>(W);
    if (sn.all_svars_integrated) {
      fn_int(size_t{0}, static_cast<size_t>(sn.n_svar) * node_modes_w);
    } else {
      for (int sv = 0; sv < sn.n_svar; ++sv) {
        const size_t beg = static_cast<size_t>(sv) * node_modes_w;
        if (sn.state_variable_mask[static_cast<size_t>(sv)] != 0u) {
          fn_int(beg, beg + node_modes_w);
        } else {
          fn_non_int(beg, beg + node_modes_w);
        }
      }
    }
  }

  void integrate_subnet_once_per_step(GroupState &gs, size_t s,
                                      uint64_t subnet_local_step) {
    const CompiledSubnet &sn = net_->subnets[s];
    GroupSubnet &sw = gs.subnets[s];
    const float dt = sn.dt_f32;
    float *x = sw.x.data();
    float *dx = sw.dx.data();
    float *xi = sw.xi.data();
    float *dxi = sw.dxi.data();

    const bool has_sd =
        compute_state_deriv_stimuli(gs, s, subnet_local_step - 1u);
    const float *sd = has_sd ? sw.stim_dx.data() : nullptr;

    if (sw.noise_active) {
      generate_subnet_noise(gs, s, x, subnet_local_step);
    }
    const float *nz = sw.noise_active ? sw.nz_buf.data() : nullptr;

    auto copy_x_to_xi = [&](size_t beg, size_t end) {
      std::copy(x + beg, x + end, xi + beg);
    };
    auto noop = [](size_t, size_t) {};

    switch (sn.integrator) {
      case IntegratorKind::Identity:
      case IntegratorKind::IdentityStochastic: {
        eval_dfun(gs, s, dx, x);
        for_integrated_ranges(
            sn,
            [&](size_t beg, size_t end) {
              if (sd && nz) {
                for (size_t k = beg; k < end; ++k) {
                  x[k] = dx[k] + nz[k] + sd[k];
                }
              } else if (sd) {
                for (size_t k = beg; k < end; ++k) x[k] = dx[k] + sd[k];
              } else if (nz) {
                for (size_t k = beg; k < end; ++k) x[k] = dx[k] + nz[k];
              } else {
                for (size_t k = beg; k < end; ++k) x[k] = dx[k];
              }
            },
            noop);
        apply_constraints(s, x);
        break;
      }
      case IntegratorKind::Euler:
      case IntegratorKind::EulerStochastic: {
        eval_dfun(gs, s, dx, x);
        for_integrated_ranges(
            sn,
            [&](size_t beg, size_t end) {
              if (sd && nz) {
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt * (dx[k] + sd[k]) + nz[k];
                }
              } else if (sd) {
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt * (dx[k] + sd[k]);
                }
              } else if (nz) {
                for (size_t k = beg; k < end; ++k) x[k] += dt * dx[k] + nz[k];
              } else {
                for (size_t k = beg; k < end; ++k) x[k] += dt * dx[k];
              }
            },
            noop);
        apply_constraints(s, x);
        break;
      }
      case IntegratorKind::Heun:
      case IntegratorKind::HeunStochastic: {
        eval_dfun(gs, s, dx, x);
        for_integrated_ranges(
            sn,
            [&](size_t beg, size_t end) {
              if (sd && nz) {
                for (size_t k = beg; k < end; ++k) {
                  xi[k] = x[k] + dt * (dx[k] + sd[k]) + nz[k];
                }
              } else if (sd) {
                for (size_t k = beg; k < end; ++k) {
                  xi[k] = x[k] + dt * (dx[k] + sd[k]);
                }
              } else if (nz) {
                for (size_t k = beg; k < end; ++k) {
                  xi[k] = x[k] + dt * dx[k] + nz[k];
                }
              } else {
                for (size_t k = beg; k < end; ++k) xi[k] = x[k] + dt * dx[k];
              }
            },
            copy_x_to_xi);
        apply_constraints(s, xi);
        eval_dfun(gs, s, dxi, xi);
        for_integrated_ranges(
            sn,
            [&](size_t beg, size_t end) {
              if (sd && nz) {
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt * 0.5f * (dx[k] + dxi[k]) + nz[k] + dt * sd[k];
                }
              } else if (sd) {
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt * 0.5f * (dx[k] + dxi[k]) + dt * sd[k];
                }
              } else if (nz) {
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt * 0.5f * (dx[k] + dxi[k]) + nz[k];
                }
              } else {
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt * 0.5f * (dx[k] + dxi[k]);
                }
              }
            },
            noop);
        apply_constraints(s, x);
        break;
      }
      case IntegratorKind::RK4: {
        const float dt2 = 0.5f * dt;
        const float dt6 = dt / 6.0f;
        float *k2 = sw.rk_k2.data();
        float *k3 = sw.rk_k3.data();
        float *k4 = sw.rk_k4.data();
        eval_dfun(gs, s, dx, x);
        for_integrated_ranges(
            sn,
            [&](size_t beg, size_t end) {
              for (size_t k = beg; k < end; ++k) xi[k] = x[k] + dt2 * dx[k];
            },
            copy_x_to_xi);
        apply_constraints(s, xi);
        eval_dfun(gs, s, k2, xi);
        for_integrated_ranges(
            sn,
            [&](size_t beg, size_t end) {
              for (size_t k = beg; k < end; ++k) xi[k] = x[k] + dt2 * k2[k];
            },
            copy_x_to_xi);
        apply_constraints(s, xi);
        eval_dfun(gs, s, k3, xi);
        for_integrated_ranges(
            sn,
            [&](size_t beg, size_t end) {
              for (size_t k = beg; k < end; ++k) xi[k] = x[k] + dt * k3[k];
            },
            copy_x_to_xi);
        apply_constraints(s, xi);
        eval_dfun(gs, s, k4, xi);
        for_integrated_ranges(
            sn,
            [&](size_t beg, size_t end) {
              if (sd) {
                for (size_t k = beg; k < end; ++k) {
                  x[k] +=
                      dt6 * (dx[k] + 2.0f * k2[k] + 2.0f * k3[k] + k4[k]) +
                      dt * sd[k];
                }
              } else {
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt6 * (dx[k] + 2.0f * k2[k] + 2.0f * k3[k] + k4[k]);
                }
              }
            },
            noop);
        apply_constraints(s, x);
        break;
      }
    }
    apply_node_mask_to_state(gs, s, sw.x.data());
  }

  void step_group_once_per_step(GroupState &gs) {
    const size_t n_sn = net_->subnets.size();
    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(gs.subnets[s].c.begin(), gs.subnets[s].c.end(), 0.0f);
    }
    for (size_t pi = 0; pi < net_->projections.size(); ++pi) {
      apply_projection(gs, pi, gs.t_abs, /*stage2=*/false);
    }
    const uint64_t t1 = gs.t_abs + 1u;
    for (size_t s = 0; s < n_sn; ++s) {
      apply_coupling_stimuli(gs, s);
      GroupSubnet &sw = gs.subnets[s];
      if (has_pre_step_afferent_mon_) {
        std::copy(sw.c.begin(), sw.c.end(), sw.pre_c.begin());
      }
      const CompiledSubnet &sn = net_->subnets[s];
      if ((t1 % static_cast<uint64_t>(sn.K)) == 0u) {
        const uint64_t subnet_local_step = t1 / static_cast<uint64_t>(sn.K);
        integrate_subnet_once_per_step(gs, s, subnet_local_step);
        ++gs.subnet_steps[s];
        const uint32_t slot = static_cast<uint32_t>(
            (gs.subnet_steps[s] - 1u) & static_cast<uint64_t>(sn.H_cap - 1u));
        push_state_to_ring(gs, s, slot);
      }
    }
  }

  void step_group_per_stage(GroupState &gs) {
    const size_t n_sn = net_->subnets.size();
    std::fill(gs.has_sd.begin(), gs.has_sd.end(), 0u);

    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(gs.subnets[s].c.begin(), gs.subnets[s].c.end(), 0.0f);
    }
    for (size_t pi = 0; pi < net_->projections.size(); ++pi) {
      apply_projection(gs, pi, gs.t_abs, /*stage2=*/false);
    }
    for (size_t s = 0; s < n_sn; ++s) {
      apply_coupling_stimuli(gs, s);
      GroupSubnet &sw = gs.subnets[s];
      if (has_pre_step_afferent_mon_) {
        std::copy(sw.c.begin(), sw.c.end(), sw.pre_c.begin());
      }
      const CompiledSubnet &sn = net_->subnets[s];
      const float dt = sn.dt_f32;
      float *x = sw.x.data();
      float *dx = sw.dx.data();
      float *xi = sw.xi.data();

      const bool sd_flag =
          compute_state_deriv_stimuli(gs, s, gs.subnet_steps[s]);
      gs.has_sd[s] = sd_flag ? 1u : 0u;
      const float *sd = sd_flag ? sw.stim_dx.data() : nullptr;
      if (sw.noise_active) {
        generate_subnet_noise(gs, s, x, gs.subnet_steps[s] + 1u);
      }
      const float *nz = sw.noise_active ? sw.nz_buf.data() : nullptr;
      eval_dfun(gs, s, dx, x);
      const bool use_id =
          (sn.integrator == IntegratorKind::Identity ||
           sn.integrator == IntegratorKind::IdentityStochastic);
      for_integrated_ranges(
          sn,
          [&](size_t beg, size_t end) {
            if (use_id) {
              for (size_t k = beg; k < end; ++k) {
                xi[k] =
                    dx[k] + (nz ? nz[k] : 0.0f) + (sd ? sd[k] : 0.0f);
              }
            } else {
              for (size_t k = beg; k < end; ++k) {
                xi[k] = x[k] + dt * (dx[k] + (sd ? sd[k] : 0.0f)) +
                        (nz ? nz[k] : 0.0f);
              }
            }
          },
          [&](size_t beg, size_t end) {
            std::copy(x + beg, x + end, xi + beg);
          });
      apply_constraints(s, xi);
      apply_node_mask_to_state(gs, s, xi);
    }

    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(gs.subnets[s].c.begin(), gs.subnets[s].c.end(), 0.0f);
    }
    for (size_t pi = 0; pi < net_->projections.size(); ++pi) {
      apply_projection(gs, pi, gs.t_abs, /*stage2=*/true);
    }
    for (size_t s = 0; s < n_sn; ++s) {
      apply_coupling_stimuli(gs, s);
      GroupSubnet &sw = gs.subnets[s];
      const CompiledSubnet &sn = net_->subnets[s];
      const float dt = sn.dt_f32;
      float *x = sw.x.data();
      const float *dx = sw.dx.data();
      const float *xi = sw.xi.data();
      float *dxi = sw.dxi.data();
      const float *sd = gs.has_sd[s] ? sw.stim_dx.data() : nullptr;
      const float *nz = sw.noise_active ? sw.nz_buf.data() : nullptr;

      if (sn.integrator == IntegratorKind::Heun ||
          sn.integrator == IntegratorKind::HeunStochastic) {
        eval_dfun(gs, s, dxi, xi);
        for_integrated_ranges(
            sn,
            [&](size_t beg, size_t end) {
              for (size_t k = beg; k < end; ++k) {
                x[k] += dt * 0.5f * (dx[k] + dxi[k]) + (nz ? nz[k] : 0.0f) +
                        (sd ? dt * sd[k] : 0.0f);
              }
            },
            [](size_t, size_t) {});
        apply_constraints(s, x);
      } else {
        std::copy(xi, xi + sw.x.size(), x);
      }
      apply_node_mask_to_state(gs, s, x);

      ++gs.subnet_steps[s];
      const uint32_t slot = static_cast<uint32_t>(
          (gs.subnet_steps[s] - 1u) & static_cast<uint64_t>(sn.H_cap - 1u));
      push_state_to_ring(gs, s, slot);
    }
  }

  float eval_voi_mode(const GroupState &gs, size_t s, const VoiTerm &vt,
                      int local_node, int mode, int lane) const {
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t nm =
        static_cast<size_t>(local_node) * static_cast<size_t>(sn.n_modes) +
        static_cast<size_t>(mode);
    const float *x = gs.subnets[s].x.data();
    const float va =
        x[(static_cast<size_t>(vt.a) * node_modes + nm) *
              static_cast<size_t>(W) +
          static_cast<size_t>(lane)];
    if (vt.op == VoiOp::Select) return va;
    const float vb =
        x[(static_cast<size_t>(vt.b) * node_modes + nm) *
              static_cast<size_t>(W) +
          static_cast<size_t>(lane)];
    return (vt.op == VoiOp::Sum) ? (va + vb) : (va - vb);
  }

  float observe_node_value(const GroupState &gs, size_t s, int voi_idx,
                           int local_node, ModeReduction red, int out_mode,
                           int lane) const {
    const CompiledSubnet &sn = net_->subnets[s];
    const VoiTerm &vt = sn.voi_specs[static_cast<size_t>(voi_idx)];
    if (red == ModeReduction::Preserve) {
      return eval_voi_mode(gs, s, vt, local_node, out_mode, lane);
    }
    float sum = 0.0f;
    for (int m = 0; m < sn.n_modes; ++m) {
      sum += eval_voi_mode(gs, s, vt, local_node, m, lane);
    }
    return sum;
  }

  float observe_cvar_value(const GroupState &gs, size_t s, int cvar_idx,
                           int local_node, ModeReduction red, int out_mode,
                           bool post_step, int lane) const {
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const float *c =
        (post_step ? gs.subnets[s].post_c : gs.subnets[s].pre_c).data();
    const size_t base = static_cast<size_t>(cvar_idx) * node_modes +
                        static_cast<size_t>(local_node) *
                            static_cast<size_t>(sn.n_modes);
    if (red == ModeReduction::Preserve) {
      return c[(base + static_cast<size_t>(out_mode)) * static_cast<size_t>(W) +
               static_cast<size_t>(lane)];
    }
    float sum = 0.0f;
    for (int m = 0; m < sn.n_modes; ++m) {
      sum += c[(base + static_cast<size_t>(m)) * static_cast<size_t>(W) +
               static_cast<size_t>(lane)];
    }
    return sum;
  }

  void observe_monitor_sample(GroupState &gs, int lane,
                              const CompiledMonitor &cm,
                              std::vector<float> &sample_out) const {
    if (detail::is_afferent_monitor(cm.kind)) {
      const size_t elems = static_cast<size_t>(cm.n_voi) *
                           static_cast<size_t>(cm.src_n_nodes) *
                           static_cast<size_t>(cm.n_out_modes);
      sample_out.assign(elems, 0.0f);
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int cv = cm.voi_indices[static_cast<size_t>(vi)];
        if (!cm.use_gather_map) {
          const size_t s = static_cast<size_t>(cm.subnet_idx);
          for (int j = 0; j < cm.src_n_nodes; ++j) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) *
                              static_cast<size_t>(cm.src_n_nodes) +
                          static_cast<size_t>(j)) *
                             static_cast<size_t>(cm.n_out_modes) +
                         static_cast<size_t>(om)] =
                  observe_cvar_value(gs, s, cv, j, cm.mode_reduction, om,
                                     cm.post_step, lane);
            }
          }
        } else {
          for (const GlobalGatherEntry &ge : cm.gather_map) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) *
                              static_cast<size_t>(cm.src_n_nodes) +
                          static_cast<size_t>(ge.global_node)) *
                             static_cast<size_t>(cm.n_out_modes) +
                         static_cast<size_t>(om)] =
                  observe_cvar_value(gs, static_cast<size_t>(ge.subnet_idx), cv,
                                     ge.local_node, cm.mode_reduction, om,
                                     cm.post_step, lane);
            }
          }
        }
      }
      return;
    }

    if (cm.kind == MonitorKind::Raw || cm.kind == MonitorKind::SubSample ||
        cm.kind == MonitorKind::TemporalAverage ||
        detail::is_bold_monitor(cm.kind) ||
        cm.kind == MonitorKind::BalloonWindkessel ||
        detail::is_projection_monitor(cm.kind)) {
      const size_t elems = static_cast<size_t>(cm.n_voi) *
                           static_cast<size_t>(cm.src_n_nodes) *
                           static_cast<size_t>(cm.n_out_modes);
      sample_out.assign(elems, 0.0f);
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int sv = cm.voi_indices[static_cast<size_t>(vi)];
        if (!cm.use_gather_map) {
          const size_t s = static_cast<size_t>(cm.subnet_idx);
          for (int j = 0; j < cm.src_n_nodes; ++j) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) *
                              static_cast<size_t>(cm.src_n_nodes) +
                          static_cast<size_t>(j)) *
                             static_cast<size_t>(cm.n_out_modes) +
                         static_cast<size_t>(om)] =
                  observe_node_value(gs, s, sv, j, cm.mode_reduction, om, lane);
            }
          }
        } else {
          for (const GlobalGatherEntry &ge : cm.gather_map) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) *
                              static_cast<size_t>(cm.src_n_nodes) +
                          static_cast<size_t>(ge.global_node)) *
                             static_cast<size_t>(cm.n_out_modes) +
                         static_cast<size_t>(om)] =
                  observe_node_value(gs, static_cast<size_t>(ge.subnet_idx), sv,
                                     ge.local_node, cm.mode_reduction, om,
                                     lane);
            }
          }
        }
      }
      return;
    }

    const size_t elems = static_cast<size_t>(cm.n_voi) *
                         static_cast<size_t>(cm.n_space) *
                         static_cast<size_t>(cm.n_out_modes);
    sample_out.assign(elems, 0.0f);
    if (cm.kind == MonitorKind::GlobalAverage) {
      const double inv_n = 1.0 / static_cast<double>(cm.src_n_nodes);
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int sv = cm.voi_indices[static_cast<size_t>(vi)];
        for (int om = 0; om < cm.n_out_modes; ++om) {
          double acc = 0.0;
          if (!cm.use_gather_map) {
            const size_t s = static_cast<size_t>(cm.subnet_idx);
            for (int j = 0; j < cm.src_n_nodes; ++j) {
              acc += static_cast<double>(observe_node_value(
                  gs, s, sv, j, cm.mode_reduction, om, lane));
            }
          } else {
            for (const GlobalGatherEntry &ge : cm.gather_map) {
              acc += static_cast<double>(observe_node_value(
                  gs, static_cast<size_t>(ge.subnet_idx), sv, ge.local_node,
                  cm.mode_reduction, om, lane));
            }
          }
          sample_out[static_cast<size_t>(vi) * static_cast<size_t>(cm.n_out_modes) +
                     static_cast<size_t>(om)] =
              static_cast<float>(acc * inv_n);
        }
      }
      return;
    }

    if (cm.kind == MonitorKind::SpatialAverage) {
      const size_t node_elems = static_cast<size_t>(cm.n_voi) *
                                static_cast<size_t>(cm.src_n_nodes) *
                                static_cast<size_t>(cm.n_out_modes);
      gs.node_obs_buf.assign(node_elems, 0.0f);
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int sv = cm.voi_indices[static_cast<size_t>(vi)];
        if (!cm.use_gather_map) {
          const size_t s = static_cast<size_t>(cm.subnet_idx);
          for (int j = 0; j < cm.src_n_nodes; ++j) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              gs.node_obs_buf[(static_cast<size_t>(vi) *
                                   static_cast<size_t>(cm.src_n_nodes) +
                               static_cast<size_t>(j)) *
                                  static_cast<size_t>(cm.n_out_modes) +
                              static_cast<size_t>(om)] =
                  observe_node_value(gs, s, sv, j, cm.mode_reduction, om, lane);
            }
          }
        } else {
          for (const GlobalGatherEntry &ge : cm.gather_map) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              gs.node_obs_buf[(static_cast<size_t>(vi) *
                                   static_cast<size_t>(cm.src_n_nodes) +
                               static_cast<size_t>(ge.global_node)) *
                                  static_cast<size_t>(cm.n_out_modes) +
                              static_cast<size_t>(om)] =
                  observe_node_value(gs, static_cast<size_t>(ge.subnet_idx), sv,
                                     ge.local_node, cm.mode_reduction, om,
                                     lane);
            }
          }
        }
      }
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        for (int area = 0; area < cm.spatial_rows; ++area) {
          const float *w_row = cm.spatial_mean.data() +
                               static_cast<size_t>(area) *
                                   static_cast<size_t>(cm.spatial_cols);
          for (int om = 0; om < cm.n_out_modes; ++om) {
            double acc = 0.0;
            for (int j = 0; j < cm.spatial_cols; ++j) {
              const float w = w_row[static_cast<size_t>(j)];
              if (w == 0.0f) continue;
              const float nv =
                  gs.node_obs_buf[(static_cast<size_t>(vi) *
                                       static_cast<size_t>(cm.src_n_nodes) +
                                   static_cast<size_t>(j)) *
                                      static_cast<size_t>(cm.n_out_modes) +
                                  static_cast<size_t>(om)];
              acc += static_cast<double>(w) * static_cast<double>(nv);
            }
            sample_out[(static_cast<size_t>(vi) *
                            static_cast<size_t>(cm.n_space) +
                        static_cast<size_t>(area)) *
                           static_cast<size_t>(cm.n_out_modes) +
                       static_cast<size_t>(om)] = static_cast<float>(acc);
          }
        }
      }
    }
  }

  void step_group_monitors(GroupState &gs) {
    const size_t n_mon = plan_->monitors.size();
    if (n_mon == 0u) return;

    if (has_post_step_afferent_mon_) {
      for (size_t s = 0; s < gs.subnets.size(); ++s) {
        std::fill(gs.subnets[s].post_c.begin(), gs.subnets[s].post_c.end(), 0.0f);
      }
      for (size_t pi = 0; pi < net_->projections.size(); ++pi) {
        apply_projection(gs, pi, gs.t_abs + 1u, /*stage2=*/false,
                         /*write_post_c=*/true);
      }
      for (size_t s = 0; s < gs.subnets.size(); ++s) {
        apply_node_mask_to_coupling(gs, s, gs.subnets[s].post_c.data());
      }
    }

    const uint64_t t1 = gs.t_abs + 1u;
    for (size_t mi = 0; mi < n_mon; ++mi) {
      const CompiledMonitor &cm = plan_->monitors[mi];
      if (cm.cadence_K > 1u &&
          (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
        continue;
      }
      for (int l = 0; l < gs.active_lanes; ++l) {
        MonitorEngine &eng = gs.mon_engines[static_cast<size_t>(l)][mi];
        DrainOutput &out = gs.mon_outputs[static_cast<size_t>(l)][mi];
        if (const auto *pm = std::get_if<PointMon>(&eng)) {
          if (cm.istep > 1 &&
              ((pm->m_step + 1u) % static_cast<uint64_t>(cm.istep)) != 0u) {
            record_monitor_engine(eng, cm, nullptr, out);
            continue;
          }
        }
        observe_monitor_sample(gs, l, cm, gs.mon_sample_buf);
        record_monitor_engine(eng, cm, gs.mon_sample_buf.data(), out);
      }
    }
  }

  void run_group(int g, int n_steps) {
    GroupState &gs = groups_[static_cast<size_t>(g)];
    for (int step = 0; step < n_steps; ++step) {
      if (net_->coupling_schedule == CouplingStageMode::OncePerStep) {
        step_group_once_per_step(gs);
      } else {
        step_group_per_stage(gs);
      }
      step_group_monitors(gs);
      ++gs.t_abs;
      ++gs.stim_step;
    }
  }

  std::shared_ptr<const CompiledNetwork> net_;
  std::shared_ptr<const MonitorPlan> plan_;
  BatchConfig cfg_;
  tvb::IsaKind exec_isa_{};
  int n_groups_ = 1;
  int eff_threads_ = 1;
  bool has_pre_step_afferent_mon_ = false;
  bool has_post_step_afferent_mon_ = false;
  bool terminal_error_ = false;
  bool has_stepped_ = false;
  uint64_t t_abs_ = 0u;
  uint64_t stim_step_ = 0u;

  std::vector<std::vector<float>> shared_derived_;
  std::vector<std::vector<float>> shared_derived_w_;
  std::vector<bool> has_custom_proj_weights_;
  std::vector<std::vector<std::vector<float>>> custom_proj_weights_w_;
  std::vector<GroupState> groups_;
};

}  // namespace batch_detail

class IrBatchRunner {
 public:
  IrBatchRunner(std::shared_ptr<const CompiledNetwork> net,
                std::shared_ptr<const MonitorPlan> plan,
                BatchConfig cfg = BatchConfig{})
      : net_(std::move(net)),
        plan_(std::move(plan)),
        cfg_(cfg) {
    if (!net_) {
      throw std::invalid_argument("IrBatchRunner: compiled network is null");
    }
    if (!plan_) {
      plan_ = plan_monitors(net_, {});
    } else if (!plan_->network ||
               plan_->network->network_hash != net_->network_hash) {
      throw std::invalid_argument(
          "IrBatchRunner: MonitorPlan belongs to a different CompiledNetwork");
    }
    if (cfg_.batch_size < 1) {
      throw std::invalid_argument("IrBatchRunner: batch_size must be >= 1");
    }
    if (cfg_.n_threads < 0) {
      throw std::invalid_argument("IrBatchRunner: n_threads must be >= 0");
    }
    isa_ = tvb::resolve_executor_isa();
    width_ = batch_detail::resolve_batch_width(isa_, cfg_.batch_size, cfg_.width);
    cfg_.width = width_;
    switch (width_) {
      case 1:
        impl_ = std::make_unique<batch_detail::BatchRunnerImpl<1>>(
            net_, plan_, cfg_, isa_);
        break;
      case 4:
        impl_ = std::make_unique<batch_detail::BatchRunnerImpl<4>>(
            net_, plan_, cfg_, isa_);
        break;
      case 8:
        impl_ = std::make_unique<batch_detail::BatchRunnerImpl<8>>(
            net_, plan_, cfg_, isa_);
        break;
      case 16:
        impl_ = std::make_unique<batch_detail::BatchRunnerImpl<16>>(
            net_, plan_, cfg_, isa_);
        break;
      default:
        throw std::invalid_argument("IrBatchRunner: unsupported width");
    }
  }

  std::shared_ptr<const CompiledNetwork> network() const { return net_; }
  std::shared_ptr<const MonitorPlan> monitor_plan() const { return plan_; }
  const BatchConfig &config() const { return cfg_; }
  int batch_size() const { return cfg_.batch_size; }
  int width() const { return width_; }
  uint64_t t_abs() const {
    BusyGuard guard(busy_);
    return impl_->t_abs();
  }
  uint64_t stim_step() const {
    BusyGuard guard(busy_);
    return impl_->stim_step();
  }
  bool has_terminal_error() const {
    BusyGuard guard(busy_);
    return impl_->has_terminal_error();
  }

  void reset() {
    BusyGuard guard(busy_);
    impl_->reset();
  }

  void set_initial_states(int si, const float *x0, size_t len) {
    BusyGuard guard(busy_);
    impl_->set_initial_states(si, x0, len);
  }

  void set_live_states(int si, const float *x, size_t len) {
    BusyGuard guard(busy_);
    impl_->set_live_states(si, x, len);
  }

  void set_coupling_drive(int si, const float *drive, size_t len) {
    BusyGuard guard(busy_);
    impl_->set_coupling_drive(si, drive, len);
  }

  void clear_coupling_drive(int si) {
    BusyGuard guard(busy_);
    impl_->clear_coupling_drive(si);
  }

  void set_projection_weights_batch(int pi, const float *b_nnz, size_t len) {
    BusyGuard guard(busy_);
    impl_->set_projection_weights_batch(pi, b_nnz, len);
  }

  void clear_projection_weights_batch(int pi) {
    BusyGuard guard(busy_);
    impl_->clear_projection_weights_batch(pi);
  }

  void set_node_mask(int si, const float *mask, size_t len) {
    BusyGuard guard(busy_);
    impl_->set_node_mask(si, mask, len);
  }

  void clear_node_mask(int si) {
    BusyGuard guard(busy_);
    impl_->clear_node_mask(si);
  }

  void update_derived_data(int si, const float *data, size_t len) {
    BusyGuard guard(busy_);
    impl_->update_derived_data(si, data, len);
  }

  int advance(int n_steps) {
    BusyGuard guard(busy_);
    return impl_->advance(n_steps);
  }

  std::vector<BatchMonitorOutput> drain() {
    BusyGuard guard(busy_);
    return impl_->drain();
  }

  void copy_states(int si, float *dst, size_t len) const {
    BusyGuard guard(busy_);
    impl_->copy_states(si, dst, len);
  }

  void copy_svar_slice(int si, int sv_begin, int sv_end, float *dst,
                       size_t len) const {
    BusyGuard guard(busy_);
    impl_->copy_svar_slice(si, sv_begin, sv_end, dst, len);
  }

 private:
  struct BusyGuard {
    std::atomic<bool> &flag;
    explicit BusyGuard(std::atomic<bool> &f) : flag(f) {
      bool expected = false;
      if (!flag.compare_exchange_strong(expected, true,
                                        std::memory_order_acquire)) {
        throw std::runtime_error(
            "IrBatchRunner: concurrent method access on shared instance is "
            "not supported");
      }
    }
    ~BusyGuard() { flag.store(false, std::memory_order_release); }
    BusyGuard(const BusyGuard &) = delete;
    BusyGuard &operator=(const BusyGuard &) = delete;
  };

  std::shared_ptr<const CompiledNetwork> net_;
  std::shared_ptr<const MonitorPlan> plan_;
  BatchConfig cfg_;
  tvb::IsaKind isa_{};
  int width_ = 1;
  mutable std::atomic<bool> busy_{false};
  std::unique_ptr<batch_detail::IBatchRunnerImpl> impl_;
};

}  // namespace tvb::ir
