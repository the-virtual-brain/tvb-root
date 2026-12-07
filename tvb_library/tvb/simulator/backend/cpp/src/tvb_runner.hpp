#pragma once
// Pure C++17 scalar (W=1) IR simulation runner and checkpoint engine for
// TVB C++ v2 (Milestone M1 vertical slice).
// Reuses tvb::dfun_dispatch<1>, tvb::clamp_dispatch<1>, tvb::cfun_pre<1>,
// and tvb::cfun_post<1>. Zero Python / nanobind dependencies.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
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

// ---------------------------------------------------------------------------
// Checkpoint container + canonical little-endian binary serialization (v2)
// ---------------------------------------------------------------------------

struct IrCheckpoint {
  static constexpr uint32_t kFormatVersion = 5u;

  struct SubnetNoiseCheckpoint {
    bool has_noise_rt = false;
    tvb::NumPyMT19937State mt_state{};
    std::vector<double> ou_eta;
  };

  uint32_t format_version = kFormatVersion;
  uint32_t ir_version = kIrVersion;
  uint64_t network_hash = 0;
  uint64_t plan_hash = 0;
  uint64_t t_abs = 0;
  uint64_t stim_step = 0;
  std::vector<uint64_t> subnet_kernel_fingerprints;
  std::vector<std::vector<float>> states;
  std::vector<std::vector<float>> hist_rings;
  std::vector<uint64_t> subnet_steps;
  std::vector<SubnetNoiseCheckpoint> subnet_noises;
  std::vector<std::vector<uint8_t>> monitor_blobs;
  std::vector<DrainOutput> monitor_outputs;

  std::vector<uint8_t> to_bytes() const {
    if (states.size() != hist_rings.size() ||
        states.size() != subnet_steps.size() ||
        states.size() != subnet_noises.size() ||
        states.size() != subnet_kernel_fingerprints.size()) {
      throw std::invalid_argument(
          "IrCheckpoint::to_bytes: mismatched subnet vector lengths");
    }

    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) {
      out.push_back(static_cast<uint8_t>(v & 0xFFu));
      out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
      out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
      out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    };
    auto push_i32 = [&](int32_t v) { push_u32(static_cast<uint32_t>(v)); };
    auto push_u64 = [&](uint64_t v) {
      for (int sh = 0; sh < 64; sh += 8) {
        out.push_back(static_cast<uint8_t>((v >> sh) & 0xFFu));
      }
    };
    auto push_f64 = [&](double d) {
      uint64_t bits = 0;
      std::memcpy(&bits, &d, sizeof(double));
      push_u64(bits);
    };
    auto push_f32_vec = [&](const std::vector<float> &vec) {
      push_u64(static_cast<uint64_t>(vec.size()));
      for (float f : vec) {
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(float));
        push_u32(bits);
      }
    };
    auto push_f64_vec = [&](const std::vector<double> &vec) {
      push_u64(static_cast<uint64_t>(vec.size()));
      for (double d : vec) push_f64(d);
    };

    // Magic "TVBC"
    out.push_back('T');
    out.push_back('V');
    out.push_back('B');
    out.push_back('C');
    push_u32(format_version);
    push_u32(ir_version);
    push_u64(network_hash);
    push_u64(plan_hash);
    push_u64(t_abs);
    push_u64(stim_step);

    push_u32(static_cast<uint32_t>(states.size()));
    for (size_t s = 0; s < states.size(); ++s) {
      push_u64(subnet_kernel_fingerprints[s]);
      push_u64(subnet_steps[s]);
      push_f32_vec(states[s]);
      push_f32_vec(hist_rings[s]);
      const SubnetNoiseCheckpoint &snz = subnet_noises[s];
      push_u32(snz.has_noise_rt ? 1u : 0u);
      if (snz.has_noise_rt) {
        for (uint32_t kw : snz.mt_state.key) push_u32(kw);
        push_i32(static_cast<int32_t>(snz.mt_state.pos));
        push_i32(static_cast<int32_t>(snz.mt_state.has_gauss));
        push_f64(snz.mt_state.cached_gauss);
        push_f64_vec(snz.ou_eta);
      }
    }

    push_u32(static_cast<uint32_t>(monitor_blobs.size()));
    for (const auto &blob : monitor_blobs) {
      push_u64(static_cast<uint64_t>(blob.size()));
      out.insert(out.end(), blob.begin(), blob.end());
    }

    push_u32(static_cast<uint32_t>(monitor_outputs.size()));
    for (const auto &mo : monitor_outputs) {
      push_i32(static_cast<int32_t>(mo.n_emit));
      push_i32(static_cast<int32_t>(mo.n_voi));
      push_i32(static_cast<int32_t>(mo.n_space));
      push_i32(static_cast<int32_t>(mo.n_modes));
      push_f64_vec(mo.times);
      push_f32_vec(mo.data);
    }

    return out;
  }

  static IrCheckpoint from_bytes(const uint8_t *data, size_t len) {
    if (data == nullptr || len < 4u) {
      throw std::invalid_argument(
          "IrCheckpoint::from_bytes: empty or truncated buffer");
    }
    size_t off = 0;
    auto require_bytes = [&](size_t need, const char *ctx) {
      if (need > len - off) {
        throw std::invalid_argument(
            std::string("IrCheckpoint::from_bytes: truncated while reading ") +
            ctx);
      }
    };
    auto read_u32 = [&](const char *ctx) -> uint32_t {
      require_bytes(4u, ctx);
      const uint32_t v =
          static_cast<uint32_t>(data[off]) |
          (static_cast<uint32_t>(data[off + 1]) << 8) |
          (static_cast<uint32_t>(data[off + 2]) << 16) |
          (static_cast<uint32_t>(data[off + 3]) << 24);
      off += 4u;
      return v;
    };
    auto read_i32 = [&](const char *ctx) -> int32_t {
      return static_cast<int32_t>(read_u32(ctx));
    };
    auto read_u64 = [&](const char *ctx) -> uint64_t {
      require_bytes(8u, ctx);
      uint64_t v = 0;
      for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(data[off + static_cast<size_t>(i)]) << (8 * i);
      }
      off += 8u;
      return v;
    };
    auto read_f64 = [&](const char *ctx) -> double {
      const uint64_t bits = read_u64(ctx);
      double d = 0.0;
      std::memcpy(&d, &bits, sizeof(double));
      return d;
    };
    auto read_f32_vec = [&](const char *ctx) -> std::vector<float> {
      const uint64_t count = read_u64(ctx);
      if (count > (len - off) / 4u) {
        throw std::invalid_argument(
            std::string("IrCheckpoint::from_bytes: invalid vector length for ") +
            ctx);
      }
      std::vector<float> vec(static_cast<size_t>(count));
      for (size_t i = 0; i < vec.size(); ++i) {
        const uint32_t bits = read_u32(ctx);
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(float));
        vec[i] = f;
      }
      return vec;
    };
    auto read_f64_vec = [&](const char *ctx) -> std::vector<double> {
      const uint64_t count = read_u64(ctx);
      if (count > (len - off) / 8u) {
        throw std::invalid_argument(
            std::string("IrCheckpoint::from_bytes: invalid vector length for ") +
            ctx);
      }
      std::vector<double> vec(static_cast<size_t>(count));
      for (size_t i = 0; i < vec.size(); ++i) {
        vec[i] = read_f64(ctx);
      }
      return vec;
    };

    if (data[0] != 'T' || data[1] != 'V' || data[2] != 'B' || data[3] != 'C') {
      throw std::invalid_argument("IrCheckpoint::from_bytes: invalid magic");
    }
    off = 4u;

    IrCheckpoint ckpt;
    ckpt.format_version = read_u32("format_version");
    if (ckpt.format_version != kFormatVersion) {
      throw std::invalid_argument(
          "IrCheckpoint::from_bytes: unsupported format_version");
    }
    ckpt.ir_version = read_u32("ir_version");
    ckpt.network_hash = read_u64("network_hash");
    ckpt.plan_hash = read_u64("plan_hash");
    ckpt.t_abs = read_u64("t_abs");
    ckpt.stim_step = read_u64("stim_step");

    const uint32_t n_sn = read_u32("n_subnets");
    // Each subnet record needs at least 36 bytes (kernel_fp + subnet_step + 2 lengths + has_noise_rt).
    if (static_cast<size_t>(n_sn) > (len - off) / 36u) {
      throw std::invalid_argument("IrCheckpoint::from_bytes: invalid n_subnets");
    }
    ckpt.subnet_kernel_fingerprints.resize(n_sn);
    ckpt.subnet_steps.resize(n_sn);
    ckpt.states.resize(n_sn);
    ckpt.hist_rings.resize(n_sn);
    ckpt.subnet_noises.resize(n_sn);
    for (uint32_t s = 0; s < n_sn; ++s) {
      ckpt.subnet_kernel_fingerprints[s] =
          read_u64("subnet_kernel_fingerprint");
      ckpt.subnet_steps[s] = read_u64("subnet_step");
      ckpt.states[s] = read_f32_vec("state");
      ckpt.hist_rings[s] = read_f32_vec("hist_ring");
      const uint32_t has_nz = read_u32("has_noise_rt");
      if (has_nz > 1u) {
        throw std::invalid_argument(
            "IrCheckpoint::from_bytes: invalid has_noise_rt flag");
      }
      ckpt.subnet_noises[s].has_noise_rt = (has_nz == 1u);
      if (has_nz == 1u) {
        tvb::NumPyMT19937State &st = ckpt.subnet_noises[s].mt_state;
        for (uint32_t &kw : st.key) {
          kw = read_u32("subnet_noise.mt_state.key");
        }
        st.pos = static_cast<int>(read_i32("subnet_noise.mt_state.pos"));
        st.has_gauss =
            static_cast<int>(read_i32("subnet_noise.mt_state.has_gauss"));
        st.cached_gauss = read_f64("subnet_noise.mt_state.cached_gauss");
        if (!detail::is_valid_mt_state(st)) {
          throw std::invalid_argument(
              "IrCheckpoint::from_bytes: invalid subnet NumPyMT19937State");
        }
        ckpt.subnet_noises[s].ou_eta = read_f64_vec("subnet_noise.ou_eta");
        for (double e : ckpt.subnet_noises[s].ou_eta) {
          if (!std::isfinite(e)) {
            throw std::invalid_argument(
                "IrCheckpoint::from_bytes: nonfinite subnet ou_eta");
          }
        }
      }
    }

    const uint32_t n_mon = read_u32("n_monitors");
    // Each monitor record needs at least 8 bytes (blob length).
    if (static_cast<size_t>(n_mon) > (len - off) / 8u) {
      throw std::invalid_argument("IrCheckpoint::from_bytes: invalid n_monitors");
    }
    ckpt.monitor_blobs.resize(n_mon);
    for (uint32_t m = 0; m < n_mon; ++m) {
      const uint64_t blob_len = read_u64("mon_blob_len");
      if (blob_len > len - off) {
        throw std::invalid_argument(
            "IrCheckpoint::from_bytes: truncated monitor blob");
      }
      ckpt.monitor_blobs[m].assign(data + off,
                                   data + off + static_cast<size_t>(blob_len));
      off += static_cast<size_t>(blob_len);
    }

    const uint32_t n_mon_out = read_u32("n_monitor_outputs");
    // Each monitor output record needs at least 32 bytes (4*i32 + 2*u64 lengths).
    if (static_cast<size_t>(n_mon_out) > (len - off) / 32u) {
      throw std::invalid_argument(
          "IrCheckpoint::from_bytes: invalid n_monitor_outputs");
    }
    ckpt.monitor_outputs.resize(n_mon_out);
    for (uint32_t m = 0; m < n_mon_out; ++m) {
      DrainOutput &mo = ckpt.monitor_outputs[m];
      mo.n_emit = static_cast<int>(read_i32("mon_out.n_emit"));
      mo.n_voi = static_cast<int>(read_i32("mon_out.n_voi"));
      mo.n_space = static_cast<int>(read_i32("mon_out.n_space"));
      mo.n_modes = static_cast<int>(read_i32("mon_out.n_modes"));
      mo.times = read_f64_vec("mon_out.times");
      mo.data = read_f32_vec("mon_out.data");
      if (mo.n_emit < 0 || mo.n_voi < 0 || mo.n_space < 0 || mo.n_modes < 1) {
        throw std::invalid_argument(
            "IrCheckpoint::from_bytes: invalid monitor_outputs dimensions");
      }
      if (mo.times.size() != static_cast<size_t>(mo.n_emit)) {
        throw std::invalid_argument(
            "IrCheckpoint::from_bytes: monitor_outputs times length mismatch");
      }
      const size_t sample_elems = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(mo.n_voi),
                              static_cast<size_t>(mo.n_space),
                              "IrCheckpoint::from_bytes: mon_out sample_elems"),
          static_cast<size_t>(mo.n_modes),
          "IrCheckpoint::from_bytes: mon_out sample_elems");
      const size_t expected_data = detail::checked_mul(
          static_cast<size_t>(mo.n_emit), sample_elems,
          "IrCheckpoint::from_bytes: mon_out data size");
      if (mo.data.size() != expected_data) {
        throw std::invalid_argument(
            "IrCheckpoint::from_bytes: monitor_outputs data length mismatch");
      }
    }

    if (off != len) {
      throw std::invalid_argument(
          "IrCheckpoint::from_bytes: unexpected trailing bytes");
    }
    return ckpt;
  }
};

// ---------------------------------------------------------------------------
// Per-stage model-declared local coupling helpers
// ---------------------------------------------------------------------------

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
// Exported stateful monitor sync snapshots (Bold & Projection)
// ---------------------------------------------------------------------------

struct BoldMonitorState {
  std::vector<double> hrf_stock;      // (hrf_len, n_voi, src_n_nodes, n_modes)
  std::vector<double> interim_stock;  // (interim_istep, n_voi, src_n_nodes, n_modes)
  uint64_t m_step = 0u;
  int interim_count = 0;
  int hrf_len = 0;
  int interim_istep = 0;
  int n_voi = 0;
  int src_n_nodes = 0;
  int n_modes = 1;
};

struct ProjectionMonitorState {
  std::vector<double> accum;          // (n_voi, n_sensors)
  int accum_count = 0;
  uint64_t m_step = 0u;
  bool has_mt = false;
  tvb::NumPyMT19937State mt_state{};
  uint64_t philox_step = 0u;
  std::vector<double> ou_eta;         // (n_sensors, n_voi) or empty
  int n_voi = 0;
  int n_sensors = 0;
};

namespace runner_detail {

template <typename T, typename = void>
struct has_steps_to_next_emit_1arg : std::false_type {};
template <typename T>
struct has_steps_to_next_emit_1arg<
    T, std::void_t<decltype(std::declval<const T &>().steps_to_next_emit(
           uint64_t{1}))>> : std::true_type {};

template <typename T, typename = void>
struct has_steps_to_next_emit_2arg : std::false_type {};
template <typename T>
struct has_steps_to_next_emit_2arg<
    T, std::void_t<decltype(std::declval<const T &>().steps_to_next_emit(
           std::declval<const CompiledMonitor &>(), uint64_t{1}))>>
    : std::true_type {};

inline int monitor_steps_to_next_emit(const MonitorEngine &eng,
                                      const CompiledMonitor &cm,
                                      uint64_t next_tick_1based) {
  const uint64_t next_m_tick_1based = monitor_engine_m_step(eng) + 1u;
  const int rem_m_raw = std::visit(
      [&](const auto &m) -> int {
        using T = std::decay_t<decltype(m)>;
        if constexpr (has_steps_to_next_emit_2arg<T>::value) {
          return std::max(1, m.steps_to_next_emit(cm, next_m_tick_1based));
        } else if constexpr (has_steps_to_next_emit_1arg<T>::value) {
          return std::max(1, m.steps_to_next_emit(next_m_tick_1based));
        } else {
          return 1;
        }
      },
      eng);
  const uint64_t K = static_cast<uint64_t>(std::max<uint32_t>(1u, cm.cadence_K));
  const uint64_t m_rem = static_cast<uint64_t>(std::max(1, rem_m_raw));
  const uint64_t to_next_active = (K - 1u) - ((next_tick_1based - 1u) % K);
  const uint64_t max_int = static_cast<uint64_t>(std::numeric_limits<int>::max());
  const uint64_t base_steps = to_next_active + 1u;
  if (base_steps >= max_int || (m_rem - 1u) > (max_int - base_steps) / K) {
    return std::numeric_limits<int>::max();
  }
  const uint64_t master_steps = base_steps + (m_rem - 1u) * K;
  return static_cast<int>(std::max<uint64_t>(1u, master_steps));
}

}  // namespace runner_detail

// ---------------------------------------------------------------------------
// Scalar (W=1) IR simulation runner
// ---------------------------------------------------------------------------

class IrRunner {
 public:
  explicit IrRunner(std::shared_ptr<const CompiledNetwork> net,
                    std::shared_ptr<const MonitorPlan> plan = nullptr)
      : net_(std::move(net)) {
    exec_isa_ = tvb::resolve_executor_isa();
    if (!net_) {
      throw std::invalid_argument("IrRunner: network must not be null");
    }
    if (plan) {
      if (!plan->network || plan->network->network_hash != net_->network_hash) {
        throw std::invalid_argument(
            "IrRunner: MonitorPlan does not match CompiledNetwork");
      }
      plan_ = std::move(plan);
    } else {
      plan_ = plan_monitors(net_, {});
    }

    const size_t n_sn = net_->subnets.size();
    states_.resize(n_sn);
    dx_.resize(n_sn);
    xi_.resize(n_sn);
    dxi_.resize(n_sn);
    rk_k2_.resize(n_sn);
    rk_k3_.resize(n_sn);
    rk_k4_.resize(n_sn);
    stim_dx_.resize(n_sn);
    noise_buf_.resize(n_sn);
    noise_rt_.resize(n_sn);
    coupling_.resize(n_sn);
    ext_drive_.resize(n_sn);
    node_masks_.resize(n_sn);
    has_node_mask_.assign(n_sn, 0u);
    mutable_derived_.resize(n_sn);
    hist_rings_.resize(n_sn);
    subnet_steps_.assign(n_sn, 0u);

    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net_->subnets[s];
      const size_t node_modes =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t hist_node_modes =
          static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t state_sz = static_cast<size_t>(sn.n_svar) * node_modes;
      const size_t c_sz = static_cast<size_t>(sn.n_cvar) * node_modes;
      const size_t ring_sz =
          sn.hist_cvars.size() * hist_node_modes * static_cast<size_t>(sn.H_cap);

      states_[s].assign(state_sz, 0.0f);
      dx_[s].assign(state_sz, 0.0f);
      xi_[s].assign(state_sz, 0.0f);
      dxi_[s].assign(state_sz, 0.0f);
      if (sn.integrator == IntegratorKind::RK4) {
        rk_k2_[s].assign(state_sz, 0.0f);
        rk_k3_[s].assign(state_sz, 0.0f);
        rk_k4_[s].assign(state_sz, 0.0f);
      }
      stim_dx_[s].assign(state_sz, 0.0f);
      coupling_[s].assign(c_sz, 0.0f);
      hist_rings_[s].assign(ring_sz, 0.0f);

      init_noise_runtime(s);
    }

    init_monitors();
  }

  std::shared_ptr<const CompiledNetwork> network() const { return net_; }
  std::shared_ptr<const MonitorPlan> monitor_plan() const { return plan_; }
  bool has_terminal_error() const {
    BusyGuard guard(busy_);
    return terminal_error_;
  }
  uint64_t t_abs() const {
    BusyGuard guard(busy_);
    return t_abs_;
  }
  uint64_t stim_step() const {
    BusyGuard guard(busy_);
    return stim_step_;
  }

  const std::vector<float> &state(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("state");
    check_subnet_idx(si, "state");
    return states_[static_cast<size_t>(si)];
  }

  std::vector<float> copy_state(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("copy_state");
    check_subnet_idx(si, "copy_state");
    return states_[static_cast<size_t>(si)];
  }

  void copy_svar_slice(int si, int sv_begin, int sv_end, float *dst,
                       size_t len) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("copy_svar_slice");
    check_subnet_idx(si, "copy_svar_slice");
    const size_t s = static_cast<size_t>(si);
    const CompiledSubnet &sn = net_->subnets[s];
    if (sv_begin < 0 || sv_begin > sv_end || sv_end > sn.n_svar) {
      throw std::out_of_range(
          "IrRunner::copy_svar_slice: svar range [sv_begin, sv_end) out of range");
    }
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t expected =
        static_cast<size_t>(sv_end - sv_begin) * node_modes;
    if (len != expected) {
      throw std::invalid_argument(
          "IrRunner::copy_svar_slice: destination length mismatch");
    }
    if (expected > 0u) {
      if (dst == nullptr) {
        throw std::invalid_argument(
            "IrRunner::copy_svar_slice: dst must not be null");
      }
      std::memcpy(dst,
                  states_[s].data() +
                      static_cast<size_t>(sv_begin) * node_modes,
                  expected * sizeof(float));
    }
  }

  void set_coupling_drive(int si, const float *data, size_t len) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_coupling_drive");
    check_subnet_idx(si, "set_coupling_drive");
    const size_t s = static_cast<size_t>(si);
    const size_t expected = coupling_[s].size();
    if (len != expected) {
      throw std::invalid_argument(
          "IrRunner::set_coupling_drive: length mismatch");
    }
    if (expected > 0u) {
      if (data == nullptr) {
        throw std::invalid_argument(
            "IrRunner::set_coupling_drive: data must not be null");
      }
      for (size_t i = 0; i < len; ++i) {
        if (!std::isfinite(data[i])) {
          throw std::invalid_argument(
              "IrRunner::set_coupling_drive: entries must be finite");
        }
      }
      ext_drive_[s].assign(data, data + len);
    } else {
      ext_drive_[s].clear();
    }
  }

  void clear_coupling_drive(int si) {
    BusyGuard guard(busy_);
    require_not_terminal_error("clear_coupling_drive");
    check_subnet_idx(si, "clear_coupling_drive");
    ext_drive_[static_cast<size_t>(si)].clear();
  }

  void set_node_mask(int si, const float *mask, size_t len) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_node_mask");
    check_subnet_idx(si, "set_node_mask");
    const size_t s = static_cast<size_t>(si);
    const CompiledSubnet &sn = net_->subnets[s];
    if (len != static_cast<size_t>(sn.n_nodes)) {
      throw std::invalid_argument(
          "IrRunner::set_node_mask: length must match subnet n_nodes");
    }
    if (len > 0u && mask == nullptr) {
      throw std::invalid_argument(
          "IrRunner::set_node_mask: mask must not be null");
    }
    for (size_t i = 0; i < len; ++i) {
      if (!std::isfinite(mask[i])) {
        throw std::invalid_argument(
            "IrRunner::set_node_mask: entries must be finite");
      }
    }
    node_masks_[s].assign(mask, mask + len);
    has_node_mask_[s] = 1u;

    apply_node_mask_to_state(s, states_[s].data());
    const size_t n_hc = sn.hist_cvars.size();
    if (n_hc > 0u) {
      if (t_abs_ == 0u && !has_stepped_) {
        if (sn.hist_space == SpaceKind::Node) {
          const size_t hist_node_modes =
              static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
          float *ring = hist_rings_[s].data();
          const float *mw = node_masks_[s].data();
          for (size_t c = 0; c < n_hc; ++c) {
            for (int n = 0; n < sn.hist_n_nodes; ++n) {
              const float w = mw[static_cast<size_t>(n)];
              for (int m = 0; m < sn.n_modes; ++m) {
                float *slots =
                    ring + (c * hist_node_modes +
                            static_cast<size_t>(n) * static_cast<size_t>(sn.n_modes) +
                            static_cast<size_t>(m)) *
                               static_cast<size_t>(sn.H_cap);
                for (int sl = 0; sl < sn.H_cap; ++sl) {
                  slots[sl] *= w;
                }
              }
            }
          }
        } else {
          prefill_ring_from_state(s);
        }
      } else if (subnet_steps_[s] > 0u) {
        const uint32_t slot = static_cast<uint32_t>(
            (subnet_steps_[s] - 1u) & static_cast<uint64_t>(sn.H_cap - 1u));
        if (sn.hist_space == SpaceKind::Node) {
          const size_t hist_node_modes =
              static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
          float *ring = hist_rings_[s].data();
          const float *mw = node_masks_[s].data();
          for (size_t c = 0; c < n_hc; ++c) {
            for (int n = 0; n < sn.hist_n_nodes; ++n) {
              const float w = mw[static_cast<size_t>(n)];
              for (int m = 0; m < sn.n_modes; ++m) {
                ring[(c * hist_node_modes +
                      static_cast<size_t>(n) * static_cast<size_t>(sn.n_modes) +
                      static_cast<size_t>(m)) *
                         static_cast<size_t>(sn.H_cap) +
                     slot] *= w;
              }
            }
          }
        } else {
          push_state_to_ring(s, slot);
        }
      }
    }
  }

  void clear_node_mask(int si) {
    BusyGuard guard(busy_);
    require_not_terminal_error("clear_node_mask");
    check_subnet_idx(si, "clear_node_mask");
    const size_t s = static_cast<size_t>(si);
    has_node_mask_[s] = 0u;
    node_masks_[s].clear();
  }

  void update_derived_data(int si, const float *data, size_t len) {
    BusyGuard guard(busy_);
    require_not_terminal_error("update_derived_data");
    check_subnet_idx(si, "update_derived_data");
    const size_t s = static_cast<size_t>(si);
    const CompiledSubnet &sn = net_->subnets[s];
    if (sn.derived_size <= 0 ||
        len != static_cast<size_t>(sn.derived_size)) {
      throw std::invalid_argument(
          "IrRunner::update_derived_data: length must match subnet derived_size");
    }
    if (data == nullptr) {
      throw std::invalid_argument(
          "IrRunner::update_derived_data: data must not be null");
    }
    for (size_t i = 0; i < len; ++i) {
      if (!std::isfinite(data[i])) {
        throw std::invalid_argument(
            "IrRunner::update_derived_data: entries must be finite");
      }
    }
    mutable_derived_[s].assign(data, data + len);
  }

  const std::vector<float> &coupling(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("coupling");
    check_subnet_idx(si, "coupling");
    return coupling_[static_cast<size_t>(si)];
  }

  std::vector<float> copy_coupling(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("copy_coupling");
    check_subnet_idx(si, "copy_coupling");
    return coupling_[static_cast<size_t>(si)];
  }

  const std::vector<float> &hist_ring(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("hist_ring");
    check_subnet_idx(si, "hist_ring");
    return hist_rings_[static_cast<size_t>(si)];
  }

  std::vector<float> copy_hist_ring(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("copy_hist_ring");
    check_subnet_idx(si, "copy_hist_ring");
    return hist_rings_[static_cast<size_t>(si)];
  }

  uint64_t subnet_step(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("subnet_step");
    check_subnet_idx(si, "subnet_step");
    return subnet_steps_[static_cast<size_t>(si)];
  }

  tvb::NumPyMT19937State get_mt_state(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("get_mt_state");
    check_subnet_idx(si, "get_mt_state");
    return noise_rt_[static_cast<size_t>(si)].mt.get_state();
  }

  void set_mt_state(int si, const tvb::NumPyMT19937State &st) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_mt_state");
    check_subnet_idx(si, "set_mt_state");
    if (!detail::is_valid_mt_state(st)) {
      throw std::invalid_argument(
          "IrRunner::set_mt_state: invalid NumPyMT19937State");
    }
    const size_t s = static_cast<size_t>(si);
    noise_rt_[s].mt.set_state(st);
    noise_rt_[s].dirty = false;
  }

  const std::vector<double> &get_ou_eta(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("get_ou_eta");
    check_subnet_idx(si, "get_ou_eta");
    return noise_rt_[static_cast<size_t>(si)].ou_eta;
  }

  std::vector<double> copy_ou_eta(int si) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("copy_ou_eta");
    check_subnet_idx(si, "copy_ou_eta");
    return noise_rt_[static_cast<size_t>(si)].ou_eta;
  }

  void set_ou_eta(int si, const double *data, size_t len) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_ou_eta");
    check_subnet_idx(si, "set_ou_eta");
    const size_t s = static_cast<size_t>(si);
    auto &eta = noise_rt_[s].ou_eta;
    if (len != eta.size()) {
      throw std::invalid_argument("IrRunner::set_ou_eta: length mismatch");
    }
    if (len > 0u && data == nullptr) {
      throw std::invalid_argument(
          "IrRunner::set_ou_eta: data must not be null");
    }
    for (size_t i = 0; i < len; ++i) {
      if (!std::isfinite(data[i])) {
        throw std::invalid_argument(
            "IrRunner::set_ou_eta: entries must be finite");
      }
    }
    if (len > 0u) {
      std::copy(data, data + len, eta.begin());
    }
    noise_rt_[s].dirty = false;
  }

  void reset() {
    BusyGuard guard(busy_);
    const size_t n_sn = net_->subnets.size();
    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(states_[s].begin(), states_[s].end(), 0.0f);
      std::fill(dx_[s].begin(), dx_[s].end(), 0.0f);
      std::fill(xi_[s].begin(), xi_[s].end(), 0.0f);
      std::fill(dxi_[s].begin(), dxi_[s].end(), 0.0f);
      std::fill(rk_k2_[s].begin(), rk_k2_[s].end(), 0.0f);
      std::fill(rk_k3_[s].begin(), rk_k3_[s].end(), 0.0f);
      std::fill(rk_k4_[s].begin(), rk_k4_[s].end(), 0.0f);
      std::fill(stim_dx_[s].begin(), stim_dx_[s].end(), 0.0f);
      std::fill(coupling_[s].begin(), coupling_[s].end(), 0.0f);
      ext_drive_[s].clear();
      has_node_mask_[s] = 0u;
      node_masks_[s].clear();
      if (s < pre_step_coupling_.size()) {
        std::fill(pre_step_coupling_[s].begin(), pre_step_coupling_[s].end(), 0.0f);
      }
      if (s < post_coupling_.size()) {
        std::fill(post_coupling_[s].begin(), post_coupling_[s].end(), 0.0f);
      }
      std::fill(hist_rings_[s].begin(), hist_rings_[s].end(), 0.0f);
      subnet_steps_[s] = 0u;
      init_noise_runtime(s);
    }
    t_abs_ = 0u;
    stim_step_ = 0u;
    has_stepped_ = false;
    terminal_error_ = false;
    pending_tail_flush_ = false;
    reset_monitors(0u);
  }

  void set_live_state(int si, const float *x, size_t len) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_live_state");
    check_subnet_idx(si, "set_live_state");
    const size_t s = static_cast<size_t>(si);
    if (x == nullptr) {
      throw std::invalid_argument("IrRunner::set_live_state: x must not be null");
    }
    if (len != states_[s].size()) {
      throw std::invalid_argument("IrRunner::set_live_state: state length mismatch");
    }
    std::copy(x, x + len, states_[s].begin());
  }

  void set_initial_state(int si, const float *x0, size_t len) {
    BusyGuard guard(busy_);
    if (terminal_error_ || has_stepped_ || t_abs_ != 0u) {
      throw std::logic_error(
          "IrRunner::set_initial_state: requires t_abs == 0 and no terminal error (call reset() first)");
    }
    check_subnet_idx(si, "set_initial_state");
    const size_t s = static_cast<size_t>(si);
    if (x0 == nullptr) {
      throw std::invalid_argument("set_initial_state: x0 must not be null");
    }
    if (len != states_[s].size()) {
      throw std::invalid_argument("set_initial_state: length mismatch");
    }
    std::copy(x0, x0 + len, states_[s].begin());
    apply_node_mask_to_state(s, states_[s].data());
    prefill_ring_from_state(s);
    std::fill(coupling_[s].begin(), coupling_[s].end(), 0.0f);
    if (s < pre_step_coupling_.size()) {
      std::fill(pre_step_coupling_[s].begin(), pre_step_coupling_[s].end(), 0.0f);
    }
    if (s < post_coupling_.size()) {
      std::fill(post_coupling_[s].begin(), post_coupling_[s].end(), 0.0f);
    }
    if (noise_rt_[s].dirty) {
      init_noise_runtime(s);
    }
    subnet_steps_[s] = 0u;
    reset_monitors(0u);
  }

  // Load explicit prehistory for subnet `si`.
  // `hist` layout: (t_hist, n_var, n_node, n_modes) contiguous float32, where
  //   n_var = hist_is_cvars_only ? hist_cvars.size() : n_svar.
  // When `classic_circular == false`: chronological [0..t_hist-1] where
  //   index `t_hist - 1` is historical step `sub_step` (most recent) and
  //   index `t_hist - 1 - d` is `sub_step - d`.
  // When `classic_circular == true`: classic TVB SparseHistory circular buffer
  //   where historical step `s` lives at slot `((s % t_hist) + t_hist) % t_hist`.
  // Each loaded sample `sub_step - d` is placed in C++ ring slot
  //   `(sub_step - 1 - d) & (H_cap - 1)` so tick `t_abs = abs_step` reads
  //   `idelay = d` from `(sub_step - 1 - d) & (H_cap - 1)` directly.
  void set_initial_history(int si, const float *hist, int t_hist,
                           bool hist_is_cvars_only, const float *current_state,
                           uint64_t abs_step, uint64_t stim_step_init,
                           bool classic_circular = false,
                           int hist_n_nodes_in = -1,
                           size_t hist_len = static_cast<size_t>(-1),
                           size_t current_state_len = static_cast<size_t>(-1)) {
    BusyGuard guard(busy_);
    if (terminal_error_ || has_stepped_ ||
        (t_abs_ != 0u && t_abs_ != abs_step)) {
      throw std::logic_error(
          "IrRunner::set_initial_history: requires t_abs == 0 and no terminal error (call reset() first)");
    }
    if (abs_step >= std::numeric_limits<uint64_t>::max() - 2u) {
      throw std::invalid_argument(
          "set_initial_history: abs_step near uint64_t::max");
    }
    check_subnet_idx(si, "set_initial_history");
    const size_t s = static_cast<size_t>(si);
    const CompiledSubnet &sn = net_->subnets[s];
    if (t_hist < 1) {
      throw std::invalid_argument("set_initial_history: t_hist must be >= 1");
    }
    if (current_state == nullptr) {
      throw std::invalid_argument(
          "set_initial_history: current_state must not be null");
    }
    if (current_state_len != static_cast<size_t>(-1) &&
        current_state_len != states_[s].size()) {
      throw std::invalid_argument(
          "set_initial_history: current_state buffer length mismatch");
    }
    if (!sn.hist_cvars.empty() && hist == nullptr) {
      throw std::invalid_argument("set_initial_history: hist must not be null");
    }
    const int n_nodes_in = (hist_n_nodes_in < 0) ? sn.hist_n_nodes : hist_n_nodes_in;
    const bool valid_nodes_in =
        (n_nodes_in == sn.hist_n_nodes) ||
        (sn.hist_space == SpaceKind::RoiPooled && n_nodes_in == sn.n_nodes);
    if (!valid_nodes_in) {
      throw std::invalid_argument(
          "set_initial_history: hist_n_nodes_in mismatch");
    }
    const size_t n_hc = sn.hist_cvars.size();
    const int n_var_in =
        hist_is_cvars_only ? static_cast<int>(n_hc) : sn.n_svar;
    const size_t in_node_modes =
        static_cast<size_t>(n_nodes_in) * static_cast<size_t>(sn.n_modes);
    const size_t t_stride = static_cast<size_t>(n_var_in) * in_node_modes;
    const size_t expected_hist_len =
        detail::checked_mul(static_cast<size_t>(t_hist), t_stride,
                            "set_initial_history: hist_len");
    if (hist_len != static_cast<size_t>(-1) && hist_len < expected_hist_len) {
      throw std::invalid_argument(
          "set_initial_history: hist buffer shorter than required shape");
    }
    const bool need_pool =
        (sn.hist_space == SpaceKind::RoiPooled &&
         n_nodes_in == sn.n_nodes && sn.n_nodes != sn.hist_n_nodes);

    std::copy(current_state, current_state + states_[s].size(),
              states_[s].begin());
    prefill_ring_from_state(s);

    const uint64_t sub_step = abs_step / static_cast<uint64_t>(sn.K);
    const uint64_t Hm1 = static_cast<uint64_t>(sn.H_cap - 1u);
    if (n_hc > 0u) {
      const size_t hist_node_modes =
          static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
      const int n_load = std::min<int>(t_hist, static_cast<int>(sn.H_cap));
      float *ring = hist_rings_[s].data();
      if (need_pool) {
        roi_tmp_buf_.resize(hist_node_modes);
      }

      const uint64_t th = static_cast<uint64_t>(t_hist);
      for (int d = 0; d < n_load; ++d) {
        int h_idx = 0;
        if (classic_circular) {
          const uint64_t r_sub = sub_step % th;
          const uint64_t r_d = static_cast<uint64_t>(d) % th;
          const uint64_t mod =
              (r_sub >= r_d) ? (r_sub - r_d) : (th - (r_d - r_sub));
          h_idx = static_cast<int>(mod);
        } else {
          h_idx = t_hist - 1 - d;
        }
        const uint32_t ring_slot = static_cast<uint32_t>(
            (sub_step - 1u - static_cast<uint64_t>(d)) & Hm1);
        const float *t_base = hist + static_cast<size_t>(h_idx) * t_stride;
        for (size_t c = 0; c < n_hc; ++c) {
          const int in_var =
              hist_is_cvars_only ? static_cast<int>(c) : sn.hist_cvars[c];
          const float *src_ptr =
              t_base + static_cast<size_t>(in_var) * in_node_modes;
          const float *write_ptr = src_ptr;
          if (need_pool) {
            pool_plane_to_roi(sn, src_ptr, roi_tmp_buf_.data());
            write_ptr = roi_tmp_buf_.data();
          }
          for (size_t nm = 0; nm < hist_node_modes; ++nm) {
            ring[(c * hist_node_modes + nm) * static_cast<size_t>(sn.H_cap) +
                 ring_slot] = write_ptr[nm];
          }
        }
      }
    }

    std::fill(coupling_[s].begin(), coupling_[s].end(), 0.0f);
    if (s < pre_step_coupling_.size()) {
      std::fill(pre_step_coupling_[s].begin(), pre_step_coupling_[s].end(), 0.0f);
    }
    if (s < post_coupling_.size()) {
      std::fill(post_coupling_[s].begin(), post_coupling_[s].end(), 0.0f);
    }
    if (noise_rt_[s].dirty) {
      init_noise_runtime(s);
    }
    if (t_abs_ == 0u && abs_step > 0u) {
      for (size_t k = 0; k < subnet_steps_.size(); ++k) {
        subnet_steps_[k] =
            abs_step / static_cast<uint64_t>(net_->subnets[k].K);
      }
    }
    t_abs_ = abs_step;
    stim_step_ = stim_step_init;
    subnet_steps_[s] = sub_step;
    reset_monitors(abs_step);
  }

  // Export the last `n_time` committed cvar-only samples in classic TVB
  // SparseHistory circular layout (n_time, n_hist_cvar, hist_n_nodes, n_modes),
  // where historical step `s` lives at slot `((s % n_time) + n_time) % n_time`.
  std::vector<float> export_classic_history(int si, int n_time) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("export_classic_history");
    check_subnet_idx(si, "export_classic_history");
    const size_t s = static_cast<size_t>(si);
    const CompiledSubnet &sn = net_->subnets[s];
    if (n_time < 1 || n_time > static_cast<int>(sn.H_cap)) {
      throw std::invalid_argument(
          "export_classic_history: n_time must be in [1, H_cap]");
    }
    const size_t n_hc = sn.hist_cvars.size();
    const size_t hist_node_modes =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t t_stride = n_hc * hist_node_modes;
    std::vector<float> out(static_cast<size_t>(n_time) * t_stride, 0.0f);
    if (n_hc == 0u) return out;

    const uint64_t cur_s = subnet_steps_[s];
    const uint64_t Hm1 = static_cast<uint64_t>(sn.H_cap - 1u);
    const float *ring = hist_rings_[s].data();

    for (int d = 0; d < n_time; ++d) {
      int64_t c_slot = (static_cast<int64_t>(cur_s) -
                        static_cast<int64_t>(d)) %
                       static_cast<int64_t>(n_time);
      if (c_slot < 0) c_slot += static_cast<int64_t>(n_time);
      const uint32_t ring_slot = static_cast<uint32_t>(
          (cur_s - 1u - static_cast<uint64_t>(d)) & Hm1);
      float *t_dst = out.data() + static_cast<size_t>(c_slot) * t_stride;
      for (size_t c = 0; c < n_hc; ++c) {
        float *dst_ptr = t_dst + c * hist_node_modes;
        for (size_t nm = 0; nm < hist_node_modes; ++nm) {
          dst_ptr[nm] =
              ring[(c * hist_node_modes + nm) * static_cast<size_t>(sn.H_cap) +
                   ring_slot];
        }
      }
    }
    return out;
  }

  void set_monitor_classic_stock(int mi, const float *stock, size_t len,
                                 uint64_t m_step) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_monitor_classic_stock");
    check_monitor_idx(mi, "set_monitor_classic_stock");
    auto *wm = std::get_if<WindowAvgMon>(&mon_engines_[static_cast<size_t>(mi)]);
    if (wm == nullptr) {
      throw std::invalid_argument(
          "set_monitor_classic_stock: monitor does not use ClassicZeroInitWindow");
    }
    wm->set_classic_stock(stock, len, m_step);
  }

  std::vector<float> export_monitor_classic_stock(int mi) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("export_monitor_classic_stock");
    check_monitor_idx(mi, "export_monitor_classic_stock");
    const auto *wm =
        std::get_if<WindowAvgMon>(&mon_engines_[static_cast<size_t>(mi)]);
    if (wm == nullptr) {
      return {};
    }
    return wm->export_classic_stock();
  }

  void set_monitor_window_state(int mon_idx, const WindowAvgState &st) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_monitor_window_state");
    check_monitor_idx(mon_idx, "set_monitor_window_state");
    auto *wm =
        std::get_if<WindowAvgMon>(&mon_engines_[static_cast<size_t>(mon_idx)]);
    if (wm == nullptr) {
      throw std::invalid_argument(
          "IrRunner::set_monitor_window_state: monitor is not a WindowAvgMon");
    }
    const CompiledMonitor &cm =
        plan_->monitors[static_cast<size_t>(mon_idx)];
    if (cm.sample_mode != SampleMode::WindowAverage) {
      throw std::invalid_argument(
          "IrRunner::set_monitor_window_state: monitor does not use WindowAverage");
    }
    if (st.accum_count < 0 || st.accum_count >= cm.istep) {
      throw std::invalid_argument(
          "IrRunner::set_monitor_window_state: accum_count out of range");
    }
    wm->set_window_state(st);
  }

  WindowAvgState export_monitor_window_state(int mon_idx) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("export_monitor_window_state");
    check_monitor_idx(mon_idx, "export_monitor_window_state");
    const auto *wm =
        std::get_if<WindowAvgMon>(&mon_engines_[static_cast<size_t>(mon_idx)]);
    if (wm == nullptr) {
      throw std::invalid_argument(
          "IrRunner::export_monitor_window_state: monitor is not a WindowAvgMon");
    }
    return wm->export_window_state();
  }

  int steps_to_next_emit() const {
    BusyGuard guard(busy_);
    require_not_terminal_error("steps_to_next_emit");
    if (mon_engines_.empty()) {
      return 1;
    }
    const uint64_t next_tick_1based = t_abs_ + 1u;
    int min_steps = std::numeric_limits<int>::max();
    for (size_t mi = 0; mi < mon_engines_.size(); ++mi) {
      const int s = runner_detail::monitor_steps_to_next_emit(
          mon_engines_[mi], plan_->monitors[mi], next_tick_1based);
      if (s < min_steps) {
        min_steps = s;
      }
    }
    return std::max(1, min_steps);
  }

  void set_monitor_bold_state(size_t mon_idx, const double *hrf_stock,
                              size_t hrf_len, const double *interim_stock,
                              size_t interim_len, uint64_t m_step,
                              int interim_count = -1) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_monitor_bold_state");
    if (mon_idx >= mon_engines_.size()) {
      throw std::out_of_range(
          "IrRunner::set_monitor_bold_state: monitor index out of range");
    }
    auto *bm = std::get_if<HrfBoldMon>(&mon_engines_[mon_idx]);
    if (bm == nullptr) {
      throw std::invalid_argument(
          "IrRunner::set_monitor_bold_state: monitor is not Bold/BoldRegionROI");
    }
    bm->set_bold_state(hrf_stock, hrf_len, interim_stock, interim_len, m_step,
                       interim_count);
  }

  void set_monitor_bold_state(size_t mon_idx, const float *hrf_stock,
                              size_t hrf_len, const float *interim_stock,
                              size_t interim_len, uint64_t m_step,
                              int interim_count = -1) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_monitor_bold_state");
    if (mon_idx >= mon_engines_.size()) {
      throw std::out_of_range(
          "IrRunner::set_monitor_bold_state: monitor index out of range");
    }
    auto *bm = std::get_if<HrfBoldMon>(&mon_engines_[mon_idx]);
    if (bm == nullptr) {
      throw std::invalid_argument(
          "IrRunner::set_monitor_bold_state: monitor is not Bold/BoldRegionROI");
    }
    bm->set_bold_state(hrf_stock, hrf_len, interim_stock, interim_len, m_step,
                       interim_count);
  }

  BoldMonitorState export_monitor_bold_state(size_t mon_idx) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("export_monitor_bold_state");
    if (mon_idx >= mon_engines_.size()) {
      throw std::out_of_range(
          "IrRunner::export_monitor_bold_state: monitor index out of range");
    }
    const auto *bm = std::get_if<HrfBoldMon>(&mon_engines_[mon_idx]);
    if (bm == nullptr) {
      throw std::invalid_argument(
          "IrRunner::export_monitor_bold_state: monitor is not Bold/BoldRegionROI");
    }
    const CompiledMonitor &cm = plan_->monitors[mon_idx];
    BoldMonitorState out;
    out.hrf_stock = bm->export_bold_stock();
    out.interim_stock = bm->export_interim_stock();
    out.m_step = bm->step();
    out.interim_count = bm->interim_count();
    out.hrf_len = static_cast<int>(cm.hrf_kernel.size());
    out.interim_istep = cm.interim_istep;
    out.n_voi = cm.n_voi;
    out.src_n_nodes = cm.src_n_nodes;
    out.n_modes = cm.n_out_modes;
    return out;
  }

  void set_monitor_projection_state(
      size_t mon_idx, const double *accum, size_t accum_len, int accum_count,
      uint64_t m_step, const tvb::NumPyMT19937State *mt_state = nullptr,
      const double *ou_eta = nullptr, size_t ou_eta_len = 0u,
      std::optional<uint64_t> philox_step = std::nullopt) {
    BusyGuard guard(busy_);
    require_not_terminal_error("set_monitor_projection_state");
    if (mon_idx >= mon_engines_.size()) {
      throw std::out_of_range(
          "IrRunner::set_monitor_projection_state: monitor index out of range");
    }
    auto *pm = std::get_if<ProjectionMon>(&mon_engines_[mon_idx]);
    if (pm == nullptr) {
      throw std::invalid_argument(
          "IrRunner::set_monitor_projection_state: monitor is not Projection/EEG/MEG/iEEG");
    }
    if (mt_state != nullptr && !detail::is_valid_mt_state(*mt_state)) {
      throw std::invalid_argument(
          "IrRunner::set_monitor_projection_state: invalid NumPyMT19937State");
    }
    pm->set_projection_state(accum, accum_len, accum_count, m_step, mt_state,
                             ou_eta, ou_eta_len);
    if (philox_step.has_value()) {
      pm->philox_step = *philox_step;
    }
  }

  ProjectionMonitorState export_monitor_projection_state(size_t mon_idx) const {
    BusyGuard guard(busy_);
    require_not_terminal_error("export_monitor_projection_state");
    if (mon_idx >= mon_engines_.size()) {
      throw std::out_of_range(
          "IrRunner::export_monitor_projection_state: monitor index out of range");
    }
    const auto *pm = std::get_if<ProjectionMon>(&mon_engines_[mon_idx]);
    if (pm == nullptr) {
      throw std::invalid_argument(
          "IrRunner::export_monitor_projection_state: monitor is not Projection/EEG/MEG/iEEG");
    }
    const CompiledMonitor &cm = plan_->monitors[mon_idx];
    ProjectionMonitorState out;
    out.accum = pm->export_accum();
    out.accum_count = pm->accum_count;
    out.m_step = pm->m_step;
    out.has_mt = pm->has_obsnoise && (pm->obs_rng_kind == RngKind::NumPyMT19937);
    if (out.has_mt) {
      out.mt_state = pm->get_mt_state();
    }
    out.philox_step = pm->philox_step;
    out.ou_eta = pm->export_ou_eta();
    out.n_voi = cm.n_voi;
    out.n_sensors = cm.n_sensors;
    return out;
  }

  int advance(
      int n_steps,
      const std::function<bool(int, int, uint64_t)> &progress_cb = nullptr) {
    BusyGuard guard(busy_);
    require_not_terminal_error("advance");
    return advance_unlocked(n_steps, progress_cb);
  }

  std::vector<DrainOutput> drain() {
    BusyGuard guard(busy_);
    return drain_unlocked();
  }

  void finalize_partial_tails() {
    BusyGuard guard(busy_);
    require_not_terminal_error("finalize_partial_tails");
    pending_tail_flush_ = true;
  }

  std::vector<DrainOutput> run(int n_steps) {
    BusyGuard guard(busy_);
    require_not_terminal_error("run");
    const int done = advance_unlocked(n_steps, nullptr);
    if (done > 0 && done == n_steps) {
      pending_tail_flush_ = true;
    }
    return drain_unlocked();
  }

  IrCheckpoint snapshot() const {
    BusyGuard guard(busy_);
    require_not_terminal_error("snapshot");
    IrCheckpoint ckpt;
    ckpt.format_version = IrCheckpoint::kFormatVersion;
    ckpt.ir_version = net_->ir_version;
    ckpt.network_hash = net_->network_hash;
    ckpt.plan_hash = plan_->plan_hash;
    ckpt.t_abs = t_abs_;
    ckpt.stim_step = stim_step_;
    ckpt.subnet_kernel_fingerprints = net_->subnet_kernel_fingerprints;
    ckpt.states = states_;
    ckpt.hist_rings = hist_rings_;
    ckpt.subnet_steps = subnet_steps_;

    const size_t n_sn = net_->subnets.size();
    ckpt.subnet_noises.resize(n_sn);
    for (size_t s = 0; s < n_sn; ++s) {
      auto &dst = ckpt.subnet_noises[s];
      dst.has_noise_rt = noise_rt_[s].active;
      if (noise_rt_[s].active) {
        dst.mt_state = noise_rt_[s].mt.get_state();
        dst.ou_eta = noise_rt_[s].ou_eta;
      }
    }

    const size_t n_mon = mon_engines_.size();
    ckpt.monitor_blobs.resize(n_mon);
    for (size_t m = 0; m < n_mon; ++m) {
      ckpt.monitor_blobs[m] = monitor_engine_to_bytes(mon_engines_[m]);
    }
    ckpt.monitor_outputs = mon_outputs_;
    return ckpt;
  }

  // Validates the entire checkpoint (including deserializing every MonitorEngine
  // and staging undrained monitor outputs) before mutating any member of IrRunner.
  void restore(const IrCheckpoint &ckpt) {
    BusyGuard guard(busy_);
    if (ckpt.format_version != IrCheckpoint::kFormatVersion) {
      throw std::invalid_argument("IrRunner::restore: unsupported format_version");
    }
    if (ckpt.ir_version != net_->ir_version) {
      throw std::invalid_argument("IrRunner::restore: ir_version mismatch");
    }
    if (ckpt.network_hash != net_->network_hash) {
      throw std::invalid_argument("IrRunner::restore: network_hash mismatch");
    }
    if (ckpt.plan_hash != plan_->plan_hash) {
      throw std::invalid_argument("IrRunner::restore: plan_hash mismatch");
    }
    if (ckpt.t_abs >= std::numeric_limits<uint64_t>::max() - 2u) {
      throw std::invalid_argument(
          "IrRunner::restore: ckpt.t_abs near uint64_t::max");
    }
    if (ckpt.subnet_kernel_fingerprints != net_->subnet_kernel_fingerprints) {
      throw std::invalid_argument(
          "IrRunner::restore: subnet_kernel_fingerprints mismatch");
    }
    const size_t n_sn = net_->subnets.size();
    if (ckpt.states.size() != n_sn || ckpt.hist_rings.size() != n_sn ||
        ckpt.subnet_steps.size() != n_sn ||
        ckpt.subnet_noises.size() != n_sn) {
      throw std::invalid_argument("IrRunner::restore: subnet count mismatch");
    }
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net_->subnets[s];
      const uint64_t expected_sub_step =
          ckpt.t_abs / static_cast<uint64_t>(sn.K);
      if (ckpt.subnet_steps[s] != expected_sub_step) {
        throw std::invalid_argument(
            "IrRunner::restore: subnet_step inconsistent with t_abs and cadence K");
      }
      if (ckpt.states[s].size() != states_[s].size()) {
        throw std::invalid_argument("IrRunner::restore: state size mismatch");
      }
      if (ckpt.hist_rings[s].size() != hist_rings_[s].size()) {
        throw std::invalid_argument("IrRunner::restore: hist_ring size mismatch");
      }
      const auto &snz = ckpt.subnet_noises[s];
      if (snz.has_noise_rt != noise_rt_[s].active) {
        throw std::invalid_argument(
            "IrRunner::restore: subnet noise runtime flag mismatch");
      }
      if (snz.has_noise_rt) {
        if (!detail::is_valid_mt_state(snz.mt_state)) {
          throw std::invalid_argument(
              "IrRunner::restore: invalid subnet NumPyMT19937State");
        }
        if (snz.ou_eta.size() != noise_rt_[s].ou_eta.size()) {
          throw std::invalid_argument(
              "IrRunner::restore: subnet ou_eta size mismatch");
        }
        for (double e : snz.ou_eta) {
          if (!std::isfinite(e)) {
            throw std::invalid_argument(
                "IrRunner::restore: nonfinite subnet ou_eta");
          }
        }
      }
    }

    const size_t n_mon = mon_engines_.size();
    if (ckpt.monitor_blobs.size() != n_mon) {
      throw std::invalid_argument("IrRunner::restore: monitor count mismatch");
    }
    std::vector<MonitorEngine> loaded_mons;
    loaded_mons.reserve(n_mon);
    for (size_t m = 0; m < n_mon; ++m) {
      const CompiledMonitor &cm = plan_->monitors[m];
      const auto &blob = ckpt.monitor_blobs[m];
      MonitorEngine eng = monitor_engine_from_bytes(
          cm, blob.empty() ? nullptr : blob.data(), blob.size());
      const uint64_t expected_m_step =
          ckpt.t_abs / static_cast<uint64_t>(cm.cadence_K);
      if (monitor_engine_m_step(eng) != expected_m_step) {
        throw std::invalid_argument(
            "IrRunner::restore: monitor m_step inconsistent with t_abs and cadence K");
      }
      if (const auto *wm = std::get_if<WindowAvgMon>(&eng)) {
        if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
          if (wm->accum_count != 0) {
            throw std::invalid_argument(
                "IrRunner::restore: ClassicZeroInitWindow accum_count must be 0");
          }
        } else if (wm->accum_count < 0 || wm->accum_count >= cm.istep) {
          throw std::invalid_argument(
              "IrRunner::restore: WindowAvgMon accum_count out of range");
        }
      } else if (const auto *pm = std::get_if<ProjectionMon>(&eng)) {
        if (pm->accum_count < 0 || pm->accum_count >= cm.istep) {
          throw std::invalid_argument(
              "IrRunner::restore: ProjectionMon accum_count out of range");
        }
        if (pm->has_obsnoise && pm->obs_rng_kind == RngKind::NumPyMT19937 &&
            !detail::is_valid_mt_state(pm->get_mt_state())) {
          throw std::invalid_argument(
              "IrRunner::restore: invalid ProjectionMon NumPyMT19937State");
        }
      } else if (const auto *bm = std::get_if<BwMon>(&eng)) {
        if (cm.bw_drive_steps > 0 &&
            bm->closed_10ms >
                bm->m_step / static_cast<uint64_t>(cm.bw_drive_steps)) {
          throw std::invalid_argument(
              "IrRunner::restore: BwMon closed_10ms exceeds elapsed drive windows");
        }
      }
      loaded_mons.push_back(std::move(eng));
    }

    if (ckpt.monitor_outputs.size() != n_mon) {
      throw std::invalid_argument(
          "IrRunner::restore: monitor_outputs count mismatch");
    }
    std::vector<DrainOutput> loaded_outputs(n_mon);
    for (size_t m = 0; m < n_mon; ++m) {
      const CompiledMonitor &cm = plan_->monitors[m];
      const DrainOutput &src_mo = ckpt.monitor_outputs[m];
      if (src_mo.n_emit < 0 || src_mo.n_voi != cm.n_voi ||
          src_mo.n_space != cm.n_space || src_mo.n_modes != cm.n_out_modes) {
        throw std::invalid_argument(
            "IrRunner::restore: monitor_outputs shape mismatch");
      }
      if (src_mo.times.size() != static_cast<size_t>(src_mo.n_emit)) {
        throw std::invalid_argument(
            "IrRunner::restore: monitor_outputs times length mismatch");
      }
      const size_t sample_elems = detail::checked_mul(
          detail::checked_mul(static_cast<size_t>(cm.n_voi),
                              static_cast<size_t>(cm.n_space),
                              "IrRunner::restore: mon_out sample_elems"),
          static_cast<size_t>(cm.n_out_modes),
          "IrRunner::restore: mon_out sample_elems");
      const size_t expected_data = detail::checked_mul(
          static_cast<size_t>(src_mo.n_emit), sample_elems,
          "IrRunner::restore: mon_out data size");
      if (src_mo.data.size() != expected_data) {
        throw std::invalid_argument(
            "IrRunner::restore: monitor_outputs data length mismatch");
      }
      loaded_outputs[m] = src_mo;
    }

    // Stage all allocations before mutating any member (atomic commit).
    auto next_states = ckpt.states;
    auto next_hist_rings = ckpt.hist_rings;
    auto next_subnet_steps = ckpt.subnet_steps;
    std::vector<std::vector<double>> next_ou_etas(n_sn);
    for (size_t s = 0; s < n_sn; ++s) {
      if (noise_rt_[s].active) {
        next_ou_etas[s] = ckpt.subnet_noises[s].ou_eta;
      }
    }

    // All validation and allocations passed; commit non-throwingly.
    t_abs_ = ckpt.t_abs;
    stim_step_ = ckpt.stim_step;
    states_ = std::move(next_states);
    hist_rings_ = std::move(next_hist_rings);
    subnet_steps_ = std::move(next_subnet_steps);
    for (size_t s = 0; s < n_sn; ++s) {
      if (noise_rt_[s].active) {
        noise_rt_[s].mt.set_state(ckpt.subnet_noises[s].mt_state);
        noise_rt_[s].ou_eta = std::move(next_ou_etas[s]);
        noise_rt_[s].dirty = true;
      }
    }
    mon_engines_ = std::move(loaded_mons);
    mon_outputs_ = std::move(loaded_outputs);
    for (auto &cvec : coupling_) std::fill(cvec.begin(), cvec.end(), 0.0f);
    for (auto &cvec : pre_step_coupling_) std::fill(cvec.begin(), cvec.end(), 0.0f);
    for (auto &cvec : post_coupling_) std::fill(cvec.begin(), cvec.end(), 0.0f);
    terminal_error_ = false;
    has_stepped_ = true;
    pending_tail_flush_ = false;
  }

  // Validates and restores all neural state from `ckpt` WITHOUT requiring
  // `ckpt.plan_hash == plan_->plan_hash`, then resets all current monitor
  // engines cleanly (re-aligning each monitor's `m_step` to `t_abs / cadence_K`
  // and clearing monitor output buffers).
  void restore_neural(const IrCheckpoint &ckpt) {
    BusyGuard guard(busy_);
    if (ckpt.format_version != IrCheckpoint::kFormatVersion) {
      throw std::invalid_argument(
          "IrRunner::restore_neural: unsupported format_version");
    }
    if (ckpt.ir_version != net_->ir_version) {
      throw std::invalid_argument(
          "IrRunner::restore_neural: ir_version mismatch");
    }
    if (ckpt.network_hash != net_->network_hash) {
      throw std::invalid_argument(
          "IrRunner::restore_neural: network_hash mismatch");
    }
    if (ckpt.t_abs >= std::numeric_limits<uint64_t>::max() - 2u) {
      throw std::invalid_argument(
          "IrRunner::restore_neural: ckpt.t_abs near uint64_t::max");
    }
    if (ckpt.subnet_kernel_fingerprints != net_->subnet_kernel_fingerprints) {
      throw std::invalid_argument(
          "IrRunner::restore_neural: subnet_kernel_fingerprints mismatch");
    }
    const size_t n_sn = net_->subnets.size();
    if (ckpt.states.size() != n_sn || ckpt.hist_rings.size() != n_sn ||
        ckpt.subnet_steps.size() != n_sn ||
        ckpt.subnet_noises.size() != n_sn) {
      throw std::invalid_argument(
          "IrRunner::restore_neural: subnet count mismatch");
    }
    for (size_t s = 0; s < n_sn; ++s) {
      const CompiledSubnet &sn = net_->subnets[s];
      const uint64_t expected_sub_step =
          ckpt.t_abs / static_cast<uint64_t>(sn.K);
      if (ckpt.subnet_steps[s] != expected_sub_step) {
        throw std::invalid_argument(
            "IrRunner::restore_neural: subnet_step inconsistent with t_abs and cadence K");
      }
      if (ckpt.states[s].size() != states_[s].size()) {
        throw std::invalid_argument(
            "IrRunner::restore_neural: state size mismatch");
      }
      if (ckpt.hist_rings[s].size() != hist_rings_[s].size()) {
        throw std::invalid_argument(
            "IrRunner::restore_neural: hist_ring size mismatch");
      }
      const auto &snz = ckpt.subnet_noises[s];
      if (snz.has_noise_rt != noise_rt_[s].active) {
        throw std::invalid_argument(
            "IrRunner::restore_neural: subnet noise runtime flag mismatch");
      }
      if (snz.has_noise_rt) {
        if (!detail::is_valid_mt_state(snz.mt_state)) {
          throw std::invalid_argument(
              "IrRunner::restore_neural: invalid subnet NumPyMT19937State");
        }
        if (snz.ou_eta.size() != noise_rt_[s].ou_eta.size()) {
          throw std::invalid_argument(
              "IrRunner::restore_neural: subnet ou_eta size mismatch");
        }
        for (double e : snz.ou_eta) {
          if (!std::isfinite(e)) {
            throw std::invalid_argument(
                "IrRunner::restore_neural: nonfinite subnet ou_eta");
          }
        }
      }
    }

    // Stage all allocations before mutating any member (atomic commit).
    auto next_states = ckpt.states;
    auto next_hist_rings = ckpt.hist_rings;
    auto next_subnet_steps = ckpt.subnet_steps;
    std::vector<std::vector<double>> next_ou_etas(n_sn);
    for (size_t s = 0; s < n_sn; ++s) {
      if (noise_rt_[s].active) {
        next_ou_etas[s] = ckpt.subnet_noises[s].ou_eta;
      }
    }
    const size_t n_mon = plan_->monitors.size();
    std::vector<MonitorEngine> next_mons(n_mon);
    std::vector<DrainOutput> next_outputs(n_mon);
    for (size_t m = 0; m < n_mon; ++m) {
      const CompiledMonitor &cm = plan_->monitors[m];
      const uint64_t init_step =
          ckpt.t_abs / static_cast<uint64_t>(cm.cadence_K);
      reset_monitor_engine(next_mons[m], cm, init_step);
      next_outputs[m] = init_drain_output(cm);
    }

    // All validation and allocations passed; commit non-throwingly.
    t_abs_ = ckpt.t_abs;
    stim_step_ = ckpt.stim_step;
    states_ = std::move(next_states);
    hist_rings_ = std::move(next_hist_rings);
    subnet_steps_ = std::move(next_subnet_steps);
    for (size_t s = 0; s < n_sn; ++s) {
      if (noise_rt_[s].active) {
        noise_rt_[s].mt.set_state(ckpt.subnet_noises[s].mt_state);
        noise_rt_[s].ou_eta = std::move(next_ou_etas[s]);
        noise_rt_[s].dirty = true;
      }
    }
    mon_engines_ = std::move(next_mons);
    mon_outputs_ = std::move(next_outputs);
    for (auto &cvec : coupling_) std::fill(cvec.begin(), cvec.end(), 0.0f);
    for (auto &cvec : pre_step_coupling_) std::fill(cvec.begin(), cvec.end(), 0.0f);
    for (auto &cvec : post_coupling_) std::fill(cvec.begin(), cvec.end(), 0.0f);
    terminal_error_ = false;
    has_stepped_ = true;
    pending_tail_flush_ = false;
  }

 private:
  void require_not_terminal_error(const char *ctx) const {
    if (terminal_error_) {
      throw std::runtime_error(
          std::string("IrRunner::") + ctx +
          ": runner is in a terminal failure state after an aborted step");
    }
  }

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
      const std::function<bool(int, int, uint64_t)> &progress_cb) {
    if (n_steps < 0) {
      throw std::invalid_argument("IrRunner::advance: n_steps must be >= 0");
    }
    if (n_steps > 0) {
      pending_tail_flush_ = false;
    }
    for (int step = 0; step < n_steps; ++step) {
      try {
        if (net_->coupling_schedule == CouplingStageMode::OncePerStep) {
          step_once_per_step();
        } else {
          step_per_stage();
        }
        step_monitors();
      } catch (...) {
        terminal_error_ = true;
        throw;
      }
      ++t_abs_;
      ++stim_step_;
      has_stepped_ = true;
      if (progress_cb && !progress_cb(step + 1, n_steps, t_abs_)) {
        return step + 1;
      }
    }
    return n_steps;
  }

  std::vector<DrainOutput> drain_unlocked() {
    std::vector<DrainOutput> out = std::move(mon_outputs_);
    reset_drain_buffers();
    if (pending_tail_flush_) {
      pending_tail_flush_ = false;
      for (size_t mi = 0; mi < mon_engines_.size(); ++mi) {
        const CompiledMonitor &cm = plan_->monitors[mi];
        if (cm.flush_partial_tail) {
          finalize_monitor_engine(mon_engines_[mi], cm, out[mi]);
        }
      }
    }
    return out;
  }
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

  void check_subnet_idx(int si, const char *ctx) const {
    if (si < 0 || static_cast<size_t>(si) >= net_->subnets.size()) {
      throw std::out_of_range(std::string("IrRunner::") + ctx +
                              ": subnet index out of range");
    }
  }

  void check_monitor_idx(int mi, const char *ctx) const {
    if (mi < 0 || static_cast<size_t>(mi) >= mon_engines_.size()) {
      throw std::out_of_range(std::string("IrRunner::") + ctx +
                              ": monitor index out of range");
    }
  }

  void init_noise_runtime(size_t s) {
    const CompiledSubnet &sn = net_->subnets[s];
    SubnetNoiseRuntime &rt = noise_rt_[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t state_sz = static_cast<size_t>(sn.n_svar) * node_modes;

    rt.active = detail::is_stochastic_integrator(sn.integrator) &&
                sn.noise.kind != NoiseKind::None &&
                sn.noise.rng_kind != RngKind::None;
    rt.dirty = false;
    rt.ou_eta.clear();
    rt.E = 0.0;
    rt.sqrt_1_E2 = 0.0;
    rt.dt_sqrt_lambda = 0.0;
    rt.sqrt_dt = 0.0;

    if (!rt.active) {
      noise_buf_[s].clear();
      return;
    }

    noise_buf_[s].assign(state_sz, 0.0f);
    if (sn.noise.rng_kind == RngKind::NumPyMT19937) {
      if (sn.noise.has_mt_state) {
        rt.mt.set_state(sn.noise.mt_state);
      } else {
        rt.mt.seed(static_cast<uint32_t>(sn.noise.seed));
      }
    }

    if (sn.noise.ntau > 0.0) {
      rt.E = std::exp(-sn.dt / sn.noise.ntau);
      rt.sqrt_1_E2 = std::sqrt(std::max(0.0, 1.0 - rt.E * rt.E));
      rt.dt_sqrt_lambda = sn.dt * std::sqrt(1.0 / sn.noise.ntau);
      const size_t int_elems = static_cast<size_t>(sn.n_int_svar) * node_modes;
      rt.ou_eta.resize(int_elems, 0.0);
      if (!sn.noise.init_eta.empty()) {
        rt.ou_eta = sn.noise.init_eta;
      } else if (int_elems > 0u) {
        if (sn.noise.rng_kind == RngKind::NumPyMT19937) {
          rt.mt.fill_normals_f64(rt.ou_eta.data(), int_elems);
        } else if (sn.noise.rng_kind == RngKind::Philox4x32) {
          size_t k = 0u;
          while (k < int_elems) {
            const auto z = tvb::philox4x32_subnet_normals(
                sn.noise.seed, 0u, static_cast<uint32_t>(s), ~uint64_t{0},
                static_cast<uint32_t>(k >> 2));
            for (int q = 0; q < 4 && k < int_elems; ++q, ++k) {
              rt.ou_eta[k] = static_cast<double>(z[static_cast<size_t>(q)]);
            }
          }
        }
      }
    } else {
      rt.sqrt_dt = std::sqrt(sn.dt);
    }
  }

  void generate_subnet_noise(size_t s, const float *x_cur,
                             uint64_t subnet_local_step) {
    const CompiledSubnet &sn = net_->subnets[s];
    SubnetNoiseRuntime &rt = noise_rt_[s];
    if (!rt.active) return;

    rt.dirty = true;
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    float *out = noise_buf_[s].data();
    const bool coloured = (sn.noise.ntau > 0.0);
    const bool is_mul = (sn.noise.kind == NoiseKind::Multiplicative);
    const bool use_mt = (sn.noise.rng_kind == RngKind::NumPyMT19937);

    std::array<float, 4> philox_quad{};
    size_t elem_idx = 0u;

    for (int sv = 0; sv < sn.n_svar; ++sv) {
      const size_t sv_base = static_cast<size_t>(sv) * node_modes;
      if (sn.state_variable_mask[static_cast<size_t>(sv)] == 0u) {
        std::fill_n(out + sv_base, node_modes, 0.0f);
        continue;
      }
      for (int node = 0; node < sn.n_nodes; ++node) {
        for (int mode = 0; mode < sn.n_modes; ++mode) {
          const size_t flat_idx =
              sv_base +
              static_cast<size_t>(node) * static_cast<size_t>(sn.n_modes) +
              static_cast<size_t>(mode);
          double z = 0.0;
          if (use_mt) {
            z = rt.mt.next_gauss();
          } else {
            if ((elem_idx & 3u) == 0u) {
              philox_quad = tvb::philox4x32_subnet_normals(
                  sn.noise.seed, 0u, static_cast<uint32_t>(s),
                  subnet_local_step, static_cast<uint32_t>(elem_idx >> 2));
            }
            z = static_cast<double>(philox_quad[elem_idx & 3u]);
          }

          double dw = 0.0;
          if (coloured) {
            const double eta = rt.ou_eta[elem_idx] * rt.E + rt.sqrt_1_E2 * z;
            rt.ou_eta[elem_idx] = eta;
            dw = rt.dt_sqrt_lambda * eta;
          } else {
            dw = rt.sqrt_dt * z;
          }

          double g =
              std::sqrt(2.0 * static_cast<double>(sn.noise.nsig_full[flat_idx]));
          if (is_mul) {
            g *= eval_equation(sn.noise.mul_equation,
                               static_cast<double>(x_cur[flat_idx]));
          }
          out[flat_idx] = static_cast<float>(g * dw);
          ++elem_idx;
        }
      }
    }
  }

  void init_monitors() {
    const size_t n_mon = plan_->monitors.size();
    mon_engines_.clear();
    mon_engines_.reserve(n_mon);
    has_pre_step_afferent_mon_ = false;
    has_post_step_afferent_mon_ = false;
    for (size_t m = 0; m < n_mon; ++m) {
      const CompiledMonitor &cm = plan_->monitors[m];
      mon_engines_.push_back(make_monitor_engine(cm));
      if (detail::is_afferent_monitor(cm.kind)) {
        if (cm.post_step) {
          has_post_step_afferent_mon_ = true;
        } else {
          has_pre_step_afferent_mon_ = true;
        }
      }
    }
    const size_t n_sn = net_->subnets.size();
    if (has_pre_step_afferent_mon_) {
      pre_step_coupling_.resize(n_sn);
      for (size_t s = 0; s < n_sn; ++s) {
        pre_step_coupling_[s].assign(coupling_[s].size(), 0.0f);
      }
    } else {
      pre_step_coupling_.clear();
    }
    if (has_post_step_afferent_mon_) {
      post_coupling_.resize(n_sn);
      for (size_t s = 0; s < n_sn; ++s) {
        post_coupling_[s].assign(coupling_[s].size(), 0.0f);
      }
    } else {
      post_coupling_.clear();
    }
    reset_drain_buffers();
  }

  void reset_monitors(uint64_t abs_step) {
    for (size_t m = 0; m < mon_engines_.size(); ++m) {
      const CompiledMonitor &cm = plan_->monitors[m];
      const uint64_t init_step =
          abs_step / static_cast<uint64_t>(cm.cadence_K);
      reset_monitor_engine(mon_engines_[m], cm, init_step);
    }
    reset_drain_buffers();
  }

  void reset_drain_buffers() {
    const size_t n_mon = plan_->monitors.size();
    mon_outputs_.clear();
    mon_outputs_.resize(n_mon);
    for (size_t m = 0; m < n_mon; ++m) {
      mon_outputs_[m] = init_drain_output(plan_->monitors[m]);
    }
  }

  // Pool a single (n_nodes, n_modes) state plane to (n_rois, n_modes) using
  // sn.region_mapping and sn.inv_roi_counts (matching ReferenceBackend.surface_state_to_rois).
  void pool_plane_to_roi(const CompiledSubnet &sn, const float *plane,
                         float *roi_out) const {
    const int n_rois = sn.n_rois;
    const int n_nodes = sn.n_nodes;
    const int n_modes = sn.n_modes;
    const size_t roi_modes =
        static_cast<size_t>(n_rois) * static_cast<size_t>(n_modes);
    roi_acc_buf_.assign(roi_modes, 0.0);
    for (int v = 0; v < n_nodes; ++v) {
      const int r = sn.region_mapping[static_cast<size_t>(v)];
      const float *src_row =
          plane + static_cast<size_t>(v) * static_cast<size_t>(n_modes);
      double *dst_row =
          roi_acc_buf_.data() +
          static_cast<size_t>(r) * static_cast<size_t>(n_modes);
      for (int m = 0; m < n_modes; ++m) {
        dst_row[m] += static_cast<double>(src_row[m]);
      }
    }
    for (int r = 0; r < n_rois; ++r) {
      const double inv =
          static_cast<double>(sn.inv_roi_counts[static_cast<size_t>(r)]);
      const double *src_row =
          roi_acc_buf_.data() +
          static_cast<size_t>(r) * static_cast<size_t>(n_modes);
      float *dst_row =
          roi_out + static_cast<size_t>(r) * static_cast<size_t>(n_modes);
      for (int m = 0; m < n_modes; ++m) {
        dst_row[m] = static_cast<float>(src_row[m] * inv);
      }
    }
  }

  void pool_svar_to_roi(size_t s, const float *x_ptr, int sv,
                        float *roi_out) const {
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    pool_plane_to_roi(sn, x_ptr + static_cast<size_t>(sv) * node_modes, roi_out);
  }

  void prefill_ring_from_state(size_t s) {
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t n_hc = sn.hist_cvars.size();
    if (n_hc == 0u) return;
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t hist_node_modes =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const float *x = states_[s].data();
    float *ring = hist_rings_[s].data();
    const bool pool_roi = (sn.hist_space == SpaceKind::RoiPooled);
    if (pool_roi) {
      roi_tmp_buf_.resize(hist_node_modes);
    }
    for (size_t c = 0; c < n_hc; ++c) {
      const int sv = sn.hist_cvars[c];
      const float *src = nullptr;
      if (pool_roi) {
        pool_svar_to_roi(s, x, sv, roi_tmp_buf_.data());
        src = roi_tmp_buf_.data();
      } else {
        src = x + static_cast<size_t>(sv) * node_modes;
      }
      for (size_t nm = 0; nm < hist_node_modes; ++nm) {
        float *dst =
            ring + (c * hist_node_modes + nm) * static_cast<size_t>(sn.H_cap);
        std::fill_n(dst, sn.H_cap, src[nm]);
      }
    }
  }

  void push_state_to_ring(size_t s, uint32_t slot) {
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t n_hc = sn.hist_cvars.size();
    if (n_hc == 0u) return;
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t hist_node_modes =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const float *x = states_[s].data();
    float *ring = hist_rings_[s].data();
    const bool pool_roi = (sn.hist_space == SpaceKind::RoiPooled);
    if (pool_roi) {
      roi_tmp_buf_.resize(hist_node_modes);
    }
    for (size_t c = 0; c < n_hc; ++c) {
      const int sv = sn.hist_cvars[c];
      const float *src = nullptr;
      if (pool_roi) {
        pool_svar_to_roi(s, x, sv, roi_tmp_buf_.data());
        src = roi_tmp_buf_.data();
      } else {
        src = x + static_cast<size_t>(sv) * node_modes;
      }
      for (size_t nm = 0; nm < hist_node_modes; ++nm) {
        ring[(c * hist_node_modes + nm) * static_cast<size_t>(sn.H_cap) + slot] =
            src[nm];
      }
    }
  }

  void apply_constraints(size_t s, float *target) const {
    const CompiledSubnet &sn = net_->subnets[s];
    if (sn.custom_kernel == nullptr) {
      tvb::clamp_dispatch<1>(sn.model_id, target, 0, sn.n_nodes, sn.n_modes);
    }
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    if (sn.sv_lo.size() == static_cast<size_t>(sn.n_svar) &&
        sn.sv_hi.size() == static_cast<size_t>(sn.n_svar)) {
      for (int sv = 0; sv < sn.n_svar; ++sv) {
        const float lo = sn.sv_lo[static_cast<size_t>(sv)];
        const float hi = sn.sv_hi[static_cast<size_t>(sv)];
        const bool has_lo = std::isfinite(lo);
        const bool has_hi = std::isfinite(hi);
        if (!has_lo && !has_hi) continue;
        float *base = target + static_cast<size_t>(sv) * node_modes;
        for (size_t k = 0; k < node_modes; ++k) {
          float v = base[k];
          if (has_lo && v < lo) v = lo;
          if (has_hi && v > hi) v = hi;
          base[k] = v;
        }
      }
    }
    if (!sn.clamp_idx.empty()) {
      for (size_t ci = 0; ci < sn.clamp_idx.size(); ++ci) {
        const int sv = sn.clamp_idx[ci];
        float *dst = target + static_cast<size_t>(sv) * node_modes;
        const float *src = sn.clamp_val.data() + ci * node_modes;
        std::copy(src, src + node_modes, dst);
      }
    }
  }

  void eval_dfun(size_t s, float *dx_out, const float *x_in) const {
    const CompiledSubnet &sn = net_->subnets[s];
    if (sn.has_local_coupling) {
      eval_local_coupling_channels(sn, x_in, lc_src_buf_, lc_val_buf_);
    }
    const float *derived =
        !mutable_derived_[s].empty()
            ? mutable_derived_[s].data()
            : (sn.derived_data.empty() ? nullptr : sn.derived_data.data());
    const float *lc = sn.has_local_coupling ? lc_val_buf_.data() : nullptr;
    const int n_lc = sn.has_local_coupling ? sn.n_lc_channels : 0;
    const float *c_ptr = coupling_[s].empty() ? nullptr : coupling_[s].data();
    const float *p_ptr = sn.params.empty() ? nullptr : sn.params.data();
    if (sn.custom_kernel != nullptr && sn.custom_kernel->fn != nullptr) {
      const tvb::tvb_generic_fn_t fn = sn.custom_kernel->fn;
      for (int j = 0; j < sn.n_nodes; ++j) {
        for (int m = 0; m < sn.n_modes; ++m) {
          if (!fn(sn.model_id, dx_out, x_in, j, m, sn.n_nodes, sn.n_modes,
                  c_ptr, p_ptr, sn.n_parm, 1)) {
            throw std::runtime_error(
                "IrRunner::eval_dfun: custom kernel rejected model_id " +
                std::to_string(sn.model_id));
          }
        }
      }
      return;
    }
    const int handled = tvb::eval_dfun_with_isa<1>(
        exec_isa_, sn.model_id, sn.n_nodes, sn.n_modes, sn.n_parm, sn.n_svar,
        sn.n_cvar, x_in, c_ptr, p_ptr, derived, lc, n_lc, dx_out);
    if (handled == 0) {
      throw std::runtime_error("IrRunner::eval_dfun: unknown model_id " +
                               std::to_string(sn.model_id));
    }
  }

  static bool eval_stim_amp(const CompiledStim &st, uint64_t idx,
                            float &amp_out) {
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

  void apply_node_mask_to_coupling(size_t s, float *buf) const {
    if (s >= has_node_mask_.size() || !has_node_mask_[s]) return;
    const CompiledSubnet &sn = net_->subnets[s];
    const float *mw = node_masks_[s].data();
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    for (int cv = 0; cv < sn.n_cvar; ++cv) {
      float *cv_base = buf + static_cast<size_t>(cv) * node_modes;
      for (int n = 0; n < sn.n_nodes; ++n) {
        const float w = mw[static_cast<size_t>(n)];
        float *row =
            cv_base + static_cast<size_t>(n) * static_cast<size_t>(sn.n_modes);
        for (int m = 0; m < sn.n_modes; ++m) {
          row[m] *= w;
        }
      }
    }
  }

  void apply_node_mask_to_state(size_t s, float *x) const {
    if (s >= has_node_mask_.size() || !has_node_mask_[s]) return;
    const CompiledSubnet &sn = net_->subnets[s];
    const float *mw = node_masks_[s].data();
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    auto mask_svar = [&](int sv) {
      if (sv < 0 || sv >= sn.n_svar) return;
      float *sv_base = x + static_cast<size_t>(sv) * node_modes;
      for (int n = 0; n < sn.n_nodes; ++n) {
        const float w = mw[static_cast<size_t>(n)];
        float *row =
            sv_base + static_cast<size_t>(n) * static_cast<size_t>(sn.n_modes);
        for (int m = 0; m < sn.n_modes; ++m) {
          row[m] *= w;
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

  void apply_coupling_stimuli(size_t s, uint64_t t_abs_cur,
                              uint64_t stim_step_cur) {
    const CompiledSubnet &sn = net_->subnets[s];
    if (!ext_drive_[s].empty()) {
      float *c_dst = coupling_[s].data();
      const float *drv = ext_drive_[s].data();
      const size_t n_c = coupling_[s].size();
      for (size_t k = 0; k < n_c; ++k) {
        c_dst[k] += drv[k];
      }
    }
    if (!sn.stimuli.empty()) {
      float *c_dst = coupling_[s].data();
      for (const CompiledStim &st : sn.stimuli) {
        if (st.target != StimTarget::CouplingSlot) continue;
        const uint64_t idx =
            (st.continuous_time ? t_abs_cur : stim_step_cur) + 1u;
        float amp = 0.0f;
        if (!eval_stim_amp(st, idx, amp)) continue;
        for (int cv : st.target_indices) {
          float *cv_base = c_dst + static_cast<size_t>(cv) *
                                       static_cast<size_t>(sn.n_nodes) *
                                       static_cast<size_t>(sn.n_modes);
          for (int j = 0; j < sn.n_nodes; ++j) {
            const float add = st.spatial_weights[static_cast<size_t>(j)] * amp;
            float *row = cv_base + static_cast<size_t>(j) *
                                       static_cast<size_t>(sn.n_modes);
            for (int m = 0; m < sn.n_modes; ++m) row[m] += add;
          }
        }
      }
    }
    apply_node_mask_to_coupling(s, coupling_[s].data());
  }

  bool compute_state_deriv_stimuli(size_t s, uint64_t subnet_abs_step_0based,
                                   uint64_t stim_step_cur) {
    const CompiledSubnet &sn = net_->subnets[s];
    bool has_any = false;
    for (const CompiledStim &st : sn.stimuli) {
      if (st.target != StimTarget::StateDerivative) continue;
      const uint64_t idx =
          st.continuous_time ? subnet_abs_step_0based : stim_step_cur;
      float amp = 0.0f;
      if (!eval_stim_amp(st, idx, amp)) continue;
      if (!has_any) {
        std::fill(stim_dx_[s].begin(), stim_dx_[s].end(), 0.0f);
        has_any = true;
      }
      for (int sv : st.target_indices) {
        float *sv_base = stim_dx_[s].data() +
                         static_cast<size_t>(sv) *
                             static_cast<size_t>(sn.n_nodes) *
                             static_cast<size_t>(sn.n_modes);
        for (int j = 0; j < sn.n_nodes; ++j) {
          const float add = st.spatial_weights[static_cast<size_t>(j)] * amp;
          float *row = sv_base + static_cast<size_t>(j) *
                                     static_cast<size_t>(sn.n_modes);
          for (int m = 0; m < sn.n_modes; ++m) row[m] += add;
        }
      }
    }
    return has_any;
  }

  void apply_projection(const CompiledProjection &p, uint64_t t_abs_cur,
                        bool stage2,
                        std::vector<std::vector<float>> *dst_coupling = nullptr) {
    const size_t src_i = static_cast<size_t>(p.src_subnet);
    const size_t tgt_i = static_cast<size_t>(p.tgt_subnet);
    const CompiledSubnet &src = net_->subnets[src_i];
    const CompiledSubnet &tgt = net_->subnets[tgt_i];

    const float *src_ring = hist_rings_[src_i].data();
    const float *src_xi = xi_[src_i].data();
    const float *tgt_x = stage2 ? xi_[tgt_i].data() : states_[tgt_i].data();
    float *tgt_c =
        (dst_coupling != nullptr ? (*dst_coupling)[tgt_i] : coupling_[tgt_i])
            .data();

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
    const float *cfp = p.coupling_params.data();

    if (stage2 && src_is_roi && !src.hist_cvars.empty()) {
      const size_t roi_modes =
          static_cast<size_t>(n_src_ring) * static_cast<size_t>(nms);
      src_xi_roi_buf_.resize(src.hist_cvars.size() * roi_modes);
      for (size_t c = 0; c < src.hist_cvars.size(); ++c) {
        pool_svar_to_roi(src_i, src_xi, src.hist_cvars[c],
                         src_xi_roi_buf_.data() + c * roi_modes);
      }
    }

    auto read_src_val = [&](int src_node, int m, int raw_sv, int hslot,
                            uint32_t d) -> float {
      if (stage2) {
        if (d == 0u) {
          if (src_is_roi) {
            return src_xi_roi_buf_[(static_cast<size_t>(hslot) *
                                        static_cast<size_t>(n_src_ring) +
                                    static_cast<size_t>(src_node)) *
                                       static_cast<size_t>(nms) +
                                   static_cast<size_t>(m)];
          }
          return src_xi[(static_cast<size_t>(raw_sv) *
                             static_cast<size_t>(src.n_nodes) +
                         static_cast<size_t>(src_node)) *
                            static_cast<size_t>(nms) +
                        static_cast<size_t>(m)];
        }
        const uint32_t slot =
            static_cast<uint32_t>((t_abs_cur - static_cast<uint64_t>(d)) & Hm1);
        return src_ring[((static_cast<size_t>(hslot) *
                              static_cast<size_t>(n_src_ring) +
                          static_cast<size_t>(src_node)) *
                             static_cast<size_t>(nms) +
                         static_cast<size_t>(m)) *
                            static_cast<size_t>(src.H_cap) +
                        slot];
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
        const float alpha = (d == 0u)
                                ? 0.0f
                                : static_cast<float>((t1 - 1u) % Ksrc) /
                                      static_cast<float>(Ksrc);
        const float b0 = src_ring[base + s0];
        const float b1 = src_ring[base + s1];
        return b0 + alpha * (b1 - b0);
      }
      const uint64_t intra_base =
          (net_->profile == ScientificProfile::MosaicLegacy && Ksrc > 1u &&
           p.is_intra)
              ? (t1 / Ksrc - 2u)
              : ((t1 - 1u) / Ksrc - 1u);
      const uint32_t slot = static_cast<uint32_t>(
          (intra_base - static_cast<uint64_t>(d)) & Hm1);
      return src_ring[base + slot];
    };

    if (!stage2 && p.is_contiguous_identity_channels && Ksrc == 1u) {
      const size_t D = p.channels.size();
      const float ts_scale = p.scale * p.mode_map[0];
      const size_t src_ch_stride =
          static_cast<size_t>(n_src_ring) * static_cast<size_t>(src.H_cap);
      csr_vec_buf_.resize(D);
      if (roi_rows) {
        roi_c_buf_.resize(static_cast<size_t>(n_rows) * D);
      }
      for (int j = 0; j < n_rows; ++j) {
        std::fill(csr_vec_buf_.begin(), csr_vec_buf_.end(), 0.0f);
        const int i0 = p.indptr[static_cast<size_t>(j)];
        const int i1 = p.indptr[static_cast<size_t>(j + 1)];
        for (int nz = i0; nz < i1; ++nz) {
          const uint32_t slot = static_cast<uint32_t>(
              (t_abs_cur - 1u -
               static_cast<uint64_t>(p.idelays[static_cast<size_t>(nz)])) &
              Hm1);
          const int src_node = p.indices[static_cast<size_t>(nz)];
          const float wgt = p.weights[static_cast<size_t>(nz)];
          const size_t node_off =
              static_cast<size_t>(src_node) * static_cast<size_t>(src.H_cap) +
              static_cast<size_t>(slot);
          for (size_t cv = 0; cv < D; ++cv) {
            csr_vec_buf_[cv] += wgt * src_ring[cv * src_ch_stride + node_off];
          }
        }
        for (size_t cv = 0; cv < D; ++cv) {
          float cx = csr_vec_buf_[cv];
          tvb::cfun_post<1>(cfun_id, &cx, cfp);
          const float scaled = ts_scale * cx;
          if (roi_rows) {
            roi_c_buf_[static_cast<size_t>(j) * D + cv] = scaled;
          } else {
            tgt_c[cv * static_cast<size_t>(nn_tgt) +
                  static_cast<size_t>(j)] += scaled;
          }
        }
      }
      if (roi_rows) {
        for (int v = 0; v < nn_tgt; ++v) {
          const int r = tgt.region_mapping[static_cast<size_t>(v)];
          for (size_t cv = 0; cv < D; ++cv) {
            tgt_c[cv * static_cast<size_t>(nn_tgt) +
                  static_cast<size_t>(v)] +=
                roi_c_buf_[static_cast<size_t>(r) * D + cv];
          }
        }
      }
      return;
    }

    for (const CompiledChannel &ch : p.channels) {
      float *out = tgt_c + static_cast<size_t>(ch.tgt_cvar) *
                               static_cast<size_t>(nn_tgt) *
                               static_cast<size_t>(nmt);
      const size_t n_scv = ch.src_cvars.size();

      // Exact two-output classic tvb.simulator.coupling.PreSigmoidal(dynamic=True).
      // Matches asymmetric weights (sum over row i into column j), missing
      // self-edges (diag_a default H*(Q+tanh(G*(0-thr)))), and globalT=True
      // (sliceT=0 -> x_j[:, 1, 0] broadcast along row axis).
      if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
        const double H = static_cast<double>(cfp[0]);
        const double Q = static_cast<double>(cfp[1]);
        const double G = static_cast<double>(cfp[2]);
        const double P = static_cast<double>(cfp[3]);
        const bool globalT = (cfp[5] != 0.0f);
        const int N = n_rows;

        if (globalT) {
          ps_theta_col_buf_.assign(
              static_cast<size_t>(N) * static_cast<size_t>(nms), 0.0f);
          for (int j = 0; j < N; ++j) {
            const int i0 = p.indptr[static_cast<size_t>(j)];
            const int i1 = p.indptr[static_cast<size_t>(j + 1)];
            for (int nz = i0; nz < i1; ++nz) {
              if (p.indices[static_cast<size_t>(nz)] == 0) {
                const uint32_t d =
                    static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)]);
                for (int m = 0; m < nms; ++m) {
                  ps_theta_col_buf_[static_cast<size_t>(j) *
                                        static_cast<size_t>(nms) +
                                    static_cast<size_t>(m)] =
                      read_src_val(0, m, ch.src_cvars[1],
                                   ch.hist_cvar_slots[1], d);
                }
                break;
              }
            }
          }
        }

        ps_c0_buf_.assign(static_cast<size_t>(N) * static_cast<size_t>(nms),
                          0.0f);
        diag_ps_buf_.assign(static_cast<size_t>(N), 0.0f);

        // Default diag_a[k] for missing self-edges (w[k, k] == 0).
        for (int k = 0; k < N; ++k) {
          if (globalT) {
            const double thr0 = static_cast<double>(
                ps_theta_col_buf_[static_cast<size_t>(k) *
                                  static_cast<size_t>(nms)]);
            diag_ps_buf_[static_cast<size_t>(k)] =
                static_cast<float>(H * (Q + std::tanh(G * (0.0 - thr0))));
          } else {
            diag_ps_buf_[static_cast<size_t>(k)] = static_cast<float>(H * Q);
          }
        }

        for (int i = 0; i < N; ++i) {
          const int i0 = p.indptr[static_cast<size_t>(i)];
          const int i1 = p.indptr[static_cast<size_t>(i + 1)];
          for (int nz = i0; nz < i1; ++nz) {
            const int j = p.indices[static_cast<size_t>(nz)];
            const float w = p.weights[static_cast<size_t>(nz)];
            const uint32_t d =
                static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)]);
            for (int m = 0; m < nms; ++m) {
              const double x0 = static_cast<double>(read_src_val(
                  j, m, ch.src_cvars[0], ch.hist_cvar_slots[0], d));
              const double thr =
                  globalT
                      ? static_cast<double>(
                            ps_theta_col_buf_[static_cast<size_t>(j) *
                                                  static_cast<size_t>(nms) +
                                              static_cast<size_t>(m)])
                      : static_cast<double>(read_src_val(
                            j, m, ch.src_cvars[1], ch.hist_cvar_slots[1], d));
              const float a_ij =
                  static_cast<float>(H * (Q + std::tanh(G * (P * x0 - thr))));
              ps_c0_buf_[static_cast<size_t>(j) * static_cast<size_t>(nms) +
                         static_cast<size_t>(m)] += w * a_ij;
              if (i == j && m == 0) {
                diag_ps_buf_[static_cast<size_t>(i)] = a_ij;
              }
            }
          }
        }

        if (globalT && N > 0) {
          double sum_a = 0.0;
          for (int k = 0; k < N; ++k) {
            sum_a += static_cast<double>(diag_ps_buf_[static_cast<size_t>(k)]);
          }
          const float mean_a =
              static_cast<float>(sum_a / static_cast<double>(N));
          std::fill(diag_ps_buf_.begin(), diag_ps_buf_.end(), mean_a);
        }

        const float c_scale = p.scale * ch.target_scale;
        if (roi_rows) {
          roi_c_buf_.resize(static_cast<size_t>(N) * static_cast<size_t>(nmt));
          for (int r = 0; r < N; ++r) {
            for (int mt = 0; mt < nmt; ++mt) {
              float acc = 0.0f;
              for (int m = 0; m < nms; ++m) {
                acc += ps_c0_buf_[static_cast<size_t>(r) *
                                      static_cast<size_t>(nms) +
                                  static_cast<size_t>(m)] *
                       p.mode_map[static_cast<size_t>(m) *
                                      static_cast<size_t>(nmt) +
                                  static_cast<size_t>(mt)];
              }
              roi_c_buf_[static_cast<size_t>(r) * static_cast<size_t>(nmt) +
                         static_cast<size_t>(mt)] = c_scale * acc;
            }
          }
          for (int v = 0; v < nn_tgt; ++v) {
            const int r = tgt.region_mapping[static_cast<size_t>(v)];
            const float *src_r = roi_c_buf_.data() +
                                 static_cast<size_t>(r) * static_cast<size_t>(nmt);
            float *dst_v = out + static_cast<size_t>(v) * static_cast<size_t>(nmt);
            for (int mt = 0; mt < nmt; ++mt) dst_v[mt] += src_r[mt];
          }
        } else {
          for (int r = 0; r < N; ++r) {
            for (int mt = 0; mt < nmt; ++mt) {
              float acc = 0.0f;
              for (int m = 0; m < nms; ++m) {
                acc += ps_c0_buf_[static_cast<size_t>(r) *
                                      static_cast<size_t>(nms) +
                                  static_cast<size_t>(m)] *
                       p.mode_map[static_cast<size_t>(m) *
                                      static_cast<size_t>(nmt) +
                                  static_cast<size_t>(mt)];
              }
              out[static_cast<size_t>(r) * static_cast<size_t>(nmt) +
                  static_cast<size_t>(mt)] += c_scale * acc;
            }
          }
        }

        if (tgt.n_cvar >= 2 && ch.tgt_cvar == 0) {
          float *out_c1 = tgt_c + static_cast<size_t>(1) *
                                      static_cast<size_t>(nn_tgt) *
                                      static_cast<size_t>(nmt);
          if (roi_rows) {
            for (int v = 0; v < nn_tgt; ++v) {
              const int r = tgt.region_mapping[static_cast<size_t>(v)];
              const float v1 = c_scale * diag_ps_buf_[static_cast<size_t>(r)];
              float *dst_v =
                  out_c1 + static_cast<size_t>(v) * static_cast<size_t>(nmt);
              for (int mt = 0; mt < nmt; ++mt) dst_v[mt] += v1;
            }
          } else {
            for (int r = 0; r < N; ++r) {
              const float v1 = c_scale * diag_ps_buf_[static_cast<size_t>(r)];
              float *dst_r =
                  out_c1 + static_cast<size_t>(r) * static_cast<size_t>(nmt);
              for (int mt = 0; mt < nmt; ++mt) dst_r[mt] += v1;
            }
          }
        }
        continue;
      }

      const bool is_ps_mosaic_dyn =
          (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic);
      const bool any_gT = is_ps_mosaic_dyn && (cfp[5] != 0.0f) && (n_scv >= 2u);

      if (any_gT) {
        gthr_buf_.assign(static_cast<size_t>(nms), 0.0f);
        const int nnz_total = p.indptr.empty() ? 0 : p.indptr.back();
        if (nnz_total > 0) {
          for (int nz = 0; nz < nnz_total; ++nz) {
            const int src_node = p.indices[static_cast<size_t>(nz)];
            const uint32_t d =
                static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)]);
            for (int m = 0; m < nms; ++m) {
              gthr_buf_[static_cast<size_t>(m)] +=
                  read_src_val(src_node, m, ch.src_cvars[1],
                               ch.hist_cvar_slots[1], d);
            }
          }
          const float inv = 1.0f / static_cast<float>(nnz_total);
          for (int m = 0; m < nms; ++m) {
            gthr_buf_[static_cast<size_t>(m)] *= inv;
          }
        }
      }

      // Fast path for the common case: single mode, no pre transform, 1 cvar,
      // Ksrc == 1, !stage2.
      if (!stage2 && nms == 1 && nmt == 1 && !p.has_pre && n_scv == 1u &&
          Ksrc == 1u) {
        const float *sbuf =
            src_ring + static_cast<size_t>(ch.hist_cvar_slots[0]) *
                           static_cast<size_t>(n_src_ring) *
                           static_cast<size_t>(src.H_cap);
        const float ts_scale = p.scale * ch.target_scale * p.mode_map[0];
        if (roi_rows) {
          roi_c_buf_.resize(static_cast<size_t>(n_rows));
        }
        for (int j = 0; j < n_rows; ++j) {
          float cx = 0.0f;
          const int i0 = p.indptr[static_cast<size_t>(j)];
          const int i1 = p.indptr[static_cast<size_t>(j + 1)];
          for (int nz = i0; nz < i1; ++nz) {
            const uint32_t slot = static_cast<uint32_t>(
                (t_abs_cur - 1u -
                 static_cast<uint64_t>(p.idelays[static_cast<size_t>(nz)])) &
                Hm1);
            const int src_node = p.indices[static_cast<size_t>(nz)];
            cx += p.weights[static_cast<size_t>(nz)] *
                  sbuf[static_cast<size_t>(src_node) *
                           static_cast<size_t>(src.H_cap) +
                       slot];
          }
          tvb::cfun_post<1>(cfun_id, &cx, cfp);
          if (roi_rows) {
            roi_c_buf_[static_cast<size_t>(j)] = ts_scale * cx;
          } else {
            out[static_cast<size_t>(j)] += ts_scale * cx;
          }
        }
        if (roi_rows) {
          for (int v = 0; v < nn_tgt; ++v) {
            const int r = tgt.region_mapping[static_cast<size_t>(v)];
            out[static_cast<size_t>(v)] += roi_c_buf_[static_cast<size_t>(r)];
          }
        }
        continue;
      }

      if (xi_tgt_buf_.size() < static_cast<size_t>(nmt)) {
        xi_tgt_buf_.resize(static_cast<size_t>(nmt));
      }
      if (cx_buf_.size() < static_cast<size_t>(nms)) {
        cx_buf_.resize(static_cast<size_t>(nms));
      }
      const size_t n_v = std::max<size_t>(n_scv, 2u);
      if (v_buf_.size() < n_v) v_buf_.resize(n_v);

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
      const bool tgt_state_is_roi =
          (p.has_pre && !use_hist_xi &&
           p.tgt_state_space == SpaceKind::RoiPooled);
      if (tgt_state_is_roi) {
        tgt_x_roi_buf_.resize(
            static_cast<size_t>(tgt.n_rois) * static_cast<size_t>(nmt));
        pool_svar_to_roi(tgt_i, tgt_x, ch.tgt_state_cvar,
                         tgt_x_roi_buf_.data());
      }
      if (roi_rows) {
        roi_c_buf_.resize(
            static_cast<size_t>(n_rows) * static_cast<size_t>(nmt));
      }

      for (int j = 0; j < n_rows; ++j) {
        if (p.has_pre) {
          if (use_hist_xi) {
            for (int m = 0; m < nmt; ++m) {
              xi_tgt_buf_[static_cast<size_t>(m)] = read_src_val(
                  j, m, ch.tgt_state_cvar, tgt_hist_slot, 0u);
            }
          } else if (tgt_state_is_roi) {
            for (int m = 0; m < nmt; ++m) {
              xi_tgt_buf_[static_cast<size_t>(m)] =
                  tgt_x_roi_buf_[static_cast<size_t>(j) *
                                     static_cast<size_t>(nmt) +
                                 static_cast<size_t>(m)];
            }
          } else {
            for (int m = 0; m < nmt; ++m) {
              xi_tgt_buf_[static_cast<size_t>(m)] =
                  tgt_x[(static_cast<size_t>(ch.tgt_state_cvar) *
                             static_cast<size_t>(nn_tgt) +
                         static_cast<size_t>(j)) *
                            static_cast<size_t>(nmt) +
                        static_cast<size_t>(m)];
            }
          }
        }
        std::fill_n(cx_buf_.data(), static_cast<size_t>(nms), 0.0f);

        const int i0 = p.indptr[static_cast<size_t>(j)];
        const int i1 = p.indptr[static_cast<size_t>(j + 1)];
        for (int nz = i0; nz < i1; ++nz) {
          const int src_node = p.indices[static_cast<size_t>(nz)];
          const uint32_t d =
              static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)]);
          const float wgt = p.weights[static_cast<size_t>(nz)];
          for (int m = 0; m < nms; ++m) {
            std::fill_n(v_buf_.data(), n_v, 0.0f);
            for (size_t cv = 0; cv < n_scv; ++cv) {
              v_buf_[cv] = read_src_val(src_node, m, ch.src_cvars[cv],
                                        ch.hist_cvar_slots[cv], d);
            }
            if (p.has_pre) {
              if (any_gT) {
                v_buf_[1] = gthr_buf_[static_cast<size_t>(m)];
              }
              const int xi_m = (m < nmt) ? m : 0;
              tvb::cfun_pre<1>(cfun_id, v_buf_.data(), cfp,
                               &xi_tgt_buf_[static_cast<size_t>(xi_m)]);
              cx_buf_[static_cast<size_t>(m)] += wgt * v_buf_[0];
            } else {
              float acc = 0.0f;
              for (size_t cv = 0; cv < n_scv; ++cv) acc += v_buf_[cv];
              cx_buf_[static_cast<size_t>(m)] += wgt * acc;
            }
          }
        }

        for (int m = 0; m < nms; ++m) {
          tvb::cfun_post<1>(cfun_id, &cx_buf_[static_cast<size_t>(m)], cfp);
        }

        for (int mt = 0; mt < nmt; ++mt) {
          float acc = 0.0f;
          for (int m = 0; m < nms; ++m) {
            acc += cx_buf_[static_cast<size_t>(m)] *
                   p.mode_map[static_cast<size_t>(m) * static_cast<size_t>(nmt) +
                              static_cast<size_t>(mt)];
          }
          if (roi_rows) {
            roi_c_buf_[static_cast<size_t>(j) * static_cast<size_t>(nmt) +
                       static_cast<size_t>(mt)] =
                p.scale * ch.target_scale * acc;
          } else {
            out[static_cast<size_t>(j) * static_cast<size_t>(nmt) +
                static_cast<size_t>(mt)] += p.scale * ch.target_scale * acc;
          }
        }
      }

      if (roi_rows) {
        for (int v = 0; v < nn_tgt; ++v) {
          const int r = tgt.region_mapping[static_cast<size_t>(v)];
          const float *src_r = roi_c_buf_.data() +
                               static_cast<size_t>(r) * static_cast<size_t>(nmt);
          float *dst_v = out + static_cast<size_t>(v) * static_cast<size_t>(nmt);
          for (int mt = 0; mt < nmt; ++mt) {
            dst_v[mt] += src_r[mt];
          }
        }
      }
    }
  }

  void integrate_subnet_once_per_step(size_t s, uint64_t subnet_local_step) {
    const CompiledSubnet &sn = net_->subnets[s];
    const float dt = sn.dt_f32;
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t n = states_[s].size();
    float *x = states_[s].data();
    float *dx = dx_[s].data();
    float *xi = xi_[s].data();
    float *dxi = dxi_[s].data();

    const bool has_sd_stim =
        compute_state_deriv_stimuli(s, subnet_steps_[s], stim_step_);
    const float *sd = has_sd_stim ? stim_dx_[s].data() : nullptr;

    const float *nz = nullptr;
    if (noise_rt_[s].active) {
      generate_subnet_noise(s, x, subnet_local_step);
      nz = noise_buf_[s].data();
    }

    auto for_int_ranges = [&](auto &&fn_int, auto &&fn_unmasked) {
      if (sn.all_svars_integrated) {
        fn_int(size_t{0}, n);
        return;
      }
      for (int sv = 0; sv < sn.n_svar; ++sv) {
        const size_t beg = static_cast<size_t>(sv) * node_modes;
        const size_t end = beg + node_modes;
        if (sn.state_variable_mask[static_cast<size_t>(sv)] != 0u) {
          fn_int(beg, end);
        } else {
          fn_unmasked(beg, end);
        }
      }
    };
    auto noop_unmasked = [](size_t, size_t) {};
    auto copy_x_to_xi = [&](size_t beg, size_t end) {
      std::copy(x + beg, x + end, xi + beg);
    };

    switch (sn.integrator) {
      case IntegratorKind::Euler:
      case IntegratorKind::EulerStochastic: {
        eval_dfun(s, dx, x);
        for_int_ranges(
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
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt * dx[k] + nz[k];
                }
              } else {
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt * dx[k];
                }
              }
            },
            noop_unmasked);
        apply_constraints(s, x);
        break;
      }
      case IntegratorKind::Heun:
      case IntegratorKind::HeunStochastic: {
        eval_dfun(s, dx, x);
        for_int_ranges(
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
                for (size_t k = beg; k < end; ++k) {
                  xi[k] = x[k] + dt * dx[k];
                }
              }
            },
            copy_x_to_xi);
        apply_constraints(s, xi);
        eval_dfun(s, dxi, xi);
        for_int_ranges(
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
            noop_unmasked);
        apply_constraints(s, x);
        break;
      }
      case IntegratorKind::RK4: {
        const float dt2 = 0.5f * dt;
        const float dt6 = dt / 6.0f;
        float *k2 = rk_k2_[s].data();
        float *k3 = rk_k3_[s].data();
        float *k4 = rk_k4_[s].data();

        eval_dfun(s, dx, x);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              for (size_t k = beg; k < end; ++k) xi[k] = x[k] + dt2 * dx[k];
            },
            copy_x_to_xi);
        apply_constraints(s, xi);

        eval_dfun(s, k2, xi);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              for (size_t k = beg; k < end; ++k) xi[k] = x[k] + dt2 * k2[k];
            },
            copy_x_to_xi);
        apply_constraints(s, xi);

        eval_dfun(s, k3, xi);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              for (size_t k = beg; k < end; ++k) xi[k] = x[k] + dt * k3[k];
            },
            copy_x_to_xi);
        apply_constraints(s, xi);

        eval_dfun(s, k4, xi);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              if (sd) {
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt6 * (dx[k] + 2.0f * k2[k] + 2.0f * k3[k] + k4[k]) +
                          dt * sd[k];
                }
              } else {
                for (size_t k = beg; k < end; ++k) {
                  x[k] += dt6 * (dx[k] + 2.0f * k2[k] + 2.0f * k3[k] + k4[k]);
                }
              }
            },
            noop_unmasked);
        apply_constraints(s, x);
        break;
      }
      case IntegratorKind::Identity:
      case IntegratorKind::IdentityStochastic: {
        eval_dfun(s, dx, x);
        for_int_ranges(
            [&](size_t beg, size_t end) {
              if (sd && nz) {
                for (size_t k = beg; k < end; ++k) {
                  x[k] = dx[k] + nz[k] + sd[k];
                }
              } else if (sd) {
                for (size_t k = beg; k < end; ++k) {
                  x[k] = dx[k] + sd[k];
                }
              } else if (nz) {
                for (size_t k = beg; k < end; ++k) {
                  x[k] = dx[k] + nz[k];
                }
              } else {
                for (size_t k = beg; k < end; ++k) {
                  x[k] = dx[k];
                }
              }
            },
            noop_unmasked);
        apply_constraints(s, x);
        break;
      }
    }
    apply_node_mask_to_state(s, states_[s].data());
  }

  void step_once_per_step() {
    const size_t n_sn = net_->subnets.size();
    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(coupling_[s].begin(), coupling_[s].end(), 0.0f);
    }
    for (const CompiledProjection &p : net_->projections) {
      apply_projection(p, t_abs_, /*stage2=*/false);
    }
    const uint64_t t1 = t_abs_ + 1u;
    for (size_t s = 0; s < n_sn; ++s) {
      apply_coupling_stimuli(s, t_abs_, stim_step_);
      if (has_pre_step_afferent_mon_) {
        std::copy(coupling_[s].begin(), coupling_[s].end(),
                  pre_step_coupling_[s].begin());
      }
      const CompiledSubnet &sn = net_->subnets[s];
      if ((t1 % static_cast<uint64_t>(sn.K)) == 0u) {
        const uint64_t subnet_local_step = t1 / static_cast<uint64_t>(sn.K);
        integrate_subnet_once_per_step(s, subnet_local_step);
        ++subnet_steps_[s];
        const uint32_t slot = static_cast<uint32_t>(
            (subnet_steps_[s] - 1u) & static_cast<uint64_t>(sn.H_cap - 1u));
        push_state_to_ring(s, slot);
      } else if (net_->profile == ScientificProfile::MosaicLegacy &&
                 sn.K > 1u && noise_rt_[s].active &&
                 sn.noise.rng_kind == RngKind::NumPyMT19937) {
        // Multi-dt Rule 11 (MosaicLegacy): draw and discard normals on off-ticks
        // so NumPyMT19937 advances on every master tick just like v1.
        const size_t n_discard =
            static_cast<size_t>(sn.n_int_svar) *
            static_cast<size_t>(sn.n_nodes) *
            static_cast<size_t>(sn.n_modes);
        noise_rt_[s].dirty = true;
        for (size_t k = 0; k < n_discard; ++k) {
          (void)noise_rt_[s].mt.next_gauss();
        }
      }
    }
  }

  // Rule A single-rate PerStage Heun:
  //   Stage 1: evaluate coupling from committed history, compute ALL predictors
  //            `xi[s]` across every subnet before ANY Stage 2 read.
  //   Stage 2: evaluate coupling reading `xi[src]` for idelay == 0 and history
  //            at `t_abs - idelay` for idelay > 0, then compute all correctors.
  void step_per_stage() {
    const size_t n_sn = net_->subnets.size();
    std::vector<uint8_t> has_sd(n_sn, 0u);
    const uint64_t t1 = t_abs_ + 1u;

    // Stage 1: coupling from committed history at t_abs_.
    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(coupling_[s].begin(), coupling_[s].end(), 0.0f);
    }
    for (const CompiledProjection &p : net_->projections) {
      apply_projection(p, t_abs_, /*stage2=*/false);
    }
    for (size_t s = 0; s < n_sn; ++s) {
      apply_coupling_stimuli(s, t_abs_, stim_step_);
      if (has_pre_step_afferent_mon_) {
        std::copy(coupling_[s].begin(), coupling_[s].end(),
                  pre_step_coupling_[s].begin());
      }
      const CompiledSubnet &sn = net_->subnets[s];
      const float dt = sn.dt_f32;
      const size_t node_modes =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t n = states_[s].size();
      const float *x = states_[s].data();
      float *dx = dx_[s].data();
      float *xi = xi_[s].data();

      const bool sd_flag =
          compute_state_deriv_stimuli(s, subnet_steps_[s], stim_step_);
      has_sd[s] = sd_flag ? 1u : 0u;
      const float *sd = sd_flag ? stim_dx_[s].data() : nullptr;

      const float *nz = nullptr;
      if (noise_rt_[s].active) {
        generate_subnet_noise(s, x, t1);  // single-rate: K == 1 -> t1 / K == t1
        nz = noise_buf_[s].data();
      }

      eval_dfun(s, dx, x);
      auto run_stage1_range = [&](size_t beg, size_t end) {
        if (sn.integrator == IntegratorKind::Identity ||
            sn.integrator == IntegratorKind::IdentityStochastic) {
          if (sd && nz) {
            for (size_t k = beg; k < end; ++k) xi[k] = dx[k] + nz[k] + sd[k];
          } else if (sd) {
            for (size_t k = beg; k < end; ++k) xi[k] = dx[k] + sd[k];
          } else if (nz) {
            for (size_t k = beg; k < end; ++k) xi[k] = dx[k] + nz[k];
          } else {
            for (size_t k = beg; k < end; ++k) xi[k] = dx[k];
          }
        } else {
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
            for (size_t k = beg; k < end; ++k) {
              xi[k] = x[k] + dt * dx[k];
            }
          }
        }
      };

      if (sn.all_svars_integrated) {
        run_stage1_range(0u, n);
      } else {
        for (int sv = 0; sv < sn.n_svar; ++sv) {
          const size_t beg = static_cast<size_t>(sv) * node_modes;
          const size_t end = beg + node_modes;
          if (sn.state_variable_mask[static_cast<size_t>(sv)] != 0u) {
            run_stage1_range(beg, end);
          } else {
            std::copy(x + beg, x + end, xi + beg);
          }
        }
      }
      apply_constraints(s, xi);
      apply_node_mask_to_state(s, xi);
    }

    // Stage 2: coupling from predictors `xi` (for idelay == 0) and shifted
    // history (for idelay > 0).
    for (size_t s = 0; s < n_sn; ++s) {
      std::fill(coupling_[s].begin(), coupling_[s].end(), 0.0f);
    }
    for (const CompiledProjection &p : net_->projections) {
      apply_projection(p, t_abs_, /*stage2=*/true);
    }
    for (size_t s = 0; s < n_sn; ++s) {
      apply_coupling_stimuli(s, t_abs_, stim_step_);
      const CompiledSubnet &sn = net_->subnets[s];
      const float dt = sn.dt_f32;
      const size_t node_modes =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t n = states_[s].size();
      float *x = states_[s].data();
      const float *dx = dx_[s].data();
      const float *xi = xi_[s].data();
      float *dxi = dxi_[s].data();
      const float *sd = has_sd[s] ? stim_dx_[s].data() : nullptr;
      const float *nz = noise_rt_[s].active ? noise_buf_[s].data() : nullptr;

      if (sn.integrator == IntegratorKind::Heun ||
          sn.integrator == IntegratorKind::HeunStochastic) {
        eval_dfun(s, dxi, xi);
        auto run_stage2_range = [&](size_t beg, size_t end) {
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
        };
        if (sn.all_svars_integrated) {
          run_stage2_range(0u, n);
        } else {
          for (int sv = 0; sv < sn.n_svar; ++sv) {
            if (sn.state_variable_mask[static_cast<size_t>(sv)] == 0u) continue;
            const size_t beg = static_cast<size_t>(sv) * node_modes;
            run_stage2_range(beg, beg + node_modes);
          }
        }
        apply_constraints(s, x);
      } else {
        std::copy(xi, xi + n, x);
      }
      apply_node_mask_to_state(s, x);

      ++subnet_steps_[s];
      const uint32_t slot = static_cast<uint32_t>(
          (subnet_steps_[s] - 1u) & static_cast<uint64_t>(sn.H_cap - 1u));
      push_state_to_ring(s, slot);
    }
  }

  float eval_voi_mode(size_t s, const VoiTerm &vt, int local_node,
                      int mode) const {
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t nm =
        static_cast<size_t>(local_node) * static_cast<size_t>(sn.n_modes) +
        static_cast<size_t>(mode);
    const float *x = states_[s].data();
    const float va = x[static_cast<size_t>(vt.a) * node_modes + nm];
    if (vt.op == VoiOp::Select) return va;
    const float vb = x[static_cast<size_t>(vt.b) * node_modes + nm];
    return (vt.op == VoiOp::Sum) ? (va + vb) : (va - vb);
  }

  float observe_node_value(size_t s, int voi_idx, int local_node,
                           ModeReduction red, int out_mode) const {
    const CompiledSubnet &sn = net_->subnets[s];
    const VoiTerm &vt = sn.voi_specs[static_cast<size_t>(voi_idx)];
    if (red == ModeReduction::Preserve) {
      return eval_voi_mode(s, vt, local_node, out_mode);
    }
    float sum = 0.0f;
    for (int m = 0; m < sn.n_modes; ++m) {
      sum += eval_voi_mode(s, vt, local_node, m);
    }
    return sum;
  }

  float observe_cvar_value(size_t s, int cvar_idx, int local_node,
                           ModeReduction red, int out_mode,
                           bool post_step) const {
    const CompiledSubnet &sn = net_->subnets[s];
    const size_t node_modes =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const float *c =
        (post_step ? post_coupling_[s] : pre_step_coupling_[s]).data();
    const size_t base = static_cast<size_t>(cvar_idx) * node_modes +
                        static_cast<size_t>(local_node) *
                            static_cast<size_t>(sn.n_modes);
    if (red == ModeReduction::Preserve) {
      return c[base + static_cast<size_t>(out_mode)];
    }
    float sum = 0.0f;
    for (int m = 0; m < sn.n_modes; ++m) {
      sum += c[base + static_cast<size_t>(m)];
    }
    return sum;
  }

  void observe_monitor_sample(const CompiledMonitor &cm,
                              std::vector<float> &sample_out) {
    // AfferentCoupling / AfferentCouplingTemporalAverage:
    //   shape (n_voi, src_n_nodes, n_out_modes) where n_space == src_n_nodes.
    if (detail::is_afferent_monitor(cm.kind)) {
      const size_t sample_elems =
          static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
          static_cast<size_t>(cm.n_out_modes);
      sample_out.assign(sample_elems, 0.0f);
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int cvar_idx = cm.voi_indices[static_cast<size_t>(vi)];
        if (!cm.use_gather_map) {
          const size_t s = static_cast<size_t>(cm.subnet_idx);
          for (int j = 0; j < cm.src_n_nodes; ++j) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) *
                              static_cast<size_t>(cm.src_n_nodes) +
                          static_cast<size_t>(j)) *
                             static_cast<size_t>(cm.n_out_modes) +
                         static_cast<size_t>(om)] =
                  observe_cvar_value(s, cvar_idx, j, cm.mode_reduction, om,
                                     cm.post_step);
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
                  observe_cvar_value(static_cast<size_t>(ge.subnet_idx),
                                     cvar_idx, ge.local_node, cm.mode_reduction,
                                     om, cm.post_step);
            }
          }
        }
      }
      return;
    }

    // Node-space source observation:
    //   Raw, SubSample, TemporalAverage, Bold, BoldRegionROI,
    //   BalloonWindkessel, Projection, EEG, MEG, iEEG.
    //   Output buffer shape: (n_voi, src_n_nodes, n_out_modes).
    if (cm.kind == MonitorKind::Raw || cm.kind == MonitorKind::SubSample ||
        cm.kind == MonitorKind::TemporalAverage ||
        detail::is_bold_monitor(cm.kind) ||
        cm.kind == MonitorKind::BalloonWindkessel ||
        detail::is_projection_monitor(cm.kind)) {
      const size_t src_elems =
          static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
          static_cast<size_t>(cm.n_out_modes);
      sample_out.assign(src_elems, 0.0f);
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int src_v = cm.voi_indices[static_cast<size_t>(vi)];
        if (!cm.use_gather_map) {
          const size_t s = static_cast<size_t>(cm.subnet_idx);
          for (int j = 0; j < cm.src_n_nodes; ++j) {
            for (int om = 0; om < cm.n_out_modes; ++om) {
              sample_out[(static_cast<size_t>(vi) *
                              static_cast<size_t>(cm.src_n_nodes) +
                          static_cast<size_t>(j)) *
                             static_cast<size_t>(cm.n_out_modes) +
                         static_cast<size_t>(om)] =
                  observe_node_value(s, src_v, j, cm.mode_reduction, om);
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
                  observe_node_value(static_cast<size_t>(ge.subnet_idx), src_v,
                                     ge.local_node, cm.mode_reduction, om);
            }
          }
        }
      }
      return;
    }

    const size_t sample_elems =
        static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_space) *
        static_cast<size_t>(cm.n_out_modes);
    sample_out.assign(sample_elems, 0.0f);

    if (cm.kind == MonitorKind::GlobalAverage) {
      const double inv_n = 1.0 / static_cast<double>(cm.src_n_nodes);
      for (int vi = 0; vi < cm.n_voi; ++vi) {
        const int src_v = cm.voi_indices[static_cast<size_t>(vi)];
        for (int om = 0; om < cm.n_out_modes; ++om) {
          double acc = 0.0;
          if (!cm.use_gather_map) {
            const size_t s = static_cast<size_t>(cm.subnet_idx);
            for (int j = 0; j < cm.src_n_nodes; ++j) {
              acc += static_cast<double>(
                  observe_node_value(s, src_v, j, cm.mode_reduction, om));
            }
          } else {
            for (const GlobalGatherEntry &ge : cm.gather_map) {
              acc += static_cast<double>(
                  observe_node_value(static_cast<size_t>(ge.subnet_idx), src_v,
                                     ge.local_node, cm.mode_reduction, om));
            }
          }
          sample_out[static_cast<size_t>(vi) * static_cast<size_t>(cm.n_out_modes) +
                     static_cast<size_t>(om)] = static_cast<float>(acc * inv_n);
        }
      }
      return;
    }

    // SpatialAverage: gather (n_voi, src_n_nodes, n_out_modes) then dot with spatial_mean.
    const size_t node_elems =
        static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
        static_cast<size_t>(cm.n_out_modes);
    node_obs_buf_.assign(node_elems, 0.0f);
    for (int vi = 0; vi < cm.n_voi; ++vi) {
      const int src_v = cm.voi_indices[static_cast<size_t>(vi)];
      if (!cm.use_gather_map) {
        const size_t s = static_cast<size_t>(cm.subnet_idx);
        for (int j = 0; j < cm.src_n_nodes; ++j) {
          for (int om = 0; om < cm.n_out_modes; ++om) {
            node_obs_buf_[(static_cast<size_t>(vi) *
                               static_cast<size_t>(cm.src_n_nodes) +
                           static_cast<size_t>(j)) *
                              static_cast<size_t>(cm.n_out_modes) +
                          static_cast<size_t>(om)] =
                observe_node_value(s, src_v, j, cm.mode_reduction, om);
          }
        }
      } else {
        for (const GlobalGatherEntry &ge : cm.gather_map) {
          for (int om = 0; om < cm.n_out_modes; ++om) {
            node_obs_buf_[(static_cast<size_t>(vi) *
                               static_cast<size_t>(cm.src_n_nodes) +
                           static_cast<size_t>(ge.global_node)) *
                              static_cast<size_t>(cm.n_out_modes) +
                          static_cast<size_t>(om)] =
                observe_node_value(static_cast<size_t>(ge.subnet_idx), src_v,
                                   ge.local_node, cm.mode_reduction, om);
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
                node_obs_buf_[(static_cast<size_t>(vi) *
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

  void step_monitors() {
    const size_t n_mon = plan_->monitors.size();
    if (n_mon == 0u) return;

    mon_prev_emit_.resize(n_mon);
    mon_prev_times_.resize(n_mon);
    mon_prev_data_.resize(n_mon);
    for (size_t mi = 0; mi < n_mon; ++mi) {
      mon_prev_emit_[mi] = mon_outputs_[mi].n_emit;
      mon_prev_times_[mi] = mon_outputs_[mi].times.size();
      mon_prev_data_[mi] = mon_outputs_[mi].data.size();
    }

    try {
      if (has_post_step_afferent_mon_) {
        for (size_t s = 0; s < post_coupling_.size(); ++s) {
          std::fill(post_coupling_[s].begin(), post_coupling_[s].end(), 0.0f);
        }
        for (const CompiledProjection &p : net_->projections) {
          apply_projection(p, t_abs_ + 1u, /*stage2=*/false, &post_coupling_);
        }
        for (size_t s = 0; s < post_coupling_.size(); ++s) {
          apply_node_mask_to_coupling(s, post_coupling_[s].data());
        }
      }

      const uint64_t t1 = t_abs_ + 1u;
      for (size_t mi = 0; mi < n_mon; ++mi) {
        const CompiledMonitor &cm = plan_->monitors[mi];
        if (cm.cadence_K > 1u &&
            (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
          continue;
        }

        if (const auto *pm = std::get_if<PointMon>(&mon_engines_[mi])) {
          if (cm.istep > 1 &&
              ((pm->m_step + 1u) % static_cast<uint64_t>(cm.istep)) != 0u) {
            record_monitor_engine(mon_engines_[mi], cm, nullptr,
                                  mon_outputs_[mi]);
            continue;
          }
        }

        observe_monitor_sample(cm, mon_sample_buf_);
        record_monitor_engine(mon_engines_[mi], cm, mon_sample_buf_.data(),
                              mon_outputs_[mi]);
      }
    } catch (...) {
      // Roll back any emissions appended by earlier monitors during this
      // aborted tick so drain() only observes cleanly committed ticks 1..N-1.
      for (size_t mi = 0; mi < n_mon; ++mi) {
        mon_outputs_[mi].n_emit = mon_prev_emit_[mi];
        mon_outputs_[mi].times.resize(mon_prev_times_[mi]);
        mon_outputs_[mi].data.resize(mon_prev_data_[mi]);
      }
      terminal_error_ = true;
      throw;
    }
  }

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
  std::vector<std::vector<float>> ext_drive_;
  std::vector<std::vector<float>> node_masks_;
  std::vector<uint8_t> has_node_mask_;
  std::vector<std::vector<float>> mutable_derived_;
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
  std::vector<float> csr_vec_buf_;
  std::vector<float> ps_theta_col_buf_;
  std::vector<float> ps_c0_buf_;
  std::vector<float> gthr_buf_;
  std::vector<float> xi_tgt_buf_;
  std::vector<float> cx_buf_;
  std::vector<float> v_buf_;
  std::vector<float> diag_ps_buf_;
  std::vector<float> node_obs_buf_;
  std::vector<float> mon_sample_buf_;
};

}  // namespace tvb::ir
