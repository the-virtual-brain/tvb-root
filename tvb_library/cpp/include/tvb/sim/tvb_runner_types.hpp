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
/// @file tvb_runner_types.hpp
/// @brief Value types (@ref tvb::ir::IrCheckpoint, @ref tvb::ir::BoldMonitorState,
///        @ref tvb::ir::ProjectionMonitorState) for @ref tvb::ir::IrRunner.

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/tvb_abi.hpp"
#include "../core/tvb_rng.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_monitor_engines.hpp"

namespace tvb::ir {

/// @addtogroup tvb_sim
/// @{

/// @brief Serializable snapshot of full @ref IrRunner neural, RNG, and monitor state.
struct IrCheckpoint {
  /// Binary serialization format version for `to_bytes()` / `from_bytes()`.
  static constexpr uint32_t kFormatVersion = 5u;

  /// @brief Per-subnetwork stochastic noise state captured in a checkpoint.
  struct SubnetNoiseCheckpoint {
    bool has_noise_rt = false;         ///< True when stochastic noise runtime is active for this subnet.
    tvb::NumPyMT19937State mt_state{}; ///< Snapshot of the NumPy MT19937 PRNG state.
    std::vector<double> ou_eta;        ///< Colored Ornstein-Uhlenbeck `eta` buffer (empty for white noise).
  };

  uint32_t format_version = kFormatVersion; ///< Checkpoint binary schema version.
  uint32_t ir_version = kIrVersion;         ///< Compiled network IR version tag.
  uint64_t network_hash = 0;                ///< Structural FNV-1a hash of @ref CompiledNetwork.
  uint64_t plan_hash = 0;                   ///< Structural FNV-1a hash of @ref MonitorPlan.
  uint64_t t_abs = 0;                       ///< Global master step counter at snapshot time.
  uint64_t stim_step = 0;                   ///< Global stimulus step counter at snapshot time.
  std::vector<uint64_t> subnet_kernel_fingerprints; ///< Per-subnet model kernel FNV-1a fingerprints.
  std::vector<std::vector<float>> states;           ///< Per-subnet state tensors `(n_svar, n_nodes, n_modes)`.
  std::vector<std::vector<float>> hist_rings;       ///< Per-subnet circular delay history rings.
  std::vector<uint64_t> subnet_steps;               ///< Per-subnet local step counters.
  std::vector<SubnetNoiseCheckpoint> subnet_noises; ///< Per-subnet stochastic noise states.
  std::vector<std::vector<uint8_t>> monitor_blobs;  ///< Per-monitor serialized engine state blobs.
  std::vector<DrainOutput> monitor_outputs;         ///< Un-drained accumulated monitor outputs.
  std::vector<std::vector<float>> state_comps;      ///< Per-subnet Neumaier float32 compensation buffers.

  /// @brief Serialize checkpoint into canonical little-endian TVBC bytes.
  /// @return Canonical little-endian checkpoint byte buffer.
  /// @throws std::invalid_argument On mismatched per-subnet vector lengths.
  std::vector<uint8_t> to_bytes() const {
    if (states.size() != hist_rings.size() ||
        states.size() != subnet_steps.size() ||
        states.size() != subnet_noises.size() ||
        states.size() != subnet_kernel_fingerprints.size()) {
      throw std::invalid_argument(
          "IrCheckpoint::to_bytes: mismatched subnet vector lengths");
    }
    bool has_any_comp = false;
    for (const auto &cv : state_comps) {
      if (!cv.empty()) {
        has_any_comp = true;
        break;
      }
    }
    if (has_any_comp && state_comps.size() != states.size()) {
      throw std::invalid_argument(
          "IrCheckpoint::to_bytes: mismatched state_comps vector length");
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

    if (has_any_comp) {
      out.push_back('C');
      out.push_back('M');
      out.push_back('P');
      out.push_back('1');
      for (size_t s = 0; s < states.size(); ++s) {
        push_f32_vec(state_comps[s]);
      }
    }

    return out;
  }

  /// @brief Deserialize an @ref IrCheckpoint from canonical little-endian TVBC bytes.
  /// @param data Pointer to serialized checkpoint bytes.
  /// @param len Buffer length in bytes.
  /// @return Validated @ref IrCheckpoint instance.
  /// @throws std::invalid_argument On bad magic/version, truncated payload, or trailing bytes.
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

    if (len - off >= 4u && data[off] == 'C' && data[off + 1] == 'M' &&
        data[off + 2] == 'P' && data[off + 3] == '1') {
      off += 4u;
      ckpt.state_comps.resize(n_sn);
      for (uint32_t s = 0; s < n_sn; ++s) {
        ckpt.state_comps[s] = read_f32_vec("state_comp");
        for (float v : ckpt.state_comps[s]) {
          if (!std::isfinite(v)) {
            throw std::invalid_argument(
                "IrCheckpoint::from_bytes: state_comp contains non-finite value");
          }
        }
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
/// @brief Exported internal stock buffers and counters for an HRF BOLD monitor.
struct BoldMonitorState {
  std::vector<double> hrf_stock;      ///< Circular HRF stock `(hrf_len, n_voi, src_n_nodes, n_modes)`.
  std::vector<double> interim_stock;  ///< 4 ms interim stock `(interim_istep, n_voi, src_n_nodes, n_modes)`.
  uint64_t m_step = 0u;               ///< Monitor step counter.
  int interim_count = 0;              ///< Samples accumulated in current interim block.
  int hrf_len = 0;                    ///< Number of HRF kernel taps.
  int interim_istep = 0;              ///< Monitor steps per 4 ms interim push.
  int n_voi = 0;                      ///< Number of observed VOIs.
  int src_n_nodes = 0;                ///< Source spatial node/vertex count.
  int n_modes = 1;                    ///< Output mode count.
};

/// @brief Exported accumulator and observation-noise RNG state for a projection monitor.
struct ProjectionMonitorState {
  std::vector<double> accum;          ///< Windowed projection accumulator `(n_voi, n_sensors)`.
  int accum_count = 0;                ///< Samples accumulated in current window.
  uint64_t m_step = 0u;               ///< Monitor step counter.
  bool has_mt = false;                ///< True when MT19937 PRNG state is populated.
  tvb::NumPyMT19937State mt_state{};  ///< Snapshot of MT19937 PRNG state.
  uint64_t philox_step = 0u;          ///< Philox4x32 step counter.
  std::vector<double> ou_eta;         ///< Colored OU noise state `(n_sensors, n_voi)` or empty.
  int n_voi = 0;                      ///< Number of observed VOIs.
  int n_sensors = 0;                  ///< Number of output sensors.
};

/// @}

}  // namespace tvb::ir
