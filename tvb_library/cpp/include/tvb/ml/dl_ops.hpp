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

/// @file dl_ops.hpp
/// @brief 20-op PR #820 autodiff training-tape ABI shared across CPU, WGSL,
///        Metal, and WebGPU backends (pure C++17, zero external dependencies).

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tvb::ml::dl {

/// @addtogroup tvb_ml
/// @{

/// @name 20-op pipeline IDs (matching shaders_dl/00..19 bit-for-bit)
/// @{
inline constexpr uint32_t PID_UN = 0u;
inline constexpr uint32_t PID_BIN = 1u;
inline constexpr uint32_t PID_LN = 2u;
inline constexpr uint32_t PID_LN_BWD = 3u;
inline constexpr uint32_t PID_SMAX = 4u;
inline constexpr uint32_t PID_GEMM = 5u;
inline constexpr uint32_t PID_ROPE = 6u;
inline constexpr uint32_t PID_XFER_EMB = 7u;
inline constexpr uint32_t PID_XENT = 8u;
inline constexpr uint32_t PID_RED_AXIS = 9u;
inline constexpr uint32_t PID_TRANSPOSE = 10u;
inline constexpr uint32_t PID_ADAMW = 11u;
inline constexpr uint32_t PID_CONV2D_3X3 = 12u;
inline constexpr uint32_t PID_MAXPOOL2D_2X2 = 13u;
inline constexpr uint32_t PID_FOVEA_POLAR = 14u;
inline constexpr uint32_t PID_CONN_KL = 15u;
inline constexpr uint32_t PID_HAZARD_NLL = 16u;
inline constexpr uint32_t PID_EXPECTED_RT = 17u;
inline constexpr uint32_t PID_RL_LIK = 18u;
inline constexpr uint32_t PID_BOLD_STEP = 19u;
inline constexpr uint32_t N_PIDS = 20u;
/// @}

/// Human-readable names for the 20 DL tape pipeline IDs.
inline constexpr std::array<const char *, N_PIDS> PID_NAMES = {
    "un",
    "bin",
    "ln",
    "ln_bwd",
    "smax",
    "gemm",
    "rope",
    "xfer_emb",
    "xent",
    "red_axis",
    "transpose",
    "adamw",
    "conv2d_3x3",
    "maxpool2d_2x2",
    "fovea_polar",
    "conn_kl",
    "hazard_nll",
    "expected_rt",
    "rl_lik",
    "bold_step",
};

/// Common accumulate flag bit OR'd into sub-op / mode words.
inline constexpr uint32_t ACC = 256u;

/// @name Op 0: PID_UN sub-ops (bit 8 = ACC)
/// @{
inline constexpr uint32_t U_AFFINE = 0u;
inline constexpr uint32_t U_TANH = 1u;
inline constexpr uint32_t U_RELU = 2u;
inline constexpr uint32_t U_GELU = 3u;
inline constexpr uint32_t U_SIGMOID = 4u;
inline constexpr uint32_t U_SILU = 5u;
inline constexpr uint32_t U_EXP = 6u;
inline constexpr uint32_t U_LOG = 7u;
inline constexpr uint32_t U_SQUARE = 8u;
inline constexpr uint32_t U_SQRT = 9u;
inline constexpr uint32_t U_SOFTPLUS = 10u;
/// @}

/// @name Op 1: PID_BIN sub-ops (bit 8 = ACC)
/// @{
inline constexpr uint32_t B_ADD = 0u;
inline constexpr uint32_t B_SUB = 1u;
inline constexpr uint32_t B_MUL = 2u;
inline constexpr uint32_t B_DIV = 3u;
inline constexpr uint32_t B_TANH_BWD = 4u;
inline constexpr uint32_t B_RELU_BWD = 5u;
inline constexpr uint32_t B_GELU_BWD = 6u;
inline constexpr uint32_t B_SIG_BWD = 7u;
inline constexpr uint32_t B_SILU_BWD = 8u;
inline constexpr uint32_t B_SOFTPLUS_BWD = 9u;
/// @}

/// @name Op 4: PID_SMAX mode_flags bits
/// @{
inline constexpr uint32_t SMAX_FWD = 0u;
inline constexpr uint32_t SMAX_BWD = 1u;
inline constexpr uint32_t SMAX_CAUSAL = 2u;
/// @}

/// @name Op 5: PID_GEMM flag bits
/// @{
inline constexpr uint32_t G_TA = 1u;
inline constexpr uint32_t G_TB = 2u;
inline constexpr uint32_t G_ACC = 4u;
inline constexpr uint32_t G_BCAST_A = 8u;
inline constexpr uint32_t G_BCAST_B = 16u;
/// @}

/// @name Op 7: PID_XFER_EMB modes
/// @{
inline constexpr uint32_t X_STATIC_TO_SIM = 0u;
inline constexpr uint32_t X_SIM_TO_OUT = 1u;
inline constexpr uint32_t X_SIM_TO_SIM = 2u;
inline constexpr uint32_t X_EMB_GATHER = 3u;
inline constexpr uint32_t X_EMB_SCATTER_ADD = 4u;
/// @}

/// Default LayerNorm epsilon.
inline constexpr float LN_EPS = 1e-5f;
/// Maximum number of uint32 arguments per command.
inline constexpr uint32_t MAX_ARGS = 12u;
/// Push-constant stride in uint32 words per packed command.
inline constexpr uint32_t PC_WORDS = 16u;
/// Sentinel offset indicating an omitted optional tensor/bias buffer.
inline constexpr uint32_t NO_BIAS = 0xFFFFFFFFu;

/// @brief Pack a float32 scalar into its IEEE-754 uint32 bit representation.
/// @param x Scalar float value to reinterpret.
/// @return IEEE-754 bit pattern as `uint32_t`.
inline uint32_t fbits(float x) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

/// @brief Unpack an IEEE-754 uint32 bit pattern into a float32 scalar.
/// @param u IEEE-754 bit pattern.
/// @return Decoded `float` value.
inline float bits_f(uint32_t u) noexcept {
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

/// @brief One DL tape command with optional per-iteration argument patching hook.
struct Cmd {
  /// Callback invoked with `(iter_idx, args)` to patch per-iteration command arguments.
  using PatchFn = std::function<void(uint32_t, std::array<uint32_t, MAX_ARGS> &)>;

  /// Pipeline ID (`PID_UN` .. `PID_BOLD_STEP`).
  uint32_t pid = 0u;
  /// Fixed 12-word command argument array passed to CPU/GPU dispatchers.
  std::array<uint32_t, MAX_ARGS> args{};
  /// Total work-item dispatch count (clamped to `>= 1`).
  uint32_t total = 1u;
  /// Optional per-iteration argument patching callback.
  PatchFn patch{};

  /// @brief Default-construct an empty command (`pid = 0`, `total = 1`).
  Cmd() = default;

  /// @brief Construct a command from an initializer list of `uint32_t` arguments.
  /// @param p Pipeline ID (`PID_*`).
  /// @param a Argument list (at most `MAX_ARGS == 12` elements).
  /// @param tot Total dispatch work-item count (`0` is normalized to `1`).
  /// @param patch_fn Optional per-iteration argument patching callback.
  /// @throws std::invalid_argument If `a.size() > MAX_ARGS`.
  Cmd(uint32_t p, std::initializer_list<uint32_t> a, uint32_t tot = 1u,
      PatchFn patch_fn = {})
      : pid(p), total(tot > 0u ? tot : 1u), patch(std::move(patch_fn)) {
    if (a.size() > MAX_ARGS) {
      throw std::invalid_argument("Cmd: args count exceeds MAX_ARGS=12");
    }
    size_t idx = 0u;
    for (uint32_t v : a) {
      args[idx++] = v;
    }
  }

  /// @brief Construct a command from a vector of `uint32_t` arguments.
  /// @param p Pipeline ID (`PID_*`).
  /// @param a Argument vector (at most `MAX_ARGS == 12` elements).
  /// @param tot Total dispatch work-item count (`0` is normalized to `1`).
  /// @param patch_fn Optional per-iteration argument patching callback.
  /// @throws std::invalid_argument If `a.size() > MAX_ARGS`.
  Cmd(uint32_t p, const std::vector<uint32_t> &a, uint32_t tot = 1u,
      PatchFn patch_fn = {})
      : pid(p), total(tot > 0u ? tot : 1u), patch(std::move(patch_fn)) {
    if (a.size() > MAX_ARGS) {
      throw std::invalid_argument("Cmd: args count exceeds MAX_ARGS=12");
    }
    for (size_t i = 0u; i < a.size(); ++i) {
      args[i] = a[i];
    }
  }

  /// @brief Construct a command from a fixed-size 12-word argument array.
  /// @param p Pipeline ID (`PID_*`).
  /// @param a Fixed 12-word argument array.
  /// @param tot Total dispatch work-item count (`0` is normalized to `1`).
  /// @param patch_fn Optional per-iteration argument patching callback.
  Cmd(uint32_t p, const std::array<uint32_t, MAX_ARGS> &a, uint32_t tot = 1u,
      PatchFn patch_fn = {})
      : pid(p), args(a), total(tot > 0u ? tot : 1u), patch(std::move(patch_fn)) {}
};

/// @brief Packed command metadata and push-constant tables matching GPU/CPU ABI.
struct PackedCmds {
  std::vector<uint32_t> meta;  ///< Row-major [n_cmds, 4] uint32 dispatch metadata.
  std::vector<uint32_t> pc;    ///< Row-major [n_cmds, 16] uint32 push-constant args.
  size_t n_cmds = 0u;          ///< Number of packed commands after expansion.
};

/// @brief Pack a command sequence into `(meta: u32[n, 4], pc: u32[n, 16])`.
///
/// Expands non-accumulating `PID_FOVEA_POLAR` mode 2 by prepending a zero-fill
/// `PID_UN` command over the destination image gradient buffer.
/// @param cmds Input DL command sequence.
/// @param max_wg_x Maximum workgroup grid count along X used to clamp dispatch metadata.
/// @return Packed GPU/CPU command buffers.
/// @throws std::overflow_error If expanded `PID_FOVEA_POLAR` element count exceeds `uint32_t`.
inline PackedCmds pack_cmds(const std::vector<Cmd> &cmds,
                            uint32_t max_wg_x = 65535u) {
  std::vector<Cmd> expanded;
  expanded.reserve(cmds.size());
  for (const Cmd &c : cmds) {
    if (c.pid == PID_FOVEA_POLAR) {
      const uint32_t mode_acc = c.args[0];
      if ((mode_acc & 0xFFu) == 2u && (mode_acc & ACC) == 0u) {
        const uint32_t odest = c.args[4];
        const uint64_t n_img = static_cast<uint64_t>(c.args[5]) *
                               static_cast<uint64_t>(c.args[6]) *
                               static_cast<uint64_t>(c.args[7]) *
                               static_cast<uint64_t>(c.args[8]);
        if (n_img > 0u) {
          if (n_img > 0xFFFFFFFFull) {
            throw std::overflow_error(
                "pack_cmds: fovea_polar element count exceeds uint32_t");
          }
          const uint32_t n_u32 = static_cast<uint32_t>(n_img);
          expanded.emplace_back(
              PID_UN,
              std::array<uint32_t, MAX_ARGS>{odest, odest, n_u32, U_AFFINE, 0u,
                                             0u},
              n_u32);
        }
      }
    }
    expanded.push_back(c);
  }

  PackedCmds out;
  out.n_cmds = expanded.size();
  out.meta.assign(out.n_cmds * 4u, 0u);
  out.pc.assign(out.n_cmds * PC_WORDS, 0u);
  for (size_t i = 0u; i < out.n_cmds; ++i) {
    const Cmd &c = expanded[i];
    const uint64_t wg = (static_cast<uint64_t>(c.total) + 63ull) / 64ull;
    const uint32_t wg_clamped =
        (wg < static_cast<uint64_t>(max_wg_x)) ? static_cast<uint32_t>(wg)
                                               : max_wg_x;
    out.meta[i * 4u + 0u] = c.pid;
    out.meta[i * 4u + 1u] = wg_clamped;
    out.meta[i * 4u + 2u] = static_cast<uint32_t>(i);
    out.meta[i * 4u + 3u] = 0u;
    for (size_t k = 0u; k < MAX_ARGS; ++k) {
      out.pc[i * PC_WORDS + k] = c.args[k];
    }
    out.pc[i * PC_WORDS + 12u] = c.total;
  }
  return out;
}

/// @}

}  // namespace tvb::ml::dl
