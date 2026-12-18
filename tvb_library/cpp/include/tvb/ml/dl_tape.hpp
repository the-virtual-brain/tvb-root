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

/// @file dl_tape.hpp
/// Pure C++17 20-op DL tape graph recorder with reverse-mode autodiff and
/// CPU tape executor (with BLAS/Accelerate dispatch via tvb_linalg.hpp).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "dl_ops.hpp"

namespace tvb::ml::dl {

/// @addtogroup tvb_ml
/// @{

/// @brief Reference-counted descriptor pointing to a contiguous slice in the `sim` arena.
class DlTensor {
 public:
  /// @brief Shared mutable tensor metadata and optional gradient handle.
  struct State {
    /// Word offset inside the `sim` arena.
    uint32_t off = 0u;
    /// Tensor shape dimensions.
    std::vector<int64_t> shape;
    /// Total number of float32 elements (`prod(shape)`).
    size_t size = 1u;
    /// Whether this tensor participates in reverse-mode gradient accumulation.
    bool rg = false;
    /// Optional human-readable tensor label.
    std::string name;
    /// Shared gradient state allocated by `DlGraph::seal()` / `DlGraph::tensor()`.
    std::shared_ptr<State> grad;
  };

  /// @brief Default-construct an empty (invalid) tensor descriptor.
  DlTensor() = default;

  /// @brief Construct a tensor descriptor referencing `sim[off : off + prod(shape)]`.
  /// @param off Base word offset in the `sim` arena.
  /// @param shape Tensor shape dimensions.
  /// @param rg Whether gradients are required.
  /// @param name Optional tensor name.
  DlTensor(uint32_t off, std::vector<int64_t> shape, bool rg = false,
           std::string name = "");

  /// @brief Wrap an existing shared state pointer.
  /// @param state Shared tensor metadata pointer (may be null for invalid handle).
  explicit DlTensor(std::shared_ptr<State> state) : state_(std::move(state)) {}

  /// @brief Return `true` if this descriptor points to a valid tensor state.
  bool valid() const noexcept { return static_cast<bool>(state_); }

  /// @brief Word offset inside the `sim` arena.
  uint32_t off() const noexcept { return state_ ? state_->off : 0u; }

  /// @brief Tensor shape dimensions.
  const std::vector<int64_t> &shape() const;

  /// @brief Total element count (product of `shape`, or `0` if invalid).
  size_t size() const noexcept { return state_ ? state_->size : 0u; }

  /// @brief Whether this tensor requires gradient accumulation.
  bool rg() const noexcept { return state_ ? state_->rg : false; }

  /// @brief Optional human-readable tensor name.
  const std::string &name() const;

  /// @brief Return `true` if a gradient tensor has been allocated for this tensor.
  bool has_grad() const noexcept { return state_ && static_cast<bool>(state_->grad); }

  /// @brief Return the gradient tensor descriptor (invalid if `!has_grad()`).
  DlTensor grad() const noexcept {
    return state_ ? DlTensor(state_->grad) : DlTensor{};
  }

  /// @brief Update the tensor shape (keeping total element count unchanged).
  /// @param shape New shape whose product must match `size()`.
  void set_shape(std::vector<int64_t> shape);

  /// @brief Update the requires-grad flag.
  /// @param rg New requires-grad value.
  void set_rg(bool rg) noexcept {
    if (state_) state_->rg = rg;
  }

  /// @brief Assign the gradient tensor descriptor.
  /// @param g Gradient tensor handle.
  void set_grad(const DlTensor &g) noexcept {
    if (state_) state_->grad = g.state_;
  }

  /// @brief Access the underlying shared state pointer.
  const std::shared_ptr<State> &state() const noexcept { return state_; }

 private:
  std::shared_ptr<State> state_;
};

/// @brief Compiled multi-iteration DL command tape ready for CPU or GPU execution.
struct DlTape {
  /// Setup commands executed once before the training loop.
  std::vector<Cmd> pre;
  /// Per-iteration forward/backward/optimizer commands executed `n_iter` times.
  std::vector<Cmd> iter_cmds;
  /// Teardown/export commands executed once after the training loop.
  std::vector<Cmd> post;
  /// Number of training iterations encoded in the tape.
  uint32_t n_iter = 1u;
  /// Flattened per-iteration static input data `[n_iter * data_block]`.
  std::vector<float> static_data;
  /// Initial parameter values `[0, P)` loaded into `sim` at startup.
  std::vector<float> sim_init;
  /// Total `sim` arena size in float32 words.
  uint32_t sim_total = 0u;
  /// Total Adam moment buffer size (`2 * P` float32 words).
  uint32_t mf_total = 0u;
  /// Total output buffer capacity in float32 words.
  uint32_t out_total = 0u;
  /// Total number of trainable parameter float32 words.
  uint32_t P = 0u;
  /// Optional final output slice offset in `sim` copied to `out`.
  std::optional<uint32_t> final_out_off;

  /// @brief Expand `pre + n_iter * iter_cmds + post`, applying per-iteration patch hooks.
  std::vector<Cmd> expand() const;

  /// @brief Return the total expanded command count.
  size_t n_cmds() const noexcept;
};

/// @brief Execution result returned by @ref run_dl_tape_cpu.
struct DlCpuResult {
  /// Exported output buffer (per-iteration losses, optional parameters, optional final tensor).
  std::vector<float> out;
  /// Final `sim` arena state after tape execution.
  std::vector<float> arena;
  /// Backend identifier string (default `"cpu"`).
  std::string device_used = "cpu";
  /// Human-readable CPU/device descriptor.
  std::string device_name;
};

/// @brief Execute a packed 20-op command tape on the CPU using C++17 kernels
///        and CBLAS/Accelerate dispatch for large GEMMs.
/// @param static_data Per-iteration static input blocks flattened in host memory.
/// @param static_len Length of @p static_data in float32 elements.
/// @param sim_init Initial contents of the parameter segment `[0, P)`.
/// @param sim_init_len Length of @p sim_init in float32 elements.
/// @param meta Packed dispatch metadata table `[n_cmds, 4]`.
/// @param n_cmds Total number of commands across all iterations.
/// @param pc Packed push-constant table `[n_cmds, 16]`.
/// @param sim_total Total float32 arena capacity required by the tape.
/// @param mf_total Adam first/second moment buffer size (at least `2 * P`).
/// @param out_total Output buffer capacity in float32 elements.
/// @param n_iter Number of training iterations encoded in @p meta / @p pc.
/// @return @ref DlCpuResult containing output scalars and final `sim` arena.
/// @throws std::invalid_argument On unknown opcodes or sub-ops.
/// @throws std::out_of_range If any command accesses outside allocated buffers.
DlCpuResult run_dl_tape_cpu(const float *static_data, size_t static_len,
                            const float *sim_init, size_t sim_init_len,
                            const uint32_t *meta, size_t n_cmds,
                            const uint32_t *pc, uint32_t sim_total,
                            uint32_t mf_total, uint32_t out_total,
                            uint32_t n_iter = 1u);

/// @brief Convenience overload executing a compiled @ref DlTape directly on the CPU.
/// @param tape Compiled multi-iteration tape built by @ref DlGraph::build.
/// @return @ref DlCpuResult containing output scalars and final `sim` arena.
DlCpuResult run_dl_tape_cpu(const DlTape &tape);

/// @brief Imperative tape graph recorder with bump-allocated arena and
///        reverse-mode VJP emission over the 20-op PR #820 ABI.
/// @ingroup tvb_ml
///
/// Non-copyable and move-safe (backward closures accept `DlGraph &` explicitly
/// instead of capturing `this`).
class DlGraph {
 public:
  /// @brief Construct an empty graph recorder.
  DlGraph() = default;

  DlGraph(const DlGraph &) = delete;
  DlGraph &operator=(const DlGraph &) = delete;

  /// @brief Move-construct a graph recorder safely without dangling closures.
  DlGraph(DlGraph &&) noexcept = default;

  /// @brief Move-assign a graph recorder safely without dangling closures.
  DlGraph &operator=(DlGraph &&) noexcept = default;

  /// @brief Register a differentiable parameter tensor before `seal()`.
  /// @param name Human-readable parameter identifier.
  /// @param shape Tensor shape dimensions.
  /// @param init Initial values matching `prod(shape)`.
  /// @return Parameter @ref DlTensor handle.
  /// @throws std::runtime_error If called after `seal()`.
  /// @throws std::invalid_argument If `init.size()` mismatches `shape`.
  DlTensor param(const std::string &name, const std::vector<int64_t> &shape,
                 const std::vector<float> &init);

  /// @brief Freeze parameter declarations and allocate the gradient block `[P, 2P)`.
  /// @throws std::overflow_error If gradient block overflows `uint32_t` arena bounds.
  void seal();

  /// Allocates a temporary or activation tensor in the `sim` arena after `seal()`.
  DlTensor tensor(const std::vector<int64_t> &shape, const std::string &name = "",
                  bool rg = false);

  /// Registers a per-iteration static input tensor loaded via `X_STATIC_TO_SIM`.
  DlTensor data(const std::string &name, const std::vector<int64_t> &shape);

  /// Locks the per-iteration static block stride.
  void finalize_data();

  /// Emits a zero-fill command over `sim[off : off + n]`.
  void zero(uint32_t off, uint32_t n);

  /// Emits a constant fill command over `sim[off : off + n]`.
  void fill(uint32_t off, uint32_t n, float val);

  /// Returns a differentiable zero-copy view into `t` at element offset `elem_off`.
  DlTensor view(const DlTensor &t, size_t elem_off,
                const std::vector<int64_t> &shape);

  /// Concatenates flattened tensors contiguously into a single tensor.
  DlTensor concat(const std::vector<DlTensor> &tensors,
                  std::optional<std::vector<int64_t>> shape = std::nullopt,
                  const std::string &name = "");

  /// Applies a unary sub-op (`U_*`) with optional `alpha` and `beta`.
  DlTensor unary(const DlTensor &x, uint32_t op, float alpha = 1.0f,
                 float beta = 0.0f, const std::string &name = "");

  /// Applies a named unary sub-op (`"tanh"`, `"relu"`, `"gelu"`, etc.).
  DlTensor unary(const DlTensor &x, const std::string &op, float alpha = 1.0f,
                 float beta = 0.0f, const std::string &name = "");

  /// Applies a named activation (`"tanh"`, `"relu"`, `"gelu"`, `"sigmoid"`, `"silu"`, `"softplus"`).
  DlTensor act(const DlTensor &x, const std::string &kind,
               const std::string &name = "");

  /// Scales tensor `a` by scalar `alpha`.
  DlTensor scale(const DlTensor &a, float alpha, const std::string &name = "");

  /// Elementwise `exp(x)`.
  DlTensor exp(const DlTensor &x, const std::string &name = "");

  /// Elementwise `log(x)`.
  DlTensor log(const DlTensor &x, const std::string &name = "");

  /// Elementwise `x * x`.
  DlTensor square(const DlTensor &x, const std::string &name = "");

  /// Elementwise `sqrt(x)`.
  DlTensor sqrt(const DlTensor &x, const std::string &name = "");

  /// Applies a binary sub-op (`B_*`) with trailing-suffix broadcast support.
  DlTensor binary(const DlTensor &a, const DlTensor &b, uint32_t op,
                  float alpha = 1.0f, const std::string &name = "");

  /// Applies a named binary sub-op (`"add"`, `"sub"`, `"mul"`, `"div"`).
  DlTensor binary(const DlTensor &a, const DlTensor &b, const std::string &op,
                  float alpha = 1.0f, const std::string &name = "");

  /// Elementwise `a + alpha * b`.
  DlTensor add(const DlTensor &a, const DlTensor &b, float alpha = 1.0f,
               const std::string &name = "");

  /// Elementwise `a - alpha * b`.
  DlTensor sub(const DlTensor &a, const DlTensor &b, float alpha = 1.0f,
               const std::string &name = "");

  /// Elementwise `alpha * a * b`.
  DlTensor mul(const DlTensor &a, const DlTensor &b, float alpha = 1.0f,
               const std::string &name = "");

  /// Elementwise `alpha * a / b`.
  DlTensor div(const DlTensor &a, const DlTensor &b, float alpha = 1.0f,
               const std::string &name = "");

  /// Batched matrix multiplication `alpha * op(A) @ op(B)` (or accumulate into `out`).
  DlTensor matmul(const DlTensor &A, const DlTensor &B, uint32_t M, uint32_t N,
                  uint32_t K, uint32_t batch = 1u, bool tA = false,
                  bool tB = false, float alpha = 1.0f, bool bcast_a = false,
                  bool bcast_b = false, const std::string &name = "",
                  std::optional<DlTensor> out = std::nullopt);

  /// In-place `C += alpha * op(A) @ op(B)` preserving `C` identity for CoW autodiff.
  DlTensor matmul_acc(const DlTensor &C, const DlTensor &A, const DlTensor &B,
                      uint32_t M, uint32_t N, uint32_t K, uint32_t batch = 1u,
                      bool tA = false, bool tB = false, float alpha = 1.0f,
                      bool bcast_a = false, bool bcast_b = false);

  /// Linear layer `x @ W (+ b)`.
  DlTensor linear(const DlTensor &x, const DlTensor &W,
                  std::optional<DlTensor> b = std::nullopt,
                  const std::string &name = "");

  /// Swaps axes 1 and 2 of `(D0, D1, D2, D3)` or transposes a 2D/4D tensor.
  DlTensor transpose(const DlTensor &x, const std::string &name = "");

  /// Swaps axes 1 and 2 with explicit 4D decomposition `(D0, D1, D2, D3)`.
  DlTensor transpose(const DlTensor &x, uint32_t D0, uint32_t D1, uint32_t D2,
                     uint32_t D3, const std::string &name = "");

  /// Sum reduction over `axis` (or all elements when `axis` is nullopt) scaled by `scale`.
  DlTensor reduce_sum(const DlTensor &x,
                      std::optional<int64_t> axis = std::nullopt,
                      float scale = 1.0f, bool keepdims = false,
                      const std::string &name = "");

  /// Layer normalization over the last dimension.
  DlTensor layernorm(const DlTensor &x, const DlTensor &gamma,
                     const DlTensor &beta, float eps = LN_EPS,
                     const std::string &name = "");

  /// Scaled softmax (optionally causal) over the last dimension.
  DlTensor softmax(const DlTensor &x, float scale = 1.0f, bool causal = false,
                   uint32_t seq_q = 0u, const std::string &name = "");

  /// Rotary position embedding over 4D `(B, T, H, D)` tensor with even `D`.
  DlTensor rope(const DlTensor &x, float base_freq = 10000.0f,
                uint32_t t_offset = 0u, const std::string &name = "");

  /// Embedding table gather for `(V, D)` table and integer-valued float indices.
  DlTensor embedding(const DlTensor &table, const DlTensor &idx,
                     const std::string &name = "");

  /// @brief Weighted mean cross-entropy loss returning scalar tensor of size 1.
  ///
  /// GPU ABI note: Both `PID_XENT` and `PID_RED_AXIS` carry `w_row = weight / rows`
  /// to match the 20-op Metal/Vulkan/WebGPU shader ABI contract.
  /// @param logits Predicted class logits of shape `(..., classes)` with `rows > 0`.
  /// @param labels Target class indices (integer-valued floats) of shape `(rows,)`.
  /// @param name Optional output tensor name.
  /// @param weight Loss scaling factor applied per batch row mean.
  /// @return Scalar loss tensor of shape `(1,)`.
  /// @throws std::invalid_argument If shape is empty, `classes <= 0`, or `rows == 0`.
  DlTensor xent(const DlTensor &logits, const DlTensor &labels,
                const std::string &name = "loss", float weight = 1.0f);

  /// 2D 3x3 convolution with pad=1 over NCHW tensor `x` and `(C_out, C_in, 3, 3)` weights.
  DlTensor conv2d_3x3(const DlTensor &x, const DlTensor &W,
                      std::optional<DlTensor> b = std::nullopt,
                      uint32_t stride = 1u, const std::string &name = "");

  /// 2x2 max pooling over 3D `(B*C, H, W)` or 4D `(B, C, H, W)` tensor.
  DlTensor maxpool2d_2x2(const DlTensor &x, const std::string &name = "");

  /// Differentiable foveated log-polar bilinear sampler around `gaze (B, 2)`.
  DlTensor fovea_polar(const DlTensor &img, const DlTensor &gaze,
                       uint32_t n_rings, uint32_t n_rays, float r_max = 0.6f,
                       float alpha_r = 1.5f, const std::string &name = "");

  /// @brief Diagonal Gaussian KL divergence `scale * KL(N(mu, exp(lv)) || N(mu0, exp(lv0)))`.
  ///
  /// GPU ABI note: Emits `alloc_(n)` scratch buffers on backward when `mu` or `lv`
  /// does not require gradients so the 20-op `PID_CONN_KL` kernel always receives
  /// valid writable output slices.
  /// @param mu Variational mean tensor.
  /// @param lv Variational log-variance tensor.
  /// @param mu0 Prior mean tensor.
  /// @param lv0 Prior log-variance tensor.
  /// @param scale Scalar multiplier applied to KL terms.
  /// @param name Optional output tensor name.
  /// @return Elementwise KL divergence tensor matching `mu.shape()`.
  /// @throws std::invalid_argument If input tensor element counts differ.
  DlTensor conn_kl(const DlTensor &mu, const DlTensor &lv, const DlTensor &mu0,
                   const DlTensor &lv0, float scale = 1.0f,
                   const std::string &name = "");

  /// Discrete-time survival hazard negative log-likelihood.
  DlTensor hazard_nll(const DlTensor &z, const DlTensor &obs,
                      float scale = 1.0f, const std::string &name = "");

  /// Expected reaction time from discrete-time hazard logits `z`.
  DlTensor expected_rt(const DlTensor &z, float t0 = 0.0f,
                       float dt_rt = 1.0f, const std::string &name = "");

  /// Policy-gradient + entropy-regularized RL action negative log-likelihood.
  DlTensor rl_lik(const DlTensor &logits, const DlTensor &act_adv,
                  float ent_coef = 0.01f, float scale = 1.0f,
                  const std::string &name = "");

  /// Differentiable Balloon-Windkessel BOLD hemodynamic forward step.
  DlTensor bold_step(const DlTensor &state_in, float dt = 0.05f,
                     float kappa = 0.65f, float gamma_bw = 0.41f,
                     float tau = 0.98f, float alpha_bw = 0.32f,
                     float E0 = 0.4f, float V0 = 0.04f,
                     std::optional<DlTensor> u = std::nullopt,
                     const std::string &name = "");

  /// Emits reverse-mode VJP commands starting from `loss` (or last scalar node).
  void backward(std::optional<DlTensor> loss = std::nullopt);

  /// Emits an AdamW optimizer step over `[0, P)` using a per-iteration LR schedule.
  void adam(std::function<float(uint32_t)> lr_fn, float beta1 = 0.9f,
            float beta2 = 0.99f, float eps = 1e-8f, float wd = 0.0f);

  /// Emits an AdamW optimizer step over `[0, P)` with a constant learning rate.
  void adam(float lr, float beta1 = 0.9f, float beta2 = 0.99f,
            float eps = 1e-8f, float wd = 0.0f);

  /// Emits a per-iteration scalar loss export to `out[k]`.
  void log_loss(const DlTensor &loss);

  /// @brief Packages the recorded graph and static data blocks into an executable `DlTape`.
  /// @param static_blocks List of per-step static data maps keyed by tensor name.
  /// @param n_iter Number of training iterations to encode.
  /// @param final_out Optional final tensor copied to `out[n_iter + P : ...]`.
  /// @param store_params Whether to copy `[0, P)` parameters into `out[n_iter : n_iter + P]`.
  /// @return Compiled @ref DlTape ready for @ref run_dl_tape_cpu or GPU execution.
  /// @throws std::runtime_error If called before `seal()`.
  /// @throws std::invalid_argument If a static block key is missing or size mismatches.
  /// @throws std::overflow_error If arena, static block, or output sizes exceed `uint32_t`.
  DlTape build(
      const std::vector<std::map<std::string, std::vector<float>>> &static_blocks,
      uint32_t n_iter, std::optional<DlTensor> final_out = std::nullopt,
      bool store_params = true);

  /// Current bump-allocated arena word count.
  uint32_t cur() const noexcept { return cur_; }

  /// Sealed parameter block size in words (empty optional if not yet sealed).
  std::optional<uint32_t> P() const noexcept { return P_; }

  /// Registered parameter descriptors.
  const std::vector<DlTensor> &params() const noexcept { return params_; }

  /// Registered static data tensor descriptors and per-iteration offsets.
  const std::vector<std::pair<DlTensor, uint32_t>> &data_tensors() const noexcept {
    return data_tensors_;
  }

  /// Recorded command stream.
  const std::vector<Cmd> &cmds() const noexcept { return cmds_; }

 private:
  struct BwdRef {
    uint32_t orig_lo = 0u;
    uint32_t orig_hi = 0u;
    std::shared_ptr<uint32_t> box;
  };

  uint32_t alloc_(size_t n);
  std::shared_ptr<uint32_t> save_for_bwd_(const DlTensor &t);
  void prepare_inplace_write_(const DlTensor &t);
  void emit_(uint32_t pid, std::initializer_list<uint32_t> args, uint32_t total,
             Cmd::PatchFn patch = {});
  void emit_(uint32_t pid, const std::vector<uint32_t> &args, uint32_t total,
             Cmd::PatchFn patch = {});
  void gemm_(uint32_t oa, uint32_t ob, uint32_t oc, uint32_t M, uint32_t N,
             uint32_t K, uint32_t batch, uint32_t fl, float alpha);
  void acc_copy_(uint32_t src_off, uint32_t dst_off, size_t n,
                 float alpha = 1.0f);
  DlTensor g_(const DlTensor &t);
  void emit_bcast_acc_(const DlTensor &src, const DlTensor &dst, size_t n,
                       float alpha = 1.0f);

  uint32_t cur_ = 0u;
  std::vector<Cmd> cmds_;
  std::vector<std::pair<DlTensor, std::function<void(DlGraph &)>>> nodes_;
  std::vector<DlTensor> params_;
  std::vector<std::pair<uint32_t, std::vector<float>>> init_;
  std::optional<uint32_t> P_;
  std::vector<std::pair<DlTensor, uint32_t>> data_tensors_;
  std::vector<std::pair<size_t, uint32_t>> data_cmd_offsets_;
  uint32_t data_block_ = 0u;
  uint32_t blk_stride_ = 0u;
  std::vector<BwdRef> bwd_refs_;
};

/// @}

}  // namespace tvb::ml::dl
