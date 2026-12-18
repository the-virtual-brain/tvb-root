#pragma once
/// @file tvb_neural_ode_desc.hpp
/// @brief Plain-C POD descriptor for built-in Neural ODE neural mass kernels.
///
/// Safe to include at file scope before `namespace {}` in multi-ISA
/// translation units (`tvb_isa_sse42.cpp`, `tvb_isa_avx2.cpp`) as well as
/// baseline IR headers. Zero STL / heap / Python dependencies.

#ifndef TVB_ISA_ISOLATED_TU
#include <cstdint>
#endif

#ifndef TVB_NEURAL_ODE_DESC_DEFINED
#define TVB_NEURAL_ODE_DESC_DEFINED

#ifdef __cplusplus
extern "C" {
#endif

/// @addtogroup tvb_models
/// @{

/// Capacity bounds for stack-allocated Neural ODE MLP kernels.
enum {
  TVB_NEURAL_ODE_MAX_LAYERS = 8,
  TVB_NEURAL_ODE_MAX_WIDTH = 128,
  TVB_NEURAL_ODE_MAX_IN = 64,
  TVB_NEURAL_ODE_MAX_OUT = 32
};

/// C ABI activation codes matching `tvb::ir::NeuralOdeActivation`.
enum {
  TVB_NODE_ACT_TANH = 0,
  TVB_NODE_ACT_SILU = 1,
  TVB_NODE_ACT_LEAKY_RELU = 2,
  TVB_NODE_ACT_SOFTPLUS = 3,
  TVB_NODE_ACT_ELU = 4
};

/// @brief Plain-C POD descriptor for an MLP Neural ODE neural mass kernel.
struct tvb_neural_ode_desc {
  /// Number of state variables (`dims[n_layers]`).
  int32_t n_svar;
  /// Number of coupling variables.
  int32_t n_cvar;
  /// Number of local-coupling channels.
  int32_t n_lc;
  /// Number of scalar node parameters.
  int32_t n_parm;
  /// Number of affine layers (`n_hidden + 1`), in `[1, TVB_NEURAL_ODE_MAX_LAYERS]`.
  int32_t n_layers;  // number of affine layers (n_hidden + 1), in [1, TVB_NEURAL_ODE_MAX_LAYERS]
  /// Layer widths (`dims[0] = d_in`, `dims[n_layers] = n_svar`).
  int32_t dims[TVB_NEURAL_ODE_MAX_LAYERS + 1];  // dims[0] = d_in, dims[n_layers] = n_svar
  /// Weight matrix offsets in the flat weights array per layer.
  int32_t w_offsets[TVB_NEURAL_ODE_MAX_LAYERS];
  /// Bias vector offsets in the flat weights array per layer.
  int32_t b_offsets[TVB_NEURAL_ODE_MAX_LAYERS];
  /// Total number of scalar weights and biases across all layers.
  int32_t total_weights;
  /// Activation code (`TVB_NODE_ACT_*`).
  int32_t activation;
  /// Negative slope for LeakyReLU / ELU alpha.
  float leaky_slope;
  /// Non-zero when input z-score normalization (`in_mean`, `in_inv_std`) is active.
  int32_t has_in_norm;
  /// Non-zero when output affine denormalization (`out_scale`, `out_bias`) is active.
  int32_t has_out_norm;
  /// Optional input mean vector (`nullptr` or length `dims[0]`).
  const float *in_mean;     // nullptr or length dims[0]
  /// Optional input inverse-std vector (`nullptr` or length `dims[0]`).
  const float *in_inv_std;  // nullptr or length dims[0]
  /// Optional output scale vector (`nullptr` or length `n_svar`).
  const float *out_scale;   // nullptr or length n_svar
  /// Optional output bias vector (`nullptr` or length `n_svar`).
  const float *out_bias;    // nullptr or length n_svar
};

/// @}

#ifdef __cplusplus
}
#endif

#endif  // TVB_NEURAL_ODE_DESC_DEFINED
