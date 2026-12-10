#pragma once
// Plain-C POD descriptor for built-in Neural ODE neural mass kernels.
//
// Safe to include at file scope before `namespace {}` in B15 multi-ISA
// translation units (tvb_isa_sse42.cpp, tvb_isa_avx2.cpp) as well as baseline
// IR headers.  Zero STL / heap / Python dependencies.

#ifndef TVB_ISA_ISOLATED_TU
#include <cstdint>
#endif

#ifndef TVB_NEURAL_ODE_DESC_DEFINED
#define TVB_NEURAL_ODE_DESC_DEFINED

#ifdef __cplusplus
extern "C" {
#endif

enum {
  TVB_NEURAL_ODE_MAX_LAYERS = 8,
  TVB_NEURAL_ODE_MAX_WIDTH = 128,
  TVB_NEURAL_ODE_MAX_IN = 64,
  TVB_NEURAL_ODE_MAX_OUT = 32
};

enum {
  TVB_NODE_ACT_TANH = 0,
  TVB_NODE_ACT_SILU = 1,
  TVB_NODE_ACT_LEAKY_RELU = 2,
  TVB_NODE_ACT_SOFTPLUS = 3,
  TVB_NODE_ACT_ELU = 4
};

struct tvb_neural_ode_desc {
  int32_t n_svar;
  int32_t n_cvar;
  int32_t n_lc;
  int32_t n_parm;
  int32_t n_layers;  // number of affine layers (n_hidden + 1), in [1, TVB_NEURAL_ODE_MAX_LAYERS]
  int32_t dims[TVB_NEURAL_ODE_MAX_LAYERS + 1];  // dims[0] = d_in, dims[n_layers] = n_svar
  int32_t w_offsets[TVB_NEURAL_ODE_MAX_LAYERS];
  int32_t b_offsets[TVB_NEURAL_ODE_MAX_LAYERS];
  int32_t total_weights;
  int32_t activation;
  float leaky_slope;
  int32_t has_in_norm;
  int32_t has_out_norm;
  const float *in_mean;     // nullptr or length dims[0]
  const float *in_inv_std;  // nullptr or length dims[0]
  const float *out_scale;   // nullptr or length n_svar
  const float *out_bias;    // nullptr or length n_svar
};

#ifdef __cplusplus
}
#endif

#endif  // TVB_NEURAL_ODE_DESC_DEFINED
