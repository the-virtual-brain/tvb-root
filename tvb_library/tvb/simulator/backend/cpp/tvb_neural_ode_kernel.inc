// Pure C++17 small-MLP Neural ODE forward, Dual AD, and analytical reverse-mode
// VJP kernels shared identically across baseline, SSE4.2, and AVX2 TUs.
//
// Included inside `namespace tvb` (from tvb_dfuns.hpp) and inside anonymous
// `namespace {}` (from tvb_isa_sse42.cpp / tvb_isa_avx2.cpp).
//
// CRITICAL B15 INVARIANT:
//   - NEVER include <vector>, <string>, <stdexcept>, <complex>, or tvb_abi.hpp.
//   - Zero heap allocations; all intermediate activations live on the stack.

#ifndef TVB_NEURAL_ODE_KERNEL_INC_INCLUDED
#define TVB_NEURAL_ODE_KERNEL_INC_INCLUDED

static inline float tvb_node_sigmoid_f(float z) {
  if (z >= 0.0f) {
    return 1.0f / (1.0f + std::exp(-z));
  }
  const float ez = std::exp(z);
  return ez / (1.0f + ez);
}

static inline double tvb_node_sigmoid_d(double z) {
  if (z >= 0.0) {
    return 1.0 / (1.0 + std::exp(-z));
  }
  const double ez = std::exp(z);
  return ez / (1.0 + ez);
}

static inline float tvb_node_act_fwd_f(float z, int32_t act, float leaky_slope) {
  switch (act) {
    case TVB_NODE_ACT_TANH:
      return std::tanh(z);
    case TVB_NODE_ACT_SILU:
      return z * tvb_node_sigmoid_f(z);
    case TVB_NODE_ACT_LEAKY_RELU:
      return (z > 0.0f) ? z : (leaky_slope * z);
    case TVB_NODE_ACT_SOFTPLUS:
      if (z > 30.0f) return z;
      if (z < -30.0f) return std::exp(z);
      return std::log1p(std::exp(z));
    case TVB_NODE_ACT_ELU:
      return (z > 0.0f) ? z : std::expm1(z);
    default:
      return std::tanh(z);
  }
}

static inline double tvb_node_act_deriv_d(double z, int32_t act,
                                          double leaky_slope) {
  switch (act) {
    case TVB_NODE_ACT_TANH: {
      const double t = std::tanh(z);
      return 1.0 - t * t;
    }
    case TVB_NODE_ACT_SILU: {
      const double s = tvb_node_sigmoid_d(z);
      return s * (1.0 + z * (1.0 - s));
    }
    case TVB_NODE_ACT_LEAKY_RELU:
      return (z > 0.0) ? 1.0 : leaky_slope;
    case TVB_NODE_ACT_SOFTPLUS:
      return tvb_node_sigmoid_d(z);
    case TVB_NODE_ACT_ELU:
      return (z > 0.0) ? 1.0 : std::exp(z);
    default: {
      const double t = std::tanh(z);
      return 1.0 - t * t;
    }
  }
}

template <typename Scalar>
static inline Scalar tvb_node_act_ad(const Scalar &z, int32_t act,
                                     double leaky_slope) {
  using tvb::ad::tvb_ad_exp;
  using tvb::ad::tvb_ad_expm1;
  using tvb::ad::tvb_ad_log1p;
  using tvb::ad::tvb_ad_tanh;
  using tvb::ad::tvb_primal;

  const double zp = static_cast<double>(tvb_primal(z));
  switch (act) {
    case TVB_NODE_ACT_TANH:
      return tvb_ad_tanh(z);
    case TVB_NODE_ACT_SILU: {
      if (zp >= 0.0) {
        const Scalar sig = Scalar(1.0) / (Scalar(1.0) + tvb_ad_exp(-z));
        return z * sig;
      }
      const Scalar ez = tvb_ad_exp(z);
      return z * (ez / (Scalar(1.0) + ez));
    }
    case TVB_NODE_ACT_LEAKY_RELU:
      return (zp > 0.0) ? z : (Scalar(leaky_slope) * z);
    case TVB_NODE_ACT_SOFTPLUS:
      if (zp > 30.0) return z;
      if (zp < -30.0) return tvb_ad_exp(z);
      return tvb_ad_log1p(tvb_ad_exp(z));
    case TVB_NODE_ACT_ELU:
      return (zp > 0.0) ? z : tvb_ad_expm1(z);
    default:
      return tvb_ad_tanh(z);
  }
}

// ---------------------------------------------------------------------------
// Forward SIMD kernel for W in {1, 4, 8, 16}.
//
// For W == 1 (IrRunner / AdjointRunner single trajectory), tiles up to 8
// (node, mode) items at once so scalar weight loads broadcast across 8 SIMD
// lanes even on single-trajectory whole-brain runs.
// For W > 1 (SweepRunner), broadcasts each weight across the W contiguous
// sweep lanes.
// ---------------------------------------------------------------------------
template <int W>
static inline void neural_ode_dfun_w(
    const tvb_neural_ode_desc *desc, const float *weights, int n_node,
    int n_modes, const float *x, const float *c, const float *p,
    const float *lc, float *dx) {
  if (desc == nullptr || weights == nullptr || n_node <= 0 || n_modes <= 0) {
    return;
  }
  const int n_svar = desc->n_svar;
  const int n_cvar = desc->n_cvar;
  const int n_lc = desc->n_lc;
  const int n_parm = desc->n_parm;
  const int n_layers = desc->n_layers;
  const int d_in = desc->dims[0];
  const int32_t act = desc->activation;
  const float leaky_slope = desc->leaky_slope;
  const bool has_in_norm =
      (desc->has_in_norm != 0 && desc->in_mean != nullptr &&
       desc->in_inv_std != nullptr);
  const bool has_out_norm =
      (desc->has_out_norm != 0 && desc->out_scale != nullptr &&
       desc->out_bias != nullptr);

  const size_t nn = static_cast<size_t>(n_node);
  const size_t nm = static_cast<size_t>(n_modes);
  const size_t node_modes = nn * nm;

  if constexpr (W == 1) {
    constexpr int kTile = 8;
    float buf_a[TVB_NEURAL_ODE_MAX_WIDTH * kTile];
    float buf_b[TVB_NEURAL_ODE_MAX_WIDTH * kTile];

    const size_t total_items = node_modes;
    for (size_t base = 0; base < total_items; base += static_cast<size_t>(kTile)) {
      const int cnt = static_cast<int>(
          (total_items - base < static_cast<size_t>(kTile))
              ? (total_items - base)
              : static_cast<size_t>(kTile));

      // Pack input vector u = [x, c, lc, p] for up to kTile (node, mode) items.
      int row = 0;
      for (int sv = 0; sv < n_svar; ++sv, ++row) {
        const float *src = x + static_cast<size_t>(sv) * node_modes + base;
        float *dst = buf_a + static_cast<size_t>(row) * kTile;
        for (int t = 0; t < cnt; ++t) dst[t] = src[t];
      }
      for (int cv = 0; cv < n_cvar; ++cv, ++row) {
        float *dst = buf_a + static_cast<size_t>(row) * kTile;
        if (c != nullptr) {
          const float *src = c + static_cast<size_t>(cv) * node_modes + base;
          for (int t = 0; t < cnt; ++t) dst[t] = src[t];
        } else {
          for (int t = 0; t < cnt; ++t) dst[t] = 0.0f;
        }
      }
      for (int l = 0; l < n_lc; ++l, ++row) {
        float *dst = buf_a + static_cast<size_t>(row) * kTile;
        if (lc != nullptr) {
          const float *src = lc + static_cast<size_t>(l) * node_modes + base;
          for (int t = 0; t < cnt; ++t) dst[t] = src[t];
        } else {
          for (int t = 0; t < cnt; ++t) dst[t] = 0.0f;
        }
      }
      for (int pk = 0; pk < n_parm; ++pk, ++row) {
        float *dst = buf_a + static_cast<size_t>(row) * kTile;
        if (p != nullptr) {
          for (int t = 0; t < cnt; ++t) {
            const size_t item = base + static_cast<size_t>(t);
            const size_t j = item / nm;
            dst[t] = p[j * static_cast<size_t>(n_parm) + static_cast<size_t>(pk)];
          }
        } else {
          for (int t = 0; t < cnt; ++t) dst[t] = 0.0f;
        }
      }
      if (has_in_norm) {
        for (int k = 0; k < d_in; ++k) {
          const float mu = desc->in_mean[k];
          const float inv_s = desc->in_inv_std[k];
          float *dst = buf_a + static_cast<size_t>(k) * kTile;
          for (int t = 0; t < cnt; ++t) {
            dst[t] = (dst[t] - mu) * inv_s;
          }
        }
      }

      float *cur = buf_a;
      float *nxt = buf_b;
      for (int layer = 0; layer < n_layers; ++layer) {
        const int in_d = desc->dims[layer];
        const int out_d = desc->dims[layer + 1];
        const float *W_l = weights + desc->w_offsets[layer];
        const float *b_l = weights + desc->b_offsets[layer];
        const bool is_hidden = (layer + 1 < n_layers);

        if (cnt == kTile) {
          for (int o = 0; o < out_d; ++o) {
            const float *w_row = W_l + static_cast<size_t>(o) * static_cast<size_t>(in_d);
            float acc[kTile];
            const float bv = b_l[o];
            for (int t = 0; t < kTile; ++t) acc[t] = bv;
            for (int k = 0; k < in_d; ++k) {
              const float wk = w_row[k];
              const float *in_row = cur + static_cast<size_t>(k) * kTile;
              for (int t = 0; t < kTile; ++t) {
                acc[t] += wk * in_row[t];
              }
            }
            float *out_row = nxt + static_cast<size_t>(o) * kTile;
            if (is_hidden) {
              for (int t = 0; t < kTile; ++t) {
                out_row[t] = tvb_node_act_fwd_f(acc[t], act, leaky_slope);
              }
            } else {
              for (int t = 0; t < kTile; ++t) {
                out_row[t] = acc[t];
              }
            }
          }
        } else {
          for (int o = 0; o < out_d; ++o) {
            const float *w_row = W_l + static_cast<size_t>(o) * static_cast<size_t>(in_d);
            float acc[kTile];
            const float bv = b_l[o];
            for (int t = 0; t < cnt; ++t) acc[t] = bv;
            for (int k = 0; k < in_d; ++k) {
              const float wk = w_row[k];
              const float *in_row = cur + static_cast<size_t>(k) * kTile;
              for (int t = 0; t < cnt; ++t) {
                acc[t] += wk * in_row[t];
              }
            }
            float *out_row = nxt + static_cast<size_t>(o) * kTile;
            if (is_hidden) {
              for (int t = 0; t < cnt; ++t) {
                out_row[t] = tvb_node_act_fwd_f(acc[t], act, leaky_slope);
              }
            } else {
              for (int t = 0; t < cnt; ++t) {
                out_row[t] = acc[t];
              }
            }
          }
        }
        float *tmp = cur;
        cur = nxt;
        nxt = tmp;
      }

      for (int sv = 0; sv < n_svar; ++sv) {
        float *dst = dx + static_cast<size_t>(sv) * node_modes + base;
        const float *src = cur + static_cast<size_t>(sv) * kTile;
        if (has_out_norm) {
          const float os = desc->out_scale[sv];
          const float ob = desc->out_bias[sv];
          for (int t = 0; t < cnt; ++t) dst[t] = os * src[t] + ob;
        } else {
          for (int t = 0; t < cnt; ++t) dst[t] = src[t];
        }
      }
    }
  } else {
    float buf_a[TVB_NEURAL_ODE_MAX_WIDTH * W];
    float buf_b[TVB_NEURAL_ODE_MAX_WIDTH * W];

    for (int j = 0; j < n_node; ++j) {
      for (int m = 0; m < n_modes; ++m) {
        const size_t jm = static_cast<size_t>(j) * nm + static_cast<size_t>(m);
        int row = 0;
        for (int sv = 0; sv < n_svar; ++sv, ++row) {
          const float *src =
              x + (static_cast<size_t>(sv) * node_modes + jm) * static_cast<size_t>(W);
          float *dst = buf_a + static_cast<size_t>(row) * static_cast<size_t>(W);
          for (int l = 0; l < W; ++l) dst[l] = src[l];
        }
        for (int cv = 0; cv < n_cvar; ++cv, ++row) {
          float *dst = buf_a + static_cast<size_t>(row) * static_cast<size_t>(W);
          if (c != nullptr) {
            const float *src =
                c + (static_cast<size_t>(cv) * node_modes + jm) * static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) dst[l] = src[l];
          } else {
            for (int l = 0; l < W; ++l) dst[l] = 0.0f;
          }
        }
        for (int lc_i = 0; lc_i < n_lc; ++lc_i, ++row) {
          float *dst = buf_a + static_cast<size_t>(row) * static_cast<size_t>(W);
          if (lc != nullptr) {
            const float *src =
                lc + (static_cast<size_t>(lc_i) * node_modes + jm) * static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) dst[l] = src[l];
          } else {
            for (int l = 0; l < W; ++l) dst[l] = 0.0f;
          }
        }
        for (int pk = 0; pk < n_parm; ++pk, ++row) {
          float *dst = buf_a + static_cast<size_t>(row) * static_cast<size_t>(W);
          if (p != nullptr) {
            const float *src =
                p + (static_cast<size_t>(j) * static_cast<size_t>(n_parm) +
                     static_cast<size_t>(pk)) *
                        static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) dst[l] = src[l];
          } else {
            for (int l = 0; l < W; ++l) dst[l] = 0.0f;
          }
        }
        if (has_in_norm) {
          for (int k = 0; k < d_in; ++k) {
            const float mu = desc->in_mean[k];
            const float inv_s = desc->in_inv_std[k];
            float *dst = buf_a + static_cast<size_t>(k) * static_cast<size_t>(W);
            for (int l = 0; l < W; ++l) {
              dst[l] = (dst[l] - mu) * inv_s;
            }
          }
        }

        float *cur = buf_a;
        float *nxt = buf_b;
        for (int layer = 0; layer < n_layers; ++layer) {
          const int in_d = desc->dims[layer];
          const int out_d = desc->dims[layer + 1];
          const float *W_l = weights + desc->w_offsets[layer];
          const float *b_l = weights + desc->b_offsets[layer];
          const bool is_hidden = (layer + 1 < n_layers);

          for (int o = 0; o < out_d; ++o) {
            const float *w_row = W_l + static_cast<size_t>(o) * static_cast<size_t>(in_d);
            float acc[W];
            const float bv = b_l[o];
            for (int l = 0; l < W; ++l) acc[l] = bv;
            for (int k = 0; k < in_d; ++k) {
              const float wk = w_row[k];
              const float *in_row = cur + static_cast<size_t>(k) * static_cast<size_t>(W);
              for (int l = 0; l < W; ++l) {
                acc[l] += wk * in_row[l];
              }
            }
            float *out_row = nxt + static_cast<size_t>(o) * static_cast<size_t>(W);
            if (is_hidden) {
              for (int l = 0; l < W; ++l) {
                out_row[l] = tvb_node_act_fwd_f(acc[l], act, leaky_slope);
              }
            } else {
              for (int l = 0; l < W; ++l) {
                out_row[l] = acc[l];
              }
            }
          }
          float *tmp = cur;
          cur = nxt;
          nxt = tmp;
        }

        for (int sv = 0; sv < n_svar; ++sv) {
          float *dst =
              dx + (static_cast<size_t>(sv) * node_modes + jm) * static_cast<size_t>(W);
          const float *src = cur + static_cast<size_t>(sv) * static_cast<size_t>(W);
          if (has_out_norm) {
            const float os = desc->out_scale[sv];
            const float ob = desc->out_bias[sv];
            for (int l = 0; l < W; ++l) dst[l] = os * src[l] + ob;
          } else {
            for (int l = 0; l < W; ++l) dst[l] = src[l];
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Templated Forward-Mode AD kernel (float, double, Dual<float,K>, Dual<double,K>)
// ---------------------------------------------------------------------------
template <typename Scalar, typename WeightScalar = Scalar>
static inline void neural_ode_dfun_ad(
    const tvb_neural_ode_desc *desc, const WeightScalar *weights, int n_node,
    int n_modes, const Scalar *x, const Scalar *c, const Scalar *p,
    const Scalar *lc, Scalar *dx) {
  if (desc == nullptr || weights == nullptr || n_node <= 0 || n_modes <= 0) {
    return;
  }
  const int n_svar = desc->n_svar;
  const int n_cvar = desc->n_cvar;
  const int n_lc = desc->n_lc;
  const int n_parm = desc->n_parm;
  const int n_layers = desc->n_layers;
  const int d_in = desc->dims[0];
  const int32_t act = desc->activation;
  const double leaky_slope = static_cast<double>(desc->leaky_slope);
  const bool has_in_norm =
      (desc->has_in_norm != 0 && desc->in_mean != nullptr &&
       desc->in_inv_std != nullptr);
  const bool has_out_norm =
      (desc->has_out_norm != 0 && desc->out_scale != nullptr &&
       desc->out_bias != nullptr);

  const size_t nn = static_cast<size_t>(n_node);
  const size_t nm = static_cast<size_t>(n_modes);
  const size_t node_modes = nn * nm;

  Scalar buf_a[TVB_NEURAL_ODE_MAX_WIDTH];
  Scalar buf_b[TVB_NEURAL_ODE_MAX_WIDTH];

  for (int j = 0; j < n_node; ++j) {
    for (int m = 0; m < n_modes; ++m) {
      const size_t jm = static_cast<size_t>(j) * nm + static_cast<size_t>(m);
      int row = 0;
      for (int sv = 0; sv < n_svar; ++sv, ++row) {
        buf_a[row] = x[static_cast<size_t>(sv) * node_modes + jm];
      }
      for (int cv = 0; cv < n_cvar; ++cv, ++row) {
        buf_a[row] = (c != nullptr)
                         ? c[static_cast<size_t>(cv) * node_modes + jm]
                         : Scalar(0.0);
      }
      for (int lc_i = 0; lc_i < n_lc; ++lc_i, ++row) {
        buf_a[row] = (lc != nullptr)
                         ? lc[static_cast<size_t>(lc_i) * node_modes + jm]
                         : Scalar(0.0);
      }
      for (int pk = 0; pk < n_parm; ++pk, ++row) {
        buf_a[row] = (p != nullptr)
                         ? p[static_cast<size_t>(j) * static_cast<size_t>(n_parm) +
                             static_cast<size_t>(pk)]
                         : Scalar(0.0);
      }
      if (has_in_norm) {
        for (int k = 0; k < d_in; ++k) {
          buf_a[k] = (buf_a[k] - Scalar(static_cast<double>(desc->in_mean[k]))) *
                     Scalar(static_cast<double>(desc->in_inv_std[k]));
        }
      }

      Scalar *cur = buf_a;
      Scalar *nxt = buf_b;
      for (int layer = 0; layer < n_layers; ++layer) {
        const int in_d = desc->dims[layer];
        const int out_d = desc->dims[layer + 1];
        const WeightScalar *W_l = weights + desc->w_offsets[layer];
        const WeightScalar *b_l = weights + desc->b_offsets[layer];
        const bool is_hidden = (layer + 1 < n_layers);

        for (int o = 0; o < out_d; ++o) {
          const WeightScalar *w_row =
              W_l + static_cast<size_t>(o) * static_cast<size_t>(in_d);
          Scalar acc(b_l[o]);
          for (int k = 0; k < in_d; ++k) {
            acc = acc + cur[k] * w_row[k];
          }
          nxt[o] = is_hidden ? tvb_node_act_ad<Scalar>(acc, act, leaky_slope) : acc;
        }
        Scalar *tmp = cur;
        cur = nxt;
        nxt = tmp;
      }

      for (int sv = 0; sv < n_svar; ++sv) {
        Scalar out_v = cur[sv];
        if (has_out_norm) {
          out_v = out_v * Scalar(static_cast<double>(desc->out_scale[sv])) +
                  Scalar(static_cast<double>(desc->out_bias[sv]));
        }
        dx[static_cast<size_t>(sv) * node_modes + jm] = out_v;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Analytical single-pass Reverse-Mode VJP (O(1) passes regardless of weight count)
//
// Accumulates (+=) into:
//   adj_x       : (n_svar, n_node, n_modes) float  (optional)
//   adj_c       : (n_cvar, n_node, n_modes) float  (optional)
//   adj_p       : (n_node, n_parm)          double (optional)
//   adj_lc      : (n_lc,   n_node, n_modes) float  (optional)
//   adj_weights : (total_weights,)          double (optional)
// ---------------------------------------------------------------------------
static inline void neural_ode_vjp(
    const tvb_neural_ode_desc *desc, const float *weights, int n_node,
    int n_modes, const float *x, const float *c, const float *p,
    const float *lc, const float *adj_dx, float *adj_x, float *adj_c,
    double *adj_p, float *adj_lc, double *adj_weights) {
  if (desc == nullptr || weights == nullptr || adj_dx == nullptr ||
      n_node <= 0 || n_modes <= 0) {
    return;
  }
  const int n_svar = desc->n_svar;
  const int n_cvar = desc->n_cvar;
  const int n_lc = desc->n_lc;
  const int n_parm = desc->n_parm;
  const int n_layers = desc->n_layers;
  const int d_in = desc->dims[0];
  const int32_t act = desc->activation;
  const float leaky_f = desc->leaky_slope;
  const double leaky_d = static_cast<double>(desc->leaky_slope);
  const bool has_in_norm =
      (desc->has_in_norm != 0 && desc->in_mean != nullptr &&
       desc->in_inv_std != nullptr);
  const bool has_out_norm =
      (desc->has_out_norm != 0 && desc->out_scale != nullptr &&
       desc->out_bias != nullptr);

  const size_t nn = static_cast<size_t>(n_node);
  const size_t nm = static_cast<size_t>(n_modes);
  const size_t node_modes = nn * nm;

  // Stack buffers: activations a[layer][k] (layer 0 = normalized input u,
  // layer l = post-activation of layer l-1) and pre-activations z[layer][o].
  float act_buf[TVB_NEURAL_ODE_MAX_LAYERS][TVB_NEURAL_ODE_MAX_WIDTH];
  float pre_buf[TVB_NEURAL_ODE_MAX_LAYERS][TVB_NEURAL_ODE_MAX_WIDTH];
  double delta_a[TVB_NEURAL_ODE_MAX_WIDTH];
  double delta_b[TVB_NEURAL_ODE_MAX_WIDTH];

  for (int j = 0; j < n_node; ++j) {
    for (int m = 0; m < n_modes; ++m) {
      const size_t jm = static_cast<size_t>(j) * nm + static_cast<size_t>(m);

      // Early-out if all cotangents for this (node, mode) are zero.
      bool any_nz = false;
      for (int sv = 0; sv < n_svar; ++sv) {
        const double g = static_cast<double>(
            adj_dx[static_cast<size_t>(sv) * node_modes + jm]);
        if (g != 0.0) any_nz = true;
        delta_a[sv] = has_out_norm
                          ? (g * static_cast<double>(desc->out_scale[sv]))
                          : g;
      }
      if (!any_nz) continue;

      // Forward pass (float32, identical to primal IrRunner).
      int row = 0;
      for (int sv = 0; sv < n_svar; ++sv, ++row) {
        act_buf[0][row] = x[static_cast<size_t>(sv) * node_modes + jm];
      }
      for (int cv = 0; cv < n_cvar; ++cv, ++row) {
        act_buf[0][row] = (c != nullptr)
                              ? c[static_cast<size_t>(cv) * node_modes + jm]
                              : 0.0f;
      }
      for (int lc_i = 0; lc_i < n_lc; ++lc_i, ++row) {
        act_buf[0][row] = (lc != nullptr)
                              ? lc[static_cast<size_t>(lc_i) * node_modes + jm]
                              : 0.0f;
      }
      for (int pk = 0; pk < n_parm; ++pk, ++row) {
        act_buf[0][row] =
            (p != nullptr)
                ? p[static_cast<size_t>(j) * static_cast<size_t>(n_parm) +
                    static_cast<size_t>(pk)]
                : 0.0f;
      }
      if (has_in_norm) {
        for (int k = 0; k < d_in; ++k) {
          act_buf[0][k] =
              (act_buf[0][k] - desc->in_mean[k]) * desc->in_inv_std[k];
        }
      }

      for (int layer = 0; layer < n_layers; ++layer) {
        const int in_d = desc->dims[layer];
        const int out_d = desc->dims[layer + 1];
        const float *W_l = weights + desc->w_offsets[layer];
        const float *b_l = weights + desc->b_offsets[layer];
        const float *in_vec = act_buf[layer];
        const bool is_hidden = (layer + 1 < n_layers);

        for (int o = 0; o < out_d; ++o) {
          const float *w_row =
              W_l + static_cast<size_t>(o) * static_cast<size_t>(in_d);
          float acc = b_l[o];
          for (int k = 0; k < in_d; ++k) {
            acc += w_row[k] * in_vec[k];
          }
          pre_buf[layer][o] = acc;
          if (is_hidden) {
            act_buf[layer + 1][o] = tvb_node_act_fwd_f(acc, act, leaky_f);
          }
        }
      }

      // Backward pass in double precision from layer = n_layers - 1 down to 0.
      const bool want_any_input_grad =
          (adj_x != nullptr) || (adj_c != nullptr && n_cvar > 0) ||
          (adj_lc != nullptr && n_lc > 0) ||
          (adj_p != nullptr && n_parm > 0);
      double *d_cur = delta_a;
      double *d_prev = delta_b;
      for (int layer = n_layers - 1; layer >= 0; --layer) {
        const int in_d = desc->dims[layer];
        const int out_d = desc->dims[layer + 1];
        const float *W_l = weights + desc->w_offsets[layer];
        const float *in_vec = act_buf[layer];

        if (adj_weights != nullptr) {
          double *dW_l = adj_weights + desc->w_offsets[layer];
          double *db_l = adj_weights + desc->b_offsets[layer];
          for (int o = 0; o < out_d; ++o) {
            const double go = d_cur[o];
            db_l[o] += go;
            double *dw_row =
                dW_l + static_cast<size_t>(o) * static_cast<size_t>(in_d);
            for (int k = 0; k < in_d; ++k) {
              dw_row[k] += go * static_cast<double>(in_vec[k]);
            }
          }
        }

        const bool need_input_grad = (layer > 0) || want_any_input_grad;
        if (!need_input_grad) break;

        for (int k = 0; k < in_d; ++k) d_prev[k] = 0.0;
        for (int o = 0; o < out_d; ++o) {
          const double go = d_cur[o];
          const float *w_row =
              W_l + static_cast<size_t>(o) * static_cast<size_t>(in_d);
          for (int k = 0; k < in_d; ++k) {
            d_prev[k] += go * static_cast<double>(w_row[k]);
          }
        }

        if (layer > 0) {
          const float *z_prev = pre_buf[layer - 1];
          for (int k = 0; k < in_d; ++k) {
            d_prev[k] *=
                tvb_node_act_deriv_d(static_cast<double>(z_prev[k]), act, leaky_d);
          }
        }

        double *tmp = d_cur;
        d_cur = d_prev;
        d_prev = tmp;
      }

      // Unpack input cotangents from d_cur (length d_in) only if requested.
      if (!want_any_input_grad) continue;
      if (has_in_norm) {
        for (int k = 0; k < d_in; ++k) {
          d_cur[k] *= static_cast<double>(desc->in_inv_std[k]);
        }
      }
      int idx = 0;
      if (adj_x != nullptr) {
        for (int sv = 0; sv < n_svar; ++sv, ++idx) {
          adj_x[static_cast<size_t>(sv) * node_modes + jm] +=
              static_cast<float>(d_cur[idx]);
        }
      } else {
        idx += n_svar;
      }
      if (adj_c != nullptr) {
        for (int cv = 0; cv < n_cvar; ++cv, ++idx) {
          adj_c[static_cast<size_t>(cv) * node_modes + jm] +=
              static_cast<float>(d_cur[idx]);
        }
      } else {
        idx += n_cvar;
      }
      if (adj_lc != nullptr) {
        for (int lc_i = 0; lc_i < n_lc; ++lc_i, ++idx) {
          adj_lc[static_cast<size_t>(lc_i) * node_modes + jm] +=
              static_cast<float>(d_cur[idx]);
        }
      } else {
        idx += n_lc;
      }
      if (adj_p != nullptr && n_parm > 0) {
        double *ap_row = adj_p + static_cast<size_t>(j) * static_cast<size_t>(n_parm);
        for (int pk = 0; pk < n_parm; ++pk, ++idx) {
          ap_row[pk] += d_cur[idx];
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Batched Stage-1 derivative matching kernel:
//   L(weights) = mean_{n, sv} ((f_weights(u_n)[sv] - dx_target[n, sv])^2)
//                + 0.5 * l2_reg * sum_i weights[i]^2
//
// Input layouts (row-major by sample n in [0, n_samples)):
//   x_samples  : (n_samples, n_svar) float
//   c_samples  : (n_samples, n_cvar) float (optional when n_cvar == 0)
//   lc_samples : (n_samples, n_lc)   float (optional when n_lc == 0)
//   p_samples  : (n_samples, n_parm) float (optional when n_parm == 0)
//   dx_target  : (n_samples, n_svar) float
//   sample_w   : (n_samples,)        float (optional per-sample weights)
// Output:
//   returns scalar MSE + L2 loss (double)
//   grad_weights_out: (total_weights,) double (overwritten if non-null)
// ---------------------------------------------------------------------------
static inline double neural_ode_deriv_mse_vjp(
    const tvb_neural_ode_desc *desc, const float *weights, int n_samples,
    const float *x_samples, const float *c_samples, const float *lc_samples,
    const float *p_samples, const float *dx_target, const float *sample_w,
    double l2_reg, double *grad_weights_out) {
  if (desc == nullptr || weights == nullptr || n_samples <= 0) {
    return 0.0;
  }
  const int n_svar = desc->n_svar;
  const int n_cvar = desc->n_cvar;
  const int n_lc = desc->n_lc;
  const int n_parm = desc->n_parm;
  const int n_layers = desc->n_layers;
  const int d_in = desc->dims[0];
  const int total_w = desc->total_weights;
  const int32_t act = desc->activation;
  const float leaky_f = desc->leaky_slope;
  const double leaky_d = static_cast<double>(desc->leaky_slope);
  const bool has_in_norm =
      (desc->has_in_norm != 0 && desc->in_mean != nullptr &&
       desc->in_inv_std != nullptr);
  const bool has_out_norm =
      (desc->has_out_norm != 0 && desc->out_scale != nullptr &&
       desc->out_bias != nullptr);

  if (grad_weights_out != nullptr) {
    for (int i = 0; i < total_w; ++i) grad_weights_out[i] = 0.0;
  }

  double inv_denom = 1.0 / (static_cast<double>(n_samples) *
                            static_cast<double>(n_svar));
  if (sample_w != nullptr) {
    double wsum = 0.0;
    for (int n = 0; n < n_samples; ++n) wsum += static_cast<double>(sample_w[n]);
    if (!(wsum > 0.0)) {
      inv_denom = 0.0;
    } else {
      inv_denom = 1.0 / (wsum * static_cast<double>(n_svar));
    }
  }

  float act_buf[TVB_NEURAL_ODE_MAX_LAYERS][TVB_NEURAL_ODE_MAX_WIDTH];
  float pre_buf[TVB_NEURAL_ODE_MAX_LAYERS][TVB_NEURAL_ODE_MAX_WIDTH];
  double delta_a[TVB_NEURAL_ODE_MAX_WIDTH];
  double delta_b[TVB_NEURAL_ODE_MAX_WIDTH];

  double loss_sum = 0.0;

  for (int n = 0; n < n_samples; ++n) {
    const double sw_n =
        (sample_w != nullptr) ? static_cast<double>(sample_w[n]) : 1.0;
    if (sw_n == 0.0) continue;

    int row = 0;
    const float *xn = x_samples + static_cast<size_t>(n) * static_cast<size_t>(n_svar);
    for (int sv = 0; sv < n_svar; ++sv, ++row) act_buf[0][row] = xn[sv];
    if (n_cvar > 0) {
      const float *cn =
          (c_samples != nullptr)
              ? (c_samples + static_cast<size_t>(n) * static_cast<size_t>(n_cvar))
              : nullptr;
      for (int cv = 0; cv < n_cvar; ++cv, ++row) {
        act_buf[0][row] = (cn != nullptr) ? cn[cv] : 0.0f;
      }
    }
    if (n_lc > 0) {
      const float *ln =
          (lc_samples != nullptr)
              ? (lc_samples + static_cast<size_t>(n) * static_cast<size_t>(n_lc))
              : nullptr;
      for (int l = 0; l < n_lc; ++l, ++row) {
        act_buf[0][row] = (ln != nullptr) ? ln[l] : 0.0f;
      }
    }
    if (n_parm > 0) {
      const float *pn =
          (p_samples != nullptr)
              ? (p_samples + static_cast<size_t>(n) * static_cast<size_t>(n_parm))
              : nullptr;
      for (int pk = 0; pk < n_parm; ++pk, ++row) {
        act_buf[0][row] = (pn != nullptr) ? pn[pk] : 0.0f;
      }
    }
    if (has_in_norm) {
      for (int k = 0; k < d_in; ++k) {
        act_buf[0][k] = (act_buf[0][k] - desc->in_mean[k]) * desc->in_inv_std[k];
      }
    }

    for (int layer = 0; layer < n_layers; ++layer) {
      const int in_d = desc->dims[layer];
      const int out_d = desc->dims[layer + 1];
      const float *W_l = weights + desc->w_offsets[layer];
      const float *b_l = weights + desc->b_offsets[layer];
      const float *in_vec = act_buf[layer];
      const bool is_hidden = (layer + 1 < n_layers);

      for (int o = 0; o < out_d; ++o) {
        const float *w_row =
            W_l + static_cast<size_t>(o) * static_cast<size_t>(in_d);
        float acc = b_l[o];
        for (int k = 0; k < in_d; ++k) {
          acc += w_row[k] * in_vec[k];
        }
        pre_buf[layer][o] = acc;
        if (is_hidden) {
          act_buf[layer + 1][o] = tvb_node_act_fwd_f(acc, act, leaky_f);
        }
      }
    }

    const float *yn = dx_target + static_cast<size_t>(n) * static_cast<size_t>(n_svar);
    const float *raw_out = pre_buf[n_layers - 1];
    const double scale_g = 2.0 * sw_n * inv_denom;
    for (int sv = 0; sv < n_svar; ++sv) {
      const double pred = has_out_norm
                              ? (static_cast<double>(desc->out_scale[sv]) *
                                     static_cast<double>(raw_out[sv]) +
                                 static_cast<double>(desc->out_bias[sv]))
                              : static_cast<double>(raw_out[sv]);
      const double err = pred - static_cast<double>(yn[sv]);
      loss_sum += sw_n * err * err;
      const double g_out = scale_g * err;
      delta_a[sv] = has_out_norm
                        ? (g_out * static_cast<double>(desc->out_scale[sv]))
                        : g_out;
    }

    if (grad_weights_out != nullptr) {
      double *d_cur = delta_a;
      double *d_prev = delta_b;
      for (int layer = n_layers - 1; layer >= 0; --layer) {
        const int in_d = desc->dims[layer];
        const int out_d = desc->dims[layer + 1];
        const float *W_l = weights + desc->w_offsets[layer];
        const float *in_vec = act_buf[layer];
        double *dW_l = grad_weights_out + desc->w_offsets[layer];
        double *db_l = grad_weights_out + desc->b_offsets[layer];

        for (int o = 0; o < out_d; ++o) {
          const double go = d_cur[o];
          db_l[o] += go;
          double *dw_row =
              dW_l + static_cast<size_t>(o) * static_cast<size_t>(in_d);
          for (int k = 0; k < in_d; ++k) {
            dw_row[k] += go * static_cast<double>(in_vec[k]);
          }
        }

        if (layer == 0) break;

        for (int k = 0; k < in_d; ++k) d_prev[k] = 0.0;
        for (int o = 0; o < out_d; ++o) {
          const double go = d_cur[o];
          const float *w_row =
              W_l + static_cast<size_t>(o) * static_cast<size_t>(in_d);
          for (int k = 0; k < in_d; ++k) {
            d_prev[k] += go * static_cast<double>(w_row[k]);
          }
        }
        const float *z_prev = pre_buf[layer - 1];
        for (int k = 0; k < in_d; ++k) {
          d_prev[k] *=
              tvb_node_act_deriv_d(static_cast<double>(z_prev[k]), act, leaky_d);
        }
        double *tmp = d_cur;
        d_cur = d_prev;
        d_prev = tmp;
      }
    }
  }

  double loss = loss_sum * inv_denom;
  if (l2_reg > 0.0) {
    double w2 = 0.0;
    for (int i = 0; i < total_w; ++i) {
      const double wi = static_cast<double>(weights[i]);
      w2 += wi * wi;
      if (grad_weights_out != nullptr) {
        grad_weights_out[i] += l2_reg * wi;
      }
    }
    loss += 0.5 * l2_reg * w2;
  }
  return loss;
}

#endif  // TVB_NEURAL_ODE_KERNEL_INC_INCLUDED
