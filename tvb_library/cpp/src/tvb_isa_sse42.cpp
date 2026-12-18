// SSE4.2 multi-ISA kernel translation unit for TVB C++ backend.
// Compiled with -O3 -msse4.2 -mno-fma -ffp-contract=off -fno-lto (GCC/Clang)
// or /O2 /fp:precise /GL- (MSVC).
//
// CRITICAL B15 INVARIANT:
//   - NEVER include tvb_abi.hpp, tvb_isa_probe.hpp, tvb_dfuns.hpp, <complex>,
//     <string>, <stdexcept>, or <vector>.
//   - All standard headers are included at file scope BEFORE `namespace {`.
//   - All C++ helpers and generated template kernels live inside an anonymous
//     namespace (100% internal linkage, zero COMDAT / weak-symbol merging with
//     baseline or AVX2 TUs).
//   - Export ONLY plain extern "C" entry points.

#if defined(_MSC_VER)
#pragma fp_contract(off)
#else
#pragma STDC FP_CONTRACT OFF
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#define TVB_ISA_ISOLATED_TU 1

#include "tvb/models/tvb_neural_ode_desc.hpp"

namespace {

#include "tvb/core/tvb_dual.hpp"

#ifdef TVB_HAVE_GEN_KERNELS_HPP
#include "models_kernels_gen.hpp"
#endif

#include "tvb/models/tvb_handwritten_dfuns.inc"
#include "tvb/models/tvb_neural_ode_kernel.inc"

template <int W>
int dfun_dispatch_all(int model_id, int n_node, int n_modes, int n_parm,
                      int n_svar, int n_cvar, const float *x, const float *c,
                      const float *p, const float *derived, const float *lc,
                      int n_lc, float *dx) {
  (void)n_svar;
  (void)n_lc;
  if (model_id >= 100) {
#ifdef TVB_HAVE_GEN_KERNELS_HPP
    for (int j = 0; j < n_node; ++j) {
      for (int m = 0; m < n_modes; ++m) {
        if (!tvb::gen::dfun_gen_dispatch<W>(model_id, dx, x, j, m, n_node,
                                            n_modes, c, p, n_parm, derived,
                                            lc)) {
          return 0;
        }
      }
    }
    return 1;
#else
    (void)n_node;
    (void)n_modes;
    (void)n_parm;
    (void)n_cvar;
    (void)x;
    (void)c;
    (void)p;
    (void)derived;
    (void)lc;
    (void)dx;
    return 0;
#endif
  }
  switch (model_id) {
    case 0:
#ifdef TVB_HAVE_GEN_KERNELS_HPP
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          dfun_mpr_legacy<W>(dx, x, j, m, n_node, n_modes, c, p, n_parm, n_cvar,
                             lc);
        }
      }
      return 1;
#else
      return 0;
#endif
    case 10:
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          dfun_zerlaut1<W>(dx, x, j, m, n_node, n_modes, c, p, n_parm, lc);
        }
      }
      return 1;
    case 11:
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          dfun_zerlaut2<W>(dx, x, j, m, n_node, n_modes, c, p, n_parm, lc);
        }
      }
      return 1;
    case 12:
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          dfun_crbl<W>(dx, x, j, m, n_node, n_modes, c, p, n_parm);
        }
      }
      return 1;
    default:
      return 0;
  }
}

float dot_probe_impl(const float *a, const float *b, size_t n) {
  float acc = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    float prod = a[i] * b[i];
    acc += prod;
  }
  return acc;
}

template <int W>
int heun_fused_dispatch_all(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite, int substep_policy) {
#ifdef TVB_HAVE_GEN_KERNELS_HPP
  return heun_fused_mpr_kionex<W>(
      model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap, ring_slot0,
      n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx,
      clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring, lane_nonfinite,
      substep_policy);
#else
  (void)model_id; (void)n_node; (void)n_parm; (void)n_svar; (void)n_cvar;
  (void)dt; (void)n_sub; (void)H_cap; (void)ring_slot0; (void)n_hc;
  (void)hist_cvars; (void)store_mid_xi; (void)sv_lo; (void)sv_hi;
  (void)n_clamp; (void)clamp_idx; (void)clamp_val; (void)x; (void)xi_mid;
  (void)c0; (void)c1; (void)p; (void)nz0; (void)nz1; (void)ring;
  (void)lane_nonfinite; (void)substep_policy;
  return 0;
#endif
}

}  // namespace

extern "C" {

float tvb_isa_dot_probe_sse42(const float *a, const float *b, size_t n) {
  return dot_probe_impl(a, b, n);
}

int tvb_dfun_dispatch_w1_sse42(int model_id, int n_node, int n_modes,
                               int n_parm, int n_svar, int n_cvar,
                               const float *x, const float *c, const float *p,
                               const float *derived, const float *lc, int n_lc,
                               float *dx) {
  return dfun_dispatch_all<1>(model_id, n_node, n_modes, n_parm, n_svar, n_cvar,
                              x, c, p, derived, lc, n_lc, dx);
}

int tvb_dfun_dispatch_w4_sse42(int model_id, int n_node, int n_modes,
                               int n_parm, int n_svar, int n_cvar,
                               const float *x, const float *c, const float *p,
                               const float *derived, const float *lc, int n_lc,
                               float *dx) {
  return dfun_dispatch_all<4>(model_id, n_node, n_modes, n_parm, n_svar, n_cvar,
                              x, c, p, derived, lc, n_lc, dx);
}

int tvb_dfun_dispatch_w8_sse42(int model_id, int n_node, int n_modes,
                               int n_parm, int n_svar, int n_cvar,
                               const float *x, const float *c, const float *p,
                               const float *derived, const float *lc, int n_lc,
                               float *dx) {
  return dfun_dispatch_all<8>(model_id, n_node, n_modes, n_parm, n_svar, n_cvar,
                              x, c, p, derived, lc, n_lc, dx);
}

int tvb_dfun_dispatch_w16_sse42(int model_id, int n_node, int n_modes,
                                int n_parm, int n_svar, int n_cvar,
                                const float *x, const float *c, const float *p,
                                const float *derived, const float *lc, int n_lc,
                                float *dx) {
  return dfun_dispatch_all<16>(model_id, n_node, n_modes, n_parm, n_svar,
                               n_cvar, x, c, p, derived, lc, n_lc, dx);
}

int tvb_heun_fused_w1_sse42(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite, int substep_policy) {
  return heun_fused_dispatch_all<1>(
      model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap, ring_slot0,
      n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx,
      clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring, lane_nonfinite,
      substep_policy);
}

int tvb_heun_fused_w4_sse42(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite, int substep_policy) {
  return heun_fused_dispatch_all<4>(
      model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap, ring_slot0,
      n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx,
      clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring, lane_nonfinite,
      substep_policy);
}

int tvb_heun_fused_w8_sse42(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite, int substep_policy) {
  return heun_fused_dispatch_all<8>(
      model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap, ring_slot0,
      n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx,
      clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring, lane_nonfinite,
      substep_policy);
}

int tvb_heun_fused_w16_sse42(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite, int substep_policy) {
  return heun_fused_dispatch_all<16>(
      model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap, ring_slot0,
      n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx,
      clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring, lane_nonfinite,
      substep_policy);
}

void tvb_neural_ode_dfun_w1_sse42(const tvb_neural_ode_desc *desc,
                                  const float *weights, int n_node, int n_modes,
                                  const float *x, const float *c,
                                  const float *p, const float *lc, float *dx) {
  neural_ode_dfun_w<1>(desc, weights, n_node, n_modes, x, c, p, lc, dx);
}

void tvb_neural_ode_dfun_w4_sse42(const tvb_neural_ode_desc *desc,
                                  const float *weights, int n_node, int n_modes,
                                  const float *x, const float *c,
                                  const float *p, const float *lc, float *dx) {
  neural_ode_dfun_w<4>(desc, weights, n_node, n_modes, x, c, p, lc, dx);
}

void tvb_neural_ode_dfun_w8_sse42(const tvb_neural_ode_desc *desc,
                                  const float *weights, int n_node, int n_modes,
                                  const float *x, const float *c,
                                  const float *p, const float *lc, float *dx) {
  neural_ode_dfun_w<8>(desc, weights, n_node, n_modes, x, c, p, lc, dx);
}

void tvb_neural_ode_dfun_w16_sse42(const tvb_neural_ode_desc *desc,
                                   const float *weights, int n_node,
                                   int n_modes, const float *x, const float *c,
                                   const float *p, const float *lc, float *dx) {
  neural_ode_dfun_w<16>(desc, weights, n_node, n_modes, x, c, p, lc, dx);
}

}  // extern "C"
