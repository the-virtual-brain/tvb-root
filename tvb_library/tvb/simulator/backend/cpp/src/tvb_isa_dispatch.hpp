#pragma once
// Baseline-safe runtime ISA dispatch for TVB C++ v2 dfun kernels.
//
// Included by tvb_runner.hpp and tvb_sweep.hpp (compiled at universal SSE2
// baseline on portable x86_64 wheels, or native/NEON/WASM128 elsewhere).
// Under TVB_MULTI_ISA_X86, routes dfun evaluation to the separately compiled
// SSE4.2 or AVX2 translation unit via plain extern "C" symbols (zero COMDAT
// overlap) and throws std::runtime_error on SSE2-only x86_64 CPUs.

#include <cstddef>
#include <stdexcept>

#include "../tvb_abi.hpp"
#include "../tvb_dfuns.hpp"

#ifdef TVB_MULTI_ISA_X86
extern "C" {
int tvb_dfun_dispatch_w1_sse42(int model_id, int n_node, int n_modes,
                               int n_parm, int n_svar, int n_cvar,
                               const float *x, const float *c, const float *p,
                               const float *derived, const float *lc, int n_lc,
                               float *dx);
int tvb_dfun_dispatch_w4_sse42(int model_id, int n_node, int n_modes,
                               int n_parm, int n_svar, int n_cvar,
                               const float *x, const float *c, const float *p,
                               const float *derived, const float *lc, int n_lc,
                               float *dx);
int tvb_dfun_dispatch_w8_sse42(int model_id, int n_node, int n_modes,
                               int n_parm, int n_svar, int n_cvar,
                               const float *x, const float *c, const float *p,
                               const float *derived, const float *lc, int n_lc,
                               float *dx);
int tvb_dfun_dispatch_w16_sse42(int model_id, int n_node, int n_modes,
                                int n_parm, int n_svar, int n_cvar,
                                const float *x, const float *c, const float *p,
                                const float *derived, const float *lc, int n_lc,
                                float *dx);

int tvb_dfun_dispatch_w1_avx2(int model_id, int n_node, int n_modes, int n_parm,
                              int n_svar, int n_cvar, const float *x,
                              const float *c, const float *p,
                              const float *derived, const float *lc, int n_lc,
                              float *dx);
int tvb_dfun_dispatch_w4_avx2(int model_id, int n_node, int n_modes, int n_parm,
                              int n_svar, int n_cvar, const float *x,
                              const float *c, const float *p,
                              const float *derived, const float *lc, int n_lc,
                              float *dx);
int tvb_dfun_dispatch_w8_avx2(int model_id, int n_node, int n_modes, int n_parm,
                              int n_svar, int n_cvar, const float *x,
                              const float *c, const float *p,
                              const float *derived, const float *lc, int n_lc,
                              float *dx);
int tvb_dfun_dispatch_w16_avx2(int model_id, int n_node, int n_modes,
                               int n_parm, int n_svar, int n_cvar,
                               const float *x, const float *c, const float *p,
                               const float *derived, const float *lc, int n_lc,
                               float *dx);

int tvb_heun_fused_w1_sse42(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite);
int tvb_heun_fused_w4_sse42(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite);
int tvb_heun_fused_w8_sse42(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite);
int tvb_heun_fused_w16_sse42(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite);

int tvb_heun_fused_w1_avx2(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite);
int tvb_heun_fused_w4_avx2(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite);
int tvb_heun_fused_w8_avx2(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite);
int tvb_heun_fused_w16_avx2(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite);

void tvb_neural_ode_dfun_w1_sse42(const tvb_neural_ode_desc *desc,
                                  const float *weights, int n_node, int n_modes,
                                  const float *x, const float *c,
                                  const float *p, const float *lc, float *dx);
void tvb_neural_ode_dfun_w4_sse42(const tvb_neural_ode_desc *desc,
                                  const float *weights, int n_node, int n_modes,
                                  const float *x, const float *c,
                                  const float *p, const float *lc, float *dx);
void tvb_neural_ode_dfun_w8_sse42(const tvb_neural_ode_desc *desc,
                                  const float *weights, int n_node, int n_modes,
                                  const float *x, const float *c,
                                  const float *p, const float *lc, float *dx);
void tvb_neural_ode_dfun_w16_sse42(const tvb_neural_ode_desc *desc,
                                   const float *weights, int n_node,
                                   int n_modes, const float *x, const float *c,
                                   const float *p, const float *lc, float *dx);

void tvb_neural_ode_dfun_w1_avx2(const tvb_neural_ode_desc *desc,
                                 const float *weights, int n_node, int n_modes,
                                 const float *x, const float *c, const float *p,
                                 const float *lc, float *dx);
void tvb_neural_ode_dfun_w4_avx2(const tvb_neural_ode_desc *desc,
                                 const float *weights, int n_node, int n_modes,
                                 const float *x, const float *c, const float *p,
                                 const float *lc, float *dx);
void tvb_neural_ode_dfun_w8_avx2(const tvb_neural_ode_desc *desc,
                                 const float *weights, int n_node, int n_modes,
                                 const float *x, const float *c, const float *p,
                                 const float *lc, float *dx);
void tvb_neural_ode_dfun_w16_avx2(const tvb_neural_ode_desc *desc,
                                  const float *weights, int n_node, int n_modes,
                                  const float *x, const float *c,
                                  const float *p, const float *lc, float *dx);
}
#endif

namespace tvb {

inline IsaKind resolve_executor_isa() {
  const IsaKind isa = detect_isa();
#ifdef TVB_MULTI_ISA_X86
  if (isa == IsaKind::Sse2) {
    throw std::runtime_error(
        "TVB C++ backend requires SSE4.2 or AVX2 on x86_64; detected baseline SSE2 "
        "only");
  }
#endif
  return isa;
}

inline void require_supported_isa() { (void)resolve_executor_isa(); }

// Hot-path ISA dispatch using a pre-resolved IsaKind cached on runner
// construction (zero getenv/_dupenv_s/std::string allocations in the inner
// simulation loop).
template <int W>
inline int dispatch_dfun_isa_with_isa(IsaKind isa, int model_id, int n_node,
                                      int n_modes, int n_parm, int n_svar,
                                      int n_cvar, const float *x,
                                      const float *c, const float *p,
                                      const float *derived, const float *lc,
                                      int n_lc, float *dx) {
  (void)isa;
  (void)n_svar;
  (void)n_lc;
#ifdef TVB_MULTI_ISA_X86
  if (isa == IsaKind::Avx2) {
    if constexpr (W == 1) {
      return ::tvb_dfun_dispatch_w1_avx2(model_id, n_node, n_modes, n_parm,
                                         n_svar, n_cvar, x, c, p, derived, lc,
                                         n_lc, dx);
    } else if constexpr (W == 4) {
      return ::tvb_dfun_dispatch_w4_avx2(model_id, n_node, n_modes, n_parm,
                                         n_svar, n_cvar, x, c, p, derived, lc,
                                         n_lc, dx);
    } else if constexpr (W == 8) {
      return ::tvb_dfun_dispatch_w8_avx2(model_id, n_node, n_modes, n_parm,
                                         n_svar, n_cvar, x, c, p, derived, lc,
                                         n_lc, dx);
    } else if constexpr (W == 16) {
      return ::tvb_dfun_dispatch_w16_avx2(model_id, n_node, n_modes, n_parm,
                                          n_svar, n_cvar, x, c, p, derived, lc,
                                          n_lc, dx);
    }
  } else if (isa == IsaKind::Sse42) {
    if constexpr (W == 1) {
      return ::tvb_dfun_dispatch_w1_sse42(model_id, n_node, n_modes, n_parm,
                                          n_svar, n_cvar, x, c, p, derived, lc,
                                          n_lc, dx);
    } else if constexpr (W == 4) {
      return ::tvb_dfun_dispatch_w4_sse42(model_id, n_node, n_modes, n_parm,
                                          n_svar, n_cvar, x, c, p, derived, lc,
                                          n_lc, dx);
    } else if constexpr (W == 8) {
      return ::tvb_dfun_dispatch_w8_sse42(model_id, n_node, n_modes, n_parm,
                                          n_svar, n_cvar, x, c, p, derived, lc,
                                          n_lc, dx);
    } else if constexpr (W == 16) {
      return ::tvb_dfun_dispatch_w16_sse42(model_id, n_node, n_modes, n_parm,
                                           n_svar, n_cvar, x, c, p, derived, lc,
                                           n_lc, dx);
    }
  } else {
    throw std::runtime_error(
        "TVB C++ backend requires SSE4.2 or AVX2 on x86_64; detected baseline SSE2 "
        "only");
  }
#endif
  // Non-multi-ISA builds (ARM64 NEON, WASM32, editable -march=native) or
  // non-standard W not in {1, 4, 8, 16}: evaluate inline.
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
    case MOD_MPR:
#ifdef TVB_HAVE_GEN_KERNELS_HPP
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          dfun_dispatch<W>(model_id, dx, x, j, m, n_node, n_modes, c, p, n_parm,
                           n_cvar, nullptr, derived, lc);
        }
      }
      return 1;
#else
      return 0;
#endif
    case MOD_ZER1:
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          dfun_zerlaut1<W>(dx, x, j, m, n_node, n_modes, c, p, n_parm, lc);
        }
      }
      return 1;
    case MOD_ZER2:
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          dfun_zerlaut2<W>(dx, x, j, m, n_node, n_modes, c, p, n_parm, lc);
        }
      }
      return 1;
    case MOD_CRBL:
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

template <int W>
inline int dispatch_dfun_isa(int model_id, int n_node, int n_modes, int n_parm,
                             int n_svar, int n_cvar, const float *x,
                             const float *c, const float *p,
                             const float *derived, const float *lc, int n_lc,
                             float *dx) {
  return dispatch_dfun_isa_with_isa<W>(resolve_executor_isa(), model_id, n_node,
                                       n_modes, n_parm, n_svar, n_cvar, x, c, p,
                                       derived, lc, n_lc, dx);
}

template <int W>
inline int eval_dfun_with_isa(IsaKind isa, int model_id, int n_node,
                              int n_modes, int n_parm, int n_svar, int n_cvar,
                              const float *x, const float *c, const float *p,
                              const float *derived, const float *lc, int n_lc,
                              float *dx) {
  return dispatch_dfun_isa_with_isa<W>(isa, model_id, n_node, n_modes, n_parm,
                                       n_svar, n_cvar, x, c, p, derived, lc,
                                       n_lc, dx);
}

template <int W>
inline int eval_heun_fused_with_isa(
    IsaKind isa, int model_id, int n_node, int n_parm, int n_svar, int n_cvar,
    float dt, int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *x, float *xi_mid, const float *c0,
    const float *c1, const float *p, const float *nz0, const float *nz1,
    float *ring, uint8_t *lane_nonfinite) {
  (void)isa;
#ifdef TVB_MULTI_ISA_X86
  if (isa == IsaKind::Avx2) {
    if constexpr (W == 1) {
      return ::tvb_heun_fused_w1_avx2(
          model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap,
          ring_slot0, n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp,
          clamp_idx, clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring,
          lane_nonfinite);
    } else if constexpr (W == 4) {
      return ::tvb_heun_fused_w4_avx2(
          model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap,
          ring_slot0, n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp,
          clamp_idx, clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring,
          lane_nonfinite);
    } else if constexpr (W == 8) {
      return ::tvb_heun_fused_w8_avx2(
          model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap,
          ring_slot0, n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp,
          clamp_idx, clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring,
          lane_nonfinite);
    } else if constexpr (W == 16) {
      return ::tvb_heun_fused_w16_avx2(
          model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap,
          ring_slot0, n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp,
          clamp_idx, clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring,
          lane_nonfinite);
    }
  } else if (isa == IsaKind::Sse42) {
    if constexpr (W == 1) {
      return ::tvb_heun_fused_w1_sse42(
          model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap,
          ring_slot0, n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp,
          clamp_idx, clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring,
          lane_nonfinite);
    } else if constexpr (W == 4) {
      return ::tvb_heun_fused_w4_sse42(
          model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap,
          ring_slot0, n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp,
          clamp_idx, clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring,
          lane_nonfinite);
    } else if constexpr (W == 8) {
      return ::tvb_heun_fused_w8_sse42(
          model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap,
          ring_slot0, n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp,
          clamp_idx, clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring,
          lane_nonfinite);
    } else if constexpr (W == 16) {
      return ::tvb_heun_fused_w16_sse42(
          model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap,
          ring_slot0, n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp,
          clamp_idx, clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring,
          lane_nonfinite);
    }
  } else {
    throw std::runtime_error(
        "TVB C++ backend requires SSE4.2 or AVX2 on x86_64; detected baseline SSE2 "
        "only");
  }
#endif
#ifdef TVB_HAVE_GEN_KERNELS_HPP
  return heun_fused_mpr_kionex<W>(
      model_id, n_node, n_parm, n_svar, n_cvar, dt, n_sub, H_cap, ring_slot0,
      n_hc, hist_cvars, store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx,
      clamp_val, x, xi_mid, c0, c1, p, nz0, nz1, ring, lane_nonfinite);
#else
  (void)model_id; (void)n_node; (void)n_parm; (void)n_svar; (void)n_cvar;
  (void)dt; (void)n_sub; (void)H_cap; (void)ring_slot0; (void)n_hc;
  (void)hist_cvars; (void)store_mid_xi; (void)sv_lo; (void)sv_hi;
  (void)n_clamp; (void)clamp_idx; (void)clamp_val; (void)x; (void)xi_mid;
  (void)c0; (void)c1; (void)p; (void)nz0; (void)nz1; (void)ring;
  (void)lane_nonfinite;
  return 0;
#endif
}

template <int W>
inline int eval_dfun(int model_id, int n_node, int n_modes, int n_parm,
                     int n_svar, int n_cvar, const float *x, const float *c,
                     const float *p, const float *derived, const float *lc,
                     int n_lc, float *dx) {
  return dispatch_dfun_isa<W>(model_id, n_node, n_modes, n_parm, n_svar, n_cvar,
                              x, c, p, derived, lc, n_lc, dx);
}

template <int W>
inline void eval_neural_ode_dfun_with_isa(IsaKind isa,
                                          const tvb_neural_ode_desc *desc,
                                          const float *weights, int n_node,
                                          int n_modes, const float *x,
                                          const float *c, const float *p,
                                          const float *lc, float *dx) {
  (void)isa;
#ifdef TVB_MULTI_ISA_X86
  if (isa == IsaKind::Avx2) {
    if constexpr (W == 1) {
      ::tvb_neural_ode_dfun_w1_avx2(desc, weights, n_node, n_modes, x, c, p, lc,
                                    dx);
      return;
    } else if constexpr (W == 4) {
      ::tvb_neural_ode_dfun_w4_avx2(desc, weights, n_node, n_modes, x, c, p, lc,
                                    dx);
      return;
    } else if constexpr (W == 8) {
      ::tvb_neural_ode_dfun_w8_avx2(desc, weights, n_node, n_modes, x, c, p, lc,
                                    dx);
      return;
    } else if constexpr (W == 16) {
      ::tvb_neural_ode_dfun_w16_avx2(desc, weights, n_node, n_modes, x, c, p,
                                     lc, dx);
      return;
    }
  } else if (isa == IsaKind::Sse42) {
    if constexpr (W == 1) {
      ::tvb_neural_ode_dfun_w1_sse42(desc, weights, n_node, n_modes, x, c, p,
                                     lc, dx);
      return;
    } else if constexpr (W == 4) {
      ::tvb_neural_ode_dfun_w4_sse42(desc, weights, n_node, n_modes, x, c, p,
                                     lc, dx);
      return;
    } else if constexpr (W == 8) {
      ::tvb_neural_ode_dfun_w8_sse42(desc, weights, n_node, n_modes, x, c, p,
                                     lc, dx);
      return;
    } else if constexpr (W == 16) {
      ::tvb_neural_ode_dfun_w16_sse42(desc, weights, n_node, n_modes, x, c, p,
                                      lc, dx);
      return;
    }
  } else {
    throw std::runtime_error(
        "TVB C++ backend requires SSE4.2 or AVX2 on x86_64; detected baseline SSE2 "
        "only");
  }
#endif
  neural_ode_dfun_w<W>(desc, weights, n_node, n_modes, x, c, p, lc, dx);
}

template <int W>
inline void eval_neural_ode_dfun(const tvb_neural_ode_desc *desc,
                                 const float *weights, int n_node, int n_modes,
                                 const float *x, const float *c, const float *p,
                                 const float *lc, float *dx) {
  eval_neural_ode_dfun_with_isa<W>(resolve_executor_isa(), desc, weights,
                                   n_node, n_modes, x, c, p, lc, dx);
}

namespace ir {
using ::tvb::cpp_executor_supported;
using ::tvb::dispatch_dfun_isa;
using ::tvb::dispatch_dfun_isa_with_isa;
using ::tvb::eval_dfun;
using ::tvb::eval_dfun_with_isa;
using ::tvb::eval_heun_fused_with_isa;
using ::tvb::eval_neural_ode_dfun;
using ::tvb::eval_neural_ode_dfun_with_isa;
using ::tvb::IsaKind;
using ::tvb::require_supported_isa;
using ::tvb::resolve_executor_isa;
}  // namespace ir

}  // namespace tvb
