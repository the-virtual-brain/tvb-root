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
using ::tvb::eval_neural_ode_dfun;
using ::tvb::eval_neural_ode_dfun_with_isa;
using ::tvb::IsaKind;
using ::tvb::require_supported_isa;
using ::tvb::resolve_executor_isa;
}  // namespace ir

}  // namespace tvb
