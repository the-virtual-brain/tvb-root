#pragma once
/// @file tvb_dfuns.hpp
/// @brief Hand-written SIMD model `dfun` kernels, generic `dfun` dispatch, and
///        post-step state clamping for the TVB C++ backend. Pure C++17 header.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/tvb_abi.hpp"
#include "tvb_neural_ode_desc.hpp"
#include "../core/tvb_dual.hpp"

#ifdef TVB_HAVE_GEN_KERNELS_HPP
#include "models_kernels_gen.hpp"
#endif

#ifndef TVB_PI_F
#define TVB_PI_F 3.14159265358979323846f
#endif

// Portability: GCC/Clang inline hints; MSVC ignores them (attributes are
// only optimization hints here, not required for correctness).
#if defined(_MSC_VER) && !defined(__clang__)
#ifndef TVB_INLINE_HINT
#define TVB_INLINE_HINT inline
#endif
#ifndef TVB_NOINLINE
#define TVB_NOINLINE
#endif
#else
#ifndef TVB_INLINE_HINT
#define TVB_INLINE_HINT __attribute__((always_inline)) inline
#endif
#ifndef TVB_NOINLINE
#define TVB_NOINLINE __attribute__((noinline))
#endif
#endif
#ifndef TVB_INLINE
#define TVB_INLINE TVB_INLINE_HINT
#endif

namespace tvb {

// Runtime custom dfun function pointer signature (documented in tvb_ir_specs.hpp).
typedef int (*tvb_generic_fn_t)(int, float *, const float *, int, int, int,
                                int, const float *, const float *, int, int);

/// @addtogroup tvb_models
/// @{

/// @name Built-in hand-written model identifiers
/// @{
/// Legacy Montbrio-Pazo-Roxin alias (`dfun_MontbrioPazoRoxin_w` + `clamp_mpr`).
static constexpr int MOD_MPR = 0;      // legacy alias -> dfun_MontbrioPazoRoxin_w
/// ZerlautAdaptationFirstOrder hand-written kernel id.
static constexpr int MOD_ZER1 = 10;    // ZerlautAdaptationFirstOrder
/// ZerlautAdaptationSecondOrder hand-written kernel id.
static constexpr int MOD_ZER2 = 11;    // ZerlautAdaptationSecondOrder
/// CerebellarMF hand-written kernel id.
static constexpr int MOD_CRBL = 12;    // CerebellarMF
/// Built-in small MLP Neural ODE kernel id.
static constexpr int MOD_NEURAL_ODE = 13;  // Built-in small MLP Neural ODE
/// @}

/// @cond
// state access helper: (svar, node, mode, lane) layout
#define XOFF(sv) (((size_t)(sv) * (size_t)n_node * (size_t)n_modes + (size_t)node * (size_t)n_modes + (size_t)mode) * (size_t)W)

template <int W>
TVB_NOINLINE inline void clamp_mpr(float *x, int node, int mode, int n_node,
                                    int n_modes) {
  float *r = x + XOFF(0);
  for (int i = 0; i < W; i++) {
    if (r[i] < 0.f) r[i] = 0.f;
  }
}
#undef XOFF
/// @endcond

// Hand-written Zerlaut1, Zerlaut2, CerebellarMF, and legacy MPR kernels
// shared identically with tvb_isa_sse42.cpp and tvb_isa_avx2.cpp.
#include "tvb_handwritten_dfuns.inc"
#include "tvb_neural_ode_kernel.inc"

/// @brief Dispatch SIMD model derivative evaluation for lane width `W` at `(node, mode)`.
/// @tparam W SIMD lane width (`1`, `4`, `8`, or `16`).
/// @param model_id Registered model identifier.
/// @param dx Output derivative buffer `(n_svar, n_node, n_modes, W)`.
/// @param x Input state buffer `(n_svar, n_node, n_modes, W)`.
/// @param node Node index in `[0, n_node)`.
/// @param mode Mode index in `[0, n_modes)`.
/// @param n_node Total number of nodes.
/// @param n_modes Number of modes per node.
/// @param c Coupling input buffer `(n_cvar, n_node, n_modes, W)`.
/// @param p Parameter buffer `(n_node, n_parm, W)`.
/// @param n_parm Parameter count per node.
/// @param n_cvar Coupling variable count.
/// @param generic_fn Optional runtime custom `dfun` fallback (or `nullptr`).
/// @param derived Optional precomputed derived table buffer (or `nullptr`).
/// @param lc Optional local-coupling channel buffer (or `nullptr`).
/// @throws std::runtime_error If `model_id` is unknown or unhandled.
template <int W>
TVB_NOINLINE inline void dfun_dispatch(
    int model_id, float *dx, const float *x, int node, int mode, int n_node,
    int n_modes, const float *c, const float *p, int n_parm, int n_cvar,
    tvb_generic_fn_t generic_fn = nullptr, const float *derived = nullptr,
    const float *lc = nullptr) {
  (void)n_cvar;
  (void)derived;
  (void)lc;
  if (model_id >= 100) {
    // Generic (expression-generated) dfuns: x/c laid out node-major
    // (n_svar, n_node, n_modes, W); works for single- and multi-mode.
    // Compiled-in Layer 3 template <int W> kernels serve built-in ids first;
    // only when that table does not cover it (user-defined models added after
    // the build) does the runtime-injected library get a turn.
#ifdef TVB_HAVE_GEN_KERNELS_HPP
    if (tvb::gen::dfun_gen_dispatch<W>(model_id, dx, x, node, mode, n_node,
                                       n_modes, c, p, n_parm, derived, lc))
      return;
#elif defined(TVB_HAVE_BUILTIN_GEN)
    if (::tvb_builtin_dfun(model_id, dx, x, node, mode, n_node, n_modes,
                           c, p, n_parm, W))
      return;
#endif
    if (generic_fn != nullptr &&
        generic_fn(model_id, dx, x, node, mode, n_node, n_modes,
                   c, p, n_parm, W))
      return;
    // Neither table covered the id, so dx was never written: fail loudly.
    throw std::runtime_error("unknown generic model id " +
                             std::to_string(model_id));
  }
  switch (model_id) {
  case MOD_MPR: {
#ifdef TVB_HAVE_GEN_KERNELS_HPP
    dfun_mpr_legacy<W>(dx, x, node, mode, n_node, n_modes, c, p, n_parm,
                       n_cvar, lc);
    break;
#else
    throw std::runtime_error("unknown model id " + std::to_string(model_id));
#endif
  }
  case MOD_ZER1: dfun_zerlaut1<W>(dx, x, node, mode, n_node, n_modes, c, p, n_parm, lc); break;
  case MOD_ZER2: dfun_zerlaut2<W>(dx, x, node, mode, n_node, n_modes, c, p, n_parm, lc); break;
  case MOD_CRBL: dfun_crbl<W>(dx, x, node, mode, n_node, n_modes, c, p, n_parm); break;
  default: throw std::runtime_error("unknown model id " + std::to_string(model_id));
  }
}

/// @brief Apply post-step state variable clamping across all nodes and modes for `model_id`.
/// @tparam W SIMD lane width (`1`, `4`, `8`, or `16`).
/// @param model_id Registered model identifier.
/// @param x State buffer `(n_svar, n_node, n_modes, W)` updated in place.
/// @param node Unused legacy node parameter (clamping loops over `[0, n_node)`).
/// @param n_node Total number of nodes.
/// @param n_modes Number of modes per node.
template <int W>
TVB_NOINLINE inline void clamp_dispatch(int model_id, float *x, int node, int n_node,
                                         int n_modes) {
  (void)node;
  for (int j = 0; j < n_node; j++)
    for (int m = 0; m < n_modes; m++) {
      switch (model_id) {
      case MOD_MPR: clamp_mpr<W>(x, j, m, n_node, n_modes); break;
      default: break;
      }
    }
}

/// @}

}  // namespace tvb

#undef TVB_PI_F
#undef TVB_INLINE
#undef TVB_INLINE_HINT
#undef TVB_NOINLINE
