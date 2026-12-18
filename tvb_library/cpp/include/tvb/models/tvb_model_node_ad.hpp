#pragma once
// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under
// the terms of the GNU General Public License as published by the Free Software
// Foundation, either version 3 of the License, or (at your option) any later
// version.
// This program is distributed in the hope that it will be useful, but WITHOUT
// ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
// FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
// details.
// You should have received a copy of the GNU General Public License along with
// this program.  If not, see <http://www.gnu.org/licenses/>.
//
/// @file tvb_model_node_ad.hpp
/// @brief Standalone single-node model evaluation, forward-mode `Dual<double>`
///        exact Jacobians, and `DerivedRecompute` chain rules across all 30
///        stock TVB Neural Mass Models and built-in NeuralODE (`MOD_NEURAL_ODE = 13`).
///
/// Pure C++17 header with ZERO dependencies on `tvb_compiled_network.hpp`,
/// `tvb_runner.hpp`, `tvb_ir_specs.hpp`, or Python / nanobind. Designed to be
/// shared by `tvb_model_ad.hpp`, bifurcation / continuation tooling
/// (AUTO2000 & N-D Newton), and standalone WASM bridges.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "tvb_dfuns.hpp"
#include "../core/tvb_dual.hpp"
#include "tvb_model_registry.hpp"

namespace tvb::ir::ad {

/// @addtogroup tvb_models
/// @{

using ::tvb::ad::Dual;
using ::tvb::ad::tvb_ad_atan;
using ::tvb::ad::tvb_ad_exp;
using ::tvb::ad::tvb_ad_fabs;
using ::tvb::ad::tvb_ad_log;
using ::tvb::ad::tvb_ad_sqrt;
using ::tvb::ad::tvb_cast_scalar;
using ::tvb::ad::tvb_primal;

/// @brief Return `true` if `(model_name, param_name)` is a discrete/structural parameter with zero derivative.
inline bool is_discrete_param_by_name(const std::string &model_name,
                                      const std::string &param_name) {
  if (model_name == "Hopfield" && param_name == "dynamic") return true;
  if (model_name == "WilsonCowan" && param_name == "shift_sigmoid") return true;
  if ((model_name == "Epileptor" || model_name == "Epileptor2D" ||
       model_name == "EpileptorCodim3" || model_name == "EpileptorCodim3SlowMod" ||
       model_name == "EpileptorRestingState") &&
      (param_name == "modification" || param_name == "N")) {
    return true;
  }
  if (model_name == "CerebellarMF" &&
      (param_name == "use_legacy_goc_e_e" || param_name == "add_noise_mli_pc")) {
    return true;
  }
  return false;
}

/// @brief Return `true` if @p param_name on @p model_id is a discrete parameter with zero derivative.
inline bool is_discrete_param(int model_id, const std::string &param_name) {
  const ModelInfo *mi = ModelRegistry::instance().find_any_by_id(model_id);
  if (mi != nullptr) {
    if (is_discrete_param_by_name(mi->name, param_name)) {
      return true;
    }
    for (size_t k = 0;
         k < mi->parm_names.size() && k < mi->discrete_param_mask.size();
         ++k) {
      if (mi->parm_names[k] == param_name) {
        return mi->discrete_param_mask[k] != 0u;
      }
    }
  }
  return false;
}

/// @brief Return `true` if @p model_id couples state variables across modes (e.g., `ReducedSet*`).
inline bool is_mode_coupled_model(int model_id) {
  const ModelInfo *mi = ModelRegistry::instance().find_any_by_id(model_id);
  return mi != nullptr && mi->uses_mode_coupling;
}

/// @brief Return expected derived-table float count for @p model_id and @p n_modes.
/// @throws std::invalid_argument If `n_modes <= 0`.
inline size_t expected_derived_size(int model_id, int n_modes) {
  if (n_modes <= 0) {
    throw std::invalid_argument("expected_derived_size: n_modes must be > 0");
  }
  const ModelInfo *mi = ModelRegistry::instance().find_any_by_id(model_id);
  if (mi == nullptr) return 0u;
  return mi->expected_derived_size_for_modes(n_modes);
}

/// @brief Return `true` when @p param_idx enters `derived_data` recomputation for `ReducedSet*` models.
inline bool is_derived_recompute_param_index(int model_id, int param_idx) {
  const ModelInfo *mi = ModelRegistry::instance().find_any_by_id(model_id);
  return mi != nullptr && mi->is_derived_recompute_param_idx(param_idx);
}

// ---------------------------------------------------------------------------
// Single-node / multi-node templated dispatch across all 30 TVB models
// ---------------------------------------------------------------------------

/// @brief Evaluate model derivative `dx` for arbitrary scalar/dual type across `n_node` nodes.
/// @tparam Scalar Floating-point or `tvb::ad::Dual<T, K>` type.
/// @param model_id Registered model identifier.
/// @param n_node Number of nodes to evaluate.
/// @param n_modes Number of modes per node.
/// @param n_parm Parameter count per node.
/// @param n_cvar Coupling variable count.
/// @param x State buffer `(n_svar, n_node, n_modes)`.
/// @param c Coupling buffer `(n_cvar, n_node, n_modes)` or `nullptr`.
/// @param p Parameter buffer `(n_node, n_parm)` or `nullptr`.
/// @param derived Optional precomputed derived buffer (or `nullptr`).
/// @param lc Optional local-coupling buffer `(n_lc, n_node, n_modes)` or `nullptr`.
/// @param dx Output derivative buffer `(n_svar, n_node, n_modes)`.
/// @param expr_prog Optional pre-fetched `ExprProgram` pointer for dynamic models (or `nullptr`).
/// @param n_lc Runtime local-coupling channel count override (`-1` uses compiled count).
/// @throws std::runtime_error If `model_id` is unknown or compiled without generated kernels.
template <typename Scalar>
inline void eval_model_ad(int model_id, int n_node, int n_modes, int n_parm,
                          int n_cvar, const Scalar *x, const Scalar *c,
                          const Scalar *p, const Scalar *derived,
                          const Scalar *lc, Scalar *dx,
                          const tvb::models::ExprProgram *expr_prog = nullptr,
                          int n_lc = -1) {
  (void)derived;
  if (expr_prog != nullptr || model_id >= kFirstDynamicCustomModelId) {
    const tvb::models::ExprProgram *prog = expr_prog;
    std::shared_ptr<const tvb::models::ExprProgram> owned_prog;
    if (prog == nullptr) {
      owned_prog = ModelRegistry::instance().find_expr_program(model_id);
      prog = owned_prog.get();
    }
    if (prog == nullptr) {
      throw std::runtime_error("eval_model_ad: unknown custom model_id " +
                               std::to_string(model_id));
    }
    for (int j = 0; j < n_node; ++j) {
      for (int m = 0; m < n_modes; ++m) {
        prog->eval_scalar<Scalar>(dx, x, j, m, n_node, n_modes, c, p, n_parm,
                                  lc, n_cvar, n_lc);
      }
    }
    return;
  }
  if (model_id >= 100) {
#ifdef TVB_HAVE_GEN_KERNELS_HPP
    for (int j = 0; j < n_node; ++j) {
      for (int m = 0; m < n_modes; ++m) {
        if (!tvb::gen::ad::dfun_gen_ad_dispatch<Scalar>(
                model_id, dx, x, j, m, n_node, n_modes, c, p, n_parm, derived,
                lc)) {
          throw std::runtime_error("eval_model_ad: unsupported generated model_id " +
                                   std::to_string(model_id));
        }
      }
    }
    return;
#else
    throw std::runtime_error(
        "eval_model_ad: built without TVB_HAVE_GEN_KERNELS_HPP");
#endif
  }

  switch (model_id) {
    case ::tvb::MOD_MPR:
#ifdef TVB_HAVE_GEN_KERNELS_HPP
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          ::tvb::dfun_mpr_legacy_ad<Scalar>(dx, x, j, m, n_node, n_modes, c, p,
                                            n_parm, n_cvar, lc);
        }
      }
      return;
#else
      throw std::runtime_error(
          "eval_model_ad: MOD_MPR requires TVB_HAVE_GEN_KERNELS_HPP");
#endif
    case ::tvb::MOD_ZER1:
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          ::tvb::dfun_zerlaut1_ad<Scalar>(dx, x, j, m, n_node, n_modes, c, p,
                                          n_parm, lc);
        }
      }
      return;
    case ::tvb::MOD_ZER2:
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          ::tvb::dfun_zerlaut2_ad<Scalar>(dx, x, j, m, n_node, n_modes, c, p,
                                          n_parm, lc);
        }
      }
      return;
    case ::tvb::MOD_CRBL:
      for (int j = 0; j < n_node; ++j) {
        for (int m = 0; m < n_modes; ++m) {
          ::tvb::dfun_crbl_ad<Scalar>(dx, x, j, m, n_node, n_modes, c, p,
                                      n_parm);
        }
      }
      return;
    default:
      throw std::runtime_error("eval_model_ad: unknown model_id " +
                               std::to_string(model_id));
  }
}

// ---------------------------------------------------------------------------
// C++ Templated DerivedRecompute Chain Rules
// ---------------------------------------------------------------------------

// Wichura's AS241 double-precision inverse standard normal CDF (~1e-15).
/// @brief Standard normal inverse CDF (`Phi^-1(p)`) in float64 precision (Acklam rational approximation).
inline double norm_ppf_f64(double p) {
  if (p <= 0.0) return -std::numeric_limits<double>::infinity();
  if (p >= 1.0) return std::numeric_limits<double>::infinity();
  const double q = p - 0.5;
  if (std::fabs(q) <= 0.425) {
    const double r = 0.180625 - q * q;
    const double num = ((((((2509.0809287301226727 * r +
                             33430.575583588128105) *
                                r +
                            67265.770927008700853) *
                               r +
                           45921.953931549871457) *
                              r +
                          13731.693765509461125) *
                             r +
                         1971.5909503025514427) *
                            r +
                        133.14166789178437745) *
                           r +
                       3.3871328727963666080;
    const double den = ((((((5226.4952788528545610 * r +
                             28729.085735721942674) *
                                r +
                            39307.895800092710610) *
                               r +
                           21213.794301586595867) *
                              r +
                          5394.1960214247511077) *
                             r +
                         687.18700749205790830) *
                            r +
                        42.313330701600911252) *
                           r +
                       1.0;
    return q * num / den;
  }
  double r = (q < 0.0) ? p : (1.0 - p);
  r = std::sqrt(-std::log(r));
  double val = 0.0;
  if (r <= 5.0) {
    r -= 1.6;
    const double num = ((((((7.74545014278341407640e-4 * r +
                             2.27238449892691845833e-2) *
                                r +
                            2.41780725177450611770e-1) *
                               r +
                           1.27045825245236838258e0) *
                              r +
                          3.64784832476320460504e0) *
                             r +
                         5.76949722146069140550e0) *
                            r +
                        4.63033784615654729595e0) *
                           r +
                       1.42343711074968357734e0;
    const double den = ((((((1.05075007164441684324e-9 * r +
                             5.47593808499534494600e-4) *
                                r +
                            1.51986665636164571966e-2) *
                               r +
                           1.48103976427480074590e-1) *
                              r +
                          6.89767334985100004550e-1) *
                             r +
                         1.67638483018380384940e0) *
                            r +
                        2.05319162663775882187e0) *
                           r +
                       1.0;
    val = num / den;
  } else {
    r -= 5.0;
    const double num = ((((((2.01033439929228813265e-7 * r +
                             2.71155556874348757815e-5) *
                                r +
                            1.24266094738807843860e-3) *
                               r +
                           2.65321895265761230930e-2) *
                              r +
                          2.96560571828504891230e-1) *
                             r +
                         1.78482653991729133580e0) *
                            r +
                        5.46378491116411436990e0) *
                           r +
                       6.65790464350110377720e0;
    const double den = ((((((2.04426310338993978564e-15 * r +
                             1.42151175831644588870e-7) *
                                r +
                            1.84631831751005468180e-5) *
                               r +
                           7.86869131145613259100e-4) *
                              r +
                          1.48753612908506148525e-2) *
                             r +
                         1.36929880922735805310e-1) *
                            r +
                        5.99832206555887937690e-1) *
                           r +
                       1.0;
    val = num / den;
  }
  return (q < 0.0) ? -val : val;
}

/// @brief Cached quantile grid `(z, dz)` used by `ReducedSet*` quadrature tables.
struct CachedNormQuantileGrid {
  /// Number of quadrature points.
  int n = 0;
  /// Standard normal quantiles `Phi^-1((i + 1) / (n + 1))`.
  std::vector<double> q;
  /// Standard normal PDF values `phi(q[i])`.
  std::vector<double> phi;  // kInvSqrt2Pi * exp(-0.5 * q[i]^2)
};

// Thread-local ring cache of standard-normal quantile grids keyed by n.
// Uses fixed-size std::array so simultaneous references for (nv, nu) never
// invalidate each other and zero heap allocations occur on cache hits.
/// @brief Return (and memoize) the standard normal quantile grid for size @p n.
/// @param n Number of quadrature points (`>= 1`).
/// @return Cached @ref CachedNormQuantileGrid reference.
/// @throws std::invalid_argument If `n < 1`.
inline const CachedNormQuantileGrid &cached_norm_quantile_grid(int n) {
  if (n < 1) {
    throw std::invalid_argument("cached_norm_quantile_grid: n must be >= 1");
  }
  constexpr size_t kCacheSlots = 8u;
  constexpr double kInvSqrt2Pi = 0.39894228040143267794;
  thread_local std::array<CachedNormQuantileGrid, kCacheSlots> cache{};
  thread_local size_t next_slot = 0u;

  for (size_t s = 0; s < kCacheSlots; ++s) {
    if (cache[s].n == n) {
      return cache[s];
    }
  }

  CachedNormQuantileGrid &slot = cache[next_slot];
  next_slot = (next_slot + 1u) % kCacheSlots;
  slot.n = n;
  const size_t n_sz = static_cast<size_t>(n);
  slot.q.resize(n_sz);
  slot.phi.resize(n_sz);
  const double step = 1.0 / (static_cast<double>(n) + 1.0);
  for (size_t i = 0; i < n_sz; ++i) {
    const double qi = norm_ppf_f64(step * static_cast<double>(i + 1));
    slot.q[i] = qi;
    slot.phi[i] = kInvSqrt2Pi * std::exp(-0.5 * qi * qi);
  }
  return slot;
}

// Recompute ReducedSetFitzHughNagumo (derived_size = 45 for n_modes = 3)
// derived_data cleanly in <Scalar> from model params + (nu, nv).
// Uses exact analytical scaling from the standard-normal quantile grids so
// gradients wrt (mu, sigma, a, ...) flow smoothly.
// ReducedSetFitzHughNagumo param order:
//   0=tau, 1=a, 2=b, 3=K11, 4=K12, 5=K21, 6=sigma, 7=mu
// Derived field order (alphabetical per dfungen._derived_field_spec):
//   0..8:   Aik (n_modes * n_modes)
//   9..17:  Bik (n_modes * n_modes)
//   18..26: Cik (n_modes * n_modes)
//   27..29: IE_i (n_modes)
//   30..32: II_i (n_modes)
//   33..35: e_i (n_modes)
//   36..38: f_i (n_modes)
//   39..41: m_i (n_modes)
//   42..44: n_i (n_modes)
/// @brief Differentiable `ReducedSetFitzHughNagumo` derived quadrature table recomputation.
/// @tparam Scalar Floating-point or `tvb::ad::Dual` type.
/// @param params Node parameter slice (at least 8 entries).
/// @param n_modes Number of modes (must divide @p nu and @p nv).
/// @param nu Inhibitory quadrature grid count (`>= 2`).
/// @param nv Excitatory quadrature grid count (`>= 2`).
/// @param derived_out Output buffer of length `3 * n_modes^2 + 6 * n_modes`.
/// @throws std::invalid_argument If `n_modes <= 0`, `nu < 2`, `nv < 2`, or grid counts are not divisible by `n_modes`.
template <typename Scalar>
inline void recompute_rsfhn_derived(const Scalar *params, int n_modes, int nu,
                                    int nv, Scalar *derived_out) {
  if (n_modes <= 0 || nv < 2 || nu < 2 || (nv % n_modes) != 0 ||
      (nu % n_modes) != 0) {
    throw std::invalid_argument(
        "recompute_rsfhn_derived: invalid n_modes/nu/nv");
  }
  using Inner = ::tvb::ad::PromoteDoubleT<Scalar>;
  const Inner a = tvb_cast_scalar<Inner>(params[1]);
  const Inner sigma = tvb_cast_scalar<Inner>(params[6]);
  const Inner mu = tvb_cast_scalar<Inner>(params[7]);

  const size_t nm = static_cast<size_t>(n_modes);
  const size_t nv_sz = static_cast<size_t>(nv);
  const size_t nu_sz = static_cast<size_t>(nu);

  const CachedNormQuantileGrid &grid_v = cached_norm_quantile_grid(nv);
  const CachedNormQuantileGrid &grid_u = cached_norm_quantile_grid(nu);
  const std::vector<double> &qv = grid_v.q;
  const std::vector<double> &qu = grid_u.q;
  const std::vector<double> &phiv = grid_v.phi;
  const std::vector<double> &phiu = grid_u.phi;

  std::vector<Inner> Zv(nv_sz), Zu(nu_sz), g1(nv_sz), g2(nu_sz);
  const Inner inv_sigma = Inner(1.0) / sigma;
  for (size_t i = 0; i < nv_sz; ++i) {
    Zv[i] = mu + sigma * Inner(qv[i]);
    g1[i] = Inner(phiv[i]) * inv_sigma;
  }
  for (size_t i = 0; i < nu_sz; ++i) {
    Zu[i] = mu + sigma * Inner(qu[i]);
    g2[i] = Inner(phiu[i]) * inv_sigma;
  }

  auto trapz_mode = [](const std::vector<Inner> &vals,
                       const std::vector<Inner> &z, size_t beg,
                       size_t end) -> Inner {
    Inner acc(0.0);
    if (beg > 0u) {
      acc += Inner(0.5) * vals[beg] * (z[beg] - z[beg - 1u]);
    }
    for (size_t i = beg; i + 1 < end; ++i) {
      acc += Inner(0.5) * (vals[i] + vals[i + 1]) * (z[i + 1] - z[i]);
    }
    if (end < z.size()) {
      acc += Inner(0.5) * vals[end - 1u] * (z[end] - z[end - 1u]);
    }
    return acc;
  };
  auto trapz_prod = [](const std::vector<Inner> &w,
                       const std::vector<Inner> &vals,
                       const std::vector<Inner> &z, size_t beg,
                       size_t end) -> Inner {
    Inner acc(0.0);
    if (beg > 0u) {
      acc += Inner(0.5) * (w[beg] * vals[beg]) * (z[beg] - z[beg - 1u]);
    }
    for (size_t i = beg; i + 1 < end; ++i) {
      acc += Inner(0.5) * (w[i] * vals[i] + w[i + 1] * vals[i + 1]) *
             (z[i + 1] - z[i]);
    }
    if (end < z.size()) {
      acc +=
          Inner(0.5) * (w[end - 1u] * vals[end - 1u]) * (z[end] - z[end - 1u]);
    }
    return acc;
  };

  const size_t nv_pm = nv_sz / nm;
  const size_t nu_pm = nu_sz / nm;
  std::vector<Inner> V(nv_sz, Inner(0.0)), U(nu_sz, Inner(0.0));
  for (size_t m = 0; m < nm; ++m) {
    const size_t vbeg = m * nv_pm;
    const size_t vend = vbeg + nv_pm;
    Inner nv2 = Zv[vend - 1u] - Zv[vbeg];
    if (vbeg > 0u) nv2 += Inner(0.5) * (Zv[vbeg] - Zv[vbeg - 1u]);
    if (vend < nv_sz) nv2 += Inner(0.5) * (Zv[vend] - Zv[vend - 1u]);
    const Inner inv_norm_v = Inner(1.0) / tvb_ad_sqrt(nv2);
    for (size_t i = vbeg; i < vend; ++i) V[i] = inv_norm_v;

    const size_t ubeg = m * nu_pm;
    const size_t uend = ubeg + nu_pm;
    Inner nu2 = Zu[uend - 1u] - Zu[ubeg];
    if (ubeg > 0u) nu2 += Inner(0.5) * (Zu[ubeg] - Zu[ubeg - 1u]);
    if (uend < nu_sz) nu2 += Inner(0.5) * (Zu[uend] - Zu[uend - 1u]);
    const Inner inv_norm_u = Inner(1.0) / tvb_ad_sqrt(nu2);
    for (size_t i = ubeg; i < uend; ++i) U[i] = inv_norm_u;
  }

  std::vector<Inner> intV(nm), intG1V(nm), intU(nm), intG2U(nm);
  std::vector<Inner> V3(nv_sz), U3(nu_sz);
  for (size_t i = 0; i < nv_sz; ++i) V3[i] = V[i] * V[i] * V[i];
  for (size_t i = 0; i < nu_sz; ++i) U3[i] = U[i] * U[i] * U[i];

  const size_t off_A = 0u;
  const size_t off_B = nm * nm;
  const size_t off_C = 2u * nm * nm;
  const size_t off_IE = 3u * nm * nm;
  const size_t off_II = off_IE + nm;
  const size_t off_e = off_II + nm;
  const size_t off_f = off_e + nm;
  const size_t off_m = off_f + nm;
  const size_t off_n = off_m + nm;

  for (size_t m = 0; m < nm; ++m) {
    const size_t vbeg = m * nv_pm, vend = vbeg + nv_pm;
    const size_t ubeg = m * nu_pm, uend = ubeg + nu_pm;
    intV[m] = trapz_mode(V, Zv, vbeg, vend);
    intG1V[m] = trapz_prod(g1, V, Zv, vbeg, vend);
    intU[m] = trapz_mode(U, Zu, ubeg, uend);
    intG2U[m] = trapz_prod(g2, U, Zu, ubeg, uend);

    derived_out[off_IE + m] =
        tvb_cast_scalar<Scalar>(trapz_prod(Zv, V, Zv, vbeg, vend));
    derived_out[off_II + m] =
        tvb_cast_scalar<Scalar>(trapz_prod(Zu, U, Zu, ubeg, uend));
    derived_out[off_e + m] =
        tvb_cast_scalar<Scalar>(trapz_prod(V, V3, Zv, vbeg, vend));
    derived_out[off_f + m] =
        tvb_cast_scalar<Scalar>(trapz_prod(U, U3, Zu, ubeg, uend));
    derived_out[off_m + m] = tvb_cast_scalar<Scalar>(a * intV[m]);
    derived_out[off_n + m] = tvb_cast_scalar<Scalar>(a * intU[m]);
  }
  // Aik = (intV[:,None] @ intG1V[None,:]).T -> row i, col j = intV[j] * intG1V[i]
  // Bik = intV[:,None] @ intG2U[None,:]     -> row i, col j = intV[i] * intG2U[j]
  // Cik = (intU[:,None] @ intG1V[None,:]).T -> row i, col j = intU[j] * intG1V[i]
  for (size_t i = 0; i < nm; ++i) {
    for (size_t j = 0; j < nm; ++j) {
      derived_out[off_A + i * nm + j] =
          tvb_cast_scalar<Scalar>(intV[j] * intG1V[i]);
      derived_out[off_B + i * nm + j] =
          tvb_cast_scalar<Scalar>(intV[i] * intG2U[j]);
      derived_out[off_C + i * nm + j] =
          tvb_cast_scalar<Scalar>(intU[j] * intG1V[i]);
    }
  }
}

// Recompute ReducedSetHindmarshRose (derived_size = 63 for n_modes = 3)
// param order: 0=r, 1=a, 2=b, 3=c, 4=d, 5=s, 6=xo, 7=K11, 8=K12, 9=K21, 10=sigma, 11=mu
// derived order: Aik(9), Bik(9), Cik(9), IE_i(3), II_i(3), a_i(3), b_i(3), c_i(3),
//                d_i(3), e_i(3), f_i(3), h_i(3), m_i(3), n_i(3), p_i(3).
/// @brief Differentiable `ReducedSetHindmarshRose` derived quadrature table recomputation.
/// @tparam Scalar Floating-point or `tvb::ad::Dual` type.
/// @param params Node parameter slice (at least 12 entries).
/// @param n_modes Number of modes (must divide @p nu and @p nv).
/// @param nu Inhibitory quadrature grid count (`>= 2`).
/// @param nv Excitatory quadrature grid count (`>= 2`).
/// @param corrected_d_p Whether to use the corrected `d_i`/`p_i` quadrature weighting.
/// @param derived_out Output buffer of length `3 * n_modes^2 + 12 * n_modes`.
/// @throws std::invalid_argument If `n_modes <= 0`, `nu < 2`, `nv < 2`, or grid counts are not divisible by `n_modes`.
template <typename Scalar>
inline void recompute_rshr_derived(const Scalar *params, int n_modes, int nu,
                                   int nv, bool corrected_d_p,
                                   Scalar *derived_out) {
  if (n_modes <= 0 || nv < 2 || nu < 2 || (nv % n_modes) != 0 ||
      (nu % n_modes) != 0) {
    throw std::invalid_argument(
        "recompute_rshr_derived: invalid n_modes/nu/nv");
  }
  using Inner = ::tvb::ad::PromoteDoubleT<Scalar>;
  const Inner r = tvb_cast_scalar<Inner>(params[0]);
  const Inner a = tvb_cast_scalar<Inner>(params[1]);
  const Inner b = tvb_cast_scalar<Inner>(params[2]);
  const Inner c = tvb_cast_scalar<Inner>(params[3]);
  const Inner d = tvb_cast_scalar<Inner>(params[4]);
  const Inner s = tvb_cast_scalar<Inner>(params[5]);
  const Inner xo = tvb_cast_scalar<Inner>(params[6]);
  const Inner sigma = tvb_cast_scalar<Inner>(params[10]);
  const Inner mu = tvb_cast_scalar<Inner>(params[11]);

  const size_t nm = static_cast<size_t>(n_modes);
  const size_t nv_sz = static_cast<size_t>(nv);
  const size_t nu_sz = static_cast<size_t>(nu);

  const CachedNormQuantileGrid &grid_v = cached_norm_quantile_grid(nv);
  const CachedNormQuantileGrid &grid_u = cached_norm_quantile_grid(nu);
  const std::vector<double> &qv = grid_v.q;
  const std::vector<double> &qu = grid_u.q;
  const std::vector<double> &phiv = grid_v.phi;
  const std::vector<double> &phiu = grid_u.phi;

  std::vector<Inner> Iv(nv_sz), Iu(nu_sz), g1(nv_sz), g2(nu_sz);
  const Inner inv_sigma = Inner(1.0) / sigma;
  for (size_t i = 0; i < nv_sz; ++i) {
    Iv[i] = mu + sigma * Inner(qv[i]);
    g1[i] = Inner(phiv[i]) * inv_sigma;
  }
  for (size_t i = 0; i < nu_sz; ++i) {
    Iu[i] = mu + sigma * Inner(qu[i]);
    g2[i] = Inner(phiu[i]) * inv_sigma;
  }

  auto trapz_mode = [](const std::vector<Inner> &vals,
                       const std::vector<Inner> &z, size_t beg,
                       size_t end) -> Inner {
    Inner acc(0.0);
    if (beg > 0u) {
      acc += Inner(0.5) * vals[beg] * (z[beg] - z[beg - 1u]);
    }
    for (size_t i = beg; i + 1 < end; ++i) {
      acc += Inner(0.5) * (vals[i] + vals[i + 1]) * (z[i + 1] - z[i]);
    }
    if (end < z.size()) {
      acc += Inner(0.5) * vals[end - 1u] * (z[end] - z[end - 1u]);
    }
    return acc;
  };
  auto trapz_prod = [](const std::vector<Inner> &w,
                       const std::vector<Inner> &vals,
                       const std::vector<Inner> &z, size_t beg,
                       size_t end) -> Inner {
    Inner acc(0.0);
    if (beg > 0u) {
      acc += Inner(0.5) * (w[beg] * vals[beg]) * (z[beg] - z[beg - 1u]);
    }
    for (size_t i = beg; i + 1 < end; ++i) {
      acc += Inner(0.5) * (w[i] * vals[i] + w[i + 1] * vals[i + 1]) *
             (z[i + 1] - z[i]);
    }
    if (end < z.size()) {
      acc +=
          Inner(0.5) * (w[end - 1u] * vals[end - 1u]) * (z[end] - z[end - 1u]);
    }
    return acc;
  };

  const size_t nv_pm = nv_sz / nm;
  const size_t nu_pm = nu_sz / nm;
  std::vector<Inner> V(nv_sz), U(nu_sz), V2(nv_sz), V3(nv_sz), U2(nu_sz), U3(nu_sz);
  for (size_t m = 0; m < nm; ++m) {
    const size_t vbeg = m * nv_pm, vend = vbeg + nv_pm;
    Inner nv2 = Iv[vend - 1u] - Iv[vbeg];
    if (vbeg > 0u) nv2 += Inner(0.5) * (Iv[vbeg] - Iv[vbeg - 1u]);
    if (vend < nv_sz) nv2 += Inner(0.5) * (Iv[vend] - Iv[vend - 1u]);
    const Inner inv_v = Inner(1.0) / tvb_ad_sqrt(nv2);
    for (size_t i = vbeg; i < vend; ++i) {
      V[i] = inv_v;
      V2[i] = inv_v * inv_v;
      V3[i] = V2[i] * inv_v;
    }
    const size_t ubeg = m * nu_pm, uend = ubeg + nu_pm;
    Inner nu2 = Iu[uend - 1u] - Iu[ubeg];
    if (ubeg > 0u) nu2 += Inner(0.5) * (Iu[ubeg] - Iu[ubeg - 1u]);
    if (uend < nu_sz) nu2 += Inner(0.5) * (Iu[uend] - Iu[uend - 1u]);
    const Inner inv_u = Inner(1.0) / tvb_ad_sqrt(nu2);
    for (size_t i = ubeg; i < uend; ++i) {
      U[i] = inv_u;
      U2[i] = inv_u * inv_u;
      U3[i] = U2[i] * inv_u;
    }
  }

  std::vector<Inner> intV(nm), intG1V(nm), intU(nm), intG2U(nm);
  const size_t off_A = 0u, off_B = nm * nm, off_C = 2u * nm * nm;
  const size_t off_IE = 3u * nm * nm;
  const size_t off_II = off_IE + nm, off_ai = off_II + nm, off_bi = off_ai + nm;
  const size_t off_ci = off_bi + nm, off_di = off_ci + nm, off_ei = off_di + nm;
  const size_t off_fi = off_ei + nm, off_hi = off_fi + nm, off_mi = off_hi + nm;
  const size_t off_ni = off_mi + nm, off_pi = off_ni + nm;

  for (size_t m = 0; m < nm; ++m) {
    const size_t vbeg = m * nv_pm, vend = vbeg + nv_pm;
    const size_t ubeg = m * nu_pm, uend = ubeg + nu_pm;
    intV[m] = trapz_mode(V, Iv, vbeg, vend);
    intG1V[m] = trapz_prod(g1, V, Iv, vbeg, vend);
    intU[m] = trapz_mode(U, Iu, ubeg, uend);
    intG2U[m] = trapz_prod(g2, U, Iu, ubeg, uend);

    const Inner tV3 = trapz_prod(V, V2, Iv, vbeg, vend);
    const Inner tU3 = trapz_prod(U, U2, Iu, ubeg, uend);
    const Inner tV4 = trapz_prod(V, V3, Iv, vbeg, vend);
    const Inner tU4 = trapz_prod(U, U3, Iu, ubeg, uend);

    derived_out[off_IE + m] =
        tvb_cast_scalar<Scalar>(trapz_prod(Iv, V, Iv, vbeg, vend));
    derived_out[off_II + m] =
        tvb_cast_scalar<Scalar>(trapz_prod(Iu, U, Iu, ubeg, uend));
    derived_out[off_ai + m] = tvb_cast_scalar<Scalar>(a * tV4);
    derived_out[off_ei + m] = tvb_cast_scalar<Scalar>(a * tU4);
    derived_out[off_bi + m] = tvb_cast_scalar<Scalar>(b * tV3);
    derived_out[off_fi + m] = tvb_cast_scalar<Scalar>(b * tU3);
    derived_out[off_ci + m] = tvb_cast_scalar<Scalar>(c * intV[m]);
    derived_out[off_hi + m] = tvb_cast_scalar<Scalar>(c * intU[m]);
    if (corrected_d_p) {
      derived_out[off_di + m] = tvb_cast_scalar<Scalar>(d * tV3);
      derived_out[off_pi + m] = tvb_cast_scalar<Scalar>(d * tU3);
    } else {
      derived_out[off_di + m] = tvb_cast_scalar<Scalar>(d * intV[m]);
      derived_out[off_pi + m] = tvb_cast_scalar<Scalar>(d * intU[m]);
    }
    const Inner rsx = r * s * xo;
    derived_out[off_mi + m] = tvb_cast_scalar<Scalar>(rsx * intV[m]);
    derived_out[off_ni + m] = tvb_cast_scalar<Scalar>(rsx * intU[m]);
  }
  for (size_t i = 0; i < nm; ++i) {
    for (size_t j = 0; j < nm; ++j) {
      derived_out[off_A + i * nm + j] =
          tvb_cast_scalar<Scalar>(intV[j] * intG1V[i]);
      derived_out[off_B + i * nm + j] =
          tvb_cast_scalar<Scalar>(intV[i] * intG2U[j]);
      derived_out[off_C + i * nm + j] =
          tvb_cast_scalar<Scalar>(intU[j] * intG1V[i]);
    }
  }
}

// Recompute EpileptorCodim3 (id 106) E0..F2 slots (indices 7..12) from
// (mu1_start, mu2_start, nu_start, mu1_stop, mu2_stop, nu_stop).
// Also applies to each great-arc pair (G0..H2 or L0..M2) of
// EpileptorCodim3SlowMod (id 107).
/// @brief Differentiable great-arc basis computation for `EpileptorCodim3` models.
template <typename Scalar>
inline void recompute_epileptor_codim3_arc(const Scalar &mu1_start,
                                           const Scalar &mu2_start,
                                           const Scalar &nu_start,
                                           const Scalar &mu1_stop,
                                           const Scalar &mu2_stop,
                                           const Scalar &nu_stop,
                                           Scalar *params_out_E0_to_F2) {
  using Inner = ::tvb::ad::PromoteDoubleT<Scalar>;
  const Inner A0 = tvb_cast_scalar<Inner>(mu2_start);
  const Inner A1 = -tvb_cast_scalar<Inner>(mu1_start);
  const Inner A2 = tvb_cast_scalar<Inner>(nu_start);
  const Inner B0 = tvb_cast_scalar<Inner>(mu2_stop);
  const Inner B1 = -tvb_cast_scalar<Inner>(mu1_stop);
  const Inner B2 = tvb_cast_scalar<Inner>(nu_stop);
  const Inner normA = tvb_ad_sqrt(A0 * A0 + A1 * A1 + A2 * A2);
  const Inner C0 = A1 * B2 - A2 * B1;
  const Inner C1 = A2 * B0 - A0 * B2;
  const Inner C2 = A0 * B1 - A1 * B0;
  const Inner Fx = C1 * A2 - C2 * A1;
  const Inner Fy = C2 * A0 - C0 * A2;
  const Inner Fz = C0 * A1 - C1 * A0;
  const Inner normF = tvb_ad_sqrt(Fx * Fx + Fy * Fy + Fz * Fz);
  if (static_cast<double>(tvb_primal(normA)) > 0.0) {
    params_out_E0_to_F2[0] = tvb_cast_scalar<Scalar>(A0 / normA);
    params_out_E0_to_F2[1] = tvb_cast_scalar<Scalar>(A1 / normA);
    params_out_E0_to_F2[2] = tvb_cast_scalar<Scalar>(A2 / normA);
  } else {
    params_out_E0_to_F2[0] = Scalar(0);
    params_out_E0_to_F2[1] = Scalar(0);
    params_out_E0_to_F2[2] = Scalar(0);
  }
  if (static_cast<double>(tvb_primal(normF)) > 0.0) {
    params_out_E0_to_F2[3] = tvb_cast_scalar<Scalar>(Fx / normF);
    params_out_E0_to_F2[4] = tvb_cast_scalar<Scalar>(Fy / normF);
    params_out_E0_to_F2[5] = tvb_cast_scalar<Scalar>(Fz / normF);
  } else {
    params_out_E0_to_F2[3] = Scalar(0);
    params_out_E0_to_F2[4] = Scalar(0);
    params_out_E0_to_F2[5] = Scalar(0);
  }
}

// ---------------------------------------------------------------------------
// Standalone Single-Node Evaluation & Exact Dual<double> Jacobian API
//
// Designed for bifurcation/continuation solvers (AUTO2000, N-D Newton) and
// WASM phase-plane bridges.
//
// Array Layouts (ndim = n_svar * n_modes):
//   - State vector u[ndim] and RHS f_out[ndim]:
//       flattened (n_svar, n_modes) row-major: index i = s * n_modes + m
//       for state variable s in [0, n_svar) and mode m in [0, n_modes).
//       When n_modes == 1, i = s.
//   - Coupling coupling[n_cvar * n_modes]:
//       flattened (n_cvar, n_modes) row-major: index q * n_modes + m.
//   - Local coupling local_coupling[n_lc_channels * n_modes]:
//       flattened (n_lc_channels, n_modes) row-major: index ch * n_modes + m.
//   - State Jacobian dfdu_out[ndim * ndim]:
//       row-major (ndim, ndim): dfdu_out[i * ndim + j] = df_i / du_j.
//   - Parameter Jacobian dfdp_out[ndim * n_active_params]:
//       row-major (ndim, n_active_params):
//         dfdp_out[i * n_active_params + k] = df_i / dp_{active_param_indices[k]}.
// ---------------------------------------------------------------------------

/// @brief Standalone single-node NeuralODE payload (zero dependencies on `tvb_compiled_network.hpp`).
struct NodeNeuralOdeData {
  /// Plain-C MLP descriptor with non-owning normalization pointers into this struct's vectors.
  tvb_neural_ode_desc desc{};
  /// Flattened float64 MLP layer weights and biases.
  std::vector<double> weights;
  /// Parameter names (`length == desc.n_parm`).
  std::vector<std::string> parm_names;
  /// Optional input normalization mean vector (`dims[0]`).
  std::vector<float> in_mean;
  /// Optional input normalization inverse std vector (`dims[0]`).
  std::vector<float> in_inv_std;
  /// Optional output denormalization scale vector (`n_svar`).
  std::vector<float> out_scale;
  /// Optional output denormalization bias vector (`n_svar`).
  std::vector<float> out_bias;

  /// @brief Default-construct an empty Neural ODE payload.
  NodeNeuralOdeData() = default;

  /// @brief Rebind @ref desc normalization pointers to this instance's storage.
  void refresh_desc_ptrs() {
    desc.has_in_norm = (!in_mean.empty() && !in_inv_std.empty()) ? 1 : 0;
    desc.has_out_norm = (!out_scale.empty() && !out_bias.empty()) ? 1 : 0;
    desc.in_mean = desc.has_in_norm ? in_mean.data() : nullptr;
    desc.in_inv_std = desc.has_in_norm ? in_inv_std.data() : nullptr;
    desc.out_scale = desc.has_out_norm ? out_scale.data() : nullptr;
    desc.out_bias = desc.has_out_norm ? out_bias.data() : nullptr;
  }

  /// @brief Copy constructor preserving internal normalization pointer integrity.
  NodeNeuralOdeData(const NodeNeuralOdeData &other)
      : desc(other.desc),
        weights(other.weights),
        parm_names(other.parm_names),
        in_mean(other.in_mean),
        in_inv_std(other.in_inv_std),
        out_scale(other.out_scale),
        out_bias(other.out_bias) {
    refresh_desc_ptrs();
  }

  /// @brief Move constructor rebinding normalization pointers after move.
  NodeNeuralOdeData(NodeNeuralOdeData &&other) noexcept
      : desc(other.desc),
        weights(std::move(other.weights)),
        parm_names(std::move(other.parm_names)),
        in_mean(std::move(other.in_mean)),
        in_inv_std(std::move(other.in_inv_std)),
        out_scale(std::move(other.out_scale)),
        out_bias(std::move(other.out_bias)) {
    refresh_desc_ptrs();
    other.refresh_desc_ptrs();
  }

  /// @brief Copy assignment operator preserving internal normalization pointer integrity.
  NodeNeuralOdeData &operator=(const NodeNeuralOdeData &other) {
    if (this != &other) {
      desc = other.desc;
      weights = other.weights;
      parm_names = other.parm_names;
      in_mean = other.in_mean;
      in_inv_std = other.in_inv_std;
      out_scale = other.out_scale;
      out_bias = other.out_bias;
      refresh_desc_ptrs();
    }
    return *this;
  }

  /// @brief Move assignment operator rebinding normalization pointers after move.
  NodeNeuralOdeData &operator=(NodeNeuralOdeData &&other) noexcept {
    if (this != &other) {
      desc = other.desc;
      weights = std::move(other.weights);
      parm_names = std::move(other.parm_names);
      in_mean = std::move(other.in_mean);
      in_inv_std = std::move(other.in_inv_std);
      out_scale = std::move(other.out_scale);
      out_bias = std::move(other.out_bias);
      refresh_desc_ptrs();
      other.refresh_desc_ptrs();
    }
    return *this;
  }

  /// @brief Parse canonical activation name (`"tanh"`, `"silu"`, `"leaky_relu"`, `"softplus"`, `"elu"`).
  /// @param name Activation string identifier.
  /// @return Matching `TVB_NODE_ACT_*` constant.
  /// @throws std::invalid_argument If @p name is unrecognized.
  static int parse_activation_name(const std::string &name) {
    if (name == "tanh") return TVB_NODE_ACT_TANH;
    if (name == "silu") return TVB_NODE_ACT_SILU;
    if (name == "leaky_relu") return TVB_NODE_ACT_LEAKY_RELU;
    if (name == "softplus") return TVB_NODE_ACT_SOFTPLUS;
    if (name == "elu") return TVB_NODE_ACT_ELU;
    throw std::invalid_argument("NeuralODE: unknown activation '" + name + "'");
  }

  /// @brief Validate dimensions and construct a @ref NodeNeuralOdeData instance.
  /// @param n_svar Number of state variables (`[1, TVB_NEURAL_ODE_MAX_OUT]`).
  /// @param n_cvar Number of coupling variables.
  /// @param n_lc Number of local-coupling channels (`[0, 8]`).
  /// @param n_parm Number of scalar parameters.
  /// @param hidden_dims Hidden layer widths (`1..TVB_NEURAL_ODE_MAX_LAYERS-1` entries).
  /// @param activation Activation enum code (`TVB_NODE_ACT_*`).
  /// @param leaky_slope Slope/alpha for LeakyReLU / ELU activations.
  /// @param weights_in Flattened layer weights and biases matching layer dimensions.
  /// @param parm_names_in Optional parameter names (empty auto-generates `"p0"`, ...).
  /// @param in_mean_in Optional input normalization mean (`d_in` floats).
  /// @param in_inv_std_in Optional input normalization inverse std (`d_in` positive floats).
  /// @param out_scale_in Optional output denormalization scale (`n_svar` floats).
  /// @param out_bias_in Optional output denormalization bias (`n_svar` floats).
  /// @return Validated @ref NodeNeuralOdeData payload.
  /// @throws std::invalid_argument On out-of-bounds dimensions, non-finite values, or size mismatches.
  static NodeNeuralOdeData build(
      int n_svar, int n_cvar, int n_lc, int n_parm,
      const std::vector<int> &hidden_dims, int activation, float leaky_slope,
      const std::vector<double> &weights_in,
      const std::vector<std::string> &parm_names_in = {},
      const std::vector<float> &in_mean_in = {},
      const std::vector<float> &in_inv_std_in = {},
      const std::vector<float> &out_scale_in = {},
      const std::vector<float> &out_bias_in = {}) {
    if (n_svar < 1 || n_svar > TVB_NEURAL_ODE_MAX_OUT) {
      throw std::invalid_argument(
          "NeuralODE: n_svar must be in [1, " +
          std::to_string(TVB_NEURAL_ODE_MAX_OUT) + "]");
    }
    if (n_cvar < 0 || n_cvar > TVB_NEURAL_ODE_MAX_IN) {
      throw std::invalid_argument(
          "NeuralODE: n_cvar must be in [0, " +
          std::to_string(TVB_NEURAL_ODE_MAX_IN) + "]");
    }
    if (n_lc < 0 || n_lc > 8) {
      throw std::invalid_argument("NeuralODE: n_lc must be in [0, 8]");
    }
    if (n_parm < 0 || n_parm > TVB_NEURAL_ODE_MAX_IN) {
      throw std::invalid_argument(
          "NeuralODE: n_parm must be in [0, " +
          std::to_string(TVB_NEURAL_ODE_MAX_IN) + "]");
    }
    const int d_in = n_svar + n_cvar + n_lc + n_parm;
    if (d_in < 1 || d_in > TVB_NEURAL_ODE_MAX_IN) {
      throw std::invalid_argument(
          "NeuralODE: total input dim must be in [1, " +
          std::to_string(TVB_NEURAL_ODE_MAX_IN) + "]");
    }
    if (hidden_dims.empty() ||
        static_cast<int>(hidden_dims.size()) > TVB_NEURAL_ODE_MAX_LAYERS - 1) {
      throw std::invalid_argument(
          "NeuralODE: hidden_dims length must be in [1, " +
          std::to_string(TVB_NEURAL_ODE_MAX_LAYERS - 1) + "]");
    }
    if (activation < TVB_NODE_ACT_TANH || activation > TVB_NODE_ACT_ELU) {
      throw std::invalid_argument("NeuralODE: invalid activation enum");
    }
    if (!std::isfinite(leaky_slope)) {
      throw std::invalid_argument("NeuralODE: leaky_slope must be finite");
    }
    if (!parm_names_in.empty() &&
        parm_names_in.size() != static_cast<size_t>(n_parm)) {
      throw std::invalid_argument(
          "NeuralODE: parm_names length must be 0 or n_parm");
    }

    NodeNeuralOdeData out;
    std::memset(&out.desc, 0, sizeof(out.desc));
    out.desc.n_svar = static_cast<int32_t>(n_svar);
    out.desc.n_cvar = static_cast<int32_t>(n_cvar);
    out.desc.n_lc = static_cast<int32_t>(n_lc);
    out.desc.n_parm = static_cast<int32_t>(n_parm);
    out.desc.n_layers = static_cast<int32_t>(hidden_dims.size() + 1u);
    out.desc.dims[0] = static_cast<int32_t>(d_in);
    for (size_t i = 0; i < hidden_dims.size(); ++i) {
      const int h = hidden_dims[i];
      if (h < 1 || h > TVB_NEURAL_ODE_MAX_WIDTH) {
        throw std::invalid_argument(
            "NeuralODE: hidden layer width must be in [1, " +
            std::to_string(TVB_NEURAL_ODE_MAX_WIDTH) + "]");
      }
      out.desc.dims[i + 1u] = static_cast<int32_t>(h);
    }
    out.desc.dims[out.desc.n_layers] = static_cast<int32_t>(n_svar);

    int32_t off = 0;
    for (int l = 0; l < out.desc.n_layers; ++l) {
      const int32_t in_d = out.desc.dims[l];
      const int32_t out_d = out.desc.dims[l + 1];
      out.desc.w_offsets[l] = off;
      off += out_d * in_d;
      out.desc.b_offsets[l] = off;
      off += out_d;
    }
    out.desc.total_weights = off;
    out.desc.activation = static_cast<int32_t>(activation);
    out.desc.leaky_slope = leaky_slope;

    if (weights_in.size() != static_cast<size_t>(off)) {
      throw std::invalid_argument(
          "NeuralODE: weights size (" + std::to_string(weights_in.size()) +
          ") != expected (" + std::to_string(off) + ")");
    }
    for (double w : weights_in) {
      if (!std::isfinite(w)) {
        throw std::invalid_argument("NeuralODE: weights must be finite");
      }
    }
    out.weights = weights_in;

    if (!parm_names_in.empty()) {
      out.parm_names = parm_names_in;
    } else {
      out.parm_names.reserve(static_cast<size_t>(n_parm));
      for (int k = 0; k < n_parm; ++k) {
        out.parm_names.push_back("p" + std::to_string(k));
      }
    }

    const bool has_in_m = !in_mean_in.empty();
    const bool has_in_s = !in_inv_std_in.empty();
    if (has_in_m || has_in_s) {
      if (in_mean_in.size() != static_cast<size_t>(d_in) ||
          in_inv_std_in.size() != static_cast<size_t>(d_in)) {
        throw std::invalid_argument(
            "NeuralODE: in_mean and in_inv_std must both have length d_in");
      }
      for (float v : in_mean_in) {
        if (!std::isfinite(v)) {
          throw std::invalid_argument("NeuralODE: in_mean must be finite");
        }
      }
      for (float v : in_inv_std_in) {
        if (!std::isfinite(v) || !(v > 0.0f)) {
          throw std::invalid_argument(
              "NeuralODE: in_inv_std must be finite and positive");
        }
      }
      out.in_mean = in_mean_in;
      out.in_inv_std = in_inv_std_in;
    }

    const bool has_out_s = !out_scale_in.empty();
    const bool has_out_b = !out_bias_in.empty();
    if (has_out_s || has_out_b) {
      if (out_scale_in.size() != static_cast<size_t>(n_svar) ||
          out_bias_in.size() != static_cast<size_t>(n_svar)) {
        throw std::invalid_argument(
            "NeuralODE: out_scale and out_bias must both have length n_svar");
      }
      for (float v : out_scale_in) {
        if (!std::isfinite(v)) {
          throw std::invalid_argument("NeuralODE: out_scale must be finite");
        }
      }
      for (float v : out_bias_in) {
        if (!std::isfinite(v)) {
          throw std::invalid_argument("NeuralODE: out_bias must be finite");
        }
      }
      out.out_scale = out_scale_in;
      out.out_bias = out_bias_in;
    }

    out.refresh_desc_ptrs();
    return out;
  }
};

/// @brief Single-node evaluation context for continuation, phase-plane, and PRC engines.
struct NodeEvalContext {
  /// Registered model identifier (`::tvb::MOD_NEURAL_ODE` for Neural ODEs).
  int model_id = -1;
  /// Number of state variables (`n_svar`).
  int n_svar = 0;
  /// Number of coupling variables (`n_cvar`).
  int n_cvar = 0;
  /// Number of scalar parameters (`n_parm`).
  int n_parm = 0;
  /// Number of modes per node (`>= 1`).
  int n_modes = 1;
  /// Number of local-coupling input channels.
  int n_lc_channels = 0;
  /// Derived-table layout kind (resolved lazily from registry if `None`).
  DerivedKind derived_kind = DerivedKind::None;
  /// Great-arc preprocessing kind (resolved lazily from registry if `None`).
  Codim3ArcKind codim3_arc_kind = Codim3ArcKind::None;

  /// @brief Return effective @ref DerivedKind (using cached field or registry lookup).
  DerivedKind effective_derived_kind() const noexcept {
    if (derived_kind != DerivedKind::None) return derived_kind;
    const ModelInfo *mi = ModelRegistry::instance().find_any_by_id(model_id);
    return (mi != nullptr) ? mi->derived_kind : DerivedKind::None;
  }

  /// @brief Return effective @ref Codim3ArcKind (using cached field or registry lookup).
  Codim3ArcKind effective_codim3_arc_kind() const noexcept {
    if (codim3_arc_kind != Codim3ArcKind::None) return codim3_arc_kind;
    const ModelInfo *mi = ModelRegistry::instance().find_any_by_id(model_id);
    return (mi != nullptr) ? mi->codim3_arc_kind : Codim3ArcKind::None;
  }

  /// `true` when `model_id == ::tvb::MOD_NEURAL_ODE` and @ref neural_ode is populated.
  bool has_neural_ode = false;
  /// Optional NeuralODE payload when `model_id == ::tvb::MOD_NEURAL_ODE` (`13`).
  NodeNeuralOdeData neural_ode;
  /// Optional compiled `ExprProgram` snapshot for dynamic custom models (`model_id >= kFirstDynamicCustomModelId`).
  std::shared_ptr<const tvb::models::ExprProgram> expr_program;

  /// Base parameter vector (`n_parm`, or extended with 6/12 codim3 arc coordinates when `codim3_arc_in_params` is true).
  std::vector<double> base_params;

  /// Constant single-node coupling input (length `n_cvar * n_modes`; defaults to zeros).
  std::vector<double> coupling;

  /// Constant single-node local-coupling input (length `n_lc_channels * n_modes`; defaults to zeros).
  std::vector<double> local_coupling;

  /// Inhibitory quadrature grid count for `ReducedSet*` derived recomputation (`>= 2`).
  int nu = 1500;
  /// Excitatory quadrature grid count for `ReducedSet*` derived recomputation (`>= 2`).
  int nv = 1500;
  /// Whether `ReducedSetHindmarshRose` uses corrected `d_i`/`p_i` quadrature.
  bool rshr_corrected_d_p = true;
  /// Automatically recompute `ReducedSet*` derived tables from active parameters when `true`.
  bool auto_recompute_derived = true;
  /// Explicit derived-table override used when `auto_recompute_derived` is `false`.
  std::vector<double> derived_data;

  /// Enable `EpileptorCodim3` great-arc basis recomputation from @ref codim3_arc.
  bool has_codim3_arc = false;
  /// Six great-arc endpoints `{mu1_start, mu2_start, nu_start, mu1_stop, mu2_stop, nu_stop}` for `EpileptorCodim3`.
  std::array<double, 6> codim3_arc{};
  /// Enable `EpileptorCodim3SlowMod` dual great-arc recomputation from @ref codim3_slowmod_arcs.
  bool has_codim3_slowmod_arcs = false;
  /// Twelve great-arc endpoints (`{mu1_Ain..nu_Aend, mu1_Bin..nu_Bend}`) for `EpileptorCodim3SlowMod`.
  std::array<double, 12> codim3_slowmod_arcs{};
  /// When `true`, read trailing codim3 arc endpoints from `params[n_parm..]` and expose virtual indices.
  bool codim3_arc_in_params = false;

  /// @brief Return total single-node state dimension `n_svar * n_modes`.
  int ndim() const { return n_svar * n_modes; }

  /// @brief Construct a @ref NodeEvalContext from a registered @ref ModelInfo record.
  /// @param mi Model metadata record.
  /// @return Initialized @ref NodeEvalContext with default parameters and zeroed coupling buffers.
  static NodeEvalContext from_model_info(const ModelInfo &mi) {
    NodeEvalContext ctx;
    ctx.model_id = mi.id;
    ctx.n_svar = mi.n_svar;
    ctx.n_cvar = mi.n_cvar;
    ctx.n_parm = mi.n_parm;
    ctx.n_modes = (mi.n_modes > 0) ? mi.n_modes : 1;
    ctx.n_lc_channels = mi.n_lc_channels;
    ctx.derived_kind = mi.derived_kind;
    ctx.codim3_arc_kind = mi.codim3_arc_kind;
    if (mi.is_dynamic_expr || mi.id >= kFirstDynamicCustomModelId) {
      ctx.expr_program = ModelRegistry::instance().find_expr_program(mi.id);
    }
    ctx.base_params = (!mi.default_params.empty() &&
                       mi.default_params.size() == static_cast<size_t>(std::max(0, ctx.n_parm)))
                          ? std::vector<double>(mi.default_params.begin(), mi.default_params.end())
                          : std::vector<double>(static_cast<size_t>(std::max(0, ctx.n_parm)), 0.0);
    ctx.coupling.assign(
        static_cast<size_t>(std::max(0, ctx.n_cvar) * ctx.n_modes), 0.0);
    ctx.local_coupling.assign(
        static_cast<size_t>(std::max(0, ctx.n_lc_channels) * ctx.n_modes), 0.0);
    return ctx;
  }

  /// @brief Construct a @ref NodeEvalContext by registered numeric model id.
  /// @param mid Registered model identifier.
  /// @return Initialized @ref NodeEvalContext.
  /// @throws std::invalid_argument If @p mid is not found in @ref ModelRegistry.
  static NodeEvalContext from_model_id(int mid) {
    const ModelInfo *mi = ModelRegistry::instance().find_by_id(mid);
    if (mi == nullptr) {
      throw std::invalid_argument(
          "NodeEvalContext::from_model_id: unknown model_id " +
          std::to_string(mid));
    }
    return from_model_info(*mi);
  }

  /// @brief Construct a @ref NodeEvalContext by exact model class name.
  /// @param name Registered model name.
  /// @return Initialized @ref NodeEvalContext.
  /// @throws std::invalid_argument If @p name is not found in @ref ModelRegistry.
  static NodeEvalContext from_model_name(const std::string &name) {
    const ModelInfo *mi = ModelRegistry::instance().find_by_name(name);
    if (mi == nullptr) {
      throw std::invalid_argument(
          "NodeEvalContext::from_model_name: unknown model '" + name + "'");
    }
    return from_model_info(*mi);
  }

  /// @brief Construct a @ref NodeEvalContext wrapping a @ref NodeNeuralOdeData payload.
  /// @param node_data Validated Neural ODE MLP specification and weights.
  /// @param n_modes Number of modes per node (`> 0`).
  /// @return Initialized @ref NodeEvalContext.
  /// @throws std::invalid_argument If `n_modes <= 0`.
  static NodeEvalContext from_neural_ode(const NodeNeuralOdeData &node_data,
                                         int n_modes = 1) {
    if (n_modes <= 0) {
      throw std::invalid_argument(
          "NodeEvalContext::from_neural_ode: n_modes must be > 0");
    }
    NodeEvalContext ctx;
    ctx.model_id = ::tvb::MOD_NEURAL_ODE;
    ctx.n_svar = static_cast<int>(node_data.desc.n_svar);
    ctx.n_cvar = static_cast<int>(node_data.desc.n_cvar);
    ctx.n_parm = static_cast<int>(node_data.desc.n_parm);
    ctx.n_modes = n_modes;
    ctx.n_lc_channels = static_cast<int>(node_data.desc.n_lc);
    ctx.has_neural_ode = true;
    ctx.neural_ode = node_data;
    ctx.base_params.assign(static_cast<size_t>(std::max(0, ctx.n_parm)), 0.0);
    ctx.coupling.assign(
        static_cast<size_t>(std::max(0, ctx.n_cvar) * ctx.n_modes), 0.0);
    ctx.local_coupling.assign(
        static_cast<size_t>(std::max(0, ctx.n_lc_channels) * ctx.n_modes), 0.0);
    return ctx;
  }

  /// @brief Recompute external derived buffers (`ReducedSet*`) in `Scalar` from @p params.
  /// @details When `auto_recompute_derived` is `false` and `derived_data` is populated,
  ///          casts `derived_data` into @p derived_out. For models without external derived
  ///          buffers, clears @p derived_out.
  /// @tparam Scalar Floating-point or `tvb::ad::Dual` type.
  /// @param params Parameter vector of length `>= n_parm`.
  /// @param derived_out Output buffer receiving derived values.
  /// @throws std::invalid_argument If `derived_data` is smaller than `expected_derived_size(model_id, n_modes)`.
  template <typename Scalar>
  void recompute_derived(const Scalar *params,
                         std::vector<Scalar> &derived_out) const {
    const size_t exp_sz = expected_derived_size(model_id, n_modes);
    if (exp_sz == 0u) {
      derived_out.clear();
      return;
    }
    if (auto_recompute_derived && params != nullptr && nu >= 2 && nv >= 2 &&
        (nu % n_modes) == 0 && (nv % n_modes) == 0) {
      const DerivedKind dkind = effective_derived_kind();
      if (dkind == DerivedKind::ReducedSetFHN && n_parm >= 8) {
        derived_out.resize(exp_sz);
        recompute_rsfhn_derived<Scalar>(params, n_modes, nu, nv,
                                        derived_out.data());
        return;
      }
      if (dkind == DerivedKind::ReducedSetHR && n_parm >= 12) {
        derived_out.resize(exp_sz);
        recompute_rshr_derived<Scalar>(params, n_modes, nu, nv,
                                       rshr_corrected_d_p, derived_out.data());
        return;
      }
    }
    if (!derived_data.empty()) {
      if (derived_data.size() < exp_sz) {
        throw std::invalid_argument(
            "NodeEvalContext::recompute_derived: derived_data smaller than "
            "expected size (" +
            std::to_string(derived_data.size()) + " < " +
            std::to_string(exp_sz) + ")");
      }
      derived_out.resize(derived_data.size());
      for (size_t i = 0; i < derived_data.size(); ++i) {
        derived_out[i] = tvb_cast_scalar<Scalar>(derived_data[i]);
      }
      return;
    }
    derived_out.clear();
  }

  /// @brief Apply `EpileptorCodim3` / `EpileptorCodim3SlowMod` great-arc derived slots
  ///        in place onto @p params_inout (length `>= n_parm`).
  /// @tparam Scalar Floating-point or `tvb::ad::Dual` type.
  /// @param params_inout Parameter slice updated in place (`7..12` or `9..20`).
  /// @param arc_override Optional override array of 6 or 12 arc endpoint scalars (or `nullptr`).
  template <typename Scalar>
  void apply_codim3_arcs(Scalar *params_inout,
                         const Scalar *arc_override = nullptr) const {
    if (params_inout == nullptr) return;
    const Codim3ArcKind ckind = effective_codim3_arc_kind();
    if (ckind == Codim3ArcKind::Codim3_6 && has_codim3_arc && n_parm >= 13) {
      if (arc_override != nullptr) {
        recompute_epileptor_codim3_arc<Scalar>(
            arc_override[0], arc_override[1], arc_override[2], arc_override[3],
            arc_override[4], arc_override[5], params_inout + 7);
      } else {
        recompute_epileptor_codim3_arc<Scalar>(
            tvb_cast_scalar<Scalar>(codim3_arc[0]),
            tvb_cast_scalar<Scalar>(codim3_arc[1]),
            tvb_cast_scalar<Scalar>(codim3_arc[2]),
            tvb_cast_scalar<Scalar>(codim3_arc[3]),
            tvb_cast_scalar<Scalar>(codim3_arc[4]),
            tvb_cast_scalar<Scalar>(codim3_arc[5]), params_inout + 7);
      }
    } else if (ckind == Codim3ArcKind::Codim3SlowMod_12 &&
               has_codim3_slowmod_arcs && n_parm >= 21) {
      if (arc_override != nullptr) {
        recompute_epileptor_codim3_arc<Scalar>(
            arc_override[0], arc_override[1], arc_override[2], arc_override[3],
            arc_override[4], arc_override[5], params_inout + 9);
        recompute_epileptor_codim3_arc<Scalar>(
            arc_override[6], arc_override[7], arc_override[8], arc_override[9],
            arc_override[10], arc_override[11], params_inout + 15);
      } else {
        recompute_epileptor_codim3_arc<Scalar>(
            tvb_cast_scalar<Scalar>(codim3_slowmod_arcs[0]),
            tvb_cast_scalar<Scalar>(codim3_slowmod_arcs[1]),
            tvb_cast_scalar<Scalar>(codim3_slowmod_arcs[2]),
            tvb_cast_scalar<Scalar>(codim3_slowmod_arcs[3]),
            tvb_cast_scalar<Scalar>(codim3_slowmod_arcs[4]),
            tvb_cast_scalar<Scalar>(codim3_slowmod_arcs[5]), params_inout + 9);
        recompute_epileptor_codim3_arc<Scalar>(
            tvb_cast_scalar<Scalar>(codim3_slowmod_arcs[6]),
            tvb_cast_scalar<Scalar>(codim3_slowmod_arcs[7]),
            tvb_cast_scalar<Scalar>(codim3_slowmod_arcs[8]),
            tvb_cast_scalar<Scalar>(codim3_slowmod_arcs[9]),
            tvb_cast_scalar<Scalar>(codim3_slowmod_arcs[10]),
            tvb_cast_scalar<Scalar>(codim3_slowmod_arcs[11]),
            params_inout + 15);
      }
    }
  }
};

/// @brief Evaluate single-node RHS `f_out = f(u, p)` under @p ctx and active parameter values.
/// @param ctx Single-node evaluation context (`n_svar > 0`, `n_modes > 0`).
/// @param u Input state vector of length `ctx.ndim()` in `(n_svar, n_modes)` row-major order.
/// @param params Optional parameter override vector (or `nullptr` to use `ctx.base_params`).
/// @param f_out Output derivative vector of length `ctx.ndim()`.
/// @throws std::invalid_argument On invalid dimensions, null pointers, or missing parameters.
inline void eval_single_node_f(const NodeEvalContext &ctx, const double *u,
                               const double *params, double *f_out) {
  if (ctx.n_svar <= 0 || ctx.n_modes <= 0) {
    throw std::invalid_argument(
        "eval_single_node_f: n_svar and n_modes must be > 0");
  }
  if (u == nullptr || f_out == nullptr) {
    throw std::invalid_argument(
        "eval_single_node_f: u and f_out must be non-null");
  }

  const size_t nm = static_cast<size_t>(ctx.n_modes);
  const size_t np = static_cast<size_t>(std::max(0, ctx.n_parm));
  const size_t n_c_buf = static_cast<size_t>(std::max(1, ctx.n_cvar)) * nm;
  const size_t n_lc_buf = static_cast<size_t>(std::max(0, ctx.n_lc_channels)) * nm;

  const double *p_src =
      (params != nullptr) ? params
                          : (ctx.base_params.empty() ? nullptr
                                                     : ctx.base_params.data());
  if (np > 0u && p_src == nullptr) {
    throw std::invalid_argument(
        "eval_single_node_f: params is null and ctx.base_params is empty");
  }
  if (params == nullptr && ctx.base_params.size() < np) {
    throw std::invalid_argument(
        "eval_single_node_f: ctx.base_params smaller than n_parm");
  }

  std::vector<double> p_work;
  const double *p_eval = p_src;
  const Codim3ArcKind ckind_f = ctx.effective_codim3_arc_kind();
  const bool need_arc =
      (ckind_f == Codim3ArcKind::Codim3_6 && ctx.has_codim3_arc && ctx.n_parm >= 13) ||
      (ckind_f == Codim3ArcKind::Codim3SlowMod_12 && ctx.has_codim3_slowmod_arcs && ctx.n_parm >= 21);
  if (need_arc) {
    const size_t arc_need =
        (ckind_f == Codim3ArcKind::Codim3SlowMod_12) ? 12u : 6u;
    if (ctx.codim3_arc_in_params && params == nullptr &&
        ctx.base_params.size() < np + arc_need) {
      throw std::invalid_argument(
          "eval_single_node_f: ctx.base_params missing trailing codim3 arc coordinates");
    }
    p_work.assign(p_src, p_src + np);
    const double *arc_ptr = ctx.codim3_arc_in_params ? (p_src + np) : nullptr;
    ctx.apply_codim3_arcs<double>(p_work.data(), arc_ptr);
    p_eval = p_work.data();
  }

  std::vector<double> c_buf(n_c_buf, 0.0);
  const size_t c_copy = std::min(ctx.coupling.size(), n_c_buf);
  for (size_t i = 0; i < c_copy; ++i) c_buf[i] = ctx.coupling[i];

  std::vector<double> lc_buf;
  const double *lc_ptr = nullptr;
  if (n_lc_buf > 0u && !ctx.local_coupling.empty()) {
    lc_buf.assign(n_lc_buf, 0.0);
    const size_t lc_copy = std::min(ctx.local_coupling.size(), n_lc_buf);
    for (size_t i = 0; i < lc_copy; ++i) lc_buf[i] = ctx.local_coupling[i];
    lc_ptr = lc_buf.data();
  }

  std::vector<double> drv_buf;
  ctx.recompute_derived<double>(p_eval, drv_buf);
  const double *drv_ptr = drv_buf.empty() ? nullptr : drv_buf.data();

  if (ctx.model_id == ::tvb::MOD_NEURAL_ODE) {
    if (!ctx.has_neural_ode) {
      throw std::invalid_argument(
          "eval_single_node_f: MOD_NEURAL_ODE requires ctx.has_neural_ode");
    }
    const double *c_ptr = (ctx.n_cvar > 0) ? c_buf.data() : nullptr;
    ::tvb::neural_ode_dfun_ad<double>(&ctx.neural_ode.desc,
                                      ctx.neural_ode.weights.data(), 1,
                                      ctx.n_modes, u, c_ptr, p_eval, lc_ptr,
                                      f_out);
    return;
  }

  eval_model_ad<double>(ctx.model_id, 1, ctx.n_modes, ctx.n_parm, ctx.n_cvar, u,
                        c_buf.data(), p_eval, drv_ptr, lc_ptr, f_out,
                        ctx.expr_program.get(), ctx.n_lc_channels);
}

/// @brief Evaluate single-node RHS and exact state/parameter Jacobians `(df/du, df/dp)` under @p ctx.
/// @details Automatically propagates `DerivedRecompute` dual tangents for `ReducedSet*`
///          models and (when `ctx.codim3_arc_in_params` is enabled) `EpileptorCodim3*` arc
///          parameters. Discrete parameter slots yield identically zero derivatives.
/// @param ctx Single-node evaluation context.
/// @param u Input state vector of length `ctx.ndim()`.
/// @param params Optional parameter override vector (or `nullptr` to use `ctx.base_params`).
/// @param active_param_indices Array of @p n_active_params parameter indices for `dfdp_out`.
/// @param n_active_params Number of columns in `dfdp_out`.
/// @param f_out Optional output RHS vector of length `ctx.ndim()` (`nullptr` to skip).
/// @param dfdu_out Optional row-major `[ndim, ndim]` state Jacobian (`nullptr` to skip).
/// @param dfdp_out Optional row-major `[ndim, n_active_params]` parameter Jacobian (`nullptr` to skip).
/// @throws std::invalid_argument On invalid context dimensions or null required buffers.
/// @throws std::out_of_range If any index in @p active_param_indices is out of bounds.
inline void eval_single_node_jac(const NodeEvalContext &ctx, const double *u,
                                 const double *params,
                                 const int *active_param_indices,
                                 int n_active_params, double *f_out,
                                 double *dfdu_out, double *dfdp_out) {
  if (ctx.n_svar <= 0 || ctx.n_modes <= 0) {
    throw std::invalid_argument(
        "eval_single_node_jac: n_svar and n_modes must be > 0");
  }
  if (u == nullptr) {
    throw std::invalid_argument("eval_single_node_jac: u must be non-null");
  }
  if (n_active_params < 0) {
    throw std::invalid_argument(
        "eval_single_node_jac: n_active_params must be >= 0");
  }
  if (n_active_params > 0 && dfdp_out != nullptr &&
      active_param_indices == nullptr) {
    throw std::invalid_argument(
        "eval_single_node_jac: active_param_indices is null with "
        "n_active_params > 0");
  }

  constexpr int K = 8;
  using D = Dual<double, K>;

  const size_t nm = static_cast<size_t>(ctx.n_modes);
  const size_t ndim = static_cast<size_t>(ctx.n_svar) * nm;
  const size_t np = static_cast<size_t>(std::max(0, ctx.n_parm));
  const size_t n_c_buf = static_cast<size_t>(std::max(1, ctx.n_cvar)) * nm;
  const size_t n_lc_buf = static_cast<size_t>(std::max(0, ctx.n_lc_channels)) * nm;

  const double *p_src =
      (params != nullptr) ? params
                          : (ctx.base_params.empty() ? nullptr
                                                     : ctx.base_params.data());
  if (np > 0u && p_src == nullptr) {
    throw std::invalid_argument(
        "eval_single_node_jac: params is null and ctx.base_params is empty");
  }
  if (params == nullptr && ctx.base_params.size() < np) {
    throw std::invalid_argument(
        "eval_single_node_jac: ctx.base_params smaller than n_parm");
  }

  const bool want_dfdu = (dfdu_out != nullptr);
  const bool want_dfdp = (dfdp_out != nullptr && n_active_params > 0);
  if (!want_dfdu && !want_dfdp) {
    if (f_out != nullptr) {
      eval_single_node_f(ctx, u, p_src, f_out);
    }
    return;
  }

  // Prepare primal parameters (applying codim3 arcs if configured).
  std::vector<double> p_primal(np, 0.0);
  for (size_t k = 0; k < np; ++k) p_primal[k] = p_src[k];

  const Codim3ArcKind ckind_j = ctx.effective_codim3_arc_kind();
  const bool use_codim3_arc =
      (ckind_j == Codim3ArcKind::Codim3_6 && ctx.has_codim3_arc && ctx.n_parm >= 13);
  const bool use_codim3_slowmod_arcs =
      (ckind_j == Codim3ArcKind::Codim3SlowMod_12 && ctx.has_codim3_slowmod_arcs && ctx.n_parm >= 21);
  if (use_codim3_arc || use_codim3_slowmod_arcs) {
    const size_t arc_need = use_codim3_slowmod_arcs ? 12u : 6u;
    if (ctx.codim3_arc_in_params && params == nullptr &&
        ctx.base_params.size() < np + arc_need) {
      throw std::invalid_argument(
          "eval_single_node_jac: ctx.base_params missing trailing codim3 arc coordinates");
    }
    const double *arc_ptr = ctx.codim3_arc_in_params ? (p_src + np) : nullptr;
    ctx.apply_codim3_arcs<double>(p_primal.data(), arc_ptr);
  }

  // Precompute primal derived buffer once (reused for dfdu and non-derived dfdp).
  std::vector<double> drv_primal;
  ctx.recompute_derived<double>(p_primal.empty() ? nullptr : p_primal.data(),
                                drv_primal);

  // Dual buffers (single node).
  std::vector<D> x_d(ndim);
  std::vector<D> dx_d(ndim);
  std::vector<D> c_d(n_c_buf, D(0.0));
  for (size_t i = 0; i < std::min(ctx.coupling.size(), n_c_buf); ++i) {
    c_d[i] = D(ctx.coupling[i]);
  }
  std::vector<D> lc_d;
  const D *lc_ptr = nullptr;
  if (n_lc_buf > 0u && !ctx.local_coupling.empty()) {
    lc_d.assign(n_lc_buf, D(0.0));
    for (size_t i = 0; i < std::min(ctx.local_coupling.size(), n_lc_buf); ++i) {
      lc_d[i] = D(ctx.local_coupling[i]);
    }
    lc_ptr = lc_d.data();
  }

  std::vector<D> p_d(np);
  std::vector<D> drv_d(drv_primal.size());

  auto reset_x = [&]() {
    for (size_t i = 0; i < ndim; ++i) x_d[i] = D(u[i]);
  };
  auto reset_p = [&]() {
    for (size_t k = 0; k < np; ++k) p_d[k] = D(p_primal[k]);
  };
  auto reset_drv = [&]() {
    drv_d.resize(drv_primal.size());
    for (size_t i = 0; i < drv_primal.size(); ++i) drv_d[i] = D(drv_primal[i]);
  };

  reset_p();
  reset_drv();

  const D *p_ptr = p_d.empty() ? nullptr : p_d.data();
  const D *drv_ptr = drv_d.empty() ? nullptr : drv_d.data();
  const bool is_neural_ode = (ctx.model_id == ::tvb::MOD_NEURAL_ODE);
  if (is_neural_ode && !ctx.has_neural_ode) {
    throw std::invalid_argument(
        "eval_single_node_jac: MOD_NEURAL_ODE requires ctx.has_neural_ode");
  }
  auto eval_ctx_ad = [&](const D *cur_drv_ptr) {
    if (is_neural_ode) {
      const D *c_ptr = (ctx.n_cvar > 0) ? c_d.data() : nullptr;
      ::tvb::neural_ode_dfun_ad<D, double>(&ctx.neural_ode.desc,
                                           ctx.neural_ode.weights.data(), 1,
                                           ctx.n_modes, x_d.data(), c_ptr,
                                           p_ptr, lc_ptr, dx_d.data());
    } else {
      eval_model_ad<D>(ctx.model_id, 1, ctx.n_modes, ctx.n_parm, ctx.n_cvar,
                       x_d.data(), c_d.data(), p_ptr, cur_drv_ptr, lc_ptr,
                       dx_d.data(), ctx.expr_program.get(), ctx.n_lc_channels);
    }
  };
  bool wrote_f = false;

  // 1) State Jacobian df/du (row-major: dfdu_out[i * ndim + j] = df_i / du_j)
  if (want_dfdu) {
    for (size_t base = 0; base < ndim; base += static_cast<size_t>(K)) {
      reset_x();
      const int chunk =
          static_cast<int>(std::min<size_t>(static_cast<size_t>(K), ndim - base));
      for (int q = 0; q < chunk; ++q) {
        x_d[base + static_cast<size_t>(q)].dot[q] = 1.0;
      }
      eval_ctx_ad(drv_ptr);
      if (!wrote_f && f_out != nullptr) {
        for (size_t i = 0; i < ndim; ++i) f_out[i] = dx_d[i].val;
        wrote_f = true;
      }
      for (size_t i = 0; i < ndim; ++i) {
        double *row = dfdu_out + i * ndim + base;
        for (int q = 0; q < chunk; ++q) {
          row[static_cast<size_t>(q)] = dx_d[i].dot[q];
        }
      }
    }
  }

  // 2) Parameter Jacobian df/dp (row-major:
  //    dfdp_out[i * n_active_params + k] = df_i / dp_{active_param_indices[k]})
  if (want_dfdp) {
    const ModelInfo *mi = ModelRegistry::instance().find_any_by_id(ctx.model_id);
    const size_t n_act = static_cast<size_t>(n_active_params);
    reset_x();

    const int n_virtual_arc =
        (use_codim3_arc && ctx.codim3_arc_in_params)
            ? 6
            : ((use_codim3_slowmod_arcs && ctx.codim3_arc_in_params) ? 12 : 0);

    bool drv_dirty = false;
    for (size_t base = 0; base < n_act; base += static_cast<size_t>(K)) {
      reset_p();
      if (drv_dirty) {
        reset_drv();
        drv_dirty = false;
      }
      const int chunk =
          static_cast<int>(std::min<size_t>(static_cast<size_t>(K), n_act - base));

      std::array<D, 12> arc_d{};
      if (n_virtual_arc > 0) {
        for (int a = 0; a < n_virtual_arc; ++a) {
          arc_d[static_cast<size_t>(a)] = D(p_src[np + static_cast<size_t>(a)]);
        }
      }

      bool any_active = false;
      bool any_derived_param = false;
      bool any_arc_param = false;

      for (int q = 0; q < chunk; ++q) {
        const int pidx = active_param_indices[base + static_cast<size_t>(q)];
        if (pidx >= 0 && pidx < ctx.n_parm) {
          if (mi != nullptr && mi->is_discrete_param_idx(pidx)) {
            continue;
          }
          p_d[static_cast<size_t>(pidx)].dot[q] = 1.0;
          any_active = true;
          if (ctx.auto_recompute_derived &&
              is_derived_recompute_param_index(ctx.model_id, pidx)) {
            any_derived_param = true;
          }
        } else if (n_virtual_arc > 0 && pidx >= ctx.n_parm &&
                   pidx < ctx.n_parm + n_virtual_arc) {
          arc_d[static_cast<size_t>(pidx - ctx.n_parm)].dot[q] = 1.0;
          any_active = true;
          any_arc_param = true;
        } else {
          throw std::out_of_range(
              "eval_single_node_jac: active_param_indices[" +
              std::to_string(base + static_cast<size_t>(q)) + "] = " +
              std::to_string(pidx) + " out of range [0, " +
              std::to_string(ctx.n_parm + n_virtual_arc) + ")");
        }
      }

      if (!any_active) {
        for (size_t i = 0; i < ndim; ++i) {
          double *row = dfdp_out + i * n_act + base;
          for (int q = 0; q < chunk; ++q) {
            row[static_cast<size_t>(q)] = 0.0;
          }
        }
        continue;
      }

      if (any_arc_param) {
        ctx.apply_codim3_arcs<D>(p_d.data(), arc_d.data());
      }

      const D *p_drv_ptr = drv_d.empty() ? nullptr : drv_d.data();
      if (any_derived_param) {
        ctx.recompute_derived<D>(p_d.data(), drv_d);
        p_drv_ptr = drv_d.empty() ? nullptr : drv_d.data();
        drv_dirty = true;
      }

      eval_ctx_ad(p_drv_ptr);
      if (!wrote_f && f_out != nullptr) {
        for (size_t i = 0; i < ndim; ++i) f_out[i] = dx_d[i].val;
        wrote_f = true;
      }
      for (size_t i = 0; i < ndim; ++i) {
        double *row = dfdp_out + i * n_act + base;
        for (int q = 0; q < chunk; ++q) {
          row[static_cast<size_t>(q)] = dx_d[i].dot[q];
        }
      }
    }
  }

  if (f_out != nullptr && !wrote_f) {
    eval_single_node_f(ctx, u, p_src, f_out);
  }
}

/// @}

}  // namespace tvb::ir::ad
