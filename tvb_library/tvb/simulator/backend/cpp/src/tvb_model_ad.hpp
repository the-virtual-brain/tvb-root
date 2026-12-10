#pragma once
// -*- coding: utf-8 -*-
//
// Layer 1/3 Forward-Mode Dual Differentiation, Exact Node Jacobians,
// VJP/JVP Kernels, DerivedRecompute Chain Rules, and Surface Local-Coupling
// Derivatives across all 30 TVB Neural Mass Models.
//
// Pure C++17 (zero Python/nanobind dependencies).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../tvb_dfuns.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_dual.hpp"
#include "tvb_model_registry.hpp"

namespace tvb::ir::ad {

using ::tvb::ad::Dual;
using ::tvb::ad::tvb_ad_atan;
using ::tvb::ad::tvb_ad_exp;
using ::tvb::ad::tvb_ad_fabs;
using ::tvb::ad::tvb_ad_log;
using ::tvb::ad::tvb_ad_sqrt;
using ::tvb::ad::tvb_cast_scalar;
using ::tvb::ad::tvb_primal;

// Discrete/structural float-encoded parameter slots with identically 0 derivative.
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

inline bool is_discrete_param(int model_id, const std::string &param_name) {
  const ModelInfo *mi = ModelRegistry::instance().find_by_id(model_id);
  if (mi != nullptr) {
    return is_discrete_param_by_name(mi->name, param_name);
  }
  return false;
}

inline bool is_mode_coupled_model(int model_id) {
  return model_id == 120 || model_id == 121;
}

inline size_t expected_derived_size(int model_id, int n_modes) {
  if (n_modes <= 0) {
    throw std::invalid_argument("expected_derived_size: n_modes must be > 0");
  }
  const size_t nm = static_cast<size_t>(n_modes);
  if (model_id == 120) return 3u * nm * nm + 6u * nm;   // ReducedSetFitzHughNagumo
  if (model_id == 121) return 3u * nm * nm + 12u * nm;  // ReducedSetHindmarshRose
  return 0u;
}

// ---------------------------------------------------------------------------
// Single-node / multi-node templated dispatch across all 30 TVB models
// ---------------------------------------------------------------------------

template <typename Scalar>
inline void eval_model_ad(int model_id, int n_node, int n_modes, int n_parm,
                          int n_cvar, const Scalar *x, const Scalar *c,
                          const Scalar *p, const Scalar *derived,
                          const Scalar *lc, Scalar *dx) {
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
template <typename Scalar>
inline void recompute_rsfhn_derived(const Scalar *params, int n_modes, int nu,
                                    int nv, Scalar *derived_out) {
  using Inner = ::tvb::ad::PromoteDoubleT<Scalar>;
  const Inner a = tvb_cast_scalar<Inner>(params[1]);
  const Inner sigma = tvb_cast_scalar<Inner>(params[6]);
  const Inner mu = tvb_cast_scalar<Inner>(params[7]);

  const size_t nm = static_cast<size_t>(n_modes);
  const size_t nv_sz = static_cast<size_t>(nv);
  const size_t nu_sz = static_cast<size_t>(nu);
  if (n_modes <= 0 || nv <= 0 || nu <= 0 || (nv % n_modes) != 0 ||
      (nu % n_modes) != 0) {
    throw std::invalid_argument(
        "recompute_rsfhn_derived: invalid n_modes/nu/nv");
  }

  std::vector<double> qv(nv_sz), qu(nu_sz);
  const double stepv = 1.0 / static_cast<double>(nv + 1);
  const double stepu = 1.0 / static_cast<double>(nu + 1);
  for (size_t i = 0; i < nv_sz; ++i) {
    qv[i] = norm_ppf_f64(stepv * static_cast<double>(i + 1));
  }
  for (size_t i = 0; i < nu_sz; ++i) {
    qu[i] = norm_ppf_f64(stepu * static_cast<double>(i + 1));
  }

  std::vector<Inner> Zv(nv_sz), Zu(nu_sz), g1(nv_sz), g2(nu_sz);
  constexpr double kInvSqrt2Pi = 0.39894228040143267794;
  for (size_t i = 0; i < nv_sz; ++i) {
    Zv[i] = mu + sigma * Inner(qv[i]);
    g1[i] = Inner(kInvSqrt2Pi * std::exp(-0.5 * qv[i] * qv[i])) / sigma;
  }
  for (size_t i = 0; i < nu_sz; ++i) {
    Zu[i] = mu + sigma * Inner(qu[i]);
    g2[i] = Inner(kInvSqrt2Pi * std::exp(-0.5 * qu[i] * qu[i])) / sigma;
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
template <typename Scalar>
inline void recompute_rshr_derived(const Scalar *params, int n_modes, int nu,
                                   int nv, bool corrected_d_p,
                                   Scalar *derived_out) {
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
  if (n_modes <= 0 || nv <= 0 || nu <= 0 || (nv % n_modes) != 0 ||
      (nu % n_modes) != 0) {
    throw std::invalid_argument(
        "recompute_rshr_derived: invalid n_modes/nu/nv");
  }

  std::vector<double> qv(nv_sz), qu(nu_sz);
  const double stepv = 1.0 / static_cast<double>(nv + 1);
  const double stepu = 1.0 / static_cast<double>(nu + 1);
  for (size_t i = 0; i < nv_sz; ++i) qv[i] = norm_ppf_f64(stepv * (i + 1));
  for (size_t i = 0; i < nu_sz; ++i) qu[i] = norm_ppf_f64(stepu * (i + 1));

  std::vector<Inner> Iv(nv_sz), Iu(nu_sz), g1(nv_sz), g2(nu_sz);
  constexpr double kInvSqrt2Pi = 0.39894228040143267794;
  for (size_t i = 0; i < nv_sz; ++i) {
    Iv[i] = mu + sigma * Inner(qv[i]);
    g1[i] = Inner(kInvSqrt2Pi * std::exp(-0.5 * qv[i] * qv[i])) / sigma;
  }
  for (size_t i = 0; i < nu_sz; ++i) {
    Iu[i] = mu + sigma * Inner(qu[i]);
    g2[i] = Inner(kInvSqrt2Pi * std::exp(-0.5 * qu[i] * qu[i])) / sigma;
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
// Dense Node-Local Jacobian Computation (Chunked Dual<Scalar, 8>)
// ---------------------------------------------------------------------------

template <typename Scalar>
struct ModelJacobianResult {
  std::vector<Scalar> dx;    // (n_svar, n_node, n_modes)
  std::vector<Scalar> J_x;   // standard: (n_node, n_modes, n_svar, n_svar)
                             // mode-coupled: (n_node, n_svar*n_modes, n_svar*n_modes)
  std::vector<Scalar> J_c;   // standard: (n_node, n_modes, n_svar, n_cvar)
                             // mode-coupled: (n_node, n_svar*n_modes, n_cvar*n_modes)
  std::vector<Scalar> J_p;   // (n_node, n_modes, n_svar, n_parm)
  std::vector<Scalar> J_lc;  // (n_node, n_modes, n_svar, n_lc)
};

template <typename Scalar>
inline ModelJacobianResult<Scalar> compute_model_jacobians(
    int model_id, int n_node, int n_modes, int n_svar, int n_cvar, int n_parm,
    int n_lc, const Scalar *x, const Scalar *c, const Scalar *p,
    const Scalar *derived, size_t derived_size, const Scalar *lc, bool want_x,
    bool want_c, bool want_p, bool want_lc,
    const std::vector<std::string> *parm_names = nullptr,
    bool include_derived_jac = true, int rs_nu = 1500, int rs_nv = 1500,
    bool rs_corrected_d_p = true) {
  constexpr int K = 8;
  using D = Dual<Scalar, K>;

  const ModelInfo *mi = ModelRegistry::instance().find_by_id(model_id);
  const std::vector<std::string> *pnames =
      (parm_names != nullptr) ? parm_names
                              : (mi != nullptr ? &mi->parm_names : nullptr);
  const bool coupled = is_mode_coupled_model(model_id);
  const size_t exp_drv = expected_derived_size(model_id, n_modes);
  if (derived != nullptr && exp_drv > 0u && derived_size < exp_drv) {
    throw std::invalid_argument(
        "compute_model_jacobians: derived array smaller than required size (" +
        std::to_string(derived_size) + " < " + std::to_string(exp_drv) + ")");
  }

  ModelJacobianResult<Scalar> out;
  const size_t nm = static_cast<size_t>(n_modes);
  const size_t nn = static_cast<size_t>(n_node);
  const size_t sv = static_cast<size_t>(n_svar);
  const size_t cv = static_cast<size_t>(n_cvar);
  const size_t np = static_cast<size_t>(n_parm);
  const size_t nlc = static_cast<size_t>(n_lc);

  out.dx.resize(sv * nn * nm, Scalar(0));
  if (want_x) {
    out.J_x.assign(coupled ? (nn * sv * nm * sv * nm)
                           : (nn * nm * sv * sv),
                   Scalar(0));
  }
  if (want_c) {
    out.J_c.assign(coupled ? (nn * sv * nm * cv * nm)
                           : (nn * nm * sv * cv),
                   Scalar(0));
  }
  if (want_p) {
    out.J_p.assign(nn * nm * sv * np, Scalar(0));
  }
  if (want_lc && n_lc > 0) {
    out.J_lc.assign(nn * nm * sv * nlc, Scalar(0));
  }

  // Temporary single-node Dual buffers (stack-small: typically <= 64 elements).
  const size_t drv_buf_sz =
      (exp_drv > 0u) ? std::max(derived_size, exp_drv) : derived_size;
  std::vector<D> x_d(sv * nm);
  std::vector<D> dx_d(sv * nm);
  std::vector<D> c_d(cv * nm);
  std::vector<D> p_d(np);
  std::vector<D> drv_d(drv_buf_sz);
  std::vector<D> lc_d(nlc * nm);

  const bool use_lc_ptr = (nlc > 0u && (lc != nullptr || want_lc));
  const D *drv_ptr =
      (derived != nullptr && !drv_d.empty()) ? drv_d.data() : nullptr;
  const D *c_ptr = c_d.empty() ? nullptr : c_d.data();
  const D *p_ptr = p_d.empty() ? nullptr : p_d.data();
  const D *lc_ptr = use_lc_ptr ? lc_d.data() : nullptr;

  for (int j = 0; j < n_node; ++j) {
    bool wrote_dx = false;
    auto reset_node_duals = [&]() {
      for (size_t s = 0; s < sv; ++s) {
        for (int m = 0; m < n_modes; ++m) {
          const size_t src_off =
              (s * nn + static_cast<size_t>(j)) * nm + static_cast<size_t>(m);
          x_d[s * nm + static_cast<size_t>(m)] = D(x[src_off]);
        }
      }
      for (size_t q = 0; q < cv; ++q) {
        for (int m = 0; m < n_modes; ++m) {
          const size_t src_off =
              (q * nn + static_cast<size_t>(j)) * nm + static_cast<size_t>(m);
          c_d[q * nm + static_cast<size_t>(m)] =
              (c != nullptr) ? D(c[src_off]) : D(Scalar(0));
        }
      }
      for (size_t k = 0; k < np; ++k) {
        p_d[k] = (p != nullptr) ? D(p[static_cast<size_t>(j) * np + k])
                                : D(Scalar(0));
      }
      for (size_t d = 0; d < derived_size; ++d) {
        drv_d[d] = (derived != nullptr) ? D(derived[d]) : D(Scalar(0));
      }
      if (nlc > 0u) {
        for (size_t l = 0; l < nlc; ++l) {
          for (int m = 0; m < n_modes; ++m) {
            const size_t src_off =
                (l * nn + static_cast<size_t>(j)) * nm + static_cast<size_t>(m);
            lc_d[l * nm + static_cast<size_t>(m)] =
                (lc != nullptr) ? D(lc[src_off]) : D(Scalar(0));
          }
        }
      }
    };

    auto store_primal_dx = [&]() {
      for (size_t s = 0; s < sv; ++s) {
        for (int m = 0; m < n_modes; ++m) {
          const size_t dst_off =
              (s * nn + static_cast<size_t>(j)) * nm + static_cast<size_t>(m);
          out.dx[dst_off] = dx_d[s * nm + static_cast<size_t>(m)].val;
        }
      }
    };

    if (coupled) {
      // For ReducedSet*, modes couple inside node j, so we differentiate w.r.t.
      // (sv, m_in) simultaneously across all n_modes columns.
      if (want_x) {
        const size_t n_in = sv * nm;
        for (size_t base = 0; base < n_in; base += K) {
          reset_node_duals();
          const int chunk = static_cast<int>(std::min<size_t>(K, n_in - base));
          for (int q = 0; q < chunk; ++q) {
            x_d[base + static_cast<size_t>(q)].dot[q] = Scalar(1);
          }
          eval_model_ad<D>(model_id, 1, n_modes, n_parm, n_cvar, x_d.data(),
                           c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data());
          if (base == 0u) store_primal_dx();
          for (size_t r = 0; r < n_in; ++r) {
            for (int q = 0; q < chunk; ++q) {
              out.J_x[(static_cast<size_t>(j) * n_in + r) * n_in +
                      (base + static_cast<size_t>(q))] = dx_d[r].dot[q];
            }
          }
        }
        wrote_dx = true;
      }
      if (want_c) {
        const size_t n_out = sv * nm;
        const size_t n_in = cv * nm;
        for (size_t base = 0; base < n_in; base += K) {
          reset_node_duals();
          const int chunk = static_cast<int>(std::min<size_t>(K, n_in - base));
          for (int q = 0; q < chunk; ++q) {
            c_d[base + static_cast<size_t>(q)].dot[q] = Scalar(1);
          }
          eval_model_ad<D>(model_id, 1, n_modes, n_parm, n_cvar, x_d.data(),
                           c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data());
          if (!wrote_dx && base == 0u) {
            store_primal_dx();
            wrote_dx = true;
          }
          for (size_t r = 0; r < n_out; ++r) {
            for (int q = 0; q < chunk; ++q) {
              out.J_c[(static_cast<size_t>(j) * n_out + r) * n_in +
                      (base + static_cast<size_t>(q))] = dx_d[r].dot[q];
            }
          }
        }
      }
    } else {
      // Standard 28 models: modes are independent -> seed all modes of node j
      // identically in the same Dual chunk!
      if (want_x) {
        for (size_t base = 0; base < sv; base += K) {
          reset_node_duals();
          const int chunk = static_cast<int>(std::min<size_t>(K, sv - base));
          for (int q = 0; q < chunk; ++q) {
            for (int m = 0; m < n_modes; ++m) {
              x_d[(base + static_cast<size_t>(q)) * nm +
                  static_cast<size_t>(m)]
                  .dot[q] = Scalar(1);
            }
          }
          eval_model_ad<D>(model_id, 1, n_modes, n_parm, n_cvar, x_d.data(),
                           c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data());
          if (base == 0u) store_primal_dx();
          for (int m = 0; m < n_modes; ++m) {
            for (size_t s_out = 0; s_out < sv; ++s_out) {
              for (int q = 0; q < chunk; ++q) {
                const size_t dst =
                    (((static_cast<size_t>(j) * nm + static_cast<size_t>(m)) *
                          sv +
                      s_out) *
                     sv) +
                    base + static_cast<size_t>(q);
                out.J_x[dst] = dx_d[s_out * nm + static_cast<size_t>(m)].dot[q];
              }
            }
          }
        }
        wrote_dx = true;
      }
      if (want_c) {
        for (size_t base = 0; base < cv; base += K) {
          reset_node_duals();
          const int chunk = static_cast<int>(std::min<size_t>(K, cv - base));
          for (int q = 0; q < chunk; ++q) {
            for (int m = 0; m < n_modes; ++m) {
              c_d[(base + static_cast<size_t>(q)) * nm +
                  static_cast<size_t>(m)]
                  .dot[q] = Scalar(1);
            }
          }
          eval_model_ad<D>(model_id, 1, n_modes, n_parm, n_cvar, x_d.data(),
                           c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data());
          if (!wrote_dx && base == 0u) {
            store_primal_dx();
            wrote_dx = true;
          }
          for (int m = 0; m < n_modes; ++m) {
            for (size_t s_out = 0; s_out < sv; ++s_out) {
              for (int q = 0; q < chunk; ++q) {
                const size_t dst =
                    (((static_cast<size_t>(j) * nm + static_cast<size_t>(m)) *
                          sv +
                      s_out) *
                     cv) +
                    base + static_cast<size_t>(q);
                out.J_c[dst] = dx_d[s_out * nm + static_cast<size_t>(m)].dot[q];
              }
            }
          }
        }
      }
    }

    if (want_p && np > 0u) {
      const bool prop_rs_drv =
          include_derived_jac && coupled && p != nullptr &&
          rs_nu > 0 && rs_nv > 0 && (rs_nu % n_modes) == 0 &&
          (rs_nv % n_modes) == 0 && drv_buf_sz >= exp_drv && exp_drv > 0u;
      for (size_t base = 0; base < np; base += K) {
        reset_node_duals();
        const int chunk = static_cast<int>(std::min<size_t>(K, np - base));
        bool any_active = false;
        for (int q = 0; q < chunk; ++q) {
          const size_t pidx = base + static_cast<size_t>(q);
          if (pnames != nullptr && pidx < pnames->size() &&
              is_discrete_param(model_id, (*pnames)[pidx])) {
            continue;
          }
          p_d[pidx].dot[q] = Scalar(1);
          any_active = true;
        }
        if (!any_active && wrote_dx) continue;
        const D *p_drv_ptr = drv_ptr;
        if (prop_rs_drv && any_active) {
          if (model_id == 120 && np >= 8u) {
            recompute_rsfhn_derived<D>(p_d.data(), n_modes, rs_nu, rs_nv,
                                       drv_d.data());
          } else if (model_id == 121 && np >= 12u) {
            recompute_rshr_derived<D>(p_d.data(), n_modes, rs_nu, rs_nv,
                                      rs_corrected_d_p, drv_d.data());
          }
          if (derived != nullptr) {
            for (size_t d = 0; d < derived_size; ++d) {
              drv_d[d].val = derived[d];
            }
          }
          p_drv_ptr = drv_d.data();
        }
        eval_model_ad<D>(model_id, 1, n_modes, n_parm, n_cvar, x_d.data(),
                         c_ptr, p_ptr, p_drv_ptr, lc_ptr, dx_d.data());
        if (!wrote_dx && base == 0u) {
          store_primal_dx();
          wrote_dx = true;
        }
        for (int m = 0; m < n_modes; ++m) {
          for (size_t s_out = 0; s_out < sv; ++s_out) {
            for (int q = 0; q < chunk; ++q) {
              const size_t dst =
                  (((static_cast<size_t>(j) * nm + static_cast<size_t>(m)) *
                        sv +
                    s_out) *
                   np) +
                  base + static_cast<size_t>(q);
              out.J_p[dst] = dx_d[s_out * nm + static_cast<size_t>(m)].dot[q];
            }
          }
        }
      }
    }

    if (want_lc && nlc > 0u) {
      for (size_t base = 0; base < nlc; base += K) {
        reset_node_duals();
        const int chunk = static_cast<int>(std::min<size_t>(K, nlc - base));
        for (int q = 0; q < chunk; ++q) {
          for (int m = 0; m < n_modes; ++m) {
            lc_d[(base + static_cast<size_t>(q)) * nm + static_cast<size_t>(m)]
                .dot[q] = Scalar(1);
          }
        }
        eval_model_ad<D>(model_id, 1, n_modes, n_parm, n_cvar, x_d.data(),
                         c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data());
        if (!wrote_dx && base == 0u) {
          store_primal_dx();
          wrote_dx = true;
        }
        for (int m = 0; m < n_modes; ++m) {
          for (size_t s_out = 0; s_out < sv; ++s_out) {
            for (int q = 0; q < chunk; ++q) {
              const size_t dst =
                  (((static_cast<size_t>(j) * nm + static_cast<size_t>(m)) *
                        sv +
                    s_out) *
                   nlc) +
                  base + static_cast<size_t>(q);
              out.J_lc[dst] = dx_d[s_out * nm + static_cast<size_t>(m)].dot[q];
            }
          }
        }
      }
    }

    if (!wrote_dx) {
      reset_node_duals();
      eval_model_ad<D>(model_id, 1, n_modes, n_parm, n_cvar, x_d.data(), c_ptr,
                       p_ptr, drv_ptr, lc_ptr, dx_d.data());
      store_primal_dx();
      wrote_dx = true;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Single-Direction Forward JVP (`eval_model_jvp`) & Exact Model VJP (`eval_model_vjp`)
// ---------------------------------------------------------------------------

template <typename Scalar>
inline void eval_model_jvp(int model_id, int n_node, int n_modes, int n_svar,
                           int n_cvar, int n_parm, int n_lc, const Scalar *x,
                           const Scalar *c, const Scalar *p,
                           const Scalar *derived, size_t derived_size,
                           const Scalar *lc, const Scalar *tx, const Scalar *tc,
                           const Scalar *tp, const Scalar *t_derived,
                           const Scalar *tlc, Scalar *dx_out, Scalar *tdx_out,
                           const std::vector<std::string> *parm_names = nullptr,
                           bool include_derived_jac = true, int rs_nu = 1500,
                           int rs_nv = 1500, bool rs_corrected_d_p = true) {
  using D = Dual<Scalar, 1>;
  const ModelInfo *mi = ModelRegistry::instance().find_by_id(model_id);
  const std::vector<std::string> *pnames =
      (parm_names != nullptr) ? parm_names
                              : (mi != nullptr ? &mi->parm_names : nullptr);
  const size_t exp_drv = expected_derived_size(model_id, n_modes);
  if (derived != nullptr && exp_drv > 0u && derived_size < exp_drv) {
    throw std::invalid_argument(
        "eval_model_jvp: derived array smaller than required size (" +
        std::to_string(derived_size) + " < " + std::to_string(exp_drv) + ")");
  }

  const size_t nn = static_cast<size_t>(n_node);
  const size_t nm = static_cast<size_t>(n_modes);
  const size_t sv = static_cast<size_t>(n_svar);
  const size_t cv = static_cast<size_t>(n_cvar);
  const size_t np = static_cast<size_t>(n_parm);
  const size_t nlc = static_cast<size_t>(n_lc);

  const bool auto_rs_drv =
      include_derived_jac && is_mode_coupled_model(model_id) && p != nullptr &&
      tp != nullptr && t_derived == nullptr && rs_nu > 0 && rs_nv > 0 &&
      (rs_nu % n_modes) == 0 && (rs_nv % n_modes) == 0 && exp_drv > 0u;
  const size_t drv_buf_sz =
      auto_rs_drv ? std::max(derived_size, exp_drv) : derived_size;

  std::vector<D> x_d(sv * nn * nm), dx_d(sv * nn * nm);
  std::vector<D> c_d(cv * nn * nm), p_d(nn * np), drv_d(drv_buf_sz),
      lc_d(nlc * nn * nm);

  for (size_t i = 0; i < sv * nn * nm; ++i) {
    x_d[i].val = x[i];
    x_d[i].dot[0] = (tx != nullptr) ? tx[i] : Scalar(0);
  }
  for (size_t i = 0; i < cv * nn * nm; ++i) {
    c_d[i].val = (c != nullptr) ? c[i] : Scalar(0);
    c_d[i].dot[0] = (tc != nullptr) ? tc[i] : Scalar(0);
  }
  for (size_t j = 0; j < nn; ++j) {
    for (size_t k = 0; k < np; ++k) {
      const size_t i = j * np + k;
      p_d[i].val = (p != nullptr) ? p[i] : Scalar(0);
      const bool disc =
          (pnames != nullptr && k < pnames->size() &&
           is_discrete_param(model_id, (*pnames)[k]));
      p_d[i].dot[0] = (!disc && tp != nullptr) ? tp[i] : Scalar(0);
    }
  }
  if (auto_rs_drv && !p_d.empty()) {
    if (model_id == 120 && np >= 8u) {
      recompute_rsfhn_derived<D>(p_d.data(), n_modes, rs_nu, rs_nv,
                                 drv_d.data());
    } else if (model_id == 121 && np >= 12u) {
      recompute_rshr_derived<D>(p_d.data(), n_modes, rs_nu, rs_nv,
                                rs_corrected_d_p, drv_d.data());
    }
    if (derived != nullptr) {
      for (size_t i = 0; i < derived_size; ++i) {
        drv_d[i].val = derived[i];
      }
    }
  } else {
    for (size_t i = 0; i < derived_size; ++i) {
      drv_d[i].val = (derived != nullptr) ? derived[i] : Scalar(0);
      drv_d[i].dot[0] = (t_derived != nullptr) ? t_derived[i] : Scalar(0);
    }
  }
  const bool use_lc = (nlc > 0u && (lc != nullptr || tlc != nullptr));
  if (use_lc) {
    for (size_t i = 0; i < nlc * nn * nm; ++i) {
      lc_d[i].val = (lc != nullptr) ? lc[i] : Scalar(0);
      lc_d[i].dot[0] = (tlc != nullptr) ? tlc[i] : Scalar(0);
    }
  }

  eval_model_ad<D>(model_id, n_node, n_modes, n_parm, n_cvar, x_d.data(),
                   c_d.empty() ? nullptr : c_d.data(),
                   p_d.empty() ? nullptr : p_d.data(),
                   ((derived != nullptr || auto_rs_drv) && !drv_d.empty())
                       ? drv_d.data()
                       : nullptr,
                   use_lc ? lc_d.data() : nullptr, dx_d.data());

  for (size_t i = 0; i < sv * nn * nm; ++i) {
    if (dx_out != nullptr) dx_out[i] = dx_d[i].val;
    if (tdx_out != nullptr) tdx_out[i] = dx_d[i].dot[0];
  }
}

// Local-coupling JVP across a CompiledSubnet (handles LarterBreakspearQV parameter
// derivatives VT=25, d_V=26, QV_max=29 and CSR sparse convolution).
inline void eval_subnet_local_coupling_jvp(
    const CompiledSubnet &sn, const float *x_in, const float *dx_in,
    const float *dp_in, std::vector<float> &lc_val_out,
    std::vector<float> &dlc_val_out) {
  const int nn = sn.n_nodes;
  const int nm = sn.n_modes;
  const size_t node_modes = static_cast<size_t>(nn) * static_cast<size_t>(nm);
  const size_t n_lc = sn.lc_sources.size();
  const size_t n_lc_alloc =
      std::max(n_lc, static_cast<size_t>(std::max(0, sn.n_lc_channels)));
  lc_val_out.assign(n_lc_alloc * node_modes, 0.0f);
  dlc_val_out.assign(n_lc_alloc * node_modes, 0.0f);
  if (!sn.has_local_coupling || n_lc == 0u) return;

  std::vector<double> src_val(node_modes, 0.0);
  std::vector<double> src_dot(node_modes, 0.0);
  for (size_t ch = 0; ch < n_lc; ++ch) {
    const LocalSourceTerm &term = sn.lc_sources[ch];
    if (term.kind == LocalSourceKind::StateVar) {
      const float *xa = x_in + static_cast<size_t>(term.svar_a) * node_modes;
      const float *dxa =
          (dx_in != nullptr)
              ? (dx_in + static_cast<size_t>(term.svar_a) * node_modes)
              : nullptr;
      for (size_t k = 0; k < node_modes; ++k) {
        src_val[k] = static_cast<double>(xa[k]);
        src_dot[k] = (dxa != nullptr) ? static_cast<double>(dxa[k]) : 0.0;
      }
    } else if (term.kind == LocalSourceKind::StateDiff) {
      const float *xa = x_in + static_cast<size_t>(term.svar_a) * node_modes;
      const float *xb = x_in + static_cast<size_t>(term.svar_b) * node_modes;
      const float *dxa =
          (dx_in != nullptr)
              ? (dx_in + static_cast<size_t>(term.svar_a) * node_modes)
              : nullptr;
      const float *dxb =
          (dx_in != nullptr)
              ? (dx_in + static_cast<size_t>(term.svar_b) * node_modes)
              : nullptr;
      for (size_t k = 0; k < node_modes; ++k) {
        src_val[k] = static_cast<double>(static_cast<float>(xa[k] - xb[k]));
        src_dot[k] = ((dxa != nullptr) ? static_cast<double>(dxa[k]) : 0.0) -
                     ((dxb != nullptr) ? static_cast<double>(dxb[k]) : 0.0);
      }
    } else if (term.kind == LocalSourceKind::LarterBreakspearQV) {
      const float *xv = x_in + static_cast<size_t>(term.svar_a) * node_modes;
      const float *dxv =
          (dx_in != nullptr)
              ? (dx_in + static_cast<size_t>(term.svar_a) * node_modes)
              : nullptr;
      for (int v = 0; v < nn; ++v) {
        const float *pk =
            sn.params.data() +
            static_cast<size_t>(v) * static_cast<size_t>(sn.n_parm);
        const float *dpk =
            (dp_in != nullptr)
                ? (dp_in +
                   static_cast<size_t>(v) * static_cast<size_t>(sn.n_parm))
                : nullptr;
        const double VT = static_cast<double>(pk[25]);
        const double d_V = static_cast<double>(pk[26]);
        const double QV_max = static_cast<double>(pk[29]);
        const double dVT = dpk ? static_cast<double>(dpk[25]) : 0.0;
        const double dd_V = dpk ? static_cast<double>(dpk[26]) : 0.0;
        const double dQV = dpk ? static_cast<double>(dpk[29]) : 0.0;
        for (int m = 0; m < nm; ++m) {
          const size_t off =
              static_cast<size_t>(v) * static_cast<size_t>(nm) +
              static_cast<size_t>(m);
          const double V = static_cast<double>(xv[off]);
          const double dV = dxv ? static_cast<double>(dxv[off]) : 0.0;
          const double arg = (V - VT) / d_V;
          const double th = std::tanh(arg);
          const double sech2 = 1.0 - th * th;
          const double qv_f32 =
              static_cast<double>(static_cast<float>(0.5 * QV_max * (1.0 + th)));
          src_val[off] = qv_f32;
          if (sech2 == 0.0 || !std::isfinite(arg)) {
            src_dot[off] = 0.5 * dQV * (1.0 + th);
          } else {
            const double darg = ((dV - dVT) - arg * dd_V) / d_V;
            src_dot[off] = 0.5 * dQV * (1.0 + th) + 0.5 * QV_max * sech2 * darg;
          }
        }
      }
    }

    float *dst_v = lc_val_out.data() + ch * node_modes;
    float *dst_dv = dlc_val_out.data() + ch * node_modes;
    for (int v = 0; v < nn; ++v) {
      const int i0 = sn.lc_indptr[static_cast<size_t>(v)];
      const int i1 = sn.lc_indptr[static_cast<size_t>(v + 1)];
      for (int m = 0; m < nm; ++m) {
        double acc = 0.0;
        double dacc = 0.0;
        for (int nz = i0; nz < i1; ++nz) {
          const int col = sn.lc_indices[static_cast<size_t>(nz)];
          const double w =
              static_cast<double>(sn.lc_weights[static_cast<size_t>(nz)]);
          const size_t coff =
              static_cast<size_t>(col) * static_cast<size_t>(nm) +
              static_cast<size_t>(m);
          acc += w * src_val[coff];
          dacc += w * src_dot[coff];
        }
        const size_t voff = static_cast<size_t>(v) * static_cast<size_t>(nm) +
                            static_cast<size_t>(m);
        dst_v[voff] = static_cast<float>(acc);
        dst_dv[voff] = static_cast<float>(dacc);
      }
    }
  }
}

// Local-coupling VJP transpose across a CompiledSubnet.
inline void eval_subnet_local_coupling_vjp(
    const CompiledSubnet &sn, const float *x_in, const float *adj_lc,
    float *adj_x_out, double *adj_p_out) {
  const int nn = sn.n_nodes;
  const int nm = sn.n_modes;
  const size_t node_modes = static_cast<size_t>(nn) * static_cast<size_t>(nm);
  const size_t n_lc = sn.lc_sources.size();
  if (!sn.has_local_coupling || n_lc == 0u || adj_lc == nullptr) return;

  std::vector<double> adj_src(node_modes, 0.0);
  for (size_t ch = 0; ch < n_lc; ++ch) {
    std::fill(adj_src.begin(), adj_src.end(), 0.0);
    const float *alc = adj_lc + ch * node_modes;
    for (int v = 0; v < nn; ++v) {
      const int i0 = sn.lc_indptr[static_cast<size_t>(v)];
      const int i1 = sn.lc_indptr[static_cast<size_t>(v + 1)];
      for (int m = 0; m < nm; ++m) {
        const double av =
            static_cast<double>(alc[static_cast<size_t>(v) * nm + m]);
        if (av == 0.0) continue;
        for (int nz = i0; nz < i1; ++nz) {
          const int col = sn.lc_indices[static_cast<size_t>(nz)];
          const double w =
              static_cast<double>(sn.lc_weights[static_cast<size_t>(nz)]);
          adj_src[static_cast<size_t>(col) * nm + m] += w * av;
        }
      }
    }

    const LocalSourceTerm &term = sn.lc_sources[ch];
    if (term.kind == LocalSourceKind::StateVar) {
      if (adj_x_out != nullptr) {
        float *ax = adj_x_out + static_cast<size_t>(term.svar_a) * node_modes;
        for (size_t k = 0; k < node_modes; ++k) {
          ax[k] += static_cast<float>(adj_src[k]);
        }
      }
    } else if (term.kind == LocalSourceKind::StateDiff) {
      if (adj_x_out != nullptr) {
        float *axa = adj_x_out + static_cast<size_t>(term.svar_a) * node_modes;
        float *axb = adj_x_out + static_cast<size_t>(term.svar_b) * node_modes;
        for (size_t k = 0; k < node_modes; ++k) {
          const float g = static_cast<float>(adj_src[k]);
          axa[k] += g;
          axb[k] -= g;
        }
      }
    } else if (term.kind == LocalSourceKind::LarterBreakspearQV) {
      const float *xv = x_in + static_cast<size_t>(term.svar_a) * node_modes;
      float *axv = (adj_x_out != nullptr)
                       ? (adj_x_out +
                          static_cast<size_t>(term.svar_a) * node_modes)
                       : nullptr;
      for (int v = 0; v < nn; ++v) {
        const float *pk =
            sn.params.data() +
            static_cast<size_t>(v) * static_cast<size_t>(sn.n_parm);
        double *apk =
            (adj_p_out != nullptr)
                ? (adj_p_out +
                   static_cast<size_t>(v) * static_cast<size_t>(sn.n_parm))
                : nullptr;
        const double VT = static_cast<double>(pk[25]);
        const double d_V = static_cast<double>(pk[26]);
        const double QV_max = static_cast<double>(pk[29]);
        for (int m = 0; m < nm; ++m) {
          const size_t off =
              static_cast<size_t>(v) * static_cast<size_t>(nm) +
              static_cast<size_t>(m);
          const double g = adj_src[off];
          if (g == 0.0) continue;
          const double V = static_cast<double>(xv[off]);
          const double arg = (V - VT) / d_V;
          const double th = std::tanh(arg);
          const double sech2 = 1.0 - th * th;
          const double s_prime =
              (sech2 == 0.0 || !std::isfinite(arg)) ? 0.0 : (0.5 * QV_max * sech2 / d_V);
          if (axv != nullptr) {
            axv[off] += static_cast<float>(g * s_prime);
          }
          if (apk != nullptr) {
            apk[25] += g * (-s_prime);
            apk[26] += (s_prime == 0.0) ? 0.0 : (g * (-s_prime * arg));
            apk[29] += g * (0.5 * (1.0 + th));
          }
        }
      }
    }
  }
}

// Compute exact VJP of `dx = eval_model(x, c, p, derived, lc)` via forward-mode
// Jacobians accumulated in `double` for parameters.
inline void eval_model_vjp(int model_id, int n_node, int n_modes, int n_svar,
                           int n_cvar, int n_parm, int n_lc, const float *x,
                           const float *c, const float *p, const float *derived,
                           size_t derived_size, const float *lc,
                           const float *adj_dx, float *adj_x, float *adj_c,
                           double *adj_p, float *adj_lc,
                           const std::vector<std::string> *parm_names = nullptr,
                           double *adj_derived = nullptr) {
  constexpr size_t K = 8u;
  using D = Dual<float, 8>;

  const bool want_x = (adj_x != nullptr);
  const bool want_c = (adj_c != nullptr);
  const bool want_p = (adj_p != nullptr);
  const bool want_lc = (adj_lc != nullptr && n_lc > 0);
  const bool want_drv =
      (adj_derived != nullptr && derived != nullptr && derived_size > 0u);
  const bool coupled = is_mode_coupled_model(model_id);
  const size_t exp_drv = expected_derived_size(model_id, n_modes);
  if (derived != nullptr && exp_drv > 0u && derived_size < exp_drv) {
    throw std::invalid_argument(
        "eval_model_vjp: derived array smaller than required size (" +
        std::to_string(derived_size) + " < " + std::to_string(exp_drv) + ")");
  }

  const ModelInfo *mi = ModelRegistry::instance().find_by_id(model_id);
  const std::vector<std::string> *pnames =
      (parm_names != nullptr) ? parm_names
                              : (mi != nullptr ? &mi->parm_names : nullptr);

  const size_t nn = static_cast<size_t>(n_node);
  const size_t nm = static_cast<size_t>(n_modes);
  const size_t sv = static_cast<size_t>(n_svar);
  const size_t cv = static_cast<size_t>(n_cvar);
  const size_t np = static_cast<size_t>(n_parm);
  const size_t nlc = static_cast<size_t>(n_lc);

  // Single-node Dual<float, 8> buffers: zero O(n_node) temporary Jacobian matrices!
  std::vector<D> x_d(sv * nm), dx_d(sv * nm), c_d(cv * nm), p_d(np),
      drv_d(derived_size), lc_d(nlc * nm);
  const D *c_ptr = c_d.empty() ? nullptr : c_d.data();
  const D *p_ptr = p_d.empty() ? nullptr : p_d.data();
  const D *drv_ptr =
      (derived != nullptr && !drv_d.empty()) ? drv_d.data() : nullptr;
  const D *lc_ptr = (nlc > 0u && (lc != nullptr || want_lc)) ? lc_d.data() : nullptr;

  for (int j = 0; j < n_node; ++j) {
    auto reset_node_duals = [&]() {
      for (size_t s = 0; s < sv; ++s) {
        for (int m = 0; m < n_modes; ++m) {
          const size_t src =
              (s * nn + static_cast<size_t>(j)) * nm + static_cast<size_t>(m);
          x_d[s * nm + static_cast<size_t>(m)] = D(x[src]);
        }
      }
      for (size_t q = 0; q < cv; ++q) {
        for (int m = 0; m < n_modes; ++m) {
          const size_t src =
              (q * nn + static_cast<size_t>(j)) * nm + static_cast<size_t>(m);
          c_d[q * nm + static_cast<size_t>(m)] =
              (c != nullptr) ? D(c[src]) : D(0.0f);
        }
      }
      for (size_t k = 0; k < np; ++k) {
        p_d[k] = (p != nullptr) ? D(p[static_cast<size_t>(j) * np + k])
                                : D(0.0f);
      }
      for (size_t d = 0; d < derived_size; ++d) {
        drv_d[d] = (derived != nullptr) ? D(derived[d]) : D(0.0f);
      }
      if (lc_ptr != nullptr) {
        for (size_t l = 0; l < nlc; ++l) {
          for (int m = 0; m < n_modes; ++m) {
            const size_t src =
                (l * nn + static_cast<size_t>(j)) * nm + static_cast<size_t>(m);
            lc_d[l * nm + static_cast<size_t>(m)] =
                (lc != nullptr) ? D(lc[src]) : D(0.0f);
          }
        }
      }
    };

    if (want_x) {
      if (coupled) {
        const size_t n_in = sv * nm;
        for (size_t base = 0; base < n_in; base += K) {
          reset_node_duals();
          const int chunk = static_cast<int>(std::min(K, n_in - base));
          for (int q = 0; q < chunk; ++q) {
            x_d[base + static_cast<size_t>(q)].dot[q] = 1.0f;
          }
          eval_model_ad<D>(model_id, 1, n_modes, n_parm, n_cvar, x_d.data(),
                           c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data());
          for (int q = 0; q < chunk; ++q) {
            const size_t in_idx = base + static_cast<size_t>(q);
            const size_t s_in = in_idx / nm;
            const size_t m_in = in_idx % nm;
            double acc = 0.0;
            for (size_t out_idx = 0; out_idx < n_in; ++out_idx) {
              const size_t s_out = out_idx / nm;
              const size_t m_out = out_idx % nm;
              const double g = static_cast<double>(
                  adj_dx[(s_out * nn + static_cast<size_t>(j)) * nm + m_out]);
              acc += g * static_cast<double>(dx_d[out_idx].dot[q]);
            }
            adj_x[(s_in * nn + static_cast<size_t>(j)) * nm + m_in] +=
                static_cast<float>(acc);
          }
        }
      } else {
        for (size_t base = 0; base < sv; base += K) {
          reset_node_duals();
          const int chunk = static_cast<int>(std::min(K, sv - base));
          for (int q = 0; q < chunk; ++q) {
            for (int m = 0; m < n_modes; ++m) {
              x_d[(base + static_cast<size_t>(q)) * nm +
                  static_cast<size_t>(m)]
                  .dot[q] = 1.0f;
            }
          }
          eval_model_ad<D>(model_id, 1, n_modes, n_parm, n_cvar, x_d.data(),
                           c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data());
          for (int m = 0; m < n_modes; ++m) {
            for (int q = 0; q < chunk; ++q) {
              const size_t s_in = base + static_cast<size_t>(q);
              double acc = 0.0;
              for (size_t s_out = 0; s_out < sv; ++s_out) {
                const double g = static_cast<double>(
                    adj_dx[(s_out * nn + static_cast<size_t>(j)) * nm +
                           static_cast<size_t>(m)]);
                acc += g *
                       static_cast<double>(
                           dx_d[s_out * nm + static_cast<size_t>(m)].dot[q]);
              }
              adj_x[(s_in * nn + static_cast<size_t>(j)) * nm +
                    static_cast<size_t>(m)] += static_cast<float>(acc);
            }
          }
        }
      }
    }

    if (want_c && cv > 0u) {
      if (coupled) {
        const size_t n_out = sv * nm;
        const size_t n_in = cv * nm;
        for (size_t base = 0; base < n_in; base += K) {
          reset_node_duals();
          const int chunk = static_cast<int>(std::min(K, n_in - base));
          for (int q = 0; q < chunk; ++q) {
            c_d[base + static_cast<size_t>(q)].dot[q] = 1.0f;
          }
          eval_model_ad<D>(model_id, 1, n_modes, n_parm, n_cvar, x_d.data(),
                           c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data());
          for (int q = 0; q < chunk; ++q) {
            const size_t in_idx = base + static_cast<size_t>(q);
            const size_t q_in = in_idx / nm;
            const size_t m_in = in_idx % nm;
            double acc = 0.0;
            for (size_t out_idx = 0; out_idx < n_out; ++out_idx) {
              const size_t s_out = out_idx / nm;
              const size_t m_out = out_idx % nm;
              const double g = static_cast<double>(
                  adj_dx[(s_out * nn + static_cast<size_t>(j)) * nm + m_out]);
              acc += g * static_cast<double>(dx_d[out_idx].dot[q]);
            }
            adj_c[(q_in * nn + static_cast<size_t>(j)) * nm + m_in] +=
                static_cast<float>(acc);
          }
        }
      } else {
        for (size_t base = 0; base < cv; base += K) {
          reset_node_duals();
          const int chunk = static_cast<int>(std::min(K, cv - base));
          for (int q = 0; q < chunk; ++q) {
            for (int m = 0; m < n_modes; ++m) {
              c_d[(base + static_cast<size_t>(q)) * nm +
                  static_cast<size_t>(m)]
                  .dot[q] = 1.0f;
            }
          }
          eval_model_ad<D>(model_id, 1, n_modes, n_parm, n_cvar, x_d.data(),
                           c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data());
          for (int m = 0; m < n_modes; ++m) {
            for (int q = 0; q < chunk; ++q) {
              const size_t q_in = base + static_cast<size_t>(q);
              double acc = 0.0;
              for (size_t s_out = 0; s_out < sv; ++s_out) {
                const double g = static_cast<double>(
                    adj_dx[(s_out * nn + static_cast<size_t>(j)) * nm +
                           static_cast<size_t>(m)]);
                acc += g *
                       static_cast<double>(
                           dx_d[s_out * nm + static_cast<size_t>(m)].dot[q]);
              }
              adj_c[(q_in * nn + static_cast<size_t>(j)) * nm +
                    static_cast<size_t>(m)] += static_cast<float>(acc);
            }
          }
        }
      }
    }

    if (want_p && np > 0u) {
      for (size_t base = 0; base < np; base += K) {
        reset_node_duals();
        const int chunk = static_cast<int>(std::min(K, np - base));
        bool any_active = false;
        for (int q = 0; q < chunk; ++q) {
          const size_t pidx = base + static_cast<size_t>(q);
          if (pnames != nullptr && pidx < pnames->size() &&
              is_discrete_param(model_id, (*pnames)[pidx])) {
            continue;
          }
          p_d[pidx].dot[q] = 1.0f;
          any_active = true;
        }
        if (!any_active) continue;
        eval_model_ad<D>(model_id, 1, n_modes, n_parm, n_cvar, x_d.data(),
                         c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data());
        for (int m = 0; m < n_modes; ++m) {
          for (size_t s_out = 0; s_out < sv; ++s_out) {
            const double g = static_cast<double>(
                adj_dx[(s_out * nn + static_cast<size_t>(j)) * nm +
                       static_cast<size_t>(m)]);
            if (g == 0.0) continue;
            for (int q = 0; q < chunk; ++q) {
              adj_p[static_cast<size_t>(j) * np + base + static_cast<size_t>(q)] +=
                  g * static_cast<double>(
                          dx_d[s_out * nm + static_cast<size_t>(m)].dot[q]);
            }
          }
        }
      }
    }

    if (want_lc && nlc > 0u) {
      for (size_t base = 0; base < nlc; base += K) {
        reset_node_duals();
        const int chunk = static_cast<int>(std::min(K, nlc - base));
        for (int q = 0; q < chunk; ++q) {
          for (int m = 0; m < n_modes; ++m) {
            lc_d[(base + static_cast<size_t>(q)) * nm + static_cast<size_t>(m)]
                .dot[q] = 1.0f;
          }
        }
        eval_model_ad<D>(model_id, 1, n_modes, n_parm, n_cvar, x_d.data(),
                         c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data());
        for (int m = 0; m < n_modes; ++m) {
          for (int q = 0; q < chunk; ++q) {
            const size_t l_in = base + static_cast<size_t>(q);
            double acc = 0.0;
            for (size_t s_out = 0; s_out < sv; ++s_out) {
              const double g = static_cast<double>(
                  adj_dx[(s_out * nn + static_cast<size_t>(j)) * nm +
                         static_cast<size_t>(m)]);
              acc += g *
                     static_cast<double>(
                         dx_d[s_out * nm + static_cast<size_t>(m)].dot[q]);
            }
            adj_lc[(l_in * nn + static_cast<size_t>(j)) * nm +
                   static_cast<size_t>(m)] += static_cast<float>(acc);
          }
        }
      }
    }

    if (want_drv && coupled) {
      for (size_t base = 0; base < derived_size; base += K) {
        reset_node_duals();
        const int chunk = static_cast<int>(std::min(K, derived_size - base));
        for (int q = 0; q < chunk; ++q) {
          drv_d[base + static_cast<size_t>(q)].dot[q] = 1.0f;
        }
        eval_model_ad<D>(model_id, 1, n_modes, n_parm, n_cvar, x_d.data(),
                         c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data());
          for (size_t s = 0; s < sv; ++s) {
          for (int m = 0; m < n_modes; ++m) {
            const double g = static_cast<double>(
                adj_dx[(s * nn + static_cast<size_t>(j)) * nm +
                       static_cast<size_t>(m)]);
            if (g == 0.0) continue;
            for (int q = 0; q < chunk; ++q) {
              adj_derived[base + static_cast<size_t>(q)] +=
                  g *
                  static_cast<double>(
                      dx_d[s * nm + static_cast<size_t>(m)].dot[q]);
            }
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Neural ODE Exact Forward-Mode Jacobians (float32 / float64)
// ---------------------------------------------------------------------------

template <typename Scalar>
inline ModelJacobianResult<Scalar> eval_neural_ode_jacobian(
    const CompiledNeuralOde &cnode, int n_node, int n_modes, const Scalar *x,
    const Scalar *c, const Scalar *p, const Scalar *lc, bool want_x,
    bool want_c, bool want_p, bool want_lc) {
  constexpr size_t K = 8u;
  using D = Dual<Scalar, 8>;

  const size_t nn = static_cast<size_t>(n_node);
  const size_t nm = static_cast<size_t>(n_modes);
  const size_t sv = static_cast<size_t>(cnode.desc.n_svar);
  const size_t cv = static_cast<size_t>(cnode.desc.n_cvar);
  const size_t np = static_cast<size_t>(cnode.desc.n_parm);
  const size_t nlc = static_cast<size_t>(cnode.desc.n_lc);

  ModelJacobianResult<Scalar> out;
  out.dx.assign(sv * nn * nm, Scalar(0));
  if (want_x) out.J_x.assign(nn * nm * sv * sv, Scalar(0));
  if (want_c) out.J_c.assign(nn * nm * sv * cv, Scalar(0));
  if (want_p) out.J_p.assign(nn * nm * sv * np, Scalar(0));
  if (want_lc) out.J_lc.assign(nn * nm * sv * nlc, Scalar(0));

  std::vector<D> w_d(cnode.weights.size());
  for (size_t i = 0; i < cnode.weights.size(); ++i) {
    w_d[i] = D(static_cast<Scalar>(cnode.weights[i]));
  }

  std::vector<D> x_d(sv * nm), dx_d(sv * nm), c_d(cv * nm), p_d(np),
      lc_d(nlc * nm);
  const D *c_ptr = c_d.empty() ? nullptr : c_d.data();
  const D *p_ptr = p_d.empty() ? nullptr : p_d.data();
  const D *lc_ptr = (nlc > 0u && (lc != nullptr || want_lc)) ? lc_d.data() : nullptr;

  for (int j = 0; j < n_node; ++j) {
    bool wrote_dx = false;
    auto reset_node = [&]() {
      for (size_t s = 0; s < sv; ++s) {
        for (int m = 0; m < n_modes; ++m) {
          x_d[s * nm + static_cast<size_t>(m)] =
              D(x[(s * nn + static_cast<size_t>(j)) * nm +
                  static_cast<size_t>(m)]);
        }
      }
      for (size_t q = 0; q < cv; ++q) {
        for (int m = 0; m < n_modes; ++m) {
          c_d[q * nm + static_cast<size_t>(m)] =
              (c != nullptr)
                  ? D(c[(q * nn + static_cast<size_t>(j)) * nm +
                        static_cast<size_t>(m)])
                  : D(Scalar(0));
        }
      }
      for (size_t k = 0; k < np; ++k) {
        p_d[k] = (p != nullptr) ? D(p[static_cast<size_t>(j) * np + k])
                                : D(Scalar(0));
      }
      if (lc_ptr != nullptr) {
        for (size_t l = 0; l < nlc; ++l) {
          for (int m = 0; m < n_modes; ++m) {
            lc_d[l * nm + static_cast<size_t>(m)] =
                (lc != nullptr)
                    ? D(lc[(l * nn + static_cast<size_t>(j)) * nm +
                           static_cast<size_t>(m)])
                    : D(Scalar(0));
          }
        }
      }
    };
    auto store_primal_dx = [&]() {
      for (size_t s = 0; s < sv; ++s) {
        for (int m = 0; m < n_modes; ++m) {
          out.dx[(s * nn + static_cast<size_t>(j)) * nm +
                 static_cast<size_t>(m)] =
              dx_d[s * nm + static_cast<size_t>(m)].val;
        }
      }
    };

    if (want_x) {
      for (size_t base = 0; base < sv; base += K) {
        reset_node();
        const int chunk = static_cast<int>(std::min<size_t>(K, sv - base));
        for (int q = 0; q < chunk; ++q) {
          for (int m = 0; m < n_modes; ++m) {
            x_d[(base + static_cast<size_t>(q)) * nm + static_cast<size_t>(m)]
                .dot[q] = Scalar(1);
          }
        }
        ::tvb::neural_ode_dfun_ad<D>(&cnode.desc, w_d.data(), 1, n_modes,
                                     x_d.data(), c_ptr, p_ptr, lc_ptr,
                                     dx_d.data());
        if (!wrote_dx && base == 0u) {
          store_primal_dx();
          wrote_dx = true;
        }
        for (int m = 0; m < n_modes; ++m) {
          for (size_t s_out = 0; s_out < sv; ++s_out) {
            for (int q = 0; q < chunk; ++q) {
              const size_t dst =
                  (((static_cast<size_t>(j) * nm + static_cast<size_t>(m)) *
                        sv +
                    s_out) *
                   sv) +
                  base + static_cast<size_t>(q);
              out.J_x[dst] = dx_d[s_out * nm + static_cast<size_t>(m)].dot[q];
            }
          }
        }
      }
    }

    if (want_c && cv > 0u) {
      for (size_t base = 0; base < cv; base += K) {
        reset_node();
        const int chunk = static_cast<int>(std::min<size_t>(K, cv - base));
        for (int q = 0; q < chunk; ++q) {
          for (int m = 0; m < n_modes; ++m) {
            c_d[(base + static_cast<size_t>(q)) * nm + static_cast<size_t>(m)]
                .dot[q] = Scalar(1);
          }
        }
        ::tvb::neural_ode_dfun_ad<D>(&cnode.desc, w_d.data(), 1, n_modes,
                                     x_d.data(), c_ptr, p_ptr, lc_ptr,
                                     dx_d.data());
        if (!wrote_dx && base == 0u) {
          store_primal_dx();
          wrote_dx = true;
        }
        for (int m = 0; m < n_modes; ++m) {
          for (size_t s_out = 0; s_out < sv; ++s_out) {
            for (int q = 0; q < chunk; ++q) {
              const size_t dst =
                  (((static_cast<size_t>(j) * nm + static_cast<size_t>(m)) *
                        sv +
                    s_out) *
                   cv) +
                  base + static_cast<size_t>(q);
              out.J_c[dst] = dx_d[s_out * nm + static_cast<size_t>(m)].dot[q];
            }
          }
        }
      }
    }

    if (want_p && np > 0u) {
      for (size_t base = 0; base < np; base += K) {
        reset_node();
        const int chunk = static_cast<int>(std::min<size_t>(K, np - base));
        for (int q = 0; q < chunk; ++q) {
          p_d[base + static_cast<size_t>(q)].dot[q] = Scalar(1);
        }
        ::tvb::neural_ode_dfun_ad<D>(&cnode.desc, w_d.data(), 1, n_modes,
                                     x_d.data(), c_ptr, p_ptr, lc_ptr,
                                     dx_d.data());
        if (!wrote_dx && base == 0u) {
          store_primal_dx();
          wrote_dx = true;
        }
        for (int m = 0; m < n_modes; ++m) {
          for (size_t s_out = 0; s_out < sv; ++s_out) {
            for (int q = 0; q < chunk; ++q) {
              const size_t dst =
                  (((static_cast<size_t>(j) * nm + static_cast<size_t>(m)) *
                        sv +
                    s_out) *
                   np) +
                  base + static_cast<size_t>(q);
              out.J_p[dst] = dx_d[s_out * nm + static_cast<size_t>(m)].dot[q];
            }
          }
        }
      }
    }

    if (want_lc && nlc > 0u) {
      for (size_t base = 0; base < nlc; base += K) {
        reset_node();
        const int chunk = static_cast<int>(std::min<size_t>(K, nlc - base));
        for (int q = 0; q < chunk; ++q) {
          for (int m = 0; m < n_modes; ++m) {
            lc_d[(base + static_cast<size_t>(q)) * nm + static_cast<size_t>(m)]
                .dot[q] = Scalar(1);
          }
        }
        ::tvb::neural_ode_dfun_ad<D>(&cnode.desc, w_d.data(), 1, n_modes,
                                     x_d.data(), c_ptr, p_ptr, lc_ptr,
                                     dx_d.data());
        if (!wrote_dx && base == 0u) {
          store_primal_dx();
          wrote_dx = true;
        }
        for (int m = 0; m < n_modes; ++m) {
          for (size_t s_out = 0; s_out < sv; ++s_out) {
            for (int q = 0; q < chunk; ++q) {
              const size_t dst =
                  (((static_cast<size_t>(j) * nm + static_cast<size_t>(m)) *
                        sv +
                    s_out) *
                   nlc) +
                  base + static_cast<size_t>(q);
              out.J_lc[dst] = dx_d[s_out * nm + static_cast<size_t>(m)].dot[q];
            }
          }
        }
      }
    }

    if (!wrote_dx) {
      reset_node();
      ::tvb::neural_ode_dfun_ad<D>(&cnode.desc, w_d.data(), 1, n_modes,
                                   x_d.data(), c_ptr, p_ptr, lc_ptr,
                                   dx_d.data());
      store_primal_dx();
    }
  }
  return out;
}

}  // namespace tvb::ir::ad
