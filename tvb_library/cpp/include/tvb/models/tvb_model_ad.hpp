#pragma once
/// @file tvb_model_ad.hpp
/// @brief Layer 1/3 forward-mode `Dual` differentiation, exact node Jacobians,
///        VJP/JVP kernels, `DerivedRecompute` chain rules, and surface
///        local-coupling derivatives across all 30 TVB Neural Mass Models.
///
/// Pure C++17 (zero Python/nanobind dependencies).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "tvb_dfuns.hpp"
#include "../core/tvb_dual.hpp"
#include "tvb_model_node_ad.hpp"
#include "tvb_model_registry.hpp"

namespace tvb::ir::ad {

namespace detail {

inline std::vector<uint8_t> build_discrete_param_mask(
    const ModelInfo *mi, const std::vector<std::string> *pnames, size_t np) {
  std::vector<uint8_t> is_disc(np, uint8_t{0});
  if (mi == nullptr) return is_disc;
  for (size_t k = 0; k < np; ++k) {
    bool disc = mi->is_discrete_param_idx(static_cast<int>(k));
    if (!disc && pnames != nullptr && k < pnames->size()) {
      const std::string &pname = (*pnames)[k];
      disc = is_discrete_param_by_name(mi->name, pname);
      if (!disc) {
        for (size_t mk = 0;
             mk < mi->parm_names.size() && mk < mi->discrete_param_mask.size();
             ++mk) {
          if (mi->parm_names[mk] == pname) {
            disc = (mi->discrete_param_mask[mk] != 0u);
            break;
          }
        }
      }
    }
    is_disc[k] = disc ? uint8_t{1} : uint8_t{0};
  }
  return is_disc;
}

}  // namespace detail

/// @addtogroup tvb_models
/// @{

// ---------------------------------------------------------------------------
// Dense Node-Local Jacobian Computation (Chunked Dual<Scalar, 8>)
// ---------------------------------------------------------------------------

/// @brief Dense node-local derivatives of `dx = f(x, c, p, lc)` wrt state, coupling, params, and local coupling.
/// @tparam Scalar Floating-point scalar type (`float` or `double`).
template <typename Scalar>
struct ModelJacobianResult {
  /// Primal derivative `(n_svar, n_node, n_modes)`.
  std::vector<Scalar> dx;    // (n_svar, n_node, n_modes)
  /// State Jacobian (`(n_node, n_modes, n_svar, n_svar)` or mode-coupled `(n_node, n_svar*n_modes, n_svar*n_modes)`).
  std::vector<Scalar> J_x;   // standard: (n_node, n_modes, n_svar, n_svar)
                             // mode-coupled: (n_node, n_svar*n_modes, n_svar*n_modes)
  /// Coupling Jacobian (`(n_node, n_modes, n_svar, n_cvar)` or mode-coupled `(n_node, n_svar*n_modes, n_cvar*n_modes)`).
  std::vector<Scalar> J_c;   // standard: (n_node, n_modes, n_svar, n_cvar)
                             // mode-coupled: (n_node, n_svar*n_modes, n_cvar*n_modes)
  /// Parameter Jacobian `(n_node, n_modes, n_svar, n_parm)`.
  std::vector<Scalar> J_p;   // (n_node, n_modes, n_svar, n_parm)
  /// Local-coupling Jacobian `(n_node, n_modes, n_svar, n_lc)`.
  std::vector<Scalar> J_lc;  // (n_node, n_modes, n_svar, n_lc)
};

/// @brief Compute exact dense node-local Jacobians via chunked forward-mode `Dual<Scalar, 8>`.
/// @tparam Scalar Floating-point scalar type (`float` or `double`).
/// @param model_id Registered model identifier.
/// @param n_node Number of nodes.
/// @param n_modes Number of modes per node.
/// @param n_svar State variable count.
/// @param n_cvar Coupling variable count.
/// @param n_parm Parameter count per node.
/// @param n_lc Local-coupling channel count.
/// @param x State buffer `(n_svar, n_node, n_modes)`.
/// @param c Coupling buffer `(n_cvar, n_node, n_modes)` or `nullptr`.
/// @param p Parameter buffer `(n_node, n_parm)` or `nullptr`.
/// @param derived Optional precomputed derived table buffer (or `nullptr`).
/// @param derived_size Length of @p derived.
/// @param lc Optional local-coupling buffer `(n_lc, n_node, n_modes)` or `nullptr`.
/// @param want_x Compute `J_x` when `true`.
/// @param want_c Compute `J_c` when `true`.
/// @param want_p Compute `J_p` when `true`.
/// @param want_lc Compute `J_lc` when `true`.
/// @param parm_names Optional override parameter names (or `nullptr` to use registry).
/// @param include_derived_jac Propagate `ReducedSet*` derived-table chain rules into `J_p` when `true`.
/// @param rs_nu `ReducedSet*` inhibitory quadrature grid count (`>= 2`).
/// @param rs_nv `ReducedSet*` excitatory quadrature grid count (`>= 2`).
/// @param rs_corrected_d_p Whether `ReducedSetHindmarshRose` uses corrected `d_i`/`p_i` quadrature.
/// @return @ref ModelJacobianResult containing primal `dx` and requested Jacobian tensors.
/// @throws std::invalid_argument If `derived` is non-null but smaller than required.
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

  const ModelInfo *mi = ModelRegistry::instance().find_any_by_id(model_id);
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
  const std::vector<uint8_t> is_disc =
      want_p ? detail::build_discrete_param_mask(mi, pnames, np)
             : std::vector<uint8_t>{};
  std::shared_ptr<const tvb::models::ExprProgram> owned_expr_prog;
  if (model_id >= kFirstDynamicCustomModelId) {
    owned_expr_prog = ModelRegistry::instance().find_expr_program(model_id);
  }
  const tvb::models::ExprProgram *expr_prog = owned_expr_prog.get();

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
                           c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data(),
                           expr_prog, n_lc);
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
                           c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data(),
                           expr_prog, n_lc);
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
                           c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data(),
                           expr_prog, n_lc);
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
                           c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data(),
                           expr_prog, n_lc);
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
          rs_nu >= 2 && rs_nv >= 2 && (rs_nu % n_modes) == 0 &&
          (rs_nv % n_modes) == 0 && drv_buf_sz >= exp_drv && exp_drv > 0u;
      for (size_t base = 0; base < np; base += K) {
        reset_node_duals();
        const int chunk = static_cast<int>(std::min<size_t>(K, np - base));
        bool any_active = false;
        for (int q = 0; q < chunk; ++q) {
          const size_t pidx = base + static_cast<size_t>(q);
          if (is_disc[pidx] != 0u) {
            continue;
          }
          p_d[pidx].dot[q] = Scalar(1);
          any_active = true;
        }
        if (!any_active && wrote_dx) continue;
        const D *p_drv_ptr = drv_ptr;
        if (prop_rs_drv && any_active) {
          const DerivedKind dk =
              (mi != nullptr) ? mi->derived_kind : DerivedKind::None;
          if (dk == DerivedKind::ReducedSetFHN && np >= 8u) {
            recompute_rsfhn_derived<D>(p_d.data(), n_modes, rs_nu, rs_nv,
                                       drv_d.data());
          } else if (dk == DerivedKind::ReducedSetHR && np >= 12u) {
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
                         c_ptr, p_ptr, p_drv_ptr, lc_ptr, dx_d.data(),
                         expr_prog, n_lc);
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
                         c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data(),
                         expr_prog, n_lc);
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
                       p_ptr, drv_ptr, lc_ptr, dx_d.data(), expr_prog, n_lc);
      store_primal_dx();
      wrote_dx = true;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Single-Direction Forward JVP (`eval_model_jvp`) & Exact Model VJP (`eval_model_vjp`)
// ---------------------------------------------------------------------------

/// @brief Evaluate single-direction forward-mode Jacobian-vector product (JVP) of a neural mass model.
/// @tparam Scalar Floating-point scalar type (`float` or `double`).
/// @param model_id Registered model identifier.
/// @param n_node Number of nodes.
/// @param n_modes Number of modes per node.
/// @param n_svar State variable count.
/// @param n_cvar Coupling variable count.
/// @param n_parm Parameter count per node.
/// @param n_lc Local-coupling channel count.
/// @param x State buffer `(n_svar, n_node, n_modes)`.
/// @param c Coupling buffer `(n_cvar, n_node, n_modes)` or `nullptr`.
/// @param p Parameter buffer `(n_node, n_parm)` or `nullptr`.
/// @param derived Optional precomputed derived table buffer (or `nullptr`).
/// @param derived_size Length of @p derived.
/// @param lc Optional local-coupling buffer `(n_lc, n_node, n_modes)` or `nullptr`.
/// @param tx State tangent vector `(n_svar, n_node, n_modes)` or `nullptr`.
/// @param tc Coupling tangent vector `(n_cvar, n_node, n_modes)` or `nullptr`.
/// @param tp Parameter tangent vector `(n_node, n_parm)` or `nullptr`.
/// @param t_derived Derived-table tangent vector (or `nullptr` for automatic `ReducedSet*` propagation).
/// @param tlc Local-coupling tangent vector `(n_lc, n_node, n_modes)` or `nullptr`.
/// @param dx_out Optional output primal derivative `(n_svar, n_node, n_modes)` or `nullptr`.
/// @param tdx_out Optional output tangent derivative `(n_svar, n_node, n_modes)` or `nullptr`.
/// @param parm_names Optional override parameter names (or `nullptr` to use registry).
/// @param include_derived_jac Propagate `ReducedSet*` derived-table tangents when `true`.
/// @param rs_nu `ReducedSet*` inhibitory quadrature grid count (`>= 2`).
/// @param rs_nv `ReducedSet*` excitatory quadrature grid count (`>= 2`).
/// @param rs_corrected_d_p Whether `ReducedSetHindmarshRose` uses corrected `d_i`/`p_i` quadrature.
/// @throws std::invalid_argument If `derived` is non-null but smaller than required.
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
  const ModelInfo *mi = ModelRegistry::instance().find_any_by_id(model_id);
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
      tp != nullptr && t_derived == nullptr && rs_nu >= 2 && rs_nv >= 2 &&
      (rs_nu % n_modes) == 0 && (rs_nv % n_modes) == 0 && exp_drv > 0u;
  const size_t drv_buf_sz =
      auto_rs_drv ? std::max(derived_size, exp_drv) : derived_size;

  const std::vector<uint8_t> is_disc =
      detail::build_discrete_param_mask(mi, pnames, np);
  std::shared_ptr<const tvb::models::ExprProgram> owned_expr_prog;
  if (model_id >= kFirstDynamicCustomModelId) {
    owned_expr_prog = ModelRegistry::instance().find_expr_program(model_id);
  }
  const tvb::models::ExprProgram *expr_prog = owned_expr_prog.get();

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
      p_d[i].dot[0] = (is_disc[k] == 0u && tp != nullptr) ? tp[i] : Scalar(0);
    }
  }
  const bool use_lc = (nlc > 0u && (lc != nullptr || tlc != nullptr));
  if (use_lc) {
    for (size_t i = 0; i < nlc * nn * nm; ++i) {
      lc_d[i].val = (lc != nullptr) ? lc[i] : Scalar(0);
      lc_d[i].dot[0] = (tlc != nullptr) ? tlc[i] : Scalar(0);
    }
  }

  if (auto_rs_drv && !p_d.empty()) {
    // Recompute ReducedSet* derived tangents per node so each node uses its own
    // (p[j], tp[j]) rather than broadcasting node 0's derived tangents.
    std::vector<D> x_node(sv * nm), dx_node(sv * nm);
    std::vector<D> c_node(cv * nm), lc_node(use_lc ? nlc * nm : 0u);
    for (size_t j = 0; j < nn; ++j) {
      for (size_t s = 0; s < sv; ++s) {
        for (size_t m = 0; m < nm; ++m) {
          x_node[s * nm + m] = x_d[(s * nn + j) * nm + m];
        }
      }
      for (size_t q = 0; q < cv; ++q) {
        for (size_t m = 0; m < nm; ++m) {
          c_node[q * nm + m] = c_d[(q * nn + j) * nm + m];
        }
      }
      if (use_lc) {
        for (size_t q = 0; q < nlc; ++q) {
          for (size_t m = 0; m < nm; ++m) {
            lc_node[q * nm + m] = lc_d[(q * nn + j) * nm + m];
          }
        }
      }
      const D *p_node = p_d.data() + j * np;
      const DerivedKind dk =
          (mi != nullptr) ? mi->derived_kind : DerivedKind::None;
      if (dk == DerivedKind::ReducedSetFHN && np >= 8u) {
        recompute_rsfhn_derived<D>(p_node, n_modes, rs_nu, rs_nv, drv_d.data());
      } else if (dk == DerivedKind::ReducedSetHR && np >= 12u) {
        recompute_rshr_derived<D>(p_node, n_modes, rs_nu, rs_nv,
                                  rs_corrected_d_p, drv_d.data());
      }
      if (derived != nullptr) {
        for (size_t i = 0; i < derived_size; ++i) {
          drv_d[i].val = derived[i];
        }
      }
      eval_model_ad<D>(model_id, 1, n_modes, n_parm, n_cvar, x_node.data(),
                       c_node.empty() ? nullptr : c_node.data(), p_node,
                       drv_d.empty() ? nullptr : drv_d.data(),
                       use_lc ? lc_node.data() : nullptr, dx_node.data(),
                       expr_prog, n_lc);
      for (size_t s = 0; s < sv; ++s) {
        for (size_t m = 0; m < nm; ++m) {
          dx_d[(s * nn + j) * nm + m] = dx_node[s * nm + m];
        }
      }
    }
  } else {
    for (size_t i = 0; i < derived_size; ++i) {
      drv_d[i].val = (derived != nullptr) ? derived[i] : Scalar(0);
      drv_d[i].dot[0] = (t_derived != nullptr) ? t_derived[i] : Scalar(0);
    }
    eval_model_ad<D>(model_id, n_node, n_modes, n_parm, n_cvar, x_d.data(),
                     c_d.empty() ? nullptr : c_d.data(),
                     p_d.empty() ? nullptr : p_d.data(),
                     (derived != nullptr && !drv_d.empty()) ? drv_d.data()
                                                            : nullptr,
                     use_lc ? lc_d.data() : nullptr, dx_d.data(),
                     expr_prog, n_lc);
  }

  for (size_t i = 0; i < sv * nn * nm; ++i) {
    if (dx_out != nullptr) dx_out[i] = dx_d[i].val;
    if (tdx_out != nullptr) tdx_out[i] = dx_d[i].dot[0];
  }
}

/// @brief Compute exact vector-Jacobian product (VJP) of `dx = eval_model(x, c, p, derived, lc)`,
///        accumulating parameter adjoints in `double`.
/// @param model_id Registered model identifier.
/// @param n_node Number of nodes.
/// @param n_modes Number of modes per node.
/// @param n_svar State variable count.
/// @param n_cvar Coupling variable count.
/// @param n_parm Parameter count per node.
/// @param n_lc Local-coupling channel count.
/// @param x State buffer `(n_svar, n_node, n_modes)`.
/// @param c Coupling buffer `(n_cvar, n_node, n_modes)` or `nullptr`.
/// @param p Parameter buffer `(n_node, n_parm)` or `nullptr`.
/// @param derived Optional precomputed derived table buffer (or `nullptr`).
/// @param derived_size Length of @p derived.
/// @param lc Optional local-coupling buffer `(n_lc, n_node, n_modes)` or `nullptr`.
/// @param adj_dx Upstream adjoint wrt `dx` `(n_svar, n_node, n_modes)`.
/// @param adj_x Optional accumulated adjoint wrt `x` (or `nullptr`).
/// @param adj_c Optional accumulated adjoint wrt `c` (or `nullptr`).
/// @param adj_p Optional float64 accumulated adjoint wrt `p` (or `nullptr`).
/// @param adj_lc Optional accumulated adjoint wrt `lc` (or `nullptr`).
/// @param parm_names Optional override parameter names (or `nullptr` to use registry).
/// @param adj_derived Optional float64 accumulated adjoint wrt `derived` (or `nullptr`).
/// @param expr_prog Optional pre-fetched `ExprProgram` pointer for dynamic models (or `nullptr`).
/// @throws std::invalid_argument If `derived` is non-null but smaller than required.
inline void eval_model_vjp(int model_id, int n_node, int n_modes, int n_svar,
                           int n_cvar, int n_parm, int n_lc, const float *x,
                           const float *c, const float *p, const float *derived,
                           size_t derived_size, const float *lc,
                           const float *adj_dx, float *adj_x, float *adj_c,
                           double *adj_p, float *adj_lc,
                           const std::vector<std::string> *parm_names = nullptr,
                           double *adj_derived = nullptr,
                           const tvb::models::ExprProgram *expr_prog = nullptr) {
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

  const ModelInfo *mi = ModelRegistry::instance().find_any_by_id(model_id);
  const std::vector<std::string> *pnames =
      (parm_names != nullptr) ? parm_names
                              : (mi != nullptr ? &mi->parm_names : nullptr);

  const size_t nn = static_cast<size_t>(n_node);
  const size_t nm = static_cast<size_t>(n_modes);
  const size_t sv = static_cast<size_t>(n_svar);
  const size_t cv = static_cast<size_t>(n_cvar);
  const size_t np = static_cast<size_t>(n_parm);
  const size_t nlc = static_cast<size_t>(n_lc);

  const std::vector<uint8_t> is_disc =
      want_p ? detail::build_discrete_param_mask(mi, pnames, np)
             : std::vector<uint8_t>{};
  std::shared_ptr<const tvb::models::ExprProgram> owned_expr_prog;
  if (expr_prog == nullptr && model_id >= kFirstDynamicCustomModelId) {
    owned_expr_prog = ModelRegistry::instance().find_expr_program(model_id);
    expr_prog = owned_expr_prog.get();
  }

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
                           c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data(),
                           expr_prog, n_lc);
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
                           c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data(),
                           expr_prog, n_lc);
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
                           c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data(),
                           expr_prog, n_lc);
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
                           c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data(),
                           expr_prog, n_lc);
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
          if (is_disc[pidx] != 0u) {
            continue;
          }
          p_d[pidx].dot[q] = 1.0f;
          any_active = true;
        }
        if (!any_active) continue;
        eval_model_ad<D>(model_id, 1, n_modes, n_parm, n_cvar, x_d.data(),
                         c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data(),
                         expr_prog, n_lc);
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
                         c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data(),
                         expr_prog, n_lc);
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
                         c_ptr, p_ptr, drv_ptr, lc_ptr, dx_d.data(),
                         expr_prog, n_lc);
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

/// @}

// ---------------------------------------------------------------------------
}  // namespace tvb::ir::ad
