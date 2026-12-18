// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under the
// terms of the GNU General Public License as published by the Free Software Foundation,
// either version 3 of the License, or (at your option) any later version.
// This program is distributed in the hope that it will be useful, but WITHOUT ANY
// WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
// PARTICULAR PURPOSE.  See the GNU General Public License for more details.
// You should have received a copy of the GNU General Public License along with this
// program.  If not, see <http://www.gnu.org/licenses/>.
//
// CITATION:
// When using The Virtual Brain for scientific publications, please cite it as explained here:
// https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

#pragma once
/// @file tvb_subnet_ad.hpp
/// @brief Pure C++17 @ref tvb::ir::CompiledSubnet local-coupling JVP/VJP and
///        @ref tvb::ir::CompiledNeuralOde forward-mode Jacobian helpers (Layer 4/3 `sim`
///        extension of `tvb::ir::ad`).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "../core/tvb_dual.hpp"
#include "../models/tvb_model_ad.hpp"
#include "../models/tvb_model_node_ad.hpp"
#include "tvb_compiled_network.hpp"

namespace tvb::ir::ad {

/// @addtogroup tvb_sim
/// @{

/// @brief Forward-mode local-coupling Jacobian-vector product across a @ref CompiledSubnet.
///
/// Handles `StateVar`, `StateDiff`, and `LarterBreakspearQV` parameter
/// derivatives (`VT=25, d_V=26, QV_max=29`) and CSR sparse convolution.
/// @param sn Target compiled subnetwork with local coupling configuration.
/// @param x_in Primal state tensor `(n_svar, n_nodes, n_modes)`.
/// @param dx_in Forward tangent state tensor `(n_svar, n_nodes, n_modes)` (or `nullptr`).
/// @param dp_in Forward tangent parameter tensor `(n_nodes, n_parm)` (or `nullptr`).
/// @param lc_val_out Output primal local coupling values `(n_lc_alloc, n_nodes, n_modes)`.
/// @param dlc_val_out Output tangent local coupling values `(n_lc_alloc, n_nodes, n_modes)`.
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

/// @brief Reverse-mode local-coupling VJP transpose across a @ref CompiledSubnet.
/// @param sn Target compiled subnetwork with local coupling configuration.
/// @param x_in Primal state tensor `(n_svar, n_nodes, n_modes)`.
/// @param adj_lc Adjoint sensitivity wrt local coupling channels `(n_lc, n_nodes, n_modes)`.
/// @param adj_x_out Accumulated adjoint wrt state tensor (or `nullptr`).
/// @param adj_p_out Accumulated adjoint wrt parameter tensor (or `nullptr`).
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


// Neural ODE Exact Forward-Mode Jacobians (float32 / float64)
// ---------------------------------------------------------------------------

/// @brief Compute exact dense forward-mode Jacobians for a @ref CompiledNeuralOde.
/// @tparam Scalar Floating-point scalar precision (`float` or `double`).
/// @param cnode Compiled Neural ODE descriptor and weights.
/// @param n_node Number of spatial nodes.
/// @param n_modes Number of modes per node.
/// @param x Input state tensor `(n_svar, n_node, n_modes)`.
/// @param c Input coupling tensor `(n_cvar, n_node, n_modes)` (or `nullptr`).
/// @param p Input parameter tensor `(n_node, n_parm)` (or `nullptr`).
/// @param lc Input local coupling tensor `(n_lc, n_node, n_modes)` (or `nullptr`).
/// @param want_x Compute Jacobian wrt state `x`.
/// @param want_c Compute Jacobian wrt coupling `c`.
/// @param want_p Compute Jacobian wrt parameters `p`.
/// @param want_lc Compute Jacobian wrt local coupling `lc`.
/// @return @ref ModelJacobianResult containing primal `dx` and requested Jacobians.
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


/// @}

}  // namespace tvb::ir::ad
