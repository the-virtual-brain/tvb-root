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

#include "tvb/fit/tvb_adjoint.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "tvb/core/tvb_dual.hpp"
#include "tvb/core/tvb_enums.hpp"
#include "tvb/sim/tvb_compiled_network.hpp"

#include "sim_projection_helpers.hpp"
#include "tvb_adjoint_internal.hpp"

namespace tvb::ir {

namespace {

struct ProjVjpContext {
  const CompiledNetwork &work_net;
  const AdjointConfig &cfg;
  size_t p_idx = 0u;
  const CompiledProjection &p;
  size_t src_i = 0u;
  size_t tgt_i = 0u;
  const CompiledSubnet &src;
  const CompiledSubnet &tgt;

  const float *src_ring = nullptr;
  const float *src_xi = nullptr;
  const float *tgt_x = nullptr;
  double *adj_src_ring = nullptr;
  double *adj_src_xi = nullptr;
  double *adj_tgt_x = nullptr;
  const double *adj_tgt_c = nullptr;

  uint64_t t_abs_cur = 0u;
  uint64_t hm1 = 0u;
  uint32_t k_src = 1u;
  bool stage2 = false;
  bool interp = false;
  bool has_delay_interp = false;
  int n_rows = 0;
  int n_src_ring = 0;
  int nn_tgt = 0;
  int nms = 1;
  int nmt = 1;
  bool roi_rows = false;
  bool src_is_roi = false;
  int cfun_id = -1;
  const float *cfp = nullptr;
  size_t np_spec = 0u;

  bool want_cv = false;
  bool want_len = false;
  bool want_w = false;
  bool want_scale = false;
  bool want_cp = false;

  std::vector<float> &src_xi_roi_buf;
  std::vector<double> &adj_src_xi_roi_buf;
  std::vector<float> &tgt_x_roi_buf;
  std::vector<double> &adj_tgt_x_roi_buf;
  std::vector<double> &roi_adj_buf;
  std::vector<float> &ps_theta_col_buf;
  std::vector<float> &ps_c0_buf;
  std::vector<float> &diag_ps_buf;
  std::vector<uint8_t> &has_self_diag_buf;
  std::vector<double> &adj_ps_c0_buf;
  std::vector<double> &adj_diag_ps_buf;
  std::vector<double> &adj_theta_col_buf;
  std::vector<float> &gthr_buf;
  std::vector<double> &adj_gthr_buf;
  std::vector<double> &adj_cx_buf;
  std::vector<double> &cx_pre_d_buf;
  std::vector<double> &cx_post_d_buf;
  std::vector<double> &xi_tgt_d_buf;
  std::vector<double> &adj_xi_tgt_buf;
  std::vector<double> &v_d_buf;

  std::vector<double> &grad_proj_cv;
  std::vector<std::vector<double>> &grad_proj_lengths;
  std::vector<std::vector<double>> &grad_proj_weights;
  std::vector<double> &grad_coupling_scale;
  std::vector<std::vector<double>> &grad_coupling_params;

  double read_src_val(int src_node, int m, int raw_sv, int hslot,
                      uint32_t d) const {
    if (stage2 && d == 0u) {
      if (src_is_roi) {
        return static_cast<double>(
            src_xi_roi_buf[(static_cast<size_t>(hslot) * n_src_ring +
                            static_cast<size_t>(src_node)) *
                               nms +
                           m]);
      }
      return static_cast<double>(
          src_xi[(static_cast<size_t>(raw_sv) * src.n_nodes +
                  static_cast<size_t>(src_node)) *
                     nms +
                 m]);
    }
    const size_t base =
        ((static_cast<size_t>(hslot) * n_src_ring +
          static_cast<size_t>(src_node)) *
             nms +
         m) *
        static_cast<size_t>(src.H_cap);
    if (interp) {
      const proj_detail::InterpRingSlots sl =
          proj_detail::resolve_ring_slots_interp(k_src, t_abs_cur, hm1, d);
      const double b0 = static_cast<double>(src_ring[base + sl.s0]);
      const double b1 = static_cast<double>(src_ring[base + sl.s1]);
      return b0 + sl.alpha * (b1 - b0);
    }
    const uint32_t slot = proj_detail::resolve_ring_slot_noninterp(
        work_net.profile, stage2, p.is_intra, k_src, t_abs_cur, hm1, d);
    return static_cast<double>(src_ring[base + slot]);
  }

  void push_src_val_adj(int src_node, int m, int raw_sv, int hslot, uint32_t d,
                        double g) const {
    if (g == 0.0) return;
    if (stage2 && d == 0u) {
      if (src_is_roi) {
        adj_src_xi_roi_buf[(static_cast<size_t>(hslot) * n_src_ring +
                            static_cast<size_t>(src_node)) *
                               nms +
                           m] += g;
      } else {
        adj_src_xi[(static_cast<size_t>(raw_sv) * src.n_nodes +
                    static_cast<size_t>(src_node)) *
                       nms +
                   m] += g;
      }
      return;
    }
    const size_t base =
        ((static_cast<size_t>(hslot) * n_src_ring +
          static_cast<size_t>(src_node)) *
             nms +
         m) *
        static_cast<size_t>(src.H_cap);
    if (interp) {
      const proj_detail::InterpRingSlots sl =
          proj_detail::resolve_ring_slots_interp(k_src, t_abs_cur, hm1, d);
      adj_src_ring[base + sl.s0] += (1.0 - sl.alpha) * g;
      adj_src_ring[base + sl.s1] += sl.alpha * g;
      return;
    }
    const uint32_t slot = proj_detail::resolve_ring_slot_noninterp(
        work_net.profile, stage2, p.is_intra, k_src, t_abs_cur, hm1, d);
    adj_src_ring[base + slot] += g;
  }

  double read_src_edge(int src_node, int m, int raw_sv, int hslot, int nz) const {
    if (!has_delay_interp) {
      return read_src_val(
          src_node, m, raw_sv, hslot,
          static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)]));
    }
    return proj_detail::sample_delay_interp_f64(
        p.delay_interp, static_cast<double>(p.lengths[static_cast<size_t>(nz)]),
        static_cast<double>(p.cv), src.dt,
        [&](uint32_t dc) { return read_src_val(src_node, m, raw_sv, hslot, dc); });
  }

  void push_src_edge_adj(int src_node, int m, int raw_sv, int hslot, int nz,
                         double g) const {
    if (g == 0.0) return;
    if (!has_delay_interp) {
      push_src_val_adj(
          src_node, m, raw_sv, hslot,
          static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)]), g);
      return;
    }
    const double tau =
        static_cast<double>(p.lengths[static_cast<size_t>(nz)]) /
        (static_cast<double>(p.cv) * src.dt);
    const proj_detail::DelayTapWeights w =
        proj_detail::compute_delay_tap_weights(p.delay_interp, tau);
    for (int t = 0; t < w.count; ++t) {
      push_src_val_adj(src_node, m, raw_sv, hslot, w.taps[static_cast<size_t>(t)],
                       g * w.weights[static_cast<size_t>(t)]);
    }
    if (want_cv || want_len) {
      double dy_dtau = 0.0;
      if (p.delay_interp == DelayInterp::Linear) {
        const double y0 = read_src_val(src_node, m, raw_sv, hslot, w.taps[0]);
        const double y1 = read_src_val(src_node, m, raw_sv, hslot, w.taps[1]);
        dy_dtau = proj_detail::compute_delay_interp_dtau(
            DelayInterp::Linear, w.a, 0.0, y0, y1, 0.0);
      } else {
        const double ym1 = read_src_val(src_node, m, raw_sv, hslot, w.taps[0]);
        const double y0 = read_src_val(src_node, m, raw_sv, hslot, w.taps[1]);
        const double y1 = read_src_val(src_node, m, raw_sv, hslot, w.taps[2]);
        const double y2 = read_src_val(src_node, m, raw_sv, hslot, w.taps[3]);
        dy_dtau = proj_detail::compute_delay_interp_dtau(
            DelayInterp::CubicHermite, w.a, ym1, y0, y1, y2);
      }
      if (want_cv) {
        grad_proj_cv[p_idx] +=
            g * dy_dtau * (-tau / static_cast<double>(p.cv));
      }
      if (want_len) {
        grad_proj_lengths[p_idx][static_cast<size_t>(nz)] +=
            g * dy_dtau / (static_cast<double>(p.cv) * src.dt);
      }
    }
  }
};

static double recompute_presigmoidal_classic_dynamic(
    const ProjVjpContext &ctx, const CompiledChannel &ch, bool globalT) {
  const int N = ctx.n_rows;
  const int nms = ctx.nms;
  const double H = static_cast<double>(ctx.cfp[0]);
  const double Q = static_cast<double>(ctx.cfp[1]);
  const double G = static_cast<double>(ctx.cfp[2]);
  const double P = static_cast<double>(ctx.cfp[3]);

  if (globalT) {
    ctx.ps_theta_col_buf.assign(static_cast<size_t>(N) * nms, 0.0f);
    for (int j = 0; j < N; ++j) {
      const int i0 = ctx.p.indptr[static_cast<size_t>(j)];
      const int i1 = ctx.p.indptr[static_cast<size_t>(j + 1)];
      for (int nz = i0; nz < i1; ++nz) {
        if (ctx.p.indices[static_cast<size_t>(nz)] == 0) {
          for (int m = 0; m < nms; ++m) {
            ctx.ps_theta_col_buf[static_cast<size_t>(j) * nms + m] =
                static_cast<float>(ctx.read_src_edge(
                    0, m, ch.src_cvars[1], ch.hist_cvar_slots[1], nz));
          }
          break;
        }
      }
    }
  }

  ctx.ps_c0_buf.assign(static_cast<size_t>(N) * nms, 0.0f);
  ctx.diag_ps_buf.assign(static_cast<size_t>(N), 0.0f);
  ctx.has_self_diag_buf.assign(static_cast<size_t>(N), 0u);
  for (int k = 0; k < N; ++k) {
    const double thr0 =
        globalT
            ? static_cast<double>(ctx.ps_theta_col_buf[static_cast<size_t>(k) * nms])
            : 0.0;
    ctx.diag_ps_buf[static_cast<size_t>(k)] =
        static_cast<float>(H * (Q + std::tanh(G * (0.0 - thr0))));
  }

  for (int i = 0; i < N; ++i) {
    const int i0 = ctx.p.indptr[static_cast<size_t>(i)];
    const int i1 = ctx.p.indptr[static_cast<size_t>(i + 1)];
    for (int nz = i0; nz < i1; ++nz) {
      const int j = ctx.p.indices[static_cast<size_t>(nz)];
      const double w = static_cast<double>(ctx.p.weights[static_cast<size_t>(nz)]);
      for (int m = 0; m < nms; ++m) {
        const double x0 = ctx.read_src_edge(j, m, ch.src_cvars[0],
                                            ch.hist_cvar_slots[0], nz);
        const double thr =
            globalT
                ? static_cast<double>(
                      ctx.ps_theta_col_buf[static_cast<size_t>(j) * nms + m])
                : ctx.read_src_edge(j, m, ch.src_cvars[1],
                                    ch.hist_cvar_slots[1], nz);
        const float a_ij =
            static_cast<float>(H * (Q + std::tanh(G * (P * x0 - thr))));
        ctx.ps_c0_buf[static_cast<size_t>(j) * nms + m] +=
            static_cast<float>(w * a_ij);
        if (i == j && m == 0) {
          ctx.diag_ps_buf[static_cast<size_t>(i)] = a_ij;
          ctx.has_self_diag_buf[static_cast<size_t>(i)] = 1u;
        }
      }
    }
  }

  double mean_diag = 0.0;
  if (globalT && N > 0) {
    for (int k = 0; k < N; ++k) mean_diag += ctx.diag_ps_buf[k];
    mean_diag /= static_cast<double>(N);
  }
  return mean_diag;
}

static void backprop_presigmoidal_classic_outputs(
    const ProjVjpContext &ctx, const CompiledChannel &ch, const double *adj_out,
    bool globalT, double c_scale, double mean_diag) {
  const int N = ctx.n_rows;
  const int nms = ctx.nms;
  const int nmt = ctx.nmt;
  const int nn_tgt = ctx.nn_tgt;

  ctx.adj_ps_c0_buf.assign(static_cast<size_t>(N) * nms, 0.0);
  ctx.adj_diag_ps_buf.assign(static_cast<size_t>(N), 0.0);
  ctx.adj_theta_col_buf.assign(static_cast<size_t>(N) * nms, 0.0);

  const double *row_adj = adj_out;
  if (ctx.roi_rows) {
    ctx.roi_adj_buf.assign(static_cast<size_t>(N) * nmt, 0.0);
    for (int v = 0; v < nn_tgt; ++v) {
      const int r = ctx.tgt.region_mapping[static_cast<size_t>(v)];
      for (int mt = 0; mt < nmt; ++mt) {
        ctx.roi_adj_buf[static_cast<size_t>(r) * nmt + mt] +=
            adj_out[static_cast<size_t>(v) * nmt + mt];
      }
    }
    row_adj = ctx.roi_adj_buf.data();
  }

  for (int r = 0; r < N; ++r) {
    for (int mt = 0; mt < nmt; ++mt) {
      const double g = row_adj[static_cast<size_t>(r) * nmt + mt];
      if (g == 0.0) continue;
      double sum_m = 0.0;
      for (int m = 0; m < nms; ++m) {
        const double mm = static_cast<double>(
            ctx.p.mode_map[static_cast<size_t>(m) * nmt + mt]);
        ctx.adj_ps_c0_buf[static_cast<size_t>(r) * nms + m] +=
            g * c_scale * mm;
        sum_m += ctx.ps_c0_buf[static_cast<size_t>(r) * nms + m] * mm;
      }
      if (ctx.want_scale) {
        ctx.grad_coupling_scale[ctx.p_idx] +=
            g * static_cast<double>(ch.target_scale) * sum_m;
      }
    }
  }

  if (ctx.tgt.n_cvar >= 2 && ch.tgt_cvar == 0) {
    const double *adj_c1 = ctx.adj_tgt_c + static_cast<size_t>(nn_tgt) * nmt;
    double total_c1_g = 0.0;
    const int limit = ctx.roi_rows ? nn_tgt : N;
    for (int idx = 0; idx < limit; ++idx) {
      const int r =
          ctx.roi_rows ? ctx.tgt.region_mapping[static_cast<size_t>(idx)] : idx;
      for (int mt = 0; mt < nmt; ++mt) {
        const double g = adj_c1[static_cast<size_t>(idx) * nmt + mt];
        if (g == 0.0) continue;
        if (globalT) {
          total_c1_g += g;
        } else {
          ctx.adj_diag_ps_buf[static_cast<size_t>(r)] += g * c_scale;
          if (ctx.want_scale) {
            ctx.grad_coupling_scale[ctx.p_idx] +=
                g * static_cast<double>(ch.target_scale) *
                static_cast<double>(ctx.diag_ps_buf[static_cast<size_t>(r)]);
          }
        }
      }
    }
    if (globalT && N > 0 && total_c1_g != 0.0) {
      const double per_k = total_c1_g * c_scale / static_cast<double>(N);
      for (int k = 0; k < N; ++k) {
        ctx.adj_diag_ps_buf[static_cast<size_t>(k)] += per_k;
      }
      if (ctx.want_scale) {
        ctx.grad_coupling_scale[ctx.p_idx] +=
            total_c1_g * static_cast<double>(ch.target_scale) * mean_diag;
      }
    }
  }
}

static void backprop_presigmoidal_classic_edges(const ProjVjpContext &ctx,
                                                const CompiledChannel &ch,
                                                bool globalT) {
  const int N = ctx.n_rows;
  const int nms = ctx.nms;
  const double H = static_cast<double>(ctx.cfp[0]);
  const double Q = static_cast<double>(ctx.cfp[1]);
  const double G = static_cast<double>(ctx.cfp[2]);
  const double P = static_cast<double>(ctx.cfp[3]);

  // Backprop diag_a default entries (where !has_self_diag[k])
  for (int k = 0; k < N; ++k) {
    if (ctx.has_self_diag_buf[static_cast<size_t>(k)]) continue;
    const double ga = ctx.adj_diag_ps_buf[static_cast<size_t>(k)];
    if (ga == 0.0) continue;
    const double thr0 =
        globalT
            ? static_cast<double>(ctx.ps_theta_col_buf[static_cast<size_t>(k) * nms])
            : 0.0;
    const double th = std::tanh(G * (0.0 - thr0));
    const double sech2 = 1.0 - th * th;
    if (globalT) {
      ctx.adj_theta_col_buf[static_cast<size_t>(k) * nms] += ga * H * sech2 * (-G);
    }
    if (ctx.want_cp) {
      if (ctx.np_spec > 0u) ctx.grad_coupling_params[ctx.p_idx][0] += ga * (Q + th);
      if (ctx.np_spec > 1u) ctx.grad_coupling_params[ctx.p_idx][1] += ga * H;
      if (ctx.np_spec > 2u) {
        ctx.grad_coupling_params[ctx.p_idx][2] += ga * H * sech2 * (-thr0);
      }
    }
  }

  // Backprop edge contributions a_ij
  for (int i = 0; i < N; ++i) {
    const int i0 = ctx.p.indptr[static_cast<size_t>(i)];
    const int i1 = ctx.p.indptr[static_cast<size_t>(i + 1)];
    for (int nz = i0; nz < i1; ++nz) {
      const int j = ctx.p.indices[static_cast<size_t>(nz)];
      const double w = static_cast<double>(ctx.p.weights[static_cast<size_t>(nz)]);
      for (int m = 0; m < nms; ++m) {
        const double gc = ctx.adj_ps_c0_buf[static_cast<size_t>(j) * nms + m];
        const double gd =
            (i == j && m == 0) ? ctx.adj_diag_ps_buf[static_cast<size_t>(i)] : 0.0;
        const double g_a = w * gc + gd;
        if (g_a == 0.0 && (!ctx.want_w || gc == 0.0)) continue;
        const double x0 = ctx.read_src_edge(j, m, ch.src_cvars[0],
                                            ch.hist_cvar_slots[0], nz);
        const double thr =
            globalT
                ? static_cast<double>(
                      ctx.ps_theta_col_buf[static_cast<size_t>(j) * nms + m])
                : ctx.read_src_edge(j, m, ch.src_cvars[1],
                                    ch.hist_cvar_slots[1], nz);
        const double th = std::tanh(G * (P * x0 - thr));
        const double sech2 = 1.0 - th * th;
        const double a_ij = H * (Q + th);
        if (ctx.want_w && gc != 0.0) {
          ctx.grad_proj_weights[ctx.p_idx][static_cast<size_t>(nz)] += gc * a_ij;
        }
        if (g_a != 0.0) {
          ctx.push_src_edge_adj(j, m, ch.src_cvars[0], ch.hist_cvar_slots[0], nz,
                                g_a * H * sech2 * G * P);
          if (globalT) {
            ctx.adj_theta_col_buf[static_cast<size_t>(j) * nms + m] +=
                g_a * H * sech2 * (-G);
          } else {
            ctx.push_src_edge_adj(j, m, ch.src_cvars[1], ch.hist_cvar_slots[1],
                                  nz, g_a * H * sech2 * (-G));
          }
          if (ctx.want_cp) {
            if (ctx.np_spec > 0u) ctx.grad_coupling_params[ctx.p_idx][0] += g_a * (Q + th);
            if (ctx.np_spec > 1u) ctx.grad_coupling_params[ctx.p_idx][1] += g_a * H;
            if (ctx.np_spec > 2u) {
              ctx.grad_coupling_params[ctx.p_idx][2] +=
                  g_a * H * sech2 * (P * x0 - thr);
            }
            if (ctx.np_spec > 3u) {
              ctx.grad_coupling_params[ctx.p_idx][3] += g_a * H * sech2 * (G * x0);
            }
          }
        }
      }
    }
  }

  if (globalT) {
    for (int j = 0; j < N; ++j) {
      const int i0 = ctx.p.indptr[static_cast<size_t>(j)];
      const int i1 = ctx.p.indptr[static_cast<size_t>(j + 1)];
      for (int nz = i0; nz < i1; ++nz) {
        if (ctx.p.indices[static_cast<size_t>(nz)] == 0) {
          for (int m = 0; m < nms; ++m) {
            ctx.push_src_edge_adj(
                0, m, ch.src_cvars[1], ch.hist_cvar_slots[1], nz,
                ctx.adj_theta_col_buf[static_cast<size_t>(j) * nms + m]);
          }
          break;
        }
      }
    }
  }
}

static void apply_presigmoidal_classic_dynamic_vjp(
    const ProjVjpContext &ctx, const CompiledChannel &ch,
    const double *adj_out) {
  const bool globalT = (ctx.cfp[5] != 0.0f);
  const double c_scale =
      static_cast<double>(ctx.p.scale) * static_cast<double>(ch.target_scale);
  const double mean_diag =
      recompute_presigmoidal_classic_dynamic(ctx, ch, globalT);
  backprop_presigmoidal_classic_outputs(ctx, ch, adj_out, globalT, c_scale,
                                        mean_diag);
  backprop_presigmoidal_classic_edges(ctx, ch, globalT);
}

static void recompute_row_cx_pre_f64(const ProjVjpContext &ctx,
                                     const CompiledChannel &ch, int row,
                                     bool any_gT) {
  const size_t n_scv = ch.src_cvars.size();
  std::fill(ctx.cx_pre_d_buf.begin(), ctx.cx_pre_d_buf.end(), 0.0);
  const int i0 = ctx.p.indptr[static_cast<size_t>(row)];
  const int i1 = ctx.p.indptr[static_cast<size_t>(row + 1)];
  for (int nz = i0; nz < i1; ++nz) {
    const int src_node = ctx.p.indices[static_cast<size_t>(nz)];
    const double wgt = static_cast<double>(ctx.p.weights[static_cast<size_t>(nz)]);
    for (int m = 0; m < ctx.nms; ++m) {
      std::fill(ctx.v_d_buf.begin(), ctx.v_d_buf.end(), 0.0);
      for (size_t cv = 0; cv < n_scv; ++cv) {
        ctx.v_d_buf[cv] = ctx.read_src_edge(src_node, m, ch.src_cvars[cv],
                                            ch.hist_cvar_slots[cv], nz);
      }
      if (ctx.p.has_pre) {
        if (any_gT) ctx.v_d_buf[1] = static_cast<double>(ctx.gthr_buf[m]);
        std::array<double, 8> p_d{};
        for (size_t k = 0; k < 8u && k < ctx.p.coupling_params.size(); ++k) {
          p_d[k] = static_cast<double>(ctx.cfp[k]);
        }
        const int xi_m = (m < ctx.nmt) ? m : 0;
        double xi_scalar = ctx.xi_tgt_d_buf[xi_m];
        ad_detail::cfun_pre_ad<double>(ctx.cfun_id, ctx.v_d_buf.data(),
                                       p_d.data(), &xi_scalar);
        ctx.cx_pre_d_buf[m] += wgt * ctx.v_d_buf[0];
      } else {
        double acc = 0.0;
        for (size_t cv = 0; cv < n_scv; ++cv) acc += ctx.v_d_buf[cv];
        ctx.cx_pre_d_buf[m] += wgt * acc;
      }
    }
  }
}

static void backprop_row_cfun_post(const ProjVjpContext &ctx,
                                   const CompiledChannel &ch, int row,
                                   const double *adj_out, double c_scale) {
  using D8 = ad::Dual<double, 8>;
  std::fill(ctx.adj_cx_buf.begin(), ctx.adj_cx_buf.end(), 0.0);
  std::fill(ctx.cx_post_d_buf.begin(), ctx.cx_post_d_buf.end(), 0.0);
  for (int m = 0; m < ctx.nms; ++m) {
    D8 cx_ad(ctx.cx_pre_d_buf[m]);
    cx_ad.dot[0] = 1.0;
    std::array<D8, 8> p_ad{};
    for (size_t k = 0; k < 7u && k < ctx.p.coupling_params.size(); ++k) {
      p_ad[k] = D8(static_cast<double>(ctx.cfp[k]));
      p_ad[k].dot[1u + k] = 1.0;
    }
    if (ctx.p.coupling_params.size() > 7u) {
      p_ad[7] = D8(static_cast<double>(ctx.cfp[7]));
    }
    ad_detail::cfun_post_ad<D8>(ctx.cfun_id, cx_ad, p_ad.data());
    ctx.cx_post_d_buf[m] = cx_ad.val;

    double adj_post_m = 0.0;
    for (int mt = 0; mt < ctx.nmt; ++mt) {
      const double g =
          ctx.roi_rows ? ctx.roi_adj_buf[static_cast<size_t>(row) * ctx.nmt + mt]
                       : adj_out[static_cast<size_t>(row) * ctx.nmt + mt];
      const double mm = static_cast<double>(
          ctx.p.mode_map[static_cast<size_t>(m) * ctx.nmt + mt]);
      adj_post_m += g * c_scale * mm;
    }
    ctx.adj_cx_buf[m] = adj_post_m * cx_ad.dot[0];
    if (ctx.want_cp) {
      for (size_t k = 0; k < ctx.np_spec && k < 7u; ++k) {
        ctx.grad_coupling_params[ctx.p_idx][k] += adj_post_m * cx_ad.dot[1u + k];
      }
    }
  }
  if (ctx.want_scale) {
    for (int mt = 0; mt < ctx.nmt; ++mt) {
      const double g =
          ctx.roi_rows ? ctx.roi_adj_buf[static_cast<size_t>(row) * ctx.nmt + mt]
                       : adj_out[static_cast<size_t>(row) * ctx.nmt + mt];
      double acc = 0.0;
      for (int m = 0; m < ctx.nms; ++m) {
        acc += ctx.cx_post_d_buf[m] *
               static_cast<double>(
                   ctx.p.mode_map[static_cast<size_t>(m) * ctx.nmt + mt]);
      }
      ctx.grad_coupling_scale[ctx.p_idx] +=
          g * static_cast<double>(ch.target_scale) * acc;
    }
  }
}

static void backprop_row_edges(const ProjVjpContext &ctx,
                               const CompiledChannel &ch, int row,
                               bool any_gT) {
  using D8 = ad::Dual<double, 8>;
  const size_t n_scv = ch.src_cvars.size();
  const int i0 = ctx.p.indptr[static_cast<size_t>(row)];
  const int i1 = ctx.p.indptr[static_cast<size_t>(row + 1)];
  std::fill(ctx.adj_xi_tgt_buf.begin(), ctx.adj_xi_tgt_buf.end(), 0.0);

  for (int nz = i0; nz < i1; ++nz) {
    const int src_node = ctx.p.indices[static_cast<size_t>(nz)];
    const double wgt = static_cast<double>(ctx.p.weights[static_cast<size_t>(nz)]);
    for (int m = 0; m < ctx.nms; ++m) {
      const double adj_c = ctx.adj_cx_buf[m];
      if (adj_c == 0.0) continue;
      std::fill(ctx.v_d_buf.begin(), ctx.v_d_buf.end(), 0.0);
      for (size_t cv = 0; cv < n_scv; ++cv) {
        ctx.v_d_buf[cv] = ctx.read_src_edge(src_node, m, ch.src_cvars[cv],
                                            ch.hist_cvar_slots[cv], nz);
      }
      if (ctx.p.has_pre) {
        if (any_gT) ctx.v_d_buf[1] = static_cast<double>(ctx.gthr_buf[m]);
        const int xi_m = (m < ctx.nmt) ? m : 0;
        {
          std::array<D8, 2> v_ad{D8(ctx.v_d_buf[0]), D8(ctx.v_d_buf[1])};
          v_ad[0].dot[0] = 1.0;
          v_ad[1].dot[1] = 1.0;
          D8 xi_ad(ctx.xi_tgt_d_buf[xi_m]);
          xi_ad.dot[2] = 1.0;
          std::array<D8, 8> p_ad{};
          for (size_t k = 0; k < 8u && k < ctx.p.coupling_params.size(); ++k) {
            p_ad[k] = D8(static_cast<double>(ctx.cfp[k]));
          }
          ad_detail::cfun_pre_ad<D8>(ctx.cfun_id, v_ad.data(), p_ad.data(),
                                     &xi_ad);
          if (ctx.want_w) {
            ctx.grad_proj_weights[ctx.p_idx][static_cast<size_t>(nz)] +=
                adj_c * v_ad[0].val;
          }
          const double g_pre = adj_c * wgt;
          if (n_scv >= 1u) {
            ctx.push_src_edge_adj(src_node, m, ch.src_cvars[0],
                                  ch.hist_cvar_slots[0], nz,
                                  g_pre * v_ad[0].dot[0]);
          }
          if (any_gT) {
            ctx.adj_gthr_buf[m] += g_pre * v_ad[0].dot[1];
          } else if (n_scv >= 2u) {
            ctx.push_src_edge_adj(src_node, m, ch.src_cvars[1],
                                  ch.hist_cvar_slots[1], nz,
                                  g_pre * v_ad[0].dot[1]);
          }
          ctx.adj_xi_tgt_buf[xi_m] += g_pre * v_ad[0].dot[2];
        }
        if (ctx.want_cp) {
          std::array<D8, 2> v_ad{D8(ctx.v_d_buf[0]), D8(ctx.v_d_buf[1])};
          D8 xi_ad(ctx.xi_tgt_d_buf[xi_m]);
          std::array<D8, 8> p_ad{};
          for (size_t k = 0; k < 8u && k < ctx.p.coupling_params.size(); ++k) {
            p_ad[k] = D8(static_cast<double>(ctx.cfp[k]));
            p_ad[k].dot[k] = 1.0;
          }
          ad_detail::cfun_pre_ad<D8>(ctx.cfun_id, v_ad.data(), p_ad.data(),
                                     &xi_ad);
          const double g_pre = adj_c * wgt;
          for (size_t k = 0; k < ctx.np_spec && k < 8u; ++k) {
            ctx.grad_coupling_params[ctx.p_idx][k] += g_pre * v_ad[0].dot[k];
          }
        }
      } else {
        double sum_v = 0.0;
        for (size_t cv = 0; cv < n_scv; ++cv) sum_v += ctx.v_d_buf[cv];
        if (ctx.want_w) {
          ctx.grad_proj_weights[ctx.p_idx][static_cast<size_t>(nz)] +=
              adj_c * sum_v;
        }
        const double g_edge = adj_c * wgt;
        for (size_t cv = 0; cv < n_scv; ++cv) {
          ctx.push_src_edge_adj(src_node, m, ch.src_cvars[cv],
                                ch.hist_cvar_slots[cv], nz, g_edge);
        }
      }
    }
  }
}

static void apply_standard_channel_vjp(
    const ProjVjpContext &ctx, const CompiledChannel &ch,
    const double *adj_out,
    const std::function<void(size_t, const float *, int, float *)> &pool_fn,
    const std::function<void(const CompiledSubnet &, const double *, double *)>
        &scatter_roi_fn) {
  const size_t n_scv = ch.src_cvars.size();
  const bool is_ps_mosaic_dyn =
      (ctx.p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic);
  const bool any_gT =
      is_ps_mosaic_dyn && (ctx.cfp[5] != 0.0f) && (n_scv >= 2u);
  const int nnz_total = ctx.p.indptr.empty() ? 0 : ctx.p.indptr.back();
  ctx.adj_gthr_buf.assign(static_cast<size_t>(ctx.nms), 0.0);
  if (any_gT) {
    ctx.gthr_buf.assign(static_cast<size_t>(ctx.nms), 0.0f);
    if (nnz_total > 0) {
      for (int nz = 0; nz < nnz_total; ++nz) {
        const int src_node = ctx.p.indices[static_cast<size_t>(nz)];
        for (int m = 0; m < ctx.nms; ++m) {
          ctx.gthr_buf[m] += static_cast<float>(ctx.read_src_edge(
              src_node, m, ch.src_cvars[1], ch.hist_cvar_slots[1], nz));
        }
      }
      const float inv = 1.0f / static_cast<float>(nnz_total);
      for (int m = 0; m < ctx.nms; ++m) ctx.gthr_buf[m] *= inv;
    }
  }

  const int tgt_hist_slot = proj_detail::resolve_tgt_hist_slot(
      ctx.p, ctx.src, ch, ctx.work_net.profile, ctx.stage2);
  const bool use_hist_xi = (tgt_hist_slot >= 0);
  const bool tgt_state_is_roi =
      (ctx.p.has_pre && !use_hist_xi &&
       ctx.p.tgt_state_space == SpaceKind::RoiPooled);
  if (tgt_state_is_roi) {
    ctx.tgt_x_roi_buf.resize(static_cast<size_t>(ctx.tgt.n_rois) * ctx.nmt);
    pool_fn(ctx.tgt_i, ctx.tgt_x, ch.tgt_state_cvar, ctx.tgt_x_roi_buf.data());
    ctx.adj_tgt_x_roi_buf.assign(static_cast<size_t>(ctx.tgt.n_rois) * ctx.nmt,
                                 0.0);
  }

  if (ctx.roi_rows) {
    ctx.roi_adj_buf.assign(static_cast<size_t>(ctx.n_rows) * ctx.nmt, 0.0);
    for (int v = 0; v < ctx.nn_tgt; ++v) {
      const int r = ctx.tgt.region_mapping[static_cast<size_t>(v)];
      for (int mt = 0; mt < ctx.nmt; ++mt) {
        ctx.roi_adj_buf[static_cast<size_t>(r) * ctx.nmt + mt] +=
            adj_out[static_cast<size_t>(v) * ctx.nmt + mt];
      }
    }
  }

  const double c_scale =
      static_cast<double>(ctx.p.scale) * static_cast<double>(ch.target_scale);
  ctx.adj_cx_buf.assign(static_cast<size_t>(ctx.nms), 0.0);
  ctx.cx_pre_d_buf.assign(static_cast<size_t>(ctx.nms), 0.0);
  ctx.cx_post_d_buf.assign(static_cast<size_t>(ctx.nms), 0.0);
  ctx.xi_tgt_d_buf.assign(static_cast<size_t>(ctx.nmt), 0.0);
  ctx.adj_xi_tgt_buf.assign(static_cast<size_t>(ctx.nmt), 0.0);
  ctx.v_d_buf.assign(std::max<size_t>(n_scv, 2u), 0.0);

  for (int j = 0; j < ctx.n_rows; ++j) {
    bool row_nonzero = false;
    for (int mt = 0; mt < ctx.nmt; ++mt) {
      const double g =
          ctx.roi_rows ? ctx.roi_adj_buf[static_cast<size_t>(j) * ctx.nmt + mt]
                       : adj_out[static_cast<size_t>(j) * ctx.nmt + mt];
      if (g != 0.0) {
        row_nonzero = true;
        break;
      }
    }
    if (!row_nonzero) continue;

    if (ctx.p.has_pre) {
      for (int m = 0; m < ctx.nmt; ++m) {
        if (use_hist_xi) {
          ctx.xi_tgt_d_buf[m] =
              ctx.read_src_val(j, m, ch.tgt_state_cvar, tgt_hist_slot, 0u);
        } else if (tgt_state_is_roi) {
          ctx.xi_tgt_d_buf[m] =
              static_cast<double>(ctx.tgt_x_roi_buf[static_cast<size_t>(j) *
                                                        ctx.nmt +
                                                    m]);
        } else {
          ctx.xi_tgt_d_buf[m] = static_cast<double>(
              ctx.tgt_x[(static_cast<size_t>(ch.tgt_state_cvar) * ctx.nn_tgt +
                         static_cast<size_t>(j)) *
                            ctx.nmt +
                        m]);
        }
      }
    }

    recompute_row_cx_pre_f64(ctx, ch, j, any_gT);
    backprop_row_cfun_post(ctx, ch, j, adj_out, c_scale);
    backprop_row_edges(ctx, ch, j, any_gT);

    if (ctx.p.has_pre) {
      for (int m = 0; m < ctx.nmt; ++m) {
        const double g = ctx.adj_xi_tgt_buf[m];
        if (g == 0.0) continue;
        if (use_hist_xi) {
          ctx.push_src_val_adj(j, m, ch.tgt_state_cvar, tgt_hist_slot, 0u, g);
        } else if (tgt_state_is_roi) {
          ctx.adj_tgt_x_roi_buf[static_cast<size_t>(j) * ctx.nmt + m] += g;
        } else {
          ctx.adj_tgt_x[(static_cast<size_t>(ch.tgt_state_cvar) * ctx.nn_tgt +
                         static_cast<size_t>(j)) *
                            ctx.nmt +
                        m] += g;
        }
      }
    }
  }

  if (any_gT && nnz_total > 0) {
    const double inv = 1.0 / static_cast<double>(nnz_total);
    for (int nz = 0; nz < nnz_total; ++nz) {
      const int src_node = ctx.p.indices[static_cast<size_t>(nz)];
      for (int m = 0; m < ctx.nms; ++m) {
        if (ctx.adj_gthr_buf[m] == 0.0) continue;
        ctx.push_src_edge_adj(src_node, m, ch.src_cvars[1],
                              ch.hist_cvar_slots[1], nz,
                              ctx.adj_gthr_buf[m] * inv);
      }
    }
  }

  if (tgt_state_is_roi) {
    scatter_roi_fn(
        ctx.tgt, ctx.adj_tgt_x_roi_buf.data(),
        ctx.adj_tgt_x +
            static_cast<size_t>(ch.tgt_state_cvar) * ctx.nn_tgt * ctx.nmt);
  }
}

}  // namespace

void AdjointRunner::apply_projection(
    const CompiledProjection &p, uint64_t t_abs_cur, bool stage2,
    std::vector<std::vector<float>> *dst_coupling) {
  proj_detail::ScalarProjectionScratch scratch{
      &roi_acc_buf_,
      &src_xi_roi_buf_,
      &tgt_x_roi_buf_,
      &roi_c_buf_,
      &ps_theta_col_buf_,
      &ps_c0_buf_,
      &gthr_buf_,
      &xi_tgt_buf_,
      &cx_buf_,
      &cx_comp_buf_,
      &v_buf_,
      &diag_ps_buf_,
  };
  proj_detail::apply_scalar_projection(
      work_net_, p, t_abs_cur, stage2, hist_rings_, xi_, states_,
      dst_coupling != nullptr ? *dst_coupling : coupling_, scratch,
      /*allow_kahan_csr=*/true);
}

void AdjointRunner::apply_projection_vjp(
    size_t p_idx, const CompiledProjection &p, uint64_t t_abs_cur, bool stage2,
    const std::vector<std::vector<double>> &adj_c_src,
    std::vector<std::vector<double>> &adj_tgt_x_dst) {
  const size_t src_i = static_cast<size_t>(p.src_subnet);
  const size_t tgt_i = static_cast<size_t>(p.tgt_subnet);
  const CompiledSubnet &src = work_net_.subnets[src_i];
  const CompiledSubnet &tgt = work_net_.subnets[tgt_i];
  const bool has_delay_interp =
      (p.delay_interp != DelayInterp::Nearest && !p.lengths.empty() &&
       p.cv > 0.0f && src.dt > 0.0);
  const bool src_is_roi = (src.hist_space == SpaceKind::RoiPooled);
  const int n_src_ring = src.hist_n_nodes;
  const int nms = src.n_modes;

  if (stage2 && src_is_roi && !src.hist_cvars.empty()) {
    const size_t roi_modes =
        static_cast<size_t>(n_src_ring) * static_cast<size_t>(nms);
    src_xi_roi_buf_.resize(src.hist_cvars.size() * roi_modes);
    adj_src_xi_roi_buf_.assign(src.hist_cvars.size() * roi_modes, 0.0);
    for (size_t c = 0; c < src.hist_cvars.size(); ++c) {
      pool_svar_to_roi(src_i, xi_[src_i].data(), src.hist_cvars[c],
                       src_xi_roi_buf_.data() + c * roi_modes);
    }
  }

  const size_t np_spec = p.n_coupling_params_spec;
  const ProjVjpContext ctx{
      work_net_,
      cfg_,
      p_idx,
      p,
      src_i,
      tgt_i,
      src,
      tgt,
      hist_rings_[src_i].data(),
      xi_[src_i].data(),
      stage2 ? xi_[tgt_i].data() : states_[tgt_i].data(),
      adj_hist_rings_[src_i].data(),
      adj_xi_[src_i].data(),
      adj_tgt_x_dst[tgt_i].data(),
      adj_c_src[tgt_i].data(),
      t_abs_cur,
      static_cast<uint64_t>(src.H_cap - 1u),
      src.K,
      stage2,
      (!stage2) && (src.K > 1u) && (!p.is_intra),
      has_delay_interp,
      p.n_csr_rows,
      n_src_ring,
      tgt.n_nodes,
      nms,
      tgt.n_modes,
      (p.csr_row_space == SpaceKind::RoiPooled),
      src_is_roi,
      static_cast<int>(p.coupling_kind),
      p.coupling_params.data(),
      np_spec,
      cfg_.want_grad_proj_cv && has_delay_interp,
      cfg_.want_grad_proj_lengths && has_delay_interp &&
          !grad_proj_lengths_[p_idx].empty(),
      cfg_.want_grad_proj_weights && !grad_proj_weights_[p_idx].empty(),
      cfg_.want_grad_coupling_scale,
      cfg_.want_grad_coupling_params && np_spec > 0u,
      src_xi_roi_buf_,
      adj_src_xi_roi_buf_,
      tgt_x_roi_buf_,
      adj_tgt_x_roi_buf_,
      roi_adj_buf_,
      ps_theta_col_buf_,
      ps_c0_buf_,
      diag_ps_buf_,
      has_self_diag_buf_,
      adj_ps_c0_buf_,
      adj_diag_ps_buf_,
      adj_theta_col_buf_,
      gthr_buf_,
      adj_gthr_buf_,
      adj_cx_buf_,
      cx_pre_d_buf_,
      cx_post_d_buf_,
      xi_tgt_d_buf_,
      adj_xi_tgt_buf_,
      v_d_buf_,
      grad_proj_cv_,
      grad_proj_lengths_,
      grad_proj_weights_,
      grad_coupling_scale_,
      grad_coupling_params_,
  };

  auto pool_fn = [this](size_t s_idx, const float *x_ptr, int sv, float *out) {
    pool_svar_to_roi(s_idx, x_ptr, sv, out);
  };
  auto scatter_fn = [this](const CompiledSubnet &sn, const double *adj_roi,
                           double *adj_plane) {
    scatter_roi_adj_to_svar(sn, adj_roi, adj_plane);
  };

  for (size_t ch_idx = p.channels.size(); ch_idx-- > 0;) {
    const CompiledChannel &ch = p.channels[ch_idx];
    const double *adj_out =
        ctx.adj_tgt_c +
        static_cast<size_t>(ch.tgt_cvar) * ctx.nn_tgt * ctx.nmt;
    if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
      apply_presigmoidal_classic_dynamic_vjp(ctx, ch, adj_out);
    } else {
      apply_standard_channel_vjp(ctx, ch, adj_out, pool_fn, scatter_fn);
    }
  }

  if (stage2 && src_is_roi && !src.hist_cvars.empty()) {
    const size_t roi_modes =
        static_cast<size_t>(n_src_ring) * static_cast<size_t>(nms);
    const size_t src_nm =
        static_cast<size_t>(src.n_nodes) * static_cast<size_t>(nms);
    for (size_t c = 0; c < src.hist_cvars.size(); ++c) {
      const int sv = src.hist_cvars[c];
      scatter_roi_adj_to_svar(
          src, adj_src_xi_roi_buf_.data() + c * roi_modes,
          adj_xi_[src_i].data() + static_cast<size_t>(sv) * src_nm);
    }
  }
}

}  // namespace tvb::ir
