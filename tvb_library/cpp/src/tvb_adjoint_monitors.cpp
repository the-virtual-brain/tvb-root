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
#include <cstddef>
#include <cstdint>
#include <functional>
#include <variant>
#include <vector>

#include "tvb/core/tvb_dual.hpp"
#include "tvb/core/tvb_enums.hpp"
#include "tvb/models/tvb_equations.hpp"
#include "tvb/sim/tvb_compiled_network.hpp"
#include "tvb/sim/tvb_monitor_ad.hpp"
#include "tvb/sim/tvb_monitor_engines.hpp"
#include "tvb/sim/tvb_monitor_plan.hpp"

namespace tvb::ir {

namespace {

using ScatterSampleVjpFn =
    std::function<void(const CompiledMonitor &, const double *)>;
using ObserveSampleFn =
    std::function<void(const CompiledMonitor &, std::vector<float> &)>;

static void step_point_monitor_backward(
    size_t mi, const CompiledMonitor &cm, int emit_idx, bool has_cotan,
    size_t s_elems, const std::vector<std::vector<float>> &monitor_cotangents,
    std::vector<double> &adj_mon_sample_buf,
    const ScatterSampleVjpFn &scatter_vjp) {
  if (emit_idx < 0 || !has_cotan) return;
  adj_mon_sample_buf.resize(s_elems);
  const float *src =
      monitor_cotangents[mi].data() + static_cast<size_t>(emit_idx) * s_elems;
  for (size_t k = 0; k < s_elems; ++k) {
    adj_mon_sample_buf[k] = static_cast<double>(src[k]);
  }
  scatter_vjp(cm, adj_mon_sample_buf.data());
}

static void step_window_avg_monitor_backward(
    size_t mi, const CompiledMonitor &cm,
    const mon_ad::MonitorStepRecord &mrec, bool has_cotan, size_t s_elems,
    const std::vector<std::vector<float>> &monitor_cotangents,
    mon_ad::MonitorAdjointState &mad, std::vector<double> &adj_mon_sample_buf,
    const ScatterSampleVjpFn &scatter_vjp) {
  const int istep = std::max(1, cm.istep);
  const double inv = 1.0 / static_cast<double>(istep);
  const int emit_idx = mrec.emit_idx;

  if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
    const uint64_t rem = mrec.m_step_after % static_cast<uint64_t>(istep);
    const size_t slot =
        (rem == 0u) ? static_cast<size_t>(istep - 1)
                    : static_cast<size_t>(rem - 1u);
    if (emit_idx >= 0 && has_cotan) {
      const float *src = monitor_cotangents[mi].data() +
                         static_cast<size_t>(emit_idx) * s_elems;
      for (int r = 0; r < istep; ++r) {
        double *row =
            mad.adj_classic_stock.data() + static_cast<size_t>(r) * s_elems;
        for (size_t k = 0; k < s_elems; ++k) {
          row[k] += static_cast<double>(src[k]) * inv;
        }
      }
    }
    double *slot_row = mad.adj_classic_stock.data() + slot * s_elems;
    adj_mon_sample_buf.assign(slot_row, slot_row + s_elems);
    std::fill_n(slot_row, s_elems, 0.0);
    scatter_vjp(cm, adj_mon_sample_buf.data());
  } else {
    const bool closed_window = ((mrec.pre_count + 1) == istep);
    if (closed_window) {
      if (emit_idx >= 0 && has_cotan) {
        const float *src = monitor_cotangents[mi].data() +
                           static_cast<size_t>(emit_idx) * s_elems;
        for (size_t k = 0; k < s_elems; ++k) {
          mad.adj_win_accum[k] = static_cast<double>(src[k]) * inv;
        }
      } else {
        std::fill(mad.adj_win_accum.begin(), mad.adj_win_accum.end(), 0.0);
      }
    }
    scatter_vjp(cm, mad.adj_win_accum.data());
  }
}

static void step_bold_monitor_backward(
    size_t mi, const CompiledMonitor &cm,
    const mon_ad::MonitorStepRecord &mrec, bool has_cotan, size_t s_elems,
    const std::vector<std::vector<float>> &monitor_cotangents,
    bool want_grad_monitor_params, MonitorEngine &eng,
    mon_ad::MonitorAdjointState &mad, std::vector<double> &grad_hrf,
    std::vector<double> &adj_mon_sample_buf,
    const ScatterSampleVjpFn &scatter_vjp) {
  auto *hb = std::get_if<HrfBoldMon>(&eng);
  const int ii = std::max(1, cm.interim_istep);
  const int S = static_cast<int>(cm.hrf_kernel.size());
  const size_t src_elems = static_cast<size_t>(cm.n_voi) *
                           static_cast<size_t>(cm.src_n_nodes) *
                           static_cast<size_t>(cm.n_out_modes);
  const bool want_hrf = want_grad_monitor_params && !grad_hrf.empty();
  const int emit_idx = mrec.emit_idx;

  // Step 3 VJP: HRF convolution emit
  if (emit_idx >= 0 && has_cotan) {
    const float *cot =
        monitor_cotangents[mi].data() + static_cast<size_t>(emit_idx) * s_elems;
    const int r = static_cast<int>((mrec.m_step_after / static_cast<uint64_t>(ii)) %
                                   static_cast<uint64_t>(S)) -
                  1;
    const double fo_scale = cm.hrf_first_order ? cm.hrf_k1_v0 : 1.0;
    if (cm.kind == MonitorKind::Bold) {
      for (size_t e = 0; e < src_elems; ++e) {
        const double ge = static_cast<double>(cot[e]) * fo_scale;
        if (ge == 0.0) continue;
        for (int q = 0; q < S; ++q) {
          int hk = (q - r) % S;
          if (hk < 0) hk += S;
          mad.adj_hrf_stock[static_cast<size_t>(q) * src_elems + e] +=
              ge * cm.hrf_kernel[static_cast<size_t>(hk)];
          if (want_hrf) {
            grad_hrf[static_cast<size_t>(hk)] +=
                ge * hb->hrf_stock[static_cast<size_t>(q) * src_elems + e];
          }
        }
      }
    } else {
      for (int v = 0; v < cm.n_voi; ++v) {
        for (int node = 0; node < cm.src_n_nodes; ++node) {
          const int roi = cm.roi_mapping[static_cast<size_t>(node)];
          const double inv_cnt = cm.inv_roi_counts[static_cast<size_t>(roi)];
          for (int m = 0; m < cm.n_out_modes; ++m) {
            const size_t out_off =
                (static_cast<size_t>(v) * cm.n_rois + roi) * cm.n_out_modes +
                m;
            const size_t e =
                (static_cast<size_t>(v) * cm.src_n_nodes + node) *
                    cm.n_out_modes +
                m;
            const double ge =
                static_cast<double>(cot[out_off]) * inv_cnt * fo_scale;
            if (ge == 0.0) continue;
            for (int q = 0; q < S; ++q) {
              int hk = (q - r) % S;
              if (hk < 0) hk += S;
              mad.adj_hrf_stock[static_cast<size_t>(q) * src_elems + e] +=
                  ge * cm.hrf_kernel[static_cast<size_t>(hk)];
              if (want_hrf) {
                grad_hrf[static_cast<size_t>(hk)] +=
                    ge * hb->hrf_stock[static_cast<size_t>(q) * src_elems + e];
              }
            }
          }
        }
      }
    }
  }

  // Step 2 VJP: undo push to hrf_stock[hrf_push_row] & restore primal row
  if (mrec.did_push_hrf) {
    const double inv_ii = 1.0 / static_cast<double>(ii);
    const size_t row_off = mrec.hrf_push_row * src_elems;
    for (size_t e = 0; e < src_elems; ++e) {
      const double gh = mad.adj_hrf_stock[row_off + e];
      mad.adj_hrf_stock[row_off + e] = 0.0;
      hb->hrf_stock[row_off + e] = mrec.hrf_prev_row[e];
      if (gh != 0.0) {
        const double add = gh * inv_ii;
        for (int q = 0; q < ii; ++q) {
          mad.adj_interim_stock[static_cast<size_t>(q) * src_elems + e] += add;
        }
      }
    }
  }

  // Step 1 VJP: scatter adj_interim_stock[slot_i] -> adj_states_, restore & zero
  const size_t slot_i = static_cast<size_t>(mrec.pre_count % ii);
  const size_t slot_off = slot_i * src_elems;
  adj_mon_sample_buf.resize(src_elems);
  for (size_t e = 0; e < src_elems; ++e) {
    adj_mon_sample_buf[e] = mad.adj_interim_stock[slot_off + e];
    mad.adj_interim_stock[slot_off + e] = 0.0;
    hb->interim_stock[slot_off + e] = mrec.interim_prev_row[e];
  }
  scatter_vjp(cm, adj_mon_sample_buf.data());
}

static void step_bw_monitor_backward(
    size_t mi, const CompiledMonitor &cm,
    const mon_ad::MonitorStepRecord &mrec, bool has_cotan,
    const std::vector<std::vector<float>> &monitor_cotangents,
    bool want_grad_monitor_params, MonitorEngine &eng,
    mon_ad::MonitorAdjointState &mad, std::vector<double> &grad_bw_params,
    std::vector<float> &mon_sample_buf,
    const ObserveSampleFn &observe_sample,
    const ScatterSampleVjpFn &scatter_vjp) {
  const size_t n = static_cast<size_t>(cm.n_space);
  if (mrec.did_bw_10ms) {
    const int output_endpoints = cm.bw_bold_steps * BwMon::kSubsteps;
    if (mrec.did_bw_ready) {
      if (mrec.emit_idx >= 0 && has_cotan) {
        const float *cot = monitor_cotangents[mi].data() +
                           static_cast<size_t>(mrec.emit_idx) * n;
        const double inv_ep = 1.0 / static_cast<double>(output_endpoints);
        for (size_t r = 0; r < n; ++r) {
          mad.adj_bw_bold_sum[r] = static_cast<double>(cot[r]) * inv_ep;
        }
      } else {
        std::fill(mad.adj_bw_bold_sum.begin(), mad.adj_bw_bold_sum.end(), 0.0);
      }
    }

    const bool want_bwp = want_grad_monitor_params && !grad_bw_params.empty();
    const double d_steps =
        static_cast<double>(std::max(1, cm.bw_drive_steps));
    const double drive_jac = cm.bw_drive_scale / d_steps;
    const auto &bp = cm.bw_params;
    const std::array<double, 10> bp_vec = {
        bp.signal_decay_s,       bp.flow_feedback_s2,   bp.transit_time_s,
        bp.grubb_exponent,       bp.resting_extraction, bp.intravascular_ratio,
        bp.frequency_offset_hz,  bp.relaxation_rate_per_s, bp.echo_time_s,
        bp.resting_blood_volume,
    };
    auto *bw = std::get_if<BwMon>(&eng);
    for (size_t r = 0; r < n; ++r) {
      const BwNodeState &pre = mrec.bw_pre_nodes[r];
      if (r == 0u) observe_sample(cm, mon_sample_buf);
      const double mean =
          (pre.drive_sum + static_cast<double>(mon_sample_buf[r])) / d_steps;
      const double drive = (mean - cm.bw_drive_baseline) * cm.bw_drive_scale;

      const double g_s = mad.adj_bw_ode[r][0];
      const double g_f = mad.adj_bw_ode[r][1];
      const double g_v = mad.adj_bw_ode[r][2];
      const double g_q = mad.adj_bw_ode[r][3];
      const double g_sum = mad.adj_bw_bold_sum[r];

      using D8 = ad::Dual<double, 8>;
      mon_ad::BwStateAd<D8> st1{
          D8(pre.ode.signal), D8(pre.ode.inflow),
          D8(pre.ode.volume), D8(pre.ode.deoxy)};
      st1.signal.dot[0] = 1.0;
      st1.inflow.dot[1] = 1.0;
      st1.volume.dot[2] = 1.0;
      st1.deoxy.dot[3] = 1.0;
      D8 drv1(drive);
      drv1.dot[4] = 1.0;
      std::array<D8, 10> p1;
      for (int k = 0; k < 10; ++k) {
        p1[k] = D8(bp_vec[static_cast<size_t>(k)]);
        if (k < 3) p1[k].dot[5 + k] = 1.0;
      }
      D8 bsum1(pre.bold_sum);
      mon_ad::bw_advance_10ms_ad<D8>(st1, p1.data(), drv1, BwMon::kSubsteps,
                                     bsum1);
      auto accum_lane = [&](int lane) -> double {
        return g_s * st1.signal.dot[lane] + g_f * st1.inflow.dot[lane] +
               g_v * st1.volume.dot[lane] + g_q * st1.deoxy.dot[lane] +
               g_sum * bsum1.dot[lane];
      };
      for (int a = 0; a < 4; ++a) {
        mad.adj_bw_ode[r][static_cast<size_t>(a)] = accum_lane(a);
      }
      mad.adj_bw_drive[r] = accum_lane(4) * drive_jac;
      if (want_bwp) {
        for (int k = 0; k < 3; ++k) {
          grad_bw_params[static_cast<size_t>(k)] += accum_lane(5 + k);
        }
        mon_ad::BwStateAd<D8> st2{
            D8(pre.ode.signal), D8(pre.ode.inflow),
            D8(pre.ode.volume), D8(pre.ode.deoxy)};
        D8 drv2(drive);
        std::array<D8, 10> p2;
        for (int k = 0; k < 10; ++k) {
          p2[k] = D8(bp_vec[static_cast<size_t>(k)]);
          if (k >= 3) p2[k].dot[k - 3] = 1.0;
        }
        D8 bsum2(pre.bold_sum);
        mon_ad::bw_advance_10ms_ad<D8>(st2, p2.data(), drv2, BwMon::kSubsteps,
                                       bsum2);
        for (int k = 3; k < 10; ++k) {
          const int lane = k - 3;
          grad_bw_params[static_cast<size_t>(k)] +=
              g_s * st2.signal.dot[lane] + g_f * st2.inflow.dot[lane] +
              g_v * st2.volume.dot[lane] + g_q * st2.deoxy.dot[lane] +
              g_sum * bsum2.dot[lane];
        }
      }
      if (bw != nullptr) bw->nodes[r] = pre;
    }
  }
  scatter_vjp(cm, mad.adj_bw_drive.data());
}

static void step_projection_monitor_backward(
    size_t mi, const CompiledMonitor &cm,
    const mon_ad::MonitorStepRecord &mrec, bool has_cotan, size_t s_elems,
    const std::vector<std::vector<float>> &monitor_cotangents,
    bool want_grad_monitor_params, mon_ad::MonitorAdjointState &mad,
    std::vector<double> &grad_gain, std::vector<double> &adj_mon_sample_buf,
    std::vector<float> &mon_sample_buf, const ObserveSampleFn &observe_sample,
    const ScatterSampleVjpFn &scatter_vjp) {
  const int n_voi = cm.n_voi;
  const int n_nodes = cm.src_n_nodes;
  const int n_sensors = cm.n_sensors;
  const int out_modes = std::max(1, cm.n_out_modes);
  const int istep = std::max(1, cm.istep);
  const bool closed_window =
      (cm.sample_mode == SampleMode::ClassicZeroInitWindow)
          ? ((mrec.m_step_after % static_cast<uint64_t>(istep)) == 0u)
          : ((mrec.pre_count + 1) == istep);

  if (closed_window) {
    if (mrec.emit_idx >= 0 && has_cotan) {
      const float *cot = monitor_cotangents[mi].data() +
                         static_cast<size_t>(mrec.emit_idx) * s_elems;
      adj_mon_sample_buf.resize(s_elems);
      for (size_t k = 0; k < s_elems; ++k) {
        adj_mon_sample_buf[k] = static_cast<double>(cot[k]);
      }
      // Undo EEG reference subtraction
      if (cm.kind == MonitorKind::EEG && cm.has_ref_vec) {
        for (int v = 0; v < n_voi; ++v) {
          double *sv =
              adj_mon_sample_buf.data() + static_cast<size_t>(v) * n_sensors;
          double sum_g = 0.0;
          for (int s = 0; s < n_sensors; ++s) sum_g += sv[s];
          for (int s = 0; s < n_sensors; ++s) {
            if (cm.finite_row_mask[static_cast<size_t>(s)] != 0u) {
              sv[s] -=
                  static_cast<double>(cm.ref_vec[static_cast<size_t>(s)]) *
                  sum_g;
            }
          }
        }
      }
      // Undo multiplicative obsnoise derivative if applicable
      if (mrec.did_proj_mul_nz) {
        using D1 = ad::Dual<double, 1>;
        for (int s = 0; s < n_sensors; ++s) {
          for (int v = 0; v < n_voi; ++v) {
            const size_t idx_vs = static_cast<size_t>(v) * n_sensors + s;
            const size_t idx_sv = static_cast<size_t>(s) * n_voi + v;
            const double g_sig = mon_ad::projection_obsnoise_sigma(cm, s, v);
            D1 xd(mrec.proj_pre_noise[idx_vs]);
            xd.dot[0] = 1.0;
            const D1 ed = eval_equation_ad<D1>(cm.obsnoise.mul_equation, xd);
            adj_mon_sample_buf[idx_vs] *=
                (1.0 + g_sig * ed.dot[0] * mrec.proj_raw_nz[idx_sv]);
          }
        }
      }
      const double inv_istep = 1.0 / static_cast<double>(istep);
      for (size_t k = 0; k < s_elems; ++k) {
        mad.adj_proj_accum[k] = adj_mon_sample_buf[k] * inv_istep;
      }
    } else {
      std::fill(mad.adj_proj_accum.begin(), mad.adj_proj_accum.end(), 0.0);
    }
  }

  const bool want_gain = want_grad_monitor_params && !grad_gain.empty();
  if (want_gain) {
    observe_sample(cm, mon_sample_buf);
  }
  const size_t node_elems = static_cast<size_t>(n_voi) *
                            static_cast<size_t>(n_nodes) *
                            static_cast<size_t>(out_modes);
  adj_mon_sample_buf.assign(node_elems, 0.0);
  for (int v = 0; v < n_voi; ++v) {
    const double *aacc_v =
        mad.adj_proj_accum.data() + static_cast<size_t>(v) * n_sensors;
    for (int s = 0; s < n_sensors; ++s) {
      const double ga = aacc_v[s];
      if (ga == 0.0) continue;
      const bool usable_s = cm.usable_row_mask.empty() ||
                            cm.usable_row_mask[static_cast<size_t>(s)] != 0u;
      const float *gs = cm.gain.data() + static_cast<size_t>(s) * n_nodes;
      for (int j = 0; j < n_nodes; ++j) {
        const float g = gs[j];
        if (want_gain && usable_s) {
          double x_sum = 0.0;
          const float *sj =
              mon_sample_buf.data() +
              (static_cast<size_t>(v) * n_nodes + j) * out_modes;
          for (int m = 0; m < out_modes; ++m) {
            x_sum += static_cast<double>(sj[m]);
          }
          grad_gain[static_cast<size_t>(s) * n_nodes + j] += ga * x_sum;
        }
        if (g != 0.0f) {
          double *dst = adj_mon_sample_buf.data() +
                        (static_cast<size_t>(v) * n_nodes + j) * out_modes;
          const double add = ga * static_cast<double>(g);
          for (int m = 0; m < out_modes; ++m) dst[m] += add;
        }
      }
    }
  }
  scatter_vjp(cm, adj_mon_sample_buf.data());
}

}  // namespace

float AdjointRunner::eval_voi_mode(size_t s, const VoiTerm &vt, int local_node,
                                   int mode) const {
  const CompiledSubnet &sn = work_net_.subnets[s];
  const size_t nm =
      static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
  const size_t off =
      static_cast<size_t>(local_node) * static_cast<size_t>(sn.n_modes) +
      static_cast<size_t>(mode);
  const float *x = states_[s].data();
  const float va = x[static_cast<size_t>(vt.a) * nm + off];
  if (vt.op == VoiOp::Select) return va;
  const float vb = x[static_cast<size_t>(vt.b) * nm + off];
  return (vt.op == VoiOp::Sum) ? (va + vb) : (va - vb);
}

float AdjointRunner::observe_node_value(size_t s, int voi_idx, int local_node,
                                        ModeReduction red, int out_mode) const {
  const CompiledSubnet &sn = work_net_.subnets[s];
  const VoiTerm &vt = sn.voi_specs[static_cast<size_t>(voi_idx)];
  if (red == ModeReduction::Preserve) {
    return eval_voi_mode(s, vt, local_node, out_mode);
  }
  float sum = 0.0f;
  for (int m = 0; m < sn.n_modes; ++m) {
    sum += eval_voi_mode(s, vt, local_node, m);
  }
  return sum;
}

void AdjointRunner::observe_monitor_sample(const CompiledMonitor &cm,
                                           std::vector<float> &sample_out) {
  if (detail::is_afferent_monitor(cm.kind)) {
    const size_t sample_elems = static_cast<size_t>(cm.n_voi) *
                                static_cast<size_t>(cm.src_n_nodes) *
                                static_cast<size_t>(cm.n_out_modes);
    sample_out.assign(sample_elems, 0.0f);
    auto observe_cvar = [&](size_t s, int cvar_idx, int local_node,
                            ModeReduction red, int out_mode,
                            bool post_step) -> float {
      const CompiledSubnet &sn = work_net_.subnets[s];
      const size_t nm =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
      const float *c =
          (post_step ? post_coupling_[s] : pre_step_coupling_[s]).data();
      const size_t base =
          static_cast<size_t>(cvar_idx) * nm +
          static_cast<size_t>(local_node) * static_cast<size_t>(sn.n_modes);
      if (red == ModeReduction::Preserve) {
        return c[base + static_cast<size_t>(out_mode)];
      }
      float sum = 0.0f;
      for (int m = 0; m < sn.n_modes; ++m) sum += c[base + m];
      return sum;
    };
    for (int vi = 0; vi < cm.n_voi; ++vi) {
      const int cvar_idx = cm.voi_indices[static_cast<size_t>(vi)];
      if (!cm.use_gather_map) {
        const size_t s = static_cast<size_t>(cm.subnet_idx);
        for (int j = 0; j < cm.src_n_nodes; ++j) {
          for (int om = 0; om < cm.n_out_modes; ++om) {
            sample_out[(static_cast<size_t>(vi) * cm.src_n_nodes + j) *
                           cm.n_out_modes +
                       om] = observe_cvar(s, cvar_idx, j, cm.mode_reduction, om,
                                          cm.post_step);
          }
        }
      } else {
        for (const GlobalGatherEntry &ge : cm.gather_map) {
          for (int om = 0; om < cm.n_out_modes; ++om) {
            sample_out[(static_cast<size_t>(vi) * cm.src_n_nodes +
                        ge.global_node) *
                           cm.n_out_modes +
                       om] =
                observe_cvar(static_cast<size_t>(ge.subnet_idx), cvar_idx,
                             ge.local_node, cm.mode_reduction, om,
                             cm.post_step);
          }
        }
      }
    }
    return;
  }

  if (cm.kind == MonitorKind::Raw || cm.kind == MonitorKind::SubSample ||
      cm.kind == MonitorKind::TemporalAverage ||
      detail::is_bold_monitor(cm.kind) ||
      cm.kind == MonitorKind::BalloonWindkessel ||
      detail::is_projection_monitor(cm.kind)) {
    const size_t src_elems = static_cast<size_t>(cm.n_voi) *
                             static_cast<size_t>(cm.src_n_nodes) *
                             static_cast<size_t>(cm.n_out_modes);
    sample_out.assign(src_elems, 0.0f);
    for (int vi = 0; vi < cm.n_voi; ++vi) {
      const int src_v = cm.voi_indices[static_cast<size_t>(vi)];
      if (!cm.use_gather_map) {
        const size_t s = static_cast<size_t>(cm.subnet_idx);
        for (int j = 0; j < cm.src_n_nodes; ++j) {
          for (int om = 0; om < cm.n_out_modes; ++om) {
            sample_out[(static_cast<size_t>(vi) * cm.src_n_nodes + j) *
                           cm.n_out_modes +
                       om] =
                observe_node_value(s, src_v, j, cm.mode_reduction, om);
          }
        }
      } else {
        for (const GlobalGatherEntry &ge : cm.gather_map) {
          for (int om = 0; om < cm.n_out_modes; ++om) {
            sample_out[(static_cast<size_t>(vi) * cm.src_n_nodes +
                        ge.global_node) *
                           cm.n_out_modes +
                       om] =
                observe_node_value(static_cast<size_t>(ge.subnet_idx), src_v,
                                   ge.local_node, cm.mode_reduction, om);
          }
        }
      }
    }
    return;
  }

  const size_t sample_elems = static_cast<size_t>(cm.n_voi) *
                              static_cast<size_t>(cm.n_space) *
                              static_cast<size_t>(cm.n_out_modes);
  sample_out.assign(sample_elems, 0.0f);
  if (cm.kind == MonitorKind::GlobalAverage) {
    const double inv_n = 1.0 / static_cast<double>(cm.src_n_nodes);
    for (int vi = 0; vi < cm.n_voi; ++vi) {
      const int src_v = cm.voi_indices[static_cast<size_t>(vi)];
      for (int om = 0; om < cm.n_out_modes; ++om) {
        double acc = 0.0;
        if (!cm.use_gather_map) {
          const size_t s = static_cast<size_t>(cm.subnet_idx);
          for (int j = 0; j < cm.src_n_nodes; ++j) {
            acc += static_cast<double>(
                observe_node_value(s, src_v, j, cm.mode_reduction, om));
          }
        } else {
          for (const GlobalGatherEntry &ge : cm.gather_map) {
            acc += static_cast<double>(
                observe_node_value(static_cast<size_t>(ge.subnet_idx), src_v,
                                   ge.local_node, cm.mode_reduction, om));
          }
        }
        sample_out[static_cast<size_t>(vi) * cm.n_out_modes + om] =
            static_cast<float>(acc * inv_n);
      }
    }
    return;
  }

  // SpatialAverage
  const size_t node_elems = static_cast<size_t>(cm.n_voi) *
                            static_cast<size_t>(cm.src_n_nodes) *
                            static_cast<size_t>(cm.n_out_modes);
  node_obs_buf_.assign(node_elems, 0.0f);
  for (int vi = 0; vi < cm.n_voi; ++vi) {
    const int src_v = cm.voi_indices[static_cast<size_t>(vi)];
    if (!cm.use_gather_map) {
      const size_t s = static_cast<size_t>(cm.subnet_idx);
      for (int j = 0; j < cm.src_n_nodes; ++j) {
        for (int om = 0; om < cm.n_out_modes; ++om) {
          node_obs_buf_[(static_cast<size_t>(vi) * cm.src_n_nodes + j) *
                            cm.n_out_modes +
                        om] =
              observe_node_value(s, src_v, j, cm.mode_reduction, om);
        }
      }
    } else {
      for (const GlobalGatherEntry &ge : cm.gather_map) {
        for (int om = 0; om < cm.n_out_modes; ++om) {
          node_obs_buf_[(static_cast<size_t>(vi) * cm.src_n_nodes +
                         ge.global_node) *
                            cm.n_out_modes +
                        om] =
              observe_node_value(static_cast<size_t>(ge.subnet_idx), src_v,
                                 ge.local_node, cm.mode_reduction, om);
        }
      }
    }
  }
  for (int vi = 0; vi < cm.n_voi; ++vi) {
    for (int area = 0; area < cm.spatial_rows; ++area) {
      const float *w_row = cm.spatial_mean.data() +
                           static_cast<size_t>(area) * cm.spatial_cols;
      for (int om = 0; om < cm.n_out_modes; ++om) {
        double acc = 0.0;
        for (int j = 0; j < cm.spatial_cols; ++j) {
          const float w = w_row[static_cast<size_t>(j)];
          if (w == 0.0f) continue;
          const float nv =
              node_obs_buf_[(static_cast<size_t>(vi) * cm.src_n_nodes + j) *
                                cm.n_out_modes +
                            om];
          acc += static_cast<double>(w) * static_cast<double>(nv);
        }
        sample_out[(static_cast<size_t>(vi) * cm.n_space + area) *
                       cm.n_out_modes +
                   om] = static_cast<float>(acc);
      }
    }
  }
}

void AdjointRunner::scatter_monitor_sample_vjp(const CompiledMonitor &cm,
                                               const double *adj_sample) {
  if (detail::is_afferent_monitor(cm.kind)) {
    auto accum_cvar_mode = [&](size_t s, int cvar_idx, int local_node, int mode,
                               double g, bool post_step) {
      if (g == 0.0) return;
      const CompiledSubnet &sn = work_net_.subnets[s];
      const size_t nm =
          static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
      const size_t off =
          static_cast<size_t>(local_node) * static_cast<size_t>(sn.n_modes) +
          static_cast<size_t>(mode);
      double *ac =
          (post_step ? adj_post_coupling_[s] : adj_pre_coupling_[s]).data();
      ac[static_cast<size_t>(cvar_idx) * nm + off] += g;
    };
    for (int vi = 0; vi < cm.n_voi; ++vi) {
      const int cvar_idx = cm.voi_indices[static_cast<size_t>(vi)];
      if (!cm.use_gather_map) {
        const size_t s = static_cast<size_t>(cm.subnet_idx);
        const int sn_modes = work_net_.subnets[s].n_modes;
        for (int j = 0; j < cm.src_n_nodes; ++j) {
          for (int om = 0; om < cm.n_out_modes; ++om) {
            const double g =
                adj_sample[(static_cast<size_t>(vi) * cm.src_n_nodes + j) *
                               cm.n_out_modes +
                           om];
            if (g == 0.0) continue;
            if (cm.mode_reduction == ModeReduction::Preserve) {
              accum_cvar_mode(s, cvar_idx, j, om, g, cm.post_step);
            } else {
              for (int m = 0; m < sn_modes; ++m) {
                accum_cvar_mode(s, cvar_idx, j, m, g, cm.post_step);
              }
            }
          }
        }
      } else {
        for (const GlobalGatherEntry &ge : cm.gather_map) {
          const size_t s = static_cast<size_t>(ge.subnet_idx);
          const int sn_modes = work_net_.subnets[s].n_modes;
          for (int om = 0; om < cm.n_out_modes; ++om) {
            const double g =
                adj_sample[(static_cast<size_t>(vi) * cm.src_n_nodes +
                            ge.global_node) *
                               cm.n_out_modes +
                           om];
            if (g == 0.0) continue;
            if (cm.mode_reduction == ModeReduction::Preserve) {
              accum_cvar_mode(s, cvar_idx, ge.local_node, om, g, cm.post_step);
            } else {
              for (int m = 0; m < sn_modes; ++m) {
                accum_cvar_mode(s, cvar_idx, ge.local_node, m, g, cm.post_step);
              }
            }
          }
        }
      }
    }
    return;
  }

  const size_t node_elems = static_cast<size_t>(cm.n_voi) *
                            static_cast<size_t>(cm.src_n_nodes) *
                            static_cast<size_t>(cm.n_out_modes);
  adj_node_obs_buf_.assign(node_elems, 0.0);

  if (cm.kind == MonitorKind::SpatialAverage) {
    for (int vi = 0; vi < cm.n_voi; ++vi) {
      for (int area = 0; area < cm.spatial_rows; ++area) {
        const float *w_row = cm.spatial_mean.data() +
                             static_cast<size_t>(area) * cm.spatial_cols;
        for (int om = 0; om < cm.n_out_modes; ++om) {
          const double g =
              adj_sample[(static_cast<size_t>(vi) * cm.n_space + area) *
                             cm.n_out_modes +
                         om];
          if (g == 0.0) continue;
          for (int j = 0; j < cm.spatial_cols; ++j) {
            const float w = w_row[static_cast<size_t>(j)];
            if (w == 0.0f) continue;
            adj_node_obs_buf_[(static_cast<size_t>(vi) * cm.src_n_nodes + j) *
                                  cm.n_out_modes +
                              om] += g * static_cast<double>(w);
          }
        }
      }
    }
  } else if (cm.kind == MonitorKind::GlobalAverage) {
    const double inv_n = 1.0 / static_cast<double>(cm.src_n_nodes);
    for (int vi = 0; vi < cm.n_voi; ++vi) {
      for (int om = 0; om < cm.n_out_modes; ++om) {
        const double g =
            adj_sample[static_cast<size_t>(vi) * cm.n_out_modes + om] * inv_n;
        if (g == 0.0) continue;
        for (int j = 0; j < cm.src_n_nodes; ++j) {
          adj_node_obs_buf_[(static_cast<size_t>(vi) * cm.src_n_nodes + j) *
                                cm.n_out_modes +
                            om] = g;
        }
      }
    }
  } else {
    std::copy(adj_sample, adj_sample + node_elems, adj_node_obs_buf_.begin());
  }

  auto accum_voi_mode = [&](size_t s, const VoiTerm &vt, int local_node,
                            int mode, double g) {
    if (g == 0.0) return;
    const CompiledSubnet &sn = work_net_.subnets[s];
    const size_t nm =
        static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t off =
        static_cast<size_t>(local_node) * static_cast<size_t>(sn.n_modes) +
        static_cast<size_t>(mode);
    double *ax = adj_states_[s].data();
    ax[static_cast<size_t>(vt.a) * nm + off] += g;
    if (vt.op == VoiOp::Sum) {
      ax[static_cast<size_t>(vt.b) * nm + off] += g;
    } else if (vt.op == VoiOp::Diff) {
      ax[static_cast<size_t>(vt.b) * nm + off] -= g;
    }
  };

  for (int vi = 0; vi < cm.n_voi; ++vi) {
    const int src_v = cm.voi_indices[static_cast<size_t>(vi)];
    if (!cm.use_gather_map) {
      const size_t s = static_cast<size_t>(cm.subnet_idx);
      const VoiTerm &vt =
          work_net_.subnets[s].voi_specs[static_cast<size_t>(src_v)];
      const int sn_modes = work_net_.subnets[s].n_modes;
      for (int j = 0; j < cm.src_n_nodes; ++j) {
        for (int om = 0; om < cm.n_out_modes; ++om) {
          const double g =
              adj_node_obs_buf_[(static_cast<size_t>(vi) * cm.src_n_nodes + j) *
                                    cm.n_out_modes +
                                om];
          if (g == 0.0) continue;
          if (cm.mode_reduction == ModeReduction::Preserve) {
            accum_voi_mode(s, vt, j, om, g);
          } else {
            for (int m = 0; m < sn_modes; ++m) {
              accum_voi_mode(s, vt, j, m, g);
            }
          }
        }
      }
    } else {
      for (const GlobalGatherEntry &ge : cm.gather_map) {
        const size_t s = static_cast<size_t>(ge.subnet_idx);
        const VoiTerm &vt =
            work_net_.subnets[s].voi_specs[static_cast<size_t>(src_v)];
        const int sn_modes = work_net_.subnets[s].n_modes;
        for (int om = 0; om < cm.n_out_modes; ++om) {
          const double g =
              adj_node_obs_buf_[(static_cast<size_t>(vi) * cm.src_n_nodes +
                                 ge.global_node) *
                                    cm.n_out_modes +
                                om];
          if (g == 0.0) continue;
          if (cm.mode_reduction == ModeReduction::Preserve) {
            accum_voi_mode(s, vt, ge.local_node, om, g);
          } else {
            for (int m = 0; m < sn_modes; ++m) {
              accum_voi_mode(s, vt, ge.local_node, m, g);
            }
          }
        }
      }
    }
  }
}

void AdjointRunner::step_monitors_forward(uint64_t t1, StepRecord *rec,
                                          bool record_outputs) {
  const size_t n_mon = work_plan_.monitors.size();
  if (n_mon == 0u) return;
  if (has_post_step_afferent_mon_) {
    for (size_t s = 0; s < post_coupling_.size(); ++s) {
      std::fill(post_coupling_[s].begin(), post_coupling_[s].end(), 0.0f);
    }
    for (const CompiledProjection &p : work_net_.projections) {
      apply_projection(p, t1, /*stage2=*/false, &post_coupling_);
    }
  }
  const bool post_burn =
      (t1 > init_abs_step_ + static_cast<uint64_t>(cfg_.burn_in_steps));
  for (size_t mi = 0; mi < n_mon; ++mi) {
    const CompiledMonitor &cm = work_plan_.monitors[mi];
    mon_ad::MonitorStepRecord *mrec = rec ? &rec->mons[mi] : nullptr;
    if (cm.cadence_K > 1u &&
        (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
      if (mrec != nullptr) mrec->emit_idx = -1;
      continue;
    }

    if (mrec != nullptr) {
      mon_ad::capture_pre_step_monitor_undo(mon_engines_[mi], cm, mrec);
    }

    const int prev_emit = mon_outputs_[mi].n_emit;
    if (const auto *pm = std::get_if<PointMon>(&mon_engines_[mi])) {
      if (cm.istep > 1 &&
          ((pm->m_step + 1u) % static_cast<uint64_t>(cm.istep)) != 0u) {
        record_monitor_engine(mon_engines_[mi], cm, nullptr, mon_outputs_[mi]);
      } else {
        observe_monitor_sample(cm, mon_sample_buf_);
        record_monitor_engine(mon_engines_[mi], cm, mon_sample_buf_.data(),
                              mon_outputs_[mi]);
      }
    } else {
      observe_monitor_sample(cm, mon_sample_buf_);
      if (mrec != nullptr) {
        if (const auto *proj_m = std::get_if<ProjectionMon>(&mon_engines_[mi])) {
          mon_ad::capture_pre_proj_mul_nz(
              *proj_m, cm, mon_sample_buf_.data(),
              std::max(1, cm.n_out_modes), *mrec);
        }
      }
      record_monitor_engine(mon_engines_[mi], cm, mon_sample_buf_.data(),
                            mon_outputs_[mi]);
      if (mrec != nullptr) {
        if (const auto *proj_m = std::get_if<ProjectionMon>(&mon_engines_[mi])) {
          mon_ad::finalize_post_proj_mul_nz(*proj_m, cm, *mrec);
        }
      }
    }

    if (record_outputs) {
      if (mon_outputs_[mi].n_emit > prev_emit && !post_burn) {
        const size_t s_elems = static_cast<size_t>(cm.n_voi) *
                               static_cast<size_t>(cm.n_space) *
                               static_cast<size_t>(cm.n_out_modes);
        mon_outputs_[mi].n_emit = prev_emit;
        mon_outputs_[mi].times.resize(static_cast<size_t>(prev_emit));
        mon_outputs_[mi].data.resize(static_cast<size_t>(prev_emit) * s_elems);
      } else if (mon_outputs_[mi].n_emit > prev_emit && post_burn) {
        post_burn_emit_counts_[mi] = mon_outputs_[mi].n_emit;
      }
    } else {
      const bool did_emit = (mon_outputs_[mi].n_emit > prev_emit);
      if (did_emit) {
        const size_t s_elems = static_cast<size_t>(cm.n_voi) *
                               static_cast<size_t>(cm.n_space) *
                               static_cast<size_t>(cm.n_out_modes);
        mon_outputs_[mi].n_emit = prev_emit;
        mon_outputs_[mi].times.resize(static_cast<size_t>(prev_emit));
        mon_outputs_[mi].data.resize(static_cast<size_t>(prev_emit) * s_elems);
      }
      if (mrec != nullptr) {
        mrec->emit_idx =
            (did_emit && post_burn) ? (recompute_emit_cursor_[mi]++) : -1;
        std::visit([mrec](const auto &e) { mrec->m_step_after = e.m_step; },
                   mon_engines_[mi]);
      } else if (did_emit && post_burn) {
        if (in_initial_forward_) {
          post_burn_emit_counts_[mi] += 1;
        } else {
          ++recompute_emit_cursor_[mi];
        }
      }
    }
  }
}

void AdjointRunner::step_monitors_backward(
    const StepRecord &rec,
    const std::vector<std::vector<float>> &monitor_cotangents) {
  const uint64_t t1 = rec.t_abs + 1u;
  const size_t n_mon = work_plan_.monitors.size();
  const ScatterSampleVjpFn scatter_vjp =
      [this](const CompiledMonitor &cm, const double *adj_sample) {
        scatter_monitor_sample_vjp(cm, adj_sample);
      };
  const ObserveSampleFn observe_sample =
      [this](const CompiledMonitor &cm, std::vector<float> &out) {
        observe_monitor_sample(cm, out);
      };

  for (size_t mi = 0; mi < n_mon; ++mi) {
    const CompiledMonitor &cm = work_plan_.monitors[mi];
    if (cm.cadence_K > 1u &&
        (t1 % static_cast<uint64_t>(cm.cadence_K)) != 0u) {
      continue;
    }
    const size_t s_elems = static_cast<size_t>(cm.n_voi) *
                           static_cast<size_t>(cm.n_space) *
                           static_cast<size_t>(cm.n_out_modes);
    if (s_elems == 0u) continue;
    const bool has_cotan =
        mi < monitor_cotangents.size() && !monitor_cotangents[mi].empty();
    const mon_ad::MonitorStepRecord &mrec = rec.mons[mi];
    auto &mad = mon_ad_[mi];

    switch (mad.kind_tag) {
      case 0:
        step_point_monitor_backward(mi, cm, mrec.emit_idx, has_cotan, s_elems,
                                    monitor_cotangents, adj_mon_sample_buf_,
                                    scatter_vjp);
        break;
      case 1:
        step_window_avg_monitor_backward(
            mi, cm, mrec, has_cotan, s_elems, monitor_cotangents, mad,
            adj_mon_sample_buf_, scatter_vjp);
        break;
      case 2:
        step_bold_monitor_backward(
            mi, cm, mrec, has_cotan, s_elems, monitor_cotangents,
            cfg_.want_grad_monitor_params, mon_engines_[mi], mad,
            grad_monitor_hrf_[mi], adj_mon_sample_buf_, scatter_vjp);
        break;
      case 3:
        step_bw_monitor_backward(
            mi, cm, mrec, has_cotan, monitor_cotangents,
            cfg_.want_grad_monitor_params, mon_engines_[mi], mad,
            grad_monitor_bw_params_[mi], mon_sample_buf_, observe_sample,
            scatter_vjp);
        break;
      case 4:
        step_projection_monitor_backward(
            mi, cm, mrec, has_cotan, s_elems, monitor_cotangents,
            cfg_.want_grad_monitor_params, mad, grad_monitor_gain_[mi],
            adj_mon_sample_buf_, mon_sample_buf_, observe_sample, scatter_vjp);
        break;
      default:
        break;
    }
  }
}

}  // namespace tvb::ir
