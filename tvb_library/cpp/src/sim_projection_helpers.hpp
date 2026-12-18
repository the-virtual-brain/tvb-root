#pragma once
/// @file sim_projection_helpers.hpp
/// @brief Internal shared CSR delay-interpolation weights, ring-slot lookup,
///        and pre/post coupling helpers used across tvb_runner, tvb_sweep_worker,
///        and tvb_adjoint_projections. Not part of the public SDK API.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "tvb/core/compensated_math.hpp"
#include "tvb/core/tvb_enums.hpp"
#include "tvb/sim/tvb_compiled_network.hpp"
#include "tvb/sim/tvb_coupling.hpp"

namespace tvb::ir::proj_detail {

// ---------------------------------------------------------------------------
// Ring-buffer slot resolution & fractional delay interpolation weights
// ---------------------------------------------------------------------------

inline uint32_t clamp_nonneg_tap(int64_t d_tap) {
  return (d_tap > 0) ? static_cast<uint32_t>(d_tap) : 0u;
}

inline uint32_t resolve_ring_slot_noninterp(ScientificProfile profile,
                                            bool stage2, bool is_intra,
                                            uint32_t k_src, uint64_t t_abs_cur,
                                            uint64_t hm1, uint32_t d) {
  if (stage2) {
    return static_cast<uint32_t>((t_abs_cur - static_cast<uint64_t>(d)) & hm1);
  }
  const uint64_t t1 = t_abs_cur + 1u;
  const uint64_t intra_base =
      (profile == ScientificProfile::MosaicLegacy && k_src > 1u && is_intra)
          ? (t1 / k_src - 2u)
          : ((t1 - 1u) / k_src - 1u);
  return static_cast<uint32_t>((intra_base - static_cast<uint64_t>(d)) & hm1);
}

struct InterpRingSlots {
  uint32_t s0 = 0u;
  uint32_t s1 = 0u;
  double alpha = 0.0;
};

inline InterpRingSlots resolve_ring_slots_interp(uint32_t k_src,
                                                 uint64_t t_abs_cur,
                                                 uint64_t hm1, uint32_t d) {
  const uint64_t t1 = t_abs_cur + 1u;
  const uint64_t ii = (t1 - 1u) / k_src - static_cast<uint64_t>(d);
  InterpRingSlots out;
  out.s0 = static_cast<uint32_t>((ii - 1u) & hm1);
  out.s1 = static_cast<uint32_t>(ii & hm1);
  out.alpha = (d == 0u) ? 0.0
                        : static_cast<double>((t1 - 1u) % k_src) /
                              static_cast<double>(k_src);
  return out;
}

struct DelayTapWeights {
  int64_t k0 = 0;
  double a = 0.0;
  std::array<uint32_t, 4> taps{};
  std::array<double, 4> weights{};
  int count = 1;
};

inline DelayTapWeights compute_delay_tap_weights(DelayInterp interp,
                                                 double tau) {
  DelayTapWeights w;
  w.k0 = static_cast<int64_t>(std::floor(tau));
  w.a = tau - static_cast<double>(w.k0);
  if (interp == DelayInterp::Nearest) {
    w.count = 1;
    w.taps[0] = clamp_nonneg_tap(static_cast<int64_t>(std::llround(tau)));
    w.weights[0] = 1.0;
    return w;
  }
  if (interp == DelayInterp::Linear) {
    w.count = 2;
    w.taps[0] = clamp_nonneg_tap(w.k0);
    w.taps[1] = clamp_nonneg_tap(w.k0 + 1);
    w.weights[0] = 1.0 - w.a;
    w.weights[1] = w.a;
    return w;
  }
  // CubicHermite (Catmull-Rom 4-point stencil)
  const double a2 = w.a * w.a;
  const double a3 = a2 * w.a;
  w.count = 4;
  w.taps[0] = clamp_nonneg_tap(w.k0 - 1);
  w.taps[1] = clamp_nonneg_tap(w.k0);
  w.taps[2] = clamp_nonneg_tap(w.k0 + 1);
  w.taps[3] = clamp_nonneg_tap(w.k0 + 2);
  w.weights[0] = -0.5 * w.a + a2 - 0.5 * a3;
  w.weights[1] = 1.0 - 2.5 * a2 + 1.5 * a3;
  w.weights[2] = 0.5 * w.a + 2.0 * a2 - 1.5 * a3;
  w.weights[3] = -0.5 * a2 + 0.5 * a3;
  return w;
}

inline double compute_delay_interp_dtau(DelayInterp interp, double a,
                                        double ym1, double y0, double y1,
                                        double y2) {
  if (interp == DelayInterp::Nearest) {
    return 0.0;
  }
  if (interp == DelayInterp::Linear) {
    return y1 - y0;
  }
  const double a2 = a * a;
  return (-0.5 + 2.0 * a - 1.5 * a2) * ym1 + (-5.0 * a + 4.5 * a2) * y0 +
         (0.5 + 4.0 * a - 4.5 * a2) * y1 + (-a + 1.5 * a2) * y2;
}

template <typename TapFn>
inline float sample_delay_interp_f32(DelayInterp interp, double length,
                                     double cv, double dt, TapFn &&tap) {
  const double tau = length / (cv * dt);
  const DelayTapWeights w = compute_delay_tap_weights(interp, tau);
  if (w.count == 2) {
    const float v0 = tap(w.taps[0]);
    const float v1 = tap(w.taps[1]);
    return static_cast<float>(w.weights[0] * v0 + w.weights[1] * v1);
  }
  if (w.count == 4) {
    const float ym1 = tap(w.taps[0]);
    const float y0 = tap(w.taps[1]);
    const float y1 = tap(w.taps[2]);
    const float y2 = tap(w.taps[3]);
    return static_cast<float>(w.weights[0] * ym1 + w.weights[1] * y0 +
                              w.weights[2] * y1 + w.weights[3] * y2);
  }
  return tap(w.taps[0]);
}

template <typename TapFn>
inline double sample_delay_interp_f64(DelayInterp interp, double length,
                                      double cv, double dt, TapFn &&tap) {
  const double tau = length / (cv * dt);
  const DelayTapWeights w = compute_delay_tap_weights(interp, tau);
  if (w.count == 2) {
    const double v0 = tap(w.taps[0]);
    const double v1 = tap(w.taps[1]);
    return w.weights[0] * v0 + w.weights[1] * v1;
  }
  if (w.count == 4) {
    const double ym1 = tap(w.taps[0]);
    const double y0 = tap(w.taps[1]);
    const double y1 = tap(w.taps[2]);
    const double y2 = tap(w.taps[3]);
    return w.weights[0] * ym1 + w.weights[1] * y0 + w.weights[2] * y1 +
           w.weights[3] * y2;
  }
  return tap(w.taps[0]);
}

// ---------------------------------------------------------------------------
// Shared ROI pooling and mode-mapping helpers (scalar W=1)
// ---------------------------------------------------------------------------

inline void pool_plane_to_roi_f32(const CompiledSubnet &sn, const float *plane,
                                  float *roi_out,
                                  std::vector<double> &roi_acc_buf) {
  const int n_rois = sn.n_rois;
  const int n_nodes = sn.n_nodes;
  const int n_modes = sn.n_modes;
  const size_t roi_modes =
      static_cast<size_t>(n_rois) * static_cast<size_t>(n_modes);
  roi_acc_buf.assign(roi_modes, 0.0);
  for (int v = 0; v < n_nodes; ++v) {
    const int r = sn.region_mapping[static_cast<size_t>(v)];
    const float *src_row =
        plane + static_cast<size_t>(v) * static_cast<size_t>(n_modes);
    double *dst_row =
        roi_acc_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(n_modes);
    for (int m = 0; m < n_modes; ++m) {
      dst_row[m] += static_cast<double>(src_row[m]);
    }
  }
  for (int r = 0; r < n_rois; ++r) {
    const double inv =
        static_cast<double>(sn.inv_roi_counts[static_cast<size_t>(r)]);
    const double *src_row =
        roi_acc_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(n_modes);
    float *dst_row =
        roi_out + static_cast<size_t>(r) * static_cast<size_t>(n_modes);
    for (int m = 0; m < n_modes; ++m) {
      dst_row[m] = static_cast<float>(src_row[m] * inv);
    }
  }
}

inline void pool_svar_to_roi_f32(const CompiledSubnet &sn, const float *x_ptr,
                                 int sv, float *roi_out,
                                 std::vector<double> &roi_acc_buf) {
  const size_t nm =
      static_cast<size_t>(sn.n_nodes) * static_cast<size_t>(sn.n_modes);
  pool_plane_to_roi_f32(sn, x_ptr + static_cast<size_t>(sv) * nm, roi_out,
                        roi_acc_buf);
}

inline int resolve_tgt_hist_slot(const CompiledProjection &p,
                                 const CompiledSubnet &src,
                                 const CompiledChannel &ch,
                                 ScientificProfile profile, bool stage2) {
  if (!(p.has_pre && profile == ScientificProfile::ClassicCompat &&
        p.is_intra && !stage2 && src.K == 1u)) {
    return -1;
  }
  for (size_t hc = 0; hc < src.hist_cvars.size(); ++hc) {
    if (src.hist_cvars[hc] == ch.tgt_state_cvar) {
      return static_cast<int>(hc);
    }
  }
  return -1;
}

inline void scatter_roi_rows_add_f32(int nn_tgt, int nmt,
                                     const std::vector<int> &region_mapping,
                                     const float *roi_c, float *out) {
  for (int v = 0; v < nn_tgt; ++v) {
    const int r = region_mapping[static_cast<size_t>(v)];
    const float *src_r =
        roi_c + static_cast<size_t>(r) * static_cast<size_t>(nmt);
    float *dst_v = out + static_cast<size_t>(v) * static_cast<size_t>(nmt);
    for (int mt = 0; mt < nmt; ++mt) {
      dst_v[mt] += src_r[mt];
    }
  }
}

inline void scatter_mode_mapped_row_f32(int row, int nms, int nmt,
                                        const float *cx_row,
                                        const float *mode_map, float c_scale,
                                        bool roi_rows, float *roi_c,
                                        float *out) {
  for (int mt = 0; mt < nmt; ++mt) {
    float acc = 0.0f;
    for (int m = 0; m < nms; ++m) {
      acc += cx_row[m] *
             mode_map[static_cast<size_t>(m) * static_cast<size_t>(nmt) +
                      static_cast<size_t>(mt)];
    }
    if (roi_rows) {
      roi_c[static_cast<size_t>(row) * static_cast<size_t>(nmt) +
            static_cast<size_t>(mt)] = c_scale * acc;
    } else {
      out[static_cast<size_t>(row) * static_cast<size_t>(nmt) +
          static_cast<size_t>(mt)] += c_scale * acc;
    }
  }
}

// ---------------------------------------------------------------------------
// Scalar (W=1) Projection Forward Reader & Channel Evaluators
// ---------------------------------------------------------------------------

struct ScalarProjectionScratch {
  std::vector<double> *roi_acc_buf = nullptr;
  std::vector<float> *src_xi_roi_buf = nullptr;
  std::vector<float> *tgt_x_roi_buf = nullptr;
  std::vector<float> *roi_c_buf = nullptr;
  std::vector<float> *ps_theta_col_buf = nullptr;
  std::vector<float> *ps_c0_buf = nullptr;
  std::vector<float> *gthr_buf = nullptr;
  std::vector<float> *xi_tgt_buf = nullptr;
  std::vector<float> *cx_buf = nullptr;
  std::vector<float> *cx_comp_buf = nullptr;
  std::vector<float> *v_buf = nullptr;
  std::vector<float> *diag_ps_buf = nullptr;
};

struct ScalarSourceReader {
  const CompiledSubnet &src;
  const CompiledProjection &p;
  ScientificProfile profile;
  const float *src_ring = nullptr;
  const float *src_xi = nullptr;
  const float *src_xi_roi = nullptr;
  uint64_t t_abs_cur = 0u;
  bool stage2 = false;
  bool interp = false;
  bool has_delay_interp = false;
  bool src_is_roi = false;
  uint64_t hm1 = 0u;
  uint32_t k_src = 1u;
  int n_src_ring = 0;
  int nms = 1;

  float read_val(int src_node, int m, int raw_sv, int hslot, uint32_t d) const {
    if (stage2 && d == 0u) {
      if (src_is_roi) {
        return src_xi_roi[(static_cast<size_t>(hslot) *
                               static_cast<size_t>(n_src_ring) +
                           static_cast<size_t>(src_node)) *
                              static_cast<size_t>(nms) +
                          static_cast<size_t>(m)];
      }
      return src_xi[(static_cast<size_t>(raw_sv) *
                         static_cast<size_t>(src.n_nodes) +
                     static_cast<size_t>(src_node)) *
                        static_cast<size_t>(nms) +
                    static_cast<size_t>(m)];
    }
    const size_t base =
        ((static_cast<size_t>(hslot) * static_cast<size_t>(n_src_ring) +
          static_cast<size_t>(src_node)) *
             static_cast<size_t>(nms) +
         static_cast<size_t>(m)) *
        static_cast<size_t>(src.H_cap);
    if (interp) {
      const InterpRingSlots sl =
          resolve_ring_slots_interp(k_src, t_abs_cur, hm1, d);
      const float b0 = src_ring[base + sl.s0];
      const float b1 = src_ring[base + sl.s1];
      return b0 + static_cast<float>(sl.alpha) * (b1 - b0);
    }
    const uint32_t slot = resolve_ring_slot_noninterp(
        profile, stage2, p.is_intra, k_src, t_abs_cur, hm1, d);
    return src_ring[base + slot];
  }

  float read_edge(int src_node, int m, int raw_sv, int hslot, int nz) const {
    if (!has_delay_interp) {
      return read_val(src_node, m, raw_sv, hslot,
                      static_cast<uint32_t>(p.idelays[static_cast<size_t>(nz)]));
    }
    return sample_delay_interp_f32(
        p.delay_interp, static_cast<double>(p.lengths[static_cast<size_t>(nz)]),
        static_cast<double>(p.cv), src.dt,
        [&](uint32_t dc) { return read_val(src_node, m, raw_sv, hslot, dc); });
  }
};

inline void apply_presigmoidal_classic_dynamic_scalar(
    const CompiledProjection &p, const CompiledChannel &ch,
    const CompiledSubnet &tgt, const ScalarSourceReader &reader, float *tgt_c,
    float *out, ScalarProjectionScratch &scratch) {
  const float *cfp = p.coupling_params.data();
  const double H = static_cast<double>(cfp[0]);
  const double Q = static_cast<double>(cfp[1]);
  const double G = static_cast<double>(cfp[2]);
  const double P = static_cast<double>(cfp[3]);
  const bool globalT = (cfp[5] != 0.0f);
  const int N = p.n_csr_rows;
  const int nms = reader.nms;
  const int nmt = tgt.n_modes;
  const int nn_tgt = tgt.n_nodes;
  const bool roi_rows = (p.csr_row_space == SpaceKind::RoiPooled);

  auto &ps_theta_col = *scratch.ps_theta_col_buf;
  auto &ps_c0 = *scratch.ps_c0_buf;
  auto &diag_ps = *scratch.diag_ps_buf;

  if (globalT) {
    ps_theta_col.assign(static_cast<size_t>(N) * static_cast<size_t>(nms), 0.0f);
    for (int j = 0; j < N; ++j) {
      const int i0 = p.indptr[static_cast<size_t>(j)];
      const int i1 = p.indptr[static_cast<size_t>(j + 1)];
      for (int nz = i0; nz < i1; ++nz) {
        if (p.indices[static_cast<size_t>(nz)] == 0) {
          for (int m = 0; m < nms; ++m) {
            ps_theta_col[static_cast<size_t>(j) * static_cast<size_t>(nms) +
                         static_cast<size_t>(m)] =
                reader.read_edge(0, m, ch.src_cvars[1], ch.hist_cvar_slots[1],
                                 nz);
          }
          break;
        }
      }
    }
  }

  ps_c0.assign(static_cast<size_t>(N) * static_cast<size_t>(nms), 0.0f);
  diag_ps.assign(static_cast<size_t>(N), 0.0f);
  for (int k = 0; k < N; ++k) {
    if (globalT) {
      const double thr0 = static_cast<double>(
          ps_theta_col[static_cast<size_t>(k) * static_cast<size_t>(nms)]);
      diag_ps[static_cast<size_t>(k)] =
          static_cast<float>(H * (Q + std::tanh(G * (0.0 - thr0))));
    } else {
      diag_ps[static_cast<size_t>(k)] = static_cast<float>(H * Q);
    }
  }

  for (int i = 0; i < N; ++i) {
    const int i0 = p.indptr[static_cast<size_t>(i)];
    const int i1 = p.indptr[static_cast<size_t>(i + 1)];
    for (int nz = i0; nz < i1; ++nz) {
      const int j = p.indices[static_cast<size_t>(nz)];
      const float w = p.weights[static_cast<size_t>(nz)];
      for (int m = 0; m < nms; ++m) {
        const double x0 = static_cast<double>(reader.read_edge(
            j, m, ch.src_cvars[0], ch.hist_cvar_slots[0], nz));
        const double thr =
            globalT
                ? static_cast<double>(
                      ps_theta_col[static_cast<size_t>(j) *
                                       static_cast<size_t>(nms) +
                                   static_cast<size_t>(m)])
                : static_cast<double>(reader.read_edge(
                      j, m, ch.src_cvars[1], ch.hist_cvar_slots[1], nz));
        const float a_ij =
            static_cast<float>(H * (Q + std::tanh(G * (P * x0 - thr))));
        ps_c0[static_cast<size_t>(j) * static_cast<size_t>(nms) +
              static_cast<size_t>(m)] += w * a_ij;
        if (i == j && m == 0) {
          diag_ps[static_cast<size_t>(i)] = a_ij;
        }
      }
    }
  }

  if (globalT && N > 0) {
    double sum_a = 0.0;
    for (int k = 0; k < N; ++k) {
      sum_a += static_cast<double>(diag_ps[static_cast<size_t>(k)]);
    }
    std::fill(diag_ps.begin(), diag_ps.end(),
              static_cast<float>(sum_a / static_cast<double>(N)));
  }

  const float c_scale = p.scale * ch.target_scale;
  if (roi_rows) {
    scratch.roi_c_buf->resize(static_cast<size_t>(N) *
                              static_cast<size_t>(nmt));
  }
  for (int r = 0; r < N; ++r) {
    scatter_mode_mapped_row_f32(
        r, nms, nmt,
        ps_c0.data() + static_cast<size_t>(r) * static_cast<size_t>(nms),
        p.mode_map.data(), c_scale, roi_rows, scratch.roi_c_buf->data(), out);
  }
  if (roi_rows) {
    scatter_roi_rows_add_f32(nn_tgt, nmt, tgt.region_mapping,
                             scratch.roi_c_buf->data(), out);
  }

  if (tgt.n_cvar >= 2 && ch.tgt_cvar == 0) {
    float *out_c1 =
        tgt_c + static_cast<size_t>(nn_tgt) * static_cast<size_t>(nmt);
    if (roi_rows) {
      for (int v = 0; v < nn_tgt; ++v) {
        const int r = tgt.region_mapping[static_cast<size_t>(v)];
        const float v1 = c_scale * diag_ps[static_cast<size_t>(r)];
        float *dst_v =
            out_c1 + static_cast<size_t>(v) * static_cast<size_t>(nmt);
        for (int mt = 0; mt < nmt; ++mt) dst_v[mt] += v1;
      }
    } else {
      for (int r = 0; r < N; ++r) {
        const float v1 = c_scale * diag_ps[static_cast<size_t>(r)];
        float *dst_r =
            out_c1 + static_cast<size_t>(r) * static_cast<size_t>(nmt);
        for (int mt = 0; mt < nmt; ++mt) dst_r[mt] += v1;
      }
    }
  }
}

inline void compute_mosaic_global_threshold_scalar(
    const CompiledProjection &p, const CompiledChannel &ch,
    const ScalarSourceReader &reader, std::vector<float> &gthr_buf) {
  const int nms = reader.nms;
  gthr_buf.assign(static_cast<size_t>(nms), 0.0f);
  const int nnz_total = p.indptr.empty() ? 0 : p.indptr.back();
  if (nnz_total <= 0) return;
  for (int nz = 0; nz < nnz_total; ++nz) {
    const int src_node = p.indices[static_cast<size_t>(nz)];
    for (int m = 0; m < nms; ++m) {
      gthr_buf[static_cast<size_t>(m)] += reader.read_edge(
          src_node, m, ch.src_cvars[1], ch.hist_cvar_slots[1], nz);
    }
  }
  const float inv = 1.0f / static_cast<float>(nnz_total);
  for (int m = 0; m < nms; ++m) {
    gthr_buf[static_cast<size_t>(m)] *= inv;
  }
}

inline void apply_fast_nearest_1d_scalar(const CompiledProjection &p,
                                         const CompiledChannel &ch,
                                         const CompiledSubnet &src,
                                         const CompiledSubnet &tgt,
                                         const float *src_ring,
                                         uint64_t t_abs_cur, float *out,
                                         std::vector<float> &roi_c_buf,
                                         bool allow_kahan_csr = false) {
  const int n_rows = p.n_csr_rows;
  const int n_src_ring = src.hist_n_nodes;
  const int nn_tgt = tgt.n_nodes;
  const bool roi_rows = (p.csr_row_space == SpaceKind::RoiPooled);
  const int cfun_id = static_cast<int>(p.coupling_kind);
  const float *cfp = p.coupling_params.data();
  const uint64_t hm1 = static_cast<uint64_t>(src.H_cap - 1u);

  const float *sbuf =
      src_ring + static_cast<size_t>(ch.hist_cvar_slots[0]) *
                     static_cast<size_t>(n_src_ring) *
                     static_cast<size_t>(src.H_cap);
  const float ts_scale = p.scale * ch.target_scale * p.mode_map[0];
  if (roi_rows) {
    roi_c_buf.resize(static_cast<size_t>(n_rows));
  }
  for (int j = 0; j < n_rows; ++j) {
    float cx = 0.0f;
    const int i0 = p.indptr[static_cast<size_t>(j)];
    const int i1 = p.indptr[static_cast<size_t>(j + 1)];
    if (allow_kahan_csr && tgt.effective_compensated_f32 && (i1 - i0) > 32) {
      tvb::math::KahanAccumulatorF32 kx;
      for (int nz = i0; nz < i1; ++nz) {
        const uint32_t slot = static_cast<uint32_t>(
            (t_abs_cur - 1u -
             static_cast<uint64_t>(p.idelays[static_cast<size_t>(nz)])) &
            hm1);
        const int src_node = p.indices[static_cast<size_t>(nz)];
        kx.add(p.weights[static_cast<size_t>(nz)] *
               sbuf[static_cast<size_t>(src_node) *
                        static_cast<size_t>(src.H_cap) +
                    slot]);
      }
      cx = kx.value();
    } else {
      for (int nz = i0; nz < i1; ++nz) {
        const uint32_t slot = static_cast<uint32_t>(
            (t_abs_cur - 1u -
             static_cast<uint64_t>(p.idelays[static_cast<size_t>(nz)])) &
            hm1);
        const int src_node = p.indices[static_cast<size_t>(nz)];
        cx += p.weights[static_cast<size_t>(nz)] *
              sbuf[static_cast<size_t>(src_node) *
                       static_cast<size_t>(src.H_cap) +
                   slot];
      }
    }
    tvb::cfun_post<1>(cfun_id, &cx, cfp);
    if (roi_rows) {
      roi_c_buf[static_cast<size_t>(j)] = ts_scale * cx;
    } else {
      out[static_cast<size_t>(j)] += ts_scale * cx;
    }
  }
  if (roi_rows) {
    for (int v = 0; v < nn_tgt; ++v) {
      const int r = tgt.region_mapping[static_cast<size_t>(v)];
      out[static_cast<size_t>(v)] += roi_c_buf[static_cast<size_t>(r)];
    }
  }
}

inline void load_tgt_xi_row_scalar(const CompiledChannel &ch,
                                   const ScalarSourceReader &reader,
                                   const CompiledSubnet &tgt,
                                   const float *tgt_x, const float *tgt_x_roi,
                                   int row, int nmt, int tgt_hist_slot,
                                   bool tgt_state_is_roi, float *xi_tgt_out) {
  const bool use_hist_xi = (tgt_hist_slot >= 0);
  if (use_hist_xi) {
    for (int m = 0; m < nmt; ++m) {
      xi_tgt_out[m] =
          reader.read_val(row, m, ch.tgt_state_cvar, tgt_hist_slot, 0u);
    }
  } else if (tgt_state_is_roi) {
    for (int m = 0; m < nmt; ++m) {
      xi_tgt_out[m] = tgt_x_roi[static_cast<size_t>(row) *
                                    static_cast<size_t>(nmt) +
                                static_cast<size_t>(m)];
    }
  } else {
    const int nn_tgt = tgt.n_nodes;
    for (int m = 0; m < nmt; ++m) {
      xi_tgt_out[m] =
          tgt_x[(static_cast<size_t>(ch.tgt_state_cvar) *
                     static_cast<size_t>(nn_tgt) +
                 static_cast<size_t>(row)) *
                    static_cast<size_t>(nmt) +
                static_cast<size_t>(m)];
    }
  }
}

inline void apply_general_channel_scalar(
    const CompiledProjection &p, const CompiledChannel &ch,
    const CompiledSubnet &src, const CompiledSubnet &tgt,
    ScientificProfile profile, bool stage2, bool any_gT,
    const ScalarSourceReader &reader, const float *tgt_x, float *out,
    ScalarProjectionScratch &scratch, bool allow_kahan_csr) {
  const int n_rows = p.n_csr_rows;
  const int nn_tgt = tgt.n_nodes;
  const int nms = src.n_modes;
  const int nmt = tgt.n_modes;
  const size_t n_scv = ch.src_cvars.size();
  const bool roi_rows = (p.csr_row_space == SpaceKind::RoiPooled);
  const int cfun_id = static_cast<int>(p.coupling_kind);
  const float *cfp = p.coupling_params.data();

  if (scratch.xi_tgt_buf->size() < static_cast<size_t>(nmt)) {
    scratch.xi_tgt_buf->resize(static_cast<size_t>(nmt));
  }
  if (scratch.cx_buf->size() < static_cast<size_t>(nms)) {
    scratch.cx_buf->resize(static_cast<size_t>(nms));
  }
  if (allow_kahan_csr && scratch.cx_comp_buf != nullptr &&
      scratch.cx_comp_buf->size() < static_cast<size_t>(nms)) {
    scratch.cx_comp_buf->resize(static_cast<size_t>(nms));
  }
  const size_t n_v = std::max<size_t>(n_scv, 2u);
  if (scratch.v_buf->size() < n_v) scratch.v_buf->resize(n_v);

  const int tgt_hist_slot =
      resolve_tgt_hist_slot(p, src, ch, profile, stage2);
  const bool tgt_state_is_roi =
      (p.has_pre && (tgt_hist_slot < 0) &&
       p.tgt_state_space == SpaceKind::RoiPooled);
  if (tgt_state_is_roi) {
    scratch.tgt_x_roi_buf->resize(static_cast<size_t>(tgt.n_rois) *
                                  static_cast<size_t>(nmt));
    pool_svar_to_roi_f32(tgt, tgt_x, ch.tgt_state_cvar,
                         scratch.tgt_x_roi_buf->data(), *scratch.roi_acc_buf);
  }
  if (roi_rows) {
    scratch.roi_c_buf->resize(static_cast<size_t>(n_rows) *
                              static_cast<size_t>(nmt));
  }

  float *xi_tgt = scratch.xi_tgt_buf->data();
  float *cx = scratch.cx_buf->data();
  float *cx_comp = (allow_kahan_csr && scratch.cx_comp_buf != nullptr)
                       ? scratch.cx_comp_buf->data()
                       : nullptr;
  float *v_buf = scratch.v_buf->data();
  float *roi_c = roi_rows ? scratch.roi_c_buf->data() : nullptr;

  for (int j = 0; j < n_rows; ++j) {
    if (p.has_pre) {
      load_tgt_xi_row_scalar(ch, reader, tgt, tgt_x,
                             scratch.tgt_x_roi_buf->data(), j, nmt,
                             tgt_hist_slot, tgt_state_is_roi, xi_tgt);
    }
    std::fill_n(cx, static_cast<size_t>(nms), 0.0f);
    const int i0 = p.indptr[static_cast<size_t>(j)];
    const int i1 = p.indptr[static_cast<size_t>(j + 1)];
    const bool use_kahan_csr =
        (cx_comp != nullptr) && tgt.effective_compensated_f32 && ((i1 - i0) > 32);
    if (use_kahan_csr) {
      std::fill_n(cx_comp, static_cast<size_t>(nms), 0.0f);
    }
    for (int nz = i0; nz < i1; ++nz) {
      const int src_node = p.indices[static_cast<size_t>(nz)];
      const float wgt = p.weights[static_cast<size_t>(nz)];
      for (int m = 0; m < nms; ++m) {
        std::fill_n(v_buf, n_v, 0.0f);
        for (size_t cv = 0; cv < n_scv; ++cv) {
          v_buf[cv] = reader.read_edge(src_node, m, ch.src_cvars[cv],
                                       ch.hist_cvar_slots[cv], nz);
        }
        float edge_term = 0.0f;
        if (p.has_pre) {
          if (any_gT) v_buf[1] = (*scratch.gthr_buf)[static_cast<size_t>(m)];
          const int xi_m = (m < nmt) ? m : 0;
          tvb::cfun_pre<1>(cfun_id, v_buf, cfp, &xi_tgt[xi_m]);
          edge_term = wgt * v_buf[0];
        } else {
          float acc = 0.0f;
          for (size_t cv = 0; cv < n_scv; ++cv) acc += v_buf[cv];
          edge_term = wgt * acc;
        }
        if (use_kahan_csr) {
          tvb::math::compensated_add_f32(cx[m], cx_comp[m], edge_term);
        } else {
          cx[m] += edge_term;
        }
      }
    }
    if (use_kahan_csr) {
      for (int m = 0; m < nms; ++m) {
        cx[m] = tvb::math::compensated_value_f32(cx[m], cx_comp[m]);
      }
    }
    for (int m = 0; m < nms; ++m) {
      tvb::cfun_post<1>(cfun_id, &cx[m], cfp);
    }
    scatter_mode_mapped_row_f32(j, nms, nmt, cx, p.mode_map.data(),
                                p.scale * ch.target_scale, roi_rows, roi_c,
                                out);
  }
  if (roi_rows) {
    scatter_roi_rows_add_f32(nn_tgt, nmt, tgt.region_mapping, roi_c, out);
  }
}

inline void apply_scalar_projection(
    const CompiledNetwork &net, const CompiledProjection &p, uint64_t t_abs_cur,
    bool stage2, const std::vector<std::vector<float>> &hist_rings,
    const std::vector<std::vector<float>> &xi,
    const std::vector<std::vector<float>> &states,
    std::vector<std::vector<float>> &dst_coupling,
    ScalarProjectionScratch &scratch, bool allow_kahan_csr) {
  const size_t src_i = static_cast<size_t>(p.src_subnet);
  const size_t tgt_i = static_cast<size_t>(p.tgt_subnet);
  const CompiledSubnet &src = net.subnets[src_i];
  const CompiledSubnet &tgt = net.subnets[tgt_i];

  const float *src_ring = hist_rings[src_i].data();
  const float *src_xi = xi[src_i].data();
  const float *tgt_x = stage2 ? xi[tgt_i].data() : states[tgt_i].data();
  float *tgt_c = dst_coupling[tgt_i].data();

  const uint64_t hm1 = static_cast<uint64_t>(src.H_cap - 1u);
  const uint32_t k_src = src.K;
  const bool interp = (!stage2) && (k_src > 1u) && (!p.is_intra);
  const bool has_delay_interp =
      (p.delay_interp != DelayInterp::Nearest && !p.lengths.empty() &&
       p.cv > 0.0f && src.dt > 0.0);
  const bool src_is_roi = (src.hist_space == SpaceKind::RoiPooled);
  const int n_src_ring = src.hist_n_nodes;
  const int nn_tgt = tgt.n_nodes;
  const int nms = src.n_modes;
  const int nmt = tgt.n_modes;
  const float *cfp = p.coupling_params.data();

  if (stage2 && src_is_roi && !src.hist_cvars.empty()) {
    const size_t roi_modes =
        static_cast<size_t>(n_src_ring) * static_cast<size_t>(nms);
    scratch.src_xi_roi_buf->resize(src.hist_cvars.size() * roi_modes);
    for (size_t c = 0; c < src.hist_cvars.size(); ++c) {
      pool_svar_to_roi_f32(src, src_xi, src.hist_cvars[c],
                           scratch.src_xi_roi_buf->data() + c * roi_modes,
                           *scratch.roi_acc_buf);
    }
  }

  const ScalarSourceReader reader{
      src,
      p,
      net.profile,
      src_ring,
      src_xi,
      scratch.src_xi_roi_buf->data(),
      t_abs_cur,
      stage2,
      interp,
      has_delay_interp,
      src_is_roi,
      hm1,
      k_src,
      n_src_ring,
      nms,
  };

  for (const CompiledChannel &ch : p.channels) {
    float *out = tgt_c + static_cast<size_t>(ch.tgt_cvar) *
                             static_cast<size_t>(nn_tgt) *
                             static_cast<size_t>(nmt);
    const size_t n_scv = ch.src_cvars.size();

    if (p.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
      apply_presigmoidal_classic_dynamic_scalar(p, ch, tgt, reader, tgt_c, out,
                                                scratch);
      continue;
    }

    const bool is_ps_mosaic_dyn =
        (p.coupling_kind == CouplingKind::PreSigmoidalMosaicDynamic);
    const bool any_gT = is_ps_mosaic_dyn && (cfp[5] != 0.0f) && (n_scv >= 2u);
    if (any_gT) {
      compute_mosaic_global_threshold_scalar(p, ch, reader, *scratch.gthr_buf);
    }

    if (!stage2 && !has_delay_interp && nms == 1 && nmt == 1 && !p.has_pre &&
        n_scv == 1u && k_src == 1u) {
      apply_fast_nearest_1d_scalar(p, ch, src, tgt, src_ring, t_abs_cur, out,
                                   *scratch.roi_c_buf, allow_kahan_csr);
      continue;
    }

    apply_general_channel_scalar(p, ch, src, tgt, net.profile, stage2, any_gT,
                                 reader, tgt_x, out, scratch, allow_kahan_csr);
  }
}

}  // namespace tvb::ir::proj_detail
