#pragma once
/// @file tvb_monitor_ad.hpp
/// @brief Pure C++17 exact reverse-mode VJP kernels and undo-tape helpers for
///        all 5 TVB @ref tvb::ir::MonitorEngine variants (`PointMon`, `WindowAvgMon`,
///        `HrfBoldMon`, `BwMon`, `ProjectionMon`, and `AfferentCoupling*`).
///        Zero Python / nanobind dependencies.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "tvb_balloon_windkessel.hpp"
#include "../core/tvb_dual.hpp"
#include "../models/tvb_equations.hpp"
#include "tvb_monitor_engines.hpp"
#include "tvb_monitor_plan.hpp"

namespace tvb::ir::mon_ad {

/// @addtogroup tvb_sim
/// @{

// ---------------------------------------------------------------------------
// Templated Balloon-Windkessel (Stephan 2007) 10ms Advance for Dual<double, K>
// ---------------------------------------------------------------------------

/// @brief Templated 4-variable Balloon-Windkessel state for forward-mode `Dual` differentiation.
template <typename Scalar>
struct BwStateAd {
  Scalar signal;  ///< Vasodilatory signal `s` (`s^-1`).
  Scalar inflow;  ///< Normalized cerebral blood inflow `f_in`.
  Scalar volume;  ///< Normalized venous blood volume `v`.
  Scalar deoxy;   ///< Normalized deoxyhemoglobin content `q`.
};

/// @brief Evaluate Balloon-Windkessel ODE time derivative for scalar/dual @p x.
/// @tparam Scalar Differentiable scalar type (`double` or `Dual<double, K>`).
/// @param x Current hemodynamic state.
/// @param p Parameter array of length 10 matching `tvb::balloon_windkessel::Parameters`.
/// @param drive_per_s2 Held neural drive input (`s^-2`).
/// @param outflow_exponent Precomputed `1 / grubb_exponent`.
/// @param log_unextracted Precomputed `log1p(-resting_extraction)`.
/// @return Time derivative `dx/dt` in `BwStateAd<Scalar>`.
template <typename Scalar>
inline BwStateAd<Scalar> bw_derivative_ad(const BwStateAd<Scalar> &x,
                                          const Scalar *p,
                                          const Scalar &drive_per_s2,
                                          const Scalar &outflow_exponent,
                                          const Scalar &log_unextracted) {
  using ::tvb::ad::tvb_ad_expm1;
  using ::tvb::ad::tvb_ad_pow;
  // Parameter mapping (Parameters struct order):
  //   0=signal_decay_s, 1=flow_feedback_s2, 2=transit_time_s, 3=grubb_exponent,
  //   4=resting_extraction, 5=intravascular_ratio, 6=frequency_offset_hz,
  //   7=relaxation_rate_per_s, 8=echo_time_s, 9=resting_blood_volume
  const Scalar outflow = tvb_ad_pow(x.volume, outflow_exponent);
  const Scalar extraction = -tvb_ad_expm1(log_unextracted / x.inflow);
  return {
      drive_per_s2 - x.signal / p[0] - (x.inflow - Scalar(1.0)) / p[1],
      x.signal,
      (x.inflow - outflow) / p[2],
      (x.inflow * extraction / p[4] - outflow * x.deoxy / x.volume) / p[2],
  };
}

/// @brief Differentiable 10 ms RK4 Balloon-Windkessel step + Stephan (2007) BOLD readout.
/// @tparam Scalar Differentiable scalar type (`double` or `Dual<double, K>`).
/// @param state In/out hemodynamic state updated over 10 ms.
/// @param p Parameter array of length 10 matching `tvb::balloon_windkessel::Parameters`.
/// @param drive_per_s2 Held neural drive input (`s^-2`).
/// @param substeps Number of RK4 substeps dividing 10 ms.
/// @param bold_sum In/out BOLD signal accumulator incremented across substeps.
template <typename Scalar>
inline void bw_advance_10ms_ad(BwStateAd<Scalar> &state, const Scalar *p,
                               const Scalar &drive_per_s2, int substeps,
                               Scalar &bold_sum) {
  using ::tvb::ad::tvb_ad_log1p;
  const double h = 0.010 / static_cast<double>(substeps);
  const Scalar outflow_exponent = Scalar(1.0) / p[3];
  const Scalar log_unextracted = tvb_ad_log1p(-p[4]);
  const Scalar extraction_echo = p[4] * p[8];
  const Scalar k1 = Scalar(4.3) * p[6] * extraction_echo;
  const Scalar k2 = p[5] * p[7] * extraction_echo;
  const Scalar k3 = Scalar(1.0) - p[5];

  auto shift = [&](const BwStateAd<Scalar> &x, double dt_s,
                   const BwStateAd<Scalar> &s) -> BwStateAd<Scalar> {
    return {x.signal + Scalar(dt_s) * s.signal,
            x.inflow + Scalar(dt_s) * s.inflow,
            x.volume + Scalar(dt_s) * s.volume,
            x.deoxy + Scalar(dt_s) * s.deoxy};
  };

  BwStateAd<Scalar> x = state;
  Scalar sum = bold_sum;
  for (int i = 0; i < substeps; ++i) {
    const BwStateAd<Scalar> a =
        bw_derivative_ad(x, p, drive_per_s2, outflow_exponent, log_unextracted);
    const BwStateAd<Scalar> b = bw_derivative_ad(
        shift(x, 0.5 * h, a), p, drive_per_s2, outflow_exponent, log_unextracted);
    const BwStateAd<Scalar> c = bw_derivative_ad(
        shift(x, 0.5 * h, b), p, drive_per_s2, outflow_exponent, log_unextracted);
    const BwStateAd<Scalar> d = bw_derivative_ad(
        shift(x, h, c), p, drive_per_s2, outflow_exponent, log_unextracted);
    const double h6 = h / 6.0;
    x.signal =
        x.signal + Scalar(h6) * (a.signal + Scalar(2.0) * (b.signal + c.signal) + d.signal);
    x.inflow =
        x.inflow + Scalar(h6) * (a.inflow + Scalar(2.0) * (b.inflow + c.inflow) + d.inflow);
    x.volume =
        x.volume + Scalar(h6) * (a.volume + Scalar(2.0) * (b.volume + c.volume) + d.volume);
    x.deoxy =
        x.deoxy + Scalar(h6) * (a.deoxy + Scalar(2.0) * (b.deoxy + c.deoxy) + d.deoxy);

    sum = sum +
          p[9] * (k1 * (Scalar(1.0) - x.deoxy) +
                  k2 * (Scalar(1.0) - x.deoxy / x.volume) +
                  k3 * (Scalar(1.0) - x.volume));
  }
  state = x;
  bold_sum = sum;
}

// ---------------------------------------------------------------------------
// Per-Monitor Adjoint State & Step Undo Structures
// ---------------------------------------------------------------------------

/// @brief Per-monitor reverse-mode adjoint accumulator buffers.
struct MonitorAdjointState {
  int kind_tag = 0;        ///< Engine tag (`0=Point`, `1=WindowAvg`, `2=HrfBold`, `3=Bw`, `4=Projection`).
  uint64_t m_step = 0u;    ///< Current monitor step counter during reverse traversal.

  std::vector<double> adj_win_accum;      ///< Adjoint accumulator for `WindowAvgMon`.
  std::vector<double> adj_classic_stock;  ///< Adjoint circular stock for `ClassicZeroInitWindow`.

  std::vector<double> adj_hrf_stock;      ///< Adjoint HRF convolution stock `(S * src_elems)`.
  std::vector<double> adj_interim_stock;  ///< Adjoint 4 ms interim stock `(interim_istep * src_elems)`.

  std::vector<std::array<double, 4>> adj_bw_ode;  ///< Adjoint ODE states `(signal, inflow, volume, deoxy)` per node.
  std::vector<double> adj_bw_bold_sum;            ///< Adjoint BOLD accumulator per node.
  std::vector<double> adj_bw_drive;               ///< Adjoint 10 ms drive sum per node.

  std::vector<double> adj_proj_accum;     ///< Adjoint sensor accumulator `(n_voi * n_sensors)`.
};

/// @brief Minimal per-step monitor undo record captured during Revolve tape replay.
struct MonitorStepRecord {
  int emit_idx = -1;          ///< Emitted sample index if this step emitted, else `-1`.
  uint64_t m_step_after = 0u; ///< Monitor `m_step` immediately after the step.
  int pre_count = 0;          ///< Pre-step counter (`accum_count`, `interim_cnt`, or `drive_count`).

  bool did_push_hrf = false;            ///< True when `HrfBoldMon` rolled `hrf_stock` on this step.
  size_t hrf_push_row = 0u;             ///< Row index overwritten in `hrf_stock`.
  std::vector<double> hrf_prev_row;     ///< Prior contents of the overwritten `hrf_stock` row.
  std::vector<double> interim_prev_row; ///< Prior contents of the overwritten `interim_stock` row.

  bool did_bw_10ms = false;             ///< True when `BwMon` closed a 10 ms ODE window.
  bool did_bw_ready = false;            ///< True when the closed 10 ms window triggered BOLD emission.
  std::vector<BwNodeState> bw_pre_nodes;///< Pre-step `BwNodeState` snapshot when `did_bw_10ms` is true.

  bool did_proj_mul_nz = false;         ///< True when `ProjectionMon` emitted with multiplicative noise.
  std::vector<double> proj_pre_noise;   ///< Noiseless projection output `(n_voi, n_sensors)` before noise.
  std::vector<double> proj_raw_nz;      ///< Realized raw noise draws `(n_sensors, n_voi)`.
};

// ---------------------------------------------------------------------------
// Observation-Noise Scale Helpers Matching ProjectionMon::record
// ---------------------------------------------------------------------------

/// @brief Compute scalar observation-noise standard deviation for `(sensor s, voi v)`.
/// @param cm Compiled projection monitor configuration.
/// @param s 0-based sensor index.
/// @param v 0-based observed VOI index.
/// @return Noise scale factor `sqrt(2 * nsig)` (or `1.0` if `nsig` is empty).
inline double projection_obsnoise_sigma(const CompiledMonitor &cm, int s, int v) {
  const auto &nsig = cm.obsnoise.nsig;
  const size_t nsig_sz = nsig.size();
  const size_t out_elems =
      static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_sensors);
  if (nsig_sz == 1u) {
    return std::sqrt(2.0 * static_cast<double>(nsig[0]));
  } else if (nsig_sz == static_cast<size_t>(cm.n_sensors)) {
    return std::sqrt(2.0 * static_cast<double>(nsig[static_cast<size_t>(s)]));
  } else if (nsig_sz == static_cast<size_t>(cm.n_voi)) {
    return std::sqrt(2.0 * static_cast<double>(nsig[static_cast<size_t>(v)]));
  } else if (nsig_sz == out_elems) {
    const size_t idx_vs =
        static_cast<size_t>(v) * static_cast<size_t>(cm.n_sensors) +
        static_cast<size_t>(s);
    return std::sqrt(2.0 * static_cast<double>(nsig[idx_vs]));
  }
  return 1.0;
}

// ---------------------------------------------------------------------------
// Per-Engine Exact Forward Hook (Captures Minimal Undo Data Before Record)
// ---------------------------------------------------------------------------

/// @brief Snapshot minimal overwritten monitor slot(s) into @p rec before advancing @p eng.
/// @param eng Monitor engine prior to recording the step.
/// @param cm Compiled monitor configuration.
/// @param rec Destination undo record (`nullptr` is a no-op).
inline void capture_pre_step_monitor_undo(const MonitorEngine &eng,
                                          const CompiledMonitor &cm,
                                          MonitorStepRecord *rec) {
  if (rec == nullptr) return;
  rec->did_push_hrf = false;
  rec->did_bw_10ms = false;
  rec->did_bw_ready = false;
  rec->did_proj_mul_nz = false;
  rec->pre_count = 0;

  if (const auto *wm = std::get_if<WindowAvgMon>(&eng)) {
    rec->pre_count = wm->accum_count;
  } else if (const auto *hb = std::get_if<HrfBoldMon>(&eng)) {
    rec->pre_count = hb->interim_cnt_;
    const int ii = cm.interim_istep;
    const int S = static_cast<int>(cm.hrf_kernel.size());
    const size_t src_elems =
        static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
        static_cast<size_t>(cm.n_out_modes);
    const size_t slot_i = static_cast<size_t>(hb->interim_cnt_ % ii);
    if (src_elems > 0u) {
      std::copy_n(hb->interim_stock.data() + slot_i * src_elems, src_elems,
                  rec->interim_prev_row.begin());
    }
    if (hb->interim_cnt_ + 1 >= ii) {
      rec->did_push_hrf = true;
      const uint64_t next_m_step = hb->m_step + 1u;
      const int srow =
          static_cast<int>((next_m_step / static_cast<uint64_t>(ii)) %
                           static_cast<uint64_t>(S)) -
          1;
      const size_t sroww =
          (srow < 0) ? static_cast<size_t>(srow + S) : static_cast<size_t>(srow);
      rec->hrf_push_row = sroww;
      if (src_elems > 0u) {
        std::copy_n(hb->hrf_stock.data() + sroww * src_elems, src_elems,
                    rec->hrf_prev_row.begin());
      }
    }
  } else if (const auto *bw = std::get_if<BwMon>(&eng)) {
    rec->pre_count = bw->drive_count;
    if (bw->drive_count + 1 == cm.bw_drive_steps) {
      rec->did_bw_10ms = true;
      rec->did_bw_ready =
          ((bw->bold_endpoints + BwMon::kSubsteps) ==
           cm.bw_bold_steps * BwMon::kSubsteps);
      std::copy(bw->nodes.begin(), bw->nodes.end(), rec->bw_pre_nodes.begin());
    }
  } else if (const auto *pm = std::get_if<ProjectionMon>(&eng)) {
    rec->pre_count = pm->accum_count;
  }
}

/// @brief Capture noiseless projection accumulator prior to multiplicative observation noise.
/// @param pm Projection monitor engine prior to `record()`.
/// @param cm Compiled projection monitor configuration.
/// @param sample Current input sample `(n_voi, src_n_nodes, in_modes)`.
/// @param in_modes Number of modes in @p sample.
/// @param rec Destination undo record.
inline void capture_pre_proj_mul_nz(const ProjectionMon &pm,
                                    const CompiledMonitor &cm,
                                    const float *sample, int in_modes,
                                    MonitorStepRecord &rec) {
  if (!(pm.has_obsnoise && cm.obsnoise.kind == NoiseKind::Multiplicative &&
        pm.obs_rng_kind != RngKind::None)) {
    return;
  }
  const uint64_t next_m = pm.m_step + 1u;
  const bool ready =
      (cm.sample_mode == SampleMode::ClassicZeroInitWindow)
          ? ((next_m % static_cast<uint64_t>(cm.istep)) == 0u)
          : ((pm.accum_count + 1) == cm.istep);
  if (!ready) return;

  const int n_voi = cm.n_voi;
  const int n_nodes = cm.src_n_nodes;
  const int n_sensors = cm.n_sensors;
  const size_t out_elems =
      static_cast<size_t>(n_voi) * static_cast<size_t>(n_sensors);
  rec.did_proj_mul_nz = true;
  if (rec.proj_pre_noise.size() != out_elems) rec.proj_pre_noise.resize(out_elems);
  if (rec.proj_raw_nz.size() != out_elems) rec.proj_raw_nz.resize(out_elems);
  const double inv_istep = 1.0 / static_cast<double>(cm.istep);

  for (int v = 0; v < n_voi; ++v) {
    const float *sv = sample + static_cast<size_t>(v) * n_nodes * in_modes;
    for (int s = 0; s < n_sensors; ++s) {
      const float *gs = cm.gain.data() + static_cast<size_t>(s) * n_nodes;
      double dot = 0.0;
      for (int j = 0; j < n_nodes; ++j) {
        const float g = gs[j];
        if (g == 0.0f) continue;
        double x_sum = 0.0;
        if (in_modes == 1) {
          x_sum = static_cast<double>(sv[j]);
        } else {
          for (int m = 0; m < in_modes; ++m) {
            x_sum += static_cast<double>(sv[static_cast<size_t>(j) * in_modes + m]);
          }
        }
        dot += static_cast<double>(g) * x_sum;
      }
      const size_t idx_vs = static_cast<size_t>(v) * n_sensors + s;
      rec.proj_pre_noise[idx_vs] = (pm.accum[idx_vs] + dot) * inv_istep;
    }
  }
}

/// @brief Record realized multiplicative observation noise draw after `ProjectionMon::record`.
/// @param pm Projection monitor engine immediately after `record()`.
/// @param cm Compiled projection monitor configuration.
/// @param rec Undo record whose `proj_raw_nz` buffer is populated if `did_proj_mul_nz` is set.
inline void finalize_post_proj_mul_nz(const ProjectionMon &pm,
                                      const CompiledMonitor &cm,
                                      MonitorStepRecord &rec) {
  if (!rec.did_proj_mul_nz) return;
  const int n_sensors = cm.n_sensors;
  const int n_voi = cm.n_voi;
  const size_t out_elems =
      static_cast<size_t>(n_voi) * static_cast<size_t>(n_sensors);
  if (pm.noise_z_buf.size() < out_elems) return;

  const bool coloured = (cm.obsnoise.ntau > 0.0);
  const double dt_sqrt_lambda =
      coloured ? (cm.clock_dt * std::sqrt(1.0 / cm.obsnoise.ntau)) : 0.0;
  const double sqrt_dt = coloured ? 0.0 : std::sqrt(cm.clock_dt);

  for (int s = 0; s < n_sensors; ++s) {
    for (int v = 0; v < n_voi; ++v) {
      const size_t idx_sv = static_cast<size_t>(s) * n_voi + v;
      if (coloured) {
        // After record(), pm.ou_eta already holds the updated eta_k!
        rec.proj_raw_nz[idx_sv] = dt_sqrt_lambda * pm.ou_eta[idx_sv];
      } else {
        rec.proj_raw_nz[idx_sv] = sqrt_dt * pm.noise_z_buf[idx_sv];
      }
    }
  }
}

/// @}

}  // namespace tvb::ir::mon_ad
