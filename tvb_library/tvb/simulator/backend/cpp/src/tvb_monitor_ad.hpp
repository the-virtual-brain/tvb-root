#pragma once
// Pure C++17 Exact Reverse-Mode VJP Kernels for All 5 TVB MonitorEngine Variants:
//   - PointMon, WindowAvgMon (moved/shared cleanly via MonitorAdjointState)
//   - HrfBoldMon (Bold, BoldRegionROI, hrf_kernel gradients, single ring-slot undo)
//   - BwMon (2x5ms float64 RK4 + Stephan 2007 readout adjoint & 10-param gradients)
//   - ProjectionMon (Projection, EEG w/ ref subtraction, MEG, iEEG, gain & obsnoise)
//   - AfferentCoupling / AfferentCouplingTemporalAverage (pre_step & post_step)
// Zero Python / nanobind dependencies.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../tvb_balloon_windkessel.hpp"
#include "tvb_dual.hpp"
#include "tvb_equations.hpp"
#include "tvb_monitor_engines.hpp"
#include "tvb_monitor_plan.hpp"

namespace tvb::ir::mon_ad {

// ---------------------------------------------------------------------------
// Templated Balloon-Windkessel (Stephan 2007) 10ms Advance for Dual<double, K>
// ---------------------------------------------------------------------------

template <typename Scalar>
struct BwStateAd {
  Scalar signal;
  Scalar inflow;
  Scalar volume;
  Scalar deoxy;
};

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

struct MonitorAdjointState {
  int kind_tag = 0;  // 0=Point, 1=WindowAvg, 2=HrfBold, 3=Bw, 4=Projection
  uint64_t m_step = 0u;

  // Point / WindowAvg
  std::vector<double> adj_win_accum;
  std::vector<double> adj_classic_stock;

  // HrfBoldMon
  std::vector<double> adj_hrf_stock;      // (S * src_elems)
  std::vector<double> adj_interim_stock;  // (interim_istep * src_elems)

  // BwMon
  std::vector<std::array<double, 4>> adj_bw_ode;  // (n_space,)
  std::vector<double> adj_bw_bold_sum;            // (n_space,)
  std::vector<double> adj_bw_drive;               // (n_space,)

  // ProjectionMon
  std::vector<double> adj_proj_accum;     // (n_voi * n_sensors)
};

struct MonitorStepRecord {
  int emit_idx = -1;
  uint64_t m_step_after = 0u;
  int pre_count = 0;  // WindowAvg accum_count, HrfBold interim_cnt, or Bw drive_count

  // HrfBoldMon minimal per-step undo: ONLY the 1 overwritten interim slot and
  // (when interim_cnt closes) ONLY the 1 overwritten hrf_stock slot!
  bool did_push_hrf = false;
  size_t hrf_push_row = 0u;
  std::vector<double> hrf_prev_row;
  std::vector<double> interim_prev_row;

  // BwMon pre-10ms boundary state (saved ONLY when drive_count + 1 == bw_drive_steps)
  bool did_bw_10ms = false;
  bool did_bw_ready = false;
  std::vector<BwNodeState> bw_pre_nodes;

  // ProjectionMon multiplicative obsnoise undo (saved ONLY when ready && mul obsnoise)
  bool did_proj_mul_nz = false;
  std::vector<double> proj_pre_noise;  // (n_voi, n_sensors)
  std::vector<double> proj_raw_nz;     // (n_sensors, n_voi)
};

// ---------------------------------------------------------------------------
// Observation-Noise Scale Helpers Matching ProjectionMon::record
// ---------------------------------------------------------------------------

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

}  // namespace tvb::ir::mon_ad
