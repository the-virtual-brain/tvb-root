#pragma once
/// @file tvb_monitor_engines.hpp
/// @brief Pure C++17 decomposed std::variant policy monitor engines for TVB C++ v2.
/// All mutable monitor accumulators, HRF stocks, Balloon-Windkessel RK4 states,
/// and observation-noise RNG/OU states live here (never in MonitorPlan).
/// Zero Python / nanobind dependencies.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "tvb_balloon_windkessel.hpp"
#include "../core/tvb_rng.hpp"
#include "../models/tvb_equations.hpp"
#include "tvb_monitor_plan.hpp"

namespace tvb::ir {

/// @addtogroup tvb_sim
/// @{

// ---------------------------------------------------------------------------
// Monitor drain output payload (shared with IrRunner)
// ---------------------------------------------------------------------------

/// @brief Output buffer accumulated when draining a simulation monitor engine.
struct DrainOutput {
  std::vector<double> times; ///< Emitted sample timestamps in milliseconds (`length == n_emit`).
  std::vector<float> data;   ///< Row-major float32 samples `(n_emit, n_voi, n_space, n_modes)`.
  int n_emit = 0;            ///< Number of emitted time samples.
  int n_voi = 0;             ///< Number of observed variables of interest.
  int n_space = 0;           ///< Number of spatial channels/sensors/ROIs.
  int n_modes = 1;           ///< Number of output modes per node.
};

/// @brief Allocate an empty DrainOutput pre-populated with monitor dimensions.
/// @param cm Compiled monitor specification.
/// @return Initialized DrainOutput container.
inline DrainOutput init_drain_output(const CompiledMonitor &cm) {
  DrainOutput out;
  out.n_emit = 0;
  out.n_voi = cm.n_voi;
  out.n_space = cm.n_space;
  out.n_modes = cm.n_out_modes;
  return out;
}

namespace mon_detail {

inline double point_timestamp(const CompiledMonitor &cm, uint64_t step) {
  const double dt = cm.mosaic_legacy_timestamps
                        ? static_cast<double>(static_cast<float>(cm.clock_dt))
                        : cm.clock_dt;
  return static_cast<double>(step) * dt + cm.t0_offset;
}

inline double window_midpoint_timestamp(const CompiledMonitor &cm,
                                        uint64_t step) {
  if (cm.mosaic_legacy_timestamps) {
    return (static_cast<double>(step) -
            0.5 * static_cast<double>(cm.istep - 1)) *
               static_cast<double>(static_cast<float>(cm.clock_dt)) +
           cm.t0_offset;
  }
  return (static_cast<double>(step) - 0.5 * static_cast<double>(cm.istep)) *
             cm.clock_dt +
         cm.t0_offset;
}

inline int steps_to_next_modulo_emit(uint64_t next_tick_1based, int istep) {
  if (istep <= 1) return 1;
  const uint64_t tick = (next_tick_1based > 0u) ? next_tick_1based : 1u;
  const uint64_t period = static_cast<uint64_t>(istep);
  const uint64_t rem = tick % period;
  if (rem == 0u) return 1;
  return static_cast<int>(1u + (period - rem));
}

inline void append_emission(DrainOutput &out, double timestamp,
                            const float *vals, size_t count) {
  out.times.push_back(timestamp);
  if (count > 0u) {
    out.data.insert(out.data.end(), vals, vals + count);
  }
  out.n_emit += 1;
}

inline void fill_philox_normals_f64(double *out, size_t n, uint64_t key64,
                                    uint64_t step_idx, uint32_t stream_id) {
  if (!out || n == 0u) return;
  const uint32_t c0 = static_cast<uint32_t>(step_idx & 0xFFFFFFFFull);
  const uint32_t c1 = static_cast<uint32_t>(step_idx >> 32);
  const std::array<uint32_t, 2> key = {
      static_cast<uint32_t>(key64 & 0xFFFFFFFFull),
      static_cast<uint32_t>(key64 >> 32)};
  size_t blk = 0u;
  size_t i = 0u;
  while (i < n) {
    const std::array<uint32_t, 4> ctr = {
        c0, c1, static_cast<uint32_t>(blk), stream_id};
    const auto z = tvb::philox4x32_normals(ctr, key);
    for (int q = 0; q < 4 && i < n; ++q, ++i) {
      out[i] = static_cast<double>(z[static_cast<size_t>(q)]);
    }
    ++blk;
  }
}

// Canonical little-endian binary writer/reader helpers for MonitorEngine state.
struct BinWriter {
  std::vector<uint8_t> &buf;

  void push_u32(uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
  }
  void push_i32(int32_t v) { push_u32(static_cast<uint32_t>(v)); }
  void push_u64(uint64_t v) {
    for (int sh = 0; sh < 64; sh += 8) {
      buf.push_back(static_cast<uint8_t>((v >> sh) & 0xFFu));
    }
  }
  void push_f32(float f) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(float));
    push_u32(bits);
  }
  void push_f64(double d) {
    uint64_t bits = 0u;
    std::memcpy(&bits, &d, sizeof(double));
    push_u64(bits);
  }
  void push_f32_vec(const std::vector<float> &vec) {
    push_u64(static_cast<uint64_t>(vec.size()));
    for (float f : vec) push_f32(f);
  }
  void push_f64_vec(const std::vector<double> &vec) {
    push_u64(static_cast<uint64_t>(vec.size()));
    for (double d : vec) push_f64(d);
  }
};

struct BinReader {
  const uint8_t *data;
  size_t len;
  size_t &off;

  void require_bytes(size_t need, const char *ctx) const {
    if (data == nullptr || off > len || need > len - off) {
      throw std::invalid_argument(
          std::string("deserialize_monitor_engine: truncated while reading ") +
          ctx);
    }
  }
  uint32_t read_u32(const char *ctx) {
    require_bytes(4u, ctx);
    const uint32_t v =
        static_cast<uint32_t>(data[off]) |
        (static_cast<uint32_t>(data[off + 1u]) << 8) |
        (static_cast<uint32_t>(data[off + 2u]) << 16) |
        (static_cast<uint32_t>(data[off + 3u]) << 24);
    off += 4u;
    return v;
  }
  int32_t read_i32(const char *ctx) {
    return static_cast<int32_t>(read_u32(ctx));
  }
  uint64_t read_u64(const char *ctx) {
    require_bytes(8u, ctx);
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) {
      v |= static_cast<uint64_t>(data[off + static_cast<size_t>(i)]) << (8 * i);
    }
    off += 8u;
    return v;
  }
  float read_f32(const char *ctx) {
    const uint32_t bits = read_u32(ctx);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
  }
  double read_f64(const char *ctx) {
    const uint64_t bits = read_u64(ctx);
    double d = 0.0;
    std::memcpy(&d, &bits, sizeof(double));
    return d;
  }
  std::vector<float> read_f32_vec(const char *ctx) {
    const uint64_t count = read_u64(ctx);
    if (count > (len - off) / 4u) {
      throw std::invalid_argument(
          std::string("deserialize_monitor_engine: invalid vector length for ") +
          ctx);
    }
    std::vector<float> vec(static_cast<size_t>(count));
    for (size_t i = 0; i < vec.size(); ++i) vec[i] = read_f32(ctx);
    return vec;
  }
  std::vector<double> read_f64_vec(const char *ctx) {
    const uint64_t count = read_u64(ctx);
    if (count > (len - off) / 8u) {
      throw std::invalid_argument(
          std::string("deserialize_monitor_engine: invalid vector length for ") +
          ctx);
    }
    std::vector<double> vec(static_cast<size_t>(count));
    for (size_t i = 0; i < vec.size(); ++i) vec[i] = read_f64(ctx);
    return vec;
  }
};

}  // namespace mon_detail

// ---------------------------------------------------------------------------
// 1. PointMon: Raw, SubSample, AfferentCoupling, Point Global/SpatialAverage
//    Input `sample` shape: (cm.n_voi, cm.n_space, cm.n_out_modes)
// ---------------------------------------------------------------------------

/// @brief Pointwise sampling monitor engine (`Raw`, `SubSample`, `AfferentCoupling`, point averages).
/// Input `sample` shape: `(cm.n_voi, cm.n_space, cm.n_out_modes)`.
struct PointMon {
  uint64_t m_step = 0u; ///< Total monitor ticks processed.
  int istep_ = 1;       ///< Cached emission cadence in monitor ticks.

  /// @brief Compute steps remaining until next emission using cached @ref istep_.
  /// @param next_tick_1based 1-based next tick (`0` uses `m_step + 1`).
  /// @return Positive step count until the next emission.
  int steps_to_next_emit(uint64_t next_tick_1based) const {
    const uint64_t tick =
        (next_tick_1based > 0u) ? next_tick_1based : (m_step + 1u);
    return mon_detail::steps_to_next_modulo_emit(tick, istep_);
  }

  /// @brief Compute steps remaining until next emission using @p cm.istep.
  /// @param cm Compiled monitor configuration.
  /// @param next_tick_1based 1-based next tick (`0` uses `m_step + 1`).
  /// @return Positive step count until the next emission.
  int steps_to_next_emit(const CompiledMonitor &cm,
                         uint64_t next_tick_1based) const {
    const uint64_t tick =
        (next_tick_1based > 0u) ? next_tick_1based : (m_step + 1u);
    return mon_detail::steps_to_next_modulo_emit(tick, cm.istep);
  }

  /// @brief Record one input sample and emit whenever `m_step % cm.istep == 0`.
  /// @param cm Compiled monitor configuration.
  /// @param sample Input sample `(cm.n_voi, cm.n_space, cm.n_out_modes)`.
  /// @param out Output drain buffer receiving emitted timestamps and samples.
  /// @throws std::invalid_argument If @p sample is null when `sample_elems > 0`.
  void record(const CompiledMonitor &cm, const float *sample,
              DrainOutput &out) {
    ++m_step;
    if (cm.istep > 1 && (m_step % static_cast<uint64_t>(cm.istep)) != 0u) {
      return;
    }
    const size_t sample_elems =
        static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_space) *
        static_cast<size_t>(cm.n_out_modes);
    if (sample_elems > 0u && sample == nullptr) {
      throw std::invalid_argument("PointMon::record: sample must not be null");
    }
    const double ts = mon_detail::point_timestamp(cm, m_step);
    mon_detail::append_emission(out, ts, sample, sample_elems);
  }
};

// ---------------------------------------------------------------------------
// 2. WindowAvgMon: WindowAverage & ClassicZeroInitWindow for TemporalAverage,
//    GlobalAverage, SpatialAverage, AfferentCouplingTemporalAverage
//    Input `sample` shape: (cm.n_voi, cm.n_space, cm.n_out_modes)
// ---------------------------------------------------------------------------

/// @brief Serializable accumulator state snapshot for windowed-average monitors.
struct WindowAvgState {
  std::vector<double> accum; ///< Running sum over the open averaging window (`sample_elems`).
  int accum_count = 0;       ///< Number of samples accumulated in the open window (`[0, istep)`).
  uint64_t m_step = 0u;      ///< Total monitor ticks processed.
};

/// @brief Windowed-average monitor engine (`TemporalAverage`, `GlobalAverage`, `SpatialAverage`, `AfferentCouplingTemporalAverage`).
struct WindowAvgMon {
  uint64_t m_step = 0u;                              ///< Total monitor ticks processed.
  int accum_count = 0;                               ///< Samples accumulated in the current window (`WindowAverage`).
  int istep_ = 1;                                    ///< Cached averaging window length in monitor ticks.
  bool flush_partial_tail_ = false;                  ///< Cached partial-tail flush policy.
  SampleMode sample_mode_ = SampleMode::WindowAverage; ///< Active windowing mode.
  std::vector<double> accum;          ///< Running sum buffer of length `sample_elems` for `WindowAverage`.
  std::vector<float> classic_stock;   ///< Circular stock `(istep, sample_elems)` for `ClassicZeroInitWindow`.
  std::vector<float> emit_buf;        ///< Reusable emission scratch buffer (not serialized).

  /// @brief Restore classic zero-init stock buffer and step counter.
  /// @param stock Replacement stock buffer of size `istep * sample_elems`.
  /// @param len Element count of @p stock.
  /// @param step Monitor step counter `m_step`.
  /// @throws std::invalid_argument If monitor mode is not `ClassicZeroInitWindow` or length mismatches.
  void set_classic_stock(const float *stock, size_t len, uint64_t step) {
    if (classic_stock.empty()) {
      throw std::invalid_argument(
          "WindowAvgMon::set_classic_stock: monitor does not use ClassicZeroInitWindow");
    }
    if (stock == nullptr || len != classic_stock.size()) {
      throw std::invalid_argument(
          "WindowAvgMon::set_classic_stock: stock pointer or length mismatch");
    }
    std::copy(stock, stock + len, classic_stock.begin());
    m_step = step;
  }

  /// @brief Borrow internal classic circular stock buffer.
  /// @return Const reference to @ref classic_stock.
  const std::vector<float> &export_classic_stock() const {
    return classic_stock;
  }

  /// @brief Export current open-window accumulator state.
  /// @return Snapshot of `accum`, `accum_count`, and `m_step`.
  WindowAvgState export_window_state() const {
    return WindowAvgState{accum, accum_count, m_step};
  }

  /// @brief Restore open-window accumulator state from @p st.
  /// @param st Validated @ref WindowAvgState snapshot.
  /// @throws std::invalid_argument If mode is `ClassicZeroInitWindow`, lengths mismatch, or values are invalid.
  void set_window_state(const WindowAvgState &st) {
    if (sample_mode_ == SampleMode::ClassicZeroInitWindow) {
      throw std::invalid_argument(
          "WindowAvgMon::set_window_state: monitor uses ClassicZeroInitWindow");
    }
    if (st.accum.size() != accum.size()) {
      throw std::invalid_argument(
          "WindowAvgMon::set_window_state: accum size mismatch");
    }
    if (st.accum_count < 0 || (istep_ > 0 && st.accum_count >= istep_)) {
      throw std::invalid_argument(
          "WindowAvgMon::set_window_state: accum_count must be in [0, istep)");
    }
    for (double v : st.accum) {
      if (!std::isfinite(v)) {
        throw std::invalid_argument(
            "WindowAvgMon::set_window_state: accum entries must be finite");
      }
    }
    accum = st.accum;
    accum_count = st.accum_count;
    m_step = st.m_step;
  }

  /// @brief Compute steps remaining until next emission using cached @ref istep_.
  /// @param next_tick_1based 1-based next tick (`0` uses `m_step + 1`).
  /// @return Positive step count until the next emission.
  int steps_to_next_emit(uint64_t next_tick_1based) const {
    if (sample_mode_ == SampleMode::ClassicZeroInitWindow) {
      const uint64_t tick =
          (next_tick_1based > 0u) ? next_tick_1based : (m_step + 1u);
      return mon_detail::steps_to_next_modulo_emit(tick, istep_);
    }
    const int rem = istep_ - accum_count;
    return (rem >= 1) ? rem : 1;
  }

  /// @brief Compute steps remaining until next emission using @p cm.istep.
  /// @param cm Compiled monitor configuration.
  /// @param next_tick_1based 1-based next tick (`0` uses `m_step + 1`).
  /// @return Positive step count until the next emission.
  int steps_to_next_emit(const CompiledMonitor &cm,
                         uint64_t next_tick_1based) const {
    if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
      const uint64_t tick =
          (next_tick_1based > 0u) ? next_tick_1based : (m_step + 1u);
      return mon_detail::steps_to_next_modulo_emit(tick, cm.istep);
    }
    const int rem = cm.istep - accum_count;
    return (rem >= 1) ? rem : 1;
  }

  /// @brief Accumulate one input sample and emit window average when window closes.
  /// @param cm Compiled monitor configuration.
  /// @param sample Input sample `(cm.n_voi, cm.n_space, cm.n_out_modes)`.
  /// @param out Output drain buffer receiving emitted timestamps and averages.
  /// @throws std::invalid_argument If @p sample is null when `sample_elems > 0`.
  void record(const CompiledMonitor &cm, const float *sample,
              DrainOutput &out) {
    const size_t sample_elems =
        static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_space) *
        static_cast<size_t>(cm.n_out_modes);
    if (sample_elems > 0u && sample == nullptr) {
      throw std::invalid_argument("WindowAvgMon::record: sample must not be null");
    }
    ++m_step;

    if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
      const uint64_t rem = m_step % static_cast<uint64_t>(cm.istep);
      const size_t slot = (rem == 0u) ? static_cast<size_t>(cm.istep - 1)
                                      : static_cast<size_t>(rem - 1u);
      float *stock_row = classic_stock.data() + slot * sample_elems;
      if (sample_elems > 0u) {
        std::copy(sample, sample + sample_elems, stock_row);
      }
      if (rem == 0u) {
        emit_buf.resize(sample_elems);
        const double inv = 1.0 / static_cast<double>(cm.istep);
        for (size_t k = 0; k < sample_elems; ++k) {
          double acc = 0.0;
          for (int r = 0; r < cm.istep; ++r) {
            acc += static_cast<double>(
                classic_stock[static_cast<size_t>(r) * sample_elems + k]);
          }
          emit_buf[k] = static_cast<float>(acc * inv);
        }
        const double ts = mon_detail::window_midpoint_timestamp(cm, m_step);
        mon_detail::append_emission(out, ts, emit_buf.data(), sample_elems);
      }
      return;
    }

    // SampleMode::WindowAverage
    for (size_t k = 0; k < sample_elems; ++k) {
      accum[k] += static_cast<double>(sample[k]);
    }
    accum_count += 1;
    if (accum_count == cm.istep) {
      emit_buf.resize(sample_elems);
      const double inv = 1.0 / static_cast<double>(cm.istep);
      for (size_t k = 0; k < sample_elems; ++k) {
        emit_buf[k] = static_cast<float>(accum[k] * inv);
      }
      const double ts = mon_detail::window_midpoint_timestamp(cm, m_step);
      mon_detail::append_emission(out, ts, emit_buf.data(), sample_elems);
      std::fill(accum.begin(), accum.end(), 0.0);
      accum_count = 0;
    }
  }

  /// @brief Non-destructively emit a partial trailing window average when `flush_partial_tail` is enabled.
  /// @param cm Compiled monitor configuration.
  /// @param out Output drain buffer receiving the flushed tail sample.
  void finalize(const CompiledMonitor &cm, DrainOutput &out) {
    if (!flush_partial_tail_ || !cm.flush_partial_tail ||
        sample_mode_ == SampleMode::ClassicZeroInitWindow || accum_count <= 0) {
      return;
    }
    const size_t sample_elems =
        static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_space) *
        static_cast<size_t>(cm.n_out_modes);
    emit_buf.resize(sample_elems);
    const double inv = 1.0 / static_cast<double>(accum_count);
    for (size_t k = 0; k < sample_elems; ++k) {
      emit_buf[k] = static_cast<float>(accum[k] * inv);
    }
    const double dt_eff =
        cm.mosaic_legacy_timestamps
            ? static_cast<double>(static_cast<float>(cm.clock_dt))
            : cm.clock_dt;
    const double ts = (static_cast<double>(m_step) -
                       0.5 * static_cast<double>(accum_count - 1)) *
                          dt_eff +
                      cm.t0_offset;
    // Non-destructive partial-tail emit: preserve accum and accum_count so
    // snapshot() / restore_full() retain exact open-window state.
    mon_detail::append_emission(out, ts, emit_buf.data(), sample_elems);
  }
};

// ---------------------------------------------------------------------------
// 3. HrfBoldMon: Bold & BoldRegionROI (4 ms interim stock -> HRF convolution)
//    Input `sample` shape: (cm.n_voi, cm.src_n_nodes, cm.n_out_modes)
//    Output shape:         (cm.n_voi, cm.n_space, cm.n_out_modes)
//      (where cm.n_space == cm.src_n_nodes for Bold, cm.n_rois for BoldRegionROI)
//    VOI selection is applied ONCE by the caller; never double-indexed here.
// ---------------------------------------------------------------------------

/// @brief Hemodynamic response function (HRF) convolution BOLD monitor engine (`Bold`, `BoldRegionROI`).
struct HrfBoldMon {
  uint64_t m_step = 0u;               ///< Total monitor ticks processed.
  int istep_ = 1;                     ///< Cached emission cadence in monitor ticks.
  int interim_istep_ = 1;             ///< Cached monitor ticks per 4 ms interim HRF block.
  int interim_cnt_ = 0;               ///< Samples accumulated in the current interim block.
  std::vector<double> interim_stock;  ///< 4 ms interim stock `(interim_istep, n_voi, src_n_nodes, n_out_modes)`.
  std::vector<double> hrf_stock;      ///< Circular HRF stock `(hrf_len, n_voi, src_n_nodes, n_out_modes)`.
  std::vector<double> roi_acc_buf;    ///< Reusable ROI-averaging scratch buffer (`BoldRegionROI`).
  std::vector<float> emit_buf;        ///< Reusable emission scratch buffer.

  /// @brief Replace HRF stock buffer and update @ref m_step and @ref interim_cnt_.
  /// @param stock Replacement HRF stock buffer of size `hrf_len * src_elems`.
  /// @param len Element count of @p stock.
  /// @param step Restored monitor step counter.
  /// @throws std::invalid_argument On null pointer (when `len > 0`) or length mismatch.
  void set_bold_stock(const double *stock, size_t len, uint64_t step) {
    if ((len > 0u && stock == nullptr) || len != hrf_stock.size()) {
      throw std::invalid_argument(
          "HrfBoldMon::set_bold_stock: stock pointer or length mismatch");
    }
    if (len > 0u) {
      std::copy(stock, stock + len, hrf_stock.begin());
    }
    m_step = step;
    interim_cnt_ =
        (interim_istep_ > 0)
            ? static_cast<int>(step % static_cast<uint64_t>(interim_istep_))
            : 0;
  }

  /// @brief Replace 4 ms interim stock buffer (float64 overload).
  /// @param buf Replacement interim stock buffer of size `interim_istep * src_elems`.
  /// @param len Element count of @p buf.
  /// @throws std::invalid_argument On null pointer (when `len > 0`) or length mismatch.
  void set_interim_stock(const double *buf, size_t len) {
    if ((len > 0u && buf == nullptr) || len != interim_stock.size()) {
      throw std::invalid_argument(
          "HrfBoldMon::set_interim_stock: buffer pointer or length mismatch");
    }
    if (len > 0u) {
      std::copy(buf, buf + len, interim_stock.begin());
    }
  }

  /// @brief Replace 4 ms interim stock buffer (float32 overload).
  /// @copydetails set_interim_stock(const double*, size_t)
  void set_interim_stock(const float *buf, size_t len) {
    if ((len > 0u && buf == nullptr) || len != interim_stock.size()) {
      throw std::invalid_argument(
          "HrfBoldMon::set_interim_stock: buffer pointer or length mismatch");
    }
    for (size_t i = 0; i < len; ++i) {
      interim_stock[i] = static_cast<double>(buf[i]);
    }
  }

  /// @brief Atomically restore HRF stock, interim stock, step counter, and interim count (float64 overload).
  /// @param hrf_buf HRF stock buffer (`hrf_stock.size()`).
  /// @param hrf_len Element count of @p hrf_buf.
  /// @param interim_buf Interim stock buffer (`interim_stock.size()`).
  /// @param interim_len Element count of @p interim_buf.
  /// @param step Monitor step counter to restore.
  /// @param interim_cnt Explicit interim sample count (`-1` derives from `step % interim_istep_`).
  /// @throws std::invalid_argument On pointer/length mismatch or out-of-range @p interim_cnt.
  void set_bold_state(const double *hrf_buf, size_t hrf_len,
                      const double *interim_buf, size_t interim_len,
                      uint64_t step, int interim_cnt = -1) {
    if ((hrf_len > 0u && hrf_buf == nullptr) || hrf_len != hrf_stock.size()) {
      throw std::invalid_argument(
          "HrfBoldMon::set_bold_state: hrf_stock pointer or length mismatch");
    }
    if ((interim_len > 0u && interim_buf == nullptr) ||
        interim_len != interim_stock.size()) {
      throw std::invalid_argument(
          "HrfBoldMon::set_bold_state: interim_stock pointer or length mismatch");
    }
    if (interim_cnt < -1 ||
        (interim_cnt >= 0 && interim_istep_ > 0 &&
         interim_cnt >= interim_istep_)) {
      throw std::invalid_argument(
          "HrfBoldMon::set_bold_state: interim_cnt must be -1 or in [0, interim_istep)");
    }
    if (hrf_len > 0u) {
      std::copy(hrf_buf, hrf_buf + hrf_len, hrf_stock.begin());
    }
    if (interim_len > 0u) {
      std::copy(interim_buf, interim_buf + interim_len, interim_stock.begin());
    }
    m_step = step;
    interim_cnt_ =
        (interim_cnt >= 0)
            ? interim_cnt
            : ((interim_istep_ > 0)
                   ? static_cast<int>(step %
                                      static_cast<uint64_t>(interim_istep_))
                   : 0);
  }

  /// @brief Atomically restore HRF stock, interim stock, step counter, and interim count (float32 overload).
  /// @copydetails set_bold_state(const double*, size_t, const double*, size_t, uint64_t, int)
  void set_bold_state(const float *hrf_buf, size_t hrf_len,
                      const float *interim_buf, size_t interim_len,
                      uint64_t step, int interim_cnt = -1) {
    if ((hrf_len > 0u && hrf_buf == nullptr) || hrf_len != hrf_stock.size()) {
      throw std::invalid_argument(
          "HrfBoldMon::set_bold_state: hrf_stock pointer or length mismatch");
    }
    if ((interim_len > 0u && interim_buf == nullptr) ||
        interim_len != interim_stock.size()) {
      throw std::invalid_argument(
          "HrfBoldMon::set_bold_state: interim_stock pointer or length mismatch");
    }
    if (interim_cnt < -1 ||
        (interim_cnt >= 0 && interim_istep_ > 0 &&
         interim_cnt >= interim_istep_)) {
      throw std::invalid_argument(
          "HrfBoldMon::set_bold_state: interim_cnt must be -1 or in [0, interim_istep)");
    }
    for (size_t i = 0; i < hrf_len; ++i) {
      hrf_stock[i] = static_cast<double>(hrf_buf[i]);
    }
    for (size_t i = 0; i < interim_len; ++i) {
      interim_stock[i] = static_cast<double>(interim_buf[i]);
    }
    m_step = step;
    interim_cnt_ =
        (interim_cnt >= 0)
            ? interim_cnt
            : ((interim_istep_ > 0)
                   ? static_cast<int>(step %
                                      static_cast<uint64_t>(interim_istep_))
                   : 0);
  }

  /// @brief Borrow internal HRF convolution stock buffer.
  /// @return Const reference to @ref hrf_stock.
  const std::vector<double> &export_bold_stock() const { return hrf_stock; }
  /// @brief Borrow internal 4 ms interim stock buffer.
  /// @return Const reference to @ref interim_stock.
  const std::vector<double> &export_interim_stock() const {
    return interim_stock;
  }
  /// @brief Return current monitor step counter.
  /// @return Step count @ref m_step.
  uint64_t step() const { return m_step; }
  /// @brief Return samples accumulated in the active 4 ms interim slot.
  /// @return Interim sample count @ref interim_cnt_.
  int interim_count() const { return interim_cnt_; }

  /// @brief Compute steps remaining until next emission using cached @ref istep_.
  /// @param next_tick_1based 1-based next tick (`0` uses `m_step + 1`).
  /// @return Positive step count until the next emission.
  int steps_to_next_emit(uint64_t next_tick_1based) const {
    const uint64_t tick =
        (next_tick_1based > 0u) ? next_tick_1based : (m_step + 1u);
    return mon_detail::steps_to_next_modulo_emit(tick, istep_);
  }

  /// @brief Compute steps remaining until next emission using @p cm.istep.
  /// @param cm Compiled monitor configuration.
  /// @param next_tick_1based 1-based next tick (`0` uses `m_step + 1`).
  /// @return Positive step count until the next emission.
  int steps_to_next_emit(const CompiledMonitor &cm,
                         uint64_t next_tick_1based) const {
    const uint64_t tick =
        (next_tick_1based > 0u) ? next_tick_1based : (m_step + 1u);
    return mon_detail::steps_to_next_modulo_emit(tick, cm.istep);
  }

  /// @brief Record one neural sample into interim stock, update HRF stock every 4 ms, and convolve on emit.
  /// @param cm Compiled monitor configuration.
  /// @param sample Input sample `(cm.n_voi, cm.src_n_nodes, cm.n_out_modes)`.
  /// @param out Output drain buffer receiving emitted BOLD timestamps and samples.
  /// @throws std::invalid_argument On invalid HRF config or null @p sample when `src_elems > 0`.
  void record(const CompiledMonitor &cm, const float *sample,
              DrainOutput &out) {
    const int ii = cm.interim_istep;
    const int S = static_cast<int>(cm.hrf_kernel.size());
    if (ii <= 0 || S <= 0) {
      throw std::invalid_argument("HrfBoldMon::record: invalid Bold stock config");
    }
    const size_t src_elems =
        static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
        static_cast<size_t>(cm.n_out_modes);
    if (src_elems > 0u && sample == nullptr) {
      throw std::invalid_argument("HrfBoldMon::record: sample must not be null");
    }

    ++m_step;

    // 1. Write sample into _interim_stock[interim_cnt_] (matching TVB Bold.sample
    //    and honoring restored interim_cnt_ from set_bold_state).
    const size_t slot_i = static_cast<size_t>(interim_cnt_ % ii);
    double *interim_dst = interim_stock.data() + slot_i * src_elems;
    for (size_t e = 0; e < src_elems; ++e) {
      interim_dst[e] = static_cast<double>(sample[e]);
    }
    interim_cnt_ += 1;

    // 2. Every interim_istep steps, push mean(_interim_stock) into
    //    _stock[((step // ii % S) - 1)].
    if (interim_cnt_ >= ii) {
      interim_cnt_ = 0;
      const int srow =
          static_cast<int>((m_step / static_cast<uint64_t>(ii)) %
                           static_cast<uint64_t>(S)) -
          1;
      const size_t sroww =
          (srow < 0) ? static_cast<size_t>(srow + S) : static_cast<size_t>(srow);
      double *stock_dst = hrf_stock.data() + sroww * src_elems;
      const double inv_ii = 1.0 / static_cast<double>(ii);
      for (size_t e = 0; e < src_elems; ++e) {
        double acc = 0.0;
        for (int q = 0; q < ii; ++q) {
          acc += interim_stock[static_cast<size_t>(q) * src_elems + e];
        }
        stock_dst[e] = acc * inv_ii;
      }
    }

    // 3. On monitor period, convolve rolled HRF kernel with _stock and emit at
    //    endpoint timestamp `m_step * clock_dt + t0_offset`.
    if ((m_step % static_cast<uint64_t>(cm.istep)) == 0u) {
      const int r =
          static_cast<int>((m_step / static_cast<uint64_t>(ii)) %
                           static_cast<uint64_t>(S)) -
          1;
      const double ts = static_cast<double>(m_step) * cm.clock_dt + cm.t0_offset;

      if (cm.kind == MonitorKind::Bold) {
        emit_buf.resize(src_elems);
        for (size_t e = 0; e < src_elems; ++e) {
          double acc = 0.0;
          for (int q = 0; q < S; ++q) {
            int hk = (q - r) % S;
            if (hk < 0) hk += S;
            acc += cm.hrf_kernel[static_cast<size_t>(hk)] *
                   hrf_stock[static_cast<size_t>(q) * src_elems + e];
          }
          if (cm.hrf_first_order) {
            acc = (acc - 1.0) * cm.hrf_k1_v0;
          }
          emit_buf[e] = static_cast<float>(acc);
        }
        mon_detail::append_emission(out, ts, emit_buf.data(), src_elems);
      } else {
        // BoldRegionROI: average vertex BOLD values into each ROI (no double-indexing!).
        const size_t out_elems =
            static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_rois) *
            static_cast<size_t>(cm.n_out_modes);
        roi_acc_buf.assign(out_elems, 0.0);
        for (int v = 0; v < cm.n_voi; ++v) {
          for (int node = 0; node < cm.src_n_nodes; ++node) {
            const int roi = cm.roi_mapping[static_cast<size_t>(node)];
            for (int m = 0; m < cm.n_out_modes; ++m) {
              const size_t e =
                  (static_cast<size_t>(v) * static_cast<size_t>(cm.src_n_nodes) +
                   static_cast<size_t>(node)) *
                      static_cast<size_t>(cm.n_out_modes) +
                  static_cast<size_t>(m);
              double acc = 0.0;
              for (int q = 0; q < S; ++q) {
                int hk = (q - r) % S;
                if (hk < 0) hk += S;
                acc += cm.hrf_kernel[static_cast<size_t>(hk)] *
                       hrf_stock[static_cast<size_t>(q) * src_elems + e];
              }
              if (cm.hrf_first_order) {
                acc = (acc - 1.0) * cm.hrf_k1_v0;
              }
              const size_t out_off =
                  (static_cast<size_t>(v) * static_cast<size_t>(cm.n_rois) +
                   static_cast<size_t>(roi)) *
                      static_cast<size_t>(cm.n_out_modes) +
                  static_cast<size_t>(m);
              roi_acc_buf[out_off] += acc;
            }
          }
        }
        emit_buf.resize(out_elems);
        for (int v = 0; v < cm.n_voi; ++v) {
          for (int roi = 0; roi < cm.n_rois; ++roi) {
            const double inv_cnt = cm.inv_roi_counts[static_cast<size_t>(roi)];
            for (int m = 0; m < cm.n_out_modes; ++m) {
              const size_t out_off =
                  (static_cast<size_t>(v) * static_cast<size_t>(cm.n_rois) +
                   static_cast<size_t>(roi)) *
                      static_cast<size_t>(cm.n_out_modes) +
                  static_cast<size_t>(m);
              emit_buf[out_off] = static_cast<float>(roi_acc_buf[out_off] * inv_cnt);
            }
          }
        }
        mon_detail::append_emission(out, ts, emit_buf.data(), out_elems);
      }
    }
  }
};

// ---------------------------------------------------------------------------
// 4. BwMon: Balloon-Windkessel (10 ms held-drive averages -> 2x5 ms float64 RK4)
//    Input `sample` shape: (1, cm.n_space, 1)
// ---------------------------------------------------------------------------

/// @brief Per-node ODE state and step accumulators for the Balloon-Windkessel monitor.
struct BwNodeState {
  tvb::balloon_windkessel::State ode{}; ///< 4-variable hemodynamic state `(signal, inflow, volume, deoxy)`.
  double drive_sum = 0.0;               ///< Held neural drive sum over the current 10 ms window.
  double bold_sum = 0.0;                ///< Accumulated endpoint BOLD readout over the current output period.
};

/// @brief Balloon-Windkessel nonlinear hemodynamic BOLD monitor engine (10 ms held-drive -> 2x5 ms float64 RK4).
struct BwMon {
  static constexpr int kDriveMs = 10;   ///< Held-drive integration window duration in ms.
  static constexpr int kSubsteps = 2;   ///< RK4 substeps per 10 ms interval (5 ms each).

  uint64_t m_step = 0u;                 ///< Total monitor ticks processed.
  uint64_t closed_10ms = 0u;            ///< Total completed 10 ms ODE windows.
  int drive_count = 0;                  ///< Samples accumulated in the current 10 ms window.
  int bold_endpoints = 0;               ///< Endpoint readouts accumulated in the current BOLD period.
  int bw_drive_steps_ = 1;              ///< Cached neural steps per 10 ms window.
  int bw_bold_steps_ = 1;               ///< Cached 10 ms windows per BOLD emission.
  bool poison_on_error = false;         ///< When true, latch NaN emission instead of throwing on domain error.
  bool poisoned = false;                ///< Latched error flag emitting NaN BOLD outputs when `poison_on_error` is true.
  std::vector<BwNodeState> nodes;       ///< Per-node hemodynamic ODE and accumulator states.
  std::vector<BwNodeState> nodes_next;  ///< Staging buffer for atomic domain-checked commit (scratch).
  std::vector<float> emit_buf;          ///< Reusable emission scratch buffer.

  /// @brief Compute steps remaining until next BOLD emission using cached @ref bw_drive_steps_ and @ref bw_bold_steps_.
  ///        The tick argument is ignored (cadence is tracked via `drive_count` and `bold_endpoints`).
  /// @return Positive step count until the next BOLD emission.
  int steps_to_next_emit(uint64_t /*next_tick_1based*/) const {
    const int64_t d_steps = std::max<int64_t>(1, bw_drive_steps_);
    const int64_t b_steps = std::max<int64_t>(1, bw_bold_steps_);
    const int64_t k_sub = static_cast<int64_t>(kSubsteps);
    const int64_t output_endpoints = b_steps * k_sub;
    const int64_t rem_endpoints =
        std::max<int64_t>(k_sub, output_endpoints - static_cast<int64_t>(bold_endpoints));
    const int64_t rem_windows = (rem_endpoints + k_sub - 1) / k_sub;
    const int64_t rem_in_window =
        std::max<int64_t>(1, d_steps - static_cast<int64_t>(drive_count));
    const int64_t total = rem_in_window + (rem_windows - 1) * d_steps;
    const int64_t hi = static_cast<int64_t>(std::numeric_limits<int>::max());
    return static_cast<int>(std::clamp<int64_t>(total, 1, hi));
  }

  /// @brief Compute steps remaining until next BOLD emission using @p cm.
  ///        The tick argument is ignored.
  /// @param cm Compiled monitor configuration.
  /// @return Positive step count until the next BOLD emission.
  int steps_to_next_emit(const CompiledMonitor &cm,
                         uint64_t /*next_tick_1based*/) const {
    const int64_t d_steps = std::max<int64_t>(1, cm.bw_drive_steps);
    const int64_t b_steps = std::max<int64_t>(1, cm.bw_bold_steps);
    const int64_t k_sub = static_cast<int64_t>(kSubsteps);
    const int64_t output_endpoints = b_steps * k_sub;
    const int64_t rem_endpoints =
        std::max<int64_t>(k_sub, output_endpoints - static_cast<int64_t>(bold_endpoints));
    const int64_t rem_windows = (rem_endpoints + k_sub - 1) / k_sub;
    const int64_t rem_in_window =
        std::max<int64_t>(1, d_steps - static_cast<int64_t>(drive_count));
    const int64_t total = rem_in_window + (rem_windows - 1) * d_steps;
    const int64_t hi = static_cast<int64_t>(std::numeric_limits<int>::max());
    return static_cast<int>(std::clamp<int64_t>(total, 1, hi));
  }

  /// @brief Record one drive sample, advance 10 ms RK4 steps on window boundaries, and emit BOLD.
  /// @param cm Compiled Balloon-Windkessel monitor configuration.
  /// @param sample Input drive sample `(1, cm.n_space, 1)`.
  /// @param out Output drain buffer receiving emitted BOLD timestamps and samples.
  /// @throws std::invalid_argument If @p sample is null when `n_space > 0`.
  /// @throws std::runtime_error On invalid BW state, non-finite drive, or RK4 domain failure (unless `poison_on_error` is true).
  void record(const CompiledMonitor &cm, const float *sample,
              DrainOutput &out) {
    const size_t n = nodes.size();
    if (n != static_cast<size_t>(cm.n_space) || cm.bw_drive_steps <= 0 ||
        cm.bw_bold_steps <= 0) {
      throw std::runtime_error("BwMon::record: invalid BW monitor state");
    }
    if (n > 0u && sample == nullptr) {
      throw std::invalid_argument("BwMon::record: sample must not be null");
    }

    auto advance_poisoned = [&]() {
      const int next_drive_count = drive_count + 1;
      ++m_step;
      if (next_drive_count < cm.bw_drive_steps) {
        drive_count = next_drive_count;
        return;
      }
      ++closed_10ms;
      drive_count = 0;
      const int output_endpoints = cm.bw_bold_steps * kSubsteps;
      const int next_endpoints = bold_endpoints + kSubsteps;
      if (next_endpoints == output_endpoints) {
        emit_buf.assign(n, std::numeric_limits<float>::quiet_NaN());
        const double ts =
            (static_cast<double>(closed_10ms) -
             0.5 * static_cast<double>(cm.bw_bold_steps)) *
                static_cast<double>(kDriveMs) +
            cm.t0_offset;
        mon_detail::append_emission(out, ts, emit_buf.data(), n);
        bold_endpoints = 0;
      } else {
        bold_endpoints = next_endpoints;
      }
    };

    if (poisoned) {
      advance_poisoned();
      return;
    }

    for (size_t r = 0; r < n; ++r) {
      if (!std::isfinite(sample[r])) {
        if (poison_on_error) {
          poisoned = true;
          advance_poisoned();
          return;
        }
        throw std::runtime_error("BwMon::record: nonfinite observed drive");
      }
    }

    const int next_drive_count = drive_count + 1;
    if (next_drive_count < cm.bw_drive_steps) {
      for (size_t r = 0; r < n; ++r) {
        nodes[r].drive_sum += static_cast<double>(sample[r]);
      }
      drive_count = next_drive_count;
      ++m_step;
      return;
    }

    // Complete 10 ms window: stage all regions into nodes_next before committing.
    const int output_endpoints = cm.bw_bold_steps * kSubsteps;
    const int next_endpoints = bold_endpoints + kSubsteps;
    const bool ready = (next_endpoints == output_endpoints);
    nodes_next.resize(n);
    if (ready) emit_buf.resize(n);

    for (size_t r = 0; r < n; ++r) {
      BwNodeState &next = nodes_next[r];
      next = nodes[r];
      const double mean =
          (next.drive_sum + static_cast<double>(sample[r])) /
          static_cast<double>(next_drive_count);
      const double drive = (mean - cm.bw_drive_baseline) * cm.bw_drive_scale;
      if (tvb::balloon_windkessel::advance_10ms(
              next.ode, cm.bw_params, drive, kSubsteps, next.bold_sum) !=
          tvb::balloon_windkessel::AdvanceResult::ok) {
        if (poison_on_error) {
          poisoned = true;
          advance_poisoned();
          return;
        }
        throw std::runtime_error(
            "BwMon::record: invalid calibrated drive or RK4 domain failure");
      }
      next.drive_sum = 0.0;
      if (ready) {
        const double avg_bold =
            next.bold_sum / static_cast<double>(next_endpoints);
        if (!std::isfinite(avg_bold) ||
            std::abs(avg_bold) >
                static_cast<double>(std::numeric_limits<float>::max())) {
          if (poison_on_error) {
            poisoned = true;
            advance_poisoned();
            return;
          }
          throw std::runtime_error(
              "BwMon::record: BOLD output exceeds float range");
        }
        emit_buf[r] = static_cast<float>(avg_bold);
        next.bold_sum = 0.0;
      }
    }

    // Commit atomically once all regions succeed.
    ++m_step;
    ++closed_10ms;
    nodes.swap(nodes_next);
    drive_count = 0;
    if (ready) {
      const double ts =
          (static_cast<double>(closed_10ms) -
           0.5 * static_cast<double>(cm.bw_bold_steps)) *
              static_cast<double>(kDriveMs) +
          cm.t0_offset;
      mon_detail::append_emission(out, ts, emit_buf.data(), n);
      bold_endpoints = 0;
    } else {
      bold_endpoints = next_endpoints;
    }
  }
};

// ---------------------------------------------------------------------------
// 5. ProjectionMon: Projection, EEG, MEG, iEEG
//    Input `sample` shape: (cm.n_voi, cm.src_n_nodes, in_modes)
//      where default in_modes = cm.n_out_modes (= 1, already mode-summed),
//      or pass in_modes = cm.src_n_modes to sum modes directly here.
//    Output shape: (cm.n_voi, cm.n_sensors, 1)
// ---------------------------------------------------------------------------

/// @brief Forward sensor-projection monitor engine (`Projection`, `EEG`, `MEG`, `iEEG`) with optional observation noise.
struct ProjectionMon {
  uint64_t m_step = 0u;                              ///< Total monitor ticks processed.
  int accum_count = 0;                               ///< Samples accumulated in the current window.
  int istep_ = 1;                                    ///< Cached window length in monitor ticks.
  SampleMode sample_mode_ = SampleMode::WindowAverage; ///< Active windowing mode.
  std::vector<double> accum;                         ///< Sensor accumulator `(n_voi, n_sensors)`.

  bool has_obsnoise = false;                         ///< True when observation noise is enabled.
  RngKind obs_rng_kind = RngKind::None;              ///< Active observation-noise PRNG backend.
  double obsnoise_scale = 1.0;                       ///< Scalar observation-noise multiplier.
  tvb::NumPyMT19937 mt_rng{42u};                     ///< MT19937 PRNG state for observation noise.
  uint64_t philox_key = 42u;                         ///< Philox4x32 key for observation noise.
  uint64_t philox_step = 0u;                         ///< Philox4x32 step counter.
  std::vector<double> ou_eta;                        ///< Colored OU noise state `(n_sensors, n_voi)` when `ntau > 0`.

  std::vector<double> sample_buf;                    ///< Scratch buffer (not serialized).
  std::vector<double> noise_z_buf;                   ///< Scratch normal draws (not serialized).
  std::vector<float> emit_buf;                       ///< Scratch float32 output buffer (not serialized).

  /// @brief Export current MT19937 observation-noise PRNG state.
  /// @return Snapshot of @ref tvb::NumPyMT19937State.
  tvb::NumPyMT19937State get_mt_state() const { return mt_rng.get_state(); }
  /// @brief Install MT19937 observation-noise PRNG state @p st.
  /// @param st Validated PRNG state.
  void set_mt_state(const tvb::NumPyMT19937State &st) { mt_rng.set_state(st); }
  /// @brief Borrow internal projection accumulator `(n_voi, n_sensors)`.
  /// @return Const reference to @ref accum.
  const std::vector<double> &export_accum() const { return accum; }
  /// @brief Borrow colored OU observation-noise state `(n_sensors, n_voi)`.
  /// @return Const reference to @ref ou_eta.
  const std::vector<double> &export_ou_eta() const { return ou_eta; }
  /// @brief Return current Philox step counter.
  /// @return Step counter @ref philox_step.
  uint64_t export_philox_step() const { return philox_step; }
  /// @brief Set Philox step counter to @p ps.
  /// @param ps New Philox step counter.
  void set_philox_step(uint64_t ps) { philox_step = ps; }

  /// @brief Compute steps remaining until next emission using cached @ref istep_.
  /// @param next_tick_1based 1-based next tick (`0` uses `m_step + 1`).
  /// @return Positive step count until the next emission.
  int steps_to_next_emit(uint64_t next_tick_1based) const {
    if (sample_mode_ == SampleMode::ClassicZeroInitWindow) {
      const uint64_t tick =
          (next_tick_1based > 0u) ? next_tick_1based : (m_step + 1u);
      return mon_detail::steps_to_next_modulo_emit(tick, istep_);
    }
    const int rem = istep_ - accum_count;
    return (rem >= 1) ? rem : 1;
  }

  /// @brief Compute steps remaining until next emission using @p cm.istep.
  /// @param cm Compiled monitor configuration.
  /// @param next_tick_1based 1-based next tick (`0` uses `m_step + 1`).
  /// @return Positive step count until the next emission.
  int steps_to_next_emit(const CompiledMonitor &cm,
                         uint64_t next_tick_1based) const {
    if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
      const uint64_t tick =
          (next_tick_1based > 0u) ? next_tick_1based : (m_step + 1u);
      return mon_detail::steps_to_next_modulo_emit(tick, cm.istep);
    }
    const int rem = cm.istep - accum_count;
    return (rem >= 1) ? rem : 1;
  }

  /// @brief Atomically restore projection accumulator, step counters, and observation-noise RNG state.
  /// @param acc Accumulator values `(n_voi, n_sensors)` or `nullptr`.
  /// @param acc_len Element count of @p acc.
  /// @param acc_cnt Samples accumulated in current window (`[0, istep)`).
  /// @param step Monitor step counter `m_step`.
  /// @param mt Optional MT19937 PRNG state (or `nullptr`).
  /// @param eta Optional colored OU noise vector `(n_sensors, n_voi)` (or `nullptr`).
  /// @param eta_len Element count of @p eta.
  /// @param philox_step_in Optional Philox counter pointer (or `nullptr`).
  /// @throws std::invalid_argument On size mismatch, invalid counts, or non-finite values.
  void set_projection_state(const double *acc, size_t acc_len, int acc_cnt,
                            uint64_t step,
                            const tvb::NumPyMT19937State *mt = nullptr,
                            const double *eta = nullptr,
                            size_t eta_len = 0u,
                            const uint64_t *philox_step_in = nullptr) {
    if (acc != nullptr) {
      if (acc_len != accum.size()) {
        throw std::invalid_argument(
            "ProjectionMon::set_projection_state: accum length mismatch");
      }
    } else if (acc_len != 0u) {
      throw std::invalid_argument(
          "ProjectionMon::set_projection_state: null accum with non-zero length");
    }
    if (acc_cnt < 0 || (istep_ > 0 && acc_cnt >= istep_)) {
      throw std::invalid_argument(
          "ProjectionMon::set_projection_state: accum_count must be in [0, istep)");
    }
    if (eta != nullptr) {
      if (eta_len != ou_eta.size()) {
        throw std::invalid_argument(
            "ProjectionMon::set_projection_state: ou_eta length mismatch");
      }
      for (size_t i = 0; i < eta_len; ++i) {
        if (!std::isfinite(eta[i])) {
          throw std::invalid_argument(
              "ProjectionMon::set_projection_state: ou_eta entries must be finite");
        }
      }
    } else if (eta_len != 0u) {
      throw std::invalid_argument(
          "ProjectionMon::set_projection_state: null ou_eta with non-zero length");
    }
    tvb::NumPyMT19937 next_mt = mt_rng;
    if (mt != nullptr) {
      next_mt.set_state(*mt);
    }
    if (acc != nullptr) {
      std::copy(acc, acc + acc_len, accum.begin());
    }
    accum_count = acc_cnt;
    m_step = step;
    if (mt != nullptr) {
      mt_rng = next_mt;
    }
    if (eta != nullptr) {
      std::copy(eta, eta + eta_len, ou_eta.begin());
    }
    if (philox_step_in != nullptr) {
      philox_step = *philox_step_in;
    }
  }

  /// @brief Accumulate forward projection `gain @ x` and emit window average (with noise and EEG ref) on close.
  /// @param cm Compiled projection monitor configuration.
  /// @param sample Input neural sample `(cm.n_voi, cm.src_n_nodes, sample_modes)`.
  /// @param out Output drain buffer receiving emitted timestamps and sensor samples.
  /// @param sample_modes Input mode count (`> 1` sums modes prior to projection).
  /// @throws std::invalid_argument If @p sample is null when `n_voi > 0 && n_nodes > 0`.
  void record(const CompiledMonitor &cm, const float *sample, DrainOutput &out,
              int sample_modes = 1) {
    const int n_voi = cm.n_voi;
    const int n_nodes = cm.src_n_nodes;
    const int n_sensors = cm.n_sensors;
    const int in_modes = (sample_modes > 0) ? sample_modes : 1;
    const size_t out_elems =
        static_cast<size_t>(n_voi) * static_cast<size_t>(n_sensors);
    if (n_voi > 0 && n_nodes > 0 && sample == nullptr) {
      throw std::invalid_argument("ProjectionMon::record: sample must not be null");
    }

    // 1. Sum modes (when in_modes > 1) and accumulate gain @ x into accum.
    for (int v = 0; v < n_voi; ++v) {
      const float *sv =
          sample + static_cast<size_t>(v) * static_cast<size_t>(n_nodes) *
                       static_cast<size_t>(in_modes);
      double *acc_v =
          accum.data() + static_cast<size_t>(v) * static_cast<size_t>(n_sensors);
      for (int s = 0; s < n_sensors; ++s) {
        const float *gs =
            cm.gain.data() +
            static_cast<size_t>(s) * static_cast<size_t>(n_nodes);
        double dot = 0.0;
        if (in_modes == 1) {
          for (int j = 0; j < n_nodes; ++j) {
            const float g = gs[static_cast<size_t>(j)];
            if (g == 0.0f) continue;
            dot += static_cast<double>(g) *
                   static_cast<double>(sv[static_cast<size_t>(j)]);
          }
        } else {
          for (int j = 0; j < n_nodes; ++j) {
            const float g = gs[static_cast<size_t>(j)];
            if (g == 0.0f) continue;
            double x_sum = 0.0;
            const float *sjm =
                sv + static_cast<size_t>(j) * static_cast<size_t>(in_modes);
            for (int m = 0; m < in_modes; ++m) {
              x_sum += static_cast<double>(sjm[static_cast<size_t>(m)]);
            }
            dot += static_cast<double>(g) * x_sum;
          }
        }
        acc_v[static_cast<size_t>(s)] += dot;
      }
    }

    ++m_step;
    accum_count += 1;

    const bool ready =
        (cm.sample_mode == SampleMode::ClassicZeroInitWindow)
            ? ((m_step % static_cast<uint64_t>(cm.istep)) == 0u)
            : (accum_count == cm.istep);
    if (!ready) return;

    // 2. Average accumulated gain @ x over istep steps.
    sample_buf.resize(out_elems);
    const double inv_istep = 1.0 / static_cast<double>(cm.istep);
    for (size_t k = 0; k < out_elems; ++k) {
      sample_buf[k] = accum[k] * inv_istep;
    }
    std::fill(accum.begin(), accum.end(), 0.0);
    accum_count = 0;

    // 3. Optional observation noise (Additive / Multiplicative + optional OU).
    //    Draws in (n_sensors, n_voi) C-order matching TVB Projection.sample.
    if (has_obsnoise && cm.obsnoise.kind != NoiseKind::None &&
        obs_rng_kind != RngKind::None && out_elems > 0u) {
      noise_z_buf.resize(out_elems);
      if (obs_rng_kind == RngKind::NumPyMT19937) {
        mt_rng.fill_normals_f64(noise_z_buf.data(), out_elems);
      } else if (obs_rng_kind == RngKind::Philox4x32) {
        mon_detail::fill_philox_normals_f64(
            noise_z_buf.data(), out_elems, philox_key, philox_step,
            0x80000000u | cm.monitor_idx);
        ++philox_step;
      }

      const bool coloured = (cm.obsnoise.ntau > 0.0);
      const double E = coloured ? std::exp(-cm.clock_dt / cm.obsnoise.ntau) : 0.0;
      const double sqrt_1_E2 =
          coloured ? std::sqrt(std::max(0.0, 1.0 - E * E)) : 0.0;
      const double dt_sqrt_lambda =
          coloured ? (cm.clock_dt * std::sqrt(1.0 / cm.obsnoise.ntau)) : 0.0;
      const double sqrt_dt = coloured ? 0.0 : std::sqrt(cm.clock_dt);

      const auto &nsig = cm.obsnoise.nsig;
      const size_t nsig_sz = nsig.size();
      const bool is_mul = (cm.obsnoise.kind == NoiseKind::Multiplicative);

      for (int s = 0; s < n_sensors; ++s) {
        for (int v = 0; v < n_voi; ++v) {
          const size_t idx_sv =
              static_cast<size_t>(s) * static_cast<size_t>(n_voi) +
              static_cast<size_t>(v);
          const size_t idx_vs =
              static_cast<size_t>(v) * static_cast<size_t>(n_sensors) +
              static_cast<size_t>(s);

          double raw_nz = 0.0;
          if (coloured) {
            const double eta =
                ou_eta[idx_sv] * E + sqrt_1_E2 * noise_z_buf[idx_sv];
            ou_eta[idx_sv] = eta;
            raw_nz = dt_sqrt_lambda * eta;
          } else {
            raw_nz = sqrt_dt * noise_z_buf[idx_sv];
          }

          double g = 1.0;
          if (nsig_sz == 1u) {
            g = std::sqrt(2.0 * static_cast<double>(nsig[0]));
          } else if (nsig_sz == static_cast<size_t>(n_sensors)) {
            g = std::sqrt(2.0 * static_cast<double>(nsig[static_cast<size_t>(s)]));
          } else if (nsig_sz == static_cast<size_t>(n_voi)) {
            g = std::sqrt(2.0 * static_cast<double>(nsig[static_cast<size_t>(v)]));
          } else if (nsig_sz == out_elems) {
            g = std::sqrt(2.0 * static_cast<double>(nsig[idx_vs]));
          }

          if (is_mul) {
            g *= eval_equation(cm.obsnoise.mul_equation, sample_buf[idx_vs]);
          }
          sample_buf[idx_vs] += (obsnoise_scale * g) * raw_nz;
        }
      }
    }

    // 4. EEG reference subtraction (masked by finite_row_mask).
    if (cm.kind == MonitorKind::EEG && cm.has_ref_vec) {
      for (int v = 0; v < n_voi; ++v) {
        double *sv_buf =
            sample_buf.data() +
            static_cast<size_t>(v) * static_cast<size_t>(n_sensors);
        double ref_val = 0.0;
        for (int s = 0; s < n_sensors; ++s) {
          if (cm.finite_row_mask[static_cast<size_t>(s)] != 0u) {
            ref_val += static_cast<double>(cm.ref_vec[static_cast<size_t>(s)]) *
                       sv_buf[static_cast<size_t>(s)];
          }
        }
        for (int s = 0; s < n_sensors; ++s) {
          sv_buf[static_cast<size_t>(s)] -= ref_val;
        }
      }
    }

    // 5. Cast to float32 and emit at midpoint timestamp.
    emit_buf.resize(out_elems);
    for (size_t k = 0; k < out_elems; ++k) {
      emit_buf[k] = static_cast<float>(sample_buf[k]);
    }
    const double ts = mon_detail::window_midpoint_timestamp(cm, m_step);
    mon_detail::append_emission(out, ts, emit_buf.data(), out_elems);
  }
};

// ---------------------------------------------------------------------------
// Unified std::variant MonitorEngine + Factory / Dispatch / Reset / Serde
// ---------------------------------------------------------------------------

/// @brief Policy-variant monitor engine holding the active runtime monitor state.
using MonitorEngine =
    std::variant<PointMon, WindowAvgMon, HrfBoldMon, BwMon, ProjectionMon>;

/// @brief Variant tag index for `PointMon`.
inline constexpr uint32_t kMonitorEngineTagPoint = 0u;
/// @brief Variant tag index for `WindowAvgMon`.
inline constexpr uint32_t kMonitorEngineTagWindowAvg = 1u;
/// @brief Variant tag index for `HrfBoldMon`.
inline constexpr uint32_t kMonitorEngineTagHrfBold = 2u;
/// @brief Variant tag index for `BwMon`.
inline constexpr uint32_t kMonitorEngineTagBw = 3u;
/// @brief Variant tag index for `ProjectionMon`.
inline constexpr uint32_t kMonitorEngineTagProjection = 4u;

/// @brief Construct a `PointMon` from a compiled monitor specification.
/// @param cm Compiled monitor configuration.
/// @return Initialized `PointMon` engine.
inline PointMon make_point_mon(const CompiledMonitor &cm) {
  PointMon eng;
  eng.istep_ = (cm.istep > 0) ? cm.istep : 1;
  return eng;
}

/// @brief Construct a `WindowAvgMon` from a compiled monitor specification.
/// @param cm Compiled monitor configuration.
/// @return Initialized `WindowAvgMon` engine.
inline WindowAvgMon make_window_avg_mon(const CompiledMonitor &cm) {
  WindowAvgMon eng;
  eng.istep_ = (cm.istep > 0) ? cm.istep : 1;
  eng.flush_partial_tail_ = cm.flush_partial_tail;
  eng.sample_mode_ = cm.sample_mode;
  const size_t sample_elems =
      static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_space) *
      static_cast<size_t>(cm.n_out_modes);
  if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
    eng.classic_stock.assign(
        static_cast<size_t>(cm.istep) * sample_elems, 0.0f);
  } else {
    eng.accum.assign(sample_elems, 0.0);
  }
  eng.emit_buf.resize(sample_elems);
  return eng;
}

/// @brief Construct an `HrfBoldMon` from a compiled monitor specification.
/// @param cm Compiled monitor configuration.
/// @return Initialized `HrfBoldMon` engine.
inline HrfBoldMon make_hrf_bold_mon(const CompiledMonitor &cm) {
  HrfBoldMon eng;
  eng.istep_ = (cm.istep > 0) ? cm.istep : 1;
  eng.interim_istep_ = (cm.interim_istep > 0) ? cm.interim_istep : 1;
  eng.interim_cnt_ = 0;
  const size_t src_elems =
      static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.src_n_nodes) *
      static_cast<size_t>(cm.n_out_modes);
  const size_t out_elems =
      static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_space) *
      static_cast<size_t>(cm.n_out_modes);
  eng.interim_stock.assign(
      static_cast<size_t>(cm.interim_istep) * src_elems, 0.0);
  eng.hrf_stock.assign(cm.hrf_kernel.size() * src_elems, 0.0);
  if (cm.kind == MonitorKind::BoldRegionROI) {
    eng.roi_acc_buf.assign(out_elems, 0.0);
  }
  eng.emit_buf.resize(out_elems);
  return eng;
}

/// @brief Construct a `BwMon` from a compiled monitor specification.
/// @param cm Compiled monitor configuration.
/// @return Initialized `BwMon` engine.
inline BwMon make_bw_mon(const CompiledMonitor &cm) {
  BwMon eng;
  eng.bw_drive_steps_ = (cm.bw_drive_steps > 0) ? cm.bw_drive_steps : 1;
  eng.bw_bold_steps_ = (cm.bw_bold_steps > 0) ? cm.bw_bold_steps : 1;
  const size_t n = static_cast<size_t>(cm.n_space);
  eng.nodes.assign(n, BwNodeState{});
  eng.nodes_next.assign(n, BwNodeState{});
  eng.emit_buf.resize(n);
  return eng;
}

/// @brief Construct a `ProjectionMon` from a compiled monitor specification.
/// @param cm Compiled monitor configuration.
/// @param force_obsnoise_rng Force RNG initialization when `obsnoise.rng_kind == RngKind::None`.
/// @return Initialized `ProjectionMon` engine.
inline ProjectionMon make_projection_mon(const CompiledMonitor &cm,
                                         bool force_obsnoise_rng = false) {
  ProjectionMon eng;
  eng.istep_ = (cm.istep > 0) ? cm.istep : 1;
  eng.sample_mode_ = cm.sample_mode;
  const size_t out_elems =
      static_cast<size_t>(cm.n_voi) * static_cast<size_t>(cm.n_sensors);
  eng.accum.assign(out_elems, 0.0);
  eng.sample_buf.resize(out_elems);
  eng.emit_buf.resize(out_elems);

  const RngKind eff_rng =
      (cm.obsnoise.rng_kind == RngKind::None && force_obsnoise_rng)
          ? RngKind::Philox4x32
          : cm.obsnoise.rng_kind;
  if (cm.obsnoise.kind != NoiseKind::None && eff_rng != RngKind::None) {
    eng.has_obsnoise = true;
    eng.obs_rng_kind = eff_rng;
    eng.noise_z_buf.resize(out_elems);

    if (eng.obs_rng_kind == RngKind::NumPyMT19937) {
      if (cm.obsnoise.has_mt_state) {
        eng.mt_rng.set_state(cm.obsnoise.mt_state);
      } else {
        eng.mt_rng.seed(static_cast<uint32_t>(cm.obsnoise.seed));
      }
    } else if (eng.obs_rng_kind == RngKind::Philox4x32) {
      eng.philox_key = cm.obsnoise.seed;
      eng.philox_step = 0u;
    }

    if (cm.obsnoise.ntau > 0.0) {
      eng.ou_eta.assign(out_elems, 0.0);
      if (cm.obsnoise.init_eta.size() == out_elems) {
        eng.ou_eta = cm.obsnoise.init_eta;
      } else if (cm.obsnoise.init_eta.size() ==
                 static_cast<size_t>(cm.n_sensors)) {
        for (int s = 0; s < cm.n_sensors; ++s) {
          const double e = cm.obsnoise.init_eta[static_cast<size_t>(s)];
          for (int v = 0; v < cm.n_voi; ++v) {
            eng.ou_eta[static_cast<size_t>(s) * static_cast<size_t>(cm.n_voi) +
                       static_cast<size_t>(v)] = e;
          }
        }
      } else if (out_elems > 0u) {
        // Match classic TVB Projection obsnoise initialization: draw
        // n_sensors normals (shape (n_sensors, 1)) and broadcast across n_voi.
        const size_t n_sens = static_cast<size_t>(cm.n_sensors);
        std::vector<double> sens_eta(n_sens, 0.0);
        if (eng.obs_rng_kind == RngKind::NumPyMT19937) {
          eng.mt_rng.fill_normals_f64(sens_eta.data(), n_sens);
        } else if (eng.obs_rng_kind == RngKind::Philox4x32) {
          mon_detail::fill_philox_normals_f64(
              sens_eta.data(), n_sens, eng.philox_key, ~uint64_t{0},
              0x80000000u | cm.monitor_idx);
        }
        for (int s = 0; s < cm.n_sensors; ++s) {
          const double e = sens_eta[static_cast<size_t>(s)];
          for (int v = 0; v < cm.n_voi; ++v) {
            eng.ou_eta[static_cast<size_t>(s) * static_cast<size_t>(cm.n_voi) +
                       static_cast<size_t>(v)] = e;
          }
        }
      }
    }
  }
  return eng;
}

/// @brief Factory constructing the matching `MonitorEngine` variant for `cm`.
/// @param cm Compiled monitor specification.
/// @param force_obsnoise_rng Force projection observation-noise RNG initialization if unset.
/// @return Constructed `MonitorEngine` variant.
/// @throws std::invalid_argument If `cm.kind` is invalid.
inline MonitorEngine make_monitor_engine(const CompiledMonitor &cm,
                                         bool force_obsnoise_rng = false) {
  switch (cm.kind) {
    case MonitorKind::Raw:
    case MonitorKind::SubSample:
    case MonitorKind::AfferentCoupling:
      return make_point_mon(cm);

    case MonitorKind::TemporalAverage:
    case MonitorKind::GlobalAverage:
    case MonitorKind::SpatialAverage:
    case MonitorKind::AfferentCouplingTemporalAverage:
      if (cm.sample_mode == SampleMode::Point) {
        return make_point_mon(cm);
      }
      return make_window_avg_mon(cm);

    case MonitorKind::Bold:
    case MonitorKind::BoldRegionROI:
      return make_hrf_bold_mon(cm);

    case MonitorKind::BalloonWindkessel:
      return make_bw_mon(cm);

    case MonitorKind::Projection:
    case MonitorKind::EEG:
    case MonitorKind::MEG:
    case MonitorKind::iEEG:
      return make_projection_mon(cm, force_obsnoise_rng);
  }
  throw std::invalid_argument("make_monitor_engine: invalid MonitorKind");
}

/// @brief Reset a `MonitorEngine` to its clean initial state at `initial_m_step`.
/// @param eng Engine variant to reset in place.
/// @param cm Compiled monitor specification.
/// @param initial_m_step Starting sample step counter.
/// @param force_obsnoise_rng Force projection observation-noise RNG initialization if unset.
inline void reset_monitor_engine(MonitorEngine &eng, const CompiledMonitor &cm,
                                 uint64_t initial_m_step = 0u,
                                 bool force_obsnoise_rng = false) {
  eng = make_monitor_engine(cm, force_obsnoise_rng);
  std::visit(
      [initial_m_step, &cm](auto &m) {
        m.m_step = initial_m_step;
        using T = std::decay_t<decltype(m)>;
        if constexpr (std::is_same_v<T, HrfBoldMon>) {
          m.interim_cnt_ =
              (cm.interim_istep > 0)
                  ? static_cast<int>(initial_m_step %
                                     static_cast<uint64_t>(cm.interim_istep))
                  : 0;
        }
      },
      eng);
}

/// @brief Return the current step counter `m_step` of a `MonitorEngine`.
/// @param eng Active monitor engine.
/// @return Recorded step count.
inline uint64_t monitor_engine_m_step(const MonitorEngine &eng) {
  return std::visit([](const auto &m) -> uint64_t { return m.m_step; }, eng);
}

/// @brief Compute steps remaining until the next monitor emission using cached cadence.
/// @param eng Active monitor engine.
/// @param next_tick_1based 1-based step index of the next sample (0 uses `m_step + 1`).
/// @return Number of steps until the next emit.
inline int monitor_engine_steps_to_next_emit(const MonitorEngine &eng,
                                             uint64_t next_tick_1based) {
  return std::visit(
      [next_tick_1based](const auto &m) -> int {
        return m.steps_to_next_emit(next_tick_1based);
      },
      eng);
}

/// @brief Compute steps remaining until the next monitor emission using `cm.istep`.
/// @param eng Active monitor engine.
/// @param cm Compiled monitor specification.
/// @param next_tick_1based 1-based step index of the next sample (0 uses `m_step + 1`).
/// @return Number of steps until the next emit.
inline int monitor_engine_steps_to_next_emit(const MonitorEngine &eng,
                                             const CompiledMonitor &cm,
                                             uint64_t next_tick_1based) {
  return std::visit(
      [&cm, next_tick_1based](const auto &m) -> int {
        return m.steps_to_next_emit(cm, next_tick_1based);
      },
      eng);
}

/// @brief Record one simulation sample into a `MonitorEngine` and append any emitted output.
/// @param eng Active monitor engine.
/// @param cm Compiled monitor specification.
/// @param sample Input sample buffer matching monitor shape.
/// @param out Output container receiving emitted timestamps and samples.
/// @param proj_sample_modes Optional mode count override for `ProjectionMon` (`<= 0` uses `cm.n_out_modes`).
inline void record_monitor_engine(MonitorEngine &eng, const CompiledMonitor &cm,
                                  const float *sample, DrainOutput &out,
                                  int proj_sample_modes = -1) {
  std::visit(
      [&](auto &m) {
        using T = std::decay_t<decltype(m)>;
        if constexpr (std::is_same_v<T, ProjectionMon>) {
          const int modes =
              (proj_sample_modes > 0) ? proj_sample_modes : cm.n_out_modes;
          m.record(cm, sample, out, modes);
        } else {
          m.record(cm, sample, out);
        }
      },
      eng);
}

/// @brief Flush any partial trailing window on windowed monitors when configured.
/// @param eng Active monitor engine.
/// @param cm Compiled monitor specification.
/// @param out Output container receiving any flushed tail sample.
inline void finalize_monitor_engine(MonitorEngine &eng,
                                    const CompiledMonitor &cm,
                                    DrainOutput &out) {
  if (auto *wm = std::get_if<WindowAvgMon>(&eng)) {
    wm->finalize(cm, out);
  }
}

// ---------------------------------------------------------------------------
// Canonical Little-Endian Binary Serialization / Deserialization (IrCheckpoint)
// ---------------------------------------------------------------------------

/// @brief Serialize a `MonitorEngine` state in canonical little-endian binary format.
/// @param eng Monitor engine to serialize.
/// @param out Destination byte vector (appended).
inline void serialize_monitor_engine(const MonitorEngine &eng,
                                     std::vector<uint8_t> &out) {
  mon_detail::BinWriter w{out};
  w.push_u32(static_cast<uint32_t>(eng.index()));
  std::visit(
      [&](const auto &m) {
        using T = std::decay_t<decltype(m)>;
        if constexpr (std::is_same_v<T, PointMon>) {
          w.push_u64(m.m_step);
        } else if constexpr (std::is_same_v<T, WindowAvgMon>) {
          w.push_u64(m.m_step);
          w.push_i32(static_cast<int32_t>(m.accum_count));
          w.push_f64_vec(m.accum);
          w.push_f32_vec(m.classic_stock);
        } else if constexpr (std::is_same_v<T, HrfBoldMon>) {
          w.push_u64(m.m_step);
          w.push_i32(static_cast<int32_t>(m.interim_cnt_));
          w.push_f64_vec(m.interim_stock);
          w.push_f64_vec(m.hrf_stock);
        } else if constexpr (std::is_same_v<T, BwMon>) {
          w.push_u64(m.m_step);
          w.push_u64(m.closed_10ms);
          w.push_i32(static_cast<int32_t>(m.drive_count));
          w.push_i32(static_cast<int32_t>(m.bold_endpoints));
          w.push_u64(static_cast<uint64_t>(m.nodes.size()));
          for (const BwNodeState &ns : m.nodes) {
            w.push_f64(ns.ode.signal);
            w.push_f64(ns.ode.inflow);
            w.push_f64(ns.ode.volume);
            w.push_f64(ns.ode.deoxy);
            w.push_f64(ns.drive_sum);
            w.push_f64(ns.bold_sum);
          }
          const uint32_t bw_flags =
              (m.poisoned ? 1u : 0u) | (m.poison_on_error ? 2u : 0u);
          w.push_u32(bw_flags);
        } else if constexpr (std::is_same_v<T, ProjectionMon>) {
          w.push_u64(m.m_step);
          w.push_i32(static_cast<int32_t>(m.accum_count));
          w.push_f64_vec(m.accum);
          w.push_u32(m.has_obsnoise ? 1u : 0u);
          if (m.has_obsnoise) {
            w.push_u32(static_cast<uint32_t>(m.obs_rng_kind));
            const tvb::NumPyMT19937State st = m.mt_rng.get_state();
            for (uint32_t kw : st.key) w.push_u32(kw);
            w.push_i32(static_cast<int32_t>(st.pos));
            w.push_i32(static_cast<int32_t>(st.has_gauss));
            w.push_f64(st.cached_gauss);
            w.push_u64(m.philox_key);
            w.push_u64(m.philox_step);
            w.push_f64_vec(m.ou_eta);
          }
        }
      },
      eng);
}

/// @brief Deserialize a `MonitorEngine` state from a canonical little-endian checkpoint buffer.
/// @param cm Compiled monitor specification.
/// @param data Input byte buffer.
/// @param len Buffer length in bytes.
/// @param off In/out byte cursor advanced past the decoded engine.
/// @return Reconstructed `MonitorEngine`.
/// @throws std::invalid_argument If checkpoint bytes are truncated or corrupt.
inline MonitorEngine deserialize_monitor_engine(const CompiledMonitor &cm,
                                                const uint8_t *data, size_t len,
                                                size_t &off) {
  MonitorEngine expected = make_monitor_engine(cm);
  mon_detail::BinReader r{data, len, off};
  const uint32_t tag = r.read_u32("monitor_engine.tag");
  if (tag != static_cast<uint32_t>(expected.index())) {
    throw std::invalid_argument(
        "deserialize_monitor_engine: variant tag mismatch with MonitorPlan");
  }

  std::visit(
      [&](auto &m) {
        using T = std::decay_t<decltype(m)>;
        if constexpr (std::is_same_v<T, PointMon>) {
          m.m_step = r.read_u64("PointMon.m_step");
        } else if constexpr (std::is_same_v<T, WindowAvgMon>) {
          const uint64_t step = r.read_u64("WindowAvgMon.m_step");
          const int32_t cnt = r.read_i32("WindowAvgMon.accum_count");
          auto acc = r.read_f64_vec("WindowAvgMon.accum");
          auto stock = r.read_f32_vec("WindowAvgMon.classic_stock");
          if (cm.sample_mode == SampleMode::ClassicZeroInitWindow) {
            if (cnt != 0) {
              throw std::invalid_argument(
                  "deserialize_monitor_engine: ClassicZeroInitWindow accum_count must be 0");
            }
          } else if (cnt < 0 || cnt >= cm.istep) {
            throw std::invalid_argument(
                "deserialize_monitor_engine: WindowAvgMon accum_count out of range");
          }
          if (acc.size() != m.accum.size()) {
            throw std::invalid_argument(
                "deserialize_monitor_engine: WindowAvgMon accum size mismatch");
          }
          if (stock.size() != m.classic_stock.size()) {
            throw std::invalid_argument(
                "deserialize_monitor_engine: WindowAvgMon classic_stock size mismatch");
          }
          m.m_step = step;
          m.accum_count = static_cast<int>(cnt);
          m.accum = std::move(acc);
          m.classic_stock = std::move(stock);
        } else if constexpr (std::is_same_v<T, HrfBoldMon>) {
          const uint64_t step = r.read_u64("HrfBoldMon.m_step");
          const int32_t icnt = r.read_i32("HrfBoldMon.interim_cnt");
          auto interim = r.read_f64_vec("HrfBoldMon.interim_stock");
          auto stock = r.read_f64_vec("HrfBoldMon.hrf_stock");
          if (cm.interim_istep > 0) {
            if (icnt < 0 || icnt >= cm.interim_istep) {
              throw std::invalid_argument(
                  "deserialize_monitor_engine: HrfBoldMon interim_cnt out of range");
            }
          } else if (icnt != 0) {
            throw std::invalid_argument(
                "deserialize_monitor_engine: HrfBoldMon interim_cnt must be 0");
          }
          if (interim.size() != m.interim_stock.size()) {
            throw std::invalid_argument(
                "deserialize_monitor_engine: HrfBoldMon interim_stock size mismatch");
          }
          if (stock.size() != m.hrf_stock.size()) {
            throw std::invalid_argument(
                "deserialize_monitor_engine: HrfBoldMon hrf_stock size mismatch");
          }
          m.m_step = step;
          m.interim_cnt_ = static_cast<int>(icnt);
          m.interim_stock = std::move(interim);
          m.hrf_stock = std::move(stock);
        } else if constexpr (std::is_same_v<T, BwMon>) {
          const uint64_t step = r.read_u64("BwMon.m_step");
          const uint64_t closed = r.read_u64("BwMon.closed_10ms");
          const int32_t d_cnt = r.read_i32("BwMon.drive_count");
          const int32_t b_end = r.read_i32("BwMon.bold_endpoints");
          const uint64_t n_nodes = r.read_u64("BwMon.n_nodes");
          if (d_cnt < 0 || d_cnt >= cm.bw_drive_steps) {
            throw std::invalid_argument(
                "deserialize_monitor_engine: BwMon drive_count out of range");
          }
          const int max_end = cm.bw_bold_steps * BwMon::kSubsteps;
          if (b_end < 0 || b_end >= max_end || (b_end % BwMon::kSubsteps) != 0) {
            throw std::invalid_argument(
                "deserialize_monitor_engine: BwMon bold_endpoints out of range");
          }
          if (n_nodes != static_cast<uint64_t>(m.nodes.size())) {
            throw std::invalid_argument(
                "deserialize_monitor_engine: BwMon n_nodes mismatch");
          }
          // 6 doubles = 48 bytes per node
          if (n_nodes > (len - off) / 48u) {
            throw std::invalid_argument(
                "deserialize_monitor_engine: BwMon truncated node array");
          }
          std::vector<BwNodeState> loaded(static_cast<size_t>(n_nodes));
          for (size_t i = 0; i < loaded.size(); ++i) {
            BwNodeState &ns = loaded[i];
            ns.ode.signal = r.read_f64("BwMon.ode.signal");
            ns.ode.inflow = r.read_f64("BwMon.ode.inflow");
            ns.ode.volume = r.read_f64("BwMon.ode.volume");
            ns.ode.deoxy = r.read_f64("BwMon.ode.deoxy");
            ns.drive_sum = r.read_f64("BwMon.drive_sum");
            ns.bold_sum = r.read_f64("BwMon.bold_sum");
            if (!tvb::balloon_windkessel::detail::valid_state(ns.ode) ||
                !std::isfinite(ns.drive_sum) || !std::isfinite(ns.bold_sum)) {
              throw std::invalid_argument(
                  "deserialize_monitor_engine: invalid BwMon node state");
            }
          }
          const uint32_t bw_flags = r.read_u32("BwMon.flags");
          if ((bw_flags & ~3u) != 0u) {
            throw std::invalid_argument(
                "deserialize_monitor_engine: invalid BwMon flags");
          }
          m.m_step = step;
          m.closed_10ms = closed;
          m.drive_count = static_cast<int>(d_cnt);
          m.bold_endpoints = static_cast<int>(b_end);
          m.nodes = std::move(loaded);
          m.poisoned = (bw_flags & 1u) != 0u;
          m.poison_on_error = (bw_flags & 2u) != 0u;
        } else if constexpr (std::is_same_v<T, ProjectionMon>) {
          const uint64_t step = r.read_u64("ProjectionMon.m_step");
          const int32_t cnt = r.read_i32("ProjectionMon.accum_count");
          auto acc = r.read_f64_vec("ProjectionMon.accum");
          const uint32_t has_nz = r.read_u32("ProjectionMon.has_obsnoise");
          if (cnt < 0 || cnt >= cm.istep) {
            throw std::invalid_argument(
                "deserialize_monitor_engine: ProjectionMon accum_count out of range");
          }
          if (acc.size() != m.accum.size()) {
            throw std::invalid_argument(
                "deserialize_monitor_engine: ProjectionMon accum size mismatch");
          }
          if (has_nz > 1u || (has_nz == 1u) != m.has_obsnoise) {
            throw std::invalid_argument(
                "deserialize_monitor_engine: ProjectionMon obsnoise flag mismatch");
          }
          if (has_nz == 1u) {
            const uint32_t rk_raw = r.read_u32("ProjectionMon.obs_rng_kind");
            const RngKind rk = static_cast<RngKind>(rk_raw);
            if (rk != m.obs_rng_kind) {
              throw std::invalid_argument(
                  "deserialize_monitor_engine: ProjectionMon obs_rng_kind mismatch");
            }
            tvb::NumPyMT19937State st;
            for (uint32_t &kw : st.key) {
              kw = r.read_u32("ProjectionMon.mt_state.key");
            }
            st.pos = static_cast<int>(r.read_i32("ProjectionMon.mt_state.pos"));
            st.has_gauss =
                static_cast<int>(r.read_i32("ProjectionMon.mt_state.has_gauss"));
            st.cached_gauss = r.read_f64("ProjectionMon.mt_state.cached_gauss");
            const uint64_t pk = r.read_u64("ProjectionMon.philox_key");
            const uint64_t ps = r.read_u64("ProjectionMon.philox_step");
            auto eta = r.read_f64_vec("ProjectionMon.ou_eta");
            if (eta.size() != m.ou_eta.size()) {
              throw std::invalid_argument(
                  "deserialize_monitor_engine: ProjectionMon ou_eta size mismatch");
            }
            for (double e : eta) {
              if (!std::isfinite(e)) {
                throw std::invalid_argument(
                    "deserialize_monitor_engine: nonfinite ProjectionMon ou_eta");
              }
            }
            m.mt_rng.set_state(st);
            m.philox_key = pk;
            m.philox_step = ps;
            m.ou_eta = std::move(eta);
          }
          m.m_step = step;
          m.accum_count = static_cast<int>(cnt);
          m.accum = std::move(acc);
        }
      },
      expected);

  return expected;
}

/// @brief Convenience helper serializing a `MonitorEngine` to a fresh byte vector.
/// @param eng Monitor engine to serialize.
/// @return Canonical little-endian checkpoint bytes.
inline std::vector<uint8_t> monitor_engine_to_bytes(const MonitorEngine &eng) {
  std::vector<uint8_t> out;
  serialize_monitor_engine(eng, out);
  return out;
}

/// @brief Convenience helper deserializing a `MonitorEngine` and verifying exact buffer consumption.
/// @param cm Compiled monitor specification.
/// @param data Checkpoint byte buffer.
/// @param len Buffer length in bytes.
/// @return Reconstructed `MonitorEngine`.
/// @throws std::invalid_argument If buffer decoding fails or trailing bytes remain.
inline MonitorEngine monitor_engine_from_bytes(const CompiledMonitor &cm,
                                               const uint8_t *data,
                                               size_t len) {
  size_t off = 0u;
  MonitorEngine eng = deserialize_monitor_engine(cm, data, len, off);
  if (off != len) {
    throw std::invalid_argument(
        "monitor_engine_from_bytes: unexpected trailing bytes");
  }
  return eng;
}

/// @}

}  // namespace tvb::ir
