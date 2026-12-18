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
/// @file phase_plane_engine.hpp
/// @brief Pure C++17 2D phase-plane analysis engine for TVB Neural Mass Models.
///
/// ZERO Python / nanobind / JS / Emscripten dependencies — shared by both the
/// native `_cpp` extension and standalone `tvb_dyn_core.wasm`.
/// Provides `FastNodeEvaluator`, 2D projected vector-field evaluation,
/// marching-squares 0-contour nullcline extraction, 2D projected slice fixed-point
/// solving, and deterministic RK4 / Stratonovich Heun single-node trajectory integration.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../models/tvb_model_node_ad.hpp"
#include "tvb_bifurcation.hpp"

namespace tvb::ir::bifurcation {
/// @addtogroup tvb_bifurcation
/// @{

/// @brief Fast single-node evaluator with precomputed derived buffers (zero heap
///        allocations inside inner loops for vector fields, nullclines, fixed points, and ODEs).
struct FastNodeEvaluator {
  ad::NodeEvalContext ctx;       ///< Copied node evaluation context.
  std::vector<double> p_eval;    ///< Active parameter buffer (`n_parm`).
  std::vector<double> c_buf;     ///< Fixed coupling input buffer (`max(1, n_cvar) * n_modes`).
  std::vector<double> lc_buf;    ///< Fixed local coupling buffer (`n_lc_channels * n_modes`).
  std::vector<double> drv_buf;   ///< Precomputed derived parameter table.
  int ndim = 0;                  ///< Single-node state dimensionality (`n_svar * n_modes`).

  /// @brief Initialize evaluator state and derived tables from @p ctx_in.
  /// @param ctx_in Node evaluation context to bind and precompute buffers from.
  /// @return `true` if `ctx_in` is valid and `ndim > 0`; `false` otherwise.
  bool init_from_context(const ad::NodeEvalContext &ctx_in) {
    ctx = ctx_in;
    ndim = ctx.ndim();
    if (ndim <= 0) return false;

    const size_t np = static_cast<size_t>(std::max(0, ctx.n_parm));
    if (np > 0u) {
      if (ctx.base_params.size() < np) return false;
      p_eval.assign(ctx.base_params.begin(),
                    ctx.base_params.begin() + static_cast<ptrdiff_t>(np));
    } else {
      p_eval.clear();
    }

    const auto ckind_need = ctx.effective_codim3_arc_kind();
    const bool need_arc =
        (ckind_need == ::tvb::ir::Codim3ArcKind::Codim3_6 &&
         ctx.has_codim3_arc && ctx.n_parm >= 13) ||
        (ckind_need == ::tvb::ir::Codim3ArcKind::Codim3SlowMod_12 &&
         ctx.has_codim3_slowmod_arcs && ctx.n_parm >= 21);
    if (need_arc) {
      const size_t arc_need =
          (ckind_need == ::tvb::ir::Codim3ArcKind::Codim3SlowMod_12) ? 12u : 6u;
      if (ctx.codim3_arc_in_params && ctx.base_params.size() < np + arc_need) {
        return false;
      }
      const double *arc_ptr =
          ctx.codim3_arc_in_params ? (ctx.base_params.data() + np) : nullptr;
      ctx.apply_codim3_arcs<double>(p_eval.data(), arc_ptr);
    }

    const size_t nm = static_cast<size_t>(ctx.n_modes);
    const size_t n_c_buf =
        (ctx.model_id == ::tvb::MOD_NEURAL_ODE)
            ? (static_cast<size_t>(std::max(0, ctx.n_cvar)) * nm)
            : (static_cast<size_t>(std::max(1, ctx.n_cvar)) * nm);
    c_buf.assign(n_c_buf, 0.0);
    if (!ctx.coupling.empty() && n_c_buf > 0u) {
      const size_t n_copy = std::min(ctx.coupling.size(), n_c_buf);
      for (size_t i = 0; i < n_copy; ++i) c_buf[i] = ctx.coupling[i];
    }

    const size_t n_lc_buf =
        static_cast<size_t>(std::max(0, ctx.n_lc_channels)) * nm;
    lc_buf.clear();
    if (n_lc_buf > 0u) {
      lc_buf.assign(n_lc_buf, 0.0);
      if (!ctx.local_coupling.empty()) {
        const size_t lc_copy = std::min(ctx.local_coupling.size(), n_lc_buf);
        for (size_t i = 0; i < lc_copy; ++i) lc_buf[i] = ctx.local_coupling[i];
      }
    }

    ctx.recompute_derived<double>(p_eval.empty() ? nullptr : p_eval.data(),
                                  drv_buf);
    return true;
  }

  /// @brief Evaluate single-node derivative `f_out = f(u)` at state @p u.
  /// @param u Input state vector of length `ndim`.
  /// @param f_out Output time-derivative vector of length `ndim`.
  inline void eval(const double *u, double *f_out) const {
    const double *p_ptr = p_eval.empty() ? nullptr : p_eval.data();
    const double *drv_ptr = drv_buf.empty() ? nullptr : drv_buf.data();
    const double *lc_ptr = lc_buf.empty() ? nullptr : lc_buf.data();
    if (ctx.model_id == ::tvb::MOD_NEURAL_ODE) {
      const double *c_ptr =
          (ctx.n_cvar > 0 && !c_buf.empty()) ? c_buf.data() : nullptr;
      ::tvb::neural_ode_dfun_ad<double>(&ctx.neural_ode.desc,
                                        ctx.neural_ode.weights.data(), 1,
                                        ctx.n_modes, u, c_ptr, p_ptr, lc_ptr,
                                        f_out);
      return;
    }
    ad::eval_model_ad<double>(ctx.model_id, 1, ctx.n_modes, ctx.n_parm,
                              ctx.n_cvar, u, c_buf.data(), p_ptr, drv_ptr,
                              lc_ptr, f_out);
  }
};

// ---------------------------------------------------------------------------
// Deterministic PRNG (SplitMix64 + Box-Muller) for Stratonovich Heun
// ---------------------------------------------------------------------------

/// @brief Deterministic PRNG (SplitMix64 + Box-Muller) for Stratonovich Heun integration.
struct DeterministicRng {
  uint64_t state;         ///< Internal 64-bit SplitMix64 state.
  bool has_spare = false; ///< Whether a cached Box-Muller normal variate is available.
  double spare = 0.0;     ///< Cached second Box-Muller standard normal sample.

  /// @brief Construct RNG seeded via SplitMix64 XOR mixing.
  /// @param seed 32-bit deterministic seed.
  explicit DeterministicRng(uint32_t seed)
      : state(static_cast<uint64_t>(seed) ^ 0x9e3779b97f4a7c15ULL) {}

  /// @brief Generate next uniformly distributed 64-bit unsigned integer.
  /// @return Pseudo-random 64-bit integer.
  inline uint64_t next_u64() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  /// @brief Generate uniform sample in `(0, 1)`.
  /// @return Uniform double variate in `(0, 1)`.
  inline double uniform01() {
    return (static_cast<double>(next_u64() >> 11) + 0.5) *
           (1.0 / 9007199254740992.0);
  }

  /// @brief Generate standard normal sample `N(0, 1)` via Box-Muller transform.
  /// @return Standard normal variate.
  inline double normal() {
    if (has_spare) {
      has_spare = false;
      return spare;
    }
    const double u1 = uniform01();
    const double u2 = uniform01();
    const double mag = std::sqrt(-2.0 * std::log(u1));
    const double ang = detail::kTwoPi * u2;
    spare = mag * std::sin(ang);
    has_spare = true;
    return mag * std::cos(ang);
  }
};

// ---------------------------------------------------------------------------
// 2D Phase-Plane Types & Algorithms
// ---------------------------------------------------------------------------

/// @brief Configuration for 2D projected phase-plane vector field, nullcline, and fixed-point slices.
struct VectorField2DConfig {
  int x_var = 0;                   ///< State variable index plotted on horizontal axis.
  int y_var = 1;                   ///< State variable index plotted on vertical axis (`-1` for 1D).
  double x_min = -2.0;             ///< Lower bound of x-axis grid.
  double x_max = 2.0;              ///< Upper bound of x-axis grid.
  double y_min = -2.0;             ///< Lower bound of y-axis grid.
  double y_max = 2.0;              ///< Upper bound of y-axis grid.
  int nx = 32;                     ///< Number of grid samples along x.
  int ny = 32;                     ///< Number of grid samples along y.
  std::vector<double> fixed_state; ///< Baseline full state (`ndim`) for non-plotted coordinates.
};

/// @brief Row-major `(ny, nx)` sampled 2D vector field and speed magnitude.
struct VectorField2DResult {
  int nx = 0;                 ///< Number of x grid columns.
  int ny = 0;                 ///< Number of y grid rows.
  /// Row-major `(ny, nx)` horizontal velocity `dx_{x_var}/dt`.
  std::vector<double> u;
  /// Row-major `(ny, nx)` vertical velocity `dx_{y_var}/dt`.
  std::vector<double> v;
  /// Row-major `(ny, nx)` Euclidean speed `sqrt(u^2 + v^2)`.
  std::vector<double> speed;
};

/// @brief Marching-squares 0-contour segments and grid-crossing points for one nullcline.
struct NullclineSegments {
  /// Segment start x-coordinates.
  std::vector<double> x0;
  /// Segment start y-coordinates.
  std::vector<double> y0;
  /// Segment end x-coordinates.
  std::vector<double> x1;
  /// Segment end y-coordinates.
  std::vector<double> y1;
  /// Grid-edge and exact-zero crossing x-coordinates.
  std::vector<double> cross_x;
  /// Grid-edge and exact-zero crossing y-coordinates.
  std::vector<double> cross_y;
};

/// @brief Pair of x- and y-nullcline segment sets for a 2D phase-plane slice.
struct Nullclines2DResult {
  NullclineSegments x_nullcline; ///< Nullcline segments where `dx_{x_var}/dt = 0`.
  NullclineSegments y_nullcline; ///< Nullcline segments where `dx_{y_var}/dt = 0`.
};

/// @brief Fixed point located on a 2D phase-plane slice with linear stability classification.
struct FixedPoint2D {
  double x = 0.0;                  ///< Equilibrium coordinate in `x_var`.
  double y = 0.0;                  ///< Equilibrium coordinate in `y_var`.
  std::string classification;      ///< Stability label (e.g. `"stable_node"`, `"saddle"`).
  std::vector<double> eig_real;    ///< Real parts of full Jacobian eigenvalues.
  std::vector<double> eig_imag;    ///< Imaginary parts of full Jacobian eigenvalues.
  bool stable = false;             ///< True when `n_unstable == 0`.
  std::vector<double> u;           ///< Full equilibrium state vector (`ndim`).
  double residual_norm = 0.0;      ///< Euclidean norm `||f(u)||_2`.
  int n_unstable = 0;              ///< Number of eigenvalues with positive real part.
};

/// @brief Evaluate the 2D projected vector field on the uniform `(nx, ny)` grid defined by @p cfg.
/// @param ctx Single-node evaluation context.
/// @param cfg 2D grid and variable slice configuration.
/// @return Sampled velocities `u`, `v`, and Euclidean `speed`.
/// @throws std::invalid_argument Or `std::out_of_range` if @p ctx or @p cfg is invalid.
inline VectorField2DResult evaluate_vector_field_2d(
    const ad::NodeEvalContext &ctx, const VectorField2DConfig &cfg) {
  FastNodeEvaluator ev;
  if (!ev.init_from_context(ctx)) {
    throw std::invalid_argument(
        "evaluate_vector_field_2d: invalid NodeEvalContext");
  }
  const int ndim = ev.ndim;
  const size_t N = static_cast<size_t>(ndim);
  if (cfg.nx < 1 || cfg.ny < 1) {
    throw std::invalid_argument(
        "evaluate_vector_field_2d: nx and ny must be >= 1");
  }
  if (!std::isfinite(cfg.x_min) || !std::isfinite(cfg.x_max) ||
      !std::isfinite(cfg.y_min) || !std::isfinite(cfg.y_max)) {
    throw std::invalid_argument(
        "evaluate_vector_field_2d: bounds must be finite");
  }
  if (cfg.x_var < 0 || cfg.x_var >= ndim) {
    throw std::out_of_range("evaluate_vector_field_2d: x_var out of range");
  }
  if (!cfg.fixed_state.empty() && cfg.fixed_state.size() != N) {
    throw std::invalid_argument(
        "evaluate_vector_field_2d: fixed_state length != ndim");
  }

  const bool has_y = (cfg.y_var >= 0 && cfg.y_var < ndim);
  std::vector<double> u =
      cfg.fixed_state.empty() ? std::vector<double>(N, 0.0) : cfg.fixed_state;
  std::vector<double> f(N, 0.0);

  VectorField2DResult res;
  res.nx = cfg.nx;
  res.ny = cfg.ny;
  const size_t nx_sz = static_cast<size_t>(cfg.nx);
  const size_t ny_sz = static_cast<size_t>(cfg.ny);
  res.u.resize(nx_sz * ny_sz, 0.0);
  res.v.resize(nx_sz * ny_sz, 0.0);
  res.speed.resize(nx_sz * ny_sz, 0.0);

  const double step_x =
      (cfg.nx > 1) ? ((cfg.x_max - cfg.x_min) / static_cast<double>(cfg.nx - 1))
                   : 0.0;
  const double step_y =
      (cfg.ny > 1) ? ((cfg.y_max - cfg.y_min) / static_cast<double>(cfg.ny - 1))
                   : 0.0;

  for (int iy = 0; iy < cfg.ny; ++iy) {
    const double yv = (cfg.ny > 1) ? (cfg.y_min + step_y * static_cast<double>(iy))
                                   : (0.5 * (cfg.y_min + cfg.y_max));
    if (has_y) u[static_cast<size_t>(cfg.y_var)] = yv;
    const size_t row_off = static_cast<size_t>(iy) * nx_sz;
    for (int ix = 0; ix < cfg.nx; ++ix) {
      const double xv = (cfg.nx > 1)
                            ? (cfg.x_min + step_x * static_cast<double>(ix))
                            : (0.5 * (cfg.x_min + cfg.x_max));
      u[static_cast<size_t>(cfg.x_var)] = xv;
      ev.eval(u.data(), f.data());
      const double fx = f[static_cast<size_t>(cfg.x_var)];
      const double fy = has_y ? f[static_cast<size_t>(cfg.y_var)] : 0.0;
      const size_t idx = row_off + static_cast<size_t>(ix);
      res.u[idx] = fx;
      res.v[idx] = fy;
      res.speed[idx] = std::hypot(fx, fy);
    }
  }
  return res;
}

namespace detail {

inline void extract_nullcline_from_grid(const std::vector<double> &Z,
                                        const std::vector<double> &xs,
                                        const std::vector<double> &ys,
                                        NullclineSegments &out) {
  const size_t nx = xs.size();
  const size_t ny = ys.size();
  if (Z.size() != nx * ny || nx < 2u || ny < 2u) return;

  // 1) Marching-squares 0-contour segment extraction
  auto edge_point = [](double x_a, double y_a, double v_a, double x_b,
                       double y_b, double v_b, double &ox, double &oy) {
    const double denom = v_a - v_b;
    double t = 0.5;
    if (std::fabs(denom) > 1e-30) {
      t = v_a / denom;
      if (t < 0.0) t = 0.0;
      else if (t > 1.0) t = 1.0;
    }
    ox = x_a + t * (x_b - x_a);
    oy = y_a + t * (y_b - y_a);
  };

  auto emit_seg = [&](double x0, double y0, double x1, double y1) {
    out.x0.push_back(x0);
    out.y0.push_back(y0);
    out.x1.push_back(x1);
    out.y1.push_back(y1);
  };

  for (size_t i = 0; i + 1u < ny; ++i) {
    const double y_lo = ys[i];
    const double y_hi = ys[i + 1u];
    const size_t r0 = i * nx;
    const size_t r1 = (i + 1u) * nx;
    for (size_t j = 0; j + 1u < nx; ++j) {
      const double x_lo = xs[j];
      const double x_hi = xs[j + 1u];
      const double v0 = Z[r0 + j];
      const double v1 = Z[r0 + j + 1u];
      const double v2 = Z[r1 + j + 1u];
      const double v3 = Z[r1 + j];
      if (!std::isfinite(v0) || !std::isfinite(v1) || !std::isfinite(v2) ||
          !std::isfinite(v3)) {
        continue;
      }

      const int mask = ((v0 > 0.0) ? 1 : 0) | ((v1 > 0.0) ? 2 : 0) |
                       ((v2 > 0.0) ? 4 : 0) | ((v3 > 0.0) ? 8 : 0);
      if (mask == 0 || mask == 15) continue;

      double ex[4]{}, ey[4]{};
      if (mask == 1 || mask == 14 || mask == 2 || mask == 13 || mask == 3 ||
          mask == 12 || mask == 5 || mask == 6 || mask == 9 || mask == 10) {
        edge_point(x_lo, y_lo, v0, x_hi, y_lo, v1, ex[0], ey[0]);
      }
      if (mask == 2 || mask == 13 || mask == 3 || mask == 12 || mask == 4 ||
          mask == 11 || mask == 5 || mask == 10) {
        edge_point(x_hi, y_lo, v1, x_hi, y_hi, v2, ex[1], ey[1]);
      }
      if (mask == 4 || mask == 11 || mask == 6 || mask == 9 || mask == 7 ||
          mask == 8 || mask == 5 || mask == 10) {
        edge_point(x_hi, y_hi, v2, x_lo, y_hi, v3, ex[2], ey[2]);
      }
      if (mask == 1 || mask == 14 || mask == 3 || mask == 12 || mask == 7 ||
          mask == 8 || mask == 5 || mask == 10) {
        edge_point(x_lo, y_hi, v3, x_lo, y_lo, v0, ex[3], ey[3]);
      }

      switch (mask) {
        case 1:
        case 14:
          emit_seg(ex[3], ey[3], ex[0], ey[0]);
          break;
        case 2:
        case 13:
          emit_seg(ex[0], ey[0], ex[1], ey[1]);
          break;
        case 3:
        case 12:
          emit_seg(ex[3], ey[3], ex[1], ey[1]);
          break;
        case 4:
        case 11:
          emit_seg(ex[1], ey[1], ex[2], ey[2]);
          break;
        case 6:
        case 9:
          emit_seg(ex[0], ey[0], ex[2], ey[2]);
          break;
        case 7:
        case 8:
          emit_seg(ex[3], ey[3], ex[2], ey[2]);
          break;
        case 5: {
          const double vc = 0.25 * (v0 + v1 + v2 + v3);
          if (vc > 0.0) {
            emit_seg(ex[3], ey[3], ex[2], ey[2]);
            emit_seg(ex[0], ey[0], ex[1], ey[1]);
          } else {
            emit_seg(ex[3], ey[3], ex[0], ey[0]);
            emit_seg(ex[1], ey[1], ex[2], ey[2]);
          }
          break;
        }
        case 10: {
          const double vc = 0.25 * (v0 + v1 + v2 + v3);
          if (vc > 0.0) {
            emit_seg(ex[3], ey[3], ex[0], ey[0]);
            emit_seg(ex[1], ey[1], ex[2], ey[2]);
          } else {
            emit_seg(ex[3], ey[3], ex[2], ey[2]);
            emit_seg(ex[0], ey[0], ex[1], ey[1]);
          }
          break;
        }
        default:
          break;
      }
    }
  }

  // 2) Exact zeros + horizontal/vertical edge crossings (matching WASM bridge)
  for (size_t i = 0; i < ny; ++i) {
    for (size_t j = 0; j < nx; ++j) {
      if (Z[i * nx + j] == 0.0) {
        out.cross_x.push_back(xs[j]);
        out.cross_y.push_back(ys[i]);
      }
    }
  }
  for (size_t i = 0; i < ny; ++i) {
    const size_t row = i * nx;
    for (size_t j = 0; j + 1u < nx; ++j) {
      const double z0 = Z[row + j];
      const double z1 = Z[row + j + 1u];
      if (std::isfinite(z0) && std::isfinite(z1) &&
          ((z0 < 0.0 && z1 > 0.0) || (z0 > 0.0 && z1 < 0.0))) {
        const double az0 = std::fabs(z0);
        const double t = az0 / (az0 + std::fabs(z1));
        out.cross_x.push_back(xs[j] + t * (xs[j + 1u] - xs[j]));
        out.cross_y.push_back(ys[i]);
      }
    }
  }
  for (size_t i = 0; i + 1u < ny; ++i) {
    const size_t row0 = i * nx;
    const size_t row1 = (i + 1u) * nx;
    for (size_t j = 0; j < nx; ++j) {
      const double z0 = Z[row0 + j];
      const double z1 = Z[row1 + j];
      if (std::isfinite(z0) && std::isfinite(z1) &&
          ((z0 < 0.0 && z1 > 0.0) || (z0 > 0.0 && z1 < 0.0))) {
        const double az0 = std::fabs(z0);
        const double t = az0 / (az0 + std::fabs(z1));
        out.cross_x.push_back(xs[j]);
        out.cross_y.push_back(ys[i] + t * (ys[i + 1u] - ys[i]));
      }
    }
  }
}

}  // namespace detail

/// @brief Compute 2D x- and y-nullcline segments using marching-squares 0-contour extraction.
/// @param ctx Single-node evaluation context.
/// @param cfg 2D grid configuration (`nx >= 2`, `ny >= 2`).
/// @return Extracted x- and y-nullcline line segments and crossings.
/// @throws std::invalid_argument If `cfg.nx < 2` or `cfg.ny < 2`.
inline Nullclines2DResult compute_nullclines_2d(
    const ad::NodeEvalContext &ctx, const VectorField2DConfig &cfg) {
  if (cfg.nx < 2 || cfg.ny < 2) {
    throw std::invalid_argument(
        "compute_nullclines_2d: nx and ny must be >= 2");
  }
  const VectorField2DResult vf = evaluate_vector_field_2d(ctx, cfg);

  const size_t nx_sz = static_cast<size_t>(cfg.nx);
  const size_t ny_sz = static_cast<size_t>(cfg.ny);
  std::vector<double> xs(nx_sz), ys(ny_sz);
  const double step_x =
      (cfg.x_max - cfg.x_min) / static_cast<double>(cfg.nx - 1);
  const double step_y =
      (cfg.y_max - cfg.y_min) / static_cast<double>(cfg.ny - 1);
  for (size_t j = 0; j < nx_sz; ++j) {
    xs[j] = cfg.x_min + step_x * static_cast<double>(j);
  }
  for (size_t i = 0; i < ny_sz; ++i) {
    ys[i] = cfg.y_min + step_y * static_cast<double>(i);
  }

  Nullclines2DResult out;
  detail::extract_nullcline_from_grid(vf.u, xs, ys, out.x_nullcline);
  const int ndim = ctx.ndim();
  if (cfg.y_var >= 0 && cfg.y_var < ndim) {
    detail::extract_nullcline_from_grid(vf.v, xs, ys, out.y_nullcline);
  }
  return out;
}

/// @brief Locate and classify fixed points on the 2D slice via multi-start Newton iteration.
/// @param ctx Single-node evaluation context.
/// @param cfg 2D grid slice bounds and `fixed_state`.
/// @param n_seed_x Number of Newton seed points along x.
/// @param n_seed_y Number of Newton seed points along y.
/// @param tol Residual norm convergence tolerance.
/// @param max_iter Maximum damped Newton iterations per seed.
/// @return Deduplicated list of converged fixed points with linear stability.
/// @throws std::invalid_argument Or `std::out_of_range` if @p ctx or @p cfg is invalid.
inline std::vector<FixedPoint2D> find_fixed_points_2d(
    const ad::NodeEvalContext &ctx, const VectorField2DConfig &cfg,
    int n_seed_x = 6, int n_seed_y = 6, double tol = 1e-8,
    int max_iter = 40) {
  FastNodeEvaluator ev;
  if (!ev.init_from_context(ctx)) {
    throw std::invalid_argument("find_fixed_points_2d: invalid NodeEvalContext");
  }
  const int ndim = ev.ndim;
  const size_t N = static_cast<size_t>(ndim);
  if (cfg.x_var < 0 || cfg.x_var >= ndim) {
    throw std::out_of_range("find_fixed_points_2d: x_var out of range");
  }
  if (!std::isfinite(cfg.x_min) || !std::isfinite(cfg.x_max)) {
    throw std::invalid_argument("find_fixed_points_2d: non-finite x bounds");
  }
  const bool has_y =
      (cfg.y_var >= 0 && cfg.y_var < ndim && cfg.y_var != cfg.x_var);
  if (has_y && (!std::isfinite(cfg.y_min) || !std::isfinite(cfg.y_max))) {
    throw std::invalid_argument("find_fixed_points_2d: non-finite y bounds");
  }
  if (!cfg.fixed_state.empty() && cfg.fixed_state.size() != N) {
    throw std::invalid_argument(
        "find_fixed_points_2d: fixed_state length != ndim");
  }

  double x0 = cfg.x_min;
  double x1 = cfg.x_max;
  if (x0 > x1) std::swap(x0, x1);
  double y0 = cfg.y_min;
  double y1 = cfg.y_max;
  if (has_y && y0 > y1) std::swap(y0, y1);

  const int gx = std::max(1, n_seed_x);
  const int gy = has_y ? std::max(1, n_seed_y) : 1;
  const int n_iter_max = std::min(200, std::max(1, max_iter));
  const double root_tol =
      (std::isfinite(tol) && tol > 0.0) ? std::max(1e-15, tol) : 1e-8;

  const double x_span = std::max(1e-9, x1 - x0);
  const double y_span = has_y ? std::max(1e-9, y1 - y0) : 1.0;

  std::vector<double> base_u =
      cfg.fixed_state.empty() ? std::vector<double>(N, 0.0) : cfg.fixed_state;

  // Pre-allocate Dual<double, 8> buffers once for exact 2x2 slice Jacobian.
  using D = ::tvb::ad::Dual<double, 8>;
  std::vector<D> x_d(N), dx_d(N);
  std::vector<D> p_d(ev.p_eval.size());
  for (size_t i = 0; i < ev.p_eval.size(); ++i) p_d[i] = D(ev.p_eval[i]);
  std::vector<D> c_d(ev.c_buf.size());
  for (size_t i = 0; i < ev.c_buf.size(); ++i) c_d[i] = D(ev.c_buf[i]);
  std::vector<D> lc_d(ev.lc_buf.size());
  for (size_t i = 0; i < ev.lc_buf.size(); ++i) lc_d[i] = D(ev.lc_buf[i]);
  std::vector<D> drv_d(ev.drv_buf.size());
  for (size_t i = 0; i < ev.drv_buf.size(); ++i) drv_d[i] = D(ev.drv_buf[i]);

  const D *p_ptr = p_d.empty() ? nullptr : p_d.data();
  const D *lc_ptr = lc_d.empty() ? nullptr : lc_d.data();
  const D *drv_ptr = drv_d.empty() ? nullptr : drv_d.data();
  const bool is_neural_ode = (ev.ctx.model_id == ::tvb::MOD_NEURAL_ODE);

  const size_t six = static_cast<size_t>(cfg.x_var);
  const size_t siy = has_y ? static_cast<size_t>(cfg.y_var) : 0u;

  std::vector<double> u_trial = base_u;
  std::vector<double> f_trial(N, 0.0);

  auto eval_slice_jac = [&](double xv, double yv, double &fx, double &fy,
                            double &j00, double &j01, double &j10,
                            double &j11) -> bool {
    for (size_t i = 0; i < N; ++i) x_d[i] = D(base_u[i]);
    x_d[six] = D(xv);
    x_d[six].dot[0] = 1.0;
    if (has_y) {
      x_d[siy] = D(yv);
      x_d[siy].dot[1] = 1.0;
    }
    if (is_neural_ode) {
      const D *c_ptr =
          (ev.ctx.n_cvar > 0 && !c_d.empty()) ? c_d.data() : nullptr;
      ::tvb::neural_ode_dfun_ad<D, double>(&ev.ctx.neural_ode.desc,
                                           ev.ctx.neural_ode.weights.data(), 1,
                                           ev.ctx.n_modes, x_d.data(), c_ptr,
                                           p_ptr, lc_ptr, dx_d.data());
    } else {
      ad::eval_model_ad<D>(ev.ctx.model_id, 1, ev.ctx.n_modes, ev.ctx.n_parm,
                           ev.ctx.n_cvar, x_d.data(), c_d.data(), p_ptr,
                           drv_ptr, lc_ptr, dx_d.data());
    }
    fx = dx_d[six].val;
    j00 = dx_d[six].dot[0];
    if (has_y) {
      fy = dx_d[siy].val;
      j01 = dx_d[six].dot[1];
      j10 = dx_d[siy].dot[0];
      j11 = dx_d[siy].dot[1];
      return std::isfinite(fx) && std::isfinite(fy) && std::isfinite(j00) &&
             std::isfinite(j01) && std::isfinite(j10) && std::isfinite(j11);
    }
    fy = 0.0;
    j01 = 0.0;
    j10 = 0.0;
    j11 = 0.0;
    return std::isfinite(fx) && std::isfinite(j00);
  };

  std::vector<FixedPoint2D> fps;
  const double step_x =
      (gx > 1) ? ((x1 - x0) / static_cast<double>(gx - 1)) : 0.0;
  const double step_y =
      (has_y && gy > 1) ? ((y1 - y0) / static_cast<double>(gy - 1)) : 0.0;
  const double max_step = 0.5 * std::max(x_span, y_span);
  const double eps_box_x = 1e-6 * x_span;
  const double eps_box_y = 1e-6 * y_span;

  for (int gi = 0; gi < gx; ++gi) {
    const double x_start =
        (gx > 1) ? (x0 + step_x * static_cast<double>(gi)) : (0.5 * (x0 + x1));
    for (int gj = 0; gj < gy; ++gj) {
      const double y_start =
          has_y ? ((gy > 1) ? (y0 + step_y * static_cast<double>(gj))
                            : (0.5 * (y0 + y1)))
                : 0.0;
      double xv = x_start;
      double yv = y_start;
      bool converged = false;
      double fx = 0.0, fy = 0.0, j00 = 0.0, j01 = 0.0, j10 = 0.0, j11 = 0.0;

      for (int it = 0; it < n_iter_max; ++it) {
        if (!eval_slice_jac(xv, yv, fx, fy, j00, j01, j10, j11)) break;
        const double res = has_y ? std::hypot(fx, fy) : std::fabs(fx);
        if (res <= root_tol) {
          converged = true;
          break;
        }

        double dx = 0.0, dy = 0.0;
        if (!has_y) {
          if (std::fabs(j00) > 1e-14) {
            dx = -fx / j00;
          } else {
            const double denom = j00 * j00 + 1e-8;
            dx = -(j00 * fx) / denom;
          }
        } else {
          const double det = j00 * j11 - j01 * j10;
          const double jscale =
              j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11;
          if (std::fabs(det) > 1e-14 * (jscale + 1e-12)) {
            const double inv_det = 1.0 / det;
            dx = (-fx * j11 + fy * j01) * inv_det;
            dy = (-j00 * fy + j10 * fx) * inv_det;
          } else {
            // 2x2 Levenberg-Marquardt damped normal equations
            const double a00 = j00 * j00 + j10 * j10;
            const double a01 = j00 * j01 + j10 * j11;
            const double a11 = j01 * j01 + j11 * j11;
            const double lam = std::max(1e-8, 1e-6 * std::max(a00, a11));
            const double m00 = a00 + lam;
            const double m11 = a11 + lam;
            const double mdet = m00 * m11 - a01 * a01;
            if (!(std::fabs(mdet) > 1e-24)) break;
            const double r0 = -(j00 * fx + j10 * fy);
            const double r1 = -(j01 * fx + j11 * fy);
            dx = (r0 * m11 - r1 * a01) / mdet;
            dy = (m00 * r1 - a01 * r0) / mdet;
          }
        }

        if (!std::isfinite(dx) || !std::isfinite(dy)) break;
        const double step_len = has_y ? std::hypot(dx, dy) : std::fabs(dx);
        if (step_len > max_step && step_len > 0.0) {
          const double sc = max_step / step_len;
          dx *= sc;
          dy *= sc;
        }

        // Armijo backtracking using scalar eval_f
        double alpha = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < 10; ++ls) {
          const double xt = std::min(x1, std::max(x0, xv + alpha * dx));
          const double yt =
              has_y ? std::min(y1, std::max(y0, yv + alpha * dy)) : 0.0;
          u_trial[six] = xt;
          if (has_y) u_trial[siy] = yt;
          ev.eval(u_trial.data(), f_trial.data());
          const double tfx = f_trial[six];
          const double tfy = has_y ? f_trial[siy] : 0.0;
          if (std::isfinite(tfx) && std::isfinite(tfy)) {
            const double tres = has_y ? std::hypot(tfx, tfy) : std::fabs(tfx);
            if (tres < (1.0 - 1e-4 * alpha) * res || tres <= root_tol) {
              xv = xt;
              yv = yt;
              accepted = true;
              if (tres <= root_tol) converged = true;
              break;
            }
          }
          alpha *= 0.5;
        }
        if (!accepted || converged) break;
      }

      if (!converged) continue;
      if (xv < x0 - eps_box_x || xv > x1 + eps_box_x) continue;
      if (has_y && (yv < y0 - eps_box_y || yv > y1 + eps_box_y)) continue;

      if (!eval_slice_jac(xv, yv, fx, fy, j00, j01, j10, j11)) continue;
      const double final_res = has_y ? std::hypot(fx, fy) : std::fabs(fx);
      if (final_res > root_tol * 10.0) continue;

      int dup_idx = -1;
      for (size_t k = 0; k < fps.size(); ++k) {
        const double dnx = (xv - fps[k].x) / x_span;
        const double dny = has_y ? ((yv - fps[k].y) / y_span) : 0.0;
        if (std::hypot(dnx, dny) < 1e-3) {
          dup_idx = static_cast<int>(k);
          break;
        }
      }
      if (dup_idx >= 0 &&
          final_res >= fps[static_cast<size_t>(dup_idx)].residual_norm) {
        continue;
      }

      std::vector<double> wr, wi;
      if (has_y) {
        const double J2[4] = {j00, j01, j10, j11};
        compute_real_eigenvalues(2, J2, wr, wi);
      } else {
        wr = {j00};
        wi = {0.0};
      }
      const StabilitySummary st = classify_equilibrium_stability(wr, wi);

      FixedPoint2D fp;
      fp.x = xv;
      fp.y = has_y ? yv : 0.0;
      fp.classification = st.label;
      fp.eig_real = std::move(wr);
      fp.eig_imag = std::move(wi);
      fp.stable = st.stable;
      fp.u = base_u;
      fp.u[six] = xv;
      if (has_y) fp.u[siy] = yv;
      fp.residual_norm = final_res;
      fp.n_unstable = st.n_unstable;

      if (dup_idx >= 0) {
        fps[static_cast<size_t>(dup_idx)] = std::move(fp);
      } else {
        fps.push_back(std::move(fp));
      }
    }
  }

  std::sort(fps.begin(), fps.end(),
            [](const FixedPoint2D &a, const FixedPoint2D &b) {
              if (a.x != b.x) return a.x < b.x;
              return a.y < b.y;
            });
  return fps;
}

/// @brief Integrate a single-node trajectory into caller-supplied @p out_traj (`(max_steps + 1) * (ndim + 1)` doubles).
///
/// `integrator_kind == 0` selects deterministic RK4; `integrator_kind == 1`
/// selects Stratonovich Heun with additive `noise_sigma` and `seed`.
/// @param ev Initialized single-node evaluator.
/// @param u0 Initial state vector of length `ev.ndim`.
/// @param integrator_kind `0` for RK4, `1` for Stratonovich Heun.
/// @param dt Positive finite fixed time step.
/// @param t_max Maximum integration time.
/// @param max_steps Maximum step budget (`>= 0`).
/// @param noise_sigma Optional per-variable noise standard deviations (`ndim`), or `nullptr`.
/// @param seed Deterministic RNG seed when `integrator_kind == 1`.
/// @param bounds_lo Optional per-variable lower clamp bounds (`ndim`), or `nullptr`.
/// @param bounds_hi Optional per-variable upper clamp bounds (`ndim`), or `nullptr`.
/// @param has_bounds Whether to enforce `bounds_lo` / `bounds_hi` clamping.
/// @param out_traj Preallocated output buffer receiving `[t, state...]` rows.
/// @param out_n_steps Optional output receiving number of recorded rows.
/// @return `0` on success, negative status code on invalid input.
inline int integrate_node_trajectory_into(
    const FastNodeEvaluator &ev, const double *u0, int integrator_kind,
    double dt, double t_max, int max_steps, const double *noise_sigma,
    uint32_t seed, const double *bounds_lo, const double *bounds_hi,
    bool has_bounds, double *out_traj, int *out_n_steps) {
  if (out_n_steps != nullptr) *out_n_steps = 0;
  if (u0 == nullptr || out_traj == nullptr || !std::isfinite(dt) || dt <= 0.0 ||
      !std::isfinite(t_max) || max_steps < 0) {
    return -1;
  }
  const int ndim = ev.ndim;
  if (ndim <= 0) return -2;
  const size_t N = static_cast<size_t>(ndim);
  const size_t stride = N + 1u;

  auto clamp_vec = [&](std::vector<double> &v) {
    if (!has_bounds) return;
    for (size_t i = 0; i < N; ++i) {
      if (bounds_lo != nullptr && std::isfinite(bounds_lo[i]) &&
          v[i] < bounds_lo[i]) {
        v[i] = bounds_lo[i];
      }
      if (bounds_hi != nullptr && std::isfinite(bounds_hi[i]) &&
          v[i] > bounds_hi[i]) {
        v[i] = bounds_hi[i];
      }
    }
  };

  auto vec_all_finite = [&](const std::vector<double> &v) -> bool {
    for (size_t i = 0; i < N; ++i) {
      if (!std::isfinite(v[i])) return false;
    }
    return true;
  };

  std::vector<double> y(u0, u0 + N);
  clamp_vec(y);
  if (!vec_all_finite(y)) return 0;

  auto write_row = [&](int row_idx, double t_val,
                       const std::vector<double> &state) {
    double *dst = out_traj + static_cast<size_t>(row_idx) * stride;
    dst[0] = t_val;
    for (size_t i = 0; i < N; ++i) dst[1u + i] = state[i];
  };

  int n_rows = 0;
  double t = 0.0;
  write_row(n_rows++, t, y);
  const double t_stop = t_max - 1e-12 * std::max(1.0, t_max);

  if (integrator_kind == 0) {
    std::vector<double> k1(N), k2(N), k3(N), k4(N), y_tmp(N), y_next(N);
    for (int step = 0; step < max_steps && t < t_stop; ++step) {
      const double h = std::min(dt, t_max - t);
      const double hh = 0.5 * h;
      const double h6 = h / 6.0;

      ev.eval(y.data(), k1.data());
      if (!vec_all_finite(k1)) break;

      for (size_t i = 0; i < N; ++i) y_tmp[i] = y[i] + hh * k1[i];
      clamp_vec(y_tmp);
      ev.eval(y_tmp.data(), k2.data());
      if (!vec_all_finite(k2)) break;

      for (size_t i = 0; i < N; ++i) y_tmp[i] = y[i] + hh * k2[i];
      clamp_vec(y_tmp);
      ev.eval(y_tmp.data(), k3.data());
      if (!vec_all_finite(k3)) break;

      for (size_t i = 0; i < N; ++i) y_tmp[i] = y[i] + h * k3[i];
      clamp_vec(y_tmp);
      ev.eval(y_tmp.data(), k4.data());
      if (!vec_all_finite(k4)) break;

      for (size_t i = 0; i < N; ++i) {
        y_next[i] = y[i] + h6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
      }
      clamp_vec(y_next);
      if (!vec_all_finite(y_next)) break;

      y.swap(y_next);
      t += h;
      write_row(n_rows++, t, y);
    }
  } else {
    DeterministicRng rng(seed);
    std::vector<double> fn(N), f_tilde(N), y_tilde(N), y_next(N), g_dw(N);
    for (int step = 0; step < max_steps && t < t_stop; ++step) {
      const double h = std::min(dt, t_max - t);
      const double sqrt_h = std::sqrt(h);
      for (size_t i = 0; i < N; ++i) {
        const double sig = (noise_sigma != nullptr) ? noise_sigma[i] : 0.0;
        g_dw[i] = sig * sqrt_h * rng.normal();
      }

      ev.eval(y.data(), fn.data());
      if (!vec_all_finite(fn)) break;

      for (size_t i = 0; i < N; ++i) {
        y_tilde[i] = y[i] + fn[i] * h + g_dw[i];
      }
      clamp_vec(y_tilde);
      if (!vec_all_finite(y_tilde)) break;

      ev.eval(y_tilde.data(), f_tilde.data());
      if (!vec_all_finite(f_tilde)) break;

      for (size_t i = 0; i < N; ++i) {
        y_next[i] = y[i] + 0.5 * (fn[i] + f_tilde[i]) * h + g_dw[i];
      }
      clamp_vec(y_next);
      if (!vec_all_finite(y_next)) break;

      y.swap(y_next);
      t += h;
      write_row(n_rows++, t, y);
    }
  }

  if (out_n_steps != nullptr) *out_n_steps = n_rows;
  return 0;
}

/// @brief Integrate a 2D-initialized deterministic RK4 trajectory and return `[t, state...]` rows.
/// @param ctx Single-node evaluation context.
/// @param x_var State variable index initialized to @p x0.
/// @param y_var State variable index initialized to @p y0 (`-1` to ignore).
/// @param fixed_state Baseline state vector (`ndim`), or empty for zeros.
/// @param x0 Initial coordinate for `x_var`.
/// @param y0 Initial coordinate for `y_var`.
/// @param dt Positive finite RK4 step size.
/// @param n_steps Non-negative number of integration steps.
/// @return Flat row-major trajectory `[t, state...]` of shape `(n_rows, ndim + 1)`.
/// @throws std::invalid_argument Or `std::out_of_range` or `std::runtime_error` on failure.
inline std::vector<double> integrate_trajectory_2d(
    const ad::NodeEvalContext &ctx, int x_var, int y_var,
    const std::vector<double> &fixed_state, double x0, double y0, double dt,
    int n_steps) {
  FastNodeEvaluator ev;
  if (!ev.init_from_context(ctx)) {
    throw std::invalid_argument(
        "integrate_trajectory_2d: invalid NodeEvalContext");
  }
  const int ndim = ev.ndim;
  const size_t N = static_cast<size_t>(ndim);
  if (x_var < 0 || x_var >= ndim) {
    throw std::out_of_range("integrate_trajectory_2d: x_var out of range");
  }
  if (!fixed_state.empty() && fixed_state.size() != N) {
    throw std::invalid_argument(
        "integrate_trajectory_2d: fixed_state length != ndim");
  }
  if (!std::isfinite(x0) || !std::isfinite(y0) || !std::isfinite(dt) ||
      dt <= 0.0 || n_steps < 0) {
    throw std::invalid_argument(
        "integrate_trajectory_2d: invalid initial point, dt, or n_steps");
  }

  std::vector<double> u0 =
      fixed_state.empty() ? std::vector<double>(N, 0.0) : fixed_state;
  u0[static_cast<size_t>(x_var)] = x0;
  if (y_var >= 0 && y_var < ndim) {
    u0[static_cast<size_t>(y_var)] = y0;
  }

  const size_t n_traj_rows = static_cast<size_t>(n_steps) + 1u;
  if (n_traj_rows > std::numeric_limits<size_t>::max() / (N + 1u)) {
    throw std::overflow_error(
        "integrate_trajectory_2d: trajectory buffer size overflow");
  }
  std::vector<double> traj(n_traj_rows * (N + 1u), 0.0);
  int n_rows = 0;
  const double t_max = dt * static_cast<double>(n_steps);
  const int rc = integrate_node_trajectory_into(
      ev, u0.data(), /*integrator_kind=*/0, dt, t_max, n_steps, nullptr, 0u,
      nullptr, nullptr, false, traj.data(), &n_rows);
  if (rc != 0) {
    throw std::runtime_error("integrate_trajectory_2d: integration failed");
  }
  traj.resize(static_cast<size_t>(std::max(0, n_rows)) * (N + 1u));
  return traj;
}

/// @brief Return ABI version compiled into `phase_plane_engine`.
/// @return Packed monotonic ABI version integer.
uint32_t phase_plane_engine_abi_version() noexcept;

/// @}
}  // namespace tvb::ir::bifurcation
