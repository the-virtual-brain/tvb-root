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

#include "tvb/fit/tvb_mcmc_diagnostics.hpp"
#include "tvb/fit/tvb_stan_pathfinder.hpp"
#include "tvb/fit/tvb_stan_nuts.hpp"
#include "tvb/fit/tvb_stan_laplace.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tvb/core/parallel_for.hpp"
#include "tvb/core/tvb_linalg.hpp"
#include "tvb/fit/tvb_priors.hpp"
#include "tvb/sim/tvb_features.hpp"

namespace tvb::infer {

namespace mcmc_detail {

inline std::vector<double> split_chains(const double *x, int m, int n,
                                        int &m_out, int &n_out) {
  const int half = n / 2;
  m_out = 2 * m;
  n_out = half;
  std::vector<double> out(static_cast<size_t>(m_out) * n_out);
  for (int c = 0; c < m; ++c) {
    const double *row = x + static_cast<size_t>(c) * n;
    std::copy(row, row + half, out.data() + static_cast<size_t>(c) * half);
    std::copy(row + (n - half), row + n,
              out.data() + static_cast<size_t>(c + m) * half);
  }
  return out;
}

inline std::vector<double> z_scale(const std::vector<double> &x) {
  const size_t N = x.size();
  std::vector<double> out(N);
  if (N == 0u) return out;
  for (double v : x) {
    if (!std::isfinite(v)) {
      std::fill(out.begin(), out.end(),
                std::numeric_limits<double>::quiet_NaN());
      return out;
    }
  }
  std::vector<size_t> idx(N);
  std::iota(idx.begin(), idx.end(), size_t{0});
  std::sort(idx.begin(), idx.end(),
            [&](size_t a, size_t b) { return x[a] < x[b]; });

  const double denom = static_cast<double>(N) + 0.25;
  size_t i = 0;
  while (i < N) {
    size_t j = i + 1u;
    while (j < N && x[idx[j]] == x[idx[i]]) ++j;
    const double avg_rank = 0.5 * (static_cast<double>(i + 1u) +
                                   static_cast<double>(j));
    const double z = prior_detail::inv_norm_cdf((avg_rank - 0.375) / denom);
    for (size_t k = i; k < j; ++k) out[idx[k]] = z;
    i = j;
  }
  return out;
}

inline double rhat_basic(const std::vector<double> &x, int m, int n) {
  if (m < 2 || n < 2) return std::numeric_limits<double>::quiet_NaN();
  for (double v : x) {
    if (!std::isfinite(v)) return std::numeric_limits<double>::quiet_NaN();
  }
  std::vector<double> cmeans(static_cast<size_t>(m), 0.0);
  double within = 0.0;
  for (int c = 0; c < m; ++c) {
    const double *row = x.data() + static_cast<size_t>(c) * n;
    double sum = 0.0;
    for (int t = 0; t < n; ++t) sum += row[t];
    const double mu = sum / static_cast<double>(n);
    cmeans[static_cast<size_t>(c)] = mu;
    double vsum = 0.0;
    for (int t = 0; t < n; ++t) {
      const double dv = row[t] - mu;
      vsum += dv * dv;
    }
    within += vsum / static_cast<double>(n - 1);
  }
  within /= static_cast<double>(m);
  if (!std::isfinite(within) || within <= 0.0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  double gmean = 0.0;
  for (double cm : cmeans) gmean += cm;
  gmean /= static_cast<double>(m);
  double bsum = 0.0;
  for (double cm : cmeans) {
    const double dv = cm - gmean;
    bsum += dv * dv;
  }
  const double between =
      static_cast<double>(n) * (bsum / static_cast<double>(m - 1));
  return std::sqrt((between / within + static_cast<double>(n - 1)) /
                   static_cast<double>(n));
}

inline double ess_basic(const std::vector<double> &x, int m, int n) {
  if (m < 1 || n < 4) return std::numeric_limits<double>::quiet_NaN();
  for (double v : x) {
    if (!std::isfinite(v)) return std::numeric_limits<double>::quiet_NaN();
  }

  int fft_sz = 1;
  while (fft_sz < 2 * n) fft_sz <<= 1;
  tvb::detail::Radix2FftPlan fft;
  fft.init(fft_sz);

  std::vector<double> re(static_cast<size_t>(fft_sz));
  std::vector<double> im(static_cast<size_t>(fft_sz));
  std::vector<double> acov_mean(static_cast<size_t>(n), 0.0);
  std::vector<double> cmeans(static_cast<size_t>(m), 0.0);

  for (int c = 0; c < m; ++c) {
    const double *row = x.data() + static_cast<size_t>(c) * n;
    double sum = 0.0;
    for (int t = 0; t < n; ++t) sum += row[t];
    const double mu = sum / static_cast<double>(n);
    cmeans[static_cast<size_t>(c)] = mu;

    std::fill(re.begin(), re.end(), 0.0);
    std::fill(im.begin(), im.end(), 0.0);
    for (int t = 0; t < n; ++t) re[static_cast<size_t>(t)] = row[t] - mu;
    fft.transform(re.data(), im.data(), false);
    for (int k = 0; k < fft_sz; ++k) {
      const double rk = re[static_cast<size_t>(k)];
      const double ik = im[static_cast<size_t>(k)];
      re[static_cast<size_t>(k)] = rk * rk + ik * ik;
      im[static_cast<size_t>(k)] = 0.0;
    }
    fft.transform(re.data(), im.data(), true);
    for (int t = 0; t < n; ++t) {
      acov_mean[static_cast<size_t>(t)] +=
          re[static_cast<size_t>(t)] / static_cast<double>(n);
    }
  }
  for (int t = 0; t < n; ++t) acov_mean[static_cast<size_t>(t)] /= m;

  const double mean_var =
      acov_mean[0] * static_cast<double>(n) / static_cast<double>(n - 1);
  double var_plus = mean_var * static_cast<double>(n - 1) / static_cast<double>(n);
  if (m > 1) {
    double gmean = 0.0;
    for (double cm : cmeans) gmean += cm;
    gmean /= static_cast<double>(m);
    double bsum = 0.0;
    for (double cm : cmeans) {
      const double dv = cm - gmean;
      bsum += dv * dv;
    }
    var_plus += bsum / static_cast<double>(m - 1);
  }
  if (!(var_plus > 0.0) || !std::isfinite(var_plus)) {
    return std::numeric_limits<double>::quiet_NaN();
  }

  std::vector<double> rho(static_cast<size_t>(n), 0.0);
  double rho_even = 1.0;
  rho[0] = rho_even;
  double rho_odd = 1.0 - (mean_var - acov_mean[1]) / var_plus;
  rho[1] = rho_odd;
  // Track max_t explicitly so loops exiting via t < n - 3 (including n == 4)
  // do not drop the initial or last accepted Geyer IPS pair.
  int max_t = (rho_even + rho_odd > 0.0) ? 1 : -1;
  double rho_next_even = (max_t < 0) ? 1.0 : 0.0;
  int t = 1;
  while (t < n - 3 && rho_even + rho_odd > 0.0) {
    rho_even =
        1.0 - (mean_var - acov_mean[static_cast<size_t>(t + 1)]) / var_plus;
    rho_odd =
        1.0 - (mean_var - acov_mean[static_cast<size_t>(t + 2)]) / var_plus;
    if (rho_even + rho_odd >= 0.0) {
      rho[static_cast<size_t>(t + 1)] = rho_even;
      rho[static_cast<size_t>(t + 2)] = rho_odd;
      max_t = t + 2;
      t += 2;
    } else {
      rho_next_even = rho_even;
      break;
    }
  }
  if (rho_next_even > 0.0 && max_t + 1 < n) {
    rho[static_cast<size_t>(max_t + 1)] = rho_next_even;
  }
  t = 1;
  while (t <= max_t - 2) {
    if (rho[static_cast<size_t>(t + 1)] + rho[static_cast<size_t>(t + 2)] >
        rho[static_cast<size_t>(t - 1)] + rho[static_cast<size_t>(t)]) {
      const double avg =
          0.5 * (rho[static_cast<size_t>(t - 1)] + rho[static_cast<size_t>(t)]);
      rho[static_cast<size_t>(t + 1)] = avg;
      rho[static_cast<size_t>(t + 2)] = avg;
    }
    t += 2;
  }
  double tau = -1.0;
  for (int k = 0; k <= max_t; ++k) tau += 2.0 * rho[static_cast<size_t>(k)];
  if (max_t + 1 >= 0 && max_t + 1 < n) {
    tau += rho[static_cast<size_t>(max_t + 1)];
  }
  const double mn = static_cast<double>(m) * static_cast<double>(n);
  tau = std::max(tau, 1.0 / std::log10(mn));
  return mn / tau;
}

inline std::vector<double> extract_param_matrix(const double *chains,
                                                int64_t n_chains,
                                                int64_t n_draws, int dim,
                                                int k) {
  std::vector<double> mat(static_cast<size_t>(n_chains) * n_draws);
  for (int64_t c = 0; c < n_chains; ++c) {
    for (int64_t t = 0; t < n_draws; ++t) {
      mat[static_cast<size_t>(c) * n_draws + t] =
          chains[(static_cast<size_t>(c) * n_draws + t) * dim + k];
    }
  }
  return mat;
}

}  // namespace mcmc_detail

// chains shape: [n_chains, n_draws, dim] row-major -> returns [dim].

std::vector<double> rhat(const double *chains, int64_t n_chains,
                                int64_t n_draws, int dim) {
  if (n_chains < 1 || n_draws < 1 || dim <= 0 || chains == nullptr) {
    throw std::invalid_argument(
        "rhat: require n_chains >= 1, n_draws >= 1, dim > 0");
  }
  if (n_draws < 4) {
    return std::vector<double>(static_cast<size_t>(dim),
                               std::numeric_limits<double>::quiet_NaN());
  }
  const int m = static_cast<int>(n_chains);
  const int n = static_cast<int>(n_draws);
  std::vector<double> out(static_cast<size_t>(dim));
  for (int k = 0; k < dim; ++k) {
    auto mat = mcmc_detail::extract_param_matrix(chains, n_chains, n_draws, dim, k);
    int ms = 0, ns = 0;
    auto sp_bulk = mcmc_detail::split_chains(mat.data(), m, n, ms, ns);
    const auto z_bulk = mcmc_detail::z_scale(sp_bulk);
    const double bulk = mcmc_detail::rhat_basic(z_bulk, ms, ns);

    std::vector<double> sorted = mat;
    bool all_fin = true;
    for (double v : sorted) {
      if (!std::isfinite(v)) {
        all_fin = false;
        break;
      }
    }
    if (!all_fin) {
      out[static_cast<size_t>(k)] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    std::sort(sorted.begin(), sorted.end());
    const size_t sz = sorted.size();
    const double med =
        (sz % 2u == 1u) ? sorted[sz / 2u]
                        : 0.5 * (sorted[sz / 2u - 1u] + sorted[sz / 2u]);
    std::vector<double> folded(sz);
    for (size_t i = 0; i < sz; ++i) folded[i] = std::fabs(mat[i] - med);
    auto sp_tail = mcmc_detail::split_chains(folded.data(), m, n, ms, ns);
    const auto z_tail = mcmc_detail::z_scale(sp_tail);
    const double tail = mcmc_detail::rhat_basic(z_tail, ms, ns);
    out[static_cast<size_t>(k)] =
        std::isnan(bulk)
            ? std::numeric_limits<double>::quiet_NaN()
            : (std::isnan(tail) ? bulk : std::max(bulk, tail));
  }
  return out;
}

std::vector<double> ess_bulk(const double *chains, int64_t n_chains,
                                    int64_t n_draws, int dim) {
  if (n_chains < 1 || n_draws < 1 || dim <= 0 || chains == nullptr) {
    throw std::invalid_argument(
        "ess_bulk: require n_chains >= 1, n_draws >= 1, dim > 0");
  }
  if (n_draws < 4) {
    return std::vector<double>(static_cast<size_t>(dim),
                               std::numeric_limits<double>::quiet_NaN());
  }
  const int m = static_cast<int>(n_chains);
  const int n = static_cast<int>(n_draws);
  std::vector<double> out(static_cast<size_t>(dim));
  for (int k = 0; k < dim; ++k) {
    auto mat = mcmc_detail::extract_param_matrix(chains, n_chains, n_draws, dim, k);
    int ms = 0, ns = 0;
    auto sp = mcmc_detail::split_chains(mat.data(), m, n, ms, ns);
    const auto zp = mcmc_detail::z_scale(sp);
    out[static_cast<size_t>(k)] = mcmc_detail::ess_basic(zp, ms, ns);
  }
  return out;
}

std::vector<double> ess_tail(const double *chains, int64_t n_chains,
                                    int64_t n_draws, int dim) {
  if (n_chains < 1 || n_draws < 1 || dim <= 0 || chains == nullptr) {
    throw std::invalid_argument(
        "ess_tail: require n_chains >= 1, n_draws >= 1, dim > 0");
  }
  if (n_draws < 4) {
    return std::vector<double>(static_cast<size_t>(dim),
                               std::numeric_limits<double>::quiet_NaN());
  }
  const int m = static_cast<int>(n_chains);
  const int n = static_cast<int>(n_draws);
  std::vector<double> out(static_cast<size_t>(dim));
  for (int k = 0; k < dim; ++k) {
    auto mat = mcmc_detail::extract_param_matrix(chains, n_chains, n_draws, dim, k);
    bool all_fin = true;
    for (double v : mat) {
      if (!std::isfinite(v)) {
        all_fin = false;
        break;
      }
    }
    if (!all_fin) {
      out[static_cast<size_t>(k)] = std::numeric_limits<double>::quiet_NaN();
      continue;
    }
    std::vector<double> sorted = mat;
    std::sort(sorted.begin(), sorted.end());
    const size_t sz = sorted.size();

    auto quantile_val = [&](double q) {
      const double pos = q * static_cast<double>(sz - 1u);
      const size_t lo = static_cast<size_t>(std::floor(pos));
      const size_t hi = static_cast<size_t>(std::ceil(pos));
      const double frac = pos - static_cast<double>(lo);
      return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
    };

    const double q05 = quantile_val(0.05);
    const double q95 = quantile_val(0.95);
    std::vector<double> ind(sz);
    int ms = 0, ns = 0;

    for (size_t i = 0; i < sz; ++i) ind[i] = (mat[i] <= q05) ? 1.0 : 0.0;
    auto sp05 = mcmc_detail::split_chains(ind.data(), m, n, ms, ns);
    const double e05 = mcmc_detail::ess_basic(sp05, ms, ns);

    for (size_t i = 0; i < sz; ++i) ind[i] = (mat[i] <= q95) ? 1.0 : 0.0;
    auto sp95 = mcmc_detail::split_chains(ind.data(), m, n, ms, ns);
    const double e95 = mcmc_detail::ess_basic(sp95, ms, ns);

    out[static_cast<size_t>(k)] =
        std::isnan(e05) ? e95 : (std::isnan(e95) ? e05 : std::min(e05, e95));
  }
  return out;
}

}  // namespace tvb::infer

namespace tvb::fit::bayes {

namespace pf_detail {

inline double dot_vec(const double *a, const double *b, int D) {
  double s = 0.0;
  for (int i = 0; i < D; ++i) s += a[i] * b[i];
  return s;
}

inline double sq_norm_vec(const double *a, int D) {
  return dot_vec(a, a, D);
}

inline double norm_vec(const double *a, int D) {
  return std::sqrt(sq_norm_vec(a, D));
}

inline double cubic_interp(double df0, double x1, double f1, double df1,
                           double lo_x, double hi_x) {
  if (!(std::fabs(x1) > 0.0) || !std::isfinite(x1) || !std::isfinite(f1) ||
      !std::isfinite(df0) || !std::isfinite(df1)) {
    return 0.5 * (lo_x + hi_x);
  }
  const double c3 = (-12.0 * f1 + 6.0 * x1 * (df0 + df1)) / (x1 * x1 * x1);
  const double c2 = -(4.0 * df0 + 2.0 * df1) / x1 + 6.0 * f1 / (x1 * x1);
  const double c1 = df0;

  double min_f = lo_x * (lo_x * (lo_x * c3 / 3.0 + c2) / 2.0 + c1);
  double min_x = lo_x;

  const double hi_f = hi_x * (hi_x * (hi_x * c3 / 3.0 + c2) / 2.0 + c1);
  if (hi_f < min_f) {
    min_f = hi_f;
    min_x = hi_x;
  }

  const double disc = c2 * c2 - 2.0 * c1 * c3;
  if (std::fabs(c3) > 1e-30 && disc >= 0.0 && std::isfinite(disc)) {
    const double t_s = std::sqrt(disc);
    const double roots[2] = {-(c2 + t_s) / c3, -(c2 - t_s) / c3};
    for (double s : roots) {
      if (std::isfinite(s) && lo_x < s && s < hi_x) {
        const double tmp_f = s * (s * (s * c3 / 3.0 + c2) / 2.0 + c1);
        if (tmp_f < min_f) {
          min_f = tmp_f;
          min_x = s;
        }
      }
    }
  } else if (std::fabs(c2) > 1e-30) {
    const double s = -c1 / c2;
    if (std::isfinite(s) && lo_x < s && s < hi_x) {
      const double tmp_f = s * (s * (s * c3 / 3.0 + c2) / 2.0 + c1);
      if (tmp_f < min_f) {
        min_f = tmp_f;
        min_x = s;
      }
    }
  }
  return std::isfinite(min_x) ? min_x : 0.5 * (lo_x + hi_x);
}

template <typename NegLpGradFn>
inline int wolfe_ls_zoom(double &alpha, std::vector<double> &new_x,
                         double &new_f, std::vector<double> &new_df,
                         NegLpGradFn &func, const std::vector<double> &x,
                         double f, double dfp, double c1dfp, double c2dfp,
                         const std::vector<double> &p, double alo, double alo_f,
                         double alo_dfp, const std::vector<double> &alo_df_init,
                         double ahi, double ahi_f, double ahi_dfp,
                         double min_range, bool allow_f32_fallback = false) {
  const int D = static_cast<int>(x.size());
  std::vector<double> alo_df = alo_df_init;
  auto accept_alo = [&]() -> int {
    if (allow_f32_fallback && alo > 0.0 && alo_f < f &&
        alo_f <= f + alo * c1dfp) {
      alpha = alo;
      for (int d = 0; d < D; ++d) {
        new_x[static_cast<size_t>(d)] =
            x[static_cast<size_t>(d)] + alo * p[static_cast<size_t>(d)];
      }
      new_f = alo_f;
      new_df = alo_df;
      return 0;
    }
    return 1;
  };
  int it_num = 0;
  constexpr int kMaxZoomIts = 64;
  while (it_num < kMaxZoomIts) {
    ++it_num;
    if (std::fabs(alo - ahi) < min_range || std::nextafter(alo, ahi) == ahi) {
      return accept_alo();
    }
    if (it_num % 5 == 0) {
      alpha = 0.5 * (alo + ahi);
    } else {
      const double d1 =
          alo_dfp + ahi_dfp - 3.0 * (alo_f - ahi_f) / (alo - ahi);
      const double disc = d1 * d1 - alo_dfp * ahi_dfp;
      if (disc >= 0.0 && std::isfinite(disc)) {
        double d2 = std::sqrt(disc);
        if (ahi < alo) d2 = -d2;
        const double denom = ahi_dfp - alo_dfp + 2.0 * d2;
        alpha = (std::fabs(denom) > 1e-30)
                    ? (ahi - (ahi - alo) * (ahi_dfp + d2 - d1) / denom)
                    : (0.5 * (alo + ahi));
      } else {
        alpha = 0.5 * (alo + ahi);
      }
      const double lo_m = std::min(alo, ahi) + 0.01 * std::fabs(alo - ahi);
      const double hi_m = std::max(alo, ahi) - 0.01 * std::fabs(alo - ahi);
      if (!std::isfinite(alpha) || alpha < lo_m || alpha > hi_m) {
        alpha = 0.5 * (alo + ahi);
      }
    }

    for (int d = 0; d < D; ++d) {
      new_x[static_cast<size_t>(d)] =
          x[static_cast<size_t>(d)] + alpha * p[static_cast<size_t>(d)];
    }
    while (func(new_x, new_f, new_df) != 0) {
      const double alpha_prev = alpha;
      alpha = 0.5 * (alpha + std::min(alo, ahi));
      if (std::fabs(std::min(alo, ahi) - alpha) < min_range ||
          alpha == alpha_prev) {
        return 1;
      }
      for (int d = 0; d < D; ++d) {
        new_x[static_cast<size_t>(d)] =
            x[static_cast<size_t>(d)] + alpha * p[static_cast<size_t>(d)];
      }
    }
    const double new_dfp = dot_vec(new_df.data(), p.data(), D);
    if ((new_f > f + alpha * c1dfp) || (new_f >= alo_f)) {
      ahi = alpha;
      ahi_f = new_f;
      ahi_dfp = new_dfp;
    } else {
      if (std::fabs(new_dfp) <= -c2dfp) return 0;
      if (new_dfp * (ahi - alo) >= 0.0) {
        ahi = alo;
        ahi_f = alo_f;
        ahi_dfp = alo_dfp;
      }
      alo = alpha;
      alo_f = new_f;
      alo_dfp = new_dfp;
      alo_df = new_df;
    }
    (void)dfp;
  }
  return accept_alo();
}

template <typename NegLpGradFn>
inline int wolfe_line_search(NegLpGradFn &func, double &alpha,
                             std::vector<double> &x1, double &func_val,
                             std::vector<double> &grad_x1,
                             const std::vector<double> &p,
                             const std::vector<double> &x0, double f0,
                             const std::vector<double> &grad_x0, double c1,
                             double c2, double min_alpha, int max_ls_its,
                             int max_ls_restarts,
                             bool allow_f32_fallback = false) {
  const int D = static_cast<int>(x0.size());
  const double dfp = dot_vec(grad_x0.data(), p.data(), D);
  if (!(dfp < 0.0) || !std::isfinite(dfp)) return 1;
  const double c1dfp = c1 * dfp;
  const double c2dfp = c2 * dfp;

  double alpha0 = 0.0;
  double alpha1 = alpha;
  double prev_f = f0;
  std::vector<double> prev_df = grad_x0;
  double prev_dfp = dfp;

  int nits = 0;
  int ls_restarts = 0;
  for (;;) {
    if (nits >= max_ls_its) return 1;
    for (int d = 0; d < D; ++d) {
      x1[static_cast<size_t>(d)] =
          x0[static_cast<size_t>(d)] + alpha1 * p[static_cast<size_t>(d)];
    }
    const int ret = func(x1, func_val, grad_x1);
    if (ret != 0) {
      if (ls_restarts >= max_ls_restarts) return 1;
      alpha1 = 0.5 * (alpha0 + alpha1);
      ++ls_restarts;
      continue;
    }
    ls_restarts = 0;

    const double new_dfp = dot_vec(grad_x1.data(), p.data(), D);
    const double p_norm = norm_vec(p.data(), D);
    const double eff_min_range =
        allow_f32_fallback ? std::max(1e-16, min_alpha / std::max(1.0, p_norm))
                           : 1e-16;
    if ((func_val > f0 + alpha1 * c1dfp) || (func_val >= prev_f && nits > 0)) {
      return wolfe_ls_zoom(alpha, x1, func_val, grad_x1, func, x0, f0, dfp,
                           c1dfp, c2dfp, p, alpha0, prev_f, prev_dfp, prev_df,
                           alpha1, func_val, new_dfp, eff_min_range,
                           allow_f32_fallback);
    }
    if (std::fabs(new_dfp) <= -c2dfp) {
      alpha = alpha1;
      return 0;
    }
    if (new_dfp >= 0.0) {
      return wolfe_ls_zoom(alpha, x1, func_val, grad_x1, func, x0, f0, dfp,
                           c1dfp, c2dfp, p, alpha1, func_val, new_dfp, grad_x1,
                           alpha0, prev_f, prev_dfp, eff_min_range,
                           allow_f32_fallback);
    }

    alpha0 = alpha1;
    prev_f = func_val;
    std::swap(prev_df, grad_x1);
    prev_dfp = new_dfp;
    alpha1 *= 10.0;
    ++nits;
  }
}

class LbfgsHistory {
 public:
  explicit LbfgsHistory(size_t max_len = 5u)
      : cap_(std::max<size_t>(1u, max_len)) {}

  void clear() {
    entries_.clear();
    gammak_ = 1.0;
  }

  size_t size() const { return entries_.size(); }

  double update(const std::vector<double> &yk, const std::vector<double> &sk,
                bool reset = false) {
    const int D = static_cast<int>(yk.size());
    const double skyk = dot_vec(sk.data(), yk.data(), D);
    const double y_sq = sq_norm_vec(yk.data(), D);
    if (reset) {
      clear();
    }
    if (!(skyk > 1e-30 && std::isfinite(skyk)) ||
        !(y_sq > 1e-30 && std::isfinite(y_sq))) {
      gammak_ = 1.0;
      return 1.0;
    }
    const double b0_fact = reset ? (y_sq / skyk) : 1.0;
    gammak_ = skyk / y_sq;
    if (entries_.size() == cap_) {
      entries_.erase(entries_.begin());
    }
    Entry e;
    e.rho = 1.0 / skyk;
    e.y = yk;
    e.s = sk;
    entries_.push_back(std::move(e));
    return b0_fact;
  }

  void search_direction(std::vector<double> &pk,
                        const std::vector<double> &gk) const {
    const int D = static_cast<int>(gk.size());
    pk.resize(static_cast<size_t>(D));
    for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
    const size_t n = entries_.size();
    if (n == 0u) return;

    std::vector<double> alphas(n, 0.0);
    for (size_t i = n; i-- > 0u;) {
      const Entry &e = entries_[i];
      const double a = e.rho * dot_vec(e.s.data(), pk.data(), D);
      alphas[i] = a;
      for (int d = 0; d < D; ++d) {
        pk[static_cast<size_t>(d)] -= a * e.y[static_cast<size_t>(d)];
      }
    }
    for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] *= gammak_;
    for (size_t i = 0u; i < n; ++i) {
      const Entry &e = entries_[i];
      const double b = e.rho * dot_vec(e.y.data(), pk.data(), D);
      const double diff = alphas[i] - b;
      for (int d = 0; d < D; ++d) {
        pk[static_cast<size_t>(d)] += diff * e.s[static_cast<size_t>(d)];
      }
    }
  }

 private:
  struct Entry {
    double rho = 1.0;
    std::vector<double> y;
    std::vector<double> s;
  };
  size_t cap_;
  double gammak_ = 1.0;
  std::vector<Entry> entries_;
};

// Curvature ring buffer for Pathfinder's factored inverse Hessian approximation.
struct CurvePair {
  std::vector<double> s;
  std::vector<double> y;
};

inline bool check_curve(const std::vector<double> &yk,
                        const std::vector<double> &sk) {
  const int D = static_cast<int>(yk.size());
  const double dk = dot_vec(yk.data(), sk.data(), D);
  if (!(dk > 1e-30) || !std::isfinite(dk)) return false;
  const double y_sq = sq_norm_vec(yk.data(), D);
  const double theta_k = std::fabs(y_sq / dk);
  return std::isfinite(theta_k) && (theta_k <= 1e12);
}

inline void form_diag(std::vector<double> &alpha, const std::vector<double> &yk,
                      const std::vector<double> &sk) {
  const int D = static_cast<int>(alpha.size());
  double y_alpha_y = 0.0;
  double y_s = 0.0;
  double s_inv_alpha_s = 0.0;
  for (int d = 0; d < D; ++d) {
    const double ad = alpha[static_cast<size_t>(d)];
    const double yd = yk[static_cast<size_t>(d)];
    const double sd = sk[static_cast<size_t>(d)];
    y_alpha_y += ad * yd * yd;
    y_s += yd * sd;
    s_inv_alpha_s += (sd * sd) / ad;
  }
  if (!(y_alpha_y > 1e-30) || !(y_s > 1e-30) || !(s_inv_alpha_s > 1e-30) ||
      !std::isfinite(y_alpha_y) || !std::isfinite(y_s) ||
      !std::isfinite(s_inv_alpha_s)) {
    return;
  }
  const double ratio = y_alpha_y / s_inv_alpha_s;
  std::vector<double> next_alpha(static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) {
    const double ad = alpha[static_cast<size_t>(d)];
    const double yd = yk[static_cast<size_t>(d)];
    const double sd = sk[static_cast<size_t>(d)];
    const double s_over_a = sd / ad;
    const double denom = y_alpha_y / ad + yd * yd - ratio * s_over_a * s_over_a;
    if (!(denom > 1e-30) || !std::isfinite(denom)) {
      return;
    }
    const double val = y_s / denom;
    if (!(val > 1e-16 && val < 1e16) || !std::isfinite(val)) {
      return;
    }
    next_alpha[static_cast<size_t>(d)] = val;
  }
  alpha.swap(next_alpha);
}

struct TaylorApprox {
  int dim = 0;
  int rank = 0;                  // 2 * J for sparse
  bool use_full = true;          // dense (2J >= D) vs sparse (2J < D)
  double log_det_chol = 0.0;     // log |det H_k^{1/2}|
  std::vector<double> x_center;  // [D]
  std::vector<double> L_lower;   // [D*D] if use_full, [rank*rank] if sparse
  std::vector<double> Qk;        // [D*rank] row-major if !use_full
  std::vector<double> alpha;     // [D]
  std::vector<double> sqrt_alpha;// [D] precomputed sqrt(alpha)
};

inline bool build_taylor_approx(
    const std::vector<CurvePair> &history, const std::vector<double> &alpha,
    const std::vector<double> &point_est, const std::vector<double> &grad_est,
    TaylorApprox &out) {
  const int D = static_cast<int>(point_est.size());
  const int J = static_cast<int>(history.size());
  out.dim = D;
  out.alpha = alpha;
  out.sqrt_alpha.resize(static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) {
    out.sqrt_alpha[static_cast<size_t>(d)] =
        std::sqrt(std::max(0.0, alpha[static_cast<size_t>(d)]));
  }

  if (J <= 0) {
    // Isotropic fallback when L-BFGS terminates before recording a curvature pair.
    out.use_full = true;
    out.rank = D;
    out.L_lower.assign(static_cast<size_t>(D) * static_cast<size_t>(D), 0.0);
    out.x_center.resize(static_cast<size_t>(D));
    double ld = 0.0;
    for (int d = 0; d < D; ++d) {
      const double ad = std::max(1e-12, alpha[static_cast<size_t>(d)]);
      const double sd = std::sqrt(ad);
      out.L_lower[static_cast<size_t>(d) * D + d] = sd;
      ld += std::log(sd);
      out.x_center[static_cast<size_t>(d)] =
          point_est[static_cast<size_t>(d)] - ad * grad_est[static_cast<size_t>(d)];
    }
    out.log_det_chol = ld;
    out.Qk.clear();
    return true;
  }

  // Build R_k [J, J] upper triangular: R_k[i, j] = S_i^T Y_j for i <= j.
  std::vector<double> Rk(static_cast<size_t>(J) * static_cast<size_t>(J), 0.0);
  std::vector<double> Dk(static_cast<size_t>(J), 0.0);
  for (int i = 0; i < J; ++i) {
    for (int j = i; j < J; ++j) {
      const double val = dot_vec(history[static_cast<size_t>(i)].s.data(),
                                 history[static_cast<size_t>(j)].y.data(), D);
      Rk[static_cast<size_t>(i) * J + j] = val;
    }
    const double di = Rk[static_cast<size_t>(i) * J + i];
    if (!(di > 1e-30) || !std::isfinite(di)) return false;
    Dk[static_cast<size_t>(i)] = di;
  }

  // Solve R_k * X = S^T -> Z = -R_k^{-1} S^T [J, D] row-major.
  std::vector<double> Z(static_cast<size_t>(J) * static_cast<size_t>(D), 0.0);
  std::vector<double> col_rhs(static_cast<size_t>(J));
  std::vector<double> col_sol(static_cast<size_t>(J));
  for (int d = 0; d < D; ++d) {
    for (int i = 0; i < J; ++i) {
      col_rhs[static_cast<size_t>(i)] = -history[static_cast<size_t>(i)].s[static_cast<size_t>(d)];
    }
    tvb::cde::linalg::trsv_upper(J, Rk.data(), col_rhs.data(), col_sol.data());
    for (int i = 0; i < J; ++i) {
      if (!std::isfinite(col_sol[static_cast<size_t>(i)])) return false;
      Z[static_cast<size_t>(i) * D + d] = col_sol[static_cast<size_t>(i)];
    }
  }

  // C = Y^T * diag(alpha) * Y + diag(D_k) [J, J] symmetric.
  std::vector<double> C(static_cast<size_t>(J) * static_cast<size_t>(J), 0.0);
  for (int i = 0; i < J; ++i) {
    for (int j = i; j < J; ++j) {
      double acc = 0.0;
      for (int d = 0; d < D; ++d) {
        acc += alpha[static_cast<size_t>(d)] *
               history[static_cast<size_t>(i)].y[static_cast<size_t>(d)] *
               history[static_cast<size_t>(j)].y[static_cast<size_t>(d)];
      }
      if (i == j) acc += Dk[static_cast<size_t>(i)];
      C[static_cast<size_t>(i) * J + j] = acc;
      C[static_cast<size_t>(j) * J + i] = acc;
    }
  }

  if (2 * J >= D) {
    // Dense Taylor approximation (Stan single.hpp:taylor_approximation_dense)
    // H_k = diag(alpha) + diag(alpha) * Y * Z + Z^T * Y^T * diag(alpha) + Z^T * C * Z
    // Note (Y^T * diag(alpha)) is [J, D]: AY[i, d] = alpha[d] * Y_{d, i}.
    std::vector<double> AY(static_cast<size_t>(J) * static_cast<size_t>(D), 0.0);
    for (int i = 0; i < J; ++i) {
      for (int d = 0; d < D; ++d) {
        AY[static_cast<size_t>(i) * D + d] =
            alpha[static_cast<size_t>(d)] *
            history[static_cast<size_t>(i)].y[static_cast<size_t>(d)];
      }
    }
    // CZ = C * Z [J, D], plus AY -> Tmat = AY + C * Z [J, D]
    std::vector<double> Tmat(static_cast<size_t>(J) * static_cast<size_t>(D), 0.0);
    tvb::cde::linalg::gemm_nn<double>(J, D, J, C.data(), Z.data(), Tmat.data());
    for (size_t k = 0u; k < Tmat.size(); ++k) Tmat[k] += AY[k];

    // Hk = AY^T * Z + Z^T * Tmat + diag(alpha) [D, D]
    std::vector<double> Hk(static_cast<size_t>(D) * static_cast<size_t>(D), 0.0);
    tvb::cde::linalg::gemm_tn<double>(D, D, J, AY.data(), Z.data(), Hk.data());
    tvb::cde::linalg::gemm_tn<double>(D, D, J, Z.data(), Tmat.data(), Hk.data(),
                                      nullptr, 1.0, 1.0);
    for (int d = 0; d < D; ++d) {
      Hk[static_cast<size_t>(d) * D + d] += alpha[static_cast<size_t>(d)];
    }
    for (int i = 0; i < D; ++i) {
      for (int j = i + 1; j < D; ++j) {
        const double avg = 0.5 * (Hk[static_cast<size_t>(i) * D + j] +
                                  Hk[static_cast<size_t>(j) * D + i]);
        Hk[static_cast<size_t>(i) * D + j] = avg;
        Hk[static_cast<size_t>(j) * D + i] = avg;
      }
    }

    out.use_full = true;
    out.rank = D;
    out.L_lower.assign(static_cast<size_t>(D) * static_cast<size_t>(D), 0.0);
    if (!tvb::cde::linalg::llt_cholesky_regularized(D, Hk.data(),
                                                    out.L_lower.data())) {
      return false;
    }
    double ld = 0.0;
    for (int d = 0; d < D; ++d) {
      const double ldd = out.L_lower[static_cast<size_t>(d) * D + d];
      if (!(ldd > 0.0) || !std::isfinite(ldd)) return false;
      ld += std::log(ldd);
    }
    out.log_det_chol = ld;
    out.Qk.clear();

    // x_center = point_est - H_k * grad_est
    out.x_center.resize(static_cast<size_t>(D));
    for (int i = 0; i < D; ++i) {
      const double hg =
          dot_vec(Hk.data() + static_cast<size_t>(i) * D, grad_est.data(), D);
      out.x_center[static_cast<size_t>(i)] =
          point_est[static_cast<size_t>(i)] - hg;
      if (!std::isfinite(out.x_center[static_cast<size_t>(i)])) return false;
    }
    return true;
  }

  // Sparse low-rank Taylor approximation (2*J < D)
  const int rank = 2 * J;
  std::vector<double> sqrt_alpha(static_cast<size_t>(D));
  std::vector<double> inv_sqrt_alpha(static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) {
    if (!(alpha[static_cast<size_t>(d)] > 0.0) ||
        !std::isfinite(alpha[static_cast<size_t>(d)])) {
      return false;
    }
    sqrt_alpha[static_cast<size_t>(d)] = std::sqrt(alpha[static_cast<size_t>(d)]);
    inv_sqrt_alpha[static_cast<size_t>(d)] = 1.0 / sqrt_alpha[static_cast<size_t>(d)];
  }

  // Wk [D, 2J] row-major: cols 0..J-1 are sqrt(alpha) * Y, cols J..2J-1 are Z^T / sqrt(alpha)
  std::vector<double> Wk(static_cast<size_t>(D) * static_cast<size_t>(rank), 0.0);
  for (int d = 0; d < D; ++d) {
    const double sa = sqrt_alpha[static_cast<size_t>(d)];
    const double isa = inv_sqrt_alpha[static_cast<size_t>(d)];
    double *row = Wk.data() + static_cast<size_t>(d) * static_cast<size_t>(rank);
    for (int j = 0; j < J; ++j) {
      row[j] = sa * history[static_cast<size_t>(j)].y[static_cast<size_t>(d)];
      row[J + j] = isa * Z[static_cast<size_t>(j) * D + d];
    }
  }

  std::vector<double> Qk(static_cast<size_t>(D) * static_cast<size_t>(rank), 0.0);
  std::vector<double> Rbar(static_cast<size_t>(rank) * static_cast<size_t>(rank), 0.0);
  tvb::cde::linalg::householder_qr_thin(D, rank, Wk.data(), Qk.data(), Rbar.data());

  // Mkbar [2J, 2J] = [[0, I], [I, C]]
  std::vector<double> Mkbar(static_cast<size_t>(rank) * static_cast<size_t>(rank), 0.0);
  for (int i = 0; i < J; ++i) {
    Mkbar[static_cast<size_t>(i) * rank + (J + i)] = 1.0;
    Mkbar[static_cast<size_t>(J + i) * rank + i] = 1.0;
    for (int j = 0; j < J; ++j) {
      Mkbar[static_cast<size_t>(J + i) * rank + (J + j)] =
          C[static_cast<size_t>(i) * J + j];
    }
  }

  // P = Rbar * Mkbar * Rbar^T + I_rank
  std::vector<double> RM(static_cast<size_t>(rank) * static_cast<size_t>(rank), 0.0);
  tvb::cde::linalg::gemm_nn<double>(rank, rank, rank, Rbar.data(), Mkbar.data(),
                                    RM.data());
  std::vector<double> P(static_cast<size_t>(rank) * static_cast<size_t>(rank), 0.0);
  tvb::cde::linalg::gemm_nt<double>(rank, rank, rank, RM.data(), Rbar.data(),
                                    P.data());
  for (int i = 0; i < rank; ++i) {
    P[static_cast<size_t>(i) * rank + i] += 1.0;
  }
  for (int i = 0; i < rank; ++i) {
    for (int j = i + 1; j < rank; ++j) {
      const double avg = 0.5 * (P[static_cast<size_t>(i) * rank + j] +
                                P[static_cast<size_t>(j) * rank + i]);
      P[static_cast<size_t>(i) * rank + j] = avg;
      P[static_cast<size_t>(j) * rank + i] = avg;
    }
  }

  out.use_full = false;
  out.rank = rank;
  out.L_lower.assign(static_cast<size_t>(rank) * static_cast<size_t>(rank), 0.0);
  if (!tvb::cde::linalg::llt_cholesky_regularized(rank, P.data(),
                                                  out.L_lower.data())) {
    return false;
  }
  double ld = 0.0;
  for (int i = 0; i < rank; ++i) {
    const double lii = out.L_lower[static_cast<size_t>(i) * rank + i];
    if (!(lii > 0.0) || !std::isfinite(lii)) return false;
    ld += std::log(lii);
  }
  for (int d = 0; d < D; ++d) {
    ld += 0.5 * std::log(alpha[static_cast<size_t>(d)]);
  }
  out.log_det_chol = ld;
  out.Qk = std::move(Qk);

  // x_center = x_k - (alpha*g + alpha*(Y * (Z*g)) + Z^T*(Y^T*(alpha*g) + C*(Z*g)))
  std::vector<double> zg(static_cast<size_t>(J), 0.0);
  for (int j = 0; j < J; ++j) {
    zg[static_cast<size_t>(j)] =
        dot_vec(Z.data() + static_cast<size_t>(j) * D, grad_est.data(), D);
  }
  std::vector<double> ag(static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) {
    ag[static_cast<size_t>(d)] =
        alpha[static_cast<size_t>(d)] * grad_est[static_cast<size_t>(d)];
  }
  std::vector<double> inner_j(static_cast<size_t>(J), 0.0);
  for (int j = 0; j < J; ++j) {
    double acc = dot_vec(history[static_cast<size_t>(j)].y.data(), ag.data(), D);
    for (int k = 0; k < J; ++k) {
      acc += C[static_cast<size_t>(j) * J + k] * zg[static_cast<size_t>(k)];
    }
    inner_j[static_cast<size_t>(j)] = acc;
  }

  out.x_center.resize(static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) {
    double y_zg_d = 0.0;
    double zt_in_d = 0.0;
    for (int j = 0; j < J; ++j) {
      y_zg_d += history[static_cast<size_t>(j)].y[static_cast<size_t>(d)] *
                zg[static_cast<size_t>(j)];
      zt_in_d += Z[static_cast<size_t>(j) * D + d] * inner_j[static_cast<size_t>(j)];
    }
    const double step_d = ag[static_cast<size_t>(d)] +
                          alpha[static_cast<size_t>(d)] * y_zg_d + zt_in_d;
    out.x_center[static_cast<size_t>(d)] = point_est[static_cast<size_t>(d)] - step_d;
    if (!std::isfinite(out.x_center[static_cast<size_t>(d)])) return false;
  }
  return true;
}

inline void sample_taylor_draw(const TaylorApprox &ta, const double *u_std,
                               double *x_out, double &lp_approx_out) {
  constexpr double kLogTwoPi = 1.837877066409345483560659472811;
  const int D = ta.dim;
  const double sq_u = sq_norm_vec(u_std, D);
  lp_approx_out =
      -ta.log_det_chol - 0.5 * (sq_u + static_cast<double>(D) * kLogTwoPi);

  if (ta.use_full) {
    for (int i = 0; i < D; ++i) {
      double acc = ta.x_center[static_cast<size_t>(i)];
      const double *l_row = ta.L_lower.data() + static_cast<size_t>(i) * D;
      for (int j = 0; j <= i; ++j) acc += l_row[j] * u_std[j];
      x_out[i] = acc;
    }
    return;
  }

  const int r = ta.rank;
  constexpr int kStackRankMax = 64;
  std::array<double, kStackRankMax> qtu_stack{};
  std::array<double, kStackRankMax> lmq_stack{};
  std::vector<double> qtu_heap;
  std::vector<double> lmq_heap;
  double *qtu = nullptr;
  double *lmq = nullptr;
  if (r <= kStackRankMax) {
    qtu = qtu_stack.data();
    lmq = lmq_stack.data();
  } else {
    qtu_heap.assign(static_cast<size_t>(r), 0.0);
    lmq_heap.assign(static_cast<size_t>(r), 0.0);
    qtu = qtu_heap.data();
    lmq = lmq_heap.data();
  }
  for (int d = 0; d < D; ++d) {
    const double ud = u_std[d];
    const double *q_row = ta.Qk.data() + static_cast<size_t>(d) * r;
    for (int j = 0; j < r; ++j) qtu[j] += q_row[j] * ud;
  }
  for (int i = 0; i < r; ++i) {
    const double *l_row = ta.L_lower.data() + static_cast<size_t>(i) * r;
    double acc = 0.0;
    for (int j = 0; j <= i; ++j) {
      const double lij = (i == j) ? (l_row[j] - 1.0) : l_row[j];
      acc += lij * qtu[j];
    }
    lmq[i] = acc;
  }
  for (int d = 0; d < D; ++d) {
    const double *q_row = ta.Qk.data() + static_cast<size_t>(d) * r;
    const double q_lmq = dot_vec(q_row, lmq, r);
    x_out[d] = ta.x_center[static_cast<size_t>(d)] +
               ta.sqrt_alpha[static_cast<size_t>(d)] * (q_lmq + u_std[d]);
  }
}

// Compute diagonal (and optional D x D dense) covariance implied by TaylorApprox.
inline void taylor_covariance(const TaylorApprox &ta,
                              std::vector<double> &diag_out,
                              std::vector<double> *dense_out = nullptr) {
  const int D = ta.dim;
  diag_out.assign(static_cast<size_t>(D), 0.0);
  if (dense_out != nullptr) {
    dense_out->assign(static_cast<size_t>(D) * static_cast<size_t>(D), 0.0);
  }
  if (ta.use_full) {
    for (int i = 0; i < D; ++i) {
      const double *li = ta.L_lower.data() + static_cast<size_t>(i) * D;
      double dval = 0.0;
      for (int k = 0; k <= i; ++k) dval += li[k] * li[k];
      diag_out[static_cast<size_t>(i)] = std::max(1e-12, dval);
      if (dense_out != nullptr) {
        (*dense_out)[static_cast<size_t>(i) * D + i] = diag_out[static_cast<size_t>(i)];
        for (int j = 0; j < i; ++j) {
          const double *lj = ta.L_lower.data() + static_cast<size_t>(j) * D;
          double cov_ij = 0.0;
          for (int k = 0; k <= j; ++k) cov_ij += li[k] * lj[k];
          (*dense_out)[static_cast<size_t>(i) * D + j] = cov_ij;
          (*dense_out)[static_cast<size_t>(j) * D + i] = cov_ij;
        }
      }
    }
    return;
  }

  // Sparse covariance: diag(alpha)^{1/2} * (I + Qk * (L_P * L_P^T - I) * Qk^T) * diag(alpha)^{1/2}
  const int r = ta.rank;
  std::vector<double> P_m_I(static_cast<size_t>(r) * static_cast<size_t>(r), 0.0);
  for (int i = 0; i < r; ++i) {
    const double *li = ta.L_lower.data() + static_cast<size_t>(i) * r;
    for (int j = 0; j <= i; ++j) {
      const double *lj = ta.L_lower.data() + static_cast<size_t>(j) * r;
      double acc = 0.0;
      for (int k = 0; k <= j; ++k) acc += li[k] * lj[k];
      if (i == j) acc -= 1.0;
      P_m_I[static_cast<size_t>(i) * r + j] = acc;
      P_m_I[static_cast<size_t>(j) * r + i] = acc;
    }
  }
  std::vector<double> QP(static_cast<size_t>(D) * static_cast<size_t>(r), 0.0);
  tvb::cde::linalg::gemm_nn<double>(D, r, r, ta.Qk.data(), P_m_I.data(), QP.data());
  for (int i = 0; i < D; ++i) {
    const double ai = ta.alpha[static_cast<size_t>(i)];
    const double qpq = dot_vec(QP.data() + static_cast<size_t>(i) * r,
                               ta.Qk.data() + static_cast<size_t>(i) * r, r);
    diag_out[static_cast<size_t>(i)] = std::max(1e-12, ai * (1.0 + qpq));
  }
  if (dense_out != nullptr) {
    tvb::cde::linalg::gemm_nt<double>(D, D, r, QP.data(), ta.Qk.data(),
                                      dense_out->data());
    for (int i = 0; i < D; ++i) {
      const double sai = std::sqrt(ta.alpha[static_cast<size_t>(i)]);
      for (int j = 0; j < D; ++j) {
        const double saj = std::sqrt(ta.alpha[static_cast<size_t>(j)]);
        const double base = (*dense_out)[static_cast<size_t>(i) * D + j] +
                            (i == j ? 1.0 : 0.0);
        (*dense_out)[static_cast<size_t>(i) * D + j] = sai * base * saj;
      }
    }
  }
}

inline std::pair<double, double> gpd_fit_eb(const double *x_asc, size_t N,
                                            size_t min_grid_pts = 30u) {
  constexpr double kPrior = 3.0;
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  if (N < 5u || x_asc == nullptr) return {kNan, kNan};
  size_t q_idx = static_cast<size_t>(
      std::floor(static_cast<double>(N) / 4.0 + 0.5));
  if (q_idx > 0u) --q_idx;
  if (q_idx >= N) q_idx = N - 1u;
  const double x0 = x_asc[0];
  const double x_qt = x_asc[q_idx];
  const double x_max = x_asc[N - 1u];
  if (!(x_qt > x0) || !(x_max > 0.0) || !std::isfinite(x0) ||
      !std::isfinite(x_qt) || !std::isfinite(x_max)) {
    return {kNan, kNan};
  }
  double mean_x = 0.0;
  for (size_t i = 0u; i < N; ++i) mean_x += x_asc[i];
  mean_x /= static_cast<double>(N);
  if (!(mean_x > 0.0) || !std::isfinite(mean_x)) return {kNan, kNan};

  const size_t M = min_grid_pts +
                   static_cast<size_t>(std::floor(std::sqrt(static_cast<double>(N))));
  std::vector<double> theta(M);
  std::vector<double> l_theta(M);
  const double inv_x_max = 1.0 / x_max;
  const double denom_qt = kPrior * x_qt;
  for (size_t m = 0u; m < M; ++m) {
    const double th =
        inv_x_max +
        (1.0 - std::sqrt(static_cast<double>(M) / (static_cast<double>(m) + 0.5))) /
            denom_qt;
    theta[m] = th;
    if (std::fabs(th) < 1e-12) {
      l_theta[m] = -static_cast<double>(N) * (std::log(mean_x) + 1.0);
      continue;
    }
    double k_sum = 0.0;
    for (size_t i = 0u; i < N; ++i) {
      const double u = -th * x_asc[i];
      if (!(u > -1.0)) return {kNan, kNan};
      k_sum += std::log1p(u);
    }
    const double km = k_sum / static_cast<double>(N);
    if (std::fabs(km) < 1e-15 || !std::isfinite(km)) {
      l_theta[m] = -static_cast<double>(N) * (std::log(mean_x) + 1.0);
    } else {
      const double ratio = -th / km;
      if (!(ratio > 0.0) || !std::isfinite(ratio)) return {kNan, kNan};
      l_theta[m] = static_cast<double>(N) * (std::log(ratio) - km - 1.0);
    }
  }
  const double lse = tvb::cde::linalg::logsumexp(l_theta.data(), static_cast<int>(M));
  if (!std::isfinite(lse)) return {kNan, kNan};

  double theta_hat = 0.0;
  for (size_t m = 0u; m < M; ++m) {
    theta_hat += theta[m] * std::exp(l_theta[m] - lse);
  }
  if (!std::isfinite(theta_hat)) return {kNan, kNan};

  double k = 0.0;
  double sigma = mean_x;
  if (std::fabs(theta_hat) >= 1e-15) {
    double k_sum = 0.0;
    for (size_t i = 0u; i < N; ++i) {
      const double u = -theta_hat * x_asc[i];
      if (!(u > -1.0)) return {kNan, kNan};
      k_sum += std::log1p(u);
    }
    k = k_sum / static_cast<double>(N);
    sigma = -k / theta_hat;
  }
  constexpr double kShrinkN = 10.0;
  const double n_d = static_cast<double>(N);
  const double k_weighted = (k * n_d + kShrinkN * 0.5) / (n_d + kShrinkN);
  if (!std::isfinite(sigma) || !(sigma > 0.0) || !std::isfinite(k_weighted)) {
    return {kNan, kNan};
  }
  return {sigma, k_weighted};
}

}  // namespace pf_detail

// ---------------------------------------------------------------------------
// Public PSIS Types & Function
// ---------------------------------------------------------------------------

namespace pf_detail {

struct SinglePathOutput {
  bool ok = false;
  bool full_elbo = false;
  double elbo = -std::numeric_limits<double>::infinity();
  std::vector<double> draws;      // [num_draws, D]
  std::vector<double> lp;         // [num_draws]
  std::vector<double> lp_approx;  // [num_draws]
  std::vector<double> lp_ratios;  // [num_draws]
  TaylorApprox taylor;
  uint64_t n_grad_evals = 0u;
  uint64_t n_lp_evals = 0u;
};

struct SiblingAbort {};

inline SinglePathOutput run_single_pathfinder(
    const PosteriorModel &model, const PathfinderConfig &cfg, int path_idx,
    const double *u_init_opt, const std::atomic<bool> *cancel_flag,
    const std::atomic<bool> *stop_flag = nullptr) {
  const int D = model.dim();
  SinglePathOutput out;
  auto check_cancel = [cancel_flag, stop_flag]() {
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_relaxed)) {
      throw CancelledError("run_pathfinder: cancelled");
    }
    if (stop_flag != nullptr &&
        stop_flag->load(std::memory_order_relaxed)) {
      throw SiblingAbort{};
    }
  };

  PhiloxStream rng(
      cfg.seed, 0x5041544800000000ull | static_cast<uint64_t>(path_idx + 1));
  std::vector<double> xk(static_cast<size_t>(D));
  std::vector<double> gk(static_cast<size_t>(D));
  double lp0 = 0.0;
  uint64_t n_gevals = 0u;
  uint64_t n_lpevals = 0u;
  try {
    initialize_unconstrained(model, u_init_opt, cfg.init_radius, 100, rng,
                             xk.data(), &lp0, gk.data(), &n_gevals);
  } catch (const InitializationError &) {
    return out;
  } catch (const std::domain_error &) {
    return out;
  }
  double fk = -lp0;
  for (int d = 0; d < D; ++d) gk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
  auto func = [&](const std::vector<double> &u, double &f_out,
                  std::vector<double> &g_out) -> int {
    check_cancel();
    ++n_gevals;
    double lp_val = 0.0;
    if (!model.eval_log_prob_and_grad(u.data(), lp_val, g_out.data())) {
      return 1;
    }
    f_out = -lp_val;
    if (!std::isfinite(f_out)) return 2;
    for (int d = 0; d < D; ++d) {
      const double gi = -g_out[static_cast<size_t>(d)];
      if (!std::isfinite(gi)) return 3;
      g_out[static_cast<size_t>(d)] = gi;
    }
    return 0;
  };

  std::vector<double> pk(static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
  std::vector<double> xk_1(static_cast<size_t>(D));
  std::vector<double> gk_1(static_cast<size_t>(D));
  std::vector<double> pk_1(static_cast<size_t>(D));
  std::vector<double> sk(static_cast<size_t>(D));
  std::vector<double> yk(static_cast<size_t>(D));
  double fk_1 = fk;
  double alpha_ls = cfg.init_alpha;
  double alphak_1 = cfg.init_alpha;

  pf_detail::LbfgsHistory qn(static_cast<size_t>(cfg.history_size));
  std::vector<CurvePair> pf_hist;
  pf_hist.reserve(static_cast<size_t>(cfg.history_size));
  std::vector<double> alpha_diag(static_cast<size_t>(D), 1.0);

  TaylorApprox best_taylor;
  double best_elbo = -std::numeric_limits<double>::infinity();
  bool have_best = false;
  TaylorApprox fallback_taylor;
  double fallback_elbo = -std::numeric_limits<double>::infinity();
  bool have_fallback = false;

  std::vector<double> elbo_u_std(static_cast<size_t>(D));
  std::vector<double> elbo_x_draw(static_cast<size_t>(D));
  auto eval_elbo = [&](const TaylorApprox &ta, double &elbo_full_out,
                       double &elbo_partial_out) -> bool {
    const int K = cfg.num_elbo_draws;
    double sum_ratio = 0.0;
    int n_fin = 0;
    for (int m = 0; m < K; ++m) {
      check_cancel();
      for (int d = 0; d < D; ++d) {
        elbo_u_std[static_cast<size_t>(d)] = rng.standard_normal();
      }
      double lq = 0.0;
      sample_taylor_draw(ta, elbo_u_std.data(), elbo_x_draw.data(), lq);
      double lp_val = 0.0;
      ++n_lpevals;
      if (model.eval_log_prob(elbo_x_draw.data(), lp_val) &&
          std::isfinite(lp_val) && std::isfinite(lq)) {
        sum_ratio += (lp_val - lq);
        ++n_fin;
      }
    }
    if (n_fin == 0) {
      elbo_full_out = -std::numeric_limits<double>::infinity();
      elbo_partial_out = -std::numeric_limits<double>::infinity();
      return false;
    }
    elbo_partial_out = sum_ratio / static_cast<double>(n_fin);
    elbo_full_out = (n_fin == K)
                        ? elbo_partial_out
                        : -std::numeric_limits<double>::infinity();
    return n_fin == K;
  };

  int ret = 0;
  int it_num = 0;
  const double eps_m = std::numeric_limits<double>::epsilon();

  // If already at mode before taking an L-BFGS step, seed an initial Taylor approx.
  if (norm_vec(gk.data(), D) < cfg.tol_grad) {
    TaylorApprox ta;
    if (build_taylor_approx(pf_hist, alpha_diag, xk, gk, ta)) {
      double e_full = 0.0, e_part = 0.0;
      if (eval_elbo(ta, e_full, e_part)) {
        best_elbo = e_full;
        best_taylor = std::move(ta);
        have_best = true;
      } else if (std::isfinite(e_part)) {
        fallback_elbo = e_part;
        fallback_taylor = std::move(ta);
        have_fallback = true;
      }
    }
    ret = 30;
  }

  while (ret == 0) {
    check_cancel();
    ++it_num;
    int reset_b = (it_num == 1) ? 1 : 0;

    for (;;) {
      if (reset_b != 0) {
        for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
      } else if (dot_vec(pk.data(), gk.data(), D) >= 0.0) {
        reset_b = 2;
        for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
      }
      if (it_num > 1 && reset_b != 2) {
        const double df0_prev = dot_vec(gk_1.data(), pk_1.data(), D);
        const double df1_cur = dot_vec(gk.data(), pk_1.data(), D);
        const double ls_min_step = model.has_f32_primal() ? 1e-7 : 1e-12;
        const double ci = cubic_interp(df0_prev, alphak_1, fk - fk_1, df1_cur,
                                       ls_min_step, 1.0);
        alpha_ls = std::min(1.0, 1.01 * ci);
        if (!(alpha_ls > 0.0) || !std::isfinite(alpha_ls)) {
          alpha_ls = cfg.init_alpha;
        }
      } else {
        alpha_ls = cfg.init_alpha;
      }

      const double ls_min_step = model.has_f32_primal() ? 1e-7 : 1e-12;
      const int ls_ret = wolfe_line_search(
          func, alpha_ls, xk_1, fk_1, gk_1, pk, xk, fk, gk, 1e-4, 0.9,
          ls_min_step, 20, 10, model.has_f32_primal());
      if (ls_ret != 0) {
        if (reset_b != 0) {
          ret = -1;
          break;
        }
        reset_b = 2;
        continue;
      }
      break;
    }

    if (ret == -1) break;

    std::swap(fk, fk_1);
    xk.swap(xk_1);
    gk.swap(gk_1);
    pk.swap(pk_1);

    for (int d = 0; d < D; ++d) {
      sk[static_cast<size_t>(d)] =
          xk[static_cast<size_t>(d)] - xk_1[static_cast<size_t>(d)];
      yk[static_cast<size_t>(d)] =
          gk[static_cast<size_t>(d)] - gk_1[static_cast<size_t>(d)];
    }

    if (check_curve(yk, sk)) {
      form_diag(alpha_diag, yk, sk);
      if (pf_hist.size() == static_cast<size_t>(cfg.history_size)) {
        pf_hist.erase(pf_hist.begin());
      }
      pf_hist.push_back(CurvePair{sk, yk});
    }

    if (!pf_hist.empty()) {
      TaylorApprox ta;
      if (build_taylor_approx(pf_hist, alpha_diag, xk, gk, ta)) {
        double e_full = 0.0, e_part = 0.0;
        if (eval_elbo(ta, e_full, e_part)) {
          if (!have_best || e_full > best_elbo) {
            best_elbo = e_full;
            best_taylor = std::move(ta);
            have_best = true;
          }
        } else if (std::isfinite(e_part) &&
                   (!have_fallback || e_part > fallback_elbo)) {
          fallback_elbo = e_part;
          fallback_taylor = std::move(ta);
          have_fallback = true;
        }
      }
    }

    if (reset_b != 0) {
      const double b0_fact = qn.update(yk, sk, true);
      for (int d = 0; d < D; ++d) pk_1[static_cast<size_t>(d)] /= b0_fact;
      alphak_1 = alpha_ls * b0_fact;
    } else {
      qn.update(yk, sk, false);
      alphak_1 = alpha_ls;
    }
    qn.search_direction(pk, gk);
    if (!(dot_vec(pk.data(), gk.data(), D) < 0.0)) {
      qn.clear();
      for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
    }

    const double grad_norm = norm_vec(gk.data(), D);
    const double step_norm = norm_vec(sk.data(), D);
    const double rel_obj = std::fabs(fk_1 - fk) /
                           std::max({std::fabs(fk_1), std::fabs(fk), 1.0});
    const double rel_grad =
        -dot_vec(pk.data(), gk.data(), D) / std::max(std::fabs(fk), 1.0);

    if (std::fabs(fk_1 - fk) < cfg.tol_obj) {
      ret = 20;
    } else if (grad_norm < cfg.tol_grad) {
      ret = 30;
    } else if (step_norm < cfg.tol_param) {
      ret = 10;
    } else if (it_num >= cfg.max_lbfgs_iters) {
      ret = 40;
    } else if (rel_obj < cfg.tol_rel_obj * eps_m) {
      ret = 21;
    } else if (rel_grad < cfg.tol_rel_grad * eps_m) {
      ret = 31;
    }
  }

  bool used_full_elbo = have_best;
  if (!have_best && have_fallback) {
    best_elbo = fallback_elbo;
    best_taylor = std::move(fallback_taylor);
    have_best = true;
  }
  if (!have_best) {
    TaylorApprox ta;
    if (build_taylor_approx(pf_hist, alpha_diag, xk, gk, ta)) {
      double e_full = 0.0, e_part = 0.0;
      if (eval_elbo(ta, e_full, e_part)) {
        used_full_elbo = true;
        best_elbo = e_full;
      } else {
        best_elbo = e_part;
      }
      best_taylor = std::move(ta);
      have_best = std::isfinite(best_elbo);
    }
  }
  if (!have_best) {
    return out;
  }

  const int M = cfg.num_draws;
  out.draws.resize(static_cast<size_t>(M) * static_cast<size_t>(D));
  out.lp.resize(static_cast<size_t>(M));
  out.lp_approx.resize(static_cast<size_t>(M));
  out.lp_ratios.resize(static_cast<size_t>(M));
  std::vector<double> u_std(static_cast<size_t>(D));
  int n_finite_final_draws = 0;
  for (int m = 0; m < M; ++m) {
    check_cancel();
    for (int d = 0; d < D; ++d) {
      u_std[static_cast<size_t>(d)] = rng.standard_normal();
    }
    double lq = 0.0;
    double *dst = out.draws.data() + static_cast<size_t>(m) * D;
    sample_taylor_draw(best_taylor, u_std.data(), dst, lq);
    double lp_val = -std::numeric_limits<double>::infinity();
    ++n_lpevals;
    if (!model.eval_log_prob(dst, lp_val) || !std::isfinite(lp_val)) {
      lp_val = -std::numeric_limits<double>::infinity();
    }
    const bool draw_fin = std::isfinite(lp_val) && std::isfinite(lq);
    if (draw_fin) ++n_finite_final_draws;
    out.lp[static_cast<size_t>(m)] = lp_val;
    out.lp_approx[static_cast<size_t>(m)] = lq;
    out.lp_ratios[static_cast<size_t>(m)] =
        draw_fin ? (lp_val - lq)
                 : -std::numeric_limits<double>::infinity();
  }
  if (n_finite_final_draws == 0) {
    return out;
  }

  out.ok = true;
  out.full_elbo = used_full_elbo;
  out.elbo = best_elbo;
  out.taylor = std::move(best_taylor);
  out.n_grad_evals = n_gevals;
  out.n_lp_evals = n_lpevals;
  return out;
}

}  // namespace pf_detail

// Multi-Path Pathfinder with PSIS resampling and metric estimation.
// `u_inits`: optional pointer to either [D] (single center) or [num_paths, D]
// per-path centers (when `u_inits_rows == cfg.num_paths`, path p uses row p).

PsisResult psis_smooth_weights(const double *log_ratios, size_t n) {
  if (n == 0u || log_ratios == nullptr) {
    throw std::invalid_argument(
        "psis_smooth_weights: require non-empty log_ratios");
  }

  double max_lr = -std::numeric_limits<double>::infinity();
  size_t n_finite = 0u;
  for (size_t i = 0u; i < n; ++i) {
    const double v = log_ratios[i];
    if (std::isfinite(v)) {
      ++n_finite;
      if (v > max_lr) max_lr = v;
    } else if (std::isnan(v) || v > 0.0) {
      throw std::invalid_argument(
          "psis_smooth_weights: log_ratios contains NaN or +Inf");
    }
  }
  if (n_finite == 0u) {
    throw std::runtime_error(
        "psis_smooth_weights: all importance log-ratios are non-finite");
  }

  PsisResult out;
  out.log_weights.resize(n);
  for (size_t i = 0u; i < n; ++i) {
    out.log_weights[i] = std::isfinite(log_ratios[i])
                             ? (log_ratios[i] - max_lr)
                             : -std::numeric_limits<double>::infinity();
  }

  const size_t tail_len = static_cast<size_t>(std::floor(
      std::min(0.2 * static_cast<double>(n_finite),
               3.0 * std::sqrt(static_cast<double>(n_finite)))));

  if (tail_len >= 5u && n_finite > tail_len + 1u) {
    std::vector<std::pair<double, size_t>> finite_items;
    finite_items.reserve(n_finite);
    for (size_t i = 0u; i < n; ++i) {
      if (std::isfinite(out.log_weights[i])) {
        finite_items.emplace_back(out.log_weights[i], i);
      }
    }
    const size_t k_top = tail_len + 1u;
    const size_t split = finite_items.size() - k_top;
    std::nth_element(finite_items.begin(),
                     finite_items.begin() + static_cast<ptrdiff_t>(split),
                     finite_items.end(),
                     [](const auto &a, const auto &b) {
                       return a.first < b.first;
                     });
    std::sort(finite_items.begin() + static_cast<ptrdiff_t>(split),
              finite_items.end(),
              [](const auto &a, const auto &b) {
                return a.first < b.first;
              });

    const double cutoff = finite_items[split].first;
    const double lw_min = finite_items[split + 1u].first;
    const double lw_max = finite_items.back().first;
    if ((lw_max - lw_min) > std::numeric_limits<double>::min() * 10.0) {
      const double exp_cutoff = std::exp(cutoff);
      std::vector<double> x_tail(tail_len);
      for (size_t i = 0u; i < tail_len; ++i) {
        x_tail[i] = std::exp(finite_items[split + 1u + i].first) - exp_cutoff;
      }
      const auto fit = pf_detail::gpd_fit_eb(x_tail.data(), tail_len);
      const double sigma = fit.first;
      const double k = fit.second;
      out.pareto_k = k;
      if (std::isfinite(k) && std::isfinite(sigma) && sigma > 0.0) {
        for (size_t i = 0u; i < tail_len; ++i) {
          const double p = (static_cast<double>(i) + 0.5) /
                           static_cast<double>(tail_len);
          const double q =
              (std::fabs(k) < 1e-12)
                  ? (-sigma * std::log1p(-p))
                  : (sigma * std::expm1(-k * std::log1p(-p)) / k);
          const double sm = std::log(std::max(1e-300, q + exp_cutoff));
          out.log_weights[finite_items[split + 1u + i].second] = sm;
        }
      }
    }
  }

  out.weights.resize(n);
  double w_sum = 0.0;
  for (size_t i = 0u; i < n; ++i) {
    if (std::isfinite(out.log_weights[i])) {
      if (out.log_weights[i] > 0.0) out.log_weights[i] = 0.0;
      const double w = std::exp(out.log_weights[i]);
      out.weights[i] = w;
      w_sum += w;
    } else {
      out.weights[i] = 0.0;
    }
  }
  if (!(w_sum > 0.0) || !std::isfinite(w_sum)) {
    throw std::runtime_error(
        "psis_smooth_weights: importance weight normalization failed");
  }
  const double inv_sum = 1.0 / w_sum;
  for (size_t i = 0u; i < n; ++i) out.weights[i] *= inv_sum;
  return out;
}

LbfgsResult run_lbfgs(const PosteriorModel &model, const LbfgsConfig &cfg,
                             const double *u_init,
                             const std::atomic<bool> *cancel_flag) {
  const int D = model.dim();
  if (D <= 0) throw std::invalid_argument("run_lbfgs: dim must be > 0");
  if (cfg.max_iters <= 0 || cfg.history_size <= 0) {
    throw std::invalid_argument(
        "run_lbfgs: max_iters and history_size must be > 0");
  }
  if (!std::isfinite(cfg.init_alpha) || !(cfg.init_alpha > 0.0)) {
    throw std::invalid_argument("run_lbfgs: init_alpha must be finite > 0");
  }
  if (!std::isfinite(cfg.tol_obj) || cfg.tol_obj < 0.0 ||
      !std::isfinite(cfg.tol_rel_obj) || cfg.tol_rel_obj < 0.0 ||
      !std::isfinite(cfg.tol_grad) || cfg.tol_grad < 0.0 ||
      !std::isfinite(cfg.tol_rel_grad) || cfg.tol_rel_grad < 0.0 ||
      !std::isfinite(cfg.tol_param) || cfg.tol_param < 0.0) {
    throw std::invalid_argument("run_lbfgs: tolerances must be finite >= 0");
  }
  if (!std::isfinite(cfg.init_radius) || cfg.init_radius < 0.0) {
    throw std::invalid_argument(
        "run_lbfgs: init_radius must be finite >= 0");
  }

  auto check_cancel = [cancel_flag]() {
    if (cancel_flag != nullptr &&
        cancel_flag->load(std::memory_order_relaxed)) {
      throw CancelledError("run_lbfgs: cancelled");
    }
  };

  PhiloxStream rng(cfg.seed, 0x4C424647ull);
  std::vector<double> xk(static_cast<size_t>(D));
  std::vector<double> gk(static_cast<size_t>(D));
  double lp0 = 0.0;
  uint64_t n_gevals = 0u;
  initialize_unconstrained(model, u_init, cfg.init_radius, 100, rng, xk.data(),
                           &lp0, gk.data(), &n_gevals);
  double fk = -lp0;
  for (int d = 0; d < D; ++d) gk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];

  std::vector<double> traj_u;
  std::vector<double> traj_lp;
  std::vector<double> traj_grad;
  auto record_traj = [&](const std::vector<double> &x_cur, double f_cur,
                         const std::vector<double> &g_neg_cur) {
    if (!cfg.save_trajectory) return;
    traj_u.insert(traj_u.end(), x_cur.begin(), x_cur.end());
    traj_lp.push_back(-f_cur);
    const size_t offset = traj_grad.size();
    traj_grad.resize(offset + static_cast<size_t>(D));
    for (int d = 0; d < D; ++d) {
      traj_grad[offset + static_cast<size_t>(d)] =
          -g_neg_cur[static_cast<size_t>(d)];
    }
  };
  record_traj(xk, fk, gk);

  auto func = [&](const std::vector<double> &u, double &f_out,
                  std::vector<double> &g_out) -> int {
    check_cancel();
    ++n_gevals;
    double lp_val = 0.0;
    if (!model.eval_log_prob_and_grad(u.data(), lp_val, g_out.data())) {
      return 1;
    }
    f_out = -lp_val;
    if (!std::isfinite(f_out)) return 2;
    for (int d = 0; d < D; ++d) {
      const double gi = -g_out[static_cast<size_t>(d)];
      if (!std::isfinite(gi)) return 3;
      g_out[static_cast<size_t>(d)] = gi;
    }
    return 0;
  };

  std::vector<double> pk(static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];

  std::vector<double> xk_1(static_cast<size_t>(D));
  std::vector<double> gk_1(static_cast<size_t>(D));
  std::vector<double> pk_1(static_cast<size_t>(D));
  std::vector<double> sk(static_cast<size_t>(D));
  std::vector<double> yk(static_cast<size_t>(D));
  double fk_1 = fk;
  double alpha = cfg.init_alpha;
  double alphak_1 = cfg.init_alpha;
  pf_detail::LbfgsHistory qn(static_cast<size_t>(cfg.history_size));

  int ret = 0;
  int it_num = 0;
  const double eps_m = std::numeric_limits<double>::epsilon();

  if (pf_detail::norm_vec(gk.data(), D) < cfg.tol_grad) {
    ret = 30;  // TERM_ABSGRAD
  }

  while (ret == 0) {
    check_cancel();
    ++it_num;
    int reset_b = (it_num == 1) ? 1 : 0;

    for (;;) {
      if (reset_b != 0) {
        for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
      } else if (pf_detail::dot_vec(pk.data(), gk.data(), D) >= 0.0) {
        reset_b = 2;
        for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
      }
      if (it_num > 1 && reset_b != 2) {
        const double df0_prev = pf_detail::dot_vec(gk_1.data(), pk_1.data(), D);
        const double df1_cur = pf_detail::dot_vec(gk.data(), pk_1.data(), D);
        const double ls_min_step = model.has_f32_primal() ? 1e-7 : 1e-12;
        const double ci = pf_detail::cubic_interp(df0_prev, alphak_1, fk - fk_1,
                                                  df1_cur, ls_min_step, 1.0);
        alpha = std::min(1.0, 1.01 * ci);
        if (!(alpha > 0.0) || !std::isfinite(alpha)) alpha = cfg.init_alpha;
      } else {
        alpha = cfg.init_alpha;
      }

      const double ls_min_step = model.has_f32_primal() ? 1e-7 : 1e-12;
      const int ls_ret = pf_detail::wolfe_line_search(
          func, alpha, xk_1, fk_1, gk_1, pk, xk, fk, gk, 1e-4, 0.9,
          ls_min_step, 20, 10, model.has_f32_primal());
      if (ls_ret != 0) {
        if (reset_b != 0) {
          ret = -1;
          break;
        }
        reset_b = 2;
        continue;
      }
      break;
    }

    if (ret == -1) break;

    std::swap(fk, fk_1);
    xk.swap(xk_1);
    gk.swap(gk_1);
    pk.swap(pk_1);
    record_traj(xk, fk, gk);

    for (int d = 0; d < D; ++d) {
      sk[static_cast<size_t>(d)] =
          xk[static_cast<size_t>(d)] - xk_1[static_cast<size_t>(d)];
      yk[static_cast<size_t>(d)] =
          gk[static_cast<size_t>(d)] - gk_1[static_cast<size_t>(d)];
    }

    const double grad_norm = pf_detail::norm_vec(gk.data(), D);
    const double step_norm = pf_detail::norm_vec(sk.data(), D);

    if (reset_b != 0) {
      const double b0_fact = qn.update(yk, sk, true);
      for (int d = 0; d < D; ++d) pk_1[static_cast<size_t>(d)] /= b0_fact;
      alphak_1 = alpha * b0_fact;
    } else {
      qn.update(yk, sk, false);
      alphak_1 = alpha;
    }
    qn.search_direction(pk, gk);
    if (!(pf_detail::dot_vec(pk.data(), gk.data(), D) < 0.0)) {
      qn.clear();
      for (int d = 0; d < D; ++d) pk[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
    }

    const double rel_obj = std::fabs(fk_1 - fk) /
                           std::max({std::fabs(fk_1), std::fabs(fk), 1.0});
    const double rel_grad =
        -pf_detail::dot_vec(pk.data(), gk.data(), D) / std::max(std::fabs(fk), 1.0);

    if (std::fabs(fk_1 - fk) < cfg.tol_obj) {
      ret = 20;
    } else if (grad_norm < cfg.tol_grad) {
      ret = 30;
    } else if (step_norm < cfg.tol_param) {
      ret = 10;
    } else if (it_num >= cfg.max_iters) {
      ret = 40;
    } else if (rel_obj < cfg.tol_rel_obj * eps_m) {
      ret = 21;
    } else if (rel_grad < cfg.tol_rel_grad * eps_m) {
      ret = 31;
    }
  }

  LbfgsResult res;
  res.grad_opt.resize(static_cast<size_t>(D));
  for (int d = 0; d < D; ++d) {
    res.grad_opt[static_cast<size_t>(d)] = -gk[static_cast<size_t>(d)];
  }
  res.u_opt = std::move(xk);
  res.lp = -fk;
  res.grad_norm = pf_detail::norm_vec(gk.data(), D);
  res.n_iters = it_num;
  res.term_code = ret;
  res.n_grad_evals = n_gevals;
  res.success = (ret > 0);
  res.message = (ret == 40) ? "L-BFGS reached max_iters"
                : ((ret > 0) ? "L-BFGS converged"
                             : "L-BFGS line search terminated");
  if (cfg.save_trajectory) {
    res.trajectory_u = std::move(traj_u);
    res.trajectory_lp = std::move(traj_lp);
    res.trajectory_grad = std::move(traj_grad);
  }
  return res;
}

PathfinderResult run_pathfinder(
    const PosteriorModel &model, const PathfinderConfig &cfg,
    const double *u_inits, int u_inits_rows,
    const std::atomic<bool> *cancel_flag) {
  const int D = model.dim();
  if (D <= 0) throw std::invalid_argument("run_pathfinder: dim must be > 0");
  if (cfg.num_paths <= 0 || cfg.num_draws <= 0 || cfg.num_psis_draws <= 0 ||
      cfg.num_elbo_draws <= 0 || cfg.max_lbfgs_iters <= 0 ||
      cfg.history_size <= 0) {
    throw std::invalid_argument(
        "run_pathfinder: path/draw/iter/history counts must be > 0");
  }
  if (!std::isfinite(cfg.init_alpha) || !(cfg.init_alpha > 0.0)) {
    throw std::invalid_argument(
        "run_pathfinder: init_alpha must be finite > 0");
  }
  if (!std::isfinite(cfg.tol_obj) || cfg.tol_obj < 0.0 ||
      !std::isfinite(cfg.tol_rel_obj) || cfg.tol_rel_obj < 0.0 ||
      !std::isfinite(cfg.tol_grad) || cfg.tol_grad < 0.0 ||
      !std::isfinite(cfg.tol_rel_grad) || cfg.tol_rel_grad < 0.0 ||
      !std::isfinite(cfg.tol_param) || cfg.tol_param < 0.0) {
    throw std::invalid_argument(
        "run_pathfinder: tolerances must be finite >= 0");
  }
  if (!std::isfinite(cfg.init_radius) || cfg.init_radius < 0.0) {
    throw std::invalid_argument(
        "run_pathfinder: init_radius must be finite >= 0");
  }
  if (u_inits != nullptr && u_inits_rows != 1 &&
      u_inits_rows != cfg.num_paths) {
    throw std::invalid_argument(
        "run_pathfinder: u_inits_rows must be 1 or num_paths");
  }

  std::vector<pf_detail::SinglePathOutput> path_outs(
      static_cast<size_t>(cfg.num_paths));
  std::vector<std::exception_ptr> path_errors(
      static_cast<size_t>(cfg.num_paths));
  std::atomic<bool> any_failed{false};

  tvb::core::parallel_for_index(
      cfg.num_paths, cfg.n_threads, [&](int64_t p) {
        try {
          if (cancel_flag != nullptr &&
              cancel_flag->load(std::memory_order_relaxed)) {
            throw CancelledError("run_pathfinder: cancelled");
          }
          if (any_failed.load(std::memory_order_relaxed)) {
            throw pf_detail::SiblingAbort{};
          }
          const double *u0 = nullptr;
          if (u_inits != nullptr) {
            const int row = (u_inits_rows == cfg.num_paths) ? static_cast<int>(p) : 0;
            u0 = u_inits + static_cast<size_t>(row) * D;
          }
          path_outs[static_cast<size_t>(p)] = pf_detail::run_single_pathfinder(
              model, cfg, static_cast<int>(p), u0, cancel_flag, &any_failed);
        } catch (const pf_detail::SiblingAbort &) {
          // Another path already recorded the primary exception.
        } catch (...) {
          any_failed.store(true, std::memory_order_relaxed);
          path_errors[static_cast<size_t>(p)] = std::current_exception();
        }
      });

  std::exception_ptr first_non_cancel;
  for (int p = 0; p < cfg.num_paths; ++p) {
    if (!path_errors[static_cast<size_t>(p)]) continue;
    try {
      std::rethrow_exception(path_errors[static_cast<size_t>(p)]);
    } catch (const CancelledError &) {
      throw;
    } catch (...) {
      if (!first_non_cancel) first_non_cancel = path_errors[static_cast<size_t>(p)];
    }
  }
  if (first_non_cancel) {
    std::rethrow_exception(first_non_cancel);
  }

  PathfinderResult res;
  res.dim = D;
  res.path_elbos.assign(static_cast<size_t>(cfg.num_paths),
                        -std::numeric_limits<double>::infinity());

  std::vector<int> ok_indices;
  int best_path = -1;
  bool best_is_full = false;
  double best_path_elbo = -std::numeric_limits<double>::infinity();
  for (int p = 0; p < cfg.num_paths; ++p) {
    const auto &po = path_outs[static_cast<size_t>(p)];
    res.n_grad_evals += po.n_grad_evals;
    res.n_lp_evals += po.n_lp_evals;
    if (po.ok) {
      res.path_elbos[static_cast<size_t>(p)] = po.elbo;
      ok_indices.push_back(p);
      if (best_path < 0 ||
          (po.full_elbo && !best_is_full) ||
          (po.full_elbo == best_is_full && po.elbo > best_path_elbo)) {
        best_path = p;
        best_is_full = po.full_elbo;
        best_path_elbo = po.elbo;
      }
    }
  }
  res.num_paths_succeeded = static_cast<int>(ok_indices.size());
  if (ok_indices.empty()) {
    throw std::runtime_error(
        "run_pathfinder: all Pathfinder paths failed to initialize or converge");
  }
  res.elbo = best_path_elbo;

  const size_t n_ok = ok_indices.size();
  const size_t M = static_cast<size_t>(cfg.num_draws);
  const size_t S = n_ok * M;

  std::vector<double> pool_draws(S * static_cast<size_t>(D));
  std::vector<double> pool_lp(S);
  std::vector<double> pool_lp_approx(S);
  std::vector<double> pool_ratios(S);

  for (size_t i = 0u; i < n_ok; ++i) {
    const auto &po = path_outs[static_cast<size_t>(ok_indices[i])];
    std::copy(po.draws.begin(), po.draws.end(),
              pool_draws.data() + i * M * static_cast<size_t>(D));
    std::copy(po.lp.begin(), po.lp.end(), pool_lp.data() + i * M);
    std::copy(po.lp_approx.begin(), po.lp_approx.end(),
              pool_lp_approx.data() + i * M);
    std::copy(po.lp_ratios.begin(), po.lp_ratios.end(),
              pool_ratios.data() + i * M);
  }

  PsisResult psis = psis_smooth_weights(pool_ratios.data(), S);
  res.pareto_k = psis.pareto_k;
  res.psis_weights = std::move(psis.weights);

  // Compute PSIS-weighted metric estimate (shrunk toward I; fallback to best Taylor)
  double sum_w2 = 0.0;
  for (double w : res.psis_weights) sum_w2 += w * w;
  const double n_eff = (sum_w2 > 0.0) ? (1.0 / sum_w2) : 0.0;

  constexpr int kMaxDenseMetricDim = 512;
  if (n_eff >= 5.0 && S >= 2u) {
    std::vector<double> w_mean(static_cast<size_t>(D), 0.0);
    for (size_t s = 0u; s < S; ++s) {
      const double ws = res.psis_weights[s];
      if (ws == 0.0) continue;
      const double *row = pool_draws.data() + s * static_cast<size_t>(D);
      for (int d = 0; d < D; ++d) w_mean[static_cast<size_t>(d)] += ws * row[d];
    }
    const double n_corr = n_eff / (n_eff - 1.0);
    const double shrink_a = n_eff / (n_eff + 5.0);
    const double shrink_b = 1e-3 * (5.0 / (n_eff + 5.0));

    res.inv_metric_diag.assign(static_cast<size_t>(D), 0.0);
    for (size_t s = 0u; s < S; ++s) {
      const double ws = res.psis_weights[s];
      if (ws == 0.0) continue;
      const double *row = pool_draws.data() + s * static_cast<size_t>(D);
      for (int d = 0; d < D; ++d) {
        const double dv = row[d] - w_mean[static_cast<size_t>(d)];
        res.inv_metric_diag[static_cast<size_t>(d)] += ws * dv * dv;
      }
    }
    for (int d = 0; d < D; ++d) {
      const double v_emp = n_corr * res.inv_metric_diag[static_cast<size_t>(d)];
      res.inv_metric_diag[static_cast<size_t>(d)] =
          std::max(1e-12, shrink_a * v_emp + shrink_b);
    }

    if (D <= kMaxDenseMetricDim) {
      res.inv_metric_dense.assign(
          static_cast<size_t>(D) * static_cast<size_t>(D), 0.0);
      for (size_t s = 0u; s < S; ++s) {
        const double ws = res.psis_weights[s];
        if (ws == 0.0) continue;
        const double *row = pool_draws.data() + s * static_cast<size_t>(D);
        for (int i = 0; i < D; ++i) {
          const double dvi = ws * (row[i] - w_mean[static_cast<size_t>(i)]);
          double *cov_i = res.inv_metric_dense.data() + static_cast<size_t>(i) * D;
          for (int j = 0; j <= i; ++j) {
            cov_i[j] += dvi * (row[j] - w_mean[static_cast<size_t>(j)]);
          }
        }
      }
      for (int i = 0; i < D; ++i) {
        for (int j = 0; j <= i; ++j) {
          double v = shrink_a * n_corr *
                     res.inv_metric_dense[static_cast<size_t>(i) * D + j];
          if (i == j) v = std::max(1e-12, v + shrink_b);
          res.inv_metric_dense[static_cast<size_t>(i) * D + j] = v;
          res.inv_metric_dense[static_cast<size_t>(j) * D + i] = v;
        }
      }
    }
  } else {
    const auto &best_ta = path_outs[static_cast<size_t>(best_path)].taylor;
    pf_detail::taylor_covariance(
        best_ta, res.inv_metric_diag,
        (D <= kMaxDenseMetricDim) ? &res.inv_metric_dense : nullptr);
  }

  if (cfg.psis_resample) {
    std::vector<double> cdf(S);
    double acc = 0.0;
    for (size_t s = 0u; s < S; ++s) {
      acc += res.psis_weights[s];
      cdf[s] = acc;
    }
    const int n_out = cfg.num_psis_draws;
    res.n_out_draws = n_out;
    res.draws.resize(static_cast<size_t>(n_out) * static_cast<size_t>(D));
    res.lp.resize(static_cast<size_t>(n_out));
    res.lp_approx.resize(static_cast<size_t>(n_out));

    PhiloxStream resamp_rng(cfg.seed, 0x50534953ull);
    for (int i = 0; i < n_out; ++i) {
      const size_t idx = resamp_rng.categorical_cdf(cdf.data(), S);
      const double *src = pool_draws.data() + idx * static_cast<size_t>(D);
      double *dst = res.draws.data() + static_cast<size_t>(i) * D;
      std::copy(src, src + D, dst);
      res.lp[static_cast<size_t>(i)] = pool_lp[idx];
      res.lp_approx[static_cast<size_t>(i)] = pool_lp_approx[idx];
    }
  } else {
    res.n_out_draws = static_cast<int>(S);
    res.draws = std::move(pool_draws);
    res.lp = std::move(pool_lp);
    res.lp_approx = std::move(pool_lp_approx);
  }

  return res;
}

}  // namespace tvb::fit::bayes

namespace tvb::fit::bayes {

namespace nuts_detail {

inline double dot_vec(const double *a, const double *b, int D) {
  double s = 0.0;
  for (int i = 0; i < D; ++i) s += a[i] * b[i];
  return s;
}

inline double log_sum_exp_pair(double a, double b) {
  if (a == -std::numeric_limits<double>::infinity()) return b;
  if (b == -std::numeric_limits<double>::infinity()) return a;
  if (a > b) return a + std::log1p(std::exp(b - a));
  return b + std::log1p(std::exp(a - b));
}

struct SiblingAbort {};

inline void check_cancelled(const std::atomic<bool> *cancel_flag,
                            const std::atomic<bool> *stop_flag = nullptr) {
  if (cancel_flag != nullptr &&
      cancel_flag->load(std::memory_order_relaxed)) {
    throw CancelledError("run_nuts: cancelled");
  }
  if (stop_flag != nullptr &&
      stop_flag->load(std::memory_order_relaxed)) {
    throw SiblingAbort{};
  }
}

struct HmcPoint {
  std::vector<double> q;
  std::vector<double> p;
  double V = 0.0;           // Potential energy: -log_prob(q).
  std::vector<double> g;    // Potential gradient: -grad log_prob(q).

  explicit HmcPoint(int D = 0)
      : q(static_cast<size_t>(D), 0.0),
        p(static_cast<size_t>(D), 0.0),
        g(static_cast<size_t>(D), 0.0) {}
};

inline void copy_hmc_point(const HmcPoint &src, HmcPoint &dst) {
  std::copy(src.q.begin(), src.q.end(), dst.q.begin());
  std::copy(src.p.begin(), src.p.end(), dst.p.begin());
  dst.V = src.V;
  std::copy(src.g.begin(), src.g.end(), dst.g.begin());
}

// Euclidean kinetic energy metric covering UnitE, DiagE, and DenseE.
class EuclideanMetric {
 public:
  EuclideanMetric(int D, MetricKind kind, double diag_jitter)
      : D_(D), kind_(kind), diag_jitter_(diag_jitter) {
    if (kind_ == MetricKind::DiagE) {
      inv_diag_.assign(static_cast<size_t>(D_), 1.0);
      inv_sqrt_diag_.assign(static_cast<size_t>(D_), 1.0);
    } else if (kind_ == MetricKind::DenseE) {
      inv_dense_.assign(static_cast<size_t>(D_) * D_, 0.0);
      chol_lower_.assign(static_cast<size_t>(D_) * D_, 0.0);
      chol_upper_.assign(static_cast<size_t>(D_) * D_, 0.0);
      for (int i = 0; i < D_; ++i) {
        inv_dense_[static_cast<size_t>(i) * D_ + i] = 1.0;
        chol_lower_[static_cast<size_t>(i) * D_ + i] = 1.0;
        chol_upper_[static_cast<size_t>(i) * D_ + i] = 1.0;
      }
    }
    tmp_p_.assign(static_cast<size_t>(D_), 0.0);
  }

  MetricKind kind() const noexcept { return kind_; }
  int dim() const noexcept { return D_; }

  void set_diag_metric(const double *inv_m) {
    if (kind_ != MetricKind::DiagE) return;
    for (int i = 0; i < D_; ++i) {
      double v = inv_m[i];
      if (!std::isfinite(v) || !(v > 0.0)) v = 1.0;
      v = std::max(v, diag_jitter_);
      inv_diag_[static_cast<size_t>(i)] = v;
      inv_sqrt_diag_[static_cast<size_t>(i)] = 1.0 / std::sqrt(v);
    }
  }

  void set_dense_metric(const double *inv_m) {
    if (kind_ == MetricKind::DiagE) {
      std::vector<double> diag(static_cast<size_t>(D_));
      for (int i = 0; i < D_; ++i) {
        diag[static_cast<size_t>(i)] = inv_m[static_cast<size_t>(i) * D_ + i];
      }
      set_diag_metric(diag.data());
      return;
    }
    if (kind_ != MetricKind::DenseE) return;
    const size_t dd = static_cast<size_t>(D_) * D_;
    std::vector<double> sym(dd);
    bool finite_ok = true;
    for (int i = 0; i < D_; ++i) {
      for (int j = i; j < D_; ++j) {
        double v = 0.5 * (inv_m[static_cast<size_t>(i) * D_ + j] +
                          inv_m[static_cast<size_t>(j) * D_ + i]);
        if (!std::isfinite(v)) {
          finite_ok = false;
          break;
        }
        if (i == j) v = std::max(v, diag_jitter_);
        sym[static_cast<size_t>(i) * D_ + j] = v;
        sym[static_cast<size_t>(j) * D_ + i] = v;
      }
      if (!finite_ok) break;
    }
    if (!finite_ok || !tvb::cde::linalg::llt_cholesky_regularized(
                          D_, sym.data(), chol_lower_.data())) {
      std::fill(inv_dense_.begin(), inv_dense_.end(), 0.0);
      std::fill(chol_lower_.begin(), chol_lower_.end(), 0.0);
      std::fill(chol_upper_.begin(), chol_upper_.end(), 0.0);
      for (int i = 0; i < D_; ++i) {
        inv_dense_[static_cast<size_t>(i) * D_ + i] = 1.0;
        chol_lower_[static_cast<size_t>(i) * D_ + i] = 1.0;
        chol_upper_[static_cast<size_t>(i) * D_ + i] = 1.0;
      }
      return;
    }
    inv_dense_ = std::move(sym);
    // Keep effective inv_dense = L * L^T if Cholesky jitter was added.
    for (int i = 0; i < D_; ++i) {
      for (int j = 0; j < D_; ++j) {
        chol_upper_[static_cast<size_t>(j) * D_ + i] =
            chol_lower_[static_cast<size_t>(i) * D_ + j];
      }
    }
    tvb::cde::linalg::gemm_nt(D_, D_, D_, chol_lower_.data(), D_,
                              chol_lower_.data(), D_, inv_dense_.data(), D_);
  }

  // Sample p ~ N(0, M) where M = inv_metric^{-1}.
  void sample_p(PhiloxStream &rng, std::vector<double> &p) {
    if (kind_ == MetricKind::UnitE) {
      for (int i = 0; i < D_; ++i) {
        p[static_cast<size_t>(i)] = rng.standard_normal();
      }
    } else if (kind_ == MetricKind::DiagE) {
      for (int i = 0; i < D_; ++i) {
        p[static_cast<size_t>(i)] =
            inv_sqrt_diag_[static_cast<size_t>(i)] * rng.standard_normal();
      }
    } else {
      for (int i = 0; i < D_; ++i) {
        tmp_p_[static_cast<size_t>(i)] = rng.standard_normal();
      }
      // Solve L^T * p = z so Cov(p) = L^{-T} L^{-1} = (L L^T)^{-1} = M.
      tvb::cde::linalg::trsv_upper(D_, chol_upper_.data(), D_, tmp_p_.data(),
                                   p.data());
    }
  }

  // Kinetic energy T(p) = 0.5 * p^T * M^{-1} * p.
  double T(const std::vector<double> &p) const {
    if (kind_ == MetricKind::UnitE) {
      return 0.5 * dot_vec(p.data(), p.data(), D_);
    } else if (kind_ == MetricKind::DiagE) {
      double acc = 0.0;
      for (int i = 0; i < D_; ++i) {
        const double pi = p[static_cast<size_t>(i)];
        acc += pi * inv_diag_[static_cast<size_t>(i)] * pi;
      }
      return 0.5 * acc;
    } else {
      // w = L^T * p -> ||w||^2 = p^T * (L L^T) * p = p^T * M^{-1} * p.
      double acc = 0.0;
      for (int i = 0; i < D_; ++i) {
        double wi = 0.0;
        const double *row = chol_upper_.data() + static_cast<size_t>(i) * D_;
        for (int j = i; j < D_; ++j) {
          wi += row[j] * p[static_cast<size_t>(j)];
        }
        acc += wi * wi;
      }
      return 0.5 * acc;
    }
  }

  // Sharp momentum: dtau/dp = M^{-1} * p.
  void dtau_dp(const std::vector<double> &p, std::vector<double> &out) const {
    if (kind_ == MetricKind::UnitE) {
      std::copy(p.begin(), p.end(), out.begin());
    } else if (kind_ == MetricKind::DiagE) {
      for (int i = 0; i < D_; ++i) {
        out[static_cast<size_t>(i)] =
            inv_diag_[static_cast<size_t>(i)] * p[static_cast<size_t>(i)];
      }
    } else {
      for (int i = 0; i < D_; ++i) {
        const double *row = inv_dense_.data() + static_cast<size_t>(i) * D_;
        out[static_cast<size_t>(i)] = dot_vec(row, p.data(), D_);
      }
    }
  }

  // dq += eps * M^{-1} * p.
  void advance_q(std::vector<double> &q, const std::vector<double> &p,
                 double eps) const {
    if (kind_ == MetricKind::UnitE) {
      for (int i = 0; i < D_; ++i) {
        q[static_cast<size_t>(i)] += eps * p[static_cast<size_t>(i)];
      }
    } else if (kind_ == MetricKind::DiagE) {
      for (int i = 0; i < D_; ++i) {
        q[static_cast<size_t>(i)] +=
            eps * inv_diag_[static_cast<size_t>(i)] *
            p[static_cast<size_t>(i)];
      }
    } else {
      for (int i = 0; i < D_; ++i) {
        const double *row = inv_dense_.data() + static_cast<size_t>(i) * D_;
        q[static_cast<size_t>(i)] += eps * dot_vec(row, p.data(), D_);
      }
    }
  }

  const std::vector<double> &inv_diag() const noexcept { return inv_diag_; }
  const std::vector<double> &inv_dense() const noexcept { return inv_dense_; }

 private:
  int D_ = 0;
  MetricKind kind_ = MetricKind::DenseE;
  double diag_jitter_ = 1e-8;
  std::vector<double> inv_diag_;
  std::vector<double> inv_sqrt_diag_;
  std::vector<double> inv_dense_;
  std::vector<double> chol_lower_;
  std::vector<double> chol_upper_;
  std::vector<double> tmp_p_;
};

// Evaluate potential V = -log_prob and g = -grad log_prob. Non-finite or
// out-of-domain states map cleanly to V = +inf without throwing.
inline bool eval_potential(const PosteriorModel &model, HmcPoint &z,
                           std::vector<double> &grad_lp_buf,
                           const std::atomic<bool> *cancel_flag,
                           const std::atomic<bool> *stop_flag = nullptr) {
  check_cancelled(cancel_flag, stop_flag);
  const int D = model.dim();
  double lp = 0.0;
  const bool ok = model.eval_log_prob_and_grad(z.q.data(), lp, grad_lp_buf.data());
  if (!ok || !std::isfinite(lp)) {
    z.V = std::numeric_limits<double>::infinity();
    std::fill(z.g.begin(), z.g.end(), 0.0);
    return false;
  }
  for (int i = 0; i < D; ++i) {
    if (!std::isfinite(grad_lp_buf[static_cast<size_t>(i)])) {
      z.V = std::numeric_limits<double>::infinity();
      std::fill(z.g.begin(), z.g.end(), 0.0);
      return false;
    }
  }
  z.V = -lp;
  for (int i = 0; i < D; ++i) {
    z.g[static_cast<size_t>(i)] = -grad_lp_buf[static_cast<size_t>(i)];
  }
  return true;
}

inline double compute_H(const HmcPoint &z, const EuclideanMetric &metric) {
  const double v = z.V;
  if (!std::isfinite(v)) return std::numeric_limits<double>::infinity();
  const double t = metric.T(z.p);
  if (!std::isfinite(t)) return std::numeric_limits<double>::infinity();
  return v + t;
}

// Explicit symplectic leapfrog step of size `epsilon` (may be negative).
inline void expl_leapfrog(HmcPoint &z, const PosteriorModel &model,
                          const EuclideanMetric &metric, double epsilon,
                          std::vector<double> &grad_lp_buf,
                          const std::atomic<bool> *cancel_flag,
                          const std::atomic<bool> *stop_flag = nullptr) {
  const int D = model.dim();
  const double half_eps = 0.5 * epsilon;
  for (int i = 0; i < D; ++i) {
    z.p[static_cast<size_t>(i)] -= half_eps * z.g[static_cast<size_t>(i)];
  }
  metric.advance_q(z.q, z.p, epsilon);
  if (!eval_potential(model, z, grad_lp_buf, cancel_flag, stop_flag)) {
    return;
  }
  for (int i = 0; i < D; ++i) {
    z.p[static_cast<size_t>(i)] -= half_eps * z.g[static_cast<size_t>(i)];
  }
}

class StepsizeAdaptation {
 public:
  StepsizeAdaptation(double delta, double gamma, double kappa, double t0)
      : delta_(delta), gamma_(gamma), kappa_(kappa), t0_(t0) {
    restart();
  }

  void set_mu(double mu) noexcept { mu_ = mu; }

  void restart() noexcept {
    counter_ = 0.0;
    s_bar_ = 0.0;
    x_bar_ = 0.0;
  }

  void learn_stepsize(double &epsilon, double adapt_stat) {
    ++counter_;
    if (adapt_stat > 1.0) adapt_stat = 1.0;
    if (adapt_stat < 0.0 || !std::isfinite(adapt_stat)) adapt_stat = 0.0;

    const double eta = 1.0 / (counter_ + t0_);
    s_bar_ = (1.0 - eta) * s_bar_ + eta * (delta_ - adapt_stat);

    const double x = mu_ - s_bar_ * std::sqrt(counter_) / gamma_;
    const double x_eta = std::pow(counter_, -kappa_);
    x_bar_ = (1.0 - x_eta) * x_bar_ + x_eta * x;

    // Guard against extreme dual-averaging stepsize overflow/underflow.
    const double clamped_x = std::max(-30.0, std::min(16.0, x));
    epsilon = std::exp(clamped_x);
  }

  void complete_adaptation(double &epsilon) const noexcept {
    if (counter_ > 0.0) {
      const double clamped_x = std::max(-30.0, std::min(16.0, x_bar_));
      epsilon = std::exp(clamped_x);
    }
  }

 private:
  double counter_ = 0.0;
  double s_bar_ = 0.0;
  double x_bar_ = 0.0;
  double mu_ = 0.5;
  double delta_ = 0.8;
  double gamma_ = 0.05;
  double kappa_ = 0.75;
  double t0_ = 10.0;
};

class WindowedAdaptation {
 public:
  void set_window_params(int num_warmup, int init_buffer, int term_buffer,
                         int base_window) {
    num_warmup_ = std::max(0, num_warmup);
    if (num_warmup_ < 20) {
      adapt_init_buffer_ = num_warmup_;
      adapt_term_buffer_ = 0;
      adapt_base_window_ = 0;
      restart();
      return;
    }
    const int64_t total_win = static_cast<int64_t>(init_buffer) +
                              static_cast<int64_t>(base_window) +
                              static_cast<int64_t>(term_buffer);
    if (total_win > num_warmup_) {
      adapt_init_buffer_ = static_cast<int>(0.15 * num_warmup_);
      adapt_term_buffer_ = static_cast<int>(0.10 * num_warmup_);
      adapt_base_window_ =
          num_warmup_ - (adapt_init_buffer_ + adapt_term_buffer_);
      restart();
      return;
    }
    adapt_init_buffer_ = init_buffer;
    adapt_term_buffer_ = term_buffer;
    adapt_base_window_ = base_window;
    restart();
  }

  void restart() noexcept {
    adapt_window_counter_ = 0;
    adapt_window_size_ = adapt_base_window_;
    adapt_next_window_ = adapt_init_buffer_ + adapt_window_size_ - 1;
  }

  bool adaptation_window() const noexcept {
    return (adapt_window_counter_ >= adapt_init_buffer_) &&
           (adapt_window_counter_ < num_warmup_ - adapt_term_buffer_) &&
           (adapt_window_counter_ != num_warmup_);
  }

  bool end_adaptation_window() const noexcept {
    return (adapt_window_counter_ == adapt_next_window_) &&
           (adapt_window_counter_ != num_warmup_) && (adapt_window_size_ > 0);
  }

  void step_counter() noexcept { ++adapt_window_counter_; }

  void compute_next_window() noexcept {
    if (adapt_next_window_ == num_warmup_ - adapt_term_buffer_ - 1) return;
    adapt_window_size_ *= 2;
    adapt_next_window_ = adapt_window_counter_ + adapt_window_size_;
    if (adapt_next_window_ == num_warmup_ - adapt_term_buffer_ - 1) return;
    const int next_window_boundary =
        adapt_next_window_ + 2 * adapt_window_size_;
    if (next_window_boundary >= num_warmup_ - adapt_term_buffer_) {
      adapt_next_window_ = num_warmup_ - adapt_term_buffer_ - 1;
    }
  }

 private:
  int num_warmup_ = 0;
  int adapt_init_buffer_ = 0;
  int adapt_term_buffer_ = 0;
  int adapt_base_window_ = 0;
  int adapt_window_counter_ = 0;
  int adapt_next_window_ = 0;
  int adapt_window_size_ = 0;
};

class WelfordVarEstimator {
 public:
  explicit WelfordVarEstimator(int D)
      : D_(D), m_(static_cast<size_t>(D), 0.0),
        m2_(static_cast<size_t>(D), 0.0) {}

  void restart() noexcept {
    n_ = 0;
    std::fill(m_.begin(), m_.end(), 0.0);
    std::fill(m2_.begin(), m2_.end(), 0.0);
  }

  void add_sample(const double *q) noexcept {
    ++n_;
    const double inv_n = 1.0 / static_cast<double>(n_);
    for (int i = 0; i < D_; ++i) {
      const double delta = q[i] - m_[static_cast<size_t>(i)];
      m_[static_cast<size_t>(i)] += delta * inv_n;
      m2_[static_cast<size_t>(i)] += (q[i] - m_[static_cast<size_t>(i)]) * delta;
    }
  }

  int64_t num_samples() const noexcept { return n_; }

  void shrunk_variance(std::vector<double> &var_out) const {
    var_out.assign(static_cast<size_t>(D_), 1.0);
    if (n_ < 2) return;
    const double n_d = static_cast<double>(n_);
    const double s_sample = n_d / ((n_d + 5.0) * (n_d - 1.0));
    const double s_shrink = 1e-3 * (5.0 / (n_d + 5.0));
    for (int i = 0; i < D_; ++i) {
      var_out[static_cast<size_t>(i)] =
          s_sample * m2_[static_cast<size_t>(i)] + s_shrink;
    }
  }

 private:
  int D_ = 0;
  int64_t n_ = 0;
  std::vector<double> m_;
  std::vector<double> m2_;
};

class WelfordCovarEstimator {
 public:
  explicit WelfordCovarEstimator(int D)
      : D_(D),
        m_(static_cast<size_t>(D), 0.0),
        delta_(static_cast<size_t>(D), 0.0),
        m2_(static_cast<size_t>(D) * D, 0.0) {}

  void restart() noexcept {
    n_ = 0;
    std::fill(m_.begin(), m_.end(), 0.0);
    std::fill(m2_.begin(), m2_.end(), 0.0);
  }

  void add_sample(const double *q) noexcept {
    ++n_;
    const double inv_n = 1.0 / static_cast<double>(n_);
    for (int i = 0; i < D_; ++i) {
      delta_[static_cast<size_t>(i)] = q[i] - m_[static_cast<size_t>(i)];
    }
    for (int i = 0; i < D_; ++i) {
      m_[static_cast<size_t>(i)] += delta_[static_cast<size_t>(i)] * inv_n;
    }
    for (int i = 0; i < D_; ++i) {
      const double d_after_i = q[i] - m_[static_cast<size_t>(i)];
      double *row = m2_.data() + static_cast<size_t>(i) * D_;
      for (int j = 0; j <= i; ++j) {
        row[j] += delta_[static_cast<size_t>(j)] * d_after_i;
      }
    }
  }

  int64_t num_samples() const noexcept { return n_; }

  void shrunk_covariance(std::vector<double> &cov_out) const {
    const size_t dd = static_cast<size_t>(D_) * D_;
    cov_out.assign(dd, 0.0);
    if (n_ < 2) {
      for (int i = 0; i < D_; ++i) cov_out[static_cast<size_t>(i) * D_ + i] = 1.0;
      return;
    }
    const double n_d = static_cast<double>(n_);
    const double s_sample = n_d / ((n_d + 5.0) * (n_d - 1.0));
    const double s_shrink = 1e-3 * (5.0 / (n_d + 5.0));
    for (int i = 0; i < D_; ++i) {
      for (int j = 0; j < i; ++j) {
        const double c = s_sample * m2_[static_cast<size_t>(i) * D_ + j];
        cov_out[static_cast<size_t>(i) * D_ + j] = c;
        cov_out[static_cast<size_t>(j) * D_ + i] = c;
      }
      cov_out[static_cast<size_t>(i) * D_ + i] =
          s_sample * m2_[static_cast<size_t>(i) * D_ + i] + s_shrink;
    }
  }

 private:
  int D_ = 0;
  int64_t n_ = 0;
  std::vector<double> m_;
  std::vector<double> delta_;
  std::vector<double> m2_;
};

// Single-chain Stan Multinomial NUTS state and transition logic.
class NutsChainRunner {
 public:
  NutsChainRunner(const PosteriorModel &model, const NutsConfig &cfg,
                  int chain_idx, const double *u_init,
                  const double *inv_m_init, size_t inv_m_size,
                  const std::atomic<bool> *cancel_flag,
                  const std::atomic<bool> *stop_flag = nullptr)
      : model_(model),
        cfg_(cfg),
        D_(model.dim()),
        rng_(cfg.seed,
             0x4E55545300000000ull ^
                 (cfg.id_offset + static_cast<uint64_t>(chain_idx))),
        metric_(D_, cfg.metric, cfg.diag_jitter),
        z_(D_),
        z_init_(D_),
        z_fwd_(D_),
        z_bck_(D_),
        z_sample_(D_),
        z_propose_(D_),
        p_fwd_fwd_(static_cast<size_t>(D_), 0.0),
        p_sharp_fwd_fwd_(static_cast<size_t>(D_), 0.0),
        p_fwd_bck_(static_cast<size_t>(D_), 0.0),
        p_sharp_fwd_bck_(static_cast<size_t>(D_), 0.0),
        p_bck_fwd_(static_cast<size_t>(D_), 0.0),
        p_sharp_bck_fwd_(static_cast<size_t>(D_), 0.0),
        p_bck_bck_(static_cast<size_t>(D_), 0.0),
        p_sharp_bck_bck_(static_cast<size_t>(D_), 0.0),
        rho_(static_cast<size_t>(D_), 0.0),
        rho_fwd_(static_cast<size_t>(D_), 0.0),
        rho_bck_(static_cast<size_t>(D_), 0.0),
        rho_extended_(static_cast<size_t>(D_), 0.0),
        stepsize_adapt_(cfg.adapt_delta, cfg.adapt_gamma, cfg.adapt_kappa,
                        cfg.adapt_t0),
        var_est_(D_),
        covar_est_(D_),
        grad_lp_buf_(static_cast<size_t>(D_), 0.0),
        cancel_flag_(cancel_flag),
        stop_flag_(stop_flag) {
    tree_scratch_.reserve(static_cast<size_t>(cfg_.max_treedepth + 1));
    for (int i = 0; i <= cfg_.max_treedepth; ++i) {
      tree_scratch_.emplace_back(D_);
    }
    if (cfg_.metric == MetricKind::DiagE) {
      adapt_metric_buf_.assign(static_cast<size_t>(D_), 1.0);
    } else if (cfg_.metric == MetricKind::DenseE) {
      adapt_metric_buf_.assign(static_cast<size_t>(D_) * D_, 0.0);
    }

    nom_epsilon_ = cfg_.stepsize;
    epsilon_ = cfg_.stepsize;

    if (inv_m_init != nullptr && inv_m_size > 0) {
      if (cfg_.metric == MetricKind::DiagE) {
        metric_.set_diag_metric(inv_m_init);
      } else if (cfg_.metric == MetricKind::DenseE) {
        if (inv_m_size == static_cast<size_t>(D_)) {
          std::vector<double> dense(static_cast<size_t>(D_) * D_, 0.0);
          for (int i = 0; i < D_; ++i) {
            dense[static_cast<size_t>(i) * D_ + i] = inv_m_init[i];
          }
          metric_.set_dense_metric(dense.data());
        } else {
          metric_.set_dense_metric(inv_m_init);
        }
      }
    }

    initialize_unconstrained(model_, u_init, cfg_.init_radius,
                             cfg_.init_max_tries, rng_, z_.q.data(), nullptr,
                             nullptr);
    if (!eval_potential(model_, z_, grad_lp_buf_, cancel_flag_, stop_flag_)) {
      throw InitializationError(
          "run_nuts: initial point failed finite potential evaluation");
    }

    if (cfg_.adapt_engaged || nom_epsilon_ <= 0.0) {
      if (nom_epsilon_ <= 0.0) nom_epsilon_ = 1.0;
      nom_epsilon_ = std::min(nom_epsilon_, 1e7);
      init_stepsize();
    }
    if (cfg_.adapt_engaged) {
      stepsize_adapt_.set_mu(std::log(10.0) + std::log(nom_epsilon_));
      windowed_adapt_.set_window_params(cfg_.num_warmup, cfg_.init_buffer,
                                        cfg_.term_buffer, cfg_.window);
    }
  }

  void run_chain(std::vector<double> &draws_out,
                 std::vector<double> &lp_out,
                 std::vector<double> &accept_out,
                 std::vector<double> &stepsize_out,
                 std::vector<int32_t> &treedepth_out,
                 std::vector<int32_t> &n_leapfrog_out,
                 std::vector<uint8_t> &divergent_out,
                 std::vector<double> &energy_out) {
    const int n_kept_warmup = cfg_.save_warmup ? cfg_.num_warmup : 0;
    const int n_total = n_kept_warmup + cfg_.num_samples;
    draws_out.resize(static_cast<size_t>(n_total) * D_);
    lp_out.resize(static_cast<size_t>(n_total));
    accept_out.resize(static_cast<size_t>(n_total));
    stepsize_out.resize(static_cast<size_t>(n_total));
    treedepth_out.resize(static_cast<size_t>(n_total));
    n_leapfrog_out.resize(static_cast<size_t>(n_total));
    divergent_out.resize(static_cast<size_t>(n_total));
    energy_out.resize(static_cast<size_t>(n_total));

    int save_idx = 0;

    // Warmup phase (always 1 transition per warmup iteration, matching Stan).
    for (int w = 0; w < cfg_.num_warmup; ++w) {
      check_cancelled(cancel_flag_, stop_flag_);
      const TransitionStats st = transition(cfg_.adapt_engaged);
      if (cfg_.adapt_engaged) {
        adapt_step(st.accept_stat);
      }
      if (cfg_.save_warmup) {
        record_draw(save_idx++, st, draws_out, lp_out, accept_out,
                    stepsize_out, treedepth_out, n_leapfrog_out, divergent_out,
                    energy_out);
      }
    }

    if (cfg_.adapt_engaged) {
      stepsize_adapt_.complete_adaptation(nom_epsilon_);
    }

    // Sampling phase with optional thinning.
    const int thin = std::max(1, cfg_.thin);
    for (int s = 0; s < cfg_.num_samples; ++s) {
      TransitionStats st{};
      for (int t = 0; t < thin; ++t) {
        check_cancelled(cancel_flag_, stop_flag_);
        st = transition(/*adapt=*/false);
      }
      record_draw(save_idx++, st, draws_out, lp_out, accept_out, stepsize_out,
                  treedepth_out, n_leapfrog_out, divergent_out, energy_out);
    }
  }

  double adapted_stepsize() const noexcept { return nom_epsilon_; }
  const EuclideanMetric &metric() const noexcept { return metric_; }

 private:
  struct TransitionStats {
    double log_prob = 0.0;
    double accept_stat = 0.0;
    double stepsize = 0.0;
    int32_t treedepth = 0;
    int32_t n_leapfrog = 0;
    uint8_t divergent = 0;
    double energy = 0.0;
  };

  void record_draw(int idx, const TransitionStats &st,
                   std::vector<double> &draws_out,
                   std::vector<double> &lp_out,
                   std::vector<double> &accept_out,
                   std::vector<double> &stepsize_out,
                   std::vector<int32_t> &treedepth_out,
                   std::vector<int32_t> &n_leapfrog_out,
                   std::vector<uint8_t> &divergent_out,
                   std::vector<double> &energy_out) const {
    const size_t uidx = static_cast<size_t>(idx);
    double *dst = draws_out.data() + uidx * D_;
    std::copy(z_.q.begin(), z_.q.end(), dst);
    lp_out[uidx] = st.log_prob;
    accept_out[uidx] = st.accept_stat;
    stepsize_out[uidx] = st.stepsize;
    treedepth_out[uidx] = st.treedepth;
    n_leapfrog_out[uidx] = st.n_leapfrog;
    divergent_out[uidx] = st.divergent;
    energy_out[uidx] = st.energy;
  }

  bool compute_criterion(const std::vector<double> &p_sharp_minus,
                         const std::vector<double> &p_sharp_plus,
                         const std::vector<double> &rho) const {
    return dot_vec(p_sharp_plus.data(), rho.data(), D_) > 0.0 &&
           dot_vec(p_sharp_minus.data(), rho.data(), D_) > 0.0;
  }

  void init_stepsize() {
    if (nom_epsilon_ <= 0.0 || !std::isfinite(nom_epsilon_)) {
      return;
    }
    nom_epsilon_ = std::min(nom_epsilon_, 1e7);
    copy_hmc_point(z_, z_init_);
    const double target_log_accept = std::log(0.8);

    auto single_step_deltaH = [&](double eps) -> double {
      copy_hmc_point(z_init_, z_);
      metric_.sample_p(rng_, z_.p);
      const double H0 = compute_H(z_, metric_);
      expl_leapfrog(z_, model_, metric_, eps, grad_lp_buf_, cancel_flag_,
                    stop_flag_);
      const double h = compute_H(z_, metric_);
      if (!std::isfinite(h) || !std::isfinite(H0)) {
        return -std::numeric_limits<double>::infinity();
      }
      return H0 - h;
    };

    const double delta0 = single_step_deltaH(nom_epsilon_);
    const int direction = (delta0 > target_log_accept) ? 1 : -1;

    for (int iter = 0; iter < 100; ++iter) {
      const double delta_H = single_step_deltaH(nom_epsilon_);
      if (direction == 1 && !(delta_H > target_log_accept)) break;
      if (direction == -1 && !(delta_H < target_log_accept)) break;

      nom_epsilon_ = (direction == 1) ? (2.0 * nom_epsilon_)
                                      : (0.5 * nom_epsilon_);
      if (nom_epsilon_ > 1e7) {
        nom_epsilon_ = 1e7;
        break;
      }
      if (nom_epsilon_ < 1e-16) {
        nom_epsilon_ = 1e-16;
        break;
      }
    }
    copy_hmc_point(z_init_, z_);
  }

  void sample_stepsize(bool adapt) {
    epsilon_ = nom_epsilon_;
    if (!adapt && cfg_.stepsize_jitter > 0.0 && cfg_.stepsize_jitter < 1.0) {
      const double u = 2.0 * rng_.uniform01() - 1.0;
      epsilon_ *= (1.0 + cfg_.stepsize_jitter * u);
    }
  }

  void adapt_step(double accept_stat) {
    stepsize_adapt_.learn_stepsize(nom_epsilon_, accept_stat);
    if (cfg_.metric == MetricKind::UnitE) {
      return;
    }
    if (windowed_adapt_.adaptation_window()) {
      if (cfg_.metric == MetricKind::DiagE) {
        var_est_.add_sample(z_.q.data());
      } else {
        covar_est_.add_sample(z_.q.data());
      }
    }
    if (windowed_adapt_.end_adaptation_window()) {
      windowed_adapt_.compute_next_window();
      if (cfg_.metric == MetricKind::DiagE) {
        if (var_est_.num_samples() >= 2) {
          var_est_.shrunk_variance(adapt_metric_buf_);
          metric_.set_diag_metric(adapt_metric_buf_.data());
        }
        var_est_.restart();
      } else if (cfg_.metric == MetricKind::DenseE) {
        if (covar_est_.num_samples() >= 2) {
          covar_est_.shrunk_covariance(adapt_metric_buf_);
          metric_.set_dense_metric(adapt_metric_buf_.data());
        }
        covar_est_.restart();
      }
      nom_epsilon_ = std::min(nom_epsilon_, 1e7);
      init_stepsize();
      stepsize_adapt_.set_mu(std::log(10.0) + std::log(nom_epsilon_));
      stepsize_adapt_.restart();
    }
    windowed_adapt_.step_counter();
  }

  bool build_tree(int depth, HmcPoint &z_propose,
                  std::vector<double> &p_sharp_beg,
                  std::vector<double> &p_sharp_end,
                  std::vector<double> &rho, std::vector<double> &p_beg,
                  std::vector<double> &p_end, double H0, double sign,
                  int &n_leapfrog, double &log_sum_weight,
                  double &sum_metro_prob) {
    if (depth == 0) {
      expl_leapfrog(z_, model_, metric_, sign * epsilon_, grad_lp_buf_,
                    cancel_flag_, stop_flag_);
      ++n_leapfrog;

      const double h = compute_H(z_, metric_);
      if (!std::isfinite(H0) || !std::isfinite(h) ||
          (h - H0) > cfg_.max_deltaH) {
        divergent_ = true;
      }

      if (std::isfinite(H0) && std::isfinite(h)) {
        const double log_w = H0 - h;
        log_sum_weight = log_sum_exp_pair(log_sum_weight, log_w);
        sum_metro_prob += (log_w > 0.0) ? 1.0 : std::exp(log_w);
      }

      copy_hmc_point(z_, z_propose);
      metric_.dtau_dp(z_.p, p_sharp_beg);
      std::copy(p_sharp_beg.begin(), p_sharp_beg.end(), p_sharp_end.begin());

      for (int i = 0; i < D_; ++i) {
        rho[static_cast<size_t>(i)] += z_.p[static_cast<size_t>(i)];
      }
      std::copy(z_.p.begin(), z_.p.end(), p_beg.begin());
      std::copy(p_beg.begin(), p_beg.end(), p_end.begin());

      return !divergent_;
    }

    TreeLevelScratch &lvl = tree_scratch_[static_cast<size_t>(depth)];
    double log_sum_weight_init = -std::numeric_limits<double>::infinity();
    std::fill(lvl.p_init_end.begin(), lvl.p_init_end.end(), 0.0);
    std::fill(lvl.p_sharp_init_end.begin(), lvl.p_sharp_init_end.end(), 0.0);
    std::fill(lvl.rho_init.begin(), lvl.rho_init.end(), 0.0);

    const bool valid_init = build_tree(
        depth - 1, z_propose, p_sharp_beg, lvl.p_sharp_init_end, lvl.rho_init,
        p_beg, lvl.p_init_end, H0, sign, n_leapfrog, log_sum_weight_init,
        sum_metro_prob);
    if (!valid_init) return false;

    double log_sum_weight_final = -std::numeric_limits<double>::infinity();
    std::fill(lvl.p_final_beg.begin(), lvl.p_final_beg.end(), 0.0);
    std::fill(lvl.p_sharp_final_beg.begin(), lvl.p_sharp_final_beg.end(), 0.0);
    std::fill(lvl.rho_final.begin(), lvl.rho_final.end(), 0.0);

    const bool valid_final = build_tree(
        depth - 1, lvl.z_propose_final, lvl.p_sharp_final_beg, p_sharp_end,
        lvl.rho_final, lvl.p_final_beg, p_end, H0, sign, n_leapfrog,
        log_sum_weight_final, sum_metro_prob);
    if (!valid_final) return false;

    const double log_sum_weight_subtree =
        log_sum_exp_pair(log_sum_weight_init, log_sum_weight_final);
    log_sum_weight = log_sum_exp_pair(log_sum_weight, log_sum_weight_subtree);

    if (log_sum_weight_final > log_sum_weight_subtree) {
      copy_hmc_point(lvl.z_propose_final, z_propose);
    } else if (std::isfinite(log_sum_weight_final) &&
               std::isfinite(log_sum_weight_subtree)) {
      const double accept_prob =
          std::exp(log_sum_weight_final - log_sum_weight_subtree);
      if (rng_.uniform01() < accept_prob) {
        copy_hmc_point(lvl.z_propose_final, z_propose);
      }
    }

    for (int i = 0; i < D_; ++i) {
      const size_t ui = static_cast<size_t>(i);
      const double rs = lvl.rho_init[ui] + lvl.rho_final[ui];
      lvl.rho_subtree[ui] = rs;
      rho[ui] += rs;
    }

    bool persist_criterion =
        compute_criterion(p_sharp_beg, p_sharp_end, lvl.rho_subtree);

    for (int i = 0; i < D_; ++i) {
      const size_t ui = static_cast<size_t>(i);
      lvl.rho_subtree[ui] = lvl.rho_init[ui] + lvl.p_final_beg[ui];
    }
    persist_criterion &=
        compute_criterion(p_sharp_beg, lvl.p_sharp_final_beg, lvl.rho_subtree);

    for (int i = 0; i < D_; ++i) {
      const size_t ui = static_cast<size_t>(i);
      lvl.rho_subtree[ui] = lvl.rho_final[ui] + lvl.p_init_end[ui];
    }
    persist_criterion &=
        compute_criterion(lvl.p_sharp_init_end, p_sharp_end, lvl.rho_subtree);

    return persist_criterion;
  }

  TransitionStats transition(bool adapt) {
    sample_stepsize(adapt);
    metric_.sample_p(rng_, z_.p);
    // z_.V and z_.g are already valid for z_.q from initialization / previous step.
    const double H0 = compute_H(z_, metric_);

    copy_hmc_point(z_, z_fwd_);
    copy_hmc_point(z_, z_bck_);
    copy_hmc_point(z_, z_sample_);
    copy_hmc_point(z_, z_propose_);

    std::copy(z_.p.begin(), z_.p.end(), p_fwd_fwd_.begin());
    metric_.dtau_dp(z_.p, p_sharp_fwd_fwd_);

    std::copy(z_.p.begin(), z_.p.end(), p_fwd_bck_.begin());
    std::copy(p_sharp_fwd_fwd_.begin(), p_sharp_fwd_fwd_.end(),
              p_sharp_fwd_bck_.begin());
    std::copy(z_.p.begin(), z_.p.end(), p_bck_fwd_.begin());
    std::copy(p_sharp_fwd_fwd_.begin(), p_sharp_fwd_fwd_.end(),
              p_sharp_bck_fwd_.begin());
    std::copy(z_.p.begin(), z_.p.end(), p_bck_bck_.begin());
    std::copy(p_sharp_fwd_fwd_.begin(), p_sharp_fwd_fwd_.end(),
              p_sharp_bck_bck_.begin());

    std::copy(z_.p.begin(), z_.p.end(), rho_.begin());
    std::fill(rho_fwd_.begin(), rho_fwd_.end(), 0.0);
    std::fill(rho_bck_.begin(), rho_bck_.end(), 0.0);
    std::fill(rho_extended_.begin(), rho_extended_.end(), 0.0);

    double log_sum_weight = 0.0;
    int n_leapfrog = 0;
    double sum_metro_prob = 0.0;

    depth_ = 0;
    divergent_ = !std::isfinite(H0);

    while (!divergent_ && depth_ < cfg_.max_treedepth) {
      std::fill(rho_fwd_.begin(), rho_fwd_.end(), 0.0);
      std::fill(rho_bck_.begin(), rho_bck_.end(), 0.0);
      double log_sum_weight_subtree = -std::numeric_limits<double>::infinity();
      bool valid_subtree = false;

      if (rng_.uniform01() > 0.5) {
        copy_hmc_point(z_fwd_, z_);
        std::copy(rho_.begin(), rho_.end(), rho_bck_.begin());
        std::copy(p_fwd_fwd_.begin(), p_fwd_fwd_.end(), p_bck_fwd_.begin());
        std::copy(p_sharp_fwd_fwd_.begin(), p_sharp_fwd_fwd_.end(),
                  p_sharp_bck_fwd_.begin());

        valid_subtree = build_tree(
            depth_, z_propose_, p_sharp_fwd_bck_, p_sharp_fwd_fwd_, rho_fwd_,
            p_fwd_bck_, p_fwd_fwd_, H0, 1.0, n_leapfrog, log_sum_weight_subtree,
            sum_metro_prob);
        copy_hmc_point(z_, z_fwd_);
      } else {
        copy_hmc_point(z_bck_, z_);
        std::copy(rho_.begin(), rho_.end(), rho_fwd_.begin());
        std::copy(p_bck_bck_.begin(), p_bck_bck_.end(), p_fwd_bck_.begin());
        std::copy(p_sharp_bck_bck_.begin(), p_sharp_bck_bck_.end(),
                  p_sharp_fwd_bck_.begin());

        valid_subtree = build_tree(
            depth_, z_propose_, p_sharp_bck_fwd_, p_sharp_bck_bck_, rho_bck_,
            p_bck_fwd_, p_bck_bck_, H0, -1.0, n_leapfrog, log_sum_weight_subtree,
            sum_metro_prob);
        copy_hmc_point(z_, z_bck_);
      }

      if (!valid_subtree) break;

      ++depth_;

      if (log_sum_weight_subtree > log_sum_weight) {
        copy_hmc_point(z_propose_, z_sample_);
      } else if (std::isfinite(log_sum_weight_subtree) &&
                 std::isfinite(log_sum_weight)) {
        const double accept_prob =
            std::exp(log_sum_weight_subtree - log_sum_weight);
        if (rng_.uniform01() < accept_prob) {
          copy_hmc_point(z_propose_, z_sample_);
        }
      }

      log_sum_weight = log_sum_exp_pair(log_sum_weight, log_sum_weight_subtree);

      for (int i = 0; i < D_; ++i) {
        const size_t ui = static_cast<size_t>(i);
        rho_[ui] = rho_bck_[ui] + rho_fwd_[ui];
      }

      bool persist_criterion =
          compute_criterion(p_sharp_bck_bck_, p_sharp_fwd_fwd_, rho_);

      for (int i = 0; i < D_; ++i) {
        const size_t ui = static_cast<size_t>(i);
        rho_extended_[ui] = rho_bck_[ui] + p_fwd_bck_[ui];
      }
      persist_criterion &=
          compute_criterion(p_sharp_bck_bck_, p_sharp_fwd_bck_, rho_extended_);

      for (int i = 0; i < D_; ++i) {
        const size_t ui = static_cast<size_t>(i);
        rho_extended_[ui] = rho_fwd_[ui] + p_bck_fwd_[ui];
      }
      persist_criterion &=
          compute_criterion(p_sharp_bck_fwd_, p_sharp_fwd_fwd_, rho_extended_);

      if (!persist_criterion) break;
    }

    copy_hmc_point(z_sample_, z_);

    TransitionStats stats;
    stats.log_prob = -z_.V;
    stats.accept_stat =
        (n_leapfrog > 0) ? (sum_metro_prob / static_cast<double>(n_leapfrog))
                         : 0.0;
    stats.stepsize = epsilon_;
    stats.treedepth = static_cast<int32_t>(depth_);
    stats.n_leapfrog = static_cast<int32_t>(n_leapfrog);
    stats.divergent = divergent_ ? uint8_t{1} : uint8_t{0};
    stats.energy = compute_H(z_, metric_);
    return stats;
  }

  struct TreeLevelScratch {
    HmcPoint z_propose_final;
    std::vector<double> p_init_end;
    std::vector<double> p_sharp_init_end;
    std::vector<double> rho_init;
    std::vector<double> p_final_beg;
    std::vector<double> p_sharp_final_beg;
    std::vector<double> rho_final;
    std::vector<double> rho_subtree;

    explicit TreeLevelScratch(int D)
        : z_propose_final(D),
          p_init_end(static_cast<size_t>(D), 0.0),
          p_sharp_init_end(static_cast<size_t>(D), 0.0),
          rho_init(static_cast<size_t>(D), 0.0),
          p_final_beg(static_cast<size_t>(D), 0.0),
          p_sharp_final_beg(static_cast<size_t>(D), 0.0),
          rho_final(static_cast<size_t>(D), 0.0),
          rho_subtree(static_cast<size_t>(D), 0.0) {}
  };

  const PosteriorModel &model_;
  const NutsConfig &cfg_;
  int D_ = 0;
  PhiloxStream rng_;
  EuclideanMetric metric_;
  HmcPoint z_;
  HmcPoint z_init_;
  HmcPoint z_fwd_;
  HmcPoint z_bck_;
  HmcPoint z_sample_;
  HmcPoint z_propose_;
  std::vector<double> p_fwd_fwd_;
  std::vector<double> p_sharp_fwd_fwd_;
  std::vector<double> p_fwd_bck_;
  std::vector<double> p_sharp_fwd_bck_;
  std::vector<double> p_bck_fwd_;
  std::vector<double> p_sharp_bck_fwd_;
  std::vector<double> p_bck_bck_;
  std::vector<double> p_sharp_bck_bck_;
  std::vector<double> rho_;
  std::vector<double> rho_fwd_;
  std::vector<double> rho_bck_;
  std::vector<double> rho_extended_;
  std::vector<TreeLevelScratch> tree_scratch_;
  std::vector<double> adapt_metric_buf_;
  StepsizeAdaptation stepsize_adapt_;
  WindowedAdaptation windowed_adapt_;
  WelfordVarEstimator var_est_;
  WelfordCovarEstimator covar_est_;
  std::vector<double> grad_lp_buf_;
  const std::atomic<bool> *cancel_flag_ = nullptr;
  const std::atomic<bool> *stop_flag_ = nullptr;

  double nom_epsilon_ = 1.0;
  double epsilon_ = 1.0;
  int depth_ = 0;
  bool divergent_ = false;
};

inline double compute_chain_ebfmi(const double *energies, int n) {
  if (n < 2) return std::numeric_limits<double>::quiet_NaN();
  double mean = 0.0;
  for (int i = 0; i < n; ++i) mean += energies[i];
  mean /= static_cast<double>(n);

  double var_sum = 0.0;
  for (int i = 0; i < n; ++i) {
    const double d = energies[i] - mean;
    var_sum += d * d;
  }
  if (!(var_sum > 0.0) || !std::isfinite(var_sum)) return 0.0;

  double diff_sum = 0.0;
  for (int i = 1; i < n; ++i) {
    const double d = energies[i] - energies[i - 1];
    diff_sum += d * d;
  }
  return diff_sum / var_sum;
}

}  // namespace nuts_detail

// Run multi-chain adaptive multinomial NUTS HMC on `model`.
// Optionally warm-started from initial unconstrained states `u_inits`
// ([1, D] or [num_chains, D]) and `inv_metric_init` (empty, [D], [num_chains*D],
// [D*D], or [num_chains*D*D]).

NutsResult run_nuts(
    const PosteriorModel &model, const NutsConfig &cfg,
    const double *u_inits, int u_inits_rows,
    const double *inv_metric_init, size_t inv_metric_init_size,
    const std::atomic<bool> *cancel_flag) {
  const int D = model.dim();
  if (D <= 0) {
    throw std::invalid_argument("run_nuts: model.dim() must be > 0");
  }
  if (cfg.num_chains <= 0 || cfg.num_warmup < 0 || cfg.num_samples < 0 ||
      cfg.thin <= 0 || cfg.max_treedepth <= 0) {
    throw std::invalid_argument(
        "run_nuts: invalid num_chains, num_warmup, num_samples, thin, or max_treedepth");
  }
  if (!std::isfinite(cfg.adapt_delta) || cfg.adapt_delta <= 0.0 ||
      cfg.adapt_delta >= 1.0) {
    throw std::invalid_argument("run_nuts: adapt_delta must be in (0, 1)");
  }
  if (!std::isfinite(cfg.adapt_gamma) || cfg.adapt_gamma <= 0.0 ||
      !std::isfinite(cfg.adapt_kappa) || cfg.adapt_kappa <= 0.0 ||
      !std::isfinite(cfg.adapt_t0) || cfg.adapt_t0 <= 0.0) {
    throw std::invalid_argument(
        "run_nuts: adapt_gamma, adapt_kappa, and adapt_t0 must be > 0");
  }
  if (cfg.init_buffer < 0 || cfg.term_buffer < 0 || cfg.window <= 0) {
    throw std::invalid_argument("run_nuts: invalid window parameters");
  }
  if (!std::isfinite(cfg.init_radius) || cfg.init_radius < 0.0 ||
      cfg.init_max_tries <= 0) {
    throw std::invalid_argument(
        "run_nuts: invalid init_radius or init_max_tries");
  }
  if (!std::isfinite(cfg.stepsize) || cfg.stepsize < 0.0) {
    throw std::invalid_argument("run_nuts: stepsize must be finite >= 0");
  }
  if (!std::isfinite(cfg.stepsize_jitter) || cfg.stepsize_jitter < 0.0 ||
      cfg.stepsize_jitter >= 1.0) {
    throw std::invalid_argument(
        "run_nuts: stepsize_jitter must be in [0, 1)");
  }
  if (!std::isfinite(cfg.max_deltaH) || !(cfg.max_deltaH > 0.0)) {
    throw std::invalid_argument("run_nuts: max_deltaH must be finite > 0");
  }
  if (!std::isfinite(cfg.diag_jitter) || cfg.diag_jitter < 0.0) {
    throw std::invalid_argument("run_nuts: diag_jitter must be finite >= 0");
  }
  if (u_inits != nullptr && u_inits_rows != 1 &&
      u_inits_rows != cfg.num_chains) {
    throw std::invalid_argument(
        "run_nuts: u_inits_rows must be 1 or num_chains");
  }
  if (inv_metric_init != nullptr && inv_metric_init_size > 0) {
    const size_t sd = static_cast<size_t>(D);
    const size_t sc = static_cast<size_t>(cfg.num_chains);
    bool valid_size = false;
    if (cfg.metric == MetricKind::UnitE) {
      valid_size = (inv_metric_init_size == 0);
    } else if (cfg.metric == MetricKind::DiagE) {
      valid_size = (inv_metric_init_size == sd ||
                    inv_metric_init_size == sc * sd);
    } else {
      valid_size = (inv_metric_init_size == sd ||
                    inv_metric_init_size == sd * sd ||
                    inv_metric_init_size == sc * sd * sd);
    }
    if (!valid_size) {
      throw std::invalid_argument(
          "run_nuts: inv_metric_init size does not match metric kind and dim");
    }
  }

  const int C = cfg.num_chains;
  const int n_kept_warmup = cfg.save_warmup ? cfg.num_warmup : 0;
  const int total_per_chain = n_kept_warmup + cfg.num_samples;
  const size_t metric_stride =
      (cfg.metric == MetricKind::UnitE)
          ? 0u
          : ((cfg.metric == MetricKind::DiagE)
                 ? static_cast<size_t>(D)
                 : static_cast<size_t>(D) * D);

  NutsResult res;
  res.dim = D;
  res.num_chains = C;
  res.num_warmup_saved = n_kept_warmup;
  res.num_samples = cfg.num_samples;
  res.total_draws_per_chain = total_per_chain;
  res.metric = cfg.metric;

  const size_t total_draws = static_cast<size_t>(C) * total_per_chain;
  res.draws.resize(total_draws * D);
  res.log_prob.resize(total_draws);
  res.accept_stat.resize(total_draws);
  res.stepsize_trace.resize(total_draws);
  res.treedepth.resize(total_draws);
  res.n_leapfrog.resize(total_draws);
  res.divergent.resize(total_draws);
  res.energy.resize(total_draws);

  res.adapted_stepsize.resize(static_cast<size_t>(C));
  res.inv_metric.resize(static_cast<size_t>(C) * metric_stride);
  res.ebfmi.resize(static_cast<size_t>(C),
                   std::numeric_limits<double>::quiet_NaN());
  res.n_divergent.resize(static_cast<size_t>(C), 0);
  res.n_max_treedepth.resize(static_cast<size_t>(C), 0);

  std::vector<std::exception_ptr> chain_errors(static_cast<size_t>(C));
  std::atomic<bool> any_failed{false};
  const int n_threads = (cfg.n_threads > 0) ? std::min(cfg.n_threads, C) : C;

  tvb::core::parallel_for_index(
      C, n_threads, [&](int64_t chain_i64) {
        const int c = static_cast<int>(chain_i64);
        try {
          nuts_detail::check_cancelled(cancel_flag, &any_failed);
          const double *u_row = nullptr;
          if (u_inits != nullptr) {
            const int row_idx = (u_inits_rows == 1) ? 0 : c;
            u_row = u_inits + static_cast<size_t>(row_idx) * D;
          }

          const double *inv_m_ptr = nullptr;
          size_t inv_m_len = 0u;
          if (inv_metric_init != nullptr && inv_metric_init_size > 0 &&
              cfg.metric != MetricKind::UnitE) {
            if (cfg.metric == MetricKind::DiagE) {
              inv_m_len = static_cast<size_t>(D);
              inv_m_ptr = (inv_metric_init_size == inv_m_len)
                              ? inv_metric_init
                              : (inv_metric_init +
                                 static_cast<size_t>(c) * inv_m_len);
            } else {
              const size_t sd = static_cast<size_t>(D);
              const size_t dd = sd * sd;
              if (inv_metric_init_size == sd) {
                inv_m_len = sd;
                inv_m_ptr = inv_metric_init;
              } else {
                inv_m_len = dd;
                inv_m_ptr = (inv_metric_init_size == dd)
                                ? inv_metric_init
                                : (inv_metric_init +
                                   static_cast<size_t>(c) * dd);
              }
            }
          }

          nuts_detail::NutsChainRunner runner(model, cfg, c, u_row, inv_m_ptr,
                                              inv_m_len, cancel_flag,
                                              &any_failed);

          std::vector<double> c_draws, c_lp, c_acc, c_eps, c_energy;
          std::vector<int32_t> c_td, c_nlf;
          std::vector<uint8_t> c_div;
          runner.run_chain(c_draws, c_lp, c_acc, c_eps, c_td, c_nlf, c_div,
                           c_energy);

          const size_t chain_off =
              static_cast<size_t>(c) * total_per_chain;
          std::copy(c_draws.begin(), c_draws.end(),
                    res.draws.begin() + chain_off * D);
          std::copy(c_lp.begin(), c_lp.end(),
                    res.log_prob.begin() + chain_off);
          std::copy(c_acc.begin(), c_acc.end(),
                    res.accept_stat.begin() + chain_off);
          std::copy(c_eps.begin(), c_eps.end(),
                    res.stepsize_trace.begin() + chain_off);
          std::copy(c_td.begin(), c_td.end(),
                    res.treedepth.begin() + chain_off);
          std::copy(c_nlf.begin(), c_nlf.end(),
                    res.n_leapfrog.begin() + chain_off);
          std::copy(c_div.begin(), c_div.end(),
                    res.divergent.begin() + chain_off);
          std::copy(c_energy.begin(), c_energy.end(),
                    res.energy.begin() + chain_off);

          res.adapted_stepsize[static_cast<size_t>(c)] =
              runner.adapted_stepsize();
          if (cfg.metric == MetricKind::DiagE) {
            const auto &m = runner.metric().inv_diag();
            std::copy(m.begin(), m.end(),
                      res.inv_metric.begin() +
                          static_cast<size_t>(c) * metric_stride);
          } else if (cfg.metric == MetricKind::DenseE) {
            const auto &m = runner.metric().inv_dense();
            std::copy(m.begin(), m.end(),
                      res.inv_metric.begin() +
                          static_cast<size_t>(c) * metric_stride);
          }

          if (cfg.num_samples > 0) {
            int64_t n_div = 0;
            int64_t n_mtd = 0;
            for (int s = 0; s < cfg.num_samples; ++s) {
              const size_t idx = static_cast<size_t>(n_kept_warmup + s);
              if (c_div[idx] != 0) ++n_div;
              if (c_td[idx] >= cfg.max_treedepth) ++n_mtd;
            }
            res.n_divergent[static_cast<size_t>(c)] = n_div;
            res.n_max_treedepth[static_cast<size_t>(c)] = n_mtd;
            res.ebfmi[static_cast<size_t>(c)] =
                nuts_detail::compute_chain_ebfmi(
                    c_energy.data() + n_kept_warmup, cfg.num_samples);
          }
        } catch (const nuts_detail::SiblingAbort &) {
          // Another chain already recorded the primary exception.
        } catch (...) {
          any_failed.store(true, std::memory_order_relaxed);
          chain_errors[static_cast<size_t>(c)] = std::current_exception();
        }
      });

  // Prioritize CancelledError if any chain was cooperatively cancelled.
  std::exception_ptr first_non_cancel;
  for (int c = 0; c < C; ++c) {
    if (!chain_errors[static_cast<size_t>(c)]) continue;
    try {
      std::rethrow_exception(chain_errors[static_cast<size_t>(c)]);
    } catch (const CancelledError &) {
      throw;
    } catch (...) {
      if (!first_non_cancel) first_non_cancel = chain_errors[static_cast<size_t>(c)];
    }
  }
  if (first_non_cancel) {
    std::rethrow_exception(first_non_cancel);
  }

  if (cfg.num_samples >= 4) {
    const double *post_draws = res.draws.data();
    std::vector<double> packed_post;
    if (n_kept_warmup > 0) {
      packed_post.resize(static_cast<size_t>(C) * cfg.num_samples * D);
      for (int c = 0; c < C; ++c) {
        const double *src = res.draws.data() +
                            (static_cast<size_t>(c) * total_per_chain +
                             n_kept_warmup) *
                                D;
        double *dst =
            packed_post.data() + static_cast<size_t>(c) * cfg.num_samples * D;
        std::copy(src, src + static_cast<size_t>(cfg.num_samples) * D, dst);
      }
      post_draws = packed_post.data();
    }
    res.rhat = tvb::infer::rhat(post_draws, C, cfg.num_samples, D);
    res.ess_bulk = tvb::infer::ess_bulk(post_draws, C, cfg.num_samples, D);
    res.ess_tail = tvb::infer::ess_tail(post_draws, C, cfg.num_samples, D);
  } else {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    res.rhat.assign(static_cast<size_t>(D), qnan);
    res.ess_bulk.assign(static_cast<size_t>(D), qnan);
    res.ess_tail.assign(static_cast<size_t>(D), qnan);
  }

  return res;
}

}  // namespace tvb::fit::bayes

namespace tvb::fit::bayes {

namespace laplace_detail {

constexpr double kLog2Pi = 1.83787706640934548356;

struct SiblingAbort {};

inline void check_cancel(const std::atomic<bool> *cancel_flag) {
  if (cancel_flag != nullptr &&
      cancel_flag->load(std::memory_order_relaxed)) {
    throw CancelledError("run_laplace: cancelled");
  }
}

inline void check_sibling_abort(const std::atomic<bool> *any_failed) {
  if (any_failed != nullptr &&
      any_failed->load(std::memory_order_relaxed)) {
    throw SiblingAbort{};
  }
}

inline size_t checked_mul_sz(size_t a, size_t b, const char *ctx) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::overflow_error(std::string(ctx) + ": allocation size overflow");
  }
  return a * b;
}

template <typename Fn>
inline void run_parallel_checked(int n_items, int n_threads,
                                 const std::atomic<bool> *cancel_flag,
                                 Fn &&fn) {
  if (n_items <= 0) return;
  std::vector<std::exception_ptr> errors(static_cast<size_t>(n_items));
  std::atomic<bool> any_failed{false};

  tvb::core::parallel_for_index(
      n_items, n_threads, [&](int64_t idx_i64) {
        const size_t idx = static_cast<size_t>(idx_i64);
        try {
          check_cancel(cancel_flag);
          check_sibling_abort(&any_failed);
          fn(idx_i64, any_failed);
        } catch (const SiblingAbort &) {
          // Another worker already recorded the primary exception.
        } catch (...) {
          any_failed.store(true, std::memory_order_relaxed);
          errors[idx] = std::current_exception();
        }
      });

  std::exception_ptr first_non_cancel;
  for (int i = 0; i < n_items; ++i) {
    if (!errors[static_cast<size_t>(i)]) continue;
    try {
      std::rethrow_exception(errors[static_cast<size_t>(i)]);
    } catch (const CancelledError &) {
      throw;
    } catch (...) {
      if (!first_non_cancel) first_non_cancel = errors[static_cast<size_t>(i)];
    }
  }
  if (first_non_cancel) {
    std::rethrow_exception(first_non_cancel);
  }
}

struct StartOutput {
  bool ok = false;
  bool is_fatal = false;
  LbfgsResult lbfgs;
  std::exception_ptr err;
};

inline bool all_finite(const double *ptr, size_t n) {
  for (size_t i = 0u; i < n; ++i) {
    if (!std::isfinite(ptr[i])) return false;
  }
  return true;
}

inline double compute_log_mean_exp(const double *vals, size_t n,
                                   size_t n_finite) {
  if (n == 0u || n_finite == 0u) {
    return -std::numeric_limits<double>::infinity();
  }
  double max_v = -std::numeric_limits<double>::infinity();
  for (size_t i = 0u; i < n; ++i) {
    if (std::isfinite(vals[i]) && vals[i] > max_v) {
      max_v = vals[i];
    }
  }
  if (!std::isfinite(max_v)) return -std::numeric_limits<double>::infinity();
  double sum_exp = 0.0;
  for (size_t i = 0u; i < n; ++i) {
    if (std::isfinite(vals[i])) {
      sum_exp += std::exp(vals[i] - max_v);
    }
  }
  if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
    return -std::numeric_limits<double>::infinity();
  }
  return max_v + std::log(sum_exp) - std::log(static_cast<double>(n));
}

}  // namespace laplace_detail

LaplaceResult run_laplace(
    const PosteriorModel &model, const LaplaceConfig &cfg,
    const double *u_inits, int u_inits_rows,
    const std::atomic<bool> *cancel_flag) {
  const int D = model.dim();
  if (D <= 0) {
    throw std::invalid_argument("run_laplace: model.dim() must be > 0");
  }
  if (cfg.num_draws < 0) {
    throw std::invalid_argument("run_laplace: num_draws must be >= 0");
  }
  if (cfg.psis_resample && !cfg.calculate_lp) {
    throw std::invalid_argument(
        "run_laplace: psis_resample=true requires calculate_lp=true");
  }
  if (cfg.num_starts <= 0 || cfg.max_lbfgs_iters <= 0 || cfg.history_size <= 0) {
    throw std::invalid_argument(
        "run_laplace: num_starts, max_lbfgs_iters, and history_size must be > 0");
  }
  if (!std::isfinite(cfg.init_alpha) || !(cfg.init_alpha > 0.0)) {
    throw std::invalid_argument("run_laplace: init_alpha must be finite > 0");
  }
  if (!std::isfinite(cfg.tol_obj) || cfg.tol_obj < 0.0 ||
      !std::isfinite(cfg.tol_rel_obj) || cfg.tol_rel_obj < 0.0 ||
      !std::isfinite(cfg.tol_grad) || cfg.tol_grad < 0.0 ||
      !std::isfinite(cfg.tol_rel_grad) || cfg.tol_rel_grad < 0.0 ||
      !std::isfinite(cfg.tol_param) || cfg.tol_param < 0.0) {
    throw std::invalid_argument("run_laplace: tolerances must be finite >= 0");
  }
  if (!std::isfinite(cfg.init_radius) || cfg.init_radius < 0.0) {
    throw std::invalid_argument("run_laplace: init_radius must be finite >= 0");
  }
  if (!std::isfinite(cfg.hessian_eps) || !(cfg.hessian_eps > 0.0)) {
    throw std::invalid_argument("run_laplace: hessian_eps must be finite > 0");
  }
  if (!std::isfinite(cfg.eigen_floor) || !(cfg.eigen_floor > 0.0)) {
    throw std::invalid_argument("run_laplace: eigen_floor must be finite > 0");
  }
  if (cfg.n_threads < 0) {
    throw std::invalid_argument("run_laplace: n_threads must be >= 0");
  }
  if (u_inits == nullptr && u_inits_rows != 0) {
    throw std::invalid_argument(
        "run_laplace: u_inits_rows must be 0 when u_inits is null");
  }
  if (u_inits != nullptr && u_inits_rows != 1 &&
      (!cfg.optimize || u_inits_rows != cfg.num_starts)) {
    throw std::invalid_argument(
        "run_laplace: u_inits must have 1 row (or num_starts rows when optimize=true)");
  }
  const size_t sd = static_cast<size_t>(D);
  if (u_inits != nullptr) {
    const size_t total_u0 = laplace_detail::checked_mul_sz(
        static_cast<size_t>(u_inits_rows), sd, "run_laplace u_inits");
    if (!laplace_detail::all_finite(u_inits, total_u0)) {
      throw std::invalid_argument(
          "run_laplace: u_inits contains non-finite values");
    }
  }

  laplace_detail::check_cancel(cancel_flag);
  const int eff_threads = (cfg.n_threads > 0) ? cfg.n_threads : 0;

  LaplaceResult res;
  res.dim = D;

  // -------------------------------------------------------------------------
  // Step 1: Locate mode via (optional multi-start) L-BFGS or direct evaluation
  // -------------------------------------------------------------------------
  if (cfg.optimize) {
    std::vector<laplace_detail::StartOutput> start_outs(
        static_cast<size_t>(cfg.num_starts));

    std::atomic<bool> any_fatal{false};
    tvb::core::parallel_for_index(
        cfg.num_starts, eff_threads, [&](int64_t s_i64) {
          const int s = static_cast<int>(s_i64);
          auto &out = start_outs[static_cast<size_t>(s)];
          try {
            laplace_detail::check_cancel(cancel_flag);
            laplace_detail::check_sibling_abort(&any_fatal);
            LbfgsConfig lcfg;
            lcfg.max_iters = cfg.max_lbfgs_iters;
            lcfg.history_size = cfg.history_size;
            lcfg.init_alpha = cfg.init_alpha;
            lcfg.tol_obj = cfg.tol_obj;
            lcfg.tol_rel_obj = cfg.tol_rel_obj;
            lcfg.tol_grad = cfg.tol_grad;
            lcfg.tol_rel_grad = cfg.tol_rel_grad;
            lcfg.tol_param = cfg.tol_param;
            lcfg.save_trajectory = cfg.save_trajectory;
            lcfg.seed = (s == 0) ? cfg.seed
                                 : (cfg.seed + static_cast<uint64_t>(s) *
                                                   0x9E3779B97F4A7C15ull);
            const double *u0_ptr = nullptr;
            if (u_inits != nullptr) {
              const int row = (u_inits_rows == cfg.num_starts) ? s : 0;
              u0_ptr = u_inits + static_cast<size_t>(row) * sd;
            }
            const bool multi_fallback_radius =
                (s > 0 && (u_inits == nullptr || u_inits_rows == 1) &&
                 !(cfg.init_radius > 0.0));
            lcfg.init_radius =
                multi_fallback_radius ? 2.0 : cfg.init_radius;

            out.lbfgs = run_lbfgs(model, lcfg, u0_ptr, cancel_flag);
            out.ok = std::isfinite(out.lbfgs.lp) &&
                     laplace_detail::all_finite(out.lbfgs.u_opt.data(), sd) &&
                     laplace_detail::all_finite(out.lbfgs.grad_opt.data(), sd);
          } catch (const laplace_detail::SiblingAbort &) {
            // Another worker already recorded the fatal exception.
          } catch (const CancelledError &) {
            any_fatal.store(true, std::memory_order_relaxed);
            out.is_fatal = true;
            out.err = std::current_exception();
          } catch (const InitializationError &) {
            out.err = std::current_exception();
          } catch (const std::domain_error &) {
            out.err = std::current_exception();
          } catch (...) {
            any_fatal.store(true, std::memory_order_relaxed);
            out.is_fatal = true;
            out.err = std::current_exception();
          }
        });

    std::exception_ptr first_fatal;
    for (const auto &out : start_outs) {
      if (!out.err) continue;
      try {
        std::rethrow_exception(out.err);
      } catch (const CancelledError &) {
        throw;
      } catch (...) {
        if (out.is_fatal && !first_fatal) {
          first_fatal = out.err;
        }
      }
    }
    if (first_fatal) {
      std::rethrow_exception(first_fatal);
    }

    int best_s = -1;
    for (int s = 0; s < cfg.num_starts; ++s) {
      const auto &out = start_outs[static_cast<size_t>(s)];
      res.n_grad_evals += out.lbfgs.n_grad_evals;
      if (!out.ok) continue;
      ++res.num_starts_succeeded;
      if (best_s < 0) {
        best_s = s;
      } else {
        const auto &cur = start_outs[static_cast<size_t>(best_s)].lbfgs;
        const bool out_conv = out.lbfgs.success && (out.lbfgs.term_code != 40);
        const bool cur_conv = cur.success && (cur.term_code != 40);
        if (out.lbfgs.lp > cur.lp + 1e-12 ||
            (std::fabs(out.lbfgs.lp - cur.lp) <= 1e-12 &&
             ((out_conv && !cur_conv) ||
              (out_conv == cur_conv &&
               out.lbfgs.grad_norm < cur.grad_norm)))) {
          best_s = s;
        }
      }
    }

    if (best_s < 0) {
      for (const auto &out : start_outs) {
        if (out.err) std::rethrow_exception(out.err);
      }
      throw std::runtime_error(
          "run_laplace: all L-BFGS mode-finding starts failed");
    }

    auto &best = start_outs[static_cast<size_t>(best_s)].lbfgs;
    res.u_mode = std::move(best.u_opt);
    res.lp_mode = best.lp;
    res.grad_mode = std::move(best.grad_opt);
    res.converged = best.success && (best.term_code != 40);
    res.lbfgs_iters = best.n_iters;
    res.lbfgs_term_code = best.term_code;
    if (cfg.save_trajectory) {
      res.trajectory_u = std::move(best.trajectory_u);
      res.trajectory_lp = std::move(best.trajectory_lp);
      res.trajectory_grad = std::move(best.trajectory_grad);
    }
  } else {
    PhiloxStream init_rng(cfg.seed, 0x4C415049ull);
    res.u_mode.resize(sd);
    res.grad_mode.resize(sd);
    uint64_t init_evals = 0u;
    initialize_unconstrained(model, u_inits, cfg.init_radius, 100, init_rng,
                             res.u_mode.data(), &res.lp_mode,
                             res.grad_mode.data(), &init_evals);
    res.n_grad_evals += init_evals;
    res.converged = false;
    res.lbfgs_iters = 0;
    res.lbfgs_term_code = 0;
    res.num_starts_succeeded = 1;
    if (cfg.save_trajectory) {
      res.trajectory_u = res.u_mode;
      res.trajectory_lp = {res.lp_mode};
      res.trajectory_grad = res.grad_mode;
    }
  }

  // -------------------------------------------------------------------------
  // Step 2: Central finite-difference Hessian of log p(u) around u_mode
  //         (Stan finite_diff_hessian_auto.hpp symmetrized formula in 2D)
  // -------------------------------------------------------------------------
  const size_t dd = laplace_detail::checked_mul_sz(sd, sd, "run_laplace hessian");
  std::vector<double> diff_cols(dd, 0.0);
  std::vector<uint64_t> col_evals(sd, 0u);

  laplace_detail::run_parallel_checked(
      D, eff_threads, cancel_flag,
      [&](int64_t j_i64, std::atomic<bool> &any_failed) {
        const int j = static_cast<int>(j_i64);
        std::vector<double> u_work = res.u_mode;
        std::vector<double> g_plus(sd);
        std::vector<double> g_minus(sd);
        const double u_center_j = res.u_mode[static_cast<size_t>(j)];
        const double eff_hessian_eps =
            (cfg.auto_scale_f32 && model.has_f32_primal())
                ? std::max(cfg.hessian_eps, 5e-4)
                : cfg.hessian_eps;
        const double h_base =
            eff_hessian_eps * std::max(1.0, std::fabs(u_center_j));

        bool found_pair = false;
        bool has_last_plus = false;
        bool has_last_minus = false;
        double last_plus_h = 0.0;
        double last_minus_h = 0.0;
        std::vector<double> g_plus_last(sd);
        std::vector<double> g_minus_last(sd);

        double *col_out = diff_cols.data() + static_cast<size_t>(j) * sd;
        uint64_t n_ev = 0u;

        constexpr int kMaxHalvings = 5;
        double h = h_base;
        for (int attempt = 0; attempt < kMaxHalvings; ++attempt) {
          laplace_detail::check_cancel(cancel_flag);
          laplace_detail::check_sibling_abort(&any_failed);
          const double u_p = u_center_j + h;
          const double u_m = u_center_j - h;
          const double two_h = u_p - u_m;
          if (!(two_h > 0.0) || !std::isfinite(u_p) || !std::isfinite(u_m)) {
            h *= 0.5;
            continue;
          }

          double lp_p = 0.0;
          u_work[static_cast<size_t>(j)] = u_p;
          ++n_ev;
          const bool ok_p =
              model.eval_log_prob_and_grad(u_work.data(), lp_p, g_plus.data()) &&
              std::isfinite(lp_p) &&
              laplace_detail::all_finite(g_plus.data(), sd);

          laplace_detail::check_cancel(cancel_flag);
          laplace_detail::check_sibling_abort(&any_failed);
          double lp_m = 0.0;
          u_work[static_cast<size_t>(j)] = u_m;
          ++n_ev;
          const bool ok_m =
              model.eval_log_prob_and_grad(u_work.data(), lp_m, g_minus.data()) &&
              std::isfinite(lp_m) &&
              laplace_detail::all_finite(g_minus.data(), sd);

          u_work[static_cast<size_t>(j)] = u_center_j;

          if (ok_p && ok_m) {
            const double inv_2h = 1.0 / two_h;
            for (int i = 0; i < D; ++i) {
              col_out[i] = (g_plus[static_cast<size_t>(i)] -
                            g_minus[static_cast<size_t>(i)]) *
                           inv_2h;
            }
            found_pair = true;
            break;
          }
          if (ok_p) {
            has_last_plus = true;
            last_plus_h = u_p - u_center_j;
            g_plus_last = g_plus;
          }
          if (ok_m) {
            has_last_minus = true;
            last_minus_h = u_center_j - u_m;
            g_minus_last = g_minus;
          }
          h *= 0.5;
        }

        if (!found_pair) {
          if (has_last_plus &&
              (!has_last_minus || last_plus_h <= last_minus_h)) {
            const double inv_h = 1.0 / last_plus_h;
            for (int i = 0; i < D; ++i) {
              col_out[i] = (g_plus_last[static_cast<size_t>(i)] -
                            res.grad_mode[static_cast<size_t>(i)]) *
                           inv_h;
            }
          } else if (has_last_minus) {
            const double inv_h = 1.0 / last_minus_h;
            for (int i = 0; i < D; ++i) {
              col_out[i] = (res.grad_mode[static_cast<size_t>(i)] -
                            g_minus_last[static_cast<size_t>(i)]) *
                           inv_h;
            }
          } else {
            col_evals[static_cast<size_t>(j)] = n_ev;
            throw std::runtime_error(
                "run_laplace: finite-difference Hessian failed on coordinate " +
                std::to_string(j));
          }
        }
        col_evals[static_cast<size_t>(j)] = n_ev;
      });

  for (uint64_t ev : col_evals) res.n_grad_evals += ev;

  res.hessian_u.resize(dd);
  std::vector<double> neg_H(dd);
  for (int i = 0; i < D; ++i) {
    const double hii = diff_cols[static_cast<size_t>(i) * sd + i];
    if (!std::isfinite(hii)) {
      throw std::runtime_error(
          "run_laplace: non-finite entry in finite-difference Hessian");
    }
    res.hessian_u[static_cast<size_t>(i) * sd + i] = hii;
    neg_H[static_cast<size_t>(i) * sd + i] = -hii;
    for (int j = i + 1; j < D; ++j) {
      const double hij =
          0.5 * (diff_cols[static_cast<size_t>(j) * sd + i] +
                 diff_cols[static_cast<size_t>(i) * sd + j]);
      if (!std::isfinite(hij)) {
        throw std::runtime_error(
            "run_laplace: non-finite entry in finite-difference Hessian");
      }
      res.hessian_u[static_cast<size_t>(i) * sd + j] = hij;
      res.hessian_u[static_cast<size_t>(j) * sd + i] = hij;
      neg_H[static_cast<size_t>(i) * sd + j] = -hij;
      neg_H[static_cast<size_t>(j) * sd + i] = -hij;
    }
  }

  // -------------------------------------------------------------------------
  // Step 3: Eigendecomposition, spectral flooring, covariance, Cholesky, Z
  // -------------------------------------------------------------------------
  res.hessian_eigenvalues.resize(sd);
  std::vector<double> evecs(dd);
  tvb::cde::linalg::symmetric_jacobi_eigen_desc(
      D, neg_H.data(), res.hessian_eigenvalues.data(), evecs.data());

  std::vector<double> inv_evals(sd);
  res.hessian_regularized = false;
  for (int k = 0; k < D; ++k) {
    const double ev = res.hessian_eigenvalues[static_cast<size_t>(k)];
    if (!std::isfinite(ev)) {
      throw std::runtime_error(
          "run_laplace: non-finite eigenvalue in Hessian eigendecomposition");
    }
    double clamped = ev;
    if (ev < cfg.eigen_floor) {
      clamped = cfg.eigen_floor;
      res.hessian_regularized = true;
    }
    inv_evals[static_cast<size_t>(k)] = 1.0 / clamped;
  }

  res.cov_u.assign(dd, 0.0);
  for (int i = 0; i < D; ++i) {
    for (int j = i; j < D; ++j) {
      double s = 0.0;
      for (int k = 0; k < D; ++k) {
        s += evecs[static_cast<size_t>(i) * sd + k] *
             inv_evals[static_cast<size_t>(k)] *
             evecs[static_cast<size_t>(j) * sd + k];
      }
      res.cov_u[static_cast<size_t>(i) * sd + j] = s;
      res.cov_u[static_cast<size_t>(j) * sd + i] = s;
    }
  }

  res.chol_cov_u.assign(dd, 0.0);
  double chol_jitter = 0.0;
  if (!tvb::cde::linalg::llt_cholesky_regularized(
          D, res.cov_u.data(), res.chol_cov_u.data(), &chol_jitter)) {
    throw std::runtime_error(
        "run_laplace: Cholesky factorization of posterior covariance failed");
  }
  if (chol_jitter > 0.0) {
    res.hessian_regularized = true;
    for (int i = 0; i < D; ++i) {
      res.cov_u[static_cast<size_t>(i) * sd + i] += chol_jitter;
    }
  }

  double log_det = 0.0;
  res.inv_metric_diag.resize(sd);
  for (int i = 0; i < D; ++i) {
    const double lii = res.chol_cov_u[static_cast<size_t>(i) * sd + i];
    if (!std::isfinite(lii) || !(lii > 0.0)) {
      throw std::runtime_error(
          "run_laplace: non-positive Cholesky diagonal in covariance factor");
    }
    log_det += 2.0 * std::log(lii);
    res.inv_metric_diag[static_cast<size_t>(i)] =
        std::max(1e-12, res.cov_u[static_cast<size_t>(i) * sd + i]);
  }
  res.log_det_cov = log_det;
  res.log_evidence = res.lp_mode +
                     0.5 * static_cast<double>(D) * laplace_detail::kLog2Pi +
                     0.5 * res.log_det_cov;

  if (cfg.num_draws == 0) {
    return res;
  }

  // -------------------------------------------------------------------------
  // Step 4: Deterministic MVN draws + optional parallel lp + IS / PSIS
  // -------------------------------------------------------------------------
  const size_t M = static_cast<size_t>(cfg.num_draws);
  const size_t md = laplace_detail::checked_mul_sz(M, sd, "run_laplace draws");
  std::vector<double> draws_all(md);
  std::vector<double> lp_approx_all(M);
  const double log_q_norm =
      -0.5 * static_cast<double>(D) * laplace_detail::kLog2Pi -
      0.5 * res.log_det_cov;

  PhiloxStream draw_rng(cfg.seed, 0x4C41504Cull);
  std::vector<double> z_buf(sd);
  for (size_t s = 0u; s < M; ++s) {
    double sq_z = 0.0;
    for (int j = 0; j < D; ++j) {
      const double zj = draw_rng.standard_normal();
      z_buf[static_cast<size_t>(j)] = zj;
      sq_z += zj * zj;
    }
    double *dst = draws_all.data() + s * sd;
    for (int i = 0; i < D; ++i) {
      double acc = res.u_mode[static_cast<size_t>(i)];
      const double *l_row = res.chol_cov_u.data() + static_cast<size_t>(i) * sd;
      for (int j = 0; j <= i; ++j) {
        acc += l_row[j] * z_buf[static_cast<size_t>(j)];
      }
      dst[i] = acc;
    }
    lp_approx_all[s] = log_q_norm - 0.5 * sq_z;
  }

  if (!cfg.calculate_lp) {
    res.draws = std::move(draws_all);
    res.lp.assign(M, std::numeric_limits<double>::quiet_NaN());
    res.lp_approx = std::move(lp_approx_all);
    res.psis_weights.assign(M, 1.0 / static_cast<double>(M));
    return res;
  }

  std::vector<double> lp_all(M, -std::numeric_limits<double>::infinity());
  std::vector<uint64_t> draw_evals(M, 0u);

  laplace_detail::run_parallel_checked(
      cfg.num_draws, eff_threads, cancel_flag,
      [&](int64_t s_i64, std::atomic<bool> &) {
        const size_t s = static_cast<size_t>(s_i64);
        double lp_val = -std::numeric_limits<double>::infinity();
        const double *u_s = draws_all.data() + s * sd;
        const bool ok = model.eval_log_prob(u_s, lp_val);
        draw_evals[s] = 1u;
        lp_all[s] = (ok && std::isfinite(lp_val))
                        ? lp_val
                        : -std::numeric_limits<double>::infinity();
      });

  for (uint64_t ev : draw_evals) res.n_lp_evals += ev;

  std::vector<double> log_ratios(M);
  size_t n_finite = 0u;
  double sum_finite_lr = 0.0;
  for (size_t s = 0u; s < M; ++s) {
    if (std::isfinite(lp_all[s]) && std::isfinite(lp_approx_all[s])) {
      const double lr = lp_all[s] - lp_approx_all[s];
      if (std::isfinite(lr)) {
        log_ratios[s] = lr;
        sum_finite_lr += lr;
        ++n_finite;
        continue;
      }
    }
    log_ratios[s] = -std::numeric_limits<double>::infinity();
  }

  if (n_finite == 0u) {
    res.log_evidence_is = -std::numeric_limits<double>::infinity();
    res.elbo = -std::numeric_limits<double>::infinity();
    res.pareto_k = std::numeric_limits<double>::infinity();
    res.psis_weights.assign(M, 1.0 / static_cast<double>(M));
    res.draws = std::move(draws_all);
    res.lp = std::move(lp_all);
    res.lp_approx = std::move(lp_approx_all);
    return res;
  }

  res.log_evidence_is =
      laplace_detail::compute_log_mean_exp(log_ratios.data(), M, n_finite);
  res.elbo = (n_finite == M)
                 ? (sum_finite_lr / static_cast<double>(M))
                 : -std::numeric_limits<double>::infinity();

  PsisResult psis = psis_smooth_weights(log_ratios.data(), M);
  res.pareto_k = psis.pareto_k;
  res.psis_weights = std::move(psis.weights);

  if (cfg.psis_resample) {
    std::vector<double> cdf(M);
    double acc = 0.0;
    for (size_t s = 0u; s < M; ++s) {
      acc += res.psis_weights[s];
      cdf[s] = acc;
    }
    res.draws.resize(md);
    res.lp.resize(M);
    res.lp_approx.resize(M);

    PhiloxStream resamp_rng(cfg.seed, 0x50534953ull);
    for (size_t i = 0u; i < M; ++i) {
      const size_t idx = resamp_rng.categorical_cdf(cdf.data(), M);
      const double *src = draws_all.data() + idx * sd;
      double *dst = res.draws.data() + i * sd;
      std::copy(src, src + D, dst);
      res.lp[i] = lp_all[idx];
      res.lp_approx[i] = lp_approx_all[idx];
    }
    res.psis_resampled = true;
  } else {
    res.draws = std::move(draws_all);
    res.lp = std::move(lp_all);
    res.lp_approx = std::move(lp_approx_all);
    res.psis_resampled = false;
  }

  return res;
}

}  // namespace tvb::fit::bayes
