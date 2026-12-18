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
/// @file tvb_mcmc_diagnostics.hpp
/// @brief Pure C++17 Rank-Normalized Split R-hat and Bulk/Tail Effective Sample
///        Size (Vehtari et al. 2021) for Stan NUTS / MCMC diagnostics.
///
/// Symbols live in `namespace tvb::infer` and are grouped under `@ingroup tvb_fit`.

#include <cstddef>
#include <cstdint>
#include <vector>


namespace tvb {
namespace infer {

/// @addtogroup tvb_fit
/// @{

/// @brief Compute rank-normalized split R-hat convergence diagnostic per parameter.
/// @param chains Row-major MCMC draws `[n_chains, n_draws, dim]`.
/// @param n_chains Number of independent chains.
/// @param n_draws Number of post-warmup draws per chain.
/// @param dim Parameter dimensionality.
/// @return Vector of length `dim` containing split R-hat values.
std::vector<double> rhat(const double *chains, int64_t n_chains,
                                int64_t n_draws, int dim);

/// @brief Compute bulk effective sample size (ESS) using rank-normalized split chains.
/// @param chains Row-major MCMC draws `[n_chains, n_draws, dim]`.
/// @param n_chains Number of independent chains.
/// @param n_draws Number of post-warmup draws per chain.
/// @param dim Parameter dimensionality.
/// @return Vector of length `dim` containing bulk ESS estimates.
std::vector<double> ess_bulk(const double *chains, int64_t n_chains,
                                    int64_t n_draws, int dim);

/// @brief Compute tail effective sample size (ESS) at 5%/95% quantile indicators.
/// @param chains Row-major MCMC draws `[n_chains, n_draws, dim]`.
/// @param n_chains Number of independent chains.
/// @param n_draws Number of post-warmup draws per chain.
/// @param dim Parameter dimensionality.
/// @return Vector of length `dim` containing tail ESS estimates.
std::vector<double> ess_tail(const double *chains, int64_t n_chains,
                                    int64_t n_draws, int dim);

/// @}

}  // namespace infer
}  // namespace tvb
