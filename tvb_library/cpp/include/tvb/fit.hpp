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

#pragma once

/// @file fit.hpp
/// @brief Curated umbrella header for `tvb::fit` (Tier 4).

/// @defgroup tvb_fit Adjoint Sensitivity, Optimizers & Stan (tvb::fit)
/// @brief Binomial-Revolve AdjointRunner, AdamW, priors/bijectors, Pathfinder, NUTS, and Laplace.

#include "sim.hpp"
#include "fit/tvb_adjoint.hpp"
#include "fit/tvb_features_ad.hpp"
#include "fit/tvb_fit_posterior.hpp"
#include "fit/tvb_fit_targets.hpp"
#include "fit/tvb_mcmc_diagnostics.hpp"
#include "fit/tvb_optim.hpp"
#include "fit/tvb_priors.hpp"
#include "fit/tvb_shooting_posterior.hpp"
#include "fit/tvb_stan_laplace.hpp"
#include "fit/tvb_stan_model.hpp"
#include "fit/tvb_stan_nuts.hpp"
#include "fit/tvb_stan_pathfinder.hpp"
