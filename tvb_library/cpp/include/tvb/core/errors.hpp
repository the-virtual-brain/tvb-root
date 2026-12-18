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
// CITATION:
// When using The Virtual Brain for scientific publications, please cite it as
// explained here: https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

#pragma once

/// @file errors.hpp
/// @brief Structured C++17 exception hierarchy for freestanding TVB engines.
///        Zero Python / nanobind dependencies.

#include <stdexcept>
#include <string>

namespace tvb {

/// @addtogroup tvb_core
/// @{

/// @brief Base runtime exception for all freestanding TVB C++ SDK errors.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// @brief Exception thrown when an operation observes cooperative cancellation.
class CancelledError : public Error {
 public:
  using Error::Error;
};

/// @brief Exception thrown when a network, IR graph, or specification is invalid.
class InvalidGraphError : public Error {
 public:
  using Error::Error;
};

/// @brief Exception thrown when numerical integration or inference diverges (NaN/Inf).
class DivergenceError : public Error {
 public:
  using Error::Error;
};

/// @}

}  // namespace tvb
