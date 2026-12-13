# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""First-class headless single-node bifurcation and continuation analysis for TVB models."""

from __future__ import annotations

from tvb.simulator.bifurcation._ext import HAS_CPP
from tvb.simulator.bifurcation.api import (
    continue_codim2,
    continue_custom,
    continue_equilibria,
    continue_limit_cycles,
    find_equilibria,
)
from tvb.simulator.bifurcation.plot import plot_diagram
from tvb.simulator.bifurcation.prc import PhaseResponseCurve, compute_prc
from tvb.simulator.bifurcation.tikz import export_diagram_tikz
from tvb.simulator.bifurcation.types import (
    BifurcationBranch,
    BifurcationDiagram,
    Equilibrium,
    SpecialPoint,
)

__all__ = [
    "HAS_CPP",
    "Equilibrium",
    "SpecialPoint",
    "BifurcationBranch",
    "BifurcationDiagram",
    "PhaseResponseCurve",
    "find_equilibria",
    "continue_equilibria",
    "continue_limit_cycles",
    "continue_codim2",
    "continue_custom",
    "compute_prc",
    "plot_diagram",
    "export_diagram_tikz",
]
