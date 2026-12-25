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
# This program is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software Foundation,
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
"""
Tests for the graph analyses.
"""

import networkx
import numpy

from tvb.analyzers.graph import efficiency_bin

PATH = numpy.array([[0, 1, 0, 0],
                    [1, 0, 1, 0],
                    [0, 1, 0, 1],
                    [0, 0, 1, 0]], dtype=float)


def test_global_efficiency_matches_networkx():
    expected = networkx.global_efficiency(networkx.from_numpy_array(PATH))
    assert numpy.isclose(efficiency_bin(PATH), expected)


def test_self_connections_do_not_change_efficiency():
    with_self = PATH.copy()
    numpy.fill_diagonal(with_self, 1.0)
    assert numpy.isclose(efficiency_bin(with_self), efficiency_bin(PATH))
    # a complete graph with self-connections still has efficiency 1
    assert numpy.isclose(efficiency_bin(numpy.ones((4, 4))), 1.0)


def test_local_efficiency_ignores_self_connections():
    with_self = PATH.copy()
    numpy.fill_diagonal(with_self, 1.0)
    # no neighbors of any node in a path graph are connected to each other
    numpy.testing.assert_allclose(efficiency_bin(with_self, True).ravel(), 0.0)
    numpy.testing.assert_allclose(efficiency_bin(PATH, True).ravel(), 0.0)
