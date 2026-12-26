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
#

"""
.. moduleauthor:: Bogdan Neacsa <bogdan.neacsa@codemart.ro>
"""

import numpy
from tvb.tests.library.base_testcase import BaseTestCase
from tvb.datatypes import graph, time_series, connectivity


class TestGraph(BaseTestCase):
    """
    Tests the defaults for `tvb.datatypes.graph` module.
    """

    def test_covariance(self):
        data = numpy.random.random((10, 10))
        ts = time_series.TimeSeries(data=data, title="test")
        dt = graph.Covariance(source=ts, array_data=data)

        assert dt.array_data.shape == (10, 10)

        summary = dt.summary_info()
        assert summary['Graph type'] == "Covariance"
        assert summary['Source'] == "test"

    def test_correlation_coefficients(self):
        data = numpy.random.random((13, 14))
        ts = time_series.TimeSeries(data=data, title="test-ts")
        dt = graph.CorrelationCoefficients(source=ts, array_data=data)

        assert dt.array_data.shape == (13, 14)

        summary = dt.summary_info()
        assert summary['Graph type'] == "CorrelationCoefficients"
        assert summary['Source'] == "test-ts"
        assert summary['Dimensions'] == dt.labels_ordering

        assert dt.labels_ordering == ("Node", "Node", "State Variable", "Mode")

    def test_connectivitymeasure(self):
        conn = connectivity.Connectivity()
        dt = graph.ConnectivityMeasure(connectivity=conn, array_data = numpy.array([]))
        assert dt.array_data is not None
        assert dt.connectivity is not None
        summary = dt.summary_info()
        assert summary['Graph type'] == 'ConnectivityMeasure'


def test_analyzers_graph_get_components_sizes_and_deletions():
    from tvb.analyzers.graph import (
        get_components_sizes,
        sequential_random_deletion,
        sequential_targeted_deletion,
    )

    # Isolated node 0 + triangle {1, 2, 3}: largest component is 3, not first component (1)
    A = numpy.array([
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 2.0, 0.5],
        [0.0, 2.0, 0.0, 1.0],
        [0.0, 0.5, 1.0, 0.0],
    ])
    assert get_components_sizes(A) == 3
    assert get_components_sizes(numpy.zeros((0, 0))) == 0

    conn = connectivity.Connectivity(
        weights=numpy.array([
            [0.0, 0.1, 0.0, 0.0],
            [0.1, 0.0, 1.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0, 0.0],
        ]),
        tract_lengths=numpy.ones((4, 4)) - numpy.eye(4),
        region_labels=numpy.array(["R0", "R1", "R2", "R3"]),
        centres=numpy.zeros((4, 3)),
    )
    conn.configure()

    _, _, _, lc_rand = sequential_random_deletion(conn, [0, 1], 4)
    numpy.testing.assert_array_equal(lc_rand, numpy.array([3.0, 2.0]))

    _, _, _, _, lc_targ = sequential_targeted_deletion(conn, 4)
    assert lc_targ.shape == (2, 3)
    assert numpy.all(lc_targ >= 1.0)


def test_analyzers_graph_betweenness_ignores_weight_values():
    from tvb.analyzers.graph import betweenness_bin, sequential_targeted_deletion

    # Path 0 - 1 - 2 - 3. Nodes 1 and 2 each sit on two of the shortest paths, counted in both directions.
    binary = numpy.zeros((4, 4))
    for i in range(3):
        binary[i, i + 1] = binary[i + 1, i] = 1.0
    weighted = 0.5 * binary
    expected = numpy.array([0.0, 4.0, 4.0, 0.0])

    numpy.testing.assert_allclose(betweenness_bin(binary), expected)
    numpy.testing.assert_allclose(betweenness_bin(weighted), expected)
    numpy.testing.assert_array_equal(weighted, 0.5 * binary)

    conn = connectivity.Connectivity(
        weights=weighted,
        tract_lengths=numpy.ones((4, 4)) - numpy.eye(4),
        region_labels=numpy.array(["R0", "R1", "R2", "R3"]),
        centres=numpy.zeros((4, 3)),
    )
    conn.configure()
    _, _, nbc, _, _ = sequential_targeted_deletion(conn, 4)
    numpy.testing.assert_allclose(nbc[:, 0], expected)

