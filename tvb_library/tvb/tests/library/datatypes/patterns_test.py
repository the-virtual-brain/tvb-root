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
import pytest

from tvb.datatypes.equations import DoubleGaussian, Gaussian, DiscreteEquation
from tvb.datatypes.volumes import Volume
from tvb.tests.library.base_testcase import BaseTestCase
from tvb.datatypes import patterns, equations, connectivity, surfaces


class TestPatterns(BaseTestCase):
    """
    Tests the defaults for `tvb.datatypes.patterns` module.
    """

    def test_spatialpattern(self):
        dt = patterns.SpatialPattern()
        dt.spatial = DoubleGaussian()
        dt.configure_space(numpy.arange(100).reshape((10, 10)))
        dt.configure()
        summary = dt.summary_info()
        assert summary['Type'] == 'SpatialPattern'
        assert dt.space.shape == (10, 10)
        assert isinstance(dt.spatial, DoubleGaussian)
        assert dt.spatial_pattern.shape, (10, 1)

    def test_spatiotemporalpattern(self):
        dt = patterns.SpatioTemporalPattern()
        dt.spatial = DoubleGaussian()
        dt.temporal = Gaussian()
        dt.configure_space(numpy.arange(100).reshape((10, 10)))
        dt.configure()
        summary = dt.summary_info()
        assert summary['Type'] == 'SpatioTemporalPattern'
        assert dt.space.shape == (10, 10)
        assert isinstance(dt.spatial, DoubleGaussian)
        assert dt.spatial_pattern.shape == (10, 1)
        assert isinstance(dt.temporal, Gaussian)
        assert dt.temporal_pattern is None
        assert dt.time is None

    def test_stimuliregion(self):
        pytest.importorskip("tvb_data")
        conn = connectivity.Connectivity.from_file()
        conn.configure()
        dt = patterns.StimuliRegion()
        dt.connectivity = conn
        dt.spatial = DiscreteEquation()
        dt.temporal = Gaussian()
        dt.weight = numpy.array([0 for _ in range(conn.number_of_regions)])
        dt.configure_space()
        assert dt.summary_info()['Type'] == 'StimuliRegion'
        assert dt.connectivity is not None
        assert dt.space.shape == (76, 1)
        assert dt.spatial_pattern.shape == (76, 1)
        assert isinstance(dt.temporal, Gaussian)
        assert dt.temporal_pattern is None
        assert dt.time is None

    def test_stimulisurface(self):
        pytest.importorskip("tvb_data")
        srf = surfaces.CorticalSurface.from_file()
        srf.configure()
        dt = patterns.StimuliSurface()
        dt.surface = srf
        dt.spatial = DoubleGaussian()
        dt.temporal = Gaussian()
        dt.focal_points_triangles = numpy.array([0, 1, 2])
        dt.configure()
        dt.configure_space()
        summary = dt.summary_info()
        assert summary['Type'] == "StimuliSurface"
        assert dt.space.shape == (16384, 3)
        assert isinstance(dt.spatial, DoubleGaussian)
        assert dt.spatial_pattern.shape == (16384, 1)
        assert dt.surface is not None
        assert isinstance(dt.temporal, Gaussian)
        assert dt.temporal_pattern is None
        assert dt.time is None

    def test_spatialpatternvolume(self):
        dt = patterns.SpatialPatternVolume(spatial=Gaussian(),
                                           volume=Volume(origin=numpy.array([]), voxel_size=numpy.array([])),
                                           focal_points_volume=numpy.array([1]))
        assert dt.space is None
        assert dt.spatial is not None
        assert dt.spatial_pattern is None
        assert dt.volume is not None
        assert dt.focal_points_volume is not None

    def test_spatiotemporalpattern_call_indexing_shapes_and_values(self):
        st = patterns.SpatioTemporalPattern(
            spatial=equations.Gaussian(),
            temporal=equations.Gaussian(),
        )
        st.configure_space(numpy.arange(10, dtype=float).reshape(5, 2))
        st.configure_time(numpy.arange(4, dtype=float))
        full = st()
        assert full.shape == (5, 4)

        # Sequence / slice / mask spatial_indices with temporal_indices=None -> (M, T)
        for s_idx in ([0, 2], slice(1, 4), numpy.array([True, False, True, False, False])):
            expected = full[s_idx, :]
            got = st(spatial_indices=s_idx)
            assert got.shape == expected.shape
            numpy.testing.assert_allclose(got, expected)

        # Sequence spatial_indices + temporal_indices -> (M, K) submatrix even when M == K or M != K
        for s_idx, t_idx in (([1, 2], [0, 3]), ([0, 2, 4], [1, 3]), (slice(1, 4), slice(0, 2))):
            expected = full[numpy.ix_(s_idx, t_idx)] if not isinstance(s_idx, slice) else full[s_idx, t_idx]
            got = st(temporal_indices=t_idx, spatial_indices=s_idx)
            assert got.shape == expected.shape
            numpy.testing.assert_allclose(got, expected)

        # Scalar indices remain backward compatible: (N, 1), (1, T), and 0-d scalar
        assert st(temporal_indices=1).shape == (5, 1)
        numpy.testing.assert_allclose(st(temporal_indices=1), full[:, 1:2])
        assert st(spatial_indices=2).shape == (1, 4)
        numpy.testing.assert_allclose(st(spatial_indices=2), full[2:3, :])
        val = st(temporal_indices=1, spatial_indices=2)
        assert numpy.ndim(val) == 0
        numpy.testing.assert_allclose(val, full[2, 1])

        # Mixed scalar + sequence indices keep the 2D shape of the singleton axis
        got_ts = st(temporal_indices=1, spatial_indices=[0, 2])
        assert got_ts.shape == (2, 1)
        numpy.testing.assert_allclose(got_ts, full[[0, 2], 1:2])
        got_st = st(temporal_indices=[1, 3], spatial_indices=2)
        assert got_st.shape == (1, 2)
        numpy.testing.assert_allclose(got_st, full[2:3, [1, 3]])

        # Edge case N_time == 1 with spatial_indices sequence must return (M, 1), not (1, M)
        st1 = patterns.SpatioTemporalPattern(
            spatial=equations.Gaussian(),
            temporal=equations.Gaussian(),
        )
        st1.configure_space(numpy.arange(10, dtype=float).reshape(5, 2))
        st1.configure_time(numpy.array([0.0]))
        got_t1 = st1(spatial_indices=[0, 2, 4])
        assert got_t1.shape == (3, 1)
        numpy.testing.assert_allclose(got_t1, st1()[[0, 2, 4], :])

