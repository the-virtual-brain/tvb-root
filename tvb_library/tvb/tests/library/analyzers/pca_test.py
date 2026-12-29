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
Tests for the PCA analyzer, including regions whose signal never changes.
"""

import logging

import numpy
import pytest
from tvb.analyzers.pca import compute_pca
from tvb.datatypes import mode_decompositions
from tvb.datatypes.time_series import TimeSeries
from tvb.tests.library.base_testcase import BaseTestCase

# The mean of a constant signal is exact for 0.0 and 1.0, but has a rounding error for 0.1 and -1.3
FLAT_VALUES = (0.0, 1.0, 0.1, -1.3)


def _noise(n_variables=1):
    return numpy.random.default_rng(0).standard_normal((200, n_variables, 5, 1))


def _fractions(data):
    return compute_pca(TimeSeries(data=data, sample_period=1.0)).fractions[:, 0, 0]


@pytest.fixture
def tvb_log(caplog):
    """caplog, attached directly to the logger under test because TVB loggers do not propagate to the root."""
    mode_decompositions.log.addHandler(caplog.handler)
    yield caplog
    mode_decompositions.log.removeHandler(caplog.handler)


def _warnings(tvb_log):
    return [record.getMessage() for record in tvb_log.records if record.levelno == logging.WARNING]


class TestPCA(BaseTestCase):

    def test_fractions_match_correlation_eigenvalues(self, tvb_log):
        data = _noise()
        eigenvalues = numpy.linalg.eigvalsh(numpy.corrcoef(data[:, 0, :, 0], rowvar=False))[::-1]
        numpy.testing.assert_allclose(_fractions(data), eigenvalues / eigenvalues.sum())
        assert not _warnings(tvb_log)

    @pytest.mark.parametrize("value", FLAT_VALUES)
    def test_flat_region_explains_no_variance(self, value):
        data = _noise()
        data[:, 0, 2, 0] = value
        fractions = _fractions(data)

        without_flat = _fractions(numpy.delete(data, 2, axis=2))
        numpy.testing.assert_allclose(fractions[:4], without_flat)
        numpy.testing.assert_allclose(fractions[4], 0.0, atol=1e-12)

    def test_two_flat_regions(self):
        data = _noise()
        data[:, 0, 1, 0] = 0.1
        data[:, 0, 3, 0] = 0.3
        fractions = _fractions(data)

        without_flat = _fractions(numpy.delete(data, (1, 3), axis=2))
        numpy.testing.assert_allclose(fractions[:3], without_flat)
        numpy.testing.assert_allclose(fractions[3:], 0.0, atol=1e-12)

    @pytest.mark.parametrize("value", FLAT_VALUES)
    def test_all_regions_flat(self, value):
        numpy.testing.assert_array_equal(_fractions(numpy.full((200, 1, 5, 1), value)), 0.0)

    def test_tiny_signal_is_not_flat(self, tvb_log):
        data = _noise()
        expected = _fractions(data)
        data[:, 0, 2, 0] *= 1e-20
        numpy.testing.assert_allclose(_fractions(data), expected)
        assert not _warnings(tvb_log)

    @pytest.mark.parametrize("value", FLAT_VALUES)
    def test_flat_region_is_named_in_warning(self, value, tvb_log):
        data = _noise()
        data[:, 0, 2, 0] = value
        _fractions(data)
        assert any("[2]" in message for message in _warnings(tvb_log))

    @pytest.mark.parametrize("value", FLAT_VALUES)
    def test_norm_source_with_flat_region(self, value, tvb_log):
        # region 2 is flat in the second state variable only
        data = _noise(n_variables=2)
        result = compute_pca(TimeSeries(data=data.copy(), sample_period=1.0))
        data[:, 1, 2, 0] = value
        result.source = TimeSeries(data=data, sample_period=1.0)
        tvb_log.clear()

        result.compute_norm_source()
        result.compute_normalised_component_time_series()

        numpy.testing.assert_array_equal(result.norm_source[:, 1, 2, 0], 0.0)
        varying = data[:, 0]
        numpy.testing.assert_allclose(result.norm_source[:, 0],
                                      (varying - varying.mean(axis=0)) / varying.std(axis=0))
        assert numpy.isfinite(result.normalised_component_time_series).all()
        assert any("[2]" in message for message in _warnings(tvb_log))
