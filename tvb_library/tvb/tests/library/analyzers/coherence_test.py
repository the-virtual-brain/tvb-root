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
Tests for the node coherence and complex coherence analyzers.
"""

import numpy
from scipy import signal
from tvb.analyzers.node_coherence import calculate_cross_coherence
from tvb.analyzers.node_complex_coherence import calculate_complex_cross_coherence
from tvb.datatypes.time_series import TimeSeries
from tvb.tests.library.base_testcase import BaseTestCase


def _noise_time_series():
    data = numpy.random.default_rng(0).standard_normal((4096, 1, 3, 1))
    data[:, 0, 2, 0] += data[:, 0, 0, 0]
    time_series = TimeSeries(data=data, sample_period=1.0)
    time_series.configure()
    return time_series


class TestCoherence(BaseTestCase):

    def test_cross_coherence_matches_scipy(self):
        time_series = _noise_time_series()
        result = calculate_cross_coherence(time_series, nfft=256).array_data

        for i, j in ((0, 1), (0, 2), (1, 2)):
            _, expected = signal.coherence(time_series.data[:, 0, i, 0], time_series.data[:, 0, j, 0],
                                           window=numpy.hamming(256), noverlap=0, detrend=False)
            # DC and Nyquist are not part of the TVB result
            numpy.testing.assert_allclose(result[:, i, j, 0, 0], expected[1:-1])

    def test_complex_cross_coherence(self):
        time_series = _noise_time_series()
        result = calculate_complex_cross_coherence(time_series, 1000.0, 500.0, 250.0, "hanning",
                                                   True, False, 0, False, 1024.0, 1)

        # 4 epochs of 1000 points, each with 3 segments of 500 points
        data = time_series.data[:, 0, :, 0]
        ffts = numpy.array([numpy.fft.fft(data[epoch + seg:epoch + seg + 500] * numpy.hanning(500)[:, None], axis=0)
                            for epoch in range(0, 4000, 1000) for seg in range(0, 501, 250)])
        cross = numpy.einsum("sfi,sfj->ijf", ffts, ffts.conj())[:, :, :251] / len(ffts)
        power = numpy.einsum("iif->if", cross).real
        numpy.testing.assert_allclose(result.cross_spectrum, cross)
        numpy.testing.assert_allclose(result.array_data, cross / numpy.sqrt(power[:, None] * power[None, :]))

    def test_complex_cross_coherence_subtract_average(self):
        result = calculate_complex_cross_coherence(_noise_time_series(), 1000.0, 500.0, 250.0, "hanning",
                                                   True, True, 0, False, 1024.0, 1)
        magnitude = numpy.abs(result.array_data)
        assert magnitude.max() <= 1.0 + 1e-12
        numpy.testing.assert_allclose(numpy.einsum("iif->if", magnitude), 1.0)

    def test_complex_cross_coherence_subtract_average_single_epoch(self):
        time_series = _noise_time_series()
        # With only one epoch there is no average across epochs to subtract, so the flag has no effect
        for segment_length, average_segments in ((500.0, True), (500.0, False), (4096.0, True), (4096.0, False)):
            result, expected = [
                calculate_complex_cross_coherence(time_series, 0.0, segment_length, segment_length / 2, "hanning",
                                                  average_segments, subtract, 0, False, 1024.0, 1)
                for subtract in (True, False)]
            assert numpy.isfinite(result.array_data).all()
            numpy.testing.assert_allclose(result.cross_spectrum, expected.cross_spectrum)
            numpy.testing.assert_allclose(result.array_data, expected.array_data)
