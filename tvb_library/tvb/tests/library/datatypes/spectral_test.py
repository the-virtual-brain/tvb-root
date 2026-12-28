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
Created on Mar 20, 2013

.. moduleauthor:: Bogdan Neacsa <bogdan.neacsa@codemart.ro>
"""

import numpy
from tvb.datatypes.spectral import WindowingFunctionsEnum
from tvb.tests.library.base_testcase import BaseTestCase
from tvb.datatypes import spectral, time_series


class TestSpectral(BaseTestCase):
    """
    Tests the defaults for `tvb.datatypes.spectral` module.
    """

    def test_fourierspectrum(self):
        data = numpy.random.random((10, 10))
        ts = time_series.TimeSeries(data=data, title='meh')
        dt = spectral.FourierSpectrum(source=ts,
                                      segment_length=100, array_data=numpy.array([]),
                                      windowing_function=WindowingFunctionsEnum.HAMMING)
        summary_info = dt.summary_info()
        assert summary_info['Frequency step'] == 0.01
        assert summary_info['Maximum frequency'] == 0.5
        assert summary_info['Segment length'] == 100
        assert summary_info['Windowing function'] is not None
        assert summary_info['Source'] == 'meh'
        assert summary_info['Spectral type'] == 'FourierSpectrum'
        assert dt.normalised_average_power is None
        assert dt.segment_length == 100.0
        assert dt.array_data is not None
        assert dt.source is not None
        assert dt.windowing_function is not None

    def test_waveletcoefficients(self):
        data = numpy.random.random((10, 10))
        ts = time_series.TimeSeries(data=data)
        dt = spectral.WaveletCoefficients(source=ts,
                                          mother='morlet',
                                          sample_period=7.8125,
                                          frequencies=numpy.array([0.008, 0.028, 0.048, 0.068]),
                                          normalisation="energy",
                                          q_ratio=5.0,
                                          array_data=numpy.random.random((10, 10)), )
        # dt.configure()
        summary_info = dt.summary_info()
        assert summary_info['Maximum frequency'] == 0.068
        assert summary_info['Minimum frequency'] == 0.008
        assert summary_info['Normalisation'], 'energy'
        assert summary_info['Number of scales'] == 4
        assert summary_info['Q-ratio'] == 5.0
        assert summary_info['Sample period'] == 7.8125
        assert summary_info['Spectral type'] == 'WaveletCoefficients'
        assert summary_info['Wavelet type'] == 'morlet'
        assert dt.q_ratio == 5.0
        assert dt.sample_period == 7.8125
        assert dt.array_data.shape == (10, 10)
        assert dt.source is not None

    def test_coherencespectrum(self):
        data = numpy.random.random((10, 10))
        ts = time_series.TimeSeries(data=data, title='meh')
        dt = spectral.CoherenceSpectrum(source=ts,
                                        nfft=4,
                                        array_data=numpy.random.random((10, 10)),
                                        frequency=numpy.random.random((10,)))
        summary_info = dt.summary_info()
        assert summary_info['Number of frequencies'] == 10
        assert summary_info['Spectral type'] == 'CoherenceSpectrum'
        assert summary_info['FFT length (time-points)'] == 4
        assert summary_info['Source'] == 'meh'
        assert dt.nfft == 4
        assert dt.array_data.shape == (10, 10)
        assert dt.source is not None

    def test_complexcoherence(self):
        data = numpy.random.random((10, 10))
        ts = time_series.TimeSeries(data=data, title='meh')
        dt = spectral.ComplexCoherenceSpectrum(source=ts,
                                               windowing_function=str(''),
                                               array_data=numpy.random.random((10, 10)),
                                               cross_spectrum=numpy.random.random((10, 10)),
                                               epoch_length=10,
                                               segment_length=5)
        summary_info = dt.summary_info()
        assert summary_info['Frequency step'] == 0.2
        assert summary_info['Maximum frequency'] == 0.5
        assert summary_info['Source'] == 'meh'
        assert summary_info['Spectral type'] == 'ComplexCoherenceSpectrum'
        assert dt.epoch_length == 10
        assert dt.segment_length == 5
        assert dt.array_data.shape, (10 == 10)
        assert dt.source is not None
        assert dt.windowing_function is not None


def test_analyzers_calculate_cross_coherence_averages_before_normalizing():
    """calculate_cross_coherence must average cross- and auto-spectra across windows before normalizing."""
    from scipy.signal import coherence as sp_coherence
    from tvb.analyzers.node_coherence import calculate_cross_coherence, _hamming

    rng = numpy.random.default_rng(0)
    nt, nfft = 4096, 256
    t = numpy.arange(nt) / 1000.0
    data = numpy.zeros((nt, 1, 3, 1))
    data[:, 0, 0, 0] = numpy.sin(2.0 * numpy.pi * 50.0 * t) + 0.5 * rng.standard_normal(nt)
    data[:, 0, 1, 0] = numpy.sin(2.0 * numpy.pi * 50.0 * t + 0.7) + 0.5 * rng.standard_normal(nt)
    data[:, 0, 2, 0] = rng.standard_normal(nt)

    ts = time_series.TimeSeries(data=data, sample_period=1.0, sample_period_unit="ms")
    spec = calculate_cross_coherence(ts, nfft=nfft)

    for i, j in [(0, 1), (0, 2)]:
        tvb_c = spec.array_data[:, i, j, 0, 0]
        _, sp_c = sp_coherence(
            data[:, 0, i, 0],
            data[:, 0, j, 0],
            fs=ts.sample_rate,
            window=_hamming(nfft),
            nperseg=nfft,
            noverlap=0,
            detrend=False,
        )
        numpy.testing.assert_allclose(tvb_c, sp_c[1:-1], rtol=1e-10, atol=1e-12)


def test_analyzers_calculate_complex_cross_coherence_matches_reference():
    """calculate_complex_cross_coherence must compute outer-product cross-spectra, epoch-mean subtraction, and normalized coherence."""
    from scipy import signal as sp_signal
    from tvb.analyzers.node_complex_coherence import calculate_complex_cross_coherence

    rng = numpy.random.default_rng(7)
    nt = 120
    t = numpy.arange(nt)
    data = numpy.zeros((nt, 1, 3, 1))
    # Unequal channel amplitudes (100x scale difference) expose non-outer-product normalization bugs
    data[:, 0, 0, 0] = 100.0 * (numpy.sin(2.0 * numpy.pi * 0.1 * t) + 0.3 * rng.standard_normal(nt))
    data[:, 0, 1, 0] = numpy.sin(2.0 * numpy.pi * 0.1 * t + 0.5) + 0.3 * rng.standard_normal(nt)
    data[:, 0, 2, 0] = 0.5 * rng.standard_normal(nt)

    ts = time_series.TimeSeries(data=data, sample_period=1.0)
    spec = calculate_complex_cross_coherence(
        ts,
        epoch_length=60.0,
        segment_length=20.0,
        segment_shift=10.0,
        window_function="hanning",
        average_segments=True,
        subtract_epoch_average=True,
        zeropad=0,
        detrend_ts=True,
        max_freq=11.0,
        npat=1,
    )

    # Independent reference computation matching Guido Nolte's data2cs_event.m
    win = numpy.hanning(20)[:, None]
    nfreq = 11
    cs_ref = numpy.zeros((3, 3, nfreq), dtype=numpy.complex128)
    av_ref = numpy.zeros((3, nfreq), dtype=numpy.complex128)
    ts_2d = data[:, 0, :, 0]
    for j in range(2):
        epoch = ts_2d[j * 60:(j + 1) * 60, :]
        for i in range(5):
            seg = sp_signal.detrend(epoch[i * 10:i * 10 + 20, :], axis=0)
            fft_seg = numpy.fft.fft(seg * win, axis=0)
            for f in range(nfreq):
                x = fft_seg[f, :]
                cs_ref[:, :, f] += numpy.outer(x, x.conj())
                av_ref[:, f] += x
    cs_ref /= 10.0
    av_ref /= 10.0
    for f in range(nfreq):
        cs_ref[:, :, f] -= numpy.outer(av_ref[:, f], av_ref[:, f].conj())
    coh_ref = numpy.zeros_like(cs_ref)
    for f in range(nfreq):
        diag = cs_ref[:, :, f].diagonal().real
        coh_ref[:, :, f] = cs_ref[:, :, f] / numpy.sqrt(numpy.outer(diag, diag))

    assert spec.cross_spectrum.shape == (3, 3, nfreq)
    assert spec.array_data.shape == (3, 3, nfreq)
    numpy.testing.assert_allclose(spec.cross_spectrum, cs_ref, rtol=1e-12, atol=1e-12)
    numpy.testing.assert_allclose(spec.array_data, coh_ref, rtol=1e-12, atol=1e-12)
    assert numpy.all(numpy.abs(spec.array_data) <= 1.0 + 1e-12)
    for f in range(nfreq):
        numpy.testing.assert_allclose(spec.array_data[:, :, f], spec.array_data[:, :, f].conj().T, atol=1e-12)

    # Also verify non-averaged segments (4D output) and single-channel TimeSeries
    spec_4d = calculate_complex_cross_coherence(
        ts,
        epoch_length=60.0,
        segment_length=20.0,
        segment_shift=10.0,
        window_function="hanning",
        average_segments=False,
        subtract_epoch_average=True,
        zeropad=0,
        detrend_ts=True,
        max_freq=11.0,
        npat=1,
    )
    assert spec_4d.cross_spectrum.shape == (3, 3, nfreq, 5)
    assert spec_4d.array_data.shape == (3, 3, nfreq, 5)
    assert numpy.all(numpy.abs(spec_4d.array_data) <= 1.0 + 1e-12)

    ts_1ch = time_series.TimeSeries(data=data[:, :, :1, :], sample_period=1.0)
    spec_1ch = calculate_complex_cross_coherence(
        ts_1ch,
        epoch_length=60.0,
        segment_length=20.0,
        segment_shift=10.0,
        window_function="hanning",
        average_segments=True,
        subtract_epoch_average=True,
        zeropad=0,
        detrend_ts=True,
        max_freq=11.0,
        npat=1,
    )
    assert spec_1ch.array_data.shape == (1, 1, nfreq)
    numpy.testing.assert_allclose(spec_1ch.array_data[0, 0], 1.0 + 0.0j, atol=1e-12)


def test_analyzers_fft_non_multiple_segment_length_and_odd_nfft_frequency():
    import pytest
    from tvb.analyzers.fft import compute_fast_fourier_transform

    # Case 1: nseg > 1 with segment_length not an integer multiple of sample_period
    dt = 0.3
    t = numpy.arange(10) * dt
    f0 = 1.0 / (4 * dt)  # exact bin-1 frequency of the 4-sample DFT (0.833333... Hz)
    data = numpy.sin(2.0 * numpy.pi * f0 * t)[:, None, None, None]
    ts = time_series.TimeSeries(data=data, sample_period=dt)

    spec = compute_fast_fourier_transform(
        ts, segment_length=1.0, window_function=None, detrend=False
    )
    assert spec.segment_length == pytest.approx(4 * dt, rel=1e-12)
    assert spec.freq_step == pytest.approx(f0, rel=1e-12)
    assert spec.frequency.shape == (spec.array_data.shape[0],)
    assert spec.frequency[-1] <= spec.max_freq + 1e-12
    peak_bin = int(numpy.argmax(spec.average_power[:, 0, 0, 0]))
    assert spec.frequency[peak_bin] == pytest.approx(f0, rel=1e-12)

    # Case 2: odd segment sample count (seg_tpts=501) must match array_data.shape[0] == 250
    dt_odd = 0.001
    t_odd = numpy.arange(1500) * dt_odd
    f_odd = 20.0 / (501 * dt_odd)
    data_odd = numpy.sin(2.0 * numpy.pi * f_odd * t_odd)[:, None, None, None]
    ts_odd = time_series.TimeSeries(data=data_odd, sample_period=dt_odd)
    spec_odd = compute_fast_fourier_transform(
        ts_odd, segment_length=0.5004, window_function=None, detrend=False
    )
    assert spec_odd.segment_length == pytest.approx(501 * dt_odd, rel=1e-12)
    assert spec_odd.frequency.shape == (spec_odd.array_data.shape[0],)
    assert spec_odd.frequency[-1] <= spec_odd.max_freq + 1e-12
    peak_bin_odd = int(numpy.argmax(spec_odd.average_power[:, 0, 0, 0]))
    assert spec_odd.frequency[peak_bin_odd] == pytest.approx(f_odd, rel=1e-12)


def test_analyzers_coherence_mlab_multimode_multisvar():
    import matplotlib.mlab as mlab
    from matplotlib.pylab import detrend_linear
    from tvb.analyzers.node_coherence import coherence_mlab

    rng = numpy.random.default_rng(123)
    nt, nsvar, nnode, nmode, nfft = 2048, 2, 2, 2, 256
    t = numpy.arange(nt) / 1000.0
    data = 0.2 * rng.standard_normal((nt, nsvar, nnode, nmode))
    # Inject distinct coherent signals in (var=0, mode=0) vs (var=1, mode=1)
    sig0 = numpy.sin(2.0 * numpy.pi * 40.0 * t)
    sig1 = numpy.sin(2.0 * numpy.pi * 90.0 * t)
    data[:, 0, 0, 0] += sig0
    data[:, 0, 1, 0] += sig0
    data[:, 1, 0, 1] += sig1
    data[:, 1, 1, 1] += sig1
    data_orig = data.copy()

    coh, freq = coherence_mlab(data, sample_rate=1000.0, nfft=nfft)

    assert coh.shape == (nfft // 2 + 1, nnode, nnode, nsvar, nmode)
    assert freq.shape == (nfft // 2 + 1,)
    assert numpy.all(numpy.isfinite(coh))
    assert numpy.all((coh >= -1e-12) & (coh <= 1.0 + 1e-12))
    for var in range(nsvar):
        for mode in range(nmode):
            for node in range(nnode):
                numpy.testing.assert_allclose(coh[:, node, node, var, mode], 1.0, atol=1e-12)
            x0 = data_orig[:, var, 0, mode] - data_orig[:, var, 0, mode].mean()
            x1 = data_orig[:, var, 1, mode] - data_orig[:, var, 1, mode].mean()
            ref_cxy, ref_freq = mlab.cohere(
                x0, x1, NFFT=nfft, Fs=1000.0, detrend=detrend_linear, window=mlab.window_none
            )
            numpy.testing.assert_allclose(coh[1:, 0, 1, var, mode], ref_cxy[1:], rtol=1e-12, atol=1e-12)
            numpy.testing.assert_allclose(freq, ref_freq, rtol=1e-12, atol=1e-12)
    # Cross-coherence in (var=1, mode=1) peaks near 90 Hz, distinct from (var=0, mode=0) peak near 40 Hz
    bin_40 = int(numpy.argmin(numpy.abs(freq - 40.0)))
    bin_90 = int(numpy.argmin(numpy.abs(freq - 90.0)))
    assert coh[bin_40, 0, 1, 0, 0] > 0.9
    assert coh[bin_90, 0, 1, 1, 1] > 0.9
    assert coh[bin_90, 0, 1, 0, 0] < 0.7
    numpy.testing.assert_array_equal(data, data_orig)


def test_complex_coherence_frequency_property():
    """ComplexCoherenceSpectrum.frequency must have one value per bin, with a 10 Hz rhythm at 10 Hz."""
    from tvb.analyzers.node_complex_coherence import calculate_complex_cross_coherence

    period = 1000.0 / 256  # ms
    rhythm = numpy.sin(2.0 * numpy.pi * 0.010 * period * numpy.arange(1024))
    ts = time_series.TimeSeries(data=rhythm.reshape((-1, 1, 1, 1)), sample_period=period)
    for max_freq, last in ((1024.0, 0.128), (32.0, 0.062)):
        spec = calculate_complex_cross_coherence(ts, 1000.0, 500.0, 250.0, "hanning",
                                                 True, False, 0, False, max_freq, 1)
        power = spec.cross_spectrum[0, 0].real
        assert spec.frequency.shape == power.shape
        numpy.testing.assert_allclose(spec.frequency[[0, power.argmax(), -1]], [0.0, 0.010, last])


def test_wavelet_coefficients_frequency_property():
    """WaveletCoefficients.frequency must work when frequencies is an NArray."""
    from tvb.analyzers.wavelet import compute_continuous_wavelet_transform
    from tvb.basic.neotraits.api import Range

    rng = numpy.random.default_rng(7)
    ts = time_series.TimeSeries(data=rng.standard_normal((64, 1, 2, 1)), sample_period=1.0)
    freq_range = Range(lo=0.008, hi=0.06, step=0.004)
    wc = compute_continuous_wavelet_transform(ts, freq_range, 1.0, 5.0, "energy", "morlet")
    freq = wc.frequency
    assert isinstance(freq, numpy.ndarray)
    assert freq.shape == (wc.array_data.shape[0],)
    numpy.testing.assert_allclose(freq, wc.frequencies, rtol=1e-12, atol=1e-12)
    numpy.testing.assert_allclose(freq, numpy.asarray(list(freq_range.to_array())), rtol=1e-12, atol=1e-12)

    direct = spectral.WaveletCoefficients(
        source=ts,
        mother="morlet",
        sample_period=1.0,
        frequencies=numpy.array([0.01, 0.02, 0.04]),
        normalisation="energy",
        q_ratio=5.0,
        array_data=numpy.zeros((3, 64, 1, 2, 1), dtype=numpy.complex128),
    )
    numpy.testing.assert_allclose(direct.frequency, numpy.array([0.01, 0.02, 0.04]))

