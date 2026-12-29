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
from tvb.datatypes.sensors import SensorsEEG, SensorsMEG
from tvb.tests.library.base_testcase import BaseTestCase
from tvb.datatypes import time_series


class TestTimeseries(BaseTestCase):
    """
    Tests the defaults for `tvb.datatypes.time_series` module.
    """

    def test_timeseries(self):
        data = numpy.random.random((10, 10))
        dt = time_series.TimeSeries(data=data, title='meh if it counts')
        summary_info = dt.summary_info()
        assert summary_info['Dimensions'] == ('Time', 'State Variable', 'Space', 'Mode')
        assert summary_info['Length'] == 10.0
        assert summary_info['Sample period'] == 1.0
        assert summary_info['Time units'] == 'ms'
        assert summary_info['Time-series name'] == 'meh if it counts'
        assert summary_info['Time-series type'] == 'TimeSeries'
        assert dt.data.shape == (10, 10)
        assert dt.sample_period == 1.0
        assert dt.sample_rate == 1000
        assert dt.start_time == 0.0
        assert dt.time is None

    def test_timeserieseeg(self):
        data = numpy.random.random((10, 10))
        dt = time_series.TimeSeriesEEG(data=data, sensors=SensorsEEG())
        assert dt.data.shape == (10, 10)
        assert ("Time", "SV", "EEG Sensor", "Mode") == dt.labels_ordering
        assert dt.sample_period == 1.0
        assert dt.sample_rate == 1000
        assert dt.sensors is not None
        assert dt.start_time == 0.0
        assert dt.time is None

    def test_timeseriesmeg(self):
        data = numpy.random.random((10, 10))
        dt = time_series.TimeSeriesMEG(data=data, sensors=SensorsMEG(orientations=numpy.array([])))
        assert dt.data.shape == (10, 10)
        assert ("Time", "SV", "MEG Sensor", "Mode") == dt.labels_ordering
        assert dt.sample_period == 1.0
        assert dt.sample_rate == 1000
        assert dt.sensors is not None
        assert dt.start_time == 0.0
        assert dt.time is None

    def test_timeseriesregion(self):
        data = numpy.random.random((10, 10))
        dt = time_series.TimeSeriesRegion(data=data)
        assert dt.data.shape == (10, 10)
        assert dt.labels_ordering == ('Time', 'State Variable', 'Region', 'Mode')
        assert dt.sample_period == 1.0
        assert dt.sample_rate == 1000
        assert dt.start_time == 0.0
        assert dt.time is None

    def test_timeseriessurface(self):
        data = numpy.random.random((10, 10))
        dt = time_series.TimeSeriesSurface(data=data)
        assert dt.data.shape == (10, 10)
        assert dt.labels_ordering == ('Time', 'State Variable', 'Vertex', 'Mode')
        assert dt.sample_period == 1.0
        assert dt.sample_rate == 1000
        assert dt.start_time == 0.0
        assert dt.time is None

    def test_timeseriesvolume(self):
        data = numpy.random.random((10, 10))
        dt = time_series.TimeSeriesVolume(data=data)
        assert dt.data.shape == (10, 10)
        assert dt.labels_ordering == ('Time', 'X', 'Y', 'Z')
        assert dt.sample_period == 1.0
        assert dt.sample_rate == 1000
        assert dt.start_time == 0.0
        assert dt.time is None

    def test_get_subspace_by_index_and_labels_validate_space_axis(self):
        import pytest

        data = numpy.arange(10 * 1 * 5 * 1, dtype=numpy.float64).reshape((10, 1, 5, 1))
        ts = time_series.TimeSeries(
            data=data,
            sample_period=1.0,
            labels_dimensions={
                "State Variable": ["V"],
                "Space": ["r0", "r1", "r2", "r3", "r4"],
            },
        )
        ts.configure()

        sub = ts.get_subspace_by_index([2, 4])
        assert sub.data.shape == (10, 1, 2, 1)
        numpy.testing.assert_array_equal(sub.data, data[:, :, [2, 4], :])
        assert list(sub.space_labels) == ["r2", "r4"]

        sub_lbl = ts.get_subspace_by_labels(["r3"])
        assert sub_lbl.data.shape == (10, 1, 1, 1)
        numpy.testing.assert_array_equal(sub_lbl.data, data[:, :, [3], :])

        with pytest.raises(IndexError):
            ts.get_subspace_by_index([5])
        with pytest.raises(IndexError):
            ts.get_subspace_by_index([-1])

    def test_datatypes_timeseries_get_subspace_by_index_without_space_labels(self):
        data = numpy.arange(10 * 2 * 5 * 1, dtype=numpy.float64).reshape((10, 2, 5, 1))
        t = numpy.arange(10, dtype=numpy.float64)

        ts_default = time_series.TimeSeries(data=data, time=t, sample_period=1.0)
        ts_default.configure()
        sub_default = ts_default.get_subspace_by_index([0, 3])
        assert sub_default.data.shape == (10, 2, 2, 1)
        numpy.testing.assert_array_equal(sub_default.data, data[:, :, [0, 3], :])
        numpy.testing.assert_array_equal(sub_default.time, t)
        assert sub_default.space_labels.size == 0

        ts_sv_only = time_series.TimeSeries(
            data=data,
            sample_period=1.0,
            labels_dimensions={"State Variable": ["V", "W"]},
        )
        ts_sv_only.configure()
        sub_sv = ts_sv_only.get_subspace_by_index([1, 4])
        numpy.testing.assert_array_equal(sub_sv.data, data[:, :, [1, 4], :])
        assert list(sub_sv.variables_labels) == ["V", "W"]
        assert sub_sv.space_labels.size == 0

        ts_empty_space = time_series.TimeSeries(
            data=data,
            sample_period=1.0,
            labels_dimensions={"Space": []},
        )
        ts_empty_space.configure()
        sub_empty = ts_empty_space.get_subspace_by_index([2])
        numpy.testing.assert_array_equal(sub_empty.data, data[:, :, [2], :])
        assert sub_empty.space_labels.size == 0

    def test_analyzers_balloon_abs_diff_time_vector(self):
        from tvb.analyzers.fmri_balloon import BalloonModel, NeuralInputTransformations

        t_ms = numpy.arange(10.0)
        data = numpy.linspace(0.0, 1.0, 10)[:, None, None, None]
        ts = time_series.TimeSeries(
            data=data,
            time=t_ms,
            sample_period=1.0,
            sample_period_unit="ms",
        )
        ts.configure()

        bold_none = BalloonModel(
            time_series=ts,
            neural_input_transformation=NeuralInputTransformations.NONE,
        ).evaluate()
        bold_diff = BalloonModel(
            time_series=ts,
            neural_input_transformation=NeuralInputTransformations.ABS_DIFF,
        ).evaluate()

        assert bold_diff.data.shape[0] == ts.data.shape[0] - 1
        assert bold_diff.time.shape == (ts.data.shape[0] - 1,)
        numpy.testing.assert_allclose(bold_diff.time, bold_none.time[1:], rtol=1e-12, atol=1e-12)
        assert numpy.all(numpy.diff(bold_diff.time) > 0)

    def test_analyzers_info_sampen_template_alignment(self):
        from tvb.analyzers.info import sampen

        # Constant and strictly periodic signals must satisfy c2 == c1 -> p == 1.0, SampEn == 0.0
        e_c, p_c, c2_c, c1_c = sampen(numpy.zeros(5), m=2, r=0.1, qse=False, info=True)
        assert (int(c2_c), int(c1_c)) == (3, 3)
        assert numpy.isclose(p_c, 1.0)
        assert numpy.isclose(e_c, 0.0, atol=1e-12)

        y_alt = numpy.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
        e_a, p_a, c2_a, c1_a = sampen(y_alt, m=2, r=0.1, qse=False, info=True)
        assert (int(c2_a), int(c1_a)) == (2, 2)
        assert numpy.isclose(p_a, 1.0)
        assert numpy.isclose(e_a, 0.0, atol=1e-12)

        # General non-periodic oracle: verify exact N - m template counts against Richman & Moorman (2000)
        y = numpy.array([0.0, 0.05, 0.5, 0.0, 0.05, 0.9, 0.0, 0.05, 0.5])
        m, r = 2, 0.1
        n_tpl = len(y) - m
        ref_c1 = sum(
            1
            for i in range(n_tpl)
            for j in range(i + 1, n_tpl)
            if numpy.max(numpy.abs(y[i : i + m] - y[j : j + m])) < r
        )
        ref_c2 = sum(
            1
            for i in range(n_tpl)
            for j in range(i + 1, n_tpl)
            if numpy.max(numpy.abs(y[i : i + m + 1] - y[j : j + m + 1])) < r
        )
        e_g, p_g, c2_g, c1_g = sampen(y, m=m, r=r, qse=False, info=True)
        assert (int(c2_g), int(c1_g)) == (ref_c2, ref_c1)
        assert numpy.isclose(p_g, ref_c2 / ref_c1)
        assert numpy.isclose(e_g, -numpy.log(ref_c2 / ref_c1))

    def test_analyzers_windowed_metrics_start_point_equals_duration_fallback(self):
        import warnings
        from tvb.analyzers.metric_proxy_metastability import compute_proxy_metastability_metric
        from tvb.analyzers.metric_variance_global import compute_variance_global_metric
        from tvb.analyzers.metric_variance_of_node_variance import compute_variance_of_node_variance_metric

        data = numpy.random.RandomState(0).randn(500, 1, 10, 1)
        ts = time_series.TimeSeries(data=data, sample_period=1.0)
        ts.configure()
        params_eq = {"time_series": ts, "start_point": 500.0, "segment": 4}
        params_gt = {"time_series": ts, "start_point": 501.0, "segment": 4}

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            gv_eq = compute_variance_global_metric(params_eq)
            vnv_eq = compute_variance_of_node_variance_metric(params_eq)
            pm_eq = compute_proxy_metastability_metric(params_eq)

        gv_gt = compute_variance_global_metric(params_gt)
        vnv_gt = compute_variance_of_node_variance_metric(params_gt)
        pm_gt = compute_proxy_metastability_metric(params_gt)

        assert numpy.isfinite(gv_eq) and numpy.isclose(gv_eq, gv_gt, rtol=1e-12, atol=1e-12)
        assert numpy.isfinite(vnv_eq) and numpy.isclose(vnv_eq, vnv_gt, rtol=1e-12, atol=1e-12)
        assert numpy.isfinite(pm_eq["Metastability"]) and numpy.isclose(pm_eq["Metastability"], pm_gt["Metastability"], rtol=1e-12, atol=1e-12)
        assert numpy.isfinite(pm_eq["Synchrony"]) and numpy.isclose(pm_eq["Synchrony"], pm_gt["Synchrony"], rtol=1e-12, atol=1e-12)

    def test_analyzers_windowed_metrics_use_sample_period_unit(self):
        from tvb.analyzers.metric_proxy_metastability import compute_proxy_metastability_metric
        from tvb.analyzers.metric_variance_global import compute_variance_global_metric
        from tvb.analyzers.metric_variance_of_node_variance import compute_variance_of_node_variance_metric

        # A large transient in the first 512 ms, so the metrics depend on how much is discarded
        data = numpy.random.RandomState(0).randn(1024, 1, 10, 1)
        data[:128] *= 100.0
        steady = data[128:]

        # The same 4 ms sampling, written in each supported unit
        for sample_period, unit in ((4.0, "ms"), (0.004, "s"), (4000.0, "us")):
            ts = time_series.TimeSeries(data=data, sample_period=sample_period, sample_period_unit=unit)
            ts.configure()
            params = {"time_series": ts, "start_point": 512.0, "segment": 4}

            numpy.testing.assert_allclose(
                compute_variance_global_metric(params),
                (steady - steady.mean(axis=0)).var(), rtol=1e-12, err_msg=unit)
            numpy.testing.assert_allclose(
                compute_variance_of_node_variance_metric(params),
                steady[:, 0, :, 0].var(axis=0).var(), rtol=1e-12, err_msg=unit)

            spread = numpy.abs(steady - steady.mean(axis=2, keepdims=True)).mean(axis=2)
            metastability = compute_proxy_metastability_metric(params)
            numpy.testing.assert_allclose(metastability["Metastability"], spread.std(), rtol=1e-12, err_msg=unit)
            numpy.testing.assert_allclose(metastability["Synchrony"], 1.0 / spread.mean(), rtol=1e-12, err_msg=unit)
