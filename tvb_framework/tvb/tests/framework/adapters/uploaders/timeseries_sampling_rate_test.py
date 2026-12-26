# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Framework Package. This package holds all Data Management, and
# Web-UI helpful to run brain-simulations. To use it, you also need to download
# TheVirtualBrain-Scientific Package (for simulators). See content of the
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
The sampling rate chosen when importing a time series should set its sample period.
"""

import numpy
import pytest
import scipy.io
from tvb.adapters.datatypes.db.time_series import TimeSeriesEEGIndex, TimeSeriesRegionIndex
from tvb.adapters.uploaders.mat_timeseries_eeg_importer import EEGMatTimeSeriesImporterModel, \
    EEGRegionTimeSeriesImporter
from tvb.adapters.uploaders.txt_timeseries_importer import TxtTimeseriesImporter, TxtTimeseriesImporterModel
from tvb.core.neocom import h5
from tvb.tests.framework.core.base_testcase import BaseTestCase
from tvb.tests.framework.core.factory import TestFactory


class TestTimeSeriesSamplingRate(BaseTestCase):

    def setup_method(self):
        self.test_user = TestFactory.create_user('Sampling_Rate_User')
        self.test_project = TestFactory.create_project(self.test_user, 'Sampling_Rate_Project')

    def teardown_method(self):
        self.clean_database()

    def _check_sample_period(self, index_class, expected_period, nr_points):
        ts_index = TestFactory.get_entity(self.test_project, index_class)
        assert ts_index.sample_period == pytest.approx(expected_period)
        assert ts_index.sample_rate == pytest.approx(1.0 / expected_period)
        with h5.h5_file_for_index(ts_index) as ts_h5:
            assert ts_h5.sample_period.load() == pytest.approx(expected_period)
            numpy.testing.assert_allclose(ts_h5.time.load(), numpy.arange(nr_points) * expected_period)

    def test_eeg_mat_import_uses_sampling_rate(self, tmp_path, operation_factory, sensors_index_factory):
        operation = operation_factory(test_user=self.test_user, test_project=self.test_project)
        sensors_index, _ = sensors_index_factory(nr_sensors=3, op=operation)
        mat_path = tmp_path / 'eeg.mat'
        scipy.io.savemat(str(mat_path), {'eeg': numpy.random.rand(20, 3)})

        view_model = EEGMatTimeSeriesImporterModel()
        view_model.data_file = str(mat_path)
        view_model.dataset_name = 'eeg'
        view_model.sampling_rate = 500
        view_model.datatype = sensors_index.gid
        TestFactory.launch_importer(EEGRegionTimeSeriesImporter, view_model, self.test_user, self.test_project,
                                    False)

        self._check_sample_period(TimeSeriesEEGIndex, 0.002, 20)

    def test_txt_import_uses_sampling_rate(self, tmp_path, operation_factory, connectivity_index_factory):
        operation = operation_factory(test_user=self.test_user, test_project=self.test_project)
        connectivity_index = connectivity_index_factory(3, op=operation)
        txt_path = tmp_path / 'region_ts.txt'
        numpy.savetxt(str(txt_path), numpy.random.rand(20, 3))

        view_model = TxtTimeseriesImporterModel()
        view_model.data_file = str(txt_path)
        view_model.sampling_rate = 250
        view_model.datatype = connectivity_index.gid
        TestFactory.launch_importer(TxtTimeseriesImporter, view_model, self.test_user, self.test_project, False)

        self._check_sample_period(TimeSeriesRegionIndex, 0.004, 20)
