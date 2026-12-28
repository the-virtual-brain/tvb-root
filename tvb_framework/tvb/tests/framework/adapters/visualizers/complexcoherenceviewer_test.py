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

import json

import numpy
from tvb.adapters.analyzers.node_complex_coherence_adapter import NodeComplexCoherenceAdapter
from tvb.adapters.visualizers.complex_imaginary_coherence import ImaginaryCoherenceDisplay
from tvb.core.entities.storage import dao
from tvb.core.neocom import h5
from tvb.datatypes.time_series import TimeSeries
from tvb.tests.framework.core.base_testcase import TransactionalTestCase


class TestComplexCoherenceViewer(TransactionalTestCase):
    """
    Unit-tests for Complex (Imaginary) Coherence Viewer.
    """

    def test_launch(self, time_series_index_factory, operation_from_existing_op_factory):
        """
        Check that a 10 Hz rhythm shared by two signals is drawn at 10 Hz.
        """
        period = 1000.0 / 256  # ms
        data = numpy.random.default_rng(0).standard_normal((2560, 1, 2, 1))
        data += numpy.sin(2 * numpy.pi * 0.010 * period * numpy.arange(2560)).reshape((-1, 1, 1, 1))
        ts_index = time_series_index_factory(ts=TimeSeries(data=data, sample_period=period))
        operation, _ = operation_from_existing_op_factory(ts_index.fk_from_operation)

        analyzer = NodeComplexCoherenceAdapter()
        analyzer_model = analyzer.get_view_model_class()()
        analyzer_model.time_series = ts_index.gid
        analyzer.configure(analyzer_model)
        analyzer.extract_operation_data(operation)
        coherence_index = analyzer.launch(analyzer_model)
        coherence_index.fk_from_operation = operation.id
        coherence_index = dao.store_entity(coherence_index)

        viewer = ImaginaryCoherenceDisplay()
        view_model = viewer.get_view_model_class()()
        view_model.input_data = coherence_index.gid
        result = viewer.launch(view_model)
        with h5.h5_file_for_index(coherence_index) as coherence_h5:
            spectrum = json.loads(coherence_h5.get_spectrum_data("Absolute")["coh_spec_av"])

        # complex_coherence.js draws the values at equal distances from xmin to xmax
        frequency = numpy.linspace(result["xmin"], result["xmax"], len(spectrum))
        numpy.testing.assert_allclose(frequency[numpy.argmax(spectrum)], 0.010)
        numpy.testing.assert_allclose(frequency[[0, -1]], [0.002, 0.128])
