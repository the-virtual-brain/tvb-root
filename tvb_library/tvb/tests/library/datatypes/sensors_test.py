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
from tvb.datatypes.sensors import SensorTypesEnum

from tvb.tests.library.base_testcase import BaseTestCase
from tvb.datatypes import sensors
from tvb.datatypes.surfaces import SkinAir


class TestSensors(BaseTestCase):
    """
    Tests the defaults for `tvb.datatypes.sensors` module.
    """

    def test_sensors(self):
        pytest.importorskip("tvb_data")

        dt = sensors.Sensors.from_file()
        dt.configure()

        summary_info = dt.summary_info()
        assert summary_info['Sensor type'] is None
        assert summary_info['Number of Sensors'] == 65
        assert not dt.has_orientation
        assert dt.labels.shape == (65,)
        assert dt.locations.shape == (65, 3)
        assert dt.number_of_sensors == 65
        assert dt.orientations is None
        assert dt.sensors_type is None

        ## Mapping 62 sensors on a Skin surface should work
        surf = SkinAir.from_file()
        surf.configure()
        mapping = dt.sensors_to_surface(surf)
        assert mapping.shape == (65, 3)

        ## Mapping on a surface with holes should fail
        dummy_surf = SkinAir()
        dummy_surf.vertices = numpy.array(list(range(30))).reshape(10, 3).astype('f')
        dummy_surf.triangles = numpy.array(list(range(9))).reshape(3, 3)
        dummy_surf.triangle_normals = numpy.array(list(range(9))).reshape(3, 3)
        dummy_surf.vertex_normals = numpy.array(list(range(30))).reshape(10, 3).astype('f')
        dummy_surf.configure()

        try:
            dt.sensors_to_surface(dummy_surf)
            pytest.fail("Should have failed for this simple surface!")
        except Exception:
            pass

    def test_sensorseeg(self):
        pytest.importorskip("tvb_data")
        dt = sensors.SensorsEEG.from_file()
        dt.configure()
        assert isinstance(dt, sensors.SensorsEEG)
        assert not dt.has_orientation
        assert dt.labels.shape == (65,)
        assert dt.locations.shape == (65, 3)
        assert dt.number_of_sensors == 65
        assert dt.orientations is None
        assert dt.sensors_type == SensorTypesEnum.TYPE_EEG.value

    def test_sensorsmeg(self):
        pytest.importorskip("tvb_data")
        dt = sensors.SensorsMEG.from_file()
        dt.configure()
        assert isinstance(dt, sensors.SensorsMEG)
        assert dt.has_orientation
        assert dt.labels.shape == (151,)
        assert dt.locations.shape == (151, 3)
        assert dt.number_of_sensors == 151
        assert dt.orientations.shape == (151, 3)
        assert dt.sensors_type == SensorTypesEnum.TYPE_MEG.value

    def test_sensorsinternal(self):
        pytest.importorskip("tvb_data")
        dt = sensors.SensorsInternal.from_file()
        dt.configure()
        assert isinstance(dt, sensors.SensorsInternal)
        assert not dt.has_orientation
        assert dt.labels.shape == (103,)
        assert dt.locations.shape == (103, 3)
        assert dt.number_of_sensors == 103
        assert dt.orientations is None
        assert dt.sensors_type == SensorTypesEnum.TYPE_INTERNAL.value

    def test_sensors_to_surface_barycentric_triangle_bound(self):
        """sensors_to_surface must require u + v <= 1 so mapped points lie inside a triangle."""
        pytest.importorskip("tvb_data")
        dt = sensors.SensorsEEG.from_file()
        dt.configure()
        surf = SkinAir.from_file()
        surf.configure()
        mapped = dt.sensors_to_surface(surf)

        v0 = surf.vertices[surf.triangles[:, 0]]
        v1 = surf.vertices[surf.triangles[:, 1]]
        v2 = surf.vertices[surf.triangles[:, 2]]
        e01, e02 = v0 - v1, v0 - v2
        for k in range(dt.number_of_sensors):
            cs = dt.locations[k] / numpy.linalg.norm(dt.locations[k])
            mat = numpy.stack([numpy.broadcast_to(cs, e01.shape), e01, e02], axis=-1)
            tuv = numpy.linalg.solve(mat, v0[..., None])[..., 0]
            hits = numpy.where(
                (tuv[:, 0] > 0)
                & (tuv[:, 1] >= -1e-12)
                & (tuv[:, 2] >= -1e-12)
                & ((tuv[:, 1] + tuv[:, 2]) <= 1.0 + 1e-12)
            )[0]
            assert len(hits) >= 1, f"Sensor {k} has no ray-triangle intersection on SkinAir"
            t_mapped = numpy.dot(mapped[k], cs)
            assert numpy.min(numpy.abs(tuv[hits, 0] - t_mapped)) < 1e-9, (
                f"Sensor {k} ({dt.labels[k]}) mapped off surface mesh: t={t_mapped}"
            )

        # Synthetic 2-triangle check sharing edge (0, 1): tri 0 (plane z=2) is only
        # hit inside the parallelogram (u=v=0.75, u+v=1.5), whereas tri 1 (plane x+y+z=3)
        # contains the ray strictly inside the triangle.
        syn_surf = SkinAir()
        syn_surf.vertices = numpy.array([
            [1.0, 0.0, 2.0],
            [0.0, 1.0, 2.0],
            [0.0, 0.0, 2.0],
            [1.0, 1.0, 1.0],
        ], dtype=float)
        syn_surf.triangles = numpy.array([[2, 0, 1], [0, 1, 3]], dtype=int)
        syn_surf.triangle_normals = numpy.tile([0.0, 0.0, 1.0], (2, 1))
        syn_surf.vertex_normals = numpy.tile([0.0, 0.0, 1.0], (4, 1))
        syn_surf.configure()

        syn_dt = sensors.Sensors()
        syn_dt.labels = numpy.array(["S0"])
        syn_dt.locations = numpy.array([[0.75, 0.75, 2.0]], dtype=float)
        syn_dt.configure()
        syn_mapped = syn_dt.sensors_to_surface(syn_surf)
        # Plane x+y+z=3 gives t = 3 / (0.75 + 0.75 + 2.0) * norm = (3 / 3.5) * [0.75, 0.75, 2.0]
        expected_pt = (3.0 / 3.5) * numpy.array([0.75, 0.75, 2.0])
        numpy.testing.assert_allclose(syn_mapped[0], expected_pt, rtol=1e-12, atol=1e-12)

