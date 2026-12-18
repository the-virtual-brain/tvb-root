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

from tvb.tests.library.base_testcase import BaseTestCase
from tvb.datatypes import equations
import numpy as np


class TestEquations(BaseTestCase):
    """
    Tests that the equations in the `tvb.datatypes.equations` module can be instantiated.
    """

    def test_equation(self):
        dt = equations.Equation()
        assert dt.parameters == {}

    def test_finitesupportequation(self):
        dt = equations.FiniteSupportEquation()
        assert dt.parameters == {}

    def test_discrete(self):
        dt = equations.DiscreteEquation()
        assert dt.parameters == {}

    def test_linear(self):
        t = np.linspace(0,1)
        dt = equations.Linear()
        assert dt.parameters == {'a': 1.0, 'b': 0.0}
        np.testing.assert_allclose( dt.evaluate(t)[10:], dt.evaluate(t[10:]))

    def test_gaussian(self):
        t = np.linspace(0,10)
        dt = equations.Gaussian()
        assert dt.parameters == {'amp': 1.0, 'sigma': 1.0, 'midpoint': 0.0, 'offset': 0.0}
        np.testing.assert_allclose( dt.evaluate(t)[10:], dt.evaluate(t[10:]))

    def test_doublegaussian(self):
        t = np.linspace(0,100)
        dt = equations.DoubleGaussian()
        assert dt.parameters == {'midpoint_2': 0.0, 'midpoint_1': 0.0,
                                 'amp_2': 1.0, 'amp_1': 0.5, 'sigma_2': 10.0,
                                 'sigma_1': 20.0}
        np.testing.assert_allclose( dt.evaluate(t)[10:], dt.evaluate(t[10:]))

    def test_sigmoid(self):
        t = np.linspace(0,10)
        dt = equations.Sigmoid()
        assert dt.parameters == {'amp': 1.0, 'radius': 5.0, 'sigma': 1.0, 'offset': 0.0}
        np.testing.assert_allclose( dt.evaluate(t)[10:], dt.evaluate(t[10:]))

    def test_generalizedsigmoid(self):
        t = np.linspace(0,2)
        dt = equations.GeneralizedSigmoid()
        assert dt.parameters == {'high': 1.0, 'midpoint': 1.0, 'sigma': 0.3, 'low': 0.0}
        np.testing.assert_allclose( dt.evaluate(t)[10:], dt.evaluate(t[10:]))

    def test_sinusoiddata(self):
        t = np.linspace(0,100)
        dt = equations.Sinusoid()
        assert dt.parameters == {'amp': 1.0, 'frequency': 0.01}
        np.testing.assert_allclose( dt.evaluate(t)[10:], dt.evaluate(t[10:]))

    def test_cosine(self):
        t = np.linspace(0,100)
        dt = equations.Cosine()
        assert dt.parameters == {'amp': 1.0, 'frequency': 0.01}
        np.testing.assert_allclose( dt.evaluate(t)[10:], dt.evaluate(t[10:]))

    def test_alpha(self):
        t = np.linspace(0,1,100)
        dt = equations.Alpha()
        assert dt.parameters == {'onset': 0.5, 'alpha': 13.0, 'beta': 42.0}
        np.testing.assert_allclose( dt.evaluate(t)[10:], dt.evaluate(t[10:]))

    def test_pulsetrain(self):
        t = np.linspace(0,100)
        dt = equations.PulseTrain()
        assert dt.parameters == {'onset': 30.0, 'tau': 13.0, 'T': 42.0, 'amp': 1.0}
        np.testing.assert_allclose( dt.evaluate(t)[10:], dt.evaluate(t[10:]))


def test_equations_gamma_and_double_exponential_2d_and_get_series_data():
    """Gamma.evaluate and DoubleExponential.evaluate must normalize by numpy.max across 1D, 2D, scalar, and get_series_data."""
    t1d = np.arange(0.0, 6.0, 1.0)
    for cls in (equations.Gamma, equations.DoubleExponential):
        eq = cls()
        expected = eq.evaluate(t1d)
        assert np.all(np.isfinite(expected))

        series, _ = eq.get_series_data(min_range=0.0, max_range=5.0, step=1.0)
        actual_series = np.array([y for _, y in series])
        np.testing.assert_allclose(actual_series, expected, rtol=1e-12, atol=1e-12)

        actual_2d = eq.evaluate(t1d.reshape(2, 3))
        np.testing.assert_allclose(actual_2d, expected.reshape(2, 3), rtol=1e-12, atol=1e-12)

        scalar_val = eq.evaluate(np.float64(2.0))
        assert np.isfinite(scalar_val)

