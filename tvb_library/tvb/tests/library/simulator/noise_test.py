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
Test for tvb.simulator.noise module

.. moduleauthor:: Paula Sanz Leon <paula@tvb.invalid>

"""
import numpy
import pytest

from tvb.tests.library.base_testcase import BaseTestCase
from tvb.simulator import noise
from tvb.datatypes import equations


class TestNoise(BaseTestCase):
    def test_additive(self):
        noise_additive = noise.Additive()
        assert noise_additive.ntau == 0.0

    def test_multiplicative(self):
        noise_multiplicative = noise.Multiplicative()
        assert noise_multiplicative.ntau == 0.0
        assert isinstance(noise_multiplicative.b, equations.Linear)

    @pytest.mark.parametrize("dt, ntau, nsig", [(0.1, 0.5, 0.01), (0.05, 5.0, 0.2)])
    def test_coloured_follows_the_docstring(self, dt, ntau, nsig):
        """The increment is dt * eta, with eta of variance nsig / ntau as in configure_coloured."""
        shape = (2, 5)
        noise_additive = noise.Additive(nsig=numpy.array([nsig]), ntau=ntau, noise_seed=3)
        noise_additive.configure_coloured(dt, shape)

        stream = numpy.random.RandomState(3)
        E = numpy.exp(-dt / ntau)
        eta = numpy.sqrt(nsig / ntau) * stream.normal(size=shape)
        for _ in range(10):
            eta = eta * E + numpy.sqrt(nsig / ntau * (1 - E ** 2)) * stream.normal(size=shape)
            increment = noise_additive.generate(shape) * noise_additive.gfun(None)
            numpy.testing.assert_allclose(increment, dt * eta, rtol=1e-12)

    def test_coloured_matches_white_over_long_windows(self):
        """For dt << ntau << window, raw coloured and white increments sum to the same variance."""
        dt, ntau, n_steps, n_nodes = 0.1, 1.0, 500, 20000
        coloured = noise.Additive(ntau=ntau, noise_seed=3)
        coloured.configure_coloured(dt, (n_nodes,))
        white = noise.Additive(noise_seed=4)
        white.configure_white(dt)
        variance = [sum(source.generate((n_nodes,)) for _ in range(n_steps)).var() for source in (coloured, white)]
        # The ratio is approximately 1 - ntau / window = 0.98, with a standard error of 0.014.
        numpy.testing.assert_allclose(variance[0] / variance[1], 1.0, atol=0.1)
