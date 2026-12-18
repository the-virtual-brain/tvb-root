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
Tests stimulation when sub-cortical regions are present (in the connectivity matrix).

.. moduleauthor:: Borana Dollomaja <borana.dollomaja@univ-amu.fr>
"""

import importlib.util

import numpy
import pytest
from tvb.simulator.lab import *
from tvb.tests.library.base_testcase import BaseTestCase


class PulseStimulation(object):
    """
    Stimulus test class
    """

    def __init__(self, con):
        # Configure stimulus spatial pattern.
        stim_node = [0]  # target zone where we want to stimulate
        stim_weights = numpy.zeros((con.number_of_regions,))
        stim_weights[stim_node] = numpy.array([2.0])

        # Configure stimulus temporal profile.
        eqn_t = equations.PulseTrain()
        eqn_t.parameters['onset'] = 2e3  # onset time [ms]
        eqn_t.parameters['T'] = 3000.0  # pulse repetition period [ms]
        eqn_t.parameters['tau'] = 100.0  # pulse duration [ms]

        # Configure Stimuli object.
        self.stimulus = patterns.StimuliRegion(temporal=eqn_t,
                                               connectivity=con,
                                               weight=stim_weights)


class SetUpSimulator(object):
    """
    Stimulation test class
    """

    def __init__(self):
        """
        Initialize the structural information, coupling function, integrator, monitors, surface and stimulation.
        """
        pytest.importorskip("tvb_data")
        # Connectome
        con = connectivity.Connectivity.from_file("connectivity_192.zip")
        con.configure()

        # Surface and local connectivity kernel
        surf = cortex.Cortex.from_file(local_connectivity_file="local_connectivity_16384.mat")
        surf.region_mapping_data.connectivity = con
        surf.configure()

        # Model
        oscillator = models.Generic2dOscillator()

        self.sim = simulator.Simulator(
            conduction_speed=1.0,
            coupling=coupling.Difference(a=numpy.array([0.01])),
            surface=surf,
            stimulus=PulseStimulation(con).stimulus,
            integrator=integrators.Identity(dt=1.0),
            simulation_length=10.0,
            connectivity=con,
            model=oscillator,
            monitors=(monitors.Raw(),)
        )
        self.sim.configure()

    def run_simulation(self):
        return self.sim.run(simulation_length=10)


class TestStimulation(BaseTestCase):
    def test_stimulation(self):
        model = SetUpSimulator()
        result = model.run_simulation()
        assert result is not None


def test_stimuli_surface_with_subcortical_regions_python_cpp_parity():
    """StimuliSurface on a surface+subcortical simulation must zero-pad subcortical nodes and match C++."""
    from tvb.datatypes import connectivity, cortex, equations, patterns, region_mapping, surfaces
    from tvb.simulator import coupling, integrators, models, monitors, simulator

    n_regions = 4  # 2 cortical (0, 1) + 2 subcortical (2, 3)
    w = numpy.zeros((n_regions, n_regions))
    tr = numpy.zeros((n_regions, n_regions))
    conn = connectivity.Connectivity(
        weights=w,
        tract_lengths=tr,
        centres=numpy.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]]),
        region_labels=numpy.array(["c0", "c1", "s2", "s3"]),
        cortical=numpy.array([True, True, False, False]),
        speed=numpy.array([1.0]),
    )
    conn.configure()

    # 4 cortical vertices mapped to regions 0 and 1; region_mapping length = 6 (4 cortical + 2 subcortical)
    surf = surfaces.CorticalSurface(
        vertices=numpy.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0],
        ]),
        triangles=numpy.array([[0, 1, 2], [1, 2, 3]]),
    )
    surf.configure()
    rm = region_mapping.RegionMapping(
        array_data=numpy.array([0, 0, 0, 1, 2, 3]),
        connectivity=conn,
        surface=surf,
    )
    ctx = cortex.Cortex(region_mapping_data=rm, coupling_strength=numpy.array([0.0]))
    ctx.configure()

    def _make_stim():
        return patterns.StimuliSurface(
            surface=ctx.surface,
            focal_points_triangles=numpy.array([0], dtype=int),
            spatial=equations.Gaussian(parameters={"amp": 1.0, "sigma": 2.0, "midpoint": 0.0, "offset": 0.0}),
            temporal=equations.PulseTrain(parameters={"onset": 0.0, "T": 10.0, "tau": 5.0, "amp": 2.0}),
        )

    ic = numpy.zeros((2, 1, 6, 1), dtype=numpy.float64)
    has_cpp = importlib.util.find_spec("tvb.simulator.backend.cpp._cpp") is not None
    backends = ("python", "cpp", "auto") if has_cpp else ("python", "auto")
    outs = {}
    for backend in backends:
        sim = simulator.Simulator(
            connectivity=conn,
            surface=ctx,
            model=models.Linear(gamma=numpy.array([-0.1])),
            stimulus=_make_stim(),
            coupling=coupling.Linear(a=numpy.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=0.5),
            monitors=(monitors.Raw(),),
            initial_conditions=ic.copy(),
            simulation_length=2.0,
            backend=backend,
        ).configure()
        [(t_out, y_out)] = sim.run()
        assert y_out.shape == (4, 1, 6, 1)
        assert numpy.any(y_out[:, 0, :4, 0] > 0.0)
        numpy.testing.assert_allclose(y_out[:, 0, 4:, 0], 0.0, atol=1e-12)
        outs[backend] = (t_out, y_out)

    if has_cpp:
        numpy.testing.assert_allclose(outs["python"][0], outs["cpp"][0], rtol=1e-12, atol=1e-12)
        numpy.testing.assert_allclose(outs["python"][1], outs["cpp"][1], rtol=1e-5, atol=1e-5)
    numpy.testing.assert_allclose(outs["auto"][1], outs["python"][1], rtol=1e-12, atol=1e-12)

