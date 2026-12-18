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
Test history in simulator.

.. moduleauthor:: Marmaduke Woodman <marmaduke.woodman@univ-amu.fr>

"""

import numpy
from tvb.basic.neotraits.api import List
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator.coupling import SparseCoupling
from tvb.simulator.integrators import Identity
from tvb.simulator.models.base import Model
from tvb.simulator.monitors import Raw
from tvb.simulator.simulator import Simulator
from tvb.tests.library.base_testcase import BaseTestCase


class IdCoupling(SparseCoupling):
    """Implements an identity coupling function."""

    def pre(self, x_i, x_j):
        return x_j

    def post(self, gx):
        return gx


class Sum(Model):
    nvar = 1
    _nvar = 1
    state_variable_range = {'x': [0, 100]}
    variables_of_interest = List(of=str, default=('x',), choices=('x',))
    state_variables = ('x',)
    cvar = numpy.array([0])

    def dfun(self, X, coupling, local_coupling=0):
        return X + coupling + local_coupling


class TestsExactPropagation(BaseTestCase):

    def build_simulator(self, n=4):

        self.conn = numpy.zeros((n, n))  # , numpy.int32)
        for i in range(self.conn.shape[0] - 1):
            self.conn[i, i + 1] = 1

        self.dist = numpy.r_[:n * n].reshape((n, n))
        self.dist = numpy.array(self.dist, dtype=float)

        self.sim = Simulator(
            conduction_speed=1.0,
            coupling=IdCoupling(),
            surface=None,
            stimulus=None,
            integrator=Identity(dt=1.0),
            initial_conditions=numpy.ones((n * n, 1, n, 1)),
            simulation_length=10.0,
            connectivity=Connectivity(region_labels=numpy.array(['']), weights=self.conn, tract_lengths=self.dist,
                                      speed=numpy.array([1.0]), centres=numpy.array([0.0])),
            model=Sum(),
            monitors=(Raw(),),
        )

        self.sim.configure()

    def test_propagation(self):
        n = 4
        self.build_simulator(n=n)
        # x = numpy.zeros((n, ))
        xs = []
        for (t, raw), in self.sim(simulation_length=10):
            xs.append(raw.flat[:].copy())
        xs = numpy.array(xs)
        xs_ = numpy.array([[2., 2., 2., 1.],
                           [3., 3., 3., 1.],
                           [5., 4., 4., 1.],
                           [8., 5., 5., 1.],
                           [12., 6., 6., 1.],
                           [17., 7., 7., 1.],
                           [23., 8., 8., 1.],
                           [30., 10., 9., 1.],
                           [38., 13., 10., 1.],
                           [48., 17., 11., 1.]])
        assert numpy.allclose(xs, xs_)


def test_history_initial_conditions_longer_than_horizon_aligned():
    from tvb.simulator.coupling import Linear as LinearCoupling
    from tvb.simulator.models.linear import Linear as LinearModel

    conn = Connectivity(
        weights=numpy.array([[0.0, 1.0], [1.0, 0.0]]),
        tract_lengths=numpy.array([[0.0, 3.0], [3.0, 0.0]]),
        region_labels=numpy.array(["r0", "r1"]),
        speed=numpy.array([1.0]),
        centres=numpy.zeros((2, 3)),
    )
    conn.configure()
    conn.set_idelays(1.0)
    assert conn.horizon == 4

    ic_full = numpy.arange(1.0, 7.0).reshape(6, 1, 1, 1) * numpy.ones((6, 1, 2, 1))
    ic_tail = ic_full[-conn.horizon :].copy()

    def run_cfg(ic, backend):
        sim = Simulator(
            connectivity=conn,
            conduction_speed=1.0,
            model=LinearModel(gamma=numpy.array([0.0])),
            coupling=LinearCoupling(a=numpy.array([1.0]), b=numpy.array([0.0])),
            integrator=Identity(dt=1.0),
            initial_conditions=ic,
            monitors=(Raw(),),
            simulation_length=5.0,
            backend=backend,
        ).configure()
        init_state = sim.current_state.copy()
        _, data = sim.run(n_steps=5)[0]
        return init_state, sim.current_state.copy(), data

    for backend in ("python", "cpp"):
        init_exact, end_exact, data_exact = run_cfg(ic_tail, backend)
        init_long, end_long, data_long = run_cfg(ic_full, backend)
        numpy.testing.assert_allclose(init_long, ic_full[-1], rtol=1e-6, atol=1e-6)
        numpy.testing.assert_allclose(init_long, init_exact, rtol=1e-6, atol=1e-6)
        numpy.testing.assert_allclose(data_long, data_exact, rtol=1e-6, atol=1e-6)
        numpy.testing.assert_allclose(end_long, end_exact, rtol=1e-6, atol=1e-6)


def test_surface_simulator_region_level_initial_conditions_and_direct_from_simulator():
    """BaseHistory.from_simulator must handle non-None initial_conditions arrays and surface region ICs."""
    from tvb.datatypes.cortex import Cortex
    from tvb.datatypes.local_connectivity import LocalConnectivity
    from tvb.datatypes.region_mapping import RegionMapping
    from tvb.datatypes.surfaces import CorticalSurface
    from tvb.simulator.history import SparseHistory
    from tvb.simulator.integrators import HeunDeterministic
    from tvb.simulator.models.linear import Linear as LinearModel

    conn = Connectivity(
        weights=numpy.array([[0.0, 1.0], [1.0, 0.0]]),
        tract_lengths=numpy.array([[0.0, 10.0], [10.0, 0.0]]),
        centres=numpy.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
        region_labels=numpy.array(["r0", "r1"]),
        speed=numpy.array([2.0]),
    )
    conn.configure()

    surf = CorticalSurface(
        vertices=numpy.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [10.0, 1.0, 0.0],
        ]),
        triangles=numpy.array([[0, 1, 2], [3, 4, 5]]),
    )
    surf.configure()
    rm = RegionMapping(array_data=numpy.array([0, 0, 0, 1, 1, 1]), connectivity=conn, surface=surf)
    ctx = Cortex(
        region_mapping_data=rm,
        local_connectivity=LocalConnectivity(surface=surf, cutoff=1.0),
        coupling_strength=numpy.array([0.0]),
    )

    ic_reg = numpy.ones((11, 1, 2, 1))
    ic_reg[:, 0, 1, 0] = 3.0
    sim_reg = Simulator(
        connectivity=conn,
        surface=ctx,
        model=LinearModel(gamma=numpy.array([0.0])),
        integrator=HeunDeterministic(dt=0.5),
        initial_conditions=ic_reg.copy(),
        monitors=(Raw(),),
        simulation_length=1.0,
        backend="python",
    ).configure()
    assert isinstance(sim_reg.history, SparseHistory)
    assert sim_reg.current_state.shape == (1, 6, 1)
    numpy.testing.assert_allclose(sim_reg.current_state[0, :3, 0], 1.0)
    numpy.testing.assert_allclose(sim_reg.current_state[0, 3:, 0], 3.0)

    sim_vert = Simulator(
        connectivity=conn,
        surface=ctx,
        model=LinearModel(gamma=numpy.array([0.0])),
        integrator=HeunDeterministic(dt=0.5),
        initial_conditions=ic_reg[:, :, sim_reg.surface.region_mapping].copy(),
        monitors=(Raw(),),
        simulation_length=1.0,
        backend="python",
    ).configure()
    _, y_reg = sim_reg.run()[0]
    _, y_vert = sim_vert.run()[0]
    numpy.testing.assert_allclose(y_reg, y_vert, rtol=1e-12, atol=1e-12)

    # Also check direct SparseHistory.from_simulator(..., initial_conditions=custom_ic)
    reg_sim = Simulator(
        connectivity=conn,
        model=LinearModel(gamma=numpy.array([0.0])),
        integrator=HeunDeterministic(dt=0.5),
        monitors=(Raw(),),
        simulation_length=1.0,
        backend="python",
    ).configure()
    custom_ic = numpy.full((reg_sim.connectivity.horizon, 1, 2, 1), 2.5)
    reg_sim._configure_history(custom_ic)
    assert isinstance(reg_sim.history, SparseHistory)
    numpy.testing.assert_allclose(reg_sim.current_state, 2.5)


def test_history_surface_short_initial_conditions_padding():
    """Short initial_conditions (1 <= T < horizon) on surface sims must pool only T steps and keep padding."""
    from tvb.datatypes.cortex import Cortex
    from tvb.datatypes.local_connectivity import LocalConnectivity
    from tvb.datatypes.region_mapping import RegionMapping
    from tvb.datatypes.surfaces import CorticalSurface
    from tvb.simulator.integrators import HeunDeterministic
    from tvb.simulator.models.linear import Linear as LinearModel

    conn = Connectivity(
        weights=numpy.array([[0.0, 1.0, 0.5], [1.0, 0.0, 0.3], [0.5, 0.3, 0.0]]),
        tract_lengths=numpy.array([[0.0, 10.0, 15.0], [10.0, 0.0, 12.0], [15.0, 12.0, 0.0]]),
        centres=numpy.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 5.0, 0.0]]),
        region_labels=numpy.array(["r0", "r1", "sub2"]),
        speed=numpy.array([3.0]),
    )
    conn.configure()
    surf = CorticalSurface(
        vertices=numpy.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [10.0, 1.0, 0.0],
        ]),
        triangles=numpy.array([[0, 1, 2], [3, 4, 5]]),
    )
    surf.configure()
    rm = RegionMapping(array_data=numpy.array([0, 0, 0, 1, 1, 1]), connectivity=conn, surface=surf)
    ctx = Cortex(
        region_mapping_data=rm,
        local_connectivity=LocalConnectivity(surface=surf, cutoff=1.0),
        coupling_strength=numpy.array([0.0]),
    )

    # 1. T = 2 < horizon (= 11): previously crashed with ValueError in np.add.at
    ic2 = numpy.zeros((2, 1, 7, 1), dtype=numpy.float64)
    ic2[0, 0, :, 0] = 2.0
    ic2[1, 0, :, 0] = 4.0
    sim2 = Simulator(
        connectivity=conn,
        surface=ctx,
        model=LinearModel(gamma=numpy.array([0.0])),
        integrator=HeunDeterministic(dt=0.5),
        initial_conditions=ic2.copy(),
        monitors=(Raw(),),
        simulation_length=1.0,
        backend="python",
    ).configure()
    assert sim2.history.buffer.shape == (11, 1, 3, 1)
    numpy.testing.assert_allclose(sim2.history.buffer[0], 2.0)
    numpy.testing.assert_allclose(sim2.history.buffer[1], 4.0)
    assert not numpy.allclose(sim2.history.buffer[2:], 0.0)
    numpy.testing.assert_allclose(sim2.current_state, 4.0)
    sim2.run()

    # 2. T = 1 < horizon: must not overwrite random padding at buffer[1:] with ic[0]
    ic1 = numpy.full((1, 1, 3, 1), 1.5, dtype=numpy.float64)
    numpy.random.seed(123)
    sim1 = Simulator(
        connectivity=conn,
        surface=ctx,
        model=LinearModel(gamma=numpy.array([0.0])),
        integrator=HeunDeterministic(dt=0.5),
        initial_conditions=ic1.copy(),
        monitors=(Raw(),),
        simulation_length=1.0,
        backend="python",
    ).configure()
    numpy.testing.assert_allclose(sim1.history.buffer[0], 1.5)
    assert not numpy.allclose(sim1.history.buffer[1:], 1.5)

