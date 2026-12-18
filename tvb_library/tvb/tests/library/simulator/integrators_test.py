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
Test for tvb.simulator.coupling module

.. moduleauthor:: Paula Sanz Leon <paula@tvb.invalid>
.. moduleauthor:: Marmaduke Woodman <marmaduke.woodman@univ-amu.fr>

"""

import numpy
import pytest
from tvb.tests.library.base_testcase import BaseTestCase
from tvb.tests.library.simulator.models_test import ModelTestUpdateVariables, ModelTestUpdateVariablesBounds
from tvb.simulator import integrators
from tvb.simulator import noise


# For the moment all integrators inherit dt from the base class
dt = integrators.Integrator.dt.default


INTEGRATORStoTEST = [integrators.HeunDeterministic, integrators.HeunStochastic,
                     integrators.EulerDeterministic, integrators.EulerStochastic,
                     integrators.RungeKutta4thOrderDeterministic,
                     integrators.VODE, integrators.VODEStochastic]


class TestIntegrators(BaseTestCase):
    """
    Define test cases for coupling:
        - initialise each class
        - check default parameters
        - change parameters 
        
    """

    def _dummy_dfun(self, X, coupling, local_coupling):
        # equiv to linear system with identity matrix
        return X

    def _test_scheme(self, integrator):
        sh = 2, 10, 1
        nX = integrator.scheme(numpy.random.randn(*sh), self._dummy_dfun, 0.0, 0.0, 0.0)
        assert nX.shape == sh

    def test_integrator_base_class(self):
        with pytest.raises(TypeError):
            integrators.Integrator()

    def test_heun(self):
        heun_det = integrators.HeunDeterministic()
        heun_sto = integrators.HeunStochastic()
        heun_sto.noise.dt = heun_sto.dt
        assert heun_det.dt == dt
        assert heun_sto.dt == dt
        assert isinstance(heun_sto.noise, noise.Additive)
        assert heun_sto.noise.nsig == 1.0
        assert heun_sto.noise.ntau == 0.0
        self._test_scheme(heun_det)
        self._test_scheme(heun_sto)

    def test_euler(self):
        euler_det = integrators.EulerDeterministic()
        euler_sto = integrators.EulerStochastic()
        euler_sto.noise.dt = euler_sto.dt
        assert euler_det.dt == dt
        assert euler_sto.dt == dt
        assert isinstance(euler_sto.noise, noise.Additive)
        assert euler_sto.noise.nsig == 1.0
        assert euler_sto.noise.ntau == 0.0
        self._test_scheme(euler_det)
        self._test_scheme(euler_sto)

    def test_rk4(self):
        rk4 = integrators.RungeKutta4thOrderDeterministic()
        assert rk4.dt == dt
        self._test_scheme(rk4)

    def test_identity_scheme(self):
        """Verify identity scheme works"""
        x, c, lc, s = 1, 2, 3, 4

        def dfun(x, c, lc):
            return x + c - lc

        integ = integrators.Identity()
        xp1 = integ.scheme(x, dfun, c, lc, s)
        assert xp1 == 4
        self._test_scheme(integ)

    def _scipy_scheme_tester(self, name):
        """Test a SciPy integration scheme."""
        for name_ in (name, name + 'Stochastic'):
            cls = getattr(integrators, name_)
            obj = cls()
            assert dt == obj.dt
            if hasattr(obj, 'noise'):
                obj.noise.configure_white(dt=dt)
            self._test_scheme(obj)

    def test_scipy_vode(self):
        self._scipy_scheme_tester('VODE')

    def test_scipy_dop853(self):
        self._scipy_scheme_tester('Dop853')

    def test_scipy_dopri5(self):
        self._scipy_scheme_tester('Dopri5')

    def test_boundaries(self):
        min_float = numpy.finfo("double").min
        max_float = numpy.finfo("double").max
        bounded_state_variable_indices = numpy.r_[0, 1, 2, 3]
        state_variable_boundaries = numpy.array([[0.0, 1.0], [min_float, 1.0],
                                                 [0.0, max_float], [min_float, max_float]], dtype=float)
        x = numpy.ones((5, 4, 2))
        x[:, 0, ] = -x[:, 0, ]
        x[:, 1, ] = 2 * x[:, 1, ]
        x0 = numpy.array(x)
        dfun = lambda state, node_coupling, local_coupling=0.0: 0.0 * state
        for integrator_class in INTEGRATORStoTEST:
            integrator = integrator_class(
                bounded_state_variable_indices=bounded_state_variable_indices,
                state_variable_boundaries=state_variable_boundaries,
                )
            integrator.dt = dt
            try:
                # Set noise to 0 if this is a stochastic integrator
                integrator.noise.nsig = numpy.array([0.0])
                integrator.noise.dt = dt
            except:
                pass
            integrator.configure()
            x = integrator.scheme(x, dfun, 0.0, 0.0, 0.0)
            integrator.bound_and_clamp(x)
            for idx, val in zip(integrator.bounded_state_variable_indices, integrator.state_variable_boundaries):
                if idx == 0:
                    assert numpy.all(x[idx] >= val[0])
                    assert numpy.all(x[idx] <= val[1])
                elif idx == 1:
                    assert numpy.all(x[idx] <= val[1])
                    assert numpy.allclose(x[idx, 0], x0[idx, 0], atol=0.2)
                elif idx == 2:
                    assert numpy.all(x[idx] >= val[0])
                    assert numpy.all(x[idx, 1] == x0[idx, 1])
                else:
                    assert numpy.all(x[idx] == x0[idx])

    def test_clamp(self):
        vode = integrators.VODE(
            clamped_state_variable_indices=numpy.r_[0, 3],
            clamped_state_variable_values=numpy.array([[42.0, 24.0]]))
        x = numpy.ones((5, 4, 2))
        for i in range(10):
            x = vode.scheme(x, self._dummy_dfun, 0.0, 0.0, 0.0)
            vode.bound_and_clamp(x)
        for idx, val in zip(vode.clamped_state_variable_indices, vode.clamped_state_variable_values):
            assert numpy.allclose(x[idx], val)

    def _test_update_variables(self, model):
        model.configure()
        x = numpy.ones((5, 4, 2))
        x[:, 0, ] = -x[:, 0, ]
        x[:, 1, ] = 2 * x[:, 1, ]
        for integrator_class in INTEGRATORStoTEST:
            integrator = integrator_class()
            integrator.dt = dt
            try:
                # Set noise to 0 if this is a stochastic integrator
                integrator.noise.configure_white(dt, x[model.state_variable_mask].shape)
                integrator.noise.nsig = numpy.array([0.0] * self.model.nintvar)
            except:
                pass
            integrator.configure()
            integrator.configure_boundaries(model)
            if model.has_nonint_vars:
                integrator.reconfigure_boundaries_and_clamping_for_integration_state_variables(model)
            # Bound the whole of initial condition:
            x0 = numpy.copy(x)
            integrator.bound_and_clamp(x0)
            # The integration will happen with TestUpdateVariablesModel methods:
            # a dfun that does nothing:
            # def dfun(self, state_variables, node_coupling, local_coupling=0.0):
            #     return 0.0 * state_variables
            #
            # an update before integration that adds state[0] to state[3], and state[1] and state[2] to state[4]
            # def update_state_variables_before_integration(self, state, coupling, local_coupling=0.0, stimulus=0.0):
            #     new_state = numpy.copy(state)
            #     new_state[3] = state[3] + state[0]
            #     new_state[4] = state[4] + state[1] + state[2]
            #     return state
            #
            # and an update after integration that reverses the effect of the update before integration
            # def update_state_variables_after_integration(self, state):
            #     new_state = numpy.copy(state)
            #     new_state[3] = state[3] - state[0]
            #     new_state[4] = state[4] - state[1] - state[2]
            #     return state
            x1 = integrator.integrate_with_update(x0, model, 0.0, 0.0, 0.0)
            # Eventually, the state should be left unchanged:
            assert numpy.all(x1 == x0)

    def test_update_variables(self):
        self._test_update_variables(ModelTestUpdateVariables())

    def test_update_variables_with_boundaries(self):
        self._test_update_variables(ModelTestUpdateVariablesBounds())


def test_integrators_vode_respects_interstep_state_updates():
    """VODE and VODEStochastic must propagate inter-step stimulus, noise, and clamps into subsequent steps."""
    zero_dfun = lambda X, coupling, local_coupling=0.0: numpy.zeros_like(X)

    # 1. Constant stimulus accumulates across steps: X(k) = 1 + 10 * 0.5 * k
    vode = integrators.VODE(dt=0.5)
    vode.configure()
    X = numpy.array([[[1.0]]])
    traj = []
    for _ in range(4):
        X = vode.scheme(X, zero_dfun, 0.0, 0.0, 10.0)
        traj.append(float(X.ravel()[0]))
    numpy.testing.assert_allclose(traj, [6.0, 11.0, 16.0, 21.0], rtol=1e-6, atol=1e-8)

    # 2. VODEStochastic accumulates Brownian increments like Dopri5Stochastic
    def run_brownian(cls):
        nz = noise.Additive(nsig=numpy.array([1.0]), noise_seed=42)
        nz.configure_white(dt=0.5)
        integ = cls(dt=0.5, noise=nz)
        integ.configure()
        x = numpy.array([[[0.0]]])
        out = []
        for _ in range(4):
            x = integ.scheme(x, zero_dfun, 0.0, 0.0, 0.0)
            out.append(float(x.ravel()[0]))
        return out

    numpy.testing.assert_allclose(
        run_brownian(integrators.VODEStochastic),
        run_brownian(integrators.Dopri5Stochastic),
        rtol=1e-6,
        atol=1e-8,
    )

    # 3. Clamped state variable x0=42.0 drives dx1/dt = x0 on steps 2..4
    def coupled_dfun(X, coupling, local_coupling=0.0):
        dX = numpy.zeros_like(X)
        dX[1] = X[0]
        return dX

    vode_clamp = integrators.VODE(
        dt=0.5,
        clamped_state_variable_indices=numpy.array([0]),
        clamped_state_variable_values=numpy.array([[[42.0]]]),
    )
    vode_clamp.configure()
    Xc = numpy.array([[[1.0]], [[0.0]]])
    for _ in range(4):
        Xc = vode_clamp.scheme(Xc, coupled_dfun, 0.0, 0.0, 0.0)
    numpy.testing.assert_allclose(Xc.ravel(), [42.0, 63.5], rtol=1e-5, atol=1e-6)


def test_heun_stochastic_accepts_node_specific_nsig():
    """HeunStochastic.scheme must accept broadcastable node-specific nsig=(1, n_nodes, 1) configured by Simulator."""
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator import coupling, models, monitors, simulator

    n_nodes = 4
    conn = Connectivity(
        weights=numpy.zeros((n_nodes, n_nodes)),
        tract_lengths=numpy.zeros((n_nodes, n_nodes)),
        region_labels=numpy.array([f"R{i}" for i in range(n_nodes)]),
        centres=numpy.zeros((n_nodes, 3)),
        speed=numpy.array([4.0]),
    )
    conn.configure()

    nsig = numpy.zeros(n_nodes)
    nsig[0] = 0.05

    sim_py = simulator.Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=coupling.Linear(a=numpy.array([0.0])),
        integrator=integrators.HeunStochastic(
            dt=0.5, noise=noise.Additive(nsig=nsig.copy(), noise_seed=42)
        ),
        monitors=(monitors.Raw(),),
        simulation_length=2.0,
        backend="python",
    ).configure()
    assert sim_py.integrator.noise.nsig.shape == (1, n_nodes, 1)
    (_, data_py), = sim_py.run()
    assert data_py.shape == (4, 1, n_nodes, 1)
    assert numpy.all(numpy.isfinite(data_py))

    # Mismatched non-broadcastable nsig (e.g. stale model svar count) must still raise.
    bad_nz = noise.Additive(nsig=numpy.ones((3, n_nodes, 1)), noise_seed=42)
    bad_nz.configure_white(dt=0.5)
    integ = integrators.HeunStochastic(dt=0.5, noise=bad_nz)
    integ.configure()
    with pytest.raises(Exception, match="Got shape"):
        integ.scheme(
            numpy.zeros((2, n_nodes, 1)),
            lambda X, c, lc=0.0: numpy.zeros_like(X),
            0.0,
            0.0,
            0.0,
        )


def test_integrators_clamp_only_non_integrated_state_variable():
    """Clamping only a non-integrated state variable must not crash integration_bound_and_clamp."""
    from tvb.basic.neotraits.api import Final
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator import coupling, models, monitors, simulator

    class NonIntModel(models.Model):
        state_variables = ["v", "aux"]
        non_integrated_variables = ["aux"]
        _nvar = 2
        cvar = numpy.array([0], dtype=numpy.int32)
        stvar = numpy.array([0], dtype=numpy.int32)
        state_variable_range = Final(default={"v": numpy.array([-1.0, 1.0]), "aux": numpy.array([0.0, 1.0])})
        variables_of_interest = Final(default=("v", "aux"))

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            return numpy.zeros_like(state_variables)

        def update_state_variables_before_integration(self, state, coupling, local_coupling=0.0, stimulus=0.0):
            return numpy.copy(state)

    conn = Connectivity(
        weights=numpy.zeros((2, 2)),
        tract_lengths=numpy.zeros((2, 2)),
        region_labels=numpy.array(["R0", "R1"]),
        centres=numpy.zeros((2, 3)),
        speed=numpy.array([4.0]),
    )
    conn.configure()

    sim = simulator.Simulator(
        model=NonIntModel(),
        connectivity=conn,
        coupling=coupling.Linear(a=numpy.array([0.0])),
        integrator=integrators.HeunDeterministic(
            dt=0.5,
            clamped_state_variable_indices=numpy.array([1], dtype=int),
            clamped_state_variable_values=numpy.array([[[0.5]]]),
        ),
        monitors=(monitors.Raw(),),
        simulation_length=1.0,
        backend="python",
    ).configure()
    (_, data), = sim.run()
    assert data.shape == (2, 2, 2, 1)
    numpy.testing.assert_allclose(data[:, 1, :, :], 0.5)


def test_integrators_reconfigure_boundaries_uses_model_indices_idempotently():
    """Remapping boundaries for integrated variables must read bounded_state_variable_indices idempotently."""
    from tvb.basic.neotraits.api import Final
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator import coupling, models, monitors, simulator

    class NonIntLeadingModel(models.Model):
        state_variables = ["aux", "a", "b"]
        non_integrated_variables = ["aux"]
        _nvar = 3
        cvar = numpy.array([1], dtype=numpy.int32)
        stvar = numpy.array([1], dtype=numpy.int32)
        state_variable_range = Final(
            default={
                "aux": numpy.array([0.0, 1.0]),
                "a": numpy.array([-10.0, 10.0]),
                "b": numpy.array([0.0, 1.0]),
            }
        )
        variables_of_interest = Final(default=("a", "b"))

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            assert numpy.all(state_variables[1] <= 1.0), (
                f"b exceeded upper bound during integration stage: {state_variables[1]}"
            )
            return numpy.full_like(state_variables, 5.0)

    model = NonIntLeadingModel()
    model.configure()

    # 1. Calling reconfigure before configure() must not fail on _bounded_integration_state_variable_indices=None
    integ = integrators.HeunDeterministic(
        dt=0.5,
        bounded_state_variable_indices=numpy.array([2], dtype=int),
        state_variable_boundaries=numpy.array([[0.0, 1.0]]),
    )
    integ.reconfigure_boundaries_and_clamping_for_integration_state_variables(model)
    numpy.testing.assert_array_equal(integ._bounded_integration_state_variable_indices, numpy.array([1]))

    # 2. Repeated configure_integration_for_model() must remain idempotent and keep b bounded in dfun
    conn = Connectivity(
        weights=numpy.zeros((1, 1)),
        tract_lengths=numpy.zeros((1, 1)),
        region_labels=numpy.array(["R0"]),
        centres=numpy.zeros((1, 3)),
        speed=numpy.array([4.0]),
    )
    conn.configure()

    sim = simulator.Simulator(
        model=NonIntLeadingModel(),
        connectivity=conn,
        coupling=coupling.Linear(a=numpy.array([0.0])),
        integrator=integ,
        monitors=(monitors.Raw(),),
        simulation_length=0.5,
        backend="python",
        initial_conditions=numpy.array([[[[0.0]], [[2.0]], [[0.5]]]]),
    ).configure()
    sim.configure_integration_for_model()
    numpy.testing.assert_array_equal(integ._bounded_integration_state_variable_indices, numpy.array([1]))
    (_, data), = sim.run()
    numpy.testing.assert_allclose(data[0, :, 0, 0], [4.5, 1.0])


def test_integrators_stimulus_masked_for_non_integrated_variables():
    """Integrator.integrate must mask (nvar, ...) stimulus to state_variable_mask while keeping full stimulus in pre-update."""
    from tvb.basic.neotraits.api import Final
    from tvb.datatypes import connectivity, equations, patterns
    from tvb.simulator import coupling, models, monitors, simulator

    class NonIntStimModel(models.Model):
        state_variables = ["v", "w", "aux"]
        non_integrated_variables = ["aux"]
        _nvar = 3
        cvar = numpy.array([0], dtype=numpy.int32)
        stvar = numpy.array([0], dtype=numpy.int32)
        state_variable_range = Final(
            default={
                "v": numpy.array([-1.0, 1.0]),
                "w": numpy.array([-1.0, 1.0]),
                "aux": numpy.array([0.0, 1.0]),
            }
        )
        variables_of_interest = Final(default=("v", "w", "aux"))

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            return numpy.zeros_like(state_variables)

        def update_state_variables_before_integration(self, state, coupling, local_coupling=0.0, stimulus=0.0):
            if numpy.ndim(stimulus) > 0:
                assert stimulus.shape[0] == self.nvar
            return numpy.copy(state)

    class SingleIntNonIntModel(models.Model):
        state_variables = ["v", "aux"]
        non_integrated_variables = ["aux"]
        _nvar = 2
        cvar = numpy.array([0], dtype=numpy.int32)
        stvar = numpy.array([0], dtype=numpy.int32)
        state_variable_range = Final(
            default={"v": numpy.array([-1.0, 1.0]), "aux": numpy.array([0.0, 1.0])}
        )
        variables_of_interest = Final(default=("v", "aux"))

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            assert state_variables.shape[0] == 1
            return numpy.zeros_like(state_variables)

    conn = connectivity.Connectivity(
        weights=numpy.zeros((2, 2)),
        tract_lengths=numpy.zeros((2, 2)),
        region_labels=numpy.array(["R0", "R1"]),
        centres=numpy.zeros((2, 3)),
        speed=numpy.array([4.0]),
    )
    conn.configure()

    stim = patterns.StimuliRegion(
        temporal=equations.PulseTrain(parameters={"onset": 0.0, "T": 10.0, "tau": 5.0, "amp": 1.0}),
        connectivity=conn,
        weight=numpy.array([1.0, 0.0]),
    )

    for model_cls, exp_shape in ((NonIntStimModel, (2, 3, 2, 1)), (SingleIntNonIntModel, (2, 2, 2, 1))):
        sim = simulator.Simulator(
            model=model_cls(),
            connectivity=conn,
            coupling=coupling.Linear(a=numpy.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=0.5),
            stimulus=stim,
            monitors=(monitors.Raw(),),
            simulation_length=1.0,
            initial_conditions=numpy.zeros((1, model_cls._nvar, 2, 1)),
            backend="python",
        ).configure()
        (_, data), = sim.run()
        assert data.shape == exp_shape
        numpy.testing.assert_allclose(data[:, 0, 0, 0], [0.0, 0.5], rtol=1e-12, atol=1e-12)
        numpy.testing.assert_allclose(data[:, 1:, :, :], 0.0, atol=1e-12)
        numpy.testing.assert_allclose(data[:, 0, 1, 0], 0.0, atol=1e-12)

