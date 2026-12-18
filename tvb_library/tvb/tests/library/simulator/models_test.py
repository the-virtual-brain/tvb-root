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
Test for tvb.simulator.models module

.. moduleauthor:: Paula Sanz Leon <paula@tvb.invalid>

"""
import importlib.util

import numpy
from tvb.basic.neotraits.api import Final, List
from tvb.simulator import models
from tvb.simulator.models.base import Model
from tvb.tests.library.base_testcase import BaseTestCase


class ModelTestBounds(Model):
    # Used for phase-plane axis ranges and to bound random initial() conditions.
    state_variable_boundaries = Final(
        label="State Variable boundaries [lo, hi]",
        default={"x1": numpy.array([0.0, 1.0]),
                 "x2": numpy.array([None, 1.0]),
                 "x3": numpy.array([0.0, None]),
                 "x4": numpy.array([-numpy.inf, numpy.inf])
                 },
        doc="""The values for each state-variable should be set to encompass
            the boundaries of the dynamic range of that state-variable. Set None for one-sided boundaries""")

    variables_of_interest = List(
        of=str,
        label="Variables watched by Monitors",
        choices=('x1', 'x2', 'x3', 'x4', 'x5'),
        default=('x1', 'x2', 'x3', 'x4', 'x5'),
        doc="""default state variables to be monitored""")

    state_variables = ['x1', 'x2', 'x3', 'x4', 'x5']

    state_variable_range = Final(
        default={
            "x1": numpy.array([-1.0, 2.0]),
            "x2": numpy.array([-1.0, 2.0]),
            "x3": numpy.array([-1.0, 2.0]),
            "x4": numpy.array([-1.0, 2.0]),
            "x5": numpy.array([-1.0, 2.0])
        })
    _nvar = 5
    cvar = numpy.array([0], dtype=numpy.int32)

    def dfun(self, state, node_coupling, local_coupling=0.0):
        return 0.0 * state


class ModelTestUpdateVariables(Model):
    variables_of_interest = List(
        of=str,
        label="Variables watched by Monitors",
        choices=('x1', 'x2', 'x3', 'x4', 'x5'),
        default=('x1', 'x2', 'x3', 'x4', 'x5'),
        doc="""default state variables to be monitored""")

    state_variables = ['x1', 'x2', 'x3', 'x4', 'x5']

    non_integrated_variables = ['x4', 'x5']

    state_variable_range = Final(
        default={
            "x1": numpy.array([-1.0, 2.0]),
            "x2": numpy.array([-1.0, 2.0]),
            "x3": numpy.array([-1.0, 2.0]),
            "x4": numpy.array([-1.0, 2.0]),
            "x5": numpy.array([-1.0, 2.0])
        })
    _nvar = 5
    cvar = numpy.array([0], dtype=numpy.int32)

    def dfun(self, integrated_variables, node_coupling, local_coupling=0.0):
        return 0.0 * integrated_variables

    def update_state_variables_before_integration(self, state, coupling, local_coupling=0.0, stimulus=0.0):
        new_state = numpy.copy(state)
        new_state[3] = state[3] + state[0]
        new_state[4] = state[4] + state[1] + state[2]
        return state

    def update_state_variables_after_integration(self, state):
        new_state = numpy.copy(state)
        new_state[3] = state[3] - state[0]
        new_state[4] = state[4] - state[1] - state[2]
        return state


class ModelTestUpdateVariablesBounds(ModelTestUpdateVariables, ModelTestBounds):
    pass


class TestModels(BaseTestCase):
    """
    Define test cases for models:
        - initialise each class
        - check that initial conditions are always in range

    """

    @staticmethod
    def _validate_initialization(model, expected_sv, expected_modes=1):

        model.configure()
        dt = 2 ** -4
        history_shape = (1, model._nvar, 1, model.number_of_modes)
        model_ic = model.initial(dt, history_shape)
        assert expected_sv == model._nvar
        assert expected_modes == model.number_of_modes

        svr = model.state_variable_range
        sv = model.state_variables
        for i, (lo, hi) in enumerate([svr[sv[i]] for i in range(model._nvar)]):
            for val in model_ic[:, i, :].flatten():
                assert (lo < val < hi)

        state = numpy.zeros((expected_sv, 10, model.number_of_modes))
        obser = model.observe(state)
        assert (len(model.variables_of_interest), 10, model.number_of_modes) == obser.shape
        return state, obser

    def test_sv_boundaries_setup(self):
        model = ModelTestBounds()
        model.configure()
        min_float = numpy.finfo("double").min
        max_float = numpy.finfo("double").max
        min_positive = 1.0 / numpy.finfo("single").max
        state_variable_boundaries = \
            {"x1": numpy.array([0.0, 1.0]),
             "x2": numpy.array([min_float, 1.0]),
             "x3": numpy.array([0.0, max_float]),
             "x4": numpy.array([min_float, max_float])}
        for sv, sv_bounds in state_variable_boundaries.items():
            assert numpy.allclose(sv_bounds, model.state_variable_boundaries[sv], min_positive)

    def test_stvar_init(self):
        model = ModelTestBounds()
        model.configure()
        numpy.testing.assert_array_equal(model.stvar, model.cvar)

        model = ModelTestBounds()
        model.stvar=numpy.r_[1,3]
        model.configure()
        numpy.testing.assert_array_equal(model.stvar, numpy.r_[1,3])

    def _test_steady_state(self, model, fp):
        "test that model produces a given fixed point"
        if fp.ndim == 1:
            fp = fp.reshape((-1, 1))
        init = numpy.zeros(fp.shape)
        for i, (lo, hi) in enumerate(model.state_variable_range.values()):
            init[i, :] = (hi + lo) / 2.0
        t, y = model.stationary_trajectory(initial_conditions=init, n_step=2000, dt=0.01)
        assert y.shape == (201, fp.shape[0], 1, fp.shape[1])
        y = y[:, :, 0]
        # test we're converging to fixed point
        rfp = numpy.sqrt(numpy.sum(numpy.sum((y[-1] - y)**2,axis=1),axis=1))
        dr = rfp[-20:] / (rfp[-21:-1] + 1e-9)
        assert (dr < 1.0).all()
        # and it should be close to what we expect / fix
        numpy.testing.assert_allclose(y[-1], fp, 1e-6, 1e-3)

    def test_wilson_cowan(self):
        """
        Default parameters are taken from figure 4 of [WC_1972]_, pag. 10
        """
        model = models.WilsonCowan()
        self._validate_initialization(model, 2)
        self._test_steady_state(model, numpy.r_[0.461, 0.243])

    def test_g2d(self):
        """
        Default parameters:

        +---------------------------+
        |  SanzLeonetAl  2013       |
        +--------------+------------+
        |Parameter     |  Value     |
        +==============+============+
        | a            |    - 0.5   |
        +--------------+------------+
        | b            |    -10.0   |
        +--------------+------------+
        | c            |      0.0   |
        +--------------+------------+
        | d            |      0.02  |
        +--------------+------------+
        | I            |      0.0   |
        +--------------+------------+
        |* excitable regime if      |
        |* intrinsic frequency is   |
        |  approx 10 Hz             |
        +---------------------------+


        """
        model = models.Generic2dOscillator()
        state, obser = self._validate_initialization(model, 2)
        numpy.testing.assert_allclose(obser[0], state[0])
        self._test_steady_state(model, numpy.r_[ 1.048535, -4.507975])

    def test_g2d_voi(self):
        model = models.Generic2dOscillator(
            variables_of_interest=('W', 'V - W')
        )
        (V, W), (voi_W, voi_WmV) = self._validate_initialization(model, 2)
        numpy.testing.assert_allclose(voi_W, W)
        numpy.testing.assert_allclose(voi_WmV, W - V)

    def test_jansen_rit(self):
        """
        """
        model = models.JansenRit()
        self._validate_initialization(model, 6)
        self._test_steady_state(model,
                numpy.r_[1.105518e-02, 4.790847e+00, 8.826628e-01, 
                         1.308187e-03, 2.367387e-01, 6.615113e-02])

    def test_sj2d(self):
        """
        """
        model = models.ReducedSetFitzHughNagumo()
        self._validate_initialization(model, 4, 3)
        fp = numpy.array([
            [-1.228146,  0.677939,  1.541479],
            [-0.953419,  0.384293,  0.907564],
            [-1.346946, -0.351683,  1.762915],
            [-1.03536 , -0.293471,  0.536003]])
        self._test_steady_state(model, fp)

    def test_sj3d(self):
        """
        """
        model = models.ReducedSetHindmarshRose()
        self._validate_initialization(model, 6, 3)
        fp = numpy.array([
            [-2.154452, -1.387575, -2.018075],
            [-24.581927, -18.522624, -21.449834],
            [5.094243, 5.094284, 5.161934],
            [-2.145466, -1.405172, -2.000391],
            [-24.353387, -19.002245, -21.028078],
            [5.119597, 5.096642, 5.199867],
            ])
        self._test_steady_state(model, fp)

    def test_reduced_wong_wang(self):
        """
        """
        model = models.ReducedWongWang()
        self._validate_initialization(model, 1)
        self._test_steady_state(model, numpy.r_[0.452846])

    def test_deco_balanced_exc_inh(self):
        """
        """
        model = models.DecoBalancedExcInh()
        self._validate_initialization(model, 2)
        self._test_steady_state(model, numpy.r_[0.416673, 0.078865])

    def test_zetterberg_jansen(self):
        """
        """
        model = models.ZetterbergJansen()
        self._validate_initialization(model, 12)

    def test_epileptor(self):
        """
        """
        model = models.Epileptor()
        self._validate_initialization(model, 6)

    def test_hopfield(self):
        """
        """
        model = models.Hopfield()
        self._validate_initialization(model, 2)

    def test_kuramoto(self):
        """
        """
        model = models.Kuramoto()
        self._validate_initialization(model, 1)

    def test_larter(self):
        """
        """
        model = models.LarterBreakspear()
        self._validate_initialization(model, 3)

    def test_linear(self):
        model = models.Linear()
        self._validate_initialization(model, 1)

    def test_ww(self):
        model = models.ReducedWongWang()
        self._validate_initialization(model, 1)

        model = models.ReducedWongWangExcInh()
        self._validate_initialization(model, 2)

    def test_infinite_theta(self):
        model = models.MontbrioPazoRoxin()
        self._validate_initialization(model, 2)

        model = models.CoombesByrne()
        self._validate_initialization(model, 4)
        
        model = models.CoombesByrne2D()
        self._validate_initialization(model, 2)
        
        model = models.GastSchmidtKnosche_SD()
        self._validate_initialization(model, 4)

        model = models.GastSchmidtKnosche_SF()
        self._validate_initialization(model, 4)

        model = models.DumontGutkin()
        self._validate_initialization(model, 8)

    def test_gast_solla_kennedy(self):
        model = models.GastSollaKennedy()
        # two populations (RS excitatory + FS inhibitory), 4 state variables each
        self._validate_initialization(model, 8)

    def test_kionex_numpy_numba_equivalence(self):
        """
        Verify that KIonEx._numpy_dfun and KIonEx.dfun (numba backend) produce
        identical derivatives for the same inputs, covering both branches of the
        piecewise V <= Vstar / V > Vstar conditional.
        """
        from tvb.simulator.models.k_ion_exchange import KIonEx

        model = KIonEx()
        model.configure()

        # 4 nodes: first two have V below Vstar (default -31 mV), last two above.
        # DKi and Kg are kept small so K_o = K_o0 - beta*DKi + Kg stays positive,
        # avoiding log-domain errors (K_o0 = 4.8, beta = 3).
        n_nodes = 4
        rng = numpy.random.default_rng(42)
        sv = numpy.array([
            rng.uniform(0.01, 0.8, n_nodes),           # x  (must be > 0)
            numpy.array([-50.0, -40.0, -25.0, -20.0]), # V  (straddles Vstar=-31)
            rng.uniform(0.1, 0.9, n_nodes),            # n
            rng.uniform(-1.0, -0.01, n_nodes),         # DKi  (small so K_o stays > 0)
            rng.uniform(-0.5, 0.5, n_nodes),           # Kg
        ])  # shape (5, n_nodes)

        coupling = rng.uniform(0.0, 2.0, (1, n_nodes))  # shape (1, n_nodes)

        numpy_result = model._numpy_dfun(sv, coupling)  # shape (5, n_nodes)

        x_full = sv[:, :, numpy.newaxis]        # shape (5, n_nodes, 1)
        c_full = coupling[:, :, numpy.newaxis]  # shape (1, n_nodes, 1)
        numba_result = model.dfun(x_full, c_full)  # shape (5, n_nodes, 1)

        numpy.testing.assert_allclose(
            numpy_result, numba_result[:, :, 0],
            rtol=1e-10, atol=1e-12,
            err_msg="numpy and numba dfun disagree — check piecewise branches and coupling term"
        )

    def test_kionex_local_self_excitation_term(self):
        """
        Regression test for the missing local self-excitation term Jr*(E-V).

        The KIonEx drift for V must carry a local (within-node) synaptic
        self-excitation J*r*(E-V), where J is the mean synaptic weight
        (model parameter ``J``) and r = R_minus*x/pi is the population firing
        rate.  Because the structural connectivity has a zero diagonal, this
        term can NOT arrive through the coupling matrix and must be added
        explicitly to the V-derivative.

        Discriminating check: the Jr(E-V) term is the ONLY place in dV/dt
        where J appears, and it is independent of Coupling_Term.  So for a
        fixed state and zero coupling, increasing J from J1 to J2 must change
        dV/dt by exactly (J2 - J1)*r*(E-V).  On the pre-fix implementation
        J does not appear in dV/dt at all, the difference is 0, and the
        assertion below fails.  The numba/codegen path is checked as well, so
        a fix applied to only one of the three drift definitions also fails.
        """
        from tvb.simulator.models.k_ion_exchange import KIonEx

        n_nodes = 4
        rng = numpy.random.default_rng(7)
        sv = numpy.array([
            rng.uniform(0.01, 0.8, n_nodes),           # x
            numpy.array([-50.0, -40.0, -25.0, -20.0]), # V, straddles Vstar=-31
            rng.uniform(0.1, 0.9, n_nodes),            # n
            rng.uniform(-1.0, -0.01, n_nodes),         # DKi (keeps K_o > 0)
            rng.uniform(-0.5, 0.5, n_nodes),           # Kg
        ])  # shape (5, n_nodes)

        coupling_zero = numpy.zeros((1, n_nodes))

        J1 = numpy.array([0.1])
        J2 = numpy.array([0.2])

        m1 = KIonEx(J=J1)
        m1.configure()
        m2 = KIonEx(J=J2)
        m2.configure()

        d1 = m1._numpy_dfun(sv, coupling_zero)[1]
        d2 = m2._numpy_dfun(sv, coupling_zero)[1]

        # r = R_minus*x/pi is J-independent; predicted change of dV/dt.
        R_minus = float(m1.R_minus[0])
        E = float(m1.E[0])
        x, V = sv[0], sv[1]
        r = R_minus * x / numpy.pi
        expected = (float(J2[0]) - float(J1[0])) * r * (E - V)

        # (a) non-degeneracy: the predicted delta must be clearly non-zero,
        #     otherwise the test would be vacuous.
        assert numpy.all(numpy.abs(expected) > 1e-6), (
            "test configuration degenerate: (J2-J1)*r*(E-V) is ~0"
        )

        # (b) THE regression check: J must enter dV/dt through J*r*(E-V).
        numpy.testing.assert_allclose(
            d2 - d1, expected, rtol=1e-10, atol=1e-12,
            err_msg="dV/dt does not depend on J through the local "
                    "self-excitation term J*r*(E-V); it is missing from the "
                    "KIonEx drift for V"
        )

        # (c) the numba njit dfun and the state_variable_dfuns codegen string
        #     must carry the same term (J must change the numba derivative).
        x_full = sv[:, :, numpy.newaxis]
        c_zero = coupling_zero[:, :, numpy.newaxis]
        n2 = m2.dfun(x_full, c_zero)[1, :, 0]
        n1 = m1.dfun(x_full, c_zero)[1, :, 0]
        numpy.testing.assert_allclose(
            n2 - n1, expected, rtol=1e-10, atol=1e-12,
            err_msg="numba dfun does not carry the local self-excitation "
                    "J*r*(E-V)"
        )
        # ... and the generated V-drift string must mention the term.
        assert "J*r*(E-V)" in m1.state_variable_dfuns["V"], (
            "state_variable_dfuns['V'] (numba/mosaic codegen source) is "
            "missing the local self-excitation term J*r*(E-V)"
        )

        # (d) the numpy reference and the numba dfun must agree node-for-node
        #     with the local term present.
        numpy.testing.assert_allclose(
            n2, d2, rtol=1e-10, atol=1e-12,
            err_msg="numpy and numba dfun disagree once Jr(E-V) is present"
        )


def test_kionex_python_matches_cpp_on_nonpositive_concentrations():
    from tvb.simulator.models.k_ion_exchange import KIonEx

    model = KIonEx()
    model.configure()

    # Valid state inside KIonEx.state_variable_range where K_o <= 0 (node 0)
    # plus negative K_i / Na_o (nodes 1, 2) and genuine NaN propagation (node 3).
    x = numpy.array(
        [
            [0.5, 0.3, 0.3, 0.3],
            [-40.0, -58.0, -58.0, numpy.nan],
            [0.5, 0.3, 0.3, 0.3],
            [-2.0, -150.0, 25.0, -3.5],
            [-12.5, 0.0, -30.0, -11.0],
        ],
        dtype=numpy.float64,
    )[:, :, numpy.newaxis]
    c = numpy.zeros((1, 4, 1), dtype=numpy.float64)

    dx_np = model._numpy_dfun(x[:, :, 0], c[:, :, 0])
    dx_dfun = model.dfun(x, c)[:, :, 0]
    assert numpy.all(numpy.isfinite(dx_np[:, :3]))
    assert numpy.isnan(dx_np[1, 3])
    numpy.testing.assert_allclose(dx_dfun, dx_np, rtol=1e-12, atol=1e-12, equal_nan=True)

    try:
        from tvb.simulator.backend.cpp import eval_model_dfun
    except ImportError:
        eval_model_dfun = None
    if eval_model_dfun is not None:
        dx_cpp = eval_model_dfun(model, x, c)[:, :, 0]
        numpy.testing.assert_allclose(
            dx_np[:, :3], dx_cpp[:, :3], rtol=1e-4, atol=1e-4
        )
        assert numpy.isnan(dx_cpp[1, 3])


def test_models_epileptor_codim3_per_node_branch_and_modification():
    from tvb.datatypes import connectivity
    from tvb.simulator import coupling, integrators, monitors, simulator
    from tvb.simulator.models.epileptorcodim3 import (
        EpileptorCodim3,
        EpileptorCodim3SlowMod,
    )

    n_nodes = 3
    w = numpy.array([[0.0, 0.2, 0.1], [0.2, 0.0, 0.3], [0.1, 0.3, 0.0]])
    d = numpy.array([[0.0, 4.0, 6.0], [4.0, 0.0, 5.0], [6.0, 5.0, 0.0]])
    N_nodes = numpy.array([1, 2, 3])
    mod_nodes = numpy.array([True, False, True])

    for cls in (EpileptorCodim3, EpileptorCodim3SlowMod):
        conn_py = connectivity.Connectivity(
            weights=w.copy(),
            tract_lengths=d.copy(),
            speed=numpy.array([4.0]),
            region_labels=numpy.array(["r0", "r1", "r2"]),
            centres=numpy.zeros((n_nodes, 3)),
        )
        m_py = cls(N=N_nodes.copy(), modification=mod_nodes.copy())
        conn_py.configure()
        conn_py.set_idelays(0.05)
        ic = numpy.broadcast_to(
            numpy.linspace(-0.2, 0.3, m_py.nvar)[None, :, None, None],
            (int(conn_py.horizon), m_py.nvar, n_nodes, 1),
        ).copy()

        sim_py = simulator.Simulator(
            model=m_py,
            connectivity=conn_py,
            coupling=coupling.Linear(a=numpy.array([0.05])),
            integrator=integrators.HeunDeterministic(dt=0.05),
            monitors=(monitors.Raw(),),
            initial_conditions=ic.copy(),
            simulation_length=0.25,
            backend="python",
        ).configure()

        [(t_py, y_py)] = sim_py.run()
        assert y_py.shape[2] == n_nodes

        # Verify each node's 1-step dfun matches a uniform scalar model with that node's (N, modification).
        sv = sim_py.current_state.copy()
        c_in = numpy.full((1, n_nodes, 1), 0.1)
        deriv_vec = m_py.dfun(sv, c_in)
        for idx in range(n_nodes):
            m_scalar = cls(
                N=numpy.array([int(N_nodes[idx])]),
                modification=numpy.array([bool(mod_nodes[idx])]),
            )
            m_scalar.configure()
            deriv_i = m_scalar.dfun(sv[:, idx : idx + 1, :], c_in[:, idx : idx + 1, :])
            numpy.testing.assert_allclose(
                deriv_vec[:, idx : idx + 1, :],
                deriv_i,
                rtol=1e-12,
                atol=1e-12,
            )

        if importlib.util.find_spec("tvb.simulator.backend.cpp._cpp") is not None:
            conn_cpp = connectivity.Connectivity(
                weights=w.copy(),
                tract_lengths=d.copy(),
                speed=numpy.array([4.0]),
                region_labels=numpy.array(["r0", "r1", "r2"]),
                centres=numpy.zeros((n_nodes, 3)),
            )
            sim_cpp = simulator.Simulator(
                model=cls(N=N_nodes.copy(), modification=mod_nodes.copy()),
                connectivity=conn_cpp,
                coupling=coupling.Linear(a=numpy.array([0.05])),
                integrator=integrators.HeunDeterministic(dt=0.05),
                monitors=(monitors.Raw(),),
                initial_conditions=ic.copy(),
                simulation_length=0.25,
                backend="cpp",
            ).configure()
            [(t_cpp, y_cpp)] = sim_cpp.run()
            numpy.testing.assert_allclose(t_py, t_cpp, rtol=1e-9, atol=1e-9)
            numpy.testing.assert_allclose(y_py, y_cpp, rtol=1e-4, atol=1e-4)


def test_models_epileptor_and_epileptor2d_per_node_modification():
    from tvb.datatypes import connectivity
    from tvb.simulator import coupling, integrators, monitors, simulator
    from tvb.simulator.models.epileptor import Epileptor, Epileptor2D

    n_nodes = 3
    w = numpy.array([[0.0, 0.2, 0.1], [0.2, 0.0, 0.3], [0.1, 0.3, 0.0]])
    d = numpy.array([[0.0, 4.0, 6.0], [4.0, 0.0, 5.0], [6.0, 5.0, 0.0]])
    mod_nodes = numpy.array([True, False, True])

    for cls in (Epileptor, Epileptor2D):
        m_probe = cls()
        m_probe.configure()
        ic = numpy.broadcast_to(
            numpy.linspace(-0.8, 0.4, m_probe.nvar)[None, :, None, None],
            (4, m_probe.nvar, n_nodes, 1),
        ).copy()

        def _make_sim(backend):
            conn = connectivity.Connectivity(
                weights=w.copy(),
                tract_lengths=d.copy(),
                speed=numpy.array([4.0]),
                region_labels=numpy.array(["r0", "r1", "r2"]),
                centres=numpy.zeros((n_nodes, 3)),
            )
            return simulator.Simulator(
                model=cls(modification=mod_nodes.copy()),
                connectivity=conn,
                coupling=coupling.Linear(a=numpy.array([0.05])),
                integrator=integrators.HeunDeterministic(dt=0.05),
                monitors=(monitors.Raw(),),
                initial_conditions=ic.copy(),
                simulation_length=0.25,
                backend=backend,
            ).configure()

        sim_py = _make_sim("python")
        [(t_py, y_py)] = sim_py.run()
        if importlib.util.find_spec("tvb.simulator.backend.cpp._cpp") is not None:
            sim_cpp = _make_sim("cpp")
            [(t_cpp, y_cpp)] = sim_cpp.run()
            numpy.testing.assert_allclose(t_py, t_cpp, rtol=1e-12, atol=1e-12)
            numpy.testing.assert_allclose(y_py, y_cpp, rtol=1e-4, atol=1e-4)

        sv = sim_py.current_state.copy()
        c_in = numpy.full((len(m_probe.cvar), n_nodes, 1), 0.1)
        deriv_vec = sim_py.model.dfun(sv, c_in)
        for idx in range(n_nodes):
            m_scalar = cls(modification=numpy.array([bool(mod_nodes[idx])]))
            m_scalar.configure()
            deriv_i = m_scalar.dfun(sv[:, idx : idx + 1, :], c_in[:, idx : idx + 1, :])
            numpy.testing.assert_allclose(
                deriv_vec[:, idx : idx + 1, :],
                deriv_i,
                rtol=1e-12,
                atol=1e-12,
            )


def test_models_reduced_set_per_node_derived_parameters():
    from tvb.datatypes import connectivity
    from tvb.simulator import coupling, integrators, monitors, simulator
    from tvb.simulator.models.stefanescu_jirsa import (
        ReducedSetFitzHughNagumo,
        ReducedSetHindmarshRose,
    )

    # 1. Node-mode cross-broadcast when n_nodes == number_of_modes (3)
    c_3 = numpy.array([[1.0], [2.0], [3.0]])
    r_3 = numpy.array([[0.002], [0.006], [0.010]])
    rhr3 = ReducedSetHindmarshRose(c=c_3, r=r_3)
    rhr3.configure()
    assert rhr3.c_i.shape == (3, 3)
    assert rhr3.h_i.shape == (3, 3)
    assert rhr3.m_i.shape == (3, 3)
    assert rhr3.n_i.shape == (3, 3)

    a_3 = numpy.array([[0.1], [0.5], [0.9]])
    rfhn3 = ReducedSetFitzHughNagumo(a=a_3)
    rfhn3.configure()
    assert rfhn3.m_i.shape == (3, 3)
    assert rfhn3.n_i.shape == (3, 3)

    rng = numpy.random.default_rng(11)
    sv_hr3 = rng.uniform(-0.2, 0.2, (6, 3, 3))
    c_hr3 = numpy.zeros((1, 3, 3))
    d_hr3 = rhr3.dfun(sv_hr3, c_hr3)
    for idx in range(3):
        m_i = ReducedSetHindmarshRose(
            c=numpy.array([float(c_3[idx, 0])]),
            r=numpy.array([float(rhr3.r.ravel()[idx])]),
        )
        m_i.configure()
        numpy.testing.assert_allclose(
            d_hr3[:, idx : idx + 1, :],
            m_i.dfun(sv_hr3[:, idx : idx + 1, :], c_hr3[:, idx : idx + 1, :]),
            rtol=1e-12,
            atol=1e-12,
        )

    sv_fhn3 = rng.uniform(-0.2, 0.2, (4, 3, 3))
    c_fhn3 = numpy.zeros((1, 3, 3))
    d_fhn3 = rfhn3.dfun(sv_fhn3, c_fhn3)
    for idx in range(3):
        m_i = ReducedSetFitzHughNagumo(a=numpy.array([float(a_3[idx, 0])]))
        m_i.configure()
        numpy.testing.assert_allclose(
            d_fhn3[:, idx : idx + 1, :],
            m_i.dfun(sv_fhn3[:, idx : idx + 1, :], c_fhn3[:, idx : idx + 1, :]),
            rtol=1e-12,
            atol=1e-12,
        )

    # 2. n_nodes != number_of_modes (4 nodes) in Simulator(backend='python') for both 1D and (4, 1) params
    w = numpy.ones((4, 4)) - numpy.eye(4)
    for model_inst in (
        ReducedSetHindmarshRose(
            a=numpy.array([0.8, 0.9, 1.0, 1.1]),
            c=numpy.array([[1.0], [2.0], [3.0], [4.0]]),
            r=numpy.array([0.002, 0.004, 0.006, 0.008]),
            d=numpy.array([[4.0], [4.5], [5.0], [5.5]]),
        ),
        ReducedSetFitzHughNagumo(a=numpy.array([[0.1], [0.3], [0.5], [0.7]])),
    ):
        conn = connectivity.Connectivity(
            weights=w * 0.05,
            tract_lengths=w * 4.0,
            speed=numpy.array([4.0]),
            region_labels=numpy.array(["r0", "r1", "r2", "r3"]),
            centres=numpy.zeros((4, 3)),
        )
        conn.configure()
        conn.set_idelays(0.05)
        ic = numpy.zeros((int(conn.horizon), model_inst.nvar, 4, 3), dtype=numpy.float64)
        sim = simulator.Simulator(
            model=model_inst,
            connectivity=conn,
            coupling=coupling.Linear(a=numpy.array([0.05])),
            integrator=integrators.HeunDeterministic(dt=0.05),
            monitors=(monitors.Raw(),),
            initial_conditions=ic,
            simulation_length=0.2,
            backend="python",
        ).configure()
        [(t, y)] = sim.run()
        assert y.shape == (4, len(model_inst.variables_of_interest), 4, 3)
        assert numpy.all(numpy.isfinite(y))


def test_wilson_cowan_per_node_shift_sigmoid_parity():
    from tvb.datatypes import connectivity
    from tvb.simulator import coupling, integrators, monitors, simulator
    from tvb.simulator.models.wilson_cowan import WilsonCowan

    shift_nodes = numpy.array([True, False])
    m_vec = WilsonCowan(shift_sigmoid=shift_nodes.reshape(-1, 1))
    m_vec.configure()

    sv = numpy.array([[[0.5], [0.5]], [[0.2], [0.2]]])
    c_in = numpy.zeros((2, 2, 1))
    deriv_vec = m_vec.dfun(sv, c_in)
    for idx, flag in enumerate(shift_nodes):
        m_scalar = WilsonCowan(shift_sigmoid=numpy.array([bool(flag)]))
        m_scalar.configure()
        deriv_i = m_scalar.dfun(sv[:, idx : idx + 1, :], c_in[:, idx : idx + 1, :])
        numpy.testing.assert_allclose(
            deriv_vec[:, idx : idx + 1, :],
            deriv_i,
            rtol=1e-12,
            atol=1e-12,
        )

    w = numpy.array([[0.0, 0.2], [0.2, 0.0]])
    d = numpy.array([[0.0, 4.0], [4.0, 0.0]])
    ic = numpy.broadcast_to(
        numpy.array([0.4, 0.2])[None, :, None, None], (4, 2, 2, 1)
    ).copy()

    def _make_sim(backend):
        conn = connectivity.Connectivity(
            weights=w.copy(),
            tract_lengths=d.copy(),
            speed=numpy.array([4.0]),
            region_labels=numpy.array(["r0", "r1"]),
            centres=numpy.zeros((2, 3)),
        )
        return simulator.Simulator(
            model=WilsonCowan(shift_sigmoid=shift_nodes.copy()),
            connectivity=conn,
            coupling=coupling.Linear(a=numpy.array([0.05])),
            integrator=integrators.HeunDeterministic(dt=0.05),
            monitors=(monitors.Raw(),),
            initial_conditions=ic.copy(),
            simulation_length=0.25,
            backend=backend,
        ).configure()

    [(t_py, y_py)] = _make_sim("python").run()
    if importlib.util.find_spec("tvb.simulator.backend.cpp._cpp") is not None:
        [(t_cpp, y_cpp)] = _make_sim("cpp").run()
        numpy.testing.assert_allclose(t_py, t_cpp, rtol=1e-12, atol=1e-12)
        numpy.testing.assert_allclose(y_py, y_cpp, rtol=1e-5, atol=1e-5)


def test_models_stationary_trajectory_3d_coupling():
    m = models.Generic2dOscillator()
    m.configure()
    ic = numpy.array([[0.1], [-0.2]], dtype=numpy.float64)
    ic_orig = ic.copy()
    c_3d = numpy.array([[[0.0]], [[0.5]]], dtype=numpy.float64)

    ts, ys = m.stationary_trajectory(
        coupling=c_3d,
        initial_conditions=ic,
        n_step=10,
        n_skip=2,
        dt=0.05,
    )
    numpy.testing.assert_array_equal(ic, ic_orig)
    assert ts.shape == (6,)
    assert ys.shape == (2, 6, 2, 1, 1)
    for idx in range(2):
        ts_i, ys_i = m.stationary_trajectory(
            coupling=c_3d[idx],
            initial_conditions=ic_orig.copy(),
            n_step=10,
            n_skip=2,
            dt=0.05,
        )
        numpy.testing.assert_allclose(ts, ts_i, rtol=0.0, atol=1e-12)
        numpy.testing.assert_allclose(ys[idx], ys_i, rtol=0.0, atol=1e-12)
    assert not numpy.allclose(ys[0], ys[1])

