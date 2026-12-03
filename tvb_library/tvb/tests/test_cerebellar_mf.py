# -*- coding: utf-8 -*-
"""
Unit tests for the CerebellarMF model and C++ dfun parity.
"""

import numpy as np
import pytest


def _has_cpp_backend():
    """Check whether we can import the C++ backend."""
    try:
        from tvb.simulator.backend.cpp import CppBackend  # noqa: F401
        from tvb.simulator.models.cerebellar_mf import CerebellarMF  # noqa: F401
        return True
    except ImportError:
        return False


def test_cerebellar_mf_numpy_dfun_reasonable_output():
    """Python dfun produces non-trivial finite output for all 4 populations."""
    from tvb.simulator.models.cerebellar_mf import CerebellarMF
    m = CerebellarMF()
    m.external_input_ex_ex = np.array([0.05])
    m.use_legacy_goc_e_e = np.array([False])  # Use fixed GoC for oscillatory drive

    # Test with fixed-point-like initial conditions (Hz scale for this test)
    # Do NOT modify state_variable_range — it's Final and shared across instances
    x = np.array([[0.1], [0.02], [0.2], [0.1], [0.0]])
    # Zero coupling
    c = np.array([[0.0], [0.0]])

    deriv = m.dfun(x, c)

    assert np.all(np.isfinite(deriv)), "dfun produced non-finite values"

    # All populations should produce non-zero derivatives
    for i, name in enumerate(['GrC', 'GoC', 'MLI', 'PC', 'noise']):
        assert abs(deriv[i, 0]) > 0 or name == 'noise', \
            f"{name} derivative is exactly zero"

    # With positive external drive, GrC and GoC should have positive TF output
    x_with_drive = x.copy()
    c_with_drive = np.array([[0.05], [0.02]])  # non-zero mossy + parallel
    deriv_driven = m.dfun(x_with_drive, c_with_drive)
    assert np.all(np.isfinite(deriv_driven)), "dfun produced non-finite values with coupling"


def test_cerebellar_mf_tf_electrotonic_units():
    """Transfer functions return values in kHz range (as per the model convention)."""
    from tvb.simulator.models.cerebellar_mf import CerebellarMF
    m = CerebellarMF()
    m.external_input_ex_ex = np.array([0.05])
    m.use_legacy_goc_e_e = np.array([False])  # Use fixed GoC for non-zero rates

    # GrC TF with typical operating-point inputs
    grc_rate = m.TF_excitatory_grc(
        fe_ext=0.05, fi=0.02, fe=0.0, fi_ext=0.0)
    assert np.isfinite(grc_rate), "GrC TF returned non-finite"
    assert grc_rate >= 0, "GrC TF returned negative rate"

    # GoC TF (with E_e fix, should produce non-zero rates)
    goc_rate = m.TF_inhibitory_goc(
        fe=0.1, fi=0.02, fe_ext=0.05, fi_ext=0.0)
    assert np.isfinite(goc_rate), "GoC TF returned non-finite"
    assert goc_rate >= 0, "GoC TF returned negative rate"

    # MLI TF
    mli_rate = m.TF_inhibitory_mli(
        fe=0.1, fi=0.2, fe_ext=0.02, fi_ext=0.0)
    assert np.isfinite(mli_rate), "MLI TF returned non-finite"

    # PC TF
    pc_rate = m.TF_inhibitory_pc(
        fe=0.1, fi=0.2, fe_ext=0.02, fi_ext=0.0)
    assert np.isfinite(pc_rate), "PC TF returned non-finite"


def test_cerebellar_mf_goc_ee_legacy_and_fixed():
    """GoC excitatory reversal potential follows use_legacy_goc_e_e flag.

    When use_legacy_goc_e_e=True (default): GoC TF uses E_i=-80mV for both
    Ee and Ei (replicating the bug in parallel_crbl.py:583).

    When use_legacy_goc_e_e=False: GoC TF uses E_e=0mV for Ee (the fix),
    making excitatory input depolarizing and unlocking GrC↔GoC feedback.
    """
    from tvb.simulator.models.cerebellar_mf import CerebellarMF

    # Legacy mode (bug): GoC should be effectively silent
    m_legacy = CerebellarMF()
    assert bool(m_legacy.use_legacy_goc_e_e[0]) is True, "Default should be legacy mode"
    rate_legacy = m_legacy.TF_inhibitory_goc(fe=0.1, fi=0.02, fe_ext=0.05, fi_ext=0.0)
    assert np.isfinite(rate_legacy), "Legacy GoC TF returned non-finite"

    # Fixed mode: GoC should produce non-zero rates with excitatory drive
    m_fixed = CerebellarMF()
    m_fixed.use_legacy_goc_e_e = np.array([False])
    assert float(m_fixed.E_e[0]) == 0.0, "E_e should be 0 mV"
    assert float(m_fixed.E_i[0]) == -80.0, "E_i should be -80 mV"
    rate_fixed = m_fixed.TF_inhibitory_goc(fe=0.1, fi=0.02, fe_ext=0.05, fi_ext=0.0)
    assert np.isfinite(rate_fixed), "Fixed GoC TF returned non-finite"
    assert rate_fixed > 0, f"Fixed GoC rate is {rate_fixed} — expected > 0 with excitatory drive"

    # Legacy rate should be lower than fixed rate (GoC silenced by bug)
    assert rate_legacy < rate_fixed, \
        f"Legacy rate ({rate_legacy}) should be < fixed rate ({rate_fixed})"


def test_cerebellar_mf_production_defaults():
    """Default parameters match parallel_crbl_params.py production values."""
    from tvb.simulator.models.cerebellar_mf import CerebellarMF
    m = CerebellarMF()

    assert float(m.alpha_mli[0]) == 5.0, f"alpha_mli should be 5.0, got {m.alpha_mli}"
    assert float(m.alpha_grc[0]) == 2.0
    assert float(m.alpha_goc[0]) == 1.3
    assert float(m.alpha_pc[0]) == 5.0
    assert float(m.tau_OU[0]) == 3.5
    assert float(m.weight_noise[0]) == 4e-3
    assert float(m.external_input_ex_ex[0]) == 0.0
    assert float(m.external_input_in_ex[0]) == 0.0
    assert float(m.frac_mossy[0]) == 1.0
    assert float(m.frac_parallel[0]) == 1.0

    # Initial conditions in kHz (matching production)
    assert float(m.state_variable_range['GrC'][0]) == 500.0
    assert float(m.state_variable_range['GoC'][0]) == 5000.0
    assert float(m.state_variable_range['MLI'][0]) == 15000.0
    assert float(m.state_variable_range['PC'][0]) == 38000.0


@pytest.mark.skipif(
    not _has_cpp_backend(),
    reason="C++ backend not available",
)
def test_cerebellar_mf_cpp_vs_python_dfun():
    """C++-compiled dfun matches Python dfun within float32 tolerance."""
    from tvb.simulator.models.cerebellar_mf import CerebellarMF
    from tvb.simulator.integrators import HeunDeterministic
    from tvb.simulator.mosaic import Subnetwork, NetworkSet
    from tvb.simulator.backend.cpp import CppBackend

    n_nodes = 3
    dt = 1.0

    # --- Single-step Python (Heun, matching C++ HeunDeterministic) ---
    m_py = CerebellarMF()
    m_py.external_input_ex_ex = np.array([0.05])
    m_py.use_legacy_goc_e_e = np.array([False])
    m_py.configure()

    # Initial state: (nvar, n_nodes, 1)
    state_py = np.zeros((5, n_nodes, 1), dtype=np.float64)
    state_py[0, :, 0] = 0.1   # GrC
    state_py[1, :, 0] = 0.02  # GoC
    state_py[2, :, 0] = 0.2   # MLI
    state_py[3, :, 0] = 0.1   # PC

    coupling = np.zeros((2, n_nodes, 1), dtype=np.float64)

    # One Heun step with non-negative firing-rate bounds (matching HeunDeterministic)
    deriv1 = m_py.dfun(state_py, coupling)
    inter = state_py + dt * deriv1
    inter[:4] = np.maximum(inter[:4], 0.0)
    deriv2 = m_py.dfun(inter, coupling)
    state_py_after = state_py + 0.5 * dt * (deriv1 + deriv2)
    state_py_after[:4] = np.maximum(state_py_after[:4], 0.0)
    py_step1 = state_py_after[:4, 0, 0]

    # --- Single-step C++ ---
    m_cpp = CerebellarMF()
    m_cpp.external_input_ex_ex = np.array([0.05])
    m_cpp.use_legacy_goc_e_e = np.array([False])
    m_cpp.variables_of_interest = ('GrC', 'GoC', 'MLI', 'PC')
    m_cpp.configure()

    cereb = Subnetwork(
        name='cerebellum', model=m_cpp,
        scheme=HeunDeterministic(dt=dt),
        nnodes=n_nodes, node_indices=np.arange(n_nodes),
    )
    cereb.projections = []
    cereb.configure()

    nets = NetworkSet(subnets=[cereb], projections=[])
    nets.configure()
    backend = CppBackend()

    init_state = np.zeros((5, n_nodes, 1), dtype=np.float32)
    init_state[0, :, 0] = 0.1
    init_state[1, :, 0] = 0.02
    init_state[2, :, 0] = 0.2
    init_state[3, :, 0] = 0.1

    result = backend.run_network(
        nets, nstep=1, chunk_size=1,
        initial_states=[init_state],
    )
    _, data_cpp, _ = result[0]
    cpp_step1 = data_cpp[0, :, 0, 0]

    py_max = np.max(np.abs(py_step1))

    np.testing.assert_allclose(cpp_step1, py_step1, rtol=1e-4, atol=1e-5)
    assert py_max > 1e-6, "Python step produced trivial output"
    assert np.max(np.abs(cpp_step1)) > 1e-6, "C++ step produced trivial output"
