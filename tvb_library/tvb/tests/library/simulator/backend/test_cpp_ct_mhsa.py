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

"""Parity, Spec §6.4, persistent CppSession, and live monitor tests for CorticoThalamicMHSA."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, monitors, simulator
from tvb.simulator.backend.cpp._cpp import ir
from tvb.simulator.mosaic import IntraProjection, NetworkSet, Simulator as MosaicSimulator, Subnetwork
from tvb.simulator.models import CorticoThalamicMHSA, VariationalConnectivity
from tvb.simulator.models.ct_mhsa import make_apical_matrix


def _make_ct_model(
    n_nodes: int = 4,
    *,
    n_heads: int = 2,
    d_k: int = 8,
    d_v: int = 8,
    d_model: int = 16,
    act: str = "relu",
    per_region_weights: bool = True,
    use_ln: bool = False,
    sigma_a: float = 0.0,
    lam: float = 0.4,
    leak: float = 0.05,
    tau: float = 0.0,
    tau_y: float = 0.0,
    input_sat: float = 3.0,
    seed: int = 7,
) -> CorticoThalamicMHSA:
    rng = np.random.RandomState(seed)
    prefix = (n_nodes, n_heads) if per_region_weights else (n_heads,)
    wq = (rng.randn(*prefix, d_model, d_k) / np.sqrt(d_model)).astype(np.float32)
    wk = (rng.randn(*prefix, d_model, d_k) / np.sqrt(d_model)).astype(np.float32)
    wv = (rng.randn(*prefix, d_model, d_v) / np.sqrt(d_model)).astype(np.float32)
    wy = (rng.randn(*prefix, d_v, d_model) / np.sqrt(d_v)).astype(np.float32)
    w_eeg = (rng.randn(d_model) / np.sqrt(d_model)).astype(np.float32)
    w_bw = (rng.randn(d_model) * (0.2 / np.sqrt(d_model))).astype(np.float32)
    m = CorticoThalamicMHSA(
        n_heads=n_heads,
        d_k=d_k,
        d_v=d_v,
        d_model=d_model,
        lam=np.array([lam]),
        leak=np.array([leak]),
        tau=np.array([tau]),
        tau_y=np.array([tau_y]),
        act=act,
        use_ln=np.array([1.0 if use_ln else 0.0]),
        sigma_a=sigma_a,
        per_region_weights=per_region_weights,
        input_sat=np.array([input_sat]),
        W_Q=wq,
        W_K=wk,
        W_V=wv,
        W_Y=wy,
        A=make_apical_matrix(sigma_a, d_k, n_heads),
        w_eeg=w_eeg,
        w_bw=w_bw,
    )
    m.configure()
    return m


def _make_var_conn(n: int = 4, *, dt: float = 5.0, causal_lags: bool = True, seed: int = 11) -> VariationalConnectivity:
    rng = np.random.RandomState(seed)
    w = rng.uniform(0.02, 0.15, size=(n, n)).astype(np.float64)
    np.fill_diagonal(w, 0.0)
    tl = rng.choice([25.0, 60.0, 110.0], size=(n, n)).astype(np.float64)
    vc = VariationalConnectivity(
        weights=w,
        tract_lengths=tl,
        speed=np.array([10.0]),
        region_labels=np.array([f"R{i}" for i in range(n)]),
        centres=rng.randn(n, 3).astype(np.float64) * 20.0,
        causal_lags=causal_lags,
    )
    vc.configure()
    vc.set_idelays(dt)
    return vc


def test_spec_64_apical_identity_leak_zero_and_contractive_stability():
    # 1. Apical identity when sigma_a = 0
    A_id = make_apical_matrix(0.0, d_k=12, n_heads=3)
    assert A_id.shape == (3, 12, 12)
    for h in range(3):
        np.testing.assert_allclose(A_id[h], np.eye(12, dtype=np.float32), atol=1e-7)

    # 2. Lossless retention when leak = 0 and tau <= 0 after a silent step
    m = _make_ct_model(n_nodes=3, n_heads=1, d_k=8, d_v=8, d_model=16, leak=0.0, lam=0.5, tau=0.0, input_sat=0.0)
    state = np.zeros((m.nvar, 3, 1), dtype=np.float64)
    coup_active = np.random.RandomState(3).randn(16, 3, 1) * 0.5
    state = m.dfun(state, coup_active)
    M_after_store = m.unpack_state(state)["M"].copy()
    assert float(np.max(np.abs(M_after_store))) > 1e-3
    # Silent step (coupling == 0 -> k == 0 -> dM == 0 since leak == 0)
    state_silent = m.dfun(state, np.zeros((16, 3, 1)))
    M_after_silent = m.unpack_state(state_silent)["M"]
    np.testing.assert_allclose(M_after_silent, M_after_store, atol=1e-12)

    # 3. Contractive delta-rule boundedness over 100 random steps
    m_drv = _make_ct_model(n_nodes=4, n_heads=2, d_k=16, d_v=16, d_model=32, lam=0.4, leak=0.05, tau=0.0, input_sat=3.0)
    st = np.zeros((m_drv.nvar, 4, 1), dtype=np.float64)
    rs = np.random.RandomState(99)
    max_M = 0.0
    for _ in range(100):
        st = m_drv.dfun(st, rs.randn(32, 4, 1) * 2.0)
        M_cur = m_drv.unpack_state(st)["M"]
        assert np.all(np.isfinite(st))
        max_M = max(max_M, float(np.max(np.abs(M_cur))))
    assert max_M < 50.0


def test_spec_64_rh_causal_lags_and_impulse_response():
    conn76 = Connectivity.from_file("connectivity_76.zip")
    tl_38 = np.asarray(conn76.tract_lengths, dtype=np.float64)[:38, :38]
    lags_10_5 = np.maximum(1, np.floor(tl_38 / (10.0 * 5.0)).astype(np.int32))
    assert np.unique(lags_10_5).tolist() == [1, 2, 3]

    vc = VariationalConnectivity(
        weights=np.asarray(conn76.weights, dtype=np.float64)[:38, :38],
        tract_lengths=tl_38,
        speed=np.array([10.0]),
        region_labels=conn76.region_labels[:38],
        centres=conn76.centres[:38],
        causal_lags=True,
    )
    vc.configure()
    vc.set_idelays(5.0)
    assert np.unique(vc.idelays).tolist() == [0, 1, 2]

    # Single-step C++ delay check: lam=0, use_block_residual=1 -> y(t) == coupling(t) + drive(t)
    m = _make_ct_model(
        n_nodes=3, n_heads=1, d_k=2, d_v=2, d_model=2,
        lam=0.0, leak=0.0, tau=0.0, input_sat=0.0,
    )
    w = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 2.0], [0.5, 0.0, 0.0]], dtype=np.float32)
    lags = np.array([[1, 1, 1], [1, 1, 2], [3, 1, 1]], dtype=np.int32)
    w_csr = sp.csr_matrix(w)
    wr, wc = w_csr.nonzero()
    l_csr = sp.csr_matrix((np.ones_like(wr, dtype=np.float64), (wr, wc)), shape=(3, 3))
    proj = IntraProjection(
        weights=w_csr,
        lengths=l_csr,
        idelays=np.maximum(0, lags - 1),
        cv=10.0,
        dt=5.0,
        causal_lags=True,
        source_cvar=np.arange(2),
        target_cvar=np.arange(2),
    )
    sn = Subnetwork(
        name="delay_probe", model=m, nnodes=3, node_indices=np.arange(3),
        scheme=integrators.Identity(dt=5.0), projections=[proj],
    )
    sim = MosaicSimulator(nets=NetworkSet(subnets=[sn]), backend="cpp")
    sim.reset_session(batch_size=1)
    d0 = np.array([[[1.0], [2.0], [3.0]], [[4.0], [5.0], [6.0]]], dtype=np.float32)
    dz = np.zeros_like(d0)
    # t=0: y0 = d0
    y0 = sim.step(1, drive=d0, slice_svars=m.y_slice).state[:, :, 0].T
    np.testing.assert_allclose(y0, d0[:, :, 0].T, atol=1e-6)
    # t=1: only lag-1 edge (0 <- 1, w=1.0) sees y0[1]; lag-2 (1<-2) and lag-3 (2<-0) are still 0
    y1 = sim.step(1, drive=dz, slice_svars=m.y_slice).state[:, :, 0].T
    np.testing.assert_allclose(y1[0], 1.0 * y0[1], atol=1e-6)
    np.testing.assert_allclose(y1[1], 0.0, atol=1e-6)
    np.testing.assert_allclose(y1[2], 0.0, atol=1e-6)
    # t=2: node 1 (lag=2 from node 2) sees 2.0 * y0[2]; node 0 sees 1.0 * y1[1] == 0
    y2 = sim.step(1, drive=dz, slice_svars=m.y_slice).state[:, :, 0].T
    np.testing.assert_allclose(y2[1], 2.0 * y0[2], atol=1e-6)
    # t=3: node 2 (lag=3 from node 0) sees 0.5 * y0[0]
    y3 = sim.step(1, drive=dz, slice_svars=m.y_slice).state[:, :, 0].T
    np.testing.assert_allclose(y3[2], 0.5 * y0[0], atol=1e-6)
    sim.close_session()


@pytest.mark.parametrize("act,per_reg,use_ln", [("relu", True, False), ("elup1", False, True)])
def test_python_vs_cpp_classic_and_hybrid_parity(act, per_reg, use_ln):
    n_nodes = 4
    dt = 5.0
    m_py = _make_ct_model(n_nodes=n_nodes, act=act, per_region_weights=per_reg, use_ln=use_ln)
    m_cp = _make_ct_model(n_nodes=n_nodes, act=act, per_region_weights=per_reg, use_ln=use_ln)
    conn_py = _make_var_conn(n=n_nodes, dt=dt, causal_lags=False)
    conn_cp = _make_var_conn(n=n_nodes, dt=dt, causal_lags=False)

    ic = np.zeros((conn_py.horizon, m_py.nvar, n_nodes, 1), dtype=np.float64)
    ic[:, : m_py.d_model, :, :] = np.random.RandomState(5).randn(
        conn_py.horizon, m_py.d_model, n_nodes, 1
    ) * 0.2

    # 1. Classic Simulator parity (Raw over all state vars)
    for m_obj in (m_py, m_cp):
        m_obj.variables_of_interest = list(m_obj.state_variables[:2])
    sim_py = simulator.Simulator(
        model=m_py,
        connectivity=conn_py,
        coupling=coupling.Linear(a=np.array([1.0]), b=np.array([0.0])),
        integrator=integrators.Identity(dt=dt),
        monitors=(monitors.Raw(),),
        initial_conditions=ic.copy(),
        backend="python",
    )
    sim_cp = simulator.Simulator(
        model=m_cp,
        connectivity=conn_cp,
        coupling=coupling.Linear(a=np.array([1.0]), b=np.array([0.0])),
        integrator=integrators.Identity(dt=dt),
        monitors=(monitors.Raw(),),
        initial_conditions=ic.copy(),
        backend="cpp",
    )
    sim_py.configure()
    sim_cp.configure()
    [(t_py, y_py)] = sim_py.run(n_steps=8)
    [(t_cp, y_cp)] = sim_cp.run(n_steps=8)
    np.testing.assert_allclose(t_cp, t_py, atol=1e-6)
    np.testing.assert_allclose(y_cp, y_py, rtol=1e-5, atol=1e-5)

    # 2. MosaicSimulator parity
    w_csr = sp.csr_matrix(conn_py.weights)
    l_csr = sp.csr_matrix(conn_py.tract_lengths)
    sn_py = Subnetwork(
        name="n", model=_make_ct_model(n_nodes=n_nodes, act=act, per_region_weights=per_reg, use_ln=use_ln),
        nnodes=n_nodes, node_indices=np.arange(n_nodes),
        scheme=integrators.Identity(dt=dt),
        projections=[IntraProjection(weights=w_csr, lengths=l_csr, cv=10.0, dt=dt, source_cvar=np.arange(16), target_cvar=np.arange(16))],
    )
    sn_cp = Subnetwork(
        name="n", model=_make_ct_model(n_nodes=n_nodes, act=act, per_region_weights=per_reg, use_ln=use_ln),
        nnodes=n_nodes, node_indices=np.arange(n_nodes),
        scheme=integrators.Identity(dt=dt),
        projections=[IntraProjection(weights=w_csr, lengths=l_csr, cv=10.0, dt=dt, source_cvar=np.arange(16), target_cvar=np.arange(16))],
    )
    ic0 = ic[0:1, :, :, :]
    h_py = MosaicSimulator(nets=NetworkSet(subnets=[sn_py]), monitors=[monitors.Raw()], simulation_length=30.0, backend="python")
    h_cp = MosaicSimulator(nets=NetworkSet(subnets=[sn_cp]), monitors=[monitors.Raw()], simulation_length=30.0, backend="cpp")
    h_py.configure()
    h_cp.configure()
    [(ht_py, hy_py)] = h_py.run(initial_conditions=[ic[0]])
    [(ht_cp, hy_cp)] = h_cp.run(initial_conditions=[ic[0]])
    np.testing.assert_allclose(ht_cp, ht_py, atol=1e-5)
    np.testing.assert_allclose(hy_cp, hy_py, rtol=1e-5, atol=1e-5)


def test_python_vs_cpp_continuous_ode_mode():
    n_nodes = 3
    dt = 0.25
    m_py = _make_ct_model(n_nodes=n_nodes, tau=5.0, tau_y=2.0, lam=0.4, leak=0.05)
    m_cp = _make_ct_model(n_nodes=n_nodes, tau=5.0, tau_y=2.0, lam=0.4, leak=0.05)
    conn_py = _make_var_conn(n=n_nodes, dt=dt, causal_lags=False)
    conn_cp = _make_var_conn(n=n_nodes, dt=dt, causal_lags=False)
    ic = np.zeros((conn_py.horizon, m_py.nvar, n_nodes, 1), dtype=np.float64)
    ic[:, : m_py.d_model, :, :] = 0.1

    sim_py = simulator.Simulator(
        model=m_py, connectivity=conn_py,
        coupling=coupling.Linear(a=np.array([1.0]), b=np.array([0.0])),
        integrator=integrators.EulerDeterministic(dt=dt),
        monitors=(monitors.Raw(),), initial_conditions=ic.copy(), backend="python",
    )
    sim_cp = simulator.Simulator(
        model=m_cp, connectivity=conn_cp,
        coupling=coupling.Linear(a=np.array([1.0]), b=np.array([0.0])),
        integrator=integrators.EulerDeterministic(dt=dt),
        monitors=(monitors.Raw(),), initial_conditions=ic.copy(), backend="cpp",
    )
    sim_py.configure()
    sim_cp.configure()
    [(t_py, y_py)] = sim_py.run(n_steps=6)
    [(t_cp, y_cp)] = sim_cp.run(n_steps=6)
    np.testing.assert_allclose(y_cp, y_py, rtol=1e-5, atol=1e-5)


def test_persistent_session_classic_and_hybrid_batched_and_live_monitors():
    # Classic Simulator still rejects BalloonWindkessel even if session APIs exist
    sim_bw = simulator.Simulator(
        model=_make_ct_model(n_nodes=3),
        connectivity=_make_var_conn(n=3, dt=5.0),
        coupling=coupling.Linear(a=np.array([1.0]), b=np.array([0.0])),
        integrator=integrators.Identity(dt=5.0),
        monitors=(monitors.BalloonWindkessel(period=20.0, drive_baseline=0.0, drive_scale=1.0),),
        backend="cpp",
    )
    with pytest.raises(NotImplementedError):
        sim_bw.reset_session()

    # Batched MosaicSimulator with simultaneous EEG + BalloonWindkessel & per-episode weights
    N, D = 8, 16
    m = _make_ct_model(n_nodes=N, d_model=D)
    rng = np.random.RandomState(23)
    w_base = rng.uniform(0.01, 0.08, size=(N, N)).astype(np.float64)
    np.fill_diagonal(w_base, 0.0)
    tl = np.full((N, N), 60.0, dtype=np.float64)
    proj = IntraProjection(
        weights=sp.csr_matrix(w_base),
        lengths=sp.csr_matrix(tl),
        cv=10.0,
        dt=5.0,
        causal_lags=True,
        source_cvar=np.arange(D, dtype=np.int_),
        target_cvar=np.arange(D, dtype=np.int_),
    )
    sn = Subnetwork(
        name="roi", model=m, nnodes=N, node_indices=np.arange(N),
        scheme=integrators.Identity(dt=5.0), projections=[proj],
    )
    bw_mon = monitors.BalloonWindkessel(
        period=20.0, drive_baseline=0.0, drive_scale=1.0, variables_of_interest=np.array([1])
    )
    hsim = MosaicSimulator(
        nets=NetworkSet(subnets=[sn]),
        monitors=[monitors.Raw(period=5.0, variables_of_interest=np.array([0])), bw_mon],
        backend="cpp",
    )
    w_batch = np.stack([w_base.astype(np.float32) * (0.2 + 0.6 * b) for b in range(4)], axis=0)
    hsim.reset_session(batch_size=4, projection_weights=w_batch)

    eeg_traces = []
    bw_traces = []
    for k in range(6):
        drv = np.zeros((4, D, N, 1), dtype=np.float32)
        drv[:, :, k % N, 0] = 0.8 * (rng.randn(4, D).astype(np.float32))
        res = hsim.step(8, drive=drv, slice_svars=m.y_slice)
        assert res.state.shape == (4, D, N, 1)
        t_raw, d_raw = res.monitors[0]
        t_bw, d_bw = res.monitors[1]
        eeg_traces.append(d_raw[:, :, 0, :, 0])
        bw_traces.append(d_bw[:, :, 0, :, 0])

    # Verify per-episode weights differentiated episodes cleanly
    assert np.max(np.abs(res.state[0] - res.state[3])) > 1e-3

    # Hot-swap derived weights on active session
    m.w_eeg = m.w_eeg * 2.0
    hsim.update_session_weights(derived_data=m)
    res2 = hsim.step(4, slice_svars=m.y_slice)
    assert np.all(np.isfinite(res2.state))

    hsim.close_session()

    eeg_all = np.concatenate(eeg_traces, axis=1)  # (4, 48, N)
    bw_all = np.concatenate(bw_traces, axis=1)    # (4, 12, N)
    assert np.all(np.isfinite(eeg_all)) and np.all(np.isfinite(bw_all))
    cov_bw = np.cov(bw_all[0].T)
    assert np.linalg.matrix_rank(cov_bw) > 1


@pytest.mark.parametrize(
    "integ_cls",
    [integrators.HeunDeterministic, integrators.RungeKutta4thOrderDeterministic],
)
def test_ct_mhsa_continuous_heun_and_rk4_parity(integ_cls):
    from tvb.simulator.backend.cpp.session import CppSession

    N, D = 4, 8
    m = _make_ct_model(
        N, n_heads=2, d_k=4, d_v=4, d_model=D,
        tau=4.0, tau_y=2.0, lam=0.4, leak=0.05, per_region_weights=False,
    )
    conn = _make_var_conn(N, dt=0.5, causal_lags=True, seed=19)
    ic = np.zeros((conn.horizon, m.nvar, N, 1), dtype=np.float64)
    ic[:, :D, :, :] = 0.02 * np.random.RandomState(42).randn(conn.horizon, D, N, 1)
    sim_py = simulator.Simulator(
        model=m,
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.5])),
        integrator=integ_cls(dt=0.5),
        monitors=(monitors.Raw(period=0.5),),
        initial_conditions=ic.copy(),
        simulation_length=4.0,
    ).configure()
    sim_cpp = simulator.Simulator(
        model=m,
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.5])),
        integrator=integ_cls(dt=0.5),
        monitors=(monitors.Raw(period=0.5),),
        initial_conditions=ic.copy(),
        backend="cpp",
    ).configure()

    sess = CppSession.from_classic_simulator(sim_cpp)
    try:
        res_cpp = sess.step(8)
        (t_cpp, d_cpp) = res_cpp.monitors[0]
        [(t_py, d_py)] = sim_py.run()
        np.testing.assert_allclose(t_cpp, t_py, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(d_cpp, d_py.astype(np.float32), rtol=1e-4, atol=1e-4)
    finally:
        sess.close()


def test_ct_mhsa_check_support_non_mutating_and_config_validation():
    from tvb.simulator.backend.cpp.ir_adapters import (
        check_classic_cpp_support,
        lower_classic_simulator,
    )

    N = 4
    conn = _make_var_conn(N, dt=5.0, causal_lags=True, seed=21)
    m_raw = CorticoThalamicMHSA(n_heads=2, d_k=4, d_v=4, d_model=8, tau=np.array([0.0]), tau_y=np.array([0.0]))
    assert m_raw.W_Q is None or m_raw.W_Q.size == 0

    sim_unconf = simulator.Simulator(
        model=m_raw,
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([1.0])),
        integrator=integrators.Identity(dt=5.0),
        monitors=(monitors.Raw(period=5.0),),
    )
    sup_unconf, reasons_unconf = check_classic_cpp_support(sim_unconf)
    assert not sup_unconf
    assert not any(
        "CorticoThalamicMHSA" in r or "derived_data" in r or "Failed" in r
        for r in reasons_unconf
    ), reasons_unconf
    assert m_raw.W_Q is None or m_raw.W_Q.size == 0

    # Discrete tau<=0 with HeunDeterministic must be rejected
    sim_bad1 = simulator.Simulator(
        model=m_raw,
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([1.0])),
        integrator=integrators.HeunDeterministic(dt=1.0),
        monitors=(monitors.Raw(period=1.0),),
    ).configure()
    sup_bad1, _ = check_classic_cpp_support(sim_bad1)
    assert not sup_bad1
    with pytest.raises(ValueError, match="Identity"):
        lower_classic_simulator(sim_bad1)

    # Continuous tau>0, tau_y>0 with Identity must be rejected
    m_cont = CorticoThalamicMHSA(n_heads=2, d_k=4, d_v=4, d_model=8, tau=np.array([4.0]), tau_y=np.array([2.0]))
    sim_bad2 = simulator.Simulator(
        model=m_cont,
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([1.0])),
        integrator=integrators.Identity(dt=5.0),
        monitors=(monitors.Raw(period=5.0),),
    ).configure()
    sup_bad2, _ = check_classic_cpp_support(sim_bad2)
    assert not sup_bad2
    with pytest.raises(ValueError, match="continuous"):
        lower_classic_simulator(sim_bad2)

    # Mixed signs of tau / tau_y or invalid act
    m_mix = CorticoThalamicMHSA(n_heads=2, d_k=4, d_v=4, d_model=8, tau=np.array([0.0]), tau_y=np.array([2.0]))
    sim_bad3 = simulator.Simulator(
        model=m_mix,
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([1.0])),
        integrator=integrators.Identity(dt=5.0),
        monitors=(monitors.Raw(period=5.0),),
    ).configure()
    sup_bad3, _ = check_classic_cpp_support(sim_bad3)
    assert not sup_bad3
    with pytest.raises(ValueError, match="both <= 0"):
        lower_classic_simulator(sim_bad3)

    m_bad_act = CorticoThalamicMHSA(n_heads=2, d_k=4, d_v=4, d_model=8)
    sim_bad4 = simulator.Simulator(
        model=m_bad_act,
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([1.0])),
        integrator=integrators.Identity(dt=5.0),
        monitors=(monitors.Raw(period=5.0),),
    ).configure()
    m_bad_act.act = "bogus"
    sup_bad4, reasons_bad4 = check_classic_cpp_support(sim_bad4)
    assert not sup_bad4
    assert any("act" in r for r in reasons_bad4), reasons_bad4
    with pytest.raises(ValueError, match="unsupported"):
        lower_classic_simulator(sim_bad4)


def test_base_projection_idelays_validation_and_col0_epsilon():
    from tvb.simulator.mosaic import BaseProjection

    # Row 0 has no entries (col 0 epsilon added), Row 1 has explicit col 0 and col 2.
    w = sp.csr_matrix(np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.7], [0.0, 0.3, 0.0]]))
    zlen = sp.csr_matrix(w.shape, dtype=np.float64)
    explicit_idelays = np.array([4, 9, 2], dtype=np.int_)
    proj = BaseProjection(
        weights=w,
        lengths=zlen,
        source_cvar=np.array([0]),
        target_cvar=np.array([0]),
        idelays=explicit_idelays,
    )
    # Row 0 col 0 (inserted): delay 0; Row 1 col 0: 4; Row 1 col 2: 9; Row 2 col 0 (inserted): 0; Row 2 col 1: 2
    np.testing.assert_array_equal(proj.idelays, np.array([0, 4, 9, 0, 2], dtype=np.int_))

    with pytest.raises(ValueError, match="idelays"):
        BaseProjection(
            weights=w,
            lengths=zlen,
            source_cvar=np.array([0]),
            target_cvar=np.array([0]),
            idelays=np.array([1, 2], dtype=np.int_),
        )


def test_cpp_session_rectangular_interprojection_swap_and_classic_history():
    from tvb.simulator.backend.cpp.session import CppSession
    from tvb.simulator.mosaic import InterProjection

    D = 6
    m_src = _make_ct_model(3, n_heads=2, d_k=4, d_v=4, d_model=D, per_region_weights=False, seed=1)
    m_tgt = _make_ct_model(5, n_heads=2, d_k=4, d_v=4, d_model=D, per_region_weights=False, seed=2)
    sn_src = Subnetwork(name="src", model=m_src, nnodes=3, node_indices=np.arange(3), scheme=integrators.Identity(dt=5.0))
    sn_tgt = Subnetwork(name="tgt", model=m_tgt, nnodes=5, node_indices=np.arange(3, 8), scheme=integrators.Identity(dt=5.0))

    w_rect = np.zeros((5, 3), dtype=np.float32)
    w_rect[0, 1] = 0.4
    w_rect[3, 2] = 0.7
    w_rect[4, 0] = 0.3
    proj = InterProjection(
        source=sn_src,
        target=sn_tgt,
        weights=sp.csr_matrix(w_rect),
        lengths=sp.csr_matrix(w_rect.shape, dtype=np.float64),
        source_cvar=np.arange(D, dtype=np.int_),
        target_cvar=np.arange(D, dtype=np.int_),
    )
    ns = NetworkSet(subnets=[sn_src, sn_tgt], projections=[proj])
    hsim_rect = MosaicSimulator(nets=ns, monitors=[monitors.Raw(period=5.0)], backend="cpp")
    w_b = np.stack([w_rect, 2.0 * w_rect], axis=0)
    with CppSession.from_mosaic_simulator(hsim_rect, batch_size=2, projection_weights=w_b) as sess:
        sess.update_weights(projection_weights=2.0 * w_b, proj_idx=0)
        drv = np.ones((2, D, 3, 1), dtype=np.float32) * 0.25
        res = sess.step(3, drive=drv, subnet_idx=0, slice_svars=m_src.y_slice)
        tgt_st = sess.get_state(subnet_idx=1)
        assert np.all(np.isfinite(res.state)) and np.all(np.isfinite(tgt_st))
        assert np.max(np.abs(tgt_st[1] - tgt_st[0])) > 1e-4

    # Mid-run B=1 IrRunner->IrBatchRunner swap rejection after t_abs > 0
    conn4 = _make_var_conn(4, dt=5.0, causal_lags=True, seed=33)
    m4 = _make_ct_model(4, n_heads=2, d_k=4, d_v=4, d_model=D, per_region_weights=False, seed=3)
    sim1 = simulator.Simulator(
        model=m4, connectivity=conn4, coupling=coupling.Linear(a=np.array([1.0])),
        integrator=integrators.Identity(dt=5.0), monitors=(monitors.Raw(period=5.0),),
        backend="cpp",
    ).configure()
    with CppSession.from_classic_simulator(sim1, batch_size=1) as s1:
        s1.step(2)
        with pytest.raises(RuntimeError, match="after t_abs > 0"):
            s1.update_weights(projection_weights=conn4.weights.astype(np.float32))

    # from_classic_simulator preserving non-constant sim.history and current_step > 0
    sim_py = simulator.Simulator(
        model=m4, connectivity=conn4, coupling=coupling.Linear(a=np.array([1.0])),
        integrator=integrators.Identity(dt=5.0), monitors=(monitors.Raw(period=5.0),),
        simulation_length=15.0,
    ).configure()
    sim_py.run(simulation_length=15.0)
    assert sim_py.current_step > 0

    sim_py.backend = "cpp"
    with CppSession.from_classic_simulator(sim_py) as sess_cont:
        sim_py.backend = "python"
        res_cont = sess_cont.step(3)
        (_, d_cpp) = res_cont.monitors[0]
        [( _, d_py )] = sim_py.run(simulation_length=15.0)
        np.testing.assert_allclose(d_cpp, d_py.astype(np.float32), rtol=1e-5, atol=1e-5)
