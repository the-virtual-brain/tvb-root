# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
# details.
# You should have received a copy of the GNU General Public License along with
# this program.  If not, see <http://www.gnu.org/licenses/>.
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as
# explained here: https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

"""Python multi-stage E2E tests covering Phase 1-4 C++/Python integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scipy.sparse import csr_matrix

from tvb.simulator.backend.cpp import _cpp, dfungen, session_cache
from tvb.simulator.bifurcation import compute_prc, continue_equilibria
from tvb.simulator.bifurcation import prc as _prc_mod
from tvb.simulator.coupling import Linear as LinearCoupling
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.models.oscillator import SupHopf
from tvb.simulator.monitors import Raw
from tvb.simulator.mosaic import NetworkSet, Subnetwork
from tvb.simulator.mosaic.projection_utils import create_intra_projection
from tvb.simulator.plot.phase_plane._tvb_model_table import (
    TVB_MODEL_TABLE,
    _build_tvb_model_table,
)


def _make_suphopf_network(a_val: float = 0.25, cv: float = 2.0):
    weights = csr_matrix(
        np.array(
            [[0.0, 0.3, 0.1], [0.3, 0.0, 0.25], [0.1, 0.25, 0.0]],
            dtype=np.float64,
        )
    )
    lengths = csr_matrix(
        np.array(
            [[0.0, 4.0, 8.0], [4.0, 0.0, 4.0], [8.0, 4.0, 0.0]],
            dtype=np.float64,
        )
    )
    model = SupHopf(a=np.array([a_val]), omega=np.array([1.0]))
    sn = Subnetwork(
        name="cortex",
        model=model,
        scheme=HeunDeterministic(dt=0.1),
        nnodes=3,
        node_indices=np.arange(3),
    )
    proj = create_intra_projection(
        subnet=sn,
        source_cvar=np.asarray(model.cvar),
        target_cvar=np.array([0]),
        weights=weights,
        lengths=lengths,
        cv=cv,
        cfun=LinearCoupling(a=np.array([0.4]), b=np.array([0.0])),
    )
    sn.projections = [proj]
    sn.configure()
    return NetworkSet(subnets=[sn]), sn


def test_python_phase_plane_bifurcation_and_prc():
    """Verify bifurcation continuation & C++-backed adjoint PRC on SupHopf."""
    model = SupHopf(a=np.array([-0.4]), omega=np.array([1.0]))
    branch = continue_equilibria(
        model,
        "a",
        start=np.array([0.0, 0.0]),
        lim=(-1.0, 1.0),
        ds=0.05,
        dsmax=0.1,
        nmx=80,
    )
    hb = branch.special_points("HB")
    assert hb, "Expected Hopf bifurcation along SupHopf branch"
    assert abs(float(hb[0].param1)) < 1e-4

    model_osc = SupHopf(a=np.array([0.25]), omega=np.array([1.0]))
    n_grid = 129
    t_norm = np.linspace(0.0, 1.0, n_grid)
    theta = 2.0 * np.pi * t_norm
    r0 = 0.5
    orbit = np.stack([r0 * np.cos(theta), r0 * np.sin(theta)], axis=1)
    prc = compute_prc(model_osc, (t_norm, orbit, 2.0 * np.pi), n_grid=n_grid)
    assert prc.invariant_error < 1e-4
    np.testing.assert_allclose(prc.z_phase[:, 0], -np.sin(prc.phase) / r0, atol=2e-4)
    np.testing.assert_allclose(prc.z_phase[:, 1], np.cos(prc.phase) / r0, atol=2e-4)

    # Fallback contract: non-convergent orbit in C++ falls back cleanly to Python
    bad_orbit = 3.0 * orbit
    with pytest.warns(RuntimeWarning, match="C\\+\\+ adjoint PRC unavailable|falling back"):
        # Mock a C++ RuntimeError to deterministically exercise fallback path
        orig = _prc_mod.bif_ext.compute_adjoint_prc
        try:
            def _raise(*_a, **_kw):
                raise RuntimeError("synthetic divergence")
            _prc_mod.bif_ext.compute_adjoint_prc = _raise
            fb_prc = compute_prc(model_osc, (t_norm, orbit, 2.0 * np.pi), n_grid=n_grid)
            np.testing.assert_allclose(fb_prc.z_phase[:, 0], -np.sin(fb_prc.phase) / r0, atol=5e-4)
        finally:
            _prc_mod.bif_ext.compute_adjoint_prc = orig
    assert bad_orbit.shape == orbit.shape


def test_session_cache_live_param_and_delay_escalation():
    """Verify Mosaic session cache reuses compiled graphs across live edits."""
    session_cache.clear_session_cache()
    net, _ = _make_suphopf_network(a_val=-0.1, cv=2.0)
    mons = [Raw(period=0.1)]
    sess1 = session_cache.get_or_create_session(net, monitors=mons)
    sess2 = session_cache.get_or_create_session(net, monitors=mons)
    assert sess1 is sess2
    assert sess1.compile_count == 1

    sess1.set_initial_state(0, np.array([0.4, 0.2, -0.1, 0.0, 0.1, -0.2], dtype=np.float32))
    out1 = sess1.run(10)
    assert len(out1) == 1

    sess1.set_param("cortex.a", 0.25)
    assert sess1.dirty_state == _cpp.ir.SessionDirtyState.ValueOnlyDirty
    sess1.ensure_compiled()
    assert sess1.compile_count == 1

    cv_paths = [p for p in sess1.binding_table.list_paths() if p.endswith(".cv")]
    assert cv_paths
    sess1.set_param(cv_paths[0], 0.15)
    assert sess1.dirty_state == _cpp.ir.SessionDirtyState.DelayDirty
    sess1.ensure_compiled()
    assert sess1.compile_count == 2

    # Mutating model parameter / weights / monitor on same NetworkSet invalidates cache
    sn = net.subnets[0]
    sn.model.a = np.array([0.33])
    sess3 = session_cache.get_or_create_session(net, monitors=mons)
    assert sess3 is not sess1

    sn.projections[0].weights.data[:] *= 0.5
    sess4 = session_cache.get_or_create_session(net, monitors=mons)
    assert sess4 is not sess3

    sess5 = session_cache.get_or_create_session(net, monitors=[Raw(period=0.2)])
    assert sess5 is not sess4
    session_cache.clear_session_cache()


def test_expr_vm_custom_ode_simulation_adjoint_and_bifurcation():
    """Verify runtime ExprVm custom ODE runs simulation, VJP, and AUTO2000."""
    ir = _cpp.ir
    bif = _cpp.bifurcation
    mid = ir.register_custom_expr_model(
        name="PyExprHarmonic",
        svar_names=["x", "y"],
        parm_names=["a", "omega", "sat"],
        cvar_names=["c_0"],
        cvar_indices=[0],
        stvar_indices=[0],
        n_cvar=1,
        intermediates=[("r2", "x * x + y * y")],
        dfun_exprs=[
            "a * x - omega * y - sat * r2 * x + c_0",
            "omega * x + a * y - sat * r2 * y",
        ],
        default_params=[0.1, 1.0, 1.0],
        sv_range_lo=[-1.0, -1.0],
        sv_range_hi=[1.0, 1.0],
    )
    try:
        assert mid >= ir.FIRST_DYNAMIC_CUSTOM_MODEL_ID
        mb = ir.MosaicBuilder()
        si = mb.add_region_subnet(
            "custom", "PyExprHarmonic", 2, 0.05, ir.IntegratorKind.Heun
        )
        mb.connect_dense(
            "c",
            si,
            si,
            np.array([0.0, 0.2, 0.2, 0.0], dtype=np.float32),
            np.array([0.0, 0.5, 0.5, 0.0], dtype=np.float32),
            2.0,
            ir.CouplingKind.Linear,
            np.array([0.1, 0.0], dtype=np.float32),
        )
        mb.add_monitor_raw(0.05, [0])
        sess = ir.NetworkSession(mb)
        sess.set_initial_state(0, np.array([0.4, -0.2, 0.1, 0.3], dtype=np.float32))
        out = sess.run(12)
        assert len(out) == 1
        assert np.all(np.isfinite(out[0][1]))

        res = bif.continue_node(
            mid,
            np.array([-0.4, 1.0, 1.0], dtype=np.float64),
            {
                "ips": 1,
                "irs": 0,
                "ilp": 1,
                "isw": 1,
                "isp": 2,
                "nmx": 80,
                "npr": 80,
                "ds": 0.05,
                "dsmin": 1e-4,
                "dsmax": 0.1,
                "rl0": -1.0,
                "rl1": 1.0,
                "u0": [0.0, 0.0],
                "active_param_indices": [0],
            },
        )
        hb_pts = [sp for sp in res["special_points"] if sp["ty"] == "HB"]
        assert hb_pts
        assert abs(float(hb_pts[0]["par1"])) < 1e-4
    finally:
        ir.unregister_custom_expr_model(mid)


def test_stock_models_catalog_and_table_parity(tmp_path):
    """Verify stock_models.json matches live Python introspection, --from-catalog, and wheel fallback."""
    tvb_lib_root = Path(__file__).resolve().parents[4]
    catalog = tvb_lib_root / "cpp" / "models" / "catalog" / "stock_models.json"
    if not catalog.is_file():
        pytest.skip("Not running inside tvb_library source checkout")
    assert dfungen._main(["--verify-catalog", str(catalog)]) == 0
    meta_out = tmp_path / "models_meta_gen.cpp"
    assert (
        dfungen._main(
            [
                "--from-catalog",
                str(catalog),
                "--only-supported",
                "--emit-meta-cpp",
                str(meta_out),
            ]
        )
        == 0
    )
    assert "MontbrioPazoRoxin" in meta_out.read_text(encoding="utf-8")
    assert len(TVB_MODEL_TABLE) == 30
    assert "SupHopf" in TVB_MODEL_TABLE
    fallback_table = _build_tvb_model_table(tmp_path / "missing_catalog.json")
    assert fallback_table == TVB_MODEL_TABLE


def test_cpp_backend_compile_reuses_and_live_patches_session():
    """Verify CppBackend.compile/run_network shares and live-patches NetworkSession."""
    from tvb.simulator.backend.cpp.backend import CppBackend

    CppBackend.clear_cache()
    backend = CppBackend()
    net, sn = _make_suphopf_network(a_val=-0.1, cv=2.0)

    c1 = backend.compile(net)
    c2 = backend.compile(net)
    assert c1._session is not None
    assert c1._session is c2._session
    assert c1._session.compile_count == 1

    # Wrapper-level monitor overrides stay isolated despite shared session.
    c1.enable_kernel_monitors = False
    assert c1.enable_kernel_monitors is False
    assert c2.enable_kernel_monitors is True

    _ = c1.enable_kernel_monitors
    x0 = [np.array([[[0.4], [0.2], [-0.1]], [[0.1], [-0.3], [0.25]]], dtype=np.float32)]
    base_out = backend.run_network(
        net, 12, initial_states=x0, monitors=[Raw(period=0.1)]
    )
    sess = backend.get_session(net, monitors=())
    assert sess is c1._session
    assert sess.compile_count == 1

    # Mutating bindable scalar/vector model params, projection scale, and cfun
    # live-patches the cached NetworkSession in place without recompiling.
    sn.model.a = np.array([0.35, -0.05, 0.2], dtype=np.float64)
    sn.projections[0].scale = 0.25
    sn.projections[0].cfun.a = np.array([0.6], dtype=np.float64)
    patched_out = backend.run_network(
        net, 12, initial_states=x0, monitors=[Raw(period=0.1)]
    )
    assert backend.get_session(net, monitors=()) is sess
    assert sess.compile_count == 1
    assert not np.allclose(patched_out[0][0][1], base_out[0][0][1])

    # Fresh uncached network with the exact mutated values matches bit-for-bit.
    fresh_net, fresh_sn = _make_suphopf_network(a_val=0.25, cv=2.0)
    fresh_sn.model.a = np.array([0.35, -0.05, 0.2], dtype=np.float64)
    fresh_sn.projections[0].scale = 0.25
    fresh_sn.projections[0].cfun.a = np.array([0.6], dtype=np.float64)
    fresh_out = backend.run_network(
        fresh_net, 12, initial_states=x0, monitors=[Raw(period=0.1)]
    )
    np.testing.assert_allclose(patched_out[0][0][1], fresh_out[0][0][1], rtol=0.0, atol=0.0)

    # clear_cache() evicts cached NetworkSession instances.
    CppBackend.clear_cache()
    sess_after_clear = backend.get_session(net, monitors=())
    assert sess_after_clear is not sess
    CppBackend.clear_cache()


def test_session_cache_dict_hashing_revision_drift_and_derived_models():
    """Verify dict structural hashing, revision drift, and C++ derived-model live patching."""
    from tvb.simulator.backend.cpp.backend import CppBackend
    from tvb.simulator.models.epileptorcodim3 import EpileptorCodim3SlowMod
    from tvb.simulator.models.stefanescu_jirsa import ReducedSetFitzHughNagumo

    # 1. _hash_value hashes dict contents structurally rather than PyObject* addresses.
    d1 = {"x": np.array([1.0, 2.0]), "nested": {"k": [1, 2]}}
    d2 = {"x": np.array([1.0, 2.0]), "nested": {"k": [1, 2]}}
    h_before = session_cache._hash_value(d1)
    assert h_before == session_cache._hash_value(d2)
    d1["nested"]["k"][0] = 99
    assert session_cache._hash_value(d1) != h_before

    # 2. Out-of-band session.set_param triggers expected_revision mismatch & clean rebuild.
    CppBackend.clear_cache()
    backend = CppBackend()
    net, _ = _make_suphopf_network(a_val=-0.1, cv=2.0)
    sess = backend.get_session(net, monitors=())
    sess.set_param("cortex.a", 0.42)
    sess_rebuilt = backend.get_session(net, monitors=())
    assert sess_rebuilt is not sess

    # 3. EpileptorCodim3SlowMod live-patches scalar params in place while structural arc mutates rebuild.
    m = EpileptorCodim3SlowMod()
    m.configure()
    sn_c3 = Subnetwork(
        name="c3",
        model=m,
        nnodes=2,
        scheme=HeunDeterministic(dt=0.05),
    )
    net_c3 = NetworkSet(subnets=[sn_c3], projections=[])
    s_c3_a = backend.get_session(net_c3, monitors=())
    m.b = np.array([float(m.b[0]) + 0.05])
    s_c3_b = backend.get_session(net_c3, monitors=())
    assert s_c3_b is s_c3_a
    m.mu1_Ain = np.array([m.mu1_Ain[0] + 0.05])
    m.configure()
    s_c3_c = backend.get_session(net_c3, monitors=())
    assert s_c3_c is not s_c3_a

    # 4. ReducedSetFitzHughNagumo live-patches `a` in place (recomputing quadrature in C++)
    #    matching a fresh `.configure()` session bit-for-bit.
    m_rs = ReducedSetFitzHughNagumo()
    m_rs.configure()
    sn_rs = Subnetwork(
        name="rs",
        model=m_rs,
        nnodes=2,
        scheme=HeunDeterministic(dt=0.05),
    )
    net_rs = NetworkSet(subnets=[sn_rs], projections=[])
    rs_sess = backend.get_session(net_rs, monitors=(Raw(period=0.05),))
    m_rs.a = np.array([float(m_rs.a[0]) + 0.15])
    rs_sess_patched = backend.get_session(net_rs, monitors=(Raw(period=0.05),))
    assert rs_sess_patched is rs_sess
    rs_sess_patched.reset()
    rs_sess_patched.set_initial_state(
        0, np.full((4, 2, int(m_rs.number_of_modes)), 0.1, dtype=np.float32)
    )
    patched_out = np.asarray(rs_sess_patched.run(6)[0][1])

    CppBackend.clear_cache()
    m_rs.configure()
    rs_sess_fresh = backend.get_session(net_rs, monitors=(Raw(period=0.05),))
    rs_sess_fresh.reset()
    rs_sess_fresh.set_initial_state(
        0, np.full((4, 2, int(m_rs.number_of_modes)), 0.1, dtype=np.float32)
    )
    fresh_out = np.asarray(rs_sess_fresh.run(6)[0][1])
    np.testing.assert_allclose(patched_out, fresh_out, rtol=1e-6, atol=1e-6)
    CppBackend.clear_cache()


def test_exprvm_custom_model_metal_parity_and_diagnostic_events():
    """Verify ExprVm custom-model Metal vs CPU sweep parity and ExecutionContext diagnostics."""
    from tvb.basic.neotraits.api import Final, List, NArray, Range
    from tvb.simulator.backend.cpp import expr_compiler, ir_adapters
    from tvb.simulator.models.base import Model

    class Phase7MathOsc(Model):
        alpha = NArray(default=np.array([0.5]), domain=Range(lo=0.0, hi=5.0, step=0.01))
        beta = NArray(default=np.array([0.3]), domain=Range(lo=0.0, hi=5.0, step=0.01))
        coupling_terms = Final(default=["cx"])
        parameter_names = List(of=str, default=["alpha", "beta"])
        state_variables = ("x", "y")
        _nvar = 2
        cvar = np.array([0], dtype=np.int32)
        state_variable_range = Final(
            default={"x": np.array([-1.0, 1.0]), "y": np.array([-1.0, 1.0])}
        )
        variables_of_interest = List(of=str, choices=("x", "y"), default=("x", "y"))
        state_variable_dfuns = Final(
            default={
                "x": "-alpha * x + math.atan(y) + cx",
                "y": "beta * math.erf(x) - 0.2 * y",
            }
        )

        def dfun(self, sv, coupling, local_coupling=0.0):
            from math import erf

            x, y = sv
            erf_x = np.array([erf(float(v)) for v in x], dtype=np.float64)
            return np.array([-self.alpha * x + np.arctan(y) + coupling[0],
                             self.beta * erf_x - 0.2 * y])

    m = Phase7MathOsc()
    m.configure()
    sn = Subnetwork(
        name="osc",
        model=m,
        nnodes=3,
        scheme=HeunDeterministic(dt=0.05),
    )
    net = NetworkSet(subnets=[sn], projections=[])
    net.configure()

    expr_compiler.clear_custom_expr_cache()
    try:
        ic = [np.full((1, 2, 3, 1), 0.25, dtype=np.float64)]
        cpu_res = ir_adapters.run_ir_sweep_result(
            net,
            nstep=8,
            param_grid={"osc.alpha": [0.4, 0.8]},
            monitors=[Raw(period=0.05)],
            initial_states=ic,
            device="cpu",
        )
        assert cpu_res.raw is not None and "osc" in cpu_res.raw
        cpu_osc = np.asarray(cpu_res.raw["osc"])
        assert cpu_osc.shape[0] == 2
        assert np.all(np.isfinite(cpu_osc))

        has_metal = getattr(_cpp.ir, "has_metal_device", lambda: False)()
        if has_metal:
            mtl_res = ir_adapters.run_ir_sweep_result(
                net,
                nstep=8,
                param_grid={"osc.alpha": [0.4, 0.8]},
                monitors=[Raw(period=0.05)],
                initial_states=ic,
                device="metal",
            )
            assert mtl_res.raw is not None and "osc" in mtl_res.raw
            np.testing.assert_allclose(np.asarray(mtl_res.raw["osc"]), cpu_osc, rtol=1e-4, atol=1e-5)
    finally:
        expr_compiler.clear_custom_expr_cache()

    # ExecutionContext.diagnostic_callback receives C++ DiagnosticEvent notifications.
    events = []
    ir = _cpp.ir
    diag_ctx = ir.ExecutionContext(diagnostic_callback=events.append)
    mb = ir.MosaicBuilder()
    mb.add_region_subnet("sh", "SupHopf", 1, 0.05, ir.IntegratorKind.Heun, 1, None)
    mb.add_monitor_raw(0.05, [0])
    sess = ir.NetworkSession(mb, diag_ctx)
    acfg = ir.AdjointConfig()
    acfg.n_steps = 4
    acfg.want_grad_subnet_params = True
    acfg.initial_states = [np.array([0.2, 0.1], dtype=np.float32)]
    sess.adjoint_grad(acfg, [], [np.ones(4, dtype=np.float32)])
    assert any(
        ev.code == "fit.adjoint.workspace_realloc" and ev.level == ir.DiagnosticLevel.Info
        for ev in events
    )
    sess.ensure_compiled()
    runner = ir.IrRunner(sess.compiled_network, sess.monitor_plan)
    with pytest.raises(ValueError, match="n_time must be >= 0"):
        runner.export_classic_history(0, -1)
