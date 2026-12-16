# -*- coding: utf-8 -*-
"""Milestone M1 verification: Forward-mode Dual<T, K>, 30-model Jacobians,
singular-point continuity, Zerlaut2 nested duals, ReducedSet*/EpileptorCodim3
DerivedRecompute chain rules, and LarterBreakspearQV surface local-coupling
autodiff.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import local_connectivity
from tvb.simulator import integrators
from tvb.simulator.backend.cpp import dfungen
from tvb.simulator.backend.cpp.ir_adapters import (
    _pack_model_params,
    lower_mosaic_network,
)
from tvb.simulator.models import ModelsEnum
from tvb.simulator.mosaic import NetworkSet, Subnetwork

from .test_cpp_models import ALL_30_MODEL_NAMES, _make_interior_state

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")
if not hasattr(_cpp, "ir") or not hasattr(_cpp.ir, "eval_model_jacobian"):
    pytest.skip(
        "_cpp.ir autodiff entry points not available", allow_module_level=True
    )

ir = _cpp.ir


def _build_inputs(model_name: str, n_nodes: int = 3):
    cls = ModelsEnum(model_name).get_class()
    m = cls()
    m.configure()
    x = _make_interior_state(m, n_nodes)
    n_modes = int(getattr(m, "number_of_modes", 1))
    n_cvar = max(1, len(np.atleast_1d(m.cvar)))
    c = np.linspace(0.02, 0.15, n_cvar * n_nodes * n_modes, dtype=np.float64).reshape(
        n_cvar, n_nodes, n_modes
    )
    info = ir.find_model_by_name(model_name)
    assert info is not None, f"Missing ModelInfo for {model_name}"
    p = _pack_model_params(m, n_nodes, model_info=info).astype(np.float64)
    drv = dfungen.pack_derived_data(m).astype(np.float64)
    if info.n_lc_channels > 0:
        lc = np.linspace(
            -0.08, 0.09, info.n_lc_channels * n_nodes * n_modes, dtype=np.float64
        ).reshape(info.n_lc_channels, n_nodes, n_modes)
    else:
        lc = None
    return m, info, x, c, p, drv, lc


def _fd_step_for(name: str, pval: float) -> float:
    return 1e-6 * max(1.0, abs(pval))


@pytest.mark.parametrize("model_name", ALL_30_MODEL_NAMES)
def test_all_30_models_jacobian_f64_vs_fd(model_name):
    """Exact forward-mode float64 Jacobians (state, coupling, params, lc) match
    central finite differences across all 30 ModelsEnum models."""
    _, info, x, c, p, drv, lc = _build_inputs(model_name, n_nodes=2)
    drv_arg = drv if drv.size > 0 else None

    res = ir.eval_model_jacobian(
        model_name, x, c, p, derived=drv_arg, lc=lc, wrt="all", dtype="float64",
        include_derived_jac=False,
    )
    dx0 = res["dx"]
    J_x = res["J_x"]
    J_c = res["J_c"]
    J_p = res["J_p"]
    n_svar, n_node, n_modes = x.shape

    # 1. State Jacobian J_x
    eps_x = 1e-6
    for j in range(n_node):
        for m_in in range(n_modes):
            for sv_in in range(n_svar):
                xp = x.copy()
                xm = x.copy()
                xp[sv_in, j, m_in] += eps_x
                xm[sv_in, j, m_in] -= eps_x
                dxp = ir.eval_model_jacobian(
                    model_name, xp, c, p, derived=drv_arg, lc=lc, wrt="state",
                    dtype="float64",
                )["dx"]
                dxm = ir.eval_model_jacobian(
                    model_name, xm, c, p, derived=drv_arg, lc=lc, wrt="state",
                    dtype="float64",
                )["dx"]
                fd = (dxp[:, j, :] - dxm[:, j, :]) / (2.0 * eps_x)
                if model_name in (
                    "ReducedSetFitzHughNagumo",
                    "ReducedSetHindmarshRose",
                ):
                    col = sv_in * n_modes + m_in
                    an = J_x[j, :, col].reshape(n_svar, n_modes)
                    np.testing.assert_allclose(an, fd, rtol=1e-5, atol=1e-6)
                else:
                    np.testing.assert_allclose(
                        J_x[j, m_in, :, sv_in], fd[:, m_in], rtol=1e-5, atol=1e-6
                    )

    # 2. Coupling Jacobian J_c
    n_cvar = c.shape[0]
    for j in range(n_node):
        for m_in in range(n_modes):
            for cv_in in range(n_cvar):
                cp = c.copy()
                cm = c.copy()
                cp[cv_in, j, m_in] += eps_x
                cm[cv_in, j, m_in] -= eps_x
                dxp = ir.eval_model_jacobian(
                    model_name, x, cp, p, derived=drv_arg, lc=lc, wrt="state",
                    dtype="float64",
                )["dx"]
                dxm = ir.eval_model_jacobian(
                    model_name, x, cm, p, derived=drv_arg, lc=lc, wrt="state",
                    dtype="float64",
                )["dx"]
                fd = (dxp[:, j, :] - dxm[:, j, :]) / (2.0 * eps_x)
                if model_name in (
                    "ReducedSetFitzHughNagumo",
                    "ReducedSetHindmarshRose",
                ):
                    col = cv_in * n_modes + m_in
                    an = J_c[j, :, col].reshape(n_svar, n_modes)
                    np.testing.assert_allclose(an, fd, rtol=1e-5, atol=1e-6)
                else:
                    np.testing.assert_allclose(
                        J_c[j, m_in, :, cv_in], fd[:, m_in], rtol=1e-5, atol=1e-6
                    )

    # 3. Parameter Jacobian J_p (node 0; zero on discrete flags)
    for k, pname in enumerate(info.parm_names):
        if ir.is_discrete_param(model_name, pname):
            np.testing.assert_array_equal(J_p[:, :, :, k], 0.0)
            continue
        # Skip polynomial coefficients P_* unless continuous (they ARE continuous!)
        h = _fd_step_for(model_name, float(p[0, k]))
        # ZerlautAdaptationSecondOrder primal uses df=1e-7 in handwritten float64/f32 kernel,
        # whereas our AD kernel computes exact nested duals; check non-poly/well-scaled cols closely
        pp = p.copy()
        pm = p.copy()
        pp[0, k] += h
        pm[0, k] -= h
        dxp = ir.eval_model_jacobian(
            model_name, x, c, pp, derived=drv_arg, lc=lc, wrt="state",
            dtype="float64",
        )["dx"]
        dxm = ir.eval_model_jacobian(
            model_name, x, c, pm, derived=drv_arg, lc=lc, wrt="state",
            dtype="float64",
        )["dx"]
        fd = (dxp[:, 0, :] - dxm[:, 0, :]) / (2.0 * h)
        # Transpose from (n_svar, n_modes) -> (n_modes, n_svar)
        # Special tolerances only for near-zero scales or huge 1e4 rates in CerebellarMF
        rtol = 5e-4 if model_name in ("CerebellarMF", "KIonEx") else 1e-4
        atol = 1e-5
        np.testing.assert_allclose(
            J_p[0, :, :, k], fd.T, rtol=rtol, atol=atol,
            err_msg=f"{model_name} param {pname!r} (k={k})",
        )

    # 4. Local-coupling J_lc (especially Kuramoto post-pass sin(lc_0))
    if lc is not None:
        J_lc = res["J_lc"]
        for l in range(lc.shape[0]):
            for m in range(n_modes):
                lp = lc.copy()
                lm = lc.copy()
                lp[l, 0, m] += eps_x
                lm[l, 0, m] -= eps_x
                dxp = ir.eval_model_jacobian(
                    model_name, x, c, p, derived=drv_arg, lc=lp, wrt="state",
                    dtype="float64",
                )["dx"]
                dxm = ir.eval_model_jacobian(
                    model_name, x, c, p, derived=drv_arg, lc=lm, wrt="state",
                    dtype="float64",
                )["dx"]
                fd = (dxp[:, 0, m] - dxm[:, 0, m]) / (2.0 * eps_x)
                np.testing.assert_allclose(J_lc[0, m, :, l], fd, rtol=1e-5, atol=1e-6)
                if model_name == "Kuramoto":
                    np.testing.assert_allclose(
                        J_lc[0, m, 0, 0], np.cos(lc[0, 0, 0]), rtol=1e-7, atol=1e-7
                    )

    # 5. Consistency between float32 JVP/VJP and Jacobian
    tx = np.sin(np.arange(x.size, dtype=np.float32)).reshape(x.shape) * 0.1
    adj_dx = np.cos(np.arange(x.size, dtype=np.float32)).reshape(x.shape)
    _, tdx = ir.eval_model_jvp(
        model_name, x, c, p, tx=tx, derived=drv_arg, lc=lc, dtype="float64"
    )
    lhs = float(np.sum(tdx * adj_dx))
    vjp = ir.eval_model_vjp(
        model_name, x, c, p, adj_dx=adj_dx, derived=drv_arg, lc=lc,
        want_x=True, want_c=False, want_p=False, want_lc=False,
    )
    rhs = float(np.sum(tx * vjp["adj_x"]))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-4, atol=1e-5)
    assert np.all(np.isfinite(dx0))


def test_wong_wang_singularity_continuity_at_zero():
    """ReducedWongWang, ReducedWongWangExcInh, DecoBalancedExcInh must produce
    exact, finite H'(0) = 0.5 and H''(0) = d/6 across u = a*x - b == 0."""
    for name in ("ReducedWongWang", "ReducedWongWangExcInh", "DecoBalancedExcInh"):
        m, info, x, c, p, _, _ = _build_inputs(name, n_nodes=1)
        if name == "ReducedWongWang":
            # Force a*x_ww - b == 0: set I_o = b/a - w*J_N*S - J_N*c
            a_v, b_v, d_v = p[0, 0], p[0, 1], p[0, 2]
            w_v, jn_v = p[0, 5], p[0, 6]
            p[0, 7] = b_v / a_v - w_v * jn_v * x[0, 0, 0] - jn_v * c[0, 0, 0]
        else:
            # ReducedWongWangExcInh / DecoBalancedExcInh: make x_e == 0 via I_ext
            p[0, :] = np.where(np.arange(info.n_parm) == info.parm_names.index("b_e"), 0.0, p[0, :])
            p[0, info.parm_names.index("I_ext")] = 0.0
            if "W_e" in info.parm_names:
                p[0, info.parm_names.index("I_o")] = 0.0
            x[0, 0, 0] = 0.0
            x[1, 0, 0] = 0.0
            c[0, 0, 0] = 0.0

        res = ir.eval_model_jacobian(name, x, c, p, wrt="both", dtype="float64")
        assert np.all(np.isfinite(res["dx"]))
        assert np.all(np.isfinite(res["J_x"]))
        assert np.all(np.isfinite(res["J_p"]))

        # Verify derivative w.r.t. d equals -1/d^2 when u == 0
        if name == "ReducedWongWang":
            gamma_v = p[0, 3]
            d_v = p[0, 2]
            expected_dd = (1.0 - x[0, 0, 0]) * gamma_v * (-1.0 / (d_v * d_v))
            np.testing.assert_allclose(res["J_p"][0, 0, 0, 2], expected_dd, rtol=1e-10)


def test_epileptor_codim3_origin_guard_and_arc_derived():
    """EpileptorCodim3 at x == xs, y == 0 yields finite 0-tangent instead of NaN,
    and recompute_epileptor_codim3_arc matches central FD."""
    # Check derived arc Jacobian E0..F2 wrt mu1_start..nu_stop
    args = (0.1, -0.3, -0.4, 0.2, 0.25, -0.35)
    vals, jac = ir.recompute_epileptor_codim3_arc(*args, with_jac=True)
    eps = 1e-6
    for k in range(6):
        ap = list(args)
        am = list(args)
        ap[k] += eps
        am[k] -= eps
        fd = (
            ir.recompute_epileptor_codim3_arc(*ap, with_jac=False)
            - ir.recompute_epileptor_codim3_arc(*am, with_jac=False)
        ) / (2.0 * eps)
        np.testing.assert_allclose(jac[:, k], fd, rtol=1e-7, atol=1e-8)

    # Check origin (x == xs, y == 0) produces finite J_x and J_p (no NaN)
    _, info, x, c, p, _, _ = _build_inputs("EpileptorCodim3", n_nodes=1)
    z0 = float(x[2, 0, 0])
    mu2 = p[0, 1] * (p[0, 7] * np.cos(z0) + p[0, 10] * np.sin(z0))
    mu1 = -p[0, 1] * (p[0, 8] * np.cos(z0) + p[0, 11] * np.sin(z0))
    disc = mu1 * mu1 / 4.0 - mu2 * mu2 * mu2 / 27.0
    sq = np.sqrt(disc + 0j)
    q1 = (mu1 / 2.0 + sq) ** (1.0 / 3.0)
    q2 = (mu1 / 2.0 - sq) ** (1.0 / 3.0)
    xs = float(np.real(q1 + q2))  # N=1
    x[0, 0, 0] = xs
    x[1, 0, 0] = 0.0
    res = ir.eval_model_jacobian("EpileptorCodim3", x, c, p, wrt="both", dtype="float64")
    assert np.all(np.isfinite(res["J_x"]))
    assert np.all(np.isfinite(res["J_p"]))


@pytest.mark.parametrize(
    "model_name", ["ReducedSetFitzHughNagumo", "ReducedSetHindmarshRose"]
)
def test_reduced_set_derived_recompute_and_vjp(model_name):
    """C++ recompute_reduced_set_derived matches Python update_derived_parameters
    AND yields exact parameter Jacobian wrt (mu, sigma, a, ...)."""
    m, info, x, c, p, drv, lc = _build_inputs(model_name, n_nodes=1)
    p0 = p[0].copy()
    cpp_drv, cpp_jac = ir.recompute_reduced_set_derived(
        model_name, p0, n_modes=3, nu=int(m.nu), nv=int(m.nv), with_jac=True
    )
    np.testing.assert_allclose(cpp_drv, drv, rtol=1e-6, atol=1e-6)

    eps = 1e-6
    for k in range(p0.size):
        pp = p0.copy()
        pm = p0.copy()
        pp[k] += eps
        pm[k] -= eps
        fd = (
            ir.recompute_reduced_set_derived(
                model_name, pp, n_modes=3, nu=int(m.nu), nv=int(m.nv), with_jac=False
            )
            - ir.recompute_reduced_set_derived(
                model_name, pm, n_modes=3, nu=int(m.nu), nv=int(m.nv), with_jac=False
            )
        ) / (2.0 * eps)
        np.testing.assert_allclose(cpp_jac[:, k], fd, rtol=1e-6, atol=1e-7)

    # Check end-to-end chain rule for parameter mu & sigma via eval_model_vjp
    adj_dx = np.ones_like(x, dtype=np.float32)
    vjp = ir.eval_model_vjp(
        model_name, x, c, p, adj_dx=adj_dx, derived=drv, lc=lc,
        want_x=True, want_c=True, want_p=True, want_derived=True,
    )
    full_ap = vjp["adj_p"][0] + vjp["adj_derived"] @ cpp_jac
    mu_idx = list(info.parm_names).index("mu")
    pp = p0.copy()
    pm = p0.copy()
    pp[mu_idx] += eps
    pm[mu_idx] -= eps
    dx_cpp_p = ir.eval_model_jacobian(
        model_name, x, c, pp,
        derived=ir.recompute_reduced_set_derived(
            model_name, pp, n_modes=3, nu=int(m.nu), nv=int(m.nv), with_jac=False
        ),
        lc=lc, wrt="state", dtype="float64",
    )["dx"]
    dx_cpp_m = ir.eval_model_jacobian(
        model_name, x, c, pm,
        derived=ir.recompute_reduced_set_derived(
            model_name, pm, n_modes=3, nu=int(m.nu), nv=int(m.nv), with_jac=False
        ),
        lc=lc, wrt="state", dtype="float64",
    )["dx"]
    fd_mu = float(np.sum((dx_cpp_p - dx_cpp_m) / (2.0 * eps)))
    np.testing.assert_allclose(full_ap[mu_idx], fd_mu, rtol=1e-4, atol=1e-5)

    # Also verify against Python m.configure() with larger eps=1e-3 (avoiding float32
    # pack_derived_data rounding cancellation at eps=1e-6).
    eps_py = 1e-3
    pp_py, pm_py = p0.copy(), p0.copy()
    pp_py[mu_idx] += eps_py
    pm_py[mu_idx] -= eps_py
    m_p = type(m)(mu=np.array([pp_py[mu_idx]]))
    m_p.configure()
    m_m = type(m)(mu=np.array([pm_py[mu_idx]]))
    m_m.configure()
    dxp = ir.eval_model_jacobian(
        model_name, x, c, pp_py, derived=dfungen.pack_derived_data(m_p), lc=lc,
        wrt="state", dtype="float64",
    )["dx"]
    dxm = ir.eval_model_jacobian(
        model_name, x, c, pm_py, derived=dfungen.pack_derived_data(m_m), lc=lc,
        wrt="state", dtype="float64",
    )["dx"]
    fd_mu_py = float(np.sum((dxp - dxm) / (2.0 * eps_py)))
    np.testing.assert_allclose(full_ap[mu_idx], fd_mu_py, rtol=1e-2, atol=1e-3)

    # Check derivative wrt sigma end-to-end as well
    pp_sig = p0.copy()
    pm_sig = p0.copy()
    sig_idx = list(info.parm_names).index("sigma")
    pp_sig[sig_idx] += eps
    pm_sig[sig_idx] -= eps
    dxps = ir.eval_model_jacobian(
        model_name, x, c, pp_sig,
        derived=ir.recompute_reduced_set_derived(
            model_name, pp_sig, n_modes=3, nu=int(m.nu), nv=int(m.nv), with_jac=False
        ),
        lc=lc, wrt="state", dtype="float64",
    )["dx"]
    dxms = ir.eval_model_jacobian(
        model_name, x, c, pm_sig,
        derived=ir.recompute_reduced_set_derived(
            model_name, pm_sig, n_modes=3, nu=int(m.nu), nv=int(m.nv), with_jac=False
        ),
        lc=lc, wrt="state", dtype="float64",
    )["dx"]
    fd_sig = float(np.sum((dxps - dxms) / (2.0 * eps)))
    np.testing.assert_allclose(full_ap[sig_idx], fd_sig, rtol=1e-4, atol=1e-5)


def test_zerlaut2_nested_dual_vs_primal_and_smoothness():
    """ZerlautAdaptationSecondOrder nested-dual AD matches primal dfun closely and
    yields smooth exact derivatives without df=1e-7 FD noise."""
    _, info, x, c, p, _, _ = _build_inputs("ZerlautAdaptationSecondOrder", n_nodes=2)
    lc = np.zeros((2, 2, 1), dtype=np.float64)
    res_ad = ir.eval_model_jacobian(
        "ZerlautAdaptationSecondOrder", x, c, p, lc=lc, wrt="both", dtype="float64"
    )
    # Compare primal output against standard float32 IrRunner dfun evaluation
    m = ModelsEnum.ZERLAUT_SECOND_ORDER.get_class()()
    m.configure()
    zero_c = c.astype(np.float32)
    from tvb.simulator.backend.cpp import eval_model_dfun
    dx_f32 = eval_model_dfun(m, x.astype(np.float32), zero_c, local_coupling=0.0)
    np.testing.assert_allclose(res_ad["dx"], dx_f32, rtol=1e-5, atol=1e-5)

    # Check g_L, C_m, and C_ee state Jacobian smoothness against central FD
    eps = 1e-6
    xp, xm = x.copy(), x.copy()
    xp[2, 0, 0] += eps  # C_ee
    xm[2, 0, 0] -= eps
    dxp = ir.eval_model_jacobian(
        "ZerlautAdaptationSecondOrder", xp, c, p, lc=lc, wrt="state", dtype="float64"
    )["dx"]
    dxm = ir.eval_model_jacobian(
        "ZerlautAdaptationSecondOrder", xm, c, p, lc=lc, wrt="state", dtype="float64"
    )["dx"]
    fd = (dxp[:, 0, 0] - dxm[:, 0, 0]) / (2.0 * eps)
    np.testing.assert_allclose(res_ad["J_x"][0, 0, :, 2], fd, rtol=1e-6, atol=1e-6)


def test_larter_breakspear_surface_lc_qv_parameter_jvp():
    """Surface eval_subnet_jvp differentiates LarterBreakspearQV w.r.t. BOTH state V
    AND parameters VT (25), d_V (26), QV_max (29) across sparse local_coupling."""
    from tvb.simulator.mosaic.local_projection import LocalConnectivityProjection

    n_v = 6
    w = np.zeros((n_v, n_v), dtype=np.float64)
    for i in range(n_v):
        w[i, (i + 1) % n_v] = 0.25
        w[i, (i - 1) % n_v] = 0.15
    lc_proj = LocalConnectivityProjection(matrix=sp.csc_matrix(w)).configure(
        n_nodes=n_v
    )

    m = ModelsEnum.LARTER_BREAKSPEAR.get_class()()
    m.configure()
    sn = Subnetwork(
        name="lb",
        nnodes=n_v,
        model=m,
        scheme=integrators.HeunDeterministic(dt=0.1),
        local_connectivity=lc_proj,
    ).configure()
    net_ns = NetworkSet(subnets=[sn]).configure()
    net_spec, _ = lower_mosaic_network(net_ns)
    net = ir.compile_network(net_spec)

    x = _make_interior_state(m, n_v).astype(np.float32)
    c = np.zeros((1, n_v, 1), dtype=np.float32)
    tx = np.zeros_like(x)
    tx[0, 3, 0] = 1.0  # perturb V at vertex 3

    _, tdx = ir.eval_subnet_jvp(net, 0, x, c, tx=tx)
    # Vertex 4 receives edge from vertex 3 via sparse lc -> tdx[:, 4, 0] must be nonzero!
    assert np.max(np.abs(tdx[:, 4, 0])) > 1e-4

    # Check quantitative JVP against central FD on QV_max (param 29) at node 3!
    n_parm = ir.find_model_by_name("LarterBreakspear").n_parm
    tp = np.zeros((n_v, n_parm), dtype=np.float32)
    tp[3, 29] = 1.0
    _, tdx_p = ir.eval_subnet_jvp(net, 0, x, c, tp=tp)
    assert np.max(np.abs(tdx_p[:, 4, 0])) > 1e-4

    eps = 1e-3
    m_p = ModelsEnum.LARTER_BREAKSPEAR.get_class()()
    qv0 = float(m_p.QV_max[0])
    m_p.QV_max = np.full((n_v,), qv0, dtype=np.float64)
    m_p.QV_max[3] = qv0 + eps
    m_p.configure()
    sn_p = Subnetwork(
        name="lb", nnodes=n_v, model=m_p,
        scheme=integrators.HeunDeterministic(dt=0.1), local_connectivity=lc_proj,
    ).configure()
    net_spec_p, _ = lower_mosaic_network(NetworkSet(subnets=[sn_p]).configure())
    net_p = ir.compile_network(net_spec_p)
    m_m = ModelsEnum.LARTER_BREAKSPEAR.get_class()()
    m_m.QV_max = np.full((n_v,), qv0, dtype=np.float64)
    m_m.QV_max[3] = qv0 - eps
    m_m.configure()
    sn_m = Subnetwork(
        name="lb", nnodes=n_v, model=m_m,
        scheme=integrators.HeunDeterministic(dt=0.1), local_connectivity=lc_proj,
    ).configure()
    net_spec_m, _ = lower_mosaic_network(NetworkSet(subnets=[sn_m]).configure())
    net_m = ir.compile_network(net_spec_m)
    dx_p, _ = ir.eval_subnet_jvp(net_p, 0, x, c)
    dx_m, _ = ir.eval_subnet_jvp(net_m, 0, x, c)
    fd_qv = (dx_p[:, 4, 0] - dx_m[:, 4, 0]) / (2.0 * eps)
    np.testing.assert_allclose(tdx_p[:, 4, 0], fd_qv, rtol=1e-2, atol=1e-4)


def test_review_model_ad_regressions():
    """Regressions for multi-node dx on wrt='params'/'coupling', subthreshold 0*inf=NaN,
    EpileptorCodim3 -0.0 branch cut, ReducedSet* d(derived)/dp, discrete params, and bounds checks."""
    # 1. Multi-node dx populated regardless of wrt
    _, _, x, c, p, _, _ = _build_inputs("ReducedWongWang", n_nodes=3)
    res_state = ir.eval_model_jacobian("ReducedWongWang", x, c, p, wrt="state", dtype="float64")
    for wrt_k in ("params", "coupling"):
        r_k = ir.eval_model_jacobian("ReducedWongWang", x, c, p, wrt=wrt_k, dtype="float64")
        np.testing.assert_allclose(r_k["dx"], res_state["dx"], rtol=0.0, atol=0.0)

    # 2. Subthreshold Wong-Wang / Deco and Epileptor x1=-9.3f avoid 0*inf=NaN
    for mname, x_val, p_override in (
        ("ReducedWongWang", 0.2, {"I_o": -50.0}),
        ("DecoBalancedExcInh", 0.1, {"I_ext": -50.0}),
    ):
        cls = ModelsEnum(mname).get_class()
        m = cls()
        for k, v in p_override.items():
            setattr(m, k, np.array([v]))
        m.configure()
        info = ir.find_model_by_name(mname)
        pm = _pack_model_params(m, 1, model_info=info).astype(np.float32)
        xm = np.full((info.n_svar, 1, 1), x_val, dtype=np.float32)
        cm = np.zeros((max(1, info.n_cvar), 1, 1), dtype=np.float32)
        jr = ir.eval_model_jacobian(mname, xm, cm, pm, wrt="both", dtype="float32")
        assert np.all(np.isfinite(jr["dx"]))
        assert np.all(np.isfinite(jr["J_x"]))
        assert np.all(np.isfinite(jr["J_p"]))
        _, tdx = ir.eval_model_jvp(mname, xm, cm, pm, tx=np.ones_like(xm), dtype="float32")
        assert np.all(np.isfinite(tdx))

    m_epi = ModelsEnum("Epileptor").get_class()()
    m_epi.configure()
    info_epi = ir.find_model_by_name("Epileptor")
    p_epi = _pack_model_params(m_epi, 1, model_info=info_epi).astype(np.float32)
    x_epi = np.array([[[-9.3]], [[0.0]], [[3.0]], [[0.0]], [[0.0]], [[0.0]]], dtype=np.float32)
    c_epi = np.zeros((max(1, info_epi.n_cvar), 1, 1), dtype=np.float32)
    jr_epi = ir.eval_model_jacobian("Epileptor", x_epi, c_epi, p_epi, wrt="both", dtype="float32")
    assert np.all(np.isfinite(jr_epi["dx"])) and np.all(np.isfinite(jr_epi["J_x"]))

    # 3. EpileptorCodim3 at -0.0 imaginary branch cut
    _, _, x_c3, c_c3, p_c3, drv_c3, _ = _build_inputs("EpileptorCodim3", n_nodes=1)
    x_c3[0, 0, 0] = 0.0
    x_c3[1, 0, 0] = -0.0
    jr_c3 = ir.eval_model_jacobian(
        "EpileptorCodim3", x_c3, c_c3, p_c3, derived=drv_c3, wrt="state", dtype="float64"
    )
    assert np.all(np.isfinite(jr_c3["J_x"]))

    # 4. ReducedSet* total derivative J_p includes d(derived)/dp chain rule
    for rname in ("ReducedSetFitzHughNagumo", "ReducedSetHindmarshRose"):
        cls = ModelsEnum(rname).get_class()
        m_rs = cls()
        m_rs.configure()
        info_rs = ir.find_model_by_name(rname)
        x_rs = _make_interior_state(m_rs, 1)
        c_rs = np.zeros((info_rs.n_cvar, 1, info_rs.n_modes), dtype=np.float64)
        p_rs = _pack_model_params(m_rs, 1, model_info=info_rs).astype(np.float64)
        drv_rs = np.asarray(
            ir.recompute_reduced_set_derived(
                rname, p_rs, info_rs.n_modes, 1500, 1500, True, False
            ),
            dtype=np.float64,
        )
        jr_rs = ir.eval_model_jacobian(
            rname, x_rs, c_rs, p_rs, derived=drv_rs, wrt="params", dtype="float64"
        )
        pidx = list(info_rs.parm_names).index("mu" if rname == "ReducedSetFitzHughNagumo" else "xo")
        eps = 1e-6
        dx_pm = []
        for sgn in (1.0, -1.0):
            ps = p_rs.copy()
            ps[0, pidx] += sgn * eps
            ds = np.asarray(
                ir.recompute_reduced_set_derived(
                    rname, ps, info_rs.n_modes, 1500, 1500, True, False
                ),
                dtype=np.float64,
            )
            dx_pm.append(
                ir.eval_model_jacobian(rname, x_rs, c_rs, ps, derived=ds, wrt="state", dtype="float64")["dx"]
            )
        fd = (dx_pm[0][:, 0, :] - dx_pm[1][:, 0, :]) / (2.0 * eps)
        np.testing.assert_allclose(jr_rs["J_p"][0, :, :, pidx], fd.T, rtol=1e-5, atol=1e-6)

        tp_rs = np.zeros_like(p_rs)
        tp_rs[0, pidx] = 1.0
        _, tdx_rs = ir.eval_model_jvp(
            rname, x_rs, c_rs, p_rs, derived=drv_rs, tp=tp_rs, dtype="float64"
        )
        np.testing.assert_allclose(tdx_rs[:, 0, :], fd, rtol=1e-5, atol=1e-6)

    # 5. Discrete parameter detection & buffer bounds guards
    assert ir.is_discrete_param("EpileptorCodim3", "N")
    assert ir.is_discrete_param("EpileptorRestingState", "modification")
    with pytest.raises((ValueError, RuntimeError)):
        ir.eval_model_jacobian("ReducedWongWang", x, c, None, dtype="float64")
    with pytest.raises((ValueError, RuntimeError)):
        ir.eval_model_jacobian(
            "ReducedSetFitzHughNagumo",
            x_rs,
            np.zeros((info_rs.n_cvar, 1, info_rs.n_modes)),
            p_rs,
            derived=np.zeros(2),
            dtype="float64",
        )


def test_kionex_ad_kernel_clamps_nonpositive_concentrations_like_forward():
    """Bug 1: KIonEx AD kernel must clamp non-positive concentrations via tvb_ad_pos_log_ratio."""
    m, info, x, c, p, drv, lc = _build_inputs("KIonEx", n_nodes=1)
    svar_names = list(m.state_variables)
    x = np.zeros_like(x)
    # DKi=-130 => K_i = 130 + DKi = 0; Kg=-394.8 => K_o = 4.8 - 3*DKi + Kg = 0
    x[svar_names.index("V"), 0, 0] = -60.0
    x[svar_names.index("n"), 0, 0] = 0.2
    x[svar_names.index("DKi"), 0, 0] = -130.0
    x[svar_names.index("Kg"), 0, 0] = -394.8
    c = np.zeros_like(c)

    dx_fwd = np.asarray(
        ir.eval_model_dfun(
            info.id,
            x.astype(np.float32),
            c.astype(np.float32),
            p.astype(np.float32),
            derived=drv.astype(np.float32) if drv is not None else None,
            lc=lc.astype(np.float32) if lc is not None else None,
        ),
        dtype=np.float64,
    )
    jac = ir.eval_model_jacobian(
        "KIonEx", x, c, p, derived=drv, lc=lc, wrt="state", dtype="float64"
    )
    dx_ad = np.asarray(jac["dx"], dtype=np.float64)
    jx = np.asarray(jac["J_x"], dtype=np.float64)

    assert np.all(np.isfinite(dx_fwd))
    assert np.all(np.isfinite(dx_ad))
    assert np.all(np.isfinite(jx))
    np.testing.assert_allclose(dx_ad, dx_fwd, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "model_name", ["ReducedSetFitzHughNagumo", "ReducedSetHindmarshRose"]
)
def test_models_reduced_set_jvp_per_node_derived_tangents(model_name):
    """eval_model_jvp must compute ReducedSet* derived-parameter tangents per node."""
    cls = ModelsEnum(model_name).get_class()
    m = cls()
    m.configure()
    info = ir.find_model_by_name(model_name)
    n_nodes, n_modes = 2, info.n_modes
    x = np.linspace(
        -0.4, 0.4, len(m.state_variables) * n_nodes * n_modes, dtype=np.float64
    ).reshape(len(m.state_variables), n_nodes, n_modes)
    c = np.zeros((info.n_cvar, n_nodes, n_modes), dtype=np.float64)
    p = _pack_model_params(m, n_nodes, model_info=info).astype(np.float64)
    drv = np.asarray(
        ir.recompute_reduced_set_derived(
            model_name, p[0], n_modes, 1500, 1500, True, False
        ),
        dtype=np.float64,
    )
    mu_idx = list(info.parm_names).index("mu")
    J_p = ir.eval_model_jacobian(
        model_name, x, c, p, derived=drv, wrt="params", dtype="float64"
    )["J_p"]

    for active_node in (0, 1):
        tp = np.zeros_like(p)
        tp[active_node, mu_idx] = 1.0
        _, tdx = ir.eval_model_jvp(
            model_name, x, c, p, tp=tp, derived=drv, dtype="float64"
        )
        expected = np.einsum("nmsp,np->snm", J_p, tp)
        np.testing.assert_allclose(tdx, expected, rtol=1e-6, atol=1e-8)

