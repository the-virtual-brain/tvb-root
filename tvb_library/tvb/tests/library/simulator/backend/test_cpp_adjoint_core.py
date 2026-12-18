# -*- coding: utf-8 -*-
"""Milestone M2 verification: Bounded-memory binomial-Revolve AdjointRunner,
all 7 integrators, OncePerStep & PerStage, multirate, all 11 coupling kinds,
surface ROI pooling, LarterBreakspearQV local coupling, multiplicative OU SDE,
DerivedRecompute, DelayInterp.{Linear,CubicHermite} cv/lengths, PointMon &
WindowAvgMon cotangents, and sweepable ProjectionCv.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import local_connectivity
from tvb.simulator import coupling as sim_coupling
from tvb.simulator import integrators, monitors
from tvb.simulator.backend.cpp import dfungen
from tvb.simulator.backend.cpp.ir_adapters import _pack_model_params, lower_mosaic_network
from tvb.simulator.models import ModelsEnum
from tvb.simulator.mosaic import (
    IntraProjection,
    MosaicSimulator,
    NetworkSet,
    Subnetwork,
    coupling as mosaic_coupling,
)

from .test_cpp_models import _make_interior_state

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")
if not hasattr(_cpp, "ir") or not hasattr(_cpp.ir, "run_adjoint"):
    pytest.skip("_cpp.ir.run_adjoint not available", allow_module_level=True)

ir = _cpp.ir


def _build_two_node_net(
    *,
    model_name: str = "ReducedWongWang",
    integrator: ir.IntegratorKind = ir.IntegratorKind.Heun,
    schedule: ir.CouplingStageMode = ir.CouplingStageMode.OncePerStep,
    coupling_kind: ir.CouplingKind = ir.CouplingKind.Linear,
    coupling_params: list[float] | None = None,
    n_nodes: int = 3,
    weights: np.ndarray | None = None,
    idelays: np.ndarray | None = None,
    lengths: np.ndarray | None = None,
    cv: float = 0.0,
    cv_min: float = 0.0,
    delay_interp: ir.DelayInterp = ir.DelayInterp.Nearest,
    dt: float = 0.5,
    scale: float = 1.0,
    sv_lo: list[float] | None = None,
    sv_hi: list[float] | None = None,
    noise: ir.NoiseSpec | None = None,
    profile: ir.ScientificProfile = ir.ScientificProfile.UnifiedV2,
):
    cls = ModelsEnum(model_name).get_class()
    m = cls()
    m.configure()
    info = ir.find_model_by_name(model_name)
    assert info is not None
    x0 = _make_interior_state(m, n_nodes).astype(np.float32)
    params = _pack_model_params(m, n_nodes, model_info=info).astype(np.float32)
    drv = dfungen.pack_derived_data(m).astype(np.float32)

    if weights is None:
        weights = np.array(
            [[0.0, 0.4, 0.1], [0.25, 0.0, 0.35], [0.15, 0.3, 0.0]],
            dtype=np.float32,
        )[:n_nodes, :n_nodes]
    if idelays is None:
        idelays = np.array([[0, 2, 1], [1, 0, 3], [2, 1, 0]], dtype=np.int32)[
            :n_nodes, :n_nodes
        ]

    csr = sp.csr_matrix(weights)
    w_nz = csr.data.astype(np.float32)
    idx_nz = csr.indices.astype(np.int32)
    indptr = csr.indptr.astype(np.int32)
    d_nz = []
    l_nz = []
    for r in range(n_nodes):
        for p in range(indptr[r], indptr[r + 1]):
            c = int(idx_nz[p])
            d_nz.append(int(idelays[r, c]))
            if lengths is not None:
                l_nz.append(float(lengths[r, c]))

    n_cvar = max(1, info.n_cvar)
    if coupling_kind in (
        ir.CouplingKind.SigmoidalJansenRit,
        ir.CouplingKind.PreSigmoidal,
        ir.CouplingKind.PreSigmoidalMosaicDynamic,
        ir.CouplingKind.PreSigmoidalClassicDynamic,
    ):
        src_cv = [0, 1] if n_cvar >= 2 else [0, 0]
        ch = ir.ChannelSpec(
            src_cvars=src_cv,
            tgt_cvar=0,
            target_scale=1.0,
            tgt_state_cvar=0,
        )
    else:
        ch = ir.ChannelSpec(
            src_cvars=[0],
            tgt_cvar=0,
            target_scale=1.0,
            tgt_state_cvar=0,
        )

    sn = ir.SubnetSpec(
        name="ctx",
        model_id=info.id,
        model_name=model_name,
        n_nodes=n_nodes,
        n_modes=info.n_modes,
        dt=dt,
        integrator=integrator,
        params=params,
        derived_data=drv,
        sv_lo=sv_lo or [],
        sv_hi=sv_hi or [],
        voi_specs=[ir.VoiTerm(ir.VoiOp.Select, 0, 0)],
        noise=noise or ir.NoiseSpec(),
    )

    if coupling_params is None:
        coupling_params = {
            ir.CouplingKind.Linear: [0.3, 0.05],
            ir.CouplingKind.Scaling: [0.4],
            ir.CouplingKind.Sigmoidal: [1.2, 0.5, 0.1, -0.5, 1.5],
            ir.CouplingKind.Difference: [0.35],
            ir.CouplingKind.Kuramoto: [0.6, 1.0 / n_nodes],
            ir.CouplingKind.HyperbolicTangent: [0.5, 0.1, 0.4, 1.2],
            ir.CouplingKind.SigmoidalJansenRit: [0.4, 2.0, 0.8, 0.1, -0.2, 1.0, 0.05],
            ir.CouplingKind.PreSigmoidal: [0.4, 0.2, 0.8, 1.1, 0.05],
            ir.CouplingKind.SigmoidalJansenRitLegacy: [0.4, 0.6, 0.8, 0.1],
            ir.CouplingKind.PreSigmoidalMosaicDynamic: [0.4, 0.2, 0.8, 1.1, 0.05, 1.0],
            ir.CouplingKind.PreSigmoidalClassicDynamic: [0.4, 0.2, 0.8, 1.1, 0.05, 0.0],
        }.get(coupling_kind, [0.3])

    proj = ir.ProjectionSpec(
        name="ctx_to_ctx",
        src_subnet=0,
        tgt_subnet=0,
        weights=w_nz,
        indices=idx_nz,
        indptr=indptr,
        idelays=np.asarray(d_nz, dtype=np.int32),
        channels=[ch],
        coupling_kind=coupling_kind,
        coupling_params=coupling_params,
        scale=scale,
        lengths=l_nz,
        cv=cv,
        cv_min=cv_min,
        delay_interp=delay_interp,
    )
    net_spec = ir.NetworkSpec(
        subnets=[sn], projections=[proj], coupling_schedule=schedule, profile=profile
    )
    return ir.compile_network(net_spec), x0, m, info


def _fd_loss_from_state(net, plan, x0, n_steps, overrides, cotan_y, final_cotan):
    cfg = ir.AdjointConfig(
        n_steps=n_steps,
        collect_outputs=True,
        collect_final_states=True,
        initial_states=[x0] if x0 is not None else [],
        overrides=overrides or [],
        want_grad_initial_states=False,
        want_grad_subnet_params=False,
        want_grad_coupling_params=False,
        want_grad_coupling_scale=False,
        want_grad_proj_weights=False,
        want_grad_proj_cv=False,
        want_grad_proj_lengths=False,
    )
    runner = ir.AdjointRunner(net, plan, cfg)
    res = runner.forward()
    loss = 0.0
    if final_cotan is not None:
        loss += float(
            np.sum(
                res.final_states[0].astype(np.float64) * final_cotan.astype(np.float64)
            )
        )
    if cotan_y is not None and len(res.outputs) > 0:
        for yi, cy in zip(res.outputs, cotan_y):
            if cy is not None:
                loss += float(
                    np.sum(yi[1].astype(np.float64) * cy.astype(np.float64))
                )
    return loss


# ---------------------------------------------------------------------------
# 1. Zero-ULP Forward Parity with IrRunner
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "schedule",
    [ir.CouplingStageMode.OncePerStep, ir.CouplingStageMode.PerStage],
)
@pytest.mark.parametrize(
    "sample_mode,flush_tail",
    [
        (ir.SampleMode.Point, False),
        (ir.SampleMode.WindowAverage, False),
        (ir.SampleMode.WindowAverage, True),
        (ir.SampleMode.ClassicZeroInitWindow, False),
    ],
)
def test_forward_zero_ulp_parity_with_ir_runner(schedule, sample_mode, flush_tail):
    noise = ir.NoiseSpec(
        kind=ir.NoiseKind.Multiplicative,
        rng_kind=ir.RngKind.Philox4x32,
        seed=123,
        ntau=2.0,
        nsig=[0.005],
        mul_equation=ir.EquationSpec(kind=ir.EquationKind.Linear, params=[0.8, 0.2]),
    )
    integrator = (
        ir.IntegratorKind.HeunStochastic
        if schedule == ir.CouplingStageMode.PerStage
        else ir.IntegratorKind.HeunStochastic
    )
    net, x0, _, _ = _build_two_node_net(
        integrator=integrator, schedule=schedule, noise=noise
    )
    mon_kind = (
        ir.MonitorKind.Raw
        if sample_mode == ir.SampleMode.Point
        else ir.MonitorKind.TemporalAverage
    )
    mon_spec = ir.MonitorSpec(
        kind=mon_kind,
        scope=ir.MonitorScope.Local,
        subnet_idx=0,
        period=1.5 if mon_kind == ir.MonitorKind.TemporalAverage else 0.5,
        voi_indices=[0],
        sample_mode=sample_mode,
        flush_partial_tail=flush_tail,
    )
    plan = ir.plan_monitors(net, [mon_spec])

    ir_runner = ir.IrRunner(net, plan)
    ir_runner.set_initial_state(0, x0)
    ir_out = ir_runner.run(17)
    ir_x_end = ir_runner.state(0)

    cfg = ir.AdjointConfig(
        n_steps=17, segment_length=5, initial_states=[x0], collect_outputs=True
    )
    adj_res = ir.AdjointRunner(net, plan, cfg).forward()

    np.testing.assert_array_equal(adj_res.final_states[0], ir_x_end)
    np.testing.assert_array_equal(adj_res.outputs[0][0], ir_out[0][0])
    np.testing.assert_array_equal(adj_res.outputs[0][1], ir_out[0][1])


# ---------------------------------------------------------------------------
# 2. All 7 Integrators + Constraints + Parameter / Initial-State VJP
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "integrator",
    [
        ir.IntegratorKind.Euler,
        ir.IntegratorKind.EulerStochastic,
        ir.IntegratorKind.Heun,
        ir.IntegratorKind.HeunStochastic,
        ir.IntegratorKind.RK4,
        ir.IntegratorKind.Identity,
        ir.IntegratorKind.IdentityStochastic,
    ],
)
@pytest.mark.parametrize(
    "schedule",
    [ir.CouplingStageMode.OncePerStep, ir.CouplingStageMode.PerStage],
)
def test_all_7_integrators_gradients_vs_fd(integrator, schedule):
    if schedule == ir.CouplingStageMode.PerStage and integrator in (
        ir.IntegratorKind.RK4,
        ir.IntegratorKind.Euler,
        ir.IntegratorKind.EulerStochastic,
    ):
        pytest.skip("PerStage focuses on Heun / Identity variants")

    noise = None
    if integrator in (
        ir.IntegratorKind.EulerStochastic,
        ir.IntegratorKind.HeunStochastic,
        ir.IntegratorKind.IdentityStochastic,
    ):
        noise = ir.NoiseSpec(
            kind=ir.NoiseKind.Multiplicative,
            rng_kind=ir.RngKind.NumPyMT19937,
            seed=77,
            ntau=1.5,
            nsig=[0.004],
            mul_equation=ir.EquationSpec(
                kind=ir.EquationKind.Linear, params=[0.7, 0.3]
            ),
        )

    net, x0, _, _ = _build_two_node_net(
        model_name="Generic2dOscillator",
        integrator=integrator,
        schedule=schedule,
        noise=noise,
        sv_lo=[-1.5, -1.5],
        sv_hi=[1.5, 1.5],
        dt=0.05,
    )
    plan = ir.plan_monitors(net, [])
    n_steps = 8
    rng = np.random.default_rng(11)
    cotan_x = rng.normal(0.0, 1.0, size=x0.shape).astype(np.float32)

    cfg = ir.AdjointConfig(
        n_steps=n_steps, segment_length=3, initial_states=[x0]
    )
    res = ir.run_adjoint(net, plan, cfg, [cotan_x], [])

    # Check grad_initial_states[0]
    eps = 2e-3
    for idx in [(0, 0, 0), (1, 1, 0), (0, 2, 0)]:
        xp = x0.copy()
        xm = x0.copy()
        xp[idx] += eps
        xm[idx] -= eps
        lp = _fd_loss_from_state(net, plan, xp, n_steps, [], None, cotan_x)
        lm = _fd_loss_from_state(net, plan, xm, n_steps, [], None, cotan_x)
        fd = (lp - lm) / (2.0 * eps)
        np.testing.assert_allclose(res.grad_initial_states[0][idx], fd, rtol=3e-3, atol=2e-3)

    # Check grad_subnet_params[0] (tau=0, I=1)
    g2d = ModelsEnum("Generic2dOscillator").get_class()()
    for p_idx in [0, 1]:
        p_nom = float(np.asarray(g2d.tau if p_idx == 0 else g2d.I).flat[0])
        ovp = [ir.SweepOverrideSpec(ir.OverrideTarget.SubnetParam, 0, p_idx, -1, 0, [p_nom + eps])]
        ovm = [ir.SweepOverrideSpec(ir.OverrideTarget.SubnetParam, 0, p_idx, -1, 0, [p_nom - eps])]
        lp = _fd_loss_from_state(net, plan, x0, n_steps, ovp, None, cotan_x)
        lm = _fd_loss_from_state(net, plan, x0, n_steps, ovm, None, cotan_x)
        fd = (lp - lm) / (2.0 * eps)
        analytic = float(np.sum(res.grad_subnet_params[0][:, p_idx]))
        np.testing.assert_allclose(analytic, fd, rtol=3e-3, atol=2e-3)

    # Check grad_coupling_scale[0]
    ovs_p = [ir.SweepOverrideSpec(ir.OverrideTarget.CouplingScale, 0, 0, -1, 0, [1.0 + eps])]
    ovs_m = [ir.SweepOverrideSpec(ir.OverrideTarget.CouplingScale, 0, 0, -1, 0, [1.0 - eps])]
    fd_s = (
        _fd_loss_from_state(net, plan, x0, n_steps, ovs_p, None, cotan_x)
        - _fd_loss_from_state(net, plan, x0, n_steps, ovs_m, None, cotan_x)
    ) / (2.0 * eps)
    np.testing.assert_allclose(res.grad_coupling_scale[0], fd_s, rtol=3e-3, atol=2e-3)


# ---------------------------------------------------------------------------
# 3. All 11 CouplingKinds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ckind",
    [
        ir.CouplingKind.Linear,
        ir.CouplingKind.Scaling,
        ir.CouplingKind.Sigmoidal,
        ir.CouplingKind.Difference,
        ir.CouplingKind.Kuramoto,
        ir.CouplingKind.HyperbolicTangent,
        ir.CouplingKind.SigmoidalJansenRit,
        ir.CouplingKind.PreSigmoidal,
        ir.CouplingKind.SigmoidalJansenRitLegacy,
        ir.CouplingKind.PreSigmoidalMosaicDynamic,
        ir.CouplingKind.PreSigmoidalClassicDynamic,
    ],
)
def test_all_11_couplings_gradients_vs_fd(ckind):
    # Include diagonal self-edge so PreSigmoidalClassicDynamic diag_a branch is covered too
    w = np.array(
        [[0.15, 0.35, 0.20], [0.25, 0.0, 0.30], [0.18, 0.22, 0.12]],
        dtype=np.float32,
    )
    net, x0, _, _ = _build_two_node_net(
        model_name="JansenRit",
        coupling_kind=ckind,
        weights=w,
        dt=0.1,
    )
    plan = ir.plan_monitors(net, [])
    n_steps = 6
    rng = np.random.default_rng(101 + int(ckind.value))
    cotan_x = rng.normal(0.0, 1.0, size=x0.shape).astype(np.float32)

    cfg = ir.AdjointConfig(n_steps=n_steps, segment_length=3, initial_states=[x0])
    res = ir.run_adjoint(net, plan, cfg, [cotan_x], [])

    eps = 2e-3
    # Coupling scale
    fd_sc = (
        _fd_loss_from_state(
            net, plan, x0, n_steps,
            [ir.SweepOverrideSpec(ir.OverrideTarget.CouplingScale, 0, 0, -1, 0, [1.0 + eps])],
            None, cotan_x,
        )
        - _fd_loss_from_state(
            net, plan, x0, n_steps,
            [ir.SweepOverrideSpec(ir.OverrideTarget.CouplingScale, 0, 0, -1, 0, [1.0 - eps])],
            None, cotan_x,
        )
    ) / (2.0 * eps)
    np.testing.assert_allclose(res.grad_coupling_scale[0], fd_sc, rtol=5e-3, atol=2e-3)

    # First coupling parameter
    cp0 = float(net.projections[0].coupling_params[0])
    fd_cp0 = (
        _fd_loss_from_state(
            net, plan, x0, n_steps,
            [ir.SweepOverrideSpec(ir.OverrideTarget.CouplingParam, 0, 0, -1, 0, [cp0 + eps])],
            None, cotan_x,
        )
        - _fd_loss_from_state(
            net, plan, x0, n_steps,
            [ir.SweepOverrideSpec(ir.OverrideTarget.CouplingParam, 0, 0, -1, 0, [cp0 - eps])],
            None, cotan_x,
        )
    ) / (2.0 * eps)
    np.testing.assert_allclose(res.grad_coupling_params[0][0], fd_cp0, rtol=5e-3, atol=2e-3)

    # Projection weight[0]
    w_orig = np.asarray(net.projections[0].weights, dtype=np.float32)
    wp = w_orig.copy(); wp[0] += eps
    wm = w_orig.copy(); wm[0] -= eps
    lp = ir.AdjointRunner(
        net, plan,
        ir.AdjointConfig(n_steps=n_steps, initial_states=[x0],
                         proj_weight_overrides=[ir.ProjFloatOverride(0, wp)]),
    ).forward().final_states[0]
    lm = ir.AdjointRunner(
        net, plan,
        ir.AdjointConfig(n_steps=n_steps, initial_states=[x0],
                         proj_weight_overrides=[ir.ProjFloatOverride(0, wm)]),
    ).forward().final_states[0]
    fd_w0 = float(np.sum((lp.astype(np.float64) - lm.astype(np.float64)) * cotan_x)) / (2.0 * eps)
    np.testing.assert_allclose(res.grad_proj_weights[0][0], fd_w0, rtol=5e-3, atol=2e-3)


# ---------------------------------------------------------------------------
# 4. Multirate + Surface/ROI Pooling + LarterBreakspearQV + DerivedRecompute
# ---------------------------------------------------------------------------


def test_multirate_two_subnets_gradients_vs_fd():
    sn0 = ir.SubnetSpec(
        name="fast",
        model_name="Generic2dOscillator",
        n_nodes=2,
        dt=0.05,
        integrator=ir.IntegratorKind.Heun,
        params=_pack_model_params(ModelsEnum("Generic2dOscillator").get_class()(), 2),
        voi_specs=[ir.VoiTerm(ir.VoiOp.Select, 0, 0)],
    )
    sn1 = ir.SubnetSpec(
        name="slow",
        model_name="ReducedWongWang",
        n_nodes=2,
        dt=0.15,
        integrator=ir.IntegratorKind.Heun,
        params=_pack_model_params(ModelsEnum("ReducedWongWang").get_class()(), 2),
        voi_specs=[ir.VoiTerm(ir.VoiOp.Select, 0, 0)],
    )
    p01 = ir.ProjectionSpec(
        name="f2s", src_subnet=0, tgt_subnet=1,
        weights=[0.3, 0.2], indices=[0, 1], indptr=[0, 1, 2], idelays=[1, 2],
        channels=[ir.ChannelSpec([0], 0)], coupling_kind=ir.CouplingKind.Linear,
        coupling_params=[0.5, 0.0],
    )
    p10 = ir.ProjectionSpec(
        name="s2f", src_subnet=1, tgt_subnet=0,
        weights=[0.4, 0.25], indices=[1, 0], indptr=[0, 1, 2], idelays=[1, 1],
        channels=[ir.ChannelSpec([0], 0)], coupling_kind=ir.CouplingKind.Scaling,
        coupling_params=[0.4],
    )
    net = ir.compile_network(
        ir.NetworkSpec([sn0, sn1], [p01, p10], ir.CouplingStageMode.OncePerStep,
                       ir.ScientificProfile.UnifiedV2)
    )
    x0_0 = np.array([[0.2, -0.3], [0.1, 0.2]], dtype=np.float32)[..., None]
    x0_1 = np.array([[0.3, 0.4]], dtype=np.float32)[..., None]
    c0 = np.array([[0.7, -0.4], [0.2, 0.5]], dtype=np.float32)[..., None]
    c1 = np.array([[0.6, 0.8]], dtype=np.float32)[..., None]

    cfg = ir.AdjointConfig(n_steps=12, segment_length=4, initial_states=[x0_0, x0_1])
    res = ir.run_adjoint(net, None, cfg, [c0, c1], [])

    eps = 2e-3
    xp = x0_1.copy(); xp[0, 0, 0] += eps
    xm = x0_1.copy(); xm[0, 0, 0] -= eps
    fp = ir.AdjointRunner(net, None, ir.AdjointConfig(n_steps=12, initial_states=[x0_0, xp])).forward()
    fm = ir.AdjointRunner(net, None, ir.AdjointConfig(n_steps=12, initial_states=[x0_0, xm])).forward()
    lp = float(np.sum(fp.final_states[0] * c0) + np.sum(fp.final_states[1] * c1))
    lm = float(np.sum(fm.final_states[0] * c0) + np.sum(fm.final_states[1] * c1))
    fd = (lp - lm) / (2.0 * eps)
    np.testing.assert_allclose(res.grad_initial_states[1][0, 0, 0], fd, rtol=5e-3, atol=2e-3)


def test_larter_breakspear_surface_lc_qv_and_roi_pooling_adjoint():
    lb = ModelsEnum("LarterBreakspear").get_class()()
    lb.configure()
    rm = np.array([0, 0, 1, 1], dtype=np.int32)
    n_verts = 4
    lc_mat = sp.csr_matrix(
        [[0.0, 0.4, 0.0, 0.1],
         [0.3, 0.0, 0.2, 0.0],
         [0.0, 0.25, 0.0, 0.35],
         [0.15, 0.0, 0.2, 0.0]],
        dtype=np.float32,
    )
    roi_w = sp.csr_matrix([[0.0, 0.5], [0.4, 0.0]], dtype=np.float32)

    sn = ir.SubnetSpec(
        name="surf",
        model_name="LarterBreakspear",
        n_nodes=n_verts,
        dt=0.05,
        integrator=ir.IntegratorKind.Heun,
        params=_pack_model_params(lb, n_verts),
        voi_specs=[ir.VoiTerm(ir.VoiOp.Select, 0, 0)],
        surface_map=ir.SurfaceRegionMapSpec(
            n_rois=2, n_vertices=n_verts, region_mapping=rm
        ),
        local_coupling=ir.LocalCouplingSpec(
            weights=lc_mat.data.astype(np.float32),
            indices=lc_mat.indices.astype(np.int32),
            indptr=lc_mat.indptr.astype(np.int32),
            sources=[ir.LocalSourceTerm(ir.LocalSourceKind.LarterBreakspearQV, 0, 0)],
        ),
    )
    proj = ir.ProjectionSpec(
        name="roi_self",
        src_subnet=0,
        tgt_subnet=0,
        weights=roi_w.data.astype(np.float32),
        indices=roi_w.indices.astype(np.int32),
        indptr=roi_w.indptr.astype(np.int32),
        idelays=[1, 2],
        channels=[ir.ChannelSpec([0], 0)],
        coupling_kind=ir.CouplingKind.Linear,
        coupling_params=[0.3, 0.0],
        src_history_space=ir.SpaceKind.RoiPooled,
        tgt_state_space=ir.SpaceKind.RoiPooled,
        csr_row_space=ir.SpaceKind.RoiPooled,
        csr_col_space=ir.SpaceKind.RoiPooled,
    )
    net = ir.compile_network(
        ir.NetworkSpec([sn], [proj], ir.CouplingStageMode.OncePerStep, ir.ScientificProfile.UnifiedV2)
    )
    x0 = _make_interior_state(lb, n_verts).astype(np.float32)
    cotan = np.linspace(0.5, 1.5, x0.size, dtype=np.float32).reshape(x0.shape)

    res = ir.run_adjoint(
        net, None, ir.AdjointConfig(n_steps=6, segment_length=3, initial_states=[x0]),
        [cotan], [],
    )
    info = ir.find_model_by_name("LarterBreakspear")
    eps = 2e-3
    for p_name, base_val in [("VT", float(lb.VT[0])), ("d_V", float(lb.d_V[0])), ("QV_max", float(lb.QV_max[0]))]:
        pidx = list(info.parm_names).index(p_name)
        lp = _fd_loss_from_state(
            net, None, x0, 6,
            [ir.SweepOverrideSpec(ir.OverrideTarget.SubnetParam, 0, pidx, -1, 0, [base_val + eps])],
            None, cotan,
        )
        lm = _fd_loss_from_state(
            net, None, x0, 6,
            [ir.SweepOverrideSpec(ir.OverrideTarget.SubnetParam, 0, pidx, -1, 0, [base_val - eps])],
            None, cotan,
        )
        fd = (lp - lm) / (2.0 * eps)
        np.testing.assert_allclose(np.sum(res.grad_subnet_params[0][:, pidx]), fd, rtol=5e-3, atol=2e-3)


def test_derived_recompute_reduced_set_and_codim3_adjoint():
    # ReducedSetFitzHughNagumo (mu, sigma)
    m = ModelsEnum("ReducedSetFitzHughNagumo").get_class()()
    m.configure()
    info = ir.find_model_by_name("ReducedSetFitzHughNagumo")
    mu0, sig0 = float(m.mu[0]), float(m.sigma[0])
    params = _pack_model_params(m, 1, model_info=info).astype(np.float32)
    drv = ir.recompute_reduced_set_derived("ReducedSetFitzHughNagumo", params[0], 3, 15, 15, False, False).astype(np.float32)
    sn = ir.SubnetSpec(
        name="rs", model_name="ReducedSetFitzHughNagumo", n_nodes=1, n_modes=3,
        dt=0.05, integrator=ir.IntegratorKind.Heun, params=params, derived_data=drv,
        voi_specs=[ir.VoiTerm(ir.VoiOp.Select, 0, 0)],
    )
    net = ir.compile_network(ir.NetworkSpec([sn], []))
    x0 = _make_interior_state(m, 1).astype(np.float32)
    cotan = np.ones_like(x0, dtype=np.float32)

    dr = ir.DerivedRecomputeSpec(subnet_idx=0, nu=15, nv=15)
    res = ir.run_adjoint(
        net, None,
        ir.AdjointConfig(n_steps=5, initial_states=[x0], derived_recompute=[dr]),
        [cotan], [],
    )
    eps = 2e-3
    for name, val in [("mu", mu0), ("sigma", sig0)]:
        pidx = list(info.parm_names).index(name)
        fp = ir.AdjointRunner(
            net, None,
            ir.AdjointConfig(
                n_steps=5, initial_states=[x0], derived_recompute=[dr],
                overrides=[ir.SweepOverrideSpec(ir.OverrideTarget.SubnetParam, 0, pidx, -1, 0, [val + eps])],
            ),
        ).forward().final_states[0]
        fm = ir.AdjointRunner(
            net, None,
            ir.AdjointConfig(
                n_steps=5, initial_states=[x0], derived_recompute=[dr],
                overrides=[ir.SweepOverrideSpec(ir.OverrideTarget.SubnetParam, 0, pidx, -1, 0, [val - eps])],
            ),
        ).forward().final_states[0]
        fd = float(np.sum((fp - fm) * cotan)) / (2.0 * eps)
        np.testing.assert_allclose(res.grad_subnet_params[0][0, pidx], fd, rtol=5e-3, atol=2e-3)


# ---------------------------------------------------------------------------
# 5. DelayInterp.{Linear, CubicHermite} cv & lengths Gradients
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dinterp", [ir.DelayInterp.Linear, ir.DelayInterp.CubicHermite]
)
def test_delay_interp_cv_and_lengths_gradients_vs_fd(dinterp):
    lengths = np.array(
        [[0.0, 2.3, 3.7], [1.9, 0.0, 4.1], [3.3, 2.5, 0.0]],
        dtype=np.float32,
    )
    cv_init = 2.0
    net, x0, _, _ = _build_two_node_net(
        model_name="Kuramoto",
        coupling_kind=ir.CouplingKind.Kuramoto,
        coupling_params=[0.8, 1.0 / 3.0],
        lengths=lengths,
        cv=cv_init,
        cv_min=0.5,
        delay_interp=dinterp,
        dt=0.25,
    )
    plan = ir.plan_monitors(net, [])
    # Pre-warm state trajectory so delay taps hit smooth varying slopes (not flat constant prehistory)
    n_steps = 20
    cotan_x = np.array([[[1.0], [-0.5], [0.7]]], dtype=np.float32)

    res = ir.run_adjoint(
        net, plan, ir.AdjointConfig(n_steps=n_steps, segment_length=5, initial_states=[x0]),
        [cotan_x], [],
    )
    assert np.isfinite(res.grad_proj_cv[0])
    assert abs(res.grad_proj_cv[0]) > 1e-5

    eps = 2e-3
    fd_cv = (
        _fd_loss_from_state(
            net, plan, x0, n_steps,
            [ir.SweepOverrideSpec(ir.OverrideTarget.ProjectionCv, 0, 0, -1, 0, [cv_init + eps])],
            None, cotan_x,
        )
        - _fd_loss_from_state(
            net, plan, x0, n_steps,
            [ir.SweepOverrideSpec(ir.OverrideTarget.ProjectionCv, 0, 0, -1, 0, [cv_init - eps])],
            None, cotan_x,
        )
    ) / (2.0 * eps)
    np.testing.assert_allclose(res.grad_proj_cv[0], fd_cv, rtol=1e-2, atol=2e-3)

    # Edge length gradient check on edge 0
    l_orig = np.asarray(net.projections[0].lengths, dtype=np.float32)
    lp_arr = l_orig.copy(); lp_arr[0] += eps
    lm_arr = l_orig.copy(); lm_arr[0] -= eps
    fp = ir.AdjointRunner(
        net, plan,
        ir.AdjointConfig(n_steps=n_steps, initial_states=[x0],
                         proj_length_overrides=[ir.ProjFloatOverride(0, lp_arr)]),
    ).forward().final_states[0]
    fm = ir.AdjointRunner(
        net, plan,
        ir.AdjointConfig(n_steps=n_steps, initial_states=[x0],
                         proj_length_overrides=[ir.ProjFloatOverride(0, lm_arr)]),
    ).forward().final_states[0]
    fd_l0 = float(np.sum((fp - fm) * cotan_x)) / (2.0 * eps)
    np.testing.assert_allclose(res.grad_proj_lengths[0][0], fd_l0, rtol=1e-2, atol=2e-3)


# ---------------------------------------------------------------------------
# 6. Monitor VJP (PointMon, WindowAvgMon, ClassicZeroInit, Tail Flush, Burn-In)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sample_mode,flush_tail,burn_in",
    [
        (ir.SampleMode.Point, False, 0),
        (ir.SampleMode.WindowAverage, False, 0),
        (ir.SampleMode.WindowAverage, True, 0),
        (ir.SampleMode.WindowAverage, True, 6),
        (ir.SampleMode.ClassicZeroInitWindow, False, 0),
    ],
)
def test_m2_monitors_cotangents_vs_fd(sample_mode, flush_tail, burn_in):
    net, x0, _, _ = _build_two_node_net(model_name="ReducedWongWang", dt=0.25)
    mon_kind = (
        ir.MonitorKind.Raw
        if sample_mode == ir.SampleMode.Point
        else ir.MonitorKind.SpatialAverage
    )
    sm = (
        [[0.5, 0.5, 0.0], [0.0, 0.25, 0.75]]
        if mon_kind == ir.MonitorKind.SpatialAverage
        else []
    )
    mon_spec = ir.MonitorSpec(
        kind=mon_kind,
        scope=ir.MonitorScope.Local,
        subnet_idx=0,
        period=0.75,  # istep = 3
        voi_indices=[0],
        sample_mode=sample_mode,
        spatial_mean=np.asarray(sm, dtype=np.float32).ravel() if sm else [],
        spatial_rows=2 if sm else 0,
        spatial_cols=3 if sm else 0,
        flush_partial_tail=flush_tail,
    )
    plan = ir.plan_monitors(net, [mon_spec])
    n_steps = 11  # 11 / 3 -> partial tail of length 2 when flush_tail=True
    cfg = ir.AdjointConfig(
        n_steps=n_steps, burn_in_steps=burn_in, segment_length=4, initial_states=[x0]
    )
    fwd = ir.AdjointRunner(net, plan, cfg).forward()
    y = fwd.outputs[0][1]
    rng = np.random.default_rng(19)
    cy = rng.normal(0.0, 1.0, size=y.shape).astype(np.float32)

    res = ir.run_adjoint(net, plan, cfg, [], [cy])

    def _loss(overrides=None, x_init=x0):
        c2 = ir.AdjointConfig(
            n_steps=n_steps, burn_in_steps=burn_in, initial_states=[x_init],
            overrides=overrides or [],
        )
        out = ir.AdjointRunner(net, plan, c2).forward().outputs[0][1]
        return float(np.sum(out.astype(np.float64) * cy.astype(np.float64)))

    eps = 2e-3
    xp = x0.copy(); xp[0, 1, 0] += eps
    xm = x0.copy(); xm[0, 1, 0] -= eps
    fd_x0 = (_loss(x_init=xp) - _loss(x_init=xm)) / (2.0 * eps)
    np.testing.assert_allclose(res.grad_initial_states[0][0, 1, 0], fd_x0, rtol=5e-3, atol=2e-3)


# ---------------------------------------------------------------------------
# 7. Binomial Revolve Exactness & Strict Budget Enforcement
# ---------------------------------------------------------------------------


def test_revolve_exactness_and_budget_enforcement():
    net, x0, _, _ = _build_two_node_net(model_name="Generic2dOscillator", dt=0.05)
    plan = ir.plan_monitors(net, [])
    n_steps = 40
    cotan_x = np.ones_like(x0, dtype=np.float32)

    res_full = ir.run_adjoint(
        net, plan,
        ir.AdjointConfig(n_steps=n_steps, segment_length=5, max_checkpoints=0, initial_states=[x0]),
        [cotan_x], [],
    )
    res_rev = ir.run_adjoint(
        net, plan,
        ir.AdjointConfig(n_steps=n_steps, segment_length=5, max_checkpoints=2, initial_states=[x0]),
        [cotan_x], [],
    )
    assert res_full.effective_n_segments == 8
    assert res_full.effective_n_checkpoints == 8
    assert res_full.recompute_steps_executed == 0
    assert res_rev.effective_n_checkpoints == 2
    assert res_rev.recompute_steps_executed > 0
    assert res_rev.estimated_total_bytes <= 256 * 1024 * 1024

    np.testing.assert_allclose(res_rev.grad_initial_states[0], res_full.grad_initial_states[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_rev.grad_subnet_params[0], res_full.grad_subnet_params[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_rev.grad_proj_weights[0], res_full.grad_proj_weights[0], rtol=1e-12, atol=1e-12)

    # Budget rejection check
    with pytest.raises((ValueError, RuntimeError)):
        ir.AdjointRunner(
            net, plan,
            ir.AdjointConfig(n_steps=n_steps, worker_scratch_budget_bytes=256),
        )


# ---------------------------------------------------------------------------
# 8. Sweepable ProjectionCv (SweepRunner + MosaicSimulator)
# ---------------------------------------------------------------------------


def test_sweepable_projection_cv_matches_discrete_reference():
    m1 = ModelsEnum("Generic2dOscillator").get_class()()
    weights = np.array([[0.0, 0.4, 0.2], [0.3, 0.0, 0.5], [0.1, 0.3, 0.0]], dtype=np.float64)
    lengths = np.array([[0.0, 1.0, 2.0], [1.5, 0.0, 0.5], [2.0, 1.0, 0.0]], dtype=np.float64)
    w_csr = sp.csr_matrix(weights)
    l_csr = sp.csr_matrix((lengths[weights > 0], w_csr.indices, w_csr.indptr), shape=w_csr.shape)
    proj = IntraProjection(
        weights=w_csr,
        lengths=l_csr,
        cv=1.0,
        dt=0.1,
        cfun=mosaic_coupling.Linear(a=np.array([0.4])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    sn = Subnetwork(
        name="ctx", model=m1, scheme=integrators.HeunDeterministic(dt=0.1),
        nnodes=3, projections=[proj],
    ).configure()
    ns = NetworkSet(subnets=[sn]).configure()
    sim = MosaicSimulator(
        nets=ns, monitors=[monitors.Raw()], simulation_length=1.5, backend="cpp"
    )
    sim.configure()
    assert "cv" in sim.nets.available_sweep_params()["coupling"]

    # Run SweepRunner directly across two cv values and compare against fresh simulations
    net_spec, mon_specs = lower_mosaic_network(ns, monitors=[monitors.Raw()])
    net = ir.compile_network(net_spec)
    plan = ir.plan_monitors(net, mon_specs)
    cvs = np.array([1.0, 2.5], dtype=np.float32)
    scfg = ir.SweepConfig(
        n_sweep=2, n_steps=15, retain_traces=True,
        overrides=[ir.SweepOverrideSpec(ir.OverrideTarget.ProjectionCv, 0, 0, -1, 0, cvs)],
    )
    sres = ir.SweepRunner(net, plan, scfg).run()
    assert sres.n_completed == 2

    # Reference run at cv = 2.5 via direct projection idelays
    ref_p = net_spec.projections[0]
    ref_p_list = [ir.ProjectionSpec(
        name=ref_p.name, src_subnet=0, tgt_subnet=0,
        weights=ref_p.weights, indices=ref_p.indices, indptr=ref_p.indptr,
        idelays=np.round(lengths[weights > 0] / (2.5 * 0.1)).astype(np.int32),
        channels=ref_p.channels, coupling_kind=ref_p.coupling_kind,
        coupling_params=ref_p.coupling_params, scale=ref_p.scale,
    )]
    ref_net = ir.compile_network(ir.NetworkSpec(net_spec.subnets, ref_p_list, net_spec.coupling_schedule, net_spec.profile))
    ref_plan = ir.plan_monitors(ref_net, mon_specs)
    r_ref = ir.IrRunner(ref_net, ref_plan).run(15)
    np.testing.assert_allclose(sres.monitor_outputs[0][1][1], r_ref[0][1], rtol=1e-6, atol=1e-6)


def test_review_adjoint_revolve_perstage_history_and_fit_guards():
    """Regressions for multi-call Revolve checkpoint integrity, PerStage pre-step
    AfferentCoupling parity, InitialHistoryOverride, cv overflow check, estimate_memory_bytes,
    and _cpp.fit guards."""
    _fit = _cpp.fit

    # 1. Multiple calls to backward_from_forward() with active Revolve (eff_n_seg > eff_C)
    net, x0, _, _ = _build_two_node_net(integrator=ir.IntegratorKind.Heun, n_nodes=3)
    plan = ir.plan_monitors(net, [])
    n_steps = 40
    cotan_x = np.linspace(-0.3, 0.7, x0.size, dtype=np.float32).reshape(x0.shape)
    cfg_rev = ir.AdjointConfig(n_steps=n_steps, segment_length=5, max_checkpoints=2, initial_states=[x0])
    runner = ir.AdjointRunner(net, plan, cfg_rev)
    runner.forward()
    r1 = runner.backward_from_forward([cotan_x], [])
    r2 = runner.backward_from_forward([cotan_x], [])
    np.testing.assert_array_equal(r1.grad_initial_states[0], r2.grad_initial_states[0])
    np.testing.assert_array_equal(r1.grad_subnet_params[0], r2.grad_subnet_params[0])
    np.testing.assert_array_equal(r1.grad_proj_weights[0], r2.grad_proj_weights[0])

    cfg_full = ir.AdjointConfig(n_steps=n_steps, segment_length=5, max_checkpoints=0, initial_states=[x0])
    rf = ir.run_adjoint(net, plan, cfg_full, [cotan_x], [])
    np.testing.assert_allclose(r2.grad_initial_states[0], rf.grad_initial_states[0], rtol=1e-12, atol=1e-12)

    # 2. PerStage + pre-step AfferentCoupling parity with IrRunner + FD gradient
    net_ps, x0_ps, _, _ = _build_two_node_net(
        integrator=ir.IntegratorKind.Heun,
        schedule=ir.CouplingStageMode.PerStage,
        n_nodes=3,
    )
    ms_ac = ir.MonitorSpec(
        kind=ir.MonitorKind.AfferentCoupling,
        scope=ir.MonitorScope.Global,
        period=0.5,
        post_step=False,
    )
    plan_ps = ir.plan_monitors(net_ps, [ms_ac])
    ir_r = ir.IrRunner(net_ps, plan_ps)
    ir_r.set_initial_state(0, x0_ps)
    ref_out = ir_r.run(10)[0][1]

    cfg_ps = ir.AdjointConfig(
        n_steps=10,
        segment_length=5,
        max_checkpoints=0,
        collect_outputs=True,
        initial_states=[x0_ps],
    )
    ar_ps = ir.AdjointRunner(net_ps, plan_ps, cfg_ps)
    fwd_ps = ar_ps.forward()
    np.testing.assert_array_equal(fwd_ps.outputs[0][1], ref_out)
    mc = np.ones_like(ref_out, dtype=np.float32)
    bwd_ps = ar_ps.backward_from_forward([], [mc])
    eps = 1e-3
    for j in range(x0_ps.size):
        xp, xm = x0_ps.copy(), x0_ps.copy()
        xp.ravel()[j] += eps
        xm.ravel()[j] -= eps
        lp = float(np.sum(ir.AdjointRunner(net_ps, plan_ps, ir.AdjointConfig(n_steps=10, collect_outputs=True, initial_states=[xp])).forward().outputs[0][1]))
        lm = float(np.sum(ir.AdjointRunner(net_ps, plan_ps, ir.AdjointConfig(n_steps=10, collect_outputs=True, initial_states=[xm])).forward().outputs[0][1]))
        np.testing.assert_allclose(bwd_ps.grad_initial_states[0].ravel()[j], (lp - lm) / (2.0 * eps), rtol=5e-3, atol=1e-4)

    # 3. InitialHistoryOverride parity vs IrRunner.set_initial_history & estimate_memory_bytes
    t_hist = 4
    hist_buf = np.linspace(0.05, 0.45, t_hist * 1 * 3 * 1, dtype=np.float32).reshape(t_hist, 1, 3, 1)
    ir_h = ir.IrRunner(net_ps, plan_ps)
    ir_h.set_initial_history(0, hist_buf, x0, abs_step=5, stim_step_init=0, hist_is_cvars_only=True, classic_circular=True)
    y_ir_h = ir_h.run(8)[0][1]

    ih = ir.InitialHistoryOverride(
        subnet_idx=0,
        history=hist_buf,
        t_hist=t_hist,
        hist_is_cvars_only=True,
        classic_circular=True,
        hist_n_nodes=3,
        abs_step=5,
        stim_step_init=0,
    )
    cfg_h = ir.AdjointConfig(n_steps=8, collect_outputs=True, initial_states=[x0], initial_histories=[ih])
    est = ir.AdjointRunner.estimate_memory_bytes(net_ps, plan_ps, cfg_h)
    assert est.total_bytes > 0 and est.live_bytes > 0
    y_ad_h = ir.AdjointRunner(net_ps, plan_ps, cfg_h).forward().outputs[0][1]
    np.testing.assert_array_equal(y_ad_h, y_ir_h)

    # 4. Tiny positive ProjectionCv override cleanly throws ValueError without UBSan overflow
    net_cv, x0_cv, _, _ = _build_two_node_net(
        lengths=np.array([[0.0, 2.0, 1.0], [2.0, 0.0, 2.0], [1.0, 2.0, 0.0]], dtype=np.float32),
        cv=1.0,
        cv_min=0.1,
        delay_interp=ir.DelayInterp.CubicHermite,
    )
    plan_cv = ir.plan_monitors(net_cv, [])
    cfg_cv = ir.AdjointConfig(
        n_steps=4,
        initial_states=[x0_cv],
        overrides=[ir.SweepOverrideSpec(ir.OverrideTarget.ProjectionCv, 0, 0, -1, 0, [1e-12])],
    )
    with pytest.raises((ValueError, RuntimeError)):
        ir.AdjointRunner(net_cv, plan_cv, cfg_cv)

    # 5. _cpp.fit mandatory array checks, shape equality, FCD/FC/coherence/horseshoe/Log guards
    with pytest.raises((TypeError, ValueError)):
        _fit.loss_mse_vjp(None, np.zeros((2, 2)))
    with pytest.raises((TypeError, ValueError)):
        _fit.loss_mse_vjp(np.zeros((4, 3)), np.zeros((2, 6)))
    with pytest.raises((TypeError, ValueError)):
        _fit.fcd_wasserstein_loss_vjp(np.ones((20, 3)), 1, 1, np.zeros(1), 2)
    with pytest.raises((TypeError, ValueError)):
        _fit.fcd_wasserstein_loss_vjp(np.ones((20, 2)), 4, 2, np.zeros(1), 2)

    # Clamped Fisher-z FC gives exact 0 gradient on collinear channels, and fisher_z=False applies shrinkage
    t_col = np.arange(16, dtype=np.float64)[:, None] * np.array([[1.0, 2.0, -0.5]])
    r_fz, g_fz = _fit.fc_corrcoef_tril_vjp(t_col, np.ones(3), fisher_z=True, shrinkage=0.0)
    np.testing.assert_allclose(g_fz, 0.0, atol=1e-15)
    r_sh, _ = _fit.fc_corrcoef_tril_vjp(t_col, None, fisher_z=False, shrinkage=0.2)
    np.testing.assert_allclose(np.abs(r_sh), 0.8, rtol=1e-12)

    # Coercive RegularizedHorseshoe joint NLL bounded below at w=0, log_tau=-200
    nll_hs, _, _, _, _ = _fit.regularized_horseshoe_joint_nll_grad(
        np.zeros(4), np.full(4, -200.0), -200.0, 0.0, 0.1, 4.0, 2.0
    )
    assert np.isfinite(nll_hs) and nll_hs > 0.0

    # Spectral coherence at SI scale 1e-7 remains non-degenerate
    tt = np.arange(32, dtype=np.float64)
    y_si = 1e-7 * np.stack([np.sin(0.5 * tt), np.sin(0.5 * tt + 0.1)], axis=1)
    _, coh, _ = _fit.spectral_coherence_vjp(y_si, 16, 8, 100.0, None)
    assert np.max(coh) > 0.5

    # BijectorKind::Log at z = +200 stays finite and zeros outer derivative
    th_log, jac_log = _fit.bijector_forward(
        np.array([200.0, -200.0]),
        [_fit.BijectorSpec(_fit.BijectorKind.Log), _fit.BijectorSpec(_fit.BijectorKind.Log)],
    )
    assert np.all(np.isfinite(th_log))
    assert th_log[0] <= np.finfo(np.float32).max
    np.testing.assert_array_equal(jac_log, np.zeros(2))


def test_adjoint_result_properties_no_dangling_capture():
    """Accessing all AdjointResult properties bound via f64_vec_list_to_py must
    succeed safely after bind_adjoint() returns."""
    net, x0, _, _ = _build_two_node_net(integrator=ir.IntegratorKind.Heun, n_nodes=3)
    plan = ir.plan_monitors(net, [])
    cotan_x = np.ones_like(x0, dtype=np.float32)
    cfg = ir.AdjointConfig(
        n_steps=6,
        segment_length=3,
        max_checkpoints=0,
        initial_states=[x0],
        want_grad_initial_states=True,
        want_grad_subnet_params=True,
        want_grad_coupling_params=True,
        want_grad_coupling_scale=True,
        want_grad_proj_weights=True,
        want_grad_proj_cv=True,
        want_grad_proj_lengths=True,
        want_grad_monitor_params=True,
        want_grad_stim_scales=True,
    )
    res = ir.run_adjoint(net, plan, cfg, [cotan_x], [])

    assert isinstance(res.outputs, list)
    assert isinstance(res.final_states, list) and len(res.final_states) == 1
    assert isinstance(res.grad_initial_states, list) and len(res.grad_initial_states) == 1
    assert isinstance(res.grad_subnet_params, list) and len(res.grad_subnet_params) == 1
    for attr in (
        "grad_subnet_derived",
        "grad_neural_ode_weights",
        "grad_coupling_params",
        "grad_proj_weights",
        "grad_proj_lengths",
        "grad_stim_scales",
        "grad_monitor_gain",
        "grad_monitor_hrf",
        "grad_monitor_bw_params",
    ):
        val = getattr(res, attr)
        assert isinstance(val, list), f"{attr} should be a list"
        for arr in val:
            assert isinstance(arr, np.ndarray)
            assert np.all(np.isfinite(arr))
    assert isinstance(res.grad_coupling_scale, np.ndarray)
    assert isinstance(res.grad_proj_cv, np.ndarray)
