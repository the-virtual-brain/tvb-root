# -*- coding: utf-8 -*-
"""Milestone M3 verification: Exact reverse-mode VJPs for all 5 MonitorEngines
(Bold, BoldRegionROI, BalloonWindkessel w/ all 10 parameters, Projection/EEG/MEG/iEEG
w/ reference subtraction + gain + obsnoise), AfferentCoupling (pre & post step),
and Mosaic M3 polish (dtype on zero_states/zero_cvars, backend='auto', UnifiedV2
region_mapping pooling + local/global EEG lowering).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import equations, projections, region_mapping, sensors
from tvb.simulator import coupling as sim_coupling
from tvb.simulator import integrators, monitors
from tvb.simulator.backend.cpp.ir_adapters import _pack_model_params, lower_mosaic_network
from tvb.simulator.models import ModelsEnum
from tvb.simulator.mosaic import (
    InterProjection,
    IntraProjection,
    MosaicSimulator,
    NetworkSet,
    Recorder,
    Subnetwork,
    coupling as mosaic_coupling,
)

from .test_cpp_adjoint_core import _build_two_node_net

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")
if not hasattr(_cpp, "ir") or not hasattr(_cpp.ir, "run_adjoint"):
    pytest.skip("_cpp.ir.run_adjoint not available", allow_module_level=True)

ir = _cpp.ir


def _loss_from_monitor_output(
    net,
    plan,
    x0_list,
    n_steps: int,
    cotan_y: np.ndarray,
    *,
    overrides=None,
    proj_weight_overrides=None,
    monitor_gain_overrides=None,
    monitor_hrf_overrides=None,
    monitor_bw_overrides=None,
) -> float:
    cfg = ir.AdjointConfig(
        n_steps=n_steps,
        collect_outputs=True,
        collect_final_states=False,
        initial_states=[np.ascontiguousarray(x, dtype=np.float32) for x in x0_list],
        overrides=overrides or [],
        proj_weight_overrides=proj_weight_overrides or [],
        monitor_gain_overrides=monitor_gain_overrides or [],
        monitor_hrf_overrides=monitor_hrf_overrides or [],
        monitor_bw_overrides=monitor_bw_overrides or [],
        want_grad_initial_states=False,
        want_grad_subnet_params=False,
        want_grad_coupling_params=False,
        want_grad_coupling_scale=False,
        want_grad_proj_weights=False,
        want_grad_proj_cv=False,
        want_grad_proj_lengths=False,
        want_grad_monitor_params=False,
    )
    out = ir.AdjointRunner(net, plan, cfg).forward().outputs[0][1]
    return float(np.sum(out.astype(np.float64) * cotan_y.astype(np.float64)))


# ---------------------------------------------------------------------------
# 1. HrfBoldMon: Bold, BoldRegionROI, FirstOrderVolterra & grad_monitor_hrf
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind_tag", ["bold", "bold_fo", "bold_roi"])
def test_bold_and_hrf_kernel_vjps_match_fd(kind_tag):
    n_nodes = 3
    net, x0, mod, info = _build_two_node_net(
        model_name="ReducedWongWang",
        n_nodes=n_nodes,
        integrator=ir.IntegratorKind.Heun,
        dt=0.5,
    )
    hrf = np.array([0.45, 0.30, 0.15, 0.10], dtype=np.float64)
    is_roi = kind_tag == "bold_roi"
    ms = ir.MonitorSpec(
        kind=ir.MonitorKind.BoldRegionROI if is_roi else ir.MonitorKind.Bold,
        scope=ir.MonitorScope.Global,
        period=2.0,
        interim_istep=2,
        hrf_kernel=hrf,
        hrf_first_order=(kind_tag == "bold_fo"),
        hrf_k1_v0=1.7,
        roi_mapping=[0, 0, 1] if is_roi else [],
        n_rois=2 if is_roi else 0,
    )
    plan = ir.plan_monitors(net, [ms])
    n_steps = 16
    cfg = ir.AdjointConfig(
        n_steps=n_steps,
        segment_length=4,
        max_checkpoints=2,
        initial_states=[x0],
        want_grad_monitor_params=True,
    )
    y = ir.AdjointRunner(net, plan, cfg).forward().outputs[0][1]
    rng = np.random.default_rng(101)
    cy = rng.normal(0.0, 1.0, size=y.shape).astype(np.float32)

    res = ir.run_adjoint(net, plan, cfg, [], [cy])
    assert res.recompute_steps_executed > 0

    eps = 2e-4
    # grad_initial_states[0]
    for node in range(n_nodes):
        xp = x0.copy()
        xm = x0.copy()
        xp[0, node, 0] += eps
        xm[0, node, 0] -= eps
        fd = (
            _loss_from_monitor_output(net, plan, [xp], n_steps, cy)
            - _loss_from_monitor_output(net, plan, [xm], n_steps, cy)
        ) / (2.0 * eps)
        np.testing.assert_allclose(
            res.grad_initial_states[0][0, node, 0], fd, rtol=5e-3, atol=2e-3
        )

    # grad_subnet_params[0] (I_o = idx 7)
    pidx = list(info.parm_names).index("I_o")
    p0 = float(np.asarray(mod.I_o).flat[0])
    fd_p = (
        _loss_from_monitor_output(
            net,
            plan,
            [x0],
            n_steps,
            cy,
            overrides=[
                ir.SweepOverrideSpec(
                    ir.OverrideTarget.SubnetParam, 0, pidx, -1, 0, [p0 + eps]
                )
            ],
        )
        - _loss_from_monitor_output(
            net,
            plan,
            [x0],
            n_steps,
            cy,
            overrides=[
                ir.SweepOverrideSpec(
                    ir.OverrideTarget.SubnetParam, 0, pidx, -1, 0, [p0 - eps]
                )
            ],
        )
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        np.sum(res.grad_subnet_params[0][:, pidx]), fd_p, rtol=5e-3, atol=2e-3
    )

    # grad_monitor_hrf[0]
    for k in range(hrf.size):
        hp = hrf.copy()
        hm = hrf.copy()
        hp[k] += eps
        hm[k] -= eps
        fd_h = (
            _loss_from_monitor_output(
                net,
                plan,
                [x0],
                n_steps,
                cy,
                monitor_hrf_overrides=[ir.MonitorHrfOverride(0, hp)],
            )
            - _loss_from_monitor_output(
                net,
                plan,
                [x0],
                n_steps,
                cy,
                monitor_hrf_overrides=[ir.MonitorHrfOverride(0, hm)],
            )
        ) / (2.0 * eps)
        np.testing.assert_allclose(res.grad_monitor_hrf[0][k], fd_h, rtol=2e-3, atol=2e-4)


# ---------------------------------------------------------------------------
# 2. BwMon: BalloonWindkessel (Global, Local Multirate & All 10 Parameters)
# ---------------------------------------------------------------------------


def test_balloon_windkessel_all_10_params_and_multirate_vjps_match_fd():
    bw_p = np.array(
        [0.65, 0.41, 0.98, 0.32, 0.34, 1.0, 40.3, 14.3, 0.04, 0.02],
        dtype=np.float64,
    )
    net, x0, mod, info = _build_two_node_net(
        model_name="ReducedWongWang",
        n_nodes=2,
        integrator=ir.IntegratorKind.Heun,
        dt=1.0,
    )
    ms = ir.MonitorSpec(
        kind=ir.MonitorKind.BalloonWindkessel,
        scope=ir.MonitorScope.Global,
        period=20.0,
        bw_params=bw_p,
        bw_drive_baseline=0.0,
        bw_drive_scale=0.5,
    )
    plan = ir.plan_monitors(net, [ms])
    n_steps = 60  # 3 full 20 ms emissions
    cfg = ir.AdjointConfig(
        n_steps=n_steps,
        segment_length=12,
        max_checkpoints=3,
        initial_states=[x0],
        want_grad_monitor_params=True,
    )
    y = ir.AdjointRunner(net, plan, cfg).forward().outputs[0][1]
    assert y.shape[0] == 3
    rng = np.random.default_rng(202)
    cy = rng.normal(0.0, 1.0, size=y.shape).astype(np.float32)

    res = ir.run_adjoint(net, plan, cfg, [], [cy])
    assert res.recompute_steps_executed > 0

    eps = 5e-4
    for node in range(2):
        xp = x0.copy()
        xm = x0.copy()
        xp[0, node, 0] += eps
        xm[0, node, 0] -= eps
        fd = (
            _loss_from_monitor_output(net, plan, [xp], n_steps, cy)
            - _loss_from_monitor_output(net, plan, [xm], n_steps, cy)
        ) / (2.0 * eps)
        np.testing.assert_allclose(
            res.grad_initial_states[0][0, node, 0], fd, rtol=5e-3, atol=1e-4
        )

    pidx = list(info.parm_names).index("I_o")
    p0 = float(np.asarray(mod.I_o).flat[0])
    fd_io = (
        _loss_from_monitor_output(
            net,
            plan,
            [x0],
            n_steps,
            cy,
            overrides=[
                ir.SweepOverrideSpec(
                    ir.OverrideTarget.SubnetParam, 0, pidx, -1, 0, [p0 + eps]
                )
            ],
        )
        - _loss_from_monitor_output(
            net,
            plan,
            [x0],
            n_steps,
            cy,
            overrides=[
                ir.SweepOverrideSpec(
                    ir.OverrideTarget.SubnetParam, 0, pidx, -1, 0, [p0 - eps]
                )
            ],
        )
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        np.sum(res.grad_subnet_params[0][:, pidx]), fd_io, rtol=5e-3, atol=1e-4
    )

    # All 10 Balloon-Windkessel hemodynamic parameters
    for k in range(10):
        eps_k = max(1e-5, 1e-4 * abs(float(bw_p[k])))
        pp = bw_p.copy()
        pm = bw_p.copy()
        pp[k] += eps_k
        pm[k] -= eps_k
        fd_k = (
            _loss_from_monitor_output(
                net,
                plan,
                [x0],
                n_steps,
                cy,
                monitor_bw_overrides=[ir.MonitorBwOverride(0, pp)],
            )
            - _loss_from_monitor_output(
                net,
                plan,
                [x0],
                n_steps,
                cy,
                monitor_bw_overrides=[ir.MonitorBwOverride(0, pm)],
            )
        ) / (2.0 * eps_k)
        np.testing.assert_allclose(
            res.grad_monitor_bw_params[0][k], fd_k, rtol=2e-3, atol=1e-5
        )


def test_balloon_windkessel_multirate_local_recorder_vjp():
    rww = ModelsEnum("ReducedWongWang").get_class()()
    rww.configure()
    fast = Subnetwork(
        name="fast",
        model=rww,
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
        node_indices=np.array([0, 1]),
    ).configure()
    slow = Subnetwork(
        name="slow",
        model=rww,
        scheme=integrators.HeunDeterministic(dt=1.0),
        nnodes=2,
        node_indices=np.array([2, 3]),
    ).configure()
    fast.add_monitor(
        monitors.BalloonWindkessel(period=20.0, drive_baseline=0.0, drive_scale=0.5)
    )
    proj = InterProjection(
        source=slow,
        target=fast,
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
        weights=sp.csr_matrix([[0.3, 0.1], [0.2, 0.4]]),
        lengths=sp.csr_matrix([[0.5, 0.5], [0.5, 0.5]]),
        cv=1.0,
        dt=1.0,
        cfun=mosaic_coupling.Linear(a=np.array([0.3])),
    )
    nets = NetworkSet(subnets=[fast, slow], projections=[proj]).configure()
    net_spec, mon_specs = lower_mosaic_network(
        nets,
        monitors=[],
        subnet_monitors={"fast": [fast.monitors[0].monitor]},
        profile=ir.ScientificProfile.UnifiedV2,
    )
    net = ir.compile_network(net_spec)
    plan = ir.plan_monitors(net, mon_specs)
    x0_f = np.array([[[0.2], [0.3]]], dtype=np.float32)
    x0_s = np.array([[[0.15], [0.25]]], dtype=np.float32)
    n_steps = 40  # 40 * 0.5 ms = 20 ms -> 1 emission
    cfg = ir.AdjointConfig(
        n_steps=n_steps,
        segment_length=8,
        max_checkpoints=3,
        initial_states=[x0_f, x0_s],
        want_grad_monitor_params=True,
    )
    y = ir.AdjointRunner(net, plan, cfg).forward().outputs[0][1]
    cy = np.array([[[[1.5], [-0.8]]]], dtype=np.float32)
    res = ir.run_adjoint(net, plan, cfg, [], [cy])

    eps = 5e-4
    xp = x0_s.copy()
    xm = x0_s.copy()
    xp[0, 1, 0] += eps
    xm[0, 1, 0] -= eps
    fd = (
        _loss_from_monitor_output(net, plan, [x0_f, xp], n_steps, cy)
        - _loss_from_monitor_output(net, plan, [x0_f, xm], n_steps, cy)
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        res.grad_initial_states[1][0, 1, 0], fd, rtol=5e-3, atol=1e-4
    )


# ---------------------------------------------------------------------------
# 3. ProjectionMon: Projection, EEG (refs + usable), MEG, iEEG & obsnoise
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind,ref_vec,usable",
    [
        (ir.MonitorKind.Projection, [], []),
        (ir.MonitorKind.EEG, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], [1, 1, 1]),
        (ir.MonitorKind.EEG, [1.0, 0.0, 0.0], [1, 0, 1]),
        (ir.MonitorKind.MEG, [], []),
        (ir.MonitorKind.iEEG, [], []),
    ],
)
def test_projection_eeg_meg_ieeg_and_gain_vjps_match_fd(kind, ref_vec, usable):
    net, x0, _, _ = _build_two_node_net(
        model_name="ReducedWongWang",
        n_nodes=3,
        integrator=ir.IntegratorKind.Heun,
        dt=0.5,
    )
    gain = np.array(
        [[0.7, -0.2, 0.4], [0.1, 0.8, -0.3], [-0.2, 0.5, 0.9]], dtype=np.float32
    )
    ms = ir.MonitorSpec(
        kind=kind,
        scope=ir.MonitorScope.Global,
        period=1.5,
        n_sensors=3,
        gain=gain.ravel(),
        ref_vec=ref_vec,
        usable_sensors=usable,
        sample_mode=ir.SampleMode.WindowAverage,
    )
    plan = ir.plan_monitors(net, [ms])
    n_steps = 12
    cfg = ir.AdjointConfig(
        n_steps=n_steps,
        segment_length=4,
        max_checkpoints=2,
        initial_states=[x0],
        want_grad_monitor_params=True,
    )
    y = ir.AdjointRunner(net, plan, cfg).forward().outputs[0][1]
    rng = np.random.default_rng(303)
    cy = rng.normal(0.0, 1.0, size=y.shape).astype(np.float32)

    res = ir.run_adjoint(net, plan, cfg, [], [cy])
    assert res.grad_monitor_gain[0].shape == (3, 3)

    eps = 2e-3
    xp = x0.copy()
    xm = x0.copy()
    xp[0, 1, 0] += eps
    xm[0, 1, 0] -= eps
    fd_x = (
        _loss_from_monitor_output(net, plan, [xp], n_steps, cy)
        - _loss_from_monitor_output(net, plan, [xm], n_steps, cy)
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        res.grad_initial_states[0][0, 1, 0], fd_x, rtol=5e-3, atol=2e-3
    )

    # Check gradient w.r.t. every gain entry (including masked reference rows)
    base_gain = gain.copy()
    if usable:
        for r in range(3):
            if usable[r] == 0:
                base_gain[r, :] = 0.0
    for r in range(3):
        for c in range(3):
            gp = base_gain.copy()
            gm = base_gain.copy()
            gp[r, c] += eps
            gm[r, c] -= eps
            fd_g = (
                _loss_from_monitor_output(
                    net,
                    plan,
                    [x0],
                    n_steps,
                    cy,
                    monitor_gain_overrides=[ir.MonitorGainOverride(0, gp.ravel())],
                )
                - _loss_from_monitor_output(
                    net,
                    plan,
                    [x0],
                    n_steps,
                    cy,
                    monitor_gain_overrides=[ir.MonitorGainOverride(0, gm.ravel())],
                )
            ) / (2.0 * eps)
            np.testing.assert_allclose(
                res.grad_monitor_gain[0][r, c], fd_g, rtol=5e-3, atol=2e-3
            )


@pytest.mark.parametrize(
    "noise_kind", [ir.NoiseKind.Additive, ir.NoiseKind.Multiplicative]
)
def test_eeg_obsnoise_additive_and_multiplicative_vjps_match_fd(noise_kind):
    net, x0, _, _ = _build_two_node_net(
        model_name="ReducedWongWang",
        n_nodes=2,
        integrator=ir.IntegratorKind.Heun,
        dt=0.5,
    )
    gain = np.array([[0.9, -0.4], [0.3, 0.8]], dtype=np.float32)
    obs = ir.NoiseSpec(
        kind=noise_kind,
        rng_kind=ir.RngKind.Philox4x32,
        seed=91,
        ntau=1.5,
        nsig=[0.04],
        mul_equation=ir.EquationSpec(
            kind=ir.EquationKind.Linear, params=[1.4, 0.25]
        ),
    )
    ms = ir.MonitorSpec(
        kind=ir.MonitorKind.EEG,
        scope=ir.MonitorScope.Global,
        period=1.5,
        n_sensors=2,
        gain=gain.ravel(),
        ref_vec=[0.5, 0.5],
        obsnoise=obs,
    )
    plan = ir.plan_monitors(net, [ms])
    n_steps = 9
    cfg = ir.AdjointConfig(
        n_steps=n_steps,
        segment_length=3,
        max_checkpoints=2,
        initial_states=[x0],
        want_grad_monitor_params=True,
    )
    y = ir.AdjointRunner(net, plan, cfg).forward().outputs[0][1]
    cy = np.array(
        np.arange(1, y.size + 1, dtype=np.float32).reshape(y.shape) * 0.3
    )
    res = ir.run_adjoint(net, plan, cfg, [], [cy])

    eps = 2e-3
    xp = x0.copy()
    xm = x0.copy()
    xp[0, 0, 0] += eps
    xm[0, 0, 0] -= eps
    fd_x = (
        _loss_from_monitor_output(net, plan, [xp], n_steps, cy)
        - _loss_from_monitor_output(net, plan, [xm], n_steps, cy)
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        res.grad_initial_states[0][0, 0, 0], fd_x, rtol=5e-3, atol=2e-3
    )

    gp = gain.copy()
    gm = gain.copy()
    gp[0, 1] += eps
    gm[0, 1] -= eps
    fd_g = (
        _loss_from_monitor_output(
            net,
            plan,
            [x0],
            n_steps,
            cy,
            monitor_gain_overrides=[ir.MonitorGainOverride(0, gp.ravel())],
        )
        - _loss_from_monitor_output(
            net,
            plan,
            [x0],
            n_steps,
            cy,
            monitor_gain_overrides=[ir.MonitorGainOverride(0, gm.ravel())],
        )
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        res.grad_monitor_gain[0][0, 1], fd_g, rtol=5e-3, atol=2e-3
    )


# ---------------------------------------------------------------------------
# 4. AfferentCoupling & AfferentCouplingTemporalAverage (pre & post step)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind,post_step",
    [
        (ir.MonitorKind.AfferentCoupling, False),
        (ir.MonitorKind.AfferentCoupling, True),
        (ir.MonitorKind.AfferentCouplingTemporalAverage, False),
        (ir.MonitorKind.AfferentCouplingTemporalAverage, True),
    ],
)
def test_afferent_coupling_pre_and_post_step_vjps_match_fd(kind, post_step):
    lengths = np.array([[0.0, 2.0, 3.0], [1.5, 0.0, 2.5], [2.2, 1.0, 0.0]], dtype=np.float32)
    net, x0, _, _ = _build_two_node_net(
        model_name="ReducedWongWang",
        n_nodes=3,
        lengths=lengths,
        cv=1.5,
        cv_min=0.5,
        delay_interp=ir.DelayInterp.CubicHermite,
        dt=0.5,
    )
    ms = ir.MonitorSpec(
        kind=kind,
        scope=ir.MonitorScope.Local,
        subnet_idx=0,
        period=0.5 if kind == ir.MonitorKind.AfferentCoupling else 1.5,
        post_step=post_step,
        sample_mode=(
            ir.SampleMode.Point
            if kind == ir.MonitorKind.AfferentCoupling
            else ir.SampleMode.WindowAverage
        ),
        mode_reduction=ir.ModeReduction.Preserve,
    )
    plan = ir.plan_monitors(net, [ms])
    n_steps = 12
    cfg = ir.AdjointConfig(
        n_steps=n_steps, segment_length=4, max_checkpoints=2, initial_states=[x0]
    )
    y = ir.AdjointRunner(net, plan, cfg).forward().outputs[0][1]
    rng = np.random.default_rng(404)
    cy = rng.normal(0.0, 1.0, size=y.shape).astype(np.float32)
    res = ir.run_adjoint(net, plan, cfg, [], [cy])

    eps = 2e-3
    xp = x0.copy()
    xm = x0.copy()
    xp[0, 1, 0] += eps
    xm[0, 1, 0] -= eps
    fd_x = (
        _loss_from_monitor_output(net, plan, [xp], n_steps, cy)
        - _loss_from_monitor_output(net, plan, [xm], n_steps, cy)
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        res.grad_initial_states[0][0, 1, 0], fd_x, rtol=5e-3, atol=2e-3
    )

    cv0 = float(net.projections[0].cv)
    fd_cv = (
        _loss_from_monitor_output(
            net,
            plan,
            [x0],
            n_steps,
            cy,
            overrides=[
                ir.SweepOverrideSpec(
                    ir.OverrideTarget.ProjectionCv, 0, 0, -1, 0, [cv0 + eps]
                )
            ],
        )
        - _loss_from_monitor_output(
            net,
            plan,
            [x0],
            n_steps,
            cy,
            overrides=[
                ir.SweepOverrideSpec(
                    ir.OverrideTarget.ProjectionCv, 0, 0, -1, 0, [cv0 - eps]
                )
            ],
        )
    ) / (2.0 * eps)
    np.testing.assert_allclose(res.grad_proj_cv[0], fd_cv, rtol=1e-2, atol=2e-3)


# ---------------------------------------------------------------------------
# 5. Mosaic M3 Polish: dtypes, backend="auto", UnifiedV2 EEG local & global
# ---------------------------------------------------------------------------


def test_mosaic_m3_polish_dtypes_auto_backend_and_unifiedv2_eeg():
    m = ModelsEnum("ReducedWongWang").get_class()()
    m.configure()
    ctx = Subnetwork(
        name="ctx",
        model=m,
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
        node_indices=np.array([0, 1]),
    ).configure()
    sub = Subnetwork(
        name="sub",
        model=m,
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=1,
        node_indices=np.array([2]),
    ).configure()

    # zero_states / zero_cvars optional dtype
    assert ctx.zero_states().dtype == np.float64
    assert ctx.zero_states(dtype=np.float32).dtype == np.float32
    assert ctx.zero_cvars().dtype == np.float64
    assert ctx.zero_cvars(dtype=np.float32).dtype == np.float32

    sens = sensors.SensorsEEG(
        labels=np.array(["s0", "s1"]),
        locations=np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
    )
    # 2 sensors x 4 cortical vertices mapped via region_mapping -> 2 cortical ROIs
    vert_gain = np.array(
        [[0.5, 0.4, -0.2, 0.1], [0.1, -0.3, 0.7, 0.6]], dtype=np.float32
    )
    rmap = region_mapping.RegionMapping(
        array_data=np.array([0, 0, 1, 1], dtype=np.int32)
    )
    eeg = monitors.EEG(
        period=1.0,
        sensors=sens,
        reference="average",
        projection=projections.ProjectionSurfaceEEG(projection_data=vert_gain),
        region_mapping=rmap,
        obsnoise=None,
    )
    eeg._gain = vert_gain.copy()

    proj = InterProjection(
        source=ctx,
        target=sub,
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
        weights=sp.csr_matrix(np.array([[0.4, 0.2]], dtype=np.float64)),
        lengths=sp.csr_matrix(np.array([[1.0, 1.5]], dtype=np.float64)),
        cv=1.0,
        dt=0.5,
        cfun=mosaic_coupling.Linear(a=np.array([0.3])),
    )
    nets = NetworkSet(subnets=[ctx, sub], projections=[proj]).configure()

    # backend="auto" resolves to "cpp" for standard global monitors
    sim_auto = MosaicSimulator(
        nets=nets,
        monitors=[monitors.TemporalAverage(period=1.0)],
        simulation_length=4.0,
        backend="auto",
    )
    assert sim_auto.backend == "cpp"
    sim_auto.configure()
    assert len(sim_auto.run(random_state=1)[0][0]) == 4

    # UnifiedV2 global pooling + subcortical zero-padding
    net_spec_g, mon_specs_g = lower_mosaic_network(
        nets,
        monitors=[eeg],
        profile=ir.ScientificProfile.UnifiedV2,
    )
    gain_g = np.asarray(mon_specs_g[0].gain, dtype=np.float32).reshape(2, 3)
    expected_roi_gain = np.array([[0.9, -0.1], [-0.2, 1.3]], dtype=np.float32)
    np.testing.assert_allclose(gain_g[:, :2], expected_roi_gain, atol=1e-6)
    np.testing.assert_allclose(gain_g[:, 2], 0.0, atol=1e-6)

    # UnifiedV2 local EEG slicing + adjoint FD verification
    net_spec_l, mon_specs_l = lower_mosaic_network(
        nets,
        monitors=[],
        subnet_monitors={"ctx": [eeg]},
        profile=ir.ScientificProfile.UnifiedV2,
    )
    gain_l = np.asarray(mon_specs_l[0].gain, dtype=np.float32).reshape(2, 2)
    np.testing.assert_allclose(gain_l, expected_roi_gain, atol=1e-6)

    net_l = ir.compile_network(net_spec_l)
    plan_l = ir.plan_monitors(net_l, mon_specs_l)
    x0_list = [ctx.zero_states(dtype=np.float32) + 0.25, sub.zero_states(dtype=np.float32) + 0.2]
    n_steps = 8
    cfg = ir.AdjointConfig(
        n_steps=n_steps,
        segment_length=4,
        max_checkpoints=2,
        initial_states=x0_list,
        want_grad_monitor_params=True,
    )
    y = ir.AdjointRunner(net_l, plan_l, cfg).forward().outputs[0][1]
    cy = np.ones_like(y, dtype=np.float32)
    res = ir.run_adjoint(net_l, plan_l, cfg, [], [cy])
    eps = 2e-3
    gp = gain_l.copy()
    gm = gain_l.copy()
    gp[0, 1] += eps
    gm[0, 1] -= eps
    fd_g = (
        _loss_from_monitor_output(
            net_l,
            plan_l,
            x0_list,
            n_steps,
            cy,
            monitor_gain_overrides=[ir.MonitorGainOverride(0, gp.ravel())],
        )
        - _loss_from_monitor_output(
            net_l,
            plan_l,
            x0_list,
            n_steps,
            cy,
            monitor_gain_overrides=[ir.MonitorGainOverride(0, gm.ravel())],
        )
    ) / (2.0 * eps)
    np.testing.assert_allclose(res.grad_monitor_gain[0][0, 1], fd_g, rtol=5e-3, atol=2e-3)

    # Local Recorder(EEG): explicit backend="cpp" rejects (MosaicLegacy parity),
    # while backend="auto" falls back cleanly to "python".
    ctx_rec = Subnetwork(
        name="ctx_rec", model=m, scheme=integrators.HeunDeterministic(dt=0.5), nnodes=2
    ).configure()
    eeg_local = monitors.EEG(
        period=1.0,
        sensors=sens,
        reference="average",
        projection=projections.ProjectionSurfaceEEG(projection_data=expected_roi_gain.copy()),
        obsnoise=None,
    )
    eeg_local._gain = expected_roi_gain.copy()
    ctx_rec.add_monitor(eeg_local)
    assert isinstance(ctx_rec.monitors[0], Recorder)
    assert isinstance(ctx_rec.monitors[0].monitor.voi, np.ndarray)
    nets_rec = NetworkSet(subnets=[ctx_rec]).configure()
    with pytest.raises(NotImplementedError, match="cannot be local"):
        MosaicSimulator(nets=nets_rec, simulation_length=2.0, backend="cpp")
    sim_rec_auto = MosaicSimulator(nets=nets_rec, simulation_length=2.0, backend="auto")
    assert sim_rec_auto.backend == "python"


def test_monitor_gain_override_usable_sensors_and_domain_guards():
    """MonitorGainOverride masks usable_sensors==0 rows identically to IrRunner and
    rejects non-finite gain/HRF or invalid BW parameters/monitor kinds."""
    net, x0, _, _ = _build_two_node_net(n_nodes=2)
    raw_gain = np.array([[1.0, -0.5], [99.0, -55.0], [-0.4, 0.8]], dtype=np.float32)
    ms = ir.MonitorSpec(
        kind=ir.MonitorKind.EEG,
        scope=ir.MonitorScope.Global,
        period=1.0,
        n_sensors=3,
        gain=raw_gain.ravel(),
        usable_sensors=[1, 0, 1],
    )
    plan = ir.plan_monitors(net, [ms])
    ir_r = ir.IrRunner(net, plan)
    ir_r.set_initial_state(0, x0)
    ref = ir_r.run(4)[0][1]
    assert np.all(ref[:, 0, 1, 0] == 0.0)

    ov_g = np.array([[1.2, -0.3], [77.0, 88.0], [-0.2, 0.9]], dtype=np.float32)
    cfg = ir.AdjointConfig(
        n_steps=4,
        collect_outputs=True,
        initial_states=[x0],
        monitor_gain_overrides=[ir.MonitorGainOverride(0, ov_g.ravel())],
        want_grad_monitor_params=True,
    )
    runner = ir.AdjointRunner(net, plan, cfg)
    fwd = runner.forward()
    out = fwd.outputs[0][1]
    assert np.all(np.isfinite(out))
    np.testing.assert_array_equal(out[:, 0, 1, 0], 0.0)
    bwd = runner.backward_from_forward([], [np.ones_like(out, dtype=np.float32)])
    np.testing.assert_array_equal(bwd.grad_monitor_gain[0][1, :], 0.0)

    # Non-finite gain rejected cleanly
    bad_gain = raw_gain.copy()
    bad_gain[0, 0] = np.nan
    with pytest.raises((ValueError, RuntimeError)):
        ir.AdjointRunner(
            net,
            plan,
            ir.AdjointConfig(
                n_steps=2,
                initial_states=[x0],
                monitor_gain_overrides=[ir.MonitorGainOverride(0, bad_gain.ravel())],
            ),
        )
    # Wrong monitor kind for BW override rejected cleanly
    with pytest.raises((ValueError, RuntimeError)):
        ir.AdjointRunner(
            net,
            plan,
            ir.AdjointConfig(
                n_steps=2,
                initial_states=[x0],
                monitor_bw_overrides=[ir.MonitorBwOverride(0, np.ones(10))],
            ),
        )
