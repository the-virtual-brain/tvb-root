# -*- coding: utf-8 -*-
"""Typed IR, IrRunner, NetworkSet parity, coupling schedule, and checkpoint tests.

Covers low-level C++ IR compilation and execution, NetworkSet parity against
pure-Python step loops, classic and mosaic vertical slices, PerStage vs
OncePerStep coupling convergence, streaming/progress cancellation, canonical
IrCheckpoint/SweepCheckpoint persistence, and HDF5 continuation round-trips.
"""

from __future__ import annotations

import contextlib
import json
import sys
import threading

import numpy as np
import pytest
import scipy.linalg
import scipy.sparse as sp

from tvb.datatypes import equations, patterns, sensors
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, models, monitors, noise
from tvb.simulator.mosaic import NetworkSet, Subnetwork
from tvb.simulator.mosaic import coupling as mosaic_coupling
from tvb.simulator.mosaic.inter_projection import InterProjection
from tvb.simulator.mosaic.intra_projection import IntraProjection
from tvb.simulator.mosaic.projection_utils import create_intra_projection
from tvb.simulator.simulator import Simulator as ClassicSimulator

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")
if not hasattr(_cpp, "ir"):
    pytest.skip(
        "_cpp.ir submodule not available in this build",
        allow_module_level=True,
    )

ir = _cpp.ir

if not hasattr(ir, "IR_VERSION") or not hasattr(ir, "SpaceKind"):
    pytest.skip(
        "_cpp.ir space/version extensions not available in this build",
        allow_module_level=True,
    )
if not hasattr(ir, "NoiseSpec") or not hasattr(ir, "EquationSpec"):
    pytest.skip(
        "_cpp.ir noise/equation extensions not available in this build",
        allow_module_level=True,
    )

from tvb.simulator.backend import mosaic_common
from tvb.simulator.backend.cpp import dfungen, features as cpp_features
from tvb.simulator.backend.cpp import ir_adapters
from tvb.simulator.backend.cpp.backend import (
    CppBackend,
    _projection_companion_identity,
)
from tvb.simulator.backend.cpp.ir_adapters import (
    lower_classic_simulator,
    lower_mosaic_network,
    run_classic_slice,
    run_mosaic_slice,
    stream_classic_slice,
)
from ._cpp_helpers import (
    ASYM_WEIGHTS_3,
    ASYM_WEIGHTS_3_DIAG,
    DELAY_STEPS_3,
    DELAY_STEPS_3_HORIZON6,
    DT_DEFAULT,
    SURF_LOCAL_DENSE_6,
    SURF_VERTEX_RM_3,
    assert_mt_state_equal,
    make_connectivity,
    make_parity_projection,
    mpr_subnetwork,
    run_python_network,
)


# ---------------------------------------------------------------------------
# Shared fixtures & reference helpers
# ---------------------------------------------------------------------------


DT = DT_DEFAULT

PI = np.float32(np.pi)

MPR_PARM_ORDER = ("tau", "I", "Delta", "J", "eta", "cr")

def _pack_mpr_params(params):
    """Pack [tau, I, Delta, J, eta, cr] into the IR model registry's parameter order."""
    vals = dict(zip(MPR_PARM_ORDER, [float(v) for v in params]))
    vals.setdefault("cv", 0.0)
    vals.setdefault("Gamma", 0.0)
    mi = ir.find_model_by_name("MontbrioPazoRoxin")
    assert mi is not None, "MontbrioPazoRoxin must be registered in IR ModelRegistry"
    return np.array([vals[name] for name in mi.parm_names], dtype=np.float32)

def _mpr_subnet_spec(name, n_node, horizon, params, dt=DT, integ="heun", voi=(0,)):
    return ir.SubnetSpec(
        name=name,
        model_name="MontbrioPazoRoxin",
        n_nodes=n_node,
        n_modes=1,
        dt=dt,
        integrator=(
            ir.IntegratorKind.Heun if integ == "heun" else ir.IntegratorKind.Euler
        ),
        params=_pack_mpr_params(params),
        sv_lo=[0.0, -np.inf],
        sv_hi=[np.inf, np.inf],
        voi_specs=[ir.VoiTerm(ir.VoiOp.Select, int(v), 0) for v in voi],
        min_horizon=int(horizon),
    )

def _linear_proj_spec(name, src_sn, tgt_sn, w, idx, ptr, del_, cfun_a):
    return ir.ProjectionSpec(
        name=name,
        src_subnet=src_sn,
        tgt_subnet=tgt_sn,
        weights=np.asarray(w, dtype=np.float32),
        indices=np.asarray(idx, dtype=np.int32),
        indptr=np.asarray(ptr, dtype=np.int32),
        idelays=np.asarray(del_, dtype=np.int32),
        channels=[
            ir.ChannelSpec(
                src_cvars=[0], tgt_cvar=0, target_scale=1.0, tgt_state_cvar=0
            )
        ],
        coupling_kind=ir.CouplingKind.Linear,
        coupling_params=np.array([float(cfun_a), 0.0], dtype=np.float32),
        scale=1.0,
    )

def _make_csr(n_node, density=0.5, delay_max=5, seed=42):
    rng = np.random.RandomState(seed)
    W = np.zeros((n_node, n_node), np.float32)
    for i in range(n_node):
        for j in range(n_node):
            if i != j and rng.rand() < density:
                W[i, j] = rng.rand()
    idx, w_, del_ = [], [], []
    ptr = [0]
    for j in range(n_node):
        for i in range(n_node):  # source i -> target j
            if W[i, j] > 0:
                idx.append(i)
                w_.append(W[i, j])
                del_.append(1 + rng.randint(delay_max))
        ptr.append(len(idx))
    horizon = max(del_) + 2
    return (
        np.array(w_, np.float32),
        np.array(idx, np.uint32),
        np.array(ptr, np.uint32),
        np.array(del_, np.uint32),
        horizon,
    )

def _numpy_ref_mpr(w, idx, ptr, del_, horizon, n_node, nstep, tavg_period, dt,
                   params, cfun_a, integ="heun"):
    """MPR + Linear coupling; params: (6,) tau I Delta J eta cr"""
    tau, I, Delta, J, eta, cr = [np.float32(v) for v in params]
    x = np.zeros((2, n_node), np.float32)
    x[0] = 0.1
    buf = np.zeros((n_node, horizon), np.float32)
    buf[:] = x[0][:, None]
    tavg = []
    for t in range(nstep):
        c = np.zeros(n_node, np.float32)
        for j in range(n_node):
            s = np.float32(0.0)
            for k in range(ptr[j], ptr[j + 1]):
                slot = (t - 1 - int(del_[k])) % horizon
                s += w[k] * buf[idx[k], slot]
            c[j] = cfun_a * s

        def df(r, V):
            r = r * (r > 0)
            dr = (1 / tau) * (Delta / (PI * tau) + 2 * r * V)
            dV = (1 / tau) * (V * V + eta + J * tau * r + I + cr * c
                              - PI * PI * r * r * tau * tau)
            return dr, dV

        r, V = x[0], x[1]
        dr, dV = df(r, V)
        if integ == "heun":
            r1 = np.maximum(r + dt * dr, 0)
            V1 = V + dt * dV
            dr1, dV1 = df(r1, V1)
            x[0] = np.maximum(r + dt * 0.5 * (dr + dr1), 0)
            x[1] = V + dt * 0.5 * (dV + dV1)
        else:
            x[0] = np.maximum(r + dt * dr, 0)
            x[1] = V + dt * dV
        buf[:, t % horizon] = x[0]
        # mosaic semantics: accumulate every step, mean per chunk
        chunk = t // tavg_period
        if len(tavg) <= chunk:
            tavg.append(np.zeros_like(x[0]))
        tavg[chunk] += x[0]
    n_chunks = (nstep + tavg_period - 1) // tavg_period
    counts = np.full(n_chunks, tavg_period, dtype=int)
    if nstep % tavg_period:
        counts[-1] = nstep % tavg_period
    arr = np.array(tavg[:n_chunks], np.float32) / counts[:, None].astype(
        np.float32)
    return arr[:, None, :, None]  # (nsamp,1,n_node,1)

def _run_cpp(w, idx, ptr, del_, horizon, n_node, nstep, tavg_period, dt,
             params, cfun_a, width, integ="heun"):
    sn = _mpr_subnet_spec("sn0", n_node, horizon, params, dt=dt, integ=integ, voi=(0,))
    proj = _linear_proj_spec("p0", 0, 0, w, idx, ptr, del_, cfun_a)
    cnet = ir.compile_network(
        ir.NetworkSpec(
            subnets=[sn],
            projections=[proj],
            coupling_schedule=ir.CouplingStageMode.OncePerStep,
            profile=ir.ScientificProfile.MosaicLegacy,
        )
    )
    mspec = ir.MonitorSpec(
        kind=ir.MonitorKind.TemporalAverage,
        scope=ir.MonitorScope.Local,
        subnet_idx=0,
        period=tavg_period * dt,
        sample_mode=ir.SampleMode.WindowAverage,
        mode_reduction=ir.ModeReduction.Sum,
        flush_partial_tail=True,
    )
    mplan = ir.plan_monitors(cnet, [mspec])
    x0 = np.zeros((2, n_node, 1), np.float32)
    x0[0, :, 0] = 0.1
    if width == 1:
        runner = ir.IrRunner(cnet, mplan)
        runner.set_initial_state(0, x0)
        outs = runner.run(nstep)
        return np.asarray(outs[0][1])  # (nsamp, 1, n_node, 1)
    cfg = ir.SweepConfig(
        n_sweep=width,
        width=width,
        n_threads=1,
        n_steps=nstep,
        retain_traces=True,
        initial_states=[x0],
    )
    sr = ir.SweepRunner(cnet, mplan, cfg)
    res = sr.run()
    # (width, nsamp, 1, n_node, 1) -> (nsamp, 1, n_node, width)
    arr = np.asarray(res.monitor_outputs[0][1])
    return np.ascontiguousarray(np.moveaxis(arr[..., 0], 0, -1))


def _parity_network_set(
    nA=3, nB=4, coupled=True, integrator_cls=integrators.HeunDeterministic
):
    A = mpr_subnetwork("A", nA, integrator_cls, dt=DT_DEFAULT)
    B = mpr_subnetwork("B", nB, integrator_cls, dt=DT_DEFAULT)
    projections = []
    if coupled:
        projections.append(make_parity_projection(A, B, nA, nB, dt=DT_DEFAULT))
    ns = NetworkSet(subnets=[A, B], projections=projections)
    ns.configure()
    return ns


SLICE_DT = 0.0625
SLICE_PERIOD = 0.5
SLICE_DELAY_STEPS = np.array(
    [
        [0.2, 1.2, 3.8],
        [2.8, 0.2, 8.2],
        [5.2, 6.8, 0.2],
    ],
    dtype=np.float64,
)
SLICE_EXPECTED_IDELAYS = np.array(
    [
        [0, 1, 4],
        [3, 0, 8],
        [5, 7, 0],
    ],
    dtype=np.int32,
)
_SURF_FULL_RM = np.array([0, 0, 1, 1, 2, 2, 3, 4], dtype=np.int32)
_ORIENTATIONS_Z_3 = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (3, 1))


def _make_slice_connectivity(
    delay_steps=SLICE_DELAY_STEPS,
    weights=ASYM_WEIGHTS_3_DIAG,
    speed=1.0,
    dt=SLICE_DT,
):
    conn = Connectivity(
        weights=weights.copy(),
        tract_lengths=np.asarray(delay_steps, dtype=np.float64) * float(speed) * float(dt),
        speed=np.array([float(speed)]),
        centres=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        region_labels=np.array(["r0", "r1", "r2"]),
    )
    conn.configure()
    return conn


def _make_simple_linear_spec(
    *,
    gamma=-0.5,
    params=None,
    dt=0.0625,
    n_nodes=3,
    weights=None,
    indices=None,
    indptr=None,
    idelays=None,
    coupling_params=None,
    integrator=None,
    coupling_schedule=None,
):
    sn = ir.SubnetSpec()
    sn.name = "lin"
    sn.model_name = "Linear"
    sn.n_nodes = n_nodes
    sn.n_modes = 1
    sn.dt = dt
    sn.integrator = ir.IntegratorKind.Heun if integrator is None else integrator
    sn.params = np.full(n_nodes, gamma, dtype=np.float32) if params is None else params

    proj = ir.ProjectionSpec()
    proj.name = "intra"
    proj.src_subnet = 0
    proj.tgt_subnet = 0
    proj.weights = (
        np.array([0.2, 0.4, 0.3], dtype=np.float32)
        if weights is None
        else weights
    )
    proj.indices = (
        np.array([1, 2, 0], dtype=np.int32)
        if indices is None
        else indices
    )
    proj.indptr = (
        np.array([0, 1, 2, 3], dtype=np.int32)
        if indptr is None
        else indptr
    )
    proj.idelays = (
        np.array([0, 1, 3], dtype=np.int32)
        if idelays is None
        else idelays
    )
    proj.channels = [ir.ChannelSpec([0], 0, 1.0, 0)]
    proj.coupling_kind = ir.CouplingKind.Linear
    proj.coupling_params = (
        np.array([0.25, 0.01], dtype=np.float32)
        if coupling_params is None
        else coupling_params
    )
    proj.scale = 1.0

    net_spec = ir.NetworkSpec()
    net_spec.subnets = [sn]
    net_spec.projections = [proj]
    net_spec.coupling_schedule = (
        ir.CouplingStageMode.OncePerStep
        if coupling_schedule is None
        else coupling_schedule
    )
    net_spec.profile = ir.ScientificProfile.UnifiedV2
    return net_spec


def _make_valid_regional_spec(
    *,
    n_nodes=3,
    weights=None,
    indices=None,
    indptr=None,
    idelays=None,
    local_coupling=None,
    surface_map=None,
):
    sn = ir.SubnetSpec()
    sn.name = "lin"
    sn.model_name = "Linear"
    sn.n_nodes = n_nodes
    sn.n_modes = 1
    sn.dt = 0.05
    sn.integrator = ir.IntegratorKind.Heun
    sn.params = np.full(n_nodes, -0.5, dtype=np.float32)
    if local_coupling is not None:
        sn.local_coupling = local_coupling
    if surface_map is not None:
        sn.surface_map = surface_map

    proj = ir.ProjectionSpec()
    proj.name = "intra"
    proj.src_subnet = 0
    proj.tgt_subnet = 0
    proj.weights = (
        np.array([0.2, 0.4, 0.3], dtype=np.float32) if weights is None else weights
    )
    proj.indices = (
        np.array([1, 2, 0], dtype=np.int32) if indices is None else indices
    )
    proj.indptr = (
        np.array([0, 1, 2, 3], dtype=np.int32) if indptr is None else indptr
    )
    proj.idelays = (
        np.array([0, 1, 2], dtype=np.int32) if idelays is None else idelays
    )
    proj.channels = [ir.ChannelSpec([0], 0, 1.0, 0)]
    proj.coupling_kind = ir.CouplingKind.Linear
    proj.coupling_params = np.array([0.25, 0.0], dtype=np.float32)
    proj.scale = 1.0

    net = ir.NetworkSpec()
    net.subnets = [sn]
    net.projections = [proj]
    net.coupling_schedule = ir.CouplingStageMode.OncePerStep
    net.profile = ir.ScientificProfile.ClassicCompat
    return net


def _make_valid_surface_ir_spec(
    *,
    region_mapping=None,
    n_rois=5,
    n_vertices=6,
    local_coupling=None,
    extra_projections=None,
):
    n_nodes = 8
    rm_arr = _SURF_FULL_RM.copy() if region_mapping is None else region_mapping

    sn = ir.SubnetSpec()
    sn.name = "surf"
    sn.model_name = "Linear"
    sn.n_nodes = n_nodes
    sn.n_modes = 1
    sn.dt = 0.05
    sn.integrator = ir.IntegratorKind.Heun
    sn.params = np.full(n_nodes, -0.5, dtype=np.float32)
    sn.surface_map = ir.SurfaceRegionMapSpec(
        n_rois=n_rois,
        n_vertices=n_vertices,
        region_mapping=rm_arr,
    )
    if local_coupling is not None:
        sn.local_coupling = local_coupling
    else:
        lc_padded = np.zeros((n_nodes, n_nodes), dtype=np.float32)
        lc_padded[:6, :6] = SURF_LOCAL_DENSE_6.astype(np.float32)
        lc_csr = sp.csr_matrix(lc_padded)
        sn.local_coupling = ir.LocalCouplingSpec(
            weights=np.ascontiguousarray(lc_csr.data, dtype=np.float32),
            indices=np.ascontiguousarray(lc_csr.indices, dtype=np.int32),
            indptr=np.ascontiguousarray(lc_csr.indptr, dtype=np.int32),
        )

    # 5x5 ROI-space projection broadcast to 8 nodes.
    proj_roi = ir.ProjectionSpec()
    proj_roi.name = "roi_conn"
    proj_roi.src_subnet = 0
    proj_roi.tgt_subnet = 0
    proj_roi.weights = np.array([0.2, 0.3, 0.4, 0.5, 0.1], dtype=np.float32)
    proj_roi.indices = np.array([1, 2, 3, 4, 0], dtype=np.int32)
    proj_roi.indptr = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
    proj_roi.idelays = np.array([1, 2, 0, 1, 3], dtype=np.int32)
    proj_roi.channels = [ir.ChannelSpec([0], 0, 1.0, 0)]
    proj_roi.coupling_kind = ir.CouplingKind.Linear
    proj_roi.coupling_params = np.array([0.3, 0.0], dtype=np.float32)
    proj_roi.scale = 1.0
    proj_roi.src_history_space = ir.SpaceKind.RoiPooled
    proj_roi.tgt_state_space = ir.SpaceKind.RoiPooled
    proj_roi.csr_row_space = ir.SpaceKind.RoiPooled
    proj_roi.csr_col_space = ir.SpaceKind.RoiPooled
    proj_roi.broadcast_space = ir.SpaceKind.Node

    projs = [proj_roi]
    if extra_projections:
        projs.extend(extra_projections)

    net = ir.NetworkSpec()
    net.subnets = [sn]
    net.projections = projs
    net.coupling_schedule = ir.CouplingStageMode.OncePerStep
    net.profile = ir.ScientificProfile.ClassicCompat
    return net


def _make_ramp_ic(horizon: int, n_svar: int, n_nodes: int, n_modes: int = 1) -> np.ndarray:
    ic = np.zeros((horizon, n_svar, n_nodes, n_modes), dtype=np.float64)
    base_nodes = np.linspace(-0.4, 0.65, n_nodes)
    for t in range(horizon):
        for sv in range(n_svar):
            for m in range(n_modes):
                ic[t, sv, :, m] = base_nodes + 0.08 * t - 0.15 * sv + 0.05 * m
    return ic


def _solve_delayed_linear_reference(
    W: np.ndarray,
    gamma: float,
    a_cpl: float,
    x0: np.ndarray,
    tau: float,
    T: float,
    dt_ref: float = 0.0025,
) -> np.ndarray:
    """Independent float64 fine-grid Heun DDE solver for x'(t) = gamma x(t) + a W x(t - tau)."""
    d = int(round(tau / dt_ref))
    n_steps = int(round(T / dt_ref))
    hist = np.empty((n_steps + 1, x0.size), dtype=np.float64)
    hist[0] = x0
    for k in range(n_steps):
        x_cur = hist[k]
        x_del_1 = hist[k - d] if (k - d) >= 0 else x0
        x_del_2 = hist[k + 1 - d] if (k + 1 - d) >= 0 else x0
        k1 = gamma * x_cur + a_cpl * (W @ x_del_1)
        xi = x_cur + dt_ref * k1
        k2 = gamma * xi + a_cpl * (W @ x_del_2)
        hist[k + 1] = x_cur + 0.5 * dt_ref * (k1 + k2)
    return hist[-1]


# ---------------------------------------------------------------------------
# Low-level IR core, bounds checks, and ISA probe
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("width", [1, 8])
@pytest.mark.parametrize("tavg_period", [1, 7])
@pytest.mark.parametrize("integ", ["heun", "euler"])
def test_mpr_matches_reference(width, tavg_period, integ):
    n_node = 5
    nstep = 50
    w, idx, ptr, del_, horizon = _make_csr(n_node)
    params = [1.0, 0.0, 1.0, 15.0, -5.0, 1.0]
    ref = _numpy_ref_mpr(w, idx, ptr, del_, horizon, n_node, nstep,
                         tavg_period, DT, params, 1.5, integ)
    got = _run_cpp(w, idx, ptr, del_, horizon, n_node, nstep, tavg_period,
                   DT, params, 1.5, width, integ)
    assert got.shape[0:3] == ref.shape[0:3]
    np.testing.assert_allclose(got, np.broadcast_to(ref, got.shape),
                               rtol=1e-3, atol=1e-4)


def test_two_subnets_inter_projection():
    """Two subnets, A -> B inter-projection with Linear coupling (heun)."""
    nA, nB = 3, 4
    nstep, period = 40, 3
    w, idx, ptr, del_, horizon = _make_csr(nB, seed=7)
    # retarget sources into [0, nA)
    idx = np.minimum(idx, nA - 1).astype(np.uint32)
    params = [1.0, 0.0, 1.0, 15.0, -5.0, 1.0]
    tau, I, Delta, J, eta, cr = [np.float32(v) for v in params]
    cfun_a = np.float32(0.8)

    # --- numpy reference: two coupled subnets
    xA = np.zeros((2, nA), np.float32); xA[0] = 0.1
    xB = np.zeros((2, nB), np.float32); xB[0] = 0.2
    bufA = np.zeros((nA, horizon), np.float32); bufA[:] = xA[0][:, None]
    bufB = np.zeros((nB, horizon), np.float32); bufB[:] = xB[0][:, None]

    def df(x, c):
        r, V = x[0], x[1]
        r = r * (r > 0)
        dr = (1 / tau) * (Delta / (PI * tau) + 2 * r * V)
        dV = (1 / tau) * (V * V + eta + J * tau * r + I + cr * c
                          - PI * PI * r * r * tau * tau)
        return dr, dV

    tavgA, tavgB = [], []
    for t in range(nstep):
        cA = np.zeros(nA, np.float32)  # no afferent projection to A
        cB = np.zeros(nB, np.float32)
        for j in range(nB):
            s = np.float32(0.0)
            for k in range(ptr[j], ptr[j + 1]):
                slot = (t - 1 - int(del_[k])) % horizon
                s += w[k] * bufA[idx[k], slot]
            cB[j] = cfun_a * s

        for (x, c, buf, n) in ((xA, cA, bufA, nA), (xB, cB, bufB, nB)):
            r, V = x[0], x[1]
            dr, dV = df(x, c)
            r1 = np.maximum(r + DT * dr, 0)
            V1 = V + DT * dV
            x1 = np.stack([r1, V1])
            dr1, dV1 = df(x1, c)
            x[0] = np.maximum(r + DT * 0.5 * (dr + dr1), 0)
            x[1] = V + DT * 0.5 * (dV + dV1)
            buf[:, t % horizon] = x[0]
        # mosaic semantics: accumulate every step, mean per chunk
        chunk = t // period
        if len(tavgA) <= chunk:
            tavgA.append(np.zeros_like(xA[0]))
            tavgB.append(np.zeros_like(xB[0]))
        tavgA[chunk] += xA[0]
        tavgB[chunk] += xB[0]
    n_chunks = (nstep + period - 1) // period
    counts = np.full(n_chunks, period, dtype=int)
    if nstep % period:
        counts[-1] = nstep % period
    refA = (np.array(tavgA[:n_chunks], np.float32)
            / counts[:, None].astype(np.float32))[:, None, :, None]
    refB = (np.array(tavgB[:n_chunks], np.float32)
            / counts[:, None].astype(np.float32))[:, None, :, None]

    # --- C++ v2 IR (width=8 via SweepRunner)
    snA = _mpr_subnet_spec("snA", nA, horizon, params, dt=DT, integ="heun", voi=(0,))
    snB = _mpr_subnet_spec("snB", nB, horizon, params, dt=DT, integ="heun", voi=(0,))
    proj = _linear_proj_spec("A_to_B", 0, 1, w, idx, ptr, del_, 0.8)
    cnet = ir.compile_network(
        ir.NetworkSpec(
            subnets=[snA, snB],
            projections=[proj],
            coupling_schedule=ir.CouplingStageMode.OncePerStep,
            profile=ir.ScientificProfile.MosaicLegacy,
        )
    )
    mplan = ir.plan_monitors(
        cnet,
        [
            ir.MonitorSpec(
                kind=ir.MonitorKind.TemporalAverage,
                scope=ir.MonitorScope.Local,
                subnet_idx=si,
                period=period * DT,
                sample_mode=ir.SampleMode.WindowAverage,
                mode_reduction=ir.ModeReduction.Sum,
                flush_partial_tail=True,
            )
            for si in (0, 1)
        ],
    )
    ics = []
    for n, init in ((nA, 0.1), (nB, 0.2)):
        x0 = np.zeros((2, n, 1), np.float32)
        x0[0, :, 0] = init
        ics.append(x0)
    cfg = ir.SweepConfig(
        n_sweep=8,
        width=8,
        n_threads=1,
        n_steps=nstep,
        retain_traces=True,
        initial_states=ics,
    )
    res = ir.SweepRunner(cnet, mplan, cfg).run()
    gotA = np.ascontiguousarray(np.moveaxis(np.asarray(res.monitor_outputs[0][1])[..., 0], 0, -1))
    gotB = np.ascontiguousarray(np.moveaxis(np.asarray(res.monitor_outputs[1][1])[..., 0], 0, -1))
    np.testing.assert_allclose(gotA, np.broadcast_to(refA, gotA.shape),
                               rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(gotB, np.broadcast_to(refB, gotB.shape),
                               rtol=1e-3, atol=1e-4)


def test_uncovered_generic_id_raises():
    """IR compiler hard-fails on unknown model_id or model_name."""
    bad_id_sn = ir.SubnetSpec(
        name="bad_id",
        model_id=999,
        n_nodes=2,
        n_modes=1,
        dt=DT,
        integrator=ir.IntegratorKind.Heun,
    )
    with pytest.raises((ValueError, RuntimeError), match="999"):
        ir.compile_network(ir.NetworkSpec(subnets=[bad_id_sn]))

    bad_name_sn = ir.SubnetSpec(
        name="bad_name",
        model_name="NonExistentModel999",
        n_nodes=2,
        n_modes=1,
        dt=DT,
        integrator=ir.IntegratorKind.Heun,
    )
    with pytest.raises((ValueError, RuntimeError), match="NonExistentModel999"):
        ir.compile_network(ir.NetworkSpec(subnets=[bad_name_sn]))


def test_state_persists_across_runs():
    """Calling run twice sequentially equals one run of the total steps."""
    n_node = 4
    w, idx, ptr, del_, horizon = _make_csr(n_node, seed=3)
    params = [1.0, 0.0, 1.0, 15.0, -5.0, 1.0]

    def make():
        sn = _mpr_subnet_spec("sn0", n_node, horizon, params, dt=DT, integ="heun", voi=(0,))
        proj = _linear_proj_spec("p0", 0, 0, w, idx, ptr, del_, 1.0)
        cnet = ir.compile_network(
            ir.NetworkSpec(
                subnets=[sn],
                projections=[proj],
                coupling_schedule=ir.CouplingStageMode.OncePerStep,
                profile=ir.ScientificProfile.MosaicLegacy,
            )
        )
        mplan = ir.plan_monitors(
            cnet,
            [
                ir.MonitorSpec(
                    kind=ir.MonitorKind.TemporalAverage,
                    scope=ir.MonitorScope.Local,
                    subnet_idx=0,
                    period=DT,
                    sample_mode=ir.SampleMode.WindowAverage,
                    mode_reduction=ir.ModeReduction.Sum,
                    flush_partial_tail=True,
                )
            ],
        )
        runner = ir.IrRunner(cnet, mplan)
        x0 = np.zeros((2, n_node, 1), np.float32)
        x0[0, :, 0] = 0.1
        runner.set_initial_state(0, x0)
        return runner

    whole = np.asarray(make().run(60)[0][1])
    s = make()
    part = np.concatenate([
        np.asarray(s.run(20)[0][1]),
        np.asarray(s.run(40)[0][1])], axis=0)
    np.testing.assert_allclose(part, whole, rtol=1e-3, atol=1e-4)


def test_negative_nstep_raises_before_mutation():
    params = [1.0, 0.0, 1.0, 15.0, -5.0, 1.0]
    sn = _mpr_subnet_spec("sn0", 2, 3, params, dt=DT, integ="heun", voi=(0,))
    cnet = ir.compile_network(ir.NetworkSpec(subnets=[sn]))
    mplan = ir.plan_monitors(cnet, [])
    runner = ir.IrRunner(cnet, mplan)
    x0 = np.zeros((2, 2, 1), np.float32)
    x0[0, :, 0] = 0.25
    runner.set_initial_state(0, x0)
    with pytest.raises(ValueError, match="n_steps must be >= 0"):
        runner.run(-1)
    assert runner.t_abs == 0
    np.testing.assert_array_equal(runner.state(0), x0)


def test_set_subnet_state_strided_matches_contiguous():
    """Fortran-ordered and strided-sliced 3D float32 views match C-contiguous bit-for-bit."""
    n_node, n_svar, n_modes = 4, 2, 1
    w, idx, ptr, del_, horizon = _make_csr(n_node, seed=11)
    params = [1.0, 0.0, 1.0, 15.0, -5.0, 1.0]

    # Distinct values across every (sv, node, mode) so raw memcpy on a
    # non-contiguous view would scramble state and history.
    x0_c = np.arange(1, n_svar * n_node * n_modes + 1, dtype=np.float32)
    x0_c = (x0_c * np.float32(0.025)).reshape(n_svar, n_node, n_modes)
    x0_c[1] = -x0_c[1]

    x0_f = np.asfortranarray(x0_c)
    assert not x0_f.flags["C_CONTIGUOUS"]
    assert x0_f.flags["F_CONTIGUOUS"]

    padded = np.full((n_svar * 2, n_node * 2, n_modes * 2), -999.0, dtype=np.float32)
    padded[::2, ::2, ::2] = x0_c
    x0_strided = padded[::2, ::2, ::2]
    assert not x0_strided.flags["C_CONTIGUOUS"]
    assert not x0_strided.flags["F_CONTIGUOUS"]

    sn = _mpr_subnet_spec("sn0", n_node, horizon, params, dt=DT, integ="heun", voi=(0, 1))
    proj = _linear_proj_spec("p0", 0, 0, w, idx, ptr, del_, 1.2)
    cnet = ir.compile_network(
        ir.NetworkSpec(
            subnets=[sn],
            projections=[proj],
            coupling_schedule=ir.CouplingStageMode.OncePerStep,
            profile=ir.ScientificProfile.MosaicLegacy,
        )
    )
    mplan = ir.plan_monitors(
        cnet,
        [
            ir.MonitorSpec(
                kind=ir.MonitorKind.TemporalAverage,
                scope=ir.MonitorScope.Local,
                subnet_idx=0,
                period=2 * DT,
                sample_mode=ir.SampleMode.WindowAverage,
                mode_reduction=ir.ModeReduction.Sum,
                flush_partial_tail=True,
            )
        ],
    )

    def _run_with_state(x_init):
        runner = ir.IrRunner(cnet, mplan)
        runner.set_initial_state(0, x_init)
        st = np.asarray(runner.state(0)).copy()
        buf = np.asarray(runner.hist_ring(0)).copy()
        out = np.asarray(runner.run(20)[0][1]).copy()
        return st, buf, out

    st_c, buf_c, out_c = _run_with_state(x0_c)
    st_f, buf_f, out_f = _run_with_state(x0_f)
    st_s, buf_s, out_s = _run_with_state(x0_strided)

    np.testing.assert_array_equal(st_c, x0_c)
    np.testing.assert_array_equal(st_f, st_c)
    np.testing.assert_array_equal(st_s, st_c)
    np.testing.assert_array_equal(buf_f, buf_c)
    np.testing.assert_array_equal(buf_s, buf_c)
    np.testing.assert_array_equal(out_f, out_c)
    np.testing.assert_array_equal(out_s, out_c)


def test_sim_bounds_checks():
    """OOB subnet, projection, cvar, and CSR ptr/idx indices raise instead of crashing."""
    err = (IndexError, ValueError, RuntimeError)
    n_node = 3
    params = [1.0, 0.0, 1.0, 15.0, -5.0, 1.0]
    base_sn = _mpr_subnet_spec("sn0", n_node, 4, params, dt=DT, integ="heun", voi=(0,))
    cnet_base = ir.compile_network(ir.NetworkSpec(subnets=[base_sn]))
    runner = ir.IrRunner(cnet_base, ir.plan_monitors(cnet_base, []))

    good_x = np.zeros((2, n_node, 1), np.float32)
    good_w = np.array([1.0], np.float32)
    good_idx = np.array([0], np.int32)
    good_ptr = np.array([0, 1, 1, 1], np.int32)
    good_del = np.array([1], np.int32)
    good_ch = [ir.ChannelSpec(src_cvars=[0], tgt_cvar=0, target_scale=1.0, tgt_state_cvar=0)]

    # OOB subnet index si on IrRunner
    for bad_si in (-1, 1):
        with pytest.raises(err):
            runner.set_initial_state(bad_si, good_x)
        with pytest.raises(err):
            runner.state(bad_si)
        with pytest.raises(err):
            runner.coupling(bad_si)
        with pytest.raises(err):
            runner.hist_ring(bad_si)

    def _compile_with_proj(**overrides):
        kw = dict(
            name="p0",
            src_subnet=0,
            tgt_subnet=0,
            weights=good_w,
            indices=good_idx,
            indptr=good_ptr,
            idelays=good_del,
            channels=good_ch,
            coupling_kind=ir.CouplingKind.Linear,
            coupling_params=np.array([1.0, 0.0], np.float32),
            scale=1.0,
        )
        kw.update(overrides)
        return ir.compile_network(
            ir.NetworkSpec(subnets=[base_sn], projections=[ir.ProjectionSpec(**kw)])
        )

    # OOB src_subnet / tgt_subnet
    for src_sn, tgt_sn in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        with pytest.raises(err):
            _compile_with_proj(src_subnet=src_sn, tgt_subnet=tgt_sn)

    # OOB target / source cvar (MontbrioPazoRoxin has n_cvar=2, n_svar=2)
    for bad_tgt_cv in (-1, 2):
        with pytest.raises(err):
            _compile_with_proj(
                channels=[ir.ChannelSpec(src_cvars=[0], tgt_cvar=bad_tgt_cv, target_scale=1.0)]
            )
    for bad_src_cv in ([-1], [2]):
        with pytest.raises(err):
            _compile_with_proj(
                channels=[ir.ChannelSpec(src_cvars=bad_src_cv, tgt_cvar=0, target_scale=1.0)]
            )

    # Invalid CSR ptr (wrong length, non-monotonic, ptr[-1] != nnz)
    for bad_ptr in (
        np.array([0, 1], np.int32),
        np.array([0, 2, 1, 1], np.int32),
        np.array([0, 1, 1, 2], np.int32),
    ):
        with pytest.raises(err):
            _compile_with_proj(indptr=bad_ptr)

    # OOB CSR source node index idx >= n_src_node
    with pytest.raises(err):
        _compile_with_proj(indices=np.array([n_node], np.int32))

    # Valid projection succeeds
    cnet_ok = _compile_with_proj()
    assert cnet_ok.n_projections == 1


def test_active_isa_and_probe():
    """_cpp reports a known active ISA and accurate isa_dot_probe."""
    from tvb.simulator.backend.cpp import _cpp

    isa = _cpp.active_isa()
    assert isinstance(isa, str)
    assert isa in {"avx2", "sse42", "sse2", "neon", "wasm128", "generic"}, isa

    # Exact integer-representable float32 values
    a_exact = np.arange(1, 33, dtype=np.float32)
    b_exact = np.full(32, 0.5, dtype=np.float32)
    got_exact = float(_cpp.isa_dot_probe(a_exact, b_exact))
    assert got_exact == pytest.approx(264.0, rel=0.0, abs=0.0)

    # Non-multiple-of-8 length general float32 vectors
    a = np.linspace(-1.0, 1.0, 137, dtype=np.float32)
    b = np.linspace(0.5, -0.75, 137, dtype=np.float32)
    got = float(_cpp.isa_dot_probe(a, b))
    ref = float(np.dot(a.astype(np.float64), b.astype(np.float64)))
    assert np.isfinite(got)
    assert np.isclose(got, ref, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Python vs C++ NetworkSet parity and snapshot resume
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("integrator_cls", [integrators.HeunDeterministic, integrators.EulerDeterministic])
@pytest.mark.parametrize("coupled", [True, False])
def test_cpp_matches_python_single(integrator_cls, coupled):
    nstep = 40
    ns_py = _parity_network_set(coupled=coupled, integrator_cls=integrator_cls)
    py_out = run_python_network(ns_py, nstep)

    ns_cpp = _parity_network_set(coupled=coupled, integrator_cls=integrator_cls)
    cpp_out = CppBackend().run_network(ns_cpp, nstep)

    assert len(cpp_out) == len(py_out)
    for (t_py, d_py, c_py), (t_cp, d_cp, c_cp) in zip(py_out, cpp_out):
        assert d_cp.shape == d_py.shape, (d_cp.shape, d_py.shape)
        assert c_cp.shape == c_py.shape, (c_cp.shape, c_py.shape)
        np.testing.assert_allclose(t_cp, t_py, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(d_cp, d_py, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(c_cp, c_py, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("integrator_cls", [integrators.HeunDeterministic, integrators.EulerDeterministic])
def test_cpp_snapshot_resume_matches_continuous(integrator_cls):
    nstep, split = 40, 17
    cont = CppBackend().compile(
        _parity_network_set(coupled=True, integrator_cls=integrator_cls)
    ).run(nstep)

    sim = CppBackend().compile(
        _parity_network_set(coupled=True, integrator_cls=integrator_cls)
    )
    part1, snap = sim.run(split, return_snapshot=True)
    part2 = sim.resume(snap, nstep - split)

    for (t_c, d_c, c_c), (t1, d1, c1), (t2, d2, c2) in zip(cont, part1, part2):
        np.testing.assert_allclose(np.concatenate([t1, t2]), t_c, rtol=0, atol=0)
        np.testing.assert_allclose(np.concatenate([d1, d2], axis=0), d_c, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.concatenate([c1, c2], axis=0), c_c, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# IR validation, classic/mosaic delayed slices, and runtime guards
# ---------------------------------------------------------------------------


def test_ir_model_registry_and_compile_validation():
    models_list = ir.list_models()
    names = {m.name for m in models_list}
    assert len(models_list) >= 13
    assert "Linear" in names
    assert "JansenRit" in names

    lin = ir.find_model_by_name("Linear")
    assert lin is not None
    assert lin.name == "Linear"
    assert lin.n_svar == 1
    assert lin.n_cvar == 1
    assert lin.n_parm == 1
    assert list(lin.parm_names) == ["gamma"]
    assert lin.is_handwritten is False
    assert ir.find_model_by_id(lin.id).name == "Linear"

    jr = ir.find_model_by_name("JansenRit")
    assert jr is not None
    assert jr.name == "JansenRit"
    assert jr.n_svar == 6
    assert jr.n_cvar == 2
    assert jr.n_parm == 13
    assert jr.is_handwritten is False
    assert ir.find_model_by_id(jr.id).name == "JansenRit"

    z1 = ir.find_model_by_name("ZerlautAdaptationFirstOrder")
    assert z1 is not None
    assert z1.is_handwritten is True
    assert len([m for m in models_list if m.is_handwritten and m.name != "CorticoThalamicMHSA"]) == 3
    ct_mhsa = ir.find_model_by_name("CorticoThalamicMHSA")
    assert ct_mhsa is not None
    assert ct_mhsa.id == 13
    assert ct_mhsa.is_handwritten is True

    assert ir.find_model_by_name("DoesNotExistModel") is None

    # Copy-on-compile immutability: mutating source NumPy arrays after
    # compile_network must NOT alter CompiledNetwork or trajectories.
    params_arr = np.array([-0.5, -0.4, -0.3], dtype=np.float32)
    weights_arr = np.array([0.25, 0.5, 0.75], dtype=np.float32)
    indices_arr = np.array([1, 2, 0], dtype=np.int32)
    indptr_arr = np.array([0, 1, 2, 3], dtype=np.int32)
    idelays_arr = np.array([0, 1, 2], dtype=np.int32)
    cparams_arr = np.array([0.3, 0.02], dtype=np.float32)

    spec = _make_simple_linear_spec(
        params=params_arr,
        weights=weights_arr,
        indices=indices_arr,
        indptr=indptr_arr,
        idelays=idelays_arr,
        coupling_params=cparams_arr,
    )

    net = ir.compile_network(spec)
    hash_before = net.network_hash

    ms = ir.MonitorSpec()
    ms.kind = ir.MonitorKind.Raw
    ms.scope = ir.MonitorScope.Global
    ms.sample_mode = ir.SampleMode.Point
    ms.mode_reduction = ir.ModeReduction.Preserve
    plan = ir.plan_monitors(net, [ms])

    x0 = np.array([[[0.2], [-0.4], [0.8]]], dtype=np.float32)
    r1 = ir.IrRunner(net, plan)
    r1.set_initial_state(0, x0)
    t1, y1 = r1.run(20)[0]

    # Mutate every source NumPy array in place.
    params_arr[:] = -5.0
    weights_arr[:] = 10.0
    cparams_arr[:] = 9.0
    idelays_arr[:] = 5
    x0_mut = x0.copy()
    x0[:] = 99.0

    assert net.network_hash == hash_before
    r2 = ir.IrRunner(net, plan)
    r2.set_initial_state(0, x0_mut)
    t2, y2 = r2.run(20)[0]
    np.testing.assert_array_equal(t2, t1)
    np.testing.assert_array_equal(y2, y1)

    # Re-compiling with the mutated arrays proves they actually change dynamics.
    spec_mut = _make_simple_linear_spec(
        params=params_arr,
        weights=weights_arr,
        indices=indices_arr,
        indptr=indptr_arr,
        idelays=idelays_arr,
        coupling_params=cparams_arr,
    )
    net_mut = ir.compile_network(spec_mut)
    assert net_mut.network_hash != hash_before

    # Bad CSR rejection tests.
    bad_indptr_len = _make_simple_linear_spec(indptr=np.array([0, 1, 3], dtype=np.int32))
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(bad_indptr_len)

    bad_indptr_start = _make_simple_linear_spec(indptr=np.array([1, 1, 2, 3], dtype=np.int32))
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(bad_indptr_start)

    bad_indptr_mono = _make_simple_linear_spec(indptr=np.array([0, 2, 1, 3], dtype=np.int32))
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(bad_indptr_mono)

    bad_weights_len = _make_simple_linear_spec(weights=np.array([0.1, 0.2], dtype=np.float32))
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(bad_weights_len)

    bad_col_oob = _make_simple_linear_spec(indices=np.array([1, 3, 0], dtype=np.int32))
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(bad_col_oob)

    bad_neg_delay = _make_simple_linear_spec(idelays=np.array([0, -1, 2], dtype=np.int32))
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(bad_neg_delay)

    # PerStage + multi-rate rejection.
    sn_fast = ir.SubnetSpec()
    sn_fast.name = "fast"
    sn_fast.model_name = "Linear"
    sn_fast.n_nodes = 2
    sn_fast.n_modes = 1
    sn_fast.dt = 0.05
    sn_fast.integrator = ir.IntegratorKind.Heun
    sn_fast.params = np.array([-0.5], dtype=np.float32)

    sn_slow = ir.SubnetSpec()
    sn_slow.name = "slow"
    sn_slow.model_name = "Linear"
    sn_slow.n_nodes = 2
    sn_slow.n_modes = 1
    sn_slow.dt = 0.10
    sn_slow.integrator = ir.IntegratorKind.Heun
    sn_slow.params = np.array([-0.5], dtype=np.float32)

    mr_per_stage = ir.NetworkSpec()
    mr_per_stage.subnets = [sn_fast, sn_slow]
    mr_per_stage.projections = []
    mr_per_stage.coupling_schedule = ir.CouplingStageMode.PerStage
    mr_per_stage.profile = ir.ScientificProfile.UnifiedV2
    with pytest.raises(ValueError, match="PerStage|multi-rate"):
        ir.compile_network(mr_per_stage)

    # PerStage + RK4 rejection.
    rk4_per_stage = _make_simple_linear_spec(
        integrator=ir.IntegratorKind.RK4,
        coupling_schedule=ir.CouplingStageMode.PerStage,
    )
    with pytest.raises(ValueError, match="PerStage|RK4"):
        ir.compile_network(rk4_per_stage)


def test_ir_version_and_invalid_graph_rejections():
    assert ir.IR_VERSION == 1

    # Valid regional network.
    net_reg = ir.compile_network(_make_valid_regional_spec())
    assert net_reg.ir_version == 1
    assert net_reg.subnets[0].hist_space == ir.SpaceKind.Node
    assert net_reg.subnets[0].hist_n_nodes == 3
    assert net_reg.subnets[0].has_local_coupling is False

    # Valid surface network.
    net_surf = ir.compile_network(_make_valid_surface_ir_spec())
    assert net_surf.ir_version == 1
    assert net_surf.subnets[0].hist_space == ir.SpaceKind.RoiPooled
    assert net_surf.subnets[0].hist_n_nodes == 5
    assert net_surf.subnets[0].has_local_coupling is True

    # 1. Mixed Node + RoiPooled history consumers on the same subnet.
    proj_node = ir.ProjectionSpec()
    proj_node.name = "node_conn"
    proj_node.src_subnet = 0
    proj_node.tgt_subnet = 0
    proj_node.weights = np.ones(8, dtype=np.float32) * 0.1
    proj_node.indices = np.arange(8, dtype=np.int32)
    proj_node.indptr = np.arange(9, dtype=np.int32)
    proj_node.idelays = np.zeros(8, dtype=np.int32)
    proj_node.channels = [ir.ChannelSpec([0], 0, 1.0, 0)]
    proj_node.coupling_kind = ir.CouplingKind.Linear
    proj_node.coupling_params = np.array([0.1, 0.0], dtype=np.float32)
    proj_node.scale = 1.0
    proj_node.src_history_space = ir.SpaceKind.Node
    proj_node.tgt_state_space = ir.SpaceKind.Node
    proj_node.csr_row_space = ir.SpaceKind.Node
    proj_node.csr_col_space = ir.SpaceKind.Node
    proj_node.broadcast_space = ir.SpaceKind.Node

    mixed_spec = _make_valid_surface_ir_spec(extra_projections=[proj_node])
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(mixed_spec)

    # 2. Out-of-bounds region_mapping entries (negative and >= n_rois).
    rm_neg = _SURF_FULL_RM.copy()
    rm_neg[2] = -1
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(_make_valid_surface_ir_spec(region_mapping=rm_neg))

    rm_high = _SURF_FULL_RM.copy()
    rm_high[5] = 5  # n_rois == 5 => max valid index is 4
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(_make_valid_surface_ir_spec(region_mapping=rm_high))

    # 3. Mismatched region_mapping length (6 != n_nodes 8).
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(
            _make_valid_surface_ir_spec(region_mapping=SURF_VERTEX_RM_3.copy())
        )

    # 4. Invalid LocalCouplingSpec CSR: bad indptr length, non-zero start,
    #    non-monotonic indptr, out-of-range col, NaN weight.
    bad_lc_indptr_len = ir.LocalCouplingSpec(
        weights=np.array([0.5], dtype=np.float32),
        indices=np.array([1], dtype=np.int32),
        indptr=np.array([0, 1, 1], dtype=np.int32),  # len 3 != n_nodes + 1 (4)
    )
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(_make_valid_regional_spec(local_coupling=bad_lc_indptr_len))

    bad_lc_indptr_start = ir.LocalCouplingSpec(
        weights=np.array([0.5], dtype=np.float32),
        indices=np.array([1], dtype=np.int32),
        indptr=np.array([1, 1, 1, 1], dtype=np.int32),
    )
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(
            _make_valid_regional_spec(local_coupling=bad_lc_indptr_start)
        )

    bad_lc_indptr_mono = ir.LocalCouplingSpec(
        weights=np.array([0.5, 0.2], dtype=np.float32),
        indices=np.array([1, 2], dtype=np.int32),
        indptr=np.array([0, 2, 1, 2], dtype=np.int32),
    )
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(_make_valid_regional_spec(local_coupling=bad_lc_indptr_mono))

    bad_lc_col_oob = ir.LocalCouplingSpec(
        weights=np.array([0.5], dtype=np.float32),
        indices=np.array([3], dtype=np.int32),  # n_nodes == 3
        indptr=np.array([0, 1, 1, 1], dtype=np.int32),
    )
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(_make_valid_regional_spec(local_coupling=bad_lc_col_oob))

    bad_lc_col_neg = ir.LocalCouplingSpec(
        weights=np.array([0.5], dtype=np.float32),
        indices=np.array([-1], dtype=np.int32),
        indptr=np.array([0, 1, 1, 1], dtype=np.int32),
    )
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(_make_valid_regional_spec(local_coupling=bad_lc_col_neg))

    bad_lc_nan_weight = ir.LocalCouplingSpec(
        weights=np.array([np.nan], dtype=np.float32),
        indices=np.array([1], dtype=np.int32),
        indptr=np.array([0, 1, 1, 1], dtype=np.int32),
    )
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(_make_valid_regional_spec(local_coupling=bad_lc_nan_weight))

    # 5. Negative idelays.
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(
            _make_valid_regional_spec(idelays=np.array([0, -1, 2], dtype=np.int32))
        )

    # 6. NaN projection weights.
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(
            _make_valid_regional_spec(
                weights=np.array([0.2, np.nan, 0.3], dtype=np.float32)
            )
        )

    # 7. Non-square PreSigmoidalClassicDynamic (src n_nodes=3 != tgt n_nodes=4).
    mpr_info = ir.find_model_by_name("MontbrioPazoRoxin")
    assert mpr_info is not None

    sn_src = ir.SubnetSpec()
    sn_src.name = "src3"
    sn_src.model_name = "MontbrioPazoRoxin"
    sn_src.n_nodes = 3
    sn_src.n_modes = 1
    sn_src.dt = 0.01
    sn_src.integrator = ir.IntegratorKind.Heun
    sn_src.params = np.array(
        [1.0, 1.0, -5.0, 15.0, 0.0, 0.8, 0.6], dtype=np.float32
    )

    sn_tgt = ir.SubnetSpec()
    sn_tgt.name = "tgt4"
    sn_tgt.model_name = "MontbrioPazoRoxin"
    sn_tgt.n_nodes = 4
    sn_tgt.n_modes = 1
    sn_tgt.dt = 0.01
    sn_tgt.integrator = ir.IntegratorKind.Heun
    sn_tgt.params = np.array(
        [1.0, 1.0, -5.0, 15.0, 0.0, 0.8, 0.6], dtype=np.float32
    )

    proj_nonsquare = ir.ProjectionSpec()
    proj_nonsquare.name = "ps_nonsq"
    proj_nonsquare.src_subnet = 0
    proj_nonsquare.tgt_subnet = 1
    proj_nonsquare.weights = np.array([0.2, 0.3, 0.4, 0.5], dtype=np.float32)
    proj_nonsquare.indices = np.array([0, 1, 2, 0], dtype=np.int32)
    proj_nonsquare.indptr = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    proj_nonsquare.idelays = np.array([0, 1, 0, 1], dtype=np.int32)
    proj_nonsquare.channels = [ir.ChannelSpec([0, 1], 0, 1.0, 0)]
    proj_nonsquare.coupling_kind = ir.CouplingKind.PreSigmoidalClassicDynamic
    proj_nonsquare.coupling_params = np.array(
        [0.5, 1.0, 1.5, 1.0, 0.5, 0.0], dtype=np.float32
    )
    proj_nonsquare.scale = 1.0

    nonsq_net = ir.NetworkSpec()
    nonsq_net.subnets = [sn_src, sn_tgt]
    nonsq_net.projections = [proj_nonsquare]
    nonsq_net.coupling_schedule = ir.CouplingStageMode.OncePerStep
    nonsq_net.profile = ir.ScientificProfile.ClassicCompat
    with pytest.raises((ValueError, IndexError)):
        ir.compile_network(nonsq_net)


@pytest.mark.parametrize(
    "ic_case",
    ["none", "one", "short", "exact_horizon", "longer_than_horizon"],
)
def test_classic_linear_delayed_ramp_prehistory_all_lengths(ic_case):
    horizon = int(SLICE_EXPECTED_IDELAYS.max()) + 1
    assert horizon == 9

    def _make_ic(case: str):
        if case == "none":
            return None
        lengths = {
            "one": 1,
            "short": 4,
            "exact_horizon": horizon,
            "longer_than_horizon": horizon + 5,
        }
        t_len = lengths[case]
        t_axis = np.arange(t_len, dtype=np.float64)[:, None, None, None]
        node_bias = np.array([0.15, -0.35, 0.65], dtype=np.float64)[None, None, :, None]
        node_slope = np.array([0.12, -0.09, 0.21], dtype=np.float64)[None, None, :, None]
        return node_bias + node_slope * t_axis

    def _build_sim():
        conn = _make_slice_connectivity(delay_steps=SLICE_DELAY_STEPS, weights=ASYM_WEIGHTS_3_DIAG, speed=1.0, dt=SLICE_DT)
        ic = _make_ic(ic_case)
        np.random.seed(20261129)
        sim = ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.25]), b=np.array([0.015625])),
            integrator=integrators.HeunDeterministic(dt=SLICE_DT),
            initial_conditions=None if ic is None else ic.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=SLICE_PERIOD)],
        ).configure()
        return sim

    sim_py = _build_sim()
    sim_ir = _build_sim()

    # Verify delays include 0, 1, and max = 8 and initial conditions match identically.
    np.testing.assert_array_equal(sim_py.connectivity.idelays, SLICE_EXPECTED_IDELAYS)
    assert 0 in sim_py.connectivity.idelays
    assert 1 in sim_py.connectivity.idelays
    assert sim_py.connectivity.idelays.max() == 8
    assert sim_py.current_step == sim_ir.current_step
    np.testing.assert_array_equal(sim_py.current_state, sim_ir.current_state)
    np.testing.assert_array_equal(sim_py.history.buffer, sim_ir.history.buffer)

    duration = 4.0  # 64 steps
    py_out = sim_py.run(simulation_length=duration)
    ir_out = run_classic_slice(sim_ir, simulation_length=duration)

    assert len(ir_out) == len(py_out) == 2
    for mi, ((t_py, y_py), (t_ir, y_ir)) in enumerate(zip(py_out, ir_out)):
        np.testing.assert_array_equal(t_ir, t_py)
        assert y_ir.shape == y_py.shape
        assert np.all(np.isfinite(y_ir))
        # First emitted sample (most sensitive to ramp prehistory & phase).
        np.testing.assert_allclose(
            y_ir[0], y_py[0], rtol=2e-5, atol=2e-6,
            err_msg=f"ic_case={ic_case} monitor={mi} first sample mismatch",
        )
        # Full trajectory.
        np.testing.assert_allclose(
            y_ir, y_py, rtol=3e-5, atol=3e-6,
            err_msg=f"ic_case={ic_case} monitor={mi} trajectory mismatch",
        )

    # Authoritative post-run attributes on sim_ir must match sim_py.
    assert sim_ir.current_step == sim_py.current_step
    np.testing.assert_allclose(sim_ir.current_state, sim_py.current_state, rtol=3e-5, atol=3e-6)
    np.testing.assert_allclose(sim_ir.history.buffer, sim_py.history.buffer, rtol=3e-5, atol=3e-6)
    np.testing.assert_allclose(
        sim_ir.monitors[1]._stock, sim_py.monitors[1]._stock, rtol=3e-5, atol=3e-6
    )


def test_classic_and_mosaic_delayed_jansen_rit_slice():
    speed = 2.0
    duration = 16.0
    nstep = int(round(duration / SLICE_DT))
    selected_voi = np.array([2, 0])
    horizon = int(SLICE_EXPECTED_IDELAYS.max()) + 1
    offset = (horizon - 1) * SLICE_DT

    initial_state = np.array(
        [
            [0.1, 0.15, 0.2],
            [2.0, 4.0, 6.0],
            [0.4, 1.2, 2.4],
            [0.01, -0.02, 0.03],
            [0.1, 0.2, -0.1],
            [-0.1, 0.05, 0.15],
        ],
        dtype=np.float64,
    )[:, :, np.newaxis]
    history = np.repeat(initial_state[np.newaxis], horizon, axis=0)
    cfun_params = dict(
        a=np.array([4.0]),
        cmin=np.array([0.0]),
        cmax=np.array([0.005]),
        midpoint=np.array([6.0]),
        r=np.array([0.56]),
    )

    def _jr_model():
        return models.JansenRit(
            variables_of_interest=("y0", "y1", "y2", "y3", "y4", "y5")
        )

    def _jr_monitors():
        return [
            monitors.Raw(),
            monitors.TemporalAverage(period=SLICE_PERIOD, variables_of_interest=selected_voi),
        ]

    # Classic Python oracle.
    conn_py = _make_slice_connectivity(delay_steps=SLICE_DELAY_STEPS, weights=ASYM_WEIGHTS_3_DIAG, speed=speed, dt=SLICE_DT)
    sim_py = ClassicSimulator(
        connectivity=conn_py,
        model=_jr_model(),
        coupling=coupling.SigmoidalJansenRit(**cfun_params),
        integrator=integrators.HeunDeterministic(dt=SLICE_DT),
        initial_conditions=history.copy(),
        monitors=_jr_monitors(),
    ).configure()
    np.testing.assert_array_equal(conn_py.idelays, SLICE_EXPECTED_IDELAYS)
    py_out = sim_py.run(simulation_length=duration)

    # Classic IR slice.
    conn_ir = _make_slice_connectivity(delay_steps=SLICE_DELAY_STEPS, weights=ASYM_WEIGHTS_3_DIAG, speed=speed, dt=SLICE_DT)
    sim_ir = ClassicSimulator(
        connectivity=conn_ir,
        model=_jr_model(),
        coupling=coupling.SigmoidalJansenRit(**cfun_params),
        integrator=integrators.HeunDeterministic(dt=SLICE_DT),
        initial_conditions=history.copy(),
        monitors=_jr_monitors(),
    ).configure()
    classic_ir_out = run_classic_slice(sim_ir, simulation_length=duration)

    assert len(classic_ir_out) == len(py_out) == 2
    for mi, ((t_py, y_py), (t_ir, y_ir)) in enumerate(zip(py_out, classic_ir_out)):
        np.testing.assert_array_equal(t_ir, t_py)
        assert y_ir.shape == y_py.shape
        np.testing.assert_allclose(
            y_ir, y_py, rtol=3e-5, atol=3e-6,
            err_msg=f"classic IR JR monitor {mi} mismatch",
        )

    # Mosaic IR slice (same model, SigmoidalJansenRit cvar=[1, 2] -> [0]).
    subnet = Subnetwork(
        name="jr_all",
        model=_jr_model(),
        scheme=integrators.HeunDeterministic(dt=SLICE_DT),
        nnodes=3,
        node_indices=np.arange(3),
    )
    proj = create_intra_projection(
        subnet=subnet,
        source_cvar=np.asarray(subnet.model.cvar),
        target_cvar=np.array([0]),
        weights=sp.csr_matrix(ASYM_WEIGHTS_3_DIAG.copy()),
        lengths=sp.csr_matrix(conn_py.tract_lengths.copy()),
        cv=speed,
        dt=SLICE_DT,
        scale=1.0,
        coupling=mosaic_coupling.SigmoidalJansenRit(use_classic=np.array([1]), **cfun_params),
    )
    subnet.projections = [proj]
    subnet.configure()
    ns = NetworkSet(subnets=[subnet])
    ns.configure()

    mosaic_ir_out = run_mosaic_slice(
        ns,
        nstep=nstep,
        initial_states=[initial_state.copy()],
        monitors=_jr_monitors(),
        profile=ir.ScientificProfile.MosaicLegacy,
    )

    assert len(mosaic_ir_out) == len(py_out) == 2
    for mi, ((t_py, y_py), (t_mos, y_mos)) in enumerate(zip(py_out, mosaic_ir_out)):
        np.testing.assert_array_equal(t_mos, t_py - offset)
        assert y_mos.shape == y_py.shape
        np.testing.assert_allclose(
            y_mos, y_py, rtol=3e-5, atol=3e-6,
            err_msg=f"mosaic IR JR monitor {mi} mismatch",
        )


def test_classic_split_resume_mid_window_and_mid_stimulus():
    n_total = 48  # 3.0 ms = 6 full TemporalAverage windows (istep=8)
    n_part1 = 13  # 0.8125 ms: mid-window (13 % 8 == 5) AND mid-pulse (0.5 < 0.8125 < 1.5)
    n_part2 = n_total - n_part1
    total_len = n_total * SLICE_DT

    ic_single = np.array([[[[0.2], [-0.3], [0.5]]]], dtype=np.float64)

    def _build_stim_sim(seed=777, with_stim=True):
        conn = _make_slice_connectivity(delay_steps=SLICE_DELAY_STEPS, weights=ASYM_WEIGHTS_3_DIAG, speed=1.0, dt=SLICE_DT)
        stim = None
        if with_stim:
            pulse = equations.PulseTrain(
                parameters={"onset": 0.5, "tau": 1.0, "T": 4.0, "amp": 2.0}
            )
            stim = patterns.StimuliRegion(
                temporal=pulse,
                connectivity=conn,
                weight=np.array([1.0, -0.5, 0.25]),
            )
        np.random.seed(seed)
        sim = ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.2]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=SLICE_DT),
            initial_conditions=ic_single.copy(),
            stimulus=stim,
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=SLICE_PERIOD)],
            simulation_length=total_len,
        ).configure()
        return sim

    # Uninterrupted classic Python reference.
    sim_ref = _build_stim_sim(seed=777, with_stim=True)
    assert sim_ref.current_step == 0
    ref_out = sim_ref.run(simulation_length=total_len)

    # Confirm stimulus actually alters dynamics noticeably.
    sim_nostim = _build_stim_sim(seed=777, with_stim=False)
    nostim_out = sim_nostim.run(simulation_length=total_len)
    assert np.max(np.abs(ref_out[0][1] - nostim_out[0][1])) > 0.5

    # Path A: split run calling run_classic_slice twice on the SAME sim.
    sim_a = _build_stim_sim(seed=777, with_stim=True)
    out_a1 = run_classic_slice(sim_a, n_steps=n_part1, continuous_stimulus=True)
    assert sim_a.current_step == n_part1
    assert len(out_a1[0][0]) == n_part1
    assert len(out_a1[1][0]) == 1  # window 1 closed at step 8; steps 9..13 in _stock

    out_a2 = run_classic_slice(sim_a, n_steps=n_part2, continuous_stimulus=True)
    assert sim_a.current_step == n_total

    a_combined = [
        (np.concatenate([o1[0], o2[0]]), np.concatenate([o1[1], o2[1]], axis=0))
        for o1, o2 in zip(out_a1, out_a2)
    ]

    for mi, ((t_ref, y_ref), (t_a, y_a)) in enumerate(zip(ref_out, a_combined)):
        np.testing.assert_array_equal(t_a, t_ref)
        assert y_a.shape == y_ref.shape
        np.testing.assert_allclose(
            y_a, y_ref, rtol=3e-5, atol=3e-6,
            err_msg=f"Path A split/resume monitor {mi} mismatch",
        )
    np.testing.assert_allclose(sim_a.current_state, sim_ref.current_state, rtol=3e-5, atol=3e-6)
    np.testing.assert_allclose(sim_a.history.buffer, sim_ref.history.buffer, rtol=3e-5, atol=3e-6)
    np.testing.assert_allclose(
        sim_a.monitors[1]._stock, sim_ref.monitors[1]._stock, rtol=3e-5, atol=3e-6
    )

    # Path B: H5-style fresh sim2 populated ONLY from authoritative attributes after Part 1.
    sim_b = _build_stim_sim(seed=777, with_stim=True)
    out_b1 = run_classic_slice(sim_b, n_steps=n_part1, continuous_stimulus=True)

    sim2 = _build_stim_sim(seed=9999, with_stim=True)  # intentionally different initial state
    sim2.current_step = sim_b.current_step
    sim2.current_state = sim_b.current_state.copy()
    sim2.history.buffer[:] = sim_b.history.buffer.copy()
    sim2.monitors[1]._stock[:] = sim_b.monitors[1]._stock.copy()

    out_b2 = run_classic_slice(sim2, n_steps=n_part2, continuous_stimulus=True)
    assert sim2.current_step == n_total

    b_combined = [
        (np.concatenate([o1[0], o2[0]]), np.concatenate([o1[1], o2[1]], axis=0))
        for o1, o2 in zip(out_b1, out_b2)
    ]
    for mi, ((t_a, y_a), (t_b, y_b)) in enumerate(zip(a_combined, b_combined)):
        np.testing.assert_array_equal(t_b, t_a)
        np.testing.assert_array_equal(y_b, y_a)
    np.testing.assert_array_equal(sim2.current_state, sim_a.current_state)
    np.testing.assert_array_equal(sim2.history.buffer, sim_a.history.buffer)
    np.testing.assert_array_equal(sim2.monitors[1]._stock, sim_a.monitors[1]._stock)


def test_nanobind_range_checks_busy_guard_and_zero_step_invariants(monkeypatch):
    """Verify nanobind range/recursion checks, re-entrancy guard, features fallback, G6/G7 & dfungen."""
    # B21: to_integer_vec narrowing overflow & cyclic sequence rejection.
    ps = ir.ProjectionSpec()
    with pytest.raises((OverflowError, ValueError, IndexError)):
        ps.idelays = np.array([1 << 32], dtype=np.int64)

    ms = ir.MonitorSpec()
    with pytest.raises((OverflowError, ValueError, IndexError)):
        ms.usable_sensors = np.array([256], dtype=np.int64)

    cyclic: list = []
    cyclic.append(cyclic)
    with pytest.raises((ValueError, RecursionError)):
        ps.weights = cyclic

    # B22: Re-entrant runner.drain() inside progress_cb raises RuntimeError.
    sn = ir.SubnetSpec(
        name="lin",
        model_name="Linear",
        n_nodes=2,
        n_modes=1,
        dt=0.1,
        params=np.array([-0.5], dtype=np.float32),
    )
    net = ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))
    plan = ir.plan_monitors(
        net,
        [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)],
    )
    runner = ir.IrRunner(net, plan)
    runner.set_initial_state(0, np.array([[[0.5], [-0.2]]], dtype=np.float32))

    def _reentrant_cb(step_done, total_steps, cur_t_abs):
        runner.drain()
        return True

    with pytest.raises(RuntimeError):
        runner.advance(5, progress_cb=_reentrant_cb)

    # B26: Blocking _cpp in sys.modules still allows pure-Python features.compute_features.
    import tvb.simulator.backend.cpp as cpp_pkg
    rng = np.random.RandomState(26)
    ts_sample = rng.randn(64, 3).astype(np.float64)
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "tvb.simulator.backend.cpp._cpp", None)
        mp.delattr(cpp_pkg, "_cpp", raising=False)
        assert cpp_features._get_cpp_compute_features() is None
        feats = dict(
            cpp_features.compute_features(
                ts_sample, ["mean", "std", "spectrum_stats"], fs=10.0
            )
        )
        assert set(feats.keys()) == {"mean", "std", "spectrum_stats"}
        for arr in feats.values():
            assert np.all(np.isfinite(arr))

    # G6: Separable analytic stimulus (Sinusoid) sets use_analytic_temporal=True & empty discrete_temporal.
    dt = 0.1
    n_steps = 20
    conn_probe = make_connectivity(ASYM_WEIGHTS_3, DELAY_STEPS_3, dt=dt, cortical=True, orientations=_ORIENTATIONS_Z_3)
    conn_probe.set_idelays(dt)
    ic = np.full((int(conn_probe.horizon), 1, 3, 1), 0.25, dtype=np.float64)

    def _build_stim_sim(backend: str):
        conn = make_connectivity(ASYM_WEIGHTS_3, DELAY_STEPS_3, dt=dt, cortical=True, orientations=_ORIENTATIONS_Z_3)
        stim = patterns.StimuliRegion(
            connectivity=conn,
            temporal=equations.Sinusoid(parameters={"amp": 1.5, "frequency": 0.05}),
            weight=np.array([1.0, 0.5, 0.0]),
        )
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            stimulus=stim,
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    sim_stim_cpp = _build_stim_sim("cpp")
    ns_stim, _, _ = lower_classic_simulator(sim_stim_cpp, n_steps=n_steps)
    assert len(ns_stim.subnets[0].stimuli) == 1
    assert ns_stim.subnets[0].stimuli[0].use_analytic_temporal is True
    assert len(ns_stim.subnets[0].stimuli[0].discrete_temporal) == 0

    [(t_st_py, y_st_py)] = _build_stim_sim("python").run(n_steps=n_steps)
    [(t_st_cpp, y_st_cpp)] = sim_stim_cpp.run(n_steps=n_steps)
    assert sim_stim_cpp.last_run_diagnostics["executor"] == "cpp"
    np.testing.assert_array_equal(t_st_cpp, t_st_py)
    np.testing.assert_allclose(y_st_cpp, y_st_py, rtol=2e-4, atol=1e-5)

    # G7: sim.run(n_steps=0) preserves float64 current_state & history.buffer bit-identically.
    ic_f64 = np.full(
        (int(conn_probe.horizon), 1, 3, 1), 1.0 / 3.0, dtype=np.float64
    )
    ic_f64[:, 0, 1, 0] = np.pi / 7.0
    ic_f64[:, 0, 2, 0] = -np.e / 11.0
    sim_zero = ClassicSimulator(
        connectivity=make_connectivity(ASYM_WEIGHTS_3, DELAY_STEPS_3, dt=dt, cortical=True, orientations=_ORIENTATIONS_Z_3),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_f64.copy(),
        monitors=[monitors.Raw()],
        simulation_length=1.0,
        backend="cpp",
    ).configure()
    cs_before = sim_zero.current_state.copy()
    hb_before = sim_zero.history.buffer.copy()
    [(t_z, y_z)] = sim_zero.run(n_steps=0)
    assert t_z.size == 0 and y_z.shape[0] == 0
    np.testing.assert_array_equal(sim_zero.current_state, cs_before)
    np.testing.assert_array_equal(sim_zero.history.buffer, hb_before)

    # Nit 1: dfungen rejects non-zero subscripts and bitwise operators.
    with pytest.raises(ValueError):
        dfungen.translate("arr[2]", {"arr"}, {})
    with pytest.raises(ValueError):
        dfungen.translate("(a > 0) & (b < 1)", {"a", "b"}, {})


def test_cross_thread_busy_guard_owning_sweep_result_and_terminal_error():
    """Verify removed custom_generic_fn, cross-thread BusyGuard, owning SweepResult & BwMon rollback."""
    # 10a. Dead ABI field removed from SubnetSpec.
    assert not hasattr(ir.SubnetSpec(), "custom_generic_fn")

    # 10b. Concurrent read from a second Python thread during advance() triggers BusyGuard.
    sn_bg = ir.SubnetSpec(
        name="lin",
        model_name="Linear",
        n_nodes=2,
        n_modes=1,
        dt=0.1,
        params=np.array([-0.5], dtype=np.float32),
    )
    net_bg = ir.compile_network(ir.NetworkSpec(subnets=[sn_bg], projections=[]))
    plan_bg = ir.plan_monitors(
        net_bg,
        [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)],
    )
    runner_bg = ir.IrRunner(net_bg, plan_bg)
    runner_bg.set_initial_state(0, np.array([[[0.5], [-0.2]]], dtype=np.float32))

    in_advance = threading.Event()
    probe_done = threading.Event()
    caught_errors: list[Exception] = []

    def _blocking_progress_cb(_done, _total, _t_abs):
        in_advance.set()
        probe_done.wait(timeout=5.0)
        return False

    def _second_thread_reader():
        assert in_advance.wait(timeout=5.0)
        try:
            _ = runner_bg.state(0)
        except Exception as exc:  # noqa: BLE001
            caught_errors.append(exc)
        finally:
            probe_done.set()

    t2 = threading.Thread(target=_second_thread_reader)
    t2.start()
    try:
        runner_bg.advance(10, progress_cb=_blocking_progress_cb)
    finally:
        probe_done.set()
        t2.join(timeout=5.0)

    assert len(caught_errors) == 1 and isinstance(caught_errors[0], RuntimeError)

    # 10c. SweepRunner.result() returns an owning snapshot independent of subsequent runs/reset.
    cfg_own = ir.SweepConfig(
        n_sweep=2,
        width=1,
        n_threads=1,
        n_steps=6,
        retain_traces=True,
        initial_states=[np.array([[[0.4], [-0.3]]], dtype=np.float32)],
    )
    sw = ir.SweepRunner(net_bg, plan_bg, cfg_own)
    assert sw.run_groups(1) == 1
    snap_res = sw.result()
    assert snap_res.n_completed == 1
    d_before = snap_res.monitor_outputs[0][1].copy()

    assert sw.run_groups(1) == 1
    sw.reset()
    assert snap_res.n_completed == 1
    np.testing.assert_array_equal(snap_res.monitor_outputs[0][1], d_before)

    # 10d. BwMon failure on tick N after Raw already ran rolls back Raw, latches terminal error,
    #      keeps t_abs == N - 1, blocks further advance(), and clears on restore().
    sn_bw = ir.SubnetSpec(
        name="lin_bw",
        model_name="Linear",
        n_nodes=2,
        n_modes=1,
        dt=5.0,  # bw_drive_steps = 2 (10 ms / 5 ms)
        params=np.array([-0.01], dtype=np.float32),
    )
    net_bw = ir.compile_network(ir.NetworkSpec(subnets=[sn_bw], projections=[]))
    plan_bw = ir.plan_monitors(
        net_bw,
        [
            ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global),
            ir.MonitorSpec(
                kind=ir.MonitorKind.BalloonWindkessel,
                scope=ir.MonitorScope.Global,
                period=10.0,
                bw_drive_baseline=0.0,
                bw_drive_scale=1e308,  # finite at plan time; drive = 10 * 1e308 = inf on tick 2
            ),
        ],
    )
    runner_bw = ir.IrRunner(net_bw, plan_bw)
    runner_bw.set_initial_state(0, np.array([[[10.0], [10.0]]], dtype=np.float32))
    ckpt_clean = runner_bw.snapshot()

    with pytest.raises(RuntimeError):
        runner_bw.advance(4)

    assert runner_bw.has_terminal_error() is True
    assert runner_bw.t_abs == 1  # tick 1 committed, tick 2 aborted
    with pytest.raises(RuntimeError):
        runner_bw.advance(1)

    drained = runner_bw.drain()
    # Raw (monitor 0) must only contain tick 1; tick 2 was rolled back!
    assert len(drained[0][0]) == 1
    assert drained[0][1].shape[0] == 1

    # Restoring a clean checkpoint clears terminal error and permits execution again.
    runner_bw.restore(ckpt_clean)
    assert runner_bw.has_terminal_error() is False
    assert runner_bw.t_abs == 0
    assert runner_bw.advance(1) == 1


# ---------------------------------------------------------------------------
# PerStage vs OncePerStep coupling schedule convergence
# ---------------------------------------------------------------------------


def test_ir_per_stage_heun_order_invariance():
    dt = 0.05
    nstep = 60

    def _run_order(order_ab: bool, schedule):
        sn_a = ir.SubnetSpec()
        sn_a.name = "A"
        sn_a.model_name = "Linear"
        sn_a.n_nodes = 2
        sn_a.n_modes = 1
        sn_a.dt = dt
        sn_a.integrator = ir.IntegratorKind.Heun
        sn_a.params = np.array([-0.3, -0.45], dtype=np.float32)

        sn_b = ir.SubnetSpec()
        sn_b.name = "B"
        sn_b.model_name = "Linear"
        sn_b.n_nodes = 1
        sn_b.n_modes = 1
        sn_b.dt = dt
        sn_b.integrator = ir.IntegratorKind.Heun
        sn_b.params = np.array([-0.55], dtype=np.float32)

        idx_a, idx_b = (0, 1) if order_ab else (1, 0)

        # Intra A (zero delay).
        p_aa = ir.ProjectionSpec()
        p_aa.name = "A_intra"
        p_aa.src_subnet = idx_a
        p_aa.tgt_subnet = idx_a
        p_aa.weights = np.array([0.4, 0.25], dtype=np.float32)
        p_aa.indices = np.array([1, 0], dtype=np.int32)
        p_aa.indptr = np.array([0, 1, 2], dtype=np.int32)
        p_aa.idelays = np.array([0, 0], dtype=np.int32)
        p_aa.channels = [ir.ChannelSpec([0], 0, 1.0, 0)]
        p_aa.coupling_kind = ir.CouplingKind.Linear
        p_aa.coupling_params = np.array([0.5, 0.0], dtype=np.float32)
        p_aa.scale = 1.0

        # Mutual zero-delay A -> B.
        p_ab = ir.ProjectionSpec()
        p_ab.name = "A_to_B"
        p_ab.src_subnet = idx_a
        p_ab.tgt_subnet = idx_b
        p_ab.weights = np.array([0.6, -0.35], dtype=np.float32)
        p_ab.indices = np.array([0, 1], dtype=np.int32)
        p_ab.indptr = np.array([0, 2], dtype=np.int32)
        p_ab.idelays = np.array([0, 0], dtype=np.int32)
        p_ab.channels = [ir.ChannelSpec([0], 0, 1.0, 0)]
        p_ab.coupling_kind = ir.CouplingKind.Linear
        p_ab.coupling_params = np.array([0.8, 0.02], dtype=np.float32)
        p_ab.scale = 1.0

        # Mutual zero-delay B -> A.
        p_ba = ir.ProjectionSpec()
        p_ba.name = "B_to_A"
        p_ba.src_subnet = idx_b
        p_ba.tgt_subnet = idx_a
        p_ba.weights = np.array([0.75, 0.45], dtype=np.float32)
        p_ba.indices = np.array([0, 0], dtype=np.int32)
        p_ba.indptr = np.array([0, 1, 2], dtype=np.int32)
        p_ba.idelays = np.array([0, 0], dtype=np.int32)
        p_ba.channels = [ir.ChannelSpec([0], 0, 1.0, 0)]
        p_ba.coupling_kind = ir.CouplingKind.Linear
        p_ba.coupling_params = np.array([0.9, -0.01], dtype=np.float32)
        p_ba.scale = 1.0

        nspec = ir.NetworkSpec()
        nspec.subnets = [sn_a, sn_b] if order_ab else [sn_b, sn_a]
        nspec.projections = [p_aa, p_ab, p_ba] if order_ab else [p_aa, p_ba, p_ab]
        nspec.coupling_schedule = schedule
        nspec.profile = ir.ScientificProfile.UnifiedV2

        net = ir.compile_network(nspec)
        ms_a = ir.MonitorSpec()
        ms_a.kind = ir.MonitorKind.Raw
        ms_a.scope = ir.MonitorScope.Local
        ms_a.subnet_idx = idx_a
        ms_a.sample_mode = ir.SampleMode.Point
        ms_a.mode_reduction = ir.ModeReduction.Preserve

        ms_b = ir.MonitorSpec()
        ms_b.kind = ir.MonitorKind.Raw
        ms_b.scope = ir.MonitorScope.Local
        ms_b.subnet_idx = idx_b
        ms_b.sample_mode = ir.SampleMode.Point
        ms_b.mode_reduction = ir.ModeReduction.Preserve

        plan = ir.plan_monitors(net, [ms_a, ms_b])
        runner = ir.IrRunner(net, plan)

        x0_a = np.array([[[0.7], [-0.4]]], dtype=np.float32)
        x0_b = np.array([[[0.55]]], dtype=np.float32)
        runner.set_initial_state(idx_a, x0_a)
        runner.set_initial_state(idx_b, x0_b)
        return runner.run(nstep)

    out_ab = _run_order(True, ir.CouplingStageMode.PerStage)
    out_ba = _run_order(False, ir.CouplingStageMode.PerStage)

    np.testing.assert_array_equal(out_ab[0][0], out_ba[0][0])
    np.testing.assert_array_equal(out_ab[0][1], out_ba[0][1])
    np.testing.assert_array_equal(out_ab[1][0], out_ba[1][0])
    np.testing.assert_array_equal(out_ab[1][1], out_ba[1][1])

    # Confirm PerStage genuinely differs from OncePerStep on zero-delay edges.
    out_once = _run_order(True, ir.CouplingStageMode.OncePerStep)
    assert np.max(np.abs(out_ab[0][1] - out_once[0][1])) > 1e-3
    assert np.max(np.abs(out_ab[1][1] - out_once[1][1])) > 1e-3


def test_per_stage_vs_once_per_step_analytic_expm():
    """(i) Smooth coupled analytic system dx/dt = A x via zero-delay Linear coupling."""
    gamma = -0.8
    a_cpl = 1.2
    W = np.array(
        [
            [0.0, 0.7, 0.2],
            [0.5, 0.0, 0.6],
            [0.3, 0.8, 0.0],
        ],
        dtype=np.float64,
    )
    A = gamma * np.eye(3, dtype=np.float64) + a_cpl * W
    x0 = np.array([1.0, -0.5, 0.75], dtype=np.float64)
    T = 1.0
    x_exact = scipy.linalg.expm(A * T) @ x0

    dts = [0.1, 0.05, 0.025]
    errs_per_stage = []
    errs_once = []

    for dt in dts:
        n_steps = int(round(T / dt))
        ic = x0.reshape(1, 1, 3, 1).copy()

        for schedule, err_list in (
            ("per_stage", errs_per_stage),
            ("once_per_step", errs_once),
        ):
            conn = make_connectivity(
                weights=W,
                delay_steps=np.zeros((3, 3), dtype=np.float64),
                dt=dt,
                cortical=False,
            )
            sim = ClassicSimulator(
                connectivity=conn,
                model=models.Linear(gamma=np.array([gamma])),
                coupling=coupling.Linear(a=np.array([a_cpl]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                monitors=[monitors.Raw()],
                initial_conditions=ic.copy(),
                simulation_length=T,
                backend="cpp",
                coupling_schedule=schedule,
            ).configure()
            (_, y_arr), = sim.run(n_steps=n_steps)
            assert sim.last_run_diagnostics["executor"] == "cpp"
            assert sim.last_run_diagnostics["coupling_schedule"] == schedule
            x_end = y_arr[-1, 0, :, 0].astype(np.float64)
            err_list.append(float(np.linalg.norm(x_end - x_exact, ord=np.inf)))

    # PerStage: ~2nd-order convergence (error ratio >= 3.5x per 2x dt halving)
    ratio_ps_1 = errs_per_stage[0] / errs_per_stage[1]
    ratio_ps_2 = errs_per_stage[1] / errs_per_stage[2]
    assert ratio_ps_1 >= 3.5, f"PerStage ratio1={ratio_ps_1:.3f}, errs={errs_per_stage}"
    assert ratio_ps_2 >= 3.5, f"PerStage ratio2={ratio_ps_2:.3f}, errs={errs_per_stage}"

    # OncePerStep: ~1st-order convergence (~2x per halving)
    ratio_op_1 = errs_once[0] / errs_once[1]
    ratio_op_2 = errs_once[1] / errs_once[2]
    assert 1.7 <= ratio_op_1 <= 2.4, f"OncePerStep ratio1={ratio_op_1:.3f}, errs={errs_once}"
    assert 1.7 <= ratio_op_2 <= 2.4, f"OncePerStep ratio2={ratio_op_2:.3f}, errs={errs_once}"

    # PerStage is dramatically more accurate than OncePerStep at dt=0.025
    assert errs_per_stage[-1] * 10.0 < errs_once[-1], (
        f"Expected PerStage ({errs_per_stage[-1]:.3e}) << OncePerStep ({errs_once[-1]:.3e})"
    )


def test_per_stage_vs_once_per_step_fixed_physical_delay():
    """(ii) Integer-delay manufactured DDE at fixed physical delay tau = 0.2 ms."""
    gamma = -0.8
    a_cpl = 1.2
    tau = 0.2
    T = 1.0
    W = np.array(
        [
            [0.0, 0.7, 0.2],
            [0.5, 0.0, 0.6],
            [0.3, 0.8, 0.0],
        ],
        dtype=np.float64,
    )
    x0 = np.array([1.0, -0.5, 0.75], dtype=np.float64)
    x_ref = _solve_delayed_linear_reference(W, gamma, a_cpl, x0, tau=tau, T=T, dt_ref=0.0025)

    dts = [0.1, 0.05, 0.025]
    errs_per_stage = []
    errs_once = []

    for dt in dts:
        idelay = int(round(tau / dt))
        assert idelay in (2, 4, 8)
        n_steps = int(round(T / dt))
        delay_mat = np.where(W != 0.0, float(idelay), 0.0)
        horizon = idelay + 1
        ic = np.broadcast_to(x0.reshape(1, 1, 3, 1), (horizon, 1, 3, 1)).copy()

        for schedule, err_list in (
            ("per_stage", errs_per_stage),
            ("once_per_step", errs_once),
        ):
            conn = make_connectivity(weights=W, delay_steps=delay_mat, dt=dt, speed=1.0, cortical=False)
            sim = ClassicSimulator(
                connectivity=conn,
                model=models.Linear(gamma=np.array([gamma])),
                coupling=coupling.Linear(a=np.array([a_cpl]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                monitors=[monitors.Raw()],
                initial_conditions=ic.copy(),
                simulation_length=T,
                backend="cpp",
                coupling_schedule=schedule,
            ).configure()
            (_, y_arr), = sim.run(n_steps=n_steps)
            assert sim.last_run_diagnostics["executor"] == "cpp"
            x_end = y_arr[-1, 0, :, 0].astype(np.float64)
            err_list.append(float(np.linalg.norm(x_end - x_ref, ord=np.inf)))

    # Both schedules converge monotonically under dt refinement at fixed physical delay.
    assert errs_per_stage[2] < errs_per_stage[1] < errs_per_stage[0], errs_per_stage
    assert errs_once[2] < errs_once[1] < errs_once[0], errs_once

    # PerStage achieves super-linear (~2nd-order) improvement and beats OncePerStep.
    assert errs_per_stage[0] / errs_per_stage[1] >= 3.0, errs_per_stage
    assert errs_per_stage[1] / errs_per_stage[2] >= 3.0, errs_per_stage
    assert errs_per_stage[-1] * 5.0 < errs_once[-1], (errs_per_stage, errs_once)


def test_per_stage_asymmetric_two_subnet_order_invariance_and_convergence():
    """(iii) Asymmetric single-rate 2-subnet (2-node A vs 1-node B) order-invariance & O(dt^2)."""
    gamma_a = -0.8
    gamma_b = -0.6
    W_aa = np.array([[0.0, 0.5], [0.4, 0.0]], dtype=np.float64)
    W_ab = np.array([[0.7], [0.3]], dtype=np.float64)  # B (1) -> A (2)
    W_ba = np.array([[0.6, 0.8]], dtype=np.float64)    # A (2) -> B (1)

    M = np.zeros((3, 3), dtype=np.float64)
    M[:2, :2] = gamma_a * np.eye(2) + W_aa
    M[:2, 2:] = W_ab
    M[2:, :2] = W_ba
    M[2, 2] = gamma_b

    xA0 = np.array([1.0, -0.5], dtype=np.float64)
    xB0 = np.array([0.75], dtype=np.float64)
    x0_all = np.concatenate([xA0, xB0])
    T = 1.0
    x_exact = scipy.linalg.expm(M * T) @ x0_all

    def _build_two_subnet(dt: float, reverse_order: bool):
        model_a = models.Linear(gamma=np.array([gamma_a]))
        model_a.configure()
        model_b = models.Linear(gamma=np.array([gamma_b]))
        model_b.configure()

        cfun_lin = lambda: mosaic_coupling.Linear(a=np.array([1.0]), b=np.array([0.0]))
        intra_a = IntraProjection(
            source_cvar=np.array([0], dtype=np.int64),
            target_cvar=np.array([0], dtype=np.int64),
            weights=sp.csr_matrix(W_aa),
            lengths=sp.csr_matrix(np.zeros_like(W_aa)),
            cv=1.0,
            dt=dt,
            cfun=cfun_lin(),
        )
        sn_a = Subnetwork(
            name="A",
            model=model_a,
            nnodes=2,
            node_indices=np.array([0, 1], dtype=np.int64),
            scheme=integrators.HeunDeterministic(dt=dt),
            projections=[intra_a],
        )
        sn_b = Subnetwork(
            name="B",
            model=model_b,
            nnodes=1,
            node_indices=np.array([2], dtype=np.int64),
            scheme=integrators.HeunDeterministic(dt=dt),
            projections=[],
        )
        inter_ab = InterProjection(
            source=sn_b,
            target=sn_a,
            source_cvar=np.array([0], dtype=np.int64),
            target_cvar=np.array([0], dtype=np.int64),
            weights=sp.csr_matrix(W_ab),
            lengths=sp.csr_matrix(np.zeros_like(W_ab)),
            cv=1.0,
            dt=dt,
            cfun=cfun_lin(),
        )
        inter_ba = InterProjection(
            source=sn_a,
            target=sn_b,
            source_cvar=np.array([0], dtype=np.int64),
            target_cvar=np.array([0], dtype=np.int64),
            weights=sp.csr_matrix(W_ba),
            lengths=sp.csr_matrix(np.zeros_like(W_ba)),
            cv=1.0,
            dt=dt,
            cfun=cfun_lin(),
        )

        if not reverse_order:
            ns = NetworkSet(subnets=[sn_a, sn_b], projections=[inter_ab, inter_ba])
            init_states = [xA0.reshape(1, 2, 1), xB0.reshape(1, 1, 1)]
        else:
            ns = NetworkSet(subnets=[sn_b, sn_a], projections=[inter_ba, inter_ab])
            init_states = [xB0.reshape(1, 1, 1), xA0.reshape(1, 2, 1)]
        ns.configure()
        return ns, init_states

    dts = [0.1, 0.05, 0.025]
    errs_ps = []
    errs_once = []

    for dt in dts:
        n_steps = int(round(T / dt))
        ns_ab, init_ab = _build_two_subnet(dt, reverse_order=False)
        ns_ba, init_ba = _build_two_subnet(dt, reverse_order=True)

        out_ab_ps = run_mosaic_slice(
            ns_ab,
            nstep=n_steps,
            initial_states=init_ab,
            coupling_schedule=ir.CouplingStageMode.PerStage,
        )
        out_ba_ps = run_mosaic_slice(
            ns_ba,
            nstep=n_steps,
            initial_states=init_ba,
            coupling_schedule=ir.CouplingStageMode.PerStage,
        )
        out_ab_once = run_mosaic_slice(
            ns_ab,
            nstep=n_steps,
            initial_states=init_ab,
            coupling_schedule=ir.CouplingStageMode.OncePerStep,
        )

        # Reassemble [A(0,1), B(2)] in canonical order
        end_ab_ps = np.concatenate(
            [out_ab_ps[0][1][-1, 0, :, 0], out_ab_ps[1][1][-1, 0, :, 0]]
        ).astype(np.float64)
        end_ba_ps = np.concatenate(
            [out_ba_ps[1][1][-1, 0, :, 0], out_ba_ps[0][1][-1, 0, :, 0]]
        ).astype(np.float64)
        end_ab_once = np.concatenate(
            [out_ab_once[0][1][-1, 0, :, 0], out_ab_once[1][1][-1, 0, :, 0]]
        ).astype(np.float64)

        # PerStage must be subnet-order invariant within float32 rounding.
        np.testing.assert_allclose(
            end_ab_ps,
            end_ba_ps,
            rtol=1e-5,
            atol=1e-5,
            err_msg=f"PerStage subnet order mismatch at dt={dt}",
        )

        errs_ps.append(float(np.linalg.norm(end_ab_ps - x_exact, ord=np.inf)))
        errs_once.append(float(np.linalg.norm(end_ab_once - x_exact, ord=np.inf)))

    assert errs_ps[0] / errs_ps[1] >= 3.5, f"PerStage 2-subnet errs={errs_ps}"
    assert errs_ps[1] / errs_ps[2] >= 3.5, f"PerStage 2-subnet errs={errs_ps}"
    assert 1.7 <= (errs_once[0] / errs_once[1]) <= 2.4, f"OncePerStep errs={errs_once}"
    assert 1.7 <= (errs_once[1] / errs_once[2]) <= 2.4, f"OncePerStep errs={errs_once}"
    assert errs_ps[-1] * 10.0 < errs_once[-1], (errs_ps, errs_once)


def test_multirate_per_stage_rejected():
    """(iv) Multi-rate PerStage (K_j > 1) must be explicitly rejected."""
    dt_fast = 0.05
    dt_slow = 0.1

    m_fast = models.Linear(gamma=np.array([-0.5]))
    m_fast.configure()
    m_slow = models.Linear(gamma=np.array([-0.4]))
    m_slow.configure()

    sn_fast = Subnetwork(
        name="fast",
        model=m_fast,
        nnodes=2,
        node_indices=np.array([0, 1], dtype=np.int64),
        scheme=integrators.HeunDeterministic(dt=dt_fast),
        projections=[],
    )
    sn_slow = Subnetwork(
        name="slow",
        model=m_slow,
        nnodes=1,
        node_indices=np.array([2], dtype=np.int64),
        scheme=integrators.HeunDeterministic(dt=dt_slow),
        projections=[],
    )
    inter = InterProjection(
        source=sn_fast,
        target=sn_slow,
        source_cvar=np.array([0], dtype=np.int64),
        target_cvar=np.array([0], dtype=np.int64),
        weights=sp.csr_matrix(np.array([[0.3, 0.4]], dtype=np.float64)),
        lengths=sp.csr_matrix(np.zeros((1, 2), dtype=np.float64)),
        cv=1.0,
        dt=dt_fast,
        cfun=mosaic_coupling.Linear(a=np.array([1.0]), b=np.array([0.0])),
    )
    ns = NetworkSet(subnets=[sn_fast, sn_slow], projections=[inter])
    ns.configure()

    net_spec, _ = lower_mosaic_network(
        ns, coupling_schedule=ir.CouplingStageMode.PerStage
    )
    with pytest.raises((ValueError, RuntimeError)):
        ir.compile_network(net_spec)


# ---------------------------------------------------------------------------
# Streaming, partial-tail flushing, checkpoints, and HDF5 continuation
# ---------------------------------------------------------------------------


def test_streaming_early_stop_and_progress_cancellation():
    """Verify one-shot run(), chunked stream_classic_slice (full & early break
    after 7 steps), progress_cb returning False at step 5, and progress_cb
    raising RuntimeError at step 5 with exact committed t_abs == 5."""
    n_total = 20
    period = 4 * SLICE_DT
    ic = np.array([[[[0.25], [-0.35], [0.55]]]], dtype=np.float64)

    def _build_sim():
        conn = make_connectivity(ASYM_WEIGHTS_3_DIAG, DELAY_STEPS_3_HORIZON6, dt=SLICE_DT, cortical=True, orientations=_ORIENTATIONS_Z_3)
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.25]), b=np.array([0.01])),
            integrator=integrators.HeunStochastic(
                dt=SLICE_DT, noise=noise.Additive(nsig=np.array([0.02]), noise_seed=909)
            ),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=period)],
            simulation_length=n_total * SLICE_DT,
        ).configure()

    # 1. One-shot reference.
    sim_ref = _build_sim()
    ref_out = run_classic_slice(sim_ref, n_steps=n_total)
    assert sim_ref.current_step == n_total

    # 2. Full chunked stream (chunk_steps=3) matches one-shot bitwise.
    sim_chunked = _build_sim()
    chunks = list(stream_classic_slice(sim_chunked, n_steps=n_total, chunk_steps=3))
    assert len(chunks) == 7  # 3*6 + 2 = 20
    combined = [
        (
            np.concatenate([c[mi][0] for c in chunks]),
            np.concatenate([c[mi][1] for c in chunks], axis=0),
        )
        for mi in range(2)
    ]
    for mi in range(2):
        np.testing.assert_array_equal(combined[mi][0], ref_out[mi][0])
        np.testing.assert_array_equal(combined[mi][1], ref_out[mi][1])
    assert sim_chunked.current_step == sim_ref.current_step
    np.testing.assert_array_equal(sim_chunked.current_state, sim_ref.current_state)
    np.testing.assert_array_equal(sim_chunked.history.buffer, sim_ref.history.buffer)
    np.testing.assert_array_equal(sim_chunked.monitors[1]._stock, sim_ref.monitors[1]._stock)
    assert_mt_state_equal(
        sim_chunked.integrator.noise.random_stream.get_state(),
        sim_ref.integrator.noise.random_stream.get_state(),
        msg="chunked stream RNG state",
    )

    # 3. Early break after 7 steps syncs authoritative sim state & resumes bitwise.
    sim_early = _build_sim()
    early_chunks = []
    with contextlib.closing(
        stream_classic_slice(sim_early, n_steps=n_total, chunk_steps=1)
    ) as gen:
        for idx, ch in enumerate(gen, start=1):
            early_chunks.append(ch)
            if idx == 7:
                break

    assert sim_early.current_step == 7
    np.testing.assert_allclose(
        sim_early.current_state,
        ref_out[0][1][6],
        rtol=0.0,
        atol=1e-7,
    )
    tail_out = run_classic_slice(sim_early, n_steps=n_total - 7)
    assert sim_early.current_step == n_total
    early_raw = np.concatenate([c[0][1] for c in early_chunks] + [tail_out[0][1]], axis=0)
    early_tavg = np.concatenate([c[1][1] for c in early_chunks] + [tail_out[1][1]], axis=0)
    np.testing.assert_array_equal(early_raw, ref_out[0][1])
    np.testing.assert_array_equal(early_tavg, ref_out[1][1])

    # 4. progress_cb returning False at step 5 commits exact t_abs == 5.
    sim_cancel = _build_sim()
    cb_calls = {"n": 0}

    def _stop_at_5(*_args):
        cb_calls["n"] += 1
        return cb_calls["n"] < 5

    cancel_out = run_classic_slice(sim_cancel, n_steps=n_total, progress_cb=_stop_at_5)
    assert cb_calls["n"] == 5
    assert sim_cancel.current_step == 5
    assert len(cancel_out[0][0]) == 5
    np.testing.assert_array_equal(cancel_out[0][1], ref_out[0][1][:5])
    assert len(cancel_out[1][0]) == 1  # window 1 closed at step 4
    np.testing.assert_array_equal(cancel_out[1][1], ref_out[1][1][:1])

    # 5. progress_cb raising RuntimeError at step 5 commits t_abs == 5 with intact drain.
    sim_err = _build_sim()
    net_spec, mon_specs, _ = lower_classic_simulator(sim_err, n_steps=n_total)
    cnet = ir.compile_network(net_spec)
    mplan = ir.plan_monitors(cnet, mon_specs)
    runner = ir.IrRunner(cnet, mplan)
    runner.set_initial_history(
        0,
        np.ascontiguousarray(sim_err.history.buffer, dtype=np.float32),
        np.ascontiguousarray(sim_err.current_state, dtype=np.float32),
        int(sim_err.current_step),
        stim_step_init=0,
        hist_is_cvars_only=True,
        classic_circular=True,
    )
    runner.set_monitor_classic_stock(
        1, np.ascontiguousarray(sim_err.monitors[1]._stock, dtype=np.float32), 0
    )

    err_calls = {"n": 0}

    def _raise_at_5(*_args):
        err_calls["n"] += 1
        if err_calls["n"] == 5:
            raise RuntimeError("stop-at-step-5")
        return True

    with pytest.raises(RuntimeError, match="stop-at-step-5"):
        runner.advance(n_total, progress_cb=_raise_at_5)

    assert err_calls["n"] == 5
    assert int(runner.t_abs) == 5
    drained = runner.drain()
    assert len(drained[0][0]) == 5
    np.testing.assert_array_equal(drained[0][1], ref_out[0][1][:5])
    assert len(drained[1][0]) == 1
    np.testing.assert_array_equal(drained[1][1], ref_out[1][1][:1])


def test_flush_partial_tail_with_progress_and_non_destructive_snapshot():
    dt = 0.1
    m = models.Linear(gamma=np.array([-0.2]))
    m.configure()
    sn = Subnetwork(name="s", model=m, scheme=integrators.EulerDeterministic(dt=dt), nnodes=2).configure()
    ns = NetworkSet(subnets=[sn], projections=[]).configure()

    net_spec, _ = ir_adapters.lower_mosaic_network(ns, monitors=[], profile=ir.ScientificProfile.MosaicLegacy)
    cnet = ir.compile_network(net_spec)
    ms = ir.MonitorSpec()
    ms.kind = ir.MonitorKind.TemporalAverage
    ms.scope = ir.MonitorScope.Local
    ms.subnet_idx = 0
    ms.period = 0.5  # istep = 5
    ms.sample_mode = ir.SampleMode.WindowAverage
    ms.flush_partial_tail = True
    plan = ir.plan_monitors(cnet, [ms])

    x0 = np.ones((1, 2, 1), dtype=np.float32)
    r_direct = ir.IrRunner(cnet, plan)
    r_direct.set_initial_state(0, x0)
    [(t_dir, y_dir)] = r_direct.run(7)  # 1 full + 1 partial tail = 2 samples
    assert len(t_dir) == 2

    # Non-destructive finalize_partial_tail preserves open accumulator for snapshot/resume!
    ck = r_direct.snapshot()
    r_res = ir.IrRunner(cnet, plan)
    r_res.restore(ck)
    [(t_res, y_res)] = r_res.run(3)  # 2 open + 3 new = closes window 2 at step 10!
    assert len(t_res) == 1

    # Progress callback path via CompiledCppSim matches non-progress path (including partial tail)
    be = CppBackend()
    cc = be.compile(ns)
    prog_ticks = []
    [(t_noprog, y_noprog, c_noprog)] = cc.run(7, chunk_size=5, initial_states=[x0])
    [(t_prog, y_prog, c_prog)] = cc.run(
        7,
        chunk_size=5,
        initial_states=[x0],
        progress=lambda done, total, ct: prog_ticks.append(done),
    )
    assert prog_ticks
    assert len(t_noprog) == 2
    np.testing.assert_allclose(t_prog, t_noprog)
    np.testing.assert_allclose(y_prog, y_noprog)
    np.testing.assert_allclose(c_prog, c_noprog)

    # Explicit user TemporalAverage in run_ir_sweep_result must NOT silently flush partial tail
    sw_user = ir_adapters.run_ir_sweep_result(
        ns, 7, {"s.gamma": np.array([-0.2, -0.3], dtype=np.float32)},
        subnet_monitors={"s": [monitors.TemporalAverage(period=0.5)]},
        profile=ir.ScientificProfile.MosaicLegacy,
        width=1,
    )
    assert sw_user.tavg["s"].shape[1] == 1  # only 1 complete 5-step window in 7 steps


def test_bare_projection_uniform_native_host_agg_and_wide_resume_validation():
    dt = 0.1
    m = models.Generic2dOscillator(variables_of_interest=("V", "W"))
    m.configure()
    sn = Subnetwork(name="s", model=m, scheme=integrators.HeunDeterministic(dt=dt), nnodes=3).configure()
    ns = NetworkSet(subnets=[sn], projections=[]).configure()

    proj = monitors.Projection(
        period=0.5,
        variables_of_interest=np.array([1], dtype=int),
        obsnoise=None,
    )
    proj.gain = np.array([[1.0, -0.5, 0.25], [0.0, 0.5, 1.0]], dtype=np.float32)

    be = CppBackend()
    cc = be.compile(ns)
    [[(t_solo, y_solo)]] = cc.run(20, monitors=[proj])
    assert y_solo.shape == (4, 1, 2, 1)  # 1 selected VOI, 2 sensors, 4 complete 5-step windows

    # Identity includes sensors.usable when set
    s_obj = sensors.SensorsEEG(
        labels=np.array(["e0", "e1"]),
        locations=np.zeros((2, 3)),
        usable=np.array([True, True]),
    )
    proj.sensors = s_obj
    id1 = _projection_companion_identity(proj, dt, 2)
    proj.sensors.usable = np.array([True, False])
    id2 = _projection_companion_identity(proj, dt, 2)
    assert id1 != id2

    # Host _aggregate_chunks_to_period preserves resume offset & returns empty when n_periods==0
    t_empty, d_empty = mosaic_common._aggregate_chunks_to_period(
        np.array([0.1, 0.2], dtype=np.float64),
        np.ones((2, 1, 2, 1), dtype=np.float32),
        period=0.5, dt=0.1, chunk_size=1,
    )
    assert t_empty.shape == (0,) and d_empty.shape == (0, 1, 2, 1)

    t_off, _ = mosaic_common._aggregate_chunks_to_period(
        np.array([2.1, 2.2, 2.3, 2.4, 2.5], dtype=np.float64),
        np.ones((5, 1, 2, 1), dtype=np.float32),
        period=0.5, dt=0.1, chunk_size=1,
    )
    np.testing.assert_allclose(t_off, np.array([2.3], dtype=np.float64))

    # Wide resume rejects mismatched lane checkpoint ticks
    cc_w = be.compile(ns, width=4)
    _, snap_a = cc_w.run(5, return_snapshot=True)
    _, snap_b = cc_w.run(8, return_snapshot=True)
    bad_snap = dict(snap_a)
    bad_ckpts = list(snap_a["ir_checkpoints"])
    bad_ckpts[2] = snap_b["ir_checkpoints"][2]
    bad_snap["ir_checkpoints"] = bad_ckpts
    with pytest.raises(ValueError, match="lane 2"):
        cc_w.resume(bad_snap, 5)


def test_ir_checkpoint_bytes_and_atomic_rejection():
    spec = _make_simple_linear_spec(
        gamma=-0.45,
        dt=SLICE_DT,
        weights=np.array([0.3, 0.5, 0.25], dtype=np.float32),
        indices=np.array([1, 2, 0], dtype=np.int32),
        indptr=np.array([0, 1, 2, 3], dtype=np.int32),
        idelays=np.array([0, 2, 5], dtype=np.int32),
        coupling_params=np.array([0.4, 0.02], dtype=np.float32),
    )
    net = ir.compile_network(spec)

    m_raw = ir.MonitorSpec()
    m_raw.kind = ir.MonitorKind.Raw
    m_raw.scope = ir.MonitorScope.Global
    m_raw.sample_mode = ir.SampleMode.Point
    m_raw.mode_reduction = ir.ModeReduction.Preserve

    m_win = ir.MonitorSpec()
    m_win.kind = ir.MonitorKind.TemporalAverage
    m_win.scope = ir.MonitorScope.Global
    m_win.period = SLICE_PERIOD  # istep = 8
    m_win.sample_mode = ir.SampleMode.WindowAverage
    m_win.mode_reduction = ir.ModeReduction.Preserve

    m_classic = ir.MonitorSpec()
    m_classic.kind = ir.MonitorKind.TemporalAverage
    m_classic.scope = ir.MonitorScope.Global
    m_classic.period = SLICE_PERIOD
    m_classic.sample_mode = ir.SampleMode.ClassicZeroInitWindow
    m_classic.mode_reduction = ir.ModeReduction.Preserve

    plan = ir.plan_monitors(net, [m_raw, m_win, m_classic])
    x0 = np.array([[[0.3], [-0.6], [0.9]]], dtype=np.float32)

    # Uninterrupted 40-step run.
    r_ref = ir.IrRunner(net, plan)
    r_ref.set_initial_state(0, x0)
    ref_out = r_ref.run(40)
    ref_state = r_ref.state(0).copy()

    # Split at step 17 (mid-window: 17 % 8 == 1) via serialized checkpoint bytes.
    r1 = ir.IrRunner(net, plan)
    r1.set_initial_state(0, x0)
    part1 = r1.run(17)

    ckpt = r1.snapshot()
    raw_bytes = ckpt.to_bytes()
    assert isinstance(raw_bytes, (bytes, bytearray))
    assert len(raw_bytes) > 32

    ckpt_restored = ir.IrCheckpoint.from_bytes(raw_bytes)
    r2 = ir.IrRunner(net, plan)
    r2.restore(ckpt_restored)
    assert r2.t_abs == 17
    part2 = r2.run(23)

    assert r2.t_abs == 40
    np.testing.assert_array_equal(r2.state(0), ref_state)
    for mi, ((t_ref, y_ref), o1, o2) in enumerate(zip(ref_out, part1, part2)):
        t_split = np.concatenate([o1[0], o2[0]])
        y_split = np.concatenate([o1[1], o2[1]], axis=0)
        np.testing.assert_array_equal(t_split, t_ref)
        np.testing.assert_array_equal(y_split, y_ref)

    # Corrupted / truncated / trailing byte payloads must raise ValueError.
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(b"")
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(b"BAD!" + raw_bytes[4:])
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(raw_bytes[:-5])
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(raw_bytes + b"\x00")

    # Atomic rejection on network_hash mismatch: runner state stays untouched.
    spec_diff = _make_simple_linear_spec(
        gamma=-0.85,  # different model parameter => different network_hash
        dt=SLICE_DT,
        weights=np.array([0.3, 0.5, 0.25], dtype=np.float32),
        indices=np.array([1, 2, 0], dtype=np.int32),
        indptr=np.array([0, 1, 2, 3], dtype=np.int32),
        idelays=np.array([0, 2, 5], dtype=np.int32),
        coupling_params=np.array([0.4, 0.02], dtype=np.float32),
    )
    net_diff = ir.compile_network(spec_diff)
    assert net_diff.network_hash != net.network_hash
    plan_diff_net = ir.plan_monitors(net_diff, [m_raw, m_win, m_classic])

    r_other = ir.IrRunner(net_diff, plan_diff_net)
    x_sentinel = np.array([[[1.5], [2.5], [3.5]]], dtype=np.float32)
    r_other.set_initial_state(0, x_sentinel)
    r_other.advance(3)
    t_before = r_other.t_abs
    s_before = r_other.state(0).copy()

    with pytest.raises(ValueError, match="network_hash"):
        r_other.restore(ckpt_restored)
    assert r_other.t_abs == t_before
    np.testing.assert_array_equal(r_other.state(0), s_before)

    # Atomic rejection on plan_hash mismatch: runner state stays untouched.
    m_win_other = ir.MonitorSpec()
    m_win_other.kind = ir.MonitorKind.TemporalAverage
    m_win_other.scope = ir.MonitorScope.Global
    m_win_other.period = 0.25  # different period => different plan_hash
    m_win_other.sample_mode = ir.SampleMode.WindowAverage
    m_win_other.mode_reduction = ir.ModeReduction.Preserve
    plan_diff = ir.plan_monitors(net, [m_raw, m_win_other, m_classic])
    assert plan_diff.plan_hash != plan.plan_hash

    r_plan_other = ir.IrRunner(net, plan_diff)
    r_plan_other.set_initial_state(0, x_sentinel)
    r_plan_other.advance(5)
    t_before_p = r_plan_other.t_abs
    s_before_p = r_plan_other.state(0).copy()

    with pytest.raises(ValueError, match="plan_hash"):
        r_plan_other.restore(ckpt_restored)
    assert r_plan_other.t_abs == t_before_p
    np.testing.assert_array_equal(r_plan_other.state(0), s_before_p)


def test_checkpoint_v2_full_state_and_truncated_rejection():
    """Verify IrCheckpoint v2 round-trip with NumPyMT19937 + coloured OU +
    Bold + BalloonWindkessel + EEG(obsnoise) matches unsplit bitwise, AND
    verify truncated/corrupt/mismatched checkpoints throw without mutating runner."""
    dt_ck = 2.0  # divides both 4 ms (Bold interim_istep=2) and 10 ms (BW drive_steps=5)
    n_total = 30  # 60 ms => 3 Bold TRs, 3 BW TRs, 6 EEG windows
    n_split = 13  # mid-window for ALL monitors (13%2==1, 13%5==3, 13%10==3)

    def _build_plan(gamma: float = -0.05, eeg_period: float = 10.0):
        sn = ir.SubnetSpec()
        sn.name = "full"
        sn.model_name = "Linear"
        sn.n_nodes = 3
        sn.n_modes = 1
        sn.dt = dt_ck
        sn.integrator = ir.IntegratorKind.HeunStochastic
        sn.params = np.full(3, gamma, dtype=np.float32)

        nz = ir.NoiseSpec()
        nz.kind = ir.NoiseKind.Additive
        nz.rng_kind = ir.RngKind.NumPyMT19937
        nz.seed = 2027
        nz.ntau = 5.0  # coloured OU
        nz.nsig = np.full(3, 0.004, dtype=np.float32)
        sn.noise = nz

        proj = ir.ProjectionSpec()
        proj.name = "intra"
        proj.src_subnet = 0
        proj.tgt_subnet = 0
        proj.weights = np.array([0.15, 0.25, 0.2], dtype=np.float32)
        proj.indices = np.array([1, 2, 0], dtype=np.int32)
        proj.indptr = np.array([0, 1, 2, 3], dtype=np.int32)
        proj.idelays = np.array([1, 2, 3], dtype=np.int32)
        proj.channels = [ir.ChannelSpec([0], 0, 1.0, 0)]
        proj.coupling_kind = ir.CouplingKind.Linear
        proj.coupling_params = np.array([0.04, 0.0], dtype=np.float32)
        proj.scale = 1.0

        nspec = ir.NetworkSpec()
        nspec.subnets = [sn]
        nspec.projections = [proj]
        nspec.coupling_schedule = ir.CouplingStageMode.OncePerStep
        nspec.profile = ir.ScientificProfile.UnifiedV2
        cnet = ir.compile_network(nspec)

        m_raw = ir.MonitorSpec()
        m_raw.kind = ir.MonitorKind.Raw
        m_raw.scope = ir.MonitorScope.Global
        m_raw.sample_mode = ir.SampleMode.Point
        m_raw.mode_reduction = ir.ModeReduction.Preserve

        m_bold = ir.MonitorSpec()
        m_bold.kind = ir.MonitorKind.Bold
        m_bold.scope = ir.MonitorScope.Global
        m_bold.period = 20.0
        m_bold.sample_mode = ir.SampleMode.Point
        m_bold.mode_reduction = ir.ModeReduction.Preserve
        m_bold.interim_istep = 2
        m_bold.hrf_first_order = True
        m_bold.hrf_k1_v0 = 5.6 * 0.02
        t_hrf = np.arange(0.0, 0.04, 0.004, dtype=np.float64)
        m_bold.hrf_kernel = np.ascontiguousarray(
            equations.FirstOrderVolterra().evaluate(t_hrf)[::-1], dtype=np.float64
        )

        m_bw = ir.MonitorSpec()
        m_bw.kind = ir.MonitorKind.BalloonWindkessel
        m_bw.scope = ir.MonitorScope.Global
        m_bw.period = 20.0
        m_bw.voi_indices = [0]
        m_bw.sample_mode = ir.SampleMode.WindowAverage
        m_bw.mode_reduction = ir.ModeReduction.Sum
        m_bw.bw_drive_baseline = 0.0
        m_bw.bw_drive_scale = 0.05

        m_eeg = ir.MonitorSpec()
        m_eeg.kind = ir.MonitorKind.EEG
        m_eeg.scope = ir.MonitorScope.Global
        m_eeg.period = eeg_period
        m_eeg.sample_mode = ir.SampleMode.WindowAverage
        m_eeg.mode_reduction = ir.ModeReduction.Sum
        m_eeg.n_sensors = 2
        m_eeg.gain = np.array([[1.0, -0.5, 0.25], [-0.2, 0.8, 0.6]], dtype=np.float32).ravel()
        m_eeg.ref_vec = np.array([0.5, 0.5], dtype=np.float32)
        obs = ir.NoiseSpec()
        obs.kind = ir.NoiseKind.Additive
        obs.rng_kind = ir.RngKind.NumPyMT19937
        obs.seed = 606
        obs.ntau = 4.0
        obs.nsig = np.array([0.01], dtype=np.float32)
        m_eeg.obsnoise = obs

        mplan = ir.plan_monitors(cnet, [m_raw, m_bold, m_bw, m_eeg])
        return cnet, mplan

    cnet, mplan = _build_plan()
    x0 = np.array([[[0.2], [-0.15], [0.3]]], dtype=np.float32)

    # Unsplit reference.
    r_ref = ir.IrRunner(cnet, mplan)
    r_ref.set_initial_state(0, x0)
    ref_out = r_ref.run(n_total)
    ref_state = r_ref.state(0).copy()
    ref_mt = r_ref.get_mt_state(0)
    ref_eta = np.asarray(r_ref.get_ou_eta(0), dtype=np.float64).copy()

    # Split at step 13 via canonical bytes.
    r1 = ir.IrRunner(cnet, mplan)
    r1.set_initial_state(0, x0)
    part1 = r1.run(n_split)

    blob = r1.snapshot().to_bytes()
    assert isinstance(blob, (bytes, bytearray))
    assert len(blob) > 64

    ckpt_loaded = ir.IrCheckpoint.from_bytes(blob)
    r2 = ir.IrRunner(cnet, mplan)
    r2.restore(ckpt_loaded)
    assert int(r2.t_abs) == n_split
    part2 = r2.run(n_total - n_split)

    assert int(r2.t_abs) == n_total
    np.testing.assert_array_equal(r2.state(0), ref_state)
    np.testing.assert_array_equal(
        np.asarray(r2.get_ou_eta(0), dtype=np.float64), ref_eta
    )
    r2_mt = r2.get_mt_state(0)
    np.testing.assert_array_equal(r2_mt.key, ref_mt.key)
    assert int(r2_mt.pos) == int(ref_mt.pos)
    assert int(r2_mt.has_gauss) == int(ref_mt.has_gauss)
    assert float(r2_mt.cached_gauss) == float(ref_mt.cached_gauss)

    for mi, ((t_ref, y_ref), o1, o2) in enumerate(zip(ref_out, part1, part2)):
        t_split = np.concatenate([o1[0], o2[0]])
        y_split = np.concatenate([o1[1], o2[1]], axis=0)
        np.testing.assert_array_equal(t_split, t_ref, err_msg=f"monitor {mi} times")
        np.testing.assert_array_equal(y_split, y_ref, err_msg=f"monitor {mi} data")

    # Truncated / corrupt payloads must raise ValueError.
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(b"")
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(b"XXXX" + blob[4:])
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(blob[:-1])
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(blob[: len(blob) // 2])
    with pytest.raises(ValueError):
        ir.IrCheckpoint.from_bytes(blob + b"\x00")

    # Mismatched network_hash / plan_hash must throw and leave runner state & future
    # trajectory 100% untouched!
    cnet_diff, mplan_diff_net = _build_plan(gamma=-0.09)
    _, mplan_diff_mon = _build_plan(gamma=-0.05, eeg_period=20.0)

    for bad_net, bad_plan, label in (
        (cnet_diff, mplan_diff_net, "network_hash"),
        (cnet, mplan_diff_mon, "plan_hash"),
    ):
        r_target = ir.IrRunner(bad_net, bad_plan)
        r_twin = ir.IrRunner(bad_net, bad_plan)
        x_init = np.array([[[0.5], [-0.25], [0.1]]], dtype=np.float32)
        r_target.set_initial_state(0, x_init)
        r_twin.set_initial_state(0, x_init)
        r_target.advance(4)
        r_twin.advance(4)

        with pytest.raises(ValueError):
            r_target.restore(ckpt_loaded)

        # Verify state, RNG, OU _eta, AND future trajectory are 100% identical to twin.
        assert int(r_target.t_abs) == int(r_twin.t_abs) == 4
        np.testing.assert_array_equal(r_target.state(0), r_twin.state(0))
        np.testing.assert_array_equal(
            np.asarray(r_target.get_ou_eta(0), dtype=np.float64),
            np.asarray(r_twin.get_ou_eta(0), dtype=np.float64),
        )
        fut_target = r_target.run(10)
        fut_twin = r_twin.run(10)
        for mi, ((tt, yt), (tw, yw)) in enumerate(zip(fut_target, fut_twin)):
            np.testing.assert_array_equal(tt, tw, err_msg=f"{label} future monitor {mi} t")
            np.testing.assert_array_equal(yt, yw, err_msg=f"{label} future monitor {mi} y")


def test_checkpoint_identity_validation_and_discrete_stimulus_offset():
    """Verify SweepCheckpoint rejects mismatched drive/OU/seed & IrCheckpoint discrete stim offset."""
    # 11a. SweepCheckpoint rejects same-shape sweep with different discrete drive, init_eta, or seed.
    def _make_drive_sweep_net(drive_val: float):
        st = ir.StimSpec(
            target=ir.StimTarget.StateDerivative,
            target_indices=[0],
            spatial_weights=np.array([1.0, 0.5], dtype=np.float32),
            discrete_temporal=np.full(8, drive_val, dtype=np.float32),
            stim_dt=0.1,
            stim_t0=0.0,
            discrete_step_offset=0,
        )
        sn = ir.SubnetSpec(
            name="lin",
            model_name="Linear",
            n_nodes=2,
            n_modes=1,
            dt=0.1,
            params=np.array([-0.5], dtype=np.float32),
            stimuli=[st],
        )
        return ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))

    net_a = _make_drive_sweep_net(1.0)
    net_b = _make_drive_sweep_net(2.0)
    plan_a = ir.plan_monitors(
        net_a, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)]
    )
    plan_b = ir.plan_monitors(
        net_b, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)]
    )
    cfg_sw = ir.SweepConfig(
        n_sweep=2,
        width=1,
        n_threads=1,
        n_steps=8,
        retain_traces=True,
        initial_states=[np.array([[[0.2], [-0.1]]], dtype=np.float32)],
    )
    sw_a = ir.SweepRunner(net_a, plan_a, cfg_sw)
    assert sw_a.run_groups(1) == 1
    snap_a = sw_a.snapshot()

    sw_b = ir.SweepRunner(net_b, plan_b, cfg_sw)
    assert sw_a.sweep_experiment_hash != sw_b.sweep_experiment_hash
    with pytest.raises(ValueError):
        sw_b.restore(snap_a)
    assert sw_b.result().n_completed == 0

    # Also verify rejection when initial OU eta or noise seed differs.
    def _make_ou_sweep_net(eta0: list[float], seed: int):
        nz = ir.NoiseSpec(
            kind=ir.NoiseKind.Additive,
            rng_kind=ir.RngKind.Philox4x32,
            seed=seed,
            ntau=0.5,
            nsig=np.array([0.1], dtype=np.float32),
            init_eta=np.array(eta0, dtype=np.float64),
        )
        sn = ir.SubnetSpec(
            name="lin_ou",
            model_name="Linear",
            n_nodes=2,
            n_modes=1,
            dt=0.1,
            integrator=ir.IntegratorKind.HeunStochastic,
            params=np.array([-0.5], dtype=np.float32),
            noise=nz,
        )
        return ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))

    net_ou_c = _make_ou_sweep_net([0.1, -0.1], seed=42)
    net_ou_d1 = _make_ou_sweep_net([0.5, -0.5], seed=42)
    net_ou_d2 = _make_ou_sweep_net([0.1, -0.1], seed=99)
    plan_ou_c = ir.plan_monitors(
        net_ou_c, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)]
    )
    plan_ou_d1 = ir.plan_monitors(
        net_ou_d1, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)]
    )
    plan_ou_d2 = ir.plan_monitors(
        net_ou_d2, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)]
    )
    sw_c = ir.SweepRunner(net_ou_c, plan_ou_c, cfg_sw)
    assert sw_c.run_groups(1) == 1
    snap_c = sw_c.snapshot()
    for net_other, plan_other in ((net_ou_d1, plan_ou_d1), (net_ou_d2, plan_ou_d2)):
        sw_other = ir.SweepRunner(net_other, plan_other, cfg_sw)
        with pytest.raises(ValueError):
            sw_other.restore(snap_c)

    # 11b. IrCheckpoint split+restore with discrete stimulus continuation (stim_t0=0.0 + offset).
    full_temp = np.linspace(0.5, 2.7, 12, dtype=np.float32)

    def _make_disc_runner(temp_slice: np.ndarray, offset: int):
        st = ir.StimSpec(
            target=ir.StimTarget.StateDerivative,
            target_indices=[0],
            spatial_weights=np.array([1.0, -0.5], dtype=np.float32),
            discrete_temporal=temp_slice,
            stim_dt=0.1,
            stim_t0=0.0,
            discrete_step_offset=offset,
        )
        sn = ir.SubnetSpec(
            name="lin_disc",
            model_name="Linear",
            n_nodes=2,
            n_modes=1,
            dt=0.1,
            integrator=ir.IntegratorKind.Heun,
            params=np.array([-0.5], dtype=np.float32),
            stimuli=[st],
        )
        net = ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))
        plan = ir.plan_monitors(
            net, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)]
        )
        return ir.IrRunner(net, plan)

    x0 = np.array([[[0.25], [-0.35]]], dtype=np.float32)
    r_ref = _make_disc_runner(full_temp, 0)
    r_ref.set_initial_state(0, x0)
    [(t_ref, y_ref)] = r_ref.run(12)

    r_p1 = _make_disc_runner(full_temp[:5], 0)
    r_p1.set_initial_state(0, x0)
    r_p1.advance(5)
    [(t1, y1)] = r_p1.drain()
    ckpt = ir.IrCheckpoint.from_bytes(r_p1.snapshot().to_bytes())

    r_p2 = _make_disc_runner(full_temp[5:], 5)
    r_p2.restore(ckpt)
    r_p2.advance(7)
    [(t2, y2)] = r_p2.drain()

    np.testing.assert_array_equal(np.concatenate([t1, t2]), t_ref)
    np.testing.assert_array_equal(np.concatenate([y1, y2], axis=0), y_ref)


def test_simulation_history_h5_write_reload_continue_round_trip(tmp_path):
    h5py = pytest.importorskip("h5py")
    dt = 0.0625
    period = 8 * dt  # 0.5 ms => istep = 8
    n_part1 = 13  # mid-window (13 % 8 == 5)
    n_part2 = 19
    n_total = n_part1 + n_part2  # 32 steps = 4 full TemporalAverage windows
    total_len = n_total * dt

    weights = np.array(
        [
            [0.125, 0.75, 0.25],
            [0.5, 0.0625, 0.375],
            [0.875, 0.25, 0.1875],
        ],
        dtype=np.float64,
    )
    delay_steps = np.array(
        [
            [0.0, 1.0, 4.0],
            [3.0, 0.0, 6.0],
            [5.0, 2.0, 0.0],
        ],
        dtype=np.float64,
    )

    conn_probe = make_connectivity(weights, delay_steps, dt, cortical=False)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    assert horizon == 7

    ic_main = np.zeros((horizon, 1, 3, 1), dtype=np.float64)
    for t in range(horizon):
        ic_main[t, 0, :, 0] = np.array([0.2, -0.35, 0.6]) + 0.07 * t

    ic_decoy = np.full((horizon, 1, 3, 1), -9.5, dtype=np.float64)

    def _build_sim(ic_arr):
        conn = make_connectivity(weights, delay_steps, dt, cortical=False)
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.45])),
            coupling=coupling.Linear(a=np.array([0.3]), b=np.array([0.02])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_arr.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=period)],
            simulation_length=total_len,
        ).configure()

    # Unsplit references: classic Python oracle and unsplit IR run.
    sim_py_ref = _build_sim(ic_main)
    py_ref_out = sim_py_ref.run(n_steps=n_total)

    sim_ir_unsplit = _build_sim(ic_main)
    ir_unsplit_out = run_classic_slice(sim_ir_unsplit, n_steps=n_total)

    # Part 1 via run_classic_slice.
    sim_a = _build_sim(ic_main)
    part1_out = run_classic_slice(sim_a, n_steps=n_part1)
    assert sim_a.current_step == (horizon - 1) + n_part1
    assert len(part1_out[0][0]) == n_part1

    # Write authoritative attributes to on-disk HDF5 using the exact
    # tvb_framework SimulationHistory / SimulationHistoryH5 schema.
    h5_path = tmp_path / "sim_history.h5"
    with h5py.File(h5_path, "w") as h5f:
        h5f.create_dataset("history", data=sim_a.history.buffer.copy())
        h5f.create_dataset("current_state", data=sim_a.current_state.copy())
        h5f.attrs["current_step"] = int(sim_a.current_step)
        monitor_names = []
        for idx, mon in enumerate(sim_a.monitors):
            h5f.create_dataset(
                f"monitor_stock_{idx + 1}",
                data=np.asarray(mon._stock),
            )
            monitor_names.append(type(mon).__name__)
        h5f.attrs["monitor_names"] = json.dumps(monitor_names)

    # Construct a brand-new Simulator with decoy state (zero shared memory),
    # reload strictly from the HDF5 file on disk, and run Part 2.
    sim_b = _build_sim(ic_decoy)
    with h5py.File(h5_path, "r") as h5f:
        loaded_history = np.asarray(h5f["history"][()])
        loaded_state = np.asarray(h5f["current_state"][()])
        loaded_step = int(h5f.attrs["current_step"])
        loaded_names = json.loads(h5f.attrs["monitor_names"])
        assert loaded_names == [type(m).__name__ for m in sim_b.monitors]

        sim_b.history.initialize(loaded_history)
        sim_b.current_step = loaded_step
        sim_b.current_state = loaded_state.copy()
        for idx, mon in enumerate(sim_b.monitors):
            mon._stock = np.asarray(h5f[f"monitor_stock_{idx + 1}"][()]).copy()

    part2_out = run_classic_slice(sim_b, n_steps=n_part2)
    assert sim_b.current_step == sim_ir_unsplit.current_step

    combined_out = [
        (np.concatenate([o1[0], o2[0]]), np.concatenate([o1[1], o2[1]], axis=0))
        for o1, o2 in zip(part1_out, part2_out)
    ]

    # Exact match against unsplit run_classic_slice.
    for mi, ((t_u, y_u), (t_c, y_c)) in enumerate(zip(ir_unsplit_out, combined_out)):
        np.testing.assert_array_equal(
            t_c, t_u, err_msg=f"H5 round-trip monitor {mi} time mismatch vs unsplit IR"
        )
        np.testing.assert_array_equal(
            y_c, y_u, err_msg=f"H5 round-trip monitor {mi} data mismatch vs unsplit IR"
        )
    np.testing.assert_array_equal(sim_b.current_state, sim_ir_unsplit.current_state)
    np.testing.assert_array_equal(sim_b.history.buffer, sim_ir_unsplit.history.buffer)
    np.testing.assert_array_equal(
        sim_b.monitors[1]._stock, sim_ir_unsplit.monitors[1]._stock
    )

    # Float32-tight match against unsplit classic Python oracle.
    for mi, ((t_py, y_py), (t_c, y_c)) in enumerate(zip(py_ref_out, combined_out)):
        np.testing.assert_array_equal(t_c, t_py)
        np.testing.assert_allclose(
            y_c,
            y_py,
            rtol=3e-5,
            atol=3e-6,
            err_msg=f"H5 round-trip monitor {mi} mismatch vs classic Python oracle",
        )

    # If tvb_framework's SimulationHistory & SimulationHistoryH5 are importable,
    # also test the framework classes directly end-to-end.
    try:
        from tvb.core.entities.file.simulator.simulation_history_h5 import (
            SimulationHistory,
            SimulationHistoryH5,
        )
    except ImportError:
        return

    fw_h5_path = str(tmp_path / "sim_history_framework.h5")
    sim_hist_out = SimulationHistory()
    sim_hist_out.populate_from(sim_a)
    with SimulationHistoryH5(fw_h5_path) as fw_h5:
        fw_h5.store(sim_hist_out)

    sim_hist_in = SimulationHistory()
    with SimulationHistoryH5(fw_h5_path) as fw_h5:
        fw_h5.load_into(sim_hist_in)

    sim_c = _build_sim(ic_decoy)
    sim_hist_in.fill_into(sim_c)
    part2_fw_out = run_classic_slice(sim_c, n_steps=n_part2)

    combined_fw_out = [
        (np.concatenate([o1[0], o2[0]]), np.concatenate([o1[1], o2[1]], axis=0))
        for o1, o2 in zip(part1_out, part2_fw_out)
    ]
    for mi, ((t_u, y_u), (t_f, y_f)) in enumerate(
        zip(ir_unsplit_out, combined_fw_out)
    ):
        np.testing.assert_array_equal(t_f, t_u)
        np.testing.assert_array_equal(y_f, y_u)
    np.testing.assert_array_equal(sim_c.current_state, sim_ir_unsplit.current_state)
    np.testing.assert_array_equal(sim_c.history.buffer, sim_ir_unsplit.history.buffer)
    np.testing.assert_array_equal(
        sim_c.monitors[1]._stock, sim_ir_unsplit.monitors[1]._stock
    )


def test_stochastic_simulation_history_h5_round_trip(tmp_path):
    """Delayed stochastic HeunStochastic (Additive white noise) + TemporalAverage
    split mid-window -> written to HDF5 with history, current_state, current_step,
    monitor._stock, and integrator_noise_rng_state_* -> reloaded into fresh
    Simulator -> continued -> matches unsplit classic Python tightly AND matches
    unsplit run_classic_slice bitwise."""
    h5py = pytest.importorskip("h5py")
    n_part1 = 13  # mid-window (13 % 8 == 5) AND odd draws (13 * 3 = 39 => has_gauss == 1)
    n_part2 = 19
    n_total = n_part1 + n_part2  # 32 steps = 4 full TemporalAverage windows
    total_len = n_total * SLICE_DT

    conn_probe = make_connectivity(ASYM_WEIGHTS_3_DIAG, DELAY_STEPS_3_HORIZON6, dt=SLICE_DT, cortical=True, orientations=_ORIENTATIONS_Z_3)
    conn_probe.set_idelays(SLICE_DT)
    horizon = int(conn_probe.horizon)
    assert horizon == 7

    ic_main = _make_ramp_ic(horizon=horizon, n_svar=1, n_nodes=3, n_modes=1)
    ic_decoy = np.full((horizon, 1, 3, 1), -7.25, dtype=np.float64)

    def _build_sim(ic_arr, noise_seed: int):
        conn = make_connectivity(ASYM_WEIGHTS_3_DIAG, DELAY_STEPS_3_HORIZON6, dt=SLICE_DT, cortical=True, orientations=_ORIENTATIONS_Z_3)
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.45])),
            coupling=coupling.Linear(a=np.array([0.3]), b=np.array([0.02])),
            integrator=integrators.HeunStochastic(
                dt=SLICE_DT,
                noise=noise.Additive(nsig=np.array([0.03]), noise_seed=noise_seed),
            ),
            initial_conditions=ic_arr.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=SLICE_PERIOD)],
            simulation_length=total_len,
        ).configure()

    # Unsplit references: classic Python oracle and unsplit IR run.
    sim_py_ref = _build_sim(ic_main, noise_seed=31415)
    py_ref_out = sim_py_ref.run(n_steps=n_total)

    sim_ir_unsplit = _build_sim(ic_main, noise_seed=31415)
    ir_unsplit_out = run_classic_slice(sim_ir_unsplit, n_steps=n_total)

    # Part 1 via run_classic_slice.
    sim_a = _build_sim(ic_main, noise_seed=31415)
    part1_out = run_classic_slice(sim_a, n_steps=n_part1)
    assert sim_a.current_step == (horizon - 1) + n_part1

    rng_algo, rng_keys, rng_pos, rng_has_gauss, rng_cached_gauss = (
        sim_a.integrator.noise.random_stream.get_state()
    )
    assert rng_algo == "MT19937"
    assert int(rng_has_gauss) == 1  # 39 odd draws => Marsaglia cache populated

    # Write authoritative attributes to HDF5 (matching SimulationHistoryH5 schema).
    h5_path = tmp_path / "stochastic_sim_history.h5"
    with h5py.File(h5_path, "w") as h5f:
        h5f.create_dataset("history", data=sim_a.history.buffer.copy())
        h5f.create_dataset("current_state", data=sim_a.current_state.copy())
        h5f.attrs["current_step"] = int(sim_a.current_step)
        monitor_names = []
        for idx, mon in enumerate(sim_a.monitors):
            h5f.create_dataset(f"monitor_stock_{idx + 1}", data=np.asarray(mon._stock))
            monitor_names.append(type(mon).__name__)
        h5f.attrs["monitor_names"] = json.dumps(monitor_names)
        h5f.create_dataset(
            "integrator_noise_rng_state_keys",
            data=np.ascontiguousarray(rng_keys, dtype=np.uint32),
        )
        h5f.attrs["integrator_noise_rng_state_algo"] = str(rng_algo)
        h5f.attrs["integrator_noise_rng_state_pos"] = int(rng_pos)
        h5f.attrs["integrator_noise_rng_state_has_gauss"] = int(rng_has_gauss)
        h5f.attrs["integrator_noise_rng_state_cached_gauss"] = float(rng_cached_gauss)

    # Reload strictly from HDF5 into a fresh Simulator with decoy IC & decoy seed.
    sim_b = _build_sim(ic_decoy, noise_seed=99999)
    with h5py.File(h5_path, "r") as h5f:
        sim_b.history.initialize(np.asarray(h5f["history"][()]))
        sim_b.current_step = int(h5f.attrs["current_step"])
        sim_b.current_state = np.asarray(h5f["current_state"][()]).copy()
        loaded_names = json.loads(h5f.attrs["monitor_names"])
        assert loaded_names == [type(m).__name__ for m in sim_b.monitors]
        for idx, mon in enumerate(sim_b.monitors):
            mon._stock = np.asarray(h5f[f"monitor_stock_{idx + 1}"][()]).copy()
        sim_b.integrator.noise.random_stream.set_state(
            (
                str(h5f.attrs["integrator_noise_rng_state_algo"]),
                np.ascontiguousarray(
                    h5f["integrator_noise_rng_state_keys"][()], dtype=np.uint32
                ),
                int(h5f.attrs["integrator_noise_rng_state_pos"]),
                int(h5f.attrs["integrator_noise_rng_state_has_gauss"]),
                float(h5f.attrs["integrator_noise_rng_state_cached_gauss"]),
            )
        )

    part2_out = run_classic_slice(sim_b, n_steps=n_part2)
    assert sim_b.current_step == sim_ir_unsplit.current_step

    combined_out = [
        (np.concatenate([o1[0], o2[0]]), np.concatenate([o1[1], o2[1]], axis=0))
        for o1, o2 in zip(part1_out, part2_out)
    ]

    # Bitwise match against unsplit run_classic_slice.
    for mi, ((t_u, y_u), (t_c, y_c)) in enumerate(zip(ir_unsplit_out, combined_out)):
        np.testing.assert_array_equal(t_c, t_u, err_msg=f"H5 monitor {mi} time vs unsplit IR")
        np.testing.assert_array_equal(y_c, y_u, err_msg=f"H5 monitor {mi} data vs unsplit IR")
    np.testing.assert_array_equal(sim_b.current_state, sim_ir_unsplit.current_state)
    np.testing.assert_array_equal(sim_b.history.buffer, sim_ir_unsplit.history.buffer)
    np.testing.assert_array_equal(
        sim_b.monitors[1]._stock, sim_ir_unsplit.monitors[1]._stock
    )
    assert_mt_state_equal(
        sim_b.integrator.noise.random_stream.get_state(),
        sim_ir_unsplit.integrator.noise.random_stream.get_state(),
        msg="H5 final RNG state vs unsplit IR",
    )

    # Tight float32 match + bit-for-bit RNG parity against unsplit classic Python oracle.
    for mi, ((t_py, y_py), (t_c, y_c)) in enumerate(zip(py_ref_out, combined_out)):
        np.testing.assert_array_equal(t_c, t_py)
        np.testing.assert_allclose(
            y_c, y_py, rtol=1e-4, atol=1e-5, err_msg=f"H5 monitor {mi} vs classic Python"
        )
    assert_mt_state_equal(
        sim_b.integrator.noise.random_stream.get_state(),
        sim_py_ref.integrator.noise.random_stream.get_state(),
        msg="H5 final RNG state vs classic Python",
    )

    # Also test tvb_framework SimulationHistory / SimulationHistoryH5 directly if available.
    try:
        from tvb.core.entities.file.simulator.simulation_history_h5 import (
            SimulationHistory,
            SimulationHistoryH5,
        )
    except ImportError:
        return

    fw_h5_path = str(tmp_path / "stochastic_sim_history_fw.h5")
    sim_hist_out = SimulationHistory()
    sim_hist_out.populate_from(sim_a)
    with SimulationHistoryH5(fw_h5_path) as fw_h5:
        fw_h5.store(sim_hist_out)

    sim_hist_in = SimulationHistory()
    with SimulationHistoryH5(fw_h5_path) as fw_h5:
        fw_h5.load_into(sim_hist_in)

    sim_c = _build_sim(ic_decoy, noise_seed=99999)
    sim_hist_in.fill_into(sim_c)
    part2_fw_out = run_classic_slice(sim_c, n_steps=n_part2)
    combined_fw_out = [
        (np.concatenate([o1[0], o2[0]]), np.concatenate([o1[1], o2[1]], axis=0))
        for o1, o2 in zip(part1_out, part2_fw_out)
    ]
    for mi, ((t_u, y_u), (t_f, y_f)) in enumerate(zip(ir_unsplit_out, combined_fw_out)):
        np.testing.assert_array_equal(t_f, t_u)
        np.testing.assert_array_equal(y_f, y_u)
    assert_mt_state_equal(
        sim_c.integrator.noise.random_stream.get_state(),
        sim_ir_unsplit.integrator.noise.random_stream.get_state(),
        msg="Framework H5 final RNG state vs unsplit IR",
    )
