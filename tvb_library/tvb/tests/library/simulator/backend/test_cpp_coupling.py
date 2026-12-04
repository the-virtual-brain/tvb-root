# -*- coding: utf-8 -*-
"""Coupling-function parity and edge-case tests for the C++ backend.

Covers every coupling function/variant supported by the mosaic backend
(including SigmoidalJansenRit classic/legacy, PreSigmoidal static and dynamic
localT/globalT, multi-target cvar splitting, sweep updates, mixed per-subnet
integrators, and >8-mode mode maps), classic PreSigmoidalDynamic vs mosaic
PreSigmoidalMosaicDynamic parity, and ClassicCompat fallback guards for
spatialized parameters, coupling subclasses, 1-cvar / >2-cvar PreSigmoidal, and
multi-cvar AfferentCoupling.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import connectivity
from tvb.simulator import coupling, integrators, models, monitors
from tvb.simulator.backend.cpp import ir_adapters
from tvb.simulator.backend.cpp.backend import CppBackend
from tvb.simulator.backend.cpp.ir_adapters import (
    check_classic_cpp_support,
    lower_classic_simulator,
    run_classic_slice,
)
from tvb.simulator.mosaic.coupling import (
    Difference,
    HyperbolicTangent,
    Kuramoto as KuramotoCfun,
    Linear,
    PreSigmoidal,
    Scaling,
    Sigmoidal,
    SigmoidalJansenRit,
)
from tvb.simulator.mosaic.inter_projection import InterProjection
from tvb.simulator.mosaic.network import NetworkSet
from tvb.simulator.mosaic.subnetwork import Subnetwork
from tvb.simulator.integrators import EulerDeterministic, HeunDeterministic
from tvb.simulator.models.infinite_theta import MontbrioPazoRoxin
from tvb.simulator.simulator import Simulator as ClassicSimulator

from ._cpp_helpers import make_connectivity, run_python_network

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")
if not hasattr(_cpp, "ir"):
    pytest.skip(
        "_cpp.ir submodule not available in this build",
        allow_module_level=True,
    )

ir = _cpp.ir

DT = 0.01
NSTEP = 40

PS_DT = 0.01
PS_PERIOD = 0.05  # istep = 5
# Asymmetric 4-node graph with missing self-edges at nodes 0 and 2.
PS_WEIGHTS_4 = np.array(
    [
        [0.0, 0.55, 0.25, 0.40],
        [0.45, 0.35, 0.15, 0.30],
        [0.35, 0.20, 0.0, 0.50],
        [0.25, 0.40, 0.30, 0.20],
    ],
    dtype=np.float64,
)
PS_DELAY_STEPS_4 = np.array(
    [
        [0.0, 1.0, 3.0, 2.0],
        [2.0, 1.0, 0.0, 3.0],
        [1.0, 2.0, 0.0, 2.0],
        [3.0, 0.0, 1.0, 2.0],
    ],
    dtype=np.float64,
)



def _subnetwork(
    name,
    n_nodes,
    integrator_cls=HeunDeterministic,
    cr=1.0,
    cv=0.0,
):
    model = MontbrioPazoRoxin(
        cr=np.array([cr], dtype=np.float64),
        cv=np.array([cv], dtype=np.float64),
    )
    model.configure()
    scheme = integrator_cls(dt=DT)
    sn = Subnetwork(name=name, model=model, scheme=scheme, nnodes=n_nodes)
    sn.configure()
    return sn


def _projection(
    src,
    tgt,
    cfun,
    source_cvar=(0,),
    target_cvar=(0,),
    target_scales=None,
    seed=42,
    scale=1.5,
    ensure_col0=False,
):
    n_src, n_tgt = src.nnodes, tgt.nnodes
    rng = np.random.RandomState(seed)
    W = np.zeros((n_tgt, n_src), np.float32)
    for i in range(n_tgt):
        for j in range(n_src):
            if i != j and rng.rand() < 0.5:
                W[i, j] = rng.rand()
    if ensure_col0:
        # Ensure column 0 is nonzero in every row so InterProjection.configure()
        # does not inject explicit 0.0-weight delay-0 padding entries into Python's
        # edge mean for PreSigmoidal(globalT=True).
        for i in range(n_tgt):
            if W[i, 0] == 0.0:
                W[i, 0] = 0.25 + 0.05 * i
    kwargs = dict(
        source=src, target=tgt,
        source_cvar=np.array(source_cvar, dtype=np.int_),
        target_cvar=np.array(target_cvar, dtype=np.int_),
        weights=sp.csr_matrix(W),
        lengths=sp.csr_matrix(W * 10.0),
        cfun=cfun, scale=scale, cv=1.0, dt=DT,
    )
    if target_scales is not None:
        kwargs["target_scales"] = np.asarray(target_scales, dtype=np.float64)
    return InterProjection(**kwargs)


def _initial_states_pair():
    ic_a = np.array(
        [[[0.15], [0.25], [0.35]], [[-1.1], [-0.7], [-0.4]]],
        dtype=np.float64,
    )
    ic_b = np.array(
        [[[0.10], [0.20], [0.30], [0.40]], [[-1.2], [-0.9], [-0.6], [-0.3]]],
        dtype=np.float64,
    )
    return [ic_a, ic_b]


def _run_pair(cfun, source_cvar=(0,)):
    """Build identical NetworkSets and run Python and C++; return outputs."""
    col0 = bool(getattr(cfun, "globalT", False))
    A = _subnetwork("A", 3)
    B = _subnetwork("B", 4)
    ns = NetworkSet(subnets=[A, B],
                    projections=[_projection(A, B, cfun, source_cvar, ensure_col0=col0)])
    ns.configure()
    py_out = run_python_network(ns, NSTEP)

    A2 = _subnetwork("A", 3)
    B2 = _subnetwork("B", 4)
    ns2 = NetworkSet(subnets=[A2, B2],
                     projections=[_projection(A2, B2, cfun, source_cvar, ensure_col0=col0)])
    ns2.configure()
    cpp_out = CppBackend().run_network(ns2, NSTEP)
    return py_out, cpp_out


def _assert_close(ref_out, cpp_out, check_ctavg=False):
    assert len(cpp_out) == len(ref_out)
    for (t_ref, d_ref, c_ref), (t_cp, d_cp, c_cp) in zip(ref_out, cpp_out):
        np.testing.assert_allclose(d_cp, d_ref, rtol=1e-3, atol=1e-4)
        if check_ctavg:
            np.testing.assert_allclose(c_cp, c_ref, rtol=1e-3, atol=1e-4)


def _mm_subnetwork(name, n_nodes, n_modes, cr=1.0, cv=0.0):
    model = MontbrioPazoRoxin(
        cr=np.array([cr], dtype=np.float64),
        cv=np.array([cv], dtype=np.float64),
    )
    model.number_of_modes = n_modes
    model.configure()
    scheme = HeunDeterministic(dt=DT)
    sn = Subnetwork(name=name, model=model, scheme=scheme, nnodes=n_nodes)
    sn.configure()
    return sn


def _make_mpr_ps_ic(horizon):
    base_r = np.array([0.18, 0.32, 0.44, 0.26], dtype=np.float64)
    base_v = np.array([-0.95, -0.55, -0.35, -0.75], dtype=np.float64)
    ic = np.zeros((horizon, 2, 4, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = base_r + 0.02 * t
        ic[t, 1, :, 0] = base_v + 0.05 * t
    return ic


def _make_conn(n=3, dt=0.05, delay_steps=1, weights=None):
    if weights is None:
        rng = np.random.RandomState(11)
        w = rng.uniform(0.05, 0.3, size=(n, n)).astype(np.float64)
        np.fill_diagonal(w, 0.0)
    else:
        w = np.asarray(weights, dtype=np.float64)
        n = w.shape[0]
    tr = np.full((n, n), float(delay_steps) * float(dt), dtype=np.float64)
    np.fill_diagonal(tr, 0.0)
    conn = connectivity.Connectivity(
        weights=w,
        tract_lengths=tr,
        speed=np.array([1.0]),
        centres=np.arange(n * 3, dtype=np.float64).reshape(n, 3),
        region_labels=np.array([f"r{i}" for i in range(n)]),
    )
    conn.configure()
    conn.set_idelays(dt)
    return conn


def _make_ic(model, n_nodes, horizon, seed=42):
    rng = np.random.RandomState(seed)
    n_modes = int(getattr(model, "number_of_modes", 1))
    ic = np.zeros((horizon, int(model.nvar), n_nodes, n_modes), dtype=np.float64)
    sv_range = getattr(model, "state_variable_range", {}) or {}
    for si, sv_name in enumerate(model.state_variables):
        lo, hi = sv_range.get(sv_name, (-0.1, 0.1))
        lo_f, hi_f = float(lo), float(hi)
        if not np.isfinite(lo_f) or not np.isfinite(hi_f) or hi_f <= lo_f:
            lo_f, hi_f = 0.0, 0.1
        # Keep strictly interior to avoid boundary discontinuities on stiff models
        mid = 0.5 * (lo_f + hi_f)
        span = 0.25 * (hi_f - lo_f)
        ic[:, si, :, :] = rng.uniform(mid - span, mid + span, size=(horizon, n_nodes, n_modes))
    return ic


def _make_classic_sim(
    *,
    model=None,
    coup=None,
    integ=None,
    mons=None,
    conn=None,
    surface=None,
    stimulus=None,
    backend="auto",
    n_steps=10,
    dt=0.05,
    ic=None,
):
    if conn is None:
        conn = _make_conn(n=3, dt=dt, delay_steps=1)
    if model is None:
        model = models.Generic2dOscillator()
    if coup is None:
        coup = coupling.Linear(a=np.array([0.02]))
    if integ is None:
        integ = integrators.HeunDeterministic(dt=dt)
    if mons is None:
        mons = [monitors.Raw()]
    sim = ClassicSimulator(
        connectivity=conn,
        model=model,
        coupling=coup,
        integrator=integ,
        monitors=mons,
        surface=surface,
        stimulus=stimulus,
        initial_conditions=ic,
        simulation_length=float(n_steps) * float(dt),
        backend=backend,
    )
    sim.configure()
    return sim


@pytest.mark.parametrize("cfun,src_cvars", [
    (Linear(a=np.array([0.7]), b=np.array([0.2])), (0,)),
    (Scaling(a=np.array([1.3])), (0,)),
    (Sigmoidal(a=np.array([0.9]), sigma=np.array([0.5]),
               midpoint=np.array([2.0]), cmin=np.array([-0.2]),
               cmax=np.array([1.1])), (0,)),
    (Difference(a=np.array([1.1])), (0,)),
    (KuramotoCfun(a=np.array([1.0])), (0,)),
    (HyperbolicTangent(a=np.array([1.0]), b=np.array([0.5]),
                       midpoint=np.array([1.0]), sigma=np.array([2.0])), (0,)),
    (SigmoidalJansenRit(), (0, 1)),               # classic (2 src cvars)
    (SigmoidalJansenRit(use_classic=0), (0,)),    # legacy
    (PreSigmoidal(dynamic=False, theta=np.array([2.0])), (0,)),   # static
    (PreSigmoidal(dynamic=True), (0, 1)),            # dynamic
    (PreSigmoidal(dynamic=True, globalT=True), (0, 1)), # dynamic + global threshold
])
def test_coupling_parity(cfun, src_cvars):
    py_out, cpp_out = _run_pair(cfun, src_cvars)
    _assert_close(py_out, cpp_out)


@pytest.mark.parametrize("cr,cv", [(0.0, 0.85), (0.4, 0.85)])
def test_mpr_nonzero_cv_parity(cr, cv):
    """MontbrioPazoRoxin with non-zero cv couples through cvar[1] (Coupling_Term_V)."""
    ics = _initial_states_pair()

    def build(cv_val):
        A = _subnetwork("A", 3)
        B = _subnetwork("B", 4, cr=cr, cv=cv_val)
        proj = _projection(
            A, B, Linear(a=np.array([1.2]), b=np.array([0.0])),
            source_cvar=(0,), target_cvar=(1,),
        )
        ns = NetworkSet(subnets=[A, B], projections=[proj])
        ns.configure()
        return ns

    ns_py = build(cv)
    py_out = run_python_network(ns_py, NSTEP, initial_states=[x.copy() for x in ics])
    ns_cp = build(cv)
    cpp_out = CppBackend().run_network(
        ns_cp, NSTEP, initial_states=[x.copy() for x in ics],
    )
    _assert_close(py_out, cpp_out, check_ctavg=True)

    # Non-zero cv must drive Coupling_Term_V and change B's trajectory vs cv=0.
    ns_zero = build(0.0)
    zero_out = CppBackend().run_network(
        ns_zero, NSTEP, initial_states=[x.copy() for x in ics],
    )
    assert np.max(np.abs(cpp_out[1][2][:, 1])) > 1e-3
    assert np.max(np.abs(cpp_out[1][1] - zero_out[1][1])) > 1e-4


@pytest.mark.parametrize(
    "source_cvar,target_cvar,target_scales,cfun",
    [
        pytest.param(
            (0,), (0, 1), None,
            Linear(a=np.array([1.1]), b=np.array([0.05])),
            id="1_to_many-default",
        ),
        pytest.param(
            (0,), (0, 1), np.array([0.4, 0.9]),
            Difference(a=np.array([1.2])),
            id="1_to_many-scaled-difference",
        ),
        pytest.param(
            (0, 1), (0, 1), np.array([0.3, 0.7]),
            Linear(a=np.array([1.0]), b=np.array([0.0])),
            id="n_to_n-target_scales",
        ),
    ],
)
def test_multi_target_cvar_parity(source_cvar, target_cvar, target_scales, cfun):
    """Multi-element target_cvar (1_to_many and n_to_n) matches pure-Python NetworkSet."""
    ics = _initial_states_pair()

    def build():
        A = _subnetwork("A", 3)
        B = _subnetwork("B", 4, cr=0.5, cv=0.8)
        proj = _projection(
            A, B, cfun,
            source_cvar=source_cvar,
            target_cvar=target_cvar,
            target_scales=target_scales,
        )
        ns = NetworkSet(subnets=[A, B], projections=[proj])
        ns.configure()
        return ns

    py_out = run_python_network(build(), NSTEP, initial_states=[x.copy() for x in ics])
    cpp_out = CppBackend().run_network(
        build(), NSTEP, initial_states=[x.copy() for x in ics],
    )
    _assert_close(py_out, cpp_out, check_ctavg=True)
    # Both target coupling channels must be actively populated.
    ctavg_b = cpp_out[1][2]
    assert np.max(np.abs(ctavg_b[:, 0])) > 1e-3
    assert np.max(np.abs(ctavg_b[:, 1])) > 1e-3


def test_sweep_coupling_scale_updates_all_split_channels():
    """Sweeping coupling_scale on an n_to_n split projection updates every channel."""
    ics = _initial_states_pair()
    scales = np.array([0.0, 0.5, 1.5, 2.5], dtype=np.float32)
    ts = np.array([0.3, 0.7], dtype=np.float64)

    def build(cfun_a=1.0):
        A = _subnetwork("A", 3)
        B = _subnetwork("B", 4, cr=0.5, cv=0.8)
        proj = _projection(
            A, B, Linear(a=np.array([cfun_a]), b=np.array([0.0])),
            source_cvar=(0, 1), target_cvar=(0, 1),
            target_scales=ts, scale=1.5,
        )
        ns = NetworkSet(subnets=[A, B], projections=[proj])
        ns.configure()
        return ns

    cpp_backend = CppBackend()
    cpp_res = cpp_backend.sweep(
        build(), {"coupling_scale": scales}, nstep=NSTEP,
        initial_states=[x.copy() for x in ics],
    )

    # Every sweep point must match both an explicit single C++ run and pure Python.
    for k, val in enumerate(scales):
        single = cpp_backend.run_network(
            build(cfun_a=float(val)), NSTEP,
            initial_states=[x.copy() for x in ics],
        )
        py_ref = run_python_network(
            build(cfun_a=float(val)), NSTEP,
            initial_states=[x.copy() for x in ics],
        )
        np.testing.assert_allclose(
            cpp_res.tavg["B"][k], single[1][1], rtol=1e-4, atol=1e-5,
        )
        np.testing.assert_allclose(
            cpp_res.ctavg["B"][k], single[1][2], rtol=1e-4, atol=1e-5,
        )
        np.testing.assert_allclose(
            cpp_res.tavg["B"][k], py_ref[1][1], rtol=1e-3, atol=1e-4,
        )
        np.testing.assert_allclose(
            cpp_res.ctavg["B"][k], py_ref[1][2], rtol=1e-3, atol=1e-4,
        )

    # Both channels must be zero at scale=0 and non-zero/distinct at scale=2.5.
    np.testing.assert_allclose(cpp_res.ctavg["B"][0], 0.0, atol=1e-7)
    assert np.max(np.abs(cpp_res.ctavg["B"][-1, :, 0])) > 1e-2
    assert np.max(np.abs(cpp_res.ctavg["B"][-1, :, 1])) > 1e-2


@pytest.mark.parametrize(
    "integ_a,integ_b",
    [
        (HeunDeterministic, EulerDeterministic),
        (EulerDeterministic, HeunDeterministic),
    ],
)
def test_mixed_per_subnet_integrators_parity(integ_a, integ_b):
    """Mixed per-subnet integrators (Heun + Euler) match pure-Python NetworkSet."""
    ics = _initial_states_pair()

    def build(cls_a, cls_b):
        A = _subnetwork("A", 3, integrator_cls=cls_a)
        B = _subnetwork("B", 4, integrator_cls=cls_b, cr=0.6, cv=0.4)
        proj = _projection(
            A, B, Linear(a=np.array([1.2]), b=np.array([0.0])),
            source_cvar=(0, 1), target_cvar=(0, 1),
        )
        ns = NetworkSet(subnets=[A, B], projections=[proj])
        ns.configure()
        return ns

    py_out = run_python_network(
        build(integ_a, integ_b), NSTEP, initial_states=[x.copy() for x in ics],
    )
    cpp_out = CppBackend().run_network(
        build(integ_a, integ_b), NSTEP, initial_states=[x.copy() for x in ics],
    )
    _assert_close(py_out, cpp_out, check_ctavg=True)

    # Verify subnet B does not silently inherit subnet A's integrator.
    all_same = CppBackend().run_network(
        build(integ_a, integ_a), NSTEP, initial_states=[x.copy() for x in ics],
    )
    assert np.max(np.abs(cpp_out[1][1] - all_same[1][1])) > 1e-5


def test_fast_path_inter_mode_map_parity():
    """1-mode InterProjection fast path applies mode_map[0] cleanly."""
    ics = _initial_states_pair()

    def build(mm_val):
        A = _subnetwork("A", 3)
        B = _subnetwork("B", 4)
        proj = _projection(
            A, B, Linear(a=np.array([1.0]), b=np.array([0.0])),
            source_cvar=(0,), target_cvar=(0,),
        )
        # InterProjection.mode_map is NArray(dtype=np.int_); assign via __dict__
        # so fractional mode_map weights pass directly to both paths.
        proj.__dict__["mode_map"] = np.array([[mm_val]], dtype=np.float64)
        ns = NetworkSet(subnets=[A, B], projections=[proj])
        ns.configure()
        return ns

    py_out = run_python_network(build(2.5), NSTEP, initial_states=[x.copy() for x in ics])
    cpp_out = CppBackend().run_network(
        build(2.5), NSTEP, initial_states=[x.copy() for x in ics],
    )
    _assert_close(py_out, cpp_out, check_ctavg=True)

    # Must scale ctavg by 2.5 relative to mode_map=[[1.0]].
    unit_out = CppBackend().run_network(
        build(1.0), NSTEP, initial_states=[x.copy() for x in ics],
    )
    assert np.max(np.abs(cpp_out[1][2])) > 1e-3
    np.testing.assert_allclose(
        cpp_out[1][2], 2.5 * unit_out[1][2], rtol=1e-4, atol=1e-5,
    )


@pytest.mark.parametrize(
    "cfun",
    [
        Difference(a=np.array([1.2])),
        KuramotoCfun(a=np.array([1.2])),
    ],
)
def test_multimode_pre_xi_parity(cfun):
    """Multi-mode Difference/Kuramoto index target state xi at mode m, not 0."""
    n_modes = 3
    rng = np.random.RandomState(11)
    ic_a = rng.uniform(0.1, 0.4, (2, 3, n_modes)).astype(np.float64)
    ic_b = rng.uniform(0.1, 0.4, (2, 4, n_modes)).astype(np.float64)
    # Separate modes distinctly so reading mode 0 for modes 1..2 diverges.
    for m in range(n_modes):
        ic_a[:, :, m] += 0.6 * m
        ic_b[:, :, m] -= 0.7 * m
    ics = [ic_a, ic_b]

    def build():
        A = _mm_subnetwork("A", 3, n_modes)
        B = _mm_subnetwork("B", 4, n_modes)
        proj = _projection(
            A, B, cfun,
            source_cvar=(0,), target_cvar=(0,),
        )
        proj.mode_map = np.eye(n_modes, dtype=np.int_)
        ns = NetworkSet(subnets=[A, B], projections=[proj])
        ns.configure()
        return ns

    py_out = run_python_network(build(), NSTEP, initial_states=[x.copy() for x in ics])
    cpp_out = CppBackend().run_network(
        build(), NSTEP, initial_states=[x.copy() for x in ics],
    )
    _assert_close(py_out, cpp_out, check_ctavg=True)
    # Coupling across modes must remain distinct.
    assert np.max(np.abs(cpp_out[1][2][..., 1] - cpp_out[1][2][..., 0])) > 1e-2


def test_kuramoto_multi_cvar_inv_n_parity():
    """Multi-cvar Kuramoto (source_cvar=(0, 1)) applies inv_N = 0.5."""
    ics = _initial_states_pair()

    def build():
        A = _subnetwork("A", 3)
        B = _subnetwork("B", 4)
        proj = _projection(
            A, B, KuramotoCfun(a=np.array([1.2])),
            source_cvar=(0, 1), target_cvar=(0,),
        )
        ns = NetworkSet(subnets=[A, B], projections=[proj])
        ns.configure()
        return ns

    py_out = run_python_network(build(), NSTEP, initial_states=[x.copy() for x in ics])
    cpp_out = CppBackend().run_network(
        build(), NSTEP, initial_states=[x.copy() for x in ics],
    )
    _assert_close(py_out, cpp_out, check_ctavg=True)


def test_presigmoidal_dynamic_global_t_empty_connectivity():
    """PreSigmoidal(dynamic=True, globalT=True) on 0-nnz connectivity has no NaN/Inf.

    Cross-checked against an equivalent uncoupled C++ run (finite output, zero
    ctavg, identical trajectories).
    """
    ics = _initial_states_pair()

    def build(with_empty_proj=True):
        A = _subnetwork("A", 3)
        B = _subnetwork("B", 4)
        projs = []
        if with_empty_proj:
            empty = sp.csr_matrix((4, 3), dtype=np.float32)
            projs.append(InterProjection(
                source=A, target=B,
                source_cvar=np.array([0, 1], dtype=np.int_),
                target_cvar=np.array([0], dtype=np.int_),
                weights=empty, lengths=empty,
                cfun=PreSigmoidal(dynamic=True, globalT=True),
                scale=1.5, cv=1.0, dt=DT,
            ))
        ns = NetworkSet(subnets=[A, B], projections=projs)
        ns.configure()
        return ns

    cpp_empty = CppBackend().run_network(
        build(True), NSTEP, initial_states=[x.copy() for x in ics],
    )
    cpp_uncoupled = CppBackend().run_network(
        build(False), NSTEP, initial_states=[x.copy() for x in ics],
    )
    for (_, d_cp, c_cp), (_, d_uc, _) in zip(cpp_empty, cpp_uncoupled):
        assert np.all(np.isfinite(d_cp))
        assert np.all(np.isfinite(c_cp))
        np.testing.assert_allclose(d_cp, d_uc, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(cpp_empty[1][2], 0.0, atol=1e-7)


def test_presigmoidal_dynamic_mixed_global_t_sweep_parity():
    """Mixed globalT=0/1 SIMD lanes match independent W=1 runs."""
    ics = _initial_states_pair()

    def build(global_t):
        A = _subnetwork("A", 3)
        B = _subnetwork("B", 4)
        # Use non-saturating G=1.5 so local vs global threshold diverges
        # measurably (default G=60 saturates tanh to 1.0 for both).
        proj = _projection(
            A, B, PreSigmoidal(dynamic=True, globalT=global_t, G=np.array([1.5])),
            source_cvar=(0, 1), target_cvar=(0,),
        )
        ns = NetworkSet(subnets=[A, B], projections=[proj])
        ns.configure()
        return ns

    # Lane 0 has globalT=0, lane 1 has globalT=1 (catches lane-0-only check
    # and confirms per-lane threshold selection).
    sweep_vals = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    desc = [{"type": "cfun", "projection": "A_to_B", "param_idx": 5}]
    cpp_backend = CppBackend()
    sweep_out = cpp_backend.run_sweep(
        build(False), sweep_vals, nstep=NSTEP,
        initial_states=[x.copy() for x in ics],
        sweep_descriptor=desc,
    )
    ref_local = cpp_backend.run_network(
        build(False), NSTEP, initial_states=[x.copy() for x in ics],
    )
    ref_global = cpp_backend.run_network(
        build(True), NSTEP, initial_states=[x.copy() for x in ics],
    )

    np.testing.assert_allclose(
        sweep_out[0][1][1], ref_local[1][1], rtol=1e-4, atol=1e-5,
    )
    np.testing.assert_allclose(
        sweep_out[0][1][2], ref_local[1][2], rtol=1e-4, atol=1e-5,
    )
    np.testing.assert_allclose(
        sweep_out[1][1][1], ref_global[1][1], rtol=1e-4, atol=1e-5,
    )
    np.testing.assert_allclose(
        sweep_out[1][1][2], ref_global[1][2], rtol=1e-4, atol=1e-5,
    )
    assert np.max(np.abs(sweep_out[0][1][2] - sweep_out[1][1][2])) > 1e-4


@pytest.mark.parametrize(
    "cfun",
    [
        Linear(a=np.array([0.8]), b=np.array([0.05])),
        Difference(a=np.array([0.9])),
    ],
)
def test_n_modes_gt_8_parity(cfun):
    """n_modes = 10 (> 8 stack cap) matches pure-Python NetworkSet without dropping modes."""
    n_modes = 10
    rng = np.random.RandomState(23)
    ic_a = rng.uniform(0.1, 0.5, (2, 3, n_modes)).astype(np.float64)
    ic_b = rng.uniform(0.1, 0.5, (2, 4, n_modes)).astype(np.float64)
    # Give modes 8 and 9 distinct amplitude so dropping them is detectable.
    ic_a[:, :, 8] += 0.8
    ic_a[:, :, 9] += 1.4
    ic_b[:, :, 8] -= 0.4
    ic_b[:, :, 9] -= 0.9
    ics = [ic_a, ic_b]

    mm = np.eye(n_modes, dtype=np.int_)
    mm[8, 0] = 1
    mm[9, 9] = 2

    def build():
        A = _mm_subnetwork("A", 3, n_modes)
        B = _mm_subnetwork("B", 4, n_modes)
        proj = _projection(A, B, cfun, source_cvar=(0,), target_cvar=(0,))
        proj.mode_map = mm
        ns = NetworkSet(subnets=[A, B], projections=[proj])
        ns.configure()
        return ns

    py_out = run_python_network(build(), NSTEP, initial_states=[x.copy() for x in ics])
    cpp_out = CppBackend().run_network(
        build(), NSTEP, initial_states=[x.copy() for x in ics],
    )
    _assert_close(py_out, cpp_out, check_ctavg=True)
    assert np.max(np.abs(cpp_out[1][2][:, 0, :, 8])) > 1e-3
    assert np.max(np.abs(cpp_out[1][2][:, 0, :, 9])) > 1e-3


@pytest.mark.parametrize("global_t", [False, True], ids=["localT", "globalT"])
def test_presigmoidal_classic_dynamic_vs_mosaic_dynamic(global_t):
    n_steps = 40
    sim_len = n_steps * PS_DT

    conn_probe = make_connectivity(PS_WEIGHTS_4, PS_DELAY_STEPS_4, PS_DT)
    conn_probe.set_idelays(PS_DT)
    horizon = int(conn_probe.horizon)
    assert horizon == 4

    ic = _make_mpr_ps_ic(horizon)

    def _build_ps_sim(cr=0.8, cv=0.6):
        conn = make_connectivity(PS_WEIGHTS_4, PS_DELAY_STEPS_4, PS_DT)
        model = models.MontbrioPazoRoxin(
            cr=np.array([cr]),
            cv=np.array([cv]),
            variables_of_interest=("r", "V"),
        )
        cfun = coupling.PreSigmoidal(
            H=np.array([0.5]),
            Q=np.array([1.0]),
            G=np.array([1.2]),
            P=np.array([1.0]),
            theta=np.array([0.5]),
            dynamic=True,
            globalT=global_t,
        )
        sim = ClassicSimulator(
            connectivity=conn,
            model=model,
            coupling=cfun,
            integrator=integrators.HeunDeterministic(dt=PS_DT),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=PS_PERIOD)],
            simulation_length=sim_len,
        ).configure()
        return sim

    sim_ref = _build_ps_sim(cr=0.8, cv=0.6)
    sim_ir = _build_ps_sim(cr=0.8, cv=0.6)
    sim_no_c1 = _build_ps_sim(cr=0.8, cv=0.0)

    net_spec, mon_specs, _ = lower_classic_simulator(sim_ir, n_steps=n_steps)
    assert (
        net_spec.projections[0].coupling_kind
        == ir.CouplingKind.PreSigmoidalClassicDynamic
    )
    assert len(net_spec.projections[0].coupling_params) == 6
    assert float(net_spec.projections[0].coupling_params[5]) == (
        1.0 if global_t else 0.0
    )

    ref_out = sim_ref.run(n_steps=n_steps)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps)
    no_c1_out = run_classic_slice(sim_no_c1, n_steps=n_steps)

    for mi, ((t_ref, y_ref), (t_ir, y_ir)) in enumerate(zip(ref_out, ir_out)):
        np.testing.assert_array_equal(t_ir, t_ref)
        assert y_ir.shape == y_ref.shape
        np.testing.assert_allclose(
            y_ir,
            y_ref,
            rtol=5e-4,
            atol=5e-4,
            err_msg=f"PreSigmoidalClassicDynamic (globalT={global_t}) monitor {mi} mismatch",
        )

    np.testing.assert_allclose(
        sim_ir.current_state, sim_ref.current_state, rtol=5e-4, atol=5e-4
    )
    np.testing.assert_allclose(
        sim_ir.history.buffer, sim_ref.history.buffer, rtol=5e-4, atol=5e-4
    )

    # Confirm c_1 (via cv=0.6) materially affects the trajectory.
    diff_c1 = np.max(np.abs(ir_out[0][1] - no_c1_out[0][1]))
    assert diff_c1 > 1e-3, (
        f"Expected c_1 to actively affect MPR trajectory (globalT={global_t}), "
        f"got diff={diff_c1}"
    )

    # Run PreSigmoidalMosaicDynamic on the exact same missing-self-edge graph
    # and initial conditions, proving the two operators are genuinely distinct.
    sim_mos_seed = _build_ps_sim(cr=0.8, cv=0.6)
    mos_spec, mos_mon_specs, _ = lower_classic_simulator(sim_mos_seed, n_steps=n_steps)
    mos_projs = list(mos_spec.projections)
    mos_projs[0].coupling_kind = ir.CouplingKind.PreSigmoidalMosaicDynamic
    mos_spec.projections = mos_projs
    mos_net = ir.compile_network(mos_spec)
    mos_plan = ir.plan_monitors(mos_net, mos_mon_specs)
    mos_runner = ir.IrRunner(mos_net, mos_plan)
    mos_runner.set_initial_history(
        0,
        np.ascontiguousarray(sim_mos_seed.history.buffer, dtype=np.float32),
        np.ascontiguousarray(sim_mos_seed.current_state, dtype=np.float32),
        int(sim_mos_seed.current_step),
        stim_step_init=0,
        hist_is_cvars_only=True,
        classic_circular=True,
    )
    mos_out = mos_runner.run(n_steps)

    diff_mos = np.max(np.abs(ir_out[0][1] - mos_out[0][1]))
    assert diff_mos > 1e-3, (
        f"Expected PreSigmoidalMosaicDynamic to differ from "
        f"PreSigmoidalClassicDynamic (globalT={global_t}), got diff={diff_mos}"
    )


def test_presigmoidal_static_mosaic_parity():
    import scipy.sparse as sp
    from tvb.simulator.mosaic.network import NetworkSet
    from tvb.simulator.mosaic.subnetwork import Subnetwork
    from tvb.simulator.mosaic.intra_projection import IntraProjection
    from tvb.simulator.mosaic.coupling import PreSigmoidal as MosaicPreSigmoidal
    from tvb.simulator.backend.cpp.ir_adapters import (
        lower_mosaic_network,
        run_mosaic_slice,
    )

    n_steps = 30
    x0 = np.array(
        [[[0.18], [0.32], [0.44], [0.26]], [[-0.95], [-0.55], [-0.35], [-0.75]]],
        dtype=np.float64,
    )
    speed = 1.0
    lengths = PS_DELAY_STEPS_4 * speed * PS_DT

    def _build_ns():
        model = models.MontbrioPazoRoxin(
            cr=np.array([0.7]),
            cv=np.array([0.4]),
            variables_of_interest=("r", "V"),
        )
        cfun = MosaicPreSigmoidal(
            H=np.array([0.5]),
            Q=np.array([1.0]),
            G=np.array([1.2]),
            P=np.array([1.0]),
            theta=np.array([0.3]),
            dynamic=False,
        )
        proj = IntraProjection(
            source_cvar=np.array([0], dtype=np.int64),
            target_cvar=np.array([0], dtype=np.int64),
            weights=sp.csr_matrix(PS_WEIGHTS_4),
            lengths=sp.csr_matrix(lengths),
            cv=speed,
            dt=PS_DT,
            cfun=cfun,
        )
        sn = Subnetwork(
            name="mpr",
            model=model,
            nnodes=4,
            node_indices=np.arange(4, dtype=np.int64),
            scheme=integrators.HeunDeterministic(dt=PS_DT),
            projections=[proj],
        )
        ns = NetworkSet(subnets=[sn], projections=[])
        ns.configure()
        return ns

    ns_ref = _build_ns()
    ns_ir = _build_ns()

    net_spec, _ = lower_mosaic_network(ns_ir, monitors=[monitors.Raw()])
    assert net_spec.projections[0].coupling_kind == ir.CouplingKind.PreSigmoidal

    from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator
    sim_ref = MosaicSimulator(
        nets=ns_ref,
        monitors=[monitors.Raw()],
        simulation_length=n_steps * PS_DT,
    )
    sim_ref.configure()
    ref_out = sim_ref.run(initial_conditions=[x0.copy()])
    ir_out = run_mosaic_slice(
        ns_ir, nstep=n_steps, initial_states=[x0.copy()], monitors=[monitors.Raw()]
    )

    t_ref, y_ref = ref_out[0]
    t_ir, y_ir = ir_out[0]
    np.testing.assert_allclose(t_ir, t_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(y_ir, y_ref, rtol=5e-4, atol=5e-4)


def test_spatialized_coupling_params_rejected_and_auto_fallback():
    """Verify heterogeneous per-node coupling params fail fast on cpp and fall back on auto."""
    dt = 0.1
    conn_probe = make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    ic = np.full((int(conn_probe.horizon), 1, 3, 1), 0.5, dtype=np.float64)

    def _build(backend: str):
        return ClassicSimulator(
            connectivity=make_connectivity(dt=dt),
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(
                a=np.array([[0.1], [0.2], [0.3]]), b=np.array([0.0])
            ),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw()],
            simulation_length=1.0,
            backend=backend,
        ).configure()

    sim_py = _build("python")
    supported, reasons = check_classic_cpp_support(sim_py)
    assert supported is False
    assert reasons

    sim_cpp = _build("cpp")
    with pytest.raises(NotImplementedError):
        sim_cpp.run(n_steps=10)

    sim_auto = _build("auto")
    [(t_py, y_py)] = sim_py.run(n_steps=10)
    [(t_auto, y_auto)] = sim_auto.run(n_steps=10)
    assert sim_auto.last_run_diagnostics["executor"] == "python"
    assert sim_auto.last_run_diagnostics["fallback_reason"]
    np.testing.assert_array_equal(t_auto, t_py)
    np.testing.assert_array_equal(y_auto, y_py)


def test_coupling_subclass_rejected_and_falls_back_cleanly():
    class MyLinear(coupling.Linear):
        def post(self, gx):
            return 3.0 * super().post(gx) + 0.25

    conn = _make_conn(n=3, dt=0.05)
    m = models.Generic2dOscillator()
    m.configure()
    ic = _make_ic(m, 3, int(conn.horizon), seed=101)

    sim_py = _make_classic_sim(conn=_make_conn(n=3, dt=0.05), model=models.Generic2dOscillator(),
                               coup=MyLinear(a=np.array([0.05])), ic=ic.copy(), backend="python")
    sim_auto = _make_classic_sim(conn=_make_conn(n=3, dt=0.05), model=models.Generic2dOscillator(),
                                 coup=MyLinear(a=np.array([0.05])), ic=ic.copy(), backend="auto")

    ok, reasons = ir_adapters.check_classic_cpp_support(sim_auto)
    assert ok is False
    assert any("MyLinear" in r or "subclass" in r.lower() for r in reasons), reasons

    [(t_py, y_py)] = sim_py.run(n_steps=8)
    [(t_au, y_au)] = sim_auto.run(n_steps=8)
    assert sim_auto.last_run_diagnostics["executor"] == "python"
    np.testing.assert_allclose(t_au, t_py)
    np.testing.assert_allclose(y_au, y_py)


def test_presigmoidal_dynamic_1cvar_and_afferent_voi_guards():
    # PreSigmoidal(dynamic=True) on 1-cvar model must be rejected cleanly (no IndexError)
    sim_auto = _make_classic_sim(
        model=models.Generic2dOscillator(),
        coup=coupling.PreSigmoidal(dynamic=True),
        backend="auto",
    )
    ok, reasons = ir_adapters.check_classic_cpp_support(sim_auto)
    assert ok is False
    assert any("PreSigmoidal" in r or "cvar" in r for r in reasons), reasons

    # Out-of-range AfferentCoupling variables_of_interest must be rejected cleanly
    mon_bad_aff = monitors.AfferentCoupling(variables_of_interest=np.array([5], dtype=int))
    sim_aff = _make_classic_sim(
        model=models.Generic2dOscillator(),
        mons=[mon_bad_aff],
        backend="auto",
    )
    ok_aff, reasons_aff = ir_adapters.check_classic_cpp_support(sim_aff)
    assert ok_aff is False
    assert reasons_aff


def test_sigmoidal_jansen_rit_afferent_coupling_multicvar_parity():
    dt = 0.1
    conn = _make_conn(n=3, dt=dt, delay_steps=1)
    m = models.JansenRit()
    m.configure()
    ic = _make_ic(m, 3, int(conn.horizon), seed=203)

    sim_py = _make_classic_sim(
        conn=_make_conn(n=3, dt=dt, delay_steps=1),
        model=models.JansenRit(),
        coup=coupling.SigmoidalJansenRit(a=np.array([0.5])),
        integ=integrators.HeunDeterministic(dt=dt),
        mons=[monitors.Raw(), monitors.AfferentCoupling()],
        ic=ic.copy(),
        backend="python",
        dt=dt,
    )
    sim_cpp = _make_classic_sim(
        conn=_make_conn(n=3, dt=dt, delay_steps=1),
        model=models.JansenRit(),
        coup=coupling.SigmoidalJansenRit(a=np.array([0.5])),
        integ=integrators.HeunDeterministic(dt=dt),
        mons=[monitors.Raw(), monitors.AfferentCoupling()],
        ic=ic.copy(),
        backend="auto",
        dt=dt,
    )
    (t_r_py, y_r_py), (t_a_py, y_a_py) = sim_py.run(n_steps=12)
    (t_r_cp, y_r_cp), (t_a_cp, y_a_cp) = sim_cpp.run(n_steps=12)
    assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
    assert y_a_cp.shape == y_a_py.shape
    assert y_a_cp.shape[1] == len(m.cvar) == 2
    np.testing.assert_allclose(y_r_cp, y_r_py, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(y_a_cp, y_a_py, rtol=1e-4, atol=1e-4)


def test_presigmoidal_dynamic_over2_cvar_fallback():
    dt = 0.05
    for model_cls in (models.CoombesByrne, models.EpileptorRestingState):
        conn_py = _make_conn(n=3, dt=dt, delay_steps=1)
        conn_au = _make_conn(n=3, dt=dt, delay_steps=1)
        m0 = model_cls()
        m0.configure()
        ic = _make_ic(m0, 3, int(conn_py.horizon), seed=301)

        sim_py = _make_classic_sim(
            conn=conn_py,
            model=model_cls(),
            coup=coupling.PreSigmoidal(dynamic=True),
            integ=integrators.HeunDeterministic(dt=dt),
            mons=[monitors.Raw()],
            ic=ic.copy(),
            backend="python",
            dt=dt,
        )
        sim_au = _make_classic_sim(
            conn=conn_au,
            model=model_cls(),
            coup=coupling.PreSigmoidal(dynamic=True),
            integ=integrators.HeunDeterministic(dt=dt),
            mons=[monitors.Raw()],
            ic=ic.copy(),
            backend="auto",
            dt=dt,
        )
        ok, reasons = ir_adapters.check_classic_cpp_support(sim_au)
        assert ok is False, f"{model_cls.__name__} with PreSigmoidal(dynamic=True) must fall back"
        assert any("PreSigmoidal" in r for r in reasons), reasons

        [(t_au, y_au)] = sim_au.run(n_steps=6)
        assert sim_au.last_run_diagnostics["executor"] == "python"
        if model_cls is models.CoombesByrne:
            # CoombesByrne.dfun only indexes coupling[0, :], so Python is deterministic;
            # EpileptorRestingState._numba_dfun reads c_[2] past PreSigmoidal's 2-channel output.
            [(t_py, y_py)] = sim_py.run(n_steps=6)
            np.testing.assert_allclose(t_au, t_py, rtol=1e-7, atol=1e-7)
            np.testing.assert_allclose(y_au, y_py, rtol=1e-7, atol=1e-7)
