# -*- coding: utf-8 -*-
"""Classic ``tvb.simulator.simulator.Simulator`` C++ parity, capability checks, streaming, and H5 persistence.

Covers:
- Default simulator attributes, auto-backend dispatch, diagnostics, and strict rejection matrix.
- Deterministic, stochastic (white and coloured OU), streaming, closed-loop mutation, and H5 round-trip parity.
- All 30 stock neural mass models in ``classic_compat`` float32 vs Python float64.
- Capability probe edge guards, custom hook refusal, stimulus patterns, run ownership, and zero-step logging.
"""

from __future__ import annotations

import copy
import gc
import json
import logging

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import (
    connectivity,
    cortex,
    equations,
    local_connectivity,
    patterns,
    region_mapping,
    surfaces,
)
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.projections import ProjectionSurfaceMEG
from tvb.datatypes.region_mapping import RegionMapping
from tvb.datatypes.sensors import SensorsMEG
from tvb.simulator import coupling, integrators, models, monitors, noise, simulator
from tvb.simulator.backend.ref import ReferenceBackend
from tvb.simulator.models import ModelsEnum
from tvb.simulator.simulator import Simulator as ClassicSimulator

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")
if not hasattr(_cpp, "ir"):
    pytest.skip(
        "_cpp.ir submodule not available in this build",
        allow_module_level=True,
    )

ir = _cpp.ir

from tvb.simulator.backend.cpp import ir_adapters
from tvb.simulator.backend.cpp.ir_adapters import (
    _extract_sv_bounds,
    check_classic_cpp_support,
)

from ._cpp_helpers import (
    ASYM_WEIGHTS_3,
    DELAY_STEPS_3,
    assert_mt_state_equal,
    install_euclidean_geodesic_fallback,
    make_connectivity,
)


_REG_WEIGHTS_3 = np.array(
    [
        [0.0, 0.45, 0.20],
        [0.50, 0.0, 0.30],
        [0.15, 0.55, 0.0],
    ],
    dtype=np.float64,
)


_REG_DELAY_STEPS_3 = np.array(
    [
        [0.0, 1.0, 3.0],
        [2.0, 0.0, 1.0],
        [3.0, 2.0, 0.0],
    ],
    dtype=np.float64,
)


def _make_reg_connectivity(
    weights=_REG_WEIGHTS_3,
    delay_steps=_REG_DELAY_STEPS_3,
    dt: float = 0.05,
    speed: float = 1.0,
) -> Connectivity:
    return make_connectivity(
        weights=weights,
        delay_steps=delay_steps,
        dt=dt,
        speed=speed,
        cortical=False,
    )


def _make_oriented_connectivity(
    weights=ASYM_WEIGHTS_3,
    delay_steps=DELAY_STEPS_3,
    dt: float = 0.1,
    speed: float = 1.0,
) -> Connectivity:
    n = int(np.asarray(weights).shape[0])
    return make_connectivity(
        weights=weights,
        delay_steps=delay_steps,
        dt=dt,
        speed=speed,
        cortical=True,
        orientations=np.tile(np.array([[0.0, 0.0, 1.0]]), (n, 1)),
    )


def _make_g2d_ic(horizon: int, n_nodes: int = 3) -> np.ndarray:
    base_v = np.linspace(-0.85, -0.35, n_nodes, dtype=np.float64)
    base_w = np.linspace(0.35, 0.75, n_nodes, dtype=np.float64)
    ic = np.zeros((horizon, 2, n_nodes, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = base_v + 0.03 * t
        ic[t, 1, :, 0] = base_w - 0.02 * t
    return ic.astype(np.float32).astype(np.float64)


def _make_mpr_ic(horizon: int, n_nodes: int = 3) -> np.ndarray:
    base_r = np.linspace(0.20, 0.45, n_nodes, dtype=np.float64)
    base_v = np.linspace(-0.90, -0.40, n_nodes, dtype=np.float64)
    ic = np.zeros((horizon, 2, n_nodes, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = base_r + 0.015 * t
        ic[t, 1, :, 0] = base_v + 0.025 * t
    return ic.astype(np.float32).astype(np.float64)


class _CustomLinearModel(models.Linear):
    def dfun(self, state_variables, coupling, local_coupling=0.0):
        return super().dfun(state_variables, coupling, local_coupling)


class _CustomLinearCoupling(coupling.Linear):
    def __call__(self, step, history):
        return super().__call__(step, history)


class _CustomRawMonitor(monitors.Raw):
    def record(self, step, state):
        return super().record(step, state)


class _CustomHeunIntegrator(integrators.HeunDeterministic):
    def scheme(self, X, dfun, coupling=0.0, local_coupling=0.0, stimulus=0.0):
        return super().scheme(
            X, dfun, coupling=coupling, local_coupling=local_coupling, stimulus=stimulus
        )


_MULTIMODEL_CLASSIC_MATRIX = [
    ("Linear", 0.05, 0.05, 2e-4, 2e-4),
    ("Generic2dOscillator", 0.05, 0.05, 5e-4, 2e-4),
    ("JansenRit", 0.02, 0.02, 2e-3, 1e-3),
    ("MontbrioPazoRoxin", 0.01, 0.02, 2e-3, 2e-4),
    ("WilsonCowan", 0.05, 0.05, 5e-4, 2e-4),
    ("Kuramoto", 0.05, 0.05, 5e-4, 2e-4),
    ("ReducedWongWang", 0.05, 0.05, 5e-4, 2e-4),
    ("Epileptor", 0.02, 0.05, 2e-3, 5e-4),
    ("ZerlautAdaptationFirstOrder", 0.05, 0.05, 2e-3, 2e-4),
    ("KIonEx", 0.005, 0.01, 2e-3, 1e-3),
]


_MULTIMODEL_INTERIOR_OVERRIDES = {
    "JansenRit": {"y0": 0.12, "y1": 12.0, "y2": 8.0, "y3": 0.4, "y4": 2.5, "y5": 6.0},
    "Epileptor": {"x1": -1.1, "y1": -4.0, "z": 3.2, "x2": -0.6, "y2": 0.5, "g": -0.1},
    "ZerlautAdaptationFirstOrder": {
        "E": 0.025, "I": 0.035, "W_e": 25.0, "W_i": 5.0, "ou_drift": 0.02,
    },
    "KIonEx": {"x": 0.35, "V": -58.0, "n": 0.35, "DKi": -3.5, "Kg": -11.0},
}


def _make_model_interior_ic(model, horizon: int, n_nodes: int = 3) -> np.ndarray:
    name = type(model).__name__
    n_svar = int(model.nvar)
    n_modes = int(getattr(model, "number_of_modes", 1))
    sv_names = tuple(str(s) for s in model.state_variables)
    svr = dict(getattr(model, "state_variable_range", {}) or {})
    sv_lo, sv_hi = _extract_sv_bounds(model, n_svar)
    overrides = _MULTIMODEL_INTERIOR_OVERRIDES.get(name, {})

    x0 = np.empty((n_svar, n_nodes, n_modes), dtype=np.float64)
    for si, sv in enumerate(sv_names):
        if sv in overrides:
            base = float(overrides[sv])
            span = max(abs(base) * 0.12, 0.04)
        else:
            lo_r, hi_r = svr.get(sv, np.array([-0.5, 0.5]))
            lo_r, hi_r = float(lo_r), float(hi_r)
            base = 0.5 * (lo_r + hi_r)
            span = 0.2 * (hi_r - lo_r)

        for ni in range(n_nodes):
            for mi in range(n_modes):
                frac = ((ni + 1) / (n_nodes + 1) - 0.5) + 0.25 * (
                    (mi + 1) / (n_modes + 1) - 0.5
                )
                val = base + span * frac
                if sv_lo is not None and np.isfinite(sv_lo[si]):
                    lo_b = float(sv_lo[si])
                    margin = max(0.05, 0.05 * abs(base)) if abs(base) > 1e-3 else 1e-3
                    if sv_hi is not None and np.isfinite(sv_hi[si]):
                        hi_b = float(sv_hi[si])
                        margin = min(margin, 0.15 * (hi_b - lo_b))
                        val = float(np.clip(val, lo_b + margin, hi_b - margin))
                    else:
                        val = max(val, lo_b + margin)
                elif sv_hi is not None and np.isfinite(sv_hi[si]):
                    val = min(val, float(sv_hi[si]) - 0.05)
                x0[si, ni, mi] = val

    x0_f32 = x0.astype(np.float32).astype(np.float64)
    ic = np.empty((horizon, n_svar, n_nodes, n_modes), dtype=np.float64)
    for t in range(horizon):
        ic[t] = (x0_f32.astype(np.float32) * np.float32(1.0 + 0.01 * t)).astype(np.float64)
    return ic


_GAIN_MEG_3x3 = np.array(
    [
        [0.6, -0.2, 0.8],
        [-0.5, 0.9, 0.1],
        [0.3, 0.4, -0.7],
    ],
    dtype=np.float64,
)


_INTERIOR_STATE_OVERRIDES = {
    "KIonEx": {
        "x": 0.35,
        "V": -58.0,
        "n": 0.35,
        "DKi": -3.5,
        "Kg": -11.0,
    },
    "ZerlautAdaptationFirstOrder": {
        "E": 0.025,
        "I": 0.035,
        "W_e": 25.0,
        "W_i": 5.0,
        "ou_drift": 0.02,
    },
    "ZerlautAdaptationSecondOrder": {
        "E": 0.025,
        "I": 0.035,
        "C_ee": 1.5e-4,
        "C_ei": 4.0e-5,
        "C_ii": 1.5e-4,
        "W_e": 25.0,
        "W_i": 5.0,
        "ou_drift": 0.02,
    },
    "CerebellarMF": {
        "GrC": 500.0,
        "GoC": 5000.0,
        "MLI": 15000.0,
        "PC": 38000.0,
        "noise": 0.0,
    },
    "JansenRit": {
        "y0": 0.12,
        "y1": 12.0,
        "y2": 8.0,
        "y3": 0.4,
        "y4": 2.5,
        "y5": 6.0,
    },
    "ReducedWongWangExcInh": {
        "S_e": 0.25,
        "S_i": 0.20,
    },
    "Epileptor": {
        "x1": -1.1,
        "y1": -4.0,
        "z": 3.2,
        "x2": -0.6,
        "y2": 0.5,
        "g": -0.1,
    },
    "EpileptorCodim3": {
        "x": 0.5,
        "y": 0.02,
        "z": 0.08,
    },
    "EpileptorCodim3SlowMod": {
        "x": 0.5,
        "y": 0.02,
        "z": 0.05,
        "uA": 0.03,
        "uB": 0.04,
    },
    "GastSchmidtKnosche_SD": {
        "r": 0.5,
        "V": -0.8,
        "A": 0.15,
        "B": 0.05,
    },
    "GastSchmidtKnosche_SF": {
        "r": 0.5,
        "V": -0.8,
        "A": 0.15,
        "B": 0.05,
    },
}


def _make_interior_ic(
    model,
    n_nodes: int,
    horizon: int = 1,
    seed: int = 123,
) -> np.ndarray:
    """Build deterministic interior initial conditions ``(horizon, nvar, n_nodes, n_modes)``."""
    name = type(model).__name__
    n_svar = int(model.nvar)
    n_modes = int(getattr(model, "number_of_modes", 1))
    sv_names = tuple(str(s) for s in model.state_variables)
    svr = dict(getattr(model, "state_variable_range", {}) or {})
    sv_lo, sv_hi = _extract_sv_bounds(model, n_svar)
    overrides = _INTERIOR_STATE_OVERRIDES.get(name, {})

    rng = np.random.RandomState(seed)
    base_state = np.empty((n_svar, n_nodes, n_modes), dtype=np.float64)
    for si, sv in enumerate(sv_names):
        if sv in overrides:
            base = float(overrides[sv])
            span = max(abs(base) * 0.08, 0.02)
            if name in ("ZerlautAdaptationFirstOrder", "ZerlautAdaptationSecondOrder") and sv in ("C_ee", "C_ei", "C_ii"):
                span = 2e-5
            elif name == "CerebellarMF":
                span = base * 0.03 if sv != "noise" else 0.0
        else:
            lo_r, hi_r = svr.get(sv, np.array([-0.5, 0.5]))
            lo_r, hi_r = float(lo_r), float(hi_r)
            base = 0.5 * (lo_r + hi_r)
            span = 0.15 * (hi_r - lo_r)

        for ni in range(n_nodes):
            for mi in range(n_modes):
                jitter = rng.uniform(-0.5, 0.5) * span
                val = base + jitter
                if sv_lo is not None and np.isfinite(sv_lo[si]):
                    lo_b = float(sv_lo[si])
                    margin = max(1e-3, 0.05 * abs(base)) if abs(base) > 1e-3 else 1e-3
                    if sv_hi is not None and np.isfinite(sv_hi[si]):
                        hi_b = float(sv_hi[si])
                        margin = min(margin, 0.15 * (hi_b - lo_b))
                        val = float(np.clip(val, lo_b + margin, hi_b - margin))
                    else:
                        val = max(val, lo_b + margin)
                elif sv_hi is not None and np.isfinite(sv_hi[si]):
                    val = min(val, float(sv_hi[si]) - 0.05)
                base_state[si, ni, mi] = val

    ic = np.empty((horizon, n_svar, n_nodes, n_modes), dtype=np.float64)
    for t in range(horizon):
        ic[t] = base_state
    return ic.astype(np.float32).astype(np.float64)


def _make_meg_monitor(
    period: float,
    *,
    obsnoise=None,
    gain: np.ndarray = _GAIN_MEG_3x3,
    n_regions: int = 3,
    voi=(0,),
) -> monitors.MEG:
    n_sens = int(gain.shape[0])
    rm = RegionMapping(array_data=np.arange(n_regions, dtype=np.int32))
    sens = SensorsMEG(
        labels=np.array([f"m{i}" for i in range(n_sens)]),
        locations=np.eye(n_sens, 3, dtype=np.float64),
        orientations=np.eye(n_sens, 3, dtype=np.float64),
    )
    return monitors.MEG(
        period=period,
        sensors=sens,
        projection=ProjectionSurfaceMEG(projection_data=gain.copy()),
        region_mapping=rm,
        obsnoise=obsnoise,
        variables_of_interest=np.array(voi, dtype=int),
    )


def _make_uniform_conn(n=3, dt=0.05, delay_steps=1, weights=None):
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


def _make_uniform_ic(model, n_nodes, horizon, seed=42):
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


def _make_uniform_classic_sim(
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
        conn = _make_uniform_conn(n=3, dt=dt, delay_steps=1)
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


def _make_classic_linear_sim(
    *,
    backend: str = "python",
    n_nodes: int = 3,
    dt: float = 0.1,
    gamma: float = 0.0,
    weights: np.ndarray | None = None,
    tract_lengths: np.ndarray | None = None,
    cfun=None,
    stochastic: bool = False,
    ntau: float = 0.0,
    seed: int = 7,
    stimulus=None,
    mons=None,
    sim_len: float = 2.5,
    ic: np.ndarray | None = None,
):
    conn = connectivity.Connectivity()
    conn.weights = (
        np.zeros((n_nodes, n_nodes), dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    conn.tract_lengths = (
        np.zeros((n_nodes, n_nodes), dtype=np.float64)
        if tract_lengths is None
        else np.asarray(tract_lengths, dtype=np.float64)
    )
    conn.speed = np.array([1.0])
    conn.region_labels = np.array([f"R{i}" for i in range(n_nodes)])
    conn.centres = np.zeros((n_nodes, 3))
    conn.configure()

    if stochastic:
        nz = noise.Additive(
            nsig=np.array([0.2]),
            ntau=float(ntau),
            random_stream=np.random.RandomState(seed),
        )
        integ = integrators.EulerStochastic(dt=dt, noise=nz)
    else:
        integ = integrators.EulerDeterministic(dt=dt)

    sim = simulator.Simulator(
        model=models.Linear(gamma=np.array([gamma])),
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([1.0])) if cfun is None else cfun,
        integrator=integ,
        monitors=tuple(mons) if mons is not None else (monitors.Raw(),),
        stimulus=stimulus,
        simulation_length=sim_len,
        backend=backend,
    )
    if ic is not None:
        sim.initial_conditions = np.asarray(ic, dtype=np.float64).copy()
    sim.configure()
    return sim


def test_default_simulator_attributes_and_ref_backend():
    sim = ClassicSimulator()
    assert sim.backend == "auto"
    assert sim.scientific_profile == "classic_compat"
    assert sim.coupling_schedule == "once_per_step"
    assert sim.rng_mode == "numpy"
    assert isinstance(sim._ref_backend, ReferenceBackend)


@pytest.mark.parametrize("model_kind", ["Generic2dOscillator", "MontbrioPazoRoxin"])
def test_classic_cpp_vs_python_parity_and_diagnostics(model_kind):
    dt = 0.05 if model_kind == "Generic2dOscillator" else 0.01
    period = 5 * dt
    n_steps = 25
    sim_len = n_steps * dt

    conn_probe = _make_reg_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    assert horizon == 4

    ic = _make_g2d_ic(horizon) if model_kind == "Generic2dOscillator" else _make_mpr_ic(horizon)

    def _build(backend: str):
        conn = _make_reg_connectivity(dt=dt)
        if model_kind == "Generic2dOscillator":
            model = models.Generic2dOscillator(variables_of_interest=("V", "W"))
            cfun = coupling.Linear(a=np.array([0.08]), b=np.array([0.0]))
        else:
            model = models.MontbrioPazoRoxin(variables_of_interest=("r", "V"))
            cfun = coupling.Linear(a=np.array([0.05]), b=np.array([0.0]))

        mons = [
            monitors.Raw(),
            monitors.TemporalAverage(period=period),
            monitors.GlobalAverage(period=period),
            monitors.SpatialAverage(period=period, spatial_mask=np.array([0, 0, 1])),
            monitors.AfferentCoupling(),
        ]
        return ClassicSimulator(
            connectivity=conn,
            model=model,
            coupling=cfun,
            integrator=integrators.HeunDeterministic(dt=dt),
            monitors=mons,
            initial_conditions=ic.copy(),
            simulation_length=sim_len,
            backend=backend,
        ).configure()

    sim_py = _build("python")
    sim_cpp = _build("cpp")

    out_py = sim_py.run(n_steps=n_steps)
    out_cpp = sim_cpp.run(n_steps=n_steps)

    assert len(out_cpp) == len(out_py) == 5
    for mi, ((t_py, y_py), (t_cpp, y_cpp)) in enumerate(zip(out_py, out_cpp)):
        np.testing.assert_allclose(
            t_cpp, t_py, rtol=1e-12, atol=1e-12,
            err_msg=f"{model_kind} monitor {mi} timestamp mismatch",
        )
        assert y_cpp.shape == y_py.shape
        assert np.all(np.isfinite(y_cpp))
        np.testing.assert_allclose(
            y_cpp, y_py, rtol=5e-4, atol=5e-4,
            err_msg=f"{model_kind} monitor {mi} data mismatch",
        )

    diag_cpp = sim_cpp.last_run_diagnostics
    assert diag_cpp["requested_backend"] == "cpp"
    assert diag_cpp["executor"] == "cpp"
    assert diag_cpp["scientific_profile"] == "classic_compat"
    assert diag_cpp["coupling_schedule"] == "once_per_step"
    assert diag_cpp["state_precision"] == "float32"
    assert diag_cpp["rng"] == "none"
    assert isinstance(diag_cpp["isa"], str) and len(diag_cpp["isa"]) > 0
    assert diag_cpp["fallback_reason"] is None
    assert diag_cpp["unsupported_reasons"] == []

    diag_py = sim_py.last_run_diagnostics
    assert diag_py["requested_backend"] == "python"
    assert diag_py["executor"] == "python"
    assert diag_py["scientific_profile"] == "classic_compat"
    assert diag_py["coupling_schedule"] == "once_per_step"
    assert diag_py["state_precision"] == "float64"
    assert diag_py["fallback_reason"] is None


def test_auto_backend_selects_cpp_when_supported():
    dt = 0.05
    n_steps = 15
    conn_probe = _make_reg_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    ic = _make_g2d_ic(int(conn_probe.horizon))

    def _build(backend: str):
        return ClassicSimulator(
            connectivity=_make_reg_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.08])),
            integrator=integrators.HeunDeterministic(dt=dt),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=5 * dt)],
            initial_conditions=ic.copy(),
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    sim_cpp = _build("cpp")
    sim_auto = _build("auto")

    supported, reasons = check_classic_cpp_support(sim_auto)
    assert supported is True
    assert reasons == []

    out_cpp = sim_cpp.run(n_steps=n_steps)
    out_auto = sim_auto.run(n_steps=n_steps)

    diag = sim_auto.last_run_diagnostics
    assert diag["requested_backend"] == "auto"
    assert diag["executor"] == "cpp"
    assert diag["state_precision"] == "float32"
    assert diag["fallback_reason"] is None
    assert diag["unsupported_reasons"] == []
    assert isinstance(diag["isa"], str) and len(diag["isa"]) > 0

    for (t_c, y_c), (t_a, y_a) in zip(out_cpp, out_auto):
        np.testing.assert_array_equal(t_a, t_c)
        np.testing.assert_array_equal(y_a, y_c)


@pytest.mark.parametrize(
    "case_id",
    [
        "dopri5",
        "dop853",
        "vode",
        "custom_model_dfun",
        "custom_coupling_call",
        "custom_monitor_record",
        "custom_integrator_scheme",
        "unsupported_monitor_progress_logger",
        "presigmoidal_static_classic_compat",
        "per_stage_rk4",
    ],
)
def test_rejection_matrix_strict_cpp_and_auto_fallback(case_id):
    dt = 0.05
    n_steps = 4
    conn_probe = _make_reg_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    ic_1 = np.full((horizon, 1, 3, 1), 0.25, dtype=np.float64)

    def _build_case(backend: str):
        conn = _make_reg_connectivity(dt=dt)
        model = models.Linear(gamma=np.array([-0.5]))
        cfun = coupling.Linear(a=np.array([0.2]))
        integ = integrators.HeunDeterministic(dt=dt)
        mons = [monitors.Raw()]
        sched = "once_per_step"

        if case_id == "dopri5":
            integ = integrators.Dopri5(dt=dt)
        elif case_id == "dop853":
            integ = integrators.Dop853(dt=dt)
        elif case_id == "vode":
            integ = integrators.VODE(dt=dt)
        elif case_id == "custom_model_dfun":
            model = _CustomLinearModel(gamma=np.array([-0.5]))
        elif case_id == "custom_coupling_call":
            cfun = _CustomLinearCoupling(a=np.array([0.2]))
        elif case_id == "custom_monitor_record":
            mons = [_CustomRawMonitor()]
        elif case_id == "custom_integrator_scheme":
            integ = _CustomHeunIntegrator(dt=dt)
        elif case_id == "unsupported_monitor_progress_logger":
            mons = [monitors.Raw(), monitors.ProgressLogger(period=2 * dt)]
        elif case_id == "presigmoidal_static_classic_compat":
            cfun = coupling.PreSigmoidal(
                H=np.array([0.5]),
                Q=np.array([1.0]),
                G=np.array([1.0]),
                P=np.array([1.0]),
                theta=np.array([0.2]),
                dynamic=False,
            )
        elif case_id == "per_stage_rk4":
            integ = integrators.RungeKutta4thOrderDeterministic(dt=dt)
            sched = "per_stage"
        else:
            raise AssertionError(f"Unhandled case_id {case_id}")

        return ClassicSimulator(
            connectivity=conn,
            model=model,
            coupling=cfun,
            integrator=integ,
            monitors=mons,
            initial_conditions=ic_1.copy(),
            simulation_length=n_steps * dt,
            backend=backend,
            scientific_profile="classic_compat",
            coupling_schedule=sched,
        ).configure()

    sim_cpp = _build_case("cpp")
    supported, reasons = check_classic_cpp_support(
        sim_cpp,
        profile=sim_cpp.scientific_profile,
        coupling_schedule=sim_cpp.coupling_schedule,
        rng_mode=sim_cpp.rng_mode,
    )
    assert supported is False, f"{case_id} should be reported unsupported"
    assert isinstance(reasons, list) and len(reasons) >= 1

    with pytest.raises(NotImplementedError):
        sim_cpp.run(n_steps=n_steps)

    if case_id == "per_stage_rk4":
        # Non-classic coupling_schedule='per_stage' must NEVER silently fall back
        # to the Python backend (which only implements once_per_step).
        sim_auto = _build_case("auto")
        with pytest.raises(NotImplementedError):
            sim_auto.run(n_steps=n_steps)
        return

    sim_py = _build_case("python")
    sim_auto = _build_case("auto")
    out_py = sim_py.run(n_steps=n_steps)
    out_auto = sim_auto.run(n_steps=n_steps)

    diag = sim_auto.last_run_diagnostics
    assert diag["requested_backend"] == "auto"
    assert diag["executor"] == "python"
    assert diag["state_precision"] == "float64"
    assert isinstance(diag["fallback_reason"], str) and len(diag["fallback_reason"]) > 0
    assert isinstance(diag["unsupported_reasons"], list) and len(diag["unsupported_reasons"]) >= 1

    # Raw output (index 0) must match Python reference identically.
    t_py, y_py = out_py[0]
    t_auto, y_auto = out_auto[0]
    np.testing.assert_allclose(t_auto, t_py, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(y_auto, y_py, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("ntau", [0.0, 0.5], ids=["white", "coloured_ou"])
def test_stochastic_heun_additive_white_and_coloured_continuation(ntau):
    dt = 0.05
    n_part1 = 16
    n_part2 = 16
    seed = 202611

    conn_probe = _make_reg_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    ic = _make_g2d_ic(int(conn_probe.horizon))

    def _build(backend: str, rng_mode: str = "numpy"):
        nz = noise.Additive(
            nsig=np.array([0.02, 0.015]),
            ntau=float(ntau),
            random_stream=np.random.RandomState(seed),
        )
        return ClassicSimulator(
            connectivity=_make_reg_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.08])),
            integrator=integrators.HeunStochastic(dt=dt, noise=nz),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=4 * dt)],
            initial_conditions=ic.copy(),
            simulation_length=(n_part1 + n_part2) * dt,
            backend=backend,
            rng_mode=rng_mode,
        ).configure()

    sim_py = _build("python")
    sim_cpp = _build("cpp", rng_mode="numpy")

    # Part 1
    out1_py = sim_py.run(n_steps=n_part1)
    out1_cpp = sim_cpp.run(n_steps=n_part1)

    diag1 = sim_cpp.last_run_diagnostics
    assert diag1["executor"] == "cpp"
    assert diag1["rng"] == "numpy_mt19937"
    assert diag1["state_precision"] == "float32"

    for (t_py, y_py), (t_cpp, y_cpp) in zip(out1_py, out1_cpp):
        np.testing.assert_allclose(t_cpp, t_py, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(y_cpp, y_py, rtol=5e-4, atol=5e-4)

    assert_mt_state_equal(
        sim_cpp.integrator.noise.random_stream.get_state(),
        sim_py.integrator.noise.random_stream.get_state(),
        msg=f"Part 1 ntau={ntau}",
    )
    if ntau > 0.0:
        np.testing.assert_allclose(
            sim_cpp.integrator.noise._eta,
            sim_py.integrator.noise._eta,
            rtol=1e-12,
            atol=1e-12,
        )

    # Part 2 continuation directly on the same Simulator instances
    out2_py = sim_py.run(n_steps=n_part2)
    out2_cpp = sim_cpp.run(n_steps=n_part2)

    for (t_py, y_py), (t_cpp, y_cpp) in zip(out2_py, out2_cpp):
        np.testing.assert_allclose(t_cpp, t_py, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(y_cpp, y_py, rtol=5e-4, atol=5e-4)

    assert_mt_state_equal(
        sim_cpp.integrator.noise.random_stream.get_state(),
        sim_py.integrator.noise.random_stream.get_state(),
        msg=f"Part 2 ntau={ntau}",
    )

    # Also verify philox rng_mode executes and reports philox4x32 in diagnostics.
    sim_philox = _build("cpp", rng_mode="philox")
    out_ph = sim_philox.run(n_steps=n_part1)
    assert sim_philox.last_run_diagnostics["executor"] == "cpp"
    assert sim_philox.last_run_diagnostics["rng"] == "philox4x32"
    assert np.all(np.isfinite(out_ph[0][1]))


def test_streaming_yield_parity_and_early_break_continuation():
    dt = 0.05
    period = 5 * dt  # istep = 5
    n_total = 20
    n_early = 3

    conn_probe = _make_reg_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    ic = _make_g2d_ic(horizon)

    def _build(backend: str):
        return ClassicSimulator(
            connectivity=_make_reg_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.08])),
            integrator=integrators.HeunDeterministic(dt=dt),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=period)],
            initial_conditions=ic.copy(),
            simulation_length=n_total * dt,
            backend=backend,
        ).configure()

    # 1. Full yield-for-yield streaming comparison
    sim_py_full = _build("python")
    sim_cpp_full = _build("cpp")

    yields_py = list(sim_py_full(n_steps=n_total))
    yields_cpp = list(sim_cpp_full(n_steps=n_total))

    assert len(yields_cpp) == len(yields_py) == n_total
    assert sim_cpp_full.last_run_diagnostics["executor"] == "cpp"

    for step_i, (row_py, row_cpp) in enumerate(zip(yields_py, yields_cpp)):
        assert len(row_cpp) == len(row_py) == 2
        for mi, (item_py, item_cpp) in enumerate(zip(row_py, row_cpp)):
            if item_py is None:
                assert item_cpp is None, f"step {step_i} mon {mi}: expected None"
            else:
                assert item_cpp is not None, f"step {step_i} mon {mi}: expected tuple"
                t_py, arr_py = item_py
                t_cpp, arr_cpp = item_cpp
                assert np.isclose(t_cpp, t_py, rtol=1e-12, atol=1e-12)
                assert arr_cpp.shape == arr_py.shape
                np.testing.assert_allclose(arr_cpp, arr_py, rtol=5e-4, atol=5e-4)

    # 2. Early break after 3 yields commits exact state & allows seamless continuation
    # (Classic Python Simulator only writes current_step/current_state on loop exit,
    #  so compare against a Python Simulator run for exactly n_early steps.)
    sim_py_early = _build("python")
    sim_cpp_early_cpp = _build("cpp")
    sim_cpp_early_py = _build("cpp")
    init_step = int(sim_cpp_early_cpp.current_step)

    list(sim_py_early(n_steps=n_early))

    early_rows_cpp = []
    for idx, row in enumerate(sim_cpp_early_cpp(n_steps=n_total)):
        early_rows_cpp.append(row)
        if idx == n_early - 1:
            break

    early_rows_py_cont = []
    for idx, row in enumerate(sim_cpp_early_py(n_steps=n_total)):
        early_rows_py_cont.append(row)
        if idx == n_early - 1:
            break

    assert sim_cpp_early_cpp.current_step == init_step + n_early
    assert sim_cpp_early_cpp.current_step == sim_py_early.current_step
    np.testing.assert_allclose(
        sim_cpp_early_cpp.current_state, sim_py_early.current_state, rtol=5e-4, atol=5e-4
    )
    np.testing.assert_allclose(
        sim_cpp_early_cpp.history.buffer, sim_py_early.history.buffer, rtol=5e-4, atol=5e-4
    )
    np.testing.assert_allclose(
        sim_cpp_early_cpp.monitors[1]._stock,
        sim_py_early.monitors[1]._stock,
        rtol=5e-4,
        atol=5e-4,
    )

    # Continue remaining 17 steps on C++ and on Python
    rem_cpp = sim_cpp_early_cpp.run(n_steps=n_total - n_early)
    assert sim_cpp_early_cpp.last_run_diagnostics["executor"] == "cpp"
    assert sim_cpp_early_cpp.current_step == sim_cpp_full.current_step

    sim_cpp_early_py.backend = "python"
    rem_py = sim_cpp_early_py.run(n_steps=n_total - n_early)
    assert sim_cpp_early_py.last_run_diagnostics["executor"] == "python"
    assert sim_cpp_early_py.current_step == sim_cpp_full.current_step

    def _combine_stream_and_run(early_rows, rem_out):
        combined = []
        for mi in range(2):
            ts_early = [r[mi][0] for r in early_rows if r[mi] is not None]
            ys_early = [r[mi][1] for r in early_rows if r[mi] is not None]
            t_rem, y_rem = rem_out[mi]
            if ts_early:
                t_all = np.concatenate([np.asarray(ts_early, dtype=np.float64), t_rem])
                y_all = np.concatenate([np.stack(ys_early, axis=0), y_rem], axis=0)
            else:
                t_all, y_all = t_rem, y_rem
            combined.append((t_all, y_all))
        return combined

    def _collect_full(yields_list):
        out = []
        for mi in range(2):
            ts = np.asarray([r[mi][0] for r in yields_list if r[mi] is not None], dtype=np.float64)
            ys = np.stack([r[mi][1] for r in yields_list if r[mi] is not None], axis=0)
            out.append((ts, ys))
        return out

    full_cpp = _collect_full(yields_cpp)
    full_py = _collect_full(yields_py)
    comb_cpp = _combine_stream_and_run(early_rows_cpp, rem_cpp)
    comb_cpp_then_py = _combine_stream_and_run(early_rows_py_cont, rem_py)

    for mi in range(2):
        np.testing.assert_array_equal(comb_cpp[mi][0], full_cpp[mi][0])
        np.testing.assert_array_equal(comb_cpp[mi][1], full_cpp[mi][1])
        np.testing.assert_allclose(comb_cpp_then_py[mi][0], full_py[mi][0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(comb_cpp_then_py[mi][1], full_py[mi][1], rtol=5e-4, atol=5e-4)


def test_classic_cpp_h5_write_reload_continue_round_trip(tmp_path):
    h5py = pytest.importorskip("h5py")
    dt = 0.0625
    period = 8 * dt  # istep = 8
    n_part1 = 13     # mid-window (13 % 8 == 5)
    n_part2 = 19
    n_total = n_part1 + n_part2  # 32 steps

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

    conn_probe = _make_reg_connectivity(weights, delay_steps, dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    assert horizon == 7

    ic_main = np.zeros((horizon, 1, 3, 1), dtype=np.float64)
    for t in range(horizon):
        ic_main[t, 0, :, 0] = np.array([0.2, -0.35, 0.6]) + 0.07 * t
    ic_decoy = np.full((horizon, 1, 3, 1), -9.5, dtype=np.float64)

    def _build_sim(ic_arr, backend: str):
        return ClassicSimulator(
            connectivity=_make_reg_connectivity(weights, delay_steps, dt),
            model=models.Linear(gamma=np.array([-0.45])),
            coupling=coupling.Linear(a=np.array([0.3]), b=np.array([0.02])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_arr.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=period)],
            simulation_length=n_total * dt,
            backend=backend,
        ).configure()

    sim_py_unsplit = _build_sim(ic_main, "python")
    py_unsplit_out = sim_py_unsplit.run(n_steps=n_total)

    sim_cpp_unsplit = _build_sim(ic_main, "cpp")
    cpp_unsplit_out = sim_cpp_unsplit.run(n_steps=n_total)
    assert sim_cpp_unsplit.last_run_diagnostics["executor"] == "cpp"

    # Part 1 via Simulator(backend="cpp").run()
    sim_a = _build_sim(ic_main, "cpp")
    part1_out = sim_a.run(n_steps=n_part1)
    assert sim_a.last_run_diagnostics["executor"] == "cpp"
    assert sim_a.current_step == (horizon - 1) + n_part1

    # Persist authoritative attributes using tvb_framework SimulationHistoryH5 schema
    h5_path = tmp_path / "m6_sim_history.h5"
    with h5py.File(h5_path, "w") as h5f:
        h5f.create_dataset("history", data=sim_a.history.buffer.copy())
        h5f.create_dataset("current_state", data=sim_a.current_state.copy())
        h5f.attrs["current_step"] = int(sim_a.current_step)
        monitor_names = []
        for idx, mon in enumerate(sim_a.monitors):
            h5f.create_dataset(f"monitor_stock_{idx + 1}", data=np.asarray(mon._stock))
            monitor_names.append(type(mon).__name__)
        h5f.attrs["monitor_names"] = json.dumps(monitor_names)

    # Fresh Simulator with decoy IC -> reload strictly from disk H5 -> continue Part 2
    sim_b = _build_sim(ic_decoy, "cpp")
    with h5py.File(h5_path, "r") as h5f:
        assert json.loads(h5f.attrs["monitor_names"]) == [type(m).__name__ for m in sim_b.monitors]
        sim_b.history.initialize(np.asarray(h5f["history"][()]))
        sim_b.current_step = int(h5f.attrs["current_step"])
        sim_b.current_state = np.asarray(h5f["current_state"][()]).copy()
        for idx, mon in enumerate(sim_b.monitors):
            mon._stock = np.asarray(h5f[f"monitor_stock_{idx + 1}"][()]).copy()

    part2_out = sim_b.run(n_steps=n_part2)
    assert sim_b.last_run_diagnostics["executor"] == "cpp"
    assert sim_b.current_step == sim_cpp_unsplit.current_step

    combined_out = [
        (np.concatenate([o1[0], o2[0]]), np.concatenate([o1[1], o2[1]], axis=0))
        for o1, o2 in zip(part1_out, part2_out)
    ]

    for mi, ((t_u, y_u), (t_c, y_c)) in enumerate(zip(cpp_unsplit_out, combined_out)):
        np.testing.assert_array_equal(t_c, t_u, err_msg=f"H5 mon {mi} time mismatch vs unsplit C++")
        np.testing.assert_array_equal(y_c, y_u, err_msg=f"H5 mon {mi} data mismatch vs unsplit C++")
    np.testing.assert_array_equal(sim_b.current_state, sim_cpp_unsplit.current_state)
    np.testing.assert_array_equal(sim_b.history.buffer, sim_cpp_unsplit.history.buffer)
    np.testing.assert_array_equal(sim_b.monitors[1]._stock, sim_cpp_unsplit.monitors[1]._stock)

    for mi, ((t_py, y_py), (t_c, y_c)) in enumerate(zip(py_unsplit_out, combined_out)):
        np.testing.assert_array_equal(t_c, t_py)
        np.testing.assert_allclose(y_c, y_py, rtol=3e-5, atol=3e-6)

    # Also test tvb_framework SimulationHistory/SimulationHistoryH5 if available
    try:
        from tvb.core.entities.file.simulator.simulation_history_h5 import (
            SimulationHistory,
            SimulationHistoryH5,
        )
    except ImportError:
        return

    fw_h5_path = str(tmp_path / "m6_sim_history_framework.h5")
    sim_hist_out = SimulationHistory()
    sim_hist_out.populate_from(sim_a)
    with SimulationHistoryH5(fw_h5_path) as fw_h5:
        fw_h5.store(sim_hist_out)

    sim_hist_in = SimulationHistory()
    with SimulationHistoryH5(fw_h5_path) as fw_h5:
        fw_h5.load_into(sim_hist_in)

    sim_c = _build_sim(ic_decoy, "cpp")
    sim_hist_in.fill_into(sim_c)
    part2_fw = sim_c.run(n_steps=n_part2)
    combined_fw = [
        (np.concatenate([o1[0], o2[0]]), np.concatenate([o1[1], o2[1]], axis=0))
        for o1, o2 in zip(part1_out, part2_fw)
    ]
    for (t_u, y_u), (t_f, y_f) in zip(cpp_unsplit_out, combined_fw):
        np.testing.assert_array_equal(t_f, t_u)
        np.testing.assert_array_equal(y_f, y_u)


@pytest.mark.parametrize(
    "model_name,dt,coupling_a,rtol,atol",
    _MULTIMODEL_CLASSIC_MATRIX,
    ids=[row[0] for row in _MULTIMODEL_CLASSIC_MATRIX],
)
def test_multimodel_classic_compat_float32_vs_python_float64(
    model_name, dt, coupling_a, rtol, atol
):
    n_steps = 20
    conn_probe = _make_reg_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    model_cls = ModelsEnum(model_name).get_class()
    m_probe = model_cls()
    m_probe.configure()
    ic = _make_model_interior_ic(m_probe, horizon=horizon, n_nodes=3)

    def _build(backend: str):
        m = model_cls()
        m.configure()
        return ClassicSimulator(
            connectivity=_make_reg_connectivity(dt=dt),
            model=m,
            coupling=coupling.Linear(a=np.array([coupling_a]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            monitors=[monitors.Raw()],
            initial_conditions=ic.copy(),
            simulation_length=n_steps * dt,
            backend=backend,
            scientific_profile="classic_compat",
        ).configure()

    sim_py = _build("python")
    sim_cpp = _build("cpp")

    (t_py, y_py), = sim_py.run(n_steps=n_steps)
    (t_cpp, y_cpp), = sim_cpp.run(n_steps=n_steps)

    diag = sim_cpp.last_run_diagnostics
    assert diag["executor"] == "cpp"
    assert diag["state_precision"] == "float32"
    assert diag["scientific_profile"] == "classic_compat"

    assert y_cpp.shape == y_py.shape
    assert np.all(np.isfinite(y_py)), f"{model_name}: Python non-finite"
    assert np.all(np.isfinite(y_cpp)), f"{model_name}: C++ non-finite"
    np.testing.assert_allclose(t_cpp, t_py, rtol=1e-12, atol=1e-12)

    # Check each observable VOI channel separately against its declared budget.
    for voi_idx in range(y_py.shape[1]):
        np.testing.assert_allclose(
            y_cpp[:, voi_idx],
            y_py[:, voi_idx],
            rtol=rtol,
            atol=atol,
            err_msg=f"{model_name} VOI {voi_idx} exceeded short-run float32 budget",
        )


def test_check_classic_cpp_support_unconfigured_and_invalid_edge_cases():
    """Verify check_classic_cpp_support rejects unconfigured & invalid classic configs."""
    dt = 0.1
    conn_probe = _make_oriented_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    ic_1 = np.full((int(conn_probe.horizon), 1, 3, 1), 0.3, dtype=np.float64)

    # 10a. Unconfigured Simulator (before .configure()).
    sim_unconf = ClassicSimulator(
        connectivity=_make_oriented_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(a=np.array([0.05])),
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=[monitors.Raw()],
        backend="cpp",
    )
    ok, reasons = check_classic_cpp_support(sim_unconf)
    assert ok is False and reasons

    # 10b. Out-of-range model.cvar.
    sim_bad_cvar = ClassicSimulator(
        connectivity=_make_oriented_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(a=np.array([0.05])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_1.copy(),
        monitors=[monitors.Raw()],
        backend="cpp",
    ).configure()
    sim_bad_cvar.model.cvar = np.array([99], dtype=np.int32)
    ok, reasons = check_classic_cpp_support(sim_bad_cvar)
    assert ok is False and reasons
    with pytest.raises(NotImplementedError):
        sim_bad_cvar.run(n_steps=2)

    # 10c. PreSigmoidal(dynamic=True) with len(cvar) < 2.
    sim_ps_1cvar = ClassicSimulator(
        connectivity=_make_oriented_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.PreSigmoidal(dynamic=True),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_1.copy(),
        monitors=[monitors.Raw()],
        backend="cpp",
    ).configure()
    ok, reasons = check_classic_cpp_support(sim_ps_1cvar)
    assert ok is False and reasons
    with pytest.raises(NotImplementedError):
        sim_ps_1cvar.run(n_steps=2)

    # 10d. PreSigmoidal(dynamic=True) with n_modes > 1.
    fhn_2cvar = models.ReducedSetFitzHughNagumo()
    fhn_2cvar.cvar = np.array([0, 2], dtype=np.int32)
    ic_fhn = np.full((int(conn_probe.horizon), 4, 3, 3), 0.1, dtype=np.float64)
    sim_ps_modes = ClassicSimulator(
        connectivity=_make_oriented_connectivity(dt=dt),
        model=fhn_2cvar,
        coupling=coupling.PreSigmoidal(dynamic=True),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_fhn.copy(),
        monitors=[monitors.Raw()],
        backend="cpp",
    ).configure()
    ok, reasons = check_classic_cpp_support(sim_ps_modes)
    assert ok is False and reasons
    with pytest.raises(NotImplementedError):
        sim_ps_modes.run(n_steps=2)

    # 10e. SigmoidalJansenRit with len(cvar) != 2.
    sim_sjr = ClassicSimulator(
        connectivity=_make_oriented_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.SigmoidalJansenRit(),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_1.copy(),
        monitors=[monitors.Raw()],
        backend="cpp",
    ).configure()
    ok, reasons = check_classic_cpp_support(sim_sjr)
    assert ok is False and reasons
    with pytest.raises(NotImplementedError):
        sim_sjr.run(n_steps=2)

    # 10f. Bold with dt = 5.0 > 4.0 (_interim_istep == 0).
    sim_bold_dt5 = ClassicSimulator(
        connectivity=_make_oriented_connectivity(dt=5.0),
        model=models.Linear(gamma=np.array([-0.05])),
        coupling=coupling.Linear(a=np.array([0.05])),
        integrator=integrators.HeunDeterministic(dt=5.0),
        monitors=[monitors.Bold(period=20.0, hrf_length=200.0)],
        backend="cpp",
    ).configure()
    ok, reasons = check_classic_cpp_support(sim_bold_dt5)
    assert ok is False and reasons
    with pytest.raises(NotImplementedError):
        sim_bold_dt5.run(n_steps=2)

    # 10g. Multiplicative(b=Gamma()) and Multiplicative(b=DoubleExponential()) (B23).
    for hrf_eq in (equations.Gamma(), equations.DoubleExponential()):
        nz_mul = noise.Multiplicative(nsig=np.array([0.01]))
        nz_mul.__dict__["b"] = hrf_eq
        sim_mul = ClassicSimulator(
            connectivity=_make_oriented_connectivity(dt=dt),
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.05])),
            integrator=integrators.HeunStochastic(dt=dt, noise=nz_mul),
            initial_conditions=ic_1.copy(),
            monitors=[monitors.Raw()],
            backend="cpp",
        ).configure()
        ok, reasons = check_classic_cpp_support(sim_mul)
        assert ok is False and reasons
        with pytest.raises(NotImplementedError):
            sim_mul.run(n_steps=2)


def test_check_classic_cpp_support_custom_hooks_shared_rng_and_bad_shapes(monkeypatch):
    """Verify check_classic_cpp_support rejects custom hooks, shared RNG, bad shapes, and ISA disable."""
    dt = 0.1
    conn_probe = _make_oriented_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    ic_1 = np.full((horizon, 1, 3, 1), 0.35, dtype=np.float64)
    ic_2 = np.full((horizon, 2, 3, 1), 0.25, dtype=np.float64)

    # 8a. Additive subclass overriding ONLY white() to return zeros.
    class _ZeroWhiteNoise(noise.Additive):
        def white(self, shape):
            return np.zeros(shape, dtype=np.float64)

    def _build_zero_white_sim(backend_name: str):
        return ClassicSimulator(
            connectivity=_make_oriented_connectivity(dt=dt),
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunStochastic(
                dt=dt,
                noise=_ZeroWhiteNoise(nsig=np.array([0.5]), noise_seed=17),
            ),
            initial_conditions=ic_1.copy(),
            monitors=[monitors.Raw()],
            simulation_length=6 * dt,
            backend=backend_name,
        ).configure()

    sim_zw_cpp = _build_zero_white_sim("cpp")
    ok, reasons = check_classic_cpp_support(sim_zw_cpp)
    assert ok is False and reasons
    with pytest.raises(NotImplementedError):
        sim_zw_cpp.run(n_steps=6)

    sim_zw_auto = _build_zero_white_sim("auto")
    [(t_zw_auto, y_zw_auto)] = sim_zw_auto.run(n_steps=6)
    [(t_zw_py, y_zw_py)] = _build_zero_white_sim("python").run(n_steps=6)
    assert sim_zw_auto.last_run_diagnostics["executor"] == "python"
    np.testing.assert_array_equal(t_zw_auto, t_zw_py)
    np.testing.assert_array_equal(y_zw_auto, y_zw_py)

    # 8b. StimuliRegion subclass overriding ONLY configure_time() to shift pulse.
    class _ShiftedStim(patterns.StimuliRegion):
        def configure_time(self, time):
            super().configure_time(time + 5.0)

    def _build_shifted_stim_sim(backend_name: str):
        conn = _make_oriented_connectivity(dt=dt)
        stim = _ShiftedStim(
            connectivity=conn,
            temporal=equations.PulseTrain(
                parameters={"onset": 5.2, "tau": 0.2, "T": 10.0, "amp": 3.0}
            ),
            weight=np.array([1.0, 0.5, 0.0]),
        )
        return ClassicSimulator(
            connectivity=conn,
            model=models.Linear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_1.copy(),
            stimulus=stim,
            monitors=[monitors.Raw()],
            simulation_length=6 * dt,
            backend=backend_name,
        ).configure()

    sim_st_auto = _build_shifted_stim_sim("auto")
    ok, reasons = check_classic_cpp_support(sim_st_auto)
    assert ok is False and reasons
    [(t_st_auto, y_st_auto)] = sim_st_auto.run(n_steps=6)
    [(t_st_py, y_st_py)] = _build_shifted_stim_sim("python").run(n_steps=6)
    assert sim_st_auto.last_run_diagnostics["executor"] == "python"
    np.testing.assert_array_equal(t_st_auto, t_st_py)
    np.testing.assert_array_equal(y_st_auto, y_st_py)

    # 8c. Simulator subclass overriding integrate_next_step.
    class _CustomStepSim(ClassicSimulator):
        def integrate_next_step(self, state, model, node_coupling, local_coupling, stimulus):
            return self.integrator.integrate(
                state, model, node_coupling, local_coupling, stimulus
            )

    sim_sub = _CustomStepSim(
        connectivity=_make_oriented_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_1.copy(),
        monitors=[monitors.Raw()],
        simulation_length=4 * dt,
        backend="auto",
    ).configure()
    ok, reasons = check_classic_cpp_support(sim_sub)
    assert ok is False and reasons
    sim_sub.run(n_steps=4)
    assert sim_sub.last_run_diagnostics["executor"] == "python"

    # 8d. Shared RandomState identity between integrator noise and monitor obsnoise.
    def _build_shared_rs_sim(backend_name: str):
        shared_rs = np.random.RandomState(42)
        nz_int = noise.Additive(nsig=np.array([0.05]), random_stream=shared_rs)
        nz_obs = noise.Additive(nsig=np.array([0.05]), random_stream=shared_rs)
        return ClassicSimulator(
            connectivity=_make_oriented_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunStochastic(dt=dt, noise=nz_int),
            initial_conditions=ic_2.copy(),
            monitors=[_make_meg_monitor(period=0.2, obsnoise=nz_obs)],
            simulation_length=6 * dt,
            backend=backend_name,
        ).configure()

    sim_rs_auto = _build_shared_rs_sim("auto")
    ok, reasons = check_classic_cpp_support(sim_rs_auto)
    assert ok is False and reasons
    [(t_rs_auto, y_rs_auto)] = sim_rs_auto.run(n_steps=6)
    [(t_rs_py, y_rs_py)] = _build_shared_rs_sim("python").run(n_steps=6)
    assert sim_rs_auto.last_run_diagnostics["executor"] == "python"
    np.testing.assert_array_equal(t_rs_auto, t_rs_py)
    np.testing.assert_array_equal(y_rs_auto, y_rs_py)

    # 8e. Post-configure() model.cvar mutation rejected cleanly without crashing backend="auto".
    sim_cvar = ClassicSimulator(
        connectivity=_make_oriented_connectivity(dt=dt),
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_2.copy(),
        monitors=[monitors.Raw()],
        simulation_length=4 * dt,
        backend="auto",
    ).configure()
    sim_cvar.model.cvar = np.array([1], dtype=np.int32)
    ok, reasons = check_classic_cpp_support(sim_cvar)
    assert ok is False and reasons
    sim_cvar.run(n_steps=4)
    assert sim_cvar.last_run_diagnostics["executor"] == "python"

    # 8f. Unconfigured Raw monitor (dt=None), bad 2D Zerlaut P_e shape (2, 10),
    #     and incompatible coupling broadcast shape.
    sim_unconf_raw = ClassicSimulator(
        connectivity=_make_oriented_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_1.copy(),
        monitors=[monitors.Raw()],
        simulation_length=4 * dt,
        backend="cpp",
    ).configure()
    sim_unconf_raw.monitors[0].dt = None
    ok, reasons = check_classic_cpp_support(sim_unconf_raw)
    assert ok is False and reasons

    m_z_bad = models.ZerlautAdaptationFirstOrder()
    m_z_bad.configure()
    sim_z_bad = ClassicSimulator(
        connectivity=_make_oriented_connectivity(dt=dt),
        model=m_z_bad,
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=_make_interior_ic(m_z_bad, n_nodes=3, horizon=horizon, seed=81),
        monitors=[monitors.Raw()],
        simulation_length=4 * dt,
        backend="cpp",
    ).configure()
    sim_z_bad.model.P_e = np.zeros((2, 10), dtype=np.float64)
    ok, reasons = check_classic_cpp_support(sim_z_bad)
    assert ok is False and reasons

    sim_bad_bcast = ClassicSimulator(
        connectivity=_make_oriented_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(
            a=np.full((4,), 0.05, dtype=np.float64), b=np.array([0.0])
        ),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_1.copy(),
        monitors=[monitors.Raw()],
        simulation_length=4 * dt,
        backend="cpp",
    ).configure()
    ok, reasons = check_classic_cpp_support(sim_bad_bcast)
    assert ok is False and reasons

    # 8g. Monkeypatching cpp_executor_supported() -> False rejects & falls back to Python.
    sim_isa = ClassicSimulator(
        connectivity=_make_oriented_connectivity(dt=dt),
        model=models.Linear(gamma=np.array([-0.5])),
        coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_1.copy(),
        monitors=[monitors.Raw()],
        simulation_length=4 * dt,
        backend="auto",
    ).configure()
    with monkeypatch.context() as mp:
        mp.setattr(_cpp, "cpp_executor_supported", lambda: False, raising=False)
        mp.setattr(ir, "cpp_executor_supported", lambda: False, raising=False)
        ok_isa, reasons_isa = check_classic_cpp_support(sim_isa)
        assert ok_isa is False and reasons_isa
        sim_isa.run(n_steps=4)
        assert sim_isa.last_run_diagnostics["executor"] == "python"
        assert sim_isa.last_run_diagnostics["cpp_executor_supported"] is False


def test_classic_history_buffer_min_horizon_with_zero_weight_edges():
    """Verify all 9 slots of sim.history.buffer match Python when zero-weight edges set horizon=9."""
    dt = 0.1
    weights = np.array(
        [
            [0.0, 0.30, 0.0],
            [0.25, 0.0, 0.0],
            [0.0, 0.20, 0.0],
        ],
        dtype=np.float64,
    )
    # Zero-weight edge (0, 2) has delay = 8 steps -> horizon = 9 slots.
    delays = np.array(
        [
            [0.0, 1.0, 8.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    ic = np.zeros((9, 1, 3, 1), dtype=np.float64)
    for t in range(9):
        ic[t, 0, :, 0] = np.array([0.8, -0.6, 0.5]) + 0.07 * t

    def _build_sim(backend_name: str):
        return ClassicSimulator(
            connectivity=_make_oriented_connectivity(weights=weights, delay_steps=delays, dt=dt),
            model=models.Linear(gamma=np.array([-0.4])),
            coupling=coupling.Linear(a=np.array([0.15]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw()],
            simulation_length=9 * dt,
            backend=backend_name,
        ).configure()

    sim_py = _build_sim("python")
    sim_cpp = _build_sim("cpp")
    assert sim_py.history.buffer.shape[0] == 9
    assert sim_cpp.history.buffer.shape[0] == 9

    sim_py.run(n_steps=9)
    sim_cpp.run(n_steps=9)
    assert sim_cpp.last_run_diagnostics["executor"] == "cpp"

    np.testing.assert_allclose(
        sim_cpp.history.buffer, sim_py.history.buffer, rtol=1e-3, atol=1e-4
    )
    # Every slot must have been updated beyond the untouched IC.
    for slot in range(9):
        assert float(np.max(np.abs(sim_cpp.history.buffer[slot] - ic[slot]))) > 1e-3


def test_post_configure_mutations_rejected_cleanly():
    # 1. Stale ZetterbergJansen derived parameter
    sim_zj = _make_uniform_classic_sim(model=models.ZetterbergJansen(), backend="auto")
    sim_zj.model.He = np.array([9.5])  # without model.configure()
    ok, reasons = ir_adapters.check_classic_cpp_support(sim_zj)
    assert ok is False and any("ZetterbergJansen" in r for r in reasons)

    # 2. Stale EpileptorCodim3 derived E/F
    sim_c3 = _make_uniform_classic_sim(model=models.EpileptorCodim3(), backend="auto")
    sim_c3.model.E0 = np.array([99.0])
    ok, reasons = ir_adapters.check_classic_cpp_support(sim_c3)
    assert ok is False and any("EpileptorCodim3" in r for r in reasons)

    # 3. Monitor dt mismatch after configure
    sim_dt = _make_uniform_classic_sim(mons=[monitors.TemporalAverage(period=0.2)], backend="auto", dt=0.05)
    sim_dt.monitors[0].dt = 0.1
    ok, reasons = ir_adapters.check_classic_cpp_support(sim_dt)
    assert ok is False and any("dt" in r for r in reasons)

    # 4. Negative current_step
    sim_step = _make_uniform_classic_sim(backend="auto")
    sim_step.current_step = -1
    ok, reasons = ir_adapters.check_classic_cpp_support(sim_step)
    assert ok is False and any("current_step" in r for r in reasons)

    # 5. Mutated monitor _stock shape
    sim_stk = _make_uniform_classic_sim(mons=[monitors.TemporalAverage(period=0.2)], backend="auto", dt=0.05)
    sim_stk.monitors[0]._stock = np.zeros((1, 1), dtype=np.float64)
    ok, reasons = ir_adapters.check_classic_cpp_support(sim_stk)
    assert ok is False and any("_stock" in r for r in reasons)

    # 6. Custom instance observe override
    sim_obs = _make_uniform_classic_sim(backend="auto")
    sim_obs.model.observe = lambda state: state[:1] * 2.0
    ok, reasons = ir_adapters.check_classic_cpp_support(sim_obs)
    assert ok is False and any("observe" in r for r in reasons)

    # 7. Stale Bold._interim_istep
    sim_b = _make_uniform_classic_sim(mons=[monitors.Bold(period=20.0)], backend="auto", dt=0.5)
    sim_b.monitors[0]._interim_istep = int(sim_b.monitors[0]._interim_istep) + 3
    ok, reasons = ir_adapters.check_classic_cpp_support(sim_b)
    assert ok is False and any("_interim_istep" in r for r in reasons)


def test_classic_streaming_live_state_closed_loop_and_gc_epoch():
    dt = 0.05
    conn = _make_uniform_conn(n=3, dt=dt)
    m = models.Generic2dOscillator()
    m.configure()
    ic = _make_uniform_ic(m, 3, int(conn.horizon), seed=206)

    # 1. Live current_step / current_state before each yield matches Python
    sim_py = _make_uniform_classic_sim(conn=_make_uniform_conn(n=3, dt=dt), model=models.Generic2dOscillator(),
                               ic=ic.copy(), backend="python", dt=dt)
    sim_cp = _make_uniform_classic_sim(conn=_make_uniform_conn(n=3, dt=dt), model=models.Generic2dOscillator(),
                               ic=ic.copy(), backend="auto", dt=dt)

    steps_py, states_py = [], []
    for _ in sim_py(simulation_length=5 * dt):
        steps_py.append(sim_py.current_step)
        states_py.append(sim_py.current_state.copy())

    steps_cp, states_cp = [], []
    for _ in sim_cp(simulation_length=5 * dt):
        steps_cp.append(sim_cp.current_step)
        states_cp.append(sim_cp.current_state.copy())

    assert sim_cp.last_run_diagnostics["executor"] == "cpp"
    assert steps_cp == steps_py
    np.testing.assert_allclose(np.stack(states_cp), np.stack(states_py), rtol=1e-4, atol=1e-4)

    # 2. Closed-loop mutation of sim.current_state mid-stream propagates cleanly
    sim_cl_py = _make_uniform_classic_sim(conn=_make_uniform_conn(n=3, dt=dt), model=models.Generic2dOscillator(),
                                  ic=ic.copy(), backend="python", dt=dt)
    sim_cl_cp = _make_uniform_classic_sim(conn=_make_uniform_conn(n=3, dt=dt), model=models.Generic2dOscillator(),
                                  ic=ic.copy(), backend="auto", dt=dt)

    out_py = []
    for idx, [(t, y)] in enumerate(sim_cl_py(simulation_length=6 * dt)):
        out_py.append(y.copy())
        if idx == 2:
            sim_cl_py.current_state[0, 0, 0] += 0.75

    out_cp = []
    for idx, [(t, y)] in enumerate(sim_cl_cp(simulation_length=6 * dt)):
        out_cp.append(y.copy())
        if idx == 2:
            sim_cl_cp.current_state[0, 0, 0] += 0.75

    np.testing.assert_allclose(np.stack(out_cp), np.stack(out_py), rtol=1e-4, atol=1e-4)

    # 3. Abandoned generator GC must NOT time-travel clobber a subsequent run
    sim_gc = _make_uniform_classic_sim(conn=_make_uniform_conn(n=3, dt=dt), model=models.Generic2dOscillator(),
                               ic=ic.copy(), backend="auto", dt=dt)
    step0 = int(sim_gc.current_step)
    gen1 = sim_gc(simulation_length=10 * dt)
    next(gen1)
    assert sim_gc.current_step == step0 + 1
    sim_gc.run(n_steps=8)
    step_after_run2 = int(sim_gc.current_step)
    state_after_run2 = sim_gc.current_state.copy()
    assert step_after_run2 == step0 + 9
    del gen1
    gc.collect()
    assert sim_gc.current_step == step_after_run2
    np.testing.assert_array_equal(sim_gc.current_state, state_after_run2)


def test_classic_call_override_and_custom_random_state():
    # 1. Subclass overriding Simulator.__call__ must NOT be bypassed by sim.run()
    called = []

    class HookedSim(ClassicSimulator):
        def __call__(self, *args, **kwargs):
            called.append(True)
            yield from super().__call__(*args, **kwargs)

    conn = _make_uniform_conn(n=3, dt=0.05)
    sim = HookedSim(
        connectivity=conn,
        model=models.Generic2dOscillator(),
        coupling=coupling.Linear(a=np.array([0.02])),
        integrator=integrators.HeunDeterministic(dt=0.05),
        monitors=[monitors.Raw()],
        simulation_length=0.25,
        backend="auto",
    ).configure()
    sim.run(n_steps=5)
    assert called == [True]

    # 2. Custom RandomState subclass rejected by check_classic_cpp_support
    class BiasRandomState(np.random.RandomState):
        def normal(self, loc=0.0, scale=1.0, size=None):
            return np.full(size, 0.5, dtype=np.float64)

    nz = noise.Additive(nsig=np.array([0.1]), random_stream=BiasRandomState(7))
    sim_rs = _make_uniform_classic_sim(
        integ=integrators.HeunStochastic(dt=0.05, noise=nz),
        backend="auto",
    )
    ok, reasons = ir_adapters.check_classic_cpp_support(sim_rs)
    assert ok is False
    assert any("RandomState" in r for r in reasons), reasons


def test_classic_edge_guards_negative_len_and_stimulus_configure_time():
    # 1. Degenerate analytic equation (Gaussian sigma==0)
    conn = _make_uniform_conn(n=3, dt=0.1)
    stim_deg = patterns.StimuliRegion(
        temporal=equations.Gaussian(parameters={"amp": 1.0, "midpoint": 1.0, "sigma": 0.0, "offset": 0.0}),
        connectivity=conn,
        weight=np.array([1.0, 0.0, 0.0]),
    )
    sim_deg = _make_uniform_classic_sim(conn=conn, stimulus=stim_deg, backend="auto", dt=0.1)
    ok_d, reasons_d = ir_adapters.check_classic_cpp_support(sim_deg)
    assert ok_d is False and reasons_d

    # 2. CerebellarMF mixed boolean flags
    sim_cb = _make_uniform_classic_sim(
        model=models.CerebellarMF(use_legacy_goc_e_e=np.array([True, False, True])),
        backend="auto",
        dt=0.1,
    )
    ok_cb, reasons_cb = ir_adapters.check_classic_cpp_support(sim_cb)
    assert ok_cb is False and any("CerebellarMF" in r for r in reasons_cb)

    # 3. EpileptorCodim3 N not in {1, 2, 3}
    sim_n4 = _make_uniform_classic_sim(model=models.EpileptorCodim3(N=np.array([4])), backend="auto", dt=0.05)
    ok_n4, reasons_n4 = ir_adapters.check_classic_cpp_support(sim_n4)
    assert ok_n4 is False and any("EpileptorCodim3" in r for r in reasons_n4)

    # 4. KIonEx number_of_modes > 1
    m_ki = models.KIonEx()
    m_ki.number_of_modes = 2
    sim_ki = _make_uniform_classic_sim(model=m_ki, backend="auto", dt=0.05)
    ok_ki, reasons_ki = ir_adapters.check_classic_cpp_support(sim_ki)
    assert ok_ki is False and any("KIonEx" in r for r in reasons_ki)

    # 5. Negative simulation_length raises ValueError on both python and auto
    for be in ("python", "auto"):
        sim_neg = _make_uniform_classic_sim(backend=be, dt=0.05)
        with pytest.raises(ValueError, match=">= 0|non-negative"):
            sim_neg.run(simulation_length=-1.0)

    # 6. Analytic StimuliRegion populates sim.stimulus.time after C++ run
    conn_s = _make_uniform_conn(n=3, dt=0.1)
    stim_ok = patterns.StimuliRegion(
        temporal=equations.PulseTrain(parameters={"onset": 0.2, "T": 10.0, "tau": 0.3, "amp": 0.5}),
        connectivity=conn_s,
        weight=np.array([1.0, 0.0, 0.0]),
    )
    sim_st = _make_uniform_classic_sim(conn=conn_s, stimulus=stim_ok, backend="auto", dt=0.1, n_steps=10)
    sim_st.run(n_steps=10)
    assert sim_st.last_run_diagnostics["executor"] == "cpp"
    assert getattr(sim_st.stimulus, "time", None) is not None
    assert sim_st.stimulus.time.size == 10


def test_all_30_stock_models_classic_auto_vs_python_parity():
    """All 30 registered stock models run on Simulator(backend='auto') matching Python."""
    reg_models = {m.name for m in ir.list_models()}
    assert len(reg_models) == 30

    # Per-model precision budgets (stiff/chaotic models have looser float32 drift bounds)
    stiff_budgets = {
        "Epileptor": (5e-2, 5e-2),
        "Epileptor2D": (2e-2, 2e-2),
        "EpileptorRestingState": (5e-2, 5e-2),
        "EpileptorCodim3": (2e-2, 2e-2),
        "EpileptorCodim3SlowMod": (2e-2, 2e-2),
        "LarterBreakspear": (2e-2, 2e-2),
        "KIonEx": (5e-2, 5e-2),
        "ZerlautAdaptationFirstOrder": (2e-2, 2e-2),
        "ZerlautAdaptationSecondOrder": (2e-2, 2e-2),
        "CerebellarMF": (2e-2, 2e-2),
        "ReducedSetFitzHughNagumo": (2e-2, 2e-2),
        "ReducedSetHindmarshRose": (2e-2, 2e-2),
    }

    model_dts = {
        "KIonEx": 0.01,
    }
    n_steps = 10
    tested = set()
    for member in models.ModelsEnum:
        name = str(member.value)
        if name not in reg_models:
            continue
        cls = getattr(models, name)
        dt = model_dts.get(name, 0.05)
        m_probe = cls()
        m_probe.configure()
        conn_p = _make_uniform_conn(n=3, dt=dt, delay_steps=1)
        ic = _make_uniform_ic(m_probe, 3, int(conn_p.horizon), seed=300 + len(tested))
        if name == "KIonEx":
            # Keep extracellular K_o strictly positive so log(K_i / K_o) is finite in Python & C++
            ic[:, 0, :, :] = 0.3
            ic[:, 1, :, :] = -65.0
            ic[:, 2, :, :] = 0.3
            ic[:, 3, :, :] = -2.0
            ic[:, 4, :, :] = -6.0

        sim_py = _make_uniform_classic_sim(
            conn=_make_uniform_conn(n=3, dt=dt, delay_steps=1),
            model=cls(),
            coup=coupling.Linear(a=np.array([0.01])),
            integ=integrators.HeunDeterministic(dt=dt),
            mons=[monitors.Raw()],
            ic=ic.copy(),
            backend="python",
            dt=dt,
            n_steps=n_steps,
        )
        sim_au = _make_uniform_classic_sim(
            conn=_make_uniform_conn(n=3, dt=dt, delay_steps=1),
            model=cls(),
            coup=coupling.Linear(a=np.array([0.01])),
            integ=integrators.HeunDeterministic(dt=dt),
            mons=[monitors.Raw()],
            ic=ic.copy(),
            backend="auto",
            dt=dt,
            n_steps=n_steps,
        )
        ok, reasons = ir_adapters.check_classic_cpp_support(sim_au)
        assert ok is True, f"{name} unexpectedly rejected: {reasons}"

        [(t_py, y_py)] = sim_py.run(n_steps=n_steps)
        [(t_au, y_au)] = sim_au.run(n_steps=n_steps)
        assert sim_au.last_run_diagnostics["executor"] == "cpp", name
        assert np.all(np.isfinite(y_au)), f"{name} non-finite"
        np.testing.assert_allclose(t_au, t_py, rtol=1e-6, atol=1e-6)
        rtol, atol = stiff_budgets.get(name, (5e-3, 5e-3))
        np.testing.assert_allclose(y_au, y_py, rtol=rtol, atol=atol, err_msg=f"Model {name}")
        tested.add(name)

    assert tested == reg_models, f"Missing stock models: {reg_models - tested}"


def test_closed_loop_streaming_mutations_and_surface_difference_clamped():
    dt = 0.1

    # 1. Closed-loop current_state mutation with analytic PulseTrain stimulus
    def _make_pulse_sim(backend):
        conn = _make_uniform_conn(n=3, dt=dt, delay_steps=1)
        m = models.Generic2dOscillator()
        m.configure()
        ic = _make_uniform_ic(m, 3, int(conn.horizon), seed=302)
        stim = patterns.StimuliRegion(
            temporal=equations.PulseTrain(
                parameters={"onset": 0.2, "T": 1.0, "tau": 0.3, "amp": 0.5}
            ),
            connectivity=conn,
            weight=np.array([1.0, 0.5, 0.0]),
        )
        return _make_uniform_classic_sim(
            conn=conn,
            model=models.Generic2dOscillator(),
            coup=coupling.Linear(a=np.array([0.05])),
            integ=integrators.HeunDeterministic(dt=dt),
            mons=[monitors.Raw()],
            stimulus=stim,
            ic=ic,
            backend=backend,
            dt=dt,
            n_steps=10,
        )

    sim_py = _make_pulse_sim("python")
    sim_cp = _make_pulse_sim("auto")
    ys_py, ys_cp = [], []
    for k, (raw_item,) in enumerate(sim_py(simulation_length=1.0)):
        ys_py.append(raw_item[1].copy())
        if k == 2:
            sim_py.current_state[0, :, 0] += 0.25
    for k, (raw_item,) in enumerate(sim_cp(simulation_length=1.0)):
        ys_cp.append(raw_item[1].copy())
        if k == 2:
            sim_cp.current_state[0, :, 0] += 0.25
    assert sim_cp.last_run_diagnostics["executor"] == "cpp"
    np.testing.assert_allclose(np.stack(ys_cp), np.stack(ys_py), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(sim_cp.stimulus.time, sim_py.stimulus.time, rtol=1e-6, atol=1e-6)

    # 2. Closed-loop current_state mutation with discrete stimulus (non-analytic)
    def _make_discrete_sim(backend):
        conn = _make_uniform_conn(n=3, dt=dt, delay_steps=1)
        m = models.Generic2dOscillator()
        m.configure()
        ic = _make_uniform_ic(m, 3, int(conn.horizon), seed=303)
        eq = equations.DiscreteEquation()
        stim = patterns.StimuliRegion(
            temporal=eq,
            connectivity=conn,
            weight=np.array([1.0, 0.0, 0.5]),
        )
        stim.configure_space()
        stim.configure_time(np.arange(0.0, 1.0, dt))
        stim._temporal_pattern = np.linspace(0.0, 0.4, 10, dtype=np.float64)[None, :]
        return _make_uniform_classic_sim(
            conn=conn,
            model=models.Generic2dOscillator(),
            coup=coupling.Linear(a=np.array([0.05])),
            integ=integrators.HeunDeterministic(dt=dt),
            mons=[monitors.Raw()],
            stimulus=stim,
            ic=ic,
            backend=backend,
            dt=dt,
            n_steps=10,
        )

    s_disc_py = _make_discrete_sim("python")
    s_disc_cp = _make_discrete_sim("auto")
    d_py, d_cp = [], []
    for k, (raw_item,) in enumerate(s_disc_py(simulation_length=1.0)):
        d_py.append(raw_item[1].copy())
        if k == 3:
            s_disc_py.current_state[0, 1, 0] = 0.75
    for k, (raw_item,) in enumerate(s_disc_cp(simulation_length=1.0)):
        d_cp.append(raw_item[1].copy())
        if k == 3:
            s_disc_cp.current_state[0, 1, 0] = 0.75
    assert s_disc_cp.last_run_diagnostics["executor"] == "cpp"
    np.testing.assert_allclose(np.stack(d_cp), np.stack(d_py), rtol=1e-4, atol=1e-4)

    # 3. Single-emission (n_steps=1, remaining==0) mutation & mutation immediately before break
    sim_one = _make_uniform_classic_sim(backend="auto", dt=dt, n_steps=1)
    for _ in sim_one(simulation_length=dt):
        sim_one.current_state[...] = 3.25
    assert sim_one.last_run_diagnostics["executor"] == "cpp"
    np.testing.assert_allclose(sim_one.current_state, 3.25, rtol=1e-6, atol=1e-6)

    sim_brk = _make_uniform_classic_sim(backend="auto", dt=dt, n_steps=10)
    for k, _ in enumerate(sim_brk(simulation_length=1.0)):
        if k == 2:
            sim_brk.current_state[...] = -2.5
            break
    assert sim_brk.last_run_diagnostics["executor"] == "cpp"
    np.testing.assert_allclose(sim_brk.current_state, -2.5, rtol=1e-6, atol=1e-6)

    # 4. Closed-loop mutation with Difference and Kuramoto coupling
    for coup_fn in (
        lambda: coupling.Difference(a=np.array([0.2])),
        lambda: coupling.Kuramoto(a=np.array([0.2])),
    ):
        conn_p = _make_uniform_conn(n=3, dt=dt, delay_steps=2)
        conn_c = _make_uniform_conn(n=3, dt=dt, delay_steps=2)
        m0 = models.Kuramoto()
        m0.configure()
        ic_k = _make_uniform_ic(m0, 3, int(conn_p.horizon), seed=304)
        sp_k = _make_uniform_classic_sim(
            conn=conn_p, model=models.Kuramoto(), coup=coup_fn(),
            integ=integrators.HeunDeterministic(dt=dt), mons=[monitors.Raw()],
            ic=ic_k.copy(), backend="python", dt=dt,
        )
        sc_k = _make_uniform_classic_sim(
            conn=conn_c, model=models.Kuramoto(), coup=coup_fn(),
            integ=integrators.HeunDeterministic(dt=dt), mons=[monitors.Raw()],
            ic=ic_k.copy(), backend="auto", dt=dt,
        )
        yp, yc = [], []
        for k, (ri,) in enumerate(sp_k(simulation_length=0.8)):
            yp.append(ri[1].copy())
            if k == 2:
                sp_k.current_state[0, 0, 0] += 0.4
        for k, (ri,) in enumerate(sc_k(simulation_length=0.8)):
            yc.append(ri[1].copy())
            if k == 2:
                sc_k.current_state[0, 0, 0] += 0.4
        assert sc_k.last_run_diagnostics["executor"] == "cpp"
        np.testing.assert_allclose(np.stack(yc), np.stack(yp), rtol=1e-4, atol=1e-4)

    # 5. B-04: Stock surface Simulator + initial_conditions + clamped_state_variable_indices + Difference
    conn_s = _make_uniform_conn(n=3, dt=dt, delay_steps=1)
    verts = np.array([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.0, 0.0],
    ], dtype=np.float64)
    tris = np.array([[0, 1, 2], [1, 3, 2], [1, 4, 3], [4, 5, 3]], dtype=np.int32)
    surf = surfaces.CorticalSurface(vertices=verts, triangles=tris)
    surf.configure()
    install_euclidean_geodesic_fallback(surf)
    lc_mat = sp.csc_matrix(np.eye(6, dtype=np.float64) * 0.1)
    lc_obj = local_connectivity.LocalConnectivity(surface=surf, matrix=lc_mat)
    lc_obj.configure()
    rm_s = region_mapping.RegionMapping(
        array_data=np.array([0, 0, 1, 1, 2, 2], dtype=np.int32),
        connectivity=conn_s,
        surface=surf,
    )
    rm_s.configure()
    ctx_s = cortex.Cortex(
        region_mapping_data=rm_s,
        local_connectivity=lc_obj,
        coupling_strength=np.array([0.05]),
    )
    ctx_s.configure()

    # Deliberately place a value outside clamp bounds in initial_conditions so step 1
    # tests history.buffer[(step - 1) % n_time] vs clamped current_state!
    ic_surf = np.full((int(conn_s.horizon), 2, 6, 1), -0.5, dtype=np.float64)
    ic_surf[:, 0, :, :] = np.linspace(-0.8, 0.8, 6)[None, :, None]

    def _make_surf_diff(backend):
        integ = integrators.HeunDeterministic(
            dt=dt,
            clamped_state_variable_indices=np.array([0], dtype=int),
            clamped_state_variable_values=np.array([0.25], dtype=np.float64),
        )
        return _make_uniform_classic_sim(
            conn=conn_s,
            model=models.Generic2dOscillator(),
            coup=coupling.Difference(a=np.array([0.2])),
            integ=integ,
            mons=[monitors.Raw()],
            surface=ctx_s,
            ic=ic_surf.copy(),
            backend=backend,
            dt=dt,
            n_steps=6,
        )

    sim_sd_py = _make_surf_diff("python")
    sim_sd_cp = _make_surf_diff("auto")
    ok_sd, reasons_sd = ir_adapters.check_classic_cpp_support(sim_sd_cp)
    assert ok_sd is True, reasons_sd
    [(t_sd_py, y_sd_py)] = sim_sd_py.run(n_steps=6)
    [(t_sd_cp, y_sd_cp)] = sim_sd_cp.run(n_steps=6)
    assert sim_sd_cp.last_run_diagnostics["executor"] == "cpp"
    np.testing.assert_allclose(y_sd_cp, y_sd_py, rtol=1e-4, atol=1e-4)


def test_classic_streaming_lifecycle_equation_override_and_inactive_mt_state():
    dt = 0.1

    # 1. Committed state (history, monitor stock, RNG) at retained yield + unclosed run handoff
    def _make_delayed_sim(backend, stochastic=False):
        conn = _make_uniform_conn(n=3, dt=dt, delay_steps=3)
        m = models.Linear(gamma=np.array([-0.5]))
        m.configure()
        ic = np.full((int(conn.horizon), 1, 3, 1), 2.0, dtype=np.float64)
        ic[:, 0, 1, 0] = 1.5
        ic[:, 0, 2, 0] = 0.5
        if stochastic:
            nz = noise.Additive(nsig=np.array([0.05]), ntau=0.5, noise_seed=42)
            integ = integrators.HeunStochastic(dt=dt, noise=nz)
        else:
            integ = integrators.HeunDeterministic(dt=dt)
        return _make_uniform_classic_sim(
            conn=conn,
            model=models.Linear(gamma=np.array([-0.5])),
            coup=coupling.Difference(a=np.array([0.2])),
            integ=integ,
            mons=[monitors.Raw(), monitors.TemporalAverage(period=0.3)],
            ic=ic,
            backend=backend,
            dt=dt,
            n_steps=8,
        )

    sim_py = _make_delayed_sim("python")
    sim_au = _make_delayed_sim("auto")
    g_py = sim_py(n_steps=8)
    g_au = sim_au(n_steps=8)
    for _ in range(2):
        next(g_py)
        next(g_au)
    assert sim_au.last_run_diagnostics["executor"] == "cpp"
    # At yield 2, committed current_step, current_state, history.buffer, and monitor._stock match Python!
    assert sim_au.current_step == sim_py.current_step
    np.testing.assert_allclose(sim_au.current_state, sim_py.current_state, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(sim_au.history.buffer, sim_py.history.buffer, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(sim_au.monitors[1]._stock, sim_py.monitors[1]._stock, rtol=1e-4, atol=1e-4)

    # Start a new run WITHOUT closing g_au -> must match Python and close-then-continue!
    res_py = sim_py.run(n_steps=4)
    res_au = sim_au.run(n_steps=4)
    np.testing.assert_allclose(res_au[1][1], res_py[1][1], rtol=1e-4, atol=1e-4)

    # Resuming superseded iterator g_au must raise RuntimeError (never roll back current_step)
    step_before = sim_au.current_step
    with pytest.raises(RuntimeError, match="superseded"):
        next(g_au)
    assert sim_au.current_step == step_before
    g_au.close()
    g_py.close()

    # Stochastic committed RNG & OU _eta at retained yield
    sim_st_py = _make_delayed_sim("python", stochastic=True)
    sim_st_au = _make_delayed_sim("auto", stochastic=True)
    gs_py = sim_st_py(n_steps=6)
    gs_au = sim_st_au(n_steps=6)
    next(gs_py)
    next(gs_au)
    assert np.array_equal(
        sim_st_au.integrator.noise.random_stream.get_state()[1],
        sim_st_py.integrator.noise.random_stream.get_state()[1],
    )
    np.testing.assert_allclose(
        sim_st_au.integrator.noise._eta, sim_st_py.integrator.noise._eta, rtol=1e-4, atol=1e-4
    )
    gs_au.close()
    gs_py.close()

    # Controller replacing sim.current_state with a new array object + analytic stimulus
    conn_r = _make_uniform_conn(n=3, dt=dt, delay_steps=1)
    m_r = models.Generic2dOscillator()
    m_r.configure()
    ic_r = _make_uniform_ic(m_r, 3, int(conn_r.horizon), seed=401)
    stim_r = patterns.StimuliRegion(
        temporal=equations.PulseTrain(parameters={"onset": 0.1, "T": 1.0, "tau": 0.2, "amp": 0.5}),
        connectivity=conn_r,
        weight=np.array([1.0, 0.0, 0.0]),
    )
    s_rep_py = _make_uniform_classic_sim(conn=conn_r, stimulus=copy.deepcopy(stim_r), ic=ic_r.copy(), backend="python", dt=dt, n_steps=6)
    s_rep_au = _make_uniform_classic_sim(conn=conn_r, stimulus=copy.deepcopy(stim_r), ic=ic_r.copy(), backend="auto", dt=dt, n_steps=6)
    yp_r, ya_r = [], []
    for k, (ri,) in enumerate(s_rep_py(n_steps=6)):
        yp_r.append(ri[1].copy())
        if k == 1:
            s_rep_py.current_state = np.full_like(s_rep_py.current_state, 0.42)
    for k, (ri,) in enumerate(s_rep_au(n_steps=6)):
        ya_r.append(ri[1].copy())
        if k == 1:
            s_rep_au.current_state = np.full_like(s_rep_au.current_state, 0.42)
    np.testing.assert_allclose(np.stack(ya_r), np.stack(yp_r), rtol=1e-4, atol=1e-4)

    # Differing n_steps vs simulation_length with stimulus:
    # n_steps < simulation_length/dt keeps Python's stimulus.time grid; n_steps > grid raises IndexError
    s_short_py = _make_uniform_classic_sim(conn=conn_r, stimulus=copy.deepcopy(stim_r), backend="python", dt=dt, n_steps=10)
    s_short_au = _make_uniform_classic_sim(conn=conn_r, stimulus=copy.deepcopy(stim_r), backend="auto", dt=dt, n_steps=10)
    s_short_py.run(n_steps=4)
    s_short_au.run(n_steps=4)
    assert s_short_au.last_run_diagnostics["executor"] == "cpp"
    np.testing.assert_allclose(s_short_au.stimulus.time, s_short_py.stimulus.time, rtol=1e-6, atol=1e-6)

    s_over_au = _make_uniform_classic_sim(conn=conn_r, stimulus=copy.deepcopy(stim_r), backend="auto", dt=dt, n_steps=3)
    with pytest.raises(IndexError):
        s_over_au.run(n_steps=10)

    # 2. Exact stock Equation with instance-overridden evaluate() in Multiplicative.b
    eq_ov = equations.Linear(parameters={"a": 0.0, "b": 1.0})
    eq_ov.evaluate = lambda x: np.zeros_like(x)
    with pytest.raises(NotImplementedError):
        ir_adapters._lower_equation(eq_ov)

    ic_z = np.zeros((2, 1, 3, 1), dtype=np.float64)
    nz_py = noise.Multiplicative(nsig=np.array([0.5]), b=copy.deepcopy(eq_ov), noise_seed=7)
    nz_py.b.evaluate = lambda x: np.zeros_like(x)
    nz_au = noise.Multiplicative(nsig=np.array([0.5]), b=copy.deepcopy(eq_ov), noise_seed=7)
    nz_au.b.evaluate = lambda x: np.zeros_like(x)
    sim_eq_py = _make_uniform_classic_sim(
        model=models.Linear(gamma=np.array([0.0])),
        coup=coupling.Linear(a=np.array([0.0])),
        integ=integrators.EulerStochastic(dt=dt, noise=nz_py),
        ic=ic_z.copy(),
        backend="python",
        dt=dt,
    )
    sim_eq_au = _make_uniform_classic_sim(
        model=models.Linear(gamma=np.array([0.0])),
        coup=coupling.Linear(a=np.array([0.0])),
        integ=integrators.EulerStochastic(dt=dt, noise=nz_au),
        ic=ic_z.copy(),
        backend="auto",
        dt=dt,
    )
    assert ir_adapters.check_classic_cpp_support(sim_eq_au)[0] is False
    [(t_eq_py, y_eq_py)] = sim_eq_py.run(n_steps=4)
    [(t_eq_au, y_eq_au)] = sim_eq_au.run(n_steps=4)
    assert sim_eq_au.last_run_diagnostics["executor"] == "python"
    np.testing.assert_array_equal(y_eq_au, 0.0)
    np.testing.assert_array_equal(y_eq_py, 0.0)

    # 3. Legal MT tuple with has_gauss=0, cached_gauss=NaN succeeds on auto(cpp);
    # active has_gauss=1, cached_gauss=NaN falls back cleanly before advancing any step.
    rs0 = np.random.RandomState(123)
    st0 = list(rs0.get_state())
    st0[3] = 0
    st0[4] = float("nan")
    st_inactive_nan = tuple(st0)

    sim_mt_py = _make_uniform_classic_sim(
        integ=integrators.EulerStochastic(dt=dt, noise=noise.Additive(nsig=np.array([0.2]))),
        backend="python", dt=dt,
    )
    sim_mt_au = _make_uniform_classic_sim(
        integ=integrators.EulerStochastic(dt=dt, noise=noise.Additive(nsig=np.array([0.2]))),
        backend="auto", dt=dt,
    )
    [(tm_p, ym_p)] = sim_mt_py.run(n_steps=5, random_state=st_inactive_nan)
    [(tm_a, ym_a)] = sim_mt_au.run(n_steps=5, random_state=st_inactive_nan)
    assert sim_mt_au.last_run_diagnostics["executor"] == "cpp"
    np.testing.assert_allclose(ym_a, ym_p, rtol=1e-4, atol=1e-4)

    st1 = list(rs0.get_state())
    st1[3] = 1
    st1[4] = float("nan")
    sim_mt_bad = _make_uniform_classic_sim(
        integ=integrators.EulerStochastic(dt=dt, noise=noise.Additive(nsig=np.array([0.2]))),
        backend="auto", dt=dt,
    )
    sim_mt_bad.run(n_steps=3, random_state=tuple(st1))
    assert sim_mt_bad.last_run_diagnostics["executor"] == "python"


def test_classic_stimulus_exact_temporal_pattern_parity():
    """Classic auto/C++ must consume Python's prepared temporal_pattern at phase boundaries."""
    cases = [
        # Sol's exact repro: T=0.4, tau=0.05, onset=0.0 -> pulse at t=2.0 (step 20)
        dict(T=0.4, tau=0.05, onset=0.0, amp=10.0, sim_len=2.5, n_steps=21),
        # Nonzero onset boundary
        dict(T=0.4, tau=0.05, onset=0.3, amp=10.0, sim_len=2.5, n_steps=21),
        # Exact period-wrap boundary (0.3 * k for k=1..6)
        dict(T=0.3, tau=0.1, onset=0.0, amp=5.0, sim_len=2.5, n_steps=22),
        # Exact pulse-width boundary (t == tau)
        dict(T=0.5, tau=0.2, onset=0.0, amp=4.0, sim_len=2.5, n_steps=22),
    ]
    ic = np.zeros((1, 1, 3, 1), dtype=np.float64)

    for cfg in cases:
        def _mk_stim():
            conn = connectivity.Connectivity()
            conn.weights = np.zeros((3, 3))
            conn.tract_lengths = np.zeros((3, 3))
            conn.speed = np.array([1.0])
            conn.region_labels = np.array(["R0", "R1", "R2"])
            conn.centres = np.zeros((3, 3))
            conn.configure()
            eq = equations.PulseTrain(
                parameters={
                    "T": cfg["T"],
                    "tau": cfg["tau"],
                    "onset": cfg["onset"],
                    "amp": cfg["amp"],
                }
            )
            st = patterns.StimuliRegion(
                temporal=eq,
                connectivity=conn,
                weight=np.ones((3,)),
            )
            st.configure_space()
            return st

        # 1. Bulk run() parity
        s_py = _make_classic_linear_sim(
            backend="python", stimulus=_mk_stim(), sim_len=cfg["sim_len"], ic=ic
        )
        s_au = _make_classic_linear_sim(
            backend="auto", stimulus=_mk_stim(), sim_len=cfg["sim_len"], ic=ic
        )
        out_py = s_py.run(simulation_length=cfg["sim_len"], n_steps=cfg["n_steps"])
        out_au = s_au.run(simulation_length=cfg["sim_len"], n_steps=cfg["n_steps"])
        assert s_au.last_run_diagnostics["executor"] == "cpp"
        np.testing.assert_allclose(out_au[0][0], out_py[0][0], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out_au[0][1], out_py[0][1], rtol=1e-5, atol=1e-5)

        # 2. Streaming iteration parity
        s_py2 = _make_classic_linear_sim(
            backend="python", stimulus=_mk_stim(), sim_len=cfg["sim_len"], ic=ic
        )
        s_au2 = _make_classic_linear_sim(
            backend="auto", stimulus=_mk_stim(), sim_len=cfg["sim_len"], ic=ic
        )
        y_py = np.array([row[0][1] for row in s_py2(simulation_length=cfg["sim_len"], n_steps=cfg["n_steps"])])
        y_au = np.array([row[0][1] for row in s_au2(simulation_length=cfg["sim_len"], n_steps=cfg["n_steps"])])
        assert s_au2.last_run_diagnostics["executor"] == "cpp"
        np.testing.assert_allclose(y_au, y_py, rtol=1e-5, atol=1e-5)

    # 3. Direct continuous_stimulus=True IR path still preserves analytic temporal evaluation
    s_cont = _make_classic_linear_sim(backend="auto", stimulus=_mk_stim(), sim_len=2.5, ic=ic)
    net_cont, *_ = ir_adapters.lower_classic_simulator(
        s_cont, n_steps=10, continuous_stimulus=True
    )
    assert net_cont.subnets[0].stimuli[0].use_analytic_temporal is True


def test_classic_run_ownership_symmetric_and_zero_step():
    """Run ownership token is acquired before state mutations and enforced by both executors."""
    ic = np.ones((1, 1, 3, 1), dtype=np.float64)
    rs11_state = np.random.RandomState(11).get_state()

    # 1. Open 1-step C++ iterator -> zero-step run with new random_state -> close(g) MUST NOT revert RNG/OU
    s1 = _make_classic_linear_sim(
        backend="auto", stochastic=True, ntau=0.5, seed=7, ic=ic
    )
    g1 = s1(n_steps=1)
    next(g1)
    s1.run(n_steps=0, random_state=rs11_state)
    st_after_reset = s1.integrator.noise.random_stream.get_state()
    assert st_after_reset[2] == 624
    np.testing.assert_array_equal(st_after_reset[1], rs11_state[1])
    g1.close()
    st_after_close = s1.integrator.noise.random_stream.get_state()
    assert st_after_close[2] == 624
    np.testing.assert_array_equal(st_after_close[1], rs11_state[1])

    # 2. Longer open C++ iterator -> zero-step bulk run -> next(g) MUST raise RuntimeError
    s2 = _make_classic_linear_sim(
        backend="auto", stochastic=True, ntau=0.5, seed=7, ic=ic
    )
    g2 = s2(n_steps=4)
    next(g2)
    step_before = s2.current_step
    s2.run(n_steps=0, random_state=rs11_state)
    with pytest.raises(RuntimeError, match="superseded"):
        next(g2)
    assert s2.current_step == step_before
    st_s2 = s2.integrator.noise.random_stream.get_state()
    assert st_s2[2] == 624
    np.testing.assert_array_equal(st_s2[1], rs11_state[1])

    # 3. Zero-step iterator entry (list(sim(n_steps=0, random_state=...))) ALSO supersedes open C++ iterator
    s3 = _make_classic_linear_sim(
        backend="auto", stochastic=True, ntau=0.5, seed=7, ic=ic
    )
    g3 = s3(n_steps=4)
    next(g3)
    assert list(s3(n_steps=0, random_state=rs11_state)) == []
    with pytest.raises(RuntimeError, match="superseded"):
        next(g3)
    assert s3.integrator.noise.random_stream.get_state()[2] == 624

    # 4. Constructing an UNSTARTED generator MUST NOT invalidate an already-active iterator
    s4 = _make_classic_linear_sim(backend="auto", ic=ic)
    g_active = s4(n_steps=4)
    next(g_active)
    g_unstarted = s4(n_steps=2)  # never iterated
    row2 = next(g_active)
    assert row2 is not None and s4.current_step == 2
    # Starting g_unstarted now takes ownership and supersedes g_active
    next(g_unstarted)
    with pytest.raises(RuntimeError, match="superseded"):
        next(g_active)
    g_unstarted.close()

    # 5. Reverse handoff: Python iterator -> switch to auto/C++ run -> old Python iterator MUST raise & NOT roll back
    s5 = _make_classic_linear_sim(
        backend="python", stochastic=True, ntau=0.5, seed=7, ic=ic
    )
    gp = s5(n_steps=8)
    for _ in range(4):
        next(gp)
    assert s5.current_step == 4
    s5.backend = "auto"
    s5.run(n_steps=4)
    assert s5.last_run_diagnostics["executor"] == "cpp"
    assert s5.current_step == 8
    state_at_8 = s5.current_state.copy()
    rng_at_8 = s5.integrator.noise.random_stream.get_state()
    with pytest.raises(RuntimeError, match="superseded"):
        next(gp)
    assert s5.current_step == 8
    np.testing.assert_array_equal(s5.current_state, state_at_8)
    assert s5.integrator.noise.random_stream.get_state()[2] == rng_at_8[2]
    np.testing.assert_array_equal(
        s5.integrator.noise.random_stream.get_state()[1], rng_at_8[1]
    )

    # 6. Invalid run(n_steps=-1) MUST NOT supersede an already-active iterator
    s_inv = _make_classic_linear_sim(backend="auto", ic=ic)
    g_inv = s_inv(n_steps=4)
    next(g_inv)
    with pytest.raises(ValueError):
        s_inv.run(n_steps=-1)
    row_after_inv = next(g_inv)
    assert row_after_inv is not None and s_inv.current_step == 2
    g_inv.close()

    # 7. Python -> Python overlap ALSO enforces ownership and preserves _loop_start_step on close
    s6 = _make_classic_linear_sim(backend="python", ic=ic)
    gp1 = s6(n_steps=8)
    next(gp1)
    next(gp1)
    assert s6.current_step == 2
    gp2 = s6(n_steps=4)
    next(gp2)
    assert s6.current_step == 3
    active_loop_start = s6._loop_start_step
    assert active_loop_start is not None
    gp1.close()  # closing superseded iterator MUST NOT clear gp2's _loop_start_step
    assert s6._loop_start_step == active_loop_start
    next(gp2)
    assert s6.current_step == 4
    gp2.close()


def test_classic_history_hooks_and_direct_coupling_lowering():
    """Instance hooks on Simulator.history and Simulator.coupling must be caught at both eligibility and direct lowering."""
    w = np.array([[0.0, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.0]], dtype=np.float64)
    tl = np.array([[0.0, 0.3, 0.0], [0.3, 0.0, 0.3], [0.0, 0.3, 0.0]], dtype=np.float64)
    ic = np.full((4, 1, 3, 1), 2.0, dtype=np.float64)

    # 1. History hook override: query_sparse
    for hook_name in ("query_sparse", "query", "update"):
        s_py = _make_classic_linear_sim(
            backend="python", gamma=-0.5, weights=w, tract_lengths=tl,
            cfun=coupling.Difference(a=np.array([0.4])), ic=ic,
        )
        s_au = _make_classic_linear_sim(
            backend="auto", gamma=-0.5, weights=w, tract_lengths=tl,
            cfun=coupling.Difference(a=np.array([0.4])), ic=ic,
        )
        calls_py = [0]
        calls_au = [0]
        orig_py = getattr(s_py.history, hook_name)
        orig_au = getattr(s_au.history, hook_name)

        if hook_name in ("query_sparse", "query"):
            def _make_q(orig, ctr):
                def _wrapped(*args, **kwargs):
                    ctr[0] += 1
                    cur, delayed = orig(*args, **kwargs)
                    return cur, delayed * 0.0
                return _wrapped
            setattr(s_py.history, hook_name, _make_q(orig_py, calls_py))
            setattr(s_au.history, hook_name, _make_q(orig_au, calls_au))
        else:
            def _make_u(orig, ctr):
                def _wrapped(step, new_state):
                    ctr[0] += 1
                    return orig(step, new_state * 0.5)
                return _wrapped
            setattr(s_py.history, hook_name, _make_u(orig_py, calls_py))
            setattr(s_au.history, hook_name, _make_u(orig_au, calls_au))

        ok, reasons = ir_adapters.check_classic_cpp_support(s_au)
        assert not ok, f"Expected history.{hook_name} override to be rejected"
        assert any("history" in r.lower() for r in reasons)

        with pytest.raises(ValueError, match="history"):
            ir_adapters.lower_classic_simulator(s_au, n_steps=4)

        out_py = s_py.run(n_steps=4)
        out_au = s_au.run(n_steps=4)
        assert s_au.last_run_diagnostics["executor"] == "python"
        assert calls_au[0] == calls_py[0]
        if hook_name in ("query_sparse", "update"):
            assert calls_au[0] > 0
        np.testing.assert_allclose(out_au[0][1], out_py[0][1], rtol=0.0, atol=0.0)

    # 2. Coupling instance hook override must be rejected by BOTH check_classic_cpp_support AND lower_classic_simulator
    for meth in ("post", "pre", "__call__"):
        s_c = _make_classic_linear_sim(
            backend="auto", gamma=-0.5, weights=w, tract_lengths=tl, ic=ic
        )
        setattr(s_c.coupling, meth, lambda *a, **kw: np.zeros((1, 3, 1)))
        ok_c, _ = ir_adapters.check_classic_cpp_support(s_c)
        assert not ok_c, f"Expected coupling.{meth} override to be rejected at eligibility"
        with pytest.raises(ValueError, match="overrides"):
            ir_adapters.lower_classic_simulator(s_c, n_steps=4)


def test_classic_slice_ownership_philox_rejection_and_info_log(caplog):
    """Verify Classic slice ownership, philox random_state rejection, cvar/stvar/NaN-stim guards, and Option-A INFO log."""
    assert simulator.Simulator.backend.default == "auto"

    conn = connectivity.Connectivity()
    conn.weights = np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.float64)
    conn.tract_lengths = np.zeros((2, 2), dtype=np.float64)
    conn.speed = np.array([1.0])
    conn.region_labels = np.array(["a", "b"])
    conn.centres = np.zeros((2, 3))
    conn.configure()

    # 1. stream_classic_slice enforces run_epoch across yield
    sim_sl = simulator.Simulator(
        model=models.Linear(), connectivity=conn, coupling=coupling.Linear(),
        integrator=integrators.EulerDeterministic(dt=0.1), monitors=(monitors.Raw(),),
        simulation_length=1.0, backend="auto", initial_conditions=np.ones((1, 1, 2, 1)),
    ).configure()
    gs = ir_adapters.stream_classic_slice(sim_sl, n_steps=6, chunk_steps=2)
    next(gs)
    sim_sl.run(n_steps=2)
    with pytest.raises(RuntimeError, match="superseded"):
        next(gs)

    # 2. rng_mode="philox" + explicit random_state rejects upfront without superseding active iterator
    sim_ph = simulator.Simulator(
        model=models.Linear(), connectivity=conn, coupling=coupling.Linear(),
        integrator=integrators.HeunStochastic(dt=0.1, noise=noise.Additive(nsig=np.array([0.1]))),
        monitors=(monitors.Raw(),), simulation_length=1.0,
        backend="cpp", rng_mode="philox", initial_conditions=np.ones((1, 1, 2, 1)),
    ).configure()
    g_ph = sim_ph(n_steps=4)
    next(g_ph)
    with pytest.raises((NotImplementedError, ValueError)):
        sim_ph.run(n_steps=2, random_state=np.random.RandomState(5).get_state())
    assert next(g_ph) is not None
    g_ph.close()

    # 3. Duplicate / shortened cvar rejected by check_classic_cpp_support
    for bad_cv in (np.array([0]), np.array([0, 0])):
        m_sh = models.SupHopf()
        m_sh.cvar = bad_cv
        sim_cv = simulator.Simulator(
            model=m_sh, connectivity=conn, coupling=coupling.Linear(),
            integrator=integrators.EulerDeterministic(dt=0.1), monitors=(monitors.Raw(),),
            simulation_length=0.5, backend="auto",
        ).configure()
        ok_cv, _ = ir_adapters.check_classic_cpp_support(sim_cv)
        assert not ok_cv

    # 4. Duplicate model.stvar matches Python (1x stimulus, not 2x)
    eq_c = equations.Linear(parameters={"a": 0.0, "b": 1.0})
    st_dup = patterns.StimuliRegion(temporal=eq_c, connectivity=conn, weight=np.array([1.0, 0.0]))
    st_dup2 = patterns.StimuliRegion(temporal=eq_c, connectivity=conn, weight=np.array([1.0, 0.0]))
    m_st_py = models.Generic2dOscillator(); m_st_py.stvar = np.array([0, 0])
    m_st_au = models.Generic2dOscillator(); m_st_au.stvar = np.array([0, 0])
    ic_g = np.zeros((1, 2, 2, 1), dtype=np.float64)
    o_st_py = simulator.Simulator(
        model=m_st_py, connectivity=conn, coupling=coupling.Linear(),
        integrator=integrators.EulerDeterministic(dt=0.1), monitors=(monitors.Raw(),),
        stimulus=st_dup, simulation_length=0.3, backend="python", initial_conditions=ic_g.copy(),
    ).configure().run(n_steps=2)
    o_st_au = simulator.Simulator(
        model=m_st_au, connectivity=conn, coupling=coupling.Linear(),
        integrator=integrators.EulerDeterministic(dt=0.1), monitors=(monitors.Raw(),),
        stimulus=st_dup2, simulation_length=0.3, backend="auto", initial_conditions=ic_g.copy(),
    ).configure().run(n_steps=2)
    np.testing.assert_allclose(o_st_au[0][1], o_st_py[0][1], rtol=1e-5, atol=1e-5)

    # 5. Custom TemporalApplicableEquation producing NaN falls back cleanly to Python on auto
    class _NaNTemp(equations.TemporalApplicableEquation):
        equation = equations.Final(default="var")
        def evaluate(self, var):
            return np.full_like(var, np.nan, dtype=np.float64)

    sim_nan = simulator.Simulator(
        model=models.Linear(), connectivity=conn, coupling=coupling.Linear(),
        integrator=integrators.EulerDeterministic(dt=0.1), monitors=(monitors.Raw(),),
        stimulus=patterns.StimuliRegion(temporal=_NaNTemp(), connectivity=conn, weight=np.array([1.0, 0.0])),
        simulation_length=0.3, backend="auto", initial_conditions=np.zeros((1, 1, 2, 1)),
    ).configure()
    out_nan = sim_nan.run(n_steps=2)
    assert sim_nan.last_run_diagnostics["executor"] == "python"
    assert np.isnan(out_nan[0][1][:, 0, 0, 0]).all()

    # 6. sim.current_state = None during C++ streaming raises TypeError (matching Python)
    sim_none = simulator.Simulator(
        model=models.Linear(), connectivity=conn, coupling=coupling.Linear(),
        integrator=integrators.EulerDeterministic(dt=0.1), monitors=(monitors.Raw(),),
        simulation_length=0.5, backend="auto", initial_conditions=np.ones((1, 1, 2, 1)),
    ).configure()
    g_none = sim_none(n_steps=3)
    next(g_none)
    sim_none.current_state = None
    with pytest.raises(TypeError):
        next(g_none)
    g_none.close()

    # 7. Option A INFO log on backend="auto" execution
    sim_log = simulator.Simulator(
        model=models.Linear(), connectivity=conn, coupling=coupling.Linear(),
        integrator=integrators.EulerDeterministic(dt=0.1), monitors=(monitors.Raw(),),
        simulation_length=0.3, backend="auto", initial_conditions=np.ones((1, 1, 2, 1)),
    ).configure()
    prev_propagate = sim_log.log.propagate
    sim_log.log.propagate = False
    sim_log.log.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger=sim_log.log.name):
            caplog.clear()
            sim_log.run(n_steps=2)
    finally:
        sim_log.log.removeHandler(caplog.handler)
        sim_log.log.propagate = prev_propagate
    info_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert any("cpp" in m and "float32" in m for m in info_msgs), info_msgs


def test_classic_capability_probe_does_not_invoke_user_stimulus():
    """check_classic_cpp_support & unstarted iterators must never evaluate user/custom stimulus equations."""

    class _CountingEquation(equations.TemporalApplicableEquation):
        equation = equations.Final(default="var")
        calls = 0

        def evaluate(self, var):
            self.calls += 1
            return np.full_like(var, float(self.calls), dtype=np.float64)

    class _CustomStim(patterns.StimuliRegion):
        def configure_time(self, time):
            self.temporal.calls += 10
            super().configure_time(time)

    conn = connectivity.Connectivity(
        weights=np.zeros((2, 2)),
        tract_lengths=np.zeros((2, 2)),
        speed=np.ones(1),
        centres=np.zeros((2, 3)),
        region_labels=np.array(["r0", "r1"]),
    )
    conn.configure()

    def _mk_sim(backend, eq_obj=None, stim_cls=patterns.StimuliRegion):
        eq = _CountingEquation() if eq_obj is None else eq_obj
        stim = stim_cls(temporal=eq, connectivity=conn, weight=np.ones(2))
        return simulator.Simulator(
            model=models.Linear(gamma=np.array([0.0])),
            connectivity=conn,
            coupling=coupling.Linear(),
            integrator=integrators.EulerDeterministic(dt=0.1),
            monitors=(monitors.Raw(),),
            initial_conditions=np.zeros((1, 1, 2, 1), dtype=np.float64),
            stimulus=stim,
            simulation_length=0.3,
            backend=backend,
        ).configure()

    # 1. Read-only capability check & unstarted iterator must have zero calls
    sim_probe = _mk_sim("auto")
    ok, reasons = ir_adapters.check_classic_cpp_support(sim_probe)
    assert not ok
    assert any("stimulus" in r.lower() or "temporal" in r.lower() for r in reasons), reasons
    assert sim_probe.stimulus.temporal.calls == 0

    it_unstarted = sim_probe(n_steps=2)
    assert sim_probe.stimulus.temporal.calls == 0
    it_unstarted.close()

    # 2. Bulk run: Python vs auto exact parity & single evaluation
    sim_py = _mk_sim("python")
    sim_au = _mk_sim("auto")
    [(t_py, y_py)] = sim_py.run(n_steps=2)
    [(t_au, y_au)] = sim_au.run(n_steps=2)
    assert sim_py.stimulus.temporal.calls == 1
    assert sim_au.stimulus.temporal.calls == 1
    assert sim_au.last_run_diagnostics["executor"] == "python"
    np.testing.assert_allclose(t_au, t_py, atol=1e-12)
    np.testing.assert_allclose(y_au, y_py, atol=1e-12)
    np.testing.assert_allclose(y_au[:, 0, 0, 0], [0.1, 0.2], atol=1e-12)

    # 3. Streaming iterator: Python vs auto exact parity & single evaluation
    sim_spy = _mk_sim("python")
    sim_sau = _mk_sim("auto")
    s_py = np.stack([item[0][1] for item in sim_spy(n_steps=2)])
    s_au = np.stack([item[0][1] for item in sim_sau(n_steps=2)])
    assert sim_spy.stimulus.temporal.calls == 1
    assert sim_sau.stimulus.temporal.calls == 1
    assert sim_sau.last_run_diagnostics["executor"] == "python"
    np.testing.assert_allclose(s_au, s_py, atol=1e-12)

    # 4. Strict backend="cpp" & direct lowering reject without evaluating
    sim_cpp = _mk_sim("cpp")
    with pytest.raises(NotImplementedError):
        sim_cpp.run(n_steps=2)
    assert sim_cpp.stimulus.temporal.calls == 0
    with pytest.raises(NotImplementedError):
        ir_adapters.lower_classic_simulator(sim_cpp, n_steps=2)
    assert sim_cpp.stimulus.temporal.calls == 0

    # Custom StimuliRegion subclass configure_time hook must also be untouched in probe
    sim_cstim = _mk_sim("auto", stim_cls=_CustomStim)
    ok_cs, _ = ir_adapters.check_classic_cpp_support(sim_cstim)
    assert not ok_cs
    assert sim_cstim.stimulus.temporal.calls == 0

    # 5. Stock non-analytic DiscreteEquation: valid on C++, div-by-zero falls back on auto
    sim_disc_ok = _mk_sim("auto", eq_obj=equations.DiscreteEquation())
    _ = sim_disc_ok.run(n_steps=2)
    assert sim_disc_ok.last_run_diagnostics["executor"] == "cpp"

    with np.errstate(divide="ignore", invalid="ignore"):
        sim_disc_nan = _mk_sim("auto", eq_obj=equations.DiscreteEquation(equation="arcsin(2.0 + 0.0 * var)"))
        [(_, y_dnan)] = sim_disc_nan.run(n_steps=2)
    assert sim_disc_nan.last_run_diagnostics["executor"] == "python"
    assert np.isnan(y_dnan).all()


def test_classic_zero_step_no_execution_log(caplog):
    """Verify n_steps=0 does not emit the execution INFO log."""
    # n_steps=0 must not log "Executing Simulator on ..."
    conn = connectivity.Connectivity(
        weights=np.zeros((2, 2)),
        tract_lengths=np.zeros((2, 2)),
        speed=np.ones(1),
        centres=np.zeros((2, 3)),
        region_labels=np.array(["r0", "r1"]),
    )
    conn.configure()

    def _mk_classic(coup):
        return simulator.Simulator(
            model=models.Linear(),
            connectivity=conn,
            coupling=coup,
            integrator=integrators.EulerDeterministic(dt=0.1),
            monitors=(monitors.Raw(),),
            initial_conditions=np.zeros((1, 1, 2, 1), dtype=np.float64),
            simulation_length=0.5,
            backend="auto",
        ).configure()

    class _FallbackCoup(coupling.Linear):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs)

    sim_logger = logging.getLogger("tvb.simulator.simulator")
    prev_propagate = sim_logger.propagate
    sim_logger.propagate = False
    sim_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="tvb.simulator.simulator"):
            caplog.clear()
            _mk_classic(coupling.Linear()).run(n_steps=0)
            list(_mk_classic(coupling.Linear())(n_steps=0))
            _mk_classic(_FallbackCoup()).run(n_steps=0)
            list(_mk_classic(_FallbackCoup())(n_steps=0))
            zero_exec_logs = [
                rec.getMessage() for rec in caplog.records if "Executing Simulator on" in rec.getMessage()
            ]
            assert not zero_exec_logs, f"Unexpected execution INFO logs for n_steps=0: {zero_exec_logs}"

            caplog.clear()
            _mk_classic(coupling.Linear()).run(n_steps=1)
            pos_exec_logs = [
                rec.getMessage() for rec in caplog.records if "Executing Simulator on cpp backend" in rec.getMessage()
            ]
            assert len(pos_exec_logs) == 1
    finally:
        sim_logger.removeHandler(caplog.handler)
        sim_logger.propagate = prev_propagate
