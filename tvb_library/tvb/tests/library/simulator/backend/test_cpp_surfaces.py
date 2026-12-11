# -*- coding: utf-8 -*-
"""Surface coupling, ROI pooling/broadcasting, mixed networks, monitors, and benchmarks for ``cpp``.

Covers:
- Nonlinear and multi-channel local coupling on synthetic cortical surfaces (3-way parity).
- Mixed cortical surface + regional subcortical ``NetworkSet`` execution.
- Surface stimuli, ``BoldRegionROI``, and vertex-space ``EEG`` / ``MEG`` / ``iEEG`` monitors.
- Non-local-coupling models, ``WilsonCowan(shift_sigmoid=True)``, ``ReducedSet*``, and public ``mosaic.Simulator`` surfaces.
- 16,384-vertex / 76-ROI cortical mesh memory budget and runtime smoke.
"""

from __future__ import annotations

import resource
import sys
import time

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
from tvb.datatypes.sensors import SensorsEEG, SensorsInternal, SensorsMEG
from tvb.datatypes.surfaces import CorticalSurface
from tvb.simulator import coupling, integrators, models, monitors
from tvb.simulator.mosaic import (
    InterProjection,
    IntraProjection,
    LocalConnectivityProjection,
    NetworkSet,
    Simulator as MosaicSimulator,
    Stim,
    Subnetwork,
    coupling as mosaic_coupling,
)
from tvb.simulator.simulator import Simulator as ClassicSimulator

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")
if not hasattr(_cpp, "ir"):
    pytest.skip(
        "_cpp.ir submodule not available in this build",
        allow_module_level=True,
    )

ir = _cpp.ir

from tvb.simulator.backend.cpp import (
    CppBackend,
    ir_adapters,
    notebook as cpp_notebook,
)
from tvb.simulator.backend.cpp.ir_adapters import (
    _extract_sv_bounds,
    lower_classic_simulator,
    lower_mosaic_network,
    run_classic_slice,
    run_mosaic_slice,
)

from ._cpp_helpers import (
    ASYM_WEIGHTS_3,
    DELAY_STEPS_3,
    SURF_LOCAL_DENSE_6,
    SURF_VERTEX_RM_3,
    install_euclidean_geodesic_fallback,
    make_connectivity,
    make_synthetic_cortex,
)

_SURF_DT = 0.05
_SURF_PERIOD = 0.25  # istep = 5

_SURF_WEIGHTS_5_DENSE = np.array(
    [
        [0.0, 0.45, 0.20, 0.35, 0.10],
        [0.30, 0.0, 0.50, 0.15, 0.25],
        [0.25, 0.40, 0.0, 0.30, 0.20],
        [0.40, 0.10, 0.35, 0.0, 0.45],
        [0.15, 0.35, 0.20, 0.50, 0.0],
    ],
    dtype=np.float64,
)

_SURF_WEIGHTS_5_SPARSE = np.array(
    [
        [0.0, 0.40, 0.20, 0.15, 0.05],
        [0.30, 0.0, 0.35, 0.0, 0.25],
        [0.10, 0.25, 0.0, 0.45, 0.15],
        [0.20, 0.0, 0.30, 0.0, 0.35],
        [0.15, 0.35, 0.10, 0.20, 0.0],
    ],
    dtype=np.float64,
)

_SURF_DELAY_STEPS_5 = np.array(
    [
        [0.0, 1.0, 3.0, 2.0, 4.0],
        [2.0, 0.0, 1.0, 3.0, 2.0],
        [3.0, 2.0, 0.0, 1.0, 4.0],
        [1.0, 4.0, 2.0, 0.0, 3.0],
        [4.0, 2.0, 3.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

_SURF_FULL_RM_5 = np.array([0, 0, 1, 1, 2, 2, 3, 4], dtype=np.int32)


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


def _run_mosaic_python_oracle(
    nets: NetworkSet,
    initial_states: list[np.ndarray],
    n_steps: int,
) -> list[np.ndarray]:
    """Execute pure-Python ``NetworkSet.step`` oracle and record per-subnet Raw VOIs."""
    nets.configure()
    xs = nets.zero_states([x.copy() for x in initial_states])
    nets.init_projection_buffers(xs)

    traces = [[] for _ in nets.subnets]
    for step in range(1, int(n_steps) + 1):
        xs = nets.step(step, xs)
        for si, (sn, x) in enumerate(zip(nets.subnets, xs)):
            obs = sn.model.observe(x).sum(axis=-1)[..., None]
            traces[si].append(obs.copy())

    return [np.asarray(tr, dtype=np.float64) for tr in traces]


def _run_mosaic_sim(nets, mons, sim_length, backend, ics):
    sim = MosaicSimulator(
        nets=nets,
        monitors=mons,
        simulation_length=sim_length,
        backend=backend,
    )
    sim.configure()
    return sim.run(initial_conditions=ics)


def _deterministic_ic_for_model(
    model,
    n_nodes: int,
    horizon: int = 1,
    seed: int = 123,
) -> np.ndarray:
    """Build deterministic in-range initial conditions ``(horizon, nvar, n_nodes, n_modes)``."""
    rng = np.random.RandomState(seed)
    n_modes = int(getattr(model, "number_of_modes", 1))
    ic = np.empty((horizon, model.nvar, n_nodes, n_modes), dtype=np.float64)
    svr = model.state_variable_range
    for vi, sv in enumerate(model.state_variables):
        lo, hi = svr[sv]
        span = float(hi) - float(lo)
        # Keep comfortably inside the interior of state_variable_range.
        low = float(lo) + 0.15 * span
        high = float(hi) - 0.15 * span
        ic[:, vi, :, :] = rng.uniform(low, high, size=(horizon, n_nodes, n_modes))
    return ic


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


def _local_coupling_model_cases():
    """Return 7 nonlinear & multi-channel local-coupling model test fixtures."""

    def _wilson_cowan():
        m = models.WilsonCowan(
            variables_of_interest=("E", "I"),
        )
        x0 = np.array(
            [
                [0.12, 0.42, 0.25, 0.58, 0.18, 0.47, 0.31, 0.22],
                [0.35, 0.15, 0.48, 0.21, 0.52, 0.19, 0.28, 0.40],
            ],
            dtype=np.float64,
        )[..., None]
        return m, x0, 0.05, 0.35, 0.8, 20

    def _jansen_rit():
        m = models.JansenRit(
            variables_of_interest=("y0", "y1", "y2", "y3", "y4", "y5"),
        )
        x0 = np.array(
            [
                [0.05, -0.04, 0.08, -0.02, 0.06, -0.05, 0.03, -0.01],
                [12.0, 18.5, 9.2, 22.1, 14.8, 7.5, 16.0, 11.4],
                [6.5, 11.0, 4.2, 13.5, 8.1, 3.9, 9.4, 5.8],
                [0.10, -0.15, 0.22, -0.08, 0.14, -0.18, 0.06, -0.05],
                [0.40, -0.35, 0.55, -0.20, 0.30, -0.45, 0.15, -0.10],
                [-0.25, 0.30, -0.18, 0.42, -0.12, 0.28, -0.20, 0.15],
            ],
            dtype=np.float64,
        )[..., None]
        return m, x0, 0.02, 0.015, 0.6, 20

    def _generic2d():
        # Non-unit gamma=3.5 exposes any bug scaling local_coupling*V by gamma.
        m = models.Generic2dOscillator(
            gamma=np.array([3.5]),
            d=np.array([0.25]),
            tau=np.array([1.2]),
            variables_of_interest=("V", "W"),
        )
        x0 = np.array(
            [
                [-0.75, 0.60, -0.30, 0.85, 0.15, -0.55, 0.40, -0.20],
                [0.25, -0.40, 0.55, -0.15, 0.35, -0.50, 0.10, 0.30],
            ],
            dtype=np.float64,
        )[..., None]
        return m, x0, 0.05, 0.25, 0.9, 20

    def _larter_breakspear():
        m = models.LarterBreakspear(
            C=np.array([0.25]),
            aee=np.array([0.5]),
            variables_of_interest=("V", "W", "Z"),
        )
        x0 = np.array(
            [
                [-0.42, 0.31, -0.18, 0.44, 0.09, -0.35, 0.22, -0.27],
                [0.12, 0.45, 0.28, 0.09, 0.51, 0.19, 0.33, 0.41],
                [-0.15, 0.18, -0.04, 0.24, -0.21, 0.11, 0.08, -0.13],
            ],
            dtype=np.float64,
        )[..., None]
        return m, x0, 0.05, 0.35, 1.2, 20

    def _kuramoto():
        m = models.Kuramoto(
            omega=np.array([0.65]),
            variables_of_interest=("theta",),
        )
        x0 = np.array(
            [[0.25, 1.85, 0.70, 2.90, 1.35, 4.10, 2.20, 5.05]],
            dtype=np.float64,
        )[..., None]
        return m, x0, 0.05, 0.30, 0.9, 20

    def _zerlaut1():
        # Non-zero K_ext_i ensures BOTH lc_E (ch 0) and lc_I (ch 1) enter dfun.
        m = models.ZerlautAdaptationFirstOrder(
            K_ext_e=np.array([400]),
            K_ext_i=np.array([150]),
            weight_noise=np.array([0.04]),
            external_input_ex_ex=np.array([0.015]),
            external_input_ex_in=np.array([0.005]),
            external_input_in_ex=np.array([0.012]),
            external_input_in_in=np.array([0.006]),
            variables_of_interest=("E", "I", "W_e", "W_i", "ou_drift"),
        )
        x0 = np.array(
            [
                [0.015, 0.045, 0.022, 0.058, 0.018, 0.050, 0.030, 0.025],  # E
                [0.028, 0.062, 0.035, 0.018, 0.054, 0.024, 0.040, 0.032],  # I
                [18.0, 32.0, 24.0, 40.0, 15.0, 36.0, 22.0, 28.0],          # W_e
                [3.0, 7.0, 5.0, 9.0, 4.0, 8.0, 6.0, 4.5],                  # W_i
                [-0.5, 0.3, 0.1, -0.2, 0.4, -0.3, 0.2, 0.05],              # ou_drift
            ],
            dtype=np.float64,
        )[..., None]
        return m, x0, 0.2, 0.20, 0.8, 15

    def _zerlaut2():
        # Non-zero K_ext_i and S_i=0.65 verify both lc_E/lc_I and S_i*c_0 + lc_E.
        m = models.ZerlautAdaptationSecondOrder(
            K_ext_e=np.array([400]),
            K_ext_i=np.array([150]),
            S_i=np.array([0.65]),
            weight_noise=np.array([0.04]),
            external_input_ex_ex=np.array([0.015]),
            external_input_ex_in=np.array([0.005]),
            external_input_in_ex=np.array([0.012]),
            external_input_in_in=np.array([0.006]),
            variables_of_interest=("E", "I", "C_ee", "C_ei", "C_ii", "W_e", "W_i", "ou_drift"),
        )
        x0 = np.array(
            [
                [0.015, 0.045, 0.022, 0.058, 0.018, 0.050, 0.030, 0.025],   # E
                [0.028, 0.062, 0.035, 0.018, 0.054, 0.024, 0.040, 0.032],   # I
                [1.2e-4, 2.0e-4, 1.5e-4, 2.4e-4, 1.1e-4, 1.9e-4, 1.6e-4, 1.4e-4],
                [3.0e-5, -2.5e-5, 4.5e-5, -1.5e-5, 2.0e-5, -3.0e-5, 1.0e-5, -1.0e-5],
                [1.3e-4, 1.8e-4, 1.4e-4, 2.1e-4, 1.2e-4, 1.7e-4, 1.5e-4, 1.3e-4],
                [18.0, 32.0, 24.0, 40.0, 15.0, 36.0, 22.0, 28.0],           # W_e
                [3.0, 7.0, 5.0, 9.0, 4.0, 8.0, 6.0, 4.5],                   # W_i
                [-0.5, 0.3, 0.1, -0.2, 0.4, -0.3, 0.2, 0.05],               # ou_drift
            ],
            dtype=np.float64,
        )[..., None]
        return m, x0, 0.2, 0.20, 0.8, 15

    return [
        pytest.param(_wilson_cowan, id="WilsonCowan"),
        pytest.param(_jansen_rit, id="JansenRit"),
        pytest.param(_generic2d, id="Generic2dOscillator"),
        pytest.param(_larter_breakspear, id="LarterBreakspear"),
        pytest.param(_kuramoto, id="Kuramoto"),
        pytest.param(_zerlaut1, id="ZerlautAdaptationFirstOrder"),
        pytest.param(_zerlaut2, id="ZerlautAdaptationSecondOrder"),
    ]


def _rss_bytes() -> int:
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return rss if sys.platform == "darwin" else rss * 1024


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


def test_surface_larter_breakspear_nonlinear_local_coupling():
    n_steps = 40
    sim_len = n_steps * _SURF_DT

    # Determine horizon from a configured 5-ROI connectivity.
    conn_probe = make_connectivity(_SURF_WEIGHTS_5_DENSE, _SURF_DELAY_STEPS_5, _SURF_DT, cortical=False)
    conn_probe.set_idelays(_SURF_DT)
    horizon = int(conn_probe.horizon)
    assert horizon == 5

    # Unequal vertex initial conditions across time, across vertices within
    # each ROI, and non-zero on unmapped subcortical ROIs (indices 6, 7).
    rng = np.random.RandomState(2026)
    base_v = np.array([-0.42, 0.31, -0.18, 0.44, 0.09, -0.35, 0.22, -0.27])
    base_w = np.array([0.12, 0.45, 0.28, 0.09, 0.51, 0.19, 0.33, 0.41])
    base_z = np.array([-0.15, 0.18, -0.04, 0.24, -0.21, 0.11, 0.08, -0.13])
    ic = np.zeros((horizon, 3, 8, 1), dtype=np.float64)
    for t in range(horizon):
        drift = 0.04 * (t - horizon // 2)
        ic[t, 0, :, 0] = base_v + drift + rng.uniform(-0.03, 0.03, size=8)
        ic[t, 1, :, 0] = base_w + 0.5 * drift + rng.uniform(-0.02, 0.02, size=8)
        ic[t, 2, :, 0] = base_z - 0.3 * drift + rng.uniform(-0.02, 0.02, size=8)

    def _build_lb_surface(lc_strength):
        conn = make_connectivity(_SURF_WEIGHTS_5_DENSE, _SURF_DELAY_STEPS_5, _SURF_DT, cortical=False)
        cortex = make_synthetic_cortex(conn, coupling_strength=lc_strength)
        model = models.LarterBreakspear(
            C=np.array([0.25]),
            aee=np.array([0.5]),
            variables_of_interest=("V", "W", "Z"),
        )
        sim = ClassicSimulator(
            connectivity=conn,
            surface=cortex,
            model=model,
            coupling=coupling.Linear(a=np.array([0.35]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=_SURF_DT),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=_SURF_PERIOD)],
            simulation_length=sim_len,
        ).configure()
        return sim

    sim_ref = _build_lb_surface(lc_strength=1.2)
    sim_ir = _build_lb_surface(lc_strength=1.2)
    sim_nolc = _build_lb_surface(lc_strength=0.0)

    # Verify Cortex unmapped-ROI padding and cvar-only ROI-pooled history ring.
    assert sim_ir.number_of_nodes == 8
    assert sim_ir.surface.number_of_vertices == 6
    np.testing.assert_array_equal(sim_ir.surface.region_mapping, _SURF_FULL_RM_5)
    assert sim_ir.surface.local_connectivity.matrix.shape == (8, 8)
    assert sim_ir.history.buffer.shape == (horizon, 1, 5, 1)

    net_spec, _, _ = lower_classic_simulator(sim_ir, n_steps=n_steps)
    compiled_net = ir.compile_network(net_spec)
    assert compiled_net.ir_version == 1
    assert compiled_net.subnets[0].hist_space == ir.SpaceKind.RoiPooled
    assert compiled_net.subnets[0].hist_n_nodes == 5
    assert compiled_net.subnets[0].has_local_coupling is True

    ref_out = sim_ref.run(n_steps=n_steps)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps)
    nolc_out = run_classic_slice(sim_nolc, n_steps=n_steps)

    for mi, ((t_ref, y_ref), (t_ir, y_ir)) in enumerate(zip(ref_out, ir_out)):
        np.testing.assert_array_equal(t_ir, t_ref)
        assert y_ir.shape == y_ref.shape
        np.testing.assert_allclose(
            y_ir,
            y_ref,
            rtol=2e-4,
            atol=2e-4,
            err_msg=f"LarterBreakspear surface monitor {mi} mismatch",
        )

    assert sim_ir.current_step == sim_ref.current_step
    np.testing.assert_allclose(
        sim_ir.current_state, sim_ref.current_state, rtol=2e-4, atol=2e-4
    )
    np.testing.assert_allclose(
        sim_ir.history.buffer, sim_ref.history.buffer, rtol=2e-4, atol=2e-4
    )

    # Disabling local coupling must produce a clearly distinct trajectory.
    diff_lc = np.max(np.abs(ir_out[0][1] - nolc_out[0][1]))
    assert diff_lc > 1e-3, f"Expected active LarterBreakspear local coupling, got diff={diff_lc}"


def test_surface_kuramoto_nonlinear_local_coupling():
    n_steps = 40
    sim_len = n_steps * _SURF_DT

    conn_probe = make_connectivity(_SURF_WEIGHTS_5_DENSE, _SURF_DELAY_STEPS_5, _SURF_DT, cortical=False)
    conn_probe.set_idelays(_SURF_DT)
    horizon = int(conn_probe.horizon)
    assert horizon == 5

    # Non-uniform phases across vertices within each ROI + unmapped subcortical ROIs.
    base_theta = np.array([0.25, 1.85, 0.70, 2.90, 1.35, 4.10, 2.20, 5.05])
    ic = np.zeros((horizon, 1, 8, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = base_theta + 0.12 * t

    def _build_kuramoto_surface(lc_strength):
        conn = make_connectivity(_SURF_WEIGHTS_5_DENSE, _SURF_DELAY_STEPS_5, _SURF_DT, cortical=False)
        cortex = make_synthetic_cortex(conn, coupling_strength=lc_strength)
        model = models.Kuramoto(
            omega=np.array([0.35, 0.75, 1.15, 0.55, 0.95], dtype=np.float64)
        )
        sim = ClassicSimulator(
            connectivity=conn,
            surface=cortex,
            model=model,
            coupling=coupling.Kuramoto(a=np.array([0.85])),
            integrator=integrators.HeunDeterministic(dt=_SURF_DT),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=_SURF_PERIOD)],
            simulation_length=sim_len,
        ).configure()
        return sim

    sim_ref = _build_kuramoto_surface(lc_strength=0.9)
    sim_ir = _build_kuramoto_surface(lc_strength=0.9)
    sim_nolc = _build_kuramoto_surface(lc_strength=0.0)

    net_spec, _, _ = lower_classic_simulator(sim_ir, n_steps=n_steps)
    compiled_net = ir.compile_network(net_spec)
    assert compiled_net.ir_version == 1
    assert compiled_net.subnets[0].hist_space == ir.SpaceKind.RoiPooled
    assert compiled_net.subnets[0].hist_n_nodes == 5
    assert compiled_net.subnets[0].has_local_coupling is True

    ref_out = sim_ref.run(n_steps=n_steps)
    ir_out = run_classic_slice(sim_ir, n_steps=n_steps)
    nolc_out = run_classic_slice(sim_nolc, n_steps=n_steps)

    for mi, ((t_ref, y_ref), (t_ir, y_ir)) in enumerate(zip(ref_out, ir_out)):
        np.testing.assert_array_equal(t_ir, t_ref)
        assert y_ir.shape == y_ref.shape
        np.testing.assert_allclose(
            y_ir,
            y_ref,
            rtol=2e-4,
            atol=2e-4,
            err_msg=f"Kuramoto surface monitor {mi} mismatch",
        )

    assert sim_ir.current_step == sim_ref.current_step
    np.testing.assert_allclose(
        sim_ir.current_state, sim_ref.current_state, rtol=2e-4, atol=2e-4
    )
    np.testing.assert_allclose(
        sim_ir.history.buffer, sim_ref.history.buffer, rtol=2e-4, atol=2e-4
    )

    # Disabling local coupling must produce a clearly distinct trajectory.
    diff_lc = np.max(np.abs(ir_out[0][1] - nolc_out[0][1]))
    assert diff_lc > 1e-2, f"Expected active Kuramoto local coupling, got diff={diff_lc}"


@pytest.mark.parametrize("case_fn", _local_coupling_model_cases())
def test_local_coupling_models_3way_surface_parity(case_fn):
    """Verify C++ ``IrRunner`` matches BOTH pure-Python ``NetworkSet``
    mosaic surface oracle AND classic Python ``Simulator`` across all 7
    nonlinear / multi-channel local-coupling models on a synthetic surface
    with nondiagonal CSR, unequal vertex values, and unmapped subcortical ROIs."""
    model_probe, x0, dt, c_a, lc_strength, n_steps = case_fn()
    model_name = type(model_probe).__name__

    # Build classic surface simulators (with active LC, IR, and zero-LC control).
    conn_probe = make_connectivity(_SURF_WEIGHTS_5_SPARSE, _SURF_DELAY_STEPS_5, dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    assert horizon == 5

    # Tile constant x0 across horizon so classic and mosaic start from identical prehistory.
    ic_classic = np.broadcast_to(x0[None, ...], (horizon,) + x0.shape).copy()

    def _build_classic(strength: float):
        m, _, _, _, _, _ = case_fn()
        conn = make_connectivity(_SURF_WEIGHTS_5_SPARSE, _SURF_DELAY_STEPS_5, dt)
        ctx = make_synthetic_cortex(conn, coupling_strength=strength)
        return ClassicSimulator(
            connectivity=conn,
            surface=ctx,
            model=m,
            coupling=coupling.Linear(a=np.array([c_a]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_classic.copy(),
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt,
        ).configure()

    def _build_mosaic(strength: float):
        m, _, _, _, _, _ = case_fn()
        conn = make_connectivity(_SURF_WEIGHTS_5_SPARSE, _SURF_DELAY_STEPS_5, dt)
        ctx = make_synthetic_cortex(conn, coupling_strength=strength)
        lcp = LocalConnectivityProjection.from_cortex(ctx)
        cvar_idx = np.asarray(m.cvar, dtype=int).ravel()
        coupling_terms = getattr(m, "coupling_terms", None)
        n_tgt = min(cvar_idx.size, len(coupling_terms)) if coupling_terms else cvar_idx.size
        intra = IntraProjection(
            weights=sp.csr_matrix(_SURF_WEIGHTS_5_SPARSE.copy()),
            lengths=sp.csr_matrix(conn.tract_lengths.copy()),
            cv=1.0,
            dt=dt,
            scale=1.0,
            source_cvar=cvar_idx[:n_tgt].copy(),
            target_cvar=np.arange(n_tgt, dtype=int),
            cfun=mosaic_coupling.Linear(a=np.array([c_a]), b=np.array([0.0])),
        )
        sn = Subnetwork(
            name="cortex",
            model=m,
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=8,
            projections=[intra],
            local_connectivity=lcp,
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure()

    sim_py = _build_classic(lc_strength)
    sim_ir = _build_classic(lc_strength)
    sim_nolc = _build_classic(0.0)

    nets_py = _build_mosaic(lc_strength)
    nets_ir = _build_mosaic(lc_strength)

    # Verify compiled IR has ROI-pooled history ring and active local coupling.
    net_spec, _ = lower_mosaic_network(nets_ir, nstep=n_steps)
    compiled = ir.compile_network(net_spec)
    assert compiled.subnets[0].hist_space == ir.SpaceKind.RoiPooled
    assert compiled.subnets[0].hist_n_nodes == 5
    assert compiled.subnets[0].has_local_coupling is True

    # Run all four executions: classic Python, classic C++ IR, mosaic Python oracle, mosaic C++ IR.
    [(_, y_classic_py)] = sim_py.run(n_steps=n_steps)
    [(_, y_classic_ir)] = run_classic_slice(sim_ir, n_steps=n_steps)
    [(_, y_classic_nolc)] = run_classic_slice(sim_nolc, n_steps=n_steps)
    [y_mosaic_py] = _run_mosaic_python_oracle(nets_py, [x0], n_steps)
    [(_, y_mosaic_ir)] = run_mosaic_slice(nets_ir, nstep=n_steps, initial_states=[x0])

    assert y_classic_ir.shape == y_classic_py.shape == y_mosaic_py.shape == y_mosaic_ir.shape
    assert np.all(np.isfinite(y_classic_ir))
    assert np.all(np.isfinite(y_mosaic_ir))

    # Tolerances account for float32 C++ runner vs float64 Python oracles (especially
    # finite-difference 2nd-order Zerlaut sensitivities).
    rtol = 1e-3 if "Zerlaut" in model_name else 3e-4
    atol = 5e-4 if "Zerlaut" in model_name else 2e-4

    # 1. Pure-Python mosaic surface oracle (float64 history) matches classic Python
    # Simulator (float32 SparseHistory buffer) to float32 history precision.
    np.testing.assert_allclose(
        y_mosaic_py,
        y_classic_py,
        rtol=1e-6,
        atol=1e-6,
        err_msg=f"{model_name}: pure-Python mosaic oracle vs classic Python mismatch",
    )
    # 2. C++ classic IrRunner matches classic Python Simulator.
    np.testing.assert_allclose(
        y_classic_ir,
        y_classic_py,
        rtol=rtol,
        atol=atol,
        err_msg=f"{model_name}: classic C++ IrRunner vs classic Python mismatch",
    )
    # 3. C++ mosaic IrRunner matches pure-Python mosaic surface oracle.
    np.testing.assert_allclose(
        y_mosaic_ir,
        y_mosaic_py,
        rtol=rtol,
        atol=atol,
        err_msg=f"{model_name}: mosaic C++ IrRunner vs mosaic Python oracle mismatch",
    )
    # 4. C++ mosaic IrRunner matches C++ classic IrRunner tightly.
    np.testing.assert_allclose(
        y_mosaic_ir,
        y_classic_ir,
        rtol=1e-6,
        atol=1e-6,
        err_msg=f"{model_name}: mosaic C++ vs classic C++ mismatch",
    )

    # 5. Active local coupling must visibly change the trajectory (non-vacuous test).
    lc_delta = float(np.max(np.abs(y_classic_ir - y_classic_nolc)))
    assert lc_delta > 1e-4, (
        f"{model_name}: local coupling appears inactive (max delta={lc_delta})"
    )


def test_zerlaut_local_coupling_inhibitory_channel_active():
    """Verify Zerlaut 1st & 2nd order genuinely couple BOTH ch 0 (L @ E) and ch 1 (L @ I)."""
    dt = 0.2
    n_steps = 10
    conn = make_connectivity(_SURF_WEIGHTS_5_SPARSE, _SURF_DELAY_STEPS_5, dt)
    conn.set_idelays(dt)
    horizon = int(conn.horizon)

    for cls in (models.ZerlautAdaptationFirstOrder, models.ZerlautAdaptationSecondOrder):
        is_z2 = cls is models.ZerlautAdaptationSecondOrder
        n_svar = 8 if is_z2 else 5
        x0 = np.zeros((n_svar, 8, 1), dtype=np.float64)
        x0[0, :, 0] = [0.02, 0.04, 0.015, 0.05, 0.025, 0.045, 0.03, 0.02]
        x0[1, :, 0] = [0.06, 0.01, 0.08, 0.02, 0.07, 0.015, 0.04, 0.03]
        if is_z2:
            x0[2, :, 0] = 1.5e-4
            x0[3, :, 0] = 2.0e-5
            x0[4, :, 0] = 1.5e-4
            x0[5, :, 0] = 20.0
            x0[6, :, 0] = 5.0
        else:
            x0[2, :, 0] = 20.0
            x0[3, :, 0] = 5.0
        ic = np.broadcast_to(x0[None, ...], (horizon,) + x0.shape).copy()

        def _run_with_ki(k_ext_i_val: int):
            c = make_connectivity(_SURF_WEIGHTS_5_SPARSE, _SURF_DELAY_STEPS_5, dt)
            ctx = make_synthetic_cortex(c, coupling_strength=1.0)
            m = cls(
                K_ext_e=np.array([400]),
                K_ext_i=np.array([k_ext_i_val]),
                external_input_ex_ex=np.array([0.01]),
                external_input_in_ex=np.array([0.01]),
                variables_of_interest=("E", "I"),
            )
            sim = ClassicSimulator(
                connectivity=c,
                surface=ctx,
                model=m,
                coupling=coupling.Linear(a=np.array([0.1]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                initial_conditions=ic.copy(),
                monitors=[monitors.Raw()],
                simulation_length=n_steps * dt,
            ).configure()
            return run_classic_slice(sim, n_steps=n_steps)[0][1]

        y_ki0 = _run_with_ki(0)
        y_ki200 = _run_with_ki(200)
        assert float(np.max(np.abs(y_ki200 - y_ki0))) > 1e-4, (
            f"{cls.__name__}: inhibitory local coupling channel lc_I did not affect trajectory"
        )


def test_mixed_cortical_surface_and_regional_subcortical_networkset():
    """Verify 2-subnet mixed-space NetworkSet (6-vertex/3-ROI cortical surface
    subnet coupled bidirectionally to a 2-node regional subcortical subnet)."""
    dt = 0.05
    n_steps = 25

    w_ctx_intra = ASYM_WEIGHTS_3.copy()
    d_ctx_intra = DELAY_STEPS_3.copy() * dt

    w_sub_intra = np.array([[0.0, 0.35], [0.25, 0.0]], dtype=np.float64)
    d_sub_intra = np.array([[0.0, 2.0], [1.0, 0.0]], dtype=np.float64) * dt

    # cortex (RoiPooled 3) -> subcortex (Node 2): shape (2, 3)
    w_ctx_to_sub = np.array(
        [[0.40, 0.15, 0.30], [0.10, 0.45, 0.25]], dtype=np.float64
    )
    d_ctx_to_sub = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 2.0]], dtype=np.float64) * dt

    # subcortex (Node 2) -> cortex (RoiPooled 3 -> broadcast to 6 vertices): shape (3, 2)
    w_sub_to_ctx = np.array(
        [[0.35, 0.20], [0.15, 0.40], [0.25, 0.30]], dtype=np.float64
    )
    d_sub_to_ctx = np.array([[2.0, 1.0], [1.0, 3.0], [3.0, 2.0]], dtype=np.float64) * dt

    x0_ctx = np.array(
        [
            [-0.60, 0.45, -0.25, 0.70, 0.10, -0.50],
            [0.30, -0.35, 0.50, -0.20, 0.25, -0.40],
        ],
        dtype=np.float64,
    )[..., None]
    x0_sub = np.array(
        [
            [0.55, -0.45],
            [-0.25, 0.35],
        ],
        dtype=np.float64,
    )[..., None]

    def _build_mixed_network(inter_scale: float = 1.0, lc_strength: float = 0.7):
        lcp = LocalConnectivityProjection(
            matrix=sp.csr_matrix(SURF_LOCAL_DENSE_6.copy()),
            coupling_strength=np.array([lc_strength], dtype=np.float64),
            n_vertices=6,
            region_mapping=SURF_VERTEX_RM_3.copy(),
            n_rois=3,
        ).configure(n_nodes=6)

        ctx_intra = IntraProjection(
            weights=sp.csr_matrix(w_ctx_intra),
            lengths=sp.csr_matrix(d_ctx_intra),
            cv=1.0,
            dt=dt,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=mosaic_coupling.Linear(a=np.array([0.25]), b=np.array([0.0])),
        )
        sn_ctx = Subnetwork(
            name="cortex",
            model=models.Generic2dOscillator(
                gamma=np.array([2.5]),
                variables_of_interest=("V", "W"),
            ),
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=6,
            projections=[ctx_intra],
            local_connectivity=lcp,
            surface_region_mapping=SURF_VERTEX_RM_3.copy(),
            n_rois=3,
            n_vertices=6,
        ).configure()

        sub_intra = IntraProjection(
            weights=sp.csr_matrix(w_sub_intra),
            lengths=sp.csr_matrix(d_sub_intra),
            cv=1.0,
            dt=dt,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=mosaic_coupling.Linear(a=np.array([0.20]), b=np.array([0.0])),
        )
        sn_sub = Subnetwork(
            name="subcortex",
            model=models.Generic2dOscillator(
                gamma=np.array([1.5]),
                variables_of_interest=("V", "W"),
            ),
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=2,
            projections=[sub_intra],
        ).configure()

        p_ctx_to_sub = InterProjection(
            source=sn_ctx,
            target=sn_sub,
            weights=sp.csr_matrix(w_ctx_to_sub),
            lengths=sp.csr_matrix(d_ctx_to_sub),
            cv=1.0,
            dt=dt,
            scale=inter_scale,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=mosaic_coupling.Linear(a=np.array([0.45]), b=np.array([0.0])),
        )
        p_sub_to_ctx = InterProjection(
            source=sn_sub,
            target=sn_ctx,
            weights=sp.csr_matrix(w_sub_to_ctx),
            lengths=sp.csr_matrix(d_sub_to_ctx),
            cv=1.0,
            dt=dt,
            scale=inter_scale,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=mosaic_coupling.Linear(a=np.array([0.40]), b=np.array([0.0])),
        )
        return NetworkSet(
            subnets=[sn_ctx, sn_sub],
            projections=[p_ctx_to_sub, p_sub_to_ctx],
        ).configure()

    nets_py = _build_mixed_network(inter_scale=1.0, lc_strength=0.7)
    nets_ir = _build_mixed_network(inter_scale=1.0, lc_strength=0.7)
    nets_no_inter = _build_mixed_network(inter_scale=0.0, lc_strength=0.7)

    net_spec, mon_specs = lower_mosaic_network(nets_ir, nstep=n_steps)
    compiled = ir.compile_network(net_spec)

    # Verify cvar-only ROI-sized history ring on cortex (hist_n_nodes == 3 < 6)
    # and Node-space history ring on subcortex (hist_n_nodes == 2).
    assert compiled.subnets[0].name == "cortex"
    assert compiled.subnets[0].hist_space == ir.SpaceKind.RoiPooled
    assert compiled.subnets[0].hist_n_nodes == 3
    assert compiled.subnets[0].n_nodes == 6
    assert list(compiled.subnets[0].hist_cvars) == [0]
    assert compiled.subnets[0].has_local_coupling is True

    assert compiled.subnets[1].name == "subcortex"
    assert compiled.subnets[1].hist_space == ir.SpaceKind.Node
    assert compiled.subnets[1].hist_n_nodes == 2

    # Verify explicit mixed projection spaces in NetworkSpec.
    inter_projs = [p for p in net_spec.projections if p.src_subnet != p.tgt_subnet]
    assert len(inter_projs) == 2
    p0, p1 = inter_projs
    # cortex -> subcortex: RoiPooled -> Node
    assert p0.src_history_space == ir.SpaceKind.RoiPooled
    assert p0.csr_col_space == ir.SpaceKind.RoiPooled
    assert p0.tgt_state_space == ir.SpaceKind.Node
    assert p0.csr_row_space == ir.SpaceKind.Node
    # subcortex -> cortex: Node -> RoiPooled -> broadcast to Node
    assert p1.src_history_space == ir.SpaceKind.Node
    assert p1.csr_col_space == ir.SpaceKind.Node
    assert p1.tgt_state_space == ir.SpaceKind.RoiPooled
    assert p1.csr_row_space == ir.SpaceKind.RoiPooled
    assert p1.broadcast_space == ir.SpaceKind.Node

    # Execute pure-Python oracle vs C++ IrRunner via run_mosaic_slice.
    y_ctx_py, y_sub_py = _run_mosaic_python_oracle(nets_py, [x0_ctx, x0_sub], n_steps)
    (_, y_ctx_ir), (_, y_sub_ir) = run_mosaic_slice(
        nets_ir, nstep=n_steps, initial_states=[x0_ctx, x0_sub]
    )
    (_, y_ctx_nointer), (_, y_sub_nointer) = run_mosaic_slice(
        nets_no_inter, nstep=n_steps, initial_states=[x0_ctx, x0_sub]
    )

    assert y_ctx_ir.shape == (n_steps, 2, 6, 1)
    assert y_sub_ir.shape == (n_steps, 2, 2, 1)
    np.testing.assert_allclose(y_ctx_ir, y_ctx_py, rtol=3e-4, atol=2e-4)
    np.testing.assert_allclose(y_sub_ir, y_sub_py, rtol=3e-4, atol=2e-4)

    # Bidirectional inter-projections must genuinely couple both subnets.
    assert float(np.max(np.abs(y_ctx_ir - y_ctx_nointer))) > 1e-3
    assert float(np.max(np.abs(y_sub_ir - y_sub_nointer))) > 5e-4


def test_stimuli_surface_classic_and_mosaic_unmapped_padding():
    """Verify ``StimuliSurface`` parity on all-mapped classic surface AND explicit
    zero-padding of trailing unmapped subcortical ROIs on classic & mosaic."""
    dt = 0.05
    n_steps = 20

    def _make_surf_stim(surface: CorticalSurface):
        return patterns.StimuliSurface(
            surface=surface,
            focal_points_triangles=np.array([0], dtype=np.int32),
            spatial=equations.Gaussian(
                parameters={"amp": 1.5, "sigma": 1.2, "midpoint": 0.0, "offset": 0.0}
            ),
            temporal=equations.PulseTrain(
                parameters={"onset": 0.1, "T": 0.5, "tau": 0.25, "amp": 1.2}
            ),
        )

    # Part A: All-mapped 6-vertex / 3-ROI surface -> direct parity vs classic Python Simulator.
    ic_6 = np.zeros((4, 2, 6, 1), dtype=np.float64)
    ic_6[:, 0, :, 0] = np.linspace(-0.4, 0.5, 6)
    ic_6[:, 1, :, 0] = np.linspace(0.3, -0.2, 6)

    def _build_all_mapped_classic():
        conn = make_connectivity(ASYM_WEIGHTS_3, DELAY_STEPS_3, dt)
        ctx = make_synthetic_cortex(conn, coupling_strength=0.4, vertex_rm=SURF_VERTEX_RM_3)
        stim = _make_surf_stim(ctx.surface)
        return ClassicSimulator(
            connectivity=conn,
            surface=ctx,
            stimulus=stim,
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.2]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_6.copy(),
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt,
        ).configure()

    sim_py = _build_all_mapped_classic()
    sim_ir = _build_all_mapped_classic()
    sim_nostim = _build_all_mapped_classic()
    sim_nostim.stimulus = None

    [(_, y_py)] = sim_py.run(n_steps=n_steps)
    [(_, y_ir)] = run_classic_slice(sim_ir, n_steps=n_steps)
    [(_, y_nostim)] = run_classic_slice(sim_nostim, n_steps=n_steps)

    np.testing.assert_allclose(y_ir, y_py, rtol=3e-4, atol=2e-4)
    assert float(np.max(np.abs(y_ir - y_nostim))) > 1e-2

    # Part B: Unmapped subcortical ROIs (n_vertices=6, n_rois=5, n_nodes=8):
    # verify lower_classic_simulator & lower_mosaic_network explicitly zero-pad [6:8].
    conn5 = make_connectivity(_SURF_WEIGHTS_5_SPARSE, _SURF_DELAY_STEPS_5, dt)
    ctx5 = make_synthetic_cortex(conn5, coupling_strength=0.35, vertex_rm=SURF_VERTEX_RM_3)
    stim5 = _make_surf_stim(ctx5.surface)
    ic_8 = np.zeros((5, 2, 8, 1), dtype=np.float64)
    ic_8[:, 0, :, 0] = np.linspace(-0.4, 0.5, 8)
    ic_8[:, 1, :, 0] = np.linspace(0.3, -0.2, 8)

    sim_unmapped = ClassicSimulator(
        connectivity=conn5,
        surface=ctx5,
        stimulus=stim5,
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        coupling=coupling.Linear(a=np.array([0.2]), b=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=dt),
        initial_conditions=ic_8.copy(),
        monitors=[monitors.Raw()],
        simulation_length=n_steps * dt,
    ).configure()

    net_spec_c, _, _ = lower_classic_simulator(sim_unmapped, n_steps=n_steps)
    assert len(net_spec_c.subnets[0].stimuli) == 1
    sp_w_c = np.asarray(net_spec_c.subnets[0].stimuli[0].spatial_weights)
    assert sp_w_c.shape == (8,)
    assert np.any(sp_w_c[:6] > 0.0)
    np.testing.assert_array_equal(sp_w_c[6:], np.zeros(2, dtype=np.float32))

    [(_, y_unmapped_ir)] = run_classic_slice(sim_unmapped, n_steps=n_steps)
    assert y_unmapped_ir.shape == (n_steps, 2, 8, 1)
    assert np.all(np.isfinite(y_unmapped_ir))

    # Mosaic surface subnet with StimuliSurface + unmapped subcortical ROIs.
    lcp5 = LocalConnectivityProjection.from_cortex(ctx5)
    intra5 = IntraProjection(
        weights=sp.csr_matrix(_SURF_WEIGHTS_5_SPARSE.copy()),
        lengths=sp.csr_matrix(conn5.tract_lengths.copy()),
        cv=1.0,
        dt=dt,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=mosaic_coupling.Linear(a=np.array([0.2]), b=np.array([0.0])),
    )
    sn_h = Subnetwork(
        name="cortex",
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=8,
        projections=[intra5],
        local_connectivity=lcp5,
    ).configure()
    stim_pat_h = _make_surf_stim(ctx5.surface)
    sn_h.stimuli = [
        Stim(
            stimulus=stim_pat_h,
            target=sn_h,
            target_cvar=np.array([0], dtype=int),
            projection_scale=1.0,
        )
    ]
    nets_h = NetworkSet(subnets=[sn_h], projections=[]).configure()

    net_spec_h, _ = lower_mosaic_network(nets_h, nstep=n_steps)
    sp_w_h = np.asarray(net_spec_h.subnets[0].stimuli[0].spatial_weights)
    assert sp_w_h.shape == (8,)
    np.testing.assert_allclose(sp_w_h[:6], sp_w_c[:6], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(sp_w_h[6:], np.zeros(2, dtype=np.float32))

    [(_, y_mos_stim)] = run_mosaic_slice(
        nets_h, nstep=n_steps, initial_states=[ic_8[0]]
    )
    assert y_mos_stim.shape == (n_steps, 2, 8, 1)
    assert np.all(np.isfinite(y_mos_stim))


def test_surface_bold_region_roi_classic_and_mosaic():
    """Verify ``BoldRegionROI`` (single VOI) parity on classic surface AND
    automatic ROI-mapping lowering on a mosaic surface ``NetworkSet``."""
    dt = 0.5
    period = 20.0
    hrf_len = 80.0
    n_steps = 80  # 40 ms -> 2 BOLD samples

    x0 = np.zeros((2, 8, 1), dtype=np.float64)
    x0[0, :, 0] = np.linspace(-0.4, 0.6, 8)
    x0[1, :, 0] = np.linspace(0.5, -0.3, 8)

    conn_probe = make_connectivity(_SURF_WEIGHTS_5_SPARSE, _SURF_DELAY_STEPS_5, dt)
    conn_probe.set_idelays(dt)
    ic = np.broadcast_to(x0[None, ...], (int(conn_probe.horizon),) + x0.shape).copy()

    def _build_classic_bold(voi_idx: int):
        conn = make_connectivity(_SURF_WEIGHTS_5_SPARSE, _SURF_DELAY_STEPS_5, dt)
        ctx = make_synthetic_cortex(conn, coupling_strength=0.15)
        return ClassicSimulator(
            connectivity=conn,
            surface=ctx,
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[
                monitors.BoldRegionROI(
                    period=period,
                    hrf_length=hrf_len,
                    hrf_kernel=equations.FirstOrderVolterra(),
                    variables_of_interest=np.array([voi_idx]),
                )
            ],
            simulation_length=n_steps * dt,
        ).configure()

    # Classic VOI [0]: direct parity vs classic Python Simulator.
    sim_py = _build_classic_bold(voi_idx=0)
    sim_ir = _build_classic_bold(voi_idx=0)
    [(t_py, y_py)] = sim_py.run(n_steps=n_steps)
    [(t_ir, y_ir)] = run_classic_slice(sim_ir, n_steps=n_steps)

    np.testing.assert_array_equal(t_ir, t_py)
    assert y_ir.shape == (2, 1, 5, 1)
    np.testing.assert_allclose(y_ir, y_py, rtol=2e-4, atol=1e-5)

    # Mosaic surface NetworkSet: BoldRegionROI automatically inherits surface_region_mapping & n_rois.
    conn_h = make_connectivity(_SURF_WEIGHTS_5_SPARSE, _SURF_DELAY_STEPS_5, dt)
    ctx_h = make_synthetic_cortex(conn_h, coupling_strength=0.15)
    lcp_h = LocalConnectivityProjection.from_cortex(ctx_h)
    intra_h = IntraProjection(
        weights=sp.csr_matrix(_SURF_WEIGHTS_5_SPARSE.copy()),
        lengths=sp.csr_matrix(conn_h.tract_lengths.copy()),
        cv=1.0,
        dt=dt,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=mosaic_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
    )
    sn_h = Subnetwork(
        name="cortex",
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=8,
        projections=[intra_h],
        local_connectivity=lcp_h,
    ).configure()
    nets_h = NetworkSet(subnets=[sn_h], projections=[]).configure()

    # Lower both global BoldRegionROI (VOI [0]) and local subnet BoldRegionROI (VOI [1]).
    mon_global = monitors.BoldRegionROI(
        period=period,
        hrf_length=hrf_len,
        hrf_kernel=equations.FirstOrderVolterra(),
        variables_of_interest=np.array([0]),
    )
    mon_local_v1 = monitors.BoldRegionROI(
        period=period,
        hrf_length=hrf_len,
        hrf_kernel=equations.FirstOrderVolterra(),
        variables_of_interest=np.array([1]),
    )
    mon_local_vert_v1 = monitors.Bold(
        period=period,
        hrf_length=hrf_len,
        hrf_kernel=equations.FirstOrderVolterra(),
        variables_of_interest=np.array([1]),
    )
    (t_hg, y_hg), (t_hl1, y_hl1), (_, y_hv1) = run_mosaic_slice(
        nets_h,
        nstep=n_steps,
        initial_states=[x0],
        monitors=[mon_global],
        subnet_monitors={"cortex": [mon_local_v1, mon_local_vert_v1]},
    )

    np.testing.assert_array_equal(t_hg, t_py)
    assert y_hg.shape == (2, 1, 5, 1)
    np.testing.assert_allclose(y_hg, y_py, rtol=1e-3, atol=2e-4)

    # Non-zero VOI [1] ROI average must match vertex-space Bold averaged by region_mapping.
    np.testing.assert_array_equal(t_hl1, t_py)
    assert y_hl1.shape == (2, 1, 5, 1)
    expected_roi1 = np.stack(
        [y_hv1[:, :, _SURF_FULL_RM_5 == r, :].mean(axis=2) for r in range(5)],
        axis=2,
    )
    np.testing.assert_allclose(y_hl1, expected_roi1, rtol=1e-5, atol=1e-6)


def test_surface_eeg_meg_ieeg_explicit_gain_and_ref_vec():
    """Verify Surface ``EEG`` (explicit vertex-space gain + ``ref_vec``),
    ``MEG``, and ``iEEG`` parity against classic Python ``Simulator``, plus
    explicit ``(n_sensors, n_nodes)`` gain on unmapped-subcortical mosaic surface."""
    dt = 0.05
    period = 0.25
    n_steps = 25

    rng = np.random.RandomState(303)
    n_sensors = 4
    gain_6 = rng.randn(n_sensors, 6).astype(np.float64)
    sensor_locs = np.array(
        [[1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, -1.0, 1.0]],
        dtype=np.float64,
    )
    sensor_labels = np.array(["S0", "S1", "S2", "S3"])

    ic_6 = np.zeros((4, 2, 6, 1), dtype=np.float64)
    ic_6[:, 0, :, 0] = np.linspace(-0.5, 0.6, 6)
    ic_6[:, 1, :, 0] = np.linspace(0.4, -0.3, 6)

    def _build_surface_proj_sim(mon_kind: str, reference: str | None = None):
        conn = make_connectivity(ASYM_WEIGHTS_3, DELAY_STEPS_3, dt)
        ctx = make_synthetic_cortex(conn, coupling_strength=0.35, vertex_rm=SURF_VERTEX_RM_3)
        if mon_kind == "EEG":
            sens = SensorsEEG(
                labels=sensor_labels.copy(),
                locations=sensor_locs.copy(),
                usable=np.array([True, True, True, True]),
            )
            mon = monitors.EEG(
                sensors=sens,
                region_mapping=ctx.region_mapping_data,
                period=period,
                reference=reference,
                variables_of_interest=np.array([0]),
            )
        elif mon_kind == "MEG":
            sens = SensorsMEG(
                labels=sensor_labels.copy(),
                locations=sensor_locs.copy(),
                orientations=np.tile(np.array([[0.0, 0.0, 1.0]]), (n_sensors, 1)),
                usable=np.array([True, True, True, True]),
            )
            mon = monitors.MEG(
                sensors=sens,
                region_mapping=ctx.region_mapping_data,
                period=period,
                variables_of_interest=np.array([0]),
            )
        else:
            sens = SensorsInternal(
                labels=sensor_labels.copy(),
                locations=sensor_locs.copy(),
                usable=np.array([True, True, True, True]),
            )
            mon = monitors.iEEG(
                sensors=sens,
                region_mapping=ctx.region_mapping_data,
                period=period,
                variables_of_interest=np.array([0]),
            )
        mon.gain = gain_6.copy()
        return ClassicSimulator(
            connectivity=conn,
            surface=ctx,
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.2]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_6.copy(),
            monitors=[mon],
            simulation_length=n_steps * dt,
        ).configure()

    for mon_kind, ref in (("EEG", "average"), ("EEG", "S1"), ("MEG", None), ("iEEG", None)):
        sim_py = _build_surface_proj_sim(mon_kind, reference=ref)
        sim_ir = _build_surface_proj_sim(mon_kind, reference=ref)

        [(t_py, y_py)] = sim_py.run(n_steps=n_steps)
        [(t_ir, y_ir)] = run_classic_slice(sim_ir, n_steps=n_steps)

        np.testing.assert_array_equal(t_ir, t_py)
        assert y_ir.shape == y_py.shape == (5, 1, n_sensors, 1)
        np.testing.assert_allclose(
            y_ir,
            y_py,
            rtol=3e-4,
            atol=2e-4,
            err_msg=f"Surface {mon_kind}(reference={ref!r}) mismatch",
        )
        if mon_kind == "EEG" and ref == "average":
            # Average-referenced EEG sums to ~0 across sensors at every sample.
            np.testing.assert_allclose(
                y_ir.sum(axis=2), 0.0, atol=1e-5
            )
        if mon_kind == "EEG" and ref == "S1":
            # Reference channel S1 (index 1) must be ~0 at every sample.
            np.testing.assert_allclose(y_ir[:, :, 1, :], 0.0, atol=1e-5)

    # Verify explicit (n_sensors, n_nodes=8) gain on unmapped-subcortical mosaic surface
    # is used directly without guessing ROI vs vertex space from matrix shape.
    conn5 = make_connectivity(_SURF_WEIGHTS_5_SPARSE, _SURF_DELAY_STEPS_5, dt)
    ctx5 = make_synthetic_cortex(conn5, coupling_strength=0.3)
    lcp5 = LocalConnectivityProjection.from_cortex(ctx5)
    intra5 = IntraProjection(
        weights=sp.csr_matrix(_SURF_WEIGHTS_5_SPARSE.copy()),
        lengths=sp.csr_matrix(conn5.tract_lengths.copy()),
        cv=1.0,
        dt=dt,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=mosaic_coupling.Linear(a=np.array([0.2]), b=np.array([0.0])),
    )
    sn5 = Subnetwork(
        name="cortex",
        model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=8,
        projections=[intra5],
        local_connectivity=lcp5,
    ).configure()
    nets5 = NetworkSet(subnets=[sn5], projections=[]).configure()

    gain_8 = rng.randn(n_sensors, 8).astype(np.float64)
    sens_eeg8 = SensorsEEG(
        labels=sensor_labels.copy(),
        locations=sensor_locs.copy(),
        usable=np.array([True, True, True, True]),
    )
    eeg8 = monitors.EEG(
        sensors=sens_eeg8,
        period=period,
        reference="average",
        obsnoise=None,
        variables_of_interest=np.array([0]),
    )
    eeg8.configure()
    eeg8.gain = gain_8.copy()

    x0_8 = np.zeros((2, 8, 1), dtype=np.float64)
    x0_8[0, :, 0] = np.linspace(-0.5, 0.6, 8)
    x0_8[1, :, 0] = np.linspace(0.4, -0.3, 8)

    (t_eeg8, y_eeg8), (_, y_tavg8) = run_mosaic_slice(
        nets5,
        nstep=n_steps,
        initial_states=[x0_8],
        monitors=[eeg8, monitors.TemporalAverage(period=period, variables_of_interest=np.array([0]))],
    )
    assert y_eeg8.shape == (5, 1, n_sensors, 1)
    raw_proj = np.einsum("sn,tvnm->tvsm", gain_8, y_tavg8)
    expected_eeg8 = raw_proj - raw_proj.mean(axis=2, keepdims=True)
    np.testing.assert_allclose(y_eeg8, expected_eeg8, rtol=1e-4, atol=1e-5)


def test_16k_vertex_surface_mesh_benchmark_and_memory_budget():
    """Realistic 16,384-vertex / 76-ROI cortical surface mesh benchmark.

    Verifies:
      1. ``compiled_net.subnets[0].hist_space == SpaceKind.RoiPooled`` and
         ``hist_n_nodes == 76`` (NOT 16,384!).
      2. Actual ``hist_ring`` bytes == ``n_hist_cvars * 76 * H_cap * 4`` (< 25 KB,
         compared to multi-MB if vertex-space).
      3. 20 integration steps with ~196k-nnz local connectivity CSR, delayed
         76x76 long-range connectivity (horizon=15), ``TemporalAverage``, and
         ``BoldRegionROI`` run cleanly with finite non-zero outputs well under
         wall-time (< 5 s) and RSS memory budgets.
    """
    n_vertices = 16384
    n_rois = 76
    dt = 1.0
    n_steps = 20

    # Deterministic 16,384-vertex -> 76-ROI contiguous mapping.
    rm_16k = ((np.arange(n_vertices, dtype=np.int32) * n_rois) // n_vertices).astype(
        np.int32
    )
    assert rm_16k.min() == 0 and rm_16k.max() == n_rois - 1

    # Vectorized sparse local connectivity: 12 neighbors/vertex -> 196,608 nonzeros.
    offsets = np.array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6], dtype=np.int32)
    per_offset_w = np.array(
        [0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.04, 0.03, 0.025, 0.02, 0.015, 0.01],
        dtype=np.float32,
    )
    rows = np.repeat(np.arange(n_vertices, dtype=np.int32), offsets.size)
    cols = (rows + np.tile(offsets, n_vertices)) % n_vertices
    data = np.tile(per_offset_w, n_vertices)
    lc_csr = sp.csr_matrix((data, (rows, cols)), shape=(n_vertices, n_vertices))
    lc_csr.sort_indices()
    assert lc_csr.nnz == n_vertices * 12

    # Delayed 76x76 long-range connectivity with horizon == 15 (max_idelay == 14).
    rng = np.random.RandomState(16384)
    w_76 = rng.uniform(0.0, 0.05, size=(n_rois, n_rois)).astype(np.float64)
    w_76 *= rng.rand(n_rois, n_rois) < 0.25
    np.fill_diagonal(w_76, 0.0)
    d_76 = rng.randint(1, 15, size=(n_rois, n_rois)).astype(np.float64)
    np.fill_diagonal(d_76, 0.0)
    # Guarantee max_idelay == 14 on a non-zero edge.
    w_76[0, 1] = 0.04
    d_76[0, 1] = 14.0

    lcp_16k = LocalConnectivityProjection(
        matrix=lc_csr,
        coupling_strength=np.array([0.8], dtype=np.float64),
        n_vertices=n_vertices,
        region_mapping=rm_16k,
        n_rois=n_rois,
    ).configure(n_nodes=n_vertices)

    intra_76 = IntraProjection(
        weights=sp.csr_matrix(w_76),
        lengths=sp.csr_matrix(d_76 * dt),
        cv=1.0,
        dt=dt,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=mosaic_coupling.Linear(a=np.array([0.15]), b=np.array([0.0])),
    )
    sn_16k = Subnetwork(
        name="cortex16k",
        model=models.Generic2dOscillator(variables_of_interest=("V",)),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=n_vertices,
        projections=[intra_76],
        local_connectivity=lcp_16k,
        surface_region_mapping=rm_16k,
        n_rois=n_rois,
        n_vertices=n_vertices,
    ).configure()
    nets_16k = NetworkSet(subnets=[sn_16k], projections=[]).configure()

    mons_16k = [
        monitors.TemporalAverage(period=5.0),
        monitors.BoldRegionROI(
            period=10.0,
            hrf_length=40.0,
            hrf_kernel=equations.FirstOrderVolterra(),
            variables_of_interest=np.array([0]),
        ),
    ]

    rss_before = _rss_bytes()
    t_start = time.perf_counter()

    net_spec, mon_specs = lower_mosaic_network(
        nets_16k, monitors=mons_16k, nstep=n_steps
    )
    compiled_net = ir.compile_network(net_spec)
    mon_plan = ir.plan_monitors(compiled_net, mon_specs)
    runner = ir.IrRunner(compiled_net, mon_plan)

    # 1. Verify cvar-only ROI-pooled history ring geometry.
    csn = compiled_net.subnets[0]
    assert csn.hist_space == ir.SpaceKind.RoiPooled
    assert csn.hist_n_nodes == n_rois
    assert csn.n_nodes == n_vertices
    assert csn.horizon == 15
    assert csn.H_cap == 32
    assert csn.has_local_coupling is True

    # 2. Verify exact hist_ring memory footprint (< 25 KB vs multi-MB vertex ring).
    ring = np.asarray(runner.hist_ring(0))
    expected_ring_bytes = len(csn.hist_cvars) * n_rois * int(csn.H_cap) * 4
    assert ring.nbytes == expected_ring_bytes
    assert ring.nbytes < 25 * 1024, f"hist_ring too large: {ring.nbytes} bytes"
    vertex_full_f64_bytes = int(csn.n_svar) * n_vertices * int(csn.H_cap) * 8
    assert vertex_full_f64_bytes >= 8 * 1024 * 1024

    # 3. Execute 20 steps and verify outputs + wall-time + RSS delta budgets.
    x0_16k = np.zeros((2, n_vertices, 1), dtype=np.float32)
    x0_16k[0, :, 0] = np.linspace(-0.5, 0.6, n_vertices, dtype=np.float32)
    x0_16k[1, :, 0] = np.linspace(0.3, -0.2, n_vertices, dtype=np.float32)
    runner.set_initial_state(0, x0_16k)

    (t_tavg, y_tavg), (t_bold, y_bold) = runner.run(n_steps)
    elapsed = time.perf_counter() - t_start
    rss_delta_mb = max(0, _rss_bytes() - rss_before) / (1024.0 * 1024.0)

    assert t_tavg.shape == (4,)
    assert y_tavg.shape == (4, 1, n_vertices, 1)
    assert np.all(np.isfinite(y_tavg))
    assert float(np.max(np.abs(y_tavg))) > 1e-3

    assert t_bold.shape == (2,)
    assert y_bold.shape == (2, 1, n_rois, 1)
    assert np.all(np.isfinite(y_bold))
    assert float(np.max(np.abs(y_bold))) > 1e-6

    assert elapsed < 5.0, f"16k-vertex benchmark too slow: {elapsed:.3f}s"
    assert rss_delta_mb < 512.0, f"16k-vertex RSS delta too high: {rss_delta_mb:.1f} MB"


def test_surface_classic_simulator_cpp_parity():
    """Surface ClassicSimulator(backend='cpp') parity on synthetic Cortex with subcortical ROIs."""
    dt = 0.05
    period = 5 * dt
    n_steps = 25

    conn_probe = make_connectivity(_SURF_WEIGHTS_5_DENSE, _SURF_DELAY_STEPS_5, dt, cortical=False)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)
    assert horizon == 5

    rng = np.random.RandomState(2026)
    base_v = np.array([-0.42, 0.31, -0.18, 0.44, 0.09, -0.35, 0.22, -0.27])
    base_w = np.array([0.12, 0.45, 0.28, 0.09, 0.51, 0.19, 0.33, 0.41])
    base_z = np.array([-0.15, 0.18, -0.04, 0.24, -0.21, 0.11, 0.08, -0.13])
    ic = np.zeros((horizon, 3, 8, 1), dtype=np.float64)
    for t in range(horizon):
        drift = 0.03 * (t - horizon // 2)
        ic[t, 0, :, 0] = base_v + drift + rng.uniform(-0.02, 0.02, size=8)
        ic[t, 1, :, 0] = base_w + 0.5 * drift + rng.uniform(-0.02, 0.02, size=8)
        ic[t, 2, :, 0] = base_z - 0.3 * drift + rng.uniform(-0.02, 0.02, size=8)

    def _build(backend: str):
        conn = make_connectivity(_SURF_WEIGHTS_5_DENSE, _SURF_DELAY_STEPS_5, dt, cortical=False)
        cortex = make_synthetic_cortex(conn, coupling_strength=1.1)
        model = models.LarterBreakspear(
            C=np.array([0.25]),
            aee=np.array([0.5]),
            variables_of_interest=("V", "W", "Z"),
        )
        return ClassicSimulator(
            connectivity=conn,
            surface=cortex,
            model=model,
            coupling=coupling.Linear(a=np.array([0.35]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=period)],
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    sim_py = _build("python")
    sim_cpp = _build("cpp")

    out_py = sim_py.run(n_steps=n_steps)
    out_cpp = sim_cpp.run(n_steps=n_steps)

    assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
    assert sim_cpp.last_run_diagnostics["state_precision"] == "float32"

    for mi, ((t_py, y_py), (t_cpp, y_cpp)) in enumerate(zip(out_py, out_cpp)):
        np.testing.assert_allclose(t_cpp, t_py, rtol=1e-12, atol=1e-12)
        assert y_cpp.shape == y_py.shape
        np.testing.assert_allclose(
            y_cpp, y_py, rtol=3e-4, atol=3e-4, err_msg=f"Surface monitor {mi} mismatch"
        )

    assert sim_cpp.current_step == sim_py.current_step
    np.testing.assert_allclose(sim_cpp.current_state, sim_py.current_state, rtol=3e-4, atol=3e-4)
    np.testing.assert_allclose(sim_cpp.history.buffer, sim_py.history.buffer, rtol=3e-4, atol=3e-4)


def test_surface_simulator_non_lc_models_and_wilson_cowan_shift_sigmoid():
    """Verify non-local-coupling models run cleanly on surfaces & WilsonCowan(shift_sigmoid=True) parity."""
    dt = 0.05
    n_steps = 10
    conn_probe = make_connectivity(dt=dt, orientations=np.tile(np.array([[0.0, 0.0, 1.0]]), (3, 1)))
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    non_lc_factories = [
        ("MontbrioPazoRoxin", lambda: models.MontbrioPazoRoxin()),
        ("Hopfield", lambda: models.Hopfield()),
        ("CoombesByrne", lambda: models.CoombesByrne()),
        ("CoombesByrne2D", lambda: models.CoombesByrne2D()),
        ("DumontGutkin", lambda: models.DumontGutkin()),
        ("GastSollaKennedy", lambda: models.GastSollaKennedy()),
        ("CerebellarMF", lambda: models.CerebellarMF()),
    ]

    for idx, (name, factory) in enumerate(non_lc_factories):
        m_probe = factory()
        m_probe.configure()
        ic = _deterministic_ic_for_model(m_probe, n_nodes=6, horizon=horizon, seed=500 + idx)

        def _build_surf(backend: str, _factory=factory, _ic=ic):
            conn = make_connectivity(dt=dt, orientations=np.tile(np.array([[0.0, 0.0, 1.0]]), (3, 1)))
            ctx = make_synthetic_cortex(conn, coupling_strength=0.5)
            return ClassicSimulator(
                connectivity=conn,
                surface=ctx,
                model=_factory(),
                coupling=coupling.Linear(a=np.array([0.01]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                initial_conditions=_ic.copy(),
                monitors=[monitors.Raw()],
                simulation_length=n_steps * dt,
                backend=backend,
            ).configure()

        sim_py = _build_surf("python")
        sim_cpp = _build_surf("cpp")
        sim_auto = _build_surf("auto")

        [(t_py, y_py)] = sim_py.run(n_steps=n_steps)
        [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps)
        [(t_auto, y_auto)] = sim_auto.run(n_steps=n_steps)

        assert sim_cpp.last_run_diagnostics["executor"] == "cpp", name
        assert sim_auto.last_run_diagnostics["executor"] == "cpp", name
        np.testing.assert_array_equal(t_cpp, t_py)
        np.testing.assert_allclose(y_cpp, y_py, rtol=2e-3, atol=1e-4, err_msg=name)
        np.testing.assert_array_equal(y_auto, y_cpp)

    # Blind Spot 2: WilsonCowan(shift_sigmoid=True) on regional AND surface Simulator.
    for is_surface in (False, True):
        n_nodes = 6 if is_surface else 3
        wc_probe = models.WilsonCowan(
            shift_sigmoid=np.array([True]), variables_of_interest=("E", "I")
        )
        wc_probe.configure()
        ic_wc = _deterministic_ic_for_model(
            wc_probe, n_nodes=n_nodes, horizon=horizon, seed=610 + int(is_surface)
        )

        def _build_wc(backend: str, _surf=is_surface, _ic=ic_wc):
            conn = make_connectivity(dt=dt, orientations=np.tile(np.array([[0.0, 0.0, 1.0]]), (3, 1)))
            ctx = make_synthetic_cortex(conn, coupling_strength=0.6) if _surf else None
            return ClassicSimulator(
                connectivity=conn,
                surface=ctx,
                model=models.WilsonCowan(
                    shift_sigmoid=np.array([True]),
                    variables_of_interest=("E", "I"),
                ),
                coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                initial_conditions=_ic.copy(),
                monitors=[monitors.Raw()],
                simulation_length=n_steps * dt,
                backend=backend,
            ).configure()

        [(t_py, y_py)] = _build_wc("python").run(n_steps=n_steps)
        sim_cpp = _build_wc("cpp")
        [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps)
        assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
        np.testing.assert_array_equal(t_cpp, t_py)
        np.testing.assert_allclose(
            y_cpp, y_py, rtol=1e-3, atol=1e-4, err_msg=f"WC shift_sigmoid surf={is_surface}"
        )


def test_public_mosaic_surfaces_reduced_set_and_notebook_sweep_keys():
    """Verify public mosaic.Simulator surfaces, ReducedSet* sweeps, available_sweep_params & retain_traces=False."""
    dt = 0.05
    n_steps = 15

    # 11a. Public mosaic.Simulator(backend="cpp") on cortical surface Subnetwork matches Python
    #      and genuinely applies local_connectivity (differs from coupling_strength=0).
    def _build_surface_nets(strength: float) -> NetworkSet:
        conn = make_connectivity(dt=dt, orientations=np.tile(np.array([[0.0, 0.0, 1.0]]), (3, 1)))
        ctx = make_synthetic_cortex(conn, coupling_strength=strength)
        lcp = LocalConnectivityProjection.from_cortex(ctx)
        wc = models.WilsonCowan(variables_of_interest=("E", "I"))
        intra = IntraProjection(
            weights=sp.csr_matrix(ASYM_WEIGHTS_3.copy()),
            lengths=sp.csr_matrix(conn.tract_lengths.copy()),
            cv=1.0,
            dt=dt,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=mosaic_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        )
        sn = Subnetwork(
            name="cortex",
            model=wc,
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=6,
            projections=[intra],
            local_connectivity=lcp,
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure()

    x0_surf = np.array(
        [
            [0.15, 0.45, 0.25, 0.60, 0.30, 0.50],
            [0.20, 0.10, 0.35, 0.25, 0.40, 0.15],
        ],
        dtype=np.float64,
    )[..., None]

    [(t_py, y_py)] = _run_mosaic_sim(
        _build_surface_nets(0.9), [monitors.Raw()], n_steps * dt, "python", [x0_surf.copy()]
    )

    [(t_cpp, y_cpp)] = _run_mosaic_sim(
        _build_surface_nets(0.9), [monitors.Raw()], n_steps * dt, "cpp", [x0_surf.copy()]
    )

    [(_, y_nolc)] = _run_mosaic_sim(
        _build_surface_nets(0.0), [monitors.Raw()], n_steps * dt, "cpp", [x0_surf.copy()]
    )

    np.testing.assert_allclose(t_cpp, t_py, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y_cpp, y_py, rtol=2e-3, atol=1e-4)
    assert float(np.max(np.abs(y_cpp - y_nolc))) > 1e-3, (
        "local_connectivity was silently dropped in mosaic.Simulator(backend='cpp')"
    )

    # 11b. Non-default ReducedSetFitzHughNagumo(mu=1.8) in CppBackend.run_network
    #      and notebook.sweep(nets, ..., **{"fhn.mu": [1.5, 2.0]}).
    def _build_fhn_nets(mu_val: float) -> NetworkSet:
        w2 = np.array([[0.0, 0.3], [0.4, 0.0]], dtype=np.float64)
        l2 = np.array([[0.0, 0.1], [0.1, 0.0]], dtype=np.float64)
        m = models.ReducedSetFitzHughNagumo(mu=np.array([mu_val]))
        intra = IntraProjection(
            weights=sp.csr_matrix(w2),
            lengths=sp.csr_matrix(l2),
            cv=1.0,
            dt=dt,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=mosaic_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        )
        sn = Subnetwork(
            name="fhn",
            model=m,
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=2,
            projections=[intra],
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure()

    m_fhn_probe = models.ReducedSetFitzHughNagumo(mu=np.array([1.8]))
    m_fhn_probe.configure()
    x0_fhn = _deterministic_ic_for_model(m_fhn_probe, n_nodes=2, horizon=1, seed=901)[0]

    nets_fhn_cpp = _build_fhn_nets(1.8)
    raw_be = CppBackend().run_network(
        nets_fhn_cpp,
        nstep=n_steps,
        initial_states=[x0_fhn.copy()],
        monitors=[monitors.Raw()],
    )
    _, y_be = raw_be[0][0]
    [(_, y_fhn_py)] = _run_mosaic_sim(
        _build_fhn_nets(1.8), [monitors.Raw()], n_steps * dt, "python", [x0_fhn.copy()]
    )
    # Mosaic C++ sums modes into axis -1 (size 1); Python MosaicSimulator keeps
    # the summed VOI in slot 0 and zero-pads slots 1..n_modes-1.
    np.testing.assert_allclose(y_be[..., 0], y_fhn_py[..., 0], rtol=3e-3, atol=1e-3)

    sw_fhn = cpp_notebook.sweep(
        _build_fhn_nets(1.8),
        n_steps,
        width=1,
        workers=1,
        monitor="raw",
        initial_states=[x0_fhn.copy()],
        **{"fhn.mu": [1.5, 2.0]},
    )
    for row_idx, mu_v in enumerate((1.5, 2.0)):
        [(_, y_ref_row)] = _run_mosaic_sim(
            _build_fhn_nets(mu_v), [monitors.Raw()], n_steps * dt, "python", [x0_fhn.copy()]
        )
        np.testing.assert_allclose(
            sw_fhn.raw["fhn"][row_idx][..., 0],
            y_ref_row[..., 0],
            rtol=3e-3,
            atol=1e-3,
            err_msg=f"notebook.sweep fhn.mu={mu_v}",
        )

    # 11c. available_sweep_params() keys ({proj}.scale, {subnet}.stim.0.scale, {subnet}.{param}).
    w2 = np.array([[0.0, 0.3], [0.4, 0.0]], dtype=np.float64)
    l2 = np.array([[0.0, 0.1], [0.1, 0.0]], dtype=np.float64)
    conn2 = make_connectivity(weights=w2, delay_steps=np.array([[0.0, 1.0], [1.0, 0.0]]), dt=0.1)
    sn_a = Subnetwork(
        name="a",
        model=models.Linear(gamma=np.array([-0.5])),
        scheme=integrators.HeunDeterministic(dt=0.1),
        nnodes=2,
        projections=[],
    ).configure()
    sn_b = Subnetwork(
        name="b",
        model=models.Linear(gamma=np.array([-0.4])),
        scheme=integrators.HeunDeterministic(dt=0.1),
        nnodes=2,
        projections=[],
    ).configure()
    stim_pat = patterns.StimuliRegion(
        connectivity=conn2,
        temporal=equations.Sinusoid(parameters={"amp": 1.0, "frequency": 0.1}),
        weight=np.array([1.0, 0.5]),
    )
    st_a = Stim(
        stimulus=stim_pat,
        target=sn_a,
        target_cvar=np.array([0], dtype=int),
        projection_scale=1.0,
    )
    st_a.configure(simulation_length=2.0)
    sn_a.stimuli = [st_a]
    inter = InterProjection(
        source=sn_a,
        target=sn_b,
        weights=sp.csr_matrix(w2),
        lengths=sp.csr_matrix(l2),
        cv=1.0,
        dt=0.1,
        scale=1.0,
        source_cvar=np.array([0], dtype=int),
        target_cvar=np.array([0], dtype=int),
        cfun=mosaic_coupling.Linear(a=np.array([0.5]), b=np.array([0.0])),
    )
    nets_2 = NetworkSet(subnets=[sn_a, sn_b], projections=[inter]).configure()
    x0_2 = [
        np.array([[[0.5], [-0.3]]], dtype=np.float64),
        np.array([[[0.2], [0.4]]], dtype=np.float64),
    ]

    opts = nets_2.available_sweep_params()
    proj_scale_keys = [k for k in opts["projection"] if k.endswith(".scale")]
    stim_scale_keys = [k for k in opts["stimulus"] if k.endswith(".scale")]
    model_keys = [k for k in opts["model"] if k == "a.gamma"]
    assert proj_scale_keys, f"Expected {{proj}}.scale in {opts}"
    assert stim_scale_keys, f"Expected {{subnet}}.stim.0.scale in {opts}"
    assert model_keys, f"Expected a.gamma in {opts}"

    for key, vals in (
        (proj_scale_keys[0], [0.2, 2.5]),
        (stim_scale_keys[0], [0.1, 3.0]),
        (model_keys[0], [-0.2, -2.0]),
    ):
        sw_res = cpp_notebook.sweep(
            nets_2,
            20,
            width=1,
            workers=1,
            initial_states=[x.copy() for x in x0_2],
            **{key: vals},
        )
        assert sw_res.sweep_values.shape == (2, 1)
        merged = sw_res.merged_tavg
        assert merged is not None and np.all(np.isfinite(merged))
        assert float(np.max(np.abs(merged[0] - merged[1]))) > 1e-4, (
            f"Sweeping advertised key {key!r} did not vary trajectories"
        )

    # 11d. notebook.sweep(..., retain_traces=False) drops traces for bold & raw monitors.
    sn_1 = Subnetwork(
        name="lin",
        model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.HeunDeterministic(dt=1.0),
        nnodes=2,
        projections=[],
    ).configure()
    nets_1 = NetworkSet(subnets=[sn_1], projections=[]).configure()
    x0_1 = [np.array([[[0.5], [-0.3]]], dtype=np.float64)]

    res_bold = cpp_notebook.sweep(
        nets_1,
        40,
        width=1,
        workers=1,
        monitor="bold",
        bold_period=20.0,
        retain_traces=False,
        features=["mean"],
        initial_states=[x0_1[0].copy()],
        **{"lin.gamma": [-0.1, -0.5]},
    )
    assert not res_bold.bold
    assert not res_bold.tavg
    assert res_bold.online_features is not None

    res_raw = cpp_notebook.sweep(
        nets_1,
        20,
        width=1,
        workers=1,
        monitor="raw",
        retain_traces=False,
        features=["mean"],
        initial_states=[x0_1[0].copy()],
        **{"lin.gamma": [-0.1, -0.5]},
    )
    assert not res_raw.raw
    assert not res_raw.tavg
    assert res_raw.online_features is not None


def test_reduced_set_and_surface_ir_parity():
    """Verify ReducedSet* (non-default mu, nm=5) and cortical surfaces refuse v1 and match Python on v2."""
    dt = 0.02
    n_steps = 12
    w2 = np.array([[0.0, 0.3], [0.4, 0.0]], dtype=np.float64)
    l2 = np.array([[0.0, 0.04], [0.06, 0.0]], dtype=np.float64)
    backend = CppBackend()

    def _build_fhn_nets(model_factory) -> NetworkSet:
        intra = IntraProjection(
            weights=sp.csr_matrix(w2.copy()),
            lengths=sp.csr_matrix(l2.copy()),
            cv=1.0,
            dt=dt,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=mosaic_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        )
        sn = Subnetwork(
            name="fhn",
            model=model_factory(),
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=2,
            projections=[intra],
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure()

    def _make_rfhn_nm5():
        m = models.ReducedSetFitzHughNagumo()
        m.number_of_modes = 5
        m.configure()
        return m

    for label, factory in (
        ("mu=2.0", lambda: models.ReducedSetFitzHughNagumo(mu=np.array([2.0]))),
        ("nm=5", _make_rfhn_nm5),
    ):
        probe = factory()
        probe.configure()
        x0 = _make_interior_ic(probe, n_nodes=2, horizon=1, seed=301)[0]

        ns_v2 = _build_fhn_nets(factory)
        raw_v2 = backend.run_network(
            ns_v2,
            nstep=n_steps,
            initial_states=[x0.copy()],
            monitors=[monitors.Raw()],
        )
        _, y_v2 = raw_v2[0][0]

        [(_, y_py)] = _run_mosaic_sim(
            _build_fhn_nets(factory),
            [monitors.Raw()],
            n_steps * dt,
            "python",
            [x0.copy()],
        )
        max_diff = float(np.max(np.abs(y_v2[..., 0] - y_py[..., 0])))
        assert max_diff < 1e-3, f"ReducedSetFitzHughNagumo ({label}) max_diff={max_diff}"

        # v2 compile() and return_snapshot=True both execute with full parity.
        compiled_fhn = backend.compile(_build_fhn_nets(factory))
        raw_compiled = compiled_fhn.run(
            n_steps,
            initial_states=[x0.copy()],
            monitors=[monitors.Raw()],
        )
        _, y_compiled = raw_compiled[0][0]
        max_diff_compiled = float(np.max(np.abs(y_compiled[..., 0] - y_py[..., 0])))
        assert max_diff_compiled < 1e-3, (
            f"ReducedSetFitzHughNagumo compile() ({label}) max_diff={max_diff_compiled}"
        )

        raw_snap, snap = backend.run_network(
            _build_fhn_nets(factory),
            nstep=n_steps,
            initial_states=[x0.copy()],
            monitors=[monitors.Raw()],
            return_snapshot=True,
        )
        _, y_snap = raw_snap[0][0]
        assert snap["step"] == n_steps
        max_diff_snap = float(np.max(np.abs(y_snap[..., 0] - y_py[..., 0])))
        assert max_diff_snap < 1e-3, (
            f"ReducedSetFitzHughNagumo return_snapshot=True ({label}) max_diff={max_diff_snap}"
        )

    # Cortical surface NetworkSet now compiles, snapshots, and matches Python on v2.
    def _build_surf_nets() -> NetworkSet:
        conn = make_connectivity(dt=0.05, orientations=np.tile(np.array([[0.0, 0.0, 1.0]]), (3, 1)))
        ctx = make_synthetic_cortex(conn, coupling_strength=0.6)
        lcp = LocalConnectivityProjection.from_cortex(ctx)
        intra_surf = IntraProjection(
            weights=sp.csr_matrix(ASYM_WEIGHTS_3.copy()),
            lengths=sp.csr_matrix(conn.tract_lengths.copy()),
            cv=1.0,
            dt=0.05,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=mosaic_coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
        )
        sn_surf = Subnetwork(
            name="cortex",
            model=models.WilsonCowan(variables_of_interest=("E", "I")),
            scheme=integrators.HeunDeterministic(dt=0.05),
            nnodes=6,
            projections=[intra_surf],
            local_connectivity=lcp,
        ).configure()
        return NetworkSet(subnets=[sn_surf], projections=[]).configure()

    wc_probe = models.WilsonCowan(variables_of_interest=("E", "I"))
    wc_probe.configure()
    x0_surf = _make_interior_ic(wc_probe, n_nodes=6, horizon=1, seed=303)[0]
    surf_steps = 8

    [(_, y_surf_py)] = _run_mosaic_sim(
        _build_surf_nets(),
        [monitors.Raw()],
        surf_steps * 0.05,
        "python",
        [x0_surf.copy()],
    )
    compiled_surf = backend.compile(_build_surf_nets())
    _, y_surf_compiled = compiled_surf.run(
        surf_steps,
        initial_states=[x0_surf.copy()],
        monitors=[monitors.Raw()],
    )[0][0]
    assert float(np.max(np.abs(y_surf_compiled[..., 0] - y_surf_py[..., 0]))) < 1e-3

    raw_surf_snap, surf_snap = backend.run_network(
        _build_surf_nets(),
        nstep=surf_steps,
        initial_states=[x0_surf.copy()],
        monitors=[monitors.Raw()],
        return_snapshot=True,
    )
    _, y_surf_snap = raw_surf_snap[0][0]
    assert surf_snap["step"] == surf_steps
    assert float(np.max(np.abs(y_surf_snap[..., 0] - y_surf_py[..., 0]))) < 1e-3


def test_equal_vertex_roi_non_identity_region_mapping_rejected():
    conn = _make_uniform_conn(n=3, dt=0.05)
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    tris = np.array([[0, 1, 2]], dtype=np.int32)
    surf = surfaces.CorticalSurface(vertices=verts, triangles=tris)
    surf.configure()
    install_euclidean_geodesic_fallback(surf)
    lc = local_connectivity.LocalConnectivity(
        surface=surf,
        matrix=sp.csc_matrix(np.eye(3, dtype=np.float64) * 0.1),
    )
    lc.configure()
    rm = region_mapping.RegionMapping(
        array_data=np.array([2, 0, 1], dtype=np.int32),  # non-identity permutation, n_vertices == n_rois == 3
        connectivity=conn,
        surface=surf,
    )
    rm.configure()
    ctx = cortex.Cortex(
        region_mapping_data=rm,
        local_connectivity=lc,
        coupling_strength=np.array([0.0]),
    )
    ctx.configure()
    sim = _make_uniform_classic_sim(conn=conn, surface=ctx, backend="auto", dt=0.05)
    ok, reasons = ir_adapters.check_classic_cpp_support(sim)
    assert ok is False
    assert any("region_mapping" in r or "non-identity" in r.lower() for r in reasons), reasons
