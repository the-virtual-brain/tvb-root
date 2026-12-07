# -*- coding: utf-8 -*-
"""Model parity, registry, and edge-case tests for the C++ backend.

Covers:
  - Per-model trajectory parity across all 30 ``ModelsEnum`` classes on mosaic
    networks, CerebellarMF configuration flags, and Zerlaut second-order
    covariances.
  - Model registry invariants, 1-step Euler derivative parity (including
    non-default flags, Cardano branches, clamp order, and derived parameters),
    20-step delayed-network trajectories, precision watchlists (``-expm1f`` and
    inner-double ``KIonEx``), runtime ``derived_data``, and custom ``dfungen``
    kernels.
  - Integrator-level bounds and clamps, non-integrated variable rejection,
    EpileptorCodim3 branches, dynamic ``number_of_modes``, Hopfield dynamic
    modes and post-configure mutation checks, 10-node Zerlaut connectomes,
    long-run oscillatory invariants, stiff and cortical-surface models,
    analytic stimulus equations, and order statistics.
"""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import connectivity
from tvb.simulator import coupling, integrators, models, monitors, noise
from tvb.simulator.backend import cpp as cpp_backend
from tvb.simulator.backend.cpp import (
    CppBackend,
    dfungen,
    eval_model_dfun,
    features as cpp_features,
)
from tvb.simulator.backend.cpp.ir_adapters import (
    _extract_sv_bounds,
    check_classic_cpp_support,
    lower_classic_simulator,
    run_classic_slice,
)
from tvb.simulator.backend.cpp import ir_adapters
from tvb.simulator.mosaic import (
    InterProjection,
    NetworkSet,
    Simulator as MosaicSimulator,
    Stim,
    Subnetwork,
    coupling as mosaic_coupling,
)
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.models import ModelsEnum
from tvb.simulator.simulator import Simulator as ClassicSimulator
from tvb.datatypes import equations, patterns

from ._cpp_helpers import (
    make_connectivity,
    make_n_node_connectivity,
    make_synthetic_cortex,
    run_python_network,
)

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")
if not hasattr(_cpp, "ir"):
    pytest.skip(
        "_cpp.ir submodule not available in this build",
        allow_module_level=True,
    )

ir = _cpp.ir

DT = 0.01
NSTEP = 30

ALL_30_MODEL_NAMES = tuple(
    e.value for e in ModelsEnum if e != ModelsEnum.BASE_MODEL
)

HANDWRITTEN_MODEL_NAMES = frozenset((
    "ZerlautAdaptationFirstOrder",
    "ZerlautAdaptationSecondOrder",
    "CerebellarMF",
))

RETIRED_DUPLICATE_NAMES = frozenset((
    "MontbrioPazoRoxin",
    "Generic2dOscillator",
    "Kuramoto",
    "SupHopf",
    "Linear",
    "ReducedWongWang",
    "WilsonCowan",
    "JansenRit",
    "Epileptor",
    "Epileptor2D",
))

_SKIP_WASM_RUNTIME_COMPILE = pytest.mark.skipif(
    sys.platform == "emscripten",
    reason="Runtime C++ compilation via dfungen.generate_lib is unavailable in Emscripten/WASM",
)



def _model_instances():
    out = []
    for entry in ModelsEnum:
        if entry == ModelsEnum.BASE_MODEL:
            continue
        cls = entry.get_class()
        try:
            m = cls()
            m.configure()
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(f"cannot configure {cls.__name__}") from exc
        out.append(m)
    return out


def _build_single_subnet(model):
    m2 = type(model)()
    try:
        pnames = list(model.parameter_names)
    except AttributeError:
        from tvb.simulator.backend.cpp.backend import _MODEL_PARM_NAMES
        pnames = list(_MODEL_PARM_NAMES.get(type(model).__name__, []))
    for k in pnames:
        if ":" in k:
            continue
        setattr(m2, k, getattr(model, k))
    m2.configure()
    scheme = HeunDeterministic(dt=DT)
    sn = Subnetwork(name="S", model=m2, scheme=scheme, nnodes=3)
    sn.configure()
    ns = NetworkSet(subnets=[sn], projections=[])
    ns.configure()
    return ns


def _cerebellarMF_with(**overrides):
    from tvb.simulator.models.cerebellar_mf import CerebellarMF
    m = CerebellarMF()
    for k, v in overrides.items():
        setattr(m, k, v)
    m.configure()
    return m


def _zerlaut_heun_reference(model, x0, dt, nstep):
    """Pure-Python Heun mirroring the C++ kernel (no coupling): k1 at the
    state, x1 = x + dt*k1 clamped to the model boundaries, k2 at x1,
    x += dt/2*(k1+k2) clamped again."""
    lo = {}
    for k, name in enumerate(model.state_variables):
        b = (model.state_variable_boundaries or {}).get(name)
        if b is not None and b[0] is not None:
            lo[k] = float(b[0])

    def clamp(v):
        for k, lo_v in lo.items():
            v[k] = np.maximum(v[k], lo_v)
        return v

    zero_c = np.zeros((len(model.cvar),) + np.asarray(x0).shape[1:])
    x = np.array(x0, dtype=np.float64)

    def dfun(state):
        return np.stack([np.asarray(a, dtype=np.float64)
                         for a in model.dfun(state, zero_c, 0.0)])

    for _ in range(nstep):
        k1 = dfun(x)
        x1 = clamp(x + dt * k1)
        k2 = dfun(x1)
        x = clamp(x + dt * 0.5 * (k1 + k2))
    return x


def _instantiate_model(name: str):
    cls = ModelsEnum(name).get_class()
    m = cls()
    m.configure()
    return m


_INTERIOR_STATE_OVERRIDES = {
    "JansenRit": {
        "y0": 0.12, "y1": 12.0, "y2": 8.0, "y3": 0.4, "y4": 2.5, "y5": 6.0,
    },
    "ZetterbergJansen": {
        "v1": 2.0, "y1": 1.5, "v2": 1.0, "y2": -1.5,
        "v3": 0.5, "y3": 0.8, "v4": -1.0, "y4": 1.2,
        "v5": 0.6, "y5": -0.9, "v6": 0.4, "v7": 0.3,
    },
    "Epileptor": {
        "x1": -1.1, "y1": -4.0, "z": 3.2, "x2": -0.6, "y2": 0.5, "g": -0.1,
    },
    "Epileptor2D": {
        "x1": -1.1, "z": 3.2,
    },
    "EpileptorRestingState": {
        "x1": -1.1, "y1": -4.0, "z": 3.2, "x2": -0.6, "y2": 0.5, "g": -0.1,
        "x_rs": -0.3, "y_rs": 0.2,
    },
    "EpileptorCodim3": {
        "x": 0.5, "y": 0.02, "z": 0.08,
    },
    "EpileptorCodim3SlowMod": {
        "x": 0.5, "y": 0.02, "z": 0.05, "uA": 0.03, "uB": 0.04,
    },
    "CoombesByrne": {
        "r": 0.6, "V": -0.8, "g": 1.3, "q": 0.1,
    },
    "CoombesByrne2D": {
        "r": 0.6, "V": -0.5,
    },
    "DumontGutkin": {
        "r_e": 0.35, "V_e": -0.4, "s_ee": 0.25, "s_ei": 0.20,
        "r_i": 0.35, "V_i": -0.4, "s_ie": 0.25, "s_ii": 0.20,
    },
    "GastSchmidtKnosche_SD": {
        "r": 0.5, "V": -0.8, "A": 0.15, "B": 0.05,
    },
    "GastSchmidtKnosche_SF": {
        "r": 0.5, "V": -0.8, "A": 0.15, "B": 0.05,
    },
    "GastSollaKennedy": {
        "r": 0.12, "v": -55.0, "u": 4.0, "s": 0.8,
        "r_i": 0.12, "v_i": -55.0, "u_i": 4.0, "s_i": 0.8,
    },
    "KIonEx": {
        "x": 0.35, "V": -58.0, "n": 0.35, "DKi": -3.5, "Kg": -11.0,
    },
    "LarterBreakspear": {
        "V": -0.25, "W": 0.25, "Z": 0.05,
    },
    "ReducedSetFitzHughNagumo": {
        "xi": 0.3, "eta": -0.2, "alpha": -0.25, "beta": 0.15,
    },
    "ReducedSetHindmarshRose": {
        "xi": 0.25, "eta": -1.5, "tau": 4.0,
        "alpha": -0.2, "beta": -1.0, "gamma": 4.5,
    },
    "ZerlautAdaptationFirstOrder": {
        "E": 0.025, "I": 0.035, "W_e": 25.0, "W_i": 5.0, "ou_drift": 0.02,
    },
    "ZerlautAdaptationSecondOrder": {
        "E": 0.025, "I": 0.035, "C_ee": 1.5e-4, "C_ei": 4.0e-5,
        "C_ii": 1.5e-4, "W_e": 25.0, "W_i": 5.0, "ou_drift": 0.02,
    },
    "CerebellarMF": {
        "GrC": 500.0, "GoC": 5000.0, "MLI": 15000.0, "PC": 38000.0, "noise": 0.2,
    },
}


def _make_interior_state(model, n_nodes: int) -> np.ndarray:
    """Build a deterministic float32-representable interior state (n_svar, n_nodes, n_modes)."""
    name = type(model).__name__
    n_svar = int(model.nvar)
    n_modes = int(getattr(model, "number_of_modes", 1))
    sv_names = tuple(str(s) for s in model.state_variables)
    svr = dict(getattr(model, "state_variable_range", {}) or {})
    sv_lo, sv_hi = _extract_sv_bounds(model, n_svar)
    overrides = _INTERIOR_STATE_OVERRIDES.get(name, {})

    x0 = np.empty((n_svar, n_nodes, n_modes), dtype=np.float64)
    for si, sv in enumerate(sv_names):
        if sv in overrides:
            base = float(overrides[sv])
            span = max(abs(base) * 0.15, 0.05)
            if name in ("ZerlautAdaptationFirstOrder", "ZerlautAdaptationSecondOrder") and sv in ("C_ee", "C_ei", "C_ii"):
                span = 3e-5
            elif name == "CerebellarMF" and sv != "noise":
                span = base * 0.05
        else:
            lo_r, hi_r = svr.get(sv, np.array([-0.5, 0.5]))
            lo_r, hi_r = float(lo_r), float(hi_r)
            if lo_r == hi_r:
                base = lo_r
                span = 0.0
            else:
                base = 0.5 * (lo_r + hi_r)
                span = 0.2 * (hi_r - lo_r)

        for ni in range(n_nodes):
            for mi in range(n_modes):
                # Deterministic spread across nodes and modes
                frac = ((ni + 1) / (n_nodes + 1) - 0.5) + 0.35 * ((mi + 1) / (n_modes + 1) - 0.5)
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
                    hi_b = float(sv_hi[si])
                    val = min(val, hi_b - 0.05)
                x0[si, ni, mi] = val

    # Round-trip through float32 so Python and C++ see identical initial bits.
    return x0.astype(np.float32).astype(np.float64)


def _seed_simulator_state(sim: ClassicSimulator, x0: np.ndarray) -> None:
    """Deterministically seed sim.current_state and sim.history.buffer from x0."""
    sim.current_step = 0
    sim.current_state = x0.copy()
    cvars = [int(c) for c in np.atleast_1d(sim.history.cvars)]
    n_time = int(sim.history.n_time)
    for t_slot in range(n_time):
        # Slight deterministic variation across delay slots (exact in float32)
        scale = np.float32(1.0 + 0.02 * (t_slot % 5))
        for k, sv in enumerate(cvars):
            sim.history.buffer[t_slot, k, :, :] = (
                x0[sv, :, :].astype(np.float32) * scale
            ).astype(np.float64)


def _choose_probe_dt(model, x0: np.ndarray, dx_py: np.ndarray) -> float:
    """Pick a 1-step Euler dt large enough for low float32 subtraction error,
    yet small enough that no finite state_variable_boundary clamp triggers."""
    n_svar = int(model.nvar)
    sv_lo, sv_hi = _extract_sv_bounds(model, n_svar)
    dt = 0.05
    if sv_lo is not None:
        for si in range(n_svar):
            dx_s = dx_py[si]
            x_s = x0[si]
            if np.isfinite(sv_lo[si]):
                lo = float(sv_lo[si])
                neg = dx_s < 0.0
                if np.any(neg):
                    margins = np.maximum(x_s[neg] - lo, 0.0)
                    max_dt = float(np.min(0.4 * margins / np.maximum(-dx_s[neg], 1e-12)))
                    dt = min(dt, max_dt)
            if sv_hi is not None and np.isfinite(sv_hi[si]):
                hi = float(sv_hi[si])
                pos = dx_s > 0.0
                if np.any(pos):
                    margins = np.maximum(hi - x_s[pos], 0.0)
                    max_dt = float(np.min(0.4 * margins / np.maximum(dx_s[pos], 1e-12)))
                    dt = min(dt, max_dt)
    # Keep dt in a float32-clean range
    return float(np.float32(max(min(dt, 0.05), 1e-5)))


def _probe_dfun_parity(
    model,
    *,
    x0: np.ndarray | None = None,
    cfun=None,
    rtol: float = 2e-3,
    atol: float = 2e-4,
    n_nodes: int = 2,
):
    """Compare C++ IR 1-step Euler derivative (x1 - x0) / dt against Python model.dfun."""
    name = type(model).__name__
    if x0 is None:
        x0 = _make_interior_state(model, n_nodes)
    else:
        x0 = np.asarray(x0, dtype=np.float32).astype(np.float64)

    if cfun is None:
        a_scale = 1e-4 if name == "CerebellarMF" else 0.05
        cfun = coupling.Linear(a=np.array([a_scale], dtype=np.float64))

    conn = make_n_node_connectivity(n_nodes, delays=True)
    # Build a temporary simulator to evaluate exact step-1 delayed coupling c0
    sim_probe = ClassicSimulator(
        model=model,
        connectivity=conn,
        coupling=cfun,
        integrator=integrators.EulerDeterministic(dt=0.05),
        monitors=(monitors.Raw(),),
    ).configure()
    _seed_simulator_state(sim_probe, x0)
    c0 = sim_probe.coupling(sim_probe.current_step + 1, sim_probe.history)
    dx_py = np.asarray(model.dfun(x0, c0), dtype=np.float64)
    assert np.all(np.isfinite(dx_py)), f"{name}: Python dfun returned NaN/Inf: {dx_py}"

    dt = _choose_probe_dt(model, x0, dx_py)

    # Re-configure Simulator with the chosen probe dt (and recompute c0 for its idelays)
    sim = ClassicSimulator(
        model=model,
        connectivity=make_n_node_connectivity(n_nodes, delays=True),
        coupling=cfun,
        integrator=integrators.EulerDeterministic(dt=dt),
        monitors=(monitors.Raw(),),
    ).configure()
    _seed_simulator_state(sim, x0)
    c0 = sim.coupling(sim.current_step + 1, sim.history)
    dx_py = np.asarray(model.dfun(x0, c0), dtype=np.float64)
    assert np.all(np.isfinite(dx_py)), f"{name}: Python dfun returned NaN/Inf at dt={dt}"

    run_classic_slice(sim, n_steps=1)
    x1 = np.asarray(sim.current_state, dtype=np.float64)
    assert np.all(np.isfinite(x1)), f"{name}: C++ IR state returned NaN/Inf after 1 Euler step"

    dx_cpp = (x1 - x0) / float(np.float32(dt))
    assert np.all(np.isfinite(dx_cpp)), f"{name}: extracted dx_cpp has NaN/Inf"

    # Scale atol safely when |x0| / dt introduces float32 ULP quantization noise
    f32_eps = float(np.finfo(np.float32).eps)
    ulp_floor = 4.0 * f32_eps * float(np.max(np.abs(x0))) / float(np.float32(dt))
    eff_atol = max(atol, ulp_floor)
    np.testing.assert_allclose(
        dx_cpp,
        dx_py,
        rtol=rtol,
        atol=eff_atol,
        err_msg=f"{name}: 1-step Euler derivative mismatch (dt={dt})",
    )
    return dx_py, dx_cpp


def _run_classic_py_vs_ir(
    model_factory,
    *,
    dt: float = 0.05,
    n_steps: int = 20,
    coupling_a: float = 0.05,
    cfun_factory=None,
    n_nodes: int = 3,
):
    """Run identical classic Simulator (Python Heun) and run_classic_slice (C++ IR)."""
    m_py = model_factory()
    m_ir = model_factory()
    x0 = _make_interior_state(m_py, n_nodes)

    if cfun_factory is None:
        cfun_py = coupling.Linear(a=np.array([coupling_a], dtype=np.float64))
        cfun_ir = coupling.Linear(a=np.array([coupling_a], dtype=np.float64))
    else:
        cfun_py = cfun_factory()
        cfun_ir = cfun_factory()

    sim_py = ClassicSimulator(
        model=m_py,
        connectivity=make_n_node_connectivity(n_nodes, delays=True),
        coupling=cfun_py,
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(monitors.Raw(),),
    ).configure()
    sim_ir = ClassicSimulator(
        model=m_ir,
        connectivity=make_n_node_connectivity(n_nodes, delays=True),
        coupling=cfun_ir,
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(monitors.Raw(),),
    ).configure()

    _seed_simulator_state(sim_py, x0)
    _seed_simulator_state(sim_ir, x0)

    (t_py, y_py), = sim_py.run(n_steps=n_steps)
    (t_ir, y_ir), = run_classic_slice(sim_ir, n_steps=n_steps)
    return (
        np.asarray(t_py, dtype=np.float64),
        np.asarray(y_py, dtype=np.float64),
        np.asarray(t_ir, dtype=np.float64),
        np.asarray(y_ir, dtype=np.float64),
    )


def _nondefault_dfun_cases():
    from tvb.simulator.models.cerebellar_mf import CerebellarMF
    from tvb.simulator.models.epileptor import Epileptor, Epileptor2D
    from tvb.simulator.models.epileptorcodim3 import (
        EpileptorCodim3,
        EpileptorCodim3SlowMod,
    )
    from tvb.simulator.models.hopfield import Hopfield
    from tvb.simulator.models.stefanescu_jirsa import (
        ReducedSetFitzHughNagumo,
        ReducedSetHindmarshRose,
    )
    from tvb.simulator.models.wilson_cowan import WilsonCowan
    from tvb.simulator.models.zerlaut import (
        ZerlautAdaptationFirstOrder,
        ZerlautAdaptationSecondOrder,
    )

    cases = []

    def _add(case_id, model_fn, x0_fn=None, cfun_fn=None):
        cases.append(pytest.param(model_fn, x0_fn, cfun_fn, id=case_id))

    # 1. WilsonCowan(shift_sigmoid=False)
    def _wc_unshifted():
        m = WilsonCowan(shift_sigmoid=np.array([False]))
        m.configure()
        return m
    _add("WilsonCowan_shift_sigmoid_False", _wc_unshifted)

    # 2. Epileptor(modification=True) and Epileptor2D(modification=True)
    def _epi_mod():
        m = Epileptor(modification=np.array([True]))
        m.configure()
        return m
    _add("Epileptor_modification_True", _epi_mod)

    def _epi2d_mod():
        m = Epileptor2D(modification=np.array([True]))
        m.configure()
        return m
    _add("Epileptor2D_modification_True", _epi2d_mod)

    # 3. Hopfield(dynamic=0) and Hopfield(dynamic=1) with Linear & PreSigmoidal(dynamic=True)
    def _hop_static():
        m = Hopfield(dynamic=np.array([0]), taux=np.array([1.5]), tauT=np.array([4.0]))
        m.configure()
        return m
    _add("Hopfield_dynamic_0", _hop_static)

    def _hop_dyn():
        m = Hopfield(dynamic=np.array([1]), taux=np.array([1.5]), tauT=np.array([4.0]))
        m.configure()
        return m
    _add("Hopfield_dynamic_1_linear", _hop_dyn)
    _add(
        "Hopfield_dynamic_1_presigmoidal_dyn",
        _hop_dyn,
        cfun_fn=lambda: coupling.PreSigmoidal(
            dynamic=True, globalT=False, G=np.array([1.2]), H=np.array([0.8])
        ),
    )
    _add(
        "Hopfield_dynamic_1_presigmoidal_globalT",
        _hop_dyn,
        cfun_fn=lambda: coupling.PreSigmoidal(
            dynamic=True, globalT=True, G=np.array([1.2]), H=np.array([0.8])
        ),
    )

    # 4. EpileptorCodim3 (N=1,2,3 x modification=True/False)
    for n_branch in (1, 2, 3):
        for mod_flag in (True, False):
            def _ec3(nb=n_branch, mf=mod_flag):
                m = EpileptorCodim3(
                    N=np.array([nb]),
                    modification=np.array([mf]),
                    Ks=np.array([0.2]),
                )
                m.configure()
                return m
            _add(f"EpileptorCodim3_N{n_branch}_mod{int(mod_flag)}", _ec3)

    # 5. EpileptorCodim3SlowMod (N=1,2,3)
    for n_branch in (1, 2, 3):
        def _ec3s(nb=n_branch):
            m = EpileptorCodim3SlowMod(
                N=np.array([nb]),
                Ks=np.array([0.2]),
            )
            m.configure()
            return m
        _add(f"EpileptorCodim3SlowMod_N{n_branch}", _ec3s)

    # 6. ReducedSetFitzHughNagumo & ReducedSetHindmarshRose with non-default derived params
    def _rfhn_nondef():
        m = ReducedSetFitzHughNagumo(
            mu=np.array([1.2]), sigma=np.array([0.45]), a=np.array([0.35]),
        )
        m.configure()
        return m
    _add("ReducedSetFitzHughNagumo_nondefault", _rfhn_nondef)

    def _rhr_nondef():
        m = ReducedSetHindmarshRose(
            mu=np.array([2.8]), sigma=np.array([0.35]), a=np.array([1.1]),
        )
        m.configure()
        return m
    _add("ReducedSetHindmarshRose_nondefault", _rhr_nondef)

    # 7. Zerlaut 1st & 2nd order with non-zero ou_drift, coupling, S_i=0.7,
    #    external_input_*, and clamp-order edge case (c_0 + wn*ou < 0 before external_input > 0!)
    def _z1_edge():
        m = ZerlautAdaptationFirstOrder(
            weight_noise=np.array([0.05]),
            external_input_ex_ex=np.array([0.15]),
            external_input_ex_in=np.array([0.01]),
            external_input_in_ex=np.array([0.12]),
            external_input_in_in=np.array([0.015]),
        )
        m.configure()
        return m

    def _z1_x0():
        # Node 0 has ou_drift=-2.0 -> weight_noise*ou_drift = -0.10, c_0 ~ +0.01
        # => c_0 + wn*ou_drift = -0.09 < 0, then + external_input_ex_ex(0.15) = +0.06 > 0!
        # Node 1 has positive ou_drift=+0.4.
        return np.array(
            [
                [[0.025], [0.040]],  # E
                [[0.035], [0.050]],  # I
                [[25.0],  [40.0]],   # W_e
                [[5.0],   [10.0]],   # W_i
                [[-2.0],  [0.4]],    # ou_drift
            ],
            dtype=np.float64,
        )

    _add("Zerlaut1_clamp_order_and_ou", _z1_edge, x0_fn=_z1_x0)

    def _z2_edge():
        m = ZerlautAdaptationSecondOrder(
            S_i=np.array([0.7]),
            weight_noise=np.array([0.05]),
            external_input_ex_ex=np.array([0.15]),
            external_input_ex_in=np.array([0.01]),
            external_input_in_ex=np.array([0.12]),
            external_input_in_in=np.array([0.015]),
        )
        m.configure()
        return m

    def _z2_x0():
        return np.array(
            [
                [[0.025],   [0.040]],    # E
                [[0.035],   [0.050]],    # I
                [[1.8e-4],  [2.5e-4]],   # C_ee
                [[6.0e-5],  [-5.0e-5]],  # C_ei
                [[1.6e-4],  [2.2e-4]],   # C_ii
                [[25.0],    [40.0]],     # W_e
                [[5.0],     [10.0]],     # W_i
                [[-2.0],    [0.4]],      # ou_drift
            ],
            dtype=np.float64,
        )

    _add("Zerlaut2_clamp_order_Si_cov", _z2_edge, x0_fn=_z2_x0)

    # 8. CerebellarMF flag combinations
    for leg in (False, True):
        for add_n in (False, True):
            def _crbl(ul=leg, an=add_n):
                m = CerebellarMF(
                    use_legacy_goc_e_e=np.array([ul]),
                    add_noise_mli_pc=np.array([an]),
                    weight_noise=np.array([1.0]),
                )
                m.configure()
                return m
            _add(f"CerebellarMF_legacy{int(leg)}_noise{int(add_n)}", _crbl)

    return cases


_TRAJECTORY_STEP_PARAMS = {
    "KIonEx": (0.005, 0.01),
    "CerebellarMF": (0.05, 1e-4),
    "GastSollaKennedy": (0.01, 0.01),
    "Epileptor": (0.02, 0.05),
    "Epileptor2D": (0.02, 0.05),
    "EpileptorRestingState": (0.02, 0.05),
    "JansenRit": (0.02, 0.02),
    "ZetterbergJansen": (0.02, 0.02),
    "ReducedSetFitzHughNagumo": (0.02, 0.05),
    "ReducedSetHindmarshRose": (0.02, 0.05),
    "MontbrioPazoRoxin": (0.01, 0.02),
    "CoombesByrne": (0.01, 0.02),
    "CoombesByrne2D": (0.01, 0.02),
    "DumontGutkin": (0.01, 0.02),
    "GastSchmidtKnosche_SD": (0.01, 0.02),
    "GastSchmidtKnosche_SF": (0.01, 0.02),
}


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


_STIFF_INTERIOR_OVERRIDES = {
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
    overrides = _STIFF_INTERIOR_OVERRIDES.get(name, {})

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


@pytest.mark.parametrize("model", _model_instances(),
                         ids=lambda m: type(m).__name__)
def test_model_parity(model):
    name = type(model).__name__
    x0 = _make_interior_state(model, 3)

    py_out = run_python_network(
        _build_single_subnet(model), NSTEP, initial_states=[x0.copy()]
    )
    cpp_out = CppBackend().run_network(
        _build_single_subnet(model), NSTEP, initial_states=[x0.copy()]
    )
    assert len(cpp_out) == len(py_out) == 1
    (t_py, d_py, _), (t_cp, d_cp, _) = py_out[0], cpp_out[0]
    assert d_cp.shape == d_py.shape, (name, d_cp.shape, d_py.shape)
    assert np.all(np.isfinite(d_py)), f"model {name} Python trajectory non-finite"
    assert np.all(np.isfinite(d_cp)), f"model {name} C++ trajectory non-finite"
    atol = 1e-3 if name in ("CerebellarMF", "KIonEx", "JansenRit", "ZetterbergJansen") else 2e-4
    np.testing.assert_allclose(
        d_cp, d_py, rtol=2e-3, atol=atol,
        err_msg=f"model {name} trajectory mismatch",
    )


@pytest.mark.parametrize("overrides", [
    {},
    {"use_legacy_goc_e_e": np.array([True])},
    {"add_noise_mli_pc": np.array([True])},
    {"use_legacy_goc_e_e": np.array([True]),
     "add_noise_mli_pc": np.array([True])},
])
def test_cerebellar_mf_flags(overrides):
    """CerebellarMF legacy/noise-flag variants match pure-Python NetworkSet."""
    m = _cerebellarMF_with(**overrides)
    x0 = _make_interior_state(m, 3)
    py_out = run_python_network(
        _build_single_subnet(m), NSTEP, initial_states=[x0.copy()]
    )
    cpp_out = CppBackend().run_network(
        _build_single_subnet(_cerebellarMF_with(**overrides)), NSTEP,
        initial_states=[x0.copy()],
    )
    for (_, d_py, _), (_, d_cp, _) in zip(py_out, cpp_out):
        np.testing.assert_allclose(d_cp, d_py, rtol=2e-3, atol=1e-3)


@pytest.mark.parametrize("e0", [0.05, 0.1])
def test_zerlaut_second_order_matches_python_dfun(e0):
    from tvb.simulator.models.zerlaut import ZerlautAdaptationSecondOrder

    m = ZerlautAdaptationSecondOrder()
    m.configure()
    # nonzero, UNEQUAL covariances: the corrected and stale dC_ei term
    # orders differ by (C_ee - C_ei)*(dfe_TF_i - dfe_TF_e)
    # + (C_ii - C_ei)*(dfi_TF_e - dfi_TF_i), which vanishes when the
    # covariances are equal — equal values would make the test blind
    x0 = np.zeros((len(m.state_variables), 3, 1))
    x0[0] = 0.01        # E (working regime)
    x0[1] = 0.01        # I
    x0[2] = 0.3         # C_ee
    x0[3] = 0.05        # C_ei
    x0[4] = 0.5         # C_ii
    x0[5] = 50.0        # W_e
    sn = Subnetwork(name="S", model=m, scheme=HeunDeterministic(dt=DT),
                    nnodes=3)
    sn.configure()
    ns = NetworkSet(subnets=[sn], projections=[])
    ns.configure()

    nstep = 300
    cpp_cn = CppBackend().compile(ns)
    _, snap_cpp = cpp_cn.run(nstep, initial_states=[x0.copy()],
                             return_snapshot=True)

    ref = _zerlaut_heun_reference(
        ZerlautAdaptationSecondOrder(), x0, DT, nstep)

    state = np.asarray(snap_cpp["states"][0], dtype=np.float64).reshape(
        len(ref), ref.shape[1], ref.shape[2])
    # the corrected term order is a dC_ei property: C_ei is the sensitive
    # state; E follows through the 0.5*C_ei*d2f feedback
    np.testing.assert_allclose(
        state[3], ref[3], rtol=1e-4, atol=1e-6,
        err_msg="ZerlautAdaptationSecondOrder C_ei (cpp backend) "
                "diverged from the corrected Python dfun")
    np.testing.assert_allclose(
        state[0], ref[0], rtol=5e-3, atol=1e-6,
        err_msg="ZerlautAdaptationSecondOrder E (cpp backend) "
                "diverged from the corrected Python dfun")


def test_model_registry_three_handwritten_and_twenty_seven_generated():
    """Verify ModelRegistry consolidation across all 30 ModelsEnum classes."""
    models = ir.list_models()
    by_name = {m.name: m for m in models}

    # All 30 concrete ModelsEnum classes must be registered
    missing = set(ALL_30_MODEL_NAMES) - set(by_name)
    assert not missing, f"Models missing from ir.list_models(): {sorted(missing)}"

    # Exactly 3 hand-written models remain among the 30 classic stock models
    hw_names = {
        m.name for m in models if m.is_handwritten and m.name in ALL_30_MODEL_NAMES
    }
    assert hw_names == HANDWRITTEN_MODEL_NAMES, (
        f"Expected handwritten models {sorted(HANDWRITTEN_MODEL_NAMES)}, got {sorted(hw_names)}"
    )
    ct_mhsa = ir.find_model_by_name("CorticoThalamicMHSA")
    assert ct_mhsa is not None
    assert ct_mhsa.id == 13
    assert ct_mhsa.is_handwritten is True

    # All 10 retired duplicate models are now generated kernels (id >= 100)
    for name in sorted(RETIRED_DUPLICATE_NAMES):
        info = ir.find_model_by_name(name)
        assert info is not None, f"Retired model {name!r} missing from ModelRegistry"
        assert info.is_handwritten is False, f"{name} must not be handwritten"
        assert info.id >= 100, f"{name} must use generated id >= 100, got {info.id}"

    # Verify ModelInfo metadata fields are populated
    rfhn = ir.find_model_by_name("ReducedSetFitzHughNagumo")
    assert rfhn is not None
    assert rfhn.n_modes == 3
    assert rfhn.derived_size > 0
    assert rfhn.kernel_def_fingerprint

    rhr = ir.find_model_by_name("ReducedSetHindmarshRose")
    assert rhr is not None
    assert rhr.n_modes == 3
    assert rhr.derived_size > 0

    hop = ir.find_model_by_name("Hopfield")
    assert hop is not None
    assert hop.n_cvar == 2
    assert "dynamic" in list(hop.parm_names)


@pytest.mark.parametrize("model_name", ALL_30_MODEL_NAMES)
def test_all_30_models_dfun_derivative_parity(model_name):
    """1-step Euler C++ IR derivative matches Python model.dfun across all 30 models."""
    model = _instantiate_model(model_name)
    _probe_dfun_parity(model, rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize("model_fn,x0_fn,cfun_fn", _nondefault_dfun_cases())
def test_configured_nondefault_model_flags_and_derived_params(model_fn, x0_fn, cfun_fn):
    """Non-default flags, Cardano branches, derived params, and Zerlaut/CerebellarMF edge cases."""
    model = model_fn()
    x0 = x0_fn() if x0_fn is not None else None
    cfun = cfun_fn() if cfun_fn is not None else None
    _probe_dfun_parity(model, x0=x0, cfun=cfun, rtol=2e-3, atol=2e-4)


@pytest.mark.parametrize("model_name", ALL_30_MODEL_NAMES)
def test_all_30_models_active_projection_trajectory(model_name):
    """20-step Heun trajectory parity on 3-node asymmetric delayed connectivity."""
    dt, c_a = _TRAJECTORY_STEP_PARAMS.get(model_name, (0.05, 0.05))
    t_py, y_py, t_ir, y_ir = _run_classic_py_vs_ir(
        lambda: _instantiate_model(model_name),
        dt=dt,
        n_steps=20,
        coupling_a=c_a,
    )

    assert y_py.shape == y_ir.shape
    assert np.all(np.isfinite(y_py)), f"{model_name}: Python trajectory has NaN/Inf"
    assert np.all(np.isfinite(y_ir)), f"{model_name}: C++ IR trajectory has NaN/Inf"
    np.testing.assert_allclose(t_ir, t_py, rtol=1e-6, atol=1e-6)

    atol = 1e-3 if model_name in ("CerebellarMF", "KIonEx", "JansenRit", "ZetterbergJansen") else 2e-4
    np.testing.assert_allclose(
        y_ir,
        y_py,
        rtol=2e-3,
        atol=atol,
        err_msg=f"{model_name}: 20-step Heun active-projection trajectory mismatch",
    )


def test_reduced_wong_wang_expm1_cancellation():
    """RWW / RWWExcInh / DecoBalancedExcInh stay finite and accurate at a*x - b ~ 1e-7."""
    from tvb.simulator.models.wong_wang import ReducedWongWang
    from tvb.simulator.models.wong_wang_exc_inh import (
        DecoBalancedExcInh,
        ReducedWongWangExcInh,
    )

    # ReducedWongWang: d * (a * x_ww - b) ~ 1e-7 (< float32 eps -> 1 - expf() == 0 -> inf without -expm1f)
    m_rww = ReducedWongWang(
        a=np.array([0.27]),
        b=np.array([0.0]),
        d=np.array([154.0]),
        w=np.array([0.0]),
        J_N=np.array([0.0]),
        I_o=np.array([1e-7 / (0.27 * 154.0)]),
    )
    m_rww.configure()
    x0_rww = np.array([[[0.35], [0.55]]], dtype=np.float64)
    _probe_dfun_parity(
        m_rww,
        x0=x0_rww,
        cfun=coupling.Linear(a=np.array([0.0])),
        rtol=1e-3,
        atol=1e-4,
    )

    # ReducedWongWangExcInh: both x_e * d_e ~ 5e-8 and x_i * d_i ~ 5.4e-8
    m_ei = ReducedWongWangExcInh(
        b_e=np.array([0.0]),
        b_i=np.array([0.0]),
        J_N=np.array([0.0]),
        J_i=np.array([0.0]),
        W_e=np.array([1.0]),
        W_i=np.array([1.0]),
        I_ext=np.array([0.0]),
        I_o=np.array([1e-9]),
    )
    m_ei.configure()
    x0_ei = np.array([[[0.30], [0.50]], [[0.25], [0.45]]], dtype=np.float64)
    _probe_dfun_parity(
        m_ei,
        x0=x0_ei,
        cfun=coupling.Linear(a=np.array([0.0])),
        rtol=1e-3,
        atol=1e-4,
    )

    # DecoBalancedExcInh: M_i-scaled excitatory/inhibitory transfer functions near 0/0
    m_deco = DecoBalancedExcInh(
        b_e=np.array([0.0]),
        b_i=np.array([0.0]),
        J_N=np.array([0.0]),
        J_i=np.array([0.0]),
        W_e=np.array([1.0]),
        W_i=np.array([1.0]),
        I_ext=np.array([0.0]),
        I_o=np.array([1e-9]),
        M_i=np.array([1.2]),
    )
    m_deco.configure()
    _probe_dfun_parity(
        m_deco,
        x0=x0_ei,
        cfun=coupling.Linear(a=np.array([0.0])),
        rtol=1e-3,
        atol=1e-4,
    )


def test_kionex_inner_double_trajectory_parity():
    """KIonEx (inner-double precision allowlist) over 100 steps vs classic float64."""
    t_py, y_py, t_ir, y_ir = _run_classic_py_vs_ir(
        lambda: _instantiate_model("KIonEx"),
        dt=0.005,
        n_steps=100,
        coupling_a=0.01,
    )
    assert np.all(np.isfinite(y_py))
    assert np.all(np.isfinite(y_ir))
    np.testing.assert_allclose(t_ir, t_py, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y_ir, y_py, rtol=2e-3, atol=2e-3)


def test_reduced_set_runtime_derived_data():
    """ReducedSet* non-default parameters use live runtime derived_data, not baked *_lit."""
    from tvb.simulator.models.stefanescu_jirsa import (
        ReducedSetFitzHughNagumo,
        ReducedSetHindmarshRose,
    )

    # ReducedSetFitzHughNagumo: non-default (mu=1.3, sigma=0.5, a=0.3)
    def _rfhn_nondef():
        m = ReducedSetFitzHughNagumo(
            mu=np.array([1.3]), sigma=np.array([0.5]), a=np.array([0.3]),
        )
        m.configure()
        return m

    def _rfhn_def():
        m = ReducedSetFitzHughNagumo()
        m.configure()
        return m

    # Verify lower_classic_simulator packs runtime derived_data of exact derived_size
    sim_check = ClassicSimulator(
        model=_rfhn_nondef(),
        connectivity=make_n_node_connectivity(3, delays=True),
        coupling=coupling.Linear(a=np.array([0.05])),
        integrator=integrators.HeunDeterministic(dt=0.02),
        monitors=(monitors.Raw(),),
    ).configure()
    net_spec, _, _ = lower_classic_simulator(sim_check, n_steps=5)
    rfhn_info = ir.find_model_by_name("ReducedSetFitzHughNagumo")
    assert len(net_spec.subnets[0].derived_data) == rfhn_info.derived_size > 0
    assert len(net_spec.projections[0].mode_map) == 9

    t_py, y_py, t_ir, y_ir = _run_classic_py_vs_ir(
        _rfhn_nondef, dt=0.02, n_steps=20, coupling_a=0.05,
    )
    _, _, _, y_def_ir = _run_classic_py_vs_ir(
        _rfhn_def, dt=0.02, n_steps=20, coupling_a=0.05,
    )
    assert np.all(np.isfinite(y_ir))
    np.testing.assert_allclose(t_ir, t_py, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y_ir, y_py, rtol=2e-3, atol=2e-4)
    assert float(np.max(np.abs(y_ir - y_def_ir))) > 1e-2, (
        "ReducedSetFitzHughNagumo non-default run matched default run — derived_data may be baked!"
    )

    # Also verify Scaling and Difference (has_pre=True) projections lower cleanly across 3 modes
    for cfun_factory in (
        lambda: coupling.Scaling(a=np.array([0.05])),
        lambda: coupling.Difference(a=np.array([0.05])),
    ):
        _, yp, _, yi = _run_classic_py_vs_ir(
            _rfhn_nondef, dt=0.02, n_steps=10, cfun_factory=cfun_factory,
        )
        assert np.all(np.isfinite(yi))
        np.testing.assert_allclose(yi, yp, rtol=2e-3, atol=2e-4)

    # ReducedSetHindmarshRose: non-default (mu=2.9, sigma=0.4, a=1.1)
    def _rhr_nondef():
        m = ReducedSetHindmarshRose(
            mu=np.array([2.9]), sigma=np.array([0.4]), a=np.array([1.1]),
        )
        m.configure()
        return m

    def _rhr_def():
        m = ReducedSetHindmarshRose()
        m.configure()
        return m

    t_py_hr, y_py_hr, t_ir_hr, y_ir_hr = _run_classic_py_vs_ir(
        _rhr_nondef, dt=0.02, n_steps=20, coupling_a=0.05,
    )
    _, _, _, y_def_hr = _run_classic_py_vs_ir(
        _rhr_def, dt=0.02, n_steps=20, coupling_a=0.05,
    )
    assert np.all(np.isfinite(y_ir_hr))
    np.testing.assert_allclose(t_ir_hr, t_py_hr, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y_ir_hr, y_py_hr, rtol=2e-3, atol=2e-4)
    assert float(np.max(np.abs(y_ir_hr - y_def_hr))) > 1e-2, (
        "ReducedSetHindmarshRose non-default run matched default run — derived_data may be baked!"
    )


@_SKIP_WASM_RUNTIME_COMPILE
def test_model_split_fingerprints_and_single_class_extra_models(tmp_path, monkeypatch):
    """Split kernel_def vs configured_instance fingerprints, and single-class only_extra=True."""
    from tvb.basic.neotraits.api import Final, List, NArray
    from tvb.simulator.models.base import Model
    from tvb.simulator.models.hopfield import Hopfield
    from tvb.simulator.models.linear import Linear
    from tvb.simulator.models.stefanescu_jirsa import ReducedSetFitzHughNagumo

    # 1. Runtime parameter changes preserve kernel_def_fingerprint but change configured_instance_fingerprint
    lin_a = Linear(gamma=np.array([-0.5]))
    lin_a.configure()
    lin_b = Linear(gamma=np.array([-2.0]))
    lin_b.configure()
    assert dfungen.kernel_def_fingerprint(lin_a) == dfungen.kernel_def_fingerprint(lin_b)
    assert dfungen.kernel_def_fingerprint(Linear) == dfungen.kernel_def_fingerprint(lin_a)
    assert dfungen.configured_instance_fingerprint(lin_a) != dfungen.configured_instance_fingerprint(lin_b)

    rfhn_a = ReducedSetFitzHughNagumo()
    rfhn_a.configure()
    rfhn_b = ReducedSetFitzHughNagumo(mu=np.array([1.3]), sigma=np.array([0.5]), a=np.array([0.3]))
    rfhn_b.configure()
    assert dfungen.kernel_def_fingerprint(rfhn_a) == dfungen.kernel_def_fingerprint(rfhn_b)
    assert dfungen.configured_instance_fingerprint(rfhn_a) != dfungen.configured_instance_fingerprint(rfhn_b)

    hop_0 = Hopfield(dynamic=np.array([0]))
    hop_0.configure()
    hop_1 = Hopfield(dynamic=np.array([1]))
    hop_1.configure()
    assert dfungen.kernel_def_fingerprint(hop_0) == dfungen.kernel_def_fingerprint(hop_1)
    assert dfungen.kernel_def_fingerprint(Hopfield) == dfungen.kernel_def_fingerprint(hop_0)
    assert dfungen.configured_instance_fingerprint(hop_0) != dfungen.configured_instance_fingerprint(hop_1)

    # 2. generate_lib(..., extra_models={"MyCustomOsc": ...}, only_extra=True)
    #    compiles ONLY 1 model without calling collect_models()!
    class MyCustomOsc(Model):
        alpha = NArray(default=np.array([0.8]))
        beta = NArray(default=np.array([0.4]))
        coupling_terms = Final(default=["Coupling_Term"])
        parameter_names = List(of=str, default=["alpha", "beta"])
        state_variable_dfuns = Final(
            default={
                "u": "-alpha * u + v + Coupling_Term",
                "v": "-beta * u - 0.1 * v",
            }
        )
        state_variable_range = Final(
            default={"u": np.array([-1.0, 1.0]), "v": np.array([-1.0, 1.0])}
        )
        variables_of_interest = List(of=str, choices=("u", "v"), default=("u",))
        state_variables = ("u", "v")
        _nvar = 2
        cvar = np.array([0], dtype=np.int32)

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            u, v = state_variables
            return np.array([-self.alpha * u + v + coupling[0], -self.beta * u - 0.1 * v])

    custom = MyCustomOsc()
    custom.configure()

    def _forbid_collect(*args, **kwargs):
        raise AssertionError("collect_models() must not be called when only_extra=True")

    monkeypatch.setattr(dfungen, "collect_models", _forbid_collect)
    so_path, model_ids, meta = dfungen.generate_lib(
        tmp_path,
        extra_models={"MyCustomOsc": custom},
        only_extra=True,
    )
    assert so_path.exists()
    assert len(meta) == 1
    assert set(meta) == {"MyCustomOsc"}
    assert set(model_ids) == {"MyCustomOsc"}


def test_integrator_level_state_variable_boundaries_parity():
    """Verify bounds set solely on Integrator (not Model) clamp identically in C++ and Python."""
    dt = 0.05
    n_steps = 25
    conn_probe = make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    ic = np.full((int(conn_probe.horizon), 1, 3, 1), 0.45, dtype=np.float64)

    def _build(backend: str):
        return ClassicSimulator(
            connectivity=make_connectivity(dt=dt),
            model=models.Linear(gamma=np.array([0.5])),
            coupling=coupling.Linear(a=np.array([0.1]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(
                dt=dt,
                bounded_state_variable_indices=np.array([0]),
                state_variable_boundaries=np.array([[0.0, 0.5]]),
            ),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    sim_py = _build("python")
    sim_cpp = _build("cpp")
    assert sim_cpp.model.state_variable_boundaries is None

    [(t_py, y_py)] = sim_py.run(n_steps=n_steps)
    [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps)
    assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
    # Verify upper bound 0.5 was actually hit and enforced!
    assert float(np.max(y_cpp)) <= 0.5 + 1e-6
    assert float(np.max(y_cpp)) >= 0.5 - 1e-5
    np.testing.assert_array_equal(t_cpp, t_py)
    np.testing.assert_allclose(y_cpp, y_py, rtol=1e-5, atol=1e-6)


def test_non_integrated_variables_rejected_and_auto_fallback():
    """Verify has_nonint_vars and update_state_variables_after_integration fall back cleanly."""
    dt = 0.1
    conn_probe = make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    # Model with non_integrated_variables (has_nonint_vars == True).
    class _NonIntModel(models.Generic2dOscillator):
        non_integrated_variables = ["W"]

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            return -0.5 * state_variables + coupling[0:1]

        def update_state_variables_after_integration(self, state_variables):
            state_variables[1] = state_variables[0] * 0.5
            return state_variables

    ic_ni = np.full((horizon, 2, 3, 1), 0.4, dtype=np.float64)

    def _build_ni(backend: str):
        return ClassicSimulator(
            connectivity=make_connectivity(dt=dt),
            model=_NonIntModel(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_ni.copy(),
            monitors=[monitors.Raw()],
            simulation_length=1.0,
            backend=backend,
        ).configure()

    sim_ni_py = _build_ni("python")
    assert bool(sim_ni_py.model.has_nonint_vars) is True
    supported_ni, reasons_ni = check_classic_cpp_support(sim_ni_py)
    assert supported_ni is False
    assert reasons_ni

    with pytest.raises(NotImplementedError):
        _build_ni("cpp").run(n_steps=10)

    sim_ni_auto = _build_ni("auto")
    [(t_py, y_py)] = sim_ni_py.run(n_steps=10)
    [(t_auto, y_auto)] = sim_ni_auto.run(n_steps=10)
    assert sim_ni_auto.last_run_diagnostics["executor"] == "python"
    assert sim_ni_auto.last_run_diagnostics["fallback_reason"]
    np.testing.assert_array_equal(y_auto, y_py)

    # Stock Linear subclass overriding ONLY update_state_variables_after_integration.
    class _PostUpdateLinear(models.Linear):
        def update_state_variables_after_integration(self, state_variables):
            return state_variables + 0.01

    ic_pu = np.full((horizon, 1, 3, 1), 0.25, dtype=np.float64)

    def _build_pu(backend: str):
        return ClassicSimulator(
            connectivity=make_connectivity(dt=dt),
            model=_PostUpdateLinear(gamma=np.array([-0.5])),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_pu.copy(),
            monitors=[monitors.Raw()],
            simulation_length=1.0,
            backend=backend,
        ).configure()

    sim_pu_py = _build_pu("python")
    supported_pu, reasons_pu = check_classic_cpp_support(sim_pu_py)
    assert supported_pu is False
    assert reasons_pu

    with pytest.raises(NotImplementedError):
        _build_pu("cpp").run(n_steps=10)

    sim_pu_auto = _build_pu("auto")
    [(_, y_pu_py)] = sim_pu_py.run(n_steps=10)
    [(_, y_pu_auto)] = sim_pu_auto.run(n_steps=10)
    assert sim_pu_auto.last_run_diagnostics["executor"] == "python"
    assert sim_pu_auto.last_run_diagnostics["fallback_reason"]
    np.testing.assert_array_equal(y_pu_auto, y_pu_py)


def test_epileptor_codim3_all_cardano_branches_n1_n2_n3():
    """Verify EpileptorCodim3 & EpileptorCodim3SlowMod match Python across N=1,2,3 (disc>0)."""
    dt = 0.05
    n_steps = 15
    conn_probe = make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    for branch_n in (1, 2, 3):
        # EpileptorCodim3 with negative mu2 so disc = mu1^2/4 - mu2^3/27 > 0.
        m_c3 = models.EpileptorCodim3(
            N=np.array([branch_n]),
            mu2_start=np.array([-0.05]),
            mu2_stop=np.array([-0.05]),
            variables_of_interest=("x", "y", "z"),
        )
        m_c3.configure()
        ic_c3 = _deterministic_ic_for_model(m_c3, n_nodes=3, horizon=horizon, seed=700 + branch_n)

        def _build_c3(backend: str, _n=branch_n, _ic=ic_c3):
            return ClassicSimulator(
                connectivity=make_connectivity(dt=dt),
                model=models.EpileptorCodim3(
                    N=np.array([_n]),
                    mu2_start=np.array([-0.05]),
                    mu2_stop=np.array([-0.05]),
                    variables_of_interest=("x", "y", "z"),
                ),
                coupling=coupling.Linear(a=np.array([0.02]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                initial_conditions=_ic.copy(),
                monitors=[monitors.Raw()],
                simulation_length=n_steps * dt,
                backend=backend,
            ).configure()

        [(t_py, y_py)] = _build_c3("python").run(n_steps=n_steps)
        sim_cpp = _build_c3("cpp")
        [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps)
        assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
        np.testing.assert_array_equal(t_cpp, t_py)
        np.testing.assert_allclose(
            y_cpp, y_py, rtol=2e-3, atol=1e-3, err_msg=f"EpileptorCodim3 N={branch_n}"
        )

        # EpileptorCodim3SlowMod (mu2_Bend = -0.02792 -> disc > 0).
        m_sm = models.EpileptorCodim3SlowMod(
            N=np.array([branch_n]),
            mu2_Bend=np.array([-0.02792]),
            variables_of_interest=("x", "y", "z"),
        )
        m_sm.configure()
        ic_sm = _deterministic_ic_for_model(m_sm, n_nodes=3, horizon=horizon, seed=750 + branch_n)

        def _build_sm(backend: str, _n=branch_n, _ic=ic_sm):
            return ClassicSimulator(
                connectivity=make_connectivity(dt=dt),
                model=models.EpileptorCodim3SlowMod(
                    N=np.array([_n]),
                    mu2_Bend=np.array([-0.02792]),
                    variables_of_interest=("x", "y", "z"),
                ),
                coupling=coupling.Linear(a=np.array([0.02]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                initial_conditions=_ic.copy(),
                monitors=[monitors.Raw()],
                simulation_length=n_steps * dt,
                backend=backend,
            ).configure()

        [(t_sm_py, y_sm_py)] = _build_sm("python").run(n_steps=n_steps)
        sim_sm_cpp = _build_sm("cpp")
        [(t_sm_cpp, y_sm_cpp)] = sim_sm_cpp.run(n_steps=n_steps)
        assert sim_sm_cpp.last_run_diagnostics["executor"] == "cpp"
        np.testing.assert_array_equal(t_sm_cpp, t_sm_py)
        np.testing.assert_allclose(
            y_sm_cpp,
            y_sm_py,
            rtol=2e-3,
            atol=1e-3,
            err_msg=f"EpileptorCodim3SlowMod N={branch_n}",
        )


def test_reduced_set_dynamic_n_modes_1_2_3_5():
    """Verify ReducedSetFitzHughNagumo & ReducedSetHindmarshRose for n_modes in {1,2,3,5}."""
    dt = 0.01
    n_steps = 12
    conn_probe = make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    for cls in (models.ReducedSetFitzHughNagumo, models.ReducedSetHindmarshRose):
        for n_modes in (1, 2, 3, 5):
            m_probe = cls()
            m_probe.number_of_modes = n_modes
            m_probe.configure()
            ic = _deterministic_ic_for_model(
                m_probe, n_nodes=3, horizon=horizon, seed=800 + n_modes
            )

            def _build(backend: str, _cls=cls, _nm=n_modes, _ic=ic):
                m = _cls()
                m.number_of_modes = _nm
                return ClassicSimulator(
                    connectivity=make_connectivity(dt=dt),
                    model=m,
                    coupling=coupling.Linear(a=np.array([0.02]), b=np.array([0.0])),
                    integrator=integrators.HeunDeterministic(dt=dt),
                    initial_conditions=_ic.copy(),
                    monitors=[monitors.Raw()],
                    simulation_length=n_steps * dt,
                    backend=backend,
                ).configure()

            [(t_py, y_py)] = _build("python").run(n_steps=n_steps)
            sim_cpp = _build("cpp")
            [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps)
            assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
            assert y_cpp.shape[-1] == n_modes
            np.testing.assert_array_equal(t_cpp, t_py)
            np.testing.assert_allclose(
                y_cpp,
                y_py,
                rtol=2e-3,
                atol=1e-4,
                err_msg=f"{cls.__name__} n_modes={n_modes}",
            )

    # ir.compile_network must reject empty derived_data when n_modes == 5.
    fhn_info = ir.find_model_by_name("ReducedSetFitzHughNagumo")
    assert fhn_info is not None
    sn = ir.SubnetSpec(
        name="fhn5",
        model_name="ReducedSetFitzHughNagumo",
        n_nodes=2,
        n_modes=5,
        dt=0.05,
        params=np.ones(int(fhn_info.n_parm), dtype=np.float32),
        derived_data=np.zeros(0, dtype=np.float32),
    )
    ns = ir.NetworkSpec(subnets=[sn], projections=[])
    with pytest.raises(ValueError):
        ir.compile_network(ns)


def test_hopfield_dynamic_classic_simulator_and_mixed_rejection():
    """Verify Hopfield(dynamic=1) runs on C++ and mixed spatialized dynamic falls back."""
    dt = 0.05
    n_steps = 15
    conn_probe = make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    ic = np.zeros((horizon, 2, 3, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = np.array([0.3, -0.4, 0.5]) + 0.01 * t
        ic[t, 1, :, 0] = np.array([0.1, 0.2, -0.1]) - 0.01 * t

    def _build_dyn(backend: str, dyn_arr: np.ndarray):
        return ClassicSimulator(
            connectivity=make_connectivity(dt=dt),
            model=models.Hopfield(
                dynamic=dyn_arr.copy(),
                variables_of_interest=("x", "theta"),
            ),
            coupling=coupling.PreSigmoidal(dynamic=True),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic.copy(),
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    # Uniform Hopfield(dynamic=1) executes on C++ and matches Python.
    sim_py = _build_dyn("python", np.array([1]))
    sim_cpp = _build_dyn("cpp", np.array([1]))
    [(t_py, y_py)] = sim_py.run(n_steps=n_steps)
    [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps)
    assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
    np.testing.assert_array_equal(t_cpp, t_py)
    np.testing.assert_allclose(y_cpp, y_py, rtol=1e-3, atol=1e-4)

    # Mixed spatialized Hopfield(dynamic=[0, 1, 0]) rejected under ClassicCompat.
    sim_mix_py = _build_dyn("python", np.array([0, 1, 0]))
    ok, reasons = check_classic_cpp_support(sim_mix_py)
    assert ok is False and reasons

    with pytest.raises(NotImplementedError):
        _build_dyn("cpp", np.array([0, 1, 0])).run(n_steps=n_steps)

    sim_mix_auto = _build_dyn("auto", np.array([0, 1, 0]))
    [(t_m_py, y_m_py)] = sim_mix_py.run(n_steps=n_steps)
    [(t_m_auto, y_m_auto)] = sim_mix_auto.run(n_steps=n_steps)
    assert sim_mix_auto.last_run_diagnostics["executor"] == "python"
    assert sim_mix_auto.last_run_diagnostics["fallback_reason"]
    np.testing.assert_array_equal(t_m_auto, t_m_py)
    np.testing.assert_array_equal(y_m_auto, y_m_py)


def test_zerlaut_10_node_connectome_parity():
    """Verify ZerlautAdaptationFirstOrder & SecondOrder run cleanly when n_nodes == 10."""
    dt = 0.2
    n_steps = 15
    rng = np.random.RandomState(1414)
    w10 = rng.uniform(0.0, 0.3, size=(10, 10))
    np.fill_diagonal(w10, 0.0)
    d10 = rng.randint(1, 4, size=(10, 10)).astype(np.float64)
    np.fill_diagonal(d10, 0.0)

    conn_probe = make_connectivity(weights=w10, delay_steps=d10, dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    for idx, cls in enumerate(
        (models.ZerlautAdaptationFirstOrder, models.ZerlautAdaptationSecondOrder)
    ):
        m_probe = cls()
        m_probe.configure()
        ic = _deterministic_ic_for_model(m_probe, n_nodes=10, horizon=horizon, seed=1420 + idx)

        def _build(backend: str, _cls=cls, _ic=ic):
            return ClassicSimulator(
                connectivity=make_connectivity(weights=w10, delay_steps=d10, dt=dt),
                model=_cls(),
                coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt),
                initial_conditions=_ic.copy(),
                monitors=[monitors.Raw()],
                simulation_length=n_steps * dt,
                backend=backend,
            ).configure()

        [(t_py, y_py)] = _build("python").run(n_steps=n_steps)
        sim_cpp = _build("cpp")
        [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps)
        assert sim_cpp.last_run_diagnostics["executor"] == "cpp"
        assert y_cpp.shape[2] == 10
        np.testing.assert_array_equal(t_cpp, t_py)
        np.testing.assert_allclose(
            y_cpp, y_py, rtol=2e-3, atol=1e-4, err_msg=cls.__name__
        )


def test_long_run_10s_oscillatory_regime_invariants():
    """Run 10 s (20,000 steps) on oscillatory Generic2dOscillator & Kuramoto and check invariants."""
    dt = 0.5
    sim_len = 10000.0  # 20,000 steps
    mon_period = 5.0   # 2,000 samples @ fs = 200 Hz
    fs_hz = 1000.0 / mon_period
    transient_samples = 400  # drop first 2.0 s

    def _dominant_freq_hz(sig_1d: np.ndarray) -> float:
        x = sig_1d - np.mean(sig_1d)
        spec = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(x.size, d=1.0 / fs_hz)
        spec[0] = 0.0  # exclude DC
        return float(freqs[int(np.argmax(spec))])

    conn_probe = make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    # Generic2dOscillator in limit-cycle oscillatory regime (Table 1: a=2.0, b=-10.0, d=0.02).
    ic_g2d = np.zeros((horizon, 2, 3, 1), dtype=np.float64)
    ic_g2d[:, 0, :, 0] = np.array([0.2, -0.5, 0.8])
    ic_g2d[:, 1, :, 0] = np.array([-0.1, 0.3, -0.2])

    def _build_g2d(backend: str):
        return ClassicSimulator(
            connectivity=make_connectivity(dt=dt),
            model=models.Generic2dOscillator(
                a=np.array([2.0]),
                b=np.array([-10.0]),
                c=np.array([0.0]),
                d=np.array([0.02]),
                I=np.array([0.0]),
                variables_of_interest=("V",),
            ),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_g2d.copy(),
            monitors=[monitors.TemporalAverage(period=mon_period)],
            simulation_length=sim_len,
            backend=backend,
        ).configure()

    [(_, y_g2d_py)] = _build_g2d("python").run()
    sim_g2d_cpp = _build_g2d("cpp")
    [(_, y_g2d_cpp)] = sim_g2d_cpp.run()
    assert sim_g2d_cpp.last_run_diagnostics["executor"] == "cpp"

    seg_py = y_g2d_py[transient_samples:, 0, :, 0]
    seg_cpp = y_g2d_cpp[transient_samples:, 0, :, 0]
    np.testing.assert_allclose(seg_cpp.mean(axis=0), seg_py.mean(axis=0), atol=0.05)
    np.testing.assert_allclose(
        seg_cpp.std(axis=0), seg_py.std(axis=0), rtol=0.05, atol=0.05
    )
    assert np.all(seg_cpp.std(axis=0) > 0.2), "Expected sustained limit-cycle oscillation"
    for node in range(3):
        f_py = _dominant_freq_hz(seg_py[:, node])
        f_cpp = _dominant_freq_hz(seg_cpp[:, node])
        assert f_py > 0.5 and abs(f_cpp - f_py) <= 0.5

    # Kuramoto phase-coupled network (10 Hz natural frequency: omega = 2*pi*0.01 rad/ms).
    ic_kur = np.zeros((horizon, 1, 3, 1), dtype=np.float64)
    ic_kur[:, 0, :, 0] = np.array([0.1, 1.5, 3.2])

    def _build_kur(backend: str):
        return ClassicSimulator(
            connectivity=make_connectivity(dt=dt),
            model=models.Kuramoto(omega=np.array([2.0 * np.pi * 0.01])),
            coupling=coupling.Kuramoto(a=np.array([0.05])),
            integrator=integrators.HeunDeterministic(dt=dt),
            initial_conditions=ic_kur.copy(),
            monitors=[monitors.TemporalAverage(period=mon_period)],
            simulation_length=sim_len,
            backend=backend,
        ).configure()

    [(_, y_kur_py)] = _build_kur("python").run()
    sim_kur_cpp = _build_kur("cpp")
    [(_, y_kur_cpp)] = sim_kur_cpp.run()
    assert sim_kur_cpp.last_run_diagnostics["executor"] == "cpp"

    sin_py = np.sin(y_kur_py[transient_samples:, 0, :, 0])
    sin_cpp = np.sin(y_kur_cpp[transient_samples:, 0, :, 0])
    np.testing.assert_allclose(sin_cpp.mean(axis=0), sin_py.mean(axis=0), atol=0.05)
    np.testing.assert_allclose(
        sin_cpp.std(axis=0), sin_py.std(axis=0), rtol=0.05, atol=0.05
    )
    for node in range(3):
        f_py = _dominant_freq_hz(sin_py[:, node])
        f_cpp = _dominant_freq_hz(sin_cpp[:, node])
        assert abs(f_py - 10.0) < 1.0
        assert abs(f_cpp - f_py) <= 0.5


def test_heun_clamps_scalar_nsig_second_cvar_stim_and_non_identity_mode_map():
    """Verify Heun clamps, scalar nsig vs stvar, mosaic Stim slot-1, and 3-mode non-identity mode_map."""
    dt = 0.05
    n_steps = 15
    conn_probe = make_connectivity(dt=dt)
    conn_probe.set_idelays(dt)
    horizon = int(conn_probe.horizon)

    # HeunDeterministic with clamped_state_variable_indices / clamped_state_variable_values.
    clamp_vals = np.array([[[0.25], [-0.5], [0.75]]], dtype=np.float64)
    ic_clamp = np.zeros((horizon, 2, 3, 1), dtype=np.float64)
    ic_clamp[:, 0, :, 0] = np.array([0.4, -0.3, 0.2])
    ic_clamp[:, 1, :, 0] = np.array([0.25, -0.5, 0.75])

    def _build_clamp(backend: str):
        return ClassicSimulator(
            connectivity=make_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunDeterministic(
                dt=dt,
                clamped_state_variable_indices=np.array([1]),
                clamped_state_variable_values=clamp_vals.copy(),
            ),
            initial_conditions=ic_clamp.copy(),
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    [(t_cl_py, y_cl_py)] = _build_clamp("python").run(n_steps=n_steps)
    sim_cl_cpp = _build_clamp("cpp")
    [(t_cl_cpp, y_cl_cpp)] = sim_cl_cpp.run(n_steps=n_steps)
    assert sim_cl_cpp.last_run_diagnostics["executor"] == "cpp"
    # State variable W (index 1) must stay clamped at clamp_vals on every step.
    np.testing.assert_allclose(
        y_cl_cpp[:, 1, :, :],
        np.broadcast_to(clamp_vals[0], y_cl_cpp[:, 1, :, :].shape),
        atol=1e-6,
    )
    np.testing.assert_array_equal(t_cl_cpp, t_cl_py)
    np.testing.assert_allclose(y_cl_cpp, y_cl_py, rtol=1e-4, atol=1e-5)

    # Scalar nsig broadcast independence from model.stvar (applies to ALL state variables).
    def _build_scalar_noise(backend: str):
        return ClassicSimulator(
            connectivity=make_connectivity(dt=dt),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.05]), b=np.array([0.0])),
            integrator=integrators.HeunStochastic(
                dt=dt,
                noise=noise.Additive(nsig=np.array([0.05]), noise_seed=555),
            ),
            initial_conditions=ic_clamp.copy(),
            monitors=[monitors.Raw()],
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    sim_ns_py = _build_scalar_noise("python")
    sim_ns_cpp = _build_scalar_noise("cpp")
    assert list(np.atleast_1d(sim_ns_py.model.stvar)) == [0]  # only V is in stvar
    [(t_ns_py, y_ns_py)] = sim_ns_py.run(n_steps=n_steps)
    [(t_ns_cpp, y_ns_cpp)] = sim_ns_cpp.run(n_steps=n_steps)
    assert sim_ns_cpp.last_run_diagnostics["executor"] == "cpp"
    np.testing.assert_array_equal(t_ns_cpp, t_ns_py)
    np.testing.assert_allclose(y_ns_cpp, y_ns_py, rtol=3e-4, atol=2e-5)

    # Mosaic Stim(target_cvar=np.array([1])) second coupling-slot injection parity.
    w2 = np.array([[0.0, 0.2], [0.3, 0.0]], dtype=np.float64)
    conn2 = make_connectivity(weights=w2, delay_steps=np.array([[0.0, 1.0], [1.0, 0.0]]), dt=dt)
    x0_mpr = np.array([[[0.5], [0.8]], [[-1.5], [-1.2]]], dtype=np.float64)

    def _build_mpr_stim(with_stim: bool) -> NetworkSet:
        m = models.MontbrioPazoRoxin(
            cr=np.array([1.0]),
            cv=np.array([1.0]),
            variables_of_interest=("r", "V"),
        )
        sn = Subnetwork(
            name="mpr",
            model=m,
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=2,
            projections=[],
        ).configure()
        if with_stim:
            pat = patterns.StimuliRegion(
                connectivity=conn2,
                temporal=equations.Sinusoid(parameters={"amp": 2.0, "frequency": 0.2}),
                weight=np.array([1.0, -0.5]),
            )
            st = Stim(
                stimulus=pat,
                target=sn,
                target_cvar=np.array([1], dtype=int),
                projection_scale=1.0,
            )
            st.configure(simulation_length=n_steps * dt)
            sn.stimuli = [st]
        return NetworkSet(subnets=[sn], projections=[]).configure()

    [(t_s1_py, y_s1_py)] = _run_mosaic_sim(
        _build_mpr_stim(True), [monitors.Raw()], n_steps * dt, "python", [x0_mpr.copy()]
    )

    [(t_s1_cpp, y_s1_cpp)] = _run_mosaic_sim(
        _build_mpr_stim(True), [monitors.Raw()], n_steps * dt, "cpp", [x0_mpr.copy()]
    )

    [(_, y_s1_nostim)] = _run_mosaic_sim(
        _build_mpr_stim(False), [monitors.Raw()], n_steps * dt, "cpp", [x0_mpr.copy()]
    )

    np.testing.assert_allclose(t_s1_cpp, t_s1_py, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(y_s1_cpp, y_s1_py, rtol=2e-3, atol=1e-4)
    assert float(np.max(np.abs(y_s1_cpp - y_s1_nostim))) > 1e-3

    # 3-mode ReducedSetFitzHughNagumo across InterProjection with non-identity 3x3 mode_map.
    non_id_map = np.array([[1, 0, 2], [0, 1, 0], [3, 0, 1]], dtype=np.int_)
    id_map = np.eye(3, dtype=np.int_)
    l2 = np.array([[0.0, 0.1], [0.1, 0.0]], dtype=np.float64)

    m_probe = models.ReducedSetFitzHughNagumo()
    m_probe.configure()
    x0_src = _deterministic_ic_for_model(m_probe, n_nodes=2, horizon=1, seed=1601)[0]
    x0_tgt = _deterministic_ic_for_model(m_probe, n_nodes=2, horizon=1, seed=1602)[0]

    def _build_fhn_inter(mode_map_mat: np.ndarray) -> NetworkSet:
        sn_src = Subnetwork(
            name="src",
            model=models.ReducedSetFitzHughNagumo(),
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=2,
            projections=[],
        ).configure()
        sn_tgt = Subnetwork(
            name="tgt",
            model=models.ReducedSetFitzHughNagumo(),
            scheme=integrators.HeunDeterministic(dt=dt),
            nnodes=2,
            projections=[],
        ).configure()
        inter = InterProjection(
            source=sn_src,
            target=sn_tgt,
            weights=sp.csr_matrix(w2),
            lengths=sp.csr_matrix(l2),
            cv=1.0,
            dt=dt,
            scale=1.0,
            source_cvar=np.array([0], dtype=int),
            target_cvar=np.array([0], dtype=int),
            cfun=mosaic_coupling.Linear(a=np.array([0.2]), b=np.array([0.0])),
            mode_map=mode_map_mat.copy(),
        )
        return NetworkSet(subnets=[sn_src, sn_tgt], projections=[inter]).configure()

    [(t_mm_py, y_mm_py)] = _run_mosaic_sim(
        _build_fhn_inter(non_id_map),
        [monitors.Raw()],
        n_steps * dt,
        "python",
        [x0_src.copy(), x0_tgt.copy()],
    )

    [(t_mm_cpp, y_mm_cpp)] = _run_mosaic_sim(
        _build_fhn_inter(non_id_map),
        [monitors.Raw()],
        n_steps * dt,
        "cpp",
        [x0_src.copy(), x0_tgt.copy()],
    )

    [(_, y_mm_id)] = _run_mosaic_sim(
        _build_fhn_inter(id_map),
        [monitors.Raw()],
        n_steps * dt,
        "cpp",
        [x0_src.copy(), x0_tgt.copy()],
    )

    np.testing.assert_allclose(t_mm_cpp, t_mm_py, rtol=1e-6, atol=1e-6)
    # Python NetworkSet.observe places src VOIs in [:2, :2, 0] and tgt VOIs in [2:4, 2:4, 0];
    # C++ gathers both 2-VOI subnets into (T, 2, 4, 1) with summed modes.
    np.testing.assert_allclose(y_mm_cpp[:, :, :2, 0], y_mm_py[:, :2, :2, 0], rtol=3e-3, atol=1e-3)
    np.testing.assert_allclose(y_mm_cpp[:, :, 2:, 0], y_mm_py[:, 2:4, 2:4, 0], rtol=3e-3, atol=1e-3)
    assert float(np.max(np.abs(y_mm_cpp - y_mm_id))) > 1e-4


def test_stiff_models_surface_models_equations_and_extreme_order_stats():
    """Verify multi-second stiff models, 4 non-LC surface models, equations & extreme order_stats."""
    # Multi-second (2.5 s) regime invariants on 7 stiff / precision-island models.
    w2 = np.array([[0.0, 0.35], [0.25, 0.0]], dtype=np.float64)
    d2 = np.array([[0.0, 1.0], [2.0, 0.0]], dtype=np.float64)
    sim_len_ms = 2500.0
    mon_period_ms = 5.0  # 500 samples @ fs = 200 Hz
    fs_hz = 1000.0 / mon_period_ms
    drop_n = 100  # drop initial 0.5 s transient

    stiff_specs = [
        ("KIonEx", lambda: models.KIonEx(), 0.1, 0.01),
        ("ZerlautAdaptationFirstOrder", lambda: models.ZerlautAdaptationFirstOrder(), 0.5, 0.05),
        ("ZerlautAdaptationSecondOrder", lambda: models.ZerlautAdaptationSecondOrder(), 0.5, 0.05),
        (
            "CerebellarMF",
            lambda: models.CerebellarMF(
                external_input_ex_ex=np.array([0.05]),
                use_legacy_goc_e_e=np.array([False]),
            ),
            0.5,
            1e-4,
        ),
        ("JansenRit", lambda: models.JansenRit(), 0.5, 0.05),
        ("ReducedWongWangExcInh", lambda: models.ReducedWongWangExcInh(), 0.5, 0.05),
        ("Epileptor", lambda: models.Epileptor(), 0.05, 0.05),
    ]

    for idx, (mname, mfactory, dt_m, coup_a) in enumerate(stiff_specs):
        conn_p = make_connectivity(weights=w2, delay_steps=d2, dt=dt_m)
        conn_p.set_idelays(dt_m)
        horizon = int(conn_p.horizon)
        m_probe = mfactory()
        m_probe.configure()
        ic_m = _make_interior_ic(m_probe, n_nodes=2, horizon=horizon, seed=1200 + idx)
        sv_lo, sv_hi = _extract_sv_bounds(m_probe, int(m_probe.nvar))

        def _build_stiff(backend_name: str, _mf=mfactory, _dt=dt_m, _ca=coup_a, _ic=ic_m):
            return ClassicSimulator(
                connectivity=make_connectivity(weights=w2, delay_steps=d2, dt=_dt),
                model=_mf(),
                coupling=coupling.Linear(a=np.array([_ca]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=_dt),
                initial_conditions=_ic.copy(),
                monitors=[monitors.TemporalAverage(period=mon_period_ms)],
                simulation_length=sim_len_ms,
                backend=backend_name,
            ).configure()

        sim_py = _build_stiff("python")
        sim_cpp = _build_stiff("cpp")
        [(_, y_py)] = sim_py.run()
        [(_, y_cpp)] = sim_cpp.run()

        assert sim_cpp.last_run_diagnostics["executor"] == "cpp", mname
        assert np.all(np.isfinite(y_py)), f"{mname}: Python non-finite"
        assert np.all(np.isfinite(y_cpp)), f"{mname}: C++ non-finite"
        assert np.all(np.isfinite(sim_cpp.current_state)), f"{mname}: final state non-finite"

        # State-variable boundaries respected on final state.
        if sv_lo is not None:
            for si in range(int(m_probe.nvar)):
                if np.isfinite(sv_lo[si]):
                    assert np.all(sim_cpp.current_state[si] >= sv_lo[si] - 1e-5), mname
        if sv_hi is not None:
            for si in range(int(m_probe.nvar)):
                if np.isfinite(sv_hi[si]):
                    assert np.all(sim_cpp.current_state[si] <= sv_hi[si] + 1e-5), mname

        seg_py = y_py[drop_n:, 0, :, 0]
        seg_cpp = y_cpp[drop_n:, 0, :, 0]
        scale = max(1.0, float(np.max(np.abs(seg_py))))
        np.testing.assert_allclose(
            seg_cpp.mean(axis=0),
            seg_py.mean(axis=0),
            rtol=0.05,
            atol=0.05 * scale,
            err_msg=f"{mname}: mean mismatch",
        )
        np.testing.assert_allclose(
            seg_cpp.std(axis=0),
            seg_py.std(axis=0),
            rtol=0.10,
            atol=0.05 * scale,
            err_msg=f"{mname}: std mismatch",
        )

        # Welch spectral stats parity (and peak frequency parity when oscillatory).
        st_py = np.asarray(
            cpp_features.compute_feature(seg_py, "spectrum_stats", fs=fs_hz),
            dtype=np.float64,
        )
        st_cpp = np.asarray(
            cpp_features.compute_feature(seg_cpp, "spectrum_stats", fs=fs_hz),
            dtype=np.float64,
        )
        assert np.all(np.isfinite(st_cpp)), f"{mname}: non-finite spectrum_stats"
        for node_i in range(2):
            if float(seg_py[:, node_i].std()) > 1e-3 and float(st_py[1, node_i]) > 1e-6:
                f_py = float(st_py[0, node_i])
                f_cpp = float(st_cpp[0, node_i])
                assert abs(f_cpp - f_py) <= max(2.0, 0.15 * f_py), (
                    f"{mname} node {node_i}: Welch peak {f_cpp} Hz vs {f_py} Hz"
                )

    # Missing 4 non-LC cortical surface models parity vs Python.
    dt_s = 0.05
    n_steps_s = 10
    conn_sp = make_connectivity(dt=dt_s)
    conn_sp.set_idelays(dt_s)
    horizon_s = int(conn_sp.horizon)
    surface_factories = [
        ("EpileptorCodim3", lambda: models.EpileptorCodim3()),
        ("EpileptorCodim3SlowMod", lambda: models.EpileptorCodim3SlowMod()),
        ("GastSchmidtKnosche_SD", lambda: models.GastSchmidtKnosche_SD()),
        ("GastSchmidtKnosche_SF", lambda: models.GastSchmidtKnosche_SF()),
    ]
    for idx, (sname, sfactory) in enumerate(surface_factories):
        m_p = sfactory()
        m_p.configure()
        ic_s = _make_interior_ic(m_p, n_nodes=6, horizon=horizon_s, seed=1300 + idx)

        def _build_surf_sim(backend_name: str, _sf=sfactory, _ic=ic_s):
            conn = make_connectivity(dt=dt_s)
            ctx = make_synthetic_cortex(conn, coupling_strength=0.5)
            return ClassicSimulator(
                connectivity=conn,
                surface=ctx,
                model=_sf(),
                coupling=coupling.Linear(a=np.array([0.01]), b=np.array([0.0])),
                integrator=integrators.HeunDeterministic(dt=dt_s),
                initial_conditions=_ic.copy(),
                monitors=[monitors.Raw()],
                simulation_length=n_steps_s * dt_s,
                backend=backend_name,
            ).configure()

        [(t_py, y_py)] = _build_surf_sim("python").run(n_steps=n_steps_s)
        sim_cpp = _build_surf_sim("cpp")
        [(t_cpp, y_cpp)] = sim_cpp.run(n_steps=n_steps_s)
        assert sim_cpp.last_run_diagnostics["executor"] == "cpp", sname
        np.testing.assert_array_equal(t_cpp, t_py)
        np.testing.assert_allclose(y_cpp, y_py, rtol=2e-3, atol=1e-4, err_msg=sname)

    # MixtureOfGammas(a=200) + FirstOrderVolterra all 3 discriminant branches + x < 0 guard.
    def _eval_cpp_equation(eq_spec: ir.EquationSpec, x_val: float) -> float:
        st = ir.StimSpec(
            target=ir.StimTarget.StateDerivative,
            target_indices=[0],
            spatial_weights=np.array([1.0], dtype=np.float32),
            use_analytic_temporal=True,
            temporal_eq=eq_spec,
            stim_dt=1.0,
            stim_t0=float(x_val),
        )
        sn = ir.SubnetSpec(
            name="eq_probe",
            model_name="Linear",
            n_nodes=1,
            n_modes=1,
            dt=1.0,
            integrator=ir.IntegratorKind.Euler,
            params=np.array([0.0], dtype=np.float32),
            stimuli=[st],
        )
        net = ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))
        plan = ir.plan_monitors(
            net, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Global)]
        )
        runner = ir.IrRunner(net, plan)
        runner.set_initial_state(0, np.zeros((1, 1, 1), dtype=np.float32))
        [(_, y)] = runner.run(1)
        return float(y[0, 0, 0, 0])

    # MixtureOfGammas with large a1=200, a2=210 (finite via lgamma, no tgamma overflow).
    eq_mg = ir.EquationSpec(
        kind=ir.EquationKind.MixtureOfGammas,
        params=[200.0, 210.0, 1.0, 0.4, 0.0, 0.0, 0.0, 0.0],
    )
    val_mg = _eval_cpp_equation(eq_mg, 200.0)
    ref_mg = math.exp(199.0 * math.log(200.0) - 200.0 - math.lgamma(200.0)) - 0.4 * math.exp(
        209.0 * math.log(200.0) - 200.0 - math.lgamma(210.0)
    )
    assert math.isfinite(val_mg) and val_mg > 0.0
    assert abs(val_mg - ref_mg) <= 1e-5

    # FirstOrderVolterra: disc > 0, disc == 0, disc < 0, and x < 0 guard.
    eq_fov_pos = ir.EquationSpec(
        kind=ir.EquationKind.FirstOrderVolterra,
        params=[0.8, 0.4, 5.6, 0.02, 0.0, 0.0, 0.0, 0.0],
    )
    disc_pos = 1.0 / 0.4 - 1.0 / (4.0 * 0.8 * 0.8)
    omega_pos = math.sqrt(disc_pos)
    ref_pos = (1.0 / 3.0) * math.exp(-0.5 / 0.8) * (math.sin(omega_pos) / omega_pos)
    assert abs(_eval_cpp_equation(eq_fov_pos, 1.0) - ref_pos) <= 1e-5
    assert _eval_cpp_equation(eq_fov_pos, -1.5) == 0.0

    eq_fov_zero = ir.EquationSpec(
        kind=ir.EquationKind.FirstOrderVolterra,
        params=[1.0, 4.0, 5.6, 0.02, 0.0, 0.0, 0.0, 0.0],
    )
    ref_zero = (1.0 / 3.0) * math.exp(-1.0) * 2.0
    assert abs(_eval_cpp_equation(eq_fov_zero, 2.0) - ref_zero) <= 1e-5

    eq_fov_neg = ir.EquationSpec(
        kind=ir.EquationKind.FirstOrderVolterra,
        params=[0.5, 2.0, 5.6, 0.02, 0.0, 0.0, 0.0, 0.0],
    )
    beta_neg = math.sqrt(0.5)
    ref_neg = (1.0 / (6.0 * beta_neg)) * (
        math.exp((beta_neg - 1.0) * 2.0) - math.exp((-beta_neg - 1.0) * 2.0)
    )
    assert abs(_eval_cpp_equation(eq_fov_neg, 2.0) - ref_neg) <= 1e-5

    # compute_order_stats on [-1e308, 1e308] alongside normal [1, 2, 3, 4] series.
    ts_extreme = np.array(
        [
            [-1e308, 1.0],
            [1e308, 2.0],
            [-1e308, 3.0],
            [1e308, 4.0],
        ],
        dtype=np.float64,
    )
    ord_dict = dict(
        cpp_features.compute_features(
            ts_extreme, ["median", "mad", "median_abs_dev", "iqr", "entropy"]
        )
    )
    assert np.isfinite(ord_dict["entropy"][0])
    assert ord_dict["median"][1] == pytest.approx(2.5, abs=1e-12)
    assert ord_dict["mad"][1] == pytest.approx(1.0, abs=1e-12)
    assert ord_dict["median_abs_dev"][1] == pytest.approx(1.0, abs=1e-12)
    assert ord_dict["iqr"][1] == pytest.approx(1.5, abs=1e-12)
    assert np.isfinite(ord_dict["entropy"][1]) and ord_dict["entropy"][1] > 0.0


def test_hopfield_negative_dynamic_and_post_configure_mutation():
    dt = 0.05
    conn = _make_conn(n=3, dt=dt)
    m0 = models.Hopfield(dynamic=np.array([-1]))
    m0.configure()
    ic = _make_ic(m0, 3, int(conn.horizon), seed=204)

    # Hopfield(dynamic=[-1]) uses _numpy_dfun_dynamic (bool(-1) == True in Python)
    sim_py = _make_classic_sim(
        conn=_make_conn(n=3, dt=dt),
        model=models.Hopfield(dynamic=np.array([-1])),
        ic=ic.copy(),
        backend="python",
        dt=dt,
    )
    sim_auto = _make_classic_sim(
        conn=_make_conn(n=3, dt=dt),
        model=models.Hopfield(dynamic=np.array([-1])),
        ic=ic.copy(),
        backend="auto",
        dt=dt,
    )
    [(t_py, y_py)] = sim_py.run(n_steps=10)
    [(t_au, y_au)] = sim_auto.run(n_steps=10)
    np.testing.assert_allclose(y_au, y_py, rtol=1e-4, atol=1e-4)

    # Post-configure mutation of dynamic without re-configuring must be rejected on auto
    sim_mut = _make_classic_sim(
        conn=_make_conn(n=3, dt=dt),
        model=models.Hopfield(dynamic=np.array([0])),
        ic=ic.copy(),
        backend="auto",
        dt=dt,
    )
    sim_mut.model.dynamic = np.array([1])
    ok_mut, reasons_mut = ir_adapters.check_classic_cpp_support(sim_mut)
    assert ok_mut is False
    assert any("Hopfield" in r for r in reasons_mut), reasons_mut


def test_custom_kernel_larter_oob_and_local_coupling_rejection(tmp_path):
    # Compile a tiny valid 0-cvar / 4-parm custom model named "LarterBreakspear"
    from tvb.basic.neotraits.api import Final, List, NArray, Range
    from tvb.simulator.models.base import Model

    class FakeLB(Model):
        a = NArray(label="a", default=np.array([1.0]), domain=Range(lo=0.0, hi=10.0))
        b = NArray(label="b", default=np.array([1.0]), domain=Range(lo=0.0, hi=10.0))
        c = NArray(label="c", default=np.array([1.0]), domain=Range(lo=0.0, hi=10.0))
        d = NArray(label="d", default=np.array([1.0]), domain=Range(lo=0.0, hi=10.0))
        state_variable_range = Final(default={"x": np.array([-1.0, 1.0])})
        state_variables = ("x",)
        _nvar = 1
        cvar = np.array([], dtype=np.int32)
        coupling_terms = Final(default=[])
        state_variable_dfuns = Final(default={"x": "-a * x + b - c + d"})
        variables_of_interest = List(of=str, choices=("x",), default=("x",))
        parameter_names = List(of=str, default=["a", "b", "c", "d"])

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            return -self.a * state_variables + self.b - self.c + self.d

    m = FakeLB()
    m.configure()
    lib_path, ids, meta = dfungen.generate_lib(
        tmp_path, extra_models={"LarterBreakspear": m}, start_id=200, only_extra=True
    )
    mid = int(ids["LarterBreakspear"])
    sig = str(meta["LarterBreakspear"]["signature"])
    n_cvar_m = int(meta["LarterBreakspear"]["n_cvar"])

    # Custom kernel loads cleanly with exported metadata
    handle = ir.CustomDfunHandle.load(
        str(lib_path), "tvb_generic_dfun", "LarterBreakspear", mid, 1, n_cvar_m, 4, sig
    )
    sn = ir.SubnetSpec(
        name="lb", model_name="LarterBreakspear", model_id=mid,
        n_nodes=2, n_modes=1, dt=0.1, integrator=ir.IntegratorKind.Euler,
        params=np.ones(8, dtype=np.float32),
        voi_specs=[ir.VoiTerm(ir.VoiOp.Select, 0, 0)],
        custom_kernel=handle,
    )
    # Must compile cleanly without auto-populating LarterBreakspearQV (which would OOB-read parm 25..29)
    cnet = ir.compile_network(ir.NetworkSpec(subnets=[sn], projections=[]))
    plan = ir.plan_monitors(cnet, [ir.MonitorSpec(kind=ir.MonitorKind.Raw, scope=ir.MonitorScope.Local)])
    runner = ir.IrRunner(cnet, plan)
    runner.set_initial_state(0, np.ones((1, 2, 1), dtype=np.float32))
    [(t, y)] = runner.run(3)
    assert y.shape == (3, 1, 2, 1) and np.all(np.isfinite(y))

    # Attaching local_coupling to a custom kernel must be rejected
    sn_lc = ir.SubnetSpec(
        name="lb", model_name="LarterBreakspear", model_id=mid,
        n_nodes=2, n_modes=1, dt=0.1, integrator=ir.IntegratorKind.Euler,
        params=np.ones(8, dtype=np.float32),
        voi_specs=[ir.VoiTerm(ir.VoiOp.Select, 0, 0)],
        custom_kernel=handle,
    )
    lc_spec = ir.LocalCouplingSpec()
    lc_spec.weights = np.array([0.5], dtype=np.float32)
    lc_spec.indices = np.array([1], dtype=np.int32)
    lc_spec.indptr = np.array([0, 1, 1], dtype=np.int32)
    sn_lc.local_coupling = lc_spec
    with pytest.raises((ValueError, RuntimeError)):
        ir.compile_network(ir.NetworkSpec(subnets=[sn_lc], projections=[]))


_FORMER_NUMBA_MODEL_SPATIAL_PARAM = (
    ("Epileptor", "x0"),
    ("Epileptor2D", "x0"),
    ("EpileptorRestingState", "x0"),
    ("EpileptorCodim3", "dstar"),
    ("EpileptorCodim3SlowMod", "dstar"),
    ("JansenRit", "A"),
    ("KIonEx", "K_bath"),
    ("Generic2dOscillator", "a"),
    ("SupHopf", "omega"),
    ("WilsonCowan", "c_ee"),
    ("ReducedWongWang", "a"),
    ("ReducedWongWangExcInh", "a_e"),
    ("DecoBalancedExcInh", "a_e"),
    ("ZerlautAdaptationFirstOrder", "g_L"),
    ("ZerlautAdaptationSecondOrder", "g_L"),
)


def _deterministic_coupling(model, n_nodes: int) -> np.ndarray:
    """Build small positive float32-roundtripped coupling of shape (len(cvar), n_nodes, n_modes)."""
    name = type(model).__name__
    n_cvar = int(len(model.cvar))
    n_modes = int(getattr(model, "number_of_modes", 1))
    scale = 1e-4 if name == "CerebellarMF" else 0.05
    c = np.linspace(0.4, 1.2, n_cvar * n_nodes * n_modes, dtype=np.float64).reshape(
        (n_cvar, n_nodes, n_modes)
    )
    return (c * scale).astype(np.float32).astype(np.float64)


def test_numba_models_numpy_vs_numba_vs_cpp_dfun_parity(monkeypatch):
    """NumPy fallback, optional Numba kernels, and C++ eval_model_dfun agree on scalar and spatial params."""
    try:
        import numba  # noqa: F401
        has_numba = True
    except ImportError:
        has_numba = False

    n_nodes = 4
    lc = np.float64(np.float32(0.07))
    spread = np.linspace(-0.05, 0.05, n_nodes, dtype=np.float64)

    for model_name, spatial_attr in _FORMER_NUMBA_MODEL_SPATIAL_PARAM:
        for mode in ("scalar", "spatial"):
            model = _instantiate_model(model_name)
            if mode == "spatial":
                base = float(np.asarray(getattr(model, spatial_attr)).flat[0])
                vec = (base * (1.0 + spread)) if abs(base) > 1e-12 else (spread + 0.1)
                setattr(model, spatial_attr, vec.reshape(n_nodes, 1).astype(np.float32).astype(np.float64))
                model.configure()

            x0 = _make_interior_state(model, n_nodes=n_nodes)
            c0 = _deterministic_coupling(model, n_nodes=n_nodes)

            # 1. Pure-NumPy path with numba blocked in sys.modules
            with monkeypatch.context() as mp:
                mp.setitem(sys.modules, "numba", None)
                dx_no_numba = np.asarray(model.dfun(x0, c0, local_coupling=lc), dtype=np.float64)
            assert dx_no_numba.shape == x0.shape and np.all(np.isfinite(dx_no_numba)), (
                f"{model_name} ({mode}): dfun without numba produced non-finite output"
            )

            if hasattr(model, "_numpy_dfun"):
                dx_numpy = np.asarray(model._numpy_dfun(x0, c0, local_coupling=lc), dtype=np.float64)
                np.testing.assert_allclose(
                    dx_no_numba,
                    dx_numpy,
                    rtol=1e-12,
                    atol=1e-12,
                    err_msg=f"{model_name} ({mode}): blocked-numba dfun != _numpy_dfun",
                )
            else:
                dx_numpy = dx_no_numba

            # 2. Optional Numba path (when numba is available)
            if has_numba:
                dx_numba = np.asarray(model.dfun(x0, c0, local_coupling=lc), dtype=np.float64)
                np.testing.assert_allclose(
                    dx_numba,
                    dx_numpy,
                    rtol=1e-10,
                    atol=1e-12,
                    err_msg=f"{model_name} ({mode}): numba dfun != numpy dfun",
                )

            # 3. Single-call C++ eval_model_dfun (float32 kernel precision)
            dx_cpp = eval_model_dfun(model, x0, c0, local_coupling=lc)
            assert dx_cpp.dtype == np.float64 and dx_cpp.shape == x0.shape
            assert np.all(np.isfinite(dx_cpp))
            np.testing.assert_allclose(
                dx_cpp,
                dx_numpy,
                rtol=2e-3,
                atol=2e-4,
                err_msg=f"{model_name} ({mode}): cpp eval_model_dfun != numpy dfun",
            )

            # 4. KIonEx._numpy_dfun must also handle 2D (5, n_nodes) arrays cleanly (scalar + spatial)
            if model_name == "KIonEx":
                dx_k2d = np.asarray(
                    model._numpy_dfun(x0[:, :, 0], c0[:, :, 0], local_coupling=lc),
                    dtype=np.float64,
                )
                np.testing.assert_allclose(
                    dx_k2d,
                    dx_numpy[:, :, 0],
                    rtol=1e-12,
                    atol=1e-12,
                    err_msg=f"KIonEx ({mode}): 2D _numpy_dfun mismatch",
                )


def test_eval_model_dfun_all_30_models():
    """Verify public eval_model_dfun across all 30 stock models, CorticoThalamicMHSA, local coupling, Hopfield modes, and guards."""
    reg_models = ir.list_models()
    assert "CorticoThalamicMHSA" in {m.name for m in reg_models}
    stock_models = [m for m in reg_models if m.name != "CorticoThalamicMHSA"]
    assert len(stock_models) == 30

    n_nodes = 3
    for info in stock_models:
        model = _instantiate_model(info.name)
        x0 = _make_interior_state(model, n_nodes=n_nodes)
        c0 = _deterministic_coupling(model, n_nodes=n_nodes)

        dx_py = np.asarray(model.dfun(x0, c0, local_coupling=0.0), dtype=np.float64)
        dx_cpp = cpp_backend.eval_model_dfun(model, x0, c0, local_coupling=0.0)
        assert dx_cpp.dtype == np.float64
        assert dx_cpp.shape == x0.shape
        assert np.all(np.isfinite(dx_cpp)), f"{info.name}: eval_model_dfun returned non-finite output"
        np.testing.assert_allclose(
            dx_cpp,
            dx_py,
            rtol=2e-3,
            atol=2e-4,
            err_msg=f"{info.name}: eval_model_dfun parity mismatch",
        )

    # CorticoThalamicMHSA dynamic-size eval_model_dfun parity (continuous & discrete)
    rng_ct = np.random.default_rng(13)
    for tau_val in (5.0, 0.0):
        ct_m = models.CorticoThalamicMHSA(
            n_heads=2,
            d_k=4,
            d_v=4,
            d_model=8,
            tau=np.array([tau_val]),
            tau_y=np.array([tau_val]),
        )
        ct_m.configure()
        x_ct = rng_ct.uniform(-0.3, 0.3, size=(len(ct_m.state_variables), n_nodes, 1)).astype(np.float32).astype(np.float64)
        c_ct = rng_ct.uniform(-0.3, 0.3, size=(len(ct_m.cvar), n_nodes, 1)).astype(np.float32).astype(np.float64)
        dx_ct_py = np.asarray(ct_m.dfun(x_ct, c_ct, local_coupling=0.0), dtype=np.float64)
        dx_ct_cpp = cpp_backend.eval_model_dfun(ct_m, x_ct, c_ct, local_coupling=0.0)
        assert dx_ct_cpp.dtype == np.float64 and dx_ct_cpp.shape == x_ct.shape
        np.testing.assert_allclose(dx_ct_cpp, dx_ct_py, rtol=1e-4, atol=1e-5)

    # Non-zero local coupling across models with distinct local coupling channel mappings
    lc = float(np.float32(0.05))
    for lc_name in (
        "Epileptor",
        "JansenRit",
        "WilsonCowan",
        "KIonEx",
        "LarterBreakspear",
        "ZetterbergJansen",
        "EpileptorRestingState",
        "ZerlautAdaptationFirstOrder",
        "ReducedSetFitzHughNagumo",
    ):
        model = _instantiate_model(lc_name)
        x0 = _make_interior_state(model, n_nodes=n_nodes)
        c0 = _deterministic_coupling(model, n_nodes=n_nodes)
        dx_py = np.asarray(model.dfun(x0, c0, local_coupling=lc), dtype=np.float64)
        dx_cpp = eval_model_dfun(model, x0, c0, local_coupling=lc)
        np.testing.assert_allclose(
            dx_cpp,
            dx_py,
            rtol=2e-3,
            atol=2e-4,
            err_msg=f"{lc_name}: eval_model_dfun non-zero local_coupling mismatch",
        )

    # Hopfield static (1 cvar zero-padded -> 2) and dynamic (2 cvar)
    for dyn in (False, True):
        hop = models.Hopfield(dynamic=np.array([dyn]))
        hop.configure()
        x0 = _make_interior_state(hop, n_nodes=n_nodes)
        c0 = _deterministic_coupling(hop, n_nodes=n_nodes)
        dx_py = np.asarray(hop.dfun(x0, c0, local_coupling=0.0), dtype=np.float64)
        dx_cpp = eval_model_dfun(hop, x0, c0, local_coupling=0.0)
        np.testing.assert_allclose(dx_cpp, dx_py, rtol=2e-3, atol=2e-4)

    # Input validation guards
    ep = _instantiate_model("Epileptor")
    x_ok = _make_interior_state(ep, n_nodes=n_nodes)
    c_ok = _deterministic_coupling(ep, n_nodes=n_nodes)
    with pytest.raises(ValueError, match="3D"):
        eval_model_dfun(ep, x_ok[:, :, 0], c_ok)
    with pytest.raises(ValueError, match="state variables"):
        eval_model_dfun(ep, x_ok[:-1], c_ok)
    with pytest.raises(ValueError, match="coupling"):
        eval_model_dfun(ep, x_ok, np.zeros((len(ep.cvar) + 1, n_nodes, 1), dtype=np.float64))


def test_import_and_simulate_without_numba():
    """Verify TVB imports cleanly and runs default C++ + Python NumPy simulations without numba."""
    code = r"""
import importlib.abc
import sys
import numpy as np


class _BlockNumbaFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "numba" or fullname.startswith("numba."):
            raise ModuleNotFoundError("blocked numba for test")
        return None


sys.meta_path.insert(0, _BlockNumbaFinder())

from tvb.simulator import lab

assert "numba" not in sys.modules
assert not hasattr(lab.models.base, "ModelNumbaDfun")

conn = lab.connectivity.Connectivity.from_file()
conn.speed = np.array([4.0])
conn.configure()
n_reg = conn.number_of_regions

# 1. Default backend ("auto") -> executes on C++
sim_auto = lab.simulator.Simulator(
    model=lab.models.Epileptor(),
    connectivity=conn,
    coupling=lab.coupling.Linear(a=np.array([0.05])),
    integrator=lab.integrators.HeunDeterministic(dt=0.05),
    monitors=(lab.monitors.Raw(),),
    simulation_length=0.5,
).configure()
assert sim_auto.backend == "auto"
(t_auto, y_auto), = sim_auto.run()
assert sim_auto.last_run_diagnostics["executor"] == "cpp"
assert y_auto.shape[0] > 0 and np.all(np.isfinite(y_auto))

# 2. Explicit Python backend with KIonEx -> falls back cleanly to _numpy_dfun
sim_py = lab.simulator.Simulator(
    model=lab.models.KIonEx(),
    connectivity=conn,
    coupling=lab.coupling.Linear(a=np.array([0.01])),
    integrator=lab.integrators.HeunDeterministic(dt=0.05),
    monitors=(lab.monitors.Raw(),),
    simulation_length=0.5,
    backend="python",
    initial_conditions=np.broadcast_to(
        np.array([0.35, -58.0, 0.35, -3.5, -11.0]).reshape(1, 5, 1, 1),
        (1, 5, n_reg, 1),
    ).copy(),
).configure()
(t_py, y_py), = sim_py.run()
assert sim_py.last_run_diagnostics["executor"] == "python"
assert y_py.shape[0] > 0 and np.all(np.isfinite(y_py))
assert "numba" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
