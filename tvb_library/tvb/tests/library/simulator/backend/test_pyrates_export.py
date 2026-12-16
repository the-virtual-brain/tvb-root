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
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#

"""Tests for the opt-in TVB -> PyRates exporter (YAML/Python codegen & live parity)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import connectivity as tvb_conn
from tvb.datatypes import equations as eqs
from tvb.datatypes import patterns as tvb_pat
from tvb.simulator import coupling as classic_coupling
from tvb.simulator import integrators, models, monitors
from tvb.simulator import simulator as classic_sim
from tvb.simulator.backend import (
    NumpyRefBackend,
    PyRatesExport,
    ReferenceBackend,
    has_pyrates,
    to_pyrates,
)
from tvb.simulator.backend import numpy_ref
from tvb.simulator.mosaic import (
    InterProjection,
    IntraProjection,
    NetworkSet,
    Stim,
    Subnetwork,
)
from tvb.simulator.mosaic import coupling as mosaic_coupling
from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator


def _make_neural_ode_model():
    from tvb.simulator.models.neural_ode import NeuralODE

    rng = np.random.default_rng(17)
    m = NeuralODE(
        state_variables=("u", "v"),
        cvar=[0],
        hidden_dims=(4,),
        activation="tanh",
        seed=17,
    )
    m.set_weights(rng.normal(0.0, 0.25, m.total_weights).astype(np.float32))
    m.configure()
    return m


def _make_connectivity(weights: np.ndarray, tract_lengths: np.ndarray, speed: float = 1.0):
    n = weights.shape[0]
    conn = tvb_conn.Connectivity(
        weights=np.asarray(weights, dtype=np.float64),
        tract_lengths=np.asarray(tract_lengths, dtype=np.float64),
        region_labels=np.array([f"R{i}" for i in range(n)]),
        centres=np.zeros((n, 3), dtype=np.float64),
        speed=np.array([float(speed)], dtype=np.float64),
    )
    conn.configure()
    return conn


def _run_tvb_numpy_ref_full(sim, ics):
    """Run TVB's float64 numpy_ref script and return full state trajectories dict."""
    script = numpy_ref.emit(sim, initial_conditions=ics)
    res = script.run(isolated=False)
    return res[0]  # {subnet_name: (n_steps, n_svar, n_nodes[, n_modes])}


# ===========================================================================
# Pure-TVB tests (run with or without pyrates installed)
# ===========================================================================

@pytest.mark.parametrize(
    "model_factory",
    [
        lambda: models.Generic2dOscillator(),
        lambda: models.MontbrioPazoRoxin(),
        lambda: models.JansenRit(),
        lambda: models.ReducedWongWang(),
        lambda: models.WilsonCowan(),
        lambda: models.Epileptor(),
        lambda: models.KIonEx(),
        _make_neural_ode_model,
    ],
    ids=[
        "Generic2dOscillator",
        "MontbrioPazoRoxin",
        "JansenRit",
        "ReducedWongWang",
        "WilsonCowan",
        "Epileptor",
        "KIonEx",
        "NeuralODE",
    ],
)
def test_pyrates_codegen_valid_yaml_and_py311_ast(model_factory):
    """Every supported stock model and NeuralODE emits valid YAML and Python 3.11 AST."""
    m = model_factory()
    exp = m.to_pyrates(dt=0.1)
    assert isinstance(exp, PyRatesExport)
    assert isinstance(exp, str)
    assert exp.yaml == str(exp)
    assert exp.circuit_name in exp.yaml
    assert "CircuitTemplate" in exp.yaml
    assert "OperatorTemplate" in exp.yaml
    assert "NodeTemplate" in exp.yaml
    assert len(exp.node_names) == 1
    assert exp.state_variables[exp.node_names[0]] == list(m.state_variables)

    # Generated Python script must parse cleanly on Python 3.11+
    ast.parse(exp.python, filename=f"{exp.circuit_name}.py", feature_version=(3, 11))

    # If PyYAML is available, verify YAML parses cleanly to expected structure
    yaml_mod = pytest.importorskip("yaml")
    parsed = yaml_mod.safe_load(exp.yaml)
    assert isinstance(parsed, dict)
    assert exp.circuit_name in parsed
    assert parsed[exp.circuit_name]["base"] == "CircuitTemplate"
    # Verify no helper call names leaked un-inlined
    if type(m).__name__ == "JansenRit":
        assert "sigm_jr" not in exp.yaml
    if type(m).__name__ == "KIonEx":
        assert "alpha_n" not in exp.yaml
    # Verify no bare PyRates-reserved variable names in equations/variables
    for tname, spec in parsed.items():
        if spec.get("base") == "OperatorTemplate":
            for vname in spec["variables"]:
                assert vname not in {"I", "E", "S", "Q", "O", "N", "y", "gamma", "beta"}


def test_pyrates_entry_points_save_and_markdown(tmp_path: Path):
    """Test entry points on Model, NetworkSet, MosaicSimulator, ClassicSimulator, and backends."""
    m = models.MontbrioPazoRoxin(eta=np.array([-4.6]))
    exp_m = m.to_pyrates(n_nodes=2, dt=0.05, name="mpr_demo")
    assert exp_m.circuit_name == "mpr_demo"
    assert len(exp_m.node_names) == 2

    # Save both YAML and Python files
    yp = tmp_path / "mpr_demo.yaml"
    pp = tmp_path / "mpr_demo.py"
    out = exp_m.save(yp, pp)
    assert out == yp
    assert yp.read_text(encoding="utf-8") == exp_m.yaml
    assert pp.read_text(encoding="utf-8") == exp_m.python

    # write() with .py extension writes python script
    py_only = tmp_path / "only_script.py"
    exp_m.write(py_only)
    assert py_only.read_text(encoding="utf-8") == exp_m.python

    # Jupyter markdown preview
    md = exp_m._repr_markdown_()
    assert "```yaml" in md
    assert "mpr_demo" in md

    # NetworkSet, MosaicSimulator, ClassicSimulator, NumpyRefBackend, ReferenceBackend
    w = np.array([[0.0, 0.2], [0.1, 0.0]])
    sn = Subnetwork(
        name="ctx",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=0.1),
        nnodes=2,
    )
    sn.projections = [
        IntraProjection(
            weights=sp.csr_matrix(w),
            lengths=sp.csr_matrix(np.zeros((2, 2))),
            cfun=mosaic_coupling.Linear(a=np.array([0.3])),
            source_cvar=np.r_[0],
            target_cvar=np.r_[0],
        )
    ]
    ns = NetworkSet(subnets=[sn], projections=[]).configure()
    sim_m = MosaicSimulator(nets=ns, monitors=[monitors.Raw(period=0.1)], simulation_length=1.0).configure()

    ic0 = [np.zeros((2, 2, 1))]
    exp_ns = ns.to_pyrates(initial_conditions=ic0)
    exp_sim = sim_m.to_pyrates(initial_conditions=ic0)
    exp_be1 = NumpyRefBackend().to_pyrates(sim_m, initial_conditions=ic0)
    exp_be2 = ReferenceBackend().to_pyrates(sim_m, initial_conditions=ic0)
    assert exp_ns.node_names == exp_sim.node_names
    assert exp_be1.yaml == exp_sim.yaml == exp_be2.yaml

    # Classic Simulator + StimuliRegion build_inputs
    conn = _make_connectivity(w, np.zeros((2, 2)), speed=1.0)
    temporal = eqs.Linear(parameters={"a": 0.0, "b": 0.25})
    stim = tvb_pat.StimuliRegion(temporal=temporal, connectivity=conn, weight=np.array([1.0, 0.0]))
    sim_c = classic_sim.Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=classic_coupling.Linear(a=np.array([0.2])),
        integrator=integrators.HeunDeterministic(dt=0.1),
        monitors=[monitors.Raw(period=0.1)],
        stimulus=stim,
        simulation_length=1.0,
    ).configure()
    exp_c = sim_c.to_pyrates()
    inp = exp_c.build_inputs(simulation_time=1.0, step_size=0.1)
    assert len(inp) == 1
    arr = next(iter(inp.values()))
    assert arr.shape == (10,)
    np.testing.assert_allclose(arr, 0.25)


def test_pyrates_unsupported_features_refused():
    """Explicit NotImplementedError for unsupported models, modes, dynamic PreSigmoidal, surface LC."""
    # Multi-mode model (ReducedSetFitzHughNagumo has number_of_modes=3)
    m_multimode = models.ReducedSetFitzHughNagumo()
    with pytest.raises(NotImplementedError, match="multi-mode"):
        m_multimode.to_pyrates()

    # Imperative model without state_variable_dfuns
    m_cerebellar = models.CerebellarMF()
    with pytest.raises(NotImplementedError):
        m_cerebellar.to_pyrates()

    m_codim3 = models.EpileptorCodim3()
    with pytest.raises(NotImplementedError):
        m_codim3.to_pyrates()

    # Dynamic PreSigmoidal coupling (JansenRit has 2 cvars: y1, y2)
    sn = Subnetwork(
        name="s",
        model=models.JansenRit(),
        scheme=integrators.EulerDeterministic(dt=0.1),
        nnodes=2,
    )
    sn.projections = [
        IntraProjection(
            weights=sp.csr_matrix(np.array([[0.0, 0.2], [0.2, 0.0]])),
            lengths=sp.csr_matrix(np.zeros((2, 2))),
            cfun=mosaic_coupling.PreSigmoidal(dynamic=True),
            source_cvar=np.r_[1, 2],
            target_cvar=np.r_[0],
        )
    ]
    ns = NetworkSet(subnets=[sn], projections=[]).configure()
    with pytest.raises(NotImplementedError, match="PreSigmoidal"):
        ns.to_pyrates()

    # Surface local coupling
    from tvb.simulator.mosaic.local_projection import LocalConnectivityProjection

    sn_lc = Subnetwork(
        name="surf",
        model=models.Generic2dOscillator(),
        scheme=integrators.EulerDeterministic(dt=0.1),
        nnodes=2,
        local_connectivity=LocalConnectivityProjection(
            matrix=sp.csr_matrix(np.array([[0.0, 0.1], [0.1, 0.0]]))
        ),
    ).configure()
    with pytest.raises(NotImplementedError, match="local_coupling"):
        to_pyrates(sn_lc)


# ===========================================================================
# Live PyRates execution & numerical parity tests
# ===========================================================================

@pytest.mark.skipif(not has_pyrates(), reason="optional pyrates package not installed")
@pytest.mark.parametrize(
    "model_factory,ic_vec,dt,n_steps",
    [
        (lambda: models.Generic2dOscillator(I=np.array([0.2])), [0.5, -0.3], 0.05, 40),
        (lambda: models.MontbrioPazoRoxin(eta=np.array([-4.6]), J=np.array([14.5])), [0.4, -1.5], 0.01, 40),
        (lambda: models.JansenRit(), [0.1, 15.0, 12.0, 0.0, 0.0, 0.0], 0.05, 40),
        (lambda: models.ReducedWongWang(w=np.array([0.8]), I_o=np.array([0.33])), [0.15], 0.05, 40),
        (lambda: models.WilsonCowan(P=np.array([0.5]), Q=np.array([0.1])), [0.2, 0.1], 0.05, 40),
        (_make_neural_ode_model, [0.3, -0.4], 0.05, 40),
    ],
    ids=[
        "Generic2dOscillator",
        "MontbrioPazoRoxin",
        "JansenRit",
        "ReducedWongWang",
        "WilsonCowan",
        "NeuralODE",
    ],
)
def test_pyrates_live_single_model_parity(model_factory, ic_vec, dt, n_steps):
    """Single neural mass Euler & Heun trajectories match TVB numpy_ref tightly."""
    m = model_factory()
    m.configure()
    ic = np.array(ic_vec, dtype=np.float64).reshape(-1, 1, 1)
    T = n_steps * dt

    for solver_name, integ_cls, run_extra, rtol, atol in [
        ("euler", integrators.EulerDeterministic, {}, 1e-10, 1e-12),
        (
            "scipy",
            integrators.RungeKutta4thOrderDeterministic,
            {"rtol": 1e-9, "atol": 1e-11},
            1e-5,
            1e-6,
        ),
    ]:
        sn = Subnetwork(name="pop", model=m, scheme=integ_cls(dt=dt), nnodes=1).configure()
        ns = NetworkSet(subnets=[sn], projections=[]).configure()
        sim = MosaicSimulator(
            nets=ns,
            monitors=[monitors.Raw(period=dt)],
            simulation_length=T,
            backend="python",
        ).configure()

        tvb_traj = _run_tvb_numpy_ref_full(sim, [ic])["pop"]  # (n_steps, n_svar, 1)
        exp = sim.to_pyrates(initial_conditions=[ic])
        assert exp.to_node() is not None
        # PyRates starts at t=0 (IC); request T + dt so slice [1:] covers t = dt..n_steps*dt
        times, pr_data = exp.run(
            simulation_time=T + dt, step_size=dt, solver=solver_name, **run_extra
        )
        assert times.shape[0] == n_steps + 1
        assert pr_data.shape == (n_steps + 1, len(m.state_variables), 1, 1)
        np.testing.assert_allclose(pr_data[0, :, :, 0], ic[:, :, 0], atol=1e-12)
        np.testing.assert_allclose(
            pr_data[1:, :, :, 0],
            tvb_traj,
            rtol=rtol,
            atol=atol,
        )


@pytest.mark.skipif(not has_pyrates(), reason="optional pyrates package not installed")
def test_pyrates_live_yaml_and_python_script_roundtrip(tmp_path: Path):
    """to_circuit(), CircuitTemplate.from_yaml(), and exec(exp.python) all agree exactly."""
    from pyrates import CircuitTemplate

    m = models.MontbrioPazoRoxin(eta=np.array([-4.6]))
    ic = np.array([0.4, -1.5], dtype=np.float64)
    exp = m.to_pyrates(dt=0.01, initial_conditions=ic, name="mpr_roundtrip")
    yaml_file = tmp_path / "mpr_roundtrip.yaml"
    py_file = tmp_path / "mpr_roundtrip.py"
    exp.save(yaml_file, py_file)

    # Path 1: exp.run() (via to_circuit)
    _, d1 = exp.run(simulation_time=0.2, step_size=0.01, solver="euler")

    # Path 2: CircuitTemplate.from_yaml(...)
    ct_yaml = CircuitTemplate.from_yaml(f"{yaml_file.with_suffix('')}/{exp.circuit_name}")
    df_yaml = ct_yaml.run(
        simulation_time=0.2,
        step_size=0.01,
        sampling_step_size=0.01,
        solver="euler",
        float_precision="float64",
        vectorize=False,
        outputs=exp.output_map,
        in_place=False,
        verbose=False,
    )
    # Path 3: exec(exp.python)
    ns = {}
    exec(compile(py_file.read_text(encoding="utf-8"), str(py_file), "exec"), ns)
    ct_py = ns["build_circuit"]()
    df_py = ct_py.run(
        simulation_time=0.2,
        step_size=0.01,
        sampling_step_size=0.01,
        solver="euler",
        float_precision="float64",
        vectorize=False,
        outputs=ns["OUTPUT_MAP"],
        in_place=False,
        verbose=False,
    )

    for svi, sv in enumerate(m.state_variables):
        key = f"{exp.node_names[0]}_{sv}"
        np.testing.assert_allclose(df_yaml[key].to_numpy(), d1[:, svi, 0, 0], atol=1e-12)
        np.testing.assert_allclose(df_py[key].to_numpy(), d1[:, svi, 0, 0], atol=1e-12)


@pytest.mark.skipif(not has_pyrates(), reason="optional pyrates package not installed")
def test_pyrates_live_delayed_mpr_linear_heterogeneous():
    """4-node MontbrioPazoRoxin + heterogeneous eta + Linear coupling + nonzero delays."""
    dt = 0.02
    n_steps = 40
    T = n_steps * dt
    W = np.array([
        [0.0, 0.25, 0.0, 0.15],
        [0.20, 0.0, 0.30, 0.0],
        [0.0, 0.10, 0.0, 0.25],
        [0.15, 0.0, 0.20, 0.0],
    ])
    L = np.where(W > 0, np.array([
        [0.0, 0.06, 0.0, 0.10],
        [0.04, 0.0, 0.08, 0.0],
        [0.0, 0.06, 0.0, 0.04],
        [0.08, 0.0, 0.06, 0.0],
    ]), 0.0)
    # Zero IC so PyRates' zero prehistory matches TVB's prehistory identically
    ic = np.zeros((2, 4, 1), dtype=np.float64)
    m = models.MontbrioPazoRoxin(
        eta=np.array([-4.8, -4.4, -4.1, -3.9]),
        J=np.array([14.5]),
    )
    sn = Subnetwork(name="mpr", model=m, scheme=integrators.EulerDeterministic(dt=dt), nnodes=4)
    sn.projections = [
        IntraProjection(
            weights=sp.csr_matrix(W),
            lengths=sp.csr_matrix(L),
            cv=1.0,
            dt=dt,
            cfun=mosaic_coupling.Linear(a=np.array([0.8]), b=np.array([0.05])),
            source_cvar=np.r_[0],
            target_cvar=np.r_[0],
        )
    ]
    ns = NetworkSet(subnets=[sn], projections=[]).configure()
    sim = MosaicSimulator(nets=ns, monitors=[monitors.Raw(period=dt)], simulation_length=T, backend="python").configure()

    tvb_traj = _run_tvb_numpy_ref_full(sim, [ic])["mpr"]
    exp = sim.to_pyrates(initial_conditions=[ic])
    assert exp.has_delays is True
    _, pr_data = exp.run(simulation_time=T + dt, step_size=dt, solver="euler")
    np.testing.assert_allclose(pr_data[1:, :, :, 0], tvb_traj, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not has_pyrates(), reason="optional pyrates package not installed")
@pytest.mark.parametrize("coupling_kind", ["Difference", "Kuramoto"])
def test_pyrates_live_delayed_difference_and_kuramoto(coupling_kind):
    """3-node Generic2dOscillator with Difference or Kuramoto nonlinear pre-coupling and delays."""
    dt = 0.05
    n_steps = 30
    T = n_steps * dt
    W = np.array([[0.0, 0.3, 0.1], [0.2, 0.0, 0.25], [0.15, 0.2, 0.0]])
    L = np.where(W > 0, 0.15, 0.0)
    ic = np.zeros((2, 3, 1), dtype=np.float64)
    cfun = (
        mosaic_coupling.Difference(a=np.array([0.4]))
        if coupling_kind == "Difference"
        else mosaic_coupling.Kuramoto(a=np.array([0.5]))
    )
    m = models.Generic2dOscillator(I=np.array([0.1, 0.3, 0.5]))
    sn = Subnetwork(name="g2d", model=m, scheme=integrators.EulerDeterministic(dt=dt), nnodes=3)
    sn.projections = [
        IntraProjection(
            weights=sp.csr_matrix(W),
            lengths=sp.csr_matrix(L),
            cv=1.0,
            dt=dt,
            cfun=cfun,
            source_cvar=np.r_[0],
            target_cvar=np.r_[0],
        )
    ]
    ns = NetworkSet(subnets=[sn], projections=[]).configure()
    sim = MosaicSimulator(nets=ns, monitors=[monitors.Raw(period=dt)], simulation_length=T, backend="python").configure()

    tvb_traj = _run_tvb_numpy_ref_full(sim, [ic])["g2d"]
    exp = sim.to_pyrates(initial_conditions=[ic])
    assert exp.has_delays is True
    _, pr_data = exp.run(simulation_time=T + dt, step_size=dt, solver="euler")
    np.testing.assert_allclose(pr_data[1:, :, :, 0], tvb_traj, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not has_pyrates(), reason="optional pyrates package not installed")
def test_pyrates_live_delayed_jansen_rit_multi_cvar_split():
    """3-node delayed JansenRit + SigmoidalJansenRit (cvar=[1, 2]) exercises partner-node split."""
    dt = 0.05
    n_steps = 30
    T = n_steps * dt
    W = np.array([[0.0, 0.4, 0.2], [0.3, 0.0, 0.25], [0.15, 0.35, 0.0]])
    L = np.where(W > 0, 0.15, 0.0)
    ic = np.zeros((6, 3, 1), dtype=np.float64)
    m = models.JansenRit(mu=np.array([0.22, 0.28, 0.35]))
    conn = _make_connectivity(W, L, speed=1.0)
    sim = classic_sim.Simulator(
        model=m,
        connectivity=conn,
        coupling=classic_coupling.SigmoidalJansenRit(a=np.array([10.0])),
        integrator=integrators.EulerDeterministic(dt=dt),
        monitors=[monitors.Raw(period=dt)],
        simulation_length=T,
    ).configure()
    sim.current_state[:] = ic
    sim.history.buffer[:] = 0.0

    tvb_traj = _run_tvb_numpy_ref_full(sim, [ic])["classic"]
    exp = sim.to_pyrates(initial_conditions=[ic])
    assert exp.has_delays is True
    _, pr_data = exp.run(simulation_time=T + dt, step_size=dt, solver="euler")
    np.testing.assert_allclose(pr_data[1:, :, :, 0], tvb_traj, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not has_pyrates(), reason="optional pyrates package not installed")
def test_pyrates_live_two_subnet_mosaic_with_stimulus():
    """Heterogeneous 2-subnet Mosaic (JansenRit + MontbrioPazoRoxin) + InterProjection + Stim."""
    dt = 0.02
    n_steps = 30
    T = n_steps * dt

    jr = Subnetwork(
        name="ctx",
        model=models.JansenRit(),
        scheme=integrators.EulerDeterministic(dt=dt),
        nnodes=2,
    )
    mpr = Subnetwork(
        name="sub",
        model=models.MontbrioPazoRoxin(eta=np.array([-4.5, -4.0])),
        scheme=integrators.EulerDeterministic(dt=dt),
        nnodes=2,
    )
    # Add a constant stimulus onto mpr node 0
    conn_s = _make_connectivity(np.zeros((2, 2)), np.zeros((2, 2)))
    temporal = eqs.Linear(parameters={"a": 0.0, "b": 0.6})
    stim_pat = tvb_pat.StimuliRegion(
        temporal=temporal,
        connectivity=conn_s,
        weight=np.array([1.0, 0.0]),
    )
    mpr.add_stimulus(
        Stim(target=mpr, stimulus=stim_pat, target_cvar=np.r_[0])
    )
    inter = InterProjection(
        source=jr,
        target=mpr,
        weights=sp.csr_matrix(np.array([[0.3, 0.1], [0.0, 0.25]])),
        lengths=sp.csr_matrix(np.array([[0.04, 0.06], [0.0, 0.04]])),
        cv=1.0,
        dt=dt,
        cfun=mosaic_coupling.Linear(a=np.array([0.05])),
        source_cvar=np.r_[1],
        target_cvar=np.r_[0],
    )
    ns = NetworkSet(subnets=[jr, mpr], projections=[inter]).configure()
    sim = MosaicSimulator(
        nets=ns,
        monitors=[monitors.Raw(period=dt)],
        simulation_length=T,
        backend="python",
    ).configure()

    ic_jr = np.zeros((6, 2, 1), dtype=np.float64)
    ic_mpr = np.zeros((2, 2, 1), dtype=np.float64)
    tvb_trajs = _run_tvb_numpy_ref_full(sim, [ic_jr, ic_mpr])

    exp = sim.to_pyrates(initial_conditions=[ic_jr, ic_mpr])
    _, pr_dict = exp.run(simulation_time=T + dt, step_size=dt, solver="euler")
    assert isinstance(pr_dict, dict)
    assert set(pr_dict.keys()) == {"ctx", "sub"}
    np.testing.assert_allclose(pr_dict["ctx"][1:, :, :, 0], tvb_trajs["ctx"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(pr_dict["sub"][1:, :, :, 0], tvb_trajs["sub"], rtol=1e-5, atol=1e-6)
