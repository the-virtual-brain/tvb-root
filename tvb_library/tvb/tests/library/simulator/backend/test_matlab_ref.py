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
#

"""Tests for tvb.simulator.backend.matlab_ref (MATLAB/Octave codegen, execution, and parity)."""

import shutil
import subprocess

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import equations
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.patterns import StimuliRegion
from tvb.datatypes.sensors import SensorsEEG
from tvb.simulator import coupling as classic_coupling
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator import simulator as classic_sim
from tvb.simulator.backend import (
    GeneratedMatlabScript,
    MatlabParityReport,
    MatlabRefBackend,
    emit_matlab,
    has_cpp,
    has_matlab,
    has_octave,
)
from tvb.simulator.backend.matlab_ref import (
    compare,
    emit,
    find_octave,
    py_expr_to_matlab,
    run,
    write,
)
from tvb.simulator.backend.matlab_ref._exprs import (
    _MATLAB_KEYWORDS,
    _MATLAB_RESERVED,
    sanitize_matlab_ident,
    validate_matlab_filename_ident,
)
from tvb.simulator.backend.numpy_ref import run as run_numpy_ref
from tvb.simulator.mosaic import NetworkSet, Simulator as MosaicSimulator, Subnetwork
from tvb.simulator.mosaic import coupling as mc
from tvb.simulator.mosaic.local_projection import LocalConnectivityProjection
from tvb.simulator.mosaic.projection_utils import (
    create_inter_projection,
    create_intra_projection,
)

requires_octave = pytest.mark.skipif(not has_octave(), reason="requires octave-cli")


def _dense_to_csr(w, l=None):
    w = np.asarray(w, dtype=float)
    l = np.zeros_like(w) if l is None else np.where(w != 0, l, 0.0)
    return sp.csr_matrix(w), sp.csr_matrix(l)


def _region_stim(n, weights, temporal):
    conn = Connectivity(
        weights=np.zeros((n, n)),
        tract_lengths=np.zeros((n, n)),
        region_labels=np.array([f"r{i}" for i in range(n)]),
        centres=np.zeros((n, 3)),
    )
    return StimuliRegion(temporal=temporal, connectivity=conn, weight=np.asarray(weights, float))


def _make_vertical_cortex_thalamus(dt=0.1, stochastic=None, l_ct_val=15.0, with_stim=True):
    """Build vertical cortex <-> thalamus Mosaic network with delays, stim, and monitors."""

    def _scheme(nsig, seed):
        if stochastic is None:
            return integrators.HeunDeterministic(dt=dt)
        return integrators.HeunStochastic(
            dt=dt, noise=noise.Additive(nsig=np.array(nsig), noise_seed=seed)
        )

    nsig_c, nsig_t = stochastic or (None, None)
    cortex = Subnetwork(
        name="cortex",
        model=models.Generic2dOscillator(a=np.array([-1.5])),
        scheme=_scheme(nsig_c, 11),
        nnodes=4,
    )
    thalamus = Subnetwork(
        name="thalamus",
        model=models.ReducedWongWang(),
        scheme=_scheme(nsig_t, 23),
        nnodes=3,
    )
    if with_stim:
        pulse = equations.PulseTrain(parameters=dict(onset=5.0, T=10.0, tau=2.0, amp=0.6))
        cortex.add_stimulus(_region_stim(4, [1.0, 0.0, 0.5, 0.0], pulse), stimulus_cvar="V", projection_scale=1.5)

    w_cc, l_cc = _dense_to_csr(
        [[0, 0.3, 0.1, 0], [0.2, 0, 0.4, 0.1], [0, 0.5, 0, 0.2], [0.1, 0, 0.3, 0]],
        [[0, 10, 25, 0], [12, 0, 8, 30], [0, 6, 0, 14], [20, 0, 9, 0]],
    )
    w_ct, l_ct = _dense_to_csr([[0.5, 0, 0.2, 0], [0, 0.4, 0, 0.3], [0.1, 0.1, 0.1, 0.1]], l_ct_val)
    w_tc, l_tc = _dense_to_csr([[0.6, 0, 0], [0, 0.6, 0], [0, 0, 0.6], [0.2, 0.2, 0.2]], 22.0)

    cortex.projections = [
        create_intra_projection(
            cortex, "V", "V", weights=w_cc, lengths=l_cc, cv=4.0, dt=dt, coupling=mc.Linear(a=0.2)
        )
    ]
    ct = create_inter_projection(
        cortex, thalamus, "V", "S", weights=w_ct, lengths=l_ct, cv=4.0, dt=dt, coupling=mc.Linear(a=0.05, b=0.01)
    )
    tc = create_inter_projection(
        thalamus, cortex, "S", "V", weights=w_tc, lengths=l_tc, cv=4.0, dt=dt, scale=2.0, coupling=mc.Linear(a=1.0)
    )
    nets = NetworkSet(subnets=[cortex, thalamus], projections=[ct, tc])
    rng = np.random.RandomState(42)
    ics = [rng.uniform(-0.8, 0.8, (2, 4, 1)), rng.uniform(0.05, 0.3, (1, 3, 1))]
    return nets, ics


# ---------------------------------------------------------------------------
# Unit tests: MATLAB identifier hygiene & Python -> MATLAB expression compiler
# ---------------------------------------------------------------------------


def test_matlab_identifiers_and_filename_validation():
    used = set()
    for bad in ("_private", "end", "gamma", "mean", "abs", "V+1", "123go"):
        safe = sanitize_matlab_ident(bad, used)
        assert safe
        assert safe[0].isalpha()
        assert safe.lower() not in _MATLAB_KEYWORDS
        assert safe.lower() not in _MATLAB_RESERVED
    # Collision avoidance retains uniqueness
    a = sanitize_matlab_ident("alpha", used)
    b = sanitize_matlab_ident("alpha", used)
    assert a != b

    validate_matlab_filename_ident("sim_ref")
    validate_matlab_filename_ident("cortex_thalamus_01")
    for invalid in ("", "1bad", "_leading", "has-dash", "has.dot", "end", "switch"):
        with pytest.raises(ValueError):
            validate_matlab_filename_ident(invalid)


@pytest.mark.parametrize(
    "py_src, expected_substrings",
    [
        ("V ** 2 + a * b / c", [".^2", ".* b", "./ c"]),
        ("-V ** 2", ["-x_v.^2"]),
        ("(-V) ** 2", ["(-x_v).^2"]),
        ("x % 30.0", ["mod(x, 30.0)"]),
        ("a != b and (0 < x < 1 or not flag)", ["~=", "&", "|", "~flag"]),
        ("np.where(V > 0, V, 0.0)", ["tvb_where(x_v > 0, x_v, 0.0)"]),
        ("math.exp(-x) * math.pi", ["exp(-x) * pi"]),
    ],
)
def test_py_expr_to_matlab_operators_and_precedence(py_src, expected_substrings):
    out, uses_where, _ = py_expr_to_matlab(
        py_src, scalar_names={"x"}, rename={"V": "x_v"}
    )
    for sub in expected_substrings:
        assert sub in out, f"{sub!r} missing from {out!r}"
    if "where(" in py_src:
        assert uses_where


def test_py_expr_scalar_readability_and_refusals():
    # Pure scalar subexpressions keep '*' and '/' rather than noisy '.*' / './'
    out, _, _ = py_expr_to_matlab("tau * (a + b) / 2.0", scalar_names={"tau", "a", "b"})
    assert out == "tau * (a + b) / 2.0"

    for bad in ("__import__('os').system('true')", "[x for x in range(3)]", "lambda x: x + 1", "'abc'"):
        with pytest.raises(NotImplementedError):
            py_expr_to_matlab(bad)


# ---------------------------------------------------------------------------
# Vertical Mosaic example: Octave parity vs numpy_ref, Python, and C++
# ---------------------------------------------------------------------------


@requires_octave
@pytest.mark.parametrize("rng_kind", ["deterministic", "numpy", "philox"])
def test_vertical_cortex_thalamus_mosaic_parity(rng_kind):
    stochastic = None if rng_kind == "deterministic" else ([0.002], [0.001])
    nets, ics = _make_vertical_cortex_thalamus(dt=0.1, stochastic=stochastic)
    backend = "cpp" if has_cpp() else "python"
    if rng_kind == "philox" and backend != "cpp":
        pytest.skip("rng_mode='philox' requires C++ backend when pure python lacks philox")

    kw = {"rng_mode": rng_kind} if rng_kind != "deterministic" else {}
    sim = MosaicSimulator(
        nets=nets,
        monitors=[monitors.TemporalAverage(period=1.0), monitors.SubSample(period=0.5)],
        simulation_length=25.0,
        backend=backend,
        **kw,
    )
    sim.configure()

    also_python = rng_kind != "philox"
    rep = compare(sim, ics, also_cpp=has_cpp(), also_python=also_python)
    assert isinstance(rep, MatlabParityReport)
    assert rep.passed, rep.summary()
    assert len(rep.monitors) == 2
    for m in rep.monitors:
        assert m.oct_vs_np_rel < 1e-11
        if also_python and m.oct_vs_py_rel is not None:
            assert m.oct_vs_py_rel < 1e-7
        if has_cpp() and m.oct_vs_cpp_rel is not None:
            assert m.oct_vs_cpp_rel < 5e-4

    # MosaicSimulator.to_matlab() defaults to builtin rng()/randn() without handrolled helpers
    m_script = sim.to_matlab(ics)
    assert isinstance(m_script, GeneratedMatlabScript)
    assert "cortex_dfun" in m_script
    assert "thalamus_dfun" in m_script
    assert "mt_randn" not in m_script
    assert "philox_normal" not in m_script


@requires_octave
def test_default_builtin_rng_and_numpy_rng_opt_in():
    nets, ics = _make_vertical_cortex_thalamus(dt=0.1, stochastic=([0.002], [0.001]))
    sim = MosaicSimulator(
        nets=nets,
        monitors=[monitors.TemporalAverage(period=1.0)],
        simulation_length=10.0,
        backend="python",
    )
    sim.configure()
    script = emit(sim, ics)
    assert "rng(" in script
    assert "randn(" in script
    assert "mt_init" not in script
    assert "mt_u32" not in script
    assert "mt_randn" not in script
    assert "philox_normal" not in script
    _trajs1, outs1 = script.run()
    _trajs2, outs2 = script.run()
    assert len(outs1) == 1
    t, y1 = outs1[0]
    _t2, y2 = outs2[0]
    assert t.shape == (10,)
    assert y1.shape == (10, 1, 7)
    assert np.all(np.isfinite(y1))
    np.testing.assert_array_equal(y1, y2)

    opt_in = emit(sim, ics, numpy_rng=True)
    assert "mt_init" in opt_in
    assert "mt_randn" in opt_in


@requires_octave
def test_half_integer_delay_rounding_and_non_contiguous_node_indices():
    # L=1.0, cv=4.0, dt=0.1 -> delay_steps = 2.5: Python round(2.5)==2, MATLAB round(2.5)==3!
    nets, ics = _make_vertical_cortex_thalamus(dt=0.1, l_ct_val=1.0, with_stim=False)
    sim = MosaicSimulator(
        nets=nets,
        monitors=[monitors.TemporalAverage(period=0.5)],
        simulation_length=10.0,
        backend="cpp" if has_cpp() else "python",
    )
    sim.configure()
    script = emit(sim, ics)
    # Emitter detects half-integer mismatch on D_p1_cortex_thalamus and emits exact integer override (2)
    assert "D_p1_cortex_thalamus" in script
    assert "% matches TVB round-half-to-even" in script
    rep = compare(sim, ics, also_cpp=has_cpp(), also_python=True)
    assert rep.passed, rep.summary()

    # Non-contiguous node_indices + heterogeneous column param + Local Recorder + RawVoi + Scaling/Identity
    dt = 0.1
    s1 = Subnetwork(
        name="lh",
        model=models.Generic2dOscillator(a=np.array([-1.5, -1.3, -1.1]), variables_of_interest=["V", "W"]),
        scheme=integrators.EulerDeterministic(dt=dt),
        nnodes=3,
        node_indices=np.array([0, 2, 4]),
    )
    s2 = Subnetwork(
        name="rh",
        model=models.Generic2dOscillator(a=np.array([-1.2]), variables_of_interest=["V", "W"]),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=2,
        node_indices=np.array([1, 3]),
    )
    s1.add_monitor(monitors.RawVoi(variables_of_interest=np.array([1])))
    s1.add_monitor(monitors.TemporalAverage(period=1.0))
    w12, l12 = _dense_to_csr([[0.3, 0.1, 0.2], [0.2, 0.4, 0.0]], 4.0)
    w21, l21 = _dense_to_csr([[0.4, 0.1], [0.0, 0.3], [0.2, 0.2]], 6.0)
    p12 = create_inter_projection(
        s1, s2, "V", "V", weights=w12, lengths=l12, cv=4.0, dt=dt,
        coupling=mc.Scaling(a=0.25), target_scales=np.array([0.8]),
    )
    p21 = create_inter_projection(
        s2, s1, "V", "V", weights=w21, lengths=l21, cv=4.0, dt=dt
    )
    sim2 = MosaicSimulator(
        nets=NetworkSet(subnets=[s1, s2], projections=[p12, p21]),
        monitors=[monitors.Raw(), monitors.TemporalAverage(period=1.0)],
        simulation_length=8.0,
        backend="cpp" if has_cpp() else "python",
    )
    sim2.configure()
    rng = np.random.RandomState(2026)
    ics2 = [rng.uniform(-0.8, 0.8, (2, 3, 1)), rng.uniform(-0.8, 0.8, (2, 2, 1))]
    rep2 = compare(sim2, ics2, also_cpp=has_cpp(), also_python=True)
    assert rep2.passed, rep2.summary()
    assert any(m.kind == "lh:Raw" for m in rep2.monitors)
    assert any(m.kind == "lh:TemporalAverage" for m in rep2.monitors)


# ---------------------------------------------------------------------------
# Classic Simulator & Portable .mat sidecar workflow
# ---------------------------------------------------------------------------


@requires_octave
def test_classic_simulator_parity_and_to_matlab():
    rng = np.random.RandomState(19)
    n = 3
    w = np.array([[0.0, 0.4, 0.2], [0.3, 0.0, 0.1], [0.2, 0.3, 0.0]])
    lengths = np.where(w > 0, 8.0, 0.0)
    conn = Connectivity(
        weights=w,
        tract_lengths=lengths,
        speed=np.array([4.0]),
        region_labels=np.array(["A", "B", "C"]),
        centres=np.zeros((n, 3)),
    )
    conn.configure()
    hl = int(np.ceil(lengths.max() / 4.0 / 0.1)) + 1
    ic = rng.uniform(-0.6, 0.6, (hl, 2, n, 1))
    pulse = equations.PulseTrain(parameters=dict(onset=4.0, T=8.0, tau=2.0, amp=0.3))
    stim = StimuliRegion(temporal=pulse, connectivity=conn, weight=np.array([1.0, 0.0, 0.5]))
    sim = classic_sim.Simulator(
        model=models.Generic2dOscillator(a=np.array([-1.5])),
        connectivity=conn,
        coupling=classic_coupling.Linear(a=np.array([0.05])),
        integrator=integrators.HeunDeterministic(dt=0.1),
        monitors=(monitors.Raw(), monitors.TemporalAverage(period=1.0)),
        stimulus=stim,
        initial_conditions=ic,
        simulation_length=15.0,
        backend="cpp" if has_cpp() else "python",
    ).configure()

    script = sim.to_matlab()
    assert isinstance(script, GeneratedMatlabScript)
    rep = compare(sim, also_cpp=has_cpp(), also_python=True)
    assert rep.passed, rep.summary()

    # Pure-Python classic RawVoi check
    sim_voi = classic_sim.Simulator(
        model=models.Generic2dOscillator(a=np.array([-1.5]), variables_of_interest=["V", "W"]),
        connectivity=conn,
        coupling=classic_coupling.Linear(a=np.array([0.05])),
        integrator=integrators.EulerDeterministic(dt=0.1),
        monitors=(monitors.RawVoi(variables_of_interest=np.array([1])),),
        initial_conditions=ic,
        simulation_length=10.0,
        backend="python",
    ).configure()
    rep_voi = compare(sim_voi, also_cpp=False, also_python=True)
    assert rep_voi.passed, rep_voi.summary()


@requires_octave
def test_portable_mat_sidecar_relocation_and_backend_api(tmp_path, monkeypatch):
    dt = 0.1
    rng = np.random.RandomState(77)
    n = 10  # 10x10 matrix > inline_limit=2 -> forces portable _data.mat sidecar
    w = rng.uniform(0.0, 0.1, (n, n)) * (rng.rand(n, n) < 0.35)
    np.fill_diagonal(w, 0.0)
    l = np.where(w > 0, rng.uniform(4.0, 20.0, (n, n)), 0.0)
    sn = Subnetwork(
        name="brain",
        model=models.Generic2dOscillator(a=np.array([-1.5])),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=n,
    )
    w_s, l_s = _dense_to_csr(w, l)
    sn.projections = [
        create_intra_projection(sn, "V", "V", weights=w_s, lengths=l_s, cv=4.0, dt=dt, coupling=mc.Linear(a=0.05))
    ]
    sim = MosaicSimulator(
        nets=NetworkSet(subnets=[sn], projections=[]),
        monitors=[monitors.TemporalAverage(period=1.0)],
        simulation_length=6.0,
        backend="python",
    )
    sim.configure()
    ics = [rng.uniform(-0.8, 0.8, (2, n, 1))]

    dir_a = tmp_path / "dir_a"
    dir_a.mkdir()
    monkeypatch.chdir(dir_a)
    be = MatlabRefBackend(inline_limit=2)
    script = be.write(sim, "my_brain.m", initial_conditions=ics)
    assert isinstance(script, GeneratedMatlabScript)
    assert (dir_a / "my_brain.m").exists()
    assert (dir_a / "my_brain_data.mat").exists()
    assert "my_brain_data.mat" in (dir_a / "my_brain.m").read_text(encoding="utf-8")

    # Notebook reprs & zero-arg helper
    assert "```matlab" in script._repr_markdown_()
    assert "function [trajs, outs] = sim_ref(" in script.preview("sim_ref")
    rep = be.compare(sim, ics, also_cpp=False, also_python=True)
    assert rep.passed
    assert "| Monitor |" in rep._repr_markdown_()

    # Copy (my_brain.m, my_brain_data.mat) into an unrelated dir and invoke zero-arg my_brain() in Octave
    dir_b = tmp_path / "relocated"
    dir_b.mkdir()
    shutil.copy(dir_a / "my_brain.m", dir_b / "my_brain.m")
    shutil.copy(dir_a / "my_brain_data.mat", dir_b / "my_brain_data.mat")
    oct_exe = find_octave()
    proc = subprocess.run(
        [
            oct_exe,
            "--no-gui",
            "--no-history",
            "--quiet",
            "--eval",
            "addpath(pwd); [trajs, outs] = my_brain(); disp(size(outs{1}{2}));",
        ],
        cwd=str(dir_b),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "6" in proc.stdout
    assert str(n) in proc.stdout

    # Compare relocated execution against numpy_ref outputs via run()
    outs_oct = run(sim, ics, inline_limit=2)
    outs_np = run_numpy_ref(sim, ics)
    np.testing.assert_allclose(outs_oct[0][1], outs_np[0][1], rtol=1e-11, atol=1e-12)
    assert isinstance(has_matlab(), bool)
    assert callable(emit_matlab)


# ---------------------------------------------------------------------------
# Full parity tests: naming, noise/integrators, couplings/modes, per_stage,
# monitors, multi-dt, surfaces/ROIs, NeuralODE
# ---------------------------------------------------------------------------


def test_default_function_names_reflect_model_structure():
    # Classic Simulator -> generic2d_oscillator_sim
    conn = Connectivity(
        weights=np.zeros((2, 2)),
        tract_lengths=np.zeros((2, 2)),
        region_labels=np.array(["a", "b"]),
        centres=np.zeros((2, 3)),
    )
    conn.configure()
    sim_c = classic_sim.Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=classic_coupling.Linear(),
        integrator=integrators.HeunDeterministic(dt=0.1),
        monitors=(monitors.Raw(),),
        simulation_length=1.0,
    ).configure()
    assert emit(sim_c).default_name == "generic2d_oscillator_sim.m"

    # Mosaic cortex + thalamus -> cortex_g2d_thalamus_rww_sim
    nets_ct, ics_ct = _make_vertical_cortex_thalamus()
    sim_ct = MosaicSimulator(
        nets=nets_ct, monitors=[monitors.Raw()], simulation_length=1.0, backend="python"
    ).configure()
    s_ct = emit(sim_ct, ics_ct)
    assert s_ct.default_name == "cortex_g2d_thalamus_rww_sim.m"
    assert "function [trajs, outs] = cortex_g2d_thalamus_rww_sim(" in s_ct.preview()

    # Mosaic homogeneous subnets -> lh_rh_g2d_sim
    lh = Subnetwork(name="lh", model=models.Generic2dOscillator(), scheme=integrators.HeunDeterministic(dt=0.1), nnodes=2)
    rh = Subnetwork(name="rh", model=models.Generic2dOscillator(), scheme=integrators.HeunDeterministic(dt=0.1), nnodes=2)
    sim_lr = MosaicSimulator(
        nets=NetworkSet(subnets=[lh, rh], projections=[]),
        monitors=[monitors.Raw()],
        simulation_length=1.0,
        backend="python",
    ).configure()
    assert emit(sim_lr).default_name == "lh_rh_g2d_sim.m"

    # Mosaic 3 heterogeneous pops matching model short tags -> jr_kur_g2d_sim
    jr = Subnetwork(name="jr", model=models.JansenRit(), scheme=integrators.HeunDeterministic(dt=0.1), nnodes=2)
    kur = Subnetwork(name="kur", model=models.Kuramoto(), scheme=integrators.HeunDeterministic(dt=0.1), nnodes=2)
    g2d = Subnetwork(name="g2d", model=models.Generic2dOscillator(), scheme=integrators.HeunDeterministic(dt=0.1), nnodes=2)
    sim_3 = MosaicSimulator(
        nets=NetworkSet(subnets=[jr, kur, g2d], projections=[]),
        monitors=[monitors.Raw()],
        simulation_length=1.0,
        backend="python",
    ).configure()
    s_3 = emit(sim_3)
    assert s_3.default_name == "jr_kur_g2d_sim.m"
    assert len(s_3.default_name) - 2 <= 48

    # ProgressLogger still refuses cleanly
    sim_pl = MosaicSimulator(
        nets=NetworkSet(subnets=[Subnetwork(name="g", model=models.Generic2dOscillator(), scheme=integrators.HeunDeterministic(dt=0.1), nnodes=2)], projections=[]),
        monitors=[monitors.ProgressLogger(period=1.0)],
        simulation_length=1.0,
        backend="python",
    ).configure()
    with pytest.raises(NotImplementedError):
        emit(sim_pl)


@requires_octave
def test_coloured_multiplicative_noise_and_rk4_identity_integrators():
    dt = 0.1
    rng_modes = ("numpy", "philox") if has_cpp() else ("numpy",)
    for rng_mode in rng_modes:
        c_nz = noise.Additive(nsig=np.array([0.005, 0.001]), ntau=1.5, noise_seed=17)
        t_nz = noise.Multiplicative(
            nsig=np.array([0.002]),
            ntau=0.0,
            b=equations.Linear(parameters=dict(a=0.5, b=0.8)),
            noise_seed=29,
        )
        cortex = Subnetwork(
            name="cortex",
            model=models.Generic2dOscillator(a=np.array([-1.5])),
            scheme=integrators.HeunStochastic(dt=dt, noise=c_nz),
            nnodes=4,
        )
        thalamus = Subnetwork(
            name="thalamus",
            model=models.ReducedWongWang(),
            scheme=integrators.EulerStochastic(dt=dt, noise=t_nz),
            nnodes=3,
        )
        w_ct, l_ct = _dense_to_csr([[0.3, 0, 0.2, 0], [0, 0.4, 0, 0.1], [0.1, 0.1, 0, 0.2]], 8.0)
        ct = create_inter_projection(
            cortex, thalamus, "V", "S", weights=w_ct, lengths=l_ct, cv=4.0, dt=dt, coupling=mc.Linear(a=0.1)
        )
        sim = MosaicSimulator(
            nets=NetworkSet(subnets=[cortex, thalamus], projections=[ct]),
            monitors=[monitors.Raw(), monitors.TemporalAverage(period=1.0)],
            simulation_length=20.0,
            backend="cpp" if has_cpp() else "python",
            rng_mode=rng_mode,
        ).configure()
        rng = np.random.RandomState(42)
        ics = [rng.uniform(-0.8, 0.8, (2, 4, 1)), rng.uniform(0.1, 0.3, (1, 3, 1))]
        rep = compare(sim, ics, also_cpp=has_cpp(), also_python=False)
        assert rep.passed, f"rng_mode={rng_mode}:\n{rep.summary()}"

    # RK4 + Identity deterministic integrators (bounded + clamped)
    s_rk = Subnetwork(
        name="rk",
        model=models.Generic2dOscillator(a=np.array([-1.5])),
        scheme=integrators.RungeKutta4thOrderDeterministic(dt=dt),
        nnodes=3,
    )
    s_id = Subnetwork(
        name="idn",
        model=models.ReducedWongWang(),
        scheme=integrators.Identity(dt=dt),
        nnodes=2,
    )
    w_ri, l_ri = _dense_to_csr([[0.3, 0.1, 0.2], [0.1, 0.2, 0.3]], 4.0)
    p_ri = create_inter_projection(s_rk, s_id, "V", "S", weights=w_ri, lengths=l_ri, cv=4.0, dt=dt, coupling=mc.Linear(a=0.1))
    sim_ri = MosaicSimulator(
        nets=NetworkSet(subnets=[s_rk, s_id], projections=[p_ri]),
        monitors=[monitors.Raw()],
        simulation_length=3.0,
        backend="cpp" if has_cpp() else "python",
    ).configure()
    ics_ri = [np.full((2, 3, 1), 0.2), np.full((1, 2, 1), 0.15)]
    rep_ri = compare(sim_ri, ics_ri, also_cpp=has_cpp(), also_python=False)
    assert rep_ri.passed, rep_ri.summary()


@requires_octave
def test_nonlinear_couplings_and_multimode():
    dt = 0.1
    jr = Subnetwork(name="jr", model=models.JansenRit(), scheme=integrators.HeunDeterministic(dt=dt), nnodes=3)
    kur = Subnetwork(name="kur", model=models.Kuramoto(), scheme=integrators.HeunDeterministic(dt=dt), nnodes=3)
    g2d = Subnetwork(
        name="g2d",
        model=models.Generic2dOscillator(a=np.array([-1.5])),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=3,
    )
    w_s, l_s = _dense_to_csr([[0, 0.4, 0.2], [0.3, 0, 0.5], [0.2, 0.4, 0]], 8.0)
    kur.projections = [create_intra_projection(kur, "theta", "theta", weights=w_s, lengths=l_s, cv=4.0, dt=dt, coupling=mc.Kuramoto(a=np.array([0.8])))]
    jr.projections = [create_intra_projection(jr, ["y1", "y2"], "y1", weights=w_s, lengths=l_s, cv=4.0, dt=dt, coupling=mc.SigmoidalJansenRit(a=np.array([0.5])))]
    g2d.projections = [create_intra_projection(g2d, "V", "V", weights=w_s, lengths=l_s, cv=4.0, dt=dt, coupling=mc.Difference(a=np.array([0.15])))]
    p1 = create_inter_projection(
        jr, g2d, "y1", "V", weights=w_s, lengths=l_s, cv=4.0, dt=dt,
        coupling=mc.Sigmoidal(a=0.4, midpoint=0.1, sigma=0.5, cmin=-0.2, cmax=0.2),
    )
    p2 = create_inter_projection(
        g2d, kur, "V", "theta", weights=w_s, lengths=l_s, cv=4.0, dt=dt,
        coupling=mc.HyperbolicTangent(a=0.3, b=0.8, midpoint=0.0, sigma=1.2),
    )
    p3 = create_inter_projection(
        jr, g2d, ["y1", "y2"], "V", weights=w_s, lengths=l_s, cv=4.0, dt=dt,
        coupling=mc.PreSigmoidal(H=np.array([0.2]), Q=np.array([1.0]), G=np.array([2.0]), P=np.array([1.0]), dynamic=True, globalT=False),
    )
    p4 = create_inter_projection(
        kur, g2d, "theta", "V", weights=w_s, lengths=l_s, cv=4.0, dt=dt,
        coupling=mc.PreSigmoidal(H=np.array([0.1]), Q=np.array([0.5]), G=np.array([1.5]), P=np.array([1.0]), theta=np.array([0.2]), dynamic=False),
    )
    sim = MosaicSimulator(
        nets=NetworkSet(subnets=[jr, kur, g2d], projections=[p1, p2, p3, p4]),
        monitors=[monitors.TemporalAverage(period=1.0)],
        simulation_length=15.0,
        backend="cpp" if has_cpp() else "python",
    ).configure()
    rng = np.random.RandomState(123)
    ics = [rng.uniform(-0.1, 0.1, (6, 3, 1)), rng.uniform(0.0, 2.0, (1, 3, 1)), rng.uniform(-0.5, 0.5, (2, 3, 1))]
    rep = compare(sim, ics, also_cpp=has_cpp(), also_python=True)
    assert rep.passed, rep.summary()

    # Combined-mode ReducedSetFitzHughNagumo (3 modes) + 2-mode Linear + mode_map + target_scales
    dt2 = 0.05
    sj = Subnetwork(name="sj", model=models.ReducedSetFitzHughNagumo(), scheme=integrators.HeunDeterministic(dt=dt2), nnodes=3)
    m_lin = models.Linear(gamma=np.array([-0.5]))
    m_lin.number_of_modes = 2
    lin = Subnetwork(name="lin", model=m_lin, scheme=integrators.HeunDeterministic(dt=dt2), nnodes=2)
    w_sl, l_sl = _dense_to_csr([[0.3, 0.1, 0.2], [0.0, 0.4, 0.1]], 6.0)
    w_ls, l_ls = _dense_to_csr([[0.2, 0.1], [0.1, 0.3], [0.2, 0.2]], 6.0)
    p_sl = create_inter_projection(
        sj, lin, "xi", "x", weights=w_sl, lengths=l_sl, cv=4.0, dt=dt2,
        coupling=mc.Scaling(a=0.3), mode_map=np.array([[1, 0], [0, 1], [1, 1]]), target_scales=np.array([0.8]),
    )
    p_ls = create_inter_projection(
        lin, sj, "x", "xi", weights=w_ls, lengths=l_ls, cv=4.0, dt=dt2,
        coupling=mc.Linear(a=0.2), mode_map=np.array([[1, 0, 1], [0, 1, 0]]),
    )
    sim2 = MosaicSimulator(
        nets=NetworkSet(subnets=[sj, lin], projections=[p_sl, p_ls]),
        monitors=[monitors.TemporalAverage(period=0.5)],
        simulation_length=8.0,
        backend="cpp" if has_cpp() else "python",
    ).configure()
    ics2 = [rng.uniform(-0.5, 0.5, (4, 3, 3)), rng.uniform(-0.5, 0.5, (1, 2, 2))]
    rep2 = compare(sim2, ics2, also_cpp=has_cpp(), also_python=False)
    assert rep2.passed, rep2.summary()


@requires_octave
def test_per_stage_coupling_and_substep_delay_interp():
    dt = 0.1
    w = np.array([[0.0, 0.4, 0.2], [0.3, 0.0, 0.5], [0.1, 0.2, 0.0]])
    # Non-integer step delays: L / (4.0 * 0.1) = 1.75, 3.25, 2.6, ...
    tl = np.where(w > 0, np.array([[0, 0.7, 1.3], [1.04, 0, 0.5], [0.9, 1.5, 0]], float), 0.0)
    conn = Connectivity(
        weights=w, tract_lengths=tl, speed=np.array([4.0]),
        region_labels=np.array(["r0", "r1", "r2"]), centres=np.zeros((3, 3)),
    )
    conn.configure()
    ic0 = np.random.RandomState(5).uniform(-0.8, 0.8, (1, 2, 3, 1))
    sim_ps = classic_sim.Simulator(
        model=models.Generic2dOscillator(a=np.array([-1.5])),
        connectivity=conn,
        coupling=classic_coupling.Difference(a=np.array([0.15])),
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(monitors.Raw(), monitors.TemporalAverage(period=1.0)),
        initial_conditions=ic0,
        simulation_length=15.0,
        coupling_schedule="per_stage",
        backend="cpp" if has_cpp() else "python",
    ).configure()
    rep_ps = compare(sim_ps, coupling_schedule="per_stage", also_cpp=has_cpp(), also_python=False)
    assert rep_ps.passed, rep_ps.summary()

    ic_uni = np.repeat(ic0, 6, axis=0)
    sim_di = classic_sim.Simulator(
        model=models.Generic2dOscillator(a=np.array([-1.5])),
        connectivity=conn,
        coupling=classic_coupling.Linear(a=np.array([0.2])),
        integrator=integrators.HeunDeterministic(dt=dt),
        monitors=(monitors.Raw(),),
        initial_conditions=ic_uni,
        simulation_length=15.0,
        backend="cpp" if has_cpp() else "python",
    ).configure()
    for mode_str in ("linear", "cubic_hermite"):
        rep_di = compare(sim_di, delay_interp=mode_str, also_cpp=False, also_python=False)
        assert rep_di.passed, f"delay_interp={mode_str}:\n{rep_di.summary()}"
        if has_cpp():
            from tvb.simulator.backend.cpp import _cpp, ir_adapters

            ir_mode = _cpp.ir.DelayInterp.Linear if mode_str == "linear" else _cpp.ir.DelayInterp.CubicHermite
            nspec, mspecs, n_steps = ir_adapters.lower_classic_simulator(sim_di)
            nspec.projections[0].delay_interp = ir_mode
            cnet = _cpp.ir.compile_network(nspec)
            plan = _cpp.ir.plan_monitors(cnet, mspecs)
            runner = _cpp.ir.IrRunner(cnet, plan)
            runner.set_initial_state(0, np.ascontiguousarray(sim_di.current_state, dtype=np.float32))
            _, cpp_y = runner.run(n_steps)[0]
            cpp_y = np.asarray(cpp_y, dtype=float)
            [(_, oct_y)] = run(sim_di, delay_interp=mode_str)
            rel = np.abs(cpp_y.reshape(oct_y.shape) - oct_y).max() / max(np.abs(oct_y).max(), 1e-30)
            assert rel < 5e-5, f"delay_interp={mode_str}: rel err {rel:.2e}"


@requires_octave
def test_all_monitors_global_spatial_afferent_bold_bw_eeg_meg():
    dt = 0.25
    s1 = Subnetwork(name="lh", model=models.Generic2dOscillator(a=np.array([-1.5])), scheme=integrators.HeunDeterministic(dt=dt), nnodes=3, node_indices=np.array([0, 2, 4]))
    s2 = Subnetwork(name="rh", model=models.Generic2dOscillator(a=np.array([-1.2])), scheme=integrators.HeunDeterministic(dt=dt), nnodes=2, node_indices=np.array([1, 3]))
    w12, l12 = _dense_to_csr([[0.3, 0.1, 0.2], [0.2, 0.4, 0.0]], 10.0)
    w21, l21 = _dense_to_csr([[0.4, 0.1], [0.0, 0.3], [0.2, 0.2]], 10.0)
    nets = NetworkSet(
        subnets=[s1, s2],
        projections=[
            create_inter_projection(s1, s2, "V", "V", weights=w12, lengths=l12, cv=4.0, dt=dt, coupling=mc.Linear(a=0.2)),
            create_inter_projection(s2, s1, "V", "V", weights=w21, lengths=l21, cv=4.0, dt=dt, coupling=mc.Linear(a=0.2)),
        ],
    )
    sa = monitors.SpatialAverage(period=2.5)
    sa.spatial_mean = np.array([[0.5, 0.5, 0, 0, 0], [0, 0, 1 / 3, 1 / 3, 1 / 3]], dtype=float)
    mons = [
        monitors.TemporalAverage(period=2.5),
        monitors.GlobalAverage(period=2.5),
        sa,
        monitors.AfferentCoupling(),
        monitors.AfferentCouplingTemporalAverage(period=2.5),
    ]
    if has_cpp():
        mons.append(monitors.BalloonWindkessel(period=40.0, variables_of_interest=np.array([0]), drive_baseline=0.0, drive_scale=0.5))
    sim = MosaicSimulator(nets=nets, monitors=mons, simulation_length=80.0, backend="cpp" if has_cpp() else "python").configure()
    rng = np.random.RandomState(2025)
    ics = [rng.uniform(-0.8, 0.8, (2, 3, 1)), rng.uniform(-0.8, 0.8, (2, 2, 1))]
    rep = compare(sim, ics, also_cpp=has_cpp(), also_python=False)
    assert rep.passed, rep.summary()

    # EEG + MEG + Bold on single subnet
    sn = Subnetwork(name="cortex", model=models.Generic2dOscillator(a=np.array([-1.5])), scheme=integrators.HeunDeterministic(dt=dt), nnodes=5)
    w5, l5 = _dense_to_csr(
        [[0, 0.2, 0.1, 0, 0.1], [0.2, 0, 0.3, 0.1, 0], [0.1, 0.3, 0, 0.2, 0.1], [0, 0.1, 0.2, 0, 0.3], [0.1, 0, 0.1, 0.3, 0]],
        12.0,
    )
    sn.projections = [create_intra_projection(sn, "V", "V", weights=w5, lengths=l5, cv=4.0, dt=dt, coupling=mc.Linear(a=0.15))]
    gain = np.array(
        [[0.8, 0.2, -0.1, 0.3, 0.1], [-0.2, 0.7, 0.4, -0.3, 0.2], [0.1, -0.1, 0.9, 0.2, -0.4], [0.3, 0.4, -0.2, 0.6, 0.5]],
        dtype=float,
    )
    eeg = monitors.EEG(
        period=2.5,
        obsnoise=None,
        sensors=SensorsEEG(labels=np.array(["E0", "E1", "E2", "E3"]), locations=np.zeros((4, 3))),
    )
    eeg.gain = gain
    eeg.reference = "average"
    meg = monitors.MEG(period=2.5, obsnoise=None)
    meg.gain = gain[:3] * 1.5
    bold = monitors.Bold(period=40.0)
    sim_em = MosaicSimulator(
        nets=NetworkSet(subnets=[sn], projections=[]),
        monitors=[eeg, meg, bold],
        simulation_length=80.0,
        backend="cpp" if has_cpp() else "python",
    ).configure()
    rep_em = compare(sim_em, [rng.uniform(-0.8, 0.8, (2, 5, 1))], also_cpp=has_cpp(), also_python=False)
    assert rep_em.passed, rep_em.summary()


@requires_octave
@pytest.mark.parametrize("rng_mode", ["numpy", "philox"])
def test_multi_dt_and_local_recorders(rng_mode):
    if rng_mode == "philox" and not has_cpp():
        pytest.skip("rng_mode='philox' requires C++ backend when pure python lacks philox")
    dt_f, dt_s = 0.1, 0.4
    fast = Subnetwork(
        name="fast",
        model=models.Generic2dOscillator(a=np.array([-1.5])),
        scheme=integrators.HeunStochastic(
            dt=dt_f,
            noise=noise.Additive(nsig=np.array([0.001]), ntau=0.8 if rng_mode == "philox" else 0.0, noise_seed=31),
        ),
        nnodes=3,
    )
    slow = Subnetwork(
        name="slow",
        model=models.ReducedWongWang(),
        scheme=integrators.HeunStochastic(dt=dt_s, noise=noise.Additive(nsig=np.array([1e-4]), noise_seed=47)),
        nnodes=3,
    )
    fast.add_monitor(monitors.TemporalAverage(period=1.0))
    slow.add_monitor(monitors.TemporalAverage(period=1.2))
    w_fs, l_fs = _dense_to_csr([[0.4, 0.2, 0], [0, 0.3, 0.3], [0.2, 0, 0.4]], 12.0)
    w_sf, l_sf = _dense_to_csr([[0.5, 0, 0.2], [0.2, 0.5, 0], [0, 0.3, 0.4]], 16.0)
    p_fs = create_inter_projection(fast, slow, "V", "S", weights=w_fs, lengths=l_fs, cv=4.0, dt=dt_f, coupling=mc.Linear(a=0.1, b=0.01))
    p_sf = create_inter_projection(slow, fast, "S", "V", weights=w_sf, lengths=l_sf, cv=4.0, dt=dt_s, coupling=mc.Linear(a=1.5))
    sim = MosaicSimulator(
        nets=NetworkSet(subnets=[fast, slow], projections=[p_fs, p_sf]),
        monitors=[monitors.Raw(), monitors.TemporalAverage(period=1.2)],
        simulation_length=24.0,
        backend="cpp" if has_cpp() else "numpy_ref",
        rng_mode=rng_mode,
    ).configure()
    rng = np.random.RandomState(99)
    ics = [rng.uniform(-0.8, 0.8, (2, 3, 1)), rng.uniform(0.1, 0.3, (1, 3, 1))]
    rep = compare(sim, ics, also_cpp=has_cpp(), also_python=False)
    assert rep.passed, rep.summary()
    assert any(m.kind == "slow:TemporalAverage" for m in rep.monitors)


@requires_octave
def test_surface_local_connectivity_and_roi_projection():
    dt = 0.1
    n_verts, n_rois = 6, 3
    rm = np.array([0, 0, 1, 1, 2, 2], dtype=int)
    lc_mat = sp.csr_matrix([
        [0.0, 0.2, 0.0, 0.0, 0.0, 0.0],
        [0.2, 0.0, 0.1, 0.0, 0.0, 0.0],
        [0.0, 0.1, 0.0, 0.2, 0.0, 0.0],
        [0.0, 0.0, 0.2, 0.0, 0.1, 0.0],
        [0.0, 0.0, 0.0, 0.1, 0.0, 0.2],
        [0.0, 0.0, 0.0, 0.0, 0.2, 0.0],
    ])
    lcp = LocalConnectivityProjection(
        matrix=lc_mat, coupling_strength=np.array([0.5]), region_mapping=rm, n_rois=n_rois, n_vertices=n_verts
    )
    sn = Subnetwork(
        name="surf",
        model=models.Generic2dOscillator(a=np.array([-1.5])),
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=n_verts,
        local_connectivity=lcp,
        surface_region_mapping=rm,
        n_rois=n_rois,
        n_vertices=n_verts,
    )
    w_roi, l_roi = _dense_to_csr([[0.0, 0.4, 0.2], [0.3, 0.0, 0.5], [0.2, 0.1, 0.0]], 12.0)
    sn.projections = [create_intra_projection(sn, "V", "V", weights=w_roi, lengths=l_roi, cv=4.0, dt=dt, coupling=mc.Linear(a=0.15))]
    sim = MosaicSimulator(
        nets=NetworkSet(subnets=[sn], projections=[]),
        monitors=[monitors.TemporalAverage(period=1.0)],
        simulation_length=15.0,
        backend="cpp" if has_cpp() else "python",
    ).configure()
    rng = np.random.RandomState(77)
    ics = [rng.uniform(-0.8, 0.8, (2, n_verts, 1))]
    rep = compare(sim, ics, also_cpp=has_cpp(), also_python=True)
    assert rep.passed, rep.summary()


@requires_octave
@pytest.mark.parametrize("activation", ["tanh", "silu", "leaky_relu", "softplus", "elu"])
def test_neural_ode_activations_and_conditioning_parity(activation):
    n_nodes, n_sv, n_c, n_lc = 3, 2, 1, 2
    in_dim = n_sv + n_c + n_lc + 1  # +1 conditioning param

    class NeuralODE(models.Model):
        _ui_name = "NeuralODE"
        state_variables = ("a", "b")
        variables_of_interest = ("a", "b")
        state_variable_range = {"a": [-1.0, 1.0], "b": [-1.0, 1.0]}
        cvar = np.array([0], dtype=int)
        stvar = np.array([0], dtype=int)
        coupling_terms = ("c_0",)
        number_of_modes = 1
        nvar = 2
        _nvar = 2
        _nintvar = 2
        state_variable_dfuns = {}
        layer_dims = (in_dim, 4, 2)
        leaky_slope = 0.05
        n_cvar = 1
        n_lc_channels = n_lc
        in_mean = np.zeros(in_dim)
        in_inv_std = np.full(in_dim, 0.5)
        out_scale = np.full(2, 0.2)
        out_bias = np.array([0.01, -0.02])
        param_names = ("p0",)

        def __init__(self, **kw):
            super().__init__(**kw)
            self.activation = activation

        def configure(self):
            return self

        def unpack_layers(self):
            rng = np.random.RandomState(7)
            w1 = rng.normal(0.0, 0.3, (4, in_dim))
            b1 = rng.normal(0.0, 0.1, (4,))
            w2 = rng.normal(0.0, 0.3, (2, 4))
            b2 = rng.normal(0.0, 0.1, (2,))
            return [(w1, b1), (w2, b2)]

        def pack_conditioning_params(self, nn):
            return np.linspace(0.1, 0.3, nn).reshape(nn, 1)

        def dfun(self, state_variables, coupling, local_coupling=0.0):
            return np.zeros_like(state_variables)

    rm = np.array([0, 0, 1], dtype=int)
    lc_mat = sp.csr_matrix([[0.0, 0.2, 0.0], [0.2, 0.0, 0.1], [0.0, 0.1, 0.0]])
    lcp = LocalConnectivityProjection(
        matrix=lc_mat, coupling_strength=np.array([0.4]), region_mapping=rm, n_rois=2, n_vertices=n_nodes
    )
    sn = Subnetwork(
        name="nod",
        model=NeuralODE(),
        scheme=integrators.HeunDeterministic(dt=0.1),
        nnodes=n_nodes,
        local_connectivity=lcp,
        surface_region_mapping=rm,
        n_rois=2,
        n_vertices=n_nodes,
    )
    w_r, l_r = _dense_to_csr([[0.0, 0.3], [0.4, 0.0]], 4.0)
    sn.projections = [create_intra_projection(sn, "a", "a", weights=w_r, lengths=l_r, cv=4.0, dt=0.1, coupling=mc.Linear(a=0.2))]
    sim = MosaicSimulator(
        nets=NetworkSet(subnets=[sn], projections=[]),
        monitors=[monitors.Raw()],
        simulation_length=1.0,
        backend="numpy_ref",
    ).configure()
    ic = [np.linspace(-0.3, 0.4, n_sv * n_nodes).reshape(n_sv, n_nodes, 1)]
    rep = compare(sim, ic, also_cpp=False, also_python=False)
    assert rep.passed, f"activation={activation}:\n{rep.summary()}"
