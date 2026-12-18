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
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software Foundation,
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

"""Comprehensive tests for the headless ``tvb.simulator.bifurcation`` package."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import warnings

import numpy as np
import pytest

from tvb.basic.neotraits.api import NArray, Range
from tvb.simulator import models
from tvb.simulator.models.base import Model
from tvb.simulator.bifurcation import (
    HAS_CPP,
    BifurcationBranch,
    BifurcationDiagram,
    Equilibrium,
    PhaseResponseCurve,
    SpecialPoint,
    compute_prc,
    continue_codim2,
    continue_custom,
    continue_equilibria,
    continue_limit_cycles,
    export_diagram_tikz,
    find_equilibria,
    plot_diagram,
)


class _CustomHopfModel(Model):
    """Minimal pure-Python custom TVB Model subclass (supercritical Hopf normal form)."""

    a = NArray(
        label="a",
        default=np.array([-0.5]),
        domain=Range(lo=-2.0, hi=2.0, step=0.05),
    )
    omega = NArray(
        label="omega",
        default=np.array([1.5]),
        domain=Range(lo=0.1, hi=5.0, step=0.1),
    )

    state_variable_range = {
        "x": np.array([-2.0, 2.0]),
        "y": np.array([-2.0, 2.0]),
    }
    variables_of_interest = ("x", "y")
    state_variables = ("x", "y")
    _nvar = 2
    cvar = np.array([0], dtype=np.int32)

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        x = state_variables[0, :]
        y = state_variables[1, :]
        c0 = coupling[0, :]
        r2 = x * x + y * y
        dx = self.a * x - self.omega * y - x * r2 + c0
        dy = self.omega * x + self.a * y - y * r2
        return np.array([dx, dy])


# ---------------------------------------------------------------------------
# Package hygiene & headless guarantees
# ---------------------------------------------------------------------------


def test_no_anywidget_dependency():
    """Importing tvb.simulator.bifurcation in a clean Python process must never pull in anywidget."""
    code = (
        "import sys; "
        "import tvb.simulator.bifurcation as bif; "
        "assert 'anywidget' not in sys.modules, 'anywidget was imported'; "
        "assert bif.HAS_CPP is True"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Subprocess failed:\n{res.stdout}\n{res.stderr}"
    assert HAS_CPP is True


# ---------------------------------------------------------------------------
# find_equilibria across built-in C++ models and custom Python Model
# ---------------------------------------------------------------------------


def test_find_equilibria_suphopf():
    m = models.SupHopf(a=np.array([-0.5]), omega=np.array([2.0]))
    eqs = find_equilibria(m)
    assert len(eqs) == 1
    ep = eqs[0]
    assert isinstance(ep, Equilibrium)
    assert ep.model_name == "SupHopf"
    assert ep.state_names == ("x", "y")
    assert np.allclose(ep.state, [0.0, 0.0], atol=1e-10)
    assert ep.residual_norm < 1e-10
    assert ep.stable is True
    assert ep.stability == "stable_focus"
    assert np.allclose(np.sort(ep.eigenvalues.real), [-0.5, -0.5], atol=1e-7)
    assert np.allclose(np.sort(np.abs(ep.eigenvalues.imag)), [2.0, 2.0], atol=1e-7)


def test_find_equilibria_montbrio_pazo_roxin():
    m = models.MontbrioPazoRoxin()
    eqs = find_equilibria(m)
    assert len(eqs) == 3
    assert sum(ep.stable for ep in eqs) == 2
    assert sum(ep.stability == "saddle" for ep in eqs) == 1
    for ep in eqs:
        assert ep.residual_norm < 1e-10
        assert ep.state[0] >= -1e-6  # r >= 0 boundary


def test_find_equilibria_wilson_cowan():
    m = models.WilsonCowan()
    eqs = find_equilibria(m)
    assert len(eqs) == 3
    assert sum(ep.stable for ep in eqs) == 2
    for ep in eqs:
        assert ep.residual_norm < 1e-10


def test_find_equilibria_jansen_rit_6d():
    m = models.JansenRit(v0=np.array([6.0]))
    eqs = find_equilibria(m)
    assert len(eqs) >= 1
    for ep in eqs:
        assert ep.state.shape == (6,)
        assert ep.state_names == ("y0", "y1", "y2", "y3", "y4", "y5")
        assert ep.residual_norm < 1e-10
        # Derivative states y3, y4, y5 vanish identically at equilibria
        assert np.allclose(ep.state[3:], 0.0, atol=1e-10)


def test_find_equilibria_zerlaut_first_order_5d():
    m_silent = models.ZerlautAdaptationFirstOrder()
    eqs = find_equilibria(m_silent)
    assert len(eqs) >= 1
    assert eqs[0].state.shape == (5,)
    assert eqs[0].residual_norm < 1e-10
    assert eqs[0].state[0] >= -1e-6 and eqs[0].state[1] >= -1e-6

    m_driven = models.ZerlautAdaptationFirstOrder(
        external_input_ex_ex=np.array([0.005]),
        external_input_in_ex=np.array([0.005]),
    )
    eqs_driven = find_equilibria(m_driven)
    assert len(eqs_driven) >= 1
    assert eqs_driven[0].state[0] > 0.0
    assert eqs_driven[0].residual_norm < 1e-10


def test_find_equilibria_epileptor_6d():
    m = models.Epileptor()
    eqs = find_equilibria(m)
    assert len(eqs) >= 1
    for ep in eqs:
        assert ep.state.shape == (6,)
        assert ep.residual_norm < 1e-10


def test_find_equilibria_custom_model_subclass():
    m = _CustomHopfModel(a=np.array([-0.4]), omega=np.array([1.5]))
    eqs = find_equilibria(m)
    assert len(eqs) == 1
    ep = eqs[0]
    assert ep.model_name == "_CustomHopfModel"
    assert np.allclose(ep.state, [0.0, 0.0], atol=1e-9)
    assert ep.stable is True
    assert ep.stability == "stable_focus"
    assert np.allclose(ep.eigenvalues.real, [-0.4, -0.4], atol=1e-5)
    assert np.allclose(np.sort(np.abs(ep.eigenvalues.imag)), [1.5, 1.5], atol=1e-5)


# ---------------------------------------------------------------------------
# continue_equilibria (bidirectional & unidirectional)
# ---------------------------------------------------------------------------


def test_continue_equilibria_suphopf_bidirectional_and_unidirectional():
    m = models.SupHopf(a=np.array([-0.5]), omega=np.array([1.0]))

    br_bi = continue_equilibria(m, "a", lim=(-1.0, 1.0), ds=0.05, bidirectional=True)
    assert isinstance(br_bi, BifurcationBranch)
    assert br_bi.kind == "EP"
    assert br_bi.param_names == ("a",)
    assert br_bi.param1.min() <= -0.95
    assert br_bi.param1.max() >= 0.95
    hbs = br_bi.special_points("HB")
    assert len(hbs) == 1
    assert abs(hbs[0].param1 - 0.0) < 1e-4
    # Stable for a < 0, unstable for a > 0
    neg_mask = br_bi.param1 < -0.1
    pos_mask = br_bi.param1 > 0.1
    assert np.all(br_bi.stable[neg_mask])
    assert np.all(~br_bi.stable[pos_mask])

    br_uni = continue_equilibria(
        m, "a", lim=(-1.0, 1.0), ds=0.05, bidirectional=False, uz=[0.5]
    )
    assert br_uni.param1[0] == pytest.approx(-0.5, abs=1e-5)
    assert br_uni.param1.max() >= 0.95
    assert len(br_uni.special_points("HB")) == 1
    uzs = br_uni.special_points("UZ")
    assert any(abs(sp.param1 - 0.5) < 1e-3 for sp in uzs)


def test_continue_equilibria_montbrio_pazo_roxin_folds():
    m = models.MontbrioPazoRoxin()
    eqs = find_equilibria(m)
    br = continue_equilibria(
        m,
        "eta",
        start=eqs[0],
        lim=(-10.0, 2.0),
        ds=0.05,
        nmx=500,
        bidirectional=True,
    )
    lps = sorted(sp.param1 for sp in br.special_points("LP"))
    assert len(lps) == 2
    assert lps[0] == pytest.approx(-5.7435, abs=5e-3)
    assert lps[1] == pytest.approx(-3.1361, abs=5e-3)


def test_continue_equilibria_jansen_rit_grimbert_faugeras():
    m = models.JansenRit(v0=np.array([6.0]), mu=np.array([0.05]))
    br = continue_equilibria(
        m,
        "mu",
        lim=(-0.2, 0.5),
        ds=0.05,
        dsmax=1.0,
        nmx=800,
        bidirectional=True,
    )
    lps = [sp.param1 for sp in br.special_points("LP")]
    hbs = [sp.param1 for sp in br.special_points("HB")]
    assert any(abs(p - 0.11359) < 2e-3 for p in lps), f"LP not found in {lps}"
    assert any(abs(p - 0.08983) < 2e-3 for p in hbs), f"HB1 not found in {hbs}"
    assert any(abs(p - 0.31570) < 2e-3 for p in hbs), f"HB2 not found in {hbs}"


def test_continue_equilibria_wilson_cowan():
    m = models.WilsonCowan()
    br = continue_equilibria(
        m, "P", lim=(-2.0, 5.0), ds=0.05, dsmax=0.2, nmx=500, bidirectional=True
    )
    assert len(br) > 10
    lps = sorted(sp.param1 for sp in br.special_points("LP"))
    assert len(lps) == 2
    assert lps[0] < 0.0 < lps[1]


def test_continue_equilibria_zerlaut_first_order():
    m = models.ZerlautAdaptationFirstOrder(
        external_input_ex_ex=np.array([0.005]),
        external_input_in_ex=np.array([0.005]),
    )
    br = continue_equilibria(
        m,
        "external_input_ex_ex",
        lim=(0.0, 0.02),
        ds=0.002,
        dsmax=0.01,
        nmx=200,
        bidirectional=True,
    )
    assert len(br) > 5
    assert br.param1.min() <= 0.005
    assert br.param1.max() >= 0.005


# ---------------------------------------------------------------------------
# continue_limit_cycles
# ---------------------------------------------------------------------------


def test_continue_limit_cycles_suphopf_amplitude_and_period():
    omega = 2.0
    m = models.SupHopf(a=np.array([-0.5]), omega=np.array([omega]))
    ep_br = continue_equilibria(m, "a", lim=(-1.0, 1.5), ds=0.05, bidirectional=False)
    hb = ep_br.special_points("HB")[0]

    lc_br = continue_limit_cycles(
        m, hb, lim=(-1.0, 1.5), ds=0.05, dsmax=0.15, nmx=200
    )
    assert lc_br.kind == "LC"
    assert lc_br.is_lc is True
    assert lc_br.u_min is not None
    assert lc_br.period is not None
    assert len(lc_br) >= 5

    # Check theoretical amplitude sqrt(a) and period 2*pi/omega for a > 0.2
    mask = lc_br.param1 > 0.2
    assert np.any(mask)
    expected_amp = np.sqrt(lc_br.param1[mask])
    assert np.allclose(lc_br.u[mask, 0], expected_amp, rtol=1e-2)
    assert np.allclose(lc_br.u_min[mask, 0], -expected_amp, rtol=1e-2)
    assert np.allclose(lc_br.period[mask], 2.0 * math.pi / omega, rtol=1e-3)
    assert np.all(lc_br.stable[mask])


def test_continue_limit_cycles_jansen_rit_alpha_and_stop_period():
    m = models.JansenRit(v0=np.array([6.0]), mu=np.array([0.05]))
    ep_br = continue_equilibria(
        m, "mu", lim=(-0.2, 0.5), ds=0.05, dsmax=1.0, nmx=800, bidirectional=True
    )
    hbs_pos = sorted(
        [sp for sp in ep_br.special_points("HB") if sp.param1 > 0.05],
        key=lambda sp: sp.param1,
    )
    assert len(hbs_pos) >= 1
    hb_alpha = hbs_pos[0]

    lc_br = continue_limit_cycles(
        m, hb_alpha, lim=(0.0, 0.5), ds=0.05, dsmax=1.0, nmx=200
    )
    assert len(lc_br) > 10
    assert lc_br.period is not None
    freqs_hz = 1000.0 / lc_br.period[lc_br.period > 0.0]
    median_freq = float(np.median(freqs_hz))
    assert 9.5 <= median_freq <= 12.0
    # Upper and lower envelopes must separate for non-trivial oscillations
    assert float(np.max(lc_br.u[:, 1] - lc_br.u_min[:, 1])) > 0.2
    assert float(np.max(lc_br.u[:, 2] - lc_br.u_min[:, 2])) > 1.0

    # Test stop_period on the negative-mu HB that approaches a homoclinic orbit
    hbs_neg = [sp for sp in ep_br.special_points("HB") if sp.param1 < 0.0]
    assert hbs_neg, "Expected a negative-mu Hopf bifurcation on the JansenRit branch"
    lc_hom = continue_limit_cycles(
        m,
        hbs_neg[0],
        lim=(-0.2, 0.5),
        ds=0.05,
        dsmax=1.0,
        nmx=300,
        stop_period=500.0,
    )
    assert lc_hom.period is not None
    assert float(np.max(lc_hom.period)) < 2000.0


# ---------------------------------------------------------------------------
# continue_codim2 (MontbrioPazoRoxin LP2 -> CP)
# ---------------------------------------------------------------------------


def test_continue_codim2_mpr_cusp():
    m = models.MontbrioPazoRoxin()
    eqs = find_equilibria(m)
    ep_br = continue_equilibria(
        m, "eta", start=eqs[0], lim=(-10.0, 2.0), ds=0.05, nmx=500
    )
    lp = ep_br.special_points("LP")[0]

    lp2_br = continue_codim2(
        m,
        lp,
        ("eta", "J"),
        lim=((-10.0, 2.0), (0.0, 30.0)),
        ds=0.05,
        nmx=400,
        bidirectional=True,
    )
    assert lp2_br.kind == "LP2"
    assert lp2_br.is_2d is True
    assert lp2_br.param_names == ("eta", "J")
    assert lp2_br.param2 is not None
    cps = lp2_br.special_points("CP")
    assert len(cps) >= 1
    cp = cps[0]
    assert cp.param1 == pytest.approx(-1.732, abs=0.05)
    assert cp.param2 == pytest.approx(7.796, abs=0.1)

    # Also verify swapped parameter ordering ("J", "eta") aligns outputs cleanly
    lp2_swapped = continue_codim2(
        m, lp, ("J", "eta"), lim=((0.0, 30.0), (-10.0, 2.0)), ds=0.05, nmx=400
    )
    assert lp2_swapped.param_names == ("J", "eta")
    cps_sw = lp2_swapped.special_points("CP")
    assert len(cps_sw) >= 1
    assert cps_sw[0].param1 == pytest.approx(7.796, abs=0.1)
    assert cps_sw[0].param2 == pytest.approx(-1.732, abs=0.05)


# ---------------------------------------------------------------------------
# Observables, plotting, TikZ export, and JSON round-trip
# ---------------------------------------------------------------------------


def test_observable_plot_tikz_and_json_roundtrip(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Build a 1D JansenRit diagram (EP + LC)
    m = models.JansenRit(v0=np.array([6.0]), mu=np.array([0.05]))
    ep_br = continue_equilibria(
        m, "mu", lim=(-0.2, 0.5), ds=0.05, dsmax=1.0, nmx=800, bidirectional=True
    )
    hb_pos = sorted(
        [sp for sp in ep_br.special_points("HB") if sp.param1 > 0.05],
        key=lambda sp: sp.param1,
    )[0]
    lc_br = continue_limit_cycles(
        m, hb_pos, lim=(0.0, 0.5), ds=0.05, dsmax=1.0, nmx=120
    )

    # Observable expressions: VOI string, index, name, L2, callable
    voi_diff = ep_br.observable("y1 - y2")
    assert np.allclose(voi_diff, ep_br.u[:, 1] - ep_br.u[:, 2])
    assert np.allclose(ep_br.observable("y1"), ep_br.u[:, 1])
    assert np.allclose(ep_br.observable(0), ep_br.u[:, 0])
    assert np.allclose(ep_br.observable("L2"), np.linalg.norm(ep_br.u, axis=1))
    assert np.allclose(
        ep_br.observable(lambda u: 2.0 * u[:, 1] - u[:, 2]),
        2.0 * ep_br.u[:, 1] - ep_br.u[:, 2],
    )
    with pytest.raises(ValueError, match="Unknown state variable"):
        ep_br.observable("nonexistent_var - y2")

    diag = BifurcationDiagram(model_name="JansenRit")
    diag.add(ep_br).add(lc_br)
    assert len(diag.branches) == 2
    assert len(diag.special_points("HB")) >= 2

    # Headless Matplotlib 1D plot
    ax = diag.plot(observable="y1 - y2")
    assert ax.get_xlabel() == "mu"
    assert ax.get_ylabel() == "y1 - y2"
    png_path = tmp_path / "jr_1d.png"
    ax.figure.savefig(png_path)
    assert png_path.exists() and png_path.stat().st_size > 0
    plt.close(ax.figure)

    # TikZ 1D export (both string and file)
    tex_path = tmp_path / "jr_1d.tex"
    tex = diag.to_tikz(path=tex_path, observable="y1 - y2")
    assert r"\begin{tikzpicture}" in tex
    assert r"\begin{axis}" in tex
    assert r"\addplot" in tex
    assert "y1 - y2" in tex
    assert tex_path.read_text(encoding="utf-8") == tex

    # Fragment mode (standalone=False)
    frag = export_diagram_tikz(diag, observable="y1 - y2", standalone=False)
    assert r"\documentclass" not in frag
    assert r"\begin{tikzpicture}" in frag

    # 2D plot & TikZ export on MPR LP2
    m2 = models.MontbrioPazoRoxin()
    ep2 = continue_equilibria(m2, "eta", lim=(-10.0, 2.0), ds=0.05, nmx=400)
    lp2 = continue_codim2(
        m2, ep2.special_points("LP")[0], ("eta", "J"), lim=(-10.0, 2.0), ds=0.05, nmx=250
    )
    diag2 = BifurcationDiagram(model_name="MontbrioPazoRoxin").add(lp2)
    ax2 = plot_diagram(diag2)
    assert ax2.get_xlabel() == "eta"
    assert ax2.get_ylabel() == "J"
    plt.close(ax2.figure)

    tex2 = diag2.to_tikz()
    assert r"\begin{tikzpicture}" in tex2
    assert "eta" in tex2 and "J" in tex2
    assert "CP" in tex2

    # JSON serialization round-trip
    payload = diag.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["model_name"] == "JansenRit"
    assert len(decoded["branches"]) == 2
    assert decoded["branches"][0]["kind"] == "EP"
    assert decoded["branches"][1]["kind"] == "LC"
    assert len(decoded["special_points"]) >= 2

    eq_payload = find_equilibria(m)[0].to_dict()
    assert json.loads(json.dumps(eq_payload))["model_name"] == "JansenRit"


# ---------------------------------------------------------------------------
# Coupling pinning, continue_custom, custom Model fallback, validation, hygiene
# ---------------------------------------------------------------------------


def test_coupling_pinning_shifts_equilibria():
    m = models.SupHopf(a=np.array([-1.0]), omega=np.array([0.0]))
    # dx/dt = -x - x*(x^2 + y^2) + c0 -> for c0 = 2, x^3 + x = 2 => x = 1, y = 0
    eqs_zero = find_equilibria(m, coupling=[0.0, 0.0])
    eqs_coupled = find_equilibria(m, coupling=[2.0, 0.0])
    assert np.allclose(eqs_zero[0].state, [0.0, 0.0], atol=1e-10)
    assert np.allclose(eqs_coupled[0].state, [1.0, 0.0], atol=1e-9)

    br_coupled = continue_equilibria(
        m, "a", lim=(-2.0, 0.5), ds=0.05, coupling=[2.0, 0.0]
    )
    assert len(br_coupled) > 5
    # With nonzero forcing c0=2, equilibrium x is strictly positive along the branch
    assert np.all(br_coupled.u[:, 0] > 0.5)


def test_continue_custom_ode():
    # Fold / saddle-node normal form: du/dt = p0 - u^2
    def rhs(u, par):
        return np.array([par[0] - u[0] ** 2], dtype=np.float64)

    def jac(u, par):
        dfdu = np.array([[-2.0 * u[0]]], dtype=np.float64)
        dfdp = np.array([[1.0]], dtype=np.float64)
        return dfdu, dfdp

    br = continue_custom(
        1,
        rhs,
        start_u=[1.0],
        start_params={"mu": 1.0},
        lim=(-1.0, 2.0),
        jac=jac,
        ds=-0.05,
        nmx=200,
    )
    assert isinstance(br, BifurcationBranch)
    assert br.param_names == ("mu",)
    lps = br.special_points("LP")
    assert len(lps) == 1
    assert abs(lps[0].param1 - 0.0) < 1e-4
    assert abs(lps[0].state[0] - 0.0) < 1e-4


def test_custom_model_subclass_continuation_fallback():
    m = _CustomHopfModel(a=np.array([-0.5]), omega=np.array([1.5]))
    ep_br = continue_equilibria(m, "a", lim=(-1.0, 1.0), ds=0.05, bidirectional=True)
    hbs = ep_br.special_points("HB")
    assert len(hbs) == 1
    assert abs(hbs[0].param1 - 0.0) < 1e-3

    lc_br = continue_limit_cycles(m, hbs[0], lim=(-1.0, 1.0), ds=0.05, nmx=120)
    assert lc_br.kind == "LC"
    assert len(lc_br) > 5
    mask = lc_br.param1 > 0.2
    assert np.any(mask)
    assert np.allclose(lc_br.u[mask, 0], np.sqrt(lc_br.param1[mask]), rtol=2e-2)
    assert np.allclose(lc_br.period[mask], 2.0 * math.pi / 1.5, rtol=1e-2)


def test_discrete_and_unknown_parameter_rejection():
    wc = models.WilsonCowan()
    with pytest.raises(ValueError, match="discrete/boolean"):
        continue_equilibria(wc, "shift_sigmoid")

    ep = models.Epileptor()
    with pytest.raises(ValueError, match="discrete/boolean"):
        continue_equilibria(ep, "modification")

    hop = models.Hopfield()
    with pytest.raises(ValueError, match="discrete/boolean"):
        continue_equilibria(hop, "dynamic")

    sh = models.SupHopf()
    with pytest.raises(ValueError, match="Unknown continuation parameter"):
        continue_equilibria(sh, "does_not_exist")


def test_zero_fort_files_created_in_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = models.SupHopf(a=np.array([-0.5]), omega=np.array([1.0]))
    ep_br = continue_equilibria(m, "a", lim=(-1.0, 1.0), ds=0.05, bidirectional=True)
    hb = ep_br.special_points("HB")[0]
    _ = continue_limit_cycles(m, hb, lim=(-1.0, 1.0), ds=0.05, nmx=100)

    fort_files = list(tmp_path.glob("fort.*"))
    assert fort_files == [], f"Unexpected AUTO Fortran files in CWD: {fort_files}"


def test_default_lim_lc_restart_multimode_and_codim3():
    # Default lim=None uses model trait domain; LC restart continues with isw=1
    sh = models.SupHopf()
    br = continue_equilibria(sh, "a")
    assert len(br) > 5
    hb = br.special_points("HB")[0]
    lc1 = continue_limit_cycles(sh, hb, lim=(-1.0, 0.5), ds=0.05, nmx=50)
    ep_lc = lc1.special_points("EP")[-1]
    lc2 = continue_limit_cycles(sh, ep_lc, lim=(-1.0, 1.5), ds=0.05, nmx=50)
    assert lc2.param1.max() > lc1.param1.max() + 0.2

    # Multi-mode ReducedSetFitzHughNagumo (4 svars x 3 modes = 12D)
    rs = models.ReducedSetFitzHughNagumo()
    eqs_rs = find_equilibria(rs, n_starts=16)
    assert len(eqs_rs) >= 1
    assert eqs_rs[0].state.shape == (12,)
    assert eqs_rs[0].residual_norm < 1e-10

    # EpileptorCodim3 with great-arc derived parameter packing
    ec3 = models.EpileptorCodim3()
    eqs_ec3 = find_equilibria(ec3, n_starts=32)
    assert len(eqs_ec3) >= 1
    assert eqs_ec3[0].state.shape == (3,)
    assert eqs_ec3[0].residual_norm < 1e-10


def test_missing_cpp_proxy_error_message():
    from tvb.simulator.bifurcation._ext import _MissingCppModule

    proxy = _MissingCppModule()
    with pytest.raises(RuntimeError, match="tvb.simulator.bifurcation requires"):
        proxy.bifurcation.continue_node()


# ---------------------------------------------------------------------------
# Wave 2A regression tests
# ---------------------------------------------------------------------------


def test_kionex_continuous_float_traits_not_rejected():
    """KIonEx Cm, tau_n, Vstar declare float64 traits (even with int default arrays)."""
    kion = models.KIonEx()
    eqs = find_equilibria(kion, n_starts=32)
    assert eqs
    for pname, lo, hi in [("Cm", 0.5, 2.0), ("tau_n", 2.0, 6.0), ("Vstar", -40.0, -20.0)]:
        br = continue_equilibria(
            kion, pname, start=eqs[0], lim=(lo, hi), ds=0.05, nmx=25, bidirectional=False
        )
        assert len(br) >= 2
        assert br.param_names == (pname,)


@pytest.mark.parametrize(
    ("kind", "itp"),
    [("CP", 22), ("BT", 23), ("GH", 33), ("ZH", 31), ("HH", 34)],
)
def test_codim2_points_rejected_by_continue_codim2_and_limit_cycles(kind, itp):
    """Codim-2 points must not be misclassified via itp % 10."""
    m = models.MontbrioPazoRoxin()
    fake_sp = SpecialPoint(
        lab=1,
        itp=itp,
        kind=kind,
        param1=-1.7,
        param2=7.8,
        period=None,
        state=np.array([0.3, -0.5]),
        param_names=("eta", "J"),
        state_names=("r", "V"),
        _restart={"lab": 1, "itp": itp, "ty": kind, "has_mesh": False},
    )
    with pytest.raises(ValueError, match="codim-2"):
        continue_codim2(m, fake_sp, ("eta", "J"))
    with pytest.raises(ValueError, match="codim-2"):
        continue_limit_cycles(m, fake_sp, param="eta")


def test_continue_limit_cycles_rejects_non_hopf_non_mesh():
    m = models.MontbrioPazoRoxin()
    ep_br = continue_equilibria(m, "eta", lim=(-10.0, 2.0), ds=0.05, nmx=200)
    lp = ep_br.special_points("LP")[0]
    with pytest.raises(ValueError, match="Hopf|mesh"):
        continue_limit_cycles(m, lp)

    for kind, itp in [("EP", 9), ("MX", -1)]:
        sp = SpecialPoint(
            lab=1,
            itp=itp,
            kind=kind,
            param1=-5.0,
            param2=None,
            period=None,
            state=np.array([0.1, -1.0]),
            param_names=("eta",),
            state_names=("r", "V"),
            _restart={"lab": 1, "itp": itp, "ty": kind, "has_mesh": False},
        )
        with pytest.raises(ValueError, match="Hopf|mesh"):
            continue_limit_cycles(m, sp)


def test_continue_codim2_param_validation_swapped_restart_and_2d_lim():
    m = models.MontbrioPazoRoxin()
    ep_br = continue_equilibria(m, "eta", lim=(-10.0, 2.0), ds=0.05, nmx=400)
    lp = ep_br.special_points("LP")[0]

    # Reject unrelated parameter pair that does not contain from_point.param_names[0]
    with pytest.raises(ValueError, match="not in params"):
        continue_codim2(m, lp, ("J", "Delta"), nmx=50)

    # Swapped branch preserves swapped par[0]/par[1] and par1/par2 inside _restart
    lp2_sw = continue_codim2(
        m,
        lp,
        ("J", "eta"),
        lim=(None, (-10.0, 2.0)),
        ds=0.05,
        nmx=300,
    )
    assert lp2_sw.param_names == ("J", "eta")
    cps_sw = lp2_sw.special_points("CP")
    assert cps_sw
    cp = cps_sw[0]
    assert cp._restart["par1"] == pytest.approx(cp.param1)
    assert cp._restart["par2"] == pytest.approx(cp.param2)
    assert float(cp._restart["par"][0]) == pytest.approx(cp.param1)
    assert float(cp._restart["par"][1]) == pytest.approx(cp.param2)

    # Test 2D lim with (pair, None) and NumPy 1D arrays
    lp2_a = continue_codim2(
        m, lp, ("eta", "J"), lim=((-10.0, 2.0), None), ds=0.05, nmx=100, bidirectional=False
    )
    assert len(lp2_a) >= 2
    lp2_np = continue_codim2(
        m,
        lp,
        ("eta", "J"),
        lim=(np.array([-10.0, 2.0]), np.array([0.0, 30.0])),
        ds=0.05,
        nmx=100,
        bidirectional=False,
    )
    assert len(lp2_np) >= 2


def test_diagram_to_widget_with_params_none():
    sh = models.SupHopf(a=np.array([-0.5]), omega=np.array([1.0]))
    ep = continue_equilibria(sh, "a", lim=(-1.0, 1.0), ds=0.05, nmx=50)
    diag = BifurcationDiagram(model_name="SupHopf", branches=[ep], params={"a": -0.5})
    w_none = diag.to_widget(params=None)
    assert w_none.model_name == "SupHopf"
    assert w_none.params["a"] == pytest.approx(-0.5)
    w_empty = diag.to_widget(params={})
    assert w_empty.params["a"] == pytest.approx(-0.5)


def test_reentrancy_invalid_cpp_config_and_callback_valueerror():
    sh = models.SupHopf()
    with pytest.raises(ValueError, match="nmx"):
        continue_equilibria(sh, "a", bidirectional=False, nmx=0)
    with pytest.raises(ValueError, match="ncol"):
        continue_equilibria(sh, "a", bidirectional=False, ncol=9)
    with pytest.raises(ValueError, match="icp"):
        continue_equilibria(sh, "a", bidirectional=False, icp=[999])

    def bad_rhs(u, par):
        raise ValueError("custom callback boom")

    with pytest.raises(ValueError, match="custom callback boom"):
        continue_custom(1, bad_rhs, [0.0], [0.0], lim=(-1.0, 1.0), nmx=10)

    def reentrant_rhs(u, par):
        continue_equilibria(sh, "a", bidirectional=False, nmx=5)
        return np.array([par[0] - u[0] ** 2], dtype=np.float64)

    with pytest.raises(RuntimeError, match="re-entrant"):
        continue_custom(1, reentrant_rhs, [1.0], [1.0], lim=(-1.0, 1.0), nmx=10)


def test_continue_custom_hb2_kind_inference():
    """continue_custom 2D restart from an HB SpecialPoint sets kind='HB2'."""
    def hopf_rhs(u, par):
        x, y = float(u[0]), float(u[1])
        a, omega = float(par[0]), float(par[1])
        r2 = x * x + y * y
        return np.array([a * x - omega * y - x * r2, omega * x + a * y - y * r2])

    ep_br = continue_custom(
        2,
        hopf_rhs,
        start_u=[0.0, 0.0],
        start_params={"a": -0.5, "omega": 1.0},
        lim=(-1.0, 1.0),
        ds=0.05,
        nmx=100,
    )
    hbs = ep_br.special_points("HB")
    assert hbs
    hb2_br = continue_custom(
        2,
        hopf_rhs,
        start_u=None,
        start_params={"a": 0.0, "omega": 1.0},
        lim=(-1.0, 1.0),
        restart_sp=hbs[0],
        ips=1,
        isw=2,
        icp=[0, 1],
        ds=0.05,
        nmx=40,
    )
    assert hb2_br.kind == "HB2"
    assert hb2_br.is_2d is True


def test_tikz_complete_latex_escaping_and_nonfinite_filtering():
    br = BifurcationBranch(
        kind="EP",
        param_names=("p_$%&'_{}^~\\x",),
        state_names=("u_1",),
        param1=np.array([0.0, np.nan, 1.0, 2.0]),
        param2=None,
        period=None,
        u=np.array([[0.0], [1.0], [np.inf], [2.0]]),
        u_min=None,
        stable=np.array([True, True, True, True]),
        n_unstable=np.array([0, 0, 0, 0]),
        eigenvalues=[np.array([-1.0])] * 4,
        model_name="Model_$%&'_{}^~\\1",
    )
    tex = export_diagram_tikz(br, title="Title_$%&'_{}^~\\end")
    for escaped in (
        r"\$",
        r"\%",
        r"\&",
        r"\_",
        r"\{",
        r"\}",
        r"\textasciicircum{}",
        r"\textasciitilde{}",
        r"\textbackslash{}",
    ):
        assert escaped in tex, f"Missing LaTeX escape {escaped!r} in:\n{tex}"
    assert "coordinates {}" not in tex
    assert "nan" not in tex.lower()
    assert "inf" not in tex.lower()

    # 2D branch with all non-finite coords must not emit empty coordinates {}
    br_2d_nan = BifurcationBranch(
        kind="LP2",
        param_names=("p#1", "p^2"),
        state_names=("x",),
        param1=np.array([np.nan, np.inf]),
        param2=np.array([1.0, 2.0]),
        period=None,
        u=np.zeros((2, 1)),
        u_min=None,
        stable=np.array([True, True]),
        n_unstable=np.array([0, 0]),
        eigenvalues=[np.array([-1.0])] * 2,
        special_points_list=[
            SpecialPoint(
                lab=1,
                itp=22,
                kind="CP",
                param1=float("nan"),
                param2=1.0,
                period=None,
                state=np.array([0.0]),
                param_names=("p#1", "p^2"),
                state_names=("x",),
            )
        ],
        model_name="M",
    )
    tex_2d = export_diagram_tikz(br_2d_nan)
    assert r"\addplot" not in tex_2d
    assert r"\node" not in tex_2d
    assert r"p\#1" in tex_2d
    assert r"p\textasciicircum{}2" in tex_2d


def test_observable_limits_bool_rejection_and_lc_warning():
    from tvb.simulator.bifurcation.types import eval_observable

    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="Unsupported syntax"):
        eval_observable(arr, ("x", "y"), "x + True")

    deep_expr = "(" * 70 + "x" + ")" * 70
    # Nested parens don't add AST depth in Python, use nested unary minus instead
    deep_unary = "-" * 70 + "x"
    with pytest.raises(ValueError, match="nesting depth"):
        eval_observable(arr, ("x", "y"), deep_unary)

    wide_expr = " + ".join(["x"] * 1200)
    with pytest.raises(ValueError, match="node count|nesting depth"):
        eval_observable(arr, ("x", "y"), wide_expr)

    # Multi-variable observable on an LC branch warns about component-wise extrema
    lc = BifurcationBranch(
        kind="LC",
        param_names=("a",),
        state_names=("x", "y"),
        param1=np.array([0.1, 0.2]),
        param2=None,
        period=np.array([3.0, 3.0]),
        u=np.array([[1.0, 1.0], [2.0, 2.0]]),
        u_min=np.array([[-1.0, -1.0], [-2.0, -2.0]]),
        stable=np.array([True, True]),
        n_unstable=np.array([0, 0]),
        eigenvalues=[np.array([0.5, 1.0])] * 2,
    )
    with pytest.warns(UserWarning, match="component-wise"):
        _ = lc.observable("x - y")
    with pytest.warns(UserWarning, match="component-wise"):
        _ = lc.observable("L2")
    # Single state variable on LC should NOT warn
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _ = lc.observable("x")
    assert not rec


def test_bidirectional_one_direction_failure_warns_and_period_stitching():
    from tvb.simulator.bifurcation.api import _run_bidirectional_or_single, _stitch_branches

    def runner(step_ds: float) -> dict:
        if step_ds < 0:
            raise RuntimeError("backward blowup")
        return {
            "points": [
                {"par1": 0.0, "u": [0.0], "stable": True, "n_unstable": 0},
                {"par1": 0.5, "u": [0.5], "stable": True, "n_unstable": 0},
            ],
            "special_points": [],
            "ips": 1,
            "is_2d": False,
        }

    with pytest.warns(RuntimeWarning, match="-ds direction"):
        br = _run_bidirectional_or_single(
            runner,
            0.05,
            True,
            kind="EP",
            param_names=("a",),
            state_names=("x",),
            model_name="Test",
        )
    assert len(br) == 2

    # Stitching preserves period when only one half has it
    bwd = BifurcationBranch(
        kind="HB2",
        param_names=("a", "b"),
        state_names=("x",),
        param1=np.array([0.0, -0.5]),
        param2=np.array([1.0, 1.5]),
        period=None,
        u=np.zeros((2, 1)),
        u_min=None,
        stable=np.array([True, True]),
        n_unstable=np.array([0, 0]),
        eigenvalues=[np.array([0.0])] * 2,
    )
    fwd = BifurcationBranch(
        kind="HB2",
        param_names=("a", "b"),
        state_names=("x",),
        param1=np.array([0.0, 0.5]),
        param2=np.array([1.0, 0.5]),
        period=np.array([6.0, 6.2]),
        u=np.zeros((2, 1)),
        u_min=None,
        stable=np.array([True, True]),
        n_unstable=np.array([0, 0]),
        eigenvalues=[np.array([0.0])] * 2,
    )
    stitched = _stitch_branches(bwd, fwd)
    assert stitched.period is not None
    assert stitched.period.shape == (3,)
    assert np.isnan(stitched.period[0])
    assert stitched.period[1:] == pytest.approx([6.0, 6.2])


def test_neural_ode_equilibria_and_continuation():
    """First-class C++ bifurcation support for NeuralODE with exact Dual<double> jac=1."""
    # Exact 2D NeuralODE: h = tanh([x, y, I]), dx = -2*h0 - h1 + h2, dy = h0 - 2*h1
    weights = np.array(
        [
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
            0.0, 0.0, 0.0,
            -2.0, -1.0, 1.0,
            1.0, -2.0, 0.0,
            0.0, 0.0,
        ],
        dtype=np.float32,
    )
    node = models.NeuralODE(
        state_variables=("x", "y"),
        cvar=[],
        param_names=("I",),
        param_values={"I": 0.5},
        hidden_dims=(3,),
        activation="tanh",
        weights=weights,
        state_variable_range={"x": np.array([-1.5, 1.5]), "y": np.array([-1.5, 1.5])},
    )

    eqs = find_equilibria(node, n_starts=24)
    assert len(eqs) == 1
    x_exp = float(np.arctanh(0.4 * np.tanh(0.5)))
    y_exp = float(np.arctanh(0.2 * np.tanh(0.5)))
    assert eqs[0].state[0] == pytest.approx(x_exp, abs=1e-6)
    assert eqs[0].state[1] == pytest.approx(y_exp, abs=1e-6)
    assert eqs[0].stable is True

    # Equilibrium continuation over conditioning parameter I with exact jac=1 vs jac=0
    node_zero = node.clone(I=0.0)
    br_ad = continue_equilibria(
        node_zero,
        param="I",
        lim=(-1.0, 1.0),
        start_u=np.array([0.0, 0.0]),
        ds=0.05,
        nmx=60,
        use_analytic_jac=True,
    )
    br_fd = continue_equilibria(
        node_zero,
        param="I",
        lim=(-1.0, 1.0),
        start_u=np.array([0.0, 0.0]),
        ds=0.05,
        nmx=60,
        use_analytic_jac=False,
    )
    assert len(br_ad) >= 15
    assert len(br_fd) >= 15
    for p_val, u_val in zip(br_ad.param1, br_ad.u):
        assert u_val[0] == pytest.approx(np.arctanh(0.4 * np.tanh(p_val)), abs=1e-5)
        assert u_val[1] == pytest.approx(np.arctanh(0.2 * np.tanh(p_val)), abs=1e-5)

    # Also verify input/output normalization works cleanly through C++ path
    node_norm = node.clone(I=0.0)
    node_norm.set_normalization(
        in_mean=np.array([0.1, -0.2, 0.0], dtype=np.float32),
        in_inv_std=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        out_scale=np.array([2.0, 2.0], dtype=np.float32),
        out_bias=np.array([0.0, 0.0], dtype=np.float32),
    )
    eqs_norm = find_equilibria(node_norm, n_starts=24)
    assert len(eqs_norm) == 1
    assert eqs_norm[0].state[0] == pytest.approx(0.1, abs=1e-6)
    assert eqs_norm[0].state[1] == pytest.approx(-0.2, abs=1e-6)


def test_neural_ode_edge_cases_fallback_zero_params_spatial_and_modes(monkeypatch):
    """Regression tests for NeuralODE edge cases: n_parm=0, fallback, spatial rejection, n_modes>1, local_coupling."""
    from tvb.simulator.bifurcation import api as bif_api

    # 1. n_parm == 0 (no conditioning parameters): find_equilibria works cleanly
    w_noparm = np.array(
        [
            1.0, 0.0,
            0.0, 1.0,
            0.0, 0.0,
            -2.0, -1.0,
            1.0, -2.0,
            0.0, 0.0,
        ],
        dtype=np.float32,
    )
    node_noparm = models.NeuralODE(
        state_variables=("x", "y"),
        cvar=[],
        param_names=(),
        hidden_dims=(2,),
        activation="tanh",
        weights=w_noparm,
        state_variable_range={"x": np.array([-1.0, 1.0]), "y": np.array([-1.0, 1.0])},
    )
    eqs0 = find_equilibria(node_noparm, n_starts=16)
    assert len(eqs0) == 1
    assert np.allclose(eqs0[0].state, [0.0, 0.0], atol=1e-7)
    assert eqs0[0].params == {}

    # Reject non-zero local_coupling when n_lc_channels=0
    with pytest.raises(ValueError, match="local_coupling"):
        find_equilibria(node_noparm, local_coupling=0.5, n_starts=4)
    # Zero local_coupling is accepted cleanly
    eqs0_lc0 = find_equilibria(node_noparm, local_coupling=0.0, n_starts=8)
    assert len(eqs0_lc0) == 1

    # 2. Pure-Python fallback (HAS_CPP=False): no cvar/stvar leakage in eq.params, cvar=[] works
    monkeypatch.setattr(bif_api, "HAS_CPP", False)
    try:
        eqs_py = find_equilibria(node_noparm, n_starts=8)
        assert len(eqs_py) == 1
        assert "cvar" not in eqs_py[0].params
        assert "stvar" not in eqs_py[0].params
        assert np.allclose(eqs_py[0].state, [0.0, 0.0], atol=1e-6)
        with pytest.raises(ValueError, match="coupling"):
            find_equilibria(node_noparm, coupling=[0.5], n_starts=4)
    finally:
        monkeypatch.setattr(bif_api, "HAS_CPP", True)

    # 3. Spatialized conditioning parameter rejected cleanly
    w_1p = np.array(
        [
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
            0.0, 0.0, 0.0,
            -2.0, -1.0, 1.0,
            1.0, -2.0, 0.0,
            0.0, 0.0,
        ],
        dtype=np.float32,
    )
    node_spatial = models.NeuralODE(
        state_variables=("x", "y"),
        cvar=[],
        param_names=("I",),
        param_values={"I": np.array([0.1, 0.2])},
        hidden_dims=(3,),
        activation="tanh",
        weights=w_1p,
    )
    with pytest.raises(ValueError, match="scalar parameters"):
        find_equilibria(node_spatial, n_starts=4)

    # 4. Multi-mode NeuralODE (number_of_modes=2)
    node_m2 = models.NeuralODE(
        state_variables=("x", "y"),
        cvar=[],
        param_names=(),
        hidden_dims=(2,),
        activation="tanh",
        weights=w_noparm,
        number_of_modes=2,
        state_variable_range={"x": np.array([-1.0, 1.0]), "y": np.array([-1.0, 1.0])},
    )
    eqs_m2 = find_equilibria(node_m2, n_starts=16)
    assert len(eqs_m2) == 1
    assert eqs_m2[0].state.shape == (4,)
    assert np.allclose(eqs_m2[0].state, np.zeros(4), atol=1e-6)


# ---------------------------------------------------------------------------
# Infinitesimal Phase Response Curve (Malkin adjoint) & phase reduction
# ---------------------------------------------------------------------------


def _make_oscillatory_wilson_cowan() -> models.WilsonCowan:
    """Return Sanz-Leon et al. (2014) Table 1 oscillatory WilsonCowan model."""
    return models.WilsonCowan(
        c_ee=np.array([10.0]),
        c_ei=np.array([6.0]),
        c_ie=np.array([10.0]),
        c_ii=np.array([1.0]),
        k_e=np.array([1.0]),
        k_i=np.array([1.0]),
        r_e=np.array([0.0]),
        r_i=np.array([0.0]),
        tau_e=np.array([10.0]),
        tau_i=np.array([10.0]),
        a_e=np.array([1.0]),
        a_i=np.array([1.0]),
        b_e=np.array([0.0]),
        b_i=np.array([0.0]),
        theta_e=np.array([2.0]),
        theta_i=np.array([3.5]),
        alpha_e=np.array([1.2]),
        alpha_i=np.array([2.0]),
        shift_sigmoid=np.array([False]),
        P=np.array([0.5]),
        Q=np.array([0.0]),
    )


def test_compute_prc_suphopf_analytic_and_tuple_orbit():
    """SupHopf iPRC matches exact analytic (-y, x)/a for both SpecialPoint and tuple orbits."""
    a_val = 0.5
    omega_val = 2.0
    sh = models.SupHopf(a=np.array([-0.3]), omega=np.array([omega_val]))
    br_eq = continue_equilibria(sh, param="a", lim=(-1.0, 1.0))
    hb = br_eq.special_points("HB")[0]
    br_lc = continue_limit_cycles(sh, hb, uz=[a_val], ds=0.05)
    uz = br_lc.special_points("UZ")[0]

    prc_sp = compute_prc(sh, uz, n_grid=128)  # even -> forced odd 129
    assert isinstance(prc_sp, PhaseResponseCurve)
    assert prc_sp.model_name == "SupHopf"
    assert prc_sp.state_names == ("x", "y")
    assert prc_sp.t.shape == (129,)
    assert prc_sp.phase.shape == (129,)
    assert prc_sp.u.shape == (129, 2)
    assert prc_sp.invariant_error < 1e-6

    z_exact = np.column_stack([-prc_sp.u[:, 1], prc_sp.u[:, 0]]) / a_val
    assert np.max(np.abs(prc_sp.z_phase - z_exact)) < 1e-5
    assert np.max(np.abs(prc_sp.z_phase - prc_sp.omega * prc_sp.z_time)) < 1e-12

    # Derivative PRC dz_dt = dz_time / dt matches spectral derivative of z_time
    dz_dt_analytic = -np.column_stack([prc_sp.u[:, 0], prc_sp.u[:, 1]]) * (
        omega_val / a_val
    )
    assert np.max(np.abs(prc_sp.dz_dt - (dz_dt_analytic / omega_val))) < 1e-5

    # Tuple orbit (t_orbit, u_orbit, period) input on physical time [0, T)
    sh_at_a = models.SupHopf(a=np.array([a_val]), omega=np.array([omega_val]))
    period = 2.0 * math.pi / omega_val
    t_orb = np.linspace(0.0, period, 160, endpoint=False)
    theta = omega_val * t_orb
    r_amp = math.sqrt(a_val)
    u_orb = np.column_stack([r_amp * np.cos(theta), r_amp * np.sin(theta)])
    prc_tup = compute_prc(sh_at_a, (t_orb, u_orb, period), n_grid=129)
    assert prc_tup.invariant_error < 1e-6
    z_tup_exact = np.column_stack([-prc_tup.u[:, 1], prc_tup.u[:, 0]]) / a_val
    assert np.max(np.abs(prc_tup.z_phase - z_tup_exact)) < 1e-5


def test_compute_prc_wilson_cowan_cpp_vs_fd_and_align_max(monkeypatch):
    """WilsonCowan C++ analytic PRC agrees with Python FD fallback and respects align_max."""
    from tvb.simulator.bifurcation import api as bif_api

    wc = _make_oscillatory_wilson_cowan()
    br_eq = continue_equilibria(wc, param="P", lim=(-2.0, 2.5))
    hb = br_eq.special_points("HB")[0]
    br_lc = continue_limit_cycles(wc, hb, stop_period=500.0, uz=[0.5])
    uz = br_lc.special_points("UZ")[0]

    prc_cpp = compute_prc(wc, uz, n_grid=129, align_max="E", use_analytic_jac=True)
    assert prc_cpp.invariant_error < 1e-5
    assert prc_cpp.params["P"] == pytest.approx(0.5, abs=1e-4)
    assert int(np.argmax(prc_cpp.u[:, 0])) == 0

    # Pure-Python FD path via use_analytic_jac=False
    prc_fd = compute_prc(wc, uz, n_grid=129, align_max="E", use_analytic_jac=False)
    assert prc_fd.invariant_error < 1e-5
    assert np.max(np.abs(prc_cpp.z_phase - prc_fd.z_phase)) < 1e-4
    assert np.max(np.abs(prc_cpp.dz_dt - prc_fd.dz_dt)) < 1e-4

    # Full Python fallback when HAS_CPP is disabled
    monkeypatch.setattr(bif_api, "HAS_CPP", False)
    try:
        prc_py = compute_prc(wc, uz, n_grid=129, align_max="E")
    finally:
        monkeypatch.setattr(bif_api, "HAS_CPP", True)
    assert np.max(np.abs(prc_cpp.z_phase - prc_py.z_phase)) < 1e-4


def test_prc_interaction_function_delay_stability_flip():
    """Weak coupling H and Gamma predict stable in-phase at delay=0 and anti-phase at delay=T/2."""
    a_val = 0.5
    omega_val = 2.0
    period = 2.0 * math.pi / omega_val
    sh = models.SupHopf(a=np.array([a_val]), omega=np.array([omega_val]))
    t_orb = np.linspace(0.0, period, 181)
    theta = omega_val * t_orb
    r_amp = math.sqrt(a_val)
    u_orb = np.column_stack([r_amp * np.cos(theta), r_amp * np.sin(theta)])
    prc = compute_prc(sh, (t_orb, u_orb, period), n_grid=129)

    g_syn = 0.2
    coup = lambda u2, u1: np.array([g_syn * u2[0], 0.0], dtype=np.float64)

    res_zero = prc.interaction_function(coup, delay=0.0)
    psi = res_zero["phase"]
    assert set(res_zero.keys()) == {"phase", "h", "gamma"}
    assert np.max(np.abs(res_zero["h"] - 0.5 * g_syn * np.sin(psi))) < 1e-4
    assert np.max(np.abs(res_zero["gamma"] + g_syn * np.sin(psi))) < 1e-4
    # In-phase (psi=0) has negative slope dGamma/dpsi < 0 -> stable
    dgamma_0 = float((res_zero["gamma"][1] - res_zero["gamma"][-1]) / (2.0 * (psi[1] - psi[0])))
    assert dgamma_0 < -0.5 * g_syn

    res_half = prc.interaction_function(coup, delay=0.5 * period)
    assert np.max(np.abs(res_half["gamma"] - g_syn * np.sin(psi))) < 1e-4
    dgamma_half = float(
        (res_half["gamma"][1] - res_half["gamma"][-1]) / (2.0 * (psi[1] - psi[0]))
    )
    assert dgamma_half > 0.5 * g_syn


def test_prc_evaluate_to_dict_and_validation_errors():
    """Verify periodic evaluate(), JSON-safe to_dict(), and clean ValueError rejection."""
    a_val = 0.5
    omega_val = 2.0
    period = 2.0 * math.pi / omega_val
    sh = models.SupHopf(a=np.array([a_val]), omega=np.array([omega_val]))
    t_orb = np.linspace(0.0, period, 120)
    theta = omega_val * t_orb
    r_amp = math.sqrt(a_val)
    u_orb = np.column_stack([r_amp * np.cos(theta), r_amp * np.sin(theta)])
    prc = compute_prc(sh, (t_orb, u_orb, period), n_grid=65)

    # Scalar & wrapped array evaluation
    val0 = prc.evaluate(0.0)
    val_wrap = prc.evaluate(2.0 * math.pi)
    val_neg = prc.evaluate(-0.4)
    val_pos = prc.evaluate(2.0 * math.pi - 0.4)
    assert val0.shape == (2,)
    assert np.allclose(val0, val_wrap, atol=1e-10)
    assert np.allclose(val_neg, val_pos, atol=1e-10)

    vals_arr = prc.evaluate(np.array([0.0, 0.5 * math.pi]), field="u")
    assert vals_arr.shape == (2, 2)
    assert np.allclose(vals_arr[0], [r_amp, 0.0], atol=1e-4)
    assert np.allclose(vals_arr[1], [0.0, r_amp], atol=1e-4)

    # JSON serialization
    payload = prc.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["model_name"] == "SupHopf"
    assert len(decoded["z_phase"]) == 65

    # Invalid inputs
    with pytest.raises(ValueError, match="field"):
        prc.evaluate(0.0, field="bad_field")
    with pytest.raises(ValueError, match="delay"):
        prc.interaction_function(lambda u2, u1: np.zeros(2), delay=-0.5)
    with pytest.raises(ValueError, match="n_grid"):
        compute_prc(sh, (t_orb, u_orb, period), n_grid=7)
    with pytest.raises(ValueError, match="orbit"):
        compute_prc(sh, "invalid_orbit")
    with pytest.raises(ValueError, match="period"):
        compute_prc(sh, (t_orb, u_orb, -1.0))
    with pytest.raises(ValueError, match="incompatible"):
        compute_prc(sh, (np.linspace(0.0, 10.0, 40), u_orb[:40], 2.0))

    eq_sp = continue_equilibria(sh, param="a", lim=(-1.0, 1.0)).special_points("HB")[0]
    with pytest.raises(ValueError, match="mesh"):
        compute_prc(sh, eq_sp)
    with pytest.raises(ValueError, match="non-decreasing"):
        compute_prc(sh, (np.array([0.0, 0.5, 0.2, 1.0]), u_orb[:4], period))


def test_prc_codim2_high_dim_custom_python_unconfigured_and_backward_orbits():
    """Verify PRC on 2-param LC restarts (PD2), 6D JansenRit, Python custom Model, NeuralODE, and backward/adaptive tuples."""
    # 1. Backward-parametrized tuple orbit re-orients forward cleanly (interaction delays match)
    a_val = 0.5
    omega_val = 2.0
    period = 2.0 * math.pi / omega_val
    sh = models.SupHopf(a=np.array([a_val]), omega=np.array([omega_val]))
    t_fwd = np.linspace(0.0, period, 129, endpoint=False)
    theta_fwd = omega_val * t_fwd
    r_amp = math.sqrt(a_val)
    u_fwd = np.column_stack([r_amp * np.cos(theta_fwd), r_amp * np.sin(theta_fwd)])

    # Half-open non-uniform adaptive grid ending slightly short of full period (0.985 * T)
    t_adapt = np.concatenate(
        [np.linspace(0.0, 0.5 * period, 40, endpoint=False), np.linspace(0.5 * period, 0.985 * period, 65)]
    )
    theta_ad = omega_val * t_adapt
    u_adapt = np.column_stack([r_amp * np.cos(theta_ad), r_amp * np.sin(theta_ad)])
    prc_adapt = compute_prc(sh, (t_adapt, u_adapt, period), n_grid=65, align_max="x")
    assert prc_adapt.invariant_error < 1e-4

    # Backward-time parameterization at same physical timestamps [0, T]
    t_closed = np.linspace(0.0, period, 129)
    u_rev = np.column_stack([r_amp * np.cos(-omega_val * t_closed), r_amp * np.sin(-omega_val * t_closed)])
    prc_fwd = compute_prc(sh, (t_fwd, u_fwd, period), n_grid=65, align_max="x")
    prc_rev = compute_prc(sh, (t_closed, u_rev, period), n_grid=65, align_max="x")
    coup = lambda u2, u1: np.array([0.2 * u2[0], 0.0], dtype=np.float64)
    inter_fwd = prc_fwd.interaction_function(coup, delay=0.25 * period)
    inter_rev = prc_rev.interaction_function(coup, delay=0.25 * period)
    assert prc_rev.invariant_error < 1e-5
    assert np.max(np.abs(prc_rev.z_phase - prc_fwd.z_phase)) < 1e-4
    assert np.max(np.abs(inter_rev["gamma"] - inter_fwd["gamma"])) < 1e-4

    # 2. Pure-Python custom Model subclass + unconfigured model instance (normalized [0, 1) tuple)
    custom_unconf = _CustomHopfModel(a=np.array([0.5]), omega=np.array([2.0]))
    tau_open = np.linspace(0.0, 1.0, 96, endpoint=False)
    u_custom_open = np.column_stack(
        [r_amp * np.cos(2.0 * math.pi * tau_open), r_amp * np.sin(2.0 * math.pi * tau_open)]
    )
    prc_custom = compute_prc(custom_unconf, (tau_open, u_custom_open, period), n_grid=65)
    assert prc_custom.invariant_error < 1e-5

    # 3. 2-parameter PD2 SpecialPoint with augmented (ntpl, 2 * ndim) ups & param2 on LarterBreakspear
    lb = models.LarterBreakspear(d_V=np.r_[0.45], C=np.r_[0.0])
    eq_lb = find_equilibria(lb)[0]
    br_lb = continue_equilibria(lb, "d_V", start=eq_lb, lim=(0.38, 0.72), ds=0.01, dsmax=0.04, nmx=400)
    hb_lb = br_lb.special_points("HB")[0]
    lc_lb = continue_limit_cycles(lb, hb_lb, lim=(0.38, 0.72), ds=0.005, dsmax=0.025, nmx=300, ntst=25)
    pd1_lb = lc_lb.special_points("PD")[0]
    pd2_curve = continue_codim2(lb, pd1_lb, ("d_V", "Iext"), lim=((0.38, 0.72), (0.1, 0.5)), ds=0.01, dsmax=0.04, nmx=10)
    pd2_sp = pd2_curve.special_points("EP")[-1]
    assert np.asarray(pd2_sp._restart["ups"]).shape[1] == 6  # 2 * ndim augmented BVP state
    prc_pd2 = compute_prc(lb, pd2_sp, n_grid=65)
    assert prc_pd2.invariant_error < 1e-4
    assert prc_pd2.params["d_V"] == pytest.approx(pd2_sp.param1, abs=1e-6)
    assert prc_pd2.params["Iext"] == pytest.approx(pd2_sp.param2, abs=1e-6)

    # 4. High-dimensional 6D JansenRit limit-cycle PRC
    jr = models.JansenRit(v0=np.array([6.0]), mu=np.array([-0.045]))
    eq_jr = find_equilibria(jr)[0]
    br_jr = continue_equilibria(jr, "mu", start=eq_jr, lim=(-0.05, 0.40), ds=0.1, dsmax=1.2, nmx=400)
    hb_jr = br_jr.special_points("HB")[1]
    lc_jr = continue_limit_cycles(jr, hb_jr, lim=(-0.05, 0.40), ds=0.05, dsmax=0.8, nmx=80, uz=[0.22])
    uz_jr = lc_jr.special_points("UZ")[0]
    prc_jr = compute_prc(jr, uz_jr, n_grid=129)
    assert prc_jr.u.shape == (129, 6)
    assert prc_jr.invariant_error < 1e-4

    # 5. NeuralODE Python fallback (use_analytic_jac=False) preserves clone weights & normalization
    node_osc = models.NeuralODE(
        state_variables=("x", "y"),
        cvar=[],
        param_names=(),
        hidden_dims=(3,),
        activation="tanh",
        seed=7,
        state_variable_range={"x": np.array([-1.5, 1.5]), "y": np.array([-1.5, 1.5])},
    )
    node_osc.set_normalization(
        in_mean=np.array([0.1, -0.1], dtype=np.float32),
        in_inv_std=np.array([1.2, 0.8], dtype=np.float32),
        out_scale=np.array([1.5, 0.7], dtype=np.float32),
        out_bias=np.array([0.05, -0.05], dtype=np.float32),
    )
    prc_node_cpp = compute_prc(node_osc, (t_fwd, u_fwd, period), n_grid=33, use_analytic_jac=True)
    prc_node_py = compute_prc(node_osc, (t_fwd, u_fwd, period), n_grid=33, use_analytic_jac=False)
    assert np.allclose(prc_node_cpp.f, prc_node_py.f, atol=1e-6)
    # Python NeuralODE.dfun evaluates in float32, so h=1e-6 FD introduces ~0.5% jitter vs exact Dual<double>.
    assert np.allclose(prc_node_cpp.z_phase, prc_node_py.z_phase, rtol=1.5e-2, atol=5e-2)


def test_compute_prc_closed_physical_orbit_near_unit_period():
    """Closed [0, period] orbits near 1.0 must not be misclassified as half-open [0, 1) grids."""
    a_val = 0.5
    r_amp = math.sqrt(a_val)
    for period, n_pts in ((0.98, 50), (0.99, 100)):
        omega_val = 2.0 * math.pi / period
        sh = models.SupHopf(a=np.array([a_val]), omega=np.array([omega_val]))

        # Closed physical-time grid [0, period] with u[-1] == u[0]
        t_phys_closed = np.linspace(0.0, period, n_pts)
        theta_closed = omega_val * t_phys_closed
        u_phys_closed = np.column_stack([r_amp * np.cos(theta_closed), r_amp * np.sin(theta_closed)])
        prc_closed = compute_prc(sh, (t_phys_closed, u_phys_closed, period), n_grid=65)
        u_exact = np.column_stack([r_amp * np.cos(prc_closed.phase), r_amp * np.sin(prc_closed.phase)])
        z_exact = np.column_stack([-np.sin(prc_closed.phase) / r_amp, np.cos(prc_closed.phase) / r_amp])
        assert prc_closed.invariant_error < 1e-6
        np.testing.assert_allclose(prc_closed.u, u_exact, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(prc_closed.z_phase, z_exact, atol=1e-5, rtol=1e-5)

        # Half-open physical-time grid [0, period) still closes properly
        t_phys_open = np.linspace(0.0, period, n_pts, endpoint=False)
        theta_open = omega_val * t_phys_open
        u_phys_open = np.column_stack([r_amp * np.cos(theta_open), r_amp * np.sin(theta_open)])
        prc_phys_open = compute_prc(sh, (t_phys_open, u_phys_open, period), n_grid=65)
        assert prc_phys_open.invariant_error < 1e-6
        np.testing.assert_allclose(prc_phys_open.z_phase, z_exact, atol=1e-5, rtol=1e-5)

        # Genuine half-open normalized [0, 1) grid with u[-1] != u[0] still closes even if t_span == period
        t_norm_open = np.linspace(0.0, 1.0, n_pts, endpoint=False)
        theta_norm = 2.0 * math.pi * t_norm_open
        u_norm_open = np.column_stack([r_amp * np.cos(theta_norm), r_amp * np.sin(theta_norm)])
        prc_norm_open = compute_prc(sh, (t_norm_open, u_norm_open, period), n_grid=65)
        assert prc_norm_open.invariant_error < 1e-6
        np.testing.assert_allclose(prc_norm_open.z_phase, z_exact, atol=1e-5, rtol=1e-5)

