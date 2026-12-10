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

"""Comprehensive tests for tvb.simulator.plot.phase_plane."""

from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from tvb.simulator import models
from tvb.simulator.bifurcation import HAS_CPP, BifurcationBranch, BifurcationDiagram
from tvb.simulator.plot.phase_plane import (
    HAS_ANYWIDGET,
    ExperimentView,
    ModelSpec,
    PhasePlaneWidget,
    explore,
    export_static_assets,
    from_tvb_model,
    phase_plane,
)
from tvb.simulator.plot.phase_plane.model_spec import ast_expr_to_js

PHASE_PLANE_DIR = pathlib.Path(__file__).resolve().parents[3] / "simulator" / "plot" / "phase_plane"
TVB_LIBRARY_DIR = pathlib.Path(__file__).resolve().parents[4]
STATIC_DIR = PHASE_PLANE_DIR / "static"


def _all_stock_tvb_model_classes() -> list[type]:
    classes = []
    for entry in models.ModelsEnum:
        cls_name = str(entry.value)
        if cls_name == "Model":
            continue
        cls = getattr(models, cls_name)
        classes.append(cls)
    return classes


class TestFromTvbModelAll30:
    """Verify from_tvb_model succeeds cleanly for all 30 TVB stock models."""

    def test_all_30_models_enum_introspection(self):
        model_classes = _all_stock_tvb_model_classes()
        assert len(model_classes) == 30

        seen_ids: set[int] = set()
        for cls in model_classes:
            inst = cls()
            spec = from_tvb_model(inst)
            assert spec.is_tvb_wasm, f"{cls.__name__} did not resolve to a valid tvb_model_id"
            assert spec.tvb_model_id >= 0
            assert spec.tvb_model_id not in seen_ids
            seen_ids.add(spec.tvb_model_id)
            assert spec.tvb_model_name == cls.__name__
            assert spec.equations == {}

            payload = spec.to_widget_state()
            # Must be strictly JSON-serializable without allow_nan
            encoded = json.dumps(payload, allow_nan=False)
            decoded = json.loads(encoded)
            assert decoded["tvb_model_id"] == spec.tvb_model_id
            assert len(decoded["state_vars"]) == inst.nvar * inst.number_of_modes
            assert len(decoded["param_order"]) == len(decoded["parameters"])

            # Every state var range must be finite and strictly increasing
            for sname, sinfo in decoded["state_vars"].items():
                lo, hi = sinfo["range"]
                assert math.isfinite(lo) and math.isfinite(hi) and lo < hi, (
                    f"{cls.__name__}.{sname} has invalid range {[lo, hi]}"
                )
                if "bounds" in sinfo:
                    blo, bhi = sinfo["bounds"]
                    if blo is not None and bhi is not None:
                        assert blo <= bhi

            # Every parameter range and step must be valid
            for pname, pinfo in decoded["parameters"].items():
                lo, hi = pinfo["range"]
                default = pinfo["default"]
                step = pinfo["step"]
                assert math.isfinite(lo) and math.isfinite(hi) and lo < hi, (
                    f"{cls.__name__}.{pname} has invalid param range {[lo, hi]}"
                )
                assert lo - 1e-12 <= default <= hi + 1e-12, (
                    f"{cls.__name__}.{pname} default {default} outside {[lo, hi]}"
                )
                assert math.isfinite(step) and step > 0

    def test_multimode_flattening_and_coupling_pins(self):
        rsfhn = models.ReducedSetFitzHughNagumo()
        spec = from_tvb_model(rsfhn, coupling=[0.1, 0.2], local_coupling=0.05)
        state = spec.to_widget_state()
        assert state["n_modes"] == 3
        assert len(state["state_vars"]) == 4 * 3
        assert list(state["state_vars"].keys())[:3] == ["xi[0]", "xi[1]", "xi[2]"]
        assert state["coupling"] == [0.1, 0.1, 0.1, 0.2, 0.2, 0.2]
        assert state["local_coupling"] == [0.05, 0.05, 0.05]

    def test_boolean_and_indexed_parameters(self):
        wc = models.WilsonCowan(shift_sigmoid=np.array([False]))
        spec_wc = from_tvb_model(wc)
        assert spec_wc.to_widget_state()["parameters"]["shift_sigmoid"]["default"] == 0.0

        z1 = models.ZerlautAdaptationFirstOrder()
        spec_z1 = from_tvb_model(z1)
        assert "P_e:0" in spec_z1.param_order
        assert "P_i:9" in spec_z1.param_order
        assert spec_z1.bounds["E"] == (0.0, None)


class TestCustomModelSpecStdlibAST:
    """Verify ModelSpec.from_strings stdlib AST transpiler (zero sympy dependency)."""

    def test_ast_to_js_and_rhs_parity(self):
        spec = ModelSpec.from_strings(
            equations={
                "x": "y + sin(x) - 0.1 * x**3 + safe_exp(-abs(y))",
                "y": "mu * (1 - x**2) * y - x + step(x - 0.2) + rww_H(x + 1.0, 2.0) + cos(pi * y) * sqrt(x**2 + 1)",
            },
            state_vars={"x": (-3.0, 3.0), "y": (-3.0, 3.0)},
            params={"mu": (1.2, 0.1, 4.0, 0.05)},
            custom_functions={"sq": (["u"], "u**2")},
            name="ParityTest",
        )
        assert spec.tvb_model_id == -1
        assert not spec.is_tvb_wasm

        js_eqs = spec.js_equations()
        assert "Math.pow(x, 3)" in js_eqs["x"]
        assert "Math.sin(x)" in js_eqs["x"]
        assert "safe_exp(-Math.abs(y))" in js_eqs["x"]
        assert "Math.PI" in js_eqs["y"]
        assert "Math.sqrt(" in js_eqs["y"]
        assert "rww_H(" in js_eqs["y"]
        assert "step(" in js_eqs["y"]

        rhs = spec.rhs_function({"mu": 1.5})
        x_val, y_val, mu_val = 0.4, -0.7, 1.5
        got = rhs(0.0, [x_val, y_val])
        exp_x = y_val + math.sin(x_val) - 0.1 * (x_val ** 3) + math.exp(-abs(y_val))
        exp_y = (
            mu_val * (1.0 - x_val ** 2) * y_val
            - x_val
            + (1.0 if (x_val - 0.2) >= 0.0 else 0.0)
            + (x_val + 1.0) / (1.0 - math.exp(-2.0 * (x_val + 1.0)))
            + math.cos(math.pi * y_val) * math.sqrt(x_val ** 2 + 1.0)
        )
        assert np.allclose(got, [exp_x, exp_y], rtol=1e-12, atol=1e-12)

    def test_custom_function_evaluation_and_js(self):
        spec = ModelSpec.from_strings(
            equations=["-x + sigmoid(a * x - y)", "-y + sigmoid(x)"],
            state_vars={"x": (0.0, 1.0), "y": (0.0, 1.0)},
            params={"a": (4.0, 0.0, 10.0)},
            custom_functions={"sigmoid": (["z"], "1 / (1 + safe_exp(-z))")},
        )
        rhs = spec.rhs_function({"a": 4.0})
        val = rhs(0.0, [0.5, 0.2])
        expected = [
            -0.5 + 1.0 / (1.0 + math.exp(-(4.0 * 0.5 - 0.2))),
            -0.2 + 1.0 / (1.0 + math.exp(-0.5)),
        ]
        assert np.allclose(val, expected, rtol=1e-12)
        js_cfs = spec.js_custom_functions()
        assert "function sigmoid(z)" in js_cfs["sigmoid"]

    def test_sympy_like_expr_input_without_sympy(self):
        class _FakeSymPyExpr:
            def __init__(self, text: str) -> None:
                self._text = text

            def __str__(self) -> str:
                return self._text

        spec = ModelSpec.from_sympy(
            equations=[_FakeSymPyExpr("a*x - x**3 - y"), _FakeSymPyExpr("x - b*y")],
            variables=[_FakeSymPyExpr("x"), _FakeSymPyExpr("y")],
            parameters={_FakeSymPyExpr("a"): (0.7, 0.0, 2.0), _FakeSymPyExpr("b"): (0.8, 0.0, 2.0)},
        )
        assert spec.rhs_function({"a": 0.7, "b": 0.8})(0.0, [1.0, 0.5]) == pytest.approx([-0.8, 0.6])
        assert "Math.pow(x, 3)" in ast_expr_to_js("a*x - x**3 - y")

    def test_unsafe_ast_rejected(self):
        with pytest.raises(ValueError, match="direct function calls|Unknown identifier|Unsupported"):
            ModelSpec.from_strings(
                equations=["__import__('os').system('echo hi')", "y"],
                state_vars={"x": (-1, 1), "y": (-1, 1)},
                params={},
            )
        with pytest.raises(ValueError, match="Bitwise"):
            ModelSpec.from_strings(
                equations=["x ^ 2", "y"],
                state_vars={"x": (-1, 1), "y": (-1, 1)},
                params={},
            )


class TestPhasePlaneWidgetAndHelpers:
    """Verify phase_plane(), apply_to_model(), diagram hand-off, HTML & assets export, and comms."""

    @pytest.mark.parametrize(
        "model_obj",
        [
            models.SupHopf(a=np.array([0.2])),
            models.MontbrioPazoRoxin(),
            models.WilsonCowan(),
            models.JansenRit(),
            models.ZerlautAdaptationFirstOrder(),
            models.Epileptor(),
        ],
    )
    def test_phase_plane_for_key_tvb_models(self, model_obj):
        w = phase_plane(model_obj)
        assert isinstance(w, PhasePlaneWidget)
        assert w.model_name == type(model_obj).__name__
        assert w.model_spec is not None
        assert w.model_spec["tvb_model_id"] >= 0
        assert len(w.state_names) == model_obj.nvar * model_obj.number_of_modes
        payload = w.widget_state_payload()
        json.dumps(payload, allow_nan=False)

    def test_phase_plane_by_string_aliases_and_explore(self):
        w_sh = phase_plane("suphopf")
        assert w_sh.model_name == "SupHopf"
        assert w_sh.model_spec["tvb_model_id"] >= 0

        w_mpr = phase_plane("mpr")
        assert w_mpr.model_name == "MontbrioPazoRoxin"

        w_wc = phase_plane("wilson_cowan")
        assert w_wc.model_name == "WilsonCowan"

        w_jr = phase_plane("jansen_rit")
        assert w_jr.model_name == "JansenRit"

        w_fhn = phase_plane("fitzhugh_nagumo")
        assert w_fhn.model_name == "fitzhugh_nagumo"
        assert w_fhn.model_spec is None

        w_hr = phase_plane("hindmarsh_rose")
        assert w_hr.model_name == "hindmarsh_rose"

        w_exp = explore("SupHopf", parameters=["a"])
        assert w_exp.view_switcher is True
        assert w_exp.visible_parameters == ["a"]
        assert w_exp.presentation == "figure"

        v = w_sh.view(["phase_plane", "parameters"])
        assert isinstance(v, ExperimentView)

    def test_apply_to_model_roundtrip(self):
        sh = models.SupHopf(a=np.array([-0.5]), omega=np.array([1.0]))
        w = phase_plane(sh)
        w.params = {**w.params, "a": 0.35, "omega": 2.5}
        updated = w.apply_to_model()
        assert updated is sh
        assert float(sh.a[0]) == pytest.approx(0.35)
        assert float(sh.omega[0]) == pytest.approx(2.5)

        # Test boolean + indexed array parameter round-trip
        wc = models.WilsonCowan(shift_sigmoid=np.array([True]))
        w_wc = phase_plane(wc)
        w_wc.params = {**w_wc.params, "shift_sigmoid": 0.0, "P": 1.25}
        w_wc.apply_to_model()
        assert bool(wc.shift_sigmoid[0]) is False
        assert float(wc.P[0]) == pytest.approx(1.25)

        z1 = models.ZerlautAdaptationFirstOrder()
        w_z1 = phase_plane(z1)
        w_z1.params = {**w_z1.params, "P_e:0": -0.042}
        w_z1.apply_to_model()
        assert float(z1.P_e[0]) == pytest.approx(-0.042)

    def test_bifurcation_diagram_handoff_and_to_widget(self):
        if HAS_CPP:
            from tvb.simulator.bifurcation import continue_equilibria, continue_limit_cycles

            sh = models.SupHopf(a=np.array([-0.5]), omega=np.array([1.0]))
            ep = continue_equilibria(sh, "a", start=[0.0, 0.0], lim=(-1.0, 1.0))
            hb = ep.special_points("HB")[0]
            lc = continue_limit_cycles(sh, hb, param="a", lim=(-0.5, 1.2), nmx=60)
            diag = BifurcationDiagram(model_name="SupHopf", params={"a": -0.5, "omega": 1.0})
            diag.add(ep).add(lc)
        else:
            br = BifurcationBranch(
                kind="EP",
                param_names=("a",),
                state_names=("x", "y"),
                param1=np.linspace(-1.0, 1.0, 10),
                param2=None,
                period=None,
                u=np.zeros((10, 2)),
                u_min=None,
                stable=np.array([True] * 5 + [False] * 5),
                n_unstable=np.array([0] * 5 + [2] * 5),
                eigenvalues=[np.array([-1.0 + 1j, -1.0 - 1j])] * 10,
                model_name="SupHopf",
            )
            diag = BifurcationDiagram(model_name="SupHopf", branches=[br], params={"a": -0.5, "omega": 1.0})

        w1 = diag.to_widget()
        assert w1.model_name == "SupHopf"
        assert w1.presentation == "bifurcation"
        assert len(w1.bifurcation_branches) == len(diag.branches)
        assert w1.bifurcation_config.get("param1") == "a"

        w2 = phase_plane(models.SupHopf(), diagram=diag)
        assert len(w2.bifurcation_branches) == len(diag.branches)
        tex = w2.export_bifurcation_tikz()
        assert r"\begin{tikzpicture}" in tex
        assert r"\addplot" in tex

    def test_standalone_html_and_export_static_assets(self, tmp_path):
        w = phase_plane(models.SupHopf(a=np.array([0.2])))

        html_wasm = tmp_path / "offline_wasm.html"
        w.to_standalone_html(html_wasm, title="SupHopf Offline", include_wasm=True)
        txt_wasm = html_wasm.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in txt_wasm
        assert "globalThis.__TVB_DYN_ASSETS__" in txt_wasm
        assert '"wasmBase64"' in txt_wasm
        assert '"coreMjsSource"' in txt_wasm
        assert '"workerSource"' in txt_wasm

        html_light = tmp_path / "lightweight.html"
        w.to_standalone_html(html_light, title="SupHopf Light", include_wasm=False)
        txt_light = html_light.read_text(encoding="utf-8")
        assert "globalThis.__TVB_DYN_ASSETS__ = {" not in txt_light
        assert '"wasmBase64"' not in txt_light
        assert len(txt_light) < len(txt_wasm)

        assets_dir = tmp_path / "static_out"
        copied = export_static_assets(assets_dir)
        for fname in ("widget.js", "widget.css", "tvb_dyn_core.wasm", "tvb_dyn_core.mjs", "tvb_dyn_worker.js"):
            assert fname in copied
            assert copied[fname].is_file()
            assert copied[fname].stat().st_size == (STATIC_DIR / fname).stat().st_size

    def test_custom_msg_request_dyn_assets_and_tikz(self):
        w = phase_plane(models.SupHopf())
        sent: list[tuple[dict, list[bytes]]] = []

        def _capture_send(content, buffers=None):
            sent.append((content, list(buffers or ())))

        w.send = _capture_send  # type: ignore[method-assign]

        # Test primary request_dyn_assets message
        w._on_custom_msg(w, {"type": "request_dyn_assets"}, [])
        assert len(sent) == 1
        msg, bufs = sent[0]
        assert msg["type"] == "dyn_assets"
        assert len(bufs) == 3
        assert bufs[0] == (STATIC_DIR / "tvb_dyn_core.wasm").read_bytes()
        assert bufs[1] == (STATIC_DIR / "tvb_dyn_core.mjs").read_bytes()
        assert bufs[2] == (STATIC_DIR / "tvb_dyn_worker.js").read_bytes()

        # Test legacy alias request_auto_assets
        w._on_custom_msg(w, {"type": "request_auto_assets"}, [])
        assert len(sent) == 2
        assert sent[1][0]["type"] == "dyn_assets"
        assert len(sent[1][1]) == 3

        # Test TikZ export messages
        w._on_custom_msg(w, {"type": "export_tikz"}, [])
        assert sent[-1][0]["type"] == "tikz_data"
        assert r"\begin{tikzpicture}" in sent[-1][0]["content"]

        w._on_custom_msg(w, {"type": "export_bifurcation_tikz"}, [])
        assert sent[-1][0]["type"] == "tikz_data"
        assert sent[-1][0]["filename"] == "bifurcation.tex"

    def test_headless_repr_raises_clear_import_error_without_anywidget(self):
        w = phase_plane(models.SupHopf())
        if not HAS_ANYWIDGET:
            with pytest.raises(ImportError, match="anywidget>=0.9"):
                w._repr_mimebundle_()
            with pytest.raises(ImportError, match="anywidget>=0.9"):
                w._ipython_display_()


class TestBuildAndManifestChecks:
    """Verify frontend bundle consistency and Phase 4 WASM provenance manifest."""

    def test_build_frontend_check(self):
        script = PHASE_PLANE_DIR / "scripts" / "build_frontend.py"
        res = subprocess.run(
            [sys.executable, str(script), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"build_frontend.py --check failed:\n{res.stdout}\n{res.stderr}"

    def test_wasm_manifest_check(self):
        script = PHASE_PLANE_DIR / "scripts" / "wasm_manifest.py"
        res = subprocess.run(
            [
                sys.executable,
                str(script),
                "--tvb-library",
                str(TVB_LIBRARY_DIR),
                "--static-dir",
                str(STATIC_DIR),
                "--check",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"wasm_manifest.py --check failed:\n{res.stdout}\n{res.stderr}"


class TestWave2ARemediation:
    """Comprehensive regression tests for Wave 2A Python remediation fixes."""

    def test_tvb_model_table_matches_cpp_registry_and_pure_python_fallback_all_30(self, monkeypatch):
        from tvb.simulator.bifurcation import _ext
        from tvb.simulator.plot.phase_plane._tvb_model_table import TVB_MODEL_TABLE

        assert HAS_CPP is True
        cpp_models = {m["name"]: m for m in _ext.bif_ext.list_models()}
        assert set(TVB_MODEL_TABLE.keys()) == set(cpp_models.keys())
        assert len(TVB_MODEL_TABLE) == 30

        expected_keys = (
            "id",
            "name",
            "n_svar",
            "n_parm",
            "n_modes",
            "n_cvar",
            "n_lc_channels",
            "derived_size",
            "is_handwritten",
            "svar_names",
            "parm_names",
        )
        for name, cpp_entry in cpp_models.items():
            tbl_entry = TVB_MODEL_TABLE[name]
            for k in expected_keys:
                assert tbl_entry[k] == cpp_entry[k], (
                    f"Mismatch for {name}.{k}: table={tbl_entry[k]!r} vs cpp={cpp_entry[k]!r}"
                )

        # Verify from_tvb_model produces identical widget state with HAS_CPP=False
        for cls in _all_stock_tvb_model_classes():
            inst_cpp = cls()
            state_cpp = from_tvb_model(inst_cpp).to_widget_state()

            monkeypatch.setattr(_ext, "HAS_CPP", False)
            try:
                inst_py = cls()
                state_py = from_tvb_model(inst_py).to_widget_state()
            finally:
                monkeypatch.setattr(_ext, "HAS_CPP", True)

            assert state_py == state_cpp, f"Pure-Python fallback mismatch for {cls.__name__}"

    def test_kionex_apply_to_model_float_preservation_spatial_rejection_and_codim3_derived(self):
        # KIonEx Cm/tau_n/Vstar have float64 traits with int default arrays
        kion = models.KIonEx()
        w = phase_plane(kion)
        w.params = {**w.params, "Cm": 1.4, "tau_n": 4.5, "Vstar": -30.5}
        w.apply_to_model()
        assert float(kion.Cm[0]) == pytest.approx(1.4)
        assert float(kion.tau_n[0]) == pytest.approx(4.5)
        assert float(kion.Vstar[0]) == pytest.approx(-30.5)
        assert np.issubdtype(kion.Cm.dtype, np.floating)

        # Spatialized NArray (size != 1) must raise descriptive ValueError
        sh_spatial = models.SupHopf(a=np.array([-0.5, 0.2, 0.4]))
        w_sh = phase_plane(models.SupHopf())
        with pytest.raises(ValueError, match="non-scalar"):
            w_sh.apply_to_model(sh_spatial)

        # EpileptorCodim3 derived attrs E0..F2 skipped without silent corruption; editing warns
        ec3 = models.EpileptorCodim3()
        w_ec3 = phase_plane(ec3)
        orig_e0 = float(ec3.E0[0])
        w_ec3.params = {**w_ec3.params, "E0": orig_e0 + 0.25}
        with pytest.warns(UserWarning, match="derived parameter"):
            w_ec3.apply_to_model()
        assert float(ec3.E0[0]) == pytest.approx(orig_e0)

    def test_standalone_html_xss_and_json_safety(self, tmp_path):
        w = phase_plane(models.SupHopf(a=np.array([0.2])))
        out_html = tmp_path / "safe.html"
        evil_title = '</title><script>alert("xss")</script>'
        w.to_standalone_html(
            out_html,
            title=evil_title,
            views=[
                {
                    "presentation": "panels",
                    "panels": ["phase_plane"],
                    "custom_num": np.float64(1.5),
                    "custom_nan": float("nan"),
                }
            ],
            include_wasm=False,
        )
        txt = out_html.read_text(encoding="utf-8")
        assert "</title><script>" not in txt
        assert "&lt;/title&gt;&lt;script&gt;" in txt
        assert "NaN" not in txt.split("const viewConfigs = ", 1)[1].split(";", 1)[0]

        with pytest.raises(ValueError, match="</script"):
            w.to_standalone_html(
                tmp_path / "evil.html",
                on_render_js="console.log(1); </ScRiPt><script>alert(1)",
                include_wasm=False,
            )

    @pytest.mark.parametrize(
        "bad_ident",
        ["constructor", "__proto__", "prototype", "eval", "Function", "window", "globalThis", "return", "x;alert(1)", "1x"],
    )
    def test_modelspec_identifier_injection_rejected(self, bad_ident):
        with pytest.raises(ValueError, match="identifier"):
            ModelSpec.from_strings(
                equations={bad_ident: "0"},
                state_vars={bad_ident: (-1, 1)},
                params={},
            )
        with pytest.raises(ValueError, match="identifier"):
            ModelSpec.from_strings(
                equations={"x": "x"},
                state_vars={"x": (-1, 1)},
                params={bad_ident: (1.0, 0.0, 2.0)},
            )
        with pytest.raises(ValueError, match="identifier"):
            ModelSpec.from_strings(
                equations={"x": "x"},
                state_vars={"x": (-1, 1)},
                params={},
                custom_functions={bad_ident: (["u"], "u")},
            )
        with pytest.raises(ValueError, match="identifier"):
            ModelSpec.from_strings(
                equations={"x": "f(x)"},
                state_vars={"x": (-1, 1)},
                params={},
                custom_functions={"f": ([bad_ident], "1")},
            )

    def test_ast_expr_to_js_validation_heaviside_completeness_scope_and_cycles(self):
        # Direct string validation in ast_expr_to_js
        with pytest.raises(ValueError, match="Chained comparisons"):
            ast_expr_to_js("0 < x < 1")
        with pytest.raises(ValueError, match="direct function calls"):
            ast_expr_to_js("x.foo()")
        with pytest.raises(ValueError, match="Keyword arguments"):
            ast_expr_to_js("sin(x=1)")
        with pytest.raises(ValueError, match="Unsupported constant"):
            ast_expr_to_js("True")
        with pytest.raises(ValueError, match="Reserved"):
            ast_expr_to_js("window")
        with pytest.raises(ValueError, match="expects exactly 1"):
            ast_expr_to_js("Heaviside()")
        with pytest.raises(ValueError, match="expects exactly 2"):
            ast_expr_to_js("rww_H(x)")
        with pytest.raises(ValueError, match="nesting depth"):
            ast_expr_to_js("-" * 70 + "x")

        # Heaviside emits linear-size IIFE (no 2^k blowup on nesting)
        nested = "x"
        for _ in range(15):
            nested = f"Heaviside({nested})"
        js_nested = ast_expr_to_js(nested)
        assert "(v => (v > 0 ? 1 : (v < 0 ? 0 : 0.5)))" in js_nested
        assert len(js_nested) < 2000

        # Missing equations rejected
        with pytest.raises(ValueError, match="Missing equations"):
            ModelSpec.from_strings(
                equations={"x": "-x"},
                state_vars={"x": (-1, 1), "y": (-1, 1)},
                params={},
            )

        # Unbound state variable in custom function body rejected (matches rhs_function scope)
        with pytest.raises(ValueError, match="Unknown identifier"):
            ModelSpec.from_strings(
                equations={"x": "f(x)", "y": "-y"},
                state_vars={"x": (-1, 1), "y": (-1, 1)},
                params={"a": (1.0, 0.0, 2.0)},
                custom_functions={"f": (["u"], "u + y")},
            )

        # Direct and mutual circular custom functions rejected
        with pytest.raises(ValueError, match="Circular custom function"):
            ModelSpec.from_strings(
                equations={"x": "f(x)"},
                state_vars={"x": (-1, 1)},
                params={},
                custom_functions={"f": (["u"], "f(u)")},
            )
        with pytest.raises(ValueError, match="Circular custom function"):
            ModelSpec.from_strings(
                equations={"x": "f(x)"},
                state_vars={"x": (-1, 1)},
                params={},
                custom_functions={"f": (["u"], "g(u)"), "g": (["u"], "f(u)")},
            )

    def test_from_tvb_model_rejects_custom_model_subclass(self):
        from tvb.simulator.models.base import Model

        class _MyCustomModel(Model):
            state_variables = ("x",)
            _nvar = 1
            state_variable_range = {"x": np.array([-1.0, 1.0])}
            variables_of_interest = ("x",)

            def dfun(self, state_variables, coupling, local_coupling=0.0):
                return -state_variables

        with pytest.raises(ValueError, match="ModelSpec.from_strings"):
            from_tvb_model(_MyCustomModel())

        # Subclassing a stock model must also fail fast
        class _SubSupHopf(models.SupHopf):
            pass

        with pytest.raises(ValueError, match="ModelSpec.from_strings"):
            from_tvb_model(_SubSupHopf())

    def test_tikz_special_characters_and_nan_filtering(self):
        w = phase_plane("SupHopf")
        w.model_name = "Mod_$%&'_{}^~\\X"
        w.state_names = ["x_$%", "y_#&^~"]
        w.nullcline_x = [[0.0, 0.0], [float("nan"), 1.0], [1.0, 1.0]]
        w.fixed_points = [[0.0, 0.0, "stable_node"], [float("inf"), 0.0, "saddle"]]
        tex = w.export_tikz(None)
        assert "xlabel={x\\_\\$\\%}" in tex
        assert "ylabel={y\\_\\#\\&\\textasciicircum{}\\textasciitilde{}}" in tex
        assert "xlabel=$" not in tex
        assert "nan" not in tex.lower()
        assert "inf" not in tex.lower()
        for esc in (r"\$", r"\%", r"\&", r"\{", r"\}", r"\textasciicircum{}", r"\textasciitilde{}", r"\textbackslash{}"):
            assert esc in tex

        w.bifurcation_branches = [
            {
                "id": "ep_1",
                "type": "EP",
                "param1": "a_%#&^~",
                "points": [
                    {"p": 0.0, "u": [0.0, 0.0], "stable": True},
                    {"p": float("nan"), "u": [1.0, 0.0], "stable": True},
                    {"p": 1.0, "u": [2.0, 0.0], "stable": True},
                ],
            }
        ]
        btex = w.export_bifurcation_tikz(None)
        assert "xlabel={a\\_\\%\\#\\&\\textasciicircum{}\\textasciitilde{}}" in btex
        assert "xlabel=$" not in btex
        assert "nan" not in btex.lower()

    def test_widget_parity_params_coercion_headless_validation_and_phase_plane_paths(self):
        from tvb.simulator.plot.phase_plane.widget import _read_static_text

        # Lazy _esm / _css should be pathlib.Path rather than eagerly read 980KB str
        assert isinstance(PhasePlaneWidget._esm, pathlib.Path)
        assert isinstance(PhasePlaneWidget._css, pathlib.Path)
        with pytest.raises(FileNotFoundError):
            _read_static_text("definitely_nonexistent_asset.js")

        # NumPy scalar coercion to plain Python float in params
        w = phase_plane("SupHopf", params={"a": np.float64(0.25)})
        assert type(w.params["a"]) is float
        w.params = {**w.params, "omega": np.float32(2.5)}
        assert type(w.params["omega"]) is float

        # Headless mutation validation & model_name switching clears model_spec
        if not HAS_ANYWIDGET:
            with pytest.raises(ValueError, match="display_mode"):
                w.display_mode = "invalid"
            with pytest.raises(ValueError, match="panel_layout"):
                w.panel_layout = "diagonal"
            with pytest.raises(ValueError, match="presentation"):
                w.presentation = "not_a_pres"
            with pytest.raises(ValueError, match="Invalid panels"):
                w.panels = ["phase_plane", "phase_plane"]

            assert w.model_spec is not None
            w.model_name = "fitzhugh_nagumo"
            assert w.model_spec is None
            assert w.state_names == ["v", "w"]

            # Headless ExperimentView type check + stubs + validation
            with pytest.raises(TypeError, match="PhasePlaneWidget"):
                ExperimentView(experiment="not_a_widget", panels=["phase_plane"])  # type: ignore[arg-type]
            ev = w.view(["phase_plane"])
            assert isinstance(ev.model_id, str) and len(ev.model_id) > 0
            ev.on_msg(lambda *a: None)
            ev.send({"type": "ping"})
            assert len(ev._sent_messages) == 1
            with pytest.raises(ValueError, match="Invalid panels"):
                ev.panels = []

        # phase_plane() honors display / coupling on ModelSpec & classic presets
        spec = from_tvb_model(models.JansenRit())
        w_spec = phase_plane(spec, display=["y1", "y2"], coupling=[0.3, 0.4], local_coupling=0.1)
        assert w_spec.display == [1, 2]
        assert w_spec.model_spec["coupling"] == [0.3, 0.4]
        assert w_spec.model_spec["local_coupling"] == [0.1]

        w_hr = phase_plane("hindmarsh_rose", display=["x", "z"])
        assert w_hr.display == [0, 2]

        with pytest.raises(ValueError, match="coupling"):
            phase_plane("fitzhugh_nagumo", coupling=0.5)
        with pytest.raises(ValueError, match="coupling"):
            phase_plane(["-x", "-y"], state_vars={"x": (-1, 1), "y": (-1, 1)}, params={}, coupling=0.5)

    def test_anywidget_integration_contract_with_mocked_anywidget(self, monkeypatch):
        """Exercise the HAS_ANYWIDGET=True class definitions using real traitlets/ipywidgets."""
        import importlib.util
        import types
        import ipywidgets

        fake_anywidget = types.ModuleType("anywidget")

        class _FakeAnyWidget(ipywidgets.DOMWidget):
            pass

        fake_anywidget.AnyWidget = _FakeAnyWidget  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "anywidget", fake_anywidget)

        widget_path = PHASE_PLANE_DIR / "widget.py"
        mod_spec = importlib.util.spec_from_file_location("_test_phase_plane_anywidget", widget_path)
        assert mod_spec is not None and mod_spec.loader is not None
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)

        assert mod.HAS_ANYWIDGET is True
        assert isinstance(mod.PhasePlaneWidget._esm, pathlib.Path)
        assert isinstance(mod.PhasePlaneWidget._css, pathlib.Path)

        w = mod.phase_plane("SupHopf", params={"a": np.float64(0.3)})
        assert isinstance(w, _FakeAnyWidget)
        assert type(w.params["a"]) is float
        assert w.model_spec is not None

        # Switching model_name to classic preset must clear model_spec
        w.model_name = "fitzhugh_nagumo"
        assert w.model_spec is None
        assert w.state_names == ["v", "w"]

        # ExperimentView binds to PhasePlaneWidget via Instance trait
        ev = w.view(["phase_plane", "parameters"])
        assert isinstance(ev, mod.ExperimentView)
        assert ev.experiment is w

    def test_neural_ode_from_tvb_model_and_apply_to_model(self):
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
            param_values={"I": 0.25},
            hidden_dims=(3,),
            activation="tanh",
            weights=weights,
            state_variable_range={"x": np.array([-2.0, 2.0]), "y": np.array([-2.0, 2.0])},
        )
        spec = from_tvb_model(node)
        assert spec.is_tvb_wasm is True
        assert spec.tvb_model_id == 13
        assert spec.tvb_model_name == "NeuralODE"
        assert spec.neural_ode is not None
        assert spec.neural_ode["n_svar"] == 2
        assert spec.neural_ode["n_parm"] == 1
        assert spec.neural_ode["activation"] == "tanh"
        assert len(spec.neural_ode["weights"]) == int(node.total_weights)

        state = spec.to_widget_state()
        assert state["tvb_model_id"] == 13
        assert "neural_ode" in state
        assert state["param_order"] == ["I"]

        w = phase_plane(node)
        assert w.model_spec is not None
        assert w.model_spec["tvb_model_id"] == 13
        assert w.params["I"] == pytest.approx(0.25)
        w.params = {"I": 0.75}
        w.apply_to_model()
        assert float(node.I[0]) == pytest.approx(0.75)
        assert float(node.param_values["I"][0]) == pytest.approx(0.75)

        # Reject ModelSpec(tvb_model_id=13) without neural_ode payload
        with pytest.raises(ValueError, match="neural_ode"):
            ModelSpec(
                equations={},
                state_vars={"x": (0.0, (-1.0, 1.0))},
                parameters={},
                tvb_model_id=13,
                tvb_model_name="NeuralODE",
            )

        # Reject non-zero local_coupling and non-empty coupling when n_cvar=0, n_lc=0
        with pytest.raises(ValueError, match="coupling"):
            from_tvb_model(node, coupling=[0.5])
        with pytest.raises(ValueError, match="local_coupling"):
            from_tvb_model(node, local_coupling=0.5)
        with pytest.raises(ValueError, match="coupling"):
            phase_plane(spec, coupling=[0.5])
        with pytest.raises(ValueError, match="local_coupling"):
            phase_plane(spec, local_coupling=0.5)
        # Empty coupling and zero local_coupling accepted cleanly on ModelSpec
        w_empty = phase_plane(spec, coupling=[], local_coupling=0.0)
        assert w_empty.model_spec["coupling"] is None
        assert w_empty.model_spec["local_coupling"] is None

        # Multi-channel NeuralODE (n_cvar=2, n_lc_channels=2, n_parm=0) via phase_plane(ModelSpec, ...)
        node_mc = models.NeuralODE(
            state_variables=("x", "y"),
            cvar=[0, 1],
            n_lc_channels=2,
            param_names=(),
            hidden_dims=(4,),
            activation="tanh",
        )
        spec_mc = from_tvb_model(node_mc)
        assert spec_mc.parameters == {}
        w_mc = phase_plane(spec_mc, coupling=[0.1, 0.2], local_coupling=[0.3, 0.4])
        assert w_mc.model_spec["coupling"] == [0.1, 0.2]
        assert w_mc.model_spec["local_coupling"] == [0.3, 0.4]

        # Spatialized conditioning parameter rejected cleanly
        node_spatial = models.NeuralODE(
            state_variables=("x", "y"),
            cvar=[],
            param_names=("I",),
            param_values={"I": np.array([0.1, 0.2])},
            hidden_dims=(3,),
            activation="tanh",
            weights=weights,
        )
        with pytest.raises(ValueError, match="scalar parameters"):
            from_tvb_model(node_spatial)

