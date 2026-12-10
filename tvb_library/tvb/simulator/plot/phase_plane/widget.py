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

"""Interactive phase-plane and bifurcation widget for TVB neural mass models.

Two usage modes:
  1. Jupyter / VS Code / JupyterLite – ``anywidget`` wrapper; JS + ``tvb_dyn_core.wasm``
     computes all dynamics and AUTO2000 bifurcation continuation client-side.
  2. Standalone HTML & static sites – export via :meth:`PhasePlaneWidget.to_standalone_html`
     or :func:`export_static_assets` (zero Python kernel required).

When ``anywidget`` is not installed (e.g. headless HPC environments), the widget
gracefully degrades to a headless Python object supporting state inspection,
``apply_to_model()``, ``widget_state_payload()``, ``export_static_assets()``,
``export_bifurcation_tikz()``, and ``to_standalone_html()``.
"""

from __future__ import annotations

import base64
import copy
import html as _html
import json
import math
import pathlib
import re
import shutil
import uuid
import warnings
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from tvb.simulator.bifurcation.tikz import _escape_latex
from tvb.simulator.plot.phase_plane._tvb_model_table import TVB_MODEL_TABLE
from tvb.simulator.plot.phase_plane.model_spec import (
    ModelSpec,
    _pack_coupling_list,
    from_tvb_model,
)

_STATIC_DIR = pathlib.Path(__file__).parent / "static"

STATIC_ASSET_NAMES: tuple[str, ...] = (
    "widget.js",
    "widget.css",
    "tvb_dyn_core.wasm",
    "tvb_dyn_core.mjs",
    "tvb_dyn_worker.js",
)

PANEL_NAMES: frozenset[str] = frozenset(
    {
        "model",
        "parameters",
        "projection",
        "limits",
        "noise",
        "layers",
        "editor",
        "export",
        "comparison",
        "phase_plane",
        "time_series",
        "sweep",
        "bifurcation",
    }
)

PRESENTATION_NAMES: tuple[str, ...] = (
    "panels",
    "figure",
    "bench",
    "drawer",
    "comparison",
    "lesson",
    "multiples",
    "navigator",
    "basin",
    "evidence",
    "prediction",
    "ensemble",
    "bifurcation",
)

DISPLAY_MODES: frozenset[str] = frozenset({"full", "phase_plane"})
PANEL_LAYOUTS: frozenset[str] = frozenset({"horizontal", "vertical"})

# Classic JS-builtin model metadata (kept for legacy string presets like FHN / HR)
_CLASSIC_PRESET_METADATA: dict[str, dict[str, Any]] = {
    "wilson_cowan": {
        "state_names": ["E", "I"],
        "param_info": {
            "aee": [0.0, 20.0, 10.0, "E->E coupling"],
            "aei": [0.0, 20.0, 10.0, "I->E coupling"],
            "aie": [0.0, 20.0, 10.0, "E->I coupling"],
            "aii": [0.0, 20.0, 2.0, "I->I coupling"],
            "Pe": [-10.0, 10.0, -2.0, "External E input"],
            "Pi": [-10.0, 10.0, -8.0, "External I input"],
            "ke": [0.1, 5.0, 1.0, "E sigmoid gain"],
            "ki": [0.1, 5.0, 1.0, "I sigmoid gain"],
            "thetae": [0.0, 10.0, 4.0, "E sigmoid threshold"],
            "thetai": [0.0, 10.0, 4.0, "I sigmoid threshold"],
        },
        "xlim": [-0.2, 1.2],
        "ylim": [-0.2, 1.2],
    },
    "fitzhugh_nagumo": {
        "state_names": ["v", "w"],
        "param_info": {
            "a": [-1.0, 2.0, 0.7, "Recovery offset"],
            "b": [0.0, 2.0, 0.8, "Recovery gain"],
            "epsilon": [0.001, 1.0, 0.08, "Time scale (epsilon)"],
            "I": [-2.0, 2.0, 0.5, "External current"],
        },
        "xlim": [-3.0, 3.0],
        "ylim": [-1.5, 2.0],
    },
    "mpr": {
        "state_names": ["r", "v"],
        "param_info": {
            "delta": [0.01, 5.0, 1.0, "Lorentzian half-width"],
            "eta_bar": [-20.0, 10.0, -5.0, "Mean excitability"],
            "J": [-20.0, 30.0, 15.0, "Synaptic coupling"],
            "I": [-10.0, 10.0, 0.0, "External input"],
        },
        "xlim": [0.0, 2.0],
        "ylim": [-4.0, 2.0],
    },
    "hindmarsh_rose": {
        "state_names": ["x", "y", "z"],
        "param_info": {
            "a": [0.5, 2.0, 1.0, "Cubic coefficient a"],
            "b": [1.0, 5.0, 3.0, "Quadratic coefficient b"],
            "c": [0.0, 2.0, 1.0, "Constant drive c"],
            "d": [1.0, 10.0, 5.0, "Quadratic loss d"],
            "I": [-2.0, 6.0, 3.0, "Applied current I"],
            "r": [0.0001, 0.01, 0.001, "Slow time scale r"],
            "s": [1.0, 8.0, 4.0, "Slow gain s"],
            "x_r": [-3.0, 0.0, -1.6, "Resting offset x_r"],
        },
        "xlim": [-3.0, 3.0],
        "ylim": [-20.0, 10.0],
    },
}

# Friendly aliases mapping string shorthands -> canonical TVB model class names
_TVB_MODEL_ALIASES: dict[str, str] = {
    "suphopf": "SupHopf",
    "sup_hopf": "SupHopf",
    "hopf": "SupHopf",
    "mpr": "MontbrioPazoRoxin",
    "montbrio": "MontbrioPazoRoxin",
    "montbrio_pazo_roxin": "MontbrioPazoRoxin",
    "wilson_cowan": "WilsonCowan",
    "wc": "WilsonCowan",
    "jansen_rit": "JansenRit",
    "jr": "JansenRit",
    "generic2d": "Generic2dOscillator",
    "g2do": "Generic2dOscillator",
    "generic_2d_oscillator": "Generic2dOscillator",
    "epileptor": "Epileptor",
    "epileptor2d": "Epileptor2D",
    "epileptor_2d": "Epileptor2D",
    "epileptor_codim3": "EpileptorCodim3",
    "kuramoto": "Kuramoto",
    "linear": "Linear",
    "hopfield": "Hopfield",
    "rww": "ReducedWongWang",
    "reduced_wong_wang": "ReducedWongWang",
    "rwwei": "ReducedWongWangExcInh",
    "zerlaut1": "ZerlautAdaptationFirstOrder",
    "zerlaut_first_order": "ZerlautAdaptationFirstOrder",
    "zerlaut2": "ZerlautAdaptationSecondOrder",
    "zerlaut_second_order": "ZerlautAdaptationSecondOrder",
    "cerebellar": "CerebellarMF",
    "cerebellar_mf": "CerebellarMF",
    "larter_breakspear": "LarterBreakspear",
    "zetterberg_jansen": "ZetterbergJansen",
    "kionex": "KIonEx",
}

_CLASSIC_ALIASES: dict[str, str] = {
    "fitzhugh_nagumo": "fitzhugh_nagumo",
    "fhn": "fitzhugh_nagumo",
    "hindmarsh_rose": "hindmarsh_rose",
    "hr": "hindmarsh_rose",
}

try:
    import anywidget
    import ipywidgets
    import traitlets

    HAS_ANYWIDGET: bool = True
except ImportError:
    anywidget = None  # type: ignore[assignment]
    ipywidgets = None  # type: ignore[assignment]
    traitlets = None  # type: ignore[assignment]
    HAS_ANYWIDGET = False


_CODIM3_DERIVED_ATTRS: dict[str, frozenset[str]] = {
    "EpileptorCodim3": frozenset({"E0", "E1", "E2", "F0", "F1", "F2"}),
    "EpileptorCodim3SlowMod": frozenset(
        {
            "G0",
            "G1",
            "G2",
            "H0",
            "H1",
            "H2",
            "L0",
            "L1",
            "L2",
            "M0",
            "M1",
            "M2",
        }
    ),
}

_CLOSING_SCRIPT_RE = re.compile(r"</\s*script", re.IGNORECASE)


def _read_static_text(filename: str) -> str:
    path = _STATIC_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing static phase_plane asset: {path}")
    return path.read_text(encoding="utf-8")


def _coerce_params_dict(params: Mapping[str, Any]) -> dict[str, float]:
    """Convert parameter mapping values to plain Python floats for JSON/anywidget sync."""
    return {str(k): float(v) for k, v in params.items()}


def _resolve_target_dtype(target: Any, attr_name: str, current: Any) -> Any:
    """Return the declared trait numpy dtype if available, else infer from *current*."""
    trait = getattr(type(target), attr_name, None)
    if trait is not None:
        trait_dtype = getattr(trait, "dtype", None)
        if trait_dtype is not None:
            try:
                return np.dtype(trait_dtype)
            except TypeError:
                pass
        field_type = getattr(trait, "field_type", None)
        if field_type in (bool, int, float):
            return np.dtype(field_type)
    if isinstance(current, np.ndarray):
        return current.dtype
    if isinstance(current, (bool, np.bool_)):
        return np.dtype(bool)
    if isinstance(current, (int, np.integer)):
        return np.dtype(int)
    return np.dtype(np.float64)


def _read_static_bytes(filename: str) -> bytes:
    path = _STATIC_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing static phase_plane asset: {path}")
    return path.read_bytes()


def _to_json_safe(obj: Any) -> Any:
    """Recursively sanitize NumPy scalars/arrays and non-finite floats for JSON."""
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return obj


def _is_tvb_model_instance(obj: Any) -> bool:
    """Return True if *obj* is a :class:`tvb.simulator.models.Model` instance."""
    try:
        from tvb.simulator.models.base import Model

        return isinstance(obj, Model)
    except Exception:
        return False


def export_static_assets(out_dir: str | pathlib.Path) -> dict[str, pathlib.Path]:
    """Copy all frontend & WASM static assets needed for static hosting into *out_dir*.

    Copies ``widget.js``, ``widget.css``, ``tvb_dyn_core.wasm``,
    ``tvb_dyn_core.mjs``, and ``tvb_dyn_worker.js``.
    """
    dest = pathlib.Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    copied: dict[str, pathlib.Path] = {}
    for name in STATIC_ASSET_NAMES:
        src = _STATIC_DIR / name
        if not src.is_file():
            raise FileNotFoundError(f"Required static asset missing: {src}")
        target = dest / name
        shutil.copy2(src, target)
        copied[name] = target
    return copied


def _convert_bifurcation_diagram_to_widget_state(
    diagram_or_branch: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Convert a Phase 3 ``BifurcationDiagram`` or ``BifurcationBranch`` to widget state."""
    from tvb.simulator.bifurcation.types import BifurcationBranch, BifurcationDiagram

    if isinstance(diagram_or_branch, BifurcationBranch):
        branches_in = [diagram_or_branch]
        model_name = diagram_or_branch.model_name
    elif isinstance(diagram_or_branch, BifurcationDiagram):
        branches_in = list(diagram_or_branch.branches)
        model_name = diagram_or_branch.model_name
    else:
        raise TypeError(
            "diagram must be a BifurcationDiagram or BifurcationBranch; "
            f"got {type(diagram_or_branch).__name__}."
        )

    widget_branches: list[dict[str, Any]] = []
    widget_sps: list[dict[str, Any]] = []
    branch_counts: dict[str, int] = {}
    sp_counts: dict[str, int] = {}
    active_params: list[str] = []

    for br in branches_in:
        btype = str(br.kind)
        prefix = btype.lower()
        branch_counts[prefix] = branch_counts.get(prefix, 0) + 1
        branch_id = f"{prefix}_{branch_counts[prefix]}"
        p1_name = br.param_names[0] if len(br.param_names) >= 1 else None
        p2_name = br.param_names[1] if len(br.param_names) >= 2 else None
        if p1_name and p1_name not in active_params:
            active_params.append(p1_name)
        if p2_name and p2_name not in active_params:
            active_params.append(p2_name)

        pts: list[dict[str, Any]] = []
        n_pts = len(br)
        for i in range(n_pts):
            u_row = [float(x) for x in br.u[i]] if br.u.shape[0] > i else []
            pt_entry: dict[str, Any] = {
                "p": float(br.param1[i]),
                "u": u_row,
                "stable": bool(br.stable[i]) if br.stable.size > i else True,
                "ty": None,
                "lab": 0,
            }
            if br.param2 is not None and br.param2.size > i:
                pt_entry["p2"] = float(br.param2[i])
            if br.is_lc:
                pt_entry["u_max"] = u_row
                if br.u_min is not None and br.u_min.shape[0] > i:
                    pt_entry["u_min"] = [float(x) for x in br.u_min[i]]
                else:
                    pt_entry["u_min"] = u_row
                if br.period is not None and br.period.size > i:
                    pt_entry["period"] = float(br.period[i])
            pts.append(pt_entry)

        widget_branches.append(
            {
                "id": branch_id,
                "type": btype,
                "param1": p1_name,
                "param2": p2_name,
                "points": pts,
            }
        )

        for sp in br.special_points_list:
            ty = str(sp.kind)
            if ty in ("EP", "MX", "RG"):
                continue
            sp_counts[ty] = sp_counts.get(ty, 0) + 1
            sp_id = f"{ty}{sp_counts[ty]}"
            sp_entry: dict[str, Any] = {
                "id": sp_id,
                "label": sp_id,
                "ty": ty,
                "lab": int(sp.lab),
                "p": float(sp.param1),
                "u": [float(x) for x in sp.state],
                "branch_id": branch_id,
                "param1": p1_name,
                "param2": p2_name,
                "can_switch_lc": ty == "HB",
                "can_trace_2d": ty in ("LP", "HB", "LPC", "PD", "TR"),
            }
            if sp.param2 is not None:
                sp_entry["p2"] = float(sp.param2)
            if sp.period is not None:
                sp_entry["period"] = float(sp.period)
            widget_sps.append(sp_entry)

    has_1d = any(not br.is_2d for br in branches_in)
    has_2d = any(br.is_2d for br in branches_in)
    cfg: dict[str, Any] = {}
    if active_params:
        cfg["param1"] = active_params[0]
    if len(active_params) >= 2:
        cfg["param2"] = active_params[1]
    if has_2d and not has_1d:
        cfg["viewMode"] = "2d"
    elif has_1d:
        cfg["viewMode"] = "1d"

    meta: dict[str, Any] = {
        "status": "complete",
        "error": None,
        "stale": False,
        "active_params": active_params,
        "source": "python_bifurcation",
        "model_name": model_name,
    }
    return widget_branches, widget_sps, cfg, meta


# ---------------------------------------------------------------------------
# Headless fallback base class when anywidget is not installed
# ---------------------------------------------------------------------------

_DEFAULT_WIDGET_FIELDS: dict[str, Any] = {
    "model_name": "wilson_cowan",
    "params": {},
    "param_info": {},
    "state_names": ["x", "y"],
    "x0": 0.1,
    "y0": 0.1,
    "xlim": [-0.5, 1.5],
    "ylim": [-0.5, 1.5],
    "t_max": 100.0,
    "dt": 0.01,
    "nullcline_x": [],
    "nullcline_y": [],
    "vector_field": [],
    "fixed_points": [],
    "trajectory": [],
    "sweep_results": [],
    "sweep_fixed_points": [],
    "sweep_running": False,
    "sweep_metadata": {},
    "show_nullclines": True,
    "show_vector_field": True,
    "show_trajectory": True,
    "show_fixed_points": True,
    "integrator": "rk4",
    "noise_enable": False,
    "noise_sigma": [],
    "noise_seed": 0,
    "reference_trajectory": [],
    "reference_scene": {},
    "initial_conditions": [],
    "observation_cards": [],
    "show_reference": True,
    "reference_metadata": {},
    "trajectory_fraction": 1.0,
    "model_spec": None,
    "display": [0, 1],
    "clamped": None,
    "display_mode": "full",
    "panels": [],
    "visible_parameters": None,
    "panel_layout": "horizontal",
    "presentation": "panels",
    "view_switcher": False,
    "sweep_param": "",
    "experiment_id": "",
    "bifurcation_branches": [],
    "bifurcation_special_points": [],
    "bifurcation_config": {},
    "bifurcation_running": False,
    "bifurcation_metadata": {},
    "bifurcation_presets": [],
    "wasm_url": "",
    "worker_url": "",
    "auto_wasm_url": "",
    "auto_worker_url": "",
}


class _HeadlessWidgetBase:
    """Lightweight base class used when ``anywidget`` is not installed."""

    _esm = _STATIC_DIR / "widget.js"
    _css = _STATIC_DIR / "widget.css"

    def __init__(self, **kwargs: Any) -> None:
        object.__setattr__(self, "_initialized", False)
        object.__setattr__(self, "_updating_model", False)
        object.__setattr__(self, "model_id", uuid.uuid4().hex)
        object.__setattr__(self, "_msg_callbacks", [])
        object.__setattr__(self, "_sent_messages", [])
        for k, default in _DEFAULT_WIDGET_FIELDS.items():
            object.__setattr__(self, k, copy.deepcopy(default))
        for k, v in kwargs.items():
            if k not in _DEFAULT_WIDGET_FIELDS:
                raise TypeError(f"Unknown widget attribute: {k!r}")
            setattr(self, k, v)
        self._validate_headless_fields()
        object.__setattr__(self, "_initialized", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "params" and isinstance(value, Mapping):
            value = _coerce_params_dict(value)
        elif name == "display_mode" and value not in DISPLAY_MODES:
            raise ValueError(
                f"display_mode must be one of {DISPLAY_MODES}, got {value!r}"
            )
        elif name == "panel_layout" and value not in PANEL_LAYOUTS:
            raise ValueError(
                f"panel_layout must be one of {PANEL_LAYOUTS}, got {value!r}"
            )
        elif name == "presentation" and value not in PRESENTATION_NAMES:
            raise ValueError(
                f"presentation must be one of {PRESENTATION_NAMES}, got {value!r}"
            )
        elif name == "panels":
            panel_list = list(value)
            if panel_list and (
                len(set(panel_list)) != len(panel_list)
                or not set(panel_list) <= PANEL_NAMES
            ):
                raise ValueError(f"Invalid panels: {panel_list!r}")
            value = panel_list
        object.__setattr__(self, name, value)
        if (
            name == "model_name"
            and getattr(self, "_initialized", False)
            and not getattr(self, "_updating_model", False)
            and value in _CLASSIC_PRESET_METADATA
            and hasattr(self, "_update_classic_model")
        ):
            object.__setattr__(self, "_updating_model", True)
            try:
                object.__setattr__(self, "model_spec", None)
                object.__setattr__(self, "_model_spec_obj", None)
                object.__setattr__(self, "_tvb_model", None)
                self._update_classic_model()
            finally:
                object.__setattr__(self, "_updating_model", False)

    def _validate_headless_fields(self) -> None:
        if self.display_mode not in DISPLAY_MODES:
            raise ValueError(
                f"display_mode must be one of {DISPLAY_MODES}, got {self.display_mode!r}"
            )
        if self.panel_layout not in PANEL_LAYOUTS:
            raise ValueError(
                f"panel_layout must be one of {PANEL_LAYOUTS}, got {self.panel_layout!r}"
            )
        if self.presentation not in PRESENTATION_NAMES:
            raise ValueError(
                f"presentation must be one of {PRESENTATION_NAMES}, got {self.presentation!r}"
            )
        if self.panels:
            if len(set(self.panels)) != len(self.panels) or not set(self.panels) <= PANEL_NAMES:
                raise ValueError(f"Invalid panels: {self.panels!r}")

    def on_msg(self, callback: Callable[..., Any]) -> None:
        self._msg_callbacks.append(callback)

    def send(self, content: dict[str, Any], buffers: Sequence[bytes] | None = None) -> None:
        self._sent_messages.append((dict(content), list(buffers or ())))

    def _repr_mimebundle_(self, *args: Any, **kwargs: Any) -> Any:
        raise ImportError(
            "Install anywidget>=0.9 for interactive Jupyter widgets: pip install anywidget"
        )

    def _ipython_display_(self, *args: Any, **kwargs: Any) -> Any:
        raise ImportError(
            "Install anywidget>=0.9 for interactive Jupyter widgets: pip install anywidget"
        )


# ---------------------------------------------------------------------------
# Shared PhasePlaneWidget mixin (used by both AnyWidget and Headless modes)
# ---------------------------------------------------------------------------


class _PhasePlaneMixin:
    """Core logic shared between live ``anywidget`` and headless widget modes."""

    PANEL_NAMES = PANEL_NAMES
    _DISPLAY_MODES = DISPLAY_MODES

    STABILITY_MARKERS = {
        "stable_node": ("circle", "green!70!black", "green!70!black"),
        "stable_focus": ("circle", "green!70!black", "green!70!black"),
        "unstable_node": ("circle", "red!70!black", "white"),
        "unstable_focus": ("circle", "red!70!black", "white"),
        "saddle": ("diamond", "purple", "purple"),
    }

    _tvb_model: Any = None
    _model_spec_obj: ModelSpec | None = None

    def _init_phase_plane(
        self,
        model: Any = None,
        *,
        diagram: Any = None,
        kwargs: dict[str, Any],
    ) -> None:
        explicit_spec = kwargs.get("model_spec")
        if model is not None:
            if _is_tvb_model_instance(model):
                self._tvb_model = model
                if explicit_spec is None:
                    spec_obj = from_tvb_model(model)
                    self._model_spec_obj = spec_obj
                    explicit_spec = spec_obj.to_widget_state()
            elif isinstance(model, ModelSpec):
                self._model_spec_obj = model
                if explicit_spec is None:
                    explicit_spec = model.to_widget_state()

        if explicit_spec is not None:
            self.set_model_spec(explicit_spec)
        else:
            self._update_classic_model()

        self.experiment_id = getattr(self, "model_id", "")

        # Re-apply explicit overrides passed to __init__
        for name in (
            "params",
            "xlim",
            "ylim",
            "x0",
            "y0",
            "dt",
            "t_max",
            "display",
            "clamped",
            "state_names",
            "param_info",
            "integrator",
            "noise_enable",
            "noise_sigma",
            "visible_parameters",
            "wasm_url",
            "worker_url",
            "auto_wasm_url",
            "auto_worker_url",
        ):
            if name in kwargs and kwargs[name] is not None:
                if name == "params":
                    self.params = _coerce_params_dict({**self.params, **kwargs[name]})
                else:
                    setattr(self, name, kwargs[name])

        if diagram is not None:
            self.set_bifurcation_diagram(diagram)
            if "presentation" not in kwargs:
                self.presentation = "bifurcation"

        self.on_msg(self._on_custom_msg)

    def _update_classic_model(self) -> None:
        """Populate metadata for classic JS preset models."""
        preset = _CLASSIC_PRESET_METADATA.get(
            self.model_name, _CLASSIC_PRESET_METADATA["wilson_cowan"]
        )
        self.param_info = copy.deepcopy(preset["param_info"])
        self.state_names = list(preset["state_names"])
        self.params = {k: float(v[2]) for k, v in preset["param_info"].items()}
        self.xlim = list(preset["xlim"])
        self.ylim = list(preset["ylim"])
        self.x0 = float(self.xlim[0] + 0.1 * (self.xlim[1] - self.xlim[0]))
        self.y0 = float(self.ylim[0] + 0.1 * (self.ylim[1] - self.ylim[0]))
        self.display = [0, 1] if len(self.state_names) > 1 else [0]
        self.clamped = None

    def set_model_spec(self, spec: dict[str, Any] | ModelSpec) -> None:
        """Load a TVB WASM or custom ODE model from a :class:`ModelSpec` or dict."""
        if isinstance(spec, ModelSpec):
            self._model_spec_obj = spec
            spec_dict = spec.to_widget_state()
        else:
            spec_dict = copy.deepcopy(dict(spec))

        self.model_spec = spec_dict
        tvb_id = spec_dict.get("tvb_model_id", -1)
        if isinstance(tvb_id, int) and tvb_id >= 0:
            self.model_name = str(
                spec_dict.get("tvb_model_name") or spec_dict.get("name") or "custom"
            )
        else:
            self.model_name = "custom"

        params = {
            n: float(v["default"]) for n, v in spec_dict.get("parameters", {}).items()
        }
        self.params = params

        param_info: dict[str, list[Any]] = {}
        for n, v in spec_dict.get("parameters", {}).items():
            lo, hi = float(v["range"][0]), float(v["range"][1])
            doc = v.get("doc") or f"Parameter {n}"
            param_info[n] = [lo, hi, float(v["default"]), doc]
        self.param_info = param_info

        state_vars = spec_dict.get("state_vars", {})
        state_names = list(state_vars.keys())
        self.state_names = state_names

        display = list(spec_dict.get("display", [0, min(1, max(0, len(state_names) - 1))]))
        if len(state_names) == 1:
            display = [0]
        self.display = display

        if state_names:
            first = state_names[display[0]]
            lo, hi = state_vars[first]["range"]
            self.xlim = [float(lo), float(hi)]
            self.x0 = float(state_vars[first]["default"])
        if len(state_names) > 1 and len(display) > 1:
            second = state_names[display[1]]
            lo, hi = state_vars[second]["range"]
            self.ylim = [float(lo), float(hi)]
            self.y0 = float(state_vars[second]["default"])
        else:
            self.ylim = [-1.0, 1.0]
            self.y0 = 0.0

        n = len(state_names)
        clamped: list[float | None] = []
        for i, name in enumerate(state_names):
            if i in display:
                clamped.append(None)
            else:
                sv_entry = state_vars[name]
                if "default" in sv_entry and sv_entry["default"] is not None:
                    clamped.append(float(sv_entry["default"]))
                else:
                    lo, hi = sv_entry["range"]
                    clamped.append(0.5 * (float(lo) + float(hi)))
        self.clamped = clamped

        self.integrator = str(spec_dict.get("integrator", "rk4"))
        noise_per_var = spec_dict.get("noise_per_var")
        self.noise_sigma = list(noise_per_var) if noise_per_var is not None else [0.0] * n
        self.noise_enable = noise_per_var is not None

        if spec_dict.get("visible_parameters") is not None:
            self.visible_parameters = list(spec_dict["visible_parameters"])
        if spec_dict.get("dt") is not None:
            self.dt = float(spec_dict["dt"])
        if spec_dict.get("t_max") is not None:
            self.t_max = float(spec_dict["t_max"])

    def set_bifurcation_diagram(self, diagram_or_branch: Any) -> None:
        """Pre-populate widget bifurcation branches & special points from Phase 3 results."""
        branches, sps, cfg, meta = _convert_bifurcation_diagram_to_widget_state(
            diagram_or_branch
        )
        self.bifurcation_branches = branches
        self.bifurcation_special_points = sps
        self.bifurcation_config = {**(self.bifurcation_config or {}), **cfg}
        self.bifurcation_metadata = meta

    def apply_to_model(self, model: Any = None) -> Any:
        """Write tuned ``self.params`` back into a TVB ``Model`` instance and reconfigure it.

        Parameters
        ----------
        model : tvb.simulator.models.Model, optional
            Target model to update. Defaults to the TVB model attached when
            creating this widget.

        Returns
        -------
        tvb.simulator.models.Model
            The updated model instance.
        """
        target = model if model is not None else self._tvb_model
        if target is None:
            raise ValueError(
                "No TVB Model instance attached to this widget; pass model=... explicitly."
            )

        # Group indexed parameters (e.g. 'P_e:0', 'P_e:1', ...) separately from scalars
        indexed_updates: dict[str, dict[int, float]] = {}
        scalar_updates: dict[str, float] = {}
        for key, raw_val in (self.params or {}).items():
            if ":" in key:
                base, idx_s = key.split(":", 1)
                indexed_updates.setdefault(base, {})[int(idx_s)] = float(raw_val)
            else:
                scalar_updates[key] = float(raw_val)

        derived_attrs = _CODIM3_DERIVED_ATTRS.get(type(target).__name__, frozenset())

        for key, val in scalar_updates.items():
            if not hasattr(target, key):
                continue
            current = getattr(target, key)
            if key in derived_attrs:
                try:
                    cur_arr = np.asarray(current, dtype=np.float64).ravel()
                    cur_val = float(cur_arr[0]) if cur_arr.size == 1 else float("nan")
                except Exception:
                    cur_val = float("nan")
                if not math.isfinite(cur_val) or abs(val - cur_val) > 1e-12:
                    warnings.warn(
                        f"Skipping read-only derived parameter "
                        f"{type(target).__name__}.{key!r}; edit the arc endpoint "
                        f"parameters instead.",
                        UserWarning,
                        stacklevel=2,
                    )
                continue

            target_dt = _resolve_target_dtype(target, key, current)
            is_node_param = hasattr(target, "set_param") and key in getattr(
                target, "param_names", ()
            )
            if isinstance(current, np.ndarray):
                if current.size != 1:
                    raise ValueError(
                        f"Cannot apply scalar widget parameter {key!r} to non-scalar "
                        f"{type(target).__name__}.{key} with shape {current.shape} "
                        f"(size {current.size})."
                    )
                if target_dt == np.bool_:
                    new_arr = np.array([bool(round(val))], dtype=bool)
                elif np.issubdtype(target_dt, np.integer):
                    new_arr = np.array([int(round(val))], dtype=target_dt)
                else:
                    new_arr = np.array([float(val)], dtype=target_dt)
                reshaped = new_arr.reshape(current.shape)
                if is_node_param:
                    target.set_param(key, reshaped)
                else:
                    setattr(target, key, reshaped)
            elif is_node_param:
                target.set_param(key, float(val))
            elif target_dt == np.bool_ or isinstance(current, (bool, np.bool_)):
                setattr(target, key, bool(round(val)))
            elif np.issubdtype(target_dt, np.integer) or isinstance(current, (int, np.integer)):
                setattr(target, key, int(round(val)))
            else:
                setattr(target, key, float(val))

        for base, idx_map in indexed_updates.items():
            if not hasattr(target, base):
                continue
            current = getattr(target, base)
            target_dt = _resolve_target_dtype(target, base, current)
            arr = np.array(current, dtype=target_dt, copy=True)
            flat = arr.ravel()
            for idx, val in idx_map.items():
                if 0 <= idx < flat.size:
                    if target_dt == np.bool_:
                        flat[idx] = bool(round(val))
                    elif np.issubdtype(target_dt, np.integer):
                        flat[idx] = int(round(val))
                    else:
                        flat[idx] = float(val)
            setattr(target, base, arr)

        if hasattr(target, "configure"):
            target.configure()
        elif hasattr(target, "update_derived_parameters"):
            target.update_derived_parameters()
        return target

    def widget_state_payload(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of all widget traits for static hydration."""
        payload = {
            "model_name": self.model_name,
            "params": self.params,
            "param_info": self.param_info,
            "state_names": self.state_names,
            "x0": self.x0,
            "y0": self.y0,
            "xlim": self.xlim,
            "ylim": self.ylim,
            "t_max": self.t_max,
            "dt": self.dt,
            "show_nullclines": self.show_nullclines,
            "show_vector_field": self.show_vector_field,
            "show_trajectory": self.show_trajectory,
            "show_fixed_points": self.show_fixed_points,
            "nullcline_x": self.nullcline_x,
            "nullcline_y": self.nullcline_y,
            "vector_field": self.vector_field,
            "fixed_points": self.fixed_points,
            "trajectory": self.trajectory,
            "sweep_results": self.sweep_results,
            "sweep_fixed_points": self.sweep_fixed_points,
            "sweep_param": self.sweep_param,
            "sweep_running": False,
            "sweep_metadata": self.sweep_metadata,
            "model_spec": self.model_spec,
            "display": list(self.display) if self.display else [0, 1],
            "clamped": list(self.clamped) if self.clamped is not None else None,
            "integrator": self.integrator,
            "noise_enable": self.noise_enable,
            "noise_sigma": self.noise_sigma,
            "noise_seed": self.noise_seed,
            "reference_trajectory": self.reference_trajectory,
            "reference_scene": self.reference_scene,
            "initial_conditions": self.initial_conditions,
            "observation_cards": self.observation_cards,
            "show_reference": self.show_reference,
            "reference_metadata": self.reference_metadata,
            "trajectory_fraction": self.trajectory_fraction,
            "display_mode": self.display_mode,
            "panels": list(self.panels),
            "visible_parameters": (
                list(self.visible_parameters)
                if self.visible_parameters is not None
                else None
            ),
            "panel_layout": self.panel_layout,
            "presentation": self.presentation,
            "view_switcher": self.view_switcher,
            "bifurcation_branches": self.bifurcation_branches,
            "bifurcation_special_points": self.bifurcation_special_points,
            "bifurcation_config": self.bifurcation_config,
            "bifurcation_running": False,
            "bifurcation_metadata": self.bifurcation_metadata,
            "bifurcation_presets": self.bifurcation_presets,
            "wasm_url": self.wasm_url,
            "worker_url": self.worker_url,
            "auto_wasm_url": self.auto_wasm_url,
            "auto_worker_url": self.auto_worker_url,
        }
        return _to_json_safe(payload)

    def export_static_assets(self, out_dir: str | pathlib.Path) -> dict[str, pathlib.Path]:
        """Copy frontend and WASM static assets into *out_dir*."""
        return export_static_assets(out_dir)

    def view(
        self,
        panels: Sequence[str],
        *,
        parameters: Sequence[str] | None = None,
        layout: str = "horizontal",
    ) -> ExperimentView:
        """Create a separately displayable view sharing this experiment."""
        return ExperimentView(
            experiment=self,
            panels=list(panels),
            visible_parameters=list(parameters) if parameters is not None else None,
            panel_layout=layout,
        )

    def explore(
        self,
        presentation: str = "figure",
        *,
        parameters: Sequence[str] | None = None,
    ) -> ExperimentView:
        """Create a linked view with a picker for the experimental layouts."""
        return ExperimentView(
            experiment=self,
            panels=["phase_plane"],
            presentation=presentation,
            visible_parameters=list(parameters) if parameters is not None else None,
            view_switcher=True,
        )

    def present(
        self,
        presentation: str = "figure",
        *,
        parameters: Sequence[str] | None = None,
    ) -> ExperimentView:
        """Create a composed presentation view sharing this experiment."""
        return ExperimentView(
            experiment=self,
            panels=["phase_plane"],
            presentation=presentation,
            visible_parameters=list(parameters) if parameters is not None else None,
        )

    # ── Standalone HTML export ──

    def _get_esm_source(self) -> str:
        esm = getattr(self, "_esm", None)
        if isinstance(esm, pathlib.Path):
            if not esm.is_file():
                raise FileNotFoundError(f"Missing static phase_plane asset: {esm}")
            return esm.read_text(encoding="utf-8")
        if isinstance(esm, str) and esm:
            return esm
        return _read_static_text("widget.js")

    def _get_css_source(self) -> str:
        css = getattr(self, "_css", None)
        if isinstance(css, pathlib.Path):
            if not css.is_file():
                raise FileNotFoundError(f"Missing static phase_plane asset: {css}")
            return css.read_text(encoding="utf-8")
        if isinstance(css, str) and css:
            return css
        return _read_static_text("widget.css")

    def to_standalone_html(
        self,
        filename: str | pathlib.Path,
        title: str = "TVB Phase Plane",
        *,
        on_render_js: str = "",
        views: list[dict[str, Any]] | None = None,
        include_wasm: bool = True,
        include_auto: bool | None = None,
    ) -> str:
        """Export the widget to a self-contained offline HTML file.

        When ``include_wasm=True`` (the default), embeds ``tvb_dyn_core.wasm``,
        ``tvb_dyn_core.mjs``, and ``tvb_dyn_worker.js`` into
        ``globalThis.__TVB_DYN_ASSETS__`` so both interactive TVB phase planes
        and AUTO2000 bifurcation continuation work completely offline with zero
        server or Python kernel.

        Security Note
        -------------
        ``on_render_js`` is embedded directly inside the page's ``<script>``
        block and executes raw trusted JavaScript. Never pass untrusted user
        input to ``on_render_js``. Sequences matching ``</script`` are rejected
        with ``ValueError``.
        """
        if include_auto is not None:
            include_wasm = bool(include_auto)

        if on_render_js and _CLOSING_SCRIPT_RE.search(str(on_render_js)):
            raise ValueError(
                "on_render_js must not contain a closing '</script' sequence."
            )

        js_code = self._get_esm_source()
        css_code = self._get_css_source()
        state = self.widget_state_payload()

        dyn_assets_js = ""
        if include_wasm:
            wasm_b64 = base64.b64encode(_read_static_bytes("tvb_dyn_core.wasm")).decode(
                "ascii"
            )
            core_mjs_src = _read_static_text("tvb_dyn_core.mjs")
            worker_src = _read_static_text("tvb_dyn_worker.js")
            payload_json = json.dumps(
                {
                    "wasmBase64": wasm_b64,
                    "coreMjsSource": core_mjs_src,
                    "workerSource": worker_src,
                },
                allow_nan=False,
            ).replace("<", "\\u003c")
            dyn_assets_js = f"globalThis.__TVB_DYN_ASSETS__ = {payload_json};\n"

        if views is not None:
            for config in views:
                pres = config.get("presentation", "panels")
                if pres not in PRESENTATION_NAMES:
                    raise ValueError(f"Invalid presentation: {pres!r}")
                v_panels = config.get("panels", [])
                if (
                    (pres == "panels" and not v_panels)
                    or len(set(v_panels)) != len(v_panels)
                    or not set(v_panels) <= self.PANEL_NAMES
                ):
                    raise ValueError(f"Invalid view panels: {config!r}")

        safe_title = _html.escape(str(title), quote=True)
        safe_views = _to_json_safe(views)
        state_json = json.dumps(state, indent=2, allow_nan=False).replace("<", "\\u003c")
        view_config = json.dumps(safe_views, allow_nan=False).replace("<", "\\u003c")
        extra_js = f"\n{on_render_js}\n" if on_render_js else ""

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{safe_title}</title>
    <style>
{css_code}
    </style>
</head>
<body>
<div id="ppw-root"></div>
<script type="module">
{dyn_assets_js}{js_code}

const initialState = {state_json};

const mockModel = {{
  _isMock: true,
  _data: initialState,
  _callbacks: {{}},
  get(name) {{ return this._data[name]; }},
  set(name, value) {{
    if (Object.is(this._data[name], value)) return;
    this._data[name] = value;
    for (const cb of [...(this._callbacks['change:' + name] || [])]) cb(this, value);
  }},
  save_changes() {{}},
  on(event, cb) {{
    if (!this._callbacks[event]) this._callbacks[event] = [];
    this._callbacks[event].push(cb);
  }},
  off(event, cb) {{ this._callbacks[event] = (this._callbacks[event] || []).filter(fn => fn !== cb); }},
  send() {{}},
}};

const root = document.getElementById('ppw-root');
const viewConfigs = {view_config};
if (viewConfigs === null) {{
  render({{ model: mockModel, el: root }});
}} else {{
  for (const config of viewConfigs) {{
    const el = document.createElement('div');
    root.appendChild(el);
    render({{ model: mockModel, el, options: {{get: name => config[name]}} }});
  }}
}}
{extra_js}
</script>
</body>
</html>"""

        out = pathlib.Path(filename)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(html, encoding="utf-8")
        return str(out)

    # ── TikZ / PGFPlots export ──

    @staticmethod
    def _fmt_coords(data: Sequence[Sequence[float]]) -> str | None:
        pairs = [
            f"({float(row[0]):.6f},{float(row[1]):.6f})"
            for row in (data or ())
            if len(row) >= 2 and math.isfinite(float(row[0])) and math.isfinite(float(row[1]))
        ]
        if not pairs:
            return None
        return f"coordinates {{\n  {' '.join(pairs)}\n}}"

    def _compute_vector_field_for_tikz(self, nx: int = 15, ny: int = 15) -> list[list[float]]:
        """Return normalized arrow endpoints ``[x1, y1, x2, y2]`` for TikZ."""
        dx = float(self.xlim[1]) - float(self.xlim[0])
        dy = float(self.ylim[1]) - float(self.ylim[0])
        scale = 0.03 * min(abs(dx), abs(dy))
        arrows: list[list[float]] = []

        if self.vector_field:
            for row in self.vector_field:
                if len(row) < 4:
                    continue
                xi, yi, vx, vy = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                norm = float(np.hypot(vx, vy))
                if norm > 1e-12:
                    arrows.append([xi, yi, xi + scale * vx / norm, yi + scale * vy / norm])
            return arrows

        if self._model_spec_obj is not None and not self._model_spec_obj.is_tvb_wasm:
            rhs = self._model_spec_obj.rhs_function(self.params)
            dim = len(self.state_names)
            xs = np.linspace(self.xlim[0], self.xlim[1], nx)
            ys = np.linspace(self.ylim[0], self.ylim[1], ny)
            ix = self.display[0] if self.display else 0
            iy = self.display[1] if len(self.display) > 1 else min(1, dim - 1)
            base = [
                float(c) if c is not None else 0.0
                for c in (self.clamped or [0.0] * dim)
            ]
            for xi in xs:
                for yi in ys:
                    st = list(base)
                    st[ix] = float(xi)
                    if dim > 1:
                        st[iy] = float(yi)
                    d = rhs(0.0, st)
                    vx = float(d[ix])
                    vy = float(d[iy]) if dim > 1 else 0.0
                    norm = float(np.hypot(vx, vy))
                    if norm > 1e-12:
                        arrows.append(
                            [float(xi), float(yi), float(xi) + scale * vx / norm, float(yi) + scale * vy / norm]
                        )
        return arrows

    def export_tikz(
        self, filename: str | pathlib.Path | None = "phase_plane.tex"
    ) -> str:
        """Generate a self-contained PGFPlots / TikZ ``.tex`` file of the phase plane.

        Pass ``filename=None`` to return the generated LaTeX source string
        without writing a file.
        """
        x_label = (
            self.state_names[self.display[0]]
            if self.display and len(self.state_names) > self.display[0]
            else "x"
        )
        y_label = (
            self.state_names[self.display[1]]
            if self.display and len(self.display) > 1 and len(self.state_names) > self.display[1]
            else "y"
        )
        xlim, ylim = self.xlim, self.ylim

        vfield_data = self._compute_vector_field_for_tikz() if self.show_vector_field else []
        traj_data: list[list[float]] = []
        if self.show_trajectory and self.trajectory:
            idx_x = 1 + (self.display[0] if self.display else 0)
            idx_y = 1 + (self.display[1] if len(self.display) > 1 else 0)
            traj_data = [
                [float(row[idx_x]), float(row[idx_y])]
                for row in self.trajectory
                if len(row) > max(idx_x, idx_y)
                and math.isfinite(float(row[idx_x]))
                and math.isfinite(float(row[idx_y]))
            ]

        nc_x = self.nullcline_x if self.show_nullclines else []
        nc_y = self.nullcline_y if self.show_nullclines else []
        fps = self.fixed_points if self.show_fixed_points else []

        plots: list[str] = []
        if vfield_data:
            arrows_tex = [
                f"            \\draw[-stealth, gray] (axis cs:{x1:.6f},{y1:.6f}) -- (axis cs:{x2:.6f},{y2:.6f});"
                for x1, y1, x2, y2 in vfield_data
                if all(math.isfinite(v) for v in (x1, y1, x2, y2))
            ]
            if arrows_tex:
                plots.append("\n".join(arrows_tex))
        if nc_x:
            coords = self._fmt_coords(nc_x)
            if coords is not None:
                plots.append(f"            \\addplot[blue, thick, no marks, smooth] {coords};")
        if nc_y:
            coords = self._fmt_coords(nc_y)
            if coords is not None:
                plots.append(f"            \\addplot[red, thick, no marks, smooth] {coords};")
        if traj_data:
            coords = self._fmt_coords(traj_data)
            if coords is not None:
                plots.append(f"            \\addplot[green!60!black, thick, no marks, smooth] {coords};")
        plots_block = "\n".join(plots)

        fp_nodes: list[str] = []
        for fp in fps:
            if len(fp) < 3:
                continue
            x_fp, y_fp, stability = float(fp[0]), float(fp[1]), str(fp[2])
            if not (math.isfinite(x_fp) and math.isfinite(y_fp)):
                continue
            shape, color, fill = self.STABILITY_MARKERS.get(
                stability, ("circle", "black", "white")
            )
            opts = f"draw={color}, fill={fill}"
            fp_nodes.append(
                f"\\node[{opts}, {shape}, inner sep=1.5pt] at (axis cs:{x_fp:.6f},{y_fp:.6f}) {{}};"
            )
        fp_block = "\n            ".join(fp_nodes)

        param_lines = ", ".join(
            f"{_escape_latex(k)}={float(v):.4g}"
            for k, v in list((self.params or {}).items())[:12]
        )
        escaped_model_name = _escape_latex(self.model_name)
        param_node = (
            r"\path (rel axis cs:0.02,0.98) node[anchor=north west, font=\tiny, align=left] "
            f"{{{escaped_model_name}\\\\ {param_lines}}};"
        )

        tex = (
            r"\documentclass[border=5pt]{standalone}" + "\n"
            r"\usepackage{pgfplots}" + "\n"
            r"\usepackage{tikz}" + "\n"
            r"\pgfplotsset{compat=1.17}" + "\n"
            r"\usetikzlibrary{shapes.geometric}" + "\n"
            r"\begin{document}" + "\n"
            r"\begin{tikzpicture}" + "\n"
            r"\begin{axis}[" + "\n"
            "    width=10cm, height=10cm,\n"
            f"    xmin={xlim[0]}, xmax={xlim[1]}, ymin={ylim[0]}, ymax={ylim[1]},\n"
            f"    xlabel={{{_escape_latex(x_label)}}}, ylabel={{{_escape_latex(y_label)}}},\n"
            "    axis lines=middle,\n"
            "    enlargelimits=true,\n"
            "]\n"
            + (plots_block + "\n" if plots_block else "")
            + ("            " + fp_block + "\n" if fp_block else "")
            + "            " + param_node + "\n"
            r"\end{axis}" + "\n"
            r"\end{tikzpicture}" + "\n"
            r"\end{document}" + "\n"
        )
        if filename is None:
            return tex
        out = pathlib.Path(filename)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(tex, encoding="utf-8")
        return str(out)

    def _resolve_bifurcation_obs(self) -> tuple[int | str, str]:
        cfg = self.bifurcation_config or {}
        raw = cfg.get("observable")
        if raw in ("L2", "l2"):
            return "L2", "L2 norm"
        names = list(self.state_names or [])
        if isinstance(raw, str) and raw in names:
            idx = names.index(raw)
            return idx, names[idx]
        try:
            idx = int(raw) if raw not in (None, "") else 0
        except (TypeError, ValueError):
            idx = 0
        idx = max(0, min(max(0, len(names) - 1), idx))
        return idx, (names[idx] if idx < len(names) else f"u{idx}")

    @staticmethod
    def _bif_obs_value(pt: Mapping[str, Any], obs_key: int | str, field: str = "u") -> float | None:
        if obs_key == "L2":
            val = pt.get("L2")
            if val is not None:
                return float(val)
            arr = pt.get(field)
            if isinstance(arr, (list, tuple)) and arr:
                return float(np.linalg.norm(np.asarray(arr, dtype=np.float64)))
            return None
        arr = pt.get(field)
        if isinstance(arr, (list, tuple)) and isinstance(obs_key, int) and obs_key < len(arr):
            return float(arr[obs_key])
        if field == "u" and pt.get("u") is not None and not isinstance(pt.get("u"), (list, tuple)):
            return float(pt["u"])
        return None

    @staticmethod
    def _split_stable_segments(points: Sequence[Mapping[str, Any]] | None) -> list[tuple[bool, list[Mapping[str, Any]]]]:
        segments: list[tuple[bool, list[Mapping[str, Any]]]] = []
        cur_stable: bool | None = None
        cur_pts: list[Mapping[str, Any]] = []
        for pt in points or []:
            st = bool(pt.get("stable"))
            if cur_pts and st != cur_stable:
                segments.append((bool(cur_stable), cur_pts + [pt]))
                cur_pts = [pt]
            else:
                cur_pts.append(pt)
            cur_stable = st
        if cur_pts:
            segments.append((bool(cur_stable), cur_pts))
        return segments

    def export_bifurcation_tikz(
        self, filename: str | pathlib.Path | None = None
    ) -> str:
        """Generate a self-contained PGFPlots ``.tex`` file for the bifurcation diagram."""
        cfg = self.bifurcation_config or {}
        all_branches = self.bifurcation_branches or []
        all_sps = self.bifurcation_special_points or []
        branches_1d = [b for b in all_branches if b and b.get("type") in ("EP", "LC")]
        branches_2d = [
            b
            for b in all_branches
            if b and b.get("type") in ("LP2", "HB2", "LPC2", "BPC2", "PD2", "TR2", "HOM2")
        ]
        is_2d = (cfg.get("viewMode") == "2d" and bool(branches_2d)) or (
            not branches_1d and bool(branches_2d)
        )

        obs_key, obs_label = self._resolve_bifurcation_obs()
        param_names = list((self.params or {}).keys())
        meta = self.bifurcation_metadata or {}
        plots: list[str] = []
        sp_nodes: list[str] = []

        if is_2d:
            param1 = (
                branches_2d[0].get("param1")
                or cfg.get("param1")
                or (param_names[0] if param_names else "p1")
            )
            param2 = (
                branches_2d[0].get("param2")
                or cfg.get("param2")
                or next((k for k in param_names if k != param1), "p2")
            )
            xlabel = _escape_latex(param1)
            ylabel = _escape_latex(param2)
            color_map = {
                "LP2": "blue!75!black",
                "HB2": "red!75!black",
                "LPC2": "green!60!black, dashed",
                "BPC2": "teal!75!black, dotted",
                "PD2": "orange!85!black",
                "TR2": "cyan!70!black",
                "HOM2": "violet!80!black, dash pattern=on 6pt off 3pt on 2pt off 3pt",
            }
            for br in branches_2d:
                coords = [
                    [float(pt["p"]), float(pt["p2"])]
                    for pt in br.get("points") or []
                    if "p" in pt
                    and "p2" in pt
                    and math.isfinite(float(pt["p"]))
                    and math.isfinite(float(pt["p2"]))
                ]
                if len(coords) >= 2:
                    fmt = self._fmt_coords(coords)
                    if fmt is not None:
                        color = color_map.get(br.get("type"), "blue!75!black")
                        plots.append(f"            \\addplot[{color}, thick, no marks] {fmt};")
            b_ids = {br.get("id") for br in branches_2d}
            for sp in all_sps:
                if not sp or (sp.get("branch_id") not in b_ids and "p2" not in sp):
                    continue
                if "p" in sp and "p2" in sp:
                    p1_v, p2_v = float(sp["p"]), float(sp["p2"])
                    if not (math.isfinite(p1_v) and math.isfinite(p2_v)):
                        continue
                    lbl = _escape_latex(sp.get("label") or sp.get("id") or sp.get("ty") or "")
                    sp_nodes.append(
                        f"\\node[circle, fill=black, inner sep=1.5pt, label={{[font=\\tiny]above right:{lbl}}}] "
                        f"at (axis cs:{p1_v:.6f},{p2_v:.6f}) {{}};"
                    )
        else:
            param1 = (
                cfg.get("param1")
                or (branches_1d[0].get("param1") if branches_1d else None)
                or (meta.get("active_params") or [None])[0]
                or (param_names[0] if param_names else "p")
            )
            xlabel = _escape_latex(param1)
            ylabel = _escape_latex(obs_label)
            for br in branches_1d:
                btype = br.get("type")
                for stable, seg in self._split_stable_segments(br.get("points")):
                    if btype == "EP":
                        coords = [
                            [float(pt["p"]), val]
                            for pt in seg
                            if "p" in pt
                            and math.isfinite(float(pt["p"]))
                            and (val := self._bif_obs_value(pt, obs_key, "u")) is not None
                            and math.isfinite(val)
                        ]
                        if len(coords) >= 2:
                            fmt = self._fmt_coords(coords)
                            if fmt is not None:
                                style = "blue!75!black, thick, no marks" if stable else "gray, thick, dashed, no marks"
                                plots.append(f"            \\addplot[{style}] {fmt};")
                    elif btype == "LC":
                        style = "green!60!black, very thick, no marks" if stable else "orange!85!black, thick, dashed, no marks"
                        for field in ("u_max", "u_min"):
                            coords = [
                                [float(pt["p"]), val]
                                for pt in seg
                                if "p" in pt
                                and math.isfinite(float(pt["p"]))
                                and (val := self._bif_obs_value(pt, obs_key, field)) is not None
                                and math.isfinite(val)
                            ]
                            if len(coords) >= 2:
                                fmt = self._fmt_coords(coords)
                                if fmt is not None:
                                    plots.append(f"            \\addplot[{style}] {fmt};")
            for sp in all_sps:
                if not sp or sp.get("ty") in ("CP", "BT", "GH", "ZH", "HH") or sp.get("param2"):
                    continue
                val = self._bif_obs_value(sp, obs_key, "u")
                if "p" in sp and val is not None:
                    p_v = float(sp["p"])
                    if not (math.isfinite(p_v) and math.isfinite(val)):
                        continue
                    lbl = _escape_latex(sp.get("label") or sp.get("id") or sp.get("ty") or "")
                    sp_nodes.append(
                        f"\\node[circle, draw=black, fill=white, inner sep=1.5pt, label={{[font=\\tiny]above right:{lbl}}}] "
                        f"at (axis cs:{p_v:.6f},{val:.6f}) {{}};"
                    )

        escaped_model = _escape_latex(self.model_name)
        plots_block = "\n".join(plots)
        sp_block = "\n            ".join(sp_nodes)
        tex = (
            r"\documentclass[border=5pt]{standalone}" + "\n"
            r"\usepackage{pgfplots}" + "\n"
            r"\usepackage{tikz}" + "\n"
            r"\pgfplotsset{compat=1.17}" + "\n"
            r"\begin{document}" + "\n"
            r"\begin{tikzpicture}" + "\n"
            r"\begin{axis}[" + "\n"
            "    width=12cm, height=8cm,\n"
            f"    xlabel={{{xlabel}}}, ylabel={{{ylabel}}},\n"
            f"    title={{{escaped_model} bifurcation diagram}},\n"
            "    grid=major,\n"
            "    enlargelimits=true,\n"
            "]\n"
            + (plots_block + "\n" if plots_block else "")
            + ("            " + sp_block + "\n" if sp_block else "")
            + r"\end{axis}" + "\n"
            r"\end{tikzpicture}" + "\n"
            r"\end{document}" + "\n"
        )
        if filename is None:
            return tex
        out = pathlib.Path(filename)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(tex, encoding="utf-8")
        return str(out)

    # ── Custom message handler (JS -> Python) ──

    def _on_custom_msg(
        self,
        _widget: Any,
        content: Mapping[str, Any],
        buffers: Sequence[bytes] | None = None,
    ) -> None:
        """Handle binary asset requests and TikZ exports from the JS frontend."""
        msg_type = (content or {}).get("type")
        if msg_type in ("request_dyn_assets", "request_auto_assets"):
            wasm_bytes = _read_static_bytes("tvb_dyn_core.wasm")
            core_mjs_bytes = _read_static_bytes("tvb_dyn_core.mjs")
            worker_bytes = _read_static_bytes("tvb_dyn_worker.js")
            self.send(
                {"type": "dyn_assets"},
                buffers=[wasm_bytes, core_mjs_bytes, worker_bytes],
            )
        elif msg_type == "export_tikz":
            tex_content = self.export_tikz(None)
            self.send(
                {
                    "type": "tikz_data",
                    "content": tex_content,
                    "filename": "phase_plane.tex",
                }
            )
        elif msg_type == "export_bifurcation_tikz":
            tex_content = self.export_bifurcation_tikz(None)
            self.send(
                {
                    "type": "tikz_data",
                    "content": tex_content,
                    "filename": "bifurcation.tex",
                }
            )


# ---------------------------------------------------------------------------
# Concrete PhasePlaneWidget & ExperimentView classes (AnyWidget or Headless)
# ---------------------------------------------------------------------------

if HAS_ANYWIDGET:

    class PhasePlaneWidget(_PhasePlaneMixin, anywidget.AnyWidget):  # type: ignore[misc]
        """Interactive phase-plane & bifurcation widget backed by ``anywidget``."""

        _esm = _STATIC_DIR / "widget.js"
        _css = _STATIC_DIR / "widget.css"

        model_name = traitlets.Unicode("wilson_cowan").tag(sync=True)
        params = traitlets.Dict({}).tag(sync=True)
        param_info = traitlets.Dict({}).tag(sync=True)
        state_names = traitlets.List(["x", "y"]).tag(sync=True)

        x0 = traitlets.Float(0.1).tag(sync=True)
        y0 = traitlets.Float(0.1).tag(sync=True)

        xlim = traitlets.List([-0.5, 1.5]).tag(sync=True)
        ylim = traitlets.List([-0.5, 1.5]).tag(sync=True)
        t_max = traitlets.Float(100.0).tag(sync=True)
        dt = traitlets.Float(0.01).tag(sync=True)

        nullcline_x = traitlets.List([]).tag(sync=True)
        nullcline_y = traitlets.List([]).tag(sync=True)
        vector_field = traitlets.List([]).tag(sync=True)
        fixed_points = traitlets.List([]).tag(sync=True)
        trajectory = traitlets.List([]).tag(sync=True)

        sweep_results = traitlets.List([]).tag(sync=True)
        sweep_fixed_points = traitlets.List([]).tag(sync=True)
        sweep_running = traitlets.Bool(False).tag(sync=True)
        sweep_metadata = traitlets.Dict({}).tag(sync=True)

        show_nullclines = traitlets.Bool(True).tag(sync=True)
        show_vector_field = traitlets.Bool(True).tag(sync=True)
        show_trajectory = traitlets.Bool(True).tag(sync=True)
        show_fixed_points = traitlets.Bool(True).tag(sync=True)

        integrator = traitlets.Unicode("rk4").tag(sync=True)
        noise_enable = traitlets.Bool(False).tag(sync=True)
        noise_sigma = traitlets.List([]).tag(sync=True)
        noise_seed = traitlets.Int(0).tag(sync=True)
        reference_trajectory = traitlets.List([]).tag(sync=True)
        reference_scene = traitlets.Dict({}).tag(sync=True)
        initial_conditions = traitlets.List([]).tag(sync=True)
        observation_cards = traitlets.List([]).tag(sync=True)
        show_reference = traitlets.Bool(True).tag(sync=True)
        reference_metadata = traitlets.Dict({}).tag(sync=True)
        trajectory_fraction = traitlets.Float(1.0).tag(sync=True)

        model_spec = traitlets.Dict(allow_none=True, default_value=None).tag(sync=True)
        display = traitlets.List([0, 1]).tag(sync=True)
        clamped = traitlets.List(default_value=None, allow_none=True).tag(sync=True)

        display_mode = traitlets.Unicode("full").tag(sync=True)
        panels = traitlets.List(traitlets.Unicode(), default_value=[]).tag(sync=True)
        visible_parameters = traitlets.List(
            traitlets.Unicode(), allow_none=True, default_value=None
        ).tag(sync=True)
        panel_layout = traitlets.Enum(
            list(PANEL_LAYOUTS), default_value="horizontal"
        ).tag(sync=True)
        presentation = traitlets.Enum(
            list(PRESENTATION_NAMES), default_value="panels"
        ).tag(sync=True)
        view_switcher = traitlets.Bool(False).tag(sync=True)
        sweep_param = traitlets.Unicode("").tag(sync=True)
        experiment_id = traitlets.Unicode("").tag(sync=True)

        bifurcation_branches = traitlets.List(traitlets.Dict(), default_value=[]).tag(
            sync=True
        )
        bifurcation_special_points = traitlets.List(
            traitlets.Dict(), default_value=[]
        ).tag(sync=True)
        bifurcation_config = traitlets.Dict(default_value={}).tag(sync=True)
        bifurcation_running = traitlets.Bool(False).tag(sync=True)
        bifurcation_metadata = traitlets.Dict(default_value={}).tag(sync=True)
        bifurcation_presets = traitlets.List(traitlets.Dict(), default_value=[]).tag(
            sync=True
        )
        wasm_url = traitlets.Unicode("").tag(sync=True)
        worker_url = traitlets.Unicode("").tag(sync=True)
        auto_wasm_url = traitlets.Unicode("").tag(sync=True)
        auto_worker_url = traitlets.Unicode("").tag(sync=True)

        @traitlets.validate("params")
        def _validate_params(self, proposal: dict[str, Any]) -> dict[str, float]:
            return _coerce_params_dict(proposal["value"])

        @traitlets.validate("panels")
        def _validate_panels(self, proposal: dict[str, Any]) -> list[str]:
            values = proposal["value"]
            if len(set(values)) != len(values) or not set(values) <= self.PANEL_NAMES:
                raise traitlets.TraitError(f"Invalid panels: {values!r}")
            return values

        @traitlets.validate("display_mode")
        def _validate_display_mode(self, proposal: dict[str, Any]) -> str:
            v = proposal["value"]
            if v not in self._DISPLAY_MODES:
                raise traitlets.TraitError(
                    f"display_mode must be one of {self._DISPLAY_MODES}, got {v!r}"
                )
            return v

        @traitlets.observe("model_name")
        def _on_model_change(self, _change: Any) -> None:
            if self.model_name in _CLASSIC_PRESET_METADATA:
                self.model_spec = None
                self._model_spec_obj = None
                self._tvb_model = None
                self._update_classic_model()

        def __init__(self, model: Any = None, *, diagram: Any = None, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._init_phase_plane(model=model, diagram=diagram, kwargs=kwargs)

    class ExperimentView(anywidget.AnyWidget):  # type: ignore[misc]
        """A presentation of an existing :class:`PhasePlaneWidget`'s shared state."""

        _esm = PhasePlaneWidget._esm
        _css = PhasePlaneWidget._css
        experiment = traitlets.Instance(PhasePlaneWidget).tag(
            sync=True, **ipywidgets.widget_serialization
        )
        view_switcher = traitlets.Bool(False).tag(sync=True)
        presentation = traitlets.Enum(
            list(PRESENTATION_NAMES), default_value="panels"
        ).tag(sync=True)
        panels = traitlets.List(traitlets.Unicode()).tag(sync=True)
        visible_parameters = traitlets.List(
            traitlets.Unicode(), allow_none=True, default_value=None
        ).tag(sync=True)
        panel_layout = traitlets.Enum(
            list(PANEL_LAYOUTS), default_value="horizontal"
        ).tag(sync=True)

        @traitlets.validate("panels")
        def _validate_panels(self, proposal: dict[str, Any]) -> list[str]:
            values = proposal["value"]
            if (
                not values
                or len(set(values)) != len(values)
                or not set(values) <= PhasePlaneWidget.PANEL_NAMES
            ):
                raise traitlets.TraitError(f"Invalid panels: {values!r}")
            return values

else:

    class PhasePlaneWidget(_PhasePlaneMixin, _HeadlessWidgetBase):  # type: ignore[no-redef]
        """Headless phase-plane widget (install ``anywidget>=0.9`` for live Jupyter UI)."""

        def __init__(self, model: Any = None, *, diagram: Any = None, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._init_phase_plane(model=model, diagram=diagram, kwargs=kwargs)

    class ExperimentView:  # type: ignore[no-redef]
        """Headless presentation view of an existing :class:`PhasePlaneWidget`."""

        _esm = PhasePlaneWidget._esm
        _css = PhasePlaneWidget._css

        def __init__(
            self,
            *,
            experiment: PhasePlaneWidget,
            panels: Sequence[str],
            presentation: str = "panels",
            visible_parameters: Sequence[str] | None = None,
            panel_layout: str = "horizontal",
            view_switcher: bool = False,
        ) -> None:
            object.__setattr__(self, "model_id", uuid.uuid4().hex)
            object.__setattr__(self, "_msg_callbacks", [])
            object.__setattr__(self, "_sent_messages", [])
            self.experiment = experiment
            self.panels = list(panels)
            self.presentation = presentation
            self.visible_parameters = (
                list(visible_parameters) if visible_parameters is not None else None
            )
            self.panel_layout = panel_layout
            self.view_switcher = bool(view_switcher)

        def __setattr__(self, name: str, value: Any) -> None:
            if name == "experiment":
                if not isinstance(value, PhasePlaneWidget):
                    raise TypeError(
                        f"experiment must be a PhasePlaneWidget, got {type(value).__name__}."
                    )
            elif name == "panels":
                panel_list = list(value)
                if (
                    not panel_list
                    or len(set(panel_list)) != len(panel_list)
                    or not set(panel_list) <= PhasePlaneWidget.PANEL_NAMES
                ):
                    raise ValueError(f"Invalid panels: {panel_list!r}")
                value = panel_list
            elif name == "presentation":
                if value not in PRESENTATION_NAMES:
                    raise ValueError(f"Invalid presentation: {value!r}")
            elif name == "panel_layout":
                if value not in PANEL_LAYOUTS:
                    raise ValueError(f"Invalid panel_layout: {value!r}")
            object.__setattr__(self, name, value)

        def on_msg(self, callback: Callable[..., Any]) -> None:
            self._msg_callbacks.append(callback)

        def send(
            self, content: dict[str, Any], buffers: Sequence[bytes] | None = None
        ) -> None:
            self._sent_messages.append((dict(content), list(buffers or ())))

        def _repr_mimebundle_(self, *args: Any, **kwargs: Any) -> Any:
            raise ImportError(
                "Install anywidget>=0.9 for interactive Jupyter widgets: pip install anywidget"
            )

        def _ipython_display_(self, *args: Any, **kwargs: Any) -> Any:
            raise ImportError(
                "Install anywidget>=0.9 for interactive Jupyter widgets: pip install anywidget"
            )


# ---------------------------------------------------------------------------
# High-level constructors: phase_plane(...) and explore(...)
# ---------------------------------------------------------------------------


def _resolve_model_by_name(name: str) -> tuple[Any | None, str | None]:
    """Resolve a model name/alias to either ``(tvb_model_instance, None)`` or ``(None, classic_key)``."""
    stripped = name.strip()
    lower = stripped.lower()

    if lower in _CLASSIC_ALIASES:
        return None, _CLASSIC_ALIASES[lower]

    import tvb.simulator.models as tvb_models

    # 1. Exact TVB model class name
    cls = getattr(tvb_models, stripped, None)
    if cls is not None and isinstance(cls, type):
        from tvb.simulator.models.base import Model

        if issubclass(cls, Model) and cls is not Model:
            return cls(), None

    # 2. Alias lookup
    canonical = _TVB_MODEL_ALIASES.get(lower)
    if canonical is not None:
        cls = getattr(tvb_models, canonical, None)
        if cls is not None:
            return cls(), None

    # 3. Case-insensitive scan over ModelsEnum
    for entry in tvb_models.ModelsEnum:
        cls_name = str(entry.value)
        if cls_name == "Model":
            continue
        if cls_name.lower() == lower or entry.name.lower() == lower:
            cls = getattr(tvb_models, cls_name, None)
            if cls is not None:
                return cls(), None

    raise ValueError(
        f"Unknown model name {name!r}. Pass a tvb.simulator.models.Model instance, "
        f"a TVB model class name (e.g. 'SupHopf', 'MontbrioPazoRoxin', 'JansenRit'), "
        f"an alias (e.g. 'suphopf', 'mpr', 'wilson_cowan', 'fitzhugh_nagumo'), "
        f"or custom ODE equations."
    )


def _resolve_display_indices(
    display: Sequence[str | int],
    state_names: Sequence[str],
) -> list[int]:
    """Resolve state names or integer indices into validated display axis indices."""
    items = list(display)
    if not items:
        raise ValueError("display must contain at least one state variable.")
    if len(items) > 2:
        raise ValueError(
            f"Phase-plane projection supports at most 2 displayed variables; got {items!r}."
        )
    indices: list[int] = []
    n = len(state_names)
    for item in items:
        if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            idx = int(item)
            if idx < 0 or idx >= n:
                raise ValueError(
                    f"display index {idx} out of range for state variables {list(state_names)}."
                )
        else:
            name = str(item)
            if name not in state_names:
                raise ValueError(
                    f"display variable {name!r} is not in state_vars ({list(state_names)})."
                )
            idx = list(state_names).index(name)
        indices.append(idx)
    if len(set(indices)) != len(indices):
        raise ValueError(f"display contains duplicate variables: {items!r}.")
    return indices


def phase_plane(
    model_or_equations: Any = "SupHopf",
    state_vars: Mapping[str, tuple[float, float]] | None = None,
    params: Mapping[str, Any] | None = None,
    *,
    coupling: Any = None,
    local_coupling: Any = None,
    display: Sequence[str] | None = None,
    visible_parameters: Sequence[str] | None = None,
    custom_functions: Mapping[str, Any] | None = None,
    bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
    integrator: str = "rk4",
    noise_per_var: Sequence[float] | None = None,
    dt: float | None = None,
    t_max: float | None = None,
    diagram: Any = None,
    name: str = "Custom",
    **widget_kwargs: Any,
) -> PhasePlaneWidget:
    """Create a :class:`PhasePlaneWidget` for any TVB model or custom ODE system.

    Accepts:
      1. A :class:`tvb.simulator.models.Model` instance (e.g. ``models.JansenRit()``).
      2. A TVB model name or alias string (e.g. ``"SupHopf"``, ``"MontbrioPazoRoxin"``,
         ``"WilsonCowan"``, ``"JansenRit"``, ``"ZerlautAdaptationFirstOrder"``,
         ``"mpr"``, ``"wilson_cowan"``, ``"fitzhugh_nagumo"``, ``"hindmarsh_rose"``).
      3. A :class:`ModelSpec` instance.
      4. Custom ODE ``equations`` (list or dict of strings/SymPy expressions)
         together with ``state_vars`` and ``params``.
    """
    if _is_tvb_model_instance(model_or_equations):
        spec = from_tvb_model(
            model_or_equations,
            coupling=coupling,
            local_coupling=local_coupling,
            display=display,
            visible_parameters=visible_parameters,
            dt=dt,
            t_max=t_max,
        )
        if params:
            widget_kwargs["params"] = _coerce_params_dict(
                {**(widget_kwargs.get("params") or {}), **dict(params)}
            )
        return PhasePlaneWidget(
            model=model_or_equations,
            model_spec=spec.to_widget_state(),
            diagram=diagram,
            **widget_kwargs,
        )

    if isinstance(model_or_equations, ModelSpec):
        spec_state = model_or_equations.to_widget_state()
        if display is not None:
            s_names = list(spec_state["state_vars"].keys())
            spec_state["display"] = _resolve_display_indices(display, s_names)
        if coupling is not None or local_coupling is not None:
            if not model_or_equations.is_tvb_wasm:
                raise ValueError(
                    "coupling and local_coupling are only supported for compiled TVB "
                    "models, not custom ODE ModelSpecs."
                )
            n_modes = int(model_or_equations.n_modes)
            if model_or_equations.neural_ode is not None:
                n_cvar = int(model_or_equations.neural_ode.get("n_cvar", 0))
                n_lc = int(model_or_equations.neural_ode.get("n_lc", 0))
                if coupling is not None:
                    if n_cvar == 0:
                        if np.asarray(coupling).size > 0:
                            raise ValueError(
                                "coupling cannot be non-empty when NeuralODE has n_cvar=0."
                            )
                        spec_state["coupling"] = None
                    else:
                        spec_state["coupling"] = _pack_coupling_list(
                            coupling, n_cvar, n_modes, "coupling"
                        )
                if local_coupling is not None:
                    if n_lc == 0:
                        arr_lc = np.asarray(local_coupling, dtype=np.float64).ravel()
                        if arr_lc.size > 0 and (
                            not np.all(np.isfinite(arr_lc)) or np.any(np.abs(arr_lc) > 0)
                        ):
                            raise ValueError(
                                "local_coupling cannot be non-zero when NeuralODE has n_lc_channels=0."
                            )
                        spec_state["local_coupling"] = None
                    else:
                        spec_state["local_coupling"] = _pack_coupling_list(
                            local_coupling, n_lc, n_modes, "local_coupling"
                        )
            else:
                meta = TVB_MODEL_TABLE.get(model_or_equations.tvb_model_name or "", {})
                n_cvar = int(meta.get("n_cvar") or 1)
                n_lc = int(meta.get("n_lc_channels") or 0)
                if coupling is not None:
                    spec_state["coupling"] = _pack_coupling_list(
                        coupling, n_cvar, n_modes, "coupling"
                    )
                if local_coupling is not None:
                    spec_state["local_coupling"] = _pack_coupling_list(
                        local_coupling, max(1, n_lc), n_modes, "local_coupling"
                    )
        if params:
            widget_kwargs["params"] = _coerce_params_dict(
                {**(widget_kwargs.get("params") or {}), **dict(params)}
            )
        if visible_parameters is not None:
            widget_kwargs.setdefault("visible_parameters", list(visible_parameters))
        if dt is not None:
            widget_kwargs.setdefault("dt", float(dt))
        if t_max is not None:
            widget_kwargs.setdefault("t_max", float(t_max))
        return PhasePlaneWidget(
            model=model_or_equations,
            model_spec=spec_state,
            diagram=diagram,
            **widget_kwargs,
        )

    if isinstance(model_or_equations, str):
        tvb_inst, classic_key = _resolve_model_by_name(model_or_equations)
        if tvb_inst is not None:
            spec = from_tvb_model(
                tvb_inst,
                coupling=coupling,
                local_coupling=local_coupling,
                display=display,
                visible_parameters=visible_parameters,
                dt=dt,
                t_max=t_max,
            )
            if params:
                widget_kwargs["params"] = _coerce_params_dict(
                    {**(widget_kwargs.get("params") or {}), **dict(params)}
                )
            return PhasePlaneWidget(
                model=tvb_inst,
                model_spec=spec.to_widget_state(),
                diagram=diagram,
                **widget_kwargs,
            )
        assert classic_key is not None
        if coupling is not None or local_coupling is not None:
            raise ValueError(
                f"coupling and local_coupling are not supported on classic preset "
                f"{classic_key!r}; pass a TVB Model instance or TVB model name instead."
            )
        if display is not None:
            preset_snames = _CLASSIC_PRESET_METADATA[classic_key]["state_names"]
            widget_kwargs["display"] = _resolve_display_indices(display, preset_snames)
        if params:
            widget_kwargs["params"] = _coerce_params_dict(
                {**(widget_kwargs.get("params") or {}), **dict(params)}
            )
        if visible_parameters is not None:
            widget_kwargs.setdefault("visible_parameters", list(visible_parameters))
        if dt is not None:
            widget_kwargs.setdefault("dt", float(dt))
        if t_max is not None:
            widget_kwargs.setdefault("t_max", float(t_max))
        return PhasePlaneWidget(model_name=classic_key, diagram=diagram, **widget_kwargs)

    # Custom user ODE equations list or dict
    if coupling is not None or local_coupling is not None:
        raise ValueError(
            "coupling and local_coupling are only supported for compiled TVB models, "
            "not custom ODE equation strings."
        )
    spec = ModelSpec.from_strings(
        equations=model_or_equations,
        state_vars=state_vars or {},
        params=params or {},
        display=display,
        custom_functions=custom_functions,
        bounds=bounds,
        integrator=integrator,
        noise_per_var=noise_per_var,
        name=name,
    )
    if visible_parameters is not None:
        widget_kwargs.setdefault("visible_parameters", list(visible_parameters))
    if dt is not None:
        widget_kwargs.setdefault("dt", float(dt))
    if t_max is not None:
        widget_kwargs.setdefault("t_max", float(t_max))
    return PhasePlaneWidget(
        model=spec,
        model_spec=spec.to_widget_state(),
        diagram=diagram,
        **widget_kwargs,
    )


def explore(
    model_or_name: Any = "fitzhugh_nagumo",
    *,
    parameters: Sequence[str] | None = None,
    presentation: str = "figure",
    **kwargs: Any,
) -> PhasePlaneWidget:
    """Create a phase-plane widget with the interactive layout switcher enabled."""
    return phase_plane(
        model_or_name,
        visible_parameters=parameters,
        presentation=presentation,
        view_switcher=True,
        **kwargs,
    )


__all__ = [
    "HAS_ANYWIDGET",
    "PhasePlaneWidget",
    "ExperimentView",
    "phase_plane",
    "explore",
    "export_static_assets",
    "STATIC_ASSET_NAMES",
]
