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

"""Core typed data containers for single-node bifurcation analysis."""

from __future__ import annotations

import ast
import operator
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence, Union

import numpy as np

ObservableSpec = Union[str, int, Callable[[np.ndarray], np.ndarray]]

_MAX_AST_DEPTH = 64
_MAX_AST_NODES = 2048

_SAFE_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _to_json_value(obj: Any) -> Any:
    """Recursively convert NumPy arrays and scalars into plain JSON-safe objects."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _to_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_value(v) for v in obj]
    return obj


def eval_observable(
    values: np.ndarray,
    state_names: tuple[str, ...],
    expr: ObservableSpec = 0,
) -> np.ndarray:
    """Evaluate a state-space observable on a ``(ndim,)`` or ``(N, ndim)`` array.

    Parameters
    ----------
    values : np.ndarray
        State vector of shape ``(ndim,)`` or trajectory array of shape ``(N, ndim)``.
    state_names : tuple of str
        Ordered state-variable names corresponding to the last axis of *values*.
    expr : int, str, or callable, optional
        - ``int``: column index into the last axis of *values*.
        - ``str``: ``"L2"`` / ``"l2"`` for Euclidean norm, an exact state-variable
          name (e.g. ``"V"``, ``"r"``), or a linear/arithmetic expression over
          *state_names* (e.g. ``"y1 - y2"``, ``"E + I"``, ``"x2 - x1"``).
        - ``callable``: invoked as ``expr(values)`` and converted to ``float64``.

    Returns
    -------
    np.ndarray
        Scalar (0D) array when *values* is 1D, or 1D ``float64`` array of shape
        ``(N,)`` when *values* is 2D.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(
            f"Expected 1D or 2D state array for observable evaluation, got shape {arr.shape}."
        )
    ndim = arr.shape[-1]

    if isinstance(expr, (int, np.integer)) and not isinstance(expr, bool):
        idx = int(expr)
        if idx < -ndim or idx >= ndim:
            raise IndexError(
                f"Observable index {idx} out of range for state dimension {ndim}."
            )
        return np.asarray(arr[..., idx], dtype=np.float64)

    if callable(expr):
        out = np.asarray(expr(arr), dtype=np.float64)
        if arr.ndim == 2 and out.shape != (arr.shape[0],):
            if out.size == arr.shape[0]:
                out = out.reshape(arr.shape[0])
            else:
                raise ValueError(
                    f"Callable observable returned shape {out.shape}, expected ({arr.shape[0]},)."
                )
        return out

    if not isinstance(expr, str):
        raise TypeError(
            f"Observable must be an int, str, or callable; got {type(expr).__name__}."
        )

    stripped = expr.strip()
    if not stripped:
        raise ValueError("Observable expression string must be non-empty.")

    if stripped in ("L2", "l2"):
        return np.asarray(np.linalg.norm(arr, axis=-1), dtype=np.float64)

    if stripped in state_names:
        return np.asarray(arr[..., state_names.index(stripped)], dtype=np.float64)

    # Parse and safely evaluate linear / arithmetic combinations of state names.
    name_map = {name: arr[..., i] for i, name in enumerate(state_names) if i < ndim}
    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError as exc:
        raise ValueError(
            f"Invalid observable expression {expr!r} for state variables {state_names}."
        ) from exc

    node_count = 0

    def _eval_node(node: ast.AST, depth: int = 0) -> Any:
        nonlocal node_count
        node_count += 1
        if depth > _MAX_AST_DEPTH:
            raise ValueError(
                f"Observable expression {expr!r} exceeds maximum AST nesting depth ({_MAX_AST_DEPTH})."
            )
        if node_count > _MAX_AST_NODES:
            raise ValueError(
                f"Observable expression {expr!r} exceeds maximum AST node count ({_MAX_AST_NODES})."
            )
        if isinstance(node, ast.Expression):
            return _eval_node(node.body, depth + 1)
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in name_map:
                raise ValueError(
                    f"Unknown state variable {node.id!r} in observable {expr!r}; "
                    f"available state variables: {state_names}."
                )
            return name_map[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return _SAFE_UNARYOPS[type(node.op)](_eval_node(node.operand, depth + 1))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            return _SAFE_BINOPS[type(node.op)](
                _eval_node(node.left, depth + 1), _eval_node(node.right, depth + 1)
            )
        raise ValueError(
            f"Unsupported syntax in observable expression {expr!r}; only arithmetic "
            f"combinations of state variables {state_names} and numeric constants are supported."
        )

    result = np.asarray(_eval_node(tree, 0), dtype=np.float64)
    if arr.ndim == 2 and result.ndim == 0:
        result = np.full(arr.shape[0], float(result), dtype=np.float64)
    return result


def _is_multivar_observable(expr: ObservableSpec, state_names: tuple[str, ...]) -> bool:
    """Return True if *expr* combines multiple state variables or is an opaque callable."""
    if isinstance(expr, (int, np.integer)) and not isinstance(expr, bool):
        return False
    if callable(expr):
        return True
    if not isinstance(expr, str):
        return False
    stripped = expr.strip()
    if stripped in state_names:
        return False
    if stripped in ("L2", "l2"):
        return True
    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError:
        return False
    used = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id in state_names
    }
    return len(used) > 1


def observable_label(state_names: tuple[str, ...], expr: ObservableSpec = 0) -> str:
    """Return a clean human-readable axis label for *expr*."""
    if isinstance(expr, (int, np.integer)) and not isinstance(expr, bool):
        idx = int(expr)
        if -len(state_names) <= idx < len(state_names):
            return state_names[idx]
        return f"u[{idx}]"
    if isinstance(expr, str):
        stripped = expr.strip()
        if stripped in ("L2", "l2"):
            return "||u||_2"
        return stripped
    if callable(expr):
        name = getattr(expr, "__name__", None)
        if name and name != "<lambda>":
            return str(name)
        return "observable(u)"
    return str(expr)


@dataclass
class Equilibrium:
    """Single-node equilibrium point with exact Jacobian eigenvalues and stability."""

    state: np.ndarray
    state_names: tuple[str, ...]
    residual_norm: float
    eigenvalues: np.ndarray
    stability: str
    stable: bool
    model_name: str
    params: dict[str, float]
    n_unstable: int = 0

    def __post_init__(self) -> None:
        self.state = np.asarray(self.state, dtype=np.float64).ravel()
        self.state_names = tuple(str(s) for s in self.state_names)
        self.residual_norm = float(self.residual_norm)
        self.eigenvalues = np.asarray(self.eigenvalues, dtype=np.complex128).ravel()
        self.stability = str(self.stability)
        self.stable = bool(self.stable)
        self.model_name = str(self.model_name)
        self.params = {str(k): float(v) for k, v in self.params.items()}
        self.n_unstable = int(self.n_unstable)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "state": _to_json_value(self.state),
            "u": _to_json_value(self.state),
            "state_names": list(self.state_names),
            "residual_norm": _to_json_value(self.residual_norm),
            "eig_real": _to_json_value(self.eigenvalues.real),
            "eig_imag": _to_json_value(self.eigenvalues.imag),
            "stability": self.stability,
            "stable": self.stable,
            "n_unstable": self.n_unstable,
            "model_name": self.model_name,
            "params": _to_json_value(self.params),
        }


@dataclass
class SpecialPoint:
    """Detected bifurcation or special point along a continuation branch."""

    lab: int
    itp: int
    kind: str
    param1: float
    param2: float | None
    period: float | None
    state: np.ndarray
    param_names: tuple[str, ...]
    state_names: tuple[str, ...]
    _restart: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.lab = int(self.lab)
        self.itp = int(self.itp)
        self.kind = str(self.kind)
        self.param1 = float(self.param1)
        self.param2 = None if self.param2 is None else float(self.param2)
        self.period = None if self.period is None else float(self.period)
        self.state = np.asarray(self.state, dtype=np.float64).ravel()
        self.param_names = tuple(str(p) for p in self.param_names)
        self.state_names = tuple(str(s) for s in self.state_names)

    def observable(self, expr: ObservableSpec = 0) -> float:
        """Evaluate an observable expression at this special point's state."""
        return float(eval_observable(self.state, self.state_names, expr))

    def to_dict(self, *, include_restart: bool = False) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary for export or widget hand-off."""
        out: dict[str, Any] = {
            "lab": self.lab,
            "itp": self.itp,
            "kind": self.kind,
            "ty": self.kind,
            "param1": _to_json_value(self.param1),
            "p": _to_json_value(self.param1),
            "param2": _to_json_value(self.param2),
            "period": _to_json_value(self.period),
            "state": _to_json_value(self.state),
            "u": _to_json_value(self.state),
            "param_names": list(self.param_names),
            "state_names": list(self.state_names),
        }
        if self.param2 is not None:
            out["p2"] = _to_json_value(self.param2)
        if include_restart and self._restart:
            out["restart"] = _to_json_value(self._restart)
        return out


@dataclass
class BifurcationBranch:
    """Continued 1D or 2D branch of equilibria, limit cycles, or bifurcations."""

    kind: str
    param_names: tuple[str, ...]
    state_names: tuple[str, ...]
    param1: np.ndarray
    param2: np.ndarray | None
    period: np.ndarray | None
    u: np.ndarray
    u_min: np.ndarray | None
    stable: np.ndarray
    n_unstable: np.ndarray
    eigenvalues: list[np.ndarray]
    special_points_list: list[SpecialPoint] = field(default_factory=list)
    model_name: str = ""

    def __post_init__(self) -> None:
        self.kind = str(self.kind)
        self.param_names = tuple(str(p) for p in self.param_names)
        self.state_names = tuple(str(s) for s in self.state_names)
        self.param1 = np.asarray(self.param1, dtype=np.float64).ravel()
        n = int(self.param1.shape[0])
        self.param2 = (
            None
            if self.param2 is None
            else np.asarray(self.param2, dtype=np.float64).ravel()
        )
        self.period = (
            None
            if self.period is None
            else np.asarray(self.period, dtype=np.float64).ravel()
        )
        u_arr = np.asarray(self.u, dtype=np.float64)
        if u_arr.ndim == 1:
            if n == 0:
                u_arr = u_arr.reshape(0, len(self.state_names))
            else:
                u_arr = u_arr.reshape(n, -1)
        self.u = u_arr
        if self.u_min is not None:
            umin_arr = np.asarray(self.u_min, dtype=np.float64)
            if umin_arr.ndim == 1:
                if n == 0:
                    umin_arr = umin_arr.reshape(0, len(self.state_names))
                else:
                    umin_arr = umin_arr.reshape(n, -1)
            self.u_min = umin_arr
        self.stable = np.asarray(self.stable, dtype=bool).ravel()
        self.n_unstable = np.asarray(self.n_unstable, dtype=np.int64).ravel()
        self.eigenvalues = [
            np.asarray(ev, dtype=np.complex128).ravel() for ev in self.eigenvalues
        ]
        self.special_points_list = list(self.special_points_list)

    def __len__(self) -> int:
        return int(self.param1.shape[0])

    @property
    def is_2d(self) -> bool:
        """Whether this branch is a two-parameter continuation curve."""
        return self.kind.endswith("2") or (
            self.param2 is not None and len(self.param_names) >= 2
        )

    @property
    def is_lc(self) -> bool:
        """Whether this branch represents periodic orbits (limit cycles)."""
        return self.kind == "LC"

    def special_points(self, kind: str | None = None) -> list[SpecialPoint]:
        """Return detected special points, optionally filtered by *kind* (e.g. ``'HB'``)."""
        if kind is None:
            return list(self.special_points_list)
        target = str(kind).upper()
        return [sp for sp in self.special_points_list if sp.kind.upper() == target]

    def observable(
        self,
        expr: ObservableSpec = 0,
        *,
        field: str = "u",
    ) -> np.ndarray:
        """Evaluate an observable along the branch.

        Parameters
        ----------
        expr : int, str, or callable, optional
            State index, state name, ``"L2"``, linear combination (e.g.
            ``"y1 - y2"``), or callable ``f(u_array) -> 1D array``.
        field : {'u', 'u_max', 'u_min'}, optional
            For limit-cycle branches, ``'u'`` / ``'u_max'`` evaluates on the
            upper envelope and ``'u_min'`` evaluates on the lower envelope.

        Notes
        -----
        For limit-cycle (``"LC"``) branches, ``u`` and ``u_min`` store
        component-wise maxima and minima over the periodic orbit rather than
        simultaneous trajectory snapshots. Consequently, evaluating a
        multi-variable observable (such as ``"L2"``, ``"y1 - y2"``, or a
        multi-variable callable) on an ``LC`` branch combines component-wise
        extrema (e.g. ``max(y1) - max(y2)``) rather than computing exact
        extrema of the derived observable over the orbit.
        """
        if field in ("u", "u_max"):
            arr = self.u
        elif field == "u_min":
            if self.u_min is None:
                raise ValueError(
                    f"Branch of kind {self.kind!r} does not have 'u_min' values."
                )
            arr = self.u_min
        else:
            raise ValueError(
                f"Unknown field {field!r}; expected 'u', 'u_max', or 'u_min'."
            )
        if self.is_lc and _is_multivar_observable(expr, self.state_names):
            warnings.warn(
                f"Evaluating multi-variable observable {expr!r} on limit-cycle ('LC') "
                f"branch field {field!r} applies the expression to component-wise orbit "
                f"extrema rather than simultaneous orbit states.",
                UserWarning,
                stacklevel=2,
            )
        return eval_observable(arr, self.state_names, expr)

    def plot(
        self,
        observable: ObservableSpec = 0,
        ax: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Plot this branch using Matplotlib (delegates to :func:`plot_diagram`)."""
        from tvb.simulator.bifurcation.plot import plot_diagram

        return plot_diagram(self, observable=observable, ax=ax, **kwargs)

    def to_tikz(
        self,
        path: str | Path | None = None,
        observable: ObservableSpec = 0,
        **kwargs: Any,
    ) -> str:
        """Export this branch to PGFPlots / TikZ LaTeX (delegates to :func:`export_diagram_tikz`)."""
        from tvb.simulator.bifurcation.tikz import export_diagram_tikz

        return export_diagram_tikz(self, path=path, observable=observable, **kwargs)

    def to_dict(self, *, include_restart: bool = False) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary for export or widget hand-off."""
        return {
            "kind": self.kind,
            "type": self.kind,
            "model_name": self.model_name,
            "is_2d": self.is_2d,
            "is_lc": self.is_lc,
            "param_names": list(self.param_names),
            "state_names": list(self.state_names),
            "param1": _to_json_value(self.param1),
            "param2": _to_json_value(self.param2),
            "period": _to_json_value(self.period),
            "u": _to_json_value(self.u),
            "u_min": _to_json_value(self.u_min),
            "stable": _to_json_value(self.stable),
            "n_unstable": _to_json_value(self.n_unstable),
            "eigenvalues": [
                {
                    "real": _to_json_value(ev.real),
                    "imag": _to_json_value(ev.imag),
                }
                for ev in self.eigenvalues
            ],
            "special_points": [
                sp.to_dict(include_restart=include_restart)
                for sp in self.special_points_list
            ],
        }


@dataclass
class BifurcationDiagram:
    """Container aggregating multiple 1D and/or 2D continuation branches."""

    model_name: str
    branches: list[BifurcationBranch] = field(default_factory=list)
    params: dict[str, float] = field(default_factory=dict)

    def add(self, branch: BifurcationBranch) -> BifurcationDiagram:
        """Append *branch* to the diagram and return ``self`` for chaining."""
        if not isinstance(branch, BifurcationBranch):
            raise TypeError(
                f"Expected a BifurcationBranch, got {type(branch).__name__}."
            )
        self.branches.append(branch)
        return self

    def special_points(self, kind: str | None = None) -> list[SpecialPoint]:
        """Return all special points across branches, optionally filtered by *kind*."""
        pts: list[SpecialPoint] = []
        for branch in self.branches:
            pts.extend(branch.special_points(kind=kind))
        return pts

    def plot(
        self,
        observable: ObservableSpec = 0,
        ax: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Plot this bifurcation diagram with Matplotlib."""
        from tvb.simulator.bifurcation.plot import plot_diagram

        return plot_diagram(self, observable=observable, ax=ax, **kwargs)

    def to_tikz(
        self,
        path: str | Path | None = None,
        observable: ObservableSpec = 0,
        **kwargs: Any,
    ) -> str:
        """Export this bifurcation diagram to PGFPlots / TikZ LaTeX."""
        from tvb.simulator.bifurcation.tikz import export_diagram_tikz

        return export_diagram_tikz(self, path=path, observable=observable, **kwargs)

    def to_widget(
        self,
        model: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Create an interactive :class:`PhasePlaneWidget` pre-populated with this diagram.

        Parameters
        ----------
        model : tvb.simulator.models.Model or str, optional
            TVB model instance (or name). Defaults to instantiating
            ``self.model_name`` with ``self.params`` applied.
        **kwargs
            Additional keyword arguments forwarded to
            :func:`tvb.simulator.plot.phase_plane.phase_plane`.
        """
        from tvb.simulator.plot.phase_plane import phase_plane

        target = model if model is not None else self.model_name
        extra_params = kwargs.pop("params", None)
        merged_params = dict(self.params)
        if extra_params:
            merged_params.update(extra_params)
        return phase_plane(
            target,
            params=merged_params or None,
            diagram=self,
            **kwargs,
        )

    def to_dict(self, *, include_restart: bool = False) -> dict[str, Any]:
        """Serialize the complete diagram to a widget- and JSON-ready dictionary."""
        return {
            "model_name": self.model_name,
            "params": _to_json_value(self.params),
            "branches": [
                br.to_dict(include_restart=include_restart) for br in self.branches
            ],
            "special_points": [
                sp.to_dict(include_restart=include_restart)
                for sp in self.special_points()
            ],
        }


__all__ = [
    "ObservableSpec",
    "Equilibrium",
    "SpecialPoint",
    "BifurcationBranch",
    "BifurcationDiagram",
    "eval_observable",
    "observable_label",
]
