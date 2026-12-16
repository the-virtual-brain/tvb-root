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

"""Expression rewriting/validation and literal formatting helpers for the NumPy reference emitter."""

from __future__ import annotations

import ast
import math
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np


# ===========================================================================
# AST expression rewriting & literal formatting
# ===========================================================================

# Names the generated script imports from numpy (see the ``from numpy import ...`` line
# emitted by ``emit``); ``math.<name>`` spellings are rewritten to the bare name.
_MATH_NAMES = ("exp", "log", "sqrt", "tanh", "sin", "cos", "pi")

_NP_CONST_ALLOWLIST = frozenset({"pi", "e", "inf", "nan"})
_NP_FUNC_ALLOWLIST = (frozenset(_MATH_NAMES) - {"pi"}) | frozenset({
    "where", "sign", "clip", "minimum", "maximum", "abs", "fabs",
    "expm1", "log1p", "arctan2", "arcsin", "arccos", "arctan",
    "sinh", "cosh", "heaviside", "floor", "ceil", "rint", "round",
    "power", "square", "cbrt", "real",
})
_NP_ATTR_ALLOWLIST = _NP_FUNC_ALLOWLIST | _NP_CONST_ALLOWLIST
_NAME_CALL_ALLOWLIST = frozenset(_MATH_NAMES) | frozenset({"abs", "min", "max", "where"})


class _ExprRewriter(ast.NodeTransformer):
    """Translate TVB model/equation expression strings to plain float64 NumPy."""

    def __init__(self, rename: Optional[Dict[str, str]] = None, strip_mode: bool = False):
        self.rename = rename or {}
        self.strip_mode = strip_mode

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        self.generic_visit(node)
        return ast.copy_location(
            ast.Call(
                func=ast.Attribute(value=ast.Name(id="np", ctx=ast.Load()), attr="where", ctx=ast.Load()),
                args=[node.test, node.body, node.orelse],
                keywords=[],
            ),
            node,
        )

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        fn = node.func
        if (
            isinstance(fn, ast.Attribute)
            and isinstance(fn.value, ast.Name)
            and fn.value.id == "nb"
            and len(node.args) == 1
        ):
            return node.args[0]
        if isinstance(fn, ast.Name) and fn.id == "where":
            node.func = ast.Attribute(
                value=ast.Name(id="np", ctx=ast.Load()), attr="where", ctx=ast.Load()
            )
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        # Several stock models spell their equations with ``math.exp`` / ``math.pi``.  The
        # generated script has ``exp``, ``pi`` ... imported from numpy, so drop the prefix.
        if isinstance(node.value, ast.Name) and node.value.id == "math" and node.attr in _MATH_NAMES:
            return ast.copy_location(ast.Name(id=node.attr, ctx=ast.Load()), node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        name = node.id
        if name in self.rename:
            repl = self.rename[name]
            if repl.isidentifier():
                return ast.copy_location(ast.Name(id=repl, ctx=node.ctx), node)
            return ast.copy_location(ast.parse(repl, mode="eval").body, node)
        if self.strip_mode and name.endswith("_m") and len(name) > 2:
            return ast.copy_location(ast.Name(id=name[:-2], ctx=node.ctx), node)
        return node


# Node types a model/equation expression may contain.  Anything else (attribute
# access, lambdas, comprehensions, f-strings, walrus, ...) is rejected before
# the expression is pasted into generated source, so a hostile or buggy custom
# model cannot smuggle arbitrary code into the emitted script.
_SAFE_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Call,
    ast.Name, ast.Load, ast.Constant, ast.Tuple, ast.List, ast.Subscript, ast.Slice,
    ast.Attribute, ast.operator, ast.unaryop, ast.boolop, ast.cmpop,
)


def _is_allowlisted_np_attr(node: ast.Attribute, allowlist: frozenset) -> bool:
    return isinstance(node.value, ast.Name) and node.value.id == "np" and node.attr in allowlist


def _check_safe_call(node: ast.Call, src: str, allowed_name_calls: frozenset) -> None:
    if node.keywords:
        raise NotImplementedError(f"Keyword arguments are not supported in {src!r}")
    fn = node.func
    if isinstance(fn, ast.Name):
        if fn.id not in allowed_name_calls:
            raise NotImplementedError(
                f"Unsupported function call {fn.id!r} in model expression {src!r}"
            )
    elif isinstance(fn, ast.Attribute):
        if not _is_allowlisted_np_attr(fn, _NP_FUNC_ALLOWLIST):
            raise NotImplementedError(
                f"Unsupported function call {ast.unparse(fn)!r} in model expression {src!r}"
            )
    else:
        raise NotImplementedError(
            f"Unsupported call target {ast.unparse(fn)!r} in model expression {src!r}"
        )


def _check_safe_node(node: ast.AST, src: str, allowed_name_calls: frozenset) -> None:
    if not isinstance(node, _SAFE_NODES):
        raise NotImplementedError(
            f"Unsupported syntax {type(node).__name__} in model expression {src!r}"
        )
    if isinstance(node, ast.Name) and node.id.startswith("__"):
        raise NotImplementedError(f"Illegal name {node.id!r} in model expression {src!r}")
    if isinstance(node, ast.Attribute) and not _is_allowlisted_np_attr(node, _NP_ATTR_ALLOWLIST):
        raise NotImplementedError(
            f"Unsupported attribute access {ast.unparse(node)!r} in model expression {src!r}"
        )
    if isinstance(node, ast.Call):
        _check_safe_call(node, src, allowed_name_calls)
    if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, bool, type(None))):
        raise NotImplementedError(f"Unsupported literal {node.value!r} in {src!r}")


def _check_safe_expr(tree: ast.AST, src: str, allowed_calls: Iterable[str] = ()) -> None:
    """Raise ``NotImplementedError`` if ``tree`` contains anything but plain arithmetic/calls."""
    allowed_name_calls = _NAME_CALL_ALLOWLIST | frozenset(allowed_calls)
    for node in ast.walk(tree):
        _check_safe_node(node, src, allowed_name_calls)


def _validate_helper_signature(hn: str, hargs: str) -> None:
    """Validate that a ``dfun_helpers`` header declares a safe plain function signature."""
    if not isinstance(hn, str) or not isinstance(hargs, str) or not hn.isidentifier() or hn.startswith("__"):
        raise NotImplementedError(f"Unsupported helper name {hn!r}")
    try:
        mod = ast.parse(f"def {hn}({hargs}): pass", mode="exec")
    except SyntaxError as exc:
        raise NotImplementedError(f"Invalid helper signature {hn!r}({hargs!r})") from exc
    if len(mod.body) != 1 or not isinstance(mod.body[0], ast.FunctionDef):
        raise NotImplementedError(f"Invalid helper signature {hn!r}({hargs!r})")
    fn = mod.body[0]
    args = fn.args
    if (
        fn.name != hn
        or fn.decorator_list
        or fn.returns is not None
        or len(fn.body) != 1
        or not isinstance(fn.body[0], ast.Pass)
        or args.posonlyargs
        or args.kwonlyargs
        or args.vararg is not None
        or args.kwarg is not None
        or args.defaults
        or args.kw_defaults
        or any(a.annotation is not None or a.arg.startswith("__") for a in args.args)
    ):
        raise NotImplementedError(f"Unsupported helper signature {hn!r}({hargs!r})")


def _translate_expr(
    src: str,
    rename: Optional[Dict[str, str]] = None,
    strip_mode: bool = False,
    allowed_calls: Iterable[str] = (),
) -> str:
    cleaned = src.replace("_{m}", "_m")
    tree = _ExprRewriter(rename=rename, strip_mode=strip_mode).visit(
        ast.parse(cleaned, mode="eval")
    )
    tree = ast.fix_missing_locations(tree)
    _check_safe_expr(tree, src, allowed_calls=allowed_calls)
    return ast.unparse(tree)


def _plain_equation(eq: Any, var_name: str = "t") -> Tuple[str, Dict[str, float]]:
    from tvb.datatypes import equations as tvb_eq

    if type(eq).evaluate is not tvb_eq.Equation.evaluate:
        raise NotImplementedError(f"Equation {type(eq).__name__} overrides evaluate()")
    params = {k: float(np.asarray(v, dtype=float).ravel()[0]) for k, v in eq.parameters.items()}
    return _translate_expr(eq.equation, rename={"var": var_name}), params


def _iround(x: float) -> int:
    """Half-away-from-zero integer rounding matching TVB ReferenceBackend.iround."""
    y = round(x) - 0.5
    return int(y) + (y > 0)


def _fmt_num(v: Any, kind: str = "f") -> str:
    if kind in "iu":
        return str(int(v))
    f = float(v)
    if np.isnan(f):
        return "np.nan"
    if np.isposinf(f):
        return "np.inf"
    if np.isneginf(f):
        return "-np.inf"
    if math.isclose(f, 0.0, abs_tol=0.0):
        return "0.0"
    return repr(f)


def _fmt_array(arr: np.ndarray, indent: int = 4) -> str:
    a = np.asarray(arr)
    if a.ndim == 0 or (a.size == 1 and a.ndim == 1):
        return f"np.array([{_fmt_num(a.ravel()[0], a.dtype.kind)}])"
    if a.ndim == 1:
        return "np.array([" + ", ".join(_fmt_num(v, a.dtype.kind) for v in a) + "])"
    if a.ndim == 2:
        rows = ["[" + ", ".join(_fmt_num(v, a.dtype.kind) for v in row) + "]" for row in a]
        if sum(len(r) for r in rows) < 76:
            return "np.array([" + ", ".join(rows) + "])"
        pad = " " * indent
        return "np.array([\n" + ",\n".join(pad + r for r in rows) + ",\n" + " " * max(0, indent - 4) + "])"
    return f"np.array({a.tolist()!r})"


def _fmt_scalar_or_array(arr: np.ndarray) -> str:
    a = np.asarray(arr, dtype=float)
    if a.size == 1 or np.all(a == a.ravel()[0]):
        return _fmt_num(a.ravel()[0])
    return _fmt_array(a.ravel())


def _reshape_mosaic_nsig(arr: np.ndarray, n_svar: int, n_nodes: int, n_modes: int) -> np.ndarray:
    if arr.ndim == 1:
        for dim, target in (
            (n_svar, (n_svar, 1, 1)),
            (n_nodes, (1, n_nodes, 1)),
            (n_modes, (1, 1, n_modes)),
        ):
            if arr.shape[0] == dim:
                return arr.reshape(target)
    elif arr.ndim == 2:
        for shp, target in (
            ((n_svar, n_nodes), (n_svar, n_nodes, 1)),
            ((n_svar, 1), (n_svar, 1, 1)),
            ((1, n_nodes), (1, n_nodes, 1)),
            ((n_nodes, n_modes), (1, n_nodes, n_modes)),
        ):
            if arr.shape == shp:
                return arr.reshape(target)
    return arr


def _broadcast_nsig(
    nsig_raw: Any,
    n_svar: int,
    n_nodes: int,
    n_modes: int,
    sv_mask: Optional[np.ndarray] = None,
    classic_broadcast: bool = False,
) -> np.ndarray:
    """Broadcast ``noise.nsig`` to ``(n_svar, n_nodes, n_modes)`` matching C++ IR lowering."""
    arr = np.asarray(nsig_raw, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError(f"Invalid noise.nsig: {nsig_raw!r}")
    mask = None if sv_mask is None else np.asarray(sv_mask, dtype=bool).ravel()
    has_nonint = mask is not None and mask.size == n_svar and not np.all(mask)
    n_int = int(mask.sum()) if has_nonint else n_svar

    if arr.size == 1:
        out = np.full((n_svar, n_nodes, n_modes), float(arr.ravel()[0]), dtype=np.float64)
        if has_nonint:
            out[~mask] = 0.0
        return out

    if has_nonint and arr.ndim >= 1 and arr.shape[0] == n_int:
        sub = _broadcast_nsig(arr, n_int, n_nodes, n_modes, sv_mask=None, classic_broadcast=classic_broadcast)
        out = np.zeros((n_svar, n_nodes, n_modes), dtype=np.float64)
        out[mask] = sub
        return out

    if not classic_broadcast:
        arr = _reshape_mosaic_nsig(arr, n_svar, n_nodes, n_modes)

    out = np.array(np.broadcast_to(arr, (n_svar, n_nodes, n_modes)), dtype=np.float64)
    if has_nonint:
        out[~mask] = 0.0
    return out
