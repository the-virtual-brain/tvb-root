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

"""Model specification, TVB model introspection, and stdlib-AST JS lowering.

``ModelSpec`` supports two execution backends in the interactive phase-plane
and bifurcation frontend:

1. **TVB WASM fast-path (``tvb_model_id >= 0``)** via :func:`from_tvb_model`:
   Introspects any stock :class:`tvb.simulator.models.Model` instance (all 30
   compiled stock TVB models plus :class:`~tvb.simulator.models.NeuralODE`)
   and emits a compact JSON-serializable specification that runs natively in
   ``tvb_dyn_core.wasm`` with zero equation transpilation.
2. **Custom ODE string path (``tvb_model_id == -1``)** via
   :meth:`ModelSpec.from_strings`: Parses and validates user-supplied ODE
   expressions using Python's stdlib :mod:`ast` (zero ``sympy`` dependency,
   while still accepting SymPy ``Expr`` objects via ``str(expr)``), lowering
   expressions to clean JavaScript and pure-Python/NumPy RHS callables.
"""

from __future__ import annotations

import ast
import json
import math
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from tvb.simulator.plot.phase_plane._tvb_model_table import TVB_MODEL_TABLE

_MAX_AST_DEPTH = 64
_MAX_AST_NODES = 2048

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# JavaScript / Python reserved words and security-sensitive globals/properties
# disallowed as custom ODE state, parameter, function, or argument identifiers.
_RESERVED_IDENTIFIERS: frozenset[str] = frozenset(
    {
        # JS prototype / global / injection-sensitive names
        "constructor",
        "__proto__",
        "prototype",
        "eval",
        "Function",
        "window",
        "globalThis",
        "document",
        "self",
        "arguments",
        # JS keywords and future reserved words
        "async",
        "await",
        "break",
        "case",
        "catch",
        "class",
        "const",
        "continue",
        "debugger",
        "default",
        "delete",
        "do",
        "else",
        "enum",
        "export",
        "extends",
        "false",
        "finally",
        "for",
        "function",
        "if",
        "implements",
        "import",
        "in",
        "instanceof",
        "interface",
        "let",
        "new",
        "null",
        "package",
        "private",
        "protected",
        "public",
        "return",
        "static",
        "super",
        "switch",
        "this",
        "throw",
        "true",
        "try",
        "typeof",
        "undefined",
        "var",
        "void",
        "while",
        "with",
        "yield",
        # JS built-in globals
        "NaN",
        "Infinity",
        "Math",
        "Object",
        "Array",
        "Number",
        "String",
        "Boolean",
        "Symbol",
        "BigInt",
        "RegExp",
        "Error",
        "JSON",
        "Promise",
        # Python keywords
        "False",
        "None",
        "True",
        "and",
        "as",
        "assert",
        "def",
        "del",
        "elif",
        "except",
        "from",
        "global",
        "is",
        "lambda",
        "nonlocal",
        "not",
        "or",
        "pass",
        "raise",
    }
)


def _validate_identifier(name: str, kind: str) -> None:
    """Validate that *name* is a safe JS/Python identifier for custom ODE specs."""
    if not isinstance(name, str) or not _IDENT_RE.fullmatch(name):
        raise ValueError(
            f"Invalid {kind} identifier {name!r}: must match [A-Za-z_][A-Za-z0-9_]*."
        )
    if name in _RESERVED_IDENTIFIERS:
        raise ValueError(
            f"Reserved {kind} identifier {name!r} is not allowed in custom ODE specs."
        )

# Great-arc source parameter names appended after n_parm for EpileptorCodim3*.
_CODIM3_ARC_PARAMS: dict[str, tuple[str, ...]] = {
    "EpileptorCodim3": (
        "mu1_start",
        "mu2_start",
        "nu_start",
        "mu1_stop",
        "mu2_stop",
        "nu_stop",
    ),
    "EpileptorCodim3SlowMod": (
        "mu1_Ain",
        "mu2_Ain",
        "nu_Ain",
        "mu1_Aend",
        "mu2_Aend",
        "nu_Aend",
        "mu1_Bin",
        "mu2_Bin",
        "nu_Bin",
        "mu1_Bend",
        "mu2_Bend",
        "nu_Bend",
    ),
}

# Fallback model ID table derived from static TVB_MODEL_TABLE
_FALLBACK_TVB_MODEL_IDS: dict[str, int] = {
    name: int(info["id"]) for name, info in TVB_MODEL_TABLE.items()
}

# Allowed mathematical constants and functions in stdlib-AST ODE expressions.
_AST_CONSTANTS_JS: dict[str, str] = {
    "pi": "Math.PI",
    "PI": "Math.PI",
    "e": "Math.E",
    "E": "Math.E",
}

_AST_CONSTANTS_PY: dict[str, float] = {
    "pi": math.pi,
    "PI": math.pi,
    "e": math.e,
    "E": math.e,
}

_AST_FUNCS_JS: dict[str, str] = {
    "exp": "Math.exp",
    "log": "Math.log",
    "log10": "Math.log10",
    "sin": "Math.sin",
    "cos": "Math.cos",
    "tan": "Math.tan",
    "sinh": "Math.sinh",
    "cosh": "Math.cosh",
    "tanh": "Math.tanh",
    "asin": "Math.asin",
    "acos": "Math.acos",
    "atan": "Math.atan",
    "sqrt": "Math.sqrt",
    "abs": "Math.abs",
    "Abs": "Math.abs",
    "sign": "Math.sign",
    "min": "Math.min",
    "Min": "Math.min",
    "max": "Math.max",
    "Max": "Math.max",
    "floor": "Math.floor",
    "ceil": "Math.ceil",
    "safe_exp": "safe_exp",
    "step": "step",
    "rww_H": "rww_H",
    "Heaviside": "__heaviside__",
}

# Builtin function arity constraints: (min_args, max_args or None for variadic).
_AST_FUNC_ARITIES: dict[str, tuple[int, int | None]] = {
    "exp": (1, 1),
    "log": (1, 1),
    "log10": (1, 1),
    "sin": (1, 1),
    "cos": (1, 1),
    "tan": (1, 1),
    "sinh": (1, 1),
    "cosh": (1, 1),
    "tanh": (1, 1),
    "asin": (1, 1),
    "acos": (1, 1),
    "atan": (1, 1),
    "sqrt": (1, 1),
    "abs": (1, 1),
    "Abs": (1, 1),
    "sign": (1, 1),
    "min": (2, None),
    "Min": (2, None),
    "max": (2, None),
    "Max": (2, None),
    "floor": (1, 1),
    "ceil": (1, 1),
    "safe_exp": (1, 1),
    "step": (1, 1),
    "rww_H": (2, 2),
    "Heaviside": (1, 1),
}


def _check_func_arity(
    fname: str,
    n_args: int,
    custom_func_arities: Mapping[str, int] | None = None,
    context: str = "",
) -> None:
    """Validate call argument count for builtin and custom functions."""
    suffix = f" in expression {context!r}" if context else ""
    if fname in _AST_FUNC_ARITIES:
        lo, hi = _AST_FUNC_ARITIES[fname]
        if n_args < lo or (hi is not None and n_args > hi):
            expected = f"exactly {lo}" if lo == hi else f"at least {lo}"
            raise ValueError(
                f"Function {fname!r} expects {expected} argument(s), got {n_args}{suffix}."
            )
        return
    if custom_func_arities is not None and fname in custom_func_arities:
        expected_n = int(custom_func_arities[fname])
        if n_args != expected_n:
            raise ValueError(
                f"Custom function {fname!r} expects {expected_n} argument(s), got {n_args}{suffix}."
            )


def _safe_exp_py(x: Any) -> Any:
    return np.exp(np.clip(np.asarray(x, dtype=np.float64), -709.0, 709.0))


def _step_py(x: Any) -> Any:
    arr = np.asarray(x, dtype=np.float64)
    return float(1.0 if arr >= 0.0 else 0.0) if arr.ndim == 0 else np.where(arr >= 0.0, 1.0, 0.0)


def _heaviside_py(x: Any) -> Any:
    v = float(x)
    if v > 0.0:
        return 1.0
    if v < 0.0:
        return 0.0
    return 0.5


def _rww_H_py(x: Any, d: Any) -> Any:
    xv = float(x)
    dv = float(d)
    dx = dv * xv
    if abs(dx) < 1e-7:
        return 1.0 / dv
    return xv / (1.0 - math.exp(max(-709.0, min(709.0, -dx))))


_AST_FUNCS_PY: dict[str, Callable[..., Any]] = {
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "Abs": np.abs,
    "sign": np.sign,
    "min": min,
    "Min": min,
    "max": max,
    "Max": max,
    "floor": math.floor,
    "ceil": math.ceil,
    "safe_exp": _safe_exp_py,
    "step": _step_py,
    "rww_H": _rww_H_py,
    "Heaviside": _heaviside_py,
}


def _format_js_number(val: int | float) -> str:
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, int):
        return str(val)
    fval = float(val)
    if math.isnan(fval):
        return "NaN"
    if math.isinf(fval):
        return "Infinity" if fval > 0 else "-Infinity"
    s = repr(fval)
    if "." in s and "e" not in s and "E" not in s and s.rstrip("0").endswith("."):
        s = s.rstrip("0").rstrip(".")
    return s


def _normalize_expr_text(expr: Any) -> str:
    """Convert string or SymPy-like expression object to a Python-parseable string."""
    text = str(expr).strip()
    if not text:
        raise ValueError("Expression string must be non-empty.")
    return text


def parse_and_validate_expr(
    expr: Any,
    *,
    allowed_names: set[str],
    custom_func_names: set[str] | None = None,
    custom_func_arities: Mapping[str, int] | None = None,
) -> tuple[str, ast.Expression]:
    """Parse an ODE expression with stdlib :mod:`ast` and validate all AST nodes."""
    text = _normalize_expr_text(expr)
    # '^' in Python is bitwise XOR, which is never valid in ODEs. Catch BitXor clearly.
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Syntax error in expression {text!r}: {exc.msg}") from exc

    cf_names = custom_func_names or set()
    valid_funcs = set(_AST_FUNCS_JS.keys()) | cf_names
    valid_names = set(allowed_names) | set(_AST_CONSTANTS_JS.keys())
    node_count = 0

    def _visit(node: ast.AST, depth: int = 0) -> None:
        nonlocal node_count
        node_count += 1
        if depth > _MAX_AST_DEPTH:
            raise ValueError(
                f"Expression {text!r} exceeds maximum AST nesting depth ({_MAX_AST_DEPTH})."
            )
        if node_count > _MAX_AST_NODES:
            raise ValueError(
                f"Expression {text!r} exceeds maximum AST node count ({_MAX_AST_NODES})."
            )
        if isinstance(node, ast.Expression):
            _visit(node.body, depth + 1)
            return
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return
            raise ValueError(f"Unsupported constant {node.value!r} in expression {text!r}.")
        if isinstance(node, ast.Name):
            if node.id not in valid_names:
                raise ValueError(
                    f"Unknown identifier {node.id!r} in expression {text!r}; "
                    f"allowed names: {sorted(allowed_names)}."
                )
            return
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                raise ValueError(f"Unsupported unary operator in expression {text!r}.")
            _visit(node.operand, depth + 1)
            return
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.BitXor):
                raise ValueError(
                    f"Bitwise '^' is not supported in {text!r}; use '**' for exponentiation."
                )
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                raise ValueError(
                    f"Unsupported binary operator {type(node.op).__name__} in expression {text!r}."
                )
            _visit(node.left, depth + 1)
            _visit(node.right, depth + 1)
            return
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError(
                    f"Only direct function calls are supported in expression {text!r}."
                )
            if node.keywords:
                raise ValueError(
                    f"Keyword arguments are not supported in expression {text!r}."
                )
            fname = node.func.id
            if fname not in valid_funcs:
                raise ValueError(
                    f"Unsupported function {fname!r} in expression {text!r}; "
                    f"supported: {sorted(valid_funcs)}."
                )
            _check_func_arity(fname, len(node.args), custom_func_arities, context=text)
            for arg in node.args:
                _visit(arg, depth + 1)
            return
        if isinstance(node, ast.IfExp):
            _visit(node.test, depth + 1)
            _visit(node.body, depth + 1)
            _visit(node.orelse, depth + 1)
            return
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise ValueError(f"Chained comparisons are not supported in {text!r}.")
            if not isinstance(
                node.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
            ):
                raise ValueError(f"Unsupported comparison operator in {text!r}.")
            _visit(node.left, depth + 1)
            _visit(node.comparators[0], depth + 1)
            return
        raise ValueError(
            f"Unsupported syntax ({type(node).__name__}) in expression {text!r}."
        )

    _visit(tree, 0)
    return text, tree


def ast_expr_to_js(
    tree_or_expr: ast.AST | str,
    symbol_map: Mapping[str, str] | None = None,
    custom_func_names: set[str] | None = None,
    custom_func_arities: Mapping[str, int] | None = None,
) -> str:
    """Lower a validated Python AST expression to a JavaScript expression string."""
    context_text = ""
    if isinstance(tree_or_expr, str):
        context_text = _normalize_expr_text(tree_or_expr)
        try:
            tree: ast.AST = ast.parse(context_text, mode="eval")
        except SyntaxError as exc:
            raise ValueError(
                f"Syntax error in expression {context_text!r}: {exc.msg}"
            ) from exc
    else:
        tree = tree_or_expr

    sym_map = symbol_map or {}
    cf_names = custom_func_names or set()

    _CMP_JS = {
        ast.Lt: "<",
        ast.LtE: "<=",
        ast.Gt: ">",
        ast.GtE: ">=",
        ast.Eq: "===",
        ast.NotEq: "!==",
    }
    node_count = 0

    def _emit(node: ast.AST, depth: int = 0) -> str:
        nonlocal node_count
        node_count += 1
        if depth > _MAX_AST_DEPTH:
            raise ValueError(
                f"Expression exceeds maximum AST nesting depth ({_MAX_AST_DEPTH})."
            )
        if node_count > _MAX_AST_NODES:
            raise ValueError(
                f"Expression exceeds maximum AST node count ({_MAX_AST_NODES})."
            )
        if isinstance(node, ast.Expression):
            return _emit(node.body, depth + 1)
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                raise ValueError(f"Unsupported constant {node.value!r} in expression.")
            return _format_js_number(node.value)
        if isinstance(node, ast.Name):
            if node.id in sym_map:
                return sym_map[node.id]
            if node.id in _AST_CONSTANTS_JS:
                return _AST_CONSTANTS_JS[node.id]
            _validate_identifier(node.id, "expression symbol")
            return node.id
        if isinstance(node, ast.UnaryOp):
            operand = _emit(node.operand, depth + 1)
            if isinstance(node.op, ast.UAdd):
                return f"(+{operand})"
            if isinstance(node.op, ast.USub):
                if isinstance(node.operand, (ast.Constant, ast.Name, ast.Call)):
                    return f"-{operand}"
                return f"-({operand})"
            raise ValueError(f"Unsupported unary op: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.BitXor):
                raise ValueError(
                    "Bitwise '^' is not supported; use '**' for exponentiation."
                )
            if isinstance(node.op, ast.Pow):
                base = _emit(node.left, depth + 1)
                if (
                    isinstance(node.right, ast.Constant)
                    and isinstance(node.right.value, (int, float))
                    and not isinstance(node.right.value, bool)
                    and abs(float(node.right.value) - 0.5) < 1e-12
                ):
                    return f"Math.sqrt({base})"
                exp = _emit(node.right, depth + 1)
                return f"Math.pow({base}, {exp})"
            left = _emit(node.left, depth + 1)
            right = _emit(node.right, depth + 1)
            if isinstance(node.op, ast.Add):
                return f"({left} + {right})"
            if isinstance(node.op, ast.Sub):
                return f"({left} - {right})"
            if isinstance(node.op, ast.Mult):
                return f"({left} * {right})"
            if isinstance(node.op, ast.Div):
                return f"({left} / {right})"
            raise ValueError(f"Unsupported binop: {type(node.op).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only direct function calls are supported.")
            if node.keywords:
                raise ValueError("Keyword arguments are not supported.")
            fname = node.func.id
            if fname not in _AST_FUNCS_JS and fname not in cf_names:
                raise ValueError(f"Unsupported function: {fname!r}")
            _check_func_arity(
                fname, len(node.args), custom_func_arities, context=context_text
            )
            args = [_emit(a, depth + 1) for a in node.args]
            if fname == "Heaviside":
                a0 = args[0]
                return f"((v => (v > 0 ? 1 : (v < 0 ? 0 : 0.5)))({a0}))"
            if fname in _AST_FUNCS_JS:
                return f"{_AST_FUNCS_JS[fname]}({', '.join(args)})"
            return f"{fname}({', '.join(args)})"
        if isinstance(node, ast.IfExp):
            return (
                f"({_emit(node.test, depth + 1)} ? "
                f"{_emit(node.body, depth + 1)} : {_emit(node.orelse, depth + 1)})"
            )
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise ValueError("Chained comparisons are not supported.")
            op = _CMP_JS.get(type(node.ops[0]))
            if op is None:
                raise ValueError(
                    f"Unsupported comparison operator: {type(node.ops[0]).__name__}"
                )
            return f"({_emit(node.left, depth + 1)} {op} {_emit(node.comparators[0], depth + 1)})"
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    return _emit(tree, 0)


def _eval_ast_node(
    node: ast.AST,
    env: Mapping[str, float],
    funcs: Mapping[str, Callable[..., Any]],
) -> Any:
    """Evaluate a validated AST expression against numeric bindings."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, env, funcs)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in _AST_CONSTANTS_PY:
            return _AST_CONSTANTS_PY[node.id]
        raise KeyError(f"Unbound symbol {node.id!r}")
    if isinstance(node, ast.UnaryOp):
        v = _eval_ast_node(node.operand, env, funcs)
        return +v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp):
        lv = _eval_ast_node(node.left, env, funcs)
        rv = _eval_ast_node(node.right, env, funcs)
        if isinstance(node.op, ast.Add):
            return lv + rv
        if isinstance(node.op, ast.Sub):
            return lv - rv
        if isinstance(node.op, ast.Mult):
            return lv * rv
        if isinstance(node.op, ast.Div):
            return lv / rv
        if isinstance(node.op, ast.Pow):
            return lv ** rv
        raise ValueError(f"Unsupported binop {type(node.op).__name__}")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct function calls are supported.")
        fn = funcs[node.func.id]
        args = [_eval_ast_node(a, env, funcs) for a in node.args]
        return fn(*args)
    if isinstance(node, ast.IfExp):
        cond = _eval_ast_node(node.test, env, funcs)
        return _eval_ast_node(node.body if cond else node.orelse, env, funcs)
    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise ValueError("Chained comparisons are not supported.")
        lv = _eval_ast_node(node.left, env, funcs)
        rv = _eval_ast_node(node.comparators[0], env, funcs)
        op = node.ops[0]
        if isinstance(op, ast.Lt):
            return lv < rv
        if isinstance(op, ast.LtE):
            return lv <= rv
        if isinstance(op, ast.Gt):
            return lv > rv
        if isinstance(op, ast.GtE):
            return lv >= rv
        if isinstance(op, ast.Eq):
            return lv == rv
        if isinstance(op, ast.NotEq):
            return lv != rv
    raise ValueError(f"Unsupported AST node {type(node).__name__}")


def _clean_bound_value(val: Any) -> float | None:
    """Convert TVB sentinel infinities (±1.797e308 / ±inf / None) to None."""
    if val is None:
        return None
    fval = float(val)
    if not math.isfinite(fval) or abs(fval) >= 1e300:
        return None
    return fval


def _expand_degenerate_range(
    lo: float,
    hi: float,
    bound: tuple[float | None, float | None] | None = None,
) -> tuple[float, float, float]:
    """Ensure a finite strictly increasing [lo, hi] range and sensible default."""
    lo_f = float(lo)
    hi_f = float(hi)
    if not math.isfinite(lo_f):
        lo_f = -1.0
    if not math.isfinite(hi_f):
        hi_f = 1.0
    if lo_f > hi_f:
        lo_f, hi_f = hi_f, lo_f
    if hi_f - lo_f < 1e-12:
        default = lo_f
        pad = max(1.0, abs(default) * 0.5)
        lo_f = default - pad
        hi_f = default + pad
        if bound is not None:
            if bound[0] is not None:
                lo_f = max(lo_f, bound[0])
                if hi_f <= lo_f:
                    hi_f = lo_f + max(1.0, abs(lo_f) * 0.5)
            if bound[1] is not None:
                hi_f = min(hi_f, bound[1])
                if lo_f >= hi_f:
                    lo_f = hi_f - max(1.0, abs(hi_f) * 0.5)
            if bound[0] is not None and bound[1] is not None and bound[0] < bound[1]:
                lo_f = max(lo_f, bound[0])
                hi_f = min(hi_f, bound[1])
        default = min(max(default, lo_f), hi_f)
    else:
        if bound is not None:
            if bound[0] is not None and lo_f < bound[0]:
                lo_f = bound[0]
            if bound[1] is not None and hi_f > bound[1]:
                hi_f = bound[1]
            if hi_f <= lo_f:
                if bound[0] is not None and bound[1] is not None and bound[0] < bound[1]:
                    lo_f, hi_f = bound[0], bound[1]
                elif bound[0] is not None:
                    hi_f = lo_f + max(1.0, abs(lo_f) * 0.5)
                else:
                    lo_f = hi_f - max(1.0, abs(hi_f) * 0.5)
        default = 0.5 * (lo_f + hi_f)
    return default, lo_f, hi_f


def _extract_param_range(
    cls: type,
    pname: str,
    value: float,
    is_bool: bool = False,
) -> tuple[float, float, float, str]:
    """Extract (lo, hi, step, doc) for a TVB model parameter."""
    base = pname.split(":", 1)[0]
    tr = getattr(cls, base, None)
    doc = ""
    if tr is not None:
        doc = str(getattr(tr, "label", "") or getattr(tr, "doc", "") or "").strip()
        if len(doc) > 120:
            doc = doc[:117] + "..."

    if is_bool:
        return 0.0, 1.0, 1.0, doc or f"Boolean flag {pname}"

    lo: float | None = None
    hi: float | None = None
    step: float | None = None
    domain = getattr(tr, "domain", None) if tr is not None else None
    if domain is not None:
        d_lo = getattr(domain, "lo", None)
        d_hi = getattr(domain, "hi", None)
        d_step = getattr(domain, "step", None)
        if d_lo is not None and math.isfinite(float(d_lo)) and abs(float(d_lo)) < 1e300:
            lo = float(d_lo)
        if d_hi is not None and math.isfinite(float(d_hi)) and abs(float(d_hi)) < 1e300:
            hi = float(d_hi)
        if d_step is not None and math.isfinite(float(d_step)) and float(d_step) > 0:
            step = float(d_step)

    if lo is None or hi is None or hi <= lo:
        span = max(1.0, abs(value) * 2.0)
        lo = value - span
        hi = value + span
    else:
        if value < lo:
            lo = value - max(0.1 * (hi - lo), abs(value) * 0.25)
        if value > hi:
            hi = value + max(0.1 * (hi - lo), abs(value) * 0.25)

    if step is None or step <= 0 or step > (hi - lo):
        step = (hi - lo) / 500.0
    return float(lo), float(hi), float(step), doc or f"Parameter {pname}"


def _pack_scalar_model_param(model: Any, key: str) -> tuple[float, bool]:
    """Extract scalar float64 value and boolean flag for a TVB model parameter."""
    if ":" in key:
        base, idx_s = key.split(":", 1)
        idx = int(idx_s)
        raw_attr = getattr(model, base)
        raw_arr = np.asarray(raw_attr)
        is_bool = raw_arr.dtype == np.bool_
        flat = raw_arr.astype(np.float64).ravel()
        if idx >= flat.size:
            raise ValueError(
                f"{type(model).__name__}.{base}: index {idx} out of range for size {flat.size}."
            )
        return float(flat[idx]), is_bool

    val = getattr(model, key, None)
    if val is None and hasattr(model, "update_derived_parameters"):
        model.update_derived_parameters()
        val = getattr(model, key, None)
    if val is None:
        raise ValueError(f"{type(model).__name__}.{key}: parameter is missing or None.")

    is_bool = isinstance(val, (bool, np.bool_)) or (
        isinstance(val, np.ndarray) and val.dtype == np.bool_
    )
    arr = np.asarray(val, dtype=np.float64).ravel()
    if arr.size != 1:
        raise ValueError(
            f"{type(model).__name__}.{key}: single-node phase plane requires "
            f"scalar parameters (size 1), got shape {np.asarray(val).shape}."
        )
    return float(arr[0]), is_bool


def _pack_coupling_list(
    value: Any,
    n_channels: int,
    n_modes: int,
    label: str,
) -> list[float] | None:
    """Pack constant coupling / local_coupling to a flat JSON-safe list."""
    if value is None:
        return None
    eff_ch = max(1, int(n_channels))
    nm = max(1, int(n_modes))
    expected = eff_ch * nm
    arr = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must contain only finite numbers.")
    flat = arr.ravel()
    if flat.size == 1:
        vec = np.full(expected, float(flat[0]), dtype=np.float64)
    elif flat.size == eff_ch:
        vec = np.repeat(flat, nm)
    elif flat.size == expected:
        vec = flat
    else:
        raise ValueError(
            f"{label} length ({flat.size}) incompatible with "
            f"n_channels={eff_ch}, n_modes={nm} (expected 1, {eff_ch}, or {expected})."
        )
    return [float(x) for x in vec]


def _pure_python_tvb_model_info(model: Any) -> dict[str, Any]:
    """Pure-Python metadata lookup from static ``TVB_MODEL_TABLE`` when ``_cpp`` is unavailable."""
    cls_name = type(model).__name__
    entry = TVB_MODEL_TABLE.get(cls_name)
    if entry is None:
        raise ValueError(
            f"{cls_name!r} is not one of the 30 compiled stock TVB models supported by "
            f"from_tvb_model(). For custom ODE systems, use ModelSpec.from_strings(...) "
            f"or phase_plane(equations, state_vars, params)."
        )
    return {
        "id": int(entry["id"]),
        "name": str(entry["name"]),
        "n_svar": int(entry["n_svar"]),
        "n_parm": int(entry["n_parm"]),
        "n_modes": int(entry["n_modes"]),
        "n_cvar": int(entry["n_cvar"]),
        "n_lc_channels": int(entry["n_lc_channels"]),
        "derived_size": int(entry["derived_size"]),
        "is_handwritten": bool(entry["is_handwritten"]),
        "svar_names": list(entry["svar_names"]),
        "parm_names": list(entry["parm_names"]),
    }


class ModelSpec:
    """Validated model specification for the TVB phase-plane & bifurcation widget.

    Supports both:
      - Stock TVB compiled models (``tvb_model_id >= 0``) via :func:`from_tvb_model`,
        running natively in ``tvb_dyn_core.wasm`` without equation transpilation.
      - Custom user-supplied ODE strings (``tvb_model_id == -1``) via
        :meth:`from_strings`, validated and lowered using Python's stdlib ``ast``.
    """

    def __init__(
        self,
        *,
        equations: Mapping[str, Any] | None = None,
        state_vars: Mapping[str, tuple[float, tuple[float, float]]],
        parameters: Mapping[str, tuple[float, tuple[float, float], float]],
        display: Sequence[str] | None = None,
        custom_functions: Mapping[str, tuple[list[str], Any]] | None = None,
        bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
        integrator: str = "rk4",
        noise_per_var: Sequence[float] | None = None,
        name: str = "Custom",
        tvb_model_id: int = -1,
        tvb_model_name: str | None = None,
        param_order: Sequence[str] | None = None,
        param_docs: Mapping[str, str] | None = None,
        coupling: Sequence[float] | None = None,
        local_coupling: Sequence[float] | None = None,
        n_modes: int = 1,
        visible_parameters: Sequence[str] | None = None,
        dt: float | None = None,
        t_max: float | None = None,
        neural_ode: Mapping[str, Any] | None = None,
    ) -> None:
        self.name = str(name)
        self.tvb_model_id = int(tvb_model_id)
        self.tvb_model_name = str(tvb_model_name) if tvb_model_name is not None else (
            self.name if self.tvb_model_id >= 0 else None
        )
        self.n_modes = max(1, int(n_modes))
        self.state_vars: dict[str, tuple[float, tuple[float, float]]] = {
            str(k): (float(v[0]), (float(v[1][0]), float(v[1][1])))
            for k, v in state_vars.items()
        }
        self.parameters: dict[str, tuple[float, tuple[float, float], float]] = {
            str(k): (float(v[0]), (float(v[1][0]), float(v[1][1])), float(v[2]))
            for k, v in parameters.items()
        }
        self.param_order: list[str] = (
            [str(p) for p in param_order]
            if param_order is not None
            else list(self.parameters.keys())
        )
        self.param_docs: dict[str, str] = {
            str(k): str(v) for k, v in (param_docs or {}).items()
        }
        self.coupling: list[float] | None = (
            [float(x) for x in coupling] if coupling is not None else None
        )
        self.local_coupling: list[float] | None = (
            [float(x) for x in local_coupling] if local_coupling is not None else None
        )
        self.visible_parameters: list[str] | None = (
            [str(p) for p in visible_parameters] if visible_parameters is not None else None
        )
        self.dt: float | None = float(dt) if dt is not None else None
        self.t_max: float | None = float(t_max) if t_max is not None else None
        self.neural_ode: dict[str, Any] | None = (
            dict(neural_ode) if neural_ode is not None else None
        )
        if self.tvb_model_id == 13 and self.neural_ode is None:
            raise ValueError(
                "ModelSpec with tvb_model_id=13 (NeuralODE) requires a non-None neural_ode payload."
            )

        self.bounds: dict[str, tuple[float | None, float | None]] = {}
        for bname, (blo, bhi) in (bounds or {}).items():
            blo_c = _clean_bound_value(blo)
            bhi_c = _clean_bound_value(bhi)
            if blo_c is not None or bhi_c is not None:
                self.bounds[str(bname)] = (blo_c, bhi_c)

        self.integrator = str(integrator)
        self.noise_per_var = (
            [float(x) for x in noise_per_var] if noise_per_var is not None else None
        )

        state_names = list(self.state_vars.keys())
        param_names = list(self.parameters.keys())
        if not state_names:
            raise ValueError("ModelSpec requires at least one state variable.")

        # Validate bounds
        for bname, (blo, bhi) in self.bounds.items():
            if bname not in state_names:
                raise ValueError(
                    f"Bound key '{bname}' is not a declared state variable. Declared: {state_names}"
                )
            if blo is not None and bhi is not None and blo > bhi:
                raise ValueError(f"Invalid bounds for '{bname}': lower {blo} > upper {bhi}")

        # Validate custom functions and equations (only for custom ODE path)
        self.custom_functions: dict[str, tuple[list[str], str]] = {}
        self._custom_func_asts: dict[str, tuple[list[str], ast.Expression]] = {}
        self.equations: dict[str, str] = {}
        self._equation_asts: dict[str, ast.Expression] = {}

        if self.tvb_model_id < 0:
            for sname in state_names:
                _validate_identifier(sname, "state variable")
            for pname in param_names:
                _validate_identifier(pname, "parameter")

            raw_cfs = custom_functions or {}
            cf_arities: dict[str, int] = {}
            normalized_cfs: dict[str, tuple[list[str], Any]] = {}
            for raw_fname, (fargs, fbody) in raw_cfs.items():
                fname = str(raw_fname)
                _validate_identifier(fname, "custom function")
                if fname in _AST_FUNCS_JS:
                    raise ValueError(
                        f"Custom function {fname!r} cannot shadow built-in function."
                    )
                fargs_list = [str(a) for a in fargs]
                for a_name in fargs_list:
                    _validate_identifier(a_name, "custom function argument")
                if len(set(fargs_list)) != len(fargs_list):
                    raise ValueError(
                        f"Custom function {fname!r} has duplicate argument names: {fargs_list}."
                    )
                cf_arities[fname] = len(fargs_list)
                normalized_cfs[fname] = (fargs_list, fbody)

            cf_names = set(normalized_cfs.keys())
            param_set = set(param_names)
            for fname, (fargs_list, fbody) in normalized_cfs.items():
                txt, tree = parse_and_validate_expr(
                    fbody,
                    allowed_names=param_set | set(fargs_list),
                    custom_func_names=cf_names,
                    custom_func_arities=cf_arities,
                )
                self.custom_functions[fname] = (fargs_list, txt)
                self._custom_func_asts[fname] = (fargs_list, tree)

            # Detect circular dependencies among custom functions (direct or mutual recursion)
            cf_deps: dict[str, set[str]] = {}
            for fname, (_, ftree) in self._custom_func_asts.items():
                deps = {
                    node.func.id
                    for node in ast.walk(ftree)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id in cf_names
                }
                cf_deps[fname] = deps

            visit_state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
            path: list[str] = []

            def _dfs_cycle(fn: str) -> None:
                visit_state[fn] = 1
                path.append(fn)
                for dep in cf_deps.get(fn, ()):
                    st = visit_state.get(dep, 0)
                    if st == 1:
                        idx = path.index(dep)
                        cycle_str = " -> ".join(path[idx:] + [dep])
                        raise ValueError(
                            f"Circular custom function dependency detected: {cycle_str}."
                        )
                    if st == 0:
                        _dfs_cycle(dep)
                path.pop()
                visit_state[fn] = 2

            for fname in cf_deps:
                if visit_state.get(fname, 0) == 0:
                    _dfs_cycle(fname)

            base_allowed = set(state_names) | param_set
            raw_eqs = equations or {}
            for eq_name, eq_expr in raw_eqs.items():
                ename = str(eq_name)
                if ename not in state_names:
                    raise ValueError(
                        f"Equation key '{ename}' is not a declared state variable. "
                        f"Declared: {state_names}"
                    )
                txt, tree = parse_and_validate_expr(
                    eq_expr,
                    allowed_names=base_allowed,
                    custom_func_names=cf_names,
                    custom_func_arities=cf_arities,
                )
                self.equations[ename] = txt
                self._equation_asts[ename] = tree

            missing_eqs = [s for s in state_names if s not in self.equations]
            if missing_eqs:
                raise ValueError(
                    f"Missing equations for state variable(s): {missing_eqs}. "
                    f"Declared state variables: {state_names}."
                )
        else:
            # TVB compiled WASM model: equations are intentionally empty
            self.equations = {}

        # Resolve display
        if display is None:
            self.display = [state_names[0]] if len(state_names) == 1 else state_names[:2]
        else:
            self.display = [str(d) for d in display]

        if len(self.display) == 0:
            raise ValueError("display must contain at least one state variable")
        if len(self.display) > 2:
            raise ValueError(
                f"Phase-plane projection supports at most 2 displayed variables; got {self.display}"
            )
        if len(set(self.display)) != len(self.display):
            raise ValueError(f"display contains duplicates: {self.display}")
        for d in self.display:
            if d not in state_names:
                raise ValueError(f"display variable '{d}' is not in state_vars ({state_names})")

        if self.integrator not in ("rk4", "heun"):
            raise ValueError(f"integrator must be 'rk4' or 'heun', got {self.integrator!r}")

        if self.noise_per_var is not None and len(self.noise_per_var) != len(state_names):
            raise ValueError(
                f"noise_per_var length ({len(self.noise_per_var)}) must match "
                f"number of state variables ({len(state_names)})"
            )

    @property
    def is_tvb_wasm(self) -> bool:
        """Whether this specification targets a compiled model in ``tvb_dyn_core.wasm``."""
        return self.tvb_model_id >= 0

    # ------------------------------------------------------------------
    #  Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def from_tvb_model(
        cls,
        model: Any,
        *,
        coupling: Any = None,
        local_coupling: Any = None,
        display: Sequence[str] | None = None,
        visible_parameters: Sequence[str] | None = None,
        dt: float | None = None,
        t_max: float | None = None,
    ) -> ModelSpec:
        """Introspect any :class:`tvb.simulator.models.Model` instance into a WASM ``ModelSpec``.

        Parameters
        ----------
        model : tvb.simulator.models.Model
            Configured or unconfigured TVB neural mass model instance.
        coupling : float or array-like, optional
            Optional constant long-range coupling vector pinned for single-node analysis.
        local_coupling : float or array-like, optional
            Optional constant local coupling value/vector pinned for single-node analysis.
        display : sequence of str, optional
            State variable names for the X and Y phase-plane axes.
        visible_parameters : sequence of str, optional
            Optional subset/ordering of parameters to expose as primary sliders.
        dt, t_max : float, optional
            Optional default integration step and duration hints for the widget.
        """
        return from_tvb_model(
            model,
            coupling=coupling,
            local_coupling=local_coupling,
            display=display,
            visible_parameters=visible_parameters,
            dt=dt,
            t_max=t_max,
        )

    @classmethod
    def from_strings(
        cls,
        equations: list[Any] | dict[str, Any],
        state_vars: Mapping[str, tuple[float, float]],
        params: Mapping[str, Sequence[float]],
        *,
        display: Sequence[str] | None = None,
        custom_functions: Mapping[str, Any] | None = None,
        bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
        integrator: str = "rk4",
        noise_per_var: Sequence[float] | None = None,
        name: str = "Custom",
    ) -> ModelSpec:
        """Build a custom ODE ``ModelSpec`` from equation strings (or SymPy expressions).

        Uses Python stdlib :mod:`ast` (no ``sympy`` required). SymPy ``Expr``
        objects are accepted transparently via ``str(expr)``.
        """
        if isinstance(equations, (list, tuple)):
            eq_names = list(state_vars.keys())
            if len(equations) != len(eq_names):
                raise ValueError(
                    f"{len(equations)} equations but {len(eq_names)} state variables"
                )
            eq_dict: dict[str, Any] = dict(zip(eq_names, equations))
        elif isinstance(equations, Mapping):
            eq_dict = dict(equations)
        else:
            raise TypeError(
                f"equations must be a list or dict, got {type(equations).__name__}"
            )

        state_vars_full: dict[str, tuple[float, tuple[float, float]]] = {}
        for sname, lims in state_vars.items():
            lo, hi = float(lims[0]), float(lims[1])
            default = 0.5 * (lo + hi)
            state_vars_full[str(sname)] = (default, (lo, hi))

        params_full: dict[str, tuple[float, tuple[float, float], float]] = {}
        for pname, spec in params.items():
            vals = list(spec)
            if len(vals) < 3:
                raise ValueError(
                    f"Parameter '{pname}' spec must be (default, min, max) or "
                    f"(default, min, max, step); got {spec!r}"
                )
            default, lo, hi = float(vals[0]), float(vals[1]), float(vals[2])
            step = float(vals[3]) if len(vals) >= 4 else (hi - lo) / 500.0
            params_full[str(pname)] = (default, (lo, hi), step)

        cf_parsed: dict[str, tuple[list[str], str]] | None = None
        if custom_functions:
            cf_parsed = {}
            for fname, fspec in custom_functions.items():
                if isinstance(fspec, (tuple, list)) and len(fspec) == 2:
                    fargs = [str(a) for a in fspec[0]]
                    fbody = _normalize_expr_text(fspec[1])
                    cf_parsed[str(fname)] = (fargs, fbody)
                else:
                    cf_parsed[str(fname)] = ([], _normalize_expr_text(fspec))

        return cls(
            equations=eq_dict,
            state_vars=state_vars_full,
            parameters=params_full,
            display=display,
            custom_functions=cf_parsed,
            bounds=bounds,
            integrator=integrator,
            noise_per_var=noise_per_var,
            name=name,
            tvb_model_id=-1,
        )

    @classmethod
    def from_sympy(
        cls,
        equations: list[Any] | Mapping[Any, Any],
        variables: Sequence[Any],
        parameters: Mapping[Any, Any],
        *,
        state_vars: Mapping[str, tuple[float, float]] | None = None,
        display: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> ModelSpec:
        """Build a ``ModelSpec`` from SymPy expressions without requiring ``sympy`` import."""
        var_names = [str(v) for v in variables]
        if isinstance(equations, (list, tuple)):
            if len(equations) != len(var_names):
                raise ValueError(
                    f"{len(equations)} equations but {len(var_names)} variables"
                )
            eq_dict = {n: str(e) for n, e in zip(var_names, equations)}
        else:
            eq_dict = {str(k): str(v) for k, v in equations.items()}

        sv_map = (
            {str(k): (float(v[0]), float(v[1])) for k, v in state_vars.items()}
            if state_vars is not None
            else {n: (-5.0, 5.0) for n in var_names}
        )
        p_map: dict[str, tuple[float, ...]] = {}
        for sym, spec in parameters.items():
            name = str(sym)
            if isinstance(spec, (tuple, list)):
                p_map[name] = tuple(float(x) for x in spec)
            else:
                v = float(spec)
                p_map[name] = (v, v - 10.0, v + 10.0, 0.1)
        disp = [str(d) for d in display] if display is not None else None
        return cls.from_strings(
            equations=eq_dict,
            state_vars=sv_map,
            params=p_map,
            display=disp,
            **kwargs,
        )

    # ------------------------------------------------------------------
    #  AST lowering & pure-Python/NumPy RHS evaluation (custom ODE path)
    # ------------------------------------------------------------------

    def js_equations(self) -> dict[str, str]:
        """Return JavaScript expressions lowered from validated AST equations."""
        cf_names = set(self.custom_functions.keys())
        cf_arities = {fname: len(fargs) for fname, (fargs, _) in self.custom_functions.items()}
        return {
            name: ast_expr_to_js(
                tree, custom_func_names=cf_names, custom_func_arities=cf_arities
            )
            for name, tree in self._equation_asts.items()
        }

    def js_custom_functions(self) -> dict[str, str]:
        """Return JavaScript function definitions for declared custom functions."""
        cf_names = set(self.custom_functions.keys())
        cf_arities = {fname: len(fargs) for fname, (fargs, _) in self.custom_functions.items()}
        out: dict[str, str] = {}
        for fname, (fargs, tree) in self._custom_func_asts.items():
            body_js = ast_expr_to_js(
                tree, custom_func_names=cf_names, custom_func_arities=cf_arities
            )
            out[fname] = f"function {fname}({', '.join(fargs)}) {{ return {body_js}; }}"
        return out

    def rhs_function(
        self,
        param_values: Mapping[str, float] | None = None,
    ) -> Callable[[float, Sequence[float]], list[float]]:
        """Return a pure-Python/NumPy callable ``f(t, state) -> list[float]``.

        For custom string ODEs, evaluates the validated stdlib AST directly
        (zero ``sympy`` dependency). Suitable for parity tests and ``solve_ivp``.
        """
        if self.tvb_model_id >= 0:
            raise ValueError(
                "rhs_function() is only defined for custom string ModelSpecs; "
                "for TVB models call model.dfun() or tvb.simulator.bifurcation."
            )

        p_vals = {
            k: float((param_values or {}).get(k, spec[0]))
            for k, spec in self.parameters.items()
        }
        state_names = list(self.state_vars.keys())
        eq_trees = [self._equation_asts[n] for n in state_names]

        # Build custom-function callables supporting references to earlier/other funcs
        funcs: dict[str, Callable[..., Any]] = dict(_AST_FUNCS_PY)

        def _make_cf(fargs: list[str], ftree: ast.Expression) -> Callable[..., float]:
            def _cf(*call_args: Any) -> float:
                local_env = dict(p_vals)
                for a_name, a_val in zip(fargs, call_args):
                    local_env[a_name] = float(a_val)
                return float(_eval_ast_node(ftree, local_env, funcs))

            return _cf

        for fname, (fargs, ftree) in self._custom_func_asts.items():
            funcs[fname] = _make_cf(fargs, ftree)

        def f(_t: float, state: Sequence[float]) -> list[float]:
            env = dict(p_vals)
            for sname, sval in zip(state_names, state):
                env[sname] = float(sval)
            return [float(_eval_ast_node(tree, env, funcs)) for tree in eq_trees]

        return f

    # ------------------------------------------------------------------
    #  JSON-serializable widget state
    # ------------------------------------------------------------------

    def to_widget_state(self) -> dict[str, Any]:
        """Return a JSON-serializable dict consumed by the JS widget."""
        state_names = list(self.state_vars.keys())
        display_indices = [state_names.index(d) for d in self.display]

        state_vars_out: dict[str, Any] = {}
        for n, (default, (lo, hi)) in self.state_vars.items():
            entry: dict[str, Any] = {"default": default, "range": [lo, hi]}
            if n in self.bounds:
                entry["bounds"] = [self.bounds[n][0], self.bounds[n][1]]
            state_vars_out[n] = entry

        params_out: dict[str, Any] = {}
        for n, (default, (lo, hi), step) in self.parameters.items():
            p_entry: dict[str, Any] = {
                "default": default,
                "range": [lo, hi],
                "step": step,
            }
            if n in self.param_docs:
                p_entry["doc"] = self.param_docs[n]
            params_out[n] = p_entry

        bounds_out = {
            n: [b[0], b[1]] for n, b in self.bounds.items()
        }

        cf_out = {
            fname: {"vars": list(fargs), "expr": fbody}
            for fname, (fargs, fbody) in self.custom_functions.items()
        }

        payload: dict[str, Any] = {
            "name": self.name,
            "tvb_model_id": self.tvb_model_id,
            "tvb_model_name": self.tvb_model_name,
            "param_order": list(self.param_order),
            "coupling": list(self.coupling) if self.coupling is not None else None,
            "local_coupling": (
                list(self.local_coupling) if self.local_coupling is not None else None
            ),
            "n_modes": self.n_modes,
            "state_vars": state_vars_out,
            "parameters": params_out,
            "bounds": bounds_out,
            "equations": dict(self.equations),
            "display": display_indices,
            "custom_functions": cf_out,
            "integrator": self.integrator,
            "noise_per_var": (
                list(self.noise_per_var) if self.noise_per_var is not None else None
            ),
        }
        if self.tvb_model_id < 0:
            payload["js_equations"] = self.js_equations()
        if self.visible_parameters is not None:
            payload["visible_parameters"] = list(self.visible_parameters)
        if self.dt is not None:
            payload["dt"] = self.dt
        if self.t_max is not None:
            payload["t_max"] = self.t_max
        if self.neural_ode is not None:
            payload["neural_ode"] = dict(self.neural_ode)
        return payload

    def to_json(self) -> str:
        """Pretty-printed JSON representation of :meth:`to_widget_state`."""
        return json.dumps(self.to_widget_state(), indent=2)


def from_tvb_model(
    model: Any,
    *,
    coupling: Any = None,
    local_coupling: Any = None,
    display: Sequence[str] | None = None,
    visible_parameters: Sequence[str] | None = None,
    dt: float | None = None,
    t_max: float | None = None,
) -> ModelSpec:
    """Introspect any :class:`tvb.simulator.models.Model` into a WASM :class:`ModelSpec`.

    Works for all 30 stock TVB models (1D to 18D, single- and multi-mode,
    bounded and unbounded, continuous and boolean flags) as well as
    :class:`tvb.simulator.models.NeuralODE`.
    """
    cls = type(model)
    cls_name = cls.__name__

    # Verify unmodified stock TVB model (or NeuralODE) before WASM lookup
    import tvb.simulator.models as tvb_models

    neural_ode_cls = getattr(tvb_models, "NeuralODE", None)
    if neural_ode_cls is not None and cls is neural_ode_cls and "dfun" not in vars(model):
        return _from_neural_ode_model(
            model,
            coupling=coupling,
            local_coupling=local_coupling,
            display=display,
            visible_parameters=visible_parameters,
            dt=dt,
            t_max=t_max,
        )

    stock_cls = getattr(tvb_models, cls_name, None)
    if (
        stock_cls is None
        or cls is not stock_cls
        or cls_name not in TVB_MODEL_TABLE
        or "dfun" in vars(model)
    ):
        raise ValueError(
            f"{cls_name!r} is not one of the 30 compiled stock TVB models or NeuralODE "
            f"supported by from_tvb_model(). For custom ODE systems, use "
            f"ModelSpec.from_strings(...) or phase_plane(equations, state_vars, params)."
        )

    # Ensure the TVB model is configured and derived parameters are up to date
    needs_cfg = (
        getattr(model, "state_variable_mask", None) is None
        or getattr(model, "observe", None) is None
        or (getattr(model, "cvar", None) is not None and getattr(model, "stvar", None) is None)
    )
    if needs_cfg and hasattr(model, "configure"):
        model.configure()
    elif hasattr(model, "update_derived_parameters"):
        model.update_derived_parameters()

    # Query authoritative compiled model metadata from _cpp.bifurcation when available
    mi: dict[str, Any] | None = None
    try:
        from tvb.simulator.bifurcation._ext import HAS_CPP, bif_ext

        if HAS_CPP:
            mi = bif_ext.model_info(cls_name)
    except Exception:
        mi = None

    if mi is None:
        mi = _pure_python_tvb_model_info(model)

    model_id = int(mi["id"])
    base_svar_names = [str(s) for s in mi["svar_names"]]
    n_modes = int(mi.get("n_modes") or getattr(model, "number_of_modes", 1) or 1)
    n_cvar = int(mi.get("n_cvar") or 1)
    n_lc = int(mi.get("n_lc_channels") or 0)

    # Flatten (svar, mode) names for multi-mode models (e.g. ReducedSet*)
    if n_modes == 1:
        flat_svar_names = list(base_svar_names)
        svar_base_map = {s: s for s in base_svar_names}
    else:
        flat_svar_names = [f"{s}[{m}]" for s in base_svar_names for m in range(n_modes)]
        svar_base_map = {
            f"{s}[{m}]": s for s in base_svar_names for m in range(n_modes)
        }

    svr = getattr(model, "state_variable_range", None) or {}
    svb = getattr(model, "state_variable_boundaries", None) or {}

    bounds: dict[str, tuple[float | None, float | None]] = {}
    state_vars: dict[str, tuple[float, tuple[float, float]]] = {}
    for flat_name in flat_svar_names:
        base_name = svar_base_map[flat_name]
        b_pair: tuple[float | None, float | None] | None = None
        if base_name in svb and svb[base_name] is not None:
            raw_b = svb[base_name]
            blo = _clean_bound_value(raw_b[0])
            bhi = _clean_bound_value(raw_b[1])
            if blo is not None or bhi is not None:
                b_pair = (blo, bhi)
                bounds[flat_name] = b_pair

        raw_r = svr.get(base_name, (-1.0, 1.0))
        default, lo, hi = _expand_degenerate_range(raw_r[0], raw_r[1], bound=b_pair)
        state_vars[flat_name] = (default, (lo, hi))

    # Parameters in exact C++/WASM ModelRegistry order (+ Codim3 great-arc extras)
    parm_names_list = [str(p) for p in mi["parm_names"]]
    extra_arcs = list(_CODIM3_ARC_PARAMS.get(cls_name, ()))
    all_parm_names = parm_names_list + extra_arcs

    parameters: dict[str, tuple[float, tuple[float, float], float]] = {}
    param_docs: dict[str, str] = {}
    for pname in all_parm_names:
        val, is_bool = _pack_scalar_model_param(model, pname)
        lo, hi, step, doc = _extract_param_range(cls, pname, val, is_bool=is_bool)
        parameters[pname] = (val, (lo, hi), step)
        param_docs[pname] = doc

    # Resolve display axes (default to first two variables or first variable if 1D)
    resolved_display: list[str] | None = None
    if display is not None:
        resolved_display = [str(d) for d in display]
    else:
        resolved_display = (
            [flat_svar_names[0]] if len(flat_svar_names) == 1 else flat_svar_names[:2]
        )

    coupling_vec = _pack_coupling_list(coupling, n_cvar, n_modes, "coupling")
    local_coupling_vec = (
        _pack_coupling_list(local_coupling, max(1, n_lc), n_modes, "local_coupling")
        if local_coupling is not None
        else None
    )

    return ModelSpec(
        equations={},
        state_vars=state_vars,
        parameters=parameters,
        display=resolved_display,
        bounds=bounds,
        name=cls_name,
        tvb_model_id=model_id,
        tvb_model_name=cls_name,
        param_order=all_parm_names,
        param_docs=param_docs,
        coupling=coupling_vec,
        local_coupling=local_coupling_vec,
        n_modes=n_modes,
        visible_parameters=visible_parameters,
        dt=dt,
        t_max=t_max,
    )


def _from_neural_ode_model(
    model: Any,
    *,
    coupling: Any = None,
    local_coupling: Any = None,
    display: Sequence[str] | None = None,
    visible_parameters: Sequence[str] | None = None,
    dt: float | None = None,
    t_max: float | None = None,
) -> ModelSpec:
    """Introspect a :class:`tvb.simulator.models.NeuralODE` into a WASM :class:`ModelSpec`."""
    if getattr(model, "state_variable_mask", None) is None and hasattr(model, "configure"):
        model.configure()

    base_svar_names = [str(s) for s in model.state_variables]
    n_modes = int(getattr(model, "number_of_modes", 1) or 1)
    n_cvar = int(model.n_cvar)
    n_lc = int(model.n_lc_channels)

    if n_modes == 1:
        flat_svar_names = list(base_svar_names)
        svar_base_map = {s: s for s in base_svar_names}
    else:
        flat_svar_names = [f"{s}[{m}]" for s in base_svar_names for m in range(n_modes)]
        svar_base_map = {
            f"{s}[{m}]": s for s in base_svar_names for m in range(n_modes)
        }

    svr = getattr(model, "state_variable_range", None) or {}
    svb = getattr(model, "state_variable_boundaries", None) or {}

    bounds: dict[str, tuple[float | None, float | None]] = {}
    state_vars: dict[str, tuple[float, tuple[float, float]]] = {}
    for flat_name in flat_svar_names:
        base_name = svar_base_map[flat_name]
        b_pair: tuple[float | None, float | None] | None = None
        if base_name in svb and svb[base_name] is not None:
            raw_b = svb[base_name]
            blo = _clean_bound_value(raw_b[0])
            bhi = _clean_bound_value(raw_b[1])
            if blo is not None or bhi is not None:
                b_pair = (blo, bhi)
                bounds[flat_name] = b_pair

        raw_r = svr.get(base_name, (-1.0, 1.0))
        default, lo, hi = _expand_degenerate_range(raw_r[0], raw_r[1], bound=b_pair)
        state_vars[flat_name] = (default, (lo, hi))

    all_parm_names = [str(p) for p in model.param_names]
    parameters: dict[str, tuple[float, tuple[float, float], float]] = {}
    param_docs: dict[str, str] = {}
    for pname in all_parm_names:
        raw_val = np.asarray(model.get_param(pname), dtype=np.float64).ravel()
        if raw_val.size != 1:
            raise ValueError(
                f"NeuralODE.{pname}: single-node phase-plane analysis requires scalar "
                f"parameters (size 1), got shape {np.asarray(model.get_param(pname)).shape}."
            )
        val = float(raw_val[0])
        span = max(abs(val) * 2.0, 2.0)
        lo, hi = val - span, val + span
        step = (hi - lo) / 200.0
        parameters[pname] = (val, (lo, hi), step)
        param_docs[pname] = f"NeuralODE conditioning parameter {pname}"

    if display is not None:
        resolved_display = [str(d) for d in display]
    else:
        resolved_display = (
            [flat_svar_names[0]] if len(flat_svar_names) == 1 else flat_svar_names[:2]
        )

    if n_cvar == 0:
        if coupling is not None and np.asarray(coupling).size > 0:
            raise ValueError("coupling cannot be non-empty when NeuralODE has n_cvar=0.")
        coupling_vec: list[float] | None = None
    else:
        coupling_vec = _pack_coupling_list(coupling, n_cvar, n_modes, "coupling")

    if local_coupling is None:
        local_coupling_vec = None
    elif n_lc == 0:
        arr_lc = np.asarray(local_coupling, dtype=np.float64).ravel()
        if arr_lc.size > 0 and (
            not np.all(np.isfinite(arr_lc)) or np.any(np.abs(arr_lc) > 0)
        ):
            raise ValueError(
                "local_coupling cannot be non-zero when NeuralODE has n_lc_channels=0."
            )
        local_coupling_vec = None
    else:
        local_coupling_vec = _pack_coupling_list(local_coupling, n_lc, n_modes, "local_coupling")

    neural_ode_payload: dict[str, Any] = {
        "n_svar": int(model._nvar),
        "n_cvar": n_cvar,
        "n_lc": n_lc,
        "n_parm": int(model.n_parm),
        "n_modes": n_modes,
        "hidden_dims": [int(h) for h in model.hidden_dims],
        "activation": str(model.activation),
        "leaky_slope": float(model.leaky_slope),
        "weights": [float(w) for w in np.asarray(model.weights, dtype=np.float32).ravel()],
        "parm_names": all_parm_names,
    }
    if model.in_mean is not None and model.in_inv_std is not None:
        neural_ode_payload["in_mean"] = [float(x) for x in model.in_mean.ravel()]
        neural_ode_payload["in_inv_std"] = [float(x) for x in model.in_inv_std.ravel()]
    if model.out_scale is not None and model.out_bias is not None:
        neural_ode_payload["out_scale"] = [float(x) for x in model.out_scale.ravel()]
        neural_ode_payload["out_bias"] = [float(x) for x in model.out_bias.ravel()]

    return ModelSpec(
        equations={},
        state_vars=state_vars,
        parameters=parameters,
        display=resolved_display,
        bounds=bounds,
        name="NeuralODE",
        tvb_model_id=13,
        tvb_model_name="NeuralODE",
        param_order=all_parm_names,
        param_docs=param_docs,
        coupling=coupling_vec,
        local_coupling=local_coupling_vec,
        n_modes=n_modes,
        visible_parameters=visible_parameters,
        dt=dt,
        t_max=t_max,
        neural_ode=neural_ode_payload,
    )


__all__ = [
    "ModelSpec",
    "from_tvb_model",
    "parse_and_validate_expr",
    "ast_expr_to_js",
]
