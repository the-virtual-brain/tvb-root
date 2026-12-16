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

"""Opt-in PyRates exporter for TVB neural mass models and coupled networks.

Exports a standalone TVB :class:`~tvb.simulator.models.base.Model`,
:class:`~tvb.simulator.mosaic.Subnetwork`, :class:`~tvb.simulator.mosaic.NetworkSet`,
:class:`~tvb.simulator.mosaic.Simulator`, or classic
:class:`~tvb.simulator.simulator.Simulator` to PyRates YAML templates, standalone
PyRates Python scripts, and (when ``pyrates`` is installed) live
``OperatorTemplate`` / ``NodeTemplate`` / ``CircuitTemplate`` objects.

Template generation (``.yaml`` and ``.python``) has **zero** runtime dependency
on ``pyrates``; ``pyrates`` is imported lazily only when calling
:meth:`PyRatesExport.to_node`, :meth:`PyRatesExport.to_circuit`, or
:meth:`PyRatesExport.run`.

Notes
-----
- PyRates initializes delay history buffers for ``t < 0`` to ``0.0`` (whereas TVB
  pads constant prehistory from ``initial_conditions``).
- Multi-mode models (``number_of_modes > 1``), imperative Python-only models
  without ``state_variable_dfuns`` (e.g. ``CerebellarMF``, ``EpileptorCodim3``),
  dynamic ``PreSigmoidal(dynamic=True)``, and surface ``local_coupling`` are
  refused explicitly with :class:`NotImplementedError`.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import importlib.util
import keyword
import math
import operator
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from ._codegen_shared import (
    MODEL_SHORT_TAGS,
    camel_to_snake,
    derive_model_stem,
    inline_dfun_helpers,
    render_markdown_code_preview,
)
from .lowering import lower_model_for_codegen


# ===========================================================================
# PyRates reserved identifiers (mirrors pyrates.frontend.template.operator)
# ===========================================================================

_PYRATES_DISALLOWED_NAMES = frozenset({
    # PyRates internal slots
    "y", "dy", "source_idx", "target_idx", "t",
    # SymPy constants / singletons
    "pi", "I", "E", "S", "Q", "O", "N", "oo", "zoo", "nan",
    # SymPy function classes colliding with scientific parameter names
    "beta", "gamma", "Beta", "Gamma",
    # Common math function names
    "exp", "log", "sin", "cos", "tan", "cot", "sec", "csc",
    "sinh", "cosh", "tanh", "sqrt", "abs", "absv", "sign", "round",
})

_PYRATES_DISALLOWED_PARTS = ("_buffer", "_delays", "_maxdelay", "_idx", "_hist")

_PYRATES_DIRECT_FUNCS = frozenset({
    "exp", "log", "sin", "cos", "tan", "sinh", "cosh", "tanh",
    "arcsin", "arccos", "arctan", "sign", "round", "absv",
})

_INPUT_ZERO = "input(0.0)"
_INDENT_CLOSE_PAREN = "    )"

_MATH_CONSTS: Dict[str, float] = {"pi": math.pi, "e": math.e}

_UNARY_CONST_OPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: lambda v: float(not bool(v)),
}

_BIN_CONST_OPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_CMP_CONST_OPS: Dict[type, Callable[[float, float], bool]] = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}

_BIN_PYRATES_OPS: Dict[type, str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.Pow: "**",
}

_UNARY_PYRATES_FMT: Dict[type, str] = {
    ast.UAdd: "(+{})",
    ast.USub: "(-({}))",
}

_CALL_UNARY_FMT: Dict[str, Callable[[str], str]] = {
    "abs": lambda a: f"absv({a})",
    "fabs": lambda a: f"absv({a})",
    "sqrt": lambda a: f"(({a}) ** 0.5)",
    "square": lambda a: f"(({a}) ** 2.0)",
    "cbrt": lambda a: f"(sign({a}) * (absv({a}) ** (1.0 / 3.0)))",
    "expm1": lambda a: f"(exp({a}) - 1.0)",
    "log1p": lambda a: f"log(1.0 + ({a}))",
}

_CALL_BINARY_FMT: Dict[str, Callable[[str, str], str]] = {
    "power": lambda a, b: f"(({a}) ** ({b}))",
    "maximum": lambda a, b: f"(0.5 * (({a}) + ({b}) + absv(({a}) - ({b}))))",
    "max": lambda a, b: f"(0.5 * (({a}) + ({b}) + absv(({a}) - ({b}))))",
    "minimum": lambda a, b: f"(0.5 * (({a}) + ({b}) - absv(({a}) - ({b}))))",
    "min": lambda a, b: f"(0.5 * (({a}) + ({b}) - absv(({a}) - ({b}))))",
}


def has_pyrates() -> bool:
    """Return ``True`` if the optional ``pyrates`` package is importable."""
    return importlib.util.find_spec("pyrates") is not None


def _require_pyrates() -> Any:
    try:
        import pyrates
    except ImportError as exc:
        raise ImportError(
            "PyRates live execution requires the optional 'pyrates' package "
            "(install with `pip install pyrates`). Generating .yaml/.py templates "
            "works without pyrates installed."
        ) from exc
    return pyrates


def _fmt_float(val: float) -> str:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite numeric value {val!r} cannot be exported to PyRates")
    if math.isclose(f, 0.0, abs_tol=0.0):
        return "0.0"
    return repr(f)


def _sanitize_ident(raw: str, prefix: str, used: Set[str]) -> str:
    """Map an arbitrary TVB identifier to a PyRates-safe variable name."""
    s = re.sub(r"\W", "_", str(raw), flags=re.ASCII)
    if not s or s[0].isdigit():
        s = f"{prefix}_{s}"
    for bad, rep in (
        ("_maxdelay", "_mdly"),
        ("_buffer", "_buf"),
        ("_delays", "_dly"),
        ("_idx", "_ix"),
        ("_hist", "_hs"),
    ):
        if bad in s:
            s = s.replace(bad, rep)
    if s in _PYRATES_DISALLOWED_NAMES or keyword.iskeyword(s) or s.startswith("__"):
        s = f"{prefix}_{s}"
    base = s
    k = 1
    while s in used or s in _PYRATES_DISALLOWED_NAMES or keyword.iskeyword(s):
        s = f"{base}_{k}"
        k += 1
    used.add(s)
    return s


# ===========================================================================
# Constant-expression folding & AST -> PyRates equation translator
# ===========================================================================

def _eval_const_attr(node: ast.Attribute) -> Tuple[bool, float]:
    if isinstance(node.value, ast.Name) and node.value.id in ("np", "math"):
        val = _MATH_CONSTS.get(node.attr)
        if val is not None:
            return True, val
    return False, 0.0


def _eval_const_unary(node: ast.UnaryOp, env: Mapping[str, float]) -> Tuple[bool, float]:
    ok, v = _eval_const_expr(node.operand, env)
    fn = _UNARY_CONST_OPS.get(type(node.op))
    if not ok or fn is None:
        return False, 0.0
    return True, fn(v)


def _eval_const_binop(node: ast.BinOp, env: Mapping[str, float]) -> Tuple[bool, float]:
    ok_l, vl = _eval_const_expr(node.left, env)
    ok_r, vr = _eval_const_expr(node.right, env)
    fn = _BIN_CONST_OPS.get(type(node.op))
    if not (ok_l and ok_r) or fn is None:
        return False, 0.0
    return True, fn(vl, vr)


def _eval_const_compare(node: ast.Compare, env: Mapping[str, float]) -> Tuple[bool, float]:
    if len(node.ops) != 1 or len(node.comparators) != 1:
        return False, 0.0
    ok_l, vl = _eval_const_expr(node.left, env)
    ok_r, vr = _eval_const_expr(node.comparators[0], env)
    fn = _CMP_CONST_OPS.get(type(node.ops[0]))
    if not (ok_l and ok_r) or fn is None:
        return False, 0.0
    return True, float(fn(vl, vr))


def _eval_const_boolop(node: ast.BoolOp, env: Mapping[str, float]) -> Tuple[bool, float]:
    vals: List[bool] = []
    for vnode in node.values:
        ok, v = _eval_const_expr(vnode, env)
        if not ok:
            return False, 0.0
        vals.append(bool(v))
    if isinstance(node.op, ast.And):
        return True, float(all(vals))
    if isinstance(node.op, ast.Or):
        return True, float(any(vals))
    return False, 0.0


def _eval_const_name(node: ast.Name, env: Mapping[str, float]) -> Tuple[bool, float]:
    if node.id in env:
        return True, float(env[node.id])
    if node.id == "pi":
        return True, math.pi
    return False, 0.0


def _eval_const_expr(node: ast.AST, env: Mapping[str, float]) -> Tuple[bool, float]:
    """Evaluate *node* if it depends strictly on numeric constants and *env*."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return True, float(node.value)
        return False, 0.0
    if isinstance(node, ast.Name):
        return _eval_const_name(node, env)
    if isinstance(node, ast.Attribute):
        return _eval_const_attr(node)
    if isinstance(node, ast.UnaryOp):
        return _eval_const_unary(node, env)
    if isinstance(node, ast.BinOp):
        return _eval_const_binop(node, env)
    if isinstance(node, ast.Compare):
        return _eval_const_compare(node, env)
    if isinstance(node, ast.BoolOp):
        return _eval_const_boolop(node, env)
    return False, 0.0


def _const_to_pyrates(node: ast.Constant) -> str:
    if isinstance(node.value, bool):
        return "1.0" if node.value else "0.0"
    if isinstance(node.value, (int, float)):
        return _fmt_float(float(node.value))
    raise NotImplementedError(f"Unsupported literal {node.value!r} in PyRates equation")


def _name_to_pyrates(node: ast.Name, rename: Mapping[str, str]) -> str:
    if node.id in rename:
        return rename[node.id]
    if node.id == "pi":
        return _fmt_float(math.pi)
    return node.id


def _attr_to_pyrates(node: ast.Attribute) -> str:
    if isinstance(node.value, ast.Name) and node.value.id in ("np", "math"):
        val = _MATH_CONSTS.get(node.attr)
        if val is not None:
            return _fmt_float(val)
    raise NotImplementedError(
        f"Unsupported attribute access {ast.unparse(node)!r} in PyRates equation"
    )


def _unary_to_pyrates(
    node: ast.UnaryOp,
    rename: Mapping[str, str],
    const_env: Mapping[str, float],
) -> str:
    val = _node_to_pyrates(node.operand, rename, const_env)
    fmt = _UNARY_PYRATES_FMT.get(type(node.op))
    if fmt is None:
        raise NotImplementedError(f"Unsupported unary op {type(node.op).__name__} in PyRates equation")
    return fmt.format(val)


def _binop_to_pyrates(
    node: ast.BinOp,
    rename: Mapping[str, str],
    const_env: Mapping[str, float],
) -> str:
    lhs = _node_to_pyrates(node.left, rename, const_env)
    rhs = _node_to_pyrates(node.right, rename, const_env)
    sym = _BIN_PYRATES_OPS.get(type(node.op))
    if sym is None:
        raise NotImplementedError(f"Unsupported binary op {type(node.op).__name__} in PyRates equation")
    return f"({lhs} {sym} {rhs})"


def _extract_call_fname(node: ast.Call) -> Optional[str]:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in ("np", "math"):
        return fn.attr
    return None


def _format_call_to_pyrates(fname: str, args: List[str]) -> Optional[str]:
    if fname in _PYRATES_DIRECT_FUNCS:
        return f"{fname}({', '.join(args)})"
    unary_fn = _CALL_UNARY_FMT.get(fname)
    if unary_fn is not None:
        return unary_fn(args[0])
    binary_fn = _CALL_BINARY_FMT.get(fname)
    if binary_fn is not None and len(args) == 2:
        return binary_fn(args[0], args[1])
    if fname == "clip" and len(args) == 3:
        lo_clamped = f"(0.5 * (({args[0]}) + ({args[1]}) + absv(({args[0]}) - ({args[1]}))))"
        return f"(0.5 * ({lo_clamped} + ({args[2]}) - absv({lo_clamped} - ({args[2]}))))"
    if fname == "heaviside" and len(args) >= 1:
        return f"(0.5 * (1.0 + sign({args[0]})))"
    if fname == "real" and len(args) == 1:
        return args[0]
    return None


def _call_to_pyrates(
    node: ast.Call,
    rename: Mapping[str, str],
    const_env: Mapping[str, float],
) -> str:
    fname = _extract_call_fname(node)
    if fname is None or node.keywords:
        raise NotImplementedError(
            f"Unsupported call {ast.unparse(node)!r} in PyRates equation"
        )
    if fname == "where":
        if len(node.args) != 3:
            raise NotImplementedError(f"where() requires 3 arguments, got {len(node.args)}")
        return _cond_to_pyrates(node.args[0], node.args[1], node.args[2], rename, const_env)
    args = [_node_to_pyrates(a, rename, const_env) for a in node.args]
    rendered = _format_call_to_pyrates(fname, args)
    if rendered is None:
        raise NotImplementedError(f"Unsupported math function {fname!r} in PyRates equation")
    return rendered


def _node_to_pyrates(
    node: ast.AST,
    rename: Mapping[str, str],
    const_env: Mapping[str, float],
) -> str:
    """Convert a Python arithmetic AST node to a PyRates equation expression."""
    if isinstance(node, ast.Expression):
        return _node_to_pyrates(node.body, rename, const_env)
    if isinstance(node, ast.Constant):
        return _const_to_pyrates(node)
    if isinstance(node, ast.Name):
        return _name_to_pyrates(node, rename)
    if isinstance(node, ast.Attribute):
        return _attr_to_pyrates(node)
    if isinstance(node, ast.UnaryOp):
        return _unary_to_pyrates(node, rename, const_env)
    if isinstance(node, ast.BinOp):
        return _binop_to_pyrates(node, rename, const_env)
    if isinstance(node, ast.IfExp):
        return _cond_to_pyrates(node.test, node.body, node.orelse, rename, const_env)
    if isinstance(node, ast.Compare):
        return _compare_indicator(node, rename, const_env)
    if isinstance(node, ast.Call):
        return _call_to_pyrates(node, rename, const_env)
    raise NotImplementedError(
        f"Unsupported syntax {type(node).__name__} ({ast.unparse(node)!r}) in PyRates equation"
    )


def _compare_indicator(
    cond: ast.AST,
    rename: Mapping[str, str],
    const_env: Mapping[str, float],
) -> str:
    """Translate a comparison AST into a smooth/piecewise 0/1 PyRates indicator via ``sign()``."""
    if isinstance(cond, ast.Compare) and len(cond.ops) == 1 and len(cond.comparators) == 1:
        lhs = _node_to_pyrates(cond.left, rename, const_env)
        rhs = _node_to_pyrates(cond.comparators[0], rename, const_env)
        op = cond.ops[0]
        if isinstance(op, (ast.Lt, ast.LtE)):
            return f"(0.5 * (1.0 + sign(({rhs}) - ({lhs}))))"
        if isinstance(op, (ast.Gt, ast.GtE)):
            return f"(0.5 * (1.0 + sign(({lhs}) - ({rhs}))))"
    if isinstance(cond, ast.BoolOp):
        parts = [_compare_indicator(v, rename, const_env) for v in cond.values]
        if isinstance(cond.op, ast.And):
            return "(" + " * ".join(parts) + ")"
        if isinstance(cond.op, ast.Or):
            inv = " * ".join(f"(1.0 - {p})" for p in parts)
            return f"(1.0 - ({inv}))"
    raise NotImplementedError(
        f"Unsupported state-dependent condition {ast.unparse(cond)!r} in PyRates equation"
    )


def _cond_to_pyrates(
    cond: ast.AST,
    true_branch: ast.AST,
    false_branch: ast.AST,
    rename: Mapping[str, str],
    const_env: Mapping[str, float],
) -> str:
    ok, val = _eval_const_expr(cond, const_env)
    if ok:
        chosen = true_branch if bool(val) else false_branch
        return _node_to_pyrates(chosen, rename, const_env)
    h = _compare_indicator(cond, rename, const_env)
    a = _node_to_pyrates(true_branch, rename, const_env)
    b = _node_to_pyrates(false_branch, rename, const_env)
    return f"(({h}) * ({a}) + (1.0 - ({h})) * ({b}))"


def _py_expr_to_pyrates(
    expr_src: str,
    rename: Mapping[str, str],
    const_env: Mapping[str, float],
) -> str:
    tree = ast.parse(expr_src, mode="eval")
    return _node_to_pyrates(tree, rename, const_env)


def _free_names_in_expr(expr_src: str) -> Set[str]:
    tree = ast.parse(expr_src.strip(), mode="eval")
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            names.add(node.id)
    return names


# ===========================================================================
# Minimal deterministic YAML emitter (zero external dependency)
# ===========================================================================

def _yaml_scalar(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return _fmt_float(float(val))
    s = str(val)
    # Quote strings containing YAML special syntax or leading/trailing spaces
    if (
        not s
        or s[0] in " -?:,[]{}#&*!|>'\"%@`"
        or s[-1] == " "
        or any(ch in s for ch in (":", "#", "\n", "'", '"', "[", "]", "{", "}", ","))
        or s.lower() in ("true", "false", "null", "yes", "no", "on", "off")
    ):
        escaped = s.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return s


def _dump_yaml_entry(key_s: str, val: Any, indent: int) -> List[str]:
    pad = " " * indent
    if isinstance(val, dict):
        if not val:
            return [f"{pad}{key_s}: {{}}"]
        return [f"{pad}{key_s}:", *_dump_yaml_lines(val, indent + 2)]
    if isinstance(val, list):
        if not val:
            return [f"{pad}{key_s}: []"]
        return [f"{pad}{key_s}:", *_dump_yaml_lines(val, indent + 2)]
    return [f"{pad}{key_s}: {_yaml_scalar(val)}"]


def _dump_yaml_list(items: list, indent: int) -> List[str]:
    pad = " " * indent
    lines: List[str] = []
    for item in items:
        if isinstance(item, list):
            # Compact inline flow syntax for PyRates edge tuples
            inner = ", ".join(_yaml_inline(x) for x in item)
            lines.append(f"{pad}- [{inner}]")
        elif isinstance(item, dict):
            lines.append(f"{pad}- {_yaml_inline(item)}")
        else:
            lines.append(f"{pad}- {_yaml_scalar(item)}")
    return lines


def _dump_yaml_lines(obj: Any, indent: int = 0) -> List[str]:
    pad = " " * indent
    if isinstance(obj, dict):
        if not obj:
            return [f"{pad}{{}}"]
        lines: List[str] = []
        for k, v in obj.items():
            lines.extend(_dump_yaml_entry(_yaml_scalar(k), v, indent))
        return lines
    if isinstance(obj, list):
        return _dump_yaml_list(obj, indent)
    return [f"{pad}{_yaml_scalar(obj)}"]


def _yaml_inline(val: Any) -> str:
    if isinstance(val, dict):
        items = ", ".join(f"{_yaml_scalar(k)}: {_yaml_inline(v)}" for k, v in val.items())
        return "{" + items + "}"
    if isinstance(val, list):
        return "[" + ", ".join(_yaml_inline(x) for x in val) + "]"
    return _yaml_scalar(val)


def _dump_yaml(doc: Dict[str, Any]) -> str:
    return "\n".join(_dump_yaml_lines(doc, indent=0)) + "\n"


# ===========================================================================
# Model / NeuralODE / Coupling helpers for PyRates template construction
# ===========================================================================

def _node_param_value(arr: np.ndarray, node_idx: int) -> float:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 1:
        return float(a.ravel()[0])
    if a.ndim == 1 and node_idx < a.shape[0]:
        return float(a[node_idx])
    if a.ndim >= 2:
        flat = a.reshape(a.shape[0], -1)
        if node_idx < flat.shape[0]:
            return float(flat[node_idx, 0])
    return float(a.ravel()[node_idx % a.size])


@dataclass
class _NeuralOdeCtx:
    nn: Dict[str, Any]
    sv_safe: Sequence[str]
    used_names: Set[str]
    eqs: List[str] = field(default_factory=list)
    extra_vars: Dict[str, Any] = field(default_factory=dict)
    rhs_by_sv: Dict[str, str] = field(default_factory=dict)


def _neural_ode_activation(act: str, expr: str, slope: float) -> str:
    if act == "tanh":
        return f"tanh({expr})"
    if act == "silu":
        return f"(({expr}) / (1.0 + exp(-({expr}))))"
    if act == "softplus":
        return f"log(1.0 + exp({expr}))"
    if act == "leaky_relu":
        c1 = _fmt_float(0.5 * (1.0 + slope))
        c2 = _fmt_float(0.5 * (1.0 - slope))
        return f"({c1} * ({expr}) + {c2} * absv({expr}))"
    if act == "elu":
        return (
            f"((0.5 * (1.0 + sign({expr}))) * ({expr}) + "
            f"(0.5 * (1.0 - sign({expr}))) * (exp({expr}) - 1.0))"
        )
    raise NotImplementedError(f"Unsupported NeuralODE activation {act!r} for PyRates")


def _neural_ode_affine(weights_row: np.ndarray, bias_val: float, cur_vars: Sequence[str]) -> str:
    terms = [_fmt_float(bias_val)]
    for ii, cur_var in enumerate(cur_vars):
        w_val = float(weights_row[ii])
        if not math.isclose(w_val, 0.0, abs_tol=0.0):
            terms.append(f"{_fmt_float(w_val)} * {cur_var}")
    return " + ".join(terms)


def _neural_ode_normalize_inputs(ctx: _NeuralOdeCtx, raw_inputs: List[str]) -> List[str]:
    in_mean = ctx.nn["in_mean"]
    in_inv = ctx.nn["in_inv_std"]
    if in_mean is None or in_inv is None:
        return list(raw_inputs)
    cur_vars: List[str] = []
    for k, raw_in in enumerate(raw_inputs):
        zname = _sanitize_ident(f"zin_{k}", "h", ctx.used_names)
        ctx.eqs.append(
            f"{zname} = (({raw_in}) - {_fmt_float(in_mean[k])}) * {_fmt_float(in_inv[k])}"
        )
        ctx.extra_vars[zname] = "variable"
        cur_vars.append(zname)
    return cur_vars


def _neural_ode_layer_step(
    ctx: _NeuralOdeCtx,
    li: int,
    layer: Tuple[np.ndarray, np.ndarray],
    cur_vars: List[str],
) -> List[str]:
    weights, bias = layer
    is_last = li == len(ctx.nn["layers"]) - 1
    act = ctx.nn["activation"]
    slope = float(ctx.nn["leaky_slope"])
    out_scale = ctx.nn["out_scale"]
    out_bias = ctx.nn["out_bias"]
    next_vars: List[str] = []
    for oi in range(weights.shape[0]):
        affine = _neural_ode_affine(weights[oi], bias[oi], cur_vars)
        if not is_last:
            hname = _sanitize_ident(f"h{li}_{oi}", "h", ctx.used_names)
            ctx.eqs.append(f"{hname} = {_neural_ode_activation(act, affine, slope)}")
            ctx.extra_vars[hname] = "variable"
            next_vars.append(hname)
        else:
            out_expr = affine
            if out_scale is not None and out_bias is not None:
                out_expr = (
                    f"({out_expr}) * {_fmt_float(out_scale[oi])} + "
                    f"{_fmt_float(out_bias[oi])}"
                )
            ctx.rhs_by_sv[ctx.sv_safe[oi]] = out_expr
    return next_vars


def _neural_ode_equations(
    nn: Dict[str, Any],
    node_idx: int,
    sv_safe: Sequence[str],
    ct_safe: Sequence[str],
    used_names: Set[str],
) -> Tuple[List[str], Dict[str, Any], Dict[str, str]]:
    """Expand a trained ``NeuralODE`` MLP into explicit scalar PyRates equations."""
    ctx = _NeuralOdeCtx(nn=nn, sv_safe=sv_safe, used_names=used_names)

    raw_inputs: List[str] = list(sv_safe)
    for ci in range(int(nn["n_cvar"])):
        raw_inputs.append(ct_safe[ci])
    for pi_k, pname in enumerate(nn["param_names"]):
        pv_name = _sanitize_ident(pname, "p", used_names)
        ctx.extra_vars[pv_name] = float(nn["params"][pi_k, node_idx])
        raw_inputs.append(pv_name)

    cur_vars = _neural_ode_normalize_inputs(ctx, raw_inputs)
    for li, layer in enumerate(nn["layers"]):
        cur_vars = _neural_ode_layer_step(ctx, li, layer, cur_vars)

    return ctx.eqs, ctx.extra_vars, ctx.rhs_by_sv


def _post_coupling_expr(cfun: Dict[str, Any], s_expr: str) -> str:
    k, p = cfun["kind"], cfun["params"]
    if k == "Identity":
        return s_expr
    if k == "Linear":
        res = f"({_fmt_float(p['a'])} * ({s_expr}))"
        if not math.isclose(p["b"], 0.0, abs_tol=0.0):
            res = f"({res} + {_fmt_float(p['b'])})"
        return res
    if k == "Scaling":
        return f"({_fmt_float(p['a'])} * ({s_expr}))"
    if k == "Sigmoidal":
        return (
            f"({_fmt_float(p['cmin'])} + {_fmt_float(p['cmax'] - p['cmin'])} / "
            f"(1.0 + exp(-({_fmt_float(p['a'])}) * (({s_expr}) - {_fmt_float(p['midpoint'])}) / "
            f"{_fmt_float(p['sigma'])})))"
        )
    if k == "Difference":
        return f"({_fmt_float(p['a'])} * ({s_expr}))"
    if k == "Kuramoto":
        return f"({_fmt_float(p['a'] * p['inv_N'])} * ({s_expr}))"
    if k == "SigmoidalJansenRit":
        return f"({_fmt_float(p['a'])} * ({s_expr}))"
    if k in ("HyperbolicTangent", "SigmoidalJansenRitLegacy", "PreSigmoidalStatic"):
        return s_expr
    raise NotImplementedError(f"Unsupported coupling {k!r} for PyRates export")


def _pre_coupling_expr(
    cfun: Dict[str, Any],
    in_vars: Sequence[str],
    xi_var: Optional[str],
) -> str:
    k, p = cfun["kind"], cfun["params"]
    if k == "Kuramoto":
        arg = f"({in_vars[0]} - {xi_var})" if xi_var else in_vars[0]
        return f"sin({arg})"
    if k == "HyperbolicTangent":
        return (
            f"({_fmt_float(p['a'])} * (1.0 + tanh(({_fmt_float(p['b'])} * {in_vars[0]} - "
            f"{_fmt_float(p['midpoint'])}) / {_fmt_float(p['sigma'])})))"
        )
    if k == "SigmoidalJansenRit":
        return (
            f"({_fmt_float(p['cmin'])} + {_fmt_float(p['cmax'] - p['cmin'])} / "
            f"(1.0 + exp({_fmt_float(p['r'])} * ({_fmt_float(p['midpoint'])} - "
            f"({in_vars[0]} - {in_vars[1]})))))"
        )
    if k == "SigmoidalJansenRitLegacy":
        return (
            f"({_fmt_float(p['a'] * 2.0 * p['e0'])} / "
            f"(1.0 + exp({_fmt_float(p['r'])} * ({_fmt_float(p['v0'])} - {in_vars[0]}))))"
        )
    if k == "PreSigmoidalStatic":
        return (
            f"({_fmt_float(p['H'])} * ({_fmt_float(p['Q'])} + "
            f"tanh({_fmt_float(p['G'])} * ({_fmt_float(p['P'])} * {in_vars[0]} - "
            f"{_fmt_float(p['theta'])}))))"
        )
    raise NotImplementedError(f"Unsupported nonlinear pre-coupling {k!r} for PyRates export")


# ===========================================================================
# PyRatesExport (str subclass holding YAML + Python + live PyRates helpers)
# ===========================================================================

@dataclass
class _PyRatesMeta:
    circuit_name: str
    node_names: List[str]
    state_variables: Dict[str, List[str]]
    output_map: Dict[str, str]
    has_delays: bool
    dt: float
    simulation_length: float
    any_multirate: bool
    subnet_meta: List[Dict[str, Any]]
    stim_specs: List[Dict[str, Any]]
    node_template_name: Optional[str]


def _write_export_file(target: Path, content: str, *, overwrite: bool) -> Path:
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target} already exists (pass overwrite=True to replace)")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def _extract_run_outputs(
    df: Any,
    n_t: int,
    subnet_meta: Sequence[Dict[str, Any]],
    *,
    as_dict: bool,
) -> Union[np.ndarray, Dict[str, np.ndarray]]:
    per_subnet: Dict[str, np.ndarray] = {}
    for sm in subnet_meta:
        n_sv = len(sm["svars"])
        n_n = sm["n_nodes"]
        arr = np.empty((n_t, n_sv, n_n, 1), dtype=np.float64)
        for ni in range(n_n):
            for svi in range(n_sv):
                col_key = sm["out_keys"][ni][svi]
                arr[:, svi, ni, 0] = np.asarray(df[col_key].to_numpy(), dtype=np.float64)
        per_subnet[sm["name"]] = arr

    same_svar_count = len({len(sm["svars"]) for sm in subnet_meta}) == 1
    if as_dict or not same_svar_count:
        return per_subnet
    if len(subnet_meta) == 1:
        return per_subnet[subnet_meta[0]["name"]]
    return np.concatenate([per_subnet[sm["name"]] for sm in subnet_meta], axis=2)


class PyRatesExport(str):
    """Exported PyRates YAML template (``str`` subclass) with Python script & runner helpers.

    Behaves everywhere as a ``str`` containing the PyRates YAML template, while exposing:

    - ``.yaml`` — YAML template string loadable via ``CircuitTemplate.from_yaml``
    - ``.python`` — standalone Python script constructing the ``CircuitTemplate``
    - ``.save(yaml_path=None, python_path=None)`` / ``.write(path=None)``
    - ``.to_node()`` — instantiate a live ``pyrates.NodeTemplate`` (single-node models)
    - ``.to_circuit()`` — instantiate a live ``pyrates.CircuitTemplate``
    - ``.build_inputs(simulation_time=None, step_size=None)`` — stimulus input arrays
    - ``.run(...)`` — run the circuit in PyRates and return ``(times, data)`` in TVB layout
    """

    yaml_doc: Dict[str, Any]
    python: str
    circuit_name: str
    node_names: List[str]
    state_variables: Dict[str, List[str]]
    output_map: Dict[str, str]
    has_delays: bool
    dt: float
    simulation_length: float
    any_multirate: bool
    path: Optional[Path]
    _subnet_meta: List[Dict[str, Any]]
    _stim_specs: List[Dict[str, Any]]
    _node_template_name: Optional[str]

    def __new__(
        cls,
        yaml_text: str,
        *,
        yaml_doc: Dict[str, Any],
        python_text: str,
        meta: _PyRatesMeta,
        path: Optional[Path] = None,
    ) -> "PyRatesExport":
        obj = super().__new__(cls, yaml_text)
        obj.yaml_doc = yaml_doc
        obj.python = python_text
        obj.circuit_name = meta.circuit_name
        obj.node_names = list(meta.node_names)
        obj.state_variables = {k: list(v) for k, v in meta.state_variables.items()}
        obj.output_map = dict(meta.output_map)
        obj.has_delays = bool(meta.has_delays)
        obj.dt = float(meta.dt)
        obj.simulation_length = float(meta.simulation_length)
        obj.any_multirate = bool(meta.any_multirate)
        obj._subnet_meta = meta.subnet_meta
        obj._stim_specs = meta.stim_specs
        obj._node_template_name = meta.node_template_name
        obj.path = path
        return obj

    @property
    def yaml(self) -> str:
        """YAML template string suitable for ``CircuitTemplate.from_yaml``."""
        return str(self)

    def save(
        self,
        yaml_path: Optional[Union[str, os.PathLike]] = None,
        python_path: Optional[Union[str, os.PathLike]] = None,
        *,
        overwrite: bool = True,
    ) -> Path:
        """Write the PyRates ``.yaml`` (and/or ``.py``) export to disk."""
        if yaml_path is None and python_path is None:
            target = _write_export_file(
                Path.cwd() / f"{self.circuit_name}.yaml",
                self.yaml,
                overwrite=overwrite,
            )
            self.path = target
            return target

        written: Optional[Path] = None
        if yaml_path is not None:
            yp = Path(yaml_path)
            content = self.python if (yp.suffix.lower() == ".py" and python_path is None) else self.yaml
            _write_export_file(yp, content, overwrite=overwrite)
            written = yp
            self.path = yp
        if python_path is not None:
            pp = _write_export_file(Path(python_path), self.python, overwrite=overwrite)
            if written is None:
                written = pp
                self.path = pp
        assert written is not None
        return written

    def write(
        self,
        path: Optional[Union[str, os.PathLike]] = None,
        *,
        overwrite: bool = True,
    ) -> Path:
        """Alias for :meth:`save`."""
        return self.save(yaml_path=path, overwrite=overwrite)

    def _repr_markdown_(self) -> str:
        delay_note = ", delayed" if self.has_delays else ""
        note = f", {len(self.node_names)} node(s){delay_note}"
        return render_markdown_code_preview(
            self.yaml,
            title=f"PyRates export (`{self.circuit_name}`)",
            lang="yaml",
            note=note,
            path=self.path,
            max_lines=80,
        )

    def _build_live_templates(self) -> Tuple[Dict[str, Any], Dict[str, Any], Any]:
        pyrates = _require_pyrates()
        operator_cls = pyrates.OperatorTemplate
        node_cls = pyrates.NodeTemplate
        circuit_cls = pyrates.CircuitTemplate

        op_objs: Dict[str, Any] = {}
        node_objs: Dict[str, Any] = {}
        circuit_obj = None

        for tname, spec in self.yaml_doc.items():
            base = spec["base"]
            if base == "OperatorTemplate":
                op_objs[tname] = operator_cls(
                    name=tname,
                    equations=list(spec["equations"]),
                    variables=dict(spec["variables"]),
                )
            elif base == "NodeTemplate":
                ops = [op_objs[o] for o in spec["operators"]]
                node_objs[tname] = node_cls(name=tname, operators=ops)
            elif base == "CircuitTemplate":
                nodes = {k: node_objs[v] for k, v in spec["nodes"].items()}
                edges = [tuple(e) for e in spec.get("edges", [])]
                circuit_obj = circuit_cls(
                    name=tname,
                    nodes=nodes,
                    edges=edges,
                )
        return op_objs, node_objs, circuit_obj

    def to_node(self) -> Any:
        """Instantiate a live PyRates ``NodeTemplate`` (single-node models only)."""
        if self._node_template_name is None or len(self.node_names) != 1:
            raise ValueError(
                f"to_node() requires a single-node export without split sub-nodes "
                f"(this export has {len(self.node_names)} node(s)); use to_circuit() instead."
            )
        _, node_objs, _ = self._build_live_templates()
        return node_objs[self._node_template_name]

    def to_circuit(self) -> Any:
        """Instantiate a live PyRates ``CircuitTemplate``."""
        _, _, circuit_obj = self._build_live_templates()
        return circuit_obj

    def build_inputs(
        self,
        simulation_time: Optional[float] = None,
        step_size: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        """Evaluate TVB temporal stimulus equations into PyRates ``inputs`` arrays."""
        if not self._stim_specs:
            return {}
        dt = float(self.dt if step_size is None else step_size)
        sim_time = float(self.simulation_length if simulation_time is None else simulation_time)
        n_steps = int(round(sim_time / dt))
        t = np.arange(n_steps, dtype=np.float64) * dt
        inputs: Dict[str, np.ndarray] = {}
        ns_math = {
            "np": np, "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
            "tanh": np.tanh, "sin": np.sin, "cos": np.cos, "pi": math.pi,
            "where": np.where, "abs": np.abs, "sign": np.sign,
        }
        for spec in self._stim_specs:
            env = dict(ns_math)
            env.update(spec["params"])
            env["t"] = t
            vals = np.broadcast_to(
                np.asarray(eval(spec["expr"], {"__builtins__": {}}, env), dtype=np.float64),
                (n_steps,),
            ).copy()
            for target_path, weight in spec["targets"]:
                inputs[target_path] = (weight * vals).reshape(n_steps)
        return inputs

    def run(
        self,
        simulation_time: Optional[float] = None,
        step_size: Optional[float] = None,
        sampling_step_size: Optional[float] = None,
        solver: Optional[str] = None,
        inputs: Optional[Dict[str, np.ndarray]] = None,
        *,
        as_dict: bool = False,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, Union[np.ndarray, Dict[str, np.ndarray]]]:
        """Run the exported circuit in PyRates and return ``(times, data)`` in TVB layout.

        When all subnetworks share the same number of state variables (and
        ``as_dict=False``), ``data`` has TVB's standard shape
        ``(n_times, n_svar, n_nodes, 1)`` (subnetworks concatenated in order).
        For heterogeneous multi-subnetwork circuits with differing state-variable
        counts (or when ``as_dict=True``), ``data`` is a dict
        ``{subnet_name: (n_times, n_svar_s, n_nodes_s, 1)}``.
        """
        if self.any_multirate:
            raise NotImplementedError(
                "PyRates single-rate run() does not support multi-dt networks; "
                "use .yaml / .to_circuit() directly if you want to integrate on a common step_size."
            )
        dt = float(self.dt if step_size is None else step_size)
        sim_time = float(self.simulation_length if simulation_time is None else simulation_time)
        samp = dt if sampling_step_size is None else float(sampling_step_size)
        if solver is None:
            solver = "euler" if self.has_delays else "scipy"
        if inputs is None and self._stim_specs:
            inputs = self.build_inputs(simulation_time=sim_time, step_size=dt)

        circuit = self.to_circuit()
        run_kwargs: Dict[str, Any] = {
            "simulation_time": sim_time,
            "step_size": dt,
            "sampling_step_size": samp,
            "solver": solver,
            "outputs": self.output_map,
            "vectorize": False,
            "in_place": False,
            "verbose": False,
        }
        if solver != "scipy":
            run_kwargs.setdefault("float_precision", "float64")
        if inputs:
            run_kwargs["inputs"] = inputs
        run_kwargs.update(kwargs)

        df = circuit.run(**run_kwargs)
        times = np.asarray(df.index.to_numpy(), dtype=np.float64)
        data = _extract_run_outputs(df, times.shape[0], self._subnet_meta, as_dict=as_dict)
        return times, data


# ===========================================================================
# Python script emitter for PyRatesExport.python
# ===========================================================================

def _emit_operator_py_lines(tname: str, spec: Dict[str, Any]) -> Tuple[str, List[str]]:
    var_id = f"op_{tname}"
    lines: List[str] = [
        f"    {var_id} = OperatorTemplate(",
        f"        name={tname!r},",
        "        equations=[",
    ]
    lines.extend(f"            {eq!r}," for eq in spec["equations"])
    lines.extend([
        "        ],",
        "        variables={",
    ])
    lines.extend(f"            {vk!r}: {vv!r}," for vk, vv in spec["variables"].items())
    lines.extend([
        "        },",
        _INDENT_CLOSE_PAREN,
    ])
    return var_id, lines


def _emit_circuit_py_lines(
    tname: str,
    spec: Dict[str, Any],
    node_vars: Mapping[str, str],
) -> List[str]:
    lines: List[str] = [
        "    return CircuitTemplate(",
        f"        name={tname!r},",
        "        nodes={",
    ]
    lines.extend(f"            {nk!r}: {node_vars[nv]}," for nk, nv in spec["nodes"].items())
    lines.append("        },")
    edges = spec.get("edges", [])
    if edges:
        lines.append("        edges=[")
        lines.extend(f"            {tuple(e)!r}," for e in edges)
        lines.append("        ],")
    lines.append(_INDENT_CLOSE_PAREN)
    return lines


def _emit_python_script(yaml_doc: Dict[str, Any], meta: _PyRatesMeta) -> str:
    lines: List[str] = [
        f'"""Standalone PyRates template exported from TVB ({meta.circuit_name})."""',
        "",
        "from pyrates import CircuitTemplate, NodeTemplate, OperatorTemplate",
        "",
        f"CIRCUIT_NAME = {meta.circuit_name!r}",
        f"DT = {_fmt_float(meta.dt)}",
        f"SIMULATION_TIME = {_fmt_float(meta.simulation_length)}",
        f"DEFAULT_SOLVER = {'euler' if meta.has_delays else 'scipy'!r}",
        f"OUTPUT_MAP = {meta.output_map!r}",
        "",
        "",
        "def build_circuit() -> CircuitTemplate:",
    ]

    op_vars: Dict[str, str] = {}
    node_vars: Dict[str, str] = {}
    for tname, spec in yaml_doc.items():
        base = spec["base"]
        if base == "OperatorTemplate":
            var_id, op_lines = _emit_operator_py_lines(tname, spec)
            op_vars[tname] = var_id
            lines.extend(op_lines)
        elif base == "NodeTemplate":
            var_id = f"node_{tname}"
            node_vars[tname] = var_id
            ops_list = ", ".join(op_vars[o] for o in spec["operators"])
            lines.append(f"    {var_id} = NodeTemplate(name={tname!r}, operators=[{ops_list}])")
        elif base == "CircuitTemplate":
            lines.extend(_emit_circuit_py_lines(tname, spec, node_vars))

    lines.extend([
        "",
        "",
        'if __name__ == "__main__":',
        "    circuit = build_circuit()",
        "    results = circuit.run(",
        "        simulation_time=SIMULATION_TIME,",
        "        step_size=DT,",
        "        sampling_step_size=DT,",
        "        solver=DEFAULT_SOLVER,",
        "        outputs=OUTPUT_MAP,",
        "        vectorize=False,",
        "        in_place=False,",
        _INDENT_CLOSE_PAREN,
        "    print(results.tail())",
        "",
    ])
    return "\n".join(lines)


# ===========================================================================
# Internal builder structures & decomposed helpers for to_pyrates(...)
# ===========================================================================

@dataclass
class _SubnetNames:
    sv_safe: List[str]
    ct_safe: List[str]
    pm_safe: Dict[str, str]
    const_safe: Dict[str, str]
    inter_safe: Dict[str, str]
    rename_base: Dict[str, str]
    used_base: Set[str]


@dataclass
class _NodeLayout:
    main_node: str
    main_op: str
    primary_sv: int
    extra_svs: List[int]
    svar_endpoint: Dict[int, Tuple[str, str, str]]
    sv_safe: List[str]
    ct_safe: List[str]
    pm_safe: Dict[str, str]
    const_safe: Dict[str, str]
    inter_safe: Dict[str, str]
    rename_base: Dict[str, str]
    used_base: Set[str]
    pending_edges: Tuple[str, List[Tuple[str, str, float, float]]] = ("", [])
    main_local_in_edges: Tuple[str, List[Tuple[int, str]]] = ("", [])
    partner_local_in_edges: List[Tuple[str, str, int, str]] = field(default_factory=list)


@dataclass
class _ExportBuilder:
    node_layout: Dict[Tuple[int, int], _NodeLayout]
    incoming_by_node: Dict[Tuple[int, int], Dict[int, List[Tuple[int, int, Dict[str, Any], Tuple[Any, ...]]]]]
    yaml_doc: Dict[str, Any] = field(default_factory=dict)
    circuit_nodes: Dict[str, str] = field(default_factory=dict)
    circuit_edges: List[List[Any]] = field(default_factory=list)
    output_map: Dict[str, str] = field(default_factory=dict)
    state_variables: Dict[str, List[str]] = field(default_factory=dict)
    subnet_meta: List[Dict[str, Any]] = field(default_factory=list)
    stim_specs: List[Dict[str, Any]] = field(default_factory=list)
    canonical_node_names: List[str] = field(default_factory=list)
    op_dedup: Dict[Tuple[Tuple[str, ...], Tuple[Tuple[str, Any], ...]], str] = field(default_factory=dict)
    node_dedup: Dict[Tuple[str, ...], str] = field(default_factory=dict)

    def _unique_template_name(self, preferred: str) -> str:
        name = preferred
        k = 1
        while name in self.yaml_doc:
            name = f"{preferred}_{k}"
            k += 1
        return name

    def register_op(self, preferred: str, eqs: List[str], variables: Dict[str, Any]) -> str:
        sig = (tuple(eqs), tuple((k, repr(v)) for k, v in variables.items()))
        if sig in self.op_dedup:
            return self.op_dedup[sig]
        op_name = self._unique_template_name(preferred)
        self.yaml_doc[op_name] = {
            "base": "OperatorTemplate",
            "equations": list(eqs),
            "variables": dict(variables),
        }
        self.op_dedup[sig] = op_name
        return op_name

    def register_node(self, preferred: str, ops: Sequence[str]) -> str:
        sig = tuple(ops)
        if sig in self.node_dedup:
            return self.node_dedup[sig]
        nt_name = self._unique_template_name(preferred)
        self.yaml_doc[nt_name] = {
            "base": "NodeTemplate",
            "operators": list(ops),
        }
        self.node_dedup[sig] = nt_name
        return nt_name


@dataclass
class _NodeBuildCtx:
    si: int
    ni: int
    sub: Dict[str, Any]
    ic_sub: np.ndarray
    lay: _NodeLayout
    used: Set[str]
    const_env: Dict[str, float]
    node_params_safe: Dict[str, float]
    mosaic_stim_targets: List[List[Tuple[str, str, float]]]
    state_stim_targets: List[List[Tuple[str, str, float]]]
    ct_eqs: List[str] = field(default_factory=list)
    ct_input_vars: Dict[str, Any] = field(default_factory=dict)
    pending_edges_for_main: List[Tuple[str, str, float, float]] = field(default_factory=list)
    inter_eqs: List[str] = field(default_factory=list)
    inter_vars: Dict[str, Any] = field(default_factory=dict)
    rhs_by_sv: Dict[str, str] = field(default_factory=dict)


def _validate_pyrates_ir(subs: Sequence[Dict[str, Any]], projs: Sequence[Dict[str, Any]]) -> None:
    """Validate unsupported features explicitly (never silently approximate)."""
    for sub in subs:
        if int(sub["n_modes"]) > 1 or sub.get("is_combined"):
            raise NotImplementedError(
                f"PyRates export does not support multi-mode model {sub['model']} "
                f"(n_modes={sub['n_modes']})"
            )
        if sub.get("lc_mat") is not None:
            raise NotImplementedError(
                f"PyRates export does not support surface local_coupling on subnetwork {sub['orig_name']!r}"
            )
    for proj in projs:
        ckind = proj["cfun"]["kind"]
        if ckind in ("PreSigmoidalDynamic", "PreSigmoidalClassicDynamic"):
            raise NotImplementedError(
                f"PyRates export does not support dynamic PreSigmoidal coupling ({ckind})"
            )


def _resolve_circuit_name(ir: Dict[str, Any], name: Optional[str]) -> str:
    if name:
        circuit_name = re.sub(r"\W", "_", str(name), flags=re.ASCII).strip("_")
    else:
        circuit_name = derive_model_stem(ir, prefix="", suffix="circuit")
    if not circuit_name or circuit_name[0].isdigit():
        return f"tvb_{circuit_name}"
    return circuit_name


def _append_unique(target: List[int], items: Sequence[int]) -> None:
    for item in items:
        if item not in target:
            target.append(item)


def _collect_proj_outgoing_svars(
    proj: Dict[str, Any],
    all_out_svars: Dict[Tuple[int, int], List[int]],
    delayed_out_svars: Dict[Tuple[int, int], List[int]],
) -> bool:
    weights = proj["W"]
    d_used = proj["D_used"]
    has_d = proj["L"] is not None and proj["cv"] is not None and np.any(d_used > 0)
    src_si = proj["src"]["idx"]
    _, n_src = weights.shape
    for ch_src_cvars, _tc, _tsc, _ts in proj["channels"]:
        for j in range(n_src):
            nz = np.flatnonzero(weights[:, j])
            if nz.size == 0:
                continue
            key = (src_si, j)
            _append_unique(all_out_svars.setdefault(key, []), ch_src_cvars)
            if has_d and np.any(d_used[nz, j] > 0):
                _append_unique(delayed_out_svars.setdefault(key, []), ch_src_cvars)
    return bool(has_d)


def _collect_outgoing_svars(
    projs: Sequence[Dict[str, Any]],
) -> Tuple[Dict[Tuple[int, int], List[int]], Dict[Tuple[int, int], List[int]], bool]:
    # Determine which state variables of each (sub_idx, node_idx) leave on DELAYED edges.
    # PyRates attaches one delay buffer per OperatorTemplate on a node, so if a single
    # TVB node sends >= 2 distinct state variables along delayed edges, we split the
    # extra delayed state variable(s) into partner NodeTemplates connected at zero delay.
    delayed_out_svars: Dict[Tuple[int, int], List[int]] = {}
    all_out_svars: Dict[Tuple[int, int], List[int]] = {}
    any_delays = False
    for proj in projs:
        if _collect_proj_outgoing_svars(proj, all_out_svars, delayed_out_svars):
            any_delays = True
    return all_out_svars, delayed_out_svars, any_delays


def _build_subnet_name_maps(sub: Dict[str, Any]) -> _SubnetNames:
    used_base: Set[str] = set()
    sv_safe = [_sanitize_ident(sv, "sv", used_base) for sv in sub["svars"]]
    ct_safe = [_sanitize_ident(ct, "c", used_base) for ct in sub["coupling_terms"]]
    pm_safe = {pname: _sanitize_ident(pname, "p", used_base) for pname, _pval, _chg in sub["params"]}
    const_safe = {cname: _sanitize_ident(cname, "k", used_base) for cname in sub["consts"]}
    inter_safe = {iname: _sanitize_ident(iname, "tmp", used_base) for iname, _iexpr in sub["intermediates"]}

    rename_base: Dict[str, str] = {}
    for orig, safe in zip(sub["svars"], sv_safe):
        rename_base[orig] = safe
    for orig, safe in zip(sub["coupling_terms"], ct_safe):
        rename_base[orig] = safe
    rename_base.update(pm_safe)
    rename_base.update(const_safe)
    rename_base.update(inter_safe)

    return _SubnetNames(
        sv_safe=sv_safe,
        ct_safe=ct_safe,
        pm_safe=pm_safe,
        const_safe=const_safe,
        inter_safe=inter_safe,
        rename_base=rename_base,
        used_base=used_base,
    )


def _select_primary_svar(d_svs: Sequence[int], a_svs: Sequence[int]) -> int:
    if d_svs:
        return d_svs[0]
    if a_svs:
        return a_svs[0]
    return 0


def _build_svar_endpoints(
    n_svars: int,
    sv_safe: Sequence[str],
    main_node: str,
    main_op: str,
    extra_svs: Sequence[int],
) -> Dict[int, Tuple[str, str, str]]:
    svar_endpoint: Dict[int, Tuple[str, str, str]] = {}
    for sv_i in range(n_svars):
        if sv_i in extra_svs:
            pnode = f"{main_node}_{sv_safe[sv_i]}"
            svar_endpoint[sv_i] = (pnode, f"{pnode}_op", sv_safe[sv_i])
        else:
            svar_endpoint[sv_i] = (main_node, main_op, sv_safe[sv_i])
    return svar_endpoint


def _resolve_subnet_prefix(si: int, sub: Dict[str, Any], multi_sub: bool) -> str:
    if multi_sub:
        sn_prefix = camel_to_snake(sub["orig_name"])
    else:
        sn_prefix = MODEL_SHORT_TAGS.get(sub["model"], camel_to_snake(sub["model"]))
    if not sn_prefix or sn_prefix[0].isdigit():
        return f"sn{si}"
    return sn_prefix


def _plan_subnet_layout(
    si: int,
    sub: Dict[str, Any],
    multi_sub: bool,
    all_out_svars: Mapping[Tuple[int, int], List[int]],
    delayed_out_svars: Mapping[Tuple[int, int], List[int]],
) -> Dict[Tuple[int, int], _NodeLayout]:
    names = _build_subnet_name_maps(sub)
    sn_prefix = _resolve_subnet_prefix(si, sub, multi_sub)
    layouts: Dict[Tuple[int, int], _NodeLayout] = {}
    n_svars = len(sub["svars"])

    for ni in range(sub["n"]):
        key = (si, ni)
        d_svs = delayed_out_svars.get(key, [])
        a_svs = all_out_svars.get(key, [])
        primary_sv = _select_primary_svar(d_svs, a_svs)
        extra_svs = [sv_i for sv_i in d_svs[1:] if sv_i != primary_sv]

        main_node = f"{sn_prefix}" if (not multi_sub and sub["n"] == 1) else f"{sn_prefix}_{ni}"
        main_op = f"{main_node}_op"
        svar_endpoint = _build_svar_endpoints(n_svars, names.sv_safe, main_node, main_op, extra_svs)
        layouts[key] = _NodeLayout(
            main_node=main_node,
            main_op=main_op,
            primary_sv=primary_sv,
            extra_svs=extra_svs,
            svar_endpoint=svar_endpoint,
            sv_safe=names.sv_safe,
            ct_safe=names.ct_safe,
            pm_safe=names.pm_safe,
            const_safe=names.const_safe,
            inter_safe=names.inter_safe,
            rename_base=names.rename_base,
            used_base=set(names.used_base),
        )
    return layouts


def _plan_node_layouts(
    subs: Sequence[Dict[str, Any]],
    all_out_svars: Mapping[Tuple[int, int], List[int]],
    delayed_out_svars: Mapping[Tuple[int, int], List[int]],
) -> Dict[Tuple[int, int], _NodeLayout]:
    # Pre-plan safe variable names and PyRates node/operator layout per (sub_idx, node_idx).
    # For each TVB node (si, ni):
    #   primary_svar: first delayed outgoing svar (or first outgoing svar, or 0)
    #   extra_delayed_svars: any additional delayed outgoing svars (each gets its own partner node)
    node_layout: Dict[Tuple[int, int], _NodeLayout] = {}
    multi_sub = len(subs) > 1
    for si, sub in enumerate(subs):
        node_layout.update(_plan_subnet_layout(si, sub, multi_sub, all_out_svars, delayed_out_svars))
    return node_layout


def _collect_incoming_by_node(
    projs: Sequence[Dict[str, Any]],
) -> Dict[Tuple[int, int], Dict[int, List[Tuple[int, int, Dict[str, Any], Tuple[Any, ...]]]]]:
    """Assemble incoming projections per target TVB node (tgt_si, tgt_ni) and coupling slot tc."""
    incoming: Dict[Tuple[int, int], Dict[int, List[Tuple[int, int, Dict[str, Any], Tuple[Any, ...]]]]] = {}
    for p_idx, proj in enumerate(projs):
        tgt_si = proj["tgt"]["idx"]
        weights = proj["W"]
        for ch_idx, ch in enumerate(proj["channels"]):
            _src_cvars, tc, _tsc, _ts = ch
            for ti in range(weights.shape[0]):
                if np.count_nonzero(weights[ti, :]):
                    incoming.setdefault((tgt_si, ti), {}).setdefault(tc, []).append(
                        (p_idx, ch_idx, proj, ch)
                    )
    return incoming


def _build_node_const_env(
    sub: Dict[str, Any],
    lay: _NodeLayout,
    ni: int,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    const_env: Dict[str, float] = {}
    node_params_safe: Dict[str, float] = {}
    for pname, pval, _chg in sub["params"]:
        v = _node_param_value(pval, ni)
        const_env[pname] = v
        node_params_safe[lay.pm_safe[pname]] = v
    for cname, cval in sub["consts"].items():
        const_env[cname] = float(cval)
        node_params_safe[lay.const_safe[cname]] = float(cval)
    return const_env, node_params_safe


def _scale_post_expr(cfun: Dict[str, Any], sum_expr: str, total_scale: float) -> str:
    post_e = _post_coupling_expr(cfun, sum_expr)
    if not math.isclose(total_scale, 1.0, rel_tol=0.0, abs_tol=0.0):
        return f"({_fmt_float(total_scale)} * ({post_e}))"
    return post_e


def _build_linear_proj_coupling(
    builder: _ExportBuilder,
    ctx: _NodeBuildCtx,
    item: Tuple[int, int, Dict[str, Any], Tuple[Any, ...]],
    nz_cols: np.ndarray,
) -> str:
    p_idx, ch_idx, proj, ch = item
    src_cvars, _tc, tgt_svar, tgt_scale = ch
    cfun = proj["cfun"]
    weights = proj["W"]
    d_used = proj["D_used"]
    has_d = proj["L"] is not None and proj["cv"] is not None
    src_si = proj["src"]["idx"]
    src_dt = float(proj["src"]["dt"])
    total_scale = float(proj["scale"]) * float(tgt_scale)

    in_var = _sanitize_ident(f"in_p{p_idx}_c{ch_idx}", "in", ctx.used)
    ctx.ct_input_vars[in_var] = _INPUT_ZERO
    sc = src_cvars[0]
    for j in nz_cols:
        w_ij = float(weights[ctx.ni, j])
        d_ms = float(d_used[ctx.ni, j] * src_dt) if (has_d and d_used[ctx.ni, j] > 0) else 0.0
        s_node, s_op, s_sv = builder.node_layout[(src_si, int(j))].svar_endpoint[sc]
        ctx.pending_edges_for_main.append((f"{s_node}/{s_op}/{s_sv}", in_var, w_ij, d_ms))
    sum_expr = in_var
    if cfun["kind"] == "Difference":
        row_sum = float(np.sum(weights[ctx.ni, nz_cols]))
        xi_safe = ctx.lay.sv_safe[tgt_svar]
        sum_expr = f"({in_var} - {_fmt_float(row_sum)} * {xi_safe})"
    return _scale_post_expr(cfun, sum_expr, total_scale)


def _build_nonlinear_proj_coupling(
    builder: _ExportBuilder,
    ctx: _NodeBuildCtx,
    item: Tuple[int, int, Dict[str, Any], Tuple[Any, ...]],
    nz_cols: np.ndarray,
) -> str:
    # Nonlinear pre-coupling: one unweighted delayed edge per nonzero source
    p_idx, ch_idx, proj, ch = item
    src_cvars, _tc, tgt_svar, tgt_scale = ch
    cfun = proj["cfun"]
    weights = proj["W"]
    d_used = proj["D_used"]
    has_d = proj["L"] is not None and proj["cv"] is not None
    src_si = proj["src"]["idx"]
    src_dt = float(proj["src"]["dt"])
    total_scale = float(proj["scale"]) * float(tgt_scale)

    pre_terms: List[str] = []
    xi_safe = ctx.lay.sv_safe[tgt_svar] if cfun.get("needs_xi") else None
    for j in nz_cols:
        w_ij = float(weights[ctx.ni, j])
        d_ms = float(d_used[ctx.ni, j] * src_dt) if (has_d and d_used[ctx.ni, j] > 0) else 0.0
        j_in_vars: List[str] = []
        for sk_i, sc in enumerate(src_cvars):
            in_v = _sanitize_ident(f"in_p{p_idx}_c{ch_idx}_s{sk_i}_j{int(j)}", "in", ctx.used)
            ctx.ct_input_vars[in_v] = _INPUT_ZERO
            s_node, s_op, s_sv = builder.node_layout[(src_si, int(j))].svar_endpoint[sc]
            ctx.pending_edges_for_main.append((f"{s_node}/{s_op}/{s_sv}", in_v, 1.0, d_ms))
            j_in_vars.append(in_v)
        pe = _pre_coupling_expr(cfun, j_in_vars, xi_safe)
        pre_terms.append(f"({_fmt_float(w_ij)} * ({pe}))")
    return _scale_post_expr(cfun, " + ".join(pre_terms), total_scale)


def _add_mosaic_slot_stimuli(ctx: _NodeBuildCtx, tc: int, slot_terms: List[str]) -> None:
    for st_i, st in enumerate(ctx.sub["stimuli"]):
        if tc not in st["target_slots"]:
            continue
        w_sp = float(st["spatial"][ctx.ni]) * float(st["scale"])
        if not math.isclose(w_sp, 0.0, abs_tol=0.0):
            st_var = _sanitize_ident(f"stim_m{st_i}_c{tc}", "stim", ctx.used)
            ctx.ct_input_vars[st_var] = _INPUT_ZERO
            slot_terms.append(st_var)
            ctx.mosaic_stim_targets[st_i].append((ctx.lay.main_node, st_var, w_sp))


def _build_slot_proj_term(
    builder: _ExportBuilder,
    ctx: _NodeBuildCtx,
    item: Tuple[int, int, Dict[str, Any], Tuple[Any, ...]],
) -> Optional[str]:
    proj = item[2]
    nz_cols = np.flatnonzero(proj["W"][ctx.ni, :])
    if nz_cols.size == 0:
        return None
    cfun = proj["cfun"]
    if not cfun["has_pre"] or cfun["kind"] == "Difference":
        return _build_linear_proj_coupling(builder, ctx, item, nz_cols)
    return _build_nonlinear_proj_coupling(builder, ctx, item, nz_cols)


def _build_node_coupling(builder: _ExportBuilder, ctx: _NodeBuildCtx) -> None:
    node_inc = builder.incoming_by_node.get((ctx.si, ctx.ni), {})
    for tc, ct_name in enumerate(ctx.lay.ct_safe):
        slot_terms: List[str] = []
        for item in node_inc.get(tc, ()):
            term = _build_slot_proj_term(builder, ctx, item)
            if term is not None:
                slot_terms.append(term)
        _add_mosaic_slot_stimuli(ctx, tc, slot_terms)
        if slot_terms:
            ctx.ct_eqs.append(f"{ct_name} = {' + '.join(slot_terms)}")
            ctx.ct_input_vars[ct_name] = "variable"
        else:
            ctx.ct_input_vars[ct_name] = 0.0


def _collect_state_stimuli(ctx: _NodeBuildCtx) -> Dict[int, List[str]]:
    state_stim_add: Dict[int, List[str]] = {}
    for st_i, st in enumerate(ctx.sub["state_stimuli"]):
        w_sp = float(st["spatial"][ctx.ni])
        if not math.isclose(w_sp, 0.0, abs_tol=0.0):
            st_var = _sanitize_ident(f"stim_s{st_i}", "stim", ctx.used)
            ctx.ct_input_vars[st_var] = _INPUT_ZERO
            for sv_idx in st["stvars"]:
                state_stim_add.setdefault(sv_idx, []).append(st_var)
            ctx.state_stim_targets[st_i].append((ctx.lay.main_node, st_var, w_sp))
    return state_stim_add


def _build_stock_model_eqs(ctx: _NodeBuildCtx) -> None:
    helpers = ctx.sub["helpers"]
    rename = ctx.lay.rename_base
    for iname, iexpr in ctx.sub["intermediates"]:
        inlined = inline_dfun_helpers(iexpr, helpers)
        pr_expr = _py_expr_to_pyrates(inlined, rename, ctx.const_env)
        safe_i = ctx.lay.inter_safe[iname]
        ctx.inter_eqs.append(f"{safe_i} = {pr_expr}")
        ctx.inter_vars[safe_i] = "variable"
    for sv_orig, sv_s in zip(ctx.sub["svars"], ctx.lay.sv_safe):
        inlined = inline_dfun_helpers(ctx.sub["dfuns"][sv_orig], helpers)
        ctx.rhs_by_sv[sv_s] = _py_expr_to_pyrates(inlined, rename, ctx.const_env)


def _build_node_model_eqs(ctx: _NodeBuildCtx, state_stim_add: Mapping[int, List[str]]) -> None:
    if ctx.sub["nn"] is not None:
        nn_eqs, nn_vars, rhs_by_sv = _neural_ode_equations(
            ctx.sub["nn"], ctx.ni, ctx.lay.sv_safe, ctx.lay.ct_safe, ctx.used
        )
        ctx.inter_eqs.extend(nn_eqs)
        ctx.inter_vars.update(nn_vars)
        ctx.rhs_by_sv.update(rhs_by_sv)
    else:
        _build_stock_model_eqs(ctx)

    for sv_idx, st_vars in state_stim_add.items():
        sv_s = ctx.lay.sv_safe[sv_idx]
        ctx.rhs_by_sv[sv_s] = f"({ctx.rhs_by_sv[sv_s]}) + {' + '.join(st_vars)}"


def _rewrite_eqs_with_rename(eqs: Sequence[str], rename_map: Mapping[str, str]) -> List[str]:
    if not rename_map:
        return list(eqs)
    rewritten: List[str] = []
    for eq in eqs:
        lhs_p, rhs_p = eq.split("=", 1)
        rhs_new = _py_expr_to_pyrates(rhs_p.strip(), rename_map, {})
        rewritten.append(f"{lhs_p.strip()} = {rhs_new}")
    return rewritten


def _wire_main_partner_inputs(
    ctx: _NodeBuildCtx,
    main_free: Set[str],
    main_vars: Dict[str, Any],
) -> Tuple[List[Tuple[int, str]], Dict[str, str]]:
    main_local_in_edges: List[Tuple[int, str]] = []
    main_partner_rename: Dict[str, str] = {}
    for ex_idx in ctx.lay.extra_svs:
        ex_s = ctx.lay.sv_safe[ex_idx]
        if ex_s in main_free:
            in_port = _sanitize_ident(f"{ex_s}_in", "in", ctx.used)
            main_partner_rename[ex_s] = in_port
            main_vars[in_port] = _INPUT_ZERO
            main_local_in_edges.append((ex_idx, in_port))
    return main_local_in_edges, main_partner_rename


def _populate_main_vars(
    ctx: _NodeBuildCtx,
    main_free: Set[str],
    main_vars: Dict[str, Any],
) -> None:
    ct_safe = ctx.lay.ct_safe
    for k, v in ctx.ct_input_vars.items():
        if k in main_free or k in ct_safe or str(v).startswith("input"):
            main_vars[k] = v
    for k, v in ctx.inter_vars.items():
        main_vars[k] = v
    for k, v in ctx.node_params_safe.items():
        if k in main_free:
            main_vars[k] = float(v)


def _register_main_node(
    builder: _ExportBuilder,
    ctx: _NodeBuildCtx,
) -> Tuple[str, List[Tuple[int, str]]]:
    lay = ctx.lay
    main_sv_indices = [k for k in range(len(ctx.sub["svars"])) if k not in lay.extra_svs]
    main_eqs: List[str] = [*ctx.ct_eqs, *ctx.inter_eqs]
    main_vars: Dict[str, Any] = {}

    for sv_idx in main_sv_indices:
        sv_s = lay.sv_safe[sv_idx]
        main_eqs.append(f"d/dt * {sv_s} = {ctx.rhs_by_sv[sv_s]}")

    for sv_idx in main_sv_indices:
        sv_s = lay.sv_safe[sv_idx]
        ic_val = _fmt_float(ctx.ic_sub[sv_idx, ctx.ni, 0])
        kind = "output" if sv_idx == lay.primary_sv else "variable"
        main_vars[sv_s] = f"{kind}({ic_val})"

    main_free: Set[str] = set()
    for eq in main_eqs:
        main_free |= _free_names_in_expr(eq.split("=", 1)[1])

    main_local_in_edges, main_partner_rename = _wire_main_partner_inputs(ctx, main_free, main_vars)
    main_eqs = _rewrite_eqs_with_rename(main_eqs, main_partner_rename)
    _populate_main_vars(ctx, main_free, main_vars)

    op_name_main = builder.register_op(f"{lay.main_op}", main_eqs, main_vars)
    nt_name_main = builder.register_node(f"{lay.main_node}_tpl", [op_name_main])
    builder.circuit_nodes[lay.main_node] = nt_name_main

    for sv_idx in main_sv_indices:
        lay.svar_endpoint[sv_idx] = (lay.main_node, op_name_main, lay.sv_safe[sv_idx])
    return op_name_main, main_local_in_edges


def _copy_needed_partner_eqs(
    ctx: _NodeBuildCtx,
    ex_free: Set[str],
    p_eqs: List[str],
    p_vars: Dict[str, Any],
) -> None:
    if not (any(ct in ex_free for ct in ctx.lay.ct_safe) or any(iv in ex_free for iv in ctx.inter_vars)):
        return
    for ieq in ctx.ct_eqs + ctx.inter_eqs:
        lhs_v = ieq.split("=", 1)[0].strip()
        if lhs_v in ex_free:
            p_eqs.append(ieq)
            p_vars[lhs_v] = "variable"
            ex_free |= _free_names_in_expr(ieq.split("=", 1)[1])


def _register_single_partner_node(
    builder: _ExportBuilder,
    ctx: _NodeBuildCtx,
    ex_idx: int,
    partner_local_in_edges: List[Tuple[str, str, int, str]],
) -> None:
    lay = ctx.lay
    ex_s = lay.sv_safe[ex_idx]
    pnode, pop_pref, _ = lay.svar_endpoint[ex_idx]
    ex_rhs = ctx.rhs_by_sv[ex_s]
    p_eqs: List[str] = []
    p_vars: Dict[str, Any] = {ex_s: f"output({_fmt_float(ctx.ic_sub[ex_idx, ctx.ni, 0])})"}

    ex_free = _free_names_in_expr(ex_rhs)
    _copy_needed_partner_eqs(ctx, ex_free, p_eqs, p_vars)

    p_eqs.append(f"d/dt * {ex_s} = {ex_rhs}")
    p_used = set(ctx.used)
    p_in_rename: Dict[str, str] = {}
    for sv_idx2, sv_s2 in enumerate(lay.sv_safe):
        if sv_idx2 != ex_idx and sv_s2 in ex_free:
            in_port = _sanitize_ident(f"{sv_s2}_in", "in", p_used)
            p_in_rename[sv_s2] = in_port
            p_vars[in_port] = _INPUT_ZERO
            partner_local_in_edges.append((pnode, in_port, sv_idx2, sv_s2))
    p_eqs = _rewrite_eqs_with_rename(p_eqs, p_in_rename)

    for k, v in ctx.node_params_safe.items():
        if k in ex_free:
            p_vars[k] = float(v)
    for k, v in ctx.ct_input_vars.items():
        if k in ex_free and k not in p_vars:
            p_vars[k] = v

    op_name_p = builder.register_op(pop_pref, p_eqs, p_vars)
    nt_name_p = builder.register_node(f"{pnode}_tpl", [op_name_p])
    builder.circuit_nodes[pnode] = nt_name_p
    lay.svar_endpoint[ex_idx] = (pnode, op_name_p, ex_s)


def _register_partner_nodes(
    builder: _ExportBuilder,
    ctx: _NodeBuildCtx,
) -> List[Tuple[str, str, int, str]]:
    partner_local_in_edges: List[Tuple[str, str, int, str]] = []
    for ex_idx in ctx.lay.extra_svs:
        _register_single_partner_node(builder, ctx, ex_idx, partner_local_in_edges)
    return partner_local_in_edges


def _record_node_outputs(
    builder: _ExportBuilder,
    sub: Dict[str, Any],
    lay: _NodeLayout,
) -> List[str]:
    node_out_keys: List[str] = []
    for sv_idx, sv_orig in enumerate(sub["svars"]):
        ep_node, ep_op, ep_sv = lay.svar_endpoint[sv_idx]
        out_key = f"{lay.main_node}_{sv_orig}"
        builder.output_map[out_key] = f"{ep_node}/{ep_op}/{ep_sv}"
        node_out_keys.append(out_key)
    builder.state_variables[lay.main_node] = list(sub["svars"])
    return node_out_keys


def _build_single_node(builder: _ExportBuilder, ctx: _NodeBuildCtx) -> List[str]:
    builder.canonical_node_names.append(ctx.lay.main_node)
    _build_node_coupling(builder, ctx)
    state_stim_add = _collect_state_stimuli(ctx)
    _build_node_model_eqs(ctx, state_stim_add)

    op_name_main, main_local_in_edges = _register_main_node(builder, ctx)
    partner_local_in_edges = _register_partner_nodes(builder, ctx)

    # Store pending edges + intra-pair zero-delay edges to resolve after all endpoints finalized
    ctx.lay.pending_edges = (op_name_main, ctx.pending_edges_for_main)
    ctx.lay.main_local_in_edges = (op_name_main, main_local_in_edges)
    ctx.lay.partner_local_in_edges = partner_local_in_edges

    return _record_node_outputs(builder, ctx.sub, ctx.lay)


def _finalize_stim_group(
    builder: _ExportBuilder,
    op_by_node: Mapping[str, str],
    stim_list: Sequence[Dict[str, Any]],
    stim_targets: Sequence[Sequence[Tuple[str, str, float]]],
) -> None:
    for st_i, st in enumerate(stim_list):
        resolved_tgts = [
            (f"{mnode}/{op_by_node[mnode]}/{st_var}", w_sp)
            for mnode, st_var, w_sp in stim_targets[st_i]
            if mnode in op_by_node
        ]
        if resolved_tgts:
            builder.stim_specs.append({
                "expr": st["expr"],
                "params": dict(st["params"]),
                "targets": resolved_tgts,
            })


def _build_subnet(builder: _ExportBuilder, si: int, sub: Dict[str, Any], ic_raw: Any) -> None:
    ic_sub = np.asarray(ic_raw, dtype=np.float64)
    sm_out_keys: List[List[str]] = []
    mosaic_stim_targets: List[List[Tuple[str, str, float]]] = [[] for _ in sub["stimuli"]]
    state_stim_targets: List[List[Tuple[str, str, float]]] = [[] for _ in sub["state_stimuli"]]

    for ni in range(sub["n"]):
        lay = builder.node_layout[(si, ni)]
        const_env, node_params_safe = _build_node_const_env(sub, lay, ni)
        ctx = _NodeBuildCtx(
            si=si,
            ni=ni,
            sub=sub,
            ic_sub=ic_sub,
            lay=lay,
            used=set(lay.used_base),
            const_env=const_env,
            node_params_safe=node_params_safe,
            mosaic_stim_targets=mosaic_stim_targets,
            state_stim_targets=state_stim_targets,
        )
        sm_out_keys.append(_build_single_node(builder, ctx))

    builder.subnet_meta.append({
        "name": sub["orig_name"],
        "svars": list(sub["svars"]),
        "n_nodes": sub["n"],
        "out_keys": sm_out_keys,
    })

    op_by_node = {
        builder.node_layout[(si, ni)].main_node: builder.node_layout[(si, ni)].pending_edges[0]
        for ni in range(sub["n"])
    }
    _finalize_stim_group(builder, op_by_node, sub["stimuli"], mosaic_stim_targets)
    _finalize_stim_group(builder, op_by_node, sub["state_stimuli"], state_stim_targets)


def _find_partner_op(lay: _NodeLayout, pnode: str) -> str:
    for ex_idx in lay.extra_svs:
        if lay.svar_endpoint[ex_idx][0] == pnode:
            return lay.svar_endpoint[ex_idx][1]
    raise AssertionError(f"Missing finalized operator for partner node {pnode!r}")


def _append_node_local_edges(builder: _ExportBuilder, lay: _NodeLayout) -> None:
    main_node = lay.main_node
    op_main, _ = lay.pending_edges
    for ex_idx, ex_s in lay.main_local_in_edges[1]:
        s_node, s_op, s_sv = lay.svar_endpoint[ex_idx]
        builder.circuit_edges.append([
            f"{s_node}/{s_op}/{s_sv}",
            f"{main_node}/{op_main}/{ex_s}",
            None,
            {"weight": 1.0},
        ])
    for pnode, in_sv, src_sv_idx, _ in lay.partner_local_in_edges:
        s_node, s_op, s_sv = lay.svar_endpoint[src_sv_idx]
        p_op = _find_partner_op(lay, pnode)
        builder.circuit_edges.append([
            f"{s_node}/{s_op}/{s_sv}",
            f"{pnode}/{p_op}/{in_sv}",
            None,
            {"weight": 1.0},
        ])


def _resolve_local_edges(builder: _ExportBuilder, subs: Sequence[Dict[str, Any]]) -> None:
    for si, sub in enumerate(subs):
        for ni in range(sub["n"]):
            _append_node_local_edges(builder, builder.node_layout[(si, ni)])


def _append_node_proj_edges(
    builder: _ExportBuilder,
    lay: _NodeLayout,
    prelim_to_final: Mapping[Tuple[str, str], Tuple[str, str, str]],
) -> None:
    main_node = lay.main_node
    op_main, pend = lay.pending_edges
    for src_path_prelim, tgt_in_var, weight, delay_ms in pend:
        sparts = src_path_prelim.split("/")
        fn, fo, fsv = prelim_to_final[(sparts[0], sparts[2])]
        edge_meta: Dict[str, Any] = {"weight": float(weight)}
        if delay_ms > 0.0:
            edge_meta["delay"] = float(delay_ms)
        builder.circuit_edges.append([
            f"{fn}/{fo}/{fsv}",
            f"{main_node}/{op_main}/{tgt_in_var}",
            None,
            edge_meta,
        ])


def _resolve_projection_edges(builder: _ExportBuilder, subs: Sequence[Dict[str, Any]]) -> None:
    # Re-emit inter-node projection edges with finalized source/target op names
    prelim_to_final: Dict[Tuple[str, str], Tuple[str, str, str]] = {}
    for lay in builder.node_layout.values():
        for enode, eop, esv in lay.svar_endpoint.values():
            prelim_to_final[(enode, esv)] = (enode, eop, esv)

    for si, sub in enumerate(subs):
        for ni in range(sub["n"]):
            _append_node_proj_edges(builder, builder.node_layout[(si, ni)], prelim_to_final)


# ===========================================================================
# Main exporter: to_pyrates(...)
# ===========================================================================

def to_pyrates(
    target: Any,
    *,
    n_nodes: int = 1,
    dt: float = 0.1,
    initial_conditions: Optional[Any] = None,
    name: Optional[str] = None,
    path: Optional[Union[str, os.PathLike]] = None,
    simulation_length: Optional[float] = None,
) -> PyRatesExport:
    """Export a TVB ``Model``, ``Subnetwork``, ``NetworkSet``, or ``Simulator`` to PyRates.

    Parameters
    ----------
    target : Model | Subnetwork | NetworkSet | MosaicSimulator | Simulator
        TVB neural mass model, network, or simulator to export.
    n_nodes : int, default=1
        Number of uncoupled nodes when exporting a standalone ``Model``.
    dt : float, default=0.1
        Integration step size (ms) when exporting a standalone ``Model``.
    initial_conditions : ndarray or sequence of ndarray, optional
        Override initial state conditions.
    name : str, optional
        Circuit template name (defaults to a model-derived identifier).
    path : str or PathLike, optional
        If provided, writes the exported file immediately via :meth:`PyRatesExport.save`.
    simulation_length : float, optional
        Override default simulation length (ms) used by :meth:`PyRatesExport.run`.
    """
    ir, ics = lower_model_for_codegen(
        target,
        n_nodes=n_nodes,
        dt=dt,
        initial_conditions=initial_conditions,
        simulation_length=simulation_length,
    )
    subs: List[Dict[str, Any]] = ir["subnets"]
    projs: List[Dict[str, Any]] = ir["projections"]

    _validate_pyrates_ir(subs, projs)
    circuit_name = _resolve_circuit_name(ir, name)
    all_out_svars, delayed_out_svars, any_delays = _collect_outgoing_svars(projs)
    node_layout = _plan_node_layouts(subs, all_out_svars, delayed_out_svars)
    incoming_by_node = _collect_incoming_by_node(projs)

    builder = _ExportBuilder(node_layout=node_layout, incoming_by_node=incoming_by_node)
    for si, sub in enumerate(subs):
        _build_subnet(builder, si, sub, ics[si])

    _resolve_local_edges(builder, subs)
    _resolve_projection_edges(builder, subs)

    circuit_spec: Dict[str, Any] = {
        "base": "CircuitTemplate",
        "nodes": builder.circuit_nodes,
    }
    if builder.circuit_edges:
        circuit_spec["edges"] = builder.circuit_edges
    builder.yaml_doc[circuit_name] = circuit_spec

    yaml_text = _dump_yaml(builder.yaml_doc)
    sim_dt = float(ir["dt0"])
    sim_len = float(ir["n_steps"] * sim_dt) if ir["n_steps"] > 0 else float(100.0 * sim_dt)
    single_node_tpl = (
        next(iter(builder.circuit_nodes.values()))
        if len(builder.circuit_nodes) == 1 and len(builder.canonical_node_names) == 1
        else None
    )

    meta = _PyRatesMeta(
        circuit_name=circuit_name,
        node_names=builder.canonical_node_names,
        state_variables=builder.state_variables,
        output_map=builder.output_map,
        has_delays=any_delays,
        dt=sim_dt,
        simulation_length=sim_len,
        any_multirate=bool(ir["any_multirate"]),
        subnet_meta=builder.subnet_meta,
        stim_specs=builder.stim_specs,
        node_template_name=single_node_tpl,
    )
    python_text = _emit_python_script(builder.yaml_doc, meta)
    exp = PyRatesExport(
        yaml_text,
        yaml_doc=builder.yaml_doc,
        python_text=python_text,
        meta=meta,
    )
    if path is not None:
        exp.save(path)
    return exp


__all__ = [
    "PyRatesExport",
    "has_pyrates",
    "to_pyrates",
]
