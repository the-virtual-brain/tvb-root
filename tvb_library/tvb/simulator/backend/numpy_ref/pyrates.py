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
import importlib.util
import keyword
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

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
    s = re.sub(r"[^0-9A-Za-z_]", "_", str(raw))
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

def _eval_const_expr(node: ast.AST, env: Mapping[str, float]) -> Tuple[bool, float]:
    """Evaluate *node* if it depends strictly on numeric constants and *env*."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool)):
            return True, float(node.value)
        return False, 0.0
    if isinstance(node, ast.Name):
        if node.id in env:
            return True, float(env[node.id])
        if node.id == "pi":
            return True, math.pi
        return False, 0.0
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id in ("np", "math"):
            if node.attr == "pi":
                return True, math.pi
            if node.attr == "e":
                return True, math.e
        return False, 0.0
    if isinstance(node, ast.UnaryOp):
        ok, v = _eval_const_expr(node.operand, env)
        if not ok:
            return False, 0.0
        if isinstance(node.op, ast.UAdd):
            return True, +v
        if isinstance(node.op, ast.USub):
            return True, -v
        if isinstance(node.op, ast.Not):
            return True, float(not bool(v))
        return False, 0.0
    if isinstance(node, ast.BinOp):
        ok_l, vl = _eval_const_expr(node.left, env)
        ok_r, vr = _eval_const_expr(node.right, env)
        if not (ok_l and ok_r):
            return False, 0.0
        if isinstance(node.op, ast.Add):
            return True, vl + vr
        if isinstance(node.op, ast.Sub):
            return True, vl - vr
        if isinstance(node.op, ast.Mult):
            return True, vl * vr
        if isinstance(node.op, ast.Div):
            return True, vl / vr
        if isinstance(node.op, ast.Pow):
            return True, vl ** vr
        return False, 0.0
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        ok_l, vl = _eval_const_expr(node.left, env)
        ok_r, vr = _eval_const_expr(node.comparators[0], env)
        if not (ok_l and ok_r):
            return False, 0.0
        op = node.ops[0]
        if isinstance(op, ast.Lt):
            return True, float(vl < vr)
        if isinstance(op, ast.LtE):
            return True, float(vl <= vr)
        if isinstance(op, ast.Gt):
            return True, float(vl > vr)
        if isinstance(op, ast.GtE):
            return True, float(vl >= vr)
        if isinstance(op, ast.Eq):
            return True, float(vl == vr)
        if isinstance(op, ast.NotEq):
            return True, float(vl != vr)
        return False, 0.0
    if isinstance(node, ast.BoolOp):
        vals = []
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


def _node_to_pyrates(
    node: ast.AST,
    rename: Mapping[str, str],
    const_env: Mapping[str, float],
) -> str:
    """Convert a Python arithmetic AST node to a PyRates equation expression."""
    if isinstance(node, ast.Expression):
        return _node_to_pyrates(node.body, rename, const_env)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return "1.0" if node.value else "0.0"
        if isinstance(node.value, (int, float)):
            return _fmt_float(float(node.value))
        raise NotImplementedError(f"Unsupported literal {node.value!r} in PyRates equation")

    if isinstance(node, ast.Name):
        if node.id in rename:
            return rename[node.id]
        if node.id == "pi":
            return _fmt_float(math.pi)
        return node.id

    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id in ("np", "math"):
            if node.attr == "pi":
                return _fmt_float(math.pi)
            if node.attr == "e":
                return _fmt_float(math.e)
        raise NotImplementedError(
            f"Unsupported attribute access {ast.unparse(node)!r} in PyRates equation"
        )

    if isinstance(node, ast.UnaryOp):
        val = _node_to_pyrates(node.operand, rename, const_env)
        if isinstance(node.op, ast.UAdd):
            return f"(+{val})"
        if isinstance(node.op, ast.USub):
            return f"(-({val}))"
        raise NotImplementedError(f"Unsupported unary op {type(node.op).__name__} in PyRates equation")

    if isinstance(node, ast.BinOp):
        lhs = _node_to_pyrates(node.left, rename, const_env)
        rhs = _node_to_pyrates(node.right, rename, const_env)
        op_map = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.Div: "/",
            ast.Pow: "**",
        }
        sym = op_map.get(type(node.op))
        if sym is None:
            raise NotImplementedError(f"Unsupported binary op {type(node.op).__name__} in PyRates equation")
        return f"({lhs} {sym} {rhs})"

    if isinstance(node, ast.IfExp):
        return _cond_to_pyrates(node.test, node.body, node.orelse, rename, const_env)

    if isinstance(node, ast.Compare):
        return _compare_indicator(node, rename, const_env)

    if isinstance(node, ast.Call):
        fn = node.func
        fname = None
        if isinstance(fn, ast.Name):
            fname = fn.id
        elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in ("np", "math"):
            fname = fn.attr
        if fname is None or node.keywords:
            raise NotImplementedError(
                f"Unsupported call {ast.unparse(node)!r} in PyRates equation"
            )
        if fname == "where":
            if len(node.args) != 3:
                raise NotImplementedError(f"where() requires 3 arguments, got {len(node.args)}")
            return _cond_to_pyrates(node.args[0], node.args[1], node.args[2], rename, const_env)
        args = [_node_to_pyrates(a, rename, const_env) for a in node.args]
        if fname in _PYRATES_DIRECT_FUNCS:
            return f"{fname}({', '.join(args)})"
        if fname in ("abs", "fabs"):
            return f"absv({args[0]})"
        if fname == "sqrt":
            return f"(({args[0]}) ** 0.5)"
        if fname == "square":
            return f"(({args[0]}) ** 2.0)"
        if fname == "power":
            return f"(({args[0]}) ** ({args[1]}))"
        if fname == "cbrt":
            return f"(sign({args[0]}) * (absv({args[0]}) ** (1.0 / 3.0)))"
        if fname == "expm1":
            return f"(exp({args[0]}) - 1.0)"
        if fname == "log1p":
            return f"log(1.0 + ({args[0]}))"
        if fname in ("maximum", "max") and len(args) == 2:
            return f"(0.5 * (({args[0]}) + ({args[1]}) + absv(({args[0]}) - ({args[1]}))))"
        if fname in ("minimum", "min") and len(args) == 2:
            return f"(0.5 * (({args[0]}) + ({args[1]}) - absv(({args[0]}) - ({args[1]}))))"
        if fname == "clip" and len(args) == 3:
            lo_clamped = f"(0.5 * (({args[0]}) + ({args[1]}) + absv(({args[0]}) - ({args[1]}))))"
            return f"(0.5 * ({lo_clamped} + ({args[2]}) - absv({lo_clamped} - ({args[2]}))))"
        if fname == "heaviside" and len(args) >= 1:
            return f"(0.5 * (1.0 + sign({args[0]})))"
        if fname == "real" and len(args) == 1:
            return args[0]
        raise NotImplementedError(f"Unsupported math function {fname!r} in PyRates equation")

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


def _dump_yaml_lines(obj: Any, indent: int = 0) -> List[str]:
    pad = " " * indent
    if isinstance(obj, dict):
        if not obj:
            return [f"{pad}{{}}"]
        lines: List[str] = []
        for k, v in obj.items():
            key_s = _yaml_scalar(k)
            if isinstance(v, dict):
                if not v:
                    lines.append(f"{pad}{key_s}: {{}}")
                else:
                    lines.append(f"{pad}{key_s}:")
                    lines.extend(_dump_yaml_lines(v, indent + 2))
            elif isinstance(v, list):
                if not v:
                    lines.append(f"{pad}{key_s}: []")
                else:
                    lines.append(f"{pad}{key_s}:")
                    lines.extend(_dump_yaml_lines(v, indent + 2))
            else:
                lines.append(f"{pad}{key_s}: {_yaml_scalar(v)}")
        return lines
    if isinstance(obj, list):
        lines = []
        for item in obj:
            if isinstance(item, list):
                # Compact inline flow syntax for PyRates edge tuples
                inner = ", ".join(_yaml_inline(x) for x in item)
                lines.append(f"{pad}- [{inner}]")
            elif isinstance(item, dict):
                lines.append(f"{pad}- {_yaml_inline(item)}")
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
        return lines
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


def _neural_ode_equations(
    nn: Dict[str, Any],
    node_idx: int,
    sv_safe: Sequence[str],
    ct_safe: Sequence[str],
    used_names: Set[str],
) -> Tuple[List[str], Dict[str, Any], Dict[str, str]]:
    """Expand a trained ``NeuralODE`` MLP into explicit scalar PyRates equations."""
    eqs: List[str] = []
    extra_vars: Dict[str, Any] = {}
    rhs_by_sv: Dict[str, str] = {}

    raw_inputs: List[str] = list(sv_safe)
    for ci in range(int(nn["n_cvar"])):
        raw_inputs.append(ct_safe[ci])
    for pi_k, pname in enumerate(nn["param_names"]):
        pv_name = _sanitize_ident(pname, "p", used_names)
        extra_vars[pv_name] = float(nn["params"][pi_k, node_idx])
        raw_inputs.append(pv_name)

    cur_vars: List[str] = []
    in_mean = nn["in_mean"]
    in_inv = nn["in_inv_std"]
    if in_mean is not None and in_inv is not None:
        for k, raw_in in enumerate(raw_inputs):
            zname = _sanitize_ident(f"zin_{k}", "h", used_names)
            eqs.append(
                f"{zname} = (({raw_in}) - {_fmt_float(in_mean[k])}) * {_fmt_float(in_inv[k])}"
            )
            extra_vars[zname] = "variable"
            cur_vars.append(zname)
    else:
        cur_vars = list(raw_inputs)

    act = nn["activation"]
    slope = float(nn["leaky_slope"])
    layers = nn["layers"]
    n_layers = len(layers)

    def _apply_act(expr: str) -> str:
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

    for li, (W, b) in enumerate(layers):
        is_last = li == n_layers - 1
        next_vars: List[str] = []
        n_out, n_in = W.shape
        for oi in range(n_out):
            terms = [_fmt_float(b[oi])]
            for ii in range(n_in):
                w_val = float(W[oi, ii])
                if not math.isclose(w_val, 0.0, abs_tol=0.0):
                    terms.append(f"{_fmt_float(w_val)} * {cur_vars[ii]}")
            affine = " + ".join(terms)
            if not is_last:
                hname = _sanitize_ident(f"h{li}_{oi}", "h", used_names)
                eqs.append(f"{hname} = {_apply_act(affine)}")
                extra_vars[hname] = "variable"
                next_vars.append(hname)
            else:
                out_expr = affine
                if nn["out_scale"] is not None and nn["out_bias"] is not None:
                    out_expr = (
                        f"({out_expr}) * {_fmt_float(nn['out_scale'][oi])} + "
                        f"{_fmt_float(nn['out_bias'][oi])}"
                    )
                rhs_by_sv[sv_safe[oi]] = out_expr
        cur_vars = next_vars

    return eqs, extra_vars, rhs_by_sv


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
        circuit_name: str,
        node_names: List[str],
        state_variables: Dict[str, List[str]],
        output_map: Dict[str, str],
        has_delays: bool,
        dt: float,
        simulation_length: float,
        any_multirate: bool,
        subnet_meta: List[Dict[str, Any]],
        stim_specs: List[Dict[str, Any]],
        node_template_name: Optional[str],
        path: Optional[Path] = None,
    ) -> "PyRatesExport":
        obj = super().__new__(cls, yaml_text)
        obj.yaml_doc = yaml_doc
        obj.python = python_text
        obj.circuit_name = circuit_name
        obj.node_names = list(node_names)
        obj.state_variables = {k: list(v) for k, v in state_variables.items()}
        obj.output_map = dict(output_map)
        obj.has_delays = bool(has_delays)
        obj.dt = float(dt)
        obj.simulation_length = float(simulation_length)
        obj.any_multirate = bool(any_multirate)
        obj._subnet_meta = subnet_meta
        obj._stim_specs = stim_specs
        obj._node_template_name = node_template_name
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
            target = Path.cwd() / f"{self.circuit_name}.yaml"
            if target.exists() and not overwrite:
                raise FileExistsError(f"{target} already exists (pass overwrite=True to replace)")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(self.yaml, encoding="utf-8")
            self.path = target
            return target

        written: Optional[Path] = None
        if yaml_path is not None:
            yp = Path(yaml_path)
            if yp.exists() and not overwrite:
                raise FileExistsError(f"{yp} already exists (pass overwrite=True to replace)")
            yp.parent.mkdir(parents=True, exist_ok=True)
            if yp.suffix.lower() == ".py" and python_path is None:
                yp.write_text(self.python, encoding="utf-8")
            else:
                yp.write_text(self.yaml, encoding="utf-8")
            written = yp
            self.path = yp
        if python_path is not None:
            pp = Path(python_path)
            if pp.exists() and not overwrite:
                raise FileExistsError(f"{pp} already exists (pass overwrite=True to replace)")
            pp.parent.mkdir(parents=True, exist_ok=True)
            pp.write_text(self.python, encoding="utf-8")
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
        OperatorTemplate = pyrates.OperatorTemplate
        NodeTemplate = pyrates.NodeTemplate
        CircuitTemplate = pyrates.CircuitTemplate

        op_objs: Dict[str, Any] = {}
        node_objs: Dict[str, Any] = {}
        circuit_obj = None

        for tname, spec in self.yaml_doc.items():
            base = spec["base"]
            if base == "OperatorTemplate":
                op_objs[tname] = OperatorTemplate(
                    name=tname,
                    equations=list(spec["equations"]),
                    variables=dict(spec["variables"]),
                )
            elif base == "NodeTemplate":
                ops = [op_objs[o] for o in spec["operators"]]
                node_objs[tname] = NodeTemplate(name=tname, operators=ops)
            elif base == "CircuitTemplate":
                nodes = {k: node_objs[v] for k, v in spec["nodes"].items()}
                edges = [tuple(e) for e in spec.get("edges", [])]
                circuit_obj = CircuitTemplate(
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
        T = float(self.simulation_length if simulation_time is None else simulation_time)
        n_steps = int(round(T / dt))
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
        T = float(self.simulation_length if simulation_time is None else simulation_time)
        samp = dt if sampling_step_size is None else float(sampling_step_size)
        if solver is None:
            solver = "euler" if self.has_delays else "scipy"
        if inputs is None and self._stim_specs:
            inputs = self.build_inputs(simulation_time=T, step_size=dt)

        circuit = self.to_circuit()
        run_kwargs: Dict[str, Any] = dict(
            simulation_time=T,
            step_size=dt,
            sampling_step_size=samp,
            solver=solver,
            outputs=self.output_map,
            vectorize=False,
            in_place=False,
            verbose=False,
        )
        if solver != "scipy":
            run_kwargs.setdefault("float_precision", "float64")
        if inputs:
            run_kwargs["inputs"] = inputs
        run_kwargs.update(kwargs)

        df = circuit.run(**run_kwargs)
        times = np.asarray(df.index.to_numpy(), dtype=np.float64)
        n_t = times.shape[0]

        per_subnet: Dict[str, np.ndarray] = {}
        for sm in self._subnet_meta:
            n_sv = len(sm["svars"])
            n_n = sm["n_nodes"]
            arr = np.empty((n_t, n_sv, n_n, 1), dtype=np.float64)
            for ni in range(n_n):
                for svi in range(n_sv):
                    col_key = sm["out_keys"][ni][svi]
                    arr[:, svi, ni, 0] = np.asarray(df[col_key].to_numpy(), dtype=np.float64)
            per_subnet[sm["name"]] = arr

        same_svar_count = len({len(sm["svars"]) for sm in self._subnet_meta}) == 1
        if as_dict or not same_svar_count:
            return times, per_subnet
        if len(self._subnet_meta) == 1:
            return times, per_subnet[self._subnet_meta[0]["name"]]
        concat = np.concatenate([per_subnet[sm["name"]] for sm in self._subnet_meta], axis=2)
        return times, concat


# ===========================================================================
# Python script emitter for PyRatesExport.python
# ===========================================================================

def _emit_python_script(
    yaml_doc: Dict[str, Any],
    circuit_name: str,
    output_map: Dict[str, str],
    dt: float,
    simulation_length: float,
    has_delays: bool,
) -> str:
    lines: List[str] = [
        f'"""Standalone PyRates template exported from TVB ({circuit_name})."""',
        "",
        "from pyrates import CircuitTemplate, NodeTemplate, OperatorTemplate",
        "",
        f"CIRCUIT_NAME = {circuit_name!r}",
        f"DT = {_fmt_float(dt)}",
        f"SIMULATION_TIME = {_fmt_float(simulation_length)}",
        f"DEFAULT_SOLVER = {'euler' if has_delays else 'scipy'!r}",
        f"OUTPUT_MAP = {output_map!r}",
        "",
        "",
        "def build_circuit() -> CircuitTemplate:",
    ]

    op_vars: Dict[str, str] = {}
    node_vars: Dict[str, str] = {}
    for tname, spec in yaml_doc.items():
        base = spec["base"]
        if base == "OperatorTemplate":
            var_id = f"op_{tname}"
            op_vars[tname] = var_id
            lines.append(f"    {var_id} = OperatorTemplate(")
            lines.append(f"        name={tname!r},")
            lines.append("        equations=[")
            for eq in spec["equations"]:
                lines.append(f"            {eq!r},")
            lines.append("        ],")
            lines.append("        variables={")
            for vk, vv in spec["variables"].items():
                lines.append(f"            {vk!r}: {vv!r},")
            lines.append("        },")
            lines.append("    )")
        elif base == "NodeTemplate":
            var_id = f"node_{tname}"
            node_vars[tname] = var_id
            ops_list = ", ".join(op_vars[o] for o in spec["operators"])
            lines.append(f"    {var_id} = NodeTemplate(name={tname!r}, operators=[{ops_list}])")
        elif base == "CircuitTemplate":
            lines.append("    return CircuitTemplate(")
            lines.append(f"        name={tname!r},")
            lines.append("        nodes={")
            for nk, nv in spec["nodes"].items():
                lines.append(f"            {nk!r}: {node_vars[nv]},")
            lines.append("        },")
            edges = spec.get("edges", [])
            if edges:
                lines.append("        edges=[")
                for e in edges:
                    lines.append(f"            {tuple(e)!r},")
                lines.append("        ],")
            lines.append("    )")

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
        "    )",
        "    print(results.tail())",
        "",
    ])
    return "\n".join(lines)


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

    # Validate unsupported features explicitly (never silently approximate)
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

    circuit_name = (
        re.sub(r"[^0-9A-Za-z_]", "_", str(name)).strip("_")
        if name
        else derive_model_stem(ir, prefix="", suffix="circuit")
    )
    if not circuit_name or circuit_name[0].isdigit():
        circuit_name = f"tvb_{circuit_name}"

    # Determine which state variables of each (sub_idx, node_idx) leave on DELAYED edges.
    # PyRates attaches one delay buffer per OperatorTemplate on a node, so if a single
    # TVB node sends >= 2 distinct state variables along delayed edges, we split the
    # extra delayed state variable(s) into partner NodeTemplates connected at zero delay.
    delayed_out_svars: Dict[Tuple[int, int], List[int]] = {}
    all_out_svars: Dict[Tuple[int, int], List[int]] = {}
    any_delays = False

    for proj in projs:
        W = proj["W"]
        has_d = proj["L"] is not None and proj["cv"] is not None and np.any(proj["D_used"] > 0)
        if has_d:
            any_delays = True
        src_si = proj["src"]["idx"]
        D_used = proj["D_used"]
        n_tgt, n_src = W.shape
        for ch_src_cvars, _tc, _tsc, _ts in proj["channels"]:
            for j in range(n_src):
                col = W[:, j]
                nz = np.flatnonzero(col)
                if nz.size == 0:
                    continue
                key = (src_si, j)
                al = all_out_svars.setdefault(key, [])
                for sc in ch_src_cvars:
                    if sc not in al:
                        al.append(sc)
                if has_d and np.any(D_used[nz, j] > 0):
                    dl = delayed_out_svars.setdefault(key, [])
                    for sc in ch_src_cvars:
                        if sc not in dl:
                            dl.append(sc)

    # Pre-plan safe variable names and PyRates node/operator layout per (sub_idx, node_idx).
    # For each TVB node (si, ni):
    #   primary_svar: first delayed outgoing svar (or first outgoing svar, or 0)
    #   extra_delayed_svars: any additional delayed outgoing svars (each gets its own partner node)
    node_layout: Dict[Tuple[int, int], Dict[str, Any]] = {}
    multi_sub = len(subs) > 1

    for si, sub in enumerate(subs):
        used_base: Set[str] = set()
        sv_safe = [_sanitize_ident(sv, "sv", used_base) for sv in sub["svars"]]
        ct_safe = [_sanitize_ident(ct, "c", used_base) for ct in sub["coupling_terms"]]
        pm_safe: Dict[str, str] = {}
        for pname, _pval, _chg in sub["params"]:
            pm_safe[pname] = _sanitize_ident(pname, "p", used_base)
        const_safe: Dict[str, str] = {}
        for cname in sub["consts"]:
            const_safe[cname] = _sanitize_ident(cname, "k", used_base)
        inter_safe: Dict[str, str] = {}
        for iname, _iexpr in sub["intermediates"]:
            inter_safe[iname] = _sanitize_ident(iname, "tmp", used_base)

        rename_base: Dict[str, str] = {}
        for orig, safe in zip(sub["svars"], sv_safe):
            rename_base[orig] = safe
        for orig, safe in zip(sub["coupling_terms"], ct_safe):
            rename_base[orig] = safe
        rename_base.update(pm_safe)
        rename_base.update(const_safe)
        rename_base.update(inter_safe)

        sn_prefix = camel_to_snake(sub["orig_name"]) if multi_sub else MODEL_SHORT_TAGS.get(
            sub["model"], camel_to_snake(sub["model"])
        )
        if not sn_prefix or sn_prefix[0].isdigit():
            sn_prefix = f"sn{si}"

        for ni in range(sub["n"]):
            key = (si, ni)
            d_svs = delayed_out_svars.get(key, [])
            a_svs = all_out_svars.get(key, [])
            primary_sv = d_svs[0] if d_svs else (a_svs[0] if a_svs else 0)
            extra_svs = [sv_i for sv_i in d_svs[1:] if sv_i != primary_sv]

            main_node = f"{sn_prefix}" if (not multi_sub and sub["n"] == 1) else f"{sn_prefix}_{ni}"
            main_op = f"{main_node}_op"
            svar_endpoint: Dict[int, Tuple[str, str, str]] = {}
            for sv_i in range(len(sub["svars"])):
                if sv_i in extra_svs:
                    pnode = f"{main_node}_{sv_safe[sv_i]}"
                    pop = f"{pnode}_op"
                    svar_endpoint[sv_i] = (pnode, pop, sv_safe[sv_i])
                else:
                    svar_endpoint[sv_i] = (main_node, main_op, sv_safe[sv_i])

            node_layout[key] = dict(
                main_node=main_node,
                main_op=main_op,
                primary_sv=primary_sv,
                extra_svs=extra_svs,
                svar_endpoint=svar_endpoint,
                sv_safe=sv_safe,
                ct_safe=ct_safe,
                pm_safe=pm_safe,
                const_safe=const_safe,
                inter_safe=inter_safe,
                rename_base=rename_base,
                used_base=set(used_base),
            )

    # Assemble incoming projections per target TVB node (tgt_si, tgt_ni) and coupling slot tc
    incoming_by_node: Dict[Tuple[int, int], Dict[int, List[Tuple[int, int, Dict[str, Any], Tuple[Any, ...]]]]] = {}
    for p_idx, proj in enumerate(projs):
        tgt_si = proj["tgt"]["idx"]
        W = proj["W"]
        for ch_idx, ch in enumerate(proj["channels"]):
            _src_cvars, tc, _tsc, _ts = ch
            for ti in range(W.shape[0]):
                if np.count_nonzero(W[ti, :]):
                    incoming_by_node.setdefault((tgt_si, ti), {}).setdefault(tc, []).append(
                        (p_idx, ch_idx, proj, ch)
                    )

    yaml_doc: Dict[str, Any] = {}
    circuit_nodes: Dict[str, str] = {}
    circuit_edges: List[List[Any]] = []
    output_map: Dict[str, str] = {}
    state_variables: Dict[str, List[str]] = {}
    subnet_meta: List[Dict[str, Any]] = []
    stim_specs: List[Dict[str, Any]] = []
    canonical_node_names: List[str] = []

    # Cache identical (equations, variables) OperatorTemplates to keep YAML compact
    op_dedup: Dict[Tuple[Tuple[str, ...], Tuple[Tuple[str, Any], ...]], str] = {}
    node_dedup: Dict[Tuple[str, ...], str] = {}

    def _register_op(preferred: str, eqs: List[str], variables: Dict[str, Any]) -> str:
        sig = (tuple(eqs), tuple((k, repr(v)) for k, v in variables.items()))
        if sig in op_dedup:
            return op_dedup[sig]
        op_name = preferred
        k = 1
        while op_name in yaml_doc:
            op_name = f"{preferred}_{k}"
            k += 1
        yaml_doc[op_name] = {
            "base": "OperatorTemplate",
            "equations": list(eqs),
            "variables": dict(variables),
        }
        op_dedup[sig] = op_name
        return op_name

    def _register_node(preferred: str, ops: Sequence[str]) -> str:
        sig = tuple(ops)
        if sig in node_dedup:
            return node_dedup[sig]
        nt_name = preferred
        k = 1
        while nt_name in yaml_doc:
            nt_name = f"{preferred}_{k}"
            k += 1
        yaml_doc[nt_name] = {
            "base": "NodeTemplate",
            "operators": list(ops),
        }
        node_dedup[sig] = nt_name
        return nt_name

    # Build OperatorTemplates, NodeTemplates, and Circuit edges for every TVB node
    for si, sub in enumerate(subs):
        ic_sub = np.asarray(ics[si], dtype=np.float64)
        sm_out_keys: List[List[str]] = []

        # Collect stimuli specs for this subnet (target paths populated per node)
        mosaic_stim_targets: List[List[Tuple[str, float]]] = [[] for _ in sub["stimuli"]]
        state_stim_targets: List[List[Tuple[str, float]]] = [[] for _ in sub["state_stimuli"]]

        for ni in range(sub["n"]):
            key = (si, ni)
            lay = node_layout[key]
            used = set(lay["used_base"])
            sv_safe = lay["sv_safe"]
            ct_safe = lay["ct_safe"]
            rename = dict(lay["rename_base"])
            extra_svs: List[int] = lay["extra_svs"]
            primary_sv: int = lay["primary_sv"]
            main_node = lay["main_node"]
            canonical_node_names.append(main_node)

            # Build scalar constant environment for this node (used for constant `where` folding)
            const_env: Dict[str, float] = {}
            node_params_safe: Dict[str, float] = {}
            for pname, pval, _chg in sub["params"]:
                v = _node_param_value(pval, ni)
                const_env[pname] = v
                node_params_safe[lay["pm_safe"][pname]] = v
            for cname, cval in sub["consts"].items():
                const_env[cname] = float(cval)
                node_params_safe[lay["const_safe"][cname]] = float(cval)

            # Build coupling equations & input ports for each coupling slot tc
            ct_eqs: List[str] = []
            ct_input_vars: Dict[str, Any] = {}
            pending_edges_for_main: List[Tuple[str, str, float, float]] = []

            node_inc = incoming_by_node.get(key, {})
            for tc, ct_name in enumerate(ct_safe):
                slot_terms: List[str] = []
                for p_idx, ch_idx, proj, ch in node_inc.get(tc, ()):
                    src_cvars, _tc, tgt_svar, tgt_scale = ch
                    cfun = proj["cfun"]
                    W = proj["W"]
                    D_used = proj["D_used"]
                    has_d = proj["L"] is not None and proj["cv"] is not None
                    src_si = proj["src"]["idx"]
                    src_dt = float(proj["src"]["dt"])
                    total_scale = float(proj["scale"]) * float(tgt_scale)

                    nz_cols = np.flatnonzero(W[ni, :])
                    if nz_cols.size == 0:
                        continue

                    if not cfun["has_pre"] or cfun["kind"] == "Difference":
                        in_var = _sanitize_ident(f"in_p{p_idx}_c{ch_idx}", "in", used)
                        ct_input_vars[in_var] = "input(0.0)"
                        sc = src_cvars[0]
                        for j in nz_cols:
                            w_ij = float(W[ni, j])
                            d_ms = float(D_used[ni, j] * src_dt) if (has_d and D_used[ni, j] > 0) else 0.0
                            s_node, s_op, s_sv = node_layout[(src_si, int(j))]["svar_endpoint"][sc]
                            pending_edges_for_main.append(
                                (f"{s_node}/{s_op}/{s_sv}", in_var, w_ij, d_ms)
                            )
                        sum_expr = in_var
                        if cfun["kind"] == "Difference":
                            row_sum = float(np.sum(W[ni, nz_cols]))
                            xi_safe = sv_safe[tgt_svar]
                            sum_expr = f"({in_var} - {_fmt_float(row_sum)} * {xi_safe})"
                        post_e = _post_coupling_expr(cfun, sum_expr)
                        if not math.isclose(total_scale, 1.0, rel_tol=0.0, abs_tol=0.0):
                            post_e = f"({_fmt_float(total_scale)} * ({post_e}))"
                        slot_terms.append(post_e)
                    else:
                        # Nonlinear pre-coupling: one unweighted delayed edge per nonzero source
                        pre_terms: List[str] = []
                        xi_safe = sv_safe[tgt_svar] if cfun.get("needs_xi") else None
                        for j in nz_cols:
                            w_ij = float(W[ni, j])
                            d_ms = float(D_used[ni, j] * src_dt) if (has_d and D_used[ni, j] > 0) else 0.0
                            j_in_vars: List[str] = []
                            for sk_i, sc in enumerate(src_cvars):
                                in_v = _sanitize_ident(
                                    f"in_p{p_idx}_c{ch_idx}_s{sk_i}_j{int(j)}", "in", used
                                )
                                ct_input_vars[in_v] = "input(0.0)"
                                s_node, s_op, s_sv = node_layout[(src_si, int(j))]["svar_endpoint"][sc]
                                pending_edges_for_main.append(
                                    (f"{s_node}/{s_op}/{s_sv}", in_v, 1.0, d_ms)
                                )
                                j_in_vars.append(in_v)
                            pe = _pre_coupling_expr(cfun, j_in_vars, xi_safe)
                            pre_terms.append(f"({_fmt_float(w_ij)} * ({pe}))")
                        sum_pre = " + ".join(pre_terms)
                        post_e = _post_coupling_expr(cfun, sum_pre)
                        if not math.isclose(total_scale, 1.0, rel_tol=0.0, abs_tol=0.0):
                            post_e = f"({_fmt_float(total_scale)} * ({post_e}))"
                        slot_terms.append(post_e)

                # Mosaic coupling-slot stimuli
                for st_i, st in enumerate(sub["stimuli"]):
                    if tc in st["target_slots"]:
                        w_sp = float(st["spatial"][ni]) * float(st["scale"])
                        if not math.isclose(w_sp, 0.0, abs_tol=0.0):
                            st_var = _sanitize_ident(f"stim_m{st_i}_c{tc}", "stim", used)
                            ct_input_vars[st_var] = "input(0.0)"
                            slot_terms.append(st_var)
                            mosaic_stim_targets[st_i].append((main_node, st_var, w_sp))

                if slot_terms:
                    ct_eqs.append(f"{ct_name} = {' + '.join(slot_terms)}")
                    ct_input_vars[ct_name] = "variable"
                else:
                    ct_input_vars[ct_name] = 0.0

            # Classic state-derivative stimuli
            state_stim_add: Dict[int, List[str]] = {}
            for st_i, st in enumerate(sub["state_stimuli"]):
                w_sp = float(st["spatial"][ni])
                if not math.isclose(w_sp, 0.0, abs_tol=0.0):
                    st_var = _sanitize_ident(f"stim_s{st_i}", "stim", used)
                    ct_input_vars[st_var] = "input(0.0)"
                    for sv_idx in st["stvars"]:
                        state_stim_add.setdefault(sv_idx, []).append(st_var)
                    state_stim_targets[st_i].append((main_node, st_var, w_sp))

            # Build model equations (either NeuralODE MLP or stock dfun expressions)
            inter_eqs: List[str] = []
            inter_vars: Dict[str, Any] = {}
            rhs_by_sv: Dict[str, str] = {}

            if sub["nn"] is not None:
                nn_eqs, nn_vars, rhs_by_sv = _neural_ode_equations(
                    sub["nn"], ni, sv_safe, ct_safe, used
                )
                inter_eqs.extend(nn_eqs)
                inter_vars.update(nn_vars)
            else:
                helpers = sub["helpers"]
                for iname, iexpr in sub["intermediates"]:
                    inlined = inline_dfun_helpers(iexpr, helpers)
                    pr_expr = _py_expr_to_pyrates(inlined, rename, const_env)
                    safe_i = lay["inter_safe"][iname]
                    inter_eqs.append(f"{safe_i} = {pr_expr}")
                    inter_vars[safe_i] = "variable"
                for sv_orig, sv_s in zip(sub["svars"], sv_safe):
                    inlined = inline_dfun_helpers(sub["dfuns"][sv_orig], helpers)
                    rhs_by_sv[sv_s] = _py_expr_to_pyrates(inlined, rename, const_env)

            # Add classic state-derivative stimuli into target state variable RHS
            for sv_idx, st_vars in state_stim_add.items():
                sv_s = sv_safe[sv_idx]
                rhs_by_sv[sv_s] = f"({rhs_by_sv[sv_s]}) + {' + '.join(st_vars)}"

            # Partition equations between main_node (primary_sv + non-extra svars) and
            # any partner nodes (one per extra delayed outgoing state variable).
            main_sv_indices = [k for k in range(len(sub["svars"])) if k not in extra_svs]
            main_eqs: List[str] = []
            main_vars: Dict[str, Any] = {}
            main_eqs.extend(ct_eqs)
            main_eqs.extend(inter_eqs)

            for sv_idx in main_sv_indices:
                sv_s = sv_safe[sv_idx]
                main_eqs.append(f"d/dt * {sv_s} = {rhs_by_sv[sv_s]}")

            # Populate variables dict for main operator
            for sv_idx in main_sv_indices:
                sv_s = sv_safe[sv_idx]
                ic_val = _fmt_float(ic_sub[sv_idx, ni, 0])
                if sv_idx == primary_sv:
                    main_vars[sv_s] = f"output({ic_val})"
                else:
                    main_vars[sv_s] = f"variable({ic_val})"

            # Any extra_sv referenced in main_eqs becomes a uniquely named input on main_node
            main_free: Set[str] = set()
            for eq in main_eqs:
                rhs_part = eq.split("=", 1)[1]
                main_free |= _free_names_in_expr(rhs_part)

            main_local_in_edges: List[Tuple[int, str]] = []
            main_partner_rename: Dict[str, str] = {}
            for ex_idx in extra_svs:
                ex_s = sv_safe[ex_idx]
                if ex_s in main_free:
                    in_port = _sanitize_ident(f"{ex_s}_in", "in", used)
                    main_partner_rename[ex_s] = in_port
                    main_vars[in_port] = "input(0.0)"
                    main_local_in_edges.append((ex_idx, in_port))
            if main_partner_rename:
                rewritten_main_eqs: List[str] = []
                for eq in main_eqs:
                    lhs_p, rhs_p = eq.split("=", 1)
                    rhs_new = _py_expr_to_pyrates(rhs_p.strip(), main_partner_rename, {})
                    rewritten_main_eqs.append(f"{lhs_p.strip()} = {rhs_new}")
                main_eqs = rewritten_main_eqs

            for k, v in ct_input_vars.items():
                if k in main_free or k in ct_safe or str(v).startswith("input"):
                    main_vars[k] = v
            for k, v in inter_vars.items():
                main_vars[k] = v
            for k, v in node_params_safe.items():
                if k in main_free:
                    main_vars[k] = float(v)

            op_name_main = _register_op(f"{lay['main_op']}", main_eqs, main_vars)
            nt_name_main = _register_node(f"{main_node}_tpl", [op_name_main])
            circuit_nodes[main_node] = nt_name_main

            # Update actual op name in svar_endpoint for main svars
            for sv_idx in main_sv_indices:
                lay["svar_endpoint"][sv_idx] = (main_node, op_name_main, sv_safe[sv_idx])

            # Register partner nodes for any extra delayed outgoing state variables
            partner_local_in_edges: List[Tuple[str, str, int, str]] = []
            for ex_idx in extra_svs:
                ex_s = sv_safe[ex_idx]
                pnode, pop_pref, _ = lay["svar_endpoint"][ex_idx]
                ex_rhs = rhs_by_sv[ex_s]
                p_eqs = []
                p_vars: Dict[str, Any] = {ex_s: f"output({_fmt_float(ic_sub[ex_idx, ni, 0])})"}

                # Include any intermediates / coupling terms referenced by ex_rhs
                ex_free = _free_names_in_expr(ex_rhs)
                if any(ct in ex_free for ct in ct_safe) or any(iv in ex_free for iv in inter_vars):
                    # Copy needed coupling / intermediate equations into partner if referenced
                    for ieq in ct_eqs + inter_eqs:
                        lhs_v = ieq.split("=", 1)[0].strip()
                        if lhs_v in ex_free:
                            p_eqs.append(ieq)
                            p_vars[lhs_v] = "variable"
                            ex_free |= _free_names_in_expr(ieq.split("=", 1)[1])

                p_eqs.append(f"d/dt * {ex_s} = {ex_rhs}")
                p_used = set(used)
                p_in_rename: Dict[str, str] = {}
                for sv_idx2, sv_s2 in enumerate(sv_safe):
                    if sv_idx2 != ex_idx and sv_s2 in ex_free:
                        in_port = _sanitize_ident(f"{sv_s2}_in", "in", p_used)
                        p_in_rename[sv_s2] = in_port
                        p_vars[in_port] = "input(0.0)"
                        partner_local_in_edges.append((pnode, in_port, sv_idx2, sv_s2))
                if p_in_rename:
                    rewritten_p_eqs: List[str] = []
                    for peq in p_eqs:
                        lhs_p, rhs_p = peq.split("=", 1)
                        rhs_new = _py_expr_to_pyrates(rhs_p.strip(), p_in_rename, {})
                        rewritten_p_eqs.append(f"{lhs_p.strip()} = {rhs_new}")
                    p_eqs = rewritten_p_eqs
                for k, v in node_params_safe.items():
                    if k in ex_free:
                        p_vars[k] = float(v)
                for k, v in ct_input_vars.items():
                    if k in ex_free and k not in p_vars:
                        p_vars[k] = v

                op_name_p = _register_op(pop_pref, p_eqs, p_vars)
                nt_name_p = _register_node(f"{pnode}_tpl", [op_name_p])
                circuit_nodes[pnode] = nt_name_p
                lay["svar_endpoint"][ex_idx] = (pnode, op_name_p, ex_s)

            # Store pending edges + intra-pair zero-delay edges to resolve after all endpoints finalized
            lay["_pending_edges"] = (op_name_main, pending_edges_for_main)
            lay["_main_local_in_edges"] = (op_name_main, main_local_in_edges)
            lay["_partner_local_in_edges"] = partner_local_in_edges

            # Record outputs for this TVB node (in original TVB svar order)
            node_out_keys: List[str] = []
            for sv_idx, sv_orig in enumerate(sub["svars"]):
                ep_node, ep_op, ep_sv = lay["svar_endpoint"][sv_idx]
                out_key = f"{main_node}_{sv_orig}"
                output_map[out_key] = f"{ep_node}/{ep_op}/{ep_sv}"
                node_out_keys.append(out_key)
            sm_out_keys.append(node_out_keys)
            state_variables[main_node] = list(sub["svars"])

        subnet_meta.append(dict(
            name=sub["orig_name"],
            svars=list(sub["svars"]),
            n_nodes=sub["n"],
            out_keys=sm_out_keys,
        ))

        # Finalize stimulus specs with resolved operator names
        for st_i, st in enumerate(sub["stimuli"]):
            resolved_tgts = []
            for mnode, st_var, w_sp in mosaic_stim_targets[st_i]:
                # Look up main op name for mnode
                for ni in range(sub["n"]):
                    if node_layout[(si, ni)]["main_node"] == mnode:
                        op_m = node_layout[(si, ni)]["_pending_edges"][0]
                        resolved_tgts.append((f"{mnode}/{op_m}/{st_var}", w_sp))
                        break
            if resolved_tgts:
                stim_specs.append(dict(
                    expr=st["expr"],
                    params=dict(st["params"]),
                    targets=resolved_tgts,
                ))
        for st_i, st in enumerate(sub["state_stimuli"]):
            resolved_tgts = []
            for mnode, st_var, w_sp in state_stim_targets[st_i]:
                for ni in range(sub["n"]):
                    if node_layout[(si, ni)]["main_node"] == mnode:
                        op_m = node_layout[(si, ni)]["_pending_edges"][0]
                        resolved_tgts.append((f"{mnode}/{op_m}/{st_var}", w_sp))
                        break
            if resolved_tgts:
                stim_specs.append(dict(
                    expr=st["expr"],
                    params=dict(st["params"]),
                    targets=resolved_tgts,
                ))

    # Second pass: resolve all circuit edges using finalized deduplicated operator names
    # (note: pending_edges stored preliminary source op names; re-resolve from node_layout)
    for si, sub in enumerate(subs):
        for ni in range(sub["n"]):
            lay = node_layout[(si, ni)]
            main_node = lay["main_node"]
            op_main, _ = lay["_pending_edges"]

            # Local zero-delay edges between main_node and partner nodes
            for ex_idx, ex_s in lay["_main_local_in_edges"][1]:
                s_node, s_op, s_sv = lay["svar_endpoint"][ex_idx]
                circuit_edges.append([
                    f"{s_node}/{s_op}/{s_sv}",
                    f"{main_node}/{op_main}/{ex_s}",
                    None,
                    {"weight": 1.0},
                ])
            for pnode, in_sv, src_sv_idx, _ in lay["_partner_local_in_edges"]:
                s_node, s_op, s_sv = lay["svar_endpoint"][src_sv_idx]
                # Find partner's finalized op name
                p_op = None
                for ex_idx in lay["extra_svs"]:
                    if lay["svar_endpoint"][ex_idx][0] == pnode:
                        p_op = lay["svar_endpoint"][ex_idx][1]
                        break
                assert p_op is not None
                circuit_edges.append([
                    f"{s_node}/{s_op}/{s_sv}",
                    f"{pnode}/{p_op}/{in_sv}",
                    None,
                    {"weight": 1.0},
                ])

    # Re-emit inter-node projection edges with finalized source/target op names
    # Map old preliminary op name -> finalized op name via svar_endpoint
    prelim_to_final: Dict[Tuple[str, str], Tuple[str, str, str]] = {}
    for (si, ni), lay in node_layout.items():
        for sv_i, (enode, eop, esv) in lay["svar_endpoint"].items():
            # Preliminary node name was enode, preliminary svar was esv
            prelim_to_final[(enode, esv)] = (enode, eop, esv)

    for si, sub in enumerate(subs):
        for ni in range(sub["n"]):
            lay = node_layout[(si, ni)]
            main_node = lay["main_node"]
            op_main, pend = lay["_pending_edges"]
            for src_path_prelim, tgt_in_var, weight, delay_ms in pend:
                sparts = src_path_prelim.split("/")
                s_node, s_sv = sparts[0], sparts[2]
                fn, fo, fsv = prelim_to_final[(s_node, s_sv)]
                edge_meta: Dict[str, Any] = {"weight": float(weight)}
                if delay_ms > 0.0:
                    edge_meta["delay"] = float(delay_ms)
                circuit_edges.append([
                    f"{fn}/{fo}/{fsv}",
                    f"{main_node}/{op_main}/{tgt_in_var}",
                    None,
                    edge_meta,
                ])

    circuit_spec: Dict[str, Any] = {
        "base": "CircuitTemplate",
        "nodes": circuit_nodes,
    }
    if circuit_edges:
        circuit_spec["edges"] = circuit_edges
    yaml_doc[circuit_name] = circuit_spec

    yaml_text = _dump_yaml(yaml_doc)
    sim_dt = float(ir["dt0"])
    sim_len = float(ir["n_steps"] * sim_dt) if ir["n_steps"] > 0 else float(100.0 * sim_dt)
    python_text = _emit_python_script(
        yaml_doc,
        circuit_name=circuit_name,
        output_map=output_map,
        dt=sim_dt,
        simulation_length=sim_len,
        has_delays=any_delays,
    )

    single_node_tpl = (
        next(iter(circuit_nodes.values()))
        if len(circuit_nodes) == 1 and len(canonical_node_names) == 1
        else None
    )

    exp = PyRatesExport(
        yaml_text,
        yaml_doc=yaml_doc,
        python_text=python_text,
        circuit_name=circuit_name,
        node_names=canonical_node_names,
        state_variables=state_variables,
        output_map=output_map,
        has_delays=any_delays,
        dt=sim_dt,
        simulation_length=sim_len,
        any_multirate=bool(ir["any_multirate"]),
        subnet_meta=subnet_meta,
        stim_specs=stim_specs,
        node_template_name=single_node_tpl,
    )
    if path is not None:
        exp.save(path)
    return exp


__all__ = [
    "PyRatesExport",
    "has_pyrates",
    "to_pyrates",
]
