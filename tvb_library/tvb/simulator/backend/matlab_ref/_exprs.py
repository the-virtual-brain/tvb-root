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

"""MATLAB/Octave AST expression translation and matrix literal formatting helpers."""

from __future__ import annotations

import ast
import math
import re
from typing import AbstractSet, Any, Dict, Optional, Set, Tuple

import numpy as np


_MATLAB_KEYWORDS = frozenset({
    "break", "case", "catch", "classdef", "continue", "else", "elseif", "end",
    "for", "function", "global", "if", "otherwise", "parfor", "persistent",
    "return", "spmd", "switch", "try", "while",
})

_MATLAB_RESERVED = _MATLAB_KEYWORDS | frozenset({
    "DATA", "DT0", "INITIAL_STATE", "MAX_DELAY", "N_STEPS",
    "LEGACY_BOLD_HRF_SHIFT", "LEGACY_OFFTICK_MT_DISCARD",
    "Inf", "NaN", "true", "false",
    "step", "pad", "obs", "c_obs", "n_steps", "initial_state", "out_mat",
    "trajs", "outs", "local_outs", "saved", "script_dir",
    "euler_step", "heun_step", "rk4_step", "identity_step",
    "gather_delay", "gather_cross_dt", "gather_substep", "gather_per_stage",
    "pool_to_rois", "observe", "observe_coupling", "tvb_where",
    "mt_init", "mt_u32", "mt_randn", "philox_normal",
    "exp", "log", "sqrt", "tanh", "sin", "cos", "pi",
    "abs", "min", "max", "mod", "floor", "ceil", "round", "sign",
})

_UNARY_PASS_FUNCS = frozenset({
    "exp", "log", "sqrt", "tanh", "sin", "cos", "abs", "sign",
    "expm1", "log1p", "floor", "ceil", "round", "asin", "acos", "atan",
    "sinh", "cosh", "real",
})

_NP_FUNC_MAP = {
    "arcsin": "asin",
    "arccos": "acos",
    "arctan": "atan",
    "arctan2": "atan2",
    "rint": "round",
    "minimum": "min",
    "maximum": "max",
}

_NP_CONST_MAP = {
    "pi": "pi",
    "e": "exp(1)",
    "inf": "Inf",
    "nan": "NaN",
}

_NUMPY_MATH_MODS = ("np", "numpy", "math")


def sanitize_matlab_ident(raw_name: str, used: Set[str]) -> str:
    """Return a unique, MATLAB/Octave-valid identifier for ``raw_name``."""
    cand = re.sub(r"\W", "_", str(raw_name), flags=re.ASCII).lstrip("_")
    if not cand or cand[0].isdigit():
        cand = f"sn_{cand}"
    if cand in _MATLAB_RESERVED:
        cand = f"{cand}_"
    base = cand
    suffix = 1
    while cand in used or cand in _MATLAB_RESERVED:
        cand = f"{base}_{suffix}"
        suffix += 1
    used.add(cand)
    return cand


def validate_matlab_filename_ident(stem: str) -> None:
    """Validate that a ``.m`` file stem is a valid MATLAB function identifier."""
    if not stem or not re.match(r"^[A-Za-z]\w*$", stem, flags=re.ASCII) or stem in _MATLAB_KEYWORDS:
        raise ValueError(
            f"MATLAB/Octave function file stem {stem!r} must start with a letter, "
            "contain only letters/digits/underscores, and not be a MATLAB keyword"
        )


def fmt_matlab_num(v: Any, kind: str = "f") -> str:
    """Format a scalar number cleanly for MATLAB/Octave source."""
    if kind in "iu":
        return str(int(v))
    f = float(v)
    if np.isnan(f):
        return "NaN"
    if np.isposinf(f):
        return "Inf"
    if np.isneginf(f):
        return "-Inf"
    if math.isclose(f, 0.0, abs_tol=0.0):
        return "0.0"
    return repr(f)


def fmt_matlab_col(arr: np.ndarray) -> str:
    """Format a 1-D vector as a MATLAB column vector literal."""
    a = np.asarray(arr).ravel()
    kind = a.dtype.kind
    return "[" + "; ".join(fmt_matlab_num(v, kind) for v in a) + "]"


def fmt_matlab_mat(arr: np.ndarray, indent: int = 4) -> str:
    """Format a 1-D, 2-D, or 3-D array as a readable MATLAB/Octave literal."""
    a = np.asarray(arr)
    kind = a.dtype.kind
    if a.ndim == 0 or (a.ndim == 1 and a.size == 1):
        return fmt_matlab_num(a.ravel()[0], kind)
    if a.ndim == 1:
        return fmt_matlab_col(a)
    if a.ndim == 2:
        if a.shape[1] == 1:
            return fmt_matlab_col(a)
        rows = [", ".join(fmt_matlab_num(v, kind) for v in row) for row in a]
        if sum(len(r) for r in rows) < 76:
            return "[" + "; ".join(rows) + "]"
        pad = " " * indent
        close_pad = " " * max(indent - 4, 0)
        return "[\n" + ";\n".join(pad + r for r in rows) + f"\n{close_pad}]"
    if a.ndim == 3:
        if a.shape[2] == 1:
            return fmt_matlab_mat(a[..., 0], indent=indent)
        slices = [fmt_matlab_mat(a[:, :, k], indent=indent) for k in range(a.shape[2])]
        return f"cat(3, {', '.join(slices)})"
    raise NotImplementedError(f"matlab_ref cannot format {a.ndim}-D inline array of shape {a.shape}")


def fmt_matlab_indices_1based(indices: Any) -> str:
    """Format a sequence of 0-based indices as concise 1-based MATLAB indices."""
    idx = [int(i) + 1 for i in indices]
    if len(idx) == 1:
        return str(idx[0])
    if len(idx) >= 2 and idx == list(range(idx[0], idx[-1] + 1)):
        return f"{idx[0]}:{idx[-1]}"
    return "[" + " ".join(str(i) for i in idx) + "]"


def fmt_matlab_scalar_or_col(arr: np.ndarray) -> str:
    """Format a constant array as scalar if uniform, otherwise as column vector."""
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 1 or np.all(a == a.ravel()[0]):
        return fmt_matlab_num(a.ravel()[0])
    return fmt_matlab_col(a)


class _MatlabExprTranslator:
    """Translate a safe normalized Python AST expression into MATLAB/Octave."""

    def __init__(
        self,
        *,
        scalar_names: AbstractSet[str] = (),
        helper_names: AbstractSet[str] = (),
        rename: Optional[Dict[str, str]] = None,
    ):
        self.scalar_names = frozenset(scalar_names) | frozenset({"pi", "e", "inf"})
        self.helper_names = frozenset(helper_names)
        self.rename = dict(rename or {})
        self.needs_where = False
        self.uses_array_name = False

    def is_scalar_node(self, node: ast.AST) -> bool:
        """Return True when ``node`` provably evaluates to a scalar."""
        if isinstance(node, ast.Constant):
            return isinstance(node.value, (int, float, bool))
        if isinstance(node, ast.Name):
            eff = self.rename.get(node.id, node.id)
            return eff in self.scalar_names
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in _NUMPY_MATH_MODS:
            return node.attr in _NP_CONST_MAP
        if isinstance(node, ast.UnaryOp):
            return self.is_scalar_node(node.operand)
        if isinstance(node, ast.BinOp):
            return self.is_scalar_node(node.left) and self.is_scalar_node(node.right)
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in _UNARY_PASS_FUNCS:
                return all(self.is_scalar_node(a) for a in node.args)
            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in _NUMPY_MATH_MODS:
                return all(self.is_scalar_node(a) for a in node.args)
        return False

    def emit(self, node: ast.AST) -> Tuple[str, int]:
        """Return ``(matlab_expr_str, precedence)``."""
        if isinstance(node, ast.Expression):
            return self.emit(node.body)
        handler = _EXPR_DISPATCH.get(type(node))
        if handler is not None:
            return handler(self, node)
        raise NotImplementedError(
            f"Unsupported AST node {type(node).__name__} in matlab_ref expression"
        )

    def _emit_constant(self, node: ast.Constant) -> Tuple[str, int]:
        if isinstance(node.value, bool):
            return ("true" if node.value else "false"), 100
        if isinstance(node.value, (int, float)):
            kind = "f" if isinstance(node.value, float) else "i"
            return fmt_matlab_num(node.value, kind), 100
        raise NotImplementedError(f"Unsupported constant {node.value!r} in matlab_ref")

    def _emit_name(self, node: ast.Name) -> Tuple[str, int]:
        eff = self.rename.get(node.id, node.id)
        if eff not in self.scalar_names and eff not in ("Inf", "NaN", "true", "false"):
            self.uses_array_name = True
        return eff, 100

    def _emit_attribute(self, node: ast.Attribute) -> Tuple[str, int]:
        if isinstance(node.value, ast.Name) and node.value.id in _NUMPY_MATH_MODS and node.attr in _NP_CONST_MAP:
            return _NP_CONST_MAP[node.attr], 100
        raise NotImplementedError(f"Unsupported attribute {ast.unparse(node)!r} in matlab_ref")

    def _emit_unaryop(self, node: ast.UnaryOp) -> Tuple[str, int]:
        s_op, p_op = self.emit(node.operand)
        if isinstance(node.op, ast.UAdd):
            return s_op, p_op
        sym = "-" if isinstance(node.op, ast.USub) else "~"
        prec = 75
        if p_op < prec:
            s_op = f"({s_op})"
        return f"{sym}{s_op}", prec

    def _emit_boolop(self, node: ast.BoolOp) -> Tuple[str, int]:
        sym = " & " if isinstance(node.op, ast.And) else " | "
        prec = 20 if isinstance(node.op, ast.And) else 10
        parts = []
        for v in node.values:
            vs, vp = self.emit(v)
            parts.append(f"({vs})" if vp <= prec or isinstance(v, ast.Compare) else vs)
        return sym.join(parts), prec

    def _emit_ifexp(self, node: ast.IfExp) -> Tuple[str, int]:
        self.needs_where = True
        cs, _ = self.emit(node.test)
        ts, _ = self.emit(node.body)
        es, _ = self.emit(node.orelse)
        return f"tvb_where({cs}, {ts}, {es})", 100

    def _format_pow(self, left: ast.AST, ls: str, lp: int, rs: str, rp: int) -> Tuple[str, int]:
        # Unary minus left of .^ requires parens because -x.^2 means -(x.^2).
        if lp < 80 or isinstance(left, ast.UnaryOp):
            ls = f"({ls})"
        if rp <= 80:
            rs = f"({rs})"
        return f"{ls}.^{rs}", 80

    def _emit_binop_pow(self, node: ast.BinOp, ls: str, lp: int, rs: str, rp: int) -> Tuple[str, int]:
        return self._format_pow(node.left, ls, lp, rs, rp)

    def _emit_binop_mult(self, node: ast.BinOp, ls: str, lp: int, rs: str, rp: int) -> Tuple[str, int]:
        prec = 60
        sym = " * " if (self.is_scalar_node(node.left) or self.is_scalar_node(node.right)) else " .* "
        ls = f"({ls})" if lp < prec else ls
        rs = f"({rs})" if rp < prec else rs
        return f"{ls}{sym}{rs}", prec

    def _emit_binop_div(self, node: ast.BinOp, ls: str, lp: int, rs: str, rp: int) -> Tuple[str, int]:
        prec = 60
        sym = " / " if self.is_scalar_node(node.right) else " ./ "
        ls = f"({ls})" if lp < prec else ls
        rs = f"({rs})" if rp <= prec else rs
        return f"{ls}{sym}{rs}", prec

    def _emit_binop_add_sub(self, node: ast.BinOp, ls: str, lp: int, rs: str, rp: int) -> Tuple[str, int]:
        prec = 50
        is_sub = isinstance(node.op, ast.Sub)
        sym = " - " if is_sub else " + "
        ls = f"({ls})" if lp < prec else ls
        rs = f"({rs})" if (rp < prec or (is_sub and rp <= prec)) else rs
        return f"{ls}{sym}{rs}", prec

    def _emit_binop_bitwise(self, node: ast.BinOp, ls: str, lp: int, rs: str, rp: int) -> Tuple[str, int]:
        is_and = isinstance(node.op, ast.BitAnd)
        prec = 20 if is_and else 10
        sym = " & " if is_and else " | "
        if lp <= prec or isinstance(node.left, ast.Compare):
            ls = f"({ls})"
        if rp <= prec or isinstance(node.right, ast.Compare):
            rs = f"({rs})"
        return f"{ls}{sym}{rs}", prec

    def _emit_binop(self, node: ast.BinOp) -> Tuple[str, int]:
        op = node.op
        ls, lp = self.emit(node.left)
        rs, rp = self.emit(node.right)
        if isinstance(op, ast.Mod):
            return f"mod({ls}, {rs})", 100
        if isinstance(op, ast.FloorDiv):
            return f"floor({ls} ./ {rs})", 100
        handler = _BINOP_DISPATCH.get(type(op))
        if handler is not None:
            return handler(self, node, ls, lp, rs, rp)
        raise NotImplementedError(f"Unsupported binary op {type(op).__name__} in matlab_ref")

    def _emit_compare(self, node: ast.Compare) -> Tuple[str, int]:
        op_map = {
            ast.Eq: "==",
            ast.NotEq: "~=",
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
        }
        cur_expr = node.left
        parts = []
        for op, comp in zip(node.ops, node.comparators):
            sym = op_map.get(type(op))
            if sym is None:
                raise NotImplementedError(f"Unsupported compare op {type(op).__name__} in matlab_ref")
            ls, lp = self.emit(cur_expr)
            rs, rp = self.emit(comp)
            if lp <= 30:
                ls = f"({ls})"
            if rp <= 30:
                rs = f"({rs})"
            parts.append(f"{ls} {sym} {rs}")
            cur_expr = comp
        if len(parts) == 1:
            return parts[0], 30
        return " & ".join(f"({p})" for p in parts), 20

    def _resolve_call_name(self, fn: ast.AST) -> str:
        if isinstance(fn, ast.Name):
            return fn.id
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in _NUMPY_MATH_MODS:
            return _NP_FUNC_MAP.get(fn.attr, fn.attr)
        raise NotImplementedError(f"Unsupported call {ast.unparse(fn)!r} in matlab_ref")

    def _emit_call_where(self, args: list[str]) -> Tuple[str, int]:
        self.needs_where = True
        return f"tvb_where({', '.join(args)})", 100

    def _emit_call_power(self, node: ast.Call) -> Tuple[str, int]:
        ls, lp = self.emit(node.args[0])
        rs, rp = self.emit(node.args[1])
        return self._format_pow(node.args[0], ls, lp, rs, rp)

    def _emit_call_square(self, node: ast.Call) -> Tuple[str, int]:
        ls, lp = self.emit(node.args[0])
        if lp < 80 or isinstance(node.args[0], ast.UnaryOp):
            ls = f"({ls})"
        return f"{ls}.^2", 80

    def _emit_call_heaviside(self, args: list[str]) -> Tuple[str, int]:
        self.needs_where = True
        return f"tvb_where({args[0]} > 0, 1.0, tvb_where({args[0]} < 0, 0.0, {args[1]}))", 100

    def _emit_special_call(self, fname: str, node: ast.Call, args: list[str]) -> Optional[Tuple[str, int]]:
        if fname == "where":
            return self._emit_call_where(args)
        if fname == "clip" and len(args) == 3:
            return f"min(max({args[0]}, {args[1]}), {args[2]})", 100
        if fname == "power" and len(args) == 2:
            return self._emit_call_power(node)
        if fname == "square" and len(args) == 1:
            return self._emit_call_square(node)
        if fname == "cbrt" and len(args) == 1:
            return f"nthroot({args[0]}, 3)", 100
        if fname == "fabs":
            return f"abs({args[0]})", 100
        if fname == "heaviside" and len(args) == 2:
            return self._emit_call_heaviside(args)
        return None

    def _emit_call(self, node: ast.Call) -> Tuple[str, int]:
        if node.keywords:
            raise NotImplementedError("Keyword calls are not supported in matlab_ref expressions")
        args = [self.emit(a)[0] for a in node.args]
        fname = self._resolve_call_name(node.func)
        special = self._emit_special_call(fname, node, args)
        if special is not None:
            return special
        if fname in _UNARY_PASS_FUNCS or fname in ("min", "max", "atan2") or fname in self.helper_names:
            return f"{fname}({', '.join(args)})", 100
        raise NotImplementedError(f"Unsupported function call {fname!r} in matlab_ref")


_EXPR_DISPATCH = {
    ast.Constant: _MatlabExprTranslator._emit_constant,
    ast.Name: _MatlabExprTranslator._emit_name,
    ast.Attribute: _MatlabExprTranslator._emit_attribute,
    ast.UnaryOp: _MatlabExprTranslator._emit_unaryop,
    ast.BinOp: _MatlabExprTranslator._emit_binop,
    ast.BoolOp: _MatlabExprTranslator._emit_boolop,
    ast.Compare: _MatlabExprTranslator._emit_compare,
    ast.IfExp: _MatlabExprTranslator._emit_ifexp,
    ast.Call: _MatlabExprTranslator._emit_call,
}

_BINOP_DISPATCH = {
    ast.Pow: _MatlabExprTranslator._emit_binop_pow,
    ast.Mult: _MatlabExprTranslator._emit_binop_mult,
    ast.Div: _MatlabExprTranslator._emit_binop_div,
    ast.Add: _MatlabExprTranslator._emit_binop_add_sub,
    ast.Sub: _MatlabExprTranslator._emit_binop_add_sub,
    ast.BitAnd: _MatlabExprTranslator._emit_binop_bitwise,
    ast.BitOr: _MatlabExprTranslator._emit_binop_bitwise,
}


def py_expr_to_matlab(
    src: str,
    *,
    scalar_names: AbstractSet[str] = (),
    helper_names: AbstractSet[str] = (),
    rename: Optional[Dict[str, str]] = None,
) -> Tuple[str, bool, bool]:
    """Translate a normalized Python expression string into MATLAB/Octave syntax.

    Returns ``(matlab_code, needs_where, uses_array_name)``.
    """
    tree = ast.parse(src, mode="eval")
    tr = _MatlabExprTranslator(
        scalar_names=scalar_names, helper_names=helper_names, rename=rename
    )
    out, _ = tr.emit(tree)
    return out, tr.needs_where, tr.uses_array_name
