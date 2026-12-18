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

"""Compile custom Python ``state_variable_dfuns`` models into C++ ExprVm programs.

Replaces runtime ``g++`` / ``ctypes`` compilation with in-process AST
normalization and registration against ``_cpp.ir.register_custom_expr_model``.
"""

from __future__ import annotations

import ast
import math
import re
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import _cpp
from . import dfungen

_LOCK = threading.RLock()
_CACHE: Dict[str, Tuple[str, int]] = {}  # model_name -> (sig, model_id)

_ALLOWED_RECEIVERS = frozenset({
    "math", "np", "numpy", "nb", "numba", "scipy", "special",
})

_UNARY_FN_MAP = {
    "exp": "exp",
    "log": "log",
    "log10": "log10",
    "log1p": "log1p",
    "expm1": "expm1",
    "sqrt": "sqrt",
    "cbrt": "cbrt",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "tanh": "tanh",
    "sinh": "sinh",
    "cosh": "cosh",
    "atan": "atan",
    "arctan": "atan",
    "asin": "asin",
    "arcsin": "asin",
    "acos": "acos",
    "arccos": "acos",
    "abs": "abs",
    "fabs": "abs",
    "floor": "floor",
    "ceil": "ceil",
    "sign": "sign",
    "erf": "erf",
    "erfc": "erfc",
    "isnan": "isnan",
    "isinf": "isinf",
    "isfinite": "isfinite",
    "logical_not": "logical_not",
}

_BINARY_FN_MAP = {
    "min": "min",
    "minimum": "min",
    "fmin": "min",
    "max": "max",
    "maximum": "max",
    "fmax": "max",
    "pow": "pow",
    "power": "pow",
    "fmod": "fmod",
    "atan2": "atan2",
    "arctan2": "atan2",
    "copysign": "copysign",
    "hypot": "hypot",
    "logical_and": "logical_and",
    "logical_or": "logical_or",
}

_TERNARY_FN_MAP = {
    "where": "where",
    "clip": "clip",
}

_BINOP_SYMBOLS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.Pow: "**",
}

_CMP_SYMBOLS = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}

_INDEXED_IDENT_RE = re.compile(r"^(c|lc)_(0|[1-9][0-9]*)$")
_LOG2_E_INV = 0.6931471805599453


def _is_atomic_node(node: ast.AST) -> bool:
    return isinstance(node, (ast.Name, ast.Constant))


def _unwrap_call_name(node: ast.Call) -> str:
    """Extract and validate the function name of a Call AST node."""
    if node.keywords:
        raise ValueError("keyword arguments are not supported in dfun expressions")
    if any(isinstance(a, ast.Starred) for a in node.args):
        raise ValueError("starred arguments are not supported in dfun expressions")
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        cur = node.func.value
        parts = []
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if (
            isinstance(cur, ast.Name)
            and cur.id in _ALLOWED_RECEIVERS
            and all(p in _ALLOWED_RECEIVERS for p in parts)
        ):
            return node.func.attr
        raise ValueError(
            f"unsupported method call receiver for {node.func.attr!r}"
        )
    raise ValueError("unsupported callable expression in dfun")


def _parse_indexed_slot(name: str) -> Optional[Tuple[str, int]]:
    m = _INDEXED_IDENT_RE.match(name)
    if not m:
        return None
    return m.group(1), int(m.group(2))


MAX_AST_DEPTH = 128
MAX_TEMP_INTERMEDIATES = 4096
MAX_HELPER_CALLS = 1024


class _ExprNormalizer(ast.NodeVisitor):
    """Translate Python/NumPy expression ASTs to canonical ExprVm strings."""

    def __init__(
        self,
        known_names: set,
        helpers: dict,
        temp_intermediates: list,
        counter_box: list,
        *,
        name_subst: Optional[dict] = None,
        const_inline: Optional[dict] = None,
        shadowed_consts: Optional[set] = None,
        active_helpers: Optional[set] = None,
        ast_depth: int = 0,
        helper_calls_box: Optional[list] = None,
    ):
        self.known_names = set(known_names)
        self.helpers = helpers
        self.temp_intermediates = temp_intermediates
        self.counter_box = counter_box
        self.name_subst = dict(name_subst) if name_subst else {}
        self.const_inline = dict(const_inline) if const_inline else {}
        self.shadowed_consts = set(shadowed_consts) if shadowed_consts else set()
        self.active_helpers = set(active_helpers) if active_helpers else set()
        self.ast_depth = ast_depth
        self.helper_calls_box = (
            helper_calls_box if helper_calls_box is not None else [0]
        )
        self.used_cvar_slots: set = set()
        self.used_lc_slots: set = set()
        self.used_local_coupling = False

    def visit(self, node):
        self.ast_depth += 1
        if self.ast_depth > MAX_AST_DEPTH:
            raise ValueError(
                f"dfun expression exceeds maximum AST nesting depth ({MAX_AST_DEPTH})"
            )
        try:
            return super().visit(node)
        finally:
            self.ast_depth -= 1

    def emit_temp(self, expr_str: str) -> str:
        if len(self.temp_intermediates) >= MAX_TEMP_INTERMEDIATES:
            raise ValueError(
                "dfun expression exceeds maximum expanded intermediate count "
                f"({MAX_TEMP_INTERMEDIATES})"
            )
        idx = self.counter_box[0]
        self.counter_box[0] = idx + 1
        tmp = f"_tvb_tmp_{idx}"
        self.temp_intermediates.append((tmp, expr_str))
        return tmp

    def normalize(self, expr: str) -> str:
        cleaned = str(expr).replace("_{m}", "_m").strip()
        if not cleaned:
            raise ValueError("empty dfun expression")
        tree = ast.parse(cleaned, mode="eval")
        return self.visit(tree.body)

    def generic_visit(self, node):
        raise ValueError(f"unsupported AST node {type(node).__name__} in dfun")

    def visit_Constant(self, node: ast.Constant) -> str:
        v = node.value
        if isinstance(v, bool):
            return "1.0" if v else "0.0"
        if isinstance(v, (int, float)):
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"non-finite numeric constant {v!r} in dfun")
            return repr(0.0 if math.isclose(fv, 0.0, abs_tol=0.0) else fv)
        raise ValueError(f"unsupported constant {v!r} in dfun")

    def visit_Name(self, node: ast.Name) -> str:
        n = node.id
        if n in self.name_subst:
            val = self.name_subst[n]
            if val == "lc_0":
                self.used_lc_slots.add(0)
            return val
        if n in self.const_inline:
            return self.const_inline[n]
        if n == "local_coupling" and n not in self.known_names:
            self.used_local_coupling = True
            self.used_lc_slots.add(0)
            return "lc_0"
        if n in self.known_names or n in ("pi", "e"):
            return n
        slot = _parse_indexed_slot(n)
        if slot is not None:
            kind, idx = slot
            if kind == "c":
                self.used_cvar_slots.add(idx)
            else:
                self.used_lc_slots.add(idx)
            return n
        raise ValueError(f"unknown identifier {n!r} in dfun expression")

    def visit_Attribute(self, node: ast.Attribute) -> str:
        base = node.value
        if isinstance(base, ast.Name) and base.id in ("math", "np", "numpy"):
            if node.attr == "pi":
                return repr(math.pi) if "pi" in self.shadowed_consts else "pi"
            if node.attr == "e":
                return repr(math.e) if "e" in self.shadowed_consts else "e"
        raise ValueError(f"unsupported attribute {ast.dump(node)} in dfun")

    def visit_Subscript(self, node: ast.Subscript) -> str:
        slc = node.slice
        if (
            isinstance(slc, ast.Constant)
            and isinstance(slc.value, int)
            and not isinstance(slc.value, bool)
            and slc.value == 0
        ):
            return self.visit(node.value)
        raise ValueError(
            f"unsupported subscript {ast.dump(node.slice)}; only [0] is supported"
        )

    def visit_UnaryOp(self, node: ast.UnaryOp) -> str:
        operand = self.visit(node.operand)
        if isinstance(node.op, ast.UAdd):
            return f"({operand})"
        if isinstance(node.op, ast.USub):
            return f"(-{operand})"
        if isinstance(node.op, (ast.Not, ast.Invert)):
            return f"(not {operand})"
        raise ValueError(f"unsupported unary operator {type(node.op).__name__}")

    def _emit_mod(self, left_node: ast.AST, right_node: ast.AST) -> str:
        l_str = self.visit(left_node)
        r_str = self.visit(right_node)
        a_ref = l_str if _is_atomic_node(left_node) else self.emit_temp(l_str)
        b_ref = r_str if _is_atomic_node(right_node) else self.emit_temp(r_str)
        rem = self.emit_temp(f"fmod({a_ref}, {b_ref})")
        cond = f"(({rem} != 0.0) and (({rem} < 0.0) != ({b_ref} < 0.0)))"
        return f"where({cond}, ({rem} + {b_ref}), {rem})"

    def visit_BinOp(self, node: ast.BinOp) -> str:
        op_type = type(node.op)
        if op_type is ast.Mod:
            return self._emit_mod(node.left, node.right)
        l_str = self.visit(node.left)
        r_str = self.visit(node.right)
        if op_type is ast.FloorDiv:
            return f"floor(({l_str}) / ({r_str}))"
        if op_type is ast.BitAnd:
            return f"(({l_str}) and ({r_str}))"
        if op_type is ast.BitOr:
            return f"(({l_str}) or ({r_str}))"
        sym = _BINOP_SYMBOLS.get(op_type)
        if sym is None:
            raise ValueError(f"unsupported binary operator {op_type.__name__}")
        return f"({l_str} {sym} {r_str})"

    def visit_BoolOp(self, node: ast.BoolOp) -> str:
        joiner = " and " if isinstance(node.op, ast.And) else " or "
        parts = [f"({self.visit(v)})" for v in node.values]
        return "(" + joiner.join(parts) + ")"

    def visit_Compare(self, node: ast.Compare) -> str:
        cur_node = node.left
        cur_str = self.visit(cur_node)
        clauses = []
        n_ops = len(node.ops)
        for idx, (op, comp) in enumerate(zip(node.ops, node.comparators)):
            sym = _CMP_SYMBOLS.get(type(op))
            if sym is None:
                raise ValueError(f"unsupported comparison {type(op).__name__}")
            rhs_str = self.visit(comp)
            if idx < n_ops - 1 and not _is_atomic_node(comp):
                rhs_str = self.emit_temp(rhs_str)
            clauses.append(f"({cur_str} {sym} {rhs_str})")
            cur_str = rhs_str
        return clauses[0] if len(clauses) == 1 else "(" + " and ".join(clauses) + ")"

    def visit_IfExp(self, node: ast.IfExp) -> str:
        cond = self.visit(node.test)
        t_val = self.visit(node.body)
        f_val = self.visit(node.orelse)
        return f"where({cond}, {t_val}, {f_val})"

    def _inline_helper(self, fname: str, arg_nodes: list) -> str:
        if fname in self.active_helpers:
            raise ValueError(f"recursive dfun_helpers cycle detected at {fname!r}")
        if self.helper_calls_box[0] >= MAX_HELPER_CALLS:
            raise ValueError(
                f"dfun expression exceeds maximum helper call expansion ({MAX_HELPER_CALLS})"
            )
        self.helper_calls_box[0] += 1
        arg_names, body_expr = self.helpers[fname]
        if len(arg_nodes) != len(arg_names):
            raise ValueError(
                f"helper {fname}() expects {len(arg_names)} argument(s), "
                f"got {len(arg_nodes)}"
            )
        sub_map = dict(self.name_subst)
        for aname, anode in zip(arg_names, arg_nodes):
            val_s = self.visit(anode)
            sub_map[aname] = val_s if _is_atomic_node(anode) else self.emit_temp(val_s)
        sub_const = {k: v for k, v in self.const_inline.items() if k not in arg_names}
        sub_shadow = self.shadowed_consts | set(arg_names)
        sub_known = self.known_names | set(arg_names)
        sub_norm = _ExprNormalizer(
            sub_known,
            self.helpers,
            self.temp_intermediates,
            self.counter_box,
            name_subst=sub_map,
            const_inline=sub_const,
            shadowed_consts=sub_shadow,
            active_helpers=self.active_helpers | {fname},
            ast_depth=self.ast_depth,
            helper_calls_box=self.helper_calls_box,
        )
        res = sub_norm.normalize(body_expr)
        self.used_cvar_slots |= sub_norm.used_cvar_slots
        self.used_lc_slots |= sub_norm.used_lc_slots
        self.used_local_coupling = self.used_local_coupling or sub_norm.used_local_coupling
        return res

    def _normalize_special_unary(self, fname: str, arg_s: str, arg_node: ast.AST) -> str:
        if fname in ("float", "float32", "float64"):
            return f"({arg_s})"
        if fname == "exp2":
            return f"pow(2.0, {arg_s})"
        if fname == "log2":
            return f"(log({arg_s}) / {_LOG2_E_INV!r})"
        ref = arg_s if _is_atomic_node(arg_node) else self.emit_temp(arg_s)
        if fname == "square":
            return f"({ref} * {ref})"
        if fname in ("asinh", "arcsinh"):
            return f"log({ref} + sqrt({ref} * {ref} + 1.0))"
        if fname in ("acosh", "arccosh"):
            return f"log({ref} + sqrt({ref} * {ref} - 1.0))"
        if fname in ("atanh", "arctanh"):
            return f"(0.5 * log((1.0 + {ref}) / (1.0 - {ref})))"
        raise ValueError(f"unsupported function {fname!r}")

    def visit_Call(self, node: ast.Call) -> str:
        fname = _unwrap_call_name(node)
        if fname in self.helpers:
            return self._inline_helper(fname, list(node.args))
        args = [self.visit(a) for a in node.args]
        if fname in _UNARY_FN_MAP:
            _require_arity(fname, args, 1)
            return f"{_UNARY_FN_MAP[fname]}({args[0]})"
        if fname in _BINARY_FN_MAP:
            _require_arity(fname, args, 2)
            return f"{_BINARY_FN_MAP[fname]}({args[0]}, {args[1]})"
        if fname in _TERNARY_FN_MAP:
            _require_arity(fname, args, 3)
            return f"{_TERNARY_FN_MAP[fname]}({args[0]}, {args[1]}, {args[2]})"
        if fname in (
            "float", "float32", "float64", "exp2", "log2",
            "square", "asinh", "arcsinh", "acosh", "arccosh", "atanh", "arctanh",
        ):
            _require_arity(fname, args, 1)
            return self._normalize_special_unary(fname, args[0], node.args[0])
        raise ValueError(f"unsupported function {fname!r} in dfun expression")


def _require_arity(fname: str, args: list, expected: int) -> None:
    if len(args) != expected:
        raise ValueError(
            f"{fname}() expects {expected} argument(s), got {len(args)}"
        )


def _extract_and_validate_parm_names(model) -> List[str]:
    """Extract packed parameter names in canonical order and validate split consistency."""
    name = type(model).__name__
    raw_names = getattr(model, "parameter_names", None)
    has_split = (
        hasattr(model, "global_parameter_names")
        and hasattr(model, "spatial_parameter_names")
    )
    if has_split:
        combined = [str(p) for p in model.global_parameter_names] + [
            str(p) for p in model.spatial_parameter_names
        ]
        if raw_names is not None:
            parm_names = [str(p) for p in raw_names]
            if len(parm_names) != len(combined) or set(parm_names) != set(combined):
                raise ValueError(
                    f"{name}: parameter_names {parm_names} does not match "
                    f"global_parameter_names + spatial_parameter_names {combined}; "
                    "parameter packing would not match the kernel"
                )
            return parm_names
        return combined
    return [str(p) for p in (raw_names or ())]


def _validate_against_builtin(model, existing) -> None:
    """Validate parameter packing and dfun fingerprint against a built-in ModelInfo."""
    from . import _backend_models

    name = type(model).__name__
    if existing.is_handwritten:
        return
    meta_view = {
        "n_parm": int(existing.n_parm),
        "parm_names": list(existing.parm_names),
        "signature": str(existing.kernel_def_fingerprint or existing.signature),
    }
    _backend_models.packing_parm_names(model, meta_view)
    _backend_models.check_dfun_signature(model, meta_view)


def _extract_coupling_meta(model, n_svar: int) -> Tuple[List[str], List[int], List[int]]:
    """Extract and validate coupling term names, cvar indices, and stvar indices."""
    name = type(model).__name__
    cvars = [str(c) for c in (getattr(model, "coupling_terms", None) or ())]
    cvar_raw = getattr(model, "cvar", None)
    cvar_indices = (
        [int(v) for v in np.asarray(cvar_raw).ravel()] if cvar_raw is not None else []
    )
    stvar_raw = getattr(model, "stvar", None)
    stvar_indices = (
        [int(v) for v in np.asarray(stvar_raw).ravel()]
        if stvar_raw is not None
        else list(cvar_indices)
    )
    for idx in cvar_indices:
        if idx < 0 or idx >= n_svar:
            raise ValueError(f"{name}: cvar index {idx} out of range [0, {n_svar})")
    for idx in stvar_indices:
        if idx < 0 or idx >= n_svar:
            raise ValueError(f"{name}: stvar index {idx} out of range [0, {n_svar})")
    return cvars, cvar_indices, stvar_indices


def _parse_helpers(model) -> dict:
    helpers = {}
    for hname, hargs, hexpr in list(getattr(model, "dfun_helpers", None) or ()):
        arg_list = [a.strip() for a in str(hargs).split(",") if a.strip()]
        helpers[str(hname)] = (arg_list, str(hexpr))
    return helpers


def _partition_constants(
    constants_raw: dict, model_name: str, var_shadow: set, inter_names: set
) -> Tuple[Dict[str, float], Dict[str, str]]:
    """Split dfun_constants into C++ spec.constants and AST-inlined constants."""
    spec_consts: Dict[str, float] = {}
    const_inline: Dict[str, str] = {}
    for raw_k, raw_v in constants_raw.items():
        cname = str(raw_k)
        fc = dfungen._plain_scalar_const(raw_v, model_name)
        if not math.isfinite(fc):
            raise ValueError(f"{model_name}: constant {cname!r} must be finite")
        if cname in var_shadow or cname in inter_names:
            continue
        if cname in ("pi", "e"):
            const_inline[cname] = repr(fc)
        else:
            spec_consts[cname] = fc
    return spec_consts, const_inline


def _extract_bounds_lists(model, svar_names: List[str]) -> Tuple[List[float], List[float]]:
    bounds = getattr(model, "state_variable_boundaries", None) or {}
    blo, bhi = [], []
    for sv in svar_names:
        pair = bounds.get(sv)
        lo_v, hi_v = math.nan, math.nan
        if pair is not None and len(pair) >= 2:
            if pair[0] is not None and math.isfinite(float(pair[0])):
                lo_v = float(pair[0])
            if pair[1] is not None and math.isfinite(float(pair[1])):
                hi_v = float(pair[1])
        blo.append(lo_v)
        bhi.append(hi_v)
    return blo, bhi


def _build_local_coupling_sources(n_lc: int, stvar_indices: List[int]) -> list:
    if n_lc <= 0:
        return []
    src_sv = stvar_indices[0] if stvar_indices else 0
    return [
        _cpp.ir.CustomExprLocalSource(_cpp.ir.LocalSourceKind.StateVar, src_sv, -1)
        for _ in range(n_lc)
    ]


def _normalize_model_expressions(model, svar_names, parm_names, cvars):
    """Normalize intermediates and state_variable_dfuns into ExprVm strings."""
    name = type(model).__name__
    svd_raw = dict(getattr(model, "state_variable_dfuns", None) or {})
    missing_sv = [sv for sv in svar_names if sv not in svd_raw]
    if missing_sv:
        raise ValueError(
            f"{name}: state_variable_dfuns is missing state variable(s) {missing_sv}"
        )
    inter_raw = [
        (str(k), str(v)) for k, v in (getattr(model, "dfun_intermediates", None) or ())
    ]
    inter_names = {k for k, _ in inter_raw}
    var_shadow = set(svar_names) | set(parm_names) | set(cvars)
    constants_raw = dict(getattr(model, "dfun_constants", None) or {})
    spec_consts, const_inline = _partition_constants(
        constants_raw, name, var_shadow, inter_names
    )
    helpers = _parse_helpers(model)

    known = set(svar_names) | set(parm_names) | set(cvars) | set(spec_consts)
    shadowed = set(var_shadow) | set(constants_raw)
    name_subst: Dict[str, str] = {}
    out_inters: List[Tuple[str, str]] = []
    counter_box = [0]
    used_cvar_slots: set = set()
    used_lc_slots: set = set()

    for raw_iname, raw_iexpr in inter_raw:
        eff_iname = (
            f"_tvb_inter_{raw_iname}" if raw_iname in ("pi", "e") else raw_iname
        )
        norm = _ExprNormalizer(
            known, helpers, out_inters, counter_box,
            name_subst=name_subst, const_inline=const_inline, shadowed_consts=shadowed,
        )
        norm_iexpr = norm.normalize(raw_iexpr)
        used_cvar_slots |= norm.used_cvar_slots
        used_lc_slots |= norm.used_lc_slots
        out_inters.append((eff_iname, norm_iexpr))
        known.add(eff_iname)
        shadowed.add(raw_iname)
        if eff_iname != raw_iname:
            name_subst[raw_iname] = eff_iname

    dfun_exprs = []
    for sv in svar_names:
        norm = _ExprNormalizer(
            known, helpers, out_inters, counter_box,
            name_subst=name_subst, const_inline=const_inline, shadowed_consts=shadowed,
        )
        dfun_exprs.append(norm.normalize(svd_raw[sv]))
        used_cvar_slots |= norm.used_cvar_slots
        used_lc_slots |= norm.used_lc_slots

    return spec_consts, out_inters, dfun_exprs, used_cvar_slots, used_lc_slots


def _build_custom_expr_spec(model, svar_names, parm_names, cvars, cvar_indices, stvar_indices):
    """Build a ``_cpp.ir.CustomExprModelSpec`` from a configured TVB Model."""
    name = type(model).__name__
    spec_consts, out_inters, dfun_exprs, used_cvar, used_lc = _normalize_model_expressions(
        model, svar_names, parm_names, cvars
    )
    max_cvar_ref = (max(used_cvar) + 1) if used_cvar else 0
    n_cvar = max(len(cvar_indices), len(cvars), max_cvar_ref, 1)
    n_lc = (max(used_lc) + 1) if used_lc else 0
    lc_names = [f"lc_{i}" for i in range(n_lc)]
    lc_sources = _build_local_coupling_sources(n_lc, stvar_indices)

    default_params = [dfungen._extract_model_param_default(model, p) for p in parm_names]
    rlo, rhi = dfungen._extract_sv_ranges(model, svar_names)
    blo, bhi = _extract_bounds_lists(model, svar_names)
    nonint = set(getattr(model, "non_integrated_variables", None) or ())
    sv_mask = [0 if sv in nonint else 1 for sv in svar_names]
    disc_mask = [0] * len(parm_names)

    return _cpp.ir.CustomExprModelSpec(
        name=name,
        svar_names=svar_names,
        dfun_exprs=dfun_exprs,
        parm_names=parm_names,
        cvar_names=cvars,
        cvar_indices=cvar_indices,
        stvar_indices=stvar_indices,
        n_cvar=n_cvar,
        lc_names=lc_names,
        n_lc_channels=n_lc,
        constants=spec_consts,
        intermediates=out_inters,
        default_params=default_params,
        sv_range_lo=rlo,
        sv_range_hi=rhi,
        sv_bound_lo=blo,
        sv_bound_hi=bhi,
        state_variable_mask=sv_mask,
        discrete_param_mask=disc_mask,
        local_coupling_sources=lc_sources,
        default_compensated_f32=bool(getattr(model, "default_compensated_f32", False)),
        n_modes=int(getattr(model, "number_of_modes", 1) or 1),
    )


def _lookup_cached_expr_model(
    model_name: str, sig: str, cvar_indices: List[int], stvar_indices: List[int]
):
    cached = _CACHE.get(model_name)
    if cached is None:
        return None
    cached_sig, cached_id = cached
    if cached_sig != sig:
        raise ValueError(
            f"{model_name}: a dfun kernel for this class name exists but was "
            f"generated from different equations (dfun fingerprint "
            f"{sig} != {cached_sig}); rename the class or clear cache"
        )
    mi = _cpp.ir.find_model_by_id(cached_id)
    if mi is None:
        _CACHE.pop(model_name, None)
        return None
    if list(mi.cvar_indices) != cvar_indices or list(mi.stvar_indices) != stvar_indices:
        raise ValueError(f"{model_name}: coupling indices changed for cached model")
    return mi


def ensure_custom_expr_model(model):
    """Ensure *model* is registered in C++ ``ModelRegistry`` and return ``ModelInfo``."""
    model_name = type(model).__name__
    if getattr(model, "dfun_mode", None) == "combined":
        raise NotImplementedError(f"CppBackend does not support {model_name}")

    existing_builtin = _cpp.ir.find_model_by_name(model_name)
    if existing_builtin is not None and existing_builtin.id < _cpp.ir.FIRST_DYNAMIC_CUSTOM_MODEL_ID:
        _validate_against_builtin(model, existing_builtin)
        return existing_builtin

    svd = getattr(model, "state_variable_dfuns", None)
    if not (isinstance(svd, dict) and svd):
        raise NotImplementedError(f"CppBackend does not support {model_name}")

    svar_names = [str(s) for s in model.state_variables]
    if not svar_names:
        raise ValueError(f"{model_name}: state_variables must be non-empty")
    parm_names = _extract_and_validate_parm_names(model)
    cvars, cvar_indices, stvar_indices = _extract_coupling_meta(model, len(svar_names))
    sig = dfungen.model_dfun_signature(model)

    with _LOCK:
        mi = _lookup_cached_expr_model(model_name, sig, cvar_indices, stvar_indices)
        if mi is not None:
            return mi

        spec = _build_custom_expr_spec(
            model, svar_names, parm_names, cvars, cvar_indices, stvar_indices
        )
        try:
            mid = int(_cpp.ir.register_custom_expr_model(spec))
        except (ValueError, RuntimeError) as exc:
            raise ValueError(
                f"{model_name}: failed to register ExprVm model: {exc}"
            ) from exc
        _CACHE[model_name] = (sig, mid)
        mi = _cpp.ir.find_model_by_id(mid)
        if mi is None:
            raise RuntimeError(
                f"{model_name}: registered model id {mid} missing from ModelRegistry"
            )
        return mi


def clear_custom_expr_cache() -> None:
    """Clear all runtime-registered ExprVm models and the Python cache."""
    with _LOCK:
        _CACHE.clear()
        _cpp.ir.clear_custom_expr_models()


def has_custom_expr_model(name: str) -> bool:
    """Return True if *name* is registered as a runtime custom ExprVm model."""
    with _LOCK:
        cached = _CACHE.get(name)
        if cached is not None:
            if _cpp.ir.find_model_by_id(cached[1]) is not None:
                return True
            _CACHE.pop(name, None)
        mi = _cpp.ir.find_model_by_name(name)
        return mi is not None and mi.id >= _cpp.ir.FIRST_DYNAMIC_CUSTOM_MODEL_ID


__all__ = [
    "ensure_custom_expr_model",
    "clear_custom_expr_cache",
    "has_custom_expr_model",
]
