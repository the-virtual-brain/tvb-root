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

"""Shared code-generation utilities reused across NumPy, PyRates, and MATLAB emitters."""

from __future__ import annotations

import ast
import copy
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


MODEL_SHORT_TAGS: Dict[str, str] = {
    "Generic2dOscillator": "g2d",
    "MontbrioPazoRoxin": "mpr",
    "ReducedWongWang": "rww",
    "ReducedWongWangExcInh": "rww_ei",
    "JansenRit": "jr",
    "Kuramoto": "kur",
    "Epileptor": "epi",
    "Epileptor2D": "epi2d",
    "EpileptorRestingState": "epi_rs",
    "ReducedSetFitzHughNagumo": "rs_fhn",
    "ReducedSetHindmarshRose": "rs_hmr",
    "ZetterbergJansen": "zj",
    "WilsonCowan": "wc",
    "LarterBreakspear": "lb",
    "SupHopf": "suphopf",
    "Hopfield": "hopfield",
    "HindmarshRose": "hr",
    "FitzHughNagumo": "fhn",
    "GastSollaKennedy": "gsk",
    "DecoBalancedExcInh": "dbei",
    "KIonEx": "kionex",
    "NeuralODE": "neural_ode",
    "Linear": "lin",
}


def camel_to_snake(name: str) -> str:
    """Convert a ``CamelCase`` model or subnetwork name into lowercase ``snake_case``."""
    s1 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    s2 = re.sub(r"([A-Z])(?=[A-Z][a-z])", r"\1_", s1)
    return re.sub(r"[^0-9A-Za-z]+", "_", s2).strip("_").lower()


def _model_short_tag(model: str, fallback_len: Optional[int] = None) -> str:
    if model in MODEL_SHORT_TAGS:
        return MODEL_SHORT_TAGS[model]
    snake = camel_to_snake(model)
    return snake[:fallback_len] if fallback_len is not None else snake


def _derive_single_subnet_base(sub: Dict[str, Any], max_len: int) -> str:
    sn = camel_to_snake(sub["orig_name"])
    m_full = camel_to_snake(sub["model"])
    m_short = _model_short_tag(sub["model"])
    if sn in (m_full, m_short) or sn.endswith(f"_{m_short}"):
        return sn
    long_cand = f"{sn}_{m_full}"
    return long_cand if len(long_cand) <= (max_len - 8) else f"{sn}_{m_short}"


def _derive_multi_subnet_base(subs: Sequence[Dict[str, Any]]) -> str:
    if len(subs) > 4:
        return f"{'_'.join(camel_to_snake(s['orig_name']) for s in subs[:2])}_{len(subs)}pop"
    models_list = [s["model"] for s in subs]
    if len(set(models_list)) == 1:
        tag = _model_short_tag(models_list[0])
        return f"{'_'.join(camel_to_snake(s['orig_name']) for s in subs)}_{tag}"
    parts: List[str] = []
    for s in subs:
        sn = camel_to_snake(s["orig_name"])
        tag = _model_short_tag(s["model"])
        parts.append(sn if sn == tag or sn.endswith(f"_{tag}") else f"{sn}_{tag}")
    return "_".join(parts)


def _assemble_stem(prefix: str, core: str, suffix: str) -> str:
    pieces = [p for p in (prefix, core, suffix) if p]
    return "_".join(pieces) if pieces else "sim"


def derive_model_stem(
    ir: Dict[str, Any],
    *,
    prefix: str = "",
    suffix: str = "sim",
    max_len: int = 48,
) -> str:
    """Derive a concise identifier reflecting the network's subnetwork/model structure."""
    subs = ir["subnets"]
    if ir.get("is_classic"):
        base = camel_to_snake(subs[0]["model"])
    elif len(subs) == 1:
        base = _derive_single_subnet_base(subs[0], max_len)
    else:
        base = _derive_multi_subnet_base(subs)

    cand = _assemble_stem(prefix, base, suffix)
    if len(cand) > max_len:
        tags = [_model_short_tag(s["model"], fallback_len=6) for s in subs]
        core = "_".join(tags) if len(subs) <= 4 else f"{'_'.join(tags[:2])}_{len(subs)}pop"
        cand = _assemble_stem(prefix, core, suffix)
    return cand


class _HelperInliner(ast.NodeTransformer):
    """AST macro-expander substituting single-expression ``dfun_helpers`` calls inline."""

    def __init__(self, helper_map: Dict[str, Tuple[List[str], ast.expr]]):
        self.helper_map = helper_map

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in self.helper_map:
            params, body_expr = self.helper_map[node.func.id]
            if node.keywords:
                raise NotImplementedError(
                    f"Keyword arguments in helper call {node.func.id}(...) cannot be inlined"
                )
            if len(node.args) != len(params):
                raise NotImplementedError(
                    f"Helper {node.func.id} expects {len(params)} args, got {len(node.args)}"
                )
            subst = dict(zip(params, node.args))

            class _Subst(ast.NodeTransformer):
                def visit_Name(self, n: ast.Name) -> ast.AST:
                    if n.id in subst:
                        return copy.deepcopy(subst[n.id])
                    return n

            expanded = _Subst().visit(copy.deepcopy(body_expr))
            ast.fix_missing_locations(expanded)
            return expanded
        return node


def inline_dfun_helpers(
    expr_src: str,
    helpers: Sequence[Tuple[str, str, str]],
    *,
    max_passes: int = 8,
) -> str:
    """Inline pure single-expression ``dfun_helpers`` into *expr_src*.

    Parameters
    ----------
    expr_src : str
        Python expression string (e.g. from ``sub["dfuns"][sv]``).
    helpers : sequence of ``(name, arg_csv, body_expr)``
        Lowered helper tuples as stored in ``sub["helpers"]`` (e.g.
        ``("sigm_jr", "v, e0, r, v0", "2.0 * e0 / (1.0 + exp(r * (v0 - v)))")``).
    """
    if not helpers:
        return expr_src

    helper_map: Dict[str, Tuple[List[str], ast.expr]] = {}
    for hname, hargs, hbody in helpers:
        params = [a.strip() for a in str(hargs).split(",") if a.strip()]
        try:
            body_ast = ast.parse(str(hbody).strip(), mode="eval").body
        except SyntaxError as exc:
            raise NotImplementedError(
                f"Helper {hname!r} body is not a single expression and cannot be inlined"
            ) from exc
        helper_map[str(hname)] = (params, body_ast)

    # Expand helpers that call earlier helpers (e.g. KIonEx)
    inliner = _HelperInliner(helper_map)
    for _ in range(max_passes):
        changed = False
        for hname, (params, body_ast) in list(helper_map.items()):
            before = ast.unparse(body_ast)
            new_body = inliner.visit(copy.deepcopy(body_ast))
            ast.fix_missing_locations(new_body)
            if ast.unparse(new_body) != before:
                helper_map[hname] = (params, new_body)
                changed = True
        if not changed:
            break

    tree = ast.parse(expr_src, mode="eval")
    inliner = _HelperInliner(helper_map)
    for _ in range(max_passes):
        before = ast.unparse(tree.body)
        tree.body = inliner.visit(tree.body)
        ast.fix_missing_locations(tree)
        after = ast.unparse(tree.body)
        if after == before:
            return after
    return ast.unparse(tree.body)


def render_markdown_code_preview(
    code: str,
    *,
    title: str,
    lang: str,
    note: str = "",
    path: Optional[Path] = None,
    max_lines: Optional[int] = None,
) -> str:
    """Render a syntax-highlighted Jupyter Markdown preview block for generated code."""
    lines = code.splitlines()
    n_lines = len(lines)
    shown = code
    trunc_note = ""
    if max_lines is not None and n_lines > max_lines:
        shown = "\n".join(lines[:max_lines]) + f"\n# ... ({n_lines - max_lines} more lines)"
        trunc_note = f", showing first {max_lines}"
    path_note = f", `{path.name}`" if path is not None else ""
    extra = f"{note}{path_note}{trunc_note}"
    return f"**{title}** (`{n_lines}` lines{extra})\n\n```{lang}\n{shown}\n```"


__all__ = [
    "MODEL_SHORT_TAGS",
    "camel_to_snake",
    "derive_model_stem",
    "inline_dfun_helpers",
    "render_markdown_code_preview",
]
