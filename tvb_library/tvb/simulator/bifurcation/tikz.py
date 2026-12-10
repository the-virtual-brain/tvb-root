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

"""Publication-ready PGFPlots / TikZ LaTeX export for bifurcation diagrams."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Sequence

import numpy as np

from tvb.simulator.bifurcation.plot import _normalize_input, _split_stability_segments
from tvb.simulator.bifurcation.types import (
    BifurcationBranch,
    BifurcationDiagram,
    ObservableSpec,
    eval_observable,
    observable_label,
)

_TIKZ_2D_STYLES: dict[str, str] = {
    "LP2": "blue!75!black, thick, no marks",
    "HB2": "red!75!black, thick, no marks",
    "LPC2": "green!60!black, thick, dashed, no marks",
    "BPC2": "teal!75!black, thick, dotted, no marks",
    "PD2": "orange!85!black, thick, no marks",
    "TR2": "cyan!70!black, thick, no marks",
    "HOM2": "violet!80!black, thick, dash pattern=on 6pt off 3pt on 2pt off 3pt, no marks",
}


_LATEX_SPECIAL_RE = re.compile(r"([\\{}$&%#_^~])")
_LATEX_ESCAPES: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
    "_": r"\_",
    "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
}


def _escape_latex(text: str) -> str:
    """Escape LaTeX special characters in a single pass."""
    return _LATEX_SPECIAL_RE.sub(lambda m: _LATEX_ESCAPES[m.group(1)], str(text))


def _fmt_coords(xs: np.ndarray, ys: np.ndarray) -> str | None:
    """Format 1D coordinate arrays into a PGFPlots ``coordinates { ... }`` block.

    Returns ``None`` when fewer than two finite coordinate pairs remain.
    """
    pairs = [
        f"({float(x):.6g},{float(y):.6g})"
        for x, y in zip(xs, ys)
        if np.isfinite(x) and np.isfinite(y)
    ]
    if len(pairs) < 2:
        return None
    return "coordinates {" + " ".join(pairs) + "}"


def export_diagram_tikz(
    diagram_or_branch: BifurcationDiagram | BifurcationBranch | Sequence[BifurcationBranch],
    path: str | Path | None = None,
    observable: ObservableSpec = 0,
    *,
    mode: str = "auto",
    show_special_points: bool = True,
    skip_kinds: Sequence[str] = ("EP", "MX", "RG"),
    width: str = "12cm",
    height: str = "8cm",
    title: str | None = None,
    standalone: bool = True,
) -> str:
    """Export a 1D or 2D bifurcation diagram to publication-ready PGFPlots / TikZ LaTeX.

    Parameters
    ----------
    diagram_or_branch : BifurcationDiagram, BifurcationBranch, or sequence
        Diagram or branch(es) to export.
    path : str or pathlib.Path, optional
        If provided, writes the generated ``.tex`` source to *path* (UTF-8).
    observable : int, str, or callable, optional
        Observable plotted on the vertical axis for 1D diagrams.
    mode : {'auto', '1d', '2d'}, optional
        Force 1D or 2D view, or auto-detect from the contained branches.
    show_special_points : bool, optional
        Include labeled TikZ nodes for bifurcation points (default ``True``).
    skip_kinds : sequence of str, optional
        Special-point kinds omitted from markers (default ``("EP", "MX", "RG")``).
    width, height : str, optional
        PGFPlots axis dimensions (defaults ``"12cm"``, ``"8cm"``).
    title : str, optional
        Axis title (defaults to ``"<model_name> bifurcation diagram"``).
    standalone : bool, optional
        Wrap in a complete ``standalone`` LaTeX document (default ``True``).
        Set ``False`` to emit only ``\\begin{tikzpicture}...\\end{tikzpicture}``.

    Returns
    -------
    str
        Generated LaTeX / TikZ source code.
    """
    model_name, all_branches = _normalize_input(diagram_or_branch)
    branches_1d = [b for b in all_branches if not b.is_2d]
    branches_2d = [b for b in all_branches if b.is_2d]

    if mode == "2d":
        is_2d = True
    elif mode == "1d":
        is_2d = False
    elif mode == "auto":
        is_2d = bool(branches_2d) and not bool(branches_1d)
    else:
        raise ValueError(f"mode must be 'auto', '1d', or '2d'; got {mode!r}.")

    skip_set = {str(k).upper() for k in skip_kinds}
    plots: list[str] = []
    sp_nodes: list[str] = []

    if is_2d:
        active = branches_2d
        p1_name = active[0].param_names[0] if active and active[0].param_names else "p1"
        p2_name = (
            active[0].param_names[1]
            if active and len(active[0].param_names) >= 2
            else "p2"
        )
        xlabel = _escape_latex(p1_name)
        ylabel = _escape_latex(p2_name)

        for br in active:
            if len(br) < 2 or br.param2 is None:
                continue
            coords = _fmt_coords(br.param1, br.param2)
            if coords is not None:
                style = _TIKZ_2D_STYLES.get(br.kind, "blue!75!black, thick, no marks")
                plots.append(f"    \\addplot[{style}] {coords};")
            if show_special_points:
                for sp in br.special_points_list:
                    if sp.kind.upper() in skip_set or sp.param2 is None:
                        continue
                    if not (np.isfinite(sp.param1) and np.isfinite(sp.param2)):
                        continue
                    lbl = _escape_latex(sp.kind)
                    sp_nodes.append(
                        f"    \\node[circle, fill=black, inner sep=1.5pt, "
                        f"label={{[font=\\tiny]above right:{lbl}}}] "
                        f"at (axis cs:{sp.param1:.6g},{sp.param2:.6g}) {{}};"
                    )
    else:
        active = branches_1d
        p1_name = active[0].param_names[0] if active and active[0].param_names else "p"
        s_names = active[0].state_names if active else ()
        xlabel = _escape_latex(p1_name)
        ylabel = _escape_latex(observable_label(s_names, observable))

        for br in active:
            if len(br) < 2:
                continue
            y_main = br.observable(observable, field="u")
            y_min = (
                br.observable(observable, field="u_min")
                if (br.is_lc and br.u_min is not None)
                else None
            )
            for is_stable, sl in _split_stability_segments(br.stable):
                x_seg = br.param1[sl]
                if x_seg.size < 2:
                    continue
                if br.is_lc:
                    style = (
                        "green!60!black, very thick, no marks"
                        if is_stable
                        else "orange!85!black, thick, dashed, no marks"
                    )
                    coords_main = _fmt_coords(x_seg, y_main[sl])
                    if coords_main is not None:
                        plots.append(f"    \\addplot[{style}] {coords_main};")
                    if y_min is not None:
                        coords_min = _fmt_coords(x_seg, y_min[sl])
                        if coords_min is not None:
                            plots.append(f"    \\addplot[{style}] {coords_min};")
                else:
                    style = (
                        "blue!75!black, thick, no marks"
                        if is_stable
                        else "gray, thick, dashed, no marks"
                    )
                    coords_main = _fmt_coords(x_seg, y_main[sl])
                    if coords_main is not None:
                        plots.append(f"    \\addplot[{style}] {coords_main};")

            if show_special_points:
                for sp in br.special_points_list:
                    if sp.kind.upper() in skip_set or sp.state.size == 0:
                        continue
                    try:
                        y_sp = float(eval_observable(sp.state, sp.state_names, observable))
                    except Exception:
                        continue
                    if not (np.isfinite(sp.param1) and np.isfinite(y_sp)):
                        continue
                    lbl = _escape_latex(sp.kind)
                    sp_nodes.append(
                        f"    \\node[circle, draw=black, fill=white, inner sep=1.5pt, "
                        f"label={{[font=\\tiny]above right:{lbl}}}] "
                        f"at (axis cs:{sp.param1:.6g},{y_sp:.6g}) {{}};"
                    )

    if title is None:
        title_str = (
            f"{_escape_latex(model_name)} bifurcation diagram"
            if model_name
            else "Bifurcation diagram"
        )
    else:
        title_str = _escape_latex(title)

    body_lines = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[",
        f"    width={width}, height={height},",
        f"    xlabel={{{xlabel}}}, ylabel={{{ylabel}}},",
        f"    title={{{title_str}}},",
        "    grid=major,",
        "    enlargelimits=true,",
        "]",
    ]
    body_lines.extend(plots)
    body_lines.extend(sp_nodes)
    body_lines.extend([r"\end{axis}", r"\end{tikzpicture}"])
    tikz_body = "\n".join(body_lines) + "\n"

    if standalone:
        tex = (
            r"\documentclass[border=5pt]{standalone}" + "\n"
            r"\usepackage{pgfplots}" + "\n"
            r"\usepackage{tikz}" + "\n"
            r"\pgfplotsset{compat=1.17}" + "\n"
            r"\begin{document}" + "\n"
            + tikz_body
            + r"\end{document}" + "\n"
        )
    else:
        tex = tikz_body

    if path is not None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(tex, encoding="utf-8")

    return tex


__all__ = ["export_diagram_tikz"]
