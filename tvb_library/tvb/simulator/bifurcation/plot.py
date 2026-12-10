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

"""Headless-safe Matplotlib plotting for 1D and 2D bifurcation diagrams."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from tvb.simulator.bifurcation.types import (
    BifurcationBranch,
    BifurcationDiagram,
    ObservableSpec,
    SpecialPoint,
    eval_observable,
    observable_label,
)

_DEFAULT_SKIP_KINDS = frozenset({"EP", "MX", "RG"})

_SP_1D_STYLE: dict[str, dict[str, Any]] = {
    "LP": {"marker": "o", "color": "#1f5aa6", "s": 42, "zorder": 5},
    "HB": {"marker": "s", "color": "#c0392b", "s": 44, "zorder": 6},
    "BP": {"marker": "D", "color": "#8e44ad", "s": 42, "zorder": 5},
    "LPC": {"marker": "^", "color": "#1e8449", "s": 48, "zorder": 6},
    "BPC": {"marker": "v", "color": "#16a085", "s": 48, "zorder": 6},
    "PD": {"marker": "P", "color": "#d35400", "s": 50, "zorder": 6},
    "TR": {"marker": "*", "color": "#0e6655", "s": 68, "zorder": 6},
    "UZ": {"marker": "x", "color": "#34495e", "s": 36, "zorder": 5},
}

_BRANCH_2D_STYLE: dict[str, dict[str, Any]] = {
    "LP2": {"color": "#1f5aa6", "linestyle": "-", "linewidth": 2.0, "label": "LP"},
    "HB2": {"color": "#c0392b", "linestyle": "-", "linewidth": 2.0, "label": "HB"},
    "LPC2": {"color": "#1e8449", "linestyle": "--", "linewidth": 1.9, "label": "LPC"},
    "BPC2": {"color": "#16a085", "linestyle": ":", "linewidth": 1.9, "label": "BPC"},
    "PD2": {"color": "#d35400", "linestyle": "-", "linewidth": 1.9, "label": "PD"},
    "TR2": {"color": "#0e6655", "linestyle": "-", "linewidth": 1.9, "label": "TR"},
    "HOM2": {"color": "#7d3c98", "linestyle": "-.", "linewidth": 2.0, "label": "HOM"},
}

_CODIM2_SP_STYLE: dict[str, dict[str, Any]] = {
    "CP": {"marker": "^", "color": "#1f5aa6", "s": 60, "zorder": 7},
    "BT": {"marker": "s", "color": "#c0392b", "s": 56, "zorder": 7},
    "GH": {"marker": "D", "color": "#d35400", "s": 54, "zorder": 7},
    "ZH": {"marker": "P", "color": "#7d3c98", "s": 60, "zorder": 7},
    "HH": {"marker": "*", "color": "#1e8449", "s": 76, "zorder": 7},
}


def _split_stability_segments(stable: np.ndarray) -> list[tuple[bool, slice]]:
    """Split a boolean stability array into contiguous segments with 1-point overlap."""
    n = int(stable.size)
    if n == 0:
        return []
    segments: list[tuple[bool, slice]] = []
    start = 0
    cur = bool(stable[0])
    for i in range(1, n):
        st = bool(stable[i])
        if st != cur:
            # Include index i at end of previous segment so curve has no visual gap.
            segments.append((cur, slice(start, i + 1)))
            start = i
            cur = st
    segments.append((cur, slice(start, n)))
    return segments


def _normalize_input(
    diagram_or_branch: BifurcationDiagram | BifurcationBranch | Sequence[BifurcationBranch],
) -> tuple[str, list[BifurcationBranch]]:
    if isinstance(diagram_or_branch, BifurcationDiagram):
        return diagram_or_branch.model_name, list(diagram_or_branch.branches)
    if isinstance(diagram_or_branch, BifurcationBranch):
        return diagram_or_branch.model_name, [diagram_or_branch]
    branches = list(diagram_or_branch)
    model_name = branches[0].model_name if branches else ""
    return model_name, branches


def plot_diagram(
    diagram_or_branch: BifurcationDiagram | BifurcationBranch | Sequence[BifurcationBranch],
    observable: ObservableSpec = 0,
    ax: Any = None,
    *,
    mode: str = "auto",
    show_special_points: bool = True,
    label_special_points: bool = True,
    skip_kinds: Sequence[str] = ("EP", "MX", "RG"),
    legend: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] = (7.5, 4.8),
) -> Any:
    """Plot a 1D or 2D bifurcation diagram using Matplotlib.

    Works completely headlessly (e.g. under the ``Agg`` backend).

    Parameters
    ----------
    diagram_or_branch : BifurcationDiagram, BifurcationBranch, or sequence
        Diagram or branch(es) to plot.
    observable : int, str, or callable, optional
        State-space observable plotted on the vertical axis for 1D diagrams
        (e.g. ``0``, ``"V"``, ``"y1 - y2"``, ``"L2"``, or a callable).
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw onto. If ``None``, a new figure and axes are created.
    mode : {'auto', '1d', '2d'}, optional
        Force 1D or 2D view, or auto-detect from the contained branches.
    show_special_points : bool, optional
        Draw markers for detected bifurcation points (default ``True``).
    label_special_points : bool, optional
        Annotate special points with their bifurcation code (default ``True``).
    skip_kinds : sequence of str, optional
        Special-point kinds omitted from markers (default ``("EP", "MX", "RG")``).
    legend : bool, optional
        Add a deduplicated legend when artists have labels (default ``True``).
    title : str, optional
        Plot title (defaults to ``"<model_name> bifurcation diagram"``).
    figsize : (float, float), optional
        Figure size used when *ax* is ``None``.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the plotted bifurcation diagram.

    Notes
    -----
    For limit-cycle (``"LC"``) branches, upper and lower envelopes are computed
    by applying *observable* to the component-wise extrema ``u`` and ``u_min``
    recorded over each periodic orbit. For single state variables this yields
    exact orbit extrema; for multi-variable expressions (e.g. ``"y1 - y2"`` or
    ``"L2"``) it combines component-wise extrema rather than simultaneous orbit
    snapshots.
    """
    import matplotlib.pyplot as plt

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

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    skip_set = {str(k).upper() for k in skip_kinds}
    seen_labels: set[str] = set()

    def _dedup_label(lbl: str) -> str | None:
        if lbl in seen_labels:
            return None
        seen_labels.add(lbl)
        return lbl

    if is_2d:
        active = branches_2d
        for br in active:
            if len(br) == 0 or br.param2 is None:
                continue
            st = _BRANCH_2D_STYLE.get(
                br.kind,
                {"color": "#1f5aa6", "linestyle": "-", "linewidth": 2.0, "label": br.kind},
            )
            ax.plot(
                br.param1,
                br.param2,
                color=st["color"],
                linestyle=st["linestyle"],
                linewidth=st["linewidth"],
                label=_dedup_label(st["label"]),
            )
            if show_special_points:
                for sp in br.special_points_list:
                    if sp.kind.upper() in skip_set or sp.param2 is None:
                        continue
                    sp_st = _CODIM2_SP_STYLE.get(
                        sp.kind.upper(),
                        {"marker": "o", "color": "#2c3e50", "s": 44, "zorder": 7},
                    )
                    ax.scatter(
                        [sp.param1],
                        [sp.param2],
                        marker=sp_st["marker"],
                        color=sp_st["color"],
                        s=sp_st["s"],
                        edgecolors="white",
                        linewidths=0.7,
                        zorder=sp_st["zorder"],
                        label=_dedup_label(sp.kind),
                    )
                    if label_special_points:
                        ax.annotate(
                            sp.kind,
                            xy=(sp.param1, sp.param2),
                            xytext=(4, 4),
                            textcoords="offset points",
                            fontsize=8,
                            fontweight="bold",
                            color=sp_st["color"],
                        )

        p1_lbl = active[0].param_names[0] if active and active[0].param_names else "param1"
        p2_lbl = (
            active[0].param_names[1]
            if active and len(active[0].param_names) >= 2
            else "param2"
        )
        ax.set_xlabel(p1_lbl)
        ax.set_ylabel(p2_lbl)
    else:
        active = branches_1d
        for br in active:
            if len(br) == 0:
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
                    color = "#1e8449" if is_stable else "#d35400"
                    ls = "-" if is_stable else "--"
                    lw = 2.4 if is_stable else 1.8
                    lbl = "LC (stable)" if is_stable else "LC (unstable)"
                    ax.plot(
                        x_seg,
                        y_main[sl],
                        color=color,
                        linestyle=ls,
                        linewidth=lw,
                        label=_dedup_label(lbl),
                    )
                    if y_min is not None:
                        ax.plot(
                            x_seg,
                            y_min[sl],
                            color=color,
                            linestyle=ls,
                            linewidth=lw,
                        )
                else:
                    color = "#1f5aa6" if is_stable else "#7f8c8d"
                    ls = "-" if is_stable else "--"
                    lw = 2.0 if is_stable else 1.6
                    lbl = "EP (stable)" if is_stable else "EP (unstable)"
                    ax.plot(
                        x_seg,
                        y_main[sl],
                        color=color,
                        linestyle=ls,
                        linewidth=lw,
                        label=_dedup_label(lbl),
                    )

            if show_special_points:
                for sp in br.special_points_list:
                    if sp.kind.upper() in skip_set or sp.state.size == 0:
                        continue
                    try:
                        y_sp = float(eval_observable(sp.state, sp.state_names, observable))
                    except Exception:
                        continue
                    sp_st = _SP_1D_STYLE.get(
                        sp.kind.upper(),
                        {"marker": "o", "color": "#2c3e50", "s": 40, "zorder": 5},
                    )
                    ax.scatter(
                        [sp.param1],
                        [y_sp],
                        marker=sp_st["marker"],
                        color=sp_st["color"],
                        s=sp_st["s"],
                        edgecolors="white" if sp_st["marker"] != "x" else None,
                        linewidths=0.7 if sp_st["marker"] != "x" else 1.2,
                        zorder=sp_st["zorder"],
                        label=_dedup_label(sp.kind),
                    )
                    if label_special_points:
                        ax.annotate(
                            sp.kind,
                            xy=(sp.param1, y_sp),
                            xytext=(4, 4),
                            textcoords="offset points",
                            fontsize=8,
                            fontweight="bold",
                            color=sp_st["color"],
                        )

        p1_lbl = active[0].param_names[0] if active and active[0].param_names else "param1"
        s_names = active[0].state_names if active else ()
        y_lbl = observable_label(s_names, observable)
        ax.set_xlabel(p1_lbl)
        ax.set_ylabel(y_lbl)

    if title is None:
        title = f"{model_name} bifurcation diagram" if model_name else "Bifurcation diagram"
    ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.5)
    if legend and seen_labels:
        ax.legend(frameon=True, fontsize=8)
    return ax


__all__ = ["plot_diagram"]
