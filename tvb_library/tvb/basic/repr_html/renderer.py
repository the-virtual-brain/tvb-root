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

"""Zero-JavaScript rich HTML representation renderer for TVB objects in Jupyter."""

from __future__ import annotations

from collections.abc import Mapping as AbcMapping, Sequence as AbcSequence
from dataclasses import dataclass
from html import escape
import itertools
from pathlib import Path
import re
import threading
from typing import Any, Optional, Sequence, Tuple, Union
import uuid


from .plots import HtmlSnippet, PlotGallery


_VALID_KINDS = frozenset({"single", "serial", "parallel"})
_VALID_STATES = frozenset({"neutral", "ready", "unready"})
_MAX_PARALLEL_ITEMS = 8
_MAX_DEPTH = 12
_MAX_FORMAT_DEPTH = 4
_MAX_ARRAY_SCAN_SIZE = 1_000_000
_MAX_FALLBACK_CHARS = 8000
_STYLE_PLACEHOLDER = "#tvb-root-id"

_ID_COUNTER = itertools.count(1)
_ID_LOCK = threading.Lock()

_STYLE_PATH = Path(__file__).with_name("style.css")
_RAW_STYLE_TEXT = _STYLE_PATH.read_text(encoding="utf-8")
# Strip block comments at load time to keep notebook cell outputs compact
_STYLE_TEXT = re.sub(r"/\*.*?\*/", "", _RAW_STYLE_TEXT, flags=re.DOTALL).strip()


def _next_container_token() -> str:
    with _ID_LOCK:
        seq = next(_ID_COUNTER)
    return f"{uuid.uuid4().hex[:12]}-{seq}"


def peek_trait(obj: Any, attr_name: str, default: Any = None) -> Any:
    """Read a neotraits attribute without triggering lazy default instantiation.

    In neotraits, ``Attr.__get__`` instantiates callable/class defaults and
    writes them into ``instance.__dict__``. This helper inspects
    ``obj.__dict__`` first and falls back to the descriptor's ``.default``
    without mutating ``obj``.
    """
    inst_dict = getattr(obj, "__dict__", None)
    if isinstance(inst_dict, dict) and attr_name in inst_dict:
        return inst_dict[attr_name]
    cls_attr = getattr(type(obj), attr_name, None)
    if cls_attr is not None and hasattr(cls_attr, "default"):
        val = cls_attr.default
        return default if val is None else val
    return getattr(obj, attr_name, default)


@dataclass(frozen=True)
class DetailTable:
    """Compact multi-column table rendered inside a collapsible detail panel."""

    headers: Tuple[str, ...]
    rows: Tuple[Tuple[Any, ...], ...]
    caption: Optional[str] = None


class VisualBlock:
    """Declarative visual diagram node for rich HTML rendering.

    Parameters
    ----------
    kind : {"single", "serial", "parallel"}
        Layout primitive for this node.
    children : Any
        Child object(s) to render. For ``"serial"`` and ``"parallel"``, a
        sequence of objects or nested ``VisualBlock`` instances. For
        ``"single"``, optional target object (or empty tuple).
    names : str or Sequence[str], optional
        Header title when a ``str``. On ``"serial"``/``"parallel"`` blocks, a
        sequence of strings supplies per-child role labels.
    details : Mapping, Sequence, DetailTable, or str, optional
        Structured details rendered in a pure-CSS collapsible panel.
    subtitles : str or Sequence[str], optional
        Short secondary line shown beneath the header title.
    status : str or Tuple[str, str], optional
        Visual state palette (``"neutral"``, ``"ready"``, ``"unready"``) or
        a ``(state, badge_label)`` pair such as ``("ready", "Configured")``.
    dash_wrapped : bool, default=True
        Whether container blocks draw a dashed border box around children.
    expanded : bool, optional
        Whether the collapsible details panel starts expanded. Defaults to
        ``False`` for compact notebook output.
    title : str, optional
        Explicit container title when ``names`` is used for per-child labels.
    """

    def __init__(
        self,
        kind: str,
        children: Any = (),
        *,
        names: Optional[Union[str, Sequence[str]]] = None,
        details: Any = None,
        subtitles: Optional[Union[str, Sequence[str]]] = None,
        status: Optional[Union[str, Tuple[str, str]]] = None,
        dash_wrapped: bool = True,
        expanded: Optional[Union[bool, str]] = None,
        title: Optional[str] = None,
    ) -> None:
        if kind not in _VALID_KINDS:
            raise ValueError(
                f"VisualBlock kind must be one of {sorted(_VALID_KINDS)}, got {kind!r}"
            )
        self.kind = kind
        if children is None:
            self.children: Tuple[Any, ...] = ()
        elif isinstance(children, (list, tuple)):
            self.children = tuple(children)
        else:
            self.children = (children,)

        if isinstance(names, str) or names is None:
            self.title = title if title is not None else names
            self.child_names: Optional[Tuple[str, ...]] = None
        else:
            self.title = title
            self.child_names = tuple(str(n) for n in names)

        if isinstance(subtitles, str) or subtitles is None:
            self.subtitle = subtitles
            self.child_subtitles: Optional[Tuple[str, ...]] = None
        else:
            self.subtitle = None
            self.child_subtitles = tuple(str(s) for s in subtitles)

        self.details = details
        self.status = status
        self.dash_wrapped = bool(dash_wrapped)
        self.expanded: Union[bool, str] = (
            "root" if expanded == "root" else (bool(expanded) if expanded is not None else False)
        )


class ReprHTMLMixin:
    """Metaclass-free mixin opting plain classes, dataclasses, and ABCs into rich HTML repr."""

    def _repr_html_(self) -> str:
        return html_repr(self)

    def _repr_mimebundle_(
        self,
        include: Optional[Sequence[str]] = None,
        exclude: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> dict:
        bundle: dict = {}
        inc = set(include) if include is not None else None
        exc = set(exclude) if exclude is not None else set()

        def _want(mime: str) -> bool:
            if mime in exc:
                return False
            return inc is None or mime in inc

        if _want("text/plain"):
            bundle["text/plain"] = _safe_text_fallback(self)
        if _want("text/html"):
            bundle["text/html"] = html_repr(self)
        return bundle


def _parse_status(status: Optional[Union[str, Tuple[str, str]]]) -> Tuple[str, Optional[str]]:
    if status is None:
        return "neutral", None
    if isinstance(status, tuple) and len(status) == 2:
        state, label = status
        state_str = str(state) if str(state) in _VALID_STATES else "neutral"
        label_str = str(label) if label is not None else None
        return state_str, label_str
    state_str = str(status)
    if state_str in _VALID_STATES:
        return state_str, None
    return "neutral", state_str


def _is_sparse_matrix(val: Any) -> bool:
    return (
        hasattr(val, "nnz")
        and hasattr(val, "shape")
        and hasattr(val, "format")
        and isinstance(getattr(val, "shape", None), tuple)
    )


def _is_numpy_scalar(val: Any) -> bool:
    cls_mod = type(val).__module__
    return (
        cls_mod.startswith("numpy")
        and hasattr(val, "item")
        and getattr(val, "ndim", -1) == 0
        and type(val).__name__ != "ndarray"
    )


def _is_ndarray(val: Any) -> bool:
    return (
        hasattr(val, "shape")
        and hasattr(val, "dtype")
        and hasattr(val, "ndim")
        and hasattr(val, "size")
        and isinstance(getattr(val, "shape", None), tuple)
        and not _is_sparse_matrix(val)
        and not _is_numpy_scalar(val)
    )


def _format_float(val: float) -> str:
    try:
        f = float(val)
    except Exception:
        return str(val)
    if f != f:
        return "NaN"
    if f == float("inf"):
        return "inf"
    if f == float("-inf"):
        return "-inf"
    return f"{f:.4g}"


def format_value(
    val: Any,
    *,
    max_len: int = 80,
    max_items: int = 6,
    _depth: int = 0,
) -> str:
    """Format a scientific/Python value into a compact single-line string."""
    if val is None:
        return "None"
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return _format_float(val)
    if isinstance(val, type):
        return f"{val.__name__} (default)"

    # Duck-typed numpy scalar (checked before _is_ndarray so scalars hit item())
    if _is_numpy_scalar(val):
        try:
            return format_value(val.item(), max_len=max_len, max_items=max_items, _depth=_depth + 1)
        except Exception:
            pass

    if _is_sparse_matrix(val):
        fmt = getattr(val, "format", "sparse")
        shape = val.shape
        nnz = val.nnz
        density_part = ""
        if len(shape) == 2 and shape[0] > 0 and shape[1] > 0:
            density = 100.0 * float(nnz) / float(shape[0] * shape[1])
            density_part = f" ({density:.1f}%)"
        return f"sparse {fmt} {shape} nnz={nnz}{density_part}"

    if _is_ndarray(val):
        shape = val.shape
        dtype = str(val.dtype)
        size = int(val.size)
        if size == 0:
            return f"shape={shape} {dtype} (empty)"
        # Avoid forcing host materialization on lazy JAX arrays or O(N) scans on huge arrays
        if type(val).__module__.startswith("jax") or size > _MAX_ARRAY_SCAN_SIZE:
            return f"{shape} {dtype}"
        # Compact scalar for 0-D or 1-D single-element TVB trait parameters
        if len(shape) <= 1 and size == 1:
            try:
                return format_value(
                    val.reshape(()).item(),
                    max_len=max_len,
                    max_items=max_items,
                    _depth=_depth + 1,
                )
            except Exception:
                pass
        kind = getattr(val.dtype, "kind", "")
        if len(shape) == 1 and size <= 4 and kind in ("i", "u", "f", "b"):
            try:
                elems = ", ".join(format_value(x, _depth=_depth + 1) for x in val.tolist())
                return f"[{elems}]"
            except Exception:
                pass
        if kind in ("i", "u", "f"):
            try:
                import numpy as np

                arr_f = np.asarray(val)
                has_nan = bool(np.isnan(arr_f).any()) if kind == "f" else False
                if has_nan:
                    finite = arr_f[np.isfinite(arr_f)]
                    if finite.size > 0:
                        lo, hi = _format_float(finite.min()), _format_float(finite.max())
                        return f"{shape} {dtype} [{lo}, {hi}] (NaN)"
                    tag = "(all NaN)" if bool(np.isnan(arr_f).all()) else "(non-finite)"
                    return f"{shape} {dtype} {tag}"
                lo, hi = _format_float(arr_f.min()), _format_float(arr_f.max())
                return f"{shape} {dtype} [{lo}, {hi}]"
            except Exception:
                return f"{shape} {dtype}"
        return f"{shape} {dtype}"

    if isinstance(val, str):
        clean = " ".join(val.splitlines())
        if len(clean) > max_len:
            return clean[: max_len - 1] + "\u2026"
        return clean

    if isinstance(val, (list, tuple, set, frozenset)):
        open_b, close_b = ("(", ")") if isinstance(val, tuple) else ("[", "]")
        n = len(val)
        if n == 0:
            return f"{open_b}{close_b}"
        if _depth >= _MAX_FORMAT_DEPTH:
            return f"{open_b}\u2026 ({n} items){close_b}"
        items = list(val)
        shown = [
            format_value(x, max_len=24, max_items=3, _depth=_depth + 1)
            for x in items[:max_items]
        ]
        suffix = f", \u2026 (+{n - max_items})" if n > max_items else ""
        out = f"{open_b}{', '.join(shown)}{suffix}{close_b}"
        if len(out) > max_len:
            return out[: max_len - 1] + "\u2026"
        return out

    if isinstance(val, AbcMapping):
        n = len(val)
        if n == 0:
            return "{}"
        if _depth >= _MAX_FORMAT_DEPTH:
            return f"{{\u2026 ({n} keys)}}"
        parts = []
        for idx, (k, v) in enumerate(val.items()):
            if idx >= max_items:
                parts.append(f"\u2026 (+{n - max_items})")
                break
            parts.append(
                f"{k}={format_value(v, max_len=24, max_items=2, _depth=_depth + 1)}"
            )
        out = "{" + ", ".join(parts) + "}"
        if len(out) > max_len:
            return out[: max_len - 1] + "\u2026"
        return out

    if hasattr(val, "_tvb_visual_block_") or hasattr(val, "declarative_attrs"):
        return type(val).__name__

    try:
        text = repr(val)
    except Exception:
        text = f"<{type(val).__name__}>"
    text = " ".join(text.splitlines())
    if len(text) > max_len:
        return text[: max_len - 1] + "\u2026"
    return text


def _safe_text_fallback(obj: Any) -> str:
    """Build a strictly read-only plain-text fallback for untrusted notebooks / GitHub."""
    # Avoid HasTraits.__str__ -> summary_info() which mutates __dict__ via Attr.__get__
    if hasattr(type(obj), "declarative_attrs") and not isinstance(obj, type):
        details = _extract_hastraits_details(obj)
        cls_name = type(obj).__name__
        if not details:
            return f"{cls_name}()"
        lines = [f"{cls_name}("]
        for k, v in details.items():
            lines.append(f"  {k}={v}")
        lines.append(")")
        text = "\n".join(lines)
    else:
        try:
            text = repr(obj)
            if text.startswith("<") and text.endswith(">") and " object at 0x" in text:
                str_text = str(obj)
                if str_text and not (str_text.startswith("<") and " object at 0x" in str_text):
                    text = str_text
        except Exception:
            text = f"<{type(obj).__name__}>"
    if len(text) > _MAX_FALLBACK_CHARS:
        text = text[: _MAX_FALLBACK_CHARS - 20] + "\n... (truncated)"
    return text


def _extract_hastraits_subtitle(obj: Any) -> Optional[str]:
    """Build a read-only compact subtitle for generic HasTraits leaf children."""
    parts = []
    weights = peek_trait(obj, "weights")
    if _is_ndarray(weights) and len(weights.shape) == 2:
        parts.append(f"{weights.shape[0]} regions")
    dt = peek_trait(obj, "dt")
    if isinstance(dt, (int, float)):
        parts.append(f"dt={_format_float(dt)} ms")
    period = peek_trait(obj, "period")
    if isinstance(period, (int, float)):
        parts.append(f"period={_format_float(period)} ms")
    sv = getattr(type(obj), "state_variables", None)
    if sv is None:
        sv = obj.__dict__.get("state_variables")
    if isinstance(sv, (list, tuple)) and sv:
        parts.append(f"{len(sv)} vars")
    if parts:
        return ", ".join(parts[:2])
    return None


def _extract_hastraits_details(obj: Any) -> dict:
    """Strictly read-only summary of a classic HasTraits object without mutating __dict__."""
    cls = type(obj)
    declarative = getattr(cls, "declarative_attrs", ())
    details: dict = {}

    if declarative:
        for attr_name in declarative:
            if attr_name in ("gid", "title"):
                continue
            val = peek_trait(obj, attr_name)
            if val is None:
                continue
            if isinstance(val, type):
                details[attr_name] = f"{val.__name__} (default)"
            elif callable(val) and not _is_ndarray(val):
                details[attr_name] = f"{getattr(val, '__name__', type(val).__name__)} (default)"
            elif hasattr(val, "declarative_attrs") and not isinstance(val, type):
                details[attr_name] = type(val).__name__
            else:
                details[attr_name] = format_value(val)
    return details


def _generic_visual_block(obj: Any) -> VisualBlock:
    """Convert an arbitrary or classic HasTraits object into a clean single VisualBlock."""
    if isinstance(obj, type):
        return VisualBlock(
            "single",
            (),
            names=obj.__name__,
            subtitles="default",
            status="neutral",
        )
    cls_name = type(obj).__name__
    if hasattr(type(obj), "declarative_attrs"):
        return VisualBlock(
            "single",
            (),
            names=cls_name,
            subtitles=_extract_hastraits_subtitle(obj),
            details=_extract_hastraits_details(obj) or None,
            status="neutral",
        )
    if isinstance(obj, AbcMapping):
        return VisualBlock(
            "single",
            (),
            names=cls_name,
            details={str(k): format_value(v) for k, v in obj.items()},
            status="neutral",
        )
    return VisualBlock(
        "single",
        (),
        names=cls_name,
        details={"value": format_value(obj, max_len=200)},
        status="neutral",
    )


def _describe_item_brief(obj: Any, role_name: Optional[str] = None) -> Tuple[str, str]:
    """Produce (name, summary) for overflow summary tables."""
    if isinstance(obj, VisualBlock):
        name = obj.title or role_name or obj.kind
        summary = obj.subtitle or ""
        if not summary and isinstance(obj.status, tuple) and obj.status[1]:
            summary = str(obj.status[1])
        return str(name), str(summary)
    if isinstance(obj, type):
        return role_name or obj.__name__, "default"
    name = role_name or type(obj).__name__
    if hasattr(obj, "_tvb_visual_block_"):
        try:
            vb = obj._tvb_visual_block_()
            if isinstance(vb, VisualBlock):
                label = vb.title or name
                sub = vb.subtitle or ""
                if not sub and isinstance(vb.status, tuple) and vb.status[1]:
                    sub = str(vb.status[1])
                return str(label), str(sub)
        except Exception:
            pass
    if hasattr(type(obj), "declarative_attrs"):
        return str(name), _extract_hastraits_subtitle(obj) or ""
    return str(name), format_value(obj, max_len=60)


class _RenderContext:
    """Per-render state tracking unique checkbox IDs and parallel item caps."""

    def __init__(self, container_token: str, max_parallel_items: int = _MAX_PARALLEL_ITEMS) -> None:
        self.container_token = container_token
        self.max_parallel_items = max_parallel_items
        self._elem_counter = 0

    def next_checkbox_id(self) -> str:
        self._elem_counter += 1
        return f"tvb-chk-{self.container_token}-{self._elem_counter}"


def _render_detail_table(tbl: DetailTable) -> str:
    parts = ['<div class="tvb-subtable-wrap">']
    if tbl.caption:
        parts.append(f'<div class="tvb-subtable-caption">{escape(str(tbl.caption), quote=True)}</div>')
    parts.append('<table class="tvb-data-table"><thead><tr>')
    for h in tbl.headers:
        parts.append(f"<th>{escape(str(h), quote=True)}</th>")
    parts.append("</tr></thead><tbody>")
    for row in tbl.rows:
        parts.append("<tr>")
        for cell in row:
            if isinstance(cell, HtmlSnippet):
                parts.append(f'<td class="tvb-cell-plot">{cell.html}</td>')
            else:
                cell_str = cell if isinstance(cell, str) else format_value(cell)
                parts.append(f"<td>{escape(cell_str, quote=True)}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


def _render_plot_gallery(gallery: PlotGallery) -> str:
    valid = [item.html for item in gallery.items if isinstance(item, HtmlSnippet) and item.html]
    if not valid:
        return ""
    return f'<div class="tvb-plot-gallery">{"".join(valid)}</div>'


def _render_details_html(details: Any) -> str:
    """Render structured details (dict, pairs, DetailTable, plots, or str) into safe HTML."""
    if details is None:
        return ""
    if isinstance(details, HtmlSnippet):
        return f'<div class="tvb-plot-gallery">{details.html}</div>' if details.html else ""
    if isinstance(details, PlotGallery):
        return _render_plot_gallery(details)
    if isinstance(details, DetailTable):
        return _render_detail_table(details) if details.rows else ""
    if isinstance(details, str):
        if not details.strip():
            return ""
        return f'<pre class="tvb-detail-pre">{escape(details, quote=True)}</pre>'

    kv_rows = []
    subtables = []
    galleries = []

    if isinstance(details, AbcMapping):
        items = list(details.items())
    elif isinstance(details, AbcSequence):
        items = list(details)
    else:
        return f'<pre class="tvb-detail-pre">{escape(format_value(details, max_len=300), quote=True)}</pre>'

    for item in items:
        if isinstance(item, DetailTable):
            if item.rows:
                subtables.append(_render_detail_table(item))
        elif isinstance(item, PlotGallery):
            g_html = _render_plot_gallery(item)
            if g_html:
                galleries.append(g_html)
        elif isinstance(item, HtmlSnippet):
            if item.html:
                galleries.append(f'<div class="tvb-plot-gallery">{item.html}</div>')
        elif isinstance(item, tuple) and len(item) == 2:
            k, v = item
            if isinstance(v, DetailTable):
                if v.rows:
                    subtables.append(_render_detail_table(v))
            elif isinstance(v, PlotGallery):
                g_html = _render_plot_gallery(v)
                if g_html:
                    galleries.append(g_html)
            elif isinstance(v, HtmlSnippet):
                if v.html:
                    kv_rows.append((str(k), v))
            else:
                v_str = v if isinstance(v, str) else format_value(v)
                kv_rows.append((str(k), v_str))
        elif isinstance(item, AbcMapping):
            for k, v in item.items():
                if isinstance(v, DetailTable):
                    if v.rows:
                        subtables.append(_render_detail_table(v))
                elif isinstance(v, PlotGallery):
                    g_html = _render_plot_gallery(v)
                    if g_html:
                        galleries.append(g_html)
                elif isinstance(v, HtmlSnippet):
                    if v.html:
                        kv_rows.append((str(k), v))
                else:
                    v_str = v if isinstance(v, str) else format_value(v)
                    kv_rows.append((str(k), v_str))

    chunks = []
    chunks.extend(galleries)
    if kv_rows:
        chunks.append('<table class="tvb-kv-table"><tbody>')
        for k, v in kv_rows:
            if isinstance(v, HtmlSnippet):
                chunks.append(
                    f"<tr><th>{escape(k, quote=True)}</th>"
                    f'<td class="tvb-cell-plot">{v.html}</td></tr>'
                )
            else:
                chunks.append(
                    f"<tr><th>{escape(k, quote=True)}</th>"
                    f"<td>{escape(v, quote=True)}</td></tr>"
                )
        chunks.append("</tbody></table>")
    chunks.extend(subtables)
    return "".join(chunks)


def _render_status_badge(status_label: Optional[str]) -> str:
    if not status_label:
        return ""
    esc_label = escape(status_label, quote=True)
    return (
        f'<span class="tvb-status-badge" title="{esc_label}">'
        f'<span class="tvb-status-icon" aria-hidden="true">i</span>'
        f"<span>{esc_label}</span>"
        f"</span>"
    )


def _render_node(
    obj: Any,
    ctx: _RenderContext,
    ancestors: frozenset,
    depth: int,
    role_name: Optional[str] = None,
    override_subtitle: Optional[str] = None,
) -> str:
    # Cycle & depth protection on non-VisualBlock Python objects
    if not isinstance(obj, VisualBlock):
        obj_id = id(obj)
        if obj_id in ancestors or depth > _MAX_DEPTH:
            raw_label = peek_trait(obj, "name") if hasattr(type(obj), "declarative_attrs") else getattr(obj, "name", None)
            label = raw_label if isinstance(raw_label, str) and raw_label else None
            cls_name = obj.__name__ if isinstance(obj, type) else type(obj).__name__
            ref_text = f"\u21a9 {cls_name} ({label})" if label else f"\u21a9 {cls_name}"
            inner = f'<div class="tvb-cycle-ref">{escape(ref_text, quote=True)}</div>'
            return _wrap_role(inner, role_name)
        next_ancestors = ancestors | {obj_id}
        if not isinstance(obj, type) and hasattr(obj, "_tvb_visual_block_"):
            if depth == 0:
                block = obj._tvb_visual_block_()
                if not isinstance(block, VisualBlock):
                    block = _generic_visual_block(obj)
            else:
                try:
                    block = obj._tvb_visual_block_()
                    if not isinstance(block, VisualBlock):
                        block = _generic_visual_block(obj)
                except Exception:
                    block = _generic_visual_block(obj)
        else:
            block = _generic_visual_block(obj)
    else:
        next_ancestors = ancestors
        block = obj

    html_block = _render_visual_block(
        block, ctx, next_ancestors, depth, override_subtitle=override_subtitle
    )
    return _wrap_role(html_block, role_name)


def _wrap_role(inner_html: str, role_name: Optional[str]) -> str:
    if not role_name:
        return inner_html
    return (
        '<div class="tvb-role-wrap">'
        f'<div class="tvb-role-label">{escape(role_name, quote=True)}</div>'
        f"{inner_html}"
        "</div>"
    )


def _render_visual_block(
    block: VisualBlock,
    ctx: _RenderContext,
    ancestors: frozenset,
    depth: int,
    override_subtitle: Optional[str] = None,
) -> str:
    state, status_label = _parse_status(block.status)
    title = block.title
    subtitle = override_subtitle if override_subtitle is not None else block.subtitle
    details_html = _render_details_html(block.details)

    children_html = ""
    if block.kind == "single":
        if len(block.children) == 1 and title is None and not details_html and block.status is None:
            return _render_node(
                block.children[0],
                ctx,
                ancestors,
                depth + 1,
                override_subtitle=subtitle,
            )
        if title is None and len(block.children) == 1:
            child0 = block.children[0]
            title = child0.__name__ if isinstance(child0, type) else type(child0).__name__
    elif block.kind == "serial":
        items_html = []
        for idx, child in enumerate(block.children):
            c_role = (
                block.child_names[idx]
                if block.child_names is not None and idx < len(block.child_names)
                else None
            )
            c_sub = (
                block.child_subtitles[idx]
                if block.child_subtitles is not None and idx < len(block.child_subtitles)
                else None
            )
            rendered = _render_node(
                child, ctx, ancestors, depth + 1, role_name=c_role, override_subtitle=c_sub
            )
            items_html.append(f'<div class="tvb-serial-item">{rendered}</div>')
        if items_html:
            children_html = f'<div class="tvb-serial">{"".join(items_html)}</div>'
    elif block.kind == "parallel":
        children = block.children
        total = len(children)
        cap = ctx.max_parallel_items
        visible_children = children
        overflow_block: Optional[VisualBlock] = None

        if total > cap:
            shown_count = max(1, cap - 1)
            visible_children = children[:shown_count]
            hidden_children = children[shown_count:]
            overflow_rows = []
            for rel_idx, hidden_child in enumerate(hidden_children):
                orig_idx = shown_count + rel_idx
                h_role = (
                    block.child_names[orig_idx]
                    if block.child_names is not None and orig_idx < len(block.child_names)
                    else None
                )
                b_name, b_sum = _describe_item_brief(hidden_child, role_name=h_role)
                overflow_rows.append((b_name, b_sum))
            overflow_block = VisualBlock(
                "single",
                (),
                names=f"+{len(hidden_children)} more",
                subtitles=f"{total} total",
                details=DetailTable(
                    headers=("Item", "Summary"),
                    rows=tuple(overflow_rows),
                ),
                status="neutral",
            )

        items_html = []
        for idx, child in enumerate(visible_children):
            c_role = (
                block.child_names[idx]
                if block.child_names is not None and idx < len(block.child_names)
                else None
            )
            c_sub = (
                block.child_subtitles[idx]
                if block.child_subtitles is not None and idx < len(block.child_subtitles)
                else None
            )
            rendered = _render_node(
                child, ctx, ancestors, depth + 1, role_name=c_role, override_subtitle=c_sub
            )
            items_html.append(f'<div class="tvb-parallel-item">{rendered}</div>')

        if overflow_block is not None:
            rendered_ov = _render_visual_block(overflow_block, ctx, ancestors, depth + 1)
            items_html.append(f'<div class="tvb-parallel-item">{rendered_ov}</div>')

        if items_html:
            multi_cls = " tvb-parallel-multi" if len(items_html) > 1 else ""
            children_html = f'<div class="tvb-parallel{multi_cls}">{"".join(items_html)}</div>'

    has_header = bool(title or subtitle or status_label)
    has_body = bool(children_html)

    # Pure structural wrapper with no header, no details, and dash_wrapped=False
    if not has_header and not details_html and not block.dash_wrapped:
        return children_html

    classes = ["tvb-block", f"tvb-state-{state}"]
    if has_body:
        classes.append("tvb-has-body")
        if block.dash_wrapped:
            classes.append("tvb-dashed")

    parts = [f'<div class="{" ".join(classes)}">']

    if has_header:
        title_html = f'<span class="tvb-title">{escape(str(title or ""), quote=True)}</span>'
        sub_html = (
            f'<span class="tvb-subtitle">{escape(str(subtitle), quote=True)}</span>'
            if subtitle
            else ""
        )
        badge_html = _render_status_badge(status_label)

        if details_html:
            chk_id = ctx.next_checkbox_id()
            is_expanded = block.expanded is True or (block.expanded == "root" and depth == 0)
            checked_attr = " checked" if is_expanded else ""
            parts.append(
                f'<input class="tvb-toggle" id="{chk_id}" type="checkbox"{checked_attr}>'
                f'<label class="tvb-header" for="{chk_id}">'
                f'<span class="tvb-header-main">'
                f'<span class="tvb-caret" aria-hidden="true"></span>'
                f'<span class="tvb-header-text">{title_html}{sub_html}</span>'
                f"</span>"
                f"{badge_html}"
                f"</label>"
                f'<div class="tvb-details">{details_html}</div>'
            )
        else:
            parts.append(
                f'<div class="tvb-header">'
                f'<span class="tvb-header-main">'
                f'<span class="tvb-header-text">{title_html}{sub_html}</span>'
                f"</span>"
                f"{badge_html}"
                f"</div>"
            )
    elif details_html:
        parts.append(f'<div class="tvb-details tvb-details-always">{details_html}</div>')

    if has_body:
        parts.append(f'<div class="tvb-body">{children_html}</div>')

    parts.append("</div>")
    return "".join(parts)


def html_repr(obj: Any, *, max_parallel_items: int = _MAX_PARALLEL_ITEMS) -> str:
    """Render any TVB object (or VisualBlock) as a self-contained zero-JS HTML diagram."""
    token = _next_container_token()
    root_id = f"tvb-container-{token}"
    css = _STYLE_TEXT.replace(_STYLE_PLACEHOLDER, f"#{root_id}")
    fallback_text = escape(_safe_text_fallback(obj), quote=True)

    ctx = _RenderContext(container_token=token, max_parallel_items=max_parallel_items)
    diagram_html = _render_node(obj, ctx, frozenset(), depth=0)

    return (
        f'<style>{css}</style>'
        f'<div id="{root_id}" class="tvb-top-container">'
        f'<div class="tvb-text-repr-fallback"><pre>{fallback_text}</pre></div>'
        f'<div class="tvb-container" hidden>{diagram_html}</div>'
        f"</div>"
    )
