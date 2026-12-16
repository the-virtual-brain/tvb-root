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

"""Lightweight, zero-JS thumbnail generators (stdlib PNG heatmaps & inline SVG sparklines)."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from html import escape
import math
import struct
from typing import Any, Optional, Sequence, Tuple
import zlib


@dataclass(frozen=True)
class HtmlSnippet:
    """Trusted, pre-escaped HTML fragment emitted by internal thumbnail helpers."""

    html: str


@dataclass(frozen=True)
class PlotGallery:
    """Horizontal row of compact plot thumbnails rendered inside a details panel."""

    items: Tuple[HtmlSnippet, ...]


# ---------------------------------------------------------------------------
# Compact perceptually-uniform colormap LUTs (256 x 3 uint8, built lazily)
# ---------------------------------------------------------------------------

_VIRIDIS_ANCHORS = (
    (68, 1, 84),
    (72, 35, 116),
    (64, 67, 135),
    (52, 94, 141),
    (41, 120, 142),
    (32, 144, 140),
    (34, 167, 132),
    (68, 190, 112),
    (121, 209, 81),
    (189, 222, 38),
    (253, 231, 37),
)

_PLASMA_ANCHORS = (
    (13, 8, 135),
    (70, 3, 159),
    (114, 1, 168),
    (156, 23, 158),
    (189, 55, 134),
    (216, 87, 107),
    (237, 121, 83),
    (251, 159, 58),
    (253, 202, 38),
    (240, 249, 33),
)

_RDBU_ANCHORS = (
    (33, 102, 172),
    (67, 147, 195),
    (146, 197, 222),
    (209, 229, 240),
    (247, 247, 247),
    (253, 219, 199),
    (244, 165, 130),
    (214, 96, 77),
    (178, 24, 43),
)

_NAN_RGB = (236, 72, 153)  # Bright pink for NaN visibility
_LUT_CACHE: dict = {}


def _get_lut(name: str):
    if name in _LUT_CACHE:
        return _LUT_CACHE[name]
    import numpy as np

    anchors = {
        "viridis": _VIRIDIS_ANCHORS,
        "plasma": _PLASMA_ANCHORS,
        "rdbu": _RDBU_ANCHORS,
    }.get(name, _VIRIDIS_ANCHORS)

    anc = np.asarray(anchors, dtype=np.float64)
    x_anc = np.linspace(0.0, 1.0, anc.shape[0])
    x_out = np.linspace(0.0, 1.0, 256)
    lut = np.empty((256, 3), dtype=np.uint8)
    for ch in range(3):
        lut[:, ch] = np.clip(np.round(np.interp(x_out, x_anc, anc[:, ch])), 0, 255).astype(np.uint8)
    _LUT_CACHE[name] = lut
    return lut


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)


def _encode_rgb_png_b64(rgb) -> str:
    """Encode an (H, W, 3) uint8 RGB array to a base64 PNG string using stdlib only."""
    import numpy as np

    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, c = arr.shape
    if c != 3 or h <= 0 or w <= 0:
        raise ValueError(f"Expected (H, W, 3) uint8 image, got {arr.shape}")

    # Prefix each scanline with filter byte 0 (None)
    raw = bytearray()
    row_bytes = arr.tobytes()
    stride = w * 3
    for y in range(h):
        raw.append(0)
        raw.extend(row_bytes[y * stride : (y + 1) * stride])

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def _encode_rgba_png_b64(rgba) -> str:
    """Encode an (H, W, 4) uint8 RGBA array to a base64 PNG string using stdlib only."""
    import numpy as np

    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    h, w, c = arr.shape
    if c != 4 or h <= 0 or w <= 0:
        raise ValueError(f"Expected (H, W, 4) uint8 image, got {arr.shape}")

    raw = bytearray()
    row_bytes = arr.tobytes()
    stride = w * 4
    for y in range(h):
        raw.append(0)
        raw.extend(row_bytes[y * stride : (y + 1) * stride])

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def _fmt_tick(val: float) -> str:
    if not math.isfinite(val):
        return "NaN" if math.isnan(val) else ("inf" if val > 0 else "-inf")
    if val == 0.0:
        return "0"
    abs_v = abs(val)
    if abs_v >= 1000.0 or abs_v < 1e-2:
        return f"{val:.2g}"
    return f"{val:.3g}"


def _downsample_matrix(mat: Any, max_pixels: int = 80):
    """Return a compact 2D float64 grid (<= max_pixels per side) without densifying sparse matrices."""
    import numpy as np

    is_sparse = (
        hasattr(mat, "nnz")
        and hasattr(mat, "shape")
        and hasattr(mat, "tocoo")
        and isinstance(getattr(mat, "shape", None), tuple)
    )

    if is_sparse:
        shape = mat.shape
        if len(shape) != 2 or shape[0] == 0 or shape[1] == 0:
            return None
        h, w = int(shape[0]), int(shape[1])
        out_h = min(h, max_pixels)
        out_w = min(w, max_pixels)
        coo = mat.tocoo()
        grid = np.zeros((out_h, out_w), dtype=np.float64)
        if coo.nnz == 0:
            return grid
        r_bin = (coo.row.astype(np.int64) * out_h) // h
        c_bin = (coo.col.astype(np.int64) * out_w) // w
        data = np.asarray(coo.data, dtype=np.float64)

        if out_h == h and out_w == w:
            # Sum duplicates (standard COO semantics)
            np.add.at(grid, (r_bin, c_bin), data)
        else:
            # Preserve thin sparse bands/diagonals using signed-magnitude max per bin
            abs_grid = np.full((out_h, out_w), -1.0, dtype=np.float64)
            for rb, cb, val in zip(r_bin.tolist(), c_bin.tolist(), data.tolist()):
                if math.isnan(val):
                    grid[rb, cb] = float("nan")
                    abs_grid[rb, cb] = float("inf")
                elif abs(val) > abs_grid[rb, cb]:
                    abs_grid[rb, cb] = abs(val)
                    grid[rb, cb] = val
        return grid

    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return None
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h <= max_pixels and w <= max_pixels:
        return arr

    # Guard against huge dense matrices (> 4M elements) via fast striding first
    if h * w > 4_000_000:
        step_r = max(1, h // (max_pixels * 2))
        step_c = max(1, w // (max_pixels * 2))
        arr = arr[::step_r, ::step_c]
        h, w = int(arr.shape[0]), int(arr.shape[1])

    out_h = min(h, max_pixels)
    out_w = min(w, max_pixels)
    r_bin = (np.arange(h, dtype=np.int64) * out_h) // h
    c_bin = (np.arange(w, dtype=np.int64) * out_w) // w

    # Fast separable block-mean: average along rows, then columns
    nan_mask = np.isnan(arr)
    safe = np.where(nan_mask, 0.0, arr)
    valid = (~nan_mask).astype(np.float64)

    row_sum = np.zeros((out_h, w), dtype=np.float64)
    row_cnt = np.zeros((out_h, w), dtype=np.float64)
    np.add.at(row_sum, r_bin, safe)
    np.add.at(row_cnt, r_bin, valid)

    grid_sum = np.zeros((out_h, out_w), dtype=np.float64)
    grid_cnt = np.zeros((out_h, out_w), dtype=np.float64)
    np.add.at(grid_sum.T, c_bin, row_sum.T)
    np.add.at(grid_cnt.T, c_bin, row_cnt.T)

    with np.errstate(divide="ignore", invalid="ignore"):
        grid = np.where(grid_cnt > 0.0, grid_sum / grid_cnt, np.nan)
    return grid


def matrix_heatmap_html(
    mat: Any,
    *,
    title: str,
    scale: str = "log1p",
    cmap: str = "viridis",
    unit: str = "",
    max_pixels: int = 80,
    display_size: int = 88,
) -> Optional[HtmlSnippet]:
    """Build a compact PNG matrix heatmap with a themed HTML/CSS colorbar.

    Parameters
    ----------
    mat : ndarray or scipy.sparse matrix
        2D matrix to visualize.
    title : str
        Short caption above the thumbnail (e.g. ``"weights"``).
    scale : {"log1p", "linear"}, default="log1p"
        Color mapping scale. Negative values under ``"log1p"`` automatically
        use symmetric signed ``sign(x) * log1p(|x|)`` with a diverging ``rdbu``
        colormap.
    cmap : {"viridis", "plasma", "rdbu"}, default="viridis"
        Colormap LUT name.
    unit : str, optional
        Optional unit suffix on colorbar max label (e.g. ``"mm"``).
    max_pixels : int, default=80
        Maximum internal PNG pixel dimension before downsampling.
    display_size : int, default=88
        Target display size in CSS pixels for the longer axis.
    """
    import numpy as np

    grid = _downsample_matrix(mat, max_pixels=max_pixels)
    if grid is None:
        return None

    h, w = grid.shape
    nan_mask = ~np.isfinite(grid)
    finite = grid[~nan_mask]
    has_nan = bool(nan_mask.any())

    if finite.size == 0:
        vmin = 0.0
        vmax = 0.0
        eff_cmap = cmap
        scale_tag = "all NaN"
        norm = np.zeros_like(grid)
    else:
        vmin = float(finite.min())
        vmax = float(finite.max())
        if vmin < 0.0:
            eff_cmap = "rdbu"
            max_abs = max(abs(vmin), abs(vmax))
            if scale == "log1p":
                z = np.sign(grid) * np.log1p(np.abs(grid))
                z_lim = math.log1p(max_abs)
                scale_tag = "\u00b1log1p"
            else:
                z = grid
                z_lim = max_abs
                scale_tag = "linear"
            if z_lim > 0.0:
                norm = 0.5 + 0.5 * (z / z_lim)
            else:
                norm = np.full_like(grid, 0.5)
            vmin = -max_abs
            vmax = max_abs
        else:
            eff_cmap = cmap
            if scale == "log1p":
                z = np.log1p(np.maximum(grid, 0.0))
                z_min = math.log1p(max(vmin, 0.0))
                z_max = math.log1p(max(vmax, 0.0))
                scale_tag = "log1p"
            else:
                z = grid
                z_min = vmin
                z_max = vmax
                scale_tag = "linear"
            span = z_max - z_min
            if span > 0.0:
                norm = (z - z_min) / span
            else:
                norm = np.zeros_like(grid)

    lut = _get_lut(eff_cmap)
    idx = np.clip(np.round(np.where(nan_mask, 0.0, norm) * 255.0), 0, 255).astype(np.uint8)
    rgb = lut[idx]
    if has_nan:
        rgb = rgb.copy()
        rgb[nan_mask] = _NAN_RGB

    b64 = _encode_rgb_png_b64(rgb)

    # Preserve rectangular aspect ratio while keeping both sides legible
    if h >= w:
        disp_h = display_size
        disp_w = max(24, int(round(display_size * (w / float(h)))))
    else:
        disp_w = display_size
        disp_h = max(24, int(round(display_size * (h / float(w)))))

    raw_shape = getattr(mat, "shape", (h, w))
    shape_txt = f"{raw_shape[0]}\u00d7{raw_shape[1]}"
    meta_parts = [shape_txt]
    if scale_tag != "linear":
        meta_parts.append(scale_tag)
    if has_nan:
        meta_parts.append("NaN")

    max_lbl = _fmt_tick(vmax) + (f" {unit}" if unit else "")
    min_lbl = _fmt_tick(vmin)
    cbar_cls = f"tvb-cbar-bar tvb-cbar-{eff_cmap}"
    alt_txt = escape(f"{title} ({shape_txt}, {scale_tag})", quote=True)

    html = (
        '<div class="tvb-plot-card">'
        f'<div class="tvb-plot-title">{escape(title, quote=True)}'
        f' <span class="tvb-plot-meta">{escape(", ".join(meta_parts), quote=True)}</span></div>'
        '<div class="tvb-heatmap-row">'
        f'<img class="tvb-heatmap-img" src="data:image/png;base64,{b64}" '
        f'width="{disp_w}" height="{disp_h}" alt="{alt_txt}">'
        '<div class="tvb-cbar">'
        f'<div class="{cbar_cls}"></div>'
        '<div class="tvb-cbar-ticks">'
        f'<span>{escape(max_lbl, quote=True)}</span>'
        f'<span>{escape(min_lbl, quote=True)}</span>'
        "</div>"
        "</div>"
        "</div>"
        "</div>"
    )
    return HtmlSnippet(html)


# ---------------------------------------------------------------------------
# Inline SVG marimo-style distribution & histogram sparklines
# ---------------------------------------------------------------------------


def _build_pdf_svg(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    x_min_lbl: str,
    x_max_lbl: str,
    aria_label: str,
    width: int = 96,
    height: int = 24,
    show_bounds: bool = False,
) -> HtmlSnippet:
    pad_x = 3.0
    pad_top = 3.0
    pad_bot = 2.0
    plot_w = width - 2.0 * pad_x
    plot_h = height - pad_top - pad_bot

    x_lo = float(xs[0])
    x_hi = float(xs[-1])
    x_span = x_hi - x_lo if x_hi > x_lo else 1.0
    y_max = max((float(y) for y in ys if math.isfinite(y)), default=1.0)
    if y_max <= 0.0:
        y_max = 1.0

    pts = []
    for x, y in zip(xs, ys):
        yv = float(y) if math.isfinite(y) and y > 0.0 else 0.0
        px = pad_x + ((float(x) - x_lo) / x_span) * plot_w
        py = pad_top + plot_h - (yv / y_max) * plot_h
        pts.append((px, py))

    base_y = pad_top + plot_h
    line_d = "M " + " L ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
    area_d = f"M {pts[0][0]:.1f},{base_y:.1f} " + " ".join(f"L {px:.1f},{py:.1f}" for px, py in pts) + f" L {pts[-1][0]:.1f},{base_y:.1f} Z"

    svg = (
        f'<svg class="tvb-dist-svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(aria_label, quote=True)}">'
        f'<line class="tvb-dist-axis" x1="{pad_x:.1f}" y1="{base_y:.1f}" x2="{width - pad_x:.1f}" y2="{base_y:.1f}"/>'
        f'<path class="tvb-dist-area" d="{area_d}"/>'
        f'<path class="tvb-dist-line" d="{line_d}"/>'
        "</svg>"
    )
    if not show_bounds:
        return HtmlSnippet(svg)

    wrapped = (
        '<div class="tvb-spark-wrap">'
        f"{svg}"
        '<div class="tvb-spark-bounds">'
        f"<span>{escape(x_min_lbl, quote=True)}</span>"
        f"<span>{escape(x_max_lbl, quote=True)}</span>"
        "</div>"
        "</div>"
    )
    return HtmlSnippet(wrapped)


def svg_distribution_pdf(
    dist_kind: str,
    *,
    low: Optional[float] = None,
    high: Optional[float] = None,
    mu: Optional[float] = None,
    sigma: Optional[float] = None,
    shape: Optional[float] = None,
    rate: Optional[float] = None,
    show_bounds: bool = False,
    width: int = 96,
    height: int = 24,
) -> Optional[HtmlSnippet]:
    """Generate an inline SVG analytical PDF sparkline for standard 1D distributions."""
    n_pts = 48
    kind = dist_kind.lower()

    try:
        if kind in ("boxuniform", "uniform"):
            if low is None or high is None or not (math.isfinite(low) and math.isfinite(high)) or high <= low:
                return None
            span = high - low
            m = 0.12 * span
            xs = [low - m, low, low, high, high, high + m]
            ys = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
            return _build_pdf_svg(
                xs, ys,
                x_min_lbl=_fmt_tick(low),
                x_max_lbl=_fmt_tick(high),
                aria_label=f"Uniform[{_fmt_tick(low)}, {_fmt_tick(high)}]",
                width=width,
                height=height,
                show_bounds=show_bounds,
            )

        if kind in ("normal", "gaussian", "gaussianprior"):
            if mu is None or sigma is None or not (math.isfinite(mu) and math.isfinite(sigma)) or sigma <= 0.0:
                return None
            lo = mu - 3.5 * sigma
            hi = mu + 3.5 * sigma
            xs = [lo + (hi - lo) * i / (n_pts - 1) for i in range(n_pts)]
            ys = [math.exp(-0.5 * ((x - mu) / sigma) ** 2) for x in xs]
            return _build_pdf_svg(
                xs, ys,
                x_min_lbl=_fmt_tick(lo),
                x_max_lbl=_fmt_tick(hi),
                aria_label=f"Normal({_fmt_tick(mu)}, {_fmt_tick(sigma)})",
                width=width,
                height=height,
                show_bounds=show_bounds,
            )

        if kind == "truncatednormal":
            if (
                mu is None or sigma is None or low is None or high is None
                or not all(math.isfinite(v) for v in (mu, sigma, low, high))
                or sigma <= 0.0 or high <= low
            ):
                return None
            span = high - low
            m = 0.08 * span
            inner_xs = [low + span * i / (n_pts - 1) for i in range(n_pts)]
            inner_ys = [math.exp(-0.5 * ((x - mu) / sigma) ** 2) for x in inner_xs]
            xs = [low - m, low] + inner_xs + [high, high + m]
            ys = [0.0, 0.0] + inner_ys + [0.0, 0.0]
            return _build_pdf_svg(
                xs, ys,
                x_min_lbl=_fmt_tick(low),
                x_max_lbl=_fmt_tick(high),
                aria_label=f"TruncatedNormal({_fmt_tick(mu)}, {_fmt_tick(sigma)}, [{_fmt_tick(low)}, {_fmt_tick(high)}])",
                width=width,
                height=height,
                show_bounds=show_bounds,
            )

        if kind in ("laplace", "laplaceprior"):
            if mu is None or sigma is None or not (math.isfinite(mu) and math.isfinite(sigma)) or sigma <= 0.0:
                return None
            lo = mu - 4.5 * sigma
            hi = mu + 4.5 * sigma
            xs = [lo + (hi - lo) * i / (n_pts - 1) for i in range(n_pts)]
            ys = [math.exp(-abs(x - mu) / sigma) for x in xs]
            return _build_pdf_svg(
                xs, ys,
                x_min_lbl=_fmt_tick(lo),
                x_max_lbl=_fmt_tick(hi),
                aria_label=f"Laplace({_fmt_tick(mu)}, {_fmt_tick(sigma)})",
                width=width,
                height=height,
                show_bounds=show_bounds,
            )

        if kind == "lognormal":
            if mu is None or sigma is None or not (math.isfinite(mu) and math.isfinite(sigma)) or sigma <= 0.0:
                return None
            # Plot up to ~98th percentile (capped for extreme sigma)
            hi = math.exp(min(mu + 2.5 * sigma, 50.0))
            lo = max(1e-12, math.exp(max(mu - 3.0 * sigma, -50.0)))
            if hi <= lo:
                return None
            xs = [lo + (hi - lo) * i / (n_pts - 1) for i in range(n_pts)]
            ys = []
            for x in xs:
                lx = math.log(x)
                ys.append(math.exp(-0.5 * ((lx - mu) / sigma) ** 2) / x)
            return _build_pdf_svg(
                xs, ys,
                x_min_lbl=_fmt_tick(lo),
                x_max_lbl=_fmt_tick(hi),
                aria_label=f"LogNormal({_fmt_tick(mu)}, {_fmt_tick(sigma)})",
                width=width,
                height=height,
                show_bounds=show_bounds,
            )

        if kind == "gamma":
            if shape is None or rate is None or not (math.isfinite(shape) and math.isfinite(rate)) or shape <= 0.0 or rate <= 0.0:
                return None
            mean = shape / rate
            std = math.sqrt(shape) / rate
            hi = max(mean + 3.5 * std, 1e-6)
            lo = 0.0
            eps = hi / (n_pts * 2.0)
            xs = [lo + (hi - lo) * i / (n_pts - 1) for i in range(n_pts)]
            ys = []
            for x in xs:
                xv = max(x, eps) if shape < 1.0 else x
                if xv <= 0.0:
                    ys.append(1.0 if shape == 1.0 else 0.0)
                else:
                    log_y = (shape - 1.0) * math.log(xv) - rate * xv
                    ys.append(math.exp(max(min(log_y, 500.0), -500.0)))
            return _build_pdf_svg(
                xs, ys,
                x_min_lbl="0",
                x_max_lbl=_fmt_tick(hi),
                aria_label=f"Gamma({_fmt_tick(shape)}, {_fmt_tick(rate)})",
                width=width,
                height=height,
                show_bounds=show_bounds,
            )
    except Exception:
        return None
    return None


def svg_sample_histogram(
    samples: Any,
    *,
    map_val: Optional[float] = None,
    q05: Optional[float] = None,
    q95: Optional[float] = None,
    n_bins: int = 18,
    uniform_ref: bool = False,
    aria_label: str = "Distribution",
    width: int = 96,
    height: int = 24,
) -> Optional[HtmlSnippet]:
    """Generate a compact marimo-style inline SVG histogram sparkline from 1D samples."""
    import numpy as np

    arr = np.asarray(samples, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None

    pad_x = 3.0
    pad_top = 3.0
    pad_bot = 3.0
    plot_w = width - 2.0 * pad_x
    plot_h = height - pad_top - pad_bot
    base_y = pad_top + plot_h

    lo = float(arr.min())
    hi = float(arr.max())
    if hi <= lo:
        lo -= 0.5
        hi += 0.5
        counts = np.zeros(n_bins, dtype=np.float64)
        counts[n_bins // 2] = float(arr.size)
        edges = np.linspace(lo, hi, n_bins + 1)
    else:
        eff_bins = max(4, min(int(n_bins), int(arr.size)))
        counts, edges = np.histogram(arr, bins=eff_bins, range=(lo, hi))
        counts = counts.astype(np.float64)

    c_max = float(counts.max()) if counts.size > 0 else 1.0
    if c_max <= 0.0:
        c_max = 1.0

    span = hi - lo
    n_b = counts.size
    bar_w = plot_w / float(n_b)
    gap = min(1.0, bar_w * 0.18)

    elems = [
        f'<line class="tvb-dist-axis" x1="{pad_x:.1f}" y1="{base_y:.1f}" x2="{width - pad_x:.1f}" y2="{base_y:.1f}"/>'
    ]

    for i in range(n_b):
        h_px = (float(counts[i]) / c_max) * plot_h
        if h_px < 0.5 and counts[i] > 0:
            h_px = 0.8
        if h_px > 0:
            bx = pad_x + i * bar_w + gap * 0.5
            bw = max(1.0, bar_w - gap)
            by = base_y - h_px
            b_tip = escape(
                f"[{_fmt_tick(float(edges[i]))}, {_fmt_tick(float(edges[i + 1]))}]: {int(counts[i])}",
                quote=True,
            )
            elems.append(
                f'<rect class="tvb-dist-bar" x="{bx:.1f}" y="{by:.1f}" '
                f'width="{bw:.1f}" height="{h_px:.1f}"><title>{b_tip}</title></rect>'
            )

    if uniform_ref and arr.size > 0:
        exp_cnt = float(arr.size) / float(n_b)
        ref_y = base_y - min(1.0, exp_cnt / c_max) * plot_h
        elems.append(
            f'<line class="tvb-dist-ref" x1="{pad_x:.1f}" y1="{ref_y:.1f}" x2="{width - pad_x:.1f}" y2="{ref_y:.1f}"/>'
        )

    if q05 is not None and q95 is not None and math.isfinite(q05) and math.isfinite(q95):
        x05 = pad_x + max(0.0, min(1.0, (float(q05) - lo) / span)) * plot_w
        x95 = pad_x + max(0.0, min(1.0, (float(q95) - lo) / span)) * plot_w
        ci_tip = escape(f"5%-95% CI: [{_fmt_tick(q05)}, {_fmt_tick(q95)}]", quote=True)
        elems.append(
            f'<line class="tvb-dist-ci" x1="{x05:.1f}" y1="{base_y + 1.5:.1f}" '
            f'x2="{x95:.1f}" y2="{base_y + 1.5:.1f}"><title>{ci_tip}</title></line>'
        )

    if map_val is not None and math.isfinite(map_val):
        xm = pad_x + max(0.0, min(1.0, (float(map_val) - lo) / span)) * plot_w
        map_tip = escape(f"MAP: {_fmt_tick(map_val)}", quote=True)
        elems.append(
            f'<line class="tvb-dist-marker" x1="{xm:.1f}" y1="{pad_top:.1f}" '
            f'x2="{xm:.1f}" y2="{base_y:.1f}"><title>{map_tip}</title></line>'
        )

    svg = (
        f'<svg class="tvb-dist-svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(aria_label, quote=True)}">'
        + "".join(elems)
        + "</svg>"
    )
    return HtmlSnippet(svg)


def prior_svg_thumbnail(prior_obj: Any, *, show_bounds: bool = False) -> Optional[HtmlSnippet]:
    """Return an inline SVG PDF thumbnail for a 1D tvb.inference or tvb.simulator.fit prior."""
    cls_name = type(prior_obj).__name__

    def _scalar(attr: str) -> Optional[float]:
        val = getattr(prior_obj, attr, None)
        if val is None:
            return None
        try:
            import numpy as np

            arr = np.asarray(val, dtype=np.float64).ravel()
            if arr.size != 1:
                return None
            return float(arr[0])
        except Exception:
            try:
                return float(val)
            except Exception:
                return None

    dim = getattr(prior_obj, "dim", 1)
    if dim != 1:
        return None

    if cls_name == "BoxUniform":
        return svg_distribution_pdf("boxuniform", low=_scalar("low"), high=_scalar("high"), show_bounds=show_bounds)
    if cls_name == "Normal":
        return svg_distribution_pdf("normal", mu=_scalar("mu"), sigma=_scalar("sigma"), show_bounds=show_bounds)
    if cls_name == "TruncatedNormal":
        return svg_distribution_pdf(
            "truncatednormal",
            mu=_scalar("mu"),
            sigma=_scalar("sigma"),
            low=_scalar("low"),
            high=_scalar("high"),
            show_bounds=show_bounds,
        )
    if cls_name == "LogNormal":
        return svg_distribution_pdf("lognormal", mu=_scalar("mu"), sigma=_scalar("sigma"), show_bounds=show_bounds)
    if cls_name == "Gamma":
        return svg_distribution_pdf("gamma", shape=_scalar("shape"), rate=_scalar("rate"), show_bounds=show_bounds)
    if cls_name == "GaussianPrior":
        return svg_distribution_pdf("normal", mu=_scalar("mean"), sigma=_scalar("std"), show_bounds=show_bounds)
    if cls_name == "LaplacePrior":
        return svg_distribution_pdf("laplace", mu=_scalar("loc"), sigma=_scalar("scale"), show_bounds=show_bounds)
    if cls_name == "InferencePrior":
        marg = getattr(prior_obj, "marginal", None)
        return prior_svg_thumbnail(marg, show_bounds=show_bounds) if marg is not None else None
    return None


def svg_loss_curve(
    values: Any,
    *,
    secondary: Any = None,
    title: str = "loss",
    secondary_label: str = "val",
    x_label: str = "iter",
    width: int = 164,
    height: int = 48,
) -> Optional[HtmlSnippet]:
    """Generate a compact inline SVG optimization/training curve card.

    Automatically switches to log10 y-axis when all finite values are strictly
    positive and span more than 1.5 orders of magnitude.
    """
    import numpy as np

    primary = np.asarray(values, dtype=np.float64).ravel()
    if primary.size < 2:
        return None
    p_finite = primary[np.isfinite(primary)]
    if p_finite.size < 2:
        return None

    sec_arr = None
    if secondary is not None:
        cand = np.asarray(secondary, dtype=np.float64).ravel()
        if cand.size >= 2 and np.isfinite(cand).sum() >= 2:
            sec_arr = cand

    all_fin = (
        np.concatenate([p_finite, sec_arr[np.isfinite(sec_arr)]])
        if sec_arr is not None
        else p_finite
    )
    y_min_raw = float(all_fin.min())
    y_max_raw = float(all_fin.max())

    use_log = y_min_raw > 0.0 and (y_max_raw / y_min_raw) >= 30.0

    def _transform(v: float) -> float:
        return math.log10(v) if use_log else v

    y_lo = _transform(y_min_raw)
    y_hi = _transform(y_max_raw)
    if y_hi <= y_lo:
        y_lo -= 0.5
        y_hi += 0.5
    y_span = y_hi - y_lo

    pad_l = 4.0
    pad_r = 4.0
    pad_t = 4.0
    pad_b = 4.0
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def _build_segments(arr, max_pts: int = 96) -> Tuple[str, Optional[Tuple[float, float]]]:
        n = int(arr.size)
        if n > max_pts:
            idxs = np.linspace(0, n - 1, max_pts).astype(np.int64)
            idxs = np.unique(idxs)
        else:
            idxs = np.arange(n, dtype=np.int64)
        denom = float(max(n - 1, 1))
        cmds = []
        pen_down = False
        last_pt: Optional[Tuple[float, float]] = None
        for idx in idxs.tolist():
            val = float(arr[idx])
            if not math.isfinite(val) or (use_log and val <= 0.0):
                pen_down = False
                continue
            px = pad_l + (float(idx) / denom) * plot_w
            py = pad_t + plot_h - ((_transform(val) - y_lo) / y_span) * plot_h
            cmds.append(f"{'L' if pen_down else 'M'} {px:.1f},{py:.1f}")
            pen_down = True
            last_pt = (px, py)
        return " ".join(cmds), last_pt

    p_path, p_end = _build_segments(primary)
    if not p_path:
        return None

    elems = [
        f'<line class="tvb-dist-axis" x1="{pad_l:.1f}" y1="{pad_t + plot_h:.1f}" '
        f'x2="{width - pad_r:.1f}" y2="{pad_t + plot_h:.1f}"/>',
        f'<line class="tvb-dist-axis" x1="{pad_l:.1f}" y1="{pad_t:.1f}" '
        f'x2="{pad_l:.1f}" y2="{pad_t + plot_h:.1f}"/>',
        f'<path class="tvb-curve-line" d="{p_path}"/>',
    ]
    if p_end is not None:
        elems.append(f'<circle class="tvb-curve-dot" cx="{p_end[0]:.1f}" cy="{p_end[1]:.1f}" r="2.2"/>')

    if sec_arr is not None:
        s_path, _ = _build_segments(sec_arr)
        if s_path:
            elems.append(f'<path class="tvb-curve-secondary" d="{s_path}"/>')

    start_val = float(p_finite[0])
    end_val = float(p_finite[-1])
    meta_parts = [f"{_fmt_tick(start_val)} \u2192 {_fmt_tick(end_val)}"]
    if use_log:
        meta_parts.append("log")
    if sec_arr is not None:
        meta_parts.append(f"dashed={secondary_label}")

    aria = f"{title} over {primary.size} {x_label}s ({_fmt_tick(start_val)} to {_fmt_tick(end_val)})"
    svg = (
        f'<svg class="tvb-curve-svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(aria, quote=True)}">'
        + "".join(elems)
        + "</svg>"
    )
    html = (
        '<div class="tvb-plot-card">'
        f'<div class="tvb-plot-title">{escape(title, quote=True)}'
        f' <span class="tvb-plot-meta">{escape(", ".join(meta_parts), quote=True)}</span></div>'
        '<div class="tvb-curve-row">'
        f"{svg}"
        '<div class="tvb-cbar-ticks">'
        f"<span>{escape(_fmt_tick(y_max_raw), quote=True)}</span>"
        f"<span>{escape(_fmt_tick(y_min_raw), quote=True)}</span>"
        "</div>"
        "</div>"
        '<div class="tvb-spark-bounds">'
        f"<span>0</span><span>{primary.size - 1} {escape(x_label, quote=True)}</span>"
        "</div>"
        "</div>"
    )
    return HtmlSnippet(html)


# ---------------------------------------------------------------------------
# Combined NetworkSet block-sparsity ("spy") plot with zero-JS SVG tooltips
# ---------------------------------------------------------------------------

_SPY_EDGE_RGBA = (59, 130, 246, 235)   # Crisp blue-500 visible in light & dark mode
_SPY_LOCAL_RGBA = (100, 116, 139, 185)  # Subtle slate-500 for local surface coupling


def _paint_matrix_spy(rgba, mat: Any, y0: int, x0: int, bh: int, bw: int, color_rgba: Tuple[int, int, int, int]) -> int:
    """Paint non-zero entries of a sparse/dense 2D matrix into rgba[y0:y0+bh, x0:x0+bw].

    Returns the count of strictly non-zero entries (ignoring structural CSR zeros).
    """
    import numpy as np

    if mat is None or bh <= 0 or bw <= 0:
        return 0

    is_sparse = (
        hasattr(mat, "nnz")
        and hasattr(mat, "shape")
        and hasattr(mat, "tocoo")
        and isinstance(getattr(mat, "shape", None), tuple)
    )

    if is_sparse:
        shape = mat.shape
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
            return 0
        nr, nc = int(shape[0]), int(shape[1])
        coo = mat.tocoo()
        if coo.nnz == 0:
            return 0
        data = np.asarray(coo.data)
        nz_mask = (data != 0) | np.isnan(data)
        rows = coo.row[nz_mask].astype(np.int64)
        cols = coo.col[nz_mask].astype(np.int64)
        nz_count = int(rows.size)
        if nz_count == 0:
            return 0
    else:
        arr = np.asarray(mat)
        if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            return 0
        nr, nc = int(arr.shape[0]), int(arr.shape[1])
        if nr * nc > 2_000_000:
            step_r = max(1, nr // (bh * 2))
            step_c = max(1, nc // (bw * 2))
            sub = arr[::step_r, ::step_c]
            rows, cols = np.nonzero(sub)
            nz_count = int(rows.size)
            nr, nc = sub.shape
        else:
            rows, cols = np.nonzero(arr)
            nz_count = int(rows.size)
        if nz_count == 0:
            return 0

    r_px = y0 + np.clip((rows * bh) // nr, 0, bh - 1)
    c_px = x0 + np.clip((cols * bw) // nc, 0, bw - 1)
    rgba[r_px, c_px] = color_rgba
    return nz_count


def network_sparsity_spy_html(
    subnets: Sequence[Any],
    inter_projections: Sequence[Any],
    *,
    title: str = "aggregate connectivity",
) -> Optional[HtmlSnippet]:
    """Build a combined inter+intra block-sparsity spy plot with log-scaled subnetwork blocks.

    Rows represent target subnetworks and columns represent source subnetworks
    (matching TVB's ``weights[target, source]`` convention). Subnetwork block
    widths follow ``log1p(nnodes)`` (with a minimum floor per subnetwork) so
    surface and subcortical subnetworks remain simultaneously legible. Each
    ``(target, source)`` block carries a native zero-JS SVG ``<title>`` hover
    tooltip summarizing all contributing projections.
    """
    import numpy as np
    from .renderer import peek_trait

    sn_list = list(subnets or ())
    if not sn_list:
        return None

    n_sn = len(sn_list)
    sn_names = []
    sn_nnodes = []
    sn_id_to_idx = {}
    sn_name_to_idx = {}

    for idx, sn in enumerate(sn_list):
        nm = str(peek_trait(sn, "name") or f"subnet_{idx}")
        nn = int(peek_trait(sn, "nnodes", 0) or 0)
        sn_names.append(nm)
        sn_nnodes.append(nn)
        sn_id_to_idx[id(sn)] = idx
        sn_name_to_idx.setdefault(nm, idx)

    # Log-scaled block widths (with min 18px floor so small subnetworks remain clear)
    target_px = min(192, max(108, 40 * n_sn))
    log_weights = [math.log1p(max(1, nn)) for nn in sn_nnodes]
    w_sum = sum(log_weights) or float(n_sn)
    min_block = 18 if n_sn <= 8 else 10
    block_px = [max(min_block, int(round(target_px * lw / w_sum))) for lw in log_weights]
    offsets = [0]
    for sz in block_px:
        offsets.append(offsets[-1] + sz)
    total_px = offsets[-1]

    rgba = np.zeros((total_px, total_px, 4), dtype=np.uint8)
    block_notes: dict = {(r, c): [] for r in range(n_sn) for c in range(n_sn)}
    total_edges = 0
    total_projs = 0

    def _proj_summary(label: str, mat: Any, nz: int, proj: Any = None) -> str:
        sh = getattr(mat, "shape", None)
        sh_str = f"{sh[0]}\u00d7{sh[1]}" if (isinstance(sh, tuple) and len(sh) == 2) else "?"
        parts = [f"{label} ({sh_str}, nnz={nz})"]
        if proj is not None:
            sc = peek_trait(proj, "scale", None)
            if sc is not None and sc != 1.0:
                parts.append(f"scale={_fmt_tick(float(sc))}")
            cfun = peek_trait(proj, "cfun", None)
            if cfun is not None:
                parts.append(type(cfun).__name__)
        return " ".join(parts)

    # 1. Diagonal blocks: LocalConnectivityProjection + IntraProjections
    for i, sn in enumerate(sn_list):
        y0, x0, bh, bw = offsets[i], offsets[i], block_px[i], block_px[i]
        loc = peek_trait(sn, "local_connectivity")
        if loc is not None:
            lmat = getattr(loc, "_effective_matrix", None)
            if lmat is None:
                lmat = peek_trait(loc, "matrix")
            if lmat is not None:
                nz = _paint_matrix_spy(rgba, lmat, y0, x0, bh, bw, _SPY_LOCAL_RGBA)
                total_edges += nz
                total_projs += 1
                block_notes[(i, i)].append(_proj_summary("local", lmat, nz))

        intra_list = list(peek_trait(sn, "projections") or ())
        for k, proj in enumerate(intra_list):
            wmat = peek_trait(proj, "weights")
            if wmat is not None:
                nz = _paint_matrix_spy(rgba, wmat, y0, x0, bh, bw, _SPY_EDGE_RGBA)
                total_edges += nz
                total_projs += 1
                block_notes[(i, i)].append(_proj_summary(f"intra[{k}]", wmat, nz, proj))

    # 2. Off-diagonal (or inter) projections: target row -> source col
    for proj in (inter_projections or ()):
        src = peek_trait(proj, "source")
        tgt = peek_trait(proj, "target")
        c_idx = sn_id_to_idx.get(id(src))
        if c_idx is None and src is not None:
            c_idx = sn_name_to_idx.get(str(peek_trait(src, "name") or ""))
        r_idx = sn_id_to_idx.get(id(tgt))
        if r_idx is None and tgt is not None:
            r_idx = sn_name_to_idx.get(str(peek_trait(tgt, "name") or ""))
        if r_idx is None or c_idx is None:
            continue
        wmat = peek_trait(proj, "weights")
        if wmat is not None:
            nz = _paint_matrix_spy(
                rgba,
                wmat,
                offsets[r_idx],
                offsets[c_idx],
                block_px[r_idx],
                block_px[c_idx],
                _SPY_EDGE_RGBA,
            )
            total_edges += nz
            total_projs += 1
            block_notes[(r_idx, c_idx)].append(
                _proj_summary(f"{sn_names[c_idx]} \u2192 {sn_names[r_idx]}", wmat, nz, proj)
            )

    if total_projs == 0:
        return None

    b64 = _encode_rgba_png_b64(rgba)

    # Compute SVG geometry with room for row labels & -45 deg rotated column labels
    def _short_lbl(nm: str, nn: int) -> str:
        base = nm if len(nm) <= 13 else nm[:12] + "\u2026"
        return f"{base} ({nn})" if nn > 0 else base

    disp_labels = [_short_lbl(nm, nn) for nm, nn in zip(sn_names, sn_nnodes)]
    max_lbl = max((len(s) for s in disp_labels), default=6)
    show_labels = n_sn <= 12

    mat_disp = float(min(184, max(112, total_px)))
    scale = mat_disp / float(total_px)

    if show_labels:
        pad_l = float(min(120, max(54, max_lbl * 6 + 14)))
        pad_t = float(min(94, max(46, int(max_lbl * 4.5) + 18)))
        pad_r = float(min(74, max(24, int(max_lbl * 4.3) + 6)))
    else:
        pad_l = 12.0
        pad_t = 12.0
        pad_r = 12.0
    pad_b = 10.0

    svg_w = int(math.ceil(pad_l + mat_disp + pad_r))
    svg_h = int(math.ceil(pad_t + mat_disp + pad_b))

    elems = [
        f'<rect class="tvb-spy-bg" x="{pad_l:.1f}" y="{pad_t:.1f}" '
        f'width="{mat_disp:.1f}" height="{mat_disp:.1f}"/>',
        f'<image class="tvb-spy-img" href="data:image/png;base64,{b64}" '
        f'x="{pad_l:.1f}" y="{pad_t:.1f}" width="{mat_disp:.1f}" height="{mat_disp:.1f}" '
        'preserveAspectRatio="none"/>',
    ]

    # Internal block boundary lines
    for off in offsets[1:-1]:
        pos = off * scale
        elems.append(
            f'<line class="tvb-spy-grid" x1="{pad_l + pos:.1f}" y1="{pad_t:.1f}" '
            f'x2="{pad_l + pos:.1f}" y2="{pad_t + mat_disp:.1f}"/>'
        )
        elems.append(
            f'<line class="tvb-spy-grid" x1="{pad_l:.1f}" y1="{pad_t + pos:.1f}" '
            f'x2="{pad_l + mat_disp:.1f}" y2="{pad_t + pos:.1f}"/>'
        )

    # Outer border frame
    elems.append(
        f'<rect class="tvb-spy-frame" x="{pad_l:.1f}" y="{pad_t:.1f}" '
        f'width="{mat_disp:.1f}" height="{mat_disp:.1f}"/>'
    )

    # Row (target) & column (source) labels
    if show_labels:
        for i, lbl in enumerate(disp_labels):
            mid = (offsets[i] + 0.5 * block_px[i]) * scale
            esc_lbl = escape(lbl, quote=True)
            elems.append(
                f'<text class="tvb-spy-label tvb-spy-row-label" '
                f'x="{pad_l - 6.0:.1f}" y="{pad_t + mid + 3.5:.1f}">{esc_lbl}</text>'
            )
            tx = pad_l + mid
            ty = pad_t - 6.0
            elems.append(
                f'<text class="tvb-spy-label tvb-spy-col-label" '
                f'x="{tx:.1f}" y="{ty:.1f}" '
                f'transform="rotate(-45 {tx:.1f} {ty:.1f})">{esc_lbl}</text>'
            )

    # Per-block transparent hover targets with native zero-JS <title> tooltips
    for r in range(n_sn):
        ry = pad_t + offsets[r] * scale
        rh = block_px[r] * scale
        for c in range(n_sn):
            rx = pad_l + offsets[c] * scale
            rw = block_px[c] * scale
            notes = block_notes[(r, c)]
            if notes:
                tip = f"{sn_names[c]} \u2192 {sn_names[r]}: " + "; ".join(notes)
            else:
                tip = f"{sn_names[c]} \u2192 {sn_names[r]}: no projections"
            elems.append(
                f'<rect class="tvb-spy-hit" x="{rx:.1f}" y="{ry:.1f}" '
                f'width="{rw:.1f}" height="{rh:.1f}">'
                f"<title>{escape(tip, quote=True)}</title></rect>"
            )

    meta_parts = [f"{total_projs} projs", f"{total_edges:,} edges"]
    if n_sn > 1:
        meta_parts.append("log-size")
    aria = f"{title}: {n_sn} subnetworks, {total_projs} projections, {total_edges} edges"

    svg = (
        f'<svg class="tvb-spy-svg" viewBox="0 0 {svg_w} {svg_h}" '
        f'width="{svg_w}" height="{svg_h}" role="img" aria-label="{escape(aria, quote=True)}">'
        + "".join(elems)
        + "</svg>"
    )
    html = (
        '<div class="tvb-plot-card">'
        f'<div class="tvb-plot-title">{escape(title, quote=True)}'
        f' <span class="tvb-plot-meta">{escape(", ".join(meta_parts), quote=True)}</span></div>'
        f"{svg}"
        '<div class="tvb-plot-hint">rows: target, cols: source \u2022 hover block for details</div>'
        "</div>"
    )
    return HtmlSnippet(html)
