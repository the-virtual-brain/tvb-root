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


_SVG_CLOSE = "</svg>"


def _is_sparse_matrix_like(mat: Any) -> bool:
    return (
        hasattr(mat, "nnz")
        and hasattr(mat, "shape")
        and hasattr(mat, "tocoo")
        and isinstance(getattr(mat, "shape", None), tuple)
    )


def _fmt_tick(val: float) -> str:
    if not math.isfinite(val):
        if math.isnan(val):
            return "NaN"
        return "inf" if val > 0 else "-inf"
    if math.isclose(val, 0.0, abs_tol=1e-15):
        return "0"
    abs_v = abs(val)
    if abs_v >= 1000.0 or abs_v < 1e-2:
        return f"{val:.2g}"
    return f"{val:.3g}"


def _downsample_sparse_matrix(mat: Any, max_pixels: int):
    import numpy as np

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
        np.add.at(grid, (r_bin, c_bin), data)
        return grid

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


def _downsample_dense_matrix(mat: Any, max_pixels: int):
    import numpy as np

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
        return np.where(grid_cnt > 0.0, grid_sum / grid_cnt, np.nan)


def _downsample_matrix(mat: Any, max_pixels: int = 80):
    """Return a compact 2D float64 grid (<= max_pixels per side) without densifying sparse matrices."""
    if _is_sparse_matrix_like(mat):
        return _downsample_sparse_matrix(mat, max_pixels)
    return _downsample_dense_matrix(mat, max_pixels)


def _normalize_signed_grid(grid, vmin: float, vmax: float, scale: str):
    import numpy as np

    max_abs = max(abs(vmin), abs(vmax))
    if scale == "log1p":
        z = np.sign(grid) * np.log1p(np.abs(grid))
        z_lim = math.log1p(max_abs)
        scale_tag = "\u00b1log1p"
    else:
        z = grid
        z_lim = max_abs
        scale_tag = "linear"
    norm = (0.5 + 0.5 * (z / z_lim)) if z_lim > 0.0 else np.full_like(grid, 0.5)
    return norm, -max_abs, max_abs, "rdbu", scale_tag


def _normalize_nonneg_grid(grid, vmin: float, vmax: float, scale: str, cmap: str):
    import numpy as np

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
    norm = ((z - z_min) / span) if span > 0.0 else np.zeros_like(grid)
    return norm, vmin, vmax, cmap, scale_tag


def _normalize_heatmap_grid(grid, finite, scale: str, cmap: str):
    import numpy as np

    if finite.size == 0:
        return np.zeros_like(grid), 0.0, 0.0, cmap, "all NaN"
    vmin = float(finite.min())
    vmax = float(finite.max())
    if vmin < 0.0:
        return _normalize_signed_grid(grid, vmin, vmax, scale)
    return _normalize_nonneg_grid(grid, vmin, vmax, scale, cmap)


def _heatmap_display_dims(h: int, w: int, display_size: int) -> Tuple[int, int]:
    if h >= w:
        return max(24, int(round(display_size * (w / float(h))))), display_size
    return display_size, max(24, int(round(display_size * (h / float(w)))))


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

    norm, vmin, vmax, eff_cmap, scale_tag = _normalize_heatmap_grid(grid, finite, scale, cmap)

    lut = _get_lut(eff_cmap)
    idx = np.clip(np.round(np.where(nan_mask, 0.0, norm) * 255.0), 0, 255).astype(np.uint8)
    rgb = lut[idx]
    if has_nan:
        rgb = rgb.copy()
        rgb[nan_mask] = _NAN_RGB

    b64 = _encode_rgb_png_b64(rgb)
    disp_w, disp_h = _heatmap_display_dims(h, w, display_size)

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
        f"{_SVG_CLOSE}"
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


def _all_finite(*vals: Optional[float]) -> bool:
    return all(v is not None and math.isfinite(v) for v in vals)


def _pdf_uniform(params: dict, n_pts: int):
    low, high = params["low"], params["high"]
    if not _all_finite(low, high) or high <= low:
        return None
    m = 0.12 * (high - low)
    xs = [low - m, low, low, high, high, high + m]
    ys = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    return xs, ys, _fmt_tick(low), _fmt_tick(high), f"Uniform[{_fmt_tick(low)}, {_fmt_tick(high)}]"


def _pdf_normal(params: dict, n_pts: int):
    mu, sigma = params["mu"], params["sigma"]
    if not _all_finite(mu, sigma) or sigma <= 0.0:
        return None
    lo = mu - 3.5 * sigma
    hi = mu + 3.5 * sigma
    xs = [lo + (hi - lo) * i / (n_pts - 1) for i in range(n_pts)]
    ys = [math.exp(-0.5 * ((x - mu) / sigma) ** 2) for x in xs]
    return xs, ys, _fmt_tick(lo), _fmt_tick(hi), f"Normal({_fmt_tick(mu)}, {_fmt_tick(sigma)})"


def _pdf_truncated_normal(params: dict, n_pts: int):
    mu, sigma, low, high = params["mu"], params["sigma"], params["low"], params["high"]
    if not _all_finite(mu, sigma, low, high) or sigma <= 0.0 or high <= low:
        return None
    span = high - low
    m = 0.08 * span
    inner_xs = [low + span * i / (n_pts - 1) for i in range(n_pts)]
    inner_ys = [math.exp(-0.5 * ((x - mu) / sigma) ** 2) for x in inner_xs]
    xs = [low - m, low] + inner_xs + [high, high + m]
    ys = [0.0, 0.0] + inner_ys + [0.0, 0.0]
    aria = f"TruncatedNormal({_fmt_tick(mu)}, {_fmt_tick(sigma)}, [{_fmt_tick(low)}, {_fmt_tick(high)}])"
    return xs, ys, _fmt_tick(low), _fmt_tick(high), aria


def _pdf_laplace(params: dict, n_pts: int):
    mu, sigma = params["mu"], params["sigma"]
    if not _all_finite(mu, sigma) or sigma <= 0.0:
        return None
    lo = mu - 4.5 * sigma
    hi = mu + 4.5 * sigma
    xs = [lo + (hi - lo) * i / (n_pts - 1) for i in range(n_pts)]
    ys = [math.exp(-abs(x - mu) / sigma) for x in xs]
    return xs, ys, _fmt_tick(lo), _fmt_tick(hi), f"Laplace({_fmt_tick(mu)}, {_fmt_tick(sigma)})"


def _pdf_lognormal(params: dict, n_pts: int):
    mu, sigma = params["mu"], params["sigma"]
    if not _all_finite(mu, sigma) or sigma <= 0.0:
        return None
    hi = math.exp(min(mu + 2.5 * sigma, 50.0))
    lo = max(1e-12, math.exp(max(mu - 3.0 * sigma, -50.0)))
    if hi <= lo:
        return None
    xs = [lo + (hi - lo) * i / (n_pts - 1) for i in range(n_pts)]
    ys = [math.exp(-0.5 * ((math.log(x) - mu) / sigma) ** 2) / x for x in xs]
    return xs, ys, _fmt_tick(lo), _fmt_tick(hi), f"LogNormal({_fmt_tick(mu)}, {_fmt_tick(sigma)})"


def _pdf_gamma(params: dict, n_pts: int):
    shape, rate = params["shape"], params["rate"]
    if not _all_finite(shape, rate) or shape <= 0.0 or rate <= 0.0:
        return None
    mean = shape / rate
    std = math.sqrt(shape) / rate
    hi = max(mean + 3.5 * std, 1e-6)
    eps = hi / (n_pts * 2.0)
    xs = [hi * i / (n_pts - 1) for i in range(n_pts)]
    ys = []
    for x in xs:
        xv = max(x, eps) if shape < 1.0 else x
        if xv <= 0.0:
            ys.append(1.0 if math.isclose(shape, 1.0) else 0.0)
        else:
            log_y = (shape - 1.0) * math.log(xv) - rate * xv
            ys.append(math.exp(max(min(log_y, 500.0), -500.0)))
    return xs, ys, "0", _fmt_tick(hi), f"Gamma({_fmt_tick(shape)}, {_fmt_tick(rate)})"


_PDF_BUILDERS = {
    "boxuniform": _pdf_uniform,
    "uniform": _pdf_uniform,
    "normal": _pdf_normal,
    "gaussian": _pdf_normal,
    "gaussianprior": _pdf_normal,
    "truncatednormal": _pdf_truncated_normal,
    "laplace": _pdf_laplace,
    "laplaceprior": _pdf_laplace,
    "lognormal": _pdf_lognormal,
    "gamma": _pdf_gamma,
}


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
    builder = _PDF_BUILDERS.get(dist_kind.lower())
    if builder is None:
        return None
    params = {
        "low": low,
        "high": high,
        "mu": mu,
        "sigma": sigma,
        "shape": shape,
        "rate": rate,
    }
    try:
        res = builder(params, 48)
    except Exception:
        return None
    if res is None:
        return None
    xs, ys, x_min_lbl, x_max_lbl, aria_label = res
    return _build_pdf_svg(
        xs,
        ys,
        x_min_lbl=x_min_lbl,
        x_max_lbl=x_max_lbl,
        aria_label=aria_label,
        width=width,
        height=height,
        show_bounds=show_bounds,
    )


def _compute_histogram_bins(arr, n_bins: int):
    import numpy as np

    lo = float(arr.min())
    hi = float(arr.max())
    if hi <= lo:
        lo -= 0.5
        hi += 0.5
        counts = np.zeros(n_bins, dtype=np.float64)
        counts[n_bins // 2] = float(arr.size)
        edges = np.linspace(lo, hi, n_bins + 1)
        return lo, hi, counts, edges
    eff_bins = max(4, min(int(n_bins), int(arr.size)))
    counts, edges = np.histogram(arr, bins=eff_bins, range=(lo, hi))
    return lo, hi, counts.astype(np.float64), edges


def _histogram_bar_elems(counts, edges, *, c_max: float, pad_x: float, plot_w: float, plot_h: float, base_y: float):
    n_b = counts.size
    bar_w = plot_w / float(n_b)
    gap = min(1.0, bar_w * 0.18)
    bw = max(1.0, bar_w - gap)
    elems = []
    for i in range(n_b):
        cnt = float(counts[i])
        if cnt <= 0.0:
            continue
        h_px = max(0.8, (cnt / c_max) * plot_h)
        bx = pad_x + i * bar_w + gap * 0.5
        by = base_y - h_px
        b_tip = escape(
            f"[{_fmt_tick(float(edges[i]))}, {_fmt_tick(float(edges[i + 1]))}]: {int(cnt)}",
            quote=True,
        )
        elems.append(
            f'<rect class="tvb-dist-bar" x="{bx:.1f}" y="{by:.1f}" '
            f'width="{bw:.1f}" height="{h_px:.1f}"><title>{b_tip}</title></rect>'
        )
    return elems


def _histogram_overlay_elems(
    *,
    lo: float,
    span: float,
    n_samples: int,
    n_b: int,
    c_max: float,
    pad_x: float,
    pad_top: float,
    plot_w: float,
    plot_h: float,
    base_y: float,
    width: int,
    uniform_ref: bool,
    q05: Optional[float],
    q95: Optional[float],
    map_val: Optional[float],
):
    elems = []
    if uniform_ref and n_samples > 0:
        exp_cnt = float(n_samples) / float(n_b)
        ref_y = base_y - min(1.0, exp_cnt / c_max) * plot_h
        elems.append(
            f'<line class="tvb-dist-ref" x1="{pad_x:.1f}" y1="{ref_y:.1f}" '
            f'x2="{width - pad_x:.1f}" y2="{ref_y:.1f}"/>'
        )
    if _all_finite(q05, q95):
        x05 = pad_x + max(0.0, min(1.0, (float(q05) - lo) / span)) * plot_w
        x95 = pad_x + max(0.0, min(1.0, (float(q95) - lo) / span)) * plot_w
        ci_tip = escape(f"5%-95% CI: [{_fmt_tick(q05)}, {_fmt_tick(q95)}]", quote=True)
        elems.append(
            f'<line class="tvb-dist-ci" x1="{x05:.1f}" y1="{base_y + 1.5:.1f}" '
            f'x2="{x95:.1f}" y2="{base_y + 1.5:.1f}"><title>{ci_tip}</title></line>'
        )
    if _all_finite(map_val):
        xm = pad_x + max(0.0, min(1.0, (float(map_val) - lo) / span)) * plot_w
        map_tip = escape(f"MAP: {_fmt_tick(map_val)}", quote=True)
        elems.append(
            f'<line class="tvb-dist-marker" x1="{xm:.1f}" y1="{pad_top:.1f}" '
            f'x2="{xm:.1f}" y2="{base_y:.1f}"><title>{map_tip}</title></line>'
        )
    return elems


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

    pad_x, pad_top, pad_bot = 3.0, 3.0, 3.0
    plot_w = width - 2.0 * pad_x
    plot_h = height - pad_top - pad_bot
    base_y = pad_top + plot_h

    lo, hi, counts, edges = _compute_histogram_bins(arr, n_bins)
    c_max = float(counts.max()) if counts.size > 0 else 1.0
    if c_max <= 0.0:
        c_max = 1.0

    elems = [
        f'<line class="tvb-dist-axis" x1="{pad_x:.1f}" y1="{base_y:.1f}" x2="{width - pad_x:.1f}" y2="{base_y:.1f}"/>'
    ]
    elems.extend(_histogram_bar_elems(counts, edges, c_max=c_max, pad_x=pad_x, plot_w=plot_w, plot_h=plot_h, base_y=base_y))
    elems.extend(
        _histogram_overlay_elems(
            lo=lo,
            span=hi - lo,
            n_samples=int(arr.size),
            n_b=int(counts.size),
            c_max=c_max,
            pad_x=pad_x,
            pad_top=pad_top,
            plot_w=plot_w,
            plot_h=plot_h,
            base_y=base_y,
            width=width,
            uniform_ref=uniform_ref,
            q05=q05,
            q95=q95,
            map_val=map_val,
        )
    )

    svg = (
        f'<svg class="tvb-dist-svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(aria_label, quote=True)}">'
        + "".join(elems)
        + _SVG_CLOSE
    )
    return HtmlSnippet(svg)


def _extract_prior_scalar(prior_obj: Any, attr: str) -> Optional[float]:
    val = getattr(prior_obj, attr, None)
    if val is None:
        return None
    try:
        import numpy as np

        arr = np.asarray(val, dtype=np.float64).ravel()
        return float(arr[0]) if arr.size == 1 else None
    except Exception:
        try:
            return float(val)
        except Exception:
            return None


_PRIOR_PDF_SPECS = {
    "BoxUniform": ("boxuniform", (("low", "low"), ("high", "high"))),
    "Normal": ("normal", (("mu", "mu"), ("sigma", "sigma"))),
    "TruncatedNormal": ("truncatednormal", (("mu", "mu"), ("sigma", "sigma"), ("low", "low"), ("high", "high"))),
    "LogNormal": ("lognormal", (("mu", "mu"), ("sigma", "sigma"))),
    "Gamma": ("gamma", (("shape", "shape"), ("rate", "rate"))),
    "GaussianPrior": ("normal", (("mu", "mean"), ("sigma", "std"))),
    "LaplacePrior": ("laplace", (("mu", "loc"), ("sigma", "scale"))),
}


def prior_svg_thumbnail(prior_obj: Any, *, show_bounds: bool = False) -> Optional[HtmlSnippet]:
    """Return an inline SVG PDF thumbnail for a 1D tvb.inference or tvb.simulator.fit prior."""
    if getattr(prior_obj, "dim", 1) != 1:
        return None
    cls_name = type(prior_obj).__name__
    if cls_name == "InferencePrior":
        marg = getattr(prior_obj, "marginal", None)
        return prior_svg_thumbnail(marg, show_bounds=show_bounds) if marg is not None else None
    spec = _PRIOR_PDF_SPECS.get(cls_name)
    if spec is None:
        return None
    dist_kind, attr_map = spec
    kwargs = {kw: _extract_prior_scalar(prior_obj, attr) for kw, attr in attr_map}
    return svg_distribution_pdf(dist_kind, show_bounds=show_bounds, **kwargs)


def _coerce_secondary_curve(secondary: Any):
    import numpy as np

    if secondary is None:
        return None
    cand = np.asarray(secondary, dtype=np.float64).ravel()
    if cand.size >= 2 and int(np.isfinite(cand).sum()) >= 2:
        return cand
    return None


def _build_curve_segments(
    arr,
    *,
    use_log: bool,
    y_lo: float,
    y_span: float,
    pad_l: float,
    pad_t: float,
    plot_w: float,
    plot_h: float,
    max_pts: int = 96,
) -> Tuple[str, Optional[Tuple[float, float]]]:
    import numpy as np

    n = int(arr.size)
    if n > max_pts:
        idxs = np.unique(np.linspace(0, n - 1, max_pts).astype(np.int64))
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
        tval = math.log10(val) if use_log else val
        px = pad_l + (float(idx) / denom) * plot_w
        py = pad_t + plot_h - ((tval - y_lo) / y_span) * plot_h
        cmds.append(f"{'L' if pen_down else 'M'} {px:.1f},{py:.1f}")
        pen_down = True
        last_pt = (px, py)
    return " ".join(cmds), last_pt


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
    p_finite = primary[np.isfinite(primary)] if primary.size >= 2 else np.empty(0)
    if p_finite.size < 2:
        return None

    sec_arr = _coerce_secondary_curve(secondary)
    all_fin = np.concatenate([p_finite, sec_arr[np.isfinite(sec_arr)]]) if sec_arr is not None else p_finite
    y_min_raw = float(all_fin.min())
    y_max_raw = float(all_fin.max())

    use_log = y_min_raw > 0.0 and (y_max_raw / y_min_raw) >= 30.0
    y_lo = math.log10(y_min_raw) if use_log else y_min_raw
    y_hi = math.log10(y_max_raw) if use_log else y_max_raw
    if y_hi <= y_lo:
        y_lo -= 0.5
        y_hi += 0.5
    y_span = y_hi - y_lo

    pad_l = pad_r = pad_t = pad_b = 4.0
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    seg_kw = dict(use_log=use_log, y_lo=y_lo, y_span=y_span, pad_l=pad_l, pad_t=pad_t, plot_w=plot_w, plot_h=plot_h)

    p_path, p_end = _build_curve_segments(primary, **seg_kw)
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
        s_path, _ = _build_curve_segments(sec_arr, **seg_kw)
        if s_path:
            elems.append(f'<path class="tvb-curve-secondary" d="{s_path}"/>')

    start_val, end_val = float(p_finite[0]), float(p_finite[-1])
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
        + _SVG_CLOSE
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


def _extract_sparse_spy_coords(mat: Any):
    import numpy as np

    shape = mat.shape
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        return None
    coo = mat.tocoo()
    if coo.nnz == 0:
        return None
    data = np.asarray(coo.data)
    nz_mask = (data != 0) | np.isnan(data)
    rows = coo.row[nz_mask].astype(np.int64)
    cols = coo.col[nz_mask].astype(np.int64)
    if rows.size == 0:
        return None
    return rows, cols, int(shape[0]), int(shape[1])


def _extract_dense_spy_coords(mat: Any, bh: int, bw: int):
    import numpy as np

    arr = np.asarray(mat)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        return None
    nr, nc = int(arr.shape[0]), int(arr.shape[1])
    if nr * nc > 2_000_000:
        sub = arr[:: max(1, nr // (bh * 2)), :: max(1, nc // (bw * 2))]
        rows, cols = np.nonzero(sub)
        nr, nc = sub.shape
    else:
        rows, cols = np.nonzero(arr)
    if rows.size == 0:
        return None
    return rows, cols, nr, nc


def _paint_matrix_spy(rgba, mat: Any, y0: int, x0: int, bh: int, bw: int, color_rgba: Tuple[int, int, int, int]) -> int:
    """Paint non-zero entries of a sparse/dense 2D matrix into rgba[y0:y0+bh, x0:x0+bw].

    Returns the count of strictly non-zero entries (ignoring structural CSR zeros).
    """
    import numpy as np

    if mat is None or bh <= 0 or bw <= 0:
        return 0
    coords = _extract_sparse_spy_coords(mat) if _is_sparse_matrix_like(mat) else _extract_dense_spy_coords(mat, bh, bw)
    if coords is None:
        return 0
    rows, cols, nr, nc = coords
    r_px = y0 + np.clip((rows * bh) // nr, 0, bh - 1)
    c_px = x0 + np.clip((cols * bw) // nc, 0, bw - 1)
    rgba[r_px, c_px] = color_rgba
    return int(rows.size)


def _spy_proj_summary(label: str, mat: Any, nz: int, proj: Any = None) -> str:
    from .renderer import peek_trait

    sh = getattr(mat, "shape", None)
    sh_str = f"{sh[0]}\u00d7{sh[1]}" if (isinstance(sh, tuple) and len(sh) == 2) else "?"
    parts = [f"{label} ({sh_str}, nnz={nz})"]
    if proj is not None:
        sc = peek_trait(proj, "scale", None)
        if sc is not None and not math.isclose(float(sc), 1.0):
            parts.append(f"scale={_fmt_tick(float(sc))}")
        cfun = peek_trait(proj, "cfun", None)
        if cfun is not None:
            parts.append(type(cfun).__name__)
    return " ".join(parts)


def _compute_spy_block_layout(sn_nnodes: Sequence[int]) -> Tuple[List[int], List[int]]:
    n_sn = len(sn_nnodes)
    target_px = min(192, max(108, 40 * n_sn))
    log_weights = [math.log1p(max(1, nn)) for nn in sn_nnodes]
    w_sum = sum(log_weights) or float(n_sn)
    min_block = 18 if n_sn <= 8 else 10
    block_px = [max(min_block, int(round(target_px * lw / w_sum))) for lw in log_weights]
    offsets = [0]
    for sz in block_px:
        offsets.append(offsets[-1] + sz)
    return block_px, offsets


def _paint_spy_diagonals(rgba, sn_list, offsets, block_px, block_notes) -> Tuple[int, int]:
    from .renderer import peek_trait

    total_edges = 0
    total_projs = 0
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
                block_notes[(i, i)].append(_spy_proj_summary("local", lmat, nz))

        for k, proj in enumerate(list(peek_trait(sn, "projections") or ())):
            wmat = peek_trait(proj, "weights")
            if wmat is not None:
                nz = _paint_matrix_spy(rgba, wmat, y0, x0, bh, bw, _SPY_EDGE_RGBA)
                total_edges += nz
                total_projs += 1
                block_notes[(i, i)].append(_spy_proj_summary(f"intra[{k}]", wmat, nz, proj))
    return total_edges, total_projs


def _resolve_subnet_idx(sn_obj: Any, sn_id_to_idx: dict, sn_name_to_idx: dict) -> Optional[int]:
    from .renderer import peek_trait

    idx = sn_id_to_idx.get(id(sn_obj))
    if idx is None and sn_obj is not None:
        idx = sn_name_to_idx.get(str(peek_trait(sn_obj, "name") or ""))
    return idx


def _paint_spy_inter(rgba, inter_projections, sn_names, sn_id_to_idx, sn_name_to_idx, offsets, block_px, block_notes) -> Tuple[int, int]:
    from .renderer import peek_trait

    total_edges = 0
    total_projs = 0
    for proj in (inter_projections or ()):
        c_idx = _resolve_subnet_idx(peek_trait(proj, "source"), sn_id_to_idx, sn_name_to_idx)
        r_idx = _resolve_subnet_idx(peek_trait(proj, "target"), sn_id_to_idx, sn_name_to_idx)
        if r_idx is None or c_idx is None:
            continue
        wmat = peek_trait(proj, "weights")
        if wmat is None:
            continue
        nz = _paint_matrix_spy(
            rgba, wmat, offsets[r_idx], offsets[c_idx], block_px[r_idx], block_px[c_idx], _SPY_EDGE_RGBA
        )
        total_edges += nz
        total_projs += 1
        block_notes[(r_idx, c_idx)].append(
            _spy_proj_summary(f"{sn_names[c_idx]} \u2192 {sn_names[r_idx]}", wmat, nz, proj)
        )
    return total_edges, total_projs


def _spy_short_label(nm: str, nn: int) -> str:
    base = nm if len(nm) <= 13 else nm[:12] + "\u2026"
    return f"{base} ({nn})" if nn > 0 else base


def _build_spy_svg(
    b64: str,
    sn_names: Sequence[str],
    sn_nnodes: Sequence[int],
    block_px: Sequence[int],
    offsets: Sequence[int],
    block_notes: dict,
    aria: str,
) -> str:
    n_sn = len(sn_names)
    total_px = offsets[-1]
    disp_labels = [_spy_short_label(nm, nn) for nm, nn in zip(sn_names, sn_nnodes)]
    max_lbl = max((len(s) for s in disp_labels), default=6)
    show_labels = n_sn <= 12

    mat_disp = float(min(184, max(112, total_px)))
    scale = mat_disp / float(total_px)
    if show_labels:
        pad_l = float(min(120, max(54, max_lbl * 6 + 14)))
        pad_t = float(min(94, max(46, int(max_lbl * 4.5) + 18)))
        pad_r = float(min(74, max(24, int(max_lbl * 4.3) + 6)))
    else:
        pad_l = pad_t = pad_r = 12.0
    pad_b = 10.0

    svg_w = int(math.ceil(pad_l + mat_disp + pad_r))
    svg_h = int(math.ceil(pad_t + mat_disp + pad_b))

    elems = [
        f'<rect class="tvb-spy-bg" x="{pad_l:.1f}" y="{pad_t:.1f}" width="{mat_disp:.1f}" height="{mat_disp:.1f}"/>',
        f'<image class="tvb-spy-img" href="data:image/png;base64,{b64}" '
        f'x="{pad_l:.1f}" y="{pad_t:.1f}" width="{mat_disp:.1f}" height="{mat_disp:.1f}" preserveAspectRatio="none"/>',
    ]
    for off in offsets[1:-1]:
        pos = off * scale
        elems.append(f'<line class="tvb-spy-grid" x1="{pad_l + pos:.1f}" y1="{pad_t:.1f}" x2="{pad_l + pos:.1f}" y2="{pad_t + mat_disp:.1f}"/>')
        elems.append(f'<line class="tvb-spy-grid" x1="{pad_l:.1f}" y1="{pad_t + pos:.1f}" x2="{pad_l + mat_disp:.1f}" y2="{pad_t + pos:.1f}"/>')

    elems.append(f'<rect class="tvb-spy-frame" x="{pad_l:.1f}" y="{pad_t:.1f}" width="{mat_disp:.1f}" height="{mat_disp:.1f}"/>')

    if show_labels:
        for i, lbl in enumerate(disp_labels):
            mid = (offsets[i] + 0.5 * block_px[i]) * scale
            esc_lbl = escape(lbl, quote=True)
            tx, ty = pad_l + mid, pad_t - 6.0
            elems.append(f'<text class="tvb-spy-label tvb-spy-row-label" x="{pad_l - 6.0:.1f}" y="{pad_t + mid + 3.5:.1f}">{esc_lbl}</text>')
            elems.append(f'<text class="tvb-spy-label tvb-spy-col-label" x="{tx:.1f}" y="{ty:.1f}" transform="rotate(-45 {tx:.1f} {ty:.1f})">{esc_lbl}</text>')

    for r in range(n_sn):
        ry, rh = pad_t + offsets[r] * scale, block_px[r] * scale
        for c in range(n_sn):
            rx, rw = pad_l + offsets[c] * scale, block_px[c] * scale
            notes = block_notes[(r, c)]
            summary = "; ".join(notes) if notes else "no projections"
            tip = f"{sn_names[c]} \u2192 {sn_names[r]}: {summary}"
            elems.append(f'<rect class="tvb-spy-hit" x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}"><title>{escape(tip, quote=True)}</title></rect>')

    return (
        f'<svg class="tvb-spy-svg" viewBox="0 0 {svg_w} {svg_h}" '
        f'width="{svg_w}" height="{svg_h}" role="img" aria-label="{escape(aria, quote=True)}">'
        + "".join(elems)
        + _SVG_CLOSE
    )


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
    sn_names: List[str] = []
    sn_nnodes: List[int] = []
    sn_id_to_idx: dict = {}
    sn_name_to_idx: dict = {}

    for idx, sn in enumerate(sn_list):
        nm = str(peek_trait(sn, "name") or f"subnet_{idx}")
        sn_names.append(nm)
        sn_nnodes.append(int(peek_trait(sn, "nnodes", 0) or 0))
        sn_id_to_idx[id(sn)] = idx
        sn_name_to_idx.setdefault(nm, idx)

    block_px, offsets = _compute_spy_block_layout(sn_nnodes)
    total_px = offsets[-1]
    rgba = np.zeros((total_px, total_px, 4), dtype=np.uint8)
    block_notes: dict = {(r, c): [] for r in range(n_sn) for c in range(n_sn)}

    e_diag, p_diag = _paint_spy_diagonals(rgba, sn_list, offsets, block_px, block_notes)
    e_inter, p_inter = _paint_spy_inter(
        rgba, inter_projections, sn_names, sn_id_to_idx, sn_name_to_idx, offsets, block_px, block_notes
    )
    total_edges = e_diag + e_inter
    total_projs = p_diag + p_inter
    if total_projs == 0:
        return None

    b64 = _encode_rgba_png_b64(rgba)
    meta_parts = [f"{total_projs} projs", f"{total_edges:,} edges"]
    if n_sn > 1:
        meta_parts.append("log-size")
    aria = f"{title}: {n_sn} subnetworks, {total_projs} projections, {total_edges} edges"
    svg = _build_spy_svg(b64, sn_names, sn_nnodes, block_px, offsets, block_notes, aria)

    html = (
        '<div class="tvb-plot-card">'
        f'<div class="tvb-plot-title">{escape(title, quote=True)}'
        f' <span class="tvb-plot-meta">{escape(", ".join(meta_parts), quote=True)}</span></div>'
        f"{svg}"
        '<div class="tvb-plot-hint">rows: target, cols: source \u2022 hover block for details</div>'
        "</div>"
    )
    return HtmlSnippet(html)
