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

"""Visual search environment with zero coarse-peripheral orientation leakage.

Provides pure-NumPy batch generation (zero JAX dependency at import/inference
time) and optional JIT-compiled JAX batch generation for GPU/CPU training.
"""

from __future__ import annotations

import functools
from typing import Any, NamedTuple, Union

import numpy as np


IMAGE_SIZE = 128
GRID_SIZE = 8
CELL_SIZE = 16

COLORS_RGB = np.array(
    [
        [1.0, 0.0, 0.0],  # 0: Red
        [0.0, 1.0, 0.0],  # 1: Green
        [0.0, 0.0, 1.0],  # 2: Blue
    ],
    dtype=np.float32,
)

# 32 outer cells (kx, ky) in {1..6}^2 \ {(3,3), (3,4), (4,3), (4,4)}.
# Every object fits inside [16*k + 1 .. 16*k + 15], guaranteeing zero overlap
# across objects and zero overlap with the initial 24x24 fovea [52:76, 52:76].
_OUTER_CELLS_LIST = [
    (kx, ky)
    for ky in range(1, 7)
    for kx in range(1, 7)
    if not (3 <= kx <= 4 and 3 <= ky <= 4)
]
OUTER_CELLS = np.array(_OUTER_CELLS_LIST, dtype=np.int32)  # (32, 2) -> (kx, ky)

COLOR_NAMES = ("Red", "Green", "Blue")
SHAPE_NAMES = ("Ring", "Square")
LABEL_NAMES = ("Horizontal", "Vertical")


class TrialBatch(NamedTuple):
    images: Any         # (B, 128, 128, 3) float32 in [0, 1]
    task_ids: Any       # (B,) int32 in 0..5 (color * 2 + shape)
    labels: Any         # (B,) int32 in {0, 1} (0=Horiz, 1=Vert)
    target_coords: Any  # (B, 2) float32 in [-1, 1], diagnostics/eval ONLY
    object_coords: Any  # (B, N_obj, 2) float32 in [-1, 1], diagnostics ONLY


def _render_cell_tile_np(
    color_idx: int,
    shape_id: int,
    bar_label: int,
    jx: int,
    jy: int,
) -> np.ndarray:
    yy, xx = np.mgrid[0:CELL_SIZE, 0:CELL_SIZE]
    dx = xx - (8 + int(jx))
    dy = yy - (8 + int(jy))
    if int(shape_id) == 0:
        r2 = dx * dx + dy * dy
        frame_mask = (r2 >= 16) & (r2 <= 39)
    else:
        cheb = np.maximum(np.abs(dx), np.abs(dy))
        frame_mask = (cheb >= 5) & (cheb <= 6)
    if int(bar_label) == 0:
        bar_mask = (dy == 0) & (np.abs(dx) <= 2)
    else:
        bar_mask = (dx == 0) & (np.abs(dy) <= 2)
    obj_mask = (frame_mask | bar_mask)[..., None].astype(np.float32)
    return obj_mask * COLORS_RGB[int(color_idx)][None, None, :]


def _rng_integers(rs: Any, low: int, high: int, size=None):
    if hasattr(rs, "integers"):
        return rs.integers(low, high, size=size)
    return rs.randint(low, high, size=size)


def generate_batch_np(
    rng: Union[int, np.random.RandomState, np.random.Generator, None],
    batch_size: int,
    n_objects: int = 4,
    search_mode: str = "feature",
) -> TrialBatch:
    """Pure-NumPy visual search stimulus batch matching JAX geometry bit-for-bit."""
    if not (1 <= int(n_objects) <= 16):
        raise ValueError(f"n_objects must be in [1, 16], got {n_objects}")
    if search_mode not in ("feature", "conjunction"):
        raise ValueError(
            f"search_mode must be 'feature' or 'conjunction', got {search_mode!r}"
        )
    if rng is None:
        rs = np.random.RandomState()
    elif isinstance(rng, (int, np.integer)):
        rs = np.random.RandomState(int(rng))
    else:
        rs = rng

    B = int(batch_size)
    N_obj = int(n_objects)
    images = np.zeros((B, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    task_ids = np.empty((B,), dtype=np.int32)
    labels = np.empty((B,), dtype=np.int32)
    target_coords = np.empty((B, 2), dtype=np.float32)
    object_coords = np.empty((B, N_obj, 2), dtype=np.float32)

    for b in range(B):
        cell_idx = rs.choice(OUTER_CELLS.shape[0], size=N_obj, replace=False)
        cells_xy = OUTER_CELLS[cell_idx]
        task_id = int(_rng_integers(rs, 0, 6))
        label = int(_rng_integers(rs, 0, 2))
        target_color = task_id // 2
        target_shape = task_id % 2
        jitters = _rng_integers(rs, -1, 2, size=(N_obj, 2)).astype(np.int32)

        other_offset = _rng_integers(rs, 1, 3, size=(N_obj,))
        other_color = (target_color + other_offset) % 3
        rand_shape = _rng_integers(rs, 0, 2, size=(N_obj,))
        rand_bar = _rng_integers(rs, 0, 2, size=(N_obj,))

        if search_mode == "feature":
            d_colors = other_color
            d_shapes = rand_shape
        else:
            conj_flip = (np.arange(N_obj) % 2) == 1
            d_colors = np.where(conj_flip, target_color, other_color)
            d_shapes = np.where(conj_flip, 1 - target_shape, target_shape)

        grid = np.zeros(
            (GRID_SIZE, GRID_SIZE, CELL_SIZE, CELL_SIZE, 3), dtype=np.float32
        )
        for o in range(N_obj):
            c_id = target_color if o == 0 else int(d_colors[o])
            s_id = target_shape if o == 0 else int(d_shapes[o])
            b_id = label if o == 0 else int(rand_bar[o])
            tile = _render_cell_tile_np(
                c_id, s_id, b_id, int(jitters[o, 0]), int(jitters[o, 1])
            )
            kx, ky = int(cells_xy[o, 0]), int(cells_xy[o, 1])
            grid[ky, kx] = tile

        images[b] = grid.transpose(0, 2, 1, 3, 4).reshape(IMAGE_SIZE, IMAGE_SIZE, 3)
        centers_px = cells_xy.astype(np.float32) * CELL_SIZE + 8.0 + jitters.astype(np.float32)
        coords = ((centers_px + 0.5) / float(IMAGE_SIZE)) * 2.0 - 1.0
        task_ids[b] = task_id
        labels[b] = label
        object_coords[b] = coords
        target_coords[b] = coords[0]

    return TrialBatch(
        images=images,
        task_ids=task_ids,
        labels=labels,
        target_coords=target_coords,
        object_coords=object_coords,
    )


@functools.lru_cache(maxsize=32)
def _make_batch_generator_cached(n_objects: int, search_mode: str):
    import jax
    import jax.numpy as jnp

    colors_rgb = jnp.asarray(COLORS_RGB, dtype=jnp.float32)
    outer_cells = jnp.asarray(OUTER_CELLS, dtype=jnp.int32)

    def _render_cell_tile(color_idx, shape_id, bar_label, jx, jy):
        yy, xx = jnp.mgrid[0:CELL_SIZE, 0:CELL_SIZE]
        dx = xx - (8 + jx)
        dy = yy - (8 + jy)
        r2 = dx * dx + dy * dy
        mask_ring = (r2 >= 16) & (r2 <= 39)
        cheb = jnp.maximum(jnp.abs(dx), jnp.abs(dy))
        mask_square = (cheb >= 5) & (cheb <= 6)
        frame_mask = jnp.where(shape_id == 0, mask_ring, mask_square)
        mask_h = (dy == 0) & (jnp.abs(dx) <= 2)
        mask_v = (dx == 0) & (jnp.abs(dy) <= 2)
        bar_mask = jnp.where(bar_label == 0, mask_h, mask_v)
        obj_mask = (frame_mask | bar_mask)[..., None].astype(jnp.float32)
        return obj_mask * colors_rgb[color_idx][None, None, :]

    def _single_trial(key):
        k_perm, k_task, k_lbl, k_jit, k_dc, k_ds, k_db = jax.random.split(key, 7)
        cell_indices = jax.random.choice(
            k_perm, outer_cells.shape[0], shape=(n_objects,), replace=False
        )
        cells_xy = outer_cells[cell_indices]
        task_id = jax.random.randint(k_task, (), 0, 6, dtype=jnp.int32)
        label = jax.random.randint(k_lbl, (), 0, 2, dtype=jnp.int32)
        target_color = task_id // 2
        target_shape = task_id % 2
        jitters = jax.random.randint(k_jit, (n_objects, 2), -1, 2, dtype=jnp.int32)
        other_offset = jax.random.randint(k_dc, (n_objects,), 1, 3, dtype=jnp.int32)
        other_color = (target_color + other_offset) % 3
        rand_shape = jax.random.randint(k_ds, (n_objects,), 0, 2, dtype=jnp.int32)
        rand_bar = jax.random.randint(k_db, (n_objects,), 0, 2, dtype=jnp.int32)

        if search_mode == "feature":
            d_colors = other_color
            d_shapes = rand_shape
        else:
            conj_flip = (jnp.arange(n_objects) % 2) == 1
            d_colors = jnp.where(conj_flip, target_color, other_color)
            d_shapes = jnp.where(conj_flip, 1 - target_shape, target_shape)

        is_target = jnp.arange(n_objects) == 0
        obj_colors = jnp.where(is_target, target_color, d_colors)
        obj_shapes = jnp.where(is_target, target_shape, d_shapes)
        obj_bars = jnp.where(is_target, label, rand_bar)

        tiles = jax.vmap(_render_cell_tile)(
            obj_colors, obj_shapes, obj_bars, jitters[:, 0], jitters[:, 1]
        )
        grid = jnp.zeros(
            (GRID_SIZE, GRID_SIZE, CELL_SIZE, CELL_SIZE, 3), dtype=jnp.float32
        )
        grid = grid.at[cells_xy[:, 1], cells_xy[:, 0]].set(tiles)
        image = grid.transpose(0, 2, 1, 3, 4).reshape(IMAGE_SIZE, IMAGE_SIZE, 3)

        centers_px = cells_xy.astype(jnp.float32) * CELL_SIZE + 8.0 + jitters.astype(jnp.float32)
        obj_coords = ((centers_px + 0.5) / float(IMAGE_SIZE)) * 2.0 - 1.0
        tgt_coords = obj_coords[0]
        return image, task_id, label, tgt_coords, obj_coords

    def generate_batch(key, batch_size: int) -> TrialBatch:
        keys = jax.random.split(key, batch_size)
        images, task_ids, labels, target_coords, object_coords = jax.vmap(_single_trial)(keys)
        return TrialBatch(
            images=images,
            task_ids=task_ids,
            labels=labels,
            target_coords=target_coords,
            object_coords=object_coords,
        )

    return jax.jit(generate_batch, static_argnames=("batch_size",))


def make_batch_generator(n_objects: int = 4, search_mode: str = "feature"):
    """Return a cached JIT-compiled JAX batch generator ``(key, batch_size) -> TrialBatch``."""
    n_obj = int(n_objects)
    mode = str(search_mode)
    if not (1 <= n_obj <= 16):
        raise ValueError(f"n_objects must be in [1, 16], got {n_objects}")
    if mode not in ("feature", "conjunction"):
        raise ValueError(
            f"search_mode must be 'feature' or 'conjunction', got {search_mode!r}"
        )
    return _make_batch_generator_cached(n_obj, mode)


def generate_batch(
    key: Any,
    batch_size: int,
    n_objects: int = 4,
    search_mode: str = "feature",
) -> TrialBatch:
    """Dispatch batch generation to pure NumPy (no JAX) or JIT JAX depending on ``key``."""
    if key is None or isinstance(
        key, (int, np.integer, np.random.RandomState, np.random.Generator)
    ):
        return generate_batch_np(
            key, batch_size=batch_size, n_objects=n_objects, search_mode=search_mode
        )
    return make_batch_generator(n_objects=n_objects, search_mode=search_mode)(
        key, batch_size
    )
