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

"""Diagnostic probes (0, A, B) for CT-MHSA active visual search (zero top-level JAX imports)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from tvb.simulator.active.vsearch.agent import (
    NetworkState,
    VisualSearchCppSession,
    VisualSearchHyperparameters,
    VisualSearchParams,
    _precompute_lag_buckets,
    extract_patches_np,
    jax_agent_step,
    jax_extract_patches,
    make_causal_lags_np,
    make_fresh_state,
    sample_connectome_np,
    load_right_connectome,
)
from tvb.simulator.active.vsearch.data import (
    CELL_SIZE,
    GRID_SIZE,
    IMAGE_SIZE,
    _render_cell_tile_np,
    generate_batch_np,
)


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def probe_0_zero_leakage(
    batch_size: int = 128, n_objects: int = 4
) -> Dict[str, float]:
    """Verify zero Step-0 foveal overlap and zero coarse peripheral orientation leakage."""
    batch = generate_batch_np(101, batch_size=batch_size, n_objects=n_objects, search_mode="feature")
    pos0 = np.zeros((batch_size, 2), dtype=np.float32)
    fovea0 = extract_patches_np(batch.images, pos0, patch_size=24)
    max_fovea0 = float(np.max(np.abs(fovea0)))

    target_patches = extract_patches_np(batch.images, batch.target_coords, patch_size=24)
    min_target_sum = float(np.min(np.sum(target_patches, axis=(1, 2, 3))))

    def _single_cell_periph(color: int, shape: int, bar: int) -> np.ndarray:
        tile = _render_cell_tile_np(color, shape, bar, 0, 0)
        grid = np.zeros((GRID_SIZE, GRID_SIZE, CELL_SIZE, CELL_SIZE, 3), dtype=np.float32)
        grid[1, 1] = tile
        img = grid.transpose(0, 2, 1, 3, 4).reshape(1, IMAGE_SIZE, IMAGE_SIZE, 3)
        return img.reshape(1, 8, 16, 8, 16, 3).mean(axis=(2, 4))

    periph_ring_h = _single_cell_periph(0, 0, 0)
    periph_ring_v = _single_cell_periph(0, 0, 1)
    periph_sq_h = _single_cell_periph(0, 1, 0)
    periph_sq_v = _single_cell_periph(0, 1, 1)

    max_periph_diff = float(np.max(np.abs(periph_sq_h - periph_sq_v)))
    max_periph_ring_diff = float(np.max(np.abs(periph_ring_h - periph_ring_v)))

    assert max_fovea0 == 0.0, f"Step-0 fovea leaked pixels: {max_fovea0}"
    assert max_periph_diff == 0.0, f"Square bar peripheral leakage detected: {max_periph_diff}"
    assert max_periph_ring_diff == 0.0, f"Ring bar peripheral leakage detected: {max_periph_ring_diff}"
    assert min_target_sum > 0.0, "Target patch contains no object pixels"

    return {
        "max_fovea0": max_fovea0,
        "max_periph_diff": max_periph_diff,
        "max_periph_ring_diff": max_periph_ring_diff,
        "min_target_patch_sum": min_target_sum,
    }


def probe_a_belief_update(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    lags: Optional[Any] = None,
    search_mode: str = "feature",
    n_trials: int = 64,
    engine: str = "cpp",
    seed: int = 202,
) -> Dict[str, Any]:
    """Forced scanpath ``Empty(0) -> Distractor -> Target -> Empty(mem)``."""
    batch = generate_batch_np(seed, batch_size=n_trials, n_objects=4, search_mode=search_mode)
    empty_pos = np.zeros((n_trials, 2), dtype=np.float32)
    dist_pos = batch.object_coords[:, 1, :]
    targ_pos = batch.target_coords
    scanpath = [empty_pos, dist_pos, targ_pos, empty_pos]
    names = ["Empty(0)", "Distractor", "Target", "Empty(mem)"]

    coords_1d = (
        (np.arange(hp.periph_grid, dtype=np.float32) * (IMAGE_SIZE // hp.periph_grid)
         + (IMAGE_SIZE // hp.periph_grid) * 0.5 + 0.5)
        / float(IMAGE_SIZE)
    ) * 2.0 - 1.0
    gy, gx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
    visited = np.zeros((n_trials, hp.periph_grid, hp.periph_grid, 1), dtype=np.float32)

    p_true_trace: List[float] = []
    acc_trace: List[float] = []

    if engine == "cpp":
        with VisualSearchCppSession(params, hp, batch_size=n_trials) as sess:
            for pos_t in scanpath:
                cur_foot = np.exp(
                    -12.0 * (
                        (gx[None, :, :, None] - pos_t[:, 0, None, None, None]) ** 2
                        + (gy[None, :, :, None] - pos_t[:, 1, None, None, None]) ** 2
                    )
                ).astype(np.float32)
                visited = np.maximum(visited, cur_foot)
                (logits, _, _, _), _ = sess.step_fixation(
                    batch.images, pos_t, batch.task_ids, visited_mask=visited, drain_monitors=False
                )
                probs = _softmax_np(logits)
                p_true = np.take_along_axis(probs, batch.labels[:, None], axis=-1).squeeze(-1)
                acc = (np.argmax(logits, axis=-1) == batch.labels).astype(np.float32)
                p_true_trace.append(float(np.mean(p_true)))
                acc_trace.append(float(np.mean(acc)))
    elif engine == "jax":
        import jax
        import jax.numpy as jnp

        if getattr(hp, "atlas_mode", "cocomac") == "schaefer100":
            from tvb.simulator.active.vsearch.schaefer100 import load_schaefer100_connectome_np

            c_anat, lengths, _, _ = load_schaefer100_connectome_np()
        else:
            c_anat, lengths, _ = load_right_connectome(hp.mhsa.n_regions)
        lags_np, max_lag = (
            (np.asarray(lags, dtype=np.int32), int(np.max(lags)) + 1)
            if lags is not None
            else make_causal_lags_np(lengths, hp.mhsa.dt, hp.mhsa.v_c)
        )
        bk = _precompute_lag_buckets(lags_np)
        p_j = jax.tree_util.tree_map(jnp.asarray, params)
        st_j = NetworkState(
            M=jnp.zeros((n_trials, hp.mhsa.n_regions, hp.mhsa.n_heads, hp.mhsa.d_v, hp.mhsa.d_k), dtype=jnp.float32),
            history=jnp.zeros((max_lag, n_trials, hp.mhsa.n_regions, hp.mhsa.d_model), dtype=jnp.float32),
            step=0,
            y_prev=jnp.zeros((n_trials, hp.mhsa.n_regions, hp.mhsa.d_model), dtype=jnp.float32),
        )
        c_batch, _ = sample_connectome_np(params, hp, None, n_trials, deterministic=True)
        c_j = jnp.asarray(c_batch)
        imgs_j = jnp.asarray(batch.images)
        tids_j = jnp.asarray(batch.task_ids)
        lags_j = jnp.asarray(lags_np)
        for pos_t in scanpath:
            cur_foot = np.exp(
                -12.0 * (
                    (gx[None, :, :, None] - pos_t[:, 0, None, None, None]) ** 2
                    + (gy[None, :, :, None] - pos_t[:, 1, None, None, None]) ** 2
                )
            ).astype(np.float32)
            visited = np.maximum(visited, cur_foot)
            pos_j = jnp.asarray(pos_t)
            patches_j = jax_extract_patches(imgs_j, pos_j, hp.patch_size)
            st_j, (lg_j, _, _, _) = jax_agent_step(
                p_j, st_j, imgs_j, patches_j, pos_j, tids_j, c_j, lags_j, hp,
                visited_mask=jnp.asarray(visited), lag_buckets=bk
            )
            probs = _softmax_np(np.asarray(lg_j))
            p_true = np.take_along_axis(probs, batch.labels[:, None], axis=-1).squeeze(-1)
            acc = (np.argmax(probs, axis=-1) == batch.labels).astype(np.float32)
            p_true_trace.append(float(np.mean(p_true)))
            acc_trace.append(float(np.mean(acc)))
    else:
        raise ValueError(f"Unknown engine: {engine!r}")

    return {
        "stages": names,
        "p_true_trace": p_true_trace,
        "acc_trace": acc_trace,
        "delta_p_target": float(p_true_trace[2] - p_true_trace[1]),
        "retention_empty": float(p_true_trace[3]),
    }


def probe_b_cue_vector_field(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    lags: Optional[Any] = None,
    engine: str = "cpp",
) -> Dict[str, Any]:
    """Place Red Ring and Green Square at opposing quadrants and flip task cue 0 vs 3."""
    cell_pairs = [
        ((1, 1), (6, 6)),
        ((6, 1), (1, 6)),
        ((1, 3), (6, 4)),
        ((3, 1), (4, 6)),
    ]
    tile_r = _render_cell_tile_np(0, 0, 0, 0, 0)
    tile_g = _render_cell_tile_np(1, 1, 1, 0, 0)

    images_list = []
    tasks_list = []
    ideals_list = []
    for (ax, ay), (bx, by) in cell_pairs:
        grid = np.zeros((8, 8, CELL_SIZE, CELL_SIZE, 3), dtype=np.float32)
        grid[ay, ax] = tile_r
        grid[by, bx] = tile_g
        img = grid.transpose(0, 2, 1, 3, 4).reshape(IMAGE_SIZE, IMAGE_SIZE, 3)
        coord_a = np.array(
            [((ax * 16.0 + 8.5) / 128.0) * 2.0 - 1.0, ((ay * 16.0 + 8.5) / 128.0) * 2.0 - 1.0],
            dtype=np.float32,
        )
        coord_b = np.array(
            [((bx * 16.0 + 8.5) / 128.0) * 2.0 - 1.0, ((by * 16.0 + 8.5) / 128.0) * 2.0 - 1.0],
            dtype=np.float32,
        )
        images_list.extend([img, img])
        tasks_list.extend([0, 3])
        ideals_list.extend([coord_a, coord_b])

    images = np.stack(images_list, axis=0)
    tasks = np.array(tasks_list, dtype=np.int32)
    ideals = np.stack(ideals_list, axis=0)
    B = int(images.shape[0])
    pos = np.zeros((B, 2), dtype=np.float32)

    if engine == "cpp":
        with VisualSearchCppSession(params, hp, batch_size=B) as sess:
            (_, saccade_mu, _, _), _ = sess.step_fixation(
                images, pos, tasks, drain_monitors=False
            )
    elif engine == "jax":
        import jax
        import jax.numpy as jnp

        if getattr(hp, "atlas_mode", "cocomac") == "schaefer100":
            from tvb.simulator.active.vsearch.schaefer100 import load_schaefer100_connectome_np

            _, lengths, _, _ = load_schaefer100_connectome_np()
        else:
            _, lengths, _ = load_right_connectome(hp.mhsa.n_regions)
        lags_np, max_lag = (
            (np.asarray(lags, dtype=np.int32), int(np.max(lags)) + 1)
            if lags is not None
            else make_causal_lags_np(lengths, hp.mhsa.dt, hp.mhsa.v_c)
        )
        st_j = NetworkState(
            M=jnp.zeros((B, hp.mhsa.n_regions, hp.mhsa.n_heads, hp.mhsa.d_v, hp.mhsa.d_k), dtype=jnp.float32),
            history=jnp.zeros((max_lag, B, hp.mhsa.n_regions, hp.mhsa.d_model), dtype=jnp.float32),
            step=0,
            y_prev=jnp.zeros((B, hp.mhsa.n_regions, hp.mhsa.d_model), dtype=jnp.float32),
        )
        c_batch, _ = sample_connectome_np(params, hp, None, B, deterministic=True)
        p_j = jax.tree_util.tree_map(jnp.asarray, params)
        imgs_j = jnp.asarray(images)
        pos_j = jnp.asarray(pos)
        _, (_, sac_j, _, _) = jax_agent_step(
            p_j, st_j, imgs_j, jax_extract_patches(imgs_j, pos_j, hp.patch_size),
            pos_j, jnp.asarray(tasks), jnp.asarray(c_batch), jnp.asarray(lags_np), hp,
            lag_buckets=_precompute_lag_buckets(lags_np),
        )
        saccade_mu = np.asarray(sac_j)
    else:
        raise ValueError(f"Unknown engine: {engine!r}")

    if hp.action_mode == "delta":
        disp = saccade_mu
    elif hp.action_mode == "tanh_abs":
        disp = 0.70 * np.tanh(saccade_mu)
    elif hp.action_mode == "grid64":
        cell_w = IMAGE_SIZE // hp.periph_grid
        coords_1d = (
            (np.arange(hp.periph_grid, dtype=np.float32) * cell_w + cell_w * 0.5 + 0.5)
            / float(IMAGE_SIZE)
        ) * 2.0 - 1.0
        gy, gx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        grid_xy_flat = np.stack([gx.ravel(), gy.ravel()], axis=-1)
        disp = _softmax_np(saccade_mu) @ grid_xy_flat
    else:
        raise ValueError(f"Unknown action_mode: {hp.action_mode!r}")

    s_norm = np.linalg.norm(disp, axis=-1, keepdims=True) + 1e-8
    i_norm = np.linalg.norm(ideals, axis=-1, keepdims=True) + 1e-8
    cos_sims = np.sum((disp / s_norm) * (ideals / i_norm), axis=-1)
    return {
        "mean_cosine_similarity": float(np.mean(cos_sims)),
        "mean_step_norm": float(np.mean(s_norm)),
        "cos_sims": cos_sims,
    }
