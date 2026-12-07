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

"""Closed-loop visual search rollout & set-size evaluation (default: TVB C++ IR)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from tvb.simulator.active.vsearch.agent import (
    VisualSearchCppSession,
    VisualSearchHyperparameters,
    VisualSearchParams,
    _get_bilateral_anchors,
    _norm_vec_np,
    load_right_connectome,
    make_causal_lags_np,
    sample_connectome_np,
)
from tvb.simulator.active.vsearch.data import IMAGE_SIZE, generate_batch_np
from tvb.simulator.active.vsearch.schaefer100 import load_schaefer100_connectome_np


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _concat_monitor_chunks(
    chunks: List[Dict[str, Tuple[np.ndarray, np.ndarray]]]
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for key in ("eeg", "bold"):
        ts_list = []
        ds_list = []
        for ch in chunks:
            if key in ch and ch[key][0].size > 0:
                ts_list.append(ch[key][0])
                ds_list.append(ch[key][1])
        if ts_list:
            axis = 1 if ds_list[0].ndim == 5 else 0
            out[key] = (
                np.concatenate(ts_list, axis=0),
                np.concatenate(ds_list, axis=axis),
            )
    return out


def rollout_cpp_episodes(
    session_or_params: Union[VisualSearchCppSession, VisualSearchParams],
    hp: Optional[VisualSearchHyperparameters],
    images: np.ndarray,
    task_ids: np.ndarray,
    *,
    n_saccades: int = 6,
    deterministic: bool = True,
    deterministic_conn: Optional[bool] = None,
    rng: Optional[np.random.RandomState] = None,
    noise_rng: Optional[np.random.RandomState] = None,
    drain_monitors: bool = False,
    full_surprise_trace: bool = False,
    lesion_mask: Optional[np.ndarray] = None,
    return_traces: bool = False,
    prior_new_mean_override: Optional[float] = None,
    new_edge_scale_override: Optional[float] = None,
):
    """Execute closed-loop ``n_saccades`` + final fixation rollout on :class:`VisualSearchCppSession`."""
    imgs = np.asarray(images, dtype=np.float32)
    tids = np.asarray(task_ids, dtype=np.int32)
    B = int(imgs.shape[0])

    owns_session = not isinstance(session_or_params, VisualSearchCppSession)
    if owns_session:
        if hp is None:
            raise ValueError("hp is required when passing VisualSearchParams")
        sess = VisualSearchCppSession(session_or_params, hp, batch_size=B)
    else:
        sess = session_or_params

    eff_hp = sess.hp
    try:
        det_conn = deterministic if deterministic_conn is None else deterministic_conn
        sess.reset(
            batch_size=B,
            deterministic=det_conn,
            rng=rng,
            prior_new_mean_override=prior_new_mean_override,
            new_edge_scale_override=new_edge_scale_override,
        )

        cell_w = int(imgs.shape[2]) // eff_hp.periph_grid
        coords_1d = (
            (np.arange(eff_hp.periph_grid, dtype=np.float32) * cell_w + cell_w * 0.5 + 0.5)
            / np.float32(imgs.shape[2])
        ) * np.float32(2.0) - np.float32(1.0)
        gy, gx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        grid_xy_flat = np.stack([gx.ravel(), gy.ravel()], axis=-1)

        ior_supp = float(getattr(eff_hp, "ior_suppression", 0.0))
        use_dorsal_ior = ior_supp > 0.0 and eff_hp.action_mode == "delta"
        if use_dorsal_ior:
            ch16 = int(imgs.shape[1]) // 16
            cw16 = int(imgs.shape[2]) // 16
            g16_y = (
                (np.arange(16, dtype=np.float32) * ch16 + ch16 * 0.5) / np.float32(imgs.shape[1])
            ) * np.float32(2.0) - np.float32(1.0)
            g16_x = (
                (np.arange(16, dtype=np.float32) * cw16 + cw16 * 0.5) / np.float32(imgs.shape[2])
            ) * np.float32(2.0) - np.float32(1.0)
            gy16, gx16 = np.meshgrid(g16_y, g16_x, indexing="ij")
            g16_xy = np.stack([gx16.ravel(), gy16.ravel()], axis=-1)
            sal16_base = np.mean(np.sum(imgs.reshape(B, 16, ch16, 16, cw16, 3), axis=-1), axis=(2, 4))
            vis16 = np.zeros((B, 16, 16), dtype=np.float32)

        is_precue = getattr(eff_hp, "cue_mode", "persistent") == "transient_precue"
        if is_precue:
            blank_imgs = np.zeros_like(imgs)
            sess.step_fixation(
                blank_imgs,
                np.zeros((B, 2), dtype=np.float32),
                tids,
                visited_mask=None,
                cue_scale=1.0,
                lesion_mask=lesion_mask,
                return_traces=return_traces,
                noise_rng=noise_rng,
                drain_monitors=drain_monitors,
            )
        cue_search = 0.0 if is_precue else 1.0

        pos = np.zeros((B, 2), dtype=np.float32)
        visited = np.zeros((B, eff_hp.periph_grid, eff_hp.periph_grid, 1), dtype=np.float32)
        log_std = np.clip(np.asarray(sess.params.saccade_log_std, dtype=np.float32), -2.2, -0.5)
        std = np.exp(log_std)
        rs = np.random.RandomState(0) if rng is None else rng

        logits_list = []
        pos_list = []
        values_list = []
        surp_list = []
        x_tr_list = []
        y_tr_list = []
        mon_chunks = []

        for _ in range(int(n_saccades)):
            cur_foot = np.exp(
                -12.0 * (
                    (gx[None, :, :, None] - pos[:, 0, None, None, None]) ** 2
                    + (gy[None, :, :, None] - pos[:, 1, None, None, None]) ** 2
                )
            ).astype(np.float32)
            visited = np.maximum(visited, cur_foot)
            step_res = sess.step_fixation(
                imgs, pos, tids,
                visited_mask=visited,
                cue_scale=cue_search,
                lesion_mask=lesion_mask,
                full_surprise_trace=full_surprise_trace,
                return_traces=return_traces,
                noise_rng=noise_rng,
                drain_monitors=drain_monitors,
            )
            if return_traces:
                (logits, mu, value, surp), mons, (x_tr, y_tr) = step_res
                x_tr_list.append(x_tr)
                y_tr_list.append(y_tr)
            else:
                (logits, mu, value, surp), mons = step_res
            logits_list.append(logits)
            pos_list.append(pos.copy())
            values_list.append(value)
            surp_list.append(surp)
            if drain_monitors and mons:
                mon_chunks.append(mons)

            if use_dorsal_ior:
                foot16 = np.exp(
                    -10.0 * (
                        (gx16[None, :, :] - pos[:, 0, None, None]) ** 2
                        + (gy16[None, :, :] - pos[:, 1, None, None]) ** 2
                    )
                ).astype(np.float32)
                vis16 = np.maximum(vis16, foot16)
                fef_bias = 1.0 + 0.25 * np.tanh(
                    mu[:, 0, None, None] * gx16[None, :, :] + mu[:, 1, None, None] * gy16[None, :, :]
                )
                pri_map = sal16_base * np.maximum(1.0 - ior_supp * vis16, 0.02) * fef_bias
                pri_flat = pri_map.reshape(B, -1)
                p_max = np.max(pri_flat, axis=-1, keepdims=True)
                w_peak = np.exp((pri_flat - p_max) / 0.008) * (pri_flat > 1e-4)
                w_sum = np.sum(w_peak, axis=-1, keepdims=True)
                peak_xy = np.where(w_sum > 1e-6, (w_peak @ g16_xy) / (w_sum + 1e-8), pos)
                if deterministic:
                    next_pos = np.clip(peak_xy, -0.75, 0.75)
                else:
                    next_pos = np.clip(
                        peak_xy + 0.03 * rs.randn(*mu.shape).astype(np.float32), -0.75, 0.75
                    )
                pos = next_pos.astype(np.float32)
            elif eff_hp.action_mode == "delta":
                if deterministic:
                    action = mu
                else:
                    action = mu + std[None, :] * rs.randn(*mu.shape).astype(np.float32)
                pos = np.clip(pos + action, -0.75, 0.75).astype(np.float32)
            elif eff_hp.action_mode == "tanh_abs":
                if deterministic:
                    u = mu
                else:
                    u = mu + std[None, :] * rs.randn(*mu.shape).astype(np.float32)
                pos = (0.70 * np.tanh(u)).astype(np.float32)
            elif eff_hp.action_mode == "grid64":
                eff_logits = mu - 5.0 * visited.reshape(B, -1)
                if deterministic:
                    idx = np.argmax(eff_logits, axis=-1)
                else:
                    probs_grid = _softmax_np(eff_logits)
                    idx = np.array([rs.choice(probs_grid.shape[1], p=probs_grid[b]) for b in range(B)])
                pos = grid_xy_flat[idx].astype(np.float32)
            else:
                raise ValueError(f"Unknown action_mode: {eff_hp.action_mode!r}")

        foot_T = np.exp(
            -12.0 * (
                (gx[None, :, :, None] - pos[:, 0, None, None, None]) ** 2
                + (gy[None, :, :, None] - pos[:, 1, None, None, None]) ** 2
            )
        ).astype(np.float32)
        visited_T = np.maximum(visited, foot_T)
        fin_res = sess.step_fixation(
            imgs, pos, tids,
            visited_mask=visited_T,
            cue_scale=cue_search,
            lesion_mask=lesion_mask,
            full_surprise_trace=full_surprise_trace,
            return_traces=return_traces,
            noise_rng=noise_rng,
            drain_monitors=drain_monitors,
        )
        if return_traces:
            (logits_T, _, value_T, surp_T), mons_T, (x_tr_T, y_tr_T) = fin_res
            x_tr_list.append(x_tr_T)
            y_tr_list.append(y_tr_T)
        else:
            (logits_T, _, value_T, surp_T), mons_T = fin_res
        logits_list.append(logits_T)
        pos_list.append(pos.copy())
        values_list.append(value_T)
        surp_list.append(surp_T)
        if drain_monitors and mons_T:
            mon_chunks.append(mons_T)
    finally:
        if owns_session:
            sess.close()

    base_out = (
        np.stack(logits_list, axis=1),
        np.stack(pos_list, axis=1),
        np.stack(values_list, axis=1),
        np.stack(surp_list, axis=1),
        _concat_monitor_chunks(mon_chunks),
    )
    if return_traces:
        return base_out + (np.stack(x_tr_list, axis=1), np.stack(y_tr_list, axis=1))
    return base_out


def _readout_step_logits_np(
    params: VisualSearchParams, hp: VisualSearchHyperparameters, y_steps: np.ndarray
) -> np.ndarray:
    """Apply cortical TCI+PFCDL answer readout across micro-steps (B, K, N, D) -> (B, K, C)."""
    anc = _get_bilateral_anchors(hp)
    if getattr(hp, "bilateral_mode", False):
        tci_act = np.concatenate(
            [_norm_vec_np(y_steps[:, :, anc["r_tci"], :]), _norm_vec_np(y_steps[:, :, anc["l_tci"], :])],
            axis=-1,
        )
        pfc_act = np.concatenate(
            [_norm_vec_np(y_steps[:, :, anc["r_pfc"], :]), _norm_vec_np(y_steps[:, :, anc["l_pfc"], :])],
            axis=-1,
        )
    else:
        tci_act = _norm_vec_np(y_steps[:, :, anc["r_tci"], :])
        pfc_act = _norm_vec_np(y_steps[:, :, anc["r_pfc"], :])
    ans_act = np.concatenate([tci_act, pfc_act], axis=-1)
    return (ans_act @ params.head_answer_w + params.head_answer_b).astype(np.float32)


def rollout_stream_cpp(
    session_or_params: Union[VisualSearchCppSession, VisualSearchParams],
    hp: Optional[VisualSearchHyperparameters],
    images_seq: np.ndarray,
    task_ids_seq: np.ndarray,
    *,
    post_blank_steps: int = 0,
    deterministic_conn: bool = True,
    lesion_mask: Optional[np.ndarray] = None,
    return_traces: bool = False,
    reset_each_trial: bool = False,
    cue_scale: float = 1.0,
    rng: Optional[np.random.RandomState] = None,
    noise_rng: Optional[np.random.RandomState] = None,
    prior_new_mean_override: Optional[float] = None,
    new_edge_scale_override: Optional[float] = None,
):
    """Execute continuous multi-trial foveal stream rollout on :class:`VisualSearchCppSession`."""
    imgs_seq = np.asarray(images_seq, dtype=np.float32)
    tids_raw = np.asarray(task_ids_seq, dtype=np.int32)
    B, L_seq = int(imgs_seq.shape[0]), int(imgs_seq.shape[1])
    tids_seq = np.broadcast_to(tids_raw[:, None], (B, L_seq)) if tids_raw.ndim == 1 else tids_raw

    owns_session = not isinstance(session_or_params, VisualSearchCppSession)
    if owns_session:
        if hp is None:
            raise ValueError("hp is required when passing VisualSearchParams")
        sess = VisualSearchCppSession(session_or_params, hp, batch_size=B)
    else:
        sess = session_or_params

    try:
        eff_hp = sess.hp
        c_arr, kl_conn = sample_connectome_np(
            sess.params,
            eff_hp,
            rng,
            batch_size=B,
            deterministic=deterministic_conn,
            prior_new_mean_override=prior_new_mean_override,
            new_edge_scale_override=new_edge_scale_override,
        )
        sess.reset(batch_size=B, c_batch=c_arr)

        pos0 = np.zeros((B, 2), dtype=np.float32)
        visited_zero = np.zeros((B, eff_hp.periph_grid, eff_hp.periph_grid, 1), dtype=np.float32)
        blank_img = np.zeros_like(imgs_seq[:, 0]) if post_blank_steps > 0 else None

        logits_list = []
        step_logits_list = []
        values_list = []
        surp_list = []
        x_list = []
        y_list = []

        for t in range(L_seq):
            if reset_each_trial and t > 0:
                sess.reset(batch_size=B, c_batch=c_arr)
            imgs_t = imgs_seq[:, t]
            tids_t = tids_seq[:, t]
            (logits1, _, value1, surp1), _, (x1, y1) = sess.step_fixation(
                imgs_t,
                pos0,
                tids_t,
                visited_mask=visited_zero,
                cue_scale=cue_scale,
                lesion_mask=lesion_mask,
                return_traces=True,
                noise_rng=noise_rng,
                drain_monitors=False,
            )
            if post_blank_steps > 0:
                (logits2, _, value2, surp2), _, (x2, y2) = sess.step_fixation(
                    blank_img,
                    pos0,
                    tids_t,
                    visited_mask=visited_zero,
                    cue_scale=cue_scale,
                    lesion_mask=lesion_mask,
                    return_traces=True,
                    noise_rng=noise_rng,
                    drain_monitors=False,
                    steps_override=int(post_blank_steps),
                )
                logits_t = logits2
                value_t = value2
                surp_t = np.concatenate([surp1, surp2], axis=1)
                x_t = np.concatenate([x1, x2], axis=1)
                y_t = np.concatenate([y1, y2], axis=1)
            else:
                logits_t = logits1
                value_t = value1
                surp_t = surp1
                x_t = x1
                y_t = y1

            step_logits_t = _readout_step_logits_np(sess.params, eff_hp, y_t)
            logits_list.append(logits_t)
            step_logits_list.append(step_logits_t)
            values_list.append(value_t)
            surp_list.append(surp_t)
            if return_traces:
                x_list.append(x_t)
                y_list.append(y_t)
    finally:
        if owns_session:
            sess.close()

    out = (
        np.stack(logits_list, axis=1),
        np.stack(step_logits_list, axis=1),
        np.stack(values_list, axis=1),
        np.stack(surp_list, axis=1),
        np.float32(kl_conn),
    )
    if return_traces:
        return out + (np.stack(x_list, axis=1), np.stack(y_list, axis=1))
    return out


def evaluate_set_size(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    lags: Optional[Any] = None,
    *,
    n_objects: int = 4,
    n_saccades: int = 6,
    search_mode: str = "feature",
    target_present_prob: float = 1.0,
    num_episodes: int = 64,
    k_ens: int = 4,
    seed: int = 999,
    engine: str = "cpp",
) -> Dict[str, float]:
    """Evaluate accuracy, foveation latency, and posterior ensemble spread on set size ``N``."""
    batch = generate_batch_np(
        seed + n_objects * 31,
        batch_size=num_episodes,
        n_objects=n_objects,
        search_mode=search_mode,
        target_present_prob=target_present_prob,
    )

    if engine == "cpp":
        sess = VisualSearchCppSession(params, hp, batch_size=num_episodes)
        try:
            logits_all, pos_all, _, _, _ = rollout_cpp_episodes(
                sess, hp, batch.images, batch.task_ids,
                n_saccades=n_saccades, deterministic=True, deterministic_conn=True,
            )
            ens_probs = []
            for m in range(int(k_ens)):
                lg_m, _, _, _, _ = rollout_cpp_episodes(
                    sess, hp, batch.images, batch.task_ids,
                    n_saccades=n_saccades, deterministic=True, deterministic_conn=False,
                    rng=np.random.RandomState(5000 + m + 100 * n_objects),
                )
                ens_probs.append(_softmax_np(lg_m[:, -1, :]))
        finally:
            sess.close()
    elif engine == "jax":
        import jax
        import jax.numpy as jnp
        from tvb.simulator.active.vsearch.agent import _precompute_lag_buckets
        from tvb.simulator.active.vsearch.train import make_rollout

        if lags is None:
            if getattr(hp, "atlas_mode", "cocomac") == "schaefer100":
                _, lengths_np, _, _ = load_schaefer100_connectome_np()
            else:
                _, lengths_np, _ = load_right_connectome(hp.mhsa.n_regions)
            lags_np, max_lag = make_causal_lags_np(lengths_np, hp.mhsa.dt, hp.mhsa.v_c)
        else:
            lags_np = np.asarray(lags, dtype=np.int32)
            max_lag = int(np.max(lags_np)) + 1 if lags_np.size > 0 else 4
        bk = _precompute_lag_buckets(lags_np)
        p_j = jax.tree_util.tree_map(lambda x: jnp.asarray(x) if x is not None else None, params)
        st_j = NetworkState_from_dims(num_episodes, hp, max_lag)
        imgs_j = jnp.asarray(batch.images)
        tids_j = jnp.asarray(batch.task_ids)
        lags_j = jnp.asarray(lags_np)

        r_det = jax.jit(make_rollout(hp, n_saccades=n_saccades, deterministic=True, lag_buckets=bk))
        lg_j, _, _, pos_j, _, _, _, _ = r_det(p_j, st_j, lags_j, imgs_j, tids_j, None)
        logits_all = np.asarray(lg_j)
        pos_all = np.asarray(pos_j)

        r_ens = jax.jit(make_rollout(hp, n_saccades=n_saccades, deterministic=True, deterministic_conn=False, lag_buckets=bk))
        ens_probs = []
        for m in range(int(k_ens)):
            lg_m, _, _, _, _, _, _, _ = r_ens(p_j, st_j, lags_j, imgs_j, tids_j, jax.random.PRNGKey(5000 + m + 100 * n_objects))
            ens_probs.append(_softmax_np(np.asarray(lg_m[:, -1, :])))
    else:
        raise ValueError(f"Unknown engine: {engine!r}")

    probs_all = _softmax_np(logits_all)
    preds_0 = np.argmax(logits_all[:, 0, :], axis=-1)
    preds_T = np.argmax(logits_all[:, -1, :], axis=-1)
    acc_0 = float(np.mean(preds_0 == batch.labels))
    acc_T = float(np.mean(preds_T == batch.labels))
    conf_0 = float(np.mean(np.max(probs_all[:, 0, :], axis=-1)))
    conf_T = float(np.mean(np.max(probs_all[:, -1, :], axis=-1)))

    correct_np = preds_T == batch.labels
    linf_target = np.max(np.abs(pos_all - batch.target_coords[:, None, :]), axis=-1)
    strict_hit_seq = linf_target <= (9.0 / 64.0)
    patch_hit_seq = linf_target <= (12.0 / 64.0)

    present = (batch.labels < 2) if float(target_present_prob) < 1.0 else np.ones((num_episodes,), dtype=bool)
    ever_strict_hit = np.any(strict_hit_seq, axis=1)
    ever_patch_hit = np.any(patch_hit_seq, axis=1)
    final_hit = patch_hit_seq[:, -1]

    hit_steps = []
    for b in np.where(present)[0]:
        idx = np.where(patch_hit_seq[b])[0]
        if len(idx) > 0:
            hit_steps.append(float(idx[0]))
    mean_first_hit_step = float(np.mean(hit_steps)) if hit_steps else float(n_saccades)

    pres_hit = present & ever_patch_hit
    pres_miss = present & (~ever_patch_hit)
    acc_on_hit = float(np.mean(correct_np[pres_hit])) if np.any(pres_hit) else 0.0
    acc_on_miss = float(np.mean(correct_np[pres_miss])) if np.any(pres_miss) else 0.0

    obj_coords = np.asarray(batch.object_coords, dtype=np.float32)
    if obj_coords.shape[1] > 0:
        linf_obj = np.max(np.abs(pos_all[:, :, None, :] - obj_coords[:, None, :, :]), axis=-1)
        obj_visited = np.any(linf_obj <= (12.0 / 64.0), axis=1)
        is_dist = np.ones(obj_coords.shape[:2], dtype=bool)
        is_dist[:, 0] = ~present
        is_dist &= np.all(obj_coords > -5.0, axis=-1)
        mean_distractor_visits = float(np.mean(np.sum(obj_visited & is_dist, axis=1)))
    else:
        mean_distractor_visits = 0.0

    ens_std_prob = float(np.mean(np.std(np.stack(ens_probs, axis=0), axis=0))) if ens_probs else 0.0
    if ens_probs:
        ens_arr = np.stack(ens_probs, axis=0)
        ens_accs = [float(np.mean(np.argmax(p_m, axis=-1) == batch.labels)) for p_m in ens_arr]
        ens_acc_mean = float(np.mean(ens_accs))
        ens_acc_std = float(np.std(ens_accs))
        ens_prob_std = float(np.mean(np.std(ens_arr[:, :, 1], axis=0)))
    else:
        ens_acc_mean = acc_T
        ens_acc_std = 0.0
        ens_prob_std = 0.0

    strict_hit_rate = float(np.mean(ever_strict_hit[present])) if np.any(present) else 0.0
    patch_hit_rate = float(np.mean(ever_patch_hit[present])) if np.any(present) else 0.0
    final_hit_rate = float(np.mean(final_hit[present])) if np.any(present) else 0.0

    return {
        "n_objects": float(n_objects),
        "num_episodes": int(num_episodes),
        "acc_0": acc_0,
        "acc_T": acc_T,
        "conf_0": conf_0,
        "conf_T": conf_T,
        "strict_hit_rate": strict_hit_rate,
        "patch_hit_rate": patch_hit_rate,
        "final_hit_rate": final_hit_rate,
        "mean_first_hit_step": mean_first_hit_step,
        "acc_on_hit": acc_on_hit,
        "acc_on_miss": acc_on_miss,
        "mean_distractor_visits": mean_distractor_visits,
        "ens_acc_mean": ens_acc_mean,
        "ens_acc_std": ens_acc_std,
        "ens_prob_std": ens_prob_std,
        "ens_std_prob": ens_std_prob,
    }


def NetworkState_from_dims(B: int, hp: VisualSearchHyperparameters, max_lag: int):
    import jax.numpy as jnp
    from tvb.simulator.active.vsearch.agent import NetworkState

    return NetworkState(
        M=jnp.zeros((B, hp.mhsa.n_regions, hp.mhsa.n_heads, hp.mhsa.d_v, hp.mhsa.d_k), dtype=jnp.float32),
        history=jnp.zeros((max_lag, B, hp.mhsa.n_regions, hp.mhsa.d_model), dtype=jnp.float32),
        step=0,
        y_prev=jnp.zeros((B, hp.mhsa.n_regions, hp.mhsa.d_model), dtype=jnp.float32),
    )
