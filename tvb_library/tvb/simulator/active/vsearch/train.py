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

"""Two-stage zero-oracle passive + active RL + variational connectome trainer (JAX/Optax).

Requires optional ``[train]`` dependencies (`jax`, `optax`), imported lazily inside
training functions so ``tvb.simulator.active.vsearch`` works cleanly without JAX.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import numpy as onp

from tvb.simulator.active.vsearch.agent import (
    NetworkState,
    VisualSearchHyperparameters,
    VisualSearchParams,
    _get_bilateral_anchors,
    _norm_vec_np,
    _precompute_lag_buckets,
    default_visual_search_hp,
    init_visual_search,
    jax_agent_step,
    jax_extract_patches,
    load_checkpoint,
    load_right_connectome,
    make_fresh_state,
    make_optimizer,
    sample_connectome_jax,
    save_checkpoint,
    summarize_connectome_posterior,
)
from tvb.simulator.active.vsearch.data import make_batch_generator
from tvb.simulator.active.vsearch.schaefer100 import load_schaefer100_connectome_np


class TrainConfig(NamedTuple):
    info_reward: float = 2.0
    foveate_reward: float = 0.0
    term_reward: float = 1.5
    step_cost: float = 0.02
    pol_coef: float = 1.0
    val_coef: float = 0.25
    ent_coef: float = 0.005
    kl_beta: float = 1e-4
    gamma: float = 0.99
    gae_lam: float = 0.95


def gaussian_log_prob(action: Any, mean: Any, log_std: Any) -> Any:
    """Isotropic/diagonal Gaussian log-probability summed over action dims."""
    import jax.numpy as jnp

    std = jnp.exp(log_std)[None, :]
    z = (action - mean) / std
    return -0.5 * jnp.sum(
        z * z + 2.0 * log_std[None, :] + jnp.log(2.0 * jnp.pi), axis=-1
    )


def calculate_gae(
    rewards: Any,
    values: Any,
    bootstrap_value: Any,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[Any, Any]:
    """Compute GAE advantages and critic targets for ``(B, T)`` trajectories."""
    import jax
    import jax.numpy as jnp

    rewards_T = rewards.T
    values_T = values.T
    next_values_T = jnp.concatenate([values_T[1:], bootstrap_value[None, :]], axis=0)
    deltas = rewards_T + gamma * next_values_T - values_T

    def scan_body(next_adv, delta):
        adv = delta + gamma * lam * next_adv
        return adv, adv

    _, advantages_T = jax.lax.scan(
        scan_body, jnp.zeros_like(rewards_T[0]), deltas, reverse=True
    )
    targets_T = advantages_T + values_T
    return advantages_T.T, targets_T.T


def make_rollout(
    hp: VisualSearchHyperparameters,
    n_saccades: int = 6,
    deterministic: bool = False,
    deterministic_conn: Optional[bool] = None,
    lag_buckets: Optional[Tuple[Any, Any]] = None,
    lesion_mask: Optional[Any] = None,
    return_traces: bool = False,
):
    """Build JIT-friendly active rollout function over ``n_saccades`` + final fixation."""
    det_conn = deterministic if deterministic_conn is None else deterministic_conn
    is_precue = getattr(hp, "cue_mode", "persistent") == "transient_precue"
    use_cort_noise = float(getattr(hp, "cortical_noise_std", 0.0)) > 0.0

    def rollout_fn(
        params: VisualSearchParams,
        init_state: NetworkState,
        lags: Optional[Any],
        images: Any,
        task_ids: Any,
        key: Optional[Any],
        prior_new_mean_override: Optional[Any] = None,
        new_edge_scale_override: Optional[Any] = None,
    ):
        import jax
        import jax.numpy as jnp

        buckets = (
            _precompute_lag_buckets(lags)
            if (lag_buckets is None and lags is not None)
            else lag_buckets
        )
        B = images.shape[0]
        has_key = key is not None
        if not has_key:
            k_conn = None
            k_scan = jax.random.PRNGKey(0)
            k_precue_noise = None
            k_fin_noise = None
        elif use_cort_noise:
            if is_precue:
                k_conn, k_precue_noise, k_scan, k_fin_noise = jax.random.split(key, 4)
            else:
                k_conn, k_scan, k_fin_noise = jax.random.split(key, 3)
                k_precue_noise = None
        else:
            k_conn, k_scan = jax.random.split(key, 2)
            k_precue_noise = None
            k_fin_noise = None

        c_batch, kl_conn = sample_connectome_jax(
            params,
            hp,
            k_conn,
            B,
            deterministic=det_conn,
            prior_new_mean_override=prior_new_mean_override,
            new_edge_scale_override=new_edge_scale_override,
        )
        pos_init = jnp.zeros((B, 2), dtype=jnp.float32)
        state_start = init_state
        if is_precue:
            blank_imgs = jnp.zeros_like(images)
            blank_patches = jnp.zeros(
                (B, hp.patch_size, hp.patch_size, images.shape[3]), dtype=jnp.float32
            )
            state_start, _ = jax_agent_step(
                params,
                init_state,
                blank_imgs,
                blank_patches,
                pos_init,
                task_ids,
                c_batch,
                lags,
                hp,
                visited_mask=None,
                cue_scale=1.0,
                lesion_mask=lesion_mask,
                return_traces=False,
                lag_buckets=buckets,
                noise_key=k_precue_noise,
            )
        cue_search = 0.0 if is_precue else 1.0

        cell_w = images.shape[2] // hp.periph_grid
        coords_1d = (
            (jnp.arange(hp.periph_grid, dtype=jnp.float32) * cell_w + cell_w * 0.5 + 0.5)
            / float(images.shape[2])
        ) * 2.0 - 1.0
        gy, gx = jnp.meshgrid(coords_1d, coords_1d, indexing="ij")
        grid_xy_flat = jnp.stack([gx.ravel(), gy.ravel()], axis=-1)
        visited_init = jnp.zeros((B, hp.periph_grid, hp.periph_grid, 1), dtype=jnp.float32)
        use_dorsal_ior = (float(getattr(hp, "ior_suppression", 0.0)) > 0.0) and (hp.action_mode == "delta")
        if use_dorsal_ior:
            ch16 = images.shape[1] // 16
            cw16 = images.shape[2] // 16
            g16_y = ((jnp.arange(16, dtype=jnp.float32) * ch16 + ch16 * 0.5) / float(images.shape[1])) * 2.0 - 1.0
            g16_x = ((jnp.arange(16, dtype=jnp.float32) * cw16 + cw16 * 0.5) / float(images.shape[2])) * 2.0 - 1.0
            gy16, gx16 = jnp.meshgrid(g16_y, g16_x, indexing="ij")
            grid16_xy = jnp.stack([gx16.ravel(), gy16.ravel()], axis=-1)
            sal16_base = jnp.mean(jnp.sum(images.reshape(B, 16, ch16, 16, cw16, 3), axis=-1), axis=(2, 4))
            vis16_init = jnp.zeros((B, 16, 16), dtype=jnp.float32)
        else:
            vis16_init = jnp.zeros((B, 1, 1), dtype=jnp.float32)
        log_std = jnp.clip(params.saccade_log_std, -2.2, -0.5)
        std = jnp.exp(log_std)

        def step_body(carry, _step_idx):
            state, pos, visited, vis16, k = carry
            cur_foot = jnp.exp(
                -12.0
                * (
                    (gx[None, :, :, None] - pos[:, 0, None, None, None]) ** 2
                    + (gy[None, :, :, None] - pos[:, 1, None, None, None]) ** 2
                )
            )
            visited_now = jax.lax.stop_gradient(jnp.maximum(visited, cur_foot))
            if use_dorsal_ior:
                foot16 = jnp.exp(
                    -10.0
                    * (
                        (gx16[None, :, :] - pos[:, 0, None, None]) ** 2
                        + (gy16[None, :, :] - pos[:, 1, None, None]) ** 2
                    )
                )
                vis16_now = jax.lax.stop_gradient(jnp.maximum(vis16, foot16))
            else:
                vis16_now = vis16
            patches = jax_extract_patches(images, pos, hp.patch_size)
            if has_key and use_cort_noise:
                k, k_step_noise = jax.random.split(k)
            else:
                k_step_noise = None
            step_res = jax_agent_step(
                params,
                state,
                images,
                patches,
                pos,
                task_ids,
                c_batch,
                lags,
                hp,
                visited_mask=visited_now,
                cue_scale=cue_search,
                lesion_mask=lesion_mask,
                return_traces=return_traces,
                lag_buckets=buckets,
                noise_key=k_step_noise,
            )
            if return_traces:
                new_state, (logits, mu, value, surprise), (x_tr, y_tr) = step_res
            else:
                new_state, (logits, mu, value, surprise) = step_res

            if hp.action_mode == "delta":
                if use_dorsal_ior:
                    fef_bias = 1.0 + 0.25 * jnp.tanh(
                        mu[:, 0, None, None] * gx16[None, :, :] + mu[:, 1, None, None] * gy16[None, :, :]
                    )
                    pri_map = sal16_base * jnp.maximum(1.0 - float(hp.ior_suppression) * vis16_now, 0.02) * fef_bias
                    pri_flat = pri_map.reshape(B, -1)
                    p_max = jnp.max(pri_flat, axis=-1, keepdims=True)
                    w_peak = jnp.exp((pri_flat - p_max) / 0.008) * (pri_flat > 1e-4).astype(jnp.float32)
                    w_sum = jnp.sum(w_peak, axis=-1, keepdims=True)
                    peak_xy = jnp.where(w_sum > 1e-6, (w_peak @ grid16_xy) / (w_sum + 1e-8), pos)
                    if deterministic:
                        next_pos = jax.lax.stop_gradient(jnp.clip(peak_xy, -0.75, 0.75))
                        action = jax.lax.stop_gradient(next_pos - pos)
                        log_prob = jnp.zeros((B,), dtype=jnp.float32)
                    else:
                        k, k_eps = jax.random.split(k)
                        eps = jax.random.normal(k_eps, shape=mu.shape)
                        next_pos = jax.lax.stop_gradient(jnp.clip(peak_xy + 0.03 * eps, -0.75, 0.75))
                        action = jax.lax.stop_gradient(next_pos - pos)
                        log_prob = gaussian_log_prob(action, mu, log_std)
                    mu_out = mu
                else:
                    if deterministic:
                        action = mu
                        log_prob = jnp.zeros((B,), dtype=jnp.float32)
                    else:
                        k, k_eps = jax.random.split(k)
                        eps = jax.random.normal(k_eps, shape=mu.shape)
                        action = jax.lax.stop_gradient(mu + std[None, :] * eps)
                        log_prob = gaussian_log_prob(action, mu, log_std)
                    next_pos = jax.lax.stop_gradient(jnp.clip(pos + action, -0.75, 0.75))
                    mu_out = mu
            elif hp.action_mode == "tanh_abs":
                if deterministic:
                    squashed = jnp.tanh(mu)
                    next_pos = jax.lax.stop_gradient(0.70 * squashed)
                    log_prob = jnp.zeros((B,), dtype=jnp.float32)
                else:
                    k, k_eps = jax.random.split(k)
                    eps = jax.random.normal(k_eps, shape=mu.shape)
                    u_sg = jax.lax.stop_gradient(mu + std[None, :] * eps)
                    sq_sg = jnp.tanh(u_sg)
                    next_pos = 0.70 * sq_sg
                    log_prob = gaussian_log_prob(u_sg, mu, log_std) - jnp.sum(
                        jnp.log(1.0 - sq_sg ** 2 + 1e-5), axis=-1
                    )
                action = jax.lax.stop_gradient(next_pos - pos)
                mu_out = mu
            elif hp.action_mode == "grid64":
                eff_logits = mu - 5.0 * visited_now.reshape(B, -1)
                if deterministic:
                    idx = jnp.argmax(eff_logits, axis=-1)
                    log_prob = jnp.zeros((B,), dtype=jnp.float32)
                else:
                    k, k_eps = jax.random.split(k)
                    idx = jax.random.categorical(k_eps, eff_logits, axis=-1)
                    lp_all = jax.nn.log_softmax(eff_logits, axis=-1)
                    log_prob = jnp.take_along_axis(lp_all, idx[:, None], axis=-1).squeeze(-1)
                next_pos = jax.lax.stop_gradient(grid_xy_flat[idx])
                action = jax.lax.stop_gradient(next_pos - pos)
                mu_out = eff_logits
            else:
                raise ValueError(f"Unknown action_mode: {hp.action_mode!r}")

            base_out = (logits, mu_out, action, pos, log_prob, value, surprise)
            if return_traces:
                return (new_state, next_pos, visited_now, vis16_now, k), base_out + (x_tr, y_tr)
            return (new_state, next_pos, visited_now, vis16_now, k), base_out

        (state_T, pos_T, visited_end, _, _), scan_seq = jax.lax.scan(
            step_body, (state_start, pos_init, visited_init, vis16_init, k_scan), jnp.arange(n_saccades)
        )
        if return_traces:
            logits_seq, mu_seq, actions_seq, pos_seq, log_probs_seq, values_seq, surprise_seq, x_tr_seq, y_tr_seq = scan_seq
        else:
            logits_seq, mu_seq, actions_seq, pos_seq, log_probs_seq, values_seq, surprise_seq = scan_seq

        foot_T = jnp.exp(
            -12.0
            * (
                (gx[None, :, :, None] - pos_T[:, 0, None, None, None]) ** 2
                + (gy[None, :, :, None] - pos_T[:, 1, None, None, None]) ** 2
            )
        )
        visited_T = jax.lax.stop_gradient(jnp.maximum(visited_end, foot_T))
        patches_T = jax_extract_patches(images, pos_T, hp.patch_size)
        fin_res = jax_agent_step(
            params,
            state_T,
            images,
            patches_T,
            pos_T,
            task_ids,
            c_batch,
            lags,
            hp,
            visited_mask=visited_T,
            cue_scale=cue_search,
            lesion_mask=lesion_mask,
            return_traces=return_traces,
            lag_buckets=buckets,
            noise_key=k_fin_noise,
        )
        if return_traces:
            _, (logits_T, _, value_T, surprise_T), (x_tr_T, y_tr_T) = fin_res
        else:
            _, (logits_T, _, value_T, surprise_T) = fin_res

        logits_seq = jnp.transpose(logits_seq, (1, 0, 2))
        mu_seq = jnp.transpose(mu_seq, (1, 0, 2))
        actions_seq = jnp.transpose(actions_seq, (1, 0, 2))
        pos_seq = jnp.transpose(pos_seq, (1, 0, 2))
        log_probs_seq = jnp.transpose(log_probs_seq, (1, 0))
        values_seq = jnp.transpose(values_seq, (1, 0))
        surprise_seq = jnp.transpose(surprise_seq, (1, 0, 2, 3, 4))

        logits_all = jnp.concatenate([logits_seq, logits_T[:, None, :]], axis=1)
        pos_all = jnp.concatenate([pos_seq, pos_T[:, None, :]], axis=1)
        values_all = jnp.concatenate([values_seq, value_T[:, None]], axis=1)
        surprise_all = jnp.concatenate([surprise_seq, surprise_T[:, None, :, :, :]], axis=1)
        out = (logits_all, mu_seq, actions_seq, pos_all, log_probs_seq, values_all, surprise_all, kl_conn)
        if return_traces:
            x_tr_seq = jnp.transpose(x_tr_seq, (1, 0, 2, 3, 4))
            y_tr_seq = jnp.transpose(y_tr_seq, (1, 0, 2, 3, 4))
            x_all = jnp.concatenate([x_tr_seq, x_tr_T[:, None, :, :, :]], axis=1)
            y_all = jnp.concatenate([y_tr_seq, y_tr_T[:, None, :, :, :]], axis=1)
            return out + (x_all, y_all)
        return out

    return rollout_fn


def make_passive_rollout(
    hp: VisualSearchHyperparameters,
    deterministic_conn: bool = False,
    lag_buckets: Optional[Tuple[Any, Any]] = None,
    lesion_mask: Optional[Any] = None,
    return_traces: bool = False,
    return_saccades: bool = False,
):
    """Build Stage-1 forced-scanpath passive rollout over ``scanpaths (B, T+1, 2)``."""
    is_precue = getattr(hp, "cue_mode", "persistent") == "transient_precue"
    use_cort_noise = float(getattr(hp, "cortical_noise_std", 0.0)) > 0.0

    def passive_rollout_fn(
        params: VisualSearchParams,
        init_state: NetworkState,
        lags: Optional[Any],
        images: Any,
        task_ids: Any,
        scanpaths: Any,
        key: Optional[Any],
        prior_new_mean_override: Optional[Any] = None,
    ):
        import jax
        import jax.numpy as jnp

        buckets = (
            _precompute_lag_buckets(lags)
            if (lag_buckets is None and lags is not None)
            else lag_buckets
        )
        B = images.shape[0]
        if key is None:
            k_conn = None
            k_precue_noise = None
            k_scan_noise = jax.random.PRNGKey(0)
            k_fin_noise = None
        elif use_cort_noise:
            if is_precue:
                k_conn, k_precue_noise, k_scan_noise, k_fin_noise = jax.random.split(key, 4)
            else:
                k_conn, k_scan_noise, k_fin_noise = jax.random.split(key, 3)
                k_precue_noise = None
        else:
            k_conn = key
            k_precue_noise = None
            k_scan_noise = jax.random.PRNGKey(0)
            k_fin_noise = None

        c_batch, kl_conn = sample_connectome_jax(
            params,
            hp,
            k_conn,
            B,
            deterministic=deterministic_conn,
            prior_new_mean_override=prior_new_mean_override,
        )
        state_start = init_state
        if is_precue:
            blank_imgs = jnp.zeros_like(images)
            blank_patches = jnp.zeros(
                (B, hp.patch_size, hp.patch_size, images.shape[3]), dtype=jnp.float32
            )
            pos_zero = jnp.zeros((B, 2), dtype=jnp.float32)
            state_start, _ = jax_agent_step(
                params,
                init_state,
                blank_imgs,
                blank_patches,
                pos_zero,
                task_ids,
                c_batch,
                lags,
                hp,
                visited_mask=None,
                cue_scale=1.0,
                lesion_mask=lesion_mask,
                return_traces=False,
                lag_buckets=buckets,
                noise_key=k_precue_noise,
            )
        cue_search = 0.0 if is_precue else 1.0

        cell_w = images.shape[2] // hp.periph_grid
        coords_1d = (
            (jnp.arange(hp.periph_grid, dtype=jnp.float32) * cell_w + cell_w * 0.5 + 0.5)
            / float(images.shape[2])
        ) * 2.0 - 1.0
        gy, gx = jnp.meshgrid(coords_1d, coords_1d, indexing="ij")
        visited_init = jnp.zeros((B, hp.periph_grid, hp.periph_grid, 1), dtype=jnp.float32)

        def step_body(carry, step_in):
            state, visited, k_n = carry
            pos_t = step_in
            cur_foot = jnp.exp(
                -12.0
                * (
                    (gx[None, :, :, None] - pos_t[:, 0, None, None, None]) ** 2
                    + (gy[None, :, :, None] - pos_t[:, 1, None, None, None]) ** 2
                )
            )
            visited_now = jax.lax.stop_gradient(jnp.maximum(visited, cur_foot))
            patches = jax_extract_patches(images, pos_t, hp.patch_size)
            if use_cort_noise and key is not None:
                k_n_next, k_step_noise = jax.random.split(k_n)
            else:
                k_n_next = k_n
                k_step_noise = None
            step_res = jax_agent_step(
                params,
                state,
                images,
                patches,
                pos_t,
                task_ids,
                c_batch,
                lags,
                hp,
                visited_mask=visited_now,
                cue_scale=cue_search,
                lesion_mask=lesion_mask,
                return_traces=return_traces,
                lag_buckets=buckets,
                noise_key=k_step_noise,
            )
            if return_traces:
                new_state, (logits, sac_out, _, surprise), (x_tr, y_tr) = step_res
                if return_saccades:
                    return (new_state, visited_now, k_n_next), (logits, surprise, x_tr, y_tr, sac_out)
                return (new_state, visited_now, k_n_next), (logits, surprise, x_tr, y_tr)
            new_state, (logits, sac_out, _, _) = step_res
            if return_saccades:
                return (new_state, visited_now, k_n_next), (logits, sac_out)
            return (new_state, visited_now, k_n_next), logits

        scan_prefix = jnp.transpose(scanpaths[:, :-1, :], (1, 0, 2))
        (state_T, visited_end, _), scan_out = jax.lax.scan(
            step_body, (state_start, visited_init, k_scan_noise), scan_prefix
        )
        sac_seq = None
        if return_traces:
            if return_saccades:
                logits_seq, surprise_seq, x_tr_seq, y_tr_seq, sac_seq = scan_out
                sac_seq = jnp.transpose(sac_seq, (1, 0, 2))
            else:
                logits_seq, surprise_seq, x_tr_seq, y_tr_seq = scan_out
        else:
            if return_saccades:
                logits_seq, sac_seq = scan_out
                sac_seq = jnp.transpose(sac_seq, (1, 0, 2))
            else:
                logits_seq = scan_out

        pos_T = scanpaths[:, -1, :]
        foot_T = jnp.exp(
            -12.0
            * (
                (gx[None, :, :, None] - pos_T[:, 0, None, None, None]) ** 2
                + (gy[None, :, :, None] - pos_T[:, 1, None, None, None]) ** 2
            )
        )
        visited_T = jax.lax.stop_gradient(jnp.maximum(visited_end, foot_T))
        patches_T = jax_extract_patches(images, pos_T, hp.patch_size)
        fin_res = jax_agent_step(
            params,
            state_T,
            images,
            patches_T,
            pos_T,
            task_ids,
            c_batch,
            lags,
            hp,
            visited_mask=visited_T,
            cue_scale=cue_search,
            lesion_mask=lesion_mask,
            return_traces=return_traces,
            lag_buckets=buckets,
            noise_key=k_fin_noise,
        )
        if return_traces:
            _, (logits_T, _, _, surprise_T), (x_tr_T, y_tr_T) = fin_res
            logits_all = jnp.concatenate([jnp.transpose(logits_seq, (1, 0, 2)), logits_T[:, None, :]], axis=1)
            surprise_all = jnp.concatenate(
                [jnp.transpose(surprise_seq, (1, 0, 2, 3, 4)), surprise_T[:, None, :, :, :]], axis=1
            )
            x_all = jnp.concatenate(
                [jnp.transpose(x_tr_seq, (1, 0, 2, 3, 4)), x_tr_T[:, None, :, :, :]], axis=1
            )
            y_all = jnp.concatenate(
                [jnp.transpose(y_tr_seq, (1, 0, 2, 3, 4)), y_tr_T[:, None, :, :, :]], axis=1
            )
            if return_saccades:
                return logits_all, kl_conn, surprise_all, x_all, y_all, sac_seq
            return logits_all, kl_conn, surprise_all, x_all, y_all

        _, (logits_T, _, _, _) = fin_res
        logits_seq = jnp.transpose(logits_seq, (1, 0, 2))
        logits_all = jnp.concatenate([logits_seq, logits_T[:, None, :]], axis=1)
        if return_saccades:
            return logits_all, kl_conn, sac_seq
        return logits_all, kl_conn

    return passive_rollout_fn


def _readout_step_logits(
    params: VisualSearchParams, hp: VisualSearchHyperparameters, y_steps: Any
) -> Any:
    """Apply cortical TCI+PFCDL answer readout across micro-steps ``(B, K, N, D) -> (B, K, C)``."""
    anc = _get_bilateral_anchors(hp)
    use_jax = type(y_steps).__module__.startswith("jax")
    if use_jax:
        import jax.numpy as jnp

        def _nv(v):
            return (v - jnp.mean(v, axis=-1, keepdims=True)) / jnp.sqrt(jnp.var(v, axis=-1, keepdims=True) + 1e-5)

        if getattr(hp, "bilateral_mode", False):
            tci_act = jnp.concatenate([_nv(y_steps[:, :, anc["r_tci"], :]), _nv(y_steps[:, :, anc["l_tci"], :])], axis=-1)
            pfc_act = jnp.concatenate([_nv(y_steps[:, :, anc["r_pfc"], :]), _nv(y_steps[:, :, anc["l_pfc"], :])], axis=-1)
        else:
            tci_act = _nv(y_steps[:, :, anc["r_tci"], :])
            pfc_act = _nv(y_steps[:, :, anc["r_pfc"], :])
        ans_act = jnp.concatenate([tci_act, pfc_act], axis=-1)
        return ans_act @ params.head_answer_w + params.head_answer_b

    y_np = onp.asarray(y_steps, dtype=onp.float32)
    if getattr(hp, "bilateral_mode", False):
        tci_act = onp.concatenate(
            [_norm_vec_np(y_np[:, :, anc["r_tci"], :]), _norm_vec_np(y_np[:, :, anc["l_tci"], :])], axis=-1
        )
        pfc_act = onp.concatenate(
            [_norm_vec_np(y_np[:, :, anc["r_pfc"], :]), _norm_vec_np(y_np[:, :, anc["l_pfc"], :])], axis=-1
        )
    else:
        tci_act = _norm_vec_np(y_np[:, :, anc["r_tci"], :])
        pfc_act = _norm_vec_np(y_np[:, :, anc["r_pfc"], :])
    ans_act = onp.concatenate([tci_act, pfc_act], axis=-1)
    return ans_act @ onp.asarray(params.head_answer_w, dtype=onp.float32) + onp.asarray(params.head_answer_b, dtype=onp.float32)


def make_stream_rollout(
    hp: VisualSearchHyperparameters,
    post_blank_steps: int = 0,
    deterministic_conn: bool = False,
    lag_buckets: Optional[Tuple[Any, Any]] = None,
    lesion_mask: Optional[Any] = None,
    return_traces: bool = False,
    reset_each_trial: bool = False,
):
    """Build JIT-friendly continuous multi-trial foveal stream rollout over ``(B, L_seq, H, W, 3)``."""
    hp_post = (
        hp._replace(mhsa=hp.mhsa._replace(steps_per_token=post_blank_steps))
        if post_blank_steps > 0
        else None
    )

    def stream_rollout_fn(
        params: VisualSearchParams,
        init_state: NetworkState,
        lags: Optional[Any],
        images_seq: Any,
        task_ids_seq: Any,
        key: Optional[Any] = None,
        cue_scale: Any = 1.0,
        prior_new_mean_override: Optional[Any] = None,
        new_edge_scale_override: Optional[Any] = None,
    ):
        import jax
        import jax.numpy as jnp

        buckets = (
            _precompute_lag_buckets(lags)
            if (lag_buckets is None and lags is not None)
            else lag_buckets
        )
        B, L_seq = images_seq.shape[0], images_seq.shape[1]
        init_b = init_state if init_state.M.shape[0] == B else make_fresh_state(init_state, B)
        if key is None:
            k_conn = None
            k_trials = None
        else:
            k_conn, k_seq = jax.random.split(key, 2)
            k_trials = jax.random.split(k_seq, L_seq)

        c_batch, kl_conn = sample_connectome_jax(
            params,
            hp,
            k_conn,
            B,
            deterministic=deterministic_conn,
            prior_new_mean_override=prior_new_mean_override,
            new_edge_scale_override=new_edge_scale_override,
        )
        pos0 = jnp.zeros((B, 2), dtype=jnp.float32)
        visited_zero = jnp.zeros((B, hp.periph_grid, hp.periph_grid, 1), dtype=jnp.float32)
        if post_blank_steps > 0:
            blank_imgs = jnp.zeros_like(images_seq[:, 0])
            blank_patches = jnp.zeros(
                (B, hp.patch_size, hp.patch_size, images_seq.shape[-1]), dtype=jnp.float32
            )
        else:
            blank_imgs = None
            blank_patches = None

        tids_seq = (
            jnp.broadcast_to(task_ids_seq[:, None], (B, L_seq))
            if task_ids_seq.ndim == 1
            else task_ids_seq
        )

        def step_body(state, xs):
            if k_trials is not None:
                imgs_t, tids_t, k_step = xs
            else:
                imgs_t, tids_t = xs
                k_step = None
            state_in = init_b if reset_each_trial else state
            patches_t = jax_extract_patches(imgs_t, pos0, hp.patch_size)
            if k_step is not None and post_blank_steps > 0:
                k_stim, k_blank = jax.random.split(k_step, 2)
            else:
                k_stim, k_blank = k_step, None

            st1, (logits1, _, value1, surp1), (x1, y1) = jax_agent_step(
                params,
                state_in,
                imgs_t,
                patches_t,
                pos0,
                tids_t,
                c_batch,
                lags,
                hp,
                visited_mask=visited_zero,
                cue_scale=cue_scale,
                lesion_mask=lesion_mask,
                return_traces=True,
                lag_buckets=buckets,
                noise_key=k_stim,
            )
            if post_blank_steps > 0:
                st2, (logits2, _, value2, surp2), (x2, y2) = jax_agent_step(
                    params,
                    st1,
                    blank_imgs,
                    blank_patches,
                    pos0,
                    tids_t,
                    c_batch,
                    lags,
                    hp_post,
                    visited_mask=visited_zero,
                    cue_scale=cue_scale,
                    lesion_mask=lesion_mask,
                    return_traces=True,
                    lag_buckets=buckets,
                    noise_key=k_blank,
                )
                state_out = st2
                logits_t = logits2
                value_t = value2
                surp_t = jnp.concatenate([surp1, surp2], axis=1)
                x_t = jnp.concatenate([x1, x2], axis=1)
                y_t = jnp.concatenate([y1, y2], axis=1)
            else:
                state_out = st1
                logits_t = logits1
                value_t = value1
                surp_t = surp1
                x_t = x1
                y_t = y1

            step_logits_t = _readout_step_logits(params, hp, y_t)
            if return_traces:
                return state_out, (logits_t, step_logits_t, value_t, surp_t, x_t, y_t)
            return state_out, (logits_t, step_logits_t, value_t, surp_t)

        imgs_T = jnp.transpose(images_seq, (1, 0, 2, 3, 4))
        tids_T = jnp.transpose(tids_seq, (1, 0))
        scan_xs = (imgs_T, tids_T, k_trials) if k_trials is not None else (imgs_T, tids_T)
        _, seq_out = jax.lax.scan(step_body, init_b, scan_xs)

        if return_traces:
            logits_s, step_logits_s, values_s, surp_s, x_s, y_s = seq_out
            return (
                jnp.transpose(logits_s, (1, 0, 2)),
                jnp.transpose(step_logits_s, (1, 0, 2, 3)),
                jnp.transpose(values_s, (1, 0)),
                jnp.transpose(surp_s, (1, 0, 2, 3, 4)),
                kl_conn,
                jnp.transpose(x_s, (1, 0, 2, 3, 4)),
                jnp.transpose(y_s, (1, 0, 2, 3, 4)),
            )
        logits_s, step_logits_s, values_s, surp_s = seq_out
        return (
            jnp.transpose(logits_s, (1, 0, 2)),
            jnp.transpose(step_logits_s, (1, 0, 2, 3)),
            jnp.transpose(values_s, (1, 0)),
            jnp.transpose(surp_s, (1, 0, 2, 3, 4)),
            kl_conn,
        )

    return stream_rollout_fn


def photoreceptor_cls_loss(
    logits_all: Any,
    patches_next: Any,
    labels: Any,
    n_classes: int,
) -> Tuple[Any, Any]:
    """Compute zero-oracle photoreceptor-gated CE loss with ``0.02`` blind-logit penalty."""
    import jax
    import jax.numpy as jnp
    import optax

    patch_energy = jnp.mean(patches_next, axis=(2, 3, 4)).T
    ever_seen = jax.lax.stop_gradient(
        jnp.maximum.accumulate((patch_energy > 0.01).astype(jnp.float32), axis=1)
    )
    one_hot = jax.nn.one_hot(labels, n_classes)
    one_hot_seq = jnp.broadcast_to(one_hot[:, None, :], logits_all.shape)
    ce_post = optax.softmax_cross_entropy(logits=logits_all, labels=one_hot_seq)[:, 1:]
    end_boost = 2.35 if n_classes > 2 else 1.85
    mid_boost = 0.15 if n_classes > 2 else 0.45
    w_end = 0.15 + end_boost * ever_seen[:, -1:]
    if ce_post.shape[1] > 1:
        w_mid = 0.05 + mid_boost * ever_seen[:, :-1]
        w_post = jnp.concatenate([w_mid, w_end], axis=1)
    else:
        w_post = w_end
    blind_reg = (
        0.02 * jnp.mean(logits_all[:, 0, :] ** 2)
        + 0.02 * jnp.mean((1.0 - ever_seen[:, :, None]) * (logits_all[:, 1:, :] ** 2))
    )
    cls_loss = jnp.sum(ce_post * w_post) / (jnp.sum(w_post) + 1e-6) + blind_reg
    return cls_loss, ever_seen


def sample_uniform_babbling_scanpaths(
    key: Any, batch_size: int, n_steps: int = 8, bound: float = 0.68
) -> Any:
    """Sample zero-oracle uniform babbling scanpaths following blank center ``pos_0=(0,0)``."""
    import jax
    import jax.numpy as jnp

    pos0 = jnp.zeros((batch_size, 1, 2), dtype=jnp.float32)
    rand_pos = jax.random.uniform(
        key, (batch_size, n_steps, 2), minval=-bound, maxval=bound, dtype=jnp.float32
    )
    return jnp.concatenate([pos0, rand_pos], axis=1)


def make_passive_loss_fn(
    passive_rollout_fn, hp: VisualSearchHyperparameters, kl_beta: float = 1e-4
):
    """Build zero-oracle Stage-1 passive babbling loss function."""

    def passive_loss_fn(
        params: VisualSearchParams,
        init_state: NetworkState,
        lags: Optional[Any],
        images: Any,
        task_ids: Any,
        labels: Any,
        scanpaths: Any,
        key: Any,
        kl_scale: Any,
        prior_new_mean_override: Optional[Any] = None,
    ):
        import jax
        import jax.numpy as jnp

        if prior_new_mean_override is not None:
            logits_all, kl_conn = passive_rollout_fn(
                params, init_state, lags, images, task_ids, scanpaths, key, prior_new_mean_override
            )
        else:
            logits_all, kl_conn = passive_rollout_fn(
                params, init_state, lags, images, task_ids, scanpaths, key
            )
        patches_next = jax.vmap(lambda p_t: jax_extract_patches(images, p_t, hp.patch_size))(
            scanpaths[:, 1:].transpose(1, 0, 2)
        )
        cls_loss, ever_seen = photoreceptor_cls_loss(
            logits_all, patches_next, labels, hp.n_classes
        )
        loss = cls_loss + (kl_scale * kl_beta) * kl_conn
        aux = {
            "cls_loss": cls_loss,
            "acc_0": jnp.mean(jnp.argmax(logits_all[:, 0, :], axis=-1) == labels),
            "acc_T": jnp.mean(jnp.argmax(logits_all[:, -1, :], axis=-1) == labels),
            "seen_rate": jnp.mean(ever_seen[:, -1]),
            "kl_conn": kl_conn,
        }
        return loss, aux

    return passive_loss_fn


def make_loss_fn(rollout_fn, hp: VisualSearchHyperparameters, cfg: TrainConfig):
    """Build Stage-2 zero-oracle active RL + epistemic GAE + variational KL loss function."""

    def loss_fn(
        params: VisualSearchParams,
        init_state: NetworkState,
        lags: Optional[Any],
        images: Any,
        task_ids: Any,
        labels: Any,
        key: Any,
        kl_scale: Any,
        min_log_std: Optional[Any] = None,
        prior_new_mean_override: Optional[Any] = None,
    ):
        import jax
        import jax.numpy as jnp

        params_eff = (
            params._replace(saccade_log_std=jnp.maximum(params.saccade_log_std, min_log_std))
            if min_log_std is not None
            else params
        )
        if prior_new_mean_override is not None:
            rollout_res = rollout_fn(
                params_eff, init_state, lags, images, task_ids, key, prior_new_mean_override
            )
        else:
            rollout_res = rollout_fn(params_eff, init_state, lags, images, task_ids, key)
        (
            logits_all,
            mu_seq,
            actions_seq,
            pos_all,
            log_probs_seq,
            values_all,
            _surprise_all,
            kl_conn,
        ) = rollout_res[:8]

        patches_next = jax.vmap(
            lambda p_t: jax_extract_patches(images, p_t, hp.patch_size)
        )(pos_all[:, 1:].transpose(1, 0, 2))
        cls_loss, ever_seen = photoreceptor_cls_loss(
            logits_all, patches_next, labels, hp.n_classes
        )

        acc_0 = jnp.mean(jnp.argmax(logits_all[:, 0, :], axis=-1) == labels)
        final_correct = (jnp.argmax(logits_all[:, -1, :], axis=-1) == labels).astype(jnp.float32)
        acc_T = jnp.mean(final_correct)

        probs_all = jax.nn.softmax(logits_all, axis=-1)
        probs_true = jax.lax.stop_gradient(
            jnp.take_along_axis(probs_all, labels[:, None, None], axis=-1).squeeze(-1)
        )
        info_gain = probs_true[:, 1:] - probs_true[:, :-1]

        center_foveation = jax.lax.stop_gradient(
            jnp.clip(jnp.mean(patches_next[:, :, 6:18, 6:18, :], axis=(2, 3, 4)).T * 8.0, 0.0, 1.0)
        )
        diff_hist = jnp.max(
            jnp.abs(pos_all[:, 1:, None, :] - pos_all[:, None, :-1, :]), axis=-1
        )
        t_idx = jnp.arange(pos_all.shape[1] - 1)
        valid_prev = (t_idx[None, :] <= t_idx[:, None])[None, :, :]
        min_prev_dist = jnp.min(jnp.where(valid_prev, diff_hist, 10.0), axis=-1)
        novel_visit = jax.lax.stop_gradient((min_prev_dist > 0.16).astype(jnp.float32))
        foveal_salience = center_foveation * novel_visit

        step_cost = jnp.sum(actions_seq ** 2, axis=-1)
        term_signal = (2.0 * probs_true[:, -1] - 1.0) + 0.35 * (2.0 * final_correct - 1.0) * ever_seen[:, -1]

        rewards = (
            cfg.info_reward * info_gain
            + cfg.foveate_reward * foveal_salience
            - cfg.step_cost * step_cost
        )
        rewards = rewards.at[:, -1].add(cfg.term_reward * term_signal)

        values_sg = jax.lax.stop_gradient(values_all[:, :-1])
        bootstrap_sg = jax.lax.stop_gradient(values_all[:, -1])
        advantages, v_targets = calculate_gae(
            rewards, values_sg, bootstrap_sg, gamma=cfg.gamma, lam=cfg.gae_lam
        )
        norm_adv = (advantages - jnp.mean(advantages)) / (jnp.std(advantages) + 1e-8)

        policy_loss = -jnp.mean(log_probs_seq * jax.lax.stop_gradient(norm_adv))
        value_loss = 0.5 * jnp.mean((values_all[:, :-1] - jax.lax.stop_gradient(v_targets)) ** 2)

        if hp.action_mode == "grid64":
            probs_pi = jax.nn.softmax(mu_seq, axis=-1)
            log_probs_pi = jax.nn.log_softmax(mu_seq, axis=-1)
            entropy = -jnp.mean(jnp.sum(probs_pi * log_probs_pi, axis=-1))
        else:
            log_std_clipped = jnp.clip(params_eff.saccade_log_std, -2.2, -0.5)
            entropy = jnp.sum(log_std_clipped + 0.5 * (1.0 + jnp.log(2.0 * jnp.pi)))

        kl_loss = (kl_scale * cfg.kl_beta) * kl_conn
        total_loss = (
            cls_loss
            + cfg.pol_coef * policy_loss
            + cfg.val_coef * value_loss
            - cfg.ent_coef * entropy
            + kl_loss
        )
        aux = {
            "loss": total_loss,
            "cls_loss": cls_loss,
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "kl_conn": kl_conn,
            "acc_0": acc_0,
            "acc_T": acc_T,
            "seen_rate": jnp.mean(ever_seen[:, -1]),
            "mean_reward": jnp.mean(jnp.sum(rewards, axis=-1)),
        }
        return total_loss, aux

    return loss_fn


def _parse_curriculum(curriculum_str: str, fallback_n: int) -> List[int]:
    if not curriculum_str:
        return [fallback_n]
    return [int(x.strip()) for x in curriculum_str.split(",") if x.strip()]


def train_visual_search(
    *,
    train_steps: int = 4200,
    passive_warmup_steps: int = 1200,
    batch_size: int = 64,
    n_saccades: int = 6,
    n_objects: int = 4,
    curriculum: str = "1,2,2,4,4,4",
    search_mode: str = "feature",
    lr: float = 6e-4,
    kl_beta: float = 1e-4,
    info_reward: float = 2.0,
    foveate_reward: float = 0.0,
    term_reward: float = 1.5,
    step_cost: float = 0.02,
    ent_coef: float = 0.005,
    coupling_g: float = 0.7,
    allow_new_pos_edges: bool = True,
    steps_per_token: int = 10,
    action_mode: str = "delta",
    use_topdown_gain: bool = False,
    freeze_kv: bool = True,
    use_periph_radial: bool = False,
    timescale_mode: str = "uniform",
    cue_mode: str = "persistent",
    n_classes: Optional[int] = None,
    bilateral_mode: bool = False,
    symmetric_motor: bool = False,
    atlas_mode: str = "cocomac",
    ior_suppression: float = 0.0,
    cortical_noise_std: float = 0.0,
    target_present_prob: float = 1.0,
    seed: int = 42,
    checkpoint: Optional[str] = None,
    log_every: int = 100,
    out_dir: Optional[str] = None,
    save_artifacts: bool = True,
    verbose: bool = False,
    engine: str = "jax",
    cpp_backend_name: str = "auto",
    n_threads: int = 0,
) -> Tuple[VisualSearchParams, VisualSearchHyperparameters, Any, Dict[str, List[Dict[str, float]]]]:
    """Run two-stage zero-oracle passive + active RL training using JAX or standalone C++ (cpu-openmp/vulkan/metal)."""
    raw_atlas = str(atlas_mode)
    if raw_atlas not in ("cocomac", "cocomac76", "schaefer100"):
        raise ValueError(f"Unknown atlas_mode: {raw_atlas!r} (expected 'cocomac', 'cocomac76', or 'schaefer100')")
    eff_n_classes = int(n_classes) if n_classes is not None else (3 if float(target_present_prob) < 1.0 else 2)
    eff_bilat = bool(bilateral_mode) or (raw_atlas in ("cocomac76", "schaefer100"))
    eff_atlas_arg = "cocomac" if raw_atlas == "cocomac76" else raw_atlas
    if engine in ("cpp", "cpu-openmp", "vulkan", "metal"):
        from tvb.simulator.backend.cpp.train_backend import train_visual_search_cpp

        bk = str(cpp_backend_name) if engine == "cpp" else str(engine)
        return train_visual_search_cpp(
            train_steps=train_steps,
            passive_warmup_steps=passive_warmup_steps,
            batch_size=batch_size,
            n_saccades=n_saccades,
            n_objects=n_objects,
            curriculum=curriculum,
            search_mode=search_mode,
            lr=lr,
            kl_beta=kl_beta,
            info_reward=info_reward,
            foveate_reward=foveate_reward,
            term_reward=term_reward,
            step_cost=step_cost,
            ent_coef=ent_coef,
            coupling_g=coupling_g,
            allow_new_pos_edges=allow_new_pos_edges,
            steps_per_token=steps_per_token,
            action_mode=action_mode,
            use_topdown_gain=use_topdown_gain,
            freeze_kv=freeze_kv,
            use_periph_radial=use_periph_radial,
            timescale_mode=timescale_mode,
            cue_mode=cue_mode,
            n_classes=eff_n_classes,
            bilateral_mode=eff_bilat,
            symmetric_motor=bool(symmetric_motor),
            atlas_mode=eff_atlas_arg,
            ior_suppression=float(ior_suppression),
            cortical_noise_std=float(cortical_noise_std),
            target_present_prob=float(target_present_prob),
            seed=seed,
            checkpoint=checkpoint,
            log_every=log_every,
            out_dir=out_dir,
            save_artifacts=save_artifacts,
            verbose=verbose,
            cpp_backend_name=bk,
            n_threads=int(n_threads),
        )
    if engine != "jax":
        raise ValueError(
            f"Unknown engine: {engine!r} (expected 'jax', 'cpp', 'cpu-openmp', 'vulkan', or 'metal')"
        )

    import jax
    import jax.numpy as jnp
    import optax

    if verbose:
        print(f"JAX backend: {jax.default_backend()}, devices: {jax.devices()}", flush=True)

    key = jax.random.PRNGKey(int(seed))
    key, k_init = jax.random.split(key)

    eff_tpp = float(target_present_prob)
    if checkpoint is not None:
        params, hp, lags, ckpt_extra = load_checkpoint(checkpoint, as_jax=True)
        eff_n_classes = int(hp.n_classes)
        eff_bilat = bool(getattr(hp, "bilateral_mode", False))
        eff_atlas = str(getattr(hp, "atlas_mode", "schaefer100" if int(hp.mhsa.n_regions) == 100 else eff_atlas_arg))
        if eff_atlas == "cocomac76":
            eff_atlas = "cocomac"
        saved_tpp = None
        if isinstance(ckpt_extra, dict) and isinstance(ckpt_extra.get("args"), dict):
            saved_tpp = ckpt_extra["args"].get("target_present_prob")
        if saved_tpp is not None and eff_tpp == 1.0:
            eff_tpp = float(saved_tpp)
        elif eff_n_classes >= 3 and eff_tpp >= 1.0:
            eff_tpp = 0.8
    else:
        eff_atlas = eff_atlas_arg

    if eff_atlas == "schaefer100":
        c_anat_np, lengths_np, region_names, _ = load_schaefer100_connectome_np()
        eff_n_regions = 100
    else:
        eff_n_regions = int(hp.mhsa.n_regions) if checkpoint is not None else (76 if eff_bilat else 38)
        if eff_n_regions in (38, 76):
            c_anat_np, lengths_np, region_names = load_right_connectome(eff_n_regions)
        else:
            c_anat_np = np.asarray(params.core.C, dtype=np.float32)
            lengths_np = np.full((eff_n_regions, eff_n_regions), 10.0, dtype=np.float32)
            region_names = [f"ROI_{i:03d}" for i in range(eff_n_regions)]
    c_anat = jnp.asarray(c_anat_np, dtype=jnp.float32)
    lengths = jnp.asarray(lengths_np, dtype=jnp.float32)

    if checkpoint is not None:
        _, state_proto, def_lags = init_visual_search(hp, k_init, c_anat, lengths)
        if lags is None:
            lags = def_lags
    else:
        hp = default_visual_search_hp(
            n_regions=eff_n_regions,
            n_classes=eff_n_classes,
            coupling_g=coupling_g,
            allow_new_pos_edges=bool(allow_new_pos_edges),
            steps_per_token=steps_per_token,
            action_mode=action_mode,
            use_topdown_gain=bool(use_topdown_gain),
            freeze_kv=bool(freeze_kv),
            use_periph_radial=bool(use_periph_radial),
            timescale_mode=timescale_mode,
            cue_mode=cue_mode,
            bilateral_mode=eff_bilat,
            symmetric_motor=bool(symmetric_motor),
            atlas_mode=eff_atlas,
            ior_suppression=float(ior_suppression),
            cortical_noise_std=float(cortical_noise_std),
        )
        params, state_proto, lags = init_visual_search(hp, k_init, c_anat, lengths)

    lag_buckets = _precompute_lag_buckets(lags)
    init_state = make_fresh_state(state_proto, int(batch_size))
    cfg = TrainConfig(
        info_reward=info_reward,
        foveate_reward=foveate_reward,
        term_reward=term_reward,
        step_cost=step_cost,
        ent_coef=ent_coef,
        kl_beta=kl_beta,
    )
    stages = _parse_curriculum(curriculum, n_objects)
    generators = {
        n: make_batch_generator(
            n_objects=n, search_mode=search_mode, target_present_prob=eff_tpp
        )
        for n in set(stages)
    }

    passive_history: List[Dict[str, float]] = []
    if passive_warmup_steps > 0 and checkpoint is None:
        passive_rollout = make_passive_rollout(hp, deterministic_conn=False, lag_buckets=lag_buckets)
        passive_loss_fn = make_passive_loss_fn(passive_rollout, hp, kl_beta=kl_beta)
        p_sched = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=8e-4,
            warmup_steps=min(150, max(1, passive_warmup_steps // 10)),
            decay_steps=max(passive_warmup_steps, 2),
            end_value=8e-5,
        )
        p_opt = make_optimizer(params, p_sched, hp=hp)
        p_ost = p_opt.init(params)
        p_gen = generators[max(stages)]

        @jax.jit
        def passive_step(p, ost, imgs, tids, lbls, scans, step_key, kl_s):
            (l, aux), g = jax.value_and_grad(passive_loss_fn, has_aux=True)(
                p, init_state, lags, imgs, tids, lbls, scans, step_key, kl_s
            )
            u, ost = p_opt.update(g, ost, p)
            return optax.apply_updates(p, u), ost, l, aux

        if verbose:
            print(
                f"Stage 1 — Zero-Oracle Passive Babbling ({search_mode}, N={max(stages)}): "
                f"steps={passive_warmup_steps}, T=8 uniform scanpaths",
                flush=True,
            )

        for p_step in range(int(passive_warmup_steps)):
            key, k_d, k_s, k_c = jax.random.split(key, 4)
            batch = p_gen(k_d, int(batch_size))
            scans = sample_uniform_babbling_scanpaths(k_s, int(batch_size), n_steps=8, bound=0.68)
            kl_s = jnp.array(min(1.0, float(p_step + 1) / 300.0), dtype=jnp.float32)
            params, p_ost, _, p_aux = passive_step(
                params, p_ost, batch.images, batch.task_ids, batch.labels, scans, k_c, kl_s
            )
            if log_every > 0 and (p_step % log_every == 0 or p_step == passive_warmup_steps - 1):
                rec = {
                    "step": float(p_step),
                    "cls_loss": float(p_aux["cls_loss"]),
                    "acc_0": float(p_aux["acc_0"]),
                    "acc_T": float(p_aux["acc_T"]),
                    "seen_rate": float(p_aux["seen_rate"]),
                }
                passive_history.append(rec)
                if verbose:
                    print(
                        f"  Warmup {p_step:04d} [N={max(stages)}]: "
                        f"Cls={rec['cls_loss']:.4f} Acc0={rec['acc_0']:.3f} "
                        f"AccT={rec['acc_T']:.3f} Seen={rec['seen_rate']:.3f}",
                        flush=True,
                    )

    active_history: List[Dict[str, float]] = []
    if train_steps > 0:
        # Fresh Stage-2 Adam reset matching vbjax protocol
        schedule = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=lr,
            warmup_steps=min(200, max(1, train_steps // 10)),
            decay_steps=max(train_steps, 2),
            end_value=lr * 0.1,
        )
        optimizer = make_optimizer(params, schedule, hp=hp)
        opt_state = optimizer.init(params)
        rollout_fn = make_rollout(hp, n_saccades=n_saccades, deterministic=False, lag_buckets=lag_buckets)
        loss_fn = make_loss_fn(rollout_fn, hp, cfg)

        @jax.jit
        def train_step(p, ost, imgs, tids, lbls, step_key, kl_s, min_lstd):
            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(
                p, init_state, lags, imgs, tids, lbls, step_key, kl_s, min_lstd
            )
            updates, ost = optimizer.update(grads, ost, p)
            return optax.apply_updates(p, updates), ost, loss, aux

        steps_per_stage = max(1, int(train_steps) // len(stages))
        if verbose:
            print(
                f"Stage 2 — Active RL ({search_mode}): steps={train_steps}, "
                f"batch={batch_size}, saccades={n_saccades}, curriculum={stages} ({steps_per_stage}/stage)",
                flush=True,
            )
        for step in range(int(train_steps)):
            curr_n = stages[min(step // steps_per_stage, len(stages) - 1)]
            key, k_data, k_rl = jax.random.split(key, 3)
            batch = generators[curr_n](k_data, int(batch_size))
            kl_scale = jnp.array(min(1.0, float(step + 1) / 300.0), dtype=jnp.float32)
            progress = float(step) / max(1, int(train_steps) - 1)
            min_std_val = max(0.14, 0.40 * (1.0 - 0.65 * progress))
            min_log_std = jnp.array(onp.log(min_std_val), dtype=jnp.float32)
            params, opt_state, _, aux = train_step(
                params, opt_state, batch.images, batch.task_ids, batch.labels, k_rl, kl_scale, min_log_std
            )
            if log_every > 0 and (step % log_every == 0 or step == train_steps - 1):
                rec = {
                    "step": float(step),
                    "n_objects": float(curr_n),
                    "loss": float(aux["loss"]),
                    "cls_loss": float(aux["cls_loss"]),
                    "policy_loss": float(aux["policy_loss"]),
                    "value_loss": float(aux["value_loss"]),
                    "acc_0": float(aux["acc_0"]),
                    "acc_T": float(aux["acc_T"]),
                    "seen_rate": float(aux["seen_rate"]),
                    "mean_reward": float(aux["mean_reward"]),
                    "kl_conn": float(aux["kl_conn"]),
                }
                active_history.append(rec)
                if verbose:
                    print(
                        f"  Step {step:04d} [N={curr_n}]: "
                        f"Loss={rec['loss']:.4f} Cls={rec['cls_loss']:.4f} "
                        f"Pol={rec['policy_loss']:.4f} Val={rec['value_loss']:.4f} "
                        f"KL={rec['kl_conn']:.1f} | Acc0={rec['acc_0']:.3f} "
                        f"AccT={rec['acc_T']:.3f} Seen={rec['seen_rate']:.3f} "
                        f"Rew={rec['mean_reward']:.3f}",
                        flush=True,
                    )

    history = {"passive": passive_history, "active": active_history}
    if out_dir is not None and save_artifacts:
        os.makedirs(out_dir, exist_ok=True)
        train_args = {
            "train_steps": int(train_steps),
            "passive_warmup_steps": int(passive_warmup_steps),
            "batch_size": int(batch_size),
            "n_saccades": int(n_saccades),
            "n_objects": int(n_objects),
            "curriculum": curriculum,
            "search_mode": search_mode,
            "lr": float(lr),
            "kl_beta": float(kl_beta),
            "info_reward": float(info_reward),
            "foveate_reward": float(foveate_reward),
            "term_reward": float(term_reward),
            "step_cost": float(step_cost),
            "ent_coef": float(ent_coef),
            "coupling_g": float(coupling_g),
            "allow_new_pos_edges": bool(allow_new_pos_edges),
            "steps_per_token": int(steps_per_token),
            "action_mode": action_mode,
            "use_topdown_gain": bool(use_topdown_gain),
            "freeze_kv": bool(freeze_kv),
            "use_periph_radial": bool(use_periph_radial),
            "timescale_mode": timescale_mode,
            "cue_mode": cue_mode,
            "n_classes": eff_n_classes,
            "bilateral_mode": eff_bilat,
            "symmetric_motor": bool(symmetric_motor),
            "atlas_mode": eff_atlas,
            "ior_suppression": float(ior_suppression),
            "cortical_noise_std": float(cortical_noise_std),
            "target_present_prob": eff_tpp,
            "seed": int(seed),
        }
        ckpt_path = os.path.join(out_dir, "checkpoint.pkl")
        save_checkpoint(
            ckpt_path,
            params,
            hp,
            lags,
            extra={"args": train_args, "history": history},
        )
        with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        post_summary = summarize_connectome_posterior(params, hp, region_names, top_k=10)
        with open(os.path.join(out_dir, "connectome_posterior.json"), "w", encoding="utf-8") as f:
            json.dump(post_summary, f, indent=2)
        if verbose:
            print(
                f"Saved checkpoint to {ckpt_path} | "
                f"mean_anat_snr={post_summary['mean_anat_snr']:.3f}, "
                f"max_anat_snr={post_summary['max_anat_snr']:.3f}, "
                f"max_new_snr={post_summary['max_new_snr']:.3f}",
                flush=True,
            )
    return params, hp, lags, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage CT-MHSA Visual Search Trainer")
    parser.add_argument("--train-steps", type=int, default=3000)
    parser.add_argument("--passive-warmup-steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-saccades", type=int, default=6)
    parser.add_argument("--n-objects", type=int, default=4)
    parser.add_argument("--curriculum", type=str, default="2,4,4")
    parser.add_argument("--search-mode", type=str, default="feature", choices=["feature", "conjunction"])
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--kl-beta", type=float, default=1e-4)
    parser.add_argument("--info-reward", type=float, default=2.0)
    parser.add_argument("--foveate-reward", type=float, default=0.0)
    parser.add_argument("--term-reward", type=float, default=1.5)
    parser.add_argument("--step-cost", type=float, default=0.02)
    parser.add_argument("--ent-coef", type=float, default=0.005)
    parser.add_argument("--coupling-g", type=float, default=0.7)
    parser.add_argument("--allow-new-pos-edges", type=int, default=1)
    parser.add_argument("--steps-per-token", type=int, default=10)
    parser.add_argument("--action-mode", type=str, default="delta", choices=["delta", "tanh_abs", "grid64"])
    parser.add_argument("--use-topdown-gain", type=int, default=0)
    parser.add_argument("--freeze-kv", type=int, default=1)
    parser.add_argument("--use-periph-radial", type=int, default=0)
    parser.add_argument("--timescale-mode", type=str, default="uniform", choices=["uniform", "hierarchical"])
    parser.add_argument("--cue-mode", type=str, default="persistent", choices=["persistent", "transient_precue"])
    parser.add_argument("--n-classes", type=int, default=None)
    parser.add_argument("--bilateral-mode", type=int, default=0)
    parser.add_argument("--symmetric-motor", type=int, default=0)
    parser.add_argument("--atlas-mode", type=str, default="cocomac", choices=["cocomac", "cocomac76", "schaefer100"])
    parser.add_argument("--ior-suppression", type=float, default=0.0)
    parser.add_argument("--cortical-noise-std", type=float, default=0.0)
    parser.add_argument("--target-present-prob", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--out", type=str, default="runs/vsearch")
    parser.add_argument(
        "--engine",
        type=str,
        default="jax",
        choices=["jax", "cpp", "cpu-openmp", "vulkan", "metal"],
    )
    parser.add_argument("--cpp-backend", type=str, default="auto")
    parser.add_argument("--n-threads", type=int, default=0)
    args = parser.parse_args()
    train_visual_search(
        train_steps=args.train_steps,
        passive_warmup_steps=args.passive_warmup_steps,
        batch_size=args.batch_size,
        n_saccades=args.n_saccades,
        n_objects=args.n_objects,
        curriculum=args.curriculum,
        search_mode=args.search_mode,
        lr=args.lr,
        kl_beta=args.kl_beta,
        info_reward=args.info_reward,
        foveate_reward=args.foveate_reward,
        term_reward=args.term_reward,
        step_cost=args.step_cost,
        ent_coef=args.ent_coef,
        coupling_g=args.coupling_g,
        allow_new_pos_edges=bool(args.allow_new_pos_edges),
        steps_per_token=args.steps_per_token,
        action_mode=args.action_mode,
        use_topdown_gain=bool(args.use_topdown_gain),
        freeze_kv=bool(args.freeze_kv),
        use_periph_radial=bool(args.use_periph_radial),
        timescale_mode=args.timescale_mode,
        cue_mode=args.cue_mode,
        n_classes=args.n_classes,
        bilateral_mode=bool(args.bilateral_mode),
        symmetric_motor=bool(args.symmetric_motor),
        atlas_mode=args.atlas_mode,
        ior_suppression=args.ior_suppression,
        cortical_noise_std=args.cortical_noise_std,
        target_present_prob=args.target_present_prob,
        seed=args.seed,
        checkpoint=args.checkpoint,
        log_every=args.log_every,
        out_dir=args.out,
        verbose=True,
        engine=args.engine,
        cpp_backend_name=args.cpp_backend,
        n_threads=args.n_threads,
    )


if __name__ == "__main__":
    main()
