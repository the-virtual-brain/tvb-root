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
):
    """Build JIT-friendly active rollout function over ``n_saccades`` + final fixation."""
    det_conn = deterministic if deterministic_conn is None else deterministic_conn
    is_precue = getattr(hp, "cue_mode", "persistent") == "transient_precue"

    def rollout_fn(
        params: VisualSearchParams,
        init_state: NetworkState,
        lags: Optional[Any],
        images: Any,
        task_ids: Any,
        key: Optional[Any],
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
            k_scan = jax.random.PRNGKey(0)
        else:
            k_conn, k_scan = jax.random.split(key, 2)

        c_batch, kl_conn = sample_connectome_jax(
            params, hp, k_conn, B, deterministic=det_conn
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
                lag_buckets=buckets,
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
        log_std = jnp.clip(params.saccade_log_std, -2.2, -0.5)
        std = jnp.exp(log_std)

        def step_body(carry, _step_idx):
            state, pos, visited, k = carry
            cur_foot = jnp.exp(
                -12.0
                * (
                    (gx[None, :, :, None] - pos[:, 0, None, None, None]) ** 2
                    + (gy[None, :, :, None] - pos[:, 1, None, None, None]) ** 2
                )
            )
            visited_now = jax.lax.stop_gradient(jnp.maximum(visited, cur_foot))
            patches = jax_extract_patches(images, pos, hp.patch_size)
            new_state, (logits, mu, value, surprise) = jax_agent_step(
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
                lag_buckets=buckets,
            )

            if hp.action_mode == "delta":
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

            return (new_state, next_pos, visited_now, k), (
                logits, mu_out, action, pos, log_prob, value, surprise
            )

        (state_T, pos_T, visited_end, _), scan_out = jax.lax.scan(
            step_body, (state_start, pos_init, visited_init, k_scan), jnp.arange(n_saccades)
        )
        logits_seq, mu_seq, actions_seq, pos_seq, log_probs_seq, values_seq, surprise_seq = scan_out

        foot_T = jnp.exp(
            -12.0
            * (
                (gx[None, :, :, None] - pos_T[:, 0, None, None, None]) ** 2
                + (gy[None, :, :, None] - pos_T[:, 1, None, None, None]) ** 2
            )
        )
        visited_T = jax.lax.stop_gradient(jnp.maximum(visited_end, foot_T))
        patches_T = jax_extract_patches(images, pos_T, hp.patch_size)
        _, (logits_T, _, value_T, surprise_T) = jax_agent_step(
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
            lag_buckets=buckets,
        )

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
        return logits_all, mu_seq, actions_seq, pos_all, log_probs_seq, values_all, surprise_all, kl_conn

    return rollout_fn


def make_passive_rollout(
    hp: VisualSearchHyperparameters,
    deterministic_conn: bool = False,
    lag_buckets: Optional[Tuple[Any, Any]] = None,
):
    """Build Stage-1 forced-scanpath passive rollout over ``scanpaths (B, T+1, 2)``."""
    is_precue = getattr(hp, "cue_mode", "persistent") == "transient_precue"

    def passive_rollout_fn(
        params: VisualSearchParams,
        init_state: NetworkState,
        lags: Optional[Any],
        images: Any,
        task_ids: Any,
        scanpaths: Any,
        key: Optional[Any],
    ):
        import jax
        import jax.numpy as jnp

        buckets = (
            _precompute_lag_buckets(lags)
            if (lag_buckets is None and lags is not None)
            else lag_buckets
        )
        B = images.shape[0]
        c_batch, kl_conn = sample_connectome_jax(
            params, hp, key, B, deterministic=deterministic_conn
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
                lag_buckets=buckets,
            )
        cue_search = 0.0 if is_precue else 1.0

        cell_w = images.shape[2] // hp.periph_grid
        coords_1d = (
            (jnp.arange(hp.periph_grid, dtype=jnp.float32) * cell_w + cell_w * 0.5 + 0.5)
            / float(images.shape[2])
        ) * 2.0 - 1.0
        gy, gx = jnp.meshgrid(coords_1d, coords_1d, indexing="ij")
        visited_init = jnp.zeros((B, hp.periph_grid, hp.periph_grid, 1), dtype=jnp.float32)

        def step_body(carry, pos_t):
            state, visited = carry
            cur_foot = jnp.exp(
                -12.0
                * (
                    (gx[None, :, :, None] - pos_t[:, 0, None, None, None]) ** 2
                    + (gy[None, :, :, None] - pos_t[:, 1, None, None, None]) ** 2
                )
            )
            visited_now = jax.lax.stop_gradient(jnp.maximum(visited, cur_foot))
            patches = jax_extract_patches(images, pos_t, hp.patch_size)
            new_state, (logits, _, _, _) = jax_agent_step(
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
                lag_buckets=buckets,
            )
            return (new_state, visited_now), logits

        scan_prefix = jnp.transpose(scanpaths[:, :-1, :], (1, 0, 2))
        (state_T, visited_end), logits_seq = jax.lax.scan(
            step_body, (state_start, visited_init), scan_prefix
        )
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
        _, (logits_T, _, _, _) = jax_agent_step(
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
            lag_buckets=buckets,
        )
        logits_seq = jnp.transpose(logits_seq, (1, 0, 2))
        logits_all = jnp.concatenate([logits_seq, logits_T[:, None, :]], axis=1)
        return logits_all, kl_conn

    return passive_rollout_fn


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
    ):
        import jax
        import jax.numpy as jnp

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
    ):
        import jax
        import jax.numpy as jnp

        params_eff = (
            params._replace(saccade_log_std=jnp.maximum(params.saccade_log_std, min_log_std))
            if min_log_std is not None
            else params
        )
        (
            logits_all,
            mu_seq,
            actions_seq,
            pos_all,
            log_probs_seq,
            values_all,
            _surprise_all,
            kl_conn,
        ) = rollout_fn(params_eff, init_state, lags, images, task_ids, key)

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

    c_anat_np, lengths_np, region_names = load_right_connectome(38)
    c_anat = jnp.asarray(c_anat_np, dtype=jnp.float32)
    lengths = jnp.asarray(lengths_np, dtype=jnp.float32)
    key = jax.random.PRNGKey(int(seed))
    key, k_init = jax.random.split(key)

    if checkpoint is not None:
        params, hp, lags, _ = load_checkpoint(checkpoint, as_jax=True)
        _, state_proto, _ = init_visual_search(hp, k_init, c_anat, lengths)
    else:
        hp = default_visual_search_hp(
            coupling_g=coupling_g,
            allow_new_pos_edges=bool(allow_new_pos_edges),
            steps_per_token=steps_per_token,
            action_mode=action_mode,
            use_topdown_gain=bool(use_topdown_gain),
            freeze_kv=bool(freeze_kv),
            use_periph_radial=bool(use_periph_radial),
            timescale_mode=timescale_mode,
            cue_mode=cue_mode,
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
    generators = {n: make_batch_generator(n_objects=n, search_mode=search_mode) for n in set(stages)}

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
        with open(os.path.join(out_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
        post_summary = summarize_connectome_posterior(params, hp, region_names, top_k=10)
        with open(os.path.join(out_dir, "connectome_posterior.json"), "w") as f:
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
