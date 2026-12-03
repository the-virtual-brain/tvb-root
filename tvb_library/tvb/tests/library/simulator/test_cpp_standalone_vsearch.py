# -*- coding: utf-8 -*-
"""Parity and end-to-end verification tests for standalone ``_cpp_train`` Visual Search trainer."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from tvb.simulator.backend.cpp import train_backend


pytestmark = pytest.mark.skipif(
    not train_backend.is_available(),
    reason="_cpp_train extension not built in this environment",
)


def _available_backends() -> list[str]:
    devs = train_backend.list_devices()
    if not any(d["backend"] == "vulkan" for d in devs):
        lvp_icd = "/usr/share/vulkan/icd.d/lvp_icd.json"
        if os.path.isfile(lvp_icd) and not os.environ.get("VK_ICD_FILENAMES"):
            os.environ["VK_ICD_FILENAMES"] = lvp_icd
            devs = train_backend.list_devices()
    out = ["cpu-openmp"]
    if any(d["backend"] == "vulkan" for d in devs):
        out.append("vulkan")
    return out


TEST_BACKENDS = _available_backends()


def _flatten_trainable_grads(grads_tree, mask_tree) -> np.ndarray:
    import jax

    g_leaves = jax.tree_util.tree_leaves(grads_tree)
    m_leaves = jax.tree_util.tree_leaves(mask_tree)
    parts = [
        np.asarray(g, dtype=np.float64).ravel()
        for g, m in zip(g_leaves, m_leaves)
        if bool(m)
    ]
    return np.concatenate(parts)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-18))


def _make_vsearch_case(
    *,
    n_regions: int = 38,
    bilateral_mode: bool = False,
    action_mode: str = "delta",
    freeze_kv: bool = True,
    use_topdown_gain: bool = False,
    use_periph_radial: bool = False,
    cue_mode: str = "persistent",
    act: str = "relu",
    use_ln: bool = False,
    per_region_weights: bool = True,
    steps_per_token: int = 3,
):
    from tvb.simulator.active.vsearch.agent import (
        default_visual_search_hp,
        load_right_connectome,
    )

    c_anat, lengths, _ = load_right_connectome(n_regions)
    hp = default_visual_search_hp(
        n_regions=n_regions,
        bilateral_mode=bilateral_mode,
        n_heads=2,
        d_k=32,
        d_v=32,
        d_model=64,
        act=act,
        use_ln=use_ln,
        per_region_weights=per_region_weights,
        steps_per_token=steps_per_token,
        freeze_kv=freeze_kv,
        freeze_conn=False,
        allow_new_pos_edges=True,
        use_topdown_gain=use_topdown_gain,
        use_periph_radial=use_periph_radial,
        cue_mode=cue_mode,
        action_mode=action_mode,
    )
    params, state_proto, lags = train_backend.init_visual_search_np(
        hp, seed=17, connectome_weights=c_anat, connectome_lengths=lengths
    )
    return params, hp, state_proto, lags


@pytest.mark.parametrize("backend", TEST_BACKENDS)
def test_passive_rollout_parity_jax_and_cpp_session(backend: str) -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from tvb.simulator.active.vsearch.agent import (
        VisualSearchCppSession,
        make_fresh_state,
    )
    from tvb.simulator.active.vsearch.data import generate_batch_np
    from tvb.simulator.active.vsearch.train import make_passive_rollout

    for kwargs, use_cpp_sess in (
        ({}, True),
        (
            {
                "action_mode": "tanh_abs",
                "freeze_kv": False,
                "use_topdown_gain": True,
                "use_periph_radial": True,
                "cue_mode": "transient_precue",
                "act": "elup1",
                "use_ln": True,
                "per_region_weights": False,
            },
            False,
        ),
    ):
        params_np, hp, state_proto, lags = _make_vsearch_case(**kwargs)
        B = 3  # B > n_threads to exercise multi-episode thread loop
        n_sacc = 2
        n_fix = n_sacc + 1
        rng = np.random.RandomState(123)
        batch = generate_batch_np(rng, batch_size=B, n_objects=2, search_mode="feature")
        scanpaths = np.zeros((B, n_fix, 2), dtype=np.float32)
        scanpaths[:, 1:, :] = rng.uniform(-0.65, 0.65, size=(B, n_sacc, 2)).astype(np.float32)

        trainer = train_backend.CppVisualSearchTrainer(
            params_np,
            hp,
            lags,
            backend=backend,
            n_threads=2 if backend == "cpu-openmp" else 0,
        )
        logits_cpp, kl_cpp = trainer.forward_passive(
            batch.images, batch.task_ids, scanpaths, eps_conn=None
        )

        params_j = jax.device_put(params_np)
        state_j = make_fresh_state(jax.device_put(state_proto), B)
        passive_roll = make_passive_rollout(hp, deterministic_conn=True)
        with jax.default_matmul_precision("float32"):
            logits_jax, kl_jax = passive_roll(
                params_j,
                state_j,
                jnp.asarray(lags),
                jnp.asarray(batch.images),
                jnp.asarray(batch.task_ids),
                jnp.asarray(scanpaths),
                None,
            )
        logits_jax_np = np.asarray(logits_jax, dtype=np.float32)
        assert np.max(np.abs(logits_cpp - logits_jax_np)) < 2e-4
        assert abs(float(kl_cpp) - float(kl_jax)) < (1e-3 + 1e-5 * abs(float(kl_jax)))

        if use_cpp_sess:
            sess = VisualSearchCppSession(params_np, hp, batch_size=B)
            sess.reset(batch_size=B, deterministic=True)
            gg = hp.periph_grid
            cw = batch.images.shape[2] // gg
            c1d = ((np.arange(gg, dtype=np.float32) * cw + cw * 0.5 + 0.5) / float(batch.images.shape[2])) * 2.0 - 1.0
            gy, gx = np.meshgrid(c1d, c1d, indexing="ij")
            vis = np.zeros((B, gg, gg, 1), dtype=np.float32)
            ir_logits = []
            try:
                for t in range(n_fix):
                    pos_t = scanpaths[:, t, :]
                    foot = np.exp(
                        -12.0
                        * (
                            (gx[None, :, :, None] - pos_t[:, 0, None, None, None]) ** 2
                            + (gy[None, :, :, None] - pos_t[:, 1, None, None, None]) ** 2
                        )
                    )
                    vis = np.maximum(vis, foot)
                    (lo, _, _, _), _ = sess.step_fixation(
                        batch.images, pos_t, batch.task_ids, visited_mask=vis, drain_monitors=False
                    )
                    ir_logits.append(lo)
            finally:
                sess.close()
            assert np.max(np.abs(logits_cpp - np.stack(ir_logits, axis=1))) < 2e-4


@pytest.mark.parametrize("backend", TEST_BACKENDS)
def test_stage1_passive_loss_and_grad_parity(backend: str) -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from tvb.simulator.active.vsearch.agent import make_fresh_state, make_trainable_mask
    from tvb.simulator.active.vsearch.data import generate_batch_np
    from tvb.simulator.active.vsearch.train import (
        make_passive_loss_fn,
        make_passive_rollout,
    )

    params_np, hp, state_proto, lags = _make_vsearch_case(freeze_kv=True)
    B = 3
    n_sacc = 3
    n_fix = n_sacc + 1
    rng = np.random.RandomState(2025)
    batch = generate_batch_np(rng, batch_size=B, n_objects=2, search_mode="feature")
    scanpaths = np.zeros((B, n_fix, 2), dtype=np.float32)
    scanpaths[:, 1:, :] = rng.uniform(-0.68, 0.68, size=(B, n_sacc, 2)).astype(np.float32)
    kl_scale = 0.25

    key = jax.random.PRNGKey(99)
    eps_conn = np.asarray(jax.random.normal(key, (B, hp.mhsa.n_regions, hp.mhsa.n_regions)), dtype=np.float32)

    trainer = train_backend.CppVisualSearchTrainer(
        params_np,
        hp,
        lags,
        backend=backend,
        n_threads=2 if backend == "cpu-openmp" else 0,
        kl_beta=1e-4,
    )
    loss_cpp, aux_cpp, grads_cpp = trainer.passive_loss_and_grads(
        batch.images, batch.task_ids, batch.labels, scanpaths, eps_conn=eps_conn, kl_scale=kl_scale
    )

    params_j = jax.device_put(params_np)
    state_j = make_fresh_state(jax.device_put(state_proto), B)
    roll = make_passive_rollout(hp, deterministic_conn=False)
    loss_fn = make_passive_loss_fn(roll, hp, kl_beta=1e-4)
    with jax.default_matmul_precision("float32"):
        (loss_jax, aux_jax), grads_jax = jax.value_and_grad(loss_fn, has_aux=True)(
            params_j,
            state_j,
            jnp.asarray(lags),
            jnp.asarray(batch.images),
            jnp.asarray(batch.task_ids),
            jnp.asarray(batch.labels),
            jnp.asarray(scanpaths),
            key,
            jnp.asarray(kl_scale, dtype=jnp.float32),
        )

    assert abs(loss_cpp - float(loss_jax)) < 1e-4
    assert abs(aux_cpp["cls_loss"] - float(aux_jax["cls_loss"])) < 1e-4

    mask = make_trainable_mask(params_np, hp)
    for g_l, m_l in zip(jax.tree_util.tree_leaves(grads_cpp), jax.tree_util.tree_leaves(mask)):
        if not bool(m_l) and g_l is not None:
            assert np.max(np.abs(np.asarray(g_l))) == 0.0

    g_flat_cpp = _flatten_trainable_grads(grads_cpp, mask)
    g_flat_jax = _flatten_trainable_grads(grads_jax, mask)
    assert np.isfinite(g_flat_cpp).all()
    assert _cos_sim(g_flat_cpp, g_flat_jax) > 0.9999
    rel_norm_diff = abs(np.linalg.norm(g_flat_cpp) - np.linalg.norm(g_flat_jax)) / (
        np.linalg.norm(g_flat_jax) + 1e-8
    )
    assert rel_norm_diff < 5e-4


@pytest.mark.parametrize("backend", TEST_BACKENDS)
def test_stage2_active_loss_and_grad_parity(backend: str) -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from tvb.simulator.active.vsearch.agent import make_fresh_state, make_trainable_mask
    from tvb.simulator.active.vsearch.data import generate_batch_np
    from tvb.simulator.active.vsearch.train import (
        TrainConfig,
        make_loss_fn,
        make_rollout,
    )

    params_np, hp, state_proto, lags = _make_vsearch_case(freeze_kv=True)
    B = 3
    n_sacc = 3
    rng = np.random.RandomState(404)
    batch = generate_batch_np(rng, batch_size=B, n_objects=2, search_mode="feature")
    kl_scale = 0.5
    min_log_std = float(np.log(0.30))

    step_key = jax.random.PRNGKey(314)
    k_conn, k_scan = jax.random.split(step_key, 2)
    eps_conn = np.asarray(jax.random.normal(k_conn, (B, hp.mhsa.n_regions, hp.mhsa.n_regions)), dtype=np.float32)
    eps_act_list = []
    k_cur = k_scan
    for _ in range(n_sacc):
        k_cur, k_eps = jax.random.split(k_cur)
        eps_act_list.append(np.asarray(jax.random.normal(k_eps, (B, 2)), dtype=np.float32))
    eps_actions = np.stack(eps_act_list, axis=1)

    cfg = TrainConfig()
    trainer = train_backend.CppVisualSearchTrainer(
        params_np,
        hp,
        lags,
        backend=backend,
        n_threads=2 if backend == "cpu-openmp" else 0,
        kl_beta=cfg.kl_beta,
        info_reward=cfg.info_reward,
        foveate_reward=cfg.foveate_reward,
        term_reward=cfg.term_reward,
        step_cost=cfg.step_cost,
        pol_coef=cfg.pol_coef,
        val_coef=cfg.val_coef,
        ent_coef=cfg.ent_coef,
        gamma=cfg.gamma,
        gae_lam=cfg.gae_lam,
    )
    loss_cpp, aux_cpp, grads_cpp = trainer.active_loss_and_grads(
        batch.images,
        batch.task_ids,
        batch.labels,
        n_sacc,
        eps_actions=eps_actions,
        eps_conn=eps_conn,
        kl_scale=kl_scale,
        min_log_std=min_log_std,
        deterministic=False,
    )

    params_j = jax.device_put(params_np)
    state_j = make_fresh_state(jax.device_put(state_proto), B)
    roll = make_rollout(hp, n_saccades=n_sacc, deterministic=False)
    loss_fn = make_loss_fn(roll, hp, cfg)
    with jax.default_matmul_precision("float32"):
        (loss_jax, aux_jax), grads_jax = jax.value_and_grad(loss_fn, has_aux=True)(
            params_j,
            state_j,
            jnp.asarray(lags),
            jnp.asarray(batch.images),
            jnp.asarray(batch.task_ids),
            jnp.asarray(batch.labels),
            step_key,
            jnp.asarray(kl_scale, dtype=jnp.float32),
            jnp.asarray(min_log_std, dtype=jnp.float32),
        )

    assert abs(loss_cpp - float(loss_jax)) < 2e-4
    assert abs(aux_cpp["cls_loss"] - float(aux_jax["cls_loss"])) < 1e-4
    assert abs(aux_cpp["policy_loss"] - float(aux_jax["policy_loss"])) < 2e-4
    assert abs(aux_cpp["value_loss"] - float(aux_jax["value_loss"])) < 2e-4

    mask = make_trainable_mask(params_np, hp)
    g_flat_cpp = _flatten_trainable_grads(grads_cpp, mask)
    g_flat_jax = _flatten_trainable_grads(grads_jax, mask)
    assert np.isfinite(g_flat_cpp).all()
    assert _cos_sim(g_flat_cpp, g_flat_jax) > 0.9999
    rel_norm_diff = abs(np.linalg.norm(g_flat_cpp) - np.linalg.norm(g_flat_jax)) / (
        np.linalg.norm(g_flat_jax) + 1e-8
    )
    assert rel_norm_diff < 5e-4


def test_cpu_openmp_vs_vulkan_exact_parity_all_modes() -> None:
    if "vulkan" not in TEST_BACKENDS:
        pytest.skip("No Vulkan device available")
    from tvb.simulator.active.vsearch.data import generate_batch_np

    cases = [
        {"action_mode": "delta", "freeze_kv": True},
        {
            "action_mode": "tanh_abs",
            "freeze_kv": False,
            "use_topdown_gain": True,
            "use_periph_radial": True,
            "cue_mode": "transient_precue",
            "act": "elup1",
            "use_ln": True,
            "per_region_weights": False,
        },
        {
            "n_regions": 76,
            "bilateral_mode": True,
            "action_mode": "grid64",
            "freeze_kv": True,
        },
    ]
    for idx, kw in enumerate(cases):
        params_np, hp, _, lags = _make_vsearch_case(**kw)
        tr_c = train_backend.CppVisualSearchTrainer(params_np, hp, lags, backend="cpu-openmp", n_threads=2)
        tr_v = train_backend.CppVisualSearchTrainer(params_np, hp, lags, backend="vulkan")

        B, n_sacc, n_fix = 3, 2, 3
        rng = np.random.RandomState(500 + idx)
        batch = generate_batch_np(rng, batch_size=B, n_objects=2, search_mode="feature")
        scans = np.zeros((B, n_fix, 2), dtype=np.float32)
        scans[:, 1:, :] = rng.uniform(-0.6, 0.6, size=(B, n_sacc, 2)).astype(np.float32)
        eps_c = rng.randn(B, hp.mhsa.n_regions, hp.mhsa.n_regions).astype(np.float32)
        eps_a = (
            rng.uniform(0.1, 0.9, size=(B, n_sacc, 1)).astype(np.float32)
            if hp.action_mode == "grid64"
            else rng.randn(B, n_sacc, 2).astype(np.float32)
        )

        lc, _, gc = tr_c.passive_loss_and_grads(batch.images, batch.task_ids, batch.labels, scans, eps_conn=eps_c)
        lv, _, gv = tr_v.passive_loss_and_grads(batch.images, batch.task_ids, batch.labels, scans, eps_conn=eps_c)
        assert abs(lc - lv) < 2e-4
        for kc, kv in zip(train_backend._params_to_flat_dict(gc).values(), train_backend._params_to_flat_dict(gv).values()):
            np.testing.assert_allclose(kc, kv, rtol=2e-4, atol=2e-4)

        la_c, _, ga_c = tr_c.active_loss_and_grads(batch.images, batch.task_ids, batch.labels, n_sacc, eps_a, eps_conn=eps_c)
        la_v, _, ga_v = tr_v.active_loss_and_grads(batch.images, batch.task_ids, batch.labels, n_sacc, eps_a, eps_conn=eps_c)
        assert abs(la_c - la_v) / max(1.0, abs(la_c)) < 1e-4
        for kc, kv in zip(train_backend._params_to_flat_dict(ga_c).values(), train_backend._params_to_flat_dict(ga_v).values()):
            np.testing.assert_allclose(kc, kv, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("backend", TEST_BACKENDS)
def test_end_to_end_cpp_training_and_zero_jax_reload(backend: str, tmp_path) -> None:
    ckpt_dir = str(tmp_path / f"run_{backend}")
    cmd = f"""
import sys
sys.modules["jax"] = None
sys.modules["optax"] = None
from tvb.simulator.active.vsearch.train import train_visual_search
from tvb.simulator.active.vsearch.agent import (
    VisualSearchCppSession,
    load_checkpoint,
)
from tvb.simulator.active.vsearch.data import generate_batch_np
import numpy as np

params, hp, lags, history = train_visual_search(
    train_steps=6,
    passive_warmup_steps=6,
    batch_size=4,
    n_saccades=3,
    curriculum="2",
    steps_per_token=3,
    log_every=2,
    out_dir={ckpt_dir!r},
    save_artifacts=True,
    verbose=False,
    engine={backend!r},
    n_threads={2 if backend == "cpu-openmp" else 0},
    seed=7,
)
assert len(history["passive"]) >= 3
assert len(history["active"]) >= 3
assert np.isfinite(history["passive"][-1]["cls_loss"])
assert np.isfinite(history["active"][-1]["loss"])

p_ld, hp_ld, _, _ = load_checkpoint({ckpt_dir!r} + "/checkpoint.pkl", as_jax=False)
sess = VisualSearchCppSession(p_ld, hp_ld, batch_size=2)
sess.reset(batch_size=2, deterministic=True)
batch = generate_batch_np(np.random.RandomState(5), batch_size=2, n_objects=2, search_mode="feature")
(lo, sa, val, _), _ = sess.step_fixation(
    batch.images, np.zeros((2, 2), dtype=np.float32), batch.task_ids, drain_monitors=False
)
sess.close()
assert lo.shape == (2, hp_ld.n_classes)
assert sa.shape == (2, 2)
assert val.shape == (2,)
assert np.isfinite(lo).all()
print("END2END_OK")
"""
    env = dict(os.environ)
    proc = subprocess.run(
        [sys.executable, "-c", cmd],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "END2END_OK" in proc.stdout
