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
    if not train_backend.is_available():
        return ["cpu-openmp"]
    devs = train_backend.list_devices()
    if not any(d["backend"] == "vulkan" for d in devs):
        lvp_icd = "/usr/share/vulkan/icd.d/lvp_icd.json"
        if os.path.isfile(lvp_icd) and not os.environ.get("VK_ICD_FILENAMES"):
            os.environ["VK_ICD_FILENAMES"] = lvp_icd
            devs = train_backend.list_devices()
    out = ["cpu-openmp"]
    if any(d["backend"] == "vulkan" for d in devs):
        out.append("vulkan")
    if any(d["backend"] == "metal" for d in devs):
        out.append("metal")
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
    d_model: int = 64,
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
        d_model=d_model,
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


_GPU_BACKENDS = [b for b in TEST_BACKENDS if b != "cpu-openmp"] or [
    pytest.param("", marks=pytest.mark.skip(reason="No GPU backend (vulkan/metal) available"))
]


@pytest.mark.parametrize("gpu_backend", _GPU_BACKENDS)
def test_cpu_openmp_vs_gpu_exact_parity_all_modes(gpu_backend: str) -> None:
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
        tr_g = train_backend.CppVisualSearchTrainer(params_np, hp, lags, backend=gpu_backend)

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
        lg, _, gg = tr_g.passive_loss_and_grads(batch.images, batch.task_ids, batch.labels, scans, eps_conn=eps_c)
        assert abs(lc - lg) < 2e-4
        for kc, kg in zip(train_backend._params_to_flat_dict(gc).values(), train_backend._params_to_flat_dict(gg).values()):
            np.testing.assert_allclose(kc, kg, rtol=2e-4, atol=2e-4)

        la_c, _, ga_c = tr_c.active_loss_and_grads(batch.images, batch.task_ids, batch.labels, n_sacc, eps_a, eps_conn=eps_c)
        la_g, _, ga_g = tr_g.active_loss_and_grads(batch.images, batch.task_ids, batch.labels, n_sacc, eps_a, eps_conn=eps_c)
        assert abs(la_c - la_g) / max(1.0, abs(la_c)) < 1e-4
        for kc, kg in zip(train_backend._params_to_flat_dict(ga_c).values(), train_backend._params_to_flat_dict(ga_g).values()):
            np.testing.assert_allclose(kc, kg, rtol=2e-4, atol=2e-4)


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


@pytest.mark.parametrize("gpu_backend", _GPU_BACKENDS)
def test_gpu_trainer_workspace_transitions_partial_set_params_and_d128(gpu_backend: str) -> None:
    from tvb.simulator.active.vsearch.data import generate_batch_np

    # 1) Workspace transitions: forward_passive (need_bwd=False) -> bwd -> shrink B -> grow B & n_fix
    #    AND partial set_params after GPU training must preserve other trained weights (H2).
    params_np, hp, _, lags = _make_vsearch_case(action_mode="delta", freeze_kv=False, use_topdown_gain=True)
    tr_g = train_backend.CppVisualSearchTrainer(params_np, hp, lags, backend=gpu_backend)
    tr_c = train_backend.CppVisualSearchTrainer(params_np, hp, lags, backend="cpu-openmp", n_threads=2)

    rng = np.random.RandomState(901)
    for B, n_fix in ((4, 3), (2, 3), (5, 4)):
        batch = generate_batch_np(rng, batch_size=B, n_objects=2, search_mode="feature")
        scans = np.zeros((B, n_fix, 2), dtype=np.float32)
        scans[:, 1:, :] = rng.uniform(-0.5, 0.5, size=(B, n_fix - 1, 2)).astype(np.float32)
        eps_c = rng.randn(B, hp.mhsa.n_regions, hp.mhsa.n_regions).astype(np.float32)

        lo_c, kl_c = tr_c.forward_passive(batch.images, batch.task_ids, scans, eps_conn=eps_c)
        lo_g, kl_g = tr_g.forward_passive(batch.images, batch.task_ids, scans, eps_conn=eps_c)
        np.testing.assert_allclose(lo_g, lo_c, rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(kl_g, kl_c, rtol=1e-5, atol=1e-4)

        lc, _, gc = tr_c.passive_loss_and_grads(batch.images, batch.task_ids, batch.labels, scans, eps_conn=eps_c)
        lg, _, gg = tr_g.passive_loss_and_grads(batch.images, batch.task_ids, batch.labels, scans, eps_conn=eps_c)
        assert abs(lc - lg) < 2e-4
        for kc, kg in zip(
            train_backend._params_to_flat_dict(gc).values(),
            train_backend._params_to_flat_dict(gg).values(),
        ):
            np.testing.assert_allclose(kc, kg, rtol=2e-4, atol=2e-4)

    # Train GPU briefly so weights differ from init, then test partial set_params
    tr_g._trainer.run_passive_stage(2, 2, 2, "feature", 5e-3, 1e-3, 1, 2, 1, 11)
    trained_flat = train_backend._params_to_flat_dict(tr_g.get_params())
    sentinel_bias = np.full_like(trained_flat["head_answer_b"], 0.12345)
    tr_g._trainer.set_params({"head_answer_b": sentinel_bias})
    after_flat = train_backend._params_to_flat_dict(tr_g.get_params())
    np.testing.assert_allclose(after_flat["head_answer_b"], sentinel_bias, atol=1e-6)
    for slot_name in ("core.W_Q", "fovea_conv1_w", "head_answer_w"):
        np.testing.assert_allclose(after_flat[slot_name], trained_flat[slot_name], atol=1e-6)

    # 2) d_model=128 + use_topdown_gain=True regression (H4: Metal fovea_pool_ln strided loop >64)
    params_128, hp_128, _, lags_128 = _make_vsearch_case(
        d_model=128,
        action_mode="delta",
        freeze_kv=True,
        use_topdown_gain=True,
    )
    tr_c128 = train_backend.CppVisualSearchTrainer(params_128, hp_128, lags_128, backend="cpu-openmp", n_threads=2)
    tr_g128 = train_backend.CppVisualSearchTrainer(params_128, hp_128, lags_128, backend=gpu_backend)
    B, n_fix = 2, 3
    batch128 = generate_batch_np(rng, batch_size=B, n_objects=2, search_mode="feature")
    scans128 = np.zeros((B, n_fix, 2), dtype=np.float32)
    scans128[:, 1:, :] = rng.uniform(-0.5, 0.5, size=(B, n_fix - 1, 2)).astype(np.float32)
    eps128 = rng.randn(B, hp_128.mhsa.n_regions, hp_128.mhsa.n_regions).astype(np.float32)
    lc128, _, gc128 = tr_c128.passive_loss_and_grads(batch128.images, batch128.task_ids, batch128.labels, scans128, eps_conn=eps128)
    lg128, _, gg128 = tr_g128.passive_loss_and_grads(batch128.images, batch128.task_ids, batch128.labels, scans128, eps_conn=eps128)
    assert abs(lc128 - lg128) < 5e-4
    for kc, kg in zip(
        train_backend._params_to_flat_dict(gc128).values(),
        train_backend._params_to_flat_dict(gg128).values(),
    ):
        np.testing.assert_allclose(kc, kg, rtol=5e-4, atol=5e-4)


@pytest.mark.parametrize("backend", TEST_BACKENDS)
def test_segments_blank_only_validation_and_unclipped_step_parity(backend: str) -> None:
    rng = np.random.RandomState(612)
    params_np, hp, _, lags = _make_vsearch_case(
        action_mode="delta", freeze_kv=False, use_topdown_gain=True, use_periph_radial=True
    )
    tr = train_backend.CppVisualSearchTrainer(
        params_np, hp, lags, backend=backend, n_threads=2 if backend == "cpu-openmp" else 0, grad_clip=0.0
    )
    tr.set_connectome_schedule(float(hp.prior_new_mean), 0.20)

    B, F, K = 2, 2, int(hp.mhsa.steps_per_token)
    GG = int(hp.periph_grid) ** 2
    imgs_empty = np.zeros((0, 128, 128, 3), dtype=np.float32)
    seg_idx = np.full((F, B), -1, dtype=np.int32)
    seg_pos = np.zeros((F, B, 2), dtype=np.float32)
    seg_tid = np.zeros((F, B), dtype=np.int32)
    seg_vis = np.zeros((F, B, GG), dtype=np.float32)
    seg_cue = np.ones((F,), dtype=np.float32)

    lo, sa, va, kl, _, _, _ = tr.forward_segments(
        imgs_empty, seg_idx, seg_pos, seg_tid, seg_vis, seg_cue, want_traces=False
    )
    assert lo.shape == (F, B, hp.n_classes)
    assert np.isfinite(lo).all() and np.isfinite(sa).all() and np.isfinite(va).all() and np.isfinite(kl)

    d_lo = rng.randn(*lo.shape).astype(np.float32) * 0.1
    g_blank = tr.backward_segments(d_logits=d_lo, kl_weight=1e-4)
    assert np.isfinite(g_blank.fovea_conv1_w).all() and np.isfinite(g_blank.core.W_Q).all()

    # Input validation checks
    bad_tid = seg_tid.copy()
    bad_tid[0, 0] = hp.n_tasks
    with pytest.raises((ValueError, RuntimeError)):
        tr.forward_segments(imgs_empty, seg_idx, seg_pos, bad_tid, seg_vis, seg_cue)
    with pytest.raises((ValueError, RuntimeError)):
        tr.forward_segments(imgs_empty, seg_idx, seg_pos, seg_tid, seg_vis, seg_cue, seg_K=np.array([0, K], np.int32))
    with pytest.raises((ValueError, RuntimeError)):
        tr.backward_segments(d_logits=np.zeros((F + 1, B, hp.n_classes), dtype=np.float32))

    # grad_clip=0.0 unclipped gradient step parity against cpu-openmp
    if backend != "cpu-openmp":
        tr_ref = train_backend.CppVisualSearchTrainer(
            params_np, hp, lags, backend="cpu-openmp", n_threads=2, grad_clip=0.0
        )
        tr_ref.set_connectome_schedule(float(hp.prior_new_mean), 0.20)
        imgs_nb = rng.uniform(0.0, 1.0, size=(B, 128, 128, 3)).astype(np.float32)
        seg_idx_nb = np.broadcast_to(np.arange(B, dtype=np.int32)[None, :], (F, B)).copy()
        lo_g, _, _, _ = tr.forward_segments(imgs_nb, seg_idx_nb, seg_pos, seg_tid, seg_vis, seg_cue)[:4]
        lo_c, _, _, _ = tr_ref.forward_segments(imgs_nb, seg_idx_nb, seg_pos, seg_tid, seg_vis, seg_cue)[:4]
        np.testing.assert_allclose(lo_g, lo_c, atol=2e-4, rtol=2e-4)

        d_lo_nb = np.ones_like(lo_g, dtype=np.float32) * 0.5
        tr.zero_grad_accum()
        tr.backward_segments(d_logits=d_lo_nb, kl_weight=1e-4)
        tr.scale_and_commit_last_bwd(1.0, 0.0)
        tr.step_adam_from_accum(1e-3, 1)

        tr_ref.zero_grad_accum()
        tr_ref.backward_segments(d_logits=d_lo_nb, kl_weight=1e-4)
        tr_ref.scale_and_commit_last_bwd(1.0, 0.0)
        tr_ref.step_adam_from_accum(1e-3, 1)

        p_g = train_backend._params_to_flat_dict(tr.get_params())
        p_c = train_backend._params_to_flat_dict(tr_ref.get_params())
        p_0 = train_backend._params_to_flat_dict(params_np)
        assert np.max(np.abs(p_c["head_answer_w"] - p_0["head_answer_w"])) > 1e-6
        for slot in ("head_answer_w", "core.W_Q", "fovea_conv1_w"):
            np.testing.assert_allclose(p_g[slot], p_c[slot], atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("backend", TEST_BACKENDS)
def test_external_grad_step_before_forward_frozen_validation_and_failed_seg_clear(backend: str) -> None:
    params_np, hp, _, lags = _make_vsearch_case(action_mode="delta")
    tr = train_backend.CppVisualSearchTrainer(
        params_np, hp, lags, backend=backend, n_threads=2 if backend == "cpu-openmp" else 0
    )

    tr.zero_grad_accum()
    tr.add_param_grad("head_answer_b", np.ones_like(params_np.head_answer_b, dtype=np.float32) * 0.25, scale=1.0)
    norm = tr.step_adam_from_accum(lr=1e-2, adam_step=1)
    assert np.isfinite(norm) and norm > 0.0
    p_after = tr.get_params()
    assert np.isfinite(p_after.head_answer_b).all()
    assert np.max(np.abs(p_after.head_answer_b - params_np.head_answer_b)) > 1e-4

    with pytest.raises((ValueError, RuntimeError)):
        tr.set_frozen_slots(["nonexistent_slot"])

    B, F = 2, 3
    GG = int(hp.periph_grid) ** 2
    imgs_empty = np.zeros((0, 128, 128, 3), dtype=np.float32)
    seg_idx = np.full((F, B), -1, dtype=np.int32)
    seg_pos = np.zeros((F, B, 2), dtype=np.float32)
    seg_tid = np.zeros((F, B), dtype=np.int32)
    seg_vis = np.zeros((F, B, GG), dtype=np.float32)
    seg_cue = np.ones((F,), dtype=np.float32)

    tr.forward_segments(imgs_empty, seg_idx, seg_pos, seg_tid, seg_vis, seg_cue, want_traces=False)
    with pytest.raises((ValueError, RuntimeError)):
        tr.forward_segments(
            imgs_empty, seg_idx, np.zeros((B, F, 2), dtype=np.float32), seg_tid, seg_vis, seg_cue
        )
    with pytest.raises(RuntimeError):
        tr.backward_segments(d_logits=np.zeros((F, B, hp.n_classes), dtype=np.float32))
