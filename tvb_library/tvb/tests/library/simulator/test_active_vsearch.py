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

"""End-to-end tests for ``tvb.simulator.active.vsearch`` (C++ IR + optional JAX)."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from tvb.simulator.active import vsearch as vs


_CKPT_DIR = os.environ.get("TVB_VSEARCH_TEST_CKPT_DIR", "")
_FEATURE_CKPT = os.path.join(_CKPT_DIR, "feature.pkl") if _CKPT_DIR else ""
_CONJ_CKPT = os.path.join(_CKPT_DIR, "conjunction.pkl") if _CKPT_DIR else ""


def test_zero_top_level_jax_import_and_checkpoint_load(tmp_path):
    from tvb.simulator.backend.cpp import train_backend

    ckpt_npz = tmp_path / "ckpt_f16.npz"
    ckpt_pkl = tmp_path / "ckpt.pkl"
    if train_backend.is_available():
        c38, l38, _ = vs.load_right_connectome(38)
        hp = vs.default_visual_search_hp(steps_per_token=3, d_k=4, d_v=4, d_model=8, n_heads=2)
        prm, _, lags = train_backend.init_visual_search_np(hp, seed=3, connectome_weights=c38, connectome_lengths=l38)
        vs.save_checkpoint(str(ckpt_npz), prm, hp, lags, extra={"k": "v"}, dtype="float16")
        vs.save_checkpoint(str(ckpt_pkl), prm, hp, lags, extra={"k": "v"})

    code = """
import os, sys
import tvb.simulator.active.vsearch as vs
assert "jax" not in sys.modules, "jax loaded on vsearch import!"
assert "optax" not in sys.modules, "optax loaded on vsearch import!"
b = vs.generate_batch_np(1, batch_size=4, n_objects=4, search_mode="feature")
assert b.images.shape == (4, 128, 128, 3)
p0 = vs.probe_0_zero_leakage(batch_size=16)
assert p0["max_fovea0"] == 0.0 and p0["max_periph_diff"] == 0.0
for ckpt in (%r, %r):
    if ckpt and os.path.exists(ckpt):
        _, _, _, ex = vs.load_checkpoint(ckpt)
        assert ex.get("k") == "v"
        assert "jax" not in sys.modules, "jax loaded during checkpoint load!"
""" % (str(ckpt_npz), str(ckpt_pkl))
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_data_generator_invariants_and_probe_0():
    assert vs.OUTER_CELLS.shape == (32, 2)
    b_feat = vs.generate_batch_np(12, batch_size=16, n_objects=4, search_mode="feature")
    b_conj = vs.generate_batch_np(13, batch_size=16, n_objects=4, search_mode="conjunction")
    assert b_feat.images.shape == (16, 128, 128, 3)
    assert b_conj.object_coords.shape == (16, 4, 2)
    p0 = vs.probe_0_zero_leakage(batch_size=64, n_objects=4)
    assert p0["max_fovea0"] == 0.0
    assert p0["max_periph_diff"] == 0.0
    assert p0["max_periph_ring_diff"] == 0.0
    assert p0["min_target_patch_sum"] > 0.0


@pytest.mark.parametrize("action_mode,timescale_mode", [("delta", "uniform"), ("tanh_abs", "hierarchical"), ("grid64", "uniform")])
def test_cpp_vs_jax_multi_saccade_rollout_parity(action_mode, timescale_mode):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from tvb.simulator.active.vsearch import agent

    c_anat, lengths, _ = vs.load_right_connectome(38)
    hp = vs.default_visual_search_hp(
        action_mode=action_mode,
        timescale_mode=timescale_mode,
        steps_per_token=6,
    )
    params, st_proto, lags = vs.init_visual_search(
        hp, jax.random.PRNGKey(77), c_anat, lengths
    )
    params_np = vs.agent._tree_to_numpy(params)
    lags_np = np.asarray(lags, dtype=np.int32)

    B = 4
    batch = vs.generate_batch_np(31, batch_size=B, n_objects=4, search_mode="feature")
    sess = vs.VisualSearchCppSession(params_np, hp, batch_size=B)
    try:
        st_j = agent.make_fresh_state(st_proto, B)
        c_j = jnp.asarray(sess.current_c_batch)
        lags_j = jnp.asarray(lags_np)
        bk = agent._precompute_lag_buckets(lags_np)

        pos = np.zeros((B, 2), dtype=np.float32)
        visited = np.zeros((B, 8, 8, 1), dtype=np.float32)
        for _ in range(3):
            imgs_j = jnp.asarray(batch.images)
            pos_j = jnp.asarray(pos)
            vis_j = jnp.asarray(visited)
            st_j, (lg_j, sac_j, val_j, surp_j) = agent.jax_agent_step(
                params,
                st_j,
                imgs_j,
                agent.jax_extract_patches(imgs_j, pos_j, hp.patch_size),
                pos_j,
                jnp.asarray(batch.task_ids),
                c_j,
                lags_j,
                hp,
                visited_mask=vis_j,
                lag_buckets=bk,
            )
            (lg_c, sac_c, val_c, surp_c), _ = sess.step_fixation(
                batch.images, pos, batch.task_ids, visited_mask=visited, full_surprise_trace=True
            )
            np.testing.assert_allclose(lg_c, np.asarray(lg_j), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(sac_c, np.asarray(sac_j), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(val_c, np.asarray(val_j), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(surp_c, np.asarray(surp_j), rtol=1e-5, atol=1e-5)
            pos = np.clip(pos + sac_c[:, :2], -0.75, 0.75).astype(np.float32)
    finally:
        sess.close()


@pytest.mark.skipif(
    not (_FEATURE_CKPT and _CONJ_CKPT and os.path.exists(_FEATURE_CKPT) and os.path.exists(_CONJ_CKPT)),
    reason="Optional TVB_VSEARCH_TEST_CKPT_DIR checkpoints not set or missing",
)
def test_trained_vbjax_checkpoints_cpp_evaluation():
    jax = pytest.importorskip("jax")

    # Feature checkpoint: high accuracy, Probe A belief update, Probe B cue alignment
    p_f, hp_f, lags_f, _ = vs.load_checkpoint(_FEATURE_CKPT, as_jax=False)
    pa_f = vs.probe_a_belief_update(p_f, hp_f, lags_f, search_mode="feature", n_trials=64, engine="cpp")
    pb_f = vs.probe_b_cue_vector_field(p_f, hp_f, lags_f, engine="cpp")
    ev_f = vs.evaluate_set_size(
        p_f, hp_f, lags_f, n_objects=4, n_saccades=6, search_mode="feature",
        num_episodes=64, k_ens=3, engine="cpp",
    )
    assert pa_f["delta_p_target"] > 0.25
    assert pb_f["mean_cosine_similarity"] > 0.50
    assert ev_f["acc_T"] > 0.85
    assert ev_f["patch_hit_rate"] > 0.85

    # Conjunction checkpoint: Probe A belief update, >0.60 accuracy, and exact C++ == JAX parity
    p_c, hp_c, lags_c, _ = vs.load_checkpoint(_CONJ_CKPT, as_jax=False)
    pa_c_cpp = vs.probe_a_belief_update(p_c, hp_c, lags_c, search_mode="conjunction", n_trials=64, engine="cpp")
    pa_c_jax = vs.probe_a_belief_update(p_c, hp_c, lags_c, search_mode="conjunction", n_trials=64, engine="jax")
    pb_c_cpp = vs.probe_b_cue_vector_field(p_c, hp_c, lags_c, engine="cpp")
    pb_c_jax = vs.probe_b_cue_vector_field(p_c, hp_c, lags_c, engine="jax")
    ev_c_cpp = vs.evaluate_set_size(
        p_c, hp_c, lags_c, n_objects=4, n_saccades=6, search_mode="conjunction",
        num_episodes=64, k_ens=2, engine="cpp",
    )
    ev_c_jax = vs.evaluate_set_size(
        p_c, hp_c, lags_c, n_objects=4, n_saccades=6, search_mode="conjunction",
        num_episodes=64, k_ens=2, engine="jax",
    )
    assert pa_c_cpp["delta_p_target"] > 0.25
    assert ev_c_cpp["acc_T"] > 0.60
    assert abs(pa_c_cpp["delta_p_target"] - pa_c_jax["delta_p_target"]) < 1e-5
    assert abs(pb_c_cpp["mean_cosine_similarity"] - pb_c_jax["mean_cosine_similarity"]) < 1e-5
    assert ev_c_cpp["acc_T"] == pytest.approx(ev_c_jax["acc_T"], abs=1e-6)
    assert ev_c_cpp["patch_hit_rate"] == pytest.approx(ev_c_jax["patch_hit_rate"], abs=1e-6)

    _, _, names = vs.load_right_connectome(hp_f.mhsa.n_regions)
    summary = vs.summarize_connectome_posterior(p_f, hp_f, names, top_k=5)
    assert summary["max_anat_snr"] > 0.0


def test_live_bw_and_eeg_during_closed_loop_vsearch():
    from tvb.simulator.backend.cpp import train_backend

    ckpt = _FEATURE_CKPT if (_FEATURE_CKPT and os.path.exists(_FEATURE_CKPT)) else None
    if ckpt is not None:
        params, hp, _, _ = vs.load_checkpoint(ckpt)
    elif train_backend.is_available():
        c_anat, lengths, _ = vs.load_right_connectome(38)
        hp = vs.default_visual_search_hp(steps_per_token=6)
        params, _, _ = train_backend.init_visual_search_np(
            hp, seed=1, connectome_weights=c_anat, connectome_lengths=lengths
        )
    else:
        jax = pytest.importorskip("jax")
        c_anat, lengths, _ = vs.load_right_connectome(38)
        hp = vs.default_visual_search_hp(steps_per_token=6)
        params, _, _ = vs.init_visual_search(hp, jax.random.PRNGKey(1), c_anat, lengths)
        params = vs.agent._tree_to_numpy(params)

    batch = vs.generate_batch_np(55, batch_size=2, n_objects=4, search_mode="feature")
    sess = vs.VisualSearchCppSession(
        params, hp, batch_size=2,
        enable_eeg=True, eeg_period=5.0,
        enable_bold=True, bold_period=20.0,
    )
    try:
        lg, pos, val, surp, mons = vs.rollout_cpp_episodes(
            sess, hp, batch.images, batch.task_ids, n_saccades=4, drain_monitors=True
        )
        assert lg.shape == (2, 5, 2)
        assert "eeg" in mons and "bold" in mons
        t_eeg, d_eeg = mons["eeg"]
        t_bw, d_bw = mons["bold"]
        assert t_eeg.size >= 10 and np.all(np.isfinite(d_eeg))
        assert t_bw.size >= 4 and np.all(np.isfinite(d_bw))
        bw_mat = d_bw[0, :, 0, :, 0]  # (T_bw, 38)
        eeg_mat = d_eeg[0, :, 0, :, 0]  # (T_eeg, 65)
        assert np.linalg.matrix_rank(np.cov(bw_mat.T)) > 1
        assert np.linalg.matrix_rank(np.cov(eeg_mat.T)) > 1
    finally:
        sess.close()


def test_two_stage_train_smoke_and_checkpoint_roundtrip(tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("optax")

    params0, hp0, _ = vs.init_visual_search(
        vs.default_visual_search_hp(steps_per_token=4),
        __import__("jax").random.PRNGKey(11),
    )
    wq_before = np.asarray(params0.core.W_Q).copy()

    params, hp, lags, history = vs.train_visual_search(
        passive_warmup_steps=2,
        train_steps=2,
        batch_size=4,
        n_saccades=2,
        n_objects=2,
        curriculum="2",
        search_mode="feature",
        steps_per_token=4,
        log_every=1,
        seed=11,
        out_dir=str(tmp_path),
    )
    assert len(history["passive"]) == 2
    assert len(history["active"]) == 2
    assert np.isfinite(history["active"][-1]["loss"])
    assert np.max(np.abs(np.asarray(params.core.W_Q) - wq_before)) > 0.0

    ckpt_file = tmp_path / "checkpoint.pkl"
    assert ckpt_file.exists()
    p_loaded, hp_loaded, _, _ = vs.load_checkpoint(str(ckpt_file), as_jax=False)
    batch = vs.generate_batch_np(9, batch_size=2, n_objects=2, search_mode="feature")
    lg, pos, _, _, _ = vs.rollout_cpp_episodes(p_loaded, hp_loaded, batch.images, batch.task_ids, n_saccades=2)
    assert lg.shape == (2, 3, 2) and np.all(np.isfinite(lg))


@pytest.mark.parametrize("batch_size", [1, 5])
def test_vsearch_lesion_mask_multi_fixation_parity(batch_size):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from tvb.simulator.active.vsearch import agent

    c_anat, lengths, _ = vs.load_right_connectome(38)
    hp = vs.default_visual_search_hp(steps_per_token=6)
    params, st_proto, lags = vs.init_visual_search(hp, jax.random.PRNGKey(23), c_anat, lengths)
    params_np = vs.agent._tree_to_numpy(params)
    lags_np = np.asarray(lags, dtype=np.int32)
    batch = vs.generate_batch_np(17, batch_size=batch_size, n_objects=4, search_mode="feature")

    mask1 = np.ones((batch_size, 38), dtype=np.float32)
    mask1[:, :6] = 0.0
    mask2 = np.ones((batch_size, 38), dtype=np.float32)
    mask2[:, 10:15] = 0.0
    masks = [mask1, mask2, None]

    with vs.VisualSearchCppSession(params_np, hp, batch_size=batch_size) as sess:
        st_j = agent.make_fresh_state(st_proto, batch_size)
        c_j = jnp.asarray(sess.current_c_batch)
        lags_j = jnp.asarray(lags_np)
        bk = agent._precompute_lag_buckets(lags_np)
        pos = np.zeros((batch_size, 2), dtype=np.float32)
        visited = np.zeros((batch_size, 8, 8, 1), dtype=np.float32)

        for lm in masks:
            imgs_j = jnp.asarray(batch.images)
            pos_j = jnp.asarray(pos)
            vis_j = jnp.asarray(visited)
            lm_j = jnp.asarray(lm) if lm is not None else None
            st_j, (lg_j, sac_j, val_j, surp_j) = agent.jax_agent_step(
                params,
                st_j,
                imgs_j,
                agent.jax_extract_patches(imgs_j, pos_j, hp.patch_size),
                pos_j,
                jnp.asarray(batch.task_ids),
                c_j,
                lags_j,
                hp,
                visited_mask=vis_j,
                lesion_mask=lm_j,
                lag_buckets=bk,
            )
            (lg_c, sac_c, val_c, surp_c), _ = sess.step_fixation(
                batch.images, pos, batch.task_ids, visited_mask=visited,
                lesion_mask=lm, full_surprise_trace=True,
            )
            np.testing.assert_allclose(lg_c, np.asarray(lg_j), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(sac_c, np.asarray(sac_j), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(val_c, np.asarray(val_j), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(surp_c, np.asarray(surp_j), rtol=1e-5, atol=1e-5)
            pos = np.clip(pos + sac_c[:, :2], -0.75, 0.75).astype(np.float32)


def test_vsearch_bilateral_parity():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from tvb.simulator.active.vsearch import agent

    c_anat, lengths, _ = vs.load_right_connectome(76)
    hp = vs.default_visual_search_hp(bilateral_mode=True, n_regions=76, steps_per_token=6)
    params, st_proto, lags = vs.init_visual_search(hp, jax.random.PRNGKey(29), c_anat, lengths)
    params_np = vs.agent._tree_to_numpy(params)
    lags_np = np.asarray(lags, dtype=np.int32)

    B = 2
    batch = vs.generate_batch_np(41, batch_size=B, n_objects=4, search_mode="feature")
    with vs.VisualSearchCppSession(params_np, hp, batch_size=B) as sess:
        st_j = agent.make_fresh_state(st_proto, B)
        c_j = jnp.asarray(sess.current_c_batch)
        lags_j = jnp.asarray(lags_np)
        bk = agent._precompute_lag_buckets(lags_np)
        pos = np.zeros((B, 2), dtype=np.float32)
        visited = np.zeros((B, 8, 8, 1), dtype=np.float32)
        for _ in range(2):
            imgs_j = jnp.asarray(batch.images)
            pos_j = jnp.asarray(pos)
            vis_j = jnp.asarray(visited)
            st_j, (lg_j, sac_j, val_j, surp_j) = agent.jax_agent_step(
                params,
                st_j,
                imgs_j,
                agent.jax_extract_patches(imgs_j, pos_j, hp.patch_size),
                pos_j,
                jnp.asarray(batch.task_ids),
                c_j,
                lags_j,
                hp,
                visited_mask=vis_j,
                lag_buckets=bk,
            )
            (lg_c, sac_c, val_c, surp_c), _ = sess.step_fixation(
                batch.images, pos, batch.task_ids, visited_mask=visited, full_surprise_trace=True
            )
            np.testing.assert_allclose(lg_c, np.asarray(lg_j), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(sac_c, np.asarray(sac_j), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(val_c, np.asarray(val_j), rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(surp_c, np.asarray(surp_j), rtol=1e-5, atol=1e-5)
            pos = np.clip(pos + sac_c[:, :2], -0.75, 0.75).astype(np.float32)


def test_evaluate_set_size_jax_lags_none_and_rng_and_eeg_gain():
    jax = pytest.importorskip("jax")
    from tvb.simulator.active.vsearch import agent

    c_anat, lengths, _ = vs.load_right_connectome(38)
    hp = vs.default_visual_search_hp(steps_per_token=6)
    params, _, _ = vs.init_visual_search(hp, jax.random.PRNGKey(37), c_anat, lengths)

    # evaluate_set_size with engine="jax", lags=None vs engine="cpp"
    ev_j = vs.evaluate_set_size(
        params, hp, n_objects=4, num_episodes=4,
        search_mode="feature", engine="jax", lags=None, seed=101,
    )
    ev_c = vs.evaluate_set_size(
        agent._tree_to_numpy(params), hp, n_objects=4, num_episodes=4,
        search_mode="feature", engine="cpp", lags=None, seed=101,
    )
    assert ev_j["acc_T"] == pytest.approx(ev_c["acc_T"], abs=1e-6)
    assert ev_j["patch_hit_rate"] == pytest.approx(ev_c["patch_hit_rate"], abs=1e-6)

    # Modern np.random.Generator support in generate_batch
    gen_batch = vs.generate_batch(np.random.default_rng(0), batch_size=4, n_objects=4)
    assert gen_batch.images.shape == (4, 128, 128, 3)

    # make_rh_eeg_monitor gain_override validation & sizing
    with pytest.raises(ValueError, match="gain_override"):
        agent.make_rh_eeg_monitor(period=5.0, n_regions=38, gain_override=np.ones((3, 10), dtype=np.float32))
    g_custom = np.ones((8, 38), dtype=np.float32)
    eeg_mon = agent.make_rh_eeg_monitor(period=5.0, n_regions=38, gain_override=g_custom)
    assert eeg_mon.gain.shape == (8, 38)
    assert len(eeg_mon.sensors.locations) == 8
