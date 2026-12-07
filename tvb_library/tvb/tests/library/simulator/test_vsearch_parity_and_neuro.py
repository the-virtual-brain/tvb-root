# -*- coding: utf-8 -*-
"""Zero-JAX, Schaefer-100, analytical NumPy VJP, and C++ segment parity tests."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from tvb.simulator.backend.cpp import train_backend


def _ensure_offline_schaefer100_fixture(monkeypatch, tmp_path) -> str:
    """Point ``TVB_SCHAEFER100_NPZ`` at an existing cache or deterministic offline fixture."""
    from tvb.simulator.active.vsearch.empirical_bridge import SCHAEFER100_17N_RAS
    from tvb.simulator.active.vsearch.schaefer100 import _compute_mirror_idx

    dst = tmp_path / "schaefer100_hcp.npz"
    labels = [r[0] for r in SCHAEFER100_17N_RAS]
    ras = np.asarray([r[1] for r in SCHAEFER100_17N_RAS], dtype=np.float32)
    diff = ras[:, None, :] - ras[None, :, :]
    dist = np.linalg.norm(diff, axis=-1).astype(np.float64)
    sc = np.exp(-dist / 45.0) * (1.0 - np.eye(100, dtype=np.float64))
    sc = 0.5 * (sc + sc.T)
    rho = float(np.max(np.abs(np.linalg.eigvals(sc))))
    c_anat = (sc / (rho + 1e-8)).astype(np.float32)
    lengths = np.where(sc > 0.0, np.maximum(10.0, 1.25 * dist), 0.0).astype(np.float32)
    mirror_idx = _compute_mirror_idx(ras)
    np.savez_compressed(
        dst,
        c_anat=c_anat,
        sc_raw=sc.astype(np.float32),
        lengths=lengths,
        ras_17=ras,
        labels_17=np.array(labels),
        perm_7_to_17=np.arange(100, dtype=np.int32),
        mirror_idx=mirror_idx,
        rho=np.array(rho, dtype=np.float32),
    )
    monkeypatch.setenv("TVB_SCHAEFER100_NPZ", str(dst))
    return str(dst)


def _available_backends() -> list[str]:
    if not train_backend.is_available():
        return []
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


def test_zero_jax_import_all_vsearch_modules():
    code = """
import sys
import tvb.simulator.active.vsearch as vs
_ = (vs.empirical_bridge, vs.forward_monitors)
import tvb.simulator.active.vsearch.empirical_bridge
import tvb.simulator.active.vsearch.forward_monitors
import tvb.simulator.active.vsearch.schaefer100
import tvb.simulator.backend.cpp.train_backend
assert "jax" not in sys.modules, "jax unexpectedly imported at module load"
assert "optax" not in sys.modules, "optax unexpectedly imported at module load"
b = vs.generate_array_search_batch_np(42, batch_size=4, set_size=9, search_mode="conjunction")
assert b.images.shape == (4, 128, 128, 3) and b.task_ids.tolist() == [1] * 4
assert "jax" not in sys.modules
print("ZERO_JAX_IMPORT_OK")
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "ZERO_JAX_IMPORT_OK" in res.stdout


def test_schaefer100_mirror_and_symmetric_motor_invariants(monkeypatch, tmp_path):
    from tvb.simulator.active.vsearch.agent import (
        S100_L_CCA,
        S100_L_FEF,
        S100_L_PCIP,
        S100_L_PFC,
        S100_L_TCI,
        S100_L_V1,
        S100_R_CCA,
        S100_R_FEF,
        S100_R_PCIP,
        S100_R_PFC,
        S100_R_TCI,
        S100_R_V1,
        default_visual_search_hp,
    )
    from tvb.simulator.active.vsearch.schaefer100 import (
        load_schaefer100_connectome_np,
        load_schaefer100_mirror_np,
    )

    # 1. Offline mirror lookup with empty cache dir must succeed with zero network calls
    monkeypatch.setenv("TVB_CACHE_DIR", str(tmp_path / "empty_cache"))
    monkeypatch.delenv("TVB_SCHAEFER100_NPZ", raising=False)
    mirror_offline = load_schaefer100_mirror_np()
    assert mirror_offline.shape == (100,)
    assert np.all(mirror_offline[:50] >= 50)
    assert np.all(mirror_offline[50:] < 50)

    # 2. Cached Schaefer-100 connectome fixture + symmetric motor initialization
    _ensure_offline_schaefer100_fixture(monkeypatch, tmp_path)
    c100, l100, labels, mirror = load_schaefer100_connectome_np(sym_deg_normalize=True)
    assert c100.shape == (100, 100)
    assert l100.shape == (100, 100)
    assert mirror.shape == (100,)
    assert len(labels) == 100
    assert np.allclose(np.diag(c100), 0.0)
    assert np.all(c100 >= 0.0)

    mirror_loaded = load_schaefer100_mirror_np()
    assert np.array_equal(mirror, mirror_loaded)
    assert np.array_equal(mirror, mirror_offline)
    assert np.all(mirror[:50] >= 50)
    assert np.all(mirror[50:] < 50)
    for l_i, r_i in (
        (S100_L_V1, S100_R_V1),
        (S100_L_TCI, S100_R_TCI),
        (S100_L_PCIP, S100_R_PCIP),
        (S100_L_FEF, S100_R_FEF),
        (S100_L_CCA, S100_R_CCA),
        (S100_L_PFC, S100_R_PFC),
    ):
        assert mirror[l_i] == r_i and mirror[r_i] == l_i

    if not train_backend.is_available():
        return
    hp = default_visual_search_hp(
        n_regions=100,
        n_tasks=2,
        n_classes=2,
        steps_per_token=4,
        bilateral_mode=True,
        symmetric_motor=True,
        atlas_mode="schaefer100",
        per_region_weights=True,
        d_k=4,
        d_v=4,
        d_model=8,
        n_heads=2,
    )
    params, _, _ = train_backend.init_visual_search_np(
        hp, seed=11, connectome_weights=c100, connectome_lengths=l100
    )
    mir_rh = mirror[50:]
    assert np.allclose(params.core.W_Q[50:], params.core.W_Q[mir_rh], atol=1e-6)
    assert np.allclose(params.core.W_K[50:], params.core.W_K[mir_rh], atol=1e-6)
    assert np.allclose(params.core.W_V[50:], params.core.W_V[mir_rh], atol=1e-6)
    assert np.allclose(params.core.W_Y[50:], params.core.W_Y[mir_rh], atol=1e-6)
    assert np.allclose(
        params.head_saccade_w[8:],
        np.stack([-params.head_saccade_w[:8, 0], params.head_saccade_w[:8, 1]], axis=-1),
        atol=1e-6,
    )


def test_analytical_vjp_parity_vs_jax_grad():
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    from tvb.simulator.active.vsearch.agent import default_visual_search_hp, sample_connectome_jax
    from tvb.simulator.active.vsearch.empirical_bridge import (
        deterministic_connectome_vjp_np,
        fc_spectrum_vjp_np,
        predict_differentiable_rt,
        predict_differentiable_rt_vjp,
        readout_step_logits_and_vjp_np,
        simulate_continuous_run_bold,
        simulate_continuous_run_bold_vjp,
    )
    from tvb.simulator.active.vsearch.forward_monitors import (
        compute_bold_drive,
        compute_bold_drive_vjp,
        compute_erp_dipole,
        compute_erp_dipole_vjp,
        compute_evoked_bold_drive,
        compute_evoked_bold_drive_vjp,
    )
    from tvb.simulator.active.vsearch.train import _readout_step_logits

    rng = np.random.default_rng(123)

    # 1. ERP & BOLD drives
    T, N, D, H = 8, 12, 8, 2
    x = rng.standard_normal((T, N, D)).astype(np.float32) * 0.4
    y = rng.standard_normal((T, N, D)).astype(np.float32) * 0.4
    s = np.abs(rng.standard_normal((T, N, H)).astype(np.float32)) * 0.2 + 0.05
    w_erp = rng.standard_normal((T, N)).astype(np.float32)
    w_bld = rng.standard_normal((T, N)).astype(np.float32)

    gx_np, gy_np, gs_np = compute_erp_dipole_vjp(x, y, s, w_erp)
    gx_j, gy_j, gs_j = jax.grad(
        lambda x_, y_, s_: jnp.sum(jnp.asarray(w_erp) * compute_erp_dipole(x_, y_, s_)), argnums=(0, 1, 2)
    )(jnp.asarray(x), jnp.asarray(y), jnp.asarray(s))
    assert np.allclose(gx_np, gx_j, atol=1e-5, rtol=1e-5)
    assert np.allclose(gy_np, gy_j, atol=1e-5, rtol=1e-5)
    assert np.allclose(gs_np, gs_j, atol=1e-5, rtol=1e-5)

    bx_np, by_np, bs_np = compute_bold_drive_vjp(x, y, s, w_bld, mode="metabolic")
    bx_j, by_j, bs_j = jax.grad(
        lambda x_, y_, s_: jnp.sum(jnp.asarray(w_bld) * compute_bold_drive(x_, y_, s_, mode="metabolic")),
        argnums=(0, 1, 2),
    )(jnp.asarray(x), jnp.asarray(y), jnp.asarray(s))
    assert np.allclose(bx_np, bx_j, atol=1e-5, rtol=1e-5)
    assert np.allclose(by_np, by_j, atol=1e-5, rtol=1e-5)
    assert np.allclose(bs_np, bs_j, atol=1e-5, rtol=1e-5)

    ex_np, ey_np, es_np = compute_evoked_bold_drive_vjp(x, y, s, w_bld)
    ex_j, ey_j, es_j = jax.grad(
        lambda x_, y_, s_: jnp.sum(jnp.asarray(w_bld) * compute_evoked_bold_drive(x_, y_, s_, mode="metabolic")),
        argnums=(0, 1, 2),
    )(jnp.asarray(x), jnp.asarray(y), jnp.asarray(s))
    assert np.allclose(ex_np, ex_j, atol=1e-5, rtol=1e-5)
    assert np.allclose(ey_np, ey_j, atol=1e-5, rtol=1e-5)
    assert np.allclose(es_np, es_j, atol=1e-5, rtol=1e-5)

    for bmode in ("metabolic", "surprise_only", "firing_only"):
        jx_m, jy_m, js_m = compute_evoked_bold_drive_vjp(x, y, s, w_bld, mode=bmode)
        rx_j, ry_j, rs_j = jax.grad(
            lambda x_, y_, s_: jnp.sum(jnp.asarray(w_bld) * compute_evoked_bold_drive(x_, y_, s_, mode=bmode)),
            argnums=(0, 1, 2),
        )(jnp.asarray(x), jnp.asarray(y), jnp.asarray(s))
        assert np.allclose(jx_m, rx_j, atol=1e-5, rtol=1e-5)
        assert np.allclose(jy_m, ry_j, atol=1e-5, rtol=1e-5)
        assert np.allclose(js_m, rs_j, atol=1e-5, rtol=1e-5)

    # 2. Continuous BOLD + Tonic Resolvent + FC + GLM VJP
    n_c, n_t, n_r, n_o, n_steps, n_vols, k_glm = 4, 2, 6, 8, 30, 10, 2
    cd = np.abs(rng.standard_normal((n_c, n_r)).astype(np.float32)) * 0.4 + 0.1
    rd = np.full((n_r,), 0.15, dtype=np.float32)
    td = np.abs(rng.standard_normal((n_t, n_r)).astype(np.float32)) * 0.3 + 0.1
    ce = np.abs(rng.standard_normal((n_r, n_r)).astype(np.float32)) * 0.1
    np.fill_diagonal(ce, 0.0)
    P = np.abs(rng.standard_normal((n_o, n_r)).astype(np.float32))
    P /= P.sum(axis=1, keepdims=True)
    nz = rng.standard_normal((n_steps, n_r)).astype(np.float32) * 0.05
    sched = np.tile(np.array([-1, 0, -1, 1, 2, -1], dtype=np.int32), 5)
    blk = np.concatenate([np.full(15, 0, dtype=np.int32), np.full(15, 1, dtype=np.int32)])
    F_f = np.eye(n_vols, dtype=np.float32)
    X_g = rng.standard_normal((n_vols, k_glm)).astype(np.float32)
    d_fc = rng.standard_normal((n_o, n_o)).astype(np.float32) * 0.1
    d_glm = rng.standard_normal((n_o, k_glm)).astype(np.float32) * 0.2
    d_r1 = 0.4

    fwd_np, gr_np = simulate_continuous_run_bold_vjp(
        cd, sched, rd, nz, 0.5, 1.5, P,
        d_fc_100=d_fc, d_glm_betas_100=d_glm, d_r1_frac=d_r1,
        F_filter=F_f, X_glm=X_g, warmup_steps=3, c_eff_76=ce,
        block_schedule_idx=blk, tonic_drives_76=td, drive_tau_s=1.8, resolvent_order=3, g_sar=0.58, deg_floor=1e-2,
        compute_vjp=True,
    )

    def _bold_loss(cd_, rd_, td_, ce_, P_):
        o = simulate_continuous_run_bold(
            cd_, jnp.asarray(sched), rd_, jnp.asarray(nz), 0.5, 1.5, P_,
            F_filter=jnp.asarray(F_f), X_glm=jnp.asarray(X_g), warmup_steps=3, c_eff_76=ce_,
            block_schedule_idx=jnp.asarray(blk), tonic_drives_76=td_, drive_tau_s=1.8, resolvent_order=3, g_sar=0.58, deg_floor=1e-2,
        )
        return (
            jnp.sum(jnp.asarray(d_fc) * o["fc_100"])
            + jnp.sum(jnp.asarray(d_glm) * o["glm_betas_100"])
            + jnp.asarray(d_r1, dtype=jnp.float32) * o["r1_frac"]
        ), o

    (grads_j), out_j = jax.grad(_bold_loss, argnums=(0, 1, 2, 3, 4), has_aux=True)(
        jnp.asarray(cd), jnp.asarray(rd), jnp.asarray(td), jnp.asarray(ce), jnp.asarray(P)
    )
    assert np.allclose(fwd_np["fc_100"], out_j["fc_100"], atol=1e-4, rtol=1e-4)
    assert np.allclose(fwd_np["glm_betas_100"], out_j["glm_betas_100"], atol=1e-4, rtol=1e-4)
    assert np.allclose(gr_np["d_cond_drives_76"], grads_j[0], atol=1e-4, rtol=1e-4)
    assert np.allclose(gr_np["d_rest_drive_76"], grads_j[1], atol=1e-4, rtol=1e-4)
    assert np.allclose(gr_np["d_tonic_drives_76"], grads_j[2], atol=1e-4, rtol=1e-4)
    assert np.allclose(gr_np["d_c_eff_76"], grads_j[3], atol=1e-4, rtol=1e-4)
    assert np.allclose(gr_np["d_P_100_76"], grads_j[4], atol=1e-4, rtol=1e-4)

    # 3. RT VJP & FC spectrum VJP
    probs = jax.nn.softmax(rng.standard_normal((5, 4, 3)).astype(np.float32), axis=-1)
    g_rt = rng.standard_normal((5,)).astype(np.float32)
    dp_np = predict_differentiable_rt_vjp(np.asarray(probs), g_rt, t0_s=0.31, dt_fix_s=0.16, thresh=0.74)
    dp_j = jax.grad(lambda p: jnp.sum(jnp.asarray(g_rt) * predict_differentiable_rt(p, t0_s=0.31, dt_fix_s=0.16, thresh=0.74)))(probs)
    assert np.allclose(dp_np, dp_j, atol=1e-5, rtol=1e-5)

    A = rng.standard_normal((6, 6)).astype(np.float32) * 0.2
    fc_sym = 0.5 * (A + A.T)
    np.fill_diagonal(fc_sym, 1.0)
    r1_np, _, d_fc_eig_np = fc_spectrum_vjp_np(fc_sym, g_r1=1.3)

    def _eig_r1_j(m):
        ev = jnp.maximum(jnp.linalg.eigvalsh(0.5 * (m + m.T)), 1e-6)
        return 1.3 * (ev[-1] / jnp.sum(ev))

    r1_j, g_eig_j = jax.value_and_grad(_eig_r1_j)(jnp.asarray(fc_sym))
    assert np.isclose(1.3 * r1_np, float(r1_j), atol=1e-5)
    assert np.allclose(d_fc_eig_np, g_eig_j, atol=1e-5, rtol=1e-5)

    # 4. Deterministic connectome VJP + step logit readout VJP
    c_anat = np.abs(rng.standard_normal((76, 76)).astype(np.float32)) * 0.1
    l_anat = np.ones((76, 76), dtype=np.float32) * 10.0
    np.fill_diagonal(c_anat, 0.0)
    hp = default_visual_search_hp(
        n_regions=76, n_tasks=2, n_classes=2, steps_per_token=4, bilateral_mode=True, symmetric_motor=True,
        per_region_weights=False, d_k=4, d_v=4, d_model=8, n_heads=2,
    )
    prm_np, _, _ = train_backend.init_visual_search_np(hp, seed=7, connectome_weights=c_anat, connectome_lengths=l_anat)
    prm_j = jax.tree_util.tree_map(jnp.asarray, prm_np)
    d_ce = rng.standard_normal((76, 76)).astype(np.float32)
    d_mu_np = deterministic_connectome_vjp_np(prm_np, hp, d_ce, new_edge_scale_override=0.20)
    d_mu_j = jax.grad(
        lambda p: jnp.sum(jnp.asarray(d_ce) * sample_connectome_jax(p, hp, None, 1, deterministic=True, new_edge_scale_override=0.20)[0][0])
    )(prm_j).conn_mu
    assert np.allclose(d_mu_np, d_mu_j, atol=1e-5, rtol=1e-5)

    y_st = rng.standard_normal((3, 5, 76, 8)).astype(np.float32)
    g_lo = rng.standard_normal((3, 5, 2)).astype(np.float32)
    lo_np, lo_vjp = readout_step_logits_and_vjp_np(prm_np, hp, y_st, g_logits=g_lo)
    assert lo_vjp is not None
    _, (g_prm_j, dy_j) = jax.value_and_grad(
        lambda p, y_: jnp.sum(jnp.asarray(g_lo) * _readout_step_logits(p, hp, y_)), argnums=(0, 1)
    )(prm_j, jnp.asarray(y_st))
    # Verify forward & backward against JAX
    lo_ref = _readout_step_logits(prm_j, hp, jnp.asarray(y_st))
    assert np.allclose(lo_np, lo_ref, atol=1e-5, rtol=1e-5)
    assert np.allclose(lo_vjp["dy_steps"], dy_j, atol=1e-4, rtol=1e-4)
    assert np.allclose(lo_vjp["d_head_answer_w"], g_prm_j.head_answer_w, atol=1e-4, rtol=1e-4)
    assert np.allclose(lo_vjp["d_head_answer_b"], g_prm_j.head_answer_b, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("backend", TEST_BACKENDS)
def test_cpp_segments_parity_all_new_features(monkeypatch, tmp_path, backend: str):
    if not train_backend.is_available():
        pytest.skip("_cpp_train not built")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    from tvb.simulator.active.vsearch.agent import (
        default_visual_search_hp,
        jax_agent_step,
        jax_extract_patches,
        make_causal_lags_np,
        make_fresh_state,
        sample_connectome_jax,
    )
    from tvb.simulator.active.vsearch.schaefer100 import load_schaefer100_connectome_np

    _ensure_offline_schaefer100_fixture(monkeypatch, tmp_path)
    c100, l100, _, _ = load_schaefer100_connectome_np(sym_deg_normalize=True)
    hp = default_visual_search_hp(
        n_regions=100, n_tasks=2, n_classes=3, steps_per_token=3, d_k=4, d_v=4, d_model=8, n_heads=2,
        per_region_weights=True, act="tanh", bilateral_mode=True, symmetric_motor=True,
        use_periph_radial=True, use_topdown_gain=True, freeze_kv=False, ior_suppression=2.5,
        timescale_mode="hierarchical", atlas_mode="schaefer100",
    )
    lags, _ = make_causal_lags_np(l100, dt=float(hp.mhsa.dt), v_c=float(hp.mhsa.v_c))
    p_np, st_np, _ = train_backend.init_visual_search_np(
        hp, seed=42, connectome_weights=c100, connectome_lengths=l100
    )

    rng = np.random.default_rng(77)
    B, F, K_on, K_off, GG = 2, 2, 3, 2, int(hp.periph_grid) ** 2
    imgs = rng.uniform(0.0, 1.0, size=(3, 128, 128, 3)).astype(np.float32)
    seg_idx = np.array([[0, 2], [-1, -1]], dtype=np.int32)
    seg_pos = rng.uniform(-0.5, 0.5, size=(F, B, 2)).astype(np.float32)
    seg_tid = np.array([[0, 1], [0, 1]], dtype=np.int32)
    seg_vis = rng.uniform(0.0, 1.0, size=(F, B, GG)).astype(np.float32)
    seg_cue = np.array([1.0, 0.45], dtype=np.float32)
    seg_K = np.array([K_on, K_off], dtype=np.int32)
    T_tot = K_on + K_off
    cn = rng.standard_normal((T_tot, B, 100, 8)).astype(np.float32) * 0.03
    lesion = np.ones((100,), dtype=np.float32)
    lesion[5] = 0.0
    lesion[53] = 0.0

    tr = train_backend.CppVisualSearchTrainer(p_np, hp, lags, backend=backend)
    tr.set_connectome_schedule(float(hp.prior_new_mean), 0.20)
    tr.set_lesion_mask(lesion)

    with pytest.raises(ValueError, match="128"):
        tr.forward_segments(
            np.zeros((3, 64, 64, 3), dtype=np.float32), seg_idx, seg_pos, seg_tid, seg_vis, seg_cue
        )

    # Part A: Cross-backend C++ parity (variable seg_K + cort_noise) vs cpu-openmp
    lo_v, sa_v, va_v, kl_v, x_v, y_v, s_v = tr.forward_segments(
        imgs, seg_idx, seg_pos, seg_tid, seg_vis, seg_cue, seg_K=seg_K, eps_conn=None, cort_noise=cn, want_traces=True
    )
    d_lo_v = rng.standard_normal(lo_v.shape).astype(np.float32)
    dx_v = rng.standard_normal(x_v.shape).astype(np.float32) * 0.1
    g_v = tr.backward_segments(d_logits=d_lo_v, dx_tr=dx_v, kl_weight=1e-3)
    if backend != "cpu-openmp":
        tr_cpu = train_backend.CppVisualSearchTrainer(p_np, hp, lags, backend="cpu-openmp")
        tr_cpu.set_connectome_schedule(float(hp.prior_new_mean), 0.20)
        tr_cpu.set_lesion_mask(lesion)
        lo_r, sa_r, va_r, kl_r, x_r, y_r, s_r = tr_cpu.forward_segments(
            imgs, seg_idx, seg_pos, seg_tid, seg_vis, seg_cue, seg_K=seg_K, eps_conn=None, cort_noise=cn, want_traces=True
        )
        g_r = tr_cpu.backward_segments(d_logits=d_lo_v, dx_tr=dx_v, kl_weight=1e-3)
        assert np.allclose(lo_v, lo_r, atol=1e-5, rtol=1e-5)
        assert np.allclose(sa_v, sa_r, atol=1e-5, rtol=1e-5)
        assert np.allclose(va_v, va_r, atol=1e-5, rtol=1e-5)
        assert np.isclose(kl_v, kl_r, atol=1e-5)
        assert np.allclose(x_v, x_r, atol=1e-5, rtol=1e-5)
        assert np.allclose(y_v, y_r, atol=1e-5, rtol=1e-5)
        assert np.allclose(s_v, s_r, atol=1e-5, rtol=1e-5)
        for field in ("W_Q", "W_K", "W_V", "W_Y"):
            assert np.allclose(getattr(g_v.core, field), getattr(g_r.core, field), atol=1e-5, rtol=1e-5)

    # Part B: C++ (seg_K=None, blank=-1, lesion, schaefer100, tanh, ior=2.5, n_classes=3) vs jax.grad
    lo_c, sa_c, va_c, kl_c, x_c, y_c, s_c = tr.forward_segments(
        imgs, seg_idx, seg_pos, seg_tid, seg_vis, seg_cue, seg_K=None, eps_conn=None, cort_noise=None, want_traces=True
    )
    d_lo = rng.standard_normal(lo_c.shape).astype(np.float32)
    dx_tr = rng.standard_normal(x_c.shape).astype(np.float32) * 0.1
    g_cpp = tr.backward_segments(d_logits=d_lo, dx_tr=dx_tr, kl_weight=1e-3)

    # Verify set_frozen_slots skips frozen parameters cleanly during optimizer step
    tr.set_frozen_slots(["head_answer_w", "head_saccade_w"])
    p_before = tr.get_params()
    tr.zero_grad_accum()
    tr.scale_and_commit_last_bwd(1.0, 0.0)
    tr.step_adam_from_accum(1e-3, 1)
    p_after = tr.get_params()
    assert np.array_equal(p_before.head_answer_w, p_after.head_answer_w)
    assert np.array_equal(p_before.head_saccade_w, p_after.head_saccade_w)

    p_j = jax.tree_util.tree_map(jnp.asarray, p_np)
    st_j = make_fresh_state(jax.tree_util.tree_map(jnp.asarray, st_np), B)
    zero_img = jnp.zeros((1, 128, 128, 3), dtype=jnp.float32)
    imgs_j = jnp.asarray(imgs)

    def _jax_loss(prm):
        c_b, kl_j = sample_connectome_jax(prm, hp, None, B, deterministic=True, new_edge_scale_override=0.20)
        lo_l, sa_l, x_l, y_l, s_l = [], [], [], [], []
        st = st_j
        for f in range(F):
            im_f = jnp.stack([imgs_j[int(seg_idx[f, b])] if seg_idx[f, b] >= 0 else zero_img[0] for b in range(B)], axis=0)
            pos_f = jnp.asarray(seg_pos[f])
            pat_f = jax_extract_patches(im_f, pos_f, hp.patch_size)
            st, (lo_f, sa_f, _, sp_f), (xt_f, yt_f) = jax_agent_step(
                prm, st, im_f, pat_f, pos_f, jnp.asarray(seg_tid[f]), c_b, jnp.asarray(lags), hp,
                visited_mask=jnp.asarray(seg_vis[f]).reshape(B, hp.periph_grid, hp.periph_grid, 1),
                cue_scale=float(seg_cue[f]),
                lesion_mask=jnp.asarray(lesion), return_traces=True,
            )
            lo_l.append(lo_f)
            sa_l.append(sa_f)
            x_l.append(jnp.transpose(xt_f, (1, 0, 2, 3)))
            y_l.append(jnp.transpose(yt_f, (1, 0, 2, 3)))
            s_l.append(jnp.transpose(sp_f, (1, 0, 2, 3)))
        lo_arr = jnp.stack(lo_l, axis=0)
        x_arr = jnp.concatenate(x_l, axis=0)
        loss = jnp.sum(jnp.asarray(d_lo) * lo_arr) + jnp.sum(jnp.asarray(dx_tr) * x_arr) + 1e-3 * kl_j
        return loss, (lo_arr, jnp.stack(sa_l, axis=0), x_arr, jnp.concatenate(y_l, axis=0), jnp.concatenate(s_l, axis=0), kl_j)

    g_j, (lo_ref, sa_ref, x_ref, y_ref, s_ref, kl_ref) = jax.grad(_jax_loss, has_aux=True)(p_j)
    assert np.allclose(lo_c, lo_ref, atol=1e-4, rtol=1e-4)
    assert np.allclose(sa_c, sa_ref, atol=1e-4, rtol=1e-4)
    assert np.allclose(x_c, x_ref, atol=1e-4, rtol=1e-4)
    assert np.allclose(y_c, y_ref, atol=1e-4, rtol=1e-4)
    assert np.allclose(s_c, s_ref, atol=1e-4, rtol=1e-4)
    assert np.isclose(kl_c, float(kl_ref), atol=1e-4)
    for field in ("W_Q", "W_K", "W_V", "W_Y"):
        assert np.allclose(getattr(g_cpp.core, field), getattr(g_j.core, field), atol=5e-4, rtol=1e-3)
    for field in ("fovea_conv1_w", "periph_conv_w", "head_answer_w", "conn_mu"):
        assert np.allclose(getattr(g_cpp, field), getattr(g_j, field), atol=5e-4, rtol=1e-3)


def test_cpp_session_wm_and_per_item_cue_scale_zero_jax():
    if not train_backend.is_available():
        pytest.skip("_cpp_train not built")
    code = """
import sys
import numpy as np
from tvb.simulator.active.vsearch.agent import (
    VisualSearchCppSession, default_visual_search_hp, load_right_connectome, make_causal_lags_np
)
from tvb.simulator.backend.cpp.train_backend import init_visual_search_np
c76, l76, _ = load_right_connectome(76)
hp = default_visual_search_hp(
    n_regions=76, n_tasks=2, n_classes=2, steps_per_token=4, d_k=4, d_v=4, d_model=8, n_heads=2,
    per_region_weights=False, bilateral_mode=True, symmetric_motor=True,
)
lags, _ = make_causal_lags_np(l76, float(hp.mhsa.dt), float(hp.mhsa.v_c))
params, _, _ = init_visual_search_np(hp, seed=19, connectome_weights=c76, connectome_lengths=l76)
imgs = np.ones((2, 128, 128, 3), dtype=np.float32) * 0.5
pos = np.zeros((2, 2), dtype=np.float32)
tids = np.array([0, 1], dtype=np.int32)
cue = np.array([[0.2], [1.2]], dtype=np.float32)
with VisualSearchCppSession(params, hp, batch_size=2, enable_eeg=False, enable_bold=False) as sess:
    (lo, sa, _, _), _, (xt, yt) = sess.step_fixation(imgs, pos, tids, cue_scale=cue, return_traces=True, drain_monitors=False)
    m_mat = sess.simulator._cpp_session.get_state(slice_svars=sess.model.m_slice)
    assert np.isfinite(lo).all() and np.isfinite(sa).all() and np.linalg.norm(m_mat) > 0.0
    assert not np.allclose(lo[0], lo[1])
assert "jax" not in sys.modules
print("CPP_SESSION_WM_ZERO_JAX_OK")
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "CPP_SESSION_WM_ZERO_JAX_OK" in res.stdout


@pytest.mark.parametrize("backend", TEST_BACKENDS)
def test_fractional_lesion_mask_multi_segment_parity_and_session_validation(monkeypatch, tmp_path, backend: str):
    if not train_backend.is_available():
        pytest.skip("_cpp_train not built")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    from tvb.simulator.active.vsearch.agent import (
        VisualSearchCppSession,
        default_visual_search_hp,
        jax_agent_step,
        jax_extract_patches,
        make_causal_lags_np,
        make_fresh_state,
        sample_connectome_jax,
    )
    from tvb.simulator.active.vsearch.schaefer100 import load_schaefer100_connectome_np

    _ensure_offline_schaefer100_fixture(monkeypatch, tmp_path)
    c100, l100, _, _ = load_schaefer100_connectome_np(sym_deg_normalize=True)
    hp = default_visual_search_hp(
        n_regions=100, n_tasks=2, n_classes=3, steps_per_token=3, d_k=4, d_v=4, d_model=8, n_heads=2,
        per_region_weights=False, act="tanh", bilateral_mode=True, symmetric_motor=True,
        use_periph_radial=True, use_topdown_gain=True, freeze_kv=False, timescale_mode="hierarchical",
        atlas_mode="schaefer100",
    )
    lags, _ = make_causal_lags_np(l100, dt=float(hp.mhsa.dt), v_c=float(hp.mhsa.v_c))
    p_np, st_np, _ = train_backend.init_visual_search_np(
        hp, seed=71, connectome_weights=c100, connectome_lengths=l100
    )

    lesion = np.ones((100,), dtype=np.float32)
    lesion[5] = 0.0
    lesion[53] = 0.5
    rng = np.random.default_rng(701)
    B, F, GG = 2, 2, int(hp.periph_grid) ** 2
    imgs = rng.uniform(0.0, 1.0, size=(B, 128, 128, 3)).astype(np.float32)
    seg_idx = np.array([[0, 1], [1, 0]], dtype=np.int32)
    seg_pos = rng.uniform(-0.4, 0.4, size=(F, B, 2)).astype(np.float32)
    seg_tid = np.array([[0, 1], [1, 0]], dtype=np.int32)
    seg_vis = rng.uniform(0.0, 1.0, size=(F, B, GG)).astype(np.float32)
    seg_cue = np.array([1.0, 0.6], dtype=np.float32)

    tr = train_backend.CppVisualSearchTrainer(p_np, hp, lags, backend=backend)
    tr.set_connectome_schedule(float(hp.prior_new_mean), 0.20)
    tr.set_lesion_mask(lesion)
    lo_c, sa_c, _, _, x_c, _, _ = tr.forward_segments(
        imgs, seg_idx, seg_pos, seg_tid, seg_vis, seg_cue, want_traces=True
    )
    d_lo = rng.standard_normal(lo_c.shape).astype(np.float32)
    dx_tr = rng.standard_normal(x_c.shape).astype(np.float32) * 0.1
    g_cpp = tr.backward_segments(d_logits=d_lo, dx_tr=dx_tr, kl_weight=1e-3)

    p_j = jax.tree_util.tree_map(jnp.asarray, p_np)
    st_j = make_fresh_state(jax.tree_util.tree_map(jnp.asarray, st_np), B)
    imgs_j = jnp.asarray(imgs)

    def _jax_loss(prm):
        c_b, kl_j = sample_connectome_jax(prm, hp, None, B, deterministic=True, new_edge_scale_override=0.20)
        lo_l, sa_l, x_l = [], [], []
        st = st_j
        for f in range(F):
            im_f = imgs_j[jnp.asarray(seg_idx[f])]
            pos_f = jnp.asarray(seg_pos[f])
            pat_f = jax_extract_patches(im_f, pos_f, hp.patch_size)
            st, (lo_f, sa_f, _, _), (xt_f, _) = jax_agent_step(
                prm, st, im_f, pat_f, pos_f, jnp.asarray(seg_tid[f]), c_b, jnp.asarray(lags), hp,
                visited_mask=jnp.asarray(seg_vis[f]).reshape(B, hp.periph_grid, hp.periph_grid, 1),
                cue_scale=float(seg_cue[f]), lesion_mask=jnp.asarray(lesion), return_traces=True,
            )
            lo_l.append(lo_f)
            sa_l.append(sa_f)
            x_l.append(jnp.transpose(xt_f, (1, 0, 2, 3)))
        lo_arr = jnp.stack(lo_l, axis=0)
        x_arr = jnp.concatenate(x_l, axis=0)
        return jnp.sum(jnp.asarray(d_lo) * lo_arr) + jnp.sum(jnp.asarray(dx_tr) * x_arr) + 1e-3 * kl_j, (lo_arr, jnp.stack(sa_l, axis=0))

    g_j, (lo_ref, sa_ref) = jax.grad(_jax_loss, has_aux=True)(p_j)
    assert np.allclose(lo_c, lo_ref, atol=1e-4, rtol=1e-4)
    assert np.allclose(sa_c, sa_ref, atol=1e-4, rtol=1e-4)
    for field in ("W_Q", "W_K", "W_V", "W_Y"):
        assert np.allclose(getattr(g_cpp.core, field), getattr(g_j.core, field), atol=5e-4, rtol=1e-3)
    for field in ("fovea_conv1_w", "periph_conv_w", "head_answer_w", "conn_mu"):
        assert np.allclose(getattr(g_cpp, field), getattr(g_j, field), atol=5e-4, rtol=1e-3)

    if backend == "cpu-openmp":
        with VisualSearchCppSession(p_np, hp, batch_size=2, enable_eeg=False, enable_bold=False) as sess:
            with pytest.raises(ValueError, match="binary"):
                sess.step_fixation(imgs, seg_pos[0], seg_tid[0], lesion_mask=lesion, drain_monitors=False)


def test_dorsal_ior_rollout_parity_traced_lags_and_ce_weights():
    if not train_backend.is_available():
        pytest.skip("_cpp_train not built")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    from tvb.simulator.active.vsearch.agent import (
        default_visual_search_hp,
        load_right_connectome,
        make_causal_lags_np,
        make_fresh_state,
    )
    from tvb.simulator.active.vsearch.empirical_bridge import rollout_active_segments_cpp, softmax_ce_vjp_np
    from tvb.simulator.active.vsearch.evaluate import rollout_cpp_episodes
    from tvb.simulator.active.vsearch.train import make_rollout

    c76, l76, _ = load_right_connectome(76)
    hp = default_visual_search_hp(
        n_regions=76, n_tasks=2, n_classes=3, steps_per_token=4, d_k=4, d_v=4, d_model=8, n_heads=2,
        per_region_weights=False, bilateral_mode=True, symmetric_motor=True,
        use_periph_radial=True, use_topdown_gain=True, ior_suppression=0.92,
    )
    lags, _ = make_causal_lags_np(l76, dt=float(hp.mhsa.dt), v_c=float(hp.mhsa.v_c))
    p_np, st_np, _ = train_backend.init_visual_search_np(
        hp, seed=31, connectome_weights=c76, connectome_lengths=l76
    )

    rng = np.random.default_rng(109)
    B, n_sac = 2, 3
    imgs = rng.uniform(0.0, 1.0, size=(B, 128, 128, 3)).astype(np.float32)
    tids = np.array([0, 1], dtype=np.int32)

    tr = train_backend.CppVisualSearchTrainer(p_np, hp, lags, backend="cpu-openmp", n_threads=2)
    tr.set_connectome_schedule(float(hp.prior_new_mean), 0.20)
    ro_seg = rollout_active_segments_cpp(tr, imgs, tids, n_saccades=n_sac, deterministic=True, eps_conn=None)
    lo_ev, pos_ev, _, _, _ = rollout_cpp_episodes(
        p_np, hp, imgs, tids, n_saccades=n_sac, deterministic=True, deterministic_conn=True, new_edge_scale_override=0.20
    )

    p_j = jax.tree_util.tree_map(jnp.asarray, p_np)
    st_j = make_fresh_state(jax.tree_util.tree_map(jnp.asarray, st_np), B)
    roll_traced = jax.jit(make_rollout(hp, n_saccades=n_sac, deterministic=True))
    lo_j, _, _, pos_j, _, _, _, _ = roll_traced(
        p_j, st_j, jnp.asarray(lags), jnp.asarray(imgs), jnp.asarray(tids), None, new_edge_scale_override=0.20
    )

    np.testing.assert_allclose(ro_seg["logits"], lo_j, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(ro_seg["pos_all"], pos_j, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(lo_ev, lo_j, atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(pos_ev, pos_j, atol=2e-4, rtol=2e-4)

    # Unnormalized weighted softmax CE VJP matches jax.grad(0.30 * mean((tids == 0) * ce))
    logits_np = rng.standard_normal((6, 3)).astype(np.float32)
    lbls_np = np.array([0, 1, 2, 1, 0, 2], dtype=np.int32)
    tids_ce = np.array([0, 1, 0, 0, 1, 0], dtype=np.int32)
    sw = 0.30 * (tids_ce == 0).astype(np.float32)
    loss_np, grad_np = softmax_ce_vjp_np(logits_np, lbls_np, weights=sw, normalize_weights=False)

    def _ce_j(lo):
        oh = jax.nn.one_hot(jnp.asarray(lbls_np), 3)
        return jnp.mean(jnp.asarray(sw) * (-jnp.sum(oh * jax.nn.log_softmax(lo, axis=-1), axis=-1)))

    loss_j, grad_j = jax.value_and_grad(_ce_j)(jnp.asarray(logits_np))
    assert np.isclose(loss_np, float(loss_j), atol=1e-6)
    np.testing.assert_allclose(grad_np, grad_j, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("n_regions,atlas_mode", [(76, "cocomac"), (100, "schaefer100")])
def test_checkpoint_resume_cocomac76_and_schaefer100(monkeypatch, tmp_path, n_regions: int, atlas_mode: str):
    if not train_backend.is_available():
        pytest.skip("_cpp_train not built")
    from tvb.simulator.active.vsearch.agent import (
        default_visual_search_hp,
        load_checkpoint,
        load_right_connectome,
        make_causal_lags_np,
        save_checkpoint,
    )
    from tvb.simulator.active.vsearch.schaefer100 import load_schaefer100_connectome_np

    if atlas_mode == "schaefer100":
        _ensure_offline_schaefer100_fixture(monkeypatch, tmp_path)
        c_mat, l_mat, _, _ = load_schaefer100_connectome_np(sym_deg_normalize=True)
    else:
        c_mat, l_mat, _ = load_right_connectome(76)

    hp = default_visual_search_hp(
        n_regions=n_regions, n_tasks=6, n_classes=2, steps_per_token=3, d_k=4, d_v=4, d_model=8, n_heads=2,
        per_region_weights=False, bilateral_mode=True, symmetric_motor=True, atlas_mode=atlas_mode,
    )
    lags, _ = make_causal_lags_np(l_mat, dt=float(hp.mhsa.dt), v_c=float(hp.mhsa.v_c))
    p_init, _, _ = train_backend.init_visual_search_np(
        hp, seed=13, connectome_weights=c_mat, connectome_lengths=l_mat
    )

    # Verify pickle-free .npz float16 checkpoint round-trip as well
    ckpt_npz = tmp_path / f"ckpt_{n_regions}_f16.npz"
    save_checkpoint(str(ckpt_npz), p_init, hp, lags, extra={"tag": atlas_mode}, dtype="float16")
    p_npz, hp_npz, lags_npz, extra_npz = load_checkpoint(str(ckpt_npz), as_jax=False)
    assert extra_npz["tag"] == atlas_mode
    assert hp_npz.atlas_mode == atlas_mode
    assert p_npz.core.W_Q.dtype == np.float32
    assert np.allclose(p_npz.core.W_Q, p_init.core.W_Q, atol=2e-3, rtol=2e-2)
    assert np.array_equal(lags_npz, lags)

    ckpt = tmp_path / f"ckpt_{n_regions}.pkl"
    save_checkpoint(str(ckpt), p_init, hp, lags)

    p_out, hp_out, lags_out, hist = train_backend.train_visual_search_cpp(
        checkpoint=str(ckpt),
        train_steps=1,
        passive_warmup_steps=0,
        batch_size=2,
        n_saccades=2,
        n_objects=2,
        out_dir=str(tmp_path / f"run_{n_regions}"),
        save_artifacts=False,
        cpp_backend_name="cpu-openmp",
        n_threads=2,
    )
    assert int(hp_out.mhsa.n_regions) == n_regions
    assert lags_out.shape == (n_regions, n_regions)
    assert p_out.conn_mu.shape == (n_regions, n_regions)
    assert len(hist["active"]) >= 1


def test_checkpoint_resume_none_lags_3class_and_bilateral_symmetry(tmp_path):
    if not train_backend.is_available():
        pytest.skip("_cpp_train not built")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    from tvb.simulator.active.vsearch.agent import (
        default_visual_search_hp,
        init_visual_search,
        load_checkpoint,
        load_right_connectome,
        save_checkpoint,
    )

    c76, l76, _ = load_right_connectome(76)
    hp = default_visual_search_hp(
        n_regions=76,
        n_tasks=6,
        n_classes=3,
        steps_per_token=3,
        d_k=4,
        d_v=4,
        d_model=8,
        n_heads=2,
        per_region_weights=False,
        bilateral_mode=True,
        symmetric_motor=True,
        atlas_mode="cocomac",
    )
    p_np, _, _ = train_backend.init_visual_search_np(hp, seed=19, connectome_weights=c76, connectome_lengths=l76)
    p_j, _, _ = init_visual_search(hp, jax.random.PRNGKey(19), jnp.asarray(c76), jnp.asarray(l76))

    d_m = int(hp.mhsa.d_model)
    for prm in (p_np, p_j):
        hs = np.asarray(prm.head_saccade_w)
        np.testing.assert_allclose(hs[d_m:, 0], -hs[:d_m, 0], atol=1e-6)
        np.testing.assert_allclose(hs[d_m:, 1], hs[:d_m, 1], atol=1e-6)

    ckpt_in = tmp_path / "ckpt_none_lags.pkl"
    save_checkpoint(str(ckpt_in), p_np, hp, None, extra={"args": {"target_present_prob": 0.75}})

    run_dir = tmp_path / "resumed_run"
    p_out, hp_out, lags_out, hist = train_backend.train_visual_search_cpp(
        checkpoint=str(ckpt_in),
        train_steps=1,
        passive_warmup_steps=0,
        batch_size=2,
        n_saccades=2,
        n_objects=2,
        out_dir=str(run_dir),
        save_artifacts=True,
        cpp_backend_name="cpu-openmp",
        n_threads=2,
    )
    assert lags_out.shape == (76, 76) and lags_out.dtype == np.int32
    assert int(hp_out.n_classes) == 3
    assert len(hist["active"]) >= 1
    _, _, _, saved_extra = load_checkpoint(str(run_dir / "checkpoint.pkl"), as_jax=False)
    assert saved_extra["args"]["target_present_prob"] == pytest.approx(0.75)
