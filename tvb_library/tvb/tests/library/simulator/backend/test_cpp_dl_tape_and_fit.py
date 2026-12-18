# -*- coding: utf-8 -*-
"""Stage 3 tests for 20-op DL WGSL tape, reverse-mode VJP, CT-MHSA prep, and CRN FC/FCD fit."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.simulator import integrators, models, noise
from tvb.simulator.backend.cpp import dl
from tvb.simulator.backend.cpp.dl import cpu as dl_cpu, ops as O
from tvb.simulator.mosaic import IntraProjection, NetworkSet, Subnetwork, coupling as mc

_CPP = pytest.importorskip("tvb.simulator.backend.cpp._cpp")


def _gpu_dl_devices() -> list[str]:
    return [d for d in dl.available_dl_backends() if d != "cpu"]


def _loss_grad_from_tape(tape, init_override: dict[int, float] | None = None, *, dtype=np.float64):
    arena = np.zeros(max(1, int(tape.sim_total)), dtype=dtype)
    if tape.sim_init.size:
        arena[: tape.sim_init.size] = tape.sim_init
    if init_override:
        for k, v in init_override.items():
            arena[int(k)] = v
    mf = np.zeros(max(1, int(tape.mf_total)), dtype=dtype)
    out = np.zeros(max(1, int(tape.out_total)), dtype=dtype)
    static = np.asarray(tape.static, dtype=dtype)
    dl_cpu.run_cmds(tape.expand(), static, arena, mf, out)
    loss_val = float(out[0])
    grads = {}
    for p in getattr(tape, "meta", {}).get("graph_params", ()):
        if p.grad is not None:
            grads[p.name] = np.array(arena[p.grad.off : p.grad.off + p.grad.size], dtype=np.float64, copy=True)
    return loss_val, grads


def _check_graph_vjp_matches_fd(
    build_fn,
    *,
    eps: float = 1e-5,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    label: str = "",
):
    g, loss, block = build_fn()
    g.log_loss(loss)
    tape = g.build([block] if block else [], 1, store_params=True)
    tape.meta["graph_params"] = list(g.params)

    _, analytical = _loss_grad_from_tape(tape, dtype=np.float64)
    assert analytical, f"{label}: no differentiable parameters found"

    max_rel = 0.0
    for p in g.params:
        an = analytical[p.name].reshape(-1)
        for idx in range(p.size):
            base_val = float(tape.sim_init[p.off + idx])
            l_p, _ = _loss_grad_from_tape(tape, init_override={p.off + idx: base_val + eps})
            l_m, _ = _loss_grad_from_tape(tape, init_override={p.off + idx: base_val - eps})
            fd = (l_p - l_m) / (2.0 * eps)
            err = abs(an[idx] - fd)
            rel = err / max(1.0, abs(fd), abs(an[idx]))
            max_rel = max(max_rel, rel)
            assert np.isclose(an[idx], fd, rtol=rtol, atol=atol), (
                f"{label} param {p.name}[{idx}]: VJP={an[idx]:.8g} vs FD={fd:.8g} (rel={rel:.3e})"
            )
    return max_rel


def _run_op_parity_case(build_fn, gpu_dev: str, *, label: str, add_adam: bool = False):
    g, loss, block = build_fn()
    g.log_loss(loss)
    if add_adam:
        g.adam(lambda _k: 1e-2, wd=1e-4)
    tape = g.build([block] if block else [], 1, store_params=True)
    r_cpu = dl.run_tape(tape, device="cpu")
    r_gpu = dl.run_tape(tape, device=gpu_dev)
    np.testing.assert_allclose(
        r_gpu["out"],
        r_cpu["out"],
        rtol=1e-4,
        atol=1e-4,
        err_msg=f"{label} CPU vs {gpu_dev} out mismatch",
    )
    return tape, r_cpu, r_gpu


def _individual_op_builders():
    rng = np.random.default_rng(101)
    cases = []

    def build_unary():
        g = dl.Graph()
        x = g.param("x", (6,), rng.uniform(0.6, 1.4, 6))
        g.seal()
        y = x
        for kind in (O.U_AFFINE, O.U_TANH, O.U_RELU, O.U_GELU, O.U_SIGMOID, O.U_SILU, O.U_EXP, O.U_LOG, O.U_SQUARE, O.U_SQRT, O.U_SOFTPLUS):
            if kind == O.U_AFFINE:
                y = g.unary(y, kind, alpha=0.65, beta=0.15)
            else:
                y = g.unary(y, kind)
        loss = g.reduce_sum(g.unary(y, O.U_SQUARE), axis=None)
        g.backward(loss)
        return g, loss, {}

    cases.append(("00_unary_all", build_unary))

    def build_binary():
        g = dl.Graph()
        a = g.param("a", (2, 4), rng.uniform(0.8, 1.6, (2, 4)))
        b = g.param("b", (4,), rng.uniform(0.7, 1.3, (4,)))
        g.seal()
        s = g.mul(g.add(a, b, alpha=0.5), g.div(g.sub(a, b, alpha=0.25), b))
        loss = g.reduce_sum(s, axis=None)
        g.backward(loss)
        return g, loss, {}

    cases.append(("01_binary_bcast", build_binary))

    def build_layernorm():
        g = dl.Graph()
        x = g.param("x", (3, 5), rng.normal(0.0, 1.0, (3, 5)))
        gm = g.param("gm", (5,), rng.uniform(0.5, 1.5, (5,)))
        bt = g.param("bt", (5,), rng.normal(0.0, 0.3, (5,)))
        g.seal()
        w = g.data("w", (3, 5))
        y = g.layernorm(x, gm, bt)
        loss = g.reduce_sum(g.mul(y, w), axis=None)
        g.backward(loss)
        return g, loss, {"w": rng.normal(0.0, 1.0, (3, 5)).astype(np.float32)}

    cases.append(("02_03_layernorm", build_layernorm))

    def build_softmax():
        g = dl.Graph()
        x = g.param("x", (3, 4), rng.normal(0.0, 1.0, (3, 4)))
        g.seal()
        w = g.data("w", (3, 4))
        p1 = g.softmax(x, scale=0.75, causal=False)
        p2 = g.softmax(x, scale=1.2, causal=True, seq_q=3)
        loss = g.reduce_sum(g.mul(g.add(p1, p2), w), axis=None)
        g.backward(loss)
        return g, loss, {"w": rng.uniform(0.2, 1.0, (3, 4)).astype(np.float32)}

    cases.append(("04_softmax_causal_and_full", build_softmax))

    def build_matmul():
        g = dl.Graph()
        a = g.param("a", (2, 3, 4), rng.normal(0.0, 0.6, (2, 3, 4)))
        b = g.param("b", (2, 4, 5), rng.normal(0.0, 0.6, (2, 4, 5)))
        bt = g.param("bt", (1, 5, 3), rng.normal(0.0, 0.6, (1, 5, 3)))
        g.seal()
        y = g.matmul(a, b, 3, 5, 4, batch=2)  # (2, 3, 5)
        z = g.matmul(y, bt, 3, 3, 5, batch=2, tB=True, bcast_b=True)  # (2, 3, 3)
        loss = g.reduce_sum(g.unary(z, O.U_SQUARE), axis=None)
        g.backward(loss)
        return g, loss, {}

    cases.append(("05_matmul_batched_tb_bcast", build_matmul))

    def build_rope():
        g = dl.Graph()
        x = g.param("x", (2, 3, 2, 4), rng.normal(0.0, 0.8, (2, 3, 2, 4)))
        g.seal()
        w = g.data("w", (2, 3, 2, 4))
        y = g.rope(x, base_freq=10000.0, t_offset=2)
        loss = g.reduce_sum(g.mul(y, w), axis=None)
        g.backward(loss)
        return g, loss, {"w": rng.normal(0.0, 0.8, (2, 3, 2, 4)).astype(np.float32)}

    cases.append(("06_rope_t_offset", build_rope))

    def build_embedding():
        g = dl.Graph()
        table = g.param("table", (5, 4), rng.normal(0.0, 0.8, (5, 4)))
        g.seal()
        idx = g.data("idx", (3,))
        w = g.data("w", (3, 4))
        emb = g.embedding(table, idx)
        loss = g.reduce_sum(g.mul(emb, w), axis=None)
        g.backward(loss)
        return g, loss, {
            "idx": np.array([1.0, 3.0, 1.0], dtype=np.float32),
            "w": rng.normal(0.0, 0.8, (3, 4)).astype(np.float32),
        }

    cases.append(("07_embedding_gather_scatter", build_embedding))

    def build_xent():
        g = dl.Graph()
        logits = g.param("logits", (4, 5), rng.normal(0.0, 0.9, (4, 5)))
        g.seal()
        labels = g.data("labels", (4,))
        loss = g.xent(logits, labels, weight=0.25)
        g.backward(loss)
        return g, loss, {"labels": np.array([0.0, 2.0, 4.0, 1.0], dtype=np.float32)}

    cases.append(("08_cross_entropy", build_xent))

    def build_reduce_transpose():
        g = dl.Graph()
        x = g.param("x", (2, 3, 4, 2), rng.normal(0.0, 0.8, (2, 3, 4, 2)))
        g.seal()
        w = g.data("w", (2, 3, 2))
        xt = g.transpose(x)  # (2, 4, 3, 2)
        s = g.reduce_sum(xt, axis=1, scale=0.5)  # (2, 3, 2)
        loss = g.reduce_sum(g.mul(s, w), axis=None)
        g.backward(loss)
        return g, loss, {"w": rng.uniform(0.3, 1.0, (2, 3, 2)).astype(np.float32)}

    cases.append(("09_10_reduce_transpose", build_reduce_transpose))

    def build_conv_pool():
        g = dl.Graph()
        x = g.param("x", (2, 2, 4, 4), rng.normal(0.0, 0.5, (2, 2, 4, 4)))
        w = g.param("w", (3, 2, 3, 3), rng.normal(0.0, 0.4, (3, 2, 3, 3)))
        b = g.param("b", (3,), rng.normal(0.0, 0.2, (3,)))
        g.seal()
        bump = g.data("bump", (2, 3, 4, 4))
        c1 = g.conv2d_3x3(x, w, b, stride=1)  # (2, 3, 4, 4)
        p1 = g.maxpool2d_2x2(g.add(c1, bump))  # (2, 3, 2, 2)
        loss = g.reduce_sum(g.unary(p1, O.U_SQUARE), axis=None)
        g.backward(loss)
        return g, loss, {
            "bump": (np.arange(2 * 3 * 4 * 4, dtype=np.float32).reshape(2, 3, 4, 4) * 0.07)
        }

    cases.append(("12_13_conv2d_maxpool2d", build_conv_pool))

    def build_fovea():
        g = dl.Graph()
        H, W = 8, 8
        gx, gy = np.meshgrid(np.linspace(-1.0, 1.0, W), np.linspace(-1.0, 1.0, H))
        base = np.sin(1.9 * gx + 0.4) * np.cos(1.7 * gy - 0.3)
        img_arr = np.stack([np.stack([base, 0.5 * base + 0.2], axis=0) for _ in range(2)], axis=0)
        img = g.param("img", (2, 2, H, W), img_arr)
        gaze = g.param("gaze", (2, 2), np.array([[0.17, -0.23], [-0.14, 0.21]], dtype=np.float32))
        g.seal()
        w = g.data("w", (2, 2, 3, 4))
        fov = g.fovea_polar(img, gaze, n_rings=3, n_rays=4, r_max=0.6, alpha_r=1.0)
        loss = g.reduce_sum(g.mul(fov, w), axis=None)
        g.backward(loss)
        return g, loss, {"w": rng.uniform(0.3, 0.9, (2, 2, 3, 4)).astype(np.float32)}

    cases.append(("14_fovea_polar", build_fovea))

    def build_conn_kl():
        g = dl.Graph()
        mu = g.param("mu", (2, 4), rng.normal(0.1, 0.4, (2, 4)))
        lv = g.param("lv", (2, 4), rng.normal(-0.3, 0.3, (2, 4)))
        g.seal()
        mu0 = g.data("mu0", (2, 4))
        lv0 = g.data("lv0", (2, 4))
        kl = g.conn_kl(mu, lv, mu0=mu0, lv0=lv0, scale=0.2)
        loss = g.reduce_sum(kl, axis=None)
        g.backward(loss)
        return g, loss, {
            "mu0": rng.normal(0.0, 0.2, (2, 4)).astype(np.float32),
            "lv0": rng.normal(-0.1, 0.2, (2, 4)).astype(np.float32),
        }

    cases.append(("15_conn_kl", build_conn_kl))

    def build_hazard_rt():
        g = dl.Graph()
        z = g.param("z", (4, 6), rng.normal(-0.5, 0.6, (4, 6)))
        g.seal()
        obs = g.data("obs", (4, 2))
        nll = g.reduce_sum(g.hazard_nll(z, obs, scale=0.5), axis=None)
        rt = g.reduce_sum(g.expected_rt(z, t0=0.25, dt_rt=0.1), axis=None, scale=0.1)
        loss = g.add(nll, rt)
        g.backward(loss)
        return g, loss, {
            "obs": np.array([[1.0, 0.0], [3.0, 1.0], [-1.0, 0.0], [2.0, 0.0]], dtype=np.float32)
        }

    cases.append(("16_17_hazard_nll_expected_rt", build_hazard_rt))

    def build_rl_lik():
        g = dl.Graph()
        logits = g.param("logits", (3, 4), rng.normal(0.0, 0.7, (3, 4)))
        g.seal()
        act_adv = g.data("act_adv", (3, 2))
        loss = g.reduce_sum(g.rl_lik(logits, act_adv, ent_coef=0.1, scale=0.5), axis=None)
        g.backward(loss)
        return g, loss, {
            "act_adv": np.array([[0.0, 1.2], [2.0, -0.8], [3.0, 0.5]], dtype=np.float32)
        }

    cases.append(("18_rl_lik", build_rl_lik))

    def build_bold_step():
        g = dl.Graph()
        u = g.param("u", (4,), rng.normal(0.05, 0.2, (4,)))
        st0 = g.param("st0", (4, 4), np.tile(np.array([[0.02], [1.03], [1.01], [1.00]], np.float32), (1, 4)))
        g.seal()
        out1 = g.bold_step(st0, dt=0.5, u=u)
        st1 = g.view(out1, 0, (4, 4))
        y1 = g.view(out1, 16, (4,))
        out2 = g.bold_step(st1, dt=0.5, u=u)
        y2 = g.view(out2, 16, (4,))
        loss = g.reduce_sum(g.unary(g.add(y1, y2), O.U_SQUARE), axis=None)
        g.backward(loss)
        return g, loss, {}

    cases.append(("19_bold_balloon_step", build_bold_step))

    return cases


def test_dl_all_20_ops_float64_vjp_matches_central_fd():
    """Verify reverse-mode VJP gradients against float64 central finite differences for all 20 ops."""
    seen_pids = set()
    for name, builder in _individual_op_builders():
        g, loss, block = builder()
        g.log_loss(loss)
        g.adam(lambda _k: 1e-2, wd=1e-4)
        tape_preview = g.build([block] if block else [], 1, store_params=False)
        for c in tape_preview.expand():
            seen_pids.add(c.pid)
        max_rel = _check_graph_vjp_matches_fd(builder, eps=1e-5, rtol=1e-4, atol=1e-4, label=name)
        assert max_rel < 1e-4

    g_full, loss_full, ctx_full = dl.build_ct_mhsa_toy_graph(seed=0, batch=2, n_bold_steps=2, backward=True)
    g_full.log_loss(loss_full)
    g_full.adam(lambda _k: 1e-3, wd=1e-4)
    from tvb.simulator.backend.cpp.dl.ct_mhsa_prep import _make_toy_batch

    blk = _make_toy_batch(
        np.random.default_rng(7),
        B=ctx_full["batch"],
        c_in=ctx_full["c_in"],
        H_img=ctx_full["H_img"],
        W_img=ctx_full["W_img"],
        d_lat=ctx_full["d_lat"],
        n_roi=ctx_full["n_roi"],
        t_haz=ctx_full["t_haz"],
        n_actions=ctx_full["n_actions"],
        n_classes=ctx_full["n_classes"],
        vocab=ctx_full["vocab"],
    )
    t_full = g_full.build([blk], 1, store_params=False)
    for c in t_full.expand():
        seen_pids.add(c.pid)
    assert seen_pids == set(range(O.N_PIDS)), f"Missing opcodes: {set(range(O.N_PIDS)) - seen_pids}"


def test_dl_all_20_ops_gpu_parity_and_multichunk():
    """Verify CPU vs GPU parity for all 20 ops (fwd+bwd+AdamW) and multi-chunk (>2048 cmds) tapes."""
    gpu_devs = _gpu_dl_devices()
    if not gpu_devs:
        pytest.skip("No GPU DL backend available")

    for gpu_dev in gpu_devs:
        for name, builder in _individual_op_builders():
            _run_op_parity_case(builder, gpu_dev, label=name, add_adam=True)

        g_big = dl.Graph()
        x = g_big.param("x", (16,), np.linspace(0.2, 1.0, 16, dtype=np.float32))
        g_big.seal()
        y = x
        for _ in range(2200):
            y = g_big.unary(y, O.U_AFFINE, alpha=0.999, beta=0.001)
        loss = g_big.reduce_sum(y, axis=None)
        g_big.backward(loss)
        g_big.log_loss(loss)
        g_big.adam(lambda _k: 1e-3, wd=0.0)
        tape_big = g_big.build([], 1, store_params=True)
        assert tape_big.n_cmds() > 2048

        rc = dl.run_tape(tape_big, device="cpu")
        rg = dl.run_tape(tape_big, device=gpu_dev)
        np.testing.assert_allclose(rg["out"], rc["out"], rtol=1e-4, atol=1e-4)


def test_dl_ct_mhsa_20_iter_training_convergence_and_gpu_parity():
    """20-iter CT-MHSA toy training tape exercises all 20 ops, converges, and matches CPU on GPU."""
    tape = dl.build_ct_mhsa_toy_train_tape(n_iter=20, seed=0, batch=4, store_params=True)
    cmds = tape.expand()
    assert len(cmds) > 2048
    assert {c.pid for c in cmds} == set(range(O.N_PIDS))

    from tvb.simulator.backend.cpp.dl.ct_mhsa_prep import _make_toy_batch

    g_chk, loss_chk, ctx = dl.build_ct_mhsa_toy_graph(seed=0, batch=2, n_bold_steps=2, backward=True)
    blk = _make_toy_batch(
        np.random.default_rng(1000),
        B=ctx["batch"],
        c_in=ctx["c_in"],
        H_img=ctx["H_img"],
        W_img=ctx["W_img"],
        d_lat=ctx["d_lat"],
        n_roi=ctx["n_roi"],
        t_haz=ctx["t_haz"],
        n_actions=ctx["n_actions"],
        n_classes=ctx["n_classes"],
        vocab=ctx["vocab"],
    )
    max_rel = _check_graph_vjp_matches_fd(lambda: (g_chk, loss_chk, blk), label="ct_mhsa_full")
    assert max_rel < 1e-4

    r_cpu = dl.run_tape(tape, device="cpu")
    losses_cpu = np.asarray(r_cpu["out"][:20], dtype=np.float64)
    assert np.all(np.isfinite(losses_cpu))
    assert losses_cpu[-1] < losses_cpu[0] - 1.0

    for gpu_dev in _gpu_dl_devices():
        r_gpu = dl.run_tape(tape, device=gpu_dev)
        assert r_gpu["device_used"].startswith(gpu_dev.split(":")[0])
        np.testing.assert_allclose(
            r_gpu["out"],
            r_cpu["out"],
            rtol=1e-4,
            atol=1e-4,
            err_msg=f"20-iter CT-MHSA training parity failed on {gpu_dev}",
        )


def test_dl_crn_fc_fcd_fit_es_and_fd_adam_zero_trace():
    """Batched CRN FC/FCD ES & FD-Adam fitting with retain_traces=False matches between CPU and GPU."""
    assert int(_CPP.ir.encode_crn_seed(19, 6)) == int(dl.encode_crn_seed(19, 6))

    N = 6
    rng = np.random.default_rng(13)
    w = rng.uniform(0.05, 0.30, size=(N, N))
    np.fill_diagonal(w, 0.0)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1.0)
    lengths = rng.uniform(8.0, 25.0, size=(N, N))
    np.fill_diagonal(lengths, 0.0)
    m = models.MontbrioPazoRoxin(
        eta=np.array([-4.6]), J=np.array([15.0]), Delta=np.array([1.0]), tau=np.array([1.0])
    )
    m.configure()
    proj = IntraProjection(
        weights=sp.csr_matrix(w),
        lengths=sp.csr_matrix(lengths),
        cv=3.0,
        dt=0.05,
        cfun=mc.Linear(a=np.array([0.15])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    sn = Subnetwork(
        name="ctx",
        model=m,
        scheme=integrators.HeunStochastic(
            dt=0.05, noise=noise.Additive(nsig=np.array([0.02, 0.02]), noise_seed=19)
        ),
        nnodes=N,
        projections=[proj],
    ).configure()
    ns = NetworkSet(subnets=[sn]).configure()

    # dt=0.05, period=0.5 => monitor_period=10; n_steps=220 => 22 tavg samples, burn=2 => 20 post-burn samples.
    prob = dl.FcFcdFitProblem(
        network_set=ns,
        param_keys=("ctx.intra.scale", "ctx.eta"),
        period=0.5,
        n_steps=220,
        burn=2,
        win=8,
        step=3,
        truth=(0.20, -4.5),
        n_rep=3,
        target_reps=4,
        target_seed=77,
        lo=(0.05, -4.9),
        hi=(0.40, -4.1),
        target_device="cpu",
    )

    # Zero-trace check and non-finite blowup penalty handling.
    res_zt = prob.run_zero_trace_sweep(np.array([[0.20, -4.5], [1e4, 100.0]]), device="cpu")
    assert not res_zt.raw and not res_zt.tavg
    losses_zt = prob.loss_from_result(res_zt)
    assert np.isfinite(losses_zt[0]) and losses_zt[1] == pytest.approx(prob.penalty)

    es_cpu = dl.fit_fc_fcd(prob, device="cpu", method="es", gens=4, pop=8, seed=1)
    fd_cpu = dl.fit_fc_fcd(prob, device="cpu", method="fd_adam", steps=4, starts=4, seed=1)
    assert es_cpu["best_loss"] <= es_cpu["history"][0]["mean_loss"]
    assert fd_cpu["best_loss"] <= fd_cpu["history"][0]["mean_loss"]

    for gpu_dev in _gpu_dl_devices():
        es_gpu = dl.fit_fc_fcd(prob, device=gpu_dev, method="es", gens=4, pop=8, seed=1)
        fd_gpu = dl.fit_fc_fcd(prob, device=gpu_dev, method="fd_adam", steps=4, starts=4, seed=1)
        assert es_gpu["best_loss"] == pytest.approx(es_cpu["best_loss"], abs=1e-5)
        assert fd_gpu["best_loss"] == pytest.approx(fd_cpu["best_loss"], abs=1e-5)
        np.testing.assert_allclose(es_gpu["best_theta"], es_cpu["best_theta"], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(fd_gpu["best_theta"], fd_cpu["best_theta"], atol=1e-5, rtol=1e-5)


def test_dl_adversarial_shader_tape_and_fit_regressions():
    """Adversarial checks covering invalid labels, fovea pre-zero, maxpool idx, CoW matmul_acc, cache refresh, and n_rep>127."""
    # 1. Graph validation guards
    with pytest.raises(ValueError, match="Unsupported DL tape device"):
        dl.resolve_dl_device("vulkan_typo")
    with pytest.raises(ValueError, match="Unsupported DL tape device"):
        dl.resolve_dl_device("metal:-1")

    g_bad = dl.Graph()
    p_a = g_bad.param("a", (2, 3), np.ones((2, 3), np.float32))
    p_b = g_bad.param("b", (3, 2), np.ones((3, 2), np.float32))
    g_bad.seal()
    with pytest.raises(ValueError):
        g_bad.add(p_a, p_b)
    g_bad2 = dl.Graph()
    p_c = g_bad2.param("c", (4, 1), np.ones((4, 1), np.float32))
    p_d = g_bad2.param("d", (4, 3), np.ones((4, 3), np.float32))
    g_bad2.seal()
    with pytest.raises(ValueError, match="broadcast"):
        g_bad2.mul(p_c, p_d)

    # 2. Raw command edge cases: XENT invalid labels, FOVEA_POLAR mode=2 acc=0, MAXPOOL idx 0..3, EXPECTED_RT NO_BIAS
    def _build_raw_edge_tape():
        cmds = []
        # Layout in sim:
        # [0..11]: xent logits (3x4), [12..14]: labels [-1, 2, nan], [15..26]: odl (3x4), [27..29]: loss (3)
        # [32..47]: fovea img (1,1,4,4), [48..49]: gaze (1,2), [50..53]: dy (1,1,2,2), [54..69]: dimg (1,1,4,4)
        # [70..85]: pool in (1,1,4,4), [86..89]: pool out (1,1,2,2), [90..93]: pool idx, [94..109]: pool dx
        # [110..115]: rt z (2x3), [116..121]: rt dz (2x3)
        cmds.append(O.Cmd(O.PID_XENT, [0, 12, 15, 27, 3, 4, O.fbits(0.5)], 3))
        cmds.append(O.Cmd(O.PID_FOVEA_POLAR, [2, 32, 48, 50, 54, 1, 1, 4, 4, (2 | (2 << 16)), O.fbits(0.6), O.fbits(1.5)], 4))
        cmds.append(O.Cmd(O.PID_MAXPOOL2D_2X2, [0, 70, 86, 90, 1, 4, 4], 4))
        cmds.append(O.Cmd(O.PID_MAXPOOL2D_2X2, [1, 94, 86, 90, 1, 4, 4], 16))
        cmds.append(O.Cmd(O.PID_EXPECTED_RT, [1, 110, O.NO_BIAS, 116, 2, 3, O.fbits(0.1), O.fbits(0.25)], 2))
        # Pack XENT loss + odl + fovea dimg + pool idx + pool dx + rt dz into out
        cmds.append(O.Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, 27, 0, 0, 3], 3))
        cmds.append(O.Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, 15, 0, 3, 12], 12))
        cmds.append(O.Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, 54, 0, 15, 16], 16))
        cmds.append(O.Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, 90, 0, 31, 4], 4))
        cmds.append(O.Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, 94, 0, 35, 16], 16))
        cmds.append(O.Cmd(O.PID_XFER_EMB, [O.X_SIM_TO_OUT, 116, 0, 51, 6], 6))

        tp = dl.Tape()
        tp.iter_cmds = cmds
        tp.n_iter = 1
        init = np.zeros(128, dtype=np.float32)
        rng = np.random.default_rng(7)
        init[0:12] = rng.normal(size=12).astype(np.float32)
        init[12:15] = np.array([-1.0, 2.0, np.nan], dtype=np.float32)
        init[32:48] = rng.normal(size=16).astype(np.float32)
        init[48:50] = np.array([0.1, -0.2], dtype=np.float32)
        init[50:54] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        init[54:70] = 999.0  # Sentinel that acc=0 mode=2 must overwrite from zero!
        init[70:86] = np.arange(16, dtype=np.float32)
        init[110:116] = np.linspace(-1.0, 1.0, 6, dtype=np.float32)
        tp.sim_init = init
        tp.sim_total = 128
        tp.mf_total = 4
        tp.out_total = 57
        return tp

    raw_tp = _build_raw_edge_tape()
    cpu_raw = dl.run_tape(raw_tp, device="cpu")["out"]
    # Invalid XENT rows 0 and 2 -> zero loss and zero grad; maxpool idx stored in {0,1,2,3}
    assert cpu_raw[0] == 0.0 and cpu_raw[2] == 0.0 and np.isfinite(cpu_raw[1])
    assert np.all(cpu_raw[3:7] == 0.0) and np.all(cpu_raw[11:15] == 0.0)
    assert np.all(np.isin(cpu_raw[31:35], [0.0, 1.0, 2.0, 3.0]))
    for gpu_dev in _gpu_dl_devices():
        gpu_raw = dl.run_tape(raw_tp, device=gpu_dev)["out"]
        np.testing.assert_allclose(gpu_raw, cpu_raw, rtol=1e-4, atol=1e-4)

    # 3. In-place matmul_acc after reading C in an earlier op preserves VJP & tape_arrays refresh
    def _build_matmul_acc_cow():
        g = dl.Graph()
        rng = np.random.default_rng(41)
        x = g.param("x", (2, 3), rng.normal(scale=0.5, size=(2, 3)).astype(np.float32))
        c = g.param("c", (3, 3), rng.normal(scale=0.5, size=(3, 3)).astype(np.float32))
        u = g.param("u", (3, 2), rng.normal(scale=0.5, size=(3, 2)).astype(np.float32))
        v = g.param("v", (2, 3), rng.normal(scale=0.5, size=(2, 3)).astype(np.float32))
        g.seal()
        # y reads C before matmul_acc mutates C in-place!
        y = g.matmul(x, c, 2, 3, 3, name="y")
        c_acc = g.matmul_acc(c, u, v, 3, 3, 2)
        loss = g.add(
            g.reduce_sum(g.square(y), name="sy"),
            g.reduce_sum(g.square(c_acc), name="sc"),
            name="loss",
        )
        g.backward(loss)
        return g, loss, {}

    assert _check_graph_vjp_matches_fd(_build_matmul_acc_cow, label="matmul_acc_cow") < 1e-4
    g_cow, loss_cow, _ = _build_matmul_acc_cow()
    g_cow.log_loss(loss_cow)
    tp_cow = g_cow.build([], 1, store_params=True)
    cpu_cow1 = dl.run_tape(tp_cow, device="cpu")["out"]
    gpu_devs = _gpu_dl_devices()
    for gpu_dev in gpu_devs:
        gpu_cow1 = dl.run_tape(tp_cow, device=gpu_dev)["out"]
        np.testing.assert_allclose(gpu_cow1, cpu_cow1, rtol=1e-4, atol=1e-4)
    # Mutate sim_init and confirm cached tape re-runs with updated weights!
    tp_cow.sim_init = tp_cow.sim_init + 0.5
    cpu_cow2 = dl.run_tape(tp_cow, device="cpu")["out"]
    assert float(abs(cpu_cow2[0] - cpu_cow1[0])) > 1e-2
    for gpu_dev in gpu_devs:
        gpu_cow2 = dl.run_tape(tp_cow, device=gpu_dev)["out"]
        np.testing.assert_allclose(gpu_cow2, cpu_cow2, rtol=1e-4, atol=1e-4)

    # 4. FcFcdFitProblem burn>0 on-GPU execution + n_rep=130 (>127)
    N = 4
    w = np.array(
        [[0.0, 0.25, 0.25, 0.25], [0.25, 0.0, 0.25, 0.25],
         [0.25, 0.25, 0.0, 0.25], [0.25, 0.25, 0.25, 0.0]],
        dtype=np.float64,
    )
    lengths = np.full((N, N), 12.0, dtype=np.float64)
    np.fill_diagonal(lengths, 0.0)
    m = models.MontbrioPazoRoxin(
        eta=np.array([-4.6]), J=np.array([15.0]), Delta=np.array([1.0]), tau=np.array([1.0])
    )
    m.configure()
    proj = IntraProjection(
        weights=sp.csr_matrix(w), lengths=sp.csr_matrix(lengths), cv=3.0, dt=0.05,
        cfun=mc.Linear(a=np.array([0.15])), source_cvar=np.r_[0], target_cvar=np.r_[0],
    )
    sn = Subnetwork(
        name="ctx", model=m,
        scheme=integrators.HeunStochastic(
            dt=0.05, noise=noise.Additive(nsig=np.array([0.02, 0.02]), noise_seed=19)
        ),
        nnodes=N, projections=[proj],
    ).configure()
    ns = NetworkSet(subnets=[sn]).configure()
    prob_big = dl.FcFcdFitProblem(
        network_set=ns, param_keys=("ctx.intra.scale", "ctx.eta"),
        period=0.5, n_steps=160, burn=2, win=6, step=2,
        truth=(0.20, -4.5), n_rep=130, target_reps=4, target_seed=17,
        lo=(0.05, -4.9), hi=(0.40, -4.1), target_device="cpu",
    )
    for gpu_dev in gpu_devs:
        res_gpu = prob_big.run_zero_trace_sweep(np.array([[0.20, -4.5]]), device=gpu_dev)
        res_cpu = prob_big.run_zero_trace_sweep(np.array([[0.20, -4.5]]), device="cpu")
        assert res_gpu.gpu_hybrid_feature_readback is False
        np.testing.assert_allclose(
            prob_big.loss_from_result(res_gpu),
            prob_big.loss_from_result(res_cpu),
            rtol=1e-4,
            atol=1e-4,
        )


def test_dl_graph_build_and_mc_config_validation():
    """Verify DlGraph.build rejects non-dict static_blocks and MonteCarloConfig rejects non-sequence initial_states."""
    if hasattr(_CPP, "ml") and hasattr(_CPP.ml, "DlGraph"):
        g = _CPP.ml.DlGraph()
        x = g.param("x", (2,), np.array([1.0, 2.0], dtype=np.float32))
        g.seal()
        loss = g.reduce_sum(x, axis=None)
        g.log_loss(loss)
        for bad_blocks in (["not_a_dict"], [123]):
            with pytest.raises((TypeError, ValueError)):
                g.build(bad_blocks, 1)

    if hasattr(_CPP, "infer") and hasattr(_CPP.infer, "MonteCarloConfig"):
        for bad_init in ("bad_str", b"bad_bytes", 123):
            with pytest.raises((TypeError, ValueError)):
                _CPP.infer.MonteCarloConfig(initial_states=bad_init)
