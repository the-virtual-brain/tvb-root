# -*- coding: utf-8 -*-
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

"""PR #820 CT-MHSA prep graph modules on the 20-op autodiff DL tape.

Modules
-------
* :class:`RetinalCNNFrontend`: 3x3 Conv2d -> ReLU -> 2x2 MaxPool -> polar foveal
  sampling -> linear patch projection.
* :class:`CTMHSABlock`: LayerNorm -> Q/K/V projections -> RoPE -> transpose
  ``(B, T, H, Dh) -> (B, H, T, Dh)`` -> causal scaled dot-product attention ->
  fast-weight delta-rule associative update -> GELU FFN with residual links.
* :class:`StructuralKLLoss`: diagonal Gaussian KL divergence (``conn_kl``)
  against a structural connectome prior ``(mu0, lv0)``.
* :class:`HazardRTRLBOLDHead`: discrete survival ``hazard_nll``, ``expected_rt``
  MSE, policy-gradient ``rl_lik``, multi-step ``bold_step``, and cross-entropy
  report head.
* :func:`build_ct_mhsa_toy_train_tape`: end-to-end runnable compiled multi-iter
  AdamW tape exercising all 20 DL op IDs in both forward and backward passes.
"""

from __future__ import annotations

import math

import numpy as np

from .tape import Graph, T, Tape


def _init_w(g: Graph, name: str, shape: tuple[int, ...], fan_in: int, rng, gain: float = 1.0) -> T:
    arr = gain * rng.standard_normal(shape).astype(np.float32) / math.sqrt(max(1, fan_in))
    return g.param(name, shape, arr)


def _init_ln(g: Graph, name: str, d: int) -> tuple[T, T]:
    return (
        g.param(name + ".g", (d,), np.ones(d, np.float32)),
        g.param(name + ".b", (d,), np.zeros(d, np.float32)),
    )


class RetinalCNNFrontend:
    """3x3 Conv2d + ReLU + 2x2 MaxPool + fovea_polar sampling + linear patch projection."""

    def __init__(
        self,
        g: Graph,
        c_in: int,
        c_mid: int,
        d_model: int,
        *,
        n_rings: int = 3,
        n_rays: int = 4,
        r_max: float = 0.6,
        alpha_r: float = 1.5,
        stride: int = 1,
        rng: np.random.Generator | None = None,
        prefix: str = "ret",
    ):
        rng = rng or np.random.default_rng(0)
        self.c_in = int(c_in)
        self.c_mid = int(c_mid)
        self.d_model = int(d_model)
        self.n_rings = int(n_rings)
        self.n_rays = int(n_rays)
        self.r_max = float(r_max)
        self.alpha_r = float(alpha_r)
        self.stride = int(stride)

        self.W_conv = _init_w(g, f"{prefix}.conv.W", (c_mid, c_in, 3, 3), c_in * 9, rng, gain=1.0)
        self.b_conv = g.param(f"{prefix}.conv.b", (c_mid,), np.zeros(c_mid, np.float32))
        proj_in = c_mid * n_rays
        self.W_proj = _init_w(g, f"{prefix}.proj.W", (proj_in, d_model), proj_in, rng)
        self.b_proj = g.param(f"{prefix}.proj.b", (d_model,), np.zeros(d_model, np.float32))

    def __call__(self, g: Graph, img: T, gaze: T) -> T:
        B = img.shape[0]
        h = g.conv2d_3x3(img, self.W_conv, self.b_conv, stride=self.stride)
        h = g.act(h, "relu")
        h = g.maxpool2d_2x2(h)
        fov = g.fovea_polar(
            h, gaze, n_rings=self.n_rings, n_rays=self.n_rays,
            r_max=self.r_max, alpha_r=self.alpha_r,
        )  # (B, C_mid, n_rings, n_rays)
        fov_t = g.transpose(fov, B, self.c_mid, self.n_rings, self.n_rays)  # (B, n_rings, C_mid, n_rays)
        fov_flat = g.view(fov_t, 0, (B * self.n_rings, self.c_mid * self.n_rays))
        tok_flat = g.linear(fov_flat, self.W_proj, self.b_proj)
        return g.view(tok_flat, 0, (B, self.n_rings, self.d_model))


class CTMHSABlock:
    """Continuous-time MHSA with RoPE, causal attention, delta-rule fast weights, and GELU FFN."""

    def __init__(
        self,
        g: Graph,
        d_model: int,
        n_heads: int,
        *,
        ffn_mult: int = 2,
        decay: float = 0.9,
        fw_beta: float = 0.5,
        rope_base_freq: float = 10000.0,
        rng: np.random.Generator | None = None,
        prefix: str = "ct",
    ):
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        dh = d_model // n_heads
        if dh % 2 != 0:
            raise ValueError(f"Head dim Dh={dh} must be even for RoPE")
        rng = rng or np.random.default_rng(1)
        self.d_model = int(d_model)
        self.H = int(n_heads)
        self.Dh = int(dh)
        self.decay = float(decay)
        self.fw_beta = float(fw_beta)
        self.rope_base_freq = float(rope_base_freq)

        self.ln1 = _init_ln(g, f"{prefix}.ln1", d_model)
        self.Wq = _init_w(g, f"{prefix}.Wq", (d_model, d_model), d_model, rng)
        self.bq = g.param(f"{prefix}.bq", (d_model,), np.zeros(d_model, np.float32))
        self.Wk = _init_w(g, f"{prefix}.Wk", (d_model, d_model), d_model, rng)
        self.bk = g.param(f"{prefix}.bk", (d_model,), np.zeros(d_model, np.float32))
        self.Wv = _init_w(g, f"{prefix}.Wv", (d_model, d_model), d_model, rng)
        self.bv = g.param(f"{prefix}.bv", (d_model,), np.zeros(d_model, np.float32))
        self.Wo = _init_w(g, f"{prefix}.Wo", (d_model, d_model), d_model, rng)
        self.bo = g.param(f"{prefix}.bo", (d_model,), np.zeros(d_model, np.float32))

        self.Wfw = _init_w(g, f"{prefix}.Wfw", (d_model, d_model), d_model, rng, gain=0.5)
        self.bfw = g.param(f"{prefix}.bfw", (d_model,), np.zeros(d_model, np.float32))
        self.ln_fw = _init_ln(g, f"{prefix}.ln_fw", d_model)

        d_ff = ffn_mult * d_model
        self.W1 = _init_w(g, f"{prefix}.W1", (d_model, d_ff), d_model, rng)
        self.b1 = g.param(f"{prefix}.b1", (d_ff,), np.zeros(d_ff, np.float32))
        self.W2 = _init_w(g, f"{prefix}.W2", (d_ff, d_model), d_ff, rng)
        self.b2 = g.param(f"{prefix}.b2", (d_model,), np.zeros(d_model, np.float32))
        self.ln2 = _init_ln(g, f"{prefix}.ln2", d_model)

    def __call__(self, g: Graph, x: T) -> tuple[T, T]:
        B, T_seq, d = x.shape
        H, Dh = self.H, self.Dh
        x_flat = g.view(x, 0, (B * T_seq, d))
        x_ln = g.layernorm(x_flat, *self.ln1)

        q = g.view(g.linear(x_ln, self.Wq, self.bq), 0, (B, T_seq, H, Dh))
        k = g.view(g.linear(x_ln, self.Wk, self.bk), 0, (B, T_seq, H, Dh))
        v = g.view(g.linear(x_ln, self.Wv, self.bv), 0, (B, T_seq, H, Dh))

        q_r = g.rope(q, base_freq=self.rope_base_freq, t_offset=0)
        k_r = g.rope(k, base_freq=self.rope_base_freq, t_offset=0)

        # (B, T, H, Dh) -> (B, H, T, Dh)
        qh = g.transpose(q_r, B, T_seq, H, Dh)
        kh = g.transpose(k_r, B, T_seq, H, Dh)
        vh = g.transpose(v, B, T_seq, H, Dh)

        # Causal scaled dot-product attention
        scores = g.matmul(qh, kh, T_seq, T_seq, Dh, batch=B * H, tB=True, alpha=1.0 / math.sqrt(Dh))
        attn = g.softmax(g.view(scores, 0, (B * H * T_seq, T_seq)), scale=1.0, causal=True, seq_q=T_seq)
        ctx = g.matmul(attn, vh, T_seq, Dh, T_seq, batch=B * H)  # (B*H, T, Dh)
        ctx_t = g.transpose(g.view(ctx, 0, (B, H, T_seq, Dh)), B, H, T_seq, Dh)
        attn_out = g.linear(g.view(ctx_t, 0, (B * T_seq, d)), self.Wo, self.bo)
        h1 = g.add(x_flat, attn_out)

        # Fast-weight delta-rule associative recurrence over T_seq
        q_tb = g.transpose(g.view(q_r, 0, (1, B, T_seq, d)), 1, B, T_seq, d)
        k_tb = g.transpose(g.view(k_r, 0, (1, B, T_seq, d)), 1, B, T_seq, d)
        v_tb = g.transpose(g.view(v, 0, (1, B, T_seq, d)), 1, B, T_seq, d)

        M = g.tensor((B * H, Dh, Dh), "M0")
        g.zero(M.off, M.size)
        fw_steps = []
        for t in range(T_seq):
            off_t = t * B * d
            kt = g.view(k_tb, off_t, (B * H, Dh, 1))
            vt = g.view(v_tb, off_t, (B * H, Dh, 1))
            qt = g.view(q_tb, off_t, (B * H, Dh, 1))
            pred = g.matmul(M, kt, Dh, 1, Dh, batch=B * H)
            err = g.sub(vt, pred)
            Mn = g.scale(M, self.decay)
            M = g.matmul_acc(Mn, err, kt, Dh, Dh, 1, batch=B * H, tB=True, alpha=self.fw_beta)
            rt = g.matmul(M, qt, Dh, 1, Dh, batch=B * H)
            fw_steps.append(g.view(rt, 0, (B, d)))

        fw_tb = g.concat(fw_steps, shape=(1, T_seq, B, d))
        fw_bt = g.transpose(fw_tb, 1, T_seq, B, d)
        fw_proj = g.linear(g.view(fw_bt, 0, (B * T_seq, d)), self.Wfw, self.bfw)
        h2 = g.layernorm(g.add(h1, fw_proj), *self.ln_fw)

        # GELU FFN + residual
        ffn = g.linear(g.act(g.linear(h2, self.W1, self.b1), "gelu"), self.W2, self.b2)
        h_out = g.layernorm(g.add(h2, ffn), *self.ln2)
        return g.view(h_out, 0, (B, T_seq, d)), M


class StructuralKLLoss:
    """Variational connectome KL divergence over posterior (mu, lv) vs prior (mu0, lv0)."""

    def __init__(
        self,
        g: Graph,
        d_model: int,
        d_lat: int,
        *,
        kl_scale: float = 1.0,
        rng: np.random.Generator | None = None,
        prefix: str = "kl",
    ):
        self.d_model = int(d_model)
        self.d_lat = int(d_lat)
        self.kl_scale = float(kl_scale)
        rng = rng or np.random.default_rng(2)
        self.W_mu = _init_w(g, f"{prefix}.W_mu", (d_model, d_lat), d_model, rng, gain=0.5)
        self.b_mu = g.param(f"{prefix}.b_mu", (d_lat,), np.zeros(d_lat, np.float32))
        self.W_lv = _init_w(g, f"{prefix}.W_lv", (d_model, d_lat), d_model, rng, gain=0.25)
        self.b_lv = g.param(f"{prefix}.b_lv", (d_lat,), np.full(d_lat, -0.5, np.float32))

    def __call__(self, g: Graph, h_pool: T, mu0: T, lv0: T) -> tuple[T, T, T]:
        mu = g.linear(h_pool, self.W_mu, self.b_mu)
        lv = g.linear(h_pool, self.W_lv, self.b_lv)
        kl_elem = g.conn_kl(mu, lv, mu0, lv0, scale=self.kl_scale)
        kl_loss = g.reduce_sum(kl_elem, axis=None, scale=1.0 / kl_elem.size, name="kl_loss")
        return kl_loss, mu, lv


class HazardRTRLBOLDHead:
    """Joint hazard-NLL, expected-RT MSE, RL policy-gradient, multi-step BOLD, and xent head."""

    def __init__(
        self,
        g: Graph,
        d_model: int,
        *,
        t_haz: int = 4,
        n_actions: int = 4,
        n_roi: int = 4,
        n_classes: int = 4,
        n_bold_steps: int = 2,
        t0: float = 0.2,
        dt_rt: float = 0.1,
        ent_coef: float = 0.01,
        dt_bold: float = 0.05,
        rng: np.random.Generator | None = None,
        prefix: str = "head",
    ):
        rng = rng or np.random.default_rng(3)
        self.t_haz = int(t_haz)
        self.n_actions = int(n_actions)
        self.n_roi = int(n_roi)
        self.n_classes = int(n_classes)
        self.n_bold_steps = max(1, int(n_bold_steps))
        self.t0 = float(t0)
        self.dt_rt = float(dt_rt)
        self.ent_coef = float(ent_coef)
        self.dt_bold = float(dt_bold)

        self.W_haz = _init_w(g, f"{prefix}.W_haz", (d_model, t_haz), d_model, rng)
        self.b_haz = g.param(f"{prefix}.b_haz", (t_haz,), np.zeros(t_haz, np.float32))
        self.W_rl = _init_w(g, f"{prefix}.W_rl", (d_model, n_actions), d_model, rng)
        self.b_rl = g.param(f"{prefix}.b_rl", (n_actions,), np.zeros(n_actions, np.float32))
        self.W_bold = _init_w(g, f"{prefix}.W_bold", (d_model, n_roi), d_model, rng, gain=0.5)
        self.b_bold = g.param(f"{prefix}.b_bold", (n_roi,), np.zeros(n_roi, np.float32))
        self.W_rep = _init_w(g, f"{prefix}.W_rep", (d_model, n_classes), d_model, rng)
        self.b_rep = g.param(f"{prefix}.b_rep", (n_classes,), np.zeros(n_classes, np.float32))

    def __call__(
        self,
        g: Graph,
        h_pool: T,
        obs_rt_idx: T,
        target_rt: T,
        act_adv: T,
        bold_state0: T,
        target_bold: T,
        label: T,
    ) -> dict[str, T]:
        B = h_pool.shape[0]
        N_tot = B * self.n_roi

        z_haz = g.linear(h_pool, self.W_haz, self.b_haz)
        haz_loss = g.reduce_sum(
            g.hazard_nll(z_haz, obs_rt_idx, scale=1.0), axis=None, scale=1.0 / B, name="haz_loss"
        )
        pred_rt = g.expected_rt(z_haz, t0=self.t0, dt_rt=self.dt_rt, name="pred_rt")
        rt_mse = g.reduce_sum(
            g.square(g.sub(pred_rt, target_rt)), axis=None, scale=1.0 / B, name="rt_mse"
        )

        logits_rl = g.linear(h_pool, self.W_rl, self.b_rl)
        rl_loss = g.reduce_sum(
            g.rl_lik(logits_rl, act_adv, ent_coef=self.ent_coef, scale=1.0),
            axis=None,
            scale=1.0 / B,
            name="rl_loss",
        )

        u_bold = g.view(g.linear(h_pool, self.W_bold, self.b_bold), 0, (N_tot,))
        st = bold_state0
        bold = None
        for _ in range(self.n_bold_steps):
            st_out = g.bold_step(st, dt=self.dt_bold, u=u_bold)
            st = g.view(st_out, 0, (4, N_tot))
            bold = g.view(st_out, 4 * N_tot, (N_tot,))
        bold_loss = g.reduce_sum(
            g.square(g.sub(bold, target_bold)), axis=None, scale=1.0 / N_tot, name="bold_loss"
        )

        logits_rep = g.linear(h_pool, self.W_rep, self.b_rep)
        rep_loss = g.xent(logits_rep, label, name="rep_loss", weight=1.0)

        total = g.add(haz_loss, rt_mse)
        total = g.add(total, rl_loss)
        total = g.add(total, bold_loss)
        total = g.add(total, rep_loss)
        return {
            "loss": total,
            "haz_loss": haz_loss,
            "rt_mse": rt_mse,
            "rl_loss": rl_loss,
            "bold_loss": bold_loss,
            "rep_loss": rep_loss,
            "pred_rt": pred_rt,
            "bold": bold,
            "logits_rep": logits_rep,
        }


def _make_toy_batch(
    rng: np.random.Generator,
    B: int,
    c_in: int,
    H_img: int,
    W_img: int,
    d_lat: int,
    n_roi: int,
    t_haz: int,
    n_actions: int,
    n_classes: int,
    vocab: int,
) -> dict[str, np.ndarray]:
    label = rng.integers(0, n_classes, size=(B,), dtype=np.int32)
    cue_tok = (label % vocab).astype(np.int32)
    img = np.zeros((B, c_in, H_img, W_img), dtype=np.float32)
    for b in range(B):
        cls = int(label[b])
        cy = 2 + (cls // 2) * (H_img // 2)
        cx = 2 + (cls % 2) * (W_img // 2)
        img[b, :, max(0, cy - 1) : min(H_img, cy + 2), max(0, cx - 1) : min(W_img, cx + 2)] = 1.0
    img += 0.1 * rng.standard_normal(img.shape).astype(np.float32)

    t_ev = (label % t_haz).astype(np.float32)
    cens = np.where((label == (n_classes - 1)) & (t_ev > 0), 1.0, 0.0).astype(np.float32)
    obs_rt_idx = np.stack([t_ev, cens], axis=1).astype(np.float32)
    target_rt = (0.2 + 0.1 * t_ev).astype(np.float32)
    act_adv = np.zeros((B, 2), dtype=np.float32)
    act_adv[:, 0] = (label % n_actions).astype(np.float32)
    act_adv[:, 1] = 1.0

    bold_state0 = np.zeros((4, B * n_roi), dtype=np.float32)
    bold_state0[0, :] = 0.0
    bold_state0[1, :] = 1.0
    bold_state0[2, :] = 1.0
    bold_state0[3, :] = 1.0
    target_bold = np.full((B * n_roi,), 0.002, dtype=np.float32)

    mu0 = np.zeros((B, d_lat), dtype=np.float32)
    lv0 = np.full((B, d_lat), -0.5, dtype=np.float32)

    return {
        "img": img,
        "cue_tok": cue_tok.astype(np.float32),
        "mu0": mu0,
        "lv0": lv0,
        "obs_rt_idx": obs_rt_idx,
        "target_rt": target_rt,
        "act_adv": act_adv,
        "bold_state0": bold_state0,
        "target_bold": target_bold,
        "label": label.astype(np.float32),
    }


def build_ct_mhsa_toy_graph(
    seed: int = 0,
    *,
    batch: int = 4,
    c_in: int = 1,
    c_mid: int = 4,
    H_img: int = 8,
    W_img: int = 8,
    n_rings: int = 3,
    n_rays: int = 4,
    d_model: int = 16,
    n_heads: int = 2,
    d_lat: int = 6,
    t_haz: int = 4,
    n_actions: int = 4,
    n_roi: int = 4,
    n_classes: int = 4,
    n_bold_steps: int = 2,
    vocab: int = 4,
    backward: bool = True,
) -> tuple[Graph, T, dict]:
    """Build the full PR #820 CT-MHSA prep graph combining all 4 modules and all 20 ops."""
    rng = np.random.default_rng(seed)
    g = Graph()

    tok_emb = _init_w(g, "tok_emb", (vocab, d_model), vocab, rng, gain=0.5)
    W_gaze = _init_w(g, "W_gaze", (d_model, 2), d_model, rng, gain=0.4)
    b_gaze = g.param("b_gaze", (2,), np.zeros(2, np.float32))

    ret = RetinalCNNFrontend(
        g, c_in, c_mid, d_model, n_rings=n_rings, n_rays=n_rays, rng=rng
    )
    blk = CTMHSABlock(g, d_model, n_heads, rng=rng)
    kl_mod = StructuralKLLoss(g, d_model, d_lat, kl_scale=0.1, rng=rng)
    head = HazardRTRLBOLDHead(
        g, d_model, t_haz=t_haz, n_actions=n_actions, n_roi=n_roi,
        n_classes=n_classes, n_bold_steps=n_bold_steps, rng=rng,
    )
    g.seal()

    img = g.data("img", (batch, c_in, H_img, W_img))
    cue_tok = g.data("cue_tok", (batch,))
    mu0 = g.data("mu0", (batch, d_lat))
    lv0 = g.data("lv0", (batch, d_lat))
    obs_rt_idx = g.data("obs_rt_idx", (batch, 2))
    target_rt = g.data("target_rt", (batch,))
    act_adv = g.data("act_adv", (batch, 2))
    bold_state0 = g.data("bold_state0", (4, batch * n_roi))
    target_bold = g.data("target_bold", (batch * n_roi,))
    label = g.data("label", (batch,))

    cue_e = g.embedding(tok_emb, cue_tok)  # (B, d_model)
    gaze = g.act(g.linear(cue_e, W_gaze, b_gaze), "tanh")  # (B, 2)
    vis_tok = ret(g, img, gaze)  # (B, n_rings, d_model)

    # Broadcast cue embedding over rings via transpose -> add -> transpose
    vis_tb = g.transpose(g.view(vis_tok, 0, (1, batch, n_rings, d_model)), 1, batch, n_rings, d_model)
    tok_tb = g.add(vis_tb, cue_e)
    tokens = g.view(g.transpose(tok_tb, 1, n_rings, batch, d_model), 0, (batch, n_rings, d_model))

    h_seq, M_fw = blk(g, tokens)  # (B, n_rings, d_model)
    h_tb = g.transpose(g.view(h_seq, 0, (1, batch, n_rings, d_model)), 1, batch, n_rings, d_model)
    h_pool = g.view(g.reduce_sum(h_tb, axis=1, scale=1.0 / n_rings), 0, (batch, d_model))

    kl_loss, mu, lv = kl_mod(g, h_pool, mu0, lv0)
    head_out = head(g, h_pool, obs_rt_idx, target_rt, act_adv, bold_state0, target_bold, label)
    total_loss = g.add(head_out["loss"], kl_loss, name="total_loss")

    if backward:
        g.backward(total_loss)

    ctx = {
        "batch": batch,
        "c_in": c_in,
        "H_img": H_img,
        "W_img": W_img,
        "d_lat": d_lat,
        "n_roi": n_roi,
        "t_haz": t_haz,
        "n_actions": n_actions,
        "n_classes": n_classes,
        "vocab": vocab,
        "M_fw": M_fw,
        "mu": mu,
        "lv": lv,
        **head_out,
    }
    return g, total_loss, ctx


def build_ct_mhsa_toy_train_tape(
    n_iter: int = 20,
    seed: int = 0,
    lr: float = 3e-3,
    wd: float = 1e-4,
    batch: int = 4,
    n_bold_steps: int = 2,
    store_params: bool = True,
) -> Tape:
    """Compile a multi-iteration AdamW training ``Tape`` exercising all 20 DL ops."""
    g, loss, ctx = build_ct_mhsa_toy_graph(
        seed=seed, batch=batch, n_bold_steps=n_bold_steps, backward=True
    )
    g.log_loss(loss)
    g.adam(lambda _k: lr, wd=wd)
    data_rng = np.random.default_rng(seed + 1000)
    blocks = [
        _make_toy_batch(
            data_rng,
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
        for _ in range(max(1, n_iter))
    ]
    tape = g.build(blocks, n_iter, store_params=store_params)
    tape.meta["graph"] = g
    tape.meta["loss"] = loss
    return tape
