# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Closed-Loop Cortico-Thalamic MHSA Visual Search (`ds003500`) in Pure C++
#
# This notebook walks through **zero-JAX inference, closed-loop active vision, and multimodal human neuroimaging comparison** using a compact pretrained `float16` (`d_model=32`, 76 bilateral CoCoMac regions) **Cortico-Thalamic Multi-Head Self-Attention** (`CorticoThalamicMHSA`) checkpoint running end-to-end on TVB's native C++ engine (`_cpp` + `_cpp_train`).
#
# ### Empirical Dataset & Attribution
# * **Dataset**: OpenNeuro [`ds003500`](https://openneuro.org/datasets/ds003500/versions/1.2.0) v1.2.0 (**CC0-1.0 Public Domain Dedication**, DOI `10.18112/openneuro.ds003500.v1.2.0`) — Lytle, Burman, & Booth (2021); Booth et al. (2003, *NeuroImage* 20(2), 737–751; 2005, *J. Child Psychol. Psychiatry* 46(1), 94–111).
# * **Paradigm (`Sel` Selective Attention)**: Visual search across **Single (`N=1`)** vs **`3x3` Array (`N=9`)** displays under two task cues:
#   - **Feature Search (`task_id=0`)**: detect any **yellow** shape among blue triangles and red trapezoids (*parallel pop-out*).
#   - **Conjunction Search (`task_id=1`)**: detect a **red triangle** among red trapezoids and blue triangles (*serial foveation*).
# * **Held-Out Evaluation Split**: We compare against the strictly **Held-Out `Test` (`n=8` healthy adults)** behavioral and `468 s` (`156` TRs, `Schaefer2018` 100-parcel, `fMRIPrep 25.2.3`) fMRI benchmarks alongside `Train-Test` (`n=18` vs `n=8`) empirical noise ceilings.
# * For full two-stage training (`Stage 1` sensorimotor pre-warming + `Stage 2` active RL, differentiable RT, and annealed fMRI homotopy), see **`cpp_ct_mhsa_visual_search_training.ipynb`**.

# %%
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import tvb.simulator.active.vsearch as vs
import tvb.simulator.active.vsearch.agent as vs_agent
import tvb.simulator.active.vsearch.empirical_bridge as eb
from tvb.simulator.backend.cpp import train_backend

for _lg_name in ("tvb", "tvb.basic", "tvb.basic.readers", "tvb.datatypes"):
    logging.getLogger(_lg_name).setLevel(logging.ERROR)

assert "jax" not in sys.modules, "Inference demo must remain JAX-free"
assert "optax" not in sys.modules, "Inference demo must remain Optax-free"

t_demo_start = time.perf_counter()

_search_dirs = []
if "__file__" in globals():
    _search_dirs.append(Path(__file__).resolve().parent / "ct_mhsa_vsearch_data")
_search_dirs.extend(
    [
        Path("ct_mhsa_vsearch_data"),
        Path("tvb_documentation/demos/ct_mhsa_vsearch_data"),
    ]
)
DATA_DIR = next(
    p for p in _search_dirs if (p / "pretrained_ct_mhsa_ds003500_sel_d32_f16.npz").is_file()
)

params, hp, lags, ckpt_extra = vs.load_checkpoint(
    str(DATA_DIR / "pretrained_ct_mhsa_ds003500_sel_d32_f16.npz"), as_jax=False
)
with np.load(DATA_DIR / "ds003500_sel_targets.npz", allow_pickle=False) as zf:
    emp = {k: zf[k] for k in zf.files}
with open(DATA_DIR / "ds003500_sel_attribution.json", "r", encoding="utf-8") as f:
    emp_meta = json.load(f)

_, _, region_names = vs.load_right_connectome(int(hp.mhsa.n_regions))
logging.getLogger("tvb.basic.readers").setLevel(logging.ERROR)

n_saccades = int(ckpt_extra.get("n_saccades", 6))
rt_params = ckpt_extra.get("rt_params", {"t0_s": 0.34, "dt_fix_s": 0.14, "thresh": 0.74})
print(
    f"Loaded float16 d_model={hp.mhsa.d_model} CT-MHSA ({hp.mhsa.n_regions} bilateral ROIs, "
    f"{n_saccades} saccades, steps_per_token={hp.mhsa.steps_per_token}) | "
    f"JAX in sys.modules? {'jax' in sys.modules}"
)

# %% [markdown]
# ## 1. Visual Search Stimuli & Zero-Leakage Foveated Retina (`Probe 0`)
#
# At Fixation 0 (`gaze = (0, 0)`), the ventral foveal CNN inspects only the central `24x24` crop (`[52:76, 52:76]` in pixels), while the dorsal periphery averages RGB energy on a coarse `8x8` grid (`16x16`-pixel tiles) with radial extent cues (`use_periph_radial=True`) and **zero fine orientation leakage** (`vs.probe_0_zero_leakage`).
# - In **`Single (N=1)`** displays, the item sits at `(0, 0)` inside the Fixation-0 fovea (`128`-px center).
# - In **`3x3 Array (N=9)`** displays, `8` surrounding items at `+-0.48` sit completely outside the Fixation-0 `24x24` foveal crop (`> 18 px` gap), requiring saccadic exploration.

# %%
p0 = vs.probe_0_zero_leakage(batch_size=64, n_objects=4)
print(
    f"Probe 0 verified: max_fovea0={p0['max_fovea0']:.1e}, "
    f"max_periph_bar_diff={p0['max_periph_diff']:.1e}, min_target_sum={p0['min_target_patch_sum']:.1f}"
)

rng_vis = np.random.default_rng(202501)
demo_modes = [
    ("Feature Single (N=1)\nTarget: Yellow", "feature", 1),
    ("Feature 3x3 Array (N=9)\nTarget: Yellow", "feature", 9),
    ("Conjunction Single (N=1)\nTarget: Red Triangle", "conjunction", 1),
    ("Conjunction 3x3 Array (N=9)\nTarget: Red Triangle", "conjunction", 9),
]

fig, axes = plt.subplots(2, 4, figsize=(13, 6.2))
for col, (title_s, m_s, ssz) in enumerate(demo_modes):
    # Draw until we grab a Target Present trial with outer target when N=9
    while True:
        bk = vs.generate_array_search_batch_np(rng_vis, batch_size=8, set_size=ssz, search_mode=m_s)
        cand = [
            i for i in range(8)
            if bk.labels[i] == 0 and (ssz == 1 or np.linalg.norm(bk.target_coords[i]) > 0.25)
        ]
        if cand:
            idx0 = cand[0]
            break
    img0 = bk.images[idx0]
    fov0 = vs_agent.extract_patches_np(img0[None], np.zeros((1, 2), dtype=np.float32), patch_size=24)[0]
    periph0 = img0.reshape(8, 16, 8, 16, 3).mean(axis=(1, 3))

    ax = axes[0, col]
    ax.imshow(np.clip(img0, 0.0, 1.0))
    ax.add_patch(Rectangle((52, 52), 24, 24, fill=False, edgecolor="white", lw=1.4, ls="--"))
    tx_px = (bk.target_coords[idx0, 0] + 1.0) * 64.0
    ty_px = (bk.target_coords[idx0, 1] + 1.0) * 64.0
    ax.scatter([tx_px], [ty_px], marker="+", s=90, c="lime", lw=1.6)
    ax.set_title(title_s, fontsize=9.5)
    ax.set_xticks([])
    ax.set_yticks([])

    ax_p = axes[1, col]
    ax_p.imshow(np.clip(periph0 / (periph0.max() + 1e-6), 0.0, 1.0), interpolation="nearest")
    ax_p.set_title("Fix-0 8x8 Coarse Periphery", fontsize=8.5)
    ax_p.set_xticks([])
    ax_p.set_yticks([])
    # Inset showing the Fix-0 24x24 foveal crop
    ax_ins = ax_p.inset_axes([0.04, 0.04, 0.34, 0.34])
    ax_ins.imshow(np.clip(fov0, 0.0, 1.0))
    ax_ins.set_xticks([])
    ax_ins.set_yticks([])
    for sp in ax_ins.spines.values():
        sp.set_edgecolor("white")
        sp.set_linewidth(1.0)

axes[0, 0].set_ylabel("128x128 Input\n(+ target, -- Fix-0 fovea)", fontsize=9)
axes[1, 0].set_ylabel("8x8 Periphery\n(inset: 24x24 Fix-0 fovea)", fontsize=9)
fig.suptitle("OpenNeuro ds003500 Selective Attention Paradigm & Dual-Stream Retina", fontsize=12, y=0.98)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Persistent C++ Active Search Session with Simultaneous Live `EEG` & `Balloon–Windkessel BOLD`
#
# Here we open a single `VisualSearchCppSession` configured with:
# - **Cortical microcircuit**: 76 bilateral CoCoMac ROIs with learned anatomical & cross-hemispheric `VariationalConnectivity` delays (`dt = 5 ms`, `6` cortical micro-steps per fixation -> `210 ms` per 6-saccade trial).
# - **Live TVB monitors**: 65-channel `EEG` (`period = 5.0 ms` -> `42` samples/trial) and `BalloonWindkessel` regional BOLD (`period = 30.0 ms` -> `7` samples/trial).

# %%
rng_ep = np.random.default_rng(202509)
def _sample_present_array(mode_s: str, n_batch: int = 16):
    imgs, tids, lbls, tc, oc = [], [], [], [], []
    while len(imgs) < n_batch:
        bk = vs.generate_array_search_batch_np(rng_ep, batch_size=32, set_size=9, search_mode=mode_s)
        for i in range(32):
            if len(imgs) == 0 and (bk.labels[i] != 0 or np.linalg.norm(bk.target_coords[i]) < 0.25):
                continue
            imgs.append(bk.images[i])
            tids.append(bk.task_ids[i])
            lbls.append(bk.labels[i])
            tc.append(bk.target_coords[i])
            oc.append(bk.object_coords[i])
            if len(imgs) == n_batch:
                break
    return (
        np.stack(imgs, axis=0),
        np.asarray(tids, dtype=np.int32),
        np.asarray(lbls, dtype=np.int32),
        np.stack(tc, axis=0),
    )

f_imgs, f_tids, f_lbls, f_tc = _sample_present_array("feature", 16)
c_imgs, c_tids, c_lbls, c_tc = _sample_present_array("conjunction", 16)

with vs.VisualSearchCppSession(
    params, hp, batch_size=16, enable_eeg=True, eeg_period=5.0, enable_bold=True, bold_period=30.0
) as sess:
    f_lo, f_pos, _, f_surp, f_mons = vs.rollout_cpp_episodes(
        sess, hp, f_imgs, f_tids, n_saccades=n_saccades, deterministic=True, deterministic_conn=True,
        drain_monitors=True, full_surprise_trace=True,
    )
    c_lo, c_pos, _, c_surp, c_mons = vs.rollout_cpp_episodes(
        sess, hp, c_imgs, c_tids, n_saccades=n_saccades, deterministic=True, deterministic_conn=True,
        drain_monitors=True, full_surprise_trace=True,
    )

t_eeg_c, d_eeg_c = c_mons["eeg"]
t_bw_c, d_bw_c = c_mons["bold"]
eeg_ep0 = d_eeg_c[0, :, 0, :, 0]
bw_ep0 = d_bw_c[0, :, 0, :, 0]
print(
    f"Attached C++ monitors drained cleanly: EEG={d_eeg_c.shape} ({len(t_eeg_c)} samples @ 5ms), "
    f"BOLD={d_bw_c.shape} ({len(t_bw_c)} samples @ 30ms)"
)

def _hazard_stop_probs(probs_btc: np.ndarray, thresh: float = 0.74, temp: float = 0.08):
    max_p = np.max(probs_btc, axis=-1)
    h = 1.0 / (1.0 + np.exp(-np.clip((max_p[:, :-1] - thresh) / temp, -40.0, 40.0)))
    surv = np.concatenate([np.ones((probs_btc.shape[0], 1)), np.cumprod(1.0 - h[:, :-1], axis=1)], axis=1)
    pe = h * surv
    pf = np.maximum(1.0 - np.sum(pe, axis=1, keepdims=True), 0.0)
    return np.concatenate([pe, pf], axis=1)

f_probs = eb.softmax_np(f_lo, axis=-1)
c_probs = eb.softmax_np(c_lo, axis=-1)
f_stop = _hazard_stop_probs(f_probs, thresh=float(rt_params["thresh"]))
c_stop = _hazard_stop_probs(c_probs, thresh=float(rt_params["thresh"]))

fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8))

# Panel 1: Feature-Array scanpath
ax = axes[0, 0]
ax.imshow(np.clip(f_imgs[0], 0.0, 1.0), extent=[-1, 1, 1, -1])
ax.plot(f_pos[0, :, 0], f_pos[0, :, 1], "-o", color="white", lw=2.0, ms=5, label="Gaze path")
ax.scatter([f_tc[0, 0]], [f_tc[0, 1]], marker="*", s=180, c="lime", zorder=6, label="Target (Yellow)")
for k in range(len(f_pos[0])):
    ax.text(f_pos[0, k, 0] + 0.05, f_pos[0, k, 1] - 0.05, f"{k}", color="yellow", fontsize=8.5, fontweight="bold")
ax.set_title(f"Feature Array Scanpath (Pred: {'Present' if np.argmax(f_lo[0, -1]) == 0 else 'Absent'})")
ax.set_xlabel("x (norm)")
ax.set_ylabel("y (norm)")
ax.legend(fontsize=8, loc="lower right")

# Panel 2: Conjunction-Array scanpath
ax = axes[0, 1]
ax.imshow(np.clip(c_imgs[0], 0.0, 1.0), extent=[-1, 1, 1, -1])
ax.plot(c_pos[0, :, 0], c_pos[0, :, 1], "-o", color="white", lw=2.0, ms=5, label="Gaze path")
ax.scatter([c_tc[0, 0]], [c_tc[0, 1]], marker="*", s=180, c="lime", zorder=6, label="Target (Red Triangle)")
for k in range(len(c_pos[0])):
    ax.text(c_pos[0, k, 0] + 0.05, c_pos[0, k, 1] - 0.05, f"{k}", color="cyan", fontsize=8.5, fontweight="bold")
ax.set_title(f"Conjunction Array Scanpath (Pred: {'Present' if np.argmax(c_lo[0, -1]) == 0 else 'Absent'})")
ax.set_xlabel("x (norm)")
ax.set_ylabel("y (norm)")
ax.legend(fontsize=8, loc="lower right")

# Panel 3: Epistemic Belief & Decision-Stop Hazard across fixations
ax = axes[1, 0]
fix_ax = np.arange(n_saccades + 1)
ax.plot(fix_ax, np.mean(f_probs[f_lbls == 0, :, 0], axis=0), "-o", color="#eab308", lw=2.0, label="Feat Present P(Present)")
ax.plot(fix_ax, np.mean(c_probs[c_lbls == 0, :, 0], axis=0), "-s", color="#dc2626", lw=2.0, label="Conj Present P(Present)")
ax.bar(fix_ax - 0.14, np.mean(f_stop, axis=0), width=0.26, alpha=0.32, color="#eab308", label="Feat p_stop")
ax.bar(fix_ax + 0.14, np.mean(c_stop, axis=0), width=0.26, alpha=0.32, color="#dc2626", label="Conj p_stop")
ax.set_xticks(fix_ax)
ax.set_ylim(0.0, 1.05)
ax.set_xlabel("Fixation Index")
ax.set_ylabel("Probability / Hazard")
ax.set_title("Pop-Out vs Serial Decision Accumulation")
ax.legend(fontsize=8)

# Panel 4: Live EEG + Balloon-Windkessel BOLD during Conjunction Episode 0
ax = axes[1, 1]
for idx_r, nm_r, col_r in [(vs.IDX_R_V1, "rV1", "#2563eb"), (vs.IDX_R_FEF, "rFEF", "#16a34a"), (vs.IDX_R_PFC, "rPFCDL", "#9333ea")]:
    ax.plot(t_bw_c, bw_ep0[:, idx_r], "-o", lw=1.8, ms=4, color=col_r, label=f"BOLD {nm_r}")
ax2 = ax.twinx()
ax2.plot(t_eeg_c, np.mean(eeg_ep0[:, :8], axis=-1), color="#64748b", alpha=0.55, lw=1.1, label="Mean Occipital EEG")
ax.set_xlabel("Episode Time (ms)")
ax.set_ylabel("Live BOLD (% dS/S)")
ax2.set_ylabel("Live EEG dipole (a.u.)")
ax.set_title("Live C++ Multimodal Monitors (Conj Array Ep 0)")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")

fig.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Quantitative Behavioral & `468 s` Scanner fMRI Validation vs Held-Out `Test` Humans (`n = 8`)
#
# Next we evaluate the reloaded `float16` model across all 4 `Sel` conditions (`B = 128` episodes/condition in one persistent C++ session) and integrate full `156`-TR (`468 s`, `dt_bold = 0.05 s`) Feature and Conjunction scanner runs using TVB's `0.0039 Hz` DCT + `SPM` HRF GLM bridge, comparing directly against **unseen Held-Out `Test` (`n = 8`)** humans and `Train-vs-Test` noise ceilings.

# %%
EVAL_MODES = [
    ("Feat19Sel_single", "feature", 1),
    ("Feat19Sel_array", "feature", 9),
    ("Conj19Sel_single", "conjunction", 1),
    ("Conj19Sel_array", "conjunction", 9),
]
rng_ev = np.random.default_rng(9991)
model_beh = {}
B_eval = 128

with vs.VisualSearchCppSession(params, hp, batch_size=B_eval) as sess_ev:
    for key, mode_s, ssz in EVAL_MODES:
        bk = vs.generate_array_search_batch_np(rng_ev, batch_size=B_eval, set_size=ssz, search_mode=mode_s)
        lo_all, _, _, _, _ = vs.rollout_cpp_episodes(
            sess_ev, hp, bk.images, bk.task_ids, n_saccades=n_saccades, deterministic=True, deterministic_conn=True
        )
        preds = np.argmax(lo_all[:, -1, :], axis=-1)
        probs = eb.softmax_np(lo_all, axis=-1)
        rts = eb.predict_differentiable_rt(
            probs, t0_s=float(rt_params["t0_s"]), dt_fix_s=float(rt_params["dt_fix_s"]), thresh=float(rt_params["thresh"])
        )
        model_beh[key] = {
            "acc": float(np.mean(preds == bk.labels)),
            "rt": float(np.mean(rts)),
            "rt_sem": float(np.std(rts) / np.sqrt(B_eval)),
        }

# 468s continuous scanner fMRI simulation (dt_bold = 0.05 s, TR = 3.0 s, 156 vols)
tr_s = float(emp["tr_s"])
n_vols = int(emp["n_vols"])
roi_labels_100 = [str(x) for x in emp["roi_labels_100"]]
mappings = eb.build_schaefer100_mappings(roi_labels_100)
logging.getLogger("tvb.basic.readers").setLevel(logging.ERROR)
P_homol = mappings["P_homol"].astype(np.float32)
groups = mappings["groups"]
F_dct = eb.make_dct_filter_matrix(n_vols, tr_s, 0.0039).astype(np.float32)
tri_100 = np.triu_indices(100, k=1)

rng_pr = np.random.default_rng(202605)
p_imgs_l, p_tids_l = [], []
for _, mode_s, ssz in EVAL_MODES:
    bp = vs.generate_array_search_batch_np(rng_pr, batch_size=4, set_size=ssz, search_mode=mode_s)
    p_imgs_l.append(bp.images)
    p_tids_l.append(bp.task_ids)
rest_imgs = np.zeros((4, 128, 128, 3), dtype=np.float32)
rest_imgs[:, 62:66, 63:65, :] = 0.25
rest_imgs[:, 63:65, 62:66, :] = 0.25
probe_imgs = np.concatenate(p_imgs_l + [rest_imgs], axis=0)
probe_tids = np.concatenate(p_tids_l + [np.zeros((4,), dtype=np.int32)], axis=0)

trainer_ro = train_backend.CppVisualSearchTrainer(params, hp, lags, backend="cpu-openmp")
pr_ro = eb.probe_bold_drives_cpp(trainer_ro, probe_imgs, probe_tids, 4, 4, n_saccades=2)
c_eff = vs_agent.sample_connectome_np(params, hp, None, 1, deterministic=True)[0][0]

def _build_sel_sched(blocks: np.ndarray, dt_b: float, off: int):
    tot_s = n_vols * tr_s
    ns = int(round(tot_s / dt_b))
    ts = np.arange(ns, dtype=np.float64) * dt_b
    sc = np.full((ns,), -1, dtype=np.int32)
    dt_h = 0.25
    nh = int(round(tot_s / dt_h))
    th = np.arange(nh, dtype=np.float64) * dt_h
    cm = np.zeros((nh,), dtype=np.float32)
    for o, d, a in blocks:
        c = off + (1 if float(a) > 0.5 else 0)
        for k in range(18):
            t0 = float(o) + 2.6 + k * 2.0
            t1 = min(float(o) + float(d), t0 + 1.4)
            sc[(ts >= t0) & (ts < t1)] = c
        cm[(th >= float(o)) & (th < float(o) + float(d))] = 1.0 if float(a) > 0.5 else -1.0
    hrf = eb.spm_hrf_np(dt_h)
    sh = int(round(tr_s / dt_h))
    return sc, np.column_stack([np.convolve(np.ones_like(cm), hrf)[:nh][::sh][:n_vols], np.convolve(cm, hrf)[:nh][::sh][:n_vols]]).astype(np.float32)

dt_eval_b = 0.05
w_eval = int(round(5.0 / dt_eval_b))
sc_f, xf = _build_sel_sched(emp["blocks_feat_sel"], dt_eval_b, 0)
sc_c, xc = _build_sel_sched(emp["blocks_conj_sel"], dt_eval_b, 2)
nz_f = eb.make_ou_noise_np(len(sc_f), 76, dt_eval_b, seed=701, sigma_base=0.075)
nz_c = eb.make_ou_noise_np(len(sc_c), 76, dt_eval_b, seed=702, sigma_base=0.075)

out_f = eb.simulate_continuous_run_bold(
    pr_ro["cond_drives"], sc_f, pr_ro["rest_drive"], nz_f, dt_eval_b, tr_s, P_homol,
    F_filter=F_dct, X_glm=xf, warmup_steps=w_eval, c_eff_76=c_eff,
)
out_c = eb.simulate_continuous_run_bold(
    pr_ro["cond_drives"], sc_c, pr_ro["rest_drive"], nz_c, dt_eval_b, tr_s, P_homol,
    F_filter=F_dct, X_glm=xc, warmup_steps=w_eval, c_eff_76=c_eff,
)

fc_sim = (0.5 * (out_f["fc_100"] + out_c["fc_100"])).astype(np.float32)
glm_sim = (0.5 * (out_f["glm_betas_100"][:, 1] + out_c["glm_betas_100"][:, 1])).astype(np.float32)
_, sim_eff_rank, _ = eb.fc_spectrum_vjp_np(fc_sim)

test_fc_sel = np.asarray(emp["test_fc_sel"], dtype=np.float32)
test_glm_as = np.asarray(emp["test_glm_arr_minus_sng"], dtype=np.float32)
test_ts_conj_sel = np.asarray(emp["test_ts_conj_sel"], dtype=np.float32)
test_beh = emp_meta["cohorts"]["test"]["behavior"]
ceilings = emp_meta["noise_ceilings_train_vs_test"]

glm_split = eb.compute_split_glm_metrics(glm_sim, test_glm_as, groups)
fc_r_test = eb.corr_np(fc_sim[tri_100], test_fc_sel[tri_100])
post = vs.summarize_connectome_posterior(params, hp, region_names, top_k=8)

vis_idx = np.asarray(groups["vis"], dtype=np.int32)
dors_idx = np.asarray([i for i, n in enumerate(roi_labels_100) if "DorsAttn" in n], dtype=np.int32)
ts_vis_sim = np.mean(out_c["bold_100_filt"][vis_idx], axis=0)
ts_vis_emp = np.mean(test_ts_conj_sel[vis_idx], axis=0)
ts_dors_sim = np.mean(out_c["bold_100_filt"][dors_idx], axis=0)
ts_dors_emp = np.mean(test_ts_conj_sel[dors_idx], axis=0)

print(
    f"Behavior (f16 Model vs Test Humans): "
    f"Feat Acc 1/9={model_beh['Feat19Sel_single']['acc']:.2f}/{model_beh['Feat19Sel_array']['acc']:.2f} "
    f"(H: {test_beh['Feat19Sel_single_acc']['mean']:.2f}/{test_beh['Feat19Sel_array_acc']['mean']:.2f}), "
    f"Conj Acc 1/9={model_beh['Conj19Sel_single']['acc']:.2f}/{model_beh['Conj19Sel_array']['acc']:.2f} "
    f"(H: {test_beh['Conj19Sel_single_acc']['mean']:.2f}/{test_beh['Conj19Sel_array_acc']['mean']:.2f})"
)
print(
    f"Set-Size RT Slopes: Feat={model_beh['Feat19Sel_array']['rt']-model_beh['Feat19Sel_single']['rt']:+.3f}s "
    f"(H: {test_beh['Feat19Sel_array_rt']['mean']-test_beh['Feat19Sel_single_rt']['mean']:+.3f}s) | "
    f"Conj={model_beh['Conj19Sel_array']['rt']-model_beh['Conj19Sel_single']['rt']:+.3f}s "
    f"(H: {test_beh['Conj19Sel_array_rt']['mean']-test_beh['Conj19Sel_single_rt']['mean']:+.3f}s)"
)
print(
    f"Held-Out Test fMRI: FC r={fc_r_test:.3f} (ceil {ceilings['fc_sel_pearson_r']:.3f}), "
    f"EffRank={sim_eff_rank:.1f} (H: {emp_meta['cohorts']['test']['fc_sel_spectrum']['eff_rank']:.1f}) | "
    f"Arr>Sng All-100 r={glm_split['r_all_100']:.3f} (ceil {ceilings['arr_minus_sng_all_100_r']:.3f}), "
    f"NonVis-87 r={glm_split['r_nonvis_87']:.3f} (ceil {ceilings['arr_minus_sng_nonvis_87_r']:.3f})"
)

# Comprehensive 2x3 Scientific Summary Figure
fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))

# 1. Set-size RT slopes
ax = axes[0, 0]
x_ss = np.array([0, 1])
m_frt = [model_beh["Feat19Sel_single"]["rt"], model_beh["Feat19Sel_array"]["rt"]]
m_crt = [model_beh["Conj19Sel_single"]["rt"], model_beh["Conj19Sel_array"]["rt"]]
h_frt = [test_beh["Feat19Sel_single_rt"]["mean"], test_beh["Feat19Sel_array_rt"]["mean"]]
h_fsem = [test_beh["Feat19Sel_single_rt"]["sem"], test_beh["Feat19Sel_array_rt"]["sem"]]
h_crt = [test_beh["Conj19Sel_single_rt"]["mean"], test_beh["Conj19Sel_array_rt"]["mean"]]
h_csem = [test_beh["Conj19Sel_single_rt"]["sem"], test_beh["Conj19Sel_array_rt"]["sem"]]
ax.plot(x_ss, m_frt, "-o", color="#ca8a04", lw=2.2, label="Model Feature")
ax.plot(x_ss, m_crt, "-s", color="#dc2626", lw=2.2, label="Model Conjunction")
ax.errorbar(x_ss, h_frt, yerr=h_fsem, fmt="--o", color="#854d0e", alpha=0.8, lw=1.6, capsize=4, label="Human Feature (Test)")
ax.errorbar(x_ss, h_crt, yerr=h_csem, fmt="--s", color="#7f1d1d", alpha=0.8, lw=1.6, capsize=4, label="Human Conj (Test)")
ax.set_xticks(x_ss, ["Single (N=1)", "3x3 Array (N=9)"])
ax.set_ylabel("Reaction Time (s)")
ax.set_title("Set-Size RT: Pop-Out vs Serial Search")
ax.legend(fontsize=7.5)

# 2. Set-size Accuracy
ax = axes[0, 1]
m_lbls = ["Feat 1", "Feat 9", "Conj 1", "Conj 9"]
m_acc = [model_beh[k]["acc"] for k, _, _ in EVAL_MODES]
h_acc = [
    test_beh["Feat19Sel_single_acc"]["mean"],
    test_beh["Feat19Sel_array_acc"]["mean"],
    test_beh["Conj19Sel_single_acc"]["mean"],
    test_beh["Conj19Sel_array_acc"]["mean"],
]
xm = np.arange(4)
w = 0.34
ax.bar(xm - w / 2, m_acc, w, color="#2563eb", label="CT-MHSA (f16)")
ax.bar(xm + w / 2, h_acc, w, color="#10b981", label="Held-Out Test Humans")
ax.set_ylim(0.45, 1.06)
ax.set_xticks(xm, m_lbls)
ax.set_ylabel("Accuracy")
ax.set_title("Behavioral Accuracy (Sel Split)")
ax.legend(fontsize=8)

# 3. 468s Scanner Conjunction BOLD Traces
ax = axes[0, 2]
t_tr = np.arange(n_vols) * tr_s
for o, d, a in emp["blocks_conj_sel"]:
    if float(a) > 0.5:
        ax.axvspan(float(o), float(o) + float(d), color="#fee2e2", alpha=0.6)
ax.plot(t_tr, ts_vis_sim, color="#2563eb", lw=1.5, label=f"Model Vis (r={eb.corr_np(ts_vis_sim, ts_vis_emp):.2f})")
ax.plot(t_tr, ts_vis_emp, color="#1e3a8a", ls="--", lw=1.2, alpha=0.85, label="Test Vis Humans")
ax.plot(t_tr, ts_dors_sim - 2.2, color="#16a34a", lw=1.5, label="Model DorsAttn (-2.2z)")
ax.plot(t_tr, ts_dors_emp - 2.2, color="#14532d", ls="--", lw=1.2, alpha=0.85, label="Test DorsAttn (-2.2z)")
ax.set_xlim(0, n_vols * tr_s)
ax.set_xlabel("Scanner Time (s) [shaded = Array blocks]")
ax.set_ylabel("Z-Scored BOLD")
ax.set_title("468 s Conjunction Run Timecourse")
ax.legend(fontsize=7, loc="upper right", ncol=2)

# 4. 100-parcel Array > Single GLM contrast
ax = axes[1, 0]
vis_mask = np.zeros(100, dtype=bool)
vis_mask[groups["vis"]] = True
ax.scatter(test_glm_as[~vis_mask], glm_sim[~vis_mask], s=22, alpha=0.8, color="#2563eb", label=f"NonVis-87 (r={glm_split['r_nonvis_87']:.2f})")
ax.scatter(test_glm_as[vis_mask], glm_sim[vis_mask], s=32, alpha=0.9, color="#dc2626", marker="^", label=f"Vis-13 (r={glm_split['r_vis_13']:.2f})")
ax.axhline(0.0, color="gray", lw=0.7, ls=":")
ax.axvline(0.0, color="gray", lw=0.7, ls=":")
ax.set_xlabel("Held-Out Test Human Array > Single Beta")
ax.set_ylabel("Model Array > Single Beta")
ax.set_title(f"Array > Single GLM (All-100 r={glm_split['r_all_100']:.2f}, ceil={ceilings['arr_minus_sng_all_100_r']:.2f})")
ax.legend(fontsize=8)

# 5. Split FC matrix
ax = axes[1, 1]
fc_split = np.tril(fc_sim, -1) + np.triu(test_fc_sel, 1) + np.eye(100, dtype=np.float32)
im = ax.imshow(fc_split, vmin=-0.5, vmax=0.8, cmap="RdBu_r")
ax.plot([0, 99], [0, 99], color="black", lw=0.8, ls="--")
ax.set_title(f"Schaefer-100 FC (Lower: Model | Upper: Test, r={fc_r_test:.2f})")
ax.set_xlabel("Parcel index (LH 0..49 | RH 50..99)")
ax.set_ylabel("Parcel index")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# 6. Top learned VariationalConnectivity tracts
ax = axes[1, 2]
top_edges = post["top_modified_anatomical"][:6]
e_labels = [f"{e['src']}->{e['dst']}" for e in top_edges][::-1]
e_snr = [e["snr"] for e in top_edges][::-1]
y_e = np.arange(len(e_labels))
cols_e = ["#dc2626" if e["mu"] > 0 else "#2563eb" for e in top_edges][::-1]
ax.barh(y_e, e_snr, color=cols_e, alpha=0.85)
ax.set_yticks(y_e, e_labels, fontsize=8)
ax.set_xlabel("Posterior |mu| / sigma (SNR)")
ax.set_title(f"Top Learned Tracts (mean_anat_snr={post['mean_anat_snr']:.2f})")

fig.tight_layout()
if os.environ.get("TVB_SAVE_DEMO_FIG") == "1":
    fig_dir = (Path(__file__).resolve().parent / "figures") if "__file__" in globals() else Path("tvb_documentation/demos/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "cpp_ct_mhsa_visual_search.png", dpi=110)
plt.show()

print(f"Completed zero-JAX inference walkthrough in {time.perf_counter() - t_demo_start:.1f}s")

# %% [markdown]
# ### Key Scientific Takeaways
# 1. **Parallel Pop-Out vs Serial Scanning**: Yellow targets in `Feature` arrays produce strong `8x8` peripheral chromatic contrast, yielding fast `~1`-saccade foveation (`+0.09–0.12 s` set-size slope), whereas `Conjunction` (`red triangle`) requires serial foveations across distractors (`+0.19 s` slope, closely matching Held-Out `Test` human RTs).
# 2. **Interpretable Mechanistic Limit in `Conj9`**: While `Single (N=1)` and `Feature` arrays reach `98–100%` accuracy, `Conjunction 3x3` plateaus around `~70–75%` without a discrete symbolic working-memory slot latch because multiple high-contrast distractors partially overwrite continuous fast-weight memory `M` across `6` saccades.
# 3. **Joint Behavioral & Neuroimaging Fit**: Fitting `Train` (`n=18`) fMRI alongside behavior drives generalized `Test` (`n=8`) FC correlations, rank expansion toward the human spectrum, and distributed frontoparietal `Array > Single` BOLD selectivity while tightening posteriors over visual–FEF–PFC anatomical pathways.
#
# To inspect or reproduce the full C++ training & homotopy pipeline, see **`cpp_ct_mhsa_visual_search_training.ipynb`**.
