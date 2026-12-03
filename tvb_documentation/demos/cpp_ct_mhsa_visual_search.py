# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Closed-Loop Cortico-Thalamic MHSA Active Visual Search with Simultaneous EEG & Balloon–Windkessel BOLD
#
# This demo shows how The Virtual Brain's `cpp` v2 IR engine executes
# closed-loop active inference with the **Cortico-Thalamic Multi-Head
# Self-Attention** (`CorticoThalamicMHSA`) neural mass, a right-hemisphere
# `VariationalConnectivity` connectome with causal tract delays, and live
# multimodal `EEG` + `BalloonWindkessel` monitors inside persistent C++ sessions
# (`IrBatchRunner` / `IrRunner`).
#
# **Architecture**
#
# - **Cortical microcircuit**: Each of 38 right-hemisphere ROIs from
#   `connectivity_76.zip` runs a multi-head delta-rule fast-weight memory block
#   $M_n$ driven by delayed cortico-cortical afferents (`idelays = {0, 1, 2}`
#   corresponding to causal lags $\{1, 2, 3\}$ at $\Delta t = 5\,\text{ms},
#   v_c = 10\,\text{m/s}$).
# - **Active visual search loop**: On every fixation, peripheral `8x8` PointNet
#   features (with zero bar-orientation leakage) and foveal `24x24` high-acuity
#   features drive `rV1`, `rPCIP` (gaze position), and `rPFC` (task cue).
#   The TVB C++ session integrates `steps_per_token=10` micro-steps, updating
#   cortical states and emitting EEG dipole and hemodynamic drive VOIs.
# - **Zero-dependency inference**: No `jax` or `optax` import is required to load
#   checkpoints or execute closed-loop inference and live multimodal monitoring.

# %%
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

from tvb.simulator import active  # noqa: F401
import tvb.simulator.active.vsearch as vs

print("JAX loaded at vsearch import?", "jax" in sys.modules)

# %% [markdown]
# ## 1. Load Checkpoint or Initialize & Quick-Train Model
#
# We search `TVB_VSEARCH_CKPT_DIR` (or a sibling `vbjax` run directory) for a
# pretrained Feature search checkpoint. If none is present locally, we fall back
# cleanly to an initialized + fast mini-trained parameter set so this notebook
# always executes end-to-end without external files.

# %%
candidate_dirs = [
    os.environ.get("TVB_VSEARCH_CKPT_DIR", ""),
    "/home/marmaduke@lnn.timone.univ-mrs.fr/.gemini/antigravity-cli/worktrees/vbjax/review_mhsa_vsearch/runs/ablation_suite/vsearch_feature_v2",
    "/home/marmaduke@lnn.timone.univ-mrs.fr/.gemini/antigravity-cli/worktrees/vbjax/review_mhsa_vsearch/runs/vsearch_feature",
]
ckpt_path = next(
    (os.path.join(d, "checkpoint.pkl") for d in candidate_dirs if d and os.path.exists(os.path.join(d, "checkpoint.pkl"))),
    None,
)

if ckpt_path is not None:
    print(f"Loading trained checkpoint: {ckpt_path}")
    params, hp, lags, extra = vs.load_checkpoint(ckpt_path, as_jax=False)
    print("JAX loaded after load_checkpoint?", "jax" in sys.modules)
else:
    print("No external checkpoint found; initializing & running fast 4-step demo calibration...")
    try:
        params, hp, lags, _ = vs.train_visual_search(
            passive_warmup_steps=2,
            train_steps=2,
            batch_size=8,
            n_saccades=2,
            n_objects=2,
            curriculum="2",
            steps_per_token=6,
            log_every=2,
            save_artifacts=False,
        )
        params = vs.agent._tree_to_numpy(params)
        lags = np.asarray(lags, dtype=np.int32)
    except ImportError:
        c_anat, lengths, _ = vs.load_right_connectome(38)
        hp = vs.default_visual_search_hp(steps_per_token=6)
        lags, _ = vs.make_causal_lags_np(lengths, dt=hp.mhsa.dt, v_c=hp.mhsa.v_c)
        from tvb.simulator.models import CorticoThalamicMHSA
        m_tmp = CorticoThalamicMHSA(n_heads=hp.mhsa.n_heads, d_k=hp.mhsa.d_k, d_v=hp.mhsa.d_v, d_model=hp.mhsa.d_model, per_region_weights=True)
        m_tmp._ensure_weights(n_nodes=38)
        D, c1, c2, pc = hp.mhsa.d_model, hp.fovea_channels[0], hp.fovea_channels[1], hp.periph_channels
        rs = np.random.RandomState(0)
        core = vs.CTMHSAParams(
            m_tmp.W_Q, m_tmp.W_K, m_tmp.W_V, m_tmp.W_Y, c_anat, m_tmp.A, m_tmp.ln_gamma, m_tmp.ln_beta
        )
        params = vs.VisualSearchParams(
            core=core,
            conn_mu=np.zeros((38, 38), dtype=np.float32),
            conn_logvar=np.full((38, 38), -6.0, dtype=np.float32),
            fovea_conv1_w=(rs.randn(3, 3, 3, c1) * 0.1).astype(np.float32),
            fovea_conv1_b=np.zeros((c1,), dtype=np.float32),
            fovea_conv2_w=(rs.randn(3, 3, c1, c2) * 0.1).astype(np.float32),
            fovea_conv2_b=np.zeros((c2,), dtype=np.float32),
            fovea_out_w=(rs.randn(c2 * 4, D) * 0.1).astype(np.float32),
            fovea_out_b=np.zeros((D,), dtype=np.float32),
            fovea_ln_gamma=np.ones((D,), dtype=np.float32),
            fovea_ln_beta=np.zeros((D,), dtype=np.float32),
            periph_conv_w=(rs.randn(1, 1, 15, pc) * 0.1).astype(np.float32),
            periph_conv_b=np.zeros((pc,), dtype=np.float32),
            periph_out_w=(rs.randn(2 * pc, D) * 0.1).astype(np.float32),
            periph_out_b=np.zeros((D,), dtype=np.float32),
            periph_ln_gamma=np.ones((D,), dtype=np.float32),
            periph_ln_beta=np.zeros((D,), dtype=np.float32),
            pos_embed_w=(rs.randn(2, D) * 0.1).astype(np.float32),
            pos_embed_b=np.zeros((D,), dtype=np.float32),
            task_embed=(rs.randn(hp.n_tasks, D) * 0.15).astype(np.float32),
            head_answer_w=(rs.randn(2 * D, hp.n_classes) * 0.1).astype(np.float32),
            head_answer_b=np.zeros((hp.n_classes,), dtype=np.float32),
            head_saccade_w=(rs.randn(D, 2) * 0.05).astype(np.float32),
            head_saccade_b=np.zeros((2,), dtype=np.float32),
            saccade_log_std=np.full((2,), np.log(0.40), dtype=np.float32),
            head_value_w=(rs.randn(D, 1) * 0.1).astype(np.float32),
            head_value_b=np.zeros((1,), dtype=np.float32),
        )
        params = vs.agent._upgrade_params(params, hp)

# %% [markdown]
# ## 2. Build Persistent C++ IR Session with Simultaneous EEG & Balloon–Windkessel Monitors
#
# Here we inspect the causal tract delays (`{1, 2, 3}` micro-steps -> `idelays = {0, 1, 2}`
# on `IntraProjection(causal_lags=True)`) and open a `VisualSearchCppSession`
# combining the 65-channel Brainstorm `EEG` leadfield (sliced to 38 RH ROIs)
# with a `BalloonWindkessel` hemodynamic monitor.

# %%
_, _, region_names = vs.load_right_connectome(hp.mhsa.n_regions)
sess = vs.VisualSearchCppSession(
    params,
    hp,
    batch_size=16,
    enable_eeg=True,
    eeg_period=5.0,
    enable_bold=True,
    bold_period=50.0,
)
print("Subnetwork model:", type(sess.model).__name__, "nvar:", sess.model.nvar)
print("VariationalConnectivity unique idelays:", np.unique(sess.projection.idelays).tolist())
print("Attached monitors:", [type(m).__name__ for m in sess.simulator.monitors])

# %% [markdown]
# ## 3. Diagnostic Probes (Zero Leakage, Belief Update, & Cue Vector Field) and Posterior Connectome

# %%
p0 = vs.probe_0_zero_leakage(batch_size=64, n_objects=4)
pa = vs.probe_a_belief_update(params, hp, lags, search_mode="feature", n_trials=32, engine="cpp")
pb = vs.probe_b_cue_vector_field(params, hp, lags, engine="cpp")
post = vs.summarize_connectome_posterior(params, hp, region_names, top_k=5)

print("Probe 0 (Zero Leakage):", p0)
print("Probe A (Forced Scanpath): stages =", pa["stages"], "P(true) =", [round(x, 3) for x in pa["p_true_trace"]], f"delta_P={pa['delta_p_target']:.3f}")
print(f"Probe B (Cue Cosine Sim): {pb['mean_cosine_similarity']:.3f} (norm={pb['mean_step_norm']:.3f})")
print(f"Connectome Posterior SNR: max_anat={post['max_anat_snr']:.2f}, max_new={post['max_new_snr']:.2f}")

# %% [markdown]
# ## 4. Closed-Loop Active Search Rollout + Live Multimodal Neuroimaging Drain

# %%
batch = vs.generate_batch_np(2025, batch_size=16, n_objects=4, search_mode="feature")
logits_all, pos_all, values_all, surp_all, mons = vs.rollout_cpp_episodes(
    sess,
    hp,
    batch.images,
    batch.task_ids,
    n_saccades=6,
    deterministic=True,
    deterministic_conn=True,
    drain_monitors=True,
    full_surprise_trace=True,
)
sess.close()

t_eeg, d_eeg = mons["eeg"]
t_bw, d_bw = mons["bold"]

preds_0 = np.argmax(logits_all[:, 0, :], axis=-1)
preds_T = np.argmax(logits_all[:, -1, :], axis=-1)
print(f"Closed-loop C++ rollout (B=16, N=4): Acc0={np.mean(preds_0 == batch.labels):.3f}, AccT={np.mean(preds_T == batch.labels):.3f}")
print(f"Drained EEG shape:  t={t_eeg.shape}, data={d_eeg.shape}")
print(f"Drained BOLD shape: t={t_bw.shape},  data={d_bw.shape}")

eeg_ep0 = d_eeg[0, :, 0, :, 0]
bw_ep0 = d_bw[0, :, 0, :, 0]
fc_eeg = np.corrcoef(eeg_ep0.T)
fc_bw = np.corrcoef(bw_ep0.T)
print("BOLD signal rank (ep 0):", int(np.linalg.matrix_rank(np.cov(bw_ep0.T))))
print("EEG  signal rank (ep 0):", int(np.linalg.matrix_rank(np.cov(eeg_ep0.T))))

# %% [markdown]
# ## 5. Visualize Scanpath, Belief / Surprise Traces, & Multimodal Brain Activity

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# Panel 1: Sample stimulus + closed-loop gaze scanpath
ax = axes[0, 0]
ax.imshow(batch.images[0], extent=[-1, 1, 1, -1])
ax.plot(pos_all[0, :, 0], pos_all[0, :, 1], "-o", color="white", lw=2, markersize=5, label="Gaze")
ax.scatter([batch.target_coords[0, 0]], [batch.target_coords[0, 1]], marker="*", s=160, color="yellow", zorder=5, label="Target")
ax.set_title("Closed-Loop Saccade Scanpath (Episode 0)")
ax.set_xlabel("x (norm)")
ax.set_ylabel("y (norm)")
ax.legend(loc="lower right", fontsize=8)

# Panel 2: Probe A forced belief trajectory + step-wise target probability
ax = axes[0, 1]
x_st = np.arange(len(pa["stages"]))
ax.bar(x_st, pa["p_true_trace"], color=["#64748b", "#f59e0b", "#10b981", "#3b82f6"])
ax.set_xticks(x_st)
ax.set_xticklabels(pa["stages"])
ax.set_ylim(0.0, 1.05)
ax.set_ylabel("Mean P(true label)")
ax.set_title("Probe A: Epistemic Belief Update & Memory Retention")

# Panel 3: Live EEG & BOLD traces for key ROIs (rV1, rFEF, rPFC)
ax = axes[1, 0]
for roi_idx, lbl in [(vs.IDX_R_V1, "rV1"), (vs.IDX_R_FEF, "rFEF"), (vs.IDX_R_PFC, "rPFC")]:
    ax.plot(t_bw, bw_ep0[:, roi_idx], "-o", lw=1.8, markersize=3, label=f"BOLD {lbl}")
ax2 = ax.twinx()
ax2.plot(t_eeg, np.mean(eeg_ep0[:, :10], axis=-1), color="gray", alpha=0.45, lw=1.0, label="Mean EEG (ch 0..9)")
ax.set_title("Simultaneous Balloon–Windkessel BOLD & EEG Traces")
ax.set_xlabel("Time (ms)")
ax.set_ylabel("BOLD (% dS/S)")
ax2.set_ylabel("EEG dipole (a.u.)")
ax.legend(loc="upper left", fontsize=8)

# Panel 4: Right-hemisphere BOLD functional connectivity
ax = axes[1, 1]
im = ax.imshow(np.nan_to_num(fc_bw), vmin=-1.0, vmax=1.0, cmap="RdBu_r")
ax.set_title("38-ROI RH BOLD Functional Connectivity (C++ Live Session)")
ax.set_xlabel("ROI index")
ax.set_ylabel("ROI index")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()
