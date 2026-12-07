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

"""Differentiable EEG/MEG & Balloon-Windkessel BOLD/FC forward monitors for CT-MHSA.

Pure NumPy by default (zero top-level JAX dependency) with exact analytical reverse-mode
VJPs for standalone ``_cpp_train`` workflows, plus transparent JAX compatibility when
called with JAX traced/device arrays.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# 12 canonical 10-20 EEG electrodes in connectivity_76 ALS coordinates
# (X: Posterior(-)->Anterior(+), Y: Right(-)->Left(+), Z: Inferior(-)->Superior(+))
EEG_SENSOR_SPECS: List[Tuple[str, Tuple[float, float, float]]] = [
    ("Oz", (-92.0, 0.0, -10.0)),
    ("O2", (-88.0, -28.0, -10.0)),
    ("O1", (-88.0, 28.0, -10.0)),
    ("PO8", (-68.0, -56.0, 18.0)),
    ("PO7", (-68.0, 56.0, 18.0)),
    ("P4", (-48.0, -52.0, 56.0)),
    ("Pz", (-48.0, 0.0, 78.0)),
    ("CPz", (-18.0, 0.0, 92.0)),
    ("Cz", (8.0, 0.0, 95.0)),
    ("FCz", (38.0, 0.0, 86.0)),
    ("F4", (58.0, -45.0, 55.0)),
    ("Fz", (68.0, 0.0, 65.0)),
]
EEG_SENSOR_NAMES: List[str] = [s[0] for s in EEG_SENSOR_SPECS]

_COCOMAC_GEOM_CACHE: Optional[Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None


def _is_jax(x: Any) -> bool:
    return type(x).__module__.startswith("jax")


def _xp(*arrs: Any):
    if any(_is_jax(a) for a in arrs if a is not None):
        import jax.numpy as jnp

        return jnp, True
    return np, False


def _load_cocomac76_geom(
    n_regions: int,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    global _COCOMAC_GEOM_CACHE
    if _COCOMAC_GEOM_CACHE is None:
        from tvb.datatypes.connectivity import Connectivity

        conn = Connectivity.from_file("connectivity_76.zip")
        conn.configure()
        names = [str(x) for x in conn.region_labels]
        centres = np.asarray(conn.centres, dtype=np.float32)
        orient = np.asarray(conn.orientations, dtype=np.float32)
        areas = np.asarray(conn.areas, dtype=np.float32)
        cortical = np.asarray(conn.cortical, dtype=np.float32)
        _COCOMAC_GEOM_CACHE = (names, centres, orient, areas, cortical)
    names, centres, orient, areas, cortical = _COCOMAC_GEOM_CACHE
    return (
        names[:n_regions],
        centres[:n_regions],
        orient[:n_regions],
        areas[:n_regions],
        cortical[:n_regions],
    )


def load_cortical_forward_geometry(n_regions: int = 38) -> Dict[str, Any]:
    """Load TVB cortical geometry and build quasi-static dipole lead-field matrix G."""
    names, centres_np, orient_np, areas_np, cortical_np = _load_cocomac76_geom(n_regions)
    pos_areas = areas_np[areas_np > 0]
    mean_area = float(np.mean(pos_areas)) if len(pos_areas) > 0 else 1.0
    area_norm = (areas_np / (mean_area + 1e-8)).astype(np.float32)

    sensors_np = np.asarray([s[1] for s in EEG_SENSOR_SPECS], dtype=np.float32)
    diff = sensors_np[:, None, :] - centres_np[None, :, :]
    dist2 = np.sum(diff ** 2, axis=-1)
    d0_cubed = 20.0 ** 3
    dist3 = (dist2 ** 1.5) + d0_cubed
    proj = np.sum(diff * orient_np[None, :, :], axis=-1)
    raw_gain = cortical_np[None, :] * area_norm[None, :] * proj / dist3
    gain = (raw_gain / (np.max(np.abs(raw_gain)) + 1e-8)).astype(np.float32)
    active_mask = (cortical_np > 0.5) & (areas_np > 0.0)
    return {
        "names": names,
        "centres": centres_np,
        "orientations": orient_np,
        "areas": areas_np,
        "area_norm": area_norm,
        "cortical": cortical_np,
        "active_mask": active_mask,
        "sensor_names": EEG_SENSOR_NAMES,
        "sensor_coords": sensors_np,
        "gain": gain,
        "gain_jax": gain,  # NumPy f32 accepted natively by JAX without top-level JAX import
    }


def compute_laminar_dipole(x_trace: Any, y_trace: Any, surprise_trace: Any) -> Any:
    """Compute signed two-compartment L2/3-basal vs L5-apical dipole current ``(..., N)``."""
    xp, _ = _xp(x_trace, y_trace, surprise_trace)
    d_inv_sqrt = np.float32(1.0 / np.sqrt(float(y_trace.shape[-1])))
    basal_drive = 0.35 * xp.sqrt(xp.sum(x_trace * x_trace, axis=-1) + 1e-8) * d_inv_sqrt
    apical_shift = xp.sum(y_trace - x_trace, axis=-1) * d_inv_sqrt
    err_burst = 0.45 * xp.sum(surprise_trace, axis=-1) * d_inv_sqrt
    return basal_drive + apical_shift - err_burst


def compute_erp_dipole(
    x_trace: Any,
    y_trace: Any,
    surprise_trace: Any,
    surp_weight: float = 0.45,
    firing_weight: float = 0.55,
) -> Any:
    """Outward cortical ERP current combining depolarization and Delta-M context updating."""
    xp, _ = _xp(x_trace, y_trace, surprise_trace)
    d_inv_sqrt = np.float32(1.0 / np.sqrt(float(y_trace.shape[-1])))
    y_norm = xp.sqrt(xp.sum(y_trace * y_trace, axis=-1) + 1e-8) * d_inv_sqrt
    x_norm = xp.sqrt(xp.sum(x_trace * x_trace, axis=-1) + 1e-8) * d_inv_sqrt
    act_drive = y_norm - 0.35 * x_norm
    surp_drive = xp.sum(surprise_trace, axis=-1) * d_inv_sqrt
    return firing_weight * act_drive + surp_weight * surp_drive


def compute_erp_dipole_vjp(
    x_trace: np.ndarray,
    y_trace: np.ndarray,
    surprise_trace: np.ndarray,
    g_dip: np.ndarray,
    surp_weight: float = 0.45,
    firing_weight: float = 0.55,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy reverse-mode VJP of :func:`compute_erp_dipole`."""
    d_inv_sqrt = np.float32(1.0 / np.sqrt(float(y_trace.shape[-1])))
    xr = np.sqrt(np.sum(x_trace * x_trace, axis=-1, keepdims=True) + np.float32(1e-8))
    yr = np.sqrt(np.sum(y_trace * y_trace, axis=-1, keepdims=True) + np.float32(1e-8))
    gd = g_dip[..., None].astype(np.float32)
    dx = (gd * np.float32(-0.35 * firing_weight) * d_inv_sqrt / xr) * x_trace
    dy = (gd * np.float32(firing_weight) * d_inv_sqrt / yr) * y_trace
    ds = np.broadcast_to(gd * (np.float32(surp_weight) * d_inv_sqrt), surprise_trace.shape).copy()
    return dx.astype(np.float32), dy.astype(np.float32), ds.astype(np.float32)


def project_eeg(gain: Any, x_trace: Any, y_trace: Any, surprise_trace: Any) -> Any:
    """Project laminar dipole traces ``(..., N)`` through lead-field ``(C_eeg, N)`` -> ``(..., C_eeg)``."""
    xp, _ = _xp(gain, x_trace, y_trace, surprise_trace)
    dipoles = compute_laminar_dipole(x_trace, y_trace, surprise_trace)
    return xp.einsum("cn,...n->...c", gain, dipoles)


def monitor_eeg_window(gain: Any, dipole_seq: Any) -> Any:
    """Compute time-averaged scalp EEG over a micro-step window ``(K, N) -> (C_eeg,)``."""
    xp, _ = _xp(gain, dipole_seq)
    return xp.mean(dipole_seq @ gain.T, axis=0)


def compute_bold_drive(
    x_seq: Any,
    y_seq: Any,
    surprise_seq: Any,
    mode: str = "metabolic",
) -> Any:
    """Compute strictly non-negative bounded Balloon-Windkessel drive over ``(T_micro, N)``."""
    xp, is_j = _xp(x_seq, y_seq, surprise_seq)
    d_inv_sqrt = np.float32(1.0 / np.sqrt(float(y_seq.shape[-1])))
    if mode == "metabolic":
        y_mean = xp.mean(y_seq, axis=0, keepdims=True)
        dx_term = 0.25 * xp.sqrt(xp.sum(x_seq * x_seq, axis=-1) + 1e-8) * d_inv_sqrt
        dy_term = 0.50 * xp.sqrt(xp.sum((y_seq - 0.5 * y_mean) ** 2, axis=-1) + 1e-8) * d_inv_sqrt
        ds_term = 0.25 * xp.sum(surprise_seq, axis=-1) * d_inv_sqrt
        raw = dx_term + dy_term + ds_term
        return 1.2 * xp.tanh(raw)
    if mode == "surprise_global":
        s_scal = xp.sum(surprise_seq, axis=-1)
        m = xp.mean(s_scal, axis=0, keepdims=True)
        sd = xp.sqrt(xp.var(s_scal, axis=0, keepdims=True) + 1e-8)
        z_s = (s_scal - m) / sd
        sp = xp.logaddexp(z_s, 0.0) if not is_j else xp.logaddexp(z_s, 0.0)
        return xp.clip(0.45 * sp, 0.0, 1.2)
    raise ValueError(f"Unknown BOLD drive mode: {mode!r}")


def compute_bold_drive_vjp(
    x_seq: np.ndarray,
    y_seq: np.ndarray,
    surprise_seq: np.ndarray,
    g_drive: np.ndarray,
    mode: str = "metabolic",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy reverse-mode VJP of :func:`compute_bold_drive` (``mode='metabolic'``)."""
    if mode != "metabolic":
        raise NotImplementedError(f"VJP only implemented for mode='metabolic', got {mode!r}")
    d_inv = np.float32(1.0 / np.sqrt(float(y_seq.shape[-1])))
    y_mean = np.mean(y_seq, axis=0, keepdims=True)
    y_diff = y_seq - np.float32(0.5) * y_mean
    rx = np.sqrt(np.sum(x_seq * x_seq, axis=-1, keepdims=True) + np.float32(1e-8))
    ry = np.sqrt(np.sum(y_diff * y_diff, axis=-1, keepdims=True) + np.float32(1e-8))
    raw = (
        np.float32(0.25) * rx[..., 0]
        + np.float32(0.50) * ry[..., 0]
        + np.float32(0.25) * np.sum(surprise_seq, axis=-1)
    ) * d_inv
    th = np.tanh(raw)
    g_raw = (g_drive * np.float32(1.2) * (np.float32(1.0) - th * th))[..., None]
    dx = (g_raw * np.float32(0.25) * d_inv / rx) * x_seq
    g_ydiff = (g_raw * np.float32(0.50) * d_inv / ry) * y_diff
    dy = g_ydiff - np.float32(0.5) * np.mean(g_ydiff, axis=0, keepdims=True)
    ds = np.broadcast_to(g_raw * (np.float32(0.25) * d_inv), surprise_seq.shape).copy()
    return dx.astype(np.float32), dy.astype(np.float32), ds.astype(np.float32)


def compute_evoked_bold_drive(
    x_seq: Any,
    y_seq: Any,
    surp_seq: Any,
    *,
    w_x: float = 0.30,
    w_y: float = 0.55,
    w_s: float = 6.0,
    scale: float = 1.15,
    mode: str = "metabolic",
) -> Any:
    """Compute instantaneous evoked + Delta-M BOLD drive used by ds000116 & ds000148."""
    xp, _ = _xp(x_seq, y_seq, surp_seq)
    d_inv = np.float32(1.0 / np.sqrt(float(y_seq.shape[-1])))
    dx = w_x * xp.sqrt(xp.sum(x_seq * x_seq, axis=-1) + 1e-8) * d_inv
    dy = w_y * xp.sqrt(xp.sum(y_seq * y_seq, axis=-1) + 1e-8) * d_inv
    ds = w_s * xp.sum(surp_seq, axis=-1)
    if mode == "metabolic":
        return scale * xp.tanh(dx + dy + ds)
    if mode in ("surprise_global", "surprise_only"):
        return scale * xp.tanh(8.0 * xp.sum(surp_seq, axis=-1))
    if mode == "firing_only":
        return scale * xp.tanh(dx + dy)
    raise ValueError(f"Unknown bold_mode: {mode!r}")


def compute_evoked_bold_drive_vjp(
    x_seq: np.ndarray,
    y_seq: np.ndarray,
    surp_seq: np.ndarray,
    g_drive: np.ndarray,
    *,
    w_x: float = 0.30,
    w_y: float = 0.55,
    w_s: float = 6.0,
    scale: float = 1.15,
    mode: str = "metabolic",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy reverse-mode VJP of :func:`compute_evoked_bold_drive`."""
    d_inv = np.float32(1.0 / np.sqrt(float(y_seq.shape[-1])))
    rx = np.sqrt(np.sum(x_seq * x_seq, axis=-1, keepdims=True) + np.float32(1e-8))
    ry = np.sqrt(np.sum(y_seq * y_seq, axis=-1, keepdims=True) + np.float32(1e-8))
    dx_term = np.float32(w_x) * rx[..., 0] * d_inv
    dy_term = np.float32(w_y) * ry[..., 0] * d_inv
    sum_s = np.sum(surp_seq, axis=-1)
    if mode == "metabolic":
        raw = dx_term + dy_term + np.float32(w_s) * sum_s
        eff_wx, eff_wy, eff_ws = np.float32(w_x), np.float32(w_y), np.float32(w_s)
    elif mode in ("surprise_global", "surprise_only"):
        raw = np.float32(8.0) * sum_s
        eff_wx, eff_wy, eff_ws = np.float32(0.0), np.float32(0.0), np.float32(8.0)
    elif mode == "firing_only":
        raw = dx_term + dy_term
        eff_wx, eff_wy, eff_ws = np.float32(w_x), np.float32(w_y), np.float32(0.0)
    else:
        raise ValueError(f"Unknown bold_mode: {mode!r}")

    th = np.tanh(raw)
    g_raw = (g_drive * np.float32(scale) * (np.float32(1.0) - th * th))[..., None]
    dx = (g_raw * eff_wx * d_inv / rx) * x_seq if eff_wx != 0.0 else np.zeros_like(x_seq, dtype=np.float32)
    dy = (g_raw * eff_wy * d_inv / ry) * y_seq if eff_wy != 0.0 else np.zeros_like(y_seq, dtype=np.float32)
    ds = (
        np.broadcast_to(g_raw * eff_ws, surp_seq.shape).copy()
        if eff_ws != 0.0
        else np.zeros_like(surp_seq, dtype=np.float32)
    )
    return dx.astype(np.float32), dy.astype(np.float32), ds.astype(np.float32)


def _bold_dfun_np(sfvq: np.ndarray, u: np.ndarray) -> np.ndarray:
    s, f, v, q = sfvq[0], sfvq[1], sfvq[2], sfvq[3]
    recip_tau_s = np.float32(1.0 / 0.65)
    recip_tau_f = np.float32(1.0 / 0.41)
    recip_tau_o = np.float32(1.0 / 0.98)
    recip_alpha = np.float32(1.0 / 0.32)
    e0 = np.float32(0.4)
    recip_e0 = np.float32(1.0 / 0.4)
    ds = u - recip_tau_s * s - recip_tau_f * (f - np.float32(1.0))
    df = s
    v_pow = v ** recip_alpha
    dv = recip_tau_o * (f - v_pow)
    dq = recip_tau_o * (f * (np.float32(1.0) - (np.float32(1.0) - e0) ** (np.float32(1.0) / f)) * recip_e0 - v_pow * (q / v))
    return np.stack([ds, df, dv, dq], axis=0)


def integrate_bold_and_fc(
    bold_drive: Any,
    dt_ms: float = 5.0,
    warmup_steps: int = 2000,
    subsample_steps: int = 10,
    active_mask: Optional[np.ndarray] = None,
    c_anat: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Integrate continuous Balloon-Windkessel BOLD & Welford-equivalent FC in pure NumPy."""
    u_np = np.asarray(bold_drive, dtype=np.float32)
    T_micro, N = u_np.shape
    dt_sec = np.float32(float(dt_ms) * 1e-3)
    v0 = np.float32(4.0)
    k1 = np.float32(4.3 * 40.3 * 0.4 * 0.04)
    k2 = np.float32(0.5 * 25.0 * 0.4 * 0.04)
    k3 = np.float32(1.0 - 0.5)

    sfvq = np.ones((4, N), dtype=np.float32)
    sfvq[0] = np.float32(0.0)
    bold_all = np.empty((T_micro, N), dtype=np.float32)
    for t in range(T_micro):
        u_t = u_np[t]
        k_1 = _bold_dfun_np(sfvq, u_t)
        sfvq_1 = sfvq + dt_sec * k_1
        k_2 = _bold_dfun_np(sfvq_1, u_t)
        sfvq = sfvq + np.float32(0.5) * dt_sec * (k_1 + k_2)
        bold_all[t] = v0 * (
            k1 * (np.float32(1.0) - sfvq[3])
            + k2 * (np.float32(1.0) - sfvq[3] / sfvq[2])
            + k3 * (np.float32(1.0) - sfvq[2])
        )

    bold_post = bold_all[warmup_steps:]
    bold_sub = bold_post[::subsample_steps] if subsample_steps > 1 else bold_post

    # Zero-variance guarded covariance (matches vbjax make_cov / T)
    centered = bold_sub - np.mean(bold_sub, axis=0, keepdims=True)
    cov_mat = (centered.T @ centered) / np.float32(max(1, bold_sub.shape[0]))
    cii = np.diag(cov_mat)
    denom = np.sqrt(np.maximum(np.outer(cii, cii), 1e-12))
    valid_nodes = cii > 1e-10
    fc_full = np.where(valid_nodes[:, None] & valid_nodes[None, :], cov_mat / denom, 0.0)
    np.fill_diagonal(fc_full, 1.0)

    if active_mask is None:
        idx = np.where(valid_nodes)[0]
    else:
        idx = np.where(np.asarray(active_mask, dtype=bool) & valid_nodes)[0]

    fc_sub = fc_full[np.ix_(idx, idx)]
    eigs = np.sort(np.maximum(np.linalg.eigvalsh(fc_sub), 0.0))[::-1]
    eig_sum = float(np.sum(eigs)) + 1e-12
    p_eig = eigs / eig_sum
    p_pos = p_eig[p_eig > 1e-12]
    eff_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos))))
    r1_frac = float(eigs[0] / eig_sum) if len(eigs) > 0 else 0.0

    corr_fc_anat = 0.0
    if c_anat is not None and len(idx) >= 2:
        c_sub = c_anat[np.ix_(idx, idx)]
        c_sym = 0.5 * (c_sub + c_sub.T)
        tri = np.triu_indices(len(idx), k=1)
        f_vec = fc_sub[tri]
        c_vec = c_sym[tri]
        if np.std(f_vec) > 1e-8 and np.std(c_vec) > 1e-8:
            corr_fc_anat = float(np.corrcoef(f_vec, c_vec)[0, 1])

    return {
        "bold_sub": bold_sub,
        "mean_bold": np.mean(bold_post, axis=0),
        "std_bold": np.std(bold_post, axis=0),
        "fc_full": fc_full,
        "fc_sub": fc_sub,
        "eig_top5": eigs[:5].tolist(),
        "r1_frac": r1_frac,
        "eff_rank": eff_rank,
        "corr_fc_anat": corr_fc_anat,
        "n_active_nodes": int(len(idx)),
        "has_nan": bool(np.isnan(bold_post).any() or np.isnan(fc_full).any()),
    }


def extract_fixation_related_potentials(
    eeg_traces: np.ndarray,
    pos_all: np.ndarray,
    probs_all: np.ndarray,
    labels: np.ndarray,
    target_coords: np.ndarray,
    object_coords: np.ndarray,
    dt_ms: float = 5.0,
) -> Dict[str, Any]:
    """Extract fixation-locked FRP waveforms (Target-Hit vs Distractor vs Empty)."""
    B, T_fix, K, C_eeg = eeg_traces.shape
    hit_thresh = 12.0 / 64.0

    linf_t = np.max(np.abs(pos_all - target_coords[:, None, :]), axis=-1)
    is_target = linf_t <= hit_thresh

    if object_coords.shape[1] > 1:
        dist_coords = object_coords[:, 1:, :]
        linf_d = np.max(np.abs(pos_all[:, :, None, :] - dist_coords[:, None, :, :]), axis=-1)
        is_dist = (~is_target) & np.any(linf_d <= hit_thresh, axis=-1)
    else:
        is_dist = np.zeros_like(is_target, dtype=bool)

    hit_waves: List[np.ndarray] = []
    dist_waves: List[np.ndarray] = []
    empty_waves: List[np.ndarray] = []
    belief_deltas: List[float] = []
    cpp_amps: List[float] = []

    cpz_idx = EEG_SENSOR_NAMES.index("CPz")
    for b in range(B):
        seen_t_already = False
        for t in range(1, T_fix):
            dp = float(probs_all[b, t, labels[b]] - probs_all[b, t - 1, labels[b]])
            if is_target[b, t] and not seen_t_already:
                hit_waves.append(eeg_traces[b, t])
                belief_deltas.append(dp)
                cpp_amps.append(float(np.mean(eeg_traces[b, t, K // 2 :, cpz_idx])))
                seen_t_already = True
            elif is_dist[b, t]:
                dist_waves.append(eeg_traces[b, t])
                belief_deltas.append(dp)
                cpp_amps.append(float(np.mean(eeg_traces[b, t, K // 2 :, cpz_idx])))
            elif (not is_target[b, t]) and (not is_dist[b, t]):
                empty_waves.append(eeg_traces[b, t])

    def _agg(waves: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, int]:
        if not waves:
            z = np.zeros((K, C_eeg), dtype=np.float32)
            return z, z, 0
        arr = np.stack(waves, axis=0)
        mean = np.mean(arr, axis=0)
        sem = np.std(arr, axis=0) / np.sqrt(max(1, len(waves)))
        return mean, sem, len(waves)

    hit_m, hit_s, n_hit = _agg(hit_waves)
    dist_m, dist_s, n_dist = _agg(dist_waves)
    empty_m, empty_s, n_empty = _agg(empty_waves)
    step0_m = np.mean(eeg_traces[:, 0], axis=0)

    r_cpp_belief = 0.0
    if len(belief_deltas) >= 10 and np.std(belief_deltas) > 1e-8 and np.std(cpp_amps) > 1e-8:
        r_cpp_belief = float(np.corrcoef(belief_deltas, cpp_amps)[0, 1])

    times_ms = (np.arange(K, dtype=np.float32) + 1.0) * float(dt_ms)
    o2_idx = EEG_SENSOR_NAMES.index("O2")
    po8_idx = EEG_SENSOR_NAMES.index("PO8")

    return {
        "times_ms": times_ms,
        "sensor_names": EEG_SENSOR_NAMES,
        "n_hit": n_hit,
        "n_dist": n_dist,
        "n_empty": n_empty,
        "hit_mean": hit_m,
        "hit_sem": hit_s,
        "dist_mean": dist_m,
        "dist_sem": dist_s,
        "empty_mean": empty_m,
        "empty_sem": empty_s,
        "step0_mean": step0_m,
        "o2_peak_abs_ms": float(times_ms[int(np.argmax(np.abs(hit_m[:, o2_idx])))]),
        "po8_diff_peak_ms": float(times_ms[int(np.argmax(np.abs(hit_m[:, po8_idx] - dist_m[:, po8_idx])))]),
        "cpz_diff_late_amp": float(np.mean(hit_m[K // 2 :, cpz_idx] - dist_m[K // 2 :, cpz_idx])),
        "r_cpp_belief_delta": r_cpp_belief,
    }


def compute_neuro_homotopy_losses(
    gain: Any,
    c_anat_sym: Any,
    active_mask: Any,
    x_tr_all: Any,
    y_tr_all: Any,
    surp_all: Any,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Compute differentiable metabolic sparsity & biophysical forward regularizers (Stage 2A/2B)."""
    xp, _ = _xp(gain, c_anat_sym, active_mask, x_tr_all, y_tr_all, surp_all)
    d_model = float(y_tr_all.shape[-1])
    metabolic_loss = xp.mean(xp.sqrt(y_tr_all * y_tr_all + 1e-8)) + 0.35 * xp.mean(surp_all)

    d_inv_sqrt = np.float32(1.0 / np.sqrt(d_model))
    syn_act = (
        0.35 * xp.sqrt(xp.sum(x_tr_all * x_tr_all, axis=-1) + 1e-8)
        + 0.50 * xp.sqrt(xp.sum(y_tr_all * y_tr_all, axis=-1) + 1e-8)
    ) * d_inv_sqrt
    N = syn_act.shape[-1]
    flat = syn_act.reshape(-1, N)
    reg_std = xp.sqrt(xp.var(flat, axis=0, keepdims=True) + 1e-6)
    z = (flat - xp.mean(flat, axis=0, keepdims=True)) / (reg_std + 1e-3)
    corr_mat = (z.T @ z) / float(flat.shape[0])

    pair_mask = (1.0 - xp.eye(N, dtype=xp.float32)) * (
        active_mask[:, None] * active_mask[None, :]
    )
    pm_sum = xp.sum(pair_mask) + 1e-6
    fc_div_loss = xp.sum((corr_mat ** 2) * pair_mask) / pm_sum

    fc_vec = corr_mat * pair_mask
    c_vec = c_anat_sym * pair_mask
    fc_c = fc_vec - xp.sum(fc_vec) / pm_sum * pair_mask
    c_c = c_vec - xp.sum(c_vec) / pm_sum * pair_mask
    sf_corr = xp.sum(fc_c * c_c) / (
        xp.sqrt(xp.sum(fc_c ** 2) * xp.sum(c_c ** 2) + 1e-12) + 1e-6
    )

    eeg_tr = project_eeg(gain, x_tr_all, y_tr_all, surp_all)
    if eeg_tr.shape[2] > 1:
        eeg_smooth = xp.mean((eeg_tr[:, :, 1:, :] - eeg_tr[:, :, :-1, :]) ** 2)
    else:
        eeg_smooth = xp.zeros((), dtype=eeg_tr.dtype)
    eeg_rms = xp.sqrt(xp.mean(eeg_tr ** 2, axis=(2, 3)) + 1e-6)
    eeg_amp_pen = xp.mean(xp.maximum(eeg_rms - 0.50, 0.0) ** 2)

    neuro_loss = fc_div_loss - 0.25 * sf_corr + 0.05 * eeg_smooth + 0.02 * eeg_amp_pen
    metrics = {
        "metabolic_loss": metabolic_loss,
        "neuro_loss": neuro_loss,
        "fc_div_loss": fc_div_loss,
        "sf_corr_syn": sf_corr,
        "eeg_smooth": eeg_smooth,
    }
    return metabolic_loss, neuro_loss, metrics


def compute_neuro_homotopy_losses_and_grads_np(
    gain: np.ndarray,
    c_anat_sym: np.ndarray,
    active_mask: np.ndarray,
    x_tr_all: np.ndarray,
    y_tr_all: np.ndarray,
    surp_all: np.ndarray,
    w_met: float = 1.0,
    w_neuro: float = 1.0,
) -> Tuple[float, float, Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy forward + reverse-mode VJP for :func:`compute_neuro_homotopy_losses`."""
    gain_f = np.asarray(gain, dtype=np.float32)
    csym_f = np.asarray(c_anat_sym, dtype=np.float32)
    act_f = np.asarray(active_mask, dtype=np.float32)
    x = np.asarray(x_tr_all, dtype=np.float32)
    y = np.asarray(y_tr_all, dtype=np.float32)
    s = np.asarray(surp_all, dtype=np.float32)

    B, T, K, N, D = y.shape
    d_inv = np.float32(1.0 / np.sqrt(float(D)))
    wm = np.float32(w_met)
    wn = np.float32(w_neuro)

    yr_elem = np.sqrt(y * y + np.float32(1e-8))
    metabolic_loss = float(np.mean(yr_elem) + 0.35 * np.mean(s))

    dx = np.zeros_like(x, dtype=np.float32)
    dy = (wm / np.float32(y.size)) * (y / yr_elem)
    ds = np.full_like(s, wm * np.float32(0.35 / max(1, s.size)), dtype=np.float32)

    rx = np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + np.float32(1e-8))
    ry = np.sqrt(np.sum(y * y, axis=-1, keepdims=True) + np.float32(1e-8))
    syn_act = (np.float32(0.35) * rx[..., 0] + np.float32(0.50) * ry[..., 0]) * d_inv

    M = B * T * K
    flat = syn_act.reshape(M, N)
    mean_f = np.mean(flat, axis=0, keepdims=True)
    u_diff = flat - mean_f
    var_f = np.mean(u_diff * u_diff, axis=0, keepdims=True)
    reg_std = np.sqrt(var_f + np.float32(1e-6))
    denom = reg_std + np.float32(1e-3)
    z = u_diff / denom
    corr_mat = (z.T @ z) / np.float32(M)

    pair_mask = (np.float32(1.0) - np.eye(N, dtype=np.float32)) * (act_f[:, None] * act_f[None, :])
    pm_sum = np.sum(pair_mask) + np.float32(1e-6)
    fc_div_loss = float(np.sum((corr_mat ** 2) * pair_mask) / pm_sum)

    fc_vec = corr_mat * pair_mask
    c_vec = csym_f * pair_mask
    fc_c = fc_vec - (np.sum(fc_vec) / pm_sum) * pair_mask
    c_c = c_vec - (np.sum(c_vec) / pm_sum) * pair_mask
    c2_sum = np.sum(c_c * c_c)
    inner = np.sum(fc_c * fc_c) * c2_sum + np.float32(1e-12)
    norm_fc = np.sqrt(inner)
    sf_denom = norm_fc + np.float32(1e-6)
    sf_num = np.sum(fc_c * c_c)
    sf_corr = float(sf_num / sf_denom)

    dip = (
        np.float32(0.35) * rx[..., 0] + np.sum(y - x, axis=-1) - np.float32(0.45) * np.sum(s, axis=-1)
    ) * d_inv
    eeg_tr = np.einsum("cn,...n->...c", gain_f, dip)
    if K > 1:
        diff_eeg = eeg_tr[:, :, 1:, :] - eeg_tr[:, :, :-1, :]
        eeg_smooth = float(np.mean(diff_eeg * diff_eeg))
    else:
        diff_eeg = None
        eeg_smooth = 0.0
    eeg_rms = np.sqrt(np.mean(eeg_tr * eeg_tr, axis=(2, 3)) + np.float32(1e-6))
    excess = np.maximum(eeg_rms - np.float32(0.50), np.float32(0.0))
    eeg_amp_pen = float(np.mean(excess * excess))

    neuro_loss = fc_div_loss - 0.25 * sf_corr + 0.05 * eeg_smooth + 0.02 * eeg_amp_pen

    # Adjoint through FC terms
    g_corr = wn * (np.float32(2.0) * corr_mat * pair_mask / pm_sum)
    g_fcc = wn * np.float32(-0.25) * (
        c_c / sf_denom - (sf_num / (sf_denom * sf_denom)) * (fc_c * c2_sum / norm_fc)
    )
    g_fc_vec = g_fcc - (np.sum(g_fcc * pair_mask) / pm_sum) * pair_mask
    g_corr = g_corr + g_fc_vec * pair_mask

    g_z = (z @ (g_corr + g_corr.T)) / np.float32(M)
    d_denom = -np.sum(g_z * u_diff, axis=0, keepdims=True) / (denom * denom)
    d_var = d_denom / (np.float32(2.0) * reg_std)
    g_udiff = g_z / denom + d_var * (np.float32(2.0 / M) * u_diff)
    g_flat = g_udiff - np.mean(g_udiff, axis=0, keepdims=True)
    g_syn = g_flat.reshape(B, T, K, N)[..., None]

    dx += (g_syn * np.float32(0.35) * d_inv / rx) * x
    dy += (g_syn * np.float32(0.50) * d_inv / ry) * y

    # Adjoint through EEG terms
    g_eeg = np.zeros_like(eeg_tr, dtype=np.float32)
    if K > 1 and diff_eeg is not None:
        n_diff = float(max(1, diff_eeg.size))
        g_diff = wn * np.float32(0.05 * 2.0 / n_diff) * diff_eeg
        g_eeg[:, :, 1:, :] += g_diff
        g_eeg[:, :, :-1, :] -= g_diff

    C_eeg = eeg_tr.shape[-1]
    n_bt = float(max(1, B * T))
    g_rms = wn * np.float32(0.02 * 2.0 / n_bt) * excess
    g_eeg += (g_rms / (eeg_rms * np.float32(K * C_eeg)))[:, :, None, None] * eeg_tr

    g_dip = np.einsum("cn,btkc->btkn", gain_f, g_eeg)[..., None]
    dx += g_dip * d_inv * (np.float32(0.35) * x / rx - np.float32(1.0))
    dy += g_dip * d_inv
    ds += np.broadcast_to(g_dip * np.float32(-0.45) * d_inv, s.shape)

    metrics = {
        "metabolic_loss": metabolic_loss,
        "neuro_loss": neuro_loss,
        "fc_div_loss": fc_div_loss,
        "sf_corr_syn": sf_corr,
        "eeg_smooth": eeg_smooth,
    }
    return metabolic_loss, neuro_loss, metrics, dx, dy, ds


def build_custom_eeg_leadfield(
    sensor_xyz_mm: np.ndarray,
    n_regions: int = 76,
    common_avg_ref: bool = True,
) -> Dict[str, Any]:
    """Build quasi-static dipole lead-field G ``(C_eeg, N)`` for arbitrary ALS sensor coords (mm)."""
    names, centres_np, orient_np, areas_np, cortical_np = _load_cocomac76_geom(n_regions)
    pos_areas = areas_np[areas_np > 0]
    mean_area = float(np.mean(pos_areas)) if len(pos_areas) > 0 else 1.0
    area_norm = (areas_np / (mean_area + 1e-8)).astype(np.float32)

    radial = centres_np / (np.linalg.norm(centres_np, axis=-1, keepdims=True) + 1e-8)
    orient_norm = orient_np / (np.linalg.norm(orient_np, axis=-1, keepdims=True) + 1e-8)
    orient_out = np.where(
        np.sum(orient_norm * radial, axis=-1, keepdims=True) < 0.0, -orient_norm, orient_norm
    )
    eff_orient = 0.5 * orient_out + 0.5 * radial
    eff_orient = eff_orient / (np.linalg.norm(eff_orient, axis=-1, keepdims=True) + 1e-8)

    sensors_np = np.asarray(sensor_xyz_mm, dtype=np.float32)
    diff = sensors_np[:, None, :] - centres_np[None, :, :]
    dist3 = (np.sum(diff ** 2, axis=-1) ** 1.5) + (20.0 ** 3)
    proj = np.sum(diff * eff_orient[None, :, :], axis=-1)
    raw_gain = cortical_np[None, :] * area_norm[None, :] * proj / dist3
    if common_avg_ref:
        raw_gain = raw_gain - np.mean(raw_gain, axis=0, keepdims=True)
    gain = (raw_gain / (np.max(np.abs(raw_gain)) + 1e-8)).astype(np.float32)
    active_mask = (cortical_np > 0.5) & (areas_np > 0.0)
    return {
        "names": names,
        "centres": centres_np,
        "active_mask": active_mask,
        "sensor_coords": sensors_np,
        "gain": gain,
        "gain_jax": gain,
    }


def build_schaefer100_eeg_leadfield(
    sensor_xyz_mm: np.ndarray,
    common_avg_ref: bool = True,
) -> Dict[str, Any]:
    """Build quasi-static 100-parcel Schaefer EEG lead-field converting RAS -> ALS coords."""
    from tvb.simulator.active.vsearch.empirical_bridge import SCHAEFER100_17N_RAS

    names = [r[0] for r in SCHAEFER100_17N_RAS]
    ras = np.asarray([r[1] for r in SCHAEFER100_17N_RAS], dtype=np.float32)
    centres_als = np.stack([ras[:, 1], -ras[:, 0], ras[:, 2]], axis=-1)
    orient_als = centres_als / (np.linalg.norm(centres_als, axis=-1, keepdims=True) + 1e-8)

    sensors_np = np.asarray(sensor_xyz_mm, dtype=np.float32)
    diff = sensors_np[:, None, :] - centres_als[None, :, :]
    dist3 = (np.sum(diff ** 2, axis=-1) ** 1.5) + (20.0 ** 3)
    proj = np.sum(diff * orient_als[None, :, :], axis=-1)
    if common_avg_ref:
        proj = proj / dist3
        proj = proj - np.mean(proj, axis=0, keepdims=True)
    else:
        proj = proj / dist3
    gain = (proj / (np.max(np.abs(proj)) + 1e-8)).astype(np.float32)
    return {
        "names": names,
        "centres": centres_als,
        "active_mask": np.ones((100,), dtype=bool),
        "sensor_coords": sensors_np,
        "gain": gain,
        "gain_jax": gain,
    }
