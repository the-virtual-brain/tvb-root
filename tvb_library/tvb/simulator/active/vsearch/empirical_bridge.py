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

"""Empirical fMRI & behavioral bridge for fitting CT-MHSA to Open-fMIND datasets.

Pure NumPy by default (zero top-level JAX dependency) with exact analytical reverse-mode
adjoints (:func:`simulate_continuous_run_bold_vjp`, :func:`predict_differentiable_rt_vjp`)
plus transparent JAX dispatch when passed JAX arrays.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import gamma as scipy_gamma


SCHAEFER100_17N_RAS: List[Tuple[str, Tuple[float, float, float]]] = [
    ("17Networks_LH_VisCent_ExStr_1", (-26.0, -76.0, -14.0)),
    ("17Networks_LH_VisCent_ExStr_2", (-26.0, -96.0, -4.0)),
    ("17Networks_LH_VisCent_Striate_1", (-6.0, -92.0, -2.0)),
    ("17Networks_LH_VisCent_ExStr_3", (-26.0, -88.0, 20.0)),
    ("17Networks_LH_VisPeri_ExStrInf_1", (-18.0, -60.0, -6.0)),
    ("17Networks_LH_VisPeri_StriCal_1", (-12.0, -66.0, 6.0)),
    ("17Networks_LH_VisPeri_ExStrSup_1", (-6.0, -82.0, 26.0)),
    ("17Networks_LH_SomMotA_1", (-40.0, -22.0, 58.0)),
    ("17Networks_LH_SomMotA_2", (-6.0, -28.0, 70.0)),
    ("17Networks_LH_SomMotB_Aud_1", (-54.0, -22.0, 8.0)),
    ("17Networks_LH_SomMotB_S2_1", (-36.0, -22.0, 16.0)),
    ("17Networks_LH_SomMotB_S2_2", (-54.0, -12.0, 14.0)),
    ("17Networks_LH_SomMotB_Cent_1", (-54.0, -8.0, 34.0)),
    ("17Networks_LH_DorsAttnA_TempOcc_1", (-46.0, -58.0, -12.0)),
    ("17Networks_LH_DorsAttnA_ParOcc_1", (-48.0, -70.0, 10.0)),
    ("17Networks_LH_DorsAttnA_SPL_1", (-24.0, -68.0, 50.0)),
    ("17Networks_LH_DorsAttnB_PostC_1", (-58.0, -24.0, 38.0)),
    ("17Networks_LH_DorsAttnB_PostC_2", (-42.0, -34.0, 48.0)),
    ("17Networks_LH_DorsAttnB_PostC_3", (-22.0, -50.0, 66.0)),
    ("17Networks_LH_DorsAttnB_FEF_1", (-26.0, -4.0, 60.0)),
    ("17Networks_LH_SalVentAttnA_ParOper_1", (-58.0, -38.0, 30.0)),
    ("17Networks_LH_SalVentAttnA_Ins_1", (-42.0, -2.0, -6.0)),
    ("17Networks_LH_SalVentAttnA_Ins_2", (-38.0, 12.0, 6.0)),
    ("17Networks_LH_SalVentAttnA_ParMed_1", (-12.0, -34.0, 46.0)),
    ("17Networks_LH_SalVentAttnA_FrMed_1", (-6.0, 4.0, 62.0)),
    ("17Networks_LH_SalVentAttnB_PFCl_1", (-30.0, 44.0, 30.0)),
    ("17Networks_LH_SalVentAttnB_PFCmp_1", (-6.0, 20.0, 34.0)),
    ("17Networks_LH_LimbicB_OFC_1", (-14.0, 32.0, -20.0)),
    ("17Networks_LH_LimbicA_TempPole_1", (-32.0, 2.0, -38.0)),
    ("17Networks_LH_LimbicA_TempPole_2", (-58.0, -32.0, -22.0)),
    ("17Networks_LH_ContA_IPS_1", (-38.0, -52.0, 46.0)),
    ("17Networks_LH_ContA_PFCl_1", (-44.0, 32.0, 20.0)),
    ("17Networks_LH_ContA_PFCl_2", (-48.0, 6.0, 28.0)),
    ("17Networks_LH_ContB_PFClv_1", (-24.0, 60.0, -2.0)),
    ("17Networks_LH_ContC_pCun_1", (-10.0, -74.0, 38.0)),
    ("17Networks_LH_ContC_pCun_2", (-6.0, -60.0, 56.0)),
    ("17Networks_LH_ContC_Cingp_1", (-4.0, -26.0, 34.0)),
    ("17Networks_LH_DefaultA_PFCd_1", (-26.0, 20.0, 52.0)),
    ("17Networks_LH_DefaultA_pCunPCC_1", (-6.0, -52.0, 34.0)),
    ("17Networks_LH_DefaultA_PFCm_1", (-6.0, 46.0, 0.0)),
    ("17Networks_LH_DefaultB_Temp_1", (-56.0, -4.0, -20.0)),
    ("17Networks_LH_DefaultB_Temp_2", (-58.0, -32.0, -2.0)),
    ("17Networks_LH_DefaultB_IPL_1", (-48.0, -64.0, 36.0)),
    ("17Networks_LH_DefaultB_PFCd_1", (-8.0, 48.0, 42.0)),
    ("17Networks_LH_DefaultB_PFCl_1", (-40.0, 14.0, 48.0)),
    ("17Networks_LH_DefaultB_PFCv_1", (-34.0, 22.0, -10.0)),
    ("17Networks_LH_DefaultB_PFCv_2", (-46.0, 34.0, -4.0)),
    ("17Networks_LH_DefaultC_Rsp_1", (-12.0, -56.0, 12.0)),
    ("17Networks_LH_DefaultC_PHC_1", (-26.0, -34.0, -18.0)),
    ("17Networks_LH_TempPar_1", (-58.0, -50.0, 12.0)),
    ("17Networks_RH_VisCent_ExStr_1", (28.0, -66.0, -12.0)),
    ("17Networks_RH_VisCent_ExStr_2", (22.0, -96.0, -4.0)),
    ("17Networks_RH_VisCent_ExStr_3", (36.0, -82.0, 16.0)),
    ("17Networks_RH_VisPeri_StriCal_1", (8.0, -76.0, 6.0)),
    ("17Networks_RH_VisPeri_ExStrInf_1", (18.0, -58.0, 6.0)),
    ("17Networks_RH_VisPeri_ExStrSup_1", (12.0, -86.0, 30.0)),
    ("17Networks_RH_SomMotA_1", (46.0, -12.0, 48.0)),
    ("17Networks_RH_SomMotA_2", (40.0, -22.0, 60.0)),
    ("17Networks_RH_SomMotA_3", (30.0, -38.0, 64.0)),
    ("17Networks_RH_SomMotA_4", (6.0, -28.0, 70.0)),
    ("17Networks_RH_SomMotB_Aud_1", (52.0, -16.0, 6.0)),
    ("17Networks_RH_SomMotB_S2_1", (40.0, -16.0, 16.0)),
    ("17Networks_RH_SomMotB_S2_2", (56.0, -4.0, 12.0)),
    ("17Networks_RH_SomMotB_Cent_1", (58.0, -6.0, 30.0)),
    ("17Networks_RH_DorsAttnA_TempOcc_1", (50.0, -60.0, -10.0)),
    ("17Networks_RH_DorsAttnA_ParOcc_1", (50.0, -62.0, 16.0)),
    ("17Networks_RH_DorsAttnA_SPL_1", (26.0, -66.0, 52.0)),
    ("17Networks_RH_DorsAttnB_PostC_1", (50.0, -24.0, 42.0)),
    ("17Networks_RH_DorsAttnB_PostC_2", (14.0, -52.0, 66.0)),
    ("17Networks_RH_DorsAttnB_FEF_1", (28.0, -2.0, 60.0)),
    ("17Networks_RH_SalVentAttnA_ParOper_1", (60.0, -26.0, 28.0)),
    ("17Networks_RH_SalVentAttnA_Ins_1", (40.0, 8.0, 2.0)),
    ("17Networks_RH_SalVentAttnA_ParMed_1", (12.0, -32.0, 46.0)),
    ("17Networks_RH_SalVentAttnA_FrMed_1", (8.0, 6.0, 52.0)),
    ("17Networks_RH_SalVentAttnB_IPL_1", (58.0, -38.0, 44.0)),
    ("17Networks_RH_SalVentAttnB_PFCl_1", (32.0, 46.0, 30.0)),
    ("17Networks_RH_SalVentAttnB_PFCmp_1", (6.0, 28.0, 30.0)),
    ("17Networks_RH_LimbicB_OFC_1", (12.0, 34.0, -20.0)),
    ("17Networks_RH_LimbicA_TempPole_1", (38.0, 0.0, -38.0)),
    ("17Networks_RH_ContA_IPS_1", (38.0, -46.0, 50.0)),
    ("17Networks_RH_ContA_PFCl_1", (46.0, 38.0, 16.0)),
    ("17Networks_RH_ContA_PFCl_2", (48.0, 10.0, 26.0)),
    ("17Networks_RH_ContB_Temp_1", (62.0, -24.0, -18.0)),
    ("17Networks_RH_ContB_IPL_1", (46.0, -62.0, 46.0)),
    ("17Networks_RH_ContB_PFCld_1", (44.0, 16.0, 44.0)),
    ("17Networks_RH_ContB_PFClv_1", (30.0, 58.0, -2.0)),
    ("17Networks_RH_ContC_Cingp_1", (6.0, -28.0, 34.0)),
    ("17Networks_RH_ContC_pCun_1", (10.0, -66.0, 42.0)),
    ("17Networks_RH_DefaultA_IPL_1", (54.0, -50.0, 30.0)),
    ("17Networks_RH_DefaultA_PFCd_1", (26.0, 24.0, 50.0)),
    ("17Networks_RH_DefaultA_pCunPCC_1", (6.0, -52.0, 30.0)),
    ("17Networks_RH_DefaultA_PFCm_1", (6.0, 48.0, 0.0)),
    ("17Networks_RH_DefaultB_PFCd_1", (12.0, 50.0, 40.0)),
    ("17Networks_RH_DefaultB_PFCv_1", (36.0, 26.0, -16.0)),
    ("17Networks_RH_DefaultB_PFCv_2", (50.0, 28.0, 0.0)),
    ("17Networks_RH_DefaultC_Rsp_1", (12.0, -54.0, 14.0)),
    ("17Networks_RH_DefaultC_PHC_1", (32.0, -32.0, -22.0)),
    ("17Networks_RH_TempPar_1", (50.0, 6.0, -18.0)),
    ("17Networks_RH_TempPar_2", (58.0, -26.0, -2.0)),
    ("17Networks_RH_TempPar_3", (58.0, -42.0, 12.0)),
]

_HOMOL_RULES: List[Tuple[str, Dict[str, float]]] = [
    ("VisCent_Striate", {"V1": 0.75, "V2": 0.25}),
    ("VisPeri_StriCal", {"V1": 0.65, "V2": 0.35}),
    ("VisCent_ExStr", {"V2": 0.60, "V1": 0.25, "TCV": 0.15}),
    ("VisPeri_ExStrInf", {"TCV": 0.55, "V2": 0.35, "PHC": 0.10}),
    ("VisPeri_ExStrSup", {"V2": 0.55, "PCIP": 0.25, "V1": 0.20}),
    ("SomMotA", {"M1": 0.60, "S1": 0.40}),
    ("SomMotB_Aud", {"A1": 0.65, "A2": 0.35}),
    ("SomMotB_S2", {"S2": 0.65, "S1": 0.20, "IP": 0.15}),
    ("SomMotB_Cent", {"M1": 0.50, "S1": 0.30, "PMCVL": 0.20}),
    ("DorsAttnA_TempOcc", {"TCI": 0.45, "TCV": 0.40, "TCC": 0.15}),
    ("DorsAttnA_ParOcc", {"PCS": 0.45, "PCIP": 0.40, "V2": 0.15}),
    ("DorsAttnA_SPL", {"PCS": 0.55, "PCIP": 0.45}),
    ("DorsAttnB_PostC", {"PCI": 0.45, "S1": 0.30, "PCS": 0.25}),
    ("DorsAttnB_FEF", {"FEF": 0.75, "PMCDL": 0.25}),
    ("SalVentAttnA_ParOper", {"S2": 0.50, "PCI": 0.35, "A2": 0.15}),
    ("SalVentAttnA_Ins", {"IA": 0.60, "IP": 0.40}),
    ("SalVentAttnA_ParMed", {"PCM": 0.55, "PCI": 0.25, "CCP": 0.20}),
    ("SalVentAttnA_FrMed", {"CCA": 0.55, "PMCM": 0.30, "PFCDM": 0.15}),
    ("SalVentAttnB_IPL", {"PCI": 0.60, "PCIP": 0.40}),
    ("SalVentAttnB_PFCl", {"PFCCL": 0.50, "PFCDL": 0.50}),
    ("SalVentAttnB_PFCmp", {"CCA": 0.65, "PFCDM": 0.35}),
    ("LimbicB_OFC", {"PFCORB": 0.70, "PFCM": 0.30}),
    ("LimbicA_TempPole", {"TCPOL": 1.00}),
    ("ContA_IPS", {"PCIP": 0.70, "PCI": 0.30}),
    ("ContA_PFCl", {"PFCDL": 0.55, "PFCCL": 0.30, "PFCVL": 0.15}),
    ("ContB_Temp", {"TCI": 0.65, "TCS": 0.35}),
    ("ContB_IPL", {"PCIP": 0.50, "PCI": 0.50}),
    ("ContB_PFCld", {"PFCDL": 0.65, "PMCDL": 0.35}),
    ("ContB_PFClv", {"PFCVL": 0.65, "PFCPOL": 0.35}),
    ("ContC_pCun", {"CCP": 0.50, "CCR": 0.50}),
    ("ContC_Cingp", {"CCP": 0.70, "CCS": 0.30}),
    ("DefaultA_PFCd", {"PFCDM": 0.60, "PFCDL": 0.40}),
    ("DefaultA_pCunPCC", {"CCP": 0.55, "CCR": 0.45}),
    ("DefaultA_PFCm", {"PFCM": 0.70, "CCR": 0.30}),
    ("DefaultA_IPL", {"PCI": 0.70, "TCC": 0.30}),
    ("DefaultB_Temp", {"TCS": 0.70, "TCC": 0.30}),
    ("DefaultB_IPL", {"PCI": 0.65, "TCC": 0.35}),
    ("DefaultB_PFCd", {"PFCDM": 0.65, "PFCDL": 0.35}),
    ("DefaultB_PFCl", {"PFCDL": 0.50, "PFCCL": 0.50}),
    ("DefaultB_PFCv", {"PFCVL": 0.65, "PFCORB": 0.35}),
    ("DefaultC_Rsp", {"CCS": 0.65, "CCR": 0.35}),
    ("DefaultC_PHC", {"PHC": 0.65, "HC": 0.35}),
    ("TempPar", {"TCC": 0.60, "TCS": 0.40}),
]


def _is_jax(x: Any) -> bool:
    return type(x).__module__.startswith("jax")


def _xp(*arrs: Any):
    if any(_is_jax(a) for a in arrs if a is not None):
        import jax.numpy as jnp

        return jnp, True
    return np, False


def _match_homol_rule(roi_name: str) -> Dict[str, float]:
    for pat, weights in _HOMOL_RULES:
        if pat in roi_name:
            return weights
    raise KeyError(f"No homologous TVB rule matched Schaefer ROI {roi_name!r}")


def build_schaefer100_mappings(
    roi_labels_100: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Construct ``P_homol`` (100, 76), ``P_euclid`` (100, 76), support mask, and ROI groups."""
    from tvb.simulator.active.vsearch.forward_monitors import _load_cocomac76_geom

    names_76, centres_76, _, _, _ = _load_cocomac76_geom(76)
    labels = roi_labels_100 if roi_labels_100 is not None else [r[0] for r in SCHAEFER100_17N_RAS]
    ras_map = {n: np.asarray(xyz, dtype=np.float32) for n, xyz in SCHAEFER100_17N_RAS}
    tvb_name_to_idx = {name: i for i, name in enumerate(names_76)}

    tvb_ras = np.stack([-centres_76[:, 1], centres_76[:, 0], centres_76[:, 2]], axis=-1)

    p_homol = np.zeros((100, 76), dtype=np.float32)
    p_euclid = np.zeros((100, 76), dtype=np.float32)
    support = np.zeros((100, 76), dtype=np.float32)

    for s_idx, roi in enumerate(labels):
        is_left = "_LH_" in roi
        hemi_prefix = "l" if is_left else "r"
        hemi_offset = 38 if is_left else 0
        valid_hemi = [hemi_offset + k for k in range(37)]

        rule = _match_homol_rule(roi)
        for base, w in rule.items():
            t_idx = tvb_name_to_idx[hemi_prefix + base]
            p_homol[s_idx, t_idx] = w
        p_homol[s_idx] /= np.sum(p_homol[s_idx]) + 1e-8

        s_xyz = ras_map[roi]
        dists = np.array([np.linalg.norm(s_xyz - tvb_ras[k]) for k in range(76)], dtype=np.float32)
        for k in valid_hemi:
            if p_homol[s_idx, k] > 0 or dists[k] <= 35.0:
                support[s_idx, k] = 1.0

        hemi_dists = [dists[k] for k in valid_hemi]
        best_tvb = valid_hemi[int(np.argmin(hemi_dists))]
        p_euclid[s_idx, best_tvb] = 1.0

    vis_indices = [i for i, n in enumerate(labels) if ("VisCent" in n or "VisPeri" in n)]
    groups = {
        "vis": vis_indices,
        "nonvis": [i for i in range(len(labels)) if i not in set(vis_indices)],
        "vis_striate": [i for i, n in enumerate(labels) if ("Striate" in n or "StriCal" in n)],
        "spl_ips": [i for i, n in enumerate(labels) if ("DorsAttnA_SPL" in n or "DorsAttnA_ParOcc" in n or "ContA_IPS" in n)],
        "fef": [i for i, n in enumerate(labels) if "DorsAttnB_FEF" in n],
        "dacc_frmed": [i for i, n in enumerate(labels) if ("SalVentAttnA_FrMed" in n or "SalVentAttnB_PFCmp" in n)],
        "pfcl": [i for i, n in enumerate(labels) if ("ContA_PFCl" in n or "ContB_PFCld" in n or "SalVentAttnB_PFCl" in n)],
        "exec_all": [i for i, n in enumerate(labels) if ("DorsAttn" in n or "SalVentAttn" in n or "Cont" in n)],
        "dmn": [i for i, n in enumerate(labels) if "Default" in n],
    }

    return {
        "roi_labels_100": labels,
        "P_homol": p_homol,
        "P_euclid": p_euclid,
        "homol_support_mask": support,
        "P_homol_jax": p_homol,
        "P_euclid_jax": p_euclid,
        "homol_support_jax": support,
        "groups": groups,
    }


def make_dct_filter_matrix(n_vols: int, tr_s: float, hp_hz: float = 0.0039) -> np.ndarray:
    """Discrete cosine high-pass residualizing matrix ``F = I - Q Q^T``."""
    T = n_vols
    total_s = T * tr_s
    n = np.arange(T, dtype=np.float64)[:, None]
    cols = [np.ones((T, 1), dtype=np.float64) / np.sqrt(T)]
    k_max = int(np.floor(2.0 * total_s * hp_hz))
    for k in range(1, max(1, k_max) + 1):
        cols.append(np.sqrt(2.0 / T) * np.cos(np.pi * (n + 0.5) * k / T))
    Q, _ = np.linalg.qr(np.concatenate(cols, axis=1))
    return (np.eye(T) - Q @ Q.T).astype(np.float32)


def zscore_bold_jax(ts_r_t: Any) -> Any:
    """Smoothly z-score ``(R, T)`` timeseries along time axis ``-1``."""
    xp, _ = _xp(ts_r_t)
    m = xp.mean(ts_r_t, axis=-1, keepdims=True)
    v = xp.mean((ts_r_t - m) ** 2, axis=-1, keepdims=True)
    return (ts_r_t - m) / xp.sqrt(v + 1e-6)


zscore_bold = zscore_bold_jax


def apply_matched_bold_filter(bold_r_t: Any, F_filter: Optional[Any] = None) -> Any:
    """Apply identical temporal DCT filter ``F`` and row z-scoring to simulated BOLD."""
    if F_filter is not None:
        bold_r_t = bold_r_t @ F_filter.T
    return zscore_bold_jax(bold_r_t)


def spm_hrf_np(dt: float = 0.25, duration: float = 32.0) -> np.ndarray:
    t = np.arange(0.0, duration, dt)
    h = scipy_gamma.pdf(t, 6.0) - scipy_gamma.pdf(t, 16.0) / 6.0
    return (h / np.sum(np.abs(h))).astype(np.float32)


def glm_betas_jax(y_r_t: Any, X_t_k: Any, F_filter: Optional[Any] = None) -> Any:
    """Differentiable OLS regression matching empirical BIDS events GLM operator."""
    xp, _ = _xp(y_r_t, X_t_k, F_filter)
    if F_filter is not None:
        X = F_filter @ X_t_k
        Y = y_r_t @ F_filter.T
    else:
        X = X_t_k
        Y = y_r_t
    X_aug = xp.concatenate([X, xp.ones((X.shape[0], 1), dtype=xp.float32)], axis=1)
    xtX = X_aug.T @ X_aug + 1e-4 * xp.eye(X_aug.shape[1], dtype=xp.float32)
    B = xp.linalg.solve(xtX, X_aug.T @ Y.T)
    return B[: X_t_k.shape[1], :].T


glm_betas = glm_betas_jax


def _bold_dfun_clamped(bw: np.ndarray, u: np.ndarray) -> np.ndarray:
    s, f, v, q = bw[0], bw[1], bw[2], bw[3]
    recip_tau_s = np.float32(1.0 / 0.65)
    recip_tau_f = np.float32(1.0 / 0.41)
    recip_tau_o = np.float32(1.0 / 0.98)
    recip_alpha = np.float32(1.0 / 0.32)
    recip_e0 = np.float32(1.0 / 0.4)
    ds = u - recip_tau_s * s - recip_tau_f * (f - np.float32(1.0))
    df = s
    v_pow = v ** recip_alpha
    dv = recip_tau_o * (f - v_pow)
    dq = recip_tau_o * (f * (np.float32(1.0) - np.float32(0.6) ** (np.float32(1.0) / f)) * recip_e0 - v_pow * (q / v))
    return np.stack([ds, df, dv, dq], axis=0)


def _bold_dfun_vjp_np(bw: np.ndarray, u: np.ndarray, g_dfun: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact reverse-mode VJP of ``_bold_dfun_clamped`` returning ``(g_bw, g_u)``."""
    f, v, q = bw[1], bw[2], bw[3]
    g_ds, g_df, g_dv, g_dq = g_dfun[0], g_dfun[1], g_dfun[2], g_dfun[3]

    rs = np.float32(1.0 / 0.65)
    rf = np.float32(1.0 / 0.41)
    ro = np.float32(1.0 / 0.98)
    ra = np.float32(1.0 / 0.32)
    re0 = np.float32(1.0 / 0.4)
    ln_a = np.float32(np.log(0.6))
    c_1f = np.float32(0.6) ** (np.float32(1.0) / f)
    v_ra_m1 = v ** (ra - np.float32(1.0))
    v_ra_m2 = v ** (ra - np.float32(2.0))

    df_dq = ro * (np.float32(1.0) - c_1f + c_1f * ln_a / f) * re0
    dv_dq = -ro * (ra - np.float32(1.0)) * v_ra_m2 * q
    dq_dq = -ro * v_ra_m1

    g_s = -rs * g_ds + g_df
    g_f = -rf * g_ds + ro * g_dv + df_dq * g_dq
    g_v = -ro * ra * v_ra_m1 * g_dv + dv_dq * g_dq
    g_q = dq_dq * g_dq
    g_bw = np.stack([g_s, g_f, g_v, g_q], axis=0)
    g_u = g_ds
    return g_bw, g_u


def _heun_bold_step_np(bw: np.ndarray, u_in: np.ndarray, dt_s: float) -> Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    u = np.clip(u_in, np.float32(0.0), np.float32(1.15))
    k1 = _bold_dfun_clamped(bw, u)
    dt = np.float32(dt_s)
    bw1_raw = bw + dt * k1
    bw1 = np.stack(
        [
            bw1_raw[0],
            np.maximum(bw1_raw[1], np.float32(0.15)),
            np.maximum(bw1_raw[2], np.float32(0.15)),
            np.maximum(bw1_raw[3], np.float32(0.05)),
        ],
        axis=0,
    )
    k2 = _bold_dfun_clamped(bw1, u)
    bwn_raw = bw + np.float32(0.5) * dt * (k1 + k2)
    bwn = np.stack(
        [
            bwn_raw[0],
            np.maximum(bwn_raw[1], np.float32(0.15)),
            np.maximum(bwn_raw[2], np.float32(0.15)),
            np.maximum(bwn_raw[3], np.float32(0.05)),
        ],
        axis=0,
    )
    v0 = np.float32(4.0)
    k1b = np.float32(4.3 * 40.3 * 0.4 * 0.04)
    k2b = np.float32(0.5 * 25.0 * 0.4 * 0.04)
    k3b = np.float32(1.0 - 0.5)
    y_bw = v0 * (
        k1b * (np.float32(1.0) - bwn[3])
        + k2b * (np.float32(1.0) - bwn[3] / bwn[2])
        + k3b * (np.float32(1.0) - bwn[2])
    )
    return bwn, y_bw, (bw1_raw, bw1, bwn_raw, u)


def _heun_bold_step_vjp_np(
    bw: np.ndarray,
    u_in: np.ndarray,
    cache: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    bwn: np.ndarray,
    dt_s: float,
    g_bwn: np.ndarray,
    g_ybw: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    bw1_raw, bw1, bwn_raw, u = cache
    dt = np.float32(dt_s)
    v0 = np.float32(4.0)
    k1b = np.float32(4.3 * 40.3 * 0.4 * 0.04)
    k2b = np.float32(0.5 * 25.0 * 0.4 * 0.04)
    k3b = np.float32(1.0 - 0.5)

    g_bwn_tot = g_bwn.copy()
    g_bwn_tot[2] += g_ybw * v0 * (k2b * bwn[3] / (bwn[2] * bwn[2]) - k3b)
    g_bwn_tot[3] += g_ybw * v0 * (-k1b - k2b / bwn[2])

    g_bwn_raw = g_bwn_tot.copy()
    g_bwn_raw[1] *= (bwn_raw[1] >= np.float32(0.15))
    g_bwn_raw[2] *= (bwn_raw[2] >= np.float32(0.15))
    g_bwn_raw[3] *= (bwn_raw[3] >= np.float32(0.05))

    half_dt = np.float32(0.5) * dt
    g_k2 = half_dt * g_bwn_raw
    g_k1 = half_dt * g_bwn_raw

    g_bw1, g_u2 = _bold_dfun_vjp_np(bw1, u, g_k2)
    g_bw1_raw = g_bw1
    g_bw1_raw[1] *= (bw1_raw[1] >= np.float32(0.15))
    g_bw1_raw[2] *= (bw1_raw[2] >= np.float32(0.15))
    g_bw1_raw[3] *= (bw1_raw[3] >= np.float32(0.05))

    g_k1 += dt * g_bw1_raw
    g_bw_k1, g_u1 = _bold_dfun_vjp_np(bw, u, g_k1)
    g_bw = g_bwn_raw + g_bw1_raw + g_bw_k1
    g_u_in = (g_u1 + g_u2) * ((u_in >= np.float32(0.0)) & (u_in <= np.float32(1.15)))
    return g_bw, g_u_in


def _simulate_bold_jax(
    cond_drives_76: Any,
    schedule_idx: Any,
    rest_drive_76: Any,
    rest_noise_steps: Optional[Any],
    dt_bold_s: float,
    tr_s: float,
    P_100_76: Any,
    F_filter: Optional[Any],
    X_glm: Optional[Any],
    warmup_steps: int,
    c_eff_76: Optional[Any],
    block_schedule_idx: Optional[Any],
    tonic_drives_76: Optional[Any],
    drive_tau_s: float,
    resolvent_order: int,
    g_sar: float,
    deg_floor: float,
) -> Dict[str, Any]:
    import jax
    import jax.numpy as jnp

    N = cond_drives_76.shape[1]
    if c_eff_76 is not None:
        if c_eff_76.ndim != 2 or c_eff_76.shape[0] != N or c_eff_76.shape[1] != N:
            raise ValueError(f"c_eff_76 must have shape ({N}, {N}), got {c_eff_76.shape}")
        c_sym = 0.5 * (c_eff_76 + c_eff_76.T) * (1.0 - jnp.eye(N, dtype=jnp.float32))
        deg = jnp.maximum(jnp.sum(jnp.abs(c_sym), axis=1, keepdims=True), deg_floor)
        c_norm = c_sym / jnp.sqrt(deg * deg.T + 1e-6)
        c2 = c_norm @ c_norm
        if resolvent_order <= 0:
            r_net = jnp.eye(N, dtype=jnp.float32)
        elif resolvent_order == 1:
            r_net = jnp.eye(N, dtype=jnp.float32) + g_sar * c_norm
        elif resolvent_order == 2:
            c2_coef = jnp.where(g_sar == 0.0, jnp.asarray(0.0, dtype=jnp.float32), jnp.asarray(0.30, dtype=jnp.float32))
            r_net = jnp.eye(N, dtype=jnp.float32) + g_sar * c_norm + c2_coef * c2
        else:
            c3 = c2 @ c_norm
            r_net = jnp.eye(N, dtype=jnp.float32) + g_sar * c_norm + (g_sar ** 2) * c2 + (g_sar ** 3) * c3
        cond_drives_eff = 0.85 * cond_drives_76 + 0.15 * (cond_drives_76 @ c_norm.T)
        tonic_eff = (
            (0.85 * tonic_drives_76 + 0.15 * (tonic_drives_76 @ c_norm.T))
            if tonic_drives_76 is not None
            else None
        )
        noise_eff = (rest_noise_steps @ r_net.T) if rest_noise_steps is not None else None
    else:
        cond_drives_eff = cond_drives_76
        tonic_eff = tonic_drives_76
        noise_eff = rest_noise_steps

    recip_tau_s = 1.0 / 0.65
    recip_tau_f = 1.0 / 0.41
    recip_tau_o = 1.0 / 0.98
    recip_alpha = 1.0 / 0.32
    recip_e0 = 1.0 / 0.4
    v0 = 4.0
    k1b = 4.3 * 40.3 * 0.4 * 0.04
    k2b = 0.5 * 25.0 * 0.4 * 0.04
    k3b = 0.5

    def _dfun(bw, u):
        s, f, v, q = bw[0], bw[1], bw[2], bw[3]
        ds = u - recip_tau_s * s - recip_tau_f * (f - 1.0)
        df = s
        vp = v ** recip_alpha
        dv = recip_tau_o * (f - vp)
        dq = recip_tau_o * (f * (1.0 - (0.6 ** (1.0 / f))) * recip_e0 - vp * (q / v))
        return jnp.stack([ds, df, dv, dq], axis=0)

    state0 = jnp.stack(
        [jnp.zeros((N,), jnp.float32), jnp.ones((N,), jnp.float32), jnp.ones((N,), jnp.float32), jnp.ones((N,), jnp.float32)],
        axis=0,
    )

    def heun_step(bw, u_in):
        u = jnp.clip(u_in, 0.0, 1.15)
        k1 = _dfun(bw, u)
        bw1 = bw + dt_bold_s * k1
        bw1 = jnp.stack([bw1[0], jnp.maximum(bw1[1], 0.15), jnp.maximum(bw1[2], 0.15), jnp.maximum(bw1[3], 0.05)], axis=0)
        k2 = _dfun(bw1, u)
        bw_next = bw + 0.5 * dt_bold_s * (k1 + k2)
        bw_next = jnp.stack(
            [bw_next[0], jnp.maximum(bw_next[1], 0.15), jnp.maximum(bw_next[2], 0.15), jnp.maximum(bw_next[3], 0.05)],
            axis=0,
        )
        y_bw = v0 * (k1b * (1.0 - bw_next[3]) + k2b * (1.0 - bw_next[3] / bw_next[2]) + k3b * (1.0 - bw_next[2]))
        return bw_next, y_bw

    if warmup_steps > 0:
        warm_u = jnp.broadcast_to(rest_drive_76[None, :], (warmup_steps, N))
        state0, _ = jax.lax.scan(lambda s, u: (heun_step(s, u)[0], None), state0, warm_u)

    if block_schedule_idx is not None and tonic_eff is not None:
        in_block = (block_schedule_idx >= 0)[:, None]
        safe_blk = jnp.maximum(block_schedule_idx, 0)
        gap_drive = jnp.where(in_block, tonic_eff[safe_blk], rest_drive_76[None, :])
    else:
        gap_drive = rest_drive_76[None, :]
    is_rest = (schedule_idx < 0)[:, None]
    safe_idx = jnp.maximum(schedule_idx, 0)
    u_sched = jnp.where(is_rest, gap_drive, cond_drives_eff[safe_idx])
    if drive_tau_s > 0.0:
        a_lp = min(1.0, float(dt_bold_s) / float(drive_tau_s))
        _, u_sched = jax.lax.scan(
            lambda prev, cur: ((1.0 - a_lp) * prev + a_lp * cur, (1.0 - a_lp) * prev + a_lp * cur),
            rest_drive_76,
            u_sched,
        )
    if noise_eff is not None:
        u_sched = u_sched + noise_eff

    _, bold_76_steps = jax.lax.scan(heun_step, state0, u_sched)
    step_tr = max(1, int(round(tr_s / dt_bold_s)))
    bold_76_tr = jnp.transpose(bold_76_steps[::step_tr, :], (1, 0))
    bold_100_tr = P_100_76 @ bold_76_tr
    bold_filt = apply_matched_bold_filter(bold_100_tr, F_filter=F_filter)

    n_vols = bold_filt.shape[1]
    fc_raw = (bold_filt @ bold_filt.T) / float(n_vols)
    diag = jnp.sqrt(jnp.maximum(jnp.outer(jnp.diag(fc_raw), jnp.diag(fc_raw)), 1e-8))
    fc_100 = 0.5 * ((fc_raw / diag) + (fc_raw / diag).T)
    eigs = jnp.maximum(jnp.linalg.eigvalsh(fc_100), 0.0)
    eig_sum = jnp.sum(eigs) + 1e-12
    p_eig = eigs / eig_sum
    r1_frac = jnp.max(eigs) / eig_sum
    eff_rank = jnp.exp(-jnp.sum(jnp.where(p_eig > 1e-8, p_eig * jnp.log(jnp.maximum(p_eig, 1e-8)), 0.0)))
    out = {
        "bold_76_tr": bold_76_tr,
        "bold_100_filt": bold_filt,
        "fc_100": fc_100,
        "r1_frac": r1_frac,
        "eff_rank": eff_rank,
    }
    if X_glm is not None:
        out["glm_betas_100"] = glm_betas_jax(bold_filt, X_glm, F_filter=F_filter)
    return out


def simulate_continuous_run_bold(
    cond_drives_76: Any,
    schedule_idx: Any,
    rest_drive_76: Any,
    rest_noise_steps: Optional[Any],
    dt_bold_s: float,
    tr_s: float,
    P_100_76: Any,
    F_filter: Optional[Any] = None,
    X_glm: Optional[Any] = None,
    warmup_steps: int = 200,
    c_eff_76: Optional[Any] = None,
    block_schedule_idx: Optional[Any] = None,
    tonic_drives_76: Optional[Any] = None,
    drive_tau_s: float = 0.0,
    resolvent_order: int = 2,
    g_sar: float = 0.55,
    deg_floor: float = 1.0,
) -> Dict[str, Any]:
    """Differentiable continuous scanner-length Balloon-Windkessel BOLD/FC/GLM monitor."""
    if any(
        _is_jax(a)
        for a in (
            cond_drives_76,
            schedule_idx,
            rest_drive_76,
            rest_noise_steps,
            P_100_76,
            F_filter,
            X_glm,
            c_eff_76,
            block_schedule_idx,
            tonic_drives_76,
        )
        if a is not None
    ):
        return _simulate_bold_jax(
            cond_drives_76,
            schedule_idx,
            rest_drive_76,
            rest_noise_steps,
            dt_bold_s,
            tr_s,
            P_100_76,
            F_filter,
            X_glm,
            warmup_steps,
            c_eff_76,
            block_schedule_idx,
            tonic_drives_76,
            drive_tau_s,
            resolvent_order,
            g_sar,
            deg_floor,
        )

    out, _ = simulate_continuous_run_bold_vjp(
        cond_drives_76,
        schedule_idx,
        rest_drive_76,
        rest_noise_steps,
        dt_bold_s,
        tr_s,
        P_100_76,
        F_filter=F_filter,
        X_glm=X_glm,
        warmup_steps=warmup_steps,
        c_eff_76=c_eff_76,
        block_schedule_idx=block_schedule_idx,
        tonic_drives_76=tonic_drives_76,
        drive_tau_s=drive_tau_s,
        resolvent_order=resolvent_order,
        g_sar=g_sar,
        deg_floor=deg_floor,
        compute_vjp=False,
    )
    return out


def simulate_continuous_run_bold_vjp(
    cond_drives_76: np.ndarray,
    schedule_idx: np.ndarray,
    rest_drive_76: np.ndarray,
    rest_noise_steps: Optional[np.ndarray],
    dt_bold_s: float,
    tr_s: float,
    P_100_76: np.ndarray,
    *,
    d_fc_100: Optional[np.ndarray] = None,
    d_glm_betas_100: Optional[np.ndarray] = None,
    d_r1_frac: float = 0.0,
    F_filter: Optional[np.ndarray] = None,
    X_glm: Optional[np.ndarray] = None,
    warmup_steps: int = 200,
    c_eff_76: Optional[np.ndarray] = None,
    block_schedule_idx: Optional[np.ndarray] = None,
    tonic_drives_76: Optional[np.ndarray] = None,
    drive_tau_s: float = 0.0,
    resolvent_order: int = 2,
    g_sar: float = 0.55,
    deg_floor: float = 1.0,
    compute_vjp: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Pure-NumPy continuous BOLD/FC/GLM forward + exact reverse-mode adjoint VJP."""
    cond = np.asarray(cond_drives_76, dtype=np.float32)
    sched = np.asarray(schedule_idx, dtype=np.int32)
    rest = np.asarray(rest_drive_76, dtype=np.float32)
    P_mat = np.asarray(P_100_76, dtype=np.float32)
    tonic = np.asarray(tonic_drives_76, dtype=np.float32) if tonic_drives_76 is not None else None
    c_eff = np.asarray(c_eff_76, dtype=np.float32) if c_eff_76 is not None else None
    noise_in = np.asarray(rest_noise_steps, dtype=np.float32) if rest_noise_steps is not None else None
    blk = np.asarray(block_schedule_idx, dtype=np.int32) if block_schedule_idx is not None else None
    F_mat = np.asarray(F_filter, dtype=np.float32) if F_filter is not None else None
    X_mat = np.asarray(X_glm, dtype=np.float32) if X_glm is not None else None

    if cond.ndim != 2:
        raise ValueError(f"cond_drives_76 must be 2D (n_cond, N), got {cond.shape}")
    N = cond.shape[1]
    eye_n = np.eye(N, dtype=np.float32)

    if c_eff is not None:
        if c_eff.ndim != 2 or c_eff.shape != (N, N):
            raise ValueError(f"c_eff_76 must have shape ({N}, {N}), got {c_eff.shape}")
        c_sym = np.float32(0.5) * (c_eff + c_eff.T) * (np.float32(1.0) - eye_n)
        raw_deg = np.sum(np.abs(c_sym), axis=1, keepdims=True)
        deg = np.maximum(raw_deg, np.float32(deg_floor))
        p_deg = deg * deg.T + np.float32(1e-6)
        denom_m = np.sqrt(p_deg)
        c_norm = c_sym / denom_m
        c2 = c_norm @ c_norm
        if resolvent_order <= 0:
            r_net = eye_n
        elif resolvent_order == 1:
            r_net = eye_n + np.float32(g_sar) * c_norm
        elif resolvent_order == 2:
            c2_coef = np.float32(0.0 if g_sar == 0.0 else 0.30)
            r_net = eye_n + np.float32(g_sar) * c_norm + c2_coef * c2
        else:
            c3 = c2 @ c_norm
            r_net = eye_n + np.float32(g_sar) * c_norm + np.float32(g_sar ** 2) * c2 + np.float32(g_sar ** 3) * c3
        cond_eff = np.float32(0.85) * cond + np.float32(0.15) * (cond @ c_norm.T)
        tonic_eff = (np.float32(0.85) * tonic + np.float32(0.15) * (tonic @ c_norm.T)) if tonic is not None else None
        noise_eff = (noise_in @ r_net.T) if noise_in is not None else None
    else:
        cond_eff = cond
        tonic_eff = tonic
        noise_eff = noise_in

    bw = np.stack([np.zeros((N,), np.float32), np.ones((N,), np.float32), np.ones((N,), np.float32), np.ones((N,), np.float32)], axis=0)
    warm_caches = [] if (compute_vjp and warmup_steps > 0) else None
    for _ in range(int(warmup_steps)):
        bw_prev = bw
        bw, _, c_w = _heun_bold_step_np(bw_prev, rest, dt_bold_s)
        if warm_caches is not None:
            warm_caches.append((bw_prev, c_w, bw))

    if blk is not None and tonic_eff is not None:
        in_block = (blk >= 0)[:, None]
        safe_blk = np.maximum(blk, 0)
        gap_drive = np.where(in_block, tonic_eff[safe_blk], rest[None, :])
    else:
        gap_drive = np.broadcast_to(rest[None, :], (len(sched), N))
    is_rest = (sched < 0)[:, None]
    safe_idx = np.maximum(sched, 0)
    u_raw = np.where(is_rest, gap_drive, cond_eff[safe_idx])

    u_lp_prev = None
    if drive_tau_s > 0.0:
        a_lp = np.float32(min(1.0, float(dt_bold_s) / float(drive_tau_s)))
        u_ema = np.empty_like(u_raw)
        prev = rest.copy()
        for t in range(u_raw.shape[0]):
            prev = (np.float32(1.0) - a_lp) * prev + a_lp * u_raw[t]
            u_ema[t] = prev
        u_sched = u_ema if noise_eff is None else (u_ema + noise_eff)
    else:
        u_sched = u_raw if noise_eff is None else (u_raw + noise_eff)

    n_bsteps = u_sched.shape[0]
    bold_76_steps = np.empty((n_bsteps, N), dtype=np.float32)
    step_caches = [] if compute_vjp else None
    for t in range(n_bsteps):
        bw_prev = bw
        bw, y_bw, c_t = _heun_bold_step_np(bw_prev, u_sched[t], dt_bold_s)
        bold_76_steps[t] = y_bw
        if step_caches is not None:
            step_caches.append((bw_prev, c_t, bw))

    step_tr = max(1, int(round(tr_s / dt_bold_s)))
    bold_76_tr = bold_76_steps[::step_tr, :].T  # (N, N_vols)
    bold_100_tr = P_mat @ bold_76_tr

    bold_dct = (bold_100_tr @ F_mat.T) if F_mat is not None else bold_100_tr
    n_vols = bold_dct.shape[1]
    mean_b = np.mean(bold_dct, axis=-1, keepdims=True)
    u_b = bold_dct - mean_b
    var_b = np.mean(u_b * u_b, axis=-1, keepdims=True)
    inv_sb = np.float32(1.0) / np.sqrt(var_b + np.float32(1e-6))
    bold_filt = u_b * inv_sb

    fc_raw = (bold_filt @ bold_filt.T) / np.float32(n_vols)
    fc_diag = np.diag(fc_raw)
    p_diag = np.outer(fc_diag, fc_diag)
    p_diag_safe = np.maximum(p_diag, np.float32(1e-8))
    diag_mat = np.sqrt(p_diag_safe)
    fc_norm = fc_raw / diag_mat
    fc_100 = np.float32(0.5) * (fc_norm + fc_norm.T)

    w_eig, v_eig = np.linalg.eigh(fc_100)
    eigs = np.maximum(w_eig, np.float32(0.0))
    eig_sum = float(np.sum(eigs)) + 1e-12
    p_eig = eigs / eig_sum
    k_max = int(np.argmax(eigs))
    r1_frac = float(eigs[k_max] / eig_sum)
    eff_rank = float(np.exp(-np.sum(np.where(p_eig > 1e-8, p_eig * np.log(np.maximum(p_eig, 1e-8)), 0.0))))

    out: Dict[str, Any] = {
        "bold_76_tr": bold_76_tr,
        "bold_100_filt": bold_filt,
        "fc_100": fc_100,
        "r1_frac": np.float32(r1_frac),
        "eff_rank": np.float32(eff_rank),
    }
    if X_mat is not None:
        X_f = (F_mat @ X_mat) if F_mat is not None else X_mat
        Y_f = (bold_filt @ F_mat.T) if F_mat is not None else bold_filt
        X_aug = np.concatenate([X_f, np.ones((X_f.shape[0], 1), dtype=np.float32)], axis=1)
        xtX = X_aug.T @ X_aug + np.float32(1e-4) * np.eye(X_aug.shape[1], dtype=np.float32)
        B_ols = np.linalg.solve(xtX, X_aug.T @ Y_f.T)
        out["glm_betas_100"] = B_ols[: X_mat.shape[1], :].T

    if not compute_vjp:
        return out, {}

    # ------------------------------------------------------------------
    # Reverse-mode adjoint
    # ------------------------------------------------------------------
    g_bold_filt = np.zeros_like(bold_filt, dtype=np.float32)

    g_fc = np.zeros_like(fc_100, dtype=np.float32)
    if d_fc_100 is not None:
        g_fc += np.asarray(d_fc_100, dtype=np.float32)
    if float(d_r1_frac) != 0.0 and w_eig[k_max] > 0.0:
        pos_mask = w_eig > 0.0
        v_pos = v_eig[:, pos_mask]
        proj_pos = v_pos @ v_pos.T
        top_mask = (w_eig >= w_eig[k_max] - 1e-6) & pos_mask
        v_top = v_eig[:, top_mask]
        proj_top = (v_top @ v_top.T) / np.float32(max(1, int(np.sum(top_mask))))
        g_r1_fc = (proj_top - np.float32(r1_frac) * proj_pos) / np.float32(eig_sum)
        g_fc += np.float32(d_r1_frac) * g_r1_fc

    n_out_rois = bold_filt.shape[0]
    if np.any(g_fc):
        g_fcn = np.float32(0.5) * (g_fc + g_fc.T)
        g_fc_raw = g_fcn / diag_mat
        g_diag_mat = -g_fcn * fc_norm / diag_mat
        g_p_diag = g_diag_mat * np.where(p_diag > np.float32(1e-8), np.float32(0.5) / diag_mat, np.float32(0.0))
        g_dvec = (g_p_diag @ fc_diag) + (g_p_diag.T @ fc_diag)
        idx_d = np.arange(n_out_rois)
        g_fc_raw[idx_d, idx_d] += g_dvec
        g_bold_filt += ((g_fc_raw + g_fc_raw.T) @ bold_filt) / np.float32(n_vols)

    if d_glm_betas_100 is not None:
        if X_mat is None:
            raise ValueError("simulate_continuous_run_bold_vjp: d_glm_betas_100 requires X_glm")
        g_B = np.zeros((X_aug.shape[1], n_out_rois), dtype=np.float32)
        g_B[: X_mat.shape[1], :] = np.asarray(d_glm_betas_100, dtype=np.float32).T
        g_Yt = X_aug @ np.linalg.solve(xtX, g_B)
        g_Yf = g_Yt.T
        g_bold_filt += (g_Yf @ F_mat) if F_mat is not None else g_Yf

    g_u_b = g_bold_filt * inv_sb
    g_var_b = np.sum(g_bold_filt * u_b, axis=-1, keepdims=True) * (np.float32(-0.5) * (inv_sb ** 3))
    g_u_b = g_u_b + g_var_b * (np.float32(2.0 / n_vols) * u_b)
    g_bold_dct = g_u_b - np.mean(g_u_b, axis=-1, keepdims=True)
    g_b100 = (g_bold_dct @ F_mat) if F_mat is not None else g_bold_dct

    d_P_100_76 = (g_b100 @ bold_76_tr.T).astype(np.float32)
    g_b76_tr = P_mat.T @ g_b100
    g_b76_steps = np.zeros_like(bold_76_steps, dtype=np.float32)
    g_b76_steps[::step_tr, :] = g_b76_tr.T

    g_bw = np.zeros_like(bw, dtype=np.float32)
    g_u_sched = np.zeros_like(u_sched, dtype=np.float32)
    for t in range(n_bsteps - 1, -1, -1):
        bw_prev, c_t, bwn = step_caches[t]
        g_bw, g_ut = _heun_bold_step_vjp_np(bw_prev, u_sched[t], c_t, bwn, dt_bold_s, g_bw, g_b76_steps[t])
        g_u_sched[t] = g_ut

    d_rest_drive = np.zeros_like(rest, dtype=np.float32)
    if warmup_steps > 0 and warm_caches is not None:
        z_y = np.zeros((N,), dtype=np.float32)
        for t in range(warmup_steps - 1, -1, -1):
            bw_prev, c_w, bwn = warm_caches[t]
            g_bw, g_ur = _heun_bold_step_vjp_np(bw_prev, rest, c_w, bwn, dt_bold_s, g_bw, z_y)
            d_rest_drive += g_ur

    g_noise_eff = g_u_sched if noise_eff is not None else None
    if drive_tau_s > 0.0:
        a_lp = np.float32(min(1.0, float(dt_bold_s) / float(drive_tau_s)))
        one_ma = np.float32(1.0) - a_lp
        g_u_raw = np.empty_like(g_u_sched)
        g_acc = np.zeros((N,), dtype=np.float32)
        for t in range(n_bsteps - 1, -1, -1):
            g_cur = g_u_sched[t] + g_acc
            g_u_raw[t] = a_lp * g_cur
            g_acc = one_ma * g_cur
        d_rest_drive += g_acc
    else:
        g_u_raw = g_u_sched

    d_cond_eff = np.zeros_like(cond_eff, dtype=np.float32)
    np.add.at(d_cond_eff, safe_idx[~is_rest[:, 0]], g_u_raw[~is_rest[:, 0]])

    g_gap = g_u_raw[is_rest[:, 0]]
    d_tonic_eff = np.zeros_like(tonic_eff, dtype=np.float32) if tonic_eff is not None else None
    if blk is not None and tonic_eff is not None:
        in_blk_rest = blk[is_rest[:, 0]] >= 0
        safe_blk_r = np.maximum(blk[is_rest[:, 0]][in_blk_rest], 0)
        np.add.at(d_tonic_eff, safe_blk_r, g_gap[in_blk_rest])
        d_rest_drive += np.sum(g_gap[~in_blk_rest], axis=0)
    else:
        d_rest_drive += np.sum(g_gap, axis=0)

    d_c_eff = None
    if c_eff is not None:
        d_cond_drives = np.float32(0.85) * d_cond_eff + np.float32(0.15) * (d_cond_eff @ c_norm)
        g_cnorm = np.float32(0.15) * (d_cond_eff.T @ cond)
        if tonic_eff is not None and d_tonic_eff is not None:
            d_tonic_drives = np.float32(0.85) * d_tonic_eff + np.float32(0.15) * (d_tonic_eff @ c_norm)
            g_cnorm += np.float32(0.15) * (d_tonic_eff.T @ tonic)
        else:
            d_tonic_drives = None

        if noise_in is not None and g_noise_eff is not None:
            g_rnet = g_noise_eff.T @ noise_in
            if resolvent_order <= 0:
                pass
            elif resolvent_order == 1:
                g_cnorm += np.float32(g_sar) * g_rnet
            elif resolvent_order == 2:
                if g_sar != 0.0:
                    g_c2 = np.float32(0.30) * g_rnet
                    g_cnorm += np.float32(g_sar) * g_rnet + g_c2 @ c_norm.T + c_norm.T @ g_c2
            else:
                g_c3 = np.float32(g_sar ** 3) * g_rnet
                g_c2 = np.float32(g_sar ** 2) * g_rnet + g_c3 @ c_norm.T
                g_cnorm += np.float32(g_sar) * g_rnet + c2.T @ g_c3 + g_c2 @ c_norm.T + c_norm.T @ g_c2

        g_csym = g_cnorm / denom_m
        g_p_deg = -np.float32(0.5) * (g_cnorm * c_norm) / p_deg
        g_deg = (g_p_deg @ deg) + (g_p_deg.T @ deg)
        g_raw_deg = np.where(raw_deg > np.float32(deg_floor), g_deg, np.float32(0.0))
        g_csym += g_raw_deg * np.sign(c_sym)
        g_csym *= np.float32(1.0) - eye_n
        d_c_eff = np.float32(0.5) * (g_csym + g_csym.T)
    else:
        d_cond_drives = d_cond_eff
        d_tonic_drives = d_tonic_eff

    grads: Dict[str, Any] = {
        "d_cond_drives_76": d_cond_drives.astype(np.float32),
        "d_rest_drive_76": d_rest_drive.astype(np.float32),
        "d_P_100_76": d_P_100_76.astype(np.float32),
    }
    if d_tonic_drives is not None:
        grads["d_tonic_drives_76"] = d_tonic_drives.astype(np.float32)
    if d_c_eff is not None:
        grads["d_c_eff_76"] = d_c_eff.astype(np.float32)
    return out, grads


def predict_differentiable_rt(
    probs_seq: Any,
    t0_s: float = 0.25,
    dt_fix_s: float = 0.20,
    thresh: float = 0.72,
    temp: float = 0.08,
) -> Any:
    """Smooth hazard-based expected RT (seconds) across fixation rollout ``(B, T_fix, C)``."""
    xp, _ = _xp(probs_seq)
    max_p = xp.max(probs_seq, axis=-1)
    x_sig = (max_p[:, :-1] - thresh) / temp
    h = np.float32(1.0) / (np.float32(1.0) + xp.exp(-xp.clip(x_sig, -40.0, 40.0)))
    T_m1 = h.shape[1]
    one_minus_h = 1.0 - h
    ones = xp.ones((probs_seq.shape[0], 1), dtype=xp.float32)
    surv_prefix = xp.cumprod(xp.concatenate([ones, one_minus_h[:, :-1]], axis=1), axis=1)
    p_stop_early = h * surv_prefix
    p_stop_final = xp.maximum(1.0 - xp.sum(p_stop_early, axis=1, keepdims=True), 0.0)
    p_stop = xp.concatenate([p_stop_early, p_stop_final], axis=1)
    steps = xp.arange(T_m1 + 1, dtype=xp.float32)[None, :]
    exp_step = xp.sum(p_stop * steps, axis=1)
    return t0_s + dt_fix_s * exp_step


def predict_differentiable_rt_vjp(
    probs_seq: np.ndarray,
    g_rt: np.ndarray,
    t0_s: float = 0.25,
    dt_fix_s: float = 0.20,
    thresh: float = 0.72,
    temp: float = 0.08,
) -> np.ndarray:
    """Exact NumPy reverse-mode VJP wrt ``probs_seq`` for :func:`predict_differentiable_rt`."""
    probs = np.asarray(probs_seq, dtype=np.float32)
    grt = np.asarray(g_rt, dtype=np.float32)
    B, T_fix, _ = probs.shape
    T_m1 = T_fix - 1
    max_idx = np.argmax(probs[:, :-1, :], axis=-1)
    max_p = np.take_along_axis(probs[:, :-1, :], max_idx[:, :, None], axis=-1)[..., 0]
    x_sig = np.clip((max_p - np.float32(thresh)) / np.float32(temp), -40.0, 40.0)
    h = np.float32(1.0) / (np.float32(1.0) + np.exp(-x_sig))

    surv = np.empty((B, T_m1), dtype=np.float32)
    s_cur = np.ones((B,), dtype=np.float32)
    for t in range(T_m1):
        surv[:, t] = s_cur
        s_cur = s_cur * (np.float32(1.0) - h[:, t])

    p_stop_early = h * surv
    raw_final = np.float32(1.0) - np.sum(p_stop_early, axis=1, keepdims=True)
    m_fin = (raw_final > np.float32(0.0)).astype(np.float32)

    steps = np.arange(T_m1 + 1, dtype=np.float32)[None, :]
    g_pstop = (grt * np.float32(dt_fix_s))[:, None] * steps
    g_pe = g_pstop[:, :-1] - g_pstop[:, -1:] * m_fin

    g_h = np.zeros_like(h, dtype=np.float32)
    g_s_next = np.zeros((B,), dtype=np.float32)
    for t in range(T_m1 - 1, -1, -1):
        st = surv[:, t]
        ht = h[:, t]
        g_h[:, t] = g_pe[:, t] * st - g_s_next * st
        g_s_next = g_pe[:, t] * ht + g_s_next * (np.float32(1.0) - ht)

    g_max_p = g_h * h * (np.float32(1.0) - h) / np.float32(temp)
    d_probs = np.zeros_like(probs, dtype=np.float32)
    np.put_along_axis(d_probs[:, :-1, :], max_idx[:, :, None], g_max_p[:, :, None], axis=-1)
    return d_probs


def masked_vec_cosine(a: Any, b: Any, idx: Any) -> Any:
    """Cosine similarity restricted to a subset of ROI indices."""
    xp, _ = _xp(a, b, idx)
    ua = a[idx]
    vb = b[idx]
    return xp.sum(ua * vb) / (xp.sqrt(xp.sum(ua * ua) + 1e-8) * xp.sqrt(xp.sum(vb * vb) + 1e-8))


def compute_split_glm_metrics(
    glm_sim_100: np.ndarray,
    glm_emp_100: np.ndarray,
    groups: Dict[str, List[int]],
) -> Dict[str, float]:
    """Evaluate Pearson r across all 100 ROIs vs 87 non-visual, 13 visual, and executive ROIs."""
    s = np.asarray(glm_sim_100, dtype=np.float64)
    e = np.asarray(glm_emp_100, dtype=np.float64)

    def _r(idx: Optional[List[int]]) -> float:
        u = s if idx is None else s[idx]
        v = e if idx is None else e[idx]
        if len(u) < 3 or float(np.std(u)) < 1e-8 or float(np.std(v)) < 1e-8:
            return 0.0
        return float(np.corrcoef(u, v)[0, 1])

    return {
        "r_all_100": _r(None),
        "r_nonvis_87": _r(groups["nonvis"]),
        "r_vis_13": _r(groups["vis"]),
        "r_exec": _r(groups["exec_all"]),
    }


def deterministic_connectome_vjp_np(
    params: Any,
    hp: Any,
    d_c_eff: np.ndarray,
    prior_new_mean_override: Optional[float] = None,
    new_edge_scale_override: Optional[float] = None,
) -> np.ndarray:
    """Exact pure-NumPy VJP wrt ``conn_mu`` for deterministic ``sample_connectome_np``."""
    del prior_new_mean_override
    c_anat = np.asarray(params.core.C, dtype=np.float32)
    N = int(c_anat.shape[0])
    if bool(getattr(hp, "freeze_conn", False)):
        return np.zeros((N, N), dtype=np.float32)

    m_anat = (c_anat > 0).astype(np.float32)
    m_new = (
        (np.float32(1.0) - np.eye(N, dtype=np.float32)) * (np.float32(1.0) - m_anat)
        if bool(getattr(hp, "allow_new_pos_edges", True))
        else np.zeros((N, N), dtype=np.float32)
    )
    scale_new = np.float32(1.0 if new_edge_scale_override is None else float(new_edge_scale_override))
    mu = np.asarray(params.conn_mu, dtype=np.float32)

    d_anat = c_anat * np.exp(np.clip(mu, -10.0, 4.0)) * m_anat * ((mu > -10.0) & (mu < 4.0)).astype(np.float32)
    d_new = scale_new * np.exp(np.clip(mu, -12.0, 2.0)) * m_new * ((mu > -12.0) & (mu < 2.0)).astype(np.float32)
    dc_dmu = np.float32(hp.coupling_g) * (d_anat + d_new)
    return (np.asarray(d_c_eff, dtype=np.float32) * dc_dmu).astype(np.float32)


def _norm_vec_with_cache_np(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    m = np.mean(v, axis=-1, keepdims=True)
    diff = v - m
    var = np.mean(diff * diff, axis=-1, keepdims=True)
    inv = np.float32(1.0) / np.sqrt(var + np.float32(1e-5))
    return (diff * inv).astype(np.float32), inv.astype(np.float32)


def _norm_vec_vjp_np(vn: np.ndarray, inv: np.ndarray, g: np.ndarray) -> np.ndarray:
    g_mean = np.mean(g, axis=-1, keepdims=True)
    gv_mean = np.mean(g * vn, axis=-1, keepdims=True)
    return (inv * (g - g_mean - vn * gv_mean)).astype(np.float32)


def readout_step_logits_and_vjp_np(
    params: Any,
    hp: Any,
    y_steps: np.ndarray,
    g_logits: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
    """Pure-NumPy answer readout across arbitrary leading dims ``(..., N, D) -> (..., C)`` plus exact VJP."""
    from tvb.simulator.active.vsearch.agent import _get_bilateral_anchors

    y = np.asarray(y_steps, dtype=np.float32)
    anc = _get_bilateral_anchors(hp)
    bilat = bool(getattr(hp, "bilateral_mode", False))
    idx_list = (
        [anc["r_tci"], anc["l_tci"], anc["r_pfc"], anc["l_pfc"]]
        if bilat
        else [anc["r_tci"], anc["r_pfc"]]
    )
    parts: List[np.ndarray] = []
    invs: List[np.ndarray] = []
    for idx in idx_list:
        vn, inv = _norm_vec_with_cache_np(y[..., idx, :])
        parts.append(vn)
        invs.append(inv)
    ans_act = np.concatenate(parts, axis=-1)
    hw = np.asarray(params.head_answer_w, dtype=np.float32)
    hb = np.asarray(params.head_answer_b, dtype=np.float32)
    logits = (ans_act @ hw + hb).astype(np.float32)
    if g_logits is None:
        return logits, None

    gl = np.asarray(g_logits, dtype=np.float32)
    C = int(hw.shape[-1])
    D = int(y.shape[-1])
    ans_2d = ans_act.reshape(-1, int(hw.shape[0]))
    gl_2d = gl.reshape(-1, C)
    d_hw = (ans_2d.T @ gl_2d).astype(np.float32)
    d_hb = np.sum(gl_2d, axis=0).astype(np.float32)
    d_ans = (gl @ hw.T).astype(np.float32)

    dy = np.zeros_like(y, dtype=np.float32)
    for k, idx in enumerate(idx_list):
        g_part = d_ans[..., k * D : (k + 1) * D]
        dy[..., idx, :] += _norm_vec_vjp_np(parts[k], invs[k], g_part)
    return logits, {
        "dy_steps": dy,
        "d_head_answer_w": d_hw,
        "d_head_answer_b": d_hb,
    }


def warmup_cosine_lr(
    step: int,
    total_steps: int,
    peak_lr: float,
    end_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine annealing learning-rate schedule."""
    wu = max(1, min(int(warmup_steps), max(1, int(total_steps) // 2)))
    if step < wu:
        return float(peak_lr) * float(step + 1) / float(wu)
    denom = max(1, int(total_steps) - wu)
    prog = min(1.0, float(step - wu) / float(denom))
    return float(end_lr + 0.5 * (peak_lr - end_lr) * (1.0 + np.cos(np.pi * prog)))


def cosine_lr(step: int, total_steps: int, peak_lr: float, end_lr: float) -> float:
    """Cosine annealing learning-rate schedule without linear warmup."""
    denom = max(1, int(total_steps))
    prog = min(1.0, float(step) / float(denom))
    return float(end_lr + 0.5 * (peak_lr - end_lr) * (1.0 + np.cos(np.pi * prog)))


def make_ou_noise_np(
    n_steps: int,
    n_regions: int,
    dt_bold_s: float,
    seed: int,
    sigma_base: float = 0.075,
) -> np.ndarray:
    """Zero-mean Ornstein-Uhlenbeck intrinsic BOLD noise (``tau = 1.2 s``)."""
    rng = np.random.default_rng(int(seed))
    raw = rng.normal(0.0, 1.0, size=(int(n_steps), int(n_regions))).astype(np.float32)
    noise = np.zeros_like(raw)
    alpha = float(dt_bold_s / 1.2)
    sigma_in = float(np.sqrt(2.0 * alpha) * sigma_base)
    for k in range(1, int(n_steps)):
        noise[k] = (1.0 - alpha) * noise[k - 1] + sigma_in * raw[k]
    return noise


def corr_np(u: np.ndarray, v: np.ndarray) -> float:
    """Safe Pearson correlation coefficient between two 1D arrays."""
    u_f = np.asarray(u, dtype=np.float64)
    v_f = np.asarray(v, dtype=np.float64)
    if len(u_f) < 3 or float(np.std(u_f)) < 1e-8 or float(np.std(v_f)) < 1e-8:
        return 0.0
    return float(np.corrcoef(u_f, v_f)[0, 1])


def softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable float32 softmax."""
    xf = np.asarray(x, dtype=np.float32)
    m = np.max(xf, axis=axis, keepdims=True)
    e = np.exp(xf - m)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def softmax_vjp_np(probs: np.ndarray, d_probs: np.ndarray) -> np.ndarray:
    """Pull upstream gradient ``d_probs`` back through last-axis softmax -> ``d_logits``."""
    dot = np.sum(probs * d_probs, axis=-1, keepdims=True)
    return (probs * (d_probs - dot)).astype(np.float32)


def softmax_ce_vjp_np(
    logits: np.ndarray,
    labels: np.ndarray,
    weights: Optional[np.ndarray] = None,
    *,
    normalize_weights: bool = True,
) -> Tuple[float, np.ndarray]:
    """Mean (or weighted-mean) softmax cross-entropy loss + exact gradient wrt ``logits``."""
    lg = np.asarray(logits, dtype=np.float32)
    lbl = np.asarray(labels, dtype=np.int32)
    C = int(lg.shape[-1])
    probs = softmax_np(lg, axis=-1)
    log_probs = lg - np.max(lg, axis=-1, keepdims=True) - np.log(
        np.sum(np.exp(lg - np.max(lg, axis=-1, keepdims=True)), axis=-1, keepdims=True) + np.float32(1e-12)
    )
    oh = np.eye(C, dtype=np.float32)[lbl]
    ce = -np.sum(oh * log_probs, axis=-1)
    if weights is None:
        w = np.full(ce.shape, np.float32(1.0 / max(1, ce.size)), dtype=np.float32)
    else:
        w_raw = np.asarray(weights, dtype=np.float32)
        if normalize_weights:
            w = w_raw / (np.sum(w_raw) + np.float32(1e-6))
        else:
            w = w_raw / np.float32(max(1, ce.size))
    loss = float(np.sum(w * ce))
    d_logits = (w[..., None] * (probs - oh)).astype(np.float32)
    return loss, d_logits


def flat_triu_corr_vjp_np(
    a: np.ndarray,
    b: np.ndarray,
    tri: Tuple[np.ndarray, np.ndarray],
) -> Tuple[float, np.ndarray]:
    """Pearson r on upper triangle ``tri`` + exact gradient wrt ``a``."""
    af = np.asarray(a, dtype=np.float32)
    bf = np.asarray(b, dtype=np.float32)
    u = af[tri]
    v = bf[tri]
    du = u - np.mean(u)
    dv = v - np.mean(v)
    nu = np.sqrt(np.sum(du * du) + np.float32(1e-8))
    nv = np.sqrt(np.sum(dv * dv) + np.float32(1e-8))
    r = float(np.sum(du * dv) / (nu * nv))
    g_u = dv / (nu * nv) - np.float32(r) * du / (nu * nu)
    g_a = np.zeros_like(af, dtype=np.float32)
    g_a[tri] = g_u.astype(np.float32)
    return r, g_a


def masked_cosine_vjp_np(
    a: np.ndarray,
    b: np.ndarray,
    idx: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Cosine similarity on optional ROI indices + exact gradient wrt ``a``."""
    af = np.asarray(a, dtype=np.float32)
    bf = np.asarray(b, dtype=np.float32)
    ua = af if idx is None else af[idx]
    vb = bf if idx is None else bf[idx]
    na = np.sqrt(np.sum(ua * ua) + np.float32(1e-8))
    nb = np.sqrt(np.sum(vb * vb) + np.float32(1e-8))
    cos = float(np.sum(ua * vb) / (na * nb))
    g_u = vb / (na * nb) - np.float32(cos) * ua / (na * na)
    if idx is None:
        return cos, g_u.astype(np.float32)
    g_a = np.zeros_like(af, dtype=np.float32)
    g_a[idx] = g_u.astype(np.float32)
    return cos, g_a


def masked_pearson_vjp_np(
    a: np.ndarray,
    b: np.ndarray,
    idx: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Pearson r on optional ROI indices + exact gradient wrt ``a``."""
    af = np.asarray(a, dtype=np.float32)
    bf = np.asarray(b, dtype=np.float32)
    va = af if idx is None else af[idx]
    vb = bf if idx is None else bf[idx]
    du = va - np.mean(va)
    dv = vb - np.mean(vb)
    nu = np.sqrt(np.sum(du * du) + np.float32(1e-8))
    nv = np.sqrt(np.sum(dv * dv) + np.float32(1e-8))
    r = float(np.sum(du * dv) / (nu * nv))
    g_u = dv / (nu * nv) - np.float32(r) * du / (nu * nu)
    if idx is None:
        return r, g_u.astype(np.float32)
    g_a = np.zeros_like(af, dtype=np.float32)
    g_a[idx] = g_u.astype(np.float32)
    return r, g_a


def fc_spectrum_vjp_np(fc_avg: np.ndarray, g_r1: float = 0.0) -> Tuple[float, float, np.ndarray]:
    """Compute ``(r1_frac, eff_rank, d_fc_from_r1)`` from symmetric FC matrix."""
    fc = 0.5 * (np.asarray(fc_avg, dtype=np.float64) + np.asarray(fc_avg, dtype=np.float64).T)
    eigvals, eigvecs = np.linalg.eigh(fc)
    pos_mask = eigvals > 0.0
    eigs = np.where(pos_mask, eigvals, 0.0)
    esum = float(np.sum(eigs)) + 1e-12
    pe = eigs / esum
    k_max = int(np.argmax(eigs))
    r1 = float(eigs[k_max] / esum) if eigs[k_max] > 0.0 else 0.0
    effr = float(np.exp(-np.sum(np.where(pe > 1e-8, pe * np.log(np.maximum(pe, 1e-8)), 0.0))))
    if g_r1 == 0.0 or eigs[k_max] <= 0.0:
        return r1, effr, np.zeros_like(fc_avg, dtype=np.float32)
    top_mask = pos_mask & np.isclose(eigvals, eigvals[k_max], rtol=0.0, atol=1e-7)
    top_w = 1.0 / float(max(1, int(np.sum(top_mask))))
    g_e = np.zeros_like(eigvals, dtype=np.float64)
    for j in range(len(eigvals)):
        if pos_mask[j]:
            g_e[j] = g_r1 * ((top_w if top_mask[j] else 0.0) - r1) / esum
    g_fc = (eigvecs @ (g_e[:, None] * eigvecs.T)).astype(np.float32)
    return r1, effr, g_fc


def gaussian_log_prob_and_vjp_np(
    actions: np.ndarray,
    mus: np.ndarray,
    raw_log_std: np.ndarray,
    min_log_std: float,
    adv: np.ndarray,
    coef: float = -1.0,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute ``loss = coef * mean(log_prob * adv)`` and exact gradients ``(d_mus, d_raw_log_std)``."""
    act = np.asarray(actions, dtype=np.float32)
    mu = np.asarray(mus, dtype=np.float32)
    rls = np.asarray(raw_log_std, dtype=np.float32)
    eff_ls = np.maximum(rls, np.float32(min_log_std))
    var = np.exp(np.float32(2.0) * eff_ls)
    diff = act - mu
    lp = -np.float32(0.5) * np.sum(
        (diff * diff) / var + np.float32(2.0) * eff_ls + np.float32(np.log(2.0 * np.pi)),
        axis=-1,
    )
    loss = float(coef) * float(np.mean(lp * adv))
    w_bt = (np.float32(coef) / np.float32(max(1, adv.size))) * adv
    d_mu = (w_bt[..., None] * diff / var).astype(np.float32)
    active_ls = (rls >= np.float32(min_log_std)).astype(np.float32)
    d_ls = active_ls * np.sum(w_bt[..., None] * ((diff * diff) / var - np.float32(1.0)), axis=(0, 1))
    return loss, d_mu, d_ls.astype(np.float32)


def tree_l2_norm_np(params_tree: Any) -> float:
    """Global L2 norm over all non-None leaves of ``VisualSearchParams``."""
    sq = 0.0
    for f in params_tree._fields:
        v = getattr(params_tree, f)
        if v is None:
            continue
        if f == "core":
            for cf in v._fields:
                cv = getattr(v, cf)
                if cv is not None:
                    sq += float(np.sum(np.square(cv)))
        else:
            sq += float(np.sum(np.square(v)))
    return float(np.sqrt(sq + 1e-12))


def tree_add_scaled_np(dst: Any, src: Any, scale: float = 1.0) -> Any:
    """Return ``dst + scale * src`` across non-None leaves of two ``VisualSearchParams`` trees."""
    s_f = np.float32(scale)
    if dst is None:
        return src
    kwargs: Dict[str, Any] = {}
    for f in dst._fields:
        va = getattr(dst, f)
        vb = getattr(src, f)
        if f == "core":
            ckw = {}
            for cf in va._fields:
                ca, cb = getattr(va, cf), getattr(vb, cf)
                if ca is None and cb is None:
                    ckw[cf] = None
                elif ca is None:
                    ckw[cf] = (s_f * np.asarray(cb, dtype=np.float32)).astype(np.float32)
                elif cb is None:
                    ckw[cf] = np.asarray(ca, dtype=np.float32)
                else:
                    ckw[cf] = (np.asarray(ca, dtype=np.float32) + s_f * np.asarray(cb, dtype=np.float32)).astype(np.float32)
            kwargs["core"] = type(va)(**ckw)
        elif va is None and vb is None:
            kwargs[f] = None
        elif va is None:
            kwargs[f] = (s_f * np.asarray(vb, dtype=np.float32)).astype(np.float32)
        elif vb is None:
            kwargs[f] = np.asarray(va, dtype=np.float32)
        else:
            kwargs[f] = (np.asarray(va, dtype=np.float32) + s_f * np.asarray(vb, dtype=np.float32)).astype(np.float32)
    return type(dst)(**kwargs)


def rollout_active_segments_cpp(
    trainer: Any,
    images: np.ndarray,
    task_ids: np.ndarray,
    *,
    n_saccades: int,
    deterministic: bool = False,
    eps_actions: Optional[np.ndarray] = None,
    eps_conn: Optional[np.ndarray] = None,
    cort_noise: Optional[np.ndarray] = None,
    min_log_std: float = -2.2,
    want_traces: bool = False,
    cue_scale: float = 1.0,
) -> Dict[str, Any]:
    """Execute closed-loop active visual search rollout on ``CppVisualSearchTrainer``.

    Caches the full ``F = n_saccades + 1`` segment trajectory inside ``trainer`` on
    the final segment so ``trainer.backward_segments(...)`` can immediately backprop.
    """
    F = int(n_saccades) + 1
    imgs = np.ascontiguousarray(images, dtype=np.float32)
    tids_1d = np.ascontiguousarray(task_ids, dtype=np.int32)
    B = int(imgs.shape[0])
    GG = int(trainer.hp.periph_grid) ** 2
    G = int(trainer.hp.periph_grid)

    img_idx = np.broadcast_to(np.arange(B, dtype=np.int32)[None, :], (F, B)).copy()
    tids_fb = np.broadcast_to(tids_1d[None, :], (F, B)).copy()
    pos_fb = np.zeros((F, B, 2), dtype=np.float32)
    vis_fb = np.zeros((F, B, GG), dtype=np.float32)
    cue_f = np.full((F,), float(cue_scale), dtype=np.float32)
    actions_seq = np.zeros((B, int(n_saccades), 2), dtype=np.float32)

    cell_w = int(imgs.shape[2]) // G
    coords_1d = ((np.arange(G, dtype=np.float32) * cell_w + cell_w * 0.5 + 0.5) / np.float32(imgs.shape[2])) * 2.0 - 1.0
    gy, gx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
    cur_vis = np.zeros((B, G, G), dtype=np.float32)

    ior_supp = float(getattr(trainer.hp, "ior_suppression", 0.0))
    use_dorsal_ior = (ior_supp > 0.0) and (str(trainer.hp.action_mode) == "delta")
    if use_dorsal_ior:
        ch16 = int(imgs.shape[1]) // 16
        cw16 = int(imgs.shape[2]) // 16
        g16_y = ((np.arange(16, dtype=np.float32) * ch16 + ch16 * 0.5) / np.float32(imgs.shape[1])) * 2.0 - 1.0
        g16_x = ((np.arange(16, dtype=np.float32) * cw16 + cw16 * 0.5) / np.float32(imgs.shape[2])) * 2.0 - 1.0
        gy16, gx16 = np.meshgrid(g16_y, g16_x, indexing="ij")
        g16_xy = np.stack([gx16.ravel(), gy16.ravel()], axis=-1)
        sal16_base = np.mean(np.sum(imgs.reshape(B, 16, ch16, 16, cw16, 3), axis=-1), axis=(2, 4))
        vis16 = np.zeros((B, 16, 16), dtype=np.float32)

    raw_ls = np.asarray(trainer.get_params().saccade_log_std, dtype=np.float32)
    eff_ls = np.maximum(raw_ls, np.float32(min_log_std))
    std = np.exp(eff_ls).astype(np.float32)

    lo_fin = sa_fin = va_fin = xtr_fin = ytr_fin = strc_fin = None
    kl_fin = 0.0
    for f in range(F):
        p_cur = pos_fb[f]
        foot = np.exp(
            -12.0 * ((gx[None, :, :] - p_cur[:, 0:1, None]) ** 2 + (gy[None, :, :] - p_cur[:, 1:2, None]) ** 2)
        ).astype(np.float32)
        cur_vis = np.maximum(cur_vis, foot)
        vis_fb[f] = cur_vis.reshape(B, GG)

        is_last = f == F - 1
        K_seg = int(trainer.hp.mhsa.steps_per_token)
        cn_f = None if cort_noise is None else np.ascontiguousarray(cort_noise[: (f + 1) * K_seg], dtype=np.float32)
        lo, sa, va, kl, xtr, ytr, strc = trainer.forward_segments(
            imgs,
            img_idx[: f + 1],
            pos_fb[: f + 1],
            tids_fb[: f + 1],
            vis_fb[: f + 1],
            cue_f[: f + 1],
            eps_conn=eps_conn,
            cort_noise=cn_f,
            want_traces=bool(want_traces and is_last),
        )
        if not is_last:
            mu_f = sa[-1]
            if use_dorsal_ior:
                foot16 = np.exp(
                    -10.0 * ((gx16[None, :, :] - p_cur[:, 0:1, None]) ** 2 + (gy16[None, :, :] - p_cur[:, 1:2, None]) ** 2)
                ).astype(np.float32)
                vis16 = np.maximum(vis16, foot16)
                fef_bias = 1.0 + 0.25 * np.tanh(
                    mu_f[:, 0, None, None] * gx16[None, :, :] + mu_f[:, 1, None, None] * gy16[None, :, :]
                )
                pri_map = sal16_base * np.maximum(1.0 - ior_supp * vis16, 0.02) * fef_bias
                pri_flat = pri_map.reshape(B, -1)
                p_max = np.max(pri_flat, axis=-1, keepdims=True)
                w_peak = np.exp((pri_flat - p_max) / 0.008) * (pri_flat > 1e-4)
                w_sum = np.sum(w_peak, axis=-1, keepdims=True)
                peak_xy = np.where(w_sum > 1e-6, (w_peak @ g16_xy) / (w_sum + 1e-8), p_cur)
                if deterministic or eps_actions is None:
                    next_pos = np.clip(peak_xy, -0.75, 0.75).astype(np.float32)
                else:
                    next_pos = np.clip(peak_xy + 0.03 * eps_actions[:, f, :], -0.75, 0.75).astype(np.float32)
                act = (next_pos - p_cur).astype(np.float32)
                actions_seq[:, f, :] = act
                pos_fb[f + 1] = next_pos
            else:
                if deterministic or eps_actions is None:
                    act = mu_f
                else:
                    act = mu_f + std[None, :] * eps_actions[:, f, :]
                actions_seq[:, f, :] = act
                pos_fb[f + 1] = np.clip(p_cur + act, -0.75, 0.75).astype(np.float32)
        else:
            lo_fin, sa_fin, va_fin, kl_fin = lo, sa, va, kl
            xtr_fin, ytr_fin, strc_fin = xtr, ytr, strc

    assert lo_fin is not None and sa_fin is not None and va_fin is not None
    return {
        "logits": np.transpose(lo_fin, (1, 0, 2)).astype(np.float32),
        "mu_seq": np.transpose(sa_fin[:-1], (1, 0, 2)).astype(np.float32),
        "sacc_all": np.transpose(sa_fin, (1, 0, 2)).astype(np.float32),
        "actions_seq": actions_seq,
        "pos_all": np.transpose(pos_fb, (1, 0, 2)).astype(np.float32),
        "values_all": np.transpose(va_fin, (1, 0)).astype(np.float32),
        "kl_conn": float(kl_fin),
        "x_tr": xtr_fin,
        "y_tr": ytr_fin,
        "surp_tr": strc_fin,
        "eff_log_std": eff_ls,
        "raw_log_std": raw_ls,
    }


def probe_bold_drives_cpp(
    trainer: Any,
    probe_imgs: np.ndarray,
    probe_tids: np.ndarray,
    n_cond_groups: int,
    group_size: int,
    *,
    n_saccades: int = 2,
) -> Dict[str, Any]:
    """Run deterministic probe rollout with traces and return BOLD drives + cached tensors."""
    from tvb.simulator.active.vsearch.forward_monitors import compute_bold_drive

    B = int(probe_imgs.shape[0])
    F = int(n_saccades) + 1
    K = int(trainer.hp.mhsa.steps_per_token)
    N = int(trainer.hp.mhsa.n_regions)
    D = int(trainer.hp.mhsa.d_model)
    T_tot = F * K

    ro = rollout_active_segments_cpp(
        trainer,
        probe_imgs,
        probe_tids,
        n_saccades=n_saccades,
        deterministic=True,
        eps_conn=None,
        want_traces=True,
    )
    x_b = ro["x_tr"].transpose(1, 0, 2, 3)
    y_b = ro["y_tr"].transpose(1, 0, 2, 3)
    s_b = ro["surp_tr"].transpose(1, 0, 2, 3)

    d_all = compute_bold_drive(
        x_b.reshape(B * T_tot, N, D),
        y_b.reshape(B * T_tot, N, D),
        s_b.reshape(B * T_tot, N, int(trainer.hp.mhsa.n_heads)),
        mode="metabolic",
    ).reshape(B, T_tot, N)
    d_b = np.mean(d_all, axis=1)

    n_task_items = int(n_cond_groups) * int(group_size)
    cond_drives = np.mean(d_b[:n_task_items].reshape(int(n_cond_groups), int(group_size), N), axis=1).astype(np.float32)
    rest_drive = np.mean(d_b[n_task_items:], axis=0).astype(np.float32)
    return {
        "cond_drives": cond_drives,
        "rest_drive": rest_drive,
        "mean_abs_y": float(np.mean(np.abs(y_b))),
        "x_b": x_b,
        "y_b": y_b,
        "s_b": s_b,
    }


def bold_drive_vjp_from_traces_np(
    x_b: np.ndarray,
    y_b: np.ndarray,
    s_b: np.ndarray,
    n_cond_groups: int,
    group_size: int,
    *,
    d_cond_drives: Optional[np.ndarray] = None,
    d_rest_drive: Optional[np.ndarray] = None,
    w_mean_abs_y: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate ``(d_cond_drives, d_rest_drive, mean_abs_y)`` back into ``(dx_tr, dy_tr, dsurp_tr)``."""
    from tvb.simulator.active.vsearch.forward_monitors import compute_bold_drive_vjp

    B, T_tot, N, D = y_b.shape
    H = int(s_b.shape[-1])
    n_task_items = int(n_cond_groups) * int(group_size)
    g_db = np.zeros((B, N), dtype=np.float32)
    if d_cond_drives is not None:
        dcd = np.asarray(d_cond_drives, dtype=np.float32)
        g_db[:n_task_items] += np.repeat(dcd / float(group_size), int(group_size), axis=0)
    if d_rest_drive is not None:
        n_rest = max(1, B - n_task_items)
        g_db[n_task_items:] += np.asarray(d_rest_drive, dtype=np.float32)[None, :] / float(n_rest)
    g_d_all = np.broadcast_to(g_db[:, None, :], (B, T_tot, N)) / np.float32(T_tot)
    dx_b, dy_b, ds_b = compute_bold_drive_vjp(
        x_b.reshape(B * T_tot, N, D),
        y_b.reshape(B * T_tot, N, D),
        s_b.reshape(B * T_tot, N, H),
        g_d_all.reshape(B * T_tot, N),
        mode="metabolic",
    )
    dx_b = dx_b.reshape(B, T_tot, N, D)
    dy_b = dy_b.reshape(B, T_tot, N, D)
    ds_b = ds_b.reshape(B, T_tot, N, H)
    if w_mean_abs_y != 0.0:
        dy_b = dy_b + np.float32(w_mean_abs_y / max(1, y_b.size)) * np.sign(y_b).astype(np.float32)
    return (
        np.ascontiguousarray(dx_b.transpose(1, 0, 2, 3), dtype=np.float32),
        np.ascontiguousarray(dy_b.transpose(1, 0, 2, 3), dtype=np.float32),
        np.ascontiguousarray(ds_b.transpose(1, 0, 2, 3), dtype=np.float32),
    )
