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

"""Human Connectome Project (ENIGMA / CBIG) Schaefer-100 (17-Network) connectome builder & loader.

Downloads on demand and caches ``schaefer100_hcp.npz`` in the user's cache directory
(``${TVB_CACHE_DIR:-~/.cache/tvb}/schaefer100_hcp.npz``, or ``$TVB_SCHAEFER100_NPZ``) rather than
bundling binary data in the repository or wheels.

Upstream sources & licenses:
- Structural connectivity: MICA-MNI/ENIGMA ``strucMatrix_ctx_schaefer_100.csv`` (**BSD 3-Clause**),
  group-averaged (`n = 207`) matrix derived from WU-Minn Human Connectome Project (HCP) Young Adult
  diffusion MRI (subject to HCP Open Access Data Use Terms / acknowledgment requirements).
- Centroid coordinates & parcellation labels: ThomasYeoLab/CBIG ``Schaefer2018_100Parcels_{7,17}Networks``
  MNI152 2mm centroids (**MIT License**; Schaefer et al., 2018, *Cerebral Cortex*).

Zero top-level ``jax`` import so TVB + standalone C++ backends work without JAX.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import tempfile
import urllib.request
from typing import List, Optional, Tuple

import numpy as np

from tvb.datatypes.connectivity import Connectivity


_ENIGMA_SC_URL = (
    "https://raw.githubusercontent.com/MICA-MNI/ENIGMA/master/enigmatoolbox/datasets/"
    "matrices/hcp_connectivity/strucMatrix_ctx_schaefer_100.csv"
)
_CBIG_BASE = (
    "https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/"
    "brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI/Centroid_coordinates"
)
_CBIG_7N_URL = f"{_CBIG_BASE}/Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.csv"
_CBIG_17N_URL = f"{_CBIG_BASE}/Schaefer2018_100Parcels_17Networks_order_FSLMNI152_2mm.Centroid_RAS.csv"


def default_schaefer100_cache_path() -> str:
    """Resolve the writable cache path for ``schaefer100_hcp.npz``."""
    explicit = os.environ.get("TVB_SCHAEFER100_NPZ")
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    cache_root = os.environ.get("TVB_CACHE_DIR")
    if not cache_root:
        xdg = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        cache_root = os.path.join(xdg, "tvb")
    candidate = os.path.join(os.path.abspath(os.path.expanduser(cache_root)), "schaefer100_hcp.npz")
    parent = os.path.dirname(candidate)
    try:
        os.makedirs(parent, exist_ok=True)
        return candidate
    except OSError:
        fallback_dir = os.path.join(tempfile.gettempdir(), "tvb_cache")
        os.makedirs(fallback_dir, exist_ok=True)
        return os.path.join(fallback_dir, "schaefer100_hcp.npz")


SCHAEFER100_NPZ_PATH = default_schaefer100_cache_path()
DEFAULT_NPZ_PATH = SCHAEFER100_NPZ_PATH

# Pinned functional contralateral anchor pairs (LH 0..49 <-> RH 50..99 in 17Networks order):
#   V1/Striate (2 <-> 53), TCI/TempOcc (13 <-> 64), SPL/PCIP (15 <-> 66),
#   FEF (19 <-> 69), SalVentAttnB_PFCmp/dACC (26 <-> 76), ContA_PFCl/DLPFC (31 <-> 80)
_PINNED_ANCHOR_PAIRS: Tuple[Tuple[int, int], ...] = (
    (2, 53),
    (13, 64),
    (15, 66),
    (19, 69),
    (26, 76),
    (31, 80),
)


def _compute_mirror_idx(ras_17: np.ndarray) -> np.ndarray:
    ras_64 = np.asarray(ras_17, dtype=np.float64)
    mirror_idx = np.zeros((100,), dtype=np.int32)
    for i in range(100):
        target_start = 50 if i < 50 else 0
        refl = np.array([-ras_64[i, 0], ras_64[i, 1], ras_64[i, 2]], dtype=np.float64)
        d_opp = np.linalg.norm(ras_64[target_start : target_start + 50] - refl, axis=-1)
        mirror_idx[i] = target_start + int(np.argmin(d_opp))
    for lh_i, rh_i in _PINNED_ANCHOR_PAIRS:
        mirror_idx[lh_i] = rh_i
        mirror_idx[rh_i] = lh_i
    return mirror_idx


def _load_centroids_from_url(url: str) -> Tuple[List[str], np.ndarray]:
    with urllib.request.urlopen(url, timeout=15) as resp:
        txt = resp.read().decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(txt)))
    labels = [r["ROI Name"].strip() for r in rows]
    ras = np.array(
        [[float(r["R"]), float(r["A"]), float(r["S"])] for r in rows],
        dtype=np.float32,
    )
    return labels, ras


def build_and_save_schaefer100_hcp(out_path: Optional[str] = None) -> str:
    """Download ENIGMA HCP Schaefer-100 SC & CBIG 7N/17N centroids, permute, and atomically save NPZ."""
    target_path = out_path or default_schaefer100_cache_path()
    labels_7, ras_7 = _load_centroids_from_url(_CBIG_7N_URL)
    labels_17, ras_17 = _load_centroids_from_url(_CBIG_17N_URL)
    if len(labels_7) != 100 or len(labels_17) != 100:
        raise RuntimeError(f"Expected 100 parcels, got {len(labels_7)} and {len(labels_17)}")

    with urllib.request.urlopen(_ENIGMA_SC_URL, timeout=15) as resp:
        mat_txt = resp.read().decode("utf-8").strip().splitlines()
    sc7 = np.array([[float(x) for x in row.split(",")] for row in mat_txt], dtype=np.float64)
    if sc7.shape != (100, 100):
        raise RuntimeError(f"Expected (100, 100) SC matrix, got {sc7.shape}")

    perm = np.zeros((100,), dtype=np.int32)
    dists_match = np.zeros((100,), dtype=np.float64)
    for i in range(100):
        h0 = 0 if i < 50 else 50
        d = np.linalg.norm(ras_7[h0 : h0 + 50] - ras_17[i], axis=-1)
        j = h0 + int(np.argmin(d))
        perm[i] = j
        dists_match[i] = float(d[j - h0])

    if len(set(perm.tolist())) != 100 or float(np.max(dists_match)) > 1e-4:
        raise RuntimeError(
            f"7N->17N permutation check failed: unique={len(set(perm.tolist()))}, "
            f"max_dist={float(np.max(dists_match)):.4f} mm"
        )

    sc_pos = np.maximum(sc7, 0.0)
    sc17 = sc_pos[np.ix_(perm, perm)] * (1.0 - np.eye(100, dtype=np.float64))
    sc17 = 0.5 * (sc17 + sc17.T) * (1.0 - np.eye(100, dtype=np.float64))

    eigvals = np.linalg.eigvals(sc17)
    rho = float(np.max(np.abs(eigvals)))
    c_anat = (sc17 / (rho + 1e-8)).astype(np.float32)

    r_cc = np.array([0.0, -15.0, 18.0], dtype=np.float64)
    lengths = np.zeros((100, 100), dtype=np.float32)
    ras_64 = ras_17.astype(np.float64)
    for i in range(100):
        for j in range(100):
            if i == j or sc17[i, j] <= 0.0:
                continue
            same_hemi = (i < 50) == (j < 50)
            if same_hemi:
                lengths[i, j] = float(1.25 * np.linalg.norm(ras_64[i] - ras_64[j]))
            else:
                lengths[i, j] = float(
                    np.linalg.norm(ras_64[i] - r_cc) + np.linalg.norm(ras_64[j] - r_cc)
                )

    mirror_idx = _compute_mirror_idx(ras_64)

    out_dir = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{target_path}.{os.getpid()}.tmp.npz"
    try:
        with open(tmp_path, "wb") as f:
            np.savez_compressed(
                f,
                c_anat=c_anat,
                sc_raw=sc17.astype(np.float32),
                lengths=lengths,
                ras_17=ras_17.astype(np.float32),
                labels_17=np.array(labels_17),
                perm_7_to_17=perm,
                mirror_idx=mirror_idx,
                rho=np.array(rho, dtype=np.float32),
            )
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return target_path


def _ensure_npz(npz_path: Optional[str]) -> str:
    resolved = npz_path or default_schaefer100_cache_path()
    if not os.path.exists(resolved):
        build_and_save_schaefer100_hcp(resolved)
    return resolved


def load_schaefer100_mirror_np(npz_path: Optional[str] = None) -> np.ndarray:
    """Load contralateral ``(100,)`` mirror index array offline-safe and without importing JAX."""
    resolved = npz_path or default_schaefer100_cache_path()
    if os.path.exists(resolved):
        with np.load(resolved, allow_pickle=False) as data:
            return data["mirror_idx"].astype(np.int32)
    if npz_path is not None:
        build_and_save_schaefer100_hcp(resolved)
        with np.load(resolved, allow_pickle=False) as data:
            return data["mirror_idx"].astype(np.int32)
    from tvb.simulator.active.vsearch.empirical_bridge import SCHAEFER100_17N_RAS

    ras = np.asarray([r[1] for r in SCHAEFER100_17N_RAS], dtype=np.float64)
    return _compute_mirror_idx(ras)


def load_schaefer100_connectome_np(
    npz_path: Optional[str] = None,
    sym_deg_normalize: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray]:
    """Load HCP Schaefer-100 (17N) connectome weights, tract lengths (mm), labels, and mirror map in NumPy."""
    resolved = _ensure_npz(npz_path)
    with np.load(resolved, allow_pickle=False) as data:
        if sym_deg_normalize:
            sc_raw = data["sc_raw"].astype(np.float64) * (1.0 - np.eye(100, dtype=np.float64))
            deg = np.maximum(np.sum(sc_raw, axis=1, keepdims=True), 1e-6)
            c_arr = (sc_raw / np.sqrt(deg @ deg.T)).astype(np.float32)
        else:
            c_arr = data["c_anat"].astype(np.float32)
        lengths = data["lengths"].astype(np.float32)
        labels = [str(x) for x in data["labels_17"]]
        mirror_idx = data["mirror_idx"].astype(np.int32)
    return c_arr, lengths, labels, mirror_idx


def load_schaefer100_connectome(
    npz_path: Optional[str] = None,
    sym_deg_normalize: bool = False,
):
    """Load HCP Schaefer-100 (17N) connectome weights, tract lengths (mm), labels, and mirror map as JAX arrays."""
    import jax

    c_arr, lengths, labels, mirror_idx = load_schaefer100_connectome_np(
        npz_path=npz_path, sym_deg_normalize=sym_deg_normalize
    )
    return jax.device_put(c_arr), jax.device_put(lengths), labels, mirror_idx


def make_schaefer100_tvb_connectivity(
    npz_path: Optional[str] = None,
    sym_deg_normalize: bool = False,
) -> Connectivity:
    """Build a configured TVB :class:`Connectivity` from the Schaefer-100 HCP connectome."""
    resolved = _ensure_npz(npz_path)
    c_arr, lengths, labels, _ = load_schaefer100_connectome_np(
        npz_path=resolved, sym_deg_normalize=sym_deg_normalize
    )
    with np.load(resolved, allow_pickle=False) as data:
        ras = np.asarray(data["ras_17"], dtype=np.float64)
    norms = np.linalg.norm(ras, axis=-1, keepdims=True)
    orient = ras / np.maximum(norms, 1e-8)
    conn = Connectivity(
        weights=c_arr.astype(np.float64),
        tract_lengths=lengths.astype(np.float64),
        region_labels=np.asarray(labels),
        centres=ras,
        orientations=orient,
        cortical=np.ones((len(labels),), dtype=bool),
        areas=np.ones((len(labels),), dtype=np.float64),
    )
    conn.configure()
    return conn


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Prefetch and cache the HCP Schaefer-100 (17N) connectome NPZ.")
    parser.add_argument("--prefetch", action="store_true", help="Download and write cache file if missing (or overwrite).")
    parser.add_argument("--out", type=str, default=None, help="Output NPZ path (defaults to TVB cache path).")
    args = parser.parse_args(argv)
    target = args.out or default_schaefer100_cache_path()
    if args.prefetch or not os.path.exists(target):
        saved = build_and_save_schaefer100_hcp(target)
        print(f"Cached Schaefer-100 HCP connectome at {saved}")
    else:
        print(f"Using cached Schaefer-100 HCP connectome at {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
