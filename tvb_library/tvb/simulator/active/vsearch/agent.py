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

"""CT-MHSA active visual search agent for TVB C++ IR inference and JAX training.

IMPORTANT: This module maintains **zero top-level ``jax`` or ``optax`` imports** so
``tvb.simulator.active.vsearch`` runs purely on NumPy + ``cpp`` without
requiring training dependencies.
"""

from __future__ import annotations

import copy
import json
import os
import pickle
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp

from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.projections import ProjectionSurfaceEEG
from tvb.datatypes.region_mapping import RegionMapping
from tvb.simulator import integrators, monitors
from tvb.simulator.mosaic import IntraProjection, NetworkSet, Simulator as MosaicSimulator, Subnetwork
from tvb.simulator.models.ct_mhsa import (
    CorticoThalamicMHSA,
    VariationalConnectivity,
    make_apical_matrix,
)


# Key cortical ROI indices in TVB 76-region RM (RH: 0..37, LH: 38..75)
IDX_R_CCA = 3
IDX_R_FEF = 7
IDX_R_PCIP = 14
IDX_R_PCS = 16
IDX_R_PFC = 18
IDX_R_TCI = 31
IDX_R_V1 = 35
IDX_R_V2 = 36

IDX_L_CCA = 41
IDX_L_FEF = 45
IDX_L_PCIP = 52
IDX_L_PCS = 54
IDX_L_PFC = 56
IDX_L_TCI = 69
IDX_L_V1 = 73
IDX_L_V2 = 74

# Human Schaefer-100 (17-Network) Bilateral Anchors (LH 0..49, RH 50..99)
S100_L_V1 = 2     # 17Networks_LH_VisCent_Striate_1
S100_R_V1 = 53    # 17Networks_RH_VisPeri_StriCal_1
S100_L_TCI = 13   # 17Networks_LH_DorsAttnA_TempOcc_1
S100_R_TCI = 64   # 17Networks_RH_DorsAttnA_TempOcc_1
S100_L_PCIP = 15  # 17Networks_LH_DorsAttnA_SPL_1
S100_R_PCIP = 66  # 17Networks_RH_DorsAttnA_SPL_1
S100_L_FEF = 19   # 17Networks_LH_DorsAttnB_FEF_1
S100_R_FEF = 69   # 17Networks_RH_DorsAttnB_FEF_1
S100_L_CCA = 26   # 17Networks_LH_SalVentAttnB_PFCmp_1
S100_R_CCA = 76   # 17Networks_RH_SalVentAttnB_PFCmp_1
S100_L_PFC = 31   # 17Networks_LH_ContA_PFCl_1
S100_R_PFC = 80   # 17Networks_RH_ContA_PFCl_1

_CENTRES_76_CACHE: Optional[Tuple[List[str], np.ndarray]] = None


# ---------------------------------------------------------------------------
# Checkpoint-compatible NamedTuple schemas (native JAX PyTrees when JAX loaded)
# ---------------------------------------------------------------------------


class MHSAHyperparameters(NamedTuple):
    n_regions: int
    n_heads: int
    d_k: int
    d_v: int
    d_model: int
    lam: float = 0.40
    leak: float = 0.05
    tau: float = 0.0
    act: str = "relu"
    use_block_residual: bool = True
    use_ln: bool = False
    sigma_a: float = 0.0
    delta_rule: int = 1
    dt: float = 5.0
    v_c: float = 10.0
    steps_per_token: int = 10
    per_region_weights: bool = True
    norm_kq: bool = True


class CTMHSAParams(NamedTuple):
    W_Q: Any
    W_K: Any
    W_V: Any
    W_Y: Any
    C: Any
    A: Any
    ln_gamma: Any
    ln_beta: Any


class NetworkState(NamedTuple):
    M: Any
    history: Any
    step: Any
    y_prev: Any


class VisualSearchHyperparameters(NamedTuple):
    mhsa: MHSAHyperparameters
    patch_size: int = 24
    periph_grid: int = 8
    n_tasks: int = 6
    n_classes: int = 2
    fovea_channels: Tuple[int, int] = (16, 32)
    periph_channels: int = 32
    coupling_g: float = 0.7
    saccade_max_step: float = 1.35
    prior_anat_std: float = 0.25
    allow_new_pos_edges: bool = True
    prior_new_mean: float = -6.5
    prior_new_std: float = 0.5
    freeze_kv: bool = True
    use_topdown_gain: bool = False
    action_mode: str = "delta"
    use_periph_radial: bool = False
    freeze_conn: bool = False
    timescale_mode: str = "uniform"
    cue_mode: str = "persistent"
    bilateral_mode: bool = False
    symmetric_motor: bool = False
    atlas_mode: str = "cocomac76"
    ior_suppression: float = 0.0
    cortical_noise_std: float = 0.0


def _get_bilateral_anchors(hp: VisualSearchHyperparameters) -> Dict[str, int]:
    """Return R/L functional region indices for CoCoMac-76 or Schaefer-100."""
    if getattr(hp, "atlas_mode", "cocomac76") == "schaefer100":
        return {
            "r_v1": S100_R_V1, "l_v1": S100_L_V1,
            "r_pcip": S100_R_PCIP, "l_pcip": S100_L_PCIP,
            "r_pfc": S100_R_PFC, "l_pfc": S100_L_PFC,
            "r_fef": S100_R_FEF, "l_fef": S100_L_FEF,
            "r_tci": S100_R_TCI, "l_tci": S100_L_TCI,
            "r_cca": S100_R_CCA, "l_cca": S100_L_CCA,
        }
    return {
        "r_v1": IDX_R_V1, "l_v1": IDX_L_V1,
        "r_pcip": IDX_R_PCIP, "l_pcip": IDX_L_PCIP,
        "r_pfc": IDX_R_PFC, "l_pfc": IDX_L_PFC,
        "r_fef": IDX_R_FEF, "l_fef": IDX_L_FEF,
        "r_tci": IDX_R_TCI, "l_tci": IDX_L_TCI,
        "r_cca": IDX_R_CCA, "l_cca": IDX_L_CCA,
    }


class VisualSearchParams(NamedTuple):
    core: CTMHSAParams
    conn_mu: Any
    conn_logvar: Any
    fovea_conv1_w: Any
    fovea_conv1_b: Any
    fovea_conv2_w: Any
    fovea_conv2_b: Any
    fovea_out_w: Any
    fovea_out_b: Any
    fovea_ln_gamma: Any
    fovea_ln_beta: Any
    periph_conv_w: Any
    periph_conv_b: Any
    periph_out_w: Any
    periph_out_b: Any
    periph_ln_gamma: Any
    periph_ln_beta: Any
    pos_embed_w: Any
    pos_embed_b: Any
    task_embed: Any
    head_answer_w: Any
    head_answer_b: Any
    head_saccade_w: Any
    head_saccade_b: Any
    saccade_log_std: Any
    head_value_w: Any
    head_value_b: Any
    cue_fovea_w: Any = None
    cue_fovea_b: Any = None
    cue_periph_w: Any = None
    cue_periph_b: Any = None
    head_priority_w: Any = None
    head_priority_b: Any = None


def default_mhsa_hp(**overrides) -> MHSAHyperparameters:
    defaults = dict(
        n_regions=38,
        n_heads=2,
        d_k=32,
        d_v=32,
        d_model=64,
        lam=0.40,
        leak=0.05,
        tau=0.0,
        act="relu",
        use_block_residual=True,
        use_ln=False,
        sigma_a=0.0,
        delta_rule=1,
        dt=5.0,
        v_c=10.0,
        steps_per_token=10,
        per_region_weights=True,
        norm_kq=True,
    )
    defaults.update(overrides)
    return MHSAHyperparameters(**defaults)


def default_visual_search_hp(**overrides) -> VisualSearchHyperparameters:
    """Create default :class:`VisualSearchHyperparameters` with paper-core microcircuit."""
    mhsa_fields = set(MHSAHyperparameters._fields)
    mhsa_over = {k: v for k, v in overrides.items() if k in mhsa_fields}
    vs_over = {k: v for k, v in overrides.items() if k not in mhsa_fields}
    mhsa_hp = default_mhsa_hp(**mhsa_over)
    return VisualSearchHyperparameters(mhsa=mhsa_hp, **vs_over)


# ---------------------------------------------------------------------------
# Checkpoint persistence (handles legacy vbjax pickles without importing vbjax/jax)
# ---------------------------------------------------------------------------

_PICKLE_CLASS_MAP = {
    ("vbjax.ct_mhsa", "Hyperparameters"): MHSAHyperparameters,
    ("vbjax.ct_mhsa", "CTMHSAParams"): CTMHSAParams,
    ("vbjax.ct_mhsa", "NetworkState"): NetworkState,
    ("vbjax.app.visual_search.model", "VisualSearchHyperparameters"): VisualSearchHyperparameters,
    ("vbjax.app.visual_search.model", "VisualSearchParams"): VisualSearchParams,
    (__name__, "MHSAHyperparameters"): MHSAHyperparameters,
    (__name__, "CTMHSAParams"): CTMHSAParams,
    (__name__, "NetworkState"): NetworkState,
    (__name__, "VisualSearchHyperparameters"): VisualSearchHyperparameters,
    (__name__, "VisualSearchParams"): VisualSearchParams,
}

_BY_NAME_FALLBACK = {
    "Hyperparameters": MHSAHyperparameters,
    "MHSAHyperparameters": MHSAHyperparameters,
    "CTMHSAParams": CTMHSAParams,
    "NetworkState": NetworkState,
    "VisualSearchHyperparameters": VisualSearchHyperparameters,
    "VisualSearchParams": VisualSearchParams,
}


_SAFE_BUILTINS = frozenset(
    {
        "dict",
        "list",
        "tuple",
        "set",
        "frozenset",
        "slice",
        "int",
        "float",
        "bool",
        "str",
        "bytes",
        "bytearray",
        "complex",
    }
)
_SAFE_COLLECTIONS = frozenset({"OrderedDict", "defaultdict"})
_SAFE_NUMPY_ATTRS = frozenset({"ndarray", "dtype", "scalar", "_reconstruct", "_frombuffer"})


class _CompatUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        cls = _PICKLE_CLASS_MAP.get((module, name))
        if cls is not None:
            return cls
        if module.startswith("vbjax") and name in _BY_NAME_FALLBACK:
            return _BY_NAME_FALLBACK[name]
        if (
            (module == "builtins" and name in _SAFE_BUILTINS)
            or (module == "collections" and name in _SAFE_COLLECTIONS)
            or (module == "_codecs" and name == "encode")
            or (
                (module == "numpy" or module.startswith("numpy."))
                and (
                    name in _SAFE_NUMPY_ATTRS
                    or (module == "numpy.dtypes" and name.endswith("DType"))
                )
            )
            or module.startswith(("jax._src.array", "jaxlib"))
            or (
                module in ("tvb.simulator.active.vsearch.agent", "tvb.simulator.models.ct_mhsa")
                and name in _BY_NAME_FALLBACK
            )
            or (module == "copyreg" and name == "_reconstructor")
        ):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Disallowed global during checkpoint load: {module}.{name}")


def _upgrade_hp(raw_hp: Any) -> VisualSearchHyperparameters:
    if isinstance(raw_hp, VisualSearchHyperparameters):
        if tuple.__len__(raw_hp) < len(VisualSearchHyperparameters._fields):
            hp_dict = {
                f: tuple.__getitem__(raw_hp, i)
                for i, f in enumerate(
                    VisualSearchHyperparameters._fields[: tuple.__len__(raw_hp)]
                )
            }
        else:
            hp_dict = raw_hp._asdict()
        mhsa = hp_dict["mhsa"]
        if hasattr(mhsa, "_fields") and tuple.__len__(mhsa) < len(MHSAHyperparameters._fields):
            m_dict = {
                f: tuple.__getitem__(mhsa, i)
                for i, f in enumerate(MHSAHyperparameters._fields[: tuple.__len__(mhsa)])
            }
            hp_dict["mhsa"] = MHSAHyperparameters(**m_dict)
        if hp_dict is not raw_hp:
            return VisualSearchHyperparameters(**hp_dict)
        return raw_hp
    return raw_hp


def _upgrade_params(raw_params: VisualSearchParams, hp: VisualSearchHyperparameters) -> VisualSearchParams:
    D = int(hp.mhsa.d_model)
    c2 = int(hp.fovea_channels[1])
    hm = 2 if getattr(hp, "bilateral_mode", False) else 1
    repl = {}
    if raw_params.cue_fovea_w is None:
        repl["cue_fovea_w"] = np.zeros((D, c2), dtype=np.float32)
    if raw_params.cue_fovea_b is None:
        repl["cue_fovea_b"] = np.zeros((c2,), dtype=np.float32)
    if raw_params.cue_periph_w is None:
        repl["cue_periph_w"] = np.zeros((D, int(hp.periph_channels)), dtype=np.float32)
    if raw_params.cue_periph_b is None:
        repl["cue_periph_b"] = np.zeros((int(hp.periph_channels),), dtype=np.float32)
    if raw_params.head_priority_w is None:
        repl["head_priority_w"] = np.zeros((2 * hm * D, int(hp.periph_grid) ** 2), dtype=np.float32)
    if raw_params.head_priority_b is None:
        repl["head_priority_b"] = np.zeros((int(hp.periph_grid) ** 2,), dtype=np.float32)
    return raw_params._replace(**repl) if repl else raw_params


def _tree_to_numpy(obj: Any) -> Any:
    if isinstance(obj, CTMHSAParams):
        return CTMHSAParams(*(_tree_to_numpy(x) for x in obj))
    if isinstance(obj, VisualSearchParams):
        return VisualSearchParams(*(_tree_to_numpy(x) for x in obj))
    if isinstance(obj, NetworkState):
        return NetworkState(*(_tree_to_numpy(x) for x in obj))
    if isinstance(obj, tuple):
        return tuple(_tree_to_numpy(x) for x in obj)
    if isinstance(obj, list):
        return [_tree_to_numpy(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _tree_to_numpy(v) for k, v in obj.items()}
    if obj is None or isinstance(obj, (int, float, bool, str)):
        return obj
    if hasattr(obj, "__array__"):
        return np.asarray(obj)
    return obj


def save_checkpoint(
    path: str,
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    lags: Optional[Any],
    extra: Optional[Dict[str, Any]] = None,
    *,
    dtype: str = "float32",
) -> None:
    """Persist visual search parameters and hyperparameters to ``.pkl`` or pickle-free ``.npz``."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    hp_up = _upgrade_hp(hp)
    p_np = _tree_to_numpy(params)
    lags_np = np.asarray(lags, dtype=np.int32) if lags is not None else None

    if str(path).endswith(".npz"):
        if dtype not in ("float16", "float32"):
            raise ValueError(f"Unsupported checkpoint dtype {dtype!r}; expected 'float16' or 'float32'")
        np_dt = np.float16 if dtype == "float16" else np.float32
        arrays: Dict[str, np.ndarray] = {}
        none_fields: List[str] = []

        for f in VisualSearchParams._fields:
            val = getattr(p_np, f)
            if f == "core":
                for cf in CTMHSAParams._fields:
                    cval = getattr(val, cf)
                    if cval is None:
                        none_fields.append(f"core.{cf}")
                    else:
                        arrays[f"param__core.{cf}"] = np.asarray(cval, dtype=np_dt)
            elif val is None:
                none_fields.append(f)
            else:
                arrays[f"param__{f}"] = np.asarray(val, dtype=np_dt)

        if lags_np is not None:
            arrays["lags"] = lags_np

        hp_dict = hp_up._asdict()
        mhsa_dict = hp_dict.pop("mhsa")._asdict()
        hp_dict["fovea_channels"] = [int(x) for x in hp_dict["fovea_channels"]]

        def _json_default(obj: Any) -> Any:
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.floating, np.integer, np.bool_)):
                return obj.item()
            if isinstance(obj, tuple):
                return list(obj)
            raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

        meta = {
            "format": "tvb_vsearch_npz_v1",
            "dtype": dtype,
            "hp": hp_dict,
            "mhsa": mhsa_dict,
            "none_fields": none_fields,
            "has_lags": lags_np is not None,
            "extra": extra or {},
        }
        arrays["__meta_json__"] = np.array(json.dumps(meta, default=_json_default))
        tmp_path = f"{path}.{os.getpid()}.tmp.npz"
        try:
            with open(tmp_path, "wb") as f:
                np.savez_compressed(f, **arrays)
            os.replace(tmp_path, path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
        return

    payload = {
        "params": p_np,
        "hp": hp_up,
        "lags": lags_np,
        "extra": extra or {},
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def load_checkpoint(
    path: str,
    *,
    as_jax: bool = False,
) -> Tuple[VisualSearchParams, VisualSearchHyperparameters, Optional[Any], Dict[str, Any]]:
    """Load parameters, hyperparameters, causal lags, and metadata without importing JAX unless requested."""
    if str(path).endswith(".npz"):
        with np.load(path, allow_pickle=False) as zf:
            meta = json.loads(str(zf["__meta_json__"].item()))
            hp_d = dict(meta["hp"])
            hp_d["fovea_channels"] = tuple(int(x) for x in hp_d["fovea_channels"])
            mhsa_hp = MHSAHyperparameters(**meta["mhsa"])
            hp = _upgrade_hp(VisualSearchHyperparameters(mhsa=mhsa_hp, **hp_d))

            none_set = set(meta.get("none_fields", []))
            core_kwargs: Dict[str, Any] = {}
            for cf in CTMHSAParams._fields:
                key = f"core.{cf}"
                core_kwargs[cf] = None if key in none_set else np.asarray(zf[f"param__{key}"], dtype=np.float32)

            p_kwargs: Dict[str, Any] = {"core": CTMHSAParams(**core_kwargs)}
            for f in VisualSearchParams._fields:
                if f == "core":
                    continue
                p_kwargs[f] = None if f in none_set else np.asarray(zf[f"param__{f}"], dtype=np.float32)

            params = _upgrade_params(VisualSearchParams(**p_kwargs), hp)
            lags = np.asarray(zf["lags"], dtype=np.int32) if meta.get("has_lags") and "lags" in zf else None
            extra = dict(meta.get("extra", {}))
    else:
        with open(path, "rb") as f:
            payload = _CompatUnpickler(f).load()

        params = _tree_to_numpy(payload["params"])
        hp = _upgrade_hp(payload["hp"])
        params = _upgrade_params(params, hp)
        lags = np.asarray(payload["lags"]) if payload.get("lags") is not None else None
        extra = payload.get("extra", {})

    if as_jax:
        import jax

        params = jax.device_put(params)
        lags = jax.device_put(lags) if lags is not None else None

    return params, hp, lags, extra


# ---------------------------------------------------------------------------
# Connectome, causal lags, timescales, & monitors (pure NumPy / TVB)
# ---------------------------------------------------------------------------


def load_right_connectome(
    n_regions: int = 38,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load TVB's 76-region connectome, slice ``[:n_regions, :n_regions]``, and normalize by spectral radius."""
    global _CENTRES_76_CACHE
    conn = Connectivity.from_file("connectivity_76.zip")
    labels = [str(lbl) for lbl in conn.region_labels]
    centres = np.asarray(conn.centres, dtype=np.float32)
    _CENTRES_76_CACHE = (labels, centres)

    n = int(n_regions)
    w_raw = np.asarray(conn.weights, dtype=np.float64)[:n, :n]
    lengths_raw = np.asarray(conn.tract_lengths, dtype=np.float32)[:n, :n]
    rho = float(np.max(np.abs(np.linalg.eigvals(w_raw))))
    c_anat = (w_raw / (rho + 1e-8)).astype(np.float32)
    return c_anat, lengths_raw, labels[:n]


def make_causal_lags_np(
    lengths: np.ndarray, dt: float = 5.0, v_c: float = 10.0
) -> Tuple[np.ndarray, int]:
    """Compute causal integer tract lags ``max(1, floor(L / (v_c * dt)))`` and ring horizon."""
    raw = np.floor(np.asarray(lengths, dtype=np.float64) / (float(v_c) * float(dt))).astype(
        np.int32
    )
    lags = np.maximum(1, raw)
    max_lag = int(np.max(lags)) + 1
    return lags, max_lag


_SCHAEFER_TS_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}


def make_cortical_timescale_vectors_np(
    hp: VisualSearchHyperparameters,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Return per-region ``(u_vec, leak_vec)`` for hierarchical cortical timescales (or ``(None, None)``)."""
    mode = str(getattr(hp, "timescale_mode", "uniform"))
    if mode == "uniform":
        return None, None
    if mode != "hierarchical":
        raise ValueError(f"Unknown timescale_mode: {mode!r}")

    N = int(hp.mhsa.n_regions)
    if getattr(hp, "atlas_mode", "cocomac76") == "schaefer100":
        cached = _SCHAEFER_TS_CACHE.get(N)
        if cached is not None:
            return cached
        from tvb.simulator.active.vsearch.empirical_bridge import SCHAEFER100_17N_RAS

        labels = [str(r[0]) for r in SCHAEFER100_17N_RAS[:N]]
        h = np.full((len(labels),), 0.72, dtype=np.float32)
        for idx, lbl in enumerate(labels):
            if ("VisCent" in lbl) or ("VisPeri" in lbl) or ("SomMot" in lbl):
                h[idx] = 0.08
            elif ("DorsAttnA" in lbl) or ("SalVentAttnA" in lbl) or ("TempPar" in lbl):
                h[idx] = 0.68
            elif (
                ("DorsAttnB_FEF" in lbl)
                or ("Cont" in lbl)
                or ("Default" in lbl)
                or ("SalVentAttnB" in lbl)
                or ("Limbic" in lbl)
            ):
                h[idx] = 0.92
        u_vec = (0.50 - 0.18 * h).astype(np.float32)
        leak_vec = np.exp(np.log(0.22) * (1.0 - h) + np.log(0.012) * h).astype(np.float32)
        _SCHAEFER_TS_CACHE[N] = (u_vec, leak_vec)
        return u_vec, leak_vec

    if _CENTRES_76_CACHE is None:
        load_right_connectome(76)
    _, centres = _CENTRES_76_CACHE
    xs = centres[:N, 0].astype(np.float64)
    h = np.clip((xs - xs.min()) / (xs.max() - xs.min() + 1e-8), 0.0, 1.0)

    early_sensory = (0, 1, 28, IDX_R_V1, IDX_R_V2, 38, 39, 66, IDX_L_V1, IDX_L_V2)
    assoc_pt = (13, IDX_R_PCIP, IDX_R_PCS, 30, IDX_R_TCI, 34, 51, IDX_L_PCIP, IDX_L_PCS, 68, IDX_L_TCI, 72)
    exec_wm = (
        IDX_R_CCA, IDX_R_FEF, 9, 17, IDX_R_PFC, 19, 20, 21, 22, 23,
        IDX_L_CCA, IDX_L_FEF, 47, 55, IDX_L_PFC, 57, 58, 59, 60, 61,
    )
    for idx in early_sensory:
        if idx < N:
            h[idx] = min(h[idx], 0.10)
    for idx in assoc_pt:
        if idx < N:
            h[idx] = max(h[idx], 0.70)
    for idx in exec_wm:
        if idx < N:
            h[idx] = max(h[idx], 0.92)

    u_vec = (0.50 - 0.18 * h).astype(np.float32)
    leak_vec = np.exp(np.log(0.22) * (1.0 - h) + np.log(0.012) * h).astype(np.float32)
    return u_vec, leak_vec


def build_variational_connectivity(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    tract_lengths_override: Optional[np.ndarray] = None,
) -> VariationalConnectivity:
    """Build a configured TVB :class:`VariationalConnectivity` from ``params`` and ``hp``."""
    N = int(params.core.C.shape[0])
    atlas_mode = getattr(hp, "atlas_mode", "cocomac76")
    if atlas_mode == "schaefer100":
        from tvb.simulator.active.vsearch.empirical_bridge import SCHAEFER100_17N_RAS
        from tvb.simulator.active.vsearch.schaefer100 import load_schaefer100_connectome_np

        if tract_lengths_override is None:
            _, lengths, _, _ = load_schaefer100_connectome_np()
            lengths = lengths[:N, :N]
        else:
            lengths = np.asarray(tract_lengths_override, dtype=np.float32)[:N, :N]
        names = [str(r[0]) for r in SCHAEFER100_17N_RAS[:N]]
        ras = np.asarray([r[1] for r in SCHAEFER100_17N_RAS[:N]], dtype=np.float64)
        norms = np.linalg.norm(ras, axis=-1, keepdims=True)
        centres = ras
        orientations = ras / np.maximum(norms, 1e-8)
        cortical = np.ones((N,), dtype=bool)
    else:
        _, lengths, names = load_right_connectome(N)
        conn = Connectivity.from_file("connectivity_76.zip")
        centres = np.asarray(conn.centres[:N], dtype=np.float64)
        orientations = (
            np.asarray(conn.orientations[:N], dtype=np.float64)
            if getattr(conn, "orientations", None) is not None and conn.orientations.size > 0
            else np.empty((0, 3))
        )
        cortical = (
            np.asarray(conn.cortical[:N], dtype=bool)
            if getattr(conn, "cortical", None) is not None and conn.cortical.size > 0
            else np.ones((N,), dtype=bool)
        )

    if tract_lengths_override is not None:
        lengths = np.asarray(tract_lengths_override, dtype=np.float64)[:N, :N]

    vc = VariationalConnectivity(
        weights=np.asarray(params.core.C, dtype=np.float64),
        tract_lengths=lengths.astype(np.float64),
        speed=np.array([float(hp.mhsa.v_c)]),
        region_labels=np.asarray(names),
        centres=centres,
        orientations=orientations,
        cortical=cortical,
        conn_mu=np.asarray(params.conn_mu, dtype=np.float32),
        conn_logvar=np.asarray(params.conn_logvar, dtype=np.float32),
        coupling_g=float(hp.coupling_g),
        allow_new_pos_edges=bool(hp.allow_new_pos_edges),
        prior_anat_std=float(hp.prior_anat_std),
        prior_new_mean=float(hp.prior_new_mean),
        prior_new_std=float(hp.prior_new_std),
        causal_lags=True,
    )
    vc.configure()
    vc.set_idelays(float(hp.mhsa.dt))
    return vc


def make_rh_eeg_monitor(
    n_regions: int = 38,
    period: float = 5.0,
    voi_index: int = 0,
    gain_override: Optional[np.ndarray] = None,
) -> monitors.EEG:
    """Create a TVB ``EEG`` projection monitor sliced/pooled onto ``n_regions`` cortical ROIs."""
    eeg_full = monitors.EEG.from_file(period=float(period), variables_of_interest=np.array([int(voi_index)]))
    eeg_full.sensors.configure()
    n_sens = int(eeg_full.sensors.number_of_sensors)

    if gain_override is not None:
        gain = np.asarray(gain_override, dtype=np.float64)
        if gain.ndim != 2 or gain.shape[1] != int(n_regions):
            raise ValueError(
                f"gain_override must have shape (n_sensors, {int(n_regions)}), got {gain.shape}"
            )
        valid_rows = np.isfinite(gain).all(axis=1)
        gain = np.where(np.isfinite(gain), gain, 0.0)
    elif int(n_regions) == 100:
        from tvb.simulator.active.vsearch.forward_monitors import build_schaefer100_eeg_leadfield

        locs = np.asarray(eeg_full.sensors.locations, dtype=np.float32)
        xyz_mm = locs * np.float32(85.0) if np.max(np.abs(locs)) < 10.0 else locs
        lf = build_schaefer100_eeg_leadfield(xyz_mm, common_avg_ref=True)
        gain = np.asarray(lf["gain"], dtype=np.float64)
        valid_rows = np.isfinite(gain).all(axis=1)
        gain = np.where(np.isfinite(gain), gain, 0.0)
    else:
        rm = np.asarray(eeg_full.region_mapping.array_data, dtype=np.int32)
        lf_full = np.asarray(eeg_full.projection.projection_data, dtype=np.float64)
        gain = np.zeros((lf_full.shape[0], int(n_regions)), dtype=np.float64)
        for roi in range(int(n_regions)):
            gain[:, roi] = lf_full[:, rm == roi].sum(axis=1)
        valid_rows = np.isfinite(gain).all(axis=1)
        gain = np.where(np.isfinite(gain), gain, 0.0)

    n_sens_eff = int(gain.shape[0])
    if n_sens_eff < 1:
        raise ValueError(f"Unsupported EEG sensor count {n_sens_eff}; expected >= 1")
    sensors_obj = eeg_full.sensors
    if n_sens_eff != n_sens:
        from tvb.datatypes.sensors import SensorsEEG

        sensors_obj = SensorsEEG()
        sensors_obj.labels = np.array([f"CH{i:03d}" for i in range(n_sens_eff)], dtype=np.str_)
        theta = np.linspace(0.0, 2.0 * np.pi, n_sens_eff, endpoint=False)
        phi = np.linspace(0.15 * np.pi, 0.85 * np.pi, n_sens_eff)
        sensors_obj.locations = np.stack(
            [np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=-1
        ).astype(np.float64)
        sensors_obj.usable = valid_rows
        sensors_obj.configure()
    else:
        sensors_obj.usable = valid_rows

    eeg = monitors.EEG(
        sensors=sensors_obj,
        projection=ProjectionSurfaceEEG(projection_data=gain),
        region_mapping=RegionMapping(array_data=np.arange(int(n_regions), dtype=np.int32)),
        period=float(period),
        variables_of_interest=np.array([int(voi_index)]),
        reference="average",
    )
    eeg._gain = gain
    eeg._gain_configuration_done = True
    n_valid = max(1, int(np.sum(valid_rows)))
    ref = np.zeros((n_sens_eff,), dtype=np.float64)
    ref[valid_rows] = 1.0 / float(n_valid)
    eeg._ref_vec = ref
    eeg._ref_vec_mask = valid_rows
    return eeg


# ---------------------------------------------------------------------------
# Pure-NumPy Retina, Connectome Sampler, & Cortical Readouts
# ---------------------------------------------------------------------------


def _layer_norm_np(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + np.float32(eps)) + beta


def _conv2d_same_3x3_np(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """NHWC 3x3 SAME stride-1 convolution matching XLA/JAX ``conv_general_dilated``."""
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant")
    # sliding_window_view shape: (B, H, W, 1, 3, 3, C_in) -> squeeze axis 3? Better use direct (3,3) on H,W:
    win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))
    # win shape is (B, H, W, C_in, 3, 3) -> contract (c, kh, kw) with w (kh, kw, c, o)
    out = np.einsum("bhwcij,ijco->bhwo", win, w, dtype=np.float32)
    return out + b


def extract_patches_np(
    images: np.ndarray, positions: np.ndarray, patch_size: int = 24
) -> np.ndarray:
    """Extract ``(B, P, P, C)`` foveal crops centered at normalized ``positions`` in ``[-1, 1]``."""
    imgs = np.asarray(images, dtype=np.float32)
    pos = np.asarray(positions, dtype=np.float32)
    B, H, W, C = imgs.shape
    coords = (pos + np.float32(1.0)) / np.float32(2.0) * np.array([W, H], dtype=np.float32)
    sx = np.clip(np.floor(coords[:, 0] - patch_size // 2).astype(np.int32), 0, W - patch_size)
    sy = np.clip(np.floor(coords[:, 1] - patch_size // 2).astype(np.int32), 0, H - patch_size)
    out = np.empty((B, patch_size, patch_size, C), dtype=np.float32)
    for b in range(B):
        out[b] = imgs[b, sy[b] : sy[b] + patch_size, sx[b] : sx[b] + patch_size, :]
    return out


def spatial_softmax_np(features: np.ndarray) -> np.ndarray:
    B, H, W, C = features.shape
    y_grid, x_grid = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    y_grid = (y_grid / (H - 1 + 1e-6) * 2.0 - 1.0).astype(np.float32)
    x_grid = (x_grid / (W - 1 + 1e-6) * 2.0 - 1.0).astype(np.float32)
    flat = features.reshape(B, H * W, C)
    flat_m = flat - np.max(flat, axis=1, keepdims=True)
    exp_f = np.exp(flat_m)
    probs = exp_f / np.sum(exp_f, axis=1, keepdims=True)
    ex = np.sum(probs * x_grid.reshape(1, -1, 1), axis=1)
    ey = np.sum(probs * y_grid.reshape(1, -1, 1), axis=1)
    return np.concatenate([ex, ey], axis=-1).astype(np.float32)


def fovea_forward_np(
    params: VisualSearchParams,
    patches: np.ndarray,
    task_feat: Optional[np.ndarray] = None,
    use_topdown_gain: bool = False,
) -> np.ndarray:
    patches = np.asarray(patches, dtype=np.float32)
    presence = np.clip(np.mean(patches, axis=(1, 2, 3)) * np.float32(20.0), 0.0, 1.0)[:, None]
    x = np.maximum(
        _conv2d_same_3x3_np(
            patches,
            np.asarray(params.fovea_conv1_w, dtype=np.float32),
            np.asarray(params.fovea_conv1_b, dtype=np.float32),
        ),
        np.float32(0.0),
    )
    B, H, W, C1 = x.shape
    x = x.reshape(B, H // 2, 2, W // 2, 2, C1).max(axis=(2, 4))
    x = np.maximum(
        _conv2d_same_3x3_np(
            x,
            np.asarray(params.fovea_conv2_w, dtype=np.float32),
            np.asarray(params.fovea_conv2_b, dtype=np.float32),
        ),
        np.float32(0.0),
    )
    if use_topdown_gain and task_feat is not None:
        gain = np.float32(1.0) + np.tanh(
            task_feat @ np.asarray(params.cue_fovea_w, dtype=np.float32)
            + np.asarray(params.cue_fovea_b, dtype=np.float32)
        )
        x = x * gain[:, None, None, :]

    coords = spatial_softmax_np(x)
    chan_max = np.max(x, axis=(1, 2))
    chan_mean = np.mean(x, axis=(1, 2))
    feat = np.concatenate([coords, chan_max, chan_mean], axis=-1)
    out = feat @ np.asarray(params.fovea_out_w, dtype=np.float32) + np.asarray(
        params.fovea_out_b, dtype=np.float32
    )
    out = _layer_norm_np(
        out,
        np.asarray(params.fovea_ln_gamma, dtype=np.float32),
        np.asarray(params.fovea_ln_beta, dtype=np.float32),
    )
    return (presence * np.tanh(out)).astype(np.float32)


def periph_forward_np(
    params: VisualSearchParams,
    images: np.ndarray,
    pos: np.ndarray,
    periph_grid: int = 8,
    visited_mask: Optional[np.ndarray] = None,
    task_feat: Optional[np.ndarray] = None,
    use_topdown_gain: bool = False,
    use_periph_radial: bool = False,
    hemifield_filter: Optional[str] = None,
    mirror_x: bool = False,
    ior_suppression: float = 0.0,
) -> np.ndarray:
    imgs = np.asarray(images, dtype=np.float32)
    pos_arr = np.asarray(pos, dtype=np.float32)
    B, H, W, C = imgs.shape
    cell_h = H // periph_grid
    cell_w = W // periph_grid
    tiles = imgs.reshape(B, periph_grid, cell_h, periph_grid, cell_w, C)
    periph_rgb = tiles.mean(axis=(2, 4))
    energy = np.sum(periph_rgb, axis=-1, keepdims=True)
    mask = np.clip(energy * np.float32(4.0), 0.0, 1.0)
    rgb_unit = periph_rgb / (energy + np.float32(1e-5))

    coords_1d = (
        (np.arange(periph_grid, dtype=np.float32) * cell_w + cell_w * 0.5 + 0.5) / np.float32(W)
    ) * np.float32(2.0) - np.float32(1.0)
    gy, gx = np.meshgrid(coords_1d, coords_1d, indexing="ij")
    if hemifield_filter == "left":
        mask = mask * (gx[None, :, :, None] < 0.0).astype(np.float32)
    elif hemifield_filter == "right":
        mask = mask * (gx[None, :, :, None] > 0.0).astype(np.float32)
    elif hemifield_filter is not None:
        raise ValueError(f"Unknown hemifield_filter: {hemifield_filter!r}")

    gx_b = np.broadcast_to(gx[None, :, :, None], (B, periph_grid, periph_grid, 1))
    gy_b = np.broadcast_to(gy[None, :, :, None], (B, periph_grid, periph_grid, 1))
    rel_x = (gx[None, :, :] - pos_arr[:, 0, None, None])[..., None]
    rel_y = (gy[None, :, :] - pos_arr[:, 1, None, None])[..., None]
    gx_feat = -gx_b if mirror_x else gx_b
    rel_x_feat = -rel_x if mirror_x else rel_x
    near_fovea = np.exp(-np.float32(12.0) * (rel_x ** 2 + rel_y ** 2))
    vis_arr = None if visited_mask is None else np.asarray(visited_mask, dtype=np.float32)
    ior_map = near_fovea if vis_arr is None else np.maximum(near_fovea, vis_arr)

    feats_list = [
        rgb_unit, energy, rel_x_feat, rel_y, ior_map,
        rgb_unit * rel_x_feat, rgb_unit * rel_y, gx_feat, gy_b,
    ]
    if use_periph_radial:
        m_px = np.sum(tiles, axis=-1)
        m_sum = np.sum(m_px, axis=(2, 4))
        m_safe = np.maximum(m_sum, np.float32(1.0))
        yy_c, xx_c = np.meshgrid(
            np.arange(cell_h, dtype=np.float32),
            np.arange(cell_w, dtype=np.float32),
            indexing="ij",
        )
        xx_c = xx_c[None, None, :, None, :]
        yy_c = yy_c[None, None, :, None, :]
        x_bar = np.sum(m_px * xx_c, axis=(2, 4)) / m_safe
        y_bar = np.sum(m_px * yy_c, axis=(2, 4)) / m_safe
        dx_c = xx_c - x_bar[:, :, None, :, None]
        dy_c = yy_c - y_bar[:, :, None, :, None]
        r2_c = dx_c * dx_c + dy_c * dy_c
        mu_r2 = (np.sum(m_px * r2_c, axis=(2, 4)) / m_safe / np.float32(40.0))[..., None] * mask
        mu_r4 = (np.sum(m_px * (r2_c * r2_c), axis=(2, 4)) / m_safe / np.float32(2000.0))[..., None] * mask
        feats_list.extend([mu_r2, mu_r4])

    periph_in = np.concatenate(feats_list, axis=-1)
    pc_w = np.asarray(params.periph_conv_w, dtype=np.float32)[0, 0]
    pc_b = np.asarray(params.periph_conv_b, dtype=np.float32)
    x = np.maximum(np.einsum("bhwc,co->bhwo", periph_in, pc_w) + pc_b, np.float32(0.0))
    if use_topdown_gain and task_feat is not None:
        gain = np.float32(1.0) + np.tanh(
            task_feat @ np.asarray(params.cue_periph_w, dtype=np.float32)
            + np.asarray(params.cue_periph_b, dtype=np.float32)
        )
        x = x * gain[:, None, None, :]
    x = x * mask
    if float(ior_suppression) > 0.0 and vis_arr is not None:
        ior_att = np.maximum(
            np.float32(1.0) - np.float32(ior_suppression) * np.clip(vis_arr, 0.0, 1.0),
            np.float32(0.0),
        )
        x = x * ior_att

    mean_occ = np.sum(x, axis=(1, 2)) / (np.sum(mask, axis=(1, 2)) + np.float32(1e-5))
    max_occ = np.max(x, axis=(1, 2))
    pooled = np.concatenate([mean_occ, max_occ], axis=-1)

    out = pooled @ np.asarray(params.periph_out_w, dtype=np.float32) + np.asarray(
        params.periph_out_b, dtype=np.float32
    )
    out = _layer_norm_np(
        out,
        np.asarray(params.periph_ln_gamma, dtype=np.float32),
        np.asarray(params.periph_ln_beta, dtype=np.float32),
    )
    presence = np.clip(np.sum(mask, axis=(1, 2)), 0.0, 1.0)
    return (presence * np.tanh(out)).astype(np.float32)


def compute_core_input_np(
    params: VisualSearchParams,
    images: np.ndarray,
    patches: np.ndarray,
    pos: np.ndarray,
    task_idx: np.ndarray,
    hp: VisualSearchHyperparameters,
    visited_mask: Optional[np.ndarray] = None,
    cue_scale: float = 1.0,
    lesion_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute cortical afferent drive ``(B, N, D)`` in pure NumPy."""
    pos_arr = np.asarray(pos, dtype=np.float32)
    t_idx = np.asarray(task_idx, dtype=np.int32)
    task_feat = np.asarray(params.task_embed, dtype=np.float32)[t_idx] * np.float32(cue_scale)
    pos_feat = np.float32(0.35) * np.tanh(
        pos_arr @ np.asarray(params.pos_embed_w, dtype=np.float32)
        + np.asarray(params.pos_embed_b, dtype=np.float32)
    )
    B = int(images.shape[0])
    N = int(params.core.C.shape[0])
    D = int(hp.mhsa.d_model)
    core_input = np.zeros((B, N, D), dtype=np.float32)
    use_radial = bool(getattr(hp, "use_periph_radial", False))
    ior_supp = float(getattr(hp, "ior_suppression", 0.0))
    anc = _get_bilateral_anchors(hp)

    if bool(getattr(hp, "bilateral_mode", False)):
        sym_motor = bool(getattr(hp, "symmetric_motor", False))
        vis_fov_r = fovea_forward_np(
            params, patches, task_feat=task_feat, use_topdown_gain=bool(hp.use_topdown_gain)
        )
        vis_fov_l = (
            fovea_forward_np(
                params,
                patches[:, :, ::-1, :],
                task_feat=task_feat,
                use_topdown_gain=bool(hp.use_topdown_gain),
            )
            if sym_motor
            else vis_fov_r
        )
        vis_pr = periph_forward_np(
            params, images, pos_arr, periph_grid=hp.periph_grid,
            visited_mask=visited_mask, task_feat=task_feat,
            use_topdown_gain=bool(hp.use_topdown_gain),
            use_periph_radial=use_radial, hemifield_filter="left",
            mirror_x=False, ior_suppression=ior_supp,
        )
        vis_pl = periph_forward_np(
            params, images, pos_arr, periph_grid=hp.periph_grid,
            visited_mask=visited_mask, task_feat=task_feat,
            use_topdown_gain=bool(hp.use_topdown_gain),
            use_periph_radial=use_radial, hemifield_filter="right",
            mirror_x=sym_motor, ior_suppression=ior_supp,
        )
        w_fr = (1.0 / (1.0 + np.exp(pos_arr[:, 0] / np.float32(0.15))))[:, None].astype(np.float32)
        w_fl = (1.0 / (1.0 + np.exp(-pos_arr[:, 0] / np.float32(0.15))))[:, None].astype(np.float32)
        pos_l = (
            np.float32(0.35) * np.tanh(
                (pos_arr * np.array([-1.0, 1.0], dtype=np.float32)) @ np.asarray(params.pos_embed_w, dtype=np.float32)
                + np.asarray(params.pos_embed_b, dtype=np.float32)
            )
            if sym_motor
            else pos_feat
        )
        core_input[:, anc["r_v1"], :] = w_fr * vis_fov_r + vis_pr
        core_input[:, anc["l_v1"], :] = w_fl * vis_fov_l + vis_pl
        core_input[:, anc["r_pcip"], :] = pos_feat
        core_input[:, anc["l_pcip"], :] = pos_l
        core_input[:, anc["r_pfc"], :] = task_feat
        core_input[:, anc["l_pfc"], :] = task_feat
    else:
        vis_fov = fovea_forward_np(
            params, patches, task_feat=task_feat, use_topdown_gain=bool(hp.use_topdown_gain)
        )
        vis_per = periph_forward_np(
            params, images, pos_arr, periph_grid=hp.periph_grid,
            visited_mask=visited_mask, task_feat=task_feat,
            use_topdown_gain=bool(hp.use_topdown_gain), use_periph_radial=use_radial,
            ior_suppression=ior_supp,
        )
        core_input[:, anc["r_v1"], :] = vis_fov + vis_per
        core_input[:, anc["r_pcip"], :] = pos_feat
        core_input[:, anc["r_pfc"], :] = task_feat

    if lesion_mask is not None:
        lm_arr = np.asarray(lesion_mask, dtype=np.float32)
        if lm_arr.ndim == 1:
            lm = lm_arr[None, :, None]
        elif lm_arr.ndim == 2:
            lm = lm_arr[:, :, None]
        else:
            lm = lm_arr
        core_input = core_input * lm
    return core_input


def _norm_vec_np(v: np.ndarray) -> np.ndarray:
    m = np.mean(v, axis=-1, keepdims=True)
    var = np.var(v, axis=-1, keepdims=True)
    return (v - m) / np.sqrt(var + np.float32(1e-5))


def compute_readouts_np(
    params: VisualSearchParams, final_y: np.ndarray, hp: VisualSearchHyperparameters
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(logits, saccade_out, value)`` from final cortical activations ``(B, N, D)``."""
    y = np.asarray(final_y, dtype=np.float32)
    bilateral = bool(getattr(hp, "bilateral_mode", False))
    anc = _get_bilateral_anchors(hp)
    if bilateral:
        fef = np.concatenate([_norm_vec_np(y[:, anc["r_fef"], :]), _norm_vec_np(y[:, anc["l_fef"], :])], axis=-1)
        pcip = np.concatenate([_norm_vec_np(y[:, anc["r_pcip"], :]), _norm_vec_np(y[:, anc["l_pcip"], :])], axis=-1)
        tci = np.concatenate([_norm_vec_np(y[:, anc["r_tci"], :]), _norm_vec_np(y[:, anc["l_tci"], :])], axis=-1)
        pfc = np.concatenate([_norm_vec_np(y[:, anc["r_pfc"], :]), _norm_vec_np(y[:, anc["l_pfc"], :])], axis=-1)
        cca = np.concatenate([_norm_vec_np(y[:, anc["r_cca"], :]), _norm_vec_np(y[:, anc["l_cca"], :])], axis=-1)
    else:
        fef = _norm_vec_np(y[:, anc["r_fef"], :])
        pcip = _norm_vec_np(y[:, anc["r_pcip"], :])
        tci = _norm_vec_np(y[:, anc["r_tci"], :])
        pfc = _norm_vec_np(y[:, anc["r_pfc"], :])
        cca = _norm_vec_np(y[:, anc["r_cca"], :])

    raw_sac = (
        fef @ np.asarray(params.head_saccade_w, dtype=np.float32)
        + np.asarray(params.head_saccade_b, dtype=np.float32)
    )
    if bilateral and bool(getattr(hp, "symmetric_motor", False)) and hp.action_mode in ("delta", "tanh_abs"):
        e_r = np.sqrt(np.mean(y[:, anc["r_fef"], :] ** 2, axis=-1, keepdims=True) + np.float32(1e-8))
        e_l = np.sqrt(np.mean(y[:, anc["l_fef"], :] ** 2, axis=-1, keepdims=True) + np.float32(1e-8))
        push_pull = np.float32(0.35) * (e_l - e_r)
        raw_sac = raw_sac + np.concatenate([push_pull, np.zeros_like(push_pull)], axis=-1)

    if hp.action_mode == "delta":
        saccade_out = np.float32(hp.saccade_max_step) * np.tanh(raw_sac)
    elif hp.action_mode == "tanh_abs":
        saccade_out = np.clip(raw_sac, -3.0, 3.0)
    elif hp.action_mode == "grid64":
        pri_in = np.concatenate([fef, pcip], axis=-1)
        saccade_out = (
            pri_in @ np.asarray(params.head_priority_w, dtype=np.float32)
            + np.asarray(params.head_priority_b, dtype=np.float32)
        )
    else:
        raise ValueError(f"Unknown action_mode: {hp.action_mode!r}")

    ans_in = np.concatenate([tci, pfc], axis=-1)
    logits = (
        ans_in @ np.asarray(params.head_answer_w, dtype=np.float32)
        + np.asarray(params.head_answer_b, dtype=np.float32)
    )
    value = (
        cca @ np.asarray(params.head_value_w, dtype=np.float32)
        + np.asarray(params.head_value_b, dtype=np.float32)
    ).squeeze(-1)
    return logits, saccade_out, value


def sample_connectome_np(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    rng: Optional[np.random.RandomState] = None,
    batch_size: int = 1,
    deterministic: bool = False,
    prior_new_mean_override: Optional[float] = None,
    new_edge_scale_override: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """Sample positive per-episode connectomes ``(B, N, N)`` in pure NumPy."""
    c_anat = np.asarray(params.core.C, dtype=np.float32)
    N = int(c_anat.shape[0])
    B = int(batch_size)
    if bool(getattr(hp, "freeze_conn", False)):
        c_batch = np.float32(hp.coupling_g) * np.broadcast_to(c_anat[None, :, :], (B, N, N))
        return np.ascontiguousarray(c_batch, dtype=np.float32), 0.0

    m_anat = (c_anat > 0).astype(np.float32)
    m_new = (
        (1.0 - np.eye(N, dtype=np.float32)) * (1.0 - m_anat)
        if hp.allow_new_pos_edges
        else np.zeros((N, N), dtype=np.float32)
    )
    scale_new = np.float32(1.0 if new_edge_scale_override is None else float(new_edge_scale_override))
    active_mask = m_anat + m_new * scale_new
    prior_mask = m_anat + m_new

    mu = np.asarray(params.conn_mu, dtype=np.float32)
    logvar = np.clip(np.asarray(params.conn_logvar, dtype=np.float32), -12.0, 2.0)
    var = np.exp(logvar)
    std = np.sqrt(var)

    prior_new_m = np.float32(hp.prior_new_mean if prior_new_mean_override is None else float(prior_new_mean_override))
    mu_0 = m_new * prior_new_m
    var_0 = (
        m_anat * np.float32(hp.prior_anat_std ** 2)
        + m_new * np.float32(hp.prior_new_std ** 2)
        + (1.0 - prior_mask) * np.float32(1.0)
    )
    kl_edge = 0.5 * ((var + (mu - mu_0) ** 2) / var_0 - 1.0 - logvar + np.log(var_0))
    kl_total = float(np.sum(kl_edge * active_mask))

    if deterministic or rng is None:
        z = np.broadcast_to(mu[None, :, :], (B, N, N))
    else:
        eps = rng.randn(B, N, N).astype(np.float32)
        z = mu[None, :, :] + std[None, :, :] * eps

    c_batch = np.float32(hp.coupling_g) * (
        c_anat[None, :, :] * np.exp(np.clip(z, -10.0, 4.0)) * m_anat[None, :, :]
        + scale_new * np.exp(np.clip(z, -12.0, 2.0)) * m_new[None, :, :]
    )
    return np.ascontiguousarray(c_batch, dtype=np.float32), kl_total


def summarize_connectome_posterior(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    region_names: Sequence[str],
    top_k: int = 10,
) -> Dict[str, Any]:
    """Summarize variational connectome modifications & posterior SNR in pure NumPy."""
    c_anat = np.asarray(params.core.C, dtype=np.float64)
    mu = np.asarray(params.conn_mu, dtype=np.float64)
    logvar = np.clip(np.asarray(params.conn_logvar, dtype=np.float64), -12.0, 2.0)
    std = np.exp(0.5 * logvar)
    N = int(c_anat.shape[0])

    m_anat = c_anat > 0
    m_new = (~np.eye(N, dtype=bool)) & (~m_anat)

    anat_rows = []
    for i in range(N):
        for j in range(N):
            if m_anat[i, j]:
                snr = abs(mu[i, j]) / (std[i, j] + 1e-8)
                med_mult = float(np.exp(mu[i, j]))
                lo_mult = float(np.exp(mu[i, j] - 1.96 * std[i, j]))
                hi_mult = float(np.exp(mu[i, j] + 1.96 * std[i, j]))
                anat_rows.append(
                    {
                        "src": str(region_names[j]),
                        "dst": str(region_names[i]),
                        "c_anat": float(c_anat[i, j]),
                        "mu": float(mu[i, j]),
                        "std": float(std[i, j]),
                        "snr": float(snr),
                        "med_mult": med_mult,
                        "ci95_mult": (lo_mult, hi_mult),
                        "med_eff": float(hp.coupling_g * c_anat[i, j] * med_mult),
                    }
                )
    anat_rows.sort(key=lambda r: r["snr"], reverse=True)

    new_rows = []
    if hp.allow_new_pos_edges:
        for i in range(N):
            for j in range(N):
                if m_new[i, j]:
                    snr = abs(mu[i, j] - hp.prior_new_mean) / (std[i, j] + 1e-8)
                    med_w = float(hp.coupling_g * np.exp(mu[i, j]))
                    lo_w = float(hp.coupling_g * np.exp(mu[i, j] - 1.96 * std[i, j]))
                    hi_w = float(hp.coupling_g * np.exp(mu[i, j] + 1.96 * std[i, j]))
                    new_rows.append(
                        {
                            "src": str(region_names[j]),
                            "dst": str(region_names[i]),
                            "mu": float(mu[i, j]),
                            "std": float(std[i, j]),
                            "snr": float(snr),
                            "med_weight": med_w,
                            "ci95_weight": (lo_w, hi_w),
                        }
                    )
        new_rows.sort(key=lambda r: r["snr"], reverse=True)

    return {
        "top_modified_anatomical": anat_rows[:top_k],
        "top_new_positive_edges": new_rows[:top_k],
        "mean_anat_snr": float(np.mean([r["snr"] for r in anat_rows])) if anat_rows else 0.0,
        "max_anat_snr": float(anat_rows[0]["snr"]) if anat_rows else 0.0,
        "mean_new_snr": float(np.mean([r["snr"] for r in new_rows])) if new_rows else 0.0,
        "max_new_snr": float(new_rows[0]["snr"]) if new_rows else 0.0,
    }


# ---------------------------------------------------------------------------
# Persistent Closed-Loop TVB C++ IR Session
# ---------------------------------------------------------------------------


class VisualSearchCppSession:
    """Closed-loop active visual search inference engine backed by TVB ``cpp`` C++ IR.

    Builds a TVB :class:`CorticoThalamicMHSA` neural mass, :class:`VariationalConnectivity`,
    :class:`IntraProjection` with causal tract lags, and :class:`~tvb.simulator.mosaic.Simulator`
    (with optional simultaneous :class:`BalloonWindkessel` BOLD and :class:`EEG` monitors).
    """

    def __init__(
        self,
        params: VisualSearchParams,
        hp: VisualSearchHyperparameters,
        *,
        batch_size: int = 1,
        enable_bold: bool = False,
        bold_period: float = 50.0,
        enable_eeg: bool = False,
        eeg_period: float = 5.0,
        eeg_gain: Optional[np.ndarray] = None,
        w_eeg: Optional[np.ndarray] = None,
        w_bw: Optional[np.ndarray] = None,
        n_threads: int = 0,
        tract_lengths_override: Optional[np.ndarray] = None,
    ) -> None:
        self.params = _tree_to_numpy(params)
        self.hp = _upgrade_hp(hp)
        self.batch_size = max(1, int(batch_size))
        self.n_threads = int(n_threads)
        self.enable_bold = bool(enable_bold)
        self.enable_eeg = bool(enable_eeg)
        self.simulator = None

        N = int(self.params.core.C.shape[0])
        D = int(self.hp.mhsa.d_model)
        rng_ro = np.random.RandomState(2026)
        if w_eeg is None:
            w_eeg_arr = (rng_ro.randn(D) / np.sqrt(float(D))).astype(np.float32)
        else:
            w_eeg_arr = np.asarray(w_eeg, dtype=np.float32)
        if w_bw is None:
            w_bw_arr = (rng_ro.randn(D) * (0.15 / np.sqrt(float(D)))).astype(np.float32)
        else:
            w_bw_arr = np.asarray(w_bw, dtype=np.float32)

        self.model = CorticoThalamicMHSA.from_vbjax(
            self.params.core,
            self.hp.mhsa,
            tau_y=0.0,
            input_sat=3.0,
            bw_alpha=0.5,
            bw_beta=0.25,
            w_eeg=w_eeg_arr,
            w_bw=w_bw_arr,
            discrete_tau=True,
        )
        u_vec, leak_vec = make_cortical_timescale_vectors_np(self.hp)
        if u_vec is not None and leak_vec is not None:
            self.model.lam = u_vec.astype(np.float64)
            self.model.leak = leak_vec.astype(np.float64)
            self.model.configure()

        self.connectivity = build_variational_connectivity(
            self.params, self.hp, tract_lengths_override=tract_lengths_override
        )
        c_init, _ = sample_connectome_np(
            self.params, self.hp, None, batch_size=1, deterministic=True
        )
        c_init_dense = c_init[0]
        # Guarantee full active sparsity mask (preserving anatomical diagonal self-connections!)
        # so C++ IntraProjection updates every active edge across episodes without zeroing diagonals.
        m_anat = np.asarray(self.connectivity.weights) > 0
        if self.hp.allow_new_pos_edges or not bool(getattr(self.hp, "freeze_conn", False)):
            eye = np.eye(N, dtype=bool)
            active = (m_anat | (~eye)) if self.hp.allow_new_pos_edges else m_anat
            struct_w = np.where(active, np.where(c_init_dense != 0.0, c_init_dense, 1e-12), 0.0)
        else:
            struct_w = np.where(m_anat, c_init_dense, 0.0)

        lags_2d, _ = make_causal_lags_np(
            self.connectivity.tract_lengths, dt=float(self.hp.mhsa.dt), v_c=float(self.hp.mhsa.v_c)
        )
        idelays_2d = np.maximum(0, lags_2d - 1).astype(np.int_)
        w_csr = sp.csr_matrix(struct_w)
        w_rows, w_cols = w_csr.nonzero()
        lengths_csr = sp.csr_matrix(
            (np.asarray(self.connectivity.tract_lengths)[w_rows, w_cols], (w_rows, w_cols)),
            shape=(N, N),
        )

        self.projection = IntraProjection(
            weights=w_csr,
            lengths=lengths_csr,
            idelays=idelays_2d,
            cv=float(self.hp.mhsa.v_c),
            dt=float(self.hp.mhsa.dt),
            causal_lags=True,
            source_cvar=np.arange(D, dtype=np.int_),
            target_cvar=np.arange(D, dtype=np.int_),
        )

        self.subnet = Subnetwork(
            name="cortex",
            model=self.model,
            nnodes=N,
            node_indices=np.arange(N, dtype=np.int_),
            scheme=integrators.Identity(dt=float(self.hp.mhsa.dt)),
            projections=[self.projection],
        )
        self.network_set = NetworkSet(subnets=[self.subnet])

        mon_list = []
        self._eeg_mon_idx: Optional[int] = None
        self._bw_mon_idx: Optional[int] = None
        if self.enable_eeg:
            self._eeg_mon_idx = len(mon_list)
            mon_list.append(
                make_rh_eeg_monitor(
                    n_regions=N, period=float(eeg_period), voi_index=0, gain_override=eeg_gain
                )
            )
        if self.enable_bold:
            self._bw_mon_idx = len(mon_list)
            mon_list.append(
                monitors.BalloonWindkessel(
                    period=float(bold_period),
                    drive_baseline=0.0,
                    drive_scale=1.0,
                    variables_of_interest=np.array([1]),
                )
            )

        self.simulator = MosaicSimulator(
            nets=self.network_set,
            monitors=mon_list,
            backend="cpp",
        )
        self._has_lesion_mask = False
        self._last_lesion_mask: Optional[np.ndarray] = None
        self._max_lag = int(max(1, int(np.max(lags_2d)) + 1 if lags_2d.size > 0 else 1))
        self._lags_np = np.asarray(lags_2d, dtype=np.int32)
        self._y_hist: Optional[np.ndarray] = None
        self._step_idx: int = 0
        try:
            self.reset(batch_size=self.batch_size, deterministic=True)
        except Exception:
            self.close()
            raise

    def __enter__(self) -> "VisualSearchCppSession":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def reset(
        self,
        *,
        batch_size: Optional[int] = None,
        deterministic: bool = True,
        rng: Optional[np.random.RandomState] = None,
        c_batch: Optional[np.ndarray] = None,
        prior_new_mean_override: Optional[float] = None,
        new_edge_scale_override: Optional[float] = None,
    ) -> np.ndarray:
        """Reset neural/monitor state and load (possibly sampled) connectomes onto C++."""
        if getattr(self, "simulator", None) is None:
            raise RuntimeError("VisualSearchCppSession is closed")
        B = self.batch_size if batch_size is None else int(batch_size)
        self.batch_size = B
        if c_batch is None:
            c_arr, _ = sample_connectome_np(
                self.params,
                self.hp,
                rng,
                batch_size=B,
                deterministic=deterministic,
                prior_new_mean_override=prior_new_mean_override,
                new_edge_scale_override=new_edge_scale_override,
            )
        else:
            c_arr = np.ascontiguousarray(c_batch, dtype=np.float32)
        self.current_c_batch = c_arr
        self._has_lesion_mask = False
        self._last_lesion_mask = None
        N = int(self.params.core.C.shape[0])
        D = int(self.hp.mhsa.d_model)
        self._y_hist = np.zeros((self._max_lag, B, N, D), dtype=np.float32)
        self._y_prev = np.zeros((B, N, D), dtype=np.float32)
        self._step_idx = 0
        self.simulator.reset_session(
            batch_size=B,
            projection_weights=c_arr,
            n_threads=self.n_threads,
        )
        return c_arr

    def step_fixation(
        self,
        images: np.ndarray,
        pos: np.ndarray,
        task_idx: np.ndarray,
        *,
        visited_mask: Optional[np.ndarray] = None,
        cue_scale: float = 1.0,
        lesion_mask: Optional[np.ndarray] = None,
        full_surprise_trace: bool = False,
        return_traces: bool = False,
        noise_rng: Optional[np.random.RandomState] = None,
        cort_noise: Optional[np.ndarray] = None,
        drain_monitors: bool = True,
        steps_override: Optional[int] = None,
    ):
        """Execute one fixation (``steps_per_token`` C++ micro-steps) and return readouts + monitors."""
        if getattr(self, "simulator", None) is None:
            raise RuntimeError("VisualSearchCppSession is closed")
        patches = extract_patches_np(images, pos, int(self.hp.patch_size))
        core_input = compute_core_input_np(
            self.params,
            images,
            patches,
            pos,
            task_idx,
            self.hp,
            visited_mask=visited_mask,
            cue_scale=cue_scale,
            lesion_mask=lesion_mask,
        )  # (B, N, D)

        sess = self.simulator._cpp_session
        lm_3d = None
        if lesion_mask is not None:
            lm = np.asarray(lesion_mask, dtype=np.float32)
            if not (bool(np.all(np.isfinite(lm))) and bool(np.all((lm == 0.0) | (lm == 1.0)))):
                raise ValueError(
                    "VisualSearchCppSession.step_fixation only supports binary {0, 1} lesion_mask; "
                    "use CppVisualSearchTrainer.forward_segments or jax_agent_step for fractional attenuation"
                )
            if (
                not self._has_lesion_mask
                or self._last_lesion_mask is None
                or self._last_lesion_mask.shape != lm.shape
                or not np.array_equal(self._last_lesion_mask, lm)
            ):
                sess.set_node_mask(lm, subnet_idx=0)
                self._last_lesion_mask = lm.copy()
                self._has_lesion_mask = True
            lm_3d = lm[None, :, None] if lm.ndim == 1 else lm[:, :, None]
        elif self._has_lesion_mask:
            sess.clear_node_mask(subnet_idx=0)
            self._has_lesion_mask = False
            self._last_lesion_mask = None

        K = int(self.hp.mhsa.steps_per_token if steps_override is None else steps_override)
        D = int(self.hp.mhsa.d_model)
        y_s = self.model.y_slice
        s_s = self.model.s_slice

        noise_std = float(getattr(self.hp, "cortical_noise_std", 0.0))
        use_step_noise = (cort_noise is not None) or (noise_std > 0.0 and noise_rng is not None)
        if cort_noise is not None:
            noise_seq = np.asarray(cort_noise, dtype=np.float32)
        elif use_step_noise:
            noise_seq = (
                noise_std * noise_rng.randn(core_input.shape[0], K, core_input.shape[1], D)
            ).astype(np.float32)
        else:
            noise_seq = None

        eeg_chunks: List[Tuple[np.ndarray, np.ndarray]] = []
        bw_chunks: List[Tuple[np.ndarray, np.ndarray]] = []
        x_list: List[np.ndarray] = []
        y_list: List[np.ndarray] = []

        if full_surprise_trace or return_traces or use_step_noise:
            surp_list = []
            final_y = None
            if return_traces and self._y_prev is None:
                self._y_hist = np.zeros(
                    (self._max_lag, core_input.shape[0], core_input.shape[1], D), dtype=np.float32
                )
                self._y_prev = np.zeros_like(core_input)
            for k_step in range(K):
                step_core = core_input if noise_seq is None else (core_input + noise_seq[:, k_step, :, :])
                if return_traces:
                    idx_slot = (self._step_idx - 1) % self._max_lag
                    self._y_hist[idx_slot] = self._y_prev
                    B_cur, N_cur, _ = core_input.shape
                    coupled = np.zeros_like(core_input)
                    for i in range(N_cur):
                        for j in range(N_cur):
                            lag = int(self._lags_np[i, j])
                            h_idx = (self._step_idx - lag) % self._max_lag
                            coupled[:, i, :] += self.current_c_batch[:, i, j][:, None] * self._y_hist[h_idx, :, j, :]
                    x_k = np.float32(3.0) * np.tanh((coupled + step_core) / np.float32(3.0))
                    if lm_3d is not None:
                        x_k = x_k * lm_3d
                    x_list.append(x_k.astype(np.float32))

                step_drive = np.transpose(step_core, (0, 2, 1))[:, :, :, None]
                if self.batch_size == 1 and not sess.is_batched:
                    step_drive = step_drive[0]
                send_drive = step_drive if (use_step_noise or k_step == 0) else None
                res = sess.step(
                    1,
                    drive=send_drive,
                    drain_monitors=drain_monitors,
                    slice_svars=s_s,
                )
                if drain_monitors:
                    if self._eeg_mon_idx is not None and len(res.monitors) > self._eeg_mon_idx:
                        eeg_chunks.append(res.monitors[self._eeg_mon_idx])
                    if self._bw_mon_idx is not None and len(res.monitors) > self._bw_mon_idx:
                        bw_chunks.append(res.monitors[self._bw_mon_idx])
                s_k = np.asarray(res.state, dtype=np.float32)
                if s_k.ndim == 3:
                    s_k = s_k[None, ...]
                surp_list.append(np.transpose(s_k[:, :, :, 0], (0, 2, 1)))
                if return_traces or k_step == K - 1:
                    y_arr = sess.get_state(slice_svars=y_s)
                    if y_arr.ndim == 3:
                        y_arr = y_arr[None, ...]
                    y_k = np.transpose(y_arr[:, :, :, 0], (0, 2, 1))
                    if return_traces:
                        y_list.append(y_k.astype(np.float32))
                    if k_step == K - 1 or return_traces:
                        self._y_prev = y_k
                    if k_step == K - 1:
                        final_y = y_k
                self._step_idx += 1
            if self._y_hist is not None and self._y_prev is not None and not return_traces:
                idx_slot = (self._step_idx - 1) % self._max_lag
                self._y_hist[idx_slot] = self._y_prev
            surprise_trace = np.stack(surp_list, axis=1)  # (B, K, N_roi, H)
        else:
            drive = np.transpose(core_input, (0, 2, 1))[:, :, :, None]
            if self.batch_size == 1 and not sess.is_batched:
                drive = drive[0]
            res = self.simulator.step(
                K,
                drive=drive,
                drain_monitors=drain_monitors,
                slice_svars=(0, int(self.model.nvar)),
            )
            if drain_monitors:
                if self._eeg_mon_idx is not None and len(res.monitors) > self._eeg_mon_idx:
                    eeg_chunks.append(res.monitors[self._eeg_mon_idx])
                if self._bw_mon_idx is not None and len(res.monitors) > self._bw_mon_idx:
                    bw_chunks.append(res.monitors[self._bw_mon_idx])
            st = np.asarray(res.state, dtype=np.float32)
            if st.ndim == 3:
                st = st[None, ...]
            final_y = np.transpose(st[:, 0:D, :, 0], (0, 2, 1))
            s_last = np.transpose(st[:, s_s, :, 0], (0, 2, 1))
            surprise_trace = s_last[:, None, :, :]
            self._step_idx += K
            self._y_prev = final_y

        logits, saccade_out, value = compute_readouts_np(self.params, final_y, self.hp)
        mon_dict: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        if eeg_chunks:
            ts = np.concatenate([t for t, _ in eeg_chunks if t.size > 0]) if any(t.size > 0 for t, _ in eeg_chunks) else np.empty((0,), dtype=np.float64)
            ds_list = [d for t, d in eeg_chunks if t.size > 0]
            ds = np.concatenate(ds_list, axis=1 if ds_list and ds_list[0].ndim == 5 else 0) if ds_list else np.empty((0,), dtype=np.float32)
            mon_dict["eeg"] = (ts, ds)
        if bw_chunks:
            ts = np.concatenate([t for t, _ in bw_chunks if t.size > 0]) if any(t.size > 0 for t, _ in bw_chunks) else np.empty((0,), dtype=np.float64)
            ds_list = [d for t, d in bw_chunks if t.size > 0]
            ds = np.concatenate(ds_list, axis=1 if ds_list and ds_list[0].ndim == 5 else 0) if ds_list else np.empty((0,), dtype=np.float32)
            mon_dict["bold"] = (ts, ds)
        if return_traces:
            x_trace = np.stack(x_list, axis=1)
            y_trace = np.stack(y_list, axis=1)
            return (logits, saccade_out, value, surprise_trace), mon_dict, (x_trace, y_trace)
        return (logits, saccade_out, value, surprise_trace), mon_dict

    def close(self) -> None:
        sim = getattr(self, "simulator", None)
        if sim is not None:
            sim.close_session()
            self.simulator = None


# ---------------------------------------------------------------------------
# Lazy Lag-Bucketed Pure-JAX Forward / Init / Optimizer Path
# ---------------------------------------------------------------------------


def make_fresh_state(state_proto: NetworkState, batch_size: int) -> NetworkState:
    """Create a zeroed :class:`NetworkState` for ``batch_size`` episodes (NumPy or JAX)."""
    _, N, H, Dv, Dk = state_proto.M.shape
    D = state_proto.y_prev.shape[-1] if state_proto.y_prev is not None else Dk
    use_jax = type(state_proto.M).__module__.startswith("jax")
    mod = np
    if use_jax:
        import jax.numpy as jnp

        mod = jnp
    M = mod.zeros((batch_size, N, H, Dv, Dk), dtype=mod.float32)
    y_prev = mod.zeros((batch_size, N, D), dtype=mod.float32)
    history = None
    if state_proto.history is not None:
        L_max = int(state_proto.history.shape[0])
        history = mod.zeros((L_max, batch_size, N, D), dtype=mod.float32)
    return NetworkState(M=M, history=history, step=0, y_prev=y_prev)


def _precompute_lag_buckets(
    lags: Optional[Any],
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if lags is None:
        return None
    if type(lags).__module__.startswith("jax"):
        import jax

        if isinstance(lags, jax.core.Tracer):
            return None
    lags_np = np.asarray(lags, dtype=np.int32)
    uniq = np.unique(lags_np)
    masks = np.stack([(lags_np == u).astype(np.float32) for u in uniq], axis=0)
    return uniq, masks


def jax_mhsa_step(
    params: CTMHSAParams,
    state: NetworkState,
    x: Any,
    hp: MHSAHyperparameters,
    *,
    u_override: Optional[Any] = None,
    leak_override: Optional[Any] = None,
):
    """Pure-JAX CT-MHSA single micro-step matching C++ ``dfun_ct_mhsa``."""
    import jax
    import jax.numpy as jnp

    B, N, D = x.shape
    H, Dk, Dv = hp.n_heads, hp.d_k, hp.d_v

    if hp.per_region_weights:
        q = jnp.einsum("bnd,nhdk->bnhk", x, params.W_Q)
        k = jnp.einsum("bnd,nhdk->bnhk", x, params.W_K)
        v = jnp.einsum("bnd,nhdv->bnhv", x, params.W_V)
    else:
        q = jnp.einsum("bnd,hdk->bnhk", x, params.W_Q)
        k = jnp.einsum("bnd,hdk->bnhk", x, params.W_K)
        v = jnp.einsum("bnd,hdv->bnhv", x, params.W_V)

    if hp.act == "relu":
        k = jax.nn.relu(k)
        q = jax.nn.relu(q)
    elif hp.act == "elup1":
        k = jnp.where(k >= 0, k + 1.0, jnp.exp(k))
        q = jnp.where(q >= 0, q + 1.0, jnp.exp(q))
    elif hp.act == "tanh":
        k = jnp.tanh(k)
        q = jnp.tanh(q)

    if hp.norm_kq:
        k = k / (jnp.sqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-12) + 1e-3)
        q = q / (jnp.sqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-12) + 1e-3)

    u = hp.lam if u_override is None else u_override[None, :, None, None, None]
    leak = hp.leak if leak_override is None else leak_override[None, :, None, None, None]

    M_old = state.M
    o_pred = jnp.einsum("bnhvk,bnhk->bnhv", M_old, k)
    v_err = (v - o_pred) if hp.delta_rule else v
    target = jnp.einsum("bnhv,bnhk->bnhvk", v_err, k)
    dM = u * (target - leak * M_old)
    M_new = M_old + dM
    surprise = jnp.sqrt(jnp.sum(dM * dM, axis=(-2, -1)) + 1e-12)

    Aq = jnp.einsum("hik,bnhk->bnhi", params.A, q)
    o = jnp.einsum("bnhvk,bnhk->bnhv", M_new, Aq)

    if hp.per_region_weights:
        y = jnp.einsum("bnhv,nhvd->bnd", o, params.W_Y)
    else:
        y = jnp.einsum("bnhv,hvd->bnd", o, params.W_Y)

    if hp.use_block_residual:
        y = y + x
    if hp.use_ln and params.ln_gamma is not None and params.ln_beta is not None:
        m = jnp.mean(y, axis=-1, keepdims=True)
        vr = jnp.var(y, axis=-1, keepdims=True)
        y = params.ln_gamma * (y - m) / jnp.sqrt(vr + 1e-5) + params.ln_beta

    return state._replace(M=M_new), y, surprise


def jax_network_coupling(
    y_t: Any,
    params: CTMHSAParams,
    external_input: Any,
    *,
    history: Optional[Any] = None,
    step: Any = 0,
    lags: Optional[Any] = None,
    lag_buckets: Optional[Tuple[Any, Any]] = None,
    c_override: Optional[Any] = None,
):
    """Lag-bucketed pure-JAX coupling avoiding ``(B, N, N, D)`` gather materialization."""
    import jax.numpy as jnp

    C = params.C if c_override is None else c_override
    if history is not None and (lag_buckets is not None or lags is not None):
        if lag_buckets is None:
            import jax

            if isinstance(lags, jax.core.Tracer):
                N = int(external_input.shape[1])
                L_max = history.shape[0]
                step_lags = jnp.maximum(jnp.asarray(lags, dtype=jnp.int32), 1)
                hist_idx = (step - step_lags) % L_max
                j_idx = jnp.arange(N, dtype=jnp.int32)[None, :]
                h_b = jnp.transpose(history, (1, 0, 2, 3))
                hist_lags = h_b[:, hist_idx, j_idx, :]
                if C.ndim == 3:
                    coupled = jnp.einsum("bij,bijd->bid", C, hist_lags)
                else:
                    coupled = jnp.einsum("ij,bijd->bid", C, hist_lags)
                return coupled + external_input
            lag_buckets = _precompute_lag_buckets(lags)
        uniq_lags, lag_masks = lag_buckets
        uniq_j = jnp.asarray(uniq_lags, dtype=jnp.int32)
        masks_j = jnp.asarray(lag_masks, dtype=jnp.float32)  # (L_u, N, N)
        L_max = history.shape[0]
        hist_idx = (step - uniq_j) % L_max  # (L_u,)
        hist_lags = jnp.transpose(history[hist_idx], (1, 0, 2, 3))  # (B, L_u, N, D)
        if C.ndim == 3:
            c_by_lag = C[:, None, :, :] * masks_j[None, :, :, :]
            coupled = jnp.einsum("blij,bljd->bid", c_by_lag, hist_lags)
        else:
            c_by_lag = C[None, :, :] * masks_j
            coupled = jnp.einsum("lij,bljd->bid", c_by_lag, hist_lags)
    else:
        if C.ndim == 3:
            coupled = jnp.einsum("bij,bjd->bid", C, y_t)
        else:
            coupled = jnp.einsum("ij,bjd->bid", C, y_t)
    return coupled + external_input


def init_visual_search(
    hp: VisualSearchHyperparameters,
    key: Any,
    connectome_weights: Optional[Any] = None,
    connectome_lengths: Optional[Any] = None,
) -> Tuple[VisualSearchParams, NetworkState, Optional[Any]]:
    """Initialize :class:`VisualSearchParams`, zeroed :class:`NetworkState`, and causal tract lags."""
    import jax
    import jax.numpy as jnp

    atlas_mode = getattr(hp, "atlas_mode", "cocomac76")
    if getattr(hp, "bilateral_mode", False):
        if atlas_mode == "schaefer100" and hp.mhsa.n_regions < 100:
            raise ValueError(f"bilateral schaefer100 requires n_regions >= 100, got {hp.mhsa.n_regions}")
        if atlas_mode != "schaefer100" and hp.mhsa.n_regions < 76:
            raise ValueError(f"bilateral_mode requires n_regions >= 76, got {hp.mhsa.n_regions}")
    if connectome_weights is None or connectome_lengths is None:
        if atlas_mode == "schaefer100":
            from tvb.simulator.active.vsearch.schaefer100 import load_schaefer100_connectome

            c_anat, lengths, _, _ = load_schaefer100_connectome()
        else:
            c_anat_np, lengths_np, _ = load_right_connectome(hp.mhsa.n_regions)
            c_anat = jnp.asarray(c_anat_np, dtype=jnp.float32)
            lengths = jnp.asarray(lengths_np, dtype=jnp.float32)
    else:
        c_anat = jnp.asarray(connectome_weights, dtype=jnp.float32)
        lengths = jnp.asarray(connectome_lengths, dtype=jnp.float32)

    keys = jax.random.split(key, 18)
    kq, kk, kv, ky, _kc = jax.random.split(keys[0], 5)

    def _init_linear(k, shape):
        lim = jnp.sqrt(6.0 / (shape[-2] + shape[-1]))
        return jax.random.uniform(k, shape, minval=-lim, maxval=lim)

    prefix = (hp.mhsa.n_regions, hp.mhsa.n_heads) if hp.mhsa.per_region_weights else (hp.mhsa.n_heads,)
    W_Q = _init_linear(kq, prefix + (hp.mhsa.d_model, hp.mhsa.d_k))
    W_K = _init_linear(kk, prefix + (hp.mhsa.d_model, hp.mhsa.d_k))
    W_V = _init_linear(kv, prefix + (hp.mhsa.d_model, hp.mhsa.d_v))
    W_Y = _init_linear(ky, prefix + (hp.mhsa.d_v, hp.mhsa.d_model))
    if getattr(hp, "bilateral_mode", False) and getattr(hp, "symmetric_motor", False) and hp.mhsa.per_region_weights:
        if atlas_mode == "schaefer100":
            from tvb.simulator.active.vsearch.schaefer100 import load_schaefer100_mirror_np

            mir_rh = jnp.asarray(load_schaefer100_mirror_np()[50:], dtype=jnp.int32)
            W_Q = W_Q.at[50:].set(W_Q[mir_rh])
            W_K = W_K.at[50:].set(W_K[mir_rh])
            W_V = W_V.at[50:].set(W_V[mir_rh])
            W_Y = W_Y.at[50:].set(W_Y[mir_rh])
        else:
            W_Q = W_Q.at[38:].set(W_Q[:38])
            W_K = W_K.at[38:].set(W_K[:38])
            W_V = W_V.at[38:].set(W_V[:38])
            W_Y = W_Y.at[38:].set(W_Y[:38])

    A_arr = jnp.asarray(
        make_apical_matrix(hp.mhsa.sigma_a, hp.mhsa.d_k, hp.mhsa.n_heads), dtype=jnp.float32
    )
    core_params = CTMHSAParams(
        W_Q=W_Q, W_K=W_K, W_V=W_V, W_Y=W_Y, C=c_anat, A=A_arr,
        ln_gamma=jnp.ones((hp.mhsa.d_model,), dtype=jnp.float32),
        ln_beta=jnp.zeros((hp.mhsa.d_model,), dtype=jnp.float32),
    )

    lags_np, max_lag = make_causal_lags_np(
        np.asarray(lengths), dt=float(hp.mhsa.dt), v_c=float(hp.mhsa.v_c)
    )
    lags = jnp.asarray(lags_np, dtype=jnp.int32)
    core_state = NetworkState(
        M=jnp.zeros((1, hp.mhsa.n_regions, hp.mhsa.n_heads, hp.mhsa.d_v, hp.mhsa.d_k), dtype=jnp.float32),
        history=jnp.zeros((max_lag, 1, hp.mhsa.n_regions, hp.mhsa.d_model), dtype=jnp.float32),
        step=0,
        y_prev=jnp.zeros((1, hp.mhsa.n_regions, hp.mhsa.d_model), dtype=jnp.float32),
    )

    N = int(hp.mhsa.n_regions)
    m_anat = (c_anat > 0).astype(jnp.float32)
    m_new = (1.0 - jnp.eye(N, dtype=jnp.float32)) * (1.0 - m_anat)
    conn_mu = m_new * hp.prior_new_mean
    conn_logvar = jnp.full((N, N), jnp.log(0.05 ** 2), dtype=jnp.float32)

    def _dense(k, n_in, n_out, scale=1.0):
        lim = jnp.sqrt(6.0 / (n_in + n_out)) * scale
        return jax.random.uniform(k, (n_in, n_out), minval=-lim, maxval=lim), jnp.zeros((n_out,), dtype=jnp.float32)

    def _conv(k, kh, kw, cin, cout):
        lim = jnp.sqrt(6.0 / (cin * kh * kw + cout))
        return jax.random.uniform(k, (kh, kw, cin, cout), minval=-lim, maxval=lim), jnp.zeros((cout,), dtype=jnp.float32)

    c1, c2 = hp.fovea_channels
    fc1_w, fc1_b = _conv(keys[1], 3, 3, 3, c1)
    fc2_w, fc2_b = _conv(keys[2], 3, 3, c1, c2)
    fo_w, fo_b = _dense(keys[3], c2 * 4, hp.mhsa.d_model)
    periph_ch = 17 if getattr(hp, "use_periph_radial", False) else 15
    pc_w, pc_b = _conv(keys[4], 1, 1, periph_ch, hp.periph_channels)
    po_w, po_b = _dense(keys[5], 2 * hp.periph_channels, hp.mhsa.d_model)
    pe_w, pe_b = _dense(keys[6], 2, hp.mhsa.d_model)
    task_embed = jax.random.normal(keys[7], (hp.n_tasks, hp.mhsa.d_model), dtype=jnp.float32) * 0.15

    hm = 2 if getattr(hp, "bilateral_mode", False) else 1
    ha_w, ha_b = _dense(keys[8], 2 * hm * hp.mhsa.d_model, hp.n_classes, scale=0.1)
    hs_w, hs_b = _dense(keys[9], hm * hp.mhsa.d_model, 2, scale=0.05)
    if getattr(hp, "bilateral_mode", False) and getattr(hp, "symmetric_motor", False):
        d_m = int(hp.mhsa.d_model)
        w_l_mir = jnp.stack([-hs_w[:d_m, 0], hs_w[:d_m, 1]], axis=-1)
        hs_w = hs_w.at[d_m:].set(w_l_mir)
    hv_w, hv_b = _dense(keys[10], hm * hp.mhsa.d_model, 1, scale=0.1)
    cf_w, cf_b = _dense(keys[11], hp.mhsa.d_model, c2, scale=0.2)
    cp_w, cp_b = _dense(keys[12], hp.mhsa.d_model, hp.periph_channels, scale=0.2)
    hpri_w, hpri_b = _dense(
        keys[13], 2 * hm * hp.mhsa.d_model, hp.periph_grid * hp.periph_grid, scale=0.1
    )

    params = VisualSearchParams(
        core=core_params,
        conn_mu=conn_mu,
        conn_logvar=conn_logvar,
        fovea_conv1_w=fc1_w,
        fovea_conv1_b=fc1_b,
        fovea_conv2_w=fc2_w,
        fovea_conv2_b=fc2_b,
        fovea_out_w=fo_w,
        fovea_out_b=fo_b,
        fovea_ln_gamma=jnp.ones((hp.mhsa.d_model,), dtype=jnp.float32),
        fovea_ln_beta=jnp.zeros((hp.mhsa.d_model,), dtype=jnp.float32),
        periph_conv_w=pc_w,
        periph_conv_b=pc_b,
        periph_out_w=po_w,
        periph_out_b=po_b,
        periph_ln_gamma=jnp.ones((hp.mhsa.d_model,), dtype=jnp.float32),
        periph_ln_beta=jnp.zeros((hp.mhsa.d_model,), dtype=jnp.float32),
        pos_embed_w=pe_w,
        pos_embed_b=pe_b,
        task_embed=task_embed,
        head_answer_w=ha_w,
        head_answer_b=ha_b,
        head_saccade_w=hs_w,
        head_saccade_b=hs_b,
        saccade_log_std=jnp.full((2,), jnp.log(0.40), dtype=jnp.float32),
        head_value_w=hv_w,
        head_value_b=hv_b,
        cue_fovea_w=cf_w,
        cue_fovea_b=cf_b,
        cue_periph_w=cp_w,
        cue_periph_b=cp_b,
        head_priority_w=hpri_w,
        head_priority_b=hpri_b,
    )
    return params, core_state, lags


def make_trainable_mask(
    params: VisualSearchParams, hp: Optional[VisualSearchHyperparameters] = None
) -> VisualSearchParams:
    """Boolean PyTree mask respecting ``freeze_kv``, ``freeze_conn``, ``use_topdown_gain``, ``action_mode``."""
    import jax

    true_tree = jax.tree_util.tree_map(lambda _: True, params)
    learn_kv = False if (hp is None or hp.freeze_kv) else True
    train_conn = not bool(hp is not None and getattr(hp, "freeze_conn", False))
    use_td = bool(hp is not None and hp.use_topdown_gain)
    use_grid = bool(hp is not None and hp.action_mode == "grid64")
    core_mask = params.core._replace(
        W_Q=True,
        W_K=learn_kv,
        W_V=learn_kv,
        W_Y=True,
        C=False,
        A=False,
        ln_gamma=False,
        ln_beta=False,
    )
    return true_tree._replace(
        core=core_mask,
        conn_mu=train_conn,
        conn_logvar=train_conn,
        cue_fovea_w=use_td,
        cue_fovea_b=use_td,
        cue_periph_w=use_td,
        cue_periph_b=use_td,
        head_priority_w=use_grid,
        head_priority_b=use_grid,
        head_saccade_w=not use_grid,
        head_saccade_b=not use_grid,
        saccade_log_std=not use_grid,
    )


def make_optimizer(
    params: VisualSearchParams,
    learning_rate: Any,
    grad_clip: float = 1.0,
    hp: Optional[VisualSearchHyperparameters] = None,
):
    """Create optax optimizer zeroing frozen core/unused leaves strictly before clipping."""
    import jax
    import optax

    train_mask = make_trainable_mask(params, hp=hp)
    freeze_mask = jax.tree_util.tree_map(lambda m: not m, train_mask)
    return optax.chain(
        optax.masked(optax.set_to_zero(), freeze_mask),
        optax.clip_by_global_norm(grad_clip),
        optax.masked(optax.adam(learning_rate=learning_rate), train_mask),
    )


def sample_connectome_jax(
    params: VisualSearchParams,
    hp: VisualSearchHyperparameters,
    key: Optional[Any],
    batch_size: int,
    deterministic: bool = False,
    prior_new_mean_override: Optional[Any] = None,
    new_edge_scale_override: Optional[Any] = None,
):
    """Pure-JAX reparameterized connectome sampler + KL."""
    import jax
    import jax.numpy as jnp

    N = params.core.C.shape[0]
    if getattr(hp, "freeze_conn", False):
        c_batch = hp.coupling_g * jnp.broadcast_to(params.core.C[None, :, :], (batch_size, N, N))
        return c_batch, jnp.array(0.0, dtype=jnp.float32)

    m_anat = (params.core.C > 0).astype(jnp.float32)
    m_new = (
        (1.0 - jnp.eye(N, dtype=jnp.float32)) * (1.0 - m_anat)
        if hp.allow_new_pos_edges
        else jnp.zeros((N, N), dtype=jnp.float32)
    )
    scale_new = (
        1.0
        if new_edge_scale_override is None
        else jnp.asarray(new_edge_scale_override, dtype=jnp.float32)
    )
    active_mask = m_anat + m_new * scale_new
    prior_mask = m_anat + m_new

    logvar = jnp.clip(params.conn_logvar, -12.0, 2.0)
    var = jnp.exp(logvar)
    std = jnp.sqrt(var)

    prior_new_m = hp.prior_new_mean if prior_new_mean_override is None else prior_new_mean_override
    mu_0 = m_new * prior_new_m
    var_0 = (
        m_anat * (hp.prior_anat_std ** 2)
        + m_new * (hp.prior_new_std ** 2)
        + (1.0 - prior_mask) * 1.0
    )
    kl_edge = 0.5 * ((var + (params.conn_mu - mu_0) ** 2) / var_0 - 1.0 - logvar + jnp.log(var_0))
    kl_total = jnp.sum(kl_edge * active_mask)

    if deterministic or key is None:
        z = jnp.broadcast_to(params.conn_mu[None, :, :], (batch_size, N, N))
    else:
        eps = jax.random.normal(key, (batch_size, N, N))
        z = params.conn_mu[None, :, :] + std[None, :, :] * eps

    c_batch = hp.coupling_g * (
        params.core.C[None, :, :] * jnp.exp(jnp.clip(z, -10.0, 4.0)) * m_anat[None, :, :]
        + scale_new * jnp.exp(jnp.clip(z, -12.0, 2.0)) * m_new[None, :, :]
    )
    return c_batch, kl_total


def jax_extract_patches(images: Any, positions: Any, patch_size: int = 24):
    import jax
    import jax.numpy as jnp

    B, H, W, C = images.shape
    coords = (positions + 1.0) / 2.0 * jnp.array([W, H], dtype=jnp.float32)
    sx = jnp.clip(jnp.floor(coords[:, 0] - patch_size // 2).astype(jnp.int32), 0, W - patch_size)
    sy = jnp.clip(jnp.floor(coords[:, 1] - patch_size // 2).astype(jnp.int32), 0, H - patch_size)
    return jax.vmap(lambda im, x, y: jax.lax.dynamic_slice(im, (y, x, 0), (patch_size, patch_size, C)))(
        images, sx, sy
    )


def _jax_layer_norm(x, gamma, beta, eps: float = 1e-5):
    import jax.numpy as jnp

    m = jnp.mean(x, axis=-1, keepdims=True)
    v = jnp.var(x, axis=-1, keepdims=True)
    return gamma * (x - m) / jnp.sqrt(v + eps) + beta


def jax_fovea_forward(
    params: VisualSearchParams,
    patches: Any,
    *,
    task_feat: Optional[Any] = None,
    use_topdown_gain: bool = False,
):
    """High-acuity foveal encoder in pure JAX."""
    import jax
    import jax.numpy as jnp

    presence = jnp.clip(jnp.mean(patches, axis=(1, 2, 3)) * 20.0, 0.0, 1.0)[:, None]
    xf = jax.lax.conv_general_dilated(
        patches, params.fovea_conv1_w, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
    )
    xf = jax.nn.relu(xf + params.fovea_conv1_b)
    Bf, Hf, Wf, C1 = xf.shape
    xf = xf.reshape(Bf, Hf // 2, 2, Wf // 2, 2, C1).max(axis=(2, 4))
    xf = jax.lax.conv_general_dilated(
        xf, params.fovea_conv2_w, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
    )
    xf = jax.nn.relu(xf + params.fovea_conv2_b)
    if use_topdown_gain and task_feat is not None:
        xf = xf * (1.0 + jnp.tanh(task_feat @ params.cue_fovea_w + params.cue_fovea_b))[:, None, None, :]
    _, H2, W2, C2 = xf.shape
    yg, xg = jnp.meshgrid(jnp.arange(H2), jnp.arange(W2), indexing="ij")
    yg = (yg / (H2 - 1 + 1e-6) * 2.0 - 1.0).astype(jnp.float32)
    xg = (xg / (W2 - 1 + 1e-6) * 2.0 - 1.0).astype(jnp.float32)
    probs = jax.nn.softmax(xf.reshape(Bf, H2 * W2, C2), axis=1)
    coords = jnp.concatenate(
        [jnp.sum(probs * xg.reshape(1, -1, 1), axis=1), jnp.sum(probs * yg.reshape(1, -1, 1), axis=1)],
        axis=-1,
    )
    feat_f = jnp.concatenate([coords, jnp.max(xf, axis=(1, 2)), jnp.mean(xf, axis=(1, 2))], axis=-1)
    out_f = _jax_layer_norm(feat_f @ params.fovea_out_w + params.fovea_out_b, params.fovea_ln_gamma, params.fovea_ln_beta)
    return presence * jnp.tanh(out_f)


def jax_periph_forward(
    params: VisualSearchParams,
    images: Any,
    pos: Any,
    *,
    periph_grid: int = 8,
    visited_mask: Optional[Any] = None,
    task_feat: Optional[Any] = None,
    use_topdown_gain: bool = False,
    use_periph_radial: bool = False,
    hemifield_filter: Optional[str] = None,
    mirror_x: bool = False,
    ior_suppression: float = 0.0,
):
    """Coarse retinotopic PointNet periphery encoder in pure JAX."""
    import jax
    import jax.numpy as jnp

    B, H, W, C = images.shape
    ch, cw = H // periph_grid, W // periph_grid
    tiles = images.reshape(B, periph_grid, ch, periph_grid, cw, C)
    periph_rgb = tiles.mean(axis=(2, 4))
    energy = jnp.sum(periph_rgb, axis=-1, keepdims=True)
    mask = jnp.clip(energy * 4.0, 0.0, 1.0)
    rgb_unit = periph_rgb / (energy + 1e-5)

    c1d = ((jnp.arange(periph_grid, dtype=jnp.float32) * cw + cw * 0.5 + 0.5) / float(W)) * 2.0 - 1.0
    gyp, gxp = jnp.meshgrid(c1d, c1d, indexing="ij")
    if hemifield_filter == "left":
        mask = mask * (gxp[None, :, :, None] < 0.0).astype(jnp.float32)
    elif hemifield_filter == "right":
        mask = mask * (gxp[None, :, :, None] > 0.0).astype(jnp.float32)
    elif hemifield_filter is not None:
        raise ValueError(f"Unknown hemifield_filter: {hemifield_filter!r}")

    gx_b = jnp.broadcast_to(gxp[None, :, :, None], (B, periph_grid, periph_grid, 1))
    gy_b = jnp.broadcast_to(gyp[None, :, :, None], (B, periph_grid, periph_grid, 1))
    rx = (gxp[None, :, :] - pos[:, 0, None, None])[..., None]
    ry = (gyp[None, :, :] - pos[:, 1, None, None])[..., None]
    gx_feat = -gx_b if mirror_x else gx_b
    rx_feat = -rx if mirror_x else rx
    near = jnp.exp(-12.0 * (rx ** 2 + ry ** 2))
    ior = near if visited_mask is None else jnp.maximum(near, visited_mask)
    feats = [rgb_unit, energy, rx_feat, ry, ior, rgb_unit * rx_feat, rgb_unit * ry, gx_feat, gy_b]
    if use_periph_radial:
        m_px = jnp.sum(tiles, axis=-1)
        m_safe = jnp.maximum(jnp.sum(m_px, axis=(2, 4)), 1.0)
        yy_c, xx_c = jnp.meshgrid(jnp.arange(ch, dtype=jnp.float32), jnp.arange(cw, dtype=jnp.float32), indexing="ij")
        xx_c, yy_c = xx_c[None, None, :, None, :], yy_c[None, None, :, None, :]
        xb = jnp.sum(m_px * xx_c, axis=(2, 4)) / m_safe
        yb = jnp.sum(m_px * yy_c, axis=(2, 4)) / m_safe
        r2c = (xx_c - xb[:, :, None, :, None]) ** 2 + (yy_c - yb[:, :, None, :, None]) ** 2
        feats.extend([
            (jnp.sum(m_px * r2c, axis=(2, 4)) / m_safe / 40.0)[..., None] * mask,
            (jnp.sum(m_px * (r2c * r2c), axis=(2, 4)) / m_safe / 2000.0)[..., None] * mask,
        ])
    pin = jnp.concatenate(feats, axis=-1)
    xp = jax.lax.conv_general_dilated(
        pin, params.periph_conv_w, (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC")
    )
    xp = jax.nn.relu(xp + params.periph_conv_b)
    if use_topdown_gain and task_feat is not None:
        xp = xp * (1.0 + jnp.tanh(task_feat @ params.cue_periph_w + params.cue_periph_b))[:, None, None, :]
    xp = xp * mask
    if float(ior_suppression) > 0.0 and visited_mask is not None:
        ior_att = jnp.maximum(1.0 - float(ior_suppression) * jnp.clip(visited_mask, 0.0, 1.0), 0.0)
        xp = xp * ior_att
    mean_occ = jnp.sum(xp, axis=(1, 2)) / (jnp.sum(mask, axis=(1, 2)) + 1e-5)
    pooled = jnp.concatenate([mean_occ, jnp.max(xp, axis=(1, 2))], axis=-1)
    out_p = _jax_layer_norm(pooled @ params.periph_out_w + params.periph_out_b, params.periph_ln_gamma, params.periph_ln_beta)
    return jnp.clip(jnp.sum(mask, axis=(1, 2)), 0.0, 1.0) * jnp.tanh(out_p)


def jax_retina_forward(
    params: VisualSearchParams,
    images: Any,
    patches: Any,
    pos: Any,
    *,
    periph_grid: int = 8,
    visited_mask: Optional[Any] = None,
    task_feat: Optional[Any] = None,
    use_topdown_gain: bool = False,
    use_periph_radial: bool = False,
    hemifield_filter: Optional[str] = None,
    ior_suppression: float = 0.0,
):
    vis_fovea = jax_fovea_forward(
        params,
        patches,
        task_feat=task_feat,
        use_topdown_gain=use_topdown_gain,
    )
    vis_periph = jax_periph_forward(
        params,
        images,
        pos,
        periph_grid=periph_grid,
        visited_mask=visited_mask,
        task_feat=task_feat,
        use_topdown_gain=use_topdown_gain,
        use_periph_radial=use_periph_radial,
        hemifield_filter=hemifield_filter,
        ior_suppression=ior_suppression,
    )
    return vis_fovea, vis_periph


def jax_agent_step(
    params: VisualSearchParams,
    state: NetworkState,
    images: Any,
    patches: Any,
    pos: Any,
    task_idx: Any,
    c_batch: Any,
    lags: Optional[Any],
    hp: VisualSearchHyperparameters,
    visited_mask: Optional[Any] = None,
    cue_scale: Any = 1.0,
    lesion_mask: Optional[Any] = None,
    return_traces: bool = False,
    lag_buckets: Optional[Tuple[Any, Any]] = None,
    noise_key: Optional[Any] = None,
):
    """Run one fixation in lag-bucketed pure JAX matching :class:`VisualSearchCppSession`."""
    import jax
    import jax.numpy as jnp

    task_feat = params.task_embed[task_idx] * jnp.asarray(cue_scale, dtype=jnp.float32)
    pos_feat = 0.35 * jnp.tanh(pos @ params.pos_embed_w + params.pos_embed_b)
    B = images.shape[0]
    N = params.core.C.shape[0]
    core_input = jnp.zeros((B, N, hp.mhsa.d_model), dtype=jnp.float32)
    use_radial = bool(getattr(hp, "use_periph_radial", False))
    bilateral = bool(getattr(hp, "bilateral_mode", False))
    ior_supp = float(getattr(hp, "ior_suppression", 0.0))
    anc = _get_bilateral_anchors(hp)

    if bilateral:
        sym_motor = bool(getattr(hp, "symmetric_motor", False))
        vis_fr = jax_fovea_forward(
            params, patches, task_feat=task_feat, use_topdown_gain=hp.use_topdown_gain
        )
        vis_fl = (
            jax_fovea_forward(
                params, patches[:, :, ::-1, :], task_feat=task_feat, use_topdown_gain=hp.use_topdown_gain
            )
            if sym_motor
            else vis_fr
        )
        vis_pr = jax_periph_forward(
            params, images, pos, periph_grid=hp.periph_grid,
            visited_mask=visited_mask, task_feat=task_feat,
            use_topdown_gain=hp.use_topdown_gain, use_periph_radial=use_radial,
            hemifield_filter="left", mirror_x=False, ior_suppression=ior_supp,
        )
        vis_pl = jax_periph_forward(
            params, images, pos, periph_grid=hp.periph_grid,
            visited_mask=visited_mask, task_feat=task_feat,
            use_topdown_gain=hp.use_topdown_gain, use_periph_radial=use_radial,
            hemifield_filter="right", mirror_x=sym_motor, ior_suppression=ior_supp,
        )
        w_fr = jax.nn.sigmoid(-pos[:, 0] / 0.15)[:, None]
        w_fl = jax.nn.sigmoid(pos[:, 0] / 0.15)[:, None]
        pos_l = (
            0.35 * jnp.tanh((pos * jnp.array([-1.0, 1.0], dtype=jnp.float32)) @ params.pos_embed_w + params.pos_embed_b)
            if sym_motor
            else pos_feat
        )
        core_input = core_input.at[:, anc["r_v1"], :].set(w_fr * vis_fr + vis_pr)
        core_input = core_input.at[:, anc["l_v1"], :].set(w_fl * vis_fl + vis_pl)
        core_input = core_input.at[:, anc["r_pcip"], :].set(pos_feat)
        core_input = core_input.at[:, anc["l_pcip"], :].set(pos_l)
        core_input = core_input.at[:, anc["r_pfc"], :].set(task_feat)
        core_input = core_input.at[:, anc["l_pfc"], :].set(task_feat)
    else:
        vis_f, vis_p = jax_retina_forward(
            params, images, patches, pos, periph_grid=hp.periph_grid,
            visited_mask=visited_mask, task_feat=task_feat,
            use_topdown_gain=hp.use_topdown_gain, use_periph_radial=use_radial,
            ior_suppression=ior_supp,
        )
        core_input = core_input.at[:, anc["r_v1"], :].set(vis_f + vis_p)
        core_input = core_input.at[:, anc["r_pcip"], :].set(pos_feat)
        core_input = core_input.at[:, anc["r_pfc"], :].set(task_feat)

    lesion_3d = None
    if lesion_mask is not None:
        lm_j = jnp.asarray(lesion_mask, dtype=jnp.float32)
        if lm_j.ndim == 1:
            lesion_3d = lm_j[None, :, None]
        elif lm_j.ndim == 2:
            lesion_3d = lm_j[:, :, None]
        else:
            lesion_3d = lm_j
        core_input = core_input * lesion_3d

    u_np, leak_np = make_cortical_timescale_vectors_np(hp)
    u_vec = jnp.asarray(u_np, dtype=jnp.float32) if u_np is not None else None
    leak_vec = jnp.asarray(leak_np, dtype=jnp.float32) if leak_np is not None else None
    buckets = _precompute_lag_buckets(lags) if (lag_buckets is None and lags is not None) else lag_buckets

    noise_std = float(getattr(hp, "cortical_noise_std", 0.0))
    use_cort_noise = (noise_std > 0.0) and (noise_key is not None)
    scan_xs = jax.random.split(noise_key, hp.mhsa.steps_per_token) if use_cort_noise else None

    @jax.checkpoint
    def loop_body(carry, k_step):
        curr_state, y_prev = carry
        history = curr_state.history
        step = curr_state.step
        if history is not None:
            idx = (step - 1) % history.shape[0]
            history = history.at[idx].set(y_prev)

        raw_x_t = jax_network_coupling(
            y_prev, params.core, core_input,
            history=history, step=step, lags=lags, lag_buckets=buckets, c_override=c_batch,
        )
        if use_cort_noise:
            raw_x_t = raw_x_t + noise_std * jax.random.normal(k_step, raw_x_t.shape)
        x_t = 3.0 * jnp.tanh(raw_x_t / 3.0)
        if lesion_3d is not None:
            x_t = x_t * lesion_3d
        new_state_m, y, surprise = jax_mhsa_step(
            params.core, curr_state, x_t, hp.mhsa, u_override=u_vec, leak_override=leak_vec
        )
        if lesion_3d is not None:
            y = y * lesion_3d
        final_st = new_state_m._replace(history=history, step=step + 1, y_prev=y)
        out_s = (surprise, x_t, y) if return_traces else surprise
        return (final_st, y), out_s

    y_init = (
        state.y_prev if state.y_prev is not None
        else jnp.zeros((B, N, hp.mhsa.d_model), dtype=jnp.float32)
    )
    if lesion_3d is not None:
        y_init = jnp.where(
            state.step == 0,
            y_init * lesion_3d,
            jnp.where(lesion_3d == 0.0, 0.0, y_init),
        )

    (final_state, final_y), scan_out = jax.lax.scan(
        loop_body, (state, y_init), scan_xs, length=hp.mhsa.steps_per_token
    )
    if return_traces:
        surprise_trace = jnp.transpose(scan_out[0], (1, 0, 2, 3))
        x_trace = jnp.transpose(scan_out[1], (1, 0, 2, 3))
        y_trace = jnp.transpose(scan_out[2], (1, 0, 2, 3))
    else:
        surprise_trace = jnp.transpose(scan_out, (1, 0, 2, 3))

    def _nv(v):
        return (v - jnp.mean(v, axis=-1, keepdims=True)) / jnp.sqrt(
            jnp.var(v, axis=-1, keepdims=True) + 1e-5
        )

    if bilateral:
        fef = jnp.concatenate([_nv(final_y[:, anc["r_fef"], :]), _nv(final_y[:, anc["l_fef"], :])], axis=-1)
        pcip = jnp.concatenate([_nv(final_y[:, anc["r_pcip"], :]), _nv(final_y[:, anc["l_pcip"], :])], axis=-1)
        tci = jnp.concatenate([_nv(final_y[:, anc["r_tci"], :]), _nv(final_y[:, anc["l_tci"], :])], axis=-1)
        pfc = jnp.concatenate([_nv(final_y[:, anc["r_pfc"], :]), _nv(final_y[:, anc["l_pfc"], :])], axis=-1)
        cca = jnp.concatenate([_nv(final_y[:, anc["r_cca"], :]), _nv(final_y[:, anc["l_cca"], :])], axis=-1)
    else:
        fef = _nv(final_y[:, anc["r_fef"], :])
        pcip = _nv(final_y[:, anc["r_pcip"], :])
        tci = _nv(final_y[:, anc["r_tci"], :])
        pfc = _nv(final_y[:, anc["r_pfc"], :])
        cca = _nv(final_y[:, anc["r_cca"], :])

    raw_sac = fef @ params.head_saccade_w + params.head_saccade_b
    if bilateral and getattr(hp, "symmetric_motor", False) and hp.action_mode in ("delta", "tanh_abs"):
        e_r = jnp.sqrt(jnp.mean(final_y[:, anc["r_fef"], :] ** 2, axis=-1, keepdims=True) + 1e-8)
        e_l = jnp.sqrt(jnp.mean(final_y[:, anc["l_fef"], :] ** 2, axis=-1, keepdims=True) + 1e-8)
        push_pull = 0.35 * (e_l - e_r)
        raw_sac = raw_sac + jnp.concatenate([push_pull, jnp.zeros_like(push_pull)], axis=-1)

    if hp.action_mode == "delta":
        saccade_out = hp.saccade_max_step * jnp.tanh(raw_sac)
    elif hp.action_mode == "tanh_abs":
        saccade_out = jnp.clip(raw_sac, -3.0, 3.0)
    elif hp.action_mode == "grid64":
        saccade_out = jnp.concatenate([fef, pcip], axis=-1) @ params.head_priority_w + params.head_priority_b
    else:
        raise ValueError(f"Unknown action_mode: {hp.action_mode!r}")

    logits = jnp.concatenate([tci, pfc], axis=-1) @ params.head_answer_w + params.head_answer_b
    value = (cca @ params.head_value_w + params.head_value_b).squeeze(-1)
    if return_traces:
        return final_state, (logits, saccade_out, value, surprise_trace), (x_trace, y_trace)
    return final_state, (logits, saccade_out, value, surprise_trace)


def __getattr__(name: str):
    if name == "_REGION_NAMES_76":
        global _CENTRES_76_CACHE
        if _CENTRES_76_CACHE is None:
            load_right_connectome(76)
        assert _CENTRES_76_CACHE is not None
        return list(_CENTRES_76_CACHE[0])
    if name == "agent_step":
        return jax_agent_step
    if name == "extract_patches":
        return jax_extract_patches
    if name == "sample_connectome":
        return sample_connectome_jax
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
