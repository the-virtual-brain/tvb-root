# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Framework Package. This package holds all Data Management, and
# Web-UI helpful to run brain-simulations. To use it, you also need to download
# TheVirtualBrain-Scientific Package (for simulators). See content of the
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
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""
Interactive ``ABCDisplayer`` visualizers for TVB Simulation-Based Inference (SBI)
and Conditional Density Estimation (CDE) datatypes.
"""

import json
import math
import uuid

import numpy as np
from scipy import ndimage, stats

from sqlalchemy import and_, or_

from tvb.adapters.datatypes.db.inference import (
    AmortizedPosteriorIndex,
    PosteriorCalibrationReportIndex,
    PosteriorResultIndex,
)
from tvb.core.adapters.abcadapter import ABCAdapterForm
from tvb.core.adapters.abcdisplayer import ABCDisplayer
from tvb.core.adapters.exceptions import LaunchException
from tvb.core.entities.load import load_entity_by_gid, load_entity_in_project, normalize_uuid_hex
from tvb.core.entities.model.model_datatype import Links
from tvb.core.entities.model.model_operation import Operation
from tvb.core.entities.storage import dao
from tvb.core.neocom import h5
from tvb.core.neotraits.forms import TraitDataTypeSelectField
from tvb.core.neotraits.view_model import DataTypeGidAttr, ViewModel
from tvb.datatypes.inference import (
    AmortizedPosterior,
    PosteriorCalibrationReport,
    PosteriorResult,
)
from tvb.inference.priors import prior_from_dict

_MAX_SCATTER_POINTS = 1500
_MAX_CALIBRATION_SCATTER = 1200
_MAX_PAIRPLOT_DIMS = 10
_MAX_PREDICTIVE_FEATURES = 32
_MARGINAL_GRID_POINTS = 64
_MARGINAL_HIST_BINS = 24
_CONTOUR_GRID_SIZE = 24


def _clean_gid(val):
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, uuid.UUID):
        return val.hex
    s = str(val).strip()
    if not s or s.lower() in ("none", "null") or s == TraitDataTypeSelectField.missing_value:
        return None
    return normalize_uuid_hex(s)


def _has_nonempty_gid(val):
    if val is None or isinstance(val, bool):
        return False
    if isinstance(val, uuid.UUID):
        return True
    s = str(val).strip()
    return bool(s) and s.lower() not in ("none", "null") and s != TraitDataTypeSelectField.missing_value


def _resolve_and_load_datatype(
    displayer,
    raw_gid,
    expected_db_cls,
    expected_trait_cls,
    field_label,
    required=True,
):
    if not _has_nonempty_gid(raw_gid):
        return None, None
    clean_gid = _clean_gid(raw_gid)
    if not clean_gid:
        raise LaunchException("Invalid {} GID {!r}.".format(field_label, raw_gid))
    project_id = getattr(displayer, "current_project_id", None)
    if project_id is not None:
        idx = load_entity_in_project(clean_gid, project_id, expected_cls=expected_db_cls)
    else:
        idx = load_entity_by_gid(clean_gid)
        if idx is not None and (getattr(idx, "invalid", False) or not isinstance(idx, expected_db_cls)):
            idx = None
    if idx is None:
        raise LaunchException(
            "{} {!r} was not found or is not accessible in this project.".format(field_label, raw_gid)
        )
    dt = h5.load_from_index(idx)
    if not isinstance(dt, expected_trait_cls):
        raise LaunchException(
            "Selected entity {} is not a {}.".format(clean_gid, expected_trait_cls.__name__)
        )
    return clean_gid, dt


def _safe_gid_attr(view_model, attr_name):
    try:
        return _clean_gid(getattr(view_model, attr_name, None))
    except Exception:
        return None


def _sanitize_for_json(obj):
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, uuid.UUID):
        return obj.hex
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_json(v) for v in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    return str(obj)


def _safe_json_dumps(obj):
    raw = json.dumps(_sanitize_for_json(obj), allow_nan=False)
    return raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _float_or_none(val):
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _finite_1d(arr):
    if arr is None:
        return np.empty(0, dtype=np.float64)
    a = np.asarray(arr, dtype=np.float64).ravel()
    return a[np.isfinite(a)]


def _finite_rows_2d(arr, expected_cols=None):
    if arr is None:
        return np.empty((0, expected_cols or 0), dtype=np.float64)
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0:
        cols = expected_cols if expected_cols is not None else (a.shape[1] if a.ndim == 2 else 0)
        return np.empty((0, cols), dtype=np.float64)
    mask = np.all(np.isfinite(a), axis=1)
    return a[mask]


def _normalize_param_names(names, dim):
    pnames = [str(n) for n in (names or []) if n is not None]
    if len(pnames) < dim:
        pnames.extend("theta_{}".format(i) for i in range(len(pnames), dim))
    return pnames[:dim]


def _even_subsample(arr, max_rows):
    n = arr.shape[0]
    if n <= max_rows:
        return arr
    idx = np.linspace(0, n - 1, int(max_rows), dtype=np.int64)
    return arr[idx]


def _compute_hpd_interval(sorted_vals, alpha):
    n = sorted_vals.size
    if n == 0:
        return [None, None]
    if n == 1:
        v = float(sorted_vals[0])
        return [v, v]
    k = max(1, min(n - 1, int(math.floor(float(alpha) * n))))
    widths = sorted_vals[k:] - sorted_vals[: n - k]
    idx = int(np.argmin(widths))
    return [float(sorted_vals[idx]), float(sorted_vals[idx + k])]


def _compute_marginal_density(vals, edges, grid):
    if vals.size == 0:
        return [0.0] * len(grid), [0.0] * (_MARGINAL_HIST_BINS)
    counts, _ = np.histogram(vals, bins=edges, density=True)
    hist_density = [float(v) if math.isfinite(v) else 0.0 for v in counts]

    if vals.size >= 3 and float(np.std(vals)) > 1e-12:
        try:
            kde = stats.gaussian_kde(vals)
            kde_vals = kde(grid)
            kde_list = [float(max(0.0, v)) if math.isfinite(v) else 0.0 for v in kde_vals]
            return kde_list, hist_density
        except Exception:
            pass

    # Degenerate or very small sample fallback: smoothed histogram interpolated onto grid
    centers = 0.5 * (edges[:-1] + edges[1:])
    interp = np.interp(grid, centers, counts, left=0.0, right=0.0)
    kde_list = [float(max(0.0, v)) if math.isfinite(v) else 0.0 for v in interp]
    return kde_list, hist_density


def _density_contour_levels(density_grid, probs=(0.50, 0.90)):
    flat = np.sort(np.asarray(density_grid, dtype=np.float64).ravel())[::-1]
    total = float(np.sum(flat))
    if total <= 0.0 or flat.size == 0:
        return [0.0 for _ in probs]
    cdf = np.cumsum(flat) / total
    levels = []
    for p in probs:
        idx = int(np.searchsorted(cdf, float(p), side="left"))
        idx = min(max(idx, 0), flat.size - 1)
        levels.append(float(flat[idx]))
    return levels


def _compute_2d_contour_grid(x_vals, y_vals, x_bounds, y_bounds, grid_size=_CONTOUR_GRID_SIZE):
    if x_vals.size < 4 or y_vals.size < 4:
        return None
    x_edges = np.linspace(x_bounds[0], x_bounds[1], grid_size + 1)
    y_edges = np.linspace(y_bounds[0], y_bounds[1], grid_size + 1)
    hist, _, _ = np.histogram2d(x_vals, y_vals, bins=(x_edges, y_edges))
    smooth = ndimage.gaussian_filter(hist.astype(np.float64), sigma=1.1, mode="constant")
    max_val = float(np.max(smooth))
    if max_val <= 0.0:
        return None
    smooth = smooth / max_val
    lvl50, lvl90 = _density_contour_levels(smooth, probs=(0.50, 0.90))
    # Transpose so grid[row=y_idx][col=x_idx] aligns directly with canvas axes
    return {
        "x_edges": [float(v) for v in x_edges],
        "y_edges": [float(v) for v in y_edges],
        "grid": [[float(smooth[ix, iy]) for ix in range(grid_size)] for iy in range(grid_size)],
        "level50": float(lvl50),
        "level90": float(lvl90),
    }


def _safe_memory_estimate(gids, fallback_bytes=4 * 1024 * 1024):
    total_kb = 0
    for gid in gids:
        clean = _clean_gid(gid)
        if not clean:
            continue
        try:
            idx = dao.get_datatype_by_gid(clean)
            if idx is not None and getattr(idx, "disk_size", None):
                total_kb += int(idx.disk_size)
        except Exception:
            pass
    return int(max(1024, max(total_kb * 1024 * 4, fallback_bytes)))


def _safe_load_posterior_by_gid(displayer, gid):
    if not _has_nonempty_gid(gid):
        return None
    _, dt = _resolve_and_load_datatype(
        displayer, gid, AmortizedPosteriorIndex, AmortizedPosterior, "posterior", required=False
    )
    return dt


def _compute_prior_pdf(prior_1d, grid):
    try:
        vals = np.asarray(grid, dtype=np.float64).reshape(-1, 1)
        lp = np.asarray(prior_1d.log_prob(vals), dtype=np.float64).ravel()
        pdf = np.where(np.isfinite(lp), np.exp(np.clip(lp, -60.0, 60.0)), 0.0)
        if not np.any(pdf > 0.0):
            return None
        return [float(v) if math.isfinite(v) else 0.0 for v in pdf]
    except Exception:
        return None


def _raw_float_1d(arr):
    if arr is None:
        return np.empty(0, dtype=np.float64)
    return np.asarray(arr, dtype=np.float64).ravel()


def _normalize_predictive_summary(raw_ps, x_obs_arr, default_feature_names=None):
    if raw_ps is None:
        return None
    if isinstance(raw_ps, np.ndarray):
        arr = _finite_rows_2d(raw_ps)
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            return None
        raw_ps = {"samples": arr}
    if not isinstance(raw_ps, dict) or not raw_ps:
        return None

    samples = raw_ps.get("samples")
    samples_2d_raw = None
    if samples is not None:
        s_arr = np.asarray(samples, dtype=np.float64)
        if s_arr.ndim == 1:
            s_arr = s_arr[:, None]
        if s_arr.ndim == 2 and s_arr.shape[0] > 0 and s_arr.shape[1] > 0:
            samples_2d_raw = s_arr

    q50_raw = _raw_float_1d(raw_ps.get("q50") if raw_ps.get("q50") is not None else raw_ps.get("median"))
    q05_raw = _raw_float_1d(raw_ps.get("q05"))
    q25_raw = _raw_float_1d(raw_ps.get("q25"))
    q75_raw = _raw_float_1d(raw_ps.get("q75"))
    q95_raw = _raw_float_1d(raw_ps.get("q95"))
    obs_raw = _raw_float_1d(raw_ps.get("observed") if raw_ps.get("observed") is not None else x_obs_arr)

    if samples_2d_raw is not None:
        n_feat = samples_2d_raw.shape[1]
        valid_rows = np.all(np.isfinite(samples_2d_raw), axis=1)
        valid_cols = np.all(np.isfinite(samples_2d_raw), axis=0)
        if np.any(valid_rows):
            samples_clean = samples_2d_raw[valid_rows]
            col_mask = np.ones(n_feat, dtype=bool)
        elif np.any(valid_cols):
            samples_clean = samples_2d_raw
            col_mask = valid_cols
        else:
            samples_clean = None
            col_mask = np.ones(n_feat, dtype=bool)
    else:
        samples_clean = None
        n_feat = int(max(q50_raw.size, q05_raw.size, q95_raw.size))
        if n_feat == 0:
            return None
        col_mask = np.ones(n_feat, dtype=bool)

    if samples_clean is not None and (
        q05_raw.size != n_feat or q50_raw.size != n_feat or q95_raw.size != n_feat
    ):
        q05_full = np.full(n_feat, np.nan, dtype=np.float64)
        q25_full = np.full(n_feat, np.nan, dtype=np.float64)
        q50_full = np.full(n_feat, np.nan, dtype=np.float64)
        q75_full = np.full(n_feat, np.nan, dtype=np.float64)
        q95_full = np.full(n_feat, np.nan, dtype=np.float64)
        if np.any(col_mask):
            qs = np.quantile(samples_clean[:, col_mask], [0.05, 0.25, 0.50, 0.75, 0.95], axis=0)
            q05_full[col_mask], q25_full[col_mask], q50_full[col_mask], q75_full[col_mask], q95_full[col_mask] = qs
    else:
        def _pad(v):
            out = np.full(n_feat, np.nan, dtype=np.float64)
            m = min(n_feat, v.size)
            out[:m] = v[:m]
            return out
        q50_full = _pad(q50_raw)
        q05_full = _pad(q05_raw) if q05_raw.size == n_feat else q50_full
        q25_full = _pad(q25_raw) if q25_raw.size == n_feat else q05_full
        q95_full = _pad(q95_raw) if q95_raw.size == n_feat else q50_full
        q75_full = _pad(q75_raw) if q75_raw.size == n_feat else q95_full

    joint_valid = (
        col_mask
        & np.isfinite(q05_full)
        & np.isfinite(q25_full)
        & np.isfinite(q50_full)
        & np.isfinite(q75_full)
        & np.isfinite(q95_full)
    )
    valid_indices = np.flatnonzero(joint_valid)[:_MAX_PREDICTIVE_FEATURES]
    if valid_indices.size == 0:
        return None

    fnames_all = list(raw_ps.get("feature_names") or default_feature_names or [])
    if len(fnames_all) < n_feat:
        fnames_all.extend("f_{}".format(i) for i in range(len(fnames_all), n_feat))
    fnames = [str(fnames_all[i]) for i in valid_indices]

    violin_samples = None
    if samples_clean is not None:
        sub_s = _even_subsample(samples_clean[:, valid_indices], 300)
        violin_samples = [[float(v) for v in row] for row in sub_s]

    obs_list = [
        _float_or_none(obs_raw[i]) if i < obs_raw.size else None
        for i in valid_indices
    ]

    return {
        "n_features": int(valid_indices.size),
        "feature_names": fnames,
        "observed": obs_list,
        "q05": [float(q05_full[i]) for i in valid_indices],
        "q25": [float(q25_full[i]) for i in valid_indices],
        "q50": [float(q50_full[i]) for i in valid_indices],
        "q75": [float(q75_full[i]) for i in valid_indices],
        "q95": [float(q95_full[i]) for i in valid_indices],
        "samples": violin_samples,
    }


def _find_matching_posterior_for_result(res_dt, project_id=None):
    """Lookup a project-scoped non-invalid ``AmortizedPosterior`` matching ``res_dt`` parameters."""
    res_names = list(getattr(res_dt, "param_names", []) or [])
    if not res_names:
        return None
    eff_project_id = project_id
    if eff_project_id is None:
        res_gid = normalize_uuid_hex(getattr(res_dt, "gid", None))
        if res_gid:
            try:
                res_idx = dao.get_datatype_by_gid(res_gid)
                if res_idx is not None and getattr(res_idx, "parent_operation", None) is not None:
                    eff_project_id = res_idx.parent_operation.fk_launched_in
            except Exception:
                eff_project_id = None
    if eff_project_id is None:
        return None
    try:
        candidates = (
            dao.session.query(AmortizedPosteriorIndex)
            .join(Operation, Operation.id == AmortizedPosteriorIndex.fk_from_operation)
            .outerjoin(
                Links,
                and_(
                    or_(
                        Links.fk_from_datatype == AmortizedPosteriorIndex.id,
                        Links.fk_from_datatype == AmortizedPosteriorIndex.fk_datatype_group,
                    ),
                    Links.fk_to_project == int(eff_project_id),
                ),
            )
            .filter(
                AmortizedPosteriorIndex.invalid == False,
                or_(
                    Operation.fk_launched_in == int(eff_project_id),
                    Links.fk_to_project == int(eff_project_id),
                ),
            )
            .distinct()
            .order_by(AmortizedPosteriorIndex.id.desc())
            .limit(25)
            .all()
        )
    except Exception:
        return None
    for cand in candidates:
        try:
            cand_names = json.loads(cand.param_names or "[]")
        except Exception:
            cand_names = []
        if cand_names == res_names:
            try:
                loaded = h5.load_from_index(cand)
                if isinstance(loaded, AmortizedPosterior):
                    return loaded
            except Exception:
                continue
    return None


# ---------------------------------------------------------------------------
# 1. CdeTrainingLossVisualizer
# ---------------------------------------------------------------------------


class CdeTrainingLossModel(ViewModel):
    posterior = DataTypeGidAttr(
        linked_datatype=AmortizedPosterior,
        required=True,
        label="Amortized Posterior",
        doc="Trained AmortizedPosterior whose training and validation NLL loss curves will be visualized.",
    )


class CdeTrainingLossForm(ABCAdapterForm):
    def __init__(self):
        super(CdeTrainingLossForm, self).__init__()
        self.posterior = TraitDataTypeSelectField(
            CdeTrainingLossModel.posterior,
            name=self.get_input_name(),
            conditions=self.get_filters(),
        )

    @staticmethod
    def get_view_model():
        return CdeTrainingLossModel

    @staticmethod
    def get_required_datatype():
        return AmortizedPosteriorIndex

    @staticmethod
    def get_filters():
        return None

    @staticmethod
    def get_input_name():
        return "posterior"


class CdeTrainingLossVisualizer(ABCDisplayer):
    """Visualize CDE training & validation NLL trajectories, early stopping, and metadata."""

    _ui_name = "CDE Training Loss Visualizer"
    _ui_subsection = "sbi_loss"

    def get_form_class(self):
        return CdeTrainingLossForm

    def get_required_memory_size(self, view_model):
        return _safe_memory_estimate([_safe_gid_attr(view_model, "posterior")])

    @staticmethod
    def _extract_curves(post_dt):
        tmeta = dict(post_dt.training_metadata or {})
        raw_train = tmeta.get("loss_histories")
        raw_val = tmeta.get("val_loss_histories")

        if not raw_train and getattr(post_dt, "loss_history", None) is not None:
            lh = np.asarray(post_dt.loss_history, dtype=np.float64).ravel()
            if lh.size > 0:
                raw_train = [lh.tolist()]
        if not raw_val and getattr(post_dt, "val_loss_history", None) is not None:
            vh = np.asarray(post_dt.val_loss_history, dtype=np.float64).ravel()
            if vh.size > 0:
                raw_val = [vh.tolist()]

        train_curves = []
        for seq in raw_train or []:
            arr = np.asarray(seq, dtype=np.float64).ravel()
            if arr.size > 0:
                train_curves.append([_float_or_none(v) for v in arr])

        val_curves = []
        for seq in raw_val or []:
            arr = np.asarray(seq, dtype=np.float64).ravel()
            if arr.size > 0:
                val_curves.append([_float_or_none(v) for v in arr])

        return train_curves, val_curves

    @staticmethod
    def _mean_curve(curves):
        if not curves:
            return []
        max_len = max(len(c) for c in curves)
        mean_curve = []
        for idx in range(max_len):
            vals = [c[idx] for c in curves if idx < len(c) and c[idx] is not None]
            mean_curve.append(float(sum(vals) / len(vals)) if vals else None)
        return mean_curve

    @classmethod
    def build_payload(cls, post_dt):
        tmeta = dict(post_dt.training_metadata or {})
        est_kw = dict(tmeta.get("estimator_kwargs") or {})
        param_names = [str(p) for p in (post_dt.param_names or [])]
        feature_names = [str(f) for f in (post_dt.feature_names or [])]
        param_dim = int(tmeta.get("param_dim", len(param_names)))
        feature_dim = int(tmeta.get("feature_dim", len(feature_names)))
        latent_dim = int(tmeta.get("latent_dim", est_kw.get("latent_dim", param_dim)))

        train_curves, val_curves = cls._extract_curves(post_dt)
        mean_train = cls._mean_curve(train_curves)
        mean_val = cls._mean_curve(val_curves)

        n_epochs_ran = len(mean_train) if mean_train else len(mean_val)
        epochs = list(range(1, n_epochs_ran + 1))

        # Infer validation epoch indices cleanly
        n_val_pts = len(mean_val)
        if n_val_pts == 0:
            val_epochs = []
        elif n_val_pts == n_epochs_ran:
            val_epochs = list(epochs)
        elif n_epochs_ran > 0:
            eval_every = int(tmeta.get("eval_every", est_kw.get("eval_every", 0)) or 0)
            if eval_every > 0:
                inferred = [e for e in range(1, n_epochs_ran + 1) if e % eval_every == 0 or e == n_epochs_ran]
                val_epochs = inferred if len(inferred) == n_val_pts else [
                    int(round(v)) for v in np.linspace(1, n_epochs_ran, n_val_pts)
                ]
            else:
                val_epochs = [int(round(v)) for v in np.linspace(1, n_epochs_ran, n_val_pts)]
        else:
            val_epochs = list(range(1, n_val_pts + 1))

        best_epoch = None
        best_val_loss = None
        finite_val = [(val_epochs[i], v) for i, v in enumerate(mean_val) if v is not None]
        if finite_val:
            best_epoch, best_val_loss = min(finite_val, key=lambda pair: pair[1])
        else:
            finite_tr = [(epochs[i], v) for i, v in enumerate(mean_train) if v is not None]
            if finite_tr:
                best_epoch, best_val_loss = min(finite_tr, key=lambda pair: pair[1])

        if tmeta.get("best_epoch") is not None:
            try:
                best_epoch = int(tmeta["best_epoch"])
            except (TypeError, ValueError):
                pass

        finite_train_vals = [v for v in mean_train if v is not None]
        finite_val_vals = [v for v in mean_val if v is not None]
        final_train = finite_train_vals[-1] if finite_train_vals else None
        final_val = finite_val_vals[-1] if finite_val_vals else None
        early_stopped = bool(
            best_epoch is not None and n_epochs_ran > 1 and best_epoch < n_epochs_ran and finite_val
        )

        runtime_sec = None
        for key in ("runtime_sec", "training_time_sec", "elapsed_sec", "training_runtime"):
            if tmeta.get(key) is not None:
                runtime_sec = _float_or_none(tmeta.get(key))
                if runtime_sec is not None:
                    break

        n_train = tmeta.get("n_train") if tmeta.get("n_train") is not None else tmeta.get("n_valid")
        has_data = bool(train_curves or val_curves)

        return {
            "has_data": has_data,
            "empty_message": "" if has_data else "No training or validation loss history recorded on this posterior.",
            "estimator_kind": str(post_dt.estimator_kind or "MAF"),
            "ensemble_size": int(post_dt.ensemble_size or max(len(train_curves), 1)),
            "backend_kind": str(post_dt.backend_kind or "cpp"),
            "param_dim": param_dim,
            "feature_dim": feature_dim,
            "latent_dim": latent_dim,
            "n_train": int(n_train) if n_train is not None else None,
            "runtime_sec": runtime_sec,
            "param_names": param_names,
            "feature_names": feature_names[:20],
            "epochs": epochs,
            "val_epochs": val_epochs,
            "train_curves": train_curves,
            "val_curves": val_curves,
            "mean_train_curve": mean_train,
            "mean_val_curve": mean_val,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "final_train_loss": final_train,
            "final_val_loss": final_val,
            "early_stopped": early_stopped,
        }

    def prepare_display_params(self, posterior_gid, is_embedded=False):
        if not _has_nonempty_gid(posterior_gid):
            payload = {"has_data": False, "empty_message": "Select or train an AmortizedPosterior to inspect training loss."}
            return {
                "title": self._ui_name,
                "entity_gid": "",
                "container_id": "sbi-loss-empty",
                "is_embedded": bool(is_embedded),
                "has_data": False,
                "empty_message": payload["empty_message"],
                "payload": payload,
                "payload_json": _safe_json_dumps(payload),
            }

        clean_gid, post_dt = _resolve_and_load_datatype(
            self, posterior_gid, AmortizedPosteriorIndex, AmortizedPosterior, "posterior"
        )

        payload = self.build_payload(post_dt)
        return {
            "title": "{} ({})".format(self._ui_name, payload["estimator_kind"]),
            "entity_gid": clean_gid,
            "container_id": "sbi-loss-{}".format(clean_gid[:8]),
            "is_embedded": bool(is_embedded),
            "has_data": payload["has_data"],
            "empty_message": payload["empty_message"],
            "payload": payload,
            "payload_json": _safe_json_dumps(payload),
        }

    def launch(self, view_model):
        # type: (CdeTrainingLossModel) -> dict
        params = self.prepare_display_params(view_model.posterior, is_embedded=False)
        return self.build_display_result("sbi/loss_view", params)


# ---------------------------------------------------------------------------
# 2. PosteriorPairplotVisualizer
# ---------------------------------------------------------------------------


class PosteriorPairplotModel(ViewModel):
    result = DataTypeGidAttr(
        linked_datatype=PosteriorResult,
        required=True,
        label="Posterior Result",
        doc="PosteriorResult containing posterior draws, MAP, quantiles, and observed features.",
    )
    compare_result = DataTypeGidAttr(
        linked_datatype=PosteriorResult,
        required=False,
        label="Comparison Posterior Result (optional)",
        doc="Optional second PosteriorResult overlaid for multi-recording amortized comparison.",
    )
    posterior = DataTypeGidAttr(
        linked_datatype=AmortizedPosterior,
        required=False,
        label="Amortized Posterior (optional)",
        doc="Optional source AmortizedPosterior used to overlay prior densities on 1D marginals.",
    )


class PosteriorPairplotForm(ABCAdapterForm):
    def __init__(self):
        super(PosteriorPairplotForm, self).__init__()
        self.result = TraitDataTypeSelectField(
            PosteriorPairplotModel.result,
            name=self.get_input_name(),
            conditions=self.get_filters(),
        )
        self.compare_result = TraitDataTypeSelectField(
            PosteriorPairplotModel.compare_result,
            name="compare_result",
        )
        self.posterior = TraitDataTypeSelectField(
            PosteriorPairplotModel.posterior,
            name="posterior",
        )

    @staticmethod
    def get_view_model():
        return PosteriorPairplotModel

    @staticmethod
    def get_required_datatype():
        return PosteriorResultIndex

    @staticmethod
    def get_filters():
        return None

    @staticmethod
    def get_input_name():
        return "result"


class PosteriorPairplotVisualizer(ABCDisplayer):
    """Interactive Canvas + D3 v4 posterior pairplot with HPD bands, MAP/mean crosshairs, and comparison overlay."""

    _ui_name = "Posterior Pairplot Visualizer"
    _ui_subsection = "sbi_pairplot"

    def get_form_class(self):
        return PosteriorPairplotForm

    def get_required_memory_size(self, view_model):
        return _safe_memory_estimate(
            [
                _safe_gid_attr(view_model, "result"),
                _safe_gid_attr(view_model, "compare_result"),
                _safe_gid_attr(view_model, "posterior"),
            ],
            fallback_bytes=8 * 1024 * 1024,
        )

    @staticmethod
    def _extract_point_summaries(res_dt, samples_2d, col_idx=None):
        dim = samples_2d.shape[1]
        index_map = list(col_idx) if col_idx is not None else list(range(dim))

        def _vec(attr_name, fallback):
            raw = getattr(res_dt, attr_name, None)
            if raw is not None:
                arr = np.asarray(raw, dtype=np.float64).ravel()
                if index_map and max(index_map) < arr.size:
                    return [_float_or_none(arr[pos]) for pos in index_map]
            return [_float_or_none(fallback[d]) for d in range(dim)]

        mean_fb = np.mean(samples_2d, axis=0) if samples_2d.shape[0] > 0 else np.zeros(dim)
        std_fb = np.std(samples_2d, axis=0, ddof=1 if samples_2d.shape[0] > 1 else 0) if samples_2d.shape[0] > 0 else np.zeros(dim)
        q05_fb, q50_fb, q95_fb = (
            np.quantile(samples_2d, [0.05, 0.50, 0.95], axis=0)
            if samples_2d.shape[0] > 0
            else (np.zeros(dim), np.zeros(dim), np.zeros(dim))
        )
        lp = getattr(res_dt, "log_prob", None)
        if lp is not None and np.asarray(lp).size == samples_2d.shape[0] and samples_2d.shape[0] > 0:
            lp_arr = np.asarray(lp, dtype=np.float64).ravel()
            lp_masked = np.where(np.isfinite(lp_arr), lp_arr, -np.inf)
            map_fb = samples_2d[int(np.argmax(lp_masked))]
        else:
            map_fb = q50_fb

        return {
            "map": _vec("map_estimate", map_fb),
            "mean": _vec("posterior_mean", mean_fb),
            "std": _vec("posterior_std", std_fb),
            "q05": _vec("posterior_q05", q05_fb),
            "q50": _vec("posterior_q50", q50_fb),
            "q95": _vec("posterior_q95", q95_fb),
        }

    @classmethod
    def build_payload(cls, res_dt, compare_dt=None, posterior_dt=None, predictive_summary=None, project_id=None):
        samples = _finite_rows_2d(getattr(res_dt, "samples", None))
        if samples.shape[0] == 0 or samples.shape[1] == 0:
            return {
                "has_data": False,
                "has_compare": False,
                "compare_warning": "",
                "has_prior": False,
                "has_predictive_summary": False,
                "empty_message": "PosteriorResult contains no finite posterior samples to plot.",
            }

        full_dim = samples.shape[1]
        dim = min(full_dim, _MAX_PAIRPLOT_DIMS)
        samples_view = samples[:, :dim]
        pnames_full = _normalize_param_names(getattr(res_dt, "param_names", None), full_dim)
        pnames = pnames_full[:dim]

        # Align optional comparison result strictly by dimension and parameter name
        cmp_view = None
        cmp_col_idx = None
        compare_warning = ""
        if compare_dt is not None:
            cmp_raw = _finite_rows_2d(getattr(compare_dt, "samples", None))
            if cmp_raw.shape[0] == 0 or cmp_raw.shape[1] == 0:
                compare_warning = "Comparison PosteriorResult contains no finite posterior samples."
            else:
                c_full_dim = int(cmp_raw.shape[1])
                cmp_names = _normalize_param_names(getattr(compare_dt, "param_names", None), c_full_dim)
                if c_full_dim != full_dim:
                    compare_warning = (
                        "Cannot overlay comparison posterior: primary dim={} ({}), comparison dim={} ({})."
                    ).format(full_dim, ", ".join(pnames), c_full_dim, ", ".join(cmp_names[:_MAX_PAIRPLOT_DIMS]))
                elif cmp_names[:dim] == pnames:
                    cmp_col_idx = list(range(dim))
                    cmp_view = cmp_raw[:, cmp_col_idx]
                elif all(name in cmp_names for name in pnames):
                    cmp_col_idx = [cmp_names.index(name) for name in pnames]
                    cmp_view = cmp_raw[:, cmp_col_idx]
                else:
                    compare_warning = (
                        "Cannot overlay comparison posterior: mismatched parameters ({} vs {})."
                    ).format(", ".join(pnames), ", ".join(cmp_names[:dim]))

        # Optional prior overlay from AmortizedPosterior.prior_spec
        prior_marginals = []
        eff_post = (
            posterior_dt
            if posterior_dt is not None
            else _find_matching_posterior_for_result(res_dt, project_id=project_id)
        )
        if eff_post is not None and getattr(eff_post, "prior_spec", None):
            try:
                prior_obj = prior_from_dict(eff_post.prior_spec)
                dim_specs = prior_obj.to_dict().get("dims") or []
                prior_marginals = [prior_from_dict(spec) for spec in dim_specs]
            except Exception:
                prior_marginals = []

        stats_primary = cls._extract_point_summaries(res_dt, samples_view)
        stats_compare = (
            cls._extract_point_summaries(compare_dt, cmp_view, col_idx=cmp_col_idx)
            if cmp_view is not None
            else None
        )

        summary = []
        compare_summary = [] if cmp_view is not None else None
        marginals = []
        has_prior = False

        for d in range(dim):
            col = samples_view[:, d]
            col_sorted = np.sort(col)
            hpd50 = _compute_hpd_interval(col_sorted, 0.50)
            hpd90 = _compute_hpd_interval(col_sorted, 0.90)
            summary.append(
                {
                    "name": pnames[d],
                    "map": stats_primary["map"][d],
                    "mean": stats_primary["mean"][d],
                    "std": stats_primary["std"][d],
                    "q05": stats_primary["q05"][d],
                    "q50": stats_primary["q50"][d],
                    "q95": stats_primary["q95"][d],
                    "hpd50": hpd50,
                    "hpd90": hpd90,
                }
            )

            lo = float(np.min(col))
            hi = float(np.max(col))
            if cmp_view is not None:
                c_col = cmp_view[:, d]
                c_sorted = np.sort(c_col)
                lo = min(lo, float(np.min(c_col)))
                hi = max(hi, float(np.max(c_col)))
                compare_summary.append(
                    {
                        "name": pnames[d],
                        "map": stats_compare["map"][d],
                        "mean": stats_compare["mean"][d],
                        "std": stats_compare["std"][d],
                        "q05": stats_compare["q05"][d],
                        "q50": stats_compare["q50"][d],
                        "q95": stats_compare["q95"][d],
                        "hpd50": _compute_hpd_interval(c_sorted, 0.50),
                        "hpd90": _compute_hpd_interval(c_sorted, 0.90),
                    }
                )

            span = hi - lo
            pad = 0.08 * span if span > 1e-12 else 0.5
            dom_lo, dom_hi = lo - pad, hi + pad
            edges = np.linspace(dom_lo, dom_hi, _MARGINAL_HIST_BINS + 1)
            grid = np.linspace(dom_lo, dom_hi, _MARGINAL_GRID_POINTS)

            kde_pri, hist_pri = _compute_marginal_density(col, edges, grid)
            kde_cmp, hist_cmp = (
                _compute_marginal_density(cmp_view[:, d], edges, grid)
                if cmp_view is not None
                else (None, None)
            )

            prior_pdf = (
                _compute_prior_pdf(prior_marginals[d], grid)
                if d < len(prior_marginals)
                else None
            )
            if prior_pdf is not None:
                has_prior = True

            marginals.append(
                {
                    "domain": [float(dom_lo), float(dom_hi)],
                    "grid": [float(v) for v in grid],
                    "kde": kde_pri,
                    "hist_edges": [float(v) for v in edges],
                    "hist_density": hist_pri,
                    "compare_kde": kde_cmp,
                    "compare_hist_density": hist_cmp,
                    "prior_pdf": prior_pdf,
                }
            )

        # Lower-triangle 2D density contours
        contours = {}
        for row_i in range(dim):
            for col_j in range(row_i):
                x_dom = marginals[col_j]["domain"]
                y_dom = marginals[row_i]["domain"]
                c_pri = _compute_2d_contour_grid(samples_view[:, col_j], samples_view[:, row_i], x_dom, y_dom)
                c_cmp = (
                    _compute_2d_contour_grid(cmp_view[:, col_j], cmp_view[:, row_i], x_dom, y_dom)
                    if cmp_view is not None
                    else None
                )
                if c_pri is not None:
                    c_pri["compare_grid"] = c_cmp["grid"] if c_cmp is not None else None
                    c_pri["compare_level50"] = c_cmp["level50"] if c_cmp is not None else None
                    c_pri["compare_level90"] = c_cmp["level90"] if c_cmp is not None else None
                    contours["{}_{}".format(row_i, col_j)] = c_pri

        scatter_pri = _even_subsample(samples_view, _MAX_SCATTER_POINTS)
        scatter_cmp = _even_subsample(cmp_view, _MAX_SCATTER_POINTS) if cmp_view is not None else None

        x_obs_raw = getattr(res_dt, "x_obs", None)
        x_obs_arr = _finite_1d(x_obs_raw)
        raw_ps = predictive_summary if predictive_summary is not None else getattr(res_dt, "predictive_summary", None)
        eff_fnames = list(getattr(eff_post, "feature_names", []) or []) if eff_post is not None else None
        norm_ps = _normalize_predictive_summary(raw_ps, x_obs_arr, default_feature_names=eff_fnames)

        return {
            "has_data": True,
            "has_compare": cmp_view is not None,
            "compare_warning": compare_warning,
            "has_prior": has_prior,
            "has_predictive_summary": norm_ps is not None,
            "empty_message": "",
            "n_samples_total": int(samples.shape[0]),
            "n_samples_displayed": int(scatter_pri.shape[0]),
            "n_compare_total": int(cmp_view.shape[0]) if cmp_view is not None else 0,
            "param_dim": dim,
            "full_param_dim": full_dim,
            "param_names": pnames,
            "summary": summary,
            "compare_summary": compare_summary,
            "samples": [[float(v) for v in row] for row in scatter_pri],
            "compare_samples": [[float(v) for v in row] for row in scatter_cmp] if scatter_cmp is not None else None,
            "marginals": marginals,
            "contours": contours,
            "x_obs": [float(v) for v in x_obs_arr[:_MAX_PREDICTIVE_FEATURES]] if x_obs_arr.size > 0 else [],
            "predictive_summary": norm_ps,
        }

    def prepare_display_params(
        self,
        result_gid,
        compare_result_gid=None,
        posterior_gid=None,
        predictive_summary=None,
        is_embedded=False,
    ):
        if not _has_nonempty_gid(result_gid):
            payload = {
                "has_data": False,
                "has_compare": False,
                "compare_warning": "",
                "has_prior": False,
                "has_predictive_summary": False,
                "empty_message": "Select or run posterior inference to inspect the pairplot.",
            }
            return {
                "title": self._ui_name,
                "entity_gid": "",
                "compare_gid": "",
                "container_id": "sbi-pairplot-empty",
                "is_embedded": bool(is_embedded),
                "has_data": False,
                "empty_message": payload["empty_message"],
                "payload": payload,
                "payload_json": _safe_json_dumps(payload),
            }

        clean_res, res_dt = _resolve_and_load_datatype(
            self, result_gid, PosteriorResultIndex, PosteriorResult, "result"
        )

        clean_cmp = ""
        cmp_dt = None
        if _has_nonempty_gid(compare_result_gid):
            loaded_cmp_gid, loaded_cmp = _resolve_and_load_datatype(
                self, compare_result_gid, PosteriorResultIndex, PosteriorResult, "compare_result", required=False
            )
            if loaded_cmp_gid and loaded_cmp_gid != clean_res:
                clean_cmp = loaded_cmp_gid
                cmp_dt = loaded_cmp

        post_dt = _safe_load_posterior_by_gid(self, posterior_gid)
        payload = self.build_payload(
            res_dt,
            compare_dt=cmp_dt,
            posterior_dt=post_dt,
            predictive_summary=predictive_summary,
            project_id=getattr(self, "current_project_id", None),
        )
        return {
            "title": self._ui_name,
            "entity_gid": clean_res,
            "compare_gid": clean_cmp or "",
            "container_id": "sbi-pairplot-{}".format(clean_res[:8]),
            "is_embedded": bool(is_embedded),
            "has_data": payload["has_data"],
            "empty_message": payload["empty_message"],
            "payload": payload,
            "payload_json": _safe_json_dumps(payload),
        }

    def launch(self, view_model):
        # type: (PosteriorPairplotModel) -> dict
        params = self.prepare_display_params(
            view_model.result,
            compare_result_gid=_safe_gid_attr(view_model, "compare_result"),
            posterior_gid=_safe_gid_attr(view_model, "posterior"),
            is_embedded=False,
        )
        return self.build_display_result("sbi/pairplot_view", params)


# ---------------------------------------------------------------------------
# 3. PosteriorCalibrationDashboard
# ---------------------------------------------------------------------------


class PosteriorCalibrationDashboardModel(ViewModel):
    report = DataTypeGidAttr(
        linked_datatype=PosteriorCalibrationReport,
        required=True,
        label="Posterior Calibration Report",
        doc="PosteriorCalibrationReport containing SBC ranks, HPD/central coverage, shrinkage, z-scores, and KS p-values.",
    )


class PosteriorCalibrationDashboardForm(ABCAdapterForm):
    def __init__(self):
        super(PosteriorCalibrationDashboardForm, self).__init__()
        self.report = TraitDataTypeSelectField(
            PosteriorCalibrationDashboardModel.report,
            name=self.get_input_name(),
            conditions=self.get_filters(),
        )

    @staticmethod
    def get_view_model():
        return PosteriorCalibrationDashboardModel

    @staticmethod
    def get_required_datatype():
        return PosteriorCalibrationReportIndex

    @staticmethod
    def get_filters():
        return None

    @staticmethod
    def get_input_name():
        return "report"


class PosteriorCalibrationDashboard(ABCDisplayer):
    """4-panel D3 v4 calibration trust dashboard (SBC ECDF, Coverage/TARP, Contraction/Recovery, Cards)."""

    _ui_name = "Posterior Calibration Dashboard"
    _ui_subsection = "sbi_calibration"

    def get_form_class(self):
        return PosteriorCalibrationDashboardForm

    def get_required_memory_size(self, view_model):
        return _safe_memory_estimate([_safe_gid_attr(view_model, "report")])

    @classmethod
    def build_payload(cls, report_dt):
        ranks_raw = getattr(report_dt, "sbc_ranks", None)
        ranks = _finite_rows_2d(ranks_raw)
        n_samp = int(getattr(report_dt, "n_posterior_samples", 0) or 0)
        n_cal = int(getattr(report_dt, "n_calibration", 0) or ranks.shape[0])

        levels_raw = _raw_float_1d(getattr(report_dt, "coverage_levels", None))
        hpd_raw = _raw_float_1d(getattr(report_dt, "hpd_coverage", None))
        if levels_raw.size > 0 and hpd_raw.size == levels_raw.size:
            cov_mask = np.isfinite(levels_raw) & np.isfinite(hpd_raw)
            levels = levels_raw[cov_mask]
            hpd_cov = hpd_raw[cov_mask]
        else:
            cov_mask = np.isfinite(levels_raw)
            levels = levels_raw[cov_mask]
            hpd_cov = hpd_raw[np.isfinite(hpd_raw)]

        ks_p_raw = _raw_float_1d(getattr(report_dt, "ks_pvalues", None))
        sh_raw_in = getattr(report_dt, "shrinkage", None)
        zs_raw_in = getattr(report_dt, "zscore", None)
        sh_arr = np.asarray(sh_raw_in, dtype=np.float64) if sh_raw_in is not None else np.empty((0, 0), dtype=np.float64)
        zs_arr = np.asarray(zs_raw_in, dtype=np.float64) if zs_raw_in is not None else np.empty((0, 0), dtype=np.float64)
        if sh_arr.ndim == 1 and sh_arr.size > 0:
            sh_arr = sh_arr[:, None]
        if zs_arr.ndim == 1 and zs_arr.size > 0:
            zs_arr = zs_arr[:, None]
        if sh_arr.ndim != 2:
            sh_arr = np.empty((0, 0), dtype=np.float64)
        if zs_arr.ndim != 2:
            zs_arr = np.empty((0, 0), dtype=np.float64)

        dim = int(
            max(
                ranks.shape[1] if ranks.ndim == 2 else 0,
                sh_arr.shape[1],
                zs_arr.shape[1],
                ks_p_raw.size,
                len(getattr(report_dt, "param_names", []) or []),
            )
        )
        if dim == 0 or (
            ranks.shape[0] == 0
            and levels.size == 0
            and not (sh_arr.size > 0 and np.any(np.isfinite(sh_arr)))
            and not (zs_arr.size > 0 and np.any(np.isfinite(zs_arr)))
        ):
            return {
                "has_data": False,
                "empty_message": "PosteriorCalibrationReport contains no calibration diagnostics.",
            }

        pnames = _normalize_param_names(getattr(report_dt, "param_names", None), dim)

        # Panel 1: SBC Rank ECDF vs 95% uniform KS band
        t_grid = np.linspace(0.0, 1.0, 51)
        eff_n_cal = max(1, ranks.shape[0] if ranks.shape[0] > 0 else n_cal)
        ks_eps = 1.3581 / math.sqrt(float(eff_n_cal))
        band_low = [float(max(0.0, t - ks_eps)) for t in t_grid]
        band_high = [float(min(1.0, t + ks_eps)) for t in t_grid]

        ecdf_curves = []
        if ranks.shape[0] > 0:
            denom = float(max(1, n_samp) + 1)
            u = (ranks + 0.5) / denom
            for d in range(min(dim, u.shape[1])):
                u_d = u[:, d]
                ecdf_vals = [float(np.mean(u_d <= t)) for t in t_grid]
                kp = _float_or_none(ks_p_raw[d]) if d < ks_p_raw.size else None
                ecdf_curves.append({"name": pnames[d], "ks_p": kp, "ecdf": ecdf_vals})

        # Panel 2: Empirical vs Nominal Coverage (+ Joint HPD / TARP curve)
        nominal_grid = np.linspace(0.05, 0.95, 19)
        central_per_param = []
        central_mean = []
        if ranks.shape[0] > 0 and n_samp > 0:
            q = (ranks + 0.5) / float(n_samp + 1)
            for d in range(min(dim, q.shape[1])):
                central_per_param.append([float(np.mean(np.abs(q[:, d] - 0.5) <= 0.5 * a)) for a in nominal_grid])
            central_mean = [
                float(np.mean([central_per_param[d][i] for d in range(len(central_per_param))]))
                for i in range(nominal_grid.size)
            ]

        cc_raw = getattr(report_dt, "central_coverage", None)
        stored_central_mean = []
        if cc_raw is not None:
            cc_arr = np.asarray(cc_raw, dtype=np.float64)
            if cc_arr.ndim == 2 and cc_arr.shape[0] > 0:
                if cov_mask.size == cc_arr.shape[0] and np.any(cov_mask):
                    cc_arr = cc_arr[cov_mask]
                cc_means = []
                for row in cc_arr:
                    row_fin = row[np.isfinite(row)]
                    cc_means.append(float(np.mean(row_fin)) if row_fin.size > 0 else None)
                stored_central_mean = cc_means
            elif cc_arr.ndim == 1:
                if cov_mask.size == cc_arr.size and np.any(cov_mask):
                    cc_arr = cc_arr[cov_mask]
                stored_central_mean = [_float_or_none(v) for v in cc_arr]

        # TARP / Joint coverage curve: prefer explicit tarp_coverage if present, else stored HPD levels
        tarp_raw = getattr(report_dt, "tarp_coverage", None)
        if tarp_raw is not None:
            tarp_arr = np.asarray(tarp_raw, dtype=np.float64).ravel()
            if levels_raw.size > 0 and tarp_arr.size == levels_raw.size:
                t_mask = np.isfinite(levels_raw) & np.isfinite(tarp_arr)
                tarp_levels = [float(v) for v in levels_raw[t_mask]]
                tarp_cov = [float(v) for v in tarp_arr[t_mask]]
            else:
                tarp_levels = []
                tarp_cov = []
        elif levels.size > 0 and hpd_cov.size == levels.size:
            tarp_levels = [float(v) for v in levels]
            tarp_cov = [_float_or_none(v) for v in hpd_cov]
        else:
            tarp_levels = []
            tarp_cov = []

        ci_low = [float(max(0.0, a - 1.96 * math.sqrt(a * (1.0 - a) / eff_n_cal))) for a in nominal_grid]
        ci_high = [float(min(1.0, a + 1.96 * math.sqrt(a * (1.0 - a) / eff_n_cal))) for a in nominal_grid]

        # Panel 3: Contraction vs Recovery (Shrinkage, |z-score|, R^2, NRMSE) using aligned finite masks
        per_param = []
        scatter_points = []
        n_sh = sh_arr.shape[0]
        n_zs = zs_arr.shape[0]
        n_both = min(n_sh, n_zs)
        max_pts_per_param = max(10, _MAX_CALIBRATION_SCATTER // max(1, dim))

        for d in range(dim):
            sh_d_raw = sh_arr[:, d] if (n_sh > 0 and d < sh_arr.shape[1]) else np.empty(0, dtype=np.float64)
            zs_d_raw = zs_arr[:, d] if (n_zs > 0 and d < zs_arr.shape[1]) else np.empty(0, dtype=np.float64)
            sh_d = sh_d_raw[np.isfinite(sh_d_raw)]
            zs_d = zs_d_raw[np.isfinite(zs_d_raw)]
            mean_sh = float(np.mean(sh_d)) if sh_d.size > 0 else None
            med_abs_z = float(np.median(np.abs(zs_d))) if zs_d.size > 0 else None
            mean_z = float(np.mean(zs_d)) if zs_d.size > 0 else None

            if n_both > 0 and d < sh_arr.shape[1] and d < zs_arr.shape[1]:
                sh_slice = sh_arr[:n_both, d]
                zs_slice = zs_arr[:n_both, d]
                joint_d = np.isfinite(sh_slice) & np.isfinite(zs_slice)
                sh_b = sh_slice[joint_d]
                zs_b = zs_slice[joint_d]
                if sh_b.size > 0:
                    rel_mse = float(np.mean((zs_b ** 2) * np.maximum(0.0, 1.0 - sh_b)))
                    nrmse = math.sqrt(max(0.0, rel_mse))
                    r2 = 1.0 - rel_mse
                    sub_idx = np.linspace(0, sh_b.size - 1, min(int(sh_b.size), max_pts_per_param), dtype=np.int64)
                    for idx in sub_idx:
                        scatter_points.append(
                            {
                                "param_idx": d,
                                "param_name": pnames[d],
                                "shrinkage": float(sh_b[idx]),
                                "abs_z": float(abs(zs_b[idx])),
                            }
                        )
                else:
                    nrmse = None
                    r2 = None
            else:
                nrmse = None
                r2 = None

            ks_p = _float_or_none(ks_p_raw[d]) if d < ks_p_raw.size else None
            per_param.append(
                {
                    "name": pnames[d],
                    "mean_shrinkage": _float_or_none(mean_sh),
                    "median_abs_z": _float_or_none(med_abs_z),
                    "mean_z": _float_or_none(mean_z),
                    "r2": _float_or_none(r2),
                    "nrmse": _float_or_none(nrmse),
                    "ks_pvalue": ks_p,
                }
            )

        # Panel 4: Diagnostic Summary Cards
        valid_ks = [p["ks_pvalue"] for p in per_param if p["ks_pvalue"] is not None]
        min_ks = min(valid_ks) if valid_ks else None
        valid_sh = [p["mean_shrinkage"] for p in per_param if p["mean_shrinkage"] is not None]
        mean_shrinkage_all = float(sum(valid_sh) / len(valid_sh)) if valid_sh else None
        valid_z = [p["median_abs_z"] for p in per_param if p["median_abs_z"] is not None]
        med_abs_z_all = float(np.median(valid_z)) if valid_z else None
        valid_r2 = [p["r2"] for p in per_param if p["r2"] is not None]
        mean_r2_all = float(sum(valid_r2) / len(valid_r2)) if valid_r2 else None
        valid_nrmse = [p["nrmse"] for p in per_param if p["nrmse"] is not None]
        mean_nrmse_all = float(sum(valid_nrmse) / len(valid_nrmse)) if valid_nrmse else None

        cov_errors = []
        if levels.size > 0 and hpd_cov.size == levels.size:
            cov_errors.extend(abs(float(hpd_cov[i]) - float(levels[i])) for i in range(levels.size))
        if levels.size > 0 and len(stored_central_mean) == levels.size:
            for i in range(levels.size):
                if stored_central_mean[i] is not None:
                    cov_errors.append(abs(float(stored_central_mean[i]) - float(levels[i])))
        max_cov_error = max(cov_errors) if cov_errors else None

        checks = [
            {
                "label": "Min SBC KS p-value",
                "value": "{:.3g}".format(min_ks) if min_ks is not None else "N/A",
                "threshold": ">= 0.05",
                "status": "pass" if (min_ks is not None and min_ks >= 0.05) else ("warn" if min_ks is not None else "na"),
            },
            {
                "label": "Max Coverage Error",
                "value": "{:.3f}".format(max_cov_error) if max_cov_error is not None else "N/A",
                "threshold": "<= 0.15",
                "status": (
                    "pass"
                    if (max_cov_error is not None and max_cov_error <= 0.15)
                    else ("warn" if max_cov_error is not None else "na")
                ),
            },
            {
                "label": "Mean Shrinkage",
                "value": "{:.3f}".format(mean_shrinkage_all) if mean_shrinkage_all is not None else "N/A",
                "threshold": ">= 0.25",
                "status": (
                    "pass"
                    if (mean_shrinkage_all is not None and mean_shrinkage_all >= 0.25)
                    else ("warn" if mean_shrinkage_all is not None else "na")
                ),
            },
            {
                "label": "Median |z-score|",
                "value": "{:.3f}".format(med_abs_z_all) if med_abs_z_all is not None else "N/A",
                "threshold": "<= 2.0",
                "status": (
                    "pass"
                    if (med_abs_z_all is not None and med_abs_z_all <= 2.0)
                    else ("fail" if med_abs_z_all is not None else "na")
                ),
            },
            {
                "label": "Mean Recovery R²",
                "value": "{:.3f}".format(mean_r2_all) if mean_r2_all is not None else "N/A",
                "threshold": ">= 0.20",
                "status": (
                    "pass"
                    if (mean_r2_all is not None and mean_r2_all >= 0.20)
                    else ("warn" if mean_r2_all is not None else "na")
                ),
            },
            {
                "label": "Mean Prior-NRMSE",
                "value": "{:.3f}".format(mean_nrmse_all) if mean_nrmse_all is not None else "N/A",
                "threshold": "<= 0.90",
                "status": (
                    "pass"
                    if (mean_nrmse_all is not None and mean_nrmse_all <= 0.90)
                    else ("warn" if mean_nrmse_all is not None else "na")
                ),
            },
        ]
        if any(c["status"] == "fail" for c in checks):
            overall_status = "FAIL"
        elif any(c["status"] == "warn" for c in checks):
            overall_status = "WARN"
        elif all(c["status"] == "na" for c in checks):
            overall_status = "N/A"
        else:
            overall_status = "PASS"

        return {
            "has_data": True,
            "empty_message": "",
            "n_calibration": int(n_cal),
            "n_posterior_samples": int(n_samp),
            "param_dim": dim,
            "param_names": pnames,
            "ks_pvalues": [p["ks_pvalue"] for p in per_param],
            "sbc_ecdf": {
                "t_grid": [float(v) for v in t_grid],
                "band_low": band_low,
                "band_high": band_high,
                "ks_epsilon_95": float(ks_eps),
                "curves": ecdf_curves,
            },
            "coverage": {
                "nominal_grid": [float(v) for v in nominal_grid],
                "ideal": [float(v) for v in nominal_grid],
                "central_mean": central_mean,
                "central_per_param": central_per_param,
                "stored_levels": [float(v) for v in levels],
                "stored_hpd": [_float_or_none(v) for v in hpd_cov],
                "stored_central_mean": stored_central_mean,
                "tarp_levels": tarp_levels,
                "tarp_coverage": tarp_cov,
                "ci_low": ci_low,
                "ci_high": ci_high,
            },
            "contraction_recovery": {
                "per_param": per_param,
                "scatter_points": scatter_points,
            },
            "summary_cards": {
                "overall_status": overall_status,
                "min_ks_pvalue": min_ks,
                "mean_shrinkage": mean_shrinkage_all,
                "median_abs_z": med_abs_z_all,
                "mean_r2": mean_r2_all,
                "mean_nrmse": mean_nrmse_all,
                "max_coverage_error": max_cov_error,
                "checks": checks,
            },
        }

    def prepare_display_params(self, report_gid, is_embedded=False):
        if not _has_nonempty_gid(report_gid):
            payload = {
                "has_data": False,
                "empty_message": "Select or run posterior calibration to view the 4-panel trust dashboard.",
            }
            return {
                "title": self._ui_name,
                "entity_gid": "",
                "container_id": "sbi-calibration-empty",
                "is_embedded": bool(is_embedded),
                "has_data": False,
                "empty_message": payload["empty_message"],
                "payload": payload,
                "payload_json": _safe_json_dumps(payload),
            }

        clean_gid, report_dt = _resolve_and_load_datatype(
            self, report_gid, PosteriorCalibrationReportIndex, PosteriorCalibrationReport, "report"
        )

        payload = self.build_payload(report_dt)
        return {
            "title": self._ui_name,
            "entity_gid": clean_gid,
            "container_id": "sbi-calibration-{}".format(clean_gid[:8]),
            "is_embedded": bool(is_embedded),
            "has_data": payload["has_data"],
            "empty_message": payload["empty_message"],
            "payload": payload,
            "payload_json": _safe_json_dumps(payload),
        }

    def launch(self, view_model):
        # type: (PosteriorCalibrationDashboardModel) -> dict
        params = self.prepare_display_params(view_model.report, is_embedded=False)
        return self.build_display_result("sbi/calibration_view", params)


# ---------------------------------------------------------------------------
# 4. ActiveSubspaceVisualizer
# ---------------------------------------------------------------------------


class ActiveSubspaceModel(ViewModel):
    result = DataTypeGidAttr(
        linked_datatype=PosteriorResult,
        required=True,
        label="Posterior Result",
        doc="PosteriorResult carrying active_eigenvalues and active_eigenvectors.",
    )
    posterior = DataTypeGidAttr(
        linked_datatype=AmortizedPosterior,
        required=False,
        label="Amortized Posterior (optional)",
        doc="Optional source AmortizedPosterior providing estimator metadata.",
    )


class ActiveSubspaceForm(ABCAdapterForm):
    def __init__(self):
        super(ActiveSubspaceForm, self).__init__()
        self.result = TraitDataTypeSelectField(
            ActiveSubspaceModel.result,
            name=self.get_input_name(),
            conditions=self.get_filters(),
        )
        self.posterior = TraitDataTypeSelectField(
            ActiveSubspaceModel.posterior,
            name="posterior",
        )

    @staticmethod
    def get_view_model():
        return ActiveSubspaceModel

    @staticmethod
    def get_required_datatype():
        return PosteriorResultIndex

    @staticmethod
    def get_filters():
        return None

    @staticmethod
    def get_input_name():
        return "result"


class ActiveSubspaceVisualizer(ABCDisplayer):
    """Visualize active-subspace eigenvalue spectrum (stiff vs sloppy) and eigenvector loading heatmap."""

    _ui_name = "Active Subspace Visualizer"
    _ui_subsection = "sbi_subspace"

    def get_form_class(self):
        return ActiveSubspaceForm

    def get_required_memory_size(self, view_model):
        return _safe_memory_estimate(
            [
                _safe_gid_attr(view_model, "result"),
                _safe_gid_attr(view_model, "posterior"),
            ]
        )

    @classmethod
    def build_payload(cls, res_dt, posterior_dt=None):
        est_info = None
        if posterior_dt is not None:
            est_info = {
                "estimator_kind": str(posterior_dt.estimator_kind or "MAF"),
                "ensemble_size": int(posterior_dt.ensemble_size or 1),
                "backend_kind": str(posterior_dt.backend_kind or "cpp"),
            }

        evals_raw = getattr(res_dt, "active_eigenvalues", None)
        evecs_raw = getattr(res_dt, "active_eigenvectors", None)
        evals_arr = _raw_float_1d(evals_raw)
        evecs_arr = np.asarray(evecs_raw, dtype=np.float64) if evecs_raw is not None else np.empty((0, 0), dtype=np.float64)
        if evecs_arr.ndim == 1 and evecs_arr.size > 0:
            evecs_arr = evecs_arr.reshape(-1, 1)

        pnames_raw = list(getattr(res_dt, "param_names", None) or [])
        if not pnames_raw and posterior_dt is not None:
            pnames_raw = list(getattr(posterior_dt, "param_names", None) or [])

        valid_modes_mask = np.empty(0, dtype=bool)
        if evals_arr.size > 0 and evecs_arr.ndim == 2 and evecs_arr.shape[0] > 0 and evecs_arr.shape[1] > 0:
            n_m = min(evals_arr.size, evecs_arr.shape[1])
            valid_modes_mask = np.isfinite(evals_arr[:n_m]) & np.all(np.isfinite(evecs_arr[:, :n_m]), axis=0)
            evals = evals_arr[:n_m][valid_modes_mask]
            evecs = evecs_arr[:, :n_m][:, valid_modes_mask]
        else:
            evals = np.empty(0, dtype=np.float64)
            evecs = np.empty((0, 0), dtype=np.float64)

        if evals.size == 0 or evecs.shape[0] == 0 or evecs.shape[1] == 0:
            dim_hint = len(pnames_raw)
            return {
                "has_data": True,
                "has_active_subspace": False,
                "empty_message": (
                    "Active subspace was not computed for this PosteriorResult. "
                    "Re-run InferPosteriorAdapter with 'Compute active subspace' enabled."
                ),
                "param_dim": dim_hint,
                "param_names": _normalize_param_names(pnames_raw, dim_hint),
                "eigenvalues": [],
                "explained_variance_ratio": [],
                "cumulative_variance": [],
                "eigenvectors": [],
                "activity_scores": [],
                "condition_number": None,
                "stiff_count": 0,
                "sloppy_count": 0,
                "modes": [],
                "estimator_info": est_info,
            }

        n_modes = evals.size
        n_params = evecs.shape[0]
        evals = np.maximum(0.0, evals)

        # Enforce descending eigenvalue sort
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]

        pnames = _normalize_param_names(pnames_raw, n_params)
        total_eval = float(np.sum(evals))
        if total_eval > 0.0:
            var_ratio = evals / total_eval
        else:
            var_ratio = np.zeros_like(evals)
        cum_var = np.cumsum(var_ratio)

        # Constantine activity scores: sum_k lambda_k * W_{p, k}^2
        activity_raw = np.sum((evecs ** 2) * evals[None, :], axis=1)
        act_sum = float(np.sum(activity_raw))
        activity_norm = (activity_raw / act_sum) if act_sum > 0.0 else activity_raw

        max_ev = float(evals[0]) if evals.size > 0 else 0.0
        min_pos_ev = float(evals[-1]) if evals.size > 0 else 0.0
        cond_num = (max_ev / min_pos_ev) if (max_ev > 0.0 and min_pos_ev > 1e-12) else None

        modes = []
        stiff_count = 0
        sloppy_count = 0
        for k in range(n_modes):
            is_stiff = max_ev > 0.0 and (float(evals[k]) >= 0.05 * max_ev or k == 0)
            if is_stiff:
                stiff_count += 1
            else:
                sloppy_count += 1
            modes.append(
                {
                    "index": k,
                    "label": "Mode {}".format(k + 1),
                    "eigenvalue": float(evals[k]),
                    "variance_ratio": float(var_ratio[k]),
                    "cumulative_ratio": float(cum_var[k]),
                    "regime": "stiff" if is_stiff else "sloppy",
                }
            )

        return {
            "has_data": True,
            "has_active_subspace": True,
            "empty_message": "",
            "param_dim": n_params,
            "n_modes": n_modes,
            "param_names": pnames,
            "eigenvalues": [float(v) for v in evals],
            "explained_variance_ratio": [float(v) for v in var_ratio],
            "cumulative_variance": [float(v) for v in cum_var],
            "eigenvectors": [[float(evecs[r, c]) for c in range(n_modes)] for r in range(n_params)],
            "activity_scores": [float(v) for v in activity_norm],
            "condition_number": _float_or_none(cond_num),
            "stiff_count": stiff_count,
            "sloppy_count": sloppy_count,
            "modes": modes,
            "estimator_info": est_info,
        }

    def prepare_display_params(self, result_gid, posterior_gid=None, is_embedded=False):
        if not _has_nonempty_gid(result_gid):
            payload = {
                "has_data": False,
                "has_active_subspace": False,
                "empty_message": "Select or run posterior inference to inspect the active subspace.",
            }
            return {
                "title": self._ui_name,
                "entity_gid": "",
                "posterior_gid": "",
                "container_id": "sbi-subspace-empty",
                "is_embedded": bool(is_embedded),
                "has_data": False,
                "has_active_subspace": False,
                "empty_message": payload["empty_message"],
                "payload": payload,
                "payload_json": _safe_json_dumps(payload),
            }

        clean_res, res_dt = _resolve_and_load_datatype(
            self, result_gid, PosteriorResultIndex, PosteriorResult, "result"
        )
        clean_post = _clean_gid(posterior_gid) if _has_nonempty_gid(posterior_gid) else ""
        post_dt = _safe_load_posterior_by_gid(self, posterior_gid)
        payload = self.build_payload(res_dt, posterior_dt=post_dt)
        return {
            "title": self._ui_name,
            "entity_gid": clean_res,
            "posterior_gid": clean_post or "",
            "container_id": "sbi-subspace-{}".format(clean_res[:8]),
            "is_embedded": bool(is_embedded),
            "has_data": payload["has_data"],
            "has_active_subspace": payload["has_active_subspace"],
            "empty_message": payload["empty_message"],
            "payload": payload,
            "payload_json": _safe_json_dumps(payload),
        }

    def launch(self, view_model):
        # type: (ActiveSubspaceModel) -> dict
        params = self.prepare_display_params(
            view_model.result,
            posterior_gid=_safe_gid_attr(view_model, "posterior"),
            is_embedded=False,
        )
        return self.build_display_result("sbi/subspace_view", params)
