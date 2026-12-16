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
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""
Standalone scientific datatypes for Simulation-Based Inference (SBI) and
Conditional Density Estimation (CDE).

Provides ``SimulationBank``, ``AmortizedPosterior``,
``PosteriorCalibrationReport``, and ``PosteriorResult`` with standalone
``.save(path)`` and ``.from_file(path)`` supporting ``.npz`` (zero extra
dependencies) and ``.h5`` / ``.hdf5`` (delegating to ``tvb.core.neocom.h5``
when registered in ``tvb_framework``, or using ``h5py`` directly via
``tvb.basic.readers.H5PY_SUPPORT``).
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import uuid

import numpy as np

from tvb.basic.neotraits.api import (
    Attr,
    HasTraits,
    Int,
    List,
    NArray,
    narray_summary_info,
)
from tvb.basic.neotraits.ex import TraitTypeError

__all__ = [
    "SimulationBank",
    "AmortizedPosterior",
    "PosteriorCalibrationReport",
    "PosteriorResult",
]

_FORMAT_VERSION = 1
_H5_ATTR_MAX_BYTES = 48000


class _FloatNArray(NArray):
    """``NArray`` subclass preserving ``float32`` or ``float64`` without widening."""

    def __init__(self, default_dtype=np.float64, **kwargs):
        super().__init__(dtype=default_dtype, **kwargs)
        self.dtype = np.dtype(default_dtype)

    def _validate_set(self, instance, value):
        value = Attr._validate_set(self, instance, value)
        if value is None:
            return None
        arr = np.asarray(value)
        if arr.dtype == np.float32 or arr.dtype == np.float64:
            return arr
        if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer):
            return arr.astype(self.dtype, copy=False)
        raise TraitTypeError(
            f"cannot assign array of dtype {arr.dtype} to floating trait", attr=self
        )


class _NumericNArray(NArray):
    """``NArray`` subclass preserving integer (``int64``/``int32``) or floating dtypes."""

    def _validate_set(self, instance, value):
        value = Attr._validate_set(self, instance, value)
        if value is None:
            return None
        arr = np.asarray(value)
        if np.issubdtype(arr.dtype, np.integer):
            return arr.astype(np.int64, copy=False) if arr.dtype != np.int64 else arr
        if np.issubdtype(arr.dtype, np.floating):
            return arr
        raise TraitTypeError(
            f"cannot assign array of dtype {arr.dtype} to numeric trait", attr=self
        )


class _MaskNArray(NArray):
    """``NArray`` subclass accepting ``bool`` or ``{0, 1}`` ``uint8``/int masks."""

    def __init__(self, **kwargs):
        kwargs.setdefault("dtype", bool)
        super().__init__(**kwargs)
        self.dtype = np.dtype(bool)

    def _validate_set(self, instance, value):
        if value is None:
            return Attr._validate_set(self, instance, None)
        arr = np.asarray(value)
        if arr.dtype == np.bool_:
            return Attr._validate_set(self, instance, arr)
        if np.issubdtype(arr.dtype, np.integer):
            return Attr._validate_set(self, instance, arr.astype(bool))
        raise TraitTypeError(
            f"cannot assign array of dtype {arr.dtype} to boolean mask trait", attr=self
        )


class _ByteNArray(NArray):
    """``NArray`` subclass storing raw byte blobs as contiguous 1D ``np.uint8``."""

    def __init__(self, **kwargs):
        kwargs.setdefault("dtype", np.uint8)
        super().__init__(**kwargs)
        # NArray.__init__ widens integer dtypes to int64; restore uint8.
        self.dtype = np.dtype(np.uint8)

    def _validate_set(self, instance, value):
        if value is None:
            return Attr._validate_set(self, instance, None)
        if isinstance(value, (bytes, bytearray, memoryview)):
            arr = np.frombuffer(value, dtype=np.uint8).copy()
            return arr
        arr = np.asarray(value)
        if arr.dtype == np.uint8:
            return np.ascontiguousarray(arr, dtype=np.uint8).ravel()
        if np.issubdtype(arr.dtype, np.integer):
            if arr.size > 0 and (int(np.min(arr)) < 0 or int(np.max(arr)) > 255):
                raise TraitTypeError("byte values must be in [0, 255]", attr=self)
            return np.ascontiguousarray(arr, dtype=np.uint8).ravel()
        raise TraitTypeError(
            f"cannot assign array of dtype {arr.dtype} to uint8 blob trait", attr=self
        )


def _json_sanitize(obj):
    """Convert NumPy scalars/arrays/UUIDs/tuples inside metadata to JSON types."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, uuid.UUID):
        return str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    return str(obj)


def _decode_h5_str(val):
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8")
    return str(val)


def _try_neocom_h5(cls):
    """Return ``(neocom_h5, h5_class_or_sentinel)`` when a dedicated ``tvb_framework`` H5 class is registered."""
    try:
        from tvb.core.neocom import h5 as neocom_h5

        base_h5 = getattr(neocom_h5, "H5File", None)
        if cls is _InferenceDataType:
            for sub in _DATATYPE_REGISTRY.values():
                sub_h5 = neocom_h5.REGISTRY.get_h5file_for_datatype(sub)
                if sub_h5 is not None and sub_h5 is not base_h5:
                    return neocom_h5, _InferenceDataType
            return None, None
        h5_cls = neocom_h5.REGISTRY.get_h5file_for_datatype(cls)
        if h5_cls is not None and h5_cls is not base_h5:
            return neocom_h5, h5_cls
    except Exception:
        pass
    return None, None


def _resolve_neocom_cls_name(written_by_raw) -> str:
    s = _decode_h5_str(written_by_raw).strip()
    leaf = s.rsplit(".", 1)[-1]
    if leaf in _DATATYPE_REGISTRY:
        return leaf
    for suffix in ("H5File", "H5"):
        if leaf.endswith(suffix):
            cand = leaf[: -len(suffix)]
            if cand in _DATATYPE_REGISTRY:
                return cand
    return leaf


def _decode_h5_attr_value(val):
    if isinstance(val, (bytes, np.bytes_, str)):
        s = _decode_h5_str(val)
        try:
            return json.loads(s)
        except Exception:
            return s
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return float(val)
    return val


class _InferenceDataType(HasTraits):
    """Shared standalone ``.save(path)`` / ``.from_file(path)`` mixin for SBI datatypes."""

    def __deepcopy__(self, memodict=None):
        memo = {} if memodict is None else memodict
        copied = super().__deepcopy__(memo)
        for name in type(self).declarative_attrs:
            val = getattr(self, name, None)
            if isinstance(val, (dict, list, tuple)):
                setattr(copied, name, copy.deepcopy(val, memo))
            elif isinstance(val, np.ndarray):
                setattr(copied, name, val.copy())
        return copied

    @classmethod
    def _array_trait_names(cls):
        names = []
        for name in cls.declarative_attrs:
            attr = getattr(cls, name, None)
            if isinstance(attr, NArray):
                names.append(name)
        return names

    @classmethod
    def _meta_trait_names(cls):
        arr_set = set(cls._array_trait_names())
        return [n for n in cls.declarative_attrs if n not in arr_set and n != "gid"]

    def _collect_metadata_dict(self):
        meta = {
            "_cls_name": type(self).__name__,
            "_format_version": _FORMAT_VERSION,
            "gid": str(self.gid),
        }
        for name in self._meta_trait_names():
            val = getattr(self, name)
            attr = getattr(type(self), name, None)
            if isinstance(attr, List) and isinstance(val, tuple):
                val = list(val)
            meta[name] = _json_sanitize(val)
        return meta

    def save(self, path):
        """Persist this datatype to ``.npz`` or ``.h5`` / ``.hdf5``."""
        p = Path(os.fspath(path))
        ext = p.suffix.lower()
        p.parent.mkdir(parents=True, exist_ok=True)

        if ext == ".npz":
            payload = {
                "_metadata_json": np.array(json.dumps(self._collect_metadata_dict()))
            }
            for name in self._array_trait_names():
                arr = getattr(self, name)
                if arr is not None:
                    payload[name] = np.asarray(arr)
            with open(p, "wb") as fh:
                np.savez(fh, **payload)
            return str(p)

        if ext in (".h5", ".hdf5"):
            neocom_h5, h5_cls = _try_neocom_h5(type(self))
            if neocom_h5 is not None and h5_cls is not None:
                neocom_h5.store(self, str(p))
                return str(p)

            from tvb.basic import readers

            if not readers.H5PY_SUPPORT:
                raise ImportError(
                    "h5py is required to save HDF5 files when tvb_framework is not active."
                )
            import h5py

            meta = self._collect_metadata_dict()
            with h5py.File(str(p), "w") as h5f:
                h5f.attrs["_cls_name"] = type(self).__name__
                h5f.attrs["_format_version"] = _FORMAT_VERSION
                h5f.attrs["gid"] = str(self.gid)
                for name in self._meta_trait_names():
                    encoded = json.dumps(meta[name])
                    raw_bytes = encoded.encode("utf-8")
                    if len(raw_bytes) <= _H5_ATTR_MAX_BYTES:
                        h5f.attrs[name] = encoded
                    else:
                        h5f.create_dataset(
                            f"_attr_json_{name}",
                            data=np.frombuffer(raw_bytes, dtype=np.uint8),
                        )
                for name in self._array_trait_names():
                    arr = getattr(self, name)
                    if arr is not None:
                        h5f.create_dataset(name, data=np.asarray(arr))
            return str(p)

        raise ValueError(
            f"Unsupported inference datatype file extension {ext!r}; "
            "expected '.npz', '.h5', or '.hdf5'."
        )

    @classmethod
    def from_file(cls, path):
        """Load an inference datatype instance from ``.npz`` or ``.h5`` / ``.hdf5``."""
        p = Path(os.fspath(path))
        ext = p.suffix.lower()

        if ext == ".npz":
            with np.load(p, allow_pickle=False) as archive:
                if "_metadata_json" not in archive:
                    raise ValueError(f"Invalid inference .npz file {str(p)!r}: missing _metadata_json")
                meta = json.loads(str(archive["_metadata_json"].item()))
                target_cls = cls._resolve_target_class(meta)
                kwargs = cls._build_kwargs_from_meta(target_cls, meta)
                for name in target_cls._array_trait_names():
                    if name in archive:
                        kwargs[name] = np.asarray(archive[name])
                return target_cls(**kwargs)

        if ext in (".h5", ".hdf5"):
            neocom_h5, h5_cls = _try_neocom_h5(cls)
            if neocom_h5 is not None and h5_cls is not None:
                try:
                    written_by = neocom_h5.H5File.get_metadata_param(str(p), "written_by")
                except Exception:
                    written_by = None
                if written_by is not None:
                    loaded = neocom_h5.load(str(p))
                    if cls is _InferenceDataType:
                        if not isinstance(loaded, _InferenceDataType):
                            raise ValueError(
                                f"Expected an inference datatype, loaded {type(loaded).__name__} from {str(p)!r}"
                            )
                    elif not isinstance(loaded, cls):
                        raise ValueError(
                            f"Expected {cls.__name__}, loaded {type(loaded).__name__} from {str(p)!r}"
                        )
                    return loaded

            from tvb.basic import readers

            if not readers.H5PY_SUPPORT:
                raise ImportError(
                    "h5py is required to load HDF5 files when tvb_framework is not active."
                )
            import h5py

            with h5py.File(str(p), "r") as h5f:
                if "_cls_name" in h5f.attrs:
                    meta = {
                        "_cls_name": _decode_h5_str(h5f.attrs["_cls_name"]),
                        "_format_version": int(h5f.attrs.get("_format_version", 0)),
                    }
                    is_neocom_file = False
                elif "TVB_written_by" in h5f.attrs or "written_by" in h5f.attrs:
                    wb_raw = (
                        h5f.attrs["TVB_written_by"]
                        if "TVB_written_by" in h5f.attrs
                        else h5f.attrs["written_by"]
                    )
                    meta = {
                        "_cls_name": _resolve_neocom_cls_name(wb_raw),
                        "_format_version": _FORMAT_VERSION,
                    }
                    is_neocom_file = True
                else:
                    raise ValueError(
                        f"Invalid inference HDF5 file {str(p)!r}: missing '_cls_name' attribute"
                    )
                if "gid" in h5f.attrs:
                    meta["gid"] = _decode_h5_str(h5f.attrs["gid"])
                elif "TVB_gid" in h5f.attrs:
                    meta["gid"] = _decode_h5_str(h5f.attrs["TVB_gid"])
                target_cls = cls._resolve_target_class(meta)
                for name in target_cls._meta_trait_names():
                    ds_key = f"_attr_json_{name}"
                    tvb_key = f"TVB_{name}"
                    if name in h5f.attrs:
                        meta[name] = (
                            _decode_h5_attr_value(h5f.attrs[name])
                            if is_neocom_file
                            else json.loads(_decode_h5_str(h5f.attrs[name]))
                        )
                    elif tvb_key in h5f.attrs:
                        meta[name] = _decode_h5_attr_value(h5f.attrs[tvb_key])
                    elif ds_key in h5f:
                        raw = np.asarray(h5f[ds_key][()], dtype=np.uint8).tobytes()
                        meta[name] = json.loads(raw.decode("utf-8"))
                kwargs = cls._build_kwargs_from_meta(target_cls, meta)
                for name in target_cls._array_trait_names():
                    if name in h5f:
                        kwargs[name] = np.asarray(h5f[name][()])
                return target_cls(**kwargs)

        raise ValueError(
            f"Unsupported inference datatype file extension {ext!r}; "
            "expected '.npz', '.h5', or '.hdf5'."
        )

    @classmethod
    def _resolve_target_class(cls, meta):
        ver = int(meta.get("_format_version", 0))
        if ver != _FORMAT_VERSION:
            raise ValueError(
                f"Unsupported inference datatype format version {ver}; expected {_FORMAT_VERSION}."
            )
        cls_name = meta.get("_cls_name")
        if cls_name not in _DATATYPE_REGISTRY:
            raise ValueError(f"Unknown inference datatype class {cls_name!r}.")
        target_cls = _DATATYPE_REGISTRY[cls_name]
        if cls is not _InferenceDataType and target_cls is not cls:
            raise ValueError(
                f"Class mismatch loading inference datatype: expected {cls.__name__}, got {cls_name}."
            )
        return target_cls

    @staticmethod
    def _build_kwargs_from_meta(target_cls, meta):
        kwargs = {}
        if "gid" in meta and meta["gid"]:
            kwargs["gid"] = uuid.UUID(str(meta["gid"]))
        for name in target_cls._meta_trait_names():
            if name not in meta:
                continue
            val = meta[name]
            attr = getattr(target_cls, name, None)
            if isinstance(attr, List) and val is not None:
                val = list(val)
            elif isinstance(attr, Int) and val is not None:
                val = int(val)
            elif getattr(attr, "field_type", None) is str and val is not None:
                val = str(val)
            kwargs[name] = val
        return kwargs


class SimulationBank(_InferenceDataType):
    """Simulated parameter-feature dataset generated from a prior and simulator."""

    theta = _FloatNArray(
        default_dtype=np.float32,
        required=False,
        label="Prior parameters",
        doc="Parameter matrix of shape (N, D).",
    )
    features = _FloatNArray(
        default_dtype=np.float32,
        required=False,
        label="Summary features or tokens",
        doc="Feature matrix (N, F) or sequence tokens (N, T, d_tok).",
    )
    valid_mask = _MaskNArray(
        required=False,
        label="Valid simulation mask",
        doc="Boolean validity mask over attempted simulations of shape (N_attempted,).",
    )
    param_names = List(
        of=str,
        label="Parameter names",
        doc="Ordered parameter names matching theta columns.",
    )
    feature_names = List(
        of=str,
        label="Feature names",
        doc="Ordered summary feature names.",
    )
    prior_spec = Attr(
        field_type=dict,
        required=False,
        default=dict,
        label="Prior specification",
        doc="JSON-serializable prior dictionary.",
    )
    feature_config = Attr(
        field_type=dict,
        required=False,
        default=dict,
        label="Feature configuration",
        doc="Feature pipeline metadata including optional token_shape.",
    )
    n_sims = Int(
        default=0,
        required=False,
        label="Attempted simulations",
        doc="Total number of attempted prior draws.",
    )
    n_valid = Int(
        default=0,
        required=False,
        label="Valid simulations",
        doc="Number of finite valid simulations.",
    )
    seed = Int(
        default=42,
        required=False,
        label="Master seed",
        doc="Master Philox/RNG seed used for prior sampling.",
    )
    simulator_gid = Attr(
        field_type=str,
        required=False,
        default="",
        label="Simulator GID",
        doc="Optional identifier/GID of the source simulator or NetworkSet.",
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.theta is not None:
            if "n_sims" not in kwargs:
                if self.valid_mask is not None:
                    self.n_sims = int(self.valid_mask.shape[0])
                else:
                    self.n_sims = int(self.theta.shape[0])
            if "n_valid" not in kwargs:
                if self.valid_mask is not None:
                    self.n_valid = int(np.sum(self.valid_mask))
                else:
                    self.n_valid = int(self.theta.shape[0])

    def summary_info(self):
        """Return summary metadata dictionary for this simulation bank."""
        summary = {
            "DataType": self.__class__.__name__,
            "n_sims": int(self.n_sims),
            "n_valid": int(self.n_valid),
            "seed": int(self.seed),
            "param_names": list(self.param_names),
            "n_features": len(self.feature_names),
            "simulator_gid": self.simulator_gid,
        }
        summary.update(narray_summary_info(self.theta, ar_name="theta", condensed=True))
        summary.update(narray_summary_info(self.features, ar_name="features", condensed=True))
        summary.update(narray_summary_info(self.valid_mask, ar_name="valid_mask", condensed=True))
        return summary

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        from tvb.basic.repr_html import VisualBlock, format_value

        n_sims = int(self.n_sims or 0)
        n_valid = int(self.n_valid or 0)
        status = (
            ("ready", f"{n_valid}/{n_sims} valid")
            if n_valid > 0
            else ("unready", "Empty")
        )
        details = {
            "n_valid": n_valid,
            "n_sims": n_sims,
            "seed": int(self.seed),
        }
        if self.param_names:
            details["param_names"] = format_value(list(self.param_names))
        if self.feature_names:
            details["n_features"] = len(self.feature_names)
        if self.theta is not None:
            details["theta"] = format_value(self.theta)
        if self.features is not None:
            details["features"] = format_value(self.features)
        if self.simulator_gid:
            details["simulator_gid"] = self.simulator_gid

        sub_parts = [f"{n_valid}/{n_sims} valid"]
        if self.theta is not None and len(self.theta.shape) == 2:
            sub_parts.append(f"D={self.theta.shape[1]}")
        if self.features is not None and len(self.features.shape) >= 2:
            sub_parts.append(f"features={self.features.shape[1:]}")

        return VisualBlock(
            "single",
            (),
            names="SimulationBank",
            subtitles=", ".join(sub_parts),
            details=details,
            status=status,
        )


class AmortizedPosterior(_InferenceDataType):
    """Trained amortized conditional density posterior (TVBN v1 or NumPy state)."""

    estimator_kind = Attr(
        field_type=str,
        default="MAF",
        required=False,
        label="Estimator architecture",
        doc="Conditional density estimator architecture ('MDN', 'MAF', 'NSF', 'AttnMAF').",
    )
    ensemble_size = Int(
        default=1,
        required=False,
        label="Ensemble size",
        doc="Number of independently trained density estimators in the ensemble.",
    )
    param_names = List(
        of=str,
        label="Parameter names",
        doc="Ordered parameter names.",
    )
    feature_names = List(
        of=str,
        label="Feature names",
        doc="Ordered feature names.",
    )
    prior_spec = Attr(
        field_type=dict,
        required=False,
        default=dict,
        label="Prior specification",
        doc="JSON-serializable prior dictionary.",
    )
    feature_config = Attr(
        field_type=dict,
        required=False,
        default=dict,
        label="Feature configuration",
        doc="Feature pipeline metadata.",
    )
    tvbn_blob = _ByteNArray(
        dtype=np.uint8,
        required=False,
        label="Serialized posterior bytes",
        doc="Portable TVBN v1 binary blob (C++) or serialized NumPy posterior bytes.",
    )
    backend_kind = Attr(
        field_type=str,
        default="cpp",
        required=False,
        label="Backend kind",
        doc="Backend used to train/serialize the posterior ('cpp' or 'numpy').",
    )
    loss_history = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Training loss history",
        doc="Per-epoch training NLL trajectory.",
    )
    val_loss_history = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Validation loss history",
        doc="Per-check validation NLL trajectory.",
    )
    training_metadata = Attr(
        field_type=dict,
        required=False,
        default=dict,
        label="Training metadata",
        doc="Additional training hyperparameters and diagnostics.",
    )

    @property
    def blob_bytes(self) -> bytes:
        """Return ``tvbn_blob`` as raw Python ``bytes``."""
        if self.tvbn_blob is None:
            return b""
        return np.asarray(self.tvbn_blob, dtype=np.uint8).tobytes()

    def summary_info(self):
        """Return summary metadata dictionary for this amortized posterior."""
        summary = {
            "DataType": self.__class__.__name__,
            "estimator_kind": self.estimator_kind,
            "backend_kind": self.backend_kind,
            "ensemble_size": int(self.ensemble_size),
            "param_names": list(self.param_names),
            "n_features": len(self.feature_names),
            "blob_bytes": len(self.blob_bytes),
        }
        summary.update(
            narray_summary_info(self.loss_history, ar_name="loss_history", condensed=True)
        )
        summary.update(
            narray_summary_info(self.val_loss_history, ar_name="val_loss_history", condensed=True)
        )
        return summary

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        from tvb.basic.repr_html import PlotGallery, VisualBlock, format_value, svg_loss_curve

        n_bytes = int(self.tvbn_blob.nbytes) if self.tvbn_blob is not None else 0
        status = ("ready", f"{n_bytes:,} B") if n_bytes > 0 else ("unready", "Empty")
        details = {
            "estimator_kind": self.estimator_kind,
            "backend_kind": self.backend_kind,
            "ensemble_size": int(self.ensemble_size),
            "blob_bytes": f"{n_bytes:,} B",
        }
        if self.param_names:
            details["param_names"] = format_value(list(self.param_names))
        if self.feature_names:
            details["n_features"] = len(self.feature_names)
        if self.loss_history is not None and self.loss_history.size > 0:
            details["final_train_loss"] = format_value(float(np.ravel(self.loss_history)[-1]))
            if self.loss_history.ndim == 1 and self.loss_history.size >= 2:
                val_c = (
                    self.val_loss_history
                    if (
                        self.val_loss_history is not None
                        and self.val_loss_history.ndim == 1
                        and self.val_loss_history.size >= 2
                    )
                    else None
                )
                lc = svg_loss_curve(
                    self.loss_history,
                    secondary=val_c,
                    title="train NLL",
                    secondary_label="val",
                    x_label="epoch",
                )
                if lc is not None:
                    details["_plots"] = PlotGallery((lc,))
        if self.val_loss_history is not None and self.val_loss_history.size > 0:
            details["final_val_loss"] = format_value(float(np.ravel(self.val_loss_history)[-1]))

        subtitle = f"{self.estimator_kind}, K={int(self.ensemble_size)}, {self.backend_kind}"
        return VisualBlock(
            "single",
            (),
            names="AmortizedPosterior",
            subtitles=subtitle,
            details=details,
            status=status,
        )


class PosteriorCalibrationReport(_InferenceDataType):
    """Calibration report containing SBC ranks, coverage, shrinkage, z-scores, and KS p-values."""

    param_names = List(
        of=str,
        label="Parameter names",
        doc="Ordered parameter names.",
    )
    sbc_ranks = _NumericNArray(
        required=False,
        label="SBC ranks",
        doc="Simulation-based calibration rank matrix of shape (N_cal, D).",
    )
    coverage_levels = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Coverage credibility levels",
        doc="Nominal credibility levels of shape (L,).",
    )
    central_coverage = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Central interval coverage",
        doc="Empirical central coverage of shape (L, D) or (L,).",
    )
    hpd_coverage = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Joint HPD coverage",
        doc="Empirical joint highest-density region coverage of shape (L,).",
    )
    shrinkage = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Posterior shrinkage",
        doc="Per-case, per-parameter shrinkage of shape (N_cal, D).",
    )
    zscore = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Posterior z-score",
        doc="Per-case, per-parameter z-score of shape (N_cal, D).",
    )
    ks_pvalues = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="KS uniformity p-values",
        doc="Per-parameter Kolmogorov-Smirnov uniformity p-values of shape (D,).",
    )
    n_calibration = Int(
        default=0,
        required=False,
        label="Calibration cases",
        doc="Number of held-out calibration test observations.",
    )
    n_posterior_samples = Int(
        default=0,
        required=False,
        label="Posterior samples per case",
        doc="Number of posterior draws per calibration test case.",
    )

    def summary_info(self):
        """Return summary metadata dictionary for this calibration report."""
        summary = {
            "DataType": self.__class__.__name__,
            "param_names": list(self.param_names),
            "n_calibration": int(self.n_calibration),
            "n_posterior_samples": int(self.n_posterior_samples),
        }
        summary.update(narray_summary_info(self.sbc_ranks, ar_name="sbc_ranks", condensed=True))
        summary.update(narray_summary_info(self.hpd_coverage, ar_name="hpd_coverage", condensed=True))
        summary.update(narray_summary_info(self.ks_pvalues, ar_name="ks_pvalues", condensed=True))
        return summary

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        from tvb.basic.repr_html import DetailTable, VisualBlock, format_value, svg_sample_histogram

        n_cal = int(self.n_calibration or 0)
        n_samp = int(self.n_posterior_samples or 0)
        status = ("ready", f"{n_cal} cases") if n_cal > 0 else ("unready", "Empty")

        details = {
            "n_calibration": n_cal,
            "n_posterior_samples": n_samp,
        }
        if self.coverage_levels is not None and self.coverage_levels.size > 0:
            details["coverage_levels"] = format_value(self.coverage_levels)
        if self.hpd_coverage is not None and self.hpd_coverage.size > 0:
            details["hpd_coverage"] = format_value(self.hpd_coverage)

        ks_flat = np.ravel(self.ks_pvalues) if self.ks_pvalues is not None else None
        pnames = list(self.param_names) if self.param_names else []
        n_dim = len(pnames)
        if n_dim == 0 and ks_flat is not None and ks_flat.size > 0:
            n_dim = int(ks_flat.size)
            pnames = [f"p{i}" for i in range(n_dim)]

        def _safe_col_mean(arr, col_idx, take_abs=False):
            if arr is None or arr.ndim != 2 or col_idx >= arr.shape[1] or arr.shape[0] == 0:
                return "-"
            col = np.asarray(arr[:, col_idx], dtype=np.float64)
            valid = col[~np.isnan(col)]
            if valid.size == 0:
                return "NaN"
            if take_abs:
                valid = np.abs(valid)
            return format_value(float(np.mean(valid)))

        has_ranks = (
            self.sbc_ranks is not None
            and self.sbc_ranks.ndim == 2
            and self.sbc_ranks.shape[0] > 0
        )

        if n_dim > 0 and (
            ks_flat is not None
            or self.shrinkage is not None
            or self.zscore is not None
            or has_ranks
        ):
            rows = []
            for j, nm in enumerate(pnames):
                ks = (
                    format_value(float(ks_flat[j]))
                    if ks_flat is not None and j < ks_flat.size
                    else "-"
                )
                sh = _safe_col_mean(self.shrinkage, j, take_abs=False)
                zs = _safe_col_mean(self.zscore, j, take_abs=True)
                if has_ranks:
                    r_spark = (
                        svg_sample_histogram(
                            self.sbc_ranks[:, j],
                            n_bins=12,
                            uniform_ref=True,
                            aria_label=f"SBC ranks for {nm}",
                        )
                        if j < self.sbc_ranks.shape[1]
                        else None
                    )
                    rows.append((nm, ks, sh, zs, r_spark if r_spark is not None else "-"))
                else:
                    rows.append((nm, ks, sh, zs))
            headers = (
                ("parameter", "KS p-value", "mean shrinkage", "mean |z|", "SBC ranks")
                if has_ranks
                else ("parameter", "KS p-value", "mean shrinkage", "mean |z|")
            )
            details["per_param"] = DetailTable(
                headers=headers,
                rows=tuple(rows),
                caption="Calibration Diagnostics",
            )

        subtitle = f"{n_cal} cases, {n_samp} samples/case" if n_cal > 0 else "No calibration runs"
        return VisualBlock(
            "single",
            (),
            names="PosteriorCalibrationReport",
            subtitles=subtitle,
            details=details,
            status=status,
            expanded="root" if "per_param" in details else False,
        )


class PosteriorResult(_InferenceDataType):
    """Posterior samples, point summaries, and active subspace diagnostics for one observation."""

    param_names = List(
        of=str,
        label="Parameter names",
        doc="Ordered parameter names.",
    )
    samples = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Posterior samples",
        doc="Posterior draws of shape (S, D).",
    )
    log_prob = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Log posterior densities",
        doc="Posterior log-density evaluated at each draw of shape (S,).",
    )
    map_estimate = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="MAP estimate",
        doc="Highest-density sample estimate of shape (D,).",
    )
    posterior_mean = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Posterior mean",
        doc="Posterior mean vector of shape (D,).",
    )
    posterior_std = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Posterior standard deviation",
        doc="Posterior marginal standard deviation vector of shape (D,).",
    )
    posterior_q05 = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Posterior 5th percentile",
        doc="5th marginal percentile vector of shape (D,).",
    )
    posterior_q50 = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Posterior median",
        doc="50th marginal percentile vector of shape (D,).",
    )
    posterior_q95 = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Posterior 95th percentile",
        doc="95th marginal percentile vector of shape (D,).",
    )
    active_eigenvalues = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Active subspace eigenvalues",
        doc="Descending active-subspace eigenvalues of shape (D,).",
    )
    active_eigenvectors = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Active subspace eigenvectors",
        doc="Active-subspace eigenvector matrix (columns match eigenvalues) of shape (D, D).",
    )
    x_obs = _FloatNArray(
        default_dtype=np.float64,
        required=False,
        label="Observed features",
        doc="Conditioning observation vector or token tensor.",
    )
    simulator_gid = Attr(
        field_type=str,
        required=False,
        default="",
        label="Simulator GID",
        doc="Optional identifier/GID of the target simulator or observation.",
    )

    def summary_info(self):
        """Return summary metadata dictionary for this posterior result."""
        summary = {
            "DataType": self.__class__.__name__,
            "param_names": list(self.param_names),
            "simulator_gid": self.simulator_gid,
        }
        summary.update(narray_summary_info(self.samples, ar_name="samples", condensed=True))
        summary.update(
            narray_summary_info(self.posterior_mean, ar_name="posterior_mean", condensed=True)
        )
        summary.update(
            narray_summary_info(self.active_eigenvalues, ar_name="active_eigenvalues", condensed=True)
        )
        return summary

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        from tvb.basic.repr_html import DetailTable, VisualBlock, format_value, svg_sample_histogram

        n_samples = (
            int(self.samples.shape[0])
            if self.samples is not None and self.samples.ndim >= 1 and self.samples.size > 0
            else 0
        )
        status = ("ready", f"{n_samples} samples") if n_samples > 0 else ("unready", "Empty")

        details = {"n_samples": n_samples}
        if self.x_obs is not None:
            details["x_obs"] = format_value(self.x_obs)
        if self.active_eigenvalues is not None and self.active_eigenvalues.size > 0:
            details["active_eigenvalues"] = format_value(self.active_eigenvalues)
        if self.simulator_gid:
            details["simulator_gid"] = self.simulator_gid

        map_flat = np.ravel(self.map_estimate) if self.map_estimate is not None else None
        mean_flat = np.ravel(self.posterior_mean) if self.posterior_mean is not None else None
        std_flat = np.ravel(self.posterior_std) if self.posterior_std is not None else None
        q05_flat = np.ravel(self.posterior_q05) if self.posterior_q05 is not None else None
        q95_flat = np.ravel(self.posterior_q95) if self.posterior_q95 is not None else None

        has_sample_cols = (
            self.samples is not None
            and self.samples.ndim == 2
            and self.samples.shape[0] > 0
        )

        pnames = list(self.param_names) if self.param_names else []
        n_dim = len(pnames)
        if n_dim == 0:
            for vec in (mean_flat, map_flat, q05_flat):
                if vec is not None and vec.size > 0:
                    n_dim = int(vec.size)
                    pnames = [f"p{i}" for i in range(n_dim)]
                    break

        if n_dim > 0 and (
            map_flat is not None
            or mean_flat is not None
            or q05_flat is not None
            or has_sample_cols
        ):
            rows = []
            for j, nm in enumerate(pnames):
                map_num = (
                    float(map_flat[j])
                    if map_flat is not None and j < map_flat.size
                    else None
                )
                map_v = format_value(map_num) if map_num is not None else "-"
                if (
                    mean_flat is not None
                    and j < mean_flat.size
                    and std_flat is not None
                    and j < std_flat.size
                ):
                    ms_v = f"{format_value(float(mean_flat[j]))} \u00b1 {format_value(float(std_flat[j]))}"
                elif mean_flat is not None and j < mean_flat.size:
                    ms_v = format_value(float(mean_flat[j]))
                else:
                    ms_v = "-"
                q05_num = (
                    float(q05_flat[j])
                    if q05_flat is not None and j < q05_flat.size
                    else None
                )
                q95_num = (
                    float(q95_flat[j])
                    if q95_flat is not None and j < q95_flat.size
                    else None
                )
                if q05_num is not None and q95_num is not None:
                    ci_v = f"[{format_value(q05_num)}, {format_value(q95_num)}]"
                else:
                    ci_v = "-"

                if has_sample_cols:
                    dist_svg = (
                        svg_sample_histogram(
                            self.samples[:, j],
                            map_val=map_num,
                            q05=q05_num,
                            q95=q95_num,
                            aria_label=f"Posterior distribution for {nm}",
                        )
                        if j < self.samples.shape[1]
                        else None
                    )
                    rows.append((nm, map_v, ms_v, ci_v, dist_svg if dist_svg is not None else "-"))
                else:
                    rows.append((nm, map_v, ms_v, ci_v))

            headers = (
                ("parameter", "MAP", "mean \u00b1 std", "5%\u201395% CI", "dist")
                if has_sample_cols
                else ("parameter", "MAP", "mean \u00b1 std", "5%\u201395% CI")
            )
            details["summary"] = DetailTable(
                headers=headers,
                rows=tuple(rows),
                caption="Posterior Summary",
            )

        sub_parts = [f"{n_samples} samples"]
        if n_dim > 0:
            sub_parts.append(f"D={n_dim}")
        return VisualBlock(
            "single",
            (),
            names="PosteriorResult",
            subtitles=", ".join(sub_parts),
            details=details,
            status=status,
            expanded="root" if "summary" in details else False,
        )


_DATATYPE_REGISTRY = {
    "SimulationBank": SimulationBank,
    "AmortizedPosterior": AmortizedPosterior,
    "PosteriorCalibrationReport": PosteriorCalibrationReport,
    "PosteriorResult": PosteriorResult,
}
