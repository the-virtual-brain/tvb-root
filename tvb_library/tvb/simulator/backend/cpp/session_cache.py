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
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
# without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#
"""Thread-safe weakref cache mapping Mosaic networks to C++ ``NetworkSession`` objects.

Lives strictly under ``tvb.simulator.backend.cpp`` so ``tvb.simulator.mosaic``
retains zero dependency on any compiled backend.
"""

from __future__ import annotations

import dataclasses
import hashlib
import threading
import weakref
from collections.abc import Mapping
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from tvb.simulator.backend.mosaic_common import _build_projection_registry

from . import _cpp
from . import ir_adapters as _ir_adapters

# Model attributes that affect compiled graph structure, array shapes,
# discrete kernel branches, or non-patchable quadrature grids rather than
# runtime float32 parameter slots. Any change here goes into ``structural_sig``
# and triggers a fresh ``NetworkSession`` rebuild instead of in-place
# ``set_param`` patching.
_NON_PATCHABLE_MODEL_ATTRS = frozenset(
    {
        "cvar",
        "variables_of_interest",
        "state_variable_range",
        "state_variable_boundaries",
        "stvar",
        "dynamic",
        "modification",
        "N",
        "number_of_modes",
        "nu",
        "nv",
        "rshr_corrected_d_p",
    }
)


@dataclasses.dataclass
class _CacheEntry:
    structural_sig: Tuple[Any, ...]
    full_sig: Tuple[Any, ...]
    param_snapshot: Dict[str, np.ndarray]
    # Tracks ``int(session.revision)`` at last cache sync; if a caller mutates
    # the C++ session directly via ``set_param`` out-of-band, mismatch forces
    # a clean rebuild so Python-level NetworkSet state cannot silently drift.
    expected_revision: int
    session: Any


def _hash_object(val: Any, seen: set) -> Any:
    """Hash trait objects or generic Python objects without pointer addresses."""
    oid = id(val)
    if oid in seen:
        return ("cycle", type(val).__qualname__, None)
    seen.add(oid)
    try:
        t_names = getattr(type(val), "declarative_attrs", None)
        if t_names is not None:
            attrs = tuple(
                (str(k), _hash_value(getattr(val, k, None), seen))
                for k in sorted(t_names)
                if not str(k).startswith("_") and not callable(getattr(val, k, None))
            )
            return ("traits", type(val).__qualname__, attrs)
        obj_dict = getattr(val, "__dict__", None)
        if obj_dict is not None:
            items = tuple(
                (str(k), _hash_value(v, seen))
                for k, v in sorted(obj_dict.items(), key=lambda kv: str(kv[0]))
                if k != "__weakref__" and not callable(v)
            )
            return ("obj", type(val).__qualname__, items)
        return ("repr", type(val).__qualname__, repr(val))
    finally:
        seen.discard(oid)


def _hash_ndarray(val: np.ndarray, seen: Optional[set]) -> Any:
    """Hash contiguous numeric arrays by bytes or object arrays element-wise."""
    if val.dtype == object:
        active = set() if seen is None else seen
        return ("nd_obj", val.shape, "object", tuple(_hash_value(x, active) for x in val.flat))
    arr = np.ascontiguousarray(val)
    return ("nd", arr.shape, str(arr.dtype), hashlib.sha256(arr.tobytes()).hexdigest())


def _hash_mapping(val: Mapping[Any, Any], seen: Optional[set]) -> Any:
    """Return order-independent canonical digest for a Mapping."""
    items = sorted(val.items(), key=lambda kv: (type(kv[0]).__qualname__, str(kv[0])))
    return ("dict", tuple((_hash_value(k, seen), _hash_value(v, seen)) for k, v in items))


def _hash_value(val: Any, _seen: Optional[set] = None) -> Any:
    """Return a hashable canonical digest for numeric, sparse, or container values."""
    if val is None or isinstance(val, (bool, int, float, str)):
        return ("scalar", val)
    if isinstance(val, (bytes, bytearray)):
        return ("bytes", hashlib.sha256(bytes(val)).hexdigest())
    if isinstance(val, np.generic):
        return ("np_scalar", (str(type(val)), val.item()))
    if hasattr(val, "indptr") and hasattr(val, "indices") and hasattr(val, "data"):
        return (
            "csr",
            (
                getattr(val, "shape", None),
                _hash_value(val.indptr, _seen),
                _hash_value(val.indices, _seen),
                _hash_value(val.data, _seen),
            ),
        )
    if isinstance(val, np.ndarray):
        return ("ndarray", _hash_ndarray(val, _seen))
    if isinstance(val, Mapping):
        return ("mapping", _hash_mapping(val, _seen))
    if isinstance(val, (set, frozenset)):
        return ("set", tuple(sorted((_hash_value(v, _seen) for v in val), key=repr)))
    if isinstance(val, (tuple, list)):
        return ("seq", tuple(_hash_value(v, _seen) for v in val))
    return ("obj", _hash_object(val, set() if _seen is None else _seen))


def _obj_attrs_digest(obj: Any, attr_names: Sequence[str]) -> Tuple[Any, ...]:
    """Hash selected optional attributes on *obj* when present."""
    if obj is None:
        return ()
    return tuple((k, _hash_value(getattr(obj, k, None))) for k in attr_names)


def _as_patchable_f32(val: Any, nnodes: Optional[int]) -> Optional[np.ndarray]:
    """Convert scalar/array *val* to finite 1D float32 if shape fits live patching."""
    if val is None or isinstance(val, (bool, str, bytes)):
        return None
    try:
        raw = np.asarray(val)
    except (TypeError, ValueError):
        return None
    if raw.dtype.kind not in ("i", "u", "f"):
        return None
    f32 = np.ascontiguousarray(raw, dtype=np.float32).ravel()
    valid_len = f32.size == 1 or (nnodes is not None and f32.size == nnodes)
    if not valid_len or not bool(np.all(np.isfinite(f32))):
        return None
    return f32


def _model_struct_and_params(
    sn_name: str,
    nnodes: int,
    model: Any,
    snapshot: Dict[str, np.ndarray],
) -> Tuple[Any, ...]:
    """Partition model traits into structural signature and patchable float32 params."""
    if model is None:
        return ("none", None, None, 0, None, None, ())
    mname = type(model).__name__
    t_names = getattr(type(model), "declarative_attrs", ())
    params_sig = []
    for k in sorted(t_names):
        if k.startswith("_") or callable(getattr(model, k, None)):
            continue
        val = getattr(model, k, None)
        arr = (
            _as_patchable_f32(val, nnodes)
            if k not in _NON_PATCHABLE_MODEL_ATTRS
            else None
        )
        if arr is not None:
            snapshot[f"{sn_name}.{k}"] = arr
            params_sig.append((str(k), "patched"))
        else:
            params_sig.append((str(k), _hash_value(val)))
    return (
        mname,
        _hash_value(getattr(model, "cvar", None)),
        _hash_value(getattr(model, "variables_of_interest", None)),
        int(getattr(model, "number_of_modes", 1)),
        _hash_value(getattr(model, "nu", None)),
        _hash_value(getattr(model, "nv", None)),
        tuple(params_sig),
    )


def _cfun_struct_and_params(
    canonical: str,
    cfun: Any,
    snapshot: Dict[str, np.ndarray],
) -> Tuple[Any, ...]:
    """Partition coupling-function traits into structural signature and live scalars."""
    if cfun is None:
        return ("none", ())
    t_names = getattr(type(cfun), "declarative_attrs", ())
    attrs_sig = []
    for k in sorted(t_names):
        if k.startswith("_") or callable(getattr(cfun, k, None)):
            continue
        val = getattr(cfun, k, None)
        arr = _as_patchable_f32(val, None)
        if arr is not None:
            snapshot[f"{canonical}.{k}"] = arr
            attrs_sig.append((str(k), "patched"))
        else:
            attrs_sig.append((str(k), _hash_value(val)))
    return (type(cfun).__name__, tuple(attrs_sig))


def _projection_struct_and_params(
    proj: Any,
    canonical: str,
    snapshot: Dict[str, np.ndarray],
) -> Tuple[Any, ...]:
    """Capture structural signature and patchable parameters for one projection."""
    scale_val = getattr(proj, "scale", 1.0)
    scale_arr = _as_patchable_f32(scale_val, None)
    if scale_arr is not None:
        snapshot[f"{canonical}.scale"] = scale_arr
        scale_sig: Any = "patched"
    else:
        scale_sig = _hash_value(scale_val)
    cfun = getattr(proj, "cfun", None) or getattr(proj, "coupling", None)
    cv_raw = getattr(proj, "cv", 0.0)
    cv_arr = np.asarray(0.0 if cv_raw is None else cv_raw, dtype=np.float64)
    cv_sig: Any = float(cv_arr.item()) if cv_arr.size == 1 else _hash_value(cv_arr)
    return (
        str(getattr(proj, "name", "")),
        canonical,
        type(proj).__name__,
        _hash_value(getattr(proj, "weights", None)),
        _hash_value(getattr(proj, "lengths", None)),
        _hash_value(getattr(proj, "idelays", None)),
        # Conduction velocity alters delay horizons/ring-buffer sizing when
        # ``lengths`` are present; keep it structural so delay reallocation runs.
        cv_sig,
        scale_sig,
        _cfun_struct_and_params(canonical, cfun, snapshot),
        _obj_attrs_digest(proj, ("source_cvar", "target_cvar", "mode_map", "target_scales")),
    )


def _subnet_struct_and_params(
    sn: Any,
    proj_canonical: Dict[int, str],
    snapshot: Dict[str, np.ndarray],
) -> Tuple[Any, ...]:
    """Capture structural fingerprint and live-patchable parameters of a subnetwork."""
    sn_name = str(getattr(sn, "name", ""))
    nnodes = int(getattr(sn, "nnodes", 0))
    scheme = getattr(sn, "scheme", None)
    noise = getattr(scheme, "noise", None)
    noise_sig = (
        type(noise).__name__,
        _obj_attrs_digest(noise, ("nsig", "ntau", "noise_seed", "b", "tau")),
    )
    intra_projs = tuple(
        _projection_struct_and_params(
            p, proj_canonical.get(id(p), f"{sn_name}.intra"), snapshot
        )
        for p in (getattr(sn, "projections", None) or ())
    )
    return (
        sn_name,
        nnodes,
        _model_struct_and_params(sn_name, nnodes, getattr(sn, "model", None), snapshot),
        type(scheme).__name__,
        float(getattr(scheme, "dt", 0.0)),
        noise_sig,
        _obj_attrs_digest(sn, ("node_indices", "region_mapping", "local_connectivity", "stimuli")),
        intra_projs,
    )


def _network_structural_and_params(
    network_set: Any,
) -> Tuple[Tuple[Any, ...], Dict[str, np.ndarray]]:
    """Compute structural topology tuple and live-patchable parameter snapshot."""
    snapshot: Dict[str, np.ndarray] = {}
    proj_canonical = {
        id(entry["proj"]): str(entry["canonical"])
        for entry in _build_projection_registry(network_set)
    }
    subnets = getattr(network_set, "subnets", ())
    projs = getattr(network_set, "projections", ())
    struct_sig = (
        tuple(_subnet_struct_and_params(sn, proj_canonical, snapshot) for sn in subnets),
        tuple(
            _projection_struct_and_params(
                p, proj_canonical.get(id(p), str(getattr(p, "name", ""))), snapshot
            )
            for p in projs
        ),
    )
    return struct_sig, snapshot


def _monitors_signature(monitors: Sequence[Any]) -> Tuple[Any, ...]:
    """Compute a complete structural & parameter signature over monitors."""
    return tuple(
        (
            type(m).__name__,
            float(getattr(m, "period", 0.0)),
            _obj_attrs_digest(
                m,
                (
                    "variables_of_interest",
                    "gain",
                    "spatial_mean",
                    "hrf_kernel",
                    "obsnoise",
                    "tau_s",
                    "tau_f",
                    "tau_o",
                    "alpha",
                    "E0",
                    "V0",
                    "reference",
                ),
            ),
            _obj_attrs_digest(getattr(m, "sensors", None), ("usable", "labels")),
        )
        for m in monitors
    )


def _snapshot_digest(snapshot: Dict[str, np.ndarray]) -> Tuple[Tuple[str, Tuple[int, ...], bytes], ...]:
    """Canonical byte digest over sorted float32 parameter arrays."""
    return tuple((k, v.shape, v.tobytes()) for k, v in sorted(snapshot.items()))


def _changed_patch_keys(
    old_snap: Dict[str, np.ndarray],
    new_snap: Dict[str, np.ndarray],
    binding_keys: set,
) -> Optional[list]:
    """Return changed parameter keys if all deltas are bindable, else None."""
    if set(old_snap) != set(new_snap):
        return None
    changed = []
    for k, new_arr in new_snap.items():
        if not np.array_equal(old_snap[k], new_arr):
            if k not in binding_keys:
                return None
            changed.append(k)
    return changed


def _try_live_patch_entry(
    entry: _CacheEntry,
    structural_sig: Tuple[Any, ...],
    full_sig: Tuple[Any, ...],
    param_snapshot: Dict[str, np.ndarray],
) -> Optional[Any]:
    """Reuse or in-place patch *entry* when compatible; return None on rebuild."""
    sess = entry.session
    if int(sess.revision) != entry.expected_revision:
        return None
    if entry.full_sig == full_sig:
        return sess
    if entry.structural_sig != structural_sig:
        return None
    binding_keys = set(sess.binding_table.list_paths())
    changed = _changed_patch_keys(entry.param_snapshot, param_snapshot, binding_keys)
    if changed is None:
        return None
    for k in changed:
        arr = param_snapshot[k]
        if arr.size == 1:
            sess.set_param(k, float(arr[0]))
        else:
            sess.set_param_vec(k, arr)
    sess.ensure_compiled()
    entry.full_sig = full_sig
    entry.param_snapshot = param_snapshot
    entry.expected_revision = int(sess.revision)
    return sess


class _SessionCacheStore:
    """Bounded weakref/fingerprint store of C++ ``NetworkSession`` instances."""

    def __init__(self, max_entries: int = 32) -> None:
        self._lock = threading.Lock()
        self._max_entries = max(1, int(max_entries))
        self._entries: weakref.WeakKeyDictionary[Any, _CacheEntry] = (
            weakref.WeakKeyDictionary()
        )

    def _lookup_or_patch_locked(
        self,
        network_set: Any,
        structural_sig: Tuple[Any, ...],
        full_sig: Tuple[Any, ...],
        param_snapshot: Dict[str, np.ndarray],
    ) -> Optional[Any]:
        entry = self._entries.get(network_set)
        if entry is None:
            return None
        return _try_live_patch_entry(entry, structural_sig, full_sig, param_snapshot)

    def _evict_if_full_locked(self, network_set: Any) -> None:
        if network_set in self._entries or len(self._entries) < self._max_entries:
            return
        oldest_key = next(iter(self._entries), None)
        if oldest_key is not None:
            self._entries.pop(oldest_key, None)

    def acquire(
        self,
        network_set: Any,
        monitors: Sequence[Any] = (),
        *,
        profile: Optional[Any] = None,
        rng_mode: str = "numpy",
    ) -> Any:
        """Return a cached/live-patched C++ ``NetworkSession`` or build a fresh one."""
        ir = _cpp.ir
        eff_profile = ir.ScientificProfile.MosaicLegacy if profile is None else profile
        net_struct, param_snapshot = _network_structural_and_params(network_set)
        structural_sig = (
            net_struct,
            _monitors_signature(monitors),
            str(eff_profile),
            str(rng_mode),
        )
        full_sig = (structural_sig, _snapshot_digest(param_snapshot))

        with self._lock:
            reused = self._lookup_or_patch_locked(
                network_set, structural_sig, full_sig, param_snapshot
            )
            if reused is not None:
                return reused

        net_spec, mon_specs = _ir_adapters.lower_mosaic_network(
            network_set,
            monitors=list(monitors),
            profile=eff_profile,
            rng_mode=rng_mode,
        )
        session = ir.NetworkSession(net_spec, mon_specs)
        with self._lock:
            reused = self._lookup_or_patch_locked(
                network_set, structural_sig, full_sig, param_snapshot
            )
            if reused is not None:
                return reused
            self._evict_if_full_locked(network_set)
            self._entries[network_set] = _CacheEntry(
                structural_sig=structural_sig,
                full_sig=full_sig,
                param_snapshot=param_snapshot,
                expected_revision=int(session.revision),
                session=session,
            )
            return session

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_GLOBAL_SESSION_CACHE = _SessionCacheStore()


def get_or_create_session(
    network_set: Any,
    monitors: Sequence[Any] = (),
    *,
    profile: Optional[Any] = None,
    rng_mode: str = "numpy",
) -> Any:
    """Acquire a cached ``_cpp.ir.NetworkSession`` for *network_set*."""
    return _GLOBAL_SESSION_CACHE.acquire(
        network_set,
        monitors,
        profile=profile,
        rng_mode=rng_mode,
    )


def clear_session_cache() -> None:
    """Evict all cached C++ ``NetworkSession`` instances."""
    _GLOBAL_SESSION_CACHE.clear()
