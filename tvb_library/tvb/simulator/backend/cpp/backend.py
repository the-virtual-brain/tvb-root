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

"""C++ backend for the Mosaic Simulator.

Lowers the Python/NumPy mosaic implementation into tight, SIMD-enabled C++
with the simulation control flow in C++ (no monolithic static codegen).
Python keeps control of the simulation; data arrays stay in NumPy float32.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import sys
import weakref
from typing import List, Optional

import numpy as np

from . import _cpp

# generic (expression-generated) model ids start at 100 (see src/nb_ir.cpp)
_GENERIC_BASE = 100


@dataclasses.dataclass(frozen=True)
class _GeneratedLibrary:
    handle: object
    ids: dict
    metadata: dict
    function_pointer: int
    lib_path: str = ""


_GEN_LIB = {}        # library path -> _GeneratedLibrary; handles never evicted
_GEN_IDS = {}        # model class name -> generic id
_GEN_META = {}       # model class name -> emit_sources metadata (runtime lib)
_BUILTIN_TABLE = None  # built-in (build-time) generic model table, or None
from tvb.simulator.backend.mosaic_common import (
    SweepResult,
    _CFUN_PARAM_ATTRS,
    _cfun_type,
    _apply_monitors,
    _aggregate_raw_outputs,
    _can_merge_subnets,
    _compute_chunk_size,
    _copy_monitor_states,
    _resolve_named_params,
    _validate_host_monitor_snapshot_compat,
)
from tvb.simulator.mosaic.network import NetworkSet
from tvb.simulator.monitors import BalloonWindkessel, EEG, MEG, iEEG, _reject_balloon_windkessel_sweep
from tvb.simulator.integrators import (
    HeunDeterministic,
    EulerDeterministic,
    HeunStochastic,
    EulerStochastic,
)

_REGIONAL_PROJECTION_MONITORS = (EEG, MEG, iEEG)
_RECORDER_SLOT_BASE = 10000

# Scalars shared by all regions; lower region-specific parameters here once supported.
_BALLOON_WINDKESSEL_NOMINAL_FALLBACK = dict(
    signal_decay_s=0.65, flow_feedback_s2=0.41, transit_time_s=0.98,
    grubb_exponent=0.32, resting_extraction=0.4, intravascular_ratio=0.5,
    frequency_offset_hz=40.3, relaxation_rate_per_s=25.0, echo_time_s=0.04,
    resting_blood_volume=0.04,
)
_bw_nominal_getter = getattr(_cpp, "balloon_windkessel_nominal_params", None)
_BALLOON_WINDKESSEL_NOMINAL = (
    dict(_bw_nominal_getter())
    if _bw_nominal_getter is not None
    else dict(_BALLOON_WINDKESSEL_NOMINAL_FALLBACK)
)

__all__ = [
    "CppBackend",
    "CompiledCppSim",
    "NetworkAnalysis",
    "SubnetworkInfo",
    "ProjectionInfo",
    "SweepResult",
]

# PreSigmoidal needs the globalT flag at slot 5 for the dynamic variant.
_CPP_CFUN_PARAM_ATTRS = dict(_CFUN_PARAM_ATTRS)
_CPP_CFUN_PARAM_ATTRS["PreSigmoidal"] = (
    _CFUN_PARAM_ATTRS["PreSigmoidal"] + [("globalT", 5)])
# model dispatch ids for the 3 remaining hand-written kernels (must match src/nb_ir.cpp)
_MODEL_IDS = {
    "ZerlautAdaptationFirstOrder": 10,
    "ZerlautAdaptationSecondOrder": 11,
    "CerebellarMF": 12,
}
# per-model parameter attribute order for hand-written kernels (must match C++)
_MODEL_PARM_NAMES = {}
_MODEL_ZERLAUT_BASE = [
    "g_L", "E_L_e", "E_L_i", "C_m", "b_e", "a_e", "b_i", "a_i",
    "tau_w_e", "tau_w_i", "E_e", "E_i", "Q_e", "Q_i", "tau_e", "tau_i",
    "N_tot", "p_connect_e", "p_connect_i", "g", "K_ext_e", "K_ext_i",
    "T", "external_input_ex_ex", "external_input_ex_in",
    "external_input_in_ex", "external_input_in_in", "tau_OU", "weight_noise",
]
_MODEL_ZERLAUT_POLY = (["P_e:%d" % k for k in range(10)] +
                       ["P_i:%d" % k for k in range(10)])
_MODEL_PARM_NAMES["ZerlautAdaptationFirstOrder"] = (
    list(_MODEL_ZERLAUT_BASE) + list(_MODEL_ZERLAUT_POLY))
_MODEL_PARM_NAMES["ZerlautAdaptationSecondOrder"] = (
    list(_MODEL_ZERLAUT_BASE) + ["S_i"] + list(_MODEL_ZERLAUT_POLY))

# CerebellarMF: runtime (per-node) parameters in C++ kernel order,
# then the polynomial coefficients
# expanded per index (P_<pop>:i read element i of the base array), then the
# two mode flags. Must match the CRBL param indexing in src/nb_ir.cpp.
_MODEL_CRBL_RUNTIME = [
    "g_L_grc", "g_L_goc", "g_L_mli", "g_L_pc",
    "E_L_grc", "E_L_goc", "E_L_mli", "E_L_pc",
    "C_m_grc", "C_m_goc", "C_m_mli", "C_m_pc",
    "E_e", "E_i",
    "Q_mf_grc", "Q_mf_goc", "Q_grc_goc", "Q_grc_mli", "Q_grc_pc",
    "Q_goc_grc", "Q_goc_goc", "Q_mli_mli", "Q_mli_pc",
    "tau_mf_grc", "tau_mf_goc", "tau_grc_goc", "tau_grc_mli", "tau_grc_pc",
    "tau_goc_grc", "tau_goc_goc", "tau_mli_mli", "tau_mli_pc",
    "K_mossy_grc", "K_mossy_goc", "K_grc_goc", "K_grc_mli", "K_grc_pc",
    "K_goc_goc", "K_mli_mli", "K_mli_pc",
    "N_grc", "N_goc", "N_mli", "N_pc", "N_mossy",
    "alpha_grc", "alpha_goc", "alpha_mli", "alpha_pc",
    "T",
    "tau_OU", "weight_noise",
    "external_input_ex_ex", "external_input_ex_in", "external_input_in_ex",
    "frac_mossy", "frac_parallel",
    "mf_to_grc", "mf_to_goc",
    "pf_to_goc", "pf_to_mli", "pf_to_pc",
]
_MODEL_PARM_NAMES["CerebellarMF"] = (
    list(_MODEL_CRBL_RUNTIME)
    + [f"P_grc:{k}" for k in range(5)]
    + [f"P_goc:{k}" for k in range(5)]
    + [f"P_mli:{k}" for k in range(5)]
    + [f"P_pc:{k}" for k in range(5)]
    + ["use_legacy_goc_e_e", "add_noise_mli_pc"])



def _squeeze_lane(a):
    """Drop a trailing singleton SIMD-lane dim (keep 3-dim states)."""
    if a.ndim == 4 and a.shape[-1] == 1:
        return a[..., 0]
    return a


def _builtin_model_table():
    """The generic-model table the extension's build-time kernels describe.

    Read once from ``_cpp.generic_model_table()`` and cached: model id,
    buffer shapes (n_parm/n_cvar/n_svar) and parameter order all come from the
    very table the generated kernels were emitted from, so a stock generic model
    needs no runtime g++ and no Python-side re-derivation of ids or packing
    order.  Empty when the extension was built with
    ``-DTVB_CPP_GENERATE_MODELS=OFF`` (or predates the table), which is the
    signal for the runtime g++/ctypes path to cover every generic model, as it
    did before the built-in table existed.
    """
    global _BUILTIN_TABLE
    if _BUILTIN_TABLE is None:
        from . import _cpp
        getter = getattr(_cpp, "generic_model_table", None)
        _BUILTIN_TABLE = ({} if getter is None else
                          {str(k): dict(v) for k, v in getter().items()})
    return _BUILTIN_TABLE


@dataclasses.dataclass
class ProjectionInfo:
    name: str = ""
    lookup: str = ""
    is_inter: bool = False
    src_sn: int = 0
    tgt_sn: int = 0
    w: np.ndarray = None
    idx: np.ndarray = None
    ptr: np.ndarray = None
    idelays: np.ndarray = None
    horizon: int = 1
    cfun_id: int = 0
    src_cvar: int = 0
    src_cvars_list: list = dataclasses.field(default_factory=lambda: [0])
    n_src_cvars: int = 1
    tgt_cvar: int = 0
    n_cfun_parm: int = 0
    scale: float = 1.0
    ts: float = 1.0
    tgt_state_cvar: int = 0
    cfun_params: np.ndarray = None
    cfun_use_classic: bool = False
    mode_map: np.ndarray = None
    target_scales: np.ndarray = None
    target_cvars_list: list = dataclasses.field(default_factory=lambda: None)

    @property
    def n_tgt_nodes(self):
        return int(self.ptr.shape[0] - 1) if self.ptr is not None else 0


@dataclasses.dataclass
class SubnetworkInfo:
    name: str = ""
    n_nodes: int = 0
    n_svar: int = 0
    n_parm: int = 0
    n_cvar: int = 0
    model_id: int = 0
    model_name: str = ""
    model: object = None
    params: np.ndarray = None
    voi: list = dataclasses.field(default_factory=list)
    dt: float = 0.0
    k: int = 1  # steps per master tick: dt == k * dt0 (multi-dt)
    horizon: int = 1
    n_modes: int = 1
    is_stochastic: bool = False
    noise_nsig: np.ndarray = None
    noise_seed: int = 0
    noise_ntau: float = 0.0
    stimuli: list = dataclasses.field(default_factory=list)
    node_indices: np.ndarray = None

    @property
    def has_stimulus(self):
        return bool(self.stimuli)
    parm_index: dict = dataclasses.field(default_factory=dict)
    integ_id: int = 1
    sv_lo: Optional[np.ndarray] = None
    sv_hi: Optional[np.ndarray] = None
    clamp_indices: Optional[np.ndarray] = None
    clamp_values: Optional[np.ndarray] = None
    runtime_library: Optional[_GeneratedLibrary] = None  # owns the subnet dfun pointer


@dataclasses.dataclass
class NetworkAnalysis:
    subnets: list = dataclasses.field(default_factory=list)
    projections: list = dataclasses.field(default_factory=list)
    dt: float = 0.0

    @property
    def all_projections(self) -> List[ProjectionInfo]:
        return list(self.projections)

    @property
    def subnetworks(self):
        return self.subnets


def _complete_window_istep(
    m, dt: float, scope: str = "regional", clock_name: str = "source"
) -> int:
    """Validate that monitor *m*'s period is an exact positive integer multiple of *dt*."""
    ticks = float(m.period) / float(dt)
    if np.isfinite(ticks):
        nearest = round(ticks)
        if (
            1 <= nearest <= np.iinfo(np.int32).max
            and abs(ticks - nearest) <= 8 * np.spacing(float(nearest))
        ):
            return int(nearest)
    raise ValueError(
        f"C++ {scope} {type(m).__name__} period {m.period!r} must be "
        f"commensurate with {clock_name} dt {dt!r} (a positive integer number of ticks)"
    )


def _checked_voi_list(m, n_src_v: int, scope: str) -> list:
    """Validate monitor variables_of_interest before narrowing to C++ int32."""
    voi = getattr(m, "variables_of_interest", None)
    if voi is None:
        return []
    arr = np.asarray(voi)
    if (
        arr.ndim != 1
        or arr.dtype.kind not in "iu"
        or np.any(arr < 0)
        or np.any(arr >= n_src_v)
    ):
        raise ValueError(f"C++ {scope} require valid observed VOI indices")
    return [int(v) for v in arr.tolist()]


def _validate_spatial_mean_complete(
    m, n_space: int, scope: str, *, check_real_dtype: bool = True
) -> np.ndarray:
    """Validate preconfigured finite 2D spatial_mean weights for complete-window SpatialAverage."""
    weights = getattr(m, "spatial_mean", None)
    if check_real_dtype and weights is not None and np.asarray(weights).dtype.kind not in "fiu":
        raise ValueError(
            f"C++ {scope} SpatialAverage requires real spatial_mean weights"
        )
    if weights is not None:
        with np.errstate(over="ignore"):
            weights_arr = np.asarray(weights, dtype=np.float32, order="C")
    else:
        weights_arr = None
    if (
        weights_arr is None
        or weights_arr.ndim != 2
        or not weights_arr.shape[0]
        or weights_arr.shape[1] != n_space
        or not np.isfinite(weights_arr).all()
    ):
        raise ValueError(
            f"C++ {scope} SpatialAverage complete windows require finite "
            "preconfigured spatial_mean weights with one column per source node"
        )
    return weights_arr


def _validate_regional_projection(m, n_src_v: int, n_space: int) -> None:
    """Validate regional EEG/MEG/iEEG monitor operator and sensor metadata."""
    if getattr(m, "obsnoise", None) is not None:
        raise NotImplementedError("C++ EEG/MEG/iEEG require obsnoise=None")

    _checked_voi_list(m, n_src_v, "EEG/MEG/iEEG")

    gain_raw = m._gain if getattr(m, "_gain_is_explicit", False) else None
    gain = np.asarray(gain_raw)
    if (
        gain.dtype.kind not in "fiu"
        or gain.ndim != 2
        or not gain.shape[0]
        or gain.shape[1] != n_space
    ):
        raise ValueError(
            "C++ EEG/MEG/iEEG require a finite preconfigured sensor-by-local-region gain"
        )
    with np.errstate(over="ignore"):
        gain_f32 = np.array(gain, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(gain_f32).all():
        raise ValueError(
            "C++ EEG/MEG/iEEG require a finite preconfigured sensor-by-local-region gain"
        )

    n_sensors = int(gain_f32.shape[0])
    sensors = getattr(m, "sensors", None)
    labels = usable = None
    if sensors is not None:
        labels = getattr(sensors, "labels", None)
        usable = getattr(sensors, "usable", None)
        if labels is None or np.asarray(labels).shape != (n_sensors,):
            raise ValueError(
                "C++ projection sensor labels must align with gain rows"
            )
        if usable is not None and np.asarray(usable).shape != (n_sensors,):
            raise ValueError(
                "C++ projection usable sensor mask must align with gain rows"
            )

    if isinstance(m, EEG) and getattr(m, "reference", None):
        if labels is None:
            raise ValueError("C++ EEG reference requires ordered sensor labels")
        if str(m.reference).lower() != "average":
            matches = np.flatnonzero(np.asarray(labels) == m.reference)
            if matches.size != 1:
                raise ValueError(
                    f"C++ EEG reference {m.reference!r} must name one sensor"
                )


def _projection_companion_identity(m, dt: float, n_src_v: int) -> tuple:
    """Fingerprint a bare Projection companion monitor for snapshot resume verification."""
    def _arr_id(values):
        if values is None:
            return None
        arr = np.asarray(values, dtype="<f4", order="C")
        if not arr.size:
            return None
        return arr.shape, hashlib.sha256(arr).hexdigest()

    istep = (
        max(1, int(round(float(m.period) / float(dt))))
        if getattr(m, "period", None)
        else 1
    )
    voi_raw = getattr(m, "variables_of_interest", None)
    if voi_raw is None or np.asarray(voi_raw).size == 0:
        voi_tuple = tuple(range(n_src_v))
    else:
        voi_tuple = tuple(int(v) for v in np.asarray(voi_raw).ravel())

    gain_arr = np.ascontiguousarray(m.gain, dtype=np.float32)
    ref_vec = None
    rv = getattr(m, "_ref_vec", None)
    if rv is not None:
        rv_mask = getattr(m, "_ref_vec_mask", None)
        if rv_mask is not None:
            ref_vec = np.zeros(gain_arr.shape[0], dtype=np.float32)
            ref_vec[np.asarray(rv_mask, dtype=bool)] = np.asarray(rv, dtype=np.float32)
        else:
            ref_vec = np.ascontiguousarray(rv, dtype=np.float32).ravel()
    sensors = getattr(m, "sensors", None)
    usable = getattr(sensors, "usable", None) if sensors is not None else None
    usable_id = None
    if usable is not None:
        usable_arr = np.ascontiguousarray(usable, dtype=bool)
        if usable_arr.size:
            usable_id = (usable_arr.shape, hashlib.sha256(usable_arr).hexdigest())
    base_id = (
        istep,
        1,
        float(dt),
        voi_tuple,
        _arr_id(gain_arr),
        _arr_id(ref_vec),
    )
    if usable_id is not None:
        return base_id + (usable_id,)
    return base_id


def _is_stock_v2_monitor(m) -> bool:
    """True when *m* is a stock TVB monitor lowerable directly to ``ir.MonitorSpec``."""
    from tvb.simulator import monitors as tvb_mon

    ir = _cpp.ir
    if isinstance(m, ir.MonitorSpec):
        return True
    stock_types = (
        tvb_mon.BalloonWindkessel,
        tvb_mon.EEG,
        tvb_mon.MEG,
        tvb_mon.iEEG,
        tvb_mon.Projection,
        tvb_mon.BoldRegionROI,
        tvb_mon.Bold,
        tvb_mon.AfferentCouplingTemporalAverage,
        tvb_mon.AfferentCoupling,
        tvb_mon.RawVoi,
        tvb_mon.Raw,
        tvb_mon.SubSample,
        tvb_mon.TemporalAverage,
        tvb_mon.GlobalAverage,
        tvb_mon.SpatialAverage,
    )
    m_cls = type(m)
    base = next((b for b in m_cls.__mro__ if b in stock_types), None)
    if base is None:
        return False
    for meth in ("record", "sample"):
        if getattr(m_cls, meth, None) is not getattr(base, meth, None) or meth in vars(m):
            return False
    return True


def _extract_voi_term_names(model, voi_specs) -> list:
    """Return canonical observed VOI term strings for homogeneous gather checks."""
    ir = _cpp.ir
    svar_names = tuple(str(s) for s in model.state_variables)
    out = []
    for vt in voi_specs:
        if vt.op == ir.VoiOp.Select:
            out.append(svar_names[int(vt.a)])
        elif vt.op == ir.VoiOp.Sum:
            out.append(f"{svar_names[int(vt.a)]}+{svar_names[int(vt.b)]}")
        else:
            out.append(f"{svar_names[int(vt.a)]}-{svar_names[int(vt.b)]}")
    return out


def _network_has_discrete_stim(network_set) -> bool:
    """True if any subnetwork carries a stimulus that requires discrete temporal arrays."""
    from . import ir_adapters as _ir_adapters

    for sn in network_set.subnets:
        for st in (getattr(sn, "stimuli", None) or ()):
            pat = getattr(st, "stimulus", None)
            temp = getattr(pat, "temporal", None) if pat is not None else None
            if not _ir_adapters._is_stock_analytic_temporal_equation(temp):
                return True
    return False


def _build_lightweight_analysis(
    network_set: NetworkSet, net_spec, compiled_net
) -> NetworkAnalysis:
    """Build a lightweight ``NetworkAnalysis`` view directly from v2 ``CompiledNetwork``."""
    ir = _cpp.ir
    subnets_out = []
    for sn, sn_spec, csn in zip(
        network_set.subnets, net_spec.subnets, compiled_net.subnets
    ):
        voi_flat = []
        for vt in sn_spec.voi_specs:
            kind = 0 if vt.op == ir.VoiOp.Select else (2 if vt.op == ir.VoiOp.Sum else 1)
            voi_flat.extend([kind, int(vt.a), int(vt.b)])
        is_stoch = isinstance(sn.scheme, (HeunStochastic, EulerStochastic))
        integ_id = 1 if isinstance(sn.scheme, (HeunDeterministic, HeunStochastic)) else 0
        nsig = None
        seed = 0
        ntau = 0.0
        if is_stoch:
            nz = getattr(sn.scheme, "noise", None)
            if nz is not None:
                nsig = np.asarray(nz.nsig, dtype=np.float64).ravel()
                if nsig.size == 1:
                    nsig = np.full(int(csn.n_svar), float(nsig[0]))
                seed = int(getattr(nz, "noise_seed", 0) or 0)
                ntau = float(getattr(nz, "ntau", 0.0) or 0.0)
        raw_idx = getattr(sn, "node_indices", None)
        node_idx = (
            np.asarray(raw_idx, dtype=np.int64)
            if raw_idx is not None and np.asarray(raw_idx).dtype.kind in "iu"
            else (np.asarray(raw_idx) if raw_idx is not None else None)
        )
        subnets_out.append(SubnetworkInfo(
            name=str(csn.name),
            n_nodes=int(csn.n_nodes),
            n_svar=int(csn.n_svar),
            n_parm=int(csn.n_parm),
            n_cvar=int(csn.n_cvar),
            model_id=int(csn.model_id),
            model_name=str(csn.model_name),
            model=sn.model,
            voi=voi_flat,
            dt=float(csn.dt),
            k=int(csn.K),
            horizon=int(csn.horizon),
            n_modes=int(csn.n_modes),
            is_stochastic=is_stoch,
            noise_nsig=nsig,
            noise_seed=seed,
            noise_ntau=ntau,
            stimuli=list(getattr(sn, "stimuli", None) or ()),
            node_indices=node_idx,
            integ_id=integ_id,
        ))
    return NetworkAnalysis(
        subnets=subnets_out,
        projections=[],
        dt=float(compiled_net.dt0),
    )


class CompiledCppSim:
    """A compiled v2 IR simulation for a NetworkSet; run without re-building."""

    def __init__(
        self,
        backend,
        network_set: NetworkSet,
        net_spec,
        compiled_net,
        width: int = 1,
    ):
        self._backend = backend
        self._network_set = network_set
        self.network_set = network_set
        self._width = int(width)
        self.width = int(width)
        self._enable_kernel_monitors_override = None

        self._net_spec = net_spec
        self._compiled_net = compiled_net
        self.compiled_net = compiled_net
        self._dt0 = float(compiled_net.dt0)
        self.dt0 = self._dt0
        self.subnets = list(compiled_net.subnets)

        self._subnet_names = [str(csn.name) for csn in compiled_net.subnets]
        self._K_list = [int(csn.K) for csn in compiled_net.subnets]
        self._n_svar_list = [int(csn.n_svar) for csn in compiled_net.subnets]
        self._n_nodes_list = [int(csn.n_nodes) for csn in compiled_net.subnets]
        self._n_modes_list = [int(csn.n_modes) for csn in compiled_net.subnets]
        self._n_voi_list = [int(csn.n_voi) for csn in compiled_net.subnets]
        self._n_cvar_list = [int(csn.n_cvar) for csn in compiled_net.subnets]
        self._custom_libs = [
            csn.custom_kernel
            for csn in compiled_net.subnets
            if csn.custom_kernel is not None
        ]
        self._voi_specs = [list(sn_s.voi_specs) for sn_s in net_spec.subnets]
        self._voi_term_names = [
            _extract_voi_term_names(sn.model, vs)
            for sn, vs in zip(network_set.subnets, self._voi_specs)
        ]

        from tvb.simulator import integrators as tvb_integ
        self._has_stochastic = any(
            isinstance(sn.scheme, tvb_integ.IntegratorStochastic)
            for sn in network_set.subnets
        )
        self._has_discrete_stim = _network_has_discrete_stim(network_set)
        self._compiled_nets = {("numpy", 0, None, False): (net_spec, compiled_net)}

        self._analysis = _build_lightweight_analysis(network_set, net_spec, compiled_net)
        self._bold_states = None
        self._cached_key = None
        self._cached_plan = None
        self._cached_runner = None
        self._cached_bold_slots = ()
        self._cached_bold_mon_refs = {}
        self._last_runner = None

    @property
    def enable_kernel_monitors(self) -> bool:
        if self._enable_kernel_monitors_override is not None:
            return bool(self._enable_kernel_monitors_override)
        return bool(getattr(self._backend, "enable_kernel_monitors", True))

    @enable_kernel_monitors.setter
    def enable_kernel_monitors(self, value: bool) -> None:
        self._enable_kernel_monitors_override = bool(value)

    def warmup(self) -> float:
        return 0.0  # no JIT: nothing to warm up

    def _get_compiled_net(
        self,
        rng_mode: str,
        total_steps: int,
        seed_override: Optional[int] = None,
    ):
        """Return ``(net_spec, compiled_net)`` for the requested RNG mode & discrete stim horizon."""
        from . import ir_adapters as _ir_adapters

        ir = _cpp.ir
        eff_rng = rng_mode if self._has_stochastic else "numpy"
        eff_steps = int(total_steps) if self._has_discrete_stim else 0
        clear_mt_state = bool(
            seed_override is not None and self._has_stochastic and eff_rng == "numpy"
        )
        eff_seed = (
            int(seed_override)
            if (seed_override is not None and self._has_stochastic and eff_rng == "philox")
            else None
        )
        key = (eff_rng, eff_steps, eff_seed, clear_mt_state)
        cached = self._compiled_nets.get(key)
        if cached is not None:
            return cached
        # Reuse existing compiled_net if discrete stim length is already long enough
        if self._has_discrete_stim:
            for (k_rng, k_steps, k_seed, k_clear_mt), val in self._compiled_nets.items():
                if (
                    k_rng == eff_rng
                    and k_seed == eff_seed
                    and k_clear_mt == clear_mt_state
                    and k_steps >= eff_steps
                ):
                    return val

        ns_spec, _ = _ir_adapters.lower_mosaic_network(
            self._network_set,
            monitors=[],
            profile=ir.ScientificProfile.MosaicLegacy,
            nstep=eff_steps,
            rng_mode=eff_rng,
        )
        if eff_seed is not None or clear_mt_state:
            subnets_s = list(ns_spec.subnets)
            for sn_s in subnets_s:
                if sn_s.noise.kind != _ir_adapters._noise_kind_disabled():
                    if eff_seed is not None:
                        sn_s.noise.seed = int(eff_seed) & 0xFFFFFFFFFFFFFFFF
                    if clear_mt_state:
                        sn_s.noise.has_mt_state = False
                    # B-05: Clear captured live OU _eta whenever an explicit seed is used
                    # so seeded runs are deterministic and match SweepRunner bit-for-bit.
                    sn_s.noise.init_eta = np.empty(0, dtype=np.float64)
            ns_spec.subnets = subnets_s
        c_net = ir.compile_network(ns_spec)
        # M-09: Evict superseded shorter discrete-stim horizons and cap cache size.
        if self._has_discrete_stim:
            stale_keys = [
                k
                for k in self._compiled_nets
                if k[0] == eff_rng
                and k[2] == eff_seed
                and k[3] == clear_mt_state
                and k[1] < eff_steps
            ]
            for sk in stale_keys:
                self._compiled_nets.pop(sk, None)
        while len(self._compiled_nets) >= 32:
            oldest_k = next(iter(self._compiled_nets))
            self._compiled_nets.pop(oldest_k, None)
        self._compiled_nets[key] = (ns_spec, c_net)
        return ns_spec, c_net

    def _validate_gathered_sources(self, *, strict_for_bw: bool = False) -> bool:
        """Check whether multi-subnet sources form a valid homogeneous canonical regional gather."""
        subnets = list(self._network_set.subnets)
        n_sn = len(subnets)
        if n_sn <= 1:
            return False
        raw_indices = [getattr(sn, "node_indices", None) for sn in subnets]
        if (
            any(ix is None for ix in raw_indices)
            or any(nm != 1 for nm in self._n_modes_list)
            or not self._voi_term_names[0]
            or any(vt != self._voi_term_names[0] for vt in self._voi_term_names[1:])
        ):
            if strict_for_bw:
                raise ValueError(
                    "BalloonWindkessel requires compatible regional sources and explicit node_indices"
                )
            return False

        total_nodes = sum(self._n_nodes_list)
        if total_nodes > np.iinfo(np.int32).max:
            raise ValueError(
                "C++ gathered global complete windows: node gather extent out of range"
            )
        seen = set()
        for nn, ix in zip(self._n_nodes_list, raw_indices):
            arr = np.asarray(ix)
            if (
                nn < 1
                or arr.shape != (nn,)
                or arr.dtype.kind not in "iu"
                or np.any(arr < 0)
                or np.any(arr >= total_nodes)
            ):
                raise ValueError(
                    "C++ gathered global complete windows: invalid node_indices"
                )
            seen.update(int(v) for v in arr.tolist())
        if len(seen) != total_nodes:
            raise ValueError(
                "C++ gathered global complete windows require complete, disjoint node_indices"
            )
        return True

    def _can_global_gather_layout(self) -> tuple:
        """Return ``(layout_ok, has_indices)`` for multi-subnet Global-and-slice execution."""
        subnets = list(self._network_set.subnets)
        if len(subnets) <= 1:
            return False, False
        raw_indices = [getattr(sn, "node_indices", None) for sn in subnets]
        if all(ix is None for ix in raw_indices):
            return True, False
        if any(ix is None for ix in raw_indices):
            return False, False
        total_nodes = sum(self._n_nodes_list)
        seen = set()
        for nn, ix in zip(self._n_nodes_list, raw_indices):
            arr = np.asarray(ix)
            if (
                arr.shape != (nn,)
                or arr.dtype.kind not in "iu"
                or np.any(arr < 0)
                or np.any(arr >= total_nodes)
            ):
                return False, True
            seen.update(int(v) for v in arr.tolist())
        return (len(seen) == total_nodes), True

    def _slice_global_per_subnet(self, d_global: np.ndarray, has_indices: bool) -> list:
        """Slice a Global monitor output ``(T, V, total_nodes, ...)`` back into local subnet order."""
        out = []
        if has_indices:
            for sn in self._network_set.subnets:
                idx = np.asarray(sn.node_indices, dtype=np.intp).ravel()
                out.append(np.ascontiguousarray(d_global[:, :, idx, ...]))
        else:
            off = 0
            for nn in self._n_nodes_list:
                out.append(np.ascontiguousarray(d_global[:, :, off : off + nn, ...]))
                off += nn
        return out

    def _normalize_subnet_monitors(self, subnet_monitors) -> Optional[dict]:
        """Normalize optional per-subnet Recorder monitors into ``{sn.name: [Monitor, ...]}``."""
        if subnet_monitors is None:
            return None
        local_lists = (
            subnet_monitors.values()
            if isinstance(subnet_monitors, dict)
            else subnet_monitors
        )
        if any(
            isinstance(getattr(m, "monitor", m), _REGIONAL_PROJECTION_MONITORS)
            for ms in local_lists
            for m in (ms or ())
        ):
            raise NotImplementedError(
                "C++ EEG/MEG/iEEG cannot be local or Recorder monitors"
            )
        if isinstance(subnet_monitors, dict):
            valid_names = set(self._subnet_names)
            unknown = set(subnet_monitors.keys()) - valid_names
            if unknown:
                raise ValueError(
                    f"Unknown subnetwork(s) {sorted(unknown)} in subnet_monitors; "
                    f"expected subset of {self._subnet_names}."
                )
            return {
                sname: [getattr(m, "monitor", m) for m in (subnet_monitors.get(sname) or ())]
                for sname in self._subnet_names
            }
        return {
            sname: [
                getattr(m, "monitor", m)
                for m in (subnet_monitors[si] if si < len(subnet_monitors) else ())
            ]
            for si, sname in enumerate(self._subnet_names)
        }

    def _plan_run(
        self,
        *,
        nstep: int,
        chunk_size: Optional[int],
        monitors: Optional[list],
        subnet_monitors,
        rng_mode: str,
        kwargs: dict,
    ) -> dict:
        """Validate and lower global + local monitors into v2 ``ir.MonitorSpec`` + Python fallbacks."""
        from . import ir_adapters as _ir_adapters
        from tvb.simulator.monitors import (
            AfferentCoupling,
            AfferentCouplingTemporalAverage,
            Bold,
            BoldRegionROI,
            GlobalAverage,
            Projection,
            Raw,
            RawVoi,
            SpatialAverage,
            SubSample,
            TemporalAverage,
        )

        ir = _cpp.ir
        profile = ir.ScientificProfile.MosaicLegacy
        subnets = list(self._network_set.subnets)
        n_sn = len(subnets)
        dt0 = self._dt0
        same_dt = len({float(sn.scheme.dt) for sn in subnets}) <= 1
        enable_native = bool(self.enable_kernel_monitors)
        sn_mons_map = self._normalize_subnet_monitors(subnet_monitors)

        should_merge = (n_sn > 1) and _can_merge_subnets(self._analysis.subnets)
        gather_ok, gather_has_idx = self._can_global_gather_layout()
        same_voi_cnt = len(set(self._n_voi_list)) == 1
        same_cvar_cnt = len(set(self._n_cvar_list)) == 1
        can_global_state = gather_ok and same_voi_cnt
        can_global_cvar = gather_ok and same_cvar_cnt
        total_nodes = sum(self._n_nodes_list)

        ir_specs: List[ir.MonitorSpec] = []
        # Map of how to unpack ir_specs back into global / local / raw outputs:
        # global_dispatch[mi] = ("single", spec_idx) | ("per_sn", [spec_idx...])
        #                     | ("global_slice", spec_idx) | ("local_zoh", [spec_idx...])
        #                     | ("python", None)
        global_dispatch = {}
        local_dispatch = {sname: {} for sname in self._subnet_names}
        py_global_indices = set()
        sn_py_fallbacks = {sname: [] for sname in self._subnet_names}
        has_py_bold = False
        has_py_tavg = False
        need_py_sn_tavg = False
        need_py_sn_ctavg = False

        # Strict resume metadata
        has_strict_global = False
        has_strict_global_bw = False
        has_strict_local = False
        has_gathered_windows = False
        bw_global_slots = []
        checked_proj_identities = {}
        checked_proj_key = None
        bold_spec_slots = []  # indices in ir_specs that are Bold (for multi-call stock continuation)
        bold_spec_monitors = {}  # spec_idx -> Bold monitor instance
        proj_spec_monitors = {}  # spec_idx -> Projection/EEG/MEG/iEEG monitor instance

        def _append_spec(
            sp: ir.MonitorSpec,
            *,
            is_bold_global: bool = False,
            bold_mon=None,
            proj_mon=None,
        ) -> int:
            idx = len(ir_specs)
            ir_specs.append(sp)
            if is_bold_global:
                bold_spec_slots.append(idx)
                if bold_mon is not None:
                    bold_spec_monitors[idx] = bold_mon
            if proj_mon is not None:
                proj_spec_monitors[idx] = proj_mon
            return idx

        # Pre-check whether global BW or co-clock gathered windows are active
        gathered_sources_checked = None
        has_bw_global = bool(
            monitors and any(isinstance(m, BalloonWindkessel) for m in monitors)
        )

        # ---- 1. Plan global monitors ----
        if monitors is not None:
            for mi, m in enumerate(monitors):
                if isinstance(m, ir.MonitorSpec):
                    sidx = _append_spec(m)
                    global_dispatch[mi] = ("single", sidx)
                    continue

                if isinstance(m, BalloonWindkessel):
                    if not enable_native:
                        raise NotImplementedError(
                            "BalloonWindkessel requires native monitor collection"
                        )
                    if self._width not in (1, 4, 8, 16) or any(
                        nm != 1 for nm in self._n_modes_list
                    ):
                        raise NotImplementedError(
                            "BalloonWindkessel requires a supported SIMD width and one source mode"
                        )
                    if n_sn == 1:
                        if self._K_list[0] != 1 or float(subnets[0].scheme.dt) != dt0:
                            raise NotImplementedError(
                                "BalloonWindkessel requires one source clock"
                            )
                        indices = getattr(subnets[0], "node_indices", None)
                        if indices is not None:
                            idx_arr = np.asarray(indices)
                            if (
                                self._n_nodes_list[0] < 1
                                or idx_arr.shape != (self._n_nodes_list[0],)
                                or idx_arr.dtype.kind not in "iu"
                                or not np.array_equal(
                                    np.sort(idx_arr), np.arange(self._n_nodes_list[0])
                                )
                            ):
                                raise ValueError(
                                    "BalloonWindkessel requires a full regional node permutation "
                                    "when node_indices are supplied"
                                )
                    else:
                        if gathered_sources_checked is None:
                            gathered_sources_checked = self._validate_gathered_sources(
                                strict_for_bw=True
                            )
                        elif not gathered_sources_checked:
                            raise ValueError(
                                "BalloonWindkessel requires compatible regional sources "
                                "and explicit node_indices"
                            )
                    # Period / clock validation (10 ms rules)
                    m._output_ticks(dt0)
                    voi = getattr(m, "variables_of_interest", None)
                    voi_arr = None if voi is None else np.asarray(voi)
                    if (
                        voi_arr is None
                        or voi_arr.shape != (1,)
                        or voi_arr.dtype.kind not in "iu"
                        or not 0 <= int(voi_arr[0]) < self._n_voi_list[0]
                    ):
                        raise ValueError(
                            "BalloonWindkessel requires exactly one valid observed VOI index"
                        )
                    baseline = getattr(m, "drive_baseline", None)
                    scale = getattr(m, "drive_scale", None)
                    if (
                        baseline is None
                        or scale is None
                        or not np.isfinite(baseline)
                        or not np.isfinite(scale)
                    ):
                        raise ValueError(
                            "BalloonWindkessel requires explicit finite drive_baseline and drive_scale"
                        )
                    sp = _ir_adapters._lower_monitor(
                        m,
                        profile=profile,
                        scope=ir.MonitorScope.Global,
                        subnet_idx=0,
                        mode_reduction=ir.ModeReduction.Sum,
                        dt_fallback=dt0,
                        rng_mode=rng_mode,
                        subnet_hint=subnets[0] if n_sn == 1 else None,
                    )
                    sidx = _append_spec(sp)
                    global_dispatch[mi] = ("single", sidx)
                    has_strict_global = True
                    has_strict_global_bw = True
                    bw_global_slots.append(mi)
                    continue

                if isinstance(m, _REGIONAL_PROJECTION_MONITORS):
                    if not enable_native:
                        raise NotImplementedError(
                            "C++ EEG/MEG/iEEG require native monitor collection"
                        )
                    if n_sn != 1:
                        raise NotImplementedError(
                            "C++ EEG/MEG/iEEG require one regional subnetwork"
                        )
                    if (
                        self._width != 1
                        or self._K_list[0] != 1
                        or self._n_modes_list[0] != 1
                        or float(subnets[0].scheme.dt) != dt0
                    ):
                        raise NotImplementedError(
                            "C++ EEG/MEG/iEEG require width 1 and one source clock and mode"
                        )
                    indices = getattr(subnets[0], "node_indices", None)
                    if indices is not None and not np.array_equal(
                        indices, np.arange(self._n_nodes_list[0])
                    ):
                        raise ValueError(
                            "C++ EEG/MEG/iEEG require absent or identity node_indices"
                        )
                    _complete_window_istep(m, dt0)
                    _validate_regional_projection(
                        m, self._n_voi_list[0], self._n_nodes_list[0]
                    )
                    sp = _ir_adapters._lower_monitor(
                        m,
                        profile=profile,
                        scope=ir.MonitorScope.Global,
                        subnet_idx=0,
                        mode_reduction=ir.ModeReduction.Sum,
                        dt_fallback=dt0,
                        rng_mode=rng_mode,
                        subnet_hint=subnets[0],
                    )
                    sidx = _append_spec(sp, proj_mon=m)
                    global_dispatch[mi] = ("single", sidx)
                    has_strict_global = True
                    continue

                is_window_cls = (
                    isinstance(m, (TemporalAverage, GlobalAverage, SpatialAverage))
                    and not isinstance(m, AfferentCouplingTemporalAverage)
                    and _is_stock_v2_monitor(m)
                )

                # Multi-subnet gathered global complete windows
                if (
                    is_window_cls
                    and n_sn > 1
                    and enable_native
                    and self._width == 1
                    and (
                        not isinstance(m, SpatialAverage)
                        or getattr(m, "spatial_mean", None) is not None
                    )
                    and not (
                        isinstance(m, TemporalAverage)
                        and self._bold_states
                        and any(
                            k[0] == "temporal_average" and k[1] == mi
                            for k in self._bold_states
                        )
                    )
                ):
                    if gathered_sources_checked is None:
                        gathered_sources_checked = self._validate_gathered_sources(
                            strict_for_bw=False
                        )
                    if gathered_sources_checked:
                        _complete_window_istep(
                            m, dt0, scope="gathered global", clock_name="master"
                        )
                        _checked_voi_list(
                            m, self._n_voi_list[0], "gathered global complete windows"
                        )
                        if isinstance(m, SpatialAverage):
                            _validate_spatial_mean_complete(
                                m, total_nodes, "gathered global", check_real_dtype=True
                            )
                        sp = _ir_adapters._lower_monitor(
                            m,
                            profile=profile,
                            scope=ir.MonitorScope.Global,
                            subnet_idx=0,
                            mode_reduction=ir.ModeReduction.Sum,
                            dt_fallback=dt0,
                            rng_mode=rng_mode,
                            subnet_hint=None,
                        )
                        sidx = _append_spec(sp)
                        global_dispatch[mi] = ("single", sidx)
                        has_strict_global = True
                        has_gathered_windows = True
                        continue

                # Single-subnet regional complete windows (1-mode)
                if is_window_cls and n_sn == 1 and self._n_modes_list[0] == 1:
                    if not enable_native:
                        raise NotImplementedError(
                            "C++ regional complete windows require native monitor collection"
                        )
                    if (
                        self._width != 1
                        or self._K_list[0] != 1
                        or float(subnets[0].scheme.dt) != dt0
                    ):
                        raise NotImplementedError(
                            "C++ regional complete windows require width 1 and one source clock and mode"
                        )
                    _complete_window_istep(m, dt0)
                    _checked_voi_list(
                        m, self._n_voi_list[0], "regional complete windows"
                    )
                    if isinstance(m, SpatialAverage):
                        _validate_spatial_mean_complete(
                            m, self._n_nodes_list[0], "regional", check_real_dtype=False
                        )
                    sp = _ir_adapters._lower_monitor(
                        m,
                        profile=profile,
                        scope=ir.MonitorScope.Global,
                        subnet_idx=0,
                        mode_reduction=ir.ModeReduction.Sum,
                        dt_fallback=dt0,
                        rng_mode=rng_mode,
                        subnet_hint=subnets[0],
                    )
                    sidx = _append_spec(sp)
                    global_dispatch[mi] = ("single", sidx)
                    has_strict_global = True
                    continue

                # Bare Projection validation
                if isinstance(m, Projection):
                    if (
                        getattr(m, "_gain", None) is None
                        and getattr(m, "projection", None) is None
                    ):
                        raise ValueError(
                            f"Projection monitor {type(m).__name__} has no gain matrix "
                            "configured. Set the gain matrix before running (e.g. via "
                            "config_for_sim or by setting m._gain directly)."
                        )

                # BoldRegionROI: always native v2 IR
                if isinstance(m, BoldRegionROI) and _is_stock_v2_monitor(m):
                    if n_sn == 1:
                        sp = _ir_adapters._lower_monitor(
                            m,
                            profile=profile,
                            scope=ir.MonitorScope.Global,
                            subnet_idx=0,
                            mode_reduction=ir.ModeReduction.Sum,
                            dt_fallback=dt0,
                            rng_mode=rng_mode,
                            subnet_hint=subnets[0],
                        )
                        sidx = _append_spec(sp, is_bold_global=True, bold_mon=m)
                        global_dispatch[mi] = ("single", sidx)
                    else:
                        sidxs = []
                        for si, sn_obj in enumerate(subnets):
                            sp = _ir_adapters._lower_monitor(
                                m,
                                profile=profile,
                                scope=ir.MonitorScope.Local,
                                subnet_idx=si,
                                mode_reduction=ir.ModeReduction.Sum,
                                dt_fallback=dt0,
                                rng_mode=rng_mode,
                                subnet_hint=sn_obj,
                            )
                            sp.use_master_clock = True
                            sidxs.append(
                                _append_spec(sp, is_bold_global=True, bold_mon=m)
                            )
                        global_dispatch[mi] = ("per_sn", sidxs)
                    has_strict_global = True
                    continue

                # Check whether this monitor can run natively on v2 IR
                can_native = enable_native and _is_stock_v2_monitor(m)
                if can_native and self._bold_states is not None:
                    if isinstance(m, Bold) and any(
                        k[0] == "bold" and k[1] == mi for k in self._bold_states
                    ):
                        can_native = False
                    elif (
                        isinstance(m, TemporalAverage)
                        and not isinstance(m, AfferentCouplingTemporalAverage)
                        and any(
                            k[0] == "temporal_average" and k[1] == mi
                            for k in self._bold_states
                        )
                    ):
                        can_native = False

                is_bare_proj = (
                    isinstance(m, Projection)
                    and not isinstance(m, _REGIONAL_PROJECTION_MONITORS)
                )

                if can_native and (
                    isinstance(m, (GlobalAverage, SpatialAverage)) or is_bare_proj
                ):
                    if should_merge or n_sn == 1:
                        t_nodes = total_nodes if should_merge else self._n_nodes_list[0]
                        sm_raw = getattr(m, "spatial_mean", None)
                        if isinstance(m, SpatialAverage):
                            if sm_raw is not None and (
                                np.asarray(sm_raw).ndim != 2
                                or np.asarray(sm_raw).shape[1] != t_nodes
                            ):
                                can_native = False
                        elif isinstance(m, Projection):
                            if (
                                (n_sn > 1 and not can_global_state)
                                or np.asarray(m.gain).ndim != 2
                                or np.asarray(m.gain).shape[1] != t_nodes
                            ):
                                can_native = False
                        if can_native:
                            if is_bare_proj:
                                _complete_window_istep(
                                    m,
                                    dt0,
                                    scope="global",
                                    clock_name=("master" if n_sn > 1 else "source"),
                                )
                            if isinstance(m, SpatialAverage) and sm_raw is None:
                                sm_eye = np.eye(max(1, t_nodes), dtype=np.float32)
                                sp = ir.MonitorSpec()
                                sp.kind = ir.MonitorKind.SpatialAverage
                                sp.scope = ir.MonitorScope.Global
                                sp.subnet_idx = 0
                                sp.period = float(m.period) if getattr(m, "period", None) else dt0
                                sp.voi_indices = _ir_adapters._monitor_voi_indices(m)
                                sp.sample_mode = ir.SampleMode.WindowAverage
                                sp.mode_reduction = ir.ModeReduction.Sum
                                sp.spatial_rows = int(sm_eye.shape[0])
                                sp.spatial_cols = int(sm_eye.shape[1])
                                sp.spatial_mean = sm_eye.ravel()
                            else:
                                sp = _ir_adapters._lower_monitor(
                                    m,
                                    profile=profile,
                                    scope=ir.MonitorScope.Global,
                                    subnet_idx=0,
                                    mode_reduction=ir.ModeReduction.Sum,
                                    dt_fallback=dt0,
                                    rng_mode=rng_mode,
                                    subnet_hint=subnets[0] if (n_sn == 1 or should_merge) else None,
                                )
                            sidx = _append_spec(
                                sp, proj_mon=(m if isinstance(m, Projection) else None)
                            )
                            global_dispatch[mi] = ("single", sidx)
                            continue
                    else:
                        # Unmerged multi-subnet GlobalAverage / SpatialAverage / Projection
                        if isinstance(m, SpatialAverage):
                            sm_raw = getattr(m, "spatial_mean", None)
                            if sm_raw is not None:
                                sm_arr = np.asarray(sm_raw)
                                if sm_arr.ndim != 2 or not all(
                                    nn == sm_arr.shape[1] for nn in self._n_nodes_list
                                ):
                                    can_native = False
                        elif isinstance(m, Projection):
                            g_arr = np.asarray(m.gain)
                            if g_arr.ndim != 2 or not all(
                                nn == g_arr.shape[1] for nn in self._n_nodes_list
                            ):
                                can_native = False
                        if can_native and same_dt:
                            if is_bare_proj:
                                _complete_window_istep(
                                    m, dt0, scope="global", clock_name="master"
                                )
                            sidxs = []
                            for si, sn_obj in enumerate(subnets):
                                if isinstance(m, SpatialAverage) and getattr(m, "spatial_mean", None) is None:
                                    sm_eye = np.eye(max(1, self._n_nodes_list[si]), dtype=np.float32)
                                    sp = ir.MonitorSpec()
                                    sp.kind = ir.MonitorKind.SpatialAverage
                                    sp.scope = ir.MonitorScope.Local
                                    sp.subnet_idx = si
                                    sp.period = float(m.period) if getattr(m, "period", None) else dt0
                                    sp.voi_indices = _ir_adapters._monitor_voi_indices(m)
                                    sp.sample_mode = ir.SampleMode.WindowAverage
                                    sp.mode_reduction = ir.ModeReduction.Sum
                                    sp.spatial_rows = int(sm_eye.shape[0])
                                    sp.spatial_cols = int(sm_eye.shape[1])
                                    sp.spatial_mean = sm_eye.ravel()
                                else:
                                    sp = _ir_adapters._lower_monitor(
                                        m,
                                        profile=profile,
                                        scope=ir.MonitorScope.Local,
                                        subnet_idx=si,
                                        mode_reduction=ir.ModeReduction.Sum,
                                        dt_fallback=dt0,
                                        rng_mode=rng_mode,
                                        subnet_hint=sn_obj,
                                    )
                                sidxs.append(
                                    _append_spec(
                                        sp, proj_mon=(m if isinstance(m, Projection) else None)
                                    )
                                )
                            global_dispatch[mi] = ("per_sn", sidxs)
                            continue
                        elif can_native and not same_dt and isinstance(m, SpatialAverage) and getattr(m, "spatial_mean", None) is None and can_global_state:
                            # Identity spatial_mean on multi-dt unmerged: equivalent to master-grid TemporalAverage sliced per subnet
                            sp = ir.MonitorSpec()
                            sp.kind = ir.MonitorKind.TemporalAverage
                            sp.scope = ir.MonitorScope.Global
                            sp.subnet_idx = 0
                            sp.period = float(m.period) if getattr(m, "period", None) else dt0
                            sp.voi_indices = _ir_adapters._monitor_voi_indices(m)
                            sp.sample_mode = ir.SampleMode.WindowAverage
                            sp.mode_reduction = ir.ModeReduction.Sum
                            sidx = _append_spec(sp)
                            global_dispatch[mi] = ("global_slice", sidx)
                            continue
                        else:
                            can_native = False

                if can_native:
                    is_aff = isinstance(m, (AfferentCoupling, AfferentCouplingTemporalAverage))
                    is_bold_m = isinstance(m, Bold) and not isinstance(m, BoldRegionROI)
                    m_mode_red = (
                        ir.ModeReduction.Preserve
                        if is_aff
                        else ir.ModeReduction.Sum
                    )
                    if same_dt or n_sn == 1:
                        sidxs = []
                        for si, sn_obj in enumerate(subnets):
                            sp = _ir_adapters._lower_monitor(
                                m,
                                profile=profile,
                                scope=ir.MonitorScope.Local,
                                subnet_idx=si,
                                mode_reduction=m_mode_red,
                                dt_fallback=dt0,
                                rng_mode=rng_mode,
                                subnet_hint=sn_obj,
                            )
                            sidxs.append(
                                _append_spec(
                                    sp,
                                    is_bold_global=is_bold_m,
                                    bold_mon=(m if is_bold_m else None),
                                )
                            )
                        global_dispatch[mi] = ("per_sn", sidxs)
                        if is_bold_m:
                            has_strict_global = True
                    elif (is_aff and can_global_cvar) or (not is_aff and can_global_state):
                        # Multi-dt per-subnet monitor on master clock dt0:
                        # execute once as Global (cadence_K=1) and slice back per subnet.
                        sp = _ir_adapters._lower_monitor(
                            m,
                            profile=profile,
                            scope=ir.MonitorScope.Global,
                            subnet_idx=0,
                            mode_reduction=m_mode_red,
                            dt_fallback=dt0,
                            rng_mode=rng_mode,
                            subnet_hint=None,
                        )
                        sidx = _append_spec(
                            sp,
                            is_bold_global=is_bold_m,
                            bold_mon=(m if is_bold_m else None),
                        )
                        global_dispatch[mi] = ("global_slice", sidx)
                        if is_bold_m:
                            has_strict_global = True
                    elif is_aff:
                        # R6-B1: Heterogeneous multi-dt explicit AfferentCoupling*
                        # monitors observe natively on master clock dt0 so off-tick
                        # stimuli and master-grid coupling are never dropped.
                        sidxs = []
                        for si, sn_obj in enumerate(subnets):
                            sp = _ir_adapters._lower_monitor(
                                m,
                                profile=profile,
                                scope=ir.MonitorScope.Local,
                                subnet_idx=si,
                                mode_reduction=m_mode_red,
                                dt_fallback=dt0,
                                rng_mode=rng_mode,
                                subnet_hint=sn_obj,
                            )
                            sp.use_master_clock = True
                            sidxs.append(_append_spec(sp))
                        global_dispatch[mi] = ("per_sn", sidxs)
                    elif isinstance(m, (Raw, RawVoi)):
                        # Heterogeneous multi-dt point Raw: Local + ZOH expand
                        sidxs = []
                        for si, sn_obj in enumerate(subnets):
                            sp = _ir_adapters._lower_monitor(
                                m,
                                profile=profile,
                                scope=ir.MonitorScope.Local,
                                subnet_idx=si,
                                mode_reduction=m_mode_red,
                                dt_fallback=float(sn_obj.scheme.dt),
                                rng_mode=rng_mode,
                                subnet_hint=sn_obj,
                            )
                            sidxs.append(_append_spec(sp))
                        global_dispatch[mi] = ("local_zoh", sidxs)
                    else:
                        # Heterogeneous multi-dt periodic monitor: Python fallback on master-grid ZOH Raw
                        py_global_indices.add(mi)
                        global_dispatch[mi] = ("python", None)
                        if is_bold_m:
                            has_py_bold = True
                        if isinstance(m, TemporalAverage):
                            has_py_tavg = True
                else:
                    py_global_indices.add(mi)
                    global_dispatch[mi] = ("python", None)
                    if isinstance(m, Bold):
                        has_py_bold = True
                    if isinstance(m, TemporalAverage):
                        has_py_tavg = True

            # R5-M5: Preflight-validate host-routed Projection monitors BEFORE
            # compiling or advancing any runner so refusals never mutate state/RNG.
            for mi in py_global_indices:
                m_py = monitors[mi]
                if isinstance(m_py, Projection):
                    if not hasattr(m_py, "_gain") or m_py._gain is None:
                        raise ValueError(
                            f"Projection monitor {type(m_py).__name__} has no gain matrix "
                            "configured. Set the gain matrix before running."
                        )
                    if getattr(m_py, "obsnoise", None) is not None:
                        raise NotImplementedError(
                            f"Host fallback for {type(m_py).__name__} does not support obsnoise; "
                            "use native kernel monitors (enable_kernel_monitors=True) or set obsnoise=None."
                        )

            # Checked global Projection companion enforcement (BW or co-clock gathered windows)
            checked_proj_companions = bool(
                has_bw_global or (has_gathered_windows and should_merge)
            )
            if checked_proj_companions:
                checked_proj_key = (
                    "bw_projection_identities"
                    if has_bw_global
                    else "coclock_projection_identities"
                )
                for mi, m in enumerate(monitors):
                    if isinstance(m, Projection) and not isinstance(m, _REGIONAL_PROJECTION_MONITORS):
                        if getattr(m, "obsnoise", None) is not None:
                            raise NotImplementedError(
                                "C++ checked global Projection companions require obsnoise=None"
                            )
                        checked_proj_identities[mi] = _projection_companion_identity(
                            m, dt0, self._n_voi_list[0]
                        )

        # Resolve effective chunk_size and validate monitors vs chunk_size
        eff_chunk_size = chunk_size
        if eff_chunk_size is None:
            if has_bw_global and monitors is not None:
                companions = [m for m in monitors if not isinstance(m, BalloonWindkessel)]
                if companions:
                    eff_chunk_size = _compute_chunk_size(companions, dt0)
                else:
                    bw_isteps = [
                        m._output_ticks(dt0)
                        for m in monitors
                        if isinstance(m, BalloonWindkessel)
                    ]
                    eff_chunk_size = min(nstep or 1, *bw_isteps)
            else:
                eff_chunk_size = (
                    _compute_chunk_size(monitors, dt0) if monitors is not None else 1
                )
        if monitors is not None:
            self._backend._validate_monitors(monitors, eff_chunk_size)

        # ---- 2. Plan per-subnet Recorder monitors ----
        if sn_mons_map is not None:
            for si, sn in enumerate(subnets):
                sn_dt = float(sn.scheme.dt)
                for ri, rm in enumerate(sn_mons_map.get(sn.name, ())):
                    if isinstance(rm, ir.MonitorSpec):
                        sidx = _append_spec(rm)
                        local_dispatch[sn.name][ri] = sidx
                        continue

                    if isinstance(rm, BalloonWindkessel):
                        if not enable_native:
                            raise NotImplementedError(
                                "BalloonWindkessel requires native monitor collection for local Recorders"
                            )
                        if self._width not in (1, 4, 8, 16):
                            raise NotImplementedError(
                                "BalloonWindkessel local Recorders require one of the SIMD widths 1, 4, 8 or 16"
                            )
                        if self._n_modes_list[si] != 1:
                            raise NotImplementedError(
                                "BalloonWindkessel local Recorders require one source mode"
                            )
                        rm._output_ticks(sn_dt)
                        voi = getattr(rm, "variables_of_interest", None)
                        if (
                            voi is None
                            or np.shape(voi) != (1,)
                            or np.asarray(voi).dtype.kind not in "iu"
                            or not 0 <= int(voi[0]) < self._n_voi_list[si]
                        ):
                            raise ValueError(
                                "BalloonWindkessel local Recorders require exactly one valid observed VOI index"
                            )
                        baseline = getattr(rm, "drive_baseline", None)
                        scale = getattr(rm, "drive_scale", None)
                        if (
                            baseline is None
                            or scale is None
                            or not np.isfinite(baseline)
                            or not np.isfinite(scale)
                        ):
                            raise ValueError(
                                "BalloonWindkessel local Recorders require explicit finite "
                                "drive_baseline and drive_scale"
                            )
                        sp = _ir_adapters._lower_monitor(
                            rm,
                            profile=profile,
                            scope=ir.MonitorScope.Local,
                            subnet_idx=si,
                            mode_reduction=ir.ModeReduction.Sum,
                            dt_fallback=sn_dt,
                            rng_mode=rng_mode,
                            subnet_hint=sn,
                        )
                        sidx = _append_spec(sp)
                        local_dispatch[sn.name][ri] = sidx
                        if isinstance(rm, Bold):
                            has_strict_local = True
                        has_strict_local = True
                        continue

                    if (
                        isinstance(rm, (TemporalAverage, GlobalAverage, SpatialAverage))
                        and not isinstance(rm, AfferentCouplingTemporalAverage)
                        and _is_stock_v2_monitor(rm)
                    ):
                        if not enable_native or self._width != 1 or self._n_modes_list[si] != 1:
                            raise NotImplementedError(
                                "C++ Recorder complete windows require native collection, width 1 and one source mode"
                            )
                        _complete_window_istep(rm, sn_dt, scope="Recorder")
                        _checked_voi_list(rm, self._n_voi_list[si], "Recorder complete windows")
                        if isinstance(rm, SpatialAverage):
                            _validate_spatial_mean_complete(
                                rm, self._n_nodes_list[si], "Recorder", check_real_dtype=True
                            )
                        sp = _ir_adapters._lower_monitor(
                            rm,
                            profile=profile,
                            scope=ir.MonitorScope.Local,
                            subnet_idx=si,
                            mode_reduction=ir.ModeReduction.Sum,
                            dt_fallback=sn_dt,
                            rng_mode=rng_mode,
                            subnet_hint=sn,
                        )
                        sidx = _append_spec(sp)
                        local_dispatch[sn.name][ri] = sidx
                        if isinstance(rm, Bold):
                            has_strict_local = True
                        has_strict_local = True
                        continue

                    if enable_native and _is_stock_v2_monitor(rm):
                        rm_mode_red = (
                            ir.ModeReduction.Preserve
                            if isinstance(
                                rm, (AfferentCoupling, AfferentCouplingTemporalAverage)
                            )
                            else ir.ModeReduction.Sum
                        )
                        sp = _ir_adapters._lower_monitor(
                            rm,
                            profile=profile,
                            scope=ir.MonitorScope.Local,
                            subnet_idx=si,
                            mode_reduction=rm_mode_red,
                            dt_fallback=sn_dt,
                            rng_mode=rng_mode,
                            subnet_hint=sn,
                        )
                        sidx = _append_spec(
                            sp, proj_mon=(rm if isinstance(rm, Projection) else None)
                        )
                        local_dispatch[sn.name][ri] = sidx
                        if isinstance(rm, Bold):
                            has_strict_local = True
                    else:
                        if isinstance(rm, Projection):
                            if not hasattr(rm, "_gain") or rm._gain is None:
                                raise ValueError(
                                    f"Projection monitor {type(rm).__name__} has no gain matrix "
                                    "configured. Set the gain matrix before running."
                                )
                            if getattr(rm, "obsnoise", None) is not None:
                                raise NotImplementedError(
                                    f"Host fallback for {type(rm).__name__} does not support obsnoise; "
                                    "use native kernel monitors (enable_kernel_monitors=True) or set obsnoise=None."
                                )
                        sn_py_fallbacks[sn.name].append((ri, rm))
                        need_py_sn_tavg = True
                        if isinstance(rm, AfferentCoupling):
                            need_py_sn_ctavg = True

        # ---- 3. Plan raw state / coupling streams (monitors=None OR Python fallbacks) ----
        need_raw = (
            (monitors is None and subnet_monitors is None)
            or bool(py_global_indices)
            or need_py_sn_tavg
        )
        need_ctavg = (
            (monitors is None and subnet_monitors is None)
            or bool(py_global_indices)
            or need_py_sn_ctavg
        )

        raw_state_plan = None   # ("local", [idx...]) | ("global_slice", idx) | ("local_zoh", [idx...])
        raw_coup_plan = None
        if need_raw:
            if same_dt or n_sn == 1:
                sidxs = []
                for si in range(n_sn):
                    sp = ir.MonitorSpec()
                    sp.kind = ir.MonitorKind.Raw
                    sp.scope = ir.MonitorScope.Local
                    sp.subnet_idx = si
                    sp.sample_mode = ir.SampleMode.Point
                    sp.mode_reduction = ir.ModeReduction.Sum
                    sp.mosaic_legacy_timestamps = True
                    sidxs.append(_append_spec(sp))
                raw_state_plan = ("local", sidxs)
            elif can_global_state:
                sp = ir.MonitorSpec()
                sp.kind = ir.MonitorKind.Raw
                sp.scope = ir.MonitorScope.Global
                sp.subnet_idx = 0
                sp.sample_mode = ir.SampleMode.Point
                sp.mode_reduction = ir.ModeReduction.Sum
                sp.mosaic_legacy_timestamps = True
                raw_state_plan = ("global_slice", _append_spec(sp))
            else:
                sidxs = []
                for si in range(n_sn):
                    sp = ir.MonitorSpec()
                    sp.kind = ir.MonitorKind.Raw
                    sp.scope = ir.MonitorScope.Local
                    sp.subnet_idx = si
                    sp.sample_mode = ir.SampleMode.Point
                    sp.mode_reduction = ir.ModeReduction.Sum
                    sp.mosaic_legacy_timestamps = True
                    sidxs.append(_append_spec(sp))
                raw_state_plan = ("local_zoh", sidxs)

        if need_ctavg:
            if same_dt or n_sn == 1:
                sidxs = []
                for si in range(n_sn):
                    sp = ir.MonitorSpec()
                    sp.kind = ir.MonitorKind.AfferentCoupling
                    sp.scope = ir.MonitorScope.Local
                    sp.subnet_idx = si
                    sp.sample_mode = ir.SampleMode.Point
                    sp.mode_reduction = ir.ModeReduction.Preserve
                    sp.post_step = False
                    sp.mosaic_legacy_timestamps = True
                    sidxs.append(_append_spec(sp))
                raw_coup_plan = ("local", sidxs)
            elif can_global_cvar:
                sp = ir.MonitorSpec()
                sp.kind = ir.MonitorKind.AfferentCoupling
                sp.scope = ir.MonitorScope.Global
                sp.subnet_idx = 0
                sp.sample_mode = ir.SampleMode.Point
                sp.mode_reduction = ir.ModeReduction.Preserve
                sp.post_step = False
                sp.mosaic_legacy_timestamps = True
                raw_coup_plan = ("global_slice", _append_spec(sp))
            else:
                # R6-B1: Observe heterogeneous multi-dt local afferent coupling
                # natively on the master clock dt0 (use_master_clock=True) so
                # off-tick stimuli and master-grid coupling are never dropped.
                sidxs = []
                for si in range(n_sn):
                    sp = ir.MonitorSpec()
                    sp.kind = ir.MonitorKind.AfferentCoupling
                    sp.scope = ir.MonitorScope.Local
                    sp.subnet_idx = si
                    sp.sample_mode = ir.SampleMode.Point
                    sp.mode_reduction = ir.ModeReduction.Preserve
                    sp.post_step = False
                    sp.mosaic_legacy_timestamps = True
                    sp.use_master_clock = True
                    sidxs.append(_append_spec(sp))
                raw_coup_plan = ("local", sidxs)

        return {
            "ir_specs": ir_specs,
            "sn_mons_map": sn_mons_map,
            "global_dispatch": global_dispatch,
            "local_dispatch": local_dispatch,
            "py_global_indices": py_global_indices,
            "sn_py_fallbacks": sn_py_fallbacks,
            "has_py_bold": has_py_bold,
            "has_py_tavg": has_py_tavg,
            "need_py_sn_tavg": need_py_sn_tavg,
            "need_py_sn_ctavg": need_py_sn_ctavg,
            "need_raw": need_raw,
            "need_ctavg": need_ctavg,
            "raw_state_plan": raw_state_plan,
            "raw_coup_plan": raw_coup_plan,
            "chunk_size": int(eff_chunk_size) if eff_chunk_size else 1,
            "gather_has_idx": gather_has_idx,
            "has_strict_global": has_strict_global,
            "has_strict_global_bw": has_strict_global_bw,
            "has_strict_local": has_strict_local,
            "checked_proj_identities": checked_proj_identities,
            "checked_proj_key": checked_proj_key,
            "bold_spec_slots": tuple(bold_spec_slots),
            "bold_spec_monitors": bold_spec_monitors,
            "proj_spec_monitors": proj_spec_monitors,
        }

    def _normalize_initial_states_w1(self, initial_states) -> List[np.ndarray]:
        """Normalize per-subnet initial states to ``(n_svar, n_nodes, n_modes)`` float32."""
        out: List[np.ndarray] = []
        for si in range(len(self._subnet_names)):
            shape = (self._n_svar_list[si], self._n_nodes_list[si], self._n_modes_list[si])
            if initial_states is not None and si < len(initial_states) and initial_states[si] is not None:
                arr = np.ascontiguousarray(initial_states[si], dtype=np.float32)
                if arr.ndim == 4 and arr.shape[-1] == 1:
                    arr = arr[..., 0]
                out.append(np.ascontiguousarray(arr.reshape(shape), dtype=np.float32))
            else:
                out.append(np.zeros(shape, dtype=np.float32))
        return out

    def _normalize_initial_states_wide(self, initial_states):
        """Normalize per-subnet initial states for ``width > 1``.

        Returns ``(sweep_ics, per_lane_ics, all_lanes_identical)``.
        """
        W = self._width
        sweep_ics = []
        per_lane_ics = [[] for _ in range(W)]
        all_identical = True
        for si in range(len(self._subnet_names)):
            shape = (self._n_svar_list[si], self._n_nodes_list[si], self._n_modes_list[si])
            if initial_states is not None and si < len(initial_states) and initial_states[si] is not None:
                arr = np.ascontiguousarray(initial_states[si], dtype=np.float32)
                if arr.ndim == 4 and arr.shape == shape + (W,):
                    # Trailing width axis -> move lane axis to front for SweepConfig
                    sw_arr = np.ascontiguousarray(np.moveaxis(arr, -1, 0), dtype=np.float32)
                    sweep_ics.append(sw_arr)
                    for lane in range(W):
                        per_lane_ics[lane].append(np.ascontiguousarray(arr[..., lane], dtype=np.float32))
                        if lane > 0 and not np.array_equal(arr[..., lane], arr[..., 0]):
                            all_identical = False
                else:
                    base = np.ascontiguousarray(arr.reshape(shape), dtype=np.float32)
                    sweep_ics.append(base)
                    for lane in range(W):
                        per_lane_ics[lane].append(base)
            else:
                base = np.zeros(shape, dtype=np.float32)
                sweep_ics.append(base)
                for lane in range(W):
                    per_lane_ics[lane].append(base)
        return sweep_ics, per_lane_ics, all_identical

    @staticmethod
    def _wrap_progress(progress):
        if progress is None or progress is False or not callable(progress):
            return None

        def _cb(done, total, cur_t):
            try:
                res = progress(done, total, cur_t)
            except TypeError:
                try:
                    res = progress(done, total)
                except TypeError:
                    res = progress(done)
            if isinstance(res, bool) and not res:
                return False
            return True

        return _cb

    def _run_ir_runner(
        self,
        runner,
        compiled_net,
        nstep: int,
        rng_mode: str,
        *,
        resuming: bool,
        x0_list: Optional[List[np.ndarray]],
        seed: Optional[int],
        progress,
        sync_noise: bool = True,
        mt_seed_row: Optional[int] = None,
        init_ou_etas: Optional[dict] = None,
        proj_spec_monitors: Optional[dict] = None,
        finalize_on_complete: bool = True,
    ):
        """Seed RNG / OU state (if fresh run), advance ``IrRunner``, and sync back."""
        from . import ir_adapters as _ir_adapters
        from tvb.simulator import integrators as tvb_integ

        ir = _cpp.ir

        if not resuming and x0_list is not None:
            for si, x0 in enumerate(x0_list):
                runner.set_initial_state(si, x0)

        if not resuming and self._has_stochastic:
            for si, sn in enumerate(self._network_set.subnets):
                if isinstance(sn.scheme, tvb_integ.IntegratorStochastic):
                    nz = getattr(sn.scheme, "noise", None)
                    if nz is None:
                        continue
                    ntau = float(np.asarray(getattr(nz, "ntau", 0.0)).ravel()[0])
                    if rng_mode == "numpy":
                        if seed is not None:
                            sn_seed = int(getattr(nz, "noise_seed", 42))
                            row_arg = 0 if mt_seed_row is None else int(mt_seed_row)
                            if hasattr(ir, "_mix_mt_seed"):
                                mixed = int(
                                    ir._mix_mt_seed(
                                        int(seed) & 0xFFFFFFFFFFFFFFFF,
                                        row_arg & 0xFFFFFFFFFFFFFFFF,
                                        int(si),
                                        sn_seed & 0xFFFFFFFFFFFFFFFF,
                                    )
                                )
                            else:
                                mixed = (int(seed) + si) & 0xFFFFFFFF
                            rs = np.random.RandomState(mixed)
                            if ntau > 0.0:
                                csn = compiled_net.subnets[si]
                                int_elems = (
                                    int(csn.n_int_svar)
                                    * int(csn.n_nodes)
                                    * int(csn.n_modes)
                                )
                                eta0 = rs.normal(size=int_elems)
                                runner.set_ou_eta(si, np.ascontiguousarray(eta0, dtype=np.float64))
                            runner.set_mt_state(si, _ir_adapters._extract_mt_state(rs))
                        else:
                            rs = getattr(nz, "random_stream", None)
                            if rs is not None:
                                runner.set_mt_state(si, _ir_adapters._extract_mt_state(rs))
                            if ntau > 0.0:
                                eta = (
                                    init_ou_etas.get(si)
                                    if init_ou_etas is not None
                                    else getattr(nz, "_eta", None)
                                )
                                if eta is not None:
                                    runner.set_ou_eta(
                                        si, np.ascontiguousarray(eta, dtype=np.float64).ravel()
                                    )
                    elif seed is None and ntau > 0.0:
                        # Live Philox continuation: load live/snapshotted OU _eta.
                        # Seeded Philox already drew deterministic OU _eta from the seed.
                        eta = (
                            init_ou_etas.get(si)
                            if init_ou_etas is not None
                            else getattr(nz, "_eta", None)
                        )
                        if eta is not None:
                            runner.set_ou_eta(
                                si, np.ascontiguousarray(eta, dtype=np.float64).ravel()
                            )

        cb = self._wrap_progress(progress)
        try:
            if cb is not None and int(nstep) > 0:
                done = runner.advance(int(nstep), cb)
                if (
                    finalize_on_complete
                    and done == int(nstep)
                    and hasattr(runner, "finalize_partial_tails")
                ):
                    runner.finalize_partial_tails()
                raw_streams = runner.drain()
            elif not finalize_on_complete:
                if int(nstep) > 0:
                    runner.advance(int(nstep))
                raw_streams = runner.drain()
            else:
                raw_streams = runner.run(int(nstep))
        finally:
            if (
                sync_noise
                and seed is None
                and not (hasattr(runner, "has_terminal_error") and runner.has_terminal_error())
            ):
                if self._has_stochastic:
                    for si, sn in enumerate(self._network_set.subnets):
                        if isinstance(sn.scheme, tvb_integ.IntegratorStochastic):
                            _ir_adapters._sync_noise_from_runner(
                                getattr(sn.scheme, "noise", None),
                                runner,
                                si,
                                compiled_net.subnets[si],
                                sn.model,
                                sync_mt=(rng_mode == "numpy"),
                            )
                if proj_spec_monitors:
                    for p_slot, p_mon in proj_spec_monitors.items():
                        obs = getattr(p_mon, "obsnoise", None)
                        if obs is None:
                            continue
                        try:
                            pst = runner.export_monitor_projection_state(int(p_slot))
                        except Exception:
                            continue
                        if rng_mode == "numpy" and getattr(pst, "has_mt", False):
                            obs_rs = getattr(obs, "random_stream", None)
                            if obs_rs is not None:
                                _ir_adapters._apply_mt_state(obs_rs, pst.mt_state)
                        ou_eta_p = getattr(pst, "ou_eta", None)
                        if ou_eta_p is not None and len(ou_eta_p) > 0:
                            cur_eta = getattr(obs, "_eta", None)
                            eta_arr = np.asarray(ou_eta_p, dtype=np.float64)
                            n_sens_p = int(getattr(pst, "n_sensors", 0))
                            n_voi_p = int(getattr(pst, "n_voi", 1))
                            if cur_eta is not None:
                                cur_arr = np.asarray(cur_eta)
                                if cur_arr.size == eta_arr.size:
                                    obs._eta = eta_arr.reshape(cur_arr.shape).copy()
                                elif n_sens_p > 0 and n_voi_p > 0 and eta_arr.size == n_sens_p * n_voi_p:
                                    eta_s = eta_arr.reshape(n_sens_p, n_voi_p)[:, 0]
                                    if cur_arr.size == n_sens_p:
                                        obs._eta = eta_s.reshape(cur_arr.shape).copy()
                            elif n_sens_p > 0 and n_voi_p > 0 and eta_arr.size == n_sens_p * n_voi_p:
                                obs._eta = eta_arr.reshape(n_sens_p, n_voi_p).copy()
                            else:
                                obs._eta = eta_arr.copy()
        return raw_streams

    def _unpack_outputs(
        self,
        *,
        plan_info: dict,
        raw_streams: list,
        monitors: Optional[list],
        nstep: int,
        step_offset: int,
        x_start_list: List[np.ndarray],
        is_wide: bool = False,
    ):
        """Unpack C++ IR monitor streams + Python fallbacks into exact public return shapes."""
        from . import ir_adapters as _ir_adapters
        from tvb.simulator.monitors import (
            AfferentCoupling,
            Bold,
            BoldRegionROI,
            Raw,
            SubSample,
        )

        ir = _cpp.ir
        profile = ir.ScientificProfile.MosaicLegacy
        n_sn = len(self._subnet_names)
        dt0 = self._dt0
        ir_specs = plan_info["ir_specs"]
        gather_has_idx = plan_info["gather_has_idx"]

        def _as_stream(idx: int):
            t_arr, d_arr = raw_streams[idx]
            return np.asarray(t_arr, dtype=np.float64), np.asarray(d_arr, dtype=np.float32)

        def _zoh_local(idx: int, si: int, is_state_raw: bool):
            t_np, d_np = _as_stream(idx)
            K_j = self._K_list[si]
            if K_j > 1 and int(nstep) > 0:
                ms = ir_specs[idx]
                init_obs = None
                if is_state_raw:
                    if is_wide and isinstance(x_start_list[si], list):
                        lane_obs = [
                            _ir_adapters._compute_init_voi_obs(
                                x_l,
                                self._voi_specs[si],
                                ms.mode_reduction,
                                ms.voi_indices,
                            )
                            for x_l in x_start_list[si]
                        ]
                        if d_np.ndim == 4 and lane_obs[0].shape[-1] == 1:
                            init_obs = np.ascontiguousarray(
                                np.concatenate(lane_obs, axis=-1)
                            )
                        else:
                            init_obs = np.ascontiguousarray(
                                np.stack(lane_obs, axis=-1)
                            )
                    else:
                        init_obs = _ir_adapters._compute_init_voi_obs(
                            x_start_list[si],
                            self._voi_specs[si],
                            ms.mode_reduction,
                            ms.voi_indices,
                        )
                        if is_wide and d_np.ndim == 4:
                            init_obs = np.broadcast_to(
                                init_obs[..., 0:1],
                                init_obs.shape[:2] + (d_np.shape[-1],),
                            )
                t_np, d_np = _ir_adapters._zoh_expand_trace(
                    t_np,
                    d_np,
                    K=K_j,
                    nstep=int(nstep),
                    dt0=dt0,
                    profile=profile,
                    time_axis=0,
                    init_obs=init_obs,
                    is_point_raw=True,
                    step_offset=int(step_offset),
                )
            return t_np, d_np

        # 1. Build raw per-subnet (times, tavg, ctavg) if collected
        raw_outputs = None
        if plan_info["need_raw"]:
            raw_state_plan = plan_info["raw_state_plan"]
            raw_coup_plan = plan_info["raw_coup_plan"]
            state_per_sn = []
            if raw_state_plan[0] == "local":
                for sidx in raw_state_plan[1]:
                    state_per_sn.append(_as_stream(sidx))
            elif raw_state_plan[0] == "global_slice":
                t_g, d_g = _as_stream(raw_state_plan[1])
                for d_sub in self._slice_global_per_subnet(d_g, gather_has_idx):
                    state_per_sn.append((t_g.copy(), d_sub))
            else:  # local_zoh
                for si, sidx in enumerate(raw_state_plan[1]):
                    state_per_sn.append(_zoh_local(sidx, si, is_state_raw=True))

            coup_per_sn = [None] * n_sn
            if plan_info["need_ctavg"] and raw_coup_plan is not None:
                if raw_coup_plan[0] == "local":
                    for si, sidx in enumerate(raw_coup_plan[1]):
                        coup_per_sn[si] = _as_stream(sidx)[1]
                elif raw_coup_plan[0] == "global_slice":
                    _, d_g = _as_stream(raw_coup_plan[1])
                    coup_per_sn = self._slice_global_per_subnet(d_g, gather_has_idx)
                else:  # local_zoh
                    for si, sidx in enumerate(raw_coup_plan[1]):
                        coup_per_sn[si] = _zoh_local(sidx, si, is_state_raw=False)[1]

            raw_outputs = []
            for si in range(n_sn):
                t_s, y_s = state_per_sn[si]
                c_s = coup_per_sn[si]
                raw_outputs.append((t_s, y_s, c_s))

        # 2. Assemble per-subnet Recorder results
        sn_mons_map = plan_info["sn_mons_map"]
        subnet_results = None
        if sn_mons_map is not None:
            subnet_results = {}
            for si, sname in enumerate(self._subnet_names):
                total_r = len(sn_mons_map.get(sname, ()))
                res_list = [None] * total_r
                for ri, sidx in plan_info["local_dispatch"][sname].items():
                    res_list[ri] = _as_stream(sidx)
                if plan_info["sn_py_fallbacks"][sname]:
                    _, tavg_s, ctavg_s = raw_outputs[si]
                    k_j = self._K_list[si]
                    sn_dt = float(self._network_set.subnets[si].scheme.dt)
                    for ri, rm in plan_info["sn_py_fallbacks"][sname]:
                        mon_inst = copy.deepcopy(rm)
                        if hasattr(mon_inst, "_config_dt"):
                            mon_inst._config_dt(sn_dt)
                        if hasattr(mon_inst, "compute_hrf"):
                            mon_inst.compute_hrf()
                        src_arr = ctavg_s if isinstance(mon_inst, AfferentCoupling) else tavg_s
                        if hasattr(mon_inst, "_config_stock"):
                            voi_attr = getattr(mon_inst, "variables_of_interest", None)
                            if voi_attr is None or np.asarray(voi_attr).size == 0:
                                mon_inst.voi = np.arange(src_arr.shape[1], dtype=int)
                            else:
                                mon_inst.voi = np.asarray(voi_attr, dtype=int)
                            mon_inst._config_stock(*src_arr.shape[1:])
                        elif getattr(mon_inst, "voi", None) is None:
                            voi_a = getattr(mon_inst, "variables_of_interest", None)
                            mon_inst.voi = (
                                np.asarray(voi_a, dtype=int)
                                if voi_a is not None and np.asarray(voi_a).size > 0
                                else np.arange(src_arr.shape[1], dtype=int)
                            )
                        ts_l, ds_l = [], []
                        for step1 in range(1, int(nstep) + 1):
                            abs_tick = int(step_offset) + step1
                            if abs_tick % k_j != 0:
                                continue
                            sn_step = abs_tick // k_j
                            ty = mon_inst.sample(sn_step, src_arr[step1 - 1])
                            if ty is not None:
                                ts_l.append(ty[0])
                                ds_l.append(ty[1])
                        if ts_l:
                            res_list[ri] = (
                                np.asarray(ts_l, dtype=np.float64),
                                np.stack(ds_l).astype(np.float32),
                            )
                        else:
                            res_list[ri] = (
                                np.zeros(0, dtype=np.float64),
                                np.empty((0,) + src_arr.shape[1:], dtype=np.float32),
                            )
                subnet_results[sname] = res_list

        # 3. Assemble global monitor outputs
        if monitors is None:
            if sn_mons_map is not None:
                return [], subnet_results
            cs = plan_info["chunk_size"]
            if cs > 1 and int(nstep) > 0:
                raw_outputs = _aggregate_raw_outputs(raw_outputs, cs)
            return raw_outputs, subnet_results

        if len(monitors) == 0:
            return [], subnet_results

        kernel_streams = {}
        for mi, (mode, payload) in plan_info["global_dispatch"].items():
            if mode == "single":
                kernel_streams[mi] = [_as_stream(payload)]
            elif mode == "per_sn":
                kernel_streams[mi] = [_as_stream(sidx) for sidx in payload]
            elif mode == "global_slice":
                t_g, d_g = _as_stream(payload)
                kernel_streams[mi] = [
                    (t_g.copy(), d_sub)
                    for d_sub in self._slice_global_per_subnet(d_g, gather_has_idx)
                ]
            elif mode == "local_zoh":
                m_obj = monitors[mi]
                is_st = not isinstance(m_obj, AfferentCoupling)
                kernel_streams[mi] = [
                    _zoh_local(sidx, si, is_state_raw=is_st)
                    for si, sidx in enumerate(payload)
                ]

        py_global_indices = plan_info["py_global_indices"]
        if not py_global_indices:
            all_shortcut = all(
                isinstance(m, (Raw, SubSample, Bold))
                and not isinstance(m, (AfferentCoupling, BoldRegionROI))
                and _is_stock_v2_monitor(m)
                for m in monitors
            )
            if all_shortcut:
                dummy_raw = [
                    (
                        np.empty(0, dtype=np.float64),
                        np.empty((0,), dtype=np.float32),
                        np.empty((0,), dtype=np.float32),
                    )
                    for _ in self._subnet_names
                ]
                outputs = _apply_monitors(
                    dummy_raw,
                    monitors,
                    dt0,
                    chunk_size=plan_info["chunk_size"],
                    monitor_data=None,
                    subnet_infos=self._analysis.subnets,
                    bold_states=self._bold_states,
                    kernel_streams=kernel_streams or None,
                    step_offset=int(step_offset),
                    is_wide=is_wide,
                )
                return outputs, subnet_results
            return [kernel_streams[mi] for mi in range(len(monitors))], subnet_results

        # Python fallback assembly (with optional custom Python Monitor subclasses)
        from tvb.simulator.monitors import (
            GlobalAverage,
            Projection,
            SpatialAverage,
            TemporalAverage,
        )

        _apply_known_types = (
            Raw,
            SubSample,
            TemporalAverage,
            GlobalAverage,
            SpatialAverage,
            AfferentCoupling,
            Projection,
            Bold,
        )

        bold_raw_outputs = raw_outputs if plan_info["has_py_bold"] else None
        temporal_raw_outputs = raw_outputs if plan_info["has_py_tavg"] else None
        agg_raw = raw_outputs
        if plan_info["chunk_size"] > 1 and int(nstep) > 0:
            agg_raw = _aggregate_raw_outputs(raw_outputs, plan_info["chunk_size"])

        custom_py_indices = set()
        proxy_mons = []
        for mi, m in enumerate(monitors):
            if mi in kernel_streams:
                if (
                    isinstance(m, (Raw, SubSample, Bold))
                    and not isinstance(m, (AfferentCoupling, BoldRegionROI))
                    and _is_stock_v2_monitor(m)
                ):
                    proxy_mons.append(m)
                else:
                    proxy_mons.append(Raw())
            elif isinstance(m, _apply_known_types) and _is_stock_v2_monitor(m):
                proxy_mons.append(m)
            else:
                custom_py_indices.add(mi)
                proxy_mons.append(Raw())

        host_shortcuts = {
            mi: stream
            for mi, stream in kernel_streams.items()
            if len(stream) == n_sn
        }
        outputs = _apply_monitors(
            agg_raw,
            proxy_mons,
            dt0,
            chunk_size=plan_info["chunk_size"],
            monitor_data=None,
            subnet_infos=self._analysis.subnets,
            bold_states=self._bold_states,
            bold_raw_outputs=bold_raw_outputs,
            temporal_raw_outputs=temporal_raw_outputs,
            kernel_streams=host_shortcuts or None,
            step1_raw_outputs=raw_outputs,
            step_offset=int(step_offset),
            is_wide=is_wide,
        )
        for mi, stream in kernel_streams.items():
            outputs[mi] = stream

        # Drive any custom Python Monitor subclasses directly on step-1 raw outputs
        if custom_py_indices:
            if self._bold_states is None:
                self._bold_states = {}
            for mi in sorted(custom_py_indices):
                m = monitors[mi]
                per_sn_out = []
                for si, (_, data_s, ctavg_s) in enumerate(raw_outputs):
                    state_key = ("custom_py", mi, si)
                    runtime = self._bold_states.get(state_key)
                    src_arr = ctavg_s if isinstance(m, AfferentCoupling) else data_s
                    if runtime is None:
                        mon_inst = copy.deepcopy(m)
                        if hasattr(mon_inst, "_config_dt"):
                            mon_inst._config_dt(dt0)
                        if hasattr(mon_inst, "compute_hrf"):
                            mon_inst.compute_hrf()
                        voi_a = getattr(mon_inst, "variables_of_interest", None)
                        if hasattr(mon_inst, "_config_stock"):
                            mon_inst.voi = (
                                np.asarray(voi_a, dtype=int)
                                if voi_a is not None and np.asarray(voi_a).size > 0
                                else np.arange(src_arr.shape[1], dtype=int)
                            )
                            mon_inst._config_stock(*src_arr.shape[1:])
                        elif getattr(mon_inst, "voi", None) is None:
                            mon_inst.voi = (
                                np.asarray(voi_a, dtype=int)
                                if voi_a is not None and np.asarray(voi_a).size > 0
                                else np.arange(src_arr.shape[1], dtype=int)
                            )
                        runtime = {"monitor": mon_inst, "step": int(step_offset)}
                        self._bold_states[state_key] = runtime
                    else:
                        mon_inst = runtime["monitor"]
                    ts_l, ds_l = [], []
                    for step_idx, row in enumerate(src_arr, start=runtime["step"] + 1):
                        res_s = mon_inst.sample(step_idx, row)
                        if res_s is not None:
                            ts_l.append(res_s[0])
                            ds_l.append(res_s[1])
                    runtime["step"] += len(src_arr)
                    if ts_l:
                        per_sn_out.append((
                            np.asarray(ts_l, dtype=np.float64),
                            np.stack(ds_l).astype(np.float32),
                        ))
                    else:
                        per_sn_out.append((
                            np.zeros(0, dtype=np.float64),
                            np.empty((0,) + src_arr.shape[1:], dtype=np.float32),
                        ))
                outputs[mi] = per_sn_out

        return outputs, subnet_results

    def _build_monitor_sig(self, compiled_net, mon_plan, plan_info: dict) -> dict:
        """Build canonical snapshot monitor signature for strict resume verification."""
        return {
            "plan_hash": int(mon_plan.plan_hash),
            "network_hash": int(compiled_net.network_hash),
            "has_strict_global": bool(plan_info["has_strict_global"]),
            "has_strict_global_bw": bool(plan_info["has_strict_global_bw"]),
            "has_strict_local": bool(plan_info["has_strict_local"]),
            "checked_proj_key": plan_info["checked_proj_key"],
            "checked_proj_identities": dict(plan_info["checked_proj_identities"]),
            "subnet_voi_terms": [list(v) for v in self._voi_term_names],
        }

    @staticmethod
    def _pack_run_return(
        outputs,
        snap,
        subnet_results,
        return_snapshot: bool,
        has_subnet_monitors: bool,
    ):
        if not return_snapshot and not has_subnet_monitors:
            return outputs
        parts = [outputs]
        if return_snapshot:
            parts.append(snap)
        if has_subnet_monitors:
            parts.append(subnet_results)
        return tuple(parts)

    def run(
        self,
        nstep: int,
        chunk_size: int = None,
        initial_states: Optional[list] = None,
        monitors: Optional[list] = None,
        return_snapshot: bool = False,
        _step_offset: int = 0,
        _resuming: bool = False,
        rng_mode: str = "numpy",
        subnet_monitors: Optional[dict] = None,
        *,
        progress=None,
        seed: Optional[int] = None,
        noise_seeds: Optional[np.ndarray] = None,
        **kwargs,
    ):
        """Run the simulation for *nstep* master steps on the v2 IR engine.

        With no monitors returns a list per subnetwork of ``(times, data, ctavg)``.
        With monitors returns ``list[monitor][subnetwork]`` of ``(times, data)``.
        When *subnet_monitors* is provided, returns ``(outputs, subnet_results)``
        (or ``(outputs, snapshot, subnet_results)`` if *return_snapshot* is True).
        """
        ir = _cpp.ir
        if "width" in kwargs:
            raise TypeError(
                "CompiledCppSim.run() does not accept 'width'; pass width=... "
                "to CppBackend.compile() instead."
            )
        if (
            isinstance(nstep, (bool, np.bool_))
            or not isinstance(nstep, (int, np.integer))
            or int(nstep) < 0
        ):
            raise ValueError("nstep must be a non-negative integer")
        nstep_i = int(nstep)

        if rng_mode not in ("numpy", "philox"):
            raise ValueError(
                f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'."
            )

        # R4-M2: Validate seed and noise_seeds strictly into canonical uint64 range.
        if seed is not None:
            seed = self._validate_uint64_seed(seed, "seed")
        if noise_seeds is not None:
            if self._width == 1:
                raise ValueError(
                    "noise_seeds is only supported when compiled with width > 1; "
                    "pass seed=... for width == 1."
                )
            noise_seeds = self._validate_noise_seeds(noise_seeds, self._width)

        if kwargs.get("_monitor_states") is not None:
            self._bold_states = _copy_monitor_states(kwargs["_monitor_states"])

        plan_info = self._plan_run(
            nstep=nstep_i,
            chunk_size=chunk_size,
            monitors=monitors,
            subnet_monitors=subnet_monitors,
            rng_mode=rng_mode,
            kwargs=kwargs,
        )
        if (
            plan_info["has_py_bold"]
            or plan_info["has_py_tavg"]
            or plan_info["need_py_sn_tavg"]
        ) and self._bold_states is None:
            self._bold_states = {}

        total_steps = int(_step_offset) + nstep_i
        _, compiled_net = self._get_compiled_net(
            rng_mode=rng_mode,
            total_steps=total_steps,
            seed_override=seed,
        )
        proj_spec_monitors_w1 = plan_info.get("proj_spec_monitors") or {}
        has_proj_obs_w1 = any(
            getattr(pm, "obsnoise", None) is not None
            for pm in proj_spec_monitors_w1.values()
        )
        if self._width == 1 and seed is not None and has_proj_obs_w1:
            eff_ir_specs = self._make_wide_lane_ir_specs(
                plan_info=plan_info,
                nstep=nstep_i,
                monitors=monitors,
                subnet_monitors=subnet_monitors,
                rng_mode=rng_mode,
                lane_idx=0,
                seed=seed,
                noise_seeds=None,
            )
            mon_plan = ir.plan_monitors(compiled_net, eff_ir_specs)
        else:
            mon_plan = ir.plan_monitors(compiled_net, plan_info["ir_specs"])
        monitor_sig = self._build_monitor_sig(compiled_net, mon_plan, plan_info)
        n_sn = len(self._subnet_names)

        # ---- Width > 1 path (SIMD lanes) ----
        if self._width > 1:
            return self._run_wide(
                compiled_net=compiled_net,
                mon_plan=mon_plan,
                plan_info=plan_info,
                monitor_sig=monitor_sig,
                nstep=nstep_i,
                initial_states=initial_states,
                monitors=monitors,
                subnet_monitors=subnet_monitors,
                return_snapshot=return_snapshot,
                step_offset=int(_step_offset),
                resuming=_resuming,
                rng_mode=rng_mode,
                seed=seed,
                noise_seeds=noise_seeds,
                progress=progress,
                resume_ckpts=kwargs.get("_resume_ckpts"),
                resume_mode=kwargs.get("_resume_mode"),
            )

        # ---- Width == 1 path (single IrRunner with plan caching) ----
        has_live_proj_obs_w1 = bool(seed is None and has_proj_obs_w1)
        cache_key = (
            int(compiled_net.network_hash),
            int(mon_plan.plan_hash),
            str(rng_mode),
            id(compiled_net) if self._has_discrete_stim else 0,
            bool(seed is not None and has_proj_obs_w1),
        )
        saved_bold_states = {}
        reused_runner = False
        bold_spec_monitors = plan_info.get("bold_spec_monitors") or {}
        if (
            not _resuming
            and not has_live_proj_obs_w1
            and self._cached_runner is not None
            and self._cached_key == cache_key
        ):
            runner = self._cached_runner
            reused_runner = True
            if not (hasattr(runner, "has_terminal_error") and runner.has_terminal_error()):
                for b_slot in plan_info["bold_spec_slots"]:
                    m_obj = bold_spec_monitors.get(b_slot)
                    prev_ref = self._cached_bold_mon_refs.get(b_slot)
                    if m_obj is not None and prev_ref is not None and prev_ref() is m_obj:
                        try:
                            saved_bold_states[b_slot] = runner.export_monitor_bold_state(b_slot)
                        except Exception:
                            pass
        elif (
            _resuming
            and self._cached_runner is not None
            and self._cached_key == cache_key
        ):
            runner = self._cached_runner
            reused_runner = True
        else:
            # M-09: Even when cache_key changes (e.g. discrete-stim horizon growth),
            # preserve HRF stock for the *same* Bold monitor instance from the prior runner.
            if (
                not _resuming
                and self._cached_runner is not None
                and not (
                    hasattr(self._cached_runner, "has_terminal_error")
                    and self._cached_runner.has_terminal_error()
                )
            ):
                prev_by_mon = {}
                for prev_slot, prev_ref in self._cached_bold_mon_refs.items():
                    pm = prev_ref()
                    if pm is not None:
                        try:
                            prev_by_mon[id(pm)] = (
                                pm,
                                self._cached_runner.export_monitor_bold_state(prev_slot),
                            )
                        except Exception:
                            pass
                for b_slot in plan_info["bold_spec_slots"]:
                    m_obj = bold_spec_monitors.get(b_slot)
                    if m_obj is not None and id(m_obj) in prev_by_mon:
                        prev_m, bst = prev_by_mon[id(m_obj)]
                        if prev_m is m_obj:
                            saved_bold_states[b_slot] = bst
            runner = ir.IrRunner(compiled_net, mon_plan)

        resume_ckpt = kwargs.get("_resume_ckpt")
        resume_mode = kwargs.get("_resume_mode")
        if _resuming:
            if resume_mode == "full":
                runner.restore(resume_ckpt)
            else:
                runner.restore_neural(resume_ckpt)
            x0_list = None
            x_start_list = [
                np.asarray(runner.state(si), dtype=np.float32).copy()
                for si in range(n_sn)
            ]
        else:
            x0_list = self._normalize_initial_states_w1(initial_states)
            self._wrap_progress(progress)
            if reused_runner:
                runner.reset()
            for si, x0 in enumerate(x0_list):
                runner.set_initial_state(si, x0)
            def _native_bold_meta(b_cm_obj, m_obj_cur):
                k_obj = getattr(m_obj_cur, "hrf_kernel", None)
                k_params_raw = getattr(k_obj, "parameters", None) or {}
                k_params = tuple(
                    sorted(
                        (
                            str(kp),
                            tuple(
                                float(x)
                                for x in np.asarray(kv, dtype=np.float64).ravel()
                            ),
                        )
                        for kp, kv in k_params_raw.items()
                    )
                )
                return (
                    round(float(b_cm_obj.period), 12),
                    round(float(getattr(m_obj_cur, "hrf_length", 0.0)), 12),
                    type(k_obj),
                    getattr(k_obj, "equation", None),
                    k_params,
                    tuple(int(v) for v in b_cm_obj.voi_indices),
                    int(b_cm_obj.n_voi),
                    int(b_cm_obj.n_space),
                    int(b_cm_obj.n_out_modes),
                )

            for b_slot, bst in saved_bold_states.items():
                # R4-M4 / R5-M4: Copy prior HRF stock only if layout, ordered VOIs,
                # timing, and HRF kernel class/equation/parameters are identical;
                # otherwise start fresh.
                try:
                    cur_bst = runner.export_monitor_bold_state(b_slot)
                    cur_hrf = np.asarray(cur_bst.hrf_stock)
                    old_hrf = np.asarray(bst.hrf_stock)
                    cur_int = np.asarray(cur_bst.interim_stock)
                    old_int = np.asarray(bst.interim_stock)
                    if (
                        cur_hrf.shape == old_hrf.shape
                        and cur_int.shape == old_int.shape
                    ):
                        prev_meta = getattr(self, "_cached_bold_mon_meta", {}).get(b_slot)
                        new_cm = mon_plan.monitors[b_slot]
                        m_obj_cur = bold_spec_monitors.get(b_slot)
                        new_meta = _native_bold_meta(new_cm, m_obj_cur)
                        if prev_meta is None or prev_meta == new_meta:
                            runner.set_monitor_bold_state(
                                b_slot,
                                bst.hrf_stock,
                                bst.interim_stock,
                                int(bst.m_step),
                                int(bst.interim_count),
                            )
                except Exception:
                    pass
            x_start_list = x0_list

        # Commit runner cache & Bold monitor weakrefs after state init/restore succeeds
        if not reused_runner:
            self._cached_key = cache_key
            self._cached_plan = mon_plan
            self._cached_runner = runner
            self._cached_bold_slots = plan_info["bold_spec_slots"]
        new_bold_refs = {}
        new_bold_meta = {}
        for b_slot, m_obj in bold_spec_monitors.items():
            try:
                new_bold_refs[b_slot] = weakref.ref(m_obj)
                b_cm = mon_plan.monitors[b_slot]
                k_obj = getattr(m_obj, "hrf_kernel", None)
                k_params_raw = getattr(k_obj, "parameters", None) or {}
                k_params = tuple(
                    sorted(
                        (
                            str(kp),
                            tuple(
                                float(x)
                                for x in np.asarray(kv, dtype=np.float64).ravel()
                            ),
                        )
                        for kp, kv in k_params_raw.items()
                    )
                )
                new_bold_meta[b_slot] = (
                    round(float(b_cm.period), 12),
                    round(float(getattr(m_obj, "hrf_length", 0.0)), 12),
                    type(k_obj),
                    getattr(k_obj, "equation", None),
                    k_params,
                    tuple(int(v) for v in b_cm.voi_indices),
                    int(b_cm.n_voi),
                    int(b_cm.n_space),
                    int(b_cm.n_out_modes),
                )
            except (TypeError, IndexError):
                pass
        self._cached_bold_mon_refs = new_bold_refs
        self._cached_bold_mon_meta = new_bold_meta

        # Execute on C++ IrRunner (note: x0 already applied above, pass x0_list=None)
        t_before_w1 = int(runner.t_abs)
        raw_streams = self._run_ir_runner(
            runner,
            compiled_net,
            nstep_i,
            rng_mode,
            resuming=_resuming,
            x0_list=None,
            seed=seed,
            progress=progress,
            proj_spec_monitors=plan_info.get("proj_spec_monitors"),
        )
        done_steps_w1 = int(runner.t_abs) - t_before_w1
        self._last_runner = runner

        outputs, subnet_results = self._unpack_outputs(
            plan_info=plan_info,
            raw_streams=raw_streams,
            monitors=monitors,
            nstep=done_steps_w1,
            step_offset=int(_step_offset),
            x_start_list=x_start_list,
            is_wide=False,
        )

        if not return_snapshot:
            return self._pack_run_return(
                outputs, None, subnet_results, False, subnet_monitors is not None
            )

        ckpt = runner.snapshot()
        snap = {
            "states": [
                np.asarray(runner.state(si), dtype=np.float32).copy()
                for si in range(n_sn)
            ],
            "step": int(runner.t_abs),
            "ir_checkpoint": bytes(ckpt.to_bytes()),
            "plan_hash": int(ckpt.plan_hash),
            "network_hash": int(compiled_net.network_hash),
            "monitor_sig": monitor_sig,
            "monitor_states": _copy_monitor_states(self._bold_states),
            "rng_mode": str(rng_mode),
            "seed": int(seed) if seed is not None else None,
            "width": 1,
            "dt0": float(self._dt0),
            "K_list": list(self._K_list),
        }
        if plan_info["checked_proj_key"] and plan_info["checked_proj_identities"]:
            snap[plan_info["checked_proj_key"]] = dict(plan_info["checked_proj_identities"])
        if self._has_stochastic and rng_mode == "numpy":
            snap["rng_states"] = [
                sn.scheme.noise.random_stream.get_state()
                for sn in self._network_set.subnets
                if isinstance(sn.scheme, (HeunStochastic, EulerStochastic))
            ]
        return self._pack_run_return(
            outputs, snap, subnet_results, True, subnet_monitors is not None
        )

    @staticmethod
    def _validate_uint64_seed(val, name: str = "seed") -> int:
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
            raise ValueError(f"{name} must be an integer in [0, 2**64 - 1], got {val!r}")
        iv = int(val)
        if iv < 0 or iv > 0xFFFFFFFFFFFFFFFF:
            raise ValueError(f"{name} must be in [0, 2**64 - 1], got {iv!r}")
        return iv

    @classmethod
    def _validate_noise_seeds(cls, noise_seeds, width: Optional[int]) -> np.ndarray:
        """Validate 1D uint64 seeds without lossy NumPy coercion (R5-M2).

        Inspects original element types before conversion so mixed-magnitude
        uint64 lists (e.g. ``[0, 2**64 - 1, 22, 44]``) are accepted while mixed
        booleans (e.g. ``[True, 22, 33, 44]``) or floats are strictly rejected.
        """
        if isinstance(noise_seeds, np.ndarray):
            if noise_seeds.ndim != 1 or (width is not None and noise_seeds.shape[0] != width):
                raise ValueError(
                    f"noise_seeds must be a 1D array"
                    + (f" of length {width}" if width is not None else "")
                    + f", got shape {noise_seeds.shape}."
                )
            if np.issubdtype(noise_seeds.dtype, np.bool_) or not (
                np.issubdtype(noise_seeds.dtype, np.integer) or noise_seeds.dtype == object
            ):
                raise ValueError(
                    f"noise_seeds must contain integers in [0, 2**64 - 1], got dtype {noise_seeds.dtype}."
                )
            raw_items = [noise_seeds[i] for i in range(noise_seeds.shape[0])]
        else:
            if isinstance(noise_seeds, (str, bytes, bytearray)):
                raise ValueError("noise_seeds must be a 1D sequence of uint64 integers.")
            try:
                raw_items = list(noise_seeds)
            except TypeError as exc:
                raise ValueError(
                    f"noise_seeds must be a 1D sequence of uint64 integers, got {type(noise_seeds).__name__}."
                ) from exc
            if width is not None and len(raw_items) != width:
                raise ValueError(
                    f"noise_seeds must be a 1D array of length {width}, got length {len(raw_items)}."
                )
        cleaned = [cls._validate_uint64_seed(v, "noise_seeds entry") for v in raw_items]
        return np.array(cleaned, dtype=np.uint64)

    def _make_wide_lane_ir_specs(
        self,
        *,
        plan_info: dict,
        nstep: int,
        monitors,
        subnet_monitors,
        rng_mode: str,
        lane_idx: int,
        seed,
        noise_seeds,
    ):
        ir = _cpp.ir
        l_pi = self._plan_run(
            nstep=int(nstep),
            chunk_size=plan_info["chunk_size"],
            monitors=monitors,
            subnet_monitors=subnet_monitors,
            rng_mode=rng_mode,
            kwargs={},
        )
        l_specs = list(l_pi["ir_specs"])
        l_rseed = (
            int(np.asarray(noise_seeds).ravel()[lane_idx])
            if noise_seeds is not None
            else int(seed)
        )
        for p_slot, p_mon in (l_pi.get("proj_spec_monitors") or {}).items():
            if getattr(p_mon, "obsnoise", None) is None:
                continue
            sp_p = l_specs[int(p_slot)]
            orig_s = int(sp_p.obsnoise.seed)
            sp_p.obsnoise.has_mt_state = False
            sp_p.obsnoise.init_eta = np.empty(0, dtype=np.float64)
            if rng_mode == "numpy" and hasattr(ir, "_mix_mt_seed"):
                sp_p.obsnoise.seed = int(
                    ir._mix_mt_seed(
                        l_rseed & 0xFFFFFFFFFFFFFFFF,
                        0,
                        int(p_slot),
                        orig_s & 0xFFFFFFFFFFFFFFFF,
                    )
                )
            elif hasattr(ir, "_philox4x32_sweep_key"):
                sp_p.obsnoise.seed = int(
                    ir._philox4x32_sweep_key(
                        l_rseed & 0xFFFFFFFFFFFFFFFF,
                        (orig_s ^ (int(p_slot) << 32)) & 0xFFFFFFFFFFFFFFFF,
                    )
                )
            else:
                sp_p.obsnoise.seed = (
                    (l_rseed ^ ((int(p_slot) + 1) * 0x9E3779B97F4A7C15) ^ orig_s)
                    & 0xFFFFFFFFFFFFFFFF
                )
        return l_specs

    def _run_wide(
        self,
        *,
        compiled_net,
        mon_plan,
        plan_info: dict,
        monitor_sig: dict,
        nstep: int,
        initial_states: Optional[list],
        monitors: Optional[list],
        subnet_monitors,
        return_snapshot: bool,
        step_offset: int,
        resuming: bool,
        rng_mode: str,
        seed: Optional[int],
        noise_seeds: Optional[np.ndarray],
        progress,
        resume_ckpts,
        resume_mode,
    ):
        """Execute ``width > 1`` via ``ir.SweepRunner`` (or per-lane ``IrRunner`` for snapshots/resume)."""
        ir = _cpp.ir
        W = self._width
        n_sn = len(self._subnet_names)

        # Fast SIMD SweepRunner path when no checkpoint/resume or live Python MT sync is required
        live_numpy_rng = (
            self._has_stochastic
            and rng_mode == "numpy"
            and seed is None
            and noise_seeds is None
        )
        base_seed = 42
        for sn in self._network_set.subnets:
            if isinstance(sn.scheme, (HeunStochastic, EulerStochastic)):
                sn_seed = getattr(sn.scheme.noise, "noise_seed", None)
                if sn_seed is not None:
                    base_seed = int(sn_seed)
                    break

        has_live_ou_philox = (
            self._has_stochastic
            and rng_mode == "philox"
            and seed is None
            and noise_seeds is None
            and any(
                isinstance(sn.scheme, (HeunStochastic, EulerStochastic))
                and float(np.asarray(getattr(sn.scheme.noise, "ntau", 0.0)).ravel()[0]) > 0.0
                for sn in self._network_set.subnets
            )
        )
        has_live_proj_obs = bool(
            seed is None
            and noise_seeds is None
            and any(
                getattr(pm, "obsnoise", None) is not None
                for pm in (plan_info.get("proj_spec_monitors") or {}).values()
            )
        )
        cb_progress = self._wrap_progress(progress)

        if (
            not return_snapshot
            and not resuming
            and not live_numpy_rng
            and not has_live_ou_philox
            and not has_live_proj_obs
            and cb_progress is None
        ):
            fast_cnet = compiled_net
            fast_specs = plan_info["ir_specs"]
            fast_plan = mon_plan
            has_proj_obs_fast = any(
                getattr(pm, "obsnoise", None) is not None
                for pm in (plan_info.get("proj_spec_monitors") or {}).values()
            )
            need_replan_fast = False
            if self._has_stochastic and (noise_seeds is not None or seed is not None):
                fast_seed_ov = (
                    int(np.asarray(noise_seeds).ravel()[0])
                    if noise_seeds is not None
                    else int(seed)
                )
                _, fast_cnet = self._get_compiled_net(
                    rng_mode=rng_mode,
                    total_steps=step_offset + nstep,
                    seed_override=fast_seed_ov,
                )
                need_replan_fast = True
            if has_proj_obs_fast and (noise_seeds is not None or seed is not None):
                # R4-B3: Clear live obsnoise MT/OU state so explicit seeds ignore
                # any prior live run's obs._eta / random_stream.
                f_pi = self._plan_run(
                    nstep=int(nstep),
                    chunk_size=plan_info["chunk_size"],
                    monitors=monitors,
                    subnet_monitors=subnet_monitors,
                    rng_mode=rng_mode,
                    kwargs={},
                )
                fast_specs = list(f_pi["ir_specs"])
                for p_slot, p_mon in (f_pi.get("proj_spec_monitors") or {}).items():
                    if getattr(p_mon, "obsnoise", None) is not None:
                        fast_specs[int(p_slot)].obsnoise.has_mt_state = False
                        fast_specs[int(p_slot)].obsnoise.init_eta = np.empty(0, dtype=np.float64)
                need_replan_fast = True
            if need_replan_fast:
                fast_plan = ir.plan_monitors(fast_cnet, fast_specs)

            sweep_ics, per_lane_ics, _ = self._normalize_initial_states_wide(initial_states)
            cfg = ir.SweepConfig()
            cfg.n_sweep = W
            cfg.width = W
            cfg.n_threads = 1
            cfg.n_steps = int(nstep)
            cfg.retain_traces = True
            cfg.overrides = []
            cfg.initial_states = sweep_ics
            cfg.device = "cpu"

            if noise_seeds is not None:
                cfg.row_seeds = [
                    int(s) & 0xFFFFFFFFFFFFFFFF
                    for s in np.asarray(noise_seeds).ravel()[:W]
                ]
                cfg.shared_noise = False
                if hasattr(cfg, "has_seed"):
                    cfg.has_seed = False
            elif seed is not None:
                cfg.seed = int(seed) & 0xFFFFFFFFFFFFFFFF
                cfg.shared_noise = True
                if hasattr(cfg, "has_seed"):
                    cfg.has_seed = True
            else:
                cfg.seed = base_seed & 0xFFFFFFFFFFFFFFFF
                cfg.shared_noise = True
                if hasattr(cfg, "has_seed"):
                    cfg.has_seed = False

            s_runner = ir.SweepRunner(fast_cnet, fast_plan, cfg)
            s_res = s_runner.run()

            wide_streams = []
            for t_arr, d_arr in s_res.monitor_outputs:
                t_np = np.asarray(t_arr, dtype=np.float64)
                d_np = np.asarray(d_arr, dtype=np.float32)  # (W, T, V, S, M)
                if d_np.ndim == 5 and d_np.shape[-1] == 1:
                    d_w = np.ascontiguousarray(np.moveaxis(d_np[..., 0], 0, -1))
                else:
                    d_w = np.ascontiguousarray(np.moveaxis(d_np, 0, -1))
                wide_streams.append((t_np, d_w))

            outputs, subnet_results = self._unpack_outputs(
                plan_info=plan_info,
                raw_streams=wide_streams,
                monitors=monitors,
                nstep=nstep,
                step_offset=step_offset,
                x_start_list=[[per_lane_ics[l][si] for l in range(W)] for si in range(n_sn)],
                is_wide=True,
            )
            return self._pack_run_return(
                outputs, None, subnet_results, False, subnet_monitors is not None
            )

        # Snapshot / resume / live-MT / progress path for width > 1 via per-lane IrRunners
        from . import ir_adapters as _ir_adapters
        from tvb.simulator import integrators as tvb_integ

        proj_spec_monitors = plan_info.get("proj_spec_monitors") or {}
        has_seeded_proj_obs = bool(
            (noise_seeds is not None or seed is not None)
            and any(
                getattr(pm, "obsnoise", None) is not None
                for pm in proj_spec_monitors.values()
            )
        )

        lane_cnets = []
        lane_plans = []
        for lane in range(W):
            if self._has_stochastic and rng_mode == "philox":
                if noise_seeds is not None:
                    l_seed = int(np.asarray(noise_seeds).ravel()[lane])
                elif seed is not None:
                    l_seed = int(seed)
                else:
                    l_seed = base_seed
                _, l_cnet = self._get_compiled_net(
                    rng_mode=rng_mode,
                    total_steps=step_offset + nstep,
                    seed_override=l_seed,
                )
            else:
                l_cnet = compiled_net
            l_specs = (
                self._make_wide_lane_ir_specs(
                    plan_info=plan_info,
                    nstep=int(nstep),
                    monitors=monitors,
                    subnet_monitors=subnet_monitors,
                    rng_mode=rng_mode,
                    lane_idx=lane,
                    seed=seed,
                    noise_seeds=noise_seeds,
                )
                if has_seeded_proj_obs
                else plan_info["ir_specs"]
            )
            l_plan = (
                mon_plan
                if (l_cnet is compiled_net and l_specs is plan_info["ir_specs"])
                else ir.plan_monitors(l_cnet, l_specs)
            )
            lane_cnets.append(l_cnet)
            lane_plans.append(l_plan)

        runners = [ir.IrRunner(lane_cnets[l], lane_plans[l]) for l in range(W)]
        if resuming:
            ckpts = resume_ckpts
            for lane, r in enumerate(runners):
                ck = ckpts[lane]
                if resume_mode == "full":
                    r.restore(ck)
                else:
                    r.restore_neural(ck)
            x_start_list = [
                [np.asarray(r.state(si), dtype=np.float32).copy() for r in runners]
                for si in range(n_sn)
            ]
        else:
            _, per_lane_ics, _ = self._normalize_initial_states_wide(initial_states)
            for lane, r in enumerate(runners):
                for si, x0 in enumerate(per_lane_ics[lane]):
                    r.set_initial_state(si, x0)
            x_start_list = [[per_lane_ics[l][si] for l in range(W)] for si in range(n_sn)]

        # B-05: Snapshot pre-run live Python MT and OU _eta state BEFORE the lane loop
        # so all W lanes start from the exact same pre-run state, then sync Lane 0
        # back to self._network_set AFTER all lanes finish.
        saved_py_mt = {}
        saved_py_eta = {}
        if not resuming and seed is None and noise_seeds is None and self._has_stochastic:
            for si, sn in enumerate(self._network_set.subnets):
                if isinstance(sn.scheme, tvb_integ.IntegratorStochastic):
                    nz = getattr(sn.scheme, "noise", None)
                    if nz is None:
                        continue
                    if live_numpy_rng:
                        rs = getattr(nz, "random_stream", None)
                        if rs is not None:
                            saved_py_mt[si] = _ir_adapters._extract_mt_state(rs)
                    ntau = float(np.asarray(getattr(nz, "ntau", 0.0)).ravel()[0])
                    if ntau > 0.0 and getattr(nz, "_eta", None) is not None:
                        saved_py_eta[si] = np.ascontiguousarray(
                            nz._eta, dtype=np.float64
                        ).ravel().copy()

        # M-01: Execute Lane 0 first with progress callback to get exact `done_steps`
        # (handling early abort `return False`), then advance Lanes 1..W-1 by `done_steps`.
        lane_streams = []
        done_steps = int(nstep)
        for lane, r in enumerate(runners):
            t_before = int(r.t_abs)
            step_target = int(nstep) if lane == 0 else done_steps
            finalize_flag = (done_steps == int(nstep)) if lane > 0 else True
            if not resuming and live_numpy_rng:
                for si, mt_st in saved_py_mt.items():
                    r.set_mt_state(si, mt_st)
                for si, eta_arr in saved_py_eta.items():
                    r.set_ou_eta(si, eta_arr)
                cb = cb_progress if lane == 0 else None
                if cb is not None and step_target > 0:
                    done_l = r.advance(step_target, cb)
                    if done_l == int(nstep) and hasattr(r, "finalize_partial_tails"):
                        r.finalize_partial_tails()
                    lane_streams.append(r.drain())
                elif not finalize_flag:
                    if step_target > 0:
                        r.advance(step_target)
                    lane_streams.append(r.drain())
                else:
                    lane_streams.append(r.run(step_target))
                if lane == 0:
                    done_steps = int(r.t_abs) - t_before
                continue

            lane_seed = None
            if noise_seeds is not None:
                lane_seed = int(np.asarray(noise_seeds).ravel()[lane])
            elif seed is not None:
                lane_seed = int(seed)
            lane_streams.append(
                self._run_ir_runner(
                    r,
                    lane_cnets[lane],
                    step_target,
                    rng_mode,
                    resuming=resuming,
                    x0_list=None,
                    seed=lane_seed,
                    progress=progress if lane == 0 else None,
                    sync_noise=False,
                    mt_seed_row=0,
                    init_ou_etas=(saved_py_eta if lane_seed is None else None),
                    proj_spec_monitors=None,
                    finalize_on_complete=finalize_flag,
                )
            )
            if lane == 0:
                done_steps = int(r.t_abs) - t_before

        # B-05 / M-04: Sync Lane 0 live RNG / OU _eta / Projection obsnoise AFTER all lanes finish.
        r0 = runners[0]
        if (
            seed is None
            and noise_seeds is None
            and not (hasattr(r0, "has_terminal_error") and r0.has_terminal_error())
        ):
            if self._has_stochastic:
                for si, sn in enumerate(self._network_set.subnets):
                    if isinstance(sn.scheme, tvb_integ.IntegratorStochastic):
                        _ir_adapters._sync_noise_from_runner(
                            getattr(sn.scheme, "noise", None),
                            r0,
                            si,
                            lane_cnets[0].subnets[si],
                            sn.model,
                            sync_mt=(rng_mode == "numpy"),
                        )
            for p_slot, p_mon in proj_spec_monitors.items():
                obs = getattr(p_mon, "obsnoise", None)
                if obs is None:
                    continue
                try:
                    pst = r0.export_monitor_projection_state(int(p_slot))
                except Exception:
                    continue
                if rng_mode == "numpy" and getattr(pst, "has_mt", False):
                    obs_rs = getattr(obs, "random_stream", None)
                    if obs_rs is not None:
                        _ir_adapters._apply_mt_state(obs_rs, pst.mt_state)
                ou_eta_p = getattr(pst, "ou_eta", None)
                if ou_eta_p is not None and len(ou_eta_p) > 0:
                    cur_eta = getattr(obs, "_eta", None)
                    eta_arr = np.asarray(ou_eta_p, dtype=np.float64)
                    n_sens_p = int(getattr(pst, "n_sensors", 0))
                    n_voi_p = int(getattr(pst, "n_voi", 1))
                    if cur_eta is not None:
                        cur_arr = np.asarray(cur_eta)
                        if cur_arr.size == eta_arr.size:
                            obs._eta = eta_arr.reshape(cur_arr.shape).copy()
                        elif n_sens_p > 0 and n_voi_p > 0 and eta_arr.size == n_sens_p * n_voi_p:
                            eta_s = eta_arr.reshape(n_sens_p, n_voi_p)[:, 0]
                            if cur_arr.size == n_sens_p:
                                obs._eta = eta_s.reshape(cur_arr.shape).copy()
                    elif n_sens_p > 0 and n_voi_p > 0 and eta_arr.size == n_sens_p * n_voi_p:
                        obs._eta = eta_arr.reshape(n_sens_p, n_voi_p).copy()
                    else:
                        obs._eta = eta_arr.copy()
        self._last_runner = r0

        n_streams = len(lane_streams[0]) if lane_streams else 0
        wide_streams = []
        for sidx in range(n_streams):
            t_np = np.asarray(lane_streams[0][sidx][0], dtype=np.float64)
            d_list = [np.asarray(lane_streams[l][sidx][1], dtype=np.float32) for l in range(W)]
            if d_list[0].ndim == 4 and d_list[0].shape[-1] == 1:
                d_w = np.ascontiguousarray(np.concatenate(d_list, axis=-1))
            else:
                d_w = np.ascontiguousarray(np.stack(d_list, axis=-1))
            wide_streams.append((t_np, d_w))

        outputs, subnet_results = self._unpack_outputs(
            plan_info=plan_info,
            raw_streams=wide_streams,
            monitors=monitors,
            nstep=done_steps,
            step_offset=step_offset,
            x_start_list=x_start_list,
            is_wide=True,
        )
        if not return_snapshot:
            return self._pack_run_return(
                outputs, None, subnet_results, False, subnet_monitors is not None
            )

        ckpts = [r.snapshot() for r in runners]
        ckpt_bytes = [bytes(ck.to_bytes()) for ck in ckpts]
        wide_states = [
            np.ascontiguousarray(
                np.stack([np.asarray(r.state(si), dtype=np.float32) for r in runners], axis=-1)
            )
            for si in range(n_sn)
        ]
        snap = {
            "states": wide_states,
            "step": int(runners[0].t_abs),
            "ir_checkpoint": ckpt_bytes[0],
            "ir_checkpoints": ckpt_bytes,
            "plan_hash": int(ckpts[0].plan_hash),
            "network_hash": int(lane_cnets[0].network_hash),
            "monitor_sig": monitor_sig,
            "monitor_states": _copy_monitor_states(self._bold_states),
            "rng_mode": str(rng_mode),
            "seed": int(seed) if seed is not None else None,
            "noise_seeds": (
                [int(s) for s in np.asarray(noise_seeds).ravel()[:W]]
                if noise_seeds is not None
                else None
            ),
            "width": int(W),
            "dt0": float(self._dt0),
            "K_list": list(self._K_list),
        }
        if plan_info["checked_proj_key"] and plan_info["checked_proj_identities"]:
            snap[plan_info["checked_proj_key"]] = dict(plan_info["checked_proj_identities"])
        return self._pack_run_return(
            outputs, snap, subnet_results, True, subnet_monitors is not None
        )

    def resume(
        self,
        snapshot: dict,
        nstep: int,
        chunk_size: int = None,
        return_snapshot: bool = False,
        monitors: Optional[list] = None,
        rng_mode: Optional[str] = None,
        subnet_monitors: Optional[dict] = None,
        **kwargs,
    ):
        """Resume from a snapshot returned by :meth:`run`."""
        ir = _cpp.ir
        if not isinstance(snapshot, dict):
            raise ValueError("snapshot must be a dict returned by run(..., return_snapshot=True)")

        snap_rng = snapshot.get("rng_mode")
        if rng_mode is None:
            rng_mode = str(snap_rng) if snap_rng is not None else "numpy"
        if rng_mode not in ("numpy", "philox"):
            raise ValueError(
                f"Unsupported rng_mode {rng_mode!r}; expected 'numpy' or 'philox'."
            )
        if snap_rng is not None and str(snap_rng) != str(rng_mode):
            raise ValueError(
                f"Incompatible snapshot rng_mode: requested {rng_mode!r}, "
                f"snapshot recorded {snap_rng!r}"
            )
        if (
            isinstance(nstep, (bool, np.bool_))
            or not isinstance(nstep, (int, np.integer))
            or int(nstep) < 0
        ):
            raise ValueError("nstep must be a non-negative integer")

        step = snapshot.get("step")
        if (
            "step" not in snapshot
            or isinstance(step, (bool, np.bool_))
            or not isinstance(step, (int, np.integer))
            or not 0 <= int(step) <= np.iinfo(np.uint64).max
        ):
            raise ValueError(
                "Invalid snapshot step: expected an integer snapshot master tick in uint64 range"
            )
        step_offset = int(step)

        raw_ckpt = snapshot.get("ir_checkpoint")
        if not isinstance(raw_ckpt, (bytes, bytearray)):
            raise ValueError("Invalid snapshot: missing 'ir_checkpoint' bytes")
        try:
            ckpt = ir.IrCheckpoint.from_bytes(bytes(raw_ckpt))
        except Exception as exc:
            raise ValueError(f"Corrupted snapshot ir_checkpoint: {exc}") from exc

        if int(ckpt.t_abs) != step_offset:
            raise ValueError(
                f"Snapshot step ({step_offset}) does not match checkpoint master tick "
                f"({int(ckpt.t_abs)}) (master cadence phase mismatch)"
            )

        snap_width = snapshot.get("width", 1)
        if int(snap_width) != self._width:
            raise ValueError(
                f"Snapshot width ({snap_width}) does not match compiled width ({self._width})"
            )

        # Restore persisted seed / noise_seeds from snapshot when omitted by caller,
        # and reject conflicting or out-of-range seed / noise_seeds overrides (R4-M2).
        snap_seed = snapshot.get("seed")
        if snap_seed is not None:
            snap_seed = self._validate_uint64_seed(snap_seed, "snapshot seed")
        if "seed" in kwargs and kwargs["seed"] is not None:
            req_seed = self._validate_uint64_seed(kwargs["seed"], "seed")
            if "seed" in snapshot and (snap_seed is None or req_seed != snap_seed):
                raise ValueError(
                    f"Incompatible snapshot seed: requested {kwargs['seed']!r}, "
                    f"snapshot recorded {snap_seed!r}"
                )
            kwargs["seed"] = req_seed
        elif snap_seed is not None:
            kwargs["seed"] = snap_seed

        snap_nseeds = snapshot.get("noise_seeds")
        if snap_nseeds is not None:
            snap_nseeds_arr = self._validate_noise_seeds(snap_nseeds, self._width)
        else:
            snap_nseeds_arr = None
        if "noise_seeds" in kwargs and kwargs["noise_seeds"] is not None:
            if self._width == 1:
                raise ValueError("noise_seeds is only supported when compiled with width > 1")
            req_ns = self._validate_noise_seeds(kwargs["noise_seeds"], self._width)
            if snap_nseeds_arr is None or not np.array_equal(req_ns, snap_nseeds_arr):
                raise ValueError(
                    "Incompatible snapshot noise_seeds: requested noise_seeds do not match snapshot"
                )
            kwargs["noise_seeds"] = req_ns
        elif snap_nseeds_arr is not None:
            kwargs["noise_seeds"] = snap_nseeds_arr

        resume_ckpts = None
        if self._width > 1:
            raw_ckpts = snapshot.get("ir_checkpoints")
            if raw_ckpts is None:
                raise ValueError(
                    f"Wide snapshot (width={self._width}) is missing required per-lane 'ir_checkpoints'"
                )
            if len(raw_ckpts) != self._width:
                raise ValueError(
                    f"Snapshot ir_checkpoints count ({len(raw_ckpts)}) != width ({self._width})"
                )
            try:
                resume_ckpts = [ir.IrCheckpoint.from_bytes(bytes(b)) for b in raw_ckpts]
            except Exception as exc:
                raise ValueError(f"Corrupted snapshot ir_checkpoints: {exc}") from exc
            if (
                int(resume_ckpts[0].plan_hash) != int(ckpt.plan_hash)
                or int(resume_ckpts[0].network_hash) != int(ckpt.network_hash)
            ):
                raise ValueError(
                    "Snapshot lane 0 ir_checkpoints[0] does not match top-level ir_checkpoint"
                )
            for lane_i, ck_l in enumerate(resume_ckpts):
                if int(ck_l.t_abs) != step_offset:
                    raise ValueError(
                        f"Snapshot lane {lane_i} checkpoint master tick ({int(ck_l.t_abs)}) "
                        f"does not match snapshot step ({step_offset}) (master cadence phase mismatch)"
                    )

        saved_sig = snapshot.get("monitor_sig")
        if saved_sig is not None and not isinstance(saved_sig, dict):
            raise ValueError("Invalid snapshot monitor_sig")
        saved_sig = saved_sig or {}

        # Strict global BW requires compatible global monitors on resume
        if not monitors and saved_sig.get("has_strict_global_bw"):
            raise ValueError("BalloonWindkessel resume requires the compatible global monitors")

        # Validate network topology / hash match against target compiled_net(s)
        total_steps = step_offset + int(nstep)
        eff_noise_seeds = kwargs.get("noise_seeds")
        lane0_seed = kwargs.get("seed")
        if self._width > 1 and self._has_stochastic and rng_mode == "philox":
            if eff_noise_seeds is not None:
                lane0_seed = int(np.asarray(eff_noise_seeds).ravel()[0])
            elif lane0_seed is None:
                lane0_seed = 42
                for sn in self._network_set.subnets:
                    if isinstance(sn.scheme, (HeunStochastic, EulerStochastic)):
                        sn_seed = getattr(sn.scheme.noise, "noise_seed", None)
                        if sn_seed is not None:
                            lane0_seed = int(sn_seed)
                            break

        _, compiled_net = self._get_compiled_net(
            rng_mode=rng_mode,
            total_steps=total_steps,
            seed_override=lane0_seed,
        )
        if int(ckpt.network_hash) != int(compiled_net.network_hash):
            raise ValueError(
                "Incompatible snapshot: network topology or configuration mismatch"
            )
        if (
            "network_hash" in snapshot
            and int(snapshot["network_hash"]) != int(compiled_net.network_hash)
        ):
            raise ValueError(
                "Incompatible snapshot: network_hash does not match compiled network"
            )
        lane_cnets_val = None
        if resume_ckpts is not None:
            lane_cnets_val = []
            for lane_i, ck_l in enumerate(resume_ckpts):
                if (
                    self._has_stochastic
                    and rng_mode == "philox"
                    and eff_noise_seeds is not None
                ):
                    l_seed = int(np.asarray(eff_noise_seeds).ravel()[lane_i])
                    _, l_cnet = self._get_compiled_net(
                        rng_mode=rng_mode,
                        total_steps=total_steps,
                        seed_override=l_seed,
                    )
                else:
                    l_cnet = compiled_net
                if int(ck_l.network_hash) != int(l_cnet.network_hash):
                    raise ValueError(
                        f"Incompatible snapshot: lane {lane_i} network_hash does not match compiled network"
                    )
                lane_cnets_val.append(l_cnet)
        saved_voi_terms = saved_sig.get("subnet_voi_terms")
        if saved_voi_terms is not None and saved_voi_terms != [
            list(v) for v in self._voi_term_names
        ]:
            raise ValueError(
                "Incompatible snapshot configuration: observed VOI terms mismatch"
            )

        # Plan requested monitors and decide full restore vs restore_neural
        plan_info = self._plan_run(
            nstep=int(nstep),
            chunk_size=chunk_size,
            monitors=monitors,
            subnet_monitors=subnet_monitors,
            rng_mode=rng_mode,
            kwargs=kwargs,
        )
        eff_seed = kwargs.get("seed")
        has_seeded_proj_obs_any = bool(
            (eff_noise_seeds is not None or eff_seed is not None)
            and any(
                getattr(pm, "obsnoise", None) is not None
                for pm in (plan_info.get("proj_spec_monitors") or {}).values()
            )
        )
        lane0_specs = (
            self._make_wide_lane_ir_specs(
                plan_info=plan_info,
                nstep=int(nstep),
                monitors=monitors,
                subnet_monitors=subnet_monitors,
                rng_mode=rng_mode,
                lane_idx=0,
                seed=eff_seed,
                noise_seeds=eff_noise_seeds,
            )
            if has_seeded_proj_obs_any
            else plan_info["ir_specs"]
        )
        mon_plan = ir.plan_monitors(compiled_net, lane0_specs)
        req_sig = self._build_monitor_sig(compiled_net, mon_plan, plan_info)

        has_requested_global = bool(monitors)
        has_requested_local = bool(subnet_monitors) and any(
            subnet_monitors.values()
            if isinstance(subnet_monitors, dict)
            else subnet_monitors
        )

        # Check strict Projection companion sidecar identities if present
        proj_key = req_sig.get("checked_proj_key")
        if proj_key and req_sig.get("checked_proj_identities"):
            saved_proj_ids = snapshot.get(proj_key)
            if saved_proj_ids != req_sig["checked_proj_identities"]:
                scope_lbl = (
                    "BalloonWindkessel"
                    if proj_key == "bw_projection_identities"
                    else "C++ co-clock global complete windows"
                )
                raise ValueError(
                    f"{scope_lbl} resume requires matching Projection snapshot identities"
                )

        if int(mon_plan.plan_hash) == int(ckpt.plan_hash):
            resume_mode = "full"
        elif not has_requested_global and not has_requested_local:
            # Pure neural-only resume (monitors=None/[] and subnet_monitors=None)
            resume_mode = "neural"
        else:
            # Plan hashes differ while monitors/subnet_monitors were explicitly requested.
            # Enforce strict mismatch refusal for BW, EEG/MEG/iEEG, complete windows, and
            # local Recorder complete windows. Also reject nonempty local-only requests
            # when strict global monitors (e.g. Bold/BW/Projection/complete-windows) were saved.
            if (
                req_sig["has_strict_global"]
                or req_sig["has_strict_global_bw"]
                or saved_sig.get("has_strict_global")
                or saved_sig.get("has_strict_global_bw")
            ):
                raise ValueError(
                    "Incompatible snapshot configuration: requested global monitors "
                    "do not match snapshot monitor plan"
                )
            if (has_requested_local or has_requested_global) and (
                req_sig["has_strict_local"] or saved_sig.get("has_strict_local")
            ):
                raise ValueError(
                    "Incompatible snapshot configuration: requested Recorder complete "
                    "window monitors do not match snapshot monitor plan"
                )
            resume_mode = "neural"

        if "plan_hash" in snapshot and int(snapshot["plan_hash"]) != int(ckpt.plan_hash):
            raise ValueError(
                f"Incompatible snapshot plan_hash ({int(snapshot['plan_hash'])}) does not match "
                f"ir_checkpoint plan_hash ({int(ckpt.plan_hash)})"
            )

        if resume_ckpts is not None and lane_cnets_val is not None:
            for lane_i, (ck_l, l_cnet) in enumerate(zip(resume_ckpts, lane_cnets_val)):
                if resume_mode == "full":
                    if l_cnet is compiled_net and not has_seeded_proj_obs_any:
                        expected_ph = int(mon_plan.plan_hash)
                    else:
                        l_specs_v = (
                            self._make_wide_lane_ir_specs(
                                plan_info=plan_info,
                                nstep=int(nstep),
                                monitors=monitors,
                                subnet_monitors=subnet_monitors,
                                rng_mode=rng_mode,
                                lane_idx=lane_i,
                                seed=eff_seed,
                                noise_seeds=eff_noise_seeds,
                            )
                            if has_seeded_proj_obs_any
                            else plan_info["ir_specs"]
                        )
                        expected_ph = int(ir.plan_monitors(l_cnet, l_specs_v).plan_hash)
                    if int(ck_l.plan_hash) != expected_ph:
                        raise ValueError(
                            f"Snapshot lane {lane_i} plan_hash ({int(ck_l.plan_hash)}) "
                            f"does not match expected monitor plan ({expected_ph})"
                        )
                elif (
                    l_cnet is compiled_net
                    and not has_seeded_proj_obs_any
                    and int(ck_l.plan_hash) != int(ckpt.plan_hash)
                ):
                    raise ValueError(
                        f"Snapshot lane {lane_i} plan_hash ({int(ck_l.plan_hash)}) "
                        f"does not match lane 0 plan_hash ({int(ckpt.plan_hash)})"
                    )

        # R6-M1: Preflight-validate host Bold/TemporalAverage snapshot compatibility
        # BEFORE touching runner state, _bold_states, or neural RNG.
        # Note: MosaicLegacy raw state streams use ModeReduction.Sum (n_out_modes == 1 per lane).
        snap_mon_states = snapshot.get("monitor_states")
        if (has_requested_global or has_requested_local) and (
            plan_info["has_py_bold"]
            or plan_info["has_py_tavg"]
            or any(
                isinstance(k, tuple)
                and len(k) >= 1
                and k[0] in ("bold", "temporal_average")
                for k in (snap_mon_states or {})
            )
        ):
            _validate_host_monitor_snapshot_compat(
                monitors or [],
                snap_mon_states,
                self._n_voi_list,
                self._n_nodes_list,
                [int(self._width)] * len(self._n_modes_list),
                py_global_indices=plan_info["py_global_indices"],
                n_cvar_list=self._n_cvar_list,
                ctavg_modes_list=[
                    int(self._n_modes_list[si]) * int(self._width)
                    for si in range(len(self._n_modes_list))
                ],
            )

        prev_bold_states = self._bold_states
        if monitors and snap_mon_states is not None:
            self._bold_states = _copy_monitor_states(snap_mon_states)

        succeeded = False
        try:
            res = self.run(
                int(nstep),
                chunk_size,
                initial_states=None,
                monitors=monitors,
                return_snapshot=return_snapshot,
                _step_offset=step_offset,
                _resuming=True,
                rng_mode=rng_mode,
                subnet_monitors=subnet_monitors,
                _resume_ckpt=ckpt,
                _resume_ckpts=resume_ckpts,
                _resume_mode=resume_mode,
                **kwargs,
            )
            succeeded = True
            return res
        except Exception:
            self._bold_states = prev_bold_states
            raise
        finally:
            if succeeded and self._bold_states:
                for runtime in self._bold_states.values():
                    if isinstance(runtime, dict) and runtime.get("from_snapshot"):
                        runtime["from_snapshot"] = False


class CppBackend:
    """SIMD C++ backend for mosaic NetworkSet simulations."""

    _CACHE_DIR = None

    _RUN_FN_CACHE = {}  # topology-key -> cached _run_network_fn token

    def __init__(self):
        # Kernel-side monitor engines (Bold HRF convolution, Raw/SubSample
        # collection) are on by default; disable to force the shared Python
        # reference path (used by the parity tests).
        self.enable_kernel_monitors = True
        self._runtime_libraries = {}

    # ---- cache / misc helpers ----

    @classmethod
    def get_cache_dir(cls):
        import os
        import tempfile
        from pathlib import Path
        if cls._CACHE_DIR is None:
            d = os.environ.get("TVB_CPP_CACHE_DIR")
            if d:
                cls._CACHE_DIR = Path(d)
            else:
                xdg = os.environ.get("XDG_CACHE_HOME")
                if xdg:
                    cls._CACHE_DIR = Path(xdg) / "tvb" / "cpp"
                else:
                    cls._CACHE_DIR = Path(tempfile.gettempdir()) / "tvb_cpp_cache"
            cls._CACHE_DIR.mkdir(parents=True, exist_ok=True)
        return cls._CACHE_DIR

    @classmethod
    def clear_cache(cls):
        global _GEN_IDS, _GEN_META
        import shutil
        from . import dfungen, ir_adapters as _ir_adapters

        if cls._CACHE_DIR is not None:
            try:
                shutil.rmtree(cls._CACHE_DIR)
            except OSError:
                pass
        cls._CACHE_DIR = None
        cls._RUN_FN_CACHE.clear()
        _GEN_LIB.clear()
        _GEN_IDS = {}
        _GEN_META = {}
        dfungen._RUNTIME_BUILD_DIRS.clear()
        _ir_adapters._CUSTOM_DFUN_CACHE.clear()

    @classmethod
    def _stim_estimate_mb(cls, sn_info, nstep):
        n_cvar = len(sn_info.model.cvar)
        n_bytes = n_cvar * sn_info.n_nodes * sn_info.n_modes * nstep * 4
        return n_bytes / (1024 * 1024)

    def _resolve_named_params(self, network_set, params):
        return _resolve_named_params(network_set, params)

    @classmethod
    def _ensure_generic_dfuns(cls, model=None):
        """Generate + compile + load the runtime dfun library.

        Called only for a model that is neither hand-written (``_MODEL_IDS``)
        nor in the built-in table, so stock models never trigger a g++ compile.

        When *model* is supplied (the normal unrecognized user-model path from
        ``_model_key``), only that single model is compiled via
        ``only_extra=True`` without scanning ``tvb.simulator.models``.  When
        *model* is ``None``, falls back to full discovery excluding built-ins.

        The library is emitted at ``start_id = max(built-in id) + 1``, i.e. in
        an id range strictly above every built-in id, and it *excludes* the
        built-in table's own names: stock models already ship as kernels
        inside the extension, so re-emitting and re-compiling them into the
        runtime library would only add dead kernels (and g++ time) to the
        cache.  Ids are positional over sorted class names, so without the
        disjoint range a user model sorting before the stock ones
        (``AaaProbe``) would take id 100, shift every stock id, and —
        because src/nb_ir.cpp serves the built-in range first — silently run the
        wrong kernel.  Disjoint ranges make that structurally impossible:
        the built-in table owns 100..max_builtin, the runtime library owns
        max_builtin+1.., and dfungen gap-pads the runtime library's dispatch
        table with ``nullptr`` over the built-in range so those ids fall
        through instead of calling a null slot.  With no built-in table at
        all the original 100-based range is used unchanged (and nothing is
        excluded).

        Cache entries are content-addressed in a process-private directory.
        Each subnet retains its own entry; resolving another library never
        changes existing simulations or the extension's low-level default.
        """
        global _GEN_IDS, _GEN_META
        from . import dfungen
        builtin = _builtin_model_table()
        builtin_ids = [int(m["mid"]) for m in builtin.values()]
        start_id = (_GENERIC_BASE if not builtin_ids
                    else max(_GENERIC_BASE, max(builtin_ids)) + 1)
        if model is not None:
            svd = getattr(model, "state_variable_dfuns", None)
            if not (isinstance(svd, dict) and svd):
                raise NotImplementedError(
                    f"CppBackend does not support {type(model).__name__}"
                )
            lib_path, ids, meta = dfungen.generate_lib(
                cls.get_cache_dir(),
                extra_models={type(model).__name__: model},
                start_id=start_id,
                exclude=list(builtin),
                only_extra=True,
            )
        else:
            lib_path, ids, meta = dfungen.generate_lib(
                cls.get_cache_dir(), start_id=start_id, exclude=list(builtin))
        key = str(lib_path)
        if key not in _GEN_LIB:
            # C++ CustomDfunHandle owns the dlopen/LoadLibrary lifetime;
            # no redundant ctypes.CDLL handle is needed here.
            _GEN_LIB[key] = _GeneratedLibrary(None, dict(ids), dict(meta), 0, key)
        entry = _GEN_LIB[key]
        # Informational aliases for the most recently resolved library only.
        # Dispatch and parameter packing use the owning entry, not these aliases.
        _GEN_IDS, _GEN_META = entry.ids, entry.metadata
        return entry

    @staticmethod
    def _model_supported(name: str) -> bool:
        """Whether *name* has a kernel: hand-written, built-in generated, or in
        a runtime library compiled during this process."""
        return (name in _MODEL_IDS or name in _builtin_model_table()
                or any(name in entry.ids for entry in _GEN_LIB.values()))

    @staticmethod
    def _packing_parm_names(model, meta) -> list:
        """Parameter names to pack, taken from the table the kernel came from.

        ``parr`` is indexed positionally by the dfun, so the packing order must
        be the table's own ``parm_names`` — the order that kernel was generated
        with — not an independently derived one.  The instance's global+spatial
        names are checked against it: a different count means the kernel would
        read past the end of the packed array, a different set means values
        would land in the wrong slots.  Either is a wrong-dynamics bug, so it
        fails loudly here, naming the model.
        """
        table = [str(p) for p in meta["parm_names"]]
        try:
            own = (list(model.global_parameter_names)
                   + list(model.spatial_parameter_names))
        except AttributeError:
            own = [str(p) for p in (getattr(model, "parameter_names", None) or ())]
        if int(meta["n_parm"]) != len(table) or len(own) != len(table):
            raise ValueError(
                f"{type(model).__name__}: its dfun declares {meta['n_parm']} "
                f"parameter(s) {table} but this instance has {len(own)} {own}; "
                f"parameter packing would not match the kernel")
        if set(table) != set(own):
            raise ValueError(
                f"{type(model).__name__}: its dfun packs {table} but this "
                f"instance declares {own}; the model definition has changed "
                f"since the kernel was generated (rebuild the extension)")
        return table

    @staticmethod
    def _check_dfun_signature(model, meta):
        """Raise when a model's dfun fingerprint differs from its kernel's.

        The kernel a class name resolves to may have been generated from a
        *different* class that happens to share the name (a shadowing class
        with identical parameters but altered equations slips past the
        parameter-packing check, which only sees shapes).  Compares
        ``dfungen.kernel_def_fingerprint(type(model))`` (invariant to runtime
        parameters and derived matrices so non-default ``ReducedSet*``
        instances match) against ``meta["signature"]``, falling back to
        ``model_dfun_signature`` only if ``kernel_def_fingerprint`` is absent.
        A kernel emitted without a fingerprint skips the check.
        """
        from . import dfungen
        expected = str(meta.get("signature") or "")
        if not expected:
            return
        name = type(model).__name__
        kdf_fn = getattr(dfungen, "kernel_def_fingerprint", None)
        if kdf_fn is not None:
            try:
                got = kdf_fn(type(model))
            except TypeError:
                got = kdf_fn(model)
            if got == expected:
                return
            got_inst = kdf_fn(model)
            if got_inst == expected:
                return
            raise ValueError(
                f"{name}: a dfun kernel for this class name exists but was "
                f"generated from different equations (dfun fingerprint "
                f"{got} != {expected}); rename the class or rebuild the "
                f"extension")
        got = dfungen.model_dfun_signature(model)
        if got == expected:
            return
        # Generic kernels are emitted from a default instance where scalar
        # traits live in global_parameter_names; when a runtime instance sets
        # per-node arrays on any parameter, Model.spatial_parameter_names
        # shifts that name out of global_parameter_names without changing the
        # equations.  Verify the equations still match under the kernel's split.
        try:
            spatial_names = list(model.spatial_parameter_names)
            global_names = list(model.global_parameter_names)
        except AttributeError:
            spatial_names = []
            global_names = []
        if spatial_names:
            table = [str(p) for p in meta.get("parm_names", ())]
            own = global_names + spatial_names
            if set(table) == set(own) and len(table) == len(own):
                class _SigProxy:
                    def __init__(self, m, g_names, s_names):
                        self._m = m
                        self.global_parameter_names = g_names
                        self.spatial_parameter_names = s_names

                    def __getattr__(self, attr):
                        return getattr(self._m, attr)

                for split in range(len(table), -1, -1):
                    proxy = _SigProxy(model, table[:split], table[split:])
                    if dfungen.model_dfun_signature(proxy) == expected:
                        return
        raise ValueError(
            f"{name}: a dfun kernel for this class name exists but was "
            f"generated from different equations (dfun fingerprint "
            f"{got} != {expected}); rename the class or rebuild the "
            f"extension")

    def _model_key(self, model):
        """Return (model_id, n_parm, n_cvar, n_svar, parm_names) for a model
        instance.

        Resolution order mirrors src/nb_ir.cpp's dispatch: hand-written kernels
        first (parity was established against them), then the table compiled
        into the extension, then the runtime-compiled library for models
        neither covers.
        """
        name = type(model).__name__
        if name in _MODEL_IDS:
            parm = _MODEL_PARM_NAMES[name]
            return _MODEL_IDS[name], len(parm), None, None, parm
        builtin = _builtin_model_table()
        if name in builtin:
            meta = builtin[name]
            parm = self._packing_parm_names(model, meta)
            self._check_dfun_signature(model, meta)
            return (int(meta["mid"]), len(parm), int(meta["n_cvar"]),
                    int(meta["n_svar"]), parm)
        entry = self._ensure_generic_dfuns(model)
        ids, metadata = entry.ids, entry.metadata
        if name not in ids:
            raise NotImplementedError(
                f"CppBackend does not support {name}"
            )
        meta = metadata[name]
        parm = self._packing_parm_names(model, meta)
        self._check_dfun_signature(model, meta)
        self._runtime_libraries[name] = entry
        return (ids[name], len(parm), int(meta["n_cvar"]),
                int(meta["n_svar"]), parm)

    # ------------------------------------------------------------------
    # build / run (v2 typed IR engine)
    # ------------------------------------------------------------------

    def compile(
        self,
        network_set: NetworkSet,
        print_source: bool = False,
        debug_nojit: bool = False,
        eager: bool = True,
        width: int = 1,
    ) -> CompiledCppSim:
        """Build the C++ v2 IR simulation for *network_set*.

        *width* is the SIMD lane count (batch members packed per lane):
        use 1 for single simulations, 4/8/16 for SIMD batch lanes.
        """
        from . import ir_adapters as _ir_adapters
        from tvb.simulator.backend.mosaic_common import _validate_multi_dt

        if isinstance(width, (bool, np.bool_)) or width not in (1, 4, 8, 16):
            raise ValueError(
                f"Unsupported SIMD width {width!r}; expected one of (1, 4, 8, 16)."
            )
        width = int(width)
        _validate_multi_dt(network_set)

        ir = _cpp.ir
        net_spec, _ = _ir_adapters.lower_mosaic_network(
            network_set,
            monitors=[],
            profile=ir.ScientificProfile.MosaicLegacy,
            nstep=0,
            rng_mode="numpy",
        )
        compiled_net = ir.compile_network(net_spec)

        key = (int(compiled_net.network_hash), width)
        token = self._RUN_FN_CACHE.get(key)
        if token is None:
            token = object()
            self._RUN_FN_CACHE[key] = token
        cc = CompiledCppSim(self, network_set, net_spec, compiled_net, width)
        cc._run_network_fn = token
        return cc

    def _validate_monitors(self, monitors, chunk_size):
        from tvb.simulator.monitors import Raw, SubSample, AfferentCoupling
        cs = chunk_size or 1
        for m in (monitors or []):
            if isinstance(m, SubSample) and cs != 1:
                raise ValueError(
                    "SubSample monitor requires chunk_size=1 "
                    f"(got chunk_size={chunk_size})")
            if (isinstance(m, Raw) and not isinstance(m, AfferentCoupling)
                    and cs != 1):
                raise ValueError(
                    "Raw monitor requires chunk_size=1; "
                    "pass chunk_size=1 to run_network()")

    _STRUCTURAL_MODEL_SWEEP_PARAMS = {
        "Hopfield": frozenset({"dynamic"}),
        "ReducedSetFitzHughNagumo": frozenset({"number_of_modes", "nu", "nv"}),
        "ReducedSetHindmarshRose": frozenset({"number_of_modes", "nu", "nv"}),
    }

    @classmethod
    def _collect_projection_aliases(cls, network_set) -> set:
        from tvb.simulator.backend.mosaic_common import _build_projection_registry

        proj_aliases = set()
        for entry in _build_projection_registry(network_set):
            proj_aliases.update(entry["aliases"])
        return proj_aliases

    @classmethod
    def _check_structural_model_param(cls, model, raw_param: str, display_key: str) -> None:
        if model is None:
            return
        param_base = str(raw_param).split("[", 1)[0]
        model_name = type(model).__name__
        for base in type(model).__mro__:
            if param_base in cls._STRUCTURAL_MODEL_SWEEP_PARAMS.get(base.__name__, ()):
                raise ValueError(
                    f"Sweep parameter '{display_key}' ({model_name}.{param_base}) is "
                    "structural and cannot be swept in-place."
                )
        ir_mod = getattr(_cpp, "ir", None)
        if ir_mod is None:
            return
        find_fn = getattr(ir_mod, "find_model_by_name", None)
        classify_fn = getattr(ir_mod, "classify_sweep_param", None)
        structural_cls = getattr(
            getattr(ir_mod, "SweepParamClass", None), "Structural", None
        )
        if find_fn is None or classify_fn is None or structural_cls is None:
            return
        if find_fn(model_name) is None:
            return
        if hasattr(model, param_base) and classify_fn(model_name, param_base) == structural_cls:
            raise ValueError(
                f"Sweep parameter '{display_key}' ({model_name}.{param_base}) is "
                "structural and cannot be swept in-place."
            )

    @classmethod
    def _validate_no_structural_sweep_params(cls, network_set, param_grid) -> None:
        """Raise ValueError upfront if any sweep key classifies as Structural."""
        from collections.abc import Mapping

        if not param_grid or not isinstance(param_grid, Mapping):
            return
        subnets = list(getattr(network_set, "subnets", None) or ())
        subnet_by_name = {str(getattr(sn, "name", "")): sn for sn in subnets}
        proj_aliases = cls._collect_projection_aliases(network_set)
        for raw_key in param_grid.keys():
            key = str(raw_key)
            if "." not in key:
                continue
            parts = key.split(".")
            if parts[0] in subnet_by_name and (
                (len(parts) == 2 and (parts[1] == "noise_scale" or parts[1].split("[", 1)[0] == "nsig"))
                or (len(parts) == 3 and parts[1] == "nsig")
            ):
                continue
            if len(parts) >= 2 and parts[-1] == "obsnoise_scale":
                continue
            if (
                parts[-1] == "scale"
                and (
                    (len(parts) in (2, 3) and parts[0] in ("stim", "stimulus") and parts[0] not in subnet_by_name)
                    or (len(parts) in (3, 4) and parts[0] in subnet_by_name and parts[1] in ("stim", "stimulus"))
                )
            ):
                continue
            proj_key, _attr = key.rsplit(".", 1)
            if proj_key in proj_aliases or any(
                a.endswith("." + proj_key) for a in proj_aliases
            ):
                continue
            if proj_key == "coupling" and "coupling" not in subnet_by_name:
                continue
            sname, raw_param = key.split(".", 1)
            if (
                sname == "model"
                and "model" not in subnet_by_name
                and "model" not in proj_aliases
                and len(subnets) == 1
                and "." not in raw_param
            ):
                cls._check_structural_model_param(
                    getattr(subnets[0], "model", None), raw_param, key
                )
                continue
            if sname in subnet_by_name and "." not in raw_param:
                cls._check_structural_model_param(
                    getattr(subnet_by_name[sname], "model", None), raw_param, key
                )

    @classmethod
    def _validate_no_structural_sweep_descriptor(
        cls,
        network_set,
        sweep_descriptor,
        *,
        reject_derived_recompute: bool = False,
    ) -> None:
        """Raise ValueError upfront if any legacy sweep_descriptor entry is unsupported."""
        if not sweep_descriptor:
            return
        subnet_by_name = {
            str(getattr(sn, "name", "")): sn
            for sn in (getattr(network_set, "subnets", None) or ())
        }
        ir_mod = getattr(_cpp, "ir", None)
        classify_fn = getattr(ir_mod, "classify_sweep_param", None)
        derived_cls = getattr(
            getattr(ir_mod, "SweepParamClass", None), "DerivedRecompute", None
        )
        for desc in sweep_descriptor:
            if not isinstance(desc, dict) or desc.get("type") != "model":
                continue
            sname = str(desc.get("subnet", ""))
            raw_param = str(desc.get("param", ""))
            if sname in subnet_by_name:
                model = getattr(subnet_by_name[sname], "model", None)
                cls._check_structural_model_param(
                    model, raw_param, f"{sname}.{raw_param}"
                )
                if (
                    reject_derived_recompute
                    and model is not None
                    and classify_fn is not None
                    and derived_cls is not None
                ):
                    param_base = raw_param.split("[", 1)[0]
                    model_name = type(model).__name__
                    find_fn = getattr(ir_mod, "find_model_by_name", None)
                    if (
                        find_fn is not None
                        and find_fn(model_name) is not None
                        and classify_fn(model_name, param_base) == derived_cls
                    ):
                        raise ValueError(
                            f"Sweep parameter '{sname}.{raw_param}' "
                            f"({model_name}.{param_base}) requires derived-data "
                            "recomputation and cannot be swept via legacy "
                            "run_sweep(); use sweep() or sweep_ir()."
                        )

    def run_network(
        self,
        network_set: NetworkSet,
        nstep: int,
        chunk_size: int = None,
        print_source: bool = False,
        initial_states: Optional[list] = None,
        debug_nojit: bool = False,
        monitors: Optional[list] = None,
        rng_mode: str = "numpy",
        subnet_monitors: Optional[dict] = None,
        **kwargs,
    ):
        """Run a mosaic simulation on the C++ v2 IR backend.

        Equivalent to ``self.compile(network_set).run(nstep, ...)``.
        """
        if monitors is not None and any(isinstance(m, BalloonWindkessel) for m in monitors):
            # Reject unsupported topology before compiling a model that might
            # itself be unsupported. Compiled runs also check native geometry.
            if any(sn.model.number_of_modes != 1 for sn in network_set.subnets):
                raise NotImplementedError("BalloonWindkessel requires one source mode")
        width = kwargs.pop("width", 1)
        cn = self.compile(
            network_set, print_source=print_source, debug_nojit=debug_nojit, width=width
        )
        return cn.run(
            nstep, chunk_size, initial_states, monitors,
            rng_mode=rng_mode, subnet_monitors=subnet_monitors, **kwargs,
        )

    def run_ir(
        self,
        network_set,
        nstep: int,
        *,
        monitors: Optional[list] = None,
        initial_states: Optional[list] = None,
        rng_mode: str = "numpy",
        coupling_schedule=None,
        profile=None,
        subnet_monitors: Optional[dict] = None,
    ):
        """Execute *network_set* via the Layer 1-3 typed IR runner."""
        from . import ir_adapters as _ir_adapters

        ir_kwargs = {
            "initial_states": initial_states,
            "monitors": monitors,
            "rng_mode": rng_mode,
        }
        if coupling_schedule is not None:
            ir_kwargs["coupling_schedule"] = coupling_schedule
        if profile is not None:
            ir_kwargs["profile"] = profile
        if subnet_monitors is not None:
            ir_kwargs["subnet_monitors"] = subnet_monitors
        return _ir_adapters.run_mosaic_slice(network_set, int(nstep), **ir_kwargs)

    def sweep_ir(
        self,
        network_set,
        nstep: Optional[int] = None,
        param_grid=None,
        **kwargs,
    ):
        """Execute a parameter sweep on *network_set* via the Layer 4 IR sweep runner."""
        from . import ir_adapters as _ir_adapters

        return _ir_adapters.run_ir_sweep(network_set, nstep, param_grid, **kwargs)

    # ------------------------------------------------------------------
    # sweeps: multithreaded SIMD batches (lanes = sweep members)
    # ------------------------------------------------------------------

    _ONLINE_FEATURE_NAMES = (
        frozenset(
            sp.canonical_name
            for sp in _cpp.ir.list_features()
            if sp.supports_online
        )
        if hasattr(_cpp, "ir") and hasattr(_cpp.ir, "list_features")
        else frozenset({
            "mean", "var", "std", "min", "max", "rms", "abs_energy", "log_power",
            "average_power", "auc", "auc_trapz", "zero_crossing",
            "burstiness", "moments", "temporal_moments", "skewness", "kurtosis",
            "centroid", "temporal_centroid",
            "n_peaks", "first_peak_time", "mean_ibi",
            "fc_tril", "fc_fisher_z", "fc_summary", "fc_sc_corr",
            "fc_eigenspectrum", "fcd_summary", "kuramoto_sync", "stft_tokens",
            "psd_raw", "spectrum_stats", "spectrum_auc", "spectrum_moments",
            "welch_psd", "spectral_centroid", "soft_peak_freq",
            "spectral_coherence", "band_coherence",
            "median", "mad", "median_abs_dev", "iqr", "entropy",
        })
    )

    def _sweep_v2(
        self,
        network_set,
        params,
        nstep: int,
        *,
        n_workers: Optional[int],
        monitor: str,
        monitor_period: int,
        bold_period: Optional[float],
        chunk_size: Optional[int],
        initial_states: Optional[list],
        node_indices: Optional[dict],
        width: int,
        progress: bool,
        features: Optional[list],
        noise_seeds: Optional[np.ndarray],
        shared_noise: bool,
        rng_mode: Optional[str],
        seed: Optional[int],
        bw: Optional[dict],
        retain_traces: bool,
        n_sweep: Optional[int] = None,
        feature_params: Optional[dict] = None,
        device: Optional[str] = None,
    ) -> "SweepResult":
        """Execute ``sweep(...)`` via Layer 4 ``ir_adapters.run_ir_sweep_result``."""
        from . import ir_adapters as _ir_adapters
        from tvb.simulator.backend.mosaic_common import _validate_multi_dt
        from tvb.simulator.monitors import (
            Bold,
            Raw,
            SubSample,
            TemporalAverage,
        )

        ir = _cpp.ir
        dt0 = _validate_multi_dt(network_set)
        subnets = list(network_set.subnets)
        cs = int(chunk_size) if chunk_size is not None else 1
        eff_bold_period = float(bold_period) if bold_period is not None else 2000.0
        want_traces = bool(retain_traces) and monitor not in ("none", "features")
        has_bw = bw is not None
        eff_retain_traces = want_traces or has_bw

        str_feats = []
        call_feats = []
        if features is not None:
            for f in features:
                if isinstance(f, str):
                    str_feats.append(f)
                elif callable(f):
                    call_feats.append(f)
                else:
                    raise TypeError(
                        f"Unsupported sweep feature {f!r}; expected a feature name "
                        "string or callable."
                    )
        if call_feats and not want_traces:
            raise ValueError(
                "Callable feature extractors require retain_traces=True with a "
                "trace monitor (e.g. monitor='tavg', 'raw', 'subsample', or 'bold'); "
                "cannot evaluate callables when traces are not retained."
            )

        ir_monitors = []
        ir_subnet_monitors = {}

        def _sn_tavg_period(sn_obj) -> float:
            # R5-B3 / R5-M3: All sweep local monitors run on the master clock dt0
            # (use_master_clock=True) so slow subnets natively average held states
            # and online features on the exact dt0*cs master-grid windows.
            return float(dt0) * cs

        if monitor == "tavg":
            if want_traces or str_feats:
                for sn in subnets:
                    ir_subnet_monitors[sn.name] = [
                        TemporalAverage(period=_sn_tavg_period(sn))
                    ]
        elif monitor == "raw":
            for sn in subnets:
                if cs > 1 and want_traces:
                    ir_subnet_monitors[sn.name] = [
                        TemporalAverage(period=_sn_tavg_period(sn)),
                        Raw(),
                    ]
                else:
                    ir_subnet_monitors[sn.name] = [Raw()]
        elif monitor == "subsample":
            for sn in subnets:
                sub_mon = SubSample(period=float(dt0) * int(monitor_period))
                if want_traces:
                    ir_subnet_monitors[sn.name] = [
                        TemporalAverage(period=_sn_tavg_period(sn)),
                        sub_mon,
                    ]
                else:
                    ir_subnet_monitors[sn.name] = [sub_mon]
        elif monitor == "bold":
            for sn in subnets:
                ir_subnet_monitors[sn.name] = [Bold(period=eff_bold_period)]
        elif monitor == "features" or (monitor == "none" and str_feats):
            for sn in subnets:
                ir_subnet_monitors[sn.name] = [
                    TemporalAverage(period=_sn_tavg_period(sn))
                ]

        if bold_period is not None and monitor not in ("bold", "none", "features"):
            for sn in subnets:
                ir_subnet_monitors.setdefault(sn.name, []).append(
                    Bold(period=eff_bold_period)
                )

        if bw is not None:
            global_bw = bw.get("global")
            if global_bw is not None:
                ir_monitors.append(global_bw)
            for sname, bw_mon in (bw.get("local") or {}).items():
                ir_subnet_monitors.setdefault(sname, []).append(bw_mon)

        # Track the primary monitor index for each subnet so multi-subnet
        # sweeps compute online_features for every subnet, not just subnet 0.
        primary_mon_indices = []
        mon_cursor = len(ir_monitors)
        for sn in subnets:
            sn_mons = ir_subnet_monitors.get(sn.name)
            if sn_mons:
                primary_mon_indices.append(mon_cursor)
                mon_cursor += len(sn_mons)

        if not ir_monitors and not ir_subnet_monitors:
            # Explicit empty monitor list so lower_mosaic_network does not add default Raw.
            pass_monitors = []
            pass_subnet_monitors = None
        else:
            pass_monitors = ir_monitors if ir_monitors else None
            pass_subnet_monitors = ir_subnet_monitors if ir_subnet_monitors else None

        # Per-row seeds take precedence over seed/shared_noise (matching v1).
        eff_row_seeds = None
        if noise_seeds is not None:
            eff_row_seeds = CompiledCppSim._validate_noise_seeds(noise_seeds, None)

        eff_rng_mode = rng_mode if rng_mode is not None else "philox"
        if seed is not None:
            eff_seed = CompiledCppSim._validate_uint64_seed(seed, "seed")
        elif eff_row_seeds is not None and eff_row_seeds.size > 0:
            eff_seed = int(eff_row_seeds[0])
        elif eff_rng_mode == "numpy":
            # Preserve live Python RandomState when caller did not pass an explicit seed.
            eff_seed = None
        else:
            eff_seed = 42
            for sn in subnets:
                if isinstance(sn.scheme, (HeunStochastic, EulerStochastic)):
                    sn_seed = getattr(sn.scheme.noise, "noise_seed", None)
                    if sn_seed is not None:
                        eff_seed = int(sn_seed)
                        break

        eff_shared_noise = False if eff_row_seeds is not None else bool(shared_noise)
        if sys.platform == "emscripten":
            eff_threads = 1
        elif n_workers is not None:
            eff_threads = max(1, int(n_workers))
        else:
            eff_threads = 0

        if monitor == "bold":
            dt_samp = eff_bold_period
        elif monitor == "subsample":
            dt_samp = dt0 * int(monitor_period)
        elif monitor == "raw":
            dt_samp = dt0
        else:
            dt_samp = dt0 * cs
        if str_feats:
            feat_params = dict(feature_params) if feature_params is not None else {}
            if "fs" not in feat_params:
                feat_params["fs"] = (1.0 / dt_samp) if dt_samp > 0.0 else 1.0
        else:
            feat_params = None
        want_ctavg = bool(want_traces) and monitor in ("tavg", "raw", "subsample")

        res = _ir_adapters.run_ir_sweep_result(
            network_set,
            int(nstep),
            params,
            monitors=pass_monitors,
            subnet_monitors=pass_subnet_monitors,
            initial_states=initial_states,
            width=int(width),
            n_threads=eff_threads,
            retain_traces=eff_retain_traces,
            features=(str_feats if str_feats else None),
            feature_params=feat_params,
            feature_monitor_indices=(
                None
                if want_ctavg
                else (primary_mon_indices if (str_feats and primary_mon_indices) else None)
            ),
            shared_noise=eff_shared_noise,
            seed=eff_seed,
            row_seeds=eff_row_seeds,
            rng_mode=eff_rng_mode,
            profile=ir.ScientificProfile.MosaicLegacy,
            progress=bool(progress),
            want_ctavg=want_ctavg,
            master_grid_zoh=True,
            master_clock_local=True,
            node_indices=node_indices,
            n_sweep=n_sweep,
            flush_partial_tail=True,
            prefer_raw_feature_monitor=(monitor in ("raw", "subsample")),
            device=device,
        )

        if not str(getattr(res, "backend", "")).startswith(("cpp-vulkan", "cpp-metal", "cpp-webgpu")):
            eff_workers_label = eff_threads if eff_threads > 0 else _default_workers()
            res.backend = f"cpp-simd(width={int(width)},workers={eff_workers_label})"

        if call_feats:
            from . import features as _feat_mod
            if monitor == "bold" and res.bold:
                trace_map = res.bold
                call_dt_samp = eff_bold_period
            elif monitor == "subsample" and res.raw:
                trace_map = res.raw
                call_dt_samp = dt0 * int(monitor_period)
            elif monitor == "raw" and res.raw:
                trace_map = res.raw
                call_dt_samp = dt0
            else:
                trace_map = res.tavg
                call_dt_samp = dt0 * cs
            if trace_map:
                if res.online_features is None:
                    res.online_features = {}
                fs_val = (1.0 / call_dt_samp) if call_dt_samp > 0.0 else 1.0
                for sn in subnets:
                    if sn.name not in trace_map:
                        continue
                    arr = np.asarray(trace_map[sn.name])
                    if arr.ndim == 5:
                        arr_4d = arr[..., 0]
                    elif arr.ndim == 4:
                        arr_4d = arr
                    else:
                        continue
                    n_sw, _n_t, n_voi, n_space = arr_4d.shape
                    if n_sw == 0 or n_voi == 0:
                        continue
                    sn_feats = res.online_features.setdefault(sn.name, {})
                    for fn in call_feats:
                        sample0 = np.asarray(
                            _feat_mod.compute_feature(arr_4d[0, :, 0, :], fn, fs=fs_val),
                            dtype=np.float64,
                        )
                        buf = np.empty((n_sw, n_voi) + sample0.shape, dtype=np.float64)
                        for si in range(n_sw):
                            for vi in range(n_voi):
                                buf[si, vi] = _feat_mod.compute_feature(
                                    arr_4d[si, :, vi, :], fn, fs=fs_val
                                )
                        sn_feats[fn] = buf

        return res

    def sweep(
        self,
        network_set,
        params,
        nstep: Optional[int] = None,
        *,
        backend: str = "cpp",
        n_workers: int = None,
        monitor: str = "tavg",
        monitor_period: int = 1,
        bold_period: Optional[float] = None,
        chunk_size: Optional[int] = None,
        initial_states: Optional[list] = None,
        node_indices: Optional[dict] = None,
        width: Optional[int] = None,
        progress: bool = False,
        features: Optional[list] = None,
        noise_seeds: Optional[np.ndarray] = None,
        shared_noise: bool = False,
        rng_mode: Optional[str] = None,
        seed: Optional[int] = None,
        bw: Optional[dict] = None,
        retain_traces: bool = True,
        n_steps: Optional[int] = None,
        simulation_length: Optional[float] = None,
        feature_params: Optional[dict] = None,
        device: Optional[str] = None,
    ) -> "SweepResult":
        """Run a parameter sweep as multithreaded SIMD batches.

        Each SIMD lane (width in ``{1, 4, 8, 16}``) carries one sweep member;
        lane groups run concurrently in Python threads (the C++ kernel releases
        the GIL).  Supports deterministic and stochastic sweeps (via C++
        Philox4x32-10), separable stimuli, ``monitor`` in
        ``('tavg', 'raw', 'subsample', 'bold', 'none', 'features')``,
        ``bold_period``, ``chunk_size``, ``retain_traces``, and optional
        streaming ``features``.  Executes all sweeps on the v2 typed IR
        ``SweepRunner`` engine.

        ``bw`` is an additive mapping with optional ``global`` BW monitor and
        ``local`` mapping from subnetwork names to BW monitors. Each monitor
        supplies its VOI, period and explicit finite drive calibration. BW
        currently coexists with ``monitor='none'`` or ``'tavg'`` only, without
        ``bold_period`` or features. It does not change HRF ``monitor='bold'``.
        Each BW result uses its own physical midpoint grid; sweep rows align
        with ``sweep_values`` and padded SIMD lanes are omitted.
        """
        from . import notebook as _nb_sugar
        from tvb.simulator.backend.mosaic_common import (
            _is_classic_simulator,
            _is_mosaic_simulator,
            _resolve_sweep_steps,
            _validate_multi_dt,
        )

        if _is_classic_simulator(network_set):
            raise TypeError(
                "CppBackend.sweep() supports mosaic NetworkSet and mosaic.Simulator. "
                "For a classic tvb.simulator.Simulator, use "
                "tvb.simulator.backend.cpp.ir_adapters.run_ir_sweep(sim, ...) or "
                "tvb.simulator.fit.FitProblem(sim, ...)."
            )
        if _is_mosaic_simulator(network_set):
            msim = network_set
            if not getattr(msim, "_configured", False):
                msim.configure()
            network_set = msim.nets
            if (
                nstep is None
                and n_steps is None
                and simulation_length is None
                and getattr(msim, "simulation_length", None) is not None
                and float(msim.simulation_length) > 0.0
            ):
                simulation_length = float(msim.simulation_length)
            if rng_mode is None:
                rng_mode = str(getattr(msim, "rng_mode", "philox"))
        nstep = _resolve_sweep_steps(
            lambda: _validate_multi_dt(network_set),
            nstep=nstep,
            n_steps=n_steps,
            simulation_length=simulation_length,
            default_nstep=100,
            min_steps=1,
        )

        if backend is not None and backend not in ("cpp", "auto"):
            raise ValueError(
                f"CppBackend.sweep() only supports backend='cpp' (or 'auto'), got {backend!r}"
            )
        _reject_balloon_windkessel_sweep(monitor, bold_period)
        if width is None or width == "auto":
            n_preview = len(next(iter(params.values()))) if isinstance(params, dict) and params else 1
            width = _nb_sugar.default_width(n_preview, network_set)
        if isinstance(width, bool) or width not in (1, 4, 8, 16):
            raise ValueError(
                f"Unsupported SIMD width {width!r}; expected one of (1, 4, 8, 16)."
            )
        width = int(width)

        if monitor is None:
            monitor = "none"
        if monitor not in ("tavg", "raw", "subsample", "bold", "none", "features"):
            raise ValueError(
                f"Unsupported sweep monitor {monitor!r}; expected "
                "'tavg', 'raw', 'subsample', 'bold', 'features', or 'none'."
            )
        if chunk_size is not None and (
            isinstance(chunk_size, (bool, np.bool_))
            or not isinstance(chunk_size, (int, np.integer))
            or chunk_size <= 0
        ):
            raise ValueError("chunk_size must be a positive integer")
        if (isinstance(monitor_period, (bool, np.bool_))
                or not isinstance(monitor_period, (int, np.integer))
                or monitor_period <= 0):
            raise ValueError("monitor_period must be a positive integer")
        if bold_period is not None:
            try:
                valid_bp = (
                    not isinstance(bold_period, (bool, np.bool_))
                    and np.isfinite(float(bold_period))
                    and float(bold_period) > 0
                )
            except (TypeError, ValueError):
                valid_bp = False
            if not valid_bp:
                raise ValueError("bold_period must be positive")
        if (isinstance(nstep, (bool, np.bool_))
                or not isinstance(nstep, (int, np.integer))
                or nstep <= 0):
            raise ValueError("nstep must be a positive integer")
        if rng_mode is not None and rng_mode not in ("philox", "numpy"):
            raise ValueError(
                f"Unsupported rng_mode {rng_mode!r}; expected 'philox' or 'numpy'."
            )
        if seed is not None:
            if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
                raise ValueError("seed must be an integer")
            seed = int(seed)

        if features is not None:
            from . import features as _feat_mod
            for f in features:
                if isinstance(f, str):
                    if f not in self._ONLINE_FEATURE_NAMES and f not in _feat_mod.ALL_FEATURES:
                        raise KeyError(
                            f"unknown feature {f!r}; choices: "
                            f"{sorted(_feat_mod.ALL_FEATURES)}"
                        )
                elif not callable(f):
                    raise TypeError(
                        f"Unsupported sweep feature {f!r}; expected a feature name "
                        "string or callable."
                    )

        if bw is not None:
            if not isinstance(bw, dict) or not bw or set(bw) - {"global", "local"}:
                raise ValueError("bw must contain global and/or local placements")
            local_bw = bw.get("local", {})
            global_bw = bw.get("global")
            if not isinstance(local_bw, dict) or (not local_bw and global_bw is None):
                raise ValueError("bw requires at least one global or local monitor")
            subnet_names = {sn.name for sn in network_set.subnets}
            if set(local_bw) - subnet_names:
                raise ValueError("bw local contains unknown subnetwork names")
            if (global_bw is not None and not isinstance(global_bw, BalloonWindkessel)
                    or any(not isinstance(m, BalloonWindkessel) for m in local_bw.values())):
                raise TypeError("bw placements require BalloonWindkessel monitors")
            if monitor not in ("none", "tavg") or bold_period is not None or features:
                raise ValueError("bw supports only monitor='none' or 'tavg', without bold_period or features")

        # Reject Structural sweep parameters (e.g. Hopfield.dynamic,
        # ReducedSet*.number_of_modes/nu/nv) upfront before lowering.
        self._validate_no_structural_sweep_params(network_set, params)

        return self._sweep_v2(
            network_set,
            params,
            int(nstep),
            n_workers=n_workers,
            monitor=monitor,
            monitor_period=int(monitor_period),
            bold_period=bold_period,
            chunk_size=chunk_size,
            initial_states=initial_states,
            node_indices=node_indices,
            width=width,
            progress=bool(progress),
            features=features,
            noise_seeds=noise_seeds,
            shared_noise=shared_noise,
            rng_mode=rng_mode,
            seed=seed,
            bw=bw,
            retain_traces=bool(retain_traces),
            feature_params=feature_params,
            device=device,
        )

    def run_sweep(
        self,
        network_set,
        sweep_values: np.ndarray,
        nstep: int = 100,
        initial_states: Optional[list] = None,
        sweep_descriptor: Optional[list] = None,
        chunk_size: Optional[int] = None,
        bold_period: Optional[float] = None,
        print_source: bool = False,
        width: Optional[int] = None,
        device: Optional[str] = None,
        **monitors,
    ):
        """Legacy mosaic sweep entry point (executed via v2 IR SweepRunner)."""
        from . import notebook as _nb_sugar
        from tvb.simulator.backend.mosaic_common import (
            _build_projection_registry,
            _lookup_projection_entry,
        )

        _reject_balloon_windkessel_sweep(bold_period, *monitors.values())
        projection_names = {monitor.__name__.lower() for monitor in _REGIONAL_PROJECTION_MONITORS}
        if (projection_names.intersection(name.lower() for name in monitors)
                or any(isinstance(m, _REGIONAL_PROJECTION_MONITORS)
                       or (isinstance(m, str) and m.lower() in projection_names)
                       for option in monitors.values()
                       for m in (option if isinstance(option, (list, tuple)) else (option,)))):
            raise NotImplementedError("C++ EEG/MEG/iEEG are not supported in sweeps")
        if bold_period is not None or monitors:
            raise NotImplementedError(
                "run_sweep() does not support bold_period or monitor keyword "
                "arguments; use sweep() instead."
            )

        sweep_values = np.asarray(sweep_values, dtype=np.float32)
        if sweep_values.ndim == 1:
            sweep_values = sweep_values.reshape(-1, 1)
        elif sweep_values.ndim != 2:
            raise ValueError(
                f"sweep_values must be 1D or 2D, got shape {sweep_values.shape}."
            )

        proj_registry = _build_projection_registry(network_set)
        if sweep_descriptor is None:
            if network_set.projections:
                first_inter = next(e for e in proj_registry if e["is_inter"])
                sweep_descriptor = [
                    {
                        "type": "cfun",
                        "projection": first_inter["canonical"],
                        "param_idx": 0,
                    }
                ]
            else:
                sweep_descriptor = []

        if len(sweep_descriptor) != int(sweep_values.shape[1]):
            raise ValueError(
                f"sweep_descriptor length ({len(sweep_descriptor)}) does not match "
                f"sweep_values column count ({sweep_values.shape[1]})."
            )

        self._validate_no_structural_sweep_descriptor(
            network_set, sweep_descriptor, reject_derived_recompute=True
        )

        param_grid = {}
        for d, desc in enumerate(sweep_descriptor):
            vals_col = np.ascontiguousarray(sweep_values[:, d], dtype=np.float32)
            dtype = desc.get("type")
            if dtype == "cfun":
                pname = str(desc["projection"])
                pidx = int(desc.get("param_idx", 0))
                entry = _lookup_projection_entry(proj_registry, pname)
                if entry is None:
                    raise ValueError(f"Projection '{pname}' not found in sweep")
                proj_obj = entry["proj"]
                canonical = entry["canonical"]
                if proj_obj.cfun is None:
                    raise ValueError(
                        f"Projection '{pname}' has cfun=None; cannot sweep cfun param_idx={pidx}"
                    )
                cfun_cls = type(proj_obj.cfun).__name__
                attr_name = next(
                    (
                        aname
                        for aname, idx in _CPP_CFUN_PARAM_ATTRS.get(cfun_cls, ())
                        if idx == pidx
                    ),
                    None,
                )
                if attr_name is None:
                    raise ValueError(
                        f"Unknown cfun param_idx={pidx} for projection '{pname}' "
                        f"({cfun_cls})"
                    )
                target_key = f"{canonical}.{attr_name}"
            elif dtype == "proj_scale":
                pname = str(desc["projection"])
                entry = _lookup_projection_entry(proj_registry, pname)
                if entry is None:
                    raise ValueError(f"Projection '{pname}' not found in sweep")
                target_key = f"{entry['canonical']}.scale"
            elif dtype == "proj_cv":
                proj_names = list(desc.get("projections") or [desc["projection"]])
                for pname in proj_names:
                    pname = str(pname)
                    entry = _lookup_projection_entry(proj_registry, pname)
                    if entry is None:
                        raise ValueError(f"Projection '{pname}' not found in sweep")
                    tk = f"{entry['canonical']}.cv"
                    if tk in param_grid:
                        raise ValueError(
                            f"Duplicate sweep target {tk!r} in sweep_descriptor."
                        )
                    param_grid[tk] = vals_col
                continue
            elif dtype == "stim_scale":
                sname = str(desc["subnet"])
                stim_idx = int(desc.get("stim_idx", 0))
                target_key = f"{sname}.stim.{stim_idx}.scale"
            elif dtype == "model":
                target_key = f"{desc['subnet']}.{desc['param']}"
            elif dtype == "noise_scale":
                target_key = f"{desc['subnet']}.noise_scale"
            elif dtype == "nsig":
                sname = str(desc["subnet"])
                svar = desc.get("svar")
                nidx = int(desc.get("node_idx", -1))
                suffix = f"[{nidx}]" if nidx != -1 else ""
                target_key = f"{sname}.nsig.{svar}{suffix}" if svar else f"{sname}.nsig{suffix}"
            elif dtype == "obsnoise_scale":
                target_key = f"{desc['monitor']}.obsnoise_scale"
            else:
                raise ValueError(
                    f"Unsupported sweep_descriptor type {dtype!r}; expected one of "
                    "'cfun', 'proj_scale', 'stim_scale', 'model', 'noise_scale', "
                    "'nsig', or 'obsnoise_scale'."
                )
            if target_key in param_grid:
                raise ValueError(
                    f"Duplicate sweep target {target_key!r} in sweep_descriptor."
                )
            param_grid[target_key] = vals_col

        n_sweeps = int(sweep_values.shape[0])
        if (
            isinstance(nstep, (bool, np.bool_))
            or not isinstance(nstep, (int, np.integer))
            or int(nstep) < 0
        ):
            raise ValueError(f"nstep must be a non-negative integer, got {nstep!r}.")
        if chunk_size is not None:
            if (
                isinstance(chunk_size, (bool, np.bool_))
                or not isinstance(chunk_size, (int, np.integer))
                or int(chunk_size) < 1
            ):
                raise ValueError(
                    f"chunk_size must be a positive integer, got {chunk_size!r}."
                )
        if width is None:
            width = _nb_sugar.default_width(n_sweeps, network_set)
        elif isinstance(width, (bool, np.bool_)) or not isinstance(width, (int, np.integer)):
            raise ValueError(f"width must be an integer in (1, 4, 8, 16), got {width!r}.")
        width = int(width)
        if width not in (1, 4, 8, 16):
            raise ValueError(f"width must be one of (1, 4, 8, 16), got {width!r}.")
        cs = int(chunk_size) if chunk_size is not None else 1

        res = self._sweep_v2(
            network_set,
            param_grid,
            int(nstep),
            n_workers=None,
            monitor="tavg",
            monitor_period=1,
            bold_period=None,
            chunk_size=cs,
            initial_states=initial_states,
            node_indices=None,
            width=width,
            progress=False,
            features=None,
            noise_seeds=None,
            shared_noise=False,
            rng_mode=None,
            seed=None,
            bw=None,
            retain_traces=True,
            n_sweep=n_sweeps,
            device=device,
        )

        subnets = list(network_set.subnets)
        times = np.asarray(res.times, dtype=np.float64)
        out = []
        for tid in range(n_sweeps):
            per_sn = []
            for sn in subnets:
                t_arr = res.tavg[sn.name]
                c_arr = res.ctavg[sn.name]
                data = np.asarray(t_arr[tid], dtype=np.float32)
                ctavg = np.asarray(c_arr[tid], dtype=np.float32)
                per_sn.append((times.copy(), data, ctavg))
            out.append(per_sn)
        return out


def _default_workers():
    if sys.platform == "emscripten":
        return 1
    import os
    return max(1, (os.cpu_count() or 2) // 2)
