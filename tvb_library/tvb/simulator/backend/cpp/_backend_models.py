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

"""Model resolution, parameter-packing validation, and sweep metadata for CppBackend."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Optional

from tvb.simulator.backend.mosaic_common import (
    _CFUN_PARAM_ATTRS,
    _build_projection_registry,
)
from tvb.simulator.plot.phase_plane._tvb_model_table import (
    TVB_MODEL_TABLE,
    _build_tvb_model_table,
)

from . import _cpp
from . import dfungen
from . import expr_compiler

# generic (expression-generated) model ids start at 100 (see src/nb_ir.cpp)
_GENERIC_BASE = 100
_BUILTIN_TABLE = None

# PreSigmoidal needs the globalT flag at slot 5 for the dynamic variant.
_CPP_CFUN_PARAM_ATTRS = dict(_CFUN_PARAM_ATTRS)
_CPP_CFUN_PARAM_ATTRS["PreSigmoidal"] = (
    _CFUN_PARAM_ATTRS["PreSigmoidal"] + [("globalT", 5)]
)

# model dispatch ids for the 3 remaining hand-written kernels (must match src/nb_ir.cpp)
_MODEL_IDS = {
    "ZerlautAdaptationFirstOrder": 10,
    "ZerlautAdaptationSecondOrder": 11,
    "CerebellarMF": 12,
}

_MODEL_ZERLAUT_BASE = [
    "g_L", "E_L_e", "E_L_i", "C_m", "b_e", "a_e", "b_i", "a_i",
    "tau_w_e", "tau_w_i", "E_e", "E_i", "Q_e", "Q_i", "tau_e", "tau_i",
    "N_tot", "p_connect_e", "p_connect_i", "g", "K_ext_e", "K_ext_i",
    "T", "external_input_ex_ex", "external_input_ex_in",
    "external_input_in_ex", "external_input_in_in", "tau_OU", "weight_noise",
]
_MODEL_ZERLAUT_POLY = (
    [f"P_e:{k}" for k in range(10)] + [f"P_i:{k}" for k in range(10)]
)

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

_MODEL_PARM_NAMES = {
    "ZerlautAdaptationFirstOrder": (
        list(_MODEL_ZERLAUT_BASE) + list(_MODEL_ZERLAUT_POLY)
    ),
    "ZerlautAdaptationSecondOrder": (
        list(_MODEL_ZERLAUT_BASE) + ["S_i"] + list(_MODEL_ZERLAUT_POLY)
    ),
    "CerebellarMF": (
        list(_MODEL_CRBL_RUNTIME)
        + [f"P_grc:{k}" for k in range(5)]
        + [f"P_goc:{k}" for k in range(5)]
        + [f"P_mli:{k}" for k in range(5)]
        + [f"P_pc:{k}" for k in range(5)]
        + ["use_legacy_goc_e_e", "add_noise_mli_pc"]
    ),
}

_STRUCTURAL_MODEL_SWEEP_PARAMS = {
    "Hopfield": frozenset({"dynamic"}),
    "ReducedSetFitzHughNagumo": frozenset({"number_of_modes", "nu", "nv"}),
    "ReducedSetHindmarshRose": frozenset({"number_of_modes", "nu", "nv"}),
}


def _builtin_model_table() -> dict:
    """Return the build-time generic-model metadata table from ``_cpp``."""
    global _BUILTIN_TABLE
    if _BUILTIN_TABLE is None:
        getter = getattr(_cpp, "generic_model_table", None)
        _BUILTIN_TABLE = (
            {} if getter is None else {str(k): dict(v) for k, v in getter().items()}
        )
    return _BUILTIN_TABLE


def model_supported(name: str, builtin_table: Optional[dict] = None) -> bool:
    """Whether *name* has a kernel: hand-written, built-in generated, or ExprVm."""
    table = _builtin_model_table() if builtin_table is None else builtin_table
    return (
        name in _MODEL_IDS
        or name in table
        or expr_compiler.has_custom_expr_model(name)
    )


def packing_parm_names(model, meta: dict) -> list:
    """Return parameter names in kernel slot order and validate against *model*."""
    table = [str(p) for p in meta["parm_names"]]
    try:
        own = list(model.global_parameter_names) + list(model.spatial_parameter_names)
    except AttributeError:
        own = [str(p) for p in (getattr(model, "parameter_names", None) or ())]
    if int(meta["n_parm"]) != len(table) or len(own) != len(table):
        raise ValueError(
            f"{type(model).__name__}: its dfun declares {meta['n_parm']} "
            f"parameter(s) {table} but this instance has {len(own)} {own}; "
            "parameter packing would not match the kernel"
        )
    if set(table) != set(own):
        raise ValueError(
            f"{type(model).__name__}: its dfun packs {table} but this "
            f"instance declares {own}; the model definition has changed "
            "since the kernel was generated (rebuild the extension)"
        )
    return table


def _raise_signature_mismatch(name: str, got: str, expected: str) -> None:
    raise ValueError(
        f"{name}: a dfun kernel for this class name exists but was "
        f"generated from different equations (dfun fingerprint "
        f"{got} != {expected}); rename the class or rebuild the extension"
    )


def _check_legacy_dfun_signature(model, meta: dict, expected: str) -> None:
    name = type(model).__name__
    got = dfungen.model_dfun_signature(model)
    if got == expected:
        return
    try:
        spatial_names = list(model.spatial_parameter_names)
        global_names = list(model.global_parameter_names)
    except AttributeError:
        spatial_names, global_names = [], []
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
    _raise_signature_mismatch(name, got, expected)


def check_dfun_signature(model, meta: dict) -> None:
    """Raise ValueError when *model*'s dfun fingerprint differs from *meta*."""
    expected = str(meta.get("signature") or "")
    if not expected:
        return
    name = type(model).__name__
    kdf_fn = getattr(dfungen, "kernel_def_fingerprint", None)
    if kdf_fn is None:
        _check_legacy_dfun_signature(model, meta, expected)
        return
    try:
        got = kdf_fn(type(model))
    except TypeError:
        got = kdf_fn(model)
    if got == expected or kdf_fn(model) == expected:
        return
    _raise_signature_mismatch(name, got, expected)


def model_key(model, builtin_table: Optional[dict] = None) -> tuple:
    """Return ``(model_id, n_parm, n_cvar, n_svar, parm_names)`` for *model*."""
    name = type(model).__name__
    if name in _MODEL_IDS:
        parm = _MODEL_PARM_NAMES[name]
        return _MODEL_IDS[name], len(parm), None, None, parm
    table = _builtin_model_table() if builtin_table is None else builtin_table
    if name in table:
        meta = table[name]
        parm = packing_parm_names(model, meta)
        check_dfun_signature(model, meta)
        return (
            int(meta["mid"]),
            len(parm),
            int(meta["n_cvar"]),
            int(meta["n_svar"]),
            parm,
        )
    mi = expr_compiler.ensure_custom_expr_model(model)
    return (
        int(mi.id),
        int(mi.n_parm),
        int(mi.n_cvar),
        int(mi.n_svar),
        list(mi.parm_names),
    )


def collect_projection_aliases(network_set) -> set:
    """Collect all projection lookup aliases in *network_set*."""
    proj_aliases = set()
    for entry in _build_projection_registry(network_set):
        proj_aliases.update(entry["aliases"])
    return proj_aliases


def check_structural_model_param(model, raw_param: str, display_key: str) -> None:
    """Raise ValueError if *raw_param* on *model* is classified as structural."""
    if model is None:
        return
    param_base = str(raw_param).split("[", 1)[0]
    model_name = type(model).__name__
    for base in type(model).__mro__:
        if param_base in _STRUCTURAL_MODEL_SWEEP_PARAMS.get(base.__name__, ()):
            raise ValueError(
                f"Sweep parameter '{display_key}' ({model_name}.{param_base}) is "
                "structural and cannot be swept in-place."
            )
    ir_mod = getattr(_cpp, "ir", None)
    if ir_mod is None:
        return
    find_fn = getattr(ir_mod, "find_model_by_name", None)
    classify_fn = getattr(ir_mod, "classify_sweep_param", None)
    structural_cls = getattr(getattr(ir_mod, "SweepParamClass", None), "Structural", None)
    if not (find_fn and classify_fn and structural_cls):
        return
    if find_fn(model_name) is not None and hasattr(model, param_base):
        if classify_fn(model_name, param_base) == structural_cls:
            raise ValueError(
                f"Sweep parameter '{display_key}' ({model_name}.{param_base}) is "
                "structural and cannot be swept in-place."
            )


def _is_subnet_noise_or_stim_key(parts: list, subnet_by_name: dict) -> bool:
    if parts[0] not in subnet_by_name:
        return False
    n = len(parts)
    if n == 2 and (parts[1] == "noise_scale" or parts[1].split("[", 1)[0] == "nsig"):
        return True
    if n == 3 and parts[1] == "nsig":
        return True
    return parts[-1] == "scale" and n in (3, 4) and parts[1] in ("stim", "stimulus")


def _is_non_model_sweep_key(parts: list, subnet_by_name: dict, proj_aliases: set) -> bool:
    """Return True when a dotted sweep key targets noise, stim, or projections."""
    if _is_subnet_noise_or_stim_key(parts, subnet_by_name):
        return True
    if len(parts) >= 2 and parts[-1] == "obsnoise_scale":
        return True
    if (
        parts[-1] == "scale"
        and len(parts) in (2, 3)
        and parts[0] in ("stim", "stimulus")
        and parts[0] not in subnet_by_name
    ):
        return True
    proj_key = ".".join(parts[:-1])
    if proj_key == "coupling" and "coupling" not in subnet_by_name:
        return True
    return proj_key in proj_aliases or any(
        a.endswith("." + proj_key) for a in proj_aliases
    )


def validate_no_structural_sweep_params(network_set, param_grid) -> None:
    """Raise ValueError upfront if any sweep key classifies as Structural."""
    if not param_grid or not isinstance(param_grid, Mapping):
        return
    subnets = list(getattr(network_set, "subnets", None) or ())
    subnet_by_name = {str(getattr(sn, "name", "")): sn for sn in subnets}
    proj_aliases = collect_projection_aliases(network_set)
    for raw_key in param_grid.keys():
        key = str(raw_key)
        if "." not in key:
            continue
        parts = key.split(".")
        if _is_non_model_sweep_key(parts, subnet_by_name, proj_aliases):
            continue
        sname, raw_param = key.split(".", 1)
        if "." in raw_param:
            continue
        is_single_alias = (
            sname == "model"
            and "model" not in subnet_by_name
            and "model" not in proj_aliases
            and len(subnets) == 1
        )
        target_sn = subnets[0] if is_single_alias else subnet_by_name.get(sname)
        if target_sn is not None:
            check_structural_model_param(getattr(target_sn, "model", None), raw_param, key)


def _check_derived_recompute_descriptor(
    model, sname: str, raw_param: str, classify_fn, find_fn, derived_cls
) -> None:
    if not (classify_fn and derived_cls and find_fn):
        return
    param_base = raw_param.split("[", 1)[0]
    model_name = type(model).__name__
    if find_fn(model_name) is not None and classify_fn(model_name, param_base) == derived_cls:
        raise ValueError(
            f"Sweep parameter '{sname}.{raw_param}' ({model_name}.{param_base}) "
            "requires derived-data recomputation and cannot be swept via legacy "
            "run_sweep(); use sweep() or sweep_ir()."
        )


def validate_no_structural_sweep_descriptor(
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
    find_fn = getattr(ir_mod, "find_model_by_name", None)
    derived_cls = getattr(
        getattr(ir_mod, "SweepParamClass", None), "DerivedRecompute", None
    )
    for desc in sweep_descriptor:
        if not isinstance(desc, dict) or desc.get("type") != "model":
            continue
        sname = str(desc.get("subnet", ""))
        raw_param = str(desc.get("param", ""))
        sn = subnet_by_name.get(sname)
        model = getattr(sn, "model", None) if sn is not None else None
        if model is None:
            continue
        check_structural_model_param(model, raw_param, f"{sname}.{raw_param}")
        if reject_derived_recompute:
            _check_derived_recompute_descriptor(
                model, sname, raw_param, classify_fn, find_fn, derived_cls
            )
