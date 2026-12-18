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

"""Layer 4 typed IR adapters for ``cpp`` v2 (thin compatibility facade).

Re-exports all public and internal lowering symbols partitioned across
:mod:`._ir_lowering_monitors`, :mod:`._ir_lowering_network`, and
:mod:`._ir_lowering_sweep`.
"""

from __future__ import annotations

from collections.abc import Sequence as _AbcSequence
import copy
import dataclasses
import math
import sys
import warnings
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.simulator.backend.cpp import dfungen
from tvb.simulator.backend.mosaic_common import (
    _CFUN_PARAM_ATTRS,
    _NAMED_PARAM_ALIASES,
    _is_classic_simulator,
    _is_mosaic_simulator,
    _resolve_sweep_steps,
    _validate_multi_dt,
)
from ._ir_lowering_monitors import (
    TvbGpuAvailableWarning,
    _ANALYTIC_STIM_EQUATION_NAMES,
    _BOLD_MONITOR_KIND_NAMES,
    _BW_PARAM_DEFAULTS,
    _CLASSIC_STOCK_MONITOR_KIND_NAMES,
    _CLASSIC_UNSUPPORTED_MONITOR_NAMES,
    _EQUATION_PARAM_TABLE,
    _F32_MAX,
    _HAS_CPP_IR,
    _PROJECTION_MONITOR_KIND_NAMES,
    _WINDOW_ACCUM_MONITOR_KIND_NAMES,
    _bold_monitor_kinds,
    _broadcast_obs_eta,
    _build_spatial_mean_from_mask,
    _classic_stock_monitor_kinds,
    _extract_bold_hrf_kernel,
    _extract_eeg_ref_vec,
    _extract_mt_state,
    _extract_projection_gain,
    _is_stock_analytic_temporal_equation,
    _lower_equation,
    _lower_monitor,
    _lower_obsnoise,
    _monitor_voi_indices,
    _noise_kind_disabled,
    _projection_monitor_kinds,
    _resolve_spatial_mean,
    _rng_kind_disabled,
    _validate_classic_equation_params,
    _window_accum_monitor_kinds,
    balloon_windkessel_nominal_params,
    ir,
)
from ._ir_lowering_network import (
    _CUSTOM_DFUN_CACHE,
    _CustomModelInfo,
    _IR_CFUN_ATTR_TO_IDX,
    _IR_CFUN_PARAM_ATTRS,
    _LOCAL_COUPLING_MODELS,
    _MODEL_DERIVED_PARAM_SLOTS,
    _SINGLE_MODE_CLASSIC_MODELS,
    _apply_mt_state,
    _broadcast_nsig_array,
    _bump_classic_run_epoch,
    _check_classic_coupling_hooks,
    _check_classic_history_hooks,
    _check_classic_stimulus_hooks,
    _check_noise_support,
    _classic_history_to_csr,
    _compute_init_voi_obs,
    _coupling_kind_none,
    _dense_to_csr,
    _expected_derived_size,
    _expected_observe_code,
    _extract_cfun_params_array,
    _extract_clamps,
    _extract_sv_bounds,
    _extract_voi_specs,
    _is_neural_ode_model,
    _lookup_model_info,
    _lower_integrator,
    _lower_noise,
    _model_has_nonint_vars,
    _model_uses_local_coupling,
    _neural_ode_model_info,
    _pack_classic_coupling,
    _pack_model_params,
    _pack_mosaic_coupling,
    _parse_scalar_bound,
    _prepare_classic_runner,
    _resolve_classic_n_steps,
    _resolve_mosaic_profile,
    _resolve_stock_coupling_base,
    _steps_until_next_monitor_emit,
    _sync_classic_simulator_from_runner,
    _sync_noise_from_runner,
    _target_scales_raw,
    _zoh_expand_trace,
    check_classic_cpp_support,
    eval_model_dfun,
    lower_classic_simulator,
    lower_mosaic_network,
    pack_model_params,
    resolve_classic_coupling_schedule,
    resolve_classic_profile,
    run_classic_simulator,
    run_classic_slice,
    run_mosaic_slice,
    stream_classic_simulator,
    stream_classic_slice,
)
from ._ir_lowering_sweep import (
    _FS_DEPENDENT_FEATURES,
    _ONLINE_FEATURE_SPECS,
    _WELCH_FEATURES,
    _clone_feature_params_with_fs,
    _clone_model,
    _lower_feature_params,
    _normalize_sweep_feature_dict,
    _parse_subnet_param_key,
    _recompute_banded_welch_from_trace,
    _rescale_spectrum_stats_and_moments,
    _set_model_param_scalar,
    _validate_u64_seed,
    _validate_u64_seed_seq,
    classify_sweep_override,
    lower_sweep_overrides,
    run_ir_sweep,
    run_ir_sweep_result,
)

from . import _ir_lowering_fit as _ir_lowering_fit  # noqa: F401
from . import _ir_lowering_sbi as _ir_lowering_sbi  # noqa: F401

__all__ = [
    "_pack_model_params",
    "pack_model_params",
    "eval_model_dfun",
    "_extract_voi_specs",
    "_pack_classic_coupling",
    "_lower_equation",
    "_lower_noise",
    "resolve_classic_profile",
    "resolve_classic_coupling_schedule",
    "check_classic_cpp_support",
    "lower_classic_simulator",
    "run_classic_slice",
    "stream_classic_slice",
    "stream_classic_simulator",
    "run_classic_simulator",
    "lower_mosaic_network",
    "run_mosaic_slice",
    "classify_sweep_override",
    "lower_sweep_overrides",
    "run_ir_sweep",
    "run_ir_sweep_result",
    "TvbGpuAvailableWarning",
]
