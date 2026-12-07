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

"""TVB active visual search workflow backed by ``cpp`` C++ IR & optional JAX training."""

from __future__ import annotations

from tvb.simulator.active.vsearch.agent import (
    CTMHSAParams,
    IDX_L_CCA,
    IDX_L_FEF,
    IDX_L_PCIP,
    IDX_L_PCS,
    IDX_L_PFC,
    IDX_L_TCI,
    IDX_L_V1,
    IDX_L_V2,
    IDX_R_CCA,
    IDX_R_FEF,
    IDX_R_PCIP,
    IDX_R_PCS,
    IDX_R_PFC,
    IDX_R_TCI,
    IDX_R_V1,
    IDX_R_V2,
    MHSAHyperparameters,
    NetworkState,
    S100_L_CCA,
    S100_L_FEF,
    S100_L_PCIP,
    S100_L_PFC,
    S100_L_TCI,
    S100_L_V1,
    S100_R_CCA,
    S100_R_FEF,
    S100_R_PCIP,
    S100_R_PFC,
    S100_R_TCI,
    S100_R_V1,
    VisualSearchCppSession,
    VisualSearchHyperparameters,
    VisualSearchParams,
    build_variational_connectivity,
    default_mhsa_hp,
    default_visual_search_hp,
    init_visual_search,
    load_checkpoint,
    load_right_connectome,
    make_causal_lags_np,
    make_rh_eeg_monitor,
    save_checkpoint,
    summarize_connectome_posterior,
)
from tvb.simulator.active.vsearch.data import (
    COLOR_NAMES,
    LABEL_NAMES,
    LABEL_NAMES_3,
    OUTER_CELLS,
    SHAPE_NAMES,
    TrialBatch,
    generate_array_search_batch_np,
    generate_batch,
    generate_batch_np,
)
from tvb.simulator.active.vsearch.evaluate import (
    evaluate_set_size,
    rollout_cpp_episodes,
    rollout_stream_cpp,
)
from tvb.simulator.active.vsearch.probes import (
    probe_0_zero_leakage,
    probe_a_belief_update,
    probe_b_cue_vector_field,
)
from tvb.simulator.active.vsearch.schaefer100 import (
    load_schaefer100_connectome_np,
    load_schaefer100_mirror_np,
    make_schaefer100_tvb_connectivity,
)

__all__ = [
    "COLOR_NAMES",
    "CTMHSAParams",
    "IDX_L_CCA",
    "IDX_L_FEF",
    "IDX_L_PCIP",
    "IDX_L_PCS",
    "IDX_L_PFC",
    "IDX_L_TCI",
    "IDX_L_V1",
    "IDX_L_V2",
    "IDX_R_CCA",
    "IDX_R_FEF",
    "IDX_R_PCIP",
    "IDX_R_PCS",
    "IDX_R_PFC",
    "IDX_R_TCI",
    "IDX_R_V1",
    "IDX_R_V2",
    "LABEL_NAMES",
    "LABEL_NAMES_3",
    "MHSAHyperparameters",
    "NetworkState",
    "OUTER_CELLS",
    "S100_L_CCA",
    "S100_L_FEF",
    "S100_L_PCIP",
    "S100_L_PFC",
    "S100_L_TCI",
    "S100_L_V1",
    "S100_R_CCA",
    "S100_R_FEF",
    "S100_R_PCIP",
    "S100_R_PFC",
    "S100_R_TCI",
    "S100_R_V1",
    "SHAPE_NAMES",
    "TrainConfig",
    "TrialBatch",
    "VisualSearchCppSession",
    "VisualSearchHyperparameters",
    "VisualSearchParams",
    "build_variational_connectivity",
    "default_mhsa_hp",
    "default_visual_search_hp",
    "empirical_bridge",
    "evaluate_set_size",
    "forward_monitors",
    "generate_array_search_batch_np",
    "generate_batch",
    "generate_batch_np",
    "init_visual_search",
    "load_checkpoint",
    "load_right_connectome",
    "load_schaefer100_connectome_np",
    "load_schaefer100_mirror_np",
    "make_causal_lags_np",
    "make_rh_eeg_monitor",
    "make_schaefer100_tvb_connectivity",
    "make_stream_rollout",
    "probe_0_zero_leakage",
    "probe_a_belief_update",
    "probe_b_cue_vector_field",
    "rollout_cpp_episodes",
    "rollout_stream_cpp",
    "save_checkpoint",
    "summarize_connectome_posterior",
    "train_visual_search",
]


def __getattr__(name: str):
    if name in ("empirical_bridge", "forward_monitors"):
        import importlib

        return importlib.import_module(f"tvb.simulator.active.vsearch.{name}")
    if name in (
        "TrainConfig",
        "train_visual_search",
        "make_rollout",
        "make_passive_rollout",
        "make_stream_rollout",
        "_readout_step_logits",
    ):
        from tvb.simulator.active.vsearch import train as _train

        return getattr(_train, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
