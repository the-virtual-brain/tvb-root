# -*- coding: utf-8 -*-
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

"""20-op autodiff DL tape, PR #820 CT-MHSA prep modules, and CRN FC/FCD fitting."""

from __future__ import annotations

from .backends import available_dl_backends, resolve_dl_device, run_tape, tape_arrays
from .ct_mhsa_prep import (
    CTMHSABlock,
    HazardRTRLBOLDHead,
    RetinalCNNFrontend,
    StructuralKLLoss,
    build_ct_mhsa_toy_graph,
    build_ct_mhsa_toy_train_tape,
)
from .fit import (
    FcFcdFitProblem,
    encode_crn_seed,
    fd_gradient,
    fit_es,
    fit_fc_fcd,
    fit_fd_adam,
)
from .tape import Graph, T, Tape, Tensor

__all__ = [
    "CTMHSABlock",
    "FcFcdFitProblem",
    "Graph",
    "HazardRTRLBOLDHead",
    "RetinalCNNFrontend",
    "StructuralKLLoss",
    "T",
    "Tape",
    "Tensor",
    "available_dl_backends",
    "build_ct_mhsa_toy_graph",
    "build_ct_mhsa_toy_train_tape",
    "encode_crn_seed",
    "fd_gradient",
    "fit_es",
    "fit_fc_fcd",
    "fit_fd_adam",
    "resolve_dl_device",
    "run_tape",
    "tape_arrays",
]
