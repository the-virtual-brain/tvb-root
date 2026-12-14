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

"""Compact pure-NumPy reference backend, code generator, and C++ parity harness.

Supports both mosaic (:class:`tvb.simulator.mosaic.Simulator`) and classic
(:class:`tvb.simulator.simulator.Simulator`) simulators.

Given a configured simulator this package:

1. **Emits** a concise, readable, standalone float64 pure-NumPy script (zero ``tvb``
   imports) with verbatim model/stimulus/HRF equations, concatenated global monitor
   layout matching the C++ backend, and portable ``.npz`` sidecars for large matrices.
2. **Writes** it into the current working directory (script or Jupyter notebook) via
   :func:`write` / ``GeneratedScript.save``.
3. **Runs** it in-process or in an isolated ``python -I`` subprocess (:func:`run`).
4. **Compares** the C++ backend (and optionally the Python backend) against the
   generated reference (:func:`compare_cpp` -> :class:`ParityReport`).

Supported
---------
Models with ``state_variable_dfuns`` expressions (27 stock models) and trained ``NeuralODE`` networks
(any of tanh/silu/leaky_relu/softplus/elu, input/output normalisation, conditioning parameters,
local-coupling channels, multiple modes); Euler, Heun, RK4 (deterministic) and Identity integrators;
additive/multiplicative white or coloured noise (numpy MT19937 or Philox); all stock couplings;
Raw/SubSample/TemporalAverage/GlobalAverage/SpatialAverage/Afferent*/EEG/MEG/iEEG/Bold/BalloonWindkessel
monitors; region stimuli; surface local coupling; multi-dt; ``per_stage`` coupling; sub-step delay
interpolation.

Not supported (refused at generation time, never approximated): models without expressions
(CerebellarMF, ZerlautAdaptation*), complex-arithmetic models (EpileptorCodim3*), custom ``observe``,
stochastic RK4/Identity and SciPy integrators (VODE/Dopri), ``obsnoise`` on EEG/MEG/iEEG,
``StimuliSurface``, ``ProgressLogger``, non-integrated state variables, resuming a run mid-way.

A NeuralODE forward pass is evaluated in float64 from the trained float32 weights (exact widening);
the Python and C++ implementations evaluate it in float32, so per-call differences of ~1e-7 are expected.

Layout
------
``_exprs``    expression rewriting/validation + literal formatting
``lowering``  configured simulator -> plain-dict IR
``emitter``   IR -> script text (``emit``, ``write``)
``script``    :class:`GeneratedScript` and script execution
``harness``   ``run``, ``compare_cpp``, :class:`ParityReport`
"""

from __future__ import annotations

import os
from typing import Any, Optional, Sequence, Union

import numpy as np

from ._exprs import _translate_expr  # noqa: F401  (re-exported for tests)
from .emitter import emit, write
from .harness import (  # noqa: F401
    MonitorComparison,
    ParityReport,
    _run_fresh_classic,
    compare_cpp,
    run,
)
from .lowering import lower_model_for_codegen, lower_simulator
from .pyrates import PyRatesExport, has_pyrates, to_pyrates
from .script import GeneratedScript


class NumpyRefBackend:
    """Unified pure-NumPy reference backend combining codegen, execution, and C++ parity checking."""

    def __init__(self, *, inline_limit: int = 16, isolated: bool = True):
        self.inline_limit = inline_limit
        self.isolated = isolated

    def emit(self, sim: Any, initial_conditions: Optional[Sequence[np.ndarray]] = None, **kwargs: Any) -> GeneratedScript:
        kwargs.setdefault("inline_limit", self.inline_limit)
        return emit(sim, initial_conditions=initial_conditions, **kwargs)

    def write(
        self,
        sim: Any,
        path: Union[str, os.PathLike] = "",
        initial_conditions: Optional[Sequence[np.ndarray]] = None,
        **kwargs: Any,
    ) -> GeneratedScript:
        kwargs.setdefault("inline_limit", self.inline_limit)
        return write(sim, path=path, initial_conditions=initial_conditions, **kwargs)

    save_script = write

    def run(self, sim: Any, initial_conditions: Optional[Sequence[np.ndarray]] = None, **kwargs: Any) -> Any:
        kwargs.setdefault("isolated", self.isolated)
        kwargs.setdefault("inline_limit", self.inline_limit)
        return run(sim, initial_conditions=initial_conditions, **kwargs)

    def compare_cpp(self, sim: Any, initial_conditions: Optional[Sequence[np.ndarray]] = None, **kwargs: Any) -> ParityReport:
        kwargs.setdefault("isolated", self.isolated)
        kwargs.setdefault("inline_limit", self.inline_limit)
        return compare_cpp(sim, initial_conditions=initial_conditions, **kwargs)

    def to_pyrates(self, sim_or_model: Any, **kwargs: Any) -> PyRatesExport:
        return to_pyrates(sim_or_model, **kwargs)


__all__ = [
    "GeneratedScript",
    "MonitorComparison",
    "NumpyRefBackend",
    "ParityReport",
    "PyRatesExport",
    "compare_cpp",
    "emit",
    "has_pyrates",
    "lower_model_for_codegen",
    "lower_simulator",
    "run",
    "to_pyrates",
    "write",
]
