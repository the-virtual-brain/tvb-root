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

"""Compact pure-MATLAB/Octave float64 code generator and parity harness."""

from __future__ import annotations

import os
from typing import Any, Optional, Sequence, Union

import numpy as np

from ._exprs import py_expr_to_matlab  # noqa: F401
from .emitter import emit, write
from .harness import (
    MatlabMonitorComparison,
    MatlabParityReport,
    compare,
    run,
)
from .script import (
    GeneratedMatlabScript,
    find_matlab,
    find_octave,
    has_matlab,
    has_octave,
)


class MatlabRefBackend:
    """Unified pure-MATLAB/Octave reference backend (codegen, execution, and parity)."""

    def __init__(self, *, inline_limit: int = 16, engine: str = "auto", numpy_rng: bool = False):
        self.inline_limit = inline_limit
        self.engine = engine
        self.numpy_rng = numpy_rng

    def emit(
        self,
        sim: Any,
        initial_conditions: Optional[Sequence[np.ndarray]] = None,
        **kwargs: Any,
    ) -> GeneratedMatlabScript:
        kwargs.setdefault("inline_limit", self.inline_limit)
        kwargs.setdefault("numpy_rng", self.numpy_rng)
        return emit(sim, initial_conditions=initial_conditions, **kwargs)

    def write(
        self,
        sim: Any,
        path: Union[str, os.PathLike] = "",
        initial_conditions: Optional[Sequence[np.ndarray]] = None,
        **kwargs: Any,
    ) -> GeneratedMatlabScript:
        kwargs.setdefault("inline_limit", self.inline_limit)
        kwargs.setdefault("numpy_rng", self.numpy_rng)
        return write(sim, path=path, initial_conditions=initial_conditions, **kwargs)

    save_script = write

    def run(
        self,
        sim: Any,
        initial_conditions: Optional[Sequence[np.ndarray]] = None,
        **kwargs: Any,
    ) -> Any:
        kwargs.setdefault("inline_limit", self.inline_limit)
        kwargs.setdefault("numpy_rng", self.numpy_rng)
        kwargs.setdefault("engine", self.engine)
        return run(sim, initial_conditions=initial_conditions, **kwargs)

    def compare(
        self,
        sim: Any,
        initial_conditions: Optional[Sequence[np.ndarray]] = None,
        **kwargs: Any,
    ) -> MatlabParityReport:
        kwargs.setdefault("inline_limit", self.inline_limit)
        kwargs.setdefault("engine", self.engine)
        return compare(sim, initial_conditions=initial_conditions, **kwargs)


__all__ = [
    "GeneratedMatlabScript",
    "MatlabMonitorComparison",
    "MatlabParityReport",
    "MatlabRefBackend",
    "compare",
    "emit",
    "find_matlab",
    "find_octave",
    "has_matlab",
    "has_octave",
    "py_expr_to_matlab",
    "run",
    "write",
]
