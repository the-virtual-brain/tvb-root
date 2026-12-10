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

"""Optional C++ ``_cpp.bifurcation`` extension bridge for import safety."""

from __future__ import annotations

from typing import Any

try:
    from tvb.simulator.backend.cpp import _cpp as _RAW_CPP
except ImportError:
    _RAW_CPP = None

HAS_CPP: bool = _RAW_CPP is not None and hasattr(_RAW_CPP, "bifurcation")


class _MissingCppSubmodule:
    """Deferred error proxy for ``_cpp.<submodule>`` when extension is absent."""

    def __init__(self, subpath: str) -> None:
        self._subpath = subpath

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(
            f"tvb.simulator.bifurcation requires the compiled C++ backend "
            f"(tvb.simulator.backend.cpp._cpp; accessed '{self._subpath}.{name}'), "
            f"which is not available in this Python environment "
            f"(requires Python >= 3.11 with the C++ extension built)."
        )


class _MissingCppModule:
    """Deferred error proxy for ``_cpp`` when the C++ extension is absent."""

    def __getattr__(self, name: str) -> Any:
        if name in ("bifurcation", "ir", "fit", "optim"):
            return _MissingCppSubmodule(f"_cpp.{name}")
        raise RuntimeError(
            f"tvb.simulator.bifurcation requires the compiled C++ backend "
            f"(tvb.simulator.backend.cpp._cpp; accessed '_cpp.{name}'), "
            f"which is not available in this Python environment "
            f"(requires Python >= 3.11 with the C++ extension built)."
        )


_cpp: Any = _RAW_CPP if HAS_CPP else _MissingCppModule()
bif_ext: Any = _cpp.bifurcation

__all__ = ["HAS_CPP", "_cpp", "bif_ext"]
