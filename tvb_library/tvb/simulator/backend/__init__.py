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

from .base import BaseBackend
from .matlab_ref import (
    GeneratedMatlabScript,
    MatlabParityReport,
    MatlabRefBackend,
    emit as emit_matlab,
    has_matlab,
    has_octave,
)
from .numpy_ref import (
    GeneratedScript,
    MonitorComparison,
    NumpyRefBackend,
    ParityReport,
    PyRatesExport,
    compare_cpp,
    emit,
    emit as emit_numpy,
    has_pyrates,
    run,
    to_pyrates,
    write,
)
from .ref import ReferenceBackend


def has_cpp() -> bool:
    """Return True if the compiled ``_cpp`` extension is available on this CPU."""
    try:
        from .cpp import cpp_executor_supported

        return bool(cpp_executor_supported())
    except ImportError:
        return False


def sweep(*args, **kwargs):
    """Lazy wrapper around :func:`tvb.simulator.backend.cpp.notebook.sweep`."""
    if not has_cpp():
        raise RuntimeError(
            "backend.sweep requires the compiled C++ backend (tvb.simulator.backend.cpp._cpp)."
        )
    try:
        from .cpp.notebook import sweep as _cpp_sweep
    except ImportError as exc:
        raise RuntimeError(
            "backend.sweep requires the compiled C++ backend (tvb.simulator.backend.cpp._cpp)."
        ) from exc
    return _cpp_sweep(*args, **kwargs)


def available_sweep_params(obj, monitors=None, subnet_monitors=None):
    """Discover sweepable parameter paths for a Mosaic or classic simulator."""
    from tvb.simulator.simulator import Simulator as ClassicSimulator

    if not isinstance(obj, ClassicSimulator):
        from .mosaic_common import _is_mosaic_simulator

        target = obj.nets if _is_mosaic_simulator(obj) else obj
        return target.available_sweep_params(
            monitors=monitors, subnet_monitors=subnet_monitors
        )
    if not has_cpp():
        raise RuntimeError(
            "available_sweep_params on a classic Simulator requires the compiled C++ backend "
            "(tvb.simulator.backend.cpp._cpp)."
        )
    from tvb.simulator.fit import available_fit_params

    return available_fit_params(obj, monitors=monitors)


__all__ = [
    "BaseBackend",
    "GeneratedMatlabScript",
    "GeneratedScript",
    "MatlabParityReport",
    "MatlabRefBackend",
    "MonitorComparison",
    "NumpyRefBackend",
    "ParityReport",
    "PyRatesExport",
    "ReferenceBackend",
    "available_sweep_params",
    "compare_cpp",
    "emit",
    "emit_matlab",
    "emit_numpy",
    "has_cpp",
    "has_matlab",
    "has_octave",
    "has_pyrates",
    "run",
    "sweep",
    "to_pyrates",
    "write",
]
