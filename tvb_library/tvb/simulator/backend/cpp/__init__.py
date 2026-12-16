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

"""C++ simulator backend for TVB.

Single-engine C++17 typed-IR executor (`IrRunner`, `SweepRunner`) with runtime
multi-ISA SIMD dispatch (SSE4.2 / AVX2 on x86_64, NEON on arm64) and build-time
generated model kernels.  Internal neural state evolves in float32 with float64
precision islands (HRF/Balloon-Windkessel/projection accumulators, RNG/OU);
classic `Simulator(backend='auto'|'cpp')` returns float64 outputs under
``classic_compat``.  The extension is built with **nanobind + scikit-build-core**
targeting CPython 3.11 (``cp311``) and >= 3.12 (``cp312`` stable ABI).

Notebook-facing helpers
-----------------------
* :mod:`.notebook` — convenience for multithreaded SIMD parameter sweeps
  (``sweep(network_set, nstep, coupling_scale=[...], **params)`` with tqdm
  progress, pandas :meth:`SweepResult.to_dataframe`, and feature tables).
* :mod:`.features` — data-feature computation over monitor time series
  (vendored subset of the VBI feature taxonomy, Apache-2.0).
"""

try:
    from . import _cpp  # noqa: F401
    from ._cpp import (  # noqa: F401
        OnlineFeatureAccum,
        active_isa,
        balloon_windkessel_nominal_params,
        compute_features,
        cpp_executor_supported,
        gdist,
        generic_model_table,
        ir,
    )
    from ._cpp.ir import (  # noqa: F401
        TvbGpuAvailableWarning,
        available_sweep_devices,
        encode_crn_seed,
        has_hardware_gpu_device,
        has_metal_device,
        has_vulkan_device,
    )
    has_webgpu_device = getattr(ir, "has_webgpu_device", None)
    if has_webgpu_device is None:
        def has_webgpu_device() -> bool:
            """Return True if a browser WebGPU compute device is available."""
            from . import webgpu_runner
            return bool(webgpu_runner.probe_devices())
    _HAS_EXTENSION = True
except ImportError:
    _HAS_EXTENSION = False

    class TvbGpuAvailableWarning(UserWarning):
        """Warning raised when running CPU sweeps while a hardware GPU is available."""


def __getattr__(name: str):
    if name in ("CompiledCppSim", "CppBackend", "SweepResult"):
        if _HAS_EXTENSION:
            from .backend import CompiledCppSim, CppBackend, SweepResult

            globals().update(
                CompiledCppSim=CompiledCppSim,
                CppBackend=CppBackend,
                SweepResult=SweepResult,
            )
            return globals()[name]
        if name == "SweepResult":
            try:
                from tvb.simulator.backend.mosaic_common import SweepResult
            except ImportError:
                SweepResult = None
            globals()["SweepResult"] = SweepResult
            return SweepResult
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name == "eval_model_dfun":
        if _HAS_EXTENSION:
            from .ir_adapters import eval_model_dfun

            globals()["eval_model_dfun"] = eval_model_dfun
            return eval_model_dfun
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "SweepResult",
    "TvbGpuAvailableWarning",
    "features",
] + (
    [
        "CppBackend",
        "CompiledCppSim",
        "OnlineFeatureAccum",
        "active_isa",
        "available_sweep_devices",
        "balloon_windkessel_nominal_params",
        "compute_features",
        "cpp_executor_supported",
        "encode_crn_seed",
        "eval_model_dfun",
        "gdist",
        "generic_model_table",
        "has_hardware_gpu_device",
        "has_metal_device",
        "has_vulkan_device",
        "has_webgpu_device",
        "ir",
        "notebook",
    ]
    if _HAS_EXTENSION
    else []
)
