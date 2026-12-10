# -*- coding: utf-8 -*-
"""Optional C++ extension bridge for pure-Python / Python < 3.11 import safety."""

from __future__ import annotations

from typing import Any

try:
    from tvb.simulator.backend.cpp import _cpp as _RAW_CPP
except ImportError:
    _RAW_CPP = None

HAS_CPP: bool = _RAW_CPP is not None


class _MissingCppSubmodule:
    """Deferred error proxy for ``_cpp.<submodule>`` when extension is absent."""

    def __init__(self, subpath: str) -> None:
        self._subpath = subpath

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(
            f"tvb.simulator.fit requires the compiled C++ backend "
            f"(tvb.simulator.backend.cpp._cpp; accessed '{self._subpath}.{name}'), "
            f"which is not available in this Python environment "
            f"(requires Python >= 3.11 with the C++ extension built)."
        )


class _MissingCppModule:
    """Deferred error proxy for ``_cpp`` when the C++ extension is absent."""

    def __getattr__(self, name: str) -> Any:
        if name in ("ir", "fit", "optim"):
            return _MissingCppSubmodule(f"_cpp.{name}")
        raise RuntimeError(
            f"tvb.simulator.fit requires the compiled C++ backend "
            f"(tvb.simulator.backend.cpp._cpp; accessed '_cpp.{name}'), "
            f"which is not available in this Python environment "
            f"(requires Python >= 3.11 with the C++ extension built)."
        )


_cpp: Any = _RAW_CPP if _RAW_CPP is not None else _MissingCppModule()
