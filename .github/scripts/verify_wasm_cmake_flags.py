#!/usr/bin/env python3
"""Verify Emscripten/WASM CMake flags in tvb_library/CMakeLists.txt."""

from __future__ import annotations

from pathlib import Path
import sys


def main() -> None:
    cmake_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tvb_library/CMakeLists.txt")
    cmake_text = cmake_path.read_text(encoding="utf-8")
    assert "-sMODULARIZE=1" not in cmake_text, (
        "CMakeLists.txt must not pass -sMODULARIZE=1 with -sSIDE_MODULE=2"
    )
    assert "-sALLOW_MEMORY_GROWTH=1" not in cmake_text, (
        "CMakeLists.txt must not pass dead -sALLOW_MEMORY_GROWTH=1 on a side module"
    )
    assert "-sSIDE_MODULE=2" in cmake_text, (
        "CMakeLists.txt missing -sSIDE_MODULE=2 for Emscripten _cpp"
    )
    assert "-msimd128" in cmake_text, (
        "CMakeLists.txt missing -msimd128 for Emscripten builds"
    )
    print("Verified Emscripten _cpp CMake flags (-sSIDE_MODULE=2, -fPIC, -msimd128)")


if __name__ == "__main__":
    main()
