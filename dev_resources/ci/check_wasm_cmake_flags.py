#!/usr/bin/env python3
"""Verify Emscripten _cpp CMake flags use -sSIDE_MODULE=2 / -fPIC / -msimd128."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmake-file", default="tvb_library/CMakeLists.txt")
    args = parser.parse_args(argv)

    cmake_text = Path(args.cmake_file).read_text(encoding="utf-8")
    assert "-sMODULARIZE=1" not in cmake_text, (
        "CMakeLists.txt must not pass -sMODULARIZE=1 with -sSIDE_MODULE=2"
    )
    assert "-sALLOW_MEMORY_GROWTH=1" not in cmake_text, (
        "CMakeLists.txt must not pass dead -sALLOW_MEMORY_GROWTH=1 on a side module"
    )
    assert "-sSIDE_MODULE=2" in cmake_text, (
        "CMakeLists.txt missing -sSIDE_MODULE=2 for Emscripten _cpp"
    )
    assert "-fPIC" in cmake_text, (
        "CMakeLists.txt missing -fPIC for Emscripten _cpp"
    )
    assert "-msimd128" in cmake_text, (
        "CMakeLists.txt missing -msimd128 for Emscripten builds"
    )
    print("Verified Emscripten _cpp CMake flags (-sSIDE_MODULE=2, -fPIC, -msimd128)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
