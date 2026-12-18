#!/usr/bin/env python3
"""Verify specified packages are NOT importable in the current Python environment."""

from __future__ import annotations

import argparse
import importlib
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", nargs="*", default=["numba", "scipy", "six"])
    args = parser.parse_args(argv)

    for forbidden in args.packages:
        try:
            importlib.import_module(forbidden)
        except ModuleNotFoundError:
            pass
        else:
            raise AssertionError(f"{forbidden} must NOT be installed in clean build-venv")
    print(f"Verified {', '.join(args.packages)} are absent from clean environment")
    return 0


if __name__ == "__main__":
    sys.exit(main())
