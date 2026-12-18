#!/usr/bin/env python3
"""Verify portable x86_64 multi-ISA object symbol hygiene via nm."""

from __future__ import annotations

import argparse
import glob
import subprocess
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", default="build_isa_hygiene")
    args = parser.parse_args(argv)

    for isa in ("sse42", "avx2"):
        pattern = f"{args.build_dir}/**/tvb_isa_{isa}.cpp.o"
        objs = glob.glob(pattern, recursive=True)
        assert objs, f"Missing object file for tvb_isa_{isa}.cpp"
        out = subprocess.check_output(
            ["nm", "--defined-only", "--extern-only", objs[0]],
            text=True,
        )
        syms = [line.split()[-1] for line in out.splitlines() if line.strip()]
        bad = [s for s in syms if not s.endswith(f"_{isa}")]
        assert not bad, f"Unexpected external/weak symbols in tvb_isa_{isa}.cpp.o: {bad}"
        print(f"Symbol hygiene OK for tvb_isa_{isa}.cpp.o ({len(syms)} symbols)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
