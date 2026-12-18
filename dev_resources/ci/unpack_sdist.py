#!/usr/bin/env python3
"""Unpack verified sdist with pre-generated dfuns into _sdist_pkg for wheel builds."""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import tarfile

EXPECTED_GENERATED = [
    "models_gen.cpp",
    "models_kernels_gen.hpp",
    "models_meta_gen.cpp",
    "models_gen.json",
    "models_manifest.json",
]


def main(argv: list[str] | None = None) -> int:
    runner_temp = os.environ.get("RUNNER_TEMP", ".")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdist-dir", default=os.path.join(runner_temp, "sdist"))
    parser.add_argument("--stage-dir", default=os.path.join(runner_temp, "sdist_extract"))
    parser.add_argument("--out-dir", default="_sdist_pkg")
    args = parser.parse_args(argv)

    sdists = glob.glob(os.path.join(args.sdist_dir, "tvb_library-*.tar.gz"))
    assert sdists, f"No sdist found under {args.sdist_dir}"
    sdist = sdists[0]
    pkg_dir = os.path.abspath(args.out_dir)

    shutil.rmtree(args.stage_dir, ignore_errors=True)
    shutil.rmtree(pkg_dir, ignore_errors=True)
    os.makedirs(args.stage_dir, exist_ok=True)

    extract_kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
    with tarfile.open(sdist, "r:gz") as tf:
        tf.extractall(args.stage_dir, **extract_kwargs)

    entries = [
        os.path.join(args.stage_dir, d)
        for d in os.listdir(args.stage_dir)
        if os.path.isdir(os.path.join(args.stage_dir, d))
    ]
    assert len(entries) == 1, entries
    shutil.move(entries[0], pkg_dir)

    gen_dir = os.path.join(pkg_dir, "generated")
    for fname in EXPECTED_GENERATED:
        fpath = os.path.join(gen_dir, fname)
        assert os.path.isfile(fpath) and os.path.getsize(fpath) > 0, f"Missing/empty {fpath}"
    print("Unpacked verified sdist into", pkg_dir, "with generated/:", EXPECTED_GENERATED)
    return 0


if __name__ == "__main__":
    sys.exit(main())
