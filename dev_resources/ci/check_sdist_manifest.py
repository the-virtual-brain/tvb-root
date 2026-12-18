#!/usr/bin/env python3
"""Verify sdist bundles all 5 generated/models_* files and excludes internal working docs."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import tarfile

EXPECTED_FILES = {
    "generated/models_gen.cpp",
    "generated/models_kernels_gen.hpp",
    "generated/models_meta_gen.cpp",
    "generated/models_gen.json",
    "generated/models_manifest.json",
}

FORBIDDEN_DOCS = {
    "tvb/simulator/backend/cpp/ARCHITECTURE_SPEC.md",
    "tvb/simulator/backend/cpp/arch-review.md",
    "tvb/simulator/backend/cpp/M0_BASELINES.md",
    "tvb/simulator/backend/cpp/M1_MODEL_INVENTORY.md",
    "tvb/simulator/backend/cpp/M6_CHARACTERIZATION.md",
    "tvb/simulator/backend/cpp/parity_audit.md",
    "tvb/simulator/backend/cpp/AUTODIFF_FIT_SPEC.md",
    "mosaic/classic_cpp_trajectories_notes.md",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", default=os.path.join("tvb_library", "dist"))
    args = parser.parse_args(argv)

    sdists = glob.glob(os.path.join(args.dist_dir, "*.tar.gz"))
    assert len(sdists) == 1, sdists

    found: dict[str, int] = {}
    leaked: list[str] = []
    meta_bytes: bytes | None = None
    cpp_src_cpp: list[str] = []
    cpp_docs: list[str] = []

    with tarfile.open(sdists[0], "r:gz") as tf:
        for member in tf.getmembers():
            for rel in EXPECTED_FILES:
                if member.name.endswith("/" + rel):
                    found[rel] = member.size
                    if rel == "generated/models_gen.json":
                        fobj = tf.extractfile(member)
                        assert fobj is not None
                        meta_bytes = fobj.read()
            if member.isfile():
                if "/cpp/src/" in member.name and member.name.endswith(".cpp"):
                    cpp_src_cpp.append(member.name)
                if "/cpp/docs/" in member.name:
                    cpp_docs.append(member.name)
            for bad in FORBIDDEN_DOCS:
                if member.name.endswith("/" + bad):
                    leaked.append(member.name)

    missing = sorted(EXPECTED_FILES - set(found))
    assert not missing, f"SDist missing generated files: {missing}"
    assert not leaked, f"SDist leaked excluded internal docs: {leaked}"
    assert cpp_src_cpp, "SDist missing cpp/src/*.cpp sources"
    assert cpp_docs, "SDist missing cpp/docs/** documentation files"
    for rel, sz in sorted(found.items()):
        assert sz > 0, f"SDist generated file is empty: {rel}"

    assert meta_bytes is not None
    meta = json.loads(meta_bytes.decode("utf-8"))
    assert len(meta) == 27 and "MontbrioPazoRoxin" in meta, len(meta)
    print("SDist bundles all 5 generated files (27 models) and excludes internal docs:", found)
    return 0


if __name__ == "__main__":
    sys.exit(main())
