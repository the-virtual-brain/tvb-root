#!/usr/bin/env python3
"""Extract pre-generated dfun sources from an sdist archive into tvb_library/generated."""

from __future__ import annotations

import argparse
import glob
import os
import sys
import tarfile

EXPECTED_FILES = {
    "models_gen.cpp",
    "models_kernels_gen.hpp",
    "models_meta_gen.cpp",
    "models_gen.json",
    "models_manifest.json",
}


def main(argv: list[str] | None = None) -> int:
    default_sdist_dir = os.path.join(os.environ.get("RUNNER_TEMP", "."), "sdist")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdist-dir", default=default_sdist_dir)
    parser.add_argument("--out-dir", default=os.path.join("tvb_library", "generated"))
    args = parser.parse_args(argv)

    sdists = glob.glob(os.path.join(args.sdist_dir, "tvb_library-*.tar.gz"))
    assert sdists, f"No sdist found under {args.sdist_dir}"
    sdist = sdists[0]
    os.makedirs(args.out_dir, exist_ok=True)

    extracted = set()
    with tarfile.open(sdist, "r:gz") as tf:
        for member in tf.getmembers():
            parts = member.name.split("/")
            if len(parts) >= 3 and parts[-2] == "generated" and parts[-1] in EXPECTED_FILES:
                fobj = tf.extractfile(member)
                assert fobj is not None, f"Could not read {member.name}"
                data = fobj.read()
                assert data, f"Empty generated file in sdist: {member.name}"
                with open(os.path.join(args.out_dir, parts[-1]), "wb") as fh:
                    fh.write(data)
                extracted.add(parts[-1])

    assert extracted == EXPECTED_FILES, f"Missing generated files in sdist: {EXPECTED_FILES - extracted}"
    print("Extracted bundled generated/ from sdist:", sorted(extracted))
    return 0


if __name__ == "__main__":
    sys.exit(main())
