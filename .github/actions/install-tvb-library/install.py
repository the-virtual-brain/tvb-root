#!/usr/bin/env python3
"""Helper for .github/actions/install-tvb-library composite action."""

from __future__ import annotations

import argparse
import glob
import importlib.util
import os
import shutil
import subprocess
import sys


def _run(cmd: list[str]) -> None:
    subprocess.check_call(cmd)


def _find_installed_cpp_dir() -> str:
    spec = importlib.util.find_spec("tvb")
    assert spec and spec.submodule_search_locations, "tvb package not found after install"
    candidates = [
        os.path.join(loc, "simulator", "backend", "cpp")
        for loc in spec.submodule_search_locations
        if os.path.isdir(os.path.join(loc, "simulator", "backend", "cpp"))
    ]
    assert candidates, f"tvb/simulator/backend/cpp not found in {list(spec.submodule_search_locations)}"
    return candidates[0]


def _copy_to_checkout(ext_path: str) -> None:
    co_dst = os.path.join("tvb_library", "tvb", "simulator", "backend", "cpp", os.path.basename(ext_path))
    if os.path.abspath(ext_path) != os.path.abspath(co_dst):
        shutil.copy2(ext_path, co_dst)
        print("Copied _cpp extension into checkout:", co_dst)


def cmd_meta() -> None:
    abi = (
        "cp312-abi3"
        if sys.version_info >= (3, 12)
        else f"cp{sys.version_info.major}{sys.version_info.minor}"
    )
    cache_dir = os.path.join(os.environ["RUNNER_TEMP"], "tvb-cpp-ext-cache")
    os.makedirs(cache_dir, exist_ok=True)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
        fh.write(f"abi={abi}\n")
        fh.write(f"cache-dir={cache_dir}\n")


def cmd_copy_ext_to_checkout() -> None:
    import tvb.simulator.backend.cpp._cpp as ext_mod

    _copy_to_checkout(ext_mod.__file__)


def cmd_install(cache_hit: bool, cache_dir: str, copy_to_checkout: bool, no_deps: bool) -> None:
    pip_extra = ["--no-deps"] if no_deps else []
    cached = sorted(glob.glob(os.path.join(cache_dir, "_cpp*"))) if cache_dir else []

    if cache_hit and cached:
        assert len(cached) == 1, f"Expected 1 cached _cpp binary, found {cached}"
        src = cached[0]
        print("Cache hit: installing live tvb_library Python files + restoring cached _cpp extension")
        _run([sys.executable, "-m", "pip", "install", "scikit-build-core>=0.10", "cmake>=3.24", "ninja"])
        _run([
            sys.executable, "-m", "pip", "install",
            *pip_extra,
            "--no-build-isolation",
            "-Ccmake.define.TVB_CPP_BUILD_EXTENSION=OFF",
            "-Ccmake.define.TVB_CPP_GENERATE_MODELS=OFF",
            "./tvb_library",
        ])
        dst_dir = _find_installed_cpp_dir()
        dst = os.path.join(dst_dir, os.path.basename(src))
        shutil.copy2(src, dst)
        print("Restored cached _cpp into site-packages:", dst)
        if copy_to_checkout:
            _copy_to_checkout(dst)
    else:
        print("Cache miss: compiling tvb_library _cpp extension")
        _run([
            sys.executable, "-m", "pip", "install",
            "scikit-build-core>=0.10", "nanobind>=2.0", "cmake>=3.24", "ninja", "numpy>=1.24",
        ])
        _run([sys.executable, "-m", "pip", "install", *pip_extra, "--no-build-isolation", "./tvb_library"])
        import tvb.simulator.backend.cpp._cpp as ext_mod

        os.makedirs(cache_dir, exist_ok=True)
        cached_path = os.path.join(cache_dir, os.path.basename(ext_mod.__file__))
        shutil.copy2(ext_mod.__file__, cached_path)
        print("Saved _cpp to cache:", cached_path)
        if copy_to_checkout:
            _copy_to_checkout(ext_mod.__file__)

    _run([
        sys.executable, "-c",
        "import tvb.simulator.backend.cpp._cpp as m; print('Verified _cpp:', m.__file__)",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("meta")
    sub.add_parser("copy-ext-to-checkout")
    inst = sub.add_parser("install")
    inst.add_argument("--cache-hit", default=os.environ.get("TVB_CPP_CACHE_HIT", "false"))
    inst.add_argument("--cache-dir", default=os.environ.get("TVB_CPP_CACHE_DIR", ""))
    inst.add_argument("--copy-to-checkout", default=os.environ.get("TVB_CPP_COPY_TO_CHECKOUT", "false"))
    inst.add_argument("--no-deps", default=os.environ.get("TVB_CPP_NO_DEPS", "true"))

    args = parser.parse_args()
    if args.command == "meta":
        cmd_meta()
    elif args.command == "copy-ext-to-checkout":
        cmd_copy_ext_to_checkout()
    elif args.command == "install":
        cmd_install(
            cache_hit=args.cache_hit.lower() == "true",
            cache_dir=args.cache_dir,
            copy_to_checkout=args.copy_to_checkout.lower() == "true",
            no_deps=args.no_deps.lower() == "true",
        )


if __name__ == "__main__":
    main()
