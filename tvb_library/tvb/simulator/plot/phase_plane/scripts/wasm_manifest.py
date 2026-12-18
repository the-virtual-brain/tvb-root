#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
# details.
# You should have received a copy of the GNU General Public License along with
# this program.  If not, see <http://www.gnu.org/licenses/>.
"""Deterministic provenance manifest generator and verifier for tvb_dyn_core WASM."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

SCHEMA_VERSION = 1
ARTIFACT_NAMES = ("tvb_dyn_core.wasm", "tvb_dyn_core.mjs")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _gzip_size(data: bytes) -> int:
    return len(gzip.compress(data, compresslevel=9, mtime=0))


def collect_input_files(tvb_library_root: Path) -> list[Path]:
    """Return deterministically sorted list of all source inputs affecting the WASM build."""
    cpp_dir = tvb_library_root / "tvb" / "simulator" / "backend" / "cpp"
    cpp_engine_dir = tvb_library_root / "cpp"
    models_dir = tvb_library_root / "tvb" / "simulator" / "models"
    auto2000_dir = cpp_engine_dir / "third_party" / "auto2000"
    scripts_dir = (
        tvb_library_root / "tvb" / "simulator" / "plot" / "phase_plane" / "scripts"
    )

    explicit_files = [
        cpp_dir / "dfungen.py",
        cpp_engine_dir / "include" / "tvb" / "core" / "tvb_abi.hpp",
        cpp_engine_dir / "include" / "tvb" / "core" / "tvb_enums.hpp",
        cpp_engine_dir / "include" / "tvb" / "core" / "tvb_dual.hpp",
        cpp_engine_dir / "include" / "tvb" / "models" / "tvb_dfuns.hpp",
        cpp_engine_dir / "include" / "tvb" / "models" / "tvb_handwritten_dfuns.inc",
        cpp_engine_dir / "include" / "tvb" / "models" / "tvb_neural_ode_desc.hpp",
        cpp_engine_dir / "include" / "tvb" / "models" / "tvb_neural_ode_kernel.inc",
        cpp_engine_dir / "include" / "tvb" / "models" / "tvb_model_registry.hpp",
        cpp_engine_dir / "include" / "tvb" / "models" / "tvb_model_node_ad.hpp",
        cpp_engine_dir / "include" / "tvb" / "models" / "expr_vm.hpp",
        cpp_engine_dir / "models" / "catalog" / "stock_models.json",
        cpp_engine_dir / "include" / "tvb" / "bifurcation" / "tvb_bifurcation.hpp",
        cpp_engine_dir / "include" / "tvb" / "bifurcation" / "phase_plane_engine.hpp",
        cpp_engine_dir / "src" / "expr_vm.cpp",
        cpp_engine_dir / "src" / "phase_plane_engine.cpp",
        cpp_engine_dir / "src" / "tvb_dyn_wasm_bridge.cpp",
        scripts_dir / "build_dyn_wasm.sh",
    ]

    files: list[Path] = []
    for p in explicit_files:
        if not p.is_file():
            raise FileNotFoundError(f"Required WASM build input missing: {p}")
        files.append(p)

    model_pys = sorted(
        p for p in models_dir.glob("*.py") if p.is_file()
    )
    if not model_pys:
        raise FileNotFoundError(f"No model .py files found in {models_dir}")
    files.extend(model_pys)

    if not auto2000_dir.is_dir():
        raise FileNotFoundError(f"Vendored AUTO2000 directory missing: {auto2000_dir}")
    auto_files = sorted(
        p
        for p in auto2000_dir.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
    if not auto_files:
        raise FileNotFoundError(f"No files found under {auto2000_dir}")
    files.extend(auto_files)

    # Deduplicate and sort canonically by POSIX relative path
    unique = {p.resolve(): p for p in files}
    return sorted(
        unique.values(),
        key=lambda p: p.resolve().relative_to(tvb_library_root.resolve()).as_posix(),
    )


def compute_inputs_sha256(tvb_library_root: Path) -> str:
    root = tvb_library_root.resolve()
    h = hashlib.sha256()
    for p in collect_input_files(root):
        rel = p.resolve().relative_to(root).as_posix()
        data = p.read_bytes()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(hashlib.sha256(data).hexdigest().encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def generate_manifest(
    tvb_library_root: Path,
    static_dir: Path,
    emcc_version: str,
) -> dict:
    inputs_sha = compute_inputs_sha256(tvb_library_root)
    artifacts_sha256: dict[str, str] = {}
    artifacts_sizes: dict[str, dict[str, int]] = {}

    for name in ARTIFACT_NAMES:
        artifact = static_dir / name
        if not artifact.is_file():
            raise FileNotFoundError(f"Expected built artifact missing: {artifact}")
        raw = artifact.read_bytes()
        artifacts_sha256[name] = _sha256_bytes(raw)
        artifacts_sizes[name] = {
            "raw_bytes": len(raw),
            "gzip_bytes": _gzip_size(raw),
        }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "emcc_version": emcc_version.strip(),
        "inputs_sha256": inputs_sha,
        "artifacts_sha256": artifacts_sha256,
        "artifacts_sizes": artifacts_sizes,
    }
    manifest_path = static_dir / "wasm_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def check_manifest(tvb_library_root: Path, static_dir: Path) -> int:
    manifest_path = static_dir / "wasm_manifest.json"
    if not manifest_path.is_file():
        print(f"ERROR: missing manifest: {manifest_path}", file=sys.stderr)
        return 1

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR: invalid JSON in {manifest_path}: {exc}", file=sys.stderr)
        return 1

    if manifest.get("schema_version") != SCHEMA_VERSION:
        print(
            f"ERROR: unsupported schema_version={manifest.get('schema_version')} "
            f"(expected {SCHEMA_VERSION})",
            file=sys.stderr,
        )
        return 1

    expected_inputs = manifest.get("inputs_sha256")
    actual_inputs = compute_inputs_sha256(tvb_library_root)
    if expected_inputs != actual_inputs:
        print(
            "ERROR: inputs_sha256 mismatch (WASM artifacts are stale; rebuild with "
            "build_dyn_wasm.sh):\n"
            f"  manifest: {expected_inputs}\n"
            f"  current:  {actual_inputs}",
            file=sys.stderr,
        )
        return 1

    artifacts_sha = manifest.get("artifacts_sha256")
    if not isinstance(artifacts_sha, dict):
        print("ERROR: manifest missing artifacts_sha256 object", file=sys.stderr)
        return 1

    artifacts_sizes = manifest.get("artifacts_sizes")
    if not isinstance(artifacts_sizes, dict):
        print("ERROR: manifest missing artifacts_sizes object", file=sys.stderr)
        return 1

    size_summaries: list[str] = []
    for name in ARTIFACT_NAMES:
        artifact = static_dir / name
        if not artifact.is_file():
            print(f"ERROR: missing artifact: {artifact}", file=sys.stderr)
            return 1
        raw = artifact.read_bytes()
        actual_sha = _sha256_bytes(raw)
        if artifacts_sha.get(name) != actual_sha:
            print(
                f"ERROR: artifacts_sha256 mismatch for {name}:\n"
                f"  manifest: {artifacts_sha.get(name)}\n"
                f"  current:  {actual_sha}",
                file=sys.stderr,
            )
            return 1
        size_entry = artifacts_sizes.get(name)
        if (
            not isinstance(size_entry, dict)
            or "raw_bytes" not in size_entry
            or "gzip_bytes" not in size_entry
        ):
            print(
                f"ERROR: manifest missing raw_bytes/gzip_bytes in artifacts_sizes[{name!r}]",
                file=sys.stderr,
            )
            return 1
        if size_entry.get("raw_bytes") != len(raw):
            print(
                f"ERROR: raw_bytes mismatch for {name}: "
                f"manifest={size_entry.get('raw_bytes')} actual={len(raw)}",
                file=sys.stderr,
            )
            return 1
        size_summaries.append(
            f"{name}={size_entry['raw_bytes']}B ({size_entry['gzip_bytes']}B gz)"
        )

    print(
        f"OK: wasm_manifest.json verified "
        f"(inputs={actual_inputs[:12]}..., " + ", ".join(size_summaries) + ")"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify wasm_manifest.json for tvb_dyn_core WASM."
    )
    parser.add_argument(
        "--tvb-library",
        type=Path,
        required=True,
        help="Path to tvb_library root directory.",
    )
    parser.add_argument(
        "--static-dir",
        type=Path,
        required=True,
        help="Path to phase_plane/static directory.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--generate",
        action="store_true",
        help="Generate wasm_manifest.json from current inputs and built artifacts.",
    )
    group.add_argument(
        "--check",
        action="store_true",
        help="Verify wasm_manifest.json against current inputs and artifacts.",
    )
    parser.add_argument(
        "--emcc-version",
        default="",
        help="Emscripten version string (used with --generate).",
    )
    args = parser.parse_args(argv)

    if args.check:
        return check_manifest(args.tvb_library, args.static_dir)

    manifest = generate_manifest(args.tvb_library, args.static_dir, args.emcc_version)
    for name in ARTIFACT_NAMES:
        sz = manifest["artifacts_sizes"][name]
        print(
            f"  {name}: {sz['raw_bytes']} bytes raw, {sz['gzip_bytes']} bytes gzip "
            f"(sha256={manifest['artifacts_sha256'][name][:12]}...)"
        )
    print(f"Wrote {args.static_dir / 'wasm_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
