#!/usr/bin/env python3
"""SDist verification, unpacking, and pre-generated wheel helpers for CI."""

from __future__ import annotations

import argparse
import glob
import importlib
import importlib.util
import json
import os
import shutil
import tarfile
import zipfile

EXPECTED_GENERATED = (
    "models_gen.cpp",
    "models_kernels_gen.hpp",
    "models_meta_gen.cpp",
    "models_gen.json",
    "models_manifest.json",
)

FORBIDDEN_DOCS = (
    "tvb/simulator/backend/cpp/ARCHITECTURE_SPEC.md",
    "tvb/simulator/backend/cpp/arch-review.md",
    "tvb/simulator/backend/cpp/M0_BASELINES.md",
    "tvb/simulator/backend/cpp/M1_MODEL_INVENTORY.md",
    "tvb/simulator/backend/cpp/M6_CHARACTERIZATION.md",
    "tvb/simulator/backend/cpp/parity_audit.md",
)


def cmd_verify(dist_dir: str) -> None:
    sdists = glob.glob(os.path.join(dist_dir, "*.tar.gz"))
    assert len(sdists) == 1, sdists
    expected = {f"generated/{name}" for name in EXPECTED_GENERATED}
    found: dict[str, int] = {}
    leaked: list[str] = []
    meta_bytes = None
    with tarfile.open(sdists[0], "r:gz") as tf:
        for member in tf.getmembers():
            for rel in expected:
                if member.name.endswith("/" + rel):
                    found[rel] = member.size
                    if rel == "generated/models_gen.json":
                        meta_bytes = tf.extractfile(member).read()
            for bad in FORBIDDEN_DOCS:
                if member.name.endswith("/" + bad):
                    leaked.append(member.name)
    missing = sorted(expected - set(found))
    assert not missing, f"SDist missing generated files: {missing}"
    assert not leaked, f"SDist leaked excluded internal docs: {leaked}"
    for rel, sz in sorted(found.items()):
        assert sz > 0, f"SDist generated file is empty: {rel}"
    assert meta_bytes is not None
    meta = json.loads(meta_bytes.decode("utf-8"))
    assert len(meta) == 27 and "MontbrioPazoRoxin" in meta, len(meta)
    print("SDist bundles all 5 generated files (27 models) and excludes internal docs:", found)


def cmd_unpack(sdist_dir: str, dest: str) -> None:
    sdists = glob.glob(os.path.join(sdist_dir, "tvb_library-*.tar.gz"))
    assert sdists, f"No sdist found in {sdist_dir}"
    stage = os.path.join(os.environ["RUNNER_TEMP"], "sdist_extract")
    pkg_dir = os.path.abspath(dest)
    shutil.rmtree(stage, ignore_errors=True)
    shutil.rmtree(pkg_dir, ignore_errors=True)
    os.makedirs(stage, exist_ok=True)
    with tarfile.open(sdists[0], "r:gz") as tf:
        tf.extractall(stage)
    entries = [
        os.path.join(stage, d)
        for d in os.listdir(stage)
        if os.path.isdir(os.path.join(stage, d))
    ]
    assert len(entries) == 1, entries
    shutil.move(entries[0], pkg_dir)

    gen_dir = os.path.join(pkg_dir, "generated")
    for fname in EXPECTED_GENERATED:
        fpath = os.path.join(gen_dir, fname)
        assert os.path.isfile(fpath) and os.path.getsize(fpath) > 0, f"Missing/empty {fpath}"
    print("Unpacked verified sdist into", pkg_dir, "with generated/:", list(EXPECTED_GENERATED))


def cmd_extract_generated(sdist_dir: str, out_dir: str) -> None:
    sdists = glob.glob(os.path.join(sdist_dir, "tvb_library-*.tar.gz"))
    assert sdists, f"No sdist found in {sdist_dir}"
    os.makedirs(out_dir, exist_ok=True)
    expected = set(EXPECTED_GENERATED)
    extracted: set[str] = set()
    with tarfile.open(sdists[0], "r:gz") as tf:
        for member in tf.getmembers():
            parts = member.name.split("/")
            if len(parts) >= 3 and parts[-2] == "generated" and parts[-1] in expected:
                data = tf.extractfile(member).read()
                assert data, f"Empty generated file in sdist: {member.name}"
                with open(os.path.join(out_dir, parts[-1]), "wb") as fh:
                    fh.write(data)
                extracted.add(parts[-1])
    assert extracted == expected, f"Missing generated files in sdist: {expected - extracted}"
    print("Extracted bundled generated/ from sdist:", sorted(extracted))


def cmd_check_clean_build_env() -> None:
    for forbidden in ("numba", "scipy", "six"):
        try:
            importlib.import_module(forbidden)
        except ModuleNotFoundError:
            pass
        else:
            raise AssertionError(f"{forbidden} must NOT be installed in clean build-venv")
    print("Verified numba, scipy, six are absent from build-venv")


def cmd_verify_pregen_wheel(wheel_dir: str) -> None:
    import numpy as np

    wheels = glob.glob(os.path.join(wheel_dir, "tvb_library-*.whl"))
    assert wheels, f"No wheel found in {wheel_dir}"
    unpacked_dir = os.path.join(os.path.dirname(os.path.abspath(wheel_dir)), "unpacked")
    os.makedirs(unpacked_dir, exist_ok=True)
    with zipfile.ZipFile(wheels[0]) as zf:
        so_members = [n for n in zf.namelist() if n.endswith(".so")]
        assert so_members, "No .so found in pregen wheel"
        so_path = zf.extract(so_members[0], unpacked_dir)

    spec = importlib.util.spec_from_file_location("_cpp", so_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    table = mod.generic_model_table()
    assert len(table) == 27, f"Expected 27 built-in generated models, got {len(table)}"
    info = mod.ir.find_model_by_name("MontbrioPazoRoxin")
    assert info is not None and int(info.id) >= 100, info

    sn = mod.ir.SubnetSpec()
    sn.name = "mpr"
    sn.model_name = "MontbrioPazoRoxin"
    sn.n_nodes = 2
    sn.n_modes = 1
    sn.dt = 0.01
    sn.integrator = mod.ir.IntegratorKind.Heun
    sn.params = np.tile(np.array([1.0, 1.0, -5.0, 15.0, 0.0, 0.5, 0.5], dtype=np.float32), 2)

    net = mod.ir.NetworkSpec()
    net.subnets = [sn]
    net.projections = []
    net.coupling_schedule = mod.ir.CouplingStageMode.OncePerStep
    net.profile = mod.ir.ScientificProfile.ClassicCompat
    compiled = mod.ir.compile_network(net)

    ms = mod.ir.MonitorSpec()
    ms.kind = mod.ir.MonitorKind.Raw
    ms.scope = mod.ir.MonitorScope.Local
    ms.subnet_idx = 0
    ms.sample_mode = mod.ir.SampleMode.Point
    ms.mode_reduction = mod.ir.ModeReduction.Preserve
    plan = mod.ir.plan_monitors(compiled, [ms])

    runner = mod.ir.IrRunner(compiled, plan)
    x0 = np.array([[[0.25], [0.4]], [[-0.8], [-0.4]]], dtype=np.float32)
    runner.set_initial_state(0, x0)
    (t_arr, y_arr), = runner.run(20)
    assert y_arr.shape == (20, 2, 2, 1), y_arr.shape
    assert np.all(np.isfinite(y_arr)) and np.any(y_arr != 0.0)
    print("Standalone sdist pregen _cpp IrRunner OK (no numba/scipy/six):", y_arr.shape)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify")
    p_verify.add_argument("--dist-dir", default="tvb_library/dist")

    p_unpack = sub.add_parser("unpack")
    p_unpack.add_argument("--sdist-dir", required=True)
    p_unpack.add_argument("--dest", default="_sdist_pkg")

    p_extract = sub.add_parser("extract-generated")
    p_extract.add_argument("--sdist-dir", required=True)
    p_extract.add_argument("--out-dir", default="tvb_library/generated")

    sub.add_parser("check-clean-build-env")

    p_pregen = sub.add_parser("verify-pregen-wheel")
    p_pregen.add_argument("--wheel-dir", default="pregen-wheels")

    args = parser.parse_args()
    if args.command == "verify":
        cmd_verify(args.dist_dir)
    elif args.command == "unpack":
        cmd_unpack(args.sdist_dir, args.dest)
    elif args.command == "extract-generated":
        cmd_extract_generated(args.sdist_dir, args.out_dir)
    elif args.command == "check-clean-build-env":
        cmd_check_clean_build_env()
    elif args.command == "verify-pregen-wheel":
        cmd_verify_pregen_wheel(args.wheel_dir)


if __name__ == "__main__":
    main()
