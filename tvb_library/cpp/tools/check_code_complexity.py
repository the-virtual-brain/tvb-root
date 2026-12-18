#!/usr/bin/env python3
"""Run rust-code-analysis-cli (or read existing JSON) and summarize complexity."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

RCA_RELEASE_URL = (
    "https://github.com/mozilla/rust-code-analysis/releases/download/"
    "v0.0.25/rust-code-analysis-linux-cli-x86_64.tar.gz"
)

_ANON_CPP_SIG_RE = re.compile(r"([A-Za-z_~]\w*(?:::[A-Za-z_~]\w*)+)\s*\(")
_ANONYMOUS_FUNC = "<anonymous>"


def _metric_sum(node: dict[str, Any], key: str) -> float:
    metrics = (node.get("metrics") or {}).get(key, {})
    if isinstance(metrics, dict):
        return float(metrics.get("sum", metrics.get("max", 0.0)))
    return float(metrics or 0.0)


def _resolve_anon_cpp_name(file_name: str, start_line: int) -> str:
    try:
        lines = Path(file_name).read_text(encoding="utf-8", errors="replace").splitlines()
        sig = " ".join(
            lines[i].strip()
            for i in range(max(0, start_line - 1), min(len(lines), start_line + 3))
        )
        match = _ANON_CPP_SIG_RE.search(sig)
        if match:
            return match.group(1)
    except OSError:
        pass
    return _ANONYMOUS_FUNC


def _resolve_func_name(
    node: dict[str, Any],
    file_name: str,
    is_python: bool,
    parent_class: str | None,
) -> str:
    name = node.get("name") or ""
    line_no = int(node.get("start_line", 0) or 0)
    if not name and not is_python and line_no > 0:
        name = _resolve_anon_cpp_name(file_name, line_no)
    if not name:
        return _ANONYMOUS_FUNC
    if not is_python and parent_class and "::" not in name and name != _ANONYMOUS_FUNC:
        return f"{parent_class}::{name}"
    return name


def walk_spaces(
    node: dict[str, Any],
    file_name: str,
    is_python: bool,
    max_cpp: int,
    max_py: int,
    findings: list[dict[str, Any]],
    parent_class: str | None = None,
) -> float:
    """Recursively collect exclusive own_cog and own_cyc for functions/methods."""
    kind = node.get("kind", "")
    children = node.get("spaces") or []
    own_cog = 0.0

    if kind in ("function", "method"):
        cog_sum = _metric_sum(node, "cognitive")
        child_cog_sum = sum(_metric_sum(ch, "cognitive") for ch in children)
        own_cog = max(0.0, cog_sum - child_cog_sum)

        cyc_sum = _metric_sum(node, "cyclomatic")
        child_cyc_sum = sum(_metric_sum(ch, "cyclomatic") for ch in children)
        own_cyc = max(1.0, cyc_sum - child_cyc_sum)

        func_name = _resolve_func_name(node, file_name, is_python, parent_class)
        line_no = int(node.get("start_line", 0) or 0)
        findings.append({
            "file": file_name,
            "func": func_name,
            "line": line_no,
            "lang": "Python" if is_python else "C++",
            "threshold": max_py if is_python else max_cpp,
            "cognitive": own_cog,
            "cognitive_sum": cog_sum,
            "cyclomatic": own_cyc,
        })

    next_class = parent_class
    if kind in ("class", "struct") and node.get("name"):
        next_class = f"{parent_class}::{node['name']}" if parent_class else str(node["name"])

    acc_func_cog = own_cog
    for child in children:
        acc_func_cog += walk_spaces(
            child, file_name, is_python, max_cpp, max_py, findings, next_class
        )
    return acc_func_cog


def _rca_exe_name() -> str:
    return "rust-code-analysis-cli.exe" if sys.platform == "win32" else "rust-code-analysis-cli"


def _find_cached_rca_bin(cache_dir: Path) -> Path | None:
    if not cache_dir.is_dir():
        return None
    exe_name = _rca_exe_name()
    for candidate in cache_dir.rglob(exe_name):
        if candidate.is_file():
            candidate.chmod(candidate.stat().st_mode | 0o111)
            return candidate
    return None


def _download_rca_cli(cache_dir: Path) -> Path | None:
    if sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        print(
            f"::notice::--download only supports Linux x86_64 "
            f"(current: {sys.platform}/{platform.machine()}); skipping."
        )
        return None
    cached = _find_cached_rca_bin(cache_dir)
    if cached is not None:
        return cached
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / "rca.tar.gz"
    try:
        urllib.request.urlretrieve(RCA_RELEASE_URL, archive)
    except Exception as exc:
        print(f"::notice::Could not download rust-code-analysis-cli ({exc}); skipping.")
        return None
    extract_kwargs: dict[str, Any] = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
    try:
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(cache_dir, **extract_kwargs)
    except Exception as exc:
        print(f"::notice::Could not extract rust-code-analysis-cli ({exc}); skipping.")
        return None

    found = _find_cached_rca_bin(cache_dir)
    if found is not None:
        return found
    print("::notice::rust-code-analysis-cli binary not found in archive; skipping.")
    return None


def _resolve_rca_bin(
    rca_bin_arg: str | None, allow_download: bool, cache_dir: Path
) -> Path | None:
    if rca_bin_arg:
        path = Path(rca_bin_arg).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"rust-code-analysis-cli not found at {path}")
        return path

    which_bin = shutil.which("rust-code-analysis-cli")
    if which_bin:
        return Path(which_bin)

    cargo_bin = Path.home() / ".cargo" / "bin" / _rca_exe_name()
    if cargo_bin.is_file():
        return cargo_bin

    cached = _find_cached_rca_bin(cache_dir)
    if cached is not None:
        return cached

    if allow_download:
        return _download_rca_cli(cache_dir)
    return None


def run_rca(rca_bin: Path, repo_root: Path, json_dir: Path) -> None:
    """Invoke rust-code-analysis-cli across C++ SDK, nanobind, and Python targets."""
    targets = [
        (
            "cpp_include",
            repo_root / "tvb_library" / "cpp" / "include" / "tvb",
            [],
        ),
        (
            "cpp_src",
            repo_root / "tvb_library" / "cpp" / "src",
            ["-X", "**/*.py", "-X", "**/*.rs", "-X", "**/*.mm"],
        ),
        (
            "nb_src",
            repo_root / "tvb_library" / "tvb" / "simulator" / "backend" / "cpp" / "src",
            ["-I", "*.cpp", "-I", "**/nb_*.hpp"],
        ),
        (
            "py_backend",
            repo_root / "tvb_library" / "tvb" / "simulator" / "backend" / "cpp",
            ["-I", "*.py"],
        ),
    ]
    for sub, src_path, extra_args in targets:
        out_sub = json_dir / sub
        out_sub.mkdir(parents=True, exist_ok=True)
        cmd = [str(rca_bin), "-m", "-O", "json", "-p", str(src_path), *extra_args, "-o", str(out_sub)]
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            print(f"::notice::rust-code-analysis-cli exited {res.returncode} for {sub}")


def analyze_json_dir(
    json_dir: Path, max_cpp: int, max_py: int
) -> tuple[list[dict[str, Any]], list[tuple[str, float, float]]]:
    """Parse RCA JSON outputs and compute per-function findings and unattributed gaps."""
    findings: list[dict[str, Any]] = []
    unattributed: list[tuple[str, float, float]] = []

    for jf in sorted(json_dir.rglob("*.json")):
        try:
            data = json.loads(jf.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        items = data if isinstance(data, list) else [data]
        for item in items:
            if not isinstance(item, dict):
                continue
            fname = str(item.get("name") or jf.name)
            is_py = fname.endswith(".py")
            func_cog = walk_spaces(item, fname, is_py, max_cpp, max_py, findings)
            root_cog = _metric_sum(item, "cognitive")
            if not is_py and (root_cog - func_cog) > float(max_cpp):
                unattributed.append((fname, root_cog, root_cog - func_cog))

    findings.sort(key=lambda r: (r["cognitive"] > r["threshold"], r["cognitive"]), reverse=True)
    unattributed.sort(key=lambda t: t[2], reverse=True)
    return findings, unattributed


def format_summary(
    findings: list[dict[str, Any]],
    unattributed: list[tuple[str, float, float]],
    max_cpp: int,
    max_py: int,
) -> str:
    """Format a Markdown complexity report suitable for stdout and GitHub step summary."""
    warnings = [r for r in findings if r["cognitive"] > r["threshold"]]
    lines = [
        "## Cognitive Complexity Report (`rust-code-analysis-cli`)",
        "",
        f"- Functions analyzed: **{len(findings)}**",
        (
            f"- Warning threshold exceeded (own cognitive: C++ > {max_cpp}, "
            f"Python > {max_py}): **{len(warnings)}**"
        ),
        f"- Unattributed C++ files (parser gap > {max_cpp}): **{len(unattributed)}**",
        "",
        "| Status | Lang | Own Cog (Sum) | Own Cyc | Function | Location |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    for r in findings[:25]:
        status = "WARNING" if r["cognitive"] > r["threshold"] else "OK"
        cog_str = (
            f"{r['cognitive']:.0f} ({r['cognitive_sum']:.0f})"
            if r["cognitive_sum"] != r["cognitive"]
            else f"{r['cognitive']:.0f}"
        )
        lines.append(
            f"| {status} | {r['lang']} | {cog_str} | {r['cyclomatic']:.0f} | "
            f"`{r['func']}` | `{r['file']}:{r['line']}` |"
        )
    if warnings and len(findings) > 25:
        extra = [r for r in findings[25:] if r["cognitive"] > r["threshold"]]
        if extra:
            lines.extend(["", f"Additional warnings beyond top 25: {len(extra)}"])
    if unattributed:
        lines.extend([
            "",
            f"### Unattributed C++ Complexity (parser gaps > {max_cpp}, e.g. macro/namespace-alias bodies)",
            "",
            "| File | File Cog | Unattributed |",
            "| --- | ---: | ---: |",
        ])
        for fn, r_cog, gap in unattributed[:15]:
            lines.append(f"| `{fn}` | {r_cog:.0f} | {gap:.0f} |")
    return "\n".join(lines) + "\n"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rca-bin", default=None, help="Path to rust-code-analysis-cli binary.")
    parser.add_argument("--json-dir", default=None, help="Directory for RCA JSON output files.")
    parser.add_argument(
        "--summary-out",
        default=None,
        help="Optional file to append Markdown summary (defaults to GITHUB_STEP_SUMMARY).",
    )
    parser.add_argument("--max-cpp", type=int, default=25, help="C++ cognitive complexity threshold.")
    parser.add_argument("--max-py", type=int, default=15, help="Python cognitive complexity threshold.")
    parser.add_argument("--repo-root", default=str(default_root), help="Repository root directory.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download rust-code-analysis-cli if not found locally.",
    )
    parser.add_argument(
        "--rca-cache-dir",
        default=None,
        help="Directory to cache downloaded rust-code-analysis-cli archive/binary.",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Skip invoking rust-code-analysis-cli and summarize existing JSON in --json-dir.",
    )
    parser.add_argument(
        "--fail-on-exceed",
        action="store_true",
        help="Exit with status 1 if any function exceeds the complexity threshold.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    repo_root = Path(args.repo_root).resolve()

    with tempfile.TemporaryDirectory(prefix="tvb_rca_") as tmp_str:
        tmp_path = Path(tmp_str)
        json_dir = Path(args.json_dir).expanduser() if args.json_dir else (tmp_path / "json")
        json_dir.mkdir(parents=True, exist_ok=True)
        cache_dir = Path(args.rca_cache_dir).expanduser() if args.rca_cache_dir else (tmp_path / "bin")

        if not args.analyze_only:
            rca_bin = _resolve_rca_bin(args.rca_bin, args.download, cache_dir)
            if rca_bin is None:
                print("::notice::rust-code-analysis-cli unavailable; skipping complexity report.")
                return 0
            run_rca(rca_bin, repo_root, json_dir)

        findings, unattributed = analyze_json_dir(json_dir, args.max_cpp, args.max_py)
        summary = format_summary(findings, unattributed, args.max_cpp, args.max_py)
        print(summary)

        summary_target = args.summary_out or os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_target:
            target_path = Path(summary_target)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with target_path.open("a", encoding="utf-8") as fh:  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected paths.
                fh.write(summary)

    return 1 if (args.fail_on_exceed and findings) else 0


if __name__ == "__main__":
    sys.exit(main())
