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
"""Offline WGSL shader compiler producing SPIR-V 1.1, Metal 2.3, and WebGPU WGSL bundles.

Reads canonical ``shaders_sweep/**/*.wgsl`` (52 sweep pipelines: `pid` 0..51)
and ``shaders_dl/*.wgsl`` (20 DL tape pipelines: `pid` 0..19), resolves recursive
``// @include "..."`` directives in topological order, compiles each shader via
``naga`` -> ``spirv-opt`` -> ``spirv-val`` (asserting zero ``OpCapability
Float64``) and ``gpulite-naga-msl`` (asserting zero ``[[user(fake`` and
extracting the MSL kernel name), and atomically writes:
  1. ``src/tvb_sweep_vk_spv.cpp`` & ``src/tvb_sweep_metal_msl.cpp`` (``sweep``)
  2. ``src/tvb_dl_vk_spv.cpp`` & ``src/tvb_dl_metal_msl.cpp`` (``dl``)
  3. Modular ``shaders_wgsl/common/*.wgsl``, ``shaders_wgsl/sweep_<00..51>_<label>.wgsl``,
     ``shaders_wgsl/dl_common*.wgsl``, ``shaders_wgsl/dl_<00..19>_<label>.wgsl``,
     plus ``shaders_wgsl/manifest.json`` (keys ``"0".."51"`` and ``"dl_0".."dl_19"``).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Set, Tuple


_CORE_SHADERS: Tuple[Tuple[int, str, str], ...] = (
    (0, "RingInitAndPush", "engine/ring_init_and_push.wgsl"),
    (1, "RoiPool", "engine/roi_pool.wgsl"),
    (2, "ProjCsrGeneral", "engine/proj_csr_general.wgsl"),
    (3, "ProjPresigDyn", "engine/proj_presig_dyn.wgsl"),
    (4, "LocalCoupling", "engine/local_coupling.wgsl"),
    (5, "StimApply", "engine/stim_apply.wgsl"),
    (6, "NoiseGen", "engine/noise_gen.wgsl"),
    (7, "IntegrateStage", "engine/integrate_stage.wgsl"),
    (8, "MonPoint", "monitors/mon_point.wgsl"),
    (9, "MonWindowAvg", "monitors/mon_window_avg.wgsl"),
    (10, "MonHrfBold", "monitors/mon_hrf_bold.wgsl"),
    (11, "MonBw", "monitors/mon_bw.wgsl"),
    (12, "MonProj", "monitors/mon_proj.wgsl"),
    (13, "FeatOnlineUpdate", "features/feat_online_update.wgsl"),
    (14, "FeatOnlineFinalize", "features/feat_online_finalize.wgsl"),
    (15, "FeatOrderStats", "features/feat_order_stats.wgsl"),
    (16, "FeatWelchPsd", "features/feat_welch_psd.wgsl"),
    (17, "FeatSpectralReduce", "features/feat_spectral_reduce.wgsl"),
    (49, "FeatFcCorr", "features/feat_fc_corr.wgsl"),
    (50, "FeatFcdSliding", "features/feat_fcd_sliding.wgsl"),
    (51, "FeatFcdReduce", "features/feat_fcd_reduce.wgsl"),
)

_CORE_PIDS: Tuple[int, ...] = tuple(pid for pid, _, _ in _CORE_SHADERS)
_NUM_CORE_SHADERS = len(_CORE_SHADERS)
_NUM_SWEEP_PIPELINES = 52
_NUM_DL_PIPELINES = 20
_SUPPORTED_PROGRAMS = ("sweep", "dl")

_HANDWRITTEN_MODEL_PID: Dict[int, int] = {
    0: 18,
    10: 19,
    11: 20,
    12: 21,
}

_TARGET_ENV_FLAG = "--target-env=vulkan1.1"

_DS64_OPT_FLAGS: Tuple[str, ...] = (
    _TARGET_ENV_FLAG,
    "--eliminate-dead-functions",
    "--eliminate-dead-branches",
    "--eliminate-dead-const",
    "--ccp",
    "--eliminate-dead-code-aggressive",
    "--eliminate-local-single-block",
    "--eliminate-local-single-store",
    "--simplify-instructions",
    "--compact-ids",
    "--strip-debug",
)

_SPV_MAGIC = 0x07230203
_SPV_OP_CAPABILITY = 17
_SPV_CAP_FLOAT64 = 10
_SPV_OP_TYPE_ARRAY = 28
_SPV_OP_TYPE_STRUCT = 30
_SPV_OP_TYPE_POINTER = 32
_SPV_OP_DECORATE = 71
_SPV_DEC_ARRAY_STRIDE = 6
_SPV_SC_UNIFORM = 2
_SPV_SC_WORKGROUP = 4
_SPV_SC_PUSH_CONSTANT = 9
_SPV_SC_STORAGE_BUFFER = 12
_SPV_SC_PHYS_STORAGE_BUFFER = 5349

_INCLUDE_RE = re.compile(r'^\s*//\s*@include\s+"([^"]+)"\s*$')
_MODEL_FILE_RE = re.compile(r"^model_(\d{3})_.*\.wgsl$")
_DL_FILE_RE = re.compile(r"^(\d{2})_([A-Za-z0-9_]+)\.wgsl$")
_MSL_ENTRY_RE = re.compile(r"\bkernel\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def _model_id_to_pid(model_id: int) -> int:
    if model_id in _HANDWRITTEN_MODEL_PID:
        return _HANDWRITTEN_MODEL_PID[model_id]
    if 100 <= model_id <= 126:
        return (model_id - 100) + 22
    raise ValueError(f"Unsupported model_id {model_id} for sweep pipeline table")


def _find_tool(name: str, explicit: str = "") -> str:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return str(p)
        raise FileNotFoundError(f"Explicitly provided tool {name!r} not found: {explicit}")

    found = shutil.which(name)
    if found:
        return found
    search_dirs: List[Path] = []
    if env_dir := os.environ.get("TVB_WGSL_TOOLS_BIN", "").strip():
        search_dirs.append(Path(env_dir))
    search_dirs.extend(
        [
            Path.home() / ".local" / "share" / "mamba" / "envs" / "toolchain" / "bin",
            Path.home() / ".cargo" / "bin",
        ]
    )
    for d in search_dirs:
        cand = d / name
        if cand.is_file():
            return str(cand)
    searched = ", ".join(str(d) for d in search_dirs)
    raise FileNotFoundError(f"Required tool {name!r} not found in PATH or [{searched}]")


def _assert_no_fp64(spv_bytes: bytes, label: str) -> Tuple[int, ...]:
    if len(spv_bytes) % 4 != 0 or len(spv_bytes) < 20:
        raise RuntimeError(f"Invalid SPIR-V byte length {len(spv_bytes)} for {label}")
    words = struct.unpack(f"<{len(spv_bytes) // 4}I", spv_bytes)
    if words[0] != _SPV_MAGIC:
        raise RuntimeError(f"Invalid SPIR-V magic {words[0]:#x} for {label}")
    idx = 5
    while idx < len(words):
        w = words[idx]
        wc = w >> 16
        op = w & 0xFFFF
        if wc == 0 or idx + wc > len(words):
            raise RuntimeError(f"Malformed SPIR-V word stream at word {idx} for {label}")
        if op == _SPV_OP_CAPABILITY and wc >= 2 and words[idx + 1] == _SPV_CAP_FLOAT64:
            raise RuntimeError(f"Unexpected OpCapability Float64 in {label}")
        idx += wc
    return words


def _extract_msl_entry(msl_text: str, label: str) -> str:
    m = _MSL_ENTRY_RE.search(msl_text)
    if not m:
        raise RuntimeError(f"Could not find Metal kernel entry point in {label}")
    return m.group(1)


def _resolve_wgsl_includes(
    src_path: Path,
    shader_root: Path,
    seen: Optional[Set[Path]] = None,
    active: Optional[Set[Path]] = None,
) -> str:
    """Recursively expand ``// @include "..."`` once per dependency in topological order."""
    if seen is None:
        seen = set()
    if active is None:
        active = set()

    resolved = src_path.resolve()
    if resolved in active:
        raise RuntimeError(f"Cyclic WGSL @include detected at {src_path}")
    if resolved in seen:
        return ""

    active.add(resolved)
    chunks: List[str] = []
    body_lines: List[str] = []

    raw_text = src_path.read_text(encoding="utf-8")
    for line in raw_text.splitlines():
        m = _INCLUDE_RE.match(line)
        if m:
            inc_rel = m.group(1)
            inc_path = shader_root / inc_rel
            if not inc_path.is_file():
                alt = src_path.parent / inc_rel
                if alt.is_file():
                    inc_path = alt
                else:
                    raise FileNotFoundError(
                        f"Missing WGSL @include target {inc_rel!r} referenced from {src_path}"
                    )
            inc_text = _resolve_wgsl_includes(inc_path, shader_root, seen, active)
            if inc_text:
                chunks.append(inc_text)
        else:
            body_lines.append(line)

    active.remove(resolved)
    seen.add(resolved)

    rel_label = src_path
    try:
        rel_label = src_path.relative_to(shader_root)
    except ValueError:
        pass
    body = "\n".join(body_lines).rstrip()
    if body:
        chunks.append(f"// --- {rel_label.as_posix()} ---\n{body}\n")
    return "\n".join(chunks)


def _run_cmd(cmd: List[str], label: str) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed for {label} (exit {res.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )


def _strip_workgroup_array_stride(spv_bytes: bytes, label: str) -> bytes:
    """Strip spurious ``ArrayStride`` decorations emitted by naga on Workgroup arrays.

    Naga emits ``OpDecorate <arr> ArrayStride`` on all ``OpTypeArray`` types, which
    SPIRV-Tools 2026.3 rejects under ``VUID-StandaloneSpirv-None-10684`` for
    ``Workgroup`` variables without ``SPV_KHR_workgroup_memory_explicit_layout``.
    Only types NOT referenced from explicit-layout storage classes are stripped.
    """
    if len(spv_bytes) % 4 != 0 or len(spv_bytes) < 20:
        return spv_bytes
    words = struct.unpack(f"<{len(spv_bytes) // 4}I", spv_bytes)
    if words[0] != _SPV_MAGIC:
        return spv_bytes

    wg_roots: Set[int] = set()
    explicit_roots: Set[int] = set()
    type_children: Dict[int, Tuple[int, ...]] = {}
    explicit_scs = (
        _SPV_SC_UNIFORM,
        _SPV_SC_PUSH_CONSTANT,
        _SPV_SC_STORAGE_BUFFER,
        _SPV_SC_PHYS_STORAGE_BUFFER,
    )

    idx = 5
    while idx < len(words):
        w = words[idx]
        wc = w >> 16
        op = w & 0xFFFF
        if wc == 0 or idx + wc > len(words):
            raise RuntimeError(f"Malformed SPIR-V word stream at word {idx} for {label}")
        if op == _SPV_OP_TYPE_POINTER and wc >= 4:
            sc = words[idx + 2]
            pointee = words[idx + 3]
            if sc == _SPV_SC_WORKGROUP:
                wg_roots.add(pointee)
            elif sc in explicit_scs:
                explicit_roots.add(pointee)
        elif op == _SPV_OP_TYPE_ARRAY and wc >= 3:
            type_children[words[idx + 1]] = (words[idx + 2],)
        elif op == _SPV_OP_TYPE_STRUCT and wc >= 2:
            type_children[words[idx + 1]] = words[idx + 2 : idx + wc]
        idx += wc

    if not wg_roots:
        return spv_bytes

    def _closure(roots: Set[int]) -> Set[int]:
        seen_t: Set[int] = set(roots)
        stack = list(roots)
        while stack:
            cur = stack.pop()
            for child in type_children.get(cur, ()):
                if child not in seen_t:
                    seen_t.add(child)
                    stack.append(child)
        return seen_t

    strip_ids = _closure(wg_roots) - _closure(explicit_roots)
    if not strip_ids:
        return spv_bytes

    out: List[int] = list(words[:5])
    changed = False
    idx = 5
    while idx < len(words):
        w = words[idx]
        wc = w >> 16
        op = w & 0xFFFF
        if (
            op == _SPV_OP_DECORATE
            and wc >= 3
            and words[idx + 2] == _SPV_DEC_ARRAY_STRIDE
            and words[idx + 1] in strip_ids
        ):
            changed = True
            idx += wc
            continue
        out.extend(words[idx : idx + wc])
        idx += wc

    return struct.pack(f"<{len(out)}I", *out) if changed else spv_bytes


def _compile_one_wgsl(
    naga: str,
    naga_msl: str,
    spirv_opt: str,
    spirv_val: str,
    shader_root: Path,
    tmp_dir: Path,
    pid: int,
    label: str,
    src_path: Path,
    tag_prefix: str = "sweep",
) -> Tuple[Tuple[int, ...], str, str, str]:
    assembled = _resolve_wgsl_includes(src_path, shader_root)
    if "@workgroup_size(64" not in assembled:
        raise RuntimeError(f"Expected @workgroup_size(64...) in {src_path}")

    tag = f"{tag_prefix}_{pid:02d}_{label}"
    wgsl_path = tmp_dir / f"{tag}.wgsl"
    raw_spv_path = tmp_dir / f"{tag}.raw.spv"
    opt_spv_path = tmp_dir / f"{tag}.opt.spv"
    msl_path = tmp_dir / f"{tag}.metal"

    wgsl_path.write_text(assembled, encoding="utf-8")

    _run_cmd(
        [naga, "--validate", "63", "--compact", "--spirv-version", "1.1", str(wgsl_path), str(raw_spv_path)],
        f"{tag} [naga-spv]",
    )
    raw_bytes = raw_spv_path.read_bytes()
    patched_bytes = _strip_workgroup_array_stride(raw_bytes, tag)
    if patched_bytes is not raw_bytes:
        raw_spv_path.write_bytes(patched_bytes)
    _run_cmd(
        [spirv_opt, *_DS64_OPT_FLAGS, str(raw_spv_path), "-o", str(opt_spv_path)],
        f"{tag} [spirv-opt]",
    )
    _run_cmd(
        [spirv_val, "--target-env", "vulkan1.1", str(opt_spv_path)],
        f"{tag} [spirv-val]",
    )
    spv_words = _assert_no_fp64(opt_spv_path.read_bytes(), tag)

    _run_cmd([naga_msl, str(wgsl_path), str(msl_path)], f"{tag} [naga-msl]")
    msl_text = msl_path.read_text(encoding="utf-8")
    if "[[user(fake" in msl_text:
        raise RuntimeError(f"Disallowed Metal fake binding [[user(fake... in {tag}")
    msl_entry = _extract_msl_entry(msl_text, tag)

    return spv_words, msl_text, msl_entry, assembled


def _collect_shader_jobs(
    shader_root: Path, *, allow_partial: bool = False
) -> List[Tuple[int, str, Optional[int], str, Path]]:
    jobs: List[Tuple[int, str, Optional[int], str, Path]] = []
    seen_pids: Dict[int, Path] = {}

    for pid, ename, rel in _CORE_SHADERS:
        p = shader_root / rel
        if not p.is_file():
            if allow_partial:
                continue
            raise FileNotFoundError(f"Missing core WGSL shader {p}")
        seen_pids[pid] = p
        jobs.append((pid, "core", None, ename, p))

    seen_mids: Dict[int, Path] = {}
    for sub in ("models_handwritten", "models_gen"):
        sdir = shader_root / sub
        if not sdir.is_dir():
            if allow_partial:
                continue
            raise FileNotFoundError(f"Missing model WGSL shader directory {sdir}")
        for p in sorted(sdir.glob("model_*.wgsl")):
            m = _MODEL_FILE_RE.match(p.name)
            if not m:
                continue
            mid = int(m.group(1))
            if mid in seen_mids:
                raise RuntimeError(f"Duplicate model_id {mid}: {p} vs {seen_mids[mid]}")
            pid = _model_id_to_pid(mid)
            if pid in seen_pids:
                raise RuntimeError(f"Duplicate pipeline id {pid}: {p} vs {seen_pids[pid]}")
            seen_mids[mid] = p
            seen_pids[pid] = p
            jobs.append((pid, "model", mid, p.stem, p))

    jobs.sort(key=lambda item: item[0])
    if not allow_partial:
        expected = set(range(_NUM_SWEEP_PIPELINES))
        missing = sorted(expected - set(seen_pids.keys()))
        if missing:
            raise RuntimeError(
                f"Missing WGSL sweep pipelines {missing}; expected all 0..{_NUM_SWEEP_PIPELINES - 1}"
            )
    return jobs


def _collect_dl_jobs(
    dl_root: Path, *, allow_partial: bool = False
) -> List[Tuple[int, str, Path]]:
    if not dl_root.is_dir():
        if allow_partial:
            return []
        raise FileNotFoundError(f"Missing DL WGSL shader directory {dl_root}")

    jobs: List[Tuple[int, str, Path]] = []
    seen_pids: Dict[int, Path] = {}
    for p in sorted(dl_root.glob("[0-9][0-9]_*.wgsl")):
        m = _DL_FILE_RE.match(p.name)
        if not m:
            continue
        pid = int(m.group(1))
        stem = m.group(2)
        if pid >= _NUM_DL_PIPELINES:
            raise RuntimeError(
                f"DL shader pid {pid} out of range 0..{_NUM_DL_PIPELINES - 1}: {p}"
            )
        if pid in seen_pids:
            raise RuntimeError(f"Duplicate DL pipeline id {pid}: {p} vs {seen_pids[pid]}")
        seen_pids[pid] = p
        jobs.append((pid, stem, p))

    jobs.sort(key=lambda item: item[0])
    if not allow_partial:
        expected = set(range(_NUM_DL_PIPELINES))
        missing = sorted(expected - set(seen_pids.keys()))
        if missing:
            raise RuntimeError(
                f"Missing WGSL DL pipelines {missing}; expected all 0..{_NUM_DL_PIPELINES - 1}"
            )
    return jobs


def _fmt_word_array(name: str, words: Tuple[int, ...]) -> str:
    lines = [f"const uint32_t {name}[] = {{"]
    for off in range(0, len(words), 12):
        chunk = ", ".join(f"0x{w:08x}u" for w in words[off : off + 12])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def _fmt_raw_string(name: str, text: str) -> str:
    delim = "TVB_MSL"
    while delim in text:
        delim += "_X"
    return f'const char {name}[] = R"{delim}(\n{text}\n){delim}";'


def _format_spv_unit(
    header: str,
    namespace: str,
    array_prefix: str,
    lookup_fn: str,
    spv_by_pid: Dict[int, Tuple[int, ...]],
    extra_lines: Sequence[str],
) -> str:
    parts = [
        "// Auto-generated by src/shaders_sweep/compile_sweep_shaders.py -- DO NOT EDIT.",
        f'#include "{header}"',
        "",
        "#if !defined(__EMSCRIPTEN__)",
        f"namespace {namespace} {{",
        "namespace {",
        "",
    ]
    for pid in sorted(spv_by_pid):
        parts.extend([_fmt_word_array(f"{array_prefix}_{pid}_Spv", spv_by_pid[pid]), ""])

    parts.extend(
        [
            "}  // namespace",
            "",
            f"SpvSpan {lookup_fn}(uint32_t pid) {{",
            "  switch (pid) {",
        ]
    )
    for pid in sorted(spv_by_pid):
        parts.append(
            f"    case {pid}u: return SpvSpan{{{array_prefix}_{pid}_Spv, {len(spv_by_pid[pid])}u}};"
        )
    parts.extend(["    default: return {};", "  }", "}", ""])
    parts.extend(extra_lines)
    parts.extend(
        [
            "",
            f"}}  // namespace {namespace}",
            "#endif  // !defined(__EMSCRIPTEN__)",
            "",
        ]
    )
    return "\n".join(parts)


def _format_msl_unit(
    header: str,
    namespace: str,
    array_prefix: str,
    lookup_fn: str,
    msl_by_pid: Dict[int, Tuple[str, str]],
    extra_lines: Sequence[str],
) -> str:
    parts = [
        "// Auto-generated by src/shaders_sweep/compile_sweep_shaders.py -- DO NOT EDIT.",
        f'#include "{header}"',
        "",
        "#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)",
        f"namespace {namespace} {{",
        "namespace {",
        "",
    ]
    for pid in sorted(msl_by_pid):
        msl_text, _ = msl_by_pid[pid]
        parts.extend([_fmt_raw_string(f"{array_prefix}_{pid}_Msl", msl_text), ""])

    parts.extend(
        [
            "}  // namespace",
            "",
            f"MslShaderSpan {lookup_fn}(uint32_t pid) {{",
            "  switch (pid) {",
        ]
    )
    for pid in sorted(msl_by_pid):
        _, entry = msl_by_pid[pid]
        parts.append(
            f'    case {pid}u: return MslShaderSpan{{{array_prefix}_{pid}_Msl, "{entry}"}};'
        )
    parts.extend(["    default: return {};", "  }", "}", ""])
    parts.extend(extra_lines)
    parts.extend(
        [
            "",
            f"}}  // namespace {namespace}",
            "#endif  // defined(__APPLE__) && !defined(__EMSCRIPTEN__)",
            "",
        ]
    )
    return "\n".join(parts)


def _format_has_model_lines(fn_name: str, model_pids: Dict[int, int]) -> List[str]:
    lines = [f"bool {fn_name}(int model_id) {{"]
    if model_pids:
        lines.append("  switch (model_id) {")
        for mid in sorted(model_pids):
            lines.append(f"    case {mid}:")
        lines.extend(["      return true;", "    default: return false;", "  }"])
    else:
        lines.extend(["  (void)model_id;", "  return false;"])
    lines.append("}")
    return lines


def _format_spv_cpp(
    spv_by_pid: Dict[int, Tuple[int, ...]], model_pids: Dict[int, int]
) -> str:
    has_all_core = all(pid in spv_by_pid for pid in _CORE_PIDS)
    extra = [
        *_format_has_model_lines("has_model_shader_spv", model_pids),
        "",
        f"bool has_core_sweep_spv() {{ return {'true' if has_all_core else 'false'}; }}",
    ]
    return _format_spv_unit(
        "tvb/gpu/tvb_sweep_vk_spv.hpp",
        "tvb::sweep_vk",
        "kSweepPid",
        "lookup_sweep_pid_spv",
        spv_by_pid,
        extra,
    )


def _format_msl_cpp(
    msl_by_pid: Dict[int, Tuple[str, str]], model_pids: Dict[int, int]
) -> str:
    has_all_core = all(pid in msl_by_pid for pid in _CORE_PIDS)
    extra = [
        f"bool has_core_sweep_msl() {{ return {'true' if has_all_core else 'false'}; }}",
        "",
        *_format_has_model_lines("has_model_shader_msl", model_pids),
    ]
    return _format_msl_unit(
        "tvb/gpu/tvb_sweep_metal_msl.hpp",
        "tvb::sweep_metal",
        "kSweepPid",
        "lookup_sweep_pid_msl",
        msl_by_pid,
        extra,
    )


def _format_dl_spv_cpp(spv_by_pid: Dict[int, Tuple[int, ...]]) -> str:
    has_all_dl = all(pid in spv_by_pid for pid in range(_NUM_DL_PIPELINES))
    extra = [f"bool has_all_dl_spv() {{ return {'true' if has_all_dl else 'false'}; }}"]
    return _format_spv_unit(
        "tvb/gpu/tvb_dl_vk_spv.hpp",
        "tvb::dl_vk",
        "kDlPid",
        "lookup_dl_pid_spv",
        spv_by_pid,
        extra,
    )


def _format_dl_msl_cpp(msl_by_pid: Dict[int, Tuple[str, str]]) -> str:
    has_all_dl = all(pid in msl_by_pid for pid in range(_NUM_DL_PIPELINES))
    extra = [f"bool has_all_dl_msl() {{ return {'true' if has_all_dl else 'false'}; }}"]
    return _format_msl_unit(
        "tvb/gpu/tvb_dl_metal_msl.hpp",
        "tvb::dl_metal",
        "kDlPid",
        "lookup_dl_pid_msl",
        msl_by_pid,
        extra,
    )


def _resolve_output_path(raw: str, allowed_root: Path) -> Path:
    root = allowed_root.resolve()
    candidate = Path(raw).resolve()
    if os.path.commonpath([str(root), str(candidate)]) != str(root):
        raise ValueError(f"Output path {candidate} must stay within {root}")
    return candidate


def _write_text_atomic(dest: Path, text: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=dest.parent,
        prefix=f".{dest.name}.",
        suffix=".tmp",
        delete=False,
    ) as tf:
        tmp_path = Path(tf.name)
        tf.write(text)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
    try:
        tmp_path.replace(dest)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_text_if_changed(dest: Path, text: str) -> None:
    if dest.is_file():
        try:
            if dest.read_text(encoding="utf-8") == text:  # NOSONAR(S8707) Output path is anchored within tvb_library.
                return
        except OSError:
            pass
    _write_text_atomic(dest, text)


def _manifest_sort_key(key: str) -> Tuple[int, int, str]:
    if key.isdigit():
        return (0, int(key), key)
    if key.startswith("dl_") and key[3:].isdigit():
        return (1, int(key[3:]), key)
    return (2, 0, key)


def _write_modular_wgsl_bundle(
    shader_root: Path,
    dl_root: Optional[Path],
    out_wgsl_dir: Path,
    sweep_jobs: Optional[List[Tuple[int, str, Optional[int], str, Path]]],
    dl_jobs: Optional[List[Tuple[int, str, Path]]],
) -> None:
    """Write modular WGSL shaders and manifest.json for compiled programs."""
    out_wgsl_dir.mkdir(parents=True, exist_ok=True)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.

    manifest: Dict[str, str] = {}
    manifest_path = out_wgsl_dir / "manifest.json"
    if (sweep_jobs is None or dl_jobs is None) and manifest_path.is_file():
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))  # NOSONAR(S8707) Output path is anchored within tvb_library.
            if isinstance(raw, dict):
                manifest = {str(k): str(v) for k, v in raw.items()}
        except (OSError, ValueError):
            manifest = {}

    if sweep_jobs is not None:
        common_src_dir = shader_root / "common"
        common_dst_dir = out_wgsl_dir / "common"
        common_dst_dir.mkdir(parents=True, exist_ok=True)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.

        expected_common: Set[str] = set()
        for cpath in sorted(common_src_dir.glob("*.wgsl")):
            expected_common.add(cpath.name)
            _write_text_if_changed(common_dst_dir / cpath.name, cpath.read_text(encoding="utf-8"))
        for stale in common_dst_dir.glob("*.wgsl"):
            if stale.name not in expected_common:
                stale.unlink()  # NOSONAR(S8707) Output path is anchored within tvb_library.

        for k in [k for k in manifest if k.isdigit()]:
            manifest.pop(k, None)
        expected_sweep: Set[str] = set()
        for pid, _kind, _mid, stem, src_path in sorted(sweep_jobs, key=lambda item: item[0]):
            fname = f"sweep_{pid:02d}_{stem}.wgsl"
            expected_sweep.add(fname)
            _write_text_if_changed(out_wgsl_dir / fname, src_path.read_text(encoding="utf-8"))
            manifest[str(pid)] = fname
        for stale in out_wgsl_dir.glob("sweep_*.wgsl"):
            if stale.name not in expected_sweep:
                stale.unlink()  # NOSONAR(S8707) Output path is anchored within tvb_library.

    if dl_jobs is not None and dl_root is not None:
        expected_dl_common: Set[str] = set()
        for cpath in sorted(dl_root.glob("dl_common*.wgsl")):
            expected_dl_common.add(cpath.name)
            _write_text_if_changed(out_wgsl_dir / cpath.name, cpath.read_text(encoding="utf-8"))
        for stale in out_wgsl_dir.glob("dl_common*.wgsl"):
            if stale.name not in expected_dl_common:
                stale.unlink()  # NOSONAR(S8707) Output path is anchored within tvb_library.

        for k in [k for k in manifest if k.startswith("dl_") and k[3:].isdigit()]:
            manifest.pop(k, None)
        expected_dl: Set[str] = set()
        for pid, stem, src_path in sorted(dl_jobs, key=lambda item: item[0]):
            fname = f"dl_{pid:02d}_{stem}.wgsl"
            expected_dl.add(fname)
            _write_text_if_changed(out_wgsl_dir / fname, src_path.read_text(encoding="utf-8"))
            manifest[f"dl_{pid}"] = fname
        for stale in out_wgsl_dir.glob("dl_[0-9][0-9]_*.wgsl"):
            if stale.name not in expected_dl:
                stale.unlink()  # NOSONAR(S8707) Output path is anchored within tvb_library.

    ordered_manifest = {
        k: manifest[k] for k in sorted(manifest.keys(), key=_manifest_sort_key)
    }
    _write_text_if_changed(
        manifest_path,
        json.dumps(ordered_manifest, indent=2) + "\n",
    )


def _load_pack_gpu_shaders(cpp_root: Path):
    tools_dir = str(cpp_root / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import pack_gpu_shaders  # type: ignore[import-not-found]

    return pack_gpu_shaders


def _emit_shader_archive(
    cpp_root: Path,
    out_archive_path: Path,
    sweep_spv: Dict[int, Tuple[int, ...]],
    sweep_msl: Dict[int, Tuple[str, str]],
    dl_spv: Dict[int, Tuple[int, ...]],
    dl_msl: Dict[int, Tuple[str, str]],
    allow_partial: bool,
) -> None:
    packer = _load_pack_gpu_shaders(cpp_root)
    new_entries = packer.collect_entries_from_dicts(
        sweep_spv=sweep_spv or None,
        sweep_msl=sweep_msl or None,
        dl_spv=dl_spv or None,
        dl_msl=dl_msl or None,
    )
    merged = {e.sort_key: e for e in new_entries}
    if (not sweep_spv or not dl_spv) and out_archive_path.is_file():
        for existing in packer.read_archive_entries(out_archive_path):
            merged.setdefault(existing.sort_key, existing)
    entries = list(merged.values())
    packer.pack_archive(entries, out_archive_path, require_complete=not allow_partial)
    stats = packer.verify_archive(out_archive_path, entries)
    print(
        f"Packed & verified {stats.entry_count} shaders -> {out_archive_path} "
        f"({stats.uncompressed_bytes / 1024:.1f} KiB -> {stats.archive_bytes / 1024:.1f} KiB)"
    )


def _emit_cpp_outputs(
    args: argparse.Namespace,
    tvb_lib_root: Path,
    sweep_jobs: Optional[List[Tuple[int, str, Optional[int], str, Path]]],
    dl_jobs: Optional[List[Tuple[int, str, Path]]],
    sweep_spv: Dict[int, Tuple[int, ...]],
    sweep_msl: Dict[int, Tuple[str, str]],
    model_pids: Dict[int, int],
    dl_spv: Dict[int, Tuple[int, ...]],
    dl_msl: Dict[int, Tuple[str, str]],
) -> None:
    if args.emit_archive and not args.emit_cpp:
        return
    if sweep_jobs is not None:
        out_spv_path = _resolve_output_path(args.out_spv, tvb_lib_root)
        out_msl_path = _resolve_output_path(args.out_msl, tvb_lib_root)
        _write_text_if_changed(out_spv_path, _format_spv_cpp(sweep_spv, model_pids))
        _write_text_if_changed(out_msl_path, _format_msl_cpp(sweep_msl, model_pids))
        spv_bytes = sum(len(w) * 4 for w in sweep_spv.values())
        msl_bytes = sum(len(t.encode("utf-8")) for t, _ in sweep_msl.values())
        print(
            f"Compiled & validated {len(sweep_jobs)} sweep WGSL shaders "
            f"({spv_bytes / (1024 * 1024):.2f} MiB SPIR-V -> {out_spv_path}, "
            f"{msl_bytes / 1024:.1f} KiB MSL -> {out_msl_path})"
        )
    if dl_jobs is not None:
        out_dl_spv_path = _resolve_output_path(args.out_dl_spv, tvb_lib_root)
        out_dl_msl_path = _resolve_output_path(args.out_dl_msl, tvb_lib_root)
        _write_text_if_changed(out_dl_spv_path, _format_dl_spv_cpp(dl_spv))
        _write_text_if_changed(out_dl_msl_path, _format_dl_msl_cpp(dl_msl))
        dl_spv_bytes = sum(len(w) * 4 for w in dl_spv.values())
        dl_msl_bytes = sum(len(t.encode("utf-8")) for t, _ in dl_msl.values())
        print(
            f"Compiled & validated {len(dl_jobs)} DL WGSL shaders "
            f"({dl_spv_bytes / 1024:.1f} KiB SPIR-V -> {out_dl_spv_path}, "
            f"{dl_msl_bytes / 1024:.1f} KiB MSL -> {out_dl_msl_path})"
        )


def _compile_all_jobs(
    args: argparse.Namespace,
    here: Path,
    dl_root: Path,
    sweep_jobs: Optional[List[Tuple[int, str, Optional[int], str, Path]]],
    dl_jobs: Optional[List[Tuple[int, str, Path]]],
) -> Tuple[
    Dict[int, Tuple[int, ...]],
    Dict[int, Tuple[str, str]],
    Dict[int, int],
    Dict[int, Tuple[int, ...]],
    Dict[int, Tuple[str, str]],
]:
    naga = _find_tool("naga", args.naga)
    naga_msl = _find_tool("gpulite-naga-msl", args.naga_msl)
    spirv_opt = _find_tool("spirv-opt", args.spirv_opt)
    spirv_val = _find_tool("spirv-val", args.spirv_val)

    sweep_spv: Dict[int, Tuple[int, ...]] = {}
    sweep_msl: Dict[int, Tuple[str, str]] = {}
    model_pids: Dict[int, int] = {}
    dl_spv: Dict[int, Tuple[int, ...]] = {}
    dl_msl: Dict[int, Tuple[str, str]] = {}

    with tempfile.TemporaryDirectory(prefix="tvb_wgsl_") as tdir_str:
        tdir = Path(tdir_str)
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            sweep_futs = {
                (pid, kind, mid): pool.submit(
                    _compile_one_wgsl,
                    naga, naga_msl, spirv_opt, spirv_val, here, tdir,
                    pid, stem, src_path, "sweep",
                )
                for pid, kind, mid, stem, src_path in (sweep_jobs or ())
            }
            dl_futs = {
                pid: pool.submit(
                    _compile_one_wgsl,
                    naga, naga_msl, spirv_opt, spirv_val, dl_root, tdir,
                    pid, stem, src_path, "dl",
                )
                for pid, stem, src_path in (dl_jobs or ())
            }
            for (pid, kind, mid), fut in sweep_futs.items():
                spv_words, msl_text, msl_entry, _ = fut.result()
                sweep_spv[pid] = spv_words
                sweep_msl[pid] = (msl_text, msl_entry)
                if kind == "model" and mid is not None:
                    model_pids[mid] = pid
            for pid, fut in dl_futs.items():
                spv_words, msl_text, msl_entry, _ = fut.result()
                dl_spv[pid] = spv_words
                dl_msl[pid] = (msl_text, msl_entry)
    return sweep_spv, sweep_msl, model_pids, dl_spv, dl_msl


def main(argv: Optional[List[str]] = None) -> int:
    here = Path(__file__).resolve().parent
    tvb_lib_root = here.parents[2]
    dl_root = here.parent / "shaders_dl"
    default_spv = here.parent / "tvb_sweep_vk_spv.cpp"
    default_msl = here.parent / "tvb_sweep_metal_msl.cpp"
    default_dl_spv = here.parent / "tvb_dl_vk_spv.cpp"
    default_dl_msl = here.parent / "tvb_dl_metal_msl.cpp"
    default_wgsl_dir = (
        tvb_lib_root / "tvb" / "simulator" / "backend" / "cpp" / "shaders_wgsl"
    )
    default_archive = default_wgsl_dir / "tvb_gpu_shaders.bin"

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Output paths are trusted local build inputs constrained to "
            "tvb_library, may be absolute or relative to the working "
            "directory, and overwrite existing files."
        ),
    )
    parser.add_argument(
        "--programs",
        default="sweep,dl",
        help="Comma-separated shader programs to compile (supported: sweep, dl; default: sweep,dl)",
    )
    parser.add_argument(
        "--out-spv",
        "--out",
        dest="out_spv",
        default=str(default_spv),
        help="Output sweep Vulkan SPIR-V C++ source path",
    )
    parser.add_argument(
        "--out-msl",
        default=str(default_msl),
        help="Output sweep Metal MSL C++ source path",
    )
    parser.add_argument(
        "--out-dl-spv",
        default=str(default_dl_spv),
        help="Output DL tape Vulkan SPIR-V C++ source path",
    )
    parser.add_argument(
        "--out-dl-msl",
        default=str(default_dl_msl),
        help="Output DL tape Metal MSL C++ source path",
    )
    parser.add_argument(
        "--out-wgsl-dir",
        default=str(default_wgsl_dir),
        help="Output directory for modular WebGPU WGSL shaders + manifest.json",
    )
    parser.add_argument("--naga", default="", help="Path to naga CLI executable")
    parser.add_argument("--naga-msl", default="", help="Path to gpulite-naga-msl executable")
    parser.add_argument("--spirv-opt", default="", help="Path to spirv-opt executable")
    parser.add_argument("--spirv-val", default="", help="Path to spirv-val executable")
    parser.add_argument("--jobs", type=int, default=8, help="Parallel compile workers")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow compiling an incomplete subset of shaders instead of requiring all 52 sweep / 20 DL",
    )
    parser.add_argument(
        "--emit-archive",
        action="store_true",
        help="Pack and verify compressed binary shader archive tvb_gpu_shaders.bin",
    )
    parser.add_argument(
        "--emit-cpp",
        action="store_true",
        help="Also write legacy *_vk_spv.cpp and *_metal_msl.cpp source blobs when --emit-archive is set",
    )
    parser.add_argument(
        "--out-archive",
        default=str(default_archive),
        help="Output path for compressed binary shader archive (used with --emit-archive)",
    )
    args = parser.parse_args(argv)

    programs = list(dict.fromkeys(p.strip() for p in args.programs.split(",") if p.strip()))
    if not programs:
        parser.error("--programs must specify at least one program")
    unknown = [p for p in programs if p not in _SUPPORTED_PROGRAMS]
    if unknown:
        parser.error(
            f"Unsupported --programs entry {unknown!r}; supported: {_SUPPORTED_PROGRAMS}"
        )

    want_sweep = "sweep" in programs
    want_dl = "dl" in programs

    sweep_jobs = _collect_shader_jobs(here, allow_partial=args.allow_partial) if want_sweep else None
    dl_jobs = _collect_dl_jobs(dl_root, allow_partial=args.allow_partial) if want_dl else None

    sweep_spv, sweep_msl, model_pids, dl_spv, dl_msl = _compile_all_jobs(
        args, here, dl_root, sweep_jobs, dl_jobs
    )

    out_wgsl_dir = _resolve_output_path(args.out_wgsl_dir, tvb_lib_root)
    _emit_cpp_outputs(
        args, tvb_lib_root, sweep_jobs, dl_jobs, sweep_spv, sweep_msl, model_pids, dl_spv, dl_msl
    )

    _write_modular_wgsl_bundle(here, dl_root if want_dl else None, out_wgsl_dir, sweep_jobs, dl_jobs)
    print(f"Updated WGSL bundle -> {out_wgsl_dir}")
    if args.emit_archive:
        out_archive_path = _resolve_output_path(args.out_archive, tvb_lib_root)
        _emit_shader_archive(
            tvb_lib_root / "cpp",
            out_archive_path,
            sweep_spv,
            sweep_msl,
            dl_spv,
            dl_msl,
            args.allow_partial,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
