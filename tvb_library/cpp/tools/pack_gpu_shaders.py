#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""Pack precompiled Vulkan SPIR-V and Metal MSL shaders into tvb_gpu_shaders.bin.

Produces a deterministic, zlib-compressed binary shader archive (magic ``TVBSHDR1``)
containing all 52 sweep SPIR-V, 52 sweep MSL, 20 DL SPIR-V, and 20 DL MSL entries
(144 entries total), and verifies zero data loss via round-trip decompression and
CRC32 validation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import struct
import tempfile
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import zlib


ARCHIVE_MAGIC = b"TVBSHDR1"
ARCHIVE_VERSION = 1
ARCHIVE_FLAGS = 0

DOMAIN_SWEEP = 0
DOMAIN_DL = 1

BACKEND_SPIRV = 0
BACKEND_MSL = 1

HEADER_STRUCT = struct.Struct("<8sIIII")
ENTRY_STRUCT = struct.Struct("<BBHIIIIIIIQ")

NUM_SWEEP_PIPELINES = 52
NUM_DL_PIPELINES = 20

_SPV_ARRAY_RE = re.compile(
    r"const\s+uint32_t\s+(k(?:Sweep|Dl)Pid_(\d+)_Spv)\[\]\s*=\s*\{(.*?)\};",
    re.DOTALL,
)
_SPV_CASE_RE = re.compile(
    r"case\s+(\d+)u\s*:\s*return\s+SpvSpan\{\s*(\w+)\s*,\s*(\d+)u\s*\};"
)
_MSL_START_RE = re.compile(
    r'const\s+char\s+(k(?:Sweep|Dl)Pid_(\d+)_Msl)\[\]\s*=\s*R"(\w*)\(',
    re.ASCII,
)
_MSL_CASE_RE = re.compile(
    r'case\s+(\d+)u\s*:\s*return\s+MslShaderSpan\{\s*(\w+)\s*,\s*"([^"]+)"\s*\};'
)


@dataclass(frozen=True)
class ShaderEntry:
    """Single shader payload entry destined for ``tvb_gpu_shaders.bin``."""

    domain: int
    backend: int
    pid: int
    entry_name: str
    payload: bytes

    @property
    def sort_key(self) -> Tuple[int, int, int]:
        return (self.domain, self.backend, self.pid)


@dataclass(frozen=True)
class ArchiveStats:
    """Size and entry summary of a packed shader archive."""

    entry_count: int
    uncompressed_bytes: int
    compressed_bytes: int
    archive_bytes: int


def _parse_hex_words(body: str) -> Tuple[int, ...]:
    tokens = re.findall(r"0x[0-9a-fA-F]+u?|\d+u?", body)
    return tuple(int(tok.rstrip("uU"), 0) for tok in tokens)


def parse_spv_cpp(cpp_path: Path, domain: int) -> List[ShaderEntry]:
    """Parse SPIR-V word arrays and lookup spans from a generated ``*_vk_spv.cpp`` file."""
    text = cpp_path.read_text(encoding="utf-8")  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected paths.
    arrays: Dict[str, Tuple[int, ...]] = {}
    for m in _SPV_ARRAY_RE.finditer(text):
        arrays[m.group(1)] = _parse_hex_words(m.group(3))

    entries: List[ShaderEntry] = []
    for m in _SPV_CASE_RE.finditer(text):
        pid = int(m.group(1))
        sym = m.group(2)
        expected_words = int(m.group(3))
        words = arrays.get(sym)
        if words is None:
            raise ValueError(f"Missing SPIR-V array {sym!r} in {cpp_path}")
        if len(words) != expected_words:
            raise ValueError(
                f"Word count mismatch for {sym} in {cpp_path}: {len(words)} != {expected_words}"
            )
        payload = struct.pack(f"<{len(words)}I", *words)
        entries.append(ShaderEntry(domain, BACKEND_SPIRV, pid, "main", payload))
    return entries


def _extract_msl_literals(text: str) -> Dict[str, str]:
    literals: Dict[str, str] = {}
    for m in _MSL_START_RE.finditer(text):
        sym = m.group(1)
        delim = m.group(3)
        start = m.end()
        end_marker = f'){delim}"'
        end = text.find(end_marker, start)
        if end < 0:
            raise ValueError(f"Unterminated raw MSL string for {sym}")
        literals[sym] = text[start:end]
    return literals


def parse_msl_cpp(cpp_path: Path, domain: int) -> List[ShaderEntry]:
    """Parse Metal raw string literals and entry names from ``*_metal_msl.cpp``."""
    text = cpp_path.read_text(encoding="utf-8")  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected paths.
    literals = _extract_msl_literals(text)

    entries: List[ShaderEntry] = []
    for m in _MSL_CASE_RE.finditer(text):
        pid = int(m.group(1))
        sym = m.group(2)
        entry_name = m.group(3)
        src = literals.get(sym)
        if src is None:
            raise ValueError(f"Missing MSL literal {sym!r} in {cpp_path}")
        entries.append(
            ShaderEntry(domain, BACKEND_MSL, pid, entry_name, src.encode("utf-8"))
        )
    return entries


def collect_entries_from_cpp(src_dir: Path) -> List[ShaderEntry]:
    """Load all 144 shader entries from the 4 generated ``.cpp`` shader blobs."""
    entries: List[ShaderEntry] = []
    entries.extend(parse_spv_cpp(src_dir / "tvb_sweep_vk_spv.cpp", DOMAIN_SWEEP))
    entries.extend(parse_msl_cpp(src_dir / "tvb_sweep_metal_msl.cpp", DOMAIN_SWEEP))
    entries.extend(parse_spv_cpp(src_dir / "tvb_dl_vk_spv.cpp", DOMAIN_DL))
    entries.extend(parse_msl_cpp(src_dir / "tvb_dl_metal_msl.cpp", DOMAIN_DL))
    return entries


def collect_entries_from_dicts(
    sweep_spv: Optional[Dict[int, Tuple[int, ...]]] = None,
    sweep_msl: Optional[Dict[int, Tuple[str, str]]] = None,
    dl_spv: Optional[Dict[int, Tuple[int, ...]]] = None,
    dl_msl: Optional[Dict[int, Tuple[str, str]]] = None,
) -> List[ShaderEntry]:
    """Build ``ShaderEntry`` objects from in-memory compiler outputs."""
    entries: List[ShaderEntry] = []
    for pid, words in sorted((sweep_spv or {}).items()):
        entries.append(
            ShaderEntry(
                DOMAIN_SWEEP, BACKEND_SPIRV, pid, "main", struct.pack(f"<{len(words)}I", *words)
            )
        )
    for pid, (src, entry) in sorted((sweep_msl or {}).items()):
        entries.append(
            ShaderEntry(DOMAIN_SWEEP, BACKEND_MSL, pid, entry, src.encode("utf-8"))
        )
    for pid, words in sorted((dl_spv or {}).items()):
        entries.append(
            ShaderEntry(
                DOMAIN_DL, BACKEND_SPIRV, pid, "main", struct.pack(f"<{len(words)}I", *words)
            )
        )
    for pid, (src, entry) in sorted((dl_msl or {}).items()):
        entries.append(
            ShaderEntry(DOMAIN_DL, BACKEND_MSL, pid, entry, src.encode("utf-8"))
        )
    return entries


def _parse_dir_filename(path: Path) -> Optional[Tuple[int, int, int]]:
    stem = path.stem
    if stem.startswith("sweep_") and stem[6:].isdigit():
        domain = DOMAIN_SWEEP
        pid = int(stem[6:])
    elif stem.startswith("dl_") and stem[3:].isdigit():
        domain = DOMAIN_DL
        pid = int(stem[3:])
    else:
        return None
    if path.suffix == ".spv":
        return (domain, BACKEND_SPIRV, pid)
    if path.suffix == ".metal":
        return (domain, BACKEND_MSL, pid)
    return None


def collect_entries_from_dir(shader_dir: Path) -> List[ShaderEntry]:
    """Collect ``sweep_XX.{spv,metal}`` and ``dl_XX.{spv,metal}`` from a directory."""
    entries: List[ShaderEntry] = []
    for path in sorted(shader_dir.iterdir()):
        parsed = _parse_dir_filename(path)
        if parsed is None or not path.is_file():
            continue
        domain, backend, pid = parsed
        entry_name = "main" if backend == BACKEND_SPIRV else "main_"
        entries.append(ShaderEntry(domain, backend, pid, entry_name, path.read_bytes()))
    return entries


def _validate_entry_completeness(entries: Sequence[ShaderEntry]) -> None:
    keys = {e.sort_key for e in entries}
    if len(keys) != len(entries):
        raise ValueError("Duplicate (domain, backend, pid) entries detected")
    expected: List[Tuple[int, int, int]] = []
    for backend in (BACKEND_SPIRV, BACKEND_MSL):
        for pid in range(NUM_SWEEP_PIPELINES):
            expected.append((DOMAIN_SWEEP, backend, pid))
        for pid in range(NUM_DL_PIPELINES):
            expected.append((DOMAIN_DL, backend, pid))
    missing = sorted(set(expected) - keys)
    if missing:
        raise ValueError(f"Missing required shader archive entries: {missing[:8]}")


def _build_string_table(entries: Sequence[ShaderEntry]) -> Tuple[bytes, Dict[str, Tuple[int, int]]]:
    pool = bytearray()
    offsets: Dict[str, Tuple[int, int]] = {}
    for name in sorted({e.entry_name for e in entries}):
        encoded = name.encode("utf-8")
        offsets[name] = (len(pool), len(encoded))
        pool.extend(encoded)
        pool.append(0)
    while len(pool) % 4 != 0:
        pool.append(0)
    return bytes(pool), offsets


def _write_bytes_atomic(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="wb",
        dir=dest.parent,
        prefix=f".{dest.name}.",
        suffix=".tmp",
        delete=False,
    ) as tf:
        tmp_path = Path(tf.name)
        tf.write(data)
    try:
        tmp_path.replace(dest)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected paths.
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def pack_archive(
    entries: Sequence[ShaderEntry],
    out_path: Path,
    *,
    require_complete: bool = True,
) -> ArchiveStats:
    """Serialize and zlib-compress ``entries`` atomically into ``out_path``."""
    ordered = sorted(entries, key=lambda e: e.sort_key)
    if require_complete:
        _validate_entry_completeness(ordered)

    string_pool, str_offsets = _build_string_table(ordered)
    toc_offset = HEADER_STRUCT.size
    payload_base = toc_offset + ENTRY_STRUCT.size * len(ordered) + len(string_pool)

    compressed_blobs: List[bytes] = []
    toc_bytes = bytearray()
    cur_offset = payload_base
    total_uncompressed = 0
    total_compressed = 0

    for entry in ordered:
        comp = zlib.compress(entry.payload, level=9)
        crc = zlib.crc32(entry.payload) & 0xFFFFFFFF
        name_off, name_len = str_offsets[entry.entry_name]
        toc_bytes.extend(
            ENTRY_STRUCT.pack(
                entry.domain,
                entry.backend,
                0,
                entry.pid,
                name_off,
                name_len,
                len(entry.payload),
                len(comp),
                crc,
                0,
                cur_offset,
            )
        )
        compressed_blobs.append(comp)
        pad = (-len(comp)) & 3
        if pad:
            compressed_blobs.append(b"\x00" * pad)
        cur_offset += len(comp) + pad
        total_uncompressed += len(entry.payload)
        total_compressed += len(comp)

    header = HEADER_STRUCT.pack(
        ARCHIVE_MAGIC, ARCHIVE_VERSION, ARCHIVE_FLAGS, len(ordered), len(string_pool)
    )
    archive_bytes = b"".join([header, bytes(toc_bytes), string_pool, *compressed_blobs])
    _write_bytes_atomic(out_path, archive_bytes)

    return ArchiveStats(
        entry_count=len(ordered),
        uncompressed_bytes=total_uncompressed,
        compressed_bytes=total_compressed,
        archive_bytes=len(archive_bytes),
    )


def _read_entry_name(string_pool: bytes, name_off: int, name_len: int) -> str:
    if name_off + name_len > len(string_pool):
        raise ValueError("Archive string table offset out of bounds")
    return string_pool[name_off : name_off + name_len].decode("utf-8")


def _verify_single_entry(
    raw: bytes,
    string_pool: bytes,
    rec: Tuple[int, ...],
    expected_map: Optional[Dict[Tuple[int, int, int], ShaderEntry]],
) -> Tuple[int, int]:
    (
        domain,
        backend,
        _res0,
        pid,
        name_off,
        name_len,
        uncomp_sz,
        comp_sz,
        crc,
        _res1,
        data_off,
    ) = rec
    entry_name = _read_entry_name(string_pool, name_off, name_len)
    if data_off + comp_sz > len(raw):
        raise ValueError(f"Entry ({domain},{backend},{pid}) payload out of bounds")
    decompressed = zlib.decompress(raw[data_off : data_off + comp_sz])
    if len(decompressed) != uncomp_sz:
        raise ValueError(
            f"Entry ({domain},{backend},{pid}) size mismatch: {len(decompressed)} != {uncomp_sz}"
        )
    if (zlib.crc32(decompressed) & 0xFFFFFFFF) != crc:
        raise ValueError(f"Entry ({domain},{backend},{pid}) CRC32 mismatch")
    if expected_map is not None:
        exp = expected_map.get((domain, backend, pid))
        if exp is None or exp.payload != decompressed or exp.entry_name != entry_name:
            raise ValueError(f"Entry ({domain},{backend},{pid}) round-trip mismatch")
    return uncomp_sz, comp_sz


def read_archive_entries(archive_path: Path) -> List[ShaderEntry]:
    """Read and decompress all entries from an existing ``tvb_gpu_shaders.bin``."""
    raw = archive_path.read_bytes()
    magic, version, _flags, count, strings_bytes = HEADER_STRUCT.unpack_from(raw, 0)
    if magic != ARCHIVE_MAGIC or version != ARCHIVE_VERSION:
        raise ValueError(f"Invalid shader archive header in {archive_path}")
    toc_end = HEADER_STRUCT.size + count * ENTRY_STRUCT.size
    string_pool = raw[toc_end : toc_end + strings_bytes]
    out: List[ShaderEntry] = []
    for idx in range(count):
        rec = ENTRY_STRUCT.unpack_from(raw, HEADER_STRUCT.size + idx * ENTRY_STRUCT.size)
        domain, backend, _, pid, name_off, name_len, _, comp_sz, crc, _, data_off = rec
        name = _read_entry_name(string_pool, name_off, name_len)
        payload = zlib.decompress(raw[data_off : data_off + comp_sz])
        if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
            raise ValueError(f"CRC32 mismatch in {archive_path} for ({domain},{backend},{pid})")
        out.append(ShaderEntry(domain, backend, pid, name, payload))
    return out


def verify_archive(
    archive_path: Path, expected_entries: Optional[Sequence[ShaderEntry]] = None
) -> ArchiveStats:
    """Re-read and decompress every entry in ``archive_path``, verifying CRC32 and payload."""
    raw = archive_path.read_bytes()  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected paths.
    if len(raw) < HEADER_STRUCT.size:
        raise ValueError(f"Truncated shader archive header: {archive_path}")
    magic, version, _flags, count, strings_bytes = HEADER_STRUCT.unpack_from(raw, 0)
    if magic != ARCHIVE_MAGIC:
        raise ValueError(f"Unexpected archive magic {magic!r}")
    if version != ARCHIVE_VERSION:
        raise ValueError(f"Unsupported archive version {version}")

    toc_end = HEADER_STRUCT.size + count * ENTRY_STRUCT.size
    if toc_end + strings_bytes > len(raw):
        raise ValueError("Truncated archive TOC or string pool")
    string_pool = raw[toc_end : toc_end + strings_bytes]

    expected_map = (
        {e.sort_key: e for e in expected_entries} if expected_entries is not None else None
    )
    if expected_map is not None and len(expected_map) != count:
        raise ValueError(f"Archive entry count {count} != expected {len(expected_map)}")

    total_uncomp = 0
    total_comp = 0
    for idx in range(count):
        rec = ENTRY_STRUCT.unpack_from(raw, HEADER_STRUCT.size + idx * ENTRY_STRUCT.size)
        u_sz, c_sz = _verify_single_entry(raw, string_pool, rec, expected_map)
        total_uncomp += u_sz
        total_comp += c_sz

    return ArchiveStats(count, total_uncomp, total_comp, len(raw))


def _default_paths() -> Tuple[Path, Path]:
    cpp_dir = Path(__file__).resolve().parents[1]
    tvb_lib_dir = cpp_dir.parent
    src_dir = cpp_dir / "src"
    out_bin = tvb_lib_dir / "tvb" / "simulator" / "backend" / "cpp" / "shaders_wgsl" / "tvb_gpu_shaders.bin"
    return src_dir, out_bin


def _collect_for_args(args: argparse.Namespace, default_src: Path) -> List[ShaderEntry]:
    if args.from_dir:
        return collect_entries_from_dir(Path(args.from_dir))
    src_dir = Path(args.src_dir) if args.src_dir else default_src
    return collect_entries_from_cpp(src_dir)


def main(argv: Optional[Iterable[str]] = None) -> int:
    """CLI entrypoint for packing and verifying ``tvb_gpu_shaders.bin``."""
    default_src, default_out = _default_paths()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-dir", default=str(default_src), help="Directory containing the 4 generated .cpp blobs")
    parser.add_argument("--from-dir", default="", help="Optional directory containing sweep_XX/dl_XX .spv/.metal files")
    parser.add_argument("--out", default=str(default_out), help="Output tvb_gpu_shaders.bin path")
    parser.add_argument("--verify-only", action="store_true", help="Verify an existing archive without rewriting")
    args = parser.parse_args(list(argv) if argv is not None else None)

    out_path = Path(args.out)
    if args.verify_only:
        stats = verify_archive(out_path)
    else:
        entries = _collect_for_args(args, default_src)
        pack_archive(entries, out_path, require_complete=True)
        stats = verify_archive(out_path, entries)

    ratio = (100.0 * stats.archive_bytes / stats.uncompressed_bytes) if stats.uncompressed_bytes else 0.0
    print(
        f"Verified {stats.entry_count} shaders in {out_path}: "
        f"uncompressed={stats.uncompressed_bytes} B ({stats.uncompressed_bytes / 1024:.1f} KiB), "
        f"compressed_payload={stats.compressed_bytes} B ({stats.compressed_bytes / 1024:.1f} KiB), "
        f"archive_total={stats.archive_bytes} B ({stats.archive_bytes / 1024:.1f} KiB, {ratio:.1f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
