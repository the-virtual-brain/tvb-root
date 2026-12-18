// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under the
// terms of the GNU General Public License as published by the Free Software Foundation,
// either version 3 of the License, or (at your option) any later version.
// This program is distributed in the hope that it will be useful, but WITHOUT ANY
// WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
// PARTICULAR PURPOSE.  See the GNU General Public License for more details.
// You should have received a copy of the GNU General Public License along with this
// program.  If not, see <http://www.gnu.org/licenses/>.
//
// CITATION:
// When using The Virtual Brain for scientific publications, please cite it as explained here:
// https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE 1
#endif

#include "tvb/gpu/shader_archive.hpp"

#include "tvb/gpu/tvb_dl_metal_msl.hpp"
#include "tvb/gpu/tvb_dl_vk_spv.hpp"
#include "tvb/gpu/tvb_sweep_metal_msl.hpp"
#include "tvb/gpu/tvb_sweep_vk_spv.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif !defined(__EMSCRIPTEN__)
#include <dlfcn.h>
#include <sys/stat.h>
#else
#include <sys/stat.h>
#endif

namespace tvb::gpu {
namespace {

inline constexpr char kArchiveMagic[8] = {'T', 'V', 'B', 'S', 'H', 'D', 'R', '1'};
inline constexpr size_t kHeaderBytes = 24u;
inline constexpr size_t kEntryBytes = 40u;

inline uint16_t read_u16_le(const uint8_t *p) noexcept {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t *p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t read_u64_le(const uint8_t *p) noexcept {
  return static_cast<uint64_t>(read_u32_le(p)) |
         (static_cast<uint64_t>(read_u32_le(p + 4)) << 32);
}

inline uint32_t read_u32_be(const uint8_t *p) noexcept {
  return (static_cast<uint32_t>(p[0]) << 24) |
         (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

inline uint64_t entry_key(ShaderDomain domain, ShaderBackend backend,
                          uint32_t pid) noexcept {
  return (static_cast<uint64_t>(static_cast<uint8_t>(domain)) << 40) |
         (static_cast<uint64_t>(static_cast<uint8_t>(backend)) << 32) |
         static_cast<uint64_t>(pid);
}

bool is_regular_file(const std::string &path) noexcept {
  if (path.empty()) return false;
#if defined(_WIN32)
  const DWORD attrs = GetFileAttributesA(path.c_str());
  return attrs != INVALID_FILE_ATTRIBUTES &&
         (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
#else
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return false;
  return S_ISREG(st.st_mode);
#endif
}

bool is_directory(const std::string &path) noexcept {
  if (path.empty()) return false;
#if defined(_WIN32)
  const DWORD attrs = GetFileAttributesA(path.c_str());
  return attrs != INVALID_FILE_ATTRIBUTES &&
         (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0;
#else
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) return false;
  return S_ISDIR(st.st_mode);
#endif
}

std::string parent_dir(const std::string &path) {
  const size_t pos = path.find_last_of("/\\");
  if (pos == std::string::npos) return "";
  if (pos == 0u) return path.substr(0u, 1u);
  return path.substr(0u, pos);
}

std::string join_path(const std::string &base, const char *rel) {
  if (base.empty()) return std::string(rel);
  const char back = base.back();
  if (back == '/' || back == '\\') return base + rel;
  return base + "/" + rel;
}

std::string current_module_dir() {
#if defined(_WIN32)
  HMODULE mod = nullptr;
  if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCSTR>(&current_module_dir),
                          &mod) ||
      mod == nullptr) {
    return "";
  }
  char buf[MAX_PATH]{};
  const DWORD n = GetModuleFileNameA(mod, buf, MAX_PATH);
  if (n == 0u || n >= MAX_PATH) return "";
  return parent_dir(std::string(buf, n));
#elif !defined(__EMSCRIPTEN__)
  Dl_info info{};
  if (::dladdr(reinterpret_cast<const void *>(&current_module_dir), &info) ==
          0 ||
      info.dli_fname == nullptr || info.dli_fname[0] == '\0') {
    return "";
  }
  return parent_dir(std::string(info.dli_fname));
#else
  return "";
#endif
}

std::string probe_module_relative_archive(const std::string &mod_dir) {
  if (mod_dir.empty()) return "";
  const char *const candidates[] = {
      "shaders_wgsl/tvb_gpu_shaders.bin",
      "../share/tvb/tvb_gpu_shaders.bin",
      "tvb_gpu_shaders.bin",
  };
  for (const char *rel : candidates) {
    std::string cand = join_path(mod_dir, rel);
    if (is_regular_file(cand)) return cand;
  }
  return "";
}

// ---------------------------------------------------------------------------
// Self-contained RFC-1950 / RFC-1951 DEFLATE decompressor
// ---------------------------------------------------------------------------

struct BitReader {
  const uint8_t *data = nullptr;
  size_t pos = 0u;
  size_t end = 0u;
  uint64_t bitbuf = 0u;
  int bitcnt = 0;

  void fill_available() noexcept {
    while (bitcnt <= 56 && pos < end) {
      bitbuf |= static_cast<uint64_t>(data[pos++]) << bitcnt;
      bitcnt += 8;
    }
  }

  uint32_t read_bits(int n) {
    if (n == 0) return 0u;
    if (bitcnt < n) fill_available();
    if (bitcnt < n) {
      throw std::runtime_error("Truncated DEFLATE bitstream");
    }
    const uint32_t val =
        static_cast<uint32_t>(bitbuf & ((1ULL << n) - 1ULL));
    bitbuf >>= n;
    bitcnt -= n;
    return val;
  }

  int read_bit() {
    if (bitcnt == 0) fill_available();
    if (bitcnt == 0) {
      throw std::runtime_error("Truncated DEFLATE bitstream");
    }
    const int bit = static_cast<int>(bitbuf & 1ULL);
    bitbuf >>= 1;
    --bitcnt;
    return bit;
  }

  void align_to_byte() noexcept {
    const int discard = bitcnt & 7;
    bitbuf >>= discard;
    bitcnt -= discard;
    // Rewind any whole unread bytes that fill_available() preloaded.
    const size_t whole_bytes = static_cast<size_t>(bitcnt / 8);
    pos -= whole_bytes;
    bitbuf = 0u;
    bitcnt = 0;
  }

  size_t aligned_byte_pos() const noexcept {
    return pos - static_cast<size_t>(bitcnt / 8);
  }
};

struct HuffmanTable {
  static constexpr int kMaxBits = 15;
  static constexpr int kMaxSyms = 288;

  std::array<uint16_t, kMaxBits + 1> count{};
  std::array<uint16_t, kMaxSyms> symbol{};

  void build(const uint8_t *lengths, int num_syms) {
    count.fill(0u);
    for (int i = 0; i < num_syms; ++i) {
      if (lengths[i] > kMaxBits) {
        throw std::runtime_error("Huffman code length exceeds 15 bits");
      }
      ++count[lengths[i]];
    }
    if (count[0] == static_cast<uint16_t>(num_syms)) {
      return;  // Empty tree (valid for unused distance alphabet).
    }
    int left = 1;
    for (int len = 1; len <= kMaxBits; ++len) {
      left <<= 1;
      left -= static_cast<int>(count[len]);
      if (left < 0) {
        throw std::runtime_error("Oversubscribed Huffman tree in DEFLATE");
      }
    }
    std::array<uint16_t, kMaxBits + 1> offs{};
    for (int len = 1; len < kMaxBits; ++len) {
      offs[len + 1] = static_cast<uint16_t>(offs[len] + count[len]);
    }
    for (int sym = 0; sym < num_syms; ++sym) {
      const uint8_t l = lengths[sym];
      if (l != 0u) {
        symbol[offs[l]++] = static_cast<uint16_t>(sym);
      }
    }
  }

  int decode(BitReader &br) const {
    int code = 0;
    int first = 0;
    int index = 0;
    for (int len = 1; len <= kMaxBits; ++len) {
      code |= br.read_bit();
      const int c = static_cast<int>(count[len]);
      if (code - c < first) {
        return static_cast<int>(symbol[index + (code - first)]);
      }
      index += c;
      first += c;
      first <<= 1;
      code <<= 1;
    }
    throw std::runtime_error("Invalid Huffman code in DEFLATE stream");
  }
};

struct FixedHuffmanTables {
  HuffmanTable litlen;
  HuffmanTable dist;

  FixedHuffmanTables() {
    std::array<uint8_t, 288> ll_lens{};
    for (int i = 0; i <= 143; ++i) ll_lens[i] = 8u;
    for (int i = 144; i <= 255; ++i) ll_lens[i] = 9u;
    for (int i = 256; i <= 279; ++i) ll_lens[i] = 7u;
    for (int i = 280; i <= 287; ++i) ll_lens[i] = 8u;
    litlen.build(ll_lens.data(), static_cast<int>(ll_lens.size()));

    std::array<uint8_t, 32> d_lens{};
    d_lens.fill(5u);
    dist.build(d_lens.data(), static_cast<int>(d_lens.size()));
  }
};

const FixedHuffmanTables &fixed_huffman_tables() {
  static const FixedHuffmanTables tables;
  return tables;
}

void build_dynamic_tables(BitReader &br, HuffmanTable &litlen_out,
                          HuffmanTable &dist_out) {
  static constexpr uint8_t kCodeLenOrder[19] = {
      16u, 17u, 18u, 0u, 8u, 7u, 9u, 6u, 10u, 5u,
      11u, 4u, 12u, 3u, 13u, 2u, 14u, 1u, 15u};

  const int hlit = static_cast<int>(br.read_bits(5)) + 257;
  const int hdist = static_cast<int>(br.read_bits(5)) + 1;
  const int hclen = static_cast<int>(br.read_bits(4)) + 4;
  if (hlit > 286 || hdist > 32) {
    throw std::runtime_error("Invalid dynamic Huffman header counts");
  }

  std::array<uint8_t, 19> cl_lens{};
  for (int i = 0; i < hclen; ++i) {
    cl_lens[kCodeLenOrder[i]] = static_cast<uint8_t>(br.read_bits(3));
  }
  HuffmanTable cl_table;
  cl_table.build(cl_lens.data(), 19);

  std::array<uint8_t, 286 + 32> lens{};
  const int total = hlit + hdist;
  int idx = 0;
  while (idx < total) {
    const int sym = cl_table.decode(br);
    if (sym < 16) {
      lens[idx++] = static_cast<uint8_t>(sym);
      continue;
    }
    uint8_t val = 0u;
    int rep = 0;
    if (sym == 16) {
      if (idx == 0) {
        throw std::runtime_error("DEFLATE RLE code 16 at start of lengths");
      }
      val = lens[idx - 1];
      rep = 3 + static_cast<int>(br.read_bits(2));
    } else if (sym == 17) {
      rep = 3 + static_cast<int>(br.read_bits(3));
    } else if (sym == 18) {
      rep = 11 + static_cast<int>(br.read_bits(7));
    } else {
      throw std::runtime_error("Invalid code-length symbol in DEFLATE");
    }
    if (idx + rep > total) {
      throw std::runtime_error("DEFLATE code-length repeat exceeds alphabet");
    }
    for (int k = 0; k < rep; ++k) {
      lens[idx++] = val;
    }
  }
  if (lens[256] == 0u) {
    throw std::runtime_error("DEFLATE block missing end-of-block symbol 256");
  }
  litlen_out.build(lens.data(), hlit);
  dist_out.build(lens.data() + hlit, hdist);
}

void inflate_huffman_block(BitReader &br, const HuffmanTable &litlen,
                           const HuffmanTable &dist_tbl,
                           std::vector<uint8_t> &out, size_t max_out,
                           bool enforce_max) {
  static constexpr uint16_t kLenBase[29] = {
      3u,  4u,  5u,  6u,  7u,  8u,  9u,  10u, 11u,  13u,
      15u, 17u, 19u, 23u, 27u, 31u, 35u, 43u, 51u,  59u,
      67u, 83u, 99u, 115u, 131u, 163u, 195u, 227u, 258u};
  static constexpr uint8_t kLenExtra[29] = {
      0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, 1u, 2u, 2u, 2u,
      2u, 3u, 3u, 3u, 3u, 4u, 4u, 4u, 4u, 5u, 5u, 5u, 5u, 0u};
  static constexpr uint16_t kDistBase[30] = {
      1u,    2u,    3u,    4u,     5u,     7u,     9u,     13u,
      17u,   25u,   33u,   49u,    65u,    97u,    129u,   193u,
      257u,  385u,  513u,  769u,   1025u,  1537u,  2049u,  3073u,
      4097u, 6145u, 8193u, 12289u, 16385u, 24577u};
  static constexpr uint8_t kDistExtra[30] = {
      0u, 0u, 0u, 0u, 1u, 1u, 2u, 2u,  3u,  3u,  4u,  4u,  5u,  5u,  6u,
      6u, 7u, 7u, 8u, 8u, 9u, 9u, 10u, 10u, 11u, 11u, 12u, 12u, 13u, 13u};

  while (true) {
    const int sym = litlen.decode(br);
    if (sym < 256) {
      if (enforce_max && out.size() >= max_out) {
        throw std::runtime_error("DEFLATE output exceeds expected size");
      }
      out.push_back(static_cast<uint8_t>(sym));
      continue;
    }
    if (sym == 256) {
      break;
    }
    if (sym > 285) {
      throw std::runtime_error("Invalid literal/length symbol in DEFLATE");
    }
    const int li = sym - 257;
    const size_t length =
        static_cast<size_t>(kLenBase[li]) + br.read_bits(kLenExtra[li]);
    const int dsym = dist_tbl.decode(br);
    if (dsym >= 30) {
      throw std::runtime_error("Invalid distance symbol in DEFLATE");
    }
    const size_t distance =
        static_cast<size_t>(kDistBase[dsym]) + br.read_bits(kDistExtra[dsym]);
    if (distance == 0u || distance > out.size()) {
      throw std::runtime_error("Invalid DEFLATE back-reference distance");
    }
    if (enforce_max &&
        (length > max_out || out.size() > max_out - length)) {
      throw std::runtime_error("DEFLATE back-reference exceeds expected size");
    }
    const size_t base_size = out.size();
    out.resize(base_size + length);
    for (size_t i = 0u; i < length; ++i) {
      out[base_size + i] = out[base_size + i - distance];
    }
  }
}

void inflate_stored_block(BitReader &br, std::vector<uint8_t> &out,
                          size_t max_out, bool enforce_max) {
  br.align_to_byte();
  if (br.pos + 4u > br.end) {
    throw std::runtime_error("Truncated DEFLATE stored block header");
  }
  const uint16_t len = read_u16_le(br.data + br.pos);
  const uint16_t nlen = read_u16_le(br.data + br.pos + 2u);
  br.pos += 4u;
  if ((len ^ nlen) != 0xFFFFu) {
    throw std::runtime_error("Corrupt DEFLATE stored block length complement");
  }
  if (len > br.end - br.pos) {
    throw std::runtime_error("Truncated DEFLATE stored block payload");
  }
  if (enforce_max &&
      (static_cast<size_t>(len) > max_out ||
       out.size() > max_out - static_cast<size_t>(len))) {
    throw std::runtime_error("DEFLATE stored block exceeds expected size");
  }
  const size_t old_sz = out.size();
  out.resize(old_sz + len);
  if (len > 0u) {
    std::memcpy(out.data() + old_sz, br.data + br.pos, len);
    br.pos += len;
  }
}

// ---------------------------------------------------------------------------
// Default singleton state & internal archive structures
// ---------------------------------------------------------------------------

struct DefaultArchiveState {
  std::mutex mu;
  uint64_t generation = 0u;
  std::string path_override;
  std::shared_ptr<ShaderArchive> archive;
  // Retain retired default archives for process lifetime so raw-span
  // compatibility wrappers never return dangling pointers after
  // set_default_path().
  std::vector<std::shared_ptr<ShaderArchive>> retired_archives;
  bool attempted = false;
};

DefaultArchiveState &default_state() {
  static DefaultArchiveState *state = new DefaultArchiveState();
  return *state;
}

struct EntrySlot {
  ShaderDomain domain = ShaderDomain::Sweep;
  ShaderBackend backend = ShaderBackend::SpirV;
  uint32_t pid = 0u;
  std::string entry_name;
  uint32_t uncompressed_bytes = 0u;
  uint32_t compressed_bytes = 0u;
  uint32_t crc32 = 0u;
  uint64_t data_offset = 0u;

  bool inflated = false;
  std::vector<uint32_t> spv_words;
  std::string msl_src;
};

std::string resolve_archive_path_with_override(
    const std::string &override_path) {
  if (!override_path.empty()) {
    return override_path;
  }

  if (const char *env = std::getenv("TVB_GPU_SHADER_ARCHIVE")) {
    if (env[0] != '\0') {
      std::string env_path(env);
      if (is_directory(env_path)) {
        return join_path(env_path, "tvb_gpu_shaders.bin");
      }
      return env_path;
    }
  }

  const std::string mod_dir = current_module_dir();
  if (std::string found = probe_module_relative_archive(mod_dir);
      !found.empty()) {
    return found;
  }

#ifdef TVB_GPU_SHADER_ARCHIVE_INSTALL_PATH
  {
    const std::string inst(TVB_GPU_SHADER_ARCHIVE_INSTALL_PATH);
    if (is_regular_file(inst)) return inst;
  }
#endif

#ifdef TVB_GPU_SHADER_ARCHIVE_FALLBACK_PATH
  {
    const std::string fb(TVB_GPU_SHADER_ARCHIVE_FALLBACK_PATH);
    if (is_regular_file(fb)) return fb;
  }
#endif

  const char *const cwd_probes[] = {
      "tvb_gpu_shaders.bin",
      "shaders_wgsl/tvb_gpu_shaders.bin",
      "tvb/simulator/backend/cpp/shaders_wgsl/tvb_gpu_shaders.bin",
      "tvb_library/tvb/simulator/backend/cpp/shaders_wgsl/tvb_gpu_shaders.bin",
  };
  for (const char *probe : cwd_probes) {
    if (is_regular_file(probe)) return std::string(probe);
  }
  return "";
}

}  // namespace

struct ShaderArchive::Impl {
  std::mutex mu;
  bool loaded = false;
  std::string path;
  std::vector<uint8_t> archive_bytes;
  std::vector<EntrySlot> slots;
  std::array<int32_t, kNumSweepPipelines> sweep_spv_idx{};
  std::array<int32_t, kNumSweepPipelines> sweep_msl_idx{};
  std::array<int32_t, kNumDlPipelines> dl_spv_idx{};
  std::array<int32_t, kNumDlPipelines> dl_msl_idx{};
  std::unordered_map<uint64_t, size_t> extra_idx;

  Impl() {
    sweep_spv_idx.fill(-1);
    sweep_msl_idx.fill(-1);
    dl_spv_idx.fill(-1);
    dl_msl_idx.fill(-1);
  }

  int32_t find_slot_index(ShaderDomain domain, ShaderBackend backend,
                          uint32_t pid) const noexcept {
    if (domain == ShaderDomain::Sweep && pid < kNumSweepPipelines) {
      return (backend == ShaderBackend::SpirV) ? sweep_spv_idx[pid]
                                               : sweep_msl_idx[pid];
    }
    if (domain == ShaderDomain::Dl && pid < kNumDlPipelines) {
      return (backend == ShaderBackend::SpirV) ? dl_spv_idx[pid]
                                               : dl_msl_idx[pid];
    }
    const auto it = extra_idx.find(entry_key(domain, backend, pid));
    return (it != extra_idx.end()) ? static_cast<int32_t>(it->second) : -1;
  }

  void parse_archive_from(std::string src_path, std::vector<uint8_t> src_bytes) {
    std::vector<EntrySlot> next_slots;
    std::array<int32_t, kNumSweepPipelines> next_sweep_spv{};
    std::array<int32_t, kNumSweepPipelines> next_sweep_msl{};
    std::array<int32_t, kNumDlPipelines> next_dl_spv{};
    std::array<int32_t, kNumDlPipelines> next_dl_msl{};
    next_sweep_spv.fill(-1);
    next_sweep_msl.fill(-1);
    next_dl_spv.fill(-1);
    next_dl_msl.fill(-1);
    std::unordered_map<uint64_t, size_t> next_extra;

    const size_t total_sz = src_bytes.size();
    const uint8_t *raw = src_bytes.data();
    if (total_sz < kHeaderBytes) {
      throw std::runtime_error("Shader archive truncated before header");
    }
    if (std::memcmp(raw, kArchiveMagic, sizeof(kArchiveMagic)) != 0) {
      throw std::runtime_error("Invalid shader archive magic (expected TVBSHDR1)");
    }
    const uint32_t version = read_u32_le(raw + 8u);
    if (version != kFormatVersion) {
      throw std::runtime_error("Unsupported shader archive version " +
                               std::to_string(version));
    }
    // raw + 12u: reserved flags
    const uint32_t count = read_u32_le(raw + 16u);
    const uint32_t strings_bytes = read_u32_le(raw + 20u);

    if (static_cast<size_t>(count) > (total_sz - kHeaderBytes) / kEntryBytes) {
      throw std::runtime_error("Shader archive TOC overflows file size");
    }
    const size_t toc_end = kHeaderBytes + static_cast<size_t>(count) * kEntryBytes;
    if (static_cast<size_t>(strings_bytes) > total_sz - toc_end) {
      throw std::runtime_error("Shader archive string pool overflows file size");
    }
    const size_t payload_base = toc_end + static_cast<size_t>(strings_bytes);
    const char *str_pool = reinterpret_cast<const char *>(raw + toc_end);

    next_slots.reserve(count);
    for (uint32_t i = 0u; i < count; ++i) {
      const uint8_t *rec = raw + kHeaderBytes + static_cast<size_t>(i) * kEntryBytes;
      const uint8_t dom_raw = rec[0];
      const uint8_t bak_raw = rec[1];
      if (dom_raw > 1u || bak_raw > 1u) {
        throw std::runtime_error("Invalid domain/backend in shader archive TOC");
      }
      EntrySlot slot;
      slot.domain = static_cast<ShaderDomain>(dom_raw);
      slot.backend = static_cast<ShaderBackend>(bak_raw);
      slot.pid = read_u32_le(rec + 4u);
      const uint32_t name_off = read_u32_le(rec + 8u);
      const uint32_t name_len = read_u32_le(rec + 12u);
      slot.uncompressed_bytes = read_u32_le(rec + 16u);
      slot.compressed_bytes = read_u32_le(rec + 20u);
      slot.crc32 = read_u32_le(rec + 24u);
      slot.data_offset = read_u64_le(rec + 32u);

      if (name_off > strings_bytes || name_len > strings_bytes - name_off) {
        throw std::runtime_error("Shader archive entry name out of bounds");
      }
      slot.entry_name.assign(str_pool + name_off, name_len);

      if (slot.data_offset < payload_base || slot.data_offset > total_sz ||
          static_cast<uint64_t>(slot.compressed_bytes) >
              total_sz - slot.data_offset) {
        throw std::runtime_error("Shader archive payload offset out of bounds");
      }
      if (slot.backend == ShaderBackend::SpirV &&
          ((slot.uncompressed_bytes % 4u) != 0u ||
           slot.uncompressed_bytes < 20u)) {
        throw std::runtime_error("Invalid SPIR-V byte size in shader archive");
      }

      const size_t idx = next_slots.size();
      if (slot.domain == ShaderDomain::Sweep && slot.pid < kNumSweepPipelines) {
        auto &arr = (slot.backend == ShaderBackend::SpirV) ? next_sweep_spv
                                                           : next_sweep_msl;
        if (arr[slot.pid] >= 0) {
          throw std::runtime_error("Duplicate sweep shader entry in archive");
        }
        arr[slot.pid] = static_cast<int32_t>(idx);
      } else if (slot.domain == ShaderDomain::Dl && slot.pid < kNumDlPipelines) {
        auto &arr = (slot.backend == ShaderBackend::SpirV) ? next_dl_spv
                                                           : next_dl_msl;
        if (arr[slot.pid] >= 0) {
          throw std::runtime_error("Duplicate DL shader entry in archive");
        }
        arr[slot.pid] = static_cast<int32_t>(idx);
      } else {
        const uint64_t key = entry_key(slot.domain, slot.backend, slot.pid);
        if (!next_extra.emplace(key, idx).second) {
          throw std::runtime_error("Duplicate extended shader entry in archive");
        }
      }
      next_slots.push_back(std::move(slot));
    }

    path = std::move(src_path);
    archive_bytes = std::move(src_bytes);
    slots = std::move(next_slots);
    sweep_spv_idx = next_sweep_spv;
    sweep_msl_idx = next_sweep_msl;
    dl_spv_idx = next_dl_spv;
    dl_msl_idx = next_dl_msl;
    extra_idx = std::move(next_extra);
    loaded = true;
  }

  EntrySlot *inflate_slot_locked(ShaderDomain domain, ShaderBackend backend,
                                 uint32_t pid) {
    if (!loaded) return nullptr;
    const int32_t idx = find_slot_index(domain, backend, pid);
    if (idx < 0) return nullptr;

    EntrySlot &slot = slots[static_cast<size_t>(idx)];
    if (!slot.inflated) {
      const uint8_t *comp_ptr =
          archive_bytes.data() + static_cast<size_t>(slot.data_offset);
      std::vector<uint8_t> raw_out = ShaderArchive::inflate_zlib(
          comp_ptr, static_cast<size_t>(slot.compressed_bytes),
          static_cast<size_t>(slot.uncompressed_bytes),
          /*check_expected_size=*/true);
      const uint32_t actual_crc =
          ShaderArchive::crc32(raw_out.data(), raw_out.size());
      if (actual_crc != slot.crc32) {
        throw std::runtime_error(
            "CRC32 verification failed for shader archive entry pid " +
            std::to_string(pid));
      }
      if (backend == ShaderBackend::SpirV) {
        if ((raw_out.size() % 4u) != 0u) {
          throw std::runtime_error("Inflated SPIR-V size not 4-byte aligned");
        }
        const size_t n_words = raw_out.size() / 4u;
        slot.spv_words.resize(n_words);
        for (size_t w = 0u; w < n_words; ++w) {
          slot.spv_words[w] = read_u32_le(raw_out.data() + w * 4u);
        }
      } else {
        slot.msl_src.assign(reinterpret_cast<const char *>(raw_out.data()),
                            raw_out.size());
      }
      slot.inflated = true;
    }
    return &slot;
  }
};

ShaderArchive::ShaderArchive() : impl_(std::make_unique<Impl>()) {}

ShaderArchive::~ShaderArchive() = default;

std::shared_ptr<ShaderArchive> ShaderArchive::from_file(const std::string &path) {
  auto arch = std::make_shared<ShaderArchive>();
  arch->open(path);
  return arch;
}

std::shared_ptr<ShaderArchive> ShaderArchive::from_memory(const uint8_t *data,
                                                          size_t size) {
  auto arch = std::make_shared<ShaderArchive>();
  arch->load_from_memory(data, size);
  return arch;
}

std::shared_ptr<ShaderArchive> ShaderArchive::from_memory(
    std::vector<uint8_t> bytes) {
  auto arch = std::make_shared<ShaderArchive>();
  arch->load_from_memory(std::move(bytes));
  return arch;
}

void ShaderArchive::set_default_path(const std::string &path) {
  DefaultArchiveState &st = default_state();
  std::lock_guard<std::mutex> lk(st.mu);
  if (st.archive != nullptr) {
    st.retired_archives.push_back(std::move(st.archive));
  }
  ++st.generation;
  st.path_override = path;
  st.archive.reset();
  st.attempted = false;
}

std::string ShaderArchive::default_path_override() {
  DefaultArchiveState &st = default_state();
  std::lock_guard<std::mutex> lk(st.mu);
  return st.path_override;
}

std::string ShaderArchive::resolve_archive_path() {
  return resolve_archive_path_with_override(default_path_override());
}

std::shared_ptr<ShaderArchive> ShaderArchive::try_default_archive() noexcept {
  try {
    DefaultArchiveState &st = default_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.archive != nullptr) return st.archive;
    if (st.attempted) return nullptr;
    st.attempted = true;

    const std::string path =
        resolve_archive_path_with_override(st.path_override);
    if (path.empty() || !is_regular_file(path)) {
      return nullptr;
    }
    st.archive = ShaderArchive::from_file(path);
    return st.archive;
  } catch (...) {
    return nullptr;
  }
}

std::shared_ptr<ShaderArchive> ShaderArchive::default_archive_shared() {
  DefaultArchiveState &st = default_state();
  while (true) {
    uint64_t gen = 0u;
    std::string override_path;
    {
      std::lock_guard<std::mutex> lk(st.mu);
      if (st.archive != nullptr) return st.archive;
      gen = st.generation;
      override_path = st.path_override;
    }
    const std::string path = resolve_archive_path_with_override(override_path);
    if (path.empty()) {
      throw std::runtime_error(
          "Could not locate tvb_gpu_shaders.bin (set TVB_GPU_SHADER_ARCHIVE or "
          "ShaderArchive::set_default_path)");
    }
    auto loaded = ShaderArchive::from_file(path);
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.generation != gen) {
      continue;
    }
    if (st.archive == nullptr) {
      st.archive = std::move(loaded);
      st.attempted = true;
    }
    return st.archive;
  }
}

ShaderArchive &ShaderArchive::default_archive() {
  return *default_archive_shared();
}

void ShaderArchive::open(const std::string &path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open shader archive: " + path);
  }
  const std::streamoff fsize = ifs.tellg();
  if (fsize < 0 ||
      static_cast<uint64_t>(fsize) > std::numeric_limits<size_t>::max()) {
    throw std::runtime_error("Failed to determine shader archive size: " + path);
  }
  std::vector<uint8_t> bytes(static_cast<size_t>(fsize));
  ifs.seekg(0, std::ios::beg);
  if (fsize > 0 &&
      !ifs.read(reinterpret_cast<char *>(bytes.data()), fsize)) {
    throw std::runtime_error("Failed to read shader archive: " + path);
  }
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (impl_->loaded) {
    throw std::runtime_error("ShaderArchive is already loaded");
  }
  impl_->parse_archive_from(path, std::move(bytes));
}

void ShaderArchive::load_from_memory(const uint8_t *data, size_t size) {
  if (data == nullptr && size > 0u) {
    throw std::invalid_argument("Null buffer passed to ShaderArchive::load_from_memory");
  }
  std::vector<uint8_t> bytes(size);
  if (size > 0u) {
    std::memcpy(bytes.data(), data, size);
  }
  load_from_memory(std::move(bytes));
}

void ShaderArchive::load_from_memory(std::vector<uint8_t> bytes) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (impl_->loaded) {
    throw std::runtime_error("ShaderArchive is already loaded");
  }
  impl_->parse_archive_from("<memory>", std::move(bytes));
}

bool ShaderArchive::is_loaded() const noexcept {
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->loaded;
}

std::string ShaderArchive::archive_path() const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->path;
}

size_t ShaderArchive::entry_count() const noexcept {
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->slots.size();
}

bool ShaderArchive::has_entry(ShaderDomain domain, ShaderBackend backend,
                              uint32_t pid) const noexcept {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (!impl_->loaded) return false;
  return impl_->find_slot_index(domain, backend, pid) >= 0;
}

ArchiveSpvSpan ShaderArchive::lookup_sweep_spv(uint32_t pid) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  EntrySlot *slot =
      impl_->inflate_slot_locked(ShaderDomain::Sweep, ShaderBackend::SpirV, pid);
  if (slot == nullptr) return {};
  return ArchiveSpvSpan{slot->spv_words.data(), slot->spv_words.size()};
}

ArchiveMslSpan ShaderArchive::lookup_sweep_msl(uint32_t pid) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  EntrySlot *slot =
      impl_->inflate_slot_locked(ShaderDomain::Sweep, ShaderBackend::Msl, pid);
  if (slot == nullptr) return {};
  return ArchiveMslSpan{slot->msl_src.c_str(), slot->entry_name.c_str()};
}

ArchiveSpvSpan ShaderArchive::lookup_dl_spv(uint32_t pid) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  EntrySlot *slot =
      impl_->inflate_slot_locked(ShaderDomain::Dl, ShaderBackend::SpirV, pid);
  if (slot == nullptr) return {};
  return ArchiveSpvSpan{slot->spv_words.data(), slot->spv_words.size()};
}

ArchiveMslSpan ShaderArchive::lookup_dl_msl(uint32_t pid) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  EntrySlot *slot =
      impl_->inflate_slot_locked(ShaderDomain::Dl, ShaderBackend::Msl, pid);
  if (slot == nullptr) return {};
  return ArchiveMslSpan{slot->msl_src.c_str(), slot->entry_name.c_str()};
}

bool ShaderArchive::has_core_sweep_spv() const noexcept {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (!impl_->loaded) return false;
  for (uint32_t pid = 0u; pid < 18u; ++pid) {
    if (impl_->find_slot_index(ShaderDomain::Sweep, ShaderBackend::SpirV, pid) < 0) {
      return false;
    }
  }
  for (uint32_t pid = 49u; pid < kNumSweepPipelines; ++pid) {
    if (impl_->find_slot_index(ShaderDomain::Sweep, ShaderBackend::SpirV, pid) < 0) {
      return false;
    }
  }
  return true;
}

bool ShaderArchive::has_model_shader_spv(int model_id) const noexcept {
  const int32_t pid = tvb::sweep_vk::sweep_model_id_to_pid(model_id);
  if (pid < 0) return false;
  return has_entry(ShaderDomain::Sweep, ShaderBackend::SpirV,
                   static_cast<uint32_t>(pid));
}

bool ShaderArchive::has_core_sweep_msl() const noexcept {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (!impl_->loaded) return false;
  for (uint32_t pid = 0u; pid < 18u; ++pid) {
    if (impl_->find_slot_index(ShaderDomain::Sweep, ShaderBackend::Msl, pid) < 0) {
      return false;
    }
  }
  for (uint32_t pid = 49u; pid < kNumSweepPipelines; ++pid) {
    if (impl_->find_slot_index(ShaderDomain::Sweep, ShaderBackend::Msl, pid) < 0) {
      return false;
    }
  }
  return true;
}

bool ShaderArchive::has_model_shader_msl(int model_id) const noexcept {
  const int32_t pid = tvb::sweep_vk::sweep_model_id_to_pid(model_id);
  if (pid < 0) return false;
  return has_entry(ShaderDomain::Sweep, ShaderBackend::Msl,
                   static_cast<uint32_t>(pid));
}

bool ShaderArchive::has_all_dl_spv() const noexcept {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (!impl_->loaded) return false;
  for (uint32_t pid = 0u; pid < kNumDlPipelines; ++pid) {
    if (impl_->find_slot_index(ShaderDomain::Dl, ShaderBackend::SpirV, pid) < 0) {
      return false;
    }
  }
  return true;
}

bool ShaderArchive::has_all_dl_msl() const noexcept {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (!impl_->loaded) return false;
  for (uint32_t pid = 0u; pid < kNumDlPipelines; ++pid) {
    if (impl_->find_slot_index(ShaderDomain::Dl, ShaderBackend::Msl, pid) < 0) {
      return false;
    }
  }
  return true;
}

uint32_t ShaderArchive::crc32(const uint8_t *data, size_t len) noexcept {
  static const auto table = []() {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0u; i < 256u; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      }
      t[i] = c;
    }
    return t;
  }();

  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0u; i < len; ++i) {
    crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
  }
  return crc ^ 0xFFFFFFFFu;
}

uint32_t ShaderArchive::adler32(const uint8_t *data, size_t len) noexcept {
  static constexpr uint32_t kModAdler = 65521u;
  uint32_t s1 = 1u;
  uint32_t s2 = 0u;
  for (size_t i = 0u; i < len; ++i) {
    s1 = (s1 + data[i]) % kModAdler;
    s2 = (s2 + s1) % kModAdler;
  }
  return (s2 << 16) | s1;
}

std::vector<uint8_t> ShaderArchive::inflate_zlib(
    const uint8_t *src, size_t src_len, size_t expected_uncompressed_bytes,
    bool check_expected_size) {
  if (src == nullptr || src_len < 6u) {
    throw std::runtime_error("Truncated zlib stream");
  }
  const uint8_t cmf = src[0];
  const uint8_t flg = src[1];
  if (((static_cast<uint32_t>(cmf) << 8) | flg) % 31u != 0u) {
    throw std::runtime_error("Invalid zlib header checksum");
  }
  if ((cmf & 0x0Fu) != 8u || ((cmf >> 4) & 0x0Fu) > 7u) {
    throw std::runtime_error("Unsupported zlib compression method or window");
  }
  if ((flg & 0x20u) != 0u) {
    throw std::runtime_error("Unsupported zlib preset dictionary (FDICT=1)");
  }

  BitReader br;
  br.data = src;
  br.pos = 2u;
  br.end = src_len - 4u;

  std::vector<uint8_t> out;
  if (check_expected_size && expected_uncompressed_bytes > 0u) {
    const size_t cap = std::min<size_t>(expected_uncompressed_bytes,
                                        src_len * 64u + 4096u);
    out.reserve(cap);
  }

  uint32_t bfinal = 0u;
  do {
    bfinal = br.read_bits(1);
    const uint32_t btype = br.read_bits(2);
    if (btype == 0u) {
      inflate_stored_block(br, out, expected_uncompressed_bytes,
                           check_expected_size);
    } else if (btype == 1u) {
      const auto &fixed = fixed_huffman_tables();
      inflate_huffman_block(br, fixed.litlen, fixed.dist, out,
                            expected_uncompressed_bytes, check_expected_size);
    } else if (btype == 2u) {
      HuffmanTable dyn_ll;
      HuffmanTable dyn_dist;
      build_dynamic_tables(br, dyn_ll, dyn_dist);
      inflate_huffman_block(br, dyn_ll, dyn_dist, out,
                            expected_uncompressed_bytes, check_expected_size);
    } else {
      throw std::runtime_error("Reserved DEFLATE block type BTYPE=3");
    }
  } while (bfinal == 0u);

  if (br.aligned_byte_pos() != br.end) {
    throw std::runtime_error("DEFLATE stream length mismatch before trailer");
  }
  if (check_expected_size && out.size() != expected_uncompressed_bytes) {
    throw std::runtime_error("DEFLATE output size mismatch");
  }
  const uint32_t expected_adler = read_u32_be(src + br.end);
  const uint32_t actual_adler = adler32(out.data(), out.size());
  if (actual_adler != expected_adler) {
    throw std::runtime_error("zlib Adler-32 checksum mismatch");
  }
  return out;
}

}  // namespace tvb::gpu

// ---------------------------------------------------------------------------
// Compatibility lookup wrappers backed by ShaderArchive::default_archive()
// ---------------------------------------------------------------------------

#if !defined(__EMSCRIPTEN__)

namespace tvb::sweep_vk {

SpvSpan lookup_sweep_pid_spv(uint32_t pid) {
  auto arch = tvb::gpu::ShaderArchive::try_default_archive();
  if (arch == nullptr) return {};
  const auto span = arch->lookup_sweep_spv(pid);
  return SpvSpan{span.words, span.word_count};
}

bool has_model_shader_spv(int model_id) {
  auto arch = tvb::gpu::ShaderArchive::try_default_archive();
  return arch != nullptr && arch->has_model_shader_spv(model_id);
}

bool has_core_sweep_spv() {
  auto arch = tvb::gpu::ShaderArchive::try_default_archive();
  return arch != nullptr && arch->has_core_sweep_spv();
}

}  // namespace tvb::sweep_vk

namespace tvb::dl_vk {

SpvSpan lookup_dl_pid_spv(uint32_t pid) {
  auto arch = tvb::gpu::ShaderArchive::try_default_archive();
  if (arch == nullptr) return {};
  const auto span = arch->lookup_dl_spv(pid);
  return SpvSpan{span.words, span.word_count};
}

bool has_all_dl_spv() {
  auto arch = tvb::gpu::ShaderArchive::try_default_archive();
  return arch != nullptr && arch->has_all_dl_spv();
}

}  // namespace tvb::dl_vk

#endif  // !defined(__EMSCRIPTEN__)

#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)

namespace tvb::sweep_metal {

MslShaderSpan lookup_sweep_pid_msl(uint32_t pid) {
  auto arch = tvb::gpu::ShaderArchive::try_default_archive();
  if (arch == nullptr) return {};
  const auto span = arch->lookup_sweep_msl(pid);
  return MslShaderSpan{span.src, span.entry};
}

bool has_core_sweep_msl() {
  auto arch = tvb::gpu::ShaderArchive::try_default_archive();
  return arch != nullptr && arch->has_core_sweep_msl();
}

bool has_model_shader_msl(int model_id) {
  auto arch = tvb::gpu::ShaderArchive::try_default_archive();
  return arch != nullptr && arch->has_model_shader_msl(model_id);
}

}  // namespace tvb::sweep_metal

namespace tvb::dl_metal {

MslShaderSpan lookup_dl_pid_msl(uint32_t pid) {
  auto arch = tvb::gpu::ShaderArchive::try_default_archive();
  if (arch == nullptr) return {};
  const auto span = arch->lookup_dl_msl(pid);
  return MslShaderSpan{span.src, span.entry};
}

bool has_all_dl_msl() {
  auto arch = tvb::gpu::ShaderArchive::try_default_archive();
  return arch != nullptr && arch->has_all_dl_msl();
}

}  // namespace tvb::dl_metal

#endif  // defined(__APPLE__) && !defined(__EMSCRIPTEN__)
