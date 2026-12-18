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

#pragma once

/// @file shader_archive.hpp
/// @brief Freestanding C++17 compressed binary shader archive loader for TVB GPU
///        kernels (Vulkan SPIR-V and Apple Metal MSL).
///
/// Embeds a self-contained RFC-1950/1951 DEFLATE decompressor with zero
/// external zlib dependency.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tvb::gpu {

/// @addtogroup tvb_gpu
/// @{

/// @brief Kernel domain stored inside a `tvb_gpu_shaders.bin` archive.
enum class ShaderDomain : uint8_t {
  Sweep = 0u,  ///< Parameter-sweep compute kernels (`0..51`).
  Dl = 1u,     ///< Generic 20-op DL tape compute kernels (`0..19`).
};

/// @brief Shader bytecode/source format stored in the archive.
enum class ShaderBackend : uint8_t {
  SpirV = 0u,  ///< Vulkan 1.1 SPIR-V 32-bit word stream.
  Msl = 1u,    ///< Apple Metal MSL 2.3 source text.
};

/// @brief Non-owning view over decompressed 32-bit SPIR-V words.
/// @note Remains valid for the lifetime of the owning @ref ShaderArchive.
struct ArchiveSpvSpan {
  const uint32_t *words = nullptr;  ///< Pointer to aligned 32-bit SPIR-V words (or `nullptr` if missing).
  size_t word_count = 0u;           ///< Number of 32-bit words in @ref words.
};

/// @brief Non-owning view over decompressed Metal MSL source and entry point name.
/// @note Remains valid for the lifetime of the owning @ref ShaderArchive.
struct ArchiveMslSpan {
  const char *src = nullptr;    ///< Null-terminated Metal Shading Language source string (or `nullptr` if missing).
  const char *entry = nullptr;  ///< Null-terminated kernel entry point name (or `nullptr` if missing).
};

/// @brief Loader and in-memory cache for compressed TVB GPU shader archives.
/// @ingroup tvb_gpu
class ShaderArchive {
 public:
  /// Binary archive format version.
  static constexpr uint32_t kFormatVersion = 1u;
  /// Number of parameter-sweep compute pipelines (`0..51`).
  static constexpr uint32_t kNumSweepPipelines = 52u;
  /// Number of DL tape compute pipelines (`0..19`).
  static constexpr uint32_t kNumDlPipelines = 20u;

  /// @brief Construct an empty, unloaded shader archive.
  ShaderArchive();
  /// @brief Destroy the shader archive and release cached decompressed shaders.
  ~ShaderArchive();

  ShaderArchive(const ShaderArchive &) = delete;
  ShaderArchive &operator=(const ShaderArchive &) = delete;

  /// @brief Open and parse a shader archive from filesystem @p path.
  /// @param path Filesystem path to a `tvb_gpu_shaders.bin` archive.
  /// @return Shared pointer to the loaded @ref ShaderArchive.
  /// @throws std::runtime_error If @p path cannot be opened, read, or fails header/TOC validation.
  static std::shared_ptr<ShaderArchive> from_file(const std::string &path);

  /// @brief Parse a shader archive from a caller-owned memory buffer.
  /// @param data Pointer to raw archive bytes.
  /// @param size Byte length of @p data.
  /// @return Shared pointer to the loaded @ref ShaderArchive.
  /// @throws std::invalid_argument If @p data is `nullptr` while @p size > 0.
  /// @throws std::runtime_error If the archive bytes fail header or TOC validation.
  static std::shared_ptr<ShaderArchive> from_memory(const uint8_t *data,
                                                    size_t size);

  /// @brief Parse a shader archive from an owned byte vector.
  /// @param bytes Archive bytes transferred into the archive instance.
  /// @return Shared pointer to the loaded @ref ShaderArchive.
  /// @throws std::runtime_error If the archive bytes fail header or TOC validation.
  static std::shared_ptr<ShaderArchive> from_memory(std::vector<uint8_t> bytes);

  /// @brief Override the default shader archive search path.
  /// @param path Filesystem path override (empty string clears the override).
  static void set_default_path(const std::string &path);

  /// @brief Return the currently configured default path override, if any.
  /// @return Configured path override, or an empty string if unset.
  static std::string default_path_override();

  /// @brief Locate the default `tvb_gpu_shaders.bin` file via env/package paths.
  /// @return Resolved filesystem path, or an empty string if not found.
  static std::string resolve_archive_path();

  /// @brief Return reference to the default loaded archive.
  /// @return Reference to the process default @ref ShaderArchive.
  /// @throws std::runtime_error If no default shader archive can be located or loaded.
  static ShaderArchive &default_archive();

  /// @brief Return shared pointer to the default archive.
  /// @return Shared pointer to the process default @ref ShaderArchive.
  /// @throws std::runtime_error If no default shader archive can be located or loaded.
  static std::shared_ptr<ShaderArchive> default_archive_shared();

  /// @brief Try loading the default archive without throwing.
  /// @return Shared pointer to the loaded archive, or `nullptr` on failure.
  static std::shared_ptr<ShaderArchive> try_default_archive() noexcept;

  /// @brief Load archive index and compressed entries from @p path.
  /// @param path Filesystem path to a `tvb_gpu_shaders.bin` archive.
  /// @throws std::runtime_error If the archive is already loaded, unreadable, or malformed.
  void open(const std::string &path);

  /// @brief Load archive index and compressed entries from raw buffer.
  /// @param data Pointer to raw archive bytes.
  /// @param size Byte length of @p data.
  /// @throws std::invalid_argument If @p data is `nullptr` while @p size > 0.
  /// @throws std::runtime_error If the archive is already loaded or malformed.
  void load_from_memory(const uint8_t *data, size_t size);

  /// @brief Load archive index and compressed entries from byte vector.
  /// @param bytes Archive bytes moved into internal storage.
  /// @throws std::runtime_error If the archive is already loaded or malformed.
  void load_from_memory(std::vector<uint8_t> bytes);

  /// @brief Return `true` if an archive has been successfully loaded.
  /// @return `true` when header and TOC parsing succeeded.
  bool is_loaded() const noexcept;

  /// @brief Return filesystem path associated with the loaded archive (if any).
  /// @return File path passed to @ref open, or `"<memory>"` when loaded from memory.
  std::string archive_path() const;

  /// @brief Return total number of indexed shader entries.
  /// @return Number of entries in the archive table of contents.
  size_t entry_count() const noexcept;

  /// @brief Return `true` if `(domain, backend, pid)` exists in the archive.
  /// @param domain Kernel domain (`Sweep` or `Dl`).
  /// @param backend Shader format (`SpirV` or `Msl`).
  /// @param pid Pipeline identifier within @p domain.
  /// @return `true` if a matching entry is indexed.
  bool has_entry(ShaderDomain domain, ShaderBackend backend,
                 uint32_t pid) const noexcept;

  /// @brief Decompress and return SPIR-V words for sweep pipeline @p pid.
  /// @param pid Sweep pipeline ID (`0..51`).
  /// @return Non-owning @ref ArchiveSpvSpan (empty if @p pid is absent).
  /// @throws std::runtime_error If zlib decompression, size alignment, or CRC-32 verification fails.
  ArchiveSpvSpan lookup_sweep_spv(uint32_t pid);

  /// @brief Decompress and return Metal MSL source for sweep pipeline @p pid.
  /// @param pid Sweep pipeline ID (`0..51`).
  /// @return Non-owning @ref ArchiveMslSpan (empty if @p pid is absent).
  /// @throws std::runtime_error If zlib decompression or CRC-32 verification fails.
  ArchiveMslSpan lookup_sweep_msl(uint32_t pid);

  /// @brief Decompress and return SPIR-V words for DL pipeline @p pid.
  /// @param pid DL pipeline ID (`0..19`).
  /// @return Non-owning @ref ArchiveSpvSpan (empty if @p pid is absent).
  /// @throws std::runtime_error If zlib decompression, size alignment, or CRC-32 verification fails.
  ArchiveSpvSpan lookup_dl_spv(uint32_t pid);

  /// @brief Decompress and return Metal MSL source for DL pipeline @p pid.
  /// @param pid DL pipeline ID (`0..19`).
  /// @return Non-owning @ref ArchiveMslSpan (empty if @p pid is absent).
  /// @throws std::runtime_error If zlib decompression or CRC-32 verification fails.
  ArchiveMslSpan lookup_dl_msl(uint32_t pid);

  /// @brief Return `true` if all core sweep SPIR-V shaders are present.
  /// @return `true` when all core sweep pipeline IDs (`0..17` and `49..51`) have SPIR-V entries.
  bool has_core_sweep_spv() const noexcept;

  /// @brief Return `true` if a sweep SPIR-V shader exists for @p model_id.
  /// @param model_id Numeric TVB neural-mass model ID.
  /// @return `true` when a SPIR-V shader entry exists for @p model_id.
  bool has_model_shader_spv(int model_id) const noexcept;

  /// @brief Return `true` if all core sweep Metal MSL shaders are present.
  /// @return `true` when all core sweep pipeline IDs (`0..17` and `49..51`) have MSL entries.
  bool has_core_sweep_msl() const noexcept;

  /// @brief Return `true` if a sweep Metal MSL shader exists for @p model_id.
  /// @param model_id Numeric TVB neural-mass model ID.
  /// @return `true` when an MSL shader entry exists for @p model_id.
  bool has_model_shader_msl(int model_id) const noexcept;

  /// @brief Return `true` if all 20 DL SPIR-V shaders are present.
  /// @return `true` when all DL pipeline IDs (`0..19`) have SPIR-V entries.
  bool has_all_dl_spv() const noexcept;

  /// @brief Return `true` if all 20 DL Metal MSL shaders are present.
  /// @return `true` when all DL pipeline IDs (`0..19`) have MSL entries.
  bool has_all_dl_msl() const noexcept;

  /// @brief Freestanding RFC-1950/1951 zlib+DEFLATE decompressor.
  /// @param src Pointer to zlib-compressed input bytes.
  /// @param src_len Length of @p src in bytes.
  /// @param expected_uncompressed_bytes Expected output size in bytes when @p check_expected_size is `true`.
  /// @param check_expected_size Whether to enforce @p expected_uncompressed_bytes as an exact output cap.
  /// @return Decompressed byte vector.
  /// @throws std::runtime_error If the zlib header, DEFLATE stream, size check, or Adler-32 trailer is invalid.
  static std::vector<uint8_t> inflate_zlib(
      const uint8_t *src, size_t src_len,
      size_t expected_uncompressed_bytes = 0u, bool check_expected_size = false);

  /// @brief Compute IEEE 802.3 CRC-32 checksum over @p data.
  /// @param data Input byte buffer.
  /// @param len Buffer length in bytes.
  /// @return IEEE 802.3 CRC-32 checksum.
  static uint32_t crc32(const uint8_t *data, size_t len) noexcept;

  /// @brief Compute RFC-1950 Adler-32 checksum over @p data.
  /// @param data Input byte buffer.
  /// @param len Buffer length in bytes.
  /// @return RFC-1950 Adler-32 checksum.
  static uint32_t adler32(const uint8_t *data, size_t len) noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// @}

}  // namespace tvb::gpu
