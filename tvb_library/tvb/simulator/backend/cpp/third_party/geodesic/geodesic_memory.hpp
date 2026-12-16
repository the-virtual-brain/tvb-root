// Copyright (C) 2008 Danil Kirsanov, MIT License
// Hardened and adapted for C++17 in TVB (reusable block arenas, zero OutputBuffer UB).

#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <vector>

namespace tvb::geodesic_internal {

// Block arena allocator without per-element deallocation (used for mesh topology).
template <class T>
class SimpleMemoryAllocator {
 public:
  typedef T* pointer;

  SimpleMemoryAllocator() noexcept = default;
  SimpleMemoryAllocator(size_t block_size, size_t reserve_blocks = 8) {
    reset(block_size, reserve_blocks);
  }

  ~SimpleMemoryAllocator() = default;

  SimpleMemoryAllocator(const SimpleMemoryAllocator&) = delete;
  SimpleMemoryAllocator& operator=(const SimpleMemoryAllocator&) = delete;
  SimpleMemoryAllocator(SimpleMemoryAllocator&&) noexcept = default;
  SimpleMemoryAllocator& operator=(SimpleMemoryAllocator&&) noexcept = default;

  void reset(size_t block_size, size_t reserve_blocks = 8) {
    const size_t target = std::max<size_t>(block_size, 64u);
    m_current_block = 0;
    m_current_position = 0;
    m_oversized.clear();
    if (m_blocks.empty() || m_block_size != target) {
      m_block_size = target;
      m_blocks.clear();
      m_blocks.reserve(std::max<size_t>(reserve_blocks, 1u));
      m_blocks.push_back(std::make_unique<T[]>(m_block_size));
    } else if (m_blocks.size() > 1u) {
      m_blocks.resize(1u);
    }
  }

  pointer allocate(size_t n) {
    if (n == 0) {
      return nullptr;
    }
    if (n > m_block_size) {
      m_oversized.push_back(std::make_unique<T[]>(n));
      return m_oversized.back().get();
    }
    if (m_current_position + n > m_block_size) {
      ++m_current_block;
      if (m_current_block >= m_blocks.size()) {
        m_blocks.push_back(std::make_unique<T[]>(m_block_size));
      }
      m_current_position = 0;
    }
    pointer result = &m_blocks[m_current_block][m_current_position];
    m_current_position += n;
    return result;
  }

 private:
  std::vector<std::unique_ptr<T[]>> m_blocks;
  std::vector<std::unique_ptr<T[]>> m_oversized;
  size_t m_block_size = 1024;
  size_t m_current_block = 0;
  size_t m_current_position = 0;
};

// Reusable single-element pool allocator with O(1) clear() retaining block capacity.
template <class T>
class MemoryAllocator {
 public:
  typedef T* pointer;

  explicit MemoryAllocator(size_t block_size = 1024) {
    reset(block_size);
  }

  ~MemoryAllocator() = default;

  MemoryAllocator(const MemoryAllocator&) = delete;
  MemoryAllocator& operator=(const MemoryAllocator&) = delete;
  MemoryAllocator(MemoryAllocator&&) noexcept = default;
  MemoryAllocator& operator=(MemoryAllocator&&) noexcept = default;

  void clear() noexcept {
    m_current_block = 0;
    m_current_position = 0;
    m_deleted.clear();
  }

  void reset(size_t block_size) {
    m_block_size = std::max<size_t>(block_size, 256u);
    m_current_block = 0;
    m_current_position = 0;
    m_blocks.clear();
    m_blocks.reserve(16u);
    m_blocks.push_back(std::make_unique<T[]>(m_block_size));
    m_deleted.clear();
    m_deleted.reserve(2u * m_block_size);
  }

  pointer allocate() {
    if (!m_deleted.empty()) {
      pointer result = m_deleted.back();
      m_deleted.pop_back();
      return result;
    }
    if (m_current_position >= m_block_size) {
      ++m_current_block;
      if (m_current_block >= m_blocks.size()) {
        m_blocks.push_back(std::make_unique<T[]>(m_block_size));
      }
      m_current_position = 0;
    }
    return &m_blocks[m_current_block][m_current_position++];
  }

  void deallocate(pointer p) {
    if (p != nullptr) {
      m_deleted.push_back(p);
    }
  }

 private:
  std::vector<std::unique_ptr<T[]>> m_blocks;
  size_t m_block_size = 1024;
  size_t m_current_block = 0;
  size_t m_current_position = 0;
  std::vector<pointer> m_deleted;
};

}  // namespace tvb::geodesic_internal
