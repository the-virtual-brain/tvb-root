#pragma once
// Apple Metal GPU sweep backend stub.
// Mirrors tvb_gpu_device.hpp discovery/dispatch contracts so future Metal
// compute execution drops in without changing Python or C++ public APIs.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace tvb::ir::metal {

struct MetalDeviceStubInfo {
  int ordinal = 0;
  std::string name;
  size_t device_local_bytes = 0u;
};

inline std::vector<MetalDeviceStubInfo> enumerate_metal_devices() {
  return {};
}

inline bool is_metal_supported() { return false; }

[[noreturn]] inline void throw_metal_not_implemented(const std::string &spec) {
  throw std::runtime_error(
      "Metal GPU sweep backend ('" + spec +
      "') is currently stubbed; use device='vulkan' (supported on macOS via "
      "MoltenVK) or device='cpu'.");
}

}  // namespace tvb::ir::metal
