// Native Apple Metal 2.3 GPU parameter sweep executor.
// Compiled on macOS non-Emscripten targets with -fno-objc-arc (MRC).

#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)

// Include C++ headers before Foundation/Metal to avoid Apple macro collisions.
#include "tvb/sim/tvb_sweep.hpp"
#include "tvb/gpu/gpu_context.hpp"
#include "tvb/models/tvb_model_registry.hpp"
#include "tvb/sim/tvb_sweep_metal.hpp"
#include "tvb/gpu/tvb_dl_metal_msl.hpp"
#include "tvb/gpu/tvb_sweep_metal_msl.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

extern "C" {
void *objc_autoreleasePoolPush(void);
void objc_autoreleasePoolPop(void *pool);
}

namespace tvb::ir::metal {
namespace {

struct ScopedAutoreleasePool {
  void *pool = nullptr;
  ScopedAutoreleasePool() : pool(objc_autoreleasePoolPush()) {}
  ScopedAutoreleasePool(const ScopedAutoreleasePool &) = delete;
  ScopedAutoreleasePool &operator=(const ScopedAutoreleasePool &) = delete;
  ~ScopedAutoreleasePool() {
    if (pool != nullptr) {
      objc_autoreleasePoolPop(pool);
      pool = nullptr;
    }
  }
};

inline constexpr uint32_t kPcStrideBytes = 256u;
inline constexpr uint32_t kUboBytes = 128u;
inline constexpr uint32_t kPcWindowBytes = 64u;
inline constexpr size_t kMinBufferBytes = 256u;
inline constexpr size_t kMaxInFlight = 3u;

template <typename T>
inline void objc_retain_if_mrc(T obj) {
#if !__has_feature(objc_arc)
  if (obj != nil) {
    [obj retain];
  }
#else
  (void)obj;
#endif
}

template <typename T>
inline void objc_release_if_mrc(T &obj) {
#if !__has_feature(objc_arc)
  if (obj != nil) {
    [obj release];
    obj = nil;
  }
#else
  obj = nil;
#endif
}

inline std::string ns_str_or(NSString *s, const char *fallback) {
  const char *u = (s != nil) ? [s UTF8String] : nullptr;
  return (u != nullptr && u[0] != '\0') ? std::string(u) : std::string(fallback);
}

inline std::string ns_err_str(NSError *err) {
  if (err == nil) return "unknown";
  return ns_str_or([err localizedDescription], "unknown");
}

inline bool is_software_metal_name(const std::string &name) {
  std::string lower;
  lower.reserve(name.size());
  for (char ch : name) {
    lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  return lower.find("software") != std::string::npos ||
         lower.find("llvmpipe") != std::string::npos ||
         lower.find("lavapipe") != std::string::npos ||
         lower.find("swiftshader") != std::string::npos;
}

inline MetalDeviceInfo query_metal_device_info(id<MTLDevice> dev, int ordinal) {
  MetalDeviceInfo info;
  info.ordinal = ordinal;
  info.name = ns_str_or([dev name], "Metal GPU");
  info.max_buffer_length = static_cast<uint64_t>([dev maxBufferLength]);
  info.recommended_max_working_set_size =
      static_cast<uint64_t>([dev recommendedMaxWorkingSetSize]);
  if (@available(macOS 10.15, *)) {
    info.has_unified_memory = ([dev hasUnifiedMemory] == YES);
  }
  info.is_software_rasterizer = is_software_metal_name(info.name);
  info.max_threadgroup_memory_length =
      static_cast<uint32_t>([dev maxThreadgroupMemoryLength]);
  const NSUInteger max_tpw = [dev maxThreadsPerThreadgroup].width;
  info.max_threads_per_threadgroup =
      static_cast<uint32_t>(std::max<NSUInteger>(max_tpw, 64u));
  return info;
}

inline void release_retained_devices(std::vector<id<MTLDevice>> &devs) {
  for (auto &d : devs) {
    objc_release_if_mrc(d);
  }
  devs.clear();
}

// Returns +1 retained MTLDevice instances in caller-owned vector.
inline std::vector<id<MTLDevice>> copy_all_retained_devices() {
  std::vector<id<MTLDevice>> out;
  NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
  try {
    if (devs != nil && devs.count > 0) {
      out.reserve(devs.count);
      for (NSUInteger i = 0; i < devs.count; ++i) {
        id<MTLDevice> dev = devs[i];
        if (dev != nil) {
          objc_retain_if_mrc(dev);
          out.push_back(dev);
        }
      }
      objc_release_if_mrc(devs);
      return out;
    }
  } catch (...) {
    release_retained_devices(out);
    objc_release_if_mrc(devs);
    throw;
  }
  objc_release_if_mrc(devs);

  id<MTLDevice> def_dev = MTLCreateSystemDefaultDevice();
  if (def_dev != nil) {
    try {
      out.push_back(def_dev);  // Already +1 retained from MTLCreate*
    } catch (...) {
      objc_release_if_mrc(def_dev);
      throw;
    }
  }
  return out;
}

template <typename T>
struct ScopedObjC {
  T ptr = nil;
  ScopedObjC() = default;
  explicit ScopedObjC(T p) : ptr(p) {}
  ScopedObjC(const ScopedObjC &) = delete;
  ScopedObjC &operator=(const ScopedObjC &) = delete;
  ~ScopedObjC() { objc_release_if_mrc(ptr); }
};

inline MTLCompileOptions *new_strict_compile_options() {
  MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
  if (opts == nil) {
    throw std::runtime_error("Metal MTLCompileOptions allocation failed");
  }
#if defined(__MAC_15_0)
  if (@available(macOS 15.0, *)) {
    opts.mathMode = MTLMathModeSafe;
    opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
  } else
#endif
  {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
  }
  return opts;
}

struct CompiledMetalPipeline {
  id<MTLComputePipelineState> pso = nil;
  // (threadgroup argument index, 16-byte-aligned byte length) from reflection.
  // Naga's MSL backend emits WGSL var<workgroup> globals as kernel parameters
  // `threadgroup T&`, which Metal treats as dynamic threadgroup memory bindings.
  std::vector<std::pair<uint32_t, NSUInteger>> threadgroup_mem;
  uint32_t threadgroup_mask = 0u;

  CompiledMetalPipeline() = default;
  CompiledMetalPipeline(const CompiledMetalPipeline &) = delete;
  CompiledMetalPipeline &operator=(const CompiledMetalPipeline &) = delete;
  CompiledMetalPipeline(CompiledMetalPipeline &&other) noexcept
      : pso(other.pso),
        threadgroup_mem(std::move(other.threadgroup_mem)),
        threadgroup_mask(other.threadgroup_mask) {
    other.pso = nil;
    other.threadgroup_mask = 0u;
  }
  CompiledMetalPipeline &operator=(CompiledMetalPipeline &&other) noexcept {
    if (this != &other) {
      objc_release_if_mrc(pso);
      pso = other.pso;
      threadgroup_mem = std::move(other.threadgroup_mem);
      threadgroup_mask = other.threadgroup_mask;
      other.pso = nil;
      other.threadgroup_mask = 0u;
    }
    return *this;
  }
  ~CompiledMetalPipeline() { objc_release_if_mrc(pso); }
};

struct DynMetalPipelineKey {
  uint64_t program_hash = 0u;
  int model_id = 0;
  int n_svar = 0;
  int n_cvar = 0;
  int n_parm = 0;
  int n_lc_channels = 0;

  bool operator==(const DynMetalPipelineKey &o) const noexcept {
    return program_hash == o.program_hash && model_id == o.model_id &&
           n_svar == o.n_svar && n_cvar == o.n_cvar && n_parm == o.n_parm &&
           n_lc_channels == o.n_lc_channels;
  }
};

struct DynMetalPipelineKeyHash {
  size_t operator()(const DynMetalPipelineKey &k) const noexcept {
    auto mix = [](uint64_t h, uint64_t v) noexcept {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
      h ^= (h >> 30);
      h *= 0xbf58476d1ce4e5b9ULL;
      h ^= (h >> 27);
      h *= 0x94d049bb133111ebULL;
      h ^= (h >> 31);
      return h;
    };
    uint64_t h = k.program_hash;
    h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.model_id)));
    h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.n_svar)));
    h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.n_cvar)));
    h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.n_parm)));
    h = mix(h, static_cast<uint64_t>(static_cast<uint32_t>(k.n_lc_channels)));
    return static_cast<size_t>(h);
  }
};

struct MetalDeviceContext {
  static constexpr size_t kMaxDynPipelines = 64u;
  int ordinal = 0;
  std::string device_name;
  uint64_t max_buffer_length = 0u;
  uint64_t recommended_max_working_set_size = 0u;
  uint32_t max_threadgroup_memory_length = 32768u;
  bool has_unified_memory = false;
  bool is_software_rasterizer = false;

  std::mutex exec_mu;
  std::mutex pipeline_mu;
  std::shared_ptr<tvb::gpu::ShaderArchive> shader_archive;

  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  std::array<CompiledMetalPipeline, gpu_sweep::kNumSweepPipelines> pipelines{};
  std::array<CompiledMetalPipeline, tvb::dl_metal::kNumDlPipelines>
      dl_pipelines{};
  std::unordered_map<DynMetalPipelineKey, std::shared_ptr<const CompiledMetalPipeline>,
                     DynMetalPipelineKeyHash>
      dyn_pipelines;
  std::vector<DynMetalPipelineKey> dyn_fifo;

  static DynMetalPipelineKey make_dynamic_pipeline_cache_key(
      const gpu_sweep::DynamicExprModelInfo &dm) noexcept {
    DynMetalPipelineKey k;
    k.program_hash = dm.program_hash;
    k.model_id = dm.model_id;
    k.n_svar = dm.n_svar;
    k.n_cvar = dm.n_cvar;
    k.n_parm = dm.n_parm;
    k.n_lc_channels = dm.n_lc_channels;
    return k;
  }

  // Persistent reusable unified/shared buffers.
  id<MTLBuffer> static_buf = nil;
  id<MTLBuffer> sim_buf = nil;
  id<MTLBuffer> mf_buf = nil;
  id<MTLBuffer> out_buf = nil;
  id<MTLBuffer> flags_buf = nil;
  id<MTLBuffer> ubo_buf = nil;
  id<MTLBuffer> dummy_sizes_buf = nil;
  std::array<id<MTLBuffer>, kMaxInFlight> pc_bufs{};

  size_t cap_static = 0u;
  size_t cap_sim = 0u;
  size_t cap_mf = 0u;
  size_t cap_out = 0u;
  size_t cap_flags = 0u;
  size_t cap_ubo = 0u;

  MetalDeviceContext() = default;
  MetalDeviceContext(const MetalDeviceContext &) = delete;
  MetalDeviceContext &operator=(const MetalDeviceContext &) = delete;

  ~MetalDeviceContext() {
    for (auto &p : pipelines) {
      objc_release_if_mrc(p.pso);
      p.threadgroup_mem.clear();
      p.threadgroup_mask = 0u;
    }
    for (auto &p : dl_pipelines) {
      objc_release_if_mrc(p.pso);
      p.threadgroup_mem.clear();
      p.threadgroup_mask = 0u;
    }
    dyn_pipelines.clear();
    dyn_fifo.clear();
    for (auto &pc : pc_bufs) {
      objc_release_if_mrc(pc);
    }
    objc_release_if_mrc(static_buf);
    objc_release_if_mrc(sim_buf);
    objc_release_if_mrc(mf_buf);
    objc_release_if_mrc(out_buf);
    objc_release_if_mrc(flags_buf);
    objc_release_if_mrc(ubo_buf);
    objc_release_if_mrc(dummy_sizes_buf);
    objc_release_if_mrc(queue);
    objc_release_if_mrc(device);
  }

  // Takes ownership of +1 retained `dev`.
  void init(int ord, id<MTLDevice> dev,
            std::shared_ptr<tvb::gpu::ShaderArchive> arch = nullptr) {
    shader_archive = std::move(arch);
    if (dev == nil) {
      throw std::runtime_error("No Metal GPU device available");
    }
    device = dev;
    ordinal = ord;
    {
      ScopedAutoreleasePool pool;
      const MetalDeviceInfo info = query_metal_device_info(device, ord);
      device_name = info.name;
      max_buffer_length = info.max_buffer_length;
      recommended_max_working_set_size = info.recommended_max_working_set_size;
      max_threadgroup_memory_length = info.max_threadgroup_memory_length;
      has_unified_memory = info.has_unified_memory;
      is_software_rasterizer = info.is_software_rasterizer;
      queue = [device newCommandQueue];
    }
    if (queue == nil) {
      throw std::runtime_error("Metal newCommandQueue failed on device '" +
                               device_name + "'");
    }
  }

  CompiledMetalPipeline compile_pipeline_span(const char *src_cstr,
                                              const char *entry_cstr,
                                              const char *kind, uint32_t pid,
                                              MTLCompileOptions *opts) {
    if (src_cstr == nullptr || entry_cstr == nullptr || src_cstr[0] == '\0' ||
        entry_cstr[0] == '\0') {
      throw std::runtime_error(std::string("missing Metal MSL source for ") +
                               kind + " pipeline pid " + std::to_string(pid));
    }

    NSString *src = [NSString stringWithUTF8String:src_cstr];
    if (src == nil) {
      throw std::runtime_error(
          std::string("Metal shader UTF-8 decode failed for ") + kind +
          " pipeline pid " + std::to_string(pid));
    }

    NSError *ns_err = nil;
    id<MTLLibrary> lib =
        [device newLibraryWithSource:src options:opts error:&ns_err];
    if (lib == nil) {
      throw std::runtime_error(
          std::string("Metal MSL compilation failed for ") + kind +
          " pipeline pid " + std::to_string(pid) + ": " + ns_err_str(ns_err));
    }

    NSString *entry = [NSString stringWithUTF8String:entry_cstr];
    id<MTLFunction> fn = (entry != nil) ? [lib newFunctionWithName:entry] : nil;
    if (fn == nil) {
      objc_release_if_mrc(lib);
      throw std::runtime_error("Metal MSL entry function '" +
                               std::string(entry_cstr) + "' missing for " +
                               kind + " pipeline pid " + std::to_string(pid));
    }

    MTLComputePipelineDescriptor *desc =
        [[MTLComputePipelineDescriptor alloc] init];
    if (desc == nil) {
      objc_release_if_mrc(fn);
      objc_release_if_mrc(lib);
      throw std::runtime_error(
          "Metal MTLComputePipelineDescriptor allocation failed");
    }
    desc.computeFunction = fn;

    ns_err = nil;
    MTLComputePipelineReflection *refl = nil;
    MTLPipelineOption refl_opt = MTLPipelineOptionNone;
#if defined(__MAC_13_0)
    if (@available(macOS 13.0, *)) {
      refl_opt = MTLPipelineOptionBindingInfo;
    } else
#endif
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      refl_opt = MTLPipelineOptionArgumentInfo;
#pragma clang diagnostic pop
    }
    id<MTLComputePipelineState> pso =
        [device newComputePipelineStateWithDescriptor:desc
                                              options:refl_opt
                                           reflection:&refl
                                                error:&ns_err];
    objc_release_if_mrc(desc);
    objc_release_if_mrc(fn);
    objc_release_if_mrc(lib);
    if (pso == nil) {
      throw std::runtime_error(
          std::string("Metal compute pipeline creation failed for ") + kind +
          " pipeline pid " + std::to_string(pid) + ": " + ns_err_str(ns_err));
    }
    if ([pso maxTotalThreadsPerThreadgroup] < 64u) {
      const NSUInteger max_t = [pso maxTotalThreadsPerThreadgroup];
      objc_release_if_mrc(pso);
      throw std::runtime_error(
          std::string("Metal ") + kind + " pipeline pid " +
          std::to_string(pid) + " maxTotalThreadsPerThreadgroup (" +
          std::to_string(static_cast<unsigned long>(max_t)) + ") < 64");
    }

    CompiledMetalPipeline compiled;
    compiled.pso = pso;
    NSUInteger total_tg_bytes = [pso staticThreadgroupMemoryLength];
    auto record_tg_binding = [&](NSUInteger idx, NSUInteger data_size) {
      const NSUInteger aligned =
          std::max<NSUInteger>(16u, (data_size + 15u) & ~NSUInteger(15u));
      compiled.threadgroup_mem.emplace_back(static_cast<uint32_t>(idx),
                                            aligned);
      if (idx < 32u) {
        compiled.threadgroup_mask |= (1u << static_cast<uint32_t>(idx));
      }
      total_tg_bytes += aligned;
    };
    if (refl != nil) {
#if defined(__MAC_13_0)
      if (@available(macOS 13.0, *)) {
        for (id<MTLBinding> b in refl.bindings) {
          if (b.type == MTLBindingTypeThreadgroupMemory && b.used) {
            id<MTLThreadgroupBinding> tb = (id<MTLThreadgroupBinding>)b;
            record_tg_binding(b.index, tb.threadgroupMemoryDataSize);
          }
        }
      } else
#endif
      {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        for (MTLArgument *arg in refl.arguments) {
          if (arg.type == MTLArgumentTypeThreadgroupMemory && arg.active) {
            record_tg_binding(arg.index, arg.threadgroupMemoryDataSize);
          }
        }
#pragma clang diagnostic pop
      }
    }
    if (max_threadgroup_memory_length > 0u &&
        total_tg_bytes > max_threadgroup_memory_length) {
      objc_release_if_mrc(compiled.pso);
      throw std::runtime_error(
          std::string("Metal ") + kind + " pipeline pid " +
          std::to_string(pid) + " requires " +
          std::to_string(static_cast<unsigned long>(total_tg_bytes)) +
          " B threadgroup memory, exceeding device limit (" +
          std::to_string(max_threadgroup_memory_length) + " B)");
    }
    return compiled;
  }

  void ensure_pipelines(
      uint64_t used_pids_mask,
      const std::vector<gpu_sweep::DynamicExprModelInfo> &dyn_models,
      std::vector<std::shared_ptr<const CompiledMetalPipeline>> &dyn_pipe_ptrs_out) {
    std::lock_guard<std::mutex> lk(pipeline_mu);
    dyn_pipe_ptrs_out.assign(dyn_models.size(), nullptr);
    ScopedAutoreleasePool pool;
    ScopedObjC<MTLCompileOptions *> opts;
    std::shared_ptr<tvb::gpu::ShaderArchive> arch = shader_archive;
    for (uint32_t pid = 0u; pid < gpu_sweep::kNumSweepPipelines; ++pid) {
      if (((used_pids_mask >> pid) & 1ULL) == 0ULL) continue;
      if (pipelines[pid].pso != nil) continue;
      if (opts.ptr == nil) {
        opts.ptr = new_strict_compile_options();
      }
      if (arch == nullptr) {
        arch = tvb::gpu::ShaderArchive::try_default_archive();
      }
      const tvb::gpu::ArchiveMslSpan span =
          (arch != nullptr) ? arch->lookup_sweep_msl(pid)
                            : tvb::gpu::ArchiveMslSpan{};
      pipelines[pid] = compile_pipeline_span(span.src, span.entry,
                                             "sweep", pid, opts.ptr);
    }
    for (const auto &dm : dyn_models) {
      if (dm.pid < gpu_sweep::kNumSweepPipelines) {
        throw std::runtime_error(
            "invalid dynamic ExprVm Metal pipeline pid " +
            std::to_string(dm.pid));
      }
      const size_t dyn_idx =
          static_cast<size_t>(dm.pid - gpu_sweep::kNumSweepPipelines);
      if (dyn_idx >= dyn_pipe_ptrs_out.size()) {
        dyn_pipe_ptrs_out.resize(dyn_idx + 1u, nullptr);
      }
      const DynMetalPipelineKey cache_key =
          make_dynamic_pipeline_cache_key(dm);
      auto it = dyn_pipelines.find(cache_key);
      if (it == dyn_pipelines.end() || !it->second || it->second->pso == nil) {
        const auto expr_prog =
            dm.expr_program
                ? dm.expr_program
                : ModelRegistry::instance().find_expr_program(dm.model_id);
        if (expr_prog == nullptr) {
          throw std::runtime_error(
              "dynamic ExprVm model_id " + std::to_string(dm.model_id) +
              " missing ExprProgram for Metal compilation");
        }
        const std::string msl_src = expr_prog->emit_msl_sweep_kernel(
            dm.n_svar, dm.n_cvar, dm.n_parm, dm.n_lc_channels);
        if (opts.ptr == nil) {
          opts.ptr = new_strict_compile_options();
        }
        auto compiled = std::make_shared<CompiledMetalPipeline>(
            compile_pipeline_span(msl_src.c_str(), "main_",
                                  "dynamic_expr_sweep", dm.pid, opts.ptr));
        if (it != dyn_pipelines.end()) {
          it->second = std::move(compiled);
        } else {
          if (dyn_pipelines.size() >= kMaxDynPipelines && !dyn_fifo.empty()) {
            dyn_pipelines.erase(dyn_fifo.front());
            dyn_fifo.erase(dyn_fifo.begin());
          }
          it = dyn_pipelines.emplace(cache_key, std::move(compiled)).first;
          dyn_fifo.push_back(cache_key);
        }
      }
      dyn_pipe_ptrs_out[dyn_idx] = it->second;
    }
  }

  void ensure_dl_pipelines(uint32_t used_dl_mask) {
    std::lock_guard<std::mutex> lk(pipeline_mu);
    ScopedAutoreleasePool pool;
    ScopedObjC<MTLCompileOptions *> opts;
    std::shared_ptr<tvb::gpu::ShaderArchive> arch = shader_archive;
    for (uint32_t pid = 0u; pid < tvb::dl_metal::kNumDlPipelines; ++pid) {
      if (((used_dl_mask >> pid) & 1u) == 0u) continue;
      if (dl_pipelines[pid].pso != nil) continue;
      if (opts.ptr == nil) {
        opts.ptr = new_strict_compile_options();
      }
      if (arch == nullptr) {
        arch = tvb::gpu::ShaderArchive::try_default_archive();
      }
      const tvb::gpu::ArchiveMslSpan span =
          (arch != nullptr) ? arch->lookup_dl_msl(pid)
                            : tvb::gpu::ArchiveMslSpan{};
      dl_pipelines[pid] = compile_pipeline_span(span.src, span.entry,
                                                "DL", pid, opts.ptr);
    }
  }

  void ensure_shared_buf(id<MTLBuffer> &cur, size_t &cur_cap, size_t req_bytes,
                         bool grow_slack = true) {
    const size_t target = std::max<size_t>(req_bytes, kMinBufferBytes);
    if (cur != nil && cur_cap >= target) {
      return;
    }
    if (max_buffer_length > 0u && target > max_buffer_length) {
      throw std::runtime_error(
          "Metal buffer request (" + std::to_string(target) +
          " B) exceeds device maxBufferLength (" +
          std::to_string(max_buffer_length) + " B)");
    }
    size_t alloc = target;
    if (grow_slack) {
      const size_t extra = target / 4u;
      alloc = (target <= std::numeric_limits<size_t>::max() - extra)
                  ? (target + extra)
                  : target;
      alloc = std::max<size_t>((alloc + 255u) & ~size_t(255u), kMinBufferBytes);
      if (max_buffer_length > 0u && alloc > max_buffer_length) {
        alloc = static_cast<size_t>(max_buffer_length);
      }
    }
    // Release old backing storage before allocating the larger replacement to avoid 2x peak RAM.
    objc_release_if_mrc(cur);
    cur_cap = 0u;
    id<MTLBuffer> nb =
        [device newBufferWithLength:alloc
                            options:MTLResourceStorageModeShared];
    if (nb == nil) {
      throw std::runtime_error("Metal newBufferWithLength(" +
                               std::to_string(alloc) + ") failed");
    }
    cur = nb;
    cur_cap = alloc;
  }

  id<MTLBuffer> ensure_pc_buf(size_t slot) {
    ScopedAutoreleasePool pool;
    const size_t req_bytes =
        static_cast<size_t>(gpu_sweep::kMaxCmdsPerChunk) * kPcStrideBytes;
    if (pc_bufs[slot] == nil) {
      size_t cap = 0u;
      ensure_shared_buf(pc_bufs[slot], cap, req_bytes, /*grow_slack=*/false);
    }
    return pc_bufs[slot];
  }

  void ensure_batch_buffers(size_t st_b, size_t sim_b, size_t mf_b,
                            size_t out_b, size_t flg_b) {
    ScopedAutoreleasePool pool;
    ensure_shared_buf(static_buf, cap_static, st_b);
    ensure_shared_buf(sim_buf, cap_sim, sim_b);
    ensure_shared_buf(mf_buf, cap_mf, mf_b);
    ensure_shared_buf(out_buf, cap_out, out_b);
    ensure_shared_buf(flags_buf, cap_flags, flg_b);
    ensure_shared_buf(ubo_buf, cap_ubo, 256u, /*grow_slack=*/false);
    if (dummy_sizes_buf == nil) {
      dummy_sizes_buf =
          [device newBufferWithLength:64
                              options:MTLResourceStorageModeShared];
      if (dummy_sizes_buf == nil) {
        throw std::runtime_error("Metal dummy_sizes_buf allocation failed");
      }
      std::memset(dummy_sizes_buf.contents, 0, 64);
    }
  }

  void run_batch(const gpu_sweep::ArenaPlan & /*ap*/,
                 const gpu_sweep::GpuPreparedBatchPlan &bp, uint32_t *out_dst,
                 uint32_t *flags_dst, uint32_t *mf_dst,
                 const std::function<void()> &check_interrupt_cb,
                 bool is_dl = false, uint32_t used_dl_mask = 0u) {
    if (bp.chunks.empty()) {
      if (out_dst != nullptr && bp.out_total_words > 0u) {
        std::fill_n(out_dst, bp.out_total_words, 0u);
      }
      if (flags_dst != nullptr && bp.flags_total_words > 0u) {
        std::fill_n(flags_dst, bp.flags_total_words, 0u);
      }
      if (mf_dst != nullptr && bp.mf_total_words > 0u) {
        std::fill_n(mf_dst, bp.mf_total_words, 0u);
      }
      return;
    }

    if (bp.ubo_words.size() * sizeof(uint32_t) != kUboBytes) {
      throw std::runtime_error("unexpected DirectoryUbo size");
    }

    const size_t st_b = bp.static_words.size() * sizeof(uint32_t);
    const size_t sim_init_b = bp.sim_init_words.size() * sizeof(uint32_t);
    const size_t sim_total_b = bp.sim_total_words * sizeof(uint32_t);
    const size_t mf_init_b = bp.mf_init_words.size() * sizeof(uint32_t);
    const size_t mf_total_b = bp.mf_total_words * sizeof(uint32_t);
    const size_t out_b = bp.out_total_words * sizeof(uint32_t);
    const size_t flags_total_b = bp.flags_total_words * sizeof(uint32_t);

    if (sim_init_b > sim_total_b) {
      throw std::invalid_argument(
          "Metal plan sim_init_words exceeds sim_total_words");
    }
    if (mf_init_b > mf_total_b) {
      throw std::invalid_argument(
          "Metal plan mf_init_words exceeds mf_total_words");
    }

    std::vector<std::shared_ptr<const CompiledMetalPipeline>> dyn_pipe_ptrs;
    if (is_dl) {
      ensure_dl_pipelines(used_dl_mask);
    } else {
      ensure_pipelines(bp.used_pids_mask, bp.dynamic_expr_models,
                       dyn_pipe_ptrs);
    }
    ensure_batch_buffers(st_b, sim_total_b, mf_total_b, out_b, flags_total_b);

    if (st_b > 0u) {
      std::memcpy(static_buf.contents, bp.static_words.data(), st_b);
    }
    std::memcpy(ubo_buf.contents, bp.ubo_words.data(), kUboBytes);
    if (sim_init_b > 0u) {
      std::memcpy(sim_buf.contents, bp.sim_init_words.data(), sim_init_b);
    }
    if (sim_total_b > sim_init_b) {
      std::memset(static_cast<uint8_t *>(sim_buf.contents) + sim_init_b, 0,
                  sim_total_b - sim_init_b);
    }
    if (mf_init_b > 0u) {
      std::memcpy(mf_buf.contents, bp.mf_init_words.data(), mf_init_b);
    }

    struct InFlightGuard {
      std::vector<id<MTLCommandBuffer>> cbs;
      ~InFlightGuard() {
        ScopedAutoreleasePool pool;
        for (id<MTLCommandBuffer> cb : cbs) {
          if (cb != nil) {
            [cb waitUntilCompleted];
            objc_release_if_mrc(cb);
          }
        }
      }
    } in_flight;
    in_flight.cbs.reserve(kMaxInFlight);

    auto wait_oldest = [&](bool run_interrupt_cb) {
      if (in_flight.cbs.empty()) return;
      id<MTLCommandBuffer> cb = in_flight.cbs.front();
      in_flight.cbs.erase(in_flight.cbs.begin());
      {
        ScopedAutoreleasePool pool;
        ScopedObjC<id<MTLCommandBuffer>> cb_guard(cb);
        [cb waitUntilCompleted];
        if ([cb status] == MTLCommandBufferStatusError || [cb error] != nil) {
          throw std::runtime_error("Metal command buffer execution failed: " +
                                   ns_err_str([cb error]));
        }
      }
      if (run_interrupt_cb && check_interrupt_cb) {
        check_interrupt_cb();
      }
    };

    for (size_t c = 0u; c < bp.chunks.size(); ++c) {
      const auto &chunk = bp.chunks[c];
      if (chunk.n_cmds > gpu_sweep::kMaxCmdsPerChunk) {
        throw std::runtime_error("chunk command count exceeds kMaxCmdsPerChunk");
      }
      if (chunk.cmd_meta.size() < static_cast<size_t>(chunk.n_cmds) * 4u) {
        throw std::runtime_error("Metal chunk cmd_meta truncated");
      }
      if (chunk.pc_words.size() < static_cast<size_t>(chunk.n_cmds) * 16u) {
        throw std::runtime_error("Metal chunk pc_words truncated");
      }

      if (in_flight.cbs.size() >= kMaxInFlight) {
        wait_oldest(/*run_interrupt_cb=*/true);
      }

      const size_t pc_slot = c % kMaxInFlight;
      id<MTLBuffer> pc_buf = ensure_pc_buf(pc_slot);
      if (chunk.n_cmds > 0u) {
        auto *pc_ptr = static_cast<uint8_t *>(pc_buf.contents);
        for (uint32_t i = 0u; i < chunk.n_cmds; ++i) {
          std::memcpy(pc_ptr + static_cast<size_t>(i) * kPcStrideBytes,
                      &chunk.pc_words[static_cast<size_t>(i) * 16u],
                      kPcWindowBytes);
        }
      }

      id<MTLCommandBuffer> committed_cb = nil;
      {
        ScopedAutoreleasePool pool;
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        if (cmd_buf == nil) {
          throw std::runtime_error("Metal commandBuffer creation failed");
        }
        if (c == 0u && (mf_total_b > mf_init_b || out_b > 0u ||
                        flags_total_b > 0u)) {
          id<MTLBlitCommandEncoder> blit = [cmd_buf blitCommandEncoder];
          if (blit == nil) {
            throw std::runtime_error("Metal blitCommandEncoder creation failed");
          }
          if (mf_total_b > mf_init_b) {
            [blit fillBuffer:mf_buf
                       range:NSMakeRange(mf_init_b, mf_total_b - mf_init_b)
                       value:0];
          }
          if (out_b > 0u) {
            [blit fillBuffer:out_buf
                       range:NSMakeRange(0u, out_b)
                       value:0];
          }
          if (flags_total_b > 0u) {
            [blit fillBuffer:flags_buf
                       range:NSMakeRange(0u, flags_total_b)
                       value:0];
          }
          [blit endEncoding];
        }

        id<MTLComputeCommandEncoder> enc = [cmd_buf computeCommandEncoder];
        if (enc == nil) {
          throw std::runtime_error("Metal computeCommandEncoder creation failed");
        }
        [enc setBuffer:static_buf offset:0 atIndex:0];
        [enc setBuffer:sim_buf offset:0 atIndex:1];
        [enc setBuffer:mf_buf offset:0 atIndex:2];
        [enc setBuffer:out_buf offset:0 atIndex:3];
        [enc setBuffer:flags_buf offset:0 atIndex:4];
        [enc setBuffer:ubo_buf offset:0 atIndex:5];
        [enc setBuffer:pc_buf offset:0 atIndex:6];
        [enc setBuffer:dummy_sizes_buf offset:0 atIndex:7];

        uint32_t bound_pid = UINT32_MAX;
        uint32_t bound_tg_mask = 0u;
        std::string encode_err;
        for (uint32_t i = 0u; i < chunk.n_cmds; ++i) {
          const size_t mbase = static_cast<size_t>(i) * 4u;
          const uint32_t pid = chunk.cmd_meta[mbase + 0u];
          const uint32_t wg_x = chunk.cmd_meta[mbase + 1u];
          const uint32_t cmd_slot = chunk.cmd_meta[mbase + 2u];
          const uint32_t flags = chunk.cmd_meta[mbase + 3u];
          if ((flags & gpu_sweep::kCmdBarrierBefore) != 0u) {
            if (@available(macOS 10.14, *)) {
              [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
          }
          if (wg_x == 0u) continue;
          const CompiledMetalPipeline *target_pipe = nullptr;
          if (is_dl) {
            if (pid >= tvb::dl_metal::kNumDlPipelines ||
                dl_pipelines[pid].pso == nil) {
              encode_err = "Metal DL pipeline pid " +
                           std::to_string(pid) + " not compiled";
              break;
            }
            target_pipe = &dl_pipelines[pid];
          } else {
            if (pid < gpu_sweep::kNumSweepPipelines) {
              if (pipelines[pid].pso == nil) {
                encode_err = "Metal sweep pipeline pid " +
                             std::to_string(pid) + " not compiled";
                break;
              }
              target_pipe = &pipelines[pid];
            } else {
              const size_t dyn_idx =
                  static_cast<size_t>(pid - gpu_sweep::kNumSweepPipelines);
              if (dyn_idx >= dyn_pipe_ptrs.size() ||
                  dyn_pipe_ptrs[dyn_idx] == nullptr ||
                  dyn_pipe_ptrs[dyn_idx]->pso == nil) {
                encode_err = "Metal dynamic sweep pipeline pid " +
                             std::to_string(pid) + " not compiled";
                break;
              }
              target_pipe = dyn_pipe_ptrs[dyn_idx].get();
            }
          }
          if (cmd_slot >= gpu_sweep::kMaxCmdsPerChunk) {
            encode_err = "Metal command slot exceeds kMaxCmdsPerChunk";
            break;
          }
          if (pid != bound_pid) {
            [enc setComputePipelineState:target_pipe->pso];
            uint32_t stale_mask =
                bound_tg_mask & ~target_pipe->threadgroup_mask;
            while (stale_mask != 0u) {
              const uint32_t idx =
                  static_cast<uint32_t>(__builtin_ctz(stale_mask));
              [enc setThreadgroupMemoryLength:0 atIndex:idx];
              stale_mask &= (stale_mask - 1u);
            }
            for (const auto &tg : target_pipe->threadgroup_mem) {
              [enc setThreadgroupMemoryLength:tg.second atIndex:tg.first];
            }
            bound_tg_mask = target_pipe->threadgroup_mask;
            bound_pid = pid;
          }
          [enc setBufferOffset:static_cast<NSUInteger>(cmd_slot) *
                                   kPcStrideBytes
                       atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(wg_x, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        [enc endEncoding];
        if (!encode_err.empty()) {
          throw std::runtime_error(encode_err);
        }

        [cmd_buf commit];
        objc_retain_if_mrc(cmd_buf);
        committed_cb = cmd_buf;
      }
      in_flight.cbs.push_back(committed_cb);
    }

    while (!in_flight.cbs.empty()) {
      const bool has_more = (in_flight.cbs.size() > 1u);
      wait_oldest(/*run_interrupt_cb=*/has_more);
    }

    if (out_dst != nullptr && out_b > 0u) {
      std::memcpy(out_dst, static_cast<const uint8_t *>(out_buf.contents),
                  out_b);
    }
    if (flags_dst != nullptr) {
      const size_t flags_read_words =
          std::min<size_t>(bp.b_stride, bp.flags_total_words);
      const size_t flags_read_bytes = flags_read_words * sizeof(uint32_t);
      if (flags_read_bytes > 0u) {
        std::memcpy(flags_dst, static_cast<const uint8_t *>(flags_buf.contents),
                    flags_read_bytes);
      }
      if (bp.flags_total_words > flags_read_words) {
        std::fill(flags_dst + flags_read_words,
                  flags_dst + bp.flags_total_words, 0u);
      }
    }
    if (bp.need_hybrid_host_mf_readback && mf_dst != nullptr &&
        mf_total_b > 0u) {
      std::memcpy(mf_dst, static_cast<const uint8_t *>(mf_buf.contents),
                  mf_total_b);
    }
  }
};

class MetalDeviceCache {
 public:
  explicit MetalDeviceCache(
      std::shared_ptr<tvb::gpu::ShaderArchive> archive = nullptr)
      : archive_(std::move(archive)) {}

  static std::shared_ptr<MetalDeviceCache> for_context(
      tvb::gpu::GpuContext &gpu_ctx) {
    return gpu_ctx.get_or_create_metal_cache([&]() {
      return std::make_shared<MetalDeviceCache>(
          gpu_ctx.try_shader_archive_ptr());
    });
  }

  static MetalDeviceCache &instance() {
    return *for_context(tvb::gpu::GpuContext::default_context());
  }

  std::vector<MetalDeviceInfo> enumerate() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!cached_enum_done_) {
      std::vector<MetalDeviceInfo> out;
      {
        ScopedAutoreleasePool pool;
        std::vector<id<MTLDevice>> devs = copy_all_retained_devices();
        try {
          out.reserve(devs.size());
          for (size_t i = 0; i < devs.size(); ++i) {
            out.push_back(
                query_metal_device_info(devs[i], static_cast<int>(i)));
          }
        } catch (...) {
          release_retained_devices(devs);
          throw;
        }
        release_retained_devices(devs);
      }
      cached_devs_ = std::move(out);
      cached_enum_done_ = true;
    }
    return cached_devs_;
  }

  std::shared_ptr<MetalDeviceContext> get_or_create(int ordinal) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = contexts_.find(ordinal);
    if (it != contexts_.end()) {
      return it->second;
    }

    auto ctx = std::make_shared<MetalDeviceContext>();
    id<MTLDevice> chosen = nil;
    size_t n_devs = 0u;
    {
      ScopedAutoreleasePool pool;
      std::vector<id<MTLDevice>> devs = copy_all_retained_devices();
      n_devs = devs.size();
      if (ordinal >= 0 && static_cast<size_t>(ordinal) < n_devs) {
        chosen = devs[static_cast<size_t>(ordinal)];
        objc_retain_if_mrc(chosen);
      }
      release_retained_devices(devs);
    }
    if (chosen == nil) {
      throw std::runtime_error("Requested Metal device index " +
                               std::to_string(ordinal) + " not found (" +
                               std::to_string(n_devs) + " available)");
    }

    ctx->init(ordinal, chosen, archive_);  // Transfers +1 ownership to ctx.
    contexts_.emplace(ordinal, ctx);
    return ctx;
  }

 private:
  std::mutex mu_;
  std::shared_ptr<tvb::gpu::ShaderArchive> archive_;
  bool cached_enum_done_ = false;
  std::vector<MetalDeviceInfo> cached_devs_;
  std::unordered_map<int, std::shared_ptr<MetalDeviceContext>> contexts_;
};

}  // namespace

std::vector<MetalDeviceInfo> enumerate_metal_devices(
    tvb::gpu::GpuContext &gpu_ctx) {
  return MetalDeviceCache::for_context(gpu_ctx)->enumerate();
}

std::vector<MetalDeviceInfo> enumerate_metal_devices() {
  return enumerate_metal_devices(tvb::gpu::GpuContext::default_context());
}

bool is_metal_supported(tvb::gpu::GpuContext &gpu_ctx) {
  auto arch = gpu_ctx.try_shader_archive_ptr();
  return arch != nullptr && arch->has_core_sweep_msl() &&
         !enumerate_metal_devices(gpu_ctx).empty();
}

bool is_metal_supported() {
  return is_metal_supported(tvb::gpu::GpuContext::default_context());
}

void execute_metal_groups(
    tvb::gpu::GpuContext &gpu_ctx, const CompiledNetwork &net,
    const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre,
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<size_t> &groups_to_run,
    std::vector<uint8_t> &completed_groups, SweepResult &result,
    const std::function<void()> &check_interrupt_cb) {
  if (groups_to_run.empty()) return;

  const int dev_idx = resolved_dev.device.device_index;
  if (dev_idx < 0) {
    throw std::runtime_error("no Metal device resolved for sweep execution");
  }

  auto ctx = MetalDeviceCache::for_context(gpu_ctx)->get_or_create(dev_idx);
  std::lock_guard<std::mutex> exec_lk(ctx->exec_mu);

  const uint64_t max_ssbo = std::max<uint64_t>(4096ull, ctx->max_buffer_length);
  const uint64_t max_alloc = max_ssbo;
  const uint64_t dev_local =
      (ctx->recommended_max_working_set_size > 0u)
          ? std::max<uint64_t>(
                4096ull,
                std::min<uint64_t>(max_ssbo,
                                   ctx->recommended_max_working_set_size))
          : max_ssbo;
  const uint32_t max_wg_x = 65535u;

  gpu_sweep::execute_gpu_groups_with_runner(
      net, plan, cfg, pre, max_ssbo, max_alloc, dev_local, max_wg_x,
      groups_to_run, completed_groups, result, check_interrupt_cb,
      [&](const gpu_sweep::ArenaPlan &ap,
          const gpu_sweep::GpuPreparedBatchPlan &bp, uint32_t *out_dst,
          uint32_t *flags_dst, uint32_t *mf_dst) {
        ctx->run_batch(ap, bp, out_dst, flags_dst, mf_dst, check_interrupt_cb);
      },
      /*override_b_cap=*/0u,
      /*prebuilt_ap=*/nullptr);
}

void execute_metal_groups(
    const CompiledNetwork &net, const MonitorPlan &plan,
    const SweepConfig &cfg, const sweep_detail::SweepPrecomputed &pre,
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<size_t> &groups_to_run,
    std::vector<uint8_t> &completed_groups, SweepResult &result,
    const std::function<void()> &check_interrupt_cb) {
  execute_metal_groups(tvb::gpu::GpuContext::default_context(), net, plan, cfg,
                       pre, resolved_dev, groups_to_run, completed_groups,
                       result, check_interrupt_cb);
}

void execute_metal_dl_tape(
    tvb::gpu::GpuContext &gpu_ctx, const ResolvedSweepDevice &resolved_dev,
    const std::vector<uint32_t> &static_words,
    const std::vector<uint32_t> &sim_init_words,
    const std::vector<uint32_t> &mf_init_words, const uint32_t *cmd_meta_ptr,
    size_t n_cmds, const uint32_t *pc_words_ptr, uint32_t sim_total_words,
    uint32_t mf_total_words, uint32_t out_total_words,
    uint32_t flags_total_words, float *out_dst,
    const std::function<void()> &check_interrupt_cb) {
  auto arch = gpu_ctx.try_shader_archive_ptr();
  if (arch == nullptr || !arch->has_all_dl_msl()) {
    throw std::runtime_error("DL Metal MSL shaders unavailable");
  }
  const int dev_idx = resolved_dev.device.device_index;
  if (dev_idx < 0) {
    throw std::runtime_error("no Metal device resolved for DL tape execution");
  }

  auto ctx = MetalDeviceCache::for_context(gpu_ctx)->get_or_create(dev_idx);
  std::lock_guard<std::mutex> exec_lk(ctx->exec_mu);

  gpu_sweep::GpuPreparedBatchPlan bp;
  const uint32_t used_dl_mask = gpu_sweep::build_dl_tape_batch_plan(
      static_words, sim_init_words, mf_init_words, cmd_meta_ptr, n_cmds,
      pc_words_ptr, sim_total_words, mf_total_words, out_total_words,
      flags_total_words, /*max_wg_x=*/65535u, /*insert_barriers=*/true, bp);

  std::vector<uint32_t> out_words(out_total_words, 0u);
  gpu_sweep::ArenaPlan dummy_ap;
  ctx->run_batch(dummy_ap, bp, out_words.empty() ? nullptr : out_words.data(),
                 nullptr, nullptr, check_interrupt_cb, /*is_dl=*/true,
                 used_dl_mask);
  if (out_dst != nullptr && out_total_words > 0u) {
    std::memcpy(out_dst, out_words.data(),
                static_cast<size_t>(out_total_words) * sizeof(float));
  }
}

void execute_metal_dl_tape(
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<uint32_t> &static_words,
    const std::vector<uint32_t> &sim_init_words,
    const std::vector<uint32_t> &mf_init_words, const uint32_t *cmd_meta_ptr,
    size_t n_cmds, const uint32_t *pc_words_ptr, uint32_t sim_total_words,
    uint32_t mf_total_words, uint32_t out_total_words,
    uint32_t flags_total_words, float *out_dst,
    const std::function<void()> &check_interrupt_cb) {
  execute_metal_dl_tape(tvb::gpu::GpuContext::default_context(), resolved_dev,
                        static_words, sim_init_words, mf_init_words,
                        cmd_meta_ptr, n_cmds, pc_words_ptr, sim_total_words,
                        mf_total_words, out_total_words, flags_total_words,
                        out_dst, check_interrupt_cb);
}

}  // namespace tvb::ir::metal

#endif  // defined(__APPLE__) && !defined(__EMSCRIPTEN__)
