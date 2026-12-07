#pragma once
// Standalone TVB Differentiable Brain-IR Core Spec & Host Preprocessing Helpers.
// Supports `cpu-openmp` (OMP SIMD + L3-cache-resident), `vulkan` (SPIR-V), and `metal` (macOS).
// Zero external tensor framework dependencies.

#include "tvb_trn_vk_api.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace tvb::trn {

// 64-byte cache-line aligned allocator for AVX2 / NEON / OpenMP SIMD loops.
template <typename T, size_t Align = 64>
struct AlignedAllocator {
  using value_type = T;
  AlignedAllocator() noexcept = default;
  template <typename U>
  AlignedAllocator(const AlignedAllocator<U, Align> &) noexcept {}

  T *allocate(size_t n) {
    if (n == 0) return nullptr;
    void *p = ::operator new(n * sizeof(T), std::align_val_t{Align});
    return static_cast<T *>(p);
  }
  void deallocate(T *p, size_t) noexcept {
    ::operator delete(p, std::align_val_t{Align});
  }
  template <typename U>
  struct rebind {
    using other = AlignedAllocator<U, Align>;
  };
  template <typename U>
  bool operator==(const AlignedAllocator<U, Align> &) const noexcept { return true; }
  template <typename U>
  bool operator!=(const AlignedAllocator<U, Align> &) const noexcept { return false; }
};

template <typename T>
using AlignedVec = std::vector<T, AlignedAllocator<T, 64>>;

inline int resolve_num_threads(int requested) {
  if (requested > 0) return requested;
  const char *vars[] = {"TVB_NUM_THREADS", "OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK"};
  for (const char *name : vars) {
    if (const char *val = std::getenv(name)) {
      const int parsed = std::atoi(val);
      if (parsed > 0) return parsed;
    }
  }
#if defined(_OPENMP)
  return std::max(1, omp_get_max_threads());
#else
  unsigned hc = std::thread::hardware_concurrency();
  return hc > 0 ? static_cast<int>(hc) : 4;
#endif
}

template <typename Fn>
inline void parallel_for_static(int begin, int end, int n_threads, Fn &&fn) {
  if (end <= begin) return;
  const int nt = resolve_num_threads(n_threads);
  if (nt <= 1 || end - begin <= 1) {
    for (int i = begin; i < end; ++i) fn(i, 0);
    return;
  }
#if defined(_OPENMP)
  #pragma omp parallel num_threads(nt)
  {
    const int tid = omp_get_thread_num();
    #pragma omp for schedule(static)
    for (int i = begin; i < end; ++i) {
      fn(i, tid);
    }
  }
#else
  const int workers = std::min(nt, end - begin);
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(workers));
  for (int t = 0; t < workers; ++t) {
    pool.emplace_back([&, t, workers]() {
      const int total = end - begin;
      const int chunk = (total + workers - 1) / workers;
      const int s = begin + t * chunk;
      const int e = std::min(end, s + chunk);
      for (int i = s; i < e; ++i) fn(i, t);
    });
  }
  for (auto &th : pool) th.join();
#endif
}

template <typename Fn>
inline void parallel_for_episodes(int begin, int end, int n_threads,
                                  bool deterministic_static, Fn &&fn) {
  if (end <= begin) return;
  if (deterministic_static) {
    parallel_for_static(begin, end, n_threads, std::forward<Fn>(fn));
    return;
  }
  const int nt = resolve_num_threads(n_threads);
  if (nt <= 1 || end - begin <= 1) {
    for (int i = begin; i < end; ++i) fn(i, 0);
    return;
  }
#if defined(_OPENMP)
  #pragma omp parallel num_threads(nt)
  {
    const int tid = omp_get_thread_num();
    #pragma omp for schedule(dynamic, 1)
    for (int i = begin; i < end; ++i) {
      fn(i, tid);
    }
  }
#else
  parallel_for_static(begin, end, nt, std::forward<Fn>(fn));
#endif
}

inline std::string lower_ascii(std::string s) {
  for (char &ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return s;
}

struct DeviceInfo {
  int index = 0;
  std::string name;
  std::string description;
  std::string backend;  // "cpu-openmp" | "vulkan" | "metal"
  std::string kind;     // "cpu" | "gpu" | "igpu"
  size_t mem_free = 0;
  size_t mem_total = 0;
  bool is_software_rasterizer = false;
};

inline std::string detect_cpu_brand() {
#if defined(__APPLE__)
  char buf[256] = {};
  size_t len = sizeof(buf);
  if (::sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) == 0 && buf[0] != '\0') {
    return std::string(buf) + " (OpenMP SIMD)";
  }
#elif defined(__linux__)
  if (FILE *fp = std::fopen("/proc/cpuinfo", "r")) {
    char buf[512];
    while (std::fgets(buf, sizeof(buf), fp)) {
      if (std::strncmp(buf, "model name", 10) == 0) {
        if (const char *col = std::strchr(buf, ':')) {
          std::string s(col + 1);
          while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
          size_t p = s.find_first_not_of(" \t");
          std::fclose(fp);
          return p == std::string::npos ? "CPU" : s.substr(p);
        }
      }
    }
    std::fclose(fp);
  }
#endif
  return "Host CPU (OpenMP SIMD)";
}

struct MetalDeviceSummary {
  int ordinal = 0;
  std::string name;
  std::string kind;
  size_t mem_free = 0;
  size_t mem_total = 0;
};

#if defined(__APPLE__)
std::vector<MetalDeviceSummary> enumerate_metal_devices();
#else
inline std::vector<MetalDeviceSummary> enumerate_metal_devices() {
  return {};
}
#endif

inline std::vector<DeviceInfo> enumerate_devices() {
  std::vector<DeviceInfo> out;
  {
    DeviceInfo cpu;
    cpu.index = 0;
    cpu.name = "CPU";
    cpu.description = detect_cpu_brand();
    cpu.backend = "cpu-openmp";
    cpu.kind = "cpu";
    cpu.mem_free = 0;
    cpu.mem_total = 0;
    cpu.is_software_rasterizer = false;
    out.push_back(std::move(cpu));
  }
  auto append_vk = [&]() {
    const auto vk_devs = vk::VkCtx::enumerate();
    for (const auto &vd : vk_devs) {
      DeviceInfo d;
      d.index = static_cast<int>(out.size());
      d.name = "Vulkan" + std::to_string(vd.ordinal);
      d.description = vd.name;
      d.backend = "vulkan";
      d.kind = vd.kind;
      d.mem_free = vd.mem_free;
      d.mem_total = vd.mem_total;
      d.is_software_rasterizer = vd.is_software;
      out.push_back(std::move(d));
    }
  };
  auto append_mtl = [&]() {
    const auto mtl_devs = enumerate_metal_devices();
    for (const auto &md : mtl_devs) {
      DeviceInfo d;
      d.index = static_cast<int>(out.size());
      d.name = "Metal" + std::to_string(md.ordinal);
      d.description = md.name;
      d.backend = "metal";
      d.kind = md.kind;
      d.mem_free = md.mem_free;
      d.mem_total = md.mem_total;
      d.is_software_rasterizer = false;
      out.push_back(std::move(d));
    }
  };
#if defined(__APPLE__)
  append_mtl();
  append_vk();
#else
  append_vk();
  append_mtl();
#endif
  return out;
}

inline int parse_optional_ordinal(const std::string &key, size_t plen,
                                  const std::string &orig_spec) {
  if (key.size() == plen) return -1;
  size_t pos = plen;
  if (key[pos] == ':') ++pos;
  if (pos >= key.size()) {
    throw std::invalid_argument("Invalid backend ordinal in spec: '" + orig_spec + "'");
  }
  for (size_t i = pos; i < key.size(); ++i) {
    if (!std::isdigit(static_cast<unsigned char>(key[i]))) {
      throw std::invalid_argument("Invalid backend spec: '" + orig_spec +
                                  "' (expected 'cpu-openmp', 'vulkan[:idx]', 'metal[:idx]', or 'auto')");
    }
  }
  int ord = -1;
  try {
    ord = std::stoi(key.substr(pos));
  } catch (const std::exception &) {
    throw std::invalid_argument("Out-of-range backend ordinal in spec: '" + orig_spec + "'");
  }
  if (ord < 0) {
    throw std::invalid_argument("Negative backend ordinal in spec: '" + orig_spec + "'");
  }
  return ord;
}

inline std::pair<std::string, int> parse_backend_spec(const std::string &spec_in) {
  std::string key = lower_ascii(spec_in.empty() ? std::string("auto") : spec_in);
  if (key == "cpu" || key == "cpu-openmp" || key == "openmp" || key == "omp" || key == "cpp") {
    return {"cpu-openmp", 0};
  }
  if (key == "auto") {
    const auto devs = enumerate_devices();
#if defined(__APPLE__)
    for (const auto &d : devs) {
      if (d.backend == "metal" && !d.is_software_rasterizer) {
        return {"metal", -1};
      }
    }
#endif
    for (const auto &d : devs) {
      if (d.backend == "vulkan" && !d.is_software_rasterizer) {
        return {"vulkan", -1};
      }
    }
    return {"cpu-openmp", 0};
  }
  if (key.rfind("vulkan", 0) == 0) {
    return {"vulkan", parse_optional_ordinal(key, 6u, spec_in)};
  }
  if (key.rfind("metal", 0) == 0 || key.rfind("mtl", 0) == 0) {
    const size_t plen = (key.rfind("metal", 0) == 0) ? 5u : 3u;
    const int ord = parse_optional_ordinal(key, plen, spec_in);
#if defined(__APPLE__)
    return {"metal", ord};
#else
    (void)ord;
    throw std::runtime_error(
        "Standalone Metal backend is only available on macOS; "
        "use 'cpu-openmp' or 'vulkan'.");
#endif
  }
  throw std::invalid_argument("Unknown standalone backend spec: '" + spec_in +
                              "' (expected 'cpu-openmp', 'vulkan', 'metal', or 'auto')");
}

// Cortical ROI indices matching vsearch/agent.py:51-68
inline constexpr int kRoiRCca = 3;
inline constexpr int kRoiRFef = 7;
inline constexpr int kRoiRPcip = 14;
inline constexpr int kRoiRPcs = 16;
inline constexpr int kRoiRPfc = 18;
inline constexpr int kRoiRTci = 31;
inline constexpr int kRoiRV1 = 35;
inline constexpr int kRoiRV2 = 36;
inline constexpr int kRoiLOffset = 38;

struct CtMhsaIrConfig {
  int n_nodes = 38;
  int n_heads = 2;
  int d_k = 32;
  int d_v = 32;
  int d_model = 64;
  int batch_size = 1;
  int horizon = 4;
  int act_kind = 0;  // 0:relu, 1:elup1, 2:linear, 3:tanh
  bool delta_rule = true;
  bool norm_kq = true;
  bool use_block_residual = true;
  bool use_ln = false;
  bool per_region_weights = true;
  float input_sat = 3.0f;
  float proj_scale = 1.0f;
  std::vector<float> lam;
  std::vector<float> leak;
};

inline void validate_ct_mhsa_session_config_and_csr(
    const CtMhsaIrConfig &cfg,
    const std::vector<float> &csr_weights,
    const std::vector<int32_t> &csr_indices,
    const std::vector<int32_t> &csr_indptr,
    const std::vector<int32_t> &csr_idelays,
    const char *backend_name) {
  auto fail = [&](const std::string &msg) {
    throw std::invalid_argument(std::string(backend_name) + ": " + msg);
  };
  if (cfg.batch_size < 1 || cfg.n_nodes < 1 || cfg.n_heads < 1 || cfg.horizon < 1) {
    fail("batch_size, n_nodes, n_heads, horizon must be >= 1");
  }
  if (cfg.d_k < 1 || cfg.d_k > 64 || cfg.d_v < 1 || cfg.d_v > 64 ||
      cfg.d_model < 1 || cfg.d_model > 128) {
    fail("requires 1 <= d_k <= 64, 1 <= d_v <= 64, 1 <= d_model <= 128");
  }
  if (static_cast<int>(cfg.lam.size()) < cfg.n_nodes ||
      static_cast<int>(cfg.leak.size()) < cfg.n_nodes) {
    fail("lam and leak must have length >= n_nodes");
  }
  if (csr_indices.size() != csr_weights.size() || csr_idelays.size() != csr_weights.size()) {
    fail("CSR weights, indices, idelays length mismatch");
  }
  if (csr_indptr.size() != static_cast<size_t>(cfg.n_nodes + 1) || csr_indptr[0] != 0 ||
      csr_indptr.back() != static_cast<int32_t>(csr_weights.size())) {
    fail("invalid csr_indptr");
  }
  for (int i = 0; i < cfg.n_nodes; ++i) {
    if (csr_indptr[i] > csr_indptr[i + 1]) {
      fail("csr_indptr must be non-decreasing");
    }
  }
  for (size_t k = 0; k < csr_weights.size(); ++k) {
    if (csr_indices[k] < 0 || csr_indices[k] >= cfg.n_nodes) {
      fail("csr_indices out of bounds [0, n_nodes)");
    }
    if (csr_idelays[k] < 0 || csr_idelays[k] >= cfg.horizon) {
      fail("csr_idelays out of bounds [0, horizon)");
    }
  }
}

struct VisualSearchConfig {
  int n_regions = 38;
  int n_heads = 2;
  int d_k = 32;
  int d_v = 32;
  int d_model = 64;
  int act_kind = 0;  // 0=relu, 1=elup1, 2=linear, 3=tanh
  bool delta_rule = true;
  bool norm_kq = true;
  bool use_block_residual = true;
  bool use_ln = false;
  bool per_region_weights = true;
  int steps_per_token = 10;

  int image_size = 128;
  int patch_size = 24;
  int periph_grid = 8;
  int n_tasks = 6;
  int n_classes = 2;
  int fovea_c1 = 16;
  int fovea_c2 = 32;
  int periph_channels = 32;
  float coupling_g = 0.7f;
  float saccade_max_step = 1.35f;
  float prior_anat_std = 0.25f;
  bool allow_new_pos_edges = true;
  float prior_new_mean = -6.5f;
  float prior_new_std = 0.5f;
  bool freeze_kv = true;
  bool use_topdown_gain = false;
  std::string action_mode = "delta";  // "delta" | "tanh_abs" | "grid64"
  bool use_periph_radial = false;
  bool freeze_conn = false;
  bool transient_precue = false;
  bool bilateral_mode = false;
  bool symmetric_motor = false;
  float ior_suppression = 0.0f;
  float cortical_noise_std = 0.0f;
  float target_present_prob = 1.0f;

  // Configurable cortical ROI anchors (default CoCoMac-38 / -76 layout)
  int roi_r_v1 = kRoiRV1;
  int roi_r_v2 = kRoiRV2;
  int roi_r_fef = kRoiRFef;
  int roi_r_pcip = kRoiRPcip;
  int roi_r_tci = kRoiRTci;
  int roi_r_pfc = kRoiRPfc;
  int roi_r_cca = kRoiRCca;
  int roi_l_v1 = kRoiLOffset + kRoiRV1;
  int roi_l_v2 = kRoiLOffset + kRoiRV2;
  int roi_l_fef = kRoiLOffset + kRoiRFef;
  int roi_l_pcip = kRoiLOffset + kRoiRPcip;
  int roi_l_tci = kRoiLOffset + kRoiRTci;
  int roi_l_pfc = kRoiLOffset + kRoiRPfc;
  int roi_l_cca = kRoiLOffset + kRoiRCca;

  uint32_t pack_sensory_rois_r() const {
    return (1u << 30u) |
           static_cast<uint32_t>(roi_r_v1 & 0x3FF) |
           (static_cast<uint32_t>(roi_r_pcip & 0x3FF) << 10u) |
           (static_cast<uint32_t>(roi_r_pfc & 0x3FF) << 20u);
  }
  uint32_t pack_sensory_rois_l() const {
    return (1u << 30u) |
           static_cast<uint32_t>(roi_l_v1 & 0x3FF) |
           (static_cast<uint32_t>(roi_l_pcip & 0x3FF) << 10u) |
           (static_cast<uint32_t>(roi_l_pfc & 0x3FF) << 20u);
  }

  float kl_beta = 1e-4f;
  float info_reward = 2.0f;
  float foveate_reward = 0.0f;
  float term_reward = 1.5f;
  float step_cost = 0.02f;
  float pol_coef = 1.0f;
  float val_coef = 0.25f;
  float ent_coef = 0.005f;
  float gamma = 0.99f;
  float gae_lam = 0.95f;
  float grad_clip = 1.0f;

  int action_mode_id() const {
    if (action_mode == "delta") return 0;
    if (action_mode == "tanh_abs") return 1;
    if (action_mode == "grid64") return 2;
    throw std::invalid_argument("Unknown action_mode: " + action_mode);
  }
};

// Ordered Parameter Descriptor Table (mirrors VisualSearchParams PyTree fields)
struct ParamSlotSpec {
  std::string name;
  size_t nelem = 0;
  size_t offset = 0;        // offset in unified parameter buffer (aligned to 16 floats)
  size_t grad_offset = 0;   // offset in contiguous trainable gradient/AdamW buffer
  bool trainable = false;
};

struct ParamLayout {
  std::vector<ParamSlotSpec> slots;
  std::map<std::string, size_t> index_by_name;
  std::vector<size_t> trainable_slot_indices;
  size_t total_param_floats = 0;
  size_t total_grad_floats = 0;

  static size_t align16(size_t n) { return (n + 15u) & ~size_t(15u); }

  void build(const VisualSearchConfig &cfg) {
    slots.clear();
    index_by_name.clear();
    trainable_slot_indices.clear();
    total_param_floats = 0;
    total_grad_floats = 0;

    const int N = cfg.n_regions;
    const int H = cfg.n_heads;
    const int dk = cfg.d_k;
    const int dv = cfg.d_v;
    const int D = cfg.d_model;
    const int hn_w = cfg.per_region_weights ? (H * N) : H;
    const int hm = cfg.bilateral_mode ? 2 : 1;
    const int cp_in = cfg.use_periph_radial ? 17 : 15;
    const int c1 = cfg.fovea_c1;
    const int c2 = cfg.fovea_c2;
    const int pc = cfg.periph_channels;
    const int g64 = cfg.periph_grid * cfg.periph_grid;
    const bool train_kv = !cfg.freeze_kv;
    const bool train_conn = !cfg.freeze_conn;
    const bool use_td = cfg.use_topdown_gain;
    const bool use_grid = (cfg.action_mode == "grid64");

    auto reg = [&](const std::string &nm, size_t n, bool tr) {
      ParamSlotSpec s;
      s.name = nm;
      s.nelem = n;
      s.offset = total_param_floats;
      total_param_floats += align16(n);
      s.trainable = tr;
      if (tr) {
        s.grad_offset = total_grad_floats;
        total_grad_floats += align16(n);
        trainable_slot_indices.push_back(slots.size());
      }
      index_by_name[nm] = slots.size();
      slots.push_back(std::move(s));
    };

    reg("core.W_Q", static_cast<size_t>(hn_w) * D * dk, true);
    reg("core.W_K", static_cast<size_t>(hn_w) * D * dk, train_kv);
    reg("core.W_V", static_cast<size_t>(hn_w) * D * dv, train_kv);
    reg("core.W_Y", static_cast<size_t>(hn_w) * dv * D, true);
    reg("core.ln_gamma", D, false);
    reg("core.ln_beta", D, false);

    reg("conn_mu", static_cast<size_t>(N) * N, train_conn);
    reg("conn_logvar", static_cast<size_t>(N) * N, train_conn);

    reg("fovea_conv1_w", static_cast<size_t>(9 * 3) * c1, true);
    reg("fovea_conv1_b", c1, true);
    reg("fovea_conv2_w", static_cast<size_t>(9 * c1) * c2, true);
    reg("fovea_conv2_b", c2, true);
    reg("fovea_out_w", static_cast<size_t>(4 * c2) * D, true);
    reg("fovea_out_b", D, true);
    reg("fovea_ln_gamma", D, true);
    reg("fovea_ln_beta", D, true);

    reg("periph_conv_w", static_cast<size_t>(cp_in) * pc, true);
    reg("periph_conv_b", pc, true);
    reg("periph_out_w", static_cast<size_t>(2 * pc) * D, true);
    reg("periph_out_b", D, true);
    reg("periph_ln_gamma", D, true);
    reg("periph_ln_beta", D, true);

    reg("pos_embed_w", static_cast<size_t>(2) * D, true);
    reg("pos_embed_b", D, true);
    reg("task_embed", static_cast<size_t>(cfg.n_tasks) * D, true);

    reg("head_answer_w", static_cast<size_t>(2 * hm * D) * cfg.n_classes, true);
    reg("head_answer_b", cfg.n_classes, true);
    reg("head_saccade_w", static_cast<size_t>(hm * D) * 2, !use_grid);
    reg("head_saccade_b", 2, !use_grid);
    reg("saccade_log_std", 2, !use_grid);
    reg("head_value_w", static_cast<size_t>(hm * D) * 1, true);
    reg("head_value_b", 1, true);

    reg("cue_fovea_w", static_cast<size_t>(D) * c2, use_td);
    reg("cue_fovea_b", c2, use_td);
    reg("cue_periph_w", static_cast<size_t>(D) * pc, use_td);
    reg("cue_periph_b", pc, use_td);
    reg("head_priority_w", static_cast<size_t>(2 * hm * D) * g64, use_grid);
    reg("head_priority_b", g64, use_grid);
  }

  const ParamSlotSpec &get(const std::string &nm) const {
    return slots.at(index_by_name.at(nm));
  }
  size_t off(const std::string &nm) const { return get(nm).offset; }
  size_t goff(const std::string &nm) const { return get(nm).grad_offset; }
};

namespace detail {

inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

inline float optax_warmup_cosine_lr(int step, float peak_value, int warmup_steps,
                                    int decay_steps, float end_value) {
  if (step < warmup_steps) {
    return peak_value * (static_cast<float>(step) / static_cast<float>(std::max(1, warmup_steps)));
  }
  if (step >= decay_steps) return end_value;
  const int span = std::max(1, decay_steps - warmup_steps);
  const double frac = static_cast<double>(step - warmup_steps) / static_cast<double>(span);
  const double cosine = 0.5 * (1.0 + std::cos(3.14159265358979323846 * frac));
  return static_cast<float>((static_cast<double>(peak_value) - end_value) * cosine + end_value);
}

struct HostBatch {
  int B = 0;
  std::vector<float> images;
  std::vector<int32_t> task_ids;
  std::vector<int32_t> labels;
};

inline HostBatch generate_batch_cpp(std::mt19937_64 &rng, int batch_size, int n_objects,
                                    const std::string &search_mode,
                                    float target_present_prob = 1.0f) {
  if (batch_size < 0) {
    throw std::invalid_argument("generate_batch_cpp: batch_size must be >= 0");
  }
  if (n_objects < 0 || n_objects > 32) {
    throw std::invalid_argument("generate_batch_cpp: n_objects must be in [0, 32]");
  }
  constexpr int kImg = 128;
  constexpr int kCell = 16;
  static constexpr int kOuterCells[32][2] = {
      {1, 1}, {2, 1}, {3, 1}, {4, 1}, {5, 1}, {6, 1},
      {1, 2}, {2, 2}, {3, 2}, {4, 2}, {5, 2}, {6, 2},
      {1, 3}, {2, 3},                 {5, 3}, {6, 3},
      {1, 4}, {2, 4},                 {5, 4}, {6, 4},
      {1, 5}, {2, 5}, {3, 5}, {4, 5}, {5, 5}, {6, 5},
      {1, 6}, {2, 6}, {3, 6}, {4, 6}, {5, 6}, {6, 6},
  };
  static constexpr float kColors[3][3] = {
      {1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f},
      {0.0f, 0.0f, 1.0f},
  };

  HostBatch out;
  out.B = batch_size;
  out.images.assign(static_cast<size_t>(batch_size) * kImg * kImg * 3, 0.0f);
  out.task_ids.resize(batch_size);
  out.labels.resize(batch_size);

  std::array<int, 32> perm;
  std::iota(perm.begin(), perm.end(), 0);
  std::uniform_int_distribution<int> d_task(0, 5);
  std::uniform_int_distribution<int> d_bin(0, 1);
  std::uniform_int_distribution<int> d_jit(-1, 1);
  std::uniform_int_distribution<int> d_col(1, 2);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);

  for (int b = 0; b < batch_size; ++b) {
    for (int i = 0; i < n_objects; ++i) {
      std::uniform_int_distribution<int> d_idx(i, 31);
      std::swap(perm[i], perm[d_idx(rng)]);
    }
    const int task_id = d_task(rng);
    const bool present = (target_present_prob >= 1.0f) ? true : (u01(rng) < target_present_prob);
    const int label = present ? d_bin(rng) : 2;
    const int target_color = task_id / 2;
    const int target_shape = task_id % 2;
    out.task_ids[b] = task_id;
    out.labels[b] = label;

    float *img = out.images.data() + static_cast<size_t>(b) * kImg * kImg * 3;
    for (int o = 0; o < n_objects; ++o) {
      const int kx = kOuterCells[perm[o]][0];
      const int ky = kOuterCells[perm[o]][1];
      const int jx = d_jit(rng);
      const int jy = d_jit(rng);

      int c_id = target_color, s_id = target_shape, b_id = present ? label : 0;
      if (!present || o > 0) {
        const int other_col = (target_color + d_col(rng)) % 3;
        const int rand_sh = d_bin(rng);
        b_id = d_bin(rng);
        if (search_mode == "feature") {
          c_id = other_col;
          s_id = rand_sh;
        } else {
          const bool flip = (o % 2) == 1;
          c_id = flip ? target_color : other_col;
          s_id = flip ? (1 - target_shape) : target_shape;
        }
      }

      const int x0 = kx * kCell;
      const int y0 = ky * kCell;
      const float *col = kColors[c_id];
      for (int yy = 0; yy < kCell; ++yy) {
        const int dy = yy - (8 + jy);
        for (int xx = 0; xx < kCell; ++xx) {
          const int dx = xx - (8 + jx);
          bool frame = false;
          if (s_id == 0) {
            const int r2 = dx * dx + dy * dy;
            frame = (r2 >= 16 && r2 <= 39);
          } else {
            const int cheb = std::max(std::abs(dx), std::abs(dy));
            frame = (cheb >= 5 && cheb <= 6);
          }
          const bool bar = (b_id == 0) ? (dy == 0 && std::abs(dx) <= 2)
                                       : (dx == 0 && std::abs(dy) <= 2);
          if (frame || bar) {
            const size_t px = (static_cast<size_t>(y0 + yy) * kImg + (x0 + xx)) * 3;
            img[px + 0] = col[0];
            img[px + 1] = col[1];
            img[px + 2] = col[2];
          }
        }
      }
    }
  }
  return out;
}

inline void extract_patch_one(const float *img_b, int H, int W, int C,
                              float pos_x, float pos_y, int patch_size,
                              float *dst_b, float &presence_out) {
  const size_t patch_elems = static_cast<size_t>(patch_size) * patch_size * C;
  const float inv_p = 1.0f / static_cast<float>(patch_elems);
  const float cx = (pos_x + 1.0f) * 0.5f * static_cast<float>(W);
  const float cy = (pos_y + 1.0f) * 0.5f * static_cast<float>(H);
  const int sx = std::max(0, std::min(W - patch_size, static_cast<int>(std::floor(cx - static_cast<float>(patch_size / 2)))));
  const int sy = std::max(0, std::min(H - patch_size, static_cast<int>(std::floor(cy - static_cast<float>(patch_size / 2)))));
  double sum = 0.0;
  for (int py = 0; py < patch_size; ++py) {
    const float *src_row = img_b + (static_cast<size_t>(sy + py) * W + sx) * C;
    float *dst_row = dst_b + static_cast<size_t>(py) * patch_size * C;
    const size_t row_floats = static_cast<size_t>(patch_size) * C;
    std::copy_n(src_row, row_floats, dst_row);
    for (size_t k = 0; k < row_floats; ++k) sum += dst_row[k];
  }
  presence_out = std::max(0.0f, std::min(1.0f, static_cast<float>(sum) * inv_p * 20.0f));
}

inline void update_visited_foot_one(int G, int W, float px, float py,
                                    const float *visited_in, float *visited_out) {
  const int cw = W / G;
  for (int gy_i = 0; gy_i < G; ++gy_i) {
    const float gy = ((static_cast<float>(gy_i * cw) + cw * 0.5f + 0.5f) / static_cast<float>(W)) * 2.0f - 1.0f;
    const float dy = gy - py;
    for (int gx_i = 0; gx_i < G; ++gx_i) {
      const float gx = ((static_cast<float>(gx_i * cw) + cw * 0.5f + 0.5f) / static_cast<float>(W)) * 2.0f - 1.0f;
      const float dx = gx - px;
      const float foot = std::exp(-12.0f * (dx * dx + dy * dy));
      const int idx = gy_i * G + gx_i;
      visited_out[idx] = visited_in ? std::max(visited_in[idx], foot) : foot;
    }
  }
}

inline void compute_periph_features_one(
    const float *img_b, int H, int W, int C, int G,
    float px, float py, const float *vis_b, bool use_radial, int hemifield_filter,
    float *pin_out, float *mask_out, float &inv_mask_sum_out, float &pres_out,
    bool mirror_x = false, float ior_suppression = 0.0f) {
  const int ch = H / G;
  const int cw = W / G;
  const int cp_in = use_radial ? 17 : 15;
  const float inv_tile = 1.0f / static_cast<float>(ch * cw);
  float mask_sum = 0.0f;

  for (int gy_i = 0; gy_i < G; ++gy_i) {
    const float gy = ((static_cast<float>(gy_i * cw) + cw * 0.5f + 0.5f) / static_cast<float>(W)) * 2.0f - 1.0f;
    const float ry = gy - py;
    for (int gx_i = 0; gx_i < G; ++gx_i) {
      const float gx = ((static_cast<float>(gx_i * cw) + cw * 0.5f + 0.5f) / static_cast<float>(W)) * 2.0f - 1.0f;
      const float rx = gx - px;
      const float gx_feat = mirror_x ? -gx : gx;
      const float rx_feat = mirror_x ? -rx : rx;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
      float mx = 0.0f, my = 0.0f, msum = 0.0f;
      for (int ty = 0; ty < ch; ++ty) {
        const float *row = img_b + (static_cast<size_t>(gy_i * ch + ty) * W + gx_i * cw) * C;
        for (int tx = 0; tx < cw; ++tx) {
          const float r = row[tx * 3 + 0];
          const float g = row[tx * 3 + 1];
          const float bl = row[tx * 3 + 2];
          s0 += r;
          s1 += g;
          s2 += bl;
          if (use_radial) {
            const float lum = r + g + bl;
            msum += lum;
            mx += lum * static_cast<float>(tx);
            my += lum * static_cast<float>(ty);
          }
        }
      }
      const float p0 = s0 * inv_tile, p1 = s1 * inv_tile, p2 = s2 * inv_tile;
      const float energy = p0 + p1 + p2;
      float mask = std::max(0.0f, std::min(1.0f, energy * 4.0f));
      if (hemifield_filter < 0) mask *= (gx < 0.0f ? 1.0f : 0.0f);
      else if (hemifield_filter > 0) mask *= (gx > 0.0f ? 1.0f : 0.0f);
      const float inv_e = 1.0f / (energy + 1e-5f);
      const float u0 = p0 * inv_e, u1 = p1 * inv_e, u2 = p2 * inv_e;
      const float near_f = std::exp(-12.0f * (rx * rx + ry * ry));
      const int cell_i = gy_i * G + gx_i;
      const float ior = vis_b ? std::max(near_f, vis_b[cell_i]) : near_f;

      float *fp = pin_out + static_cast<size_t>(cell_i) * cp_in;
      fp[0] = u0;  fp[1] = u1;  fp[2] = u2;  fp[3] = energy;
      fp[4] = rx_feat;  fp[5] = ry;  fp[6] = ior;
      fp[7] = u0 * rx_feat; fp[8] = u1 * rx_feat; fp[9] = u2 * rx_feat;
      fp[10] = u0 * ry; fp[11] = u1 * ry; fp[12] = u2 * ry;
      fp[13] = gx_feat; fp[14] = gy;
      if (use_radial) {
        const float msafe = std::max(msum, 1.0f);
        const float xb = mx / msafe, yb = my / msafe;
        float mr2 = 0.0f, mr4 = 0.0f;
        for (int ty = 0; ty < ch; ++ty) {
          const float *row = img_b + (static_cast<size_t>(gy_i * ch + ty) * W + gx_i * cw) * C;
          const float dyy = static_cast<float>(ty) - yb;
          for (int tx = 0; tx < cw; ++tx) {
            const float dxx = static_cast<float>(tx) - xb;
            const float r2 = dxx * dxx + dyy * dyy;
            const float lum = row[tx * 3 + 0] + row[tx * 3 + 1] + row[tx * 3 + 2];
            mr2 += lum * r2;
            mr4 += lum * r2 * r2;
          }
        }
        fp[15] = (mr2 / msafe / 40.0f) * mask;
        fp[16] = (mr4 / msafe / 2000.0f) * mask;
      }
      float eff_mask = mask;
      if (ior_suppression > 0.0f && vis_b) {
        const float vcl = std::max(0.0f, std::min(1.0f, vis_b[cell_i]));
        eff_mask *= std::max(1.0f - ior_suppression * vcl, 0.0f);
      }
      mask_out[cell_i] = eff_mask;
      mask_sum += mask;
    }
  }
  inv_mask_sum_out = 1.0f / (mask_sum + 1e-5f);
  pres_out = std::max(0.0f, std::min(1.0f, mask_sum));
}

inline void calculate_gae_cpp(const float *rewards, const float *values_pre,
                              const float *bootstrap, int B, int T,
                              float gamma, float gae_lam,
                              float *norm_adv_out, float *v_targets_out) {
  std::vector<float> adv(static_cast<size_t>(B) * T);
  double sum = 0.0;
  for (int b = 0; b < B; ++b) {
    float next_adv = 0.0f;
    for (int t = T - 1; t >= 0; --t) {
      const float v_cur = values_pre[static_cast<size_t>(b) * T + t];
      const float v_next = (t == T - 1) ? bootstrap[b] : values_pre[static_cast<size_t>(b) * T + t + 1];
      const float delta = rewards[static_cast<size_t>(b) * T + t] + gamma * v_next - v_cur;
      const float a = delta + gamma * gae_lam * next_adv;
      next_adv = a;
      adv[static_cast<size_t>(b) * T + t] = a;
      v_targets_out[static_cast<size_t>(b) * T + t] = a + v_cur;
      sum += a;
    }
  }
  const double n = static_cast<double>(adv.size());
  const double mean = sum / std::max(1.0, n);
  double var = 0.0;
  for (float v : adv) {
    const double d = static_cast<double>(v) - mean;
    var += d * d;
  }
  const float std_v = static_cast<float>(std::sqrt(var / std::max(1.0, n)));
  const float inv_s = 1.0f / (std_v + 1e-8f);
  for (size_t i = 0; i < adv.size(); ++i) {
    norm_adv_out[i] = (adv[i] - static_cast<float>(mean)) * inv_s;
  }
}

struct EdgeEntry {
  int32_t src = 0;
  int32_t lag = 1;
};

struct PrecomputedGraph {
  int N = 0;
  int max_lag = 1;
  std::vector<float> c_anat_masked;  // [N, N]
  std::vector<float> m_anat;         // [N, N]
  std::vector<float> m_new_raw;      // [N, N]
  std::vector<float> m_new;          // [N, N]
  std::vector<float> active_mask;    // [N, N]
  std::vector<float> mu0;            // [N, N]
  std::vector<float> inv_var0;       // [N, N]
  std::vector<float> log_var0;       // [N, N]
  std::vector<int32_t> lags;         // [N, N]
  // Incoming edges grouped by dst i: edge_offsets[i]..edge_offsets[i+1]
  std::vector<int32_t> in_offsets;
  std::vector<int32_t> in_srcs;
  std::vector<int32_t> in_lags;
  // Outgoing edges grouped by src j (for cache-friendly adjoint gather in backward):
  std::vector<int32_t> out_offsets;
  std::vector<int32_t> out_dsts;
  std::vector<int32_t> out_lags;

  void build(const VisualSearchConfig &cfg, const float *c_anat_nn, const int32_t *lags_nn) {
    N = cfg.n_regions;
    const int NN = N * N;
    c_anat_masked.assign(NN, 0.0f);
    m_anat.assign(NN, 0.0f);
    m_new_raw.assign(NN, 0.0f);
    m_new.assign(NN, 0.0f);
    active_mask.assign(NN, 0.0f);
    mu0.assign(NN, 0.0f);
    inv_var0.assign(NN, 1.0f);
    log_var0.assign(NN, 0.0f);
    lags.assign(lags_nn, lags_nn + NN);
    for (int idx = 0; idx < NN; ++idx) {
      if (lags[idx] < 1) {
        throw std::invalid_argument("PrecomputedGraph::build: lags entries must be >= 1");
      }
    }
    max_lag = lags.empty() ? 1 : (*std::max_element(lags.begin(), lags.end()) + 1);

    in_offsets.assign(N + 1, 0);
    in_srcs.clear();
    in_lags.clear();
    std::vector<std::vector<EdgeEntry>> out_tmp(N);

    for (int i = 0; i < N; ++i) {
      in_offsets[i] = static_cast<int32_t>(in_srcs.size());
      for (int j = 0; j < N; ++j) {
        const int idx = i * N + j;
        const float ca = c_anat_nn[idx];
        const float ma = (ca > 0.0f) ? 1.0f : 0.0f;
        const float mn = (!cfg.freeze_conn && cfg.allow_new_pos_edges && i != j && ma < 0.5f) ? 1.0f : 0.0f;
        const float act = ma + mn;
        m_anat[idx] = ma;
        m_new_raw[idx] = mn;
        m_new[idx] = mn;
        active_mask[idx] = cfg.freeze_conn ? ma : act;
        c_anat_masked[idx] = ca * ma;
        mu0[idx] = mn * cfg.prior_new_mean;
        const float v0 = ma * (cfg.prior_anat_std * cfg.prior_anat_std) +
                         mn * (cfg.prior_new_std * cfg.prior_new_std) +
                         (1.0f - active_mask[idx]) * 1.0f;
        inv_var0[idx] = 1.0f / v0;
        log_var0[idx] = std::log(v0);

        if (active_mask[idx] > 0.5f) {
          const int32_t lg = lags[idx];
          in_srcs.push_back(j);
          in_lags.push_back(lg);
          out_tmp[j].push_back({i, lg});
        }
      }
    }
    in_offsets[N] = static_cast<int32_t>(in_srcs.size());

    out_offsets.assign(N + 1, 0);
    out_dsts.clear();
    out_lags.clear();
    for (int j = 0; j < N; ++j) {
      out_offsets[j] = static_cast<int32_t>(out_dsts.size());
      for (const auto &e : out_tmp[j]) {
        out_dsts.push_back(e.src);
        out_lags.push_back(e.lag);
      }
    }
    out_offsets[N] = static_cast<int32_t>(out_dsts.size());
  }

  void update_schedule(bool freeze_conn, float prior_new_mean, float new_edge_scale) {
    const int NN = N * N;
    for (int idx = 0; idx < NN; ++idx) {
      const float mn_r = m_new_raw[idx];
      m_new[idx] = mn_r * new_edge_scale;
      active_mask[idx] = freeze_conn ? m_anat[idx] : (m_anat[idx] + mn_r * new_edge_scale);
      mu0[idx] = mn_r * prior_new_mean;
    }
  }
};

}  // namespace detail

// Result of standalone IR elementwise/LayerNorm/MatMul numerical check
struct IrOpsVerifyResult {
  std::string dev_name;
  float max_add_err = 0.0f;
  float max_mul_err = 0.0f;
  float max_tanh_err = 0.0f;
  float max_silu_err = 0.0f;
  float max_ln_err = 0.0f;
  float max_matmul_err = 0.0f;
};

// Base polymorphic CT-MHSA IR session interface shared across backends.
class CtMhsaSessionBase {
 public:
  virtual ~CtMhsaSessionBase() = default;
  virtual std::string backend_family() const = 0;
  virtual std::string device_name() const = 0;
  virtual std::string device_desc() const = 0;
  virtual bool primary_is_cpu() const = 0;
  virtual int last_fallback_nodes() const = 0;
  virtual const CtMhsaIrConfig &config() const = 0;
  virtual void reset(const std::vector<float> *custom_proj_weights = nullptr,
                     const std::vector<float> *y_init = nullptr,
                     const std::vector<float> *m_init = nullptr) = 0;
  virtual void step(int n_steps, const float *drive_bnd,
                    std::vector<float> &y_out_bnd, std::vector<float> &s_out_bnh) = 0;
};

// Outputs of multi-segment differentiable forward rollout
struct SegmentOutputs {
  std::vector<float> logits;   // [F, B, n_classes]
  std::vector<float> sacc;     // [F, B, sacc_dim]
  std::vector<float> values;   // [F, B]
  float kl = 0.0f;
  std::vector<float> x_tr;     // [T_tot, B, N, D] when want_traces
  std::vector<float> y_tr;     // [T_tot, B, N, D] when want_traces
  std::vector<float> surp_tr;  // [T_tot, B, N, H] when want_traces
};

// Base polymorphic trainer interface shared across CPU-OpenMP, Vulkan, and Metal backends.
class VisualSearchBackendBase {
 public:
  virtual ~VisualSearchBackendBase() = default;
  virtual const std::string &backend_family() const = 0;
  virtual const std::string &device_name() const = 0;
  virtual void zero_moments() = 0;
  virtual void set_params(const std::map<std::string, std::vector<float>> &pdict) = 0;
  virtual std::map<std::string, std::vector<float>> get_params() const = 0;

  virtual void set_connectome_schedule(float prior_new_mean, float new_edge_scale) = 0;
  virtual void set_lesion_mask(const float *mask_n) = 0;
  virtual void set_frozen_slots(const std::vector<std::string> &names) = 0;

  virtual void zero_grad_accum() = 0;
  virtual void add_param_grad(const std::string &name, const float *grad_data,
                              size_t nelem, float scale) = 0;
  virtual float scale_and_commit_last_bwd(float scale, float max_norm) = 0;
  virtual float step_adam_from_accum(float lr, int adam_step) = 0;
  virtual std::map<std::string, std::vector<float>> get_accum_grads() const = 0;

  virtual SegmentOutputs forward_segments(
      const float *images_nb, int n_img, int B, int F,
      const int32_t *seg_img_idx, const float *seg_pos_fb2,
      const int32_t *seg_task_ids_fb, const float *seg_vis_fbg,
      const float *seg_cue_scale_f, const int32_t *seg_K_f,
      const float *eps_conn_bnn, const float *cort_noise_tbnd,
      bool want_traces) = 0;

  virtual void backward_segments(
      const float *d_logits_fbc, const float *d_sacc_fba, const float *d_values_fb,
      const float *dx_tr_tbnd, const float *dy_tr_tbnd, const float *dsurp_tr_tbnh,
      float kl_weight, std::map<std::string, std::vector<float>> *out_grads) = 0;

  virtual std::pair<std::vector<float>, float> forward_passive(
      const float *images, int B, const int32_t *task_ids,
      const float *scanpaths, int n_fix, const float *eps_conn) = 0;

  virtual void passive_loss_and_grads(
      const float *images, int B, const int32_t *task_ids, const int32_t *labels,
      const float *scanpaths, int n_fix, const float *eps_conn, float kl_scale,
      float *out_aux5, std::map<std::string, std::vector<float>> *out_grads) = 0;

  virtual void active_loss_and_grads(
      const float *images, int B, const int32_t *task_ids, const int32_t *labels,
      int n_saccades, const float *eps_conn, const float *eps_actions,
      float kl_scale, float min_log_std, bool deterministic,
      float *out_aux9, std::map<std::string, std::vector<float>> *out_grads) = 0;

  virtual std::vector<std::array<float, 5>> run_passive_stage(
      int steps, int batch_size, int n_objects, const std::string &search_mode,
      float peak_lr, float end_lr, int warmup_steps, int decay_steps,
      int log_every, uint64_t seed) = 0;

  virtual std::vector<std::array<float, 11>> run_active_stage(
      int steps, int batch_size, int n_saccades,
      const std::vector<int> &curriculum, const std::string &search_mode,
      float peak_lr, float end_lr, int warmup_steps, int decay_steps,
      int log_every, uint64_t seed) = 0;
};

}  // namespace tvb::trn
