#pragma once
// Pure C++17 declarative IR specification structs for TVB C++ v2.
// Zero Python / nanobind dependencies.

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif !defined(__EMSCRIPTEN__)
#include <dlfcn.h>
#endif

#include "../tvb_abi.hpp"
#include "../tvb_rng.hpp"
#include "tvb_enums.hpp"
#include "tvb_equations.hpp"

namespace tvb {

typedef int (*tvb_generic_fn_t)(int, float *, const float *, int, int, int,
                                int, const float *, const float *, int, int);

}  // namespace tvb

namespace tvb::ir {

struct CustomDfunDescriptor {
  tvb::tvb_generic_fn_t fn = nullptr;
  std::shared_ptr<void> lib_lease;  // dlclose / FreeLibrary deleter; keeps .so/.dll alive!
  std::string model_name;
  int model_id = 0;
  int n_svar = 0;
  int n_cvar = 0;
  int n_parm = 0;
  std::string signature;
  uint64_t fingerprint = 0u;
};

struct CustomDfunHandle {
  std::shared_ptr<const CustomDfunDescriptor> desc;

  CustomDfunHandle() = default;
  explicit CustomDfunHandle(std::shared_ptr<const CustomDfunDescriptor> d)
      : desc(std::move(d)) {}

  bool valid() const { return desc != nullptr && desc->fn != nullptr; }

  const std::string &model_name() const {
    static const std::string kEmpty;
    return desc ? desc->model_name : kEmpty;
  }
  int model_id() const { return desc ? desc->model_id : 0; }
  int n_svar() const { return desc ? desc->n_svar : 0; }
  int n_cvar() const { return desc ? desc->n_cvar : 0; }
  int n_parm() const { return desc ? desc->n_parm : 0; }
  const std::string &signature() const {
    static const std::string kEmpty;
    return desc ? desc->signature : kEmpty;
  }
  uint64_t fingerprint() const { return desc ? desc->fingerprint : 0u; }

  static constexpr int kTvbAbiVersion = 1;

  static CustomDfunHandle load(const std::string &lib_path,
                               const std::string &symbol_name,
                               const std::string &model_name, int model_id,
                               int n_svar, int n_cvar, int n_parm,
                               const std::string &signature = "") {
    if (lib_path.empty()) {
      throw std::invalid_argument(
          "CustomDfunHandle::load: lib_path must be non-empty");
    }
    if (symbol_name.empty()) {
      throw std::invalid_argument(
          "CustomDfunHandle::load: symbol_name must be non-empty");
    }
    if (model_id < 100) {
      throw std::invalid_argument(
          "CustomDfunHandle::load: model_id must be >= 100");
    }
    if (n_svar < 1 || n_svar > 64) {
      throw std::invalid_argument(
          "CustomDfunHandle::load: n_svar must be in [1, 64]");
    }
    if (n_cvar < 0 || n_cvar > 64) {
      throw std::invalid_argument(
          "CustomDfunHandle::load: n_cvar must be in [0, 64]");
    }
    if (n_parm < 0) {
      throw std::invalid_argument(
          "CustomDfunHandle::load: n_parm must be >= 0");
    }

#if defined(__EMSCRIPTEN__)
    (void)model_name;
    (void)signature;
    throw std::runtime_error(
        "Runtime dynamic dfun loading is unsupported on WASM");
#else
    tvb::tvb_generic_fn_t fn = nullptr;
    std::shared_ptr<void> lease;

    typedef int (*abi_ver_fn_t)(void);
    typedef int (*builtin_count_fn_t)(void);
    typedef const tvb_gen_entry *(*builtin_entry_fn_t)(int);
    abi_ver_fn_t abi_ver_fn = nullptr;
    builtin_count_fn_t count_fn = nullptr;
    builtin_entry_fn_t entry_fn = nullptr;

#if defined(_WIN32)
    // Convert UTF-8 lib_path to UTF-16 and call LoadLibraryW so non-ASCII
    // Windows user profile / %TEMP% paths load cleanly.
    if (lib_path.size() >
        static_cast<size_t>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument(
          "CustomDfunHandle::load: lib_path exceeds maximum length");
    }
    const int wlen = ::MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, lib_path.data(),
        static_cast<int>(lib_path.size()), nullptr, 0);
    if (wlen <= 0) {
      throw std::runtime_error(
          "CustomDfunHandle::load: invalid UTF-8 lib_path '" + lib_path + "'");
    }
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, lib_path.data(),
                          static_cast<int>(lib_path.size()), wpath.data(),
                          wlen);
    HMODULE raw_lib = ::LoadLibraryW(wpath.c_str());
    if (raw_lib == nullptr) {
      throw std::runtime_error(
          "CustomDfunHandle::load: LoadLibraryW failed for '" + lib_path +
          "' (error " + std::to_string(::GetLastError()) + ")");
    }
    std::wstring resolved_wpath = wpath;
    {
      std::wstring mod_buf(512u, L'\0');
      for (;;) {
        const DWORD got = ::GetModuleFileNameW(
            raw_lib, mod_buf.data(), static_cast<DWORD>(mod_buf.size()));
        if (got == 0) {
          break;
        }
        if (got < mod_buf.size()) {
          mod_buf.resize(got);
          resolved_wpath = std::move(mod_buf);
          break;
        }
        if (mod_buf.size() >= 32768u) {
          break;
        }
        mod_buf.resize(mod_buf.size() * 2u);
      }
    }
    lease = std::shared_ptr<void>(static_cast<void *>(raw_lib),
                                  [](void *h) noexcept {
                                    if (h != nullptr) {
                                      ::FreeLibrary(static_cast<HMODULE>(h));
                                    }
                                  });
    FARPROC sym = ::GetProcAddress(raw_lib, symbol_name.c_str());
    if (sym == nullptr) {
      throw std::runtime_error(
          "CustomDfunHandle::load: GetProcAddress failed for symbol '" +
          symbol_name + "' in '" + lib_path + "' (error " +
          std::to_string(::GetLastError()) + ")");
    }
    fn = reinterpret_cast<tvb::tvb_generic_fn_t>(sym);
    if (FARPROC p = ::GetProcAddress(raw_lib, "tvb_abi_version")) {
      abi_ver_fn = reinterpret_cast<abi_ver_fn_t>(p);
    }
    if (FARPROC p = ::GetProcAddress(raw_lib, "tvb_builtin_count")) {
      count_fn = reinterpret_cast<builtin_count_fn_t>(p);
    }
    if (FARPROC p = ::GetProcAddress(raw_lib, "tvb_builtin_entry")) {
      entry_fn = reinterpret_cast<builtin_entry_fn_t>(p);
    }
#else
    void *raw_lib = ::dlopen(lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (raw_lib == nullptr) {
      const char *err = ::dlerror();
      throw std::runtime_error(
          "CustomDfunHandle::load: dlopen failed for '" + lib_path + "': " +
          (err ? std::string(err) : std::string("unknown error")));
    }
    lease = std::shared_ptr<void>(raw_lib, [](void *h) noexcept {
      if (h != nullptr) {
        ::dlclose(h);
      }
    });
    (void)::dlerror();
    void *sym = ::dlsym(raw_lib, symbol_name.c_str());
    if (sym == nullptr) {
      const char *err = ::dlerror();
      throw std::runtime_error(
          "CustomDfunHandle::load: dlsym failed for symbol '" + symbol_name +
          "' in '" + lib_path + "': " +
          (err ? std::string(err) : std::string("symbol not found")));
    }
    static_assert(sizeof(tvb::tvb_generic_fn_t) == sizeof(void *),
                  "function pointer size must match void*");
    std::memcpy(&fn, &sym, sizeof(fn));
    if (void *p = ::dlsym(raw_lib, "tvb_abi_version")) {
      std::memcpy(&abi_ver_fn, &p, sizeof(abi_ver_fn));
    }
    if (void *p = ::dlsym(raw_lib, "tvb_builtin_count")) {
      std::memcpy(&count_fn, &p, sizeof(count_fn));
    }
    if (void *p = ::dlsym(raw_lib, "tvb_builtin_entry")) {
      std::memcpy(&entry_fn, &p, sizeof(entry_fn));
    }
#endif

    if (fn == nullptr) {
      throw std::runtime_error(
          "CustomDfunHandle::load: resolved symbol pointer is null");
    }

    // Verify ABI version when exported by the custom library.
    if (abi_ver_fn != nullptr) {
      const int lib_abi = abi_ver_fn();
      if (lib_abi != kTvbAbiVersion) {
        throw std::runtime_error(
            "CustomDfunHandle::load: ABI version mismatch (library=" +
            std::to_string(lib_abi) + ", expected=" +
            std::to_string(kTvbAbiVersion) + ")");
      }
    }

    // Verify exported tvb_builtin_entry metadata against caller-provided
    // (n_svar, n_cvar, n_parm) to prevent heap OOB on mismatched shapes.
    std::string resolved_model_name = model_name;
    std::string resolved_signature = signature;
    if (count_fn != nullptr && entry_fn != nullptr) {
      const int cnt = count_fn();
      bool found = false;
      for (int i = 0; i < cnt; ++i) {
        const tvb_gen_entry *e = entry_fn(i);
        if (e != nullptr && e->mid == model_id) {
          found = true;
          if (e->n_svar != n_svar || e->n_cvar != n_cvar ||
              e->n_parm != n_parm) {
            throw std::invalid_argument(
                "CustomDfunHandle::load: caller metadata (n_svar=" +
                std::to_string(n_svar) + ", n_cvar=" +
                std::to_string(n_cvar) + ", n_parm=" +
                std::to_string(n_parm) +
                ") mismatches exported library metadata (n_svar=" +
                std::to_string(e->n_svar) + ", n_cvar=" +
                std::to_string(e->n_cvar) + ", n_parm=" +
                std::to_string(e->n_parm) + ")");
          }
          const std::string matched_name =
              (e->name != nullptr) ? std::string(e->name) : std::string();
          if (!model_name.empty() && !matched_name.empty() &&
              model_name != matched_name) {
            throw std::invalid_argument(
                "CustomDfunHandle::load: caller model_name '" + model_name +
                "' mismatches exported library model_name '" +
                matched_name + "'");
          }
          if (resolved_model_name.empty() && !matched_name.empty()) {
            resolved_model_name = matched_name;
          }
          const std::string matched_sig =
              (e->signature != nullptr) ? std::string(e->signature)
                                        : std::string();
          if (!signature.empty() && !matched_sig.empty() &&
              signature != matched_sig) {
            throw std::invalid_argument(
                "CustomDfunHandle::load: caller signature '" + signature +
                "' mismatches exported library signature '" +
                matched_sig + "'");
          }
          if (resolved_signature.empty() && !matched_sig.empty()) {
            resolved_signature = matched_sig;
          }
          break;
        }
      }
      if (!found) {
        throw std::invalid_argument(
            "CustomDfunHandle::load: model_id " + std::to_string(model_id) +
            " not found in library tvb_builtin_entry table");
      }
    }

    // Canonical little-endian FNV-1a 64-bit fingerprint over
    // (lib_bytes_digest, symbol_name, model_id, model_name, n_svar, n_cvar,
    //  n_parm, signature). Hashing the loaded shared library bytes ensures two
    // different implementations with identical metadata cannot share a
    // checkpoint fingerprint.
    uint64_t h = 14695981039346656037ULL;
    auto mix_bytes = [&](const void *data, size_t len) {
      const auto *p = static_cast<const uint8_t *>(data);
      for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
      }
    };
    auto mix_u32 = [&](uint32_t v) {
      uint8_t b[4] = {
          static_cast<uint8_t>(v & 0xFFu),
          static_cast<uint8_t>((v >> 8) & 0xFFu),
          static_cast<uint8_t>((v >> 16) & 0xFFu),
          static_cast<uint8_t>((v >> 24) & 0xFFu),
      };
      mix_bytes(b, 4u);
    };
    auto mix_u64 = [&](uint64_t v) {
      uint8_t b[8] = {
          static_cast<uint8_t>(v & 0xFFu),
          static_cast<uint8_t>((v >> 8) & 0xFFu),
          static_cast<uint8_t>((v >> 16) & 0xFFu),
          static_cast<uint8_t>((v >> 24) & 0xFFu),
          static_cast<uint8_t>((v >> 32) & 0xFFu),
          static_cast<uint8_t>((v >> 40) & 0xFFu),
          static_cast<uint8_t>((v >> 48) & 0xFFu),
          static_cast<uint8_t>((v >> 56) & 0xFFu),
      };
      mix_bytes(b, 8u);
    };
    auto mix_str = [&](const std::string &s) {
      mix_u64(static_cast<uint64_t>(s.size()));
      if (!s.empty()) mix_bytes(s.data(), s.size());
    };

    // Hash the shared library image bytes into the fingerprint.
    {
#if defined(_WIN32)
      std::ifstream ifs(std::filesystem::path(resolved_wpath),
                        std::ios::binary);
#else
      std::ifstream ifs(lib_path, std::ios::binary);
#endif
      if (ifs) {
        char buf[8192];
        uint64_t total_bytes = 0u;
        while (ifs.good()) {
          ifs.read(buf, sizeof(buf));
          const std::streamsize got = ifs.gcount();
          if (got > 0) {
            mix_bytes(buf, static_cast<size_t>(got));
            total_bytes += static_cast<uint64_t>(got);
          }
        }
        mix_u64(total_bytes);
      } else {
        mix_str(lib_path);
      }
    }
    mix_str(symbol_name);
    mix_u32(static_cast<uint32_t>(static_cast<int32_t>(model_id)));
    mix_str(resolved_model_name);
    mix_u32(static_cast<uint32_t>(static_cast<int32_t>(n_svar)));
    mix_u32(static_cast<uint32_t>(static_cast<int32_t>(n_cvar)));
    mix_u32(static_cast<uint32_t>(static_cast<int32_t>(n_parm)));
    mix_str(resolved_signature);

    auto desc = std::make_shared<CustomDfunDescriptor>();
    desc->fn = fn;
    desc->lib_lease = std::move(lease);
    desc->model_name = resolved_model_name;
    desc->model_id = model_id;
    desc->n_svar = n_svar;
    desc->n_cvar = n_cvar;
    desc->n_parm = n_parm;
    desc->signature = resolved_signature;
    desc->fingerprint = h;
    return CustomDfunHandle(std::move(desc));
#endif
  }
};

struct NoiseSpec {
  NoiseKind kind = NoiseKind::None;
  RngKind rng_kind = RngKind::NumPyMT19937;
  uint64_t seed = 42u;
  bool has_mt_state = false;
  tvb::NumPyMT19937State mt_state{};
  double ntau = 0.0;                 // coloured OU correlation time (ms); 0 = white
  std::vector<float> nsig;           // scalar (1), per-svar (n_svar), or full (n_svar*n_nodes*n_modes)
  EquationSpec mul_equation{};       // Multiplicative b(x); default Linear(1, 0)
  std::vector<double> init_eta;      // optional pre-configured coloured _eta (from Noise.configure_coloured)
};

struct VoiTerm {
  VoiOp op = VoiOp::Select;
  int a = 0;
  int b = 0;
};

struct ChannelSpec {
  std::vector<int> src_cvars;
  int tgt_cvar = 0;
  float target_scale = 1.0f;
  int tgt_state_cvar = -1;
};

struct StimSpec {
  StimTarget target = StimTarget::CouplingSlot;
  std::vector<int> target_indices;
  std::vector<float> spatial_weights;
  std::vector<float> discrete_temporal;
  uint64_t discrete_step_offset = 0u;
  bool continuous_time = false;
  bool use_analytic_temporal = false;
  EquationSpec temporal_eq{};
  double stim_dt = 0.0;
  double stim_t0 = 0.0;
};

struct LocalSourceTerm {
  LocalSourceKind kind = LocalSourceKind::StateVar;
  int svar_a = 0;
  int svar_b = -1;
};

struct LocalCouplingSpec {
  std::vector<float> weights;
  std::vector<int32_t> indices;
  std::vector<int32_t> indptr;
  std::vector<LocalSourceTerm> sources;
};

struct SurfaceRegionMapSpec {
  int n_rois = 0;
  int n_vertices = 0;
  std::vector<int32_t> region_mapping;
};

struct NeuralOdeSpec {
  int n_svar = 0;
  int n_cvar = 0;
  int n_lc = 0;
  int n_parm = 0;
  std::vector<int> hidden_dims;
  NeuralOdeActivation activation = NeuralOdeActivation::SiLU;
  float leaky_slope = 0.01f;
  std::vector<float> weights;
  std::vector<std::string> parm_names;
  std::vector<float> in_mean;
  std::vector<float> in_inv_std;
  std::vector<float> out_scale;
  std::vector<float> out_bias;
};

struct SubnetSpec {
  std::string name;
  std::string model_name;
  int model_id = -1;
  int n_nodes = 0;
  int n_modes = 1;
  double dt = 0.1;
  IntegratorKind integrator = IntegratorKind::Heun;
  std::vector<float> params;       // size n_parm (uniform) or n_nodes * n_parm
  std::vector<float> derived_data; // optional packed runtime derived matrices
  std::vector<float> sv_lo;        // optional: size 0 or n_svar (NaN = unbounded)
  std::vector<float> sv_hi;        // optional: size 0 or n_svar (NaN = unbounded)
  std::vector<int> clamp_idx;      // optional clamped state-variable indices
  std::vector<float> clamp_val;    // size clamp_idx.size() * n_nodes * n_modes
  std::vector<VoiTerm> voi_specs;  // empty => Select(0..n_svar-1)
  std::vector<StimSpec> stimuli;
  std::vector<int32_t> node_indices;  // optional global node mapping
  LocalCouplingSpec local_coupling;
  SurfaceRegionMapSpec surface_map;
  NoiseSpec noise;
  std::vector<uint8_t> state_variable_mask;  // optional length n_svar; 1 = integrated, 0 = non-integrated
  int min_horizon = 0;                       // optional minimum history horizon (0 = auto from max_idelay)
  std::shared_ptr<const CustomDfunDescriptor> custom_kernel;
  std::optional<NeuralOdeSpec> neural_ode;
};

struct ProjectionSpec {
  std::string name;
  int src_subnet = 0;
  int tgt_subnet = 0;
  std::vector<float> weights;
  std::vector<int32_t> indices;
  std::vector<int32_t> indptr;
  std::vector<int32_t> idelays;
  std::vector<float> lengths;
  float cv = 0.0f;
  float cv_min = 0.0f;
  DelayInterp delay_interp = DelayInterp::Nearest;
  std::vector<ChannelSpec> channels;
  CouplingKind coupling_kind = CouplingKind::Linear;
  std::vector<float> coupling_params;
  float scale = 1.0f;
  std::vector<float> mode_map;  // optional: size src_modes * tgt_modes
  SpaceKind src_history_space = SpaceKind::Node;
  SpaceKind tgt_state_space = SpaceKind::Node;
  SpaceKind csr_row_space = SpaceKind::Node;
  SpaceKind csr_col_space = SpaceKind::Node;
  SpaceKind broadcast_space = SpaceKind::Node;
};

struct NetworkSpec {
  std::vector<SubnetSpec> subnets;
  std::vector<ProjectionSpec> projections;
  CouplingStageMode coupling_schedule = CouplingStageMode::OncePerStep;
  ScientificProfile profile = ScientificProfile::MosaicLegacy;
};

struct MonitorSpec {
  MonitorKind kind = MonitorKind::TemporalAverage;
  MonitorScope scope = MonitorScope::Global;
  int subnet_idx = 0;
  double period = 1.0;
  std::vector<int> voi_indices;  // empty => all observed VOIs
  SampleMode sample_mode = SampleMode::WindowAverage;
  ModeReduction mode_reduction = ModeReduction::Sum;
  double t0_offset = 0.0;
  int spatial_rows = 0;
  int spatial_cols = 0;
  std::vector<float> spatial_mean;  // (spatial_rows, spatial_cols) row-major
  bool post_step = true;            // AfferentCoupling*: true = post-step (classic), false = pre-step total_c (mosaic)
  bool classic_truncate_period = false;  // int(period / dt) truncation for classic Projection/EEG/MEG/iEEG
  bool mosaic_legacy_timestamps = false; // float64(float32(dt)) legacy timestamp quantization
  bool flush_partial_tail = false;       // flush trailing partial WindowAvgMon window at run/group end
  bool use_master_clock = false;         // Local monitors: observe on master clock dt0 (cadence_K = 1)
  std::vector<float> gain;          // row-major (n_sensors, n_src_nodes) for Projection/EEG/MEG/iEEG
  int n_sensors = 0;
  std::vector<float> ref_vec;       // EEG reference subtraction vector, length n_sensors
  std::vector<uint8_t> usable_sensors;  // optional length n_sensors; 0 = unusable row zeroed
  NoiseSpec obsnoise;               // optional observation noise for Projection/EEG/MEG/iEEG
  std::vector<double> hrf_kernel;   // pre-sampled HRF kernel weights matching TVB Bold._stock
  int interim_istep = 0;            // 4 ms interim steps for Bold/BoldRegionROI; 0 = auto max(1, iround(4.0/dt))
  bool hrf_first_order = false;     // true for FirstOrderVolterra: (dot - 1.0) * hrf_k1_v0
  double hrf_k1_v0 = 1.0;
  std::vector<int32_t> roi_mapping; // length n_src_nodes, values in [0, n_rois) for BoldRegionROI
  int n_rois = 0;
  std::vector<double> bw_params;    // optional 10 Balloon-Windkessel params; empty = nominal defaults
  double bw_drive_baseline = 0.0;   // BalloonWindkessel drive baseline (observation units)
  double bw_drive_scale = 1.0;      // BalloonWindkessel drive scale (s^-2 per observation unit)
};

}  // namespace tvb::ir
