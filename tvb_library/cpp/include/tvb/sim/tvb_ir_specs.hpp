#pragma once
/// @file tvb_ir_specs.hpp
/// @brief Pure C++17 declarative IR specification structs for TVB C++ v2
///        (subnetworks, projections, stimuli, noise, local coupling, NeuralODE,
///        custom dynamically loaded `dfun`s, and monitors). Zero Python / nanobind deps.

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

#include "../core/tvb_abi.hpp"
#include "../core/tvb_rng.hpp"
#include "../core/tvb_enums.hpp"
#include "../models/tvb_equations.hpp"

namespace tvb {

/// @addtogroup tvb_sim
/// @{

/// @brief Function-pointer ABI signature for dynamically compiled custom `dfun` shared-library kernels.
///
/// Parameters:
/// - `n_node`: Number of spatial nodes.
/// - `dx`: Output state-derivative array `(n_svar, n_node, n_modes)`.
/// - `x`: Input state array `(n_svar, n_node, n_modes)`.
/// - `n_svar`: Number of state variables.
/// - `n_cvar`: Number of coupling variables.
/// - `n_parm`: Number of model parameters.
/// - `n_modes`: Number of modes per node.
/// - `c`: Input afferent coupling array `(n_cvar, n_node, n_modes)` (or `nullptr`).
/// - `p`: Parameter array `(n_node, n_parm)` (or `nullptr`).
/// - `n_lc`: Number of local coupling channels.
/// - `flag`: Reserved kernel dispatch flag (`0` for standard evaluation).
/// Returns status code (`0` on success).
typedef int (*tvb_generic_fn_t)(int n_node, float *dx, const float *x,
                                int n_svar, int n_cvar, int n_parm,
                                int n_modes, const float *c, const float *p,
                                int n_lc, int flag);

}  // namespace tvb

namespace tvb::ir {

/// @brief Descriptor holding a dynamically loaded custom `dfun` function pointer and shared-library lease.
struct CustomDfunDescriptor {
  tvb::tvb_generic_fn_t fn = nullptr; ///< Resolved C-ABI `dfun` entry point.
  std::shared_ptr<void> lib_lease;    ///< Shared handle lease keeping the `.so`/`.dll` mapped via `dlclose`/`FreeLibrary`.
  std::string model_name;             ///< Registered custom model name.
  int model_id = 0;                   ///< Numeric model identifier (`>= 100`).
  int n_svar = 0;                     ///< Number of state variables.
  int n_cvar = 0;                     ///< Number of coupling variables.
  int n_parm = 0;                     ///< Number of model parameters.
  std::string signature;              ///< Equation/parameter metadata signature string.
  uint64_t fingerprint = 0u;          ///< 64-bit FNV-1a binary + metadata fingerprint.
};

/// @brief Handle owning a @ref CustomDfunDescriptor and loader for runtime-compiled shared libraries.
struct CustomDfunHandle {
  /// Underlying descriptor keeping the dynamic library loaded.
  std::shared_ptr<const CustomDfunDescriptor> desc;

  CustomDfunHandle() = default;
  /// @brief Wrap an existing @ref CustomDfunDescriptor.
  /// @param d Descriptor shared pointer.
  explicit CustomDfunHandle(std::shared_ptr<const CustomDfunDescriptor> d)
      : desc(std::move(d)) {}

  /// @brief Return `true` when the handle references a non-null `dfun` function pointer.
  /// @return True if loaded and valid.
  bool valid() const { return desc != nullptr && desc->fn != nullptr; }

  /// @brief Model class name.
  /// @return Const reference to the model name (empty if invalid).
  const std::string &model_name() const {
    static const std::string kEmpty;
    return desc ? desc->model_name : kEmpty;
  }
  /// @brief Registered numeric model id (`>= 100`).
  /// @return Numeric model identifier (`0` if invalid).
  int model_id() const { return desc ? desc->model_id : 0; }
  /// @brief Number of state variables.
  /// @return State variable count (`0` if invalid).
  int n_svar() const { return desc ? desc->n_svar : 0; }
  /// @brief Number of coupling variables.
  /// @return Coupling variable count (`0` if invalid).
  int n_cvar() const { return desc ? desc->n_cvar : 0; }
  /// @brief Number of model parameters.
  /// @return Model parameter count (`0` if invalid).
  int n_parm() const { return desc ? desc->n_parm : 0; }
  /// @brief Equation/parameter signature string.
  /// @return Const reference to the signature string (empty if invalid).
  const std::string &signature() const {
    static const std::string kEmpty;
    return desc ? desc->signature : kEmpty;
  }
  /// @brief FNV-1a binary fingerprint of the loaded shared library and metadata.
  /// @return 64-bit FNV-1a fingerprint (`0` if invalid).
  uint64_t fingerprint() const { return desc ? desc->fingerprint : 0u; }

  /// Expected ABI version exported by dynamically compiled `dfun` shared libraries.
  static constexpr int kTvbAbiVersion = 1;

  /// @brief Load a compiled custom `dfun` shared library from @p lib_path.
  /// @param lib_path Filesystem path to the compiled `.so` / `.dylib` / `.dll` library.
  /// @param symbol_name Exported C symbol name implementing @ref tvb::tvb_generic_fn_t.
  /// @param model_name Expected model class name (validated against exported metadata if present).
  /// @param model_id Numeric model identifier (`>= 100`).
  /// @param n_svar Number of state variables (`1..64`).
  /// @param n_cvar Number of coupling variables (`0..64`).
  /// @param n_parm Number of model parameters (`>= 0`).
  /// @param signature Optional equation/parameter signature string.
  /// @return Loaded @ref CustomDfunHandle owning the dynamic library lease.
  /// @throws std::invalid_argument On invalid metadata or empty path/symbol.
  /// @throws std::runtime_error If loading/ABI verification fails (or on WASM).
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

/// @brief Stochastic noise configuration for a subnetwork or projection monitor.
struct NoiseSpec {
  NoiseKind kind = NoiseKind::None;               ///< Noise coupling type (`None`, `Additive`, `Multiplicative`).
  RngKind rng_kind = RngKind::NumPyMT19937;       ///< PRNG backend (`NumPyMT19937` or `Philox4x32`).
  uint64_t seed = 42u;                            ///< 64-bit PRNG seed.
  bool has_mt_state = false;                      ///< True when @ref mt_state carries an explicit MT19937 state.
  tvb::NumPyMT19937State mt_state{};              ///< Explicit MT19937 state snapshot.
  double ntau = 0.0;                              ///< Colored OU correlation time in ms (`0` selects white noise).
  std::vector<float> nsig;                        ///< Noise diffusion strength `(1)`, `(n_svar)`, or `(n_svar*n_nodes*n_modes)`.
  EquationSpec mul_equation{};                    ///< Multiplicative modulation `b(x)` (default `Linear(1, 0)`).
  std::vector<double> init_eta;                   ///< Optional pre-configured colored OU `_eta` vector.
};

/// @brief Variable-of-interest extraction term over model state variables.
struct VoiTerm {
  VoiOp op = VoiOp::Select; ///< Extraction operation (`Select`, `Sum`, or `Diff`).
  int a = 0;                ///< First 0-based state variable index.
  int b = 0;                ///< Second 0-based state variable index (used by `Sum` and `Diff`).
};

/// @brief Coupling channel mapping from source `cvar`s to a target coupling slot.
struct ChannelSpec {
  std::vector<int> src_cvars;   ///< Source state-variable indices read from the history ring.
  int tgt_cvar = 0;             ///< Target 0-based coupling slot index on the destination subnet.
  float target_scale = 1.0f;    ///< Per-channel scalar multiplier.
  int tgt_state_cvar = -1;      ///< Target state variable for pre-coupling (`-1` auto-resolves).
};

/// @brief Declarative external stimulus targeting coupling slots or state derivatives.
struct StimSpec {
  StimTarget target = StimTarget::CouplingSlot; ///< Injection target (`CouplingSlot` or `StateDerivative`).
  std::vector<int> target_indices;              ///< Target cvar or state-variable indices.
  std::vector<float> spatial_weights;           ///< Per-node spatial weights of length `n_nodes`.
  std::vector<float> discrete_temporal;         ///< Pre-sampled temporal envelope for discrete stimuli.
  uint64_t discrete_step_offset = 0u;           ///< Step offset subtracted when indexing @ref discrete_temporal.
  bool continuous_time = false;                 ///< Evaluate temporal equation in continuous simulation time.
  bool use_analytic_temporal = false;           ///< Use @ref temporal_eq instead of @ref discrete_temporal.
  EquationSpec temporal_eq{};                   ///< Analytic temporal waveform equation.
  double stim_dt = 0.0;                         ///< Stimulus clock period in ms.
  double stim_t0 = 0.0;                         ///< Stimulus temporal onset offset in ms.
};

/// @brief Source quantity used to compute local cortical surface coupling.
struct LocalSourceTerm {
  LocalSourceKind kind = LocalSourceKind::StateVar; ///< Source transform (`StateVar`, `StateDiff`, `LarterBreakspearQV`).
  int svar_a = 0;  ///< Primary state variable index.
  int svar_b = -1; ///< Secondary state variable index (`StateDiff` only).
};

/// @brief Sparse CSR local surface coupling specification for a subnetwork.
struct LocalCouplingSpec {
  std::vector<float> weights;              ///< CSR nonzero edge weights.
  std::vector<int32_t> indices;            ///< CSR column indices in `[0, n_nodes)`.
  std::vector<int32_t> indptr;             ///< CSR row pointers of length `n_nodes + 1`.
  std::vector<LocalSourceTerm> sources;    ///< Local source channel definitions.
};

/// @brief Vertex-to-ROI region mapping for cortical-surface subnetworks.
struct SurfaceRegionMapSpec {
  int n_rois = 0;                        ///< Number of target cortical ROIs.
  int n_vertices = 0;                    ///< Number of surface mesh vertices.
  std::vector<int32_t> region_mapping;   ///< Vertex-to-ROI map of length @ref n_vertices with entries in `[0, n_rois)`.
};

/// @brief Declarative MLP Neural ODE specification for `MOD_NEURAL_ODE` subnetworks.
struct NeuralOdeSpec {
  int n_svar = 0;                        ///< Number of state variables (output dimension).
  int n_cvar = 0;                        ///< Number of coupling variables.
  int n_lc = 0;                          ///< Number of local coupling channels.
  int n_parm = 0;                        ///< Number of per-node parameter inputs.
  std::vector<int> hidden_dims;          ///< Hidden layer widths (each in `[1, TVB_NEURAL_ODE_MAX_WIDTH]`).
  NeuralOdeActivation activation = NeuralOdeActivation::SiLU; ///< Hidden layer activation function.
  float leaky_slope = 0.01f;             ///< Negative slope when @ref activation is `LeakyReLU`.
  std::vector<float> weights;            ///< Flattened layer weights and biases in descriptor order.
  std::vector<std::string> parm_names;   ///< Optional parameter names of length @ref n_parm.
  std::vector<float> in_mean;            ///< Optional input standardization mean vector.
  std::vector<float> in_inv_std;         ///< Optional input standardization inverse std vector.
  std::vector<float> out_scale;          ///< Optional output affine scale vector.
  std::vector<float> out_bias;           ///< Optional output affine bias vector.
};

/// @brief Declarative specification for one homogeneous subnetwork in a @ref NetworkSpec.
struct SubnetSpec {
  std::string name;                      ///< Symbolic subnetwork name.
  std::string model_name;                ///< Registered TVB model name (or custom/NeuralODE name).
  int model_id = -1;                     ///< Numeric model id (`-1` resolves from @ref model_name).
  int n_nodes = 0;                       ///< Number of spatial nodes or surface vertices (`> 0`).
  int n_modes = 1;                       ///< Number of modes per node (`> 0`).
  double dt = 0.1;                       ///< Integration step size in milliseconds (`> 0`).
  IntegratorKind integrator = IntegratorKind::Heun; ///< Numerical integration scheme.
  AccumMode accum_mode = AccumMode::StandardF32;    ///< Floating-point accumulation precision policy.
  std::vector<float> params;             ///< Size `n_parm` (uniform) or `n_nodes * n_parm` (per-node).
  std::vector<float> derived_data;       ///< Optional packed runtime derived matrices (`ReducedSet*`).
  std::vector<float> sv_lo;              ///< Optional lower state bounds of length `0` or `n_svar` (`NaN` = unbounded).
  std::vector<float> sv_hi;              ///< Optional upper state bounds of length `0` or `n_svar` (`NaN` = unbounded).
  std::vector<int> clamp_idx;            ///< Optional clamped state-variable indices.
  std::vector<float> clamp_val;          ///< Clamped state values of size `clamp_idx.size() * n_nodes * n_modes`.
  std::vector<VoiTerm> voi_specs;        ///< Observed VOIs (empty defaults to `Select(0..n_svar-1)`).
  std::vector<StimSpec> stimuli;         ///< External stimuli targeting this subnetwork.
  std::vector<int32_t> node_indices;     ///< Optional global node permutation mapping for multi-subnet gathers.
  LocalCouplingSpec local_coupling;      ///< Optional cortical surface local coupling CSR specification.
  SurfaceRegionMapSpec surface_map;      ///< Optional surface-to-ROI pooling map.
  NoiseSpec noise;                       ///< Stochastic noise configuration.
  std::vector<uint8_t> state_variable_mask; ///< Optional length `n_svar` (`1` = integrated, `0` = held).
  int min_horizon = 0;                   ///< Minimum ring-buffer history horizon (`0` = auto from `max_idelay`).
  std::shared_ptr<const CustomDfunDescriptor> custom_kernel; ///< Optional runtime-compiled custom `dfun`.
  std::optional<NeuralOdeSpec> neural_ode;                   ///< Optional Neural ODE MLP specification.
};

/// @brief Declarative sparse/delayed connectivity projection between two subnetworks.
struct ProjectionSpec {
  std::string name;                      ///< Symbolic projection name.
  int src_subnet = 0;                    ///< 0-based source subnetwork index.
  int tgt_subnet = 0;                    ///< 0-based target subnetwork index.
  std::vector<float> weights;            ///< CSR nonzero edge weights (`nnz`).
  std::vector<int32_t> indices;          ///< CSR source column indices (`nnz`).
  std::vector<int32_t> indptr;           ///< Monotonic CSR row pointers (`n_csr_rows + 1`).
  std::vector<int32_t> idelays;          ///< Per-edge integer delay in source ticks (`nnz`).
  std::vector<float> lengths;            ///< Optional per-edge tract lengths in mm (`0` or `nnz`).
  float cv = 0.0f;                       ///< Conduction velocity in mm/ms.
  float cv_min = 0.0f;                   ///< Optional minimum expected `cv` for pre-allocating ring capacity.
  DelayInterp delay_interp = DelayInterp::Nearest; ///< Fractional delay interpolation mode.
  std::vector<ChannelSpec> channels;     ///< Coupling channel mappings.
  CouplingKind coupling_kind = CouplingKind::Linear; ///< Pre/post coupling function family.
  std::vector<float> coupling_params;    ///< Coupling function parameter vector.
  float scale = 1.0f;                    ///< Global scalar coupling gain.
  std::vector<float> mode_map;           ///< Optional row-major mode projection `(src_modes, tgt_modes)`.
  SpaceKind src_history_space = SpaceKind::Node; ///< Source ring space (`Node` or `RoiPooled`).
  SpaceKind tgt_state_space = SpaceKind::Node;   ///< Target state space for pre-coupling.
  SpaceKind csr_row_space = SpaceKind::Node;     ///< CSR row space (`Node` or `RoiPooled`).
  SpaceKind csr_col_space = SpaceKind::Node;     ///< CSR column space (`Node` or `RoiPooled`).
  SpaceKind broadcast_space = SpaceKind::Node;   ///< Broadcast space (`Node`).
};

/// @brief Top-level declarative multi-subnet network IR specification.
struct NetworkSpec {
  std::vector<SubnetSpec> subnets;       ///< Ordered list of population subnetworks.
  std::vector<ProjectionSpec> projections; ///< Connectivity projections linking subnetworks.
  CouplingStageMode coupling_schedule = CouplingStageMode::OncePerStep; ///< Coupling evaluation schedule.
  ScientificProfile profile = ScientificProfile::MosaicLegacy;          ///< Numerical semantics profile.
};

/// @brief Declarative monitor specification for recording neural or hemodynamic observables.
struct MonitorSpec {
  MonitorKind kind = MonitorKind::TemporalAverage;    ///< Monitor type.
  MonitorScope scope = MonitorScope::Global;          ///< Observation scope (`Global` or `Local`).
  int subnet_idx = 0;                                 ///< Target subnetwork index when `scope == Local`.
  double period = 1.0;                                ///< Sampling period in milliseconds.
  std::vector<int> voi_indices;                       ///< Observed VOI indices (empty selects all).
  SampleMode sample_mode = SampleMode::WindowAverage; ///< Point vs window-averaging sampling policy.
  ModeReduction mode_reduction = ModeReduction::Sum;  ///< Mode axis reduction (`Sum` or `Preserve`).
  double t0_offset = 0.0;                             ///< Timestamp offset added to emitted sample times (ms).
  int spatial_rows = 0;                               ///< Output spatial rows for `SpatialAverage`.
  int spatial_cols = 0;                               ///< Input spatial columns for `SpatialAverage`.
  std::vector<float> spatial_mean;                    ///< Row-major `SpatialAverage` weight matrix.
  bool post_step = true;            ///< `AfferentCoupling*`: true = post-step (classic), false = pre-step `total_c` (mosaic).
  bool classic_truncate_period = false;  ///< Truncate `int(period / dt)` for classic `Projection`/`EEG`/`MEG`/`iEEG`.
  bool mosaic_legacy_timestamps = false; ///< Quantize timestamps using `float64(float32(dt))`.
  bool flush_partial_tail = false;       ///< Flush trailing partial `WindowAvgMon` window at run/group end.
  bool use_master_clock = false;         ///< Local monitors: observe on master clock `dt0` (`cadence_K = 1`).
  std::vector<float> gain;          ///< Row-major `(n_sensors, n_src_nodes)` for `Projection`/`EEG`/`MEG`/`iEEG`.
  int n_sensors = 0;                ///< Output sensor count for projection monitors.
  std::vector<float> ref_vec;       ///< EEG reference subtraction weights of length `n_sensors`.
  std::vector<uint8_t> usable_sensors;  ///< Optional length `n_sensors` (`0` zeroes unusable sensor rows).
  NoiseSpec obsnoise;               ///< Optional observation noise for `Projection`/`EEG`/`MEG`/`iEEG`.
  std::vector<double> hrf_kernel;   ///< Pre-sampled HRF kernel weights matching TVB `Bold._stock`.
  int interim_istep = 0;            ///< 4 ms interim steps for `Bold`/`BoldRegionROI` (`0` = auto `max(1, iround(4.0/dt))`).
  bool hrf_first_order = false;     ///< True for `FirstOrderVolterra`: `(dot - 1.0) * hrf_k1_v0`.
  double hrf_k1_v0 = 1.0;           ///< `FirstOrderVolterra` baseline multiplier `k1 * V0`.
  std::vector<int32_t> roi_mapping; ///< Length `n_src_nodes`, values in `[0, n_rois)` for `BoldRegionROI`.
  int n_rois = 0;                   ///< Target ROI count for `BoldRegionROI`.
  std::vector<double> bw_params;    ///< Optional 10 Balloon-Windkessel parameters (empty uses nominal defaults).
  double bw_drive_baseline = 0.0;   ///< `BalloonWindkessel` drive baseline in observation units.
  double bw_drive_scale = 1.0;      ///< `BalloonWindkessel` drive scale (`s^-2` per observation unit).
};

/// @}

}  // namespace tvb::ir
