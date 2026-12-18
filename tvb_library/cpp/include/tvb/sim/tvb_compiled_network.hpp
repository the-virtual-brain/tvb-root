#pragma once
/// @file tvb_compiled_network.hpp
/// @brief Pure C++17 immutable CompiledNetwork compiler and validator for TVB C++ v2.
/// Zero Python / nanobind dependencies.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../models/tvb_neural_ode_desc.hpp"
#include "../core/tvb_enums.hpp"
#include "tvb_ir_specs.hpp"
#include "../models/tvb_model_configure.hpp"
#include "../models/tvb_model_registry.hpp"

namespace tvb::ir {

/// @addtogroup tvb_sim
/// @{

/// @brief Maximum derived-data buffer length (in floats) per subnet.
inline constexpr size_t kMaxDerivedDataFloats = 64ULL * 1024ULL * 1024ULL;
/// @brief Maximum supported ring-buffer delay horizon in integration steps.
inline constexpr int kMaxHorizon = (1 << 29);

namespace detail {

inline size_t checked_mul(size_t a, size_t b, const char *ctx) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
    throw std::invalid_argument(std::string(ctx) + ": size overflow");
  }
  return a * b;
}

inline size_t checked_add(size_t a, size_t b, const char *ctx) {
  if (a > std::numeric_limits<size_t>::max() - b) {
    throw std::invalid_argument(std::string(ctx) + ": size overflow");
  }
  return a + b;
}

inline uint32_t next_pow2_u32(uint64_t v) {
  if (v > (1ULL << 30)) {
    throw std::invalid_argument("compile_network: history capacity overflow");
  }
  uint32_t p = 1u;
  while (static_cast<uint64_t>(p) < v) p <<= 1;
  return p;
}

class Fnv1a64 {
 public:
  void update_bytes(const void *data, size_t len) {
    const auto *p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < len; ++i) {
      h_ ^= static_cast<uint64_t>(p[i]);
      h_ *= 1099511628211ULL;
    }
  }

  void update_u32(uint32_t v) {
    uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu),
        static_cast<uint8_t>((v >> 8) & 0xFFu),
        static_cast<uint8_t>((v >> 16) & 0xFFu),
        static_cast<uint8_t>((v >> 24) & 0xFFu),
    };
    update_bytes(b, 4);
  }

  void update_i32(int32_t v) { update_u32(static_cast<uint32_t>(v)); }

  void update_u64(uint64_t v) {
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
    update_bytes(b, 8);
  }

  void update_f32(float v) {
    uint32_t bits = 0;
    if (std::isnan(v)) {
      bits = 0x7fc00000u;
    } else if (v == 0.0f) {
      bits = 0u;
    } else {
      std::memcpy(&bits, &v, sizeof(float));
    }
    update_u32(bits);
  }

  void update_f64(double v) {
    uint64_t bits = 0;
    if (std::isnan(v)) {
      bits = 0x7ff8000000000000ULL;
    } else if (v == 0.0) {
      bits = 0ULL;
    } else {
      std::memcpy(&bits, &v, sizeof(double));
    }
    update_u64(bits);
  }

  void update_str(const std::string &s) {
    update_u64(static_cast<uint64_t>(s.size()));
    if (!s.empty()) update_bytes(s.data(), s.size());
  }

  uint64_t digest() const { return h_; }

 private:
  uint64_t h_ = 14695981039346656037ULL;
};

inline bool valid_integrator(IntegratorKind k) {
  switch (k) {
    case IntegratorKind::Euler:
    case IntegratorKind::EulerStochastic:
    case IntegratorKind::Heun:
    case IntegratorKind::HeunStochastic:
    case IntegratorKind::RK4:
    case IntegratorKind::Identity:
    case IntegratorKind::IdentityStochastic:
      return true;
  }
  return false;
}

inline bool valid_accum_mode(AccumMode m) {
  switch (m) {
    case AccumMode::StandardF32:
    case AccumMode::CompensatedF32:
    case AccumMode::Auto:
      return true;
  }
  return false;
}

inline bool valid_coupling_kind(CouplingKind k) {
  switch (k) {
    case CouplingKind::None:
    case CouplingKind::Linear:
    case CouplingKind::Scaling:
    case CouplingKind::Sigmoidal:
    case CouplingKind::Difference:
    case CouplingKind::Kuramoto:
    case CouplingKind::HyperbolicTangent:
    case CouplingKind::SigmoidalJansenRit:
    case CouplingKind::PreSigmoidal:
    case CouplingKind::SigmoidalJansenRitLegacy:
    case CouplingKind::PreSigmoidalMosaicDynamic:
    case CouplingKind::PreSigmoidalClassicDynamic:
      return true;
  }
  return false;
}

inline bool valid_profile(ScientificProfile p) {
  switch (p) {
    case ScientificProfile::ClassicCompat:
    case ScientificProfile::MosaicLegacy:
    case ScientificProfile::UnifiedV2:
      return true;
  }
  return false;
}

inline bool valid_schedule(CouplingStageMode m) {
  return m == CouplingStageMode::OncePerStep || m == CouplingStageMode::PerStage;
}

inline bool valid_voi_op(VoiOp op) {
  return op == VoiOp::Select || op == VoiOp::Sum || op == VoiOp::Diff;
}

inline bool valid_stim_target(StimTarget t) {
  return t == StimTarget::CouplingSlot || t == StimTarget::StateDerivative;
}

inline bool valid_space_kind(SpaceKind s) {
  return s == SpaceKind::Node || s == SpaceKind::RoiPooled;
}

inline bool valid_local_source_kind(LocalSourceKind k) {
  return k == LocalSourceKind::StateVar || k == LocalSourceKind::StateDiff ||
         k == LocalSourceKind::LarterBreakspearQV;
}

inline bool is_stochastic_integrator(IntegratorKind k) {
  return k == IntegratorKind::EulerStochastic ||
         k == IntegratorKind::HeunStochastic ||
         k == IntegratorKind::IdentityStochastic;
}

inline bool is_valid_noise_kind(NoiseKind k) {
  return k == NoiseKind::None || k == NoiseKind::Additive ||
         k == NoiseKind::Multiplicative;
}

inline bool is_valid_rng_kind(RngKind k) {
  return k == RngKind::None || k == RngKind::NumPyMT19937 ||
         k == RngKind::Philox4x32;
}

inline bool is_valid_equation_kind(EquationKind k) {
  const int32_t v = static_cast<int32_t>(k);
  return v >= static_cast<int32_t>(EquationKind::Linear) &&
         v <= static_cast<int32_t>(EquationKind::MixtureOfGammas);
}

inline bool is_valid_neural_ode_activation(NeuralOdeActivation a) {
  const int32_t v = static_cast<int32_t>(a);
  return v >= static_cast<int32_t>(NeuralOdeActivation::Tanh) &&
         v <= static_cast<int32_t>(NeuralOdeActivation::ELU);
}

inline bool is_valid_mt_state(const tvb::NumPyMT19937State &st) {
  return st.pos >= 0 && st.pos <= 624 &&
         (st.has_gauss == 0 || st.has_gauss == 1) &&
         std::isfinite(st.cached_gauss);
}

inline bool coupling_has_pre(CouplingKind k) {
  const int id = static_cast<int>(k);
  return id >= 3 && id <= 10;
}

inline size_t min_coupling_params(CouplingKind k) {
  switch (k) {
    case CouplingKind::None: return 0;
    case CouplingKind::Linear: return 1;  // [a] or [a, b]
    case CouplingKind::Scaling: return 1;
    case CouplingKind::Sigmoidal: return 5;
    case CouplingKind::Difference: return 1;
    case CouplingKind::Kuramoto: return 1;  // [a] or [a, inv_N]
    case CouplingKind::HyperbolicTangent: return 4;
    case CouplingKind::SigmoidalJansenRit: return 7;
    case CouplingKind::PreSigmoidal: return 5;
    case CouplingKind::SigmoidalJansenRitLegacy: return 4;
    case CouplingKind::PreSigmoidalMosaicDynamic: return 5;
    case CouplingKind::PreSigmoidalClassicDynamic: return 5;
  }
  return 0;
}

}  // namespace detail

/// @brief Compiled projection coupling channel mapping source state slots to target coupling variables.
struct CompiledChannel {
  std::vector<int> src_cvars;        ///< Source state-variable indices read by this channel.
  std::vector<int> hist_cvar_slots;  ///< Resolved slot indices into `CompiledSubnet::hist_cvars`.
  int tgt_cvar = 0;                  ///< Target coupling variable slot index.
  float target_scale = 1.0f;         ///< Per-channel target scaling factor.
  int tgt_state_cvar = 0;            ///< Target state variable read by pre-coupling functions.
};

/// @brief Compiled stimulus entry attached to a subnet (continuous-time equation or discrete table).
struct CompiledStim {
  StimTarget target = StimTarget::CouplingSlot; ///< Injection target (`CouplingSlot` or `StateDerivative`).
  std::vector<int> target_indices;              ///< Target coupling or state variable indices.
  std::vector<float> spatial_weights;           ///< Spatial weights of length `n_nodes`.
  std::vector<float> discrete_temporal;         ///< Pre-sampled discrete temporal envelope.
  uint64_t discrete_step_offset = 0u;           ///< Step index offset for discrete lookup.
  bool continuous_time = false;                 ///< True when evaluated against continuous simulation time.
  bool use_analytic_temporal = false;           ///< True when @ref temporal_eq supplies the waveform.
  EquationSpec temporal_eq{};                   ///< Analytic temporal waveform equation.
  double stim_dt = 0.0;                         ///< Stimulus clock interval in ms.
  double stim_t0 = 0.0;                         ///< Stimulus temporal onset offset in ms.
};

/// @brief Compiled stochastic noise configuration and initial state for a subnet.
struct CompiledNoise {
  NoiseKind kind = NoiseKind::None;               ///< Noise kind (`None`, `Additive`, `Multiplicative`).
  RngKind rng_kind = RngKind::NumPyMT19937;       ///< PRNG backend.
  uint64_t seed = 42u;                            ///< Base 64-bit PRNG seed.
  bool has_mt_state = false;                      ///< True when @ref mt_state holds an explicit state.
  tvb::NumPyMT19937State mt_state{};              ///< Explicit MT19937 state snapshot.
  double ntau = 0.0;                              ///< Colored OU correlation time in ms (`0` = white noise).
  std::vector<float> nsig_full;                   ///< Full diffusion tensor `(n_svar * n_nodes * n_modes)` or empty.
  EquationSpec mul_equation{};                    ///< Multiplicative noise modulation `b(x)`.
  std::vector<double> init_eta;                   ///< Initial colored OU `eta` buffer (`0` or `n_int_svar * n_nodes * n_modes`).
};

/// @brief Compiled Neural ODE MLP weights, normalization buffers, and descriptor.
struct CompiledNeuralOde {
  tvb_neural_ode_desc desc{};           ///< C-ABI Neural ODE topology and normalization descriptor.
  std::vector<float> weights;           ///< Flattened MLP layer weights and biases.
  std::vector<std::string> parm_names;  ///< Symbolic parameter names of length `n_parm`.
  std::vector<float> in_mean;           ///< Input feature standardization mean vector.
  std::vector<float> in_inv_std;        ///< Input feature standardization inverse std vector.
  std::vector<float> out_scale;         ///< Output affine scale vector.
  std::vector<float> out_bias;          ///< Output affine bias vector.

  CompiledNeuralOde() = default;

  /// @brief Refresh raw descriptor pointers to match internal normalization vectors.
  void refresh_desc_ptrs() {
    desc.has_in_norm = (!in_mean.empty() && !in_inv_std.empty()) ? 1 : 0;
    desc.has_out_norm = (!out_scale.empty() && !out_bias.empty()) ? 1 : 0;
    desc.in_mean = desc.has_in_norm ? in_mean.data() : nullptr;
    desc.in_inv_std = desc.has_in_norm ? in_inv_std.data() : nullptr;
    desc.out_scale = desc.has_out_norm ? out_scale.data() : nullptr;
    desc.out_bias = desc.has_out_norm ? out_bias.data() : nullptr;
  }

  /// @brief Copy constructor refreshing raw descriptor normalization pointers.
  /// @param other Source @ref CompiledNeuralOde.
  CompiledNeuralOde(const CompiledNeuralOde &other)
      : desc(other.desc),
        weights(other.weights),
        parm_names(other.parm_names),
        in_mean(other.in_mean),
        in_inv_std(other.in_inv_std),
        out_scale(other.out_scale),
        out_bias(other.out_bias) {
    refresh_desc_ptrs();
  }

  /// @brief Move constructor refreshing raw descriptor normalization pointers.
  /// @param other Source @ref CompiledNeuralOde.
  CompiledNeuralOde(CompiledNeuralOde &&other) noexcept
      : desc(other.desc),
        weights(std::move(other.weights)),
        parm_names(std::move(other.parm_names)),
        in_mean(std::move(other.in_mean)),
        in_inv_std(std::move(other.in_inv_std)),
        out_scale(std::move(other.out_scale)),
        out_bias(std::move(other.out_bias)) {
    refresh_desc_ptrs();
  }

  /// @brief Copy assignment refreshing raw descriptor normalization pointers.
  /// @param other Source @ref CompiledNeuralOde.
  /// @return Reference to `*this`.
  CompiledNeuralOde &operator=(const CompiledNeuralOde &other) {
    if (this != &other) {
      desc = other.desc;
      weights = other.weights;
      parm_names = other.parm_names;
      in_mean = other.in_mean;
      in_inv_std = other.in_inv_std;
      out_scale = other.out_scale;
      out_bias = other.out_bias;
      refresh_desc_ptrs();
    }
    return *this;
  }

  /// @brief Move assignment refreshing raw descriptor normalization pointers.
  /// @param other Source @ref CompiledNeuralOde.
  /// @return Reference to `*this`.
  CompiledNeuralOde &operator=(CompiledNeuralOde &&other) noexcept {
    if (this != &other) {
      desc = other.desc;
      weights = std::move(other.weights);
      parm_names = std::move(other.parm_names);
      in_mean = std::move(other.in_mean);
      in_inv_std = std::move(other.in_inv_std);
      out_scale = std::move(other.out_scale);
      out_bias = std::move(other.out_bias);
      refresh_desc_ptrs();
    }
    return *this;
  }
};

/// @brief Validate and compile a NeuralOdeSpec into a self-contained CompiledNeuralOde.
/// @param spec Source Neural ODE specification.
/// @return Compiled descriptor with packed weights and normalization vectors.
/// @throws std::invalid_argument If dimensions or normalization arrays are invalid.
CompiledNeuralOde compile_neural_ode_spec(const NeuralOdeSpec &spec);

/// @brief Compiled immutable representation of a single population subnet in a network IR.
struct CompiledSubnet {
  std::string name;                          ///< Symbolic subnetwork name.
  std::string model_name;                    ///< Resolved model name.
  int model_id = -1;                         ///< Resolved numeric model identifier.
  int n_svar = 0;                            ///< Number of state variables.
  int n_cvar = 0;                            ///< Number of coupling variables.
  int n_parm = 0;                            ///< Number of model parameters.
  int n_nodes = 0;                           ///< Number of spatial nodes or surface vertices.
  int n_modes = 1;                           ///< Number of modes per node.
  double dt = 0.1;                           ///< Subnetwork integration step size in ms.
  float dt_f32 = 0.1f;                       ///< Float32-quantized integration step size in ms.
  uint32_t K = 1;                            ///< Multirate integer cadence ratio `round(dt / dt0)`.
  IntegratorKind integrator = IntegratorKind::Heun;         ///< Numerical integrator kind.
  AccumMode accum_mode = AccumMode::StandardF32;            ///< Configured accumulation precision mode.
  bool effective_compensated_f32 = false;                   ///< True when Neumaier f32 compensation is active.
  DerivedKind derived_kind = DerivedKind::None;             ///< Model-derived table family (`ReducedSet*`).
  Codim3ArcKind codim3_arc_kind = Codim3ArcKind::None;      ///< `EpileptorCodim3*` great-arc kind.
  SubstepPolicy substep_policy = SubstepPolicy::None;       ///< Sub-stepping policy for fused fast paths.
  bool uses_mode_coupling = false;                          ///< True when model couples across modes.
  std::vector<float> params;                 ///< Canonical node-major parameters `(n_nodes, n_parm)`.
  int derived_size = 0;                      ///< Resolved @ref derived_data length for this subnet.
  std::vector<float> derived_data;           ///< Packed runtime derived matrices (`ReducedSet*`).
  std::vector<float> sv_lo;                  ///< Lower state bounds (`0` or `n_svar`).
  std::vector<float> sv_hi;                  ///< Upper state bounds (`0` or `n_svar`).
  std::vector<int> clamp_idx;                ///< Clamped state-variable indices.
  std::vector<float> clamp_val;              ///< Clamped values `(clamp_idx.size(), n_nodes, n_modes)`.
  std::vector<VoiTerm> voi_specs;            ///< Non-empty resolved VOI extraction terms.
  std::vector<CompiledStim> stimuli;         ///< Compiled external stimuli targeting this subnet.
  std::vector<int32_t> node_indices;         ///< Global node indices for multi-subnet gathers.
  std::vector<int> hist_cvars;               ///< Sorted unique source cvars stored in the history ring.
  SpaceKind hist_space = SpaceKind::Node;    ///< Delay history storage space (`Node` or `RoiPooled`).
  int hist_n_nodes = 0;                      ///< Spatial ring size (`n_nodes` for Node, `n_rois` for RoiPooled).
  int max_idelay = 0;                        ///< Maximum integer delay required across outgoing projections.
  int min_horizon = 0;                       ///< Minimum requested history horizon.
  int horizon = 1;                           ///< Resolved history horizon `max(1, max_idelay + 1, min_horizon)`.
  uint32_t H_cap = 4;                        ///< Power-of-two ring buffer capacity (`>= horizon + 2`).
  bool has_surface_map = false;              ///< True when a valid surface-to-ROI map is attached.
  int n_rois = 0;                            ///< Number of ROIs in @ref region_mapping.
  int n_vertices = 0;                        ///< Number of surface vertices (`n_nodes`).
  std::vector<int32_t> region_mapping;       ///< Vertex-to-ROI mapping of length `n_vertices`.
  std::vector<float> inv_roi_counts;         ///< Inverse vertex counts `1 / count(roi)` of length `n_rois`.
  bool has_local_coupling = false;           ///< True when local surface CSR coupling is active.
  int n_lc_channels = 0;                     ///< Number of local coupling input channels expected by model.
  std::vector<float> lc_weights;             ///< Local coupling CSR weights.
  std::vector<int32_t> lc_indices;           ///< Local coupling CSR column indices.
  std::vector<int32_t> lc_indptr;            ///< Local coupling CSR row pointers (`n_nodes + 1`).
  std::vector<LocalSourceTerm> lc_sources;   ///< Local coupling source channel definitions.
  CompiledNoise noise;                       ///< Compiled stochastic noise configuration.
  std::vector<uint8_t> state_variable_mask;  ///< Length `n_svar` (`1` = integrated, `0` = non-integrated).
  int n_int_svar = 0;                        ///< Count of integrated state variables.
  bool all_svars_integrated = true;          ///< True when every state variable is integrated.
  std::shared_ptr<const CustomDfunDescriptor> custom_kernel; ///< Loaded custom `dfun` descriptor.
  /// @brief Shared compiled `ExprProgram` snapshot for runtime dynamic models (keeps execution safe across cache clears).
  std::shared_ptr<const tvb::models::ExprProgram> expr_program;
  bool has_neural_ode = false;               ///< True when `MOD_NEURAL_ODE` MLP is active.
  CompiledNeuralOde neural_ode;              ///< Compiled Neural ODE descriptor and weights.
};

/// @brief Compiled CSR connectivity projection linking a source and target subnet.
struct CompiledProjection {
  std::string name;                          ///< Symbolic projection name.
  int src_subnet = 0;                        ///< 0-based source subnetwork index.
  int tgt_subnet = 0;                        ///< 0-based target subnetwork index.
  bool is_intra = false;                     ///< True when `src_subnet == tgt_subnet`.
  SpaceKind src_history_space = SpaceKind::Node; ///< Source history ring space.
  SpaceKind tgt_state_space = SpaceKind::Node;   ///< Target state space for pre-coupling.
  SpaceKind csr_row_space = SpaceKind::Node;     ///< CSR row space.
  SpaceKind csr_col_space = SpaceKind::Node;     ///< CSR column space.
  SpaceKind broadcast_space = SpaceKind::Node;   ///< Output broadcast space.
  int n_csr_rows = 0;                        ///< Number of CSR rows (`indptr.size() - 1`).
  int n_csr_cols = 0;                        ///< Number of CSR columns (`src.hist_n_nodes`).
  std::vector<float> weights;                ///< CSR nonzero edge weights.
  std::vector<int32_t> indices;              ///< CSR column indices.
  std::vector<int32_t> indptr;               ///< CSR row pointers.
  std::vector<int32_t> idelays;              ///< Per-edge integer delays in source ticks.
  std::vector<float> lengths;                ///< Optional tract lengths in mm.
  float cv = 0.0f;                           ///< Conduction velocity in mm/ms.
  float cv_min = 0.0f;                       ///< Optional minimum expected conduction velocity in mm/ms.
  DelayInterp delay_interp = DelayInterp::Nearest; ///< Fractional delay interpolation mode.
  std::vector<CompiledChannel> channels;     ///< Compiled coupling channels.
  CouplingKind coupling_kind = CouplingKind::Linear; ///< Coupling function family.
  bool has_pre = false;                      ///< True when @ref coupling_kind evaluates a pre-summation transform.
  std::vector<float> coupling_params;        ///< Padded coupling parameter vector (`>= 8` floats).
  size_t n_coupling_params_spec = 0;         ///< Original unpadded parameter count from @ref ProjectionSpec.
  float scale = 1.0f;                        ///< Global scalar coupling gain.
  std::vector<float> mode_map;               ///< Row-major mode mapping matrix `(src.n_modes, tgt.n_modes)`.
};

/// @brief Immutable compiled network IR containing validated subnets, projections, and hash.
struct CompiledNetwork {
  uint32_t ir_version = kIrVersion;                 ///< Compiled IR version tag.
  std::vector<CompiledSubnet> subnets;              ///< Compiled subnetworks in specification order.
  std::vector<uint64_t> subnet_kernel_fingerprints; ///< Per-subnet model kernel FNV-1a fingerprints.
  /// Compiled projections in deterministic apply order (intra-subnet grouped by subnet, then inter-subnet).
  std::vector<CompiledProjection> projections;
  CouplingStageMode coupling_schedule = CouplingStageMode::OncePerStep; ///< Coupling evaluation schedule.
  ScientificProfile profile = ScientificProfile::MosaicLegacy;          ///< Numerical semantics profile.
  double dt0 = 0.1;                                 ///< Master clock time step `min(sn.dt)` in ms.
  bool is_multirate = false;                        ///< True when any subnetwork has `K > 1`.
  uint64_t network_hash = 0;                        ///< Structural 64-bit FNV-1a hash of the compiled network.
};

/// @brief Recompute model-derived tables and arc parameters in `compiled_sn` after
///        live float32 parameter updates on `spec_sn` (e.g., `ReducedSet*` quadrature
///        matrices/vectors or `EpileptorCodim3*` great-arc basis vectors).
/// @param spec_sn Source `SubnetSpec` whose parameters were updated.
/// @param compiled_sn Target `CompiledSubnet` whose derived buffers/slots are refreshed.
/// @throws std::invalid_argument If `ReducedSet*` parameters are insufficient or heterogeneous across nodes.
void recompute_compiled_subnet_derived(const SubnetSpec &spec_sn,
                                       CompiledSubnet &compiled_sn);

/// @brief Compile and validate a declarative NetworkSpec into an immutable CompiledNetwork IR.
/// @param spec High-level network specification.
/// @return Shared pointer to the compiled immutable network.
/// @throws std::invalid_argument If any subnet, projection, noise, or stimulus spec is invalid.
/// @throws std::out_of_range If any index (projection subnet, CSR column, clamp, or VOI) is out of range.
std::shared_ptr<const CompiledNetwork> compile_network(const NetworkSpec &spec);

/// @brief Compute canonical 64-bit FNV-1a experiment hash distinct from structural `network_hash`.
///
/// Captures structural network hash, per-subnet kernel fingerprints, model params,
/// derived data, full noise configuration (including initial MT19937 state and OU init_eta),
/// and full stimulus payload (including discrete_temporal and discrete_step_offset excluded
/// from structural network_hash).
/// @param net Compiled network to fingerprint.
/// @return 64-bit FNV-1a experiment hash.
uint64_t compute_sweep_experiment_hash(const CompiledNetwork &net);

/// @}

}  // namespace tvb::ir
