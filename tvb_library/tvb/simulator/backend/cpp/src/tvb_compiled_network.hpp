#pragma once
// Pure C++17 immutable CompiledNetwork compiler and validator for TVB C++ v2.
// Zero Python / nanobind dependencies.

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

#include "../tvb_neural_ode_desc.hpp"
#include "tvb_enums.hpp"
#include "tvb_ir_specs.hpp"
#include "tvb_model_registry.hpp"

namespace tvb::ir {

inline constexpr size_t kMaxDerivedDataFloats = 64ULL * 1024ULL * 1024ULL;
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

struct CompiledChannel {
  std::vector<int> src_cvars;
  std::vector<int> hist_cvar_slots;  // indices into src.hist_cvars
  int tgt_cvar = 0;
  float target_scale = 1.0f;
  int tgt_state_cvar = 0;
};

struct CompiledStim {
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

struct CompiledNoise {
  NoiseKind kind = NoiseKind::None;
  RngKind rng_kind = RngKind::NumPyMT19937;
  uint64_t seed = 42u;
  bool has_mt_state = false;
  tvb::NumPyMT19937State mt_state{};
  double ntau = 0.0;
  std::vector<float> nsig_full;   // empty if None, else n_svar * n_nodes * n_modes
  EquationSpec mul_equation{};
  std::vector<double> init_eta;   // empty or n_int_svar * n_nodes * n_modes
};

struct CompiledNeuralOde {
  tvb_neural_ode_desc desc{};
  std::vector<float> weights;
  std::vector<std::string> parm_names;
  std::vector<float> in_mean;
  std::vector<float> in_inv_std;
  std::vector<float> out_scale;
  std::vector<float> out_bias;

  CompiledNeuralOde() = default;

  void refresh_desc_ptrs() {
    desc.has_in_norm = (!in_mean.empty() && !in_inv_std.empty()) ? 1 : 0;
    desc.has_out_norm = (!out_scale.empty() && !out_bias.empty()) ? 1 : 0;
    desc.in_mean = desc.has_in_norm ? in_mean.data() : nullptr;
    desc.in_inv_std = desc.has_in_norm ? in_inv_std.data() : nullptr;
    desc.out_scale = desc.has_out_norm ? out_scale.data() : nullptr;
    desc.out_bias = desc.has_out_norm ? out_bias.data() : nullptr;
  }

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

inline CompiledNeuralOde compile_neural_ode_spec(const NeuralOdeSpec &spec) {
  if (spec.n_svar < 1 || spec.n_svar > TVB_NEURAL_ODE_MAX_OUT) {
    throw std::invalid_argument(
        "NeuralOdeSpec: n_svar must be in [1, " +
        std::to_string(TVB_NEURAL_ODE_MAX_OUT) + "]");
  }
  if (spec.n_cvar < 0 || spec.n_cvar > TVB_NEURAL_ODE_MAX_IN) {
    throw std::invalid_argument(
        "NeuralOdeSpec: n_cvar must be in [0, " +
        std::to_string(TVB_NEURAL_ODE_MAX_IN) + "]");
  }
  if (spec.n_lc < 0 || spec.n_lc > 8) {
    throw std::invalid_argument("NeuralOdeSpec: n_lc must be in [0, 8]");
  }
  if (spec.n_parm < 0 || spec.n_parm > TVB_NEURAL_ODE_MAX_IN) {
    throw std::invalid_argument(
        "NeuralOdeSpec: n_parm must be in [0, " +
        std::to_string(TVB_NEURAL_ODE_MAX_IN) + "]");
  }
  const int d_in = spec.n_svar + spec.n_cvar + spec.n_lc + spec.n_parm;
  if (d_in < 1 || d_in > TVB_NEURAL_ODE_MAX_IN) {
    throw std::invalid_argument(
        "NeuralOdeSpec: total input dim (n_svar + n_cvar + n_lc + n_parm) must be in [1, " +
        std::to_string(TVB_NEURAL_ODE_MAX_IN) + "]");
  }
  if (spec.hidden_dims.empty() ||
      static_cast<int>(spec.hidden_dims.size()) > TVB_NEURAL_ODE_MAX_LAYERS - 1) {
    throw std::invalid_argument(
        "NeuralOdeSpec: hidden_dims length must be in [1, " +
        std::to_string(TVB_NEURAL_ODE_MAX_LAYERS - 1) + "]");
  }
  if (!detail::is_valid_neural_ode_activation(spec.activation)) {
    throw std::invalid_argument("NeuralOdeSpec: invalid activation");
  }
  if (!std::isfinite(spec.leaky_slope)) {
    throw std::invalid_argument("NeuralOdeSpec: leaky_slope must be finite");
  }
  if (!spec.parm_names.empty() &&
      spec.parm_names.size() != static_cast<size_t>(spec.n_parm)) {
    throw std::invalid_argument(
        "NeuralOdeSpec: parm_names length must be 0 or n_parm");
  }

  CompiledNeuralOde out;
  std::memset(&out.desc, 0, sizeof(out.desc));
  out.desc.n_svar = static_cast<int32_t>(spec.n_svar);
  out.desc.n_cvar = static_cast<int32_t>(spec.n_cvar);
  out.desc.n_lc = static_cast<int32_t>(spec.n_lc);
  out.desc.n_parm = static_cast<int32_t>(spec.n_parm);
  out.desc.n_layers = static_cast<int32_t>(spec.hidden_dims.size() + 1u);
  out.desc.dims[0] = static_cast<int32_t>(d_in);
  for (size_t i = 0; i < spec.hidden_dims.size(); ++i) {
    const int h = spec.hidden_dims[i];
    if (h < 1 || h > TVB_NEURAL_ODE_MAX_WIDTH) {
      throw std::invalid_argument(
          "NeuralOdeSpec: hidden layer width must be in [1, " +
          std::to_string(TVB_NEURAL_ODE_MAX_WIDTH) + "]");
    }
    out.desc.dims[i + 1u] = static_cast<int32_t>(h);
  }
  out.desc.dims[out.desc.n_layers] = static_cast<int32_t>(spec.n_svar);

  int32_t off = 0;
  for (int l = 0; l < out.desc.n_layers; ++l) {
    const int32_t in_d = out.desc.dims[l];
    const int32_t out_d = out.desc.dims[l + 1];
    out.desc.w_offsets[l] = off;
    off += out_d * in_d;
    out.desc.b_offsets[l] = off;
    off += out_d;
  }
  out.desc.total_weights = off;
  out.desc.activation = static_cast<int32_t>(spec.activation);
  out.desc.leaky_slope = spec.leaky_slope;

  if (spec.weights.size() != static_cast<size_t>(off)) {
    throw std::invalid_argument(
        "NeuralOdeSpec: weights size (" + std::to_string(spec.weights.size()) +
        ") != expected (" + std::to_string(off) + ")");
  }
  for (float w : spec.weights) {
    if (!std::isfinite(w)) {
      throw std::invalid_argument("NeuralOdeSpec: weights must be finite");
    }
  }
  out.weights = spec.weights;
  if (!spec.parm_names.empty()) {
    out.parm_names = spec.parm_names;
  } else {
    out.parm_names.reserve(static_cast<size_t>(spec.n_parm));
    for (int k = 0; k < spec.n_parm; ++k) {
      out.parm_names.push_back("p" + std::to_string(k));
    }
  }

  const bool has_in_m = !spec.in_mean.empty();
  const bool has_in_s = !spec.in_inv_std.empty();
  if (has_in_m || has_in_s) {
    if (spec.in_mean.size() != static_cast<size_t>(d_in) ||
        spec.in_inv_std.size() != static_cast<size_t>(d_in)) {
      throw std::invalid_argument(
          "NeuralOdeSpec: in_mean and in_inv_std must both have length d_in");
    }
    for (size_t k = 0; k < static_cast<size_t>(d_in); ++k) {
      if (!std::isfinite(spec.in_mean[k]) ||
          !std::isfinite(spec.in_inv_std[k]) || spec.in_inv_std[k] <= 0.0f) {
        throw std::invalid_argument(
            "NeuralOdeSpec: in_mean must be finite and in_inv_std must be finite and > 0");
      }
    }
    out.in_mean = spec.in_mean;
    out.in_inv_std = spec.in_inv_std;
  }

  const bool has_out_s = !spec.out_scale.empty();
  const bool has_out_b = !spec.out_bias.empty();
  if (has_out_s || has_out_b) {
    if (spec.out_scale.size() != static_cast<size_t>(spec.n_svar) ||
        spec.out_bias.size() != static_cast<size_t>(spec.n_svar)) {
      throw std::invalid_argument(
          "NeuralOdeSpec: out_scale and out_bias must both have length n_svar");
    }
    for (size_t k = 0; k < static_cast<size_t>(spec.n_svar); ++k) {
      if (!std::isfinite(spec.out_scale[k]) ||
          !std::isfinite(spec.out_bias[k])) {
        throw std::invalid_argument(
            "NeuralOdeSpec: out_scale and out_bias must be finite");
      }
    }
    out.out_scale = spec.out_scale;
    out.out_bias = spec.out_bias;
  }

  out.refresh_desc_ptrs();
  return out;
}

struct CompiledSubnet {
  std::string name;
  std::string model_name;
  int model_id = -1;
  int n_svar = 0;
  int n_cvar = 0;
  int n_parm = 0;
  int n_nodes = 0;
  int n_modes = 1;
  double dt = 0.1;
  float dt_f32 = 0.1f;
  uint32_t K = 1;
  IntegratorKind integrator = IntegratorKind::Heun;
  std::vector<float> params;       // canonical (n_nodes, n_parm)
  int derived_size = 0;            // resolved derived_data length for this subnet
  std::vector<float> derived_data; // optional packed runtime derived matrices
  std::vector<float> sv_lo;        // empty or (n_svar,)
  std::vector<float> sv_hi;        // empty or (n_svar,)
  std::vector<int> clamp_idx;
  std::vector<float> clamp_val;    // (clamp_idx.size(), n_nodes, n_modes)
  std::vector<VoiTerm> voi_specs;  // non-empty
  std::vector<CompiledStim> stimuli;
  std::vector<int32_t> node_indices;
  std::vector<int> hist_cvars;     // sorted unique src cvars read by projections
  SpaceKind hist_space = SpaceKind::Node;
  int hist_n_nodes = 0;            // n_nodes for Node, n_rois for RoiPooled
  int max_idelay = 0;
  int min_horizon = 0;
  int horizon = 1;
  uint32_t H_cap = 4;
  bool has_surface_map = false;
  int n_rois = 0;
  int n_vertices = 0;
  std::vector<int32_t> region_mapping;
  std::vector<float> inv_roi_counts;
  bool has_local_coupling = false;
  int n_lc_channels = 0;
  std::vector<float> lc_weights;
  std::vector<int32_t> lc_indices;
  std::vector<int32_t> lc_indptr;
  std::vector<LocalSourceTerm> lc_sources;
  CompiledNoise noise;
  std::vector<uint8_t> state_variable_mask;  // length n_svar; 1 = integrated, 0 = non-integrated
  int n_int_svar = 0;
  bool all_svars_integrated = true;
  std::shared_ptr<const CustomDfunDescriptor> custom_kernel;
  bool has_neural_ode = false;
  CompiledNeuralOde neural_ode;
};

struct CompiledProjection {
  std::string name;
  int src_subnet = 0;
  int tgt_subnet = 0;
  bool is_intra = false;
  SpaceKind src_history_space = SpaceKind::Node;
  SpaceKind tgt_state_space = SpaceKind::Node;
  SpaceKind csr_row_space = SpaceKind::Node;
  SpaceKind csr_col_space = SpaceKind::Node;
  SpaceKind broadcast_space = SpaceKind::Node;
  int n_csr_rows = 0;
  int n_csr_cols = 0;
  std::vector<float> weights;
  std::vector<int32_t> indices;
  std::vector<int32_t> indptr;
  std::vector<int32_t> idelays;
  std::vector<float> lengths;
  float cv = 0.0f;
  float cv_min = 0.0f;
  DelayInterp delay_interp = DelayInterp::Nearest;
  std::vector<CompiledChannel> channels;
  CouplingKind coupling_kind = CouplingKind::Linear;
  bool has_pre = false;
  std::vector<float> coupling_params;  // padded to >= 8 floats for kernel safety
  size_t n_coupling_params_spec = 0;
  float scale = 1.0f;
  std::vector<float> mode_map;         // (src.n_modes, tgt.n_modes)
};

struct CompiledNetwork {
  uint32_t ir_version = kIrVersion;
  std::vector<CompiledSubnet> subnets;
  std::vector<uint64_t> subnet_kernel_fingerprints;
  // Stored in deterministic apply order:
  //   1. All intra-subnet projections (grouped by subnet 0..S-1, spec order)
  //   2. All inter-subnet projections (spec order)
  std::vector<CompiledProjection> projections;
  CouplingStageMode coupling_schedule = CouplingStageMode::OncePerStep;
  ScientificProfile profile = ScientificProfile::MosaicLegacy;
  double dt0 = 0.1;
  bool is_multirate = false;
  uint64_t network_hash = 0;
};

inline std::shared_ptr<const CompiledNetwork> compile_network(
    const NetworkSpec &spec) {
  if (spec.subnets.empty()) {
    throw std::invalid_argument("compile_network: subnets must be non-empty");
  }
  if (!detail::valid_schedule(spec.coupling_schedule)) {
    throw std::invalid_argument("compile_network: invalid coupling_schedule");
  }
  if (!detail::valid_profile(spec.profile)) {
    throw std::invalid_argument("compile_network: invalid scientific profile");
  }

  auto net = std::make_shared<CompiledNetwork>();
  net->coupling_schedule = spec.coupling_schedule;
  net->profile = spec.profile;
  net->subnets.resize(spec.subnets.size());
  net->subnet_kernel_fingerprints.resize(spec.subnets.size(), 0u);

  const auto &reg = ModelRegistry::instance();
  double dt0 = std::numeric_limits<double>::infinity();

  for (size_t s = 0; s < spec.subnets.size(); ++s) {
    const SubnetSpec &in = spec.subnets[s];
    CompiledSubnet &out = net->subnets[s];

    if (in.n_nodes <= 0) {
      throw std::invalid_argument("compile_network: subnet n_nodes must be > 0");
    }
    if (in.n_modes <= 0) {
      throw std::invalid_argument("compile_network: subnet n_modes must be > 0");
    }
    if (!std::isfinite(in.dt) || in.dt <= 0.0) {
      throw std::invalid_argument("compile_network: subnet dt must be finite and > 0");
    }
    const float dt_f32_check = static_cast<float>(in.dt);
    if (!std::isfinite(dt_f32_check) || dt_f32_check <= 0.0f) {
      throw std::invalid_argument(
          "compile_network: subnet dt narrows to non-finite or non-positive float32");
    }
    if (!detail::valid_integrator(in.integrator)) {
      throw std::invalid_argument("compile_network: invalid integrator kind");
    }
    if (in.min_horizon < 0 || in.min_horizon > kMaxHorizon) {
      throw std::invalid_argument(
          "compile_network: subnet min_horizon must be in [0, kMaxHorizon]");
    }

    const ModelInfo *mi = nullptr;
    if (in.custom_kernel != nullptr && in.neural_ode.has_value()) {
      throw std::invalid_argument(
          "compile_network: subnet cannot specify both custom_kernel and neural_ode");
    }
    if (in.custom_kernel != nullptr) {
      const CustomDfunDescriptor &ck = *in.custom_kernel;
      if (ck.fn == nullptr) {
        throw std::invalid_argument(
            "compile_network: custom_kernel has null function pointer");
      }
      if (ck.model_id < 100) {
        throw std::invalid_argument(
            "compile_network: custom_kernel model_id must be >= 100");
      }
      if (ck.n_svar < 1 || ck.n_svar > 64) {
        throw std::invalid_argument(
            "compile_network: custom_kernel n_svar must be in [1, 64]");
      }
      if (ck.n_cvar < 0 || ck.n_cvar > 64) {
        throw std::invalid_argument(
            "compile_network: custom_kernel n_cvar must be in [0, 64]");
      }
      if (ck.n_parm < 0) {
        throw std::invalid_argument(
            "compile_network: custom_kernel n_parm must be >= 0");
      }
      if (in.model_id >= 0 && in.model_id != ck.model_id) {
        throw std::invalid_argument(
            "compile_network: subnet model_id mismatches custom_kernel.model_id");
      }
      if (!in.model_name.empty() && !ck.model_name.empty() &&
          in.model_name != ck.model_name) {
        throw std::invalid_argument(
            "compile_network: subnet model_name mismatches custom_kernel.model_name");
      }

      net->subnet_kernel_fingerprints[s] = ck.fingerprint;
      out.custom_kernel = in.custom_kernel;
      out.name = in.name;
      out.model_name = !ck.model_name.empty() ? ck.model_name : in.model_name;
      out.model_id = ck.model_id;
      out.n_svar = ck.n_svar;
      out.n_cvar = ck.n_cvar;
      out.n_parm = ck.n_parm;
      out.n_lc_channels = 0;
    } else if (in.neural_ode.has_value()) {
      CompiledNeuralOde cnode = compile_neural_ode_spec(*in.neural_ode);
      if (in.model_id >= 0 && in.model_id != 13) {
        throw std::invalid_argument(
            "compile_network: subnet model_id must be -1 or 13 (MOD_NEURAL_ODE) for neural_ode");
      }
      if (!in.model_name.empty() && in.model_name != "NeuralODE") {
        throw std::invalid_argument(
            "compile_network: subnet model_name must be empty or 'NeuralODE' for neural_ode");
      }
      {
        detail::Fnv1a64 kfp;
        kfp.update_i32(13);
        kfp.update_str("NeuralODE");
        kfp.update_i32(cnode.desc.n_svar);
        kfp.update_i32(cnode.desc.n_cvar);
        kfp.update_i32(cnode.desc.n_lc);
        kfp.update_i32(cnode.desc.n_parm);
        kfp.update_i32(cnode.desc.n_layers);
        for (int l = 0; l <= cnode.desc.n_layers; ++l) {
          kfp.update_i32(cnode.desc.dims[l]);
        }
        kfp.update_i32(cnode.desc.activation);
        kfp.update_f32(cnode.desc.leaky_slope);
        kfp.update_i32(cnode.desc.has_in_norm);
        kfp.update_i32(cnode.desc.has_out_norm);
        net->subnet_kernel_fingerprints[s] = kfp.digest();
      }
      out.name = in.name;
      out.model_name = "NeuralODE";
      out.model_id = 13;
      out.n_svar = cnode.desc.n_svar;
      out.n_cvar = cnode.desc.n_cvar;
      out.n_parm = cnode.desc.n_parm;
      out.n_lc_channels = cnode.desc.n_lc;
      out.has_neural_ode = true;
      out.neural_ode = std::move(cnode);
    } else {
      if (in.model_id >= 0) {
        mi = reg.find_by_id(in.model_id);
        if (mi == nullptr) {
          throw std::invalid_argument("compile_network: unknown model_id " +
                                      std::to_string(in.model_id));
        }
        if (!in.model_name.empty() && mi->name != in.model_name) {
          throw std::invalid_argument(
              "compile_network: model_id and model_name mismatch");
        }
      } else if (!in.model_name.empty()) {
        mi = reg.find_by_name(in.model_name);
        if (mi == nullptr) {
          throw std::invalid_argument("compile_network: unknown model_name '" +
                                      in.model_name + "'");
        }
      } else {
        throw std::invalid_argument(
            "compile_network: subnet must specify model_id, model_name, or custom_kernel");
      }

      {
        detail::Fnv1a64 kfp;
        kfp.update_i32(mi->id);
        kfp.update_str(mi->name);
        kfp.update_str(!mi->kernel_def_fingerprint.empty()
                           ? mi->kernel_def_fingerprint
                           : mi->signature);
        net->subnet_kernel_fingerprints[s] = kfp.digest();
      }

      out.name = in.name;
      out.model_name = mi->name;
      out.model_id = mi->id;
      out.n_svar = mi->n_svar;
      out.n_cvar = mi->n_cvar;
      out.n_parm = mi->n_parm;
      out.n_lc_channels = mi->n_lc_channels;
    }
    out.n_nodes = in.n_nodes;
    out.n_modes = in.n_modes;
    out.dt = in.dt;
    out.dt_f32 = static_cast<float>(in.dt);
    out.integrator = in.integrator;
    out.min_horizon = in.min_horizon;

    if (in.dt < dt0) dt0 = in.dt;

    // Checked geometry products.
    const size_t node_modes =
        detail::checked_mul(static_cast<size_t>(out.n_nodes),
                            static_cast<size_t>(out.n_modes),
                            "compile_network: n_nodes*n_modes");
    (void)detail::checked_mul(static_cast<size_t>(out.n_svar), node_modes,
                              "compile_network: state size");
    (void)detail::checked_mul(static_cast<size_t>(out.n_cvar), node_modes,
                              "compile_network: coupling size");
    const size_t total_parm =
        detail::checked_mul(static_cast<size_t>(out.n_nodes),
                            static_cast<size_t>(out.n_parm),
                            "compile_network: param size");

    // Canonicalize params into node-major (n_nodes, n_parm) and validate finiteness.
    for (float pv : in.params) {
      if (!std::isfinite(pv)) {
        throw std::invalid_argument(
            "compile_network: subnet params must be finite");
      }
    }
    if (out.n_parm == 0) {
      if (!in.params.empty()) {
        throw std::invalid_argument(
            "compile_network: model takes 0 parameters but params is non-empty");
      }
    } else if (in.params.size() == static_cast<size_t>(out.n_parm)) {
      out.params.resize(total_parm);
      for (int n = 0; n < out.n_nodes; ++n) {
        std::copy(in.params.begin(), in.params.end(),
                  out.params.begin() +
                      static_cast<ptrdiff_t>(static_cast<size_t>(n) *
                                             static_cast<size_t>(out.n_parm)));
      }
    } else if (in.params.size() == total_parm) {
      out.params = in.params;
    } else {
      throw std::invalid_argument(
          "compile_network: params size must be n_parm or n_nodes * n_parm");
    }

    // Validate optional packed runtime derived_data (with dynamic n_modes sizing
    // for ReducedSet* models).
    int expected_derived_size = (mi != nullptr) ? mi->derived_size : 0;
    const bool is_rs_fhn = (out.model_name == "ReducedSetFitzHughNagumo");
    const bool is_rs_hr = (out.model_name == "ReducedSetHindmarshRose");
    if (is_rs_fhn || is_rs_hr) {
      const size_t nm = static_cast<size_t>(out.n_modes);
      const size_t nm2 =
          detail::checked_mul(nm, nm, "compile_network: ReducedSet n_modes^2");
      const size_t vec_part = detail::checked_mul(
          is_rs_fhn ? 6u : 12u, nm, "compile_network: ReducedSet derived vec size");
      const size_t mat_part = detail::checked_mul(
          3u, nm2, "compile_network: ReducedSet derived mat size");
      const size_t total_derived = detail::checked_add(
          vec_part, mat_part, "compile_network: ReducedSet derived total size");
      if (total_derived > kMaxDerivedDataFloats ||
          total_derived > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "compile_network: ReducedSet derived_size exceeds maximum allowed");
      }
      expected_derived_size = static_cast<int>(total_derived);
      if (out.n_modes != 3 && in.derived_data.empty()) {
        throw std::invalid_argument(
            "compile_network: ReducedSet* with n_modes != 3 requires explicit derived_data");
      }
    }
    out.derived_size = expected_derived_size;
    if (!in.derived_data.empty()) {
      if (expected_derived_size <= 0 ||
          in.derived_data.size() != static_cast<size_t>(expected_derived_size)) {
        throw std::invalid_argument(
            "compile_network: derived_data size must match model derived_size");
      }
      for (float dv : in.derived_data) {
        if (!std::isfinite(dv)) {
          throw std::invalid_argument(
              "compile_network: derived_data entries must be finite");
        }
      }
      out.derived_data = in.derived_data;
    }

    // Hopfield(dynamic=True) uses two coupling slots (c_0, c_1); ensure
    // coupling_ is sized for both when dynamic > 0.5 or a projection targets
    // slot 1 / PreSigmoidalClassicDynamic.
    if (mi != nullptr && out.model_name == "Hopfield" && out.n_cvar < 2) {
      bool need_two_cvars = false;
      for (size_t k = 0; k < mi->parm_names.size(); ++k) {
        if (mi->parm_names[k] == "dynamic") {
          for (int n = 0; n < out.n_nodes; ++n) {
            if (out.params[static_cast<size_t>(n) *
                               static_cast<size_t>(out.n_parm) +
                           k] > 0.5f) {
              need_two_cvars = true;
              break;
            }
          }
          break;
        }
      }
      if (!need_two_cvars) {
        for (const ProjectionSpec &pin : spec.projections) {
          if (pin.tgt_subnet != static_cast<int>(s)) continue;
          if (pin.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
            need_two_cvars = true;
            break;
          }
          for (const ChannelSpec &ch : pin.channels) {
            if (ch.tgt_cvar == 1) {
              need_two_cvars = true;
              break;
            }
          }
          if (need_two_cvars) break;
        }
      }
      if (need_two_cvars) {
        out.n_cvar = 2;
        (void)detail::checked_mul(static_cast<size_t>(out.n_cvar), node_modes,
                                  "compile_network: coupling size");
      }
    }

    // Validate sv_lo / sv_hi.
    if (!in.sv_lo.empty() && in.sv_lo.size() != static_cast<size_t>(out.n_svar)) {
      throw std::invalid_argument("compile_network: sv_lo size must be 0 or n_svar");
    }
    if (!in.sv_hi.empty() && in.sv_hi.size() != static_cast<size_t>(out.n_svar)) {
      throw std::invalid_argument("compile_network: sv_hi size must be 0 or n_svar");
    }
    if (!in.sv_lo.empty() || !in.sv_hi.empty()) {
      const float qnan = std::numeric_limits<float>::quiet_NaN();
      out.sv_lo = in.sv_lo.empty()
                      ? std::vector<float>(static_cast<size_t>(out.n_svar), qnan)
                      : in.sv_lo;
      out.sv_hi = in.sv_hi.empty()
                      ? std::vector<float>(static_cast<size_t>(out.n_svar), qnan)
                      : in.sv_hi;
      for (int sv = 0; sv < out.n_svar; ++sv) {
        const float lo = out.sv_lo[static_cast<size_t>(sv)];
        const float hi = out.sv_hi[static_cast<size_t>(sv)];
        if ((std::isinf(lo) && lo > 0.0f) || (std::isinf(hi) && hi < 0.0f)) {
          throw std::invalid_argument(
              "compile_network: invalid infinite sv_lo / sv_hi bound");
        }
        if (std::isfinite(lo) && std::isfinite(hi) && lo > hi) {
          throw std::invalid_argument("compile_network: sv_lo > sv_hi");
        }
      }
    }

    // Validate clamp_idx / clamp_val.
    for (int cidx : in.clamp_idx) {
      if (cidx < 0 || cidx >= out.n_svar) {
        throw std::out_of_range("compile_network: clamp_idx out of range");
      }
    }
    const size_t expected_clamp =
        detail::checked_mul(in.clamp_idx.size(), node_modes,
                            "compile_network: clamp_val size");
    if (in.clamp_val.size() != expected_clamp) {
      throw std::invalid_argument(
          "compile_network: clamp_val size must equal clamp_idx.size() * n_nodes * n_modes");
    }
    for (float cv : in.clamp_val) {
      if (!std::isfinite(cv)) {
        throw std::invalid_argument(
            "compile_network: clamp_val entries must be finite");
      }
    }
    out.clamp_idx = in.clamp_idx;
    out.clamp_val = in.clamp_val;

    // Validate voi_specs (default to Select(0..n_svar-1)).
    if (in.voi_specs.empty()) {
      out.voi_specs.reserve(static_cast<size_t>(out.n_svar));
      for (int sv = 0; sv < out.n_svar; ++sv) {
        out.voi_specs.push_back(VoiTerm{VoiOp::Select, sv, 0});
      }
    } else {
      out.voi_specs.reserve(in.voi_specs.size());
      for (const VoiTerm &vt : in.voi_specs) {
        if (!detail::valid_voi_op(vt.op)) {
          throw std::invalid_argument("compile_network: invalid VoiOp");
        }
        if (vt.a < 0 || vt.a >= out.n_svar) {
          throw std::out_of_range("compile_network: voi_specs.a out of range");
        }
        if ((vt.op == VoiOp::Sum || vt.op == VoiOp::Diff) &&
            (vt.b < 0 || vt.b >= out.n_svar)) {
          throw std::out_of_range("compile_network: voi_specs.b out of range");
        }
        out.voi_specs.push_back(vt);
      }
    }

    // Validate stimuli.
    out.stimuli.reserve(in.stimuli.size());
    for (const StimSpec &st : in.stimuli) {
      if (!detail::valid_stim_target(st.target)) {
        throw std::invalid_argument("compile_network: invalid StimTarget");
      }
      if (st.spatial_weights.size() != static_cast<size_t>(out.n_nodes)) {
        throw std::invalid_argument(
            "compile_network: stimulus spatial_weights size != n_nodes");
      }
      for (float sw : st.spatial_weights) {
        if (!std::isfinite(sw)) {
          throw std::invalid_argument(
              "compile_network: stimulus spatial_weights must be finite");
        }
      }
      for (float tv : st.discrete_temporal) {
        if (!std::isfinite(tv)) {
          throw std::invalid_argument(
              "compile_network: stimulus discrete_temporal must be finite");
        }
      }
      if (st.use_analytic_temporal) {
        if (!std::isfinite(st.stim_dt) || st.stim_dt <= 0.0) {
          throw std::invalid_argument(
              "compile_network: analytic stimulus stim_dt must be finite and > 0");
        }
        if (!std::isfinite(st.stim_t0)) {
          throw std::invalid_argument(
              "compile_network: analytic stimulus stim_t0 must be finite");
        }
        if (!detail::is_valid_equation_kind(st.temporal_eq.kind)) {
          throw std::invalid_argument(
              "compile_network: invalid analytic stimulus temporal_eq EquationKind");
        }
        for (double ep : st.temporal_eq.params) {
          if (!std::isfinite(ep)) {
            throw std::invalid_argument(
                "compile_network: analytic stimulus temporal_eq params must be finite");
          }
        }
      }
      const int idx_limit =
          (st.target == StimTarget::CouplingSlot) ? out.n_cvar : out.n_svar;
      for (int tidx : st.target_indices) {
        if (tidx < 0 || tidx >= idx_limit) {
          throw std::out_of_range(
              "compile_network: stimulus target_indices out of range");
        }
      }
      CompiledStim cs;
      cs.target = st.target;
      cs.target_indices = st.target_indices;
      cs.spatial_weights = st.spatial_weights;
      cs.discrete_temporal = st.discrete_temporal;
      cs.discrete_step_offset = st.discrete_step_offset;
      cs.continuous_time = st.continuous_time;
      cs.use_analytic_temporal = st.use_analytic_temporal;
      cs.temporal_eq = st.temporal_eq;
      cs.stim_dt = st.stim_dt;
      cs.stim_t0 = st.stim_t0;
      out.stimuli.push_back(std::move(cs));
    }

    // Validate optional node_indices.
    if (!in.node_indices.empty()) {
      if (in.node_indices.size() != static_cast<size_t>(out.n_nodes)) {
        throw std::invalid_argument(
            "compile_network: node_indices size != n_nodes");
      }
      for (int32_t gn : in.node_indices) {
        if (gn < 0) {
          throw std::out_of_range("compile_network: negative node_indices entry");
        }
      }
      out.node_indices = in.node_indices;
    }

    // Validate optional SurfaceRegionMapSpec.
    if (in.surface_map.n_rois != 0 || in.surface_map.n_vertices != 0 ||
        !in.surface_map.region_mapping.empty()) {
      if (in.surface_map.n_rois <= 0) {
        throw std::invalid_argument(
            "compile_network: surface_map.n_rois must be > 0");
      }
      if (in.surface_map.n_vertices < 0 ||
          in.surface_map.n_vertices > out.n_nodes) {
        throw std::invalid_argument(
            "compile_network: surface_map.n_vertices must be in [0, n_nodes]");
      }
      if (in.surface_map.region_mapping.size() !=
          static_cast<size_t>(out.n_nodes)) {
        throw std::invalid_argument(
            "compile_network: surface_map.region_mapping size != n_nodes");
      }
      std::vector<int> roi_counts(static_cast<size_t>(in.surface_map.n_rois), 0);
      for (int32_t rm : in.surface_map.region_mapping) {
        if (rm < 0 || rm >= in.surface_map.n_rois) {
          throw std::out_of_range(
              "compile_network: surface_map.region_mapping entry out of range");
        }
        roi_counts[static_cast<size_t>(rm)] += 1;
      }
      out.has_surface_map = true;
      out.n_rois = in.surface_map.n_rois;
      out.n_vertices = in.surface_map.n_vertices;
      out.region_mapping = in.surface_map.region_mapping;
      out.inv_roi_counts.resize(static_cast<size_t>(out.n_rois));
      for (int r = 0; r < out.n_rois; ++r) {
        const int cnt = roi_counts[static_cast<size_t>(r)];
        out.inv_roi_counts[static_cast<size_t>(r)] =
            (cnt > 0) ? (1.0f / static_cast<float>(cnt)) : 0.0f;
      }
    }

    // Validate optional LocalCouplingSpec.
    if (!in.local_coupling.indptr.empty() || !in.local_coupling.weights.empty() ||
        !in.local_coupling.indices.empty() || !in.local_coupling.sources.empty()) {
      if (in.custom_kernel != nullptr) {
        throw std::invalid_argument(
            "compile_network: local_coupling is not supported with custom_kernel");
      }
      if (in.local_coupling.indptr.size() !=
          static_cast<size_t>(out.n_nodes) + 1u) {
        throw std::invalid_argument(
            "compile_network: local_coupling indptr size must be n_nodes + 1");
      }
      if (in.local_coupling.indptr[0] != 0) {
        throw std::invalid_argument(
            "compile_network: local_coupling indptr[0] must be 0");
      }
      for (size_t r = 0; r < static_cast<size_t>(out.n_nodes); ++r) {
        if (in.local_coupling.indptr[r + 1] < in.local_coupling.indptr[r]) {
          throw std::invalid_argument(
              "compile_network: local_coupling indptr must be monotonic");
        }
      }
      const size_t lc_nnz = static_cast<size_t>(in.local_coupling.indptr.back());
      if (in.local_coupling.weights.size() != lc_nnz ||
          in.local_coupling.indices.size() != lc_nnz) {
        throw std::invalid_argument(
            "compile_network: local_coupling weights/indices size must match indptr.back()");
      }
      for (size_t e = 0; e < lc_nnz; ++e) {
        if (in.local_coupling.indices[e] < 0 ||
            in.local_coupling.indices[e] >= out.n_nodes) {
          throw std::out_of_range(
              "compile_network: local_coupling column index out of range");
        }
        if (!std::isfinite(in.local_coupling.weights[e])) {
          throw std::invalid_argument(
              "compile_network: local_coupling weights must be finite");
        }
      }

      std::vector<LocalSourceTerm> lc_sources = in.local_coupling.sources;
      if (lc_sources.empty() && in.custom_kernel == nullptr) {
        if (out.model_name == "Linear" || out.model_name == "Kuramoto" ||
            out.model_name == "Generic2dOscillator" ||
            out.model_name == "SupHopf" ||
            out.model_name == "ReducedWongWang" ||
            out.model_name == "ReducedWongWangExcInh" ||
            out.model_name == "DecoBalancedExcInh" ||
            out.model_name == "Epileptor" ||
            out.model_name == "Epileptor2D" ||
            out.model_name == "KIonEx" ||
            out.model_name == "ReducedSetFitzHughNagumo" ||
            out.model_name == "ReducedSetHindmarshRose") {
          lc_sources.push_back(LocalSourceTerm{LocalSourceKind::StateVar, 0, -1});
        } else if (out.model_name == "ZetterbergJansen") {
          lc_sources.push_back(
              LocalSourceTerm{LocalSourceKind::StateVar, 10, -1});
        } else if (out.model_name == "LarterBreakspear") {
          lc_sources.push_back(
              LocalSourceTerm{LocalSourceKind::LarterBreakspearQV, 0, -1});
        } else if (out.model_name == "JansenRit") {
          lc_sources.push_back(LocalSourceTerm{LocalSourceKind::StateDiff, 1, 2});
        } else if (out.model_name == "WilsonCowan" ||
                   out.model_name == "ZerlautAdaptationFirstOrder" ||
                   out.model_name == "ZerlautAdaptationSecondOrder") {
          lc_sources.push_back(LocalSourceTerm{LocalSourceKind::StateVar, 0, -1});
          lc_sources.push_back(LocalSourceTerm{LocalSourceKind::StateVar, 1, -1});
        } else if (out.model_name == "EpileptorRestingState") {
          lc_sources.push_back(LocalSourceTerm{LocalSourceKind::StateVar, 0, -1});
          lc_sources.push_back(LocalSourceTerm{LocalSourceKind::StateVar, 6, -1});
        } else if (out.has_neural_ode) {
          if (out.n_lc_channels <= 0) {
            throw std::invalid_argument(
                "compile_network: NeuralODE subnet with local_coupling requires n_lc > 0");
          }
          for (int l = 0; l < out.n_lc_channels; ++l) {
            lc_sources.push_back(
                LocalSourceTerm{LocalSourceKind::StateVar,
                                (l < out.n_svar) ? l : 0, -1});
          }
        } else {
          throw std::invalid_argument(
              "compile_network: local_coupling sources required for model '" +
              out.model_name + "'");
        }
      }

      for (const LocalSourceTerm &st : lc_sources) {
        if (!detail::valid_local_source_kind(st.kind)) {
          throw std::invalid_argument(
              "compile_network: invalid LocalSourceKind");
        }
        if (st.svar_a < 0 || st.svar_a >= out.n_svar) {
          throw std::out_of_range(
              "compile_network: local_coupling source svar_a out of range");
        }
        if (st.kind == LocalSourceKind::StateDiff &&
            (st.svar_b < 0 || st.svar_b >= out.n_svar)) {
          throw std::out_of_range(
              "compile_network: local_coupling source svar_b out of range");
        }
        if (st.kind == LocalSourceKind::LarterBreakspearQV &&
            out.n_parm < 32) {
          throw std::invalid_argument(
              "compile_network: LarterBreakspearQV requires n_parm >= 32");
        }
      }

      if (out.has_neural_ode &&
          static_cast<int>(lc_sources.size()) != out.n_lc_channels) {
        throw std::invalid_argument(
            "compile_network: NeuralODE local_coupling sources count must match n_lc");
      }

      out.has_local_coupling = true;
      out.lc_weights = in.local_coupling.weights;
      out.lc_indices = in.local_coupling.indices;
      out.lc_indptr = in.local_coupling.indptr;
      out.lc_sources = std::move(lc_sources);
    }

    // Validate optional state_variable_mask (default: all 1s).
    if (in.state_variable_mask.empty()) {
      out.state_variable_mask.assign(static_cast<size_t>(out.n_svar), 1u);
      out.n_int_svar = out.n_svar;
      out.all_svars_integrated = true;
    } else {
      if (in.state_variable_mask.size() != static_cast<size_t>(out.n_svar)) {
        throw std::invalid_argument(
            "compile_network: state_variable_mask size must equal n_svar");
      }
      out.state_variable_mask.resize(static_cast<size_t>(out.n_svar));
      int n_int = 0;
      for (int sv = 0; sv < out.n_svar; ++sv) {
        const uint8_t bit =
            (in.state_variable_mask[static_cast<size_t>(sv)] != 0u) ? 1u : 0u;
        out.state_variable_mask[static_cast<size_t>(sv)] = bit;
        n_int += static_cast<int>(bit);
      }
      if (n_int <= 0) {
        throw std::invalid_argument(
            "compile_network: state_variable_mask must have at least one integrated variable");
      }
      out.n_int_svar = n_int;
      out.all_svars_integrated = (n_int == out.n_svar);
    }

    // Validate & compile NoiseSpec.
    if (!detail::is_valid_noise_kind(in.noise.kind)) {
      throw std::invalid_argument("compile_network: invalid NoiseKind");
    }
    if (!detail::is_valid_rng_kind(in.noise.rng_kind)) {
      throw std::invalid_argument("compile_network: invalid RngKind");
    }
    if (!detail::is_valid_equation_kind(in.noise.mul_equation.kind)) {
      throw std::invalid_argument(
          "compile_network: invalid noise mul_equation EquationKind");
    }
    for (double p : in.noise.mul_equation.params) {
      if (!std::isfinite(p)) {
        throw std::invalid_argument(
            "compile_network: noise mul_equation params must be finite");
      }
    }

    if (!std::isfinite(in.noise.ntau) || in.noise.ntau < 0.0) {
      throw std::invalid_argument(
          "compile_network: noise ntau must be finite and >= 0");
    }
    for (float v : in.noise.nsig) {
      if (!std::isfinite(v) || v < 0.0f) {
        throw std::invalid_argument(
            "compile_network: noise nsig entries must be finite and >= 0");
      }
    }

    out.noise.kind = in.noise.kind;
    out.noise.rng_kind = in.noise.rng_kind;
    out.noise.seed = in.noise.seed;
    out.noise.has_mt_state = in.noise.has_mt_state;
    out.noise.mt_state = in.noise.mt_state;
    out.noise.ntau = in.noise.ntau;
    out.noise.mul_equation = in.noise.mul_equation;

    if (in.noise.kind != NoiseKind::None) {
      if (in.noise.has_mt_state && !detail::is_valid_mt_state(in.noise.mt_state)) {
        throw std::invalid_argument(
            "compile_network: invalid noise NumPyMT19937State");
      }

      const size_t state_sz =
          static_cast<size_t>(out.n_svar) * node_modes;
      const size_t svar_nodes =
          static_cast<size_t>(out.n_svar) * static_cast<size_t>(out.n_nodes);
      const size_t nsig_sz = in.noise.nsig.size();
      out.noise.nsig_full.resize(state_sz, 0.0f);

      if (nsig_sz == state_sz) {
        out.noise.nsig_full = in.noise.nsig;
      } else if (nsig_sz == svar_nodes) {
        for (int sv = 0; sv < out.n_svar; ++sv) {
          for (int j = 0; j < out.n_nodes; ++j) {
            const float v =
                in.noise.nsig[static_cast<size_t>(sv) *
                                  static_cast<size_t>(out.n_nodes) +
                              static_cast<size_t>(j)];
            const size_t base =
                (static_cast<size_t>(sv) * static_cast<size_t>(out.n_nodes) +
                 static_cast<size_t>(j)) *
                static_cast<size_t>(out.n_modes);
            for (int m = 0; m < out.n_modes; ++m) {
              out.noise.nsig_full[base + static_cast<size_t>(m)] = v;
            }
          }
        }
      } else if (nsig_sz == static_cast<size_t>(out.n_svar)) {
        for (int sv = 0; sv < out.n_svar; ++sv) {
          const float v = in.noise.nsig[static_cast<size_t>(sv)];
          const size_t base = static_cast<size_t>(sv) * node_modes;
          std::fill_n(out.noise.nsig_full.data() + base, node_modes, v);
        }
      } else if (nsig_sz == 1u) {
        std::fill(out.noise.nsig_full.begin(), out.noise.nsig_full.end(),
                  in.noise.nsig[0]);
      } else if (nsig_sz == 0u) {
        std::fill(out.noise.nsig_full.begin(), out.noise.nsig_full.end(), 0.0f);
      } else {
        throw std::invalid_argument(
            "compile_network: noise nsig size must be 0, 1, n_svar, n_svar*n_nodes, or n_svar*n_nodes*n_modes");
      }

      const size_t int_state_sz =
          static_cast<size_t>(out.n_int_svar) * node_modes;
      if (!in.noise.init_eta.empty()) {
        if (in.noise.init_eta.size() != int_state_sz) {
          throw std::invalid_argument(
              "compile_network: noise init_eta size must be 0 or n_int_svar*n_nodes*n_modes");
        }
        for (double e : in.noise.init_eta) {
          if (!std::isfinite(e)) {
            throw std::invalid_argument(
                "compile_network: noise init_eta entries must be finite");
          }
        }
        out.noise.init_eta = in.noise.init_eta;
      }
    }
  }

  // Compute master clock dt0 and integer cadences K_j.
  net->dt0 = dt0;
  bool any_multirate = false;
  for (size_t s = 0; s < net->subnets.size(); ++s) {
    CompiledSubnet &sn = net->subnets[s];
    const double ratio = sn.dt / dt0;
    const double rounded = std::round(ratio);
    const double tol = 1e-12 + 1e-9 * std::fabs(rounded);
    if (!std::isfinite(ratio) || rounded < 1.0 ||
        rounded > static_cast<double>(std::numeric_limits<uint32_t>::max()) ||
        std::fabs(ratio - rounded) > tol) {
      throw std::invalid_argument(
          "compile_network: subnet dt must be an exact integer multiple of dt0");
    }
    sn.K = static_cast<uint32_t>(rounded);
    if (sn.K > 1u) any_multirate = true;
  }
  net->is_multirate = any_multirate;

  // CouplingStageMode::PerStage restrictions.
  if (net->coupling_schedule == CouplingStageMode::PerStage) {
    if (any_multirate) {
      throw std::invalid_argument(
          "compile_network: PerStage coupling is incompatible with multi-rate subnets");
    }
    for (const CompiledSubnet &sn : net->subnets) {
      if (sn.integrator == IntegratorKind::RK4) {
        throw std::invalid_argument(
            "compile_network: PerStage coupling is incompatible with RK4 integrator");
      }
    }
  }

  // Validate projections and collect per-source hist_cvars + max_idelay + hist_space.
  std::vector<std::vector<int>> raw_hist_cvars(net->subnets.size());
  std::vector<bool> src_uses_node_hist(net->subnets.size(), false);
  std::vector<bool> src_uses_roi_hist(net->subnets.size(), false);
  std::vector<CompiledProjection> validated_projs;
  validated_projs.reserve(spec.projections.size());

  const int n_sn = static_cast<int>(net->subnets.size());
  for (size_t pi = 0; pi < spec.projections.size(); ++pi) {
    const ProjectionSpec &pin = spec.projections[pi];
    if (pin.src_subnet < 0 || pin.src_subnet >= n_sn) {
      throw std::out_of_range("compile_network: projection src_subnet out of range");
    }
    if (pin.tgt_subnet < 0 || pin.tgt_subnet >= n_sn) {
      throw std::out_of_range("compile_network: projection tgt_subnet out of range");
    }
    if (!detail::valid_coupling_kind(pin.coupling_kind)) {
      throw std::invalid_argument("compile_network: invalid CouplingKind");
    }
    if (!std::isfinite(pin.scale)) {
      throw std::invalid_argument("compile_network: projection scale must be finite");
    }
    if (!std::isfinite(pin.cv) || pin.cv < 0.0f) {
      throw std::invalid_argument("compile_network: projection cv must be finite and >= 0");
    }
    if (!std::isfinite(pin.cv_min) || pin.cv_min < 0.0f) {
      throw std::invalid_argument("compile_network: projection cv_min must be finite and >= 0");
    }
    if (pin.delay_interp != DelayInterp::Nearest &&
        pin.delay_interp != DelayInterp::Linear &&
        pin.delay_interp != DelayInterp::CubicHermite) {
      throw std::invalid_argument("compile_network: invalid DelayInterp");
    }
    if (!detail::valid_space_kind(pin.src_history_space) ||
        !detail::valid_space_kind(pin.tgt_state_space) ||
        !detail::valid_space_kind(pin.csr_row_space) ||
        !detail::valid_space_kind(pin.csr_col_space) ||
        !detail::valid_space_kind(pin.broadcast_space)) {
      throw std::invalid_argument("compile_network: invalid projection SpaceKind");
    }

    CompiledSubnet &src = net->subnets[static_cast<size_t>(pin.src_subnet)];
    const CompiledSubnet &tgt = net->subnets[static_cast<size_t>(pin.tgt_subnet)];

    if ((pin.src_history_space == SpaceKind::RoiPooled ||
         pin.csr_col_space == SpaceKind::RoiPooled) &&
        !src.has_surface_map) {
      throw std::invalid_argument(
          "compile_network: RoiPooled source space requires surface_map on source subnet");
    }
    if ((pin.tgt_state_space == SpaceKind::RoiPooled ||
         pin.csr_row_space == SpaceKind::RoiPooled) &&
        !tgt.has_surface_map) {
      throw std::invalid_argument(
          "compile_network: RoiPooled target space requires surface_map on target subnet");
    }
    if (pin.csr_col_space != pin.src_history_space) {
      throw std::invalid_argument(
          "compile_network: projection csr_col_space must match src_history_space");
    }
    if (pin.broadcast_space == SpaceKind::RoiPooled) {
      throw std::invalid_argument(
          "compile_network: projection broadcast_space cannot be RoiPooled");
    }

    const bool has_pre = detail::coupling_has_pre(pin.coupling_kind);
    if (has_pre && pin.csr_row_space != pin.tgt_state_space) {
      throw std::invalid_argument(
          "compile_network: projection csr_row_space must match tgt_state_space when coupling has pre-op");
    }

    // Track and reject mixed Node + RoiPooled history consumers on same source subnet.
    const size_t src_idx = static_cast<size_t>(pin.src_subnet);
    if (pin.src_history_space == SpaceKind::RoiPooled) {
      src_uses_roi_hist[src_idx] = true;
    } else {
      src_uses_node_hist[src_idx] = true;
    }
    if (src_uses_node_hist[src_idx] && src_uses_roi_hist[src_idx]) {
      throw std::invalid_argument(
          "compile_network: mixed Node and RoiPooled history consumers on same subnet are not supported");
    }

    const int n_csr_rows =
        (pin.csr_row_space == SpaceKind::RoiPooled) ? tgt.n_rois : tgt.n_nodes;
    const int n_csr_cols =
        (pin.csr_col_space == SpaceKind::RoiPooled) ? src.n_rois : src.n_nodes;

    if (pin.indptr.size() != static_cast<size_t>(n_csr_rows) + 1u) {
      throw std::invalid_argument(
          "compile_network: projection indptr size must be n_csr_rows + 1");
    }
    if (pin.indptr[0] != 0) {
      throw std::invalid_argument("compile_network: projection indptr[0] must be 0");
    }
    for (size_t r = 0; r < static_cast<size_t>(n_csr_rows); ++r) {
      if (pin.indptr[r + 1] < pin.indptr[r]) {
        throw std::invalid_argument("compile_network: projection indptr must be monotonic");
      }
    }
    const size_t nnz = static_cast<size_t>(pin.indptr.back());
    if (pin.weights.size() != nnz || pin.indices.size() != nnz ||
        pin.idelays.size() != nnz) {
      throw std::invalid_argument(
          "compile_network: projection weights/indices/idelays size must match indptr.back()");
    }
    const bool has_lengths = !pin.lengths.empty();
    if (has_lengths && pin.lengths.size() != nnz) {
      throw std::invalid_argument(
          "compile_network: projection lengths must be empty or match indptr.back()");
    }
    float max_len = 0.0f;
    for (float lv : pin.lengths) {
      if (!std::isfinite(lv) || lv < 0.0f) {
        throw std::invalid_argument(
            "compile_network: projection lengths must be finite and >= 0");
      }
      if (lv > max_len) max_len = lv;
    }
    for (size_t e = 0; e < nnz; ++e) {
      if (pin.indices[e] < 0 || pin.indices[e] >= n_csr_cols) {
        throw std::out_of_range(
            "compile_network: projection source index out of range");
      }
      if (!std::isfinite(pin.weights[e])) {
        throw std::invalid_argument(
            "compile_network: projection weights must be finite");
      }
      if (pin.idelays[e] < 0) {
        throw std::invalid_argument("compile_network: negative projection idelay");
      }
      if (pin.idelays[e] >= (1 << 29)) {
        throw std::invalid_argument(
            "compile_network: projection idelay exceeds maximum allowed (2^29 - 1)");
      }
      if (pin.idelays[e] > src.max_idelay) {
        src.max_idelay = pin.idelays[e];
      }
    }
    if (has_lengths &&
        (pin.delay_interp != DelayInterp::Nearest || pin.cv_min > 0.0f)) {
      const float cv_eff =
          (pin.cv_min > 0.0f)
              ? ((pin.cv > 0.0f) ? std::min(pin.cv, pin.cv_min) : pin.cv_min)
              : pin.cv;
      if (max_len > 0.0f && cv_eff <= 0.0f) {
        throw std::invalid_argument(
            "compile_network: non-zero lengths with cv_min/DelayInterp require cv > 0 or cv_min > 0");
      }
      if (cv_eff > 0.0f && src.dt > 0.0) {
        const double tau_max = static_cast<double>(max_len) /
                               (static_cast<double>(cv_eff) * src.dt);
        const int margin = (pin.delay_interp == DelayInterp::CubicHermite) ? 2
                         : (pin.delay_interp == DelayInterp::Linear) ? 1 : 0;
        const int d_req = static_cast<int>(std::ceil(tau_max)) + margin;
        if (d_req >= (1 << 29)) {
          throw std::invalid_argument(
              "compile_network: interpolated/min-cv delay exceeds maximum allowed");
        }
        if (d_req > src.max_idelay) {
          src.max_idelay = d_req;
        }
      }
    }

    if (pin.channels.empty()) {
      throw std::invalid_argument("compile_network: projection channels must be non-empty");
    }

    const size_t min_cp = detail::min_coupling_params(pin.coupling_kind);
    if (pin.coupling_params.size() < min_cp) {
      throw std::invalid_argument(
          "compile_network: insufficient coupling_params for CouplingKind");
    }
    for (float cpv : pin.coupling_params) {
      if (!std::isfinite(cpv)) {
        throw std::invalid_argument(
            "compile_network: projection coupling_params must be finite");
      }
    }

    if (pin.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic) {
      if (n_csr_rows != n_csr_cols) {
        throw std::invalid_argument(
            "compile_network: PreSigmoidalClassicDynamic requires square CSR (n_csr_rows == n_csr_cols)");
      }
      if (tgt.n_cvar < 2) {
        throw std::invalid_argument(
            "compile_network: PreSigmoidalClassicDynamic requires target subnet n_cvar >= 2");
      }
    }

    CompiledProjection pout;
    pout.name = pin.name;
    pout.src_subnet = pin.src_subnet;
    pout.tgt_subnet = pin.tgt_subnet;
    pout.is_intra = (pin.src_subnet == pin.tgt_subnet);
    pout.src_history_space = pin.src_history_space;
    pout.tgt_state_space = pin.tgt_state_space;
    pout.csr_row_space = pin.csr_row_space;
    pout.csr_col_space = pin.csr_col_space;
    pout.broadcast_space = pin.broadcast_space;
    pout.n_csr_rows = n_csr_rows;
    pout.n_csr_cols = n_csr_cols;
    pout.weights = pin.weights;
    pout.indices = pin.indices;
    pout.indptr = pin.indptr;
    pout.idelays = pin.idelays;
    pout.lengths = pin.lengths;
    pout.cv = pin.cv;
    pout.cv_min = pin.cv_min;
    pout.delay_interp = pin.delay_interp;
    pout.coupling_kind = pin.coupling_kind;
    pout.has_pre = has_pre;
    pout.scale = pin.scale;
    pout.n_coupling_params_spec = pin.coupling_params.size();

    // Pad coupling_params to >= 8 floats so cfun_pre/cfun_post never read OOB.
    const size_t cfp_len = std::max<size_t>(pin.coupling_params.size(), 8u);
    pout.coupling_params.assign(cfp_len, 0.0f);
    std::copy(pin.coupling_params.begin(), pin.coupling_params.end(),
              pout.coupling_params.begin());
    if (pin.coupling_kind == CouplingKind::Kuramoto &&
        pin.coupling_params.size() == 1u) {
      pout.coupling_params[1] = 1.0f / static_cast<float>(n_csr_cols);
    }

    // Validate & build mode_map.
    const size_t mm_len =
        detail::checked_mul(static_cast<size_t>(src.n_modes),
                            static_cast<size_t>(tgt.n_modes),
                            "compile_network: mode_map size");
    if (pin.mode_map.empty()) {
      pout.mode_map.assign(mm_len, 0.0f);
      const int m_min = std::min(src.n_modes, tgt.n_modes);
      for (int m = 0; m < m_min; ++m) {
        pout.mode_map[static_cast<size_t>(m) * static_cast<size_t>(tgt.n_modes) +
                      static_cast<size_t>(m)] = 1.0f;
      }
    } else if (pin.mode_map.size() == mm_len) {
      for (float mv : pin.mode_map) {
        if (!std::isfinite(mv)) {
          throw std::invalid_argument(
              "compile_network: projection mode_map must be finite");
        }
      }
      pout.mode_map = pin.mode_map;
    } else {
      throw std::invalid_argument(
          "compile_network: mode_map size must equal src.n_modes * tgt.n_modes");
    }

    // Validate channels.
    pout.channels.reserve(pin.channels.size());
    for (const ChannelSpec &ch : pin.channels) {
      if (ch.src_cvars.empty()) {
        throw std::invalid_argument(
            "compile_network: channel src_cvars must be non-empty");
      }
      if (pin.coupling_kind == CouplingKind::PreSigmoidalClassicDynamic &&
          ch.src_cvars.size() < 2u) {
        throw std::invalid_argument(
            "compile_network: PreSigmoidalClassicDynamic requires channel src_cvars.size() >= 2");
      }
      if (ch.tgt_cvar < 0 || ch.tgt_cvar >= tgt.n_cvar) {
        throw std::out_of_range("compile_network: channel tgt_cvar out of range");
      }
      if (!std::isfinite(ch.target_scale)) {
        throw std::invalid_argument(
            "compile_network: channel target_scale must be finite");
      }
      int resolved_tgt_state = ch.tgt_state_cvar;
      if (resolved_tgt_state < 0) {
        resolved_tgt_state = 0;
      } else if (resolved_tgt_state >= tgt.n_svar) {
        throw std::out_of_range(
            "compile_network: channel tgt_state_cvar out of range");
      }
      for (int scv : ch.src_cvars) {
        if (scv < 0 || scv >= src.n_svar) {
          throw std::out_of_range("compile_network: channel src_cvar out of range");
        }
        raw_hist_cvars[static_cast<size_t>(pin.src_subnet)].push_back(scv);
      }
      CompiledChannel cch;
      cch.src_cvars = ch.src_cvars;
      cch.tgt_cvar = ch.tgt_cvar;
      cch.target_scale = ch.target_scale;
      cch.tgt_state_cvar = resolved_tgt_state;
      pout.channels.push_back(std::move(cch));
    }

    validated_projs.push_back(std::move(pout));
  }

  // Finalize per-subnet hist_space, hist_n_nodes, hist_cvars, horizon, and H_cap.
  std::vector<std::unordered_map<int, int>> svar_to_hist_slot(net->subnets.size());
  for (size_t s = 0; s < net->subnets.size(); ++s) {
    CompiledSubnet &sn = net->subnets[s];
    sn.hist_space =
        src_uses_roi_hist[s] ? SpaceKind::RoiPooled : SpaceKind::Node;
    sn.hist_n_nodes =
        (sn.hist_space == SpaceKind::RoiPooled) ? sn.n_rois : sn.n_nodes;
    auto &hc = raw_hist_cvars[s];
    std::sort(hc.begin(), hc.end());
    hc.erase(std::unique(hc.begin(), hc.end()), hc.end());
    sn.hist_cvars = std::move(hc);
    for (size_t slot = 0; slot < sn.hist_cvars.size(); ++slot) {
      svar_to_hist_slot[s][sn.hist_cvars[slot]] = static_cast<int>(slot);
    }
    sn.horizon = std::max(1, std::max(sn.max_idelay + 1, sn.min_horizon));
    sn.H_cap = detail::next_pow2_u32(static_cast<uint64_t>(sn.horizon) + 2u);
    if (sn.min_horizon > 0 &&
        sn.H_cap < static_cast<uint32_t>(sn.min_horizon)) {
      sn.H_cap = detail::next_pow2_u32(static_cast<uint64_t>(sn.min_horizon));
    }
    const size_t hist_node_modes =
        static_cast<size_t>(sn.hist_n_nodes) * static_cast<size_t>(sn.n_modes);
    const size_t ring_plane = detail::checked_mul(
        sn.hist_cvars.size(), hist_node_modes, "compile_network: hist ring plane");
    (void)detail::checked_mul(ring_plane, static_cast<size_t>(sn.H_cap),
                              "compile_network: hist ring size");
  }

  // Map each channel's src_cvars -> compact hist_cvar_slots.
  for (CompiledProjection &p : validated_projs) {
    const auto &slot_map = svar_to_hist_slot[static_cast<size_t>(p.src_subnet)];
    for (CompiledChannel &ch : p.channels) {
      ch.hist_cvar_slots.reserve(ch.src_cvars.size());
      for (int scv : ch.src_cvars) {
        ch.hist_cvar_slots.push_back(slot_map.at(scv));
      }
    }
  }

  // Deterministic projection apply order:
  //   1. All intra-subnet projections (subnet 0..S-1, preserving spec order)
  //   2. All inter-subnet projections (preserving spec order)
  net->projections.reserve(validated_projs.size());
  for (int s = 0; s < n_sn; ++s) {
    for (CompiledProjection &p : validated_projs) {
      if (p.is_intra && p.src_subnet == s) {
        net->projections.push_back(std::move(p));
      }
    }
  }
  for (CompiledProjection &p : validated_projs) {
    if (!p.is_intra) {
      net->projections.push_back(std::move(p));
    }
  }

  // Deterministic 64-bit FNV-1a network_hash.
  detail::Fnv1a64 h;
  h.update_u32(net->ir_version);
  h.update_i32(static_cast<int32_t>(net->coupling_schedule));
  h.update_i32(static_cast<int32_t>(net->profile));
  h.update_f64(net->dt0);
  h.update_u64(static_cast<uint64_t>(net->subnets.size()));
  for (size_t s = 0; s < net->subnets.size(); ++s) {
    const CompiledSubnet &sn = net->subnets[s];
    h.update_u64(net->subnet_kernel_fingerprints[s]);
    h.update_u32(sn.custom_kernel ? 1u : 0u);
    h.update_u32(sn.has_neural_ode ? 1u : 0u);
    if (sn.has_neural_ode) {
      h.update_u64(static_cast<uint64_t>(sn.neural_ode.weights.size()));
      for (float v : sn.neural_ode.weights) h.update_f32(v);
      h.update_u64(static_cast<uint64_t>(sn.neural_ode.in_mean.size()));
      for (float v : sn.neural_ode.in_mean) h.update_f32(v);
      h.update_u64(static_cast<uint64_t>(sn.neural_ode.in_inv_std.size()));
      for (float v : sn.neural_ode.in_inv_std) h.update_f32(v);
      h.update_u64(static_cast<uint64_t>(sn.neural_ode.out_scale.size()));
      for (float v : sn.neural_ode.out_scale) h.update_f32(v);
      h.update_u64(static_cast<uint64_t>(sn.neural_ode.out_bias.size()));
      for (float v : sn.neural_ode.out_bias) h.update_f32(v);
    }
    h.update_str(sn.name);
    h.update_str(sn.model_name);
    h.update_i32(sn.model_id);
    h.update_i32(sn.n_svar);
    h.update_i32(sn.n_cvar);
    h.update_i32(sn.n_parm);
    h.update_i32(sn.n_nodes);
    h.update_i32(sn.n_modes);
    h.update_f64(sn.dt);
    h.update_u32(sn.K);
    h.update_i32(static_cast<int32_t>(sn.integrator));
    h.update_u64(static_cast<uint64_t>(sn.params.size()));
    for (float v : sn.params) h.update_f32(v);
    h.update_u64(static_cast<uint64_t>(sn.derived_data.size()));
    for (float v : sn.derived_data) h.update_f32(v);
    h.update_u64(static_cast<uint64_t>(sn.sv_lo.size()));
    for (float v : sn.sv_lo) h.update_f32(v);
    h.update_u64(static_cast<uint64_t>(sn.sv_hi.size()));
    for (float v : sn.sv_hi) h.update_f32(v);
    h.update_u64(static_cast<uint64_t>(sn.clamp_idx.size()));
    for (int v : sn.clamp_idx) h.update_i32(v);
    h.update_u64(static_cast<uint64_t>(sn.clamp_val.size()));
    for (float v : sn.clamp_val) h.update_f32(v);
    h.update_u64(static_cast<uint64_t>(sn.voi_specs.size()));
    for (const VoiTerm &vt : sn.voi_specs) {
      h.update_i32(static_cast<int32_t>(vt.op));
      h.update_i32(vt.a);
      h.update_i32(vt.b);
    }
    h.update_u64(static_cast<uint64_t>(sn.stimuli.size()));
    for (const CompiledStim &st : sn.stimuli) {
      h.update_i32(static_cast<int32_t>(st.target));
      h.update_u32(st.continuous_time ? 1u : 0u);
      h.update_u32(st.use_analytic_temporal ? 1u : 0u);
      if (st.use_analytic_temporal) {
        h.update_i32(static_cast<int32_t>(st.temporal_eq.kind));
        for (double p : st.temporal_eq.params) h.update_f64(p);
        h.update_f64(st.stim_dt);
        h.update_f64(st.stim_t0);
      }
      h.update_u64(static_cast<uint64_t>(st.target_indices.size()));
      for (int v : st.target_indices) h.update_i32(v);
      h.update_u64(static_cast<uint64_t>(st.spatial_weights.size()));
      for (float v : st.spatial_weights) h.update_f32(v);
      // Transient per-slice discrete_temporal waveform is excluded from structural
      // network_hash so checkpoints resume cleanly across different slice lengths.
    }
    h.update_u64(static_cast<uint64_t>(sn.node_indices.size()));
    for (int32_t v : sn.node_indices) h.update_i32(v);
    h.update_i32(static_cast<int32_t>(sn.hist_space));
    h.update_i32(sn.hist_n_nodes);
    h.update_u64(static_cast<uint64_t>(sn.hist_cvars.size()));
    for (int v : sn.hist_cvars) h.update_i32(v);
    h.update_i32(sn.min_horizon);
    h.update_i32(sn.horizon);
    h.update_u32(sn.H_cap);
    h.update_u32(sn.has_surface_map ? 1u : 0u);
    h.update_i32(sn.n_rois);
    h.update_i32(sn.n_vertices);
    h.update_u64(static_cast<uint64_t>(sn.region_mapping.size()));
    for (int32_t v : sn.region_mapping) h.update_i32(v);
    h.update_u32(sn.has_local_coupling ? 1u : 0u);
    h.update_u64(static_cast<uint64_t>(sn.lc_indptr.size()));
    for (int32_t v : sn.lc_indptr) h.update_i32(v);
    h.update_u64(static_cast<uint64_t>(sn.lc_indices.size()));
    for (int32_t v : sn.lc_indices) h.update_i32(v);
    h.update_u64(static_cast<uint64_t>(sn.lc_weights.size()));
    for (float v : sn.lc_weights) h.update_f32(v);
    h.update_u64(static_cast<uint64_t>(sn.lc_sources.size()));
    for (const LocalSourceTerm &st : sn.lc_sources) {
      h.update_i32(static_cast<int32_t>(st.kind));
      h.update_i32(st.svar_a);
      h.update_i32(st.svar_b);
    }
    h.update_u64(static_cast<uint64_t>(sn.state_variable_mask.size()));
    if (!sn.state_variable_mask.empty()) {
      h.update_bytes(sn.state_variable_mask.data(),
                     sn.state_variable_mask.size());
    }
    h.update_i32(static_cast<int32_t>(sn.noise.kind));
    h.update_i32(static_cast<int32_t>(sn.noise.rng_kind));
    h.update_u64(sn.noise.seed);
    // Transient initial RNG state (mt_state, init_eta) is excluded from structural
    // network_hash so checkpoints restore cleanly across continuation slices.
    h.update_f64(sn.noise.ntau);
    h.update_u64(static_cast<uint64_t>(sn.noise.nsig_full.size()));
    for (float v : sn.noise.nsig_full) h.update_f32(v);
    h.update_i32(static_cast<int32_t>(sn.noise.mul_equation.kind));
    for (double p : sn.noise.mul_equation.params) h.update_f64(p);
  }
  h.update_u64(static_cast<uint64_t>(net->projections.size()));
  for (const CompiledProjection &p : net->projections) {
    h.update_str(p.name);
    h.update_i32(p.src_subnet);
    h.update_i32(p.tgt_subnet);
    h.update_i32(static_cast<int32_t>(p.src_history_space));
    h.update_i32(static_cast<int32_t>(p.tgt_state_space));
    h.update_i32(static_cast<int32_t>(p.csr_row_space));
    h.update_i32(static_cast<int32_t>(p.csr_col_space));
    h.update_i32(static_cast<int32_t>(p.broadcast_space));
    h.update_i32(static_cast<int32_t>(p.coupling_kind));
    h.update_f32(p.scale);
    h.update_u64(static_cast<uint64_t>(p.n_coupling_params_spec));
    for (float v : p.coupling_params) h.update_f32(v);
    h.update_u64(static_cast<uint64_t>(p.mode_map.size()));
    for (float v : p.mode_map) h.update_f32(v);
    h.update_u64(static_cast<uint64_t>(p.channels.size()));
    for (const CompiledChannel &ch : p.channels) {
      h.update_u64(static_cast<uint64_t>(ch.src_cvars.size()));
      for (int v : ch.src_cvars) h.update_i32(v);
      h.update_i32(ch.tgt_cvar);
      h.update_f32(ch.target_scale);
      h.update_i32(ch.tgt_state_cvar);
    }
    h.update_u64(static_cast<uint64_t>(p.indptr.size()));
    for (int32_t v : p.indptr) h.update_i32(v);
    h.update_u64(static_cast<uint64_t>(p.indices.size()));
    for (int32_t v : p.indices) h.update_i32(v);
    h.update_u64(static_cast<uint64_t>(p.idelays.size()));
    for (int32_t v : p.idelays) h.update_i32(v);
    h.update_u64(static_cast<uint64_t>(p.lengths.size()));
    for (float v : p.lengths) h.update_f32(v);
    h.update_f32(p.cv);
    h.update_f32(p.cv_min);
    h.update_i32(static_cast<int32_t>(p.delay_interp));
    h.update_u64(static_cast<uint64_t>(p.weights.size()));
    for (float v : p.weights) h.update_f32(v);
  }
  net->network_hash = h.digest();

  return net;
}

// Canonical 64-bit FNV-1a experiment hash distinct from structural
// `network_hash`. Captures structural network hash, per-subnet kernel
// fingerprints, model params, derived data, full noise configuration
// (including initial MT19937 state and OU init_eta), and full stimulus payload
// (including discrete_temporal and discrete_step_offset excluded from
// structural network_hash).
inline uint64_t compute_sweep_experiment_hash(const CompiledNetwork &net) {
  detail::Fnv1a64 h;
  h.update_str("tvb::sweep_experiment_hash::v1");
  h.update_u64(net.network_hash);
  h.update_u64(static_cast<uint64_t>(net.subnet_kernel_fingerprints.size()));
  for (uint64_t fp : net.subnet_kernel_fingerprints) {
    h.update_u64(fp);
  }
  h.update_u64(static_cast<uint64_t>(net.subnets.size()));
  for (const CompiledSubnet &sn : net.subnets) {
    h.update_u64(static_cast<uint64_t>(sn.params.size()));
    for (float v : sn.params) h.update_f32(v);
    h.update_u64(static_cast<uint64_t>(sn.derived_data.size()));
    for (float v : sn.derived_data) h.update_f32(v);

    // Full noise payload (including transient initial MT state & OU eta).
    h.update_i32(static_cast<int32_t>(sn.noise.kind));
    h.update_i32(static_cast<int32_t>(sn.noise.rng_kind));
    h.update_u64(sn.noise.seed);
    h.update_f64(sn.noise.ntau);
    h.update_u64(static_cast<uint64_t>(sn.noise.nsig_full.size()));
    for (float v : sn.noise.nsig_full) h.update_f32(v);
    h.update_i32(static_cast<int32_t>(sn.noise.mul_equation.kind));
    for (double p : sn.noise.mul_equation.params) h.update_f64(p);
    h.update_u32(sn.noise.has_mt_state ? 1u : 0u);
    if (sn.noise.has_mt_state) {
      for (uint32_t kw : sn.noise.mt_state.key) h.update_u32(kw);
      h.update_i32(static_cast<int32_t>(sn.noise.mt_state.pos));
      h.update_i32(static_cast<int32_t>(sn.noise.mt_state.has_gauss));
      h.update_f64(sn.noise.mt_state.cached_gauss);
    }
    h.update_u64(static_cast<uint64_t>(sn.noise.init_eta.size()));
    for (double e : sn.noise.init_eta) h.update_f64(e);

    // Full stimulus payload (including discrete_temporal & discrete_step_offset).
    h.update_u64(static_cast<uint64_t>(sn.stimuli.size()));
    for (const CompiledStim &st : sn.stimuli) {
      h.update_i32(static_cast<int32_t>(st.target));
      h.update_u32(st.continuous_time ? 1u : 0u);
      h.update_u32(st.use_analytic_temporal ? 1u : 0u);
      h.update_f64(st.stim_dt);
      h.update_f64(st.stim_t0);
      h.update_u64(st.discrete_step_offset);
      h.update_i32(static_cast<int32_t>(st.temporal_eq.kind));
      for (double p : st.temporal_eq.params) h.update_f64(p);
      h.update_u64(static_cast<uint64_t>(st.target_indices.size()));
      for (int idx : st.target_indices) h.update_i32(idx);
      h.update_u64(static_cast<uint64_t>(st.spatial_weights.size()));
      for (float w : st.spatial_weights) h.update_f32(w);
      h.update_u64(static_cast<uint64_t>(st.discrete_temporal.size()));
      for (float tv : st.discrete_temporal) h.update_f32(tv);
    }
  }
  return h.digest();
}

}  // namespace tvb::ir
