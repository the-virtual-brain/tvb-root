#pragma once
/// @file tvb_model_registry.hpp
/// @brief Pure C++17 model metadata registry for TVB C++ v2 IR.
///
/// Covers the 3 custom hand-written models (ids `10..12`), runtime `ExprVm`
/// models (`>= 10000`), and all compiled-in generated models from
/// `models_meta_gen.cpp` when `TVB_HAVE_BUILTIN_GEN` is defined. Zero Python /
/// nanobind dependencies.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../core/tvb_abi.hpp"
#include "../core/tvb_enums.hpp"
#include "expr_vm.hpp"

/// @addtogroup tvb_models
/// @{

#ifndef TVB_GEN_MODEL_META_DEFINED
#define TVB_GEN_MODEL_META_DEFINED
extern "C" {
/// @brief C ABI metadata record emitted for compiled-in generated models.
struct tvb_gen_model_meta {
  /// Numeric model identifier (`>= 100` for generated models).
  int mid;
  /// Null-terminated model class name.
  const char *name;
  /// Number of state variables.
  int n_svar;
  /// Number of coupling variables.
  int n_cvar;
  /// Number of scalar parameters per node.
  int n_parm;
  /// Default number of modes per node.
  int n_modes;
  /// Array of `n_parm` null-terminated parameter names.
  const char *const *parm_names;
  /// Array of `n_svar` null-terminated state variable names.
  const char *const *svar_names;
  /// Pointer to `n_cvar_indices` coupling state indices (`cvar`).
  const int *cvar_indices;
  /// Length of @ref cvar_indices.
  int n_cvar_indices;
  /// Pointer to `n_stvar_indices` monitor state indices (`stvar`).
  const int *stvar_indices;
  /// Length of @ref stvar_indices.
  int n_stvar_indices;
  /// Expected float32 derived-data buffer length (for default mode count).
  int derived_size;
  /// Number of local-coupling input channels.
  int n_lc_channels;
  /// Canonical equation/parameter signature string.
  const char *signature;
  /// Content hash fingerprint of the generated kernel definition.
  const char *kernel_def_fingerprint;
  /// Integer-encoded @ref tvb::ir::DerivedKind value.
  int derived_kind;
  /// Integer-encoded @ref tvb::ir::Codim3ArcKind value.
  int codim3_arc_kind;
  /// Integer-encoded @ref tvb::ir::SubstepPolicy value.
  int substep_policy;
  /// Non-zero if `AccumMode::Auto` enables compensated float32 accumulation.
  int default_compensated_f32;
  /// Non-zero if state dynamics couple across modes (e.g., `ReducedSet*`).
  int uses_mode_coupling;
  /// Default parameter values array (`n_parm` floats) or `nullptr`.
  const float *default_params;
  /// Lower phase-space range per state variable (`n_svar` floats) or `nullptr`.
  const float *sv_range_lo;
  /// Upper phase-space range per state variable (`n_svar` floats) or `nullptr`.
  const float *sv_range_hi;
  /// Hard lower state clamp bound (`n_svar` floats, `NaN` if unbounded) or `nullptr`.
  const float *sv_bound_lo;
  /// Hard upper state clamp bound (`n_svar` floats, `NaN` if unbounded) or `nullptr`.
  const float *sv_bound_hi;
  /// Dynamic state variable mask (`n_svar` bytes) or `nullptr`.
  const uint8_t *state_variable_mask;
  /// Discrete parameter mask (`n_parm` bytes) or `nullptr`.
  const uint8_t *discrete_param_mask;
  /// Number of local-coupling source descriptors.
  int n_lc_sources;
  /// Array of `n_lc_sources` integer-encoded @ref tvb::ir::LocalSourceKind values.
  const int *lc_source_kinds;
  /// Array of `n_lc_sources` primary state variable indices.
  const int *lc_source_svar_a;
  /// Array of `n_lc_sources` secondary state variable indices (`-1` if unused).
  const int *lc_source_svar_b;
};
}
#endif

#ifdef TVB_HAVE_BUILTIN_GEN
extern "C" {
/// @brief Return number of compiled-in generated models in the metadata table.
/// @return Count of built-in generated model metadata entries.
int tvb_gen_model_meta_count(void);
/// @brief Return metadata record at index @p idx.
/// @param idx Zero-based index in `[0, tvb_gen_model_meta_count())`.
/// @return Pointer to static @ref tvb_gen_model_meta entry, or `nullptr` if out of range.
const tvb_gen_model_meta *tvb_gen_model_meta_at(int idx);
}
#endif

namespace tvb::ir {

/// Starting model id reserved for runtime-registered `ExprProgram` models.
inline constexpr int kFirstDynamicCustomModelId = 10000;

/// @brief Descriptor for one local-coupling source term fed into a model.
struct LocalSourceTermMeta {
  /// Quantity sampled (`StateVar`, `StateDiff`, or `LarterBreakspearQV`).
  LocalSourceKind kind = LocalSourceKind::StateVar;
  /// Primary state variable index.
  int svar_a = 0;
  /// Optional secondary state variable index (`-1` if unused).
  int svar_b = -1;
};

/// @brief Complete structural and numerical metadata for a registered neural mass model.
struct ModelInfo {
  /// Numeric model identifier (`10..12` handwritten, `>= 100` built-in generated, `>= 10000` dynamic).
  int id = -1;
  /// Canonical TVB model class name.
  std::string name;
  /// Number of state variables (`n_svar`).
  int n_svar = 0;
  /// Number of coupling variables (`n_cvar`).
  int n_cvar = 0;
  /// Number of scalar parameters per node (`n_parm`).
  int n_parm = 0;
  /// Default number of modes per node (`>= 1`).
  int n_modes = 1;
  /// Expected float32 derived-data buffer length for default modes.
  int derived_size = 0;
  /// Number of local-coupling input channels.
  int n_lc_channels = 0;
  /// `true` for hand-written C++ kernels (e.g., Zerlaut1/2, CerebellarMF).
  bool is_handwritten = false;
  /// Precomputed derived-table layout required by this model.
  DerivedKind derived_kind = DerivedKind::None;
  /// Great-arc parameter preprocessing variant for EpileptorCodim3 models.
  Codim3ArcKind codim3_arc_kind = Codim3ArcKind::None;
  /// Post-step state clamping or ion-conservation policy.
  SubstepPolicy substep_policy = SubstepPolicy::None;
  /// Whether `AccumMode::Auto` enables compensated float32 accumulation.
  bool default_compensated_f32 = false;
  /// `true` when state derivatives couple across modes (e.g., `ReducedSet*`).
  bool uses_mode_coupling = false;
  /// State indices exposed as coupling variables (`cvar`).
  std::vector<int> cvar_indices;
  /// State indices observed by monitors (`stvar`).
  std::vector<int> stvar_indices;
  /// Default parameter values (`n_parm` floats).
  std::vector<float> default_params;
  /// Lower phase-space range per state variable.
  std::vector<float> sv_range_lo;
  /// Upper phase-space range per state variable.
  std::vector<float> sv_range_hi;
  /// Hard lower clamp bound per state variable (`NaN` if unbounded).
  std::vector<float> sv_bound_lo;
  /// Hard upper clamp bound per state variable (`NaN` if unbounded).
  std::vector<float> sv_bound_hi;
  /// Mask (`1`/`0`) identifying dynamic vs. auxiliary state variables.
  std::vector<uint8_t> state_variable_mask;
  /// Mask (`1`/`0`) identifying discrete/non-differentiable parameters.
  std::vector<uint8_t> discrete_param_mask;
  /// Local-coupling source term descriptors mapped to `lc` channels.
  std::vector<LocalSourceTermMeta> local_coupling_sources;
  /// Ordered state variable names.
  std::vector<std::string> svar_names;
  /// Ordered parameter names.
  std::vector<std::string> parm_names;
  /// Canonical model signature string.
  std::string signature;
  /// Deterministic definition fingerprint for conflict/dedup checks.
  std::string kernel_def_fingerprint;
  /// `true` when registered at runtime via `register_custom_expr_model()`.
  bool is_dynamic_expr = false;

  /// @brief Return `true` if parameter slot @p idx is marked discrete (zero AD derivative).
  /// @param idx Zero-based parameter index.
  /// @return `true` if discrete, `false` otherwise or if out of range.
  bool is_discrete_param_idx(int idx) const noexcept {
    if (idx < 0 || static_cast<size_t>(idx) >= discrete_param_mask.size()) {
      return false;
    }
    return discrete_param_mask[static_cast<size_t>(idx)] != 0u;
  }

  /// @brief Return expected float32 `derived_data` buffer length for @p modes modes.
  /// @param modes Number of modes per node.
  /// @return Required float32 element count in `derived_data`.
  size_t expected_derived_size_for_modes(int modes) const noexcept {
    const size_t nm = static_cast<size_t>(modes > 0 ? modes : 1);
    if (derived_kind == DerivedKind::ReducedSetFHN) {
      return 3u * nm * nm + 6u * nm;
    }
    if (derived_kind == DerivedKind::ReducedSetHR) {
      return 3u * nm * nm + 12u * nm;
    }
    return static_cast<size_t>(derived_size > 0 ? derived_size : 0);
  }

  /// @brief Return `true` if mutating @p param_idx requires recomputing `derived_data`.
  /// @param param_idx Zero-based parameter index.
  /// @return `true` if derived tables depend on @p param_idx.
  bool is_derived_recompute_param_idx(int param_idx) const noexcept {
    if (derived_kind == DerivedKind::ReducedSetFHN) {
      return param_idx == 1 || param_idx == 6 || param_idx == 7;
    }
    if (derived_kind == DerivedKind::ReducedSetHR) {
      return (param_idx >= 0 && param_idx <= 6) || param_idx == 10 ||
             param_idx == 11;
    }
    return false;
  }
};

/// @brief Thread-safe singleton registry of built-in and runtime-compiled models.
/// @ingroup tvb_models
/// @note Protected by `std::shared_mutex`; retired `ExprProgram` snapshots stay resolvable
///       via `find_any_by_id()` / `find_expr_program()` while referenced by live networks.
class ModelRegistry {
 public:
  /// @brief Return mutable reference to the global registry singleton.
  static ModelRegistry &mutable_instance() {
    static ModelRegistry reg;
    return reg;
  }

  /// @brief Return read-only reference to the global registry singleton.
  static const ModelRegistry &instance() { return mutable_instance(); }

  /// @brief Look up a model by exact class name, or `nullptr` if not found.
  /// @param name Exact model class name.
  /// @return Pointer to registered @ref ModelInfo or `nullptr`.
  const ModelInfo *find_by_name(const std::string &name) const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    const auto it = by_name_.find(name);
    if (it == by_name_.end()) return nullptr;
    return &entries_[it->second];
  }

  /// @brief Look up any model (including unregistered dynamic models) by numeric id.
  /// @param id Numeric model identifier.
  /// @return Pointer to @ref ModelInfo or `nullptr`.
  const ModelInfo *find_any_by_id(int id) const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    const auto it = all_by_id_.find(id);
    if (it == all_by_id_.end()) return nullptr;
    return &entries_[it->second];
  }

  /// @brief Return `true` if @p param_idx on @p id (active or retired) is discrete.
  /// @param id Numeric model identifier.
  /// @param param_idx Zero-based parameter slot index.
  /// @return `true` if the parameter is marked discrete.
  bool is_discrete_param_id(int id, int param_idx) const noexcept {
    try {
      std::shared_lock<std::shared_mutex> lock(mu_);
      const auto it = all_by_id_.find(id);
      if (it == all_by_id_.end()) return false;
      return entries_[it->second].is_discrete_param_idx(param_idx);
    } catch (...) {
      return false;
    }
  }

  /// @brief Look up a currently active model by numeric identifier, or `nullptr` if not found.
  /// @param id Numeric model identifier.
  /// @return Pointer to @ref ModelInfo or `nullptr`.
  const ModelInfo *find_by_id(int id) const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    const auto it = by_id_.find(id);
    if (it == by_id_.end()) return nullptr;
    return &entries_[it->second];
  }

  /// @brief Return the compiled @ref tvb::models::ExprProgram for @p id, or `nullptr` if unavailable.
  /// @details Resolves active dynamic models and still-live snapshots retained by compiled networks.
  /// @param id Dynamic model identifier (`>= kFirstDynamicCustomModelId`).
  /// @return Shared pointer to the compiled @ref tvb::models::ExprProgram, or `nullptr`.
  std::shared_ptr<const tvb::models::ExprProgram> find_expr_program(
      int id) const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    if (const auto ait = active_expr_by_id_.find(id);
        ait != active_expr_by_id_.end()) {
      return ait->second;
    }
    if (const auto lit = live_expr_by_id_.find(id);
        lit != live_expr_by_id_.end()) {
      return lit->second.lock();
    }
    return nullptr;
  }

  /// @brief Return copies of all currently registered @ref ModelInfo records.
  /// @return Vector of @ref ModelInfo snapshots.
  std::vector<ModelInfo> list_models() const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    std::vector<ModelInfo> out;
    out.reserve(listed_indices_.size());
    for (size_t idx : listed_indices_) {
      out.push_back(entries_[idx]);
    }
    return out;
  }

  /// @brief Compile and register a runtime `ExprProgram` model from @p spec.
  /// @param spec Declarative expression model specification.
  /// @return Assigned model id (`>= kFirstDynamicCustomModelId`), or existing id if identical.
  /// @throws std::invalid_argument If a built-in name or conflicting definition already exists.
  int register_custom_expr_model(const tvb::models::CustomExprModelSpec &spec) {
    std::shared_ptr<const tvb::models::ExprProgram> prog =
        tvb::models::ExprProgram::compile(spec);
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

    std::unique_lock<std::shared_mutex> lock(mu_);
    prune_expired_live_expr_locked();
    if (const auto it = by_name_.find(spec.name); it != by_name_.end()) {
      const ModelInfo &existing = entries_[it->second];
      if (existing.id < kFirstDynamicCustomModelId) {
        throw std::invalid_argument(
            "register_custom_expr_model: cannot override built-in model '" +
            spec.name + "'");
      }
      if (existing.kernel_def_fingerprint == prog->fingerprint()) {
        return existing.id;
      }
      throw std::invalid_argument(
          "register_custom_expr_model: model name '" + spec.name +
          "' is already registered with a different definition");
    }

    const int new_id = next_custom_id_;
    ModelInfo info;
    info.id = new_id;
    info.name = spec.name;
    info.n_svar = prog->n_svar();
    info.n_cvar = prog->n_cvar();
    info.n_parm = prog->n_parm();
    info.n_modes = (spec.n_modes > 0) ? spec.n_modes : 1;
    info.derived_size = 0;
    info.n_lc_channels = prog->n_lc();
    info.is_handwritten = false;
    info.default_compensated_f32 = spec.default_compensated_f32;
    info.cvar_indices = spec.cvar_indices;
    info.stvar_indices =
        spec.stvar_indices.empty() ? spec.cvar_indices : spec.stvar_indices;
    info.default_params =
        !spec.default_params.empty()
            ? spec.default_params
            : std::vector<float>(static_cast<size_t>(std::max(0, info.n_parm)),
                                 0.0f);
    info.sv_range_lo =
        !spec.sv_range_lo.empty()
            ? spec.sv_range_lo
            : std::vector<float>(static_cast<size_t>(std::max(0, info.n_svar)),
                                 -1.0f);
    info.sv_range_hi =
        !spec.sv_range_hi.empty()
            ? spec.sv_range_hi
            : std::vector<float>(static_cast<size_t>(std::max(0, info.n_svar)),
                                 1.0f);
    info.sv_bound_lo =
        !spec.sv_bound_lo.empty()
            ? spec.sv_bound_lo
            : std::vector<float>(static_cast<size_t>(std::max(0, info.n_svar)),
                                 kNaN);
    info.sv_bound_hi =
        !spec.sv_bound_hi.empty()
            ? spec.sv_bound_hi
            : std::vector<float>(static_cast<size_t>(std::max(0, info.n_svar)),
                                 kNaN);
    info.state_variable_mask =
        !spec.state_variable_mask.empty()
            ? spec.state_variable_mask
            : std::vector<uint8_t>(static_cast<size_t>(std::max(0, info.n_svar)),
                                   uint8_t{1});
    info.discrete_param_mask =
        !spec.discrete_param_mask.empty()
            ? spec.discrete_param_mask
            : std::vector<uint8_t>(static_cast<size_t>(std::max(0, info.n_parm)),
                                   uint8_t{0});
    info.local_coupling_sources.reserve(spec.local_coupling_sources.size());
    for (const auto &ls : spec.local_coupling_sources) {
      info.local_coupling_sources.push_back(
          LocalSourceTermMeta{ls.kind, ls.svar_a, ls.svar_b});
    }
    info.svar_names = spec.svar_names;
    info.parm_names = spec.parm_names;
    info.signature = "expr_vm:" + spec.name;
    info.kernel_def_fingerprint = prog->fingerprint();
    info.is_dynamic_expr = true;

    const size_t idx = entries_.size();
    const std::string reg_name = info.name;
    try {
      entries_.push_back(std::move(info));
      by_id_.emplace(new_id, idx);
      all_by_id_.emplace(new_id, idx);
      by_name_.emplace(reg_name, idx);
      listed_indices_.push_back(idx);
      active_expr_by_id_.emplace(new_id, prog);
      live_expr_by_id_.emplace(new_id, std::move(prog));
    } catch (...) {
      live_expr_by_id_.erase(new_id);
      active_expr_by_id_.erase(new_id);
      if (!listed_indices_.empty() && listed_indices_.back() == idx) {
        listed_indices_.pop_back();
      }
      by_name_.erase(reg_name);
      all_by_id_.erase(new_id);
      by_id_.erase(new_id);
      if (entries_.size() > idx) {
        entries_.pop_back();
      }
      throw;
    }
    ++next_custom_id_;
    return new_id;
  }

  /// @brief Unregister a dynamic custom model by id (`>= kFirstDynamicCustomModelId`).
  /// @param model_id Registered dynamic model identifier to remove.
  /// @return `true` if removed, `false` if built-in or not found.
  bool unregister_custom_expr_model(int model_id) {
    if (model_id < kFirstDynamicCustomModelId) {
      return false;
    }
    std::unique_lock<std::shared_mutex> lock(mu_);
    const auto it = by_id_.find(model_id);
    if (it == by_id_.end()) {
      return false;
    }
    const size_t idx = it->second;
    by_name_.erase(entries_[idx].name);
    by_id_.erase(it);
    active_expr_by_id_.erase(model_id);
    prune_expired_live_expr_locked();
    listed_indices_.erase(
        std::remove(listed_indices_.begin(), listed_indices_.end(), idx),
        listed_indices_.end());
    return true;
  }

  /// @brief Remove all runtime-registered dynamic custom models while preserving built-ins.
  void clear_custom_expr_models() {
    std::unique_lock<std::shared_mutex> lock(mu_);
    for (auto it = by_id_.begin(); it != by_id_.end();) {
      if (it->first >= kFirstDynamicCustomModelId) {
        const size_t idx = it->second;
        by_name_.erase(entries_[idx].name);
        it = by_id_.erase(it);
      } else {
        ++it;
      }
    }
    active_expr_by_id_.clear();
    prune_expired_live_expr_locked();
    listed_indices_.erase(
        std::remove_if(listed_indices_.begin(), listed_indices_.end(),
                       [&](size_t idx) {
                         return entries_[idx].id >= kFirstDynamicCustomModelId;
                       }),
        listed_indices_.end());
  }

 private:
  ModelRegistry() {
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    auto add_handwritten = [&](int id, const char *name, int n_svar, int n_cvar,
                               int n_lc_channels,
                               std::vector<std::string> svar_names,
                               std::vector<std::string> parm_names,
                               std::vector<int> cvar_indices,
                               std::vector<float> default_params,
                               std::vector<float> sv_range_lo,
                               std::vector<float> sv_range_hi,
                               std::vector<float> sv_bound_lo,
                               std::vector<float> sv_bound_hi,
                               std::vector<LocalSourceTermMeta> lc_sources,
                               bool default_comp_f32) {
      ModelInfo info;
      info.id = id;
      info.name = name;
      info.n_svar = n_svar;
      info.n_cvar = n_cvar;
      info.n_parm = static_cast<int>(parm_names.size());
      info.n_modes = 1;
      info.derived_size = 0;
      info.n_lc_channels = n_lc_channels;
      info.is_handwritten = true;
      info.default_compensated_f32 = default_comp_f32;
      info.cvar_indices = cvar_indices;
      info.stvar_indices = cvar_indices;
      info.default_params = std::move(default_params);
      info.sv_range_lo = std::move(sv_range_lo);
      info.sv_range_hi = std::move(sv_range_hi);
      info.sv_bound_lo = std::move(sv_bound_lo);
      info.sv_bound_hi = std::move(sv_bound_hi);
      info.state_variable_mask.assign(static_cast<size_t>(n_svar), 1u);
      info.discrete_param_mask.assign(static_cast<size_t>(info.n_parm), 0u);
      for (size_t k = 0; k < parm_names.size(); ++k) {
        if (info.name == "CerebellarMF" &&
            (parm_names[k] == "use_legacy_goc_e_e" ||
             parm_names[k] == "add_noise_mli_pc")) {
          info.discrete_param_mask[k] = 1u;
        }
      }
      info.local_coupling_sources = std::move(lc_sources);
      info.svar_names = std::move(svar_names);
      info.parm_names = std::move(parm_names);
      info.signature = "handwritten:" + info.name;
      info.kernel_def_fingerprint = info.signature;
      const size_t idx = entries_.size();
      entries_.push_back(std::move(info));
      by_id_[id] = idx;
      all_by_id_[id] = idx;
      by_name_[entries_[idx].name] = idx;
      listed_indices_.push_back(idx);
    };

    // Only the 3 custom non-expression models remain hand-written (ids 10..12).
    // Parameter orders match tvb_dfuns.hpp and backend.py::_MODEL_PARM_NAMES.
    const std::vector<std::string> zerlaut_base = {
        "g_L", "E_L_e", "E_L_i", "C_m", "b_e", "a_e", "b_i", "a_i",
        "tau_w_e", "tau_w_i", "E_e", "E_i", "Q_e", "Q_i", "tau_e", "tau_i",
        "N_tot", "p_connect_e", "p_connect_i", "g", "K_ext_e", "K_ext_i",
        "T", "external_input_ex_ex", "external_input_ex_in",
        "external_input_in_ex", "external_input_in_in", "tau_OU",
        "weight_noise",
    };
    std::vector<std::string> zerlaut_poly;
    zerlaut_poly.reserve(20);
    for (int k = 0; k < 10; ++k) zerlaut_poly.push_back("P_e:" + std::to_string(k));
    for (int k = 0; k < 10; ++k) zerlaut_poly.push_back("P_i:" + std::to_string(k));
    const std::vector<float> zerlaut_base_defaults = {
        10.0f, -65.0f, -65.0f, 200.0f, 60.0f, 4.0f, 0.0f, 0.0f, 500.0f, 1.0f,
        0.0f, -80.0f, 1.5f, 5.0f, 5.0f, 5.0f, 10000.0f, 0.05f, 0.05f, 0.2f,
        400.0f, 0.0f, 20.0f, 0.0f, 0.0f, 0.0f, 0.0f, 5.0f, 10.5f};
    const std::vector<float> zerlaut_poly_defaults = {
        -0.04983106f, 0.00506355088f, -0.0234701218f, 0.00229515137f, -0.000410530265f,
        0.0105470513f, -0.0365925282f, 0.00743748751f, 0.00126506472f, -0.0407216129f,
        -0.0514912202f, 0.00400368919f, -0.00835201367f, 0.000241423799f, -0.000507064508f,
        0.00143453941f, -0.0146866895f, 0.00450270629f, 0.00284721904f, -0.0153578046f};

    {
      std::vector<std::string> p1 = zerlaut_base;
      p1.insert(p1.end(), zerlaut_poly.begin(), zerlaut_poly.end());
      std::vector<float> d1 = zerlaut_base_defaults;
      d1.insert(d1.end(), zerlaut_poly_defaults.begin(), zerlaut_poly_defaults.end());
      add_handwritten(
          10, "ZerlautAdaptationFirstOrder", 5, 1, 2,
          {"E", "I", "W_e", "W_i", "ou_drift"}, std::move(p1), {0}, std::move(d1),
          {0.001f, 0.001f, 0.0f, 0.0f, 0.0f},
          {0.25f, 0.25f, 200.0f, 0.0f, 0.0f},
          {0.0f, 0.0f, kNaN, kNaN, kNaN},
          {kNaN, kNaN, kNaN, kNaN, kNaN},
          {{LocalSourceKind::StateVar, 0, -1}, {LocalSourceKind::StateVar, 1, -1}},
          true);
    }
    {
      std::vector<std::string> p2 = zerlaut_base;
      p2.push_back("S_i");
      p2.insert(p2.end(), zerlaut_poly.begin(), zerlaut_poly.end());
      std::vector<float> d2 = zerlaut_base_defaults;
      d2.push_back(1.0f);
      d2.insert(d2.end(), zerlaut_poly_defaults.begin(), zerlaut_poly_defaults.end());
      add_handwritten(
          11, "ZerlautAdaptationSecondOrder", 8, 1, 2,
          {"E", "I", "C_ee", "C_ei", "C_ii", "W_e", "W_i", "ou_drift"},
          std::move(p2), {0}, std::move(d2),
          {0.001f, 0.001f, 0.0f, -0.0005f, 0.0f, 0.0f, 0.0f, 0.0f},
          {0.25f, 0.25f, 0.0005f, 0.0005f, 0.0005f, 200.0f, 0.0f, 0.0f},
          {0.0f, 0.0f, kNaN, kNaN, kNaN, kNaN, kNaN, kNaN},
          {kNaN, kNaN, kNaN, kNaN, kNaN, kNaN, kNaN, kNaN},
          {{LocalSourceKind::StateVar, 0, -1}, {LocalSourceKind::StateVar, 1, -1}},
          true);
    }
    {
      std::vector<std::string> crbl = {
          "g_L_grc", "g_L_goc", "g_L_mli", "g_L_pc",
          "E_L_grc", "E_L_goc", "E_L_mli", "E_L_pc",
          "C_m_grc", "C_m_goc", "C_m_mli", "C_m_pc",
          "E_e", "E_i",
          "Q_mf_grc", "Q_mf_goc", "Q_grc_goc", "Q_grc_mli", "Q_grc_pc",
          "Q_goc_grc", "Q_goc_goc", "Q_mli_mli", "Q_mli_pc",
          "tau_mf_grc", "tau_mf_goc", "tau_grc_goc", "tau_grc_mli", "tau_grc_pc",
          "tau_goc_grc", "tau_goc_goc", "tau_mli_mli", "tau_mli_pc",
          "K_mossy_grc", "K_mossy_goc", "K_grc_goc", "K_grc_mli", "K_grc_pc",
          "K_goc_goc", "K_mli_mli", "K_mli_pc",
          "N_grc", "N_goc", "N_mli", "N_pc", "N_mossy",
          "alpha_grc", "alpha_goc", "alpha_mli", "alpha_pc",
          "T",
          "tau_OU", "weight_noise",
          "external_input_ex_ex", "external_input_ex_in", "external_input_in_ex",
          "frac_mossy", "frac_parallel",
          "mf_to_grc", "mf_to_goc",
          "pf_to_goc", "pf_to_mli", "pf_to_pc",
      };
      for (int k = 0; k < 5; ++k) crbl.push_back("P_grc:" + std::to_string(k));
      for (int k = 0; k < 5; ++k) crbl.push_back("P_goc:" + std::to_string(k));
      for (int k = 0; k < 5; ++k) crbl.push_back("P_mli:" + std::to_string(k));
      for (int k = 0; k < 5; ++k) crbl.push_back("P_pc:" + std::to_string(k));
      crbl.push_back("use_legacy_goc_e_e");
      crbl.push_back("add_noise_mli_pc");
      std::vector<float> crbl_defaults = {
          0.29f, 3.3f, 1.6f, 7.1f, -62.0f, -62.0f, -68.0f, -59.0f, 7.0f, 145.0f,
          14.6f, 334.0f, 0.0f, -80.0f, 0.23f, 0.24f, 0.437f, 0.154f, 1.126f, 0.336f,
          1.12f, 0.532f, 1.244f, 1.9f, 5.0f, 1.25f, 0.64f, 1.1f, 4.5f, 5.0f,
          2.0f, 2.8f, 4.0f, 35.0f, 501.98f, 243.96f, 374.5f, 16.2f, 14.2f, 10.28f,
          28615.0f, 70.0f, 446.0f, 99.0f, 2336.0f, 2.0f, 1.3f, 5.0f, 5.0f, 3.5f,
          3.5f, 0.004f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f,
          1.0f, 1.0f, -0.426f, 0.007f, 0.023f, 0.482f, 0.216f, -0.144f, 0.003f, 0.011f,
          0.031f, 0.011f, -0.128f, -0.001f, 0.012f, -0.093f, -0.063f, -0.08f, 0.009f, 0.004f,
          0.006f, 0.014f, 1.0f, 0.0f};
      add_handwritten(
          12, "CerebellarMF", 5, 2, 0,
          {"GrC", "GoC", "MLI", "PC", "noise"}, std::move(crbl), {0, 1},
          std::move(crbl_defaults),
          {500.0f, 5000.0f, 15000.0f, 38000.0f, 0.0f},
          {500.0f, 5000.0f, 15000.0f, 38000.0f, 0.0f},
          {0.0f, 0.0f, 0.0f, 0.0f, kNaN},
          {kNaN, kNaN, kNaN, kNaN, kNaN},
          {}, true);
    }

#ifdef TVB_HAVE_BUILTIN_GEN
    const int n_builtin = ::tvb_gen_model_meta_count();
    for (int i = 0; i < n_builtin; ++i) {
      const tvb_gen_model_meta *e = ::tvb_gen_model_meta_at(i);
      if (e == nullptr || e->name == nullptr) continue;
      ModelInfo info;
      info.id = e->mid;
      info.name = e->name;
      info.n_svar = e->n_svar;
      info.n_cvar = std::max(1, std::max(e->n_cvar, e->n_cvar_indices));
      info.n_parm = e->n_parm;
      info.n_modes = (e->n_modes > 0) ? e->n_modes : 1;
      info.derived_size = e->derived_size;
      info.n_lc_channels = e->n_lc_channels;
      info.is_handwritten = false;
      info.derived_kind = static_cast<DerivedKind>(e->derived_kind);
      info.codim3_arc_kind = static_cast<Codim3ArcKind>(e->codim3_arc_kind);
      info.substep_policy = static_cast<SubstepPolicy>(e->substep_policy);
      info.default_compensated_f32 = (e->default_compensated_f32 != 0);
      info.uses_mode_coupling = (e->uses_mode_coupling != 0);
      if (e->cvar_indices != nullptr && e->n_cvar_indices > 0) {
        info.cvar_indices.assign(e->cvar_indices,
                                 e->cvar_indices + e->n_cvar_indices);
      }
      if (e->stvar_indices != nullptr && e->n_stvar_indices > 0) {
        info.stvar_indices.assign(e->stvar_indices,
                                  e->stvar_indices + e->n_stvar_indices);
      }
      if (e->default_params != nullptr && e->n_parm > 0) {
        info.default_params.assign(e->default_params,
                                   e->default_params + e->n_parm);
      } else {
        info.default_params.assign(static_cast<size_t>(std::max(0, e->n_parm)), 0.0f);
      }
      if (e->sv_range_lo != nullptr && e->n_svar > 0) {
        info.sv_range_lo.assign(e->sv_range_lo, e->sv_range_lo + e->n_svar);
      } else {
        info.sv_range_lo.assign(static_cast<size_t>(std::max(0, e->n_svar)), -1.0f);
      }
      if (e->sv_range_hi != nullptr && e->n_svar > 0) {
        info.sv_range_hi.assign(e->sv_range_hi, e->sv_range_hi + e->n_svar);
      } else {
        info.sv_range_hi.assign(static_cast<size_t>(std::max(0, e->n_svar)), 1.0f);
      }
      if (e->sv_bound_lo != nullptr && e->n_svar > 0) {
        info.sv_bound_lo.assign(e->sv_bound_lo, e->sv_bound_lo + e->n_svar);
      } else {
        info.sv_bound_lo.assign(static_cast<size_t>(std::max(0, e->n_svar)), kNaN);
      }
      if (e->sv_bound_hi != nullptr && e->n_svar > 0) {
        info.sv_bound_hi.assign(e->sv_bound_hi, e->sv_bound_hi + e->n_svar);
      } else {
        info.sv_bound_hi.assign(static_cast<size_t>(std::max(0, e->n_svar)), kNaN);
      }
      if (e->state_variable_mask != nullptr && e->n_svar > 0) {
        info.state_variable_mask.assign(
            e->state_variable_mask, e->state_variable_mask + e->n_svar);
      } else {
        info.state_variable_mask.assign(
            static_cast<size_t>(std::max(0, e->n_svar)), 1u);
      }
      if (e->discrete_param_mask != nullptr && e->n_parm > 0) {
        info.discrete_param_mask.assign(
            e->discrete_param_mask, e->discrete_param_mask + e->n_parm);
      } else {
        info.discrete_param_mask.assign(
            static_cast<size_t>(std::max(0, e->n_parm)), 0u);
      }
      if (e->n_lc_sources > 0 && e->lc_source_kinds != nullptr &&
          e->lc_source_svar_a != nullptr && e->lc_source_svar_b != nullptr) {
        info.local_coupling_sources.reserve(static_cast<size_t>(e->n_lc_sources));
        for (int k = 0; k < e->n_lc_sources; ++k) {
          info.local_coupling_sources.push_back(LocalSourceTermMeta{
              static_cast<LocalSourceKind>(e->lc_source_kinds[k]),
              e->lc_source_svar_a[k],
              e->lc_source_svar_b[k],
          });
        }
      }
      info.svar_names.reserve(static_cast<size_t>(e->n_svar > 0 ? e->n_svar : 0));
      if (e->svar_names != nullptr) {
        for (int k = 0; k < e->n_svar; ++k) {
          info.svar_names.emplace_back(e->svar_names[k] ? e->svar_names[k] : "");
        }
      }
      info.parm_names.reserve(static_cast<size_t>(e->n_parm > 0 ? e->n_parm : 0));
      if (e->parm_names != nullptr) {
        for (int k = 0; k < e->n_parm; ++k) {
          info.parm_names.emplace_back(e->parm_names[k] ? e->parm_names[k] : "");
        }
      }
      info.signature = e->signature ? e->signature : "";
      info.kernel_def_fingerprint =
          e->kernel_def_fingerprint ? e->kernel_def_fingerprint : "";
      const bool name_exists = (by_name_.find(info.name) != by_name_.end());
      const bool id_exists = (by_id_.find(info.id) != by_id_.end());
      if (id_exists) {
        throw std::logic_error(
            "ModelRegistry: duplicate model id " + std::to_string(info.id) +
            " for '" + info.name + "'");
      }
      if (name_exists) {
        throw std::logic_error(
            "ModelRegistry: duplicate model name '" + info.name + "' (id " +
            std::to_string(info.id) + ")");
      }
      const size_t idx = entries_.size();
      entries_.push_back(std::move(info));
      by_id_[entries_[idx].id] = idx;
      all_by_id_[entries_[idx].id] = idx;
      by_name_[entries_[idx].name] = idx;
      listed_indices_.push_back(idx);
    }
#endif
  }

  void prune_expired_live_expr_locked() {
    for (auto it = live_expr_by_id_.begin(); it != live_expr_by_id_.end();) {
      if (it->second.expired()) {
        if (by_id_.find(it->first) == by_id_.end()) {
          all_by_id_.erase(it->first);
        }
        it = live_expr_by_id_.erase(it);
      } else {
        ++it;
      }
    }
  }

  mutable std::shared_mutex mu_;
  std::deque<ModelInfo> entries_;
  std::vector<size_t> listed_indices_;
  std::unordered_map<int, size_t> by_id_;
  std::unordered_map<int, size_t> all_by_id_;
  std::unordered_map<std::string, size_t> by_name_;
  std::unordered_map<int, std::shared_ptr<const tvb::models::ExprProgram>>
      active_expr_by_id_;
  std::unordered_map<int, std::weak_ptr<const tvb::models::ExprProgram>>
      live_expr_by_id_;
  int next_custom_id_ = kFirstDynamicCustomModelId;
};

}  // namespace tvb::ir

/// @}
