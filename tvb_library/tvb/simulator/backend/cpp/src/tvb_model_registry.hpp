#pragma once
// Pure C++17 model metadata registry for TVB C++ v2 IR.
// Covers the 3 custom hand-written models (ids 10..12) and all compiled-in
// generated models from models_meta_gen.cpp when TVB_HAVE_BUILTIN_GEN is
// defined. Zero Python / nanobind dependencies.

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../tvb_abi.hpp"
#include "tvb_enums.hpp"

#ifndef TVB_GEN_MODEL_META_DEFINED
#define TVB_GEN_MODEL_META_DEFINED
extern "C" {
struct tvb_gen_model_meta {
  int mid;
  const char *name;
  int n_svar;
  int n_cvar;
  int n_parm;
  int n_modes;
  const char *const *parm_names;
  const char *const *svar_names;
  const int *cvar_indices;
  int n_cvar_indices;
  const int *stvar_indices;
  int n_stvar_indices;
  int derived_size;
  int n_lc_channels;
  const char *signature;
  const char *kernel_def_fingerprint;
};
}
#endif

#ifdef TVB_HAVE_BUILTIN_GEN
extern "C" {
int tvb_gen_model_meta_count(void);
const tvb_gen_model_meta *tvb_gen_model_meta_at(int idx);
}
#endif

namespace tvb::ir {

struct ModelInfo {
  int id = -1;
  std::string name;
  int n_svar = 0;
  int n_cvar = 0;
  int n_parm = 0;
  int n_modes = 1;
  int derived_size = 0;
  int n_lc_channels = 0;
  bool is_handwritten = false;
  std::vector<std::string> svar_names;
  std::vector<std::string> parm_names;
  std::string signature;
  std::string kernel_def_fingerprint;
};

class ModelRegistry {
 public:
  static const ModelRegistry &instance() {
    static const ModelRegistry reg;
    return reg;
  }

  const ModelInfo *find_by_name(const std::string &name) const {
    const auto it = by_name_.find(name);
    if (it == by_name_.end()) return nullptr;
    return &entries_[it->second];
  }

  const ModelInfo *find_by_id(int id) const {
    const auto it = by_id_.find(id);
    if (it == by_id_.end()) return nullptr;
    return &entries_[it->second];
  }

  std::vector<ModelInfo> list_models() const {
    std::vector<ModelInfo> out;
    out.reserve(listed_indices_.size());
    for (size_t idx : listed_indices_) {
      out.push_back(entries_[idx]);
    }
    return out;
  }

 private:
  ModelRegistry() {
    auto add_handwritten = [&](int id, const char *name, int n_svar, int n_cvar,
                               int n_lc_channels,
                               std::vector<std::string> svar_names,
                               std::vector<std::string> parm_names) {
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
      info.svar_names = std::move(svar_names);
      info.parm_names = std::move(parm_names);
      info.signature = "handwritten:" + info.name;
      info.kernel_def_fingerprint = info.signature;
      const size_t idx = entries_.size();
      entries_.push_back(std::move(info));
      by_id_[id] = idx;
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

    {
      std::vector<std::string> p1 = zerlaut_base;
      p1.insert(p1.end(), zerlaut_poly.begin(), zerlaut_poly.end());
      add_handwritten(10, "ZerlautAdaptationFirstOrder", 5, 1, 2,
                      {"E", "I", "W_e", "W_i", "ou_drift"}, std::move(p1));
    }
    {
      std::vector<std::string> p2 = zerlaut_base;
      p2.push_back("S_i");
      p2.insert(p2.end(), zerlaut_poly.begin(), zerlaut_poly.end());
      add_handwritten(11, "ZerlautAdaptationSecondOrder", 8, 1, 2,
                      {"E", "I", "C_ee", "C_ei", "C_ii", "W_e", "W_i", "ou_drift"},
                      std::move(p2));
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
      add_handwritten(12, "CerebellarMF", 5, 2, 0,
                      {"GrC", "GoC", "MLI", "PC", "noise"}, std::move(crbl));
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
      by_name_[entries_[idx].name] = idx;
      listed_indices_.push_back(idx);
    }
#endif
  }

  std::vector<ModelInfo> entries_;
  std::vector<size_t> listed_indices_;
  std::unordered_map<int, size_t> by_id_;
  std::unordered_map<std::string, size_t> by_name_;
};

}  // namespace tvb::ir
