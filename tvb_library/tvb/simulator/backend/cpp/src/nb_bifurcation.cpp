// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under
// the terms of the GNU General Public License as published by the Free Software
// Foundation, either version 3 of the License, or (at your option) any later
// version.
// This program is distributed in the hope that it will be useful, but WITHOUT
// ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
// FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
// details.
// You should have received a copy of the GNU General Public License along with
// this program.  If not, see <http://www.gnu.org/licenses/>.
//
// Nanobind bindings for `_cpp.bifurcation`: single-node RHS & Dual<double>
// Jacobians, multi-start damped Newton equilibrium finder, thread-safe real
// eigensolver, and hardened AUTO2000 continuation (`continue_node` with GIL
// release and `continue_custom` for arbitrary Python vector fields).

#include "nb_bifurcation.hpp"

#include "nb_binding_common.hpp"
#include "tvb_bifurcation.hpp"
#include "tvb/bifurcation/prc_engine.hpp"
#include "tvb/bifurcation/phase_plane_engine.hpp"

namespace tvb::ir {

namespace {

namespace nb = nanobind;

template <typename T>
nb::ndarray<nb::numpy, T> make_array(const std::vector<size_t> &shape) {
  return ::tvb::make_owned_array<T>(shape);
}

nb::ndarray<nb::numpy, double> vec_to_f64_array(const std::vector<double> &v) {
  auto arr = make_array<double>({v.size()});
  if (!v.empty()) {
    std::memcpy(arr.data(), v.data(), v.size() * sizeof(double));
  }
  return arr;
}

nb::ndarray<nb::numpy, double> mat_to_f64_array(const std::vector<double> &v,
                                                size_t rows, size_t cols) {
  auto arr = make_array<double>({rows, cols});
  if (!v.empty() && v.size() == rows * cols) {
    std::memcpy(arr.data(), v.data(), v.size() * sizeof(double));
  }
  return arr;
}

std::vector<double> to_f64_vec(nb::handle h) {
  std::vector<double> out;
  if (h.is_none()) return out;
  {
    nb::ndarray<nb::numpy, const double, nb::c_contig> arr;
    if (nb::try_cast(h, arr)) {
      out.assign(arr.data(), arr.data() + arr.size());
      return out;
    }
  }
  auto np = nb::module_::import_("numpy");
  nb::object arr_obj =
      np.attr("ascontiguousarray")(h, nb::arg("dtype") = "float64");
  nb::ndarray<nb::numpy, const double, nb::c_contig> arr;
  if (!nb::try_cast(arr_obj, arr)) {
    throw std::invalid_argument("expected float64-compatible array or sequence");
  }
  out.assign(arr.data(), arr.data() + arr.size());
  return out;
}

std::vector<int> to_i32_vec(nb::handle h) {
  std::vector<int> out;
  if (h.is_none()) return out;
  if (nb::try_cast(h, out)) return out;
  auto np = nb::module_::import_("numpy");
  nb::object arr_obj =
      np.attr("ascontiguousarray")(h, nb::arg("dtype") = "int32");
  nb::ndarray<nb::numpy, const int32_t, nb::c_contig> arr;
  if (!nb::try_cast(arr_obj, arr)) {
    throw std::invalid_argument("expected int32-compatible array or sequence");
  }
  out.resize(arr.size());
  for (size_t i = 0; i < arr.size(); ++i) out[i] = static_cast<int>(arr.data()[i]);
  return out;
}

const ModelInfo &resolve_model_info(nb::handle name_or_id) {
  if (nb::isinstance<nb::str>(name_or_id)) {
    const std::string name = nb::cast<std::string>(name_or_id);
    const ModelInfo *mi = ModelRegistry::instance().find_by_name(name);
    if (mi == nullptr) {
      throw std::invalid_argument("unknown model name '" + name + "'");
    }
    return *mi;
  }
  int mid = -1;
  if (nb::try_cast(name_or_id, mid)) {
    const ModelInfo *mi = ModelRegistry::instance().find_by_id(mid);
    if (mi == nullptr) {
      throw std::invalid_argument("unknown model_id " + std::to_string(mid));
    }
    return *mi;
  }
  throw std::invalid_argument("model_id must be an int or str");
}

nb::dict model_info_to_dict(const ModelInfo &mi) {
  nb::dict d;
  d["id"] = mi.id;
  d["name"] = mi.name;
  d["n_svar"] = mi.n_svar;
  d["n_parm"] = mi.n_parm;
  d["n_modes"] = mi.n_modes;
  d["n_cvar"] = mi.n_cvar;
  d["n_lc_channels"] = mi.n_lc_channels;
  d["derived_size"] = mi.derived_size;
  d["is_handwritten"] = mi.is_handwritten;
  d["svar_names"] = mi.svar_names;
  d["parm_names"] = mi.parm_names;
  return d;
}

std::vector<float> to_f32_vec(nb::handle h) {
  std::vector<float> out;
  if (h.is_none()) return out;
  {
    nb::ndarray<nb::numpy, const float, nb::c_contig> arr;
    if (nb::try_cast(h, arr)) {
      out.assign(arr.data(), arr.data() + arr.size());
      return out;
    }
  }
  const std::vector<double> dv = to_f64_vec(h);
  out.resize(dv.size());
  for (size_t i = 0; i < dv.size(); ++i) out[i] = static_cast<float>(dv[i]);
  return out;
}

bool is_neural_ode_model_arg(nb::handle name_or_id) {
  if (nb::isinstance<nb::str>(name_or_id)) {
    return nb::cast<std::string>(name_or_id) == "NeuralODE";
  }
  int mid = -1;
  if (nb::try_cast(name_or_id, mid)) {
    return mid == ::tvb::MOD_NEURAL_ODE;
  }
  return false;
}

ad::NodeEvalContext build_neural_ode_ctx(nb::handle neural_ode_h) {
  if (neural_ode_h.is_none() || !nb::isinstance<nb::dict>(neural_ode_h)) {
    throw std::invalid_argument(
        "MOD_NEURAL_ODE / 'NeuralODE' requires a neural_ode dict");
  }
  nb::dict d = nb::borrow<nb::dict>(neural_ode_h);
  auto req_int = [&](const char *k) -> int {
    if (!d.contains(k) || d[k].is_none()) {
      throw std::invalid_argument(std::string("neural_ode missing required key '") +
                                  k + "'");
    }
    return nb::cast<int>(d[k]);
  };
  auto opt_int = [&](const char *k, int defv) -> int {
    if (d.contains(k) && !d[k].is_none()) return nb::cast<int>(d[k]);
    return defv;
  };

  const int n_svar = req_int("n_svar");
  const int n_cvar = opt_int("n_cvar", 0);
  int n_lc = opt_int("n_lc", -1);
  if (n_lc < 0) n_lc = opt_int("n_lc_channels", 0);
  const int n_parm = opt_int("n_parm", 0);
  const int n_modes = opt_int("n_modes", 1);

  if (!d.contains("hidden_dims") || d["hidden_dims"].is_none()) {
    throw std::invalid_argument("neural_ode missing required key 'hidden_dims'");
  }
  const std::vector<int> hidden_dims = to_i32_vec(d["hidden_dims"]);

  int activation = TVB_NODE_ACT_SILU;
  if (d.contains("activation") && !d["activation"].is_none()) {
    nb::handle act_h = d["activation"];
    if (nb::isinstance<nb::str>(act_h)) {
      activation = ad::NodeNeuralOdeData::parse_activation_name(
          nb::cast<std::string>(act_h));
    } else {
      activation = nb::cast<int>(act_h);
    }
  }
  float leaky_slope = 0.01f;
  if (d.contains("leaky_slope") && !d["leaky_slope"].is_none()) {
    leaky_slope = static_cast<float>(nb::cast<double>(d["leaky_slope"]));
  }
  if (!d.contains("weights") || d["weights"].is_none()) {
    throw std::invalid_argument("neural_ode missing required key 'weights'");
  }
  const std::vector<double> weights = to_f64_vec(d["weights"]);

  std::vector<std::string> parm_names;
  if (d.contains("parm_names") && !d["parm_names"].is_none()) {
    nb::sequence seq = nb::cast<nb::sequence>(d["parm_names"]);
    parm_names.reserve(nb::len(seq));
    for (nb::handle item : seq) parm_names.push_back(nb::cast<std::string>(item));
  }

  std::vector<float> in_mean, in_inv_std, out_scale, out_bias;
  if (d.contains("in_mean") && !d["in_mean"].is_none()) {
    in_mean = to_f32_vec(d["in_mean"]);
  }
  if (d.contains("in_inv_std") && !d["in_inv_std"].is_none()) {
    in_inv_std = to_f32_vec(d["in_inv_std"]);
  }
  if (d.contains("out_scale") && !d["out_scale"].is_none()) {
    out_scale = to_f32_vec(d["out_scale"]);
  }
  if (d.contains("out_bias") && !d["out_bias"].is_none()) {
    out_bias = to_f32_vec(d["out_bias"]);
  }

  ad::NodeNeuralOdeData data = ad::NodeNeuralOdeData::build(
      n_svar, n_cvar, n_lc, n_parm, hidden_dims, activation, leaky_slope,
      weights, parm_names, in_mean, in_inv_std, out_scale, out_bias);
  return ad::NodeEvalContext::from_neural_ode(data, n_modes);
}

ad::NodeEvalContext build_node_ctx(nb::handle model_id_or_name,
                                   nb::handle params_h,
                                   nb::handle coupling_h,
                                   nb::handle local_coupling_h, int nu, int nv,
                                   nb::handle neural_ode_h = nb::none()) {
  const bool is_node = is_neural_ode_model_arg(model_id_or_name);
  ad::NodeEvalContext ctx;
  const std::vector<std::string> *parm_names_ptr = nullptr;
  std::string model_label;

  if (is_node) {
    ctx = build_neural_ode_ctx(neural_ode_h);
    parm_names_ptr = &ctx.neural_ode.parm_names;
    model_label = "NeuralODE";
  } else {
    if (!neural_ode_h.is_none()) {
      throw std::invalid_argument(
          "neural_ode payload may only be passed with model_id='NeuralODE' or 13");
    }
    const ModelInfo &mi = resolve_model_info(model_id_or_name);
    ctx = ad::NodeEvalContext::from_model_info(mi);
    parm_names_ptr = &mi.parm_names;
    model_label = mi.name;
  }
  ctx.nu = nu;
  ctx.nv = nv;

  if (!params_h.is_none()) {
    if (nb::isinstance<nb::dict>(params_h)) {
      nb::dict pdict = nb::borrow<nb::dict>(params_h);
      if (parm_names_ptr != nullptr) {
        for (size_t k = 0; k < parm_names_ptr->size(); ++k) {
          nb::str key((*parm_names_ptr)[k].c_str());
          if (pdict.contains(key)) {
            ctx.base_params[k] = nb::cast<double>(pdict[key]);
          }
        }
      }
    } else {
      std::vector<double> p = to_f64_vec(params_h);
      if (static_cast<int>(p.size()) < ctx.n_parm) {
        throw std::invalid_argument(
            "params length (" + std::to_string(p.size()) + ") < n_parm (" +
            std::to_string(ctx.n_parm) + ") for model '" + model_label + "'");
      }
      ctx.base_params = std::move(p);
      if (ctx.effective_codim3_arc_kind() == tvb::ir::Codim3ArcKind::Codim3_6 &&
          ctx.base_params.size() >= static_cast<size_t>(ctx.n_parm + 6)) {
        ctx.has_codim3_arc = true;
        ctx.codim3_arc_in_params = true;
      } else if (ctx.effective_codim3_arc_kind() ==
                     tvb::ir::Codim3ArcKind::Codim3SlowMod_12 &&
                 ctx.base_params.size() >= static_cast<size_t>(ctx.n_parm + 12)) {
        ctx.has_codim3_slowmod_arcs = true;
        ctx.codim3_arc_in_params = true;
      }
    }
  }

  if (!coupling_h.is_none()) {
    std::vector<double> c = to_f64_vec(coupling_h);
    const size_t expected =
        is_node ? (static_cast<size_t>(std::max(0, ctx.n_cvar)) *
                   static_cast<size_t>(ctx.n_modes))
                : (static_cast<size_t>(std::max(1, ctx.n_cvar)) *
                   static_cast<size_t>(ctx.n_modes));
    if (c.size() != expected) {
      throw std::invalid_argument(
          "coupling length (" + std::to_string(c.size()) + ") != expected (" +
          std::to_string(expected) + ")");
    }
    ctx.coupling = std::move(c);
  }

  if (!local_coupling_h.is_none()) {
    std::vector<double> lc = to_f64_vec(local_coupling_h);
    const size_t expected = static_cast<size_t>(std::max(0, ctx.n_lc_channels)) *
                            static_cast<size_t>(ctx.n_modes);
    if (expected > 0u && lc.size() != expected) {
      throw std::invalid_argument(
          "local_coupling length (" + std::to_string(lc.size()) +
          ") != expected (" + std::to_string(expected) + ")");
    }
    ctx.local_coupling = std::move(lc);
  }

  return ctx;
}

std::vector<int> parse_active_param_indices(
    nb::handle h, const std::vector<std::string> *parm_names,
    const std::string &model_label = "") {
  std::vector<int> out;
  if (h.is_none()) return out;
  auto resolve_name = [&](const std::string &pname) -> int {
    if (parm_names == nullptr) {
      throw std::invalid_argument(
          "string parameter names require a known model");
    }
    const auto it = std::find(parm_names->begin(), parm_names->end(), pname);
    if (it == parm_names->end()) {
      throw std::invalid_argument("unknown parameter '" + pname +
                                  "' for model '" + model_label + "'");
    }
    return static_cast<int>(it - parm_names->begin());
  };
  if (nb::isinstance<nb::str>(h)) {
    out.push_back(resolve_name(nb::cast<std::string>(h)));
    return out;
  }
  if (nb::isinstance<nb::sequence>(h) && !nb::isinstance<nb::bytes>(h)) {
    nb::sequence seq = nb::borrow<nb::sequence>(h);
    out.reserve(nb::len(seq));
    for (nb::handle item : seq) {
      if (nb::isinstance<nb::str>(item)) {
        out.push_back(resolve_name(nb::cast<std::string>(item)));
      } else {
        out.push_back(nb::cast<int>(item));
      }
    }
    return out;
  }
  return to_i32_vec(h);
}

bifurcation::SpecialPointData parse_special_point(nb::dict d) {
  bifurcation::SpecialPointData sp;
  if (d.contains("lab") && !d["lab"].is_none()) sp.lab = nb::cast<int>(d["lab"]);
  if (d.contains("itp") && !d["itp"].is_none()) sp.itp = nb::cast<int>(d["itp"]);
  if (d.contains("ty") && !d["ty"].is_none()) sp.ty = nb::cast<std::string>(d["ty"]);
  if (d.contains("par1") && !d["par1"].is_none()) sp.par1 = nb::cast<double>(d["par1"]);
  if (d.contains("par2") && !d["par2"].is_none()) sp.par2 = nb::cast<double>(d["par2"]);
  if (d.contains("period") && !d["period"].is_none()) sp.period = nb::cast<double>(d["period"]);
  if (d.contains("u") && !d["u"].is_none()) sp.u = to_f64_vec(d["u"]);
  if (d.contains("u1_based") && !d["u1_based"].is_none()) {
    sp.u1_based = to_f64_vec(d["u1_based"]);
  } else if (d.contains("u1Based") && !d["u1Based"].is_none()) {
    sp.u1_based = to_f64_vec(d["u1Based"]);
  }
  if (d.contains("par") && !d["par"].is_none()) sp.par = to_f64_vec(d["par"]);
  if (d.contains("has_mesh") && !d["has_mesh"].is_none()) {
    sp.has_mesh = nb::cast<bool>(d["has_mesh"]);
  }
  if (d.contains("nar") && !d["nar"].is_none()) sp.nar = nb::cast<int>(d["nar"]);
  if (d.contains("ntst") && !d["ntst"].is_none()) sp.ntst = nb::cast<int>(d["ntst"]);
  if (d.contains("ncol") && !d["ncol"].is_none()) sp.ncol = nb::cast<int>(d["ncol"]);
  if (d.contains("ntpl") && !d["ntpl"].is_none()) sp.ntpl = nb::cast<int>(d["ntpl"]);
  if (d.contains("nfpr") && !d["nfpr"].is_none()) sp.nfpr = nb::cast<int>(d["nfpr"]);
  if (d.contains("icp") && !d["icp"].is_none()) sp.icp = to_i32_vec(d["icp"]);
  if (d.contains("rldot") && !d["rldot"].is_none()) sp.rldot = to_f64_vec(d["rldot"]);
  if (d.contains("t") && !d["t"].is_none()) sp.t = to_f64_vec(d["t"]);
  if (d.contains("ups") && !d["ups"].is_none()) {
    sp.ups = to_f64_vec(d["ups"]);
    if (!sp.ups.empty()) sp.has_mesh = true;
  }
  if (d.contains("udotps") && !d["udotps"].is_none()) {
    sp.udotps = to_f64_vec(d["udotps"]);
  }
  return sp;
}

bifurcation::ContinuationConfig parse_config(
    nb::dict cfg_dict, const std::vector<std::string> *parm_names,
    bool default_analytic_jac, const std::string &model_label = "") {
  bifurcation::ContinuationConfig cfg;
  cfg.use_analytic_jac = default_analytic_jac;

  auto get_int = [&](const char *k, int &dst) {
    if (cfg_dict.contains(k) && !cfg_dict[k].is_none()) {
      dst = nb::cast<int>(cfg_dict[k]);
    }
  };
  auto get_double = [&](const char *k, double &dst) {
    if (cfg_dict.contains(k) && !cfg_dict[k].is_none()) {
      dst = nb::cast<double>(cfg_dict[k]);
    }
  };
  auto get_bool = [&](const char *k, bool &dst) {
    if (cfg_dict.contains(k) && !cfg_dict[k].is_none()) {
      dst = nb::cast<bool>(cfg_dict[k]);
    }
  };

  get_int("ips", cfg.ips);
  get_int("irs", cfg.irs);
  get_int("ilp", cfg.ilp);
  get_int("isw", cfg.isw);
  get_int("isp", cfg.isp);
  get_int("nmx", cfg.nmx);
  get_int("npr", cfg.npr);
  get_int("ntst", cfg.ntst);
  get_int("ncol", cfg.ncol);
  get_int("iad", cfg.iad);
  get_int("iads", cfg.iads);
  get_int("itmx", cfg.itmx);
  get_int("itnw", cfg.itnw);
  get_int("nwtn", cfg.nwtn);

  get_double("ds", cfg.ds);
  get_double("dsmin", cfg.dsmin);
  get_double("dsmax", cfg.dsmax);
  get_double("rl0", cfg.rl0);
  get_double("rl1", cfg.rl1);
  get_double("a0", cfg.a0);
  get_double("a1", cfg.a1);
  get_double("epsl", cfg.epsl);
  get_double("epsu", cfg.epsu);
  get_double("epss", cfg.epss);

  if (cfg_dict.contains("jac") && !cfg_dict["jac"].is_none()) {
    cfg.use_analytic_jac = (nb::cast<int>(cfg_dict["jac"]) != 0);
  }
  get_bool("use_analytic_jac", cfg.use_analytic_jac);
  get_bool("detect_codim2", cfg.detect_codim2);

  if (cfg_dict.contains("icp") && !cfg_dict["icp"].is_none()) {
    cfg.icp = to_i32_vec(cfg_dict["icp"]);
  }
  if (cfg_dict.contains("iuz") && !cfg_dict["iuz"].is_none()) {
    cfg.iuz = to_i32_vec(cfg_dict["iuz"]);
  }
  if (cfg_dict.contains("vuz") && !cfg_dict["vuz"].is_none()) {
    cfg.vuz = to_f64_vec(cfg_dict["vuz"]);
  }
  if (cfg_dict.contains("active_param_indices") &&
      !cfg_dict["active_param_indices"].is_none()) {
    cfg.active_param_indices = parse_active_param_indices(
        cfg_dict["active_param_indices"], parm_names, model_label);
  }
  if (cfg_dict.contains("u0") && !cfg_dict["u0"].is_none()) {
    cfg.u0 = to_f64_vec(cfg_dict["u0"]);
  }
  if (cfg_dict.contains("par0") && !cfg_dict["par0"].is_none()) {
    cfg.par0 = to_f64_vec(cfg_dict["par0"]);
  }
  if (cfg_dict.contains("restart_sp") && !cfg_dict["restart_sp"].is_none()) {
    cfg.has_restart_sp = true;
    cfg.restart_sp =
        parse_special_point(nb::cast<nb::dict>(cfg_dict["restart_sp"]));
  }
  return cfg;
}

nb::dict special_point_to_dict(const bifurcation::SpecialPointData &sp) {
  nb::dict d;
  d["lab"] = sp.lab;
  d["itp"] = sp.itp;
  d["ty"] = sp.ty;
  d["par1"] = sp.par1;
  d["par2"] = sp.par2;
  d["period"] = sp.period;
  d["u"] = vec_to_f64_array(sp.u);
  d["u1_based"] = vec_to_f64_array(sp.u1_based);
  d["par"] = vec_to_f64_array(sp.par);
  d["has_mesh"] = sp.has_mesh;
  d["nar"] = sp.nar;
  d["ntst"] = sp.ntst;
  d["ncol"] = sp.ncol;
  d["ntpl"] = sp.ntpl;
  d["nfpr"] = sp.nfpr;
  if (sp.has_mesh && sp.ntpl > 0 && sp.nar > 1) {
    const size_t ntpl_s = static_cast<size_t>(sp.ntpl);
    const size_t sp_ndim_s = static_cast<size_t>(sp.nar - 1);
    d["icp"] = sp.icp;
    d["rldot"] = vec_to_f64_array(sp.rldot);
    d["t"] = vec_to_f64_array(sp.t);
    d["ups"] = mat_to_f64_array(sp.ups, ntpl_s, sp_ndim_s);
    d["udotps"] = mat_to_f64_array(sp.udotps, ntpl_s, sp_ndim_s);
  }
  return d;
}

nb::dict continuation_result_to_dict(
    const bifurcation::ContinuationResult &res) {
  if (res.captured_exc) {
    std::rethrow_exception(res.captured_exc);
  }
  if (!res.error.empty()) {
    throw std::runtime_error(res.error);
  }
  nb::dict out;
  out["ips"] = res.ips;
  out["isw"] = res.isw;
  out["is_2d"] = res.is_2d;

  nb::list pts;
  const bool is_lc = (res.ips != 1 && res.ips != 0);
  for (const auto &p : res.points) {
    nb::dict pd;
    pd["par1"] = p.par1;
    pd["par2"] = p.par2;
    pd["period"] = p.period;
    auto u_arr = vec_to_f64_array(p.u);
    pd["u"] = u_arr;
    if (is_lc) {
      pd["u_max"] = vec_to_f64_array(p.u);
      pd["u_min"] = vec_to_f64_array(p.u_min);
    } else {
      pd["u_min"] = nb::none();
    }
    pd["eig_real"] = vec_to_f64_array(p.eig_real);
    pd["eig_imag"] = vec_to_f64_array(p.eig_imag);
    if (p.has_stability) {
      pd["stable"] = p.stable;
    } else {
      pd["stable"] = nb::none();
    }
    pd["n_unstable"] = p.n_unstable;
    pts.append(std::move(pd));
  }
  out["points"] = std::move(pts);

  nb::list sps;
  for (const auto &sp : res.special_points) {
    sps.append(special_point_to_dict(sp));
  }
  out["special_points"] = std::move(sps);
  out["error"] = res.error;
  return out;
}

}  // namespace

void bind_bifurcation_module(nanobind::module_ &parent) {
  auto m = parent.def_submodule(
      "bifurcation",
      "TVB C++17 single-node bifurcation & AUTO2000 continuation engine");

  m.def(
      "model_info",
      [](nb::handle name_or_id) {
        const ModelInfo &mi = resolve_model_info(name_or_id);
        return model_info_to_dict(mi);
      },
      nb::arg("name_or_id"),
      "Return model metadata dict from ModelRegistry by name or integer id.");

  m.def(
      "list_models",
      []() {
        nb::list out;
        for (const ModelInfo &mi : ModelRegistry::instance().list_models()) {
          out.append(model_info_to_dict(mi));
        }
        return out;
      },
      "Return list of model metadata dicts for all compiled-in TVB models.");

  m.def(
      "compute_real_eigenvalues",
      [](nb::handle A_h) {
        auto np = nb::module_::import_("numpy");
        nb::object arr_obj =
            np.attr("ascontiguousarray")(A_h, nb::arg("dtype") = "float64");
        nb::ndarray<nb::numpy, const double, nb::c_contig> arr;
        if (!nb::try_cast(arr_obj, arr) || arr.ndim() != 2 ||
            arr.shape(0) != arr.shape(1)) {
          throw std::invalid_argument(
              "compute_real_eigenvalues: expected square 2D float64 matrix");
        }
        const int n = static_cast<int>(arr.shape(0));
        std::vector<double> wr, wi;
        bool ok = false;
        {
          nb::gil_scoped_release release;
          ok = bifurcation::compute_real_eigenvalues(n, arr.data(), wr, wi);
        }
        if (!ok) {
          throw std::runtime_error(
              "compute_real_eigenvalues: QR iteration failed to converge");
        }
        return nb::make_tuple(vec_to_f64_array(wr), vec_to_f64_array(wi));
      },
      nb::arg("A"),
      "Compute (eig_real, eig_imag) of a real square matrix via balanced "
      "Hessenberg + Francis double-shift QR.");

  m.def(
      "eval_node_f",
      [](nb::handle model_id, nb::handle u_h, nb::handle params_h,
         nb::handle coupling_h, nb::handle local_coupling_h, int nu, int nv,
         nb::handle neural_ode_h) {
        ad::NodeEvalContext ctx =
            build_node_ctx(model_id, params_h, coupling_h, local_coupling_h, nu,
                           nv, neural_ode_h);
        const std::vector<double> u = to_f64_vec(u_h);
        const size_t ndim = static_cast<size_t>(ctx.ndim());
        if (u.size() != ndim) {
          throw std::invalid_argument(
              "eval_node_f: u length (" + std::to_string(u.size()) +
              ") != ndim (" + std::to_string(ndim) + ")");
        }
        std::vector<double> f(ndim, 0.0);
        {
          nb::gil_scoped_release release;
          ad::eval_single_node_f(ctx, u.data(), nullptr, f.data());
        }
        return vec_to_f64_array(f);
      },
      nb::arg("model_id"), nb::arg("u"), nb::arg("params"),
      nb::arg("coupling") = nb::none(), nb::arg("local_coupling") = nb::none(),
      nb::arg("nu") = 1500, nb::arg("nv") = 1500,
      nb::arg("neural_ode") = nb::none(),
      "Evaluate single-node RHS f(u, params) in double precision.");

  m.def(
      "eval_node_jac",
      [](nb::handle model_id, nb::handle u_h, nb::handle params_h,
         nb::handle active_param_indices_h, nb::handle coupling_h,
         nb::handle local_coupling_h, int nu, int nv,
         nb::handle neural_ode_h) {
        ad::NodeEvalContext ctx =
            build_node_ctx(model_id, params_h, coupling_h, local_coupling_h, nu,
                           nv, neural_ode_h);
        const std::vector<std::string> *pnames = nullptr;
        std::string label;
        if (ctx.model_id == ::tvb::MOD_NEURAL_ODE) {
          pnames = &ctx.neural_ode.parm_names;
          label = "NeuralODE";
        } else {
          const ModelInfo *mi =
              ModelRegistry::instance().find_by_id(ctx.model_id);
          if (mi != nullptr) {
            pnames = &mi->parm_names;
            label = mi->name;
          }
        }
        const std::vector<double> u = to_f64_vec(u_h);
        const size_t ndim = static_cast<size_t>(ctx.ndim());
        if (u.size() != ndim) {
          throw std::invalid_argument(
              "eval_node_jac: u length (" + std::to_string(u.size()) +
              ") != ndim (" + std::to_string(ndim) + ")");
        }
        const std::vector<int> active =
            parse_active_param_indices(active_param_indices_h, pnames, label);
        const size_t n_act = active.size();
        std::vector<double> f(ndim, 0.0);
        std::vector<double> dfdu(ndim * ndim, 0.0);
        std::vector<double> dfdp(ndim * n_act, 0.0);
        {
          nb::gil_scoped_release release;
          ad::eval_single_node_jac(
              ctx, u.data(), nullptr, active.empty() ? nullptr : active.data(),
              static_cast<int>(n_act), f.data(), dfdu.data(),
              dfdp.empty() ? nullptr : dfdp.data());
        }
        return nb::make_tuple(vec_to_f64_array(f),
                              mat_to_f64_array(dfdu, ndim, ndim),
                              mat_to_f64_array(dfdp, ndim, n_act));
      },
      nb::arg("model_id"), nb::arg("u"), nb::arg("params"),
      nb::arg("active_param_indices") = nb::make_tuple(),
      nb::arg("coupling") = nb::none(), nb::arg("local_coupling") = nb::none(),
      nb::arg("nu") = 1500, nb::arg("nv") = 1500,
      nb::arg("neural_ode") = nb::none(),
      "Evaluate exact forward-mode Dual<double> (f, dfdu, dfdp) for a single "
      "node.");

  m.def(
      "find_equilibria",
      [](nb::handle model_id, nb::handle params_h, nb::handle bounds_h,
         nb::handle initial_guesses_h, int n_starts, int max_iter, double tol,
         double merge_tol, uint64_t seed, nb::handle coupling_h,
         nb::handle local_coupling_h, int nu, int nv,
         nb::handle neural_ode_h) {
        ad::NodeEvalContext ctx =
            build_node_ctx(model_id, params_h, coupling_h, local_coupling_h, nu,
                           nv, neural_ode_h);
        bifurcation::FindEquilibriaOptions opts;
        opts.n_starts = n_starts;
        opts.max_iter = max_iter;
        opts.tol = tol;
        opts.merge_tol = merge_tol;
        opts.seed = seed;

        if (!bounds_h.is_none()) {
          nb::sequence bseq = nb::cast<nb::sequence>(bounds_h);
          opts.bounds.reserve(nb::len(bseq));
          for (nb::handle item : bseq) {
            nb::sequence pair_seq = nb::cast<nb::sequence>(item);
            if (nb::len(pair_seq) != 2) {
              throw std::invalid_argument(
                  "find_equilibria: each bound must be a (lo, hi) pair");
            }
            const double lo = pair_seq[0].is_none()
                                  ? -std::numeric_limits<double>::infinity()
                                  : nb::cast<double>(pair_seq[0]);
            const double hi = pair_seq[1].is_none()
                                  ? std::numeric_limits<double>::infinity()
                                  : nb::cast<double>(pair_seq[1]);
            opts.bounds.emplace_back(lo, hi);
          }
        }

        if (!initial_guesses_h.is_none()) {
          nb::sequence gseq = nb::cast<nb::sequence>(initial_guesses_h);
          opts.initial_guesses.reserve(nb::len(gseq));
          for (nb::handle item : gseq) {
            opts.initial_guesses.push_back(to_f64_vec(item));
          }
        }

        std::vector<bifurcation::EquilibriumPoint> eqs;
        {
          nb::gil_scoped_release release;
          eqs = bifurcation::find_equilibria_node(ctx, opts);
        }

        nb::list out;
        for (const auto &ep : eqs) {
          nb::dict d;
          d["u"] = vec_to_f64_array(ep.u);
          d["residual_norm"] = ep.residual_norm;
          d["eig_real"] = vec_to_f64_array(ep.eig_real);
          d["eig_imag"] = vec_to_f64_array(ep.eig_imag);
          d["stability"] = ep.stability;
          d["stable"] = ep.stable;
          d["n_unstable"] = ep.n_unstable;
          out.append(std::move(d));
        }
        return out;
      },
      nb::arg("model_id"), nb::arg("params"), nb::arg("bounds") = nb::none(),
      nb::arg("initial_guesses") = nb::none(), nb::arg("n_starts") = 64,
      nb::arg("max_iter") = 60, nb::arg("tol") = 1e-10,
      nb::arg("merge_tol") = 1e-5, nb::arg("seed") = 42,
      nb::arg("coupling") = nb::none(), nb::arg("local_coupling") = nb::none(),
      nb::arg("nu") = 1500, nb::arg("nv") = 1500,
      nb::arg("neural_ode") = nb::none(),
      "Find equilibria of a single TVB model node using multi-start damped "
      "Newton with exact Dual<double> Jacobians.");

  m.def(
      "continue_node",
      [](nb::handle model_id, nb::handle params_h, nb::dict config_dict,
         nb::handle coupling_h, nb::handle local_coupling_h, int nu, int nv,
         nb::handle neural_ode_h) {
        ad::NodeEvalContext ctx =
            build_node_ctx(model_id, params_h, coupling_h, local_coupling_h, nu,
                           nv, neural_ode_h);
        const std::vector<std::string> *pnames = nullptr;
        std::string label;
        if (ctx.model_id == ::tvb::MOD_NEURAL_ODE) {
          pnames = &ctx.neural_ode.parm_names;
          label = "NeuralODE";
        } else {
          const ModelInfo *mi =
              ModelRegistry::instance().find_by_id(ctx.model_id);
          if (mi != nullptr) {
            pnames = &mi->parm_names;
            label = mi->name;
          }
        }
        bifurcation::ContinuationConfig cfg =
            parse_config(config_dict, pnames, /*default_analytic_jac=*/true,
                         label);

        bifurcation::ContinuationResult res;
        {
          nb::gil_scoped_release release;
          res = bifurcation::run_auto2000_node(ctx, cfg);
        }
        return continuation_result_to_dict(res);
      },
      nb::arg("model_id"), nb::arg("params"), nb::arg("config"),
      nb::arg("coupling") = nb::none(), nb::arg("local_coupling") = nb::none(),
      nb::arg("nu") = 1500, nb::arg("nv") = 1500,
      nb::arg("neural_ode") = nb::none(),
      "Run AUTO2000 numerical continuation on a compiled TVB model node "
      "(releases the Python GIL).");

  m.def(
      "continue_custom",
      [](int ndim, nb::callable func_py, nb::dict config_dict,
         nb::object jac_py) {
        if (ndim <= 0) {
          throw std::invalid_argument("continue_custom: ndim must be > 0");
        }
        const bool has_jac = !jac_py.is_none();
        bifurcation::ContinuationConfig cfg =
            parse_config(config_dict, nullptr, /*default_analytic_jac=*/has_jac);

        // GIL is held throughout continue_custom because Python callbacks are
        // invoked inside AUTO2000. Any Python exception is captured cleanly and
        // re-raised after AUTO2000 cleanup without unwinding across C frames.
        auto func_cpp = [ndim, &func_py](int n, const double *u,
                                         const double *par, double *f) {
          auto u_arr = make_array<double>({static_cast<size_t>(n)});
          std::memcpy(u_arr.data(), u, static_cast<size_t>(n) * sizeof(double));
          auto p_arr = make_array<double>({static_cast<size_t>(NPARX)});
          std::memcpy(p_arr.data(), par,
                      static_cast<size_t>(NPARX) * sizeof(double));
          nb::object ret = func_py(u_arr, p_arr);
          const std::vector<double> fv = to_f64_vec(ret);
          if (static_cast<int>(fv.size()) != n) {
            throw std::runtime_error(
                "continue_custom: func returned length " +
                std::to_string(fv.size()) + " != ndim (" + std::to_string(n) +
                ")");
          }
          std::memcpy(f, fv.data(), static_cast<size_t>(n) * sizeof(double));
        };

        bifurcation::detail::CustomJacFn jac_cpp;
        if (has_jac) {
          jac_cpp = [ndim, &func_py, &jac_py](int n, const double *u,
                                              const int * /*icp*/,
                                              const double *par, int ijac,
                                              double *f, double *dfdu,
                                              double *dfdp) {
            auto u_arr = make_array<double>({static_cast<size_t>(n)});
            std::memcpy(u_arr.data(), u,
                        static_cast<size_t>(n) * sizeof(double));
            auto p_arr = make_array<double>({static_cast<size_t>(NPARX)});
            std::memcpy(p_arr.data(), par,
                        static_cast<size_t>(NPARX) * sizeof(double));
            nb::object ret = jac_py(u_arr, p_arr);
            nb::tuple tup = nb::cast<nb::tuple>(ret);
            nb::handle dfdu_h;
            nb::handle dfdp_h;
            if (nb::len(tup) == 3) {
              const std::vector<double> fv = to_f64_vec(tup[0]);
              if (static_cast<int>(fv.size()) != n) {
                throw std::runtime_error(
                    "continue_custom: jac f length != ndim");
              }
              std::memcpy(f, fv.data(),
                          static_cast<size_t>(n) * sizeof(double));
              dfdu_h = tup[1];
              dfdp_h = tup[2];
            } else if (nb::len(tup) == 2) {
              nb::object fret = func_py(u_arr, p_arr);
              const std::vector<double> fv = to_f64_vec(fret);
              if (static_cast<int>(fv.size()) != n) {
                throw std::runtime_error(
                    "continue_custom: func length != ndim");
              }
              std::memcpy(f, fv.data(),
                          static_cast<size_t>(n) * sizeof(double));
              dfdu_h = tup[0];
              dfdp_h = tup[1];
            } else {
              throw std::runtime_error(
                  "continue_custom: jac must return (dfdu, dfdp) or (f, dfdu, "
                  "dfdp)");
            }

            if (ijac >= 1 && dfdu != nullptr && !dfdu_h.is_none()) {
              const std::vector<double> jv = to_f64_vec(dfdu_h);
              if (static_cast<int>(jv.size()) != n * n) {
                throw std::runtime_error(
                    "continue_custom: jac dfdu size != ndim * ndim");
              }
              for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                  dfdu[i + j * n] =
                      jv[static_cast<size_t>(i) * static_cast<size_t>(n) +
                         static_cast<size_t>(j)];
                }
              }
            }
            if (ijac >= 2 && dfdp != nullptr) {
              std::memset(dfdp, 0,
                          static_cast<size_t>(n) * static_cast<size_t>(NPARX) *
                              sizeof(double));
              if (!dfdp_h.is_none()) {
                const std::vector<double> pv = to_f64_vec(dfdp_h);
                if (n <= 0 || pv.empty() ||
                    (pv.size() % static_cast<size_t>(n)) != 0u) {
                  throw std::runtime_error(
                      "continue_custom: jac dfdp size (" +
                      std::to_string(pv.size()) +
                      ") must be a non-zero multiple of ndim (" +
                      std::to_string(n) + ")");
                }
                const int ncols =
                    static_cast<int>(pv.size() / static_cast<size_t>(n));
                const int copy_cols = std::min(ncols, NPARX);
                for (int i = 0; i < n; ++i) {
                  for (int c = 0; c < copy_cols; ++c) {
                    dfdp[i + c * n] =
                        pv[static_cast<size_t>(i) * static_cast<size_t>(ncols) +
                           static_cast<size_t>(c)];
                  }
                }
              }
            }
          };
        }

        const bifurcation::ContinuationResult res =
            bifurcation::run_auto2000_custom(ndim, func_cpp, cfg, jac_cpp);
        return continuation_result_to_dict(res);
      },
      nb::arg("ndim"), nb::arg("func"), nb::arg("config"),
      nb::arg("jac") = nb::none(),
      "Run AUTO2000 numerical continuation on a custom Python vector field "
      "func(u, par) -> f.");

  // ---- Batched Jacobian, Malkin Adjoint PRC, and 2D PhasePlaneEngine ----

  m.def(
      "eval_node_jac_batch",
      [](nb::object model_id, nb::object u_batch_h, nb::object params_h,
         nb::handle coupling_h, nb::handle local_coupling_h, int nu, int nv,
         nb::object neural_ode_h) {
        ad::NodeEvalContext ctx = build_node_ctx(
            model_id, params_h, coupling_h, local_coupling_h, nu, nv,
            neural_ode_h);
        const size_t ndim = static_cast<size_t>(ctx.ndim());
        const std::vector<double> u_flat = to_f64_vec(u_batch_h);
        if (ndim == 0u || (u_flat.size() % ndim) != 0u) {
          throw std::invalid_argument(
              "eval_node_jac_batch: u_batch length must be a multiple of ndim");
        }
        const size_t n_pts = u_flat.size() / ndim;
        std::vector<double> f_flat(n_pts * ndim, 0.0);
        std::vector<double> j_flat(n_pts * ndim * ndim, 0.0);
        {
          nb::gil_scoped_release release;
          for (size_t k = 0u; k < n_pts; ++k) {
            ad::eval_single_node_jac(
                ctx, u_flat.data() + k * ndim, nullptr, nullptr, 0,
                f_flat.data() + k * ndim,
                j_flat.data() + k * ndim * ndim, nullptr);
          }
        }
        auto f_arr = ::tvb::make_owned_ndarray<double>(std::move(f_flat),
                                                       {n_pts, ndim});
        auto j_arr = ::tvb::make_owned_ndarray<double>(std::move(j_flat),
                                                       {n_pts, ndim, ndim});
        return nb::make_tuple(nb::cast(f_arr, nb::rv_policy::move),
                              nb::cast(j_arr, nb::rv_policy::move));
      },
      nb::arg("model"), nb::arg("u_batch"), nb::arg("params") = nb::none(),
      nb::arg("coupling") = nb::none(), nb::arg("local_coupling") = nb::none(),
      nb::arg("nu") = 1500, nb::arg("nv") = 1500,
      nb::arg("neural_ode") = nb::none());

  nb::class_<bifurcation::PrcConfig>(m, "PrcConfig")
      .def(nb::init<>())
      .def_rw("n_phase", &bifurcation::PrcConfig::n_phase)
      .def_rw("n_relax_cycles", &bifurcation::PrcConfig::n_relax_cycles)
      .def_rw("tol", &bifurcation::PrcConfig::tol);

  nb::class_<bifurcation::PrcResult>(m, "PrcResult")
      .def_ro("omega", &bifurcation::PrcResult::omega)
      .def_ro("period", &bifurcation::PrcResult::period)
      .def_ro("n_svar", &bifurcation::PrcResult::n_svar)
      .def_ro("n_phase", &bifurcation::PrcResult::n_phase)
      .def_ro("max_cycle_drift", &bifurcation::PrcResult::max_cycle_drift)
      .def_prop_ro("phases",
                   [](const bifurcation::PrcResult &r) {
                     return vec_to_f64_array(r.phases);
                   },
                   nb::rv_policy::move)
      .def_prop_ro("orbit",
                   [](const bifurcation::PrcResult &r) {
                     return mat_to_f64_array(
                         r.orbit, static_cast<size_t>(r.n_phase),
                         static_cast<size_t>(r.n_svar));
                   },
                   nb::rv_policy::move)
      .def_prop_ro("Z",
                   [](const bifurcation::PrcResult &r) {
                     return mat_to_f64_array(
                         r.Z, static_cast<size_t>(r.n_phase),
                         static_cast<size_t>(r.n_svar));
                   },
                   nb::rv_policy::move)
      .def_prop_ro("Z_norm",
                   [](const bifurcation::PrcResult &r) {
                     return vec_to_f64_array(r.Z_norm);
                   },
                   nb::rv_policy::move);

  m.def(
      "compute_adjoint_prc",
      [](nb::object model_id, nb::object orbit_h, int orbit_n_pts,
         double period, const bifurcation::PrcConfig &cfg, nb::object params_h,
         nb::object coupling_h, nb::object local_coupling_h, int nu, int nv,
         nb::object neural_ode_h) {
        ad::NodeEvalContext ctx = build_node_ctx(
            model_id, params_h, coupling_h, local_coupling_h, nu, nv,
            neural_ode_h);
        const std::vector<double> orbit_flat = to_f64_vec(orbit_h);
        nb::gil_scoped_release release;
        return bifurcation::compute_adjoint_prc(ctx, orbit_flat, orbit_n_pts,
                                                period, cfg);
      },
      nb::arg("model"), nb::arg("orbit"), nb::arg("orbit_n_pts"),
      nb::arg("period"), nb::arg("config") = bifurcation::PrcConfig{},
      nb::arg("params") = nb::none(), nb::arg("coupling") = nb::none(),
      nb::arg("local_coupling") = nb::none(), nb::arg("nu") = 1500,
      nb::arg("nv") = 1500, nb::arg("neural_ode") = nb::none());

  nb::class_<bifurcation::VectorField2DConfig>(m, "VectorField2DConfig")
      .def(nb::init<>())
      .def_rw("x_var", &bifurcation::VectorField2DConfig::x_var)
      .def_rw("y_var", &bifurcation::VectorField2DConfig::y_var)
      .def_rw("x_min", &bifurcation::VectorField2DConfig::x_min)
      .def_rw("x_max", &bifurcation::VectorField2DConfig::x_max)
      .def_rw("y_min", &bifurcation::VectorField2DConfig::y_min)
      .def_rw("y_max", &bifurcation::VectorField2DConfig::y_max)
      .def_rw("nx", &bifurcation::VectorField2DConfig::nx)
      .def_rw("ny", &bifurcation::VectorField2DConfig::ny)
      .def_rw("fixed_state", &bifurcation::VectorField2DConfig::fixed_state);

  nb::class_<bifurcation::VectorField2DResult>(m, "VectorField2DResult")
      .def_ro("nx", &bifurcation::VectorField2DResult::nx)
      .def_ro("ny", &bifurcation::VectorField2DResult::ny)
      .def_prop_ro("u",
                   [](const bifurcation::VectorField2DResult &r) {
                     return mat_to_f64_array(r.u, static_cast<size_t>(r.ny),
                                             static_cast<size_t>(r.nx));
                   },
                   nb::rv_policy::move)
      .def_prop_ro("v",
                   [](const bifurcation::VectorField2DResult &r) {
                     return mat_to_f64_array(r.v, static_cast<size_t>(r.ny),
                                             static_cast<size_t>(r.nx));
                   },
                   nb::rv_policy::move)
      .def_prop_ro("speed",
                   [](const bifurcation::VectorField2DResult &r) {
                     return mat_to_f64_array(r.speed, static_cast<size_t>(r.ny),
                                             static_cast<size_t>(r.nx));
                   },
                   nb::rv_policy::move);

  nb::class_<bifurcation::FixedPoint2D>(m, "FixedPoint2D")
      .def_ro("x", &bifurcation::FixedPoint2D::x)
      .def_ro("y", &bifurcation::FixedPoint2D::y)
      .def_ro("classification", &bifurcation::FixedPoint2D::classification)
      .def_ro("eig_real", &bifurcation::FixedPoint2D::eig_real)
      .def_ro("eig_imag", &bifurcation::FixedPoint2D::eig_imag)
      .def_ro("stable", &bifurcation::FixedPoint2D::stable)
      .def_ro("residual_norm", &bifurcation::FixedPoint2D::residual_norm)
      .def_ro("n_unstable", &bifurcation::FixedPoint2D::n_unstable);

  m.def(
      "evaluate_vector_field_2d",
      [](nb::object model_id, const bifurcation::VectorField2DConfig &cfg,
         nb::object params_h, nb::object coupling_h,
         nb::object local_coupling_h, int nu, int nv, nb::object neural_ode_h) {
        ad::NodeEvalContext ctx = build_node_ctx(
            model_id, params_h, coupling_h, local_coupling_h, nu, nv,
            neural_ode_h);
        nb::gil_scoped_release release;
        return bifurcation::evaluate_vector_field_2d(ctx, cfg);
      },
      nb::arg("model"), nb::arg("config"), nb::arg("params") = nb::none(),
      nb::arg("coupling") = nb::none(), nb::arg("local_coupling") = nb::none(),
      nb::arg("nu") = 1500, nb::arg("nv") = 1500,
      nb::arg("neural_ode") = nb::none());

  m.def(
      "find_fixed_points_2d",
      [](nb::object model_id, const bifurcation::VectorField2DConfig &cfg,
         int n_seed_x, int n_seed_y, double tol, int max_iter,
         nb::object params_h, nb::object coupling_h,
         nb::object local_coupling_h, int nu, int nv, nb::object neural_ode_h) {
        ad::NodeEvalContext ctx = build_node_ctx(
            model_id, params_h, coupling_h, local_coupling_h, nu, nv,
            neural_ode_h);
        nb::gil_scoped_release release;
        return bifurcation::find_fixed_points_2d(ctx, cfg, n_seed_x, n_seed_y,
                                                 tol, max_iter);
      },
      nb::arg("model"), nb::arg("config"), nb::arg("n_seed_x") = 6,
      nb::arg("n_seed_y") = 6, nb::arg("tol") = 1e-8, nb::arg("max_iter") = 40,
      nb::arg("params") = nb::none(), nb::arg("coupling") = nb::none(),
      nb::arg("local_coupling") = nb::none(), nb::arg("nu") = 1500,
      nb::arg("nv") = 1500, nb::arg("neural_ode") = nb::none());
}

}  // namespace tvb::ir
