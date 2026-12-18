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

// Nanobind bindings for forward-mode Dual AD, bounded-memory reverse-mode
// adjoint engine, NetworkSession.adjoint_grad, and NeuralODE AD entry points.

#include "nb_fit_common.hpp"

#include "tvb/sim/network_session.hpp"

namespace tvb::ir {

namespace nb = nanobind;

void bind_adjoint(nanobind::module_ &m_ir) {
  using namespace nb_detail;
  using ::tvb::make_owned_array;
  using ::tvb::make_owned_ndarray;
  auto &m = m_ir;
  // -------------------------------------------------------------------------
  // Forward-Mode Dual Differentiation & Node/Surface Model Jacobians (M1 AD)
  // -------------------------------------------------------------------------

  auto resolve_model_info = [](nb::handle id_or_name) -> const ModelInfo * {
    const ModelRegistry &reg = ModelRegistry::instance();
    if (nb::isinstance<nb::str>(id_or_name)) {
      const std::string name = nb::cast<std::string>(id_or_name);
      const ModelInfo *mi = reg.find_by_name(name);
      if (mi != nullptr) return mi;
      if (name == "MontbrioPazoRoxinLegacy") {
        // Virtual id 0 has its own static descriptor fallback below.
        return nullptr;
      }
      throw std::invalid_argument("Unknown model name: " + name);
    }
    const int mid = nb::cast<int>(id_or_name);
    if (mid == 0) return nullptr;
    const ModelInfo *mi = reg.find_by_id(mid);
    if (mi == nullptr) {
      throw std::invalid_argument("Unknown model_id: " + std::to_string(mid));
    }
    return mi;
  };

  auto extract_model_dims =
      [resolve_model_info](nb::handle id_or_name, int &model_id_out,
                            int &n_svar_out, int &n_cvar_out, int &n_parm_out,
                            int &default_modes_out, int &n_lc_out,
                            std::vector<std::string> &parm_names_out) {
        const ModelInfo *mi = resolve_model_info(id_or_name);
        if (mi == nullptr) {
          model_id_out = 0;
          n_svar_out = 2;
          n_cvar_out = 2;
          n_parm_out = 7;
          default_modes_out = 1;
          n_lc_out = 0;
          parm_names_out = {"tau", "I", "Delta", "J", "eta", "cr", "cv"};
          return;
        }
        model_id_out = mi->id;
        n_svar_out = mi->n_svar;
        n_cvar_out = mi->n_cvar;
        n_parm_out = mi->n_parm;
        default_modes_out = std::max(1, mi->n_modes);
        n_lc_out = mi->n_lc_channels;
        parm_names_out = mi->parm_names;
      };

  auto normalize_dtype_f64 = [](const std::string &dt) -> bool {
    if (dt == "float32" || dt == "f32" || dt == "single") return false;
    if (dt == "float64" || dt == "f64" || dt == "double") return true;
    throw std::invalid_argument(
        "dtype must be 'float32' or 'float64', got '" + dt + "'");
  };

  auto parse_xcp = [](auto scalar_tag,
                      int model_id, int n_svar, int n_cvar, int n_parm,
                      int default_modes, int n_lc, nb::handle x_obj,
                      nb::handle c_obj, nb::handle p_obj,
                      nb::handle drv_obj, nb::handle lc_obj, int &n_node_out,
                      int &n_modes_out, auto &x_vec, auto &c_vec, auto &p_vec,
                      auto &drv_vec, auto &lc_vec, int &eff_n_cvar_out,
                      int &eff_n_parm_out) {
    using Scalar = decltype(scalar_tag);
    std::vector<size_t> x_shape;
    x_vec = to_fp_vec<Scalar>(x_obj, &x_shape);
    if (x_shape.size() < 2 || x_shape.size() > 3 ||
        x_shape[0] != static_cast<size_t>(n_svar)) {
      throw std::invalid_argument(
          "x must have shape (n_svar, n_nodes[, n_modes])");
    }
    n_node_out = static_cast<int>(x_shape[1]);
    n_modes_out =
        (x_shape.size() == 3) ? static_cast<int>(x_shape[2]) : default_modes;
    if (n_node_out <= 0 || n_modes_out <= 0) {
      throw std::invalid_argument("n_nodes and n_modes must be > 0");
    }
    if (x_vec.size() !=
        tvb::checked_mul_size(
            static_cast<size_t>(n_svar),
            tvb::checked_mul_size(static_cast<size_t>(n_node_out),
                                  static_cast<size_t>(n_modes_out),
                                  "parse_xcp: x"),
            "parse_xcp: x")) {
      throw std::invalid_argument("x flattened size mismatch");
    }

    eff_n_cvar_out = n_cvar;
    if (!c_obj.is_none()) {
      std::vector<size_t> c_shape;
      c_vec = to_fp_vec<Scalar>(c_obj, &c_shape);
      if (c_shape.size() == 2 && c_shape[1] == static_cast<size_t>(n_node_out) &&
          n_modes_out == 1) {
        eff_n_cvar_out = static_cast<int>(c_shape[0]);
      } else if (c_shape.size() == 3 &&
                 c_shape[1] == static_cast<size_t>(n_node_out) &&
                 c_shape[2] == static_cast<size_t>(n_modes_out)) {
        eff_n_cvar_out = static_cast<int>(c_shape[0]);
      } else {
        throw std::invalid_argument(
            "c must have shape (n_cvar, n_nodes[, n_modes])");
      }
      if (eff_n_cvar_out > n_cvar) {
        throw std::invalid_argument(
            "c leading dimension exceeds model n_cvar");
      }
      if (eff_n_cvar_out < n_cvar) {
        if (eff_n_cvar_out == 1 && n_cvar == 2) {
          c_vec.resize(
              tvb::checked_mul_size(
                  static_cast<size_t>(n_cvar),
                  tvb::checked_mul_size(static_cast<size_t>(n_node_out),
                                        static_cast<size_t>(n_modes_out),
                                        "parse_xcp: c"),
                  "parse_xcp: c"),
              Scalar(0));
          eff_n_cvar_out = n_cvar;
        } else {
          throw std::invalid_argument(
              "c leading dimension smaller than model n_cvar");
        }
      }
    } else {
      c_vec.assign(
          tvb::checked_mul_size(
              static_cast<size_t>(n_cvar),
              tvb::checked_mul_size(static_cast<size_t>(n_node_out),
                                    static_cast<size_t>(n_modes_out),
                                    "parse_xcp: c"),
              "parse_xcp: c"),
          Scalar(0));
    }

    eff_n_parm_out = n_parm;
    if (!p_obj.is_none()) {
      std::vector<size_t> p_shape;
      std::vector<Scalar> p_raw = to_fp_vec<Scalar>(p_obj, &p_shape);
      if (p_shape.size() == 1) {
        const size_t p_cols = p_shape[0];
        if (model_id == 0 && (p_cols == 6 || p_cols == 7)) {
          eff_n_parm_out = static_cast<int>(p_cols);
        } else if (p_cols != static_cast<size_t>(n_parm)) {
          throw std::invalid_argument("1D params length != n_parm");
        }
        p_vec.resize(tvb::checked_mul_size(static_cast<size_t>(n_node_out),
                                           p_cols, "parse_xcp: params"));
        for (int j = 0; j < n_node_out; ++j) {
          std::memcpy(p_vec.data() + static_cast<size_t>(j) * p_cols,
                      p_raw.data(), p_cols * sizeof(Scalar));
        }
      } else if (p_shape.size() == 2 &&
                 p_shape[0] == static_cast<size_t>(n_node_out)) {
        if (model_id == 0 && (p_shape[1] == 6 || p_shape[1] == 7)) {
          eff_n_parm_out = static_cast<int>(p_shape[1]);
        } else if (p_shape[1] != static_cast<size_t>(n_parm)) {
          throw std::invalid_argument("2D params column count != n_parm");
        }
        p_vec = std::move(p_raw);
      } else {
        throw std::invalid_argument(
            "params must have shape (n_parm,) or (n_nodes, n_parm)");
      }
    } else if (n_parm > 0) {
      throw std::invalid_argument(
          "params must not be None for models with n_parm > 0");
    } else {
      p_vec.clear();
    }

    const size_t req_drv = ad::expected_derived_size(model_id, n_modes_out);
    if (!drv_obj.is_none()) {
      drv_vec = to_fp_vec<Scalar>(drv_obj);
      if (req_drv > 0u && drv_vec.size() != req_drv) {
        throw std::invalid_argument(
            "derived size mismatch (expected " + std::to_string(req_drv) +
            ", got " + std::to_string(drv_vec.size()) + ")");
      }
    } else if (req_drv > 0u && !p_vec.empty()) {
      std::vector<double> p0(static_cast<size_t>(eff_n_parm_out));
      for (int k = 0; k < eff_n_parm_out; ++k) {
        p0[static_cast<size_t>(k)] =
            static_cast<double>(p_vec[static_cast<size_t>(k)]);
      }
      std::vector<double> drv_d(req_drv, 0.0);
      const ModelInfo *mi_drv = ModelRegistry::instance().find_by_id(model_id);
      const DerivedKind dkind =
          (mi_drv != nullptr) ? mi_drv->derived_kind : DerivedKind::None;
      if (dkind == DerivedKind::ReducedSetFHN && eff_n_parm_out >= 8 &&
          (1500 % n_modes_out) == 0) {
        ad::recompute_rsfhn_derived<double>(p0.data(), n_modes_out, 1500, 1500,
                                            drv_d.data());
      } else if (dkind == DerivedKind::ReducedSetHR && eff_n_parm_out >= 12 &&
                 (1500 % n_modes_out) == 0) {
        ad::recompute_rshr_derived<double>(p0.data(), n_modes_out, 1500, 1500,
                                           true, drv_d.data());
      }
      drv_vec.resize(req_drv);
      for (size_t i = 0u; i < req_drv; ++i) {
        drv_vec[i] = static_cast<Scalar>(drv_d[i]);
      }
    } else {
      drv_vec.clear();
    }

    if (!lc_obj.is_none()) {
      if (n_lc <= 0) {
        throw std::invalid_argument("lc passed for model with n_lc_channels == 0");
      }
      std::vector<size_t> lc_shape;
      lc_vec = to_fp_vec<Scalar>(lc_obj, &lc_shape);
      const bool ok_lc_shape =
          (lc_shape.size() == 3 &&
           lc_shape[0] == static_cast<size_t>(n_lc) &&
           lc_shape[1] == static_cast<size_t>(n_node_out) &&
           lc_shape[2] == static_cast<size_t>(n_modes_out)) ||
          (lc_shape.size() == 2 && n_modes_out == 1 &&
           lc_shape[0] == static_cast<size_t>(n_lc) &&
           lc_shape[1] == static_cast<size_t>(n_node_out));
      if (!ok_lc_shape) {
        throw std::invalid_argument(
            "lc must have shape (n_lc_channels, n_nodes[, n_modes])");
      }
    } else if (n_lc > 0) {
      lc_vec.assign(
          tvb::checked_mul_size(
              static_cast<size_t>(n_lc),
              tvb::checked_mul_size(static_cast<size_t>(n_node_out),
                                    static_cast<size_t>(n_modes_out),
                                    "parse_xcp: lc"),
              "parse_xcp: lc"),
          Scalar(0));
    } else {
      lc_vec.clear();
    }
  };

  m.def(
      "is_discrete_param",
      [extract_model_dims](nb::handle id_or_name, const std::string &param) {
        int mid = 0, sv = 0, cv = 0, np = 0, dm = 1, nlc = 0;
        std::vector<std::string> pnames;
        extract_model_dims(id_or_name, mid, sv, cv, np, dm, nlc, pnames);
        return ad::is_discrete_param(mid, param);
      },
      nb::arg("model"), nb::arg("param"));

  m.def(
      "eval_model_jacobian",
      [extract_model_dims, normalize_dtype_f64, parse_xcp](
          nb::handle id_or_name, nb::handle x_obj, nb::object c_obj,
          nb::object p_obj, nb::object drv_obj, nb::object lc_obj,
          const std::string &wrt, const std::string &dtype,
          bool include_derived_jac, int rs_nu, int rs_nv,
          bool rs_corrected_d_p) -> nb::dict {
        int mid = 0, n_svar = 0, n_cvar = 0, n_parm = 0, def_modes = 1,
            n_lc = 0;
        std::vector<std::string> pnames;
        extract_model_dims(id_or_name, mid, n_svar, n_cvar, n_parm, def_modes,
                           n_lc, pnames);
        const bool use_f64 = normalize_dtype_f64(dtype);
        const bool want_all = (wrt == "all");
        const bool want_both = (wrt == "both");
        const bool want_x =
            want_all || want_both || (wrt == "state") || (wrt == "x");
        const bool want_c = want_all || (wrt == "coupling") || (wrt == "c");
        const bool want_p =
            want_all || want_both || (wrt == "params") || (wrt == "p");
        const bool want_lc = want_all || (wrt == "lc");
        if (!want_x && !want_c && !want_p && !want_lc) {
          throw std::invalid_argument(
              "wrt must be one of 'state', 'coupling', 'params', 'lc', "
              "'both', 'all'");
        }
        const bool coupled = ad::is_mode_coupled_model(mid);

        auto run_typed = [&](auto scalar_tag) -> nb::dict {
          using Scalar = decltype(scalar_tag);
          int nn = 0, nm = 1, eff_cv = n_cvar, eff_np = n_parm;
          std::vector<Scalar> xv, cv, pv, drvv, lcv;
          parse_xcp(Scalar{},
              mid, n_svar, n_cvar, n_parm, def_modes, n_lc, x_obj, c_obj,
              p_obj, drv_obj, lc_obj, nn, nm, xv, cv, pv, drvv, lcv, eff_cv,
              eff_np);
          ad::ModelJacobianResult<Scalar> res;
          {
            nb::gil_scoped_release nogil;
            res = ad::compute_model_jacobians<Scalar>(
                mid, nn, nm, n_svar, eff_cv, eff_np, n_lc, xv.data(),
                cv.empty() ? nullptr : cv.data(),
                pv.empty() ? nullptr : pv.data(),
                drvv.empty() ? nullptr : drvv.data(), drvv.size(),
                lcv.empty() ? nullptr : lcv.data(), want_x, want_c, want_p,
                want_lc && !lcv.empty(), &pnames, include_derived_jac, rs_nu,
                rs_nv, rs_corrected_d_p);
          }
          nb::dict out;
          auto dx_arr = make_owned_array<Scalar>(
              {static_cast<size_t>(n_svar), static_cast<size_t>(nn),
               static_cast<size_t>(nm)});
          if (!res.dx.empty()) {
            std::memcpy(dx_arr.data(), res.dx.data(),
                        res.dx.size() * sizeof(Scalar));
          }
          out["dx"] = dx_arr;
          if (want_x) {
            const size_t flat_s =
                coupled ? tvb::checked_mul_size(static_cast<size_t>(n_svar),
                                                static_cast<size_t>(nm),
                                                "eval_model_jacobian: J_x")
                        : size_t{0};
            std::vector<size_t> shape =
                coupled
                    ? std::vector<size_t>{static_cast<size_t>(nn), flat_s,
                                          flat_s}
                    : std::vector<size_t>{static_cast<size_t>(nn),
                                          static_cast<size_t>(nm),
                                          static_cast<size_t>(n_svar),
                                          static_cast<size_t>(n_svar)};
            auto arr = make_owned_array<Scalar>(shape);
            if (!res.J_x.empty()) {
              std::memcpy(arr.data(), res.J_x.data(),
                          res.J_x.size() * sizeof(Scalar));
            }
            out["J_x"] = arr;
          }
          if (want_c) {
            const size_t flat_s =
                coupled ? tvb::checked_mul_size(static_cast<size_t>(n_svar),
                                                static_cast<size_t>(nm),
                                                "eval_model_jacobian: J_c")
                        : size_t{0};
            const size_t flat_c =
                coupled ? tvb::checked_mul_size(static_cast<size_t>(eff_cv),
                                                static_cast<size_t>(nm),
                                                "eval_model_jacobian: J_c")
                        : size_t{0};
            std::vector<size_t> shape =
                coupled
                    ? std::vector<size_t>{static_cast<size_t>(nn), flat_s,
                                          flat_c}
                    : std::vector<size_t>{static_cast<size_t>(nn),
                                          static_cast<size_t>(nm),
                                          static_cast<size_t>(n_svar),
                                          static_cast<size_t>(eff_cv)};
            auto arr = make_owned_array<Scalar>(shape);
            if (!res.J_c.empty()) {
              std::memcpy(arr.data(), res.J_c.data(),
                          res.J_c.size() * sizeof(Scalar));
            }
            out["J_c"] = arr;
          }
          if (want_p) {
            auto arr = make_owned_array<Scalar>(
                {static_cast<size_t>(nn), static_cast<size_t>(nm),
                 static_cast<size_t>(n_svar), static_cast<size_t>(eff_np)});
            if (!res.J_p.empty()) {
              std::memcpy(arr.data(), res.J_p.data(),
                          res.J_p.size() * sizeof(Scalar));
            }
            out["J_p"] = arr;
          }
          if (want_lc && n_lc > 0 && !lcv.empty()) {
            auto arr = make_owned_array<Scalar>(
                {static_cast<size_t>(nn), static_cast<size_t>(nm),
                 static_cast<size_t>(n_svar), static_cast<size_t>(n_lc)});
            if (!res.J_lc.empty()) {
              std::memcpy(arr.data(), res.J_lc.data(),
                          res.J_lc.size() * sizeof(Scalar));
            }
            out["J_lc"] = arr;
          }
          return out;
        };

        return use_f64 ? run_typed(double{}) : run_typed(float{});
      },
      nb::arg("model"), nb::arg("x"), nb::arg("c") = nb::none(),
      nb::arg("params") = nb::none(), nb::arg("derived") = nb::none(),
      nb::arg("lc") = nb::none(), nb::arg("wrt") = "state",
      nb::arg("dtype") = "float32",
      nb::arg("include_derived_jac") = true, nb::arg("rs_nu") = 1500,
      nb::arg("rs_nv") = 1500, nb::arg("rs_corrected_d_p") = true);

  m.def(
      "eval_model_jvp",
      [extract_model_dims, normalize_dtype_f64, parse_xcp](
          nb::handle id_or_name, nb::handle x_obj, nb::object c_obj,
          nb::object p_obj, nb::object tx_obj, nb::object tc_obj,
          nb::object tp_obj, nb::object drv_obj, nb::object t_drv_obj,
          nb::object lc_obj, nb::object tlc_obj, const std::string &dtype,
          bool include_derived_jac, int rs_nu, int rs_nv,
          bool rs_corrected_d_p) {
        int mid = 0, n_svar = 0, n_cvar = 0, n_parm = 0, def_modes = 1,
            n_lc = 0;
        std::vector<std::string> pnames;
        extract_model_dims(id_or_name, mid, n_svar, n_cvar, n_parm, def_modes,
                           n_lc, pnames);
        const bool use_f64 = normalize_dtype_f64(dtype);

        auto run_typed = [&](auto scalar_tag) {
          using Scalar = decltype(scalar_tag);
          int nn = 0, nm = 1, eff_cv = n_cvar, eff_np = n_parm;
          std::vector<Scalar> xv, cv, pv, drvv, lcv;
          parse_xcp(Scalar{},
              mid, n_svar, n_cvar, n_parm, def_modes, n_lc, x_obj, c_obj,
              p_obj, drv_obj, lc_obj, nn, nm, xv, cv, pv, drvv, lcv, eff_cv,
              eff_np);
          std::vector<Scalar> tx, tc, tlc;
          if (!tx_obj.is_none()) {
            std::vector<size_t> sh;
            tx = to_fp_vec<Scalar>(tx_obj, &sh);
            const bool ok_sh =
                (sh.size() == 3 && sh[0] == static_cast<size_t>(n_svar) &&
                 sh[1] == static_cast<size_t>(nn) &&
                 sh[2] == static_cast<size_t>(nm)) ||
                (sh.size() == 2 && nm == 1 &&
                 sh[0] == static_cast<size_t>(n_svar) &&
                 sh[1] == static_cast<size_t>(nn));
            if (!ok_sh || tx.size() != xv.size()) {
              throw std::invalid_argument("eval_model_jvp: tx shape/size mismatch");
            }
          }
          if (!tc_obj.is_none()) {
            std::vector<size_t> sh;
            tc = to_fp_vec<Scalar>(tc_obj, &sh);
            const bool two_d_ok = (sh.size() == 2 && nm == 1 &&
                                   sh[1] == static_cast<size_t>(nn));
            const bool three_d_ok = (sh.size() == 3 &&
                                     sh[1] == static_cast<size_t>(nn) &&
                                     sh[2] == static_cast<size_t>(nm));
            if (!two_d_ok && !three_d_ok) {
              throw std::invalid_argument("eval_model_jvp: tc shape mismatch");
            }
            if (static_cast<int>(sh[0]) < eff_cv &&
                sh[0] == 1 && eff_cv == 2) {
              tc.resize(cv.size(), Scalar(0));
            } else if (tc.size() != cv.size()) {
              throw std::invalid_argument("eval_model_jvp: tc size mismatch");
            }
          }
          std::vector<Scalar> tp;
          if (!tp_obj.is_none()) {
            std::vector<size_t> tp_shape;
            std::vector<Scalar> tp_raw = to_fp_vec<Scalar>(tp_obj, &tp_shape);
            if (tp_shape.size() == 1 &&
                tp_shape[0] == static_cast<size_t>(eff_np)) {
              tp.resize(static_cast<size_t>(nn) * tp_shape[0]);
              for (int j = 0; j < nn; ++j) {
                std::memcpy(tp.data() + static_cast<size_t>(j) * tp_shape[0],
                            tp_raw.data(), tp_shape[0] * sizeof(Scalar));
              }
            } else if (tp_shape.size() == 2 &&
                       tp_shape[0] == static_cast<size_t>(nn) &&
                       tp_shape[1] == static_cast<size_t>(eff_np)) {
              tp = std::move(tp_raw);
            } else {
              throw std::invalid_argument("eval_model_jvp: tp shape mismatch");
            }
          }
          std::vector<Scalar> t_drv = t_drv_obj.is_none()
                                          ? std::vector<Scalar>{}
                                          : to_fp_vec<Scalar>(t_drv_obj);
          if (!t_drv.empty() && t_drv.size() != drvv.size()) {
            throw std::invalid_argument(
                "eval_model_jvp: t_derived size mismatch");
          }
          if (!tlc_obj.is_none()) {
            if (n_lc <= 0) {
              throw std::invalid_argument(
                  "eval_model_jvp: tlc passed for model with n_lc_channels == 0");
            }
            std::vector<size_t> sh;
            tlc = to_fp_vec<Scalar>(tlc_obj, &sh);
            const bool ok_sh =
                (sh.size() == 3 && sh[0] == static_cast<size_t>(n_lc) &&
                 sh[1] == static_cast<size_t>(nn) &&
                 sh[2] == static_cast<size_t>(nm)) ||
                (sh.size() == 2 && nm == 1 &&
                 sh[0] == static_cast<size_t>(n_lc) &&
                 sh[1] == static_cast<size_t>(nn));
            if (!ok_sh || tlc.size() != lcv.size()) {
              throw std::invalid_argument("eval_model_jvp: tlc shape/size mismatch");
            }
          }

          const std::vector<size_t> out_shape = {
              static_cast<size_t>(n_svar), static_cast<size_t>(nn),
              static_cast<size_t>(nm)};
          auto dx_arr = make_owned_array<Scalar>(out_shape);
          auto tdx_arr = make_owned_array<Scalar>(out_shape);
          {
            nb::gil_scoped_release nogil;
            ad::eval_model_jvp<Scalar>(
                mid, nn, nm, n_svar, eff_cv, eff_np, n_lc, xv.data(),
                cv.empty() ? nullptr : cv.data(),
                pv.empty() ? nullptr : pv.data(),
                drvv.empty() ? nullptr : drvv.data(), drvv.size(),
                lcv.empty() ? nullptr : lcv.data(),
                tx.empty() ? nullptr : tx.data(),
                tc.empty() ? nullptr : tc.data(),
                tp.empty() ? nullptr : tp.data(),
                t_drv.empty() ? nullptr : t_drv.data(),
                tlc.empty() ? nullptr : tlc.data(), dx_arr.data(),
                tdx_arr.data(), &pnames, include_derived_jac, rs_nu, rs_nv,
                rs_corrected_d_p);
          }
          return nb::make_tuple(nb::cast(dx_arr, nb::rv_policy::move),
                                nb::cast(tdx_arr, nb::rv_policy::move));
        };

        return use_f64 ? run_typed(double{}) : run_typed(float{});
      },
      nb::arg("model"), nb::arg("x"), nb::arg("c") = nb::none(),
      nb::arg("params") = nb::none(), nb::arg("tx") = nb::none(),
      nb::arg("tc") = nb::none(), nb::arg("tp") = nb::none(),
      nb::arg("derived") = nb::none(), nb::arg("t_derived") = nb::none(),
      nb::arg("lc") = nb::none(), nb::arg("tlc") = nb::none(),
      nb::arg("dtype") = "float32",
      nb::arg("include_derived_jac") = true, nb::arg("rs_nu") = 1500,
      nb::arg("rs_nv") = 1500, nb::arg("rs_corrected_d_p") = true);

  m.def(
      "eval_model_vjp",
      [extract_model_dims, parse_xcp](
          nb::handle id_or_name, nb::handle x_obj, nb::object c_obj,
          nb::object p_obj, nb::handle adj_dx_obj, nb::object drv_obj,
          nb::object lc_obj, bool want_x, bool want_c, bool want_p,
          bool want_lc, bool want_derived) -> nb::dict {
        int mid = 0, n_svar = 0, n_cvar = 0, n_parm = 0, def_modes = 1,
            n_lc = 0;
        std::vector<std::string> pnames;
        extract_model_dims(id_or_name, mid, n_svar, n_cvar, n_parm, def_modes,
                           n_lc, pnames);
        int nn = 0, nm = 1, eff_cv = n_cvar, eff_np = n_parm;
        std::vector<float> xv, cv, pv, drvv, lcv;
        parse_xcp(float{},
            mid, n_svar, n_cvar, n_parm, def_modes, n_lc, x_obj, c_obj, p_obj,
            drv_obj, lc_obj, nn, nm, xv, cv, pv, drvv, lcv, eff_cv, eff_np);
        std::vector<size_t> adj_sh;
        std::vector<float> adj_dx = to_float_vec(adj_dx_obj, &adj_sh);
        const bool ok_adj =
            (adj_sh.size() == 3 && adj_sh[0] == static_cast<size_t>(n_svar) &&
             adj_sh[1] == static_cast<size_t>(nn) &&
             adj_sh[2] == static_cast<size_t>(nm)) ||
            (adj_sh.size() == 2 && nm == 1 &&
             adj_sh[0] == static_cast<size_t>(n_svar) &&
             adj_sh[1] == static_cast<size_t>(nn));
        if (!ok_adj || adj_dx.size() != xv.size()) {
          throw std::invalid_argument("eval_model_vjp: adj_dx shape/size mismatch");
        }
        std::vector<float> ax, ac, alc;
        std::vector<double> ap, adrv;
        if (want_x) ax.assign(xv.size(), 0.0f);
        if (want_c) ac.assign(cv.size(), 0.0f);
        if (want_p) ap.assign(pv.size(), 0.0);
        if (want_lc && n_lc > 0 && !lcv.empty()) alc.assign(lcv.size(), 0.0f);
        if (want_derived && !drvv.empty()) adrv.assign(drvv.size(), 0.0);
        {
          nb::gil_scoped_release nogil;
          ad::eval_model_vjp(
              mid, nn, nm, n_svar, eff_cv, eff_np, n_lc, xv.data(),
              cv.empty() ? nullptr : cv.data(),
              pv.empty() ? nullptr : pv.data(),
              drvv.empty() ? nullptr : drvv.data(), drvv.size(),
              lcv.empty() ? nullptr : lcv.data(), adj_dx.data(),
              want_x ? ax.data() : nullptr, want_c ? ac.data() : nullptr,
              want_p ? ap.data() : nullptr,
              (want_lc && !alc.empty()) ? alc.data() : nullptr, &pnames,
              (want_derived && !adrv.empty()) ? adrv.data() : nullptr);
        }
        nb::dict out;
        if (want_x) {
          auto arr = make_owned_array<float>(
              {static_cast<size_t>(n_svar), static_cast<size_t>(nn),
               static_cast<size_t>(nm)});
          std::memcpy(arr.data(), ax.data(), ax.size() * sizeof(float));
          out["adj_x"] = arr;
        }
        if (want_c) {
          auto arr = make_owned_array<float>(
              {static_cast<size_t>(eff_cv), static_cast<size_t>(nn),
               static_cast<size_t>(nm)});
          if (!ac.empty()) {
            std::memcpy(arr.data(), ac.data(), ac.size() * sizeof(float));
          }
          out["adj_c"] = arr;
        }
        if (want_p) {
          auto arr = make_owned_array<double>(
              {static_cast<size_t>(nn), static_cast<size_t>(eff_np)});
          if (!ap.empty()) {
            std::memcpy(arr.data(), ap.data(), ap.size() * sizeof(double));
          }
          out["adj_p"] = arr;
        }
        if (want_lc && !alc.empty()) {
          auto arr = make_owned_array<float>(
              {static_cast<size_t>(n_lc), static_cast<size_t>(nn),
               static_cast<size_t>(nm)});
          std::memcpy(arr.data(), alc.data(), alc.size() * sizeof(float));
          out["adj_lc"] = arr;
        }
        if (want_derived && !adrv.empty()) {
          auto arr = make_owned_array<double>({adrv.size()});
          std::memcpy(arr.data(), adrv.data(), adrv.size() * sizeof(double));
          out["adj_derived"] = arr;
        }
        return out;
      },
      nb::arg("model"), nb::arg("x"), nb::arg("c") = nb::none(),
      nb::arg("params") = nb::none(), nb::arg("adj_dx"),
      nb::arg("derived") = nb::none(), nb::arg("lc") = nb::none(),
      nb::arg("want_x") = true, nb::arg("want_c") = true,
      nb::arg("want_p") = true, nb::arg("want_lc") = false,
      nb::arg("want_derived") = false);

  m.def(
      "eval_subnet_jvp",
      [](const CompiledNetwork &net, int subnet_idx, nb::handle x_obj,
                   nb::object c_obj, nb::object tx_obj, nb::object tc_obj,
                   nb::object tp_obj) {
        if (subnet_idx < 0 ||
            static_cast<size_t>(subnet_idx) >= net.subnets.size()) {
          throw std::out_of_range("eval_subnet_jvp: subnet_idx out of range");
        }
        const CompiledSubnet &sn =
            net.subnets[static_cast<size_t>(subnet_idx)];
        const size_t n_x = static_cast<size_t>(sn.n_svar) *
                           static_cast<size_t>(sn.n_nodes) *
                           static_cast<size_t>(sn.n_modes);
        const size_t n_c = static_cast<size_t>(sn.n_cvar) *
                           static_cast<size_t>(sn.n_nodes) *
                           static_cast<size_t>(sn.n_modes);
        std::vector<float> xv = to_float_vec(x_obj);
        if (xv.size() != n_x) {
          throw std::invalid_argument("eval_subnet_jvp: x size mismatch");
        }
        std::vector<float> cv =
            c_obj.is_none() ? std::vector<float>(n_c, 0.0f) : to_float_vec(c_obj);
        if (cv.size() != n_c) {
          throw std::invalid_argument("eval_subnet_jvp: c size mismatch");
        }
        std::vector<float> tx =
            tx_obj.is_none() ? std::vector<float>{} : to_float_vec(tx_obj);
        if (!tx_obj.is_none() && tx.size() != n_x) {
          throw std::invalid_argument("eval_subnet_jvp: tx size mismatch");
        }
        std::vector<float> tc =
            tc_obj.is_none() ? std::vector<float>{} : to_float_vec(tc_obj);
        if (!tc_obj.is_none() && tc.size() != n_c) {
          throw std::invalid_argument("eval_subnet_jvp: tc size mismatch");
        }
        std::vector<float> tp =
            tp_obj.is_none() ? std::vector<float>{} : to_float_vec(tp_obj);
        if (!tp.empty() && tp.size() == static_cast<size_t>(sn.n_parm)) {
          std::vector<float> bc(sn.params.size());
          for (int j = 0; j < sn.n_nodes; ++j) {
            std::memcpy(bc.data() + static_cast<size_t>(j) * sn.n_parm,
                        tp.data(), static_cast<size_t>(sn.n_parm) * sizeof(float));
          }
          tp = std::move(bc);
        }
        if (!tp_obj.is_none() && tp.size() != sn.params.size()) {
          throw std::invalid_argument("eval_subnet_jvp: tp size mismatch");
        }
        std::vector<float> lc_val, dlc_val;
        ad::eval_subnet_local_coupling_jvp(
            sn, xv.data(), tx.empty() ? nullptr : tx.data(),
            tp.empty() ? nullptr : tp.data(), lc_val, dlc_val);
        const std::vector<size_t> out_shape = {
            static_cast<size_t>(sn.n_svar), static_cast<size_t>(sn.n_nodes),
            static_cast<size_t>(sn.n_modes)};
        auto dx_arr = make_owned_array<float>(out_shape);
        auto tdx_arr = make_owned_array<float>(out_shape);
        {
          nb::gil_scoped_release nogil;
          ad::eval_model_jvp<float>(
              sn.model_id, sn.n_nodes, sn.n_modes, sn.n_svar, sn.n_cvar,
              sn.n_parm, sn.n_lc_channels, xv.data(),
              cv.empty() ? nullptr : cv.data(),
              sn.params.empty() ? nullptr : sn.params.data(),
              sn.derived_data.empty() ? nullptr : sn.derived_data.data(),
              sn.derived_data.size(),
              sn.has_local_coupling ? lc_val.data() : nullptr,
              tx.empty() ? nullptr : tx.data(),
              tc.empty() ? nullptr : tc.data(),
              tp.empty() ? nullptr : tp.data(), nullptr,
              sn.has_local_coupling ? dlc_val.data() : nullptr, dx_arr.data(),
              tdx_arr.data());
        }
        return nb::make_tuple(dx_arr, tdx_arr);
      },
      nb::arg("net"), nb::arg("subnet_idx"), nb::arg("x"),
      nb::arg("c") = nb::none(), nb::arg("tx") = nb::none(),
      nb::arg("tc") = nb::none(), nb::arg("tp") = nb::none());

  m.def(
      "recompute_reduced_set_derived",
      [](const std::string &model_name, nb::handle params_obj, int n_modes,
         int nu, int nv, bool corrected_d_p, bool with_jac) -> nb::object {
        if (n_modes <= 0 || n_modes > 1024 || nu <= 0 || nv <= 0 ||
            (nu % n_modes) != 0 || (nv % n_modes) != 0) {
          throw std::invalid_argument(
              "recompute_reduced_set_derived: invalid n_modes/nu/nv");
        }
        std::vector<double> p = to_double_vec(params_obj);
        if (model_name == "ReducedSetFitzHughNagumo") {
          if (p.size() != 8u) {
            throw std::invalid_argument(
                "ReducedSetFitzHughNagumo requires 8 params");
          }
          const size_t drv_sz = 3u * static_cast<size_t>(n_modes) *
                                    static_cast<size_t>(n_modes) +
                                6u * static_cast<size_t>(n_modes);
          if (!with_jac) {
            auto arr = make_owned_array<double>({drv_sz});
            ad::recompute_rsfhn_derived<double>(p.data(), n_modes, nu, nv,
                                                arr.data());
            return nb::cast(arr, nb::rv_policy::move);
          }
          using D8 = ad::Dual<double, 8>;
          std::vector<D8> pd(8u);
          for (size_t k = 0; k < 8u; ++k) {
            pd[k] = D8(p[k]);
            pd[k].dot[k] = 1.0;
          }
          std::vector<D8> dd(drv_sz);
          ad::recompute_rsfhn_derived<D8>(pd.data(), n_modes, nu, nv,
                                          dd.data());
          auto val = make_owned_array<double>({drv_sz});
          auto jac = make_owned_array<double>({drv_sz, size_t{8}});
          for (size_t i = 0; i < drv_sz; ++i) {
            val.data()[i] = dd[i].val;
            for (size_t k = 0; k < 8u; ++k) {
              jac.data()[i * 8u + k] = dd[i].dot[k];
            }
          }
          return nb::make_tuple(nb::cast(val, nb::rv_policy::move),
                                nb::cast(jac, nb::rv_policy::move));
        } else if (model_name == "ReducedSetHindmarshRose") {
          if (p.size() != 12u) {
            throw std::invalid_argument(
                "ReducedSetHindmarshRose requires 12 params");
          }
          const size_t drv_sz = 3u * static_cast<size_t>(n_modes) *
                                    static_cast<size_t>(n_modes) +
                                12u * static_cast<size_t>(n_modes);
          if (!with_jac) {
            auto arr = make_owned_array<double>({drv_sz});
            ad::recompute_rshr_derived<double>(p.data(), n_modes, nu, nv,
                                               corrected_d_p, arr.data());
            return nb::cast(arr, nb::rv_policy::move);
          }
          using D8 = ad::Dual<double, 8>;
          std::vector<D8> pd(12u);
          for (size_t i = 0; i < 12u; ++i) pd[i] = D8(p[i]);
          std::vector<D8> dd(drv_sz);
          auto val = make_owned_array<double>({drv_sz});
          auto jac = make_owned_array<double>({drv_sz, size_t{12}});
          for (size_t base = 0; base < 12u; base += 8u) {
            for (size_t i = 0; i < 12u; ++i) pd[i] = D8(p[i]);
            const size_t chunk = std::min<size_t>(8u, 12u - base);
            for (size_t q = 0; q < chunk; ++q) pd[base + q].dot[q] = 1.0;
            ad::recompute_rshr_derived<D8>(pd.data(), n_modes, nu, nv,
                                           corrected_d_p, dd.data());
            for (size_t i = 0; i < drv_sz; ++i) {
              if (base == 0u) val.data()[i] = dd[i].val;
              for (size_t q = 0; q < chunk; ++q) {
                jac.data()[i * 12u + base + q] = dd[i].dot[q];
              }
            }
          }
          return nb::make_tuple(nb::cast(val, nb::rv_policy::move),
                                nb::cast(jac, nb::rv_policy::move));
        }
        throw std::invalid_argument(
            "recompute_reduced_set_derived: unsupported model '" + model_name +
            "'");
      },
      nb::arg("model"), nb::arg("params"), nb::arg("n_modes") = 3,
      nb::arg("nu") = 1500, nb::arg("nv") = 1500, nb::arg("corrected_d_p") = true,
      nb::arg("with_jac") = false);

  m.def(
      "recompute_epileptor_codim3_arc",
      [](double mu1_start, double mu2_start, double nu_start, double mu1_stop,
         double mu2_stop, double nu_stop, bool with_jac) -> nb::object {
        if (!with_jac) {
          auto val = make_owned_array<double>({size_t{6}});
          ad::recompute_epileptor_codim3_arc<double>(
              mu1_start, mu2_start, nu_start, mu1_stop, mu2_stop, nu_stop,
              val.data());
          return nb::cast(val, nb::rv_policy::move);
        }
        using D8 = ad::Dual<double, 8>;
        D8 in[6] = {D8(mu1_start), D8(mu2_start), D8(nu_start),
                    D8(mu1_stop),  D8(mu2_stop),  D8(nu_stop)};
        for (int k = 0; k < 6; ++k) in[k].dot[k] = 1.0;
        D8 out[6];
        ad::recompute_epileptor_codim3_arc<D8>(in[0], in[1], in[2], in[3],
                                               in[4], in[5], out);
        auto val = make_owned_array<double>({size_t{6}});
        auto jac = make_owned_array<double>({size_t{6}, size_t{6}});
        for (int i = 0; i < 6; ++i) {
          val.data()[i] = out[i].val;
          for (int k = 0; k < 6; ++k) jac.data()[i * 6 + k] = out[i].dot[k];
        }
        return nb::make_tuple(nb::cast(val, nb::rv_policy::move),
                              nb::cast(jac, nb::rv_policy::move));
      },
      nb::arg("mu1_start"), nb::arg("mu2_start"), nb::arg("nu_start"),
      nb::arg("mu1_stop"), nb::arg("mu2_stop"), nb::arg("nu_stop"),
      nb::arg("with_jac") = false);

  // -------------------------------------------------------------------------
  // Bounded-Memory Reverse-Mode Adjoint Engine (M2 / M3)
  // -------------------------------------------------------------------------

  nb::class_<ProjFloatOverride>(m, "ProjFloatOverride")
      .def(
          "__init__",
          [](ProjFloatOverride *self, int proj_idx, nb::handle values) {
            ProjFloatOverride tmp;
            tmp.proj_idx = proj_idx;
            tmp.values = to_float_vec(values);
            new (self) ProjFloatOverride(std::move(tmp));
          },
          nb::arg("proj_idx") = 0, nb::arg("values") = nb::none())
      .def_rw("proj_idx", &ProjFloatOverride::proj_idx)
      .def_prop_rw(
          "values", [](const ProjFloatOverride &o) { return o.values; },
          [](ProjFloatOverride &o, nb::handle v) { o.values = to_float_vec(v); });

  nb::class_<SubnetFloatOverride>(m, "SubnetFloatOverride")
      .def(
          "__init__",
          [](SubnetFloatOverride *self, int subnet_idx, nb::handle values) {
            SubnetFloatOverride tmp;
            tmp.subnet_idx = subnet_idx;
            tmp.values = to_float_vec(values);
            new (self) SubnetFloatOverride(std::move(tmp));
          },
          nb::arg("subnet_idx") = 0, nb::arg("values") = nb::none())
      .def_rw("subnet_idx", &SubnetFloatOverride::subnet_idx)
      .def_prop_rw(
          "values", [](const SubnetFloatOverride &o) { return o.values; },
          [](SubnetFloatOverride &o, nb::handle v) { o.values = to_float_vec(v); });

  nb::class_<DerivedRecomputeSpec>(m, "DerivedRecomputeSpec")
      .def(
          "__init__",
          [](DerivedRecomputeSpec *self, int subnet_idx, int nu, int nv,
             bool corrected_d_p, bool has_codim3_arc, nb::object codim3_arc) {
            DerivedRecomputeSpec tmp;
            tmp.subnet_idx = subnet_idx;
            tmp.nu = nu;
            tmp.nv = nv;
            tmp.corrected_d_p = corrected_d_p;
            tmp.has_codim3_arc = has_codim3_arc;
            if (!codim3_arc.is_none()) {
              std::vector<double> av = to_double_vec(codim3_arc);
              if (av.size() != 6u) {
                throw std::invalid_argument(
                    "DerivedRecomputeSpec: codim3_arc must have length 6");
              }
              std::copy(av.begin(), av.end(), tmp.codim3_arc.begin());
            }
            new (self) DerivedRecomputeSpec(tmp);
          },
          nb::arg("subnet_idx") = 0, nb::arg("nu") = 0, nb::arg("nv") = 0,
          nb::arg("corrected_d_p") = false, nb::arg("has_codim3_arc") = false,
          nb::arg("codim3_arc") = nb::none())
      .def_rw("subnet_idx", &DerivedRecomputeSpec::subnet_idx)
      .def_rw("nu", &DerivedRecomputeSpec::nu)
      .def_rw("nv", &DerivedRecomputeSpec::nv)
      .def_rw("corrected_d_p", &DerivedRecomputeSpec::corrected_d_p)
      .def_rw("has_codim3_arc", &DerivedRecomputeSpec::has_codim3_arc)
      .def_rw("codim3_arc", &DerivedRecomputeSpec::codim3_arc);

  nb::class_<MonitorGainOverride>(m, "MonitorGainOverride")
      .def(
          "__init__",
          [](MonitorGainOverride *self, int monitor_idx, nb::handle gain) {
            MonitorGainOverride tmp;
            tmp.monitor_idx = monitor_idx;
            tmp.gain = to_float_vec(gain);
            new (self) MonitorGainOverride(std::move(tmp));
          },
          nb::arg("monitor_idx") = 0, nb::arg("gain") = nb::none())
      .def_rw("monitor_idx", &MonitorGainOverride::monitor_idx)
      .def_prop_rw(
          "gain", [](const MonitorGainOverride &o) { return o.gain; },
          [](MonitorGainOverride &o, nb::handle v) { o.gain = to_float_vec(v); });

  nb::class_<MonitorHrfOverride>(m, "MonitorHrfOverride")
      .def(
          "__init__",
          [](MonitorHrfOverride *self, int monitor_idx, nb::handle hrf_kernel) {
            MonitorHrfOverride tmp;
            tmp.monitor_idx = monitor_idx;
            tmp.hrf_kernel = to_double_vec(hrf_kernel);
            new (self) MonitorHrfOverride(std::move(tmp));
          },
          nb::arg("monitor_idx") = 0, nb::arg("hrf_kernel") = nb::none())
      .def_rw("monitor_idx", &MonitorHrfOverride::monitor_idx)
      .def_prop_rw(
          "hrf_kernel", [](const MonitorHrfOverride &o) { return o.hrf_kernel; },
          [](MonitorHrfOverride &o, nb::handle v) {
            o.hrf_kernel = to_double_vec(v);
          });

  nb::class_<MonitorBwOverride>(m, "MonitorBwOverride")
      .def(
          "__init__",
          [](MonitorBwOverride *self, int monitor_idx, nb::object params) {
            MonitorBwOverride tmp;
            tmp.monitor_idx = monitor_idx;
            if (!params.is_none()) {
              std::vector<double> pv = to_double_vec(params);
              if (pv.size() != 10u) {
                throw std::invalid_argument(
                    "MonitorBwOverride: params must have length 10");
              }
              std::copy(pv.begin(), pv.end(), tmp.params.begin());
              tmp.has_params = true;
            }
            new (self) MonitorBwOverride(tmp);
          },
          nb::arg("monitor_idx") = 0, nb::arg("params") = nb::none())
      .def_rw("monitor_idx", &MonitorBwOverride::monitor_idx)
      .def_rw("has_params", &MonitorBwOverride::has_params)
      .def_rw("params", &MonitorBwOverride::params);

  nb::class_<InitialHistoryOverride>(m, "InitialHistoryOverride")
      .def(nb::init<>())
      .def(
          "__init__",
          [](InitialHistoryOverride *self, int subnet_idx, nb::handle history,
             int t_hist, bool hist_is_cvars_only, bool classic_circular,
             int hist_n_nodes, uint64_t abs_step, uint64_t stim_step_init) {
            InitialHistoryOverride tmp;
            tmp.subnet_idx = subnet_idx;
            std::vector<size_t> sh;
            tmp.history = to_float_vec(history, &sh);
            if (t_hist == 0 && !sh.empty()) {
              tmp.t_hist = static_cast<int>(sh[0]);
            } else {
              tmp.t_hist = t_hist;
            }
            tmp.hist_is_cvars_only = hist_is_cvars_only;
            tmp.classic_circular = classic_circular;
            tmp.hist_n_nodes = hist_n_nodes;
            tmp.abs_step = abs_step;
            tmp.stim_step_init = stim_step_init;
            new (self) InitialHistoryOverride(std::move(tmp));
          },
          nb::arg("subnet_idx") = 0, nb::arg("history") = nb::none(),
          nb::arg("t_hist") = 0, nb::arg("hist_is_cvars_only") = true,
          nb::arg("classic_circular") = false, nb::arg("hist_n_nodes") = -1,
          nb::arg("abs_step") = uint64_t{0},
          nb::arg("stim_step_init") = uint64_t{0})
      .def_rw("subnet_idx", &InitialHistoryOverride::subnet_idx)
      .def_prop_rw(
          "history", [](const InitialHistoryOverride &o) { return o.history; },
          [](InitialHistoryOverride &o, nb::handle v) {
            o.history = to_float_vec(v);
          })
      .def_rw("t_hist", &InitialHistoryOverride::t_hist)
      .def_rw("hist_is_cvars_only", &InitialHistoryOverride::hist_is_cvars_only)
      .def_rw("classic_circular", &InitialHistoryOverride::classic_circular)
      .def_rw("hist_n_nodes", &InitialHistoryOverride::hist_n_nodes)
      .def_rw("abs_step", &InitialHistoryOverride::abs_step)
      .def_rw("stim_step_init", &InitialHistoryOverride::stim_step_init);

  nb::class_<AdjointMemoryEstimate>(m, "AdjointMemoryEstimate")
      .def_ro("effective_segment_length",
              &AdjointMemoryEstimate::effective_segment_length)
      .def_ro("effective_n_segments",
              &AdjointMemoryEstimate::effective_n_segments)
      .def_ro("effective_n_checkpoints",
              &AdjointMemoryEstimate::effective_n_checkpoints)
      .def_ro("live_bytes", &AdjointMemoryEstimate::live_bytes)
      .def_ro("obs_bytes", &AdjointMemoryEstimate::obs_bytes)
      .def_ro("tape_bytes", &AdjointMemoryEstimate::tape_bytes)
      .def_ro("chk_bytes", &AdjointMemoryEstimate::chk_bytes)
      .def_ro("min_bytes", &AdjointMemoryEstimate::min_bytes)
      .def_ro("total_bytes", &AdjointMemoryEstimate::total_bytes);

  nb::class_<AdjointConfig>(m, "AdjointConfig")
      .def(
          "__init__",
          [](AdjointConfig *self, int n_steps, int burn_in_steps,
             int segment_length, int max_checkpoints,
             size_t worker_scratch_budget_bytes, bool collect_outputs,
             bool collect_final_states, nb::object initial_states,
             nb::object overrides, nb::object proj_weight_overrides,
             nb::object proj_length_overrides, nb::object derived_recompute,
             nb::object monitor_gain_overrides, nb::object monitor_hrf_overrides,
             nb::object monitor_bw_overrides, bool want_grad_initial_states,
             bool want_grad_subnet_params, bool want_grad_coupling_params,
             bool want_grad_coupling_scale, bool want_grad_proj_weights,
             bool want_grad_proj_cv, bool want_grad_proj_lengths,
             bool want_grad_monitor_params, nb::object initial_histories,
             bool want_grad_stim_scales,
             nb::object neural_ode_weight_overrides,
             bool want_grad_neural_ode_weights) {
            AdjointConfig tmp;
            tmp.n_steps = n_steps;
            tmp.burn_in_steps = burn_in_steps;
            tmp.segment_length = segment_length;
            tmp.max_checkpoints = max_checkpoints;
            tmp.worker_scratch_budget_bytes = worker_scratch_budget_bytes;
            tmp.collect_outputs = collect_outputs;
            tmp.collect_final_states = collect_final_states;
            tmp.initial_states = to_float_vec_list(initial_states);
            tmp.initial_histories =
                to_obj_vec<InitialHistoryOverride>(initial_histories);
            tmp.overrides = to_obj_vec<SweepOverrideSpec>(overrides);
            tmp.proj_weight_overrides =
                to_obj_vec<ProjFloatOverride>(proj_weight_overrides);
            tmp.proj_length_overrides =
                to_obj_vec<ProjFloatOverride>(proj_length_overrides);
            tmp.neural_ode_weight_overrides =
                to_obj_vec<SubnetFloatOverride>(neural_ode_weight_overrides);
            tmp.derived_recompute =
                to_obj_vec<DerivedRecomputeSpec>(derived_recompute);
            tmp.monitor_gain_overrides =
                to_obj_vec<MonitorGainOverride>(monitor_gain_overrides);
            tmp.monitor_hrf_overrides =
                to_obj_vec<MonitorHrfOverride>(monitor_hrf_overrides);
            tmp.monitor_bw_overrides =
                to_obj_vec<MonitorBwOverride>(monitor_bw_overrides);
            tmp.want_grad_initial_states = want_grad_initial_states;
            tmp.want_grad_subnet_params = want_grad_subnet_params;
            tmp.want_grad_neural_ode_weights = want_grad_neural_ode_weights;
            tmp.want_grad_coupling_params = want_grad_coupling_params;
            tmp.want_grad_coupling_scale = want_grad_coupling_scale;
            tmp.want_grad_proj_weights = want_grad_proj_weights;
            tmp.want_grad_proj_cv = want_grad_proj_cv;
            tmp.want_grad_proj_lengths = want_grad_proj_lengths;
            tmp.want_grad_monitor_params = want_grad_monitor_params;
            tmp.want_grad_stim_scales = want_grad_stim_scales;
            new (self) AdjointConfig(std::move(tmp));
          },
          nb::arg("n_steps") = 0, nb::arg("burn_in_steps") = 0,
          nb::arg("segment_length") = 64, nb::arg("max_checkpoints") = 0,
          nb::arg("worker_scratch_budget_bytes") =
              size_t{256ULL * 1024ULL * 1024ULL},
          nb::arg("collect_outputs") = true,
          nb::arg("collect_final_states") = true,
          nb::arg("initial_states") = nb::none(),
          nb::arg("overrides") = nb::none(),
          nb::arg("proj_weight_overrides") = nb::none(),
          nb::arg("proj_length_overrides") = nb::none(),
          nb::arg("derived_recompute") = nb::none(),
          nb::arg("monitor_gain_overrides") = nb::none(),
          nb::arg("monitor_hrf_overrides") = nb::none(),
          nb::arg("monitor_bw_overrides") = nb::none(),
          nb::arg("want_grad_initial_states") = true,
          nb::arg("want_grad_subnet_params") = true,
          nb::arg("want_grad_coupling_params") = true,
          nb::arg("want_grad_coupling_scale") = true,
          nb::arg("want_grad_proj_weights") = true,
          nb::arg("want_grad_proj_cv") = true,
          nb::arg("want_grad_proj_lengths") = true,
          nb::arg("want_grad_monitor_params") = true,
          nb::arg("initial_histories") = nb::none(),
          nb::arg("want_grad_stim_scales") = true,
          nb::arg("neural_ode_weight_overrides") = nb::none(),
          nb::arg("want_grad_neural_ode_weights") = true)
      .def_rw("n_steps", &AdjointConfig::n_steps)
      .def_rw("burn_in_steps", &AdjointConfig::burn_in_steps)
      .def_rw("segment_length", &AdjointConfig::segment_length)
      .def_rw("max_checkpoints", &AdjointConfig::max_checkpoints)
      .def_rw("worker_scratch_budget_bytes",
              &AdjointConfig::worker_scratch_budget_bytes)
      .def_rw("collect_outputs", &AdjointConfig::collect_outputs)
      .def_rw("collect_final_states", &AdjointConfig::collect_final_states)
      .def_prop_rw(
          "initial_states",
          [](const AdjointConfig &c) { return c.initial_states; },
          [](AdjointConfig &c, nb::handle v) {
            c.initial_states = to_float_vec_list(v);
          })
      .def_prop_rw(
          "initial_histories",
          [](const AdjointConfig &c) { return c.initial_histories; },
          [](AdjointConfig &c, nb::handle v) {
            c.initial_histories = to_obj_vec<InitialHistoryOverride>(v);
          })
      .def_prop_rw(
          "overrides", [](const AdjointConfig &c) { return c.overrides; },
          [](AdjointConfig &c, nb::handle v) {
            c.overrides = to_obj_vec<SweepOverrideSpec>(v);
          })
      .def_prop_rw(
          "proj_weight_overrides",
          [](const AdjointConfig &c) { return c.proj_weight_overrides; },
          [](AdjointConfig &c, nb::handle v) {
            c.proj_weight_overrides = to_obj_vec<ProjFloatOverride>(v);
          })
      .def_prop_rw(
          "proj_length_overrides",
          [](const AdjointConfig &c) { return c.proj_length_overrides; },
          [](AdjointConfig &c, nb::handle v) {
            c.proj_length_overrides = to_obj_vec<ProjFloatOverride>(v);
          })
      .def_prop_rw(
          "neural_ode_weight_overrides",
          [](const AdjointConfig &c) { return c.neural_ode_weight_overrides; },
          [](AdjointConfig &c, nb::handle v) {
            c.neural_ode_weight_overrides =
                to_obj_vec<SubnetFloatOverride>(v);
          })
      .def_prop_rw(
          "derived_recompute",
          [](const AdjointConfig &c) { return c.derived_recompute; },
          [](AdjointConfig &c, nb::handle v) {
            c.derived_recompute = to_obj_vec<DerivedRecomputeSpec>(v);
          })
      .def_prop_rw(
          "monitor_gain_overrides",
          [](const AdjointConfig &c) { return c.monitor_gain_overrides; },
          [](AdjointConfig &c, nb::handle v) {
            c.monitor_gain_overrides = to_obj_vec<MonitorGainOverride>(v);
          })
      .def_prop_rw(
          "monitor_hrf_overrides",
          [](const AdjointConfig &c) { return c.monitor_hrf_overrides; },
          [](AdjointConfig &c, nb::handle v) {
            c.monitor_hrf_overrides = to_obj_vec<MonitorHrfOverride>(v);
          })
      .def_prop_rw(
          "monitor_bw_overrides",
          [](const AdjointConfig &c) { return c.monitor_bw_overrides; },
          [](AdjointConfig &c, nb::handle v) {
            c.monitor_bw_overrides = to_obj_vec<MonitorBwOverride>(v);
          })
      .def_rw("want_grad_initial_states",
              &AdjointConfig::want_grad_initial_states)
      .def_rw("want_grad_subnet_params",
              &AdjointConfig::want_grad_subnet_params)
      .def_rw("want_grad_neural_ode_weights",
              &AdjointConfig::want_grad_neural_ode_weights)
      .def_rw("want_grad_coupling_params",
              &AdjointConfig::want_grad_coupling_params)
      .def_rw("want_grad_coupling_scale",
              &AdjointConfig::want_grad_coupling_scale)
      .def_rw("want_grad_proj_weights", &AdjointConfig::want_grad_proj_weights)
      .def_rw("want_grad_proj_cv", &AdjointConfig::want_grad_proj_cv)
      .def_rw("want_grad_proj_lengths", &AdjointConfig::want_grad_proj_lengths)
      .def_rw("want_grad_monitor_params",
              &AdjointConfig::want_grad_monitor_params)
      .def_rw("want_grad_stim_scales", &AdjointConfig::want_grad_stim_scales);

  auto f64_vec_to_arr = [](const std::vector<double> &v) {
    auto a = make_owned_array<double>({v.size()});
    if (!v.empty()) std::memcpy(a.data(), v.data(), v.size() * sizeof(double));
    return nb::cast(a, nb::rv_policy::move);
  };
  auto f64_vec_list_to_py = [f64_vec_to_arr](const std::vector<std::vector<double>> &vs) {
    nb::list out;
    for (const auto &v : vs) out.append(f64_vec_to_arr(v));
    return out;
  };

  nb::class_<AdjointResult>(m, "AdjointResult")
      .def_ro("loss", &AdjointResult::loss)
      .def_prop_ro("outputs",
                   [](const AdjointResult &r) {
                     return drain_to_py(std::vector<DrainOutput>(r.outputs));
                   })
      .def_prop_ro("final_states",
                   [](const AdjointResult &r) {
                     nb::list out;
                     for (size_t s = 0; s < r.final_states.size(); ++s) {
                       const auto &v = r.final_states[s];
                       if (s < r.subnet_state_shapes.size()) {
                         const auto &sh = r.subnet_state_shapes[s];
                         auto a = make_owned_array<float>(
                             {static_cast<size_t>(sh[0]),
                              static_cast<size_t>(sh[1]),
                              static_cast<size_t>(sh[2])});
                         if (!v.empty()) {
                           std::memcpy(a.data(), v.data(), v.size() * sizeof(float));
                         }
                         out.append(nb::cast(a, nb::rv_policy::move));
                       } else {
                         auto a = make_owned_array<float>({v.size()});
                         if (!v.empty()) {
                           std::memcpy(a.data(), v.data(), v.size() * sizeof(float));
                         }
                         out.append(nb::cast(a, nb::rv_policy::move));
                       }
                     }
                     return out;
                   })
      .def_prop_ro("grad_initial_states",
                   [](const AdjointResult &r) {
                     nb::list out;
                     for (size_t s = 0; s < r.grad_initial_states.size(); ++s) {
                       const auto &v = r.grad_initial_states[s];
                       if (s < r.subnet_state_shapes.size()) {
                         const auto &sh = r.subnet_state_shapes[s];
                         auto a = make_owned_array<double>(
                             {static_cast<size_t>(sh[0]),
                              static_cast<size_t>(sh[1]),
                              static_cast<size_t>(sh[2])});
                         if (!v.empty()) {
                           std::memcpy(a.data(), v.data(), v.size() * sizeof(double));
                         }
                         out.append(nb::cast(a, nb::rv_policy::move));
                       } else {
                         auto a = make_owned_array<double>({v.size()});
                         if (!v.empty()) {
                           std::memcpy(a.data(), v.data(), v.size() * sizeof(double));
                         }
                         out.append(nb::cast(a, nb::rv_policy::move));
                       }
                     }
                     return out;
                   })
      .def_prop_ro("grad_subnet_params",
                   [](const AdjointResult &r) {
                     nb::list out;
                     for (size_t s = 0; s < r.grad_subnet_params.size(); ++s) {
                       const auto &v = r.grad_subnet_params[s];
                       if (s < r.subnet_parm_shapes.size()) {
                         const auto &sh = r.subnet_parm_shapes[s];
                         auto a = make_owned_array<double>(
                             {static_cast<size_t>(sh[0]),
                              static_cast<size_t>(sh[1])});
                         if (!v.empty()) {
                           std::memcpy(a.data(), v.data(), v.size() * sizeof(double));
                         }
                         out.append(nb::cast(a, nb::rv_policy::move));
                       } else {
                         auto a = make_owned_array<double>({v.size()});
                         if (!v.empty()) {
                           std::memcpy(a.data(), v.data(), v.size() * sizeof(double));
                         }
                         out.append(nb::cast(a, nb::rv_policy::move));
                       }
                     }
                     return out;
                   })
      .def_prop_ro("grad_subnet_derived",
                   [f64_vec_list_to_py](const AdjointResult &r) {
                     return f64_vec_list_to_py(r.grad_subnet_derived);
                   })
      .def_prop_ro("grad_neural_ode_weights",
                   [f64_vec_list_to_py](const AdjointResult &r) {
                     return f64_vec_list_to_py(r.grad_neural_ode_weights);
                   })
      .def_ro("grad_codim3_arcs", &AdjointResult::grad_codim3_arcs)
      .def_prop_ro("grad_coupling_params",
                   [f64_vec_list_to_py](const AdjointResult &r) {
                     return f64_vec_list_to_py(r.grad_coupling_params);
                   })
      .def_prop_ro("grad_coupling_scale",
                   [f64_vec_to_arr](const AdjointResult &r) {
                     return f64_vec_to_arr(r.grad_coupling_scale);
                   })
      .def_prop_ro("grad_proj_weights",
                   [f64_vec_list_to_py](const AdjointResult &r) {
                     return f64_vec_list_to_py(r.grad_proj_weights);
                   })
      .def_prop_ro("grad_proj_cv",
                   [f64_vec_to_arr](const AdjointResult &r) {
                     return f64_vec_to_arr(r.grad_proj_cv);
                   })
      .def_prop_ro("grad_proj_lengths",
                   [f64_vec_list_to_py](const AdjointResult &r) {
                     return f64_vec_list_to_py(r.grad_proj_lengths);
                   })
      .def_prop_ro("grad_stim_scales",
                   [f64_vec_list_to_py](const AdjointResult &r) {
                     return f64_vec_list_to_py(r.grad_stim_scales);
                   })
      .def_prop_ro("grad_monitor_gain",
                   [](const AdjointResult &r) {
                     nb::list out;
                     for (size_t m = 0; m < r.grad_monitor_gain.size(); ++m) {
                       const auto &v = r.grad_monitor_gain[m];
                       if (m < r.monitor_gain_shapes.size() && !v.empty()) {
                         const auto &sh = r.monitor_gain_shapes[m];
                         auto a = make_owned_array<double>(
                             {static_cast<size_t>(sh[0]),
                              static_cast<size_t>(sh[1])});
                         std::memcpy(a.data(), v.data(), v.size() * sizeof(double));
                         out.append(nb::cast(a, nb::rv_policy::move));
                       } else {
                         auto a = make_owned_array<double>({v.size()});
                         if (!v.empty()) {
                           std::memcpy(a.data(), v.data(), v.size() * sizeof(double));
                         }
                         out.append(nb::cast(a, nb::rv_policy::move));
                       }
                     }
                     return out;
                   })
      .def_prop_ro("grad_monitor_hrf",
                   [f64_vec_list_to_py](const AdjointResult &r) {
                     return f64_vec_list_to_py(r.grad_monitor_hrf);
                   })
      .def_prop_ro("grad_monitor_bw_params",
                   [f64_vec_list_to_py](const AdjointResult &r) {
                     return f64_vec_list_to_py(r.grad_monitor_bw_params);
                   })
      .def_ro("effective_segment_length", &AdjointResult::effective_segment_length)
      .def_ro("effective_n_segments", &AdjointResult::effective_n_segments)
      .def_ro("effective_n_checkpoints", &AdjointResult::effective_n_checkpoints)
      .def_ro("estimated_live_bytes", &AdjointResult::estimated_live_bytes)
      .def_ro("estimated_obs_bytes", &AdjointResult::estimated_obs_bytes)
      .def_ro("estimated_segment_tape_bytes",
              &AdjointResult::estimated_segment_tape_bytes)
      .def_ro("estimated_checkpoint_slot_bytes",
              &AdjointResult::estimated_checkpoint_slot_bytes)
      .def_ro("estimated_total_bytes", &AdjointResult::estimated_total_bytes)
      .def_ro("forward_steps_executed", &AdjointResult::forward_steps_executed)
      .def_ro("recompute_steps_executed", &AdjointResult::recompute_steps_executed)
      .def_ro("tape_replay_steps_executed",
              &AdjointResult::tape_replay_steps_executed)
      .def_ro("reverse_steps_executed", &AdjointResult::reverse_steps_executed);

  nb::class_<AdjointRunner>(m, "AdjointRunner")
      .def(nb::init<std::shared_ptr<const CompiledNetwork>,
                    std::shared_ptr<const MonitorPlan>, AdjointConfig>(),
           nb::arg("net"), nb::arg("plan") = nb::none(),
           nb::arg("config") = AdjointConfig{})
      .def_static("estimate_memory_bytes", &AdjointRunner::estimate_memory_bytes,
                  nb::arg("net"), nb::arg("plan") = nb::none(),
                  nb::arg("config") = AdjointConfig{})
      .def("reset_with_config", &AdjointRunner::reset_with_config,
           nb::arg("config"))
      .def_prop_ro("workspace_realloc_count",
                   &AdjointRunner::workspace_realloc_count)
      .def("forward",
           [](AdjointRunner &self) -> AdjointResult {
             auto check_sig = []() {
               nb::gil_scoped_acquire gil;
               if (PyErr_CheckSignals() != 0) throw nb::python_error();
             };
             nb::gil_scoped_release nogil;
             return self.forward(check_sig);
           })
      .def("backward_from_forward",
           [](AdjointRunner &self, nb::object final_state_cotangents,
              nb::object monitor_cotangents) -> AdjointResult {
             auto fsc = to_float_vec_list(final_state_cotangents);
             auto mc = to_float_vec_list(monitor_cotangents);
             auto check_sig = []() {
               nb::gil_scoped_acquire gil;
               if (PyErr_CheckSignals() != 0) throw nb::python_error();
             };
             nb::gil_scoped_release nogil;
             return self.backward_from_forward(fsc, mc, check_sig);
           },
           nb::arg("final_state_cotangents") = nb::none(),
           nb::arg("monitor_cotangents") = nb::none())
      .def("run_adjoint",
           [](AdjointRunner &self, nb::object final_state_cotangents,
              nb::object monitor_cotangents) -> AdjointResult {
             auto fsc = to_float_vec_list(final_state_cotangents);
             auto mc = to_float_vec_list(monitor_cotangents);
             auto check_sig = []() {
               nb::gil_scoped_acquire gil;
               if (PyErr_CheckSignals() != 0) throw nb::python_error();
             };
             nb::gil_scoped_release nogil;
             return self.run_adjoint(fsc, mc, check_sig);
           },
           nb::arg("final_state_cotangents") = nb::none(),
           nb::arg("monitor_cotangents") = nb::none());

  m.def(
      "run_adjoint",
      [](std::shared_ptr<const CompiledNetwork> net,
         std::shared_ptr<const MonitorPlan> plan, AdjointConfig config,
         nb::object final_state_cotangents,
         nb::object monitor_cotangents) -> AdjointResult {
        auto fsc = to_float_vec_list(final_state_cotangents);
        auto mc = to_float_vec_list(monitor_cotangents);
        auto check_sig = []() {
          nb::gil_scoped_acquire gil;
          if (PyErr_CheckSignals() != 0) throw nb::python_error();
        };
        nb::gil_scoped_release nogil;
        return run_adjoint(std::move(net), std::move(plan), std::move(config),
                           fsc, mc, check_sig);
      },
      nb::arg("net"), nb::arg("plan") = nb::none(),
      nb::arg("config") = AdjointConfig{},
      nb::arg("final_state_cotangents") = nb::none(),
      nb::arg("monitor_cotangents") = nb::none());


  if (nb::hasattr(m_ir, "NetworkSession")) {
    nb::object ns_cls = m_ir.attr("NetworkSession");
    nb::cpp_function_def(
        [](tvb::ir::NetworkSession &sess, const tvb::ir::AdjointConfig &cfg,
           const std::vector<std::vector<float>> &f_cots,
           const std::vector<std::vector<float>> &m_cots) {
          nb::gil_scoped_release release;
          return tvb::fit::adjoint_grad(sess, cfg, f_cots, m_cots);
        },
        nb::scope(ns_cls), nb::name("adjoint_grad"), nb::is_method(),
        nb::arg("cfg"),
        nb::arg("final_state_cots") = std::vector<std::vector<float>>{},
        nb::arg("mon_cots") = std::vector<std::vector<float>>{});
  }
  // Standalone NeuralODE forward, VJP, and Dual Jacobian entry points on `_cpp.ir`
  m.def(
      "eval_neural_ode_dfun",
      [](const NeuralOdeSpec &spec,
         nb::ndarray<nb::numpy, const float, nb::ndim<3>, nb::c_contig> x,
         nb::object c_obj, nb::object params_obj, nb::object lc_obj) {
        CompiledNeuralOde cnode = compile_neural_ode_spec(spec);
        const size_t sv = checked_int_cast<size_t>(cnode.desc.n_svar);
        const size_t cv = checked_int_cast<size_t>(cnode.desc.n_cvar);
        const size_t nlc = checked_int_cast<size_t>(cnode.desc.n_lc);
        const size_t np = checked_int_cast<size_t>(cnode.desc.n_parm);
        if (x.shape(0) != sv || x.shape(1) == 0u || x.shape(2) == 0u) {
          throw std::invalid_argument(
              "eval_neural_ode_dfun: x must have shape (n_svar, n_node>=1, n_modes>=1)");
        }
        const int n_node = checked_int_cast<int>(x.shape(1));
        const int n_modes = checked_int_cast<int>(x.shape(2));
        const size_t nm =
            checked_mul_size(x.shape(1), x.shape(2), "eval_neural_ode_dfun");

        std::vector<float> c_vec;
        if (cv > 0u && !c_obj.is_none()) {
          c_vec = to_float_vec(c_obj);
          const size_t expected_c =
              checked_mul_size(cv, nm, "eval_neural_ode_dfun");
          if (c_vec.size() != expected_c) {
            throw std::invalid_argument(
                "eval_neural_ode_dfun: c size mismatch");
          }
        }
        std::vector<float> p_vec;
        if (np > 0u && !params_obj.is_none()) {
          p_vec = to_float_vec(params_obj);
          const size_t expected_p = checked_mul_size(
              static_cast<size_t>(n_node), np, "eval_neural_ode_dfun");
          if (p_vec.size() == np) {
            std::vector<float> p_full(expected_p);
            for (int j = 0; j < n_node; ++j) {
              std::copy(p_vec.begin(), p_vec.end(),
                        p_full.begin() + static_cast<ptrdiff_t>(j) *
                                             static_cast<ptrdiff_t>(np));
            }
            p_vec = std::move(p_full);
          } else if (p_vec.size() != expected_p) {
            throw std::invalid_argument(
                "eval_neural_ode_dfun: params size mismatch");
          }
        }
        std::vector<float> lc_vec;
        if (nlc > 0u && !lc_obj.is_none()) {
          lc_vec = to_float_vec(lc_obj);
          const size_t expected_lc =
              checked_mul_size(nlc, nm, "eval_neural_ode_dfun");
          if (lc_vec.size() != expected_lc) {
            throw std::invalid_argument(
                "eval_neural_ode_dfun: lc size mismatch");
          }
        }

        auto dx = make_owned_array<float>({sv, x.shape(1), x.shape(2)});
        const float *x_ptr = x.data();
        float *dx_ptr = dx.data();
        {
          nb::gil_scoped_release nogil;
          ::tvb::eval_neural_ode_dfun<1>(
              &cnode.desc, cnode.weights.data(), n_node, n_modes, x_ptr,
              c_vec.empty() ? nullptr : c_vec.data(),
              p_vec.empty() ? nullptr : p_vec.data(),
              lc_vec.empty() ? nullptr : lc_vec.data(), dx_ptr);
        }
        return nb::cast(dx, nb::rv_policy::move);
      },
      nb::arg("spec"), nb::arg("x"), nb::arg("c") = nb::none(),
      nb::arg("params") = nb::none(), nb::arg("lc") = nb::none());

  m.def(
      "eval_neural_ode_vjp",
      [](const NeuralOdeSpec &spec,
         nb::ndarray<nb::numpy, const float, nb::ndim<3>, nb::c_contig> x,
         nb::ndarray<nb::numpy, const float, nb::ndim<3>, nb::c_contig> adj_dx,
         nb::object c_obj, nb::object params_obj, nb::object lc_obj) {
        CompiledNeuralOde cnode = compile_neural_ode_spec(spec);
        const size_t sv = checked_int_cast<size_t>(cnode.desc.n_svar);
        const size_t cv = checked_int_cast<size_t>(cnode.desc.n_cvar);
        const size_t nlc = checked_int_cast<size_t>(cnode.desc.n_lc);
        const size_t np = checked_int_cast<size_t>(cnode.desc.n_parm);
        if (x.shape(0) != sv || x.shape(1) == 0u || x.shape(2) == 0u) {
          throw std::invalid_argument(
              "eval_neural_ode_vjp: x must have shape (n_svar, n_node>=1, n_modes>=1)");
        }
        if (adj_dx.shape(0) != sv || adj_dx.shape(1) != x.shape(1) ||
            adj_dx.shape(2) != x.shape(2)) {
          throw std::invalid_argument(
              "eval_neural_ode_vjp: adj_dx shape must match x");
        }
        const int n_node = checked_int_cast<int>(x.shape(1));
        const int n_modes = checked_int_cast<int>(x.shape(2));
        const size_t nm =
            checked_mul_size(x.shape(1), x.shape(2), "eval_neural_ode_vjp");

        std::vector<float> c_vec;
        if (cv > 0u && !c_obj.is_none()) {
          c_vec = to_float_vec(c_obj);
          const size_t expected_c =
              checked_mul_size(cv, nm, "eval_neural_ode_vjp");
          if (c_vec.size() != expected_c) {
            throw std::invalid_argument("eval_neural_ode_vjp: c size mismatch");
          }
        }
        std::vector<float> p_vec;
        if (np > 0u && !params_obj.is_none()) {
          p_vec = to_float_vec(params_obj);
          const size_t expected_p = checked_mul_size(
              static_cast<size_t>(n_node), np, "eval_neural_ode_vjp");
          if (p_vec.size() == np) {
            std::vector<float> p_full(expected_p);
            for (int j = 0; j < n_node; ++j) {
              std::copy(p_vec.begin(), p_vec.end(),
                        p_full.begin() + static_cast<ptrdiff_t>(j) *
                                             static_cast<ptrdiff_t>(np));
            }
            p_vec = std::move(p_full);
          } else if (p_vec.size() != expected_p) {
            throw std::invalid_argument(
                "eval_neural_ode_vjp: params size mismatch");
          }
        }
        std::vector<float> lc_vec;
        if (nlc > 0u && !lc_obj.is_none()) {
          lc_vec = to_float_vec(lc_obj);
          const size_t expected_lc =
              checked_mul_size(nlc, nm, "eval_neural_ode_vjp");
          if (lc_vec.size() != expected_lc) {
            throw std::invalid_argument(
                "eval_neural_ode_vjp: lc size mismatch");
          }
        }

        auto adj_x = make_owned_array<float>({sv, x.shape(1), x.shape(2)});
        auto adj_c = make_owned_array<float>({cv, x.shape(1), x.shape(2)});
        auto adj_p = make_owned_array<double>({x.shape(1), np});
        auto adj_lc = make_owned_array<float>({nlc, x.shape(1), x.shape(2)});
        auto adj_w = make_owned_array<double>({cnode.weights.size()});

        const float *x_ptr = x.data();
        const float *adj_dx_ptr = adj_dx.data();
        float *adj_x_ptr = adj_x.data();
        float *adj_c_ptr = cv > 0u ? adj_c.data() : nullptr;
        double *adj_p_ptr = np > 0u ? adj_p.data() : nullptr;
        float *adj_lc_ptr = nlc > 0u ? adj_lc.data() : nullptr;
        double *adj_w_ptr = adj_w.data();
        {
          nb::gil_scoped_release nogil;
          ::tvb::neural_ode_vjp(
              &cnode.desc, cnode.weights.data(), n_node, n_modes, x_ptr,
              c_vec.empty() ? nullptr : c_vec.data(),
              p_vec.empty() ? nullptr : p_vec.data(),
              lc_vec.empty() ? nullptr : lc_vec.data(), adj_dx_ptr,
              adj_x_ptr, adj_c_ptr, adj_p_ptr, adj_lc_ptr, adj_w_ptr);
        }

        nb::dict out;
        out["adj_x"] = nb::cast(adj_x, nb::rv_policy::move);
        out["adj_c"] = nb::cast(adj_c, nb::rv_policy::move);
        out["adj_p"] = nb::cast(adj_p, nb::rv_policy::move);
        out["adj_lc"] = nb::cast(adj_lc, nb::rv_policy::move);
        out["adj_weights"] = nb::cast(adj_w, nb::rv_policy::move);
        return out;
      },
      nb::arg("spec"), nb::arg("x"), nb::arg("adj_dx"),
      nb::arg("c") = nb::none(), nb::arg("params") = nb::none(),
      nb::arg("lc") = nb::none());

  m.def(
      "eval_neural_ode_jacobian",
      [](const NeuralOdeSpec &spec, nb::handle x_h, nb::object c_obj,
         nb::object params_obj, nb::object lc_obj, const std::string &wrt,
         const std::string &dtype) {
        CompiledNeuralOde cnode = compile_neural_ode_spec(spec);
        const bool want_x = (wrt == "state" || wrt == "all");
        const bool want_c = (wrt == "coupling" || wrt == "all");
        const bool want_p = (wrt == "params" || wrt == "all");
        const bool want_lc = (wrt == "local_coupling" || wrt == "all");
        if (!want_x && !want_c && !want_p && !want_lc) {
          throw std::invalid_argument(
              "eval_neural_ode_jacobian: wrt must be 'state', 'coupling', 'params', 'local_coupling', or 'all'");
        }
        const bool use_f64 = (dtype == "float64");
        if (!use_f64 && dtype != "float32") {
          throw std::invalid_argument(
              "eval_neural_ode_jacobian: dtype must be 'float32' or 'float64'");
        }

        const size_t sv = checked_int_cast<size_t>(cnode.desc.n_svar);
        const size_t cv = checked_int_cast<size_t>(cnode.desc.n_cvar);
        const size_t nlc = checked_int_cast<size_t>(cnode.desc.n_lc);
        const size_t np = checked_int_cast<size_t>(cnode.desc.n_parm);

        auto run_typed = [&](auto tag) -> nb::dict {
          using S = decltype(tag);
          std::vector<size_t> x_shape_tup;
          std::vector<S> xv = to_fp_vec<S>(x_h, &x_shape_tup);
          if (x_shape_tup.size() != 3u || x_shape_tup[0] != sv ||
              x_shape_tup[1] == 0u || x_shape_tup[2] == 0u) {
            throw std::invalid_argument(
                "eval_neural_ode_jacobian: x must have shape (n_svar, n_node>=1, n_modes>=1)");
          }
          const int n_node = checked_int_cast<int>(x_shape_tup[1]);
          const int n_modes = checked_int_cast<int>(x_shape_tup[2]);
          const size_t nm = checked_mul_size(x_shape_tup[1], x_shape_tup[2],
                                             "eval_neural_ode_jacobian");
          const size_t expected_x =
              checked_mul_size(sv, nm, "eval_neural_ode_jacobian");
          if (xv.size() != expected_x) {
            throw std::invalid_argument(
                "eval_neural_ode_jacobian: x size mismatch");
          }
          std::vector<S> cv_vec, pv_vec, lcv_vec;
          if (cv > 0u && !c_obj.is_none()) {
            cv_vec = to_fp_vec<S>(c_obj);
            const size_t expected_c =
                checked_mul_size(cv, nm, "eval_neural_ode_jacobian");
            if (cv_vec.size() != expected_c) {
              throw std::invalid_argument(
                  "eval_neural_ode_jacobian: c size mismatch");
            }
          }
          if (np > 0u && !params_obj.is_none()) {
            pv_vec = to_fp_vec<S>(params_obj);
            const size_t expected_p = checked_mul_size(
                static_cast<size_t>(n_node), np, "eval_neural_ode_jacobian");
            if (pv_vec.size() == np) {
              std::vector<S> pf(expected_p);
              for (int j = 0; j < n_node; ++j) {
                std::copy(pv_vec.begin(), pv_vec.end(),
                          pf.begin() + static_cast<ptrdiff_t>(j) *
                                           static_cast<ptrdiff_t>(np));
              }
              pv_vec = std::move(pf);
            } else if (pv_vec.size() != expected_p) {
              throw std::invalid_argument(
                  "eval_neural_ode_jacobian: params size mismatch");
            }
          }
          if (nlc > 0u && !lc_obj.is_none()) {
            lcv_vec = to_fp_vec<S>(lc_obj);
            const size_t expected_lc =
                checked_mul_size(nlc, nm, "eval_neural_ode_jacobian");
            if (lcv_vec.size() != expected_lc) {
              throw std::invalid_argument(
                  "eval_neural_ode_jacobian: lc size mismatch");
            }
          }

          ad::ModelJacobianResult<S> res;
          {
            nb::gil_scoped_release nogil;
            res = ad::eval_neural_ode_jacobian<S>(
                cnode, n_node, n_modes, xv.data(),
                cv_vec.empty() ? nullptr : cv_vec.data(),
                pv_vec.empty() ? nullptr : pv_vec.data(),
                lcv_vec.empty() ? nullptr : lcv_vec.data(), want_x, want_c,
                want_p, want_lc);
          }

          auto pack = [](const std::vector<S> &v,
                         const std::vector<size_t> &sh) {
            auto a = make_owned_array<S>(sh);
            if (v.size() != static_cast<size_t>(a.size())) {
              throw std::runtime_error(
                  "eval_neural_ode_jacobian: output size mismatch");
            }
            if (!v.empty()) std::memcpy(a.data(), v.data(), v.size() * sizeof(S));
            return nb::cast(a, nb::rv_policy::move);
          };
          nb::dict d;
          d["dx"] = pack(res.dx, {sv, x_shape_tup[1], x_shape_tup[2]});
          if (want_x) d["J_x"] = pack(res.J_x, {x_shape_tup[1], x_shape_tup[2], sv, sv});
          if (want_c) d["J_c"] = pack(res.J_c, {x_shape_tup[1], x_shape_tup[2], sv, cv});
          if (want_p) d["J_p"] = pack(res.J_p, {x_shape_tup[1], x_shape_tup[2], sv, np});
          if (want_lc) d["J_lc"] = pack(res.J_lc, {x_shape_tup[1], x_shape_tup[2], sv, nlc});
          return d;
        };

        if (use_f64) return run_typed(double{});
        return run_typed(float{});
      },
      nb::arg("spec"), nb::arg("x"), nb::arg("c") = nb::none(),
      nb::arg("params") = nb::none(), nb::arg("lc") = nb::none(),
      nb::arg("wrt") = "state", nb::arg("dtype") = "float64");
}

}  // namespace tvb::ir
