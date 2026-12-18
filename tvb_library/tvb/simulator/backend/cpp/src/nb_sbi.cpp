// Nanobind bindings for TVB C++17 SBI Inference submodule (_cpp.infer).

#include "nb_cde_common.hpp"

namespace tvb::cde {

namespace {
using namespace detail;

inline void validate_npe_ready(const tvb::infer::NpePosterior &p) {
  if (!p.is_trained()) {
    throw std::runtime_error("NpePosterior: model is not trained");
  }
}

inline std::vector<double> extract_npe_x_obs_single(
    const tvb::infer::NpePosterior &p, nb::handle x_obs_h) {
  const int F = p.feature_dim();
  if (F == 0 && x_obs_h.is_none()) return {};
  std::vector<size_t> xsh;
  auto xv = extract_fp_array<double>(x_obs_h, xsh);
  if (F == 0) {
    if ((xsh.size() == 1 && xsh[0] == 0u) ||
        (xsh.size() == 2 && xsh[0] == 1u && xsh[1] == 0u)) {
      return {};
    }
    throw std::invalid_argument("x_obs shape mismatch for feature_dim=0");
  }
  if (p.is_token_mode()) {
    const size_t ts = static_cast<size_t>(p.seq_len());
    const size_t td = static_cast<size_t>(p.token_dim());
    if ((xsh.size() == 2 && xsh[0] == ts && xsh[1] == td) ||
        (xsh.size() == 3 && xsh[0] == 1u && xsh[1] == ts && xsh[2] == td) ||
        (xsh.size() == 1 && xsh[0] == static_cast<size_t>(F)) ||
        (xsh.size() == 2 && xsh[0] == 1u &&
         xsh[1] == static_cast<size_t>(F))) {
      return xv;
    }
    throw std::invalid_argument(
        "x_obs must have shape (seq_len, token_dim), (1, seq_len, token_dim), (F,), or (1, F)");
  }
  if ((xsh.size() == 1 && xsh[0] == static_cast<size_t>(F)) ||
      (xsh.size() == 2 && xsh[0] == 1u && xsh[1] == static_cast<size_t>(F))) {
    return xv;
  }
  throw std::invalid_argument("x_obs must have shape (F,) or (1, F)");
}

inline std::vector<double> extract_npe_x_obs_batch(
    const tvb::infer::NpePosterior &p, nb::handle x_obs_h, int64_t n_cal) {
  const int F = p.feature_dim();
  if (F == 0 && x_obs_h.is_none()) return {};
  std::vector<size_t> xsh;
  auto xv = extract_fp_array<double>(x_obs_h, xsh);
  const size_t n_cal_sz = static_cast<size_t>(n_cal);
  if (F == 0) {
    if (xsh.size() == 2 && xsh[0] == n_cal_sz && xsh[1] == 0u) return {};
    throw std::invalid_argument("x_obs shape mismatch for feature_dim=0");
  }
  if (p.is_token_mode()) {
    const size_t ts = static_cast<size_t>(p.seq_len());
    const size_t td = static_cast<size_t>(p.token_dim());
    if ((xsh.size() == 3 && xsh[0] == n_cal_sz && xsh[1] == ts &&
         xsh[2] == td) ||
        (xsh.size() == 2 && xsh[0] == n_cal_sz &&
         xsh[1] == static_cast<size_t>(F))) {
      return xv;
    }
    throw std::invalid_argument(
        "x_obs must have shape (N_cal, seq_len, token_dim) or (N_cal, F)");
  }
  if (xsh.size() == 2 && xsh[0] == n_cal_sz &&
      xsh[1] == static_cast<size_t>(F)) {
    return xv;
  }
  throw std::invalid_argument("x_obs must have shape (N_cal, F)");
}

inline void extract_npe_attn_bias(const tvb::infer::NpePosterior &p,
                                  nb::handle bias_h,
                                  std::vector<double> &out_bias,
                                  int &out_heads) {
  out_bias.clear();
  out_heads = 0;
  if (bias_h.is_none()) return;
  if (p.est_kind() != CdeKind::AttnMAF) {
    throw std::invalid_argument(
        "attn_bias is only supported for AttnMAF NpePosterior");
  }
  if (p.members().empty()) {
    throw std::runtime_error("NpePosterior: model is not trained");
  }
  if (p.members()[0].attn_type() == AttnType::Linear) {
    throw std::invalid_argument(
        "AttnEncoder: attn_bias requires attn_type=Softmax");
  }
  extract_attn_bias<double>(bias_h, p.seq_len(), p.members()[0].n_heads(),
                            out_bias, out_heads);
}

inline void prepare_npe_eval_inputs(const tvb::infer::NpePosterior &self,
                                    nb::handle theta_h, nb::handle x_obs_h,
                                    std::vector<double> &th,
                                    std::vector<double> &xv, int64_t &N,
                                    bool &x_single) {
  const int D = self.param_dim();
  const int F = self.feature_dim();
  std::vector<size_t> tsh, xsh;
  th = extract_fp_array<double>(theta_h, tsh);
  if (tsh.size() == 1 && static_cast<int>(tsh[0]) == D) N = 1;
  else if (tsh.size() == 2 && static_cast<int>(tsh[1]) == D) {
    N = static_cast<int64_t>(tsh[0]);
  } else {
    throw std::invalid_argument("theta shape mismatch");
  }
  xv.clear();
  x_single = false;
  if (!(F == 0 && x_obs_h.is_none())) {
    xv = extract_fp_array<double>(x_obs_h, xsh);
    if (self.is_token_mode() && xsh.size() == 2 &&
        static_cast<int>(xsh[0]) == self.seq_len() &&
        static_cast<int>(xsh[1]) == self.token_dim()) {
      x_single = true;
    } else if (self.is_token_mode() && xsh.size() == 3 &&
               static_cast<int>(xsh[1]) == self.seq_len() &&
               static_cast<int>(xsh[2]) == self.token_dim()) {
      if (xsh[0] == 1u) x_single = true;
      else if (static_cast<int64_t>(xsh[0]) != N) {
        throw std::invalid_argument("x_obs batch size mismatch");
      }
    } else if (xsh.size() == 1 && static_cast<int>(xsh[0]) == F) {
      x_single = true;
    } else if (xsh.size() == 2 && static_cast<int>(xsh[1]) == F) {
      if (xsh[0] == 1u) x_single = true;
      else if (static_cast<int64_t>(xsh[0]) != N) {
        throw std::invalid_argument("x_obs batch size mismatch");
      }
    } else {
      throw std::invalid_argument("x_obs shape mismatch");
    }
  }
}

inline std::vector<double> extract_prior_theta(const tvb::infer::ProductPrior &self,
                                               nb::handle theta_h,
                                               int64_t &N_out, bool &is_1d_out,
                                               const char *arg_name = "theta") {
  std::vector<size_t> sh;
  std::vector<double> th = extract_fp_array<double>(theta_h, sh);
  const int D = self.dim();
  if (sh.empty() && D == 1) {
    is_1d_out = true;
    N_out = 1;
  } else if (sh.size() == 1 && static_cast<int>(sh[0]) == D) {
    is_1d_out = true;
    N_out = 1;
  } else if (sh.size() == 2 && static_cast<int>(sh[1]) == D) {
    is_1d_out = false;
    N_out = static_cast<int64_t>(sh[0]);
  } else {
    throw std::invalid_argument(std::string(arg_name) + " shape mismatch");
  }
  return th;
}

template <typename Fn>
auto make_prior_dim_mapper(Fn fn) {
  return [fn](const tvb::infer::ProductPrior &self, nb::handle theta_h) {
    int64_t N = 1;
    bool is_1d = false;
    auto th = extract_prior_theta(self, theta_h, N, is_1d, "theta");
    const int D = self.dim();
    std::vector<double> out(static_cast<size_t>(N) * D);
    fn(self, N, th.data(), out.data());
    return is_1d ? vec_to_ndarray(out, {static_cast<size_t>(D)})
                 : vec_to_ndarray(
                       out, {static_cast<size_t>(N), static_cast<size_t>(D)});
  };
}

}  // namespace

void bind_infer_submodule(nb::module_ &m) {
  auto inf_m = m.def_submodule(
      "infer", "C++17 Priors, Chunked Monte Carlo Sampler, NPE & Diagnostics");

  using namespace tvb::infer;

  nb::enum_<PriorKind>(inf_m, "PriorKind")
      .value("BoxUniform", PriorKind::BoxUniform)
      .value("Gamma", PriorKind::Gamma)
      .value("LogNormal", PriorKind::LogNormal)
      .value("Normal", PriorKind::Normal)
      .value("TruncatedNormal", PriorKind::TruncatedNormal);

  nb::enum_<ParamTransformKind>(inf_m, "ParamTransformKind")
      .value("Identity", ParamTransformKind::Identity)
      .value("Exp", ParamTransformKind::Exp)
      .value("Softplus", ParamTransformKind::Softplus);

  nb::class_<PriorSpec1D>(inf_m, "PriorSpec1D")
      .def(nb::init<>())
      .def_rw("kind", &PriorSpec1D::kind)
      .def_rw("param_a", &PriorSpec1D::param_a)
      .def_rw("param_b", &PriorSpec1D::param_b)
      .def_rw("low", &PriorSpec1D::low)
      .def_rw("high", &PriorSpec1D::high)
      .def_rw("transform_kind", &PriorSpec1D::transform_kind)
      .def_rw("name", &PriorSpec1D::name)
      .def_static("box_uniform", &PriorSpec1D::box_uniform, nb::arg("low"),
                  nb::arg("high"), nb::arg("name") = "",
                  nb::arg("transform_kind") = ParamTransformKind::Identity,
                  nb::arg("require_f32_interior") = true)
      .def_static("gamma", &PriorSpec1D::gamma, nb::arg("shape"),
                  nb::arg("rate"), nb::arg("name") = "",
                  nb::arg("transform_kind") = ParamTransformKind::Identity)
      .def_static("log_normal", &PriorSpec1D::log_normal, nb::arg("mu"),
                  nb::arg("sigma"), nb::arg("name") = "",
                  nb::arg("transform_kind") = ParamTransformKind::Identity)
      .def_static("normal", &PriorSpec1D::normal, nb::arg("mu"),
                  nb::arg("sigma"), nb::arg("name") = "",
                  nb::arg("transform_kind") = ParamTransformKind::Identity)
      .def_static("truncated_normal", &PriorSpec1D::truncated_normal,
                  nb::arg("mu"), nb::arg("sigma"), nb::arg("low"),
                  nb::arg("high"), nb::arg("name") = "",
                  nb::arg("transform_kind") = ParamTransformKind::Identity,
                  nb::arg("require_f32_interior") = true)
      .def("validate", &PriorSpec1D::validate,
           nb::arg("require_f32_interior") = true)
      .def("validate_f32_support", &PriorSpec1D::validate_f32_support)
      .def("in_support", &PriorSpec1D::in_support, nb::arg("theta"),
           nb::arg("strict") = false)
      .def("log_prob", &PriorSpec1D::log_prob, nb::arg("theta"))
      .def("grad_log_prob", &PriorSpec1D::grad_log_prob, nb::arg("theta"))
      .def("to_unconstrained", &PriorSpec1D::to_unconstrained, nb::arg("theta"))
      .def("from_unconstrained", &PriorSpec1D::from_unconstrained, nb::arg("u"))
      .def("du_dtheta", &PriorSpec1D::du_dtheta, nb::arg("theta"))
      .def("log_abs_det_jacobian", &PriorSpec1D::log_abs_det_jacobian,
           nb::arg("theta"))
      .def("d_log_abs_det_jacobian_dtheta",
           &PriorSpec1D::d_log_abs_det_jacobian_dtheta, nb::arg("theta"))
      .def("apply_transform", &PriorSpec1D::apply_transform, nb::arg("theta"))
      .def(
          "physical_nll_and_grad",
          [](const PriorSpec1D &self, double phys, double weight) {
            double nll = 0.0, grad = 0.0;
            self.physical_nll_and_grad(phys, weight, nll, grad);
            return nb::make_tuple(nll, grad);
          },
          nb::arg("phys"), nb::arg("weight") = 1.0);

  nb::class_<ProductPrior>(inf_m, "ProductPrior")
      .def(nb::init<>())
      .def(
          "__init__",
          [](ProductPrior *self, std::vector<PriorSpec1D> dims,
             bool require_f32_interior) {
            ProductPrior tmp;
            tmp.dims = std::move(dims);
            tmp.validate(require_f32_interior);
            new (self) ProductPrior(std::move(tmp));
          },
          nb::arg("dims"), nb::arg("require_f32_interior") = true)
      .def_rw("dims", &ProductPrior::dims)
      .def_prop_ro("dim", &ProductPrior::dim)
      .def("validate", &ProductPrior::validate,
           nb::arg("require_f32_interior") = true)
      .def("validate_f32_support", &ProductPrior::validate_f32_support)
      .def(
          "sample",
          [](const ProductPrior &self, int64_t n_sims, uint64_t seed,
             int64_t row_offset) {
            if (n_sims < 0) {
              throw std::invalid_argument("ProductPrior.sample: n_sims < 0");
            }
            const int D = self.dim();
            std::vector<double> out(checked_mul_sz(
                static_cast<size_t>(n_sims), static_cast<size_t>(D),
                "ProductPrior.sample"));
            {
              nb::gil_scoped_release nogil;
              self.sample_batch(n_sims, seed, out.data(), row_offset);
            }
            return vec_to_ndarray(
                out, {static_cast<size_t>(n_sims), static_cast<size_t>(D)});
          },
          nb::arg("n_sims"), nb::arg("seed") = uint64_t{42},
          nb::arg("row_offset") = int64_t{0})
      .def(
          "in_support",
          [](const ProductPrior &self, nb::handle theta_h,
             bool strict) -> nb::object {
            int64_t N = 1;
            bool is_1d = false;
            auto th = extract_prior_theta(self, theta_h, N, is_1d, "theta");
            std::vector<uint8_t> mask(static_cast<size_t>(N));
            self.in_support_batch(N, th.data(), mask.data(), strict);
            if (is_1d) {
              return nb::bool_(mask[0] != 0u);
            }
            auto arr = make_owned_array<bool>({static_cast<size_t>(N)});
            bool *dst = arr.data();
            for (int64_t i = 0; i < N; ++i) {
              dst[i] = (mask[static_cast<size_t>(i)] != 0u);
            }
            return nb::cast(arr, nb::rv_policy::move);
          },
          nb::arg("theta"), nb::arg("strict") = false)
      .def(
          "log_prob",
          [](const ProductPrior &self, nb::handle theta_h) {
            int64_t N = 1;
            bool is_1d = false;
            auto th = extract_prior_theta(self, theta_h, N, is_1d, "theta");
            (void)is_1d;
            std::vector<double> lp(static_cast<size_t>(N));
            self.log_prob_batch(N, th.data(), lp.data());
            return vec_to_ndarray(lp, {static_cast<size_t>(N)});
          },
          nb::arg("theta"))
      .def(
          "grad_log_prob",
          make_prior_dim_mapper([](const ProductPrior &self, int64_t N,
                                   const double *th, double *out) {
            self.grad_log_prob_batch(N, th, out);
          }),
          nb::arg("theta"))
      .def(
          "du_dtheta",
          make_prior_dim_mapper([](const ProductPrior &self, int64_t N,
                                   const double *th, double *out) {
            self.du_dtheta_batch(N, th, out);
          }),
          nb::arg("theta"))
      .def(
          "log_abs_det_jacobian",
          [](const ProductPrior &self, nb::handle theta_h) {
            int64_t N = 1;
            bool is_1d = false;
            auto th = extract_prior_theta(self, theta_h, N, is_1d, "theta");
            (void)is_1d;
            std::vector<double> ladj(static_cast<size_t>(N));
            self.log_abs_det_jacobian_batch(N, th.data(), ladj.data());
            return vec_to_ndarray(ladj, {static_cast<size_t>(N)});
          },
          nb::arg("theta"))
      .def(
          "d_log_abs_det_jacobian_dtheta",
          make_prior_dim_mapper([](const ProductPrior &self, int64_t N,
                                   const double *th, double *out) {
            self.d_log_abs_det_jacobian_dtheta_batch(N, th, out);
          }),
          nb::arg("theta"))
      .def(
          "apply_transform",
          make_prior_dim_mapper([](const ProductPrior &self, int64_t N,
                                   const double *th, double *out) {
            self.apply_transform_batch(N, th, out);
          }),
          nb::arg("theta"))
      .def(
          "apply_transform_batch",
          [](const ProductPrior &self, nb::handle theta_h) {
            int64_t N = 1;
            bool is_1d = false;
            auto th = extract_prior_theta(self, theta_h, N, is_1d, "theta");
            (void)is_1d;
            const int D = self.dim();
            std::vector<double> out(static_cast<size_t>(N) * D);
            self.apply_transform_batch(N, th.data(), out.data());
            return vec_to_ndarray(
                out, {static_cast<size_t>(N), static_cast<size_t>(D)});
          },
          nb::arg("theta"))
      .def(
          "to_unconstrained",
          make_prior_dim_mapper([](const ProductPrior &self, int64_t N,
                                   const double *th, double *out) {
            self.to_unconstrained_batch(N, th, out);
          }),
          nb::arg("theta"))
      .def(
          "from_unconstrained",
          make_prior_dim_mapper([](const ProductPrior &self, int64_t N,
                                   const double *u, double *out) {
            self.from_unconstrained_batch(N, u, out);
          }),
          nb::arg("u"))
      .def("to_bytes",
           [](const ProductPrior &self) {
             auto raw = self.serialize();
             return nb::bytes(raw.data(), raw.size());
           })
      .def_static(
          "from_bytes",
          [](const nb::bytes &data) {
            return ProductPrior::deserialize(
                reinterpret_cast<const uint8_t *>(data.data()), data.size());
          },
          nb::arg("data"));

  nb::class_<Standardizer>(inf_m, "Standardizer")
      .def(nb::init<>())
      .def_prop_ro("theta_mean",
                   [](const Standardizer &s) -> nb::object {
                     return nb::cast(
                         vec_to_ndarray(s.theta_mean, {s.theta_mean.size()}),
                         nb::rv_policy::move);
                   })
      .def_prop_ro("theta_std",
                   [](const Standardizer &s) -> nb::object {
                     return nb::cast(
                         vec_to_ndarray(s.theta_std, {s.theta_std.size()}),
                         nb::rv_policy::move);
                   })
      .def_prop_ro("x_mean",
                   [](const Standardizer &s) -> nb::object {
                     return nb::cast(
                         vec_to_ndarray(s.x_mean, {s.x_mean.size()}),
                         nb::rv_policy::move);
                   })
      .def_prop_ro("x_std",
                   [](const Standardizer &s) -> nb::object {
                     return nb::cast(
                         vec_to_ndarray(s.x_std, {s.x_std.size()}),
                         nb::rv_policy::move);
                   })
      .def_ro("param_dim", &Standardizer::param_dim)
      .def_ro("feature_dim", &Standardizer::feature_dim)
      .def_ro("seq_len", &Standardizer::seq_len)
      .def_ro("token_dim", &Standardizer::token_dim)
      .def_ro("token_mode", &Standardizer::token_mode)
      .def("log_abs_det_jacobian_theta",
           &Standardizer::log_abs_det_jacobian_theta)
      .def(
          "fit",
          [](nb::handle self_h, nb::handle theta_h, nb::handle x_h) {
            Standardizer &self = nb::cast<Standardizer &>(self_h);
            std::vector<size_t> tsh, xsh;
            auto th = extract_fp_array<double>(theta_h, tsh);
            if (tsh.size() != 2) {
              throw std::invalid_argument("Standardizer.fit: theta must be 2D");
            }
            const int64_t N = static_cast<int64_t>(tsh[0]);
            const int D = static_cast<int>(tsh[1]);
            auto xv = extract_fp_array<double>(x_h, xsh);
            if (x_h.is_none()) {
              self.fit<double>(th.data(), nullptr, N, D, 0);
            } else if (xsh.size() == 3) {
              if (static_cast<int64_t>(xsh[0]) != N) {
                throw std::invalid_argument("x_seq row mismatch");
              }
              self.fit_tokens(th.data(), xv.data(), N, D,
                              static_cast<int>(xsh[1]),
                              static_cast<int>(xsh[2]));
            } else if (xsh.size() == 2 && static_cast<int64_t>(xsh[0]) == N) {
              self.fit(th.data(), xv.data(), N, D, static_cast<int>(xsh[1]));
            } else {
              throw std::invalid_argument("Standardizer.fit: x shape mismatch");
            }
            return nb::borrow<nb::object>(self_h);
          },
          nb::arg("theta"), nb::arg("x"))
      .def(
          "transform_theta",
          [](const Standardizer &self, nb::handle u_h) {
            std::vector<size_t> sh;
            auto u = extract_fp_array<double>(u_h, sh);
            const int D = self.param_dim;
            int64_t N = (sh.size() == 1) ? 1 : static_cast<int64_t>(sh[0]);
            if ((sh.size() == 1 && static_cast<int>(sh[0]) != D) ||
                (sh.size() == 2 && static_cast<int>(sh[1]) != D) ||
                (sh.size() != 1 && sh.size() != 2)) {
              throw std::invalid_argument("u shape mismatch");
            }
            std::vector<double> out(static_cast<size_t>(N) * D);
            self.transform_theta(u.data(), N, out.data());
            return sh.size() == 1
                       ? vec_to_ndarray(out, {static_cast<size_t>(D)})
                       : vec_to_ndarray(
                             out, {static_cast<size_t>(N), static_cast<size_t>(D)});
          },
          nb::arg("u"))
      .def(
          "inverse_theta",
          [](const Standardizer &self, nb::handle u_std_h) {
            std::vector<size_t> sh;
            auto us = extract_fp_array<double>(u_std_h, sh);
            const int D = self.param_dim;
            int64_t N = (sh.size() == 1) ? 1 : static_cast<int64_t>(sh[0]);
            if ((sh.size() == 1 && static_cast<int>(sh[0]) != D) ||
                (sh.size() == 2 && static_cast<int>(sh[1]) != D) ||
                (sh.size() != 1 && sh.size() != 2)) {
              throw std::invalid_argument("u_std shape mismatch");
            }
            std::vector<double> out(static_cast<size_t>(N) * D);
            self.inverse_theta(us.data(), N, out.data());
            return sh.size() == 1
                       ? vec_to_ndarray(out, {static_cast<size_t>(D)})
                       : vec_to_ndarray(
                             out, {static_cast<size_t>(N), static_cast<size_t>(D)});
          },
          nb::arg("u_std"))
      .def(
          "transform_x",
          [](const Standardizer &self, nb::handle x_h) {
            std::vector<size_t> sh;
            auto xv = extract_fp_array<double>(x_h, sh);
            if (self.token_mode && sh.size() == 3) {
              const int64_t N = static_cast<int64_t>(sh[0]);
              const int TS = static_cast<int>(sh[1]);
              const int FT = static_cast<int>(sh[2]);
              std::vector<double> out(xv.size());
              self.transform_tokens(xv.data(), N, TS, FT, out.data());
              return vec_to_ndarray(out, sh);
            }
            const int F = self.feature_dim;
            int64_t N = (sh.size() == 1) ? 1 : static_cast<int64_t>(sh[0]);
            if ((sh.size() == 1 && static_cast<int>(sh[0]) != F) ||
                (sh.size() == 2 && static_cast<int>(sh[1]) != F) ||
                (sh.size() != 1 && sh.size() != 2)) {
              throw std::invalid_argument("x shape mismatch");
            }
            std::vector<double> out(static_cast<size_t>(N) * F);
            self.transform_x(xv.data(), N, out.data());
            return sh.size() == 1
                       ? vec_to_ndarray(out, {static_cast<size_t>(F)})
                       : vec_to_ndarray(
                             out, {static_cast<size_t>(N), static_cast<size_t>(F)});
          },
          nb::arg("x"));

  // Monte Carlo prior sampler bindings
  nb::class_<McOverrideTarget>(inf_m, "McOverrideTarget")
      .def(
          "__init__",
          [](McOverrideTarget *self, tvb::ir::OverrideTarget target,
             int32_t target_idx, int32_t param_idx, int32_t node_idx,
             int32_t stim_idx, nb::object extra_target_indices) {
            McOverrideTarget tmp;
            tmp.target = target;
            tmp.target_idx = target_idx;
            tmp.param_idx = param_idx;
            tmp.node_idx = node_idx;
            tmp.stim_idx = stim_idx;
            if (!extra_target_indices.is_none()) {
              tmp.extra_target_indices = extract_i32_vec(extra_target_indices);
            }
            new (self) McOverrideTarget(std::move(tmp));
          },
          nb::arg("target") = tvb::ir::OverrideTarget::SubnetParam,
          nb::arg("target_idx") = 0, nb::arg("param_idx") = -1,
          nb::arg("node_idx") = -1, nb::arg("stim_idx") = -1,
          nb::arg("extra_target_indices") = nb::none())
      .def_rw("target", &McOverrideTarget::target)
      .def_rw("target_idx", &McOverrideTarget::target_idx)
      .def_rw("param_idx", &McOverrideTarget::param_idx)
      .def_rw("node_idx", &McOverrideTarget::node_idx)
      .def_rw("stim_idx", &McOverrideTarget::stim_idx)
      .def_prop_rw(
          "extra_target_indices",
          [](const McOverrideTarget &t) { return t.extra_target_indices; },
          [](McOverrideTarget &t, nb::handle v) {
            t.extra_target_indices =
                v.is_none() ? std::vector<int32_t>{} : extract_i32_vec(v);
          },
          nb::for_setter(nb::arg("value").none()));

  nb::class_<McFeatureSpec>(inf_m, "McFeatureSpec")
      .def(nb::init<>())
      .def(
          "__init__",
          [](McFeatureSpec *self, int32_t monitor_idx, nb::object voi_indices,
             std::vector<std::string> feature_names,
             tvb::FeatureParams feature_params, int64_t expected_offset,
             int64_t expected_dim) {
            McFeatureSpec sp;
            sp.monitor_idx = monitor_idx;
            if (!voi_indices.is_none()) {
              sp.voi_indices = extract_i32_vec(voi_indices);
            }
            sp.feature_names = std::move(feature_names);
            sp.feature_params = std::move(feature_params);
            sp.expected_offset = expected_offset;
            sp.expected_dim = expected_dim;
            new (self) McFeatureSpec(std::move(sp));
          },
          nb::arg("monitor_idx") = 0, nb::arg("voi_indices") = nb::none(),
          nb::arg("feature_names") = std::vector<std::string>{"mean"},
          nb::arg("feature_params") = tvb::FeatureParams{},
          nb::arg("expected_offset") = int64_t{-1},
          nb::arg("expected_dim") = int64_t{-1})
      .def_rw("monitor_idx", &McFeatureSpec::monitor_idx)
      .def_rw("voi_indices", &McFeatureSpec::voi_indices)
      .def_rw("feature_names", &McFeatureSpec::feature_names)
      .def_rw("feature_params", &McFeatureSpec::feature_params)
      .def_rw("expected_offset", &McFeatureSpec::expected_offset)
      .def_rw("expected_dim", &McFeatureSpec::expected_dim);

  nb::class_<MonteCarloConfig>(inf_m, "MonteCarloConfig")
      .def(nb::init<>())
      .def(
          "__init__",
          [](MonteCarloConfig *self, int64_t n_sims, int64_t chunk_size,
             int width, int n_threads, int n_steps, uint64_t master_seed,
             uint64_t noise_seed, bool shared_noise, bool discard_invalid,
             double state_abs_bound, nb::object initial_states,
             size_t worker_scratch_budget_bytes, bool replace_nan_features,
             float nan_fill_value, nb::object device) {
            MonteCarloConfig cfg;
            cfg.n_sims = n_sims;
            cfg.chunk_size = chunk_size;
            cfg.width = width;
            cfg.n_threads = n_threads;
            cfg.n_steps = n_steps;
            cfg.master_seed = master_seed;
            cfg.noise_seed = noise_seed;
            cfg.shared_noise = shared_noise;
            cfg.discard_invalid = discard_invalid;
            cfg.state_abs_bound = state_abs_bound;
            if (!initial_states.is_none()) {
              if (!nb::isinstance<nb::sequence>(initial_states) ||
                  nb::isinstance<nb::str>(initial_states) ||
                  nb::isinstance<nb::bytes>(initial_states) ||
                  nb::isinstance<nb::bytearray>(initial_states)) {
                throw std::invalid_argument(
                    "MonteCarloConfig: initial_states must be a sequence of arrays or None");
              }
              nb::sequence seq = nb::borrow<nb::sequence>(initial_states);
              for (nb::handle item : seq) {
                std::vector<size_t> sh;
                cfg.initial_states.push_back(extract_fp_array<float>(item, sh));
              }
            }
            cfg.worker_scratch_budget_bytes = worker_scratch_budget_bytes;
            cfg.replace_nan_features = replace_nan_features;
            cfg.nan_fill_value = nan_fill_value;
            if (!device.is_none()) {
              cfg.device = nb::cast<std::string>(device);
              cfg.device_explicit = true;
            }
            new (self) MonteCarloConfig(std::move(cfg));
          },
          nb::arg("n_sims") = int64_t{1024}, nb::arg("chunk_size") = int64_t{0},
          nb::arg("width") = 8, nb::arg("n_threads") = 0, nb::arg("n_steps") = 0,
          nb::arg("master_seed") = uint64_t{42},
          nb::arg("noise_seed") = uint64_t{1337},
          nb::arg("shared_noise") = false, nb::arg("discard_invalid") = true,
          nb::arg("state_abs_bound") = 0.0,
          nb::arg("initial_states") = nb::none(),
          nb::arg("worker_scratch_budget_bytes") =
              size_t{64ull * 1024ull * 1024ull},
          nb::arg("replace_nan_features") = false,
          nb::arg("nan_fill_value") = 0.0f,
          nb::arg("device") = nb::none())
      .def_rw("n_sims", &MonteCarloConfig::n_sims)
      .def_rw("chunk_size", &MonteCarloConfig::chunk_size)
      .def_rw("width", &MonteCarloConfig::width)
      .def_rw("n_threads", &MonteCarloConfig::n_threads)
      .def_rw("n_steps", &MonteCarloConfig::n_steps)
      .def_rw("master_seed", &MonteCarloConfig::master_seed)
      .def_rw("noise_seed", &MonteCarloConfig::noise_seed)
      .def_rw("shared_noise", &MonteCarloConfig::shared_noise)
      .def_rw("discard_invalid", &MonteCarloConfig::discard_invalid)
      .def_rw("state_abs_bound", &MonteCarloConfig::state_abs_bound)
      .def_rw("initial_states", &MonteCarloConfig::initial_states)
      .def_rw("worker_scratch_budget_bytes",
              &MonteCarloConfig::worker_scratch_budget_bytes)
      .def_rw("replace_nan_features", &MonteCarloConfig::replace_nan_features)
      .def_rw("nan_fill_value", &MonteCarloConfig::nan_fill_value)
      .def_prop_rw(
          "device",
          [](const MonteCarloConfig &c) -> std::optional<std::string> {
            if (c.device.empty()) return std::nullopt;
            return c.device;
          },
          [](MonteCarloConfig &c, std::optional<std::string> v) {
            if (!v.has_value()) {
              c.device.clear();
              c.device_explicit = false;
            } else {
              c.device = std::move(*v);
              c.device_explicit = true;
            }
          },
          nb::for_setter(nb::arg("value").none()))
      .def_rw("device_explicit", &MonteCarloConfig::device_explicit);

  nb::class_<MonteCarloResult>(inf_m, "MonteCarloResult")
      .def_prop_ro("theta",
                   [](const MonteCarloResult &r) -> nb::object {
                     const size_t n_rows =
                         r.param_dim > 0
                             ? (r.theta.size() / static_cast<size_t>(r.param_dim))
                             : 0u;
                     return nb::cast(
                         vec_to_ndarray(
                             r.theta, {n_rows, static_cast<size_t>(r.param_dim)}),
                         nb::rv_policy::move);
                   })
      .def_prop_ro("features",
                   [](const MonteCarloResult &r) -> nb::object {
                     const size_t n_rows =
                         r.feature_dim > 0
                             ? (r.features.size() /
                                static_cast<size_t>(r.feature_dim))
                             : 0u;
                     return nb::cast(
                         vec_to_ndarray(
                             r.features,
                             {n_rows, static_cast<size_t>(r.feature_dim)}),
                         nb::rv_policy::move);
                   })
      .def_prop_ro("valid_mask",
                   [](const MonteCarloResult &r) -> nb::object {
                     return nb::cast(
                         vec_to_ndarray(r.valid_mask, {r.valid_mask.size()}),
                         nb::rv_policy::move);
                   })
      .def_ro("feature_names", &MonteCarloResult::feature_names)
      .def_prop_ro("stft_token_shape",
                   [](const MonteCarloResult &r) {
                     return nb::make_tuple(r.stft_token_shape.first,
                                           r.stft_token_shape.second);
                   })
      .def_ro("n_valid", &MonteCarloResult::n_valid)
      .def_ro("n_attempted", &MonteCarloResult::n_attempted)
      .def_ro("param_dim", &MonteCarloResult::param_dim)
      .def_ro("feature_dim", &MonteCarloResult::feature_dim)
      .def_ro("n_chunks", &MonteCarloResult::n_chunks)
      .def_ro("device_used", &MonteCarloResult::device_used)
      .def_ro("device_name", &MonteCarloResult::device_name)
      .def_ro("gpu_batch_size", &MonteCarloResult::gpu_batch_size)
      .def_ro("warn_gpu_available", &MonteCarloResult::warn_gpu_available)
      .def_ro("available_gpu_name", &MonteCarloResult::available_gpu_name);

  nb::object gpu_warn_cls;
  if (nb::hasattr(m, "ir")) {
    nb::object ir_mod = m.attr("ir");
    if (nb::hasattr(ir_mod, "TvbGpuAvailableWarning")) {
      gpu_warn_cls = ir_mod.attr("TvbGpuAvailableWarning");
    }
  }

  auto run_mc_impl = [gpu_warn_cls](
                         const std::shared_ptr<const tvb::ir::CompiledNetwork> &net,
                         const std::shared_ptr<const tvb::ir::MonitorPlan> &plan,
                         const ProductPrior &prior,
                         const std::vector<McOverrideTarget> &targets,
                         const std::vector<McFeatureSpec> &features,
                         const MonteCarloConfig &cfg, nb::object progress_cb,
                         nb::object chunk_cb) -> MonteCarloResult {
    if (!progress_cb.is_none() && !nb::isinstance<nb::callable>(progress_cb)) {
      throw std::invalid_argument(
          "run_monte_carlo: progress_cb must be callable or None");
    }
    if (!chunk_cb.is_none() && !nb::isinstance<nb::callable>(chunk_cb)) {
      throw std::invalid_argument(
          "run_monte_carlo: chunk_cb must be callable or None");
    }

    std::atomic<int64_t> done_rows{0};
    const int64_t D = static_cast<int64_t>(prior.dim());
    const bool have_prog = !progress_cb.is_none();
    const bool have_chunk = !chunk_cb.is_none();

    MonteCarloSweepRunner::ChunkCallbackWithDim cb =
        [&](int64_t chunk_idx, const float *th, const float *feat,
            const uint8_t *valid, int64_t n_rows, int64_t F_dim) {
          const int64_t total_done =
              done_rows.fetch_add(n_rows, std::memory_order_relaxed) + n_rows;
          nb::gil_scoped_acquire gil;
          if (PyErr_CheckSignals() != 0) throw nb::python_error();
          if (have_chunk) {
            auto th_arr = make_owned_array<float>(
                {static_cast<size_t>(n_rows), static_cast<size_t>(D)});
            auto feat_arr = make_owned_array<float>(
                {static_cast<size_t>(n_rows), static_cast<size_t>(F_dim)});
            auto val_arr = make_owned_array<uint8_t>({static_cast<size_t>(n_rows)});
            if (n_rows > 0) {
              if (D > 0 && th != nullptr) {
                std::memcpy(th_arr.data(), th,
                            static_cast<size_t>(n_rows) * static_cast<size_t>(D) *
                                sizeof(float));
              }
              if (F_dim > 0 && feat != nullptr) {
                std::memcpy(feat_arr.data(), feat,
                            static_cast<size_t>(n_rows) *
                                static_cast<size_t>(F_dim) * sizeof(float));
              }
              if (valid != nullptr) {
                std::memcpy(val_arr.data(), valid,
                            static_cast<size_t>(n_rows) * sizeof(uint8_t));
              }
            }
            chunk_cb(chunk_idx, th_arr, feat_arr, val_arr);
          }
          if (have_prog) {
            progress_cb(total_done, cfg.n_sims);
          }
        };

    // Emit TvbGpuAvailableWarning BEFORE running potentially long Monte Carlo
    // chunks, matching SweepRunner.__init__ semantics.
    if (net != nullptr) {
      const std::string norm_dev =
          tvb::ir::gpu_detail::trim_lower_ascii(cfg.device);
      if (!(norm_dev == "cpu" || norm_dev == "cpu-openmp" ||
            (norm_dev.empty() && cfg.device_explicit))) {
        std::string vk_reason;
        const bool vk_ok = tvb::ir::vulkan_supports_network(*net, &vk_reason);
        const auto probe = tvb::ir::gpu_detail::cached_vulkan_probe();
        const auto pre_dev = tvb::ir::resolve_sweep_device_from_list(
            tvb::ir::available_sweep_devices(), cfg.device, cfg.device_explicit,
            vk_ok, vk_reason, probe->diagnostic);
        if (pre_dev.should_warn_gpu_available) {
          PyObject *warn_cls = gpu_warn_cls.is_valid()
                                   ? gpu_warn_cls.ptr()
                                   : PyExc_UserWarning;
          const char *backend_label = "Vulkan";
          const char *device_hint = "vulkan";
          switch (pre_dev.available_gpu_kind) {
            case tvb::ir::SweepDeviceKind::Metal:
              backend_label = "Metal";
              device_hint = "metal";
              break;
            case tvb::ir::SweepDeviceKind::WebGPU:
              backend_label = "WebGPU";
              device_hint = "webgpu";
              break;
            case tvb::ir::SweepDeviceKind::Vulkan:
            case tvb::ir::SweepDeviceKind::CpuOpenMP:
            default:
              backend_label = "Vulkan";
              device_hint = "vulkan";
              break;
          }
          const std::string msg =
              "Monte Carlo SBI sweep running on CPU ('cpu-openmp') by default, "
              "but hardware GPU '" +
              pre_dev.available_gpu_name + "' is available via " +
              backend_label + ". Pass device='auto' or device='" + device_hint +
              "' to accelerate on GPU, or device='cpu' to silence this warning.";
          if (PyErr_WarnEx(warn_cls, msg.c_str(), 1) < 0) {
            throw nb::python_error();
          }
        }
      }
    }

    MonteCarloResult res;
    {
      nb::gil_scoped_release nogil;
      res = MonteCarloSweepRunner::run_with_dim(net, plan, prior, targets,
                                                features, cfg, cb);
    }
    return res;
  };

  inf_m.def(
      "run_monte_carlo",
      [run_mc_impl](const std::shared_ptr<const tvb::ir::CompiledNetwork> &net,
                    const std::shared_ptr<const tvb::ir::MonitorPlan> &plan,
                    const ProductPrior &prior,
                    const std::vector<McOverrideTarget> &overrides,
                    const std::vector<McFeatureSpec> &features,
                    const MonteCarloConfig &cfg, nb::object progress_cb,
                    nb::object chunk_cb) {
        return run_mc_impl(net, plan, prior, overrides, features, cfg,
                           progress_cb, chunk_cb);
      },
      nb::arg("net"), nb::arg("plan"), nb::arg("prior"), nb::arg("overrides"),
      nb::arg("features"), nb::arg("cfg") = MonteCarloConfig{},
      nb::arg("progress_cb") = nb::none(), nb::arg("chunk_cb") = nb::none());

  inf_m.def(
      "run_monte_carlo",
      [run_mc_impl](const std::shared_ptr<const tvb::ir::CompiledNetwork> &net,
                    const ProductPrior &prior,
                    const std::vector<McOverrideTarget> &overrides,
                    const std::vector<McFeatureSpec> &features,
                    const MonteCarloConfig &cfg, nb::object progress_cb,
                    nb::object chunk_cb) {
        if (!net || net->subnets.empty()) {
          throw std::invalid_argument(
              "run_monte_carlo: network must have at least one subnet");
        }
        tvb::ir::MonitorSpec ms;
        ms.kind = tvb::ir::MonitorKind::Raw;
        ms.subnet_idx = 0;
        ms.period = net->subnets[0].dt;
        for (size_t i = 0; i < net->subnets[0].voi_specs.size(); ++i) {
          ms.voi_indices.push_back(static_cast<int>(i));
        }
        auto plan = tvb::ir::plan_monitors(net, {ms});
        return run_mc_impl(net, plan, prior, overrides, features, cfg,
                           progress_cb, chunk_cb);
      },
      nb::arg("net"), nb::arg("prior"), nb::arg("overrides"),
      nb::arg("features"), nb::arg("cfg") = MonteCarloConfig{},
      nb::arg("progress_cb") = nb::none(), nb::arg("chunk_cb") = nb::none());

  // EstimatorParams & NpePosterior
  nb::class_<EstimatorParams>(inf_m, "EstimatorParams")
      .def(
          "__init__",
          [](EstimatorParams *self, int n_components, int n_blocks,
             nb::object hidden_dims, nb::object hidden_units,
             nb::object n_hidden_layers, int context_units, double alpha_limit,
             nb::object permute, int n_bins, double tail_bound, int d_model,
             int n_heads, int enc_n_blocks, int ffn_mult, nb::object attn_type,
             int seq_len, int token_dim, nb::object attn_bias,
             int ensemble_size) {
            EstimatorParams ep;
            ep.n_components = n_components;
            ep.n_blocks = n_blocks;
            ep.hidden_dims = parse_hidden_dims(hidden_dims, hidden_units,
                                               n_hidden_layers, {32, 32});
            ep.context_units = context_units;
            ep.alpha_limit = alpha_limit;
            ep.permute = parse_permute_kind(permute);
            ep.n_bins = n_bins;
            ep.tail_bound = tail_bound;
            ep.d_model = d_model;
            ep.n_heads = n_heads;
            ep.enc_n_blocks = enc_n_blocks;
            ep.ffn_mult = ffn_mult;
            ep.attn_type = parse_attn_type(attn_type);
            ep.seq_len = seq_len;
            ep.token_dim = token_dim;
            if (!attn_bias.is_none()) {
              if (seq_len <= 0) {
                throw std::invalid_argument(
                    "EstimatorParams: seq_len > 0 required with attn_bias");
              }
              extract_attn_bias<float>(attn_bias, seq_len, n_heads, ep.attn_bias,
                                       ep.attn_bias_heads);
            }
            ep.ensemble_size = ensemble_size;
            new (self) EstimatorParams(std::move(ep));
          },
          nb::arg("n_components") = 5, nb::arg("n_blocks") = 5,
          nb::arg("hidden_dims") = nb::none(),
          nb::arg("hidden_units") = nb::none(),
          nb::arg("n_hidden_layers") = nb::none(),
          nb::arg("context_units") = 16, nb::arg("alpha_limit") = 7.0,
          nb::arg("permute") = nb::none(), nb::arg("n_bins") = 8,
          nb::arg("tail_bound") = 4.0, nb::arg("d_model") = 32,
          nb::arg("n_heads") = 2, nb::arg("enc_n_blocks") = 2,
          nb::arg("ffn_mult") = 2, nb::arg("attn_type") = nb::none(),
          nb::arg("seq_len") = 0, nb::arg("token_dim") = 0,
          nb::arg("attn_bias") = nb::none(), nb::arg("ensemble_size") = 1)
      .def_rw("n_components", &EstimatorParams::n_components)
      .def_rw("n_blocks", &EstimatorParams::n_blocks)
      .def_rw("hidden_dims", &EstimatorParams::hidden_dims)
      .def_rw("context_units", &EstimatorParams::context_units)
      .def_rw("alpha_limit", &EstimatorParams::alpha_limit)
      .def_rw("permute", &EstimatorParams::permute)
      .def_rw("n_bins", &EstimatorParams::n_bins)
      .def_rw("tail_bound", &EstimatorParams::tail_bound)
      .def_rw("d_model", &EstimatorParams::d_model)
      .def_rw("n_heads", &EstimatorParams::n_heads)
      .def_rw("enc_n_blocks", &EstimatorParams::enc_n_blocks)
      .def_rw("ffn_mult", &EstimatorParams::ffn_mult)
      .def_rw("attn_type", &EstimatorParams::attn_type)
      .def_rw("seq_len", &EstimatorParams::seq_len)
      .def_rw("token_dim", &EstimatorParams::token_dim)
      .def_rw("ensemble_size", &EstimatorParams::ensemble_size);

  nb::class_<NpePosterior>(inf_m, "NpePosterior")
      .def(nb::init<>())
      .def_prop_ro("prior", &NpePosterior::prior)
      .def_prop_ro("standardizer", &NpePosterior::standardizer)
      .def_prop_ro("ensemble_size", &NpePosterior::ensemble_size)
      .def_prop_ro("n_train", &NpePosterior::n_train)
      .def_prop_ro("param_dim", &NpePosterior::param_dim)
      .def_prop_ro("feature_dim", &NpePosterior::feature_dim)
      .def_prop_ro("seq_len", &NpePosterior::seq_len)
      .def_prop_ro("token_dim", &NpePosterior::token_dim)
      .def_prop_ro("is_token_mode", &NpePosterior::is_token_mode)
      .def_prop_ro("is_trained", &NpePosterior::is_trained)
      .def_prop_ro("est_kind", &NpePosterior::est_kind)
      .def_prop_ro("loss_histories", &NpePosterior::loss_histories)
      .def_prop_ro("val_loss_histories", &NpePosterior::val_loss_histories)
      .def(
          "fit",
          [](nb::handle self_h, const ProductPrior &prior, nb::handle theta_h,
             nb::handle x_h, nb::object est_kind_h, EstimatorParams est_params,
             const TrainConfig &train_cfg, nb::object attn_bias_h) -> nb::object {
            auto &self = nb::cast<NpePosterior &>(self_h);
            const CdeKind kind = parse_cde_kind(est_kind_h);
            std::vector<size_t> tsh, xsh;
            auto th = extract_fp_array<double>(theta_h, tsh);
            const int D = prior.dim();
            if (tsh.size() != 2 || static_cast<int>(tsh[1]) != D) {
              throw std::invalid_argument(
                  "NpePosterior.fit: theta must have shape (N, prior.dim)");
            }
            const int64_t N = static_cast<int64_t>(tsh[0]);
            std::vector<double> xv;
            int F_in = 0;
            if (!x_h.is_none()) {
              xv = extract_fp_array<double>(x_h, xsh);
              if (xsh.size() == 3) {
                if (static_cast<int64_t>(xsh[0]) != N) {
                  throw std::invalid_argument("x_seq row count mismatch");
                }
                est_params.seq_len = static_cast<int>(xsh[1]);
                est_params.token_dim = static_cast<int>(xsh[2]);
                F_in = est_params.seq_len * est_params.token_dim;
              } else if (xsh.size() == 2) {
                if (static_cast<int64_t>(xsh[0]) != N) {
                  throw std::invalid_argument("x row count mismatch");
                }
                F_in = static_cast<int>(xsh[1]);
              } else {
                throw std::invalid_argument("x must be 2D or 3D");
              }
            }
            if (!attn_bias_h.is_none()) {
              if (kind != CdeKind::AttnMAF) {
                throw std::invalid_argument(
                    "NpePosterior.fit: attn_bias is only supported for AttnMAF");
              }
              if (est_params.seq_len <= 0) {
                throw std::invalid_argument(
                    "NpePosterior.fit: seq_len must be > 0 when attn_bias is passed");
              }
              extract_attn_bias<float>(attn_bias_h, est_params.seq_len,
                                       est_params.n_heads, est_params.attn_bias,
                                       est_params.attn_bias_heads);
            }
            {
              nb::gil_scoped_release nogil;
              self.fit(prior, th.data(), xv.empty() ? nullptr : xv.data(), N,
                       F_in, kind, std::move(est_params), train_cfg);
            }
            return nb::borrow<nb::object>(self_h);
          },
          nb::arg("prior"), nb::arg("theta"), nb::arg("x"),
          nb::arg("est_kind") = CdeKind::MAF,
          nb::arg("est_params") = EstimatorParams{},
          nb::arg("train_cfg") = TrainConfig{},
          nb::arg("attn_bias") = nb::none())
      .def(
          "sample",
          [](const NpePosterior &self, nb::handle x_obs_h, int64_t n_samples,
             uint64_t seed, nb::handle attn_bias_h) {
            validate_npe_ready(self);
            if (n_samples <= 0) {
              throw std::invalid_argument("NpePosterior.sample: n_samples <= 0");
            }
            const int D = self.param_dim();
            const int F = self.feature_dim();
            std::vector<size_t> xsh;
            std::vector<double> xv;
            bool single = false;
            int64_t n_cond = 1;
            if (F == 0 && x_obs_h.is_none()) {
              single = true;
            } else {
              xv = extract_fp_array<double>(x_obs_h, xsh);
              if (self.is_token_mode() && xsh.size() == 2 &&
                  xsh[0] == static_cast<size_t>(self.seq_len()) &&
                  xsh[1] == static_cast<size_t>(self.token_dim())) {
                single = true;
                n_cond = 1;
              } else if (self.is_token_mode() && xsh.size() == 3 &&
                         xsh[1] == static_cast<size_t>(self.seq_len()) &&
                         xsh[2] == static_cast<size_t>(self.token_dim())) {
                n_cond = static_cast<int64_t>(xsh[0]);
              } else if (xsh.size() == 1 && xsh[0] == static_cast<size_t>(F)) {
                single = true;
                n_cond = 1;
              } else if (xsh.size() == 2 && xsh[1] == static_cast<size_t>(F)) {
                n_cond = static_cast<int64_t>(xsh[0]);
              } else {
                throw std::invalid_argument("x_obs shape mismatch");
              }
            }
            if (n_cond <= 0) {
              throw std::invalid_argument("NpePosterior.sample: n_cond <= 0");
            }
            std::vector<double> ab;
            int ab_heads = 0;
            extract_npe_attn_bias(self, attn_bias_h, ab, ab_heads);
            std::vector<double> out(checked_mul_sz(
                checked_mul_sz(static_cast<size_t>(n_cond),
                               static_cast<size_t>(n_samples),
                               "NpePosterior::sample: n_cond * n_samples"),
                static_cast<size_t>(D), "NpePosterior::sample: out"));
            {
              nb::gil_scoped_release nogil;
              self.sample(xv.empty() ? nullptr : xv.data(), n_cond, n_samples,
                          seed, out.data(),
                          ab.empty() ? nullptr : ab.data(), ab_heads);
            }
            if (single) {
              return vec_to_ndarray(
                  out, {static_cast<size_t>(n_samples), static_cast<size_t>(D)});
            }
            return vec_to_ndarray(
                out, {static_cast<size_t>(n_cond),
                      static_cast<size_t>(n_samples), static_cast<size_t>(D)});
          },
          nb::arg("x_obs"), nb::arg("n_samples"), nb::arg("seed") = uint64_t{0},
          nb::arg("attn_bias") = nb::none())
      .def(
          "log_prob",
          [](const NpePosterior &self, nb::handle theta_h, nb::handle x_obs_h,
             nb::handle attn_bias_h) {
            validate_npe_ready(self);
            std::vector<double> th, xv;
            int64_t N = 0;
            bool x_single = false;
            prepare_npe_eval_inputs(self, theta_h, x_obs_h, th, xv, N,
                                    x_single);
            std::vector<double> ab;
            int ab_heads = 0;
            extract_npe_attn_bias(self, attn_bias_h, ab, ab_heads);
            std::vector<double> lp(static_cast<size_t>(N));
            {
              nb::gil_scoped_release nogil;
              self.log_prob(th.data(), xv.empty() ? nullptr : xv.data(), N,
                            x_single, lp.data(),
                            ab.empty() ? nullptr : ab.data(), ab_heads);
            }
            return vec_to_ndarray(lp, {static_cast<size_t>(N)});
          },
          nb::arg("theta"), nb::arg("x_obs"), nb::arg("attn_bias") = nb::none())
      .def(
          "grad_log_prob",
          [](const NpePosterior &self, nb::handle theta_h, nb::handle x_obs_h,
             nb::handle attn_bias_h) {
            validate_npe_ready(self);
            const int D = self.param_dim();
            std::vector<double> th, xv;
            int64_t N = 0;
            bool x_single = false;
            prepare_npe_eval_inputs(self, theta_h, x_obs_h, th, xv, N,
                                    x_single);
            std::vector<double> ab;
            int ab_heads = 0;
            extract_npe_attn_bias(self, attn_bias_h, ab, ab_heads);
            std::vector<double> grad(checked_mul_sz(
                static_cast<size_t>(N), static_cast<size_t>(D),
                "NpePosterior::grad_log_prob"));
            {
              nb::gil_scoped_release nogil;
              self.grad_log_prob(th.data(), xv.empty() ? nullptr : xv.data(), N,
                                 x_single, grad.data(), nullptr,
                                 ab.empty() ? nullptr : ab.data(), ab_heads);
            }
            return vec_to_ndarray(
                grad, {static_cast<size_t>(N), static_cast<size_t>(D)});
          },
          nb::arg("theta"), nb::arg("x_obs"), nb::arg("attn_bias") = nb::none())
      .def(
          "log_prob_and_score",
          [](const NpePosterior &self, nb::handle theta_h, nb::handle x_obs_h,
             nb::handle attn_bias_h) {
            validate_npe_ready(self);
            const int D = self.param_dim();
            std::vector<double> th, xv;
            int64_t N = 0;
            bool x_single = false;
            prepare_npe_eval_inputs(self, theta_h, x_obs_h, th, xv, N,
                                    x_single);
            std::vector<double> ab;
            int ab_heads = 0;
            extract_npe_attn_bias(self, attn_bias_h, ab, ab_heads);
            std::vector<double> lp(static_cast<size_t>(N));
            std::vector<double> grad(checked_mul_sz(
                static_cast<size_t>(N), static_cast<size_t>(D),
                "NpePosterior::log_prob_and_score"));
            {
              nb::gil_scoped_release nogil;
              self.log_prob_and_score(th.data(),
                                      xv.empty() ? nullptr : xv.data(), N,
                                      x_single, lp.data(), grad.data(),
                                      ab.empty() ? nullptr : ab.data(),
                                      ab_heads);
            }
            return nb::make_tuple(
                vec_to_ndarray(lp, {static_cast<size_t>(N)}),
                vec_to_ndarray(grad,
                               {static_cast<size_t>(N), static_cast<size_t>(D)}));
          },
          nb::arg("theta"), nb::arg("x_obs"), nb::arg("attn_bias") = nb::none())
      .def(
          "active_subspace",
          [](const NpePosterior &self, nb::handle x_obs_h,
             nb::handle theta_samples_h, nb::handle attn_bias_h) {
            validate_npe_ready(self);
            const int D = self.param_dim();
            std::vector<size_t> tsh;
            auto th = extract_fp_array<double>(theta_samples_h, tsh);
            if (tsh.size() != 2 || tsh[1] != static_cast<size_t>(D)) {
              throw std::invalid_argument("theta_samples must have shape (S, D)");
            }
            const int64_t S = static_cast<int64_t>(tsh[0]);
            std::vector<double> xv = extract_npe_x_obs_single(self, x_obs_h);
            std::vector<double> ab;
            int ab_heads = 0;
            extract_npe_attn_bias(self, attn_bias_h, ab, ab_heads);
            std::vector<double> H, evals, evecs;
            {
              nb::gil_scoped_release nogil;
              self.active_subspace_matrix(xv.empty() ? nullptr : xv.data(),
                                          th.data(), S, H, evals, evecs,
                                          ab.empty() ? nullptr : ab.data(),
                                          ab_heads);
            }
            return nb::make_tuple(
                vec_to_ndarray(evals, {static_cast<size_t>(D)}),
                vec_to_ndarray(evecs,
                               {static_cast<size_t>(D), static_cast<size_t>(D)}));
          },
          nb::arg("x_obs"), nb::arg("theta_samples"),
          nb::arg("attn_bias") = nb::none())
      .def("to_bytes",
           [](const NpePosterior &self) {
             auto raw = self.to_bytes();
             return nb::bytes(raw.data(), raw.size());
           })
      .def_static(
          "from_bytes",
          [](const nb::bytes &data) {
            return NpePosterior::from_bytes(
                reinterpret_cast<const uint8_t *>(data.data()), data.size());
          },
          nb::arg("data"));

  // Parallel Calibration & MCMC Diagnostics
  inf_m.def(
      "sbc_ranks",
      [](const NpePosterior &posterior, nb::handle theta_true_h,
         nb::handle x_obs_h, int64_t n_posterior_samples, uint64_t seed,
         int n_threads, nb::handle attn_bias_h) {
        validate_npe_ready(posterior);
        const int D = posterior.param_dim();
        std::vector<size_t> tsh;
        auto th = extract_fp_array<double>(theta_true_h, tsh);
        if (tsh.size() != 2 || tsh[1] != static_cast<size_t>(D)) {
          throw std::invalid_argument("theta_true must have shape (N_cal, D)");
        }
        const int64_t n_cal = static_cast<int64_t>(tsh[0]);
        auto xv = extract_npe_x_obs_batch(posterior, x_obs_h, n_cal);
        std::vector<double> ab;
        int ab_heads = 0;
        extract_npe_attn_bias(posterior, attn_bias_h, ab, ab_heads);
        std::vector<int64_t> ranks;
        {
          nb::gil_scoped_release nogil;
          ranks = sbc_ranks_parallel(posterior, th.data(),
                                     xv.empty() ? nullptr : xv.data(), n_cal,
                                     n_posterior_samples, seed, n_threads,
                                     ab.empty() ? nullptr : ab.data(), ab_heads);
        }
        return vec_to_ndarray(
            ranks, {static_cast<size_t>(n_cal), static_cast<size_t>(D)});
      },
      nb::arg("posterior"), nb::arg("theta_true"), nb::arg("x_obs"),
      nb::arg("n_posterior_samples"), nb::arg("seed") = uint64_t{0},
      nb::arg("n_threads") = 0, nb::arg("attn_bias") = nb::none());

  inf_m.def(
      "hpd_coverage",
      [](const NpePosterior &posterior, nb::handle theta_true_h,
         nb::handle x_obs_h, nb::handle levels_h, int64_t n_samples,
         uint64_t seed, int n_threads, nb::handle attn_bias_h) {
        validate_npe_ready(posterior);
        const int D = posterior.param_dim();
        std::vector<size_t> tsh, lsh;
        auto th = extract_fp_array<double>(theta_true_h, tsh);
        if (tsh.size() != 2 || tsh[1] != static_cast<size_t>(D)) {
          throw std::invalid_argument("theta_true must have shape (N_cal, D)");
        }
        const int64_t n_cal = static_cast<int64_t>(tsh[0]);
        auto xv = extract_npe_x_obs_batch(posterior, x_obs_h, n_cal);
        auto lvls = extract_fp_array<double>(levels_h, lsh);
        if (lvls.empty()) {
          throw std::invalid_argument("levels must not be empty");
        }
        std::vector<double> ab;
        int ab_heads = 0;
        extract_npe_attn_bias(posterior, attn_bias_h, ab, ab_heads);
        std::vector<double> cov;
        {
          nb::gil_scoped_release nogil;
          cov = hpd_coverage_parallel(posterior, th.data(),
                                      xv.empty() ? nullptr : xv.data(), n_cal,
                                      lvls.data(), static_cast<int>(lvls.size()),
                                      n_samples, seed, n_threads,
                                      ab.empty() ? nullptr : ab.data(), ab_heads);
        }
        return vec_to_ndarray(cov, {lvls.size()});
      },
      nb::arg("posterior"), nb::arg("theta_true"), nb::arg("x_obs"),
      nb::arg("levels"), nb::arg("n_samples") = int64_t{200},
      nb::arg("seed") = uint64_t{0}, nb::arg("n_threads") = 0,
      nb::arg("attn_bias") = nb::none());

  inf_m.def(
      "evaluate_calibration_core",
      [](const NpePosterior &posterior, nb::handle theta_true_h,
         nb::handle x_obs_h, nb::handle levels_h, int64_t n_samples,
         nb::handle prior_std_h, uint64_t seed, int n_threads,
         nb::handle attn_bias_h) -> nb::dict {
        validate_npe_ready(posterior);
        const int D = posterior.param_dim();
        std::vector<size_t> tsh, lsh, psh;
        auto th = extract_fp_array<double>(theta_true_h, tsh);
        if (tsh.size() != 2 || tsh[1] != static_cast<size_t>(D)) {
          throw std::invalid_argument("theta_true must have shape (N_cal, D)");
        }
        const int64_t n_cal = static_cast<int64_t>(tsh[0]);
        auto xv = extract_npe_x_obs_batch(posterior, x_obs_h, n_cal);
        auto lvls = extract_fp_array<double>(levels_h, lsh);
        if (lsh.size() != 1 || lvls.empty()) {
          throw std::invalid_argument("levels must be a non-empty 1D array");
        }
        auto pstd = extract_fp_array<double>(prior_std_h, psh);
        if (!((psh.size() == 1 || (psh.empty() && D == 1)) &&
              pstd.size() == static_cast<size_t>(D))) {
          throw std::invalid_argument("prior_std must have shape (D,)");
        }
        std::vector<double> ab;
        int ab_heads = 0;
        extract_npe_attn_bias(posterior, attn_bias_h, ab, ab_heads);
        CalibrationCoreResult res;
        {
          nb::gil_scoped_release nogil;
          res = evaluate_calibration_core(
              posterior, th.data(), xv.empty() ? nullptr : xv.data(), n_cal,
              lvls.data(), static_cast<int>(lvls.size()), n_samples,
              pstd.data(), seed, n_threads,
              ab.empty() ? nullptr : ab.data(), ab_heads);
        }
        nb::dict out;
        out["sbc_ranks"] = vec_to_ndarray(
            res.sbc_ranks, {static_cast<size_t>(n_cal), static_cast<size_t>(D)});
        out["central_coverage"] = vec_to_ndarray(
            res.central_coverage, {lvls.size(), static_cast<size_t>(D)});
        out["hpd_coverage"] = vec_to_ndarray(res.hpd_coverage, {lvls.size()});
        out["shrinkage"] = vec_to_ndarray(
            res.shrinkage, {static_cast<size_t>(n_cal), static_cast<size_t>(D)});
        out["zscore"] = vec_to_ndarray(
            res.zscore, {static_cast<size_t>(n_cal), static_cast<size_t>(D)});
        return out;
      },
      nb::arg("posterior"), nb::arg("theta_true"), nb::arg("x_obs"),
      nb::arg("levels"), nb::arg("n_samples"), nb::arg("prior_std"),
      nb::arg("seed") = uint64_t{0}, nb::arg("n_threads") = 0,
      nb::arg("attn_bias") = nb::none());

  // Overload 1 (checked first): central_coverage(ranks [N_cal, D], n_samples, levels)
  inf_m.def(
      "central_coverage",
      [](nb::handle ranks_h, int64_t n_samples, nb::handle levels_h) {
        std::vector<size_t> rsh, lsh;
        auto rks = extract_i64_array(ranks_h, rsh);
        auto lvls = extract_fp_array<double>(levels_h, lsh);
        if (rsh.size() != 2) {
          throw std::invalid_argument("ranks must be 2D (N_cal, D)");
        }
        const int64_t n_cal = static_cast<int64_t>(rsh[0]);
        const int D = static_cast<int>(rsh[1]);
        std::vector<double> cov;
        {
          nb::gil_scoped_release nogil;
          cov = central_coverage_from_ranks(rks.data(), n_cal, D, n_samples,
                                            lvls.data(),
                                            static_cast<int>(lvls.size()));
        }
        return vec_to_ndarray(cov, {lvls.size(), static_cast<size_t>(D)});
      },
      nb::arg("ranks"), nb::arg("n_samples"), nb::arg("levels"));

  // Overload 2: central_coverage(samples [N_cal, S, D], theta_true [N_cal, D], levels)
  inf_m.def(
      "central_coverage",
      [](nb::handle samples_h, nb::handle theta_true_h, nb::handle levels_h) {
        std::vector<size_t> ssh, tsh, lsh;
        auto smp = extract_fp_array<double>(samples_h, ssh);
        auto th = extract_fp_array<double>(theta_true_h, tsh);
        auto lvls = extract_fp_array<double>(levels_h, lsh);
        if (ssh.size() != 3 || tsh.size() != 2 || ssh[0] != tsh[0] ||
            ssh[2] != tsh[1]) {
          throw std::invalid_argument(
              "central_coverage: samples must be (N_cal, S, D) and theta_true (N_cal, D)");
        }
        const int64_t n_cal = static_cast<int64_t>(ssh[0]);
        const int64_t n_samp = static_cast<int64_t>(ssh[1]);
        const int D = static_cast<int>(ssh[2]);
        std::vector<double> cov;
        {
          nb::gil_scoped_release nogil;
          cov = central_coverage(smp.data(), th.data(), n_cal, n_samp, D,
                                 lvls.data(), static_cast<int>(lvls.size()));
        }
        return vec_to_ndarray(cov, {lvls.size(), static_cast<size_t>(D)});
      },
      nb::arg("samples"), nb::arg("theta_true"), nb::arg("levels"));

  inf_m.def(
      "shrinkage_zscore",
      [](nb::handle samples_h, nb::handle theta_true_h, nb::handle prior_std_h) {
        std::vector<size_t> ssh, tsh, psh;
        auto smp = extract_fp_array<double>(samples_h, ssh);
        auto th = extract_fp_array<double>(theta_true_h, tsh);
        auto ps = extract_fp_array<double>(prior_std_h, psh);
        int64_t n_cal = 1, n_samp = 0;
        int D = 0;
        bool is_2d = false;
        if (ssh.size() == 2) {
          is_2d = true;
          n_cal = 1;
          n_samp = static_cast<int64_t>(ssh[0]);
          D = static_cast<int>(ssh[1]);
          if (th.size() != static_cast<size_t>(D)) {
            throw std::invalid_argument("theta_true length mismatch");
          }
        } else if (ssh.size() == 3) {
          n_cal = static_cast<int64_t>(ssh[0]);
          n_samp = static_cast<int64_t>(ssh[1]);
          D = static_cast<int>(ssh[2]);
          if (tsh.size() != 2 || static_cast<int64_t>(tsh[0]) != n_cal ||
              static_cast<int>(tsh[1]) != D) {
            throw std::invalid_argument("theta_true shape mismatch");
          }
        } else {
          throw std::invalid_argument(
              "samples must be (S, D) or (N_cal, S, D)");
        }
        if (ps.size() != static_cast<size_t>(D)) {
          throw std::invalid_argument("prior_std length mismatch");
        }
        std::vector<double> shr, zs;
        {
          nb::gil_scoped_release nogil;
          shrinkage_zscore(smp.data(), th.data(), ps.data(), n_cal, n_samp, D,
                           shr, zs);
        }
        if (is_2d) {
          return nb::make_tuple(
              vec_to_ndarray(shr, {static_cast<size_t>(D)}),
              vec_to_ndarray(zs, {static_cast<size_t>(D)}));
        }
        return nb::make_tuple(
            vec_to_ndarray(shr, {static_cast<size_t>(n_cal), static_cast<size_t>(D)}),
            vec_to_ndarray(zs, {static_cast<size_t>(n_cal), static_cast<size_t>(D)}));
      },
      nb::arg("samples"), nb::arg("theta_true"), nb::arg("prior_std"));

  inf_m.def(
      "active_subspace",
      [](const NpePosterior &posterior, nb::handle x_obs_h,
         nb::handle theta_samples_h, nb::handle attn_bias_h) {
        validate_npe_ready(posterior);
        const int D = posterior.param_dim();
        std::vector<size_t> tsh;
        auto th = extract_fp_array<double>(theta_samples_h, tsh);
        if (tsh.size() != 2 || tsh[1] != static_cast<size_t>(D)) {
          throw std::invalid_argument("theta_samples must have shape (S, D)");
        }
        const int64_t S = static_cast<int64_t>(tsh[0]);
        std::vector<double> xv = extract_npe_x_obs_single(posterior, x_obs_h);
        std::vector<double> ab;
        int ab_heads = 0;
        extract_npe_attn_bias(posterior, attn_bias_h, ab, ab_heads);
        std::vector<double> H, evals, evecs;
        {
          nb::gil_scoped_release nogil;
          posterior.active_subspace_matrix(
              xv.empty() ? nullptr : xv.data(), th.data(), S, H, evals, evecs,
              ab.empty() ? nullptr : ab.data(), ab_heads);
        }
        return nb::make_tuple(
            vec_to_ndarray(evals, {static_cast<size_t>(D)}),
            vec_to_ndarray(evecs,
                           {static_cast<size_t>(D), static_cast<size_t>(D)}));
      },
      nb::arg("posterior"), nb::arg("x_obs"), nb::arg("theta_samples"),
      nb::arg("attn_bias") = nb::none());

  auto parse_chains_dims = [](nb::handle chains_h, std::vector<double> &buf,
                              int64_t &nc, int64_t &nd, int &dim) {
    std::vector<size_t> sh;
    buf = extract_fp_array<double>(chains_h, sh);
    if (sh.size() == 2) {
      nc = static_cast<int64_t>(sh[0]);
      nd = static_cast<int64_t>(sh[1]);
      dim = 1;
    } else if (sh.size() == 3) {
      nc = static_cast<int64_t>(sh[0]);
      nd = static_cast<int64_t>(sh[1]);
      dim = static_cast<int>(sh[2]);
    } else {
      throw std::invalid_argument(
          "chains must be 2D (n_chains, n_draws) or 3D (n_chains, n_draws, dim)");
    }
  };

  inf_m.def(
      "rhat",
      [parse_chains_dims](nb::handle chains_h) {
        std::vector<double> buf;
        int64_t nc = 0, nd = 0;
        int dim = 0;
        parse_chains_dims(chains_h, buf, nc, nd, dim);
        std::vector<double> out;
        {
          nb::gil_scoped_release nogil;
          out = rhat(buf.data(), nc, nd, dim);
        }
        return vec_to_ndarray(out, {static_cast<size_t>(dim)});
      },
      nb::arg("chains"));

  inf_m.def(
      "ess_bulk",
      [parse_chains_dims](nb::handle chains_h) {
        std::vector<double> buf;
        int64_t nc = 0, nd = 0;
        int dim = 0;
        parse_chains_dims(chains_h, buf, nc, nd, dim);
        std::vector<double> out;
        {
          nb::gil_scoped_release nogil;
          out = ess_bulk(buf.data(), nc, nd, dim);
        }
        return vec_to_ndarray(out, {static_cast<size_t>(dim)});
      },
      nb::arg("chains"));

  inf_m.def(
      "ess_tail",
      [parse_chains_dims](nb::handle chains_h) {
        std::vector<double> buf;
        int64_t nc = 0, nd = 0;
        int dim = 0;
        parse_chains_dims(chains_h, buf, nc, nd, dim);
        std::vector<double> out;
        {
          nb::gil_scoped_release nogil;
          out = ess_tail(buf.data(), nc, nd, dim);
        }
        return vec_to_ndarray(out, {static_cast<size_t>(dim)});
      },
      nb::arg("chains"));

}

}  // namespace tvb::cde
