// Nanobind bindings for TVB C++17 CDE submodule (_cpp.cde).

#include "nb_cde_common.hpp"

namespace tvb::cde {

namespace {
using namespace detail;

inline void extract_amaf_attn_bias(const AttnMafEstimator<float> &est,
                                   nb::handle bias_h,
                                   std::vector<float> &out_bias,
                                   int &out_heads) {
  out_bias.clear();
  out_heads = 0;
  if (bias_h.is_none()) return;
  if (est.attn_type() == AttnType::Linear) {
    throw std::invalid_argument(
        "AttnEncoder: attn_bias requires attn_type=Softmax");
  }
  extract_attn_bias<float>(bias_h, est.seq_len(), est.n_heads(), out_bias,
                           out_heads);
}

// Validate & reshape (theta, x) for 2D feature estimators (MDN / MAF / NSF).
template <typename T>
void prepare_theta_x(nb::handle theta_h, nb::handle x_h, int D, int F,
                     std::vector<T> &th, std::vector<T> &xv, int64_t &N_out,
                     bool allow_broadcast_x) {
  std::vector<size_t> th_sh, x_sh;
  th = extract_fp_array<T>(theta_h, th_sh);
  if (th_sh.size() == 1) {
    if (static_cast<int>(th_sh[0]) != D) {
      throw std::invalid_argument("1D theta length must match param_dim");
    }
    N_out = 1;
  } else if (th_sh.size() == 2) {
    if (static_cast<int>(th_sh[1]) != D) {
      throw std::invalid_argument("theta.shape[1] must match param_dim");
    }
    N_out = static_cast<int64_t>(th_sh[0]);
  } else {
    throw std::invalid_argument("theta must be 1D (D,) or 2D (N, D)");
  }
  if (N_out <= 0) {
    throw std::invalid_argument("theta must have at least 1 row");
  }

  if (F == 0 && x_h.is_none()) {
    xv.clear();
    return;
  }
  xv = extract_fp_array<T>(x_h, x_sh);
  if (x_sh.size() == 1) {
    if (static_cast<int>(x_sh[0]) != F) {
      throw std::invalid_argument("1D x length must match feature_dim");
    }
    if (N_out > 1) {
      if (!allow_broadcast_x) {
        throw std::invalid_argument("x row count must match theta");
      }
      std::vector<T> rep(static_cast<size_t>(N_out) * F);
      for (int64_t i = 0; i < N_out; ++i) {
        std::copy(xv.begin(), xv.end(),
                  rep.data() + static_cast<size_t>(i) * F);
      }
      xv.swap(rep);
    }
  } else if (x_sh.size() == 2) {
    if (static_cast<int>(x_sh[1]) != F) {
      throw std::invalid_argument("x.shape[1] must match feature_dim");
    }
    if (static_cast<int64_t>(x_sh[0]) == 1 && N_out > 1 && allow_broadcast_x) {
      std::vector<T> rep(static_cast<size_t>(N_out) * F);
      for (int64_t i = 0; i < N_out; ++i) {
        std::copy(xv.begin(), xv.end(),
                  rep.data() + static_cast<size_t>(i) * F);
      }
      xv.swap(rep);
    } else if (static_cast<int64_t>(x_sh[0]) != N_out) {
      throw std::invalid_argument("x.shape[0] must match theta.shape[0]");
    }
  } else {
    throw std::invalid_argument("x must be 1D (F,) or 2D (N, F)");
  }
}

template <typename T>
void prepare_theta_x_seq(nb::handle theta_h, nb::handle x_h, int D, int T_seq,
                         int d_tok, std::vector<T> &th, std::vector<T> &xv,
                         int64_t &N_out, bool allow_broadcast_x) {
  std::vector<size_t> th_sh, x_sh;
  th = extract_fp_array<T>(theta_h, th_sh);
  if (th_sh.size() == 1) {
    if (static_cast<int>(th_sh[0]) != D) {
      throw std::invalid_argument("1D theta length must match param_dim");
    }
    N_out = 1;
  } else if (th_sh.size() == 2) {
    if (static_cast<int>(th_sh[1]) != D) {
      throw std::invalid_argument("theta.shape[1] must match param_dim");
    }
    N_out = static_cast<int64_t>(th_sh[0]);
  } else {
    throw std::invalid_argument("theta must be 1D (D,) or 2D (N, D)");
  }
  if (N_out <= 0) {
    throw std::invalid_argument("theta must have at least 1 row");
  }

  const int F = T_seq * d_tok;
  xv = extract_fp_array<T>(x_h, x_sh);
  int64_t n_x = 0;
  if (x_sh.size() == 3) {
    if (static_cast<int>(x_sh[1]) != T_seq ||
        static_cast<int>(x_sh[2]) != d_tok) {
      throw std::invalid_argument(
          "x_seq 3D shape must be (N, seq_len, token_dim)");
    }
    n_x = static_cast<int64_t>(x_sh[0]);
  } else if (x_sh.size() == 2 && static_cast<int>(x_sh[0]) == T_seq &&
             static_cast<int>(x_sh[1]) == d_tok && allow_broadcast_x &&
             (N_out != T_seq || T_seq != F)) {
    n_x = 1;
  } else if (x_sh.size() == 2 && static_cast<int>(x_sh[1]) == F) {
    n_x = static_cast<int64_t>(x_sh[0]);
  } else if (x_sh.size() == 1 && static_cast<int>(x_sh[0]) == F) {
    n_x = 1;
  } else {
    throw std::invalid_argument(
        "x_seq shape must match (N, seq_len, token_dim), (seq_len, token_dim), "
        "or (N, seq_len * token_dim)");
  }

  if (n_x == 1 && N_out > 1 && allow_broadcast_x) {
    std::vector<T> rep(static_cast<size_t>(N_out) * F);
    for (int64_t i = 0; i < N_out; ++i) {
      std::copy(xv.begin(), xv.end(), rep.data() + static_cast<size_t>(i) * F);
    }
    xv.swap(rep);
  } else if (n_x != N_out) {
    throw std::invalid_argument("x_seq batch size must match theta");
  }
}

template <typename Est>
void bind_common_2d_cde_methods(nb::class_<Est> &cls) {
  cls.def_prop_ro("param_dim", &Est::param_dim)
      .def_prop_ro("feature_dim", &Est::feature_dim)
      .def_prop_ro("hidden_dims", &Est::hidden_dims)
      .def_prop_ro("is_trained", &Est::is_trained)
      .def_prop_ro("history", &Est::history)
      .def_prop_ro("loss_history", &Est::loss_history)
      .def_prop_ro("val_loss_history", &Est::val_loss_history)
      .def_prop_ro("best_epoch",
                   [](const Est &e) { return e.history().best_epoch; })
      .def_prop_ro("best_val_loss",
                   [](const Est &e) { return e.history().best_val_loss; })
      .def(
          "fit",
          [](nb::handle self_h, nb::handle theta_h, nb::handle x_h,
             const TrainConfig &cfg) -> nb::object {
            Est &self = nb::cast<Est &>(self_h);
            std::vector<float> th, xv;
            int64_t N = 0;
            prepare_theta_x<float>(theta_h, x_h, self.param_dim(),
                                   self.feature_dim(), th, xv, N, false);
            {
              nb::gil_scoped_release nogil;
              self.fit(th.data(), xv.empty() ? nullptr : xv.data(), N, cfg);
            }
            return nb::borrow<nb::object>(self_h);
          },
          nb::arg("theta"), nb::arg("x"), nb::arg("config") = TrainConfig{})
      .def(
          "sample",
          [](const Est &self, nb::handle x_h, int64_t n_samples,
             uint64_t seed) {
            if (n_samples <= 0) {
              throw std::invalid_argument("sample: n_samples must be > 0");
            }
            const int F = self.feature_dim();
            const int D = self.param_dim();
            std::vector<size_t> x_sh;
            std::vector<float> xv;
            bool single = false;
            int64_t n_cond = 1;
            if (F == 0 && x_h.is_none()) {
              single = true;
              n_cond = 1;
            } else {
              xv = extract_fp_array<float>(x_h, x_sh);
              if (x_sh.size() == 1) {
                if (static_cast<int>(x_sh[0]) != F) {
                  throw std::invalid_argument("1D x length must match feature_dim");
                }
                single = true;
                n_cond = 1;
              } else if (x_sh.size() == 2) {
                if (static_cast<int>(x_sh[1]) != F) {
                  throw std::invalid_argument("x.shape[1] must match feature_dim");
                }
                n_cond = static_cast<int64_t>(x_sh[0]);
              } else {
                throw std::invalid_argument("x must be 1D (F,) or 2D (M, F)");
              }
            }
            if (n_cond <= 0) {
              throw std::invalid_argument("sample: n_cond must be > 0");
            }
            std::vector<float> out(checked_mul_sz(
                checked_mul_sz(static_cast<size_t>(n_cond),
                               static_cast<size_t>(n_samples),
                               "sample: n_cond * n_samples"),
                static_cast<size_t>(D), "sample: out"));
            {
              nb::gil_scoped_release nogil;
              self.sample(xv.empty() ? nullptr : xv.data(), n_cond, n_samples,
                          seed, out.data());
            }
            if (single) {
              return vec_to_ndarray(
                  out, {static_cast<size_t>(n_samples), static_cast<size_t>(D)});
            }
            return vec_to_ndarray(
                out, {static_cast<size_t>(n_cond),
                      static_cast<size_t>(n_samples), static_cast<size_t>(D)});
          },
          nb::arg("x"), nb::arg("n_samples"), nb::arg("seed") = uint64_t{0})
      .def(
          "log_prob",
          [](const Est &self, nb::handle theta_h, nb::handle x_h) {
            std::vector<float> th, xv;
            int64_t N = 0;
            prepare_theta_x<float>(theta_h, x_h, self.param_dim(),
                                   self.feature_dim(), th, xv, N, true);
            std::vector<float> lp(static_cast<size_t>(N));
            {
              nb::gil_scoped_release nogil;
              self.log_prob(th.data(), xv.empty() ? nullptr : xv.data(), N,
                            lp.data());
            }
            return vec_to_ndarray(lp, {static_cast<size_t>(N)});
          },
          nb::arg("theta"), nb::arg("x"))
      .def(
          "grad_log_prob_theta",
          [](const Est &self, nb::handle theta_h, nb::handle x_h) {
            std::vector<float> th, xv;
            int64_t N = 0;
            prepare_theta_x<float>(theta_h, x_h, self.param_dim(),
                                   self.feature_dim(), th, xv, N, true);
            const int D = self.param_dim();
            std::vector<float> lp(static_cast<size_t>(N));
            std::vector<float> gth(static_cast<size_t>(N) * D);
            {
              nb::gil_scoped_release nogil;
              self.log_prob_and_grad_theta(th.data(),
                                           xv.empty() ? nullptr : xv.data(), N,
                                           lp.data(), gth.data());
            }
            return vec_to_ndarray(
                gth, {static_cast<size_t>(N), static_cast<size_t>(D)});
          },
          nb::arg("theta"), nb::arg("x"))
      .def(
          "log_prob_and_grad_theta",
          [](const Est &self, nb::handle theta_h, nb::handle x_h) {
            std::vector<float> th, xv;
            int64_t N = 0;
            prepare_theta_x<float>(theta_h, x_h, self.param_dim(),
                                   self.feature_dim(), th, xv, N, true);
            const int D = self.param_dim();
            std::vector<float> lp(static_cast<size_t>(N));
            std::vector<float> gth(static_cast<size_t>(N) * D);
            {
              nb::gil_scoped_release nogil;
              self.log_prob_and_grad_theta(th.data(),
                                           xv.empty() ? nullptr : xv.data(), N,
                                           lp.data(), gth.data());
            }
            return nb::make_tuple(
                vec_to_ndarray(lp, {static_cast<size_t>(N)}),
                vec_to_ndarray(gth,
                               {static_cast<size_t>(N), static_cast<size_t>(D)}));
          },
          nb::arg("theta"), nb::arg("x"))
      .def(
          "log_prob_and_grad_theta_x",
          [](const Est &self, nb::handle theta_h, nb::handle x_h) {
            std::vector<float> th, xv;
            int64_t N = 0;
            prepare_theta_x<float>(theta_h, x_h, self.param_dim(),
                                   self.feature_dim(), th, xv, N, true);
            const int D = self.param_dim();
            const int F = self.feature_dim();
            std::vector<float> lp(static_cast<size_t>(N));
            std::vector<float> gth(static_cast<size_t>(N) * D);
            std::vector<float> gx(static_cast<size_t>(N) * F);
            {
              nb::gil_scoped_release nogil;
              self.log_prob_and_grad_theta_x(
                  th.data(), xv.empty() ? nullptr : xv.data(), N, lp.data(),
                  gth.data(), gx.empty() ? nullptr : gx.data());
            }
            return nb::make_tuple(
                vec_to_ndarray(lp, {static_cast<size_t>(N)}),
                vec_to_ndarray(gth,
                               {static_cast<size_t>(N), static_cast<size_t>(D)}),
                vec_to_ndarray(gx,
                               {static_cast<size_t>(N), static_cast<size_t>(F)}));
          },
          nb::arg("theta"), nb::arg("x"))
      .def("to_bytes",
           [](const Est &self) {
             auto raw = self.to_bytes();
             return nb::bytes(raw.data(), raw.size());
           })
      .def_static(
          "from_bytes",
          [](const nb::bytes &data) {
            return Est::from_bytes(
                reinterpret_cast<const uint8_t *>(data.data()), data.size());
          },
          nb::arg("data"));
}

}  // namespace

void bind_cde_submodule(nb::module_ &m) {
  // -------------------------------------------------------------------------
  // Submodule _cpp.cde
  // -------------------------------------------------------------------------
  auto cde_m = m.def_submodule(
      "cde", "Zero-dependency C++17 Conditional Density Estimators (MDN, MAF, NSF, AttnMAF)");

  nb::enum_<CdeKind>(cde_m, "CdeKind")
      .value("MDN", CdeKind::MDN)
      .value("MAF", CdeKind::MAF)
      .value("NSF", CdeKind::NSF)
      .value("AttnMAF", CdeKind::AttnMAF);

  nb::enum_<PermuteKind>(cde_m, "PermuteKind")
      .value("Alternating", PermuteKind::Alternating)
      .value("Random", PermuteKind::Random)
      .value("None", PermuteKind::None);

  nb::enum_<AttnType>(cde_m, "AttnType")
      .value("Softmax", AttnType::Softmax)
      .value("Linear", AttnType::Linear);

  nb::class_<TrainHistory>(cde_m, "TrainHistory")
      .def(nb::init<>())
      .def_ro("loss_history", &TrainHistory::loss_history)
      .def_ro("val_loss_history", &TrainHistory::val_loss_history)
      .def_ro("best_epoch", &TrainHistory::best_epoch)
      .def_ro("best_val_loss", &TrainHistory::best_val_loss);

  nb::class_<TrainConfig>(cde_m, "TrainConfig")
      .def(
          "__init__",
          [](TrainConfig *self, nb::object hidden_dims,
             nb::object hidden_units, nb::object n_hidden_layers, int n_epochs,
             int batch_size, double learning_rate, double weight_decay,
             double clip_norm, double validation_fraction, int eval_every,
             int patience, uint64_t seed, int n_threads, bool verbose) {
            TrainConfig cfg;
            cfg.hidden_dims = parse_hidden_dims(hidden_dims, hidden_units,
                                                n_hidden_layers, {});
            cfg.n_epochs = n_epochs;
            cfg.batch_size = batch_size;
            cfg.learning_rate = learning_rate;
            cfg.weight_decay = weight_decay;
            cfg.clip_norm = clip_norm;
            cfg.validation_fraction = validation_fraction;
            cfg.eval_every = eval_every;
            cfg.patience = patience;
            cfg.seed = seed;
            cfg.n_threads = n_threads;
            cfg.verbose = verbose;
            new (self) TrainConfig(std::move(cfg));
          },
          nb::arg("hidden_dims") = nb::none(),
          nb::arg("hidden_units") = nb::none(),
          nb::arg("n_hidden_layers") = nb::none(), nb::arg("n_epochs") = 200,
          nb::arg("batch_size") = 256, nb::arg("learning_rate") = 1e-3,
          nb::arg("weight_decay") = 0.0, nb::arg("clip_norm") = 5.0,
          nb::arg("validation_fraction") = 0.1, nb::arg("eval_every") = 1,
          nb::arg("patience") = 10, nb::arg("seed") = uint64_t{0},
          nb::arg("n_threads") = 0, nb::arg("verbose") = false)
      .def_rw("hidden_dims", &TrainConfig::hidden_dims)
      .def_rw("n_epochs", &TrainConfig::n_epochs)
      .def_rw("batch_size", &TrainConfig::batch_size)
      .def_rw("learning_rate", &TrainConfig::learning_rate)
      .def_rw("weight_decay", &TrainConfig::weight_decay)
      .def_rw("clip_norm", &TrainConfig::clip_norm)
      .def_rw("validation_fraction", &TrainConfig::validation_fraction)
      .def_rw("eval_every", &TrainConfig::eval_every)
      .def_rw("patience", &TrainConfig::patience)
      .def_rw("seed", &TrainConfig::seed)
      .def_rw("n_threads", &TrainConfig::n_threads)
      .def_rw("verbose", &TrainConfig::verbose);

  auto mdn_cls = nb::class_<MdnEstimator<float>>(cde_m, "MDNEstimator");
  mdn_cls
      .def(
          "__init__",
          [](MdnEstimator<float> *self, int param_dim, int feature_dim,
             int n_components, nb::object hidden_dims, nb::object hidden_units,
             nb::object n_hidden_layers, double diag_floor,
             double log_diag_limit) {
            auto hdims = parse_hidden_dims(hidden_dims, hidden_units,
                                           n_hidden_layers, {32, 32});
            new (self) MdnEstimator<float>(param_dim, feature_dim, n_components,
                                           std::move(hdims), diag_floor,
                                           log_diag_limit);
          },
          nb::arg("param_dim"), nb::arg("feature_dim"),
          nb::arg("n_components") = 5, nb::arg("hidden_dims") = nb::none(),
          nb::arg("hidden_units") = nb::none(),
          nb::arg("n_hidden_layers") = nb::none(), nb::arg("diag_floor") = 1e-4,
          nb::arg("log_diag_limit") = 20.0)
      .def_prop_ro("n_components", &MdnEstimator<float>::n_components);
  bind_common_2d_cde_methods(mdn_cls);

  auto maf_cls = nb::class_<MafEstimator<float>>(cde_m, "MAFEstimator");
  maf_cls
      .def(
          "__init__",
          [](MafEstimator<float> *self, int param_dim, int feature_dim,
             int n_blocks, nb::object hidden_dims, nb::object hidden_units,
             nb::object n_hidden_layers, int context_units, double alpha_limit,
             nb::object permute) {
            auto hdims = parse_hidden_dims(hidden_dims, hidden_units,
                                           n_hidden_layers, {32, 32});
            new (self) MafEstimator<float>(
                param_dim, feature_dim, n_blocks, std::move(hdims),
                context_units, alpha_limit, parse_permute_kind(permute));
          },
          nb::arg("param_dim"), nb::arg("feature_dim"), nb::arg("n_blocks") = 5,
          nb::arg("hidden_dims") = nb::none(),
          nb::arg("hidden_units") = nb::none(),
          nb::arg("n_hidden_layers") = nb::none(),
          nb::arg("context_units") = 16, nb::arg("alpha_limit") = 7.0,
          nb::arg("permute") = nb::none())
      .def_prop_ro("n_blocks", &MafEstimator<float>::n_blocks)
      .def_prop_ro("context_units", &MafEstimator<float>::context_units)
      .def_prop_ro("alpha_limit", &MafEstimator<float>::alpha_limit)
      .def_prop_ro("permute", &MafEstimator<float>::permute);
  bind_common_2d_cde_methods(maf_cls);

  auto nsf_cls = nb::class_<NsfEstimator<float>>(cde_m, "NSFEstimator");
  nsf_cls
      .def(
          "__init__",
          [](NsfEstimator<float> *self, int param_dim, int feature_dim,
             int n_blocks, nb::object hidden_dims, nb::object hidden_units,
             nb::object n_hidden_layers, int context_units, int n_bins,
             double tail_bound, nb::object permute) {
            auto hdims = parse_hidden_dims(hidden_dims, hidden_units,
                                           n_hidden_layers, {32, 32});
            new (self) NsfEstimator<float>(
                param_dim, feature_dim, n_blocks, std::move(hdims),
                context_units, n_bins, tail_bound, parse_permute_kind(permute));
          },
          nb::arg("param_dim"), nb::arg("feature_dim"), nb::arg("n_blocks") = 4,
          nb::arg("hidden_dims") = nb::none(),
          nb::arg("hidden_units") = nb::none(),
          nb::arg("n_hidden_layers") = nb::none(),
          nb::arg("context_units") = 16, nb::arg("n_bins") = 8,
          nb::arg("tail_bound") = 4.0, nb::arg("permute") = nb::none())
      .def_prop_ro("n_blocks", &NsfEstimator<float>::n_blocks)
      .def_prop_ro("context_units", &NsfEstimator<float>::context_units)
      .def_prop_ro("n_bins", &NsfEstimator<float>::n_bins)
      .def_prop_ro("tail_bound", &NsfEstimator<float>::tail_bound)
      .def_prop_ro("permute", &NsfEstimator<float>::permute);
  bind_common_2d_cde_methods(nsf_cls);

  nb::class_<AttnMafEstimator<float>>(cde_m, "AttnMAFEstimator")
      .def(
          "__init__",
          [](AttnMafEstimator<float> *self, int param_dim, int seq_len,
             int token_dim, int d_model, int n_heads, int enc_blocks,
             int ffn_mult, int flow_blocks, nb::object hidden_dims,
             nb::object hidden_units, nb::object n_hidden_layers,
             nb::object attn_type, nb::object attn_bias, double alpha_limit,
             nb::object permute) {
            auto hdims = parse_hidden_dims(hidden_dims, hidden_units,
                                           n_hidden_layers, {32, 32});
            std::vector<float> ab;
            int ab_heads = 0;
            extract_attn_bias<float>(attn_bias, seq_len, n_heads, ab, ab_heads);
            new (self) AttnMafEstimator<float>(
                param_dim, seq_len, token_dim, d_model, n_heads, enc_blocks,
                ffn_mult, flow_blocks, std::move(hdims),
                parse_attn_type(attn_type), std::move(ab), ab_heads,
                alpha_limit, parse_permute_kind(permute));
          },
          nb::arg("param_dim"), nb::arg("seq_len"), nb::arg("token_dim"),
          nb::arg("d_model") = 32, nb::arg("n_heads") = 2,
          nb::arg("enc_blocks") = 2, nb::arg("ffn_mult") = 2,
          nb::arg("flow_blocks") = 4, nb::arg("hidden_dims") = nb::none(),
          nb::arg("hidden_units") = nb::none(),
          nb::arg("n_hidden_layers") = nb::none(),
          nb::arg("attn_type") = nb::none(), nb::arg("attn_bias") = nb::none(),
          nb::arg("alpha_limit") = 7.0, nb::arg("permute") = nb::none())
      .def_prop_ro("param_dim", &AttnMafEstimator<float>::param_dim)
      .def_prop_ro("feature_dim", &AttnMafEstimator<float>::feature_dim)
      .def_prop_ro("seq_len", &AttnMafEstimator<float>::seq_len)
      .def_prop_ro("token_dim", &AttnMafEstimator<float>::token_dim)
      .def_prop_ro("n_heads", &AttnMafEstimator<float>::n_heads)
      .def_prop_ro("attn_type", &AttnMafEstimator<float>::attn_type)
      .def_prop_ro("is_trained", &AttnMafEstimator<float>::is_trained)
      .def_prop_ro("history", &AttnMafEstimator<float>::history)
      .def_prop_ro("best_epoch",
                   [](const AttnMafEstimator<float> &e) {
                     return e.history().best_epoch;
                   })
      .def_prop_ro("best_val_loss",
                   [](const AttnMafEstimator<float> &e) {
                     return e.history().best_val_loss;
                   })
      .def_prop_ro("loss_history", &AttnMafEstimator<float>::loss_history)
      .def_prop_ro("val_loss_history",
                   &AttnMafEstimator<float>::val_loss_history)
      .def(
          "fit",
          [](nb::handle self_h, nb::handle theta_h, nb::handle x_seq_h,
             const TrainConfig &cfg, nb::handle attn_bias_h) -> nb::object {
            auto &self = nb::cast<AttnMafEstimator<float> &>(self_h);
            std::vector<float> th, xv;
            int64_t N = 0;
            prepare_theta_x_seq<float>(theta_h, x_seq_h, self.param_dim(),
                                       self.seq_len(), self.token_dim(), th, xv,
                                       N, false);
            std::vector<float> ab;
            int ab_heads = 0;
            extract_amaf_attn_bias(self, attn_bias_h, ab, ab_heads);
            {
              nb::gil_scoped_release nogil;
              self.fit(th.data(), xv.data(), N, cfg,
                       ab.empty() ? nullptr : ab.data(), ab_heads);
            }
            return nb::borrow<nb::object>(self_h);
          },
          nb::arg("theta"), nb::arg("x"), nb::arg("config") = TrainConfig{},
          nb::arg("attn_bias") = nb::none())
      .def(
          "sample",
          [](const AttnMafEstimator<float> &self, nb::handle x_seq_h,
             int64_t n_samples, uint64_t seed, nb::handle attn_bias_h) {
            if (n_samples <= 0) {
              throw std::invalid_argument("sample: n_samples must be > 0");
            }
            const int TS = self.seq_len();
            const int F_tok = self.token_dim();
            const int D = self.param_dim();
            std::vector<size_t> x_sh;
            std::vector<float> xv = extract_fp_array<float>(x_seq_h, x_sh);
            bool single = false;
            int64_t n_cond = 1;
            if (x_sh.size() == 2 && static_cast<int>(x_sh[0]) == TS &&
                static_cast<int>(x_sh[1]) == F_tok) {
              single = true;
              n_cond = 1;
            } else if (x_sh.size() == 3 && static_cast<int>(x_sh[1]) == TS &&
                       static_cast<int>(x_sh[2]) == F_tok) {
              n_cond = static_cast<int64_t>(x_sh[0]);
            } else if (x_sh.size() == 1 &&
                       static_cast<int>(x_sh[0]) == TS * F_tok) {
              single = true;
              n_cond = 1;
            } else if (x_sh.size() == 2 &&
                       static_cast<int>(x_sh[1]) == TS * F_tok) {
              n_cond = static_cast<int64_t>(x_sh[0]);
            } else {
              throw std::invalid_argument(
                  "x must have shape (seq_len, token_dim) or (M, seq_len, token_dim)");
            }
            if (n_cond <= 0) {
              throw std::invalid_argument("sample: n_cond must be > 0");
            }
            std::vector<float> ab;
            int ab_heads = 0;
            extract_amaf_attn_bias(self, attn_bias_h, ab, ab_heads);
            std::vector<float> out(checked_mul_sz(
                checked_mul_sz(static_cast<size_t>(n_cond),
                               static_cast<size_t>(n_samples),
                               "sample: n_cond * n_samples"),
                static_cast<size_t>(D), "sample: out"));
            {
              nb::gil_scoped_release nogil;
              self.sample(xv.data(), n_cond, n_samples, seed, out.data(),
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
          nb::arg("x"), nb::arg("n_samples"), nb::arg("seed") = uint64_t{0},
          nb::arg("attn_bias") = nb::none())
      .def(
          "log_prob",
          [](const AttnMafEstimator<float> &self, nb::handle theta_h,
             nb::handle x_seq_h, nb::handle attn_bias_h) {
            std::vector<float> th, xv;
            int64_t N = 0;
            prepare_theta_x_seq<float>(theta_h, x_seq_h, self.param_dim(),
                                       self.seq_len(), self.token_dim(), th, xv,
                                       N, true);
            std::vector<float> ab;
            int ab_heads = 0;
            extract_amaf_attn_bias(self, attn_bias_h, ab, ab_heads);
            std::vector<float> lp(static_cast<size_t>(N));
            {
              nb::gil_scoped_release nogil;
              self.log_prob(th.data(), xv.data(), N, lp.data(),
                            ab.empty() ? nullptr : ab.data(), ab_heads);
            }
            return vec_to_ndarray(lp, {static_cast<size_t>(N)});
          },
          nb::arg("theta"), nb::arg("x"), nb::arg("attn_bias") = nb::none())
      .def(
          "grad_log_prob_theta",
          [](const AttnMafEstimator<float> &self, nb::handle theta_h,
             nb::handle x_seq_h, nb::handle attn_bias_h) {
            std::vector<float> th, xv;
            int64_t N = 0;
            prepare_theta_x_seq<float>(theta_h, x_seq_h, self.param_dim(),
                                       self.seq_len(), self.token_dim(), th, xv,
                                       N, true);
            std::vector<float> ab;
            int ab_heads = 0;
            extract_amaf_attn_bias(self, attn_bias_h, ab, ab_heads);
            const int D = self.param_dim();
            std::vector<float> lp(static_cast<size_t>(N));
            std::vector<float> gth(checked_mul_sz(
                static_cast<size_t>(N), static_cast<size_t>(D),
                "AttnMAFEstimator::grad_log_prob_theta"));
            {
              nb::gil_scoped_release nogil;
              self.log_prob_and_grad_theta(th.data(), xv.data(), N, lp.data(),
                                           gth.data(),
                                           ab.empty() ? nullptr : ab.data(),
                                           ab_heads);
            }
            return vec_to_ndarray(
                gth, {static_cast<size_t>(N), static_cast<size_t>(D)});
          },
          nb::arg("theta"), nb::arg("x"), nb::arg("attn_bias") = nb::none())
      .def(
          "log_prob_and_grad_theta",
          [](const AttnMafEstimator<float> &self, nb::handle theta_h,
             nb::handle x_seq_h, nb::handle attn_bias_h) {
            std::vector<float> th, xv;
            int64_t N = 0;
            prepare_theta_x_seq<float>(theta_h, x_seq_h, self.param_dim(),
                                       self.seq_len(), self.token_dim(), th, xv,
                                       N, true);
            std::vector<float> ab;
            int ab_heads = 0;
            extract_amaf_attn_bias(self, attn_bias_h, ab, ab_heads);
            const int D = self.param_dim();
            std::vector<float> lp(static_cast<size_t>(N));
            std::vector<float> gth(checked_mul_sz(
                static_cast<size_t>(N), static_cast<size_t>(D),
                "AttnMAFEstimator::log_prob_and_grad_theta"));
            {
              nb::gil_scoped_release nogil;
              self.log_prob_and_grad_theta(th.data(), xv.data(), N, lp.data(),
                                           gth.data(),
                                           ab.empty() ? nullptr : ab.data(),
                                           ab_heads);
            }
            return nb::make_tuple(
                vec_to_ndarray(lp, {static_cast<size_t>(N)}),
                vec_to_ndarray(gth,
                               {static_cast<size_t>(N), static_cast<size_t>(D)}));
          },
          nb::arg("theta"), nb::arg("x"), nb::arg("attn_bias") = nb::none())
      .def(
          "log_prob_and_grad_theta_x",
          [](const AttnMafEstimator<float> &self, nb::handle theta_h,
             nb::handle x_seq_h, nb::handle attn_bias_h) {
            std::vector<float> th, xv;
            int64_t N = 0;
            prepare_theta_x_seq<float>(theta_h, x_seq_h, self.param_dim(),
                                       self.seq_len(), self.token_dim(), th, xv,
                                       N, true);
            std::vector<float> ab;
            int ab_heads = 0;
            extract_amaf_attn_bias(self, attn_bias_h, ab, ab_heads);
            const int D = self.param_dim();
            const int TS = self.seq_len();
            const int FT = self.token_dim();
            std::vector<float> lp(static_cast<size_t>(N));
            std::vector<float> gth(checked_mul_sz(
                static_cast<size_t>(N), static_cast<size_t>(D),
                "AttnMAFEstimator::log_prob_and_grad_theta_x: gth"));
            std::vector<float> gx(checked_mul_sz(
                checked_mul_sz(static_cast<size_t>(N), static_cast<size_t>(TS),
                               "AttnMAFEstimator: N*TS"),
                static_cast<size_t>(FT),
                "AttnMAFEstimator::log_prob_and_grad_theta_x: gx"));
            {
              nb::gil_scoped_release nogil;
              self.log_prob_and_grad_theta_x(th.data(), xv.data(), N, lp.data(),
                                             gth.data(), gx.data(),
                                             ab.empty() ? nullptr : ab.data(),
                                             ab_heads);
            }
            return nb::make_tuple(
                vec_to_ndarray(lp, {static_cast<size_t>(N)}),
                vec_to_ndarray(gth,
                               {static_cast<size_t>(N), static_cast<size_t>(D)}),
                vec_to_ndarray(gx,
                               {static_cast<size_t>(N), static_cast<size_t>(TS),
                                static_cast<size_t>(FT)}));
          },
          nb::arg("theta"), nb::arg("x"), nb::arg("attn_bias") = nb::none())
      .def("to_bytes",
           [](const AttnMafEstimator<float> &self) {
             auto raw = self.to_bytes();
             return nb::bytes(raw.data(), raw.size());
           })
      .def_static(
          "from_bytes",
          [](const nb::bytes &data) {
            return AttnMafEstimator<float>::from_bytes(
                reinterpret_cast<const uint8_t *>(data.data()), data.size());
          },
          nb::arg("data"));

}

}  // namespace tvb::cde
