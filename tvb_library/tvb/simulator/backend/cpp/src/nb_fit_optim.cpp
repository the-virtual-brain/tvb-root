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

// Nanobind bindings for `_cpp.fit` optimization primitives: AdjointBatchTask,
// differentiable trajectory/feature losses & VJPs, bijectors, simplex
// transforms, priors, CppAdamW, and fused multi-seed / NeuralODE objectives.

#include "nb_fit_common.hpp"

namespace tvb::ir {

namespace nb = nanobind;

void bind_fit_optim(nanobind::module_ &parent, nanobind::module_ &m_ir) {
  using namespace nb_detail;
  using ::tvb::make_owned_array;
  using ::tvb::make_owned_ndarray;
  auto &m = m_ir;
  auto fit = fit_nb::get_or_create_fit_submodule(parent);
  const auto parse_tc = &fit_nb::parse_tc;
  const auto vec_to_f64_shaped = &fit_nb::vec_to_f64_shaped;
  const auto vec_to_f64_shaped_checked = &fit_nb::vec_to_f64_shaped_checked;
  const auto extract_fit_targets = &fit_nb::extract_fit_targets;
  const auto opt_f64_expected = &fit_nb::opt_f64_expected;
  const auto req_f64_expected = &fit_nb::req_f64_expected;
  const auto req_f64_shaped = &fit_nb::req_f64_shaped;
  const auto opt_f64_shaped = &fit_nb::opt_f64_shaped;

  // -------------------------------------------------------------------------
  // M4: Differentiable Features, Losses, Priors, Batch Pool & CppAdamW
  // -------------------------------------------------------------------------
  {
    using tvb::fit::optim::AdjointBatchConfig;
    using tvb::fit::optim::AdjointBatchTask;
    using tvb::fit::optim::BijectorKind;
    using tvb::fit::optim::BijectorSpec;
    using tvb::fit::optim::CppAdamW;

    nb::class_<AdjointBatchTask>(m, "AdjointBatchTask")
        .def(
            "__init__",
            [](AdjointBatchTask *self, AdjointConfig config,
               nb::object final_state_cotangents,
               nb::object monitor_cotangents) {
              AdjointBatchTask tmp;
              tmp.config = std::move(config);
              tmp.final_state_cotangents = to_float_vec_list(
                  final_state_cotangents, "final-state cotangent arrays");
              tmp.monitor_cotangents = to_float_vec_list(monitor_cotangents);
              new (self) AdjointBatchTask(std::move(tmp));
            },
            nb::arg("config"),
            nb::arg("final_state_cotangents") = nb::none(),
            nb::arg("monitor_cotangents") = nb::none())
        .def_rw("config", &AdjointBatchTask::config)
        .def_prop_rw(
            "final_state_cotangents",
            [](const AdjointBatchTask &t) { return t.final_state_cotangents; },
            [](AdjointBatchTask &t, nb::handle v) {
              t.final_state_cotangents = to_float_vec_list(v);
            })
        .def_prop_rw(
            "monitor_cotangents",
            [](const AdjointBatchTask &t) { return t.monitor_cotangents; },
            [](AdjointBatchTask &t, nb::handle v) {
              t.monitor_cotangents = to_float_vec_list(v);
            });

    nb::class_<AdjointBatchConfig>(m, "AdjointBatchConfig")
        .def(nb::init<>())
        .def(
            "__init__",
            [](AdjointBatchConfig *self, size_t pool_memory_budget_bytes,
               int max_workers) {
              AdjointBatchConfig tmp;
              tmp.pool_memory_budget_bytes = pool_memory_budget_bytes;
              tmp.max_workers = max_workers;
              new (self) AdjointBatchConfig(tmp);
            },
            nb::arg("pool_memory_budget_bytes") =
                size_t{1024ull * 1024ull * 1024ull},
            nb::arg("max_workers") = 0)
        .def_rw("pool_memory_budget_bytes",
                &AdjointBatchConfig::pool_memory_budget_bytes)
        .def_rw("max_workers", &AdjointBatchConfig::max_workers);

    auto py_run_adjoint_batch =
        [](std::shared_ptr<const CompiledNetwork> net,
           std::shared_ptr<const MonitorPlan> plan, nb::handle tasks_obj,
           AdjointBatchConfig batch_cfg) -> nb::list {
      auto tasks = to_obj_vec<AdjointBatchTask>(tasks_obj);
      std::vector<AdjointResult> out_vec;
#ifdef __EMSCRIPTEN__
      {
        nb::gil_scoped_release nogil;
        out_vec = tvb::fit::optim::run_adjoint_batch(
            net, plan, tasks, batch_cfg, nullptr);
      }
#else
      std::atomic<bool> done{false};
      std::atomic<bool> cancel{false};
      std::exception_ptr worker_exc = nullptr;
      std::thread coord([&]() {
        try {
          out_vec = tvb::fit::optim::run_adjoint_batch(
              net, plan, tasks, batch_cfg, &cancel);
        } catch (...) {
          worker_exc = std::current_exception();
        }
        done.store(true, std::memory_order_release);
      });
      bool aborted_py = false;
      while (!done.load(std::memory_order_acquire)) {
        {
          nb::gil_scoped_release nogil;
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (PyErr_CheckSignals() != 0) {
          cancel.store(true, std::memory_order_release);
          aborted_py = true;
          break;
        }
      }
      {
        nb::gil_scoped_release nogil;
        coord.join();
      }
      if (aborted_py) throw nb::python_error();
      if (worker_exc) std::rethrow_exception(worker_exc);
#endif
      nb::list py_out;
      for (AdjointResult &r : out_vec) {
        py_out.append(nb::cast(std::move(r), nb::rv_policy::move));
      }
      return py_out;
    };

    m.def("run_adjoint_batch", py_run_adjoint_batch, nb::arg("net"),
          nb::arg("plan") = nullptr, nb::arg("tasks"),
          nb::arg("batch_config") = AdjointBatchConfig{});


    fit.attr("AdjointBatchTask") = m.attr("AdjointBatchTask");
    fit.attr("AdjointBatchConfig") = m.attr("AdjointBatchConfig");
    fit.def("run_adjoint_batch", py_run_adjoint_batch, nb::arg("net"),
            nb::arg("plan") = nullptr, nb::arg("tasks"),
            nb::arg("batch_config") = AdjointBatchConfig{});
    // Trajectory losses + VJP
    fit.def(
        "loss_mse_vjp",
        [parse_tc, vec_to_f64_shaped, req_f64_shaped, opt_f64_shaped](
            nb::handle y_h, nb::handle t_h, nb::object w_h) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto t = req_f64_shaped(t_h, sh, "loss_mse_vjp target");
          auto w = opt_f64_shaped(w_h, sh, "loss_mse_vjp weights");
          tvb::fit::feat::LossVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::loss_mse_vjp(
                y.data(), t.data(), T, C, w.empty() ? nullptr : w.data());
          }
          return nb::make_tuple(res.loss, vec_to_f64_shaped(res.grad, sh));
        },
        nb::arg("y"), nb::arg("target"),
        nb::arg("weights") = nb::none());

    fit.def(
        "loss_l1_vjp",
        [parse_tc, vec_to_f64_shaped, req_f64_shaped](
            nb::handle y_h, nb::handle t_h, double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto t = req_f64_shaped(t_h, sh, "loss_l1_vjp target");
          tvb::fit::feat::LossVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::loss_l1_vjp(y.data(), t.data(), T, C, eps);
          }
          return nb::make_tuple(res.loss, vec_to_f64_shaped(res.grad, sh));
        },
        nb::arg("y"), nb::arg("target"), nb::arg("eps") = 1e-6);

    fit.def(
        "loss_huber_vjp",
        [parse_tc, vec_to_f64_shaped, req_f64_shaped](
            nb::handle y_h, nb::handle t_h, double delta) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto t = req_f64_shaped(t_h, sh, "loss_huber_vjp target");
          tvb::fit::feat::LossVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res =
                tvb::fit::feat::loss_huber_vjp(y.data(), t.data(), T, C, delta);
          }
          return nb::make_tuple(res.loss, vec_to_f64_shaped(res.grad, sh));
        },
        nb::arg("y"), nb::arg("target"), nb::arg("delta") = 1.0);

    fit.def(
        "loss_zscore_mse_vjp",
        [parse_tc, vec_to_f64_shaped, req_f64_shaped](
            nb::handle y_h, nb::handle t_h, double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto t = req_f64_shaped(t_h, sh, "loss_zscore_mse_vjp target");
          tvb::fit::feat::LossVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::loss_zscore_mse_vjp(y.data(), t.data(), T, C,
                                                      eps);
          }
          return nb::make_tuple(res.loss, vec_to_f64_shaped(res.grad, sh));
        },
        nb::arg("y"), nb::arg("target"), nb::arg("eps") = 1e-6);

    fit.def(
        "loss_pearson_corr_vjp",
        [parse_tc, vec_to_f64_shaped, req_f64_shaped](
            nb::handle y_h, nb::handle t_h, double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto t = req_f64_shaped(t_h, sh, "loss_pearson_corr_vjp target");
          tvb::fit::feat::LossVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::loss_pearson_corr_vjp(y.data(), t.data(), T,
                                                        C, eps);
          }
          return nb::make_tuple(res.loss, vec_to_f64_shaped(res.grad, sh));
        },
        nb::arg("y"), nb::arg("target"), nb::arg("eps") = 1e-6);

    fit.def(
        "loss_cosine_distance_vjp",
        [parse_tc, vec_to_f64_shaped, req_f64_shaped](
            nb::handle y_h, nb::handle t_h, double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto t = req_f64_shaped(t_h, sh, "loss_cosine_distance_vjp target");
          tvb::fit::feat::LossVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::loss_cosine_distance_vjp(y.data(), t.data(),
                                                           T, C, eps);
          }
          return nb::make_tuple(res.loss, vec_to_f64_shaped(res.grad, sh));
        },
        nb::arg("y"), nb::arg("target"), nb::arg("eps") = 1e-8);

    fit.def(
        "loss_envelope_phase_vjp",
        [parse_tc, vec_to_f64_shaped, req_f64_shaped](
            nb::handle y_h, nb::handle t_h, double w_env, double w_phase,
            double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto t = req_f64_shaped(t_h, sh, "loss_envelope_phase_vjp target");
          tvb::fit::feat::LossVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::loss_envelope_phase_vjp(
                y.data(), t.data(), T, C, w_env, w_phase, eps);
          }
          return nb::make_tuple(res.loss, vec_to_f64_shaped(res.grad, sh));
        },
        nb::arg("y"), nb::arg("target"), nb::arg("w_env") = 1.0,
        nb::arg("w_phase") = 1.0, nb::arg("eps") = 1e-6);

    // Features + Pullback
    fit.def(
        "temporal_moments_vjp",
        [parse_tc, vec_to_f64_shaped, opt_f64_expected](
            nb::handle y_h, nb::object grad_h, double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto gf = opt_f64_expected(grad_h, 5u * C, "temporal_moments grad");
          tvb::fit::feat::FeatureVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::temporal_moments_vjp(
                y.data(), T, C, gf.empty() ? nullptr : gf.data(), eps);
          }
          nb::object g_out =
              gf.empty() ? nb::none() : vec_to_f64_shaped(res.grad_input, sh);
          return nb::make_tuple(vec_to_f64_shaped(res.features, {size_t{5}, C}),
                                g_out);
        },
        nb::arg("y"), nb::arg("grad_feat") = nb::none(), nb::arg("eps") = 1e-6);

    fit.def(
        "smooth_surrogates_vjp",
        [parse_tc, vec_to_f64_shaped, opt_f64_expected](
            nb::handle y_h, nb::object grad_h, double temp, double huber_delta,
            double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto gf = opt_f64_expected(grad_h, 4u * C, "smooth_surrogates grad");
          tvb::fit::feat::FeatureVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::smooth_surrogates_vjp(
                y.data(), T, C, gf.empty() ? nullptr : gf.data(), temp,
                huber_delta, eps);
          }
          nb::object g_out =
              gf.empty() ? nb::none() : vec_to_f64_shaped(res.grad_input, sh);
          return nb::make_tuple(vec_to_f64_shaped(res.features, {size_t{4}, C}),
                                g_out);
        },
        nb::arg("y"), nb::arg("grad_feat") = nb::none(), nb::arg("temp") = 0.05,
        nb::arg("huber_delta") = 1.0, nb::arg("eps") = 1e-6);

    fit.def(
        "welch_psd_vjp",
        [parse_tc, vec_to_f64_shaped, opt_f64_expected](
            nb::handle y_h, size_t nperseg, size_t noverlap, double fs,
            nb::object grad_h) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          const size_t F = nperseg / 2u + 1u;
          auto gp = opt_f64_expected(grad_h, F * C, "welch_psd grad");
          tvb::fit::feat::SpectralResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::welch_psd_vjp(
                y.data(), T, C, nperseg, noverlap, fs,
                gp.empty() ? nullptr : gp.data());
          }
          nb::object g_out =
              gp.empty() ? nb::none() : vec_to_f64_shaped(res.grad_input, sh);
          return nb::make_tuple(
              vec_to_f64_shaped(res.freqs, {res.n_freqs}),
              vec_to_f64_shaped(res.psd, {res.n_freqs, C}), g_out);
        },
        nb::arg("y"), nb::arg("nperseg"), nb::arg("noverlap"), nb::arg("fs"),
        nb::arg("grad_psd") = nb::none());

    fit.def(
        "soft_peak_freq_vjp",
        [parse_tc, vec_to_f64_shaped, opt_f64_expected](
            nb::handle y_h, size_t nperseg, size_t noverlap, double fs,
            double temp, nb::object grad_h) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto gf = opt_f64_expected(grad_h, C, "soft_peak_freq grad");
          tvb::fit::feat::FeatureVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::soft_peak_freq_vjp(
                y.data(), T, C, nperseg, noverlap, fs, temp,
                gf.empty() ? nullptr : gf.data());
          }
          nb::object g_out =
              gf.empty() ? nb::none() : vec_to_f64_shaped(res.grad_input, sh);
          return nb::make_tuple(vec_to_f64_shaped(res.features, {C}), g_out);
        },
        nb::arg("y"), nb::arg("nperseg"), nb::arg("noverlap"), nb::arg("fs"),
        nb::arg("temp") = 1.0, nb::arg("grad_fpeak") = nb::none());

    fit.def(
        "spectral_coherence_vjp",
        [parse_tc, vec_to_f64_shaped, opt_f64_expected](
            nb::handle y_h, size_t nperseg, size_t noverlap, double fs,
            nb::object grad_h, double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          const size_t F = nperseg / 2u + 1u;
          const size_t M = (C >= 2u) ? (C * (C - 1u) / 2u) : 0u;
          auto gc = opt_f64_expected(grad_h, F * M, "spectral_coherence grad");
          tvb::fit::feat::CoherenceResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::spectral_coherence_vjp(
                y.data(), T, C, nperseg, noverlap, fs,
                gc.empty() ? nullptr : gc.data(), eps);
          }
          nb::object g_out =
              gc.empty() ? nb::none() : vec_to_f64_shaped(res.grad_input, sh);
          return nb::make_tuple(
              vec_to_f64_shaped(res.freqs, {res.n_freqs}),
              vec_to_f64_shaped(res.coherence, {res.n_freqs, res.n_pairs}),
              g_out);
        },
        nb::arg("y"), nb::arg("nperseg"), nb::arg("noverlap"), nb::arg("fs"),
        nb::arg("grad_coh") = nb::none(), nb::arg("eps") = 1e-12);

    fit.def(
        "fc_corrcoef_tril_vjp",
        [parse_tc, vec_to_f64_shaped, opt_f64_expected](
            nb::handle y_h, nb::object grad_h, bool fisher_z, double shrinkage,
            double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          const size_t M = (C >= 2u) ? (C * (C - 1u) / 2u) : 0u;
          auto gf = opt_f64_expected(grad_h, M, "fc_corrcoef_tril grad");
          tvb::fit::feat::FeatureVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::fc_corrcoef_tril_vjp(
                y.data(), T, C, gf.empty() ? nullptr : gf.data(), fisher_z,
                shrinkage, eps);
          }
          nb::object g_out =
              gf.empty() ? nb::none() : vec_to_f64_shaped(res.grad_input, sh);
          return nb::make_tuple(vec_to_f64_shaped(res.features, {M}), g_out);
        },
        nb::arg("y"), nb::arg("grad_fc") = nb::none(),
        nb::arg("fisher_z") = false, nb::arg("shrinkage") = 0.0,
        nb::arg("eps") = 1e-6);

    fit.def(
        "fc_eigenspectrum_vjp",
        [parse_tc, vec_to_f64_shaped, opt_f64_expected](
            nb::handle y_h, nb::object grad_h, double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          auto gf = opt_f64_expected(grad_h, C, "fc_eigenspectrum grad");
          tvb::fit::feat::FeatureVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::fc_eigenspectrum_vjp(
                y.data(), T, C, gf.empty() ? nullptr : gf.data(), eps);
          }
          nb::object g_out =
              gf.empty() ? nb::none() : vec_to_f64_shaped(res.grad_input, sh);
          return nb::make_tuple(vec_to_f64_shaped(res.features, {C}), g_out);
        },
        nb::arg("y"), nb::arg("grad_evals") = nb::none(), nb::arg("eps") = 1e-6);

    fit.def(
        "fcd_wasserstein_loss_vjp",
        [parse_tc, vec_to_f64_shaped](nb::handle y_h, size_t window_len,
                                      size_t window_step, nb::handle tgt_h,
                                      int p_order, double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          if (tgt_h.is_none()) {
            throw std::invalid_argument(
                "fcd_wasserstein_loss_vjp target_fcd must not be None");
          }
          auto tgt = to_double_vec(tgt_h);
          tvb::fit::feat::LossVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::fcd_wasserstein_loss_vjp(
                y.data(), T, C, window_len, window_step, tgt.data(), tgt.size(),
                p_order, eps);
          }
          return nb::make_tuple(res.loss, vec_to_f64_shaped(res.grad, sh));
        },
        nb::arg("y"), nb::arg("window_len"), nb::arg("window_step"),
        nb::arg("target_fcd"), nb::arg("p_order") = 2,
        nb::arg("eps") = 1e-6);

    fit.def(
        "kuramoto_sync_vjp",
        [parse_tc, vec_to_f64_shaped](nb::handle y_h,
                                      std::optional<double> grad_mean_r,
                                      std::optional<double> grad_std_r,
                                      double eps) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          const bool want_grad =
              grad_mean_r.has_value() || grad_std_r.has_value();
          const double g_mr = grad_mean_r.value_or(0.0);
          const double g_sr = grad_std_r.value_or(0.0);
          tvb::fit::feat::FeatureVjpResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::kuramoto_sync_vjp(
                y.data(), T, C, g_mr, g_sr, eps);
          }
          nb::object g_out =
              want_grad ? vec_to_f64_shaped(res.grad_input, sh) : nb::none();
          return nb::make_tuple(vec_to_f64_shaped(res.features, {size_t{2}}),
                                g_out);
        },
        nb::arg("y"), nb::arg("grad_mean_r") = nb::none(),
        nb::arg("grad_std_r") = nb::none(), nb::arg("eps") = 1e-6);

    // Bijectors
    nb::enum_<BijectorKind>(fit, "BijectorKind")
        .value("Identity", BijectorKind::Identity)
        .value("Log", BijectorKind::Log)
        .value("Softplus", BijectorKind::Softplus)
        .value("SigmoidBox", BijectorKind::SigmoidBox)
        .value("SoftplusSigma", BijectorKind::SoftplusSigma);

    nb::class_<BijectorSpec>(fit, "BijectorSpec")
        .def(nb::init<>())
        .def(
            "__init__",
            [](BijectorSpec *self, BijectorKind kind, double lo, double hi,
               double scale) {
              new (self) BijectorSpec{kind, lo, hi, scale};
            },
            nb::arg("kind") = BijectorKind::Identity, nb::arg("lo") = 0.0,
            nb::arg("hi") = 1.0, nb::arg("scale") = 1.0)
        .def_rw("kind", &BijectorSpec::kind)
        .def_rw("lo", &BijectorSpec::lo)
        .def_rw("hi", &BijectorSpec::hi)
        .def_rw("scale", &BijectorSpec::scale);

    fit.def(
        "bijector_forward",
        [vec_to_f64_shaped](nb::handle z_h, nb::handle specs_h) {
          auto z = to_double_vec(z_h);
          auto specs = to_obj_vec<BijectorSpec>(specs_h);
          if (specs.size() != z.size()) {
            throw std::invalid_argument(
                "bijector_forward: z and specs length mismatch");
          }
          std::vector<double> theta(z.size()), jac(z.size());
          tvb::fit::optim::bijector_forward_vec(
              z.data(), specs.data(), z.size(), theta.data(), jac.data());
          return nb::make_tuple(vec_to_f64_shaped(theta, {z.size()}),
                                vec_to_f64_shaped(jac, {z.size()}));
        },
        nb::arg("z"), nb::arg("specs"));

    // Priors
    fit.def(
        "gaussian_prior_nll_grad",
        [vec_to_f64_shaped, req_f64_expected](nb::handle x_h, nb::handle mu_h,
                                              nb::handle sig_h) {
          auto x = to_double_vec(x_h);
          auto mu = req_f64_expected(mu_h, x.size(), "gaussian_prior mu");
          auto sig = req_f64_expected(sig_h, x.size(), "gaussian_prior sigma");
          auto r = tvb::fit::optim::gaussian_prior_nll_grad(
              x.data(), mu.data(), sig.data(), x.size());
          return nb::make_tuple(r.nll, vec_to_f64_shaped(r.grad, {x.size()}));
        },
        nb::arg("x"), nb::arg("mu"), nb::arg("sigma"));

    fit.def(
        "laplace_prior_nll_grad",
        [vec_to_f64_shaped, req_f64_expected](nb::handle x_h, nb::handle mu_h,
                                              nb::handle sc_h, double eps) {
          auto x = to_double_vec(x_h);
          auto mu = req_f64_expected(mu_h, x.size(), "laplace_prior mu");
          auto sc = req_f64_expected(sc_h, x.size(), "laplace_prior scale");
          auto r = tvb::fit::optim::laplace_prior_nll_grad(
              x.data(), mu.data(), sc.data(), x.size(), eps);
          return nb::make_tuple(r.nll, vec_to_f64_shaped(r.grad, {x.size()}));
        },
        nb::arg("x"), nb::arg("mu"), nb::arg("scale"),
        nb::arg("eps") = 1e-6);

    fit.def(
        "graph_laplacian_prior_nll_grad",
        [vec_to_f64_shaped, req_f64_shaped](nb::handle x_h, nb::handle L_h,
                                            double alpha) {
          auto x = to_double_vec(x_h);
          auto L = req_f64_shaped(L_h, {x.size(), x.size()},
                                  "graph_laplacian L");
          auto r = tvb::fit::optim::graph_laplacian_prior_nll_grad(
              x.data(), L.data(), x.size(), alpha);
          return nb::make_tuple(r.nll, vec_to_f64_shaped(r.grad, {x.size()}));
        },
        nb::arg("x"), nb::arg("L"), nb::arg("alpha"));

    fit.def(
        "regularized_horseshoe_collapsed_nll_grad",
        [vec_to_f64_shaped](nb::handle x_h, double tau, double c_slab,
                            double alpha) {
          auto x = to_double_vec(x_h);
          auto r = tvb::fit::optim::regularized_horseshoe_collapsed_nll_grad(
              x.data(), x.size(), tau, c_slab, alpha);
          return nb::make_tuple(r.nll, vec_to_f64_shaped(r.grad, {x.size()}));
        },
        nb::arg("x"), nb::arg("tau"), nb::arg("c_slab"),
        nb::arg("alpha") = 1.0);

    fit.def(
        "regularized_horseshoe_joint_nll_grad",
        [vec_to_f64_shaped, req_f64_expected](
            nb::handle dw_h, nb::handle ll_h, double log_tau, double log_c,
            double scale_0, double slab_df, double slab_scale,
            double eps_scale) {
          auto dw = to_double_vec(dw_h);
          auto ll = req_f64_expected(ll_h, dw.size(), "horseshoe log_lambda");
          auto r = tvb::fit::optim::regularized_horseshoe_joint_nll_grad(
              dw.data(), ll.data(), dw.size(), log_tau, log_c, scale_0, slab_df,
              slab_scale, eps_scale);
          return nb::make_tuple(
              r.nll, vec_to_f64_shaped(r.grad_delta_w, {dw.size()}),
              vec_to_f64_shaped(r.grad_log_lambda, {dw.size()}),
              r.grad_log_tau, r.grad_log_c);
        },
        nb::arg("delta_w"), nb::arg("log_lambda"),
        nb::arg("log_tau"), nb::arg("log_c"), nb::arg("scale_0") = 0.1,
        nb::arg("slab_df") = 4.0, nb::arg("slab_scale") = 2.0,
        nb::arg("eps_scale") = 1e-4);

    // Zero-alloc GIL-free CppAdamW
    nb::class_<CppAdamW>(fit, "CppAdamW")
        .def(
            "__init__",
            [](CppAdamW *self, nb::handle init_z, double lr, double beta1,
               double beta2, double eps, double weight_decay,
               double max_grad_norm, uint64_t warmup_steps,
               uint64_t total_steps) {
              new (self) CppAdamW(to_double_vec(init_z), lr, beta1, beta2, eps,
                                  weight_decay, max_grad_norm, warmup_steps,
                                  total_steps);
            },
            nb::arg("initial_z"), nb::arg("lr") = 1e-2, nb::arg("beta1") = 0.9,
            nb::arg("beta2") = 0.999, nb::arg("eps") = 1e-8,
            nb::arg("weight_decay") = 0.0, nb::arg("max_grad_norm") = 0.0,
            nb::arg("warmup_steps") = uint64_t{0},
            nb::arg("total_steps") = uint64_t{0})
        .def_prop_ro("dim", &CppAdamW::dim)
        .def_prop_ro("step_count", &CppAdamW::step_count)
        .def_prop_ro("current_lr", &CppAdamW::current_lr)
        .def_prop_ro("params",
                     [vec_to_f64_shaped](const CppAdamW &opt) {
                       return vec_to_f64_shaped(opt.params(), {opt.dim()});
                     })
        .def_prop_ro("frozen_mask",
                     [](const CppAdamW &opt) {
                       const auto &fm = opt.frozen_mask();
                       auto arr = make_owned_array<uint8_t>({fm.size()});
                       if (!fm.empty()) {
                         std::memcpy(arr.data(), fm.data(), fm.size());
                       }
                       return nb::cast(arr, nb::rv_policy::move);
                     })
        .def("set_params",
             [](CppAdamW &opt, nb::handle z_h) {
               opt.set_params(to_double_vec(z_h));
             })
        .def("freeze",
             [](CppAdamW &opt, nb::handle idx_h) {
               auto iv = to_int_vec(idx_h);
               std::vector<size_t> sv;
               sv.reserve(iv.size());
               for (int idx : iv) {
                 if (idx < 0) throw std::out_of_range("freeze: negative index");
                 sv.push_back(static_cast<size_t>(idx));
               }
               opt.freeze(sv);
             })
        .def("unfreeze",
             [](CppAdamW &opt, nb::handle idx_h) {
               auto iv = to_int_vec(idx_h);
               std::vector<size_t> sv;
               sv.reserve(iv.size());
               for (int idx : iv) {
                 if (idx < 0) {
                   throw std::out_of_range("unfreeze: negative index");
                 }
                 sv.push_back(static_cast<size_t>(idx));
               }
               opt.unfreeze(sv);
             })
        .def("step", [](CppAdamW &opt, nb::handle grad_h) {
          auto g = to_double_vec(grad_h);
          std::pair<double, double> info;
          {
            nb::gil_scoped_release nogil;
            info = opt.step_raw(g.data(), g.size());
          }
          return nb::make_tuple(info.first, info.second);
        });

    // -----------------------------------------------------------------------
    // Tier 2a/2b/2c: Differentiable Targets, Fused Multi-Seed Adjoint & Sweep
    // -----------------------------------------------------------------------
    using tvb::fit::feat::FeatureOptions;
    using tvb::fit::feat::FeatureTargetSpec;
    using tvb::fit::feat::LossKind;
    using tvb::fit::feat::TrajectoryTargetSpec;
    using tvb::fit::optim::FitTargetVariant;
    using tvb::fit::optim::FusedAdjointEvalResult;
    using tvb::fit::optim::FusedAdjointSeedTask;
    using tvb::fit::optim::SweepTargetScoreResult;

    auto parse_loss_kind_obj = [](nb::handle h) -> LossKind {
      LossKind lk{};
      if (nb::try_cast(h, lk)) return lk;
      if (nb::isinstance<nb::str>(h)) {
        return tvb::fit::feat::parse_loss_kind(nb::cast<std::string>(h));
      }
      throw std::invalid_argument("loss must be a LossKind enum or string");
    };

    auto parse_fit_spatial_reduction =
        [](nb::handle h) -> tvb::SpatialReduction {
      if (h.is_none()) return tvb::SpatialReduction::None;
      tvb::SpatialReduction sr{};
      if (nb::try_cast(h, sr)) return sr;
      if (!nb::isinstance<nb::bool_>(h) && !nb::isinstance<nb::str>(h) &&
          !nb::ndarray_check(h) && PyIndex_Check(h.ptr())) {
        const int64_t iv = py_to_i64_scalar(h, "spatial_reduction");
        switch (iv) {
          case 0:
            return tvb::SpatialReduction::None;
          case 1:
            return tvb::SpatialReduction::Mean;
          case 2:
            return tvb::SpatialReduction::MeanStd;
          case 3:
            return tvb::SpatialReduction::RoiSubset;
          default:
            throw std::invalid_argument(
                "Unsupported SpatialReduction integer value");
        }
      }
      return parse_spatial_reduction<tvb::SpatialReduction>(h);
    };

    auto parse_freq_mask_bool =
        [](nb::handle h) -> std::optional<std::vector<uint8_t>> {
      if (h.is_none()) return std::nullopt;
      std::vector<uint8_t> mask = to_u8_vec(h);
      for (uint8_t b : mask) {
        if (b > 1u) {
          throw std::invalid_argument(
              "freq_mask_bool entries must be bool or 0/1");
        }
      }
      return mask;
    };

    auto assign_shaped_f64 = [](std::vector<double> &buf,
                                std::vector<size_t> &shape, nb::handle v,
                                bool allow_none, const char *ctx) {
      if (v.is_none()) {
        if (!allow_none) {
          throw std::invalid_argument(std::string(ctx) + " must not be None");
        }
        buf.clear();
        shape.clear();
        return;
      }
      if (!nb::ndarray_check(v) && !is_non_string_sequence(v)) {
        buf = {py_to_f64_scalar(v, ctx)};
        shape.clear();
        return;
      }
      std::vector<size_t> sh;
      std::vector<double> data = to_double_vec(v, &sh);
      buf = std::move(data);
      shape = std::move(sh);
    };

    auto parse_voi_indices = [](nb::handle v) -> std::vector<int64_t> {
      if (v.is_none()) return {};
      if (!nb::ndarray_check(v) && !is_non_string_sequence(v)) {
        return {py_to_i64_scalar(v, "voi_indices")};
      }
      return to_integer_vec<int64_t>(v);
    };

    nb::enum_<LossKind>(fit, "LossKind")
        .value("Mse", LossKind::Mse)
        .value("L1", LossKind::L1)
        .value("Huber", LossKind::Huber)
        .value("ZscoreMse", LossKind::ZscoreMse)
        .value("Pearson", LossKind::Pearson)
        .value("Cosine", LossKind::Cosine)
        .value("EnvelopePhase", LossKind::EnvelopePhase);

    fit.def("parse_loss_kind", &tvb::fit::feat::parse_loss_kind,
            nb::arg("name"));

    auto cls_feat_opt = nb::class_<FeatureOptions>(fit, "FeatureOptions");
    cls_feat_opt.def(nb::init<>())
        .def(
            "__init__",
            [parse_freq_mask_bool, assign_shaped_f64,
             parse_fit_spatial_reduction](
                FeatureOptions *self, std::optional<double> fs,
                std::optional<double> dt, std::optional<double> t_start,
                std::optional<double> t_stop, std::optional<double> lo,
                std::optional<double> hi, nb::object freq_mask_bool,
                nb::object freq_mask_indices, int nperseg, int noverlap,
                bool log_psd, double log_eps, double soft_peak_temp,
                bool detrend_mean, std::optional<std::string> taper,
                bool normalize, int order, bool fisher, double surrogates_temp,
                double huber_delta, std::optional<bool> fisher_z,
                std::optional<double> fc_shrinkage,
                std::optional<bool> fc_matrix, nb::object sc_tril,
                std::optional<int> fcd_win_samples,
                std::optional<int> fcd_step_samples, int fcd_p_order,
                std::optional<double> eps, double loss_delta,
                std::optional<double> loss_eps, nb::object loss_weights,
                nb::object loss_weights_shape, nb::object spatial_reduction,
                nb::object roi_indices) {
              FeatureOptions tmp;
              tmp.fs = fs;
              tmp.dt = dt;
              tmp.t_start = t_start;
              tmp.t_stop = t_stop;
              tmp.lo = lo;
              tmp.hi = hi;
              tmp.freq_mask_bool = parse_freq_mask_bool(freq_mask_bool);
              if (!freq_mask_indices.is_none()) {
                tmp.freq_mask_indices =
                    to_integer_vec<int64_t>(freq_mask_indices);
              }
              tmp.nperseg = nperseg;
              tmp.noverlap = noverlap;
              tmp.log_psd = log_psd;
              tmp.log_eps = log_eps;
              tmp.soft_peak_temp = soft_peak_temp;
              tmp.detrend_mean = detrend_mean;
              tmp.taper = std::move(taper);
              tmp.normalize = normalize;
              tmp.order = order;
              tmp.fisher = fisher;
              tmp.surrogates_temp = surrogates_temp;
              tmp.huber_delta = huber_delta;
              tmp.fisher_z = fisher_z;
              tmp.fc_shrinkage = fc_shrinkage;
              tmp.fc_matrix = fc_matrix;
              if (!sc_tril.is_none()) {
                tmp.sc_tril = to_double_vec(sc_tril);
              }
              tmp.fcd_win_samples = fcd_win_samples;
              tmp.fcd_step_samples = fcd_step_samples;
              tmp.fcd_p_order = fcd_p_order;
              tmp.eps = eps;
              tmp.loss_delta = loss_delta;
              tmp.loss_eps = loss_eps;
              if (!loss_weights.is_none()) {
                assign_shaped_f64(tmp.loss_weights, tmp.loss_weights_shape,
                                  loss_weights, /*allow_none=*/true,
                                  "FeatureOptions.loss_weights");
              }
              if (!loss_weights_shape.is_none()) {
                tmp.loss_weights_shape = to_size_vec(loss_weights_shape);
              }
              tmp.spatial_reduction =
                  parse_fit_spatial_reduction(spatial_reduction);
              if (!roi_indices.is_none()) {
                tmp.roi_indices = to_integer_vec<int64_t>(roi_indices);
              }
              new (self) FeatureOptions(std::move(tmp));
            },
            nb::arg("fs") = nb::none(), nb::arg("dt") = nb::none(),
            nb::arg("t_start") = nb::none(), nb::arg("t_stop") = nb::none(),
            nb::arg("lo") = nb::none(), nb::arg("hi") = nb::none(),
            nb::arg("freq_mask_bool") = nb::none(),
            nb::arg("freq_mask_indices") = nb::none(),
            nb::arg("nperseg") = kDefaultWelchNperseg,
            nb::arg("noverlap") = kDefaultWelchNoverlap,
            nb::arg("log_psd") = kDefaultWelchLog,
            nb::arg("log_eps") = kDefaultLogEps,
            nb::arg("soft_peak_temp") = kDefaultSoftPeakTemp,
            nb::arg("detrend_mean") = true, nb::arg("taper") = nb::none(),
            nb::arg("normalize") = false, nb::arg("order") = 4,
            nb::arg("fisher") = true, nb::arg("surrogates_temp") = 0.05,
            nb::arg("huber_delta") = 1.0, nb::arg("fisher_z") = nb::none(),
            nb::arg("fc_shrinkage") = nb::none(),
            nb::arg("fc_matrix") = nb::none(), nb::arg("sc_tril") = nb::none(),
            nb::arg("fcd_win_samples") = nb::none(),
            nb::arg("fcd_step_samples") = nb::none(),
            nb::arg("fcd_p_order") = 2, nb::arg("eps") = nb::none(),
            nb::arg("loss_delta") = 1.0, nb::arg("loss_eps") = nb::none(),
            nb::arg("loss_weights") = nb::none(),
            nb::arg("loss_weights_shape") = nb::none(),
            nb::arg("spatial_reduction") = nb::none(),
            nb::arg("roi_indices") = nb::none());
    def_opt_rw(cls_feat_opt, "fs", &FeatureOptions::fs);
    def_opt_rw(cls_feat_opt, "dt", &FeatureOptions::dt);
    def_opt_rw(cls_feat_opt, "t_start", &FeatureOptions::t_start);
    def_opt_rw(cls_feat_opt, "t_stop", &FeatureOptions::t_stop);
    def_opt_rw(cls_feat_opt, "lo", &FeatureOptions::lo);
    def_opt_rw(cls_feat_opt, "hi", &FeatureOptions::hi);
    cls_feat_opt
        .def_prop_rw(
            "freq_mask_bool",
            [](const FeatureOptions &o) -> nb::object {
              if (!o.freq_mask_bool.has_value()) return nb::none();
              const auto &v = *o.freq_mask_bool;
              auto arr = make_owned_array<bool>({v.size()});
              bool *dst = arr.data();
              for (size_t i = 0u; i < v.size(); ++i) {
                dst[i] = (v[i] != 0u);
              }
              return nb::cast(arr, nb::rv_policy::move);
            },
            [parse_freq_mask_bool](FeatureOptions &o, nb::handle v) {
              o.freq_mask_bool = parse_freq_mask_bool(v);
            })
        .def_prop_rw(
            "freq_mask_indices",
            [](const FeatureOptions &o) { return o.freq_mask_indices; },
            [](FeatureOptions &o, nb::handle v) {
              if (v.is_none()) {
                o.freq_mask_indices = std::nullopt;
              } else {
                o.freq_mask_indices = to_integer_vec<int64_t>(v);
              }
            })
        .def_rw("nperseg", &FeatureOptions::nperseg)
        .def_rw("noverlap", &FeatureOptions::noverlap)
        .def_rw("log_psd", &FeatureOptions::log_psd)
        .def_rw("log_eps", &FeatureOptions::log_eps)
        .def_rw("soft_peak_temp", &FeatureOptions::soft_peak_temp)
        .def_rw("detrend_mean", &FeatureOptions::detrend_mean);
    def_opt_rw(cls_feat_opt, "taper", &FeatureOptions::taper);
    cls_feat_opt
        .def_rw("normalize", &FeatureOptions::normalize)
        .def_rw("order", &FeatureOptions::order)
        .def_rw("fisher", &FeatureOptions::fisher)
        .def_rw("surrogates_temp", &FeatureOptions::surrogates_temp)
        .def_rw("huber_delta", &FeatureOptions::huber_delta);
    def_opt_rw(cls_feat_opt, "fisher_z", &FeatureOptions::fisher_z);
    def_opt_rw(cls_feat_opt, "fc_shrinkage", &FeatureOptions::fc_shrinkage);
    def_opt_rw(cls_feat_opt, "fc_matrix", &FeatureOptions::fc_matrix);
    cls_feat_opt.def_prop_rw(
        "sc_tril", [](const FeatureOptions &o) { return o.sc_tril; },
        [](FeatureOptions &o, nb::handle v) {
          o.sc_tril = v.is_none() ? std::vector<double>{} : to_double_vec(v);
        });
    def_opt_rw(cls_feat_opt, "fcd_win_samples",
               &FeatureOptions::fcd_win_samples);
    def_opt_rw(cls_feat_opt, "fcd_step_samples",
               &FeatureOptions::fcd_step_samples);
    cls_feat_opt.def_rw("fcd_p_order", &FeatureOptions::fcd_p_order);
    def_opt_rw(cls_feat_opt, "eps", &FeatureOptions::eps);
    cls_feat_opt.def_rw("loss_delta", &FeatureOptions::loss_delta);
    def_opt_rw(cls_feat_opt, "loss_eps", &FeatureOptions::loss_eps);
    cls_feat_opt
        .def_prop_rw(
            "loss_weights",
            [vec_to_f64_shaped_checked](const FeatureOptions &o) -> nb::object {
              if (o.loss_weights.empty() && o.loss_weights_shape.empty()) {
                return nb::none();
              }
              return vec_to_f64_shaped_checked(o.loss_weights,
                                               o.loss_weights_shape,
                                               "FeatureOptions.loss_weights");
            },
            [assign_shaped_f64](FeatureOptions &o, nb::handle v) {
              assign_shaped_f64(o.loss_weights, o.loss_weights_shape, v,
                                /*allow_none=*/true,
                                "FeatureOptions.loss_weights");
            })
        .def_prop_rw(
            "loss_weights_shape",
            [](const FeatureOptions &o) { return o.loss_weights_shape; },
            [](FeatureOptions &o, nb::handle v) {
              o.loss_weights_shape = to_size_vec(v);
            })
        .def_prop_rw(
            "spatial_reduction",
            [](const FeatureOptions &o) { return o.spatial_reduction; },
            [parse_fit_spatial_reduction](FeatureOptions &o, nb::handle v) {
              o.spatial_reduction = parse_fit_spatial_reduction(v);
            })
        .def_prop_rw(
            "roi_indices",
            [](const FeatureOptions &o) { return o.roi_indices; },
            [](FeatureOptions &o, nb::handle v) {
              o.roi_indices = v.is_none() ? std::vector<int64_t>{}
                                          : to_integer_vec<int64_t>(v);
            });

    auto cls_traj_spec =
        nb::class_<TrajectoryTargetSpec>(fit, "TrajectoryTargetSpec");
    cls_traj_spec.def(nb::init<>())
        .def(
            "__init__",
            [assign_shaped_f64, parse_loss_kind_obj](
                TrajectoryTargetSpec *self, nb::object target_data,
                nb::object target_shape, int monitor_idx, nb::object loss,
                double weight, nb::object weights, nb::object weights_shape,
                double delta, double w_env, double w_phase, double eps,
                std::optional<int64_t> voi, std::optional<int64_t> mode) {
              TrajectoryTargetSpec tmp;
              if (!target_data.is_none()) {
                assign_shaped_f64(tmp.target_data, tmp.target_shape,
                                  target_data, /*allow_none=*/false,
                                  "TrajectoryTargetSpec.target_data");
              }
              if (!target_shape.is_none()) {
                tmp.target_shape = to_size_vec(target_shape);
              }
              tmp.monitor_idx = monitor_idx;
              tmp.loss =
                  loss.is_none() ? LossKind::Mse : parse_loss_kind_obj(loss);
              tmp.weight = weight;
              if (!weights.is_none()) {
                assign_shaped_f64(tmp.weights, tmp.weights_shape, weights,
                                  /*allow_none=*/true,
                                  "TrajectoryTargetSpec.weights");
              }
              if (!weights_shape.is_none()) {
                tmp.weights_shape = to_size_vec(weights_shape);
              }
              tmp.delta = delta;
              tmp.w_env = w_env;
              tmp.w_phase = w_phase;
              tmp.eps = eps;
              tmp.voi = voi;
              tmp.mode = mode;
              new (self) TrajectoryTargetSpec(std::move(tmp));
            },
            nb::arg("target_data") = nb::none(),
            nb::arg("target_shape") = nb::none(), nb::arg("monitor_idx") = 0,
            nb::arg("loss") = LossKind::Mse, nb::arg("weight") = 1.0,
            nb::arg("weights") = nb::none(),
            nb::arg("weights_shape") = nb::none(), nb::arg("delta") = 1.0,
            nb::arg("w_env") = 1.0, nb::arg("w_phase") = 1.0,
            nb::arg("eps") = 1e-6, nb::arg("voi") = nb::none(),
            nb::arg("mode") = nb::none())
        .def_prop_rw(
            "target_data",
            [vec_to_f64_shaped_checked](const TrajectoryTargetSpec &s) {
              return vec_to_f64_shaped_checked(
                  s.target_data, s.target_shape,
                  "TrajectoryTargetSpec.target_data");
            },
            [assign_shaped_f64](TrajectoryTargetSpec &s, nb::handle v) {
              assign_shaped_f64(s.target_data, s.target_shape, v,
                                /*allow_none=*/false,
                                "TrajectoryTargetSpec.target_data");
            })
        .def_prop_rw(
            "target_shape",
            [](const TrajectoryTargetSpec &s) { return s.target_shape; },
            [](TrajectoryTargetSpec &s, nb::handle v) {
              s.target_shape = to_size_vec(v);
            })
        .def_rw("monitor_idx", &TrajectoryTargetSpec::monitor_idx)
        .def_prop_rw(
            "loss", [](const TrajectoryTargetSpec &s) { return s.loss; },
            [parse_loss_kind_obj](TrajectoryTargetSpec &s, nb::handle v) {
              s.loss = parse_loss_kind_obj(v);
            })
        .def_rw("weight", &TrajectoryTargetSpec::weight)
        .def_prop_rw(
            "weights",
            [vec_to_f64_shaped_checked](
                const TrajectoryTargetSpec &s) -> nb::object {
              if (s.weights.empty() && s.weights_shape.empty()) {
                return nb::none();
              }
              return vec_to_f64_shaped_checked(
                  s.weights, s.weights_shape, "TrajectoryTargetSpec.weights");
            },
            [assign_shaped_f64](TrajectoryTargetSpec &s, nb::handle v) {
              assign_shaped_f64(s.weights, s.weights_shape, v,
                                /*allow_none=*/true,
                                "TrajectoryTargetSpec.weights");
            })
        .def_prop_rw(
            "weights_shape",
            [](const TrajectoryTargetSpec &s) { return s.weights_shape; },
            [](TrajectoryTargetSpec &s, nb::handle v) {
              s.weights_shape = to_size_vec(v);
            })
        .def_rw("delta", &TrajectoryTargetSpec::delta)
        .def_rw("w_env", &TrajectoryTargetSpec::w_env)
        .def_rw("w_phase", &TrajectoryTargetSpec::w_phase)
        .def_rw("eps", &TrajectoryTargetSpec::eps);
    def_opt_rw(cls_traj_spec, "voi", &TrajectoryTargetSpec::voi);
    def_opt_rw(cls_traj_spec, "mode", &TrajectoryTargetSpec::mode);

    auto cls_feat_spec =
        nb::class_<FeatureTargetSpec>(fit, "FeatureTargetSpec");
    cls_feat_spec.def(nb::init<>())
        .def(
            "__init__",
            [assign_shaped_f64, parse_loss_kind_obj, parse_voi_indices](
                FeatureTargetSpec *self, std::string feature,
                nb::object target_value, nb::object target_shape,
                int monitor_idx, nb::object loss, double weight,
                nb::object options, nb::object voi_indices,
                std::optional<int64_t> mode, nb::object voi) {
              FeatureTargetSpec tmp;
              tmp.feature = std::move(feature);
              if (!target_value.is_none()) {
                assign_shaped_f64(tmp.target_value, tmp.target_shape,
                                  target_value, /*allow_none=*/false,
                                  "FeatureTargetSpec.target_value");
              }
              if (!target_shape.is_none()) {
                tmp.target_shape = to_size_vec(target_shape);
              }
              tmp.monitor_idx = monitor_idx;
              tmp.loss =
                  loss.is_none() ? LossKind::Mse : parse_loss_kind_obj(loss);
              tmp.weight = weight;
              if (!options.is_none()) {
                tmp.options = nb::cast<FeatureOptions>(options);
              }
              if (!voi_indices.is_none() && !voi.is_none()) {
                throw std::invalid_argument(
                    "FeatureTargetSpec: specify at most one of voi_indices or "
                    "voi");
              }
              if (!voi_indices.is_none()) {
                tmp.voi_indices = parse_voi_indices(voi_indices);
              } else if (!voi.is_none()) {
                tmp.voi_indices = parse_voi_indices(voi);
              }
              tmp.mode = mode;
              new (self) FeatureTargetSpec(std::move(tmp));
            },
            nb::arg("feature") = "", nb::arg("target_value") = nb::none(),
            nb::arg("target_shape") = nb::none(), nb::arg("monitor_idx") = 0,
            nb::arg("loss") = LossKind::Mse, nb::arg("weight") = 1.0,
            nb::arg("options") = nb::none(),
            nb::arg("voi_indices") = nb::none(), nb::arg("mode") = nb::none(),
            nb::arg("voi") = nb::none())
        .def_rw("feature", &FeatureTargetSpec::feature)
        .def_prop_rw(
            "target_value",
            [vec_to_f64_shaped_checked](const FeatureTargetSpec &s) {
              return vec_to_f64_shaped_checked(
                  s.target_value, s.target_shape,
                  "FeatureTargetSpec.target_value");
            },
            [assign_shaped_f64](FeatureTargetSpec &s, nb::handle v) {
              assign_shaped_f64(s.target_value, s.target_shape, v,
                                /*allow_none=*/false,
                                "FeatureTargetSpec.target_value");
            })
        .def_prop_rw(
            "target_shape",
            [](const FeatureTargetSpec &s) { return s.target_shape; },
            [](FeatureTargetSpec &s, nb::handle v) {
              s.target_shape = to_size_vec(v);
            })
        .def_rw("monitor_idx", &FeatureTargetSpec::monitor_idx)
        .def_prop_rw(
            "loss", [](const FeatureTargetSpec &s) { return s.loss; },
            [parse_loss_kind_obj](FeatureTargetSpec &s, nb::handle v) {
              s.loss = parse_loss_kind_obj(v);
            })
        .def_rw("weight", &FeatureTargetSpec::weight)
        .def_rw("options", &FeatureTargetSpec::options)
        .def_prop_rw(
            "voi_indices",
            [](const FeatureTargetSpec &s) { return s.voi_indices; },
            [parse_voi_indices](FeatureTargetSpec &s, nb::handle v) {
              s.voi_indices = parse_voi_indices(v);
            })
        .def_prop_rw(
            "voi",
            [](const FeatureTargetSpec &s) -> nb::object {
              if (s.voi_indices.empty()) return nb::none();
              if (s.voi_indices.size() == 1u) return nb::cast(s.voi_indices[0]);
              return nb::cast(s.voi_indices);
            },
            [parse_voi_indices](FeatureTargetSpec &s, nb::handle v) {
              s.voi_indices = parse_voi_indices(v);
            })
        .def(
            "set_voi",
            [parse_voi_indices](FeatureTargetSpec &s, nb::handle v) {
              s.voi_indices = parse_voi_indices(v);
            },
            nb::arg("voi") = nb::none());
    def_opt_rw(cls_feat_spec, "mode", &FeatureTargetSpec::mode);

    // Standalone Tier-2a & Direct Tier-2b Target Evaluators
    fit.def(
        "compute_feature_vjp_2d",
        [parse_tc, vec_to_f64_shaped](nb::handle y_h,
                                      const std::string &feature,
                                      nb::object options_obj,
                                      nb::object grad_h) {
          size_t T = 0u, C = 0u;
          std::vector<size_t> sh;
          auto y = parse_tc(y_h, T, C, sh);
          FeatureOptions opt = options_obj.is_none()
                                   ? FeatureOptions{}
                                   : nb::cast<FeatureOptions>(options_obj);
          const bool has_grad = !grad_h.is_none();
          std::vector<double> gf;
          if (has_grad) {
            if (!nb::ndarray_check(grad_h) &&
                !is_non_string_sequence(grad_h)) {
              gf = {py_to_f64_scalar(grad_h,
                                     "compute_feature_vjp_2d grad_feat")};
            } else {
              std::vector<size_t> gf_sh;
              gf = to_double_vec(grad_h, &gf_sh);
            }
          }
          tvb::fit::feat::FeatureVjp2dResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::feat::compute_feature_vjp_2d(
                feature, y.data(), T, C,
                (has_grad && !gf.empty()) ? gf.data() : nullptr, gf.size(),
                opt);
          }
          if (has_grad && gf.size() != res.features.size()) {
            throw std::invalid_argument(
                "compute_feature_vjp_2d: grad_feat length mismatch for '" +
                feature + "' (" + std::to_string(gf.size()) +
                " vs expected " + std::to_string(res.features.size()) + ")");
          }
          nb::object g_out =
              has_grad ? vec_to_f64_shaped(res.grad_input, sh) : nb::none();
          return nb::make_tuple(
              vec_to_f64_shaped(res.features, res.feat_shape), g_out);
        },
        nb::arg("y"), nb::arg("feature"),
        nb::arg("options") = FeatureOptions{},
        nb::arg("grad_feat") = nb::none());

    fit.def(
        "extract_feature_target",
        [vec_to_f64_shaped](const FeatureTargetSpec &spec, nb::handle data_h,
                            nb::handle times_h) {
          ContigFpView dv =
              extract_contig_fp_view(data_h, "extract_feature_target data");
          ContigF64View tv =
              extract_contig_f64_view(times_h, "extract_feature_target times");
          if (!times_h.is_none() && tv.shape.size() != 1u) {
            throw std::invalid_argument(
                "extract_feature_target: times must be 1D float64 array or "
                "None");
          }
          static constexpr double kEmptyTimesDummy = 0.0;
          const double *t_ptr =
              times_h.is_none()
                  ? nullptr
                  : ((tv.total_elems > 0u) ? tv.ptr : &kEmptyTimesDummy);
          const size_t n_times = times_h.is_none() ? 0u : tv.total_elems;
          tvb::fit::feat::FeatureExtractResult res;
          {
            nb::gil_scoped_release nogil;
            if (dv.is_f32) {
              res = tvb::fit::feat::extract_feature_target(
                  spec, t_ptr, n_times, dv.f32, dv.shape);
            } else {
              res = tvb::fit::feat::extract_feature_target(
                  spec, t_ptr, n_times, dv.f64, dv.shape);
            }
          }
          return vec_to_f64_shaped(res.features, res.shape);
        },
        nb::arg("spec"), nb::arg("data"), nb::arg("times") = nb::none());

    auto eval_with_cotan = [](const ContigFpView &dv, bool compute_grad,
                              auto &&fn) -> nb::tuple {
      if (!compute_grad) {
        double loss = 0.0;
        {
          nb::gil_scoped_release nogil;
          loss = fn(nullptr);
        }
        return nb::make_tuple(loss, nb::none());
      }
      auto cot_arr = make_owned_array<float>(dv.shape);
      float *cot_ptr = (dv.total_elems > 0u) ? cot_arr.data() : nullptr;
      double loss = 0.0;
      {
        nb::gil_scoped_release nogil;
        loss = fn(cot_ptr);
      }
      return nb::make_tuple(loss, nb::cast(cot_arr, nb::rv_policy::move));
    };

    fit.def(
        "eval_feature_target",
        [eval_with_cotan](const FeatureTargetSpec &spec, nb::handle times_h,
                          nb::handle data_h, bool compute_grad) {
          ContigFpView dv =
              extract_contig_fp_view(data_h, "eval_feature_target data");
          ContigF64View tv =
              extract_contig_f64_view(times_h, "eval_feature_target times");
          if (!times_h.is_none() && tv.shape.size() != 1u) {
            throw std::invalid_argument(
                "eval_feature_target: times must be 1D float64 array or None");
          }
          static constexpr double kEmptyTimesDummy = 0.0;
          const double *t_ptr =
              times_h.is_none()
                  ? nullptr
                  : ((tv.total_elems > 0u) ? tv.ptr : &kEmptyTimesDummy);
          const size_t n_times = times_h.is_none() ? 0u : tv.total_elems;
          auto run_eval = [&](float *cot_ptr) -> double {
            if (dv.is_f32) {
              return tvb::fit::feat::eval_feature_target(
                  spec, t_ptr, n_times, dv.f32, dv.shape, cot_ptr);
            }
            return tvb::fit::feat::eval_feature_target(
                spec, t_ptr, n_times, dv.f64, dv.shape, cot_ptr);
          };
          return eval_with_cotan(dv, compute_grad, run_eval);
        },
        nb::arg("spec"), nb::arg("times").none(), nb::arg("data"),
        nb::arg("compute_grad") = true);

    fit.def(
        "eval_trajectory_target",
        [eval_with_cotan](const TrajectoryTargetSpec &spec, nb::handle data_h,
                          bool compute_grad) {
          ContigFpView dv =
              extract_contig_fp_view(data_h, "eval_trajectory_target data");
          auto run_eval = [&](float *cot_ptr) -> double {
            if (dv.is_f32) {
              return tvb::fit::feat::eval_trajectory_target(spec, dv.f32,
                                                            dv.shape, cot_ptr);
            }
            return tvb::fit::feat::eval_trajectory_target(spec, dv.f64,
                                                          dv.shape, cot_ptr);
          };
          return eval_with_cotan(dv, compute_grad, run_eval);
        },
        nb::arg("spec"), nb::arg("data"), nb::arg("compute_grad") = true);

    // Fused Multi-Seed Adjoint & Sweep Target Scoring
    nb::class_<FusedAdjointSeedTask>(fit, "FusedAdjointSeedTask")
        .def(nb::init<>())
        .def(
            "__init__",
            [](FusedAdjointSeedTask *self,
               std::shared_ptr<const CompiledNetwork> net,
               std::shared_ptr<const MonitorPlan> plan, AdjointConfig config,
               nb::object final_state_cotangents) {
              FusedAdjointSeedTask tmp;
              tmp.net = std::move(net);
              tmp.plan = std::move(plan);
              tmp.config = std::move(config);
              tmp.final_state_cotangents = to_float_vec_list(
                  final_state_cotangents, "final-state cotangent arrays");
              new (self) FusedAdjointSeedTask(std::move(tmp));
            },
            nb::arg("net") = nb::none(), nb::arg("plan") = nb::none(),
            nb::arg("config") = AdjointConfig{},
            nb::arg("final_state_cotangents") = nb::none())
        .def_prop_rw(
            "net", [](const FusedAdjointSeedTask &t) { return t.net; },
            [](FusedAdjointSeedTask &t, nb::handle v) {
              t.net = v.is_none()
                          ? std::shared_ptr<const CompiledNetwork>{}
                          : nb::cast<std::shared_ptr<const CompiledNetwork>>(v);
            })
        .def_prop_rw(
            "plan", [](const FusedAdjointSeedTask &t) { return t.plan; },
            [](FusedAdjointSeedTask &t, nb::handle v) {
              t.plan = v.is_none()
                           ? std::shared_ptr<const MonitorPlan>{}
                           : nb::cast<std::shared_ptr<const MonitorPlan>>(v);
            })
        .def_rw("config", &FusedAdjointSeedTask::config)
        .def_prop_rw(
            "final_state_cotangents",
            [](const FusedAdjointSeedTask &t) {
              return t.final_state_cotangents;
            },
            [](FusedAdjointSeedTask &t, nb::handle v) {
              t.final_state_cotangents =
                  to_float_vec_list(v, "final-state cotangent arrays");
            });

    nb::class_<FusedAdjointEvalResult>(fit, "FusedAdjointEvalResult")
        .def_ro("data_loss", &FusedAdjointEvalResult::data_loss)
        .def_prop_ro("target_losses",
                     [vec_to_f64_shaped](const FusedAdjointEvalResult &r) {
                       return vec_to_f64_shaped(r.target_losses,
                                                {r.target_losses.size()});
                     })
        .def_prop_ro("per_seed_losses",
                     [vec_to_f64_shaped](const FusedAdjointEvalResult &r) {
                       return vec_to_f64_shaped(r.per_seed_losses,
                                                {r.per_seed_losses.size()});
                     })
        .def_ro("seed_results", &FusedAdjointEvalResult::seed_results);

    fit.def(
        "run_fused_adjoint_targets",
        [extract_fit_targets](std::shared_ptr<const CompiledNetwork> net,
                              std::shared_ptr<const MonitorPlan> plan,
                              nb::handle tasks_h, nb::handle targets_h,
                              bool compute_grad,
                              AdjointBatchConfig batch_cfg) {
          auto tasks = to_obj_vec<FusedAdjointSeedTask>(tasks_h);
          auto targets = extract_fit_targets(targets_h);
          FusedAdjointEvalResult res;
#ifdef __EMSCRIPTEN__
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::optim::run_fused_adjoint_targets(
                std::move(net), std::move(plan), tasks, targets, compute_grad,
                batch_cfg);
          }
#else
          std::atomic<bool> done{false};
          std::atomic<bool> cancel{false};
          std::exception_ptr worker_exc = nullptr;
          std::thread coord([&]() {
            try {
              res = tvb::fit::optim::run_fused_adjoint_targets(
                  net, plan, tasks, targets, compute_grad, batch_cfg, &cancel);
            } catch (...) {
              worker_exc = std::current_exception();
            }
            done.store(true, std::memory_order_release);
          });
          bool aborted_py = false;
          while (!done.load(std::memory_order_acquire)) {
            {
              nb::gil_scoped_release nogil;
              std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            if (PyErr_CheckSignals() != 0) {
              cancel.store(true, std::memory_order_release);
              aborted_py = true;
              break;
            }
          }
          {
            nb::gil_scoped_release nogil;
            coord.join();
          }
          if (aborted_py) throw nb::python_error();
          if (worker_exc) std::rethrow_exception(worker_exc);
#endif
          return res;
        },
        nb::arg("net").none(), nb::arg("plan").none(), nb::arg("tasks"),
        nb::arg("targets"), nb::arg("compute_grad") = true,
        nb::arg("batch_cfg") = AdjointBatchConfig{});

    nb::class_<SweepTargetScoreResult>(fit, "SweepTargetScoreResult")
        .def_ro("n_sweep", &SweepTargetScoreResult::n_sweep)
        .def_ro("n_targets", &SweepTargetScoreResult::n_targets)
        .def_prop_ro(
            "data_losses",
            [vec_to_f64_shaped_checked](const SweepTargetScoreResult &r) {
              const size_t ns = static_cast<size_t>(std::max(0, r.n_sweep));
              return vec_to_f64_shaped_checked(
                  r.data_losses, {ns}, "SweepTargetScoreResult.data_losses");
            })
        .def_prop_ro(
            "target_losses",
            [vec_to_f64_shaped_checked](const SweepTargetScoreResult &r) {
              const size_t ns = static_cast<size_t>(std::max(0, r.n_sweep));
              const size_t nt = static_cast<size_t>(std::max(0, r.n_targets));
              return vec_to_f64_shaped_checked(
                  r.target_losses, {ns, nt},
                  "SweepTargetScoreResult.target_losses");
            })
        .def_prop_ro("ranking",
                     [](const SweepTargetScoreResult &r) {
                       auto arr =
                           make_owned_array<int64_t>({r.ranking.size()});
                       int64_t *dst = arr.data();
                       for (size_t i = 0u; i < r.ranking.size(); ++i) {
                         dst[i] = checked_int_cast<int64_t>(r.ranking[i]);
                       }
                       return nb::cast(arr, nb::rv_policy::move);
                     })
        .def_ro("best_index", &SweepTargetScoreResult::best_index)
        .def_ro("best_loss", &SweepTargetScoreResult::best_loss);

    fit.def(
        "score_targets_on_sweep",
        [extract_fit_targets](const SweepResult &sweep_result,
                              nb::handle targets_h,
                              std::shared_ptr<const MonitorPlan> plan,
                              int burn_in_steps, int n_steps,
                              int max_workers) {
          auto targets = extract_fit_targets(targets_h);
          SweepTargetScoreResult res;
          {
            nb::gil_scoped_release nogil;
            res = tvb::fit::optim::score_targets_on_sweep(
                sweep_result, targets, plan.get(), burn_in_steps, n_steps,
                max_workers);
          }
          return res;
        },
        nb::arg("sweep_result"), nb::arg("targets"),
        nb::arg("plan") = nb::none(), nb::arg("burn_in_steps") = 0,
        nb::arg("n_steps") = 0, nb::arg("max_workers") = 0);

    fit.def(
        "neural_ode_deriv_loss_grad",
        [vec_to_f64_shaped](
            const NeuralOdeSpec &spec, nb::handle weights_h, nb::handle x_h,
            nb::handle dx_target_h, nb::object c_h, nb::object params_h,
            nb::object lc_h, nb::object sample_weights_h, double l2_reg) {
          CompiledNeuralOde cnode = compile_neural_ode_spec(spec);
          std::vector<float> w_vec;
          if (!weights_h.is_none()) {
            w_vec = to_float_vec(weights_h);
            if (w_vec.size() != cnode.weights.size()) {
              throw std::invalid_argument(
                  "neural_ode_deriv_loss_grad: weights length mismatch");
            }
            for (float v : w_vec) {
              if (!std::isfinite(v)) {
                throw std::invalid_argument(
                    "neural_ode_deriv_loss_grad: non-finite weight");
              }
            }
          } else {
            w_vec = cnode.weights;
          }

          const size_t sv = static_cast<size_t>(cnode.desc.n_svar);
          const size_t cv = static_cast<size_t>(cnode.desc.n_cvar);
          const size_t nlc = static_cast<size_t>(cnode.desc.n_lc);
          const size_t np = static_cast<size_t>(cnode.desc.n_parm);

          std::vector<float> x_vec = to_float_vec(x_h);
          if (x_vec.empty() || (x_vec.size() % sv) != 0u) {
            throw std::invalid_argument(
                "neural_ode_deriv_loss_grad: x size must be non-empty multiple of n_svar");
          }
          const size_t n_samples = x_vec.size() / sv;
          if (n_samples > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::overflow_error(
                "neural_ode_deriv_loss_grad: n_samples overflow");
          }

          std::vector<float> y_vec = to_float_vec(dx_target_h);
          if (y_vec.size() != x_vec.size()) {
            throw std::invalid_argument(
                "neural_ode_deriv_loss_grad: dx_target size must match x");
          }

          std::vector<float> c_vec;
          if (cv > 0u && !c_h.is_none()) {
            c_vec = to_float_vec(c_h);
            if (c_vec.size() != n_samples * cv) {
              throw std::invalid_argument(
                  "neural_ode_deriv_loss_grad: c size must equal n_samples * n_cvar");
            }
          }
          std::vector<float> p_vec;
          if (np > 0u && !params_h.is_none()) {
            p_vec = to_float_vec(params_h);
            if (p_vec.size() != n_samples * np) {
              throw std::invalid_argument(
                  "neural_ode_deriv_loss_grad: params size must equal n_samples * n_parm");
            }
          }
          std::vector<float> lc_vec;
          if (nlc > 0u && !lc_h.is_none()) {
            lc_vec = to_float_vec(lc_h);
            if (lc_vec.size() != n_samples * nlc) {
              throw std::invalid_argument(
                  "neural_ode_deriv_loss_grad: lc size must equal n_samples * n_lc");
            }
          }
          if (!std::isfinite(l2_reg) || l2_reg < 0.0) {
            throw std::invalid_argument(
                "neural_ode_deriv_loss_grad: l2_reg must be finite and >= 0");
          }
          std::vector<float> sw_vec;
          if (!sample_weights_h.is_none()) {
            sw_vec = to_float_vec(sample_weights_h);
            if (sw_vec.size() != n_samples) {
              throw std::invalid_argument(
                  "neural_ode_deriv_loss_grad: sample_weights size must equal n_samples");
            }
            double wsum_chk = 0.0;
            for (float sw_v : sw_vec) {
              if (!std::isfinite(sw_v) || sw_v < 0.0f) {
                throw std::invalid_argument(
                    "neural_ode_deriv_loss_grad: sample_weights must be finite and >= 0");
              }
              wsum_chk += static_cast<double>(sw_v);
            }
            if (!(wsum_chk > 0.0)) {
              throw std::invalid_argument(
                  "neural_ode_deriv_loss_grad: sample_weights sum must be > 0");
            }
          }

          std::vector<double> grad(w_vec.size(), 0.0);
          double loss = 0.0;
          {
            nb::gil_scoped_release nogil;
            loss = ::tvb::neural_ode_deriv_mse_vjp(
                &cnode.desc, w_vec.data(), static_cast<int>(n_samples),
                x_vec.data(), c_vec.empty() ? nullptr : c_vec.data(),
                lc_vec.empty() ? nullptr : lc_vec.data(),
                p_vec.empty() ? nullptr : p_vec.data(), y_vec.data(),
                sw_vec.empty() ? nullptr : sw_vec.data(), l2_reg, grad.data());
          }
          return nb::make_tuple(loss, vec_to_f64_shaped(grad, {grad.size()}));
        },
        nb::arg("spec"), nb::arg("weights"), nb::arg("x"),
        nb::arg("dx_target"), nb::arg("c") = nb::none(),
        nb::arg("params") = nb::none(), nb::arg("lc") = nb::none(),
        nb::arg("sample_weights") = nb::none(), nb::arg("l2_reg") = 0.0);

    fit.def(
        "bijector_inverse",
        [vec_to_f64_shaped](nb::handle theta_h, nb::handle specs_h) {
          auto theta = to_double_vec(theta_h);
          auto specs = to_obj_vec<BijectorSpec>(specs_h);
          if (specs.size() != theta.size()) {
            throw std::invalid_argument(
                "bijector_inverse: theta and specs length mismatch");
          }
          std::vector<double> z(theta.size());
          tvb::fit::optim::bijector_inverse_vec(
              theta.data(), specs.data(), theta.size(), z.data());
          return vec_to_f64_shaped(z, {z.size()});
        },
        nb::arg("theta"), nb::arg("specs"));

    fit.def(
        "bijector_log_abs_det_jac_and_grad",
        [vec_to_f64_shaped](nb::handle z_h, nb::handle specs_h) {
          auto z = to_double_vec(z_h);
          auto specs = to_obj_vec<BijectorSpec>(specs_h);
          if (specs.size() != z.size()) {
            throw std::invalid_argument(
                "bijector_log_abs_det_jac_and_grad: z and specs length mismatch");
          }
          std::vector<double> grad(z.size(), 0.0);
          const double lj =
              tvb::fit::optim::bijector_log_abs_det_jac_and_grad(
                  z.data(), specs.data(), z.size(), grad.data());
          return nb::make_tuple(lj, vec_to_f64_shaped(grad, {grad.size()}));
        },
        nb::arg("z"), nb::arg("specs"));

    fit.def(
        "stick_breaking_simplex_forward",
        [vec_to_f64_shaped](nb::handle u_h) {
          auto u = to_double_vec(u_h);
          const size_t K = u.size() + 1u;
          if (K < 2u) {
            throw std::invalid_argument(
                "stick_breaking_simplex_forward: u must be non-empty (K >= 2)");
          }
          std::vector<double> theta(K, 0.0);
          std::vector<double> z_stick(K, 0.0);
          tvb::fit::optim::stick_breaking_simplex_forward(
              u.data(), K, theta.data(), z_stick.data());
          return nb::make_tuple(vec_to_f64_shaped(theta, {K}),
                                vec_to_f64_shaped(z_stick, {K}));
        },
        nb::arg("u"));

    fit.def(
        "stick_breaking_simplex_inverse",
        [vec_to_f64_shaped](nb::handle theta_h, double eps) {
          auto theta = to_double_vec(theta_h);
          const size_t K = theta.size();
          if (K < 2u) {
            throw std::invalid_argument(
                "stick_breaking_simplex_inverse: theta length must be >= 2");
          }
          std::vector<double> u(K - 1u, 0.0);
          tvb::fit::optim::stick_breaking_simplex_inverse(
              theta.data(), K, u.data(), eps);
          return vec_to_f64_shaped(u, {K - 1u});
        },
        nb::arg("theta"), nb::arg("eps") = 1e-12);

    fit.def(
        "stick_breaking_simplex_vjp",
        [vec_to_f64_shaped, req_f64_expected](nb::handle theta_h,
                                              nb::handle z_stick_h,
                                              nb::handle grad_theta_h) {
          auto theta = to_double_vec(theta_h);
          const size_t K = theta.size();
          if (K < 2u) {
            throw std::invalid_argument(
                "stick_breaking_simplex_vjp: theta length must be >= 2");
          }
          auto z_stick = req_f64_expected(
              z_stick_h, K, "stick_breaking_simplex_vjp z_stick");
          auto g_th = req_f64_expected(
              grad_theta_h, K, "stick_breaking_simplex_vjp grad_theta");
          std::vector<double> grad_u(K - 1u, 0.0);
          tvb::fit::optim::stick_breaking_simplex_vjp(
              theta.data(), z_stick.data(), g_th.data(), K, grad_u.data());
          return vec_to_f64_shaped(grad_u, {K - 1u});
        },
        nb::arg("theta"), nb::arg("z_stick"), nb::arg("grad_theta"));

    fit.def(
        "stick_breaking_simplex_log_abs_det_jac_and_grad",
        [vec_to_f64_shaped](nb::handle u_h) {
          auto u = to_double_vec(u_h);
          const size_t K = u.size() + 1u;
          if (K < 2u) {
            throw std::invalid_argument(
                "stick_breaking_simplex_log_abs_det_jac_and_grad: u must be non-empty");
          }
          std::vector<double> grad_u(K - 1u, 0.0);
          const double lj =
              tvb::fit::optim::stick_breaking_simplex_log_abs_det_jac_and_grad(
                  u.data(), K, grad_u.data());
          return nb::make_tuple(lj, vec_to_f64_shaped(grad_u, {K - 1u}));
        },
        nb::arg("u"));


    using tvb::fit::optim::CppAdamWRunConfig;
    using tvb::fit::optim::CppAdamWRunResult;
    nb::class_<CppAdamWRunConfig>(fit, "CppAdamWRunConfig")
        .def(nb::init<>())
        .def_rw("lr", &CppAdamWRunConfig::lr)
        .def_rw("beta1", &CppAdamWRunConfig::beta1)
        .def_rw("beta2", &CppAdamWRunConfig::beta2)
        .def_rw("eps", &CppAdamWRunConfig::eps)
        .def_rw("weight_decay", &CppAdamWRunConfig::weight_decay)
        .def_rw("max_grad_norm", &CppAdamWRunConfig::max_grad_norm)
        .def_rw("warmup_steps", &CppAdamWRunConfig::warmup_steps)
        .def_rw("total_steps", &CppAdamWRunConfig::total_steps)
        .def_rw("n_steps", &CppAdamWRunConfig::n_steps)
        .def_rw("restore_best", &CppAdamWRunConfig::restore_best)
        .def_rw("tol", &CppAdamWRunConfig::tol)
        .def_prop_rw(
            "lr_multipliers",
            [](const CppAdamWRunConfig &c) { return c.lr_multipliers; },
            [](CppAdamWRunConfig &c, nb::handle v) {
              c.lr_multipliers = to_double_vec(v);
            });

    nb::class_<CppAdamWRunResult>(fit, "CppAdamWRunResult")
        .def_prop_ro("z_opt",
                     [vec_to_f64_shaped](const CppAdamWRunResult &r) {
                       return vec_to_f64_shaped(r.z_opt, {r.z_opt.size()});
                     })
        .def_ro("loss", &CppAdamWRunResult::loss)
        .def_ro("history_loss", &CppAdamWRunResult::history_loss)
        .def_ro("history_grad_norm", &CppAdamWRunResult::history_grad_norm)
        .def_ro("n_iter", &CppAdamWRunResult::n_iter)
        .def_ro("success", &CppAdamWRunResult::success);


  }
}

}  // namespace tvb::ir
