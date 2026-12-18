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

// Nanobind bindings for `_cpp.fit` Bayesian & posterior inference: PSIS-LOO,
// Stan-derived L-BFGS / Pathfinder / Laplace / Adaptive Multinomial NUTS,
// CppFitPosterior, CppShootingPosterior, and Python callback runners.

#include "nb_fit_common.hpp"

namespace tvb::ir {

namespace nb = nanobind;

void bind_fit_bayes(nanobind::module_ &parent, nanobind::module_ &m_ir) {
  using namespace nb_detail;
  using ::tvb::make_owned_array;
  using ::tvb::make_owned_ndarray;
  (void)m_ir;
  auto fit = fit_nb::get_or_create_fit_submodule(parent);
  const auto vec_to_f64_shaped = &fit_nb::vec_to_f64_shaped;
  const auto vec_to_f64_shaped_checked = &fit_nb::vec_to_f64_shaped_checked;
  const auto extract_fit_targets = &fit_nb::extract_fit_targets;
  const auto vec_to_i32_shaped = &fit_nb::vec_to_i32_shaped;
  const auto vec_to_u8_shaped = &fit_nb::vec_to_u8_shaped;
  const auto vec_to_i64_shaped = &fit_nb::vec_to_i64_shaped;
  const auto req_f64_expected = &fit_nb::req_f64_expected;

  {
    using tvb::fit::bayes::CppFitPosterior;
    using tvb::fit::bayes::CppFitPosteriorConfig;
    using tvb::fit::bayes::CppShootingPosterior;
    using tvb::fit::bayes::CppShootingPosteriorConfig;
    using tvb::fit::optim::BijectorSpec;
    using tvb::fit::optim::CppAdamWRunConfig;
    using tvb::fit::optim::CppAdamWRunResult;
    using tvb::fit::bayes::CppFitPriorKind;
    using tvb::fit::bayes::CppFitPriorSpec;
    using tvb::fit::bayes::CppFitSlotKind;
    using tvb::fit::bayes::CppFitSlotSpec;
    using tvb::fit::bayes::LbfgsConfig;
    using tvb::fit::bayes::LbfgsResult;
    using tvb::fit::bayes::LaplaceConfig;
    using tvb::fit::bayes::MetricKind;
    using tvb::fit::bayes::NutsConfig;
    using tvb::fit::bayes::PathfinderConfig;
    using tvb::fit::bayes::PsisResult;
    using LaplaceCppResult = tvb::fit::bayes::LaplaceResult;
    using NutsCppResult = tvb::fit::bayes::NutsResult;
    using PathfinderCppResult = tvb::fit::bayes::PathfinderResult;

    nb::class_<PsisResult>(fit, "PsisResult")
        .def_ro("pareto_k", &PsisResult::pareto_k)
        .def_prop_ro("weights",
                     [vec_to_f64_shaped](const PsisResult &r) {
                       return vec_to_f64_shaped(r.weights, {r.weights.size()});
                     })
        .def_prop_ro("log_weights",
                     [vec_to_f64_shaped](const PsisResult &r) {
                       return vec_to_f64_shaped(r.log_weights,
                                                {r.log_weights.size()});
                     });

    fit.def(
        "psis_smooth_weights",
        [](nb::handle log_ratios_h) {
          auto lr = to_double_vec(log_ratios_h);
          if (lr.empty()) {
            throw std::invalid_argument(
                "psis_smooth_weights: log_ratios must not be empty");
          }
          nb::gil_scoped_release nogil;
          return tvb::fit::bayes::psis_smooth_weights(lr.data(), lr.size());
        },
        nb::arg("log_ratios"));

    nb::enum_<MetricKind>(fit, "MetricKind")
        .value("UnitE", MetricKind::UnitE)
        .value("DiagE", MetricKind::DiagE)
        .value("DenseE", MetricKind::DenseE);

    nb::class_<LbfgsConfig>(fit, "LbfgsConfig")
        .def(nb::init<>())
        .def_rw("max_iters", &LbfgsConfig::max_iters)
        .def_rw("history_size", &LbfgsConfig::history_size)
        .def_rw("init_alpha", &LbfgsConfig::init_alpha)
        .def_rw("tol_obj", &LbfgsConfig::tol_obj)
        .def_rw("tol_rel_obj", &LbfgsConfig::tol_rel_obj)
        .def_rw("tol_grad", &LbfgsConfig::tol_grad)
        .def_rw("tol_rel_grad", &LbfgsConfig::tol_rel_grad)
        .def_rw("tol_param", &LbfgsConfig::tol_param)
        .def_rw("init_radius", &LbfgsConfig::init_radius)
        .def_rw("seed", &LbfgsConfig::seed)
        .def_rw("save_trajectory", &LbfgsConfig::save_trajectory);

    nb::class_<LbfgsResult>(fit, "LbfgsResult")
        .def_prop_ro("u_opt",
                     [vec_to_f64_shaped](const LbfgsResult &r) {
                       return vec_to_f64_shaped(r.u_opt, {r.u_opt.size()});
                     })
        .def_ro("lp", &LbfgsResult::lp)
        .def_ro("grad_norm", &LbfgsResult::grad_norm)
        .def_prop_ro("grad_opt",
                     [vec_to_f64_shaped](const LbfgsResult &r) {
                       return vec_to_f64_shaped(r.grad_opt,
                                                {r.grad_opt.size()});
                     })
        .def_ro("n_iters", &LbfgsResult::n_iters)
        .def_ro("term_code", &LbfgsResult::term_code)
        .def_ro("n_grad_evals", &LbfgsResult::n_grad_evals)
        .def_ro("success", &LbfgsResult::success)
        .def_ro("message", &LbfgsResult::message)
        .def_prop_ro(
            "trajectory_u",
            [vec_to_f64_shaped_checked](const LbfgsResult &r) {
              const size_t t = r.trajectory_lp.size();
              if (t == 0u || r.trajectory_u.empty()) {
                return vec_to_f64_shaped_checked(
                    r.trajectory_u, {size_t{0}, size_t{0}},
                    "LbfgsResult.trajectory_u");
              }
              const size_t d = r.u_opt.size();
              return vec_to_f64_shaped_checked(r.trajectory_u, {t, d},
                                               "LbfgsResult.trajectory_u");
            })
        .def_prop_ro("trajectory_lp",
                     [vec_to_f64_shaped](const LbfgsResult &r) {
                       return vec_to_f64_shaped(r.trajectory_lp,
                                                {r.trajectory_lp.size()});
                     })
        .def_prop_ro(
            "trajectory_grad",
            [vec_to_f64_shaped_checked](const LbfgsResult &r) {
              const size_t t = r.trajectory_lp.size();
              if (t == 0u || r.trajectory_grad.empty()) {
                return vec_to_f64_shaped_checked(
                    r.trajectory_grad, {size_t{0}, size_t{0}},
                    "LbfgsResult.trajectory_grad");
              }
              const size_t d = r.u_opt.size();
              return vec_to_f64_shaped_checked(r.trajectory_grad, {t, d},
                                               "LbfgsResult.trajectory_grad");
            });

    nb::class_<PathfinderConfig>(fit, "PathfinderConfig")
        .def(nb::init<>())
        .def_rw("num_paths", &PathfinderConfig::num_paths)
        .def_rw("num_draws", &PathfinderConfig::num_draws)
        .def_rw("num_psis_draws", &PathfinderConfig::num_psis_draws)
        .def_rw("num_elbo_draws", &PathfinderConfig::num_elbo_draws)
        .def_rw("max_lbfgs_iters", &PathfinderConfig::max_lbfgs_iters)
        .def_rw("history_size", &PathfinderConfig::history_size)
        .def_rw("init_alpha", &PathfinderConfig::init_alpha)
        .def_rw("tol_obj", &PathfinderConfig::tol_obj)
        .def_rw("tol_rel_obj", &PathfinderConfig::tol_rel_obj)
        .def_rw("tol_grad", &PathfinderConfig::tol_grad)
        .def_rw("tol_rel_grad", &PathfinderConfig::tol_rel_grad)
        .def_rw("tol_param", &PathfinderConfig::tol_param)
        .def_rw("init_radius", &PathfinderConfig::init_radius)
        .def_rw("psis_resample", &PathfinderConfig::psis_resample)
        .def_rw("n_threads", &PathfinderConfig::n_threads)
        .def_rw("seed", &PathfinderConfig::seed);

    nb::class_<PathfinderCppResult>(fit, "PathfinderCppResult")
        .def_ro("dim", &PathfinderCppResult::dim)
        .def_ro("n_out_draws", &PathfinderCppResult::n_out_draws)
        .def_ro("elbo", &PathfinderCppResult::elbo)
        .def_ro("pareto_k", &PathfinderCppResult::pareto_k)
        .def_ro("num_paths_succeeded",
                &PathfinderCppResult::num_paths_succeeded)
        .def_ro("n_grad_evals", &PathfinderCppResult::n_grad_evals)
        .def_ro("n_lp_evals", &PathfinderCppResult::n_lp_evals)
        .def_prop_ro(
            "draws",
            [vec_to_f64_shaped_checked](const PathfinderCppResult &r) {
              const size_t n = static_cast<size_t>(std::max(0, r.n_out_draws));
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              return vec_to_f64_shaped_checked(r.draws, {n, d},
                                               "PathfinderCppResult.draws");
            })
        .def_prop_ro(
            "lp",
            [vec_to_f64_shaped](const PathfinderCppResult &r) {
              return vec_to_f64_shaped(r.lp, {r.lp.size()});
            })
        .def_prop_ro(
            "lp_approx",
            [vec_to_f64_shaped](const PathfinderCppResult &r) {
              return vec_to_f64_shaped(r.lp_approx, {r.lp_approx.size()});
            })
        .def_prop_ro(
            "path_elbos",
            [vec_to_f64_shaped](const PathfinderCppResult &r) {
              return vec_to_f64_shaped(r.path_elbos, {r.path_elbos.size()});
            })
        .def_prop_ro(
            "psis_weights",
            [vec_to_f64_shaped](const PathfinderCppResult &r) {
              return vec_to_f64_shaped(r.psis_weights,
                                       {r.psis_weights.size()});
            })
        .def_prop_ro(
            "inv_metric_diag",
            [vec_to_f64_shaped](const PathfinderCppResult &r) {
              return vec_to_f64_shaped(r.inv_metric_diag,
                                       {r.inv_metric_diag.size()});
            })
        .def_prop_ro(
            "inv_metric_dense",
            [vec_to_f64_shaped_checked](const PathfinderCppResult &r) {
              if (r.inv_metric_dense.empty()) {
                return vec_to_f64_shaped_checked(
                    r.inv_metric_dense, {size_t{0}, size_t{0}},
                    "PathfinderCppResult.inv_metric_dense");
              }
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              return vec_to_f64_shaped_checked(
                  r.inv_metric_dense, {d, d},
                  "PathfinderCppResult.inv_metric_dense");
            });

    nb::class_<LaplaceConfig>(fit, "LaplaceConfig")
        .def(nb::init<>())
        .def_rw("num_draws", &LaplaceConfig::num_draws)
        .def_rw("calculate_lp", &LaplaceConfig::calculate_lp)
        .def_rw("psis_resample", &LaplaceConfig::psis_resample)
        .def_rw("optimize", &LaplaceConfig::optimize)
        .def_rw("num_starts", &LaplaceConfig::num_starts)
        .def_rw("max_lbfgs_iters", &LaplaceConfig::max_lbfgs_iters)
        .def_rw("history_size", &LaplaceConfig::history_size)
        .def_rw("init_alpha", &LaplaceConfig::init_alpha)
        .def_rw("tol_obj", &LaplaceConfig::tol_obj)
        .def_rw("tol_rel_obj", &LaplaceConfig::tol_rel_obj)
        .def_rw("tol_grad", &LaplaceConfig::tol_grad)
        .def_rw("tol_rel_grad", &LaplaceConfig::tol_rel_grad)
        .def_rw("tol_param", &LaplaceConfig::tol_param)
        .def_rw("init_radius", &LaplaceConfig::init_radius)
        .def_rw("hessian_eps", &LaplaceConfig::hessian_eps)
        .def_rw("eigen_floor", &LaplaceConfig::eigen_floor)
        .def_rw("save_trajectory", &LaplaceConfig::save_trajectory)
        .def_rw("n_threads", &LaplaceConfig::n_threads)
        .def_rw("seed", &LaplaceConfig::seed);

    nb::class_<LaplaceCppResult>(fit, "LaplaceCppResult")
        .def_ro("dim", &LaplaceCppResult::dim)
        .def_ro("lp_mode", &LaplaceCppResult::lp_mode)
        .def_ro("log_det_cov", &LaplaceCppResult::log_det_cov)
        .def_ro("log_evidence", &LaplaceCppResult::log_evidence)
        .def_ro("log_evidence_is", &LaplaceCppResult::log_evidence_is)
        .def_ro("elbo", &LaplaceCppResult::elbo)
        .def_ro("pareto_k", &LaplaceCppResult::pareto_k)
        .def_ro("psis_resampled", &LaplaceCppResult::psis_resampled)
        .def_ro("hessian_regularized", &LaplaceCppResult::hessian_regularized)
        .def_ro("converged", &LaplaceCppResult::converged)
        .def_ro("lbfgs_iters", &LaplaceCppResult::lbfgs_iters)
        .def_ro("lbfgs_term_code", &LaplaceCppResult::lbfgs_term_code)
        .def_ro("num_starts_succeeded",
                &LaplaceCppResult::num_starts_succeeded)
        .def_ro("n_grad_evals", &LaplaceCppResult::n_grad_evals)
        .def_ro("n_lp_evals", &LaplaceCppResult::n_lp_evals)
        .def_prop_ro(
            "u_mode",
            [vec_to_f64_shaped](const LaplaceCppResult &r) {
              return vec_to_f64_shaped(r.u_mode, {r.u_mode.size()});
            })
        .def_prop_ro(
            "grad_mode",
            [vec_to_f64_shaped](const LaplaceCppResult &r) {
              return vec_to_f64_shaped(r.grad_mode, {r.grad_mode.size()});
            })
        .def_prop_ro(
            "hessian_u",
            [vec_to_f64_shaped_checked](const LaplaceCppResult &r) {
              if (r.hessian_u.empty()) {
                return vec_to_f64_shaped_checked(
                    r.hessian_u, {size_t{0}, size_t{0}},
                    "LaplaceCppResult.hessian_u");
              }
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              return vec_to_f64_shaped_checked(r.hessian_u, {d, d},
                                               "LaplaceCppResult.hessian_u");
            })
        .def_prop_ro(
            "hessian_eigenvalues",
            [vec_to_f64_shaped](const LaplaceCppResult &r) {
              return vec_to_f64_shaped(r.hessian_eigenvalues,
                                       {r.hessian_eigenvalues.size()});
            })
        .def_prop_ro(
            "cov_u",
            [vec_to_f64_shaped_checked](const LaplaceCppResult &r) {
              if (r.cov_u.empty()) {
                return vec_to_f64_shaped_checked(
                    r.cov_u, {size_t{0}, size_t{0}},
                    "LaplaceCppResult.cov_u");
              }
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              return vec_to_f64_shaped_checked(r.cov_u, {d, d},
                                               "LaplaceCppResult.cov_u");
            })
        .def_prop_ro(
            "chol_cov_u",
            [vec_to_f64_shaped_checked](const LaplaceCppResult &r) {
              if (r.chol_cov_u.empty()) {
                return vec_to_f64_shaped_checked(
                    r.chol_cov_u, {size_t{0}, size_t{0}},
                    "LaplaceCppResult.chol_cov_u");
              }
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              return vec_to_f64_shaped_checked(
                  r.chol_cov_u, {d, d}, "LaplaceCppResult.chol_cov_u");
            })
        .def_prop_ro(
            "inv_metric_diag",
            [vec_to_f64_shaped](const LaplaceCppResult &r) {
              return vec_to_f64_shaped(r.inv_metric_diag,
                                       {r.inv_metric_diag.size()});
            })
        .def_prop_ro(
            "draws",
            [vec_to_f64_shaped_checked](const LaplaceCppResult &r) {
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              if (r.draws.empty() || d == 0u) {
                return vec_to_f64_shaped_checked(
                    r.draws, {size_t{0}, d}, "LaplaceCppResult.draws");
              }
              const size_t n = r.draws.size() / d;
              return vec_to_f64_shaped_checked(r.draws, {n, d},
                                               "LaplaceCppResult.draws");
            })
        .def_prop_ro(
            "lp",
            [vec_to_f64_shaped](const LaplaceCppResult &r) {
              return vec_to_f64_shaped(r.lp, {r.lp.size()});
            })
        .def_prop_ro(
            "lp_approx",
            [vec_to_f64_shaped](const LaplaceCppResult &r) {
              return vec_to_f64_shaped(r.lp_approx, {r.lp_approx.size()});
            })
        .def_prop_ro(
            "psis_weights",
            [vec_to_f64_shaped](const LaplaceCppResult &r) {
              return vec_to_f64_shaped(r.psis_weights,
                                       {r.psis_weights.size()});
            })
        .def_prop_ro(
            "trajectory_u",
            [vec_to_f64_shaped_checked](const LaplaceCppResult &r) {
              const size_t t = r.trajectory_lp.size();
              if (t == 0u || r.trajectory_u.empty()) {
                return vec_to_f64_shaped_checked(
                    r.trajectory_u, {size_t{0}, size_t{0}},
                    "LaplaceCppResult.trajectory_u");
              }
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              return vec_to_f64_shaped_checked(
                  r.trajectory_u, {t, d}, "LaplaceCppResult.trajectory_u");
            })
        .def_prop_ro(
            "trajectory_lp",
            [vec_to_f64_shaped](const LaplaceCppResult &r) {
              return vec_to_f64_shaped(r.trajectory_lp,
                                       {r.trajectory_lp.size()});
            })
        .def_prop_ro(
            "trajectory_grad",
            [vec_to_f64_shaped_checked](const LaplaceCppResult &r) {
              const size_t t = r.trajectory_lp.size();
              if (t == 0u || r.trajectory_grad.empty()) {
                return vec_to_f64_shaped_checked(
                    r.trajectory_grad, {size_t{0}, size_t{0}},
                    "LaplaceCppResult.trajectory_grad");
              }
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              return vec_to_f64_shaped_checked(
                  r.trajectory_grad, {t, d},
                  "LaplaceCppResult.trajectory_grad");
            });

    nb::class_<NutsConfig>(fit, "NutsConfig")
        .def(nb::init<>())
        .def_rw("num_chains", &NutsConfig::num_chains)
        .def_rw("num_warmup", &NutsConfig::num_warmup)
        .def_rw("num_samples", &NutsConfig::num_samples)
        .def_rw("thin", &NutsConfig::thin)
        .def_rw("save_warmup", &NutsConfig::save_warmup)
        .def_rw("metric", &NutsConfig::metric)
        .def_rw("adapt_engaged", &NutsConfig::adapt_engaged)
        .def_rw("adapt_delta", &NutsConfig::adapt_delta)
        .def_rw("adapt_gamma", &NutsConfig::adapt_gamma)
        .def_rw("adapt_kappa", &NutsConfig::adapt_kappa)
        .def_rw("adapt_t0", &NutsConfig::adapt_t0)
        .def_rw("init_buffer", &NutsConfig::init_buffer)
        .def_rw("term_buffer", &NutsConfig::term_buffer)
        .def_rw("window", &NutsConfig::window)
        .def_rw("stepsize", &NutsConfig::stepsize)
        .def_rw("stepsize_jitter", &NutsConfig::stepsize_jitter)
        .def_rw("max_treedepth", &NutsConfig::max_treedepth)
        .def_rw("max_deltaH", &NutsConfig::max_deltaH)
        .def_rw("init_radius", &NutsConfig::init_radius)
        .def_rw("init_max_tries", &NutsConfig::init_max_tries)
        .def_rw("n_threads", &NutsConfig::n_threads)
        .def_rw("seed", &NutsConfig::seed)
        .def_rw("id_offset", &NutsConfig::id_offset)
        .def_rw("diag_jitter", &NutsConfig::diag_jitter);

    nb::class_<NutsCppResult>(fit, "NutsCppResult")
        .def_ro("dim", &NutsCppResult::dim)
        .def_ro("num_chains", &NutsCppResult::num_chains)
        .def_ro("num_warmup_saved", &NutsCppResult::num_warmup_saved)
        .def_ro("num_samples", &NutsCppResult::num_samples)
        .def_ro("total_draws_per_chain", &NutsCppResult::total_draws_per_chain)
        .def_ro("metric", &NutsCppResult::metric)
        .def_prop_ro(
            "draws",
            [vec_to_f64_shaped_checked](const NutsCppResult &r) {
              const size_t c = static_cast<size_t>(std::max(0, r.num_chains));
              const size_t n =
                  static_cast<size_t>(std::max(0, r.total_draws_per_chain));
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              return vec_to_f64_shaped_checked(r.draws, {c, n, d},
                                               "NutsCppResult.draws");
            })
        .def_prop_ro(
            "log_prob",
            [vec_to_f64_shaped_checked](const NutsCppResult &r) {
              const size_t c = static_cast<size_t>(std::max(0, r.num_chains));
              const size_t n =
                  static_cast<size_t>(std::max(0, r.total_draws_per_chain));
              return vec_to_f64_shaped_checked(r.log_prob, {c, n},
                                               "NutsCppResult.log_prob");
            })
        .def_prop_ro(
            "accept_stat",
            [vec_to_f64_shaped_checked](const NutsCppResult &r) {
              const size_t c = static_cast<size_t>(std::max(0, r.num_chains));
              const size_t n =
                  static_cast<size_t>(std::max(0, r.total_draws_per_chain));
              return vec_to_f64_shaped_checked(r.accept_stat, {c, n},
                                               "NutsCppResult.accept_stat");
            })
        .def_prop_ro(
            "stepsize_trace",
            [vec_to_f64_shaped_checked](const NutsCppResult &r) {
              const size_t c = static_cast<size_t>(std::max(0, r.num_chains));
              const size_t n =
                  static_cast<size_t>(std::max(0, r.total_draws_per_chain));
              return vec_to_f64_shaped_checked(r.stepsize_trace, {c, n},
                                               "NutsCppResult.stepsize_trace");
            })
        .def_prop_ro("treedepth",
                     [vec_to_i32_shaped](const NutsCppResult &r) {
                       const size_t c =
                           static_cast<size_t>(std::max(0, r.num_chains));
                       const size_t n = static_cast<size_t>(
                           std::max(0, r.total_draws_per_chain));
                       return vec_to_i32_shaped(r.treedepth, {c, n});
                     })
        .def_prop_ro("n_leapfrog",
                     [vec_to_i32_shaped](const NutsCppResult &r) {
                       const size_t c =
                           static_cast<size_t>(std::max(0, r.num_chains));
                       const size_t n = static_cast<size_t>(
                           std::max(0, r.total_draws_per_chain));
                       return vec_to_i32_shaped(r.n_leapfrog, {c, n});
                     })
        .def_prop_ro("divergent",
                     [vec_to_u8_shaped](const NutsCppResult &r) {
                       const size_t c =
                           static_cast<size_t>(std::max(0, r.num_chains));
                       const size_t n = static_cast<size_t>(
                           std::max(0, r.total_draws_per_chain));
                       return vec_to_u8_shaped(r.divergent, {c, n});
                     })
        .def_prop_ro(
            "energy",
            [vec_to_f64_shaped_checked](const NutsCppResult &r) {
              const size_t c = static_cast<size_t>(std::max(0, r.num_chains));
              const size_t n =
                  static_cast<size_t>(std::max(0, r.total_draws_per_chain));
              return vec_to_f64_shaped_checked(r.energy, {c, n},
                                               "NutsCppResult.energy");
            })
        .def_prop_ro(
            "adapted_stepsize",
            [vec_to_f64_shaped](const NutsCppResult &r) {
              return vec_to_f64_shaped(r.adapted_stepsize,
                                       {r.adapted_stepsize.size()});
            })
        .def_prop_ro(
            "inv_metric",
            [vec_to_f64_shaped_checked](const NutsCppResult &r) {
              if (r.inv_metric.empty()) {
                return vec_to_f64_shaped_checked(
                    r.inv_metric, {size_t{0}}, "NutsCppResult.inv_metric");
              }
              const size_t c = static_cast<size_t>(std::max(0, r.num_chains));
              const size_t d = static_cast<size_t>(std::max(0, r.dim));
              if (r.metric == MetricKind::DiagE) {
                return vec_to_f64_shaped_checked(
                    r.inv_metric, {c, d}, "NutsCppResult.inv_metric");
              }
              return vec_to_f64_shaped_checked(
                  r.inv_metric, {c, d, d}, "NutsCppResult.inv_metric");
            })
        .def_prop_ro("ebfmi",
                     [vec_to_f64_shaped](const NutsCppResult &r) {
                       return vec_to_f64_shaped(r.ebfmi, {r.ebfmi.size()});
                     })
        .def_prop_ro("n_divergent",
                     [vec_to_i64_shaped](const NutsCppResult &r) {
                       return vec_to_i64_shaped(r.n_divergent,
                                                {r.n_divergent.size()});
                     })
        .def_prop_ro("n_max_treedepth",
                     [vec_to_i64_shaped](const NutsCppResult &r) {
                       return vec_to_i64_shaped(r.n_max_treedepth,
                                                {r.n_max_treedepth.size()});
                     })
        .def_prop_ro("rhat",
                     [vec_to_f64_shaped](const NutsCppResult &r) {
                       return vec_to_f64_shaped(r.rhat, {r.rhat.size()});
                     })
        .def_prop_ro("ess_bulk",
                     [vec_to_f64_shaped](const NutsCppResult &r) {
                       return vec_to_f64_shaped(r.ess_bulk,
                                                {r.ess_bulk.size()});
                     })
        .def_prop_ro("ess_tail",
                     [vec_to_f64_shaped](const NutsCppResult &r) {
                       return vec_to_f64_shaped(r.ess_tail,
                                                {r.ess_tail.size()});
                     });

    nb::enum_<CppFitSlotKind>(fit, "CppFitSlotKind")
        .value("SubnetParam", CppFitSlotKind::SubnetParam)
        .value("Codim3Arc", CppFitSlotKind::Codim3Arc)
        .value("CouplingParam", CppFitSlotKind::CouplingParam)
        .value("ProjScale", CppFitSlotKind::ProjScale)
        .value("ProjCv", CppFitSlotKind::ProjCv)
        .value("ProjLengths", CppFitSlotKind::ProjLengths)
        .value("NeuralOdeWeights", CppFitSlotKind::NeuralOdeWeights)
        .value("StimScale", CppFitSlotKind::StimScale)
        .value("ProjWeightsDirect", CppFitSlotKind::ProjWeightsDirect)
        .value("ProjWeightsAdditive", CppFitSlotKind::ProjWeightsAdditive)
        .value("ProjWeightsMultiplicative",
               CppFitSlotKind::ProjWeightsMultiplicative)
        .value("InitialState", CppFitSlotKind::InitialState)
        .value("MonGain", CppFitSlotKind::MonGain)
        .value("MonHrf", CppFitSlotKind::MonHrf)
        .value("MonBwVec", CppFitSlotKind::MonBwVec)
        .value("MonBwField", CppFitSlotKind::MonBwField)
        .value("HorseshoeAux", CppFitSlotKind::HorseshoeAux);

    nb::class_<CppFitSlotSpec>(fit, "CppFitSlotSpec")
        .def(nb::init<>())
        .def_rw("kind", &CppFitSlotSpec::kind)
        .def_rw("index", &CppFitSlotSpec::index)
        .def_rw("sub_idx", &CppFitSlotSpec::sub_idx)
        .def_rw("node_idx", &CppFitSlotSpec::node_idx)
        .def_prop_rw(
            "proj_indices",
            [](const CppFitSlotSpec &s) { return s.proj_indices; },
            [](CppFitSlotSpec &s, nb::handle v) {
              s.proj_indices = to_int_vec(v);
            })
        .def_prop_rw(
            "shape", [](const CppFitSlotSpec &s) { return s.shape; },
            [](CppFitSlotSpec &s, nb::handle v) { s.shape = to_int_vec(v); })
        .def_rw("z_start", &CppFitSlotSpec::z_start)
        .def_rw("z_stop", &CppFitSlotSpec::z_stop)
        .def_rw("is_simplex", &CppFitSlotSpec::is_simplex)
        .def_prop_rw(
            "bijectors", [](const CppFitSlotSpec &s) { return s.bijectors; },
            [](CppFitSlotSpec &s, nb::handle v) {
              s.bijectors = to_obj_vec<BijectorSpec>(v);
            })
        .def_prop_rw(
            "frozen_mask",
            [vec_to_u8_shaped](const CppFitSlotSpec &s) {
              return vec_to_u8_shaped(s.frozen_mask, {s.frozen_mask.size()});
            },
            [](CppFitSlotSpec &s, nb::handle v) {
              s.frozen_mask = to_u8_vec(v);
            })
        .def_prop_rw(
            "frozen_theta",
            [vec_to_f64_shaped](const CppFitSlotSpec &s) {
              return vec_to_f64_shaped(s.frozen_theta, {s.frozen_theta.size()});
            },
            [](CppFitSlotSpec &s, nb::handle v) {
              s.frozen_theta = to_double_vec(v);
            })
        .def_prop_rw(
            "base_values",
            [vec_to_f64_shaped](const CppFitSlotSpec &s) {
              return vec_to_f64_shaped(s.base_values, {s.base_values.size()});
            },
            [](CppFitSlotSpec &s, nb::handle v) {
              s.base_values = to_double_vec(v);
            });

    nb::enum_<CppFitPriorKind>(fit, "CppFitPriorKind")
        .value("Gaussian", CppFitPriorKind::Gaussian)
        .value("Laplace", CppFitPriorKind::Laplace)
        .value("GraphLaplacianDense", CppFitPriorKind::GraphLaplacianDense)
        .value("GraphLaplacianCsr", CppFitPriorKind::GraphLaplacianCsr)
        .value("HorseshoeCollapsed", CppFitPriorKind::HorseshoeCollapsed)
        .value("HorseshoeJoint", CppFitPriorKind::HorseshoeJoint)
        .value("InferenceMarginal", CppFitPriorKind::InferenceMarginal);

    nb::class_<CppFitPriorSpec>(fit, "CppFitPriorSpec")
        .def(nb::init<>())
        .def_rw("kind", &CppFitPriorSpec::kind)
        .def_rw("theta_start", &CppFitPriorSpec::theta_start)
        .def_rw("theta_len", &CppFitPriorSpec::theta_len)
        .def_rw("aux_theta_start", &CppFitPriorSpec::aux_theta_start)
        .def_rw("aux_theta_len", &CppFitPriorSpec::aux_theta_len)
        .def_rw("weight", &CppFitPriorSpec::weight)
        .def_prop_rw(
            "vec_a",
            [vec_to_f64_shaped](const CppFitPriorSpec &p) {
              return vec_to_f64_shaped(p.vec_a, {p.vec_a.size()});
            },
            [](CppFitPriorSpec &p, nb::handle v) { p.vec_a = to_double_vec(v); })
        .def_prop_rw(
            "vec_b",
            [vec_to_f64_shaped](const CppFitPriorSpec &p) {
              return vec_to_f64_shaped(p.vec_b, {p.vec_b.size()});
            },
            [](CppFitPriorSpec &p, nb::handle v) { p.vec_b = to_double_vec(v); })
        .def_prop_rw(
            "csr_indptr",
            [vec_to_i32_shaped](const CppFitPriorSpec &p) {
              return vec_to_i32_shaped(p.csr_indptr, {p.csr_indptr.size()});
            },
            [](CppFitPriorSpec &p, nb::handle v) {
              p.csr_indptr = to_i32_vec(v);
            })
        .def_prop_rw(
            "csr_indices",
            [vec_to_i32_shaped](const CppFitPriorSpec &p) {
              return vec_to_i32_shaped(p.csr_indices, {p.csr_indices.size()});
            },
            [](CppFitPriorSpec &p, nb::handle v) {
              p.csr_indices = to_i32_vec(v);
            })
        .def_rw("scalar_a", &CppFitPriorSpec::scalar_a)
        .def_rw("scalar_b", &CppFitPriorSpec::scalar_b)
        .def_rw("scalar_c", &CppFitPriorSpec::scalar_c)
        .def_rw("scalar_d", &CppFitPriorSpec::scalar_d)
        .def_rw("infer_spec", &CppFitPriorSpec::infer_spec);

    nb::class_<CppFitPosteriorConfig>(fit, "CppFitPosteriorConfig")
        .def(nb::init<>())
        .def_rw("base_config", &CppFitPosteriorConfig::base_config)
        .def_prop_rw(
            "seed_nets",
            [](const CppFitPosteriorConfig &c) { return c.seed_nets; },
            [](CppFitPosteriorConfig &c, nb::handle v) {
              c.seed_nets =
                  to_obj_vec<std::shared_ptr<const CompiledNetwork>>(v);
            })
        .def_prop_rw(
            "seed_plans",
            [](const CppFitPosteriorConfig &c) { return c.seed_plans; },
            [](CppFitPosteriorConfig &c, nb::handle v) {
              c.seed_plans = to_obj_vec<std::shared_ptr<const MonitorPlan>>(v);
            })
        .def(
            "add_bw_default",
            [req_f64_expected](CppFitPosteriorConfig &c, int mon_idx,
                               nb::handle params_h) {
              auto v = req_f64_expected(params_h, 10u, "bw_default params");
              std::array<double, 10> arr{};
              std::copy(v.begin(), v.end(), arr.begin());
              c.bw_defaults.emplace_back(mon_idx, arr);
            },
            nb::arg("monitor_idx"), nb::arg("params"))
        .def(
            "add_codim3_base_arc",
            [req_f64_expected](CppFitPosteriorConfig &c, int subnet_idx,
                               nb::handle arc_h) {
              auto v = req_f64_expected(arc_h, 6u, "codim3_base_arc");
              std::array<double, 6> arr{};
              std::copy(v.begin(), v.end(), arr.begin());
              c.codim3_base_arcs.emplace_back(subnet_idx, arr);
            },
            nb::arg("subnet_idx"), nb::arg("arc"))
        .def_prop_rw(
            "targets",
            [](const CppFitPosteriorConfig &c) { return c.targets; },
            [extract_fit_targets](CppFitPosteriorConfig &c, nb::handle v) {
              c.targets = extract_fit_targets(v);
            })
        .def_prop_rw(
            "slots", [](const CppFitPosteriorConfig &c) { return c.slots; },
            [](CppFitPosteriorConfig &c, nb::handle v) {
              c.slots = to_obj_vec<CppFitSlotSpec>(v);
            })
        .def_prop_rw(
            "priors", [](const CppFitPosteriorConfig &c) { return c.priors; },
            [](CppFitPosteriorConfig &c, nb::handle v) {
              c.priors = to_obj_vec<CppFitPriorSpec>(v);
            })
        .def_rw("theta_dim", &CppFitPosteriorConfig::theta_dim)
        .def_rw("loss_scale", &CppFitPosteriorConfig::loss_scale)
        .def_rw("include_bijector_log_jac",
                &CppFitPosteriorConfig::include_bijector_log_jac)
        .def_rw("pool_memory_budget_bytes",
                &CppFitPosteriorConfig::pool_memory_budget_bytes)
        .def_rw("outer_parallel_workers",
                &CppFitPosteriorConfig::outer_parallel_workers);

    nb::class_<CppFitPosterior>(fit, "CppFitPosterior")
        .def(nb::init<CppFitPosteriorConfig>(), nb::arg("config"))
        .def_prop_ro("dim", &CppFitPosterior::dim)
        .def_prop_ro("theta_dim", &CppFitPosterior::theta_dim)
        .def_prop_ro("loss_scale", &CppFitPosterior::loss_scale)
        .def_prop_ro("total_workspace_reallocs",
                     &CppFitPosterior::total_workspace_reallocs)
        .def(
            "u_to_theta",
            [vec_to_f64_shaped, req_f64_expected](const CppFitPosterior &p,
                                                  nb::handle u_h) {
              auto u = req_f64_expected(
                  u_h, static_cast<size_t>(p.dim()), "u_to_theta u");
              std::vector<double> theta(static_cast<size_t>(p.theta_dim()));
              p.u_to_theta(u.data(), theta.data());
              return vec_to_f64_shaped(theta, {theta.size()});
            },
            nb::arg("u"))
        .def(
            "theta_to_u",
            [vec_to_f64_shaped, req_f64_expected](const CppFitPosterior &p,
                                                  nb::handle theta_h) {
              auto th = req_f64_expected(
                  theta_h, static_cast<size_t>(p.theta_dim()), "theta_to_u");
              std::vector<double> u(static_cast<size_t>(p.dim()));
              p.theta_to_u(th.data(), u.data());
              return vec_to_f64_shaped(u, {u.size()});
            },
            nb::arg("theta"))
        .def(
            "u_batch_to_theta",
            [vec_to_f64_shaped_checked](const CppFitPosterior &p,
                                        nb::handle u_batch_h) {
              std::vector<size_t> sh;
              auto u_batch = to_double_vec(u_batch_h, &sh);
              const size_t ad = static_cast<size_t>(p.dim());
              if (sh.size() != 2u || sh[1] != ad) {
                throw std::invalid_argument(
                    "u_batch_to_theta: expected 2D array (N, active_dim)");
              }
              std::vector<double> out =
                  p.u_batch_to_theta(u_batch.data(), sh[0]);
              return vec_to_f64_shaped_checked(
                  out, {sh[0], static_cast<size_t>(p.theta_dim())},
                  "u_batch_to_theta");
            },
            nb::arg("u_batch"))
        .def(
            "eval_log_prob",
            [req_f64_expected](const CppFitPosterior &p, nb::handle u_h) {
              auto u = req_f64_expected(
                  u_h, static_cast<size_t>(p.dim()), "eval_log_prob u");
              double lp = 0.0;
              bool ok = false;
              {
                nb::gil_scoped_release nogil;
                ok = p.eval_log_prob(u.data(), lp);
              }
              return nb::make_tuple(ok, lp);
            },
            nb::arg("u"))
        .def(
            "eval_log_prob_and_grad",
            [vec_to_f64_shaped, req_f64_expected](const CppFitPosterior &p,
                                                  nb::handle u_h) {
              const size_t d = static_cast<size_t>(p.dim());
              auto u = req_f64_expected(
                  u_h, d, "eval_log_prob_and_grad u");
              double lp = 0.0;
              std::vector<double> grad(d, 0.0);
              bool ok = false;
              {
                nb::gil_scoped_release nogil;
                ok = p.eval_log_prob_and_grad(u.data(), lp, grad.data());
              }
              return nb::make_tuple(ok, lp, vec_to_f64_shaped(grad, {d}));
            },
            nb::arg("u"));

    nb::class_<CppShootingPosteriorConfig>(fit, "CppShootingPosteriorConfig")
        .def(nb::init<>())
        .def_rw("base_config", &CppShootingPosteriorConfig::base_config)
        .def_prop_rw(
            "window_nets",
            [](const CppShootingPosteriorConfig &c) { return c.window_nets; },
            [](CppShootingPosteriorConfig &c, nb::handle v) {
              c.window_nets =
                  to_obj_vec<std::shared_ptr<const CompiledNetwork>>(v);
            })
        .def_prop_rw(
            "window_plans",
            [](const CppShootingPosteriorConfig &c) { return c.window_plans; },
            [](CppShootingPosteriorConfig &c, nb::handle v) {
              c.window_plans =
                  to_obj_vec<std::shared_ptr<const MonitorPlan>>(v);
            })
        .def(
            "set_window_targets",
            [extract_fit_targets](CppShootingPosteriorConfig &c, int w_idx,
                                  nb::handle v) {
              if (w_idx < 0 ||
                  static_cast<size_t>(w_idx) >= c.window_targets.size()) {
                throw std::out_of_range("window_targets window index");
              }
              c.window_targets[static_cast<size_t>(w_idx)] =
                  extract_fit_targets(v);
            },
            nb::arg("window_idx"), nb::arg("targets"))
        .def(
            "resize_window_targets",
            [](CppShootingPosteriorConfig &c, int n_win) {
              if (n_win < 0) throw std::invalid_argument("n_win < 0");
              c.window_targets.resize(static_cast<size_t>(n_win));
            },
            nb::arg("n_windows"))
        .def(
            "add_bw_default",
            [req_f64_expected](CppShootingPosteriorConfig &c, int mon_idx,
                               nb::handle params_h) {
              auto v = req_f64_expected(params_h, 10u, "bw_default params");
              std::array<double, 10> arr{};
              std::copy(v.begin(), v.end(), arr.begin());
              c.bw_defaults.emplace_back(mon_idx, arr);
            },
            nb::arg("monitor_idx"), nb::arg("params"))
        .def(
            "add_codim3_base_arc",
            [req_f64_expected](CppShootingPosteriorConfig &c, int subnet_idx,
                               nb::handle arc_h) {
              auto v = req_f64_expected(arc_h, 6u, "codim3_base_arc");
              std::array<double, 6> arr{};
              std::copy(v.begin(), v.end(), arr.begin());
              c.codim3_base_arcs.emplace_back(subnet_idx, arr);
            },
            nb::arg("subnet_idx"), nb::arg("arc"))
        .def_prop_rw(
            "param_slots",
            [](const CppShootingPosteriorConfig &c) { return c.param_slots; },
            [](CppShootingPosteriorConfig &c, nb::handle v) {
              c.param_slots = to_obj_vec<CppFitSlotSpec>(v);
            })
        .def_prop_rw(
            "priors",
            [](const CppShootingPosteriorConfig &c) { return c.priors; },
            [](CppShootingPosteriorConfig &c, nb::handle v) {
              c.priors = to_obj_vec<CppFitPriorSpec>(v);
            })
        .def_rw("param_theta_dim", &CppShootingPosteriorConfig::param_theta_dim)
        .def_rw("n_windows", &CppShootingPosteriorConfig::n_windows)
        .def_rw("state_flat_dim", &CppShootingPosteriorConfig::state_flat_dim)
        .def_prop_rw(
            "subnet_state_sizes",
            [](const CppShootingPosteriorConfig &c) {
              return c.subnet_state_sizes;
            },
            [](CppShootingPosteriorConfig &c, nb::handle v) {
              c.subnet_state_sizes = to_int_vec(v);
            })
        .def_rw("continuity_weight",
                &CppShootingPosteriorConfig::continuity_weight)
        .def_rw("anchor_x0_weight",
                &CppShootingPosteriorConfig::anchor_x0_weight)
        .def_prop_rw(
            "x0_anchor",
            [](const CppShootingPosteriorConfig &c) { return c.x0_anchor; },
            [](CppShootingPosteriorConfig &c, nb::handle v) {
              c.x0_anchor = to_double_vec(v);
            })
        .def_rw("freeze_x0", &CppShootingPosteriorConfig::freeze_x0)
        .def_prop_rw(
            "frozen_x0_win0",
            [](const CppShootingPosteriorConfig &c) { return c.frozen_x0_win0; },
            [](CppShootingPosteriorConfig &c, nb::handle v) {
              c.frozen_x0_win0 = to_double_vec(v);
            })
        .def_rw("loss_scale", &CppShootingPosteriorConfig::loss_scale)
        .def_rw("include_bijector_log_jac",
                &CppShootingPosteriorConfig::include_bijector_log_jac)
        .def_rw("pool_memory_budget_bytes",
                &CppShootingPosteriorConfig::pool_memory_budget_bytes)
        .def_rw("outer_parallel_workers",
                &CppShootingPosteriorConfig::outer_parallel_workers)
        .def_rw("max_workers", &CppShootingPosteriorConfig::max_workers);

    nb::class_<CppShootingPosterior>(fit, "CppShootingPosterior")
        .def(nb::init<CppShootingPosteriorConfig>(), nb::arg("config"))
        .def_prop_ro("dim", &CppShootingPosterior::dim)
        .def_prop_ro("theta_dim", &CppShootingPosterior::theta_dim)
        .def_prop_ro("param_active_dim", &CppShootingPosterior::param_active_dim)
        .def_prop_ro("loss_scale", &CppShootingPosterior::loss_scale)
        .def_prop_ro("total_workspace_reallocs",
                     &CppShootingPosterior::total_workspace_reallocs)
        .def(
            "u_to_theta",
            [vec_to_f64_shaped, req_f64_expected](
                const CppShootingPosterior &p, nb::handle u_h) {
              auto u = req_f64_expected(
                  u_h, static_cast<size_t>(p.dim()), "u_to_theta u");
              std::vector<double> theta(static_cast<size_t>(p.theta_dim()));
              p.u_to_theta(u.data(), theta.data());
              return vec_to_f64_shaped(theta, {theta.size()});
            },
            nb::arg("u"))
        .def(
            "theta_to_u",
            [vec_to_f64_shaped, req_f64_expected](
                const CppShootingPosterior &p, nb::handle theta_h) {
              auto th = req_f64_expected(
                  theta_h, static_cast<size_t>(p.theta_dim()), "theta_to_u");
              std::vector<double> u(static_cast<size_t>(p.dim()));
              p.theta_to_u(th.data(), u.data());
              return vec_to_f64_shaped(u, {u.size()});
            },
            nb::arg("theta"))
        .def(
            "u_batch_to_theta",
            [vec_to_f64_shaped_checked](const CppShootingPosterior &p,
                                        nb::handle u_batch_h) {
              std::vector<size_t> sh;
              auto u_batch = to_double_vec(u_batch_h, &sh);
              const size_t ad = static_cast<size_t>(p.dim());
              if (sh.size() != 2u || sh[1] != ad) {
                throw std::invalid_argument(
                    "u_batch_to_theta: expected 2D array (N, active_dim)");
              }
              std::vector<double> out =
                  p.u_batch_to_theta(u_batch.data(), sh[0]);
              return vec_to_f64_shaped_checked(
                  out, {sh[0], static_cast<size_t>(p.theta_dim())},
                  "u_batch_to_theta");
            },
            nb::arg("u_batch"))
        .def(
            "eval_log_prob",
            [req_f64_expected](const CppShootingPosterior &p, nb::handle u_h) {
              auto u = req_f64_expected(
                  u_h, static_cast<size_t>(p.dim()), "eval_log_prob u");
              double lp = 0.0;
              bool ok = false;
              {
                nb::gil_scoped_release nogil;
                ok = p.eval_log_prob(u.data(), lp);
              }
              return nb::make_tuple(ok, lp);
            },
            nb::arg("u"))
        .def(
            "eval_log_prob_and_grad",
            [vec_to_f64_shaped, req_f64_expected](
                const CppShootingPosterior &p, nb::handle u_h) {
              const size_t d = static_cast<size_t>(p.dim());
              auto u = req_f64_expected(
                  u_h, d, "eval_log_prob_and_grad u");
              double lp = 0.0;
              std::vector<double> grad(d, 0.0);
              bool ok = false;
              {
                nb::gil_scoped_release nogil;
                ok = p.eval_log_prob_and_grad(u.data(), lp, grad.data());
              }
              return nb::make_tuple(ok, lp, vec_to_f64_shaped(grad, {d}));
            },
            nb::arg("u"));

    auto parse_u_inits = [](nb::handle h, int D, int max_rows,
                            const char *ctx) -> std::pair<std::vector<double>, int> {
      if (h.is_none()) return {{}, 0};
      if (D <= 0 || max_rows <= 0) {
        throw std::invalid_argument(
            std::string(ctx) + ": expected positive D and max_rows");
      }
      std::vector<size_t> sh;
      std::vector<double> v = to_double_vec(h, &sh);
      const size_t sd = static_cast<size_t>(D);
      if (sh.empty()) {
        if (sd == 1u && v.size() == 1u) return {std::move(v), 1};
        throw std::invalid_argument(std::string(ctx) +
                                    ": expected shape (D,) or (1|N, D)");
      }
      if (sh.size() == 1u) {
        if (v.size() != sd || sh[0] != sd) {
          throw std::invalid_argument(std::string(ctx) +
                                      ": expected length equal to active_dim");
        }
        return {std::move(v), 1};
      }
      if (sh.size() == 2u && sh[1] == sd &&
          (sh[0] == 1u || sh[0] == static_cast<size_t>(max_rows)) &&
          v.size() == sh[0] * sh[1]) {
        return {std::move(v), static_cast<int>(sh[0])};
      }
      throw std::invalid_argument(
          std::string(ctx) + ": expected shape (D,) or (1|N, D)");
    };

    auto parse_inv_metric_init = [](nb::handle h, int D, int num_chains,
                                    MetricKind metric,
                                    const char *ctx) -> std::vector<double> {
      if (h.is_none()) return {};
      if (D <= 0 || num_chains <= 0) {
        throw std::invalid_argument(
            std::string(ctx) + ": expected positive dim and num_chains");
      }
      std::vector<size_t> sh;
      std::vector<double> v = to_double_vec(h, &sh);
      for (double x : v) {
        if (!std::isfinite(x)) {
          throw std::invalid_argument(
              std::string(ctx) + ": inv_metric_init must be finite");
        }
      }
      const size_t sd = static_cast<size_t>(D);
      const size_t sc = static_cast<size_t>(num_chains);
      if (metric == MetricKind::UnitE) {
        if (v.empty()) return {};
        throw std::invalid_argument(
            std::string(ctx) + ": inv_metric_init must be None for UnitE metric");
      }
      if (metric == MetricKind::DiagE) {
        const bool ok_1d = (sh.size() == 1u && sh[0] == sd && v.size() == sd);
        const bool ok_2d = (sh.size() == 2u && sh[1] == sd &&
                            (sh[0] == 1u || sh[0] == sc) &&
                            v.size() == sh[0] * sd);
        if (!ok_1d && !ok_2d) {
          throw std::invalid_argument(
              std::string(ctx) +
              ": DiagE inv_metric_init expected shape (D,) or (1|C, D)");
        }
        return v;
      }
      const bool ok_1d = (sh.size() == 1u && sh[0] == sd && v.size() == sd);
      const bool ok_2d_vec = (sh.size() == 2u && sh[0] == 1u && sh[1] == sd &&
                              v.size() == sd);
      const bool ok_2d_mat =
          (sh.size() == 2u && sh[0] == sd && sh[1] == sd && v.size() == sd * sd);
      const bool ok_3d_mat =
          (sh.size() == 3u && (sh[0] == 1u || sh[0] == sc) &&
           sh[1] == sd && sh[2] == sd && v.size() == sh[0] * sd * sd);
      if (!ok_1d && !ok_2d_vec && !ok_2d_mat && !ok_3d_mat) {
        throw std::invalid_argument(
            std::string(ctx) +
            ": DenseE inv_metric_init expected (D,), (D, D), or (1|C, D, D)");
      }
      return v;
    };

    auto run_interruptible_cpp = [](const auto &post, int outer_w,
                                    auto &&fn) {
#ifdef __EMSCRIPTEN__
      auto view = post.make_execution_view(1, nullptr);
      nb::gil_scoped_release nogil;
      return fn(view, nullptr);
#else
      std::atomic<bool> done{false};
      std::atomic<bool> cancel{false};
      auto view = post.make_execution_view(outer_w, &cancel);
      using R = std::decay_t<decltype(fn(view, &cancel))>;
      R res{};
      std::exception_ptr worker_exc = nullptr;
      std::thread coord([&]() {
        try {
          res = fn(view, &cancel);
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
      return res;
#endif
    };

    struct PyCallbackPosterior final : public tvb::fit::bayes::PosteriorModel {
      int dim_ = 0;
      nb::object lp_fn_;
      nb::callable lpg_fn_;
      mutable std::optional<nb::python_error> saved_py_err_;

      PyCallbackPosterior(int d, nb::object lp_fn, nb::callable lpg_fn)
          : dim_(d), lp_fn_(std::move(lp_fn)), lpg_fn_(std::move(lpg_fn)) {
        if (dim_ <= 0) {
          throw std::invalid_argument("PyCallbackPosterior: dim must be > 0");
        }
        if (!PyCallable_Check(lpg_fn_.ptr())) {
          throw std::invalid_argument(
              "PyCallbackPosterior: log_prob_and_grad_fn must be callable");
        }
        if (!lp_fn_.is_none() && !PyCallable_Check(lp_fn_.ptr())) {
          throw std::invalid_argument(
              "PyCallbackPosterior: log_prob_fn must be callable or None");
        }
      }

      int dim() const override { return dim_; }

      [[noreturn]] void capture_and_cancel() const {
        saved_py_err_.emplace();
        throw tvb::fit::bayes::CancelledError(
            "PyCallbackPosterior: Python exception or interrupt");
      }

      void rethrow_if_py_error() const {
        if (saved_py_err_) {
          nb::python_error err = std::move(*saved_py_err_);
          saved_py_err_.reset();
          throw err;
        }
      }

      bool eval_log_prob(const double *u, double &lp_out) const override {
        if (PyErr_CheckSignals() != 0) {
          capture_and_cancel();
        }
        try {
          auto u_arr = make_owned_array<double>({static_cast<size_t>(dim_)});
          std::memcpy(u_arr.data(), u,
                      static_cast<size_t>(dim_) * sizeof(double));
          nb::object out =
              lp_fn_.is_none()
                  ? lpg_fn_(nb::cast(u_arr, nb::rv_policy::move))
                  : nb::borrow<nb::callable>(lp_fn_)(
                        nb::cast(u_arr, nb::rv_policy::move));
          double val = 0.0;
          if (nb::isinstance<nb::tuple>(out) || nb::isinstance<nb::list>(out)) {
            nb::sequence seq = nb::borrow<nb::sequence>(out);
            if (nb::len(seq) < 1u) {
              throw std::invalid_argument(
                  "log_prob callback returned empty sequence");
            }
            val = nb::cast<double>(seq[0]);
          } else {
            val = nb::cast<double>(out);
          }
          if (!std::isfinite(val)) {
            lp_out = -std::numeric_limits<double>::infinity();
            return false;
          }
          lp_out = val;
          return true;
        } catch (nb::python_error &e) {
          saved_py_err_.emplace(std::move(e));
          throw tvb::fit::bayes::CancelledError(
              "PyCallbackPosterior: Python error in log_prob");
        }
      }

      bool eval_log_prob_and_grad(const double *u, double &lp_out,
                                  double *grad_out) const override {
        if (PyErr_CheckSignals() != 0) {
          capture_and_cancel();
        }
        try {
          auto u_arr = make_owned_array<double>({static_cast<size_t>(dim_)});
          std::memcpy(u_arr.data(), u,
                      static_cast<size_t>(dim_) * sizeof(double));
          nb::object out = lpg_fn_(nb::cast(u_arr, nb::rv_policy::move));
          if (!nb::isinstance<nb::tuple>(out) &&
              !nb::isinstance<nb::list>(out)) {
            throw std::invalid_argument(
                "log_prob_and_grad callback must return (log_prob, grad)");
          }
          nb::sequence seq = nb::borrow<nb::sequence>(out);
          if (nb::len(seq) != 2u) {
            throw std::invalid_argument(
                "log_prob_and_grad callback must return (log_prob, grad)");
          }
          const double lp = nb::cast<double>(seq[0]);
          auto g = to_double_vec(seq[1]);
          if (g.size() != static_cast<size_t>(dim_)) {
            throw std::invalid_argument(
                "log_prob_and_grad callback grad length mismatch");
          }
          if (!std::isfinite(lp)) {
            lp_out = -std::numeric_limits<double>::infinity();
            return false;
          }
          for (double gi : g) {
            if (!std::isfinite(gi)) {
              lp_out = -std::numeric_limits<double>::infinity();
              return false;
            }
          }
          lp_out = lp;
          std::copy(g.begin(), g.end(), grad_out);
          return true;
        } catch (nb::python_error &e) {
          saved_py_err_.emplace(std::move(e));
          throw tvb::fit::bayes::CancelledError(
              "PyCallbackPosterior: Python error in log_prob_and_grad");
        }
      }
    };

    auto register_cpp_posterior_runners = [&](auto tag) {
      using PostT = std::decay_t<decltype(*tag)>;
      fit.def(
          "run_adamw_cpp",
          [req_f64_expected, run_interruptible_cpp](
              const PostT &post, const CppAdamWRunConfig &cfg,
              nb::handle z0_h) {
            auto z0 = req_f64_expected(
                z0_h, static_cast<size_t>(post.dim()), "run_adamw_cpp z0");
            return run_interruptible_cpp(
                post, 1,
                [&](const auto &view, const std::atomic<bool> *cf) {
                  return tvb::fit::optim::run_adamw_on_model(
                      view, cfg, z0.data(), z0.size(), cf);
                });
          },
          nb::arg("posterior"), nb::arg("config") = CppAdamWRunConfig{},
          nb::arg("z0"));
      fit.def(
          "run_lbfgs_cpp",
          [req_f64_expected, run_interruptible_cpp](
              const PostT &post, const LbfgsConfig &cfg, nb::handle u_init_h) {
            std::vector<double> u0;
            if (!u_init_h.is_none()) {
              u0 = req_f64_expected(
                  u_init_h, static_cast<size_t>(post.dim()), "run_lbfgs_cpp u0");
            }
            return run_interruptible_cpp(
                post, 1,
                [&](const auto &view, const std::atomic<bool> *cf) {
                  return tvb::fit::bayes::run_lbfgs(
                      view, cfg, u0.empty() ? nullptr : u0.data(), cf);
                });
          },
          nb::arg("posterior"), nb::arg("config") = LbfgsConfig{},
          nb::arg("u_init") = nb::none());
      fit.def(
          "run_pathfinder_cpp",
          [parse_u_inits, run_interruptible_cpp](const PostT &post,
                                                 const PathfinderConfig &cfg,
                                                 nb::handle u_inits_h) {
            if (cfg.n_threads < 0) {
              throw std::invalid_argument(
                  "run_pathfinder: n_threads must be >= 0");
            }
            const auto u0_pair = parse_u_inits(
                u_inits_h, post.dim(), cfg.num_paths,
                "run_pathfinder_cpp u_inits");
            const std::vector<double> &u0 = u0_pair.first;
            const int u0_rows = u0_pair.second;
#ifndef __EMSCRIPTEN__
            const int hw = std::max<int>(
                1, static_cast<int>(std::thread::hardware_concurrency()));
#else
            const int hw = 1;
#endif
            const int req_w = (cfg.n_threads > 0)
                                  ? std::min(cfg.n_threads, cfg.num_paths)
                                  : std::min(hw, cfg.num_paths);
            const int budget_cap = static_cast<int>(std::min<size_t>(
                static_cast<size_t>(std::numeric_limits<int>::max()),
                post.max_budget_outer_workers()));
            const int eff_w = std::max(1, std::min(req_w, budget_cap));
            return run_interruptible_cpp(
                post, eff_w,
                [&](const auto &view, const std::atomic<bool> *cf) {
                  PathfinderConfig cfg_eff = cfg;
                  cfg_eff.n_threads = eff_w;
                  return tvb::fit::bayes::run_pathfinder(
                      view, cfg_eff, u0.empty() ? nullptr : u0.data(), u0_rows,
                      cf);
                });
          },
          nb::arg("posterior"), nb::arg("config") = PathfinderConfig{},
          nb::arg("u_inits") = nb::none());
      fit.def(
          "run_laplace_cpp",
          [parse_u_inits, run_interruptible_cpp](const PostT &post,
                                                 const LaplaceConfig &cfg,
                                                 nb::handle u_inits_h) {
            if (cfg.n_threads < 0) {
              throw std::invalid_argument("run_laplace: n_threads must be >= 0");
            }
            const int max_rows = cfg.optimize ? std::max(1, cfg.num_starts) : 1;
            const auto u0_pair = parse_u_inits(
                u_inits_h, post.dim(), max_rows, "run_laplace_cpp u_inits");
            const std::vector<double> &u0 = u0_pair.first;
            const int u0_rows = u0_pair.second;
#ifndef __EMSCRIPTEN__
            const int hw = std::max<int>(
                1, static_cast<int>(std::thread::hardware_concurrency()));
#else
            const int hw = 1;
#endif
            const int draw_tasks =
                (cfg.num_draws > 0 && cfg.calculate_lp) ? cfg.num_draws : 1;
            const int start_tasks =
                cfg.optimize ? std::max(1, cfg.num_starts) : 1;
            const int max_tasks =
                std::max({start_tasks, std::max(1, post.dim()), draw_tasks});
            const int req_w = (cfg.n_threads > 0)
                                  ? std::min(cfg.n_threads, max_tasks)
                                  : std::min(hw, max_tasks);
            const int budget_cap = static_cast<int>(std::min<size_t>(
                static_cast<size_t>(std::numeric_limits<int>::max()),
                post.max_budget_outer_workers()));
            const int eff_w = std::max(1, std::min(req_w, budget_cap));
            return run_interruptible_cpp(
                post, eff_w,
                [&](const auto &view, const std::atomic<bool> *cf) {
                  LaplaceConfig cfg_eff = cfg;
                  cfg_eff.n_threads = eff_w;
                  return tvb::fit::bayes::run_laplace(
                      view, cfg_eff, u0.empty() ? nullptr : u0.data(), u0_rows,
                      cf);
                });
          },
          nb::arg("posterior"), nb::arg("config") = LaplaceConfig{},
          nb::arg("u_inits") = nb::none());
      fit.def(
          "run_nuts_cpp",
          [parse_u_inits, parse_inv_metric_init, run_interruptible_cpp](
              const PostT &post, const NutsConfig &cfg, nb::handle u_inits_h,
              nb::handle inv_metric_h) {
            if (cfg.n_threads < 0) {
              throw std::invalid_argument("run_nuts: n_threads must be >= 0");
            }
            const auto u0_pair = parse_u_inits(
                u_inits_h, post.dim(), cfg.num_chains, "run_nuts_cpp u_inits");
            const std::vector<double> &u0 = u0_pair.first;
            const int u0_rows = u0_pair.second;
            auto inv_m = parse_inv_metric_init(
                inv_metric_h, post.dim(), cfg.num_chains, cfg.metric,
                "run_nuts_cpp");
#ifndef __EMSCRIPTEN__
            const int hw = std::max<int>(
                1, static_cast<int>(std::thread::hardware_concurrency()));
#else
            const int hw = 1;
#endif
            const int req_w = (cfg.n_threads > 0)
                                  ? std::min(cfg.n_threads, cfg.num_chains)
                                  : std::min(hw, cfg.num_chains);
            const int budget_cap = static_cast<int>(std::min<size_t>(
                static_cast<size_t>(std::numeric_limits<int>::max()),
                post.max_budget_outer_workers()));
            const int eff_w = std::max(1, std::min(req_w, budget_cap));
            return run_interruptible_cpp(
                post, eff_w,
                [&](const auto &view, const std::atomic<bool> *cf) {
                  NutsConfig cfg_eff = cfg;
                  cfg_eff.n_threads = eff_w;
                  return tvb::fit::bayes::run_nuts(
                      view, cfg_eff, u0.empty() ? nullptr : u0.data(), u0_rows,
                      inv_m.empty() ? nullptr : inv_m.data(), inv_m.size(), cf);
                });
          },
          nb::arg("posterior"), nb::arg("config") = NutsConfig{},
          nb::arg("u_inits") = nb::none(),
          nb::arg("inv_metric_init") = nb::none());
    };
    register_cpp_posterior_runners(static_cast<const CppFitPosterior *>(nullptr));
    register_cpp_posterior_runners(
        static_cast<const CppShootingPosterior *>(nullptr));

    fit.def(
        "run_lbfgs_py",
        [req_f64_expected](int dim, nb::callable lpg_fn, nb::object lp_fn,
                           const LbfgsConfig &cfg, nb::handle u_init_h) {
          PyCallbackPosterior post(dim, std::move(lp_fn), std::move(lpg_fn));
          std::vector<double> u0;
          if (!u_init_h.is_none()) {
            u0 = req_f64_expected(
                u_init_h, static_cast<size_t>(dim), "run_lbfgs_py u_init");
          }
          try {
            return tvb::fit::bayes::run_lbfgs(
                post, cfg, u0.empty() ? nullptr : u0.data(), nullptr);
          } catch (const tvb::fit::bayes::CancelledError &) {
            post.rethrow_if_py_error();
            if (PyErr_Occurred() != nullptr) throw nb::python_error();
            throw;
          }
        },
        nb::arg("dim"), nb::arg("log_prob_and_grad_fn"),
        nb::arg("log_prob_fn") = nb::none(),
        nb::arg("config") = LbfgsConfig{}, nb::arg("u_init") = nb::none());

    fit.def(
        "run_pathfinder_py",
        [parse_u_inits](int dim, nb::callable lpg_fn, nb::object lp_fn,
                        const PathfinderConfig &cfg, nb::handle u_inits_h) {
          PyCallbackPosterior post(dim, std::move(lp_fn), std::move(lpg_fn));
          const auto u0_pair = parse_u_inits(
              u_inits_h, dim, cfg.num_paths, "run_pathfinder_py u_inits");
          const std::vector<double> &u0 = u0_pair.first;
          const int u0_rows = u0_pair.second;
          PathfinderConfig sync_cfg = cfg;
          sync_cfg.n_threads = 1;
          try {
            return tvb::fit::bayes::run_pathfinder(
                post, sync_cfg, u0.empty() ? nullptr : u0.data(), u0_rows,
                nullptr);
          } catch (const tvb::fit::bayes::CancelledError &) {
            post.rethrow_if_py_error();
            if (PyErr_Occurred() != nullptr) throw nb::python_error();
            throw;
          }
        },
        nb::arg("dim"), nb::arg("log_prob_and_grad_fn"),
        nb::arg("log_prob_fn") = nb::none(),
        nb::arg("config") = PathfinderConfig{}, nb::arg("u_inits") = nb::none());

    fit.def(
        "run_laplace_py",
        [parse_u_inits](int dim, nb::callable lpg_fn, nb::object lp_fn,
                        const LaplaceConfig &cfg, nb::handle u_inits_h) {
          if (cfg.n_threads < 0) {
            throw std::invalid_argument("run_laplace: n_threads must be >= 0");
          }
          PyCallbackPosterior post(dim, std::move(lp_fn), std::move(lpg_fn));
          const int max_rows = cfg.optimize ? std::max(1, cfg.num_starts) : 1;
          const auto u0_pair = parse_u_inits(
              u_inits_h, dim, max_rows, "run_laplace_py u_inits");
          const std::vector<double> &u0 = u0_pair.first;
          const int u0_rows = u0_pair.second;
          LaplaceConfig sync_cfg = cfg;
          sync_cfg.n_threads = 1;
          try {
            return tvb::fit::bayes::run_laplace(
                post, sync_cfg, u0.empty() ? nullptr : u0.data(), u0_rows,
                nullptr);
          } catch (const tvb::fit::bayes::CancelledError &) {
            post.rethrow_if_py_error();
            if (PyErr_Occurred() != nullptr) throw nb::python_error();
            throw;
          }
        },
        nb::arg("dim"), nb::arg("log_prob_and_grad_fn"),
        nb::arg("log_prob_fn") = nb::none(),
        nb::arg("config") = LaplaceConfig{}, nb::arg("u_inits") = nb::none());

    fit.def(
        "run_nuts_py",
        [parse_u_inits, parse_inv_metric_init](
            int dim, nb::callable lpg_fn, nb::object lp_fn,
            const NutsConfig &cfg, nb::handle u_inits_h,
            nb::handle inv_metric_h) {
          PyCallbackPosterior post(dim, std::move(lp_fn), std::move(lpg_fn));
          const auto u0_pair = parse_u_inits(
              u_inits_h, dim, cfg.num_chains, "run_nuts_py u_inits");
          const std::vector<double> &u0 = u0_pair.first;
          const int u0_rows = u0_pair.second;
          auto inv_m = parse_inv_metric_init(
              inv_metric_h, dim, cfg.num_chains, cfg.metric, "run_nuts_py");
          NutsConfig sync_cfg = cfg;
          sync_cfg.n_threads = 1;
          try {
            return tvb::fit::bayes::run_nuts(
                post, sync_cfg, u0.empty() ? nullptr : u0.data(), u0_rows,
                inv_m.empty() ? nullptr : inv_m.data(), inv_m.size(), nullptr);
          } catch (const tvb::fit::bayes::CancelledError &) {
            post.rethrow_if_py_error();
            if (PyErr_Occurred() != nullptr) throw nb::python_error();
            throw;
          }
        },
        nb::arg("dim"), nb::arg("log_prob_and_grad_fn"),
        nb::arg("log_prob_fn") = nb::none(), nb::arg("config") = NutsConfig{},
        nb::arg("u_inits") = nb::none(),
        nb::arg("inv_metric_init") = nb::none());
  }


}

}  // namespace tvb::ir
