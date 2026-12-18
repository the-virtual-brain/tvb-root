// Nanobind bindings for the TVB C++ `_cpp` extension module
// and its typed C++ IR submodule (`_cpp.ir`, Layers 0-3).

#include "nb_binding_common.hpp"

#include "../tvb_abi.hpp"
#include "tvb/core/errors.hpp"
#include "../tvb_balloon_windkessel.hpp"
#include "../tvb_isa_probe.hpp"
#include "tvb_isa_dispatch.hpp"
#include "nb_bifurcation.hpp"

namespace nb = nanobind;

namespace tvb {

namespace {

// ---- Balloon-Windkessel nominal parameters (tvb_balloon_windkessel.hpp) ----

using BwParameters = balloon_windkessel::Parameters;
constexpr std::pair<const char *, double BwParameters::*> bw_parameter_fields[] = {
    {"signal_decay_s", &BwParameters::signal_decay_s},
    {"flow_feedback_s2", &BwParameters::flow_feedback_s2},
    {"transit_time_s", &BwParameters::transit_time_s},
    {"grubb_exponent", &BwParameters::grubb_exponent},
    {"resting_extraction", &BwParameters::resting_extraction},
    {"intravascular_ratio", &BwParameters::intravascular_ratio},
    {"frequency_offset_hz", &BwParameters::frequency_offset_hz},
    {"relaxation_rate_per_s", &BwParameters::relaxation_rate_per_s},
    {"echo_time_s", &BwParameters::echo_time_s},
    {"resting_blood_volume", &BwParameters::resting_blood_volume},
};

nb::dict balloon_windkessel_nominal_params() {
  nb::dict d;
  for (const auto &[name, member] : bw_parameter_fields)
    d[name] = balloon_windkessel::kNominalParameters.*member;
  return d;
}

// Model metadata for the dfuns compiled into this module at build time:
// class name -> {mid, n_parm, n_cvar, n_svar, parm_names, signature}, i.e.
// the same shape dfungen's meta dict has. Read straight from the generated
// table, so Python and the kernels cannot disagree about ids or parameter
// order. Empty when the extension was built without the generated TU.
nb::dict generic_model_table() {
  nb::dict out;
#ifdef TVB_HAVE_BUILTIN_GEN
  const int n = tvb_builtin_count();
  for (int i = 0; i < n; i++) {
    const tvb_gen_entry *e = tvb_builtin_entry(i);
    if (e == nullptr || e->name == nullptr) continue;
    nb::list parm;
    for (int k = 0; k < e->n_parm; k++)
      parm.append(nb::str(e->parm_names[k] ? e->parm_names[k] : ""));
    nb::dict rec;
    rec["mid"] = e->mid;
    rec["n_parm"] = e->n_parm;
    rec["n_cvar"] = e->n_cvar;
    rec["n_svar"] = e->n_svar;
    rec["parm_names"] = parm;
    rec["signature"] = nb::str(e->signature ? e->signature : "");
    out[nb::str(e->name)] = rec;
  }
#endif
  return out;
}

}  // namespace

}  // namespace tvb

NB_MODULE(_cpp, m) {
  m.doc() = "TVB C++ simulator core (typed IR + runtime SIMD kernels)";
  auto err_cls = nb::exception<tvb::Error>(m, "TvbError", PyExc_RuntimeError);
  // Register subclasses after TvbError: nanobind prepends translators LIFO,
  // so more-specific subclasses are matched before TvbError.
  nb::exception<tvb::CancelledError>(m, "CancelledError", err_cls);
  nb::exception<tvb::InvalidGraphError>(m, "InvalidGraphError", err_cls);
  nb::exception<tvb::DivergenceError>(m, "DivergenceError", err_cls);
  m.def("active_isa", &tvb::active_isa_name);
  m.def("cpp_executor_supported", &tvb::cpp_executor_supported);
  m.def("isa_dot_probe",
        [](nb::ndarray<nb::numpy, const float, nb::c_contig> a,
           nb::ndarray<nb::numpy, const float, nb::c_contig> b) {
          if (a.ndim() != 1 || b.ndim() != 1)
            throw std::invalid_argument(
                "isa_dot_probe expects 1D float32 arrays");
          if (a.shape(0) != b.shape(0))
            throw std::invalid_argument("isa_dot_probe: array length mismatch");
          if (a.shape(0) > (size_t)std::numeric_limits<int>::max())
            throw std::invalid_argument("isa_dot_probe: array too large");
          return tvb::isa_dot_probe_dispatch(a.data(), b.data(),
                                             static_cast<int>(a.shape(0)));
        },
        nb::arg("a"), nb::arg("b"));
  m.def("generic_model_table", &tvb::generic_model_table);
  m.def("balloon_windkessel_nominal_params",
        &tvb::balloon_windkessel_nominal_params);

  auto ir = m.def_submodule("ir", "Typed C++ IR (Layers 0-3) for TVB C++ v2");
  tvb::ir::bind_models(ir);
  tvb::ir::bind_sim(ir);
  m.attr("ExecutionContext") = ir.attr("ExecutionContext");
  tvb::ir::bind_sweep(ir);
  tvb::ir::bind_features(m, ir);
  tvb::ir::bind_adjoint(ir);
  tvb::ir::bind_fit_optim(m, ir);
  tvb::ir::bind_fit_bayes(m, ir);
  tvb::ir::bind_bifurcation_module(m);
  tvb::cde::bind_ml_submodule(m);
  tvb::cde::bind_cde_submodule(m);
  tvb::cde::bind_infer_submodule(m);
  tvb::gdist::bind_gdist_module(m);
}
