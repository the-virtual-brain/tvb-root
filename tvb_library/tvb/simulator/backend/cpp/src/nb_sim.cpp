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

// Nanobind bindings for TVB C++ IR Layers 1-3 simulation execution
// (ExecutionContext, Diagnostics, Subnet/Network/Monitor specs, CompiledNetwork,
// MonitorPlan, IrRunner, MosaicBuilder, ParamBindingTable, NetworkSession).

#include "nb_binding_common.hpp"

#include "../tvb_rng.hpp"
#include "tvb/core/execution_context.hpp"
#include "tvb/sim/mosaic_builder.hpp"
#include "tvb/sim/network_session.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_enums.hpp"
#include "tvb_ir_specs.hpp"
#include "tvb_monitor_engines.hpp"
#include "tvb_monitor_plan.hpp"
#include "tvb_runner.hpp"

namespace tvb::ir {

namespace {

struct PyDiagnosticCallback {
  std::shared_ptr<nanobind::object> fn;

  explicit PyDiagnosticCallback(nanobind::object cb)
      : fn(new nanobind::object(std::move(cb)), [](nanobind::object *p) {
          if (p == nullptr) return;
          if (Py_IsInitialized()) {
            nanobind::gil_scoped_acquire gil;
            delete p;
          } else {
            p->release().ptr();
            delete p;
          }
        }) {}

  void operator()(const tvb::DiagnosticEvent &ev) const {
    if (!fn || fn->is_none()) return;
    nanobind::gil_scoped_acquire gil;
    (*fn)(ev);
  }
};

}  // namespace

namespace nb = nanobind;

void bind_sim(nanobind::module_ &m_ir) {
  using namespace nb_detail;
  using ::tvb::make_owned_array;
  using ::tvb::make_owned_ndarray;
  auto &m = m_ir;

  nb::enum_<tvb::DiagnosticLevel>(m, "DiagnosticLevel")
      .value("Info", tvb::DiagnosticLevel::Info)
      .value("Warning", tvb::DiagnosticLevel::Warning)
      .value("Error", tvb::DiagnosticLevel::Error);

  nb::class_<tvb::DiagnosticEvent>(m, "DiagnosticEvent")
      .def(nb::init<>())
      .def_rw("level", &tvb::DiagnosticEvent::level)
      .def_rw("code", &tvb::DiagnosticEvent::code)
      .def_rw("message", &tvb::DiagnosticEvent::message);

  nb::class_<tvb::ExecutionContext>(m, "ExecutionContext")
      .def(nb::init<>())
      .def(
          "__init__",
          [](tvb::ExecutionContext *self, int n_threads,
             size_t scratch_budget_bytes, std::string preferred_gpu_device,
             nb::handle diagnostic_callback) {
            tvb::ExecutionContext tmp;
            tmp.n_threads = n_threads;
            tmp.scratch_budget_bytes = scratch_budget_bytes;
            tmp.preferred_gpu_device = std::move(preferred_gpu_device);
            if (!diagnostic_callback.is_none()) {
              if (!nb::isinstance<nb::callable>(diagnostic_callback)) {
                throw std::invalid_argument(
                    "ExecutionContext.diagnostic_callback must be callable or None");
              }
              tmp.diagnostic_callback = PyDiagnosticCallback(
                  nb::borrow<nb::object>(diagnostic_callback));
            }
            new (self) tvb::ExecutionContext(std::move(tmp));
          },
          nb::arg("n_threads") = 0,
          nb::arg("scratch_budget_bytes") = size_t{64ull * 1024ull * 1024ull},
          nb::arg("preferred_gpu_device") = "",
          nb::arg("diagnostic_callback") = nb::none())
      .def_rw("n_threads", &tvb::ExecutionContext::n_threads)
      .def_rw("scratch_budget_bytes",
              &tvb::ExecutionContext::scratch_budget_bytes)
      .def_rw("preferred_gpu_device",
              &tvb::ExecutionContext::preferred_gpu_device)
      .def_prop_rw(
          "diagnostic_callback",
          [](const tvb::ExecutionContext &self) -> nb::object {
            if (!self.diagnostic_callback) return nb::none();
            if (const auto *py_cb =
                    self.diagnostic_callback
                        .template target<PyDiagnosticCallback>()) {
              return (py_cb->fn && *py_cb->fn) ? *py_cb->fn : nb::none();
            }
            return nb::none();
          },
          [](tvb::ExecutionContext &self, nb::handle cb) {
            if (cb.is_none()) {
              self.diagnostic_callback = nullptr;
              return;
            }
            if (!nb::isinstance<nb::callable>(cb)) {
              throw std::invalid_argument(
                  "ExecutionContext.diagnostic_callback must be callable or None");
            }
            self.diagnostic_callback =
                PyDiagnosticCallback(nb::borrow<nb::object>(cb));
          });

  nb::class_<SubnetSpec>(m, "SubnetSpec")
      .def(
          "__init__",
          [](SubnetSpec *self, std::string name, std::string model_name,
             int model_id, int n_nodes, int n_modes, double dt,
             IntegratorKind integrator, nb::object params, nb::object sv_lo,
             nb::object sv_hi, nb::object clamp_idx, nb::object clamp_val,
             nb::object voi_specs, nb::object stimuli, nb::object node_indices,
             nb::object local_coupling, nb::object surface_map,
             nb::object derived_data, nb::object noise,
             nb::object state_variable_mask, int min_horizon,
             nb::object custom_kernel, nb::object neural_ode,
             AccumMode accum_mode) {
            SubnetSpec tmp;
            tmp.name = std::move(name);
            tmp.model_name = std::move(model_name);
            tmp.model_id = model_id;
            tmp.n_nodes = n_nodes;
            tmp.n_modes = n_modes;
            tmp.dt = dt;
            tmp.integrator = integrator;
            tmp.accum_mode = accum_mode;
            tmp.params = to_float_vec(params);
            tmp.derived_data = to_float_vec(derived_data);
            tmp.sv_lo = to_float_vec(sv_lo);
            tmp.sv_hi = to_float_vec(sv_hi);
            tmp.clamp_idx = to_int_vec(clamp_idx);
            tmp.clamp_val = to_float_vec(clamp_val);
            tmp.voi_specs = to_obj_vec<VoiTerm>(voi_specs);
            tmp.stimuli = to_obj_vec<StimSpec>(stimuli);
            tmp.node_indices = to_i32_vec(node_indices);
            if (!local_coupling.is_none()) {
              tmp.local_coupling = nb::cast<LocalCouplingSpec>(local_coupling);
            }
            if (!surface_map.is_none()) {
              tmp.surface_map = nb::cast<SurfaceRegionMapSpec>(surface_map);
            }
            if (!noise.is_none()) {
              tmp.noise = nb::cast<NoiseSpec>(noise);
            }
            tmp.state_variable_mask = to_u8_vec(state_variable_mask);
            tmp.min_horizon = min_horizon;
            if (!custom_kernel.is_none()) {
              CustomDfunHandle h = nb::cast<CustomDfunHandle>(custom_kernel);
              if (!h.valid()) {
                throw std::invalid_argument(
                    "SubnetSpec: invalid CustomDfunHandle");
              }
              tmp.custom_kernel = std::move(h.desc);
            }
            if (!neural_ode.is_none()) {
              tmp.neural_ode = nb::cast<NeuralOdeSpec>(neural_ode);
            }
            new (self) SubnetSpec(std::move(tmp));
          },
          nb::arg("name") = "", nb::arg("model_name") = "",
          nb::arg("model_id") = -1, nb::arg("n_nodes") = 0,
          nb::arg("n_modes") = 1, nb::arg("dt") = 0.1,
          nb::arg("integrator") = IntegratorKind::Heun,
          nb::arg("params") = nb::none(), nb::arg("sv_lo") = nb::none(),
          nb::arg("sv_hi") = nb::none(), nb::arg("clamp_idx") = nb::none(),
          nb::arg("clamp_val") = nb::none(), nb::arg("voi_specs") = nb::none(),
          nb::arg("stimuli") = nb::none(), nb::arg("node_indices") = nb::none(),
          nb::arg("local_coupling") = nb::none(),
          nb::arg("surface_map") = nb::none(),
          nb::arg("derived_data") = nb::none(), nb::arg("noise") = nb::none(),
          nb::arg("state_variable_mask") = nb::none(),
          nb::arg("min_horizon") = 0, nb::arg("custom_kernel") = nb::none(),
          nb::arg("neural_ode") = nb::none(),
          nb::arg("accum_mode") = AccumMode::StandardF32)
      .def_rw("name", &SubnetSpec::name)
      .def_rw("model_name", &SubnetSpec::model_name)
      .def_rw("model_id", &SubnetSpec::model_id)
      .def_rw("n_nodes", &SubnetSpec::n_nodes)
      .def_rw("n_modes", &SubnetSpec::n_modes)
      .def_rw("dt", &SubnetSpec::dt)
      .def_rw("integrator", &SubnetSpec::integrator)
      .def_rw("accum_mode", &SubnetSpec::accum_mode)
      .def_prop_rw(
          "params", [](const SubnetSpec &s) { return s.params; },
          [](SubnetSpec &s, nb::handle v) { s.params = to_float_vec(v); })
      .def_prop_rw(
          "derived_data", [](const SubnetSpec &s) { return s.derived_data; },
          [](SubnetSpec &s, nb::handle v) { s.derived_data = to_float_vec(v); })
      .def_prop_rw(
          "sv_lo", [](const SubnetSpec &s) { return s.sv_lo; },
          [](SubnetSpec &s, nb::handle v) { s.sv_lo = to_float_vec(v); })
      .def_prop_rw(
          "sv_hi", [](const SubnetSpec &s) { return s.sv_hi; },
          [](SubnetSpec &s, nb::handle v) { s.sv_hi = to_float_vec(v); })
      .def_prop_rw(
          "clamp_idx", [](const SubnetSpec &s) { return s.clamp_idx; },
          [](SubnetSpec &s, nb::handle v) { s.clamp_idx = to_int_vec(v); })
      .def_prop_rw(
          "clamp_val", [](const SubnetSpec &s) { return s.clamp_val; },
          [](SubnetSpec &s, nb::handle v) { s.clamp_val = to_float_vec(v); })
      .def_prop_rw(
          "voi_specs", [](const SubnetSpec &s) { return s.voi_specs; },
          [](SubnetSpec &s, nb::handle v) {
            s.voi_specs = to_obj_vec<VoiTerm>(v);
          })
      .def_prop_rw(
          "stimuli", [](const SubnetSpec &s) { return s.stimuli; },
          [](SubnetSpec &s, nb::handle v) {
            s.stimuli = to_obj_vec<StimSpec>(v);
          })
      .def_prop_rw(
          "node_indices", [](const SubnetSpec &s) { return s.node_indices; },
          [](SubnetSpec &s, nb::handle v) { s.node_indices = to_i32_vec(v); })
      .def_rw("local_coupling", &SubnetSpec::local_coupling)
      .def_rw("surface_map", &SubnetSpec::surface_map)
      .def_rw("noise", &SubnetSpec::noise)
      .def_prop_rw(
          "state_variable_mask",
          [](const SubnetSpec &s) { return s.state_variable_mask; },
          [](SubnetSpec &s, nb::handle v) {
            s.state_variable_mask = to_u8_vec(v);
          })
      .def_rw("min_horizon", &SubnetSpec::min_horizon)
      .def_prop_rw(
          "custom_kernel",
          [](const SubnetSpec &s) -> std::optional<CustomDfunHandle> {
            if (!s.custom_kernel) return std::nullopt;
            return CustomDfunHandle(s.custom_kernel);
          },
          [](SubnetSpec &s, nb::handle v) {
            if (v.is_none()) {
              s.custom_kernel.reset();
              return;
            }
            CustomDfunHandle h = nb::cast<CustomDfunHandle>(v);
            if (!h.valid()) {
              throw std::invalid_argument(
                  "SubnetSpec.custom_kernel: invalid CustomDfunHandle");
            }
            s.custom_kernel = std::move(h.desc);
          })
      .def_prop_rw(
          "neural_ode",
          [](const SubnetSpec &s) -> std::optional<NeuralOdeSpec> {
            return s.neural_ode;
          },
          [](SubnetSpec &s, nb::handle v) {
            if (v.is_none()) {
              s.neural_ode.reset();
              return;
            }
            s.neural_ode = nb::cast<NeuralOdeSpec>(v);
          });

  nb::class_<ProjectionSpec>(m, "ProjectionSpec")
      .def(
          "__init__",
          [](ProjectionSpec *self, std::string name, int src_subnet,
             int tgt_subnet, nb::object weights, nb::object indices,
             nb::object indptr, nb::object idelays, nb::object channels,
             CouplingKind coupling_kind, nb::object coupling_params,
             float scale, nb::object mode_map, SpaceKind src_history_space,
             SpaceKind tgt_state_space, SpaceKind csr_row_space,
             SpaceKind csr_col_space, SpaceKind broadcast_space,
             nb::object lengths, float cv, float cv_min,
             DelayInterp delay_interp) {
            ProjectionSpec tmp;
            tmp.name = std::move(name);
            tmp.src_subnet = src_subnet;
            tmp.tgt_subnet = tgt_subnet;
            tmp.weights = to_float_vec(weights);
            tmp.indices = to_i32_vec(indices);
            tmp.indptr = to_i32_vec(indptr);
            tmp.idelays = to_i32_vec(idelays);
            tmp.lengths = to_float_vec(lengths);
            tmp.cv = cv;
            tmp.cv_min = cv_min;
            tmp.delay_interp = delay_interp;
            tmp.channels = to_obj_vec<ChannelSpec>(channels);
            tmp.coupling_kind = coupling_kind;
            tmp.coupling_params = to_float_vec(coupling_params);
            tmp.scale = scale;
            tmp.mode_map = to_float_vec(mode_map);
            tmp.src_history_space = src_history_space;
            tmp.tgt_state_space = tgt_state_space;
            tmp.csr_row_space = csr_row_space;
            tmp.csr_col_space = csr_col_space;
            tmp.broadcast_space = broadcast_space;
            new (self) ProjectionSpec(std::move(tmp));
          },
          nb::arg("name") = "", nb::arg("src_subnet") = 0,
          nb::arg("tgt_subnet") = 0, nb::arg("weights") = nb::none(),
          nb::arg("indices") = nb::none(), nb::arg("indptr") = nb::none(),
          nb::arg("idelays") = nb::none(), nb::arg("channels") = nb::none(),
          nb::arg("coupling_kind") = CouplingKind::Linear,
          nb::arg("coupling_params") = nb::none(), nb::arg("scale") = 1.0f,
          nb::arg("mode_map") = nb::none(),
          nb::arg("src_history_space") = SpaceKind::Node,
          nb::arg("tgt_state_space") = SpaceKind::Node,
          nb::arg("csr_row_space") = SpaceKind::Node,
          nb::arg("csr_col_space") = SpaceKind::Node,
          nb::arg("broadcast_space") = SpaceKind::Node,
          nb::arg("lengths") = nb::none(), nb::arg("cv") = 0.0f,
          nb::arg("cv_min") = 0.0f,
          nb::arg("delay_interp") = DelayInterp::Nearest)
      .def_rw("name", &ProjectionSpec::name)
      .def_rw("src_subnet", &ProjectionSpec::src_subnet)
      .def_rw("tgt_subnet", &ProjectionSpec::tgt_subnet)
      .def_prop_rw(
          "weights", [](const ProjectionSpec &p) { return p.weights; },
          [](ProjectionSpec &p, nb::handle v) { p.weights = to_float_vec(v); })
      .def_prop_rw(
          "indices", [](const ProjectionSpec &p) { return p.indices; },
          [](ProjectionSpec &p, nb::handle v) { p.indices = to_i32_vec(v); })
      .def_prop_rw(
          "indptr", [](const ProjectionSpec &p) { return p.indptr; },
          [](ProjectionSpec &p, nb::handle v) { p.indptr = to_i32_vec(v); })
      .def_prop_rw(
          "idelays", [](const ProjectionSpec &p) { return p.idelays; },
          [](ProjectionSpec &p, nb::handle v) { p.idelays = to_i32_vec(v); })
      .def_prop_rw(
          "lengths", [](const ProjectionSpec &p) { return p.lengths; },
          [](ProjectionSpec &p, nb::handle v) { p.lengths = to_float_vec(v); })
      .def_rw("cv", &ProjectionSpec::cv)
      .def_rw("cv_min", &ProjectionSpec::cv_min)
      .def_rw("delay_interp", &ProjectionSpec::delay_interp)
      .def_prop_rw(
          "channels", [](const ProjectionSpec &p) { return p.channels; },
          [](ProjectionSpec &p, nb::handle v) {
            p.channels = to_obj_vec<ChannelSpec>(v);
          })
      .def_rw("coupling_kind", &ProjectionSpec::coupling_kind)
      .def_prop_rw(
          "coupling_params",
          [](const ProjectionSpec &p) { return p.coupling_params; },
          [](ProjectionSpec &p, nb::handle v) {
            p.coupling_params = to_float_vec(v);
          })
      .def_rw("scale", &ProjectionSpec::scale)
      .def_prop_rw(
          "mode_map", [](const ProjectionSpec &p) { return p.mode_map; },
          [](ProjectionSpec &p, nb::handle v) {
            p.mode_map = to_float_vec(v);
          })
      .def_rw("src_history_space", &ProjectionSpec::src_history_space)
      .def_rw("tgt_state_space", &ProjectionSpec::tgt_state_space)
      .def_rw("csr_row_space", &ProjectionSpec::csr_row_space)
      .def_rw("csr_col_space", &ProjectionSpec::csr_col_space)
      .def_rw("broadcast_space", &ProjectionSpec::broadcast_space);

  nb::class_<NetworkSpec>(m, "NetworkSpec")
      .def(
          "__init__",
          [](NetworkSpec *self, nb::object subnets, nb::object projections,
             CouplingStageMode coupling_schedule, ScientificProfile profile) {
            NetworkSpec tmp;
            tmp.subnets = to_obj_vec<SubnetSpec>(subnets);
            tmp.projections = to_obj_vec<ProjectionSpec>(projections);
            tmp.coupling_schedule = coupling_schedule;
            tmp.profile = profile;
            new (self) NetworkSpec(std::move(tmp));
          },
          nb::arg("subnets") = nb::none(), nb::arg("projections") = nb::none(),
          nb::arg("coupling_schedule") = CouplingStageMode::OncePerStep,
          nb::arg("profile") = ScientificProfile::MosaicLegacy)
      .def_prop_rw(
          "subnets", [](const NetworkSpec &n) { return n.subnets; },
          [](NetworkSpec &n, nb::handle v) {
            n.subnets = to_obj_vec<SubnetSpec>(v);
          })
      .def_prop_rw(
          "projections", [](const NetworkSpec &n) { return n.projections; },
          [](NetworkSpec &n, nb::handle v) {
            n.projections = to_obj_vec<ProjectionSpec>(v);
          })
      .def_rw("coupling_schedule", &NetworkSpec::coupling_schedule)
      .def_rw("profile", &NetworkSpec::profile);

  nb::class_<MonitorSpec>(m, "MonitorSpec")
      .def(
          "__init__",
          [](MonitorSpec *self, MonitorKind kind, MonitorScope scope,
             int subnet_idx, double period, nb::object voi_indices,
             SampleMode sample_mode, ModeReduction mode_reduction,
             double t0_offset, int spatial_rows, int spatial_cols,
             nb::object spatial_mean, bool post_step,
             bool classic_truncate_period, bool mosaic_legacy_timestamps,
             nb::object gain, int n_sensors, nb::object ref_vec,
             nb::object usable_sensors, nb::object obsnoise,
             nb::object hrf_kernel, int interim_istep, bool hrf_first_order,
             double hrf_k1_v0, nb::object roi_mapping, int n_rois,
             nb::object bw_params, double bw_drive_baseline,
             double bw_drive_scale, bool flush_partial_tail,
             bool use_master_clock) {
            MonitorSpec tmp;
            tmp.kind = kind;
            tmp.scope = scope;
            tmp.subnet_idx = subnet_idx;
            tmp.period = period;
            tmp.voi_indices = to_int_vec(voi_indices);
            tmp.sample_mode = sample_mode;
            tmp.mode_reduction = mode_reduction;
            tmp.t0_offset = t0_offset;
            tmp.spatial_rows = spatial_rows;
            tmp.spatial_cols = spatial_cols;
            tmp.spatial_mean = to_float_vec(spatial_mean);
            tmp.post_step = post_step;
            tmp.classic_truncate_period = classic_truncate_period;
            tmp.mosaic_legacy_timestamps = mosaic_legacy_timestamps;
            tmp.flush_partial_tail = flush_partial_tail;
            tmp.use_master_clock = use_master_clock;
            tmp.gain = to_float_vec(gain);
            tmp.n_sensors = n_sensors;
            tmp.ref_vec = to_float_vec(ref_vec);
            tmp.usable_sensors = to_u8_vec(usable_sensors);
            if (!obsnoise.is_none()) {
              tmp.obsnoise = nb::cast<NoiseSpec>(obsnoise);
            }
            tmp.hrf_kernel = to_double_vec(hrf_kernel);
            tmp.interim_istep = interim_istep;
            tmp.hrf_first_order = hrf_first_order;
            tmp.hrf_k1_v0 = hrf_k1_v0;
            tmp.roi_mapping = to_i32_vec(roi_mapping);
            tmp.n_rois = n_rois;
            tmp.bw_params = to_double_vec(bw_params);
            tmp.bw_drive_baseline = bw_drive_baseline;
            tmp.bw_drive_scale = bw_drive_scale;
            new (self) MonitorSpec(std::move(tmp));
          },
          nb::arg("kind") = MonitorKind::TemporalAverage,
          nb::arg("scope") = MonitorScope::Global, nb::arg("subnet_idx") = 0,
          nb::arg("period") = 1.0, nb::arg("voi_indices") = nb::none(),
          nb::arg("sample_mode") = SampleMode::WindowAverage,
          nb::arg("mode_reduction") = ModeReduction::Sum,
          nb::arg("t0_offset") = 0.0, nb::arg("spatial_rows") = 0,
          nb::arg("spatial_cols") = 0, nb::arg("spatial_mean") = nb::none(),
          nb::arg("post_step") = true,
          nb::arg("classic_truncate_period") = false,
          nb::arg("mosaic_legacy_timestamps") = false,
          nb::arg("gain") = nb::none(), nb::arg("n_sensors") = 0,
          nb::arg("ref_vec") = nb::none(),
          nb::arg("usable_sensors") = nb::none(),
          nb::arg("obsnoise") = nb::none(), nb::arg("hrf_kernel") = nb::none(),
          nb::arg("interim_istep") = 0, nb::arg("hrf_first_order") = false,
          nb::arg("hrf_k1_v0") = 1.0, nb::arg("roi_mapping") = nb::none(),
          nb::arg("n_rois") = 0, nb::arg("bw_params") = nb::none(),
          nb::arg("bw_drive_baseline") = 0.0, nb::arg("bw_drive_scale") = 1.0,
          nb::arg("flush_partial_tail") = false,
          nb::arg("use_master_clock") = false)
      .def_rw("kind", &MonitorSpec::kind)
      .def_rw("scope", &MonitorSpec::scope)
      .def_rw("subnet_idx", &MonitorSpec::subnet_idx)
      .def_rw("period", &MonitorSpec::period)
      .def_prop_rw(
          "voi_indices", [](const MonitorSpec &ms) { return ms.voi_indices; },
          [](MonitorSpec &ms, nb::handle v) {
            ms.voi_indices = to_int_vec(v);
          })
      .def_rw("sample_mode", &MonitorSpec::sample_mode)
      .def_rw("mode_reduction", &MonitorSpec::mode_reduction)
      .def_rw("t0_offset", &MonitorSpec::t0_offset)
      .def_rw("spatial_rows", &MonitorSpec::spatial_rows)
      .def_rw("spatial_cols", &MonitorSpec::spatial_cols)
      .def_prop_rw(
          "spatial_mean", [](const MonitorSpec &ms) { return ms.spatial_mean; },
          [](MonitorSpec &ms, nb::handle v) {
            ms.spatial_mean = to_float_vec(v);
          })
      .def_rw("post_step", &MonitorSpec::post_step)
      .def_rw("classic_truncate_period", &MonitorSpec::classic_truncate_period)
      .def_rw("mosaic_legacy_timestamps",
              &MonitorSpec::mosaic_legacy_timestamps)
      .def_rw("flush_partial_tail", &MonitorSpec::flush_partial_tail)
      .def_rw("use_master_clock", &MonitorSpec::use_master_clock)
      .def_prop_rw(
          "gain", [](const MonitorSpec &ms) { return ms.gain; },
          [](MonitorSpec &ms, nb::handle v) { ms.gain = to_float_vec(v); })
      .def_rw("n_sensors", &MonitorSpec::n_sensors)
      .def_prop_rw(
          "ref_vec", [](const MonitorSpec &ms) { return ms.ref_vec; },
          [](MonitorSpec &ms, nb::handle v) { ms.ref_vec = to_float_vec(v); })
      .def_prop_rw(
          "usable_sensors",
          [](const MonitorSpec &ms) { return ms.usable_sensors; },
          [](MonitorSpec &ms, nb::handle v) {
            ms.usable_sensors = to_u8_vec(v);
          })
      .def_rw("obsnoise", &MonitorSpec::obsnoise)
      .def_prop_rw(
          "hrf_kernel", [](const MonitorSpec &ms) { return ms.hrf_kernel; },
          [](MonitorSpec &ms, nb::handle v) {
            ms.hrf_kernel = to_double_vec(v);
          })
      .def_rw("interim_istep", &MonitorSpec::interim_istep)
      .def_rw("hrf_first_order", &MonitorSpec::hrf_first_order)
      .def_rw("hrf_k1_v0", &MonitorSpec::hrf_k1_v0)
      .def_prop_rw(
          "roi_mapping", [](const MonitorSpec &ms) { return ms.roi_mapping; },
          [](MonitorSpec &ms, nb::handle v) {
            ms.roi_mapping = to_i32_vec(v);
          })
      .def_rw("n_rois", &MonitorSpec::n_rois)
      .def_prop_rw(
          "bw_params", [](const MonitorSpec &ms) { return ms.bw_params; },
          [](MonitorSpec &ms, nb::handle v) {
            ms.bw_params = to_double_vec(v);
          })
      .def_rw("bw_drive_baseline", &MonitorSpec::bw_drive_baseline)
      .def_rw("bw_drive_scale", &MonitorSpec::bw_drive_scale);

  // -------------------------------------------------------------------------
  // Layer 2: Immutable Compiled Plans
  // -------------------------------------------------------------------------

  nb::class_<CompiledSubnet>(m, "CompiledSubnet")
      .def_ro("name", &CompiledSubnet::name)
      .def_ro("model_name", &CompiledSubnet::model_name)
      .def_ro("model_id", &CompiledSubnet::model_id)
      .def_ro("n_nodes", &CompiledSubnet::n_nodes)
      .def_ro("n_modes", &CompiledSubnet::n_modes)
      .def_ro("n_svar", &CompiledSubnet::n_svar)
      .def_ro("n_cvar", &CompiledSubnet::n_cvar)
      .def_ro("n_parm", &CompiledSubnet::n_parm)
      .def_ro("dt", &CompiledSubnet::dt)
      .def_ro("K", &CompiledSubnet::K)
      .def_ro("integrator", &CompiledSubnet::integrator)
      .def_ro("accum_mode", &CompiledSubnet::accum_mode)
      .def_ro("effective_compensated_f32",
              &CompiledSubnet::effective_compensated_f32)
      .def_ro("derived_kind", &CompiledSubnet::derived_kind)
      .def_ro("codim3_arc_kind", &CompiledSubnet::codim3_arc_kind)
      .def_ro("substep_policy", &CompiledSubnet::substep_policy)
      .def_ro("uses_mode_coupling", &CompiledSubnet::uses_mode_coupling)
      .def_ro("horizon", &CompiledSubnet::horizon)
      .def_ro("H_cap", &CompiledSubnet::H_cap)
      .def_ro("hist_cvars", &CompiledSubnet::hist_cvars)
      .def_ro("hist_space", &CompiledSubnet::hist_space)
      .def_ro("hist_n_nodes", &CompiledSubnet::hist_n_nodes)
      .def_ro("has_local_coupling", &CompiledSubnet::has_local_coupling)
      .def_ro("has_surface_map", &CompiledSubnet::has_surface_map)
      .def_ro("n_rois", &CompiledSubnet::n_rois)
      .def_ro("n_vertices", &CompiledSubnet::n_vertices)
      .def_ro("derived_size", &CompiledSubnet::derived_size)
      .def_ro("derived_data", &CompiledSubnet::derived_data)
      .def_ro("state_variable_mask", &CompiledSubnet::state_variable_mask)
      .def_ro("n_int_svar", &CompiledSubnet::n_int_svar)
      .def_prop_ro("n_voi", [](const CompiledSubnet &sn) {
        return static_cast<int>(sn.voi_specs.size());
      })
      .def_prop_ro(
          "custom_kernel",
          [](const CompiledSubnet &sn) -> std::optional<CustomDfunHandle> {
            if (!sn.custom_kernel) return std::nullopt;
            return CustomDfunHandle(sn.custom_kernel);
          })
      .def_ro("has_neural_ode", &CompiledSubnet::has_neural_ode)
      .def_prop_ro("neural_ode_weights",
                   [](const CompiledSubnet &sn) {
                     return sn.has_neural_ode ? sn.neural_ode.weights
                                              : std::vector<float>{};
                   })
      .def_prop_ro("neural_ode_parm_names",
                   [](const CompiledSubnet &sn) {
                     return sn.has_neural_ode ? sn.neural_ode.parm_names
                                              : std::vector<std::string>{};
                   });

  nb::class_<CompiledProjection>(m, "CompiledProjection")
      .def_ro("name", &CompiledProjection::name)
      .def_ro("src_subnet", &CompiledProjection::src_subnet)
      .def_ro("tgt_subnet", &CompiledProjection::tgt_subnet)
      .def_ro("is_intra", &CompiledProjection::is_intra)
      .def_ro("weights", &CompiledProjection::weights)
      .def_ro("indices", &CompiledProjection::indices)
      .def_ro("indptr", &CompiledProjection::indptr)
      .def_ro("idelays", &CompiledProjection::idelays)
      .def_ro("lengths", &CompiledProjection::lengths)
      .def_ro("cv", &CompiledProjection::cv)
      .def_ro("cv_min", &CompiledProjection::cv_min)
      .def_ro("delay_interp", &CompiledProjection::delay_interp)
      .def_ro("coupling_kind", &CompiledProjection::coupling_kind)
      .def_ro("coupling_params", &CompiledProjection::coupling_params)
      .def_ro("n_coupling_params_spec", &CompiledProjection::n_coupling_params_spec)
      .def_ro("scale", &CompiledProjection::scale);

  nb::class_<CompiledNetwork>(m, "CompiledNetwork")
      .def_ro("ir_version", &CompiledNetwork::ir_version)
      .def_ro("subnets", &CompiledNetwork::subnets)
      .def_ro("projections", &CompiledNetwork::projections)
      .def_prop_ro("n_subnets",
                   [](const CompiledNetwork &net) {
                     return static_cast<int>(net.subnets.size());
                   })
      .def_prop_ro("n_projections",
                   [](const CompiledNetwork &net) {
                     return static_cast<int>(net.projections.size());
                   })
      .def_ro("dt0", &CompiledNetwork::dt0)
      .def_ro("is_multirate", &CompiledNetwork::is_multirate)
      .def_ro("network_hash", &CompiledNetwork::network_hash)
      .def_ro("subnet_kernel_fingerprints",
              &CompiledNetwork::subnet_kernel_fingerprints)
      .def_ro("coupling_schedule", &CompiledNetwork::coupling_schedule)
      .def_ro("profile", &CompiledNetwork::profile);

  nb::class_<CompiledMonitor>(m, "CompiledMonitor")
      .def_ro("kind", &CompiledMonitor::kind)
      .def_ro("scope", &CompiledMonitor::scope)
      .def_ro("subnet_idx", &CompiledMonitor::subnet_idx)
      .def_ro("istep", &CompiledMonitor::istep)
      .def_ro("period", &CompiledMonitor::period)
      .def_ro("clock_dt", &CompiledMonitor::clock_dt)
      .def_ro("cadence_K", &CompiledMonitor::cadence_K)
      .def_ro("voi_indices", &CompiledMonitor::voi_indices)
      .def_ro("n_voi", &CompiledMonitor::n_voi)
      .def_ro("n_space", &CompiledMonitor::n_space)
      .def_ro("n_out_modes", &CompiledMonitor::n_out_modes)
      .def_ro("sample_mode", &CompiledMonitor::sample_mode)
      .def_ro("mode_reduction", &CompiledMonitor::mode_reduction)
      .def_ro("t0_offset", &CompiledMonitor::t0_offset)
      .def_ro("post_step", &CompiledMonitor::post_step)
      .def_ro("flush_partial_tail", &CompiledMonitor::flush_partial_tail)
      .def_ro("n_sensors", &CompiledMonitor::n_sensors)
      .def_ro("interim_istep", &CompiledMonitor::interim_istep)
      .def_ro("n_rois", &CompiledMonitor::n_rois)
      .def_ro("bw_drive_steps", &CompiledMonitor::bw_drive_steps)
      .def_ro("bw_bold_steps", &CompiledMonitor::bw_bold_steps);

  nb::class_<MonitorPlan>(m, "MonitorPlan")
      .def_ro("monitors", &MonitorPlan::monitors)
      .def_ro("plan_hash", &MonitorPlan::plan_hash)
      .def_ro("network", &MonitorPlan::network);

  m.def(
      "compile_network",
      [](const NetworkSpec &spec) {
        nb::gil_scoped_release nogil;
        return compile_network(spec);
      },
      nb::arg("spec"));
  m.def(
      "plan_monitors",
      [](std::shared_ptr<const CompiledNetwork> net,
         const std::vector<MonitorSpec> &specs) {
        nb::gil_scoped_release nogil;
        return plan_monitors(std::move(net), specs);
      },
      nb::arg("net"), nb::arg("specs"));

  // -------------------------------------------------------------------------
  // Layer 3: Runtime (IrCheckpoint & IrRunner)
  // -------------------------------------------------------------------------

  nb::class_<IrCheckpoint>(m, "IrCheckpoint")
      .def_ro("format_version", &IrCheckpoint::format_version)
      .def_ro("ir_version", &IrCheckpoint::ir_version)
      .def_ro("network_hash", &IrCheckpoint::network_hash)
      .def_ro("plan_hash", &IrCheckpoint::plan_hash)
      .def_ro("t_abs", &IrCheckpoint::t_abs)
      .def_ro("stim_step", &IrCheckpoint::stim_step)
      .def_ro("subnet_kernel_fingerprints",
              &IrCheckpoint::subnet_kernel_fingerprints)
      .def("to_bytes",
           [](const IrCheckpoint &ckpt) {
             auto raw = ckpt.to_bytes();
             return nb::bytes(raw.data(), raw.size());
           })
      .def_static(
          "from_bytes",
          [](const nb::bytes &data) {
            return IrCheckpoint::from_bytes(
                reinterpret_cast<const uint8_t *>(data.data()), data.size());
          },
          nb::arg("data"));

  nb::class_<BoldMonitorState>(m, "BoldMonitorState")
      .def_prop_ro(
          "hrf_stock",
          [](const BoldMonitorState &st) -> nb::object {
            auto arr = make_owned_array<double>(
                {static_cast<size_t>(st.hrf_len),
                 static_cast<size_t>(st.n_voi),
                 static_cast<size_t>(st.src_n_nodes),
                 static_cast<size_t>(st.n_modes)});
            if (!st.hrf_stock.empty()) {
              std::memcpy(arr.data(), st.hrf_stock.data(),
                          st.hrf_stock.size() * sizeof(double));
            }
            return nb::cast(arr, nb::rv_policy::move);
          })
      .def_prop_ro(
          "interim_stock",
          [](const BoldMonitorState &st) -> nb::object {
            auto arr = make_owned_array<double>(
                {static_cast<size_t>(st.interim_istep),
                 static_cast<size_t>(st.n_voi),
                 static_cast<size_t>(st.src_n_nodes),
                 static_cast<size_t>(st.n_modes)});
            if (!st.interim_stock.empty()) {
              std::memcpy(arr.data(), st.interim_stock.data(),
                          st.interim_stock.size() * sizeof(double));
            }
            return nb::cast(arr, nb::rv_policy::move);
          })
      .def_ro("m_step", &BoldMonitorState::m_step)
      .def_ro("interim_count", &BoldMonitorState::interim_count);

  nb::class_<WindowAvgState>(m, "WindowAvgState")
      .def(
          "__init__",
          [](WindowAvgState *self, nb::object accum, int accum_count,
             uint64_t m_step) {
            WindowAvgState tmp;
            tmp.accum = to_double_vec(accum);
            tmp.accum_count = accum_count;
            tmp.m_step = m_step;
            new (self) WindowAvgState(std::move(tmp));
          },
          nb::arg("accum") = nb::none(), nb::arg("accum_count") = 0,
          nb::arg("m_step") = uint64_t{0})
      .def_prop_rw(
          "accum",
          [](const WindowAvgState &st) -> nb::object {
            auto arr = make_owned_array<double>({st.accum.size()});
            if (!st.accum.empty()) {
              std::memcpy(arr.data(), st.accum.data(),
                          st.accum.size() * sizeof(double));
            }
            return nb::cast(arr, nb::rv_policy::move);
          },
          [](WindowAvgState &st, nb::handle v) {
            st.accum = to_double_vec(v);
          })
      .def_rw("accum_count", &WindowAvgState::accum_count)
      .def_rw("m_step", &WindowAvgState::m_step);

  nb::class_<ProjectionMonitorState>(m, "ProjectionMonitorState")
      .def_prop_ro(
          "accum",
          [](const ProjectionMonitorState &st) -> nb::object {
            auto arr = make_owned_array<double>(
                {static_cast<size_t>(st.n_voi),
                 static_cast<size_t>(st.n_sensors)});
            if (!st.accum.empty()) {
              std::memcpy(arr.data(), st.accum.data(),
                          st.accum.size() * sizeof(double));
            }
            return nb::cast(arr, nb::rv_policy::move);
          })
      .def_ro("accum_count", &ProjectionMonitorState::accum_count)
      .def_ro("m_step", &ProjectionMonitorState::m_step)
      .def_ro("has_mt", &ProjectionMonitorState::has_mt)
      .def_ro("mt_state", &ProjectionMonitorState::mt_state)
      .def_ro("philox_step", &ProjectionMonitorState::philox_step)
      .def_prop_ro(
          "ou_eta",
          [](const ProjectionMonitorState &st) -> nb::object {
            if (st.ou_eta.empty()) {
              auto arr = make_owned_array<double>({size_t{0}});
              return nb::cast(arr, nb::rv_policy::move);
            }
            auto arr = make_owned_array<double>(
                {static_cast<size_t>(st.n_sensors),
                 static_cast<size_t>(st.n_voi)});
            std::memcpy(arr.data(), st.ou_eta.data(),
                        st.ou_eta.size() * sizeof(double));
            return nb::cast(arr, nb::rv_policy::move);
          });

  nb::class_<IrRunner>(m, "IrRunner")
      .def(nb::init<std::shared_ptr<const CompiledNetwork>,
                    std::shared_ptr<const MonitorPlan>>(),
           nb::arg("net"), nb::arg("plan") = nb::none())
      .def_prop_ro("t_abs", &IrRunner::t_abs)
      .def_prop_ro("stim_step", &IrRunner::stim_step)
      .def("has_terminal_error", &IrRunner::has_terminal_error)
      .def("steps_to_next_emit", &IrRunner::steps_to_next_emit)
      .def_prop_ro("network", &IrRunner::network)
      .def_prop_ro("monitor_plan", &IrRunner::monitor_plan)
      .def(
          "state",
          [](const IrRunner &self, int si) {
            std::vector<float> vec = self.copy_state(si);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            const std::vector<size_t> shape = {
                static_cast<size_t>(sn.n_svar), static_cast<size_t>(sn.n_nodes),
                static_cast<size_t>(sn.n_modes)};
            return make_owned_ndarray<float>(std::move(vec), shape);
          },
          nb::arg("si"))
      .def(
          "coupling",
          [](const IrRunner &self, int si) {
            std::vector<float> vec = self.copy_coupling(si);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            const std::vector<size_t> shape = {
                static_cast<size_t>(sn.n_cvar), static_cast<size_t>(sn.n_nodes),
                static_cast<size_t>(sn.n_modes)};
            return make_owned_ndarray<float>(std::move(vec), shape);
          },
          nb::arg("si"))
      .def(
          "hist_ring",
          [](const IrRunner &self, int si) {
            std::vector<float> vec = self.copy_hist_ring(si);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            const std::vector<size_t> shape = {
                sn.hist_cvars.size(), static_cast<size_t>(sn.hist_n_nodes),
                static_cast<size_t>(sn.n_modes),
                static_cast<size_t>(sn.H_cap)};
            return make_owned_ndarray<float>(std::move(vec), shape);
          },
          nb::arg("si"))
      .def(
          "set_initial_state",
          [](IrRunner &self, int si, nb::handle x0) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrRunner::set_initial_state: subnet index out of range");
            }
            std::vector<size_t> shape;
            std::vector<float> buf = to_float_vec(x0, &shape);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            if (shape.size() == 3 &&
                (shape[0] != static_cast<size_t>(sn.n_svar) ||
                 shape[1] != static_cast<size_t>(sn.n_nodes) ||
                 shape[2] != static_cast<size_t>(sn.n_modes))) {
              throw std::invalid_argument(
                  "set_initial_state: 3D x0 shape must be (n_svar, n_nodes, n_modes)");
            }
            self.set_initial_state(si, buf.data(), buf.size());
          },
          nb::arg("si"), nb::arg("x0"))
      .def(
          "set_initial_history",
          [](IrRunner &self, int si, nb::handle hist, nb::handle current_state,
             uint64_t abs_step, uint64_t stim_step_init,
             bool hist_is_cvars_only, bool classic_circular) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrRunner::set_initial_history: subnet index out of range");
            }
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];

            std::vector<size_t> hist_shape;
            std::vector<float> hist_buf = to_float_vec(hist, &hist_shape);
            if (hist_shape.size() != 4) {
              throw std::invalid_argument(
                  "set_initial_history: hist must be 4D with shape (t_hist, n_ch, n_nodes, n_modes)");
            }
            if (hist_shape[0] < 1 ||
                hist_shape[0] >
                    static_cast<size_t>(std::numeric_limits<int>::max())) {
              throw std::invalid_argument(
                  "set_initial_history: t_hist out of range");
            }
            const size_t expected_ch = hist_is_cvars_only
                                           ? sn.hist_cvars.size()
                                           : static_cast<size_t>(sn.n_svar);
            const bool valid_hist_nodes =
                (hist_shape[2] == static_cast<size_t>(sn.hist_n_nodes)) ||
                (sn.hist_space == SpaceKind::RoiPooled &&
                 hist_shape[2] == static_cast<size_t>(sn.n_nodes));
            if (hist_shape[1] != expected_ch || !valid_hist_nodes ||
                hist_shape[3] != static_cast<size_t>(sn.n_modes)) {
              throw std::invalid_argument(
                  "set_initial_history: hist shape mismatch");
            }

            std::vector<size_t> cur_shape;
            std::vector<float> cur_buf = to_float_vec(current_state, &cur_shape);
            const size_t expected_state = static_cast<size_t>(sn.n_svar) *
                                          static_cast<size_t>(sn.n_nodes) *
                                          static_cast<size_t>(sn.n_modes);
            if (cur_shape.size() == 3 &&
                (cur_shape[0] != static_cast<size_t>(sn.n_svar) ||
                 cur_shape[1] != static_cast<size_t>(sn.n_nodes) ||
                 cur_shape[2] != static_cast<size_t>(sn.n_modes))) {
              throw std::invalid_argument(
                  "set_initial_history: current_state 3D shape mismatch");
            }
            if (cur_buf.size() != expected_state) {
              throw std::invalid_argument(
                  "set_initial_history: current_state length mismatch");
            }

            self.set_initial_history(
                si, hist_buf.empty() ? nullptr : hist_buf.data(),
                static_cast<int>(hist_shape[0]), hist_is_cvars_only,
                cur_buf.data(), abs_step, stim_step_init, classic_circular,
                static_cast<int>(hist_shape[2]), hist_buf.size(),
                cur_buf.size());
          },
          nb::arg("si"), nb::arg("hist"), nb::arg("current_state"),
          nb::arg("abs_step"), nb::arg("stim_step_init") = uint64_t{0},
          nb::arg("hist_is_cvars_only") = true,
          nb::arg("classic_circular") = false)
      .def(
          "set_live_state",
          [](IrRunner &self, int si, const nb::object &state_obj) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrRunner::set_live_state: subnet index out of range");
            }
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            std::vector<size_t> cur_shape;
            std::vector<float> cur_buf = to_float_vec(state_obj, &cur_shape);
            const size_t expected_state = static_cast<size_t>(sn.n_svar) *
                                          static_cast<size_t>(sn.n_nodes) *
                                          static_cast<size_t>(sn.n_modes);
            if (cur_shape.size() == 3 &&
                (cur_shape[0] != static_cast<size_t>(sn.n_svar) ||
                 cur_shape[1] != static_cast<size_t>(sn.n_nodes) ||
                 cur_shape[2] != static_cast<size_t>(sn.n_modes))) {
              throw std::invalid_argument(
                  "IrRunner::set_live_state: 3D state shape mismatch");
            }
            if (cur_buf.size() != expected_state) {
              throw std::invalid_argument(
                  "IrRunner::set_live_state: state length mismatch");
            }
            self.set_live_state(si, cur_buf.data(), cur_buf.size());
          },
          nb::arg("si"), nb::arg("state"))
      .def(
          "export_classic_history",
          [](const IrRunner &self, int si, int n_time) {
            if (n_time < 0) {
              throw std::invalid_argument(
                  "IrRunner::export_classic_history: n_time must be >= 0");
            }
            std::vector<float> vec = self.export_classic_history(si, n_time);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            const std::vector<size_t> shape = {
                static_cast<size_t>(n_time), sn.hist_cvars.size(),
                static_cast<size_t>(sn.hist_n_nodes),
                static_cast<size_t>(sn.n_modes)};
            return make_owned_ndarray<float>(std::move(vec), shape);
          },
          nb::arg("si"), nb::arg("n_time"))
      .def(
          "set_monitor_classic_stock",
          [](IrRunner &self, int mi, nb::handle stock, uint64_t m_step) {
            const auto &mons = self.monitor_plan()->monitors;
            if (mi < 0 || static_cast<size_t>(mi) >= mons.size()) {
              throw std::out_of_range(
                  "IrRunner::set_monitor_classic_stock: monitor index out of range");
            }
            std::vector<size_t> shape;
            std::vector<float> buf = to_float_vec(stock, &shape);
            const CompiledMonitor &cm = mons[static_cast<size_t>(mi)];
            if (shape.size() == 4 &&
                (shape[0] != static_cast<size_t>(cm.istep) ||
                 shape[1] != static_cast<size_t>(cm.n_voi) ||
                 shape[2] != static_cast<size_t>(cm.n_space) ||
                 shape[3] != static_cast<size_t>(cm.n_out_modes))) {
              throw std::invalid_argument(
                  "set_monitor_classic_stock: 4D stock shape mismatch");
            }
            self.set_monitor_classic_stock(
                mi, buf.empty() ? nullptr : buf.data(), buf.size(), m_step);
          },
          nb::arg("mi"), nb::arg("stock"), nb::arg("m_step"))
      .def(
          "export_monitor_classic_stock",
          [](const IrRunner &self, int mi) {
            std::vector<float> vec = self.export_monitor_classic_stock(mi);
            const CompiledMonitor &cm =
                self.monitor_plan()->monitors[static_cast<size_t>(mi)];
            const size_t n_rows =
                vec.empty() ? size_t{0} : static_cast<size_t>(cm.istep);
            const std::vector<size_t> shape = {
                n_rows, static_cast<size_t>(cm.n_voi),
                static_cast<size_t>(cm.n_space),
                static_cast<size_t>(cm.n_out_modes)};
            return make_owned_ndarray<float>(std::move(vec), shape);
          },
          nb::arg("mi"))
      .def("set_monitor_window_state", &IrRunner::set_monitor_window_state,
           nb::arg("mi"), nb::arg("state"))
      .def(
          "set_monitor_window_state",
          [](IrRunner &self, int mi, nb::handle accum, int accum_count,
             uint64_t m_step) {
            WindowAvgState st;
            st.accum = to_double_vec(accum);
            st.accum_count = accum_count;
            st.m_step = m_step;
            self.set_monitor_window_state(mi, st);
          },
          nb::arg("mi"), nb::arg("accum"), nb::arg("accum_count"),
          nb::arg("m_step"))
      .def("export_monitor_window_state",
           &IrRunner::export_monitor_window_state, nb::arg("mi"))
      .def(
          "set_monitor_bold_state",
          [](IrRunner &self, int mi, nb::handle hrf_stock,
             nb::handle interim_stock, uint64_t m_step, int interim_count) {
            const auto &mons = self.monitor_plan()->monitors;
            if (mi < 0 || static_cast<size_t>(mi) >= mons.size()) {
              throw std::out_of_range(
                  "IrRunner::set_monitor_bold_state: monitor index out of range");
            }
            const CompiledMonitor &cm = mons[static_cast<size_t>(mi)];
            std::vector<size_t> hrf_shape;
            std::vector<double> hrf_buf = to_double_vec(hrf_stock, &hrf_shape);
            if (hrf_shape.size() == 4 &&
                (hrf_shape[0] != cm.hrf_kernel.size() ||
                 hrf_shape[1] != static_cast<size_t>(cm.n_voi) ||
                 hrf_shape[2] != static_cast<size_t>(cm.src_n_nodes) ||
                 hrf_shape[3] != static_cast<size_t>(cm.n_out_modes))) {
              throw std::invalid_argument(
                  "set_monitor_bold_state: 4D hrf_stock shape mismatch");
            }
            std::vector<size_t> int_shape;
            std::vector<double> int_buf =
                to_double_vec(interim_stock, &int_shape);
            if (int_shape.size() == 4 &&
                (int_shape[0] != static_cast<size_t>(cm.interim_istep) ||
                 int_shape[1] != static_cast<size_t>(cm.n_voi) ||
                 int_shape[2] != static_cast<size_t>(cm.src_n_nodes) ||
                 int_shape[3] != static_cast<size_t>(cm.n_out_modes))) {
              throw std::invalid_argument(
                  "set_monitor_bold_state: 4D interim_stock shape mismatch");
            }
            self.set_monitor_bold_state(
                static_cast<size_t>(mi),
                hrf_buf.empty() ? nullptr : hrf_buf.data(), hrf_buf.size(),
                int_buf.empty() ? nullptr : int_buf.data(), int_buf.size(),
                m_step, interim_count);
          },
          nb::arg("mi"), nb::arg("hrf_stock"), nb::arg("interim_stock"),
          nb::arg("m_step"), nb::arg("interim_count") = -1)
      .def(
          "export_monitor_bold_state",
          [](const IrRunner &self, int mi) {
            if (mi < 0) {
              throw std::out_of_range(
                  "IrRunner::export_monitor_bold_state: monitor index out of range");
            }
            return self.export_monitor_bold_state(static_cast<size_t>(mi));
          },
          nb::arg("mi"))
      .def(
          "set_monitor_projection_state",
          [](IrRunner &self, int mi, nb::handle accum, int accum_count,
             uint64_t m_step, nb::object mt_state, nb::handle ou_eta,
             std::optional<uint64_t> philox_step) {
            const auto &mons = self.monitor_plan()->monitors;
            if (mi < 0 || static_cast<size_t>(mi) >= mons.size()) {
              throw std::out_of_range(
                  "IrRunner::set_monitor_projection_state: monitor index out of range");
            }
            const CompiledMonitor &cm = mons[static_cast<size_t>(mi)];
            std::vector<size_t> acc_shape;
            std::vector<double> acc_buf;
            const double *acc_ptr = nullptr;
            if (!accum.is_none()) {
              acc_buf = to_double_vec(accum, &acc_shape);
              if (acc_shape.size() == 2 &&
                  (acc_shape[0] != static_cast<size_t>(cm.n_voi) ||
                   acc_shape[1] != static_cast<size_t>(cm.n_sensors))) {
                throw std::invalid_argument(
                    "set_monitor_projection_state: 2D accum shape must be (n_voi, n_sensors)");
              }
              acc_ptr = acc_buf.empty() ? nullptr : acc_buf.data();
            }
            tvb::NumPyMT19937State mt_val{};
            const tvb::NumPyMT19937State *mt_ptr = nullptr;
            if (!mt_state.is_none()) {
              mt_val = nb::cast<tvb::NumPyMT19937State>(mt_state);
              mt_ptr = &mt_val;
            }
            std::vector<size_t> eta_shape;
            std::vector<double> eta_buf;
            const double *eta_ptr = nullptr;
            if (!ou_eta.is_none()) {
              eta_buf = to_double_vec(ou_eta, &eta_shape);
              if (eta_shape.size() == 2 &&
                  (eta_shape[0] != static_cast<size_t>(cm.n_sensors) ||
                   eta_shape[1] != static_cast<size_t>(cm.n_voi))) {
                throw std::invalid_argument(
                    "set_monitor_projection_state: 2D ou_eta shape must be (n_sensors, n_voi)");
              }
              eta_ptr = eta_buf.empty() ? nullptr : eta_buf.data();
            }
            self.set_monitor_projection_state(
                static_cast<size_t>(mi), acc_ptr, acc_buf.size(), accum_count,
                m_step, mt_ptr, eta_ptr, eta_buf.size(), philox_step);
          },
          nb::arg("mi"), nb::arg("accum") = nb::none(),
          nb::arg("accum_count") = 0, nb::arg("m_step") = uint64_t{0},
          nb::arg("mt_state") = nb::none(), nb::arg("ou_eta") = nb::none(),
          nb::arg("philox_step") = nb::none())
      .def(
          "export_monitor_projection_state",
          [](const IrRunner &self, int mi) {
            if (mi < 0) {
              throw std::out_of_range(
                  "IrRunner::export_monitor_projection_state: monitor index out of range");
            }
            return self.export_monitor_projection_state(
                static_cast<size_t>(mi));
          },
          nb::arg("mi"))
      .def("get_mt_state", &IrRunner::get_mt_state, nb::arg("si"))
      .def("set_mt_state", &IrRunner::set_mt_state, nb::arg("si"),
           nb::arg("state"))
      .def(
          "get_ou_eta",
          [](const IrRunner &self, int si) {
            std::vector<double> vec = self.copy_ou_eta(si);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            if (vec.empty()) {
              return make_owned_array<double>({size_t{0}});
            }
            const std::vector<size_t> shape = {
                static_cast<size_t>(sn.n_int_svar),
                static_cast<size_t>(sn.n_nodes),
                static_cast<size_t>(sn.n_modes)};
            return make_owned_ndarray<double>(std::move(vec), shape);
          },
          nb::arg("si"))
      .def(
          "set_ou_eta",
          [](IrRunner &self, int si, nb::handle eta) {
            if (si < 0 ||
                static_cast<size_t>(si) >= self.network()->subnets.size()) {
              throw std::out_of_range(
                  "IrRunner::set_ou_eta: subnet index out of range");
            }
            std::vector<size_t> shape;
            std::vector<double> buf = to_double_vec(eta, &shape);
            const CompiledSubnet &sn =
                self.network()->subnets[static_cast<size_t>(si)];
            if (shape.size() == 3 &&
                (shape[0] != static_cast<size_t>(sn.n_int_svar) ||
                 shape[1] != static_cast<size_t>(sn.n_nodes) ||
                 shape[2] != static_cast<size_t>(sn.n_modes))) {
              throw std::invalid_argument(
                  "set_ou_eta: 3D eta shape must be (n_int_svar, n_nodes, n_modes)");
            }
            self.set_ou_eta(si, buf.empty() ? nullptr : buf.data(), buf.size());
          },
          nb::arg("si"), nb::arg("eta"))
      .def(
          "advance",
          [](IrRunner &self, int n_steps, nb::object progress_cb) -> int {
            if (progress_cb.is_none()) {
              nb::gil_scoped_release nogil;
              return self.advance(n_steps);
            }
            if (!nb::isinstance<nb::callable>(progress_cb)) {
              throw std::invalid_argument(
                  "IrRunner.advance: progress_cb must be callable or None");
            }
            auto cb = [&progress_cb](int step_done, int total_steps,
                                     uint64_t cur_t_abs) -> bool {
              nb::gil_scoped_acquire gil;
              nb::object res = progress_cb(step_done, total_steps, cur_t_abs);
              if (nb::isinstance<nb::bool_>(res) && !nb::cast<bool>(res)) {
                return false;
              }
              return true;
            };
            nb::gil_scoped_release nogil;
            return self.advance(n_steps, cb);
          },
          nb::arg("n_steps"), nb::arg("progress_cb") = nb::none())
      .def("reset", &IrRunner::reset)
      .def("finalize_partial_tails", &IrRunner::finalize_partial_tails)
      .def("drain",
           [](IrRunner &self) { return drain_to_py(self.drain()); })
      .def(
          "run",
          [](IrRunner &self, int n_steps) {
            std::vector<DrainOutput> out;
            {
              nb::gil_scoped_release nogil;
              out = self.run(n_steps);
            }
            return drain_to_py(std::move(out));
          },
          nb::arg("n_steps"))
      .def("snapshot", &IrRunner::snapshot)
      .def("restore", &IrRunner::restore, nb::arg("ckpt"))
      .def("restore_neural", &IrRunner::restore_neural, nb::arg("ckpt"));

  // -------------------------------------------------------------------------
  // Layer 3c: MosaicBuilder, ParamBindingTable, and Stateful NetworkSession
  // -------------------------------------------------------------------------

  m.def("make_subnet_spec_from_model", &make_subnet_spec_from_model,
        nb::arg("model_name"), nb::arg("n_nodes"), nb::arg("dt"),
        nb::arg("integrator") = IntegratorKind::Heun, nb::arg("n_modes") = 1,
        nb::arg("name") = "");

  nb::class_<MosaicBuilder::BuiltSpec>(m, "MosaicBuiltSpec")
      .def_ro("network", &MosaicBuilder::BuiltSpec::network)
      .def_ro("monitors", &MosaicBuilder::BuiltSpec::monitors)
      .def_ro("compiled", &MosaicBuilder::BuiltSpec::compiled)
      .def_ro("plan", &MosaicBuilder::BuiltSpec::plan);

  nb::class_<MosaicBuilder>(m, "MosaicBuilder")
      .def(nb::init<>())
      .def(
          "add_region_subnet",
          [](MosaicBuilder &self, const std::string &name,
             const std::string &model_name, int n_nodes, double dt,
             IntegratorKind integrator, int n_modes, nb::object params) {
            return self.add_region_subnet(name, model_name, n_nodes, dt,
                                          integrator, n_modes,
                                          to_float_vec(params));
          },
          nb::arg("name"), nb::arg("model_name"), nb::arg("n_nodes"),
          nb::arg("dt"), nb::arg("integrator") = IntegratorKind::Heun,
          nb::arg("n_modes") = 1, nb::arg("params") = nb::none())
      .def(
          "add_surface_subnet",
          [](MosaicBuilder &self, const std::string &name,
             const std::string &model_name, int n_vertices, double dt,
             IntegratorKind integrator, nb::object region_mapping, int n_modes,
             nb::object params) {
            std::vector<int32_t> rm;
            if (!region_mapping.is_none()) rm = to_i32_vec(region_mapping);
            return self.add_surface_subnet(name, model_name, n_vertices, dt,
                                           integrator, rm, n_modes,
                                           to_float_vec(params));
          },
          nb::arg("name"), nb::arg("model_name"), nb::arg("n_vertices"),
          nb::arg("dt"), nb::arg("integrator") = IntegratorKind::Heun,
          nb::arg("region_mapping") = nb::none(), nb::arg("n_modes") = 1,
          nb::arg("params") = nb::none())
      .def(
          "connect_dense",
          [](MosaicBuilder &self, const std::string &name, int src_subnet,
             int tgt_subnet, nb::object weights, nb::object lengths, float cv,
             CouplingKind coupling, nb::object coupling_params, float scale,
             float weight_threshold) {
            return self.connect_dense(
                name, src_subnet, tgt_subnet, to_float_vec(weights),
                to_float_vec(lengths), cv, coupling,
                to_float_vec(coupling_params), scale, weight_threshold);
          },
          nb::arg("name"), nb::arg("src_subnet"), nb::arg("tgt_subnet"),
          nb::arg("weights"), nb::arg("lengths"), nb::arg("cv"),
          nb::arg("coupling") = CouplingKind::Linear,
          nb::arg("coupling_params") = nb::none(), nb::arg("scale") = 1.0f,
          nb::arg("weight_threshold") = 0.0f)
      .def(
          "connect_csr",
          [](MosaicBuilder &self, const std::string &name, int src_subnet,
             int tgt_subnet, nb::object indptr, nb::object indices,
             nb::object weights, nb::object lengths, float cv,
             CouplingKind coupling, nb::object coupling_params, float scale) {
            return self.connect_csr(
                name, src_subnet, tgt_subnet, to_i32_vec(indptr),
                to_i32_vec(indices), to_float_vec(weights),
                to_float_vec(lengths), cv, coupling,
                to_float_vec(coupling_params), scale);
          },
          nb::arg("name"), nb::arg("src_subnet"), nb::arg("tgt_subnet"),
          nb::arg("indptr"), nb::arg("indices"), nb::arg("weights"),
          nb::arg("lengths"), nb::arg("cv"),
          nb::arg("coupling") = CouplingKind::Linear,
          nb::arg("coupling_params") = nb::none(), nb::arg("scale") = 1.0f)
      .def("add_monitor_raw", &MosaicBuilder::add_monitor_raw,
           nb::arg("period") = 0.0, nb::arg("voi_indices") = std::vector<int>{},
           nb::arg("scope") = MonitorScope::Global, nb::arg("subnet_idx") = 0)
      .def("add_monitor_temporal_average",
           &MosaicBuilder::add_monitor_temporal_average, nb::arg("period"),
           nb::arg("voi_indices") = std::vector<int>{},
           nb::arg("scope") = MonitorScope::Global, nb::arg("subnet_idx") = 0)
      .def("add_monitor_bold", &MosaicBuilder::add_monitor_bold,
           nb::arg("period") = 2000.0,
           nb::arg("voi_indices") = std::vector<int>{},
           nb::arg("scope") = MonitorScope::Global, nb::arg("subnet_idx") = 0)
      .def(
          "add_monitor_eeg",
          [](MosaicBuilder &self, double period, nb::object gain, int n_sensors,
             std::vector<int> voi_indices) {
            return self.add_monitor_eeg(period, to_float_vec(gain), n_sensors,
                                        voi_indices);
          },
          nb::arg("period"), nb::arg("gain"), nb::arg("n_sensors"),
          nb::arg("voi_indices") = std::vector<int>{})
      .def_prop_ro("network_spec", &MosaicBuilder::network_spec)
      .def_prop_ro("monitor_specs", &MosaicBuilder::monitor_specs)
      .def("build", [](const MosaicBuilder &self) {
        nb::gil_scoped_release nogil;
        return self.build();
      });

  nb::enum_<SessionDirtyState>(m, "SessionDirtyState")
      .value("Clean", SessionDirtyState::Clean)
      .value("ValueOnlyDirty", SessionDirtyState::ValueOnlyDirty)
      .value("DelayDirty", SessionDirtyState::DelayDirty)
      .value("TopologyDirty", SessionDirtyState::TopologyDirty);

  auto slot_cls = nb::class_<ParamSlotRef>(m, "ParamSlotRef");
  nb::enum_<ParamSlotRef::Kind>(slot_cls, "Kind")
      .value("SubnetParam", ParamSlotRef::Kind::SubnetParam)
      .value("CouplingParam", ParamSlotRef::Kind::CouplingParam)
      .value("ProjectionScale", ParamSlotRef::Kind::ProjectionScale)
      .value("ProjectionCv", ParamSlotRef::Kind::ProjectionCv);
  slot_cls
      .def_ro("kind", &ParamSlotRef::kind)
      .def_ro("owner_idx", &ParamSlotRef::owner_idx)
      .def_ro("param_idx", &ParamSlotRef::param_idx)
      .def_ro("param_name", &ParamSlotRef::param_name);

  nb::class_<ParamBindingTable>(m, "ParamBindingTable")
      .def(nb::init<>())
      .def(nb::init<const NetworkSpec &>(), nb::arg("network"))
      .def("contains", &ParamBindingTable::contains, nb::arg("path"))
      .def("find", &ParamBindingTable::find, nb::arg("path"))
      .def("resolve", &ParamBindingTable::resolve, nb::arg("path"))
      .def("list_paths", &ParamBindingTable::list_paths)
      .def("size", &ParamBindingTable::size);

  nb::class_<NetworkSession>(m, "NetworkSession")
      .def(
          "__init__",
          [](NetworkSession *self, NetworkSpec network,
             std::vector<MonitorSpec> monitors, tvb::ExecutionContext context) {
            nb::gil_scoped_release nogil;
            new (self) NetworkSession(std::move(network), std::move(monitors),
                                      std::move(context));
          },
          nb::arg("network"), nb::arg("monitors") = std::vector<MonitorSpec>{},
          nb::arg("context") = tvb::ExecutionContext{})
      .def(
          "__init__",
          [](NetworkSession *self, const MosaicBuilder &builder,
             tvb::ExecutionContext context) {
            nb::gil_scoped_release nogil;
            new (self) NetworkSession(builder, std::move(context));
          },
          nb::arg("builder"), nb::arg("context") = tvb::ExecutionContext{})
      .def_prop_ro("dirty_state", &NetworkSession::dirty_state)
      .def_prop_ro("revision", &NetworkSession::revision)
      .def_prop_ro("compile_count", &NetworkSession::compile_count)
      .def_prop_ro("network_spec", &NetworkSession::network_spec)
      .def_prop_ro("monitor_specs", &NetworkSession::monitor_specs)
      .def_prop_ro("binding_table", &NetworkSession::binding_table)
      .def_prop_ro("compiled_network", &NetworkSession::compiled_network)
      .def_prop_ro("monitor_plan", &NetworkSession::monitor_plan)
      .def_prop_rw("execution_context", &NetworkSession::execution_context,
                   &NetworkSession::set_execution_context)
      .def_prop_ro("adjoint_workspace_reallocs",
                   &NetworkSession::adjoint_workspace_reallocs)
      .def("set_param", &NetworkSession::set_param, nb::arg("path"),
           nb::arg("value"))
      .def(
          "set_param_vec",
          [](NetworkSession &self, const std::string &path, nb::object vals) {
            self.set_param_vec(path, to_float_vec(vals));
          },
          nb::arg("path"), nb::arg("values"))
      .def(
          "get_param",
          [](const NetworkSession &self, const std::string &path) {
            std::vector<float> v = self.get_param(path);
            const size_t n = v.size();
            return make_owned_ndarray<float>(std::move(v), {n});
          },
          nb::arg("path"))
      .def(
          "update_projection_weights",
          [](NetworkSession &self, int proj_idx, nb::object weights) {
            self.update_projection_weights(proj_idx, to_float_vec(weights));
          },
          nb::arg("proj_idx"), nb::arg("weights"))
      .def("ensure_compiled",
           [](NetworkSession &self) {
             nb::gil_scoped_release nogil;
             self.ensure_compiled();
           })
      .def(
          "set_initial_state",
          [](NetworkSession &self, int subnet_idx, nb::object x0) {
            self.set_initial_state(subnet_idx, to_float_vec(x0));
          },
          nb::arg("subnet_idx"), nb::arg("x0"))
      .def("reset", &NetworkSession::reset)
      .def(
          "run",
          [](NetworkSession &self, int n_steps) {
            std::vector<DrainOutput> out;
            {
              nb::gil_scoped_release nogil;
              out = self.run(n_steps);
            }
            return drain_to_py(std::move(out));
          },
          nb::arg("n_steps"))
      .def("snapshot", &NetworkSession::snapshot)
      .def("restore", &NetworkSession::restore, nb::arg("ckpt"));

}

}  // namespace tvb::ir
