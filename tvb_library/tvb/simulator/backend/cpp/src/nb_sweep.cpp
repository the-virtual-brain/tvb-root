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

// Nanobind bindings for TVB C++ SweepRunner, GPU sweep devices,
// TvbGpuAvailableWarning, and GPU tape execution.

#include "nb_binding_common.hpp"

#include "../tvb_rng.hpp"
#include "tvb_compiled_network.hpp"
#include "tvb_dl_metal_msl.hpp"
#include "tvb_dl_vk_spv.hpp"
#include "tvb_enums.hpp"
#include "tvb_ir_specs.hpp"
#include "tvb_monitor_plan.hpp"
#include "tvb_runner.hpp"
#include "tvb_sweep.hpp"
#include "tvb_sweep_vulkan.hpp"
#ifdef __EMSCRIPTEN__
#include "tvb/sim/tvb_sweep_webgpu.hpp"
#endif

namespace tvb::ir {

namespace nb = nanobind;

void bind_sweep(nanobind::module_ &m_ir) {
  using namespace nb_detail;
  using ::tvb::make_owned_array;
  using ::tvb::make_owned_ndarray;
  auto &m = m_ir;

  // Layer 3b: Native SIMD + Multi-Threaded SweepRunner (Stage M3b-A)
  // -------------------------------------------------------------------------

  nb::enum_<SweepParamClass>(m, "SweepParamClass")
      .value("LanePatchable", SweepParamClass::LanePatchable)
      .value("DerivedRecompute", SweepParamClass::DerivedRecompute)
      .value("Structural", SweepParamClass::Structural);

  m.def("classify_sweep_param", &classify_sweep_param, nb::arg("model_name"),
        nb::arg("param_name"));
  m.def("_mix_mt_seed", &sweep_detail::mix_mt_seed, nb::arg("base_seed"),
        nb::arg("row"), nb::arg("subnet_idx"), nb::arg("sn_seed"));
  m.def("_philox4x32_sweep_key", &tvb::philox4x32_sweep_key, nb::arg("seed"),
        nb::arg("sweep_idx"));

  nb::enum_<OverrideTarget>(m, "OverrideTarget")
      .value("SubnetParam", OverrideTarget::SubnetParam)
      .value("CouplingParam", OverrideTarget::CouplingParam)
      .value("CouplingScale", OverrideTarget::CouplingScale)
      .value("StimScale", OverrideTarget::StimScale)
      .value("DerivedData", OverrideTarget::DerivedData)
      .value("SubnetNsig", OverrideTarget::SubnetNsig)
      .value("SubnetNoiseScale", OverrideTarget::SubnetNoiseScale)
      .value("MonitorObsNoiseScale", OverrideTarget::MonitorObsNoiseScale)
      .value("ProjectionCv", OverrideTarget::ProjectionCv);

  nb::class_<SweepOverrideSpec>(m, "SweepOverrideSpec")
      .def(
          "__init__",
          [](SweepOverrideSpec *self, OverrideTarget target, int index,
             int param_idx, int node_idx, int stim_idx, nb::object values) {
            SweepOverrideSpec tmp;
            tmp.target = target;
            tmp.index = index;
            tmp.param_idx = param_idx;
            tmp.node_idx = node_idx;
            tmp.stim_idx = stim_idx;
            tmp.values = to_float_vec(values);
            new (self) SweepOverrideSpec(std::move(tmp));
          },
          nb::arg("target") = OverrideTarget::SubnetParam, nb::arg("index") = 0,
          nb::arg("param_idx") = 0, nb::arg("node_idx") = -1,
          nb::arg("stim_idx") = 0, nb::arg("values") = nb::none())
      .def_rw("target", &SweepOverrideSpec::target)
      .def_rw("index", &SweepOverrideSpec::index)
      .def_rw("param_idx", &SweepOverrideSpec::param_idx)
      .def_rw("node_idx", &SweepOverrideSpec::node_idx)
      .def_rw("stim_idx", &SweepOverrideSpec::stim_idx)
      .def_prop_rw(
          "values", [](const SweepOverrideSpec &ov) { return ov.values; },
          [](SweepOverrideSpec &ov, nb::handle v) {
            ov.values = to_float_vec(v);
          });


  nb::class_<SweepConfig>(m, "SweepConfig")
      .def(
          "__init__",
          [](SweepConfig *self, int n_sweep, int width, int n_threads,
             int n_steps, bool retain_traces, bool shared_noise, nb::object seed,
             nb::object feature_names, nb::object feature_params,
             int feature_monitor_idx, nb::object overrides,
             nb::object initial_states, size_t worker_scratch_budget_bytes,
             nb::object feature_monitor_indices, nb::object row_seeds,
             nb::object has_seed, nb::object device, bool device_explicit,
             int64_t feature_t_start, int64_t feature_t_end) {
            SweepConfig tmp;
            tmp.n_sweep = n_sweep;
            tmp.width = width;
            tmp.n_threads = n_threads;
            tmp.n_steps = n_steps;
            tmp.retain_traces = retain_traces;
            tmp.shared_noise = shared_noise;
            if (!seed.is_none()) {
              tmp.seed = nb::cast<uint64_t>(seed);
              tmp.has_seed = true;
            }
            if (!has_seed.is_none()) {
              tmp.has_seed = nb::cast<bool>(has_seed);
            }
            tmp.row_seeds = to_u64_vec(row_seeds);
            tmp.feature_names = to_str_vec(feature_names);
            if (!feature_params.is_none()) {
              tmp.feature_params = nb::cast<tvb::FeatureParams>(feature_params);
            }
            tmp.feature_monitor_idx = feature_monitor_idx;
            tmp.feature_monitor_indices = to_int_vec(feature_monitor_indices);
            tmp.overrides = to_obj_vec<SweepOverrideSpec>(overrides);
            tmp.initial_states = to_float_vec_list(initial_states);
            tmp.worker_scratch_budget_bytes = worker_scratch_budget_bytes;
            if (!device.is_none()) {
              tmp.device = nb::cast<std::string>(device);
              tmp.device_explicit = true;
            }
            if (device_explicit) {
              tmp.device_explicit = true;
            }
            tmp.feature_t_start = feature_t_start;
            tmp.feature_t_end = feature_t_end;
            new (self) SweepConfig(std::move(tmp));
          },
          nb::arg("n_sweep") = 1, nb::arg("width") = 8,
          nb::arg("n_threads") = 0, nb::arg("n_steps") = 0,
          nb::arg("retain_traces") = true, nb::arg("shared_noise") = false,
          nb::arg("seed") = nb::none(), nb::arg("feature_names") = nb::none(),
          nb::arg("feature_params") = nb::none(),
          nb::arg("feature_monitor_idx") = 0, nb::arg("overrides") = nb::none(),
          nb::arg("initial_states") = nb::none(),
          nb::arg("worker_scratch_budget_bytes") =
              size_t{64ull * 1024ull * 1024ull},
          nb::arg("feature_monitor_indices") = nb::none(),
          nb::arg("row_seeds") = nb::none(), nb::arg("has_seed") = nb::none(),
          nb::arg("device") = nb::none(), nb::arg("device_explicit") = false,
          nb::arg("feature_t_start") = 0, nb::arg("feature_t_end") = -1)
      .def_rw("n_sweep", &SweepConfig::n_sweep)
      .def_rw("width", &SweepConfig::width)
      .def_rw("n_threads", &SweepConfig::n_threads)
      .def_rw("n_steps", &SweepConfig::n_steps)
      .def_rw("retain_traces", &SweepConfig::retain_traces)
      .def_rw("shared_noise", &SweepConfig::shared_noise)
      .def_prop_rw(
          "seed", [](const SweepConfig &cfg) { return cfg.seed; },
          [](SweepConfig &cfg, uint64_t v) {
            cfg.seed = v;
            cfg.has_seed = true;
          })
      .def_rw("has_seed", &SweepConfig::has_seed)
      .def_prop_rw(
          "row_seeds", [](const SweepConfig &cfg) { return cfg.row_seeds; },
          [](SweepConfig &cfg, nb::handle v) { cfg.row_seeds = to_u64_vec(v); })
      .def_prop_rw(
          "feature_names",
          [](const SweepConfig &cfg) { return cfg.feature_names; },
          [](SweepConfig &cfg, nb::handle v) {
            cfg.feature_names = to_str_vec(v);
          })
      .def_rw("feature_params", &SweepConfig::feature_params)
      .def_rw("feature_monitor_idx", &SweepConfig::feature_monitor_idx)
      .def_prop_rw(
          "feature_monitor_indices",
          [](const SweepConfig &cfg) { return cfg.feature_monitor_indices; },
          [](SweepConfig &cfg, nb::handle v) {
            cfg.feature_monitor_indices = to_int_vec(v);
          })
      .def_prop_rw(
          "overrides", [](const SweepConfig &cfg) { return cfg.overrides; },
          [](SweepConfig &cfg, nb::handle v) {
            cfg.overrides = to_obj_vec<SweepOverrideSpec>(v);
          })
      .def_prop_rw(
          "initial_states",
          [](const SweepConfig &cfg) { return cfg.initial_states; },
          [](SweepConfig &cfg, nb::handle v) {
            cfg.initial_states = to_float_vec_list(v);
          })
      .def_rw("worker_scratch_budget_bytes",
              &SweepConfig::worker_scratch_budget_bytes)
      .def_prop_rw(
          "device", [](const SweepConfig &cfg) -> nb::object {
            if (cfg.device.empty()) return nb::none();
            return nb::str(cfg.device.c_str());
          },
          [](SweepConfig &cfg, nb::handle v) {
            if (v.is_none()) {
              cfg.device.clear();
              cfg.device_explicit = false;
            } else {
              cfg.device = nb::cast<std::string>(v);
              cfg.device_explicit = true;
            }
          })
      .def_rw("device_explicit", &SweepConfig::device_explicit)
      .def_rw("feature_t_start", &SweepConfig::feature_t_start)
      .def_rw("feature_t_end", &SweepConfig::feature_t_end);

  nb::enum_<SweepDeviceKind>(m, "SweepDeviceKind")
      .value("CpuOpenMP", SweepDeviceKind::CpuOpenMP)
      .value("Vulkan", SweepDeviceKind::Vulkan)
      .value("Metal", SweepDeviceKind::Metal)
      .value("WebGPU", SweepDeviceKind::WebGPU);

  nb::class_<SweepDeviceInfo>(m, "SweepDeviceInfo")
      .def_ro("id", &SweepDeviceInfo::id)
      .def_ro("kind", &SweepDeviceInfo::kind)
      .def_ro("device_index", &SweepDeviceInfo::device_index)
      .def_ro("name", &SweepDeviceInfo::name)
      .def_ro("is_hardware_gpu", &SweepDeviceInfo::is_hardware_gpu)
      .def_ro("is_software_rasterizer", &SweepDeviceInfo::is_software_rasterizer)
      .def_ro("supports_fp64", &SweepDeviceInfo::supports_fp64)
      .def_ro("device_local_bytes", &SweepDeviceInfo::device_local_bytes)
      .def_ro("max_storage_buffer_range",
              &SweepDeviceInfo::max_storage_buffer_range)
      .def_ro("max_memory_alloc_size", &SweepDeviceInfo::max_memory_alloc_size)
      .def_ro("max_shared_memory_bytes",
              &SweepDeviceInfo::max_shared_memory_bytes)
      .def_prop_ro("max_workgroup_count",
                   [](const SweepDeviceInfo &d) {
                     return nb::make_tuple(d.max_workgroup_count[0],
                                           d.max_workgroup_count[1],
                                           d.max_workgroup_count[2]);
                   })
      .def_ro("subgroup_size", &SweepDeviceInfo::subgroup_size);

  m.def("available_devices", []() { return available_sweep_devices(); });
  m.def("available_sweep_devices", []() { return available_sweep_devices(); });
  m.def("has_vulkan", []() { return has_vulkan_device(); });
  m.def("has_vulkan_device", []() { return has_vulkan_device(); });
  m.def("has_hardware_gpu", []() { return has_hardware_gpu_device(); });
  m.def("has_hardware_gpu_device", []() { return has_hardware_gpu_device(); });
  m.def("has_metal", []() { return has_metal_device(); });
  m.def("has_metal_device", []() { return has_metal_device(); });
  m.def("has_webgpu", &has_webgpu_device);
  m.def("has_webgpu_device", &has_webgpu_device);
  m.def(
      "encode_crn_seed",
      [](uint64_t base_seed, int64_t n_replicates) -> uint64_t {
        if (n_replicates < 1 || n_replicates > 127) {
          throw std::invalid_argument(
              "n_replicates must be in [1, 127], got " +
              std::to_string(n_replicates));
        }
        return sweep_detail::kCrnSharedBit |
               (static_cast<uint64_t>(n_replicates) << 56) |
               (base_seed & 0x00FFFFFFFFFFFFFFull);
      },
      nb::arg("base_seed"), nb::arg("n_replicates") = 1);

  nb::object gpu_warn_cls;
  {
    PyObject *raw_warn = PyErr_NewException(
        "tvb.simulator.backend.cpp._cpp.ir.TvbGpuAvailableWarning",
        PyExc_UserWarning, nullptr);
    if (raw_warn == nullptr) {
      throw nb::python_error();
    }
    gpu_warn_cls = nb::steal(raw_warn);
    m.attr("TvbGpuAvailableWarning") = gpu_warn_cls;
  }

  auto features_vec_to_py_dict =
      [](const std::vector<SweepFeatureOutput> &fvec) -> nb::dict {
    nb::dict out;
    for (const SweepFeatureOutput &fo : fvec) {
      std::vector<size_t> shape;
      shape.push_back(static_cast<size_t>(fo.n_sweep));
      if (fo.has_windows) {
        shape.push_back(static_cast<size_t>(fo.n_windows));
      }
      if (fo.is_stft_tokens) {
        shape.push_back(static_cast<size_t>(fo.n_tokens));
        shape.push_back(static_cast<size_t>(fo.d_tok));
      } else if (fo.is_psd_raw) {
        shape.push_back(static_cast<size_t>(fo.n_voi));
        shape.push_back(static_cast<size_t>(fo.n_space));
        shape.push_back(static_cast<size_t>(fo.n_modes));
        shape.push_back(static_cast<size_t>(fo.n_freq));
      } else if (fo.is_multi_component) {
        shape.push_back(static_cast<size_t>(fo.n_components));
        shape.push_back(static_cast<size_t>(fo.n_voi));
        shape.push_back(static_cast<size_t>(fo.n_space));
        shape.push_back(static_cast<size_t>(fo.n_modes));
      } else {
        shape.push_back(static_cast<size_t>(fo.n_voi));
        shape.push_back(static_cast<size_t>(fo.n_space));
        shape.push_back(static_cast<size_t>(fo.n_modes));
      }
      auto arr = make_owned_array<double>(shape);
      if (!fo.data.empty()) {
        std::memcpy(arr.data(), fo.data.data(), fo.data.size() * sizeof(double));
      }
      out[nb::str(fo.name.c_str())] = arr;
    }
    return out;
  };

  nb::class_<SweepResult>(m, "SweepResult")
      .def_ro("n_sweep", &SweepResult::n_sweep)
      .def_ro("n_completed", &SweepResult::n_completed)
      .def_ro("width", &SweepResult::width)
      .def_ro("device_used", &SweepResult::device_used)
      .def_ro("device_name", &SweepResult::device_name)
      .def_ro("gpu_batch_size", &SweepResult::gpu_batch_size)
      .def_ro("gpu_hybrid_feature_readback",
              &SweepResult::gpu_hybrid_feature_readback)
      .def_ro("warn_gpu_available", &SweepResult::warn_gpu_available)
      .def_ro("gpu_ds64", &SweepResult::gpu_ds64)
      .def_ro("available_gpu_name", &SweepResult::available_gpu_name)
      .def_prop_ro(
          "monitor_outputs",
          [](const SweepResult &r) {
            nb::list res;
            for (const SweepMonitorOutput &mo : r.monitor_outputs) {
              auto t_arr =
                  make_owned_array<double>({static_cast<size_t>(mo.n_emit)});
              if (!mo.times.empty()) {
                std::memcpy(t_arr.data(), mo.times.data(),
                            mo.times.size() * sizeof(double));
              }
              auto d_arr =
                  mo.retained
                      ? make_owned_array<float>(
                            {static_cast<size_t>(mo.n_sweep),
                             static_cast<size_t>(mo.n_emit),
                             static_cast<size_t>(mo.n_voi),
                             static_cast<size_t>(mo.n_space),
                             static_cast<size_t>(mo.n_modes)})
                      : make_owned_array<float>(
                            {size_t{0}, size_t{0},
                             static_cast<size_t>(mo.n_voi),
                             static_cast<size_t>(mo.n_space),
                             static_cast<size_t>(mo.n_modes)});
              if (!mo.data.empty()) {
                std::memcpy(d_arr.data(), mo.data.data(),
                            mo.data.size() * sizeof(float));
              }
              res.append(nb::make_tuple(t_arr, d_arr));
            }
            return res;
          })
      .def_prop_ro(
          "features",
          [features_vec_to_py_dict](const SweepResult &r) {
            return features_vec_to_py_dict(r.features);
          })
      .def_prop_ro("feature_freqs",
                   [](const SweepResult &r) -> nb::object {
                     auto arr =
                         make_owned_array<double>({r.feature_freqs.size()});
                     if (!r.feature_freqs.empty()) {
                       std::memcpy(arr.data(), r.feature_freqs.data(),
                                   r.feature_freqs.size() * sizeof(double));
                     }
                     return nb::cast(arr, nb::rv_policy::move);
                   })
      .def_prop_ro(
          "monitor_features",
          [features_vec_to_py_dict](const SweepResult &r) {
            nb::list res;
            for (const auto &mf : r.monitor_features) {
              res.append(features_vec_to_py_dict(mf));
            }
            return res;
          })
      .def_prop_ro("monitor_feature_freqs", [](const SweepResult &r) {
        nb::list res;
        for (const auto &ff : r.monitor_feature_freqs) {
          auto arr = make_owned_array<double>({ff.size()});
          if (!ff.empty()) {
            std::memcpy(arr.data(), ff.data(), ff.size() * sizeof(double));
          }
          res.append(arr);
        }
        return res;
      })
      .def_prop_ro("had_non_finite",
                   [](const SweepResult &r) -> nb::object {
                     auto arr = make_owned_array<bool>(
                         {r.had_non_finite.size()});
                     bool *dst = arr.data();
                     for (size_t i = 0; i < r.had_non_finite.size(); ++i) {
                       dst[i] = (r.had_non_finite[i] != 0u);
                     }
                     return nb::cast(arr, nb::rv_policy::move);
                   })
      .def_prop_ro("stft_token_shape",
                   [](const SweepResult &r) {
                     return nb::make_tuple(r.stft_token_shape.first,
                                           r.stft_token_shape.second);
                   })
      .def_prop_ro("monitor_stft_token_shapes", [](const SweepResult &r) {
        nb::list res;
        for (const auto &sh : r.monitor_stft_token_shapes) {
          res.append(nb::make_tuple(sh.first, sh.second));
        }
        return res;
      });

  nb::class_<SweepCheckpoint>(m, "SweepCheckpoint")
      .def_ro("n_sweep", &SweepCheckpoint::n_sweep)
      .def_ro("n_completed", &SweepCheckpoint::n_completed)
      .def_ro("network_hash", &SweepCheckpoint::network_hash)
      .def_ro("plan_hash", &SweepCheckpoint::plan_hash)
      .def_ro("config_hash", &SweepCheckpoint::config_hash)
      .def_ro("sweep_experiment_hash", &SweepCheckpoint::sweep_experiment_hash)
      .def("to_bytes",
           [](const SweepCheckpoint &ckpt) {
             auto raw = ckpt.to_bytes();
             return nb::bytes(raw.data(), raw.size());
           })
      .def_static(
          "from_bytes",
          [](const nb::bytes &data) {
            return SweepCheckpoint::from_bytes(
                reinterpret_cast<const uint8_t *>(data.data()), data.size());
          },
          nb::arg("data"));

  nb::class_<SweepRunner>(m, "SweepRunner")
      .def(
          "__init__",
          [gpu_warn_cls](SweepRunner *self,
                         std::shared_ptr<const CompiledNetwork> net,
                         std::shared_ptr<const MonitorPlan> plan,
                         SweepConfig cfg) {
            new (self)
                SweepRunner(std::move(net), std::move(plan), std::move(cfg));
            if (self->should_warn_gpu_available()) {
              PyObject *warn_cls = gpu_warn_cls.is_valid()
                                       ? gpu_warn_cls.ptr()
                                       : PyExc_UserWarning;
              const char *backend_label = "Vulkan";
              const char *device_hint = "vulkan";
              switch (self->available_gpu_kind()) {
                case SweepDeviceKind::Metal:
                  backend_label = "Metal";
                  device_hint = "metal";
                  break;
                case SweepDeviceKind::WebGPU:
                  backend_label = "WebGPU";
                  device_hint = "webgpu";
                  break;
                case SweepDeviceKind::Vulkan:
                case SweepDeviceKind::CpuOpenMP:
                default:
                  backend_label = "Vulkan";
                  device_hint = "vulkan";
                  break;
              }
              const std::string msg =
                  "Parameter sweep running on CPU ('cpu-openmp') by default, "
                  "while hardware GPU '" +
                  self->available_gpu_name() +
                  "' is available via " + backend_label + ". Pass device='" +
                  device_hint +
                  "' or device='auto' (or set TVB_SWEEP_DEVICE=auto) to run on "
                  "GPU, or device='cpu' to silence this warning.";
              if (PyErr_WarnEx(warn_cls, msg.c_str(), 2) < 0) {
                self->~SweepRunner();
                throw nb::python_error();
              }
            }
          },
          nb::arg("net"), nb::arg("plan") = nb::none(),
          nb::arg("config") = SweepConfig{})
      .def_prop_ro("config_hash", &SweepRunner::config_hash)
      .def_prop_ro("sweep_experiment_hash", &SweepRunner::sweep_experiment_hash)
      .def_prop_ro("device_used", &SweepRunner::device_used)
      .def_prop_ro("device_name", &SweepRunner::device_name)
      .def(
          "run",
          [](SweepRunner &self) -> SweepResult {
            auto check_sig = []() {
              nb::gil_scoped_acquire gil;
              if (PyErr_CheckSignals() != 0) {
                throw nb::python_error();
              }
            };
            nb::gil_scoped_release nogil;
            return self.run(check_sig);
          })
      .def(
          "run_groups",
          [](SweepRunner &self, int max_groups) -> int {
            auto check_sig = []() {
              nb::gil_scoped_acquire gil;
              if (PyErr_CheckSignals() != 0) {
                throw nb::python_error();
              }
            };
            nb::gil_scoped_release nogil;
            return self.run_groups(max_groups, check_sig);
          },
          nb::arg("max_groups") = 1)
      .def("reset", &SweepRunner::reset)
      .def("is_done", &SweepRunner::is_done)
      .def("result", &SweepRunner::result)
      .def("snapshot", &SweepRunner::snapshot)
      .def("restore", &SweepRunner::restore, nb::arg("ckpt"));

  m.def(
      "run_gpu_tape",
      [](const std::string &device,
         nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> static_words,
         nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> sim_init_words,
         nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> mf_init_words,
         nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> cmd_meta,
         nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> pc_words,
         uint32_t sim_total_words, uint32_t mf_total_words,
         uint32_t out_total_words, uint32_t flags_total_words) -> nb::dict {
        if (cmd_meta.size() % 4u != 0u) {
          throw std::invalid_argument(
              "cmd_meta total length must be divisible by 4");
        }
        const size_t n_cmds = cmd_meta.size() / 4u;
        if (n_cmds == 0u) {
          throw std::invalid_argument(
              "run_gpu_tape: cmd_meta must contain at least 1 command");
        }
        if (pc_words.size() !=
            tvb::checked_mul_size(n_cmds, size_t{16u}, "run_gpu_tape: pc")) {
          throw std::invalid_argument(
              "pc_words total length must equal n_cmds * 16");
        }
        const uint32_t *meta_chk = cmd_meta.data();
        for (size_t i = 0u; i < n_cmds; ++i) {
          const uint32_t pid = meta_chk[i * 4u + 0u];
          if (pid >= gpu_sweep::kNumDlPipelines) {
            throw std::invalid_argument(
                "run_gpu_tape: command pid out of range [0, 19]: " +
                std::to_string(pid));
          }
        }
        if (static_cast<size_t>(sim_total_words) < sim_init_words.size()) {
          throw std::invalid_argument(
              "run_gpu_tape: sim_total_words < len(sim_init_words)");
        }
        if (static_cast<size_t>(mf_total_words) < mf_init_words.size()) {
          throw std::invalid_argument(
              "run_gpu_tape: mf_total_words < len(mf_init_words)");
        }

        const auto to_vec =
            [](nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> a) {
              std::vector<uint32_t> out;
              if (a.size() > 0u) {
                out.assign(a.data(), a.data() + a.size());
              }
              return out;
            };
        std::vector<uint32_t> st_vec = to_vec(static_words);
        std::vector<uint32_t> sim_vec = to_vec(sim_init_words);
        std::vector<uint32_t> mf_vec = to_vec(mf_init_words);

        SweepBackendSupport sup;
        sup.vulkan_supported = tvb::dl_vk::has_all_dl_spv();
        if (!sup.vulkan_supported) {
          sup.vulkan_reason = "DL SPIR-V shaders unavailable";
        }
        sup.vulkan_probe_diag = gpu_detail::cached_vulkan_probe()->diagnostic;
        sup.metal_supported = tvb::dl_metal::has_all_dl_msl();
        if (!sup.metal_supported) {
#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
          sup.metal_reason = "DL Metal MSL shaders unavailable";
#else
          sup.metal_reason = "Apple Metal is only available on native macOS";
#endif
        }
        sup.webgpu_supported = tvb::ir::webgpu::is_webgpu_available();
        if (!sup.webgpu_supported) {
          sup.webgpu_reason = "WebGPU device unavailable";
        }
        sup.webgpu_probe_diag = tvb::ir::webgpu::probe_webgpu_diagnostic();

        const std::string eff_dev =
            device.empty() ? std::string("auto") : device;
        const std::vector<SweepDeviceInfo> devices = available_sweep_devices();
        const ResolvedSweepDevice resolved = resolve_sweep_device_from_list(
            devices, eff_dev, /*device_explicit_flag=*/true, sup);
        if (resolved.device.kind == SweepDeviceKind::CpuOpenMP) {
          throw std::runtime_error(
              "No GPU backend available for run_gpu_tape (device='" + eff_dev +
              "'); pass device='cpu' in dl.run_tape to use NumPy fallback.");
        }

        auto out_arr = tvb::make_owned_array<float>(
            {static_cast<size_t>(out_total_words)});
        float *out_ptr = out_arr.data();
        const uint32_t *meta_ptr = cmd_meta.data();
        const uint32_t *pc_ptr = pc_words.data();

        auto check_sig = []() {
          nb::gil_scoped_acquire gil;
          if (PyErr_CheckSignals() != 0) {
            throw nb::python_error();
          }
        };

        if (resolved.device.kind == SweepDeviceKind::WebGPU) {
          tvb::ir::webgpu::execute_webgpu_dl_tape(
              resolved, st_vec, sim_vec, mf_vec, meta_ptr, n_cmds, pc_ptr,
              sim_total_words, mf_total_words, out_total_words,
              flags_total_words, out_ptr, check_sig);
        } else {
          nb::gil_scoped_release nogil;
          if (resolved.device.kind == SweepDeviceKind::Metal) {
            tvb::ir::metal::execute_metal_dl_tape(
                resolved, st_vec, sim_vec, mf_vec, meta_ptr, n_cmds, pc_ptr,
                sim_total_words, mf_total_words, out_total_words,
                flags_total_words, out_ptr, check_sig);
          } else if (resolved.device.kind == SweepDeviceKind::Vulkan) {
            execute_vulkan_dl_tape(
                resolved, st_vec, sim_vec, mf_vec, meta_ptr, n_cmds, pc_ptr,
                sim_total_words, mf_total_words, out_total_words,
                flags_total_words, out_ptr, check_sig);
          }
        }

        nb::dict res;
        res["out"] = std::move(out_arr);
        res["device_used"] = resolved.device.id;
        res["device_name"] = resolved.device.name;
        return res;
      },
      nb::arg("device"), nb::arg("static_words"), nb::arg("sim_init_words"),
      nb::arg("mf_init_words"), nb::arg("cmd_meta"), nb::arg("pc_words"),
      nb::arg("sim_total_words"), nb::arg("mf_total_words"),
      nb::arg("out_total_words"), nb::arg("flags_total_words") = 16u);


#ifdef __EMSCRIPTEN__
  {
    auto &hooks = tvb::ir::webgpu::webgpu_runtime_hooks();
    static const uint32_t kDummyU32 = 0u;
    auto u32_view = [](const uint32_t *ptr, size_t n) {
      return nb::ndarray<nb::numpy, const uint32_t>(
          (ptr != nullptr && n > 0u) ? ptr : &kDummyU32, {n});
    };
    hooks.enumerate_devices = []() {
      nb::gil_scoped_acquire gil;
      auto mod = nb::module_::import_("tvb.simulator.backend.cpp.webgpu_runner");
      nb::list devs = nb::cast<nb::list>(mod.attr("probe_devices")());
      std::vector<tvb::ir::webgpu::WebGpuDeviceInfo> out;
      for (nb::handle item : devs) {
        nb::dict d = nb::borrow<nb::dict>(item);
        tvb::ir::webgpu::WebGpuDeviceInfo info;
        if (d.contains("ordinal")) info.ordinal = nb::cast<int>(d["ordinal"]);
        if (d.contains("name")) info.name = nb::cast<std::string>(d["name"]);
        if (d.contains("max_storage_buffer_binding_size")) {
          info.max_storage_buffer_binding_size =
              nb::cast<uint64_t>(d["max_storage_buffer_binding_size"]);
        }
        if (d.contains("max_buffer_size")) {
          info.max_buffer_size = nb::cast<uint64_t>(d["max_buffer_size"]);
        }
        if (d.contains("max_workgroup_count_x")) {
          info.max_workgroup_count_x =
              nb::cast<uint32_t>(d["max_workgroup_count_x"]);
        }
        out.push_back(std::move(info));
      }
      return out;
    };
    hooks.probe_diagnostic = []() {
      nb::gil_scoped_acquire gil;
      auto mod = nb::module_::import_("tvb.simulator.backend.cpp.webgpu_runner");
      nb::dict st = nb::cast<nb::dict>(mod.attr("probe_status")());
      if (st.contains("reason")) return nb::cast<std::string>(st["reason"]);
      return std::string{};
    };
    hooks.run_sweep_batch = [u32_view](
        const tvb::ir::gpu_sweep::GpuPreparedBatchPlan &bp, uint32_t *out_dst,
        uint32_t *flags_dst, uint32_t *mf_dst) {
      nb::gil_scoped_acquire gil;
      auto mod = nb::module_::import_("tvb.simulator.backend.cpp.webgpu_runner");
      nb::list py_chunks;
      for (const auto &ck : bp.chunks) {
        py_chunks.append(nb::make_tuple(
            u32_view(ck.cmd_meta.data(), ck.cmd_meta.size()),
            u32_view(ck.pc_words.data(), ck.pc_words.size())));
      }
      nb::dict res = nb::cast<nb::dict>(mod.attr("run_sweep_batch")(
          nb::arg("ubo_bytes") = u32_view(bp.ubo_words.data(), bp.ubo_words.size()),
          nb::arg("static_words") = u32_view(bp.static_words.data(), bp.static_words.size()),
          nb::arg("sim_init_words") = u32_view(bp.sim_init_words.data(), bp.sim_init_words.size()),
          nb::arg("mf_init_words") = u32_view(bp.mf_init_words.data(), bp.mf_init_words.size()),
          nb::arg("sim_total_words") = bp.sim_total_words,
          nb::arg("mf_total_words") = bp.mf_total_words,
          nb::arg("out_total_words") = bp.out_total_words,
          nb::arg("flags_total_words") = bp.flags_total_words,
          nb::arg("b_stride") = bp.b_stride,
          nb::arg("used_pids_mask") = bp.used_pids_mask,
          nb::arg("need_hybrid_host_mf_readback") = bp.need_hybrid_host_mf_readback,
          nb::arg("chunks") = py_chunks));
      if (out_dst && res.contains("out_words") && !res["out_words"].is_none()) {
        auto arr = nb::cast<nb::ndarray<nb::numpy, const uint32_t, nb::c_contig>>(res["out_words"]);
        if (arr.size() < bp.out_total_words) {
          throw std::runtime_error("webgpu run_sweep_batch: out_words truncated");
        }
        std::memcpy(out_dst, arr.data(), bp.out_total_words * sizeof(uint32_t));
      }
      if (flags_dst && res.contains("flags_words") && !res["flags_words"].is_none()) {
        auto arr = nb::cast<nb::ndarray<nb::numpy, const uint32_t, nb::c_contig>>(res["flags_words"]);
        if (arr.size() < bp.flags_total_words) {
          throw std::runtime_error("webgpu run_sweep_batch: flags_words truncated");
        }
        std::memcpy(flags_dst, arr.data(), bp.flags_total_words * sizeof(uint32_t));
      }
      if (mf_dst && bp.need_hybrid_host_mf_readback && res.contains("mf_words") && !res["mf_words"].is_none()) {
        auto arr = nb::cast<nb::ndarray<nb::numpy, const uint32_t, nb::c_contig>>(res["mf_words"]);
        if (arr.size() < bp.mf_total_words) {
          throw std::runtime_error("webgpu run_sweep_batch: mf_words truncated");
        }
        std::memcpy(mf_dst, arr.data(), bp.mf_total_words * sizeof(uint32_t));
      }
    };
  }
#endif
}

}  // namespace tvb::ir
