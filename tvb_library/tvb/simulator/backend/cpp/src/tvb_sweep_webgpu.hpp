// Synchronous browser WebGPU sweep backend bridge for TVB v2 IR parameter
// sweeps under Emscripten WASM32.
//
// Communicates with `tvb.simulator.backend.cpp.webgpu_runner` exclusively via
// nanobind (no inline JS macros, compatible with `-sSIDE_MODULE=2`). Outside Emscripten
// (or in pure-C++ targets without nanobind/Python), safely reports no WebGPU
// devices and throws a clear runtime_error on execution attempts.

#ifndef TVB_SWEEP_WEBGPU_BASE_HPP
#define TVB_SWEEP_WEBGPU_BASE_HPP 1

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "tvb_compiled_network.hpp"
#include "tvb_gpu_sweep_plan.hpp"

#if defined(__EMSCRIPTEN__) && __has_include(<nanobind/nanobind.h>) && \
    __has_include(<Python.h>)
#define TVB_WEBGPU_HAS_NB_BRIDGE 1
#include <Python.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#else
#define TVB_WEBGPU_HAS_NB_BRIDGE 0
#endif

namespace tvb::ir::webgpu {

struct WebGpuDeviceInfo {
  int ordinal = 0;
  std::string name;
  uint64_t max_storage_buffer_binding_size = 0u;
  uint64_t max_buffer_size = 0u;
  uint32_t max_workgroup_count_x = 65535u;
  bool is_software_rasterizer = false;
  std::string diagnostic;
};

inline std::vector<WebGpuDeviceInfo> enumerate_webgpu_devices() {
#if TVB_WEBGPU_HAS_NB_BRIDGE
  if (!Py_IsInitialized()) {
    return {};
  }
  namespace nb = ::nanobind;
  nb::gil_scoped_acquire gil;
  try {
    nb::module_ mod =
        nb::module_::import_("tvb.simulator.backend.cpp.webgpu_runner");
    nb::object raw = mod.attr("probe_devices")();
    if (raw.is_none()) {
      return {};
    }
    std::vector<WebGpuDeviceInfo> out;
    for (nb::handle item : raw) {
      nb::dict d = nb::borrow<nb::dict>(item);
      WebGpuDeviceInfo info;
      if (d.contains("ordinal") && !d["ordinal"].is_none()) {
        info.ordinal = nb::cast<int>(d["ordinal"]);
      }
      if (d.contains("name") && !d["name"].is_none()) {
        info.name = nb::cast<std::string>(d["name"]);
      }
      if (d.contains("max_storage_buffer_binding_size") &&
          !d["max_storage_buffer_binding_size"].is_none()) {
        info.max_storage_buffer_binding_size =
            nb::cast<uint64_t>(d["max_storage_buffer_binding_size"]);
      }
      if (d.contains("max_buffer_size") && !d["max_buffer_size"].is_none()) {
        info.max_buffer_size = nb::cast<uint64_t>(d["max_buffer_size"]);
      }
      if (d.contains("max_workgroup_count_x") &&
          !d["max_workgroup_count_x"].is_none()) {
        info.max_workgroup_count_x =
            nb::cast<uint32_t>(d["max_workgroup_count_x"]);
      }
      if (d.contains("is_software_rasterizer") &&
          !d["is_software_rasterizer"].is_none()) {
        info.is_software_rasterizer =
            nb::cast<bool>(d["is_software_rasterizer"]);
      }
      if (d.contains("diagnostic") && !d["diagnostic"].is_none()) {
        info.diagnostic = nb::cast<std::string>(d["diagnostic"]);
      }
      out.push_back(std::move(info));
    }
    return out;
  } catch (const std::exception &) {
    return {};
  }
#else
  return {};
#endif
}

inline bool is_webgpu_available() {
#if TVB_WEBGPU_HAS_NB_BRIDGE
  return !enumerate_webgpu_devices().empty();
#else
  return false;
#endif
}

inline std::string probe_webgpu_diagnostic() {
#if TVB_WEBGPU_HAS_NB_BRIDGE
  if (!Py_IsInitialized()) {
    return "Python interpreter not initialized";
  }
  namespace nb = ::nanobind;
  nb::gil_scoped_acquire gil;
  try {
    nb::module_ mod =
        nb::module_::import_("tvb.simulator.backend.cpp.webgpu_runner");
    nb::object st = mod.attr("probe_status")();
    if (nb::isinstance<nb::dict>(st)) {
      nb::dict d = nb::borrow<nb::dict>(st);
      if (d.contains("diagnostic") && !d["diagnostic"].is_none()) {
        return nb::cast<std::string>(d["diagnostic"]);
      }
    }
    return {};
  } catch (const std::exception &e) {
    return e.what();
  }
#else
  return "WebGPU is only available inside an Emscripten browser runtime";
#endif
}

inline bool webgpu_supports_network(const CompiledNetwork &net,
                                    std::string *reason_out = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (reason_out) *reason_out = msg;
    return false;
  };
  for (size_t s = 0; s < net.subnets.size(); ++s) {
    const auto &sn = net.subnets[s];
    if (sn.has_neural_ode) {
      return fail("subnet '" + sn.name +
                  "' uses a neural ODE (not supported on WebGPU sweep)");
    }
    if (sn.custom_kernel != nullptr) {
      return fail("subnet '" + sn.name +
                  "' uses a custom C++/Python kernel");
    }
    if (gpu_sweep::sweep_model_id_to_pid(sn.model_id) < 0) {
      return fail("no WGSL shader for model_id " +
                  std::to_string(sn.model_id) + " on subnet '" + sn.name +
                  "'");
    }
  }
  return true;
}

}  // namespace tvb::ir::webgpu

#endif  // TVB_SWEEP_WEBGPU_BASE_HPP

#if defined(TVB_SWEEP_HAS_PRECOMPUTED) && \
    !defined(TVB_SWEEP_WEBGPU_PRECOMPUTED_HPP)
#define TVB_SWEEP_WEBGPU_PRECOMPUTED_HPP 1

#include <cstring>
#include <functional>
#include <stdexcept>

#include "tvb_gpu_device.hpp"

namespace tvb::ir::webgpu {

inline bool webgpu_supports_sweep(const CompiledNetwork &net,
                                  const SweepConfig & /*cfg*/,
                                  std::string *reason_out = nullptr) {
  return webgpu_supports_network(net, reason_out);
}

#if TVB_WEBGPU_HAS_NB_BRIDGE
namespace detail {

inline ::nanobind::object make_owned_u32_ndarray(
    const std::vector<uint32_t> &vec) {
  namespace nb = ::nanobind;
  auto *copy = new std::vector<uint32_t>(vec);
  nb::capsule owner(copy, [](void *p) noexcept {
    delete static_cast<std::vector<uint32_t> *>(p);
  });
  const size_t shape[1] = {copy->size()};
  return nb::cast(
      nb::ndarray<nb::numpy, const uint32_t, nb::ndim<1>>(
          copy->data(), 1u, shape, owner),
      nb::rv_policy::move);
}

inline void copy_u32_buffer(::nanobind::handle obj, uint32_t *dst,
                            size_t expected_words, const char *label) {
  namespace nb = ::nanobind;
  if (expected_words == 0u || dst == nullptr) {
    return;
  }
  if (obj.is_none()) {
    throw std::runtime_error(
        std::string("webgpu_runner returned None for ") + label);
  }
  {
    nb::ndarray<const uint32_t, nb::c_contig, nb::device::cpu> arr;
    if (nb::try_cast(obj, arr, /*convert=*/false)) {
      if (arr.size() < expected_words) {
        throw std::runtime_error(
            std::string("webgpu_runner returned short ") + label +
            " buffer");
      }
      std::memcpy(dst, arr.data(), expected_words * sizeof(uint32_t));
      return;
    }
  }
  Py_buffer view{};
  if (PyObject_GetBuffer(obj.ptr(), &view, PyBUF_SIMPLE) == 0) {
    const size_t need_bytes = expected_words * sizeof(uint32_t);
    const bool ok = (view.buf != nullptr) && (view.len >= 0) &&
                    (static_cast<size_t>(view.len) >= need_bytes);
    if (ok) {
      std::memcpy(dst, view.buf, need_bytes);
    }
    PyBuffer_Release(&view);
    if (!ok) {
      throw std::runtime_error(
          std::string("webgpu_runner returned short or null ") + label +
          " byte buffer");
    }
    return;
  }
  PyErr_Clear();
  throw std::runtime_error(
      std::string("webgpu_runner returned unsupported ") + label +
      " buffer type");
}

inline ::nanobind::object require_dict_field(::nanobind::handle res_obj,
                                             const char *key,
                                             const char *fn_name) {
  namespace nb = ::nanobind;
  if (!nb::isinstance<nb::dict>(res_obj)) {
    throw std::runtime_error(std::string(fn_name) + " must return a dict");
  }
  nb::dict d = nb::borrow<nb::dict>(res_obj);
  if (!d.contains(key)) {
    throw std::runtime_error(std::string(fn_name) + " result missing key '" +
                             key + "'");
  }
  return nb::borrow<nb::object>(d[key]);
}

}  // namespace detail
#endif  // TVB_WEBGPU_HAS_NB_BRIDGE

inline void execute_webgpu_groups(
    const CompiledNetwork &net, const MonitorPlan &plan, const SweepConfig &cfg,
    const sweep_detail::SweepPrecomputed &pre,
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<size_t> &groups_to_run,
    std::vector<uint8_t> &completed_groups, SweepResult &result,
    const std::function<void()> &check_interrupt_cb) {
  if (groups_to_run.empty()) {
    return;
  }

#if !TVB_WEBGPU_HAS_NB_BRIDGE
  (void)net;
  (void)plan;
  (void)cfg;
  (void)pre;
  (void)resolved_dev;
  (void)completed_groups;
  (void)result;
  (void)check_interrupt_cb;
  throw std::runtime_error(
      "WebGPU sweep backend is only available inside an Emscripten browser runtime");
#else
  if (!Py_IsInitialized()) {
    throw std::runtime_error(
        "WebGPU sweep backend requires an initialized Python interpreter");
  }

  uint64_t max_ssbo = resolved_dev.device.max_storage_buffer_range;
  uint64_t max_alloc = resolved_dev.device.max_memory_alloc_size;
  uint64_t dev_local = resolved_dev.device.device_local_bytes;
  uint32_t max_wg_x = resolved_dev.device.max_workgroup_count[0];
  if (max_ssbo == 0u || max_alloc == 0u) {
    const auto devs = enumerate_webgpu_devices();
    for (const auto &wd : devs) {
      if (resolved_dev.device.device_index < 0 ||
          wd.ordinal == resolved_dev.device.device_index) {
        if (max_ssbo == 0u) max_ssbo = wd.max_storage_buffer_binding_size;
        if (max_alloc == 0u) max_alloc = wd.max_buffer_size;
        if (max_wg_x == 0u) max_wg_x = wd.max_workgroup_count_x;
        break;
      }
    }
  }
  if (max_ssbo == 0u) max_ssbo = 128ull * 1024ull * 1024ull;
  if (max_alloc == 0u) max_alloc = max_ssbo;
  if (dev_local == 0u) dev_local = max_alloc;
  if (max_wg_x == 0u) max_wg_x = 65535u;

  gpu_sweep::execute_gpu_groups_with_runner(
      net, plan, cfg, pre, max_ssbo, max_alloc, dev_local, max_wg_x,
      groups_to_run, completed_groups, result, check_interrupt_cb,
      [](const gpu_sweep::ArenaPlan & /*ap*/,
         const gpu_sweep::GpuPreparedBatchPlan &bp, uint32_t *out_dst,
         uint32_t *flags_dst, uint32_t *mf_dst) {
        namespace nb = ::nanobind;
        nb::gil_scoped_acquire gil;

        nb::module_ runner_mod =
            nb::module_::import_("tvb.simulator.backend.cpp.webgpu_runner");

        nb::object ubo_mv = detail::make_owned_u32_ndarray(bp.ubo_words);
        nb::object static_mv = detail::make_owned_u32_ndarray(bp.static_words);
        nb::object sim_init_mv =
            detail::make_owned_u32_ndarray(bp.sim_init_words);
        nb::object mf_init_mv = detail::make_owned_u32_ndarray(bp.mf_init_words);

        nb::list chunks_py;
        for (const auto &ch : bp.chunks) {
          nb::object meta_mv = detail::make_owned_u32_ndarray(ch.cmd_meta);
          nb::object pc_mv = detail::make_owned_u32_ndarray(ch.pc_words);
          chunks_py.append(nb::make_tuple(std::move(meta_mv), std::move(pc_mv)));
        }

        nb::object res_obj = runner_mod.attr("run_sweep_batch")(
            nb::arg("ubo_bytes") = std::move(ubo_mv),
            nb::arg("static_words") = std::move(static_mv),
            nb::arg("sim_init_words") = std::move(sim_init_mv),
            nb::arg("mf_init_words") = std::move(mf_init_mv),
            nb::arg("sim_total_words") = bp.sim_total_words,
            nb::arg("mf_total_words") = bp.mf_total_words,
            nb::arg("out_total_words") = bp.out_total_words,
            nb::arg("flags_total_words") = bp.flags_total_words,
            nb::arg("b_stride") = bp.b_stride,
            nb::arg("used_pids_mask") = bp.used_pids_mask,
            nb::arg("need_hybrid_host_mf_readback") =
                bp.need_hybrid_host_mf_readback,
            nb::arg("chunks") = std::move(chunks_py));

        detail::copy_u32_buffer(
            detail::require_dict_field(res_obj, "out_words",
                                       "webgpu_runner.run_sweep_batch"),
            out_dst, bp.out_total_words, "out_words");
        detail::copy_u32_buffer(
            detail::require_dict_field(res_obj, "flags_words",
                                       "webgpu_runner.run_sweep_batch"),
            flags_dst, bp.flags_total_words, "flags_words");
        if (bp.need_hybrid_host_mf_readback && mf_dst != nullptr) {
          detail::copy_u32_buffer(
              detail::require_dict_field(res_obj, "mf_words",
                                         "webgpu_runner.run_sweep_batch"),
              mf_dst, bp.mf_total_words, "mf_words");
        }
      },
      /*override_b_cap=*/0u,
      /*prebuilt_ap=*/nullptr);
#endif
}

inline void execute_webgpu_dl_tape(
    const ResolvedSweepDevice &resolved_dev,
    const std::vector<uint32_t> &static_words,
    const std::vector<uint32_t> &sim_init_words,
    const std::vector<uint32_t> &mf_init_words, const uint32_t *cmd_meta_ptr,
    size_t n_cmds, const uint32_t *pc_words_ptr, uint32_t sim_total_words,
    uint32_t mf_total_words, uint32_t out_total_words,
    uint32_t flags_total_words, float *out_dst,
    const std::function<void()> & /*check_interrupt_cb*/ = {}) {
#if !TVB_WEBGPU_HAS_NB_BRIDGE
  (void)resolved_dev;
  (void)static_words;
  (void)sim_init_words;
  (void)mf_init_words;
  (void)cmd_meta_ptr;
  (void)n_cmds;
  (void)pc_words_ptr;
  (void)sim_total_words;
  (void)mf_total_words;
  (void)out_total_words;
  (void)flags_total_words;
  (void)out_dst;
  throw std::runtime_error(
      "WebGPU DL tape backend is only available inside an Emscripten browser runtime");
#else
  if (!Py_IsInitialized()) {
    throw std::runtime_error(
        "WebGPU DL tape backend requires an initialized Python interpreter");
  }
  uint32_t max_wg_x = resolved_dev.device.max_workgroup_count[0];
  if (max_wg_x == 0u) {
    max_wg_x = 65535u;
  }

  gpu_sweep::GpuPreparedBatchPlan bp;
  (void)gpu_sweep::build_dl_tape_batch_plan(
      static_words, sim_init_words, mf_init_words, cmd_meta_ptr, n_cmds,
      pc_words_ptr, sim_total_words, mf_total_words, out_total_words,
      flags_total_words, max_wg_x, /*insert_barriers=*/false, bp);

  if (bp.chunks.empty()) {
    if (out_dst != nullptr && out_total_words > 0u) {
      std::fill_n(out_dst, out_total_words, 0.0f);
    }
    return;
  }

  namespace nb = ::nanobind;
  nb::gil_scoped_acquire gil;
  nb::module_ runner_mod =
      nb::module_::import_("tvb.simulator.backend.cpp.webgpu_runner");

  nb::object static_mv = detail::make_owned_u32_ndarray(bp.static_words);
  nb::object sim_init_mv = detail::make_owned_u32_ndarray(bp.sim_init_words);
  nb::object mf_init_mv = detail::make_owned_u32_ndarray(bp.mf_init_words);
  nb::object ubo_mv = detail::make_owned_u32_ndarray(bp.ubo_words);

  nb::list chunks_py;
  for (const auto &ch : bp.chunks) {
    nb::object meta_mv = detail::make_owned_u32_ndarray(ch.cmd_meta);
    nb::object pc_mv = detail::make_owned_u32_ndarray(ch.pc_words);
    chunks_py.append(nb::make_tuple(std::move(meta_mv), std::move(pc_mv)));
  }

  nb::object res_obj = runner_mod.attr("run_dl_tape_batch")(
      nb::arg("shaders") = nb::none(),
      nb::arg("static_words") = std::move(static_mv),
      nb::arg("sim_init_words") = std::move(sim_init_mv),
      nb::arg("mf_init_words") = std::move(mf_init_mv),
      nb::arg("ubo_bytes") = std::move(ubo_mv),
      nb::arg("sim_total_words") = bp.sim_total_words,
      nb::arg("mf_total_words") = bp.mf_total_words,
      nb::arg("out_total_words") = bp.out_total_words,
      nb::arg("flags_total_words") = bp.flags_total_words,
      nb::arg("chunks") = std::move(chunks_py),
      nb::arg("meta_stride") = 4,
      nb::arg("pc_words_per_cmd") = 16,
      nb::arg("need_mf_readback") = false);

  if (out_dst != nullptr && out_total_words > 0u) {
    std::vector<uint32_t> out_words(out_total_words, 0u);
    detail::copy_u32_buffer(
        detail::require_dict_field(res_obj, "out_words",
                                   "webgpu_runner.run_dl_tape_batch"),
        out_words.data(), out_total_words, "out_words");
    std::memcpy(out_dst, out_words.data(),
                static_cast<size_t>(out_total_words) * sizeof(float));
  }
#endif
}

}  // namespace tvb::ir::webgpu

#endif  // TVB_SWEEP_HAS_PRECOMPUTED && !TVB_SWEEP_WEBGPU_PRECOMPUTED_HPP
