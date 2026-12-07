// Standalone Nanobind extension `_cpp_train` for TVB Differentiable Brain-IR.
// Targets `cpu-openmp` (OpenMP SIMD + L3-cache-resident), `vulkan` (dlopen + SPIR-V),
// and `metal` (macOS Apple Metal compute shaders).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tvb_trn_ir.hpp"
#include "tvb_trn_cpu_omp.hpp"
#include "tvb_trn_metal.hpp"
#include "tvb_trn_vulkan.hpp"

namespace nb = nanobind;

namespace tvb::trn {
namespace {

inline size_t checked_mul_sz(size_t a, size_t b, const char *ctx) {
  if (b != 0u && a > std::numeric_limits<size_t>::max() / b) {
    throw std::overflow_error(std::string(ctx) + ": size_t multiplication overflow");
  }
  return a * b;
}

inline size_t checked_prod_sz(std::initializer_list<size_t> dims, const char *ctx) {
  size_t out = 1u;
  for (size_t d : dims) {
    out = checked_mul_sz(out, d, ctx);
  }
  return out;
}

template <typename ArrT>
void require_shape(const ArrT &arr, std::initializer_list<size_t> dims, const char *msg) {
  if (arr.ndim() != dims.size()) {
    throw std::invalid_argument(msg);
  }
  size_t d = 0u;
  for (size_t exp_dim : dims) {
    if (arr.shape(d) != exp_dim) {
      throw std::invalid_argument(msg);
    }
    ++d;
  }
}

template <typename T>
nb::ndarray<nb::numpy, T> make_ndarray(const std::vector<size_t> &shape,
                                       const std::vector<T> &data) {
  size_t expected = 1u;
  for (size_t s : shape) expected = checked_mul_sz(expected, s, "make_ndarray");
  if (expected != data.size()) {
    throw std::runtime_error("make_ndarray: size mismatch");
  }
  T *buf = new T[std::max<size_t>(1u, expected)]();
  if (expected > 0u) {
    std::memcpy(buf, data.data(), expected * sizeof(T));
  }
  nb::capsule owner(buf, [](void *p) noexcept { delete[] static_cast<T *>(p); });
  return nb::ndarray<nb::numpy, T>(buf, shape.size(), shape.data(), owner);
}

template <typename SrcT, typename DstT = SrcT>
std::vector<DstT> copy_ndarray_c(
    const nb::ndarray<const SrcT, nb::device::cpu> &arr) {
  const size_t ndim = arr.ndim();
  const size_t total = arr.size();
  std::vector<DstT> out(total);
  if (total == 0u) return out;
  const SrcT *base = arr.data();
  if (ndim == 0u) {
    out[0] = static_cast<DstT>(*base);
    return out;
  }
  const int64_t *strides = arr.stride_ptr();
  if (!strides) {
    for (size_t i = 0; i < total; ++i) out[i] = static_cast<DstT>(base[i]);
    return out;
  }
  bool is_c = true;
  int64_t expected_stride = 1;
  for (size_t d = ndim; d-- > 0;) {
    if (arr.shape(d) > 1 && strides[d] != expected_stride) {
      is_c = false;
      break;
    }
    expected_stride *= static_cast<int64_t>(arr.shape(d));
  }
  if (is_c) {
    for (size_t i = 0; i < total; ++i) out[i] = static_cast<DstT>(base[i]);
    return out;
  }
  std::vector<size_t> idx(ndim, 0);
  for (size_t flat = 0; flat < total; ++flat) {
    int64_t elem_off = 0;
    for (size_t d = 0; d < ndim; ++d) {
      elem_off += static_cast<int64_t>(idx[d]) * strides[d];
    }
    out[flat] = static_cast<DstT>(base[elem_off]);
    for (size_t d = ndim; d-- > 0;) {
      if (++idx[d] < arr.shape(d)) break;
      idx[d] = 0;
    }
  }
  return out;
}

nb::list py_list_devices() {
  auto devs = enumerate_devices();
  nb::list out;
  for (const auto &d : devs) {
    nb::dict rec;
    rec["index"] = d.index;
    rec["name"] = d.name;
    rec["description"] = d.description;
    rec["backend"] = d.backend;
    rec["kind"] = d.kind;
    rec["mem_free"] = d.mem_free;
    rec["mem_total"] = d.mem_total;
    rec["is_software_rasterizer"] = d.is_software_rasterizer;
    out.append(std::move(rec));
  }
  return out;
}

nb::dict py_verify_ir_ops(const std::string &backend = "auto", int n_threads = 0) {
  auto [fam, ord] = parse_backend_spec(backend);

  IrOpsVerifyResult res;
  std::string dev_name = "CPU";
  {
    nb::gil_scoped_release nogil;
    if (fam == "vulkan") {
      res = verify_ir_ops_vulkan(ord);
    } else if (fam == "metal") {
      res = verify_ir_ops_metal(ord);
    } else {
      res = verify_ir_ops_cpu_omp(n_threads);
    }
    if (!res.dev_name.empty()) dev_name = res.dev_name;
  }
  const float max_all = std::max({res.max_add_err, res.max_mul_err, res.max_tanh_err,
                                  res.max_silu_err, res.max_ln_err, res.max_matmul_err});
  nb::dict out;
  out["backend"] = fam;
  out["device_name"] = dev_name;
  out["max_add_err"] = res.max_add_err;
  out["max_mul_err"] = res.max_mul_err;
  out["max_tanh_err"] = res.max_tanh_err;
  out["max_silu_err"] = res.max_silu_err;
  out["max_ln_err"] = res.max_ln_err;
  out["max_matmul_err"] = res.max_matmul_err;
  out["max_err"] = max_all;
  return out;
}

nb::dict py_benchmark_ct_mhsa_scan(
    const std::string &backend = "auto",
    int batch_size = 16,
    int n_regions = 38,
    int n_heads = 2,
    int d_k = 32,
    int d_v = 32,
    int n_steps = 10,
    int act_kind = 0,
    bool delta_rule = true,
    bool norm_kq = true,
    int warmup = 2,
    int iters = 5,
    int n_threads = 0,
    bool check_parity = true) {
  if (n_steps < 1 || batch_size < 1 || n_regions < 1 || n_heads < 1 ||
      d_k < 1 || d_k > 64 || d_v < 1 || d_v > 64 ||
      act_kind < 0 || act_kind > 3 || warmup < 0 || iters < 1) {
    throw std::invalid_argument(
        "benchmark_ct_mhsa_scan: invalid dimensions/parameters (require n_steps,batch_size,n_regions,n_heads >= 1, 1 <= d_k,d_v <= 64, 0 <= act_kind <= 3, warmup >= 0, iters >= 1)");
  }
  auto [fam, ord] = parse_backend_spec(backend);

  const int K = n_steps, B = batch_size, N = n_regions, H = n_heads, dk = d_k, dv = d_v;
  const size_t qk_sz = checked_prod_sz({size_t(K), size_t(B), size_t(N), size_t(H), size_t(dk)}, "benchmark_ct_mhsa_scan: qk_sz");
  const size_t v_sz = checked_prod_sz({size_t(K), size_t(B), size_t(N), size_t(H), size_t(dv)}, "benchmark_ct_mhsa_scan: v_sz");
  const size_t m_sz = checked_prod_sz({size_t(B), size_t(N), size_t(H), size_t(dv), size_t(dk)}, "benchmark_ct_mhsa_scan: m_sz");
  const size_t s_sz = checked_prod_sz({size_t(K), size_t(B), size_t(N), size_t(H)}, "benchmark_ct_mhsa_scan: s_sz");

  std::vector<float> k_in(qk_sz), q_in(qk_sz), v_in(v_sz), do_all(v_sz), M0(m_sz);
  std::vector<float> A_hdk(checked_prod_sz({size_t(H), size_t(dk), size_t(dk)}, "benchmark_ct_mhsa_scan: A_hdk"), 0.0f);
  std::vector<float> lam(N, 0.40f), leak(N, 0.05f);

  std::vector<float> o_out(v_sz), s_out(s_sz), M_last(m_sz);
  std::vector<float> dk_in(qk_sz), dq_in(qk_sz), dv_in(v_sz), dM0(m_sz);

  double fwd_ms = 0.0, bwd_ms = 0.0;
  float fwd_max_err = 0.0f, grad_max_err = 0.0f;
  double grad_cos_sim = 1.0;
  std::string dev_name = "CPU";
  std::string dev_desc = detect_cpu_brand();
  bool is_sw = false;

  {
    nb::gil_scoped_release nogil;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> u(-0.6f, 0.6f);
    for (float &x : k_in) x = u(rng);
    for (float &x : q_in) x = u(rng);
    for (float &x : v_in) x = u(rng);
    for (float &x : do_all) x = u(rng);
    for (float &x : M0) x = u(rng);
    for (int h = 0; h < H; ++h) {
      for (int i = 0; i < dk; ++i) A_hdk[(static_cast<size_t>(h) * dk + i) * dk + i] = 1.0f;
    }

    if (fam == "vulkan") {
      benchmark_scan_vulkan(
          K, B, N, H, dk, dv, act_kind, delta_rule, norm_kq,
          k_in.data(), q_in.data(), v_in.data(), A_hdk.data(), lam.data(), leak.data(), M0.data(),
          do_all.data(), nullptr,
          o_out.data(), s_out.data(), M_last.data(),
          dk_in.data(), dq_in.data(), dv_in.data(), dM0.data(),
          &fwd_ms, &bwd_ms, warmup, iters, ord, &dev_name, &dev_desc, &is_sw);
    } else if (fam == "metal") {
      benchmark_scan_metal(
          K, B, N, H, dk, dv, act_kind, delta_rule, norm_kq,
          k_in.data(), q_in.data(), v_in.data(), A_hdk.data(), lam.data(), leak.data(), M0.data(),
          do_all.data(), nullptr,
          o_out.data(), s_out.data(), M_last.data(),
          dk_in.data(), dq_in.data(), dv_in.data(), dM0.data(),
          &fwd_ms, &bwd_ms, warmup, iters, ord, &dev_name, &dev_desc);
      is_sw = false;
    } else {
      dev_name = "CPU";
      benchmark_scan_cpu_omp(
          K, B, N, H, dk, dv, act_kind, delta_rule, norm_kq,
          k_in.data(), q_in.data(), v_in.data(), A_hdk.data(), lam.data(), leak.data(), M0.data(),
          do_all.data(), nullptr,
          o_out.data(), s_out.data(), M_last.data(),
          dk_in.data(), dq_in.data(), dv_in.data(), dM0.data(),
          &fwd_ms, &bwd_ms, warmup, iters, n_threads);
    }

    if (check_parity) {
      std::vector<float> o_ref(v_sz), s_ref(s_sz), Ml_ref(m_sz);
      std::vector<float> dk_ref(qk_sz), dq_ref(qk_sz), dv_ref(v_sz), dM0_ref(m_sz);
      double rf = 0.0, rb = 0.0;
      benchmark_scan_cpu_omp(
          K, B, N, H, dk, dv, act_kind, delta_rule, norm_kq,
          k_in.data(), q_in.data(), v_in.data(), A_hdk.data(), lam.data(), leak.data(), M0.data(),
          do_all.data(), nullptr,
          o_ref.data(), s_ref.data(), Ml_ref.data(),
          dk_ref.data(), dq_ref.data(), dv_ref.data(), dM0_ref.data(),
          &rf, &rb, 0, 1, 1);

      for (size_t i = 0; i < o_out.size(); ++i)
        fwd_max_err = std::max(fwd_max_err, std::abs(o_out[i] - o_ref[i]));
      for (size_t i = 0; i < s_out.size(); ++i)
        fwd_max_err = std::max(fwd_max_err, std::abs(s_out[i] - s_ref[i]));
      for (size_t i = 0; i < M_last.size(); ++i)
        fwd_max_err = std::max(fwd_max_err, std::abs(M_last[i] - Ml_ref[i]));

      double dot = 0.0, na = 0.0, nb = 0.0;
      auto acc_cmp = [&](const std::vector<float> &a, const std::vector<float> &b) {
        for (size_t i = 0; i < a.size(); ++i) {
          grad_max_err = std::max(grad_max_err, std::abs(a[i] - b[i]));
          dot += static_cast<double>(a[i]) * b[i];
          na += static_cast<double>(a[i]) * a[i];
          nb += static_cast<double>(b[i]) * b[i];
        }
      };
      acc_cmp(dk_in, dk_ref);
      acc_cmp(dq_in, dq_ref);
      acc_cmp(dv_in, dv_ref);
      acc_cmp(dM0, dM0_ref);
      grad_cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-18);
    }
  }

  nb::dict res;
  res["backend"] = fam;
  res["device_name"] = dev_name;
  res["device_desc"] = dev_desc;
  res["is_software_rasterizer"] = is_sw;
  res["batch_size"] = B;
  res["n_regions"] = N;
  res["n_heads"] = H;
  res["d_k"] = dk;
  res["d_v"] = dv;
  res["n_steps"] = K;
  res["fwd_ms"] = fwd_ms;
  res["bwd_ms"] = bwd_ms;
  res["fwd_bwd_total_ms"] = fwd_ms + bwd_ms;
  res["fwd_max_abs_err"] = fwd_max_err;
  res["grad_max_abs_err"] = grad_max_err;
  res["grad_cos_sim"] = grad_cos_sim;
  return res;
}

class PyCtMhsaIrSession {
 public:
  PyCtMhsaIrSession(
      const std::string &backend,
      int n_nodes,
      int n_heads,
      int d_k,
      int d_v,
      int d_model,
      int batch_size,
      int horizon,
      int act_kind,
      bool delta_rule,
      bool norm_kq,
      bool use_block_residual,
      bool use_ln,
      bool per_region_weights,
      float input_sat,
      float proj_scale,
      const nb::ndarray<const float, nb::device::cpu> &lam,
      const nb::ndarray<const float, nb::device::cpu> &leak,
      const nb::ndarray<const float, nb::device::cpu> &derived_data,
      const nb::ndarray<const float, nb::device::cpu> &csr_weights,
      const nb::ndarray<const int32_t, nb::device::cpu> &csr_indices,
      const nb::ndarray<const int32_t, nb::device::cpu> &csr_indptr,
      const nb::ndarray<const int32_t, nb::device::cpu> &csr_idelays,
      int n_threads = 0) {
    if (n_nodes < 1 || n_heads < 1 || d_k < 1 || d_v < 1 || d_model < 1 ||
        batch_size < 1 || horizon < 1 || act_kind < 0 || act_kind > 3 ||
        !std::isfinite(input_sat) || !std::isfinite(proj_scale)) {
      throw std::invalid_argument(
          "CtMhsaIrSession: invalid dimensions/parameters (require positive sizes, 0 <= act_kind <= 3, finite input_sat/proj_scale)");
    }
    CtMhsaIrConfig cfg;
    cfg.n_nodes = n_nodes;
    cfg.n_heads = n_heads;
    cfg.d_k = d_k;
    cfg.d_v = d_v;
    cfg.d_model = d_model;
    cfg.batch_size = batch_size;
    cfg.horizon = horizon;
    cfg.act_kind = act_kind;
    cfg.delta_rule = delta_rule;
    cfg.norm_kq = norm_kq;
    cfg.use_block_residual = use_block_residual;
    cfg.use_ln = use_ln;
    cfg.per_region_weights = per_region_weights;
    cfg.input_sat = input_sat;
    cfg.proj_scale = proj_scale;
    cfg.lam = copy_ndarray_c<float>(lam);
    cfg.leak = copy_ndarray_c<float>(leak);

    auto der = copy_ndarray_c<float>(derived_data);
    auto cw = copy_ndarray_c<float>(csr_weights);
    auto ci = copy_ndarray_c<int32_t>(csr_indices);
    auto cp = copy_ndarray_c<int32_t>(csr_indptr);
    auto cd = copy_ndarray_c<int32_t>(csr_idelays);

    auto [fam, ord] = parse_backend_spec(backend);

    nb::gil_scoped_release nogil;
    if (fam == "vulkan") {
      sess_ = std::make_unique<VulkanCtMhsaSession>(cfg, der, cw, ci, cp, cd, ord);
    } else if (fam == "metal") {
      sess_ = create_metal_ct_mhsa_session(cfg, der, cw, ci, cp, cd, ord);
    } else {
      sess_ = std::make_unique<CpuOmpCtMhsaSession>(cfg, der, cw, ci, cp, cd, n_threads);
    }
  }

  std::string backend_family() const { return sess_->backend_family(); }
  std::string device_name() const { return sess_->device_name(); }
  std::string device_desc() const { return sess_->device_desc(); }
  bool primary_is_cpu() const { return sess_->primary_is_cpu(); }
  int last_fallback_nodes() const { return sess_->last_fallback_nodes(); }

  void reset(
      nb::object projection_weights = nb::none(),
      nb::object y_init = nb::none(),
      nb::object m_init = nb::none()) {
    std::vector<float> pw, yi, mi;
    const std::vector<float> *p_pw = nullptr, *p_yi = nullptr, *p_mi = nullptr;
    if (!projection_weights.is_none()) {
      pw = copy_ndarray_c<float>(nb::cast<nb::ndarray<const float, nb::device::cpu>>(projection_weights));
      p_pw = &pw;
    }
    if (!y_init.is_none()) {
      auto arr = nb::cast<nb::ndarray<const float, nb::device::cpu>>(y_init);
      const auto &c = sess_->config();
      const size_t b_s = static_cast<size_t>(c.batch_size);
      const size_t n_s = static_cast<size_t>(c.n_nodes);
      const size_t d_s = static_cast<size_t>(c.d_model);
      const size_t nd = checked_mul_sz(n_s, d_s, "CtMhsaIrSession::reset: y_init");
      const size_t bnd = checked_mul_sz(b_s, nd, "CtMhsaIrSession::reset: y_init");
      const bool ok_nd = (arr.ndim() == 3 && arr.shape(0) == b_s && arr.shape(1) == n_s && arr.shape(2) == d_s) ||
                         (arr.ndim() == 2 && arr.shape(0) == n_s && arr.shape(1) == d_s) ||
                         (arr.ndim() == 1 && (arr.shape(0) == bnd || arr.shape(0) == nd));
      if (!ok_nd) {
        throw std::invalid_argument("CtMhsaIrSession::reset: y_init shape mismatch");
      }
      yi = copy_ndarray_c<float>(arr);
      p_yi = &yi;
    }
    if (!m_init.is_none()) {
      auto arr = nb::cast<nb::ndarray<const float, nb::device::cpu>>(m_init);
      const auto &c = sess_->config();
      const size_t b_s = static_cast<size_t>(c.batch_size);
      const size_t n_s = static_cast<size_t>(c.n_nodes);
      const size_t h_s = static_cast<size_t>(c.n_heads);
      const size_t dv_s = static_cast<size_t>(c.d_v);
      const size_t dk_s = static_cast<size_t>(c.d_k);
      const size_t nhvk = checked_prod_sz({n_s, h_s, dv_s, dk_s}, "CtMhsaIrSession::reset: m_init");
      const size_t bnhvk = checked_mul_sz(b_s, nhvk, "CtMhsaIrSession::reset: m_init");
      const bool ok_nd =
          (arr.ndim() == 5 && arr.shape(0) == b_s && arr.shape(1) == n_s && arr.shape(2) == h_s &&
           arr.shape(3) == dv_s && arr.shape(4) == dk_s) ||
          (arr.ndim() == 4 && arr.shape(0) == n_s && arr.shape(1) == h_s &&
           arr.shape(2) == dv_s && arr.shape(3) == dk_s) ||
          (arr.ndim() == 1 && (arr.shape(0) == bnhvk || arr.shape(0) == nhvk));
      if (!ok_nd) {
        throw std::invalid_argument("CtMhsaIrSession::reset: m_init shape mismatch");
      }
      mi = copy_ndarray_c<float>(arr);
      p_mi = &mi;
    }
    nb::gil_scoped_release nogil;
    sess_->reset(p_pw, p_yi, p_mi);
  }

  nb::tuple step(int n_steps, nb::object drive = nb::none()) {
    std::vector<float> drv;
    const float *drv_ptr = nullptr;
    if (!drive.is_none()) {
      auto arr = nb::cast<nb::ndarray<const float, nb::device::cpu>>(drive);
      const auto &c = sess_->config();
      const size_t b_s = static_cast<size_t>(c.batch_size);
      const size_t n_s = static_cast<size_t>(c.n_nodes);
      const size_t d_s = static_cast<size_t>(c.d_model);
      const size_t expected = checked_prod_sz({b_s, n_s, d_s}, "CtMhsaIrSession::step");
      const bool ok_shape = (arr.ndim() == 3 && arr.shape(0) == b_s && arr.shape(1) == n_s && arr.shape(2) == d_s) ||
                            (arr.ndim() == 1 && arr.shape(0) == expected);
      if (!ok_shape) {
        throw std::invalid_argument("CtMhsaIrSession::step: drive shape must be (B, N, D)");
      }
      drv = copy_ndarray_c<float>(arr);
      drv_ptr = drv.data();
    }
    std::vector<float> y_out, s_out;
    {
      nb::gil_scoped_release nogil;
      sess_->step(n_steps, drv_ptr, y_out, s_out);
    }
    const auto &c = sess_->config();
    return nb::make_tuple(
        make_ndarray<float>({static_cast<size_t>(c.batch_size), static_cast<size_t>(c.n_nodes), static_cast<size_t>(c.d_model)}, y_out),
        make_ndarray<float>({static_cast<size_t>(c.batch_size), static_cast<size_t>(c.n_nodes), static_cast<size_t>(c.n_heads)}, s_out));
  }

 private:
  std::unique_ptr<CtMhsaSessionBase> sess_;
};

class PyVisualSearchTrainer {
 public:
  PyVisualSearchTrainer(
      const VisualSearchConfig &cfg,
      const std::string &backend,
      const nb::ndarray<const float, nb::device::cpu> &c_anat,
      const nb::ndarray<const int32_t, nb::device::cpu> &lags,
      const nb::ndarray<const float, nb::device::cpu> &A_hdk,
      const nb::ndarray<const float, nb::device::cpu> &lam_n,
      const nb::ndarray<const float, nb::device::cpu> &leak_n,
      int n_threads = 0)
      : cfg_(cfg) {
    layout_.build(cfg_);
    auto ca_v = copy_ndarray_c<float>(c_anat);
    auto lg_v = copy_ndarray_c<int32_t>(lags);
    auto ah_v = copy_ndarray_c<float>(A_hdk);
    auto lm_v = copy_ndarray_c<float>(lam_n);
    auto lk_v = copy_ndarray_c<float>(leak_n);

    const size_t NN = static_cast<size_t>(cfg_.n_regions) * cfg_.n_regions;
    if (ca_v.size() != NN || lg_v.size() != NN) {
      throw std::invalid_argument("VisualSearchTrainer: c_anat and lags must have size N*N");
    }
    if (ah_v.size() != static_cast<size_t>(cfg_.n_heads) * cfg_.d_k * cfg_.d_k) {
      throw std::invalid_argument("VisualSearchTrainer: A_hdk size mismatch");
    }
    if (lm_v.size() != static_cast<size_t>(cfg_.n_regions) ||
        lk_v.size() != static_cast<size_t>(cfg_.n_regions)) {
      throw std::invalid_argument("VisualSearchTrainer: lam_n and leak_n must have size N");
    }

    auto [fam, ord] = parse_backend_spec(backend);

    nb::gil_scoped_release nogil;
    if (fam == "vulkan") {
      auto vk_tr = std::make_unique<VulkanVisualSearchTrainer>(
          cfg_, ca_v.data(), lg_v.data(), ah_v.data(), lm_v.data(), lk_v.data(), ord);
      dev_desc_ = vk_tr->raw_device_description();
      is_sw_ = vk_tr->is_software_device();
      tr_ = std::move(vk_tr);
    } else if (fam == "metal") {
      is_sw_ = false;
      tr_ = create_metal_visual_search_trainer(
          cfg_, ca_v.data(), lg_v.data(), ah_v.data(), lm_v.data(), lk_v.data(), ord, &dev_desc_);
    } else {
      dev_desc_ = detect_cpu_brand();
      is_sw_ = false;
      tr_ = std::make_unique<CpuOmpVisualSearchTrainer>(
          cfg_, ca_v.data(), lg_v.data(), ah_v.data(), lm_v.data(), lk_v.data(), n_threads);
    }
  }

  std::string backend_family() const { return tr_->backend_family(); }
  std::string device_name() const { return tr_->device_name(); }
  std::string device_desc() const { return dev_desc_; }
  bool is_software_device() const { return is_sw_; }

  void zero_moments() {
    nb::gil_scoped_release nogil;
    tr_->zero_moments();
  }

  void set_params(const nb::dict &pdict) {
    std::map<std::string, std::vector<float>> flat;
    for (auto item : pdict) {
      std::string key = nb::cast<std::string>(item.first);
      nb::ndarray<const float, nb::device::cpu> arr;
      if (nb::try_cast<nb::ndarray<const float, nb::device::cpu>>(item.second, arr)) {
        flat[key] = copy_ndarray_c<float>(arr);
      } else {
        flat[key] = nb::cast<std::vector<float>>(item.second);
      }
    }
    nb::gil_scoped_release nogil;
    tr_->set_params(flat);
  }

  nb::dict get_params() const {
    std::map<std::string, std::vector<float>> raw;
    {
      nb::gil_scoped_release nogil;
      raw = tr_->get_params();
    }
    nb::dict out;
    for (const auto &kv : raw) {
      out[kv.first.c_str()] = make_ndarray<float>({kv.second.size()}, kv.second);
    }
    return out;
  }

  void set_connectome_schedule(float prior_new_mean, float new_edge_scale) {
    if (!std::isfinite(prior_new_mean) || !std::isfinite(new_edge_scale) || new_edge_scale < 0.0f) {
      throw std::invalid_argument(
          "set_connectome_schedule: require finite prior_new_mean and finite non-negative new_edge_scale");
    }
    nb::gil_scoped_release nogil;
    tr_->set_connectome_schedule(prior_new_mean, new_edge_scale);
  }

  void set_lesion_mask(nb::object mask_n = nb::none()) {
    std::vector<float> mv;
    const float *ptr = nullptr;
    if (!mask_n.is_none()) {
      auto arr = nb::cast<nb::ndarray<const float, nb::device::cpu>>(mask_n);
      const size_t N_s = static_cast<size_t>(cfg_.n_regions);
      if (arr.ndim() != 1 || arr.shape(0) != N_s) {
        throw std::invalid_argument("set_lesion_mask: mask_n must have shape (n_regions,)");
      }
      mv = copy_ndarray_c<float>(arr);
      for (float v : mv) {
        if (!std::isfinite(v) || v < 0.0f || v > 1.0f) {
          throw std::invalid_argument("set_lesion_mask: entries must be finite and in [0, 1]");
        }
      }
      ptr = mv.data();
    }
    nb::gil_scoped_release nogil;
    tr_->set_lesion_mask(ptr);
  }

  void set_frozen_slots(const std::vector<std::string> &names) {
    nb::gil_scoped_release nogil;
    tr_->set_frozen_slots(names);
  }

  void zero_grad_accum() {
    nb::gil_scoped_release nogil;
    tr_->zero_grad_accum();
  }

  void add_param_grad(
      const std::string &name,
      const nb::ndarray<const float, nb::device::cpu> &grad,
      float scale = 1.0f) {
    if (!std::isfinite(scale)) {
      throw std::invalid_argument("add_param_grad: scale must be finite");
    }
    auto gv = copy_ndarray_c<float>(grad);
    nb::gil_scoped_release nogil;
    tr_->add_param_grad(name, gv.data(), gv.size(), scale);
  }

  float scale_and_commit_last_bwd(float scale = 1.0f, float max_norm = 0.0f) {
    if (!std::isfinite(scale) || !std::isfinite(max_norm) || max_norm < 0.0f) {
      throw std::invalid_argument("scale_and_commit_last_bwd: require finite scale and finite max_norm >= 0");
    }
    nb::gil_scoped_release nogil;
    return tr_->scale_and_commit_last_bwd(scale, max_norm);
  }

  float step_adam_from_accum(float lr, int adam_step) {
    if (adam_step < 1) {
      throw std::invalid_argument("step_adam_from_accum: adam_step must be >= 1");
    }
    if (!std::isfinite(lr) || lr < 0.0f) {
      throw std::invalid_argument("step_adam_from_accum: lr must be finite and >= 0");
    }
    nb::gil_scoped_release nogil;
    return tr_->step_adam_from_accum(lr, adam_step);
  }

  nb::dict get_accum_grads() const {
    std::map<std::string, std::vector<float>> raw;
    {
      nb::gil_scoped_release nogil;
      raw = tr_->get_accum_grads();
    }
    nb::dict out;
    for (const auto &kv : raw) {
      out[kv.first.c_str()] = make_ndarray<float>({kv.second.size()}, kv.second);
    }
    return out;
  }

  nb::tuple forward_segments(
      const nb::ndarray<const float, nb::device::cpu> &images_nb,
      const nb::ndarray<const int32_t, nb::device::cpu> &seg_img_idx,
      const nb::ndarray<const float, nb::device::cpu> &seg_pos,
      const nb::ndarray<const int32_t, nb::device::cpu> &seg_task_ids,
      const nb::ndarray<const float, nb::device::cpu> &seg_vis,
      const nb::ndarray<const float, nb::device::cpu> &seg_cue_scale,
      nb::object seg_K = nb::none(),
      nb::object eps_conn = nb::none(),
      nb::object cort_noise = nb::none(),
      bool want_traces = false) {
    last_fwd_valid_ = false;
    if (seg_img_idx.ndim() != 2 || seg_img_idx.shape(0) < 1u || seg_img_idx.shape(1) < 1u) {
      throw std::invalid_argument("forward_segments: seg_img_idx must be 2D (F, B) with F, B >= 1");
    }
    const size_t max_int_half = static_cast<size_t>(std::numeric_limits<int>::max() / 2);
    if (seg_img_idx.shape(0) > max_int_half || seg_img_idx.shape(1) > max_int_half) {
      throw std::overflow_error("forward_segments: F or B exceeds int range");
    }
    const size_t F_s = seg_img_idx.shape(0);
    const size_t B_s = seg_img_idx.shape(1);
    const int F = static_cast<int>(F_s);
    const int B = static_cast<int>(B_s);
    if (images_nb.ndim() != 4 ||
        images_nb.shape(0) > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        images_nb.shape(1) != static_cast<size_t>(cfg_.image_size) ||
        images_nb.shape(2) != static_cast<size_t>(cfg_.image_size) ||
        images_nb.shape(3) != 3u) {
      throw std::invalid_argument("forward_segments: images_nb must have shape (N, image_size, image_size, 3)");
    }
    const size_t GG_s = checked_mul_sz(static_cast<size_t>(cfg_.periph_grid), static_cast<size_t>(cfg_.periph_grid), "forward_segments: GG");
    const size_t N_s = static_cast<size_t>(cfg_.n_regions);
    const size_t D_s = static_cast<size_t>(cfg_.d_model);
    require_shape(seg_pos, {F_s, B_s, 2u}, "forward_segments: seg_pos must have shape (F, B, 2)");
    require_shape(seg_task_ids, {F_s, B_s}, "forward_segments: seg_task_ids must have shape (F, B)");
    require_shape(seg_vis, {F_s, B_s, GG_s}, "forward_segments: seg_vis must have shape (F, B, GG)");
    require_shape(seg_cue_scale, {F_s}, "forward_segments: seg_cue_scale must have shape (F,)");

    const int n_img = static_cast<int>(images_nb.shape(0));
    auto imgs = copy_ndarray_c<float>(images_nb);
    auto idx_v = copy_ndarray_c<int32_t>(seg_img_idx);
    auto pos_v = copy_ndarray_c<float>(seg_pos);
    auto tid_v = copy_ndarray_c<int32_t>(seg_task_ids);
    auto vis_v = copy_ndarray_c<float>(seg_vis);
    auto cue_v = copy_ndarray_c<float>(seg_cue_scale);

    for (int32_t idx : idx_v) {
      if (idx < -1 || (idx >= 0 && idx >= n_img)) {
        throw std::invalid_argument("forward_segments: seg_img_idx entry out of bounds [-1, n_img)");
      }
    }
    for (int32_t tid : tid_v) {
      if (tid < 0 || tid >= cfg_.n_tasks) {
        throw std::invalid_argument("forward_segments: seg_task_ids entry out of bounds [0, n_tasks)");
      }
    }
    const int GG = static_cast<int>(GG_s);

    std::vector<int32_t> sk_v;
    const int32_t *sk_ptr = nullptr;
    size_t T_tot_s = 0u;
    if (!seg_K.is_none()) {
      auto sk_arr = nb::cast<nb::ndarray<const int32_t, nb::device::cpu>>(seg_K);
      require_shape(sk_arr, {F_s}, "forward_segments: seg_K must have shape (F,)");
      sk_v = copy_ndarray_c<int32_t>(sk_arr);
      for (int32_t kf : sk_v) {
        if (kf < 1) throw std::invalid_argument("forward_segments: seg_K entries must be >= 1");
        if (static_cast<size_t>(kf) > max_int_half - T_tot_s) {
          throw std::overflow_error("forward_segments: sum(seg_K) overflows int");
        }
        T_tot_s += static_cast<size_t>(kf);
      }
      sk_ptr = sk_v.data();
    } else {
      T_tot_s = checked_mul_sz(F_s, static_cast<size_t>(cfg_.steps_per_token), "forward_segments: T_tot");
      if (T_tot_s > max_int_half) {
        throw std::overflow_error("forward_segments: T_tot exceeds int range");
      }
    }
    const int T_tot = static_cast<int>(T_tot_s);

    std::vector<float> ec_v;
    const float *ec_ptr = nullptr;
    if (!eps_conn.is_none()) {
      auto ec_arr = nb::cast<nb::ndarray<const float, nb::device::cpu>>(eps_conn);
      require_shape(ec_arr, {B_s, N_s, N_s}, "forward_segments: eps_conn must have shape (B, N, N)");
      ec_v = copy_ndarray_c<float>(ec_arr);
      ec_ptr = ec_v.data();
    }
    std::vector<float> cn_v;
    const float *cn_ptr = nullptr;
    if (!cort_noise.is_none()) {
      auto cn_arr = nb::cast<nb::ndarray<const float, nb::device::cpu>>(cort_noise);
      require_shape(cn_arr, {T_tot_s, B_s, N_s, D_s}, "forward_segments: cort_noise must have shape (T_tot, B, N, D)");
      cn_v = copy_ndarray_c<float>(cn_arr);
      cn_ptr = cn_v.data();
    }

    SegmentOutputs res;
    {
      nb::gil_scoped_release nogil;
      res = tr_->forward_segments(
          imgs.empty() ? nullptr : imgs.data(), n_img, B, F,
          idx_v.data(), pos_v.data(), tid_v.data(), vis_v.data(), cue_v.data(),
          sk_ptr, ec_ptr, cn_ptr, want_traces);
    }
    last_fwd_F_ = F;
    last_fwd_B_ = B;
    last_fwd_T_tot_ = T_tot;
    last_fwd_valid_ = true;

    const int sacc_out_dim = (cfg_.action_mode_id() == 2) ? GG : 2;
    const size_t C_s = static_cast<size_t>(cfg_.n_classes);
    const size_t A_s = static_cast<size_t>(sacc_out_dim);
    const size_t H_s = static_cast<size_t>(cfg_.n_heads);
    const size_t T_s = want_traces ? T_tot_s : 0u;

    auto lo_arr = make_ndarray<float>({F_s, B_s, C_s}, res.logits);
    auto sa_arr = make_ndarray<float>({F_s, B_s, A_s}, res.sacc);
    auto va_arr = make_ndarray<float>({F_s, B_s}, res.values);
    auto xt_arr = make_ndarray<float>({T_s, B_s, N_s, D_s}, res.x_tr);
    auto yt_arr = make_ndarray<float>({T_s, B_s, N_s, D_s}, res.y_tr);
    auto st_arr = make_ndarray<float>({T_s, B_s, N_s, H_s}, res.surp_tr);
    return nb::make_tuple(
        std::move(lo_arr), std::move(sa_arr), std::move(va_arr), res.kl,
        std::move(xt_arr), std::move(yt_arr), std::move(st_arr));
  }

  nb::dict backward_segments(
      nb::object d_logits = nb::none(),
      nb::object d_sacc = nb::none(),
      nb::object d_values = nb::none(),
      nb::object dx_tr = nb::none(),
      nb::object dy_tr = nb::none(),
      nb::object dsurp_tr = nb::none(),
      float kl_weight = 0.0f) {
    if (!last_fwd_valid_) {
      throw std::runtime_error("backward_segments: must call forward_segments before backward_segments");
    }
    if (!std::isfinite(kl_weight)) {
      throw std::invalid_argument("backward_segments: kl_weight must be finite");
    }
    std::vector<float> dl_v, ds_v, dv_v, dxt_v, dyt_v, dsu_v;
    auto opt_copy = [](nb::object obj, std::vector<float> &dst,
                       std::initializer_list<size_t> exp_shape, const char *msg) -> const float * {
      if (obj.is_none()) return nullptr;
      auto arr = nb::cast<nb::ndarray<const float, nb::device::cpu>>(obj);
      require_shape(arr, exp_shape, msg);
      dst = copy_ndarray_c<float>(arr);
      return dst.empty() ? nullptr : dst.data();
    };
    const size_t F_s = static_cast<size_t>(last_fwd_F_);
    const size_t B_s = static_cast<size_t>(last_fwd_B_);
    const size_t T_s = static_cast<size_t>(last_fwd_T_tot_);
    const size_t N_s = static_cast<size_t>(cfg_.n_regions);
    const size_t D_s = static_cast<size_t>(cfg_.d_model);
    const size_t H_s = static_cast<size_t>(cfg_.n_heads);
    const size_t GG_s = static_cast<size_t>(cfg_.periph_grid * cfg_.periph_grid);
    const size_t sacc_dim = (cfg_.action_mode_id() == 2) ? GG_s : 2u;
    const float *dl_ptr = opt_copy(d_logits, dl_v, {F_s, B_s, static_cast<size_t>(cfg_.n_classes)}, "backward_segments: d_logits must have shape (F, B, n_classes)");
    const float *ds_ptr = opt_copy(d_sacc, ds_v, {F_s, B_s, sacc_dim}, "backward_segments: d_sacc must have shape (F, B, sacc_dim)");
    const float *dv_ptr = opt_copy(d_values, dv_v, {F_s, B_s}, "backward_segments: d_values must have shape (F, B)");
    const float *dxt_ptr = opt_copy(dx_tr, dxt_v, {T_s, B_s, N_s, D_s}, "backward_segments: dx_tr must have shape (T_tot, B, N, D)");
    const float *dyt_ptr = opt_copy(dy_tr, dyt_v, {T_s, B_s, N_s, D_s}, "backward_segments: dy_tr must have shape (T_tot, B, N, D)");
    const float *dsu_ptr = opt_copy(dsurp_tr, dsu_v, {T_s, B_s, N_s, H_s}, "backward_segments: dsurp_tr must have shape (T_tot, B, N, H)");

    std::map<std::string, std::vector<float>> grads;
    {
      nb::gil_scoped_release nogil;
      tr_->backward_segments(dl_ptr, ds_ptr, dv_ptr, dxt_ptr, dyt_ptr, dsu_ptr, kl_weight, &grads);
    }
    nb::dict gdict;
    for (const auto &kv : grads) {
      gdict[kv.first.c_str()] = make_ndarray<float>({kv.second.size()}, kv.second);
    }
    return gdict;
  }

  nb::tuple forward_passive(
      const nb::ndarray<const float, nb::device::cpu> &images,
      const nb::ndarray<const int32_t, nb::device::cpu> &task_ids,
      const nb::ndarray<const float, nb::device::cpu> &scanpaths,
      nb::object eps_conn = nb::none()) {
    if (images.ndim() != 4 || images.shape(0) < 1u ||
        images.shape(0) > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        images.shape(1) != static_cast<size_t>(cfg_.image_size) ||
        images.shape(2) != static_cast<size_t>(cfg_.image_size) ||
        images.shape(3) != 3u) {
      throw std::invalid_argument("forward_passive: images must have shape (B, image_size, image_size, 3) with B >= 1");
    }
    const size_t B_s = images.shape(0);
    const int B = static_cast<int>(B_s);
    if (scanpaths.ndim() != 3 || scanpaths.shape(0) != B_s ||
        scanpaths.shape(1) < 2u || scanpaths.shape(1) > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        scanpaths.shape(2) != 2u) {
      throw std::invalid_argument("forward_passive: scanpaths must have shape (B, n_fix, 2) with n_fix >= 2");
    }
    const int n_fix = static_cast<int>(scanpaths.shape(1));
    require_shape(task_ids, {B_s}, "forward_passive: task_ids must have shape (B,)");
    auto imgs = copy_ndarray_c<float>(images);
    auto tids = copy_ndarray_c<int32_t>(task_ids);
    for (int32_t t : tids) {
      if (t < 0 || t >= cfg_.n_tasks) throw std::invalid_argument("forward_passive: task_id out of bounds [0, n_tasks)");
    }
    auto scans = copy_ndarray_c<float>(scanpaths);
    std::vector<float> ec;
    const float *ec_ptr = nullptr;
    if (!eps_conn.is_none()) {
      auto ec_arr = nb::cast<nb::ndarray<const float, nb::device::cpu>>(eps_conn);
      const size_t N_s = static_cast<size_t>(cfg_.n_regions);
      require_shape(ec_arr, {B_s, N_s, N_s}, "forward_passive: eps_conn must have shape (B, N, N)");
      ec = copy_ndarray_c<float>(ec_arr);
      ec_ptr = ec.data();
    }

    std::pair<std::vector<float>, float> res;
    std::vector<float> logits_bt(static_cast<size_t>(B) * n_fix * cfg_.n_classes);
    {
      nb::gil_scoped_release nogil;
      res = tr_->forward_passive(imgs.data(), B, tids.data(), scans.data(), n_fix, ec_ptr);
      // Transpose (n_fix, B, n_classes) -> (B, n_fix, n_classes)
      const int C = cfg_.n_classes;
      for (int t = 0; t < n_fix; ++t) {
        for (int b = 0; b < B; ++b) {
          std::copy_n(res.first.data() + (static_cast<size_t>(t) * B + b) * C,
                      C,
                      logits_bt.data() + (static_cast<size_t>(b) * n_fix + t) * C);
        }
      }
    }
    auto lo_arr = make_ndarray<float>(
        {static_cast<size_t>(B), static_cast<size_t>(n_fix), static_cast<size_t>(cfg_.n_classes)},
        logits_bt);
    return nb::make_tuple(std::move(lo_arr), res.second);
  }

  nb::dict passive_loss_and_grads(
      const nb::ndarray<const float, nb::device::cpu> &images,
      const nb::ndarray<const int32_t, nb::device::cpu> &task_ids,
      const nb::ndarray<const int32_t, nb::device::cpu> &labels,
      const nb::ndarray<const float, nb::device::cpu> &scanpaths,
      nb::object eps_conn = nb::none(),
      float kl_scale = 1.0f) {
    if (!std::isfinite(kl_scale)) {
      throw std::invalid_argument("passive_loss_and_grads: kl_scale must be finite");
    }
    if (images.ndim() != 4 || images.shape(0) < 1u ||
        images.shape(0) > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        images.shape(1) != static_cast<size_t>(cfg_.image_size) ||
        images.shape(2) != static_cast<size_t>(cfg_.image_size) ||
        images.shape(3) != 3u) {
      throw std::invalid_argument("passive_loss_and_grads: images must have shape (B, image_size, image_size, 3) with B >= 1");
    }
    const size_t B_s = images.shape(0);
    const int B = static_cast<int>(B_s);
    if (scanpaths.ndim() != 3 || scanpaths.shape(0) != B_s ||
        scanpaths.shape(1) < 2u || scanpaths.shape(1) > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        scanpaths.shape(2) != 2u) {
      throw std::invalid_argument("passive_loss_and_grads: scanpaths must have shape (B, n_fix, 2) with n_fix >= 2");
    }
    const int n_fix = static_cast<int>(scanpaths.shape(1));
    require_shape(task_ids, {B_s}, "passive_loss_and_grads: task_ids must have shape (B,)");
    require_shape(labels, {B_s}, "passive_loss_and_grads: labels must have shape (B,)");
    auto imgs = copy_ndarray_c<float>(images);
    auto tids = copy_ndarray_c<int32_t>(task_ids);
    auto lbls = copy_ndarray_c<int32_t>(labels);
    for (int32_t t : tids) {
      if (t < 0 || t >= cfg_.n_tasks) throw std::invalid_argument("passive_loss_and_grads: task_id out of bounds [0, n_tasks)");
    }
    for (int32_t y : lbls) {
      if (y < 0 || y >= cfg_.n_classes) throw std::invalid_argument("passive_loss_and_grads: label out of bounds [0, n_classes)");
    }
    auto scans = copy_ndarray_c<float>(scanpaths);
    std::vector<float> ec;
    const float *ec_ptr = nullptr;
    if (!eps_conn.is_none()) {
      auto ec_arr = nb::cast<nb::ndarray<const float, nb::device::cpu>>(eps_conn);
      const size_t N_s = static_cast<size_t>(cfg_.n_regions);
      require_shape(ec_arr, {B_s, N_s, N_s}, "passive_loss_and_grads: eps_conn must have shape (B, N, N)");
      ec = copy_ndarray_c<float>(ec_arr);
      ec_ptr = ec.data();
    }

    float aux5[5] = {};
    std::map<std::string, std::vector<float>> grads;
    {
      nb::gil_scoped_release nogil;
      tr_->passive_loss_and_grads(imgs.data(), B, tids.data(), lbls.data(),
                                  scans.data(), n_fix, ec_ptr, kl_scale, aux5, &grads);
    }
    nb::dict gdict;
    for (const auto &kv : grads) {
      gdict[kv.first.c_str()] = make_ndarray<float>({kv.second.size()}, kv.second);
    }
    nb::dict out;
    out["loss"] = aux5[0];
    out["cls_loss"] = aux5[1];
    out["acc_0"] = aux5[2];
    out["acc_T"] = aux5[3];
    out["seen_rate"] = aux5[4];
    out["grads"] = std::move(gdict);
    return out;
  }

  nb::dict active_loss_and_grads(
      const nb::ndarray<const float, nb::device::cpu> &images,
      const nb::ndarray<const int32_t, nb::device::cpu> &task_ids,
      const nb::ndarray<const int32_t, nb::device::cpu> &labels,
      int n_saccades,
      nb::object eps_conn,
      const nb::ndarray<const float, nb::device::cpu> &eps_actions,
      float kl_scale = 1.0f,
      float min_log_std = -2.2f,
      bool deterministic = false) {
    if (!std::isfinite(kl_scale) || !std::isfinite(min_log_std)) {
      throw std::invalid_argument("active_loss_and_grads: kl_scale and min_log_std must be finite");
    }
    if (images.ndim() != 4 || images.shape(0) < 1u ||
        images.shape(0) > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        images.shape(1) != static_cast<size_t>(cfg_.image_size) ||
        images.shape(2) != static_cast<size_t>(cfg_.image_size) ||
        images.shape(3) != 3u) {
      throw std::invalid_argument("active_loss_and_grads: images must have shape (B, image_size, image_size, 3) with B >= 1");
    }
    if (n_saccades < 1) {
      throw std::invalid_argument("active_loss_and_grads: n_saccades must be >= 1");
    }
    const size_t B_s = images.shape(0);
    const size_t S_s = static_cast<size_t>(n_saccades);
    const int B = static_cast<int>(B_s);
    require_shape(task_ids, {B_s}, "active_loss_and_grads: task_ids must have shape (B,)");
    require_shape(labels, {B_s}, "active_loss_and_grads: labels must have shape (B,)");
    const size_t act_dim = (cfg_.action_mode_id() == 2) ? 1u : 2u;
    const bool ea_ok = (eps_actions.ndim() == 3 && eps_actions.shape(0) == B_s &&
                        eps_actions.shape(1) == S_s && eps_actions.shape(2) == act_dim) ||
                       (act_dim == 1u && eps_actions.ndim() == 2 &&
                        eps_actions.shape(0) == B_s && eps_actions.shape(1) == S_s);
    if (!ea_ok) {
      throw std::invalid_argument("active_loss_and_grads: eps_actions shape mismatch");
    }
    auto imgs = copy_ndarray_c<float>(images);
    auto tids = copy_ndarray_c<int32_t>(task_ids);
    auto lbls = copy_ndarray_c<int32_t>(labels);
    for (int32_t t : tids) {
      if (t < 0 || t >= cfg_.n_tasks) throw std::invalid_argument("active_loss_and_grads: task_id out of bounds [0, n_tasks)");
    }
    for (int32_t y : lbls) {
      if (y < 0 || y >= cfg_.n_classes) throw std::invalid_argument("active_loss_and_grads: label out of bounds [0, n_classes)");
    }
    auto ea = copy_ndarray_c<float>(eps_actions);
    std::vector<float> ec;
    const float *ec_ptr = nullptr;
    if (!eps_conn.is_none()) {
      auto ec_arr = nb::cast<nb::ndarray<const float, nb::device::cpu>>(eps_conn);
      const size_t N_s = static_cast<size_t>(cfg_.n_regions);
      require_shape(ec_arr, {B_s, N_s, N_s}, "active_loss_and_grads: eps_conn must have shape (B, N, N)");
      ec = copy_ndarray_c<float>(ec_arr);
      ec_ptr = ec.data();
    }

    float aux9[9] = {};
    std::map<std::string, std::vector<float>> grads;
    {
      nb::gil_scoped_release nogil;
      tr_->active_loss_and_grads(imgs.data(), B, tids.data(), lbls.data(),
                                 n_saccades, ec_ptr, ea.data(), kl_scale,
                                 min_log_std, deterministic, aux9, &grads);
    }
    nb::dict gdict;
    for (const auto &kv : grads) {
      gdict[kv.first.c_str()] = make_ndarray<float>({kv.second.size()}, kv.second);
    }
    nb::dict out;
    out["loss"] = aux9[0];
    out["cls_loss"] = aux9[1];
    out["policy_loss"] = aux9[2];
    out["value_loss"] = aux9[3];
    out["kl_conn"] = aux9[4];
    out["acc_0"] = aux9[5];
    out["acc_T"] = aux9[6];
    out["seen_rate"] = aux9[7];
    out["mean_reward"] = aux9[8];
    out["grads"] = std::move(gdict);
    return out;
  }

  std::vector<std::array<float, 5>> run_passive_stage(
      int steps, int batch_size, int n_objects, const std::string &search_mode,
      float peak_lr, float end_lr, int warmup_steps, int decay_steps,
      int log_every, uint64_t seed) {
    nb::gil_scoped_release nogil;
    return tr_->run_passive_stage(steps, batch_size, n_objects, search_mode,
                                  peak_lr, end_lr, warmup_steps, decay_steps,
                                  log_every, seed);
  }

  std::vector<std::array<float, 11>> run_active_stage(
      int steps, int batch_size, int n_saccades,
      const std::vector<int> &curriculum, const std::string &search_mode,
      float peak_lr, float end_lr, int warmup_steps, int decay_steps,
      int log_every, uint64_t seed) {
    nb::gil_scoped_release nogil;
    return tr_->run_active_stage(steps, batch_size, n_saccades, curriculum,
                                 search_mode, peak_lr, end_lr, warmup_steps,
                                 decay_steps, log_every, seed);
  }

 private:
  VisualSearchConfig cfg_;
  ParamLayout layout_;
  std::unique_ptr<VisualSearchBackendBase> tr_;
  std::string dev_desc_;
  bool is_sw_ = false;
  int last_fwd_F_ = 0;
  int last_fwd_B_ = 0;
  int last_fwd_T_tot_ = 0;
  bool last_fwd_valid_ = false;
};

}  // namespace
}  // namespace tvb::trn

NB_MODULE(_cpp_train, m) {
  m.doc() = "Standalone Differentiable Brain-IR compute extension (`cpu-openmp`, `vulkan`, `metal`)";

  m.def("list_devices", &tvb::trn::py_list_devices,
        "Enumerate available cpu-openmp, vulkan, and metal compute devices.");
  m.def("verify_ir_ops", &tvb::trn::py_verify_ir_ops,
        nb::arg("backend") = "auto", nb::arg("n_threads") = 0,
        "Verify standalone Brain-IR elementwise, LayerNorm, and MatMul numerics on backend.");
  m.def("benchmark_ct_mhsa_scan", &tvb::trn::py_benchmark_ct_mhsa_scan,
        nb::arg("backend") = "auto",
        nb::arg("batch_size") = 16,
        nb::arg("n_regions") = 38,
        nb::arg("n_heads") = 2,
        nb::arg("d_k") = 32,
        nb::arg("d_v") = 32,
        nb::arg("n_steps") = 10,
        nb::arg("act_kind") = 0,
        nb::arg("delta_rule") = true,
        nb::arg("norm_kq") = true,
        nb::arg("warmup") = 2,
        nb::arg("iters") = 5,
        nb::arg("n_threads") = 0,
        nb::arg("check_parity") = true,
        "Benchmark fused CT-MHSA forward+backward fast-weight scan and check parity.");

  nb::class_<tvb::trn::PyCtMhsaIrSession>(m, "CtMhsaIrSession")
      .def(nb::init<const std::string &, int, int, int, int, int, int, int,
                    int, bool, bool, bool, bool, bool, float, float,
                    const nb::ndarray<const float, nb::device::cpu> &,
                    const nb::ndarray<const float, nb::device::cpu> &,
                    const nb::ndarray<const float, nb::device::cpu> &,
                    const nb::ndarray<const float, nb::device::cpu> &,
                    const nb::ndarray<const int32_t, nb::device::cpu> &,
                    const nb::ndarray<const int32_t, nb::device::cpu> &,
                    const nb::ndarray<const int32_t, nb::device::cpu> &,
                    int>(),
           nb::arg("backend"),
           nb::arg("n_nodes"),
           nb::arg("n_heads"),
           nb::arg("d_k"),
           nb::arg("d_v"),
           nb::arg("d_model"),
           nb::arg("batch_size"),
           nb::arg("horizon"),
           nb::arg("act_kind"),
           nb::arg("delta_rule"),
           nb::arg("norm_kq"),
           nb::arg("use_block_residual"),
           nb::arg("use_ln"),
           nb::arg("per_region_weights"),
           nb::arg("input_sat"),
           nb::arg("proj_scale"),
           nb::arg("lam"),
           nb::arg("leak"),
           nb::arg("derived_data"),
           nb::arg("csr_weights"),
           nb::arg("csr_indices"),
           nb::arg("csr_indptr"),
           nb::arg("csr_idelays"),
           nb::arg("n_threads") = 0)
      .def_prop_ro("backend_family", &tvb::trn::PyCtMhsaIrSession::backend_family)
      .def_prop_ro("device_name", &tvb::trn::PyCtMhsaIrSession::device_name)
      .def_prop_ro("device_desc", &tvb::trn::PyCtMhsaIrSession::device_desc)
      .def_prop_ro("primary_is_cpu", &tvb::trn::PyCtMhsaIrSession::primary_is_cpu)
      .def_prop_ro("last_fallback_nodes", &tvb::trn::PyCtMhsaIrSession::last_fallback_nodes)
      .def("reset", &tvb::trn::PyCtMhsaIrSession::reset,
           nb::arg("projection_weights").none() = nb::none(),
           nb::arg("y_init").none() = nb::none(),
           nb::arg("m_init").none() = nb::none())
      .def("step", &tvb::trn::PyCtMhsaIrSession::step,
           nb::arg("n_steps"),
           nb::arg("drive").none() = nb::none());

  nb::class_<tvb::trn::VisualSearchConfig>(m, "VisualSearchConfig")
      .def(nb::init<>())
      .def_rw("n_regions", &tvb::trn::VisualSearchConfig::n_regions)
      .def_rw("n_heads", &tvb::trn::VisualSearchConfig::n_heads)
      .def_rw("d_k", &tvb::trn::VisualSearchConfig::d_k)
      .def_rw("d_v", &tvb::trn::VisualSearchConfig::d_v)
      .def_rw("d_model", &tvb::trn::VisualSearchConfig::d_model)
      .def_rw("act_kind", &tvb::trn::VisualSearchConfig::act_kind)
      .def_rw("delta_rule", &tvb::trn::VisualSearchConfig::delta_rule)
      .def_rw("norm_kq", &tvb::trn::VisualSearchConfig::norm_kq)
      .def_rw("use_block_residual", &tvb::trn::VisualSearchConfig::use_block_residual)
      .def_rw("use_ln", &tvb::trn::VisualSearchConfig::use_ln)
      .def_rw("per_region_weights", &tvb::trn::VisualSearchConfig::per_region_weights)
      .def_rw("steps_per_token", &tvb::trn::VisualSearchConfig::steps_per_token)
      .def_rw("image_size", &tvb::trn::VisualSearchConfig::image_size)
      .def_rw("patch_size", &tvb::trn::VisualSearchConfig::patch_size)
      .def_rw("periph_grid", &tvb::trn::VisualSearchConfig::periph_grid)
      .def_rw("n_tasks", &tvb::trn::VisualSearchConfig::n_tasks)
      .def_rw("n_classes", &tvb::trn::VisualSearchConfig::n_classes)
      .def_rw("fovea_c1", &tvb::trn::VisualSearchConfig::fovea_c1)
      .def_rw("fovea_c2", &tvb::trn::VisualSearchConfig::fovea_c2)
      .def_rw("periph_channels", &tvb::trn::VisualSearchConfig::periph_channels)
      .def_rw("coupling_g", &tvb::trn::VisualSearchConfig::coupling_g)
      .def_rw("saccade_max_step", &tvb::trn::VisualSearchConfig::saccade_max_step)
      .def_rw("prior_anat_std", &tvb::trn::VisualSearchConfig::prior_anat_std)
      .def_rw("allow_new_pos_edges", &tvb::trn::VisualSearchConfig::allow_new_pos_edges)
      .def_rw("prior_new_mean", &tvb::trn::VisualSearchConfig::prior_new_mean)
      .def_rw("prior_new_std", &tvb::trn::VisualSearchConfig::prior_new_std)
      .def_rw("freeze_kv", &tvb::trn::VisualSearchConfig::freeze_kv)
      .def_rw("use_topdown_gain", &tvb::trn::VisualSearchConfig::use_topdown_gain)
      .def_rw("action_mode", &tvb::trn::VisualSearchConfig::action_mode)
      .def_rw("use_periph_radial", &tvb::trn::VisualSearchConfig::use_periph_radial)
      .def_rw("freeze_conn", &tvb::trn::VisualSearchConfig::freeze_conn)
      .def_rw("transient_precue", &tvb::trn::VisualSearchConfig::transient_precue)
      .def_rw("bilateral_mode", &tvb::trn::VisualSearchConfig::bilateral_mode)
      .def_rw("symmetric_motor", &tvb::trn::VisualSearchConfig::symmetric_motor)
      .def_rw("ior_suppression", &tvb::trn::VisualSearchConfig::ior_suppression)
      .def_rw("cortical_noise_std", &tvb::trn::VisualSearchConfig::cortical_noise_std)
      .def_rw("target_present_prob", &tvb::trn::VisualSearchConfig::target_present_prob)
      .def_rw("roi_r_v1", &tvb::trn::VisualSearchConfig::roi_r_v1)
      .def_rw("roi_r_v2", &tvb::trn::VisualSearchConfig::roi_r_v2)
      .def_rw("roi_r_fef", &tvb::trn::VisualSearchConfig::roi_r_fef)
      .def_rw("roi_r_pcip", &tvb::trn::VisualSearchConfig::roi_r_pcip)
      .def_rw("roi_r_tci", &tvb::trn::VisualSearchConfig::roi_r_tci)
      .def_rw("roi_r_pfc", &tvb::trn::VisualSearchConfig::roi_r_pfc)
      .def_rw("roi_r_cca", &tvb::trn::VisualSearchConfig::roi_r_cca)
      .def_rw("roi_l_v1", &tvb::trn::VisualSearchConfig::roi_l_v1)
      .def_rw("roi_l_v2", &tvb::trn::VisualSearchConfig::roi_l_v2)
      .def_rw("roi_l_fef", &tvb::trn::VisualSearchConfig::roi_l_fef)
      .def_rw("roi_l_pcip", &tvb::trn::VisualSearchConfig::roi_l_pcip)
      .def_rw("roi_l_tci", &tvb::trn::VisualSearchConfig::roi_l_tci)
      .def_rw("roi_l_pfc", &tvb::trn::VisualSearchConfig::roi_l_pfc)
      .def_rw("roi_l_cca", &tvb::trn::VisualSearchConfig::roi_l_cca)
      .def_rw("kl_beta", &tvb::trn::VisualSearchConfig::kl_beta)
      .def_rw("info_reward", &tvb::trn::VisualSearchConfig::info_reward)
      .def_rw("foveate_reward", &tvb::trn::VisualSearchConfig::foveate_reward)
      .def_rw("term_reward", &tvb::trn::VisualSearchConfig::term_reward)
      .def_rw("step_cost", &tvb::trn::VisualSearchConfig::step_cost)
      .def_rw("pol_coef", &tvb::trn::VisualSearchConfig::pol_coef)
      .def_rw("val_coef", &tvb::trn::VisualSearchConfig::val_coef)
      .def_rw("ent_coef", &tvb::trn::VisualSearchConfig::ent_coef)
      .def_rw("gamma", &tvb::trn::VisualSearchConfig::gamma)
      .def_rw("gae_lam", &tvb::trn::VisualSearchConfig::gae_lam)
      .def_rw("grad_clip", &tvb::trn::VisualSearchConfig::grad_clip);

  nb::class_<tvb::trn::PyVisualSearchTrainer>(m, "VisualSearchTrainer")
      .def(nb::init<const tvb::trn::VisualSearchConfig &,
                    const std::string &,
                    const nb::ndarray<const float, nb::device::cpu> &,
                    const nb::ndarray<const int32_t, nb::device::cpu> &,
                    const nb::ndarray<const float, nb::device::cpu> &,
                    const nb::ndarray<const float, nb::device::cpu> &,
                    const nb::ndarray<const float, nb::device::cpu> &,
                    int>(),
           nb::arg("cfg"),
           nb::arg("backend"),
           nb::arg("c_anat"),
           nb::arg("lags"),
           nb::arg("A_hdk"),
           nb::arg("lam_n"),
           nb::arg("leak_n"),
           nb::arg("n_threads") = 0)
      .def_prop_ro("backend_family", &tvb::trn::PyVisualSearchTrainer::backend_family)
      .def_prop_ro("device_name", &tvb::trn::PyVisualSearchTrainer::device_name)
      .def_prop_ro("device_desc", &tvb::trn::PyVisualSearchTrainer::device_desc)
      .def_prop_ro("is_software_device", &tvb::trn::PyVisualSearchTrainer::is_software_device)
      .def("zero_moments", &tvb::trn::PyVisualSearchTrainer::zero_moments)
      .def("set_params", &tvb::trn::PyVisualSearchTrainer::set_params, nb::arg("params"))
      .def("get_params", &tvb::trn::PyVisualSearchTrainer::get_params)
      .def("set_connectome_schedule", &tvb::trn::PyVisualSearchTrainer::set_connectome_schedule,
           nb::arg("prior_new_mean"), nb::arg("new_edge_scale"))
      .def("set_lesion_mask", &tvb::trn::PyVisualSearchTrainer::set_lesion_mask,
           nb::arg("mask_n").none() = nb::none())
      .def("set_frozen_slots", &tvb::trn::PyVisualSearchTrainer::set_frozen_slots,
           nb::arg("names"))
      .def("zero_grad_accum", &tvb::trn::PyVisualSearchTrainer::zero_grad_accum)
      .def("add_param_grad", &tvb::trn::PyVisualSearchTrainer::add_param_grad,
           nb::arg("name"), nb::arg("grad"), nb::arg("scale") = 1.0f)
      .def("scale_and_commit_last_bwd", &tvb::trn::PyVisualSearchTrainer::scale_and_commit_last_bwd,
           nb::arg("scale") = 1.0f, nb::arg("max_norm") = 0.0f)
      .def("step_adam_from_accum", &tvb::trn::PyVisualSearchTrainer::step_adam_from_accum,
           nb::arg("lr"), nb::arg("adam_step"))
      .def("get_accum_grads", &tvb::trn::PyVisualSearchTrainer::get_accum_grads)
      .def("forward_segments", &tvb::trn::PyVisualSearchTrainer::forward_segments,
           nb::arg("images_nb"), nb::arg("seg_img_idx"), nb::arg("seg_pos"),
           nb::arg("seg_task_ids"), nb::arg("seg_vis"), nb::arg("seg_cue_scale"),
           nb::arg("seg_K").none() = nb::none(),
           nb::arg("eps_conn").none() = nb::none(),
           nb::arg("cort_noise").none() = nb::none(),
           nb::arg("want_traces") = false)
      .def("backward_segments", &tvb::trn::PyVisualSearchTrainer::backward_segments,
           nb::arg("d_logits").none() = nb::none(),
           nb::arg("d_sacc").none() = nb::none(),
           nb::arg("d_values").none() = nb::none(),
           nb::arg("dx_tr").none() = nb::none(),
           nb::arg("dy_tr").none() = nb::none(),
           nb::arg("dsurp_tr").none() = nb::none(),
           nb::arg("kl_weight") = 0.0f)
      .def("forward_passive", &tvb::trn::PyVisualSearchTrainer::forward_passive,
           nb::arg("images"), nb::arg("task_ids"), nb::arg("scanpaths"),
           nb::arg("eps_conn").none() = nb::none())
      .def("passive_loss_and_grads", &tvb::trn::PyVisualSearchTrainer::passive_loss_and_grads,
           nb::arg("images"), nb::arg("task_ids"), nb::arg("labels"),
           nb::arg("scanpaths"), nb::arg("eps_conn").none() = nb::none(),
           nb::arg("kl_scale") = 1.0f)
      .def("active_loss_and_grads", &tvb::trn::PyVisualSearchTrainer::active_loss_and_grads,
           nb::arg("images"), nb::arg("task_ids"), nb::arg("labels"),
           nb::arg("n_saccades"), nb::arg("eps_conn").none(),
           nb::arg("eps_actions"), nb::arg("kl_scale") = 1.0f,
           nb::arg("min_log_std") = -2.2f, nb::arg("deterministic") = false)
      .def("run_passive_stage", &tvb::trn::PyVisualSearchTrainer::run_passive_stage,
           nb::arg("steps"), nb::arg("batch_size"), nb::arg("n_objects"),
           nb::arg("search_mode"), nb::arg("peak_lr"), nb::arg("end_lr"),
           nb::arg("warmup_steps"), nb::arg("decay_steps"),
           nb::arg("log_every"), nb::arg("seed"))
      .def("run_active_stage", &tvb::trn::PyVisualSearchTrainer::run_active_stage,
           nb::arg("steps"), nb::arg("batch_size"), nb::arg("n_saccades"),
           nb::arg("curriculum"), nb::arg("search_mode"),
           nb::arg("peak_lr"), nb::arg("end_lr"),
           nb::arg("warmup_steps"), nb::arg("decay_steps"),
           nb::arg("log_every"), nb::arg("seed"));
}
