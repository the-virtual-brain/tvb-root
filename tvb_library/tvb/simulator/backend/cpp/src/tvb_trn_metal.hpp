#pragma once
// Standalone Apple Metal Compute Backend (`metal`) interface for Differentiable Brain-IR.
// Pure C++17 header safe to include on all platforms; Objective-C++ implementation
// lives in `tvb_trn_metal.mm` on macOS (`__APPLE__`).

#include "tvb_trn_ir.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tvb::trn {

#if defined(__APPLE__)

std::string metal_device_description(int ordinal = -1);

IrOpsVerifyResult verify_ir_ops_metal(int ordinal = -1);

void benchmark_scan_metal(
    int K, int B, int N, int H, int dk, int dv,
    int act_kind, bool delta_rule, bool norm_kq,
    const float *k_in, const float *q_in, const float *v_in,
    const float *A_hdk, const float *lam_n, const float *leak_n,
    const float *M0, const float *do_all, const float *ds_all,
    float *o_out, float *s_out, float *M_last,
    float *dk_in, float *dq_in, float *dv_in, float *dM0,
    double *out_fwd_ms, double *out_bwd_ms,
    int warmup, int iters, int ordinal = -1,
    std::string *out_dev_name = nullptr,
    std::string *out_dev_desc = nullptr);

std::unique_ptr<CtMhsaSessionBase> create_metal_ct_mhsa_session(
    const CtMhsaIrConfig &cfg,
    const std::vector<float> &derived_data,
    const std::vector<float> &csr_weights,
    const std::vector<int32_t> &csr_indices,
    const std::vector<int32_t> &csr_indptr,
    const std::vector<int32_t> &csr_idelays,
    int ordinal = -1);

std::unique_ptr<VisualSearchBackendBase> create_metal_visual_search_trainer(
    const VisualSearchConfig &cfg,
    const float *c_anat_nn,
    const int32_t *lags_nn,
    const float *A_hdk,
    const float *lam_n,
    const float *leak_n,
    int ordinal = -1,
    std::string *out_dev_desc = nullptr);

#else  // !defined(__APPLE__)

inline std::string metal_device_description(int = -1) {
  return "Metal unavailable (non-macOS)";
}

[[noreturn]] inline void throw_metal_non_macos() {
  throw std::runtime_error(
      "Standalone Metal backend is only available on macOS; "
      "use 'cpu-openmp' or 'vulkan'.");
}

inline IrOpsVerifyResult verify_ir_ops_metal(int = -1) {
  throw_metal_non_macos();
}

inline void benchmark_scan_metal(
    int, int, int, int, int, int,
    int, bool, bool,
    const float *, const float *, const float *,
    const float *, const float *, const float *,
    const float *, const float *, const float *,
    float *, float *, float *,
    float *, float *, float *, float *,
    double *, double *,
    int, int, int = -1,
    std::string * = nullptr,
    std::string * = nullptr) {
  throw_metal_non_macos();
}

inline std::unique_ptr<CtMhsaSessionBase> create_metal_ct_mhsa_session(
    const CtMhsaIrConfig &,
    const std::vector<float> &,
    const std::vector<float> &,
    const std::vector<int32_t> &,
    const std::vector<int32_t> &,
    const std::vector<int32_t> &,
    int = -1) {
  throw_metal_non_macos();
}

inline std::unique_ptr<VisualSearchBackendBase> create_metal_visual_search_trainer(
    const VisualSearchConfig &,
    const float *,
    const int32_t *,
    const float *,
    const float *,
    const float *,
    int = -1,
    std::string * = nullptr) {
  throw_metal_non_macos();
}

#endif  // defined(__APPLE__)

}  // namespace tvb::trn
