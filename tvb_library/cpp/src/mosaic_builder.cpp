// -*- coding: utf-8 -*-
//
// TheVirtualBrain-Scientific Package. This package holds all simulators, and
// analysers necessary to run brain-simulations. You can use it stand alone or
// in conjunction with TheVirtualBrain-Framework Package. See content of the
// documentation-folder for more details. See also http://www.thevirtualbrain.org
//
// (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
//
// This program is free software: you can redistribute it and/or modify it under the
// terms of the GNU General Public License as published by the Free Software Foundation,
// either version 3 of the License, or (at your option) any later version.
// This program is distributed in the hope that it will be useful, but WITHOUT ANY
// WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
// PARTICULAR PURPOSE.  See the GNU General Public License for more details.
// You should have received a copy of the GNU General Public License along with this
// program.  If not, see <http://www.gnu.org/licenses/>.
//
// CITATION:
// When using The Virtual Brain for scientific publications, please cite it as explained here:
// https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

#include "tvb/sim/mosaic_builder.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "tvb/models/tvb_equations.hpp"
#include "tvb/models/tvb_model_configure.hpp"
#include "tvb/models/tvb_model_registry.hpp"

namespace tvb::ir {

namespace {

std::vector<float> default_coupling_params_for(CouplingKind coupling) {
  switch (coupling) {
    case CouplingKind::None:
      return {};
    case CouplingKind::Linear:
      return {1.0f, 0.0f};
    case CouplingKind::Scaling:
      return {1.0f};
    case CouplingKind::Sigmoidal:
      return {1.0f, 1.0f, 0.0f, 0.0f, 1.0f};
    case CouplingKind::Difference:
      return {1.0f};
    case CouplingKind::Kuramoto:
      return {1.0f};
    case CouplingKind::HyperbolicTangent:
      return {1.0f, 0.0f, 1.0f, 1.0f};
    case CouplingKind::SigmoidalJansenRit:
      return {1.0f, 0.0025f, 0.56f, 6.0f, 0.0f, 0.005f, 6.0f};
    case CouplingKind::PreSigmoidal:
    case CouplingKind::PreSigmoidalMosaicDynamic:
    case CouplingKind::PreSigmoidalClassicDynamic:
      return {1.0f, 0.0f, 1.0f, 1.0f, 0.0f};
    case CouplingKind::SigmoidalJansenRitLegacy:
      return {1.0f, 0.0025f, 0.56f, 6.0f};
  }
  throw std::invalid_argument("MosaicBuilder: invalid CouplingKind");
}

void validate_finite_params(const std::vector<float> &params, int n_nodes,
                            int n_parm, const char *ctx) {
  for (float v : params) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument(std::string(ctx) + ": params must be finite");
    }
  }
  if (n_parm == 0) {
    if (!params.empty()) {
      throw std::invalid_argument(
          std::string(ctx) + ": model has 0 parameters but params is non-empty");
    }
    return;
  }
  const size_t np = static_cast<size_t>(n_parm);
  const size_t full = detail::checked_mul(
      np, static_cast<size_t>(n_nodes), ctx);
  if (params.size() != np && params.size() != full) {
    throw std::invalid_argument(
        std::string(ctx) + ": params size must equal n_parm or n_nodes * n_parm");
  }
}

std::vector<double> build_default_bold_hrf_kernel() {
  // Match TVB Bold default: FirstOrderVolterra over 20000 ms at 0.25 / ms (4 ms)
  // reversed for circular convolution in HrfBoldMon.
  constexpr double kHrfLengthMs = 20000.0;
  constexpr double kStockRatePerMs = 0.25;
  const size_t stock_steps =
      static_cast<size_t>(std::ceil(kStockRatePerMs * kHrfLengthMs));
  const double dt_s = (kHrfLengthMs / 1000.0) / static_cast<double>(stock_steps);

  std::vector<double> xs(stock_steps);
  for (size_t i = 0; i < stock_steps; ++i) {
    xs[i] = static_cast<double>(i) * dt_s;
  }

  EquationSpec eq;
  eq.kind = EquationKind::FirstOrderVolterra;
  eq.params = {0.8, 0.4, 5.6, 0.02, 0.0, 0.0, 0.0, 0.0};

  std::vector<double> hrf(stock_steps, 0.0);
  eval_equation_grid(eq, xs.data(), hrf.data(), stock_steps);
  std::reverse(hrf.begin(), hrf.end());
  return hrf;
}

const ModelInfo *find_subnet_model_info(const SubnetSpec &sn) {
  const auto &reg = ModelRegistry::instance();
  if (sn.model_id >= 0) {
    if (const ModelInfo *mi = reg.find_by_id(sn.model_id)) {
      return mi;
    }
  }
  if (!sn.model_name.empty()) {
    return reg.find_by_name(sn.model_name);
  }
  return nullptr;
}

}  // namespace

SubnetSpec make_subnet_spec_from_model(const std::string &model_name,
                                       int n_nodes, double dt,
                                       IntegratorKind integrator, int n_modes,
                                       const std::string &name) {
  const ModelInfo *mi = ModelRegistry::instance().find_by_name(model_name);
  if (mi == nullptr) {
    throw std::invalid_argument(
        "make_subnet_spec_from_model: unknown model '" + model_name + "'");
  }
  if (n_nodes <= 0) {
    throw std::invalid_argument(
        "make_subnet_spec_from_model: n_nodes must be > 0");
  }
  if (!std::isfinite(dt) || dt <= 0.0) {
    throw std::invalid_argument(
        "make_subnet_spec_from_model: dt must be finite and > 0");
  }
  if (n_modes <= 0) {
    throw std::invalid_argument(
        "make_subnet_spec_from_model: n_modes must be > 0");
  }
  const bool valid_modes =
      (n_modes == mi->n_modes) ||
      (mi->derived_kind != DerivedKind::None && n_modes > 0 &&
       (tvb::models::kDefaultReducedSetNu % n_modes) == 0 &&
       (tvb::models::kDefaultReducedSetNv % n_modes) == 0);
  if (!valid_modes) {
    throw std::invalid_argument(
        "make_subnet_spec_from_model: n_modes (" + std::to_string(n_modes) +
        ") invalid for model '" + model_name + "' (expected " +
        std::to_string(mi->n_modes) + ")");
  }
  if (!detail::valid_integrator(integrator)) {
    throw std::invalid_argument(
        "make_subnet_spec_from_model: invalid IntegratorKind");
  }

  SubnetSpec spec;
  spec.name = name;
  spec.model_name = mi->name;
  spec.model_id = mi->id;
  spec.n_nodes = n_nodes;
  spec.n_modes = n_modes;
  spec.dt = dt;
  spec.integrator = integrator;
  spec.accum_mode = AccumMode::Auto;
  spec.params = mi->default_params;

  if (!mi->stvar_indices.empty()) {
    for (int sv : mi->stvar_indices) {
      if (sv >= 0 && sv < mi->n_svar) {
        spec.voi_specs.push_back(VoiTerm{VoiOp::Select, sv, 0});
      }
    }
  }
  if (spec.voi_specs.empty() && !mi->cvar_indices.empty()) {
    for (int cv : mi->cvar_indices) {
      if (cv >= 0 && cv < mi->n_svar) {
        spec.voi_specs.push_back(VoiTerm{VoiOp::Select, cv, 0});
      }
    }
  }
  if (spec.voi_specs.empty() && mi->n_svar > 0) {
    spec.voi_specs.push_back(VoiTerm{VoiOp::Select, 0, 0});
  }

  return spec;
}

size_t MosaicBuilder::add_region_subnet(const std::string &name,
                                        const std::string &model_name,
                                        int n_nodes, double dt,
                                        IntegratorKind integrator, int n_modes,
                                        const std::vector<float> &params) {
  SubnetSpec sn = make_subnet_spec_from_model(model_name, n_nodes, dt,
                                              integrator, n_modes, name);
  if (!params.empty()) {
    const ModelInfo *mi = ModelRegistry::instance().find_by_name(model_name);
    validate_finite_params(params, n_nodes, mi->n_parm,
                           "MosaicBuilder::add_region_subnet");
    sn.params = params;
  }
  spec_.subnets.push_back(std::move(sn));
  return spec_.subnets.size() - 1u;
}

size_t MosaicBuilder::add_surface_subnet(
    const std::string &name, const std::string &model_name, int n_vertices,
    double dt, IntegratorKind integrator,
    const std::vector<int32_t> &region_mapping, int n_modes,
    const std::vector<float> &params) {
  SubnetSpec sn = make_subnet_spec_from_model(model_name, n_vertices, dt,
                                              integrator, n_modes, name);
  if (!params.empty()) {
    const ModelInfo *mi = ModelRegistry::instance().find_by_name(model_name);
    validate_finite_params(params, n_vertices, mi->n_parm,
                           "MosaicBuilder::add_surface_subnet");
    sn.params = params;
  }
  if (!region_mapping.empty()) {
    if (region_mapping.size() != static_cast<size_t>(n_vertices)) {
      throw std::invalid_argument(
          "MosaicBuilder::add_surface_subnet: region_mapping size != n_vertices");
    }
    int32_t max_roi = -1;
    for (int32_t r : region_mapping) {
      if (r < 0) {
        throw std::out_of_range(
            "MosaicBuilder::add_surface_subnet: negative region_mapping entry");
      }
      if (r > max_roi) max_roi = r;
    }
    sn.surface_map.n_rois = static_cast<int>(max_roi) + 1;
    sn.surface_map.n_vertices = n_vertices;
    sn.surface_map.region_mapping = region_mapping;
  }
  spec_.subnets.push_back(std::move(sn));
  return spec_.subnets.size() - 1u;
}

size_t MosaicBuilder::connect_dense(const std::string &name, int src_subnet,
                                    int tgt_subnet,
                                    tvb::Span<const float> weights,
                                    tvb::Span<const float> lengths, float cv,
                                    CouplingKind coupling,
                                    tvb::Span<const float> coupling_params,
                                    float scale, float weight_threshold) {
  if (src_subnet < 0 ||
      static_cast<size_t>(src_subnet) >= spec_.subnets.size()) {
    throw std::out_of_range(
        "MosaicBuilder::connect_dense: src_subnet out of range");
  }
  if (tgt_subnet < 0 ||
      static_cast<size_t>(tgt_subnet) >= spec_.subnets.size()) {
    throw std::out_of_range(
        "MosaicBuilder::connect_dense: tgt_subnet out of range");
  }
  if (!std::isfinite(weight_threshold) || weight_threshold < 0.0f) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_dense: weight_threshold must be finite and >= 0");
  }

  const int src_n = spec_.subnets[static_cast<size_t>(src_subnet)].n_nodes;
  const int tgt_n = spec_.subnets[static_cast<size_t>(tgt_subnet)].n_nodes;
  const size_t dense_sz = detail::checked_mul(
      static_cast<size_t>(tgt_n), static_cast<size_t>(src_n),
      "MosaicBuilder::connect_dense");
  if (!weights.empty() && weights.data() == nullptr) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_dense: weights data must not be null");
  }
  if (!lengths.empty() && lengths.data() == nullptr) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_dense: lengths data must not be null");
  }
  if (!coupling_params.empty() && coupling_params.data() == nullptr) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_dense: coupling_params data must not be null");
  }
  if (weights.size() != dense_sz) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_dense: weights size must equal tgt_n * src_n");
  }
  const bool has_lengths = !lengths.empty();
  if (has_lengths && lengths.size() != dense_sz) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_dense: lengths must be empty or match weights size");
  }

  std::vector<int32_t> indptr(static_cast<size_t>(tgt_n) + 1u, 0);
  std::vector<int32_t> indices;
  std::vector<float> csr_weights;
  std::vector<float> csr_lengths;

  for (int r = 0; r < tgt_n; ++r) {
    for (int c = 0; c < src_n; ++c) {
      const size_t off =
          static_cast<size_t>(r) * static_cast<size_t>(src_n) +
          static_cast<size_t>(c);
      const float w = weights[off];
      if (!std::isfinite(w)) {
        throw std::invalid_argument(
            "MosaicBuilder::connect_dense: weights must be finite");
      }
      if (has_lengths) {
        const float lv = lengths[off];
        if (!std::isfinite(lv) || lv < 0.0f) {
          throw std::invalid_argument(
              "MosaicBuilder::connect_dense: lengths must be finite and >= 0");
        }
      }
      if (std::fabs(w) > weight_threshold) {
        indices.push_back(static_cast<int32_t>(c));
        csr_weights.push_back(w);
        if (has_lengths) {
          csr_lengths.push_back(lengths[off]);
        }
      }
    }
    if (indices.size() >
        static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      throw std::overflow_error(
          "MosaicBuilder::connect_dense: CSR nnz exceeds int32_t range");
    }
    indptr[static_cast<size_t>(r) + 1u] = static_cast<int32_t>(indices.size());
  }

  return connect_csr(
      name, src_subnet, tgt_subnet, std::move(indptr), std::move(indices),
      std::move(csr_weights), std::move(csr_lengths), cv, coupling,
      std::vector<float>(coupling_params.begin(), coupling_params.end()), scale);
}

size_t MosaicBuilder::connect_csr(const std::string &name, int src_subnet,
                                  int tgt_subnet, std::vector<int32_t> indptr,
                                  std::vector<int32_t> indices,
                                  std::vector<float> weights,
                                  std::vector<float> lengths, float cv,
                                  CouplingKind coupling,
                                  const std::vector<float> &coupling_params,
                                  float scale) {
  if (src_subnet < 0 ||
      static_cast<size_t>(src_subnet) >= spec_.subnets.size()) {
    throw std::out_of_range(
        "MosaicBuilder::connect_csr: src_subnet out of range");
  }
  if (tgt_subnet < 0 ||
      static_cast<size_t>(tgt_subnet) >= spec_.subnets.size()) {
    throw std::out_of_range(
        "MosaicBuilder::connect_csr: tgt_subnet out of range");
  }
  if (!detail::valid_coupling_kind(coupling)) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_csr: invalid CouplingKind");
  }
  if (!std::isfinite(cv) || cv < 0.0f) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_csr: cv must be finite and >= 0");
  }
  if (!std::isfinite(scale)) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_csr: scale must be finite");
  }

  const SubnetSpec &src = spec_.subnets[static_cast<size_t>(src_subnet)];
  const SubnetSpec &tgt = spec_.subnets[static_cast<size_t>(tgt_subnet)];

  if (indptr.size() != static_cast<size_t>(tgt.n_nodes) + 1u) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_csr: indptr size must be tgt.n_nodes + 1");
  }
  if (indptr[0] != 0) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_csr: indptr[0] must be 0");
  }
  for (size_t r = 0; r < static_cast<size_t>(tgt.n_nodes); ++r) {
    if (indptr[r + 1u] < indptr[r]) {
      throw std::invalid_argument(
          "MosaicBuilder::connect_csr: indptr must be monotonic");
    }
  }
  const size_t nnz = static_cast<size_t>(indptr.back());
  if (indices.size() != nnz || weights.size() != nnz) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_csr: indices and weights size must match indptr.back()");
  }
  if (!lengths.empty() && lengths.size() != nnz) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_csr: lengths must be empty or match indptr.back()");
  }
  for (size_t e = 0; e < nnz; ++e) {
    if (indices[e] < 0 || indices[e] >= src.n_nodes) {
      throw std::out_of_range(
          "MosaicBuilder::connect_csr: CSR source index out of range");
    }
    if (!std::isfinite(weights[e])) {
      throw std::invalid_argument(
          "MosaicBuilder::connect_csr: weights must be finite");
    }
  }

  std::vector<int32_t> idelays(nnz, 0);
  if (!lengths.empty()) {
    for (size_t e = 0; e < nnz; ++e) {
      const float lv = lengths[e];
      if (!std::isfinite(lv) || lv < 0.0f) {
        throw std::invalid_argument(
            "MosaicBuilder::connect_csr: lengths must be finite and >= 0");
      }
      if (cv > 0.0f) {
        const double raw_d = std::floor(
            static_cast<double>(lv) / (static_cast<double>(cv) * src.dt) + 0.5);
        if (!std::isfinite(raw_d) || raw_d < 0.0 ||
            raw_d >= static_cast<double>(kMaxHorizon)) {
          throw std::invalid_argument(
              "MosaicBuilder::connect_csr: computed idelay out of range");
        }
        idelays[e] = static_cast<int32_t>(raw_d);
      }
    }
  }

  std::vector<float> eff_cparams = coupling_params.empty()
                                       ? default_coupling_params_for(coupling)
                                       : coupling_params;
  if (eff_cparams.size() < detail::min_coupling_params(coupling)) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_csr: insufficient coupling_params for CouplingKind");
  }
  for (float cpv : eff_cparams) {
    if (!std::isfinite(cpv)) {
      throw std::invalid_argument(
          "MosaicBuilder::connect_csr: coupling_params must be finite");
    }
  }

  const ModelInfo *src_mi = find_subnet_model_info(src);
  const ModelInfo *tgt_mi = find_subnet_model_info(tgt);
  const int src_cvar0 =
      (src_mi != nullptr && !src_mi->cvar_indices.empty())
          ? src_mi->cvar_indices[0]
          : 0;
  const int tgt_cvar0 =
      (tgt_mi != nullptr && !tgt_mi->cvar_indices.empty())
          ? tgt_mi->cvar_indices[0]
          : 0;

  ChannelSpec ch;
  if ((coupling == CouplingKind::SigmoidalJansenRit ||
       coupling == CouplingKind::PreSigmoidalClassicDynamic ||
       coupling == CouplingKind::PreSigmoidalMosaicDynamic) &&
      src_mi != nullptr && src_mi->cvar_indices.size() >= 2u) {
    ch.src_cvars = {src_mi->cvar_indices[0], src_mi->cvar_indices[1]};
  } else {
    ch.src_cvars = {src_cvar0};
  }
  ch.tgt_cvar = 0;
  ch.target_scale = 1.0f;
  ch.tgt_state_cvar = tgt_cvar0;

  ProjectionSpec proj;
  proj.name = name;
  proj.src_subnet = src_subnet;
  proj.tgt_subnet = tgt_subnet;
  proj.weights = std::move(weights);
  proj.indices = std::move(indices);
  proj.indptr = std::move(indptr);
  proj.idelays = std::move(idelays);
  proj.lengths = std::move(lengths);
  proj.cv = cv;
  proj.coupling_kind = coupling;
  proj.coupling_params = std::move(eff_cparams);
  proj.scale = scale;
  proj.channels.push_back(std::move(ch));

  spec_.projections.push_back(std::move(proj));
  return spec_.projections.size() - 1u;
}

void MosaicBuilder::connect_surface_local(int subnet_idx,
                                          const tvb::gdist::GeodesicMesh &mesh,
                                          double cutoff_mm, double sigma_mm,
                                          float amplitude, CouplingKind coupling,
                                          int local_order) {
  (void)coupling;
  (void)local_order;
  if (subnet_idx < 0 ||
      static_cast<size_t>(subnet_idx) >= spec_.subnets.size()) {
    throw std::out_of_range(
        "MosaicBuilder::connect_surface_local: subnet_idx out of range");
  }
  if (!std::isfinite(cutoff_mm) || cutoff_mm <= 0.0) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_surface_local: cutoff_mm must be finite and > 0");
  }
  if (!std::isfinite(sigma_mm) || sigma_mm <= 0.0) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_surface_local: sigma_mm must be finite and > 0");
  }
  if (!std::isfinite(amplitude)) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_surface_local: amplitude must be finite");
  }
  if (local_order < 1) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_surface_local: local_order must be >= 1");
  }

  SubnetSpec &sn = spec_.subnets[static_cast<size_t>(subnet_idx)];
  const size_t n_verts = mesh.num_vertices();
  if (n_verts != static_cast<size_t>(sn.n_nodes)) {
    throw std::invalid_argument(
        "MosaicBuilder::connect_surface_local: mesh vertex count != subnet n_nodes");
  }

  const tvb::gdist::CscMatrixData csc =
      tvb::gdist::local_gdist_matrix_csc(mesh, cutoff_mm);
  const size_t nnz = csc.data.size();
  if (nnz > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    throw std::overflow_error(
        "MosaicBuilder::connect_surface_local: nnz exceeds int32_t range");
  }

  // Convert CSC -> CSR while evaluating the Gaussian kernel exp(-0.5 * (d/sigma)^2).
  std::vector<size_t> row_counts(n_verts, 0u);
  auto csc_indptr = [&](size_t col) -> size_t {
    return csc.uses_i64 ? static_cast<size_t>(csc.indptr_i64[col])
                        : static_cast<size_t>(csc.indptr_i32[col]);
  };
  auto csc_row = [&](size_t nz) -> size_t {
    return csc.uses_i64 ? static_cast<size_t>(csc.indices_i64[nz])
                        : static_cast<size_t>(csc.indices_i32[nz]);
  };

  for (size_t nz = 0; nz < nnz; ++nz) {
    const size_t r = csc_row(nz);
    if (r >= n_verts) {
      throw std::out_of_range(
          "MosaicBuilder::connect_surface_local: CSC row index out of range");
    }
    ++row_counts[r];
  }

  std::vector<int32_t> csr_indptr(n_verts + 1u, 0);
  std::vector<size_t> write_pos(n_verts, 0u);
  size_t acc = 0u;
  for (size_t r = 0; r < n_verts; ++r) {
    csr_indptr[r] = static_cast<int32_t>(acc);
    write_pos[r] = acc;
    acc += row_counts[r];
  }
  csr_indptr[n_verts] = static_cast<int32_t>(acc);

  std::vector<int32_t> csr_indices(acc, 0);
  std::vector<double> csr_raw_weights(acc, 0.0);
  const double inv_2sig2 = 0.5 / (sigma_mm * sigma_mm);
  for (size_t col = 0; col < n_verts; ++col) {
    const size_t p0 = csc_indptr(col);
    const size_t p1 = csc_indptr(col + 1u);
    for (size_t nz = p0; nz < p1; ++nz) {
      const size_t r = csc_row(nz);
      const double d = csc.data[nz];
      const double g = std::exp(-(d * d) * inv_2sig2);
      const size_t dst = write_pos[r]++;
      csr_indices[dst] = static_cast<int32_t>(col);
      csr_raw_weights[dst] = g;
    }
  }

  // Row-normalize and scale by amplitude.
  std::vector<float> csr_weights(acc, 0.0f);
  for (size_t r = 0; r < n_verts; ++r) {
    const size_t i0 = static_cast<size_t>(csr_indptr[r]);
    const size_t i1 = static_cast<size_t>(csr_indptr[r + 1u]);
    double row_sum = 0.0;
    for (size_t nz = i0; nz < i1; ++nz) {
      row_sum += csr_raw_weights[nz];
    }
    const double scale_r =
        (row_sum > 0.0) ? (static_cast<double>(amplitude) / row_sum) : 0.0;
    for (size_t nz = i0; nz < i1; ++nz) {
      csr_weights[nz] = static_cast<float>(csr_raw_weights[nz] * scale_r);
    }
  }

  sn.local_coupling.indptr = std::move(csr_indptr);
  sn.local_coupling.indices = std::move(csr_indices);
  sn.local_coupling.weights = std::move(csr_weights);
  sn.local_coupling.sources.clear();

  const ModelInfo *mi = find_subnet_model_info(sn);
  if (mi != nullptr && !mi->local_coupling_sources.empty()) {
    sn.local_coupling.sources.reserve(mi->local_coupling_sources.size());
    for (const auto &src_meta : mi->local_coupling_sources) {
      sn.local_coupling.sources.push_back(
          LocalSourceTerm{src_meta.kind, src_meta.svar_a, src_meta.svar_b});
    }
  } else {
    const int cvar0 = (mi != nullptr && !mi->cvar_indices.empty())
                          ? mi->cvar_indices[0]
                          : 0;
    sn.local_coupling.sources.push_back(
        LocalSourceTerm{LocalSourceKind::StateVar, cvar0, -1});
  }
}

size_t MosaicBuilder::add_monitor_raw(double period,
                                      const std::vector<int> &voi_indices,
                                      MonitorScope scope, int subnet_idx) {
  if (!std::isfinite(period) || period < 0.0) {
    throw std::invalid_argument(
        "MosaicBuilder::add_monitor_raw: period must be finite and >= 0");
  }
  MonitorSpec ms;
  ms.kind = MonitorKind::Raw;
  ms.scope = scope;
  ms.subnet_idx = subnet_idx;
  ms.period = period;
  ms.voi_indices = voi_indices;
  ms.sample_mode = SampleMode::Point;
  monitors_.push_back(std::move(ms));
  return monitors_.size() - 1u;
}

size_t MosaicBuilder::add_monitor_temporal_average(
    double period, const std::vector<int> &voi_indices, MonitorScope scope,
    int subnet_idx) {
  if (!std::isfinite(period) || period <= 0.0) {
    throw std::invalid_argument(
        "MosaicBuilder::add_monitor_temporal_average: period must be finite and > 0");
  }
  MonitorSpec ms;
  ms.kind = MonitorKind::TemporalAverage;
  ms.scope = scope;
  ms.subnet_idx = subnet_idx;
  ms.period = period;
  ms.voi_indices = voi_indices;
  ms.sample_mode = SampleMode::WindowAverage;
  monitors_.push_back(std::move(ms));
  return monitors_.size() - 1u;
}

size_t MosaicBuilder::add_monitor_bold(double period,
                                       const std::vector<int> &voi_indices,
                                       MonitorScope scope, int subnet_idx) {
  if (!std::isfinite(period) || period <= 0.0) {
    throw std::invalid_argument(
        "MosaicBuilder::add_monitor_bold: period must be finite and > 0");
  }
  MonitorSpec ms;
  ms.kind = MonitorKind::Bold;
  ms.scope = scope;
  ms.subnet_idx = subnet_idx;
  ms.period = period;
  ms.voi_indices = voi_indices;
  ms.sample_mode = SampleMode::Point;
  ms.hrf_kernel = build_default_bold_hrf_kernel();
  ms.interim_istep = 0;
  ms.hrf_first_order = true;
  ms.hrf_k1_v0 = 5.6 * 0.02;
  monitors_.push_back(std::move(ms));
  return monitors_.size() - 1u;
}

size_t MosaicBuilder::add_monitor_eeg(double period,
                                      const std::vector<float> &gain,
                                      int n_sensors,
                                      const std::vector<int> &voi_indices) {
  if (!std::isfinite(period) || period <= 0.0) {
    throw std::invalid_argument(
        "MosaicBuilder::add_monitor_eeg: period must be finite and > 0");
  }
  if (n_sensors <= 0) {
    throw std::invalid_argument(
        "MosaicBuilder::add_monitor_eeg: n_sensors must be > 0");
  }
  MonitorSpec ms;
  ms.kind = MonitorKind::EEG;
  ms.scope = MonitorScope::Global;
  ms.subnet_idx = 0;
  ms.period = period;
  ms.voi_indices = voi_indices;
  ms.sample_mode = SampleMode::WindowAverage;
  ms.mode_reduction = ModeReduction::Sum;
  ms.gain = gain;
  ms.n_sensors = n_sensors;
  monitors_.push_back(std::move(ms));
  return monitors_.size() - 1u;
}

MosaicBuilder::BuiltSpec MosaicBuilder::build() const {
  BuiltSpec out;
  out.network = spec_;
  out.monitors = monitors_;
  out.compiled = compile_network(out.network);
  out.plan = plan_monitors(out.compiled, out.monitors);
  return out;
}

}  // namespace tvb::ir
