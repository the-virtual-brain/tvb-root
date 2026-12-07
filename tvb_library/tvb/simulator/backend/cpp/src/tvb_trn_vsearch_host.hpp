#pragma once
// Shared host-side helpers for GPU VisualSearchTrainer backends (`vulkan`, `metal`).
// Pure C++17: LayerNorm, fixation sensory preprocessing, ROI readouts,
// passive/active loss & GAE surrogate gradients, and training stage loops.

#include "tvb_trn_ir.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace tvb::trn::vsearch_host {

inline void validate_vsearch_config(const VisualSearchConfig &cfg, const char *backend_name) {
  auto fail = [&](const std::string &msg) {
    throw std::invalid_argument(std::string(backend_name) + ": " + msg);
  };
  if (cfg.n_regions < 1 || cfg.n_regions > 1024) fail("n_regions must be in [1, 1024]");
  if (cfg.n_heads < 1) fail("n_heads must be >= 1");
  if (cfg.d_k < 1 || cfg.d_k > 64) fail("d_k must be in [1, 64]");
  if (cfg.d_v < 1 || cfg.d_v > 64) fail("d_v must be in [1, 64]");
  if (cfg.d_model < 1 || cfg.d_model > 128) fail("d_model must be in [1, 128]");
  if (cfg.steps_per_token < 1) fail("steps_per_token must be >= 1");
  if (cfg.n_tasks < 1) fail("n_tasks must be >= 1");
  if (cfg.n_classes < 1 || cfg.n_classes > 32) fail("n_classes must be in [1, 32]");
  if (cfg.periph_grid < 1 || cfg.periph_grid > 16) fail("periph_grid must be in [1, 16]");
  if (cfg.fovea_c1 < 1 || cfg.fovea_c1 > 64) fail("fovea_c1 must be in [1, 64]");
  if (cfg.fovea_c2 < 1 || cfg.fovea_c2 > 64) fail("fovea_c2 must be in [1, 64]");
  if (cfg.periph_channels < 1 || cfg.periph_channels > 64) fail("periph_channels must be in [1, 64]");
  if (cfg.patch_size < 2 || (cfg.patch_size % 2) != 0) fail("patch_size must be even and >= 2");
  if (cfg.image_size < cfg.patch_size || (cfg.image_size % cfg.periph_grid) != 0) {
    fail("image_size must be >= patch_size and divisible by periph_grid");
  }
  if (cfg.ior_suppression > 0.0f && cfg.action_mode == "delta" && cfg.image_size < 16) {
    fail("dorsal IOR in delta mode requires image_size >= 16");
  }
  const int r_rois[7] = {cfg.roi_r_v1, cfg.roi_r_v2, cfg.roi_r_fef, cfg.roi_r_pcip,
                         cfg.roi_r_tci, cfg.roi_r_pfc, cfg.roi_r_cca};
  for (int r : r_rois) {
    if (r < 0 || r >= cfg.n_regions) fail("right cortical ROI anchor out of [0, n_regions)");
  }
  if (cfg.bilateral_mode) {
    const int l_rois[7] = {cfg.roi_l_v1, cfg.roi_l_v2, cfg.roi_l_fef, cfg.roi_l_pcip,
                           cfg.roi_l_tci, cfg.roi_l_pfc, cfg.roi_l_cca};
    for (int r : l_rois) {
      if (r < 0 || r >= cfg.n_regions) fail("left cortical ROI anchor out of [0, n_regions)");
    }
  }
}

struct HostReadoutOffsets {
  uint32_t off_haw = 0, off_hab = 0;
  uint32_t off_hsw = 0, off_hsb = 0, off_lstd = 0;
  uint32_t off_hvw = 0, off_hvb = 0;
  uint32_t off_hpw = 0, off_hpb = 0;

  uint32_t goff_haw = 0xFFFFFFFFu, goff_hab = 0xFFFFFFFFu;
  uint32_t goff_hsw = 0xFFFFFFFFu, goff_hsb = 0xFFFFFFFFu, goff_lstd = 0xFFFFFFFFu;
  uint32_t goff_hvw = 0xFFFFFFFFu, goff_hvb = 0xFFFFFFFFu;
  uint32_t goff_hpw = 0xFFFFFFFFu, goff_hpb = 0xFFFFFFFFu;
};

inline void ln_fwd(const float *x, const float *gamma, const float *beta,
                   float *y, float *xn_out, float *is_out, int D, float eps = 1e-5f) {
  double sum = 0.0;
  for (int d = 0; d < D; ++d) sum += x[d];
  const float mean = static_cast<float>(sum / static_cast<double>(D));
  double vs = 0.0;
  for (int d = 0; d < D; ++d) {
    const double df = static_cast<double>(x[d]) - mean;
    vs += df * df;
  }
  const float is = 1.0f / std::sqrt(static_cast<float>(vs / static_cast<double>(D)) + eps);
  if (is_out) *is_out = is;
  for (int d = 0; d < D; ++d) {
    const float xn = (x[d] - mean) * is;
    if (xn_out) xn_out[d] = xn;
    y[d] = (gamma && beta) ? (xn * gamma[d] + beta[d]) : xn;
  }
}

inline void ln_bwd_acc(const float *dy, const float *xn, float is,
                       float *dx_out, int D) {
  double sg = 0.0, sgxn = 0.0;
  for (int d = 0; d < D; ++d) {
    sg += dy[d];
    sgxn += static_cast<double>(dy[d]) * xn[d];
  }
  const float inv_d = 1.0f / static_cast<float>(D);
  for (int d = 0; d < D; ++d) {
    dx_out[d] += is * (dy[d] - inv_d * (static_cast<float>(sg) + xn[d] * static_cast<float>(sgxn)));
  }
}

inline void prepare_fixation_inputs(
    const VisualSearchConfig &cfg, uint32_t per_in_stride,
    const float *images, int B, const int32_t *task_ids,
    const float *pos_seq, int pos_stride_t, int pos_stride_N,
    float cue_scale, bool blank_img,
    std::vector<float> &vis_prev, std::vector<float> &vis_now,
    float *ep_dst, float *pat_dst, float *per_dst) {
  const int P = cfg.patch_size, G = cfg.periph_grid, GG = G * G;
  const int cp_in = cfg.use_periph_radial ? 17 : 15;
  const int nb = cfg.bilateral_mode ? 2 : 1;
  const bool sym_motor = cfg.bilateral_mode && cfg.symmetric_motor;
  const size_t patch_elems = static_cast<size_t>(P) * P * 3;
  const size_t img_elems = static_cast<size_t>(cfg.image_size) * cfg.image_size * 3;

  for (int b = 0; b < B; ++b) {
    float px = 0.0f, py = 0.0f;
    if (!blank_img && pos_seq) {
      const size_t pidx = (static_cast<size_t>(b) * pos_stride_N + pos_stride_t) * 2u;
      px = pos_seq[pidx + 0u];
      py = pos_seq[pidx + 1u];
    }
    float fpres = 0.0f;
    float *pd = pat_dst + static_cast<size_t>(b) * patch_elems;
    if (blank_img) {
      std::fill_n(pd, patch_elems, 0.0f);
    } else {
      detail::extract_patch_one(images + static_cast<size_t>(b) * img_elems,
                                cfg.image_size, cfg.image_size, 3, px, py, P, pd, fpres);
    }
    if (sym_motor) {
      float *pd_l = pat_dst + static_cast<size_t>(B + b) * patch_elems;
      if (blank_img) {
        std::fill_n(pd_l, patch_elems, 0.0f);
      } else {
        for (int yy = 0; yy < P; ++yy) {
          for (int xx = 0; xx < P; ++xx) {
            const float *src_px = pd + (static_cast<size_t>(yy) * P + (P - 1 - xx)) * 3u;
            float *dst_px = pd_l + (static_cast<size_t>(yy) * P + xx) * 3u;
            dst_px[0] = src_px[0]; dst_px[1] = src_px[1]; dst_px[2] = src_px[2];
          }
        }
      }
    }

    float *vp = vis_prev.data() + static_cast<size_t>(b) * GG;
    float *vn = vis_now.data() + static_cast<size_t>(b) * GG;
    if (blank_img) {
      std::fill_n(vn, GG, 0.0f);
    } else {
      detail::update_visited_foot_one(G, cfg.image_size, px, py,
                                      (pos_stride_t == 0) ? nullptr : vp, vn);
      std::copy_n(vn, GG, vp);
    }

    float per_pres[2] = {0.0f, 0.0f}, per_isum[2] = {1.0f / 1e-5f, 1.0f / 1e-5f};
    for (int bi = 0; bi < nb; ++bi) {
      const int hemi = cfg.bilateral_mode ? (bi == 0 ? -1 : +1) : 0;
      const bool mir = sym_motor && (bi == 1);
      float *pin = per_dst + (static_cast<size_t>(b) * per_in_stride) + static_cast<size_t>(bi) * GG * (cp_in + 1);
      float *pmsk = pin + static_cast<size_t>(GG) * cp_in;
      if (blank_img) {
        std::fill_n(pin, static_cast<size_t>(GG) * cp_in, 0.0f);
        std::fill_n(pmsk, GG, 0.0f);
      } else {
        detail::compute_periph_features_one(
            images + static_cast<size_t>(b) * img_elems, cfg.image_size, cfg.image_size,
            3, G, px, py, vn, cfg.use_periph_radial, hemi, pin, pmsk,
            per_isum[bi], per_pres[bi], mir, cfg.ior_suppression);
      }
    }

    float *ef = ep_dst + static_cast<size_t>(b) * 12u;
    ef[0] = static_cast<float>(task_ids[b]);
    ef[1] = px;
    ef[2] = py;
    ef[3] = cue_scale;
    ef[4] = fpres;
    ef[5] = per_pres[0];
    ef[6] = per_pres[1];
    ef[7] = per_isum[0];
    ef[8] = per_isum[1];
    ef[9] = 0.0f; ef[10] = 0.0f; ef[11] = 0.0f;
    if (sym_motor) {
      std::copy_n(ef, 12u, ep_dst + static_cast<size_t>(B + b) * 12u);
    }
  }
}

inline void prepare_segment_inputs(
    const VisualSearchConfig &cfg, uint32_t per_in_stride,
    const float *images_nimg, const int32_t *img_idx_b, int B, const int32_t *task_ids_b,
    const float *pos_b2, const float *vis_bg, float cue_scale,
    float *ep_dst, float *pat_dst, float *per_dst) {
  const int P = cfg.patch_size, G = cfg.periph_grid, GG = G * G;
  const int cp_in = cfg.use_periph_radial ? 17 : 15;
  const int nb = cfg.bilateral_mode ? 2 : 1;
  const bool sym_motor = cfg.bilateral_mode && cfg.symmetric_motor;
  const size_t patch_elems = static_cast<size_t>(P) * P * 3;
  const size_t img_elems = static_cast<size_t>(cfg.image_size) * cfg.image_size * 3;

  std::vector<float> zero_vis;
  if (!vis_bg) zero_vis.assign(GG, 0.0f);

  for (int b = 0; b < B; ++b) {
    const int idx = img_idx_b ? img_idx_b[b] : -1;
    const bool blank_img = (idx < 0) || (images_nimg == nullptr);
    const float *img_b = blank_img ? nullptr : (images_nimg + static_cast<size_t>(idx) * img_elems);
    const float px = pos_b2 ? pos_b2[static_cast<size_t>(b) * 2 + 0] : 0.0f;
    const float py = pos_b2 ? pos_b2[static_cast<size_t>(b) * 2 + 1] : 0.0f;
    float fpres = 0.0f;
    float *pd = pat_dst + static_cast<size_t>(b) * patch_elems;
    if (blank_img) {
      std::fill_n(pd, patch_elems, 0.0f);
    } else {
      detail::extract_patch_one(img_b, cfg.image_size, cfg.image_size, 3, px, py, P, pd, fpres);
    }
    if (sym_motor) {
      float *pd_l = pat_dst + static_cast<size_t>(B + b) * patch_elems;
      if (blank_img) {
        std::fill_n(pd_l, patch_elems, 0.0f);
      } else {
        for (int yy = 0; yy < P; ++yy) {
          for (int xx = 0; xx < P; ++xx) {
            const float *src_px = pd + (static_cast<size_t>(yy) * P + (P - 1 - xx)) * 3u;
            float *dst_px = pd_l + (static_cast<size_t>(yy) * P + xx) * 3u;
            dst_px[0] = src_px[0]; dst_px[1] = src_px[1]; dst_px[2] = src_px[2];
          }
        }
      }
    }

    const float *vn = vis_bg ? (vis_bg + static_cast<size_t>(b) * GG) : zero_vis.data();
    float per_pres[2] = {0.0f, 0.0f}, per_isum[2] = {1.0f / 1e-5f, 1.0f / 1e-5f};
    for (int bi = 0; bi < nb; ++bi) {
      const int hemi = cfg.bilateral_mode ? (bi == 0 ? -1 : +1) : 0;
      const bool mir = sym_motor && (bi == 1);
      float *pin = per_dst + (static_cast<size_t>(b) * per_in_stride) + static_cast<size_t>(bi) * GG * (cp_in + 1);
      float *pmsk = pin + static_cast<size_t>(GG) * cp_in;
      if (blank_img) {
        std::fill_n(pin, static_cast<size_t>(GG) * cp_in, 0.0f);
        std::fill_n(pmsk, GG, 0.0f);
      } else {
        detail::compute_periph_features_one(
            img_b, cfg.image_size, cfg.image_size,
            3, G, px, py, vn, cfg.use_periph_radial, hemi, pin, pmsk,
            per_isum[bi], per_pres[bi], mir, cfg.ior_suppression);
      }
    }

    float *ef = ep_dst + static_cast<size_t>(b) * 12u;
    ef[0] = static_cast<float>(task_ids_b[b]);
    ef[1] = px;
    ef[2] = py;
    ef[3] = cue_scale;
    ef[4] = fpres;
    ef[5] = per_pres[0];
    ef[6] = per_pres[1];
    ef[7] = per_isum[0];
    ef[8] = per_isum[1];
    ef[9] = 0.0f; ef[10] = 0.0f; ef[11] = 0.0f;
    if (sym_motor) {
      std::copy_n(ef, 12u, ep_dst + static_cast<size_t>(B + b) * 12u);
    }
  }
}

inline void compute_dorsal_ior_step_one(
    int H, int W, const float *img_b, float px, float py,
    float mu0, float mu1, float ior_supp, bool deterministic, float eps0, float eps1,
    const float *vis16_prev, float *vis16_out, float &nx_out, float &ny_out) {
  const int ch16 = H / 16, cw16 = W / 16;
  const float inv_cell = 1.0f / static_cast<float>(ch16 * cw16);
  float pri[256], gx_arr[256], gy_arr[256];
  float p_max = -1e30f;
  for (int y16 = 0; y16 < 16; ++y16) {
    const float gy = ((static_cast<float>(y16 * ch16) + static_cast<float>(ch16) * 0.5f) / static_cast<float>(H)) * 2.0f - 1.0f;
    for (int x16 = 0; x16 < 16; ++x16) {
      const float gx = ((static_cast<float>(x16 * cw16) + static_cast<float>(cw16) * 0.5f) / static_cast<float>(W)) * 2.0f - 1.0f;
      double csum = 0.0;
      for (int ty = 0; ty < ch16; ++ty) {
        const float *row = img_b + (static_cast<size_t>(y16 * ch16 + ty) * W + x16 * cw16) * 3u;
        for (int tx = 0; tx < cw16; ++tx) {
          csum += row[tx * 3 + 0] + row[tx * 3 + 1] + row[tx * 3 + 2];
        }
      }
      const float sal = static_cast<float>(csum) * inv_cell;
      const float dx = gx - px, dy = gy - py;
      const float foot16 = std::exp(-10.0f * (dx * dx + dy * dy));
      const int idx = y16 * 16 + x16;
      const float v16 = vis16_prev ? std::max(vis16_prev[idx], foot16) : foot16;
      if (vis16_out) vis16_out[idx] = v16;
      const float fef_bias = 1.0f + 0.25f * std::tanh(mu0 * gx + mu1 * gy);
      const float pm = sal * std::max(1.0f - ior_supp * v16, 0.02f) * fef_bias;
      pri[idx] = pm;
      gx_arr[idx] = gx;
      gy_arr[idx] = gy;
      if (pm > p_max) p_max = pm;
    }
  }
  double w_sum = 0.0, sx = 0.0, sy = 0.0;
  for (int idx = 0; idx < 256; ++idx) {
    if (pri[idx] > 1e-4f) {
      const double w = std::exp(static_cast<double>((pri[idx] - p_max) / 0.008f));
      w_sum += w;
      sx += w * gx_arr[idx];
      sy += w * gy_arr[idx];
    }
  }
  float peak_x = px, peak_y = py;
  if (w_sum > 1e-6) {
    peak_x = static_cast<float>(sx / (w_sum + 1e-8));
    peak_y = static_cast<float>(sy / (w_sum + 1e-8));
  }
  if (deterministic) {
    nx_out = std::max(-0.75f, std::min(0.75f, peak_x));
    ny_out = std::max(-0.75f, std::min(0.75f, peak_y));
  } else {
    nx_out = std::max(-0.75f, std::min(0.75f, peak_x + 0.03f * eps0));
    ny_out = std::max(-0.75f, std::min(0.75f, peak_y + 0.03f * eps1));
  }
}

inline void readouts_fwd(
    const VisualSearchConfig &cfg, const float *params_ptr, const HostReadoutOffsets &ro,
    const float *y_fin, float *logits_out, float *sacc_out, float *val_out,
    bool need_lo, bool need_act, bool need_val) {
  const int D = cfg.d_model, hm = cfg.bilateral_mode ? 2 : 1;
  // Order: [0]=Tci, [1]=Pfc, [2]=Fef, [3]=Pcip, [4]=Cca
  const int r_rois[5] = {cfg.roi_r_tci, cfg.roi_r_pfc, cfg.roi_r_fef, cfg.roi_r_pcip, cfg.roi_r_cca};
  const int l_rois[5] = {cfg.roi_l_tci, cfg.roi_l_pfc, cfg.roi_l_fef, cfg.roi_l_pcip, cfg.roi_l_cca};
  float feat[10 * 128];
  for (int k = 0; k < 5; ++k) {
    ln_fwd(y_fin + static_cast<size_t>(r_rois[k]) * D, nullptr, nullptr,
           feat + static_cast<size_t>(k) * D, nullptr, nullptr, D, 1e-5f);
    if (cfg.bilateral_mode) {
      ln_fwd(y_fin + static_cast<size_t>(l_rois[k]) * D, nullptr, nullptr,
             feat + static_cast<size_t>(5 + k) * D, nullptr, nullptr, D, 1e-5f);
    }
  }
  auto get_pair = [&](int slot, float *dst) {
    std::copy_n(feat + static_cast<size_t>(slot) * D, D, dst);
    if (cfg.bilateral_mode) std::copy_n(feat + static_cast<size_t>(5 + slot) * D, D, dst + D);
  };
  if (need_lo) {
    float ans_in[512];
    get_pair(0, ans_in);
    get_pair(1, ans_in + hm * D);
    const float *w = params_ptr + ro.off_haw;
    const float *b = params_ptr + ro.off_hab;
    for (int c = 0; c < cfg.n_classes; ++c) {
      float acc = b[c];
      for (int i = 0; i < 2 * hm * D; ++i) acc += ans_in[i] * w[static_cast<size_t>(i) * cfg.n_classes + c];
      logits_out[c] = acc;
    }
  }
  if (need_act) {
    if (cfg.action_mode == "grid64") {
      const int GG = cfg.periph_grid * cfg.periph_grid;
      float pri_in[512];
      get_pair(2, pri_in);
      get_pair(3, pri_in + hm * D);
      const float *w = params_ptr + ro.off_hpw;
      const float *b = params_ptr + ro.off_hpb;
      for (int g = 0; g < GG; ++g) {
        float acc = b[g];
        for (int i = 0; i < 2 * hm * D; ++i) acc += pri_in[i] * w[static_cast<size_t>(i) * GG + g];
        sacc_out[g] = acc;
      }
    } else {
      float fef[256];
      get_pair(2, fef);
      const float *w = params_ptr + ro.off_hsw;
      const float *b = params_ptr + ro.off_hsb;
      float raw[2] = {b[0], b[1]};
      for (int i = 0; i < hm * D; ++i) {
        raw[0] += fef[i] * w[static_cast<size_t>(i) * 2 + 0];
        raw[1] += fef[i] * w[static_cast<size_t>(i) * 2 + 1];
      }
      if (cfg.bilateral_mode && cfg.symmetric_motor) {
        const float *yr = y_fin + static_cast<size_t>(cfg.roi_r_fef) * D;
        const float *yl = y_fin + static_cast<size_t>(cfg.roi_l_fef) * D;
        double sr = 0.0, sl = 0.0;
        for (int d = 0; d < D; ++d) { sr += yr[d] * yr[d]; sl += yl[d] * yl[d]; }
        const float er = std::sqrt(static_cast<float>(sr / D) + 1e-8f);
        const float el = std::sqrt(static_cast<float>(sl / D) + 1e-8f);
        raw[0] += 0.35f * (el - er);
      }
      for (int a = 0; a < 2; ++a) {
        if (cfg.action_mode == "delta") {
          sacc_out[a] = cfg.saccade_max_step * std::tanh(raw[a]);
        } else {
          sacc_out[a] = std::max(-3.0f, std::min(3.0f, raw[a]));
        }
      }
    }
  }
  if (need_val) {
    float cca[256];
    get_pair(4, cca);
    const float *w = params_ptr + ro.off_hvw;
    float acc = params_ptr[ro.off_hvb];
    for (int i = 0; i < hm * D; ++i) acc += cca[i] * w[i];
    *val_out = acc;
  }
}

inline void readouts_bwd_acc(
    const VisualSearchConfig &cfg, const float *params_ptr, const HostReadoutOffsets &ro,
    const float *y_fin, const float *d_logits, const float *d_sacc, const float *d_val,
    bool need_lo, bool need_act, bool need_val,
    float *ro_grads_ptr, float *dy_fin_out) {
  const int D = cfg.d_model, hm = cfg.bilateral_mode ? 2 : 1;
  const int r_rois[5] = {cfg.roi_r_tci, cfg.roi_r_pfc, cfg.roi_r_fef, cfg.roi_r_pcip, cfg.roi_r_cca};
  const int l_rois[5] = {cfg.roi_l_tci, cfg.roi_l_pfc, cfg.roi_l_fef, cfg.roi_l_pcip, cfg.roi_l_cca};
  std::array<std::vector<float>, 10> xn;
  std::array<float, 10> is{};
  float feat[10 * 128];
  for (int k = 0; k < 5; ++k) {
    xn[k].resize(D);
    ln_fwd(y_fin + static_cast<size_t>(r_rois[k]) * D, nullptr, nullptr,
           feat + static_cast<size_t>(k) * D, xn[k].data(), &is[k], D, 1e-5f);
    if (cfg.bilateral_mode) {
      xn[5 + k].resize(D);
      ln_fwd(y_fin + static_cast<size_t>(l_rois[k]) * D, nullptr, nullptr,
             feat + static_cast<size_t>(5 + k) * D, xn[5 + k].data(), &is[5 + k], D, 1e-5f);
    }
  }
  std::fill_n(dy_fin_out, static_cast<size_t>(cfg.n_regions) * D, 0.0f);
  auto bwd_slot = [&](int slot, const float *d_pair) {
    ln_bwd_acc(d_pair, xn[slot].data(), is[slot],
               dy_fin_out + static_cast<size_t>(r_rois[slot]) * D, D);
    if (cfg.bilateral_mode) {
      ln_bwd_acc(d_pair + D, xn[5 + slot].data(), is[5 + slot],
                 dy_fin_out + static_cast<size_t>(l_rois[slot]) * D, D);
    }
  };
  auto get_pair = [&](int slot, float *dst) {
    std::copy_n(feat + static_cast<size_t>(slot) * D, D, dst);
    if (cfg.bilateral_mode) std::copy_n(feat + static_cast<size_t>(5 + slot) * D, D, dst + D);
  };

  if (need_lo && d_logits) {
    float ans_in[512], d_ans[512] = {};
    get_pair(0, ans_in);
    get_pair(1, ans_in + hm * D);
    float *g_haw = ro_grads_ptr;
    float *g_hab = ro_grads_ptr + (ro.goff_hab - ro.goff_haw);
    const float *w = params_ptr + ro.off_haw;
    for (int c = 0; c < cfg.n_classes; ++c) g_hab[c] += d_logits[c];
    for (int i = 0; i < 2 * hm * D; ++i) {
      float acc = 0.0f;
      for (int c = 0; c < cfg.n_classes; ++c) {
        g_haw[static_cast<size_t>(i) * cfg.n_classes + c] += ans_in[i] * d_logits[c];
        acc += w[static_cast<size_t>(i) * cfg.n_classes + c] * d_logits[c];
      }
      d_ans[i] = acc;
    }
    bwd_slot(0, d_ans);
    bwd_slot(1, d_ans + hm * D);
  }

  if (need_act && d_sacc) {
    if (cfg.action_mode == "grid64") {
      const int GG = cfg.periph_grid * cfg.periph_grid;
      float pri_in[512], d_pri[512] = {};
      get_pair(2, pri_in);
      get_pair(3, pri_in + hm * D);
      float *g_hpw = ro_grads_ptr + (ro.goff_hpw - ro.goff_haw);
      float *g_hpb = ro_grads_ptr + (ro.goff_hpb - ro.goff_haw);
      const float *w = params_ptr + ro.off_hpw;
      for (int g = 0; g < GG; ++g) g_hpb[g] += d_sacc[g];
      for (int i = 0; i < 2 * hm * D; ++i) {
        float acc = 0.0f;
        for (int g = 0; g < GG; ++g) {
          g_hpw[static_cast<size_t>(i) * GG + g] += pri_in[i] * d_sacc[g];
          acc += w[static_cast<size_t>(i) * GG + g] * d_sacc[g];
        }
        d_pri[i] = acc;
      }
      bwd_slot(2, d_pri);
      bwd_slot(3, d_pri + hm * D);
    } else {
      float fef[256], d_fef[256] = {};
      get_pair(2, fef);
      float *g_hsw = ro_grads_ptr + (ro.goff_hsw - ro.goff_haw);
      float *g_hsb = ro_grads_ptr + (ro.goff_hsb - ro.goff_haw);
      const float *w = params_ptr + ro.off_hsw;
      float raw[2] = {params_ptr[ro.off_hsb + 0], params_ptr[ro.off_hsb + 1]};
      for (int i = 0; i < hm * D; ++i) {
        raw[0] += fef[i] * w[static_cast<size_t>(i) * 2 + 0];
        raw[1] += fef[i] * w[static_cast<size_t>(i) * 2 + 1];
      }
      float er_fef = 1.0f, el_fef = 1.0f;
      if (cfg.bilateral_mode && cfg.symmetric_motor) {
        const float *yr = y_fin + static_cast<size_t>(cfg.roi_r_fef) * D;
        const float *yl = y_fin + static_cast<size_t>(cfg.roi_l_fef) * D;
        double sr = 0.0, sl = 0.0;
        for (int d = 0; d < D; ++d) { sr += yr[d] * yr[d]; sl += yl[d] * yl[d]; }
        er_fef = std::sqrt(static_cast<float>(sr / D) + 1e-8f);
        el_fef = std::sqrt(static_cast<float>(sl / D) + 1e-8f);
        raw[0] += 0.35f * (el_fef - er_fef);
      }
      float d_raw[2];
      if (cfg.action_mode == "delta") {
        for (int a = 0; a < 2; ++a) {
          const float th = std::tanh(raw[a]);
          d_raw[a] = d_sacc[a] * cfg.saccade_max_step * (1.0f - th * th);
        }
      } else {
        for (int a = 0; a < 2; ++a) d_raw[a] = (raw[a] >= -3.0f && raw[a] <= 3.0f) ? d_sacc[a] : 0.0f;
      }
      g_hsb[0] += d_raw[0]; g_hsb[1] += d_raw[1];
      for (int i = 0; i < hm * D; ++i) {
        g_hsw[static_cast<size_t>(i) * 2 + 0] += fef[i] * d_raw[0];
        g_hsw[static_cast<size_t>(i) * 2 + 1] += fef[i] * d_raw[1];
        d_fef[i] = w[static_cast<size_t>(i) * 2 + 0] * d_raw[0] + w[static_cast<size_t>(i) * 2 + 1] * d_raw[1];
      }
      bwd_slot(2, d_fef);
      if (cfg.bilateral_mode && cfg.symmetric_motor) {
        const float *yr = y_fin + static_cast<size_t>(cfg.roi_r_fef) * D;
        const float *yl = y_fin + static_cast<size_t>(cfg.roi_l_fef) * D;
        float *dyr = dy_fin_out + static_cast<size_t>(cfg.roi_r_fef) * D;
        float *dyl = dy_fin_out + static_cast<size_t>(cfg.roi_l_fef) * D;
        const float sr = -0.35f * d_raw[0] / (static_cast<float>(D) * er_fef);
        const float sl = +0.35f * d_raw[0] / (static_cast<float>(D) * el_fef);
        for (int d = 0; d < D; ++d) {
          dyr[d] += sr * yr[d];
          dyl[d] += sl * yl[d];
        }
      }
    }
  }

  if (need_val && d_val) {
    const float dv_g = *d_val;
    float cca[256], d_cca[256] = {};
    get_pair(4, cca);
    float *g_hvw = ro_grads_ptr + (ro.goff_hvw - ro.goff_haw);
    float *g_hvb = ro_grads_ptr + (ro.goff_hvb - ro.goff_haw);
    const float *w = params_ptr + ro.off_hvw;
    *g_hvb += dv_g;
    for (int i = 0; i < hm * D; ++i) {
      g_hvw[i] += cca[i] * dv_g;
      d_cca[i] = w[i] * dv_g;
    }
    bwd_slot(4, d_cca);
  }
}

struct PassiveLossSummary {
  float cls_loss = 0.0f;
  float acc0 = 0.0f;
  float accT = 0.0f;
  float seen_rate = 0.0f;
};

inline PassiveLossSummary compute_passive_loss_and_dlogits(
    const VisualSearchConfig &cfg,
    const float *images, int B, const int32_t *labels,
    const float *scanpaths, int n_fix,
    const float *logits, std::vector<float> &d_logits) {
  const int n_sacc = n_fix - 1;
  const int P = cfg.patch_size;
  const size_t patch_elems = static_cast<size_t>(P) * P * 3;
  const float inv_p = 1.0f / static_cast<float>(patch_elems);
  const float end_boost = (cfg.n_classes > 2) ? 2.35f : 1.85f;
  const float mid_boost = (cfg.n_classes > 2) ? 0.15f : 0.45f;

  std::vector<float> post_w(static_cast<size_t>(B) * n_sacc, 0.0f);
  std::vector<float> blind_m(static_cast<size_t>(B) * n_sacc, 0.0f);
  double pw_sum = 0.0, seen_sum = 0.0;
  std::vector<float> tmp_pat(patch_elems);
  for (int b = 0; b < B; ++b) {
    const float *img_b = images + static_cast<size_t>(b) * cfg.image_size * cfg.image_size * 3;
    float acc = 0.0f;
    for (int s = 0; s < n_sacc; ++s) {
      const float px = scanpaths[(static_cast<size_t>(b) * n_fix + s + 1) * 2 + 0];
      const float py = scanpaths[(static_cast<size_t>(b) * n_fix + s + 1) * 2 + 1];
      float fpres_tmp = 0.0f;
      detail::extract_patch_one(img_b, cfg.image_size, cfg.image_size, 3, px, py, P, tmp_pat.data(), fpres_tmp);
      double e = 0.0;
      for (size_t k = 0; k < patch_elems; ++k) e += tmp_pat[k];
      if (static_cast<float>(e) * inv_p > 0.01f) acc = 1.0f;
      const float w = (s == n_sacc - 1) ? (0.15f + end_boost * acc) : (0.05f + mid_boost * acc);
      post_w[static_cast<size_t>(b) * n_sacc + s] = w;
      blind_m[static_cast<size_t>(b) * n_sacc + s] = 1.0f - acc;
      pw_sum += w;
      if (s == n_sacc - 1) seen_sum += acc;
    }
  }
  const float inv_pw_sum = 1.0f / (static_cast<float>(pw_sum) + 1e-6f);
  const float breg0_coeff = 0.02f / static_cast<float>(B * cfg.n_classes);
  const float bregp_coeff = 0.02f / static_cast<float>(B * n_sacc * cfg.n_classes);

  d_logits.assign(static_cast<size_t>(B) * n_fix * cfg.n_classes, 0.0f);
  double cls_tot = 0.0, reg_tot = 0.0;
  int c0 = 0, cT = 0;
  for (int b = 0; b < B; ++b) {
    const int lbl_b = labels[b];
    for (int t = 0; t < n_fix; ++t) {
      const float *lp = logits + (static_cast<size_t>(b) * n_fix + t) * cfg.n_classes;
      float *dlp = d_logits.data() + (static_cast<size_t>(b) * n_fix + t) * cfg.n_classes;
      float mx = lp[0];
      int argmax_l = 0;
      for (int c = 1; c < cfg.n_classes; ++c) {
        if (lp[c] > mx) { mx = lp[c]; argmax_l = c; }
      }
      if (t == 0 && argmax_l == lbl_b) ++c0;
      if (t == n_fix - 1 && argmax_l == lbl_b) ++cT;

      float probs[32];
      double se = 0.0;
      for (int c = 0; c < cfg.n_classes; ++c) { probs[c] = std::exp(lp[c] - mx); se += probs[c]; }
      const float inv_se = 1.0f / static_cast<float>(se + 1e-12);
      for (int c = 0; c < cfg.n_classes; ++c) probs[c] *= inv_se;

      if (t == 0) {
        for (int c = 0; c < cfg.n_classes; ++c) {
          reg_tot += breg0_coeff * lp[c] * lp[c];
          dlp[c] += 2.0f * breg0_coeff * lp[c];
        }
      } else {
        const int s = t - 1;
        const float w = post_w[static_cast<size_t>(b) * n_sacc + s];
        const float bm = blind_m[static_cast<size_t>(b) * n_sacc + s];
        const float ce = std::log(static_cast<float>(se) + 1e-12f) + mx - lp[lbl_b];
        cls_tot += static_cast<double>(w) * inv_pw_sum * ce;
        for (int c = 0; c < cfg.n_classes; ++c) {
          reg_tot += bregp_coeff * bm * lp[c] * lp[c];
          dlp[c] += w * inv_pw_sum * (probs[c] - (c == lbl_b ? 1.0f : 0.0f)) + 2.0f * bregp_coeff * bm * lp[c];
        }
      }
    }
  }

  PassiveLossSummary out;
  out.cls_loss = static_cast<float>(cls_tot + reg_tot);
  out.acc0 = static_cast<float>(c0) / std::max(1, B);
  out.accT = static_cast<float>(cT) / std::max(1, B);
  out.seen_rate = static_cast<float>(seen_sum) / std::max(1, B);
  return out;
}

struct ActiveLossSummary {
  float total_loss = 0.0f;
  float cls_loss = 0.0f;
  float pol_loss = 0.0f;
  float val_loss = 0.0f;
  float acc0 = 0.0f;
  float accT = 0.0f;
  float seen_rate = 0.0f;
  float mean_reward = 0.0f;
  float g_lstd_total[2] = {0.0f, 0.0f};
};

inline ActiveLossSummary compute_active_rewards_gae_and_grads(
    const VisualSearchConfig &cfg,
    const float *images, int B, const int32_t *labels,
    int n_saccades, float kl_scale, float kl_val,
    const float *lstd_raw, float min_log_std_val,
    const float *pos_all, const float *visited_flat_seq,
    const float *act_const_seq, const float *sq_sg_seq,
    const int32_t *act_grid_choice, const float *step_cost_seq,
    const float *all_logits, const float *all_sacc, const float *all_vals,
    std::vector<float> &d_logits_all, std::vector<float> &d_sacc_all, std::vector<float> &d_vals_all) {
  const int n_fix = n_saccades + 1;
  const int P = cfg.patch_size, G = cfg.periph_grid, GG = G * G;
  const int act_id = cfg.action_mode_id();
  const size_t patch_elems = static_cast<size_t>(P) * P * 3;
  const float inv_p = 1.0f / static_cast<float>(patch_elems);
  const int BT = B * n_saccades;
  const float end_boost = (cfg.n_classes > 2) ? 2.35f : 1.85f;
  const float mid_boost = (cfg.n_classes > 2) ? 0.15f : 0.45f;

  std::vector<float> post_w(BT, 0.0f), blind_m(BT, 0.0f), ever_seen_last(B, 0.0f);
  std::vector<float> center_fov(BT, 0.0f), novel_vis(BT, 0.0f);
  std::vector<float> tmp_pat(patch_elems);
  for (int b = 0; b < B; ++b) {
    const float *img_b = images + static_cast<size_t>(b) * cfg.image_size * cfg.image_size * 3;
    float acc = 0.0f;
    for (int s = 0; s < n_saccades; ++s) {
      const float px = pos_all[(static_cast<size_t>(b) * n_fix + s + 1) * 2 + 0];
      const float py = pos_all[(static_cast<size_t>(b) * n_fix + s + 1) * 2 + 1];
      float fp_t = 0.0f;
      detail::extract_patch_one(img_b, cfg.image_size, cfg.image_size, 3, px, py, P, tmp_pat.data(), fp_t);
      double e = 0.0;
      for (size_t k = 0; k < patch_elems; ++k) e += tmp_pat[k];
      if (static_cast<float>(e) * inv_p > 0.01f) acc = 1.0f;
      post_w[static_cast<size_t>(b) * n_saccades + s] = (s == n_saccades - 1) ? (0.15f + end_boost * acc) : (0.05f + mid_boost * acc);
      blind_m[static_cast<size_t>(b) * n_saccades + s] = 1.0f - acc;
      if (s == n_saccades - 1) ever_seen_last[b] = acc;

      const int y0 = std::min(6, P), y1 = std::min(18, P), x0 = std::min(6, P), x1 = std::min(18, P);
      double ce = 0.0; int cn = 0;
      for (int yy = y0; yy < y1; ++yy)
        for (int xx = x0; xx < x1; ++xx)
          for (int ch = 0; ch < 3; ++ch) { ce += tmp_pat[(yy * P + xx) * 3 + ch]; ++cn; }
      center_fov[static_cast<size_t>(b) * n_saccades + s] =
          std::max(0.0f, std::min(1.0f, static_cast<float>(ce / std::max(1, cn)) * 8.0f));
      float min_d = 10.0f;
      for (int prev = 0; prev <= s; ++prev) {
        const float dx = std::abs(px - pos_all[(static_cast<size_t>(b) * n_fix + prev) * 2 + 0]);
        const float dy = std::abs(py - pos_all[(static_cast<size_t>(b) * n_fix + prev) * 2 + 1]);
        min_d = std::min(min_d, std::max(dx, dy));
      }
      novel_vis[static_cast<size_t>(b) * n_saccades + s] = (min_d > 0.16f) ? 1.0f : 0.0f;
    }
  }

  std::vector<float> probs_true(static_cast<size_t>(B) * n_fix, 0.0f), final_correct(B, 0.0f);
  double acc0 = 0.0, accT = 0.0, seen_sum = 0.0, rew_tot = 0.0;
  for (int b = 0; b < B; ++b) {
    const int lbl_b = labels[b];
    seen_sum += ever_seen_last[b];
    for (int t = 0; t < n_fix; ++t) {
      const float *lp = all_logits + (static_cast<size_t>(b) * n_fix + t) * cfg.n_classes;
      float mx = lp[0]; int am = 0;
      for (int c = 1; c < cfg.n_classes; ++c) if (lp[c] > mx) { mx = lp[c]; am = c; }
      double se = 0.0;
      for (int c = 0; c < cfg.n_classes; ++c) se += std::exp(lp[c] - mx);
      probs_true[static_cast<size_t>(b) * n_fix + t] = std::exp(lp[lbl_b] - mx) / static_cast<float>(se + 1e-12);
      if (t == 0 && am == lbl_b) acc0 += 1.0;
      if (t == n_fix - 1 && am == lbl_b) { final_correct[b] = 1.0f; accT += 1.0; }
    }
  }

  std::vector<float> rewards(BT, 0.0f), vals_pre(BT, 0.0f), vals_boot(B, 0.0f);
  for (int b = 0; b < B; ++b) {
    vals_boot[b] = all_vals[static_cast<size_t>(b) * n_fix + n_saccades];
    for (int s = 0; s < n_saccades; ++s) {
      const size_t bt = static_cast<size_t>(b) * n_saccades + s;
      const size_t bf = static_cast<size_t>(b) * n_fix + s;
      vals_pre[bt] = all_vals[bf];
      const float ig = probs_true[bf + 1] - probs_true[bf];
      float r = cfg.info_reward * ig + cfg.foveate_reward * (center_fov[bt] * novel_vis[bt]) - cfg.step_cost * step_cost_seq[bt];
      if (s == n_saccades - 1) {
        const float ts = (2.0f * probs_true[static_cast<size_t>(b) * n_fix + n_saccades] - 1.0f) +
                         0.35f * (2.0f * final_correct[b] - 1.0f) * ever_seen_last[b];
        r += cfg.term_reward * ts;
      }
      rewards[bt] = r; rew_tot += r;
    }
  }

  std::vector<float> norm_adv_bt(BT, 0.0f), v_targets_bt(BT, 0.0f);
  detail::calculate_gae_cpp(rewards.data(), vals_pre.data(), vals_boot.data(), B, n_saccades,
                            cfg.gamma, cfg.gae_lam, norm_adv_bt.data(), v_targets_bt.data());

  double pw_sum = 0.0; for (float v : post_w) pw_sum += v;
  const float inv_pw_sum = 1.0f / (static_cast<float>(pw_sum) + 1e-6f);
  const float breg0_coeff = 0.02f / static_cast<float>(B * cfg.n_classes);
  const float bregp_coeff = 0.02f / static_cast<float>(BT * cfg.n_classes);
  const float inv_bt = 1.0f / static_cast<float>(BT);

  const int sacc_out_dim = (act_id == 2) ? GG : 2;
  d_logits_all.assign(static_cast<size_t>(B) * n_fix * cfg.n_classes, 0.0f);
  d_sacc_all.assign(static_cast<size_t>(BT) * sacc_out_dim, 0.0f);
  d_vals_all.assign(static_cast<size_t>(B) * n_fix, 0.0f);

  ActiveLossSummary out;
  double cls_tot = 0.0, pol_tot = 0.0, val_tot = 0.0, ent_tot = 0.0;
  const float pi2_log = std::log(2.0f * 3.14159265358979323846f);
  const float lstd_cl0 = std::max(-2.2f, std::min(-0.5f, std::max(lstd_raw[0], min_log_std_val)));
  const float lstd_cl1 = std::max(-2.2f, std::min(-0.5f, std::max(lstd_raw[1], min_log_std_val)));
  const bool active_l0 = (lstd_raw[0] >= min_log_std_val) && (lstd_raw[0] >= -2.2f && lstd_raw[0] <= -0.5f);
  const bool active_l1 = (lstd_raw[1] >= min_log_std_val) && (lstd_raw[1] >= -2.2f && lstd_raw[1] <= -0.5f);
  const float st0 = std::exp(lstd_cl0), st1 = std::exp(lstd_cl1);

  for (int b = 0; b < B; ++b) {
    const int lbl_b = labels[b];
    for (int t = 0; t < n_fix; ++t) {
      const size_t bf = static_cast<size_t>(b) * n_fix + t;
      const float *lp = all_logits + bf * cfg.n_classes;
      float *dlp = d_logits_all.data() + bf * cfg.n_classes;
      float mx = lp[0]; for (int c = 1; c < cfg.n_classes; ++c) mx = std::max(mx, lp[c]);
      float probs[32]; double se = 0.0;
      for (int c = 0; c < cfg.n_classes; ++c) { probs[c] = std::exp(lp[c] - mx); se += probs[c]; }
      const float inv_se = 1.0f / static_cast<float>(se + 1e-12);
      for (int c = 0; c < cfg.n_classes; ++c) probs[c] *= inv_se;

      if (t == 0) {
        for (int c = 0; c < cfg.n_classes; ++c) {
          cls_tot += breg0_coeff * lp[c] * lp[c];
          dlp[c] += 2.0f * breg0_coeff * lp[c];
        }
      } else {
        const int s = t - 1;
        const float w = post_w[static_cast<size_t>(b) * n_saccades + s];
        const float bm = blind_m[static_cast<size_t>(b) * n_saccades + s];
        cls_tot += static_cast<double>(w) * inv_pw_sum * (std::log(static_cast<float>(se) + 1e-12f) + mx - lp[lbl_b]);
        for (int c = 0; c < cfg.n_classes; ++c) {
          cls_tot += bregp_coeff * bm * lp[c] * lp[c];
          dlp[c] += w * inv_pw_sum * (probs[c] - (c == lbl_b ? 1.0f : 0.0f)) + 2.0f * bregp_coeff * bm * lp[c];
        }
      }

      if (t < n_saccades) {
        const size_t bt = static_cast<size_t>(b) * n_saccades + t;
        const float adv = norm_adv_bt[bt];
        const float vdiff = all_vals[bf] - v_targets_bt[bt];
        val_tot += 0.5 * inv_bt * vdiff * vdiff;
        d_vals_all[bf] = cfg.val_coef * inv_bt * vdiff;
        if (act_id == 2) {
          const float *so = all_sacc + bt * GG, *vis = visited_flat_seq + bt * GG;
          float *dso = d_sacc_all.data() + bt * GG;
          float eff[256], p_pi[256], mx_e = -1e30f;
          for (int g = 0; g < GG; ++g) { eff[g] = so[g] - 5.0f * vis[g]; if (eff[g] > mx_e) mx_e = eff[g]; }
          double se_g = 0.0;
          for (int g = 0; g < GG; ++g) { p_pi[g] = std::exp(eff[g] - mx_e); se_g += p_pi[g]; }
          const float inv_sg = 1.0f / static_cast<float>(se_g + 1e-12);
          const float lse_g = mx_e + std::log(static_cast<float>(se_g) + 1e-12f);
          const int ch = act_grid_choice[bt];
          pol_tot += -inv_bt * adv * (eff[ch] - lse_g);
          double H_g = 0.0;
          for (int g = 0; g < GG; ++g) { p_pi[g] *= inv_sg; H_g += -p_pi[g] * (eff[g] - lse_g); }
          ent_tot += inv_bt * H_g;
          for (int g = 0; g < GG; ++g) {
            dso[g] = -cfg.pol_coef * inv_bt * adv * ((g == ch ? 1.0f : 0.0f) - p_pi[g]) -
                     cfg.ent_coef * inv_bt * (-p_pi[g] * ((eff[g] - lse_g) + static_cast<float>(H_g)));
          }
        } else {
          const float *mu = all_sacc + bt * 2, *ac = act_const_seq + bt * 2;
          float *dso = d_sacc_all.data() + bt * 2;
          const float z0 = (ac[0] - mu[0]) / st0, z1 = (ac[1] - mu[1]) / st1;
          const float lp = -0.5f * ((z0 * z0 + 2.0f * lstd_cl0 + pi2_log) + (z1 * z1 + 2.0f * lstd_cl1 + pi2_log));
          pol_tot += -inv_bt * adv * lp;
          if (act_id == 1) {
            const float sx = sq_sg_seq[bt * 2 + 0], sy = sq_sg_seq[bt * 2 + 1];
            pol_tot += inv_bt * adv * (std::log(1.0f - sx * sx + 1e-5f) + std::log(1.0f - sy * sy + 1e-5f));
          }
          dso[0] = cfg.pol_coef * (-inv_bt * adv * (z0 / st0));
          dso[1] = cfg.pol_coef * (-inv_bt * adv * (z1 / st1));
          if (active_l0) out.g_lstd_total[0] += cfg.pol_coef * (-inv_bt * adv * (z0 * z0 - 1.0f));
          if (active_l1) out.g_lstd_total[1] += cfg.pol_coef * (-inv_bt * adv * (z1 * z1 - 1.0f));
        }
      }
    }
  }
  if (act_id != 2) {
    const float half_1plog2pi = 0.5f * (1.0f + pi2_log);
    ent_tot = (lstd_cl0 + half_1plog2pi) + (lstd_cl1 + half_1plog2pi);
    if (active_l0) out.g_lstd_total[0] -= cfg.ent_coef;
    if (active_l1) out.g_lstd_total[1] -= cfg.ent_coef;
  }

  out.cls_loss = static_cast<float>(cls_tot);
  out.pol_loss = static_cast<float>(pol_tot);
  out.val_loss = static_cast<float>(val_tot);
  const float kl_loss = kl_scale * cfg.kl_beta * kl_val;
  out.total_loss = out.cls_loss + cfg.pol_coef * out.pol_loss + cfg.val_coef * out.val_loss -
                   cfg.ent_coef * static_cast<float>(ent_tot) + kl_loss;
  out.acc0 = static_cast<float>(acc0 / std::max(1, B));
  out.accT = static_cast<float>(accT / std::max(1, B));
  out.seen_rate = static_cast<float>(seen_sum / std::max(1, B));
  out.mean_reward = static_cast<float>(rew_tot / std::max(1, B));
  return out;
}

template <typename StepFn>
inline std::vector<std::array<float, 5>> run_passive_stage_loop(
    const VisualSearchConfig &cfg, int steps, int batch_size, int n_objects,
    const std::string &search_mode, float peak_lr, float end_lr,
    int warmup_steps, int decay_steps, int log_every, uint64_t seed,
    StepFn &&step_fn) {
  if (steps < 0) throw std::invalid_argument("run_passive_stage: steps must be >= 0");
  if (batch_size < 1) throw std::invalid_argument("run_passive_stage: batch_size must be >= 1");
  if (cfg.image_size != 128) throw std::invalid_argument("run_passive_stage: synthetic stage requires image_size == 128");
  if (cfg.n_tasks < 6) throw std::invalid_argument("run_passive_stage: synthetic stage requires n_tasks >= 6");
  if (cfg.target_present_prob < 1.0f && cfg.n_classes < 3) {
    throw std::invalid_argument("run_passive_stage: target_present_prob < 1 requires n_classes >= 3");
  }
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> u_pos(-0.68f, 0.68f);
  std::normal_distribution<float> n01(0.0f, 1.0f);
  const int n_sacc = 8, n_fix = n_sacc + 1, NN = cfg.n_regions * cfg.n_regions;

  std::vector<float> scanpaths(static_cast<size_t>(batch_size) * n_fix * 2, 0.0f);
  std::vector<float> eps_conn(static_cast<size_t>(batch_size) * NN, 0.0f);
  std::vector<std::array<float, 5>> history;

  for (int step = 0; step < steps; ++step) {
    detail::HostBatch batch = detail::generate_batch_cpp(rng, batch_size, n_objects, search_mode, cfg.target_present_prob);
    for (int b = 0; b < batch_size; ++b) {
      scanpaths[static_cast<size_t>(b) * n_fix * 2 + 0] = 0.0f;
      scanpaths[static_cast<size_t>(b) * n_fix * 2 + 1] = 0.0f;
      for (int t = 1; t < n_fix; ++t) {
        scanpaths[(static_cast<size_t>(b) * n_fix + t) * 2 + 0] = u_pos(rng);
        scanpaths[(static_cast<size_t>(b) * n_fix + t) * 2 + 1] = u_pos(rng);
      }
    }
    if (!cfg.freeze_conn) {
      for (float &e : eps_conn) e = n01(rng);
    }
    const float kl_scale = std::min(1.0f, static_cast<float>(step + 1) / 300.0f);
    const float lr = detail::optax_warmup_cosine_lr(step, peak_lr, warmup_steps, decay_steps, end_lr);
    float aux[5] = {};
    step_fn(batch.images.data(), batch.task_ids.data(), batch.labels.data(),
            scanpaths.data(), n_fix, eps_conn.data(), kl_scale, lr, step + 1, aux);
    if (log_every > 0 && (step % log_every == 0 || step == steps - 1)) {
      history.push_back({static_cast<float>(step), aux[1], aux[2], aux[3], aux[4]});
    }
  }
  return history;
}

template <typename StepFn>
inline std::vector<std::array<float, 11>> run_active_stage_loop(
    const VisualSearchConfig &cfg, int steps, int batch_size, int n_saccades,
    const std::vector<int> &curriculum, const std::string &search_mode,
    float peak_lr, float end_lr, int warmup_steps, int decay_steps,
    int log_every, uint64_t seed, StepFn &&step_fn) {
  if (steps < 0) throw std::invalid_argument("run_active_stage: steps must be >= 0");
  if (batch_size < 1) throw std::invalid_argument("run_active_stage: batch_size must be >= 1");
  if (n_saccades < 1) throw std::invalid_argument("run_active_stage: n_saccades must be >= 1");
  if (curriculum.empty()) throw std::invalid_argument("run_active_stage: curriculum must be non-empty");
  if (cfg.image_size != 128) throw std::invalid_argument("run_active_stage: synthetic stage requires image_size == 128");
  if (cfg.n_tasks < 6) throw std::invalid_argument("run_active_stage: synthetic stage requires n_tasks >= 6");
  if (cfg.target_present_prob < 1.0f && cfg.n_classes < 3) {
    throw std::invalid_argument("run_active_stage: target_present_prob < 1 requires n_classes >= 3");
  }
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> n01(0.0f, 1.0f);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);

  const int NN = cfg.n_regions * cfg.n_regions;
  const int steps_per_stage = std::max(1, steps / static_cast<int>(curriculum.size()));
  const int act_per_step = (cfg.action_mode == "grid64") ? 1 : 2;

  std::vector<float> eps_conn(static_cast<size_t>(batch_size) * NN, 0.0f);
  std::vector<float> eps_act(static_cast<size_t>(batch_size) * n_saccades * act_per_step, 0.0f);
  std::vector<std::array<float, 11>> history;

  for (int step = 0; step < steps; ++step) {
    const int stage_idx = std::min(step / steps_per_stage, static_cast<int>(curriculum.size()) - 1);
    const int n_obj = curriculum[stage_idx];
    detail::HostBatch batch = detail::generate_batch_cpp(rng, batch_size, n_obj, search_mode, cfg.target_present_prob);
    if (!cfg.freeze_conn) {
      for (float &e : eps_conn) e = n01(rng);
    }
    if (cfg.action_mode == "grid64") {
      for (float &e : eps_act) e = u01(rng);
    } else {
      for (float &e : eps_act) e = n01(rng);
    }

    const float kl_scale = std::min(1.0f, static_cast<float>(step + 1) / 300.0f);
    const float progress = static_cast<float>(step) / static_cast<float>(std::max(1, steps - 1));
    const float min_std_val = std::max(0.14f, 0.40f * (1.0f - 0.65f * progress));
    const float min_lstd = std::log(min_std_val);
    const float lr = detail::optax_warmup_cosine_lr(step, peak_lr, warmup_steps, decay_steps, end_lr);
    float aux[9] = {};
    step_fn(batch.images.data(), batch.task_ids.data(), batch.labels.data(),
            eps_conn.data(), eps_act.data(), kl_scale, min_lstd, lr, step + 1, aux);
    if (log_every > 0 && (step % log_every == 0 || step == steps - 1)) {
      history.push_back({
          static_cast<float>(step), static_cast<float>(n_obj),
          aux[0], aux[1], aux[2], aux[3], aux[5], aux[6], aux[7], aux[8], aux[4],
      });
    }
  }
  return history;
}

}  // namespace tvb::trn::vsearch_host
