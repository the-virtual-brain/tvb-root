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
// Linkage-neutral hand-written dfun kernels shared across:
//   - tvb_dfuns.hpp       (included inside `namespace tvb`)
//   - tvb_isa_sse42.cpp   (included inside anonymous `namespace`)
//   - tvb_isa_avx2.cpp    (included inside anonymous `namespace`)
//
// Every helper and template here has internal linkage (`static`) so including
// this file inside anonymous multi-ISA TUs leaks zero external/COMDAT symbols.
// Callers must include <cmath> and <cstddef> (and models_kernels_gen.hpp when
// TVB_HAVE_GEN_KERNELS_HPP is defined) prior to including this file.

#if defined(_MSC_VER) && !defined(__clang__)
#define TVB_HW_INLINE static inline
#define TVB_HW_NOINLINE
#else
#define TVB_HW_INLINE static __attribute__((always_inline)) inline
#define TVB_HW_NOINLINE __attribute__((noinline))
#endif

#define TVB_HW_XOFF(sv)                                                    \
  (((size_t)(sv) * (size_t)n_node * (size_t)n_modes +                      \
    (size_t)node * (size_t)n_modes + (size_t)mode) *                       \
   (size_t)W)
#define TVB_HW_COFF(cv)                                                    \
  (((size_t)(cv) * (size_t)n_node * (size_t)n_modes +                      \
    (size_t)node * (size_t)n_modes + (size_t)mode) *                       \
   (size_t)W)
#define TVB_HW_LCOFF(ch)                                                   \
  (((size_t)(ch) * (size_t)n_node * (size_t)n_modes +                      \
    (size_t)node * (size_t)n_modes + (size_t)mode) *                       \
   (size_t)W)

// ---- Zerlaut transfer-function pipeline (scalar double, per-lane) ----
TVB_HW_INLINE double z_fluct_muV(
    double gL, double Cm, double Qe, double te, double Ee, double Qi, double ti,
    double Ei, double Nt, double pce, double pci, double g, double Ke,
    double Ki, double Fe, double Fi, double Fe_ext, double Fi_ext, double wad,
    double E_L, double &muV, double &sigV, double &tV) {
  double fe = (Fe + 1.0e-6) * (1.0 - g) * pce * Nt + Fe_ext * Ke;
  double fi = (Fi + 1.0e-6) * g * pci * Nt + Fi_ext * Ki;
  double muGe = Qe * te * fe, muGi = Qi * ti * fi;
  double muG = gL + muGe + muGi;
  double Tm = Cm / muG;
  muV = (muGe * Ee + muGi * Ei + gL * E_L - wad) / muG;
  double Ue = Qe / muG * (Ee - muV);
  double Ui = Qi / muG * (Ei - muV);
  double ue_te = Ue * te;
  double ui_ti = Ui * ti;
  double ue_te2 = ue_te * ue_te;
  double ui_ti2 = ui_ti * ui_ti;
  sigV = std::sqrt(fe * ue_te2 / (2.0 * (te + Tm)) +
                   fi * ui_ti2 / (2.0 * (ti + Tm)));
  double tvn = fe * ue_te2 + fi * ui_ti2;
  double tvd = fe * ue_te2 / (te + Tm) + fi * ui_ti2 / (ti + Tm);
  tV = (tvd != 0.0) ? (tvn / tvd) : 1.0;
  return muV;
}

TVB_HW_INLINE double z_threshold(double muV, double sigV, double TvN,
                                 const double P[10]) {
  double V = (muV + 60.0) / 10.0;  // (muV - muV0)/DmuV0, muV0=-60, DmuV0=10
  double S = (sigV - 4.0) / 6.0;
  double T = (TvN - 0.5) / 1.0;
  return P[0] + P[1] * V + P[2] * S + P[3] * T + P[4] * V * V + P[5] * S * S +
         P[6] * T * T + P[7] * V * S + P[8] * V * T + P[9] * S * T;
}

TVB_HW_INLINE double z_TF(double gL, double Cm, double Qe, double te,
                          double Ee, double Qi, double ti, double Ei,
                          double Nt, double pce, double pci, double g,
                          double Ke, double Ki, double Fe, double Fi,
                          double Fe_ext, double Fi_ext, double wad, double E_L,
                          const double P[10]) {
  double muV, sigV, tV;
  z_fluct_muV(gL, Cm, Qe, te, Ee, Qi, ti, Ei, Nt, pce, pci, g, Ke, Ki, Fe, Fi,
              Fe_ext, Fi_ext, wad, E_L, muV, sigV, tV);
  double TvN = tV * gL / Cm;
  double Vth = z_threshold(muV, sigV, TvN, P) * 1000.0;  // V -> mV
  return std::erfc((Vth - muV) / (1.4142135623730951 * sigV)) / (2.0 * tV);
}

// ZerlautAdaptationFirstOrder (model_id 10): svars (E,I,W_e,W_i,ou_drift)
template <int W>
TVB_HW_NOINLINE static void dfun_zerlaut1(
    float *dx, const float *x, int node, int mode, int n_node, int n_modes,
    const float *c, const float *p, int n_parm, const float *lc = nullptr) {
  const float *E0 = x + TVB_HW_XOFF(0), *I0 = x + TVB_HW_XOFF(1),
              *We0 = x + TVB_HW_XOFF(2), *Wi0 = x + TVB_HW_XOFF(3),
              *ou0 = x + TVB_HW_XOFF(4);
  float *dE0 = dx + TVB_HW_XOFF(0), *dI0 = dx + TVB_HW_XOFF(1),
        *dWe0 = dx + TVB_HW_XOFF(2), *dWi0 = dx + TVB_HW_XOFF(3),
        *dou0 = dx + TVB_HW_XOFF(4);
  const float *c0 = c + TVB_HW_COFF(0);
  const float *lcE = (lc != nullptr) ? (lc + TVB_HW_LCOFF(0)) : nullptr;
  const float *lcI = (lc != nullptr) ? (lc + TVB_HW_LCOFF(1)) : nullptr;
  const float *pk = p + (size_t)node * (size_t)n_parm * (size_t)W;
  for (int i = 0; i < W; i++) {
    double gL = (double)pk[0 * W + i], Cm = (double)pk[3 * W + i],
           Qe = (double)pk[12 * W + i], te = (double)pk[14 * W + i],
           eE = (double)pk[10 * W + i], Qi = (double)pk[13 * W + i],
           ti = (double)pk[15 * W + i], eI = (double)pk[11 * W + i],
           Nt = (double)pk[16 * W + i], pce = (double)pk[17 * W + i],
           pci = (double)pk[18 * W + i], g = (double)pk[19 * W + i],
           Ke = (double)pk[20 * W + i], Ki = (double)pk[21 * W + i],
           T = (double)pk[22 * W + i], be = (double)pk[4 * W + i],
           ae = (double)pk[5 * W + i], bi = (double)pk[6 * W + i],
           ai = (double)pk[7 * W + i], tw_e = (double)pk[8 * W + i],
           tw_i = (double)pk[9 * W + i], ELe = (double)pk[1 * W + i],
           ELi = (double)pk[2 * W + i], exex = (double)pk[23 * W + i],
           exin = (double)pk[24 * W + i], inex = (double)pk[25 * W + i],
           inin = (double)pk[26 * W + i], tou = (double)pk[27 * W + i],
           wn = (double)pk[28 * W + i];
    double Pe[10], Pi[10];
    for (int k = 0; k < 10; k++) {
      Pe[k] = (double)pk[(29 + k) * W + i];
      Pi[k] = (double)pk[(39 + k) * W + i];
    }
    double E = (double)E0[i], I = (double)I0[i], We = (double)We0[i],
           Wi = (double)Wi0[i], ou = (double)ou0[i];
    double lc_E = (lcE != nullptr) ? (double)lcE[i] : 0.0;
    double lc_I = (lcI != nullptr) ? (double)lcI[i] : 0.0;
    double Fe_ext = (double)c0[i] + lc_E + wn * ou;
    if (Fe_ext * Ke < 0.0) Fe_ext = 0.0;
    double Fi_ext = lc_I;
    double tf_e = z_TF(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
                       E, I, Fe_ext + exex, Fi_ext + exin, We, ELe, Pe);
    double tf_i = z_TF(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
                       E, I, Fe_ext + inex, Fi_ext + inin, Wi, ELi, Pi);
    dE0[i] = (float)((tf_e - E) / T);
    dI0[i] = (float)((tf_i - I) / T);
    double muV_e, muV_i, sig_d, tv_d;
    z_fluct_muV(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki, E, I,
                Fe_ext + exex, Fi_ext + exin, We, ELe, muV_e, sig_d, tv_d);
    dWe0[i] = (float)(-We / tw_e + be * E + ae * (muV_e - ELe) / tw_e);
    z_fluct_muV(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki, E, I,
                Fe_ext + inex, Fi_ext + inin, Wi, ELi, muV_i, sig_d, tv_d);
    dWi0[i] = (float)(-Wi / tw_i + bi * I + ai * (muV_i - ELi) / tw_i);
    dou0[i] = (float)(-ou / tou);
  }
}

// ZerlautAdaptationSecondOrder (model_id 11): svars
// (E,I,C_ee,C_ei,C_ii,W_e,W_i,ou_drift)
template <int W>
TVB_HW_NOINLINE static void dfun_zerlaut2(
    float *dx, const float *x, int node, int mode, int n_node, int n_modes,
    const float *c, const float *p, int n_parm, const float *lc = nullptr) {
  const float *E0 = x + TVB_HW_XOFF(0), *I0 = x + TVB_HW_XOFF(1),
              *Cee0 = x + TVB_HW_XOFF(2), *Cei0 = x + TVB_HW_XOFF(3),
              *Cii0 = x + TVB_HW_XOFF(4), *We0 = x + TVB_HW_XOFF(5),
              *Wi0 = x + TVB_HW_XOFF(6), *ou0 = x + TVB_HW_XOFF(7);
  float *dE0 = dx + TVB_HW_XOFF(0), *dI0 = dx + TVB_HW_XOFF(1),
        *dCee0 = dx + TVB_HW_XOFF(2), *dCei0 = dx + TVB_HW_XOFF(3),
        *dCii0 = dx + TVB_HW_XOFF(4), *dWe0 = dx + TVB_HW_XOFF(5),
        *dWi0 = dx + TVB_HW_XOFF(6), *dou0 = dx + TVB_HW_XOFF(7);
  const float *c0 = c + TVB_HW_COFF(0);
  const float *lcE = (lc != nullptr) ? (lc + TVB_HW_LCOFF(0)) : nullptr;
  const float *lcI = (lc != nullptr) ? (lc + TVB_HW_LCOFF(1)) : nullptr;
  const float *pk = p + (size_t)node * (size_t)n_parm * (size_t)W;
  for (int i = 0; i < W; i++) {
    double gL = (double)pk[0 * W + i], Cm = (double)pk[3 * W + i],
           Qe = (double)pk[12 * W + i], te = (double)pk[14 * W + i],
           eE = (double)pk[10 * W + i], Qi = (double)pk[13 * W + i],
           ti = (double)pk[15 * W + i], eI = (double)pk[11 * W + i],
           Nt = (double)pk[16 * W + i], pce = (double)pk[17 * W + i],
           pci = (double)pk[18 * W + i], g = (double)pk[19 * W + i],
           Ke = (double)pk[20 * W + i], Ki = (double)pk[21 * W + i],
           T = (double)pk[22 * W + i], be = (double)pk[4 * W + i],
           ae = (double)pk[5 * W + i], bi = (double)pk[6 * W + i],
           ai = (double)pk[7 * W + i], tw_e = (double)pk[8 * W + i],
           tw_i = (double)pk[9 * W + i], ELe = (double)pk[1 * W + i],
           ELi = (double)pk[2 * W + i], exex = (double)pk[23 * W + i],
           exin = (double)pk[24 * W + i], inex = (double)pk[25 * W + i],
           inin = (double)pk[26 * W + i], tou = (double)pk[27 * W + i],
           wn = (double)pk[28 * W + i], Si = (double)pk[29 * W + i];
    double Ne = Nt * (1.0 - g), Ni = Nt * g;
    double Pe[10], Pi[10];
    for (int k = 0; k < 10; k++) {
      Pe[k] = (double)pk[(30 + k) * W + i];
      Pi[k] = (double)pk[(40 + k) * W + i];
    }
    double E = (double)E0[i], I = (double)I0[i], Cee = (double)Cee0[i],
           Cei = (double)Cei0[i], Cii = (double)Cii0[i];
    double We = (double)We0[i], Wi = (double)Wi0[i], ou = (double)ou0[i];
    double c0_v = (double)c0[i];
    double lc_E = (lcE != nullptr) ? (double)lcE[i] : 0.0;
    double lc_I = (lcI != nullptr) ? (double)lcI[i] : 0.0;
    // Match zerlaut.py ZerlautAdaptationSecondOrder.dfun: add lc_E, exex/inex
    // and weight_noise * ou_drift BEFORE clamping negative inputs to 0.0.
    double E_in_ex = c0_v + lc_E + exex + wn * ou;
    if (E_in_ex < 0.0) E_in_ex = 0.0;
    double I_in_ex = Si * c0_v + lc_E + inex + wn * ou;
    if (I_in_ex < 0.0) I_in_ex = 0.0;
    double E_in_in = lc_I + exin;
    double I_in_in = lc_I + inin;
    auto TF_e = [&](double fe, double fi, double fext, double fixt, double Wx) {
      return z_TF(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki, fe,
                  fi, fext, fixt, Wx, ELe, Pe);
    };
    auto TF_i = [&](double fe, double fi, double fext, double fixt, double Wx) {
      return z_TF(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki, fe,
                  fi, fext, fixt, Wx, ELi, Pi);
    };
    double _TF_e = TF_e(E, I, E_in_ex, E_in_in, We);
    double _TF_i = TF_i(E, I, I_in_ex, I_in_in, Wi);
    const double df = 1e-7, q = 1e3;
    auto dfe = [&](auto TF, double f_e, double f_i, double fx, double fy,
                   double Wx) {
      return (TF(f_e + df, f_i, fx, fy, Wx) - TF(f_e - df, f_i, fx, fy, Wx)) /
             (2.0 * df * q);
    };
    auto dfi = [&](auto TF, double f_e, double f_i, double fx, double fy,
                   double Wx) {
      return (TF(f_e, f_i + df, fx, fy, Wx) - TF(f_e, f_i - df, fx, fy, Wx)) /
             (2.0 * df * q);
    };
    auto d2ee = [&](auto TF, double f_e, double f_i, double fx, double fy,
                    double Wx, double base) {
      return (TF(f_e + df, f_i, fx, fy, Wx) - 2.0 * base +
              TF(f_e - df, f_i, fx, fy, Wx)) /
             ((df * q) * (df * q));
    };
    auto d2ii = [&](auto TF, double f_e, double f_i, double fx, double fy,
                    double Wx, double base) {
      return (TF(f_e, f_i + df, fx, fy, Wx) - 2.0 * base +
              TF(f_e, f_i - df, fx, fy, Wx)) /
             ((df * q) * (df * q));
    };
    auto d2fife = [&](auto TF, double f_e, double f_i, double fx, double fy,
                      double Wx) {
      double dp = (TF(f_e + df, f_i + df, fx, fy, Wx) -
                   TF(f_e + df, f_i - df, fx, fy, Wx)) /
                  (2.0 * df * q);
      double dm = (TF(f_e - df, f_i + df, fx, fy, Wx) -
                   TF(f_e - df, f_i - df, fx, fy, Wx)) /
                  (2.0 * df * q);
      return (dp - dm) / (2.0 * df * q);
    };
    auto d2fefi = [&](auto TF, double f_e, double f_i, double fx, double fy,
                      double Wx) {
      double dp = (TF(f_e + df, f_i + df, fx, fy, Wx) -
                   TF(f_e - df, f_i + df, fx, fy, Wx)) /
                  (2.0 * df * q);
      double dm = (TF(f_e + df, f_i - df, fx, fy, Wx) -
                   TF(f_e - df, f_i - df, fx, fy, Wx)) /
                  (2.0 * df * q);
      return (dp - dm) / (2.0 * df * q);
    };
    double dfe_TF_e = dfe(TF_e, E, I, E_in_ex, E_in_in, We);
    double dfe_TF_i = dfe(TF_i, E, I, I_in_ex, I_in_in, Wi);
    double dfi_TF_e = dfi(TF_e, E, I, E_in_ex, E_in_in, We);
    double dfi_TF_i = dfi(TF_i, E, I, I_in_ex, I_in_in, Wi);
    double d2fefe_e = d2ee(TF_e, E, I, E_in_ex, E_in_in, We, _TF_e);
    double d2fefe_i = d2ee(TF_i, E, I, I_in_ex, I_in_in, Wi, _TF_i);
    double d2fifi_e = d2ii(TF_e, E, I, E_in_ex, E_in_in, We, _TF_e);
    double d2fifi_i = d2ii(TF_i, E, I, I_in_ex, I_in_in, Wi, _TF_i);
    double d2fefi_e = d2fefi(TF_e, E, I, E_in_ex, E_in_in, We);
    double d2fife_e = d2fife(TF_e, E, I, E_in_ex, E_in_in, We);
    double d2fefi_i = d2fefi(TF_i, E, I, I_in_ex, I_in_in, Wi);
    double d2fife_i = d2fife(TF_i, E, I, I_in_ex, I_in_in, Wi);
    dE0[i] =
        (float)((_TF_e - E + 0.5 * Cee * d2fefe_e + 0.5 * Cei * d2fefi_e +
                 0.5 * Cei * d2fife_e + 0.5 * Cii * d2fifi_e) /
                T);
    dI0[i] =
        (float)((_TF_i - I + 0.5 * Cee * d2fefe_i + 0.5 * Cei * d2fefi_i +
                 0.5 * Cei * d2fife_i + 0.5 * Cii * d2fifi_i) /
                T);
    dCee0[i] =
        (float)((_TF_e * (1.0 / T - _TF_e) / Ne + (_TF_e - E) * (_TF_e - E) +
                 2.0 * Cee * dfe_TF_e + 2.0 * Cei * dfi_TF_e - 2.0 * Cee) /
                T);
    // dC_ei: matches zerlaut.py derivative[3] after the 2nd-order c_ei
    // correction (upstream PR tvb-root#800): the four population-derivative
    // terms were swapped relative to Carlu et al. 2020 Eq. 17
    dCei0[i] =
        (float)(((_TF_e - E) * (_TF_i - I) + Cee * dfe_TF_i + Cei * dfe_TF_e +
                 Cei * dfi_TF_i + Cii * dfi_TF_e - 2.0 * Cei) /
                T);
    dCii0[i] =
        (float)((_TF_i * (1.0 / T - _TF_i) / Ni + (_TF_i - I) * (_TF_i - I) +
                 2.0 * Cii * dfi_TF_i + 2.0 * Cei * dfe_TF_i - 2.0 * Cii) /
                T);
    double muV_e, muV_i, sig_d, tv_d;
    z_fluct_muV(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki, E, I,
                E_in_ex, E_in_in, We, ELe, muV_e, sig_d, tv_d);
    dWe0[i] = (float)(-We / tw_e + be * E + ae * (muV_e - ELe) / tw_e);
    z_fluct_muV(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki, E, I,
                I_in_ex, I_in_in, Wi, ELi, muV_i, sig_d, tv_d);
    dWi0[i] = (float)(-Wi / tw_i + bi * I + ai * (muV_i - ELi) / tw_i);
    dou0[i] = (float)(-ou / tou);
  }
}

// ---- CerebellarMF (model_id 12): svars (GrC, GoC, MLI, PC, noise);
//      cvars (mossy, parallel).
// Param order (see backend.py _MODEL_PARM_NAMES["CerebellarMF"]):
//   0..49   runtime scalars: g_L_*, E_L_*, C_m_*, E_e, E_i, Q_*, tau_*, K_*,
//           N_*, alpha_*, T
//   50..61  tau_OU, weight_noise, external_input_*, frac_*, mf_to_*, pf_to_*
//   62..66  P_grc[0..4]   67..71 P_goc[0..4]   72..76 P_mli[0..4]
//   77..81  P_pc[0..4]
//   82 use_legacy_goc_e_e   83 add_noise_mli_pc
#define TVB_HW_CRBL(p, k) ((double)(p)[(k) * W + i])

static inline double tvb_hw_sqd(double v) { return v * v; }

static inline double crbl_fluct_2d(
    double Fe, double Fi, double Fe_ext, double Fi_ext, double Q_e,
    double tau_e, double Ee, double Q_i, double tau_i, double Ei, double Gl,
    double Cm, double El, double Ke, double Ki, double *mu_V_out,
    double *sigma_V_out, double *T_V_out, double *muGn_out) {
  double fe = (Fe + 1.0e-6) + Fe_ext;
  double fi = (Fi + 1.0e-6) + Fi_ext;
  double mu_Ge = Q_e * tau_e * fe * Ke;
  double mu_Gi = Q_i * tau_i * fi * Ki;
  double mu_G = Gl + mu_Ge + mu_Gi;
  double mu_V =
      (2.718281828459045 * (mu_Ge * Ee + mu_Gi * Ei + Gl * El)) / mu_G;
  double muGn = mu_G / Gl;
  double Tm = Cm / mu_G;
  double Ue = Q_e / mu_G * (Ee - mu_V);
  double Ui = Q_i / mu_G * (Ei - mu_V);
  double sVe =
      (2.0 * Tm + tau_e) *
      tvb_hw_sqd((2.718281828459045 * Ue * tau_e) / (2.0 * (tau_e + Tm))) *
      Ke * fe;
  double sVi =
      (2.0 * Tm + tau_i) *
      tvb_hw_sqd((2.718281828459045 * Ui * tau_i) / (2.0 * (tau_i + Tm))) *
      Ki * fi;
  double sigma_V = std::sqrt(sVe + sVi);
  fe += 1.0e-9;
  fi += 1.0e-9;
  double Tv_num =
      (Ke * fe * Ue * Ue * tau_e * tau_e * 2.718281828459045 *
           2.718281828459045 +
       Ki * fi * Ui * Ui * tau_i * tau_i * 2.718281828459045 *
           2.718281828459045);
  double Tv_den = (sigma_V + 1.0e-20) * (sigma_V + 1.0e-20);
  double Tv = 0.5 * Tv_num / Tv_den;
  double T_V = Tv * Gl / Cm;
  *mu_V_out = mu_V;
  *sigma_V_out = sigma_V;
  *T_V_out = T_V;
  *muGn_out = muGn;
  return 0.0;
}

static inline double crbl_fluct_3d(
    double Fe, double Fi, double Fe_ext, double Qe_gr, double Te_gr, double Ee,
    double Qi, double Ti, double Ei, double Gl, double Cm, double El,
    double Ke_grc, double Ki, double Ke_ext, double Qe_ext, double Te_ext,
    double *mu_V_out, double *sigma_V_out, double *T_V_out, double *muGn_out) {
  double fe_g = Fe + 1.0e-6;
  double fe_m = Fe_ext;
  double fi = Fi + 1.0e-6;
  double muGe_g = Qe_gr * Ke_grc * Te_gr * fe_g;
  double muGe_m = Qe_ext * Ke_ext * Te_ext * fe_m;
  double muGi = Qi * Ki * Ti * fi;
  double mu_G = Gl + muGe_g + muGe_m + muGi;
  double mu_V =
      (2.718281828459045 *
       (muGe_g * Ee + muGe_m * Ee + muGi * Ei + Gl * El)) /
      mu_G;
  double muGn = mu_G / Gl;
  double Tm = Cm / mu_G;
  double Ue_g = Qe_gr / mu_G * (Ee - mu_V);
  double Ue_m = Qe_ext / mu_G * (Ee - mu_V);
  double Ui = Qi / mu_G * (Ei - mu_V);
  double sVe_g =
      (2.0 * Tm + Te_gr) *
      tvb_hw_sqd((2.718281828459045 * Ue_g * Te_gr) / (2.0 * (Te_gr + Tm))) *
      Ke_grc * fe_g;
  double sVe_m =
      (2.0 * Tm + Te_ext) *
      tvb_hw_sqd((2.718281828459045 * Ue_m * Te_ext) / (2.0 * (Te_ext + Tm))) *
      Ke_ext * fe_m;
  double sVi =
      (2.0 * Tm + Ti) *
      tvb_hw_sqd((2.718281828459045 * Ui * Ti) / (2.0 * (Ti + Tm))) * Ki * fi;
  double sigma_V = std::sqrt(sVe_g + sVe_m + sVi);
  fe_m += 1.0e-15;
  fe_g += 1.0e-15;
  fi += 1.0e-15;
  double Tv_num =
      (Ke_grc * fe_g * Ue_g * Ue_g * Te_gr * Te_gr * 2.718281828459045 *
           2.718281828459045 +
       Ke_ext * fe_m * Ue_m * Ue_m * Te_ext * Te_ext * 2.718281828459045 *
           2.718281828459045 +
       Ki * fi * Ui * Ui * Ti * Ti * 2.718281828459045 * 2.718281828459045);
  double Tv_den = (sigma_V + 1.0e-20) * (sigma_V + 1.0e-20);
  double Tv = 0.5 * Tv_num / Tv_den;
  double T_V = Tv * Gl / Cm;
  *mu_V_out = mu_V;
  *sigma_V_out = sigma_V;
  *T_V_out = T_V;
  *muGn_out = muGn;
  return 0.0;
}

static inline double crbl_threshold(double muV, double sigmaV, double TvN,
                                    double muGn, const double *P) {
  double V = (muV - (-60.0)) / 10.0;
  double S = (sigmaV - 4.0) / 6.0;
  double T = (TvN - 0.5) / 1.0;
  return P[0] + P[1] * V + P[2] * S + P[3] * T + P[4] * std::log(muGn);
}

static inline double crbl_firing_rate(double muV, double sigmaV, double TvN,
                                      double Vthre, double Gl, double Cm,
                                      double alpha) {
  return 0.5 / TvN * Gl / Cm *
         std::erfc((Vthre - muV) / (1.4142135623730951 * sigmaV)) * alpha;
}

static inline double crbl_TF_2d(double Fe, double Fi, double Fe_ext,
                                double Fi_ext, double Q_e, double tau_e,
                                double Ee, double Q_i, double tau_i, double Ei,
                                double Gl, double Cm, double El, double Ke,
                                double Ki, double alpha, const double *P) {
  double mu_V, sigma_V, T_V, muGn;
  crbl_fluct_2d(Fe, Fi, Fe_ext, Fi_ext, Q_e, tau_e, Ee, Q_i, tau_i, Ei, Gl, Cm,
                El, Ke, Ki, &mu_V, &sigma_V, &T_V, &muGn);
  double V_thre = crbl_threshold(mu_V, sigma_V, T_V, muGn, P) * 1000.0;
  return crbl_firing_rate(mu_V, sigma_V, T_V, V_thre, Gl, Cm, alpha);
}

static inline double crbl_TF_3d(double Fe, double Fi, double Fe_ext,
                                double Qe_gr, double Te_gr, double Ee,
                                double Qi, double Ti, double Ei, double Gl,
                                double Cm, double El, double Ke_grc, double Ki,
                                double Ke_ext, double Qe_ext, double Te_ext,
                                double alpha, const double *P) {
  double mu_V, sigma_V, T_V, muGn;
  crbl_fluct_3d(Fe, Fi, Fe_ext, Qe_gr, Te_gr, Ee, Qi, Ti, Ei, Gl, Cm, El,
                Ke_grc, Ki, Ke_ext, Qe_ext, Te_ext, &mu_V, &sigma_V, &T_V,
                &muGn);
  double V_thre = crbl_threshold(mu_V, sigma_V, T_V, muGn, P) * 1000.0;
  return crbl_firing_rate(mu_V, sigma_V, T_V, V_thre, Gl, Cm, alpha);
}

template <int W>
TVB_HW_NOINLINE static void dfun_crbl(float *dx, const float *x, int node,
                                      int mode, int n_node, int n_modes,
                                      const float *c, const float *p,
                                      int n_parm) {
  const float *GrC0 = x + TVB_HW_XOFF(0);
  const float *GoC0 = x + TVB_HW_XOFF(1);
  const float *MLI0 = x + TVB_HW_XOFF(2);
  const float *PC0 = x + TVB_HW_XOFF(3);
  const float *nz0 = x + TVB_HW_XOFF(4);
  float *dGrC = dx + TVB_HW_XOFF(0);
  float *dGoC = dx + TVB_HW_XOFF(1);
  float *dMLI = dx + TVB_HW_XOFF(2);
  float *dPC = dx + TVB_HW_XOFF(3);
  float *dnz = dx + TVB_HW_XOFF(4);
  const float *c_mossy = c + TVB_HW_COFF(0);
  const float *c_par = c + TVB_HW_COFF(1);
  const float *pk = p + (size_t)node * (size_t)n_parm * (size_t)W;
  for (int i = 0; i < W; i++) {
    double GrC = GrC0[i], GoC = GoC0[i], MLI = MLI0[i], PC = PC0[i],
           noise = nz0[i];
    double mossy = c_mossy[i], parallel = c_par[i];
    bool legacy_ee = TVB_HW_CRBL(pk, 82) != 0.0;
    bool add_nz = TVB_HW_CRBL(pk, 83) != 0.0;
    double P_grc[5], P_goc[5], P_mli[5], P_pc[5];
    for (int k = 0; k < 5; k++) {
      P_grc[k] = TVB_HW_CRBL(pk, 62 + k);
      P_goc[k] = TVB_HW_CRBL(pk, 67 + k);
      P_mli[k] = TVB_HW_CRBL(pk, 72 + k);
      P_pc[k] = TVB_HW_CRBL(pk, 77 + k);
    }
    double gL_grc = TVB_HW_CRBL(pk, 0), gL_goc = TVB_HW_CRBL(pk, 1),
           gL_mli = TVB_HW_CRBL(pk, 2), gL_pc = TVB_HW_CRBL(pk, 3);
    double EL_grc = TVB_HW_CRBL(pk, 4), EL_goc = TVB_HW_CRBL(pk, 5),
           EL_mli = TVB_HW_CRBL(pk, 6), EL_pc = TVB_HW_CRBL(pk, 7);
    double Cm_grc = TVB_HW_CRBL(pk, 8), Cm_goc = TVB_HW_CRBL(pk, 9),
           Cm_mli = TVB_HW_CRBL(pk, 10), Cm_pc = TVB_HW_CRBL(pk, 11);
    double E_e = TVB_HW_CRBL(pk, 12), E_i = TVB_HW_CRBL(pk, 13);
    double Q_mf_grc = TVB_HW_CRBL(pk, 14), Q_mf_goc = TVB_HW_CRBL(pk, 15);
    double Q_grc_goc = TVB_HW_CRBL(pk, 16), Q_grc_mli = TVB_HW_CRBL(pk, 17),
           Q_grc_pc = TVB_HW_CRBL(pk, 18);
    double Q_goc_grc = TVB_HW_CRBL(pk, 19), Q_goc_goc = TVB_HW_CRBL(pk, 20);
    double Q_mli_mli = TVB_HW_CRBL(pk, 21), Q_mli_pc = TVB_HW_CRBL(pk, 22);
    double tau_mf_grc = TVB_HW_CRBL(pk, 23), tau_mf_goc = TVB_HW_CRBL(pk, 24);
    double tau_grc_goc = TVB_HW_CRBL(pk, 25), tau_grc_mli = TVB_HW_CRBL(pk, 26),
           tau_grc_pc = TVB_HW_CRBL(pk, 27);
    double tau_goc_grc = TVB_HW_CRBL(pk, 28), tau_goc_goc = TVB_HW_CRBL(pk, 29);
    double tau_mli_mli = TVB_HW_CRBL(pk, 30), tau_mli_pc = TVB_HW_CRBL(pk, 31);
    double K_mossy_grc = TVB_HW_CRBL(pk, 32), K_mossy_goc = TVB_HW_CRBL(pk, 33);
    double K_grc_goc = TVB_HW_CRBL(pk, 34), K_grc_mli = TVB_HW_CRBL(pk, 35),
           K_grc_pc = TVB_HW_CRBL(pk, 36);
    double K_goc_goc = TVB_HW_CRBL(pk, 37), K_mli_mli = TVB_HW_CRBL(pk, 38),
           K_mli_pc = TVB_HW_CRBL(pk, 39);
    double alpha_grc = TVB_HW_CRBL(pk, 45), alpha_goc = TVB_HW_CRBL(pk, 46),
           alpha_mli = TVB_HW_CRBL(pk, 47), alpha_pc = TVB_HW_CRBL(pk, 48);
    double T = TVB_HW_CRBL(pk, 49);
    double tau_OU = TVB_HW_CRBL(pk, 50), weight_noise = TVB_HW_CRBL(pk, 51);
    double eie = TVB_HW_CRBL(pk, 52), eiin = TVB_HW_CRBL(pk, 53),
           ein_ex = TVB_HW_CRBL(pk, 54);
    double fm = TVB_HW_CRBL(pk, 55), fp = TVB_HW_CRBL(pk, 56);
    double mf_to_grc = TVB_HW_CRBL(pk, 57), mf_to_goc = TVB_HW_CRBL(pk, 58);
    double pf_to_goc = TVB_HW_CRBL(pk, 59), pf_to_mli = TVB_HW_CRBL(pk, 60),
           pf_to_pc = TVB_HW_CRBL(pk, 61);

    double wn = weight_noise * noise;
    double Fe_tod1 = mossy * fm * mf_to_grc + wn;
    double Fe_tod2 = mossy * fm * mf_to_goc + parallel * fp * pf_to_goc + wn;
    double nz_mli_pc = add_nz ? wn : 0.0;
    double Fe_tod3 = parallel * fp * pf_to_mli + nz_mli_pc;
    double Fe_tod4 = parallel * fp * pf_to_pc + nz_mli_pc;

    if (Fe_tod1 * K_mossy_grc < 0.0) Fe_tod1 = 0.0;
    if (Fe_tod2 * K_mossy_goc < 0.0) Fe_tod2 = 0.0;
    if (Fe_tod3 * K_grc_mli < 0.0) Fe_tod3 = 0.0;
    if (Fe_tod4 * K_grc_pc < 0.0) Fe_tod4 = 0.0;

    double Fi_ext = 0.0;
    double goc_Ee = legacy_ee ? E_i : E_e;

    dGrC[i] = (float)((crbl_TF_2d(
                           Fe_tod1 + eie, GoC, 0.0, Fi_ext + eiin, Q_mf_grc,
                           tau_mf_grc, E_e, Q_goc_grc, tau_goc_grc, E_i, gL_grc,
                           Cm_grc, EL_grc, K_mossy_grc, K_mossy_goc, alpha_grc,
                           P_grc) -
                       GrC) /
                      T);
    dGoC[i] = (float)((crbl_TF_3d(
                           GrC, GoC, Fe_tod2 + ein_ex, Q_grc_goc, tau_grc_goc,
                           goc_Ee, Q_goc_goc, tau_goc_goc, E_i, gL_goc, Cm_goc,
                           EL_goc, K_grc_goc, K_goc_goc, K_mossy_goc, Q_mf_goc,
                           tau_mf_goc, alpha_goc, P_goc) -
                       GoC) /
                      T);
    dMLI[i] = (float)((crbl_TF_2d(
                           GrC, MLI, Fe_tod3, Fi_ext, Q_grc_mli, tau_grc_mli,
                           E_e, Q_mli_mli, tau_mli_mli, E_i, gL_mli, Cm_mli,
                           EL_mli, K_grc_mli, K_mli_mli, alpha_mli, P_mli) -
                       MLI) /
                      T);
    dPC[i] = (float)((crbl_TF_2d(GrC, MLI, Fe_tod4, Fi_ext, Q_grc_pc,
                                 tau_grc_pc, E_e, Q_mli_pc, tau_mli_pc, E_i,
                                 gL_pc, Cm_pc, EL_pc, K_grc_pc, K_mli_pc,
                                 alpha_pc, P_pc) -
                      PC) /
                     T);
    dnz[i] = (float)(-noise / tau_OU);
  }
}

#ifdef TVB_HAVE_GEN_KERNELS_HPP
// Legacy MontbrioPazoRoxin adapter (model_id 0): adapts legacy parameter order
// (tau, I, Delta, J, eta, cr[, cv]) and optional n_cvar == 1 to generated
// MontbrioPazoRoxin parameter order (tau, Delta, eta, J, I, cr, cv) with
// n_cvar == 2.
template <int W>
static inline void dfun_mpr_legacy(float *dx, const float *x, int node,
                                   int mode, int n_node, int n_modes,
                                   const float *c, const float *p, int n_parm,
                                   int n_cvar, const float *lc = nullptr) {
  float x_tmp[2 * W];
  float dx_tmp[2 * W];
  float c_tmp[2 * W];
  float p_tmp[7 * W];
  const size_t sw = (size_t)n_modes * (size_t)W;
  const size_t nb = ((size_t)node * (size_t)n_modes + (size_t)mode) * (size_t)W;
  const float *pk = p + (size_t)node * (size_t)n_parm * (size_t)W;
  for (int i = 0; i < W; ++i) {
    x_tmp[0 * W + i] = x[(size_t)0 * (size_t)n_node * sw + nb + i];
    x_tmp[1 * W + i] = x[(size_t)1 * (size_t)n_node * sw + nb + i];
    c_tmp[0 * W + i] = c[(size_t)0 * (size_t)n_node * sw + nb + i];
    c_tmp[1 * W + i] =
        (n_cvar >= 2) ? c[(size_t)1 * (size_t)n_node * sw + nb + i] : 0.0f;
    p_tmp[0 * W + i] = pk[0 * W + i];                         // tau
    p_tmp[1 * W + i] = pk[2 * W + i];                         // Delta
    p_tmp[2 * W + i] = pk[4 * W + i];                         // eta
    p_tmp[3 * W + i] = pk[3 * W + i];                         // J
    p_tmp[4 * W + i] = pk[1 * W + i];                         // I
    p_tmp[5 * W + i] = pk[5 * W + i];                         // cr
    p_tmp[6 * W + i] = (n_parm >= 7) ? pk[6 * W + i] : 0.0f;  // cv
  }
  tvb::gen::dfun_MontbrioPazoRoxin_w<W>(dx_tmp, x_tmp, 0, 0, 1, 1, c_tmp, p_tmp,
                                        7, nullptr, lc);
  for (int i = 0; i < W; ++i) {
    dx[(size_t)0 * (size_t)n_node * sw + nb + i] = dx_tmp[0 * W + i];
    dx[(size_t)1 * (size_t)n_node * sw + nb + i] = dx_tmp[1 * W + i];
  }
}

// Fused per-node 1-step / 2-step Heun + bounds + non-finite check + ring push
// specialized per model_id and fixed kMaxSv so loops unroll into registers.
template <int W, int kModelId, int kMaxSv>
static inline void heun_fused_model_loop(
    int n_node, int n_parm, int n_cvar, float dt, int n_sub, uint32_t H_cap,
    uint32_t ring_slot0, int n_hc, const int *hist_cvars, int store_mid_xi,
    const float *sv_lo, const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *__restrict x, float *__restrict xi_mid,
    const float *__restrict c0, const float *__restrict c1,
    const float *__restrict p, const float *__restrict nz0,
    const float *__restrict nz1, float *__restrict ring,
    uint8_t *__restrict lane_nonfinite) {
  bool has_lo[kMaxSv]{};
  bool has_hi[kMaxSv]{};
  float lo_v[kMaxSv]{};
  float hi_v[kMaxSv]{};
  if (sv_lo != nullptr && sv_hi != nullptr) {
    for (int sv = 0; sv < kMaxSv; ++sv) {
      lo_v[sv] = sv_lo[sv];
      hi_v[sv] = sv_hi[sv];
      has_lo[sv] = std::isfinite(lo_v[sv]);
      has_hi[sv] = std::isfinite(hi_v[sv]);
    }
  }
  const float dt_half = dt * 0.5f;
  const uint32_t Hm1 = H_cap - 1u;

  auto apply_loc_bounds = [&](float *__restrict st, int j) {
    if constexpr (kModelId == 0) {
      for (int l = 0; l < W; ++l) {
        if (st[l] < 0.0f) st[l] = 0.0f;
      }
    }
    if (sv_lo != nullptr && sv_hi != nullptr) {
      for (int sv = 0; sv < kMaxSv; ++sv) {
        const bool hl = has_lo[sv];
        const bool hh = has_hi[sv];
        if (!hl && !hh) continue;
        const float lv = lo_v[sv];
        const float hv = hi_v[sv];
        float *base = st + (size_t)sv * (size_t)W;
        for (int l = 0; l < W; ++l) {
          float v = base[l];
          if (hl && v < lv) v = lv;
          if (hh && v > hv) v = hv;
          base[l] = v;
        }
      }
    }
    for (int ci = 0; ci < n_clamp; ++ci) {
      const int sv = clamp_idx[ci];
      const float cv = clamp_val[(size_t)ci * (size_t)n_node + (size_t)j];
      float *base = st + (size_t)sv * (size_t)W;
      for (int l = 0; l < W; ++l) base[l] = cv;
    }
  };

  auto eval_loc_dfun = [&](float *__restrict dx_loc,
                           const float *__restrict x_loc,
                           const float *__restrict c_loc,
                           const float *__restrict p_node) {
    if constexpr (kModelId == 0) {
      dfun_mpr_legacy<W>(dx_loc, x_loc, 0, 0, 1, 1, c_loc, p_node, n_parm,
                         n_cvar, nullptr);
    } else if constexpr (kModelId == 2) {
      tvb::gen::dfun_KIonEx_w<W>(dx_loc, x_loc, 0, 0, 1, 1, c_loc, p_node,
                                 n_parm, nullptr, nullptr);
    } else {
      tvb::gen::dfun_MontbrioPazoRoxin_w<W>(dx_loc, x_loc, 0, 0, 1, 1, c_loc,
                                            p_node, n_parm, nullptr, nullptr);
    }
  };

  for (int j = 0; j < n_node; ++j) {
    float x_loc[kMaxSv * W];
    float xi_loc[kMaxSv * W];
    float dx1_loc[kMaxSv * W];
    float dx2_loc[kMaxSv * W];
    float c_loc[2 * W];
    const float *p_node = p + (size_t)j * (size_t)n_parm * (size_t)W;

    for (int sv = 0; sv < kMaxSv; ++sv) {
      const float *src_x =
          x + ((size_t)sv * (size_t)n_node + (size_t)j) * (size_t)W;
      float *dst_x = x_loc + (size_t)sv * (size_t)W;
#pragma omp simd
      for (int l = 0; l < W; ++l) dst_x[l] = src_x[l];
    }

    for (int sub = 0; sub < n_sub; ++sub) {
      const float *c_cur = (sub == 0) ? c0 : c1;
      for (int cv = 0; cv < n_cvar; ++cv) {
        const float *src_c =
            c_cur + ((size_t)cv * (size_t)n_node + (size_t)j) * (size_t)W;
        float *dst_c = c_loc + (size_t)cv * (size_t)W;
#pragma omp simd
        for (int l = 0; l < W; ++l) dst_c[l] = src_c[l];
      }

      const float *nz_cur = (sub == 0) ? nz0 : nz1;
      eval_loc_dfun(dx1_loc, x_loc, c_loc, p_node);

      if (nz_cur != nullptr) {
        for (int sv = 0; sv < kMaxSv; ++sv) {
          const size_t off = (size_t)sv * (size_t)W;
          const float *nzw =
              nz_cur + ((size_t)sv * (size_t)n_node + (size_t)j) * (size_t)W;
#pragma omp simd
          for (int l = 0; l < W; ++l) {
            xi_loc[off + (size_t)l] =
                x_loc[off + (size_t)l] + dt * dx1_loc[off + (size_t)l] + nzw[l];
          }
        }
      } else {
        constexpr size_t nw = (size_t)kMaxSv * (size_t)W;
#pragma omp simd
        for (size_t k = 0; k < nw; ++k) {
          xi_loc[k] = x_loc[k] + dt * dx1_loc[k];
        }
      }
      apply_loc_bounds(xi_loc, j);

      eval_loc_dfun(dx2_loc, xi_loc, c_loc, p_node);

      if (nz_cur != nullptr) {
        for (int sv = 0; sv < kMaxSv; ++sv) {
          const size_t off = (size_t)sv * (size_t)W;
          const float *nzw =
              nz_cur + ((size_t)sv * (size_t)n_node + (size_t)j) * (size_t)W;
#pragma omp simd
          for (int l = 0; l < W; ++l) {
            x_loc[off + (size_t)l] +=
                dt_half * (dx1_loc[off + (size_t)l] + dx2_loc[off + (size_t)l]) +
                nzw[l];
          }
        }
      } else {
        constexpr size_t nw = (size_t)kMaxSv * (size_t)W;
#pragma omp simd
        for (size_t k = 0; k < nw; ++k) {
          x_loc[k] += dt_half * (dx1_loc[k] + dx2_loc[k]);
        }
      }
      apply_loc_bounds(x_loc, j);

      for (int sv = 0; sv < kMaxSv; ++sv) {
        const float *xv = x_loc + (size_t)sv * (size_t)W;
        for (int l = 0; l < W; ++l) {
          if (!std::isfinite(xv[l])) lane_nonfinite[l] = 1u;
        }
      }

      if (n_hc > 0) {
        const uint32_t slot = (ring_slot0 + static_cast<uint32_t>(sub)) & Hm1;
        for (int hc = 0; hc < n_hc; ++hc) {
          const int sv = hist_cvars[hc];
          const float *src_r = x_loc + (size_t)sv * (size_t)W;
          float *dst_r =
              ring + (((size_t)hc * (size_t)n_node + (size_t)j) *
                          (size_t)H_cap +
                      (size_t)slot) *
                         (size_t)W;
#pragma omp simd
          for (int l = 0; l < W; ++l) dst_r[l] = src_r[l];
        }
      }

      if (n_sub == 2 && sub == 0 && store_mid_xi != 0 && xi_mid != nullptr) {
        for (int sv = 0; sv < kMaxSv; ++sv) {
          const float *src_m = x_loc + (size_t)sv * (size_t)W;
          float *dst_m =
              xi_mid + ((size_t)sv * (size_t)n_node + (size_t)j) * (size_t)W;
#pragma omp simd
          for (int l = 0; l < W; ++l) dst_m[l] = src_m[l];
        }
      }
    }

    for (int sv = 0; sv < kMaxSv; ++sv) {
      const float *src_x = x_loc + (size_t)sv * (size_t)W;
      float *dst_x = x + ((size_t)sv * (size_t)n_node + (size_t)j) * (size_t)W;
#pragma omp simd
      for (int l = 0; l < W; ++l) dst_x[l] = src_x[l];
    }
  }
}

template <int W>
static inline int heun_fused_mpr_kionex(
    int model_id, int n_node, int n_parm, int n_svar, int n_cvar, float dt,
    int n_sub, uint32_t H_cap, uint32_t ring_slot0, int n_hc,
    const int *hist_cvars, int store_mid_xi, const float *sv_lo,
    const float *sv_hi, int n_clamp, const int *clamp_idx,
    const float *clamp_val, float *__restrict x, float *__restrict xi_mid,
    const float *__restrict c0, const float *__restrict c1,
    const float *__restrict p, const float *__restrict nz0,
    const float *__restrict nz1, float *__restrict ring,
    uint8_t *__restrict lane_nonfinite, int substep_policy = -1) {
  if (n_cvar <= 0 || n_cvar > 2 || (n_sub != 1 && n_sub != 2)) return 0;
  if (model_id == 0 && n_svar == 2) {
    heun_fused_model_loop<W, 0, 2>(
        n_node, n_parm, n_cvar, dt, n_sub, H_cap, ring_slot0, n_hc, hist_cvars,
        store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx, clamp_val, x, xi_mid,
        c0, c1, p, nz0, nz1, ring, lane_nonfinite);
    return 1;
  }
  if (substep_policy == 1 && n_svar == 2) {
    heun_fused_model_loop<W, 1, 2>(
        n_node, n_parm, n_cvar, dt, n_sub, H_cap, ring_slot0, n_hc, hist_cvars,
        store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx, clamp_val, x, xi_mid,
        c0, c1, p, nz0, nz1, ring, lane_nonfinite);
    return 1;
  }
  if (substep_policy == 2 && n_svar == 5) {
    heun_fused_model_loop<W, 2, 5>(
        n_node, n_parm, n_cvar, dt, n_sub, H_cap, ring_slot0, n_hc, hist_cvars,
        store_mid_xi, sv_lo, sv_hi, n_clamp, clamp_idx, clamp_val, x, xi_mid,
        c0, c1, p, nz0, nz1, ring, lane_nonfinite);
    return 1;
  }
  (void)substep_policy;
  return 0;
}
#endif

// ---------------------------------------------------------------------------
// Templated AD kernels for handwritten models (ids 0, 10, 11, 12)
// Active when src/tvb_dual.hpp is included beforehand.
// ---------------------------------------------------------------------------
#ifdef TVB_HAS_DUAL_HPP

template <typename S>
TVB_HW_INLINE S z_fluct_muV_ad(
    const S &gL, const S &Cm, const S &Qe, const S &te, const S &Ee,
    const S &Qi, const S &ti, const S &Ei, const S &Nt, const S &pce,
    const S &pci, const S &g, const S &Ke, const S &Ki, const S &Fe,
    const S &Fi, const S &Fe_ext, const S &Fi_ext, const S &wad, const S &E_L,
    S &muV, S &sigV, S &tV) {
  const S fe = (Fe + S(1.0e-6)) * (S(1.0) - g) * pce * Nt + Fe_ext * Ke;
  const S fi = (Fi + S(1.0e-6)) * g * pci * Nt + Fi_ext * Ki;
  const S muGe = Qe * te * fe;
  const S muGi = Qi * ti * fi;
  const S muG = gL + muGe + muGi;
  const S Tm = Cm / muG;
  muV = (muGe * Ee + muGi * Ei + gL * E_L - wad) / muG;
  const S Ue = Qe / muG * (Ee - muV);
  const S Ui = Qi / muG * (Ei - muV);
  const S ue_te = Ue * te;
  const S ui_ti = Ui * ti;
  const S ue_te2 = ue_te * ue_te;
  const S ui_ti2 = ui_ti * ui_ti;
  sigV = tvb::ad::tvb_ad_sqrt(fe * ue_te2 / (S(2.0) * (te + Tm)) +
                              fi * ui_ti2 / (S(2.0) * (ti + Tm)));
  const S tvn = fe * ue_te2 + fi * ui_ti2;
  const S tvd = fe * ue_te2 / (te + Tm) + fi * ui_ti2 / (ti + Tm);
  tV = (tvb::ad::tvb_primal(tvd) != 0.0) ? (tvn / tvd) : S(1.0);
  return muV;
}

template <typename S>
TVB_HW_INLINE S z_threshold_ad(const S &muV, const S &sigV, const S &TvN,
                               const S P[10]) {
  const S V = (muV + S(60.0)) / S(10.0);
  const S S_n = (sigV - S(4.0)) / S(6.0);
  const S T_n = (TvN - S(0.5)) / S(1.0);
  return P[0] + P[1] * V + P[2] * S_n + P[3] * T_n + P[4] * V * V +
         P[5] * S_n * S_n + P[6] * T_n * T_n + P[7] * V * S_n + P[8] * V * T_n +
         P[9] * S_n * T_n;
}

template <typename S>
TVB_HW_INLINE S z_TF_ad(
    const S &gL, const S &Cm, const S &Qe, const S &te, const S &Ee,
    const S &Qi, const S &ti, const S &Ei, const S &Nt, const S &pce,
    const S &pci, const S &g, const S &Ke, const S &Ki, const S &Fe,
    const S &Fi, const S &Fe_ext, const S &Fi_ext, const S &wad, const S &E_L,
    const S P[10]) {
  S muV, sigV, tV;
  z_fluct_muV_ad(gL, Cm, Qe, te, Ee, Qi, ti, Ei, Nt, pce, pci, g, Ke, Ki, Fe, Fi,
                 Fe_ext, Fi_ext, wad, E_L, muV, sigV, tV);
  const S TvN = tV * gL / Cm;
  const S Vth = z_threshold_ad(muV, sigV, TvN, P) * S(1000.0);
  return tvb::ad::tvb_ad_erfc((Vth - muV) /
                              (S(1.4142135623730951) * sigV)) /
         (S(2.0) * tV);
}

template <typename Scalar>
static inline void dfun_zerlaut1_ad(
    Scalar *__restrict dx, const Scalar *__restrict x, int node, int mode,
    int n_node, int n_modes, const Scalar *__restrict c,
    const Scalar *__restrict p, int n_parm,
    const Scalar *__restrict lc = nullptr) {
  using Inner = tvb::ad::PromoteDoubleT<Scalar>;
  const size_t sw = (size_t)n_modes;
  const size_t nb = (size_t)node * sw + (size_t)mode;
  const Scalar *pk = p + (size_t)node * (size_t)n_parm;

  auto rd = [&](const Scalar &v) { return tvb::ad::tvb_cast_scalar<Inner>(v); };
  const Inner gL = rd(pk[0]), ELe = rd(pk[1]), ELi = rd(pk[2]), Cm = rd(pk[3]),
              be = rd(pk[4]), ae = rd(pk[5]), bi = rd(pk[6]), ai = rd(pk[7]),
              tw_e = rd(pk[8]), tw_i = rd(pk[9]), eE = rd(pk[10]), eI = rd(pk[11]),
              Qe = rd(pk[12]), Qi = rd(pk[13]), te = rd(pk[14]), ti = rd(pk[15]),
              Nt = rd(pk[16]), pce = rd(pk[17]), pci = rd(pk[18]), g = rd(pk[19]),
              Ke = rd(pk[20]), Ki = rd(pk[21]), T = rd(pk[22]),
              exex = rd(pk[23]), exin = rd(pk[24]), inex = rd(pk[25]),
              inin = rd(pk[26]), tou = rd(pk[27]), wn = rd(pk[28]);
  Inner Pe[10], Pi[10];
  for (int k = 0; k < 10; ++k) {
    Pe[k] = rd(pk[29 + k]);
    Pi[k] = rd(pk[39 + k]);
  }
  const Inner E = rd(x[(size_t)0 * (size_t)n_node * sw + nb]);
  const Inner I = rd(x[(size_t)1 * (size_t)n_node * sw + nb]);
  const Inner We = rd(x[(size_t)2 * (size_t)n_node * sw + nb]);
  const Inner Wi = rd(x[(size_t)3 * (size_t)n_node * sw + nb]);
  const Inner ou = rd(x[(size_t)4 * (size_t)n_node * sw + nb]);
  const Inner lc_E =
      (lc != nullptr) ? rd(lc[(size_t)0 * (size_t)n_node * sw + nb]) : Inner(0.0);
  const Inner lc_I =
      (lc != nullptr) ? rd(lc[(size_t)1 * (size_t)n_node * sw + nb]) : Inner(0.0);
  const Inner c0_v = rd(c[(size_t)0 * (size_t)n_node * sw + nb]);
  Inner Fe_ext = c0_v + lc_E + wn * ou;
  if (static_cast<double>(tvb::ad::tvb_primal(Fe_ext * Ke)) < 0.0) {
    Fe_ext = Inner(0.0);
  }
  const Inner Fi_ext = lc_I;
  const Inner tf_e = z_TF_ad<Inner>(
      gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki, E, I,
      Fe_ext + exex, Fi_ext + exin, We, ELe, Pe);
  const Inner tf_i = z_TF_ad<Inner>(
      gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki, E, I,
      Fe_ext + inex, Fi_ext + inin, Wi, ELi, Pi);
  Inner muV_e, sig_d, tv_d;
  z_fluct_muV_ad<Inner>(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
                        E, I, Fe_ext + exex, Fi_ext + exin, We, ELe, muV_e,
                        sig_d, tv_d);
  Inner muV_i;
  z_fluct_muV_ad<Inner>(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
                        E, I, Fe_ext + inex, Fi_ext + inin, Wi, ELi, muV_i,
                        sig_d, tv_d);
  dx[(size_t)0 * (size_t)n_node * sw + nb] =
      tvb::ad::tvb_cast_scalar<Scalar>((tf_e - E) / T);
  dx[(size_t)1 * (size_t)n_node * sw + nb] =
      tvb::ad::tvb_cast_scalar<Scalar>((tf_i - I) / T);
  dx[(size_t)2 * (size_t)n_node * sw + nb] =
      tvb::ad::tvb_cast_scalar<Scalar>(-We / tw_e + be * E +
                                       ae * (muV_e - ELe) / tw_e);
  dx[(size_t)3 * (size_t)n_node * sw + nb] =
      tvb::ad::tvb_cast_scalar<Scalar>(-Wi / tw_i + bi * I +
                                       ai * (muV_i - ELi) / tw_i);
  dx[(size_t)4 * (size_t)n_node * sw + nb] =
      tvb::ad::tvb_cast_scalar<Scalar>(-ou / tou);
}

// Analytical nested-2nd-order dual ZerlautAdaptationSecondOrder AD kernel:
// replaces finite differences (df=1e-7) with exact Dual<Dual<Inner, 2>, 2>
// evaluations so second derivatives carry clean gradients wrt params/state.
template <typename Scalar>
static inline void dfun_zerlaut2_ad(
    Scalar *__restrict dx, const Scalar *__restrict x, int node, int mode,
    int n_node, int n_modes, const Scalar *__restrict c,
    const Scalar *__restrict p, int n_parm,
    const Scalar *__restrict lc = nullptr) {
  using Inner = tvb::ad::PromoteDoubleT<Scalar>;
  using D1 = tvb::ad::Dual<Inner, 2>;
  using D2 = tvb::ad::Dual<D1, 2>;
  const size_t sw = (size_t)n_modes;
  const size_t nb = (size_t)node * sw + (size_t)mode;
  const Scalar *pk = p + (size_t)node * (size_t)n_parm;

  auto rd = [&](const Scalar &v) { return tvb::ad::tvb_cast_scalar<Inner>(v); };
  const Inner gL = rd(pk[0]), ELe = rd(pk[1]), ELi = rd(pk[2]), Cm = rd(pk[3]),
              be = rd(pk[4]), ae = rd(pk[5]), bi = rd(pk[6]), ai = rd(pk[7]),
              tw_e = rd(pk[8]), tw_i = rd(pk[9]), eE = rd(pk[10]), eI = rd(pk[11]),
              Qe = rd(pk[12]), Qi = rd(pk[13]), te = rd(pk[14]), ti = rd(pk[15]),
              Nt = rd(pk[16]), pce = rd(pk[17]), pci = rd(pk[18]), g = rd(pk[19]),
              Ke = rd(pk[20]), Ki = rd(pk[21]), T = rd(pk[22]),
              exex = rd(pk[23]), exin = rd(pk[24]), inex = rd(pk[25]),
              inin = rd(pk[26]), tou = rd(pk[27]), wn = rd(pk[28]), Si = rd(pk[29]);
  const Inner Ne = Nt * (Inner(1.0) - g);
  const Inner Ni = Nt * g;
  D2 Pe[10], Pi[10];
  for (int k = 0; k < 10; ++k) {
    Pe[k] = D2(D1(rd(pk[30 + k])));
    Pi[k] = D2(D1(rd(pk[40 + k])));
  }

  const Inner E = rd(x[(size_t)0 * (size_t)n_node * sw + nb]);
  const Inner I = rd(x[(size_t)1 * (size_t)n_node * sw + nb]);
  const Inner Cee = rd(x[(size_t)2 * (size_t)n_node * sw + nb]);
  const Inner Cei = rd(x[(size_t)3 * (size_t)n_node * sw + nb]);
  const Inner Cii = rd(x[(size_t)4 * (size_t)n_node * sw + nb]);
  const Inner We = rd(x[(size_t)5 * (size_t)n_node * sw + nb]);
  const Inner Wi = rd(x[(size_t)6 * (size_t)n_node * sw + nb]);
  const Inner ou = rd(x[(size_t)7 * (size_t)n_node * sw + nb]);
  const Inner c0_v = rd(c[(size_t)0 * (size_t)n_node * sw + nb]);
  const Inner lc_E =
      (lc != nullptr) ? rd(lc[(size_t)0 * (size_t)n_node * sw + nb]) : Inner(0.0);
  const Inner lc_I =
      (lc != nullptr) ? rd(lc[(size_t)1 * (size_t)n_node * sw + nb]) : Inner(0.0);

  Inner E_in_ex = c0_v + lc_E + exex + wn * ou;
  if (static_cast<double>(tvb::ad::tvb_primal(E_in_ex)) < 0.0) E_in_ex = Inner(0.0);
  Inner I_in_ex = Si * c0_v + lc_E + inex + wn * ou;
  if (static_cast<double>(tvb::ad::tvb_primal(I_in_ex)) < 0.0) I_in_ex = Inner(0.0);
  const Inner E_in_in = lc_I + exin;
  const Inner I_in_in = lc_I + inin;

  // Match Zerlaut2 unit convention: derivatives of z_TF are divided by q = 1e3.
  const Inner inv_q = Inner(1.0e-3);
  D2 fe_d, fi_d;
  fe_d.val.val = E;
  fe_d.val.dot[0] = inv_q;
  fe_d.dot[0].val = inv_q;
  fi_d.val.val = I;
  fi_d.val.dot[1] = inv_q;
  fi_d.dot[1].val = inv_q;

  auto lift = [](const Inner &v) { return D2(D1(v)); };
  const D2 tf_e2 = z_TF_ad<D2>(
      lift(gL), lift(Cm), lift(Qe), lift(te), lift(eE), lift(Qi), lift(ti),
      lift(eI), lift(Nt), lift(pce), lift(pci), lift(g), lift(Ke), lift(Ki),
      fe_d, fi_d, lift(E_in_ex), lift(E_in_in), lift(We), lift(ELe), Pe);
  const D2 tf_i2 = z_TF_ad<D2>(
      lift(gL), lift(Cm), lift(Qe), lift(te), lift(eE), lift(Qi), lift(ti),
      lift(eI), lift(Nt), lift(pce), lift(pci), lift(g), lift(Ke), lift(Ki),
      fe_d, fi_d, lift(I_in_ex), lift(I_in_in), lift(Wi), lift(ELi), Pi);

  const Inner _TF_e = tf_e2.val.val;
  const Inner dfe_TF_e = tf_e2.val.dot[0];
  const Inner dfi_TF_e = tf_e2.val.dot[1];
  const Inner d2fefe_e = tf_e2.dot[0].dot[0];
  const Inner d2fefi_e = tf_e2.dot[1].dot[0];
  const Inner d2fife_e = tf_e2.dot[0].dot[1];
  const Inner d2fifi_e = tf_e2.dot[1].dot[1];

  const Inner _TF_i = tf_i2.val.val;
  const Inner dfe_TF_i = tf_i2.val.dot[0];
  const Inner dfi_TF_i = tf_i2.val.dot[1];
  const Inner d2fefe_i = tf_i2.dot[0].dot[0];
  const Inner d2fefi_i = tf_i2.dot[1].dot[0];
  const Inner d2fife_i = tf_i2.dot[0].dot[1];
  const Inner d2fifi_i = tf_i2.dot[1].dot[1];

  Inner muV_e, sig_d, tv_d;
  z_fluct_muV_ad<Inner>(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
                        E, I, E_in_ex, E_in_in, We, ELe, muV_e, sig_d, tv_d);
  Inner muV_i;
  z_fluct_muV_ad<Inner>(gL, Cm, Qe, te, eE, Qi, ti, eI, Nt, pce, pci, g, Ke, Ki,
                        E, I, I_in_ex, I_in_in, Wi, ELi, muV_i, sig_d, tv_d);

  dx[(size_t)0 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      (_TF_e - E + Inner(0.5) * Cee * d2fefe_e + Inner(0.5) * Cei * d2fefi_e +
       Inner(0.5) * Cei * d2fife_e + Inner(0.5) * Cii * d2fifi_e) /
      T);
  dx[(size_t)1 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      (_TF_i - I + Inner(0.5) * Cee * d2fefe_i + Inner(0.5) * Cei * d2fefi_i +
       Inner(0.5) * Cei * d2fife_i + Inner(0.5) * Cii * d2fifi_i) /
      T);
  dx[(size_t)2 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      (_TF_e * (Inner(1.0) / T - _TF_e) / Ne + (_TF_e - E) * (_TF_e - E) +
       Inner(2.0) * Cee * dfe_TF_e + Inner(2.0) * Cei * dfi_TF_e -
       Inner(2.0) * Cee) /
      T);
  dx[(size_t)3 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      ((_TF_e - E) * (_TF_i - I) + Cee * dfe_TF_i + Cei * dfe_TF_e +
       Cei * dfi_TF_i + Cii * dfi_TF_e - Inner(2.0) * Cei) /
      T);
  dx[(size_t)4 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      (_TF_i * (Inner(1.0) / T - _TF_i) / Ni + (_TF_i - I) * (_TF_i - I) +
       Inner(2.0) * Cii * dfi_TF_i + Inner(2.0) * Cei * dfe_TF_i -
       Inner(2.0) * Cii) /
      T);
  dx[(size_t)5 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      -We / tw_e + be * E + ae * (muV_e - ELe) / tw_e);
  dx[(size_t)6 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      -Wi / tw_i + bi * I + ai * (muV_i - ELi) / tw_i);
  dx[(size_t)7 * (size_t)n_node * sw + nb] =
      tvb::ad::tvb_cast_scalar<Scalar>(-ou / tou);
}

template <typename S>
TVB_HW_INLINE void crbl_fluct_2d_ad(
    const S &Fe, const S &Fi, const S &Fe_ext, const S &Fi_ext, const S &Q_e,
    const S &tau_e, const S &Ee, const S &Q_i, const S &tau_i, const S &Ei,
    const S &Gl, const S &Cm, const S &El, const S &Ke, const S &Ki,
    S &mu_V_out, S &sigma_V_out, S &T_V_out, S &muGn_out) {
  constexpr double kE = 2.718281828459045;
  S fe = (Fe + S(1.0e-6)) + Fe_ext;
  S fi = (Fi + S(1.0e-6)) + Fi_ext;
  const S mu_Ge = Q_e * tau_e * fe * Ke;
  const S mu_Gi = Q_i * tau_i * fi * Ki;
  const S mu_G = Gl + mu_Ge + mu_Gi;
  const S mu_V = (S(kE) * (mu_Ge * Ee + mu_Gi * Ei + Gl * El)) / mu_G;
  const S muGn = mu_G / Gl;
  const S Tm = Cm / mu_G;
  const S Ue = Q_e / mu_G * (Ee - mu_V);
  const S Ui = Q_i / mu_G * (Ei - mu_V);
  const S t_e = (S(kE) * Ue * tau_e) / (S(2.0) * (tau_e + Tm));
  const S t_i = (S(kE) * Ui * tau_i) / (S(2.0) * (tau_i + Tm));
  const S sVe = (S(2.0) * Tm + tau_e) * (t_e * t_e) * Ke * fe;
  const S sVi = (S(2.0) * Tm + tau_i) * (t_i * t_i) * Ki * fi;
  const S sigma_V = tvb::ad::tvb_ad_sqrt(sVe + sVi);
  fe += S(1.0e-9);
  fi += S(1.0e-9);
  const S Tv_num =
      Ke * fe * Ue * Ue * tau_e * tau_e * S(kE * kE) +
      Ki * fi * Ui * Ui * tau_i * tau_i * S(kE * kE);
  const S sv_eps = sigma_V + S(1.0e-20);
  const S Tv_den = sv_eps * sv_eps;
  const S Tv = S(0.5) * Tv_num / Tv_den;
  mu_V_out = mu_V;
  sigma_V_out = sigma_V;
  T_V_out = Tv * Gl / Cm;
  muGn_out = muGn;
}

template <typename S>
TVB_HW_INLINE void crbl_fluct_3d_ad(
    const S &Fe, const S &Fi, const S &Fe_ext, const S &Qe_gr, const S &Te_gr,
    const S &Ee, const S &Qi, const S &Ti, const S &Ei, const S &Gl,
    const S &Cm, const S &El, const S &Ke_grc, const S &Ki, const S &Ke_ext,
    const S &Qe_ext, const S &Te_ext, S &mu_V_out, S &sigma_V_out, S &T_V_out,
    S &muGn_out) {
  constexpr double kE = 2.718281828459045;
  S fe_g = Fe + S(1.0e-6);
  S fe_m = Fe_ext;
  S fi = Fi + S(1.0e-6);
  const S muGe_g = Qe_gr * Ke_grc * Te_gr * fe_g;
  const S muGe_m = Qe_ext * Ke_ext * Te_ext * fe_m;
  const S muGi = Qi * Ki * Ti * fi;
  const S mu_G = Gl + muGe_g + muGe_m + muGi;
  const S mu_V = (S(kE) * (muGe_g * Ee + muGe_m * Ee + muGi * Ei + Gl * El)) /
                 mu_G;
  const S muGn = mu_G / Gl;
  const S Tm = Cm / mu_G;
  const S Ue_g = Qe_gr / mu_G * (Ee - mu_V);
  const S Ue_m = Qe_ext / mu_G * (Ee - mu_V);
  const S Ui = Qi / mu_G * (Ei - mu_V);
  const S tg = (S(kE) * Ue_g * Te_gr) / (S(2.0) * (Te_gr + Tm));
  const S tm = (S(kE) * Ue_m * Te_ext) / (S(2.0) * (Te_ext + Tm));
  const S ti = (S(kE) * Ui * Ti) / (S(2.0) * (Ti + Tm));
  const S sVe_g = (S(2.0) * Tm + Te_gr) * (tg * tg) * Ke_grc * fe_g;
  const S sVe_m = (S(2.0) * Tm + Te_ext) * (tm * tm) * Ke_ext * fe_m;
  const S sVi = (S(2.0) * Tm + Ti) * (ti * ti) * Ki * fi;
  const S sigma_V = tvb::ad::tvb_ad_sqrt(sVe_g + sVe_m + sVi);
  fe_m += S(1.0e-15);
  fe_g += S(1.0e-15);
  fi += S(1.0e-15);
  const S Tv_num =
      Ke_grc * fe_g * Ue_g * Ue_g * Te_gr * Te_gr * S(kE * kE) +
      Ke_ext * fe_m * Ue_m * Ue_m * Te_ext * Te_ext * S(kE * kE) +
      Ki * fi * Ui * Ui * Ti * Ti * S(kE * kE);
  const S sv_eps = sigma_V + S(1.0e-20);
  const S Tv = S(0.5) * Tv_num / (sv_eps * sv_eps);
  mu_V_out = mu_V;
  sigma_V_out = sigma_V;
  T_V_out = Tv * Gl / Cm;
  muGn_out = muGn;
}

template <typename S>
TVB_HW_INLINE S crbl_threshold_ad(const S &muV, const S &sigmaV, const S &TvN,
                                  const S &muGn, const S P[5]) {
  const S V = (muV + S(60.0)) / S(10.0);
  const S S_n = (sigmaV - S(4.0)) / S(6.0);
  const S T_n = TvN - S(0.5);
  return P[0] + P[1] * V + P[2] * S_n + P[3] * T_n +
         P[4] * tvb::ad::tvb_ad_log(muGn);
}

template <typename S>
TVB_HW_INLINE S crbl_firing_rate_ad(const S &muV, const S &sigmaV, const S &TvN,
                                    const S &Vthre, const S &Gl, const S &Cm,
                                    const S &alpha) {
  return S(0.5) / TvN * Gl / Cm *
         tvb::ad::tvb_ad_erfc((Vthre - muV) /
                              (S(1.4142135623730951) * sigmaV)) *
         alpha;
}

template <typename S>
TVB_HW_INLINE S crbl_TF_2d_ad(
    const S &Fe, const S &Fi, const S &Fe_ext, const S &Fi_ext, const S &Q_e,
    const S &tau_e, const S &Ee, const S &Q_i, const S &tau_i, const S &Ei,
    const S &Gl, const S &Cm, const S &El, const S &Ke, const S &Ki,
    const S &alpha, const S P[5]) {
  S mu_V, sigma_V, T_V, muGn;
  crbl_fluct_2d_ad(Fe, Fi, Fe_ext, Fi_ext, Q_e, tau_e, Ee, Q_i, tau_i, Ei, Gl,
                   Cm, El, Ke, Ki, mu_V, sigma_V, T_V, muGn);
  const S V_thre = crbl_threshold_ad(mu_V, sigma_V, T_V, muGn, P) * S(1000.0);
  return crbl_firing_rate_ad(mu_V, sigma_V, T_V, V_thre, Gl, Cm, alpha);
}

template <typename S>
TVB_HW_INLINE S crbl_TF_3d_ad(
    const S &Fe, const S &Fi, const S &Fe_ext, const S &Qe_gr, const S &Te_gr,
    const S &Ee, const S &Qi, const S &Ti, const S &Ei, const S &Gl,
    const S &Cm, const S &El, const S &Ke_grc, const S &Ki, const S &Ke_ext,
    const S &Qe_ext, const S &Te_ext, const S &alpha, const S P[5]) {
  S mu_V, sigma_V, T_V, muGn;
  crbl_fluct_3d_ad(Fe, Fi, Fe_ext, Qe_gr, Te_gr, Ee, Qi, Ti, Ei, Gl, Cm, El,
                   Ke_grc, Ki, Ke_ext, Qe_ext, Te_ext, mu_V, sigma_V, T_V,
                   muGn);
  const S V_thre = crbl_threshold_ad(mu_V, sigma_V, T_V, muGn, P) * S(1000.0);
  return crbl_firing_rate_ad(mu_V, sigma_V, T_V, V_thre, Gl, Cm, alpha);
}

template <typename Scalar>
static inline void dfun_crbl_ad(
    Scalar *__restrict dx, const Scalar *__restrict x, int node, int mode,
    int n_node, int n_modes, const Scalar *__restrict c,
    const Scalar *__restrict p, int n_parm) {
  using Inner = tvb::ad::PromoteDoubleT<Scalar>;
  const size_t sw = (size_t)n_modes;
  const size_t nb = (size_t)node * sw + (size_t)mode;
  const Scalar *pk = p + (size_t)node * (size_t)n_parm;
  auto rd = [&](int k) { return tvb::ad::tvb_cast_scalar<Inner>(pk[k]); };
  auto rx = [&](int sv) {
    return tvb::ad::tvb_cast_scalar<Inner>(
        x[(size_t)sv * (size_t)n_node * sw + nb]);
  };
  const Inner GrC = rx(0), GoC = rx(1), MLI = rx(2), PC = rx(3), noise = rx(4);
  const Inner mossy =
      tvb::ad::tvb_cast_scalar<Inner>(c[(size_t)0 * (size_t)n_node * sw + nb]);
  const Inner parallel =
      tvb::ad::tvb_cast_scalar<Inner>(c[(size_t)1 * (size_t)n_node * sw + nb]);
  const bool legacy_ee =
      static_cast<double>(tvb::ad::tvb_primal(pk[82])) != 0.0;
  const bool add_nz =
      static_cast<double>(tvb::ad::tvb_primal(pk[83])) != 0.0;
  Inner P_grc[5], P_goc[5], P_mli[5], P_pc[5];
  for (int k = 0; k < 5; ++k) {
    P_grc[k] = rd(62 + k);
    P_goc[k] = rd(67 + k);
    P_mli[k] = rd(72 + k);
    P_pc[k] = rd(77 + k);
  }
  const Inner gL_grc = rd(0), gL_goc = rd(1), gL_mli = rd(2), gL_pc = rd(3);
  const Inner EL_grc = rd(4), EL_goc = rd(5), EL_mli = rd(6), EL_pc = rd(7);
  const Inner Cm_grc = rd(8), Cm_goc = rd(9), Cm_mli = rd(10), Cm_pc = rd(11);
  const Inner E_e = rd(12), E_i = rd(13);
  const Inner Q_mf_grc = rd(14), Q_mf_goc = rd(15), Q_grc_goc = rd(16),
              Q_grc_mli = rd(17), Q_grc_pc = rd(18), Q_goc_grc = rd(19),
              Q_goc_goc = rd(20), Q_mli_mli = rd(21), Q_mli_pc = rd(22);
  const Inner tau_mf_grc = rd(23), tau_mf_goc = rd(24), tau_grc_goc = rd(25),
              tau_grc_mli = rd(26), tau_grc_pc = rd(27), tau_goc_grc = rd(28),
              tau_goc_goc = rd(29), tau_mli_mli = rd(30), tau_mli_pc = rd(31);
  const Inner K_mossy_grc = rd(32), K_mossy_goc = rd(33), K_grc_goc = rd(34),
              K_grc_mli = rd(35), K_grc_pc = rd(36), K_goc_goc = rd(37),
              K_mli_mli = rd(38), K_mli_pc = rd(39);
  const Inner alpha_grc = rd(45), alpha_goc = rd(46), alpha_mli = rd(47),
              alpha_pc = rd(48);
  const Inner T = rd(49), tau_OU = rd(50), weight_noise = rd(51);
  const Inner eie = rd(52), eiin = rd(53), ein_ex = rd(54);
  const Inner fm = rd(55), fp = rd(56), mf_to_grc = rd(57), mf_to_goc = rd(58),
              pf_to_goc = rd(59), pf_to_mli = rd(60), pf_to_pc = rd(61);

  const Inner wn = weight_noise * noise;
  Inner Fe_tod1 = mossy * fm * mf_to_grc + wn;
  Inner Fe_tod2 = mossy * fm * mf_to_goc + parallel * fp * pf_to_goc + wn;
  const Inner nz_mli_pc = add_nz ? wn : Inner(0.0);
  Inner Fe_tod3 = parallel * fp * pf_to_mli + nz_mli_pc;
  Inner Fe_tod4 = parallel * fp * pf_to_pc + nz_mli_pc;

  if (static_cast<double>(tvb::ad::tvb_primal(Fe_tod1 * K_mossy_grc)) < 0.0)
    Fe_tod1 = Inner(0.0);
  if (static_cast<double>(tvb::ad::tvb_primal(Fe_tod2 * K_mossy_goc)) < 0.0)
    Fe_tod2 = Inner(0.0);
  if (static_cast<double>(tvb::ad::tvb_primal(Fe_tod3 * K_grc_mli)) < 0.0)
    Fe_tod3 = Inner(0.0);
  if (static_cast<double>(tvb::ad::tvb_primal(Fe_tod4 * K_grc_pc)) < 0.0)
    Fe_tod4 = Inner(0.0);

  const Inner Fi_ext(0.0);
  const Inner goc_Ee = legacy_ee ? E_i : E_e;

  dx[(size_t)0 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      (crbl_TF_2d_ad(Fe_tod1 + eie, GoC, Inner(0.0), Fi_ext + eiin, Q_mf_grc,
                     tau_mf_grc, E_e, Q_goc_grc, tau_goc_grc, E_i, gL_grc,
                     Cm_grc, EL_grc, K_mossy_grc, K_mossy_goc, alpha_grc,
                     P_grc) -
       GrC) /
      T);
  dx[(size_t)1 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      (crbl_TF_3d_ad(GrC, GoC, Fe_tod2 + ein_ex, Q_grc_goc, tau_grc_goc,
                     goc_Ee, Q_goc_goc, tau_goc_goc, E_i, gL_goc, Cm_goc,
                     EL_goc, K_grc_goc, K_goc_goc, K_mossy_goc, Q_mf_goc,
                     tau_mf_goc, alpha_goc, P_goc) -
       GoC) /
      T);
  dx[(size_t)2 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      (crbl_TF_2d_ad(GrC, MLI, Fe_tod3, Fi_ext, Q_grc_mli, tau_grc_mli, E_e,
                     Q_mli_mli, tau_mli_mli, E_i, gL_mli, Cm_mli, EL_mli,
                     K_grc_mli, K_mli_mli, alpha_mli, P_mli) -
       MLI) /
      T);
  dx[(size_t)3 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(
      (crbl_TF_2d_ad(GrC, MLI, Fe_tod4, Fi_ext, Q_grc_pc, tau_grc_pc, E_e,
                     Q_mli_pc, tau_mli_pc, E_i, gL_pc, Cm_pc, EL_pc, K_grc_pc,
                     K_mli_pc, alpha_pc, P_pc) -
       PC) /
      T);
  dx[(size_t)4 * (size_t)n_node * sw + nb] =
      tvb::ad::tvb_cast_scalar<Scalar>(-noise / tau_OU);
}

#ifdef TVB_HAVE_GEN_KERNELS_HPP
template <typename Scalar>
static inline void dfun_mpr_legacy_ad(
    Scalar *dx, const Scalar *x, int node, int mode, int n_node, int n_modes,
    const Scalar *c, const Scalar *p, int n_parm, int n_cvar,
    const Scalar *lc = nullptr) {
  Scalar x_tmp[2];
  Scalar dx_tmp[2];
  Scalar c_tmp[2];
  Scalar p_tmp[7];
  const size_t sw = (size_t)n_modes;
  const size_t nb = (size_t)node * sw + (size_t)mode;
  const Scalar *pk = p + (size_t)node * (size_t)n_parm;
  x_tmp[0] = x[(size_t)0 * (size_t)n_node * sw + nb];
  x_tmp[1] = x[(size_t)1 * (size_t)n_node * sw + nb];
  c_tmp[0] = c[(size_t)0 * (size_t)n_node * sw + nb];
  c_tmp[1] =
      (n_cvar >= 2) ? c[(size_t)1 * (size_t)n_node * sw + nb] : Scalar(0.0);
  p_tmp[0] = pk[0];
  p_tmp[1] = pk[2];
  p_tmp[2] = pk[4];
  p_tmp[3] = pk[3];
  p_tmp[4] = pk[1];
  p_tmp[5] = pk[5];
  p_tmp[6] = (n_parm >= 7) ? pk[6] : Scalar(0.0);
  tvb::gen::ad::dfun_MontbrioPazoRoxin_ad<Scalar>(dx_tmp, x_tmp, 0, 0, 1, 1,
                                                  c_tmp, p_tmp, 7, nullptr, lc);
  dx[(size_t)0 * (size_t)n_node * sw + nb] = dx_tmp[0];
  dx[(size_t)1 * (size_t)n_node * sw + nb] = dx_tmp[1];
}
#endif

#endif  // TVB_HAS_DUAL_HPP

#undef TVB_HW_CRBL
#undef TVB_HW_XOFF
#undef TVB_HW_COFF
#undef TVB_HW_LCOFF
#undef TVB_HW_INLINE
#undef TVB_HW_NOINLINE
