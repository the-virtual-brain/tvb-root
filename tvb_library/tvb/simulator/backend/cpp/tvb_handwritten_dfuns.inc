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
#endif

template <int W>
TVB_HW_NOINLINE static void dfun_ct_mhsa(
    float *dx, const float *x, int node, int mode, int n_node, int n_modes,
    const float *c, const float *p, int n_parm, const float *derived) {
  (void)mode;
  (void)n_modes;
  if (!derived || n_parm < 16) {
    return;
  }

  const size_t x_off0 = (size_t)TVB_HW_XOFF(0);
  const size_t x_stride = (size_t)TVB_HW_XOFF(1) - x_off0;
  const size_t c_off0 = (size_t)TVB_HW_COFF(0);
  const size_t c_stride = (size_t)TVB_HW_COFF(1) - c_off0;
  const float *x_node = x + x_off0;
  float *dx_node = dx + x_off0;
  const float *c_node = c + c_off0;
  const float *pk = p + (size_t)node * (size_t)n_parm * (size_t)W;

  const bool per_region = derived[0] >= 0.5f;
  const float *w_base_all = derived + 1;

  for (int i = 0; i < W; ++i) {
    const double p0 = TVB_HW_CRBL(pk, 0);
    const double p1 = TVB_HW_CRBL(pk, 1);
    const double p2 = TVB_HW_CRBL(pk, 2);
    const double p3 = TVB_HW_CRBL(pk, 3);
    const double lam = TVB_HW_CRBL(pk, 4);
    const double leak = TVB_HW_CRBL(pk, 5);
    const double tau = TVB_HW_CRBL(pk, 6);
    const double tau_y = TVB_HW_CRBL(pk, 7);
    const double p8 = TVB_HW_CRBL(pk, 8);
    if (!std::isfinite(p0) || !std::isfinite(p1) || !std::isfinite(p2) ||
        !std::isfinite(p3) || !std::isfinite(tau) || !std::isfinite(tau_y) ||
        !std::isfinite(p8)) {
      continue;
    }
    const int H = (int)std::llround(p0);
    const int d_k = (int)std::llround(p1);
    const int d_v = (int)std::llround(p2);
    const int D = (int)std::llround(p3);
    const int act_kind = (int)std::llround(p8);
    const bool delta_rule = TVB_HW_CRBL(pk, 9) != 0.0;
    const bool norm_kq = TVB_HW_CRBL(pk, 10) != 0.0;
    const bool use_block_residual = TVB_HW_CRBL(pk, 11) != 0.0;
    const bool use_ln = TVB_HW_CRBL(pk, 12) != 0.0;
    const double input_sat = TVB_HW_CRBL(pk, 13);
    const double bw_alpha = TVB_HW_CRBL(pk, 14);
    const double bw_beta = TVB_HW_CRBL(pk, 15);

    if (H < 1 || H > 32 || d_k < 1 || d_k > 128 || d_v < 1 || d_v > 128 ||
        D < 1 || D > 256) {
      continue;
    }
    if (act_kind < 0 || act_kind > 3) {
      const size_t n_svar_cur =
          (size_t)D + (size_t)H * (size_t)d_v * (size_t)d_k + (size_t)H + 2u;
      const float qnan = std::nanf("");
      for (size_t sv = 0; sv < n_svar_cur; ++sv) {
        dx_node[sv * x_stride + (size_t)i] = qnan;
      }
      continue;
    }

    const int N_w = per_region ? n_node : 1;
    const int reg = (per_region && node < N_w) ? node : 0;

    const size_t n_q = (size_t)N_w * (size_t)H * (size_t)D * (size_t)d_k;
    const size_t n_v = (size_t)N_w * (size_t)H * (size_t)D * (size_t)d_v;
    const size_t n_y = (size_t)N_w * (size_t)H * (size_t)d_v * (size_t)D;
    const size_t n_A = (size_t)H * (size_t)d_k * (size_t)d_k;

    const float *W_Q_all = w_base_all;
    const float *W_K_all = W_Q_all + n_q;
    const float *W_V_all = W_K_all + n_q;
    const float *W_Y_all = W_V_all + n_v;
    const float *A_all = W_Y_all + n_y;
    const float *ln_gamma = A_all + n_A;
    const float *ln_beta = ln_gamma + D;
    const float *w_eeg = ln_beta + D;
    const float *w_bw = w_eeg + D;

    const float *W_Q_reg =
        W_Q_all + (size_t)reg * (size_t)H * (size_t)D * (size_t)d_k;
    const float *W_K_reg =
        W_K_all + (size_t)reg * (size_t)H * (size_t)D * (size_t)d_k;
    const float *W_V_reg =
        W_V_all + (size_t)reg * (size_t)H * (size_t)D * (size_t)d_v;
    const float *W_Y_reg =
        W_Y_all + (size_t)reg * (size_t)H * (size_t)d_v * (size_t)D;

    double x_in[256];
    double y_acc[256];
    if (input_sat > 0.0) {
      const double inv_sat = 1.0 / input_sat;
      for (int d = 0; d < D; ++d) {
        const double raw = (double)c_node[(size_t)d * c_stride + (size_t)i];
        x_in[d] = input_sat * std::tanh(raw * inv_sat);
        y_acc[d] = 0.0;
      }
    } else {
      for (int d = 0; d < D; ++d) {
        x_in[d] = (double)c_node[(size_t)d * c_stride + (size_t)i];
        y_acc[d] = 0.0;
      }
    }

    const size_t m_base = (size_t)D;
    const size_t s_base = (size_t)D + (size_t)H * (size_t)d_v * (size_t)d_k;
    const size_t sv_eeg = s_base + (size_t)H;
    const size_t sv_bw = sv_eeg + 1;
    const bool discrete_m = (tau <= 0.0);
    const double u_rate = discrete_m ? lam : (1.0 / tau);
    const bool discrete_y = (tau_y <= 0.0);
    const double inv_tau_y = discrete_y ? 1.0 : (1.0 / tau_y);

    double s_sum = 0.0;

    for (int h = 0; h < H; ++h) {
      const float *wq_h = W_Q_reg + (size_t)h * (size_t)D * (size_t)d_k;
      const float *wk_h = W_K_reg + (size_t)h * (size_t)D * (size_t)d_k;
      const float *wv_h = W_V_reg + (size_t)h * (size_t)D * (size_t)d_v;
      const float *wy_h = W_Y_reg + (size_t)h * (size_t)d_v * (size_t)D;
      const float *A_h = A_all + (size_t)h * (size_t)d_k * (size_t)d_k;

      double q[128], k[128], v[128], Aq[128];
      for (int ki = 0; ki < d_k; ++ki) {
        q[ki] = 0.0;
        k[ki] = 0.0;
      }
      for (int vi = 0; vi < d_v; ++vi) {
        v[vi] = 0.0;
      }

      for (int d = 0; d < D; ++d) {
        const double xd = x_in[d];
        const float *wq_d = wq_h + (size_t)d * (size_t)d_k;
        const float *wk_d = wk_h + (size_t)d * (size_t)d_k;
        const float *wv_d = wv_h + (size_t)d * (size_t)d_v;
        for (int ki = 0; ki < d_k; ++ki) {
          q[ki] += xd * (double)wq_d[ki];
          k[ki] += xd * (double)wk_d[ki];
        }
        for (int vi = 0; vi < d_v; ++vi) {
          v[vi] += xd * (double)wv_d[vi];
        }
      }

      if (act_kind == 0) {
        for (int ki = 0; ki < d_k; ++ki) {
          if (k[ki] < 0.0) k[ki] = 0.0;
          if (q[ki] < 0.0) q[ki] = 0.0;
        }
      } else if (act_kind == 1) {
        for (int ki = 0; ki < d_k; ++ki) {
          k[ki] = (k[ki] >= 0.0) ? (k[ki] + 1.0) : std::exp(k[ki]);
          q[ki] = (q[ki] >= 0.0) ? (q[ki] + 1.0) : std::exp(q[ki]);
        }
      } else if (act_kind == 2) {
        // linear feature map: identity on q and k
      } else {
        for (int ki = 0; ki < d_k; ++ki) {
          k[ki] = std::tanh(k[ki]);
          q[ki] = std::tanh(q[ki]);
        }
      }

      if (norm_kq) {
        double k_sq = 0.0, q_sq = 0.0;
        for (int ki = 0; ki < d_k; ++ki) {
          k_sq += k[ki] * k[ki];
          q_sq += q[ki] * q[ki];
        }
        const double inv_k = 1.0 / (std::sqrt(k_sq) + 1e-3);
        const double inv_q = 1.0 / (std::sqrt(q_sq) + 1e-3);
        for (int ki = 0; ki < d_k; ++ki) {
          k[ki] *= inv_k;
          q[ki] *= inv_q;
        }
      }

      for (int ki = 0; ki < d_k; ++ki) {
        const float *A_row = A_h + (size_t)ki * (size_t)d_k;
        double acc = 0.0;
        for (int kj = 0; kj < d_k; ++kj) {
          acc += (double)A_row[kj] * q[kj];
        }
        Aq[ki] = acc;
      }

      const size_t mh_off = m_base + (size_t)h * (size_t)d_v * (size_t)d_k;
      double dm_sq = 0.0;
      for (int vi = 0; vi < d_v; ++vi) {
        const size_t row_off = mh_off + (size_t)vi * (size_t)d_k;
        double pred_v = 0.0;
        if (delta_rule) {
          for (int ki = 0; ki < d_k; ++ki) {
            const double m_old =
                (double)x_node[(row_off + (size_t)ki) * x_stride + (size_t)i];
            pred_v += m_old * k[ki];
          }
        }
        const double err_v = v[vi] - pred_v;
        double ov = 0.0;
        for (int ki = 0; ki < d_k; ++ki) {
          const size_t sv_idx = row_off + (size_t)ki;
          const double m_old = (double)x_node[sv_idx * x_stride + (size_t)i];
          const double target = err_v * k[ki];
          const double dm = u_rate * (target - leak * m_old);
          dm_sq += dm * dm;
          const double m_eval = discrete_m ? (m_old + dm) : m_old;
          dx_node[sv_idx * x_stride + (size_t)i] =
              (float)(discrete_m ? m_eval : dm);
          ov += m_eval * Aq[ki];
        }
        const float *wy_hv = wy_h + (size_t)vi * (size_t)D;
        for (int d = 0; d < D; ++d) {
          y_acc[d] += ov * (double)wy_hv[d];
        }
      }

      const double s_h = std::sqrt(dm_sq);
      s_sum += s_h;
      const size_t s_sv = s_base + (size_t)h;
      if (discrete_y) {
        dx_node[s_sv * x_stride + (size_t)i] = (float)s_h;
      } else {
        const double s_old = (double)x_node[s_sv * x_stride + (size_t)i];
        dx_node[s_sv * x_stride + (size_t)i] =
            (float)((s_h - s_old) * inv_tau_y);
      }
    }

    if (use_block_residual) {
      for (int d = 0; d < D; ++d) {
        y_acc[d] += x_in[d];
      }
    }

    if (use_ln) {
      double mean = 0.0;
      for (int d = 0; d < D; ++d) mean += y_acc[d];
      mean /= (double)D;
      double var = 0.0;
      for (int d = 0; d < D; ++d) {
        const double diff = y_acc[d] - mean;
        var += diff * diff;
      }
      var /= (double)D;
      const double inv_std = 1.0 / std::sqrt(var + 1e-5);
      for (int d = 0; d < D; ++d) {
        y_acc[d] = (double)ln_gamma[d] * ((y_acc[d] - mean) * inv_std) +
                   (double)ln_beta[d];
      }
    }

    double eeg_raw = 0.0;
    double y_sq = 0.0;
    double w_bw_dot = 0.0;
    for (int d = 0; d < D; ++d) {
      const double yd = y_acc[d];
      if (discrete_y) {
        dx_node[(size_t)d * x_stride + (size_t)i] = (float)yd;
      } else {
        const double y_old = (double)x_node[(size_t)d * x_stride + (size_t)i];
        dx_node[(size_t)d * x_stride + (size_t)i] =
            (float)((yd - y_old) * inv_tau_y);
      }
      eeg_raw += (double)w_eeg[d] * yd;
      y_sq += yd * yd;
      w_bw_dot += (double)w_bw[d] * yd;
    }

    const double bw_raw = bw_alpha * std::sqrt(y_sq / (double)D) +
                          bw_beta * (s_sum / (double)H) + w_bw_dot;
    if (discrete_y) {
      dx_node[sv_eeg * x_stride + (size_t)i] = (float)eeg_raw;
      dx_node[sv_bw * x_stride + (size_t)i] = (float)bw_raw;
    } else {
      const double eeg_old = (double)x_node[sv_eeg * x_stride + (size_t)i];
      const double bw_old = (double)x_node[sv_bw * x_stride + (size_t)i];
      dx_node[sv_eeg * x_stride + (size_t)i] =
          (float)((eeg_raw - eeg_old) * inv_tau_y);
      dx_node[sv_bw * x_stride + (size_t)i] =
          (float)((bw_raw - bw_old) * inv_tau_y);
    }
  }
}

#undef TVB_HW_CRBL
#undef TVB_HW_XOFF
#undef TVB_HW_COFF
#undef TVB_HW_LCOFF
#undef TVB_HW_INLINE
#undef TVB_HW_NOINLINE
