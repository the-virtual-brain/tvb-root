# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""Expression-driven C++ dfun generator (v2) for the TvbCpp backend.

TVB models declare their derivatives as Python expression strings
(``state_variable_dfuns``) plus optional ``dfun_intermediates``,
``dfun_helpers`` and ``dfun_constants``.  This module translates those
expressions into per-model C++17 SIMD dfun kernels (``template <int W>``
kernels in ``namespace tvb::gen`` plus optional ``extern "C"`` dispatchers and
metadata tables).  Code *emission* (``emit_sources``, ``emit_kernels_header``,
``emit_meta_cpp``) is deliberately separate from *compilation*: the package
build emits the sources once and compiles them into the nanobind extension,
while runtime user-defined models compile in-process via ``expr_compiler`` to
``ExprVm`` bytecode without invoking a C++ compiler.

``python -m tvb.simulator.backend.cpp.dfungen --emit PATH`` (plus
optional ``--emit-kernels PATH`` and ``--emit-meta-cpp PATH``) is the CLI
entry point the build invokes.

This is NOT monolithic kernel generation: only per-model derivative
functions are emitted; all control flow (integration, coupling, monitors,
sweeps) stays in the prebuilt C++ core.
"""

import ast
import hashlib
import importlib
import inspect
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# precision allowlists & local-coupling wiring
# ---------------------------------------------------------------------------

#: Verified Precision Allowlist — models compiled with inner ``double`` math
#: (load/store ``float``) for numerical stability. Empty: KIonEx & MPR run in
#: single-precision float32.
_INNER_DOUBLE_MODELS = frozenset()

#: Verified Precision Allowlist — models compiled with inner
#: ``TvbComplex64`` (pure-``<cmath>`` complex double) math (Cardano branch cut).
#: Note: CoombesByrne and CoombesByrne2D are purely real float32.
_COMPLEX_DOUBLE_MODELS = frozenset((
    "EpileptorCodim3",
    "EpileptorCodim3SlowMod",
))

_HOPFIELD_STATIC_DFUNS = {
    "x": "(-x + Coupling_Term) / taux",
    "theta": "(-x + Coupling_Term) / taux",
}
_HOPFIELD_DYNAMIC_DFUNS = {
    "x": "(-x + Coupling_Term) / taux",
    "theta": "(-theta + Coupling_Term_theta) / tauT",
}


def _is_builtin_hopfield(name: str, svars, params, svd: dict) -> bool:
    """True for the stock dual-mode Hopfield model (static/dynamic threshold)."""
    if name != "Hopfield":
        return False
    if [str(s) for s in svars] != ["x", "theta"] or "dynamic" not in params:
        return False
    norm = {str(k): str(v).strip() for k, v in (svd or {}).items()}
    return norm in (_HOPFIELD_STATIC_DFUNS, _HOPFIELD_DYNAMIC_DFUNS)

#: Declarative local-coupling (surface ``lc``) wiring for the 17 dfungen stock
#: models that read ``local_coupling`` in their Python ``dfun``.  Each entry
#: specifies:
#:   - ``n_channels``: number of ``lc`` channels (1 or 2)
#:   - ``add_cvar``: ``{cvar_idx: expr}`` added to coupling term ``cvar_idx``
#:   - ``add_param``: ``{param_name: expr}`` added to parameter ``param_name``
#:   - ``post_add_dx``: ``{svar_name: expr}`` added to derivative of ``svar``
#:   - ``post_add_sin_lc0_svar``: ``svar_name`` receiving ``+ sin(lc_0)`` when
#:     ``lc != nullptr`` (zero cost when ``lc == nullptr``)
#:   - ``svar_subst``: ``{svar_name: {ident: replacement}}`` identifier
#:     substitution applied only while translating that state variable's dfun
_LOCAL_COUPLING_SPEC = {
    "Linear": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "Generic2dOscillator": {
        "n_channels": 1,
        "post_add_dx": {"V": "(d * tau * lc_0)"},
    },
    "Kuramoto": {
        "n_channels": 1,
        "post_add_sin_lc0_svar": "theta",
    },
    "SupHopf": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "ReducedWongWang": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "ReducedWongWangExcInh": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "DecoBalancedExcInh": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "WilsonCowan": {
        "n_channels": 2,
        "add_param": {"P": "(lc_0 + lc_1)", "Q": "(lc_0 + lc_1)"},
    },
    "JansenRit": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "ZetterbergJansen": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "Epileptor": {
        "n_channels": 1,
        "add_param": {"Iext": "lc_0"},
    },
    "Epileptor2D": {
        "n_channels": 1,
        "add_param": {"Iext": "lc_0"},
    },
    "EpileptorRestingState": {
        "n_channels": 2,
        "add_param": {"Iext": "lc_0"},
        "post_add_dx": {"x_rs": "(d_rs * tau_rs * lc_1)"},
    },
    "KIonEx": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "LarterBreakspear": {
        "n_channels": 1,
        "svar_subst": {"V": {"QV": "(QV + lc_0)"}},
    },
    "ReducedSetFitzHughNagumo": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
    "ReducedSetHindmarshRose": {
        "n_channels": 1,
        "add_cvar": {0: "lc_0"},
    },
}

# ---------------------------------------------------------------------------
# expression translation
# ---------------------------------------------------------------------------

_FN_MAP_DOUBLE = {
    "sin": "sin", "cos": "cos", "tan": "tan", "exp": "exp", "log": "log",
    "log10": "log10", "sqrt": "sqrt", "tanh": "tanh", "sinh": "sinh",
    "cosh": "cosh", "atan": "atan", "asin": "asin", "acos": "acos",
    "atan2": "atan2", "arctan2": "atan2", "erf": "erf", "erfc": "erfc",
    "abs": "fabs", "fabs": "fabs", "floor": "floor", "ceil": "ceil",
    "sign": "tvb_sign", "minimum": "fmin", "maximum": "fmax",
    "pow": "tvb_pow", "arctan": "atan", "arcsin": "asin", "arccos": "acos",
    "log1p": "log1p", "expm1": "expm1", "hypot": "hypot", "cbrt": "cbrt",
    "real": "tvb_real", "imag": "tvb_imag",
}

_FN_MAP_FLOAT = {
    "sin": "sinf", "cos": "cosf", "tan": "tanf", "exp": "expf", "log": "logf",
    "log10": "log10f", "sqrt": "sqrtf", "tanh": "tanhf", "sinh": "sinhf",
    "cosh": "coshf", "atan": "atanf", "asin": "asinf", "acos": "acosf",
    "atan2": "atan2f", "arctan2": "atan2f", "erf": "erff", "erfc": "erfcf",
    "abs": "fabsf", "fabs": "fabsf", "floor": "floorf", "ceil": "ceilf",
    "sign": "tvb_signf", "minimum": "fminf", "maximum": "fmaxf",
    "pow": "tvb_powf", "arctan": "atanf", "arcsin": "asinf", "arccos": "acosf",
    "log1p": "log1pf", "expm1": "expm1f", "hypot": "hypotf", "cbrt": "cbrtf",
    "real": "tvb_real", "imag": "tvb_imag",
}

_FN_MAP_COMPLEX = {
    "sin": "tvb_csin", "cos": "tvb_ccos", "tan": "tvb_ctan", "exp": "tvb_cexp",
    "log": "tvb_clog", "log10": "tvb_clog10", "sqrt": "tvb_csqrt",
    "tanh": "tvb_ctanh", "sinh": "tvb_csinh", "cosh": "tvb_ccosh",
    "atan": "tvb_catan", "asin": "tvb_casin", "acos": "tvb_cacos",
    "atan2": "tvb_atan2_c", "arctan2": "tvb_atan2_c",
    "erf": "tvb_erf_c", "erfc": "tvb_erfc_c",
    "abs": "tvb_cabs", "fabs": "tvb_cabs", "floor": "tvb_floor_c",
    "ceil": "tvb_ceil_c", "sign": "tvb_sign_c", "minimum": "tvb_fmin_c",
    "maximum": "tvb_fmax_c", "pow": "tvb_pow", "arctan": "tvb_catan",
    "arcsin": "tvb_casin", "arccos": "tvb_cacos", "log1p": "tvb_log1p_c",
    "expm1": "tvb_expm1_c", "hypot": "tvb_hypot_c", "cbrt": "tvb_cbrt_c",
    "real": "tvb_real", "imag": "tvb_imag",
}

_BINARY_MATH_FNS = frozenset({
    "minimum", "maximum", "pow", "hypot", "atan2", "arctan2",
})
_ALLOWED_CALL_RECEIVERS = frozenset({
    "math", "np", "numpy", "nb", "numba", "scipy", "special",
})

_FN_MAP_AD_REAL = {
    "sin": "tvb_ad_sin", "cos": "tvb_ad_cos", "tan": "tvb_ad_tan",
    "exp": "tvb_ad_exp", "log": "tvb_ad_log", "log10": "tvb_ad_log10",
    "sqrt": "tvb_ad_sqrt", "tanh": "tvb_ad_tanh", "sinh": "tvb_ad_sinh",
    "cosh": "tvb_ad_cosh", "atan": "tvb_ad_atan", "asin": "tvb_ad_asin",
    "acos": "tvb_ad_acos", "atan2": "tvb_ad_atan2", "arctan2": "tvb_ad_atan2",
    "erf": "tvb_ad_erf", "erfc": "tvb_ad_erfc", "abs": "tvb_ad_fabs",
    "fabs": "tvb_ad_fabs", "floor": "tvb_ad_floor", "ceil": "tvb_ad_ceil",
    "sign": "tvb_ad_sign", "minimum": "tvb_ad_fmin", "maximum": "tvb_ad_fmax",
    "pow": "tvb_ad_pow", "arctan": "tvb_ad_atan", "arcsin": "tvb_ad_asin",
    "arccos": "tvb_ad_acos", "log1p": "tvb_ad_log1p", "expm1": "tvb_ad_expm1",
    "hypot": "tvb_ad_hypot", "cbrt": "tvb_ad_cbrt",
    "real": "tvb_ad_real", "imag": "tvb_ad_imag",
}

_FN_MAP_AD_COMPLEX = {
    "sin": "tvb_ad_csin", "cos": "tvb_ad_ccos", "tan": "tvb_ad_ctan",
    "exp": "tvb_ad_cexp", "log": "tvb_ad_clog", "log10": "tvb_ad_clog10",
    "sqrt": "tvb_ad_csqrt", "tanh": "tvb_ad_ctanh", "sinh": "tvb_ad_csinh",
    "cosh": "tvb_ad_ccosh", "atan": "tvb_ad_catan", "asin": "tvb_ad_casin",
    "acos": "tvb_ad_cacos", "atan2": "tvb_ad_atan2_c",
    "arctan2": "tvb_ad_atan2_c", "erf": "tvb_ad_erf_c",
    "erfc": "tvb_ad_erfc_c", "abs": "tvb_ad_cabs", "fabs": "tvb_ad_cabs",
    "floor": "tvb_ad_floor_c", "ceil": "tvb_ad_ceil_c", "sign": "tvb_ad_sign_c",
    "minimum": "tvb_ad_fmin_c", "maximum": "tvb_ad_fmax_c", "pow": "tvb_ad_pow",
    "arctan": "tvb_ad_catan", "arcsin": "tvb_ad_casin", "arccos": "tvb_ad_cacos",
    "log1p": "tvb_ad_log1p_c", "expm1": "tvb_ad_expm1_c",
    "hypot": "tvb_ad_hypot_c", "cbrt": "tvb_ad_cbrt_c",
    "real": "tvb_ad_real", "imag": "tvb_ad_imag",
}

# Backwards-compatible alias
_FN_MAP = _FN_MAP_DOUBLE

_GEN_NAMESPACE_HELPERS = r"""
namespace tvb::gen {

static constexpr float kPiF = 3.14159265358979323846f;
static constexpr double kPiD = 3.14159265358979323846;

// Internal POD complex-double using only <cmath> (avoids C++ standard-library
// complex templates and COMDAT/weak-symbol merging across multi-ISA TUs).
struct TvbComplex64 {
  double re;
  double im;

  constexpr TvbComplex64() : re(0.0), im(0.0) {}
  explicit constexpr TvbComplex64(double r) : re(r), im(0.0) {}
  constexpr TvbComplex64(double r, double i) : re(r), im(i) {}

  constexpr double real() const { return re; }
  constexpr double imag() const { return im; }

  constexpr TvbComplex64 operator+() const { return *this; }
  constexpr TvbComplex64 operator-() const { return {-re, -im}; }

  TvbComplex64 &operator+=(const TvbComplex64 &o) { re += o.re; im += o.im; return *this; }
  TvbComplex64 &operator-=(const TvbComplex64 &o) { re -= o.re; im -= o.im; return *this; }
  TvbComplex64 &operator+=(double o) { re += o; return *this; }
  TvbComplex64 &operator-=(double o) { re -= o; return *this; }
  TvbComplex64 &operator*=(double o) { re *= o; im *= o; return *this; }
  TvbComplex64 &operator/=(double o) { re /= o; im /= o; return *this; }
};

[[maybe_unused]] static inline constexpr TvbComplex64 operator+(const TvbComplex64 &a, const TvbComplex64 &b) {
  return {a.re + b.re, a.im + b.im};
}
[[maybe_unused]] static inline constexpr TvbComplex64 operator+(const TvbComplex64 &a, double b) {
  return {a.re + b, a.im};
}
[[maybe_unused]] static inline constexpr TvbComplex64 operator+(double a, const TvbComplex64 &b) {
  return {a + b.re, b.im};
}

[[maybe_unused]] static inline constexpr TvbComplex64 operator-(const TvbComplex64 &a, const TvbComplex64 &b) {
  return {a.re - b.re, a.im - b.im};
}
[[maybe_unused]] static inline constexpr TvbComplex64 operator-(const TvbComplex64 &a, double b) {
  return {a.re - b, a.im};
}
[[maybe_unused]] static inline constexpr TvbComplex64 operator-(double a, const TvbComplex64 &b) {
  return {a - b.re, -b.im};
}

[[maybe_unused]] static inline constexpr TvbComplex64 operator*(const TvbComplex64 &a, const TvbComplex64 &b) {
  return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
[[maybe_unused]] static inline constexpr TvbComplex64 operator*(const TvbComplex64 &a, double b) {
  return {a.re * b, a.im * b};
}
[[maybe_unused]] static inline constexpr TvbComplex64 operator*(double a, const TvbComplex64 &b) {
  return {a * b.re, a * b.im};
}

[[maybe_unused]] static inline TvbComplex64 operator/(const TvbComplex64 &a, const TvbComplex64 &b) {
  if (std::fabs(b.re) >= std::fabs(b.im)) {
    const double r = b.im / b.re;
    const double d = b.re + b.im * r;
    return {(a.re + a.im * r) / d, (a.im - a.re * r) / d};
  }
  const double r = b.re / b.im;
  const double d = b.im + b.re * r;
  return {(a.re * r + a.im) / d, (a.im * r - a.re) / d};
}
[[maybe_unused]] static inline constexpr TvbComplex64 operator/(const TvbComplex64 &a, double b) {
  return {a.re / b, a.im / b};
}
[[maybe_unused]] static inline TvbComplex64 operator/(double a, const TvbComplex64 &b) {
  return TvbComplex64(a, 0.0) / b;
}

[[maybe_unused]] static inline double tvb_creal(const TvbComplex64 &v) { return v.re; }
[[maybe_unused]] static inline double tvb_creal(double v) { return v; }
[[maybe_unused]] static inline double tvb_cimag(const TvbComplex64 &v) { return v.im; }
[[maybe_unused]] static inline double tvb_cimag(double) { return 0.0; }

[[maybe_unused]] static inline double tvb_cabs(const TvbComplex64 &v) {
  return std::hypot(v.re, v.im);
}
[[maybe_unused]] static inline double tvb_cabs(double v) { return std::fabs(v); }

[[maybe_unused]] static inline double tvb_carg(const TvbComplex64 &v) {
  return std::atan2(v.im, v.re);
}
[[maybe_unused]] static inline double tvb_carg(double v) {
  return std::atan2(0.0, v);
}

[[maybe_unused]] static inline TvbComplex64 tvb_csqrt(const TvbComplex64 &z) {
  if (z.im == 0.0) {
    if (z.re >= 0.0) return {std::sqrt(z.re), 0.0};
    return {0.0, std::sqrt(-z.re)};
  }
  const double r = std::hypot(z.re, z.im);
  if (z.re >= 0.0) {
    const double u = std::sqrt(0.5 * (r + z.re));
    return {u, z.im / (2.0 * u)};
  }
  double v = std::sqrt(0.5 * (r - z.re));
  if (z.im < 0.0) v = -v;
  return {z.im / (2.0 * v), v};
}
[[maybe_unused]] static inline TvbComplex64 tvb_csqrt(double x) {
  return tvb_csqrt(TvbComplex64(x, 0.0));
}

[[maybe_unused]] static inline TvbComplex64 tvb_cexp(const TvbComplex64 &z) {
  const double er = std::exp(z.re);
  return {er * std::cos(z.im), er * std::sin(z.im)};
}
[[maybe_unused]] static inline TvbComplex64 tvb_cexp(double x) {
  return {std::exp(x), 0.0};
}

[[maybe_unused]] static inline TvbComplex64 tvb_clog(const TvbComplex64 &z) {
  return {std::log(std::hypot(z.re, z.im)), std::atan2(z.im, z.re)};
}
[[maybe_unused]] static inline TvbComplex64 tvb_clog(double x) {
  return tvb_clog(TvbComplex64(x, 0.0));
}

[[maybe_unused]] static inline TvbComplex64 tvb_clog10(const TvbComplex64 &z) {
  constexpr double kInvLn10 = 0.434294481903251827651128918916605082;
  const TvbComplex64 l = tvb_clog(z);
  return {l.re * kInvLn10, l.im * kInvLn10};
}
[[maybe_unused]] static inline TvbComplex64 tvb_clog10(double x) {
  return tvb_clog10(TvbComplex64(x, 0.0));
}

[[maybe_unused]] static inline TvbComplex64 tvb_cpow(TvbComplex64 b, double e) {
  if (b.im == 0.0) b.im = 0.0;
  if (b.re == 0.0 && b.im == 0.0) {
    if (e == 0.0) return {1.0, 0.0};
    if (e > 0.0) return {0.0, 0.0};
    return {std::pow(0.0, e), 0.0};
  }
  const double r = std::hypot(b.re, b.im);
  const double th = std::atan2(b.im, b.re);
  const double rn = std::pow(r, e);
  const double ang = th * e;
  return {rn * std::cos(ang), rn * std::sin(ang)};
}
[[maybe_unused]] static inline TvbComplex64 tvb_cpow(TvbComplex64 b, const TvbComplex64 &e) {
  if (b.im == 0.0) b.im = 0.0;
  if (e.im == 0.0) return tvb_cpow(b, e.re);
  if (b.re == 0.0 && b.im == 0.0) {
    if (e.re > 0.0) return {0.0, 0.0};
  }
  return tvb_cexp(e * tvb_clog(b));
}
[[maybe_unused]] static inline TvbComplex64 tvb_cpow(double b, const TvbComplex64 &e) {
  return tvb_cpow(TvbComplex64(b, 0.0), e);
}

[[maybe_unused]] static inline TvbComplex64 tvb_csin(const TvbComplex64 &z) {
  return {std::sin(z.re) * std::cosh(z.im), std::cos(z.re) * std::sinh(z.im)};
}
[[maybe_unused]] static inline TvbComplex64 tvb_csin(double x) {
  return {std::sin(x), 0.0};
}

[[maybe_unused]] static inline TvbComplex64 tvb_ccos(const TvbComplex64 &z) {
  return {std::cos(z.re) * std::cosh(z.im), -std::sin(z.re) * std::sinh(z.im)};
}
[[maybe_unused]] static inline TvbComplex64 tvb_ccos(double x) {
  return {std::cos(x), 0.0};
}

[[maybe_unused]] static inline TvbComplex64 tvb_ctan(const TvbComplex64 &z) {
  return tvb_csin(z) / tvb_ccos(z);
}
[[maybe_unused]] static inline TvbComplex64 tvb_ctan(double x) {
  return {std::tan(x), 0.0};
}

[[maybe_unused]] static inline TvbComplex64 tvb_csinh(const TvbComplex64 &z) {
  return {std::sinh(z.re) * std::cos(z.im), std::cosh(z.re) * std::sin(z.im)};
}
[[maybe_unused]] static inline TvbComplex64 tvb_csinh(double x) {
  return {std::sinh(x), 0.0};
}

[[maybe_unused]] static inline TvbComplex64 tvb_ccosh(const TvbComplex64 &z) {
  return {std::cosh(z.re) * std::cos(z.im), std::sinh(z.re) * std::sin(z.im)};
}
[[maybe_unused]] static inline TvbComplex64 tvb_ccosh(double x) {
  return {std::cosh(x), 0.0};
}

[[maybe_unused]] static inline TvbComplex64 tvb_ctanh(const TvbComplex64 &z) {
  return tvb_csinh(z) / tvb_ccosh(z);
}
[[maybe_unused]] static inline TvbComplex64 tvb_ctanh(double x) {
  return {std::tanh(x), 0.0};
}

[[maybe_unused]] static inline TvbComplex64 tvb_casin(const TvbComplex64 &z) {
  const TvbComplex64 iz(-z.im, z.re);
  const TvbComplex64 w = tvb_clog(iz + tvb_csqrt(1.0 - z * z));
  return {w.im, -w.re};
}
[[maybe_unused]] static inline TvbComplex64 tvb_casin(double x) {
  return tvb_casin(TvbComplex64(x, 0.0));
}

[[maybe_unused]] static inline TvbComplex64 tvb_cacos(const TvbComplex64 &z) {
  const TvbComplex64 s = tvb_casin(z);
  return {0.5 * kPiD - s.re, -s.im};
}
[[maybe_unused]] static inline TvbComplex64 tvb_cacos(double x) {
  return tvb_cacos(TvbComplex64(x, 0.0));
}

[[maybe_unused]] static inline TvbComplex64 tvb_catan(const TvbComplex64 &z) {
  const TvbComplex64 num(z.re, 1.0 + z.im);
  const TvbComplex64 den(-z.re, 1.0 - z.im);
  const TvbComplex64 l = tvb_clog(num / den);
  return {-0.5 * l.im, 0.5 * l.re};
}
[[maybe_unused]] static inline TvbComplex64 tvb_catan(double x) {
  return {std::atan(x), 0.0};
}

[[maybe_unused]] static inline bool tvb_bool(bool v) { return v; }
[[maybe_unused]] static inline bool tvb_bool(float v) { return v != 0.0f; }
[[maybe_unused]] static inline bool tvb_bool(double v) { return v != 0.0; }
[[maybe_unused]] static inline bool tvb_bool(const TvbComplex64 &v) {
  return v.re != 0.0 || v.im != 0.0;
}

[[maybe_unused]] static inline float tvb_real(float v) { return v; }
[[maybe_unused]] static inline double tvb_real(double v) { return v; }
[[maybe_unused]] static inline double tvb_real(bool v) { return v ? 1.0 : 0.0; }
[[maybe_unused]] static inline double tvb_real(const TvbComplex64 &v) { return v.re; }

[[maybe_unused]] static inline float tvb_imag(float) { return 0.0f; }
[[maybe_unused]] static inline double tvb_imag(double) { return 0.0; }
[[maybe_unused]] static inline double tvb_imag(const TvbComplex64 &v) { return v.im; }

[[maybe_unused]] static inline TvbComplex64 cplx(double v) { return {v, 0.0}; }
[[maybe_unused]] static inline TvbComplex64 cplx(float v) { return {(double)v, 0.0}; }
[[maybe_unused]] static inline TvbComplex64 cplx(bool v) { return {v ? 1.0 : 0.0, 0.0}; }
[[maybe_unused]] static inline TvbComplex64 cplx(const TvbComplex64 &v) { return v; }

[[maybe_unused]] static inline TvbComplex64 tvb_sel_c(
    bool cond, const TvbComplex64 &a, const TvbComplex64 &b) {
  return cond ? a : b;
}

[[maybe_unused]] static inline bool tvb_is_nan_f(float v) {
  uint32_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(bits));
  return ((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x007FFFFFu) != 0u);
}
[[maybe_unused]] static inline bool tvb_is_nan_d(double v) {
  uint64_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(bits));
  return ((bits & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) &&
         ((bits & 0x000FFFFFFFFFFFFFULL) != 0u);
}

[[maybe_unused]] static inline float tvb_signf(float v) {
  if (tvb_is_nan_f(v)) return v;
  return v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f);
}
[[maybe_unused]] static inline double tvb_sign(double v) {
  if (tvb_is_nan_d(v)) return v;
  return v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0);
}
[[maybe_unused]] static inline double tvb_sign_c(const TvbComplex64 &v) {
  return tvb_sign(v.re);
}
[[maybe_unused]] static inline double tvb_sign_c(double v) { return tvb_sign(v); }

[[maybe_unused]] static inline double tvb_floor_c(const TvbComplex64 &v) {
  return std::floor(v.re);
}
[[maybe_unused]] static inline double tvb_floor_c(double v) { return std::floor(v); }

[[maybe_unused]] static inline double tvb_ceil_c(const TvbComplex64 &v) {
  return std::ceil(v.re);
}
[[maybe_unused]] static inline double tvb_ceil_c(double v) { return std::ceil(v); }

[[maybe_unused]] static inline double tvb_fmin_c(const TvbComplex64 &a,
                                                 const TvbComplex64 &b) {
  return std::fmin(a.re, b.re);
}
[[maybe_unused]] static inline double tvb_fmin_c(const TvbComplex64 &a, double b) {
  return std::fmin(a.re, b);
}
[[maybe_unused]] static inline double tvb_fmin_c(double a, const TvbComplex64 &b) {
  return std::fmin(a, b.re);
}
[[maybe_unused]] static inline double tvb_fmin_c(double a, double b) { return std::fmin(a, b); }

[[maybe_unused]] static inline double tvb_fmax_c(const TvbComplex64 &a,
                                                 const TvbComplex64 &b) {
  return std::fmax(a.re, b.re);
}
[[maybe_unused]] static inline double tvb_fmax_c(const TvbComplex64 &a, double b) {
  return std::fmax(a.re, b);
}
[[maybe_unused]] static inline double tvb_fmax_c(double a, const TvbComplex64 &b) {
  return std::fmax(a, b.re);
}
[[maybe_unused]] static inline double tvb_fmax_c(double a, double b) { return std::fmax(a, b); }

[[maybe_unused]] static inline TvbComplex64 tvb_log1p_c(const TvbComplex64 &v) {
  const double re = (std::fabs(v.re) < 0.5 && std::fabs(v.im) < 0.5)
                        ? 0.5 * std::log1p(2.0 * v.re + v.re * v.re + v.im * v.im)
                        : std::log(std::hypot(1.0 + v.re, v.im));
  const double im = std::atan2(v.im, 1.0 + v.re);
  return {re, im};
}
[[maybe_unused]] static inline TvbComplex64 tvb_log1p_c(double v) {
  if (v >= -1.0) return {std::log1p(v), 0.0};
  return {std::log(-1.0 - v), kPiD};
}

[[maybe_unused]] static inline TvbComplex64 tvb_expm1_c(const TvbComplex64 &v) {
  const double s = std::sin(0.5 * v.im);
  const double re = std::expm1(v.re) * std::cos(v.im) - 2.0 * s * s;
  const double im = std::exp(v.re) * std::sin(v.im);
  return {re, im};
}
[[maybe_unused]] static inline double tvb_expm1_c(double v) { return std::expm1(v); }

[[maybe_unused]] static inline double tvb_cbrt_c(const TvbComplex64 &v) {
  return std::cbrt(v.re);
}
[[maybe_unused]] static inline double tvb_cbrt_c(double v) { return std::cbrt(v); }

[[maybe_unused]] static inline double tvb_hypot_c(const TvbComplex64 &a,
                                                  const TvbComplex64 &b) {
  return std::hypot(a.re, b.re);
}
[[maybe_unused]] static inline double tvb_hypot_c(const TvbComplex64 &a, double b) {
  return std::hypot(a.re, b);
}
[[maybe_unused]] static inline double tvb_hypot_c(double a, const TvbComplex64 &b) {
  return std::hypot(a, b.re);
}
[[maybe_unused]] static inline double tvb_hypot_c(double a, double b) { return std::hypot(a, b); }

[[maybe_unused]] static inline double tvb_atan2_c(const TvbComplex64 &y,
                                                  const TvbComplex64 &x) {
  return std::atan2(y.re, x.re);
}
[[maybe_unused]] static inline double tvb_atan2_c(const TvbComplex64 &y, double x) {
  return std::atan2(y.re, x);
}
[[maybe_unused]] static inline double tvb_atan2_c(double y, const TvbComplex64 &x) {
  return std::atan2(y, x.re);
}
[[maybe_unused]] static inline double tvb_atan2_c(double y, double x) { return std::atan2(y, x); }

[[maybe_unused]] static inline double tvb_erf_c(const TvbComplex64 &v) {
  return std::erf(v.re);
}
[[maybe_unused]] static inline double tvb_erf_c(double v) { return std::erf(v); }

[[maybe_unused]] static inline double tvb_erfc_c(const TvbComplex64 &v) {
  return std::erfc(v.re);
}
[[maybe_unused]] static inline double tvb_erfc_c(double v) { return std::erfc(v); }

template <typename T>
[[maybe_unused]] static inline T tvb_sq(T x) { return x * x; }

template <typename T>
[[maybe_unused]] static inline T tvb_cb(T x) { return x * x * x; }

template <typename T>
[[maybe_unused]] static inline T tvb_p4(T x) { T x2 = x * x; return x2 * x2; }

template <typename T>
[[maybe_unused]] static inline T tvb_p5(T x) { T x2 = x * x; return x2 * x2 * x; }

template <typename T>
[[maybe_unused]] static inline T tvb_p6(T x) { T x2 = x * x; return x2 * x2 * x2; }

template <typename T>
[[maybe_unused]] static inline T tvb_p7(T x) { T x2 = x * x; T x4 = x2 * x2; return x4 * x2 * x; }

template <typename T>
[[maybe_unused]] static inline T tvb_p8(T x) { T x2 = x * x; T x4 = x2 * x2; return x4 * x4; }

template <typename T>
[[maybe_unused]] static inline T tvb_inv(T x) { return T(1.0) / x; }

template <typename T>
[[maybe_unused]] static inline T tvb_inv_sq(T x) { return T(1.0) / (x * x); }

[[maybe_unused]] static inline float tvb_powf(float b, float e) {
  return powf(b, e);
}
[[maybe_unused]] static inline double tvb_pow(double b, double e) {
  return std::pow(b, e);
}
[[maybe_unused]] static inline TvbComplex64 tvb_pow(TvbComplex64 b, double e) {
  return tvb_cpow(b, e);
}
[[maybe_unused]] static inline TvbComplex64 tvb_pow(double b, const TvbComplex64 &e) {
  return tvb_cpow(b, e);
}
[[maybe_unused]] static inline TvbComplex64 tvb_pow(TvbComplex64 b,
                                                    const TvbComplex64 &e) {
  return tvb_cpow(b, e);
}

[[maybe_unused]] static inline float tvb_logistic_neg_f(float u) {
  if (tvb_is_nan_f(u)) return u;
  const float e = std::exp(-std::fabs(u));
  const float denom = 1.0f + e;
  return (u <= 0.0f) ? (1.0f / denom) : (e / denom);
}
[[maybe_unused]] static inline double tvb_logistic_neg(double u) {
  if (tvb_is_nan_d(u)) return u;
  const double e = std::exp(-std::fabs(u));
  const double denom = 1.0 + e;
  return (u <= 0.0) ? (1.0 / denom) : (e / denom);
}
[[maybe_unused]] static inline float tvb_div_one_plus_exp_f(float num, float u) {
  if (tvb_is_nan_f(num) || tvb_is_nan_f(u)) return num + u;
  const float e = std::exp(-std::fabs(u));
  const float denom = 1.0f + e;
  return (u <= 0.0f) ? (num / denom) : ((num * e) / denom);
}
[[maybe_unused]] static inline double tvb_div_one_plus_exp(double num, double u) {
  if (tvb_is_nan_d(num) || tvb_is_nan_d(u)) return num + u;
  const double e = std::exp(-std::fabs(u));
  const double denom = 1.0 + e;
  return (u <= 0.0) ? (num / denom) : ((num * e) / denom);
}
[[maybe_unused]] static inline float tvb_log_ratio_f(float a, float b) {
  if (!(a > 0.0f && b > 0.0f) || !std::isfinite(a) || !std::isfinite(b)) {
    return std::log(a) - std::log(b);
  }
  const float d = a - b;
  if (std::fabs(d) <= 0.5f * b) return std::log1p(d / b);
  const float q = a / b;
  return (std::isfinite(q) && q > 0.0f) ? std::log(q) : (std::log(a) - std::log(b));
}
[[maybe_unused]] static inline double tvb_log_ratio(double a, double b) {
  if (!(a > 0.0 && b > 0.0) || !std::isfinite(a) || !std::isfinite(b)) {
    return std::log(a) - std::log(b);
  }
  const double d = a - b;
  if (std::fabs(d) <= 0.5 * b) return std::log1p(d / b);
  const double q = a / b;
  return (std::isfinite(q) && q > 0.0) ? std::log(q) : (std::log(a) - std::log(b));
}
[[maybe_unused]] static inline float tvb_pos_log_ratio_f(float a, float b) {
  if (!std::isfinite(a) || !std::isfinite(b)) {
    return std::log(a) - std::log(b);
  }
  const float ap = (a > 1.0e-6f) ? a : 1.0e-6f;
  const float bp = (b > 1.0e-6f) ? b : 1.0e-6f;
  const float d = ap - bp;
  if (std::fabs(d) <= 0.5f * bp) return std::log1p(d / bp);
  const float q = ap / bp;
  return (std::isfinite(q) && q > 0.0f) ? std::log(q) : (std::log(ap) - std::log(bp));
}
[[maybe_unused]] static inline double tvb_pos_log_ratio(double a, double b) {
  if (!std::isfinite(a) || !std::isfinite(b)) {
    return std::log(a) - std::log(b);
  }
  const double ap = (a > 1.0e-6) ? a : 1.0e-6;
  const double bp = (b > 1.0e-6) ? b : 1.0e-6;
  const double d = ap - bp;
  if (std::fabs(d) <= 0.5 * bp) return std::log1p(d / bp);
  const double q = ap / bp;
  return (std::isfinite(q) && q > 0.0) ? std::log(q) : (std::log(ap) - std::log(bp));
}

[[maybe_unused]] static inline float tvb_py_mod(float a, float b) {
  float r = fmodf(a, b);
  if (r != 0.0f && ((r < 0.0f) != (b < 0.0f))) r += b;
  return r;
}
[[maybe_unused]] static inline double tvb_py_mod(double a, double b) {
  double r = fmod(a, b);
  if (r != 0.0 && ((r < 0.0) != (b < 0.0))) r += b;
  return r;
}
[[maybe_unused]] static inline float tvb_py_floordiv(float a, float b) {
  return std::floor(a / b);
}
[[maybe_unused]] static inline double tvb_py_floordiv(double a, double b) {
  return std::floor(a / b);
}

}  // namespace tvb::gen
"""

_PRELUDE = r"""
#if defined(_MSC_VER)
#pragma fp_contract(off)
#else
#pragma STDC FP_CONTRACT OFF
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* When compiled into the built-in extension (TVB_HAVE_BUILTIN_GEN), keep
 * generated dispatch symbols hidden so they do not pollute the dynamic symbol
 * table. Runtime-loaded custom model shared libraries export their extern "C"
 * ABI entry points with default / dllexport visibility. */
#if defined(TVB_HAVE_BUILTIN_GEN)
#define TVB_GEN_EXPORT
#elif defined(_MSC_VER)
#define TVB_GEN_EXPORT __declspec(dllexport)
#elif defined(__CYGWIN__)
#define TVB_GEN_EXPORT
#else
#define TVB_GEN_EXPORT __attribute__((visibility("default")))
#endif
""" + _GEN_NAMESPACE_HELPERS

_KERNELS_HEADER_PRELUDE = r"""#pragma once
// Generated by tvb.simulator.backend.cpp.dfungen -- do not edit.
// Layer 3 header-only template <int W> SIMD dfun kernels in namespace tvb::gen.
// Safe to #include into multiple ISA TUs (SSE4.2 / AVX2 / NEON / core) under
// -fno-lto with zero ODR conflicts (all helpers and kernels are static inline).

#if defined(_MSC_VER)
#pragma fp_contract(off)
#else
#pragma STDC FP_CONTRACT OFF
#endif

#ifndef TVB_ISA_ISOLATED_TU
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#endif
""" + _GEN_NAMESPACE_HELPERS

_GENERATED_BANNER = ("// Generated by tvb.simulator.backend.cpp.dfungen "
                     "-- do not edit.")


def _fmt_scalar(value, precision: str) -> str:
    """Format a Python numeric constant as a C++ float or double literal."""
    v = float(value)
    if math.isnan(v):
        return "NAN"
    if math.isinf(v):
        return "-INFINITY" if v < 0 else "INFINITY"
    lit = repr(v)
    if precision == "float":
        return f"{lit}f"
    return lit


def _const_int_exponent(node):
    """Return integer exponent if *node* is a compile-time integer constant."""
    if (isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)):
        v = float(node.value)
        if math.isfinite(v) and v.is_integer():
            return int(v)
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _const_int_exponent(node.operand)
        return (-inner) if inner is not None else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _const_int_exponent(node.operand)
    if isinstance(node, ast.Call) and len(node.args) == 1:
        fname = (node.func.id if isinstance(node.func, ast.Name)
                 else (node.func.attr if isinstance(node.func, ast.Attribute)
                       else None))
        if fname in ("float32", "float64", "float"):
            return _const_int_exponent(node.args[0])
    return None


def _is_const_one(node) -> bool:
    """Return True if *node* is the scalar constant 1 / 1.0 / float32(1.0)."""
    return _const_int_exponent(node) == 1


def _extract_exp_arg(node):
    """If *node* is ``exp(u)`` / ``math.exp(u)`` / ``np.exp(u)``, return ``u``."""
    if isinstance(node, ast.Call) and len(node.args) == 1 and not getattr(node, "keywords", None):
        if isinstance(node.func, ast.Name) and node.func.id == "exp":
            return node.args[0]
        if isinstance(node.func, ast.Attribute) and node.func.attr == "exp":
            base = node.func.value
            if isinstance(base, ast.Name) and base.id in ("math", "np", "numpy", "nb", "numba"):
                return node.args[0]
    return None


def _extract_log_arg(node):
    """If *node* is ``log(x)`` / ``math.log(x)`` / ``np.log(x)``, return ``x``."""
    if isinstance(node, ast.Call) and len(node.args) == 1 and not getattr(node, "keywords", None):
        if isinstance(node.func, ast.Name) and node.func.id == "log":
            return node.args[0]
        if isinstance(node.func, ast.Attribute) and node.func.attr == "log":
            base = node.func.value
            if isinstance(base, ast.Name) and base.id in ("math", "np", "numpy", "nb", "numba"):
                return node.args[0]
    return None


def _extract_one_plus_exp(node):
    """If *node* is ``1.0 + exp(u)`` or ``exp(u) + 1.0``, return ``u``."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        if _is_const_one(node.left):
            return _extract_exp_arg(node.right)
        if _is_const_one(node.right):
            return _extract_exp_arg(node.left)
    return None


_CONST_REAL_FNS = {
    "log": math.log,
    "log10": math.log10,
    "log1p": math.log1p,
    "exp": math.exp,
    "expm1": math.expm1,
    "sqrt": math.sqrt,
    "float": float,
    "float32": float,
    "float64": float,
}


_F32_MAX = float(np.finfo(np.float32).max)


def _try_eval_const_real(node, const_map: dict, max_abs=None):
    """Evaluate a pure-real constant AST subtree to a finite float, or None."""
    val = _eval_const_real_raw(node, const_map)
    if val is None:
        return None
    if max_abs is not None and abs(val) > max_abs:
        return None
    return val


def _eval_const_real_raw(node, const_map: dict):
    """Evaluate a pure-real constant AST subtree to a finite float, or None."""
    if not const_map:
        return None
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            fv = float(v)
            return fv if math.isfinite(fv) else None
        return None
    if isinstance(node, ast.Name):
        v = const_map.get(node.id)
        if v is not None:
            fv = float(v)
            return fv if math.isfinite(fv) else None
        return None
    if isinstance(node, ast.Attribute):
        if (node.attr == "pi" and isinstance(node.value, ast.Name)
                and node.value.id in ("math", "np", "numpy")):
            return math.pi
        return None
    if isinstance(node, ast.UnaryOp):
        inner = _eval_const_real_raw(node.operand, const_map)
        if inner is None:
            return None
        if isinstance(node.op, ast.USub):
            return -inner
        if isinstance(node.op, ast.UAdd):
            return inner
        return None
    if isinstance(node, ast.BinOp):
        l = _eval_const_real_raw(node.left, const_map)
        r = _eval_const_real_raw(node.right, const_map)
        if l is None or r is None:
            return None
        try:
            if isinstance(node.op, ast.Add):
                v = l + r
            elif isinstance(node.op, ast.Sub):
                v = l - r
            elif isinstance(node.op, ast.Mult):
                v = l * r
            elif isinstance(node.op, ast.Div):
                v = l / r
            elif isinstance(node.op, ast.Pow):
                if l < 0.0 and not float(r).is_integer():
                    return None
                v = l ** r
            else:
                return None
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            return None
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            fv = float(v)
            return fv if math.isfinite(fv) else None
        return None
    if isinstance(node, ast.Call) and len(node.args) == 1 and not getattr(node, "keywords", None):
        fname = None
        if isinstance(node.func, ast.Name):
            fname = node.func.id
        elif isinstance(node.func, ast.Attribute):
            cur = node.func.value
            parts = []
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if (isinstance(cur, ast.Name) and cur.id in _ALLOWED_CALL_RECEIVERS
                    and all(p in _ALLOWED_CALL_RECEIVERS for p in parts)):
                fname = node.func.attr
        fn = _CONST_REAL_FNS.get(fname)
        if fn is None:
            return None
        arg = _eval_const_real_raw(node.args[0], const_map)
        if arg is None:
            return None
        try:
            v = fn(arg)
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            return None
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            fv = float(v)
            return fv if math.isfinite(fv) else None
        return None
    return None


def _expr_uses_complex(expr: str) -> bool:
    """Fast AST pre-scan: True if *expr* contains complex literals or ops."""
    expr = str(expr).replace("_{m}", "_m").strip()
    if not expr:
        return False
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, complex):
            return True
        if isinstance(node, ast.Attribute) and node.attr in ("real", "imag"):
            return True
        if isinstance(node, ast.Call):
            fname = (node.func.id if isinstance(node.func, ast.Name)
                     else (node.func.attr if isinstance(node.func, ast.Attribute)
                           else None))
            if fname in ("complex", "real", "imag"):
                return True
    return False


_POW_STRENGTH_FN = {
    2: "tvb_sq",
    3: "tvb_cb",
    4: "tvb_p4",
    5: "tvb_p5",
    6: "tvb_p6",
    7: "tvb_p7",
    8: "tvb_p8",
    -1: "tvb_inv",
    -2: "tvb_inv_sq",
}


def _extract_u_neg_exp_du(left_node, right_node):
    """If *left / right* has the Wong-Wang/Deco form ``u / (1.0 - exp(-d * u))``,
    return ``(u_node, d_node)`` so AD emits the removable-singularity guard."""
    if not (isinstance(right_node, ast.BinOp) and isinstance(right_node.op, ast.Sub)):
        return None
    if not _is_const_one(right_node.left):
        return None
    exp_arg = _extract_exp_arg(right_node.right)
    if exp_arg is None:
        return None
    target_dump = ast.dump(left_node)

    def _negate(n):
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return n.operand
        return None

    # Pattern A: -(d * u) or -(u * d)
    inner = _negate(exp_arg)
    if inner is not None and isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Mult):
        if ast.dump(inner.right) == target_dump:
            return left_node, inner.left
        if ast.dump(inner.left) == target_dump:
            return left_node, inner.right

    # Pattern B: (-d) * u or u * (-d)
    if isinstance(exp_arg, ast.BinOp) and isinstance(exp_arg.op, ast.Mult):
        neg_l = _negate(exp_arg.left)
        if neg_l is not None and ast.dump(exp_arg.right) == target_dump:
            return left_node, neg_l
        neg_r = _negate(exp_arg.right)
        if neg_r is not None and ast.dump(exp_arg.left) == target_dump:
            return left_node, neg_r
    return None


class Expr2Cpp(ast.NodeVisitor):
    def __init__(self, names, ctx, helpers=(), allow_mode=False,
                 precision="double", helper_map=None, name_subst=None,
                 ad_mode=False, ad_scalar_ty="Inner",
                 const_map=None, pos_log_ratio=False):
        self.names = names          # known identifiers
        self.ctx = ctx              # 'complex', 'uses_py_mod', etc.
        self.helpers = set(helpers)
        self.helper_map = dict(helper_map) if helper_map else {}
        self.allow_mode = allow_mode
        self.precision = precision  # "float", "double", or "complex"
        self.name_subst = dict(name_subst) if name_subst else {}
        self.ad_mode = bool(ad_mode)
        self.ad_scalar_ty = str(ad_scalar_ty)
        self.const_map = dict(const_map) if const_map else None
        self.pos_log_ratio = bool(pos_log_ratio)
        if self.ad_mode:
            self.fn_map = (
                _FN_MAP_AD_COMPLEX if precision == "complex" else _FN_MAP_AD_REAL
            )
        elif precision == "float":
            self.fn_map = _FN_MAP_FLOAT
        elif precision == "complex":
            self.fn_map = _FN_MAP_COMPLEX
        else:
            self.fn_map = _FN_MAP_DOUBLE
        self.out = []

    def __call__(self, node):
        self.out.append(self.visit(node))
        return self.out[-1]

    def generic_visit(self, node):
        raise ValueError(f"unsupported AST node {type(node).__name__}")

    def _is_complex(self) -> bool:
        return self.precision == "complex" or bool(self.ctx.get("complex"))

    def visit_Name(self, node):
        n = node.id
        if n in self.name_subst:
            return self.name_subst[n]
        if n in self.names:
            return n
        if self.allow_mode and n.endswith("_m"):
            base = n[:-2]
            if base in self.name_subst:
                return self.name_subst[base]
            if base in self.names:
                return base
        raise ValueError(f"unknown identifier {n!r}")

    def visit_Constant(self, node):
        v = node.value
        if isinstance(v, complex):
            self.ctx["complex"] = True
            if self.ad_mode:
                return (
                    f"tvb::ad::TvbComplex<{self.ad_scalar_ty}>("
                    f"{self.ad_scalar_ty}({float(v.real)!r}), "
                    f"{self.ad_scalar_ty}({float(v.imag)!r}))"
                )
            return f"TvbComplex64({float(v.real)!r}, {float(v.imag)!r})"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            if self.ad_mode:
                lit = _fmt_scalar(v, "double")
                return f"{self.ad_scalar_ty}({lit})"
            return _fmt_scalar(v, self.precision)
        raise ValueError(f"unsupported constant {v!r}")

    def _const_fold(self, node):
        if not self.const_map or self.ad_mode or self._is_complex():
            return None
        max_abs = _F32_MAX if self.precision == "float" else None
        return _try_eval_const_real(node, self.const_map, max_abs=max_abs)

    def visit_BinOp(self, node):
        cval = self._const_fold(node)
        if cval is not None:
            return _fmt_scalar(cval, self.precision)
        op = type(node.op)
        if op is ast.Pow:
            l = self.visit(node.left)
            exp_int = _const_int_exponent(node.right)
            if exp_int is not None:
                if exp_int == 0:
                    if self.ad_mode:
                        return f"{self.ad_scalar_ty}(1.0)"
                    return _fmt_scalar(1.0, self.precision)
                if exp_int == 1:
                    return f"({l})"
                fn = _POW_STRENGTH_FN.get(exp_int)
                if fn is not None:
                    pfx = "tvb::ad::" if self.ad_mode else ""
                    return f"{pfx}{fn}({l})"
            r = self.visit(node.right)
            self.ctx["complex_maybe"] = True
            if self.ad_mode:
                return f"tvb::ad::tvb_ad_pow({l}, {r})"
            if self.precision == "float":
                return f"tvb_powf({l}, {r})"
            return f"tvb_pow({l}, {r})"

        if self.ad_mode and op is ast.Div and not self._is_complex():
            matched = _extract_u_neg_exp_du(node.left, node.right)
            if matched is not None:
                u_node, d_node = matched
                return (
                    f"tvb::ad::tvb_ad_u_over_neg_expm1("
                    f"{self.visit(u_node)}, {self.visit(d_node)})"
                )

        if op is ast.Div and not self.ad_mode and not self._is_complex():
            exp_arg = _extract_one_plus_exp(node.right)
            if exp_arg is not None:
                u = self.visit(exp_arg)
                if _is_const_one(node.left):
                    fn = "tvb_logistic_neg_f" if self.precision == "float" else "tvb_logistic_neg"
                    return f"{fn}({u})"
                num = self.visit(node.left)
                fn = "tvb_div_one_plus_exp_f" if self.precision == "float" else "tvb_div_one_plus_exp"
                return f"{fn}({num}, {u})"

        if op is ast.Sub and not self._is_complex():
            # Numerically stable 1.0 - exp(u) -> -expm1f(u) / -expm1(u)
            # avoids catastrophic cancellation in RWW / DecoBalancedExcInh
            # near a * x == b.
            if _is_const_one(node.left):
                exp_arg = _extract_exp_arg(node.right)
                if exp_arg is not None:
                    u = self.visit(exp_arg)
                    if self.ad_mode:
                        return f"(-tvb::ad::tvb_ad_expm1({u}))"
                    if self.precision == "float":
                        return f"(-expm1f({u}))"
                    return f"(-expm1({u}))"
            log_a = _extract_log_arg(node.left)
            log_b = _extract_log_arg(node.right)
            if log_a is not None and log_b is not None:
                a_code = self.visit(log_a)
                b_code = self.visit(log_b)
                if self.ad_mode:
                    fn = (
                        "tvb::ad::tvb_ad_pos_log_ratio"
                        if self.pos_log_ratio
                        else "tvb::ad::tvb_ad_log_ratio"
                    )
                elif self.precision == "float":
                    fn = "tvb_pos_log_ratio_f" if self.pos_log_ratio else "tvb_log_ratio_f"
                else:
                    fn = "tvb_pos_log_ratio" if self.pos_log_ratio else "tvb_log_ratio"
                return f"{fn}({a_code}, {b_code})"

        if op in (ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift):
            raise ValueError(
                f"Bitwise operator {op.__name__} is unsupported in dfun "
                "expressions; use logical 'and'/'or' or where(cond, a, b) "
                "instead"
            )
        l, r = self.visit(node.left), self.visit(node.right)
        sym = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}.get(op)
        if op is ast.Mod:
            if self._is_complex():
                raise ValueError(
                    "modulo is not supported for complex-valued models "
                    "(Python's complex type has no % operator)")
            # Python's % is floor-division remainder (sign of the divisor);
            # C's fmod truncates toward zero.
            self.ctx["uses_py_mod"] = True
            pfx = "tvb::ad::tvb_ad_py_mod" if self.ad_mode else "tvb_py_mod"
            return f"{pfx}({l}, {r})"
        if op is ast.FloorDiv:
            if self._is_complex():
                raise ValueError(
                    "floor division '//' is not supported for complex-valued models")
            pfx = (
                "tvb::ad::tvb_ad_py_floordiv"
                if self.ad_mode
                else "tvb_py_floordiv"
            )
            return f"{pfx}({l}, {r})"
        if sym is None:
            raise ValueError(f"unsupported binop {op}")
        return f"({l} {sym} {r})"

    def visit_UnaryOp(self, node):
        cval = self._const_fold(node)
        if cval is not None:
            return _fmt_scalar(cval, self.precision)
        v = self.visit(node.operand)
        if isinstance(node.op, ast.USub):
            return f"(-{v})"
        if isinstance(node.op, ast.UAdd):
            return f"(+{v})"
        if isinstance(node.op, ast.Not):
            fn = "tvb::ad::tvb_ad_bool" if self.ad_mode else "tvb_bool"
            return f"(!{fn}({v}))"
        raise ValueError("unsupported unaryop")

    def visit_Compare(self, node):
        l = self.visit(node.left)
        out = None
        use_real = self._is_complex()
        for op, comp in zip(node.ops, node.comparators):
            r = self.visit(comp)
            sym = {ast.Lt: "<", ast.Gt: ">", ast.LtE: "<=", ast.GtE: ">=",
                   ast.Eq: "==", ast.NotEq: "!=", ast.In: "==",
                   ast.NotIn: "!="}.get(type(op))
            if sym is None:
                raise ValueError(f"unsupported cmp {op}")
            if use_real:
                fn = "tvb::ad::tvb_ad_real" if self.ad_mode else "tvb_real"
                expr = f"({fn}({l}) {sym} {fn}({r}))"
            else:
                expr = f"({l} {sym} {r})"
            out = expr if out is None else f"(({out}) && ({expr}))"
            l = r
        return out

    def visit_BoolOp(self, node):
        sym = "&&" if isinstance(node.op, ast.And) else "||"
        fn = "tvb::ad::tvb_ad_bool" if self.ad_mode else "tvb_bool"
        parts = [f"{fn}({self.visit(v)})" for v in node.values]
        return "(" + f" {sym} ".join(parts) + ")"

    def visit_Call(self, node):
        cval = self._const_fold(node)
        if cval is not None:
            return _fmt_scalar(cval, self.precision)
        if node.keywords:
            raise ValueError("keyword arguments are not supported in dfun expressions")
        if any(isinstance(a, ast.Starred) for a in node.args):
            raise ValueError("starred arguments are not supported in dfun expressions")
        fname = None
        if isinstance(node.func, ast.Name):
            fname = node.func.id
        elif isinstance(node.func, ast.Attribute):
            # Validate dotted call receiver is a known math/array module (e.g. np.exp, math.sin, scipy.special.erf)
            cur = node.func.value
            parts = []
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if not isinstance(cur, ast.Name) or cur.id not in _ALLOWED_CALL_RECEIVERS or any(
                p not in _ALLOWED_CALL_RECEIVERS for p in parts
            ):
                raise ValueError(
                    f"unsupported method call receiver for {node.func.attr!r}"
                )
            fname = node.func.attr
        else:
            raise ValueError("unsupported callable expression in dfun")

        if fname in ("float32", "float64", "float"):
            if len(node.args) != 1:
                raise ValueError(f"{fname}() requires 1 argument, got {len(node.args)}")
            inner = self.visit(node.args[0])
            if self.ad_mode:
                if self._is_complex():
                    return f"tvb::ad::tvb_ad_real({inner})"
                return f"tvb::ad::tvb_cast_scalar<{self.ad_scalar_ty}>({inner})"
            if self.precision == "float":
                return f"(float)({inner})"
            if self._is_complex():
                return f"(double)tvb_real({inner})"
            return f"(double)({inner})"
        if fname == "complex":
            self.ctx["complex"] = True
            if self.ad_mode:
                if len(node.args) == 1:
                    return f"tvb::ad::tvb_cplx<{self.ad_scalar_ty}>({self.visit(node.args[0])})"
                if len(node.args) == 2:
                    a, b = self.visit(node.args[0]), self.visit(node.args[1])
                    return (
                        f"tvb::ad::TvbComplex<{self.ad_scalar_ty}>("
                        f"tvb::ad::tvb_ad_real({a}), tvb::ad::tvb_ad_real({b}))"
                    )
                raise ValueError(f"complex() requires 1 or 2 arguments, got {len(node.args)}")
            if len(node.args) == 1:
                return f"cplx({self.visit(node.args[0])})"
            if len(node.args) == 2:
                a, b = self.visit(node.args[0]), self.visit(node.args[1])
                return f"TvbComplex64(tvb_real({a}), tvb_real({b}))"
            raise ValueError(f"complex() requires 1 or 2 arguments, got {len(node.args)}")
        if fname in self.helpers:
            args = ", ".join(self.visit(a) for a in node.args)
            emitted = self.helper_map.get(fname, fname)
            return f"{emitted}({args})"
        if fname in self.fn_map:
            expected_arity = 2 if fname in _BINARY_MATH_FNS else 1
            if len(node.args) != expected_arity:
                raise ValueError(
                    f"{fname}() requires {expected_arity} argument(s), got {len(node.args)}"
                )
            args = ", ".join(self.visit(a) for a in node.args)
            pfx = "tvb::ad::" if self.ad_mode else ""
            return f"{pfx}{self.fn_map[fname]}({args})"
        if fname == "where":
            if len(node.args) != 3:
                raise ValueError(f"where() requires 3 arguments, got {len(node.args)}")
            c, a, b = (self.visit(x) for x in node.args)
            if self.ad_mode:
                if self._is_complex():
                    return (
                        f"tvb::ad::tvb_ad_sel_c(tvb::ad::tvb_ad_bool({c}), "
                        f"tvb::ad::tvb_cplx<{self.ad_scalar_ty}>({a}), "
                        f"tvb::ad::tvb_cplx<{self.ad_scalar_ty}>({b}))"
                    )
                return f"(tvb::ad::tvb_ad_bool({c}) ? ({a}) : ({b}))"
            if self._is_complex():
                return f"tvb_sel_c(tvb_bool({c}), cplx({a}), cplx({b}))"
            return f"(tvb_bool({c}) ? ({a}) : ({b}))"
        raise ValueError(f"unsupported function {fname!r}")

    def visit_Attribute(self, node):
        # math.pi / np.pi etc.
        base = node.value
        if isinstance(base, ast.Name) and base.id in ("math", "np", "numpy"):
            if node.attr == "pi":
                if self.ad_mode:
                    return f"static_cast<{self.ad_scalar_ty}>(tvb::ad::kPiD)"
                return "kPiF" if self.precision == "float" else "kPiD"
            raise ValueError(f"unsupported {base.id}.{node.attr}")
        v = self.visit(node.value)
        if node.attr == "real":
            self.ctx["complex"] = True
            fn = "tvb::ad::tvb_ad_real" if self.ad_mode else "tvb_real"
            return f"{fn}({v})"
        if node.attr == "imag":
            self.ctx["complex"] = True
            fn = "tvb::ad::tvb_ad_imag" if self.ad_mode else "tvb_imag"
            return f"{fn}({v})"
        raise ValueError(f"unsupported attribute {node.attr!r}")

    def visit_IfExp(self, node):
        t = self.visit(node.test)
        b = self.visit(node.body)
        o = self.visit(node.orelse)
        if self.ad_mode:
            if self._is_complex():
                return (
                    f"tvb::ad::tvb_ad_sel_c(tvb::ad::tvb_ad_bool({t}), "
                    f"tvb::ad::tvb_cplx<{self.ad_scalar_ty}>({b}), "
                    f"tvb::ad::tvb_cplx<{self.ad_scalar_ty}>({o}))"
                )
            return f"(tvb::ad::tvb_ad_bool({t}) ? ({b}) : ({o}))"
        if self._is_complex():
            return f"tvb_sel_c(tvb_bool({t}), cplx({b}), cplx({o}))"
        return f"(tvb_bool({t}) ? ({b}) : ({o}))"

    def visit_Subscript(self, node):
        # Only constant integer index 0 (e.g. param[0]) is supported on scalars.
        slc = node.slice
        if hasattr(ast, "Index") and isinstance(slc, ast.Index):  # Python 3.8
            slc = slc.value
        if (isinstance(slc, ast.Constant)
                and isinstance(slc.value, int)
                and not isinstance(slc.value, bool)
                and slc.value == 0):
            return self.visit(node.value)
        raise ValueError(
            f"Unsupported non-zero subscript {ast.dump(node.slice)} in dfun "
            "expression; only constant integer index 0 is supported"
        )

    def visit_List(self, node):
        raise ValueError("lists unsupported in dfun expressions")


def tvb_pow(l, r):
    return f"tvb_pow({l}, {r})"


def translate(expr, names, ctx, helpers=(), allow_mode=False,
              precision="double", helper_map=None, name_subst=None,
              ad_mode=False, ad_scalar_ty="Inner",
              const_map=None, pos_log_ratio=False):
    expr = expr.replace("_{m}", "_m")  # reduced-set subscripts
    tree = ast.parse(expr.strip(), mode="eval")
    return Expr2Cpp(
        names, ctx, helpers, allow_mode=allow_mode, precision=precision,
        helper_map=helper_map, name_subst=name_subst,
        ad_mode=ad_mode, ad_scalar_ty=ad_scalar_ty,
        const_map=const_map, pos_log_ratio=pos_log_ratio,
    )(tree.body)


# ---------------------------------------------------------------------------
# derived data packing & dfun fingerprinting
# ---------------------------------------------------------------------------

def _plain_value(value):
    """Recursively convert a value into JSON-native, deterministic form.

    Numpy scalars/arrays are the only exotic types the fingerprinted
    attributes carry; everything else is str/number/bool/None, lists, tuples
    or dicts.  Conversion is deterministic for the same content:
    ``ndarray.tolist()`` yields native floats (float32 widened to float64 in
    a fixed way), tuples become lists (JSON has no tuples), and dict keys are
    sorted at serialization time.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, tuple):
        return [_plain_value(v) for v in value]
    if isinstance(value, list):
        return [_plain_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain_value(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, int, float)):
        return value
    raise TypeError(f"cannot canonicalize {type(value).__name__} value {value!r}")


def _model_parm_list(model) -> list:
    """Canonical ordered parameter list for ``model``.

    TVB's ``Model.global_parameter_names`` and
    ``Model.spatial_parameter_names`` partition ``model.parameter_names`` by
    runtime array size (``size == 1`` vs ``size != 1``).  Using
    ``model.parameter_names`` when it matches that union keeps both the
    emitted ``parr`` slot order and ``model_dfun_signature`` invariant when a
    parameter changes between scalar and per-node spatial array.

    Also handles models whose ``parameter_names`` include plain Python
    ``bool``/``int`` scalar traits (which lack ``.size``).
    """
    raw_names = getattr(model, "parameter_names", None)
    try:
        globals_ = list(model.global_parameter_names)
        spatial = list(model.spatial_parameter_names)
        combined = globals_ + spatial
    except AttributeError:
        combined = [str(p) for p in (raw_names or [])]
    if raw_names is not None:
        parm_names = [str(p) for p in raw_names]
        if len(parm_names) == len(combined) and set(parm_names) == set(combined):
            return parm_names
    return combined


def _derived_field_spec(model):
    """Return ``(derived_fields, derived_size)`` for ``model``.

    For ``dfun_mode == "combined"`` models (``ReducedSetFitzHughNagumo``,
    ``ReducedSetHindmarshRose``), ``derived_fields`` is a deterministically
    sorted list of ``(name, shape, offset, size)`` tuples covering every
    non-None attribute in ``derived_matrix_names``, and ``derived_size`` is
    the total float32 element count.  For all other models, returns ``([], 0)``.
    """
    if getattr(model, "dfun_mode", None) != "combined":
        return [], 0
    dm_names = sorted(str(n) for n in getattr(model, "derived_matrix_names", []))
    fields = []
    offset = 0
    for dn in dm_names:
        arr = getattr(model, dn, None)
        if arr is None:
            continue
        a = np.asarray(arr, dtype=np.float32)
        size = int(a.size)
        shape = tuple(int(s) for s in a.shape)
        fields.append((dn, shape, offset, size))
        offset += size
    return fields, offset


def pack_derived_data(model) -> np.ndarray:
    """Pack a configured model's runtime derived arrays into a contiguous 1D
    ``float32`` array matching the exact offsets in ``derived_fields``.

    Returns an empty ``float32`` array for models without runtime derived data.
    For multi-lane ``W > 1`` sweeps, callers lay out lane ``i`` at
    ``derived[offset * W + i]`` (shape ``(derived_size, W)`` in C order).
    """
    fields, total = _derived_field_spec(model)
    if total == 0:
        return np.empty((0,), dtype=np.float32)
    out = np.empty((total,), dtype=np.float32)
    for dn, _shape, offset, size in fields:
        arr = np.asarray(getattr(model, dn), dtype=np.float32).ravel()
        out[offset:offset + size] = arr
    return out


def _cls_or_inst_attr(obj, attr, default=None):
    """Read *attr* from a Model class (unwrapping neotraits ``.default``) or
    from a configured Model instance."""
    val = getattr(obj, attr, default)
    if isinstance(obj, type) and val is not None and hasattr(val, "default"):
        val = val.default
    return default if val is None else val


def _detect_precision(name: str, svars_dfuns: dict, intermediates, helpers) -> str:
    """Select kernel arithmetic precision: ``'complex'``, ``'double'``, or ``'float'``."""
    if name in _COMPLEX_DOUBLE_MODELS:
        return "complex"
    for _iname, iexpr in (intermediates or ()):
        if _expr_uses_complex(iexpr):
            return "complex"
    for expr in (svars_dfuns or {}).values():
        if _expr_uses_complex(expr):
            return "complex"
    for _hname, _hargs, hexpr in (helpers or ()):
        if _expr_uses_complex(hexpr):
            return "complex"
    if name in _INNER_DOUBLE_MODELS:
        return "double"
    return "float"


def _local_coupling_spec(name: str) -> dict:
    """Return the local-coupling specification dict for model class *name*."""
    return _LOCAL_COUPLING_SPEC.get(name, {})


def _model_precision(model) -> str:
    """Determine arithmetic precision mode for a Model class or instance."""
    name = model.__name__ if isinstance(model, type) else type(model).__name__
    svd = dict(_cls_or_inst_attr(model, "state_variable_dfuns", None) or {})
    inter = list(_cls_or_inst_attr(model, "dfun_intermediates", None) or [])
    helpers = list(_cls_or_inst_attr(model, "dfun_helpers", None) or [])
    return _detect_precision(name, svd, inter, helpers)


def kernel_def_fingerprint(model_cls) -> str:
    """SHA-256 fingerprint of a model class's C++ kernel definition/schema.

    Accepts either a ``Model`` subclass or a configured ``Model`` instance.
    Independent of runtime instance parameter values, spatial sizing, and
    runtime derived-matrix data: two instances of the same model class with
    different parameter values share the exact same ``kernel_def_fingerprint``
    (so they reuse the same compiled C++ kernel).
    """
    is_cls = isinstance(model_cls, type)
    name = model_cls.__name__ if is_cls else type(model_cls).__name__

    def _norm_expr(expr):
        return str(expr).replace("_{m}", "_m")

    def _const(val):
        arr = np.asarray(val)
        if arr.size != 1:
            raise TypeError(f"{name}: non-scalar dfun constant {val!r}")
        return float(arr.ravel()[0])

    dfun_mode = _cls_or_inst_attr(model_cls, "dfun_mode", None)
    is_combined = dfun_mode == "combined"

    if is_cls:
        raw_params = _cls_or_inst_attr(model_cls, "parameter_names", None)
        if raw_params is not None:
            parm_names = [str(p) for p in raw_params]
        else:
            tmp = model_cls()
            tmp.configure()
            parm_names = _model_parm_list(tmp)
    else:
        parm_names = _model_parm_list(model_cls)

    svars = list(_cls_or_inst_attr(model_cls, "state_variables", ()))
    cvars = list(_cls_or_inst_attr(model_cls, "coupling_terms", ()) or ())
    svd = dict(_cls_or_inst_attr(model_cls, "state_variable_dfuns", None) or {})
    if _is_builtin_hopfield(name, svars, parm_names, svd):
        cvars = ["Coupling_Term", "Coupling_Term_theta"]
        svd = dict(_HOPFIELD_DYNAMIC_DFUNS)
    inter = list(_cls_or_inst_attr(model_cls, "dfun_intermediates", None) or [])
    helpers = list(_cls_or_inst_attr(model_cls, "dfun_helpers", None) or [])
    constants = dict(_cls_or_inst_attr(model_cls, "dfun_constants", None) or {})

    dm_names = (sorted(str(n) for n in _cls_or_inst_attr(model_cls, "derived_matrix_names", ()))
                if is_combined else [])
    dm_ops = (list(_cls_or_inst_attr(model_cls, "derived_matrix_ops", ()))
              if is_combined else [])

    precision = _detect_precision(name, svd, inter, helpers)
    lc_spec = _local_coupling_spec(name)

    payload = {
        "state_variables": svars,
        "coupling_terms": cvars,
        "state_variable_dfuns": {str(k): _norm_expr(v) for k, v in svd.items()},
        "dfun_intermediates": [[_norm_expr(x) for x in item] for item in inter],
        "dfun_helpers": [[_norm_expr(x) for x in h] for h in helpers],
        "dfun_constants": {str(k): _const(v) for k, v in constants.items()},
        "parameter_names": parm_names,
        "dfun_mode": dfun_mode,
        "derived_matrix_names": dm_names,
        "derived_matrix_ops": dm_ops,
        "precision": precision,
        "n_lc_channels": int(lc_spec.get("n_channels", 0)),
    }
    canonical = json.dumps(_plain_value(payload), sort_keys=True,
                           separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def configured_instance_fingerprint(model) -> str:
    """SHA-256 fingerprint of a configured model instance's runtime state.

    Captures ``kernel_def_fingerprint(model)`` plus all runtime parameter
    values (global and spatial), mode/structural flags, ``cvar``/``stvar``
    indices, and runtime derived arrays (``pack_derived_data(model)``).
    """
    parm_names = _model_parm_list(model)
    parm_values = {}
    for p in parm_names:
        val = getattr(model, p, None)
        if val is not None:
            parm_values[p] = np.asarray(val, dtype=np.float64).tolist()

    mode_flag_names = (
        "shift_sigmoid", "modification", "dynamic", "N",
        "number_of_modes", "nu", "nv",
        "use_legacy_goc_e_e", "add_noise_mli_pc",
    )
    mode_flags = {}
    for attr in mode_flag_names:
        if hasattr(model, attr):
            val = getattr(model, attr)
            if val is not None:
                mode_flags[attr] = _plain_value(val)

    derived_fields, derived_size = _derived_field_spec(model)
    derived_arr = pack_derived_data(model).tolist()
    cvar = getattr(model, "cvar", None)
    stvar = getattr(model, "stvar", None)

    payload = {
        "kernel_def_fingerprint": kernel_def_fingerprint(model),
        "parameters": parm_values,
        "mode_flags": mode_flags,
        "n_modes": int(getattr(model, "number_of_modes", 1)),
        "cvar": [int(v) for v in np.asarray(cvar).ravel()] if cvar is not None else [],
        "stvar": [int(v) for v in np.asarray(stvar).ravel()] if stvar is not None else [],
        "derived_fields": derived_fields,
        "derived_size": derived_size,
        "derived_data": derived_arr,
    }
    canonical = json.dumps(_plain_value(payload), sort_keys=True,
                           separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def model_dfun_signature(model) -> str:
    """sha256 fingerprint of a model's dfun definition.

    Canonical JSON over everything ``emit_sources`` turns into a C++ kernel:
    state variables, coupling terms, state-variable dfuns, dfun
    intermediates, helpers and constants, the canonical parameter list
    (invariant to scalar vs per-node spatial sizing), ``dfun_mode`` and - for
    combined-mode models - the derived-matrix names, ops and data.  Computed
    identically at emission time (stored in ``meta`` and emitted into the
    table row) and at validation time (``backend._model_key``), so a user
    class that shadows a built-in class name with different equations is
    caught: same name, different fingerprint.

    Canonicalization mirrors the emitter's view of the model: expressions are
    normalized like ``translate`` normalizes them (``_{m}`` -> ``_m``),
    parameter names keep their canonical packed order (``_model_parm_list``),
    helper/intermediate tuples keep declaration order (their order is
    semantic), dict keys are sorted at serialization time, and numpy values
    are widened deterministically - derived-matrix data exactly as the kernel
    inlines it (float32 ravel).
    """
    name = type(model).__name__
    is_combined = getattr(model, "dfun_mode", None) == "combined"

    def _norm_expr(expr):
        return str(expr).replace("_{m}", "_m")

    def _const(val):
        arr = np.asarray(val)
        if arr.size != 1:
            raise TypeError(f"{name}: non-scalar dfun constant {val!r}")
        return float(arr.ravel()[0])

    dm_names = (list(getattr(model, "derived_matrix_names", []))
                if is_combined else [])
    dm_ops = (list(getattr(model, "derived_matrix_ops", []))
              if is_combined else [])
    dm_data = {}
    if is_combined:
        for dn in dm_names:
            arr = getattr(model, dn, None)
            if arr is not None:
                dm_data[dn] = (np.asarray(arr, dtype=np.float32).ravel()
                               .tolist())

    payload = {
        "state_variables": list(model.state_variables),
        "coupling_terms": (list(model.coupling_terms)
                            if getattr(model, "coupling_terms", None) else []),
        "state_variable_dfuns": {
            str(k): _norm_expr(v)
            for k, v in dict(getattr(model, "state_variable_dfuns", None)
                             or {}).items()},
        "dfun_intermediates": [[_norm_expr(x) for x in item] for item in
                                list(getattr(model, "dfun_intermediates", None)
                                     or [])],
        "dfun_helpers": [[_norm_expr(x) for x in h] for h in
                         list(getattr(model, "dfun_helpers", None) or [])],
        "dfun_constants": {str(k): _const(v) for k, v in
                           dict(getattr(model, "dfun_constants", None)
                                or {}).items()},
        "parameter_names": _model_parm_list(model),
        "dfun_mode": getattr(model, "dfun_mode", None),
        "derived_matrix_names": dm_names,
        "derived_matrix_ops": dm_ops,
        "derived_matrix_data": dm_data,
    }
    canonical = json.dumps(_plain_value(payload), sort_keys=True,
                           separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# model collection
# ---------------------------------------------------------------------------

#: first id of the generated (expression-driven) dispatch range; the emitted
#: dispatcher maps model_id -> table index as (model_id - _FIRST_MODEL_ID), so
#: ids and the table must stay in lockstep
_FIRST_MODEL_ID = 100

#: the canonical model set supported by the TVB C++ backend (29 classes,
#: covering all 30 ``ModelsEnum`` models including
#: ``ZerlautAdaptationSecondOrder``).  The build-time emission path
#: (``only_supported=True``, what CMakeLists invokes with ``--only-supported``)
#: scopes discovery and emission to exactly this set: the kernels the extension
#: ships are the kernels the documented support list needs, and unsupported
#: model code in the tree cannot break the build.  Out-of-set / user-defined
#: dfun models are still runnable: the runtime fallback keeps full discovery
#: and compiles them on first use.  Hand-written kernels
#: (ZerlautAdaptationFirstOrder, CerebellarMF) are in the supported set but
#: declare no ``state_variable_dfuns``, so they are never generic-dfun
#: candidates.
_SUPPORTED_MODEL_CLASSES = frozenset((
    "CerebellarMF",
    "CoombesByrne",
    "CoombesByrne2D",
    "DecoBalancedExcInh",
    "DumontGutkin",
    "Epileptor",
    "Epileptor2D",
    "EpileptorCodim3",
    "EpileptorCodim3SlowMod",
    "EpileptorRestingState",
    "GastSchmidtKnosche_SD",
    "GastSchmidtKnosche_SF",
    "GastSollaKennedy",
    "Generic2dOscillator",
    "Hopfield",
    "JansenRit",
    "KIonEx",
    "Kuramoto",
    "LarterBreakspear",
    "Linear",
    "MontbrioPazoRoxin",
    "ReducedSetFitzHughNagumo",
    "ReducedSetHindmarshRose",
    "ReducedWongWang",
    "ReducedWongWangExcInh",
    "SupHopf",
    "WilsonCowan",
    "ZerlautAdaptationFirstOrder",
    "ZetterbergJansen",
))

#: the ``tvb.simulator.models`` modules that define the supported classes
#: above (``base`` is scaffolding, not a model module; any other module in the
#: package is out of the build's dependency surface — it is neither imported
#: nor emitted, so it cannot fail a strict build).
_SUPPORTED_MODEL_MODULES = frozenset((
    "cerebellar_mf",
    "epileptor",
    "epileptor_rs",
    "epileptorcodim3",
    "gast_solla_kennedy",
    "hopfield",
    "infinite_theta",
    "jansen_rit",
    "k_ion_exchange",
    "larter_breakspear",
    "linear",
    "oscillator",
    "stefanescu_jirsa",
    "wilson_cowan",
    "wong_wang",
    "wong_wang_exc_inh",
    "zerlaut",
))


class DfunGenerationError(RuntimeError):
    """Strict-mode failure: a model that should have produced a generated dfun
    did not.  Raised only when ``strict=True`` (the build-time path), where
    silently skipping a model would shrink model coverage unnoticed."""


def _exc_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _declares_dfuns(cls) -> bool:
    """Whether a Model subclass declares ``state_variable_dfuns`` in a class
    body (as a neotraits ``Final`` trait or as a plain dict), i.e. it is meant
    to be expression-driven.  Models that do not (the numba-only Zerlaut and
    CerebellarMF kernels) are not generic-dfun candidates and must not be
    reported as strict-mode failures."""
    return any("state_variable_dfuns" in vars(c) for c in cls.__mro__)


def _failure_report(failures) -> str:
    """Aggregate strict-mode failures into one message; each offender is one
    ``module.Class: <stage> <exception text>`` line."""
    counts = {}
    for _, stage, _ in failures:
        counts[stage] = counts.get(stage, 0) + 1
    summary = ", ".join(f"{n} {stage} failure(s)"
                        for stage, n in sorted(counts.items()))
    detail = "\n".join(f"  {name}: {stage} {text}"
                       for name, stage, text in failures)
    return (f"strict dfun generation failed ({summary}); every offender is "
            f"listed below:\n{detail}")


def _is_module_available(name: str) -> bool:
    """Return True if *name* is already imported or discoverable via importlib."""
    if name in sys.modules:
        return True
    try:
        import importlib.util
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _install_build_shims(force: bool = False) -> None:
    """Install minimal pure-NumPy/stdlib shims for optional runtime deps
    (``six``, ``numba``, ``scipy``).

    When *force* is False (default), shims are installed ONLY when absent from
    the active Python environment (e.g. isolated PEP 517 build environments).
    When *force* is True (``--hermetic`` build-time pre-generation), shims are
    installed unconditionally so NumPy-only and SciPy-installed environments emit
    byte-for-byte identical C++ (e.g. ``stefanescu_jirsa`` quadrature arrays).
    """
    import statistics
    import types

    if force:
        for mod_name in list(sys.modules):
            if mod_name == "tvb.simulator.models" or mod_name.startswith("tvb.simulator.models."):
                sys.modules.pop(mod_name, None)

    if force or not _is_module_available("six"):
        six_mod = types.ModuleType("six")
        six_mod.PY2 = False
        six_mod.PY3 = True
        six_mod.string_types = (str,)
        six_mod.integer_types = (int,)
        six_mod.text_type = str
        six_mod.binary_type = bytes

        def add_metaclass(metaclass):
            def wrapper(cls):
                orig_vars = cls.__dict__.copy()
                slots = orig_vars.get("__slots__")
                if slots is not None:
                    if isinstance(slots, str):
                        slots = [slots]
                    for slots_var in slots:
                        orig_vars.pop(slots_var, None)
                orig_vars.pop("__dict__", None)
                orig_vars.pop("__weakref__", None)
                if hasattr(cls, "__qualname__"):
                    orig_vars["__qualname__"] = cls.__qualname__
                return metaclass(cls.__name__, cls.__bases__, orig_vars)
            return wrapper

        six_mod.add_metaclass = add_metaclass
        sys.modules["six"] = six_mod

    if force or not _is_module_available("numba"):
        numba_mod = types.ModuleType("numba")
        numba_mod._tvb_build_shim = True

        class _NumbaType:
            def __init__(self, name):
                self._name = name

            def __getitem__(self, _key):
                return self

            def __call__(self, *args, **kwargs):
                return args[0] if args else None

            def __repr__(self):
                return f"<numba-shim {self._name}>"

        def _noop_decorator(*args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]

            def _wrap(fn):
                return fn

            return _wrap

        for _tname in ("float64", "float32", "int64", "int32",
                       "complex128", "complex64", "boolean"):
            setattr(numba_mod, _tname, _NumbaType(_tname))
        for _dname in ("guvectorize", "njit", "jit", "vectorize"):
            setattr(numba_mod, _dname, _noop_decorator)
        sys.modules["numba"] = numba_mod

    if force or not _is_module_available("scipy"):
        scipy_mod = types.ModuleType("scipy")
        scipy_mod.__path__ = []

        # scipy.sparse (used by tvb.basic.neotraits._core)
        sparse_mod = types.ModuleType("scipy.sparse")

        class spmatrix:
            pass

        class csc_matrix(spmatrix):
            pass

        class csr_matrix(spmatrix):
            pass

        sparse_mod.spmatrix = spmatrix
        sparse_mod.csc_matrix = csc_matrix
        sparse_mod.csr_matrix = csr_matrix
        sparse_mod.issparse = lambda x: isinstance(x, spmatrix)

        # scipy.special (roots_hermite via numpy hermgauss; erf/erfc via math)
        special_mod = types.ModuleType("scipy.special")

        def _vec_math(fn):
            def _wrapped(x):
                if np.ndim(x) == 0:
                    return fn(float(x))
                arr = np.asarray(x, dtype=np.float64)
                out = np.empty(arr.shape, dtype=np.float64)
                flat_in = arr.ravel()
                flat_out = out.ravel()
                for idx in range(flat_in.size):
                    flat_out[idx] = fn(float(flat_in[idx]))
                return out
            return _wrapped

        special_mod.roots_hermite = lambda n: np.polynomial.hermite.hermgauss(int(n))
        special_mod.erf = _vec_math(math.erf)
        special_mod.erfc = _vec_math(math.erfc)

        # scipy.integrate (trapezoid via numpy)
        integrate_mod = types.ModuleType("scipy.integrate")
        _np_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
        integrate_mod.trapezoid = _np_trapz
        integrate_mod.trapz = _np_trapz

        # scipy.stats (norm.ppf / norm.pdf / norm.cdf via stdlib NormalDist)
        stats_mod = types.ModuleType("scipy.stats")
        _std_normal = statistics.NormalDist()
        _inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
        _inv_sqrt_2 = 1.0 / math.sqrt(2.0)

        def _norm_ppf(q, loc=0.0, scale=1.0):
            q_arr = np.asarray(q, dtype=np.float64)
            z = np.empty(q_arr.shape, dtype=np.float64)
            flat_q = q_arr.ravel()
            flat_z = z.ravel()
            for idx in range(flat_q.size):
                flat_z[idx] = _std_normal.inv_cdf(float(flat_q[idx]))
            res = np.asarray(loc, dtype=np.float64) + np.asarray(scale, dtype=np.float64) * z
            return float(res) if (q_arr.ndim == 0 and np.ndim(loc) == 0 and np.ndim(scale) == 0) else res

        def _norm_pdf(x, loc=0.0, scale=1.0):
            x_arr = np.asarray(x, dtype=np.float64)
            loc_arr = np.asarray(loc, dtype=np.float64)
            scale_arr = np.asarray(scale, dtype=np.float64)
            u = (x_arr - loc_arr) / scale_arr
            res = np.exp(-0.5 * u * u) * (_inv_sqrt_2pi / scale_arr)
            return float(res) if (x_arr.ndim == 0 and loc_arr.ndim == 0 and scale_arr.ndim == 0) else res

        def _norm_cdf(x, loc=0.0, scale=1.0):
            u = (np.asarray(x, dtype=np.float64) - np.asarray(loc, dtype=np.float64)) / np.asarray(scale, dtype=np.float64)
            return 0.5 * (1.0 + special_mod.erf(u * _inv_sqrt_2))

        class _FrozenNorm:
            def __init__(self, loc=0.0, scale=1.0):
                self._loc = loc
                self._scale = scale

            def ppf(self, q):
                return _norm_ppf(q, loc=self._loc, scale=self._scale)

            def pdf(self, x):
                return _norm_pdf(x, loc=self._loc, scale=self._scale)

            def cdf(self, x):
                return _norm_cdf(x, loc=self._loc, scale=self._scale)

        class _NormDist:
            def __call__(self, loc=0.0, scale=1.0):
                return _FrozenNorm(loc=loc, scale=scale)

            ppf = staticmethod(_norm_ppf)
            pdf = staticmethod(_norm_pdf)
            cdf = staticmethod(_norm_cdf)

        stats_mod.norm = _NormDist()

        scipy_mod.sparse = sparse_mod
        scipy_mod.special = special_mod
        scipy_mod.integrate = integrate_mod
        scipy_mod.stats = stats_mod
        sys.modules["scipy"] = scipy_mod
        sys.modules["scipy.sparse"] = sparse_mod
        sys.modules["scipy.special"] = special_mod
        sys.modules["scipy.integrate"] = integrate_mod
        sys.modules["scipy.stats"] = stats_mod


def _install_build_shims_if_missing() -> None:
    _install_build_shims(force=False)


def _collect_models(only_supported: bool = False):
    """Discover expression-driven models.

    Returns ``(models, failures)``: ``models`` maps model class name to a
    configured instance, ``failures`` lists ``(qualified_name, stage,
    exception_text)`` for model modules that could not be imported and concrete
    ``state_variable_dfuns`` classes that could not be instantiated/configured.
    Abstract scaffolding (``Model``, ``ReducedSetBase``) is skipped: it
    is not a model, so its absence is not a coverage loss.  Failures are always
    collected and never raised here; callers decide whether to report them
    (``collect_models``/``emit_sources`` with ``strict=True``) or ignore them.

    ``only_supported=True`` scopes discovery to the supported model set
    (``_SUPPORTED_MODEL_MODULES``/``_SUPPORTED_MODEL_CLASSES``): modules
    outside the set are never imported and classes outside it are never
    configured, so the build-time dependency surface is exactly the models
    whose kernels ship in the extension.  This is the build-time mode
    (CMake passes ``--only-supported``); the runtime path keeps the default
    full scan so user-defined models and in-tree models outside the supported
    set stay discoverable for the ExprVm custom-model compiler.
    """
    had_numba = "numba" in sys.modules
    _install_build_shims_if_missing()
    try:
        return _collect_models_impl(only_supported=only_supported)
    finally:
        if (
            not had_numba
            and getattr(sys.modules.get("numba"), "_tvb_build_shim", False)
        ):
            sys.modules.pop("numba", None)


def _collect_models_impl(only_supported: bool = False):
    import pkgutil
    from tvb.simulator.models.base import Model
    import tvb.simulator.models as pkg

    models = {}
    failures = []
    mods = []
    if hasattr(pkg, '__path__'):
        for mi in pkgutil.iter_modules(pkg.__path__):
            if only_supported and mi.name not in _SUPPORTED_MODEL_MODULES:
                continue  # outside the build's dependency surface: skip
            mod_name = f"tvb.simulator.models.{mi.name}"
            try:
                mods.append(importlib.import_module(mod_name))
            except Exception as exc:
                failures.append((mod_name, "import", _exc_text(exc)))
    else:
        mods = [getattr(pkg, m) for m in dir(pkg)
                if inspect.ismodule(getattr(pkg, m))]

    seen = set()
    for mod in mods:
        for cn in dir(mod):
            cls = getattr(mod, cn)
            if not (isinstance(cls, type) and issubclass(cls, Model)
                    and cls is not Model):
                continue
            if cls in seen or cn in models:
                continue
            seen.add(cls)
            if only_supported and cn not in _SUPPORTED_MODEL_CLASSES:
                # a dfun model outside the supported set; the runtime fallback
                # covers it, the build does not
                continue
            if inspect.isabstract(cls):
                continue
            generic_candidate = _declares_dfuns(cls)
            try:
                o = cls()
                o.configure()
            except Exception as exc:
                if generic_candidate:
                    failures.append((f"{cls.__module__}.{cls.__name__}",
                                     "configure", _exc_text(exc)))
                continue
            svd = getattr(o, "state_variable_dfuns", None)
            if isinstance(svd, dict) and svd:
                models[cn] = o
    return models, failures


def collect_models(strict: bool = False, only_supported: bool = False):
    """Map model class name -> configured instance for all expression-driven
    models (those declaring state_variable_dfuns).

    ``strict=False`` (the runtime default) keeps today's lenient behaviour and
    silently skips what cannot be built; ``strict=True`` raises
    ``DfunGenerationError`` listing every failure instead.

    ``only_supported=True`` restricts discovery to the supported model set
    (see :func:`_collect_models`); the runtime path leaves it ``False``.
    """
    models, failures = _collect_models(only_supported=only_supported)
    if strict and failures:
        raise DfunGenerationError(_failure_report(failures))
    return models


# ---------------------------------------------------------------------------
# C++ emission (shared Layer 3 template <int W> core)
# ---------------------------------------------------------------------------

def _safe_ident(name: str) -> str:
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(name))


def _local_coupling_sources_spec(name: str, lc_spec: dict) -> list:
    """Return canonical list of (LocalSourceKind int, svar_a, svar_b) tuples."""
    # Mirrors tvb::ir::LocalSourceKind: StateVar=0, StateDiff=1, LarterBreakspearQV=2
    if name == "ZetterbergJansen":
        return [(0, 10, -1)]
    if name == "LarterBreakspear":
        return [(2, 0, -1)]
    if name == "JansenRit":
        return [(1, 1, 2)]
    if name == "WilsonCowan":
        return [(0, 0, -1), (0, 1, -1)]
    if name == "EpileptorRestingState":
        return [(0, 0, -1), (0, 6, -1)]
    n_ch = int(lc_spec.get("n_channels", 0))
    if n_ch == 1:
        return [(0, 0, -1)]
    return []


def _is_discrete_param_meta(model_name: str, param_name: str) -> bool:
    if model_name == "Hopfield" and param_name == "dynamic":
        return True
    if model_name == "WilsonCowan" and param_name == "shift_sigmoid":
        return True
    if model_name in {
        "Epileptor", "Epileptor2D", "EpileptorCodim3",
        "EpileptorCodim3SlowMod", "EpileptorRestingState",
    } and param_name in {"modification", "N"}:
        return True
    if model_name == "CerebellarMF" and param_name in {
        "use_legacy_goc_e_e", "add_noise_mli_pc",
    }:
        return True
    return False


_COMPENSATED_F32_MODELS = frozenset({
    "Epileptor", "Epileptor2D", "EpileptorRestingState",
    "EpileptorCodim3", "EpileptorCodim3SlowMod",
    "KIonEx", "MontbrioPazoRoxin",
    "ReducedWongWang", "ReducedWongWangExcInh",
    "Kuramoto", "ZetterbergJansen", "JansenRit",
})


def _extract_model_param_default(model, pname: str) -> float:
    if ":" in pname:
        base, idx = pname.split(":", 1)
        raw = getattr(model, base, 0.0)
        arr = np.asarray(raw, dtype=np.float64).ravel()
        return float(arr[int(idx)]) if int(idx) < arr.size else 0.0
    raw = getattr(model, pname, 0.0)
    if raw is None:
        return 0.0
    arr = np.asarray(raw, dtype=np.float64).ravel()
    return float(arr[0]) if arr.size else 0.0


_DERIVED_KIND_BY_MODEL = {
    "ReducedSetFitzHughNagumo": 1,
    "ReducedSetHindmarshRose": 2,
}
_CODIM3_ARC_KIND_BY_MODEL = {
    "EpileptorCodim3": 1,
    "EpileptorCodim3SlowMod": 2,
}
_SUBSTEP_POLICY_BY_MODEL = {
    "MontbrioPazoRoxin": 1,
    "KIonEx": 2,
}


def _extract_sv_ranges_meta(model, svar_names: list) -> tuple[list, list]:
    sv_range = getattr(model, "state_variable_range", None) or {}
    sv_range_lo = []
    sv_range_hi = []
    for sv in svar_names:
        pair = sv_range.get(sv, (-1.0, 1.0))
        has_pair = pair is not None and len(pair) >= 2
        lo = float(pair[0]) if (has_pair and pair[0] is not None) else -1.0
        hi = float(pair[1]) if (has_pair and pair[1] is not None) else 1.0
        sv_range_lo.append(lo if math.isfinite(lo) else -1.0)
        sv_range_hi.append(hi if math.isfinite(hi) else 1.0)
    return sv_range_lo, sv_range_hi


def _finite_bound_or_nan(val) -> float:
    if val is None:
        return math.nan
    fv = float(val)
    return fv if math.isfinite(fv) else math.nan


def _extract_sv_bounds_meta(model, svar_names: list) -> tuple[list, list]:
    sv_bounds = getattr(model, "state_variable_boundaries", None) or {}
    sv_bound_lo = []
    sv_bound_hi = []
    for sv in svar_names:
        pair = sv_bounds.get(sv, None)
        if pair is not None and len(pair) >= 2:
            sv_bound_lo.append(_finite_bound_or_nan(pair[0]))
            sv_bound_hi.append(_finite_bound_or_nan(pair[1]))
        else:
            sv_bound_lo.append(math.nan)
            sv_bound_hi.append(math.nan)
    return sv_bound_lo, sv_bound_hi


def _build_model_meta_entry(mid: int, name: str, model,
                            n_parm: int, n_cvar: int, n_svar: int,
                            parm_names: list, precision: str) -> dict:
    """Build the unified metadata dict for one emitted model."""
    derived_fields, derived_size = _derived_field_spec(model)
    lc_spec = _local_coupling_spec(name)
    n_lc_channels = int(lc_spec.get("n_channels", 0))
    cvar = getattr(model, "cvar", None)
    stvar = getattr(model, "stvar", None)
    cvar_indices = [int(v) for v in np.asarray(cvar).ravel()] if cvar is not None else []
    stvar_indices = (
        [int(v) for v in np.asarray(stvar).ravel()]
        if stvar is not None else list(cvar_indices)
    )
    eff_n_cvar = max(int(n_cvar), len(cvar_indices), 1)
    if name == "Hopfield":
        eff_n_cvar = max(eff_n_cvar, 2)
    kdf = kernel_def_fingerprint(model)

    derived_kind = _DERIVED_KIND_BY_MODEL.get(name, 0)
    codim3_arc_kind = _CODIM3_ARC_KIND_BY_MODEL.get(name, 0)
    substep_policy = _SUBSTEP_POLICY_BY_MODEL.get(name, 0)
    uses_mode_coupling = 1 if derived_kind != 0 else 0
    default_compensated_f32 = 1 if name in _COMPENSATED_F32_MODELS else 0

    svar_names = [str(s) for s in model.state_variables]
    default_params = [_extract_model_param_default(model, p) for p in parm_names]
    sv_range_lo, sv_range_hi = _extract_sv_ranges_meta(model, svar_names)
    sv_bound_lo, sv_bound_hi = _extract_sv_bounds_meta(model, svar_names)

    nonint = set(getattr(model, "non_integrated_variables", None) or ())
    state_variable_mask = [0 if sv in nonint else 1 for sv in svar_names]
    discrete_param_mask = [
        1 if _is_discrete_param_meta(name, p) else 0 for p in parm_names
    ]
    lc_sources = _local_coupling_sources_spec(name, lc_spec)

    return dict(
        mid=mid,
        n_parm=n_parm,
        n_cvar=eff_n_cvar,
        n_svar=n_svar,
        n_modes=int(getattr(model, "number_of_modes", 1)),
        parm_names=list(parm_names),
        svar_names=svar_names,
        cvar_indices=cvar_indices,
        stvar_indices=stvar_indices,
        derived_fields=derived_fields,
        derived_size=derived_size,
        n_lc_channels=n_lc_channels,
        precision=precision,
        signature=kdf,
        kernel_def_fingerprint=kdf,
        derived_kind=derived_kind,
        codim3_arc_kind=codim3_arc_kind,
        substep_policy=substep_policy,
        default_compensated_f32=default_compensated_f32,
        uses_mode_coupling=uses_mode_coupling,
        default_params=default_params,
        sv_range_lo=sv_range_lo,
        sv_range_hi=sv_range_hi,
        sv_bound_lo=sv_bound_lo,
        sv_bound_hi=sv_bound_hi,
        state_variable_mask=state_variable_mask,
        discrete_param_mask=discrete_param_mask,
        lc_sources=lc_sources,
    )


def _emit_model_kernel(name: str, model):
    """Emit a ``template <int W>`` kernel (``dfun_<name>_impl`` + public
    ``dfun_<name>_w``) in ``namespace tvb::gen`` for ``model``.

    Returns ``(code, n_parm, n_cvar, n_svar, parm_names, precision)``.
    """
    safe_name = _safe_ident(name)
    svars = [str(s) for s in model.state_variables]
    cvars = ([str(c) for c in model.coupling_terms]
             if getattr(model, "coupling_terms", None) else [])
    params = _model_parm_list(model)
    constants = dict(getattr(model, "dfun_constants", None) or {})
    helpers = list(getattr(model, "dfun_helpers", None) or [])
    inter = list(getattr(model, "dfun_intermediates", None) or [])
    svd = dict(model.state_variable_dfuns)

    is_hopfield = _is_builtin_hopfield(name, svars, params, svd)
    is_combined = getattr(model, "dfun_mode", None) == "combined"
    derived_fields, _derived_size = _derived_field_spec(model)
    dm_ops = (list(getattr(model, "derived_matrix_ops", [])) if is_combined
              else [])
    dm_names = [f[0] for f in derived_fields]
    op_names = [op[0] for op in dm_ops]
    op_mats = {op[1] for op in dm_ops}
    dm_data = {}
    if is_combined:
        for dn, _shape, _off, _sz in derived_fields:
            arr = getattr(model, dn, None)
            if arr is not None:
                dm_data[dn] = np.asarray(arr, dtype=np.float32).ravel()

    precision = _detect_precision(name, svd, inter, helpers)
    use_complex = precision == "complex"
    use_double = precision == "double"

    if use_complex:
        T = "TvbComplex64"
        R = "double"
        zero_lit = "0.0"
        pi_lit = "kPiD"
        wrap = lambda e: f"cplx({e})"
        load_cast = lambda e: f"cplx((double)({e}))"
    elif use_double:
        T = "double"
        R = "double"
        zero_lit = "0.0"
        pi_lit = "kPiD"
        wrap = lambda e: f"({e})"
        load_cast = lambda e: f"(double)({e})"
    else:
        T = "float"
        R = "float"
        zero_lit = "0.0f"
        pi_lit = "kPiF"
        wrap = lambda e: f"({e})"
        load_cast = lambda e: f"({e})"

    lc_spec = _local_coupling_spec(name)
    n_lc = int(lc_spec.get("n_channels", 0))
    lc_add_cvar = lc_spec.get("add_cvar", {})
    lc_add_param = lc_spec.get("add_param", {})
    lc_post_add_dx = lc_spec.get("post_add_dx", {})
    lc_post_sin_svar = lc_spec.get("post_add_sin_lc0_svar")
    lc_svar_subst = lc_spec.get("svar_subst", {})

    ctx = {"complex": use_complex}
    helper_names = {h[0] for h in helpers}
    helper_map = {h[0]: f"tvb_h_{safe_name}_{_safe_ident(h[0])}" for h in helpers}

    known = (set(params) | set(constants) | set(svars) | set(cvars)
             | {"pi"} | helper_names | set(dm_names) | set(op_names))
    if n_lc >= 1:
        known.add("lc_0")
    if n_lc >= 2:
        known.add("lc_1")

    base_const_map = {}
    shadow_base = set(params) | set(svars) | set(cvars) | helper_names | set(dm_names) | set(op_names) | {"lc_0", "lc_1"}
    if not use_complex:
        for cname, cval in constants.items():
            if cname not in shadow_base:
                arr_c = np.asarray(cval)
                if arr_c.size == 1:
                    fc = float(arr_c.ravel()[0])
                    if math.isfinite(fc):
                        base_const_map[cname] = fc
        if "pi" not in shadow_base:
            base_const_map["pi"] = math.pi
    pos_log_ratio = (name == "KIonEx")

    translated_inter = []
    translated_dx = []
    if not is_hopfield:
        body_const_map = dict(base_const_map)
        for iname, iexpr in inter:
            body_const_map.pop(iname, None)
            translated_inter.append((
                iname,
                translate(iexpr, known, ctx, helper_names,
                          allow_mode=is_combined, precision=precision,
                          helper_map=helper_map,
                          const_map=body_const_map,
                          pos_log_ratio=pos_log_ratio),
            ))
            known.add(iname)

        for sv in svars:
            subst = None
            if sv in lc_svar_subst:
                cand = {k: v for k, v in lc_svar_subst[sv].items() if k in known}
                if cand:
                    subst = cand
            code = translate(svd[sv], known, ctx, helper_names,
                             allow_mode=is_combined, precision=precision,
                             helper_map=helper_map, name_subst=subst,
                             const_map=(body_const_map if not subst else None),
                             pos_log_ratio=pos_log_ratio)
            if sv in lc_post_add_dx:
                lc_code = translate(lc_post_add_dx[sv], known, ctx, helper_names,
                                    allow_mode=is_combined, precision=precision,
                                    helper_map=helper_map, name_subst=subst,
                                    const_map=(body_const_map if not subst else None),
                                    pos_log_ratio=pos_log_ratio)
                code = f"({code} + {lc_code})"
            translated_dx.append((sv, code))

    lines = []
    # Per-model inline helpers (scoped by model name to guarantee zero collisions)
    helper_T = T if use_complex else R
    for hname, hargs, hexpr in helpers:
        arg_names = [a.strip() for a in hargs.split(",") if a.strip()]
        h_const_map = {}
        if not use_complex:
            arg_set = set(arg_names) | helper_names
            for cname, cval in constants.items():
                if cname not in arg_set:
                    arr_c = np.asarray(cval)
                    if arr_c.size == 1:
                        fc = float(arr_c.ravel()[0])
                        if math.isfinite(fc):
                            h_const_map[cname] = fc
            if "pi" not in arg_set:
                h_const_map["pi"] = math.pi
        body = translate(hexpr, set(arg_names) | set(constants) | {"pi"} | helper_names,
                         ctx, helper_names, allow_mode=is_combined,
                         precision=precision, helper_map=helper_map,
                         const_map=h_const_map, pos_log_ratio=pos_log_ratio)
        h_shadow = set(arg_names) | helper_names
        decls = (
            "" if "pi" in h_shadow else f"  [[maybe_unused]] const {R} pi = {pi_lit};\n"
        ) + "".join(
            f"  [[maybe_unused]] const {R} {cname} = {_fmt_scalar(cval, precision)};\n"
            for cname, cval in constants.items()
            if cname not in h_shadow
        )
        emitted_hname = helper_map[hname]
        sig_args = ", ".join(f"{helper_T} {a}" for a in arg_names)
        ret_expr = wrap(body) if use_complex else body
        lines.append(
            f"[[maybe_unused]] static inline {helper_T} {emitted_hname}({sig_args}) {{\n"
            f"{decls}"
            f"  return {ret_expr};\n}}")

    impl_name = f"dfun_{safe_name}_impl"
    pub_name = f"dfun_{safe_name}_w"

    n_cvar_emit = 2 if is_hopfield else max(len(cvars), 1)
    lines.append(
        f"template <int kW>\n"
        f"static inline void {impl_name}(\n"
        f"    float *__restrict dxarr, const float *__restrict xarr,\n"
        f"    int node, int mode, int n_node, int n_modes,\n"
        f"    const float *__restrict carr, const float *__restrict parr,\n"
        f"    int n_parm, int Wn_dyn,\n"
        f"    const float *__restrict derived, const float *__restrict lc) {{")
    lines.append("  const int Wn = (kW > 0) ? kW : Wn_dyn;")
    lines.append("  (void)Wn_dyn;")
    lines.append(f"  const int n_svar = {len(svars)}, n_cvar = {n_cvar_emit};")
    lines.append("  (void)n_svar; (void)n_cvar; (void)n_parm;")
    if not cvars and not is_hopfield:
        lines.append("  (void)carr;")
    if not is_combined:
        lines.append("  (void)derived;")
    if n_lc == 0:
        lines.append("  (void)lc;")
    lines.append("  const size_t sw = (size_t)n_modes * (size_t)Wn;")
    lines.append("  const size_t nb = ((size_t)node * (size_t)n_modes + (size_t)mode) * (size_t)Wn;")

    default_n_modes = int(getattr(model, "number_of_modes", 1))
    if is_combined:
        for dn, _shape, _off, _sz in derived_fields:
            d = dm_data.get(dn)
            if d is not None:
                vals = ", ".join(_fmt_scalar(x, "float") for x in d)
                lines.append(f"  static const float {dn}_lit[{d.size}] = {{ {vals} }};")
        lines.append("  const size_t dm_mat_sz = (size_t)n_modes * (size_t)n_modes;")
        lines.append("  const size_t dm_vec_sz = (size_t)n_modes;")
        lines.append("  (void)dm_mat_sz; (void)dm_vec_sz;")
        prev_expr = "0"
        for dn, _shape, _off, sz in derived_fields:
            lines.append(f"  [[maybe_unused]] const size_t off_{dn} = {prev_expr};")
            if dn in op_mats:
                stride = "dm_mat_sz"
            elif sz == default_n_modes or sz > 1:
                stride = "dm_vec_sz"
            else:
                stride = "1"
            prev_expr = f"off_{dn} + {stride}"

    # Branchless SIMD-friendly local-coupling pointers (kW > 0 uses constexpr zero buffer)
    if n_lc > 0:
        for ch in range(n_lc):
            lines.append(f"  const float *lc{ch}_ptr = nullptr;")
        lines.append("  if constexpr (kW > 0) {")
        lines.append("    static constexpr float _tvb_zero[kW] = {};")
        for ch in range(n_lc):
            lines.append(
                f"    lc{ch}_ptr = (lc != nullptr) "
                f"? (lc + (size_t){ch} * (size_t)n_node * sw + nb) : _tvb_zero;")
        lines.append("  } else {")
        for ch in range(n_lc):
            lines.append(
                f"    lc{ch}_ptr = (lc != nullptr) "
                f"? (lc + (size_t){ch} * (size_t)n_node * sw + nb) : nullptr;")
        lines.append("  }")

    if params:
        lines.append("  const float *pk = parr + (size_t)node * n_parm * Wn;")
    else:
        lines.append("  (void)parr;")

    body_shadow = shadow_base | {f"lc_{ch}" for ch in range(n_lc)} | {iname for iname, _ in inter}
    if not use_complex and not is_hopfield:
        lines.append("#pragma omp simd")
    lines.append("  for (int i = 0; i < Wn; ++i) {")
    if "pi" not in body_shadow:
        lines.append(f"    [[maybe_unused]] const {R} pi = {pi_lit};")

    for ch in range(n_lc):
        load_lc = f"((kW > 0) ? lc{ch}_ptr[i] : (lc{ch}_ptr ? lc{ch}_ptr[i] : 0.0f))"
        if use_complex:
            lines.append(f"    [[maybe_unused]] const {T} lc_{ch} = cplx((double){load_lc});")
        elif use_double:
            lines.append(f"    [[maybe_unused]] const {T} lc_{ch} = (double){load_lc};")
        else:
            lines.append(f"    [[maybe_unused]] const {T} lc_{ch} = {load_lc};")

    for k, pname in enumerate(params):
        lc_delta = lc_add_param.get(pname)
        if use_complex:
            base = f"cplx((double)pk[{k} * Wn + i])"
        elif use_double:
            base = f"(double)pk[{k} * Wn + i]"
        else:
            base = f"pk[{k} * Wn + i]"
        if lc_delta:
            delta_code = translate(lc_delta, known, ctx, helper_names,
                                   allow_mode=is_combined, precision=precision,
                                   helper_map=helper_map,
                                   const_map=base_const_map,
                                   pos_log_ratio=pos_log_ratio)
            rhs = f"({base} + {delta_code})"
        else:
            rhs = base
        lines.append(f"    [[maybe_unused]] const {T} {pname} = {rhs};")

    for cname, cval in constants.items():
        if cname not in body_shadow:
            lines.append(f"    [[maybe_unused]] const {R} {cname} = {_fmt_scalar(cval, precision)};")

    for si, sv in enumerate(svars):
        elem = f"xarr[(size_t){si} * (size_t)n_node * sw + nb + i]"
        lines.append(f"    [[maybe_unused]] const {T} {sv} = {load_cast(elem)};")

    if is_hopfield:
        # Guard c[1] behind (dynamic > 0.5f) so dynamic == 0 never reads slot 1 (ASan-safe).
        lines.append("    const float c_0 = carr[(size_t)0 * (size_t)n_node * sw + nb + i];")
        lines.append("    const float c_1 = (dynamic > 0.5f) ? carr[(size_t)1 * (size_t)n_node * sw + nb + i] : 0.0f;")
        lines.append("    const float dx_0 = (-x + c_0) / taux;")
        lines.append("    dxarr[(size_t)0 * (size_t)n_node * sw + nb + i] = dx_0;")
        lines.append("    dxarr[(size_t)1 * (size_t)n_node * sw + nb + i] = (dynamic > 0.5f) ? ((-theta + c_1) / tauT) : dx_0;")
    elif is_combined:
        # Mode-indexed derived vector constants (runtime `derived` for arbitrary
        # n_modes; *_lit fallback guarded to n_modes == default_n_modes so
        # derived == nullptr can never overread static literals).
        for dn, _shape, _off, sz in derived_fields:
            if dn in op_mats:
                continue
            if sz == default_n_modes or sz > 1:
                lines.append(
                    f"    [[maybe_unused]] const {T} {dn} = (derived != nullptr) "
                    f"? {load_cast(f'derived[(off_{dn} + (size_t)mode) * (size_t)Wn + i]')} "
                    f": ((n_modes == {default_n_modes} && mode >= 0 && mode < {default_n_modes}) "
                    f"? {load_cast(f'{dn}_lit[(size_t)mode]')} : {wrap(zero_lit)});")
            else:
                lines.append(
                    f"    [[maybe_unused]] const {T} {dn} = (derived != nullptr) "
                    f"? {load_cast(f'derived[off_{dn} * (size_t)Wn + i]')} "
                    f": {load_cast(f'{dn}_lit[0]')};")
        # Coupling summed over source modes (combined-mode convention)
        for ci, cv in enumerate(cvars):
            lines.append(f"    [[maybe_unused]] {T} {cv} = {wrap(zero_lit)};")
            lines.append(
                f"    for (int jj = 0; jj < n_modes; ++jj) "
                f"{cv} += {load_cast(f'carr[(size_t){ci} * (size_t)n_node * sw + nb - ((size_t)mode) * Wn + (size_t)jj * Wn + i]')};")
            if ci in lc_add_cvar:
                lc_c = translate(lc_add_cvar[ci], known, ctx, helper_names,
                                 allow_mode=is_combined, precision=precision,
                                 helper_map=helper_map,
                                 const_map=base_const_map,
                                 pos_log_ratio=pos_log_ratio)
                lines.append(f"    {cv} += {lc_c};")
        # Derived matrix-op intermediates: sum over source modes using mat[jj][mode]
        for op_name, op_mat, op_svar in dm_ops:
            sv_idx = svars.index(op_svar)
            lines.append(f"    [[maybe_unused]] {T} {op_name} = {wrap(zero_lit)};")
            lines.append("    for (int jj = 0; jj < n_modes; ++jj) {")
            lines.append(
                f"      const {T} _mval = (derived != nullptr) "
                f"? {load_cast(f'derived[(off_{op_mat} + (size_t)jj * (size_t)n_modes + (size_t)mode) * (size_t)Wn + i]')} "
                f": ((n_modes == {default_n_modes} && jj >= 0 && jj < {default_n_modes} && mode >= 0 && mode < {default_n_modes}) "
                f"? {load_cast(f'{op_mat}_lit[(size_t)jj * (size_t){default_n_modes} + (size_t)mode]')} : {wrap(zero_lit)});")
            lines.append(
                f"      {op_name} += _mval * "
                f"{load_cast(f'xarr[(size_t){sv_idx} * (size_t)n_node * sw + nb - ((size_t)mode) * Wn + (size_t)jj * Wn + i]')};")
            lines.append("    }")
    else:
        for ci, cv in enumerate(cvars):
            elem = f"carr[(size_t){ci} * (size_t)n_node * sw + nb + i]"
            rhs = load_cast(elem)
            if ci in lc_add_cvar:
                lc_c = translate(lc_add_cvar[ci], known, ctx, helper_names,
                                 allow_mode=is_combined, precision=precision,
                                 helper_map=helper_map,
                                 const_map=base_const_map,
                                 pos_log_ratio=pos_log_ratio)
                rhs = f"({rhs} + {lc_c})"
            lines.append(f"    [[maybe_unused]] const {T} {cv} = {rhs};")

    if not is_hopfield:
        for iname, code in translated_inter:
            lines.append(f"    [[maybe_unused]] const {T} {iname} = {wrap(code)};")

        for si, (sv, code) in enumerate(translated_dx):
            if use_complex:
                out_expr = f"(float)(tvb_real({code}))"
            elif use_double:
                out_expr = f"(float)({code})"
            else:
                out_expr = f"({code})"
            lines.append(
                f"    dxarr[(size_t){si} * (size_t)n_node * sw + nb + i] = {out_expr};")
    lines.append("  }")

    # Post-pass for nonlinear sin(lc_0) local coupling (Kuramoto):
    # zero runtime sinf cost when lc == nullptr!
    if lc_post_sin_svar is not None and lc_post_sin_svar in svars:
        si = svars.index(lc_post_sin_svar)
        sin_fn = "sinf" if precision == "float" else "sin"
        lines.append("  if (lc != nullptr) {")
        lines.append("    const float *_lc0 = lc + ((size_t)0 * (size_t)n_node * sw + nb);")
        if not use_complex:
            lines.append("#pragma omp simd")
        lines.append("    for (int i = 0; i < Wn; ++i) {")
        lines.append(
            f"      dxarr[(size_t){si} * (size_t)n_node * sw + nb + i] += "
            f"(float){sin_fn}(_lc0[i]);")
        lines.append("    }")
        lines.append("  }")

    lines.append("}")
    lines.append("")
    lines.append(
        f"template <int W>\n"
        f"static inline void {pub_name}(\n"
        f"    float *dx, const float *x,\n"
        f"    int node, int mode, int n_node, int n_modes,\n"
        f"    const float *c, const float *p, int n_parm,\n"
        f"    const float *derived = nullptr, const float *lc = nullptr) {{\n"
        f"  static_assert(W > 0, \"W must be positive\");\n"
        f"  {impl_name}<W>(dx, x, node, mode, n_node, n_modes, c, p, n_parm, W, derived, lc);\n"
        f"}}")

    return "\n".join(lines), len(params), (2 if is_hopfield else len(cvars)), len(svars), list(params), precision


def _emit_model_ad_kernel(name: str, model):
    """Emit a ``template <typename Scalar>`` AD dfun kernel
    ``dfun_<name>_ad`` in ``namespace tvb::gen::ad`` supporting ``float``,
    ``double``, and ``tvb::ad::Dual<T, K>``."""
    safe_name = _safe_ident(name)
    svars = [str(s) for s in model.state_variables]
    cvars = ([str(c) for c in model.coupling_terms]
             if getattr(model, "coupling_terms", None) else [])
    params = _model_parm_list(model)
    constants = dict(getattr(model, "dfun_constants", None) or {})
    helpers = list(getattr(model, "dfun_helpers", None) or [])
    inter = list(getattr(model, "dfun_intermediates", None) or [])
    svd = dict(model.state_variable_dfuns)

    is_hopfield = _is_builtin_hopfield(name, svars, params, svd)
    is_combined = getattr(model, "dfun_mode", None) == "combined"
    derived_fields, _derived_size = _derived_field_spec(model)
    dm_ops = (list(getattr(model, "derived_matrix_ops", [])) if is_combined
              else [])
    dm_names = [f[0] for f in derived_fields]
    op_names = [op[0] for op in dm_ops]
    op_mats = {op[1] for op in dm_ops}
    dm_data = {}
    if is_combined:
        for dn, _shape, _off, _sz in derived_fields:
            arr = getattr(model, dn, None)
            if arr is not None:
                dm_data[dn] = np.asarray(arr, dtype=np.float64).ravel()

    precision = _detect_precision(name, svd, inter, helpers)
    use_complex = precision == "complex"
    use_double = precision == "double"

    if use_complex:
        T = "tvb::ad::TvbComplex<Inner>"
        wrap = lambda e: f"tvb::ad::tvb_cplx<Inner>({e})"
        load_cast = lambda e: f"tvb::ad::tvb_cplx<Inner>(tvb::ad::tvb_cast_scalar<Inner>({e}))"
    else:
        T = "Inner"
        wrap = lambda e: f"({e})"
        load_cast = lambda e: f"tvb::ad::tvb_cast_scalar<Inner>({e})"

    lc_spec = _local_coupling_spec(name)
    n_lc = int(lc_spec.get("n_channels", 0))
    lc_add_cvar = lc_spec.get("add_cvar", {})
    lc_add_param = lc_spec.get("add_param", {})
    lc_post_add_dx = lc_spec.get("post_add_dx", {})
    lc_post_sin_svar = lc_spec.get("post_add_sin_lc0_svar")
    lc_svar_subst = lc_spec.get("svar_subst", {})

    ctx = {"complex": use_complex}
    helper_names = {h[0] for h in helpers}
    helper_map = {h[0]: f"tvb_h_ad_{safe_name}_{_safe_ident(h[0])}" for h in helpers}

    known = (set(params) | set(constants) | set(svars) | set(cvars)
             | {"pi"} | helper_names | set(dm_names) | set(op_names))
    if n_lc >= 1:
        known.add("lc_0")
    if n_lc >= 2:
        known.add("lc_1")

    pos_log_ratio = (name == "KIonEx")

    translated_inter = []
    translated_dx = []
    if not is_hopfield:
        for iname, iexpr in inter:
            translated_inter.append((
                iname,
                translate(iexpr, known, ctx, helper_names,
                          allow_mode=is_combined, precision=precision,
                          helper_map=helper_map, ad_mode=True,
                          ad_scalar_ty="Inner",
                          pos_log_ratio=pos_log_ratio),
            ))
            known.add(iname)

        for sv in svars:
            subst = None
            if sv in lc_svar_subst:
                cand = {k: v for k, v in lc_svar_subst[sv].items() if k in known}
                if cand:
                    subst = cand
            code = translate(svd[sv], known, ctx, helper_names,
                             allow_mode=is_combined, precision=precision,
                             helper_map=helper_map, name_subst=subst,
                             ad_mode=True, ad_scalar_ty="Inner",
                             pos_log_ratio=pos_log_ratio)
            if sv in lc_post_add_dx:
                lc_code = translate(lc_post_add_dx[sv], known, ctx, helper_names,
                                    allow_mode=is_combined, precision=precision,
                                    helper_map=helper_map, name_subst=subst,
                                    ad_mode=True, ad_scalar_ty="Inner",
                                    pos_log_ratio=pos_log_ratio)
                code = f"({code} + {lc_code})"
            translated_dx.append((sv, code))

    lines = []
    for hname, hargs, hexpr in helpers:
        arg_names = [a.strip() for a in hargs.split(",") if a.strip()]
        body = translate(hexpr, set(arg_names) | set(constants) | {"pi"} | helper_names,
                         ctx, helper_names, allow_mode=is_combined,
                         precision=precision, helper_map=helper_map,
                         ad_mode=True, ad_scalar_ty="HScalar",
                         pos_log_ratio=pos_log_ratio)
        h_shadow = set(arg_names) | helper_names
        decls = (
            ""
            if "pi" in h_shadow
            else "  [[maybe_unused]] const HScalar pi = static_cast<HScalar>(tvb::ad::kPiD);\n"
        ) + "".join(
            f"  [[maybe_unused]] const HScalar {cname} = "
            f"tvb::ad::tvb_cast_scalar<HScalar>({_fmt_scalar(cval, 'double')});\n"
            for cname, cval in constants.items()
            if cname not in h_shadow
        )
        emitted_hname = helper_map[hname]
        sig_args = ", ".join(f"const HScalar &{a}" for a in arg_names)
        lines.append(
            f"template <typename HScalar>\n"
            f"[[maybe_unused]] static inline HScalar {emitted_hname}({sig_args}) {{\n"
            f"{decls}"
            f"  return {body};\n}}")

    fn_name = f"dfun_{safe_name}_ad"
    lines.append(
        f"template <typename Scalar>\n"
        f"static inline void {fn_name}(\n"
        f"    Scalar *__restrict dxarr, const Scalar *__restrict xarr,\n"
        f"    int node, int mode, int n_node, int n_modes,\n"
        f"    const Scalar *__restrict carr, const Scalar *__restrict parr,\n"
        f"    int n_parm,\n"
        f"    const Scalar *__restrict derived = nullptr,\n"
        f"    const Scalar *__restrict lc = nullptr) {{")
    if use_complex or use_double:
        lines.append("  using Inner = tvb::ad::PromoteDoubleT<Scalar>;")
    else:
        lines.append("  using Inner = Scalar;")
    if not cvars and not is_hopfield:
        lines.append("  (void)carr;")
    if not is_combined:
        lines.append("  (void)derived;")
    if n_lc == 0:
        lines.append("  (void)lc;")
    lines.append("  (void)n_parm;")
    body_shadow = (
        set(params) | set(svars) | set(cvars) | helper_names
        | set(dm_names) | set(op_names)
        | {f"lc_{ch}" for ch in range(n_lc)}
        | {iname for iname, _ in inter}
    )
    lines.append("  const size_t sw = (size_t)n_modes;")
    lines.append("  const size_t nb = (size_t)node * sw + (size_t)mode;")
    if "pi" not in body_shadow:
        lines.append("  [[maybe_unused]] const Inner pi = tvb::ad::tvb_cast_scalar<Inner>(tvb::ad::kPiD);")

    default_n_modes = int(getattr(model, "number_of_modes", 1))
    if is_combined:
        for dn, _shape, _off, _sz in derived_fields:
            d = dm_data.get(dn)
            if d is not None:
                vals = ", ".join(_fmt_scalar(x, "double") for x in d)
                lines.append(f"  static const double {dn}_lit[{d.size}] = {{ {vals} }};")
        lines.append("  const size_t dm_mat_sz = (size_t)n_modes * (size_t)n_modes;")
        lines.append("  const size_t dm_vec_sz = (size_t)n_modes;")
        lines.append("  (void)dm_mat_sz; (void)dm_vec_sz;")
        prev_expr = "0"
        for dn, _shape, _off, sz in derived_fields:
            lines.append(f"  [[maybe_unused]] const size_t off_{dn} = {prev_expr};")
            if dn in op_mats:
                stride = "dm_mat_sz"
            elif sz == default_n_modes or sz > 1:
                stride = "dm_vec_sz"
            else:
                stride = "1"
            prev_expr = f"off_{dn} + {stride}"

    for ch in range(n_lc):
        lines.append(
            f"  [[maybe_unused]] const {T} lc_{ch} = (lc != nullptr) "
            f"? {load_cast(f'lc[(size_t){ch} * (size_t)n_node * sw + nb]')} "
            f": {wrap('Inner(0.0)')};")

    if params:
        lines.append("  const Scalar *pk = parr + (size_t)node * (size_t)n_parm;")
    else:
        lines.append("  (void)parr;")

    for k, pname in enumerate(params):
        lc_delta = lc_add_param.get(pname)
        base = load_cast(f"pk[{k}]")
        if lc_delta:
            delta_code = translate(lc_delta, known, ctx, helper_names,
                                   allow_mode=is_combined, precision=precision,
                                   helper_map=helper_map, ad_mode=True,
                                   ad_scalar_ty="Inner")
            rhs = f"({base} + {delta_code})"
        else:
            rhs = base
        lines.append(f"  [[maybe_unused]] const {T} {pname} = {rhs};")

    for cname, cval in constants.items():
        if cname not in body_shadow:
            lit = _fmt_scalar(cval, "double")
            lines.append(f"  [[maybe_unused]] const Inner {cname} = tvb::ad::tvb_cast_scalar<Inner>({lit});")

    for si, sv in enumerate(svars):
        elem = f"xarr[(size_t){si} * (size_t)n_node * sw + nb]"
        lines.append(f"  [[maybe_unused]] const {T} {sv} = {load_cast(elem)};")

    if is_hopfield:
        lines.append("  const Inner c_0 = tvb::ad::tvb_cast_scalar<Inner>(carr[(size_t)0 * (size_t)n_node * sw + nb]);")
        lines.append("  const bool dyn = tvb::ad::tvb_primal(dynamic) > 0.5;")
        lines.append("  const Inner c_1 = dyn ? tvb::ad::tvb_cast_scalar<Inner>(carr[(size_t)1 * (size_t)n_node * sw + nb]) : Inner(0.0);")
        lines.append("  const Inner dx_0 = (-x + c_0) / taux;")
        lines.append("  dxarr[(size_t)0 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(dx_0);")
        lines.append("  dxarr[(size_t)1 * (size_t)n_node * sw + nb] = tvb::ad::tvb_cast_scalar<Scalar>(dyn ? ((-theta + c_1) / tauT) : dx_0);")
    elif is_combined:
        for dn, _shape, _off, sz in derived_fields:
            if dn in op_mats:
                continue
            if sz == default_n_modes or sz > 1:
                lines.append(
                    f"  [[maybe_unused]] const {T} {dn} = (derived != nullptr) "
                    f"? {load_cast(f'derived[off_{dn} + (size_t)mode]')} "
                    f": ((n_modes == {default_n_modes} && mode >= 0 && mode < {default_n_modes}) "
                    f"? {load_cast(f'{dn}_lit[(size_t)mode]')} : {wrap('Inner(0.0)')});")
            else:
                lines.append(
                    f"  [[maybe_unused]] const {T} {dn} = (derived != nullptr) "
                    f"? {load_cast(f'derived[off_{dn}]')} "
                    f": {load_cast(f'{dn}_lit[0]')};")
        for ci, cv in enumerate(cvars):
            lines.append(f"  [[maybe_unused]] {T} {cv} = {wrap('Inner(0.0)')};")
            lines.append(
                f"  for (int jj = 0; jj < n_modes; ++jj) "
                f"{cv} += {load_cast(f'carr[(size_t){ci} * (size_t)n_node * sw + (size_t)node * sw + (size_t)jj]')};")
            if ci in lc_add_cvar:
                lc_c = translate(lc_add_cvar[ci], known, ctx, helper_names,
                                 allow_mode=is_combined, precision=precision,
                                 helper_map=helper_map, ad_mode=True,
                                 ad_scalar_ty="Inner")
                lines.append(f"  {cv} += {lc_c};")
        for op_name, op_mat, op_svar in dm_ops:
            sv_idx = svars.index(op_svar)
            lines.append(f"  [[maybe_unused]] {T} {op_name} = {wrap('Inner(0.0)')};")
            lines.append("  for (int jj = 0; jj < n_modes; ++jj) {")
            lines.append(
                f"    const {T} _mval = (derived != nullptr) "
                f"? {load_cast(f'derived[off_{op_mat} + (size_t)jj * (size_t)n_modes + (size_t)mode]')} "
                f": ((n_modes == {default_n_modes} && jj >= 0 && jj < {default_n_modes} && mode >= 0 && mode < {default_n_modes}) "
                f"? {load_cast(f'{op_mat}_lit[(size_t)jj * (size_t){default_n_modes} + (size_t)mode]')} : {wrap('Inner(0.0)')});")
            lines.append(
                f"    {op_name} += _mval * "
                f"{load_cast(f'xarr[(size_t){sv_idx} * (size_t)n_node * sw + (size_t)node * sw + (size_t)jj]')};")
            lines.append("  }")
    else:
        for ci, cv in enumerate(cvars):
            elem = f"carr[(size_t){ci} * (size_t)n_node * sw + nb]"
            rhs = load_cast(elem)
            if ci in lc_add_cvar:
                lc_c = translate(lc_add_cvar[ci], known, ctx, helper_names,
                                 allow_mode=is_combined, precision=precision,
                                 helper_map=helper_map, ad_mode=True,
                                 ad_scalar_ty="Inner")
                rhs = f"({rhs} + {lc_c})"
            lines.append(f"  [[maybe_unused]] const {T} {cv} = {rhs};")

    if not is_hopfield:
        for iname, code in translated_inter:
            lines.append(f"  [[maybe_unused]] const {T} {iname} = {wrap(code)};")

        for si, (sv, code) in enumerate(translated_dx):
            if use_complex:
                val_expr = f"tvb::ad::tvb_cast_scalar<Scalar>(tvb::ad::tvb_ad_real({code}))"
            else:
                val_expr = f"tvb::ad::tvb_cast_scalar<Scalar>({code})"
            lines.append(
                f"  dxarr[(size_t){si} * (size_t)n_node * sw + nb] = {val_expr};")
            if lc_post_sin_svar == sv:
                lines.append("  if (lc != nullptr) {")
                lines.append(
                    f"    dxarr[(size_t){si} * (size_t)n_node * sw + nb] += "
                    f"tvb::ad::tvb_cast_scalar<Scalar>(tvb::ad::tvb_ad_sin(lc_0));")
                lines.append("  }")

    lines.append("}")
    return "\n".join(lines)


def _emit_model(mid, model, fns):
    """Emit one per-model dfun kernel, named ``dfun_gen_<mid>``, for ``model``.

    Backwards-compatible wrapper around :func:`_emit_model_kernel`: emits the
    ``namespace tvb::gen`` templated kernel plus the ``static void
    dfun_gen_<mid>`` dispatch trampoline used by ``models_gen.cpp``.

    Returns ``(code, n_parm, n_cvar, n_svar, parm_names)``.
    """
    del fns  # helpers live inside namespace tvb::gen and are per-model scoped
    name = type(model).__name__
    safe_name = _safe_ident(name)
    kernel_code, n_parm, n_cvar, n_svar, parm_names, _prec = _emit_model_kernel(
        name, model)
    fn_name = f"dfun_gen_{mid}"
    wrapper = f"""
static void {fn_name}(float *__restrict dxarr,
                      const float *__restrict xarr,
                      int node, int mode, int n_node, int n_modes,
                      const float *__restrict carr,
                      const float *__restrict parr, int n_parm, int Wn) {{
  switch (Wn) {{
    case 1:
      tvb::gen::dfun_{safe_name}_w<1>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, nullptr, nullptr);
      return;
    case 4:
      tvb::gen::dfun_{safe_name}_w<4>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, nullptr, nullptr);
      return;
    case 8:
      tvb::gen::dfun_{safe_name}_w<8>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, nullptr, nullptr);
      return;
    case 16:
      tvb::gen::dfun_{safe_name}_w<16>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, nullptr, nullptr);
      return;
    default:
      tvb::gen::dfun_{safe_name}_impl<0>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, Wn, nullptr, nullptr);
      return;
  }}
}}
"""
    block = f"namespace tvb::gen {{\n{kernel_code}\n}}  // namespace tvb::gen\n{wrapper}"
    return block, n_parm, n_cvar, n_svar, parm_names


def _emit_all_models(models: dict = None, strict: bool = False,
                     start_id: int = _FIRST_MODEL_ID,
                     only_supported: bool = False):
    """Internal helper: discover/emit all models once, returning
    ``(emitted_records, meta)`` where each record is
    ``(mid, name, safe_name, kernel_code, meta_entry)``."""
    if start_id < _FIRST_MODEL_ID:
        raise ValueError(f"start_id {start_id} < {_FIRST_MODEL_ID} "
                         f"(the hand-written kernel range)")

    failures = []
    if models is None:
        models, failures = _collect_models(only_supported=only_supported)

    records = []
    meta = {}
    mid = start_id
    for name, model in sorted(models.items()):
        try:
            kernel_code, n_parm, n_cvar, n_svar, parm_names, precision = (
                _emit_model_kernel(name, model))
            entry = _build_model_meta_entry(
                mid, name, model, n_parm, n_cvar, n_svar, parm_names, precision)
        except Exception as exc:
            if strict:
                failures.append((f"{type(model).__module__}.{name}", "emit",
                                 _exc_text(exc)))
            continue
        records.append((mid, name, _safe_ident(name), kernel_code, entry))
        meta[name] = entry
        mid += 1

    if strict and failures:
        raise DfunGenerationError(_failure_report(failures))
    return records, meta


def emit_kernels_header(models: dict = None, start_id: int = _FIRST_MODEL_ID,
                        strict: bool = False, only_supported: bool = False):
    """Emit ``models_kernels_gen.hpp`` (Layer 3 header-only ``template <int W>``
    SIMD kernels and ``dfun_gen_dispatch<W>`` in ``namespace tvb::gen`` plus
    ``template <typename Scalar>`` AD kernels in ``namespace tvb::gen::ad``).

    Returns ``(header_text, meta)``.
    """
    if models is None:
        models_discovered, failures = _collect_models(
            only_supported=only_supported)
        if strict and failures:
            raise DfunGenerationError(_failure_report(failures))
        models = models_discovered

    records, meta = _emit_all_models(
        models=models, strict=strict, start_id=start_id,
        only_supported=only_supported)

    parts = [_KERNELS_HEADER_PRELUDE, "namespace tvb::gen {\n"]
    for _mid, _name, _safe_name, kernel_code, _entry in records:
        parts.append(kernel_code)
        parts.append("")

    # Direct switch-based templated dispatcher
    cases = []
    for mid, _name, safe_name, _kernel_code, _entry in records:
        cases.append(
            f"    case {mid}: "
            f"dfun_{safe_name}_w<W>(dx, x, node, mode, n_node, n_modes, c, p, n_parm, derived, lc); "
            f"return 1;")
    cases_body = "\n".join(cases)
    parts.append(f"""template <int W>
static inline int dfun_gen_dispatch(
    int model_id, float *dx, const float *x,
    int node, int mode, int n_node, int n_modes,
    const float *c, const float *p, int n_parm,
    const float *derived = nullptr, const float *lc = nullptr) {{
  switch (model_id) {{
{cases_body}
    default:
      return 0;
  }}
}}

}}  // namespace tvb::gen
""")

    # Templated forward-mode AD kernels (active when src/tvb_dual.hpp is included first)
    parts.append("#ifdef TVB_HAS_DUAL_HPP")
    parts.append("namespace tvb::gen::ad {\n")
    for _mid, name, _safe_name, _kernel_code, _entry in records:
        parts.append(_emit_model_ad_kernel(name, models[name]))
        parts.append("")

    ad_cases = []
    for mid, _name, safe_name, _kernel_code, _entry in records:
        ad_cases.append(
            f"    case {mid}: "
            f"dfun_{safe_name}_ad<Scalar>(dx, x, node, mode, n_node, n_modes, c, p, n_parm, derived, lc); "
            f"return 1;")
    ad_cases_body = "\n".join(ad_cases)
    parts.append(f"""template <typename Scalar>
static inline int dfun_gen_ad_dispatch(
    int model_id, Scalar *dx, const Scalar *x,
    int node, int mode, int n_node, int n_modes,
    const Scalar *c, const Scalar *p, int n_parm,
    const Scalar *derived = nullptr, const Scalar *lc = nullptr) {{
  switch (model_id) {{
{ad_cases_body}
    default:
      return 0;
  }}
}}

}}  // namespace tvb::gen::ad
#endif  // TVB_HAS_DUAL_HPP
""")
    return "\n".join(parts), meta


def _fmt_f32_lit(val: float) -> str:
    fv = float(val)
    if math.isnan(fv):
        return "std::numeric_limits<float>::quiet_NaN()"
    if math.isinf(fv):
        return ("std::numeric_limits<float>::infinity()"
                if fv > 0.0 else "-std::numeric_limits<float>::infinity()")
    with np.errstate(over="ignore"):
        fv32 = float(np.float32(fv))
    if math.isinf(fv32):
        return ("std::numeric_limits<float>::infinity()"
                if fv32 > 0.0 else "-std::numeric_limits<float>::infinity()")
    s = f"{fv32:.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _emit_str_meta_array(array_defs: list, arr_name: str, items: list) -> None:
    if items:
        vals = ", ".join(json.dumps(str(v)) for v in items)
        array_defs.append(f"static const char *const {arr_name}[] = {{{vals}}};")
    else:
        array_defs.append(f"static const char *const {arr_name}[] = {{nullptr}};")


def _emit_int_meta_array(array_defs: list, arr_name: str, items: list) -> None:
    if items:
        vals = ", ".join(str(int(v)) for v in items)
        array_defs.append(f"static const int {arr_name}[] = {{{vals}}};")
    else:
        array_defs.append(f"static const int {arr_name}[] = {{-1}};")


def _emit_sv_meta_arrays(array_defs: list, mid: int, m: dict) -> tuple:
    rlo_arr = f"_tvb_meta_sv_range_lo_{mid}"
    rhi_arr = f"_tvb_meta_sv_range_hi_{mid}"
    blo_arr = f"_tvb_meta_sv_bound_lo_{mid}"
    bhi_arr = f"_tvb_meta_sv_bound_hi_{mid}"
    svm_arr = f"_tvb_meta_sv_mask_{mid}"
    if not m["svar_names"]:
        return ("nullptr", "nullptr", "nullptr", "nullptr", "nullptr")
    array_defs.extend([
        f"static const float {rlo_arr}[] = {{{', '.join(_fmt_f32_lit(v) for v in m['sv_range_lo'])}}};",
        f"static const float {rhi_arr}[] = {{{', '.join(_fmt_f32_lit(v) for v in m['sv_range_hi'])}}};",
        f"static const float {blo_arr}[] = {{{', '.join(_fmt_f32_lit(v) for v in m['sv_bound_lo'])}}};",
        f"static const float {bhi_arr}[] = {{{', '.join(_fmt_f32_lit(v) for v in m['sv_bound_hi'])}}};",
        f"static const uint8_t {svm_arr}[] = {{{', '.join(str(int(v)) for v in m['state_variable_mask'])}}};",
    ])
    return (rlo_arr, rhi_arr, blo_arr, bhi_arr, svm_arr)


def _emit_lc_meta_arrays(array_defs: list, mid: int, lc_srcs: list) -> tuple:
    lck_arr = f"_tvb_meta_lc_kind_{mid}"
    lca_arr = f"_tvb_meta_lc_sva_{mid}"
    lcb_arr = f"_tvb_meta_lc_svb_{mid}"
    if not lc_srcs:
        return ("nullptr", "nullptr", "nullptr")
    array_defs.extend([
        f"static const int {lck_arr}[] = {{{', '.join(str(int(t[0])) for t in lc_srcs)}}};",
        f"static const int {lca_arr}[] = {{{', '.join(str(int(t[1])) for t in lc_srcs)}}};",
        f"static const int {lcb_arr}[] = {{{', '.join(str(int(t[2])) for t in lc_srcs)}}};",
    ])
    return (lck_arr, lca_arr, lcb_arr)


def _emit_model_meta_row(mid: int, name: str, m: dict, array_defs: list) -> str:
    p_arr = f"_tvb_meta_parm_names_{mid}"
    _emit_str_meta_array(array_defs, p_arr, m["parm_names"])

    s_arr = f"_tvb_meta_svar_names_{mid}"
    _emit_str_meta_array(array_defs, s_arr, m["svar_names"])

    c_arr = f"_tvb_meta_cvar_idx_{mid}"
    c_idx = m["cvar_indices"]
    _emit_int_meta_array(array_defs, c_arr, c_idx)

    st_arr = f"_tvb_meta_stvar_idx_{mid}"
    st_idx = m["stvar_indices"]
    _emit_int_meta_array(array_defs, st_arr, st_idx)

    dp_arr = f"_tvb_meta_default_params_{mid}"
    if m["default_params"]:
        dp_vals = ", ".join(_fmt_f32_lit(v) for v in m["default_params"])
        array_defs.append(f"static const float {dp_arr}[] = {{{dp_vals}}};")
    else:
        dp_arr = "nullptr"

    rlo_arr, rhi_arr, blo_arr, bhi_arr, svm_arr = _emit_sv_meta_arrays(array_defs, mid, m)

    dpm_arr = f"_tvb_meta_disc_parm_mask_{mid}"
    if m["discrete_param_mask"]:
        array_defs.append(f"static const uint8_t {dpm_arr}[] = {{{', '.join(str(int(v)) for v in m['discrete_param_mask'])}}};")
    else:
        dpm_arr = "nullptr"

    lc_srcs = m["lc_sources"]
    lck_arr, lca_arr, lcb_arr = _emit_lc_meta_arrays(array_defs, mid, lc_srcs)

    return "  {%d, %s, %d, %d, %d, %d, %s, %s, %s, %d, %s, %d, %d, %d, %s, %s, %d, %d, %d, %d, %d, %s, %s, %s, %s, %s, %s, %s, %d, %s, %s, %s}," % (
        mid, json.dumps(name), m["n_svar"], m["n_cvar"],
        m["n_parm"], m["n_modes"], p_arr, s_arr,
        c_arr, len(c_idx), st_arr, len(st_idx),
        m["derived_size"], m["n_lc_channels"],
        json.dumps(str(m["signature"])),
        json.dumps(str(m["kernel_def_fingerprint"])),
        int(m["derived_kind"]),
        int(m["codim3_arc_kind"]),
        int(m["substep_policy"]),
        int(m["default_compensated_f32"]),
        int(m["uses_mode_coupling"]),
        dp_arr, rlo_arr, rhi_arr, blo_arr, bhi_arr,
        svm_arr, dpm_arr,
        len(lc_srcs), lck_arr, lca_arr, lcb_arr,
    )


def emit_meta_cpp(models: dict = None, start_id: int = _FIRST_MODEL_ID,
                  strict: bool = False, only_supported: bool = False):
    """Emit ``models_meta_gen.cpp`` (Layer 0 metadata table compiled once).

    Exposes ``tvb::gen::builtin_model_metas()`` plus ``extern "C"`` accessors
    ``tvb_gen_model_meta_count()`` and ``tvb_gen_model_meta_at(int idx)`` over
    ``tvb_gen_model_meta`` records containing ``mid``, ``name``, ``n_svar``,
    ``n_cvar``, ``n_parm``, ``n_modes``, ``parm_names``, ``svar_names``,
    ``cvar_indices``, ``stvar_indices``, ``derived_size``, ``n_lc_channels``,
    ``signature``, ``kernel_def_fingerprint``, capability traits, defaults,
    ranges/boundaries, masks, and local coupling source terms.

    Returns ``(cpp_text, meta)``.
    """
    records, meta = _emit_all_models(
        models=models, strict=strict, start_id=start_id,
        only_supported=only_supported)

    array_defs = []
    rows = [_emit_model_meta_row(mid, name, m, array_defs) for mid, name, _safe_name, _kernel_code, m in records]

    if not rows:
        rows.append(
            "  {0, nullptr, 0, 0, 0, 0, nullptr, nullptr, nullptr, 0, nullptr, 0, 0, 0, nullptr, nullptr, 0, 0, 0, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr},"
        )

    arrays_block = "\n".join(array_defs)
    rows_block = "\n".join(rows)
    n_metas = len(records)

    src = f"""{_GENERATED_BANNER}
// Layer 0 generated model metadata table (compiled once).

#include <cstdint>
#include <limits>

#if defined(TVB_HAVE_BUILTIN_GEN) || defined(_MSC_VER) || defined(__CYGWIN__)
#define TVB_GEN_META_EXPORT
#else
#define TVB_GEN_META_EXPORT __attribute__((visibility("default")))
#endif

#ifndef TVB_GEN_MODEL_META_DEFINED
#define TVB_GEN_MODEL_META_DEFINED
extern "C" {{
struct tvb_gen_model_meta {{
  int mid;
  const char *name;
  int n_svar;
  int n_cvar;
  int n_parm;
  int n_modes;
  const char *const *parm_names;
  const char *const *svar_names;
  const int *cvar_indices;
  int n_cvar_indices;
  const int *stvar_indices;
  int n_stvar_indices;
  int derived_size;
  int n_lc_channels;
  const char *signature;
  const char *kernel_def_fingerprint;
  int derived_kind;
  int codim3_arc_kind;
  int substep_policy;
  int default_compensated_f32;
  int uses_mode_coupling;
  const float *default_params;
  const float *sv_range_lo;
  const float *sv_range_hi;
  const float *sv_bound_lo;
  const float *sv_bound_hi;
  const uint8_t *state_variable_mask;
  const uint8_t *discrete_param_mask;
  int n_lc_sources;
  const int *lc_source_kinds;
  const int *lc_source_svar_a;
  const int *lc_source_svar_b;
}};
}}
#endif

{arrays_block}

static const tvb_gen_model_meta _tvb_gen_model_metas[] = {{
{rows_block}
}};

static constexpr int kNumGenModelMetas = {n_metas};

namespace tvb::gen {{

struct ModelMetaView {{
  const tvb_gen_model_meta *data;
  int count;
}};

TVB_GEN_META_EXPORT ModelMetaView builtin_model_metas() {{
  return {{_tvb_gen_model_metas, kNumGenModelMetas}};
}}

}}  // namespace tvb::gen

extern "C" {{

TVB_GEN_META_EXPORT int tvb_gen_model_meta_count(void) {{
  return kNumGenModelMetas;
}}

TVB_GEN_META_EXPORT const tvb_gen_model_meta *tvb_gen_model_meta_at(int idx) {{
  if (idx < 0 || idx >= kNumGenModelMetas) return nullptr;
  return &_tvb_gen_model_metas[idx];
}}

}}  // extern "C"
"""
    return src, meta


def emit_sources(models: dict = None, strict: bool = False,
                 entry_name: str = "tvb_generic_dfun",
                 start_id: int = _FIRST_MODEL_ID,
                 only_supported: bool = False):
    """Emit the expression-driven dfun C++ source plus its model metadata.

    Pure code emission: nothing is written to disk and nothing is compiled.
    Returns ``(source_text, meta)`` where ``meta`` maps model class name to
    ``dict(mid, n_parm, n_cvar, n_svar, parm_names, signature, ...)``.
    Uses the same Layer 3 ``template <int W>`` kernels in ``namespace tvb::gen``
    as :func:`emit_kernels_header`, wrapped with ``extern "C"`` entry points
    and ``tvb_gen_entry`` metadata rows for full ABI backwards compatibility.
    """
    if not entry_name.isidentifier():
        raise ValueError(f"invalid entry symbol name {entry_name!r}")
    if start_id < _FIRST_MODEL_ID:
        # ids below _FIRST_MODEL_ID are the hand-written kernels' range in
        # src/nb_ir.cpp; a generated kernel there would never be dispatched
        raise ValueError(f"start_id {start_id} < {_FIRST_MODEL_ID} "
                         f"(the hand-written kernel range)")

    records, meta = _emit_all_models(
        models=models, strict=strict, start_id=start_id,
        only_supported=only_supported)

    # Emit namespace tvb::gen kernels once, then C trampolines dfun_gen_<mid>
    kernel_blocks = []
    wrapper_blocks = []
    for mid, _name, safe_name, kernel_code, _entry in records:
        kernel_blocks.append(kernel_code)
        wrapper_blocks.append(
            f"static void dfun_gen_{mid}(float *__restrict dxarr,\n"
            f"                           const float *__restrict xarr,\n"
            f"                           int node, int mode, int n_node, int n_modes,\n"
            f"                           const float *__restrict carr,\n"
            f"                           const float *__restrict parr, int n_parm, int Wn) {{\n"
            f"  switch (Wn) {{\n"
            f"    case 1:\n"
            f"      tvb::gen::dfun_{safe_name}_w<1>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, nullptr, nullptr);\n"
            f"      return;\n"
            f"    case 4:\n"
            f"      tvb::gen::dfun_{safe_name}_w<4>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, nullptr, nullptr);\n"
            f"      return;\n"
            f"    case 8:\n"
            f"      tvb::gen::dfun_{safe_name}_w<8>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, nullptr, nullptr);\n"
            f"      return;\n"
            f"    case 16:\n"
            f"      tvb::gen::dfun_{safe_name}_w<16>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, nullptr, nullptr);\n"
            f"      return;\n"
            f"    default:\n"
            f"      tvb::gen::dfun_{safe_name}_impl<0>(dxarr, xarr, node, mode, n_node, n_modes, carr, parr, n_parm, Wn, nullptr, nullptr);\n"
            f"      return;\n"
            f"  }}\n"
            f"}}"
        )

    # Dispatch table slots, one per id from _FIRST_MODEL_ID.  Slots below
    # start_id are nullptr: this TU has no kernel for those ids (another table
    # owns them) and the entry's nullptr check returns 0 so the id falls
    # through to that owner rather than here.
    entries = ["  nullptr,"] * (start_id - _FIRST_MODEL_ID)
    entries.extend(f"  dfun_gen_{m['mid']}," for m in meta.values())
    n_slots = len(entries)
    if not entries:
        # nothing emitted: keep the array non-empty (C++ forbids a zero-sized
        # array); the bounds check below makes the entry unreachable
        entries = ["  nullptr,"]
        n_slots = 1
    table = "\n".join(entries)

    # Metadata table rows, built from the same ``meta`` dict returned to
    # Python callers (sorted by id, i.e. emission order) so the C++ view and
    # the Python view of the model set are the same data.
    name_arrays = []
    rows = []
    for name, m in sorted(meta.items(), key=lambda kv: kv[1]["mid"]):
        arr = f"_tvb_parm_names_{m['mid']}"
        if m["parm_names"]:
            name_arrays.append("static const char *const %s[] = {%s};" % (
                arr, ", ".join(json.dumps(str(p)) for p in m["parm_names"])))
        else:
            # a parameter-less model still needs a non-empty array; the row's
            # n_parm == 0 keeps it unread
            name_arrays.append(
                f"static const char *const {arr}[] = {{nullptr}};")
        rows.append('  {"%s", %d, %d, %d, %d, %s, %s},' % (
            name, m["mid"], m["n_parm"], m["n_cvar"], m["n_svar"], arr,
            json.dumps(str(m["kernel_def_fingerprint"]))))
    if not rows:
        rows.append("  {nullptr, 0, 0, 0, 0, nullptr, nullptr},")

    src = [_GENERATED_BANNER, _PRELUDE, "namespace tvb::gen {\n"]
    src.extend(kernel_blocks)
    src.append("\n}  // namespace tvb::gen\n")
    src.append('extern "C" {\n')
    src.extend(wrapper_blocks)
    src.append("""
typedef void (*dfun_fn_t)(float*, const float*, int, int, int, int,
                          const float*, const float*, int, int);

static dfun_fn_t _dfuns[] = {
""")
    src.append(table)
    src.append("};\n")
    src.append("/* _dfuns slots == id - _FIRST_MODEL_ID; N_GEN_DFUNS is the slot "
               "count (gap-padded), N_GEN_MODELS the number of kernels. */\n")
    src.append(f"#define N_GEN_DFUNS {n_slots}\n")
    src.append(f"#define N_GEN_MODELS {len(meta)}\n")
    src.extend(name_arrays)
    src.append("""
/* One row per generated model: the C++ mirror of the metadata dict dfungen
 * hands to Python.  ``parm_names`` has ``n_parm`` entries in the order the
 * kernel indexes ``parr`` with; ``signature`` is the canonical sha256 of the
 * dfun definition the kernel was generated from (dfungen's
 * ``kernel_def_fingerprint``), so a host can reject a same-named class whose
 * equations differ without rejecting non-default runtime parameters/derived
 * matrices.  src/nb_ir.cpp redeclares this struct; the two definitions must stay
 * identical. */
typedef struct tvb_gen_entry {
  const char *name;               /* model class name */
  int mid;                        /* model id (>= 100) */
  int n_parm, n_cvar, n_svar;     /* buffer shapes the kernel expects */
  const char *const *parm_names;  /* parr packing order */
  const char *signature;          /* dfun fingerprint (kernel_def_fingerprint) */
} tvb_gen_entry;

static const tvb_gen_entry _tvb_gen[] = {
""")
    src.append("\n".join(rows))
    src.append("};\n")
    src.append(f"""
/* Dispatch entry.  Returns 1 when ``model_id`` is in this table (and the
 * kernel ran), 0 when the id is unknown or lands on a gap-padded slot, so a
 * host dispatcher can fall back to another dfun source instead of silently
 * doing nothing or calling a null pointer. */
extern "C" TVB_GEN_EXPORT int {entry_name}(int model_id, float *dx,
                                           const float *x, int node, int mode,
                                           int n_node, int n_modes,
                                           const float *c, const float *p,
                                           int n_parm, int Wn) {{
  int idx = model_id - {_FIRST_MODEL_ID};
  if (idx < 0 || idx >= N_GEN_DFUNS) return 0;
  dfun_fn_t fn = _dfuns[idx];
  if (fn == nullptr) return 0;
  fn(dx, x, node, mode, n_node, n_modes, c, p, n_parm, Wn);
  return 1;
}}

/* Metadata accessors for _tvb_gen, for idx in [0, N_GEN_MODELS).  Unlike
 * _dfuns, _tvb_gen is compact: one row per emitted model, sorted by mid, so
 * its index is NOT an id offset when start_id > {_FIRST_MODEL_ID}; take
 * ``mid`` from the row itself. */
extern "C" TVB_GEN_EXPORT int tvb_abi_version(void) {{
  return 1;
}}

extern "C" TVB_GEN_EXPORT int tvb_builtin_count(void) {{
  return N_GEN_MODELS;
}}

extern "C" TVB_GEN_EXPORT const tvb_gen_entry *tvb_builtin_entry(int idx) {{
  if (idx < 0 || idx >= N_GEN_MODELS) return nullptr;
  return &_tvb_gen[idx];
}}

}}  // extern "C"
""")
    return "\n".join(src), meta


def _fmt_wgsl_float(value) -> str:
    """Format a Python numeric constant as a WGSL f32 literal or helper call."""
    v = float(value)
    if math.isnan(v):
        return "f32_nan()"
    if math.isinf(v):
        return "f32_pos_inf()" if v > 0 else "f32_neg_inf()"
    f32 = float(np.float32(v))
    if math.isinf(f32):
        return "f32_pos_inf()" if f32 > 0 else "f32_neg_inf()"
    s = repr(f32)
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _fmt_wgsl_fp64(value) -> str:
    """Format a Python numeric constant as a WGSL ``vec2<f32>(hi, lo)`` literal."""
    v = float(value)
    if math.isnan(v):
        return "fp64_nan()"
    if math.isinf(v):
        return "fp64_pos_inf()" if v > 0 else "fp64_neg(fp64_pos_inf())"
    hi_f = float(np.float32(v))
    if math.isinf(hi_f):
        return "fp64_pos_inf()" if hi_f > 0 else "fp64_neg(fp64_pos_inf())"
    lo_f = float(np.float32(v - hi_f))
    hi_s = f"{hi_f:.9g}"
    if "." not in hi_s and "e" not in hi_s and "E" not in hi_s:
        hi_s += ".0"
    lo_s = f"{lo_f:.9g}"
    if "." not in lo_s and "e" not in lo_s and "E" not in lo_s:
        lo_s += ".0"
    return f"vec2<f32>({hi_s}, {lo_s})"


_WGSL_FN_FLOAT = {
    "abs": "abs",
    "acos": "acos",
    "arccos": "acos",
    "arcsin": "asin",
    "arctan": "atan",
    "arctan2": "atan2",
    "asin": "asin",
    "atan": "atan",
    "atan2": "atan2",
    "cbrt": "tvb_cbrt_f",
    "ceil": "ceil",
    "cos": "cos",
    "cosh": "cosh",
    "erf": "tvb_erf_f",
    "erfc": "tvb_erfc_f",
    "exp": "exp",
    "expm1": "tvb_expm1_f",
    "fabs": "abs",
    "floor": "floor",
    "hypot": "tvb_hypot_f",
    "imag": "tvb_imag_f",
    "log": "log",
    "log10": "tvb_log10_f",
    "log1p": "tvb_log1p_f",
    "maximum": "tvb_fmax_f",
    "minimum": "tvb_fmin_f",
    "pow": "tvb_pow_f",
    "real": "tvb_real_f",
    "round": "round",
    "sign": "tvb_sign_f",
    "sin": "sin",
    "sinh": "sinh",
    "sqrt": "sqrt",
    "tan": "tan",
    "tanh": "tanh",
}

_WGSL_FN_FP64 = {
    "abs": "fp64_abs",
    "acos": "fp64_acos",
    "arccos": "fp64_acos",
    "arcsin": "fp64_asin",
    "arctan": "fp64_atan",
    "arctan2": "fp64_atan2",
    "asin": "fp64_asin",
    "atan": "fp64_atan",
    "atan2": "fp64_atan2",
    "cbrt": "fp64_cbrt",
    "ceil": "fp64_ceil",
    "cos": "fp64_cos",
    "cosh": "fp64_cosh",
    "erf": "fp64_erf",
    "erfc": "fp64_erfc",
    "exp": "fp64_exp",
    "expm1": "fp64_expm1",
    "fabs": "fp64_abs",
    "floor": "fp64_floor",
    "hypot": "fp64_hypot",
    "imag": "tvb_imag_d",
    "log": "fp64_log",
    "log10": "fp64_log10",
    "log1p": "fp64_log1p",
    "maximum": "fp64_fmax_nan_safe",
    "minimum": "fp64_fmin_nan_safe",
    "pow": "fp64_pow",
    "real": "tvb_real_d",
    "round": "fp64_roundeven",
    "sign": "fp64_sign",
    "sin": "fp64_sin",
    "sinh": "fp64_sinh",
    "sqrt": "fp64_sqrt",
    "tan": "fp64_tan",
    "tanh": "fp64_tanh",
}

_WGSL_FN_COMPLEX = {
    "abs": ("c_abs", "d"),
    "acos": ("c_acos", "c"),
    "arccos": ("c_acos", "c"),
    "arcsin": ("c_asin", "c"),
    "arctan": ("c_atan", "c"),
    "arctan2": ("c_atan2", "c"),
    "asin": ("c_asin", "c"),
    "atan": ("c_atan", "c"),
    "atan2": ("c_atan2", "c"),
    "cbrt": ("c_cbrt", "c"),
    "ceil": ("c_ceil", "c"),
    "cos": ("c_cos", "c"),
    "cosh": ("c_cosh", "c"),
    "erf": ("c_erf", "c"),
    "erfc": ("c_erfc", "c"),
    "exp": ("c_exp", "c"),
    "expm1": ("c_expm1", "c"),
    "fabs": ("c_abs", "d"),
    "floor": ("c_floor", "c"),
    "hypot": ("c_hypot", "c"),
    "imag": ("c_imag_val_c", "d"),
    "log": ("c_log", "c"),
    "log10": ("c_log10", "c"),
    "log1p": ("c_log1p", "c"),
    "maximum": ("c_fmax", "c"),
    "minimum": ("c_fmin", "c"),
    "pow": ("c_pow", "c"),
    "real": ("c_real_val_c", "d"),
    "sign": ("c_sign", "c"),
    "sin": ("c_sin", "c"),
    "sinh": ("c_sinh", "c"),
    "sqrt": ("c_sqrt", "c"),
    "tan": ("c_tan", "c"),
    "tanh": ("c_tanh", "c"),
}

_WGSL_POW_FN = {
    2: "sq",
    3: "cb",
    4: "p4",
    5: "p5",
    6: "p6",
    7: "p7",
    8: "p8",
    -1: "inv",
    -2: "inv_sq",
}


_WGSL_BRANCH_SENSITIVE_FNS = frozenset({
    "sqrt", "log", "log10", "log1p", "asin", "arcsin", "acos", "arccos", "acosh", "pow",
})


class Expr2Wgsl(ast.NodeVisitor):
    """AST -> WGSL translator matching :class:`Expr2Cpp` for float/fp64/complex."""

    def __init__(self, env: dict, precision: str, helpers=(), subst=None,
                 const_map=None, pos_log_ratio=False):
        self.env = env
        self.precision = precision
        self.helpers = set(helpers)
        self.subst = dict(subst or {})
        self.const_map = dict(const_map) if const_map else None
        self.pos_log_ratio = bool(pos_log_ratio)

    def _to_type(self, expr_and_tag, target_tag: str) -> str:
        s, t = expr_and_tag
        if t == target_tag:
            return s
        if self.precision == "float":
            if target_tag == "b":
                return f"tvb_bool_f({s})" if t == "f" else s
            if target_tag == "f":
                return f"select(0.0, 1.0, {s})" if t == "b" else s
            return s
        if target_tag == "b":
            if t == "d":
                return f"tvb_bool_d({s})"
            if t == "c":
                return f"c_bool({s})"
            return s
        if target_tag == "d":
            if t == "b":
                return f"fp64_sel({s}, FP64_ONE, FP64_ZERO)"
            if t == "c":
                return f"c_real_val_c({s})"
            return s
        if target_tag == "c":
            if t == "b":
                return f"c_real_only(fp64_sel({s}, FP64_ONE, FP64_ZERO))"
            if t == "d":
                return f"c_real_only({s})"
            return s
        raise ValueError(f"Unsupported type conversion {t} -> {target_tag}")

    def _base_tag(self) -> str:
        if self.precision == "float":
            return "f"
        if self.precision == "double":
            return "d"
        return "c"

    def visit_Constant(self, node):
        v = node.value
        if isinstance(v, bool):
            return ("true" if v else "false", "b")
        if self.precision == "float":
            if isinstance(v, complex):
                if not math.isclose(v.imag, 0.0, abs_tol=0.0):
                    raise DfunGenerationError(f"Expr2Wgsl: complex literal {v!r} unsupported in float precision")
                return (_fmt_wgsl_float(v.real), "f")
            return (_fmt_wgsl_float(v), "f")
        if isinstance(v, complex):
            return (f"c_make({_fmt_wgsl_fp64(v.real)}, {_fmt_wgsl_fp64(v.imag)})", "c")
        return (_fmt_wgsl_fp64(v), "d")

    def visit_Name(self, node):
        nid = node.id
        if nid == "True":
            return ("true", "b")
        if nid == "False":
            return ("false", "b")
        if nid in self.subst:
            return self.subst[nid]
        if nid in self.env:
            return self.env[nid]
        if nid == "pi":
            if self.precision == "float":
                return ("v_pi", "f")
            return ("v_pi", "d")
        raise DfunGenerationError(f"Expr2Wgsl: unknown identifier {nid!r}")

    def visit_Attribute(self, node):
        attr = node.attr
        if attr == "pi" and isinstance(node.value, ast.Name) and node.value.id in ("math", "np", "numpy"):
            return ("v_pi", "f" if self.precision == "float" else "d")
        if attr in ("real", "imag"):
            inner = self.visit(node.value)
            if self.precision == "float":
                return (inner[0] if attr == "real" else "0.0", "f")
            if self.precision == "double":
                s = self._to_type(inner, "d")
                return (s if attr == "real" else "FP64_ZERO", "d")
            s = inner[0]
            if inner[1] == "c":
                fn = "c_real_val_c" if attr == "real" else "c_imag_val_c"
                return (f"{fn}({s})", "d")
            sd = self._to_type(inner, "d")
            return (sd if attr == "real" else "FP64_ZERO", "d")
        raise DfunGenerationError(f"Expr2Wgsl: unsupported attribute .{attr}")

    def _const_fold(self, node):
        if self.precision != "float" or not self.const_map:
            return None
        return _try_eval_const_real(node, self.const_map, max_abs=_F32_MAX)

    def visit_UnaryOp(self, node):
        cval = self._const_fold(node)
        if cval is not None:
            return (_fmt_wgsl_float(cval), "f")
        op = self.visit(node.operand)
        if isinstance(node.op, ast.UAdd):
            return op
        if isinstance(node.op, ast.Not):
            return (f"!({self._to_type(op, 'b')})", "b")
        if isinstance(node.op, ast.USub):
            s, t = op
            if t == "b":
                if self.precision == "float":
                    return (f"(-(select(0.0, 1.0, {s})))", "f")
                return (f"fp64_neg(fp64_sel({s}, FP64_ONE, FP64_ZERO))", "d")
            if t == "f":
                return (f"(-({s}))", "f")
            if t == "d":
                return (f"fp64_neg({s})", "d")
            return (f"c_neg({s})", "c")
        raise DfunGenerationError(f"Expr2Wgsl: unsupported unary op {type(node.op).__name__}")

    def _emit_int_pow(self, base_expr, e_int: int):
        s, t = base_expr
        if e_int == 0:
            if t == "f":
                return ("1.0", "f")
            if t == "d":
                return ("FP64_ONE", "d")
            return ("c_real_only(FP64_ONE)", "c")
        if e_int == 1:
            return (s, t)
        if e_int in _WGSL_POW_FN:
            stem = _WGSL_POW_FN[e_int]
            return (f"tvb_{stem}_{t}({s})", t)
        return None

    def visit_BinOp(self, node):
        cval = self._const_fold(node)
        if cval is not None:
            return (_fmt_wgsl_float(cval), "f")
        if isinstance(node.op, ast.Div) and self.precision in ("float", "double"):
            exp_arg = _extract_one_plus_exp(node.right)
            if exp_arg is not None:
                earg = self.visit(exp_arg)
                tag = self._base_tag()
                u_s = self._to_type(earg, tag)
                if _is_const_one(node.left):
                    return (f"tvb_logistic_neg_{tag}({u_s})", tag)
                num_s = self._to_type(self.visit(node.left), tag)
                return (f"tvb_div_one_plus_exp_{tag}({num_s}, {u_s})", tag)

        if isinstance(node.op, ast.Sub) and _is_const_one(node.left):
            exp_arg = _extract_exp_arg(node.right)
            if exp_arg is not None:
                earg = self.visit(exp_arg)
                if self.precision == "float":
                    return (f"(-tvb_expm1_f({self._to_type(earg, 'f')}))", "f")
                if earg[1] == "c":
                    return (f"c_neg(c_expm1({earg[0]}))", "c")
                return (f"fp64_neg(fp64_expm1({self._to_type(earg, 'd')}))", "d")

        if isinstance(node.op, ast.Sub) and self.precision in ("float", "double"):
            log_a = _extract_log_arg(node.left)
            log_b = _extract_log_arg(node.right)
            if log_a is not None and log_b is not None:
                tag = self._base_tag()
                a_s = self._to_type(self.visit(log_a), tag)
                b_s = self._to_type(self.visit(log_b), tag)
                fn = "tvb_pos_log_ratio" if self.pos_log_ratio else "tvb_log_ratio"
                return (f"{fn}_{tag}({a_s}, {b_s})", tag)

        if isinstance(node.op, ast.Pow):
            lhs = self.visit(node.left)
            if lhs[1] == "b":
                lhs = (self._to_type(lhs, "f" if self.precision == "float" else "d"),
                       "f" if self.precision == "float" else "d")
            e_int = _const_int_exponent(node.right)
            if e_int is not None:
                fast = self._emit_int_pow(lhs, e_int)
                if fast is not None:
                    return fast
            if (
                isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, float)
                and math.isclose(node.right.value, 0.5, rel_tol=0.0, abs_tol=0.0)
            ):
                if lhs[1] == "f":
                    return (f"sqrt({lhs[0]})", "f")
                if lhs[1] == "d" and self.precision != "complex":
                    return (f"fp64_sqrt({lhs[0]})", "d")
                return (f"c_sqrt({self._to_type(lhs, 'c')})", "c")
            rhs = self.visit(node.right)
            if self.precision == "float":
                return (f"tvb_pow_f({lhs[0]}, {self._to_type(rhs, 'f')})", "f")
            if (self.precision != "complex" or e_int is not None) and lhs[1] == "d" and rhs[1] != "c":
                return (f"fp64_pow({lhs[0]}, {self._to_type(rhs, 'd')})", "d")
            lhs_c = self._to_type(lhs, "c")
            if rhs[1] != "c":
                return (f"c_pow_real({lhs_c}, {self._to_type(rhs, 'd')})", "c")
            return (f"c_pow({lhs_c}, {rhs[0]})", "c")

        lhs = self.visit(node.left)
        rhs = self.visit(node.right)
        if self.precision == "float":
            ls = self._to_type(lhs, "f")
            rs = self._to_type(rhs, "f")
            if isinstance(node.op, ast.Add):
                return (f"(({ls}) + ({rs}))", "f")
            if isinstance(node.op, ast.Sub):
                return (f"(({ls}) - ({rs}))", "f")
            if isinstance(node.op, ast.Mult):
                return (f"(({ls}) * ({rs}))", "f")
            if isinstance(node.op, ast.Div):
                return (f"(({ls}) / ({rs}))", "f")
            if isinstance(node.op, ast.Mod):
                return (f"tvb_py_mod_f({ls}, {rs})", "f")
            if isinstance(node.op, ast.FloorDiv):
                return (f"tvb_py_floordiv_f({ls}, {rs})", "f")
        else:
            out_t = "c" if ("c" in (lhs[1], rhs[1])) else "d"
            ls = self._to_type(lhs, out_t)
            rs = self._to_type(rhs, out_t)
            prefix = "c_" if out_t == "c" else "fp64_"
            if isinstance(node.op, ast.Add):
                return (f"{prefix}add({ls}, {rs})", out_t)
            if isinstance(node.op, ast.Sub):
                return (f"{prefix}sub({ls}, {rs})", out_t)
            if isinstance(node.op, ast.Mult):
                return (f"{prefix}mul({ls}, {rs})", out_t)
            if isinstance(node.op, ast.Div):
                return (f"{prefix}div({ls}, {rs})", out_t)
            if isinstance(node.op, ast.Mod):
                fn = "c_py_mod" if out_t == "c" else "tvb_py_mod_d"
                return (f"{fn}({ls}, {rs})", out_t)
            if isinstance(node.op, ast.FloorDiv):
                fn = "c_py_floordiv" if out_t == "c" else "tvb_py_floordiv_d"
                return (f"{fn}({ls}, {rs})", out_t)
        raise DfunGenerationError(f"Expr2Wgsl: unsupported BinOp {type(node.op).__name__}")

    def visit_Compare(self, node):
        cur = self.visit(node.left)
        parts = []
        rtag = "f" if self.precision == "float" else "d"
        for op, cmp_node in zip(node.ops, node.comparators):
            nxt = self.visit(cmp_node)
            ls = self._to_type(cur, rtag)
            rs = self._to_type(nxt, rtag)
            if rtag == "f":
                sym = {
                    ast.Lt: "<",
                    ast.LtE: "<=",
                    ast.Gt: ">",
                    ast.GtE: ">=",
                    ast.Eq: "==",
                    ast.NotEq: "!=",
                }.get(type(op))
                if sym is None:
                    raise DfunGenerationError(f"Expr2Wgsl: unsupported Compare {type(op).__name__}")
                parts.append(f"(({ls}) {sym} ({rs}))")
            else:
                fn = {
                    ast.Lt: "fp64_lt",
                    ast.LtE: "fp64_le",
                    ast.Gt: "fp64_gt",
                    ast.GtE: "fp64_ge",
                    ast.Eq: "fp64_eq",
                    ast.NotEq: "fp64_ne",
                }.get(type(op))
                if fn is None:
                    raise DfunGenerationError(f"Expr2Wgsl: unsupported Compare {type(op).__name__}")
                parts.append(f"{fn}({ls}, {rs})")
            cur = nxt
        if len(parts) == 1:
            return (parts[0], "b")
        return ("(" + " && ".join(parts) + ")", "b")

    def visit_BoolOp(self, node):
        joiner = " && " if isinstance(node.op, ast.And) else " || "
        return ("(" + joiner.join(self._to_type(self.visit(v), "b") for v in node.values) + ")", "b")

    def _emit_if(self, cond_e, body_e, orelse_e):
        cond_b = self._to_type(cond_e, "b")
        if self.precision == "float":
            bs = self._to_type(body_e, "f")
            es = self._to_type(orelse_e, "f")
            return (f"select({es}, {bs}, {cond_b})", "f")
        out_t = "c" if ("c" in (body_e[1], orelse_e[1])) else "d"
        if out_t == "d":
            bs = self._to_type(body_e, "d")
            es = self._to_type(orelse_e, "d")
            return (f"fp64_sel({cond_b}, {bs}, {es})", "d")
        bt = "c" if body_e[1] == "c" else "d"
        et = "c" if orelse_e[1] == "c" else "d"
        bs = self._to_type(body_e, bt)
        es = self._to_type(orelse_e, et)
        return (f"c_sel_{bt}{et}({cond_b}, {bs}, {es})", "c")

    def visit_IfExp(self, node):
        return self._emit_if(self.visit(node.test), self.visit(node.body), self.visit(node.orelse))

    def visit_Subscript(self, node):
        slc = node.slice
        if hasattr(ast, "Index") and isinstance(slc, ast.Index):
            slc = slc.value
        if (
            isinstance(slc, ast.Constant)
            and isinstance(slc.value, int)
            and not isinstance(slc.value, bool)
            and slc.value == 0
        ):
            return self.visit(node.value)
        raise DfunGenerationError(
            f"Expr2Wgsl: unsupported non-zero subscript {ast.dump(node.slice)}"
        )

    def visit_Call(self, node):
        cval = self._const_fold(node)
        if cval is not None:
            return (_fmt_wgsl_float(cval), "f")
        if node.keywords:
            raise DfunGenerationError("Expr2Wgsl: keyword arguments are unsupported")
        if any(isinstance(a, ast.Starred) for a in node.args):
            raise DfunGenerationError("Expr2Wgsl: starred arguments are unsupported")
        fn_name = None
        if isinstance(node.func, ast.Name):
            fn_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            cur = node.func.value
            parts = []
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            allowed_roots = _ALLOWED_CALL_RECEIVERS | {"self"}
            if (
                isinstance(cur, ast.Name)
                and cur.id in allowed_roots
                and all(p in _ALLOWED_CALL_RECEIVERS for p in parts)
            ):
                fn_name = node.func.attr
        if fn_name is None:
            raise DfunGenerationError(f"Expr2Wgsl: unsupported call {ast.dump(node.func)}")
        if fn_name == "int" and len(node.args) == 1:
            arg = self.visit(node.args[0])
            if arg[1] == "c":
                raise DfunGenerationError("Expr2Wgsl: cannot convert complex value to int")
            if self.precision == "float":
                return (f"trunc({self._to_type(arg, 'f')})", "f")
            return (f"fp64_trunc({self._to_type(arg, 'd')})", "d")
        if fn_name in ("float32", "float64", "float") and len(node.args) == 1:
            arg = self.visit(node.args[0])
            if arg[1] == "c":
                raise DfunGenerationError(f"Expr2Wgsl: cannot convert complex value via {fn_name}()")
            base = self._base_tag()
            return (self._to_type(arg, base), base)
        if fn_name == "complex":
            if len(node.args) == 1:
                arg = self.visit(node.args[0])
                if self.precision == "float":
                    return (self._to_type(arg, "f"), "f")
                if arg[1] == "c":
                    return (f"c_cplx_c({arg[0]})", "c")
                return (f"c_cplx_d({self._to_type(arg, 'd')})", "c")
            if len(node.args) == 2:
                a0 = self.visit(node.args[0])
                a1 = self.visit(node.args[1])
                if self.precision == "float":
                    return (self._to_type(a0, "f"), "f")
                return (f"c_make({self._to_type(a0, 'd')}, {self._to_type(a1, 'd')})", "c")
            raise DfunGenerationError(f"Expr2Wgsl: complex() expects 1 or 2 args, got {len(node.args)}")
        if fn_name == "where" and len(node.args) == 3:
            return self._emit_if(self.visit(node.args[0]), self.visit(node.args[1]), self.visit(node.args[2]))
        if fn_name in self.helpers:
            ptag = self._base_tag()
            args_s = ", ".join(self._to_type(self.visit(a), ptag) for a in node.args)
            return (f"h_{_safe_ident(fn_name)}({args_s})", ptag)

        args = [self.visit(a) for a in node.args]
        if self.precision == "float":
            mapped = _WGSL_FN_FLOAT.get(fn_name)
            if mapped is None:
                raise DfunGenerationError(f"Expr2Wgsl: unsupported float function {fn_name!r}")
            args_s = ", ".join(self._to_type(a, "f") for a in args)
            return (f"{mapped}({args_s})", "f")
        is_int_pow = fn_name == "pow" and len(node.args) == 2 and _const_int_exponent(node.args[1]) is not None
        if self.precision == "double" or (
            all(a[1] != "c" for a in args)
            and fn_name not in ("real", "imag", "abs", "fabs")
            and (fn_name not in _WGSL_BRANCH_SENSITIVE_FNS or is_int_pow)
        ):
            mapped = _WGSL_FN_FP64.get(fn_name)
            if mapped is None:
                raise DfunGenerationError(f"Expr2Wgsl: unsupported fp64 function {fn_name!r}")
            args_s = ", ".join(self._to_type(a, "d") for a in args)
            return (f"{mapped}({args_s})", "d")
        entry = _WGSL_FN_COMPLEX.get(fn_name)
        if entry is None:
            raise DfunGenerationError(f"Expr2Wgsl: unsupported complex function {fn_name!r}")
        mapped, ret_tag = entry
        if fn_name == "pow" and len(args) == 2 and args[1][1] != "c":
            return (f"c_pow_real({self._to_type(args[0], 'c')}, {self._to_type(args[1], 'd')})", "c")
        args_s = ", ".join(self._to_type(a, "c") for a in args)
        return (f"{mapped}({args_s})", ret_tag)

    def generic_visit(self, node):
        raise DfunGenerationError(f"Expr2Wgsl: unsupported AST node {type(node).__name__}")


def _translate_wgsl(expr_str: str, env: dict, precision: str, helpers=(), subst=None,
                    const_map=None, pos_log_ratio=False):
    norm = str(expr_str).replace("_{m}", "")
    tree = ast.parse(norm, mode="eval")
    return Expr2Wgsl(
        env, precision=precision, helpers=helpers, subst=subst,
        const_map=const_map, pos_log_ratio=pos_log_ratio,
    ).visit(tree.body)


_FUSED_HEUN_WGSL_MODELS = frozenset({"MontbrioPazoRoxin", "KIonEx"})


def _emit_model_wgsl(mid: int, name: str, model):
    """Emit one WGSL compute shader for codegen model *name* (ID *mid*)."""
    model_cls = type(model)
    parm_names = _model_parm_list(model)
    svars = list(_cls_or_inst_attr(model_cls, "state_variables", ()))
    cvars = list(_cls_or_inst_attr(model_cls, "coupling_terms", ()) or ())
    svd = dict(_cls_or_inst_attr(model_cls, "state_variable_dfuns", None) or {})
    is_hopfield = _is_builtin_hopfield(name, svars, parm_names, svd)
    if is_hopfield:
        cvars = ["Coupling_Term", "Coupling_Term_theta"]
        svd = dict(_HOPFIELD_DYNAMIC_DFUNS)
    inter = list(_cls_or_inst_attr(model_cls, "dfun_intermediates", None) or [])
    helpers = list(_cls_or_inst_attr(model_cls, "dfun_helpers", None) or [])
    constants = dict(_cls_or_inst_attr(model_cls, "dfun_constants", None) or {})
    dfun_mode = str(_cls_or_inst_attr(model_cls, "dfun_mode", "per_mode") or "per_mode")
    is_combined = (dfun_mode == "combined")
    dm_ops = list(_cls_or_inst_attr(model_cls, "derived_matrix_ops", ())) if is_combined else []
    op_mats = {op_mat for _, op_mat, _ in dm_ops}
    derived_fields, _ = _derived_field_spec(model)
    default_n_modes = int(getattr(model, "number_of_modes", 1))

    precision = _detect_precision(name, svd, inter, helpers)
    ty = {"float": "f32", "double": "fp64", "complex": "fp64_complex"}[precision]
    tag = {"float": "f", "double": "d", "complex": "c"}[precision]
    lc_spec = _local_coupling_spec(name)
    n_lc = int(lc_spec.get("n_channels", 0))
    lc_add_cvar = lc_spec.get("add_cvar", {})
    lc_add_param = lc_spec.get("add_param", {})
    lc_svar_subst = lc_spec.get("svar_subst", {})
    lc_post_add_dx = lc_spec.get("post_add_dx", {})
    lc_post_sin_svar = lc_spec.get("post_add_sin_lc0_svar")

    helper_names = [h[0] for h in helpers]
    pos_log_ratio = (name == "KIonEx")

    def _build_wgsl_const_map(shadow):
        if precision != "float":
            return None
        cm = {}
        for cname, cval in constants.items():
            if cname not in shadow:
                arr_c = np.asarray(cval)
                if arr_c.size == 1:
                    fc = float(arr_c.ravel()[0])
                    if math.isfinite(fc):
                        cm[cname] = fc
        if "pi" not in shadow:
            cm["pi"] = math.pi
        return cm

    base_shadow = (
        set(parm_names)
        | set(svars)
        | set(cvars)
        | set(helper_names)
        | {dn for dn, _, _, _ in derived_fields}
        | {op[0] for op in dm_ops}
        | {"lc_0", "lc_1"}
    )
    inter_names = {iname for iname, _ in inter}

    def _base_env():
        e = {"pi": ("v_pi", "f" if precision == "float" else "d")}
        for cname in constants:
            e[cname] = (f"v_{_safe_ident(cname)}", tag)
        return e

    def _from_f32_expr(fexpr: str) -> str:
        if precision == "float":
            return fexpr
        if precision == "double":
            return f"fp64_from_float({fexpr})"
        return f"c_real_only(fp64_from_float({fexpr}))"

    def _to_f32_expr(expr_and_t) -> str:
        s, t = expr_and_t
        if t == "f":
            return s
        if t == "b":
            return f"select(0.0, 1.0, {s})"
        if t == "c":
            s = f"c_real_val_c({s})"
        return f"fp64_to_float({s})"

    def _const_lines(exclude=()):
        excl = set(exclude)
        cl = []
        if precision == "float":
            if "pi" not in excl:
                cl.append("  let v_pi: f32 = TVB_PI_F;")
            for cname, cval in constants.items():
                if cname not in excl:
                    cl.append(f"  let v_{_safe_ident(cname)}: f32 = {_fmt_wgsl_float(cval)};")
        elif precision == "double":
            if "pi" not in excl:
                cl.append("  let v_pi: fp64 = FP64_PI;")
            for cname, cval in constants.items():
                if cname not in excl:
                    cl.append(f"  let v_{_safe_ident(cname)}: fp64 = {_fmt_wgsl_fp64(cval)};")
        else:
            if "pi" not in excl:
                cl.append("  let v_pi: fp64 = FP64_PI;")
            for cname, cval in constants.items():
                if cname not in excl:
                    cl.append(f"  let v_{_safe_ident(cname)}: fp64_complex = c_real_only({_fmt_wgsl_fp64(cval)});")
        return cl

    lines = [
        '// @include "common/tvb_dfun_common.wgsl"',
        f"// Auto-generated WGSL kernel for model_id {mid}: {name} (precision={precision})",
        "",
    ]

    # Emit helpers first
    for h_idx, h_entry in enumerate(helpers):
        h_name, h_args_str, h_body = h_entry[0], h_entry[1], h_entry[2]
        arg_list = [a.strip() for a in str(h_args_str).split(",") if a.strip()]
        h_env = _base_env()
        sig_args = []
        for a in arg_list:
            va = f"v_{_safe_ident(a)}"
            sig_args.append(f"{va}: {ty}")
            h_env[a] = (va, tag)
        # Prior helpers remain callable inside later helpers
        lines.append(f"fn h_{_safe_ident(h_name)}({', '.join(sig_args)}) -> {ty} {{")
        lines.extend(_const_lines(exclude=set(arg_list)))
        h_const_map = _build_wgsl_const_map(set(arg_list) | set(helper_names))
        body_res = _translate_wgsl(
            h_body, h_env, precision, helpers=helper_names[:h_idx],
            const_map=h_const_map, pos_log_ratio=pos_log_ratio,
        )
        ret_s = Expr2Wgsl(h_env, precision)._to_type(body_res, tag)
        lines.extend([
            f"  return {ret_s};",
            "}",
            "",
        ])

    # Emit default derived literals for combined-mode models
    if is_combined:
        for dn, _shape, _off, _sz in derived_fields:
            arr_f = np.asarray(getattr(model, dn), dtype=np.float32).ravel()
            vals = ", ".join(_fmt_wgsl_float(v) for v in arr_f)
            lines.append(
                f"var<private> {dn}_lit: array<f32, {len(arr_f)}> = array<f32, {len(arr_f)}>({vals});"
            )
        lines.append("")

    if name in _FUSED_HEUN_WGSL_MODELS and not is_hopfield and not is_combined:
        n_sv = len(svars)
        n_cv = len(cvars)
        n_pm = len(parm_names)
        lc_arg_decl = f", lc_arr: array<f32, {n_lc}>" if n_lc > 0 else ""
        lines.append(
            f"fn eval_dfun_point(p_arr: array<f32, {n_pm}>, x_arr: array<f32, {n_sv}>, "
            f"c_arr: array<f32, {n_cv}>{lc_arg_decl}, dx_arr: ptr<function, array<f32, {n_sv}>>) {{"
        )
        lines.extend(_const_lines(exclude=base_shadow | inter_names))
        eval_env = _base_env()
        for ch in range(n_lc):
            vname = f"v_lc_{ch}"
            lines.append(f"  let {vname}: {ty} = {_from_f32_expr(f'lc_arr[{ch}]')};")
            eval_env[f"lc_{ch}"] = (vname, tag)
        for pi_idx, pn in enumerate(parm_names):
            vpn = f"v_{_safe_ident(pn)}"
            rhs = _from_f32_expr(f"p_arr[{pi_idx}]")
            if pn in lc_add_param:
                lc_expr = _translate_wgsl(lc_add_param[pn], eval_env, precision, helpers=helper_names)
                lc_typed = Expr2Wgsl(eval_env, precision)._to_type(lc_expr, tag)
                if precision == "float":
                    rhs = f"(({rhs}) + ({lc_typed}))"
                elif precision == "double":
                    rhs = f"fp64_add({rhs}, {lc_typed})"
                else:
                    rhs = f"c_add({rhs}, {lc_typed})"
            lines.append(f"  let {vpn}: {ty} = {rhs};")
            eval_env[pn] = (vpn, tag)
        for si_idx, sv in enumerate(svars):
            vsv = f"v_{_safe_ident(sv)}"
            lines.append(f"  let {vsv}: {ty} = {_from_f32_expr(f'x_arr[{si_idx}]')};")
            eval_env[sv] = (vsv, tag)
        for ci_idx, cv in enumerate(cvars):
            vcv = f"v_{_safe_ident(cv)}"
            rhs = _from_f32_expr(f"c_arr[{ci_idx}]")
            if ci_idx in lc_add_cvar:
                lc_res = _translate_wgsl(lc_add_cvar[ci_idx], eval_env, precision, helpers=helper_names)
                lc_s = Expr2Wgsl(eval_env, precision)._to_type(lc_res, tag)
                if precision == "float":
                    rhs = f"(({rhs}) + ({lc_s}))"
                elif precision == "double":
                    rhs = f"fp64_add({rhs}, {lc_s})"
                else:
                    rhs = f"c_add({rhs}, {lc_s})"
            lines.append(f"  let {vcv}: {ty} = {rhs};")
            eval_env[cv] = (vcv, tag)
        eval_const_map = _build_wgsl_const_map(base_shadow)
        for iname, iexpr in inter:
            if eval_const_map is not None:
                eval_const_map.pop(iname, None)
            vi = f"v_{_safe_ident(iname)}"
            res_s, res_t = _translate_wgsl(
                iexpr, eval_env, precision, helpers=helper_names,
                const_map=eval_const_map, pos_log_ratio=pos_log_ratio,
            )
            val_s = Expr2Wgsl(eval_env, precision)._to_type((res_s, res_t), tag)
            lines.append(f"  let {vi}: {ty} = {val_s};")
            eval_env[iname] = (vi, tag)
        for si_idx, sv in enumerate(svars):
            subst_map = {}
            if sv in lc_svar_subst:
                for orig_id, repl_expr in lc_svar_subst[sv].items():
                    subst_map[orig_id] = _translate_wgsl(
                        repl_expr, eval_env, precision, helpers=helper_names,
                        const_map=eval_const_map, pos_log_ratio=pos_log_ratio,
                    )
            dx_res = _translate_wgsl(
                svd[sv], eval_env, precision, helpers=helper_names,
                subst=subst_map,
                const_map=(eval_const_map if not subst_map else None),
                pos_log_ratio=pos_log_ratio,
            )
            if sv in lc_post_add_dx:
                add_res = _translate_wgsl(lc_post_add_dx[sv], eval_env, precision, helpers=helper_names)
                if precision == "float":
                    dx_res = (f"(({Expr2Wgsl(eval_env, precision)._to_type(dx_res, 'f')}) + ({Expr2Wgsl(eval_env, precision)._to_type(add_res, 'f')}))", "f")
                elif precision == "double":
                    dx_res = (f"fp64_add({Expr2Wgsl(eval_env, precision)._to_type(dx_res, 'd')}, {Expr2Wgsl(eval_env, precision)._to_type(add_res, 'd')})", "d")
                else:
                    dx_res = (f"c_add({Expr2Wgsl(eval_env, precision)._to_type(dx_res, 'c')}, {Expr2Wgsl(eval_env, precision)._to_type(add_res, 'c')})", "c")
            out_s = _to_f32_expr(dx_res)
            if lc_post_sin_svar == sv:
                lines.append(f"  var out_dx_{si_idx}: f32 = {out_s};")
                if precision == "float":
                    lines.append(f"  out_dx_{si_idx} += sin(v_lc_0);")
                elif precision == "double":
                    lines.append(f"  out_dx_{si_idx} += fp64_to_float(fp64_sin(v_lc_0));")
                else:
                    lines.append(f"  out_dx_{si_idx} += fp64_to_float(fp64_sin(c_real_val_c(v_lc_0)));")
                out_s = f"out_dx_{si_idx}"
            lines.append(f"  (*dx_arr)[{si_idx}] = {out_s};")
        lines.append("}")
        lines.append("")

        lc_pass_zero = ", lc_zero" if n_lc > 0 else ""
        lc_pass_gran = ", lc_vals" if n_lc > 0 else ""
        lines.extend([
            "@compute @workgroup_size(64, 1, 1)",
            "fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {",
            "  let s: u32 = pc.idx0;",
            "  let stage: u32 = pc.idx1;",
            "  let B_batch: u32 = ubo.dims.x;",
            "  let B_stride: u32 = ubo.dims.y;",
            "  let n_nodes: u32 = sn_desc(s, 3u);",
            "  let n_modes: u32 = sn_desc(s, 4u);",
            "  let n_parm: u32 = sn_desc(s, 2u);",
            "  let p_base: u32 = sn_desc(s, 55u);",
            "  let nm_total: u32 = n_nodes * n_modes;",
            "  let total: u32 = nm_total * B_batch;",
            "  let step_g: u32 = nwg.x * 64u;",
            "",
            "  if (stage >= 10u) {",
            "    let n_sub: u32 = select(1u, 2u, stage == 11u);",
            "    let ring_slot0: u32 = pc.idx2;",
            "    let c0_base: u32 = pc.u2;",
            "    let c1_base: u32 = pc.idx3;",
            "    let write_mid_xi: bool = (pc.u3 & 1u) != 0u;",
            "    let noise_active: bool = (pc.u3 & 2u) != 0u;",
            "    let dt: f32 = bitcast<f32>(sn_desc(s, 22u));",
            "    let x_base: u32 = sn_desc(s, 45u);",
            "    let xi_base: u32 = sn_desc(s, 46u);",
            "    let ring_base: u32 = sn_desc(s, 59u);",
            "    let H_cap: u32 = sn_desc(s, 7u);",
            "    let n_hc: u32 = sn_desc(s, 8u);",
            "    let st_hcv: u32 = sn_desc(s, 32u);",
            "    let sv_lo_off: u32 = sn_desc(s, 34u);",
            "    let sv_hi_off: u32 = sn_desc(s, 35u);",
            "    let n_clamp: u32 = sn_desc(s, 20u);",
            "    let clamp_idx_off: u32 = sn_desc(s, 36u);",
            "    let clamp_val_off: u32 = sn_desc(s, 37u);",
            "    var coloured: bool = false;",
            "    var nsig_off: u32 = 0u;",
            "    var eta_base: u32 = 0u;",
            "    var pkey_base: u32 = 0u;",
            "    var sqrt_dt_f: f32 = 0.0;",
            "    if (noise_active) {",
            "      coloured = ((sn_desc(s, 23u) | sn_desc(s, 24u) | sn_desc(s, 27u) | sn_desc(s, 28u)) != 0u);",
            "      sqrt_dt_f = sqrt(dt);",
            "      nsig_off = sn_desc(s, 43u);",
            "      eta_base = sn_desc(s, 61u);",
            "      pkey_base = sn_desc(s, 62u);",
            "    }",
        ])
        if n_lc > 0:
            zeros_lit = ", ".join(["0.0"] * n_lc)
            lines.append(f"    let lc_zero: array<f32, {n_lc}> = array<f32, {n_lc}>({zeros_lit});")
        lines.extend([
            "    for (var tid: u32 = gid.x; tid < total; tid += step_g) {",
            "      let nm: u32 = tid / B_batch;",
            "      let row: u32 = tid - nm * B_batch;",
            "      let node: u32 = nm / n_modes;",
            "      let nb: u32 = nm * B_stride + row;",
            "      let stride_sv: u32 = nm_total * B_stride;",
            "      let pk: u32 = p_base + node * n_parm * B_stride + row;",
            f"      var p_vals: array<f32, {n_pm}>;",
            f"      for (var pi: u32 = 0u; pi < {n_pm}u; pi += 1u) {{ p_vals[pi] = sim_f32(pk + pi * B_stride); }}",
            f"      var x_cur: array<f32, {n_sv}>;",
            f"      for (var sv: u32 = 0u; sv < {n_sv}u; sv += 1u) {{ x_cur[sv] = sim_f32(x_base + sv * stride_sv + nb); }}",
            "      var pkey: vec2<u32> = vec2<u32>(0u, 0u);",
            f"      var g_white: array<f32, {n_sv}>;",
            "      if (noise_active) {",
            "        pkey = vec2<u32>(sim_words[pkey_base + 0u * B_stride + row], sim_words[pkey_base + 1u * B_stride + row]);",
            "        if (!coloured) {",
            f"          for (var sv: u32 = 0u; sv < {n_sv}u; sv += 1u) {{",
            "            g_white[sv] = sqrt(2.0 * st_f32(nsig_off + (sv * nm_total + nm))) * sqrt_dt_f;",
            "          }",
            "        }",
            "      }",
            "      for (var sub: u32 = 0u; sub < n_sub; sub += 1u) {",
            "        let cb: u32 = select(c1_base, c0_base, sub == 0u);",
            f"        var c_vals: array<f32, {n_cv}>;",
            f"        for (var cv: u32 = 0u; cv < {n_cv}u; cv += 1u) {{ c_vals[cv] = sim_f32(cb + cv * stride_sv + nb); }}",
            f"        var nz: array<f32, {n_sv}>;",
            f"        for (var sv: u32 = 0u; sv < {n_sv}u; sv += 1u) {{ nz[sv] = 0.0; }}",
            "        if (noise_active) {",
            "          let slo: u32 = pc.u0 + sub;",
            "          let shi: u32 = pc.u1 + select(0u, 1u, slo < pc.u0);",
            "          if (!coloured) {",
            f"            for (var sv: u32 = 0u; sv < {n_sv}u; sv += 1u) {{",
            "              let elem_idx: u32 = sv * nm_total + nm;",
            "              nz[sv] = g_white[sv] * philox4x32_normal_1_f32(vec4<u32>(slo, shi, elem_idx >> 2u, s), pkey, elem_idx & 3u);",
            "            }",
            "          } else {",
            f"            for (var sv: u32 = 0u; sv < {n_sv}u; sv += 1u) {{",
            "              nz[sv] = dfun_philox_coloured_additive_noise(s, sv, nm, nm_total, row, B_stride, slo, shi, pkey, eta_base, nsig_off);",
            "            }",
            "          }",
            "        }",
            f"        var x_eval: array<f32, {n_sv}>;",
            f"        var dx1: array<f32, {n_sv}>;",
            f"        for (var sv: u32 = 0u; sv < {n_sv}u; sv += 1u) {{ x_eval[sv] = x_cur[sv]; }}",
            "        for (var rk: u32 = 0u; rk < 2u; rk += 1u) {",
            f"          var dx_cur: array<f32, {n_sv}>;",
            f"          eval_dfun_point(p_vals, x_eval, c_vals{lc_pass_zero}, &dx_cur);",
            "          if (rk == 0u) {",
            f"            for (var sv: u32 = 0u; sv < {n_sv}u; sv += 1u) {{",
            "              dx1[sv] = dx_cur[sv];",
            "              let v: f32 = x_cur[sv] + dt * dx1[sv] + nz[sv];",
            f"              x_eval[sv] = dfun_apply_bounds(s, {mid}u, sv, nm, nm_total, v, sv_lo_off, sv_hi_off, n_clamp, clamp_idx_off, clamp_val_off);",
            "            }",
            "          } else {",
            f"            for (var sv: u32 = 0u; sv < {n_sv}u; sv += 1u) {{",
            "              var v: f32 = x_cur[sv] + dt * 0.5 * (dx1[sv] + dx_cur[sv]) + nz[sv];",
            f"              v = dfun_apply_bounds(s, {mid}u, sv, nm, nm_total, v, sv_lo_off, sv_hi_off, n_clamp, clamp_idx_off, clamp_val_off);",
            "              if (f32_isnan(v) || f32_isinf(v)) { flag_mark_nonfinite(row); }",
            "              x_cur[sv] = v;",
            "            }",
            "          }",
            "        }",
            "        if (n_hc > 0u) {",
            "          let rslot: u32 = (ring_slot0 + sub) & (H_cap - 1u);",
            "          for (var hc: u32 = 0u; hc < n_hc; hc += 1u) {",
            "            let hsv: u32 = static_words[st_hcv + hc];",
            "            sim_store_f32(ring_base + (((hc * H_cap + rslot) * nm_total) + nm) * B_stride + row, x_cur[hsv]);",
            "          }",
            "        }",
            "        if (n_sub == 2u && sub == 0u && write_mid_xi) {",
            f"          for (var sv: u32 = 0u; sv < {n_sv}u; sv += 1u) {{ sim_store_f32(xi_base + sv * stride_sv + nb, x_cur[sv]); }}",
            "        }",
            "      }",
            f"      for (var sv: u32 = 0u; sv < {n_sv}u; sv += 1u) {{ sim_store_f32(x_base + sv * stride_sv + nb, x_cur[sv]); }}",
            "    }",
            "    return;",
            "  }",
            "",
            "  let has_lc: u32 = sn_desc(s, 15u);",
            "  let n_lc: u32 = sn_desc(s, 14u);",
            "  var x_base: u32 = 0u;",
            "  var dx_base: u32 = 0u;",
            "  dfun_stage_offsets(s, stage, &x_base, &dx_base);",
            "  let c_base: u32 = sn_desc(s, 52u);",
            "  let lc_base: u32 = sn_desc(s, 58u);",
            "  for (var tid: u32 = gid.x; tid < total; tid += step_g) {",
            "    let nm: u32 = tid / B_batch;",
            "    let row: u32 = tid - nm * B_batch;",
            "    let node: u32 = nm / n_modes;",
            "    let nb: u32 = nm * B_stride + row;",
            "    let stride_sv: u32 = nm_total * B_stride;",
            "    let pk: u32 = p_base + node * n_parm * B_stride + row;",
            f"    var p_vals: array<f32, {n_pm}>;",
            f"    for (var pi: u32 = 0u; pi < {n_pm}u; pi += 1u) {{ p_vals[pi] = sim_f32(pk + pi * B_stride); }}",
            f"    var x_vals: array<f32, {n_sv}>;",
            f"    for (var sv: u32 = 0u; sv < {n_sv}u; sv += 1u) {{ x_vals[sv] = sim_f32(x_base + sv * stride_sv + nb); }}",
            f"    var c_vals: array<f32, {n_cv}>;",
            f"    for (var cv: u32 = 0u; cv < {n_cv}u; cv += 1u) {{ c_vals[cv] = sim_f32(c_base + cv * stride_sv + nb); }}",
        ])
        if n_lc > 0:
            lines.append(f"    var lc_vals: array<f32, {n_lc}>;")
            for ch in range(n_lc):
                lines.extend([
                    f"    lc_vals[{ch}] = 0.0;",
                    f"    if (has_lc != 0u && n_lc > {ch}u) {{",
                    f"      lc_vals[{ch}] = sim_f32(lc_base + {ch}u * stride_sv + nb);",
                    "    }",
                ])
        lines.extend([
            f"    var dx_vals: array<f32, {n_sv}>;",
            f"    eval_dfun_point(p_vals, x_vals, c_vals{lc_pass_gran}, &dx_vals);",
            f"    for (var sv: u32 = 0u; sv < {n_sv}u; sv += 1u) {{ sim_store_f32(dx_base + sv * stride_sv + nb, dx_vals[sv]); }}",
            "  }",
            "}",
            "",
        ])
        return "\n".join(lines)

    lines.extend([
        "@compute @workgroup_size(64, 1, 1)",
        "fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {",
        "  let s: u32 = pc.idx0;",
        "  let stage: u32 = pc.idx1;",
        "  let B_batch: u32 = ubo.dims.x;",
        "  let B_stride: u32 = ubo.dims.y;",
        "  let n_nodes: u32 = sn_desc(s, 3u);",
        "  let n_modes: u32 = sn_desc(s, 4u);",
        "  let n_parm: u32 = sn_desc(s, 2u);",
        "  let has_lc: u32 = sn_desc(s, 15u);",
        "  let n_lc: u32 = sn_desc(s, 14u);",
    ])
    if is_combined:
        lines.extend([
            "  let derived_sz: u32 = sn_desc(s, 13u);",
            "  let derived_base: u32 = sn_desc(s, 56u);",
        ])
    lines.extend([
        "  var x_base: u32 = 0u;",
        "  var dx_base: u32 = 0u;",
        "  dfun_stage_offsets(s, stage, &x_base, &dx_base);",
        "  let c_base: u32 = sn_desc(s, 52u);",
        "  let p_base: u32 = sn_desc(s, 55u);",
        "  let lc_base: u32 = sn_desc(s, 58u);",
    ])

    if is_combined:
        lines.extend([
            "  let dm_mat_sz: u32 = n_modes * n_modes;",
            "  let dm_vec_sz: u32 = n_modes;",
        ])
        prev_off = "0u"
        for dn, _shape, _off, sz in derived_fields:
            if dn in op_mats:
                cur_sz = "dm_mat_sz"
            elif sz == default_n_modes or sz > 1:
                cur_sz = "dm_vec_sz"
            else:
                cur_sz = "1u"
            lines.append(f"  let off_{dn}: u32 = {prev_off};")
            prev_off = f"off_{dn} + {cur_sz}"

    lines.extend([
        "  let nm_total: u32 = n_nodes * n_modes;",
        "  let total: u32 = nm_total * B_batch;",
        "  let step_g: u32 = nwg.x * 64u;",
        "  for (var tid: u32 = gid.x; tid < total; tid += step_g) {",
        "    let nm: u32 = tid / B_batch;",
        "    let row: u32 = tid - nm * B_batch;",
        "    let node: u32 = nm / n_modes;",
    ])
    if is_combined:
        lines.extend([
            "    let mode: u32 = nm - node * n_modes;",
            "    let nb0: u32 = node * n_modes * B_stride + row;",
        ])
    lines.extend([
        "    let nb: u32 = nm * B_stride + row;",
        "    let stride_sv: u32 = nm_total * B_stride;",
        "    let pk: u32 = p_base + node * n_parm * B_stride + row;",
    ])

    for line in _const_lines(exclude=base_shadow | inter_names):
        lines.append("  " + line)

    env = _base_env()
    for ch in range(n_lc):
        vname = f"v_lc_{ch}"
        lines.extend([
            f"    var {vname}: {ty} = {_from_f32_expr('0.0')};",
            f"    if (has_lc != 0u && n_lc > {ch}u) {{",
            f"      {vname} = {_from_f32_expr(f'sim_f32(lc_base + {ch}u * stride_sv + nb)')};",
            "    }",
        ])
        env[f"lc_{ch}"] = (vname, tag)

    for pi_idx, pn in enumerate(parm_names):
        vpn = f"v_{_safe_ident(pn)}"
        p_load = f"sim_f32(pk + {pi_idx}u * B_stride)"
        rhs = _from_f32_expr(p_load)
        if pn in lc_add_param:
            lc_expr = _translate_wgsl(lc_add_param[pn], env, precision, helpers=helper_names)
            lc_typed = Expr2Wgsl(env, precision)._to_type(lc_expr, tag)
            if precision == "float":
                rhs = f"(({rhs}) + ({lc_typed}))"
            elif precision == "double":
                rhs = f"fp64_add({rhs}, {lc_typed})"
            else:
                rhs = f"c_add({rhs}, {lc_typed})"
        lines.append(f"    let {vpn}: {ty} = {rhs};")
        env[pn] = (vpn, tag)

    for si_idx, sv in enumerate(svars):
        vsv = f"v_{_safe_ident(sv)}"
        lines.append(
            f"    let {vsv}: {ty} = {_from_f32_expr(f'sim_f32(x_base + {si_idx}u * stride_sv + nb)')};"
        )
        env[sv] = (vsv, tag)

    if is_hopfield:
        lines.extend([
            f"    let v_c_0: {ty} = {_from_f32_expr('sim_f32(c_base + 0u * stride_sv + nb)')};",
            f"    let hop_dyn: bool = ({'v_dynamic > 0.5' if precision == 'float' else 'fp64_gt(v_dynamic, FP64_HALF)'});",
            f"    var v_c_1: {ty} = {_from_f32_expr('0.0')};",
            "    if (hop_dyn) {",
            f"      v_c_1 = {_from_f32_expr('sim_f32(c_base + 1u * stride_sv + nb)')};",
            "    }",
        ])
        dx0 = "((-v_x + v_c_0) / v_taux)" if precision == "float" else "fp64_div(fp64_add(fp64_neg(v_x), v_c_0), v_taux)"
        dx1 = "((-v_theta + v_c_1) / v_tauT)" if precision == "float" else "fp64_div(fp64_add(fp64_neg(v_theta), v_c_1), v_tauT)"
        lines.extend([
            f"    let hop_dx0: {ty} = {dx0};",
            f"    var hop_dx1: {ty} = hop_dx0;",
            "    if (hop_dyn) {",
            f"      hop_dx1 = {dx1};",
            "    }",
            f"    sim_store_f32(dx_base + 0u * stride_sv + nb, {_to_f32_expr(('hop_dx0', tag))});",
            f"    sim_store_f32(dx_base + 1u * stride_sv + nb, {_to_f32_expr(('hop_dx1', tag))});",
        ])
    elif is_combined:
        for dn, _shape, _off, sz in derived_fields:
            if dn in op_mats:
                continue
            vdn = f"v_{_safe_ident(dn)}"
            if sz == default_n_modes or sz > 1:
                lines.extend([
                    f"    var {vdn}_f: f32 = 0.0;",
                    "    if (derived_base != 0xFFFFFFFFu) {",
                    f"      {vdn}_f = sim_f32(derived_base + (off_{dn} + mode) * B_stride + row);",
                    f"    }} else if (n_modes == {default_n_modes}u && mode < {default_n_modes}u) {{",
                    f"      {vdn}_f = {dn}_lit[mode];",
                    "    }",
                ])
            else:
                lines.extend([
                    f"    var {vdn}_f: f32 = {dn}_lit[0];",
                    "    if (derived_base != 0xFFFFFFFFu) {",
                    f"      {vdn}_f = sim_f32(derived_base + off_{dn} * B_stride + row);",
                    "    }",
                ])
            lines.append(f"    let {vdn}: {ty} = {_from_f32_expr(f'{vdn}_f')};")
            env[dn] = (vdn, tag)

        for ci_idx, cv in enumerate(cvars):
            vcv = f"v_{_safe_ident(cv)}"
            lines.extend([
                f"    var {vcv}_sum: f32 = 0.0;",
                "    for (var jj: u32 = 0u; jj < n_modes; jj += 1u) {",
                f"      {vcv}_sum += sim_f32(c_base + {ci_idx}u * stride_sv + nb0 + jj * B_stride);",
                "    }",
            ])
            if ci_idx in lc_add_cvar:
                lines.append(f"    var {vcv}: {ty} = {_from_f32_expr(f'{vcv}_sum')};")
                lc_res = _translate_wgsl(lc_add_cvar[ci_idx], env, precision, helpers=helper_names)
                lc_s = Expr2Wgsl(env, precision)._to_type(lc_res, tag)
                if precision == "float":
                    lines.append(f"    {vcv} = ({vcv} + ({lc_s}));")
                elif precision == "double":
                    lines.append(f"    {vcv} = fp64_add({vcv}, {lc_s});")
                else:
                    lines.append(f"    {vcv} = c_add({vcv}, {lc_s});")
            else:
                lines.append(f"    let {vcv}: {ty} = {_from_f32_expr(f'{vcv}_sum')};")
            env[cv] = (vcv, tag)

        for op_name, op_mat, op_svar in dm_ops:
            sv_idx = svars.index(op_svar)
            vop = f"v_{_safe_ident(op_name)}"
            lines.extend([
                f"    var {vop}_sum: f32 = 0.0;",
                "    for (var jj: u32 = 0u; jj < n_modes; jj += 1u) {",
                "      var _mval: f32 = 0.0;",
                "      if (derived_base != 0xFFFFFFFFu) {",
                f"        _mval = sim_f32(derived_base + (off_{op_mat} + jj * n_modes + mode) * B_stride + row);",
                f"      }} else if (n_modes == {default_n_modes}u && jj < {default_n_modes}u && mode < {default_n_modes}u) {{",
                f"        _mval = {op_mat}_lit[jj * {default_n_modes}u + mode];",
                "      }",
                f"      {vop}_sum += _mval * sim_f32(x_base + {sv_idx}u * stride_sv + nb0 + jj * B_stride);",
                "    }",
                f"    let {vop}: {ty} = {_from_f32_expr(f'{vop}_sum')};",
            ])
            env[op_name] = (vop, tag)
    else:
        for ci_idx, cv in enumerate(cvars):
            vcv = f"v_{_safe_ident(cv)}"
            rhs = _from_f32_expr(f"sim_f32(c_base + {ci_idx}u * stride_sv + nb)")
            if ci_idx in lc_add_cvar:
                lc_res = _translate_wgsl(lc_add_cvar[ci_idx], env, precision, helpers=helper_names)
                lc_s = Expr2Wgsl(env, precision)._to_type(lc_res, tag)
                if precision == "float":
                    rhs = f"(({rhs}) + ({lc_s}))"
                elif precision == "double":
                    rhs = f"fp64_add({rhs}, {lc_s})"
                else:
                    rhs = f"c_add({rhs}, {lc_s})"
            lines.append(f"    let {vcv}: {ty} = {rhs};")
            env[cv] = (vcv, tag)

    if not is_hopfield:
        body_const_map = _build_wgsl_const_map(base_shadow)
        for iname, iexpr in inter:
            if body_const_map is not None:
                body_const_map.pop(iname, None)
            vi = f"v_{_safe_ident(iname)}"
            res_s, res_t = _translate_wgsl(
                iexpr, env, precision, helpers=helper_names,
                const_map=body_const_map, pos_log_ratio=pos_log_ratio,
            )
            val_s = Expr2Wgsl(env, precision)._to_type((res_s, res_t), tag)
            lines.append(f"    let {vi}: {ty} = {val_s};")
            env[iname] = (vi, tag)

        for si_idx, sv in enumerate(svars):
            subst_map = {}
            if sv in lc_svar_subst:
                for orig_id, repl_expr in lc_svar_subst[sv].items():
                    subst_map[orig_id] = _translate_wgsl(
                        repl_expr, env, precision, helpers=helper_names,
                        const_map=body_const_map, pos_log_ratio=pos_log_ratio,
                    )
            dx_res = _translate_wgsl(
                svd[sv], env, precision, helpers=helper_names, subst=subst_map,
                const_map=(body_const_map if not subst_map else None),
                pos_log_ratio=pos_log_ratio,
            )
            if sv in lc_post_add_dx:
                add_res = _translate_wgsl(lc_post_add_dx[sv], env, precision, helpers=helper_names)
                if precision == "float":
                    dx_res = (f"(({Expr2Wgsl(env, precision)._to_type(dx_res, 'f')}) + ({Expr2Wgsl(env, precision)._to_type(add_res, 'f')}))", "f")
                elif precision == "double":
                    dx_res = (f"fp64_add({Expr2Wgsl(env, precision)._to_type(dx_res, 'd')}, {Expr2Wgsl(env, precision)._to_type(add_res, 'd')})", "d")
                else:
                    dx_res = (f"c_add({Expr2Wgsl(env, precision)._to_type(dx_res, 'c')}, {Expr2Wgsl(env, precision)._to_type(add_res, 'c')})", "c")
            out_s = _to_f32_expr(dx_res)
            if lc_post_sin_svar == sv:
                lines.append(f"    var out_dx_{si_idx}: f32 = {out_s};")
                lines.append("    if (has_lc != 0u && n_lc >= 1u) {")
                if precision == "float":
                    lines.append(f"      out_dx_{si_idx} += sin(v_lc_0);")
                elif precision == "double":
                    lines.append(f"      out_dx_{si_idx} += fp64_to_float(fp64_sin(v_lc_0));")
                else:
                    lines.append(f"      out_dx_{si_idx} += fp64_to_float(fp64_sin(c_real_val_c(v_lc_0)));")
                lines.append("    }")
                out_s = f"out_dx_{si_idx}"
            lines.append(f"    sim_store_f32(dx_base + {si_idx}u * stride_sv + nb, {out_s});")

    lines.extend([
        "  }",
        "}",
        "",
    ])
    return "\n".join(lines)


def emit_wgsl_shaders(out_dir=None, models: dict = None,
                      start_id: int = _FIRST_MODEL_ID,
                      strict: bool = False, only_supported: bool = True):
    """Generate per-model WGSL compute shaders (IDs ``start_id..``).

    Returns ``dict[filename, source_text]`` and, if *out_dir* is given,
    atomically writes each ``model_<id>_<safe_name>.wgsl`` inside *out_dir*.
    """
    if start_id < _FIRST_MODEL_ID:
        raise ValueError(f"start_id {start_id} < {_FIRST_MODEL_ID}")
    if models is None:
        models, failures = _collect_models(only_supported=only_supported)
        if strict and failures:
            raise DfunGenerationError(_failure_report(failures))
    else:
        failures = []

    files = {}
    mid = start_id
    for name in sorted(models.keys()):
        model = models[name]
        safe_name = _safe_ident(name)
        fname = f"model_{mid:03d}_{safe_name}.wgsl"
        files[fname] = _emit_model_wgsl(mid, name, model)
        mid += 1

    if out_dir is not None:
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
        for fname, src_text in files.items():
            _write_text_atomic(dest / fname, src_text)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
    return files


# Backwards-compatible alias
emit_glsl_shaders = emit_wgsl_shaders


# ---------------------------------------------------------------------------
# language-neutral stock_models.json catalog export / load / verify
# ---------------------------------------------------------------------------

_HANDWRITTEN_MODEL_SPECS = (
    {
        "id": 10,
        "name": "ZerlautAdaptationFirstOrder",
        "module": "tvb.simulator.models.zerlaut",
        "n_lc_channels": 2,
        "lc_sources": [[0, 0, -1], [0, 1, -1]],
        "default_compensated_f32": 1,
        "parm_names": (
            "g_L", "E_L_e", "E_L_i", "C_m", "b_e", "a_e", "b_i", "a_i",
            "tau_w_e", "tau_w_i", "E_e", "E_i", "Q_e", "Q_i", "tau_e", "tau_i",
            "N_tot", "p_connect_e", "p_connect_i", "g", "K_ext_e", "K_ext_i",
            "T", "external_input_ex_ex", "external_input_ex_in",
            "external_input_in_ex", "external_input_in_in", "tau_OU", "weight_noise",
            *(f"P_e:{k}" for k in range(10)),
            *(f"P_i:{k}" for k in range(10)),
        ),
    },
    {
        "id": 11,
        "name": "ZerlautAdaptationSecondOrder",
        "module": "tvb.simulator.models.zerlaut",
        "n_lc_channels": 2,
        "lc_sources": [[0, 0, -1], [0, 1, -1]],
        "default_compensated_f32": 1,
        "parm_names": (
            "g_L", "E_L_e", "E_L_i", "C_m", "b_e", "a_e", "b_i", "a_i",
            "tau_w_e", "tau_w_i", "E_e", "E_i", "Q_e", "Q_i", "tau_e", "tau_i",
            "N_tot", "p_connect_e", "p_connect_i", "g", "K_ext_e", "K_ext_i",
            "T", "external_input_ex_ex", "external_input_ex_in",
            "external_input_in_ex", "external_input_in_in", "tau_OU", "weight_noise",
            "S_i",
            *(f"P_e:{k}" for k in range(10)),
            *(f"P_i:{k}" for k in range(10)),
        ),
    },
    {
        "id": 12,
        "name": "CerebellarMF",
        "module": "tvb.simulator.models.cerebellar_mf",
        "n_lc_channels": 0,
        "lc_sources": [],
        "default_compensated_f32": 1,
        "parm_names": (
            "g_L_grc", "g_L_goc", "g_L_mli", "g_L_pc",
            "E_L_grc", "E_L_goc", "E_L_mli", "E_L_pc",
            "C_m_grc", "C_m_goc", "C_m_mli", "C_m_pc",
            "E_e", "E_i",
            "Q_mf_grc", "Q_mf_goc", "Q_grc_goc", "Q_grc_mli", "Q_grc_pc",
            "Q_goc_grc", "Q_goc_goc", "Q_mli_mli", "Q_mli_pc",
            "tau_mf_grc", "tau_mf_goc", "tau_grc_goc", "tau_grc_mli", "tau_grc_pc",
            "tau_goc_grc", "tau_goc_goc", "tau_mli_mli", "tau_mli_pc",
            "K_mossy_grc", "K_mossy_goc", "K_grc_goc", "K_grc_mli", "K_grc_pc",
            "K_goc_goc", "K_mli_mli", "K_mli_pc",
            "N_grc", "N_goc", "N_mli", "N_pc", "N_mossy",
            "alpha_grc", "alpha_goc", "alpha_mli", "alpha_pc",
            "T",
            "tau_OU", "weight_noise",
            "external_input_ex_ex", "external_input_ex_in", "external_input_in_ex",
            "frac_mossy", "frac_parallel",
            "mf_to_grc", "mf_to_goc",
            "pf_to_goc", "pf_to_mli", "pf_to_pc",
            *(f"P_grc:{k}" for k in range(5)),
            *(f"P_goc:{k}" for k in range(5)),
            *(f"P_mli:{k}" for k in range(5)),
            *(f"P_pc:{k}" for k in range(5)),
            "use_legacy_goc_e_e", "add_noise_mli_pc",
        ),
    },
)


def _bound_val_json(raw, clamp_sentinel: bool = False):
    """Convert a bound scalar to JSON-safe float or None."""
    if raw is None:
        return None
    fv = float(raw)
    if not math.isfinite(fv):
        return None
    if clamp_sentinel and abs(fv) >= 1e300:
        return None
    return fv


def _catalog_bounds_json(sv_bounds, svar_names, clamp_sentinel: bool = False):
    """Extract JSON-safe (sv_bound_lo, sv_bound_hi) lists."""
    bounds = sv_bounds or {}
    blo, bhi = [], []
    for sv in svar_names:
        pair = bounds.get(sv)
        if pair is not None and len(pair) >= 2:
            blo.append(_bound_val_json(pair[0], clamp_sentinel=clamp_sentinel))
            bhi.append(_bound_val_json(pair[1], clamp_sentinel=clamp_sentinel))
        else:
            blo.append(None)
            bhi.append(None)
    return blo, bhi


def _extract_sv_ranges(model, svar_names):
    """Extract finite (sv_range_lo, sv_range_hi) lists for *svar_names*."""
    sv_range = getattr(model, "state_variable_range", None) or {}
    rlo, rhi = [], []
    for sv in svar_names:
        pair = sv_range.get(sv, (-1.0, 1.0))
        lo = float(pair[0]) if pair is not None and len(pair) >= 2 and pair[0] is not None else -1.0
        hi = float(pair[1]) if pair is not None and len(pair) >= 2 and pair[1] is not None else 1.0
        rlo.append(lo if math.isfinite(lo) else -1.0)
        rhi.append(hi if math.isfinite(hi) else 1.0)
    return rlo, rhi


def _plain_scalar_const(val, model_name: str) -> float:
    """Convert a scalar dfun constant to a finite Python float."""
    arr = np.asarray(val)
    if arr.size != 1:
        raise TypeError(f"{model_name}: non-scalar dfun constant {val!r}")
    return float(arr.ravel()[0])


def _extract_single_handwritten_entry(spec: dict) -> dict:
    """Introspect one handwritten model class into a catalog entry."""
    name = spec["name"]
    mod = importlib.import_module(spec["module"])
    model = getattr(mod, name)()
    model.configure()

    svar_names = [str(s) for s in model.state_variables]
    parm_names = list(spec["parm_names"])
    cvar_indices = [int(v) for v in np.asarray(model.cvar).ravel()]
    stvar = getattr(model, "stvar", None)
    stvar_indices = (
        [int(v) for v in np.asarray(stvar).ravel()]
        if stvar is not None else list(cvar_indices)
    )
    rlo, rhi = _extract_sv_ranges(model, svar_names)
    blo, bhi = _catalog_bounds_json(
        getattr(model, "state_variable_boundaries", None),
        svar_names,
        clamp_sentinel=True,
    )
    nonint = set(getattr(model, "non_integrated_variables", None) or ())
    sig = f"handwritten:{name}"
    return {
        "id": int(spec["id"]),
        "name": name,
        "safe_name": _safe_ident(name),
        "is_handwritten": True,
        "n_svar": len(svar_names),
        "n_cvar": max(len(cvar_indices), 1),
        "n_parm": len(parm_names),
        "n_modes": int(getattr(model, "number_of_modes", 1)),
        "svar_names": svar_names,
        "parm_names": parm_names,
        "cvar_names": [],
        "cvar_indices": cvar_indices,
        "stvar_indices": stvar_indices,
        "default_params": [_extract_model_param_default(model, p) for p in parm_names],
        "sv_range_lo": rlo,
        "sv_range_hi": rhi,
        "sv_bound_lo": blo,
        "sv_bound_hi": bhi,
        "state_variable_mask": [0 if sv in nonint else 1 for sv in svar_names],
        "discrete_param_mask": [1 if _is_discrete_param_meta(name, p) else 0 for p in parm_names],
        "derived_size": 0,
        "n_lc_channels": int(spec["n_lc_channels"]),
        "lc_sources": [list(t) for t in spec["lc_sources"]],
        "derived_kind": 0,
        "codim3_arc_kind": 0,
        "substep_policy": 0,
        "default_compensated_f32": int(spec["default_compensated_f32"]),
        "uses_mode_coupling": 0,
        "signature": sig,
        "kernel_def_fingerprint": sig,
    }


def _extract_combined_spec(model, meta_entry: dict) -> dict:
    """Extract derived-matrix spec fields for combined-mode models."""
    if getattr(model, "dfun_mode", None) != "combined":
        return {
            "derived_matrix_names": [],
            "derived_matrix_ops": [],
            "derived_fields": [],
            "derived_matrices": {},
        }
    dm_names = [str(n) for n in getattr(model, "derived_matrix_names", [])]
    dm_ops = [[str(x) for x in op] for op in getattr(model, "derived_matrix_ops", [])]
    dm_fields = [
        [str(dn), [int(s) for s in shape], int(off), int(sz)]
        for dn, shape, off, sz in meta_entry["derived_fields"]
    ]
    dm_mats = {}
    for dn in dm_names:
        arr = getattr(model, dn, None)
        if arr is not None:
            dm_mats[dn] = np.asarray(arr, dtype=np.float64).tolist()
    return {
        "derived_matrix_names": dm_names,
        "derived_matrix_ops": dm_ops,
        "derived_fields": dm_fields,
        "derived_matrices": dm_mats,
    }


def _extract_generated_catalog_entry(mid: int, name: str, model) -> dict:
    """Extract a complete JSON-serializable catalog entry for a generated model."""
    parm_names = _model_parm_list(model)
    svars = [str(s) for s in model.state_variables]
    cvars = (
        [str(c) for c in model.coupling_terms]
        if getattr(model, "coupling_terms", None) else []
    )
    svd = dict(getattr(model, "state_variable_dfuns", None) or {})
    inter = [[str(x) for x in item] for item in (getattr(model, "dfun_intermediates", None) or [])]
    helpers = [[str(x) for x in h] for h in (getattr(model, "dfun_helpers", None) or [])]
    consts = {
        str(k): _plain_scalar_const(v, name)
        for k, v in dict(getattr(model, "dfun_constants", None) or {}).items()
    }
    precision = _detect_precision(name, svd, inter, helpers)
    meta_entry = _build_model_meta_entry(
        mid, name, model, len(parm_names), len(cvars), len(svars), parm_names, precision,
    )
    blo, bhi = _catalog_bounds_json(
        getattr(model, "state_variable_boundaries", None),
        meta_entry["svar_names"],
        clamp_sentinel=False,
    )
    nonint = [str(s) for s in (getattr(model, "non_integrated_variables", None) or ())]
    entry = {
        "id": int(mid),
        "name": name,
        "safe_name": _safe_ident(name),
        "is_handwritten": False,
        "n_svar": int(meta_entry["n_svar"]),
        "n_cvar": int(meta_entry["n_cvar"]),
        "n_parm": int(meta_entry["n_parm"]),
        "n_modes": int(meta_entry["n_modes"]),
        "svar_names": list(meta_entry["svar_names"]),
        "parm_names": list(meta_entry["parm_names"]),
        "cvar_names": cvars,
        "cvar_indices": list(meta_entry["cvar_indices"]),
        "stvar_indices": list(meta_entry["stvar_indices"]),
        "default_params": [float(v) for v in meta_entry["default_params"]],
        "sv_range_lo": [float(v) for v in meta_entry["sv_range_lo"]],
        "sv_range_hi": [float(v) for v in meta_entry["sv_range_hi"]],
        "sv_bound_lo": blo,
        "sv_bound_hi": bhi,
        "state_variable_mask": [int(v) for v in meta_entry["state_variable_mask"]],
        "discrete_param_mask": [int(v) for v in meta_entry["discrete_param_mask"]],
        "derived_size": int(meta_entry["derived_size"]),
        "n_lc_channels": int(meta_entry["n_lc_channels"]),
        "lc_sources": [[int(x) for x in t] for t in meta_entry["lc_sources"]],
        "derived_kind": int(meta_entry["derived_kind"]),
        "codim3_arc_kind": int(meta_entry["codim3_arc_kind"]),
        "substep_policy": int(meta_entry["substep_policy"]),
        "default_compensated_f32": int(meta_entry["default_compensated_f32"]),
        "uses_mode_coupling": int(meta_entry["uses_mode_coupling"]),
        "signature": str(meta_entry["signature"]),
        "kernel_def_fingerprint": str(meta_entry["kernel_def_fingerprint"]),
        "precision": precision,
        "is_inner_double": name in _INNER_DOUBLE_MODELS,
        "is_complex_double": name in _COMPLEX_DOUBLE_MODELS,
        "state_variable_dfuns": {str(k): str(v) for k, v in svd.items()},
        "dfun_intermediates": inter,
        "dfun_helpers": helpers,
        "dfun_constants": consts,
        "dfun_constants_order": list(consts.keys()),
        "dfun_mode": getattr(model, "dfun_mode", None),
        "non_integrated_variables": nonint,
    }
    entry.update(_extract_combined_spec(model, meta_entry))
    return entry


def _collect_live_catalog_and_models():
    """Introspect all 30 stock models (3 handwritten + 27 generated)."""
    models, failures = _collect_models(only_supported=True)
    if failures:
        raise DfunGenerationError(_failure_report(failures))
    entries = [_extract_single_handwritten_entry(spec) for spec in _HANDWRITTEN_MODEL_SPECS]
    mid = _FIRST_MODEL_ID
    for name in sorted(models):
        entries.append(_extract_generated_catalog_entry(mid, name, models[name]))
        mid += 1
    entries.sort(key=lambda e: e["id"])
    return entries, models


def _build_catalog_payload(hermetic: bool = False) -> tuple[dict, dict]:
    """Return ``(catalog_dict, live_generated_models)``."""
    saved = _enter_hermetic_env() if hermetic else None
    try:
        entries, live_models = _collect_live_catalog_and_models()
    finally:
        if saved is not None:
            _exit_hermetic_env(saved)
    catalog = {
        "schema_version": 1,
        "first_generated_id": _FIRST_MODEL_ID,
        "hermetic": bool(hermetic),
        "models": entries,
    }
    return catalog, live_models


def _ordered_dfun_constants(entry: dict) -> dict:
    """Reconstruct ``dfun_constants`` preserving declaration order."""
    raw = entry.get("dfun_constants", {})
    order = entry.get("dfun_constants_order") or list(raw.keys())
    ordered = {str(k): raw[k] for k in order if k in raw}
    for k, v in raw.items():
        if str(k) not in ordered:
            ordered[str(k)] = v
    return ordered


def _proxy_from_catalog_entry(entry: dict):
    """Build a lightweight proxy Model object from a catalog JSON entry."""
    name = str(entry["name"])
    svars = [str(s) for s in entry["svar_names"]]
    parms = [str(p) for p in entry["parm_names"]]
    attrs = {
        "state_variables": svars,
        "coupling_terms": [str(c) for c in entry.get("cvar_names", ())],
        "parameter_names": parms,
        "global_parameter_names": list(parms),
        "spatial_parameter_names": [],
        "cvar": np.array(entry["cvar_indices"], dtype=np.int32),
        "stvar": np.array(entry["stvar_indices"], dtype=np.int32),
        "number_of_modes": int(entry["n_modes"]),
        "state_variable_dfuns": dict(entry["state_variable_dfuns"]),
        "dfun_intermediates": [tuple(x) for x in entry.get("dfun_intermediates", ())],
        "dfun_helpers": [tuple(x) for x in entry.get("dfun_helpers", ())],
        "dfun_constants": _ordered_dfun_constants(entry),
        "dfun_mode": entry.get("dfun_mode"),
        "non_integrated_variables": tuple(entry.get("non_integrated_variables", ())),
        "state_variable_range": {
            sv: np.array([float(lo), float(hi)], dtype=np.float64)
            for sv, lo, hi in zip(svars, entry["sv_range_lo"], entry["sv_range_hi"])
        },
        "state_variable_boundaries": {
            sv: np.array(
                [
                    math.nan if lo is None else float(lo),
                    math.nan if hi is None else float(hi),
                ],
                dtype=np.float64,
            )
            for sv, lo, hi in zip(svars, entry["sv_bound_lo"], entry["sv_bound_hi"])
        },
        "derived_matrix_names": list(entry.get("derived_matrix_names", ())),
        "derived_matrix_ops": [tuple(op) for op in entry.get("derived_matrix_ops", ())],
    }
    for dn, mat in entry.get("derived_matrices", {}).items():
        attrs[str(dn)] = np.asarray(mat, dtype=np.float64)
    for pname, pval in zip(parms, entry["default_params"]):
        attrs[pname] = np.array([float(pval)], dtype=np.float64)
    proxy_cls = type(name, (), attrs)
    proxy_cls.__module__ = "tvb.simulator.backend.cpp.catalog"
    return proxy_cls()


def _load_catalog_models(catalog: dict, only_supported: bool = False) -> dict:
    """Reconstruct expression-driven proxy models from a parsed catalog dict."""
    if int(catalog.get("schema_version", 0)) != 1:
        raise ValueError(
            f"Unsupported stock_models catalog schema_version={catalog.get('schema_version')!r}"
        )
    entries = []
    for entry in catalog.get("models", ()):
        if entry.get("is_handwritten"):
            continue
        name = str(entry["name"])
        if only_supported and name not in _SUPPORTED_MODEL_CLASSES:
            continue
        entries.append((int(entry.get("id", 0)), name, _proxy_from_catalog_entry(entry)))
    entries.sort(key=lambda item: item[0])
    return {name: proxy for _mid, name, proxy in entries}


def _diff_summary_lines(label: str, expected_text: str, actual_text: str) -> list:
    """Return a concise mismatch summary between two generated text artifacts."""
    if expected_text == actual_text:
        return []
    import difflib
    diff = list(difflib.unified_diff(
        expected_text.splitlines(),
        actual_text.splitlines(),
        fromfile=f"catalog:{label}",
        tofile=f"live:{label}",
        n=1,
    ))
    preview = "\n".join(diff[:20])
    return [f"{label}: byte-level mismatch ({len(expected_text)} vs {len(actual_text)} chars)\n{preview}"]


def _compare_derived_matrices(
    exp_dm: dict, act_dm: dict, rtol: float = 1e-12, atol: float = 1e-14
) -> list:
    """Compare derived_matrices dicts numerically within BLAS/LAPACK ULP tolerance."""
    exp_dm = exp_dm or {}
    act_dm = act_dm or {}
    if set(exp_dm) != set(act_dm):
        missing = sorted(set(act_dm) - set(exp_dm))
        extra = sorted(set(exp_dm) - set(act_dm))
        return [f"derived_matrices keys mismatch: missing={missing}, extra={extra}"]
    diffs = []
    for k in sorted(exp_dm):
        exp_arr = np.asarray(exp_dm[k], dtype=np.float64)
        act_arr = np.asarray(act_dm[k], dtype=np.float64)
        if exp_arr.shape != act_arr.shape:
            diffs.append(f"derived_matrices[{k!r}] shape {exp_arr.shape} != {act_arr.shape}")
            continue
        if not np.allclose(exp_arr, act_arr, rtol=rtol, atol=atol, equal_nan=False):
            max_abs = float(np.max(np.abs(exp_arr - act_arr))) if exp_arr.size else 0.0
            diffs.append(f"derived_matrices[{k!r}] max_abs_diff={max_abs:.3e}")
    return diffs


def _diff_single_catalog_entry(e_ent: dict, a_ent: dict) -> list:
    bad_keys = []
    for k in sorted(set(e_ent) | set(a_ent)):
        if k == "derived_matrices":
            dm_diffs = _compare_derived_matrices(
                e_ent.get("derived_matrices", {}),
                a_ent.get("derived_matrices", {}),
            )
            if dm_diffs:
                bad_keys.append(f"derived_matrices ({'; '.join(dm_diffs)})")
        elif e_ent.get(k) != a_ent.get(k):
            bad_keys.append(k)
    return bad_keys


def _compare_catalog_entries(expected_models: list, actual_models: list) -> list:
    """Compare catalog model lists entry-by-entry and report differences."""
    exp_map = {e["name"]: e for e in expected_models}
    act_map = {e["name"]: e for e in actual_models}
    diffs = []
    if set(exp_map) != set(act_map):
        missing = sorted(set(act_map) - set(exp_map))
        extra = sorted(set(exp_map) - set(act_map))
        diffs.append(f"model set mismatch: missing={missing}, extra={extra}")
    for name in sorted(set(exp_map) & set(act_map)):
        e_ent, a_ent = exp_map[name], act_map[name]
        if e_ent != a_ent:
            bad_keys = _diff_single_catalog_entry(e_ent, a_ent)
            if bad_keys:
                diffs.append(f"{name}: differing fields {bad_keys}")
    return diffs


def _verify_catalog_against_live(catalog_path: Path, entry_name: str, hermetic: bool) -> list:
    """Verify *catalog_path* against live introspection and code emission."""
    expected_catalog = json.loads(catalog_path.read_text(encoding="utf-8"))  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected paths.
    use_hermetic = bool(hermetic or expected_catalog.get("hermetic", False))
    saved = _enter_hermetic_env() if use_hermetic else None
    try:
        live_entries, live_models = _collect_live_catalog_and_models()
        cat_models = _load_catalog_models(expected_catalog, only_supported=True)
        diffs = _compare_catalog_entries(expected_catalog.get("models", []), live_entries)
        # Align numerically verified derived_matrices to the catalog values so
        # exact emission comparison ignores cross-platform LAPACK ULP rounding.
        exp_by_name = {e["name"]: e for e in expected_catalog.get("models", [])}
        act_by_name = {e["name"]: e for e in live_entries}
        for name, model in live_models.items():
            e_ent = exp_by_name.get(name)
            a_ent = act_by_name.get(name)
            if e_ent is None or a_ent is None:
                continue
            exp_dm = e_ent.get("derived_matrices", {})
            act_dm = a_ent.get("derived_matrices", {})
            if exp_dm and not _compare_derived_matrices(exp_dm, act_dm):
                for dn, mat in exp_dm.items():
                    setattr(model, str(dn), np.asarray(mat, dtype=np.float64))
        live_src, _ = emit_sources(models=live_models, strict=True, entry_name=entry_name, only_supported=True)
        cat_src, _ = emit_sources(models=cat_models, strict=True, entry_name=entry_name, only_supported=True)
        diffs.extend(_diff_summary_lines("models_gen.cpp", cat_src, live_src))
        live_hdr, _ = emit_kernels_header(models=live_models, strict=True, only_supported=True)
        cat_hdr, _ = emit_kernels_header(models=cat_models, strict=True, only_supported=True)
        diffs.extend(_diff_summary_lines("models_kernels_gen.hpp", cat_hdr, live_hdr))
        live_meta, _ = emit_meta_cpp(models=live_models, strict=True, only_supported=True)
        cat_meta, _ = emit_meta_cpp(models=cat_models, strict=True, only_supported=True)
        diffs.extend(_diff_summary_lines("models_meta_gen.cpp", cat_meta, live_meta))
    finally:
        if saved is not None:
            _exit_hermetic_env(saved)
    return diffs


# ---------------------------------------------------------------------------
# command line (invoked by the package build; emission only, no compilation)
# ---------------------------------------------------------------------------

def _write_text_atomic(path: Path, text: str) -> None:
    """Atomically write UTF-8 *text* to *path*, skipping writes when byte-identical."""
    path.parent.mkdir(parents=True, exist_ok=True)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
    encoded = text.encode("utf-8")
    if path.is_dir():
        raise IsADirectoryError(f"Output path is a directory: {path}")
    try:
        if path.is_file() and path.read_bytes() == encoded:  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
            return
    except OSError:
        pass
    fd, tmp_name = tempfile.mkstemp(  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
        os.replace(tmp_name, path)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _compute_inputs_sha256(only_supported: bool) -> str:
    """Compute a deterministic SHA-256 over dfungen.py and discovered model sources."""
    h = hashlib.sha256()
    self_path = Path(__file__).resolve()
    h.update(b"dfungen.py\0")
    h.update(self_path.read_bytes().replace(b"\r\n", b"\n"))
    models_dir = self_path.parent.parent.parent / "models"
    if models_dir.is_dir():
        for py_path in sorted(models_dir.glob("*.py"), key=lambda p: p.name):
            if (
                only_supported
                and py_path.stem not in _SUPPORTED_MODEL_MODULES
                and py_path.stem not in ("__init__", "base")
            ):
                continue
            h.update(f"\0models/{py_path.name}\0".encode("utf-8"))
            h.update(py_path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


_HERMETIC_SHIM_KEYS = (
    "six",
    "numba",
    "scipy",
    "scipy.sparse",
    "scipy.special",
    "scipy.integrate",
    "scipy.stats",
)


def _enter_hermetic_env() -> dict:
    """Install forced pure-NumPy/stdlib shims and snapshot import state."""
    saved_meta_path = list(sys.meta_path)
    saved_sys_path = list(sys.path)
    sys.meta_path[:] = [
        f for f in sys.meta_path
        if not (
            type(f).__module__.startswith("_editable_skbc_")
            or type(f).__name__.startswith("ScikitBuild")
        )
    ]
    tvb_lib_root = str(Path(__file__).resolve().parents[4])
    if not sys.path or sys.path[0] != tvb_lib_root:
        sys.path.insert(0, tvb_lib_root)
    pre_keys = set(sys.modules.keys())
    saved_mods = {k: sys.modules[k] for k in _HERMETIC_SHIM_KEYS if k in sys.modules}
    for mname in sys.modules:
        if mname == "tvb.simulator.models" or mname.startswith("tvb.simulator.models."):
            saved_mods[mname] = sys.modules[mname]
    pre_attrs = {
        mname: dict(vars(mobj))
        for mname, mobj in sys.modules.items()
        if (mname == "tvb" or mname.startswith("tvb.")) and mobj is not None
    }
    _install_build_shims(force=True)
    return {
        "meta_path": saved_meta_path,
        "sys_path": saved_sys_path,
        "pre_keys": pre_keys,
        "saved_mods": saved_mods,
        "pre_attrs": pre_attrs,
    }


def _delattr_quiet(obj, attr: str) -> None:
    try:
        delattr(obj, attr)
    except AttributeError:
        pass


def _setattr_quiet(obj, attr: str, val) -> None:
    try:
        setattr(obj, attr, val)
    except AttributeError:
        pass


def _restore_one_pkg(pmod, orig_dict: dict) -> None:
    for attr in [a for a in vars(pmod) if a not in orig_dict]:
        _delattr_quiet(pmod, attr)
    for attr, val in orig_dict.items():
        if vars(pmod).get(attr) is not val:
            _setattr_quiet(pmod, attr, val)


def _restore_pkg_attrs(pre_attrs: dict) -> None:
    """Restore attribute bindings on pre-existing tvb.* packages."""
    for pname, orig_dict in pre_attrs.items():
        pmod = sys.modules.get(pname)
        if pmod is not None:
            _restore_one_pkg(pmod, orig_dict)


def _restore_model_modules(saved_mods: dict) -> None:
    """Restore pre-existing tvb.simulator.models* module entries."""
    for mname in [
        m
        for m in sys.modules
        if (m == "tvb.simulator.models" or m.startswith("tvb.simulator.models.")) and m not in saved_mods
    ]:
        sys.modules.pop(mname, None)
    for mname, mobj in saved_mods.items():
        if mname == "tvb.simulator.models" or mname.startswith("tvb.simulator.models."):
            sys.modules[mname] = mobj


def _exit_hermetic_env(state: dict) -> None:
    """Restore sys.modules, package bindings, sys.meta_path, and sys.path."""
    saved_mods = state["saved_mods"]
    for k in _HERMETIC_SHIM_KEYS:
        if k in saved_mods:
            sys.modules[k] = saved_mods[k]
        else:
            sys.modules.pop(k, None)
    for mname in [
        m
        for m in sys.modules
        if m not in state["pre_keys"] and (m == "tvb" or m.startswith("tvb."))
    ]:
        sys.modules.pop(mname, None)
    _restore_model_modules(saved_mods)
    _restore_pkg_attrs(state["pre_attrs"])
    sys.meta_path[:] = state["meta_path"]
    sys.path[:] = state["sys_path"]


def _build_cli_parser():
    """Build the dfungen CLI argument parser."""
    import argparse
    parser = argparse.ArgumentParser(
        prog="python -m tvb.simulator.backend.cpp.dfungen",
        description="Emit the expression-driven C++ dfun source used by the "
                    "TVB C++ backend (no compilation).",
        epilog="Output paths are trusted local build inputs, may be absolute "
               "or relative to the working directory, and overwrite existing "
               "files. Do not forward untrusted paths to this CLI.")
    parser.add_argument("--out-dir", metavar="DIR",
                        help="write models_gen.cpp, models_kernels_gen.hpp, "
                             "models_meta_gen.cpp, models_gen.json, and "
                             "models_manifest.json into DIR")
    parser.add_argument("--emit", metavar="PATH",
                        help="write the generated C++ source to PATH")
    parser.add_argument("--emit-kernels", metavar="PATH",
                        help="write Layer 3 template <int W> SIMD kernels "
                             "header (models_kernels_gen.hpp) to PATH")
    parser.add_argument("--emit-meta-cpp", metavar="PATH",
                        help="write Layer 0 metadata table C++ source "
                             "(models_meta_gen.cpp) to PATH")
    parser.add_argument("--meta", metavar="PATH",
                        help="write the model metadata as JSON to PATH")
    parser.add_argument("--manifest", metavar="PATH",
                        help="optional path to write JSON provenance manifest")
    parser.add_argument("--entry-name", default="tvb_generic_dfun",
                        help='name of the emitted extern "C" entry symbol '
                             '(the prebuilt extension uses tvb_builtin_dfun)')
    parser.add_argument("--strict", action="store_true",
                        help="fail if a model module cannot be imported or an "
                             "expression-driven model cannot be configured or "
                             "emitted, instead of skipping it")
    parser.add_argument("--only-supported", action="store_true",
                        help="discover and emit only the supported model set "
                             "(the 29 classes of "
                             "dfungen._SUPPORTED_MODEL_CLASSES); "
                             "unsupported model modules are neither imported "
                             "nor emitted (the build-time mode)")
    parser.add_argument("--emit-wgsl-dir", "--emit-glsl-dir",
                        dest="emit_wgsl_dir", metavar="DIR",
                        help="write per-model WGSL compute shaders to DIR "
                             "(--emit-glsl-dir kept as alias)")
    parser.add_argument("--hermetic", action="store_true",
                        help="force controlled pure-NumPy/stdlib shims for "
                             "optional deps (scipy/numba/six) so generated C++ "
                             "is byte-for-byte identical across environments")
    parser.add_argument("--export-catalog", metavar="PATH",
                        help="export language-neutral stock_models.json catalog "
                             "covering all 30 stock models to PATH")
    parser.add_argument("--from-catalog", metavar="PATH",
                        help="emit C++/WGSL/metadata from a stock_models.json "
                             "catalog without importing tvb.simulator.models.*")
    parser.add_argument("--verify-catalog", metavar="PATH",
                        help="verify live Python introspection and C++ emission "
                             "match catalog PATH byte-for-byte")
    return parser


def _apply_out_dir_defaults(args) -> None:
    """Populate default output paths when --out-dir is specified."""
    if not args.out_dir:
        return
    out_dir = Path(args.out_dir)
    defaults = (
        ("emit", "models_gen.cpp"),
        ("emit_kernels", "models_kernels_gen.hpp"),
        ("emit_meta_cpp", "models_meta_gen.cpp"),
        ("meta", "models_gen.json"),
        ("manifest", "models_manifest.json"),
    )
    for attr, fname in defaults:
        if not getattr(args, attr):
            setattr(args, attr, str(out_dir / fname))


def _record_written(path_str: str, text: str, outputs: list, artifact_hashes: dict) -> None:
    """Atomically write *text* to *path_str* and record its SHA-256."""
    out_path = Path(path_str)
    _write_text_atomic(out_path, text)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
    artifact_hashes[out_path.name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    outputs.append(out_path)


def _emit_multi_artifacts(args, models: dict, outputs: list, artifact_hashes: dict):
    """Emit all requested C++ and WGSL artifacts from *models*."""
    meta = None
    if args.emit:
        src, meta = emit_sources(
            models=models, strict=args.strict,
            entry_name=args.entry_name, only_supported=args.only_supported,
        )
        _record_written(args.emit, src, outputs, artifact_hashes)
    if args.emit_kernels:
        hdr, k_meta = emit_kernels_header(
            models=models, strict=args.strict, only_supported=args.only_supported,
        )
        meta = k_meta if meta is None else meta
        _record_written(args.emit_kernels, hdr, outputs, artifact_hashes)
    if args.emit_meta_cpp:
        mcpp, m_meta = emit_meta_cpp(
            models=models, strict=args.strict, only_supported=args.only_supported,
        )
        meta = m_meta if meta is None else meta
        _record_written(args.emit_meta_cpp, mcpp, outputs, artifact_hashes)
    if args.emit_wgsl_dir:
        wgsl_dir = Path(args.emit_wgsl_dir)
        wgsl_files = emit_wgsl_shaders(
            out_dir=wgsl_dir, models=models,
            start_id=_FIRST_MODEL_ID, strict=args.strict,
            only_supported=bool(args.only_supported),
        )
        outputs.extend(wgsl_dir / wname for wname in sorted(wgsl_files))
    return meta


def _write_meta_and_manifest(args, meta, artifact_hashes: dict) -> None:
    """Write optional --meta JSON and --manifest JSON outputs."""
    if args.meta:
        meta_path = Path(args.meta)
        meta_text = json.dumps(meta, indent=2, sort_keys=True) + "\n"
        _write_text_atomic(meta_path, meta_text)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
        artifact_hashes[meta_path.name] = hashlib.sha256(meta_text.encode("utf-8")).hexdigest()
    if args.manifest:
        manifest_path = Path(args.manifest)
        if args.from_catalog:
            cat_bytes = Path(args.from_catalog).read_bytes()  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected paths.
            in_sha = hashlib.sha256(cat_bytes).hexdigest()
        else:
            in_sha = _compute_inputs_sha256(bool(args.only_supported))
        manifest_obj = {
            "schema_version": 1,
            "hermetic": bool(args.hermetic),
            "only_supported": bool(args.only_supported),
            "entry_name": str(args.entry_name),
            "inputs_sha256": in_sha,
            "artifacts_sha256": dict(sorted(artifact_hashes.items())),
        }
        manifest_text = json.dumps(manifest_obj, indent=2, sort_keys=True) + "\n"
        _write_text_atomic(manifest_path, manifest_text)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.


def _run_emit_cli(args) -> int:
    """Execute emission mode (from live models or from --from-catalog)."""
    outputs = []
    artifact_hashes = {}
    meta = None
    legacy_single_emit = (
        not args.from_catalog
        and args.emit
        and not (args.emit_kernels or args.emit_meta_cpp or args.emit_wgsl_dir)
    )
    if legacy_single_emit:
        src, meta = emit_sources(
            strict=args.strict,
            entry_name=args.entry_name,
            only_supported=args.only_supported,
        )
        _record_written(args.emit, src, outputs, artifact_hashes)
    else:
        if args.from_catalog:
            catalog = json.loads(Path(args.from_catalog).read_text(encoding="utf-8"))  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected paths.
            models = _load_catalog_models(catalog, only_supported=bool(args.only_supported))
        else:
            models, failures = _collect_models(only_supported=args.only_supported)
            if args.strict and failures:
                raise DfunGenerationError(_failure_report(failures))
        meta = _emit_multi_artifacts(args, models, outputs, artifact_hashes)
    _write_meta_and_manifest(args, meta, artifact_hashes)
    suffix = " from the supported set" if args.only_supported else ""
    out_str = ", ".join(str(p) for p in outputs)
    n_emitted = len(meta) if meta is not None else len(outputs)
    print(f"dfungen: emitted {n_emitted} dfun(s){suffix}, "
          f"ids {_FIRST_MODEL_ID}..{_FIRST_MODEL_ID + n_emitted - 1} "
          f"-> {out_str}")
    return 0


def _run_export_catalog(path_str: str, hermetic: bool) -> int:
    """Export all 30 stock models to *path_str* as deterministic JSON."""
    catalog, _ = _build_catalog_payload(hermetic=hermetic)
    text = json.dumps(catalog, indent=2, sort_keys=True, allow_nan=False) + "\n"
    out_path = Path(path_str)
    _write_text_atomic(out_path, text)  # NOSONAR(S8707) Trusted build CLI intentionally allows caller-selected output paths.
    print(f"dfungen: exported {len(catalog['models'])} stock models -> {out_path}")
    return 0


def _run_verify_catalog(path_str: str, entry_name: str, hermetic: bool) -> int:
    """Verify catalog JSON against live Python introspection and C++ emission."""
    diffs = _verify_catalog_against_live(Path(path_str), entry_name, hermetic)
    if diffs:
        print(f"dfungen: catalog verification failed for {path_str}:", file=sys.stderr)
        for d in diffs:
            print(f"  {d}", file=sys.stderr)
        return 1
    print(f"dfungen: catalog verified ({path_str})")
    return 0


def _main(argv=None) -> int:
    """Emit to trusted caller-selected paths, like a compiler's output option."""
    parser = _build_cli_parser()
    args = parser.parse_args(argv)
    _apply_out_dir_defaults(args)
    has_emit_target = bool(
        args.emit or args.emit_kernels or args.emit_meta_cpp or args.emit_wgsl_dir or args.from_catalog
    )
    active_modes = sum([bool(args.export_catalog), bool(args.verify_catalog), has_emit_target])
    if active_modes > 1:
        parser.error("--export-catalog, --verify-catalog, and emit/--from-catalog flags are mutually exclusive")
    if args.export_catalog:
        try:
            return _run_export_catalog(args.export_catalog, bool(args.hermetic))
        except Exception as exc:
            print(f"dfungen: {exc}", file=sys.stderr)
            return 1
    if args.verify_catalog:
        try:
            return _run_verify_catalog(args.verify_catalog, args.entry_name, bool(args.hermetic))
        except Exception as exc:
            print(f"dfungen: {exc}", file=sys.stderr)
            return 1
    if not (args.emit or args.emit_kernels or args.emit_meta_cpp or args.emit_wgsl_dir):
        parser.error("at least one of --out-dir, --emit, --emit-kernels, "
                     "--emit-meta-cpp, --emit-wgsl-dir, --export-catalog, "
                     "--verify-catalog is required")
    hermetic_state = _enter_hermetic_env() if (args.hermetic and not args.from_catalog) else None
    try:
        return _run_emit_cli(args)
    except Exception as exc:
        print(f"dfungen: {exc}", file=sys.stderr)
        return 1
    finally:
        if hermetic_state is not None:
            _exit_hermetic_env(hermetic_state)


if __name__ == "__main__":
    raise SystemExit(_main())
