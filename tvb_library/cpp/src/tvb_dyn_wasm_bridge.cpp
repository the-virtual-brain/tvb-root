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
// Unified Emscripten C/C++17 WASM bridge (`tvb_dyn_core.wasm` +
// `tvb_dyn_core.mjs`) exposing:
//   - Model registry metadata introspection (all 30 stock TVB Neural Mass
//     Models + built-in NeuralODE, MOD_NEURAL_ODE = 13)
//   - Single-node RHS evaluation, 2D vector fields, 2D nullcline extraction,
//     fixed-step RK4 & deterministic seeded Stratonovich Heun integration
//   - Multi-start damped Newton equilibrium finder with exact Dual<double>
//     Jacobians and real non-symmetric eigensolver
//   - Hardened in-WASM AUTO2000 bifurcation continuation for built-in TVB
//     models (zero JS crossings, exact Dual<double> jac=1) AND custom user-typed
//     JS equations via `Module._customFunc`.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/em_js.h>
#include <emscripten/emscripten.h>
#else
#define EMSCRIPTEN_KEEPALIVE
#endif

#include "tvb/bifurcation/phase_plane_engine.hpp"
#include "tvb/bifurcation/tvb_bifurcation.hpp"

namespace {

using ::tvb::ir::ModelInfo;
using ::tvb::ir::ModelRegistry;
using ::tvb::ir::ad::NodeEvalContext;
using ::tvb::ir::ad::NodeNeuralOdeData;

bool g_has_active_neural_ode = false;
NodeNeuralOdeData g_active_neural_ode;
int g_active_neural_ode_n_modes = 1;
using ::tvb::ir::bifurcation::BranchPoint;
using ::tvb::ir::bifurcation::ContinuationConfig;
using ::tvb::ir::bifurcation::ContinuationResult;
using ::tvb::ir::bifurcation::EquilibriumPoint;
using ::tvb::ir::bifurcation::FastNodeEvaluator;
using ::tvb::ir::bifurcation::FindEquilibriaOptions;
using ::tvb::ir::bifurcation::FixedPoint2D;
using ::tvb::ir::bifurcation::Nullclines2DResult;
using ::tvb::ir::bifurcation::NullclineSegments;
using ::tvb::ir::bifurcation::SpecialPointData;
using ::tvb::ir::bifurcation::VectorField2DConfig;
using ::tvb::ir::bifurcation::VectorField2DResult;
using ::tvb::ir::bifurcation::compute_nullclines_2d;
using ::tvb::ir::bifurcation::evaluate_vector_field_2d;
using ::tvb::ir::bifurcation::find_fixed_points_2d;
using ::tvb::ir::bifurcation::integrate_node_trajectory_into;

// ---------------------------------------------------------------------------
// Heap C-string allocation helper (freed by tvb_dyn_free_str)
// ---------------------------------------------------------------------------

char *alloc_c_str(const std::string &s) {
  char *buf = static_cast<char *>(std::malloc(s.size() + 1u));
  if (buf == nullptr) return nullptr;
  std::memcpy(buf, s.data(), s.size());
  buf[s.size()] = '\0';
  return buf;
}

// ---------------------------------------------------------------------------
// NodeEvalContext & FastNodeEvaluator setup from WASM C ABI parameters
// ---------------------------------------------------------------------------

bool init_wasm_node_context(int model_id, const double *params, int n_parm,
                            const double *coupling, int n_cvar,
                            const double *local_coupling, int n_lc,
                            NodeEvalContext &ctx) {
  if (model_id == ::tvb::MOD_NEURAL_ODE) {
    if (!g_has_active_neural_ode) return false;
    ctx = NodeEvalContext::from_neural_ode(g_active_neural_ode,
                                           g_active_neural_ode_n_modes);
  } else {
    const ModelInfo *mi = ModelRegistry::instance().find_by_id(model_id);
    if (mi == nullptr) return false;
    ctx = NodeEvalContext::from_model_info(*mi);
  }
  if (ctx.ndim() <= 0) return false;

  const size_t np = static_cast<size_t>(std::max(0, ctx.n_parm));
  if (params != nullptr && n_parm > 0) {
    const size_t n_in = static_cast<size_t>(n_parm);
    if (n_in < np) return false;
    ctx.base_params.assign(params, params + n_in);
    const auto ckind = ctx.effective_codim3_arc_kind();
    if (ckind == tvb::ir::Codim3ArcKind::Codim3_6 && n_in >= np + 6u) {
      ctx.has_codim3_arc = true;
      ctx.codim3_arc_in_params = true;
    } else if (ckind == tvb::ir::Codim3ArcKind::Codim3SlowMod_12 &&
               n_in >= np + 12u) {
      ctx.has_codim3_slowmod_arcs = true;
      ctx.codim3_arc_in_params = true;
    }
  } else if (np > 0u) {
    return false;
  }

  if (coupling != nullptr && n_cvar > 0 && !ctx.coupling.empty()) {
    const size_t n_copy =
        std::min<size_t>(static_cast<size_t>(n_cvar), ctx.coupling.size());
    for (size_t i = 0; i < n_copy; ++i) ctx.coupling[i] = coupling[i];
  }

  if (local_coupling != nullptr && n_lc > 0 && !ctx.local_coupling.empty()) {
    const size_t lc_copy =
        std::min<size_t>(static_cast<size_t>(n_lc), ctx.local_coupling.size());
    for (size_t i = 0; i < lc_copy; ++i) ctx.local_coupling[i] = local_coupling[i];
  }

  return true;
}

bool init_wasm_evaluator(int model_id, const double *params, int n_parm,
                         const double *coupling, int n_cvar,
                         const double *local_coupling, int n_lc,
                         FastNodeEvaluator &ev) {
  NodeEvalContext ctx;
  if (!init_wasm_node_context(model_id, params, n_parm, coupling, n_cvar,
                              local_coupling, n_lc, ctx)) {
    return false;
  }
  return ev.init_from_context(ctx);
}

// ---------------------------------------------------------------------------
// Minimal Zero-Dependency JSON Writer
// ---------------------------------------------------------------------------

struct JsonWriter {
  std::string buf;

  void reserve(size_t n) { buf.reserve(n); }
  void raw(char c) { buf.push_back(c); }
  void raw(const char *s) { buf.append(s); }

  void key(const char *k) {
    str(k);
    buf.push_back(':');
  }

  void str(const std::string &s) { str(s.data(), s.size()); }
  void str(const char *s) { str(s ? s : "", s ? std::strlen(s) : 0u); }

  void str(const char *s, size_t len) {
    buf.push_back('"');
    for (size_t i = 0; i < len; ++i) {
      const unsigned char c = static_cast<unsigned char>(s[i]);
      switch (c) {
        case '"': buf.append("\\\""); break;
        case '\\': buf.append("\\\\"); break;
        case '\b': buf.append("\\b"); break;
        case '\f': buf.append("\\f"); break;
        case '\n': buf.append("\\n"); break;
        case '\r': buf.append("\\r"); break;
        case '\t': buf.append("\\t"); break;
        default:
          if (c < 0x20u) {
            char esc[8];
            std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(c));
            buf.append(esc);
          } else {
            buf.push_back(static_cast<char>(c));
          }
          break;
      }
    }
    buf.push_back('"');
  }

  void integer(int64_t v) { buf.append(std::to_string(v)); }

  void boolean(bool v) { buf.append(v ? "true" : "false"); }

  void null_val() { buf.append("null"); }

  void number(double v) {
    if (!std::isfinite(v)) {
      buf.append("null");
      return;
    }
    if (v == 0.0) {
      buf.push_back('0');
      return;
    }
    char tmp[32];
    std::snprintf(tmp, sizeof(tmp), "%.17g", v);
    buf.append(tmp);
  }

  void double_array(const std::vector<double> &vec) {
    buf.push_back('[');
    for (size_t i = 0; i < vec.size(); ++i) {
      if (i > 0u) buf.push_back(',');
      number(vec[i]);
    }
    buf.push_back(']');
  }

  void int_array(const std::vector<int> &vec) {
    buf.push_back('[');
    for (size_t i = 0; i < vec.size(); ++i) {
      if (i > 0u) buf.push_back(',');
      integer(vec[i]);
    }
    buf.push_back(']');
  }

  void string_array(const std::vector<std::string> &vec) {
    buf.push_back('[');
    for (size_t i = 0; i < vec.size(); ++i) {
      if (i > 0u) buf.push_back(',');
      str(vec[i]);
    }
    buf.push_back(']');
  }
};

// ---------------------------------------------------------------------------
// Minimal Zero-Dependency Recursive-Descent JSON Reader
// ---------------------------------------------------------------------------

struct JsonValue {
  enum class Type { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool bval = false;
  double nval = 0.0;
  std::string sval;
  std::vector<JsonValue> arr;
  std::map<std::string, JsonValue> obj;

  bool is_null() const { return type == Type::Null; }
  bool is_bool() const { return type == Type::Bool; }
  bool is_number() const { return type == Type::Number; }
  bool is_string() const { return type == Type::String; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }

  const JsonValue *get(const std::string &k) const {
    if (type != Type::Object) return nullptr;
    const auto it = obj.find(k);
    return (it == obj.end()) ? nullptr : &it->second;
  }

  double as_double(double def = 0.0) const {
    if (type == Type::Number) return nval;
    if (type == Type::Bool) return bval ? 1.0 : 0.0;
    return def;
  }

  int as_int(int def = 0) const {
    if (type == Type::Number) {
      if (!std::isfinite(nval)) return def;
      const double r = std::round(nval);
      if (r < static_cast<double>(std::numeric_limits<int>::min()) ||
          r > static_cast<double>(std::numeric_limits<int>::max())) {
        throw std::out_of_range("JSON: integer value out of 32-bit range");
      }
      return static_cast<int>(r);
    }
    if (type == Type::Bool) return bval ? 1 : 0;
    return def;
  }

  bool as_bool(bool def = false) const {
    if (type == Type::Bool) return bval;
    if (type == Type::Number) return nval != 0.0;
    return def;
  }
};

class JsonParser {
 public:
  static constexpr int kMaxDepth = 128;

  explicit JsonParser(const char *src) : p_(src ? src : "") {}

  JsonValue parse() {
    skip_ws();
    JsonValue v = parse_value(0);
    skip_ws();
    if (*p_ != '\0') {
      throw std::invalid_argument("JSON parse error: trailing characters");
    }
    return v;
  }

 private:
  const char *p_;

  void skip_ws() {
    while (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r') ++p_;
  }

  JsonValue parse_value(int depth) {
    if (depth > kMaxDepth) {
      throw std::invalid_argument(
          "JSON parse error: maximum nesting depth exceeded");
    }
    skip_ws();
    const char c = *p_;
    if (c == '{') return parse_object(depth + 1);
    if (c == '[') return parse_array(depth + 1);
    if (c == '"') {
      JsonValue v;
      v.type = JsonValue::Type::String;
      v.sval = parse_string();
      return v;
    }
    if (c == 't' && std::strncmp(p_, "true", 4) == 0) {
      p_ += 4;
      JsonValue v;
      v.type = JsonValue::Type::Bool;
      v.bval = true;
      return v;
    }
    if (c == 'f' && std::strncmp(p_, "false", 5) == 0) {
      p_ += 5;
      JsonValue v;
      v.type = JsonValue::Type::Bool;
      v.bval = false;
      return v;
    }
    if (c == 'n' && std::strncmp(p_, "null", 4) == 0) {
      p_ += 4;
      return JsonValue{};
    }
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
    throw std::invalid_argument("JSON parse error: unexpected token");
  }

  std::string parse_string() {
    if (*p_ != '"') throw std::invalid_argument("JSON: expected '\"'");
    ++p_;
    std::string out;
    while (*p_ != '\0') {
      const char c = *p_++;
      if (c == '"') return out;
      if (c == '\\') {
        const char e = *p_++;
        if (e == '\0') throw std::invalid_argument("JSON: unterminated escape");
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            unsigned code = 0;
            for (int k = 0; k < 4; ++k) {
              const char h = *p_++;
              code <<= 4;
              if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
              else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(10 + h - 'a');
              else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(10 + h - 'A');
              else throw std::invalid_argument("JSON: bad \\u escape");
            }
            if (code < 0x80u) {
              out.push_back(static_cast<char>(code));
            } else if (code < 0x800u) {
              out.push_back(static_cast<char>(0xC0u | (code >> 6)));
              out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
            } else {
              out.push_back(static_cast<char>(0xE0u | (code >> 12)));
              out.push_back(static_cast<char>(0x80u | ((code >> 6) & 0x3Fu)));
              out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
            }
            break;
          }
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::invalid_argument("JSON: unterminated string");
  }

  JsonValue parse_number() {
    // Enforce strict RFC 8259 JSON number grammar:
    //   number = [ "-" ] ( "0" / ( digit1-9 *DIGIT ) )
    //            [ "." 1*DIGIT ] [ ("e"/"E") ["+"/"-"] 1*DIGIT ]
    // Rejects non-JSON "-Infinity", "-NaN", "0x10", leading zeros, etc.
    const char *start = p_;
    const char *s = start;
    if (*s == '-') ++s;
    if (*s == '0') {
      ++s;
      if (*s >= '0' && *s <= '9') {
        throw std::invalid_argument("JSON: leading zero in number");
      }
      if (*s == 'x' || *s == 'X') {
        throw std::invalid_argument("JSON: hex numbers are not valid JSON");
      }
    } else if (*s >= '1' && *s <= '9') {
      ++s;
      while (*s >= '0' && *s <= '9') ++s;
    } else {
      throw std::invalid_argument("JSON: invalid number");
    }
    if (*s == '.') {
      ++s;
      if (!(*s >= '0' && *s <= '9')) {
        throw std::invalid_argument("JSON: expected digit after decimal point");
      }
      while (*s >= '0' && *s <= '9') ++s;
    }
    if (*s == 'e' || *s == 'E') {
      ++s;
      if (*s == '+' || *s == '-') ++s;
      if (!(*s >= '0' && *s <= '9')) {
        throw std::invalid_argument("JSON: expected digit in exponent");
      }
      while (*s >= '0' && *s <= '9') ++s;
    }

    char *end = nullptr;
    const double val = std::strtod(start, &end);
    if (end != s || !std::isfinite(val)) {
      throw std::invalid_argument("JSON: invalid or non-finite number");
    }
    p_ = s;
    JsonValue v;
    v.type = JsonValue::Type::Number;
    v.nval = val;
    return v;
  }

  JsonValue parse_array(int depth) {
    if (depth > kMaxDepth) {
      throw std::invalid_argument(
          "JSON parse error: maximum nesting depth exceeded");
    }
    ++p_;  // '['
    JsonValue v;
    v.type = JsonValue::Type::Array;
    skip_ws();
    if (*p_ == ']') {
      ++p_;
      return v;
    }
    while (true) {
      v.arr.push_back(parse_value(depth));
      skip_ws();
      if (*p_ == ',') {
        ++p_;
        continue;
      }
      if (*p_ == ']') {
        ++p_;
        return v;
      }
      throw std::invalid_argument("JSON: expected ',' or ']' in array");
    }
  }

  JsonValue parse_object(int depth) {
    if (depth > kMaxDepth) {
      throw std::invalid_argument(
          "JSON parse error: maximum nesting depth exceeded");
    }
    ++p_;  // '{'
    JsonValue v;
    v.type = JsonValue::Type::Object;
    skip_ws();
    if (*p_ == '}') {
      ++p_;
      return v;
    }
    while (true) {
      skip_ws();
      std::string k = parse_string();
      skip_ws();
      if (*p_ != ':') throw std::invalid_argument("JSON: expected ':'");
      ++p_;
      v.obj[std::move(k)] = parse_value(depth);
      skip_ws();
      if (*p_ == ',') {
        ++p_;
        continue;
      }
      if (*p_ == '}') {
        ++p_;
        return v;
      }
      throw std::invalid_argument("JSON: expected ',' or '}' in object");
    }
  }
};

// ---------------------------------------------------------------------------
// JSON <-> ContinuationConfig / SpecialPointData / ContinuationResult helpers
// ---------------------------------------------------------------------------

std::vector<double> json_to_f64_vec(const JsonValue &v) {
  std::vector<double> out;
  if (!v.is_array()) return out;
  out.reserve(v.arr.size());
  for (const auto &el : v.arr) {
    if (el.is_array()) {
      for (const auto &sub : el.arr) out.push_back(sub.as_double(0.0));
    } else {
      out.push_back(el.as_double(0.0));
    }
  }
  return out;
}

std::vector<int> json_to_i32_vec(const JsonValue &v) {
  std::vector<int> out;
  if (!v.is_array()) return out;
  out.reserve(v.arr.size());
  for (const auto &el : v.arr) out.push_back(el.as_int(0));
  return out;
}

SpecialPointData parse_special_point_json(const JsonValue &d) {
  SpecialPointData sp;
  if (!d.is_object()) return sp;
  if (const auto *v = d.get("lab"); v && !v->is_null()) sp.lab = v->as_int();
  if (const auto *v = d.get("itp"); v && !v->is_null()) sp.itp = v->as_int();
  if (const auto *v = d.get("ty"); v && v->is_string()) sp.ty = v->sval;
  if (const auto *v = d.get("par1"); v && !v->is_null()) sp.par1 = v->as_double();
  if (const auto *v = d.get("par2"); v && !v->is_null()) sp.par2 = v->as_double();
  if (const auto *v = d.get("period"); v && !v->is_null()) sp.period = v->as_double();
  if (const auto *v = d.get("u"); v && v->is_array()) sp.u = json_to_f64_vec(*v);
  if (const auto *v = d.get("u1_based"); v && v->is_array()) {
    sp.u1_based = json_to_f64_vec(*v);
  } else if (const auto *v2 = d.get("u1Based"); v2 && v2->is_array()) {
    sp.u1_based = json_to_f64_vec(*v2);
  }
  if (const auto *v = d.get("par"); v && v->is_array()) sp.par = json_to_f64_vec(*v);
  if (const auto *v = d.get("has_mesh"); v && !v->is_null()) sp.has_mesh = v->as_bool();
  if (const auto *v = d.get("nar"); v && !v->is_null()) sp.nar = v->as_int();
  if (const auto *v = d.get("ntst"); v && !v->is_null()) sp.ntst = v->as_int();
  if (const auto *v = d.get("ncol"); v && !v->is_null()) sp.ncol = v->as_int();
  if (const auto *v = d.get("ntpl"); v && !v->is_null()) sp.ntpl = v->as_int();
  if (const auto *v = d.get("nfpr"); v && !v->is_null()) sp.nfpr = v->as_int();
  if (const auto *v = d.get("icp"); v && v->is_array()) sp.icp = json_to_i32_vec(*v);
  if (const auto *v = d.get("rldot"); v && v->is_array()) sp.rldot = json_to_f64_vec(*v);
  if (const auto *v = d.get("t"); v && v->is_array()) sp.t = json_to_f64_vec(*v);
  if (const auto *v = d.get("ups"); v && v->is_array()) {
    sp.ups = json_to_f64_vec(*v);
    if (!sp.ups.empty()) sp.has_mesh = true;
  }
  if (const auto *v = d.get("udotps"); v && v->is_array()) {
    sp.udotps = json_to_f64_vec(*v);
  }
  return sp;
}

std::vector<float> json_to_f32_vec(const JsonValue &v) {
  std::vector<float> out;
  if (!v.is_array()) return out;
  out.reserve(v.arr.size());
  for (const auto &el : v.arr) {
    out.push_back(static_cast<float>(el.as_double(0.0)));
  }
  return out;
}

std::vector<std::string> json_to_str_vec(const JsonValue &v) {
  std::vector<std::string> out;
  if (!v.is_array()) return out;
  out.reserve(v.arr.size());
  for (const auto &el : v.arr) {
    if (!el.is_string()) {
      throw std::invalid_argument("expected array of strings");
    }
    out.push_back(el.sval);
  }
  return out;
}

NodeNeuralOdeData parse_neural_ode_json(const JsonValue &obj, int &n_modes_out) {
  if (!obj.is_object()) {
    throw std::invalid_argument("neural_ode must be a JSON object");
  }
  const auto *v_nsvar = obj.get("n_svar");
  if (v_nsvar == nullptr || !v_nsvar->is_number()) {
    throw std::invalid_argument("neural_ode missing integer 'n_svar'");
  }
  const int n_svar = v_nsvar->as_int();
  const int n_cvar = (obj.get("n_cvar") && obj.get("n_cvar")->is_number())
                         ? obj.get("n_cvar")->as_int()
                         : 0;
  int n_lc = 0;
  if (const auto *v = obj.get("n_lc"); v && v->is_number()) {
    n_lc = v->as_int();
  } else if (const auto *v2 = obj.get("n_lc_channels"); v2 && v2->is_number()) {
    n_lc = v2->as_int();
  }
  const int n_parm = (obj.get("n_parm") && obj.get("n_parm")->is_number())
                         ? obj.get("n_parm")->as_int()
                         : 0;
  n_modes_out = (obj.get("n_modes") && obj.get("n_modes")->is_number())
                    ? obj.get("n_modes")->as_int(1)
                    : 1;
  if (n_modes_out <= 0) {
    throw std::invalid_argument("neural_ode: n_modes must be > 0");
  }

  const auto *v_hd = obj.get("hidden_dims");
  if (v_hd == nullptr || !v_hd->is_array()) {
    throw std::invalid_argument("neural_ode missing array 'hidden_dims'");
  }
  const std::vector<int> hidden_dims = json_to_i32_vec(*v_hd);

  int activation = TVB_NODE_ACT_SILU;
  if (const auto *v = obj.get("activation"); v && !v->is_null()) {
    if (v->is_string()) {
      activation = NodeNeuralOdeData::parse_activation_name(v->sval);
    } else if (v->is_number()) {
      activation = v->as_int();
    } else {
      throw std::invalid_argument("neural_ode: invalid activation");
    }
  }
  float leaky_slope = 0.01f;
  if (const auto *v = obj.get("leaky_slope"); v && v->is_number()) {
    leaky_slope = static_cast<float>(v->as_double(0.01));
  }

  const auto *v_w = obj.get("weights");
  if (v_w == nullptr || !v_w->is_array()) {
    throw std::invalid_argument("neural_ode missing array 'weights'");
  }
  const std::vector<double> weights = json_to_f64_vec(*v_w);

  std::vector<std::string> parm_names;
  if (const auto *v = obj.get("parm_names"); v && v->is_array()) {
    parm_names = json_to_str_vec(*v);
  }
  std::vector<float> in_mean, in_inv_std, out_scale, out_bias;
  if (const auto *v = obj.get("in_mean"); v && v->is_array()) {
    in_mean = json_to_f32_vec(*v);
  }
  if (const auto *v = obj.get("in_inv_std"); v && v->is_array()) {
    in_inv_std = json_to_f32_vec(*v);
  }
  if (const auto *v = obj.get("out_scale"); v && v->is_array()) {
    out_scale = json_to_f32_vec(*v);
  }
  if (const auto *v = obj.get("out_bias"); v && v->is_array()) {
    out_bias = json_to_f32_vec(*v);
  }

  return NodeNeuralOdeData::build(n_svar, n_cvar, n_lc, n_parm, hidden_dims,
                                  activation, leaky_slope, weights, parm_names,
                                  in_mean, in_inv_std, out_scale, out_bias);
}

ContinuationConfig parse_config_json(
    const JsonValue &req, const std::vector<std::string> *parm_names,
    bool default_analytic_jac, const std::string &model_label = "") {
  ContinuationConfig cfg;
  cfg.use_analytic_jac = default_analytic_jac;

  auto get_i = [&](const char *k, int &dst) {
    if (const auto *v = req.get(k); v && !v->is_null()) dst = v->as_int(dst);
  };
  auto get_d = [&](const char *k, double &dst) {
    if (const auto *v = req.get(k); v && !v->is_null()) dst = v->as_double(dst);
  };
  auto get_b = [&](const char *k, bool &dst) {
    if (const auto *v = req.get(k); v && !v->is_null()) dst = v->as_bool(dst);
  };

  get_i("ips", cfg.ips);
  get_i("irs", cfg.irs);
  get_i("ilp", cfg.ilp);
  get_i("isw", cfg.isw);
  get_i("isp", cfg.isp);
  get_i("nmx", cfg.nmx);
  get_i("npr", cfg.npr);
  get_i("ntst", cfg.ntst);
  get_i("ncol", cfg.ncol);
  get_i("iad", cfg.iad);
  get_i("iads", cfg.iads);
  get_i("itmx", cfg.itmx);
  get_i("itnw", cfg.itnw);
  get_i("nwtn", cfg.nwtn);

  get_d("ds", cfg.ds);
  get_d("dsmin", cfg.dsmin);
  get_d("dsmax", cfg.dsmax);
  get_d("rl0", cfg.rl0);
  get_d("rl1", cfg.rl1);
  get_d("a0", cfg.a0);
  get_d("a1", cfg.a1);
  get_d("epsl", cfg.epsl);
  get_d("epsu", cfg.epsu);
  get_d("epss", cfg.epss);

  if (const auto *v = req.get("jac"); v && !v->is_null()) {
    cfg.use_analytic_jac = (v->as_int() != 0);
  }
  get_b("use_analytic_jac", cfg.use_analytic_jac);
  get_b("detect_codim2", cfg.detect_codim2);

  if (const auto *v = req.get("icp"); v && v->is_array()) cfg.icp = json_to_i32_vec(*v);
  if (const auto *v = req.get("iuz"); v && v->is_array()) cfg.iuz = json_to_i32_vec(*v);
  if (const auto *v = req.get("vuz"); v && v->is_array()) cfg.vuz = json_to_f64_vec(*v);

  if (const auto *v = req.get("active_param_indices"); v && v->is_array()) {
    for (const auto &el : v->arr) {
      if (el.is_string()) {
        if (parm_names == nullptr) {
          throw std::invalid_argument(
              "active_param_indices: string names require a TVB model");
        }
        const auto it =
            std::find(parm_names->begin(), parm_names->end(), el.sval);
        if (it == parm_names->end()) {
          throw std::invalid_argument("unknown parameter '" + el.sval +
                                      "' for model '" + model_label + "'");
        }
        cfg.active_param_indices.push_back(
            static_cast<int>(it - parm_names->begin()));
      } else {
        cfg.active_param_indices.push_back(el.as_int());
      }
    }
  }

  if (const auto *v = req.get("start_u"); v && v->is_array()) {
    cfg.u0 = json_to_f64_vec(*v);
  } else if (const auto *v2 = req.get("u0"); v2 && v2->is_array()) {
    cfg.u0 = json_to_f64_vec(*v2);
  }
  if (const auto *v = req.get("par0"); v && v->is_array()) {
    cfg.par0 = json_to_f64_vec(*v);
  }
  if (const auto *v = req.get("restart_sp"); v && v->is_object()) {
    cfg.has_restart_sp = true;
    cfg.restart_sp = parse_special_point_json(*v);
  }
  return cfg;
}

void write_special_point_json(JsonWriter &jw, const SpecialPointData &sp) {
  jw.raw('{');
  jw.key("lab"); jw.integer(sp.lab); jw.raw(',');
  jw.key("itp"); jw.integer(sp.itp); jw.raw(',');
  jw.key("ty"); jw.str(sp.ty); jw.raw(',');
  jw.key("par1"); jw.number(sp.par1); jw.raw(',');
  jw.key("par2"); jw.number(sp.par2); jw.raw(',');
  jw.key("period"); jw.number(sp.period); jw.raw(',');
  jw.key("u"); jw.double_array(sp.u); jw.raw(',');
  jw.key("u1_based"); jw.double_array(sp.u1_based); jw.raw(',');
  jw.key("par"); jw.double_array(sp.par); jw.raw(',');
  jw.key("has_mesh"); jw.boolean(sp.has_mesh); jw.raw(',');
  jw.key("nar"); jw.integer(sp.nar); jw.raw(',');
  jw.key("ntst"); jw.integer(sp.ntst); jw.raw(',');
  jw.key("ncol"); jw.integer(sp.ncol); jw.raw(',');
  jw.key("ntpl"); jw.integer(sp.ntpl); jw.raw(',');
  jw.key("nfpr"); jw.integer(sp.nfpr);
  if (sp.has_mesh && sp.ntpl > 0 && sp.nar > 1) {
    jw.raw(','); jw.key("icp"); jw.int_array(sp.icp);
    jw.raw(','); jw.key("rldot"); jw.double_array(sp.rldot);
    jw.raw(','); jw.key("t"); jw.double_array(sp.t);
    jw.raw(','); jw.key("ups"); jw.double_array(sp.ups);
    jw.raw(','); jw.key("udotps"); jw.double_array(sp.udotps);
  }
  jw.raw('}');
}

std::string serialize_continuation_result(const ContinuationResult &res) {
  JsonWriter jw;
  jw.reserve(4096u + res.points.size() * 256u + res.special_points.size() * 1024u);
  jw.raw('{');
  jw.key("ips"); jw.integer(res.ips); jw.raw(',');
  jw.key("isw"); jw.integer(res.isw); jw.raw(',');
  jw.key("is_2d"); jw.boolean(res.is_2d); jw.raw(',');

  const bool is_lc = (res.ips != 1 && res.ips != 0);
  jw.key("points");
  jw.raw('[');
  for (size_t i = 0; i < res.points.size(); ++i) {
    if (i > 0u) jw.raw(',');
    const BranchPoint &p = res.points[i];
    jw.raw('{');
    jw.key("par1"); jw.number(p.par1); jw.raw(',');
    jw.key("par2"); jw.number(p.par2); jw.raw(',');
    jw.key("period"); jw.number(p.period); jw.raw(',');
    jw.key("u"); jw.double_array(p.u); jw.raw(',');
    if (is_lc) {
      jw.key("u_max"); jw.double_array(p.u); jw.raw(',');
      jw.key("u_min"); jw.double_array(p.u_min); jw.raw(',');
    } else {
      jw.key("u_min"); jw.null_val(); jw.raw(',');
    }
    jw.key("eig_real"); jw.double_array(p.eig_real); jw.raw(',');
    jw.key("eig_imag"); jw.double_array(p.eig_imag); jw.raw(',');
    jw.key("stable");
    if (p.has_stability) jw.boolean(p.stable);
    else jw.null_val();
    jw.raw(',');
    jw.key("n_unstable"); jw.integer(p.n_unstable);
    jw.raw('}');
  }
  jw.raw("],");

  jw.key("special_points");
  jw.raw('[');
  for (size_t i = 0; i < res.special_points.size(); ++i) {
    if (i > 0u) jw.raw(',');
    write_special_point_json(jw, res.special_points[i]);
  }
  jw.raw("],");

  jw.key("error"); jw.str(res.error);
  jw.raw('}');
  return jw.buf;
}

std::string make_error_result_json(const std::string &msg) {
  ContinuationResult res;
  res.error = msg;
  return serialize_continuation_result(res);
}

#ifdef __EMSCRIPTEN__
EM_JS(int, js_tvb_dyn_custom_func,
      (int ndim, const double *u_ptr, const double *par_ptr, double *f_ptr), {
  const fn = Module._customFunc;
  if (typeof fn !== "function") {
    Module._lastCustomError = "Module._customFunc is not a function";
    return -1;
  }
  try {
    fn(ndim, u_ptr, par_ptr, f_ptr);
    return 0;
  } catch (e) {
    Module._lastCustomError = (e && e.message) ? String(e.message) : String(e);
    return -2;
  }
});

EM_JS(char *, js_tvb_dyn_take_last_custom_error, (), {
  const msg = Module._lastCustomError || "Error in Module._customFunc";
  Module._lastCustomError = "";
  const len = lengthBytesUTF8(msg) + 1;
  const ptr = _malloc(len);
  if (ptr) stringToUTF8(msg, ptr, len);
  return ptr;
});
#else
int js_tvb_dyn_custom_func(int, const double *, const double *, double *) {
  return -1;
}
char *js_tvb_dyn_take_last_custom_error() {
  return alloc_c_str("Module._customFunc unavailable outside Emscripten");
}
#endif

}  // namespace

extern "C" {

// ---------------------------------------------------------------------------
// Memory management for returned JSON strings
// ---------------------------------------------------------------------------

EMSCRIPTEN_KEEPALIVE
void tvb_dyn_free_str(char *ptr) {
  if (ptr != nullptr) {
    std::free(ptr);
  }
}

// Configure (or clear when spec_json is null/empty) the active NeuralODE
// payload used by UI-thread exports when model_id == MOD_NEURAL_ODE (13).
EMSCRIPTEN_KEEPALIVE
int tvb_dyn_set_neural_ode_json(const char *spec_json) {
  if (spec_json == nullptr || spec_json[0] == '\0') {
    g_has_active_neural_ode = false;
    g_active_neural_ode = NodeNeuralOdeData{};
    g_active_neural_ode_n_modes = 1;
    return 0;
  }
  try {
    JsonParser parser(spec_json);
    const JsonValue root = parser.parse();
    int n_modes = 1;
    NodeNeuralOdeData parsed = parse_neural_ode_json(root, n_modes);
    g_active_neural_ode = std::move(parsed);
    g_active_neural_ode_n_modes = n_modes;
    g_has_active_neural_ode = true;
    return 0;
  } catch (...) {
    return -1;
  }
}

// ---------------------------------------------------------------------------
// Model metadata introspection
// ---------------------------------------------------------------------------

EMSCRIPTEN_KEEPALIVE
char *tvb_dyn_list_models_json(void) {
  try {
    const std::vector<ModelInfo> models = ModelRegistry::instance().list_models();
    JsonWriter jw;
    jw.reserve(models.size() * 384u);
    jw.raw('[');
    for (size_t i = 0; i < models.size(); ++i) {
      if (i > 0u) jw.raw(',');
      const ModelInfo &m = models[i];
      jw.raw('{');
      jw.key("id"); jw.integer(m.id); jw.raw(',');
      jw.key("name"); jw.str(m.name); jw.raw(',');
      jw.key("n_svar"); jw.integer(m.n_svar); jw.raw(',');
      jw.key("n_parm"); jw.integer(m.n_parm); jw.raw(',');
      jw.key("n_modes"); jw.integer(m.n_modes); jw.raw(',');
      jw.key("n_cvar"); jw.integer(m.n_cvar); jw.raw(',');
      jw.key("n_lc_channels"); jw.integer(m.n_lc_channels); jw.raw(',');
      jw.key("derived_size"); jw.integer(m.derived_size); jw.raw(',');
      jw.key("is_handwritten"); jw.boolean(m.is_handwritten); jw.raw(',');
      jw.key("svar_names"); jw.string_array(m.svar_names); jw.raw(',');
      jw.key("parm_names"); jw.string_array(m.parm_names);
      jw.raw('}');
    }
    jw.raw(']');
    return alloc_c_str(jw.buf);
  } catch (const std::exception &e) {
    JsonWriter jw;
    jw.raw('{'); jw.key("error"); jw.str(e.what()); jw.raw('}');
    return alloc_c_str(jw.buf);
  } catch (...) {
    return alloc_c_str("{\"error\":\"tvb_dyn_list_models_json: unknown error\"}");
  }
}

// ---------------------------------------------------------------------------
// Single-node dynamics & phase-plane primitives (zero WASM->JS crossings)
// ---------------------------------------------------------------------------

EMSCRIPTEN_KEEPALIVE
int tvb_dyn_eval_f(int model_id, const double *u, const double *params,
                   int n_parm, const double *coupling, int n_cvar,
                   const double *local_coupling, int n_lc, double *f_out) {
  if (u == nullptr || f_out == nullptr) return -1;
  try {
    FastNodeEvaluator ev;
    if (!init_wasm_evaluator(model_id, params, n_parm, coupling, n_cvar,
                             local_coupling, n_lc, ev)) {
      return -2;
    }
    ev.eval(u, f_out);
    return 0;
  } catch (...) {
    return -3;
  }
}

EMSCRIPTEN_KEEPALIVE
int tvb_dyn_vector_field_2d(int model_id, const double *base_u,
                            const double *params, int n_parm,
                            const double *coupling, int n_cvar,
                            const double *local_coupling, int n_lc,
                            int ix, int iy, double x0, double x1,
                            double y0, double y1, int n_grid,
                            double *out_xyuv) {
  if (base_u == nullptr || out_xyuv == nullptr || n_grid <= 0 ||
      n_grid > 4096 || !std::isfinite(x0) || !std::isfinite(x1) ||
      !std::isfinite(y0) || !std::isfinite(y1)) {
    return -1;
  }
  try {
    NodeEvalContext ctx;
    if (!init_wasm_node_context(model_id, params, n_parm, coupling, n_cvar,
                                local_coupling, n_lc, ctx)) {
      return -2;
    }
    const int ndim = ctx.ndim();
    if (ix < 0 || ix >= ndim) return -3;

    VectorField2DConfig cfg;
    cfg.x_var = ix;
    cfg.y_var = iy;
    cfg.x_min = x0;
    cfg.x_max = x1;
    cfg.y_min = y0;
    cfg.y_max = y1;
    cfg.nx = n_grid;
    cfg.ny = n_grid;
    cfg.fixed_state.assign(base_u, base_u + static_cast<size_t>(ndim));

    const VectorField2DResult vf = evaluate_vector_field_2d(ctx, cfg);

    const double step_x =
        (n_grid > 1) ? ((x1 - x0) / static_cast<double>(n_grid - 1)) : 0.0;
    const double step_y =
        (n_grid > 1) ? ((y1 - y0) / static_cast<double>(n_grid - 1)) : 0.0;

    int out_idx = 0;
    for (int i = 0; i < n_grid; ++i) {
      const double xv = (n_grid > 1) ? (x0 + step_x * static_cast<double>(i))
                                     : (0.5 * (x0 + x1));
      for (int j = 0; j < n_grid; ++j) {
        const double yv = (n_grid > 1) ? (y0 + step_y * static_cast<double>(j))
                                       : (0.5 * (y0 + y1));
        const size_t vf_idx =
            static_cast<size_t>(j) * static_cast<size_t>(n_grid) +
            static_cast<size_t>(i);
        double *dst = out_xyuv + static_cast<size_t>(out_idx) * 4u;
        dst[0] = xv;
        dst[1] = yv;
        dst[2] = vf.u[vf_idx];
        dst[3] = vf.v[vf_idx];
        ++out_idx;
      }
    }
    return out_idx;
  } catch (...) {
    return -4;
  }
}

// Extracts linear-interpolated zero crossings of f_ix=0 and f_iy=0 over an
// n_grid x n_grid evaluation grid. Each emitted point is written as 2 doubles
// [x, y] into out_nc_x / out_nc_y (buffer capacity: 2 * max_x / 2 * max_y
// doubles). *count_x and *count_y receive the number of (x, y) points written.
EMSCRIPTEN_KEEPALIVE
int tvb_dyn_nullclines_2d(int model_id, const double *base_u,
                          const double *params, int n_parm,
                          const double *coupling, int n_cvar,
                          const double *local_coupling, int n_lc,
                          int ix, int iy, double x0, double x1,
                          double y0, double y1, int n_grid,
                          double *out_nc_x, int max_x, int *count_x,
                          double *out_nc_y, int max_y, int *count_y) {
  if (count_x != nullptr) *count_x = 0;
  if (count_y != nullptr) *count_y = 0;
  if (base_u == nullptr || n_grid < 2 || n_grid > 4096 ||
      !std::isfinite(x0) || !std::isfinite(x1) || !std::isfinite(y0) ||
      !std::isfinite(y1)) {
    return -1;
  }
  try {
    NodeEvalContext ctx;
    if (!init_wasm_node_context(model_id, params, n_parm, coupling, n_cvar,
                                local_coupling, n_lc, ctx)) {
      return -2;
    }
    const int ndim = ctx.ndim();
    if (ix < 0 || ix >= ndim) return -3;
    const bool has_y = (iy >= 0 && iy < ndim);

    VectorField2DConfig cfg;
    cfg.x_var = ix;
    cfg.y_var = iy;
    cfg.x_min = x0;
    cfg.x_max = x1;
    cfg.y_min = y0;
    cfg.y_max = y1;
    cfg.nx = n_grid;
    cfg.ny = n_grid;
    cfg.fixed_state.assign(base_u, base_u + static_cast<size_t>(ndim));

    const Nullclines2DResult nc = compute_nullclines_2d(ctx, cfg);

    auto copy_crossings = [](const NullclineSegments &seg, double *out_buf,
                             int max_pts, int *out_cnt) {
      if (out_buf == nullptr || max_pts <= 0) {
        if (out_cnt != nullptr) *out_cnt = 0;
        return;
      }
      const int cnt = std::min<int>(max_pts, static_cast<int>(seg.cross_x.size()));
      for (int k = 0; k < cnt; ++k) {
        out_buf[static_cast<size_t>(k) * 2u] = seg.cross_x[static_cast<size_t>(k)];
        out_buf[static_cast<size_t>(k) * 2u + 1u] =
            seg.cross_y[static_cast<size_t>(k)];
      }
      if (out_cnt != nullptr) *out_cnt = cnt;
    };

    copy_crossings(nc.x_nullcline, out_nc_x, max_x, count_x);
    if (has_y) {
      copy_crossings(nc.y_nullcline, out_nc_y, max_y, count_y);
    }
    return 0;
  } catch (...) {
    return -4;
  }
}

// Integrates a single node from t = 0 to t_max with fixed step dt (budget
// capped at max_steps integration steps).
//   integrator_kind == 0: deterministic RK4
//   integrator_kind == 1: Stratonovich Heun with additive noise_sigma & seed
// Writes rows [t, u_0, ..., u_{ndim-1}] into out_traj (capacity must be at
// least (max_steps + 1) * (ndim + 1) doubles). *out_n_steps receives the total
// number of trajectory rows written (including the t = 0 row).
EMSCRIPTEN_KEEPALIVE
int tvb_dyn_integrate(int model_id, const double *u0, const double *params,
                      int n_parm, const double *coupling, int n_cvar,
                      const double *local_coupling, int n_lc,
                      int integrator_kind, double dt, double t_max,
                      int max_steps, const double *noise_sigma, uint32_t seed,
                      const double *bounds_lo, const double *bounds_hi,
                      int has_bounds, double *out_traj, int *out_n_steps) {
  if (out_n_steps != nullptr) *out_n_steps = 0;
  if (u0 == nullptr || out_traj == nullptr || !std::isfinite(dt) || dt <= 0.0 ||
      !std::isfinite(t_max) || max_steps < 0) {
    return -1;
  }
  try {
    FastNodeEvaluator ev;
    if (!init_wasm_evaluator(model_id, params, n_parm, coupling, n_cvar,
                             local_coupling, n_lc, ev)) {
      return -2;
    }
    return integrate_node_trajectory_into(
        ev, u0, integrator_kind, dt, t_max, max_steps, noise_sigma, seed,
        bounds_lo, bounds_hi, has_bounds != 0, out_traj, out_n_steps);
  } catch (...) {
    return -3;
  }
}

// ---------------------------------------------------------------------------
// Equilibrium finder (exact Dual<double> Jacobian + Francis QR eigensolver)
// ---------------------------------------------------------------------------

EMSCRIPTEN_KEEPALIVE
char *tvb_dyn_find_equilibria_json(int model_id, const double *params,
                                   int n_parm, const double *coupling,
                                   int n_cvar, const double *local_coupling,
                                   int n_lc, const double *bounds_lo,
                                   const double *bounds_hi, int n_starts,
                                   int max_iter, double tol) {
  try {
    NodeEvalContext ctx;
    if (!init_wasm_node_context(model_id, params, n_parm, coupling, n_cvar,
                                local_coupling, n_lc, ctx)) {
      return alloc_c_str("{\"error\":\"invalid model_id or params\"}");
    }

    FindEquilibriaOptions opts;
    if (n_starts > 0) opts.n_starts = n_starts;
    if (max_iter > 0) opts.max_iter = max_iter;
    if (tol > 0.0) opts.tol = tol;

    if (bounds_lo != nullptr || bounds_hi != nullptr) {
      const size_t N = static_cast<size_t>(ctx.ndim());
      opts.bounds.reserve(N);
      for (size_t i = 0; i < N; ++i) {
        const double lo = (bounds_lo != nullptr && std::isfinite(bounds_lo[i]))
                              ? bounds_lo[i]
                              : -std::numeric_limits<double>::infinity();
        const double hi = (bounds_hi != nullptr && std::isfinite(bounds_hi[i]))
                              ? bounds_hi[i]
                              : std::numeric_limits<double>::infinity();
        opts.bounds.emplace_back(lo, hi);
      }
    }

    const std::vector<EquilibriumPoint> eqs =
        ::tvb::ir::bifurcation::find_equilibria_node(ctx, opts);

    JsonWriter jw;
    jw.reserve(256u + eqs.size() * 256u);
    jw.raw('[');
    for (size_t i = 0; i < eqs.size(); ++i) {
      if (i > 0u) jw.raw(',');
      const EquilibriumPoint &ep = eqs[i];
      jw.raw('{');
      jw.key("u"); jw.double_array(ep.u); jw.raw(',');
      jw.key("residual_norm"); jw.number(ep.residual_norm); jw.raw(',');
      jw.key("eig_real"); jw.double_array(ep.eig_real); jw.raw(',');
      jw.key("eig_imag"); jw.double_array(ep.eig_imag); jw.raw(',');
      jw.key("stability"); jw.str(ep.stability); jw.raw(',');
      jw.key("stable"); jw.boolean(ep.stable); jw.raw(',');
      jw.key("n_unstable"); jw.integer(ep.n_unstable);
      jw.raw('}');
    }
    jw.raw(']');
    return alloc_c_str(jw.buf);
  } catch (const std::exception &e) {
    JsonWriter jw;
    jw.raw('{'); jw.key("error"); jw.str(e.what()); jw.raw('}');
    return alloc_c_str(jw.buf);
  } catch (...) {
    return alloc_c_str("{\"error\":\"tvb_dyn_find_equilibria_json: unknown error\"}");
  }
}

// ---------------------------------------------------------------------------
// Fast in-WASM 2D (or 1D) projected slice fixed-point solver with clamped base_u
// (exact Dual<double, 8> 2x2 Jacobian slice + damped Newton + 2x2 eigenvalues)
// ---------------------------------------------------------------------------

EMSCRIPTEN_KEEPALIVE
char *tvb_dyn_find_fixed_points_2d_json(
    int model_id, const double *base_u, const double *params, int n_parm,
    const double *coupling, int n_cvar, const double *local_coupling, int n_lc,
    int ix, int iy, double x0, double x1, double y0, double y1,
    int n_grid, int max_iter, double tol) {
  if (base_u == nullptr) {
    return alloc_c_str("{\"error\":\"base_u is null\"}");
  }
  if (!std::isfinite(x0) || !std::isfinite(x1)) {
    return alloc_c_str("{\"error\":\"non-finite x bounds\"}");
  }
  try {
    NodeEvalContext ctx;
    if (!init_wasm_node_context(model_id, params, n_parm, coupling, n_cvar,
                                local_coupling, n_lc, ctx)) {
      return alloc_c_str("{\"error\":\"invalid model_id or params\"}");
    }
    const int ndim = ctx.ndim();
    if (ix < 0 || ix >= ndim) {
      return alloc_c_str("{\"error\":\"ix out of range\"}");
    }
    const bool has_y = (iy >= 0 && iy < ndim && iy != ix);
    if (has_y && (!std::isfinite(y0) || !std::isfinite(y1))) {
      return alloc_c_str("{\"error\":\"non-finite y bounds\"}");
    }
    if (n_grid > 256) {
      return alloc_c_str("{\"error\":\"n_grid exceeds maximum (256)\"}");
    }

    const int G = std::max(2, (n_grid > 0) ? n_grid : 16);
    const int n_iter_max = std::min(200, std::max(1, (max_iter > 0) ? max_iter : 40));
    const double root_tol =
        (std::isfinite(tol) && tol > 0.0) ? std::max(1e-15, tol) : 1e-9;

    VectorField2DConfig cfg;
    cfg.x_var = ix;
    cfg.y_var = iy;
    cfg.x_min = x0;
    cfg.x_max = x1;
    cfg.y_min = y0;
    cfg.y_max = y1;
    cfg.fixed_state.assign(base_u, base_u + static_cast<size_t>(ndim));

    const std::vector<FixedPoint2D> fps =
        find_fixed_points_2d(ctx, cfg, G, has_y ? G : 1, root_tol, n_iter_max);

    JsonWriter jw;
    jw.reserve(256u + fps.size() * 256u);
    jw.raw('[');
    for (size_t i = 0; i < fps.size(); ++i) {
      if (i > 0u) jw.raw(',');
      const FixedPoint2D &fp = fps[i];
      jw.raw('{');
      jw.key("x"); jw.number(fp.x); jw.raw(',');
      jw.key("y"); jw.number(fp.y); jw.raw(',');
      jw.key("u"); jw.double_array(fp.u); jw.raw(',');
      jw.key("residual_norm"); jw.number(fp.residual_norm); jw.raw(',');
      jw.key("eig_real"); jw.double_array(fp.eig_real); jw.raw(',');
      jw.key("eig_imag"); jw.double_array(fp.eig_imag); jw.raw(',');
      jw.key("stability"); jw.str(fp.classification); jw.raw(',');
      jw.key("stable"); jw.boolean(fp.stable); jw.raw(',');
      jw.key("n_unstable"); jw.integer(fp.n_unstable);
      jw.raw('}');
    }
    jw.raw(']');
    return alloc_c_str(jw.buf);
  } catch (const std::exception &e) {
    JsonWriter jw;
    jw.raw('{'); jw.key("error"); jw.str(e.what()); jw.raw('}');
    return alloc_c_str(jw.buf);
  } catch (...) {
    return alloc_c_str(
        "{\"error\":\"tvb_dyn_find_fixed_points_2d_json: unknown error\"}");
  }
}

// ---------------------------------------------------------------------------
// AUTO2000 bifurcation continuation for built-in TVB models (Dual<double> jac=1)
// ---------------------------------------------------------------------------

EMSCRIPTEN_KEEPALIVE
char *tvb_dyn_continue_node_json(const char *request_json) {
  if (request_json == nullptr) {
    return alloc_c_str(make_error_result_json("request_json is null"));
  }
  try {
    JsonParser parser(request_json);
    const JsonValue req = parser.parse();
    if (!req.is_object()) {
      return alloc_c_str(make_error_result_json("request must be a JSON object"));
    }

    bool is_neural_ode = false;
    const ModelInfo *mi = nullptr;
    if (const auto *v = req.get("model_id"); v != nullptr) {
      if (v->is_string()) {
        if (v->sval == "NeuralODE") {
          is_neural_ode = true;
        } else {
          mi = ModelRegistry::instance().find_by_name(v->sval);
        }
      } else if (v->is_number()) {
        const int mid = v->as_int();
        if (mid == ::tvb::MOD_NEURAL_ODE) {
          is_neural_ode = true;
        } else {
          mi = ModelRegistry::instance().find_by_id(mid);
        }
      }
    } else if (const auto *vn = req.get("model_name"); vn && vn->is_string()) {
      if (vn->sval == "NeuralODE") {
        is_neural_ode = true;
      } else {
        mi = ModelRegistry::instance().find_by_name(vn->sval);
      }
    }

    NodeEvalContext ctx;
    const std::vector<std::string> *parm_names_ptr = nullptr;
    std::string model_label;
    if (is_neural_ode) {
      const auto *v_no = req.get("neural_ode");
      if (v_no == nullptr || !v_no->is_object()) {
        return alloc_c_str(make_error_result_json(
            "MOD_NEURAL_ODE / 'NeuralODE' requires a 'neural_ode' object"));
      }
      int n_modes = 1;
      NodeNeuralOdeData node_data = parse_neural_ode_json(*v_no, n_modes);
      ctx = NodeEvalContext::from_neural_ode(node_data, n_modes);
      parm_names_ptr = &ctx.neural_ode.parm_names;
      model_label = "NeuralODE";
    } else {
      if (mi == nullptr) {
        return alloc_c_str(make_error_result_json("unknown or missing model_id"));
      }
      ctx = NodeEvalContext::from_model_info(*mi);
      parm_names_ptr = &mi->parm_names;
      model_label = mi->name;
    }

    if (const auto *v = req.get("nu"); v && v->is_number()) ctx.nu = v->as_int(ctx.nu);
    if (const auto *v = req.get("nv"); v && v->is_number()) ctx.nv = v->as_int(ctx.nv);

    if (const auto *vp = req.get("params"); vp != nullptr && !vp->is_null()) {
      if (vp->is_array()) {
        std::vector<double> p = json_to_f64_vec(*vp);
        if (static_cast<int>(p.size()) < ctx.n_parm) {
          return alloc_c_str(make_error_result_json(
              "params length < n_parm for model '" + model_label + "'"));
        }
        ctx.base_params = std::move(p);
        const auto ckind = ctx.effective_codim3_arc_kind();
        if (ckind == tvb::ir::Codim3ArcKind::Codim3_6 &&
            ctx.base_params.size() >= static_cast<size_t>(ctx.n_parm + 6)) {
          ctx.has_codim3_arc = true;
          ctx.codim3_arc_in_params = true;
        } else if (ckind == tvb::ir::Codim3ArcKind::Codim3SlowMod_12 &&
                   ctx.base_params.size() >= static_cast<size_t>(ctx.n_parm + 12)) {
          ctx.has_codim3_slowmod_arcs = true;
          ctx.codim3_arc_in_params = true;
        }
      } else if (vp->is_object() && parm_names_ptr != nullptr) {
        for (size_t k = 0; k < parm_names_ptr->size(); ++k) {
          if (const auto *pv = vp->get((*parm_names_ptr)[k]); pv && !pv->is_null()) {
            ctx.base_params[k] = pv->as_double();
          }
        }
      }
    }

    if (const auto *vc = req.get("coupling"); vc && vc->is_array()) {
      std::vector<double> c = json_to_f64_vec(*vc);
      const size_t n_copy = std::min(c.size(), ctx.coupling.size());
      for (size_t i = 0; i < n_copy; ++i) ctx.coupling[i] = c[i];
    }
    if (const auto *vlc = req.get("local_coupling"); vlc && vlc->is_array()) {
      std::vector<double> lc = json_to_f64_vec(*vlc);
      const size_t n_copy = std::min(lc.size(), ctx.local_coupling.size());
      for (size_t i = 0; i < n_copy; ++i) ctx.local_coupling[i] = lc[i];
    }

    const ContinuationConfig cfg = parse_config_json(
        req, parm_names_ptr, /*default_analytic_jac=*/true, model_label);
    const ContinuationResult res =
        ::tvb::ir::bifurcation::run_auto2000_node(ctx, cfg);
    return alloc_c_str(serialize_continuation_result(res));
  } catch (const std::exception &e) {
    return alloc_c_str(make_error_result_json(e.what()));
  } catch (...) {
    return alloc_c_str(
        make_error_result_json("tvb_dyn_continue_node_json: unknown error"));
  }
}

// ---------------------------------------------------------------------------
// AUTO2000 bifurcation continuation for custom JS equations (Module._customFunc)
// ---------------------------------------------------------------------------

EMSCRIPTEN_KEEPALIVE
char *tvb_dyn_continue_custom_json(const char *request_json) {
  if (request_json == nullptr) {
    return alloc_c_str(make_error_result_json("request_json is null"));
  }
  try {
    JsonParser parser(request_json);
    const JsonValue req = parser.parse();
    if (!req.is_object()) {
      return alloc_c_str(make_error_result_json("request must be a JSON object"));
    }

    int ndim = 0;
    if (const auto *v = req.get("ndim"); v && v->is_number()) {
      ndim = v->as_int();
    }
    if (ndim <= 0) {
      return alloc_c_str(make_error_result_json("ndim must be > 0"));
    }

    const ContinuationConfig cfg =
        parse_config_json(req, nullptr, /*default_analytic_jac=*/false);

    auto custom_fn = [](int n, const double *u, const double *par, double *f) {
      const int rc = js_tvb_dyn_custom_func(n, u, par, f);
      if (rc != 0) {
        char *err_c = js_tvb_dyn_take_last_custom_error();
        std::string msg = err_c ? std::string(err_c)
                                : std::string("Module._customFunc failed");
        if (err_c != nullptr) std::free(err_c);
        throw std::runtime_error(msg);
      }
    };

    const ContinuationResult res =
        ::tvb::ir::bifurcation::run_auto2000_custom(ndim, custom_fn, cfg);
    return alloc_c_str(serialize_continuation_result(res));
  } catch (const std::exception &e) {
    return alloc_c_str(make_error_result_json(e.what()));
  } catch (...) {
    return alloc_c_str(
        make_error_result_json("tvb_dyn_continue_custom_json: unknown error"));
  }
}

}  // extern "C"
