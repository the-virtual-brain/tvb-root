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
// CITATION:
// When using The Virtual Brain for scientific publications, please cite it as explained here:
// https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications

/// @file expr_vm.cpp
/// @brief Out-of-line ExprVm implementation: tokenizer, Pratt parser and
///        bytecode compiler, ExprProgram scalar/SIMD evaluation helpers,
///        structural hashing, and MSL/WGSL sweep-kernel emitters.
#include "tvb/models/expr_vm.hpp"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace tvb::models {

namespace {

/// Maximum recursive parser nesting depth permitted for a single expression.
constexpr int kMaxParseDepth = 128;
/// Maximum implicit `c_<i>` or `lc_<i>` slot index accepted when counts are inferred.
constexpr int kMaxInferredIoSlots = 256;
/// Double-precision approximation of mathematical constant pi.
constexpr double kPiConst = 3.14159265358979323846;
/// Double-precision approximation of Euler's number e.
constexpr double kEConst = 2.71828182845904523536;

/// @brief Check whether a string is a valid ASCII C-style identifier.
/// @param s Candidate identifier string.
/// @return `true` if @p s is non-empty, starts with `[A-Za-z_]`, and contains only `[A-Za-z0-9_]`.
bool is_valid_ident(const std::string &s) {
  if (s.empty()) return false;
  const unsigned char c0 = static_cast<unsigned char>(s[0]);
  if (!(std::isalpha(c0) || c0 == '_')) return false;
  for (size_t i = 1; i < s.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (!(std::isalnum(c) || c == '_')) return false;
  }
  return true;
}

/// @brief Parse a canonical indexed slot identifier such as `c_0` or `lc_12`.
/// @param name Identifier text to inspect.
/// @param prefix Required leading prefix (e.g., `"c_"` or `"lc_"`).
/// @param idx_out Parsed non-negative integer suffix written on success.
/// @return `true` if @p name matches `<prefix><nonnegative-int>` without leading zeros or overflow.
bool parse_prefixed_index(const std::string &name, const char *prefix,
                          int &idx_out) {
  const size_t plen = std::strlen(prefix);
  if (name.size() <= plen || name.compare(0, plen, prefix) != 0) {
    return false;
  }
  const size_t dlen = name.size() - plen;
  if (dlen > 1 && name[plen] == '0') return false;
  int val = 0;
  for (size_t i = plen; i < name.size(); ++i) {
    const unsigned char ch = static_cast<unsigned char>(name[i]);
    if (!std::isdigit(ch)) return false;
    if (val > 1000000) return false;
    val = val * 10 + static_cast<int>(ch - '0');
  }
  idx_out = val;
  return true;
}

/// @brief Convert a `double` to its IEEE-754 bit pattern with `-0.0` canonicalized to `+0.0`.
/// @param v Scalar constant value.
/// @return 64-bit canonical representation suitable for deduplication map keys.
uint64_t canonical_f64_bits(double v) {
  if (v == 0.0) v = 0.0;  // normalize -0.0 to +0.0
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(double));
  return bits;
}

/// Lexical token kinds produced by `tokenize()`.
enum class TokKind {
  End,
  Number,
  Ident,
  Plus,
  Minus,
  Star,
  Slash,
  Pow,
  Lt,
  Le,
  Gt,
  Ge,
  Eq,
  Ne,
  And,
  Or,
  Not,
  LParen,
  RParen,
  Comma,
};

/// Single lexical token carrying raw text, optional numeric value, and source offset.
struct Token {
  /// Token classification.
  TokKind kind = TokKind::End;
  /// Exact substring slice (or synthetic empty string for `End`).
  std::string text;
  /// Parsed finite IEEE-754 value when `kind == TokKind::Number`.
  double num_val = 0.0;
  /// Zero-based byte offset in the input expression string.
  size_t pos = 0;
};

/// @brief Lex an expression string into tokens terminated by `TokKind::End`.
/// @param expr Source expression text in Python-like infix syntax.
/// @param ctx Diagnostic label identifying the expression being compiled.
/// @return Sequence of lexical tokens ending with an `End` sentinel.
/// @throws std::invalid_argument If a numeric literal is malformed/overflows or an unexpected character appears.
/// @note Parses `"and"`, `"or"`, `"not"` as boolean operator tokens; `"if"`/`"else"` remain `Ident` tokens for `Parser::parse_ternary()`.
std::vector<Token> tokenize(const std::string &expr, const std::string &ctx) {
  std::vector<Token> out;
  const size_t n = expr.size();
  size_t i = 0;

  while (i < n) {
    const unsigned char ch = static_cast<unsigned char>(expr[i]);
    if (std::isspace(ch)) {
      ++i;
      continue;
    }

    if (std::isdigit(ch) ||
        (ch == '.' && i + 1 < n &&
         std::isdigit(static_cast<unsigned char>(expr[i + 1])))) {
      const size_t start = i;
      const char *begin_ptr = expr.c_str() + start;
      char *end_ptr = nullptr;
      errno = 0;
      const double val = std::strtod(begin_ptr, &end_ptr);
      if (end_ptr == begin_ptr) {
        throw std::invalid_argument("ExprProgram::compile (" + ctx +
                                    "): invalid numeric literal at pos " +
                                    std::to_string(start));
      }
      if (errno == ERANGE && !std::isfinite(val)) {
        throw std::invalid_argument("ExprProgram::compile (" + ctx +
                                    "): numeric literal overflow at pos " +
                                    std::to_string(start));
      }
      i = static_cast<size_t>(end_ptr - expr.c_str());
      if (i < n) {
        const unsigned char next = static_cast<unsigned char>(expr[i]);
        if (std::isalpha(next) || next == '_' || next == '.') {
          throw std::invalid_argument("ExprProgram::compile (" + ctx +
                                      "): malformed numeric literal at pos " +
                                      std::to_string(start));
        }
      }
      Token tok;
      tok.kind = TokKind::Number;
      tok.text = expr.substr(start, i - start);
      tok.num_val = val;
      tok.pos = start;
      out.push_back(std::move(tok));
      continue;
    }

    if (std::isalpha(ch) || ch == '_') {
      const size_t start = i;
      ++i;
      while (i < n) {
        const unsigned char c = static_cast<unsigned char>(expr[i]);
        if (std::isalnum(c) || c == '_') {
          ++i;
        } else {
          break;
        }
      }
      Token tok;
      tok.text = expr.substr(start, i - start);
      if (tok.text == "and") {
        tok.kind = TokKind::And;
      } else if (tok.text == "or") {
        tok.kind = TokKind::Or;
      } else if (tok.text == "not") {
        tok.kind = TokKind::Not;
      } else {
        tok.kind = TokKind::Ident;
      }
      tok.pos = start;
      out.push_back(std::move(tok));
      continue;
    }

    Token tok;
    tok.pos = i;
    if (ch == '*' && i + 1 < n && expr[i + 1] == '*') {
      tok.kind = TokKind::Pow;
      tok.text = "**";
      i += 2;
    } else if (ch == '<' && i + 1 < n && expr[i + 1] == '=') {
      tok.kind = TokKind::Le;
      tok.text = "<=";
      i += 2;
    } else if (ch == '>' && i + 1 < n && expr[i + 1] == '=') {
      tok.kind = TokKind::Ge;
      tok.text = ">=";
      i += 2;
    } else if (ch == '=' && i + 1 < n && expr[i + 1] == '=') {
      tok.kind = TokKind::Eq;
      tok.text = "==";
      i += 2;
    } else if (ch == '!' && i + 1 < n && expr[i + 1] == '=') {
      tok.kind = TokKind::Ne;
      tok.text = "!=";
      i += 2;
    } else if (ch == '&' && i + 1 < n && expr[i + 1] == '&') {
      tok.kind = TokKind::And;
      tok.text = "&&";
      i += 2;
    } else if (ch == '|' && i + 1 < n && expr[i + 1] == '|') {
      tok.kind = TokKind::Or;
      tok.text = "||";
      i += 2;
    } else {
      tok.text = std::string(1, static_cast<char>(ch));
      switch (ch) {
        case '+':
          tok.kind = TokKind::Plus;
          break;
        case '-':
          tok.kind = TokKind::Minus;
          break;
        case '*':
          tok.kind = TokKind::Star;
          break;
        case '/':
          tok.kind = TokKind::Slash;
          break;
        case '^':
          tok.kind = TokKind::Pow;
          break;
        case '<':
          tok.kind = TokKind::Lt;
          break;
        case '>':
          tok.kind = TokKind::Gt;
          break;
        case '&':
          tok.kind = TokKind::And;
          break;
        case '|':
          tok.kind = TokKind::Or;
          break;
        case '!':
        case '~':
          tok.kind = TokKind::Not;
          break;
        case '(':
          tok.kind = TokKind::LParen;
          break;
        case ')':
          tok.kind = TokKind::RParen;
          break;
        case ',':
          tok.kind = TokKind::Comma;
          break;
        default:
          throw std::invalid_argument(
              "ExprProgram::compile (" + ctx + "): unexpected character '" +
              std::string(1, static_cast<char>(ch)) + "' at pos " +
              std::to_string(i));
      }
      ++i;
    }
    out.push_back(std::move(tok));
  }

  Token eof;
  eof.kind = TokKind::End;
  eof.pos = n;
  out.push_back(std::move(eof));
  return out;
}

/// Structural key used by `DagBuilder` to intern common subexpressions (CSE).
struct NodeKey {
  /// Node opcode.
  ExprProgram::Op op;
  /// First operand node ID (or slot/constant index).
  uint32_t a;
  /// Second operand node ID.
  uint32_t b;
  /// Third operand node ID.
  uint32_t c;
  /// @brief Compare two CSE keys for structural equality.
  /// @param o Right-hand key to compare against.
  /// @return `true` when opcode and all three operand IDs match.
  bool operator==(const NodeKey &o) const noexcept {
    return op == o.op && a == o.a && b == o.b && c == o.c;
  }
};

/// SplitMix-style hash functor for `NodeKey` in `DagBuilder::cse_map_`.
struct NodeKeyHash {
  /// @brief Hash a `NodeKey` to `size_t`.
  /// @param k Node key to hash.
  /// @return Mixed 64-bit hash truncated to `size_t`.
  size_t operator()(const NodeKey &k) const noexcept {
    uint64_t h = static_cast<uint64_t>(k.op);
    h = h * 11400714819323198485ULL ^ (static_cast<uint64_t>(k.a) + 0x9e3779b97f4a7c15ULL);
    h = h * 11400714819323198485ULL ^ (static_cast<uint64_t>(k.b) + 0xbf58476d1ce4e5b9ULL);
    h = h * 11400714819323198485ULL ^ (static_cast<uint64_t>(k.c) + 0x94d049bb133111ebULL);
    return static_cast<size_t>(h ^ (h >> 32));
  }
};

/// Expression DAG builder performing constant folding, algebraic simplifications,
/// commutative operand ordering, and common-subexpression elimination (CSE).
class DagBuilder {
 public:
  /// Directed acyclic graph node representing a scalar constant, input load, or operation.
  struct Node {
    /// Operation code (`Op::Const` stores `const_idx` in @ref a and double value in @ref const_val).
    ExprProgram::Op op = ExprProgram::Op::Const;
    /// Primary input index or operand DAG node ID.
    uint32_t a = 0;
    /// Secondary operand DAG node ID.
    uint32_t b = 0;
    /// Tertiary operand DAG node ID (`Where` / `Clip`).
    uint32_t c = 0;
    /// Double-precision constant value when `op == Op::Const`.
    double const_val = 0.0;
  };

  /// @brief Intern or create a constant DAG node (normalizing `-0.0` to `+0.0`).
  /// @param val Constant scalar value.
  /// @return DAG node ID for @p val.
  uint32_t make_const(double val) {
    const uint64_t bits = canonical_f64_bits(val);
    auto it = const_map_.find(bits);
    if (it != const_map_.end()) {
      return it->second;
    }
    const uint32_t const_idx = static_cast<uint32_t>(consts_.size());
    consts_.push_back(val == 0.0 ? 0.0 : val);
    const uint32_t id = static_cast<uint32_t>(nodes_.size());
    nodes_.push_back(Node{ExprProgram::Op::Const, const_idx, 0, 0,
                          consts_.back()});
    const_map_[bits] = id;
    return id;
  }

  /// @brief Intern an input load node (`State`, `Cvar`, `Parm`, or `Lc`).
  /// @param op Input load opcode.
  /// @param idx Zero-based input slot index.
  /// @return DAG node ID referencing the input slot.
  uint32_t make_input(ExprProgram::Op op, uint32_t idx) {
    return intern_raw(op, idx, 0, 0);
  }

  /// @brief Emit or fold a unary operation node (eliminating double negation).
  /// @param op Unary opcode.
  /// @param a Operand DAG node ID.
  /// @return Folded or interned DAG node ID.
  uint32_t emit_unary(ExprProgram::Op op, uint32_t a) {
    double va = 0.0;
    if (is_const(a, va)) {
      double res = 0.0;
      if (eval_const_unary(op, va, res) && std::isfinite(res)) {
        return make_const(res);
      }
    }
    if (op == ExprProgram::Op::Neg && nodes_[a].op == ExprProgram::Op::Neg) {
      return nodes_[a].a;
    }
    return intern_raw(op, a, 0, 0);
  }

  /// @brief Emit, algebraically simplify, or constant-fold a binary operation node.
  /// @param op Binary opcode.
  /// @param a Left-hand operand DAG node ID.
  /// @param b Right-hand operand DAG node ID.
  /// @return Folded, simplified, or canonicalized CSE DAG node ID.
  /// @note Converts `Gt`/`Ge` into `Lt`/`Le` with swapped operands and orders commutative operands so `a <= b`.
  uint32_t emit_binary(ExprProgram::Op op, uint32_t a, uint32_t b) {
    double va = 0.0;
    double vb = 0.0;
    const bool ca = is_const(a, va);
    const bool cb = is_const(b, vb);
    if (ca && cb) {
      double res = 0.0;
      if (eval_const_binary(op, va, vb, res) && std::isfinite(res)) {
        return make_const(res);
      }
    }

    switch (op) {
      case ExprProgram::Op::Add:
        if (cb && vb == 0.0) return a;
        if (ca && va == 0.0) return b;
        break;
      case ExprProgram::Op::Sub:
        if (cb && vb == 0.0) return a;
        if (ca && va == 0.0) return emit_unary(ExprProgram::Op::Neg, b);
        if (a == b) return make_const(0.0);
        break;
      case ExprProgram::Op::Mul:
        if ((ca && va == 0.0 && cb && std::isfinite(vb)) ||
            (cb && vb == 0.0 && ca && std::isfinite(va))) {
          return make_const(0.0);
        }
        if (cb && vb == 1.0) return a;
        if (ca && va == 1.0) return b;
        if (cb && vb == -1.0) return emit_unary(ExprProgram::Op::Neg, a);
        if (ca && va == -1.0) return emit_unary(ExprProgram::Op::Neg, b);
        break;
      case ExprProgram::Op::Div:
        if (cb && vb == 1.0) return a;
        if (cb && vb == -1.0) return emit_unary(ExprProgram::Op::Neg, a);
        break;
      case ExprProgram::Op::Pow:
        if (cb) {
          if (vb == 0.0) return make_const(1.0);
          if (vb == 1.0) return a;
          if (vb == 2.0) return emit_unary(ExprProgram::Op::Sqr, a);
          if (vb == -1.0) {
            return emit_binary(ExprProgram::Op::Div, make_const(1.0), a);
          }
        }
        break;
      case ExprProgram::Op::Gt:
        op = ExprProgram::Op::Lt;
        std::swap(a, b);
        break;
      case ExprProgram::Op::Ge:
        op = ExprProgram::Op::Le;
        std::swap(a, b);
        break;
      default:
        break;
    }

    if (is_commutative(op) && a > b) {
      std::swap(a, b);
    }
    return intern_raw(op, a, b, 0);
  }

  /// @brief Emit or fold a ternary operation node (`Where` or `Clip`).
  /// @param op Ternary opcode.
  /// @param a First operand (`cond` for `Where`, `x` for `Clip`).
  /// @param b Second operand (`true_val` for `Where`, `lo` for `Clip`).
  /// @param c Third operand (`false_val` for `Where`, `hi` for `Clip`).
  /// @return Simplified or interned DAG node ID.
  /// @note Propagates NaN when folding constant `Clip` inputs and selects branches directly when `Where` condition is constant or arms match.
  uint32_t emit_ternary(ExprProgram::Op op, uint32_t a, uint32_t b,
                        uint32_t c) {
    if (op == ExprProgram::Op::Where) {
      double va = 0.0;
      if (is_const(a, va)) {
        return (va != 0.0) ? b : c;
      }
      if (b == c) return b;
    } else if (op == ExprProgram::Op::Clip) {
      double va = 0.0, vb = 0.0, vc = 0.0;
      if (is_const(a, va) && is_const(b, vb) && is_const(c, vc)) {
        if (std::isnan(va) || std::isnan(vb) || std::isnan(vc)) {
          return make_const(std::numeric_limits<double>::quiet_NaN());
        }
        const double clipped_lo = (va > vb) ? va : vb;
        const double res = (clipped_lo < vc) ? clipped_lo : vc;
        if (std::isfinite(res)) {
          return make_const(res);
        }
      }
    }
    return intern_raw(op, a, b, c);
  }

  /// @brief Access the ordered sequence of interned DAG nodes.
  /// @return Const reference to the internal DAG node vector.
  const std::vector<Node> &nodes() const noexcept { return nodes_; }
  /// @brief Access the deduplicated table of constant `double` values.
  /// @return Const reference to the constant pool vector.
  const std::vector<double> &consts() const noexcept { return consts_; }

 private:
  /// @brief Check whether DAG node @p id is a constant and retrieve its value.
  /// @param id DAG node ID.
  /// @param val Output constant value when @p id is `Op::Const`.
  /// @return `true` if @p id is a constant node.
  bool is_const(uint32_t id, double &val) const noexcept {
    if (nodes_[id].op == ExprProgram::Op::Const) {
      val = nodes_[id].const_val;
      return true;
    }
    return false;
  }

  /// @brief Test whether binary opcode @p op is commutative for canonical CSE ordering.
  /// @param op Opcode to classify.
  /// @return `true` for commutative operations (`Add`, `Mul`, `Min`, `Max`, `Hypot`, `Eq`, `Ne`, `And`, `Or`).
  static bool is_commutative(ExprProgram::Op op) noexcept {
    switch (op) {
      case ExprProgram::Op::Add:
      case ExprProgram::Op::Mul:
      case ExprProgram::Op::Min:
      case ExprProgram::Op::Max:
      case ExprProgram::Op::Hypot:
      case ExprProgram::Op::Eq:
      case ExprProgram::Op::Ne:
      case ExprProgram::Op::And:
      case ExprProgram::Op::Or:
        return true;
      default:
        return false;
    }
  }

  /// @brief Evaluate a unary opcode on a compile-time constant operand.
  /// @param op Unary opcode.
  /// @param a Constant scalar input.
  /// @param out Output scalar result.
  /// @return `true` if @p op is supported for unary constant folding.
  static bool eval_const_unary(ExprProgram::Op op, double a, double &out) {
    switch (op) {
      case ExprProgram::Op::Neg:
        out = -a;
        return true;
      case ExprProgram::Op::Not:
        out = (a == 0.0) ? 1.0 : 0.0;
        return true;
      case ExprProgram::Op::Sqr:
        out = a * a;
        return true;
      case ExprProgram::Op::Exp:
        out = std::exp(a);
        return true;
      case ExprProgram::Op::Log:
        out = std::log(a);
        return true;
      case ExprProgram::Op::Log10:
        out = std::log10(a);
        return true;
      case ExprProgram::Op::Log1p:
        out = std::log1p(a);
        return true;
      case ExprProgram::Op::Expm1:
        out = std::expm1(a);
        return true;
      case ExprProgram::Op::Sqrt:
        out = std::sqrt(a);
        return true;
      case ExprProgram::Op::Cbrt:
        out = std::cbrt(a);
        return true;
      case ExprProgram::Op::Sin:
        out = std::sin(a);
        return true;
      case ExprProgram::Op::Cos:
        out = std::cos(a);
        return true;
      case ExprProgram::Op::Tan:
        out = std::tan(a);
        return true;
      case ExprProgram::Op::Tanh:
        out = std::tanh(a);
        return true;
      case ExprProgram::Op::Sinh:
        out = std::sinh(a);
        return true;
      case ExprProgram::Op::Cosh:
        out = std::cosh(a);
        return true;
      case ExprProgram::Op::Atan:
        out = std::atan(a);
        return true;
      case ExprProgram::Op::Asin:
        out = std::asin(a);
        return true;
      case ExprProgram::Op::Acos:
        out = std::acos(a);
        return true;
      case ExprProgram::Op::Abs:
        out = std::fabs(a);
        return true;
      case ExprProgram::Op::Floor:
        out = std::floor(a);
        return true;
      case ExprProgram::Op::Ceil:
        out = std::ceil(a);
        return true;
      case ExprProgram::Op::Sign:
        out = std::isnan(a) ? a : ((a > 0.0) ? 1.0 : ((a < 0.0) ? -1.0 : 0.0));
        return true;
      case ExprProgram::Op::Erf:
        out = std::erf(a);
        return true;
      case ExprProgram::Op::Erfc:
        out = std::erfc(a);
        return true;
      case ExprProgram::Op::Isnan:
        out = std::isnan(a) ? 1.0 : 0.0;
        return true;
      case ExprProgram::Op::Isinf:
        out = std::isinf(a) ? 1.0 : 0.0;
        return true;
      case ExprProgram::Op::Isfinite:
        out = std::isfinite(a) ? 1.0 : 0.0;
        return true;
      default:
        return false;
    }
  }

  /// @brief Evaluate a binary opcode on compile-time constant operands.
  /// @param op Binary opcode.
  /// @param a Left constant scalar input.
  /// @param b Right constant scalar input.
  /// @param out Output scalar result.
  /// @return `true` if @p op is supported for binary constant folding.
  static bool eval_const_binary(ExprProgram::Op op, double a, double b,
                                double &out) {
    switch (op) {
      case ExprProgram::Op::Add:
        out = a + b;
        return true;
      case ExprProgram::Op::Sub:
        out = a - b;
        return true;
      case ExprProgram::Op::Mul:
        out = a * b;
        return true;
      case ExprProgram::Op::Div:
        out = a / b;
        return true;
      case ExprProgram::Op::Pow:
        out = std::pow(a, b);
        return true;
      case ExprProgram::Op::Fmod:
        out = std::fmod(a, b);
        return true;
      case ExprProgram::Op::Atan2:
        out = std::atan2(a, b);
        return true;
      case ExprProgram::Op::Copysign:
        out = std::copysign(a, b);
        return true;
      case ExprProgram::Op::Hypot:
        out = std::hypot(a, b);
        return true;
      case ExprProgram::Op::Min:
        out = (std::isnan(a) || std::isnan(b))
                  ? std::numeric_limits<double>::quiet_NaN()
                  : ((a < b) ? a : b);
        return true;
      case ExprProgram::Op::Max:
        out = (std::isnan(a) || std::isnan(b))
                  ? std::numeric_limits<double>::quiet_NaN()
                  : ((a > b) ? a : b);
        return true;
      case ExprProgram::Op::Lt:
        out = (a < b) ? 1.0 : 0.0;
        return true;
      case ExprProgram::Op::Le:
        out = (a <= b) ? 1.0 : 0.0;
        return true;
      case ExprProgram::Op::Gt:
        out = (a > b) ? 1.0 : 0.0;
        return true;
      case ExprProgram::Op::Ge:
        out = (a >= b) ? 1.0 : 0.0;
        return true;
      case ExprProgram::Op::Eq:
        out = (a == b) ? 1.0 : 0.0;
        return true;
      case ExprProgram::Op::Ne:
        out = (a != b) ? 1.0 : 0.0;
        return true;
      case ExprProgram::Op::And:
        out = (a != 0.0 && b != 0.0) ? 1.0 : 0.0;
        return true;
      case ExprProgram::Op::Or:
        out = (a != 0.0 || b != 0.0) ? 1.0 : 0.0;
        return true;
      default:
        return false;
    }
  }

  /// @brief Intern a DAG node by `(op, a, b, c)` without further simplification.
  /// @param op Node opcode.
  /// @param a First operand or index.
  /// @param b Second operand or `0`.
  /// @param c Third operand or `0`.
  /// @return Existing or newly appended DAG node ID.
  uint32_t intern_raw(ExprProgram::Op op, uint32_t a, uint32_t b, uint32_t c) {
    const NodeKey key{op, a, b, c};
    auto it = cse_map_.find(key);
    if (it != cse_map_.end()) {
      return it->second;
    }
    const uint32_t id = static_cast<uint32_t>(nodes_.size());
    nodes_.push_back(Node{op, a, b, c, 0.0});
    cse_map_[key] = id;
    return id;
  }

  std::vector<Node> nodes_;
  std::vector<double> consts_;
  std::unordered_map<uint64_t, uint32_t> const_map_;
  std::unordered_map<NodeKey, uint32_t, NodeKeyHash> cse_map_;
};

/// Recursive-descent / Pratt parser compiling token streams into `DagBuilder` nodes.
class Parser {
 public:
  /// @brief Construct a parser bound to a token stream, symbol table, and I/O range bounds.
  /// @param tokens Token stream terminated by `TokKind::End`.
  /// @param ctx Context label used in diagnostic error messages.
  /// @param builder Target DAG builder receiving folded/interned nodes.
  /// @param symtab Bound identifier table (`pi`, `e`, state, param, named cvar/lc, constants, intermediates).
  /// @param explicit_n_cvar Explicit coupling count (`< 0` if inferred dynamically from `c_<i>`).
  /// @param explicit_n_lc Explicit local-coupling channel count (`< 0` if inferred from `lc_<i>`).
  /// @param inferred_n_cvar Running maximum inferred coupling count updated during parsing.
  /// @param inferred_n_lc Running maximum inferred local-coupling channel count updated during parsing.
  Parser(const std::vector<Token> &tokens, const std::string &ctx,
         DagBuilder &builder,
         const std::unordered_map<std::string, uint32_t> &symtab,
         int explicit_n_cvar, int explicit_n_lc, int &inferred_n_cvar,
         int &inferred_n_lc)
      : tokens_(tokens),
        ctx_(ctx),
        builder_(builder),
        symtab_(symtab),
        explicit_n_cvar_(explicit_n_cvar),
        explicit_n_lc_(explicit_n_lc),
        inferred_n_cvar_(inferred_n_cvar),
        inferred_n_lc_(inferred_n_lc) {}

  /// @brief Parse the complete token stream into a single root DAG node.
  /// @return Root DAG node ID of the compiled expression.
  /// @throws std::invalid_argument If the expression is empty, malformed, or has trailing tokens.
  uint32_t parse() {
    if (peek().kind == TokKind::End) {
      throw std::invalid_argument("ExprProgram::compile (" + ctx_ +
                                  "): empty expression");
    }
    const uint32_t root = parse_ternary(0);
    if (peek().kind != TokKind::End) {
      throw std::invalid_argument("ExprProgram::compile (" + ctx_ +
                                  "): unexpected token '" + peek().text +
                                  "' at pos " + std::to_string(peek().pos));
    }
    return root;
  }

 private:
  /// @brief Return the current lookahead token without advancing.
  /// @return Current `Token` reference.
  const Token &peek() const noexcept { return tokens_[pos_]; }
  /// @brief Return one token past the current cursor (clamped to EOF).
  /// @return Next `Token` reference.
  const Token &peek_next() const noexcept {
    return tokens_[std::min(pos_ + 1, tokens_.size() - 1)];
  }
  /// @brief Return the current token and advance the cursor by one.
  /// @return Consumed `Token` reference.
  const Token &consume() noexcept { return tokens_[pos_++]; }

  /// @brief Enforce the `kMaxParseDepth` recursion cap.
  /// @param depth Current expression nesting depth.
  /// @throws std::invalid_argument When @p depth exceeds `kMaxParseDepth`.
  void check_depth(int depth) const {
    if (depth > kMaxParseDepth) {
      throw std::invalid_argument(
          "ExprProgram::compile (" + ctx_ +
          "): maximum expression nesting depth (" +
          std::to_string(kMaxParseDepth) + ") exceeded");
    }
  }

  /// @brief Parse Python-order conditional `a if cond else b`.
  /// @param depth Current expression nesting depth.
  /// @return Root DAG node ID for the conditional or inner `or` expression.
  /// @throws std::invalid_argument If `if` is not matched with `else` or depth overflows.
  uint32_t parse_ternary(int depth) {
    check_depth(depth);
    const uint32_t true_val = parse_or(depth);
    if (peek().kind == TokKind::Ident && peek().text == "if") {
      consume();
      const uint32_t cond = parse_or(depth + 1);
      if (!(peek().kind == TokKind::Ident && peek().text == "else")) {
        throw std::invalid_argument(
            "ExprProgram::compile (" + ctx_ +
            "): expected 'else' in conditional expression at pos " +
            std::to_string(peek().pos));
      }
      consume();
      const uint32_t false_val = parse_ternary(depth + 1);
      return builder_.emit_ternary(ExprProgram::Op::Where, cond, true_val,
                                   false_val);
    }
    return true_val;
  }

  /// @brief Parse left-associative boolean disjunction (`or`, `||`, `|`).
  /// @param depth Current expression nesting depth.
  /// @return DAG node ID for the disjunction expression.
  uint32_t parse_or(int depth) {
    check_depth(depth);
    uint32_t lhs = parse_and(depth);
    while (peek().kind == TokKind::Or) {
      consume();
      const uint32_t rhs = parse_and(depth);
      lhs = builder_.emit_binary(ExprProgram::Op::Or, lhs, rhs);
    }
    return lhs;
  }

  /// @brief Parse left-associative boolean conjunction (`and`, `&&`, `&`).
  /// @param depth Current expression nesting depth.
  /// @return DAG node ID for the conjunction expression.
  uint32_t parse_and(int depth) {
    check_depth(depth);
    uint32_t lhs = parse_not(depth);
    while (peek().kind == TokKind::And) {
      consume();
      const uint32_t rhs = parse_not(depth);
      lhs = builder_.emit_binary(ExprProgram::Op::And, lhs, rhs);
    }
    return lhs;
  }

  /// @brief Parse prefix boolean negation (`not`, `!`, `~`), binding looser than comparisons.
  /// @param depth Current expression nesting depth.
  /// @return DAG node ID for the negated or comparison expression.
  uint32_t parse_not(int depth) {
    check_depth(depth);
    if (peek().kind == TokKind::Not) {
      consume();
      return builder_.emit_unary(ExprProgram::Op::Not, parse_not(depth + 1));
    }
    return parse_eq(depth);
  }

  /// @brief Parse left-associative equality comparisons (`==`, `!=`).
  /// @param depth Current expression nesting depth.
  /// @return DAG node ID for the equality expression.
  uint32_t parse_eq(int depth) {
    check_depth(depth);
    uint32_t lhs = parse_rel(depth);
    while (peek().kind == TokKind::Eq || peek().kind == TokKind::Ne) {
      const TokKind op_tok = consume().kind;
      const uint32_t rhs = parse_rel(depth);
      const auto op = (op_tok == TokKind::Eq) ? ExprProgram::Op::Eq
                                              : ExprProgram::Op::Ne;
      lhs = builder_.emit_binary(op, lhs, rhs);
    }
    return lhs;
  }

  /// @brief Parse left-associative ordering comparisons (`<`, `<=`, `>`, `>=`).
  /// @param depth Current expression nesting depth.
  /// @return DAG node ID for the relational expression.
  uint32_t parse_rel(int depth) {
    check_depth(depth);
    uint32_t lhs = parse_add(depth);
    while (peek().kind == TokKind::Lt || peek().kind == TokKind::Le ||
           peek().kind == TokKind::Gt || peek().kind == TokKind::Ge) {
      const TokKind op_tok = consume().kind;
      const uint32_t rhs = parse_add(depth);
      ExprProgram::Op op = ExprProgram::Op::Lt;
      if (op_tok == TokKind::Le) op = ExprProgram::Op::Le;
      else if (op_tok == TokKind::Gt) op = ExprProgram::Op::Gt;
      else if (op_tok == TokKind::Ge) op = ExprProgram::Op::Ge;
      lhs = builder_.emit_binary(op, lhs, rhs);
    }
    return lhs;
  }

  /// @brief Parse left-associative addition and subtraction (`+`, `-`).
  /// @param depth Current expression nesting depth.
  /// @return DAG node ID for the additive expression.
  uint32_t parse_add(int depth) {
    check_depth(depth);
    uint32_t lhs = parse_mul(depth);
    while (peek().kind == TokKind::Plus || peek().kind == TokKind::Minus) {
      const TokKind op_tok = consume().kind;
      const uint32_t rhs = parse_mul(depth);
      const auto op = (op_tok == TokKind::Plus) ? ExprProgram::Op::Add
                                                : ExprProgram::Op::Sub;
      lhs = builder_.emit_binary(op, lhs, rhs);
    }
    return lhs;
  }

  /// @brief Parse left-associative multiplication and division (`*`, `/`).
  /// @param depth Current expression nesting depth.
  /// @return DAG node ID for the multiplicative expression.
  uint32_t parse_mul(int depth) {
    check_depth(depth);
    uint32_t lhs = parse_unary(depth);
    while (peek().kind == TokKind::Star || peek().kind == TokKind::Slash) {
      const TokKind op_tok = consume().kind;
      const uint32_t rhs = parse_unary(depth);
      const auto op = (op_tok == TokKind::Star) ? ExprProgram::Op::Mul
                                                : ExprProgram::Op::Div;
      lhs = builder_.emit_binary(op, lhs, rhs);
    }
    return lhs;
  }

  /// @brief Parse prefix unary arithmetic signs (`+x`, `-x`).
  /// @param depth Current expression nesting depth.
  /// @return DAG node ID for the unary or power expression.
  uint32_t parse_unary(int depth) {
    check_depth(depth);
    if (peek().kind == TokKind::Plus) {
      consume();
      return parse_unary(depth + 1);
    }
    if (peek().kind == TokKind::Minus) {
      consume();
      return builder_.emit_unary(ExprProgram::Op::Neg, parse_unary(depth + 1));
    }
    return parse_power(depth);
  }

  /// @brief Parse right-associative exponentiation (`**` / `^`).
  /// @param depth Current expression nesting depth.
  /// @return DAG node ID for the power expression.
  uint32_t parse_power(int depth) {
    check_depth(depth);
    const uint32_t base = parse_primary(depth);
    if (peek().kind == TokKind::Pow) {
      consume();
      const uint32_t exp_val = parse_unary(depth + 1);
      return builder_.emit_binary(ExprProgram::Op::Pow, base, exp_val);
    }
    return base;
  }

  /// @brief Parse numeric literals, parenthesized subexpressions, calls, or symbol references.
  /// @param depth Current expression nesting depth.
  /// @return DAG node ID for the primary expression.
  /// @throws std::invalid_argument On empty `()`, mismatched `)`, or unexpected tokens.
  uint32_t parse_primary(int depth) {
    check_depth(depth);
    const Token &tok = peek();
    if (tok.kind == TokKind::Number) {
      consume();
      return builder_.make_const(tok.num_val);
    }
    if (tok.kind == TokKind::LParen) {
      consume();
      if (peek().kind == TokKind::RParen) {
        throw std::invalid_argument("ExprProgram::compile (" + ctx_ +
                                    "): empty parentheses '()' at pos " +
                                    std::to_string(tok.pos));
      }
      const uint32_t inner = parse_ternary(depth + 1);
      if (peek().kind != TokKind::RParen) {
        throw std::invalid_argument("ExprProgram::compile (" + ctx_ +
                                    "): expected ')' before '" + peek().text +
                                    "' at pos " + std::to_string(peek().pos));
      }
      consume();
      return inner;
    }
    if (tok.kind == TokKind::Ident) {
      if (peek_next().kind == TokKind::LParen) {
        return parse_call(depth + 1);
      }
      consume();
      return resolve_identifier(tok);
    }
    throw std::invalid_argument("ExprProgram::compile (" + ctx_ +
                                "): unexpected token '" + tok.text +
                                "' at pos " + std::to_string(tok.pos));
  }

  /// @brief Parse a built-in math/logic function call and validate its arity.
  /// @param depth Current expression nesting depth.
  /// @return DAG node ID for the matched unary, binary, or ternary opcode.
  /// @throws std::invalid_argument On unknown function name, syntax error, or wrong arity.
  uint32_t parse_call(int depth) {
    check_depth(depth);
    const Token fn_tok = consume();
    consume();  // '('
    std::vector<uint32_t> args;
    if (peek().kind != TokKind::RParen) {
      while (true) {
        args.push_back(parse_ternary(depth));
        if (peek().kind == TokKind::Comma) {
          consume();
          continue;
        }
        break;
      }
    }
    if (peek().kind != TokKind::RParen) {
      throw std::invalid_argument("ExprProgram::compile (" + ctx_ +
                                  "): expected ')' in call to '" + fn_tok.text +
                                  "' at pos " + std::to_string(peek().pos));
    }
    consume();

    auto require_arity = [&](size_t expected) {
      if (args.size() != expected) {
        throw std::invalid_argument(
            "ExprProgram::compile (" + ctx_ + "): function '" + fn_tok.text +
            "' expects " + std::to_string(expected) + " argument(s), got " +
            std::to_string(args.size()));
      }
    };

    const std::string &fn = fn_tok.text;
    if (fn == "exp") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Exp, args[0]); }
    if (fn == "log") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Log, args[0]); }
    if (fn == "log10") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Log10, args[0]); }
    if (fn == "log1p") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Log1p, args[0]); }
    if (fn == "expm1") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Expm1, args[0]); }
    if (fn == "sqrt") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Sqrt, args[0]); }
    if (fn == "cbrt") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Cbrt, args[0]); }
    if (fn == "sin") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Sin, args[0]); }
    if (fn == "cos") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Cos, args[0]); }
    if (fn == "tan") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Tan, args[0]); }
    if (fn == "tanh") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Tanh, args[0]); }
    if (fn == "sinh") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Sinh, args[0]); }
    if (fn == "cosh") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Cosh, args[0]); }
    if (fn == "atan" || fn == "arctan") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Atan, args[0]); }
    if (fn == "asin" || fn == "arcsin") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Asin, args[0]); }
    if (fn == "acos" || fn == "arccos") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Acos, args[0]); }
    if (fn == "abs" || fn == "fabs") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Abs, args[0]); }
    if (fn == "floor") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Floor, args[0]); }
    if (fn == "ceil") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Ceil, args[0]); }
    if (fn == "sign") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Sign, args[0]); }
    if (fn == "erf") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Erf, args[0]); }
    if (fn == "erfc") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Erfc, args[0]); }
    if (fn == "isnan") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Isnan, args[0]); }
    if (fn == "isinf") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Isinf, args[0]); }
    if (fn == "isfinite") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Isfinite, args[0]); }
    if (fn == "logical_not") { require_arity(1); return builder_.emit_unary(ExprProgram::Op::Not, args[0]); }
    if (fn == "min" || fn == "minimum") { require_arity(2); return builder_.emit_binary(ExprProgram::Op::Min, args[0], args[1]); }
    if (fn == "max" || fn == "maximum") { require_arity(2); return builder_.emit_binary(ExprProgram::Op::Max, args[0], args[1]); }
    if (fn == "pow" || fn == "power") { require_arity(2); return builder_.emit_binary(ExprProgram::Op::Pow, args[0], args[1]); }
    if (fn == "fmod") { require_arity(2); return builder_.emit_binary(ExprProgram::Op::Fmod, args[0], args[1]); }
    if (fn == "atan2" || fn == "arctan2") { require_arity(2); return builder_.emit_binary(ExprProgram::Op::Atan2, args[0], args[1]); }
    if (fn == "copysign") { require_arity(2); return builder_.emit_binary(ExprProgram::Op::Copysign, args[0], args[1]); }
    if (fn == "hypot") { require_arity(2); return builder_.emit_binary(ExprProgram::Op::Hypot, args[0], args[1]); }
    if (fn == "logical_and") { require_arity(2); return builder_.emit_binary(ExprProgram::Op::And, args[0], args[1]); }
    if (fn == "logical_or") { require_arity(2); return builder_.emit_binary(ExprProgram::Op::Or, args[0], args[1]); }
    if (fn == "where") { require_arity(3); return builder_.emit_ternary(ExprProgram::Op::Where, args[0], args[1], args[2]); }
    if (fn == "clip") { require_arity(3); return builder_.emit_ternary(ExprProgram::Op::Clip, args[0], args[1], args[2]); }

    throw std::invalid_argument("ExprProgram::compile (" + ctx_ +
                                "): unknown function '" + fn + "' at pos " +
                                std::to_string(fn_tok.pos));
  }

  /// @brief Resolve an identifier against `symtab_` or canonical `c_<i>` / `lc_<i>` slots.
  /// @param tok Identifier token to resolve.
  /// @return DAG node ID for the symbol or input slot.
  /// @throws std::invalid_argument If the symbol is unknown or a slot index is out of bounds.
  uint32_t resolve_identifier(const Token &tok) {
    auto it = symtab_.find(tok.text);
    if (it != symtab_.end()) {
      return it->second;
    }
    int idx = -1;
    if (parse_prefixed_index(tok.text, "c_", idx)) {
      if (explicit_n_cvar_ >= 0) {
        if (idx < 0 || idx >= explicit_n_cvar_) {
          throw std::invalid_argument(
              "ExprProgram::compile (" + ctx_ + "): coupling variable '" +
              tok.text + "' out of range for n_cvar=" +
              std::to_string(explicit_n_cvar_));
        }
      } else {
        if (idx < 0 || idx >= kMaxInferredIoSlots) {
          throw std::invalid_argument(
              "ExprProgram::compile (" + ctx_ + "): coupling variable '" +
              tok.text + "' index out of range");
        }
        inferred_n_cvar_ = std::max(inferred_n_cvar_, idx + 1);
      }
      return builder_.make_input(ExprProgram::Op::Cvar,
                                 static_cast<uint32_t>(idx));
    }
    if (parse_prefixed_index(tok.text, "lc_", idx)) {
      if (explicit_n_lc_ >= 0) {
        if (idx < 0 || idx >= explicit_n_lc_) {
          throw std::invalid_argument(
              "ExprProgram::compile (" + ctx_ + "): local coupling '" +
              tok.text + "' out of range for n_lc_channels=" +
              std::to_string(explicit_n_lc_));
        }
      } else {
        if (idx < 0 || idx >= kMaxInferredIoSlots) {
          throw std::invalid_argument(
              "ExprProgram::compile (" + ctx_ + "): local coupling '" +
              tok.text + "' index out of range");
        }
        inferred_n_lc_ = std::max(inferred_n_lc_, idx + 1);
      }
      return builder_.make_input(ExprProgram::Op::Lc,
                                 static_cast<uint32_t>(idx));
    }
    throw std::invalid_argument("ExprProgram::compile (" + ctx_ +
                                "): unknown identifier '" + tok.text +
                                "' at pos " + std::to_string(tok.pos));
  }

  const std::vector<Token> &tokens_;
  const std::string &ctx_;
  DagBuilder &builder_;
  const std::unordered_map<std::string, uint32_t> &symtab_;
  int explicit_n_cvar_;
  int explicit_n_lc_;
  int &inferred_n_cvar_;
  int &inferred_n_lc_;
  size_t pos_ = 0;
};

/// 64-bit FNV-1a streaming hasher for deterministic fingerprints and structural keys.
class Fnv1a {
 public:
  /// @brief Fold a little-endian 64-bit unsigned integer into the hash state.
  /// @param v Unsigned 64-bit value to mix.
  void u64(uint64_t v) {
    for (int i = 0; i < 8; ++i) {
      h_ ^= static_cast<uint64_t>((v >> (i * 8)) & 0xFFu);
      h_ *= 1099511628211ULL;
    }
  }
  /// @brief Fold a signed 64-bit integer into the hash state.
  /// @param v Signed 64-bit integer to mix.
  void i64(int64_t v) { u64(static_cast<uint64_t>(v)); }
  /// @brief Fold a canonicalized IEEE-754 double (`-0.0` -> `+0.0`, quiet NaN normalized).
  /// @param v Floating-point scalar to mix.
  void f64(double v) {
    if (std::isnan(v)) {
      u64(0x7ff8000000000000ULL);
    } else {
      if (v == 0.0) v = 0.0;
      uint64_t b = 0;
      std::memcpy(&b, &v, sizeof(double));
      u64(b);
    }
  }
  /// @brief Fold a length-prefixed byte string into the hash state.
  /// @param s String value to hash (prefixed with byte length to avoid ambiguity).
  void str(const std::string &s) {
    u64(static_cast<uint64_t>(s.size()));
    for (unsigned char ch : s) {
      h_ ^= static_cast<uint64_t>(ch);
      h_ *= 1099511628211ULL;
    }
  }
  /// @brief Format the current 64-bit FNV-1a digest as 16 lowercase hex digits.
  /// @return 16-character hexadecimal fingerprint string.
  std::string hex() const {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(16, '0');
    uint64_t v = h_;
    for (int i = 15; i >= 0; --i) {
      out[static_cast<size_t>(i)] = kHex[v & 0xFu];
      v >>= 4;
    }
    return out;
  }

  /// @brief Apply a SplitMix64 finalizer to produce a well-dispersed 64-bit structural key.
  /// @return Finalized 64-bit hash value.
  uint64_t finish_splitmix64() const noexcept {
    uint64_t z = h_;
    z ^= z >> 30;
    z *= 0xbf58476d1ce4e5b9ULL;
    z ^= z >> 27;
    z *= 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return z;
  }

 private:
  uint64_t h_ = 14695981039346656037ULL;
};

/// @brief Compute a stable `"expr_vm:<hex>"` fingerprint across all `CustomExprModelSpec` fields.
/// @param spec Validated custom model specification.
/// @param eff_n_cvar Effective coupling variable count after slot inference.
/// @param eff_n_lc Effective local-coupling channel count after slot inference.
/// @return Prefixed hexadecimal fingerprint string uniquely identifying the model spec.
std::string compute_spec_fingerprint(const CustomExprModelSpec &spec,
                                     int eff_n_cvar, int eff_n_lc) {
  Fnv1a h;
  h.str(spec.name);
  h.i64(static_cast<int64_t>(spec.n_modes > 0 ? spec.n_modes : 1));
  h.i64(eff_n_cvar);
  h.i64(eff_n_lc);
  h.i64(spec.default_compensated_f32 ? 1 : 0);

  h.u64(spec.svar_names.size());
  for (const auto &s : spec.svar_names) h.str(s);

  h.u64(spec.parm_names.size());
  for (const auto &s : spec.parm_names) h.str(s);

  h.u64(spec.cvar_names.size());
  for (const auto &s : spec.cvar_names) h.str(s);

  h.u64(spec.cvar_indices.size());
  for (int v : spec.cvar_indices) h.i64(v);

  h.u64(spec.stvar_indices.size());
  for (int v : spec.stvar_indices) h.i64(v);

  h.u64(spec.lc_names.size());
  for (const auto &s : spec.lc_names) h.str(s);

  h.u64(spec.constants.size());
  for (const auto &kv : spec.constants) {
    h.str(kv.first);
    h.f64(kv.second);
  }

  h.u64(spec.intermediates.size());
  for (const auto &kv : spec.intermediates) {
    h.str(kv.first);
    h.str(kv.second);
  }

  h.u64(spec.dfun_exprs.size());
  for (const auto &s : spec.dfun_exprs) h.str(s);

  h.u64(spec.default_params.size());
  for (float v : spec.default_params) h.f64(static_cast<double>(v));

  h.u64(spec.sv_range_lo.size());
  for (float v : spec.sv_range_lo) h.f64(static_cast<double>(v));

  h.u64(spec.sv_range_hi.size());
  for (float v : spec.sv_range_hi) h.f64(static_cast<double>(v));

  h.u64(spec.sv_bound_lo.size());
  for (float v : spec.sv_bound_lo) h.f64(static_cast<double>(v));

  h.u64(spec.sv_bound_hi.size());
  for (float v : spec.sv_bound_hi) h.f64(static_cast<double>(v));

  h.u64(spec.state_variable_mask.size());
  for (uint8_t v : spec.state_variable_mask) h.i64(v);

  h.u64(spec.discrete_param_mask.size());
  for (uint8_t v : spec.discrete_param_mask) h.i64(v);

  h.u64(spec.local_coupling_sources.size());
  for (const auto &ls : spec.local_coupling_sources) {
    h.i64(static_cast<int64_t>(ls.kind));
    h.i64(ls.svar_a);
    h.i64(ls.svar_b);
  }
  return "expr_vm:" + h.hex();
}

}  // namespace

/// @brief Out-of-line implementation of `ExprProgram::compile()`.
/// @note Schedules reachable constants first, parameters second, and remaining inputs/compute nodes topologically.
///       Overflowing finite `double` constants saturate to +/-inf in `consts_f32_`.
std::shared_ptr<const ExprProgram> ExprProgram::compile(
    const CustomExprModelSpec &spec) {
  if (spec.name.empty()) {
    throw std::invalid_argument("ExprProgram::compile: model name must be non-empty");
  }
  if (spec.svar_names.empty()) {
    throw std::invalid_argument(
        "ExprProgram::compile: svar_names must be non-empty");
  }
  if (spec.svar_names.size() > 64u) {
    throw std::invalid_argument(
        "ExprProgram::compile: svar_names length must be <= 64");
  }
  if (spec.dfun_exprs.size() != spec.svar_names.size()) {
    throw std::invalid_argument(
        "ExprProgram::compile: dfun_exprs length (" +
        std::to_string(spec.dfun_exprs.size()) +
        ") must match svar_names length (" +
        std::to_string(spec.svar_names.size()) + ")");
  }

  const int n_svar = static_cast<int>(spec.svar_names.size());
  const int n_parm = static_cast<int>(spec.parm_names.size());

  if (spec.n_cvar > 64) {
    throw std::invalid_argument("ExprProgram::compile: n_cvar must be <= 64");
  }
  if (spec.n_cvar >= 0) {
    if (spec.cvar_names.size() > static_cast<size_t>(spec.n_cvar)) {
      throw std::invalid_argument(
          "ExprProgram::compile: cvar_names length exceeds n_cvar");
    }
    if (spec.cvar_indices.size() > static_cast<size_t>(spec.n_cvar)) {
      throw std::invalid_argument(
          "ExprProgram::compile: cvar_indices length exceeds n_cvar");
    }
  }
  for (int idx : spec.cvar_indices) {
    if (idx < 0 || idx >= n_svar) {
      throw std::out_of_range(
          "ExprProgram::compile: cvar_indices entry out of range");
    }
  }
  for (int idx : spec.stvar_indices) {
    if (idx < 0 || idx >= n_svar) {
      throw std::out_of_range(
          "ExprProgram::compile: stvar_indices entry out of range");
    }
  }
  if (spec.n_lc_channels >= 0) {
    if (spec.lc_names.size() > static_cast<size_t>(spec.n_lc_channels)) {
      throw std::invalid_argument(
          "ExprProgram::compile: lc_names length exceeds n_lc_channels");
    }
    if (spec.local_coupling_sources.size() >
        static_cast<size_t>(spec.n_lc_channels)) {
      throw std::invalid_argument(
          "ExprProgram::compile: local_coupling_sources length exceeds n_lc_channels");
    }
  }
  for (const auto &ls : spec.local_coupling_sources) {
    if (ls.svar_a < 0 || ls.svar_a >= n_svar) {
      throw std::out_of_range(
          "ExprProgram::compile: local_coupling_sources svar_a out of range");
    }
    if (ls.kind == tvb::ir::LocalSourceKind::StateDiff &&
        (ls.svar_b < 0 || ls.svar_b >= n_svar)) {
      throw std::out_of_range(
          "ExprProgram::compile: local_coupling_sources svar_b out of range");
    }
  }
  if (!spec.default_params.empty() &&
      spec.default_params.size() != static_cast<size_t>(n_parm)) {
    throw std::invalid_argument(
        "ExprProgram::compile: default_params length must be 0 or n_parm");
  }
  if (!spec.sv_range_lo.empty() &&
      spec.sv_range_lo.size() != static_cast<size_t>(n_svar)) {
    throw std::invalid_argument(
        "ExprProgram::compile: sv_range_lo length must be 0 or n_svar");
  }
  if (!spec.sv_range_hi.empty() &&
      spec.sv_range_hi.size() != static_cast<size_t>(n_svar)) {
    throw std::invalid_argument(
        "ExprProgram::compile: sv_range_hi length must be 0 or n_svar");
  }
  if (!spec.sv_bound_lo.empty() &&
      spec.sv_bound_lo.size() != static_cast<size_t>(n_svar)) {
    throw std::invalid_argument(
        "ExprProgram::compile: sv_bound_lo length must be 0 or n_svar");
  }
  if (!spec.sv_bound_hi.empty() &&
      spec.sv_bound_hi.size() != static_cast<size_t>(n_svar)) {
    throw std::invalid_argument(
        "ExprProgram::compile: sv_bound_hi length must be 0 or n_svar");
  }
  if (!spec.state_variable_mask.empty() &&
      spec.state_variable_mask.size() != static_cast<size_t>(n_svar)) {
    throw std::invalid_argument(
        "ExprProgram::compile: state_variable_mask length must be 0 or n_svar");
  }
  if (!spec.discrete_param_mask.empty() &&
      spec.discrete_param_mask.size() != static_cast<size_t>(n_parm)) {
    throw std::invalid_argument(
        "ExprProgram::compile: discrete_param_mask length must be 0 or n_parm");
  }

  DagBuilder builder;
  std::unordered_map<std::string, uint32_t> symtab;
  std::unordered_set<std::string> user_syms;

  auto register_symbol = [&](const std::string &name, uint32_t node_id,
                             const char *kind) {
    if (!is_valid_ident(name) || name == "and" || name == "or" ||
        name == "not" || name == "if" || name == "else") {
      throw std::invalid_argument(
          std::string("ExprProgram::compile: invalid or reserved ") + kind +
          " identifier '" + name + "'");
    }
    if (!user_syms.insert(name).second) {
      throw std::invalid_argument(
          std::string("ExprProgram::compile: duplicate identifier '") + name +
          "' (" + kind + ")");
    }
    symtab[name] = node_id;
  };

  symtab["pi"] = builder.make_const(kPiConst);
  symtab["e"] = builder.make_const(kEConst);

  for (int i = 0; i < n_svar; ++i) {
    register_symbol(spec.svar_names[static_cast<size_t>(i)],
                    builder.make_input(Op::State, static_cast<uint32_t>(i)),
                    "state variable");
  }
  for (int i = 0; i < n_parm; ++i) {
    register_symbol(spec.parm_names[static_cast<size_t>(i)],
                    builder.make_input(Op::Parm, static_cast<uint32_t>(i)),
                    "parameter");
  }
  for (size_t i = 0; i < spec.cvar_names.size(); ++i) {
    const std::string &cname = spec.cvar_names[i];
    if (!is_valid_ident(cname)) {
      throw std::invalid_argument(
          "ExprProgram::compile: invalid cvar identifier '" + cname + "'");
    }
    int c_idx = -1;
    if (parse_prefixed_index(cname, "c_", c_idx) &&
        static_cast<size_t>(c_idx) != i) {
      throw std::invalid_argument(
          "ExprProgram::compile: cvar_names[" + std::to_string(i) + "] = '" +
          cname + "' conflicts with indexed coupling slot c_" +
          std::to_string(c_idx));
    }
    register_symbol(cname,
                    builder.make_input(Op::Cvar, static_cast<uint32_t>(i)),
                    "coupling variable");
  }
  for (size_t i = 0; i < spec.lc_names.size(); ++i) {
    const std::string &lname = spec.lc_names[i];
    if (!is_valid_ident(lname)) {
      throw std::invalid_argument(
          "ExprProgram::compile: invalid lc identifier '" + lname + "'");
    }
    int l_idx = -1;
    if (parse_prefixed_index(lname, "lc_", l_idx) &&
        static_cast<size_t>(l_idx) != i) {
      throw std::invalid_argument(
          "ExprProgram::compile: lc_names[" + std::to_string(i) + "] = '" +
          lname + "' conflicts with indexed local coupling slot lc_" +
          std::to_string(l_idx));
    }
    register_symbol(lname,
                    builder.make_input(Op::Lc, static_cast<uint32_t>(i)),
                    "local coupling variable");
  }
  for (const auto &kv : spec.constants) {
    if (!std::isfinite(kv.second)) {
      throw std::invalid_argument(
          "ExprProgram::compile: constant '" + kv.first + "' must be finite");
    }
    register_symbol(kv.first, builder.make_const(kv.second), "constant");
  }

  int inferred_n_cvar = std::max<int>(
      0, static_cast<int>(
             std::max(spec.cvar_names.size(), spec.cvar_indices.size())));
  int inferred_n_lc = std::max<int>(
      0, static_cast<int>(std::max(spec.lc_names.size(),
                                   spec.local_coupling_sources.size())));

  for (size_t i = 0; i < spec.intermediates.size(); ++i) {
    const std::string &tmp_name = spec.intermediates[i].first;
    const std::string &tmp_expr = spec.intermediates[i].second;
    const std::string ctx = "intermediate '" + tmp_name + "'";
    const std::vector<Token> toks = tokenize(tmp_expr, ctx);
    Parser parser(toks, ctx, builder, symtab, spec.n_cvar, spec.n_lc_channels,
                  inferred_n_cvar, inferred_n_lc);
    const uint32_t node_id = parser.parse();
    register_symbol(tmp_name, node_id, "intermediate");
  }

  std::vector<uint32_t> root_nodes(static_cast<size_t>(n_svar));
  for (int sv = 0; sv < n_svar; ++sv) {
    const std::string &sname = spec.svar_names[static_cast<size_t>(sv)];
    const std::string &sexpr = spec.dfun_exprs[static_cast<size_t>(sv)];
    const std::string ctx = "dfun[" + sname + "]";
    const std::vector<Token> toks = tokenize(sexpr, ctx);
    Parser parser(toks, ctx, builder, symtab, spec.n_cvar, spec.n_lc_channels,
                  inferred_n_cvar, inferred_n_lc);
    root_nodes[static_cast<size_t>(sv)] = parser.parse();
  }

  const int eff_n_cvar = (spec.n_cvar >= 0) ? spec.n_cvar : inferred_n_cvar;
  const int eff_n_lc =
      (spec.n_lc_channels >= 0) ? spec.n_lc_channels : inferred_n_lc;

  // Reachability / Dead-Code Elimination from root_nodes.
  const auto &dag = builder.nodes();
  const auto &dag_consts = builder.consts();
  std::vector<uint8_t> reachable(dag.size(), 0u);
  std::vector<uint32_t> stack = root_nodes;
  while (!stack.empty()) {
    const uint32_t nid = stack.back();
    stack.pop_back();
    if (reachable[nid] != 0u) continue;
    reachable[nid] = 1u;
    const auto &nd = dag[nid];
    switch (nd.op) {
      case Op::Const:
      case Op::State:
      case Op::Cvar:
      case Op::Parm:
      case Op::Lc:
        break;
      case Op::Neg:
      case Op::Not:
      case Op::Sqr:
      case Op::Exp:
      case Op::Log:
      case Op::Log10:
      case Op::Log1p:
      case Op::Expm1:
      case Op::Sqrt:
      case Op::Cbrt:
      case Op::Sin:
      case Op::Cos:
      case Op::Tan:
      case Op::Tanh:
      case Op::Sinh:
      case Op::Cosh:
      case Op::Atan:
      case Op::Asin:
      case Op::Acos:
      case Op::Abs:
      case Op::Floor:
      case Op::Ceil:
      case Op::Sign:
      case Op::Erf:
      case Op::Erfc:
      case Op::Isnan:
      case Op::Isinf:
      case Op::Isfinite:
        stack.push_back(nd.a);
        break;
      case Op::Add:
      case Op::Sub:
      case Op::Mul:
      case Op::Div:
      case Op::Pow:
      case Op::Fmod:
      case Op::Atan2:
      case Op::Copysign:
      case Op::Hypot:
      case Op::Min:
      case Op::Max:
      case Op::Lt:
      case Op::Le:
      case Op::Gt:
      case Op::Ge:
      case Op::Eq:
      case Op::Ne:
      case Op::And:
      case Op::Or:
        stack.push_back(nd.a);
        stack.push_back(nd.b);
        break;
      case Op::Where:
      case Op::Clip:
        stack.push_back(nd.a);
        stack.push_back(nd.b);
        stack.push_back(nd.c);
        break;
    }
  }

  // Schedule reachable nodes into:
  //   [0, n_const_instrs_): Const
  //   [n_const_instrs_, n_const_instrs_ + n_parm_instrs_): Parm
  //   [...): State / Cvar / Lc / compute in topological order.
  std::vector<uint32_t> old_to_reg(dag.size(), 0u);
  auto prog = std::shared_ptr<ExprProgram>(new ExprProgram());
  prog->n_svar_ = n_svar;
  prog->n_cvar_ = eff_n_cvar;
  prog->n_parm_ = n_parm;
  prog->n_lc_ = eff_n_lc;

  for (size_t nid = 0; nid < dag.size(); ++nid) {
    if (!reachable[nid] || dag[nid].op != Op::Const) continue;
    const uint32_t reg = static_cast<uint32_t>(prog->instrs_.size());
    const uint32_t cidx = static_cast<uint32_t>(prog->consts_f64_.size());
    const double val = dag_consts[dag[nid].a];
    prog->consts_f64_.push_back(val);
    float val_f32 = 0.0f;
    if (std::isfinite(val) &&
        std::fabs(val) >
            static_cast<double>(std::numeric_limits<float>::max())) {
      val_f32 = std::signbit(val) ? -std::numeric_limits<float>::infinity()
                                  : std::numeric_limits<float>::infinity();
    } else {
      val_f32 = static_cast<float>(val);
    }
    prog->consts_f32_.push_back(val_f32);
    prog->instrs_.push_back(Instr{Op::Const, reg, cidx, 0, 0});
    old_to_reg[nid] = reg;
  }
  prog->n_const_instrs_ = static_cast<int>(prog->instrs_.size());

  for (size_t nid = 0; nid < dag.size(); ++nid) {
    if (!reachable[nid] || dag[nid].op != Op::Parm) continue;
    const uint32_t reg = static_cast<uint32_t>(prog->instrs_.size());
    prog->instrs_.push_back(Instr{Op::Parm, reg, dag[nid].a, 0, 0});
    old_to_reg[nid] = reg;
  }
  prog->n_parm_instrs_ =
      static_cast<int>(prog->instrs_.size()) - prog->n_const_instrs_;

  for (size_t nid = 0; nid < dag.size(); ++nid) {
    if (!reachable[nid]) continue;
    const auto &nd = dag[nid];
    if (nd.op == Op::Const || nd.op == Op::Parm) continue;
    const uint32_t reg = static_cast<uint32_t>(prog->instrs_.size());
    Instr ins{};
    ins.op = nd.op;
    ins.dst = reg;
    switch (nd.op) {
      case Op::State:
      case Op::Cvar:
      case Op::Lc:
        ins.a = nd.a;
        break;
      case Op::Neg:
      case Op::Not:
      case Op::Sqr:
      case Op::Exp:
      case Op::Log:
      case Op::Log10:
      case Op::Log1p:
      case Op::Expm1:
      case Op::Sqrt:
      case Op::Cbrt:
      case Op::Sin:
      case Op::Cos:
      case Op::Tan:
      case Op::Tanh:
      case Op::Sinh:
      case Op::Cosh:
      case Op::Atan:
      case Op::Asin:
      case Op::Acos:
      case Op::Abs:
      case Op::Floor:
      case Op::Ceil:
      case Op::Sign:
      case Op::Erf:
      case Op::Erfc:
      case Op::Isnan:
      case Op::Isinf:
      case Op::Isfinite:
        ins.a = old_to_reg[nd.a];
        break;
      case Op::Add:
      case Op::Sub:
      case Op::Mul:
      case Op::Div:
      case Op::Pow:
      case Op::Fmod:
      case Op::Atan2:
      case Op::Copysign:
      case Op::Hypot:
      case Op::Min:
      case Op::Max:
      case Op::Lt:
      case Op::Le:
      case Op::Gt:
      case Op::Ge:
      case Op::Eq:
      case Op::Ne:
      case Op::And:
      case Op::Or:
        ins.a = old_to_reg[nd.a];
        ins.b = old_to_reg[nd.b];
        break;
      case Op::Where:
      case Op::Clip:
        ins.a = old_to_reg[nd.a];
        ins.b = old_to_reg[nd.b];
        ins.c = old_to_reg[nd.c];
        break;
      default:
        break;
    }
    prog->instrs_.push_back(ins);
    old_to_reg[nid] = reg;
  }

  prog->n_regs_ = static_cast<int>(prog->instrs_.size());
  prog->out_regs_.resize(static_cast<size_t>(n_svar));
  for (int sv = 0; sv < n_svar; ++sv) {
    prog->out_regs_[static_cast<size_t>(sv)] =
        old_to_reg[root_nodes[static_cast<size_t>(sv)]];
  }
  prog->fingerprint_ = compute_spec_fingerprint(spec, eff_n_cvar, eff_n_lc);

  {
    Fnv1a sh;
    sh.i64(prog->n_svar_);
    sh.i64(prog->n_cvar_);
    sh.i64(prog->n_parm_);
    sh.i64(prog->n_lc_);
    sh.i64(prog->n_regs_);
    sh.i64(prog->n_const_instrs_);
    sh.i64(prog->n_parm_instrs_);
    sh.u64(prog->consts_f64_.size());
    for (double cv : prog->consts_f64_) {
      sh.f64(cv);
    }
    sh.u64(prog->instrs_.size());
    for (const Instr &ins : prog->instrs_) {
      sh.u64(static_cast<uint64_t>(ins.op));
      sh.u64(static_cast<uint64_t>(ins.dst));
      sh.u64(static_cast<uint64_t>(ins.a));
      sh.u64(static_cast<uint64_t>(ins.b));
      sh.u64(static_cast<uint64_t>(ins.c));
    }
    sh.u64(prog->out_regs_.size());
    for (uint32_t reg_idx : prog->out_regs_) {
      sh.u64(static_cast<uint64_t>(reg_idx));
    }
    prog->structural_hash_ = sh.finish_splitmix64();
  }

  return prog;
}

namespace {

/// @brief Format a 32-bit float constant literal for WGSL or MSL shader emission.
/// @param v Scalar float constant.
/// @param is_msl Select Metal (`true`) vs WGSL (`false`) literal syntax.
/// @param rz_arg Shader identifier supplying runtime zero (`"rz"`) for non-finite helper calls.
/// @return Shader expression string formatted in `std::locale::classic()`.
/// @note Emits `f32_nan(rz)`/`f32_pos_inf(rz)`/`f32_neg_inf(rz)` for non-finite values and preserves `-0.0`.
std::string fmt_f32_lit(float v, bool is_msl, const char *rz_arg) {
  if (std::isnan(v)) {
    return std::string("f32_nan(") + rz_arg + ")";
  }
  if (std::isinf(v)) {
    return std::signbit(v) ? (std::string("f32_neg_inf(") + rz_arg + ")")
                           : (std::string("f32_pos_inf(") + rz_arg + ")");
  }
  if (v == 0.0f) {
    if (std::signbit(v)) return is_msl ? "-0.0f" : "-0.0";
    return is_msl ? "0.0f" : "0.0";
  }
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << std::setprecision(9) << v;
  std::string s = oss.str();
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
      s.find('E') == std::string::npos) {
    s += ".0";
  }
  if (is_msl) s += "f";
  return s;
}

/// @brief Format a `double` constant as an emulated `fp64` hi/lo pair for WGSL or MSL.
/// @param v Double-precision scalar constant.
/// @param is_msl Select `metal::float2` (`true`) vs `vec2<f32>` (`false`).
/// @param rz_arg Shader identifier supplying runtime zero (`"rz"`) for non-finite helper calls.
/// @return Shader `fp64` constructor or non-finite helper expression string.
/// @note Values exceeding `float::max()` saturate to `fp64_pos_inf`/`fp64_neg(fp64_pos_inf(...))`.
std::string fmt_fp64_lit(double v, bool is_msl, const char *rz_arg) {
  if (std::isnan(v)) {
    return std::string("fp64_nan(") + rz_arg + ")";
  }
  if (std::isinf(v)) {
    return std::signbit(v)
               ? (std::string("fp64_neg(fp64_pos_inf(") + rz_arg + "))")
               : (std::string("fp64_pos_inf(") + rz_arg + ")");
  }
  if (std::fabs(v) > static_cast<double>(std::numeric_limits<float>::max())) {
    return std::signbit(v)
               ? (std::string("fp64_neg(fp64_pos_inf(") + rz_arg + "))")
               : (std::string("fp64_pos_inf(") + rz_arg + ")");
  }
  const float hi = static_cast<float>(v);
  if (!std::isfinite(hi)) {
    return std::signbit(v)
               ? (std::string("fp64_neg(fp64_pos_inf(") + rz_arg + "))")
               : (std::string("fp64_pos_inf(") + rz_arg + ")");
  }
  const float lo = static_cast<float>(v - static_cast<double>(hi));
  const std::string ctor = is_msl ? "metal::float2(" : "vec2<f32>(";
  return ctor + fmt_f32_lit(hi, is_msl, rz_arg) + ", " +
         fmt_f32_lit(lo, is_msl, rz_arg) + ")";
}

/// @brief Emit the shared WGSL sweep arena bindings, IEEE-754 f32 helpers, and `fp64` emulation preamble.
/// @param os Destination output string stream.
void emit_wgsl_preamble(std::ostringstream &os) {
  os << R"WGSL(// Auto-generated WGSL compute kernel from ExprProgram
struct DirectoryUBO {
  dims: vec4<u32>,
  counts: vec4<u32>,
  flags: vec4<u32>,
  tables_off: vec4<u32>,
  feat_tables_off: vec4<u32>,
  scratch_off: vec4<u32>,
  feat_cfg: vec4<u32>,
  band_bits: vec4<u32>,
};

struct PushConstants {
  idx0: u32, idx1: u32, idx2: u32, idx3: u32,
  u0: u32, u1: u32, f0: u32, f1: u32,
  u2: u32, u3: u32, pad0: u32, pad1: u32,
  pad2: u32, pad3: u32, pad4: u32, pad5: u32,
};

@group(0) @binding(0) var<storage, read> static_words: array<u32>;
@group(0) @binding(1) var<storage, read_write> sim_words: array<u32>;
@group(0) @binding(2) var<storage, read_write> mf_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_words: array<u32>;
@group(0) @binding(4) var<storage, read_write> flags_words: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> ubo: DirectoryUBO;
@group(0) @binding(6) var<uniform> pc: PushConstants;

const K_SUBNET_DESC_WORDS: u32 = 64u;

fn runtime_zero_u32() -> u32 { return ubo.scratch_off.x; }
fn sn_desc(s: u32, field: u32) -> u32 {
  return static_words[ubo.tables_off.x + s * K_SUBNET_DESC_WORDS + field];
}
fn sim_f32(off: u32) -> f32 { return bitcast<f32>(sim_words[off]); }
fn sim_store_f32(off: u32, v: f32) { sim_words[off] = bitcast<u32>(v); }
fn flag_mark_nonfinite(row: u32) {
  atomicOr(&flags_words[ubo.scratch_off.x + row], 1u);
}

fn dfun_stage_offsets(s: u32, stage: u32, x_base_out: ptr<function, u32>, dx_base_out: ptr<function, u32>) {
  if (stage == 0u) {
    *x_base_out = sn_desc(s, 45u);
    *dx_base_out = sn_desc(s, 47u);
  } else {
    *x_base_out = sn_desc(s, 46u);
    if (stage == 1u || stage == 2u) {
      *dx_base_out = sn_desc(s, 48u);
    } else if (stage == 3u) {
      *dx_base_out = sn_desc(s, 49u);
    } else {
      *dx_base_out = sn_desc(s, 50u);
    }
  }
}

fn f32_signbit(x: f32) -> bool { return (bitcast<u32>(x) >> 31u) != 0u; }
fn f32_isnan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7FFFFFFFu) > 0x7F800000u; }
fn f32_isinf(x: f32) -> bool { return (bitcast<u32>(x) & 0x7FFFFFFFu) == 0x7F800000u; }
fn f32_isfinite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7F800000u) != 0x7F800000u; }
fn f32_nan(rz: u32) -> f32 { return bitcast<f32>(0x7FC00000u | rz); }
fn f32_pos_inf(rz: u32) -> f32 { return bitcast<f32>(0x7F800000u | rz); }
fn f32_neg_inf(rz: u32) -> f32 { return bitcast<f32>(0xFF800000u | rz); }

fn tvb_fmin_f(a: f32, b: f32, rz: u32) -> f32 {
  if (f32_isnan(a) || f32_isnan(b)) { return f32_nan(rz); }
  return select(b, a, a < b);
}
fn tvb_fmax_f(a: f32, b: f32, rz: u32) -> f32 {
  if (f32_isnan(a) || f32_isnan(b)) { return f32_nan(rz); }
  return select(b, a, a > b);
}
fn tvb_sign_f(v: f32) -> f32 {
  if (f32_isnan(v)) { return v; }
  if (v > 0.0) { return 1.0; }
  if (v < 0.0) { return -1.0; }
  return 0.0;
}
fn tvb_copysign_f(a: f32, b: f32) -> f32 {
  return bitcast<f32>((bitcast<u32>(a) & 0x7FFFFFFFu) | (bitcast<u32>(b) & 0x80000000u));
}
fn tvb_fmod_f(a: f32, b: f32, rz: u32) -> f32 {
  if (f32_isnan(a) || f32_isnan(b) || b == 0.0 || f32_isinf(a)) { return f32_nan(rz); }
  if (f32_isinf(b)) { return a; }
  return a - b * trunc(a / b);
}
fn tvb_pow_f(b: f32, e: f32, rz: u32) -> f32 {
  if (e == 0.0) { return 1.0; }
  if (b == 1.0) { return 1.0; }
  if (f32_isnan(b) || f32_isnan(e)) { return f32_nan(rz); }
  if (f32_isinf(e)) {
    let ab: f32 = abs(b);
    if (ab == 1.0) { return 1.0; }
    if (e > 0.0) { return select(0.0, f32_pos_inf(rz), ab > 1.0); }
    return select(0.0, f32_pos_inf(rz), ab < 1.0);
  }
  if (b == 0.0) { return select(f32_pos_inf(rz), 0.0, e > 0.0); }
  if (f32_isinf(b) && b < 0.0) {
    let ei: f32 = round(e);
    let odd: bool = (ei == e) && (round(ei * 0.5) != ei * 0.5);
    let mag: f32 = select(0.0, f32_pos_inf(rz), e > 0.0);
    return select(mag, -mag, odd);
  }
  if (b < 0.0) {
    let ei: f32 = round(e);
    if (ei == e) {
      let r: f32 = exp(e * log(-b));
      let h: f32 = ei * 0.5;
      return select(r, -r, round(h) != h);
    }
    return f32_nan(rz);
  }
  return pow(b, e);
}
fn tvb_expm1_f(x: f32) -> f32 {
  if (f32_isnan(x)) { return x; }
  if (abs(x) <= 0.25) {
    return x * (1.0 + x * (0.5 + x * (0.1666666716337204 + x * (
        0.0416666679084301 + x * (0.008333333767950535 + x * 0.0013888889225199819)))));
  }
  return exp(x) - 1.0;
}
fn tvb_log1p_f(x: f32, rz: u32) -> f32 {
  if (f32_isnan(x) || x < -1.0) { return f32_nan(rz); }
  if (x == -1.0) { return f32_neg_inf(rz); }
  if (abs(x) <= 0.25) {
    let z: f32 = x / (2.0 + x);
    let z2: f32 = z * z;
    return 2.0 * z * (1.0 + z2 * (0.3333333432674408 + z2 * (
        0.20000000298023224 + z2 * 0.1428571492433548)));
  }
  if (f32_isinf(x)) { return x; }
  if (x >= 1.0e7) { return log(x); }
  let u: f32 = 1.0 + x;
  return log(u) * (x / (u - 1.0));
}

alias fp64 = vec2<f32>;
const FP64_ZERO: fp64 = vec2<f32>(0.0, 0.0);
const FP64_ONE: fp64 = vec2<f32>(1.0, 0.0);
const FP64_HALF: fp64 = vec2<f32>(0.5, 0.0);
const FP64_TWO: fp64 = vec2<f32>(2.0, 0.0);
const FP64_PI: fp64 = vec2<f32>(3.141592741e+00, -8.742277657e-08);
const FP64_HALF_PI: fp64 = vec2<f32>(1.570796371e+00, -4.371138829e-08);
const FP64_QUARTER_PI: fp64 = vec2<f32>(7.853981853e-01, -2.185569414e-08);
const FP64_HALF_PI_0: fp64 = vec2<f32>(1.570796371e+00, -4.377216101e-08);
const FP64_HALF_PI_1: fp64 = vec2<f32>(6.077094383e-11, 0.0);
const FP64_TWO_OVER_PI: fp64 = vec2<f32>(6.366197467e-01, 2.568255297e-08);
const FP64_INV_SQRT_PI: fp64 = vec2<f32>(5.641896129e-01, -2.931769139e-08);
const FP64_LN2_HI: fp64 = vec2<f32>(6.931471825e-01, -1.906300895e-09);
const FP64_LN2_LO: fp64 = vec2<f32>(1.646571768e-12, 0.0);
const FP64_INV_LN2: fp64 = vec2<f32>(1.442695022e+00, 1.925963034e-08);
const FP64_INV_LN10: fp64 = vec2<f32>(4.342944920e-01, -1.010304995e-08);
const FP64_SQRT_HALF: fp64 = vec2<f32>(7.071067691e-01, 1.210161749e-08);

fn fp64_nan(rz: u32) -> fp64 { return vec2<f32>(f32_nan(rz), 0.0); }
fn fp64_pos_inf(rz: u32) -> fp64 { return vec2<f32>(f32_pos_inf(rz), 0.0); }
fn fp64_from_float(x: f32) -> fp64 { return vec2<f32>(x, 0.0); }
fn fp64_to_float(x: fp64) -> f32 { return x.x + x.y; }
fn fp64_isnan(a: fp64) -> bool { return f32_isnan(a.x) | f32_isnan(a.y); }
fn fp64_isinf(a: fp64) -> bool { return f32_isinf(a.x) | f32_isinf(a.y); }
fn fp64_isfinite(a: fp64) -> bool { return f32_isfinite(a.x) & f32_isfinite(a.y); }
fn fp64_signbit(a: fp64) -> bool { return (bitcast<u32>(a.x) >> 31u) != 0u; }
fn fp64_neg(a: fp64) -> fp64 { return vec2<f32>(-a.x, -a.y); }
fn fp64_abs(a: fp64) -> fp64 {
  if (a.x == 0.0) { return FP64_ZERO; }
  return select(a, vec2<f32>(-a.x, -a.y), a.x < 0.0);
}
fn ds64_quick_two_sum(a: f32, b: f32, rz: u32) -> vec2<f32> {
  let z: f32 = bitcast<f32>(rz);
  let s: f32 = (a + b) + z;
  let e: f32 = b - ((s - a) + z);
  return vec2<f32>(s, e);
}
fn ds64_two_sum(a: f32, b: f32, rz: u32) -> vec2<f32> {
  let z: f32 = bitcast<f32>(rz);
  let s: f32 = (a + b) + z;
  let bb: f32 = (s - a) + z;
  let e: f32 = (a - ((s - bb) + z)) + (b - bb);
  return vec2<f32>(s, e);
}
fn ds64_two_prod(a: f32, b: f32, rz: u32) -> vec2<f32> {
  let z: f32 = bitcast<f32>(rz);
  let p: f32 = (a * b) + z;
  let ok: bool = f32_isfinite(a) & f32_isfinite(b) & f32_isfinite(p);
  let ac: f32 = select(0.0, a, ok);
  let bc: f32 = select(0.0, b, ok);
  let scale_a: bool = abs(ac) > 1.0e34;
  let scale_b: bool = abs(bc) > 1.0e34;
  let a_s: f32 = select(ac, ac * 5.9604644775390625e-8, scale_a);
  let b_s: f32 = select(bc, bc * 5.9604644775390625e-8, scale_b);
  let inv_s: f32 = select(1.0, 16777216.0, scale_a) * select(1.0, 16777216.0, scale_b);
  let p_s: f32 = (a_s * b_s) + z;
  let ca: f32 = (4097.0 * a_s) + z;
  let a_hi: f32 = (ca - ((ca - a_s) + z)) + z;
  let a_lo: f32 = a_s - a_hi;
  let cb: f32 = (4097.0 * b_s) + z;
  let b_hi: f32 = (cb - ((cb - b_s) + z)) + z;
  let b_lo: f32 = b_s - b_hi;
  let e_s: f32 = (((((a_hi * b_hi) + z) - p_s) + (a_hi * b_lo)) + (a_lo * b_hi)) + (a_lo * b_lo);
  let e: f32 = select(0.0, e_s * inv_s, ok);
  return vec2<f32>(p, e);
}
fn fp64_from_int(i: i32, rz: u32) -> fp64 {
  let hi_i: i32 = i & (~0xFF);
  let lo_i: i32 = i - hi_i;
  return ds64_quick_two_sum(f32(hi_i), f32(lo_i), rz);
}
fn ds64_raw_add(a: fp64, b: fp64, rz: u32) -> fp64 {
  var s: vec2<f32> = ds64_two_sum(a.x, b.x, rz);
  let t: vec2<f32> = ds64_two_sum(a.y, b.y, rz);
  s.y += t.x;
  let s2: vec2<f32> = ds64_quick_two_sum(s.x, s.y, rz);
  return ds64_quick_two_sum(s2.x, s2.y + t.y, rz);
}
fn ds64_raw_mul(a: fp64, b: fp64, rz: u32) -> fp64 {
  var p: vec2<f32> = ds64_two_prod(a.x, b.x, rz);
  p.y += a.x * b.y + a.y * b.x;
  return ds64_quick_two_sum(p.x, p.y, rz);
}
fn fp64_add(a: fp64, b: fp64, rz: u32) -> fp64 {
  let norm: fp64 = ds64_raw_add(a, b, rz);
  let in_inf: bool = f32_isinf(a.x) | f32_isinf(b.x);
  let inf_res: fp64 = select(vec2<f32>(norm.x, 0.0), vec2<f32>(a.x + b.x, 0.0), in_inf);
  let r1: fp64 = select(norm, inf_res, in_inf | f32_isinf(norm.x));
  return select(r1, fp64_nan(rz), fp64_isnan(a) | fp64_isnan(b));
}
fn fp64_sub(a: fp64, b: fp64, rz: u32) -> fp64 {
  return fp64_add(a, vec2<f32>(-b.x, -b.y), rz);
}
fn fp64_mul(a: fp64, b: fp64, rz: u32) -> fp64 {
  let norm: fp64 = ds64_raw_mul(a, b, rz);
  let ab: f32 = a.x * b.x;
  let in_spec: bool = f32_isinf(a.x) | f32_isinf(b.x) | (a.x == 0.0) | (b.x == 0.0) | f32_isinf(ab);
  let spec_res: fp64 = select(vec2<f32>(norm.x, 0.0), vec2<f32>(ab, 0.0), in_spec);
  let r1: fp64 = select(norm, spec_res, in_spec | f32_isinf(norm.x));
  return select(r1, fp64_nan(rz), fp64_isnan(a) | fp64_isnan(b));
}
fn fp64_div(a: fp64, b: fp64, rz: u32) -> fp64 {
  let nan_in: bool = fp64_isnan(a) | fp64_isnan(b);
  let q1_raw: f32 = a.x / b.x;
  let in_spec: bool = (b.x == 0.0) | f32_isinf(a.x) | f32_isinf(b.x) | f32_isinf(q1_raw);
  let bad: bool = nan_in | in_spec;
  let safe_a: fp64 = select(a, FP64_ONE, bad);
  let safe_b: fp64 = select(b, FP64_ONE, bad);
  let q1: f32 = safe_a.x / safe_b.x;
  var p1: vec2<f32> = ds64_two_prod(q1, safe_b.x, rz);
  p1.y += q1 * safe_b.y;
  var r: fp64 = ds64_raw_add(safe_a, vec2<f32>(-p1.x, -p1.y), rz);
  let q2: f32 = r.x / safe_b.x;
  var p2: vec2<f32> = ds64_two_prod(q2, safe_b.x, rz);
  p2.y += q2 * safe_b.y;
  r = ds64_raw_add(r, vec2<f32>(-p2.x, -p2.y), rz);
  let q3: f32 = r.x / safe_b.x;
  let out_v: vec2<f32> = ds64_quick_two_sum(q1, q2, rz);
  let norm: fp64 = ds64_raw_add(out_v, vec2<f32>(q3, 0.0), rz);
  let spec_res: fp64 = select(vec2<f32>(norm.x, 0.0), vec2<f32>(q1_raw, 0.0), in_spec);
  let r1: fp64 = select(norm, spec_res, in_spec | f32_isinf(norm.x));
  return select(r1, fp64_nan(rz), nan_in);
}
fn fp64_fma(a: fp64, b: fp64, c: fp64, rz: u32) -> fp64 {
  let nan_in: bool = fp64_isnan(a) | fp64_isnan(b) | fp64_isnan(c);
  let p_raw: fp64 = ds64_raw_mul(a, b, rz);
  let ab: f32 = a.x * b.x;
  let mul_spec: bool = f32_isinf(a.x) | f32_isinf(b.x) | (a.x == 0.0) | (b.x == 0.0) | f32_isinf(ab);
  let mul_res: fp64 = select(vec2<f32>(p_raw.x, 0.0), vec2<f32>(ab, 0.0), mul_spec);
  let p: fp64 = select(p_raw, mul_res, mul_spec | f32_isinf(p_raw.x));
  let norm: fp64 = ds64_raw_add(p, c, rz);
  let in_inf: bool = f32_isinf(p.x) | f32_isinf(c.x);
  let add_res: fp64 = select(vec2<f32>(norm.x, 0.0), vec2<f32>(p.x + c.x, 0.0), in_inf);
  let r1: fp64 = select(norm, add_res, in_inf | f32_isinf(norm.x));
  return select(r1, fp64_nan(rz), nan_in | fp64_isnan(p));
}
fn fp64_sq(a: fp64, rz: u32) -> fp64 { return fp64_mul(a, a, rz); }
fn fp64_sqrt(a: fp64, rz: u32) -> fp64 {
  let nan_in: bool = fp64_isnan(a) | (a.x < 0.0);
  let zero_in: bool = a.x == 0.0;
  let inf_in: bool = f32_isinf(a.x);
  let bad: bool = nan_in | zero_in | inf_in;
  let safe_a: fp64 = select(a, FP64_ONE, bad);
  let x0: f32 = 1.0 / sqrt(safe_a.x);
  let r0: f32 = safe_a.x * x0;
  let p0: vec2<f32> = ds64_two_prod(r0, r0, rz);
  let r2: fp64 = ds64_raw_add(safe_a, vec2<f32>(-p0.x, -p0.y), rz);
  let norm: fp64 = ds64_quick_two_sum(r0, 0.5 * r2.x * x0, rz);
  let r_inf: fp64 = select(norm, a, inf_in);
  let r_zero: fp64 = select(r_inf, vec2<f32>(sqrt(a.x), 0.0), zero_in);
  return select(r_zero, fp64_nan(rz), nan_in);
}
fn fp64_lt(a: fp64, b: fp64) -> bool { return (!(fp64_isnan(a) | fp64_isnan(b))) & ((a.x < b.x) | ((a.x == b.x) & (a.y < b.y))); }
fn fp64_le(a: fp64, b: fp64) -> bool { return (!(fp64_isnan(a) | fp64_isnan(b))) & ((a.x < b.x) | ((a.x == b.x) & (a.y <= b.y))); }
fn fp64_gt(a: fp64, b: fp64) -> bool { return fp64_lt(b, a); }
fn fp64_ge(a: fp64, b: fp64) -> bool { return fp64_le(b, a); }
fn fp64_eq(a: fp64, b: fp64) -> bool { return (!(fp64_isnan(a) | fp64_isnan(b))) & (a.x == b.x) & (a.y == b.y); }
fn fp64_ne(a: fp64, b: fp64) -> bool { return fp64_isnan(a) | fp64_isnan(b) | (a.x != b.x) | (a.y != b.y); }
fn fp64_floor(a: fp64, rz: u32) -> fp64 {
  if (!fp64_isfinite(a)) { return a; }
  let fh: f32 = floor(a.x);
  if (fh != a.x) { return vec2<f32>(fh, 0.0); }
  return ds64_quick_two_sum(fh, floor(a.y), rz);
}
fn fp64_ceil(a: fp64, rz: u32) -> fp64 {
  if (!fp64_isfinite(a)) { return a; }
  let ch: f32 = ceil(a.x);
  if (ch != a.x) { return vec2<f32>(ch, 0.0); }
  return ds64_quick_two_sum(ch, ceil(a.y), rz);
}
fn fp64_trunc(a: fp64, rz: u32) -> fp64 {
  if (a.x >= 0.0) { return fp64_floor(a, rz); }
  return fp64_ceil(a, rz);
}
fn fp64_roundeven(a: fp64, rz: u32) -> fp64 {
  if (!fp64_isfinite(a)) { return a; }
  let rh: f32 = round(a.x);
  if (abs(rh - a.x) == 0.5 && a.y != 0.0) {
    return vec2<f32>(select(floor(a.x), floor(a.x + 1.0), a.y > 0.0), 0.0);
  }
  if (rh == a.x) { return ds64_quick_two_sum(rh, round(a.y), rz); }
  return vec2<f32>(rh, 0.0);
}
fn fp64_ldexp(a: fp64, e: i32) -> fp64 {
  let e1: i32 = clamp(e, -126, 127);
  let e2: i32 = clamp(e - e1, -126, 127);
  let e3: i32 = clamp(e - e1 - e2, -126, 127);
  let hi: f32 = ldexp(ldexp(ldexp(a.x, e1), e2), e3);
  let lo: f32 = ldexp(ldexp(ldexp(a.y, e1), e2), e3);
  let ok: bool = f32_isfinite(hi) && f32_isfinite(lo);
  return vec2<f32>(hi, select(0.0, lo, ok));
}
fn fp64_frexp(a: fp64, e_out: ptr<function, i32>, rz: u32) -> fp64 {
  if (!fp64_isfinite(a) || a.x == 0.0) { *e_out = 0; return a; }
  let fr = frexp(a.x);
  var e0: i32 = fr.exp;
  let mhi: f32 = fr.fract;
  let s1: i32 = clamp(-e0, -126, 127);
  let mlo: f32 = ldexp(ldexp(a.y, s1), (-e0) - s1);
  var m: vec2<f32> = ds64_quick_two_sum(mhi, mlo, rz);
  let am: fp64 = fp64_abs(m);
  if (fp64_ge(am, FP64_ONE)) { m *= 0.5; e0 += 1; }
  else if (fp64_ne(m, FP64_ZERO) && fp64_lt(am, FP64_HALF)) { m *= 2.0; e0 -= 1; }
  *e_out = e0;
  return m;
}
fn fp64_fmin_nan_safe(a: fp64, b: fp64, rz: u32) -> fp64 {
  if (fp64_isnan(a) || fp64_isnan(b)) { return fp64_nan(rz); }
  return select(b, a, fp64_lt(a, b));
}
fn fp64_fmax_nan_safe(a: fp64, b: fp64, rz: u32) -> fp64 {
  if (fp64_isnan(a) || fp64_isnan(b)) { return fp64_nan(rz); }
  return select(b, a, fp64_gt(a, b));
}
fn fp64_sign(x: fp64) -> fp64 {
  if (fp64_isnan(x)) { return x; }
  if (fp64_gt(x, FP64_ZERO)) { return FP64_ONE; }
  if (fp64_lt(x, FP64_ZERO)) { return fp64_neg(FP64_ONE); }
  return FP64_ZERO;
}
fn fp64_copysign(a: fp64, b: fp64, rz: u32) -> fp64 {
  if (fp64_isnan(a)) { return fp64_nan(rz); }
  let mag: fp64 = fp64_abs(a);
  if (mag.x == 0.0 && mag.y == 0.0) {
    return vec2<f32>(bitcast<f32>(bitcast<u32>(b.x) & 0x80000000u), 0.0);
  }
  return select(mag, fp64_neg(mag), fp64_signbit(b));
}
fn fp64_fmod(a: fp64, b: fp64, rz: u32) -> fp64 {
  if (fp64_isnan(a) || fp64_isnan(b) || fp64_eq(b, FP64_ZERO) || fp64_isinf(a)) { return fp64_nan(rz); }
  if (fp64_isinf(b)) { return a; }
  let q: fp64 = fp64_trunc(fp64_div(a, b, rz), rz);
  return fp64_sub(a, fp64_mul(q, b, rz), rz);
}
fn fp64_exp(x: fp64, rz: u32) -> fp64 {
  if (fp64_isnan(x)) { return x; }
  if (fp64_gt(x, vec2<f32>(8.872283173e+01, -1.728534698e-06))) { return fp64_pos_inf(rz); }
  if (fp64_lt(x, vec2<f32>(-1.039720840e+02, 4.045410156e-06))) { return FP64_ZERO; }
  let kf: fp64 = fp64_roundeven(fp64_mul(x, FP64_INV_LN2, rz), rz);
  let k: i32 = i32(fp64_to_float(kf));
  let r: fp64 = fp64_sub(fp64_sub(x, fp64_mul(kf, FP64_LN2_HI, rz), rz), fp64_mul(kf, FP64_LN2_LO, rz), rz);
  var p: fp64 = vec2<f32>(2.505210794e-08, 4.417623045e-16);
  p = fp64_fma(p, r, vec2<f32>(2.755731998e-07, -7.575112209e-15), rz);
  p = fp64_fma(p, r, vec2<f32>(2.755731884e-06, 3.793571224e-14), rz);
  p = fp64_fma(p, r, vec2<f32>(2.480158764e-05, -3.406996094e-13), rz);
  p = fp64_fma(p, r, vec2<f32>(1.984127011e-04, -2.725596875e-12), rz);
  p = fp64_fma(p, r, vec2<f32>(1.388888923e-03, -3.363109444e-11), rz);
  p = fp64_fma(p, r, vec2<f32>(8.333333768e-03, -4.346172033e-10), rz);
  p = fp64_fma(p, r, vec2<f32>(4.166666791e-02, -1.241763470e-09), rz);
  p = fp64_fma(p, r, vec2<f32>(1.666666716e-01, -4.967053879e-09), rz);
  p = fp64_fma(p, r, FP64_HALF, rz);
  p = fp64_fma(p, r, FP64_ONE, rz);
  p = fp64_fma(p, r, FP64_ONE, rz);
  return fp64_ldexp(p, k);
}
fn fp64_expm1(x: fp64, rz: u32) -> fp64 {
  if (fp64_isnan(x)) { return x; }
  if (fp64_gt(fp64_abs(x), vec2<f32>(0.25, 0.0))) { return fp64_sub(fp64_exp(x, rz), FP64_ONE, rz); }
  var p: fp64 = vec2<f32>(2.087675588e-09, 1.108283981e-16);
  p = fp64_fma(p, x, vec2<f32>(2.505210794e-08, 4.417623045e-16), rz);
  p = fp64_fma(p, x, vec2<f32>(2.755731998e-07, -7.575112209e-15), rz);
  p = fp64_fma(p, x, vec2<f32>(2.755731884e-06, 3.793571224e-14), rz);
  p = fp64_fma(p, x, vec2<f32>(2.480158764e-05, -3.406996094e-13), rz);
  p = fp64_fma(p, x, vec2<f32>(1.984127011e-04, -2.725596875e-12), rz);
  p = fp64_fma(p, x, vec2<f32>(1.388888923e-03, -3.363109444e-11), rz);
  p = fp64_fma(p, x, vec2<f32>(8.333333768e-03, -4.346172033e-10), rz);
  p = fp64_fma(p, x, vec2<f32>(4.166666791e-02, -1.241763470e-09), rz);
  p = fp64_fma(p, x, vec2<f32>(1.666666716e-01, -4.967053879e-09), rz);
  p = fp64_fma(p, x, FP64_HALF, rz);
  p = fp64_fma(p, x, FP64_ONE, rz);
  return fp64_mul(p, x, rz);
}
fn fp64_log(x: fp64, rz: u32) -> fp64 {
  if (fp64_isnan(x) || fp64_lt(x, FP64_ZERO)) { return fp64_nan(rz); }
  if (fp64_eq(x, FP64_ZERO)) { return fp64_neg(fp64_pos_inf(rz)); }
  if (fp64_isinf(x)) { return fp64_pos_inf(rz); }
  var e: i32 = 0;
  var m: fp64 = fp64_frexp(x, &e, rz);
  if (fp64_lt(m, FP64_SQRT_HALF)) { m = fp64_mul(m, FP64_TWO, rz); e -= 1; }
  let u: fp64 = fp64_div(fp64_sub(m, FP64_ONE, rz), fp64_add(m, FP64_ONE, rz), rz);
  let u2: fp64 = fp64_sq(u, rz);
  var poly: fp64 = vec2<f32>(5.263157934e-02, -3.921358238e-10);
  poly = fp64_fma(poly, u2, vec2<f32>(5.882352963e-02, -2.191347243e-10), rz);
  poly = fp64_fma(poly, u2, vec2<f32>(6.666667014e-02, -3.476937627e-09), rz);
  poly = fp64_fma(poly, u2, vec2<f32>(7.692307979e-02, -2.865607973e-09), rz);
  poly = fp64_fma(poly, u2, vec2<f32>(9.090909362e-02, -2.709302116e-09), rz);
  poly = fp64_fma(poly, u2, vec2<f32>(1.111111119e-01, -8.278422947e-10), rz);
  poly = fp64_fma(poly, u2, vec2<f32>(1.428571492e-01, -6.386212004e-09), rz);
  poly = fp64_fma(poly, u2, vec2<f32>(2.000000030e-01, -2.980232283e-09), rz);
  poly = fp64_fma(poly, u2, vec2<f32>(3.333333433e-01, -9.934107759e-09), rz);
  poly = fp64_fma(poly, u2, FP64_ONE, rz);
  let ln_m: fp64 = fp64_mul(FP64_TWO, fp64_mul(u, poly, rz), rz);
  let ef: fp64 = fp64_from_int(e, rz);
  return fp64_add(fp64_add(fp64_mul(ef, FP64_LN2_HI, rz), ln_m, rz), fp64_mul(ef, FP64_LN2_LO, rz), rz);
}
fn fp64_log1p(x: fp64, rz: u32) -> fp64 {
  if (fp64_isnan(x)) { return x; }
  if (fp64_gt(fp64_abs(x), vec2<f32>(0.25, 0.0))) { return fp64_log(fp64_add(FP64_ONE, x, rz), rz); }
  let u: fp64 = fp64_div(x, fp64_add(FP64_TWO, x, rz), rz);
  let u2: fp64 = fp64_sq(u, rz);
  var poly: fp64 = vec2<f32>(5.882352963e-02, -2.191347243e-10);
  poly = fp64_fma(poly, u2, vec2<f32>(6.666667014e-02, -3.476937627e-09), rz);
  poly = fp64_fma(poly, u2, vec2<f32>(7.692307979e-02, -2.865607973e-09), rz);
  poly = fp64_fma(poly, u2, vec2<f32>(9.090909362e-02, -2.709302116e-09), rz);
  poly = fp64_fma(poly, u2, vec2<f32>(1.111111119e-01, -8.278422947e-10), rz);
  poly = fp64_fma(poly, u2, vec2<f32>(1.428571492e-01, -6.386212004e-09), rz);
  poly = fp64_fma(poly, u2, vec2<f32>(2.000000030e-01, -2.980232283e-09), rz);
  poly = fp64_fma(poly, u2, vec2<f32>(3.333333433e-01, -9.934107759e-09), rz);
  poly = fp64_fma(poly, u2, FP64_ONE, rz);
  return fp64_mul(FP64_TWO, fp64_mul(u, poly, rz), rz);
}
fn fp64_log10(x: fp64, rz: u32) -> fp64 { return fp64_mul(fp64_log(x, rz), FP64_INV_LN10, rz); }
fn fp64_sin_poly(x: fp64, rz: u32) -> fp64 {
  let x2: fp64 = fp64_sq(x, rz);
  var p: fp64 = vec2<f32>(1.605904437e-10, -5.352526512e-18);
  p = fp64_fma(p, x2, vec2<f32>(-2.505210794e-08, -4.417623045e-16), rz);
  p = fp64_fma(p, x2, vec2<f32>(2.755731884e-06, 3.793571224e-14), rz);
  p = fp64_fma(p, x2, vec2<f32>(-1.984127011e-04, 2.725596875e-12), rz);
  p = fp64_fma(p, x2, vec2<f32>(8.333333768e-03, -4.346172033e-10), rz);
  p = fp64_fma(p, x2, vec2<f32>(-1.666666716e-01, 4.967053879e-09), rz);
  return fp64_add(x, fp64_mul(x, fp64_mul(x2, p, rz), rz), rz);
}
fn fp64_cos_poly(x: fp64, rz: u32) -> fp64 {
  let x2: fp64 = fp64_sq(x, rz);
  var p: fp64 = vec2<f32>(2.087675588e-09, 1.108283981e-16);
  p = fp64_fma(p, x2, vec2<f32>(-2.755731998e-07, 7.575112209e-15), rz);
  p = fp64_fma(p, x2, vec2<f32>(2.480158764e-05, -3.406996094e-13), rz);
  p = fp64_fma(p, x2, vec2<f32>(-1.388888923e-03, 3.363109444e-11), rz);
  p = fp64_fma(p, x2, vec2<f32>(4.166666791e-02, -1.241763470e-09), rz);
  p = fp64_fma(p, x2, vec2<f32>(-0.5, 0.0), rz);
  return fp64_fma(p, x2, FP64_ONE, rz);
}
fn fp64_sincos(x: fp64, s_out: ptr<function, fp64>, c_out: ptr<function, fp64>, rz: u32) {
  if (!fp64_isfinite(x)) { *s_out = fp64_nan(rz); *c_out = fp64_nan(rz); return; }
  let kf: fp64 = fp64_roundeven(fp64_mul(x, FP64_TWO_OVER_PI, rz), rz);
  let q4: fp64 = fp64_floor(vec2<f32>(kf.x * 0.25, kf.y * 0.25), rz);
  let km4: fp64 = fp64_sub(kf, vec2<f32>(q4.x * 4.0, q4.y * 4.0), rz);
  let k: i32 = i32(round(km4.x + km4.y)) & 3;
  let r: fp64 = fp64_sub(fp64_sub(x, fp64_mul(kf, FP64_HALF_PI_0, rz), rz), fp64_mul(kf, FP64_HALF_PI_1, rz), rz);
  let sp: fp64 = fp64_sin_poly(r, rz);
  let cp: fp64 = fp64_cos_poly(r, rz);
  if (k == 0) { *s_out = sp; *c_out = cp; }
  else if (k == 1) { *s_out = cp; *c_out = fp64_neg(sp); }
  else if (k == 2) { *s_out = fp64_neg(sp); *c_out = fp64_neg(cp); }
  else { *s_out = fp64_neg(cp); *c_out = sp; }
}
fn fp64_sin(x: fp64, rz: u32) -> fp64 { var s: fp64; var c: fp64; fp64_sincos(x, &s, &c, rz); return s; }
fn fp64_cos(x: fp64, rz: u32) -> fp64 { var s: fp64; var c: fp64; fp64_sincos(x, &s, &c, rz); return c; }
fn fp64_tan(x: fp64, rz: u32) -> fp64 { var s: fp64; var c: fp64; fp64_sincos(x, &s, &c, rz); return fp64_div(s, c, rz); }
fn fp64_sinh(x: fp64, rz: u32) -> fp64 {
  if (fp64_isnan(x)) { return x; }
  let ax: fp64 = fp64_abs(x);
  if (fp64_lt(ax, FP64_ONE)) {
    return fp64_mul(FP64_HALF, fp64_sub(fp64_expm1(x, rz), fp64_expm1(fp64_neg(x), rz), rz), rz);
  }
  let ep: fp64 = fp64_exp(ax, rz);
  let val: fp64 = fp64_mul(FP64_HALF, fp64_sub(ep, fp64_div(FP64_ONE, ep, rz), rz), rz);
  return select(val, fp64_neg(val), fp64_signbit(x));
}
fn fp64_cosh(x: fp64, rz: u32) -> fp64 {
  if (fp64_isnan(x)) { return x; }
  let ep: fp64 = fp64_exp(fp64_abs(x), rz);
  return fp64_mul(FP64_HALF, fp64_add(ep, fp64_div(FP64_ONE, ep, rz), rz), rz);
}
fn fp64_tanh(x: fp64, rz: u32) -> fp64 {
  if (fp64_isnan(x)) { return x; }
  let ax: fp64 = fp64_abs(x);
  if (fp64_ge(ax, vec2<f32>(20.0, 0.0))) { return select(FP64_ONE, fp64_neg(FP64_ONE), fp64_signbit(x)); }
  let e2m1: fp64 = fp64_expm1(fp64_mul(FP64_TWO, ax, rz), rz);
  let t: fp64 = fp64_div(e2m1, fp64_add(e2m1, FP64_TWO, rz), rz);
  return select(t, fp64_neg(t), fp64_signbit(x));
}
fn fp64_atan(x: fp64, rz: u32) -> fp64 {
  if (fp64_isnan(x)) { return x; }
  let neg: bool = fp64_signbit(x);
  let ax: fp64 = fp64_abs(x);
  if (fp64_isinf(ax)) { return select(FP64_HALF_PI, fp64_neg(FP64_HALF_PI), neg); }
  var region: i32 = 0;
  var t: fp64 = ax;
  if (fp64_gt(ax, vec2<f32>(2.414213657e+00, -9.500605813e-08))) {
    t = fp64_div(FP64_ONE, ax, rz); region = 2;
  } else if (fp64_gt(ax, vec2<f32>(4.142135680e-01, -5.599088304e-09))) {
    t = fp64_div(fp64_sub(ax, FP64_ONE, rz), fp64_add(ax, FP64_ONE, rz), rz); region = 1;
  }
  let t2: fp64 = fp64_sq(t, rz);
  var p: fp64 = vec2<f32>(-4.347826168e-02, 8.098457460e-10);
  p = fp64_fma(p, t2, vec2<f32>(4.761904851e-02, -8.869738832e-10), rz);
  p = fp64_fma(p, t2, vec2<f32>(-5.263157934e-02, 3.921358238e-10), rz);
  p = fp64_fma(p, t2, vec2<f32>(5.882352963e-02, -2.191347243e-10), rz);
  p = fp64_fma(p, t2, vec2<f32>(-6.666667014e-02, 3.476937627e-09), rz);
  p = fp64_fma(p, t2, vec2<f32>(7.692307979e-02, -2.865607973e-09), rz);
  p = fp64_fma(p, t2, vec2<f32>(-9.090909362e-02, 2.709302116e-09), rz);
  p = fp64_fma(p, t2, vec2<f32>(1.111111119e-01, -8.278422947e-10), rz);
  p = fp64_fma(p, t2, vec2<f32>(-1.428571492e-01, 6.386212004e-09), rz);
  p = fp64_fma(p, t2, vec2<f32>(2.000000030e-01, -2.980232283e-09), rz);
  p = fp64_fma(p, t2, vec2<f32>(-3.333333433e-01, 9.934107759e-09), rz);
  var res: fp64 = fp64_add(t, fp64_mul(t, fp64_mul(t2, p, rz), rz), rz);
  if (region == 1) { res = fp64_add(FP64_QUARTER_PI, res, rz); }
  else if (region == 2) { res = fp64_sub(FP64_HALF_PI, res, rz); }
  return select(res, fp64_neg(res), neg);
}
fn fp64_atan2(y: fp64, x: fp64, rz: u32) -> fp64 {
  if (fp64_isnan(y) || fp64_isnan(x)) { return fp64_nan(rz); }
  if (fp64_isinf(y)) {
    if (fp64_isinf(x)) {
      let q: fp64 = select(FP64_QUARTER_PI, fp64_add(FP64_HALF_PI, FP64_QUARTER_PI, rz), fp64_signbit(x));
      return select(q, fp64_neg(q), fp64_signbit(y));
    }
    return select(FP64_HALF_PI, fp64_neg(FP64_HALF_PI), fp64_signbit(y));
  }
  if (fp64_isinf(x)) {
    if (fp64_signbit(x)) {
      return select(FP64_PI, fp64_neg(FP64_PI), fp64_signbit(y));
    }
    return FP64_ZERO;
  }
  if (fp64_gt(x, FP64_ZERO)) { return fp64_atan(fp64_div(y, x, rz), rz); }
  if (fp64_lt(x, FP64_ZERO)) {
    let a: fp64 = fp64_atan(fp64_div(y, x, rz), rz);
    return select(fp64_sub(a, FP64_PI, rz), fp64_add(a, FP64_PI, rz), fp64_ge(y, FP64_ZERO));
  }
  if (fp64_gt(y, FP64_ZERO)) { return FP64_HALF_PI; }
  if (fp64_lt(y, FP64_ZERO)) { return fp64_neg(FP64_HALF_PI); }
  return FP64_ZERO;
}
fn fp64_asin(x: fp64, rz: u32) -> fp64 {
  if (fp64_isnan(x) || fp64_gt(fp64_abs(x), FP64_ONE)) { return fp64_nan(rz); }
  return fp64_atan2(x, fp64_sqrt(fp64_sub(FP64_ONE, fp64_sq(x, rz), rz), rz), rz);
}
fn fp64_acos(x: fp64, rz: u32) -> fp64 { return fp64_sub(FP64_HALF_PI, fp64_asin(x, rz), rz); }
fn fp64_hypot(x: fp64, y: fp64, rz: u32) -> fp64 {
  if (fp64_isinf(x) || fp64_isinf(y)) { return fp64_pos_inf(rz); }
  if (fp64_isnan(x) || fp64_isnan(y)) { return fp64_nan(rz); }
  var ax: fp64 = fp64_abs(x);
  var ay: fp64 = fp64_abs(y);
  if (fp64_lt(ax, ay)) { let tmp: fp64 = ax; ax = ay; ay = tmp; }
  if (fp64_eq(ax, FP64_ZERO)) { return FP64_ZERO; }
  let r: fp64 = fp64_div(ay, ax, rz);
  return fp64_mul(ax, fp64_sqrt(fp64_add(FP64_ONE, fp64_sq(r, rz), rz), rz), rz);
}
fn fp64_cbrt(x: fp64, rz: u32) -> fp64 {
  if (fp64_isnan(x) || fp64_eq(x, FP64_ZERO) || fp64_isinf(x)) { return x; }
  let neg: bool = fp64_signbit(x);
  let ax: fp64 = fp64_abs(x);
  var y: fp64 = fp64_exp(fp64_div(fp64_log(ax, rz), vec2<f32>(3.0, 0.0), rz), rz);
  for (var it: i32 = 0; it < 2; it += 1) {
    let y3: fp64 = fp64_mul(y, fp64_sq(y, rz), rz);
    y = fp64_mul(y, fp64_div(fp64_add(y3, fp64_mul(FP64_TWO, ax, rz), rz),
                             fp64_add(fp64_mul(FP64_TWO, y3, rz), ax, rz), rz), rz);
  }
  return select(y, fp64_neg(y), neg);
}
fn fp64_pow(b: fp64, e: fp64, rz: u32) -> fp64 {
  if (fp64_eq(e, FP64_ZERO)) { return FP64_ONE; }
  if (fp64_eq(b, FP64_ONE)) { return FP64_ONE; }
  if (fp64_isnan(b) || fp64_isnan(e)) { return fp64_nan(rz); }
  if (fp64_isinf(e)) {
    let ab: fp64 = fp64_abs(b);
    if (fp64_eq(ab, FP64_ONE)) { return FP64_ONE; }
    if (fp64_gt(e, FP64_ZERO)) {
      return select(FP64_ZERO, fp64_pos_inf(rz), fp64_gt(ab, FP64_ONE));
    }
    return select(FP64_ZERO, fp64_pos_inf(rz), fp64_lt(ab, FP64_ONE));
  }
  if (fp64_eq(b, FP64_ZERO)) { return select(fp64_pos_inf(rz), FP64_ZERO, fp64_gt(e, FP64_ZERO)); }
  if (fp64_isinf(b) && fp64_lt(b, FP64_ZERO)) {
    let ei: fp64 = fp64_roundeven(e, rz);
    let half_e: fp64 = fp64_mul(ei, FP64_HALF, rz);
    let odd: bool = fp64_eq(ei, e) && fp64_ne(fp64_roundeven(half_e, rz), half_e);
    let mag: fp64 = select(FP64_ZERO, fp64_pos_inf(rz), fp64_gt(e, FP64_ZERO));
    return select(mag, fp64_neg(mag), odd);
  }
  if (fp64_lt(b, FP64_ZERO)) {
    let ei: fp64 = fp64_roundeven(e, rz);
    if (fp64_eq(ei, e)) {
      let res: fp64 = fp64_exp(fp64_mul(e, fp64_log(fp64_neg(b), rz), rz), rz);
      let half_e: fp64 = fp64_mul(ei, FP64_HALF, rz);
      return select(res, fp64_neg(res), fp64_ne(fp64_roundeven(half_e, rz), half_e));
    }
    return fp64_nan(rz);
  }
  return fp64_exp(fp64_mul(e, fp64_log(b, rz), rz), rz);
}
fn fp64_cody_erf_core(x: fp64, do_erfc: bool, rz: u32) -> fp64 {
  if (fp64_isnan(x)) { return x; }
  let y: fp64 = fp64_abs(x);
  let xneg: bool = fp64_lt(x, FP64_ZERO);
  if (fp64_le(y, vec2<f32>(4.6875e-01, 0.0))) {
    let z: fp64 = fp64_sq(y, rz);
    var xnum: fp64 = fp64_mul(vec2<f32>(1.857777089e-01, -2.703450797e-09), z, rz);
    var xden: fp64 = z;
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(3.161123753e+00, -8.723429090e-09), rz), z, rz);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(2.360129166e+01, -7.041500112e-07), rz), z, rz);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(1.138641510e+02, 3.150073553e-06), rz), z, rz);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(2.440246429e+02, -5.009891538e-06), rz), z, rz);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(3.774852295e+02, 8.193114809e-06), rz), z, rz);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(1.282616577e+03, -5.107106699e-05), rz), z, rz);
    let res: fp64 = fp64_div(
      fp64_mul(x, fp64_add(xnum, vec2<f32>(3.209377686e+03, -9.640840290e-05), rz), rz),
      fp64_add(xden, vec2<f32>(2.844236816e+03, 1.703292037e-05), rz), rz);
    return select(res, fp64_sub(FP64_ONE, res, rz), do_erfc);
  }
  var res: fp64;
  if (fp64_le(y, vec2<f32>(4.0, 0.0))) {
    var xnum: fp64 = fp64_mul(vec2<f32>(2.153115375e-08, -2.013701586e-16), y, rz);
    var xden: fp64 = y;
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(5.641884804e-01, 1.661147309e-08), rz), y, rz);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(1.574492645e+01, -3.419268921e-07), rz), y, rz);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(8.883150101e+00, -3.063196345e-07), rz), y, rz);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(1.176939545e+02, -3.576461040e-06), rz), y, rz);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(6.611919403e+01, -3.393620091e-06), rz), y, rz);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(5.371810913e+02, 1.055341636e-05), rz), y, rz);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(2.986351318e+02, 6.361462511e-06), rz), y, rz);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(1.621389526e+03, 4.819950118e-05), rz), y, rz);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(8.819522095e+02, 1.176911246e-05), rz), y, rz);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(3.290799316e+03, -8.067279123e-05), rz), y, rz);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(1.712047607e+03, 5.212195902e-06), rz), y, rz);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(4.362619141e+03, -5.048175080e-05), rz), y, rz);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(2.051078369e+03, 8.685447028e-06), rz), y, rz);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(3.439367676e+03, -1.637528385e-06), rz), y, rz);
    res = fp64_div(fp64_add(xnum, vec2<f32>(1.230339355e+03, -6.707527973e-07), rz),
                   fp64_add(xden, vec2<f32>(1.230339355e+03, -6.650004707e-07), rz), rz);
  } else {
    if (fp64_ge(y, vec2<f32>(2.720000076e+01, -7.629394645e-07))) {
      if (!do_erfc) { return select(FP64_ONE, fp64_neg(FP64_ONE), xneg); }
      return select(FP64_ZERO, FP64_TWO, xneg);
    }
    let z: fp64 = fp64_div(FP64_ONE, fp64_sq(y, rz), rz);
    var xnum: fp64 = fp64_mul(vec2<f32>(1.631538756e-02, -4.246152041e-10), z, rz);
    var xden: fp64 = z;
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(3.053266406e-01, -5.644694046e-09), rz), z, rz);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(2.568520308e+00, -1.152510691e-07), rz), z, rz);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(3.603448868e-01, 1.317001974e-08), rz), z, rz);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(1.872952819e+00, 3.105291668e-08), rz), z, rz);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(1.257817298e-01, -3.706161156e-09), rz), z, rz);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(5.279051065e-01, -3.593066289e-09), rz), z, rz);
    xnum = fp64_mul(fp64_add(xnum, vec2<f32>(1.608378440e-02, 7.473254793e-10), rz), z, rz);
    xden = fp64_mul(fp64_add(xden, vec2<f32>(6.051834300e-02, -1.689162810e-09), rz), z, rz);
    res = fp64_div(fp64_mul(z, fp64_add(xnum, vec2<f32>(6.587491371e-04, 2.445608299e-11), rz), rz),
                   fp64_add(xden, vec2<f32>(2.335204976e-03, 5.891749762e-13), rz), rz);
    res = fp64_div(fp64_sub(FP64_INV_SQRT_PI, res, rz), y, rz);
  }
  let ysq: fp64 = fp64_ldexp(fp64_trunc(fp64_ldexp(y, 4), rz), -4);
  let dl: fp64 = fp64_mul(fp64_sub(y, ysq, rz), fp64_add(y, ysq, rz), rz);
  res = fp64_mul(fp64_mul(fp64_exp(fp64_neg(fp64_sq(ysq, rz)), rz), fp64_exp(fp64_neg(dl), rz), rz), res, rz);
  if (!do_erfc) {
    let r: fp64 = fp64_add(fp64_sub(FP64_HALF, res, rz), FP64_HALF, rz);
    return select(r, fp64_neg(r), xneg);
  }
  return select(res, fp64_sub(FP64_TWO, res, rz), xneg);
}
fn fp64_erf(x: fp64, rz: u32) -> fp64 { return fp64_cody_erf_core(x, false, rz); }
fn fp64_erfc(x: fp64, rz: u32) -> fp64 { return fp64_cody_erf_core(x, true, rz); }

fn tvb_log10_f(x: f32, rz: u32) -> f32 { return fp64_to_float(fp64_log10(fp64_from_float(x), rz)); }
fn tvb_erf_f(x: f32, rz: u32) -> f32 { return fp64_to_float(fp64_erf(fp64_from_float(x), rz)); }
fn tvb_erfc_f(x: f32, rz: u32) -> f32 { return fp64_to_float(fp64_erfc(fp64_from_float(x), rz)); }
fn tvb_cbrt_f(x: f32, rz: u32) -> f32 { return fp64_to_float(fp64_cbrt(fp64_from_float(x), rz)); }
fn tvb_hypot_f(a: f32, b: f32, rz: u32) -> f32 { return fp64_to_float(fp64_hypot(fp64_from_float(a), fp64_from_float(b), rz)); }
)WGSL";
}

/// @brief Emit the shared Metal 2.3 MSL sweep arena helpers, f32 helpers, and `fp64` emulation preamble.
/// @param os Destination output string stream.
void emit_msl_preamble(std::ostringstream &os) {
  os << R"MSL(// Auto-generated Metal 2.3 MSL compute kernel from ExprProgram
// language: metal2.3
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;
typedef metal::float2 fp64;

struct _mslBufferSizes {
  uint size1;
  uint size2;
};

struct DirectoryUBO {
  metal::uint4 dims;
  metal::uint4 counts;
  metal::uint4 flags;
  metal::uint4 tables_off;
  metal::uint4 feat_tables_off;
  metal::uint4 scratch_off;
  metal::uint4 feat_cfg;
  metal::uint4 band_bits;
};

struct PushConstants {
  uint idx0; uint idx1; uint idx2; uint idx3;
  uint u0; uint u1; uint f0; uint f1;
  uint u2; uint u3; uint pad0; uint pad1;
  uint pad2; uint pad3; uint pad4; uint pad5;
};

constant uint K_SUBNET_DESC_WORDS = 64u;

inline uint sn_desc(uint s, uint field, constant DirectoryUBO& ubo, device const uint* static_words) {
  return static_words[ubo.tables_off.x + s * K_SUBNET_DESC_WORDS + field];
}
inline float sim_f32(uint off, device const uint* sim_words) {
  return as_type<float>(sim_words[off]);
}
inline void sim_store_f32(uint off, float v, device uint* sim_words) {
  sim_words[off] = as_type<uint>(v);
}
inline void flag_mark_nonfinite(uint row, constant DirectoryUBO& ubo, device metal::atomic_uint* flags_words) {
  metal::atomic_fetch_or_explicit(&flags_words[ubo.scratch_off.x + row], 1u, metal::memory_order_relaxed);
}

inline void dfun_stage_offsets(uint s, uint stage, thread uint& x_base_out, thread uint& dx_base_out,
                               constant DirectoryUBO& ubo, device const uint* static_words) {
  if (stage == 0u) {
    x_base_out = sn_desc(s, 45u, ubo, static_words);
    dx_base_out = sn_desc(s, 47u, ubo, static_words);
  } else {
    x_base_out = sn_desc(s, 46u, ubo, static_words);
    if (stage == 1u || stage == 2u) {
      dx_base_out = sn_desc(s, 48u, ubo, static_words);
    } else if (stage == 3u) {
      dx_base_out = sn_desc(s, 49u, ubo, static_words);
    } else {
      dx_base_out = sn_desc(s, 50u, ubo, static_words);
    }
  }
}

inline bool f32_signbit(float x) { return (as_type<uint>(x) >> 31u) != 0u; }
inline bool f32_isnan(float x) { return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u; }
inline bool f32_isinf(float x) { return (as_type<uint>(x) & 0x7FFFFFFFu) == 0x7F800000u; }
inline bool f32_isfinite(float x) { return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u; }
inline float f32_nan(uint rz) { return as_type<float>(0x7FC00000u | rz); }
inline float f32_pos_inf(uint rz) { return as_type<float>(0x7F800000u | rz); }
inline float f32_neg_inf(uint rz) { return as_type<float>(0xFF800000u | rz); }

inline float tvb_fmin_f(float a, float b, uint rz) {
  if (f32_isnan(a) || f32_isnan(b)) { return f32_nan(rz); }
  return (a < b) ? a : b;
}
inline float tvb_fmax_f(float a, float b, uint rz) {
  if (f32_isnan(a) || f32_isnan(b)) { return f32_nan(rz); }
  return (a > b) ? a : b;
}
inline float tvb_sign_f(float v) {
  if (f32_isnan(v)) { return v; }
  if (v > 0.0f) { return 1.0f; }
  if (v < 0.0f) { return -1.0f; }
  return 0.0f;
}
inline float tvb_fmod_f(float a, float b, uint rz) {
  if (f32_isnan(a) || f32_isnan(b) || b == 0.0f || f32_isinf(a)) { return f32_nan(rz); }
  if (f32_isinf(b)) { return a; }
  return a - b * metal::trunc(a / b);
}
inline float tvb_pow_f(float b, float e, uint rz) {
  if (e == 0.0f) { return 1.0f; }
  if (b == 1.0f) { return 1.0f; }
  if (f32_isnan(b) || f32_isnan(e)) { return f32_nan(rz); }
  if (f32_isinf(e)) {
    float ab = metal::fabs(b);
    if (ab == 1.0f) { return 1.0f; }
    if (e > 0.0f) { return (ab > 1.0f) ? f32_pos_inf(rz) : 0.0f; }
    return (ab < 1.0f) ? f32_pos_inf(rz) : 0.0f;
  }
  if (b == 0.0f) { return (e > 0.0f) ? 0.0f : f32_pos_inf(rz); }
  if (f32_isinf(b) && b < 0.0f) {
    float ei = metal::rint(e);
    bool odd = (ei == e) && (metal::rint(ei * 0.5f) != ei * 0.5f);
    float mag = (e > 0.0f) ? f32_pos_inf(rz) : 0.0f;
    return odd ? -mag : mag;
  }
  if (b < 0.0f) {
    float ei = metal::rint(e);
    if (ei == e) {
      float r = metal::exp(e * metal::log(-b));
      float h = ei * 0.5f;
      return (metal::rint(h) != h) ? -r : r;
    }
    return f32_nan(rz);
  }
  return metal::pow(b, e);
}
inline float tvb_expm1_f(float x) {
  if (f32_isnan(x)) { return x; }
  if (metal::fabs(x) <= 0.25f) {
    return x * (1.0f + x * (0.5f + x * (0.1666666716337204f + x * (
        0.0416666679084301f + x * (0.008333333767950535f + x * 0.0013888889225199819f)))));
  }
  return metal::exp(x) - 1.0f;
}
inline float tvb_log1p_f(float x, uint rz) {
  if (f32_isnan(x) || x < -1.0f) { return f32_nan(rz); }
  if (x == -1.0f) { return f32_neg_inf(rz); }
  if (metal::fabs(x) <= 0.25f) {
    float z = x / (2.0f + x);
    float z2 = z * z;
    return 2.0f * z * (1.0f + z2 * (0.3333333432674408f + z2 * (
        0.20000000298023224f + z2 * 0.1428571492433548f)));
  }
  if (f32_isinf(x)) { return x; }
  if (x >= 1.0e7f) { return metal::log(x); }
  float u = 1.0f + x;
  return metal::log(u) * (x / (u - 1.0f));
}

constant fp64 FP64_ZERO = metal::float2(0.0f, 0.0f);
constant fp64 FP64_ONE = metal::float2(1.0f, 0.0f);
constant fp64 FP64_HALF = metal::float2(0.5f, 0.0f);
constant fp64 FP64_TWO = metal::float2(2.0f, 0.0f);
constant fp64 FP64_PI = metal::float2(3.141592741e+00f, -8.742277657e-08f);
constant fp64 FP64_HALF_PI = metal::float2(1.570796371e+00f, -4.371138829e-08f);
constant fp64 FP64_QUARTER_PI = metal::float2(7.853981853e-01f, -2.185569414e-08f);
constant fp64 FP64_HALF_PI_0 = metal::float2(1.570796371e+00f, -4.377216101e-08f);
constant fp64 FP64_HALF_PI_1 = metal::float2(6.077094383e-11f, 0.0f);
constant fp64 FP64_TWO_OVER_PI = metal::float2(6.366197467e-01f, 2.568255297e-08f);
constant fp64 FP64_INV_SQRT_PI = metal::float2(5.641896129e-01f, -2.931769139e-08f);
constant fp64 FP64_LN2_HI = metal::float2(6.931471825e-01f, -1.906300895e-09f);
constant fp64 FP64_LN2_LO = metal::float2(1.646571768e-12f, 0.0f);
constant fp64 FP64_INV_LN2 = metal::float2(1.442695022e+00f, 1.925963034e-08f);
constant fp64 FP64_INV_LN10 = metal::float2(4.342944920e-01f, -1.010304995e-08f);
constant fp64 FP64_SQRT_HALF = metal::float2(7.071067691e-01f, 1.210161749e-08f);

inline fp64 fp64_nan(uint rz) { return metal::float2(f32_nan(rz), 0.0f); }
inline fp64 fp64_pos_inf(uint rz) { return metal::float2(f32_pos_inf(rz), 0.0f); }
inline fp64 fp64_from_float(float x) { return metal::float2(x, 0.0f); }
inline float fp64_to_float(fp64 x) { return x.x + x.y; }
inline bool fp64_isnan(fp64 a) { return f32_isnan(a.x) || f32_isnan(a.y); }
inline bool fp64_isinf(fp64 a) { return f32_isinf(a.x) || f32_isinf(a.y); }
inline bool fp64_isfinite(fp64 a) { return f32_isfinite(a.x) && f32_isfinite(a.y); }
inline bool fp64_signbit(fp64 a) { return (as_type<uint>(a.x) >> 31u) != 0u; }
inline fp64 fp64_neg(fp64 a) { return metal::float2(-a.x, -a.y); }
inline fp64 fp64_abs(fp64 a) {
  if (a.x == 0.0f) { return FP64_ZERO; }
  return (a.x < 0.0f) ? metal::float2(-a.x, -a.y) : a;
}
inline fp64 ds64_quick_two_sum(float a, float b, uint rz) {
  float z = as_type<float>(rz);
  float s = (a + b) + z;
  float e = b - ((s - a) + z);
  return metal::float2(s, e);
}
inline fp64 ds64_two_sum(float a, float b, uint rz) {
  float z = as_type<float>(rz);
  float s = (a + b) + z;
  float bb = (s - a) + z;
  float e = (a - ((s - bb) + z)) + (b - bb);
  return metal::float2(s, e);
}
inline fp64 ds64_two_prod(float a, float b, uint rz) {
  float z = as_type<float>(rz);
  float p = (a * b) + z;
  bool ok = f32_isfinite(a) && f32_isfinite(b) && f32_isfinite(p);
  float ac = ok ? a : 0.0f;
  float bc = ok ? b : 0.0f;
  bool scale_a = metal::fabs(ac) > 1.0e34f;
  bool scale_b = metal::fabs(bc) > 1.0e34f;
  float a_s = scale_a ? (ac * 5.9604644775390625e-8f) : ac;
  float b_s = scale_b ? (bc * 5.9604644775390625e-8f) : bc;
  float inv_s = (scale_a ? 16777216.0f : 1.0f) * (scale_b ? 16777216.0f : 1.0f);
  float p_s = (a_s * b_s) + z;
  float ca = (4097.0f * a_s) + z;
  float a_hi = (ca - ((ca - a_s) + z)) + z;
  float a_lo = a_s - a_hi;
  float cb = (4097.0f * b_s) + z;
  float b_hi = (cb - ((cb - b_s) + z)) + z;
  float b_lo = b_s - b_hi;
  float e_s = (((((a_hi * b_hi) + z) - p_s) + (a_hi * b_lo)) + (a_lo * b_hi)) + (a_lo * b_lo);
  float e = ok ? (e_s * inv_s) : 0.0f;
  return metal::float2(p, e);
}
inline fp64 fp64_from_int(int i, uint rz) {
  int hi_i = i & (~0xFF);
  int lo_i = i - hi_i;
  return ds64_quick_two_sum(float(hi_i), float(lo_i), rz);
}
inline fp64 ds64_raw_add(fp64 a, fp64 b, uint rz) {
  fp64 s = ds64_two_sum(a.x, b.x, rz);
  fp64 t = ds64_two_sum(a.y, b.y, rz);
  s.y += t.x;
  fp64 s2 = ds64_quick_two_sum(s.x, s.y, rz);
  return ds64_quick_two_sum(s2.x, s2.y + t.y, rz);
}
inline fp64 ds64_raw_mul(fp64 a, fp64 b, uint rz) {
  fp64 p = ds64_two_prod(a.x, b.x, rz);
  p.y += a.x * b.y + a.y * b.x;
  return ds64_quick_two_sum(p.x, p.y, rz);
}
inline fp64 fp64_add(fp64 a, fp64 b, uint rz) {
  fp64 norm = ds64_raw_add(a, b, rz);
  bool in_inf = f32_isinf(a.x) || f32_isinf(b.x);
  fp64 inf_res = in_inf ? metal::float2(a.x + b.x, 0.0f) : metal::float2(norm.x, 0.0f);
  fp64 r1 = (in_inf || f32_isinf(norm.x)) ? inf_res : norm;
  return (fp64_isnan(a) || fp64_isnan(b)) ? fp64_nan(rz) : r1;
}
inline fp64 fp64_sub(fp64 a, fp64 b, uint rz) {
  return fp64_add(a, metal::float2(-b.x, -b.y), rz);
}
inline fp64 fp64_mul(fp64 a, fp64 b, uint rz) {
  fp64 norm = ds64_raw_mul(a, b, rz);
  float ab = a.x * b.x;
  bool in_spec = f32_isinf(a.x) || f32_isinf(b.x) || (a.x == 0.0f) || (b.x == 0.0f) || f32_isinf(ab);
  fp64 spec_res = in_spec ? metal::float2(ab, 0.0f) : metal::float2(norm.x, 0.0f);
  fp64 r1 = (in_spec || f32_isinf(norm.x)) ? spec_res : norm;
  return (fp64_isnan(a) || fp64_isnan(b)) ? fp64_nan(rz) : r1;
}
inline fp64 fp64_div(fp64 a, fp64 b, uint rz) {
  bool nan_in = fp64_isnan(a) || fp64_isnan(b);
  float q1_raw = a.x / b.x;
  bool in_spec = (b.x == 0.0f) || f32_isinf(a.x) || f32_isinf(b.x) || f32_isinf(q1_raw);
  bool bad = nan_in || in_spec;
  fp64 safe_a = bad ? FP64_ONE : a;
  fp64 safe_b = bad ? FP64_ONE : b;
  float q1 = safe_a.x / safe_b.x;
  fp64 p1 = ds64_two_prod(q1, safe_b.x, rz);
  p1.y += q1 * safe_b.y;
  fp64 r = ds64_raw_add(safe_a, metal::float2(-p1.x, -p1.y), rz);
  float q2 = r.x / safe_b.x;
  fp64 p2 = ds64_two_prod(q2, safe_b.x, rz);
  p2.y += q2 * safe_b.y;
  r = ds64_raw_add(r, metal::float2(-p2.x, -p2.y), rz);
  float q3 = r.x / safe_b.x;
  fp64 out_v = ds64_quick_two_sum(q1, q2, rz);
  fp64 norm = ds64_raw_add(out_v, metal::float2(q3, 0.0f), rz);
  fp64 spec_res = in_spec ? metal::float2(q1_raw, 0.0f) : metal::float2(norm.x, 0.0f);
  fp64 r1 = (in_spec || f32_isinf(norm.x)) ? spec_res : norm;
  return nan_in ? fp64_nan(rz) : r1;
}
inline fp64 fp64_fma(fp64 a, fp64 b, fp64 c, uint rz) {
  bool nan_in = fp64_isnan(a) || fp64_isnan(b) || fp64_isnan(c);
  fp64 p_raw = ds64_raw_mul(a, b, rz);
  float ab = a.x * b.x;
  bool mul_spec = f32_isinf(a.x) || f32_isinf(b.x) || (a.x == 0.0f) || (b.x == 0.0f) || f32_isinf(ab);
  fp64 mul_res = mul_spec ? metal::float2(ab, 0.0f) : metal::float2(p_raw.x, 0.0f);
  fp64 p = (mul_spec || f32_isinf(p_raw.x)) ? mul_res : p_raw;
  fp64 norm = ds64_raw_add(p, c, rz);
  bool in_inf = f32_isinf(p.x) || f32_isinf(c.x);
  fp64 add_res = in_inf ? metal::float2(p.x + c.x, 0.0f) : metal::float2(norm.x, 0.0f);
  fp64 r1 = (in_inf || f32_isinf(norm.x)) ? add_res : norm;
  return (nan_in || fp64_isnan(p)) ? fp64_nan(rz) : r1;
}
inline fp64 fp64_sq(fp64 a, uint rz) { return fp64_mul(a, a, rz); }
inline fp64 fp64_sqrt(fp64 a, uint rz) {
  bool nan_in = fp64_isnan(a) || (a.x < 0.0f);
  bool zero_in = (a.x == 0.0f);
  bool inf_in = f32_isinf(a.x);
  bool bad = nan_in || zero_in || inf_in;
  fp64 safe_a = bad ? FP64_ONE : a;
  float x0 = 1.0f / metal::sqrt(safe_a.x);
  float r0 = safe_a.x * x0;
  fp64 p0 = ds64_two_prod(r0, r0, rz);
  fp64 r2 = ds64_raw_add(safe_a, metal::float2(-p0.x, -p0.y), rz);
  fp64 norm = ds64_quick_two_sum(r0, 0.5f * r2.x * x0, rz);
  fp64 r_inf = inf_in ? a : norm;
  fp64 r_zero = zero_in ? metal::float2(metal::sqrt(a.x), 0.0f) : r_inf;
  return nan_in ? fp64_nan(rz) : r_zero;
}
inline bool fp64_lt(fp64 a, fp64 b) { return (!(fp64_isnan(a) || fp64_isnan(b))) && ((a.x < b.x) || ((a.x == b.x) && (a.y < b.y))); }
inline bool fp64_le(fp64 a, fp64 b) { return (!(fp64_isnan(a) || fp64_isnan(b))) && ((a.x < b.x) || ((a.x == b.x) && (a.y <= b.y))); }
inline bool fp64_gt(fp64 a, fp64 b) { return fp64_lt(b, a); }
inline bool fp64_ge(fp64 a, fp64 b) { return fp64_le(b, a); }
inline bool fp64_eq(fp64 a, fp64 b) { return (!(fp64_isnan(a) || fp64_isnan(b))) && (a.x == b.x) && (a.y == b.y); }
inline bool fp64_ne(fp64 a, fp64 b) { return fp64_isnan(a) || fp64_isnan(b) || (a.x != b.x) || (a.y != b.y); }
inline fp64 fp64_floor(fp64 a, uint rz) {
  if (!fp64_isfinite(a)) { return a; }
  float fh = metal::floor(a.x);
  if (fh != a.x) { return metal::float2(fh, 0.0f); }
  return ds64_quick_two_sum(fh, metal::floor(a.y), rz);
}
inline fp64 fp64_ceil(fp64 a, uint rz) {
  if (!fp64_isfinite(a)) { return a; }
  float ch = metal::ceil(a.x);
  if (ch != a.x) { return metal::float2(ch, 0.0f); }
  return ds64_quick_two_sum(ch, metal::ceil(a.y), rz);
}
inline fp64 fp64_trunc(fp64 a, uint rz) {
  return (a.x >= 0.0f) ? fp64_floor(a, rz) : fp64_ceil(a, rz);
}
inline fp64 fp64_roundeven(fp64 a, uint rz) {
  if (!fp64_isfinite(a)) { return a; }
  float rh = metal::rint(a.x);
  if (metal::fabs(rh - a.x) == 0.5f && a.y != 0.0f) {
    return metal::float2((a.y > 0.0f) ? metal::floor(a.x + 1.0f) : metal::floor(a.x), 0.0f);
  }
  if (rh == a.x) { return ds64_quick_two_sum(rh, metal::rint(a.y), rz); }
  return metal::float2(rh, 0.0f);
}
inline fp64 fp64_ldexp(fp64 a, int e) {
  int e1 = metal::clamp(e, -126, 127);
  int e2 = metal::clamp(e - e1, -126, 127);
  int e3 = metal::clamp(e - e1 - e2, -126, 127);
  float hi = metal::ldexp(metal::ldexp(metal::ldexp(a.x, e1), e2), e3);
  float lo = metal::ldexp(metal::ldexp(metal::ldexp(a.y, e1), e2), e3);
  bool ok = f32_isfinite(hi) && f32_isfinite(lo);
  return metal::float2(hi, ok ? lo : 0.0f);
}
inline fp64 fp64_frexp(fp64 a, thread int& e_out, uint rz) {
  if (!fp64_isfinite(a) || a.x == 0.0f) { e_out = 0; return a; }
  int e0 = 0;
  float mhi = metal::frexp(a.x, e0);
  int s1 = metal::clamp(-e0, -126, 127);
  float mlo = metal::ldexp(metal::ldexp(a.y, s1), (-e0) - s1);
  fp64 m = ds64_quick_two_sum(mhi, mlo, rz);
  fp64 am = fp64_abs(m);
  if (fp64_ge(am, FP64_ONE)) { m *= 0.5f; e0 += 1; }
  else if (fp64_ne(m, FP64_ZERO) && fp64_lt(am, FP64_HALF)) { m *= 2.0f; e0 -= 1; }
  e_out = e0;
  return m;
}
inline fp64 fp64_fmin_nan_safe(fp64 a, fp64 b, uint rz) {
  if (fp64_isnan(a) || fp64_isnan(b)) { return fp64_nan(rz); }
  return fp64_lt(a, b) ? a : b;
}
inline fp64 fp64_fmax_nan_safe(fp64 a, fp64 b, uint rz) {
  if (fp64_isnan(a) || fp64_isnan(b)) { return fp64_nan(rz); }
  return fp64_gt(a, b) ? a : b;
}
inline fp64 fp64_sign(fp64 x) {
  if (fp64_isnan(x)) { return x; }
  if (fp64_gt(x, FP64_ZERO)) { return FP64_ONE; }
  if (fp64_lt(x, FP64_ZERO)) { return fp64_neg(FP64_ONE); }
  return FP64_ZERO;
}
inline fp64 fp64_copysign(fp64 a, fp64 b, uint rz) {
  if (fp64_isnan(a)) { return fp64_nan(rz); }
  fp64 mag = fp64_abs(a);
  if (mag.x == 0.0f && mag.y == 0.0f) {
    return metal::float2(as_type<float>(as_type<uint>(b.x) & 0x80000000u), 0.0f);
  }
  return fp64_signbit(b) ? fp64_neg(mag) : mag;
}
inline fp64 fp64_fmod(fp64 a, fp64 b, uint rz) {
  if (fp64_isnan(a) || fp64_isnan(b) || fp64_eq(b, FP64_ZERO) || fp64_isinf(a)) { return fp64_nan(rz); }
  if (fp64_isinf(b)) { return a; }
  fp64 q = fp64_trunc(fp64_div(a, b, rz), rz);
  return fp64_sub(a, fp64_mul(q, b, rz), rz);
}
inline fp64 fp64_exp(fp64 x, uint rz) {
  if (fp64_isnan(x)) { return x; }
  if (fp64_gt(x, metal::float2(8.872283173e+01f, -1.728534698e-06f))) { return fp64_pos_inf(rz); }
  if (fp64_lt(x, metal::float2(-1.039720840e+02f, 4.045410156e-06f))) { return FP64_ZERO; }
  fp64 kf = fp64_roundeven(fp64_mul(x, FP64_INV_LN2, rz), rz);
  int k = int(fp64_to_float(kf));
  fp64 r = fp64_sub(fp64_sub(x, fp64_mul(kf, FP64_LN2_HI, rz), rz), fp64_mul(kf, FP64_LN2_LO, rz), rz);
  fp64 p = metal::float2(2.505210794e-08f, 4.417623045e-16f);
  p = fp64_fma(p, r, metal::float2(2.755731998e-07f, -7.575112209e-15f), rz);
  p = fp64_fma(p, r, metal::float2(2.755731884e-06f, 3.793571224e-14f), rz);
  p = fp64_fma(p, r, metal::float2(2.480158764e-05f, -3.406996094e-13f), rz);
  p = fp64_fma(p, r, metal::float2(1.984127011e-04f, -2.725596875e-12f), rz);
  p = fp64_fma(p, r, metal::float2(1.388888923e-03f, -3.363109444e-11f), rz);
  p = fp64_fma(p, r, metal::float2(8.333333768e-03f, -4.346172033e-10f), rz);
  p = fp64_fma(p, r, metal::float2(4.166666791e-02f, -1.241763470e-09f), rz);
  p = fp64_fma(p, r, metal::float2(1.666666716e-01f, -4.967053879e-09f), rz);
  p = fp64_fma(p, r, FP64_HALF, rz);
  p = fp64_fma(p, r, FP64_ONE, rz);
  p = fp64_fma(p, r, FP64_ONE, rz);
  return fp64_ldexp(p, k);
}
inline fp64 fp64_expm1(fp64 x, uint rz) {
  if (fp64_isnan(x)) { return x; }
  if (fp64_gt(fp64_abs(x), metal::float2(0.25f, 0.0f))) { return fp64_sub(fp64_exp(x, rz), FP64_ONE, rz); }
  fp64 p = metal::float2(2.087675588e-09f, 1.108283981e-16f);
  p = fp64_fma(p, x, metal::float2(2.505210794e-08f, 4.417623045e-16f), rz);
  p = fp64_fma(p, x, metal::float2(2.755731998e-07f, -7.575112209e-15f), rz);
  p = fp64_fma(p, x, metal::float2(2.755731884e-06f, 3.793571224e-14f), rz);
  p = fp64_fma(p, x, metal::float2(2.480158764e-05f, -3.406996094e-13f), rz);
  p = fp64_fma(p, x, metal::float2(1.984127011e-04f, -2.725596875e-12f), rz);
  p = fp64_fma(p, x, metal::float2(1.388888923e-03f, -3.363109444e-11f), rz);
  p = fp64_fma(p, x, metal::float2(8.333333768e-03f, -4.346172033e-10f), rz);
  p = fp64_fma(p, x, metal::float2(4.166666791e-02f, -1.241763470e-09f), rz);
  p = fp64_fma(p, x, metal::float2(1.666666716e-01f, -4.967053879e-09f), rz);
  p = fp64_fma(p, x, FP64_HALF, rz);
  p = fp64_fma(p, x, FP64_ONE, rz);
  return fp64_mul(p, x, rz);
}
inline fp64 fp64_log(fp64 x, uint rz) {
  if (fp64_isnan(x) || fp64_lt(x, FP64_ZERO)) { return fp64_nan(rz); }
  if (fp64_eq(x, FP64_ZERO)) { return fp64_neg(fp64_pos_inf(rz)); }
  if (fp64_isinf(x)) { return fp64_pos_inf(rz); }
  int e = 0;
  fp64 m = fp64_frexp(x, e, rz);
  if (fp64_lt(m, FP64_SQRT_HALF)) { m = fp64_mul(m, FP64_TWO, rz); e -= 1; }
  fp64 u = fp64_div(fp64_sub(m, FP64_ONE, rz), fp64_add(m, FP64_ONE, rz), rz);
  fp64 u2 = fp64_sq(u, rz);
  fp64 poly = metal::float2(5.263157934e-02f, -3.921358238e-10f);
  poly = fp64_fma(poly, u2, metal::float2(5.882352963e-02f, -2.191347243e-10f), rz);
  poly = fp64_fma(poly, u2, metal::float2(6.666667014e-02f, -3.476937627e-09f), rz);
  poly = fp64_fma(poly, u2, metal::float2(7.692307979e-02f, -2.865607973e-09f), rz);
  poly = fp64_fma(poly, u2, metal::float2(9.090909362e-02f, -2.709302116e-09f), rz);
  poly = fp64_fma(poly, u2, metal::float2(1.111111119e-01f, -8.278422947e-10f), rz);
  poly = fp64_fma(poly, u2, metal::float2(1.428571492e-01f, -6.386212004e-09f), rz);
  poly = fp64_fma(poly, u2, metal::float2(2.000000030e-01f, -2.980232283e-09f), rz);
  poly = fp64_fma(poly, u2, metal::float2(3.333333433e-01f, -9.934107759e-09f), rz);
  poly = fp64_fma(poly, u2, FP64_ONE, rz);
  fp64 ln_m = fp64_mul(FP64_TWO, fp64_mul(u, poly, rz), rz);
  fp64 ef = fp64_from_int(e, rz);
  return fp64_add(fp64_add(fp64_mul(ef, FP64_LN2_HI, rz), ln_m, rz), fp64_mul(ef, FP64_LN2_LO, rz), rz);
}
inline fp64 fp64_log1p(fp64 x, uint rz) {
  if (fp64_isnan(x)) { return x; }
  if (fp64_gt(fp64_abs(x), metal::float2(0.25f, 0.0f))) { return fp64_log(fp64_add(FP64_ONE, x, rz), rz); }
  fp64 u = fp64_div(x, fp64_add(FP64_TWO, x, rz), rz);
  fp64 u2 = fp64_sq(u, rz);
  fp64 poly = metal::float2(5.882352963e-02f, -2.191347243e-10f);
  poly = fp64_fma(poly, u2, metal::float2(6.666667014e-02f, -3.476937627e-09f), rz);
  poly = fp64_fma(poly, u2, metal::float2(7.692307979e-02f, -2.865607973e-09f), rz);
  poly = fp64_fma(poly, u2, metal::float2(9.090909362e-02f, -2.709302116e-09f), rz);
  poly = fp64_fma(poly, u2, metal::float2(1.111111119e-01f, -8.278422947e-10f), rz);
  poly = fp64_fma(poly, u2, metal::float2(1.428571492e-01f, -6.386212004e-09f), rz);
  poly = fp64_fma(poly, u2, metal::float2(2.000000030e-01f, -2.980232283e-09f), rz);
  poly = fp64_fma(poly, u2, metal::float2(3.333333433e-01f, -9.934107759e-09f), rz);
  poly = fp64_fma(poly, u2, FP64_ONE, rz);
  return fp64_mul(FP64_TWO, fp64_mul(u, poly, rz), rz);
}
inline fp64 fp64_log10(fp64 x, uint rz) { return fp64_mul(fp64_log(x, rz), FP64_INV_LN10, rz); }
inline fp64 fp64_sin_poly(fp64 x, uint rz) {
  fp64 x2 = fp64_sq(x, rz);
  fp64 p = metal::float2(1.605904437e-10f, -5.352526512e-18f);
  p = fp64_fma(p, x2, metal::float2(-2.505210794e-08f, -4.417623045e-16f), rz);
  p = fp64_fma(p, x2, metal::float2(2.755731884e-06f, 3.793571224e-14f), rz);
  p = fp64_fma(p, x2, metal::float2(-1.984127011e-04f, 2.725596875e-12f), rz);
  p = fp64_fma(p, x2, metal::float2(8.333333768e-03f, -4.346172033e-10f), rz);
  p = fp64_fma(p, x2, metal::float2(-1.666666716e-01f, 4.967053879e-09f), rz);
  return fp64_add(x, fp64_mul(x, fp64_mul(x2, p, rz), rz), rz);
}
inline fp64 fp64_cos_poly(fp64 x, uint rz) {
  fp64 x2 = fp64_sq(x, rz);
  fp64 p = metal::float2(2.087675588e-09f, 1.108283981e-16f);
  p = fp64_fma(p, x2, metal::float2(-2.755731998e-07f, 7.575112209e-15f), rz);
  p = fp64_fma(p, x2, metal::float2(2.480158764e-05f, -3.406996094e-13f), rz);
  p = fp64_fma(p, x2, metal::float2(-1.388888923e-03f, 3.363109444e-11f), rz);
  p = fp64_fma(p, x2, metal::float2(4.166666791e-02f, -1.241763470e-09f), rz);
  p = fp64_fma(p, x2, metal::float2(-0.5f, 0.0f), rz);
  return fp64_fma(p, x2, FP64_ONE, rz);
}
inline void fp64_sincos(fp64 x, thread fp64& s_out, thread fp64& c_out, uint rz) {
  if (!fp64_isfinite(x)) { s_out = fp64_nan(rz); c_out = fp64_nan(rz); return; }
  fp64 kf = fp64_roundeven(fp64_mul(x, FP64_TWO_OVER_PI, rz), rz);
  fp64 q4 = fp64_floor(metal::float2(kf.x * 0.25f, kf.y * 0.25f), rz);
  fp64 km4 = fp64_sub(kf, metal::float2(q4.x * 4.0f, q4.y * 4.0f), rz);
  int k = int(metal::rint(km4.x + km4.y)) & 3;
  fp64 r = fp64_sub(fp64_sub(x, fp64_mul(kf, FP64_HALF_PI_0, rz), rz), fp64_mul(kf, FP64_HALF_PI_1, rz), rz);
  fp64 sp = fp64_sin_poly(r, rz);
  fp64 cp = fp64_cos_poly(r, rz);
  if (k == 0) { s_out = sp; c_out = cp; }
  else if (k == 1) { s_out = cp; c_out = fp64_neg(sp); }
  else if (k == 2) { s_out = fp64_neg(sp); c_out = fp64_neg(cp); }
  else { s_out = fp64_neg(cp); c_out = sp; }
}
inline fp64 fp64_sin(fp64 x, uint rz) { fp64 s; fp64 c; fp64_sincos(x, s, c, rz); return s; }
inline fp64 fp64_cos(fp64 x, uint rz) { fp64 s; fp64 c; fp64_sincos(x, s, c, rz); return c; }
inline fp64 fp64_tan(fp64 x, uint rz) { fp64 s; fp64 c; fp64_sincos(x, s, c, rz); return fp64_div(s, c, rz); }
inline fp64 fp64_sinh(fp64 x, uint rz) {
  if (fp64_isnan(x)) { return x; }
  fp64 ax = fp64_abs(x);
  if (fp64_lt(ax, FP64_ONE)) {
    return fp64_mul(FP64_HALF, fp64_sub(fp64_expm1(x, rz), fp64_expm1(fp64_neg(x), rz), rz), rz);
  }
  fp64 ep = fp64_exp(ax, rz);
  fp64 val = fp64_mul(FP64_HALF, fp64_sub(ep, fp64_div(FP64_ONE, ep, rz), rz), rz);
  return fp64_signbit(x) ? fp64_neg(val) : val;
}
inline fp64 fp64_cosh(fp64 x, uint rz) {
  if (fp64_isnan(x)) { return x; }
  fp64 ep = fp64_exp(fp64_abs(x), rz);
  return fp64_mul(FP64_HALF, fp64_add(ep, fp64_div(FP64_ONE, ep, rz), rz), rz);
}
inline fp64 fp64_tanh(fp64 x, uint rz) {
  if (fp64_isnan(x)) { return x; }
  fp64 ax = fp64_abs(x);
  if (fp64_ge(ax, metal::float2(20.0f, 0.0f))) { return fp64_signbit(x) ? fp64_neg(FP64_ONE) : FP64_ONE; }
  fp64 e2m1 = fp64_expm1(fp64_mul(FP64_TWO, ax, rz), rz);
  fp64 t = fp64_div(e2m1, fp64_add(e2m1, FP64_TWO, rz), rz);
  return fp64_signbit(x) ? fp64_neg(t) : t;
}
inline fp64 fp64_atan(fp64 x, uint rz) {
  if (fp64_isnan(x)) { return x; }
  bool neg = fp64_signbit(x);
  fp64 ax = fp64_abs(x);
  if (fp64_isinf(ax)) { return neg ? fp64_neg(FP64_HALF_PI) : FP64_HALF_PI; }
  int region = 0;
  fp64 t = ax;
  if (fp64_gt(ax, metal::float2(2.414213657e+00f, -9.500605813e-08f))) {
    t = fp64_div(FP64_ONE, ax, rz); region = 2;
  } else if (fp64_gt(ax, metal::float2(4.142135680e-01f, -5.599088304e-09f))) {
    t = fp64_div(fp64_sub(ax, FP64_ONE, rz), fp64_add(ax, FP64_ONE, rz), rz); region = 1;
  }
  fp64 t2 = fp64_sq(t, rz);
  fp64 p = metal::float2(-4.347826168e-02f, 8.098457460e-10f);
  p = fp64_fma(p, t2, metal::float2(4.761904851e-02f, -8.869738832e-10f), rz);
  p = fp64_fma(p, t2, metal::float2(-5.263157934e-02f, 3.921358238e-10f), rz);
  p = fp64_fma(p, t2, metal::float2(5.882352963e-02f, -2.191347243e-10f), rz);
  p = fp64_fma(p, t2, metal::float2(-6.666667014e-02f, 3.476937627e-09f), rz);
  p = fp64_fma(p, t2, metal::float2(7.692307979e-02f, -2.865607973e-09f), rz);
  p = fp64_fma(p, t2, metal::float2(-9.090909362e-02f, 2.709302116e-09f), rz);
  p = fp64_fma(p, t2, metal::float2(1.111111119e-01f, -8.278422947e-10f), rz);
  p = fp64_fma(p, t2, metal::float2(-1.428571492e-01f, 6.386212004e-09f), rz);
  p = fp64_fma(p, t2, metal::float2(2.000000030e-01f, -2.980232283e-09f), rz);
  p = fp64_fma(p, t2, metal::float2(-3.333333433e-01f, 9.934107759e-09f), rz);
  fp64 res = fp64_add(t, fp64_mul(t, fp64_mul(t2, p, rz), rz), rz);
  if (region == 1) { res = fp64_add(FP64_QUARTER_PI, res, rz); }
  else if (region == 2) { res = fp64_sub(FP64_HALF_PI, res, rz); }
  return neg ? fp64_neg(res) : res;
}
inline fp64 fp64_atan2(fp64 y, fp64 x, uint rz) {
  if (fp64_isnan(y) || fp64_isnan(x)) { return fp64_nan(rz); }
  if (fp64_isinf(y)) {
    if (fp64_isinf(x)) {
      fp64 q = fp64_signbit(x) ? fp64_add(FP64_HALF_PI, FP64_QUARTER_PI, rz) : FP64_QUARTER_PI;
      return fp64_signbit(y) ? fp64_neg(q) : q;
    }
    return fp64_signbit(y) ? fp64_neg(FP64_HALF_PI) : FP64_HALF_PI;
  }
  if (fp64_isinf(x)) {
    if (fp64_signbit(x)) {
      return fp64_signbit(y) ? fp64_neg(FP64_PI) : FP64_PI;
    }
    return FP64_ZERO;
  }
  if (fp64_gt(x, FP64_ZERO)) { return fp64_atan(fp64_div(y, x, rz), rz); }
  if (fp64_lt(x, FP64_ZERO)) {
    fp64 a = fp64_atan(fp64_div(y, x, rz), rz);
    return fp64_ge(y, FP64_ZERO) ? fp64_add(a, FP64_PI, rz) : fp64_sub(a, FP64_PI, rz);
  }
  if (fp64_gt(y, FP64_ZERO)) { return FP64_HALF_PI; }
  if (fp64_lt(y, FP64_ZERO)) { return fp64_neg(FP64_HALF_PI); }
  return FP64_ZERO;
}
inline fp64 fp64_asin(fp64 x, uint rz) {
  if (fp64_isnan(x) || fp64_gt(fp64_abs(x), FP64_ONE)) { return fp64_nan(rz); }
  return fp64_atan2(x, fp64_sqrt(fp64_sub(FP64_ONE, fp64_sq(x, rz), rz), rz), rz);
}
inline fp64 fp64_acos(fp64 x, uint rz) { return fp64_sub(FP64_HALF_PI, fp64_asin(x, rz), rz); }
inline fp64 fp64_hypot(fp64 x, fp64 y, uint rz) {
  if (fp64_isinf(x) || fp64_isinf(y)) { return fp64_pos_inf(rz); }
  if (fp64_isnan(x) || fp64_isnan(y)) { return fp64_nan(rz); }
  fp64 ax = fp64_abs(x);
  fp64 ay = fp64_abs(y);
  if (fp64_lt(ax, ay)) { fp64 tmp = ax; ax = ay; ay = tmp; }
  if (fp64_eq(ax, FP64_ZERO)) { return FP64_ZERO; }
  fp64 r = fp64_div(ay, ax, rz);
  return fp64_mul(ax, fp64_sqrt(fp64_add(FP64_ONE, fp64_sq(r, rz), rz), rz), rz);
}
inline fp64 fp64_cbrt(fp64 x, uint rz) {
  if (fp64_isnan(x) || fp64_eq(x, FP64_ZERO) || fp64_isinf(x)) { return x; }
  bool neg = fp64_signbit(x);
  fp64 ax = fp64_abs(x);
  fp64 y = fp64_exp(fp64_div(fp64_log(ax, rz), metal::float2(3.0f, 0.0f), rz), rz);
  for (int it = 0; it < 2; ++it) {
    fp64 y3 = fp64_mul(y, fp64_sq(y, rz), rz);
    y = fp64_mul(y, fp64_div(fp64_add(y3, fp64_mul(FP64_TWO, ax, rz), rz),
                             fp64_add(fp64_mul(FP64_TWO, y3, rz), ax, rz), rz), rz);
  }
  return neg ? fp64_neg(y) : y;
}
inline fp64 fp64_pow(fp64 b, fp64 e, uint rz) {
  if (fp64_eq(e, FP64_ZERO)) { return FP64_ONE; }
  if (fp64_eq(b, FP64_ONE)) { return FP64_ONE; }
  if (fp64_isnan(b) || fp64_isnan(e)) { return fp64_nan(rz); }
  if (fp64_isinf(e)) {
    fp64 ab = fp64_abs(b);
    if (fp64_eq(ab, FP64_ONE)) { return FP64_ONE; }
    if (fp64_gt(e, FP64_ZERO)) {
      return fp64_gt(ab, FP64_ONE) ? fp64_pos_inf(rz) : FP64_ZERO;
    }
    return fp64_lt(ab, FP64_ONE) ? fp64_pos_inf(rz) : FP64_ZERO;
  }
  if (fp64_eq(b, FP64_ZERO)) { return fp64_gt(e, FP64_ZERO) ? FP64_ZERO : fp64_pos_inf(rz); }
  if (fp64_isinf(b) && fp64_lt(b, FP64_ZERO)) {
    fp64 ei = fp64_roundeven(e, rz);
    fp64 half_e = fp64_mul(ei, FP64_HALF, rz);
    bool odd = fp64_eq(ei, e) && fp64_ne(fp64_roundeven(half_e, rz), half_e);
    fp64 mag = fp64_gt(e, FP64_ZERO) ? fp64_pos_inf(rz) : FP64_ZERO;
    return odd ? fp64_neg(mag) : mag;
  }
  if (fp64_lt(b, FP64_ZERO)) {
    fp64 ei = fp64_roundeven(e, rz);
    if (fp64_eq(ei, e)) {
      fp64 res = fp64_exp(fp64_mul(e, fp64_log(fp64_neg(b), rz), rz), rz);
      fp64 half_e = fp64_mul(ei, FP64_HALF, rz);
      return fp64_ne(fp64_roundeven(half_e, rz), half_e) ? fp64_neg(res) : res;
    }
    return fp64_nan(rz);
  }
  return fp64_exp(fp64_mul(e, fp64_log(b, rz), rz), rz);
}
inline fp64 fp64_cody_erf_core(fp64 x, bool do_erfc, uint rz) {
  if (fp64_isnan(x)) { return x; }
  fp64 y = fp64_abs(x);
  bool xneg = fp64_lt(x, FP64_ZERO);
  if (fp64_le(y, metal::float2(4.6875e-01f, 0.0f))) {
    fp64 z = fp64_sq(y, rz);
    fp64 xnum = fp64_mul(metal::float2(1.857777089e-01f, -2.703450797e-09f), z, rz);
    fp64 xden = z;
    xnum = fp64_mul(fp64_add(xnum, metal::float2(3.161123753e+00f, -8.723429090e-09f), rz), z, rz);
    xden = fp64_mul(fp64_add(xden, metal::float2(2.360129166e+01f, -7.041500112e-07f), rz), z, rz);
    xnum = fp64_mul(fp64_add(xnum, metal::float2(1.138641510e+02f, 3.150073553e-06f), rz), z, rz);
    xden = fp64_mul(fp64_add(xden, metal::float2(2.440246429e+02f, -5.009891538e-06f), rz), z, rz);
    xnum = fp64_mul(fp64_add(xnum, metal::float2(3.774852295e+02f, 8.193114809e-06f), rz), z, rz);
    xden = fp64_mul(fp64_add(xden, metal::float2(1.282616577e+03f, -5.107106699e-05f), rz), z, rz);
    fp64 res = fp64_div(
      fp64_mul(x, fp64_add(xnum, metal::float2(3.209377686e+03f, -9.640840290e-05f), rz), rz),
      fp64_add(xden, metal::float2(2.844236816e+03f, 1.703292037e-05f), rz), rz);
    return do_erfc ? fp64_sub(FP64_ONE, res, rz) : res;
  }
  fp64 res;
  if (fp64_le(y, metal::float2(4.0f, 0.0f))) {
    fp64 xnum = fp64_mul(metal::float2(2.153115375e-08f, -2.013701586e-16f), y, rz);
    fp64 xden = y;
    xnum = fp64_mul(fp64_add(xnum, metal::float2(5.641884804e-01f, 1.661147309e-08f), rz), y, rz);
    xden = fp64_mul(fp64_add(xden, metal::float2(1.574492645e+01f, -3.419268921e-07f), rz), y, rz);
    xnum = fp64_mul(fp64_add(xnum, metal::float2(8.883150101e+00f, -3.063196345e-07f), rz), y, rz);
    xden = fp64_mul(fp64_add(xden, metal::float2(1.176939545e+02f, -3.576461040e-06f), rz), y, rz);
    xnum = fp64_mul(fp64_add(xnum, metal::float2(6.611919403e+01f, -3.393620091e-06f), rz), y, rz);
    xden = fp64_mul(fp64_add(xden, metal::float2(5.371810913e+02f, 1.055341636e-05f), rz), y, rz);
    xnum = fp64_mul(fp64_add(xnum, metal::float2(2.986351318e+02f, 6.361462511e-06f), rz), y, rz);
    xden = fp64_mul(fp64_add(xden, metal::float2(1.621389526e+03f, 4.819950118e-05f), rz), y, rz);
    xnum = fp64_mul(fp64_add(xnum, metal::float2(8.819522095e+02f, 1.176911246e-05f), rz), y, rz);
    xden = fp64_mul(fp64_add(xden, metal::float2(3.290799316e+03f, -8.067279123e-05f), rz), y, rz);
    xnum = fp64_mul(fp64_add(xnum, metal::float2(1.712047607e+03f, 5.212195902e-06f), rz), y, rz);
    xden = fp64_mul(fp64_add(xden, metal::float2(4.362619141e+03f, -5.048175080e-05f), rz), y, rz);
    xnum = fp64_mul(fp64_add(xnum, metal::float2(2.051078369e+03f, 8.685447028e-06f), rz), y, rz);
    xden = fp64_mul(fp64_add(xden, metal::float2(3.439367676e+03f, -1.637528385e-06f), rz), y, rz);
    res = fp64_div(fp64_add(xnum, metal::float2(1.230339355e+03f, -6.707527973e-07f), rz),
                   fp64_add(xden, metal::float2(1.230339355e+03f, -6.650004707e-07f), rz), rz);
  } else {
    if (fp64_ge(y, metal::float2(2.720000076e+01f, -7.629394645e-07f))) {
      if (!do_erfc) { return xneg ? fp64_neg(FP64_ONE) : FP64_ONE; }
      return xneg ? FP64_TWO : FP64_ZERO;
    }
    fp64 z = fp64_div(FP64_ONE, fp64_sq(y, rz), rz);
    fp64 xnum = fp64_mul(metal::float2(1.631538756e-02f, -4.246152041e-10f), z, rz);
    fp64 xden = z;
    xnum = fp64_mul(fp64_add(xnum, metal::float2(3.053266406e-01f, -5.644694046e-09f), rz), z, rz);
    xden = fp64_mul(fp64_add(xden, metal::float2(2.568520308e+00f, -1.152510691e-07f), rz), z, rz);
    xnum = fp64_mul(fp64_add(xnum, metal::float2(3.603448868e-01f, 1.317001974e-08f), rz), z, rz);
    xden = fp64_mul(fp64_add(xden, metal::float2(1.872952819e+00f, 3.105291668e-08f), rz), z, rz);
    xnum = fp64_mul(fp64_add(xnum, metal::float2(1.257817298e-01f, -3.706161156e-09f), rz), z, rz);
    xden = fp64_mul(fp64_add(xden, metal::float2(5.279051065e-01f, -3.593066289e-09f), rz), z, rz);
    xnum = fp64_mul(fp64_add(xnum, metal::float2(1.608378440e-02f, 7.473254793e-10f), rz), z, rz);
    xden = fp64_mul(fp64_add(xden, metal::float2(6.051834300e-02f, -1.689162810e-09f), rz), z, rz);
    res = fp64_div(fp64_mul(z, fp64_add(xnum, metal::float2(6.587491371e-04f, 2.445608299e-11f), rz), rz),
                   fp64_add(xden, metal::float2(2.335204976e-03f, 5.891749762e-13f), rz), rz);
    res = fp64_div(fp64_sub(FP64_INV_SQRT_PI, res, rz), y, rz);
  }
  fp64 ysq = fp64_ldexp(fp64_trunc(fp64_ldexp(y, 4), rz), -4);
  fp64 dl = fp64_mul(fp64_sub(y, ysq, rz), fp64_add(y, ysq, rz), rz);
  res = fp64_mul(fp64_mul(fp64_exp(fp64_neg(fp64_sq(ysq, rz)), rz), fp64_exp(fp64_neg(dl), rz), rz), res, rz);
  if (!do_erfc) {
    fp64 r = fp64_add(fp64_sub(FP64_HALF, res, rz), FP64_HALF, rz);
    return xneg ? fp64_neg(r) : r;
  }
  return xneg ? fp64_sub(FP64_TWO, res, rz) : res;
}
inline fp64 fp64_erf(fp64 x, uint rz) { return fp64_cody_erf_core(x, false, rz); }
inline fp64 fp64_erfc(fp64 x, uint rz) { return fp64_cody_erf_core(x, true, rz); }

inline float tvb_log10_f(float x, uint rz) { return fp64_to_float(fp64_log10(fp64_from_float(x), rz)); }
inline float tvb_erf_f(float x, uint rz) { return fp64_to_float(fp64_erf(fp64_from_float(x), rz)); }
inline float tvb_erfc_f(float x, uint rz) { return fp64_to_float(fp64_erfc(fp64_from_float(x), rz)); }
inline float tvb_cbrt_f(float x, uint rz) { return fp64_to_float(fp64_cbrt(fp64_from_float(x), rz)); }
inline float tvb_hypot_f(float a, float b, uint rz) { return fp64_to_float(fp64_hypot(fp64_from_float(a), fp64_from_float(b), rz)); }
)MSL";
}

/// @brief Emit the right-hand side WGSL or MSL expression for a single `ExprProgram::Instr`.
/// @param ins SSA instruction to translate.
/// @param is_msl Emit Metal MSL (`true`) or WebGPU WGSL (`false`) syntax.
/// @param use_ds64 Emit double-single `fp64` (`true`) or native `f32`/`float` (`false`) arithmetic.
/// @param consts_f32 Program `float` constant table.
/// @param consts_f64 Program `double` constant table.
/// @param eff_n_svar Effective state-variable slot bound.
/// @param eff_n_cvar Effective coupling-variable slot bound.
/// @param eff_n_parm Effective parameter slot bound.
/// @param eff_n_lc Effective local-coupling channel bound.
/// @return Shader source expression evaluating @p ins in the target language and precision mode.
/// @note Preserves IEEE-754 NaN propagation on `Min`/`Max`/`Clip` and safe `Pow`/`Fmod` helpers across WGSL and MSL.
std::string emit_expr_instr_rhs(const ExprProgram::Instr &ins, bool is_msl,
                                bool use_ds64,
                                const std::vector<float> &consts_f32,
                                const std::vector<double> &consts_f64,
                                int eff_n_svar, int eff_n_cvar, int eff_n_parm,
                                int eff_n_lc) {
  auto reg = [](uint32_t idx) { return "r" + std::to_string(idx); };
  auto sel = [&](const std::string &cond, const std::string &t,
                 const std::string &f) {
    if (is_msl) return "(" + cond + " ? " + t + " : " + f + ")";
    return "select(" + f + ", " + t + ", " + cond + ")";
  };
  const std::string zero_s =
      use_ds64 ? std::string("FP64_ZERO") : (is_msl ? "0.0f" : "0.0");
  const std::string one_s =
      use_ds64 ? std::string("FP64_ONE") : (is_msl ? "1.0f" : "1.0");
  const std::string sim_tail = is_msl ? ", sim_words)" : ")";
  auto wrap_in = [&](const std::string &expr) {
    return use_ds64 ? ("fp64_from_float(" + expr + ")") : expr;
  };
  auto mfn = [&](const char *name) {
    return is_msl ? (std::string("metal::") + name) : std::string(name);
  };

  using Op = ExprProgram::Op;
  switch (ins.op) {
    case Op::Const:
      return use_ds64 ? fmt_fp64_lit(consts_f64[ins.a], is_msl, "rz")
                      : fmt_f32_lit(consts_f32[ins.a], is_msl, "rz");
    case Op::Parm: {
      if (static_cast<int>(ins.a) >= eff_n_parm) return zero_s;
      const std::string cond = "(" + std::to_string(ins.a) + "u < n_parm_rt && p_base != 0xFFFFFFFFu)";
      const std::string ld =
          wrap_in("sim_f32(pk + " + std::to_string(ins.a) + "u * B_stride" + sim_tail);
      return sel(cond, ld, zero_s);
    }
    case Op::State: {
      if (static_cast<int>(ins.a) >= eff_n_svar) return zero_s;
      const std::string cond = "(" + std::to_string(ins.a) + "u < n_svar_rt)";
      const std::string ld =
          wrap_in("sim_f32(x_base + " + std::to_string(ins.a) + "u * stride_sv + nb" + sim_tail);
      return sel(cond, ld, zero_s);
    }
    case Op::Cvar: {
      if (static_cast<int>(ins.a) >= eff_n_cvar) return zero_s;
      const std::string cond =
          "(c_base != 0xFFFFFFFFu && " + std::to_string(ins.a) + "u < n_cvar_rt)";
      const std::string ld =
          wrap_in("sim_f32(c_base + " + std::to_string(ins.a) + "u * stride_sv + nb" + sim_tail);
      return sel(cond, ld, zero_s);
    }
    case Op::Lc: {
      if (static_cast<int>(ins.a) >= eff_n_lc) return zero_s;
      const std::string cond =
          "(has_lc != 0u && lc_base != 0xFFFFFFFFu && " + std::to_string(ins.a) + "u < n_lc_rt)";
      const std::string ld =
          wrap_in("sim_f32(lc_base + " + std::to_string(ins.a) + "u * stride_sv + nb" + sim_tail);
      return sel(cond, ld, zero_s);
    }
    case Op::Neg: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_neg(" + a + ")") : ("(-(" + a + "))");
    }
    case Op::Not: {
      const std::string a = reg(ins.a);
      const std::string c = use_ds64 ? ("fp64_eq(" + a + ", FP64_ZERO)") : ("(" + a + " == " + zero_s + ")");
      return sel(c, one_s, zero_s);
    }
    case Op::Sqr: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_sq(" + a + ", rz)") : ("(" + a + " * " + a + ")");
    }
    case Op::Exp: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_exp(" + a + ", rz)") : (mfn("exp") + "(" + a + ")");
    }
    case Op::Log: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_log(" + a + ", rz)") : (mfn("log") + "(" + a + ")");
    }
    case Op::Log10: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_log10(" + a + ", rz)") : ("tvb_log10_f(" + a + ", rz)");
    }
    case Op::Log1p: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_log1p(" + a + ", rz)") : ("tvb_log1p_f(" + a + ", rz)");
    }
    case Op::Expm1: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_expm1(" + a + ", rz)") : ("tvb_expm1_f(" + a + ")");
    }
    case Op::Sqrt: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_sqrt(" + a + ", rz)") : (mfn("sqrt") + "(" + a + ")");
    }
    case Op::Cbrt: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_cbrt(" + a + ", rz)") : ("tvb_cbrt_f(" + a + ", rz)");
    }
    case Op::Sin: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_sin(" + a + ", rz)") : (mfn("sin") + "(" + a + ")");
    }
    case Op::Cos: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_cos(" + a + ", rz)") : (mfn("cos") + "(" + a + ")");
    }
    case Op::Tan: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_tan(" + a + ", rz)") : (mfn("tan") + "(" + a + ")");
    }
    case Op::Tanh: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_tanh(" + a + ", rz)") : (mfn("tanh") + "(" + a + ")");
    }
    case Op::Sinh: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_sinh(" + a + ", rz)") : (mfn("sinh") + "(" + a + ")");
    }
    case Op::Cosh: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_cosh(" + a + ", rz)") : (mfn("cosh") + "(" + a + ")");
    }
    case Op::Atan: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_atan(" + a + ", rz)") : (mfn("atan") + "(" + a + ")");
    }
    case Op::Asin: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_asin(" + a + ", rz)") : (mfn("asin") + "(" + a + ")");
    }
    case Op::Acos: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_acos(" + a + ", rz)") : (mfn("acos") + "(" + a + ")");
    }
    case Op::Abs: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_abs(" + a + ")") : ((is_msl ? "metal::fabs(" : "abs(") + a + ")");
    }
    case Op::Floor: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_floor(" + a + ", rz)") : (mfn("floor") + "(" + a + ")");
    }
    case Op::Ceil: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_ceil(" + a + ", rz)") : (mfn("ceil") + "(" + a + ")");
    }
    case Op::Sign: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_sign(" + a + ")") : ("tvb_sign_f(" + a + ")");
    }
    case Op::Erf: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_erf(" + a + ", rz)") : ("tvb_erf_f(" + a + ", rz)");
    }
    case Op::Erfc: {
      const std::string a = reg(ins.a);
      return use_ds64 ? ("fp64_erfc(" + a + ", rz)") : ("tvb_erfc_f(" + a + ", rz)");
    }
    case Op::Isnan: {
      const std::string a = reg(ins.a);
      return sel(use_ds64 ? ("fp64_isnan(" + a + ")") : ("f32_isnan(" + a + ")"), one_s, zero_s);
    }
    case Op::Isinf: {
      const std::string a = reg(ins.a);
      return sel(use_ds64 ? ("fp64_isinf(" + a + ")") : ("f32_isinf(" + a + ")"), one_s, zero_s);
    }
    case Op::Isfinite: {
      const std::string a = reg(ins.a);
      return sel(use_ds64 ? ("fp64_isfinite(" + a + ")") : ("f32_isfinite(" + a + ")"), one_s, zero_s);
    }
    case Op::Add: {
      const std::string a = reg(ins.a), b = reg(ins.b);
      return use_ds64 ? ("fp64_add(" + a + ", " + b + ", rz)") : ("(" + a + " + " + b + ")");
    }
    case Op::Sub: {
      const std::string a = reg(ins.a), b = reg(ins.b);
      return use_ds64 ? ("fp64_sub(" + a + ", " + b + ", rz)") : ("(" + a + " - " + b + ")");
    }
    case Op::Mul: {
      const std::string a = reg(ins.a), b = reg(ins.b);
      return use_ds64 ? ("fp64_mul(" + a + ", " + b + ", rz)") : ("(" + a + " * " + b + ")");
    }
    case Op::Div: {
      const std::string a = reg(ins.a), b = reg(ins.b);
      return use_ds64 ? ("fp64_div(" + a + ", " + b + ", rz)") : ("(" + a + " / " + b + ")");
    }
    case Op::Pow: {
      const std::string a = reg(ins.a), b = reg(ins.b);
      return use_ds64 ? ("fp64_pow(" + a + ", " + b + ", rz)") : ("tvb_pow_f(" + a + ", " + b + ", rz)");
    }
    case Op::Fmod: {
      const std::string a = reg(ins.a), b = reg(ins.b);
      return use_ds64 ? ("fp64_fmod(" + a + ", " + b + ", rz)") : ("tvb_fmod_f(" + a + ", " + b + ", rz)");
    }
    case Op::Atan2: {
      const std::string a = reg(ins.a), b = reg(ins.b);
      return use_ds64 ? ("fp64_atan2(" + a + ", " + b + ", rz)") : (mfn("atan2") + "(" + a + ", " + b + ")");
    }
    case Op::Copysign: {
      const std::string a = reg(ins.a), b = reg(ins.b);
      return use_ds64 ? ("fp64_copysign(" + a + ", " + b + ", rz)")
                      : ((is_msl ? "metal::copysign(" : "tvb_copysign_f(") + a + ", " + b + ")");
    }
    case Op::Hypot: {
      const std::string a = reg(ins.a), b = reg(ins.b);
      return use_ds64 ? ("fp64_hypot(" + a + ", " + b + ", rz)") : ("tvb_hypot_f(" + a + ", " + b + ", rz)");
    }
    case Op::Min: {
      const std::string a = reg(ins.a), b = reg(ins.b);
      return use_ds64 ? ("fp64_fmin_nan_safe(" + a + ", " + b + ", rz)")
                      : ("tvb_fmin_f(" + a + ", " + b + ", rz)");
    }
    case Op::Max: {
      const std::string a = reg(ins.a), b = reg(ins.b);
      return use_ds64 ? ("fp64_fmax_nan_safe(" + a + ", " + b + ", rz)")
                      : ("tvb_fmax_f(" + a + ", " + b + ", rz)");
    }
    case Op::Lt:
    case Op::Le:
    case Op::Gt:
    case Op::Ge:
    case Op::Eq:
    case Op::Ne: {
      const std::string a = reg(ins.a), b = reg(ins.b);
      const char *fop = "<";
      const char *dop = "fp64_lt";
      if (ins.op == Op::Le) { fop = "<="; dop = "fp64_le"; }
      else if (ins.op == Op::Gt) { fop = ">"; dop = "fp64_gt"; }
      else if (ins.op == Op::Ge) { fop = ">="; dop = "fp64_ge"; }
      else if (ins.op == Op::Eq) { fop = "=="; dop = "fp64_eq"; }
      else if (ins.op == Op::Ne) { fop = "!="; dop = "fp64_ne"; }
      const std::string c = use_ds64 ? (std::string(dop) + "(" + a + ", " + b + ")")
                                     : ("(" + a + " " + fop + " " + b + ")");
      return sel(c, one_s, zero_s);
    }
    case Op::And: {
      const std::string a = reg(ins.a), b = reg(ins.b);
      const std::string c = use_ds64
          ? ("(fp64_ne(" + a + ", FP64_ZERO) && fp64_ne(" + b + ", FP64_ZERO))")
          : ("(" + a + " != " + zero_s + " && " + b + " != " + zero_s + ")");
      return sel(c, one_s, zero_s);
    }
    case Op::Or: {
      const std::string a = reg(ins.a), b = reg(ins.b);
      const std::string c = use_ds64
          ? ("(fp64_ne(" + a + ", FP64_ZERO) || fp64_ne(" + b + ", FP64_ZERO))")
          : ("(" + a + " != " + zero_s + " || " + b + " != " + zero_s + ")");
      return sel(c, one_s, zero_s);
    }
    case Op::Where: {
      const std::string cond = reg(ins.a), t = reg(ins.b), f = reg(ins.c);
      const std::string c = use_ds64 ? ("fp64_ne(" + cond + ", FP64_ZERO)")
                                     : ("(" + cond + " != " + zero_s + ")");
      return sel(c, t, f);
    }
    case Op::Clip: {
      const std::string x = reg(ins.a), lo = reg(ins.b), hi = reg(ins.c);
      if (use_ds64) {
        return "fp64_fmin_nan_safe(fp64_fmax_nan_safe(" + x + ", " + lo + ", rz), " + hi + ", rz)";
      }
      return "tvb_fmin_f(tvb_fmax_f(" + x + ", " + lo + ", rz), " + hi + ", rz)";
    }
  }
  return zero_s;
}

/// @brief Generate a complete WGSL or Metal MSL sweep compute kernel for @p prog.
/// @param prog Compiled expression program.
/// @param is_msl Emit Metal MSL (`true`) or WebGPU WGSL (`false`).
/// @param n_svar State variable count override (`<= 0` uses `prog.n_svar()`).
/// @param n_cvar Coupling variable count override (`< 0` uses `prog.n_cvar()`).
/// @param n_parm Parameter count override (`< 0` uses `prog.n_parm()`).
/// @param n_lc_channels Local-coupling channel count override (`< 0` uses `prog.n_lc()`).
/// @return Full compute shader source implementing dual `use_ds64` branches and non-finite flag tracking.
std::string emit_sweep_kernel_impl(const ExprProgram &prog, bool is_msl,
                                   int n_svar, int n_cvar, int n_parm,
                                   int n_lc_channels) {
  const int eff_n_svar = (n_svar > 0) ? n_svar : prog.n_svar();
  const int eff_n_cvar = (n_cvar >= 0) ? n_cvar : prog.n_cvar();
  const int eff_n_parm = (n_parm >= 0) ? n_parm : prog.n_parm();
  const int eff_n_lc = (n_lc_channels >= 0) ? n_lc_channels : prog.n_lc();

  std::ostringstream os;
  if (is_msl) {
    emit_msl_preamble(os);
    os << "\nkernel void main_(\n"
          "  metal::uint3 gid [[thread_position_in_grid]],\n"
          "  metal::uint3 nwg [[threadgroups_per_grid]],\n"
          "  device const uint* static_words [[buffer(0)]],\n"
          "  device uint* sim_words [[buffer(1)]],\n"
          "  device uint* mf_words [[buffer(2)]],\n"
          "  device uint* out_words [[buffer(3)]],\n"
          "  device metal::atomic_uint* flags_words [[buffer(4)]],\n"
          "  constant DirectoryUBO& ubo [[buffer(5)]],\n"
          "  constant PushConstants& pc [[buffer(6)]],\n"
          "  constant _mslBufferSizes& _buffer_sizes [[buffer(7)]]\n"
          ") {\n"
          "  (void)mf_words; (void)out_words; (void)_buffer_sizes;\n"
          "  const uint s = pc.idx0;\n"
          "  const uint stage = pc.idx1;\n"
          "  const uint B_batch = ubo.dims.x;\n"
          "  const uint B_stride = ubo.dims.y;\n"
          "  const uint rz = ubo.scratch_off.x;\n"
          "  const uint n_svar_rt = sn_desc(s, 0u, ubo, static_words);\n"
          "  const uint n_cvar_rt = sn_desc(s, 1u, ubo, static_words);\n"
          "  const uint n_parm_rt = sn_desc(s, 2u, ubo, static_words);\n"
          "  const uint n_nodes = sn_desc(s, 3u, ubo, static_words);\n"
          "  const uint n_modes = sn_desc(s, 4u, ubo, static_words);\n"
          "  const uint n_lc_rt = sn_desc(s, 14u, ubo, static_words);\n"
          "  const uint has_lc = sn_desc(s, 15u, ubo, static_words);\n"
          "  uint x_base = 0u;\n"
          "  uint dx_base = 0u;\n"
          "  dfun_stage_offsets(s, stage, x_base, dx_base, ubo, static_words);\n"
          "  const uint c_base = sn_desc(s, 52u, ubo, static_words);\n"
          "  const uint p_base = sn_desc(s, 55u, ubo, static_words);\n"
          "  const uint lc_base = sn_desc(s, 58u, ubo, static_words);\n"
          "  const uint nm_total = n_nodes * n_modes;\n"
          "  const uint total = nm_total * B_batch;\n"
          "  const uint step_g = nwg.x * 64u;\n"
          "  const bool use_ds64 = (ubo.flags.w & 1u) != 0u;\n";
  } else {
    emit_wgsl_preamble(os);
    os << "\n@compute @workgroup_size(64, 1, 1)\n"
          "fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {\n"
          "  let s: u32 = pc.idx0;\n"
          "  let stage: u32 = pc.idx1;\n"
          "  let B_batch: u32 = ubo.dims.x;\n"
          "  let B_stride: u32 = ubo.dims.y;\n"
          "  let rz: u32 = runtime_zero_u32();\n"
          "  let n_svar_rt: u32 = sn_desc(s, 0u);\n"
          "  let n_cvar_rt: u32 = sn_desc(s, 1u);\n"
          "  let n_parm_rt: u32 = sn_desc(s, 2u);\n"
          "  let n_nodes: u32 = sn_desc(s, 3u);\n"
          "  let n_modes: u32 = sn_desc(s, 4u);\n"
          "  let n_lc_rt: u32 = sn_desc(s, 14u);\n"
          "  let has_lc: u32 = sn_desc(s, 15u);\n"
          "  var x_base: u32 = 0u;\n"
          "  var dx_base: u32 = 0u;\n"
          "  dfun_stage_offsets(s, stage, &x_base, &dx_base);\n"
          "  let c_base: u32 = sn_desc(s, 52u);\n"
          "  let p_base: u32 = sn_desc(s, 55u);\n"
          "  let lc_base: u32 = sn_desc(s, 58u);\n"
          "  let nm_total: u32 = n_nodes * n_modes;\n"
          "  let total: u32 = nm_total * B_batch;\n"
          "  let step_g: u32 = nwg.x * 64u;\n"
          "  let use_ds64: bool = (ubo.flags.w & 1u) != 0u;\n";
  }

  auto emit_branch = [&](bool use_ds64) {
    const std::string ty = use_ds64 ? "fp64" : (is_msl ? "float" : "f32");
    const auto decl = [&](uint32_t dst, const std::string &rhs) {
      if (is_msl) {
        return "  const " + ty + " r" + std::to_string(dst) + " = " + rhs + ";\n";
      }
      return "  let r" + std::to_string(dst) + ": " + ty + " = " + rhs + ";\n";
    };

    const auto &instrs = prog.instrs();
    const int n_const = prog.n_const_instrs();
    const int total_instrs = static_cast<int>(instrs.size());

    for (int idx = 0; idx < n_const; ++idx) {
      const auto &ins = instrs[static_cast<size_t>(idx)];
      os << "  "
         << decl(ins.dst,
                 emit_expr_instr_rhs(ins, is_msl, use_ds64, prog.consts_f32(),
                                     prog.consts_f64(), eff_n_svar, eff_n_cvar,
                                     eff_n_parm, eff_n_lc));
    }

    if (is_msl) {
      os << "    for (uint tid = gid.x; tid < total; tid += step_g) {\n"
            "      const uint nm = tid / B_batch;\n"
            "      const uint row = tid - nm * B_batch;\n"
            "      const uint node = nm / n_modes;\n"
            "      const uint nb = nm * B_stride + row;\n"
            "      const uint stride_sv = nm_total * B_stride;\n"
            "      const uint pk = p_base + node * n_parm_rt * B_stride + row;\n";
    } else {
      os << "    for (var tid: u32 = gid.x; tid < total; tid += step_g) {\n"
            "      let nm: u32 = tid / B_batch;\n"
            "      let row: u32 = tid - nm * B_batch;\n"
            "      let node: u32 = nm / n_modes;\n"
            "      let nb: u32 = nm * B_stride + row;\n"
            "      let stride_sv: u32 = nm_total * B_stride;\n"
            "      let pk: u32 = p_base + node * n_parm_rt * B_stride + row;\n";
    }

    for (int idx = n_const; idx < total_instrs; ++idx) {
      const auto &ins = instrs[static_cast<size_t>(idx)];
      if (!is_msl &&
          (ins.op == ExprProgram::Op::Parm || ins.op == ExprProgram::Op::State ||
           ins.op == ExprProgram::Op::Cvar || ins.op == ExprProgram::Op::Lc)) {
        const std::string zero_s = use_ds64 ? "FP64_ZERO" : "0.0";
        std::string cond;
        std::string addr;
        bool in_bounds = false;
        if (ins.op == ExprProgram::Op::Parm &&
            static_cast<int>(ins.a) < eff_n_parm) {
          in_bounds = true;
          cond = "(" + std::to_string(ins.a) + "u < n_parm_rt && p_base != 0xFFFFFFFFu)";
          addr = "pk + " + std::to_string(ins.a) + "u * B_stride";
        } else if (ins.op == ExprProgram::Op::State &&
                   static_cast<int>(ins.a) < eff_n_svar) {
          in_bounds = true;
          cond = "(" + std::to_string(ins.a) + "u < n_svar_rt)";
          addr = "x_base + " + std::to_string(ins.a) + "u * stride_sv + nb";
        } else if (ins.op == ExprProgram::Op::Cvar &&
                   static_cast<int>(ins.a) < eff_n_cvar) {
          in_bounds = true;
          cond = "(c_base != 0xFFFFFFFFu && " + std::to_string(ins.a) + "u < n_cvar_rt)";
          addr = "c_base + " + std::to_string(ins.a) + "u * stride_sv + nb";
        } else if (ins.op == ExprProgram::Op::Lc &&
                   static_cast<int>(ins.a) < eff_n_lc) {
          in_bounds = true;
          cond = "(has_lc != 0u && lc_base != 0xFFFFFFFFu && " +
                 std::to_string(ins.a) + "u < n_lc_rt)";
          addr = "lc_base + " + std::to_string(ins.a) + "u * stride_sv + nb";
        }
        if (in_bounds) {
          const std::string ld = use_ds64
                                     ? ("fp64_from_float(sim_f32(" + addr + "))")
                                     : ("sim_f32(" + addr + ")");
          os << "      var r" << ins.dst << ": " << ty << " = " << zero_s << ";\n"
             << "      if (" << cond << ") { r" << ins.dst << " = " << ld << "; }\n";
          continue;
        }
      }
      os << "    "
         << decl(ins.dst,
                 emit_expr_instr_rhs(ins, is_msl, use_ds64, prog.consts_f32(),
                                     prog.consts_f64(), eff_n_svar, eff_n_cvar,
                                     eff_n_parm, eff_n_lc));
    }

    const int n_out = std::min(prog.n_svar(), eff_n_svar);
    for (int sv = 0; sv < n_out; ++sv) {
      const uint32_t reg_idx = prog.out_regs()[static_cast<size_t>(sv)];
      const std::string out_expr =
          use_ds64 ? ("fp64_to_float(r" + std::to_string(reg_idx) + ")")
                   : ("r" + std::to_string(reg_idx));
      if (is_msl) {
        os << "      if (" << sv << "u < n_svar_rt) {\n"
           << "        const float out_v_" << sv << " = " << out_expr << ";\n"
           << "        if (f32_isnan(out_v_" << sv << ") || f32_isinf(out_v_" << sv << ")) {\n"
           << "          flag_mark_nonfinite(row, ubo, flags_words);\n"
           << "        }\n"
           << "        sim_store_f32(dx_base + " << sv << "u * stride_sv + nb, out_v_" << sv << ", sim_words);\n"
           << "      }\n";
      } else {
        os << "      if (" << sv << "u < n_svar_rt) {\n"
           << "        let out_v_" << sv << ": f32 = " << out_expr << ";\n"
           << "        if (f32_isnan(out_v_" << sv << ") || f32_isinf(out_v_" << sv << ")) {\n"
           << "          flag_mark_nonfinite(row);\n"
           << "        }\n"
           << "        sim_store_f32(dx_base + " << sv << "u * stride_sv + nb, out_v_" << sv << ");\n"
           << "      }\n";
      }
    }
    os << "    }\n";
  };

  os << "  if (!use_ds64) {\n";
  emit_branch(false);
  os << "  } else {\n";
  emit_branch(true);
  os << "  }\n}\n";
  return os.str();
}

}  // namespace

/// @brief Out-of-line implementation dispatching WGSL sweep-kernel generation to `emit_sweep_kernel_impl()`.
std::string ExprProgram::emit_wgsl_sweep_kernel(int n_svar, int n_cvar,
                                                int n_parm,
                                                int n_lc_channels) const {
  return emit_sweep_kernel_impl(*this, /*is_msl=*/false, n_svar, n_cvar, n_parm,
                                n_lc_channels);
}

/// @brief Out-of-line implementation dispatching Metal 2.3 MSL sweep-kernel generation to `emit_sweep_kernel_impl()`.
std::string ExprProgram::emit_msl_sweep_kernel(int n_svar, int n_cvar,
                                               int n_parm,
                                               int n_lc_channels) const {
  return emit_sweep_kernel_impl(*this, /*is_msl=*/true, n_svar, n_cvar, n_parm,
                                n_lc_channels);
}

}  // namespace tvb::models
