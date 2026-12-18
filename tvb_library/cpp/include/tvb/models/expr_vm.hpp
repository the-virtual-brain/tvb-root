#pragma once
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

/// @file expr_vm.hpp
/// @brief Freestanding C++17 expression parser, SSA bytecode compiler, and
///        vectorized SIMD + forward-mode AD evaluator for runtime-registered
///        custom neural mass models. Zero Python / nanobind / LLVM / JIT deps.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../core/tvb_dual.hpp"
#include "../core/tvb_enums.hpp"

namespace tvb::models {

namespace detail {

template <typename S>
inline S expr_fmod(const S &a, const S &b) {
  if constexpr (tvb::ad::DualTraits<S>::is_dual) {
    using T = typename S::value_type;
    const double pa = static_cast<double>(tvb::ad::tvb_primal(a));
    const double pb = static_cast<double>(tvb::ad::tvb_primal(b));
    S r;
    r.val = expr_fmod(a.val, b.val);
    if (pb != 0.0 && std::isfinite(pa) && std::isfinite(pb)) {
      const T q = static_cast<T>(std::trunc(pa / pb));
      for (int k = 0; k < S::width; ++k) {
        r.dot[k] = a.dot[k] - q * b.dot[k];
      }
    } else if (std::isinf(pb) && std::isfinite(pa)) {
      for (int k = 0; k < S::width; ++k) {
        r.dot[k] = a.dot[k];
      }
    }
    return r;
  } else {
    return std::fmod(a, b);
  }
}

template <typename S>
inline S expr_copysign(const S &a, const S &b) {
  if constexpr (tvb::ad::DualTraits<S>::is_dual) {
    const double pa = static_cast<double>(tvb::ad::tvb_primal(a));
    const double pb = static_cast<double>(tvb::ad::tvb_primal(b));
    S r;
    r.val = expr_copysign(a.val, b.val);
    const bool same_sign = (std::signbit(pa) == std::signbit(pb));
    for (int k = 0; k < S::width; ++k) {
      r.dot[k] = same_sign ? a.dot[k] : -a.dot[k];
    }
    return r;
  } else {
    return std::copysign(a, b);
  }
}

}  // namespace detail

/// @addtogroup tvb_models
/// @{

/// @brief Local-coupling source term descriptor for runtime `ExprVm` models.
struct CustomExprLocalSource {
  /// Quantity sampled from the node state/derivative (`StateVar`, `StateDiff`, etc.).
  tvb::ir::LocalSourceKind kind = tvb::ir::LocalSourceKind::StateVar;
  /// Primary state variable index.
  int svar_a = 0;
  /// Optional secondary state variable index (`-1` if unused).
  int svar_b = -1;
};

/// @brief Declarative specification for compiling a runtime `ExprProgram` neural mass model.
struct CustomExprModelSpec {
  /// Unique model name used for registration and diagnostics.
  std::string name;
  /// Ordered state variable names (`n_svar = svar_names.size()`).
  std::vector<std::string> svar_names;
  /// Ordered node parameter names (`n_parm = parm_names.size()`).
  std::vector<std::string> parm_names;
  /// Optional coupling variable names.
  std::vector<std::string> cvar_names;
  /// Indices into state variables exposed as coupling outputs (`cvar`).
  std::vector<int> cvar_indices;
  /// State variable indices observed by monitors (`stvar`); defaults to `cvar_indices`.
  std::vector<int> stvar_indices;
  /// Explicit coupling variable count (`-1` infers from `cvar_names`/`cvar_indices`).
  int n_cvar = -1;
  /// Optional local-coupling channel names.
  std::vector<std::string> lc_names;
  /// Explicit local-coupling channel count (`-1` infers from `lc_names`/`local_coupling_sources`).
  int n_lc_channels = -1;
  /// Named compile-time scalar constants available inside expressions.
  std::map<std::string, double> constants;
  /// Ordered `(name, expr)` intermediate bindings evaluated before `dfun_exprs`.
  std::vector<std::pair<std::string, std::string>> intermediates;
  /// Differential equation expressions (`dx[i]/dt`), one per entry of `svar_names`.
  std::vector<std::string> dfun_exprs;
  /// Default parameter values (length `parm_names.size()` or empty for zeros).
  std::vector<float> default_params;
  /// Default lower phase-space sampling range per state variable.
  std::vector<float> sv_range_lo;
  /// Default upper phase-space sampling range per state variable.
  std::vector<float> sv_range_hi;
  /// Hard lower clamp bound per state variable (`NaN` if unbounded).
  std::vector<float> sv_bound_lo;
  /// Hard upper clamp bound per state variable (`NaN` if unbounded).
  std::vector<float> sv_bound_hi;
  /// Mask (`1`/`0`) indicating dynamic state variables vs. auxiliary variables.
  std::vector<uint8_t> state_variable_mask;
  /// Mask (`1`/`0`) marking discrete/non-differentiable parameters.
  std::vector<uint8_t> discrete_param_mask;
  /// Local-coupling source term descriptors mapped to `lc` channels.
  std::vector<CustomExprLocalSource> local_coupling_sources;
  /// Whether `AccumMode::Auto` selects Neumaier/TwoSum compensated float32 updates.
  bool default_compensated_f32 = false;
  /// Default number of modes per node (`>= 1`).
  int n_modes = 1;
};

/// @brief Compiled SSA expression bytecode and GPU WGSL/MSL emitter for custom models.
class ExprProgram {
 public:
  /// @brief Bytecode opcodes for the `ExprProgram` SSA virtual machine.
  enum class Op : uint8_t {
    /// Load float64/float32 constant from constant pool index `a`.
    Const = 0,
    /// Load state variable `a` (`x[a]`).
    State,
    /// Load coupling variable `a` (`c[a]`).
    Cvar,
    /// Load node parameter `a` (`p[a]`).
    Parm,
    /// Load local-coupling channel `a` (`lc[a]`).
    Lc,
    // Unary
    /// Arithmetic negation `-a`.
    Neg,
    /// Logical negation (`1` if `a == 0`, else `0`).
    Not,
    /// Square `a * a`.
    Sqr,
    /// Natural exponential `exp(a)`.
    Exp,
    /// Natural logarithm `log(a)`.
    Log,
    /// Base-10 logarithm `log10(a)`.
    Log10,
    /// `log(1 + a)`.
    Log1p,
    /// `exp(a) - 1`.
    Expm1,
    /// Square root `sqrt(a)`.
    Sqrt,
    /// Cube root `cbrt(a)`.
    Cbrt,
    /// Sine `sin(a)`.
    Sin,
    /// Cosine `cos(a)`.
    Cos,
    /// Tangent `tan(a)`.
    Tan,
    /// Hyperbolic tangent `tanh(a)`.
    Tanh,
    /// Hyperbolic sine `sinh(a)`.
    Sinh,
    /// Hyperbolic cosine `cosh(a)`.
    Cosh,
    /// Inverse tangent `atan(a)`.
    Atan,
    /// Inverse sine `asin(a)`.
    Asin,
    /// Inverse cosine `acos(a)`.
    Acos,
    /// Absolute value `|a|`.
    Abs,
    /// Floor `floor(a)`.
    Floor,
    /// Ceiling `ceil(a)`.
    Ceil,
    /// Signum (`-1`, `0`, `+1`, preserving `NaN`).
    Sign,
    /// Error function `erf(a)`.
    Erf,
    /// Complementary error function `erfc(a)`.
    Erfc,
    /// `NaN` predicate (`1` if `isnan(a)`, else `0`).
    Isnan,
    /// Infinity predicate (`1` if `isinf(a)`, else `0`).
    Isinf,
    /// Finiteness predicate (`1` if `isfinite(a)`, else `0`).
    Isfinite,
    // Binary
    /// Addition `a + b`.
    Add,
    /// Subtraction `a - b`.
    Sub,
    /// Multiplication `a * b`.
    Mul,
    /// Division `a / b`.
    Div,
    /// Power `pow(a, b)`.
    Pow,
    /// Floating-point remainder `fmod(a, b)`.
    Fmod,
    /// Two-argument arc tangent `atan2(a, b)`.
    Atan2,
    /// Copy sign `copysign(a, b)`.
    Copysign,
    /// Euclidean norm `hypot(a, b)`.
    Hypot,
    /// Element-wise minimum `min(a, b)` propagating `NaN`.
    Min,
    /// Element-wise maximum `max(a, b)` propagating `NaN`.
    Max,
    /// Less-than `a < b`.
    Lt,
    /// Less-than-or-equal `a <= b`.
    Le,
    /// Greater-than `a > b`.
    Gt,
    /// Greater-than-or-equal `a >= b`.
    Ge,
    /// Equality `a == b`.
    Eq,
    /// Inequality `a != b`.
    Ne,
    /// Logical AND `(a != 0) && (b != 0)`.
    And,
    /// Logical OR `(a != 0) || (b != 0)`.
    Or,
    // Ternary
    /// Conditional select `(a != 0) ? b : c`.
    Where,
    /// Clamp `min(max(a, b), c)` propagating `NaN`.
    Clip,
  };

  /// @brief Single three-address SSA instruction in `ExprProgram`.
  struct Instr {
    /// Opcode identifying the operation.
    Op op = Op::Const;
    /// Destination SSA virtual register index.
    uint32_t dst = 0;
    /// First operand (register index, constant pool slot, or variable index).
    uint32_t a = 0;
    /// Second operand register index (binary/ternary ops).
    uint32_t b = 0;
    /// Third operand register index (ternary ops).
    uint32_t c = 0;
  };

  /// @brief Compile a declarative @ref CustomExprModelSpec into an immutable SSA `ExprProgram`.
  /// @param spec Model expression specification.
  /// @return Shared pointer to the compiled immutable `ExprProgram`.
  /// @throws std::invalid_argument If expressions, identifiers, or dimensions are invalid.
  static std::shared_ptr<const ExprProgram> compile(
      const CustomExprModelSpec &spec);

  /// @brief Return number of state variables.
  int n_svar() const noexcept { return n_svar_; }
  /// @brief Return number of coupling variables.
  int n_cvar() const noexcept { return n_cvar_; }
  /// @brief Return number of node parameters.
  int n_parm() const noexcept { return n_parm_; }
  /// @brief Return number of local-coupling channels.
  int n_lc() const noexcept { return n_lc_; }
  /// @brief Return total SSA virtual registers required.
  int n_regs() const noexcept { return n_regs_; }
  /// @brief Return count of constant-load instructions.
  int n_const_instrs() const noexcept { return n_const_instrs_; }
  /// @brief Return count of parameter-load instructions.
  int n_parm_instrs() const noexcept { return n_parm_instrs_; }
  /// @brief Return compiled SSA instruction sequence.
  const std::vector<Instr> &instrs() const noexcept { return instrs_; }
  /// @brief Return output register indices (one per state variable).
  const std::vector<uint32_t> &out_regs() const noexcept { return out_regs_; }
  /// @brief Return float64 constant pool.
  const std::vector<double> &consts_f64() const noexcept { return consts_f64_; }
  /// @brief Return float32 constant pool.
  const std::vector<float> &consts_f32() const noexcept { return consts_f32_; }
  /// @brief Return canonical definition fingerprint string.
  const std::string &fingerprint() const noexcept { return fingerprint_; }
  /// Deterministic 64-bit structural hash over ops, constants, bindings, and output slots.
  uint64_t structural_hash() const noexcept { return structural_hash_; }

  /// @brief Emit a standalone WGSL compute `dfun` kernel matching the 7-binding sweep arena ABI.
  /// @param n_svar State variable count.
  /// @param n_cvar Coupling variable count.
  /// @param n_parm Parameter count per node.
  /// @param n_lc_channels Local-coupling channel count.
  /// @return Generated WGSL compute shader source.
  std::string emit_wgsl_sweep_kernel(int n_svar, int n_cvar, int n_parm,
                                     int n_lc_channels = 0) const;

  /// @brief Emit a standalone Metal 2.3 MSL compute `dfun` kernel matching the 8-buffer sweep arena ABI.
  /// @param n_svar State variable count.
  /// @param n_cvar Coupling variable count.
  /// @param n_parm Parameter count per node.
  /// @param n_lc_channels Local-coupling channel count.
  /// @return Generated Metal Shading Language kernel source.
  std::string emit_msl_sweep_kernel(int n_svar, int n_cvar, int n_parm,
                                    int n_lc_channels = 0) const;

  /// @brief Vectorized SIMD evaluator over `(svar, node, mode, lane)` buffers.
  ///
  /// When `W == 0`, dispatches using runtime lane width @p Wn (with fast paths
  /// for `1`, `4`, `8`, and `16`).
  /// @tparam W Compile-time SIMD lane width (`0` for runtime dispatch via @p Wn).
  /// @param dx Output derivative buffer `(n_svar, n_node, n_modes, Wn)`.
  /// @param x Input state buffer `(n_svar, n_node, n_modes, Wn)`.
  /// @param n_node Number of nodes.
  /// @param n_modes Number of modes per node.
  /// @param c Coupling input buffer `(n_cvar, n_node, n_modes, Wn)` or `nullptr`.
  /// @param p Parameter buffer `(n_node, n_parm, Wn)` or `nullptr`.
  /// @param n_parm Parameter count per node.
  /// @param lc Local-coupling input `(n_lc, n_node, n_modes, Wn)` or `nullptr`.
  /// @param n_lc Number of local-coupling channels.
  /// @param Wn Runtime lane width when `W == 0` (must be `> 0`).
  /// @param n_cvar Runtime coupling count override (`-1` uses compiled `n_cvar()`).
  /// @throws std::invalid_argument If `W == 0` and `Wn <= 0`.
  template <int W>
  void eval_simd(float *dx, const float *x, int n_node, int n_modes,
                 const float *c, const float *p, int n_parm, const float *lc,
                 int n_lc, int Wn = W, int n_cvar = -1) const {
    if constexpr (W == 0) {
      if (Wn <= 0) {
        throw std::invalid_argument(
            "ExprProgram::eval_simd: runtime lane width Wn must be > 0");
      }
    }
    if (n_node <= 0 || n_modes <= 0) return;
    const int eff_cvar = (n_cvar >= 0) ? n_cvar : n_cvar_;
    if constexpr (W == 1) {
      eval_nodes_simd_w1(dx, x, n_node, n_modes, c, p, n_parm, lc, n_lc,
                         eff_cvar);
    } else if constexpr (W > 0) {
      eval_simd_impl<W>(dx, x, n_node, n_modes, c, p, n_parm, lc, n_lc, W,
                        eff_cvar);
    } else {
      switch (Wn) {
        case 1:
          eval_nodes_simd_w1(dx, x, n_node, n_modes, c, p, n_parm, lc, n_lc,
                             eff_cvar);
          break;
        case 4:
          eval_simd_impl<4>(dx, x, n_node, n_modes, c, p, n_parm, lc, n_lc, 4,
                            eff_cvar);
          break;
        case 8:
          eval_simd_impl<8>(dx, x, n_node, n_modes, c, p, n_parm, lc, n_lc, 8,
                            eff_cvar);
          break;
        case 16:
          eval_simd_impl<16>(dx, x, n_node, n_modes, c, p, n_parm, lc, n_lc,
                             16, eff_cvar);
          break;
        default:
          eval_simd_impl<0>(dx, x, n_node, n_modes, c, p, n_parm, lc, n_lc,
                            Wn, eff_cvar);
          break;
      }
    }
  }

  /// @brief Scalar / forward-mode `Dual<T, K>` evaluator at `(node, mode)`.
  ///
  /// User-declared parameters/states named `"pi"` or `"e"` shadow the built-in
  /// mathematical constants in expression bindings.
  /// `x`/`c`/`lc` layout: `((var * n_node + node) * n_modes + mode)`;
  /// `p` layout: `(node * n_parm + parm)`.
  /// @param dx Destination derivative buffer `(n_svar, n_node, n_modes)`.
  /// @param x State buffer `(n_svar, n_node, n_modes)`.
  /// @param node Node index in `[0, n_node)`.
  /// @param mode Mode index in `[0, n_modes)`.
  /// @param n_node Total nodes in subnet.
  /// @param n_modes Modes per node.
  /// @param c Coupling input buffer `(n_cvar, n_node, n_modes)` or `nullptr`.
  /// @param p Parameter buffer `(n_node, n_parm)` or `nullptr`.
  /// @param n_parm Parameter count per node.
  /// @param lc Local coupling input `(n_lc, n_node, n_modes)` or `nullptr`.
  /// @param n_cvar Runtime coupling count override (`-1` uses compiled `n_cvar()`).
  /// @param n_lc Runtime local-coupling count override (`-1` uses compiled `n_lc()`).
  template <typename Scalar>
  void eval_scalar(Scalar *dx, const Scalar *x, int node, int mode,
                   int n_node, int n_modes, const Scalar *c, const Scalar *p,
                   int n_parm, const Scalar *lc, int n_cvar = -1,
                   int n_lc = -1) const {
    const int eff_cvar = (n_cvar >= 0) ? n_cvar : n_cvar_;
    const int eff_lc = (n_lc >= 0) ? n_lc : n_lc_;
    using tvb::ad::tvb_ad_acos;
    using tvb::ad::tvb_ad_asin;
    using tvb::ad::tvb_ad_atan;
    using tvb::ad::tvb_ad_atan2;
    using tvb::ad::tvb_ad_cbrt;
    using tvb::ad::tvb_ad_ceil;
    using tvb::ad::tvb_ad_cos;
    using tvb::ad::tvb_ad_cosh;
    using tvb::ad::tvb_ad_erf;
    using tvb::ad::tvb_ad_erfc;
    using tvb::ad::tvb_ad_exp;
    using tvb::ad::tvb_ad_expm1;
    using tvb::ad::tvb_ad_fabs;
    using tvb::ad::tvb_ad_floor;
    using tvb::ad::tvb_ad_fmax;
    using tvb::ad::tvb_ad_fmin;
    using tvb::ad::tvb_ad_hypot;
    using tvb::ad::tvb_ad_log;
    using tvb::ad::tvb_ad_log10;
    using tvb::ad::tvb_ad_log1p;
    using tvb::ad::tvb_ad_pow;
    using tvb::ad::tvb_ad_sign;
    using tvb::ad::tvb_ad_sin;
    using tvb::ad::tvb_ad_sinh;
    using tvb::ad::tvb_ad_sqrt;
    using tvb::ad::tvb_ad_tan;
    using tvb::ad::tvb_ad_tanh;
    using tvb::ad::tvb_primal;

    constexpr size_t kStackScalars = 64u;
    Scalar stack_buf[kStackScalars];
    std::vector<Scalar> heap_buf;
    const size_t nreg = static_cast<size_t>(std::max(1, n_regs_));
    Scalar *reg = stack_buf;
    if (nreg > kStackScalars) {
      heap_buf.resize(nreg);
      reg = heap_buf.data();
    }

    const size_t nm = static_cast<size_t>(n_modes);
    const size_t nn_nm = static_cast<size_t>(n_node) * nm;
    const size_t nb = static_cast<size_t>(node) * nm + static_cast<size_t>(mode);
    const Scalar *p_node =
        (p != nullptr) ? (p + static_cast<size_t>(node) * static_cast<size_t>(n_parm))
                       : nullptr;

    for (const Instr &ins : instrs_) {
      Scalar &dst = reg[ins.dst];
      switch (ins.op) {
        case Op::Const:
          dst = static_cast<Scalar>(consts_f64_[ins.a]);
          break;
        case Op::State:
          dst = x[static_cast<size_t>(ins.a) * nn_nm + nb];
          break;
        case Op::Cvar:
          dst = (c != nullptr && static_cast<int>(ins.a) < eff_cvar)
                    ? c[static_cast<size_t>(ins.a) * nn_nm + nb]
                    : Scalar(0);
          break;
        case Op::Parm:
          dst = (p_node != nullptr && static_cast<int>(ins.a) < n_parm)
                    ? p_node[ins.a]
                    : Scalar(0);
          break;
        case Op::Lc:
          dst = (lc != nullptr && static_cast<int>(ins.a) < eff_lc)
                    ? lc[static_cast<size_t>(ins.a) * nn_nm + nb]
                    : Scalar(0);
          break;
        case Op::Neg:
          dst = -reg[ins.a];
          break;
        case Op::Not:
          dst = (static_cast<double>(tvb_primal(reg[ins.a])) == 0.0)
                    ? Scalar(1)
                    : Scalar(0);
          break;
        case Op::Sqr: {
          const Scalar v = reg[ins.a];
          dst = v * v;
          break;
        }
        case Op::Exp:
          dst = tvb_ad_exp(reg[ins.a]);
          break;
        case Op::Log:
          dst = tvb_ad_log(reg[ins.a]);
          break;
        case Op::Log10:
          dst = tvb_ad_log10(reg[ins.a]);
          break;
        case Op::Log1p:
          dst = tvb_ad_log1p(reg[ins.a]);
          break;
        case Op::Expm1:
          dst = tvb_ad_expm1(reg[ins.a]);
          break;
        case Op::Sqrt:
          dst = tvb_ad_sqrt(reg[ins.a]);
          break;
        case Op::Cbrt:
          dst = tvb_ad_cbrt(reg[ins.a]);
          break;
        case Op::Sin:
          dst = tvb_ad_sin(reg[ins.a]);
          break;
        case Op::Cos:
          dst = tvb_ad_cos(reg[ins.a]);
          break;
        case Op::Tan:
          dst = tvb_ad_tan(reg[ins.a]);
          break;
        case Op::Tanh:
          dst = tvb_ad_tanh(reg[ins.a]);
          break;
        case Op::Sinh:
          dst = tvb_ad_sinh(reg[ins.a]);
          break;
        case Op::Cosh:
          dst = tvb_ad_cosh(reg[ins.a]);
          break;
        case Op::Atan:
          dst = tvb_ad_atan(reg[ins.a]);
          break;
        case Op::Asin:
          dst = tvb_ad_asin(reg[ins.a]);
          break;
        case Op::Acos:
          dst = tvb_ad_acos(reg[ins.a]);
          break;
        case Op::Abs:
          dst = tvb_ad_fabs(reg[ins.a]);
          break;
        case Op::Floor:
          dst = tvb_ad_floor(reg[ins.a]);
          break;
        case Op::Ceil:
          dst = tvb_ad_ceil(reg[ins.a]);
          break;
        case Op::Sign:
          dst = tvb_ad_sign(reg[ins.a]);
          break;
        case Op::Erf:
          dst = tvb_ad_erf(reg[ins.a]);
          break;
        case Op::Erfc:
          dst = tvb_ad_erfc(reg[ins.a]);
          break;
        case Op::Isnan:
          dst = std::isnan(static_cast<double>(tvb_primal(reg[ins.a])))
                    ? Scalar(1)
                    : Scalar(0);
          break;
        case Op::Isinf:
          dst = std::isinf(static_cast<double>(tvb_primal(reg[ins.a])))
                    ? Scalar(1)
                    : Scalar(0);
          break;
        case Op::Isfinite:
          dst = std::isfinite(static_cast<double>(tvb_primal(reg[ins.a])))
                    ? Scalar(1)
                    : Scalar(0);
          break;
        case Op::Add:
          dst = reg[ins.a] + reg[ins.b];
          break;
        case Op::Sub:
          dst = reg[ins.a] - reg[ins.b];
          break;
        case Op::Mul:
          dst = reg[ins.a] * reg[ins.b];
          break;
        case Op::Div:
          dst = reg[ins.a] / reg[ins.b];
          break;
        case Op::Pow:
          dst = tvb_ad_pow(reg[ins.a], reg[ins.b]);
          break;
        case Op::Fmod:
          dst = detail::expr_fmod(reg[ins.a], reg[ins.b]);
          break;
        case Op::Atan2:
          dst = tvb_ad_atan2(reg[ins.a], reg[ins.b]);
          break;
        case Op::Copysign:
          dst = detail::expr_copysign(reg[ins.a], reg[ins.b]);
          break;
        case Op::Hypot:
          dst = tvb_ad_hypot(reg[ins.a], reg[ins.b]);
          break;
        case Op::Min:
          dst = tvb_ad_fmin(reg[ins.a], reg[ins.b]);
          break;
        case Op::Max:
          dst = tvb_ad_fmax(reg[ins.a], reg[ins.b]);
          break;
        case Op::Lt:
          dst = (reg[ins.a] < reg[ins.b]) ? Scalar(1) : Scalar(0);
          break;
        case Op::Le:
          dst = (reg[ins.a] <= reg[ins.b]) ? Scalar(1) : Scalar(0);
          break;
        case Op::Gt:
          dst = (reg[ins.a] > reg[ins.b]) ? Scalar(1) : Scalar(0);
          break;
        case Op::Ge:
          dst = (reg[ins.a] >= reg[ins.b]) ? Scalar(1) : Scalar(0);
          break;
        case Op::Eq:
          dst = (reg[ins.a] == reg[ins.b]) ? Scalar(1) : Scalar(0);
          break;
        case Op::Ne:
          dst = (reg[ins.a] != reg[ins.b]) ? Scalar(1) : Scalar(0);
          break;
        case Op::And:
          dst = (static_cast<double>(tvb_primal(reg[ins.a])) != 0.0 &&
                 static_cast<double>(tvb_primal(reg[ins.b])) != 0.0)
                    ? Scalar(1)
                    : Scalar(0);
          break;
        case Op::Or:
          dst = (static_cast<double>(tvb_primal(reg[ins.a])) != 0.0 ||
                 static_cast<double>(tvb_primal(reg[ins.b])) != 0.0)
                    ? Scalar(1)
                    : Scalar(0);
          break;
        case Op::Where:
          dst = (static_cast<double>(tvb_primal(reg[ins.a])) != 0.0)
                    ? reg[ins.b]
                    : reg[ins.c];
          break;
        case Op::Clip:
          dst = tvb_ad_fmin(tvb_ad_fmax(reg[ins.a], reg[ins.b]), reg[ins.c]);
          break;
      }
    }

    for (int sv = 0; sv < n_svar_; ++sv) {
      dx[static_cast<size_t>(sv) * nn_nm + nb] =
          reg[out_regs_[static_cast<size_t>(sv)]];
    }
  }

  /// @brief Forward-mode AD evaluator alias delegating to @ref eval_scalar.
  template <typename DualT>
  void eval_ad(DualT *dx, const DualT *x, int node, int mode, int n_node,
               int n_modes, const DualT *c, const DualT *p, int n_parm,
               const DualT *lc, int n_cvar = -1, int n_lc = -1) const {
    eval_scalar<DualT>(dx, x, node, mode, n_node, n_modes, c, p, n_parm, lc,
                       n_cvar, n_lc);
  }

 private:
  template <int TileW>
  void eval_reg_tile(float *__restrict reg, int start_idx, int end_idx,
                     int lw) const {
    const int active_w = (TileW > 0) ? TileW : lw;
    const size_t lw_s = static_cast<size_t>(lw);
    for (int idx = start_idx; idx < end_idx; ++idx) {
      const Instr &ins = instrs_[static_cast<size_t>(idx)];
      float *__restrict dst = reg + static_cast<size_t>(ins.dst) * lw_s;
      switch (ins.op) {
        case Op::Neg: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = -a[l];
          break;
        }
        case Op::Not: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            dst[l] = (a[l] == 0.0f) ? 1.0f : 0.0f;
          }
          break;
        }
        case Op::Sqr: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            const float v = a[l];
            dst[l] = v * v;
          }
          break;
        }
        case Op::Exp: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = std::exp(a[l]);
          break;
        }
        case Op::Log: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = std::log(a[l]);
          break;
        }
        case Op::Log10: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = std::log10(a[l]);
          break;
        }
        case Op::Log1p: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          for (int l = 0; l < active_w; ++l) dst[l] = std::log1p(a[l]);
          break;
        }
        case Op::Expm1: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          for (int l = 0; l < active_w; ++l) dst[l] = std::expm1(a[l]);
          break;
        }
        case Op::Sqrt: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = std::sqrt(a[l]);
          break;
        }
        case Op::Cbrt: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          for (int l = 0; l < active_w; ++l) dst[l] = std::cbrt(a[l]);
          break;
        }
        case Op::Sin: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = std::sin(a[l]);
          break;
        }
        case Op::Cos: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = std::cos(a[l]);
          break;
        }
        case Op::Tan: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = std::tan(a[l]);
          break;
        }
        case Op::Tanh: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          for (int l = 0; l < active_w; ++l) dst[l] = std::tanh(a[l]);
          break;
        }
        case Op::Sinh: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          for (int l = 0; l < active_w; ++l) dst[l] = std::sinh(a[l]);
          break;
        }
        case Op::Cosh: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          for (int l = 0; l < active_w; ++l) dst[l] = std::cosh(a[l]);
          break;
        }
        case Op::Atan: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          for (int l = 0; l < active_w; ++l) dst[l] = std::atan(a[l]);
          break;
        }
        case Op::Asin: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          for (int l = 0; l < active_w; ++l) dst[l] = std::asin(a[l]);
          break;
        }
        case Op::Acos: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          for (int l = 0; l < active_w; ++l) dst[l] = std::acos(a[l]);
          break;
        }
        case Op::Abs: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = std::fabs(a[l]);
          break;
        }
        case Op::Floor: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = std::floor(a[l]);
          break;
        }
        case Op::Ceil: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = std::ceil(a[l]);
          break;
        }
        case Op::Sign: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            const float v = a[l];
            dst[l] = std::isnan(v)
                         ? v
                         : ((v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f));
          }
          break;
        }
        case Op::Erf: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          for (int l = 0; l < active_w; ++l) dst[l] = std::erf(a[l]);
          break;
        }
        case Op::Erfc: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          for (int l = 0; l < active_w; ++l) dst[l] = std::erfc(a[l]);
          break;
        }
        case Op::Isnan: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            dst[l] = std::isnan(a[l]) ? 1.0f : 0.0f;
          }
          break;
        }
        case Op::Isinf: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            dst[l] = std::isinf(a[l]) ? 1.0f : 0.0f;
          }
          break;
        }
        case Op::Isfinite: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            dst[l] = std::isfinite(a[l]) ? 1.0f : 0.0f;
          }
          break;
        }
        case Op::Add: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = a[l] + b[l];
          break;
        }
        case Op::Sub: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = a[l] - b[l];
          break;
        }
        case Op::Mul: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = a[l] * b[l];
          break;
        }
        case Op::Div: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = a[l] / b[l];
          break;
        }
        case Op::Pow: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = std::pow(a[l], b[l]);
          break;
        }
        case Op::Fmod: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) dst[l] = std::fmod(a[l], b[l]);
          break;
        }
        case Op::Atan2: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          for (int l = 0; l < active_w; ++l) dst[l] = std::atan2(a[l], b[l]);
          break;
        }
        case Op::Copysign: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            dst[l] = std::copysign(a[l], b[l]);
          }
          break;
        }
        case Op::Hypot: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          for (int l = 0; l < active_w; ++l) dst[l] = std::hypot(a[l], b[l]);
          break;
        }
        case Op::Min: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            dst[l] = (std::isnan(a[l]) || std::isnan(b[l]))
                         ? std::numeric_limits<float>::quiet_NaN()
                         : ((a[l] < b[l]) ? a[l] : b[l]);
          }
          break;
        }
        case Op::Max: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            dst[l] = (std::isnan(a[l]) || std::isnan(b[l]))
                         ? std::numeric_limits<float>::quiet_NaN()
                         : ((a[l] > b[l]) ? a[l] : b[l]);
          }
          break;
        }
        case Op::Lt: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            dst[l] = (a[l] < b[l]) ? 1.0f : 0.0f;
          }
          break;
        }
        case Op::Le: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            dst[l] = (a[l] <= b[l]) ? 1.0f : 0.0f;
          }
          break;
        }
        case Op::Gt: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            dst[l] = (a[l] > b[l]) ? 1.0f : 0.0f;
          }
          break;
        }
        case Op::Ge: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            dst[l] = (a[l] >= b[l]) ? 1.0f : 0.0f;
          }
          break;
        }
        case Op::Eq: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            dst[l] = (a[l] == b[l]) ? 1.0f : 0.0f;
          }
          break;
        }
        case Op::Ne: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            dst[l] = (a[l] != b[l]) ? 1.0f : 0.0f;
          }
          break;
        }
        case Op::And: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            dst[l] = (a[l] != 0.0f && b[l] != 0.0f) ? 1.0f : 0.0f;
          }
          break;
        }
        case Op::Or: {
          const float *__restrict a = reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.b) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            dst[l] = (a[l] != 0.0f || b[l] != 0.0f) ? 1.0f : 0.0f;
          }
          break;
        }
        case Op::Where: {
          const float *__restrict cond =
              reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict a = reg + static_cast<size_t>(ins.b) * lw_s;
          const float *__restrict b = reg + static_cast<size_t>(ins.c) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            dst[l] = (cond[l] != 0.0f) ? a[l] : b[l];
          }
          break;
        }
        case Op::Clip: {
          const float *__restrict x_r =
              reg + static_cast<size_t>(ins.a) * lw_s;
          const float *__restrict lo_r =
              reg + static_cast<size_t>(ins.b) * lw_s;
          const float *__restrict hi_r =
              reg + static_cast<size_t>(ins.c) * lw_s;
          #pragma omp simd
          for (int l = 0; l < active_w; ++l) {
            if (std::isnan(x_r[l]) || std::isnan(lo_r[l]) ||
                std::isnan(hi_r[l])) {
              dst[l] = std::numeric_limits<float>::quiet_NaN();
            } else {
              const float clipped_lo = (x_r[l] > lo_r[l]) ? x_r[l] : lo_r[l];
              dst[l] = (clipped_lo < hi_r[l]) ? clipped_lo : hi_r[l];
            }
          }
          break;
        }
        default:
          break;
      }
    }
  }

  template <int TileW>
  void eval_w1_tile(float *__restrict reg, float *dx,
                    const float *x, size_t nm0, size_t nm_total,
                    int n_modes, const float *__restrict c,
                    const float *__restrict p, int n_parm,
                    const float *__restrict lc, int n_lc, int n_cvar,
                    size_t &node_cur, int &mode_cur) const {
    constexpr int kRegStride = 16;
    constexpr size_t kRegStrideS = 16u;
    const int parm_end = n_const_instrs_ + n_parm_instrs_;
    const int total_instrs = static_cast<int>(instrs_.size());

    size_t tile_p_base[TileW]{};
    if (p != nullptr && n_parm_instrs_ > 0) {
      const size_t n_parm_s = static_cast<size_t>(n_parm);
      if (n_modes == 1) {
        for (int l = 0; l < TileW; ++l) {
          tile_p_base[l] = (nm0 + static_cast<size_t>(l)) * n_parm_s;
        }
      } else {
        for (int l = 0; l < TileW; ++l) {
          tile_p_base[l] = node_cur * n_parm_s;
          if (++mode_cur == n_modes) {
            mode_cur = 0;
            ++node_cur;
          }
        }
      }
    }

    // Load parameter registers for this node-mode tile.
    for (int idx = n_const_instrs_; idx < parm_end; ++idx) {
      const Instr &ins = instrs_[static_cast<size_t>(idx)];
      const int pk = static_cast<int>(ins.a);
      float *__restrict dst = reg + static_cast<size_t>(ins.dst) * kRegStrideS;
      if (p != nullptr && pk < n_parm) {
        const size_t pk_s = static_cast<size_t>(pk);
        for (int l = 0; l < TileW; ++l) {
          dst[l] = p[tile_p_base[l] + pk_s];
        }
      } else {
        #pragma omp simd
        for (int l = 0; l < TileW; ++l) dst[l] = 0.0f;
      }
    }

    // Evaluate State/Cvar/Lc loads and contiguous runs of arithmetic/math ops.
    for (int idx = parm_end; idx < total_instrs;) {
      const Instr &ins = instrs_[static_cast<size_t>(idx)];
      if (ins.op == Op::State || ins.op == Op::Cvar || ins.op == Op::Lc) {
        float *__restrict dst =
            reg + static_cast<size_t>(ins.dst) * kRegStrideS;
        if (ins.op == Op::State) {
          const float *__restrict src =
              x + static_cast<size_t>(ins.a) * nm_total + nm0;
          #pragma omp simd
          for (int l = 0; l < TileW; ++l) dst[l] = src[l];
        } else if (ins.op == Op::Cvar) {
          if (c != nullptr && static_cast<int>(ins.a) < n_cvar) {
            const float *__restrict src =
                c + static_cast<size_t>(ins.a) * nm_total + nm0;
            #pragma omp simd
            for (int l = 0; l < TileW; ++l) dst[l] = src[l];
          } else {
            #pragma omp simd
            for (int l = 0; l < TileW; ++l) dst[l] = 0.0f;
          }
        } else {
          if (lc != nullptr && static_cast<int>(ins.a) < n_lc) {
            const float *__restrict src =
                lc + static_cast<size_t>(ins.a) * nm_total + nm0;
            #pragma omp simd
            for (int l = 0; l < TileW; ++l) dst[l] = src[l];
          } else {
            #pragma omp simd
            for (int l = 0; l < TileW; ++l) dst[l] = 0.0f;
          }
        }
        ++idx;
        continue;
      }
      int run_end = idx + 1;
      while (run_end < total_instrs) {
        const Op op = instrs_[static_cast<size_t>(run_end)].op;
        if (op == Op::State || op == Op::Cvar || op == Op::Lc) break;
        ++run_end;
      }
      eval_reg_tile<TileW>(reg, idx, run_end, kRegStride);
      idx = run_end;
    }

    // Write dfun outputs.
    for (int sv = 0; sv < n_svar_; ++sv) {
      const float *__restrict src =
          reg + static_cast<size_t>(out_regs_[static_cast<size_t>(sv)]) *
                    kRegStrideS;
      float *__restrict dst = dx + static_cast<size_t>(sv) * nm_total + nm0;
      #pragma omp simd
      for (int l = 0; l < TileW; ++l) dst[l] = src[l];
    }
  }

  void eval_nodes_simd_w1(float *dx, const float *x, int n_node, int n_modes,
                          const float *c, const float *p, int n_parm,
                          const float *lc, int n_lc, int n_cvar) const {
    if (n_node <= 0 || n_modes <= 0) return;
    constexpr size_t kRegStrideS = 16u;
    constexpr size_t kStackFloats = 4096u;
    alignas(64) float stack_buf[kStackFloats];
    const size_t total_reg_floats =
        static_cast<size_t>(std::max(1, n_regs_)) * kRegStrideS;
    float *reg = stack_buf;
    if (total_reg_floats > kStackFloats) {
      thread_local std::vector<float> tls_scratch;
      if (tls_scratch.size() < total_reg_floats) {
        tls_scratch.resize(total_reg_floats);
      }
      reg = tls_scratch.data();
    }

    // Materialize constant registers once across all 16 lanes.
    for (int idx = 0; idx < n_const_instrs_; ++idx) {
      const Instr &ins = instrs_[static_cast<size_t>(idx)];
      const float cv = consts_f32_[ins.a];
      float *__restrict dst = reg + static_cast<size_t>(ins.dst) * kRegStrideS;
      #pragma omp simd
      for (size_t l = 0; l < kRegStrideS; ++l) dst[l] = cv;
    }

    const size_t nm_total =
        static_cast<size_t>(n_node) * static_cast<size_t>(n_modes);
    size_t nm0 = 0;
    size_t node_cur = 0;
    int mode_cur = 0;
    for (; nm0 + 16u <= nm_total; nm0 += 16u) {
      eval_w1_tile<16>(reg, dx, x, nm0, nm_total, n_modes, c, p, n_parm, lc,
                       n_lc, n_cvar, node_cur, mode_cur);
    }
    for (; nm0 + 4u <= nm_total; nm0 += 4u) {
      eval_w1_tile<4>(reg, dx, x, nm0, nm_total, n_modes, c, p, n_parm, lc,
                      n_lc, n_cvar, node_cur, mode_cur);
    }
    for (; nm0 < nm_total; ++nm0) {
      eval_w1_tile<1>(reg, dx, x, nm0, nm_total, n_modes, c, p, n_parm, lc,
                      n_lc, n_cvar, node_cur, mode_cur);
    }
  }

  template <int FixedW>
  void eval_simd_impl(float *dx, const float *x, int n_node, int n_modes,
                      const float *c, const float *p, int n_parm,
                      const float *lc, int n_lc, int runtime_w,
                      int n_cvar) const {
    const int lw = (FixedW > 0) ? FixedW : runtime_w;
    constexpr size_t kStackFloats = 4096u;
    alignas(64) float stack_buf[kStackFloats];
    const size_t total_reg_floats =
        static_cast<size_t>(std::max(1, n_regs_)) * static_cast<size_t>(lw);
    float *reg = stack_buf;
    if (total_reg_floats > kStackFloats) {
      thread_local std::vector<float> tls_scratch;
      if (tls_scratch.size() < total_reg_floats) {
        tls_scratch.resize(total_reg_floats);
      }
      reg = tls_scratch.data();
    }

    // 1. Materialize constant registers once.
    for (int idx = 0; idx < n_const_instrs_; ++idx) {
      const Instr &ins = instrs_[static_cast<size_t>(idx)];
      const float cv = consts_f32_[ins.a];
      float *__restrict dst =
          reg + static_cast<size_t>(ins.dst) * static_cast<size_t>(lw);
      #pragma omp simd
      for (int l = 0; l < lw; ++l) dst[l] = cv;
    }

    const size_t nm = static_cast<size_t>(n_modes);
    const size_t lw_s = static_cast<size_t>(lw);
    const size_t node_mode_stride =
        static_cast<size_t>(n_node) * nm * lw_s;
    const int parm_end = n_const_instrs_ + n_parm_instrs_;
    const int total_instrs = static_cast<int>(instrs_.size());

    for (int node = 0; node < n_node; ++node) {
      // 2. Load node-scoped parameter registers once per node.
      for (int idx = n_const_instrs_; idx < parm_end; ++idx) {
        const Instr &ins = instrs_[static_cast<size_t>(idx)];
        const int pk = static_cast<int>(ins.a);
        float *__restrict dst =
            reg + static_cast<size_t>(ins.dst) * lw_s;
        if (p != nullptr && pk < n_parm) {
          const float *__restrict src =
              p + (static_cast<size_t>(node) * static_cast<size_t>(n_parm) +
                   static_cast<size_t>(pk)) *
                      lw_s;
          #pragma omp simd
          for (int l = 0; l < lw; ++l) dst[l] = src[l];
        } else {
          #pragma omp simd
          for (int l = 0; l < lw; ++l) dst[l] = 0.0f;
        }
      }

      for (int mode = 0; mode < n_modes; ++mode) {
        const size_t nm_off =
            (static_cast<size_t>(node) * nm + static_cast<size_t>(mode)) *
            lw_s;

        // 3. Evaluate mode-dependent loads and SSA arithmetic/math ops.
        for (int idx = parm_end; idx < total_instrs;) {
          const Instr &ins = instrs_[static_cast<size_t>(idx)];
          if (ins.op == Op::State || ins.op == Op::Cvar || ins.op == Op::Lc) {
            float *__restrict dst =
                reg + static_cast<size_t>(ins.dst) * lw_s;
            if (ins.op == Op::State) {
              const float *__restrict src =
                  x + static_cast<size_t>(ins.a) * node_mode_stride + nm_off;
              #pragma omp simd
              for (int l = 0; l < lw; ++l) dst[l] = src[l];
            } else if (ins.op == Op::Cvar) {
              if (c != nullptr && static_cast<int>(ins.a) < n_cvar) {
                const float *__restrict src =
                    c + static_cast<size_t>(ins.a) * node_mode_stride + nm_off;
                #pragma omp simd
                for (int l = 0; l < lw; ++l) dst[l] = src[l];
              } else {
                #pragma omp simd
                for (int l = 0; l < lw; ++l) dst[l] = 0.0f;
              }
            } else {
              if (lc != nullptr && static_cast<int>(ins.a) < n_lc) {
                const float *__restrict src =
                    lc + static_cast<size_t>(ins.a) * node_mode_stride + nm_off;
                #pragma omp simd
                for (int l = 0; l < lw; ++l) dst[l] = src[l];
              } else {
                #pragma omp simd
                for (int l = 0; l < lw; ++l) dst[l] = 0.0f;
              }
            }
            ++idx;
            continue;
          }
          int run_end = idx + 1;
          while (run_end < total_instrs) {
            const Op op = instrs_[static_cast<size_t>(run_end)].op;
            if (op == Op::State || op == Op::Cvar || op == Op::Lc) break;
            ++run_end;
          }
          eval_reg_tile<FixedW>(reg, idx, run_end, lw);
          idx = run_end;
        }

        // 4. Write dfun outputs.
        for (int sv = 0; sv < n_svar_; ++sv) {
          const float *__restrict src =
              reg +
              static_cast<size_t>(out_regs_[static_cast<size_t>(sv)]) * lw_s;
          float *__restrict dst =
              dx + static_cast<size_t>(sv) * node_mode_stride + nm_off;
          #pragma omp simd
          for (int l = 0; l < lw; ++l) dst[l] = src[l];
        }
      }
    }
  }

  int n_svar_ = 0;
  int n_cvar_ = 0;
  int n_parm_ = 0;
  int n_lc_ = 0;
  int n_regs_ = 0;
  int n_const_instrs_ = 0;
  int n_parm_instrs_ = 0;
  std::vector<Instr> instrs_;
  std::vector<uint32_t> out_regs_;
  std::vector<double> consts_f64_;
  std::vector<float> consts_f32_;
  std::string fingerprint_;
  uint64_t structural_hash_ = 0ull;
};

/// Alias for @ref ExprProgram.
using ExprVm = ExprProgram;

/// @}

}  // namespace tvb::models
