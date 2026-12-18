#pragma once
/// @file tvb_enums.hpp
/// @brief Pure C++17 enumerations for the TVB C++ v2 simulation IR.
///        Zero Python / nanobind dependencies.

#include <cstdint>

namespace tvb::ir {

/// @addtogroup tvb_core
/// @{

/// Schema version of the TVB simulation IR specification structs.
inline constexpr uint32_t kIrVersion = 1u;

/// @brief Spatial representation of a subnetwork or monitor.
enum class SpaceKind : int32_t {
  /// Region- or vertex-level nodes without ROI pooling.
  Node = 0,
  /// Surface vertices pooled into region-level ROIs.
  RoiPooled = 1,
};

/// @brief Source quantity sampled by local monitors.
enum class LocalSourceKind : int32_t {
  /// State variable `x[s]`.
  StateVar = 0,
  /// Time derivative `dx[s]/dt`.
  StateDiff = 1,
  /// LarterBreakspear firing-rate `QV` auxiliary quantity.
  LarterBreakspearQV = 2,
};

/// @brief Numerical compatibility profile for network compilation and stepping.
enum class ScientificProfile : int {
  /// Classic TVB simulator floating-point and delay-indexing behavior.
  ClassicCompat = 0,
  /// Legacy Mosaic runtime semantics.
  MosaicLegacy = 1,
  /// Unified C++ v2 IR execution semantics.
  UnifiedV2 = 2,
};

/// @brief Time-stepping integration scheme for a subnetwork.
enum class IntegratorKind : int {
  /// Deterministic forward Euler step.
  Euler = 0,
  /// Euler-Maruyama stochastic step.
  EulerStochastic = 1,
  /// Deterministic Heun (predictor-corrector) step.
  Heun = 2,
  /// Stochastic Heun step.
  HeunStochastic = 3,
  /// Classic 4th-order Runge-Kutta step.
  RK4 = 4,
  /// Deterministic identity (direct assignment) update.
  Identity = 5,
  /// Stochastic identity update.
  IdentityStochastic = 6,
};

/// @brief Evaluation cadence of inter-node / inter-subnet coupling within an integration step.
enum class CouplingStageMode : int {
  /// Evaluate coupling once at the start of the step.
  OncePerStep = 0,
  /// Re-evaluate coupling on every Runge-Kutta / Heun stage.
  PerStage = 1,
};

/// @brief Coupling transfer function applied along a connectivity projection.
enum class CouplingKind : int {
  /// No coupling transformation (disabled / zero).
  None = -1,
  /// Linear `a * x + b` transfer.
  Linear = 0,
  /// Scalar `a * x` scaling transfer.
  Scaling = 1,
  /// Sigmoidal transfer `cmax / (1 + exp(r * (midpoint - x)))`.
  Sigmoidal = 2,
  /// Pre-post difference coupling `a * (x_pre - x_post)`.
  Difference = 3,
  /// Kuramoto phase-difference coupling `a * sin(x_pre - x_post)`.
  Kuramoto = 4,
  /// Hyperbolic tangent coupling `a * tanh(b * (x - midpoint)) + offset`.
  HyperbolicTangent = 5,
  /// Jansen-Rit double-exponential sigmoidal transfer.
  SigmoidalJansenRit = 6,
  /// Pre-sigmoidal transfer applied before summation.
  PreSigmoidal = 7,
  /// Legacy Jansen-Rit sigmoidal variant.
  SigmoidalJansenRitLegacy = 8,
  /// Dynamic pre-sigmoidal variant for Mosaic compatibility.
  PreSigmoidalMosaicDynamic = 9,
  /// Dynamic pre-sigmoidal variant for Classic compatibility.
  PreSigmoidalClassicDynamic = 10,
};

/// @brief Injection target for external stimuli.
enum class StimTarget : int {
  /// Add stimulus into the afferent coupling slot.
  CouplingSlot = 0,
  /// Add stimulus directly into the state derivative `dx/dt`.
  StateDerivative = 1,
};

/// @brief Reduction applied across state-variable modes by monitors.
enum class ModeReduction : int {
  /// Sum across modes before recording.
  Sum = 0,
  /// Preserve per-mode values in monitor output.
  Preserve = 1,
};

/// @brief Temporal sampling policy for discrete-window monitors.
enum class SampleMode : int {
  /// Sample instantaneous value at each period tick.
  Point = 0,
  /// Average values across the sampling period window.
  WindowAverage = 1,
  /// Classic TVB zero-initialized window averaging.
  ClassicZeroInitWindow = 2,
};

/// @brief Pseudo-random number generator backend for stochastic integration.
enum class RngKind : int32_t {
  /// Deterministic (no PRNG).
  None = 0,
  /// Bit-exact NumPy legacy MT19937 PRNG.
  NumPyMT19937 = 1,
  /// Counter-based Philox4x32-10 SIMD PRNG.
  Philox4x32 = 2,
};

/// @brief Stochastic noise coupling type.
enum class NoiseKind : int32_t {
  /// Noise disabled.
  None = 0,
  /// State-independent additive Gaussian noise.
  Additive = 1,
  /// State-dependent multiplicative noise `b(x)`.
  Multiplicative = 2,
};

/// @brief Monitor family supported by `plan_monitors` and runtime engines.
enum class MonitorKind : int32_t {
  /// Unprocessed per-step raw state recording.
  Raw = 0,
  /// Periodic subsampling monitor.
  SubSample = 1,
  /// Periodic temporal-average monitor.
  TemporalAverage = 2,
  /// Spatial global-average monitor.
  GlobalAverage = 3,
  /// Spatial region/ROI average monitor.
  SpatialAverage = 4,
  /// Instantaneous afferent coupling monitor.
  AfferentCoupling = 5,
  /// Temporal-averaged afferent coupling monitor.
  AfferentCouplingTemporalAverage = 6,
  /// Generic linear projection monitor.
  Projection = 7,
  /// Scalp EEG leadfield projection monitor.
  EEG = 8,
  /// MEG sensor projection monitor.
  MEG = 9,
  /// Stereotactic / intracranial EEG projection monitor.
  iEEG = 10,
  /// HRF convolution BOLD monitor.
  Bold = 11,
  /// Region-ROI HRF convolution BOLD monitor.
  BoldRegionROI = 12,
  /// Nonlinear Balloon-Windkessel hemodynamic BOLD monitor.
  BalloonWindkessel = 13,
};

/// @brief Scope of a monitor (single subnetwork vs. whole-network).
enum class MonitorScope : int {
  /// Monitor observes a single subnetwork.
  Local = 0,
  /// Monitor aggregates across the whole network.
  Global = 1,
};

/// @brief Variable-of-interest extraction operation over state variables.
enum class VoiOp : int {
  /// Select a single state variable `x[a]`.
  Select = 0,
  /// Sum two state variables `x[a] + x[b]`.
  Sum = 1,
  /// Difference two state variables `x[a] - x[b]`.
  Diff = 2,
};

/// @brief Delay-buffer interpolation scheme when fractional delays are present.
enum class DelayInterp : int {
  /// Nearest integer-step lookup.
  Nearest = 0,
  /// Linear interpolation between adjacent steps.
  Linear = 1,
  /// Cubic Hermite interpolation across delay steps.
  CubicHermite = 2,
};

/// @brief Activation function for Neural ODE subnetworks.
enum class NeuralOdeActivation : int32_t {
  /// Hyperbolic tangent `tanh(x)`.
  Tanh = 0,
  /// Sigmoid Linear Unit `x * sigmoid(x)`.
  SiLU = 1,
  /// Leaky ReLU `max(alpha * x, x)`.
  LeakyReLU = 2,
  /// Smooth softplus `log(1 + exp(x))`.
  Softplus = 3,
  /// Exponential Linear Unit (`x` if `x >= 0` else `alpha * (exp(x) - 1)`).
  ELU = 4,
};

/// @brief Floating-point accumulation precision mode for state and coupling updates.
enum class AccumMode : int32_t {
  /// Standard IEEE-754 float32 accumulation.
  StandardF32 = 0,
  /// Error-free TwoSum compensated float32 accumulation.
  CompensatedF32 = 1,
  /// Automatic selection based on model metadata (`default_compensated_f32`).
  Auto = 2,
};

/// @brief Precomputed derived-table layout required by a neural mass model.
enum class DerivedKind : int32_t {
  /// No precomputed derived table required.
  None = 0,
  /// `ReducedSetFitzHughNagumo` quadrature tables.
  ReducedSetFHN = 1,
  /// `ReducedSetHindmarshRose` quadrature tables.
  ReducedSetHR = 2,
};

/// @brief Great-arc parameter preprocessing variant for EpileptorCodim3 models.
enum class Codim3ArcKind : int32_t {
  /// No great-arc preprocessing.
  None = 0,
  /// `EpileptorCodim3` single 6-coordinate great-arc basis (`E0..F2`).
  Codim3_6 = 1,
  /// `EpileptorCodim3SlowMod` dual 12-coordinate great-arc bases (`G0..H2`, `L0..M2`).
  Codim3SlowMod_12 = 2,
};

/// @brief Post-step state clamping or ion-conservation policy applied per substep.
enum class SubstepPolicy : int32_t {
  /// No post-step clamping or algebraic conservation.
  None = 0,
  /// Clamp Montbrio-Pazo-Roxin firing rate `x[0] >= 0`.
  MprClampSvar0 = 1,
  /// Enforce `KIonEx` 5th-variable algebraic ion conservation.
  KIonEx5 = 2,
};

/// @}

}  // namespace tvb::ir
