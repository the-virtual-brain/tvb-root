#pragma once
// Pure C++17 enumerations for TVB C++ v2 IR.
// Zero Python / nanobind dependencies.

#include <cstdint>

namespace tvb::ir {

inline constexpr uint32_t kIrVersion = 1u;

enum class SpaceKind : int32_t {
  Node = 0,
  RoiPooled = 1,
};

enum class LocalSourceKind : int32_t {
  StateVar = 0,
  StateDiff = 1,
  LarterBreakspearQV = 2,
};

enum class ScientificProfile : int {
  ClassicCompat = 0,
  MosaicLegacy = 1,
  UnifiedV2 = 2,
};

enum class IntegratorKind : int {
  Euler = 0,
  EulerStochastic = 1,
  Heun = 2,
  HeunStochastic = 3,
  RK4 = 4,
  Identity = 5,
  IdentityStochastic = 6,
};

enum class CouplingStageMode : int {
  OncePerStep = 0,
  PerStage = 1,
};

enum class CouplingKind : int {
  None = -1,
  Linear = 0,
  Scaling = 1,
  Sigmoidal = 2,
  Difference = 3,
  Kuramoto = 4,
  HyperbolicTangent = 5,
  SigmoidalJansenRit = 6,
  PreSigmoidal = 7,
  SigmoidalJansenRitLegacy = 8,
  PreSigmoidalMosaicDynamic = 9,
  PreSigmoidalClassicDynamic = 10,
};

enum class StimTarget : int {
  CouplingSlot = 0,
  StateDerivative = 1,
};

enum class ModeReduction : int {
  Sum = 0,
  Preserve = 1,
};

enum class SampleMode : int {
  Point = 0,
  WindowAverage = 1,
  ClassicZeroInitWindow = 2,
};

enum class RngKind : int32_t {
  None = 0,
  NumPyMT19937 = 1,
  Philox4x32 = 2,
};

enum class NoiseKind : int32_t {
  None = 0,
  Additive = 1,
  Multiplicative = 2,
};

enum class MonitorKind : int32_t {
  Raw = 0,
  SubSample = 1,
  TemporalAverage = 2,
  GlobalAverage = 3,
  SpatialAverage = 4,
  AfferentCoupling = 5,
  AfferentCouplingTemporalAverage = 6,
  Projection = 7,
  EEG = 8,
  MEG = 9,
  iEEG = 10,
  Bold = 11,
  BoldRegionROI = 12,
  BalloonWindkessel = 13,
};

enum class MonitorScope : int {
  Local = 0,
  Global = 1,
};

enum class VoiOp : int {
  Select = 0,
  Sum = 1,
  Diff = 2,
};

enum class DelayInterp : int {
  Nearest = 0,
  Linear = 1,
  CubicHermite = 2,
};

enum class NeuralOdeActivation : int32_t {
  Tanh = 0,
  SiLU = 1,
  LeakyReLU = 2,
  Softplus = 3,
  ELU = 4,
};

}  // namespace tvb::ir
