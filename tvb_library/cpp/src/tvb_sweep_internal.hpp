#pragma once
/// @file tvb_sweep_internal.hpp
/// @brief Internal declarations bridging tvb_sweep.cpp (SweepRunner lifecycle)
///        and tvb_sweep_worker.cpp (SIMD SweepWorkerState & kernel dispatch).
///        Not part of the public SDK API.

#include "tvb/core/tvb_abi.hpp"

namespace tvb::ir::sweep_detail {

/// @brief Resolve active executor ISA (delegated to tvb_sweep_worker.cpp so
///        tvb_sweep.cpp does not need to include tvb_isa_dispatch.hpp / models_kernels_gen.hpp).
tvb::IsaKind resolve_sweep_executor_isa();

}  // namespace tvb::ir::sweep_detail
