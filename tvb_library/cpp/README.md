# TVB C++17 SDK

Freestanding C++17 whole-brain simulation, autodiff, numerical continuation/bifurcation, GPU parameter sweeps, ML/DL tape, and SBI engine extracted from The Virtual Brain (`tvb_library/cpp`).

## Library Tier DAG

![TVB C++17 SDK 9-Tier Dependency DAG](docs/sdk_tier_dag.svg)

| Tier / Target | Umbrella Header | Role & Key Primitives |
| --- | --- | --- |
| `tvb::core` | `<tvb/core.hpp>` | `ExecutionContext`, `ThreadPool`, `Span<T>`, errors, `Dual<T, N>`, RNG, CBLAS/Accelerate linalg |
| `tvb::models` | `<tvb/models.hpp>` | `ModelRegistry`, `ExprVm` (`ExprProgram`), `.configure()` derived math, node AD/VJP |
| `tvb::gpu` | `<tvb/gpu.hpp>` | `GpuContext`, compressed `ShaderArchive`, Vulkan compute loader |
| `tvb::gdist` | `<tvb/gdist.hpp>` | Exact geodesic mesh distance & sparse local-connectivity assembly |
| `tvb::bifurcation` | `<tvb/bifurcation.hpp>` | 2D phase plane, PRC engine, AUTO-2000 numerical continuation |
| `tvb::sim` | `<tvb/sim.hpp>` | `MosaicBuilder`, `CompiledNetwork`, `NetworkSession`, `IrRunner`, `SweepRunner` (CPU/Metal/Vulkan/WebGPU) |
| `tvb::ml` | `<tvb/ml.hpp>` | Peer ML tier: 20-op `DlGraph` / `DlTape`, CDEs (`MDN`, `MAF`, `NSF`, `AttnMAF`) |
| `tvb::fit` | `<tvb/fit.hpp>` | `AdjointRunner`, `tvb::fit::adjoint_grad()`, `CppAdamW`, Stan Pathfinder / NUTS / Laplace |
| `tvb::sbi` | `<tvb/sbi.hpp>` | `NpePosterior`, `MonteCarloSweepRunner`, SBC / HPD diagnostics |
| All Tiers | `<tvb/tvb.hpp>` | Single-include top-level SDK umbrella header |

## Developer Guides

- @subpage architecture — Lifecycle (`MosaicBuilder -> CompiledNetwork -> NetworkSession`), `ThreadPool`, cancellation, and `ModelRegistry`/`GpuContext` ownership
- @subpage custom_models_gpu — Dynamic `ExprVm` (`CustomExprModelSpec`), `W=1` node-axis SIMD, Metal/Vulkan/WebGPU sweeps, `AccumMode` / `ds64`
- @subpage autodiff_sbi — Bounded-memory Revolve adjoint sensitivity, `CppFitPosterior`, Stan NUTS, `DlGraph`, and `NpePosterior`
- @subpage benchmarks — Live CPU OpenMP, Apple M1 Metal GPU, `ExprVm` `W=1` node-SIMD, `DlTape`, and freestanding engine benchmarks

## Building & Generating Docs

To build and install the full freestanding SDK with generated built-in stock models (such as `"MontbrioPazoRoxin"`):

```bash
cmake -S tvb_library -B build_cpp \
  -DTVB_CPP_BUILD_EXTENSION=OFF \
  -DTVB_INSTALL_CPP_SDK=ON \
  -DTVB_CPP_BUILD_DOCS=ON
cmake --build build_cpp -j
cmake --build build_cpp --target tvb_cpp_docs
cmake --install build_cpp --prefix /path/to/prefix
```

Alternatively, configure standalone directly from `tvb_library/cpp`:

```bash
cmake -S tvb_library/cpp -B build_cpp \
  -DTVB_INSTALL_CPP_SDK=ON \
  -DTVB_CPP_BUILD_DOCS=ON
cmake --build build_cpp -j
```

Standalone `-S tvb_library/cpp` auto-detects `../generated/` (`tvb_library/generated/`) when present, or accepts `-DTVB_CPP_GEN_INCLUDE_DIR=/path/to/generated`. When building pure core without generated stock models, register dynamic models at runtime via `tvb::models::ExprProgram` (`CustomExprModelSpec`) in `ModelRegistry`.

When installed (`cmake --install build_cpp --prefix /path/to/prefix`), downstream C++17 projects consume the SDK via:

```cmake
find_package(tvb CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE tvb::fit)   # or tvb::sbi tvb::bifurcation
```

## Minimal Example (`MosaicBuilder` + `NetworkSession` + Adjoint)

```cpp
#include <tvb/tvb.hpp>

int main() {
  tvb::ir::MosaicBuilder mb;
  mb.add_region_subnet("mpr", "MontbrioPazoRoxin", 4, 0.05,
                       tvb::ir::IntegratorKind::Heun);
  mb.add_monitor_temporal_average(1.0);

  tvb::ir::NetworkSession session(mb);
  session.set_param("mpr.I", -0.2f);
  auto outputs = session.run(200);

  tvb::ir::AdjointConfig acfg;
  acfg.n_steps = 50;
  auto grad = tvb::fit::adjoint_grad(session, acfg);
  return outputs.empty() && grad.grad_subnet_params.empty() ? 1 : 0;
}
```
