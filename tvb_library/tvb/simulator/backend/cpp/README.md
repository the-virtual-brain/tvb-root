# TVB `cpp` C++17 / nanobind Simulation Backend

The `cpp` (`tvb.simulator.backend.cpp`) package provides an optional high-performance C++17 simulation engine (`_cpp`, compiled with `nanobind`) for TVB's classic `Simulator`, multi-timescale mosaic networks (`NetworkSet`), and vectorized parameter sweeps (`SweepRunner`).

All execution paths target the **Unified v2 IR (`IrRunner` / `SweepRunner`)** architecture. Classic `Simulator.backend.default` is `"auto"`, so supported configurations run on C++ automatically and unsupported configurations fall back cleanly to Python (`backend="python"` opts out explicitly). Numba/LLVM is optional (`tvb-library[numba]`).

---

## 1. Architecture Overview & Core Invariants

### Layered C++ / nanobind Stack

`cpp` (`namespace tvb`) separates pure numerical runtime code from Python lowering and bindings across four layers:

1. **Layer 0 — Pure C++ Runtime & ISA Kernels**
   - ABI structs, typed enums, CPUID/OSXSAVE ISA probing, and isolated ISA translation units (`tvb_abi.hpp`, `tvb_enums.hpp`, `tvb_isa_probe.hpp`, `tvb_isa_dispatch.hpp`, `tvb_isa_sse42.cpp`, `tvb_isa_avx2.cpp`).
   - Built-in generated and handwritten neural mass kernels (`tvb_dfuns.hpp`, `tvb_handwritten_dfuns.inc`), coupling gathers (`tvb_coupling.hpp`), stimuli (`tvb_stim.hpp`), BOLD Balloon-Windkessel dynamics (`tvb_balloon_windkessel.hpp`), and deterministic RNGs (`tvb_rng.hpp`).
2. **Layer 1 — Compiled IR, Registry & Monitor Engines**
   - Declarative IR schemas (`NetworkSpec`, `SubnetSpec`, `ProjectionSpec` in `tvb_ir_specs.hpp`), immutable compiled representations (`tvb_compiled_network.hpp`), compiled equations (`tvb_equations.hpp`), unified model lookup & sweep metadata (`tvb_model_registry.hpp`), and monitor plans/engines (`tvb_monitor_plan.hpp`, `tvb_monitor_engines.hpp`, `tvb_features.hpp`).
3. **Layer 2 — Execution & Sweep Runners**
   - `IrRunner` (`tvb_runner.hpp`) for single-network stepping and checkpoint/resume state; `SweepRunner` (`tvb_sweep.hpp`) for parallel parameter sweeps with bounded scratch memory (`64 MiB` default `worker_scratch_budget_bytes`).
4. **Layer 3 — Single nanobind Translation Unit & Python Adapters**
   - `src/nb_ir.cpp` exposes `_cpp` and `_cpp.ir` in a single binding translation unit to keep template instantiation and shared-library size bounded.
   - Python lowering, capability validation, and diagnostics live in `ir_adapters.py`, `backend.py`, `../mosaic_common.py`, and `features.py`.

### Copy-on-Compile Immutability

Python model, connectivity, projection, stimulus, and monitor definitions are lowered once into plain-data IR descriptors (`tvb_ir_specs.hpp`) and compiled into an immutable `CompiledNetwork`. Mutable integration buffers, delay rings, RNG counters, and monitor accumulators live strictly per run inside `IrRunner` or per worker inside `SweepRunner`, keeping compiled networks safe to share across sweep workers and repeated runs.

### Float32 vs. Float64 Numerical Islands

- State integration, time axes, host/global metadata, and numerically sensitive hemodynamic/monitor accumulators follow TVB's `float64` conventions for classic numerical parity.
- Sweep scratch buffers and generated inner loops remain tightly bounded in memory (`worker_scratch_budget_bytes`, `64 MiB` default per sweep worker) and avoid unbounded temporary allocations during stepping.

---

## 2. Repository Guide (Files & Folders)

All paths below are relative to `tvb_library/tvb/simulator/` unless prefixed from repository root.

### `backend/cpp/src/` — Unified v2 IR Core & Bindings

| File | Responsibility |
| --- | --- |
| `tvb_enums.hpp` | Typed enums for integrators, couplings, monitors, schedules, RNG modes, ISAs, scientific profiles, and `SweepParamClass`. |
| `tvb_ir_specs.hpp` | Plain-data IR specs (`NetworkSpec`, `SubnetSpec`, `ProjectionSpec`, monitor, stimulus, and sweep specs). |
| `tvb_compiled_network.hpp` | Immutable Copy-on-Compile lowered network layout, delay ring geometry, and projection lookup tables. |
| `tvb_equations.hpp` | Compiled state update and projection coupling equation helpers. |
| `tvb_model_registry.hpp` | Registry binding generated and handwritten neural mass kernels with `SweepParamClass` metadata. |
| `tvb_isa_dispatch.hpp` | ISA dispatch table routing inner loops to runtime-selected SIMD kernels. |
| `tvb_monitor_plan.hpp` | Compiled monitor schedule and `source_stream` (`"state"` vs `"ctavg"`) plans. |
| `tvb_monitor_engines.hpp` | Runtime monitor accumulators (`Raw`, `SubSample`, `TemporalAverage`, `GlobalAverage`, `SpatialAverage`, `Bold`, projection monitors, etc.). |
| `tvb_runner.hpp` | `IrRunner`: single-network execution loop, multi-`dt` scheduler, checkpoint state. |
| `tvb_sweep.hpp` | `SweepRunner`: multi-threaded parameter sweep orchestration (`SweepResult`) under `worker_scratch_budget_bytes`. |
| `nb_ir.cpp` | Single nanobind module TU defining `_cpp` and `_cpp.ir`. |

### `backend/cpp/` — Layer 0 C++ Runtime & ISA Units

| File | Responsibility |
| --- | --- |
| `tvb_abi.hpp` | ABI structs, alignment macros, and C-compatible boundaries. |
| `tvb_isa_probe.hpp` | Runtime CPUID / OSXSAVE capability probe (`sse42`, `avx2`). |
| `tvb_isa_sse42.cpp`, `tvb_isa_avx2.cpp` | Isolated ISA-specific compilation units built into portable multi-ISA x86_64 wheels. |
| `tvb_dfuns.hpp`, `tvb_handwritten_dfuns.inc` | Model `dfun` entry points and handwritten C++ kernels for models not emitted solely by codegen. |
| `tvb_coupling.hpp` | Coupling functions and cvar-only source-space delay-ring gathers. |
| `tvb_stim.hpp` | Stock stimulus equation evaluators in C++. |
| `tvb_balloon_windkessel.hpp` | BOLD Balloon-Windkessel hemodynamic kernel. |
| `tvb_rng.hpp` | 3-level RNG support and counter-based Philox stream (`(seed, logical_sweep_idx, subnet_idx, subnet_local_step)`). |
| `tvb_features.hpp` | Build/runtime feature availability descriptors. |

### `backend/cpp/` — Python Adapters, Codegen & Tooling

| File | Responsibility |
| --- | --- |
| `__init__.py` | Extension loader and public Python package exports (`CppBackend`, `eval_model_dfun`, etc.). |
| `backend.py` | Classic and mosaic (`CppBackend`) C++ execution orchestration, `check_classic_cpp_support`, checkpoint/resume hooks, diagnostics. |
| `ir_adapters.py` | Lowers classic `Simulator` and mosaic `NetworkSet` configs to Unified v2 IR; checks stimulus hooks, integrators, and monitors. |
| `dfungen.py` | Build-time AST code generator emitting hermetic model kernels, metadata, JSON manifests (`models_manifest.json`). |
| `features.py` | Python capability reporting and feature inspection utilities. |
| `notebook.py` | Interactive/notebook helper utilities. |
| `benchmarks/m0_baseline.py` | Baseline benchmark script (`M0`). |

### Sibling & Generated Files

| Path | Responsibility |
| --- | --- |
| `backend/mosaic_common.py` | Shared mosaic validation, monitor `source_stream` rules, global/host resume preflight for `subnet_monitors`, multi-`dt` helpers. |
| `simulator.py` | `Simulator` entrypoint exposing `backend="python"|"cpp"|"auto"`, `scientific_profile`, `coupling_schedule`, `rng_mode`, and `last_run_diagnostics`. |
| `mosaic/` | High-level mosaic `NetworkSet`, `Subnetwork`, `Simulator`, and `SweepResult` Python API (`tvb.simulator.mosaic`). |
| `backend/cpp/tests/test_tvb_unit.cpp` | Pure C++ Layer 0 unit tests (CTest). |
| `backend/cpp/tests/test_tvb_ir_unit.cpp` | Pure C++ Unified v2 IR / runner unit tests (CTest). |
| `tvb_library/tests/library/simulator/backend/` | Python parity, multi-`dt`, packaging, and regression suites (`test_cpp_*.py`). |
| `tvb_library/generated/` | Pre-generated codegen artifacts bundled in sdists (`models_gen.cpp`, `models_kernels_gen.hpp`, `models_meta_gen.cpp`, `models_gen.json`, `models_manifest.json`). |

---

## 3. Execution Semantics & Scientific Contracts

### `Simulator` Backend Selection & Fallback Rules

- `Simulator(..., backend="auto" | "cpp" | "python", scientific_profile="classic_compat" | "unified_v2", coupling_schedule="once_per_step" | "per_stage", rng_mode="numpy" | "philox")`
- **`"auto"` (default):** runs `check_classic_cpp_support(sim)` first; uses `_cpp` when supported and falls back to Python otherwise, storing capability and execution details in `sim.last_run_diagnostics`.
- **`"cpp"`:** requires full C++ support upfront via `check_classic_cpp_support(sim)` and `_check_classic_stimulus_hooks` in `ir_adapters.py`; unsupported models, integrators, monitors, or custom non-stock stimulus equations fail explicitly instead of silently falling back or diverging.
- **`"python"`:** standard Python simulator (NumPy, with optional Numba acceleration when `numba` is installed via `tvb-library[numba]`).
- Direct single-call derivative evaluation in C++ is also available via `tvb.simulator.backend.cpp.eval_model_dfun(model, state_variables, coupling, local_coupling=0.0)`.

### Scientific Profiles & Coupling Schedules

- **`scientific_profile="classic_compat"`:** preserves classic TVB Python stepping conventions, monitor `source_stream` semantics, and single-network parity guarantees.
- **`scientific_profile="unified_v2"`:** enables Unified v2 IR semantics for multi-subnet / multi-`dt` networks and parameter sweeps.
- **`coupling_schedule="once_per_step"`:** evaluates long-range coupling once per step from the source-space delay ring (matching classic TVB predictor-corrector coupling behavior).
- **`coupling_schedule="per_stage"`:** re-evaluates coupling at each integrator stage against stage-aligned / interpolated source-space ring samples.

### Source-Space Rings, Coordinate Spaces & Local Coupling

- **Cvar-only source-space rings:** delay buffers store only coupling variables (`cvar`) in source space rather than duplicating full target-edge state arrays.
- **Coordinate space separation:** region-level connectivity projections and surface-level local coupling remain explicitly separated across coordinate spaces when lowering into `ProjectionSpec`s.

### Multi-`dt` Execution Semantics

1. **Deterministic discrete clock:** Subnets advance on exact integer/rational step ratios relative to a shared base tick rather than floating-point drift accumulation.
2. **Source-space publication on step completion:** Each subnet publishes updated `cvar` frames to its outgoing source-space ring when its local integration step completes.
3. **Causal cross-`dt` delay alignment:** Inter-subnet projections query delayed source frames at step/stage timestamps bounded by configured conduction delays and `dt` ratios.
4. **Per-subnet vs. global time outputs:** Multi-`dt` sweeps expose per-subnet timestamps via `SweepResult.raw_times_by_subnet` alongside primary `SweepResult.raw_times` rather than truncating heterogeneous clocks into one array.
5. **Explicit monitor streams & `subnet_monitors` resume contract:**
   - Monitors declare both their exact class and `source_stream` (`"state"` vs `"ctavg"`) during lowering (`mosaic_common.py` / `backend.py`).
   - Any nonempty local-only `subnet_monitors` configuration triggers strict global/host resume compatibility checks prior to execution/checkpoint resumption.

### RNG Modes & Parallel Sweep Determinism

- **`rng_mode="numpy"`:** reproduces classic TVB RandomStream/NumPy Gaussian noise sequencing for bit/statistical compatibility checks on classic configurations.
- **`rng_mode="philox"`:** uses counter-based Philox (`tvb_rng.hpp`) keyed by `(seed, logical_sweep_idx, subnet_idx, subnet_local_step)`. Identical logical sweeps yield bitwise-identical noise regardless of OpenMP thread count or scheduling order.
- **`SweepParamClass`:** model/registry metadata validates which parameters are sweepable without full structural recompilation (`NetworkSet.available_sweep_params()`).

### Checkpoints & `tvb_framework` `SimulationHistoryH5` Adapter Rule

- Saved simulation histories and resumed runs adhere to the Authoritative-Attribute Adapter Rule in `SimulationHistoryH5`: checkpoint restoration reconstructs simulator and runner state strictly from authoritative persisted H5 attributes and aligned history buffers rather than parallel undocumented sidecars, enforcing preflight validation before resuming on C++.

---

## 4. Build, Codegen, Multi-ISA & Packaging Workflow

### Prerequisites

- C++17 compiler (GCC, Clang, or MSVC)
- CMake >= 3.19 and Ninja
- Python >= 3.8
- `scikit-build-core>=0.10`, `nanobind>=2.0`, `numpy>=1.24`

### Developer Editable Build

From repository root or `tvb_library/`:

```bash
pip install -e ./tvb_library --no-build-isolation -Ceditable.rebuild=true
```

### Hermetic Build-Time Codegen (`dfungen.py`)

`dfungen.py` inspects supported TVB Python neural mass models via AST and emits self-contained C++ kernels, metadata, JSON descriptors, and `models_manifest.json`:

```bash
PYTHONPATH=tvb_library python tvb_library/tvb/simulator/backend/cpp/dfungen.py \
  --strict --only-supported --hermetic \
  --entry-name tvb_builtin_dfun \
  --out-dir tvb_library/generated
```

This generates five artifacts inside `tvb_library/generated/`:
- `models_gen.cpp`
- `models_kernels_gen.hpp`
- `models_meta_gen.cpp`
- `models_gen.json`
- `models_manifest.json`

### Portable Multi-ISA & Release SDist/Wheel Builds

`tvb_library/pyproject.toml` configures `scikit-build-core` (`packages = ["tvb"]`, `py-api = "cp312"`):

- **Support matrix & wheel policy:** CPython 3.11 ships version-specific `cp311-cp311` (non-SABI) wheels and CPython >= 3.12 ships `cp312-abi3` stable-ABI wheels (serving 3.12/3.13/3.14+). `pyproject.toml` intentionally keeps `py-api = "cp312"` because nanobind linked-mode (`NB_STATIC`) `STABLE_ABI` strictly requires Python >= 3.12 (`Py_LIMITED_API=0x030C0000`): on CPython 3.11 `scikit-build-core` ignores `py-api = "cp312"` and emits a `cp311-cp311` wheel while `nanobind` compiles without `STABLE_ABI`; on CPython >= 3.12 it emits `cp312-abi3`. Python < 3.11 skips `_cpp` in CMake and installs as a pure-Python package.
- **SDist packaging:** includes the 5 `generated/models_*` artifacts while excluding `**/backend/cpp/*.{so,pyd,dylib,bak}` and internal development notes so sdists stay clean and self-contained.
- **Wheel packaging:** CMake installs the compiled `_cpp` extension into the wheel (`[tool.scikit-build.wheel]` does not exclude extension binaries).
- **Pre-generated builds (recommended for release wheels / CI):** pass `-Ccmake.define.TVB_CPP_USE_PREGENERATED=ON` (and optionally `-DTVB_CPP_PREGENERATED_DIR=<dir>`, `-DTVB_CPP_GENERATE_MODELS=OFF`) to compile directly from `tvb_library/generated/` without re-running Python AST codegen. To force regeneration during a local CMake build, pass `-DTVB_CPP_FORCE_REGENERATE=ON`.
- **Portable multi-ISA dispatch (x86_64):** outside editable builds, `TVB_CPP_NATIVE_ARCH=OFF` by default; `-DTVB_CPP_MULTI_ISA=ON` compiles both `tvb_isa_sse42.cpp` and `tvb_isa_avx2.cpp` into `_cpp` and selects the best supported ISA at runtime (`_cpp.active_isa()`).
- **WASM32 / Emscripten:** pure-C++ side-module builds target `-sSIDE_MODULE=2` without native x86 ISA intrinsics.

---

## 5. Usage Examples

### Classic `Simulator` with C++ Acceleration & Fallback Inspection

```python
from tvb.simulator.lab import simulator, models, connectivity, integrators, monitors

sim = simulator.Simulator(
    model=models.Generic2dOscillator(),
    connectivity=connectivity.Connectivity.from_file(),
    integrator=integrators.HeunDeterministic(dt=0.1),
    monitors=(monitors.TemporalAverage(period=1.0),),
    backend="auto",  # or "cpp" to require C++ strictly
    scientific_profile="classic_compat",
    coupling_schedule="once_per_step",
    rng_mode="numpy",
).configure()

(times, data), = sim.run(simulation_length=100.0)
print(sim.last_run_diagnostics)
```

### Mosaic / Multi-`dt` Network & Parameter Sweep (`IrRunner` / `SweepRunner`)

Check sweepable parameter paths on a `NetworkSet`, configure rational `dt` ratios or `philox` RNG (`rng_mode="philox"`), and inspect `SweepResult.raw_times` / `SweepResult.raw_times_by_subnet` when subnets run at distinct step sizes.

---

## 6. Testing, Benchmarks & Debugging Tips

### Running Pure C++ Unit Tests (CTest & Sanitizers)

Configure the standalone C++ test suite without building the Python extension:

- `-DTVB_CPP_BUILD_EXTENSION=OFF -DTVB_CPP_BUILD_TESTS=ON`
- Add `-DTVB_CPP_SANITIZERS=ON` to build and run `test_tvb_unit.cpp` and `test_tvb_ir_unit.cpp` (`tvb_unit_tests` / `tvb_ir_unit_tests`) under ASan/UBSan or TSan.

### Running Python Backend & Parity Tests

```bash
NUMBA_NUM_THREADS=1 .venv/bin/python -m pytest tvb_library/tvb/tests/library/simulator/backend/
```

### Runtime Inspection & Troubleshooting

| Tool / Variable | Purpose |
| --- | --- |
| `_cpp.cpp_executor_supported()` | Confirms the native C++ extension loaded and initialized. |
| `_cpp.active_isa()` | Returns runtime-selected SIMD ISA (e.g., `sse42`, `avx2`). |
| `TVB_CPP_FORCE_ISA=sse42\|avx2` | Forces a specific ISA dispatch path when isolating SIMD vs. scalar/reference parity diffs. |
| `TVB_CPP_CACHE_DIR` | Overrides cache directory location in read-only or sandboxed environments. |
| `check_classic_cpp_support(sim)` | Reports whether a configured `Simulator` qualifies for C++ execution and why fallback occurs. |
| `sim.last_run_diagnostics` | Structured diagnostics recorded on the last `sim.run(...)` call. |
| `_cpp.generic_model_table()` | Inspects built-in generic model IDs and kernel table entries. |
| `_cpp.ir.list_models()` | Lists Unified v2 IR registered models and metadata. |
| `NetworkSet.available_sweep_params()` | Lists valid parameter paths accepted by `SweepRunner`. |

Common troubleshooting checks:
1. **`backend="cpp"` raises unsupported error:** inspect `check_classic_cpp_support(sim)` — verify the model is registered (`_cpp.ir.list_models()`), monitors specify supported `source_stream` (`"state"` or `"ctavg"`), any stimulus uses stock equations (not custom Python hooks), and `subnet_monitors` satisfies resume preflight rules.
2. **Release wheel build fails or misses `_cpp`:** ensure `tvb_library/generated/` contains all 5 `dfungen.py` outputs (`models_manifest.json` etc.) when building with `-Ccmake.define.TVB_CPP_USE_PREGENERATED=ON`, and verify `[tool.scikit-build.wheel]` does not exclude compiled shared libraries.
3. **Subtle numerical diff across hardware:** test with `TVB_CPP_FORCE_ISA=sse42` vs `avx2`, verify `rng_mode="philox"` for deterministic sweeps, and confirm `scientific_profile="classic_compat"` + `coupling_schedule="once_per_step"` when comparing against classic Python `Simulator`.
