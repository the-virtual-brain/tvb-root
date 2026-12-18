# Custom ExprVm Models & CPU/GPU Parameter Sweeps {#custom_models_gpu}

`tvb::models::ExprProgram` (aliased as `tvb::models::ExprVm`) replaces runtime `g++` / `ctypes` subprocess codegen with an in-process SSA DAG compiler feeding CPU SIMD evaluators, forward-mode AD, Apple Metal MSL, and WebGPU WGSL.

## 1. Registering Dynamic Models in Pure C++

Populate a `tvb::models::CustomExprModelSpec` with state names, mathematical `dfun` expressions, parameters, constants/intermediates, bounds, and discrete-parameter masks, then register it with `ModelRegistry`:

```cpp
tvb::models::CustomExprModelSpec spec;
spec.name = "DampedOscillator";
spec.svar_names = {"x", "y"};
spec.dfun_exprs = {"y", "-omega*omega*x - gamma*y + c_0"};
spec.parm_names = {"omega", "gamma"};
spec.default_params = {1.5f, 0.2f};
spec.cvar_indices = {0};

int model_id = tvb::ir::ModelRegistry::mutable_instance()
                   .register_custom_expr_model(spec);
```

- **Operators & Math**: Supports Python precedence (`not` below relational/equality operators), ternary `a if cond else b`, `pi`/`e` constants (user parameter/state names shadow constants), and IEEE-754 parity across `pow`, `atan2`, `erf`/`erfc`, `min`/`max`, and `clip` (NaN-propagating).
- **W=1 Node-Axis SIMD vs Multi-Lane Sweep**: `ExprProgram::eval_simd<1>` tiles `(n_node * n_modes)` across SIMD lanes (`16 -> 4 -> 1`) using unit-stride state/coupling loads, while `eval_simd<W>` (`W = 4, 8, 16`) packs `W` independent parameter rows per SIMD register.

## 2. Parameter Sweeps Across Devices (`SweepRunner`)

`tvb::ir::SweepRunner` executes parameter grids over a shared `CompiledNetwork` and `MonitorPlan`:

- **`device = "cpu"` / `"cpu-openmp"`**: Multi-threaded `tvb::core::ThreadPool` workers (`"cpu-openmp"` is the legacy device-ID string) with `-fopenmp-simd` vectorization and AVX2 / SSE4.2 / NEON multi-lane batching. Computes Tier-1 streaming features (mean, std, min, max, quantiles, Welch/bandpower) online without retaining full time series.
- **`device = "metal"` / `"vulkan"` / `"webgpu"`**: 7 shared arena buffers (`static_words`, `sim_words`, `mf_words`, `out_words`, `flags_words`, `ubo`, `pc`) on both GPU backends, plus an 8th `_buffer_sizes` buffer on Metal MSL.
  - Built-in stock models execute precompiled **Vulkan SPIR-V** or **Metal MSL source text** from `ShaderArchive` (not `.metallib` binaries and not WGSL).
  - Dynamic `ExprVm` models compile `ExprProgram -> MSL` dynamically on Metal via `emit_msl_sweep_kernel()` and emit dynamic WGSL on WebGPU via `emit_wgsl_sweep_kernel()` (cached by structural key). Vulkan sweeps require precompiled SPIR-V and do not execute runtime `ExprVm` models.

## 3. Numerical Precision (`AccumMode` & `ds64`)

For slow/fast models with small step sizes (`dt < 0.05` or `default_compensated_f32`), enable `AccumMode::CompensatedF32` (Neumaier/Kahan state updates on CPU; double-single `ds64` emulation on GPUs lacking hardware `fp64`).
