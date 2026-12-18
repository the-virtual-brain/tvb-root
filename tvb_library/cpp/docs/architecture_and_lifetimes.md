# Architecture, Object Lifetimes & Concurrency {#architecture}

This guide describes the freestanding object model, ownership rules, and thread/cancellation plumbing across the TVB C++17 SDK.

## 1. Builder -> Compiled -> Session Lifecycle

1. **Specification (`MosaicBuilder` / `NetworkSpec`, `MonitorSpec`)**:
   - Plain value containers holding user-configured subnet names, model IDs, delays, monitors, and parameters.
   - Zero internal locks; mutate freely before passing to a session or compiler.
2. **Immutable Compiled IR (`CompiledNetwork`, `MonitorPlan`)**:
   - Produced by `tvb::ir::MosaicBuilder::build()` or compiled lazily by `tvb::ir::NetworkSession::ensure_compiled()`.
   - Held as `std::shared_ptr<const CompiledNetwork>` / `std::shared_ptr<const MonitorPlan>` so multiple `IrRunner`, `SweepRunner`, `AdjointRunner`, and worker threads share read-only topology safely without copies.
   - Each `CompiledSubnet` captures a `std::shared_ptr<const tvb::models::ExprProgram>` snapshot when compiled so dynamic models remain executable even if later unregistered from `ModelRegistry`.
3. **Stateful Orchestrator (`tvb::ir::NetworkSession`)**:
   - Tracks `SessionDirtyState`: `ValueOnlyDirty` (in-place patchable parameters/derived recompute), `DelayDirty` (updates CSR delay steps without rebuilding CSR topology), and `TopologyDirty` (triggers full recompile).
   - Owns a `tvb::ExecutionContext` (cancellation flag, shared `ThreadPool`, and `ExecutionContext::diagnostic_callback`) forwarded into `IrRunner`, `NetworkSession::sweep()`, and `tvb::fit::adjoint_grad()`.

## 2. Threading, Cancellation & `ExecutionContext`

- **`tvb::core::ThreadPool`**: Persistent queued worker pool shared via `std::shared_ptr<tvb::core::ThreadPool>` in `ExecutionContext` (with `ThreadPool::global_default()` fallback). Workers launch lazily on first submission, recover cleanly if thread creation throws, and guard against nested oversubscription (`ThreadPool::in_worker_thread()`).
- **Cooperative Cancellation**: Long-running simulations (`IrRunner`), multi-threaded sweeps (`SweepRunner`), Stan samplers, and `adjoint_grad` periodically poll `ExecutionContext::throw_if_cancelled()` and abort promptly with `tvb::CancelledError`.
- **Single-Runner Guard**: Mutable stateful runners (`IrRunner`, `SweepRunner`) enforce non-reentrant stepping to guard internal ring buffers and throw if invoked concurrently on the same instance; spawn independent runners over the same `std::shared_ptr<const CompiledNetwork>` for concurrent runs.

## 3. Model Registry & GPU Resource Lifetimes

- **`tvb::ir::ModelRegistry`**: Thread-safe singleton backed by `std::shared_mutex` and non-invalidating `std::deque<ModelInfo>` storage. Retired dynamic `ExprVm` IDs remain resolvable via `find_any_by_id()` and `find_expr_program()` as long as any compiled network still holds a snapshot.
- **`tvb::gpu::GpuContext`**: Owns a compressed `ShaderArchive` (`tvb_gpu_shaders.bin`) and typed backend caches (`get_or_create_extra_cache<T>()`). On macOS, native Metal pipelines use bounded structural caches with MRC RAII wrappers.

## Related Documentation

- @ref custom_models_gpu
- @ref autodiff_sbi
- @ref benchmarks
