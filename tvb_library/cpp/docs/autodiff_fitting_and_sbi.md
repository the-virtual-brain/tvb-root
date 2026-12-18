# Autodiff, Stan Samplers, DlGraph & SBI {#autodiff_sbi}

The `tvb::fit`, `tvb::ml`, and `tvb::sbi` tiers provide gradient-based optimization, Bayesian sampling, differentiable ML/DL tapes, and amortized posterior estimation in pure C++17.

## 1. Bounded-Memory Adjoint Sensitivity (`tvb::fit`)

Compute exact reverse-mode VJPs of neural parameters, coupling scales/velocities, projection weights, stimuli, and initial states with O(checkpoints) memory using binomial-Revolve checkpointing:

```cpp
tvb::ir::AdjointConfig cfg;
cfg.n_steps = 500;
cfg.max_checkpoints = 16;
auto adj = tvb::fit::adjoint_grad(session, cfg, final_state_cots, monitor_cots);
```

- **Analytical + Dual-AD hybrid**: Node `dfun` Jacobians and monitor VJPs (`Point`, `WindowAverage`, `HRF`, `BalloonWindkessel`, `Projection`) use dual-number forward AD (`tvb::ad::Dual<T, K>`) combined with exact reverse-mode replay.
- **Discrete parameters**: `ModelRegistry::is_discrete_param_id()` automatically masks non-differentiable integer/mode parameters to zero gradient.

## 2. Optimizers & Stan Samplers (`CppFitPosterior` / `tvb_stan`)

- **`tvb::fit::bayes::CppFitPosterior`** and **`CppShootingPosterior`**: Thread-safe `PosteriorModel` adapters over constrained priors (`Gaussian`, `Laplace`, graph Laplacian, horseshoe), bijectors, stick-breaking simplex transforms, and pooled `AdjointRunner` workspaces (`FusedAdjointRunnerPool`).
- **Samplers**: Native C++ implementations of Stan Pathfinder (quasi-Newton L-BFGS + ELBO/importance resampling), multinomial NUTS (with adaptive step size & diagonal/dense metric), Laplace approximation, and R-hat/ESS MCMC diagnostics.
- **GIL-free AdamW (`tvb::fit::optim::run_adamw_on_model`)**: Multi-seed gradient descent loop executing entirely in C++ worker threads.

## 3. Peer ML Tier (`tvb::ml`) & SBI (`tvb::sbi`)

- **20-op Reverse-Mode `DlGraph` / `DlTape`**: Portable compute graph supporting matmul (dispatched to Apple Accelerate / CBLAS `cblas_{s,d}gemm` on CPU for `M*N*K >= 4096`), activations, LayerNorm, 3x3 conv, maxpool, KL/cross-entropy/RL/hazard losses, and GPU execution.
  - Built-in ABI guarantees: `conn_kl` requires a writable scratch slot (`alloc_(n)`) whenever a branch has `rg=false`; `xent` receives pre-scaled `w_row = weight / rows`.
- **Density Estimators & SBI (`tvb::cde` / `tvb::infer`)**: Conditional estimators (`MdnEstimator`, `MafEstimator`, `NsfEstimator`, `AttnMafEstimator`), `NpePosterior` ensemble scoring, `MonteCarloSweepRunner`, and SBC / HPD calibration diagnostics.
