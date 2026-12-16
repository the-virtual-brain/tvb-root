# Third-Party Licenses — Stan Core Inference Algorithms

This directory documents the BSD-3-Clause provenance of the pure-C++17 Pathfinder, L-BFGS optimization, Laplace approximation, PSIS, Multinomial NUTS HMC, adaptation, and simplex constraint utilities adapted into TVB's native inference headers (`tvb_stan_model.hpp`, `tvb_stan_pathfinder.hpp`, `tvb_stan_laplace.hpp`, `tvb_stan_nuts.hpp`, and stick-breaking/bijector helpers in `tvb_optim.hpp`).

TVB (`tvb-library`) as a whole is distributed under the **GNU General Public License v3.0 or later (GPL-3.0-or-later)**. The BSD-3-Clause Stan algorithms below are permissively licensed and fully compatible with inclusion in GPL-3.0-or-later software.

---

## Upstream Provenance

### 1. Stan Core (`stan-dev/stan`)
- **Upstream Repository:** `https://github.com/stan-dev/stan`
- **Pinned Commit SHA:** `47650404af04e61f8b6848c6a272062215c77667`
- **Source Paths Referenced:**
  - `src/stan/optimization/lbfgs_update.hpp`, `bfgs_linesearch.hpp`, `bfgs.hpp`
  - `src/stan/services/pathfinder/psis.hpp`, `single.hpp`, `multi.hpp`
  - `src/stan/services/optimize/laplace_sample.hpp`
  - `src/stan/mcmc/hmc/base_hmc.hpp`, `hamiltonians/base_hamiltonian.hpp`, `hamiltonians/{unit,diag,dense}_e_metric.hpp`, `integrators/expl_leapfrog.hpp`, `nuts/base_nuts.hpp`
  - `src/stan/mcmc/stepsize_adaptation.hpp`, `windowed_adaptation.hpp`, `var_adaptation.hpp`, `covar_adaptation.hpp`
  - `src/stan/services/util/initialize.hpp`
- **License:** BSD-3-Clause

### 2. Stan Math (`stan-dev/math`)
- **Upstream Repository:** `https://github.com/stan-dev/math`
- **Pinned Commit SHA:** `5263acd3a072d5a838ce842d969fa9afdf49b9d9`
- **Source Paths Referenced:**
  - `stan/math/prim/fun/welford_var_estimator.hpp`, `welford_covar_estimator.hpp`
  - `stan/math/prim/constraint/simplex_{constrain,free}.hpp`
  - `stan/math/rev/functor/finite_diff_hessian_auto.hpp`
- **License:** BSD-3-Clause

### 3. CmdStan (`stan-dev/cmdstan`)
- **Upstream Repository:** `https://github.com/stan-dev/cmdstan`
- **Pinned Commit SHA:** `1648c2424558e73498bfbe0c626c65dc1b6febac`
- **Source Paths Referenced:**
  - `src/cmdstan/diagnose.cpp` (E-BFMI and HMC diagnostic definitions)
  - `src/cmdstan/arguments/arg_{adapt,lbfgs,nuts,pathfinder}.hpp` (default algorithm hyperparameters)
- **License:** BSD-3-Clause

---

## Upstream BSD-3-Clause License Notice

```text
BSD 3-Clause License

Copyright (c) 2011--2020, Stan Developers and their Assignees (stan-dev/stan, stan-dev/math)
Copyright (c) 2014, Stan (stan-dev/cmdstan)
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice, this
  list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its contributors may
  be used to endorse or promote products derived from this software without
  specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

## Adaptations Made for TVB Pure-C++17 Embedding

- Zero external C++ library dependencies (`Eigen`, `Boost`, `oneTBB`, `SUNDIALS`, and `stan::math::var` are not vendored or required).
- Dense matrix factorizations (`llt_cholesky`, `llt_cholesky_regularized`, `trsv_lower`, `trsv_upper`, `householder_qr_thin`, `symmetric_jacobi_eigen_desc`, `gemm_*`) use `tvb::cde::linalg` (`src/tvb_linalg.hpp`).
- Random number generation uses TVB's deterministic counter-based `Philox4x32-10` stream (`tvb_rng.hpp`).
- Parallel Pathfinder path execution, Laplace multi-start/Hessian/draw evaluation, and NUTS chains use TVB's `parallel_for_index` worker pool (`tvb_infer.hpp`) with WASM32 single-thread fallback.
- Parallel Pathfinder path execution and multi-chain NUTS execution use C++17 `std::thread` pools (single-threaded fallback under Emscripten/WASM32) and cooperative cancellation flags.
- Target log-posterior and gradient evaluations bind directly to TVB's reverse-mode `AdjointRunner` (`CppFitPosterior`) and forward-mode `tvb::ad::Dual<double, K>` (`DualPosteriorAdapter`), eliminating Python GIL overhead.
