# Third-Party Licenses — Vendored AUTO2000 C Core

This directory contains a hardened, pure-C vendored copy of the AUTO2000 continuation and bifurcation engine, suitable for in-process embedding in native C/C++ (Linux, macOS, Windows MSVC) and WebAssembly (Emscripten).

## Upstream Provenance & Licenses

### 1. AUTO2000 C Core (from PyDSTool `PyCont/auto/src`)
- **Upstream Repository:** `https://github.com/robclewley/pydstool`
- **Pinned Commit SHA:** `939e3abc9dd1f180d35152bacbde57e24c85ff26`
- **Source Path:** `PyDSTool/PyCont/auto/src/`
- **Files:** `auto.c`, `autlib1.c`, `autlib2.c`, `autlib3.c`, `autlib4.c`, `autlib5.c`, `conpar.c`, `eispack.c`, `reduce.c`, `setubv.c`, `include/auto_c.h`, `include/auto_f2c.h`, `include/auto_mpi.h`, `include/auto_types.h`
- **License:** **BSD-3-Clause** (PyDSTool, Copyright (C) 2007–2014, Robert Clewley) + original **AUTO2000 permissive license** (E. J. Doedel, A. R. Champneys, T. F. Fairgrieve, Yu. A. Kuznetsov, B. Sandstede, X. Wang).

### 2. Matrix Allocation Utilities (`dmatrix.c`)
- **Origin:** Cornell University Center of Applied Mathematics (DsTool), adapted for AUTO2000 by Bart Oldeman (2001).
- **License:** Permissive Cornell DsTool license (full notice preserved verbatim at the top of `dmatrix.c`).

### 3. Minimal `libf2c` Math Helpers (`libf2c/*.c`)
- **Files:** `cabs.c`, `d_imag.c`, `d_lg10.c`, `d_sign.c`, `i_dnnt.c`, `i_nint.c`, `pow_dd.c`, `pow_di.c`, `pow_ii.c`, `r_lg10.c`, `z_abs.c`, `z_exp.c`, `z_log.c`
- **License:** Permissive AT&T / Bell Labs / Lucent `libf2c` license (from Netlib `f2c`, vendored in PyDSTool `PyCont/auto/src/libf2c`).

### 4. License Hygiene
- All upstream permissive copyright and license headers are preserved intact.
- Zero GPL/LGPL source files or headers are included in this directory.
- `auto2000_runtime.c` and `include/auto2000_runtime.h` are original TVB runtime hardening wrappers added for in-process safety.

---

## Summary of Hardening Patches Applied

1. **Non-fatal error trapping (`include/auto2000_runtime.h`, `auto2000_runtime.c`):**
   - Added a nested `setjmp`/`longjmp` trap (`auto2000_trap_enter`, `auto2000_trap_leave`, `auto2000_trap_abort`, `auto2000_last_error`, `auto2000_last_error_code`, `auto2000_clear_error`).
   - Replaced all 17 process-terminating `exit(...)` calls across `auto.c`, `autlib1.c`, `autlib2.c`, `autlib4.c`, `autlib5.c`, `eispack.c`, and `reduce.c` with `auto2000_trap_abort(...)` (falling back to `exit()` only when no trap is armed).
   - Added an internal cleanup trap in `AUTO()` (`auto.c`) so `thu`, `iuz`, `vuz`, and global scratch storage are freed cleanly before propagating an abort to the caller's trap.
   - Replaced `assert(Data->sp)` after `REALLOC(..., Data->num_sp * ...)` in `auto.c` with a safe `num_sp == 0` guard.

2. **Zero CWD file pollution (`fort.9`, `fort.12`):**
   - Removed `fp9 = fopen("fort.9", "w")` in `auto.c`; `fp9` remains `NULL` by default so zero `fort.9` files are ever created in CWD (even in read-only directories or WASM without a writable filesystem).
   - Routed all 172 `fprintf(fp9, ...)` calls across `auto.c`, `autlib1.c`, `autlib2.c`, `autlib4.c`, `autlib5.c` through null-safe `auto2000_fprintf(fp9, ...)`, and guarded `fclose(fp9)`.
   - Guarded `fp12 = fopen("fort.12", "r")` in `autlib5.c` (`inho`, HomCont only) against `NULL` with `auto2000_trap_abort(AUTO2000_ERR_IO, ...)` and fixed `%ld` -> `%d` `fscanf` format specifiers for 32-bit `integer`.

3. **Static/global state hygiene & memory leak fixes:**
   - Added `auto2000_reset_globals()` resetting all persistent global/static state and freeing persistent scratch allocations:
     - `auto.c`: `fp9`, `fp12`, `gData`, `global_*`.
     - `autlib1.c`: `global_rotations.nrtn` / `irtn`, `global_parameters`, `solvae` `last_ntop`.
     - `autlib2.c`: all 19 arrays in `main_auto_storage`, debug call counters.
     - `autlib5.c`: `blhom_1`, `blhmp_1.{ipsi,ifixed,irev}`, `umax`, `vrprev[2]`, `cprevs[2][2]`.
   - Removed `static` from pure local temporaries in `autlib4.c` (`dhhpr`, `dhhap`).
   - Fixed 18 early-return memory leaks in `autlib3.c` (`fnlp`, `fnc2`, `fnhd`, `fnhb`, `fnhw`, `fnpl`, `bcpl`, `icpl`, `fnpd`, `bcpd`, `fntr`, `bctr`, `ictr`, `fnpo`, `icpo`, `fnbl`, `bcni`, `icni`) and 1 double-allocation/double-free bug in `autlib3.c` (`stpnhw`).
   - Fixed early-return leak in `autlib1.c` (`swprc`) and removed dead commented-out `stepbv` allocations (`ups0`, `d1`) that leaked on every BVP step.
   - Fixed `stplbv` stack buffer over-read of `umx[7]` when `ndim > 7`, added `gData->num_u < iap->nmx` bounds guards in `stplae`, `stplbv`, `fnspbv`, and populated `gData->ev` in `fnhbae` for AE stability eigenvalues.
   - Fixed `CleanupSolution` / `CleanupSpecialPoints` to reset `num_u`, `num_sp`, `sp_len`, `sp_ind`, and added missing `return 1;` in `BlankData` / `DefaultData`.

4. **Callback table instead of link-time problem symbols:**
   - Added `Auto2000Callbacks` (with `void *user_data`) and `auto2000_set_callbacks()` / `auto2000_get_callbacks()` / `auto2000_clear_callbacks()` in `auto2000_runtime.{h,c}`, routing `func`, `stpnt`, `bcnd`, `icnd`, `fopt`, `pvls` through the registered table so native C++ and WASM bridges share the same `libauto2000` without symbol collisions.
   - Documented exact Fortran column-major `dfdu` / `dfdp` indexing (`dfdu[i + j * ndim]`, `dfdp[i + k * ndim]`) for `iap.jac == 1`.

5. **Windows MSVC, Emscripten WASM, and C++17 portability:**
   - Guarded `<unistd.h>`, `<sys/time.h>`, `<sys/resource.h>`, `struct timeval`, and `struct rusage` under `#if !defined(_MSC_VER)` and `#ifdef TIME`/`#ifdef USAGE`.
   - Removed unused C99 VLAs (`rlcur0[iap->nfpr]`, `rd1[iap->nfpr]`) in `autlib1.c` (`stepbv`).
   - Fixed implicit-int `static num_calls = 0;` -> `static int num_calls = 0;` in `autlib2.c`.
   - Added `extern "C"` guards to `auto_f2c.h`, `auto_c.h`, `auto2000_runtime.h` and guarded `abs`/`fabs`/`min`/`max` macros in `auto_f2c.h` under `#ifndef __cplusplus`.
   - Changed `#include <auto_f2c.h>` / `#include <auto_c.h>` to quoted includes in `dmatrix.c`.
