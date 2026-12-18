/*
 * auto2000_runtime.h
 *
 * Hardened in-process runtime support for vendored AUTO2000 C core:
 *   - setjmp/longjmp error trap (replaces process-killing exit() calls)
 *   - Callback dispatch table (replaces link-time global func/stpnt/bcnd/icnd/fopt/pvls)
 *   - Null-safe diagnostic fprintf (eliminates fort.9 CWD file creation)
 *   - Deterministic global/static state reset for repeated multi-dimension runs
 *
 * Compatible with C11, C++17+, GCC, Clang, Emscripten (WASM), and Windows MSVC.
 */

#ifndef AUTO2000_RUNTIME_H
#define AUTO2000_RUNTIME_H

#include <setjmp.h>
#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * Error codes reported via auto2000_trap_abort() / auto2000_last_error_code()
 * ------------------------------------------------------------------------- */
enum Auto2000ErrorCode {
  AUTO2000_OK = 0,
  AUTO2000_ERR_GENERIC = 1,
  AUTO2000_ERR_RESTART_NOT_FOUND = 2,
  AUTO2000_ERR_DIMENSION = 3,
  AUTO2000_ERR_SINGULAR = 4,
  AUTO2000_ERR_INIT = 5,
  AUTO2000_ERR_DOMAIN = 6,
  AUTO2000_ERR_IO = 7,
  AUTO2000_ERR_CALLBACK = 8,
  AUTO2000_ERR_MEMORY = 9
};

/* -------------------------------------------------------------------------
 * setjmp / longjmp error trap
 *
 * Standard-conforming usage (no comma-operator setjmp):
 *   jmp_buf env;
 *   auto2000_trap_push(&env);
 *   if (setjmp(env) == 0) {
 *     AUTO(&data);
 *   } else {
 *     int err = auto2000_last_error_code();
 *     const char *msg = auto2000_last_error();
 *     ...
 *   }
 *   auto2000_trap_leave();
 *
 * Nested traps are supported up to depth 8.
 * ------------------------------------------------------------------------- */
void auto2000_trap_push(jmp_buf *env);
void auto2000_trap_leave(void);
int  auto2000_trap_is_armed(void);
void auto2000_trap_abort(int code, const char *msg);
const char *auto2000_last_error(void);
int  auto2000_last_error_code(void);
void auto2000_clear_error(void);

/* -------------------------------------------------------------------------
 * Scoped heap allocation tracker (frees transient AUTO2000 scratch buffers
 * leaked by setjmp/longjmp aborts with zero double-frees)
 * ------------------------------------------------------------------------- */
void  auto2000_alloc_track_begin(void);
void  auto2000_alloc_track_end(void);
void *auto2000_malloc(size_t size);
void *auto2000_realloc(void *ptr, size_t size);
void  auto2000_free(void *ptr);

/* -------------------------------------------------------------------------
 * Null-safe fprintf wrapper (no-op when fp == NULL; prevents fort.9 writes)
 * ------------------------------------------------------------------------- */
int auto2000_fprintf(FILE *fp, const char *fmt, ...);

/* -------------------------------------------------------------------------
 * Problem callback table (with opaque user_data)
 *
 * Indexing & contract for Auto2000FuncCb when iap.jac == 1 (analytic Jacobian):
 *   AUTO2000 calls funi() -> func() with ijac in {0, 1, 2}:
 *     - ijac == 0: compute f[0..ndim-1] only (dfdu and dfdp may be NULL).
 *     - ijac == 1: compute f[0..ndim-1] and dfdu (dfdp may be NULL).
 *     - ijac == 2: compute f[0..ndim-1], dfdu, and dfdp.
 *
 *   Memory layout (Fortran column-major, leading dimension = ndim):
 *     - dfdu: length ndim * ndim
 *             dfdu[i + j * ndim] = df_i / du_j
 *             (row i = equation index 0..ndim-1, col j = state index 0..ndim-1)
 *     - dfdp: length ndim * NPARX
 *             dfdp[i + k * ndim] = df_i / dpar_k
 *             (row i = equation index 0..ndim-1, col k = 0-based parameter index
 *              in par[0..NPARX-1]; must at minimum populate all active columns
 *              k = icp[m] for m = 0..nfpr-1)
 *
 *   When iap.jac == 0, AUTO2000 passes ijac == 0 to func() and computes dfdu
 *   and dfdp internally by finite differences.
 * ------------------------------------------------------------------------- */
typedef int (*Auto2000FuncCb)(
    int ndim, const double *u, const int *icp, const double *par,
    int ijac, double *f, double *dfdu, double *dfdp, void *user_data);

typedef int (*Auto2000StpntCb)(
    int ndim, double t, double *u, double *par, void *user_data);

typedef int (*Auto2000BcndCb)(
    int ndim, const double *par, const int *icp, int nbc,
    const double *u0, const double *u1, int ijac,
    double *fb, double *dbc, void *user_data);

typedef int (*Auto2000IcndCb)(
    int ndim, const double *par, const int *icp, int nint,
    const double *u, const double *uold, const double *udot,
    const double *upold, int ijac, double *fi, double *dint,
    void *user_data);

typedef int (*Auto2000FoptCb)(
    int ndim, const double *u, const int *icp, const double *par,
    int ijac, double *fs, double *dfdu, double *dfdp, void *user_data);

typedef int (*Auto2000PvlsCb)(
    int ndim, const void *u, double *par, void *user_data);

typedef struct Auto2000Callbacks {
  Auto2000FuncCb  func;
  Auto2000StpntCb stpnt;
  Auto2000BcndCb  bcnd;
  Auto2000IcndCb  icnd;
  Auto2000FoptCb  fopt;
  Auto2000PvlsCb  pvls;
  void           *user_data;
} Auto2000Callbacks;

void auto2000_set_callbacks(const Auto2000Callbacks *cbs);
void auto2000_get_callbacks(Auto2000Callbacks *out_cbs);
void auto2000_clear_callbacks(void);

/* -------------------------------------------------------------------------
 * Global/static state reset between continuation runs
 *
 * Frees all persistent scratch allocations (autlib1 global_rotations,
 * autlib2 main_auto_storage, autlib5 HomCont caches) and resets all
 * file-scope/function-scope mutable statics to initial zero/NULL state.
 * Does NOT clear registered callbacks or the last error message.
 * ------------------------------------------------------------------------- */
void auto2000_reset_globals(void);

/* Internal per-TU reset hooks called by auto2000_reset_globals() */
void auto2000_auto_reset_globals(void);
void auto2000_autlib1_reset_globals(void);
void auto2000_autlib2_reset_globals(void);
void auto2000_autlib5_reset_globals(void);

#ifdef __cplusplus
}
#endif

#endif /* AUTO2000_RUNTIME_H */
