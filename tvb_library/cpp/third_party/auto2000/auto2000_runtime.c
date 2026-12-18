/*
 * auto2000_runtime.c
 *
 * Hardened in-process runtime support for vendored AUTO2000 C core.
 */

#include "auto_f2c.h"
#include "auto_c.h"
#include "auto2000_runtime.h"

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(integer) == sizeof(int),
               "AUTO2000 integer typedef must match C int size");

#define AUTO2000_TRAP_STACK_MAX 8
#define AUTO2000_ERR_BUF_SIZE 512

/* -------------------------------------------------------------------------
 * Open-addressing pointer set for leak-free longjmp cleanup
 * ------------------------------------------------------------------------- */
#define AUTO2000_ALLOC_TOMBSTONE ((void *)(uintptr_t)1)

static AUTO2000_TLS void **g_alloc_table = NULL;
static AUTO2000_TLS size_t g_alloc_cap = 0;
static AUTO2000_TLS size_t g_alloc_count = 0;
static AUTO2000_TLS size_t g_alloc_tombstones = 0;
static AUTO2000_TLS int    g_alloc_track_depth = 0;

static size_t auto2000_ptr_hash(const void *ptr) {
  uint64_t x = (uint64_t)(uintptr_t)ptr;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return (size_t)x;
}

static void auto2000_alloc_rehash(size_t new_cap) {
  void **new_tab = (void **)calloc(new_cap, sizeof(void *));
  if (new_tab == NULL) {
    return;
  }
  size_t mask = new_cap - 1u;
  if (g_alloc_table != NULL) {
    for (size_t i = 0; i < g_alloc_cap; ++i) {
      void *p = g_alloc_table[i];
      if (p != NULL && p != AUTO2000_ALLOC_TOMBSTONE) {
        size_t idx = auto2000_ptr_hash(p) & mask;
        while (new_tab[idx] != NULL) {
          idx = (idx + 1u) & mask;
        }
        new_tab[idx] = p;
      }
    }
    free(g_alloc_table);
  }
  g_alloc_table = new_tab;
  g_alloc_cap = new_cap;
  g_alloc_tombstones = 0;
}

static void auto2000_alloc_track_insert(void *ptr) {
  if (ptr == NULL || g_alloc_track_depth <= 0) {
    return;
  }
  if (g_alloc_cap == 0) {
    auto2000_alloc_rehash(256u);
  } else if ((g_alloc_count + g_alloc_tombstones + 1u) * 10u >=
             g_alloc_cap * 6u) {
    size_t target = (g_alloc_count * 2u >= g_alloc_cap) ? (g_alloc_cap * 2u)
                                                        : g_alloc_cap;
    auto2000_alloc_rehash(target);
  }
  if (g_alloc_table == NULL || g_alloc_cap == 0) {
    return;
  }
  size_t mask = g_alloc_cap - 1u;
  size_t idx = auto2000_ptr_hash(ptr) & mask;
  size_t first_tomb = g_alloc_cap;
  for (size_t probe = 0; probe < g_alloc_cap; ++probe) {
    void *cur = g_alloc_table[idx];
    if (cur == NULL) {
      if (first_tomb < g_alloc_cap) {
        g_alloc_table[first_tomb] = ptr;
        --g_alloc_tombstones;
      } else {
        g_alloc_table[idx] = ptr;
      }
      ++g_alloc_count;
      return;
    }
    if (cur == ptr) {
      return;
    }
    if (cur == AUTO2000_ALLOC_TOMBSTONE && first_tomb == g_alloc_cap) {
      first_tomb = idx;
    }
    idx = (idx + 1u) & mask;
  }
  if (first_tomb < g_alloc_cap) {
    g_alloc_table[first_tomb] = ptr;
    --g_alloc_tombstones;
    ++g_alloc_count;
    return;
  }
  auto2000_trap_abort(AUTO2000_ERR_MEMORY,
                      "AUTO2000 allocator tracking table exhausted");
}

static void auto2000_alloc_track_remove(void *ptr) {
  if (ptr == NULL || g_alloc_table == NULL || g_alloc_cap == 0) {
    return;
  }
  size_t mask = g_alloc_cap - 1u;
  size_t idx = auto2000_ptr_hash(ptr) & mask;
  for (size_t probe = 0; probe < g_alloc_cap; ++probe) {
    void *cur = g_alloc_table[idx];
    if (cur == NULL) {
      return;
    }
    if (cur == ptr) {
      g_alloc_table[idx] = AUTO2000_ALLOC_TOMBSTONE;
      if (g_alloc_count > 0) --g_alloc_count;
      ++g_alloc_tombstones;
      return;
    }
    idx = (idx + 1u) & mask;
  }
}

void auto2000_alloc_track_begin(void) {
  ++g_alloc_track_depth;
}

void auto2000_alloc_track_end(void) {
  if (g_alloc_track_depth > 0) {
    --g_alloc_track_depth;
  }
  if (g_alloc_track_depth == 0) {
    if (g_alloc_table != NULL) {
      for (size_t i = 0; i < g_alloc_cap; ++i) {
        void *p = g_alloc_table[i];
        if (p != NULL && p != AUTO2000_ALLOC_TOMBSTONE) {
          free(p);
        }
      }
      free(g_alloc_table);
      g_alloc_table = NULL;
    }
    g_alloc_cap = 0;
    g_alloc_count = 0;
    g_alloc_tombstones = 0;
  }
}

void *auto2000_malloc(size_t size) {
  void *p = malloc(size > 0u ? size : 1u);
  if (p != NULL && g_alloc_track_depth > 0) {
    auto2000_alloc_track_insert(p);
  }
  return p;
}

void *auto2000_realloc(void *ptr, size_t size) {
  if (ptr == NULL) {
    return auto2000_malloc(size);
  }
  if (size == 0u) {
    auto2000_free(ptr);
    return NULL;
  }
  void *np = realloc(ptr, size);
  if (np != NULL && g_alloc_track_depth > 0 && np != ptr) {
    auto2000_alloc_track_remove(ptr);
    auto2000_alloc_track_insert(np);
  }
  return np;
}

void auto2000_free(void *ptr) {
  if (ptr == NULL) {
    return;
  }
  if (g_alloc_table != NULL) {
    auto2000_alloc_track_remove(ptr);
  }
  free(ptr);
}

static AUTO2000_TLS jmp_buf *g_trap_stack[AUTO2000_TRAP_STACK_MAX];
static AUTO2000_TLS int g_trap_tripped[AUTO2000_TRAP_STACK_MAX];
static AUTO2000_TLS int g_trap_depth = 0;

static AUTO2000_TLS int g_last_error_code = AUTO2000_OK;
static AUTO2000_TLS char g_last_error_msg[AUTO2000_ERR_BUF_SIZE] = "";

static AUTO2000_TLS Auto2000Callbacks g_callbacks = {
    NULL, NULL, NULL, NULL, NULL, NULL, NULL
};

void auto2000_trap_push(jmp_buf *env) {
  if (env == NULL) {
    return;
  }
  if (g_trap_depth >= AUTO2000_TRAP_STACK_MAX) {
    /* Should never happen in normal usage; overwrite top safely. */
    g_trap_stack[AUTO2000_TRAP_STACK_MAX - 1] = env;
    g_trap_tripped[AUTO2000_TRAP_STACK_MAX - 1] = 0;
    return;
  }
  g_trap_stack[g_trap_depth] = env;
  g_trap_tripped[g_trap_depth] = 0;
  g_trap_depth++;
}

void auto2000_trap_leave(void) {
  if (g_trap_depth > 0) {
    g_trap_depth--;
    g_trap_stack[g_trap_depth] = NULL;
    g_trap_tripped[g_trap_depth] = 0;
  }
}

int auto2000_trap_is_armed(void) {
  int k;
  for (k = g_trap_depth - 1; k >= 0; --k) {
    if (g_trap_stack[k] != NULL && !g_trap_tripped[k]) {
      return 1;
    }
  }
  return 0;
}

void auto2000_clear_error(void) {
  g_last_error_code = AUTO2000_OK;
  g_last_error_msg[0] = '\0';
}

const char *auto2000_last_error(void) {
  return g_last_error_msg;
}

int auto2000_last_error_code(void) {
  return g_last_error_code;
}

void auto2000_trap_abort(int code, const char *msg) {
  int nonzero_code = (code != 0) ? code : AUTO2000_ERR_GENERIC;
  int k;

  g_last_error_code = nonzero_code;
  if (msg != NULL) {
    size_t len = strlen(msg);
    if (len >= AUTO2000_ERR_BUF_SIZE) {
      len = AUTO2000_ERR_BUF_SIZE - 1;
    }
    memcpy(g_last_error_msg, msg, len);
    g_last_error_msg[len] = '\0';
  } else {
    g_last_error_msg[0] = '\0';
  }

  for (k = g_trap_depth - 1; k >= 0; --k) {
    if (g_trap_stack[k] != NULL && !g_trap_tripped[k]) {
      jmp_buf *target = g_trap_stack[k];
      g_trap_tripped[k] = 1;
      g_trap_depth = k + 1;
      longjmp(*target, nonzero_code);
    }
  }

  /* Fallback ONLY if no trap is armed. */
  if (g_last_error_msg[0] != '\0') {
    fprintf(stderr, "AUTO2000 fatal error (%d): %s\n", nonzero_code, g_last_error_msg);
  }
  exit(nonzero_code);
}

int auto2000_fprintf(FILE *fp, const char *fmt, ...) {
  va_list ap;
  int rc;
  if (fp == NULL || fmt == NULL) {
    return 0;
  }
  va_start(ap, fmt);
  rc = vfprintf(fp, fmt, ap);
  va_end(ap);
  return rc;
}

void auto2000_set_callbacks(const Auto2000Callbacks *cbs) {
  if (cbs == NULL) {
    auto2000_clear_callbacks();
    return;
  }
  g_callbacks = *cbs;
}

void auto2000_get_callbacks(Auto2000Callbacks *out_cbs) {
  if (out_cbs != NULL) {
    *out_cbs = g_callbacks;
  }
}

void auto2000_clear_callbacks(void) {
  memset(&g_callbacks, 0, sizeof(g_callbacks));
}

void auto2000_reset_globals(void) {
  auto2000_auto_reset_globals();
  auto2000_autlib1_reset_globals();
  auto2000_autlib2_reset_globals();
  auto2000_autlib5_reset_globals();
}

/* -------------------------------------------------------------------------
 * Standard AUTO2000 problem hooks routed through g_callbacks
 * ------------------------------------------------------------------------- */
int func(integer ndim, const doublereal *u, const integer *icp,
         const doublereal *par, integer ijac,
         doublereal *f, doublereal *dfdu, doublereal *dfdp) {
  if (g_callbacks.func == NULL) {
    auto2000_trap_abort(AUTO2000_ERR_CALLBACK,
                        "AUTO2000 func callback is not registered");
  }
  return g_callbacks.func((int)ndim, (const double *)u, (const int *)icp,
                          (const double *)par, (int)ijac,
                          (double *)f, (double *)dfdu, (double *)dfdp,
                          g_callbacks.user_data);
}

int stpnt(integer ndim, doublereal t, doublereal *u, doublereal *par) {
  if (g_callbacks.stpnt == NULL) {
    return 0;
  }
  return g_callbacks.stpnt((int)ndim, (double)t, (double *)u, (double *)par,
                           g_callbacks.user_data);
}

int bcnd(integer ndim, const doublereal *par, const integer *icp,
         integer nbc, const doublereal *u0, const doublereal *u1,
         integer ijac, doublereal *fb, doublereal *dbc) {
  if (g_callbacks.bcnd == NULL) {
    return 0;
  }
  return g_callbacks.bcnd((int)ndim, (const double *)par, (const int *)icp,
                          (int)nbc, (const double *)u0, (const double *)u1,
                          (int)ijac, (double *)fb, (double *)dbc,
                          g_callbacks.user_data);
}

int icnd(integer ndim, const doublereal *par, const integer *icp,
         integer nint, const doublereal *u, const doublereal *uold,
         const doublereal *udot, const doublereal *upold, integer ijac,
         doublereal *fi, doublereal *dint) {
  if (g_callbacks.icnd == NULL) {
    return 0;
  }
  return g_callbacks.icnd((int)ndim, (const double *)par, (const int *)icp,
                          (int)nint, (const double *)u, (const double *)uold,
                          (const double *)udot, (const double *)upold,
                          (int)ijac, (double *)fi, (double *)dint,
                          g_callbacks.user_data);
}

int fopt(integer ndim, const doublereal *u, const integer *icp,
         const doublereal *par, integer ijac,
         doublereal *fs, doublereal *dfdu, doublereal *dfdp) {
  if (g_callbacks.fopt == NULL) {
    return 0;
  }
  return g_callbacks.fopt((int)ndim, (const double *)u, (const int *)icp,
                          (const double *)par, (int)ijac,
                          (double *)fs, (double *)dfdu, (double *)dfdp,
                          g_callbacks.user_data);
}

int pvls(integer ndim, const void *u, doublereal *par) {
  if (g_callbacks.pvls == NULL) {
    return 0;
  }
  return g_callbacks.pvls((int)ndim, u, (double *)par, g_callbacks.user_data);
}
