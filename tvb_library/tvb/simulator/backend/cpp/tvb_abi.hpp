#pragma once
// Forwarding shim: canonical pure-C++17 header now lives under cpp/include/tvb/core/.
#include "../../../../cpp/include/tvb/core/tvb_abi.hpp"

#ifndef TVB_GEN_ENTRY_DEFINED
#define TVB_GEN_ENTRY_DEFINED
extern "C" {
struct tvb_gen_entry {
  const char *name;
  int mid;
  int n_parm;
  int n_cvar;
  int n_svar;
  const char *const *parm_names;
  const char *signature;
};
}
#endif

#ifdef TVB_HAVE_BUILTIN_GEN
extern "C" {
int tvb_builtin_dfun(int model_id, float *dx, const float *x, int node,
                     int mode, int n_node, int n_modes, const float *c,
                     const float *p, int n_parm, int Wn);
int tvb_builtin_count(void);
const tvb_gen_entry *tvb_builtin_entry(int idx);
}
#endif
