#!/usr/bin/env bash
# -*- coding: utf-8 -*-
#
# Reproducible Emscripten build script for the standalone TVB WASM dynamics
# engine (`tvb_dyn_core.wasm` + `tvb_dyn_core.mjs` + `wasm_manifest.json`).
#
# Usage:
#   ./build_dyn_wasm.sh                 # Generate fresh dfungen outputs, compile WASM & write wasm_manifest.json
#   ./build_dyn_wasm.sh --check         # Verify wasm_manifest.json (no emcc required)
#   ./build_dyn_wasm.sh --reuse-gen     # Opt-in: reuse existing _tvb_gen or build/*/_tvb_gen outputs
#   ./build_dyn_wasm.sh --gen-dir PATH  # Opt-in: use pre-generated dfungen outputs from PATH
#   ./build_dyn_wasm.sh --regen         # Explicit alias for default fresh dfungen generation

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHASE_PLANE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
TVB_LIB_DIR="$(cd "$PHASE_PLANE_DIR/../../../.." && pwd)"
CPP_DIR="$TVB_LIB_DIR/tvb/simulator/backend/cpp"
CPP_ENGINE_DIR="$TVB_LIB_DIR/cpp"
AUTO_DIR="$CPP_ENGINE_DIR/third_party/auto2000"
STATIC_DIR="$PHASE_PLANE_DIR/static"
PYTHON_BIN="${PYTHON:-python3}"

CHECK_ONLY=0
REUSE_GEN=0
GEN_DIR_ARG=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check) CHECK_ONLY=1; shift ;;
    --reuse-gen) REUSE_GEN=1; shift ;;
    --regen) REUSE_GEN=0; GEN_DIR_ARG=""; shift ;;
    --gen-dir)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "Missing path for --gen-dir" >&2
        exit 2
      fi
      GEN_DIR_ARG="$2"
      shift 2
      ;;
    --gen-dir=*)
      GEN_DIR_ARG="${1#--gen-dir=}"
      if [[ -z "$GEN_DIR_ARG" ]]; then
        echo "Missing path for --gen-dir=" >&2
        exit 2
      fi
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--check] [--reuse-gen] [--regen] [--gen-dir PATH]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  exec "$PYTHON_BIN" "$SCRIPT_DIR/wasm_manifest.py" \
    --tvb-library "$TVB_LIB_DIR" \
    --static-dir "$STATIC_DIR" \
    --check
fi

# ---------------------------------------------------------------------------
# Locate Emscripten toolchain (EMCC override -> PATH -> micromamba env)
# ---------------------------------------------------------------------------
EMCC_CMD=()
EMXX_CMD=()
if [[ -n "${EMCC:-}" ]]; then
  read -r -a EMCC_CMD <<< "$EMCC"
  if [[ -n "${EMXX:-}" ]]; then
    read -r -a EMXX_CMD <<< "$EMXX"
  else
    EMXX_CMD=()
    for tok in "${EMCC_CMD[@]}"; do
      if [[ "$tok" == "emcc" || "$tok" == */emcc ]]; then
        EMXX_CMD+=("${tok%emcc}em++")
      else
        EMXX_CMD+=("$tok")
      fi
    done
  fi
elif command -v emcc >/dev/null 2>&1 && command -v em++ >/dev/null 2>&1; then
  EMCC_CMD=(emcc)
  EMXX_CMD=(em++)
elif command -v micromamba >/dev/null 2>&1; then
  MAMBA_ENV="${TVB_EMCC_ENV:-auto07p-build}"
  EMCC_CMD=(micromamba run -n "$MAMBA_ENV" emcc)
  EMXX_CMD=(micromamba run -n "$MAMBA_ENV" em++)
else
  echo "ERROR: Could not find emcc/em++ on PATH or via micromamba." >&2
  echo "       Set EMCC=... or install Emscripten (e.g. micromamba env 'auto07p-build')." >&2
  exit 1
fi

EMCC_VERSION="$("${EMCC_CMD[@]}" --version 2>/dev/null | head -n 1 || true)"
if [[ -z "$EMCC_VERSION" ]]; then
  echo "ERROR: Failed to invoke Emscripten compiler: ${EMCC_CMD[*]}" >&2
  exit 1
fi
echo "Using Emscripten: $EMCC_VERSION"

# ---------------------------------------------------------------------------
# Prepare temporary build directory (auto-cleaned on exit)
# ---------------------------------------------------------------------------
BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/tvb_dyn_wasm.XXXXXX")"
trap 'rm -rf "$BUILD_DIR"' EXIT

# ---------------------------------------------------------------------------
# Generate fresh dfungen outputs into $BUILD_DIR/gen by default so we never
# stamp a valid manifest onto stale _tvb_gen artifacts (--reuse-gen is opt-in)
# ---------------------------------------------------------------------------
GEN_DIR=""
if [[ -n "$GEN_DIR_ARG" ]]; then
  if [[ -s "$GEN_DIR_ARG/models_kernels_gen.hpp" ]] && \
     [[ -s "$GEN_DIR_ARG/models_meta_gen.cpp" ]]; then
    GEN_DIR="$GEN_DIR_ARG"
    echo "Using dfungen outputs from $GEN_DIR (--gen-dir)"
  else
    echo "ERROR: --gen-dir '$GEN_DIR_ARG' missing models_kernels_gen.hpp or models_meta_gen.cpp" >&2
    exit 1
  fi
elif [[ "$REUSE_GEN" -eq 1 ]]; then
  for cand in "$TVB_LIB_DIR/_tvb_gen" "$TVB_LIB_DIR"/build/*/_tvb_gen; do
    if [[ -d "$cand" ]] && \
       [[ -s "$cand/models_kernels_gen.hpp" ]] && \
       [[ -s "$cand/models_meta_gen.cpp" ]]; then
      GEN_DIR="$cand"
      echo "Reusing existing dfungen outputs in $GEN_DIR (--reuse-gen)"
      break
    fi
  done
fi

if [[ -z "$GEN_DIR" ]]; then
  GEN_DIR="$BUILD_DIR/gen"
  mkdir -p "$GEN_DIR"
  echo "Generating fresh model kernels & metadata via dfungen.py..."
  PYTHONPATH="$TVB_LIB_DIR${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON_BIN" "$CPP_DIR/dfungen.py" \
      --emit "$GEN_DIR/models_gen.cpp" \
      --meta "$GEN_DIR/models_gen.json" \
      --emit-kernels "$GEN_DIR/models_kernels_gen.hpp" \
      --emit-meta-cpp "$GEN_DIR/models_meta_gen.cpp" \
      --entry-name tvb_builtin_dfun \
      --strict \
      --only-supported \
      --hermetic
fi

# ---------------------------------------------------------------------------
# Compile the 25 hardened vendored AUTO2000 C sources (without STATIC_ALLOC)
# ---------------------------------------------------------------------------
AUTO2000_C_FILES=(
  "$AUTO_DIR/auto.c"
  "$AUTO_DIR/auto2000_runtime.c"
  "$AUTO_DIR/autlib1.c"
  "$AUTO_DIR/autlib2.c"
  "$AUTO_DIR/autlib3.c"
  "$AUTO_DIR/autlib4.c"
  "$AUTO_DIR/autlib5.c"
  "$AUTO_DIR/conpar.c"
  "$AUTO_DIR/dmatrix.c"
  "$AUTO_DIR/eispack.c"
  "$AUTO_DIR/reduce.c"
  "$AUTO_DIR/setubv.c"
  "$AUTO_DIR/libf2c/cabs.c"
  "$AUTO_DIR/libf2c/d_imag.c"
  "$AUTO_DIR/libf2c/d_lg10.c"
  "$AUTO_DIR/libf2c/d_sign.c"
  "$AUTO_DIR/libf2c/i_dnnt.c"
  "$AUTO_DIR/libf2c/i_nint.c"
  "$AUTO_DIR/libf2c/pow_dd.c"
  "$AUTO_DIR/libf2c/pow_di.c"
  "$AUTO_DIR/libf2c/pow_ii.c"
  "$AUTO_DIR/libf2c/r_lg10.c"
  "$AUTO_DIR/libf2c/z_abs.c"
  "$AUTO_DIR/libf2c/z_exp.c"
  "$AUTO_DIR/libf2c/z_log.c"
)

OBJ_DIR="$BUILD_DIR/obj"
mkdir -p "$OBJ_DIR" "$STATIC_DIR"

# Use native WASM exceptions + WASM setjmp/longjmp for zero-overhead try/catch
# inside AUTO2000 callbacks (supported in Chrome 95+, Firefox 100+, Safari 15.2+, Node 18+).
EH_FLAGS=(-fwasm-exceptions -sSUPPORT_LONGJMP=wasm)

echo "Compiling ${#AUTO2000_C_FILES[@]} AUTO2000 C files..."
(
  cd "$OBJ_DIR"
  "${EMCC_CMD[@]}" -c -O2 -std=c11 -ffp-contract=off -w \
    "${EH_FLAGS[@]}" \
    -I"$AUTO_DIR/include" \
    "${AUTO2000_C_FILES[@]}"
)

echo "Compiling models_meta_gen.cpp & tvb_dyn_wasm_bridge.cpp and linking WASM..."
EXPORTED_FUNCTIONS=(
  _malloc
  _free
  _tvb_dyn_free_str
  _tvb_dyn_list_models_json
  _tvb_dyn_set_neural_ode_json
  _tvb_dyn_eval_f
  _tvb_dyn_vector_field_2d
  _tvb_dyn_nullclines_2d
  _tvb_dyn_integrate
  _tvb_dyn_find_equilibria_json
  _tvb_dyn_find_fixed_points_2d_json
  _tvb_dyn_continue_node_json
  _tvb_dyn_continue_custom_json
)
EXPORTED_FUNCTIONS_CSV="$(IFS=,; echo "${EXPORTED_FUNCTIONS[*]}")"

"${EMXX_CMD[@]}" -O2 -std=c++17 -ffp-contract=off \
  "${EH_FLAGS[@]}" \
  -DTVB_HAVE_BUILTIN_GEN=1 \
  -DTVB_HAVE_GEN_KERNELS_HPP=1 \
  -I"$GEN_DIR" \
  -I"$CPP_ENGINE_DIR/include" \
  -I"$AUTO_DIR/include" \
  -sMODULARIZE=1 \
  -sEXPORT_ES6=1 \
  -sENVIRONMENT=web,worker,node \
  -sEXIT_RUNTIME=0 \
  -sALLOW_MEMORY_GROWTH=1 \
  -sSTACK_SIZE=2MB \
  "-sEXPORTED_FUNCTIONS=$EXPORTED_FUNCTIONS_CSV" \
  -sEXPORTED_RUNTIME_METHODS=HEAPF64,HEAP32,UTF8ToString,stringToUTF8,lengthBytesUTF8 \
  "$OBJ_DIR"/*.o \
  "$GEN_DIR/models_meta_gen.cpp" \
  "$CPP_ENGINE_DIR/src/expr_vm.cpp" \
  "$CPP_ENGINE_DIR/src/tvb_dyn_wasm_bridge.cpp" \
  -o "$STATIC_DIR/tvb_dyn_core.mjs"

echo "Generating wasm_manifest.json..."
"$PYTHON_BIN" "$SCRIPT_DIR/wasm_manifest.py" \
  --tvb-library "$TVB_LIB_DIR" \
  --static-dir "$STATIC_DIR" \
  --generate \
  --emcc-version "$EMCC_VERSION"

echo "Build complete:"
ls -lh "$STATIC_DIR/tvb_dyn_core.wasm" "$STATIC_DIR/tvb_dyn_core.mjs" "$STATIC_DIR/wasm_manifest.json"
