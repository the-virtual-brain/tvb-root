cmake_minimum_required(VERSION 3.19...3.26)

# LANGUAGES NONE: no compiler is needed to decide whether this interpreter
# gets the extension at all (the Python < 3.11 guard below may skip it),
# and source installs on older interpreters must not fail for lack of a
# C++ toolchain.  CXX is enabled after the guard, right before nanobind.
project(tvb_library LANGUAGES NONE)

option(TVB_CPP_BUILD_EXTENSION "Build the _cpp C++ extension" ON)
option(TVB_CPP_BUILD_TESTS "Build standalone pure-C++ unit tests via CTest" OFF)
option(TVB_CPP_SANITIZERS "Enable ASan/UBSan on tvb_unit_tests" OFF)

# Gate -march=native behind SKBUILD_STATE: local editable builds optimize for
# the build host CPU by default; wheel/CI/non-editable builds stay portable.
if(SKBUILD_STATE STREQUAL "editable" AND NOT CMAKE_CROSSCOMPILING)
  set(_tvb_native_default ON)
else()
  set(_tvb_native_default OFF)
endif()
option(TVB_CPP_NATIVE_ARCH
  "Optimize _cpp for build host CPU (-march=native)"
  ${_tvb_native_default})
option(TVB_CPP_MULTI_ISA
  "Compile SSE4.2 + AVX2 kernel TUs with runtime dispatch on portable x86_64 builds"
  ON)

# Default macOS deployment target when unset so C++17 std::filesystem / aligned new work.
if(APPLE AND NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET AND NOT DEFINED ENV{MACOSX_DEPLOYMENT_TARGET})
  set(_tvb_osx_arch "${CMAKE_OSX_ARCHITECTURES}")
  if(NOT _tvb_osx_arch)
    set(_tvb_osx_arch "${CMAKE_HOST_SYSTEM_PROCESSOR}")
  endif()
  if(_tvb_osx_arch MATCHES "arm64")
    set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "Minimum macOS deployment version")
  else()
    set(CMAKE_OSX_DEPLOYMENT_TARGET "10.15" CACHE STRING "Minimum macOS deployment version")
  endif()
endif()

# Clean x86_64 target detection (invoked AFTER enable_language(CXX) so
# CMAKE_SIZEOF_VOID_P is populated; excludes 32-bit, Emscripten, and arm64/universal2).
set(_tvb_is_x86_64 OFF)
set(_tvb_use_multi_isa_x86 OFF)
macro(_tvb_detect_x86_64_multi_isa)
  set(_tvb_proc "${CMAKE_SYSTEM_PROCESSOR}")
  if(NOT _tvb_proc)
    set(_tvb_proc "${CMAKE_HOST_SYSTEM_PROCESSOR}")
  endif()
  set(_tvb_is_x86_64 OFF)
  if(NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    if(CMAKE_OSX_ARCHITECTURES)
      list(LENGTH CMAKE_OSX_ARCHITECTURES _tvb_n_osx_arches)
      if(_tvb_n_osx_arches EQUAL 1 AND CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
        set(_tvb_is_x86_64 ON)
      endif()
    elseif(_tvb_proc MATCHES "^(x86_64|AMD64|amd64)$")
      set(_tvb_is_x86_64 ON)
    endif()
  endif()
  set(_tvb_use_multi_isa_x86 OFF)
  if(_tvb_is_x86_64 AND TVB_CPP_MULTI_ISA AND NOT TVB_CPP_NATIVE_ARCH)
    set(_tvb_use_multi_isa_x86 ON)
  endif()
endmacro()

set(_tvb_skip_extension OFF)
if(NOT TVB_CPP_BUILD_EXTENSION)
  message(STATUS "TVB_CPP_BUILD_EXTENSION=OFF: skipping the C++ extension; building the pure-Python package only")
  set(_tvb_skip_extension ON)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT _tvb_skip_extension)
if (NOT SKBUILD)
  message(WARNING "\
  This CMake file is meant to be executed using 'scikit-build'. Running
  it directly will almost certainly not produce the desired result. If
  you are a user trying to install this package, please use the command
  below, which will install all necessary build dependencies, compile
  the package in an isolated environment, and then install it.
  =====================================================================
   $ pip install .
  =====================================================================
  If you are a software developer, and this is your own package, then
  it is usually much more efficient to install the build dependencies
  in your environment once and use the following command that avoids
  a costly creation of a new virtual environment at every compilation:
  =====================================================================
   $ pip install nanobind scikit-build-core[pyproject]
   $ pip install --no-build-isolation -ve .
  =====================================================================
  You may optionally add -Ceditable.rebuild=true to auto-rebuild when
  the package is imported. Otherwise, you need to re-run the above
  after editing C++ files.")
endif()

if(EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
  # WebAssembly/Emscripten (e.g. emscripten-forge): do not run the host-Python
  # < 3.11 guard here; nanobind needs Python::Interpreter and Python::Module,
  # while target Python in emscripten-forge is 3.13 (whose wasm binary cannot be
  # executed directly by CMake's FindPython Interpreter probe on the build host).
  enable_language(C)
  enable_language(CXX)
  find_package(Python 3.8 QUIET COMPONENTS Interpreter Development.Module)
  if(NOT TARGET Python::Module)
    if(NOT Python_INCLUDE_DIR AND PYTHON_INCLUDE_DIRS)
      set(Python_INCLUDE_DIR "${PYTHON_INCLUDE_DIRS}")
    elseif(NOT Python_INCLUDE_DIR AND DEFINED ENV{PREFIX})
      file(GLOB _tvb_py_incs "$ENV{PREFIX}/include/python3.*")
      if(_tvb_py_incs)
        list(GET _tvb_py_incs 0 Python_INCLUDE_DIR)
      endif()
    endif()
    add_library(Python::Module INTERFACE IMPORTED)
    if(Python_INCLUDE_DIR)
      set_target_properties(Python::Module PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${Python_INCLUDE_DIR}")
    endif()
  endif()
  if(NOT TARGET Python::Interpreter)
    add_executable(Python::Interpreter IMPORTED)
    if(Python_EXECUTABLE)
      set_target_properties(Python::Interpreter PROPERTIES
        IMPORTED_LOCATION "${Python_EXECUTABLE}")
    endif()
  endif()
  if(NOT Python_VERSION OR Python_VERSION VERSION_LESS "3.10")
    if(PYTHON_VERSION AND NOT PYTHON_VERSION VERSION_LESS "3.10")
      set(Python_VERSION "${PYTHON_VERSION}")
    else()
      set(Python_VERSION "3.13")
    endif()
  endif()
  if(NOT DEFINED Python_SOABI AND NOT DEFINED SKBUILD_SOABI)
    set(Python_SOABI "cpython-313-wasm32-emscripten")
  endif()
  if(NOT DEFINED Python_SOSABI AND NOT DEFINED SKBUILD_SOSABI)
    set(Python_SOSABI "abi3")
  endif()
  find_package(nanobind CONFIG REQUIRED)

  nanobind_add_module(
    _cpp
    NB_STATIC NOMINSIZE
    tvb/simulator/backend/cpp/src/nb_ir.cpp
    tvb/simulator/backend/cpp/src/nb_cde.cpp
    tvb/simulator/backend/cpp/src/nb_gdist.cpp
  )

  target_compile_options(_cpp PRIVATE
    -O3 -funroll-loops -ffp-contract=off -msimd128 -fPIC -fexceptions -Wno-unknown-pragmas
  )
  target_link_options(_cpp PRIVATE
    -fexceptions -sWASM=1 -sSIDE_MODULE=2 -sWASM_BIGINT
  )
  if(TARGET nanobind-static)
    target_compile_options(nanobind-static PRIVATE -fexceptions)
  endif()
else()
  # Interpreter only: the version guard below must run before anything that
  # needs development headers or a compiler
  find_package(Python 3.8 REQUIRED COMPONENTS Interpreter)

  # The extension builds on Python >= 3.11:
  #   - CPython 3.11: version-specific cp311 non-SABI build (scikit-build-core
  #     ignores py-api = "cp312" on 3.11 and nanobind disables STABLE_ABI when
  #     Python_VERSION < 3.12).
  #   - CPython >= 3.12: cp312-abi3 stable-ABI build (Py_LIMITED_API=0x030C0000).
  # On Python < 3.11 install the pure-Python package without the extension:
  # the backend test surface is collection-ignored there (backend conftest.py),
  # and the cp311 / cp312-abi3 wheels serve the compiled surface (see
  # tvb/simulator/backend/cpp/README.md).
  if(Python_VERSION VERSION_LESS 3.11)
    message(STATUS "Python ${Python_VERSION} < 3.11: skipping the C++ "
        "extension (requires Python >= 3.11: cp311 non-SABI or cp312+ stable ABI); "
        "building the pure-Python package only")
    set(_tvb_skip_extension ON)
  else()
    # From here on the extension is built: compiler and development headers
    enable_language(C)
    enable_language(CXX)
    _tvb_detect_x86_64_multi_isa()
    find_package(Threads REQUIRED)
    find_package(Python 3.8
      REQUIRED COMPONENTS Interpreter Development.Module
      OPTIONAL_COMPONENTS Development.SABIModule)

    # Import nanobind through CMake's find_package mechanism
    find_package(nanobind CONFIG REQUIRED)

    # The C++ simulator backend (see tvb/simulator/backend/cpp/).
    # LIBRARY_OUTPUT_DIRECTORY places the built module directly in the package
    # directory — this is what makes in-place editable installs work, because
    # scikit-build-core's inplace editable mode runs `cmake --build` (which honours
    # the target output dir) but not `cmake --install`.
    nanobind_add_module(
      _cpp
      STABLE_ABI NB_STATIC LTO NOMINSIZE
      tvb/simulator/backend/cpp/src/nb_ir.cpp
      tvb/simulator/backend/cpp/src/nb_cde.cpp
      tvb/simulator/backend/cpp/src/nb_gdist.cpp
      tvb/simulator/backend/cpp/src/tvb_dl_vk_spv.cpp
      tvb/simulator/backend/cpp/src/tvb_sweep_vk_spv.cpp
    )
    target_link_libraries(_cpp PRIVATE Threads::Threads)
    if(CMAKE_DL_LIBS)
      target_link_libraries(_cpp PRIVATE ${CMAKE_DL_LIBS})
    endif()
    set_source_files_properties(
      tvb/simulator/backend/cpp/src/tvb_dl_vk_spv.cpp
      tvb/simulator/backend/cpp/src/tvb_sweep_vk_spv.cpp
      PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF
    )
    if(APPLE AND NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
      enable_language(OBJCXX)
      target_sources(_cpp PRIVATE
        tvb/simulator/backend/cpp/src/tvb_sweep_metal.mm
        tvb/simulator/backend/cpp/src/tvb_dl_metal_msl.cpp
        tvb/simulator/backend/cpp/src/tvb_sweep_metal_msl.cpp
      )
      set_source_files_properties(
        tvb/simulator/backend/cpp/src/tvb_sweep_metal.mm
        PROPERTIES COMPILE_FLAGS "-fno-objc-arc"
      )
      set_source_files_properties(
        tvb/simulator/backend/cpp/src/tvb_dl_metal_msl.cpp
        tvb/simulator/backend/cpp/src/tvb_sweep_metal_msl.cpp
        PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF
      )
      if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        set_source_files_properties(
          tvb/simulator/backend/cpp/src/tvb_dl_metal_msl.cpp
          tvb/simulator/backend/cpp/src/tvb_sweep_metal_msl.cpp
          PROPERTIES COMPILE_OPTIONS "-O2;-fno-lto"
        )
      endif()
      target_link_libraries(_cpp PRIVATE "-framework Metal" "-framework Foundation")
    endif()

    # Float-exactness parity with the reference backends: keep fast-math OFF
    # and FP contraction OFF. -march=native is gated by TVB_CPP_NATIVE_ARCH
    # (ON for local editable builds, OFF for portable wheel/CI builds).
    # On portable x86_64 builds, src/nb_ir.cpp stays at universal x86-64 baseline
    # (SSE2) while SSE4.2 and AVX2 kernel TUs compile with -fno-lto and are
    # selected at runtime via CPUID.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      target_compile_options(_cpp PRIVATE
        -O3 -funroll-loops -fopenmp-simd -ffp-contract=off -Werror=c++20-extensions
      )
      set_source_files_properties(
        tvb/simulator/backend/cpp/src/tvb_dl_vk_spv.cpp
        tvb/simulator/backend/cpp/src/tvb_sweep_vk_spv.cpp
        PROPERTIES COMPILE_OPTIONS "-O2;-fno-lto"
      )
      if(TVB_CPP_NATIVE_ARCH AND NOT CMAKE_CROSSCOMPILING)
        target_compile_options(_cpp PRIVATE -march=native)
      elseif(_tvb_use_multi_isa_x86)
        target_sources(_cpp PRIVATE
          tvb/simulator/backend/cpp/tvb_isa_sse42.cpp
          tvb/simulator/backend/cpp/tvb_isa_avx2.cpp
        )
        target_compile_definitions(_cpp PRIVATE TVB_MULTI_ISA_X86=1)
        set_source_files_properties(
          tvb/simulator/backend/cpp/tvb_isa_sse42.cpp
          PROPERTIES COMPILE_OPTIONS "-O3;-msse4.2;-mno-avx;-mno-fma;-ffp-contract=off;-fno-lto"
        )
        set_source_files_properties(
          tvb/simulator/backend/cpp/tvb_isa_avx2.cpp
          PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mno-avx512f;-mno-fma;-ffp-contract=off;-fno-lto"
        )
      endif()
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$" AND NOT MSVC)
      target_compile_options(_cpp PRIVATE
        -O3 -funroll-loops -ffp-contract=off -Wno-unknown-pragmas -Werror=c++20-extensions
      )
      set_source_files_properties(
        tvb/simulator/backend/cpp/src/tvb_dl_vk_spv.cpp
        tvb/simulator/backend/cpp/src/tvb_sweep_vk_spv.cpp
        PROPERTIES COMPILE_OPTIONS "-O2;-fno-lto"
      )
      include(CheckCXXCompilerFlag)
      check_cxx_compiler_flag("-fopenmp-simd" _tvb_have_fopenmp_simd)
      if(_tvb_have_fopenmp_simd)
        target_compile_options(_cpp PRIVATE -fopenmp-simd)
      endif()
      set(_n_osx_arches 0)
      if(CMAKE_OSX_ARCHITECTURES)
        list(LENGTH CMAKE_OSX_ARCHITECTURES _n_osx_arches)
      endif()
      if(TVB_CPP_NATIVE_ARCH AND NOT CMAKE_CROSSCOMPILING AND _n_osx_arches LESS_EQUAL 1)
        target_compile_options(_cpp PRIVATE -march=native)
      elseif(_tvb_use_multi_isa_x86)
        target_sources(_cpp PRIVATE
          tvb/simulator/backend/cpp/tvb_isa_sse42.cpp
          tvb/simulator/backend/cpp/tvb_isa_avx2.cpp
        )
        target_compile_definitions(_cpp PRIVATE TVB_MULTI_ISA_X86=1)
        set_source_files_properties(
          tvb/simulator/backend/cpp/tvb_isa_sse42.cpp
          PROPERTIES COMPILE_OPTIONS "-O3;-msse4.2;-mno-avx;-mno-fma;-ffp-contract=off;-fno-lto"
        )
        set_source_files_properties(
          tvb/simulator/backend/cpp/tvb_isa_avx2.cpp
          PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mno-avx512f;-mno-fma;-ffp-contract=off;-fno-lto"
        )
      endif()
    elseif(MSVC)
      target_compile_options(_cpp PRIVATE /O2 /fp:precise /wd4068)
      set_source_files_properties(
        tvb/simulator/backend/cpp/src/tvb_dl_vk_spv.cpp
        tvb/simulator/backend/cpp/src/tvb_sweep_vk_spv.cpp
        PROPERTIES COMPILE_OPTIONS "/O2;/GL-"
      )
      if(_tvb_use_multi_isa_x86)
        target_sources(_cpp PRIVATE
          tvb/simulator/backend/cpp/tvb_isa_sse42.cpp
          tvb/simulator/backend/cpp/tvb_isa_avx2.cpp
        )
        target_compile_definitions(_cpp PRIVATE TVB_MULTI_ISA_X86=1)
        set_source_files_properties(
          tvb/simulator/backend/cpp/tvb_isa_sse42.cpp
          PROPERTIES COMPILE_OPTIONS "/O2;/fp:precise;/wd4068;/GL-"
        )
        set_source_files_properties(
          tvb/simulator/backend/cpp/tvb_isa_avx2.cpp
          PROPERTIES COMPILE_OPTIONS "/O2;/arch:AVX2;/fp:precise;/wd4068;/GL-"
        )
      endif()
    endif()
  endif()
endif()
endif()  # NOT _tvb_skip_extension

# ---------------------------------------------------------------------------
# Build-time generation of the expression-driven dfun kernels and metadata.
#
# tvb/simulator/backend/cpp/dfungen.py translates each supported
# model's ``state_variable_dfuns`` expression strings into:
#   - models_gen.cpp          (legacy extern "C" dispatch + tvb_builtin_entry)
#   - models_gen.json         (JSON metadata mirror)
#   - models_kernels_gen.hpp  (Layer 3 header-only template <int W> SIMD kernels)
#   - models_meta_gen.cpp     (Layer 0 rich metadata table for ModelRegistry)
#
# Shared between `_cpp` and `tvb_ir_unit_tests` (works even with
# -DTVB_CPP_BUILD_EXTENSION=OFF -DTVB_CPP_BUILD_TESTS=ON).
#
# Turn off with:  cmake -DTVB_CPP_GENERATE_MODELS=OFF  (or, through
# scikit-build-core:  pip install -Ccmake.args=-DTVB_CPP_GENERATE_MODELS=OFF)
# ---------------------------------------------------------------------------
option(TVB_CPP_GENERATE_MODELS
  "Generate expression-driven C++ dfuns with dfungen and compile them into _cpp"
  ON)
option(TVB_CPP_FORCE_REGENERATE
  "Always invoke dfungen even if pre-generated sources exist in generated/"
  OFF)
option(TVB_CPP_USE_PREGENERATED
  "Allow consuming bundled tvb_library/generated/ inside a live git checkout"
  OFF)
set(TVB_CPP_PREGENERATED_DIR "" CACHE PATH
  "Directory containing pre-generated models_gen.cpp, models_kernels_gen.hpp, models_meta_gen.cpp, and models_gen.json")

# Validate a pre-generated dfungen directory (all 4 files present, non-empty,
# and passing provenance/symbol checks). Sets ${out_valid} to ON/OFF and
# ${out_reason} to a human-readable diagnostic on failure.
function(_tvb_validate_pregenerated_dir dir out_valid out_reason)
  set(${out_valid} OFF PARENT_SCOPE)
  if(NOT IS_DIRECTORY "${dir}")
    set(${out_reason} "directory does not exist: ${dir}" PARENT_SCOPE)
    return()
  endif()

  foreach(_req_file models_gen.cpp models_kernels_gen.hpp models_meta_gen.cpp models_gen.json)
    set(_full "${dir}/${_req_file}")
    if(NOT EXISTS "${_full}")
      set(${out_reason} "missing required file ${_req_file} in ${dir}" PARENT_SCOPE)
      return()
    endif()
    file(SIZE "${_full}" _fsize)
    if(_fsize EQUAL 0)
      set(${out_reason} "required file ${_req_file} is empty in ${dir}" PARENT_SCOPE)
      return()
    endif()
  endforeach()

  file(READ "${dir}/models_gen.json" _meta_json)
  string(FIND "${_meta_json}" "\"kernel_def_fingerprint\"" _pos_kdf)
  string(FIND "${_meta_json}" "\"mid\"" _pos_mid)
  string(FIND "${_meta_json}" "\"svar_names\"" _pos_svar)
  string(FIND "${_meta_json}" "\"MontbrioPazoRoxin\"" _pos_mpr)
  if(_pos_kdf EQUAL -1 OR _pos_mid EQUAL -1 OR _pos_svar EQUAL -1 OR _pos_mpr EQUAL -1)
    set(${out_reason}
      "models_gen.json in ${dir} failed provenance/schema validation (missing kernel_def_fingerprint/mid/svar_names/MontbrioPazoRoxin)"
      PARENT_SCOPE)
    return()
  endif()

  file(READ "${dir}/models_gen.cpp" _gen_cpp_txt)
  string(FIND "${_gen_cpp_txt}" "tvb_builtin_dfun" _pos_entry)
  string(FIND "${_gen_cpp_txt}" "tvb_builtin_count" _pos_cnt)
  if(_pos_entry EQUAL -1 OR _pos_cnt EQUAL -1)
    set(${out_reason}
      "models_gen.cpp in ${dir} missing tvb_builtin_dfun/tvb_builtin_count entry points (re-run dfungen with --entry-name tvb_builtin_dfun)"
      PARENT_SCOPE)
    return()
  endif()

  file(READ "${dir}/models_kernels_gen.hpp" _kern_hpp_txt)
  string(FIND "${_kern_hpp_txt}" "dfun_gen_dispatch" _pos_disp)
  if(_pos_disp EQUAL -1)
    set(${out_reason}
      "models_kernels_gen.hpp in ${dir} missing dfun_gen_dispatch"
      PARENT_SCOPE)
    return()
  endif()

  file(READ "${dir}/models_meta_gen.cpp" _meta_cpp_txt)
  string(FIND "${_meta_cpp_txt}" "tvb_gen_model_meta_count" _pos_mcnt)
  if(_pos_mcnt EQUAL -1)
    set(${out_reason}
      "models_meta_gen.cpp in ${dir} missing tvb_gen_model_meta_count"
      PARENT_SCOPE)
    return()
  endif()

  if(NOT EXISTS "${dir}/models_manifest.json")
    set(${out_reason}
      "missing required models_manifest.json in ${dir}"
      PARENT_SCOPE)
    return()
  endif()
  # R5-N2: Verify typed JSON manifest schema, build-mode provenance, inputs_sha256
  # digest format, and all 4 artifact SHA-256 digests.
  file(READ "${dir}/models_manifest.json" _manifest_txt)
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.19)
    string(JSON _root_type ERROR_VARIABLE _j_err TYPE "${_manifest_txt}")
    if(_j_err OR NOT _root_type STREQUAL "OBJECT")
      set(${out_reason}
        "models_manifest.json in ${dir} is not a valid JSON object (${_j_err})"
        PARENT_SCOPE)
      return()
    endif()
    string(JSON _sv_type ERROR_VARIABLE _j_err TYPE "${_manifest_txt}" "schema_version")
    string(JSON _sv_val  ERROR_VARIABLE _j_err2 GET  "${_manifest_txt}" "schema_version")
    if(_j_err OR _j_err2 OR NOT _sv_type STREQUAL "NUMBER" OR NOT _sv_val STREQUAL "1")
      set(${out_reason}
        "models_manifest.json in ${dir} has invalid schema_version (expected integer 1, got ${_sv_type}:${_sv_val})"
        PARENT_SCOPE)
      return()
    endif()
    string(JSON _os_type ERROR_VARIABLE _j_err TYPE "${_manifest_txt}" "only_supported")
    string(JSON _os_val  ERROR_VARIABLE _j_err2 GET  "${_manifest_txt}" "only_supported")
    if(_j_err OR _j_err2 OR NOT _os_type STREQUAL "BOOLEAN" OR NOT _os_val STREQUAL "ON")
      set(${out_reason}
        "models_manifest.json in ${dir} has invalid only_supported (expected boolean true, got ${_os_type}:${_os_val})"
        PARENT_SCOPE)
      return()
    endif()
    string(JSON _hm_type ERROR_VARIABLE _j_err TYPE "${_manifest_txt}" "hermetic")
    string(JSON _hm_val  ERROR_VARIABLE _j_err2 GET  "${_manifest_txt}" "hermetic")
    if(_j_err OR _j_err2 OR NOT _hm_type STREQUAL "BOOLEAN" OR NOT _hm_val STREQUAL "ON")
      set(${out_reason}
        "models_manifest.json in ${dir} has invalid hermetic (expected boolean true, got ${_hm_type}:${_hm_val})"
        PARENT_SCOPE)
      return()
    endif()
    string(JSON _en_type ERROR_VARIABLE _j_err TYPE "${_manifest_txt}" "entry_name")
    string(JSON _en_val  ERROR_VARIABLE _j_err2 GET  "${_manifest_txt}" "entry_name")
    if(_j_err OR _j_err2 OR NOT _en_type STREQUAL "STRING" OR NOT _en_val STREQUAL "tvb_builtin_dfun")
      set(${out_reason}
        "models_manifest.json in ${dir} has invalid entry_name (expected 'tvb_builtin_dfun', got ${_en_type}:${_en_val})"
        PARENT_SCOPE)
      return()
    endif()
    string(JSON _in_type ERROR_VARIABLE _j_err TYPE "${_manifest_txt}" "inputs_sha256")
    string(JSON _in_val  ERROR_VARIABLE _j_err2 GET  "${_manifest_txt}" "inputs_sha256")
    if(_j_err OR _j_err2 OR NOT _in_type STREQUAL "STRING" OR NOT _in_val MATCHES "^[0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]$")
      set(${out_reason}
        "models_manifest.json in ${dir} has invalid inputs_sha256 (expected 64-hex SHA-256 string)"
        PARENT_SCOPE)
      return()
    endif()
    string(JSON _amap_type ERROR_VARIABLE _j_err TYPE "${_manifest_txt}" "artifacts_sha256")
    if(_j_err OR NOT _amap_type STREQUAL "OBJECT")
      set(${out_reason}
        "models_manifest.json in ${dir} has invalid artifacts_sha256 (expected JSON object)"
        PARENT_SCOPE)
      return()
    endif()
    foreach(_req_file models_gen.cpp models_kernels_gen.hpp models_meta_gen.cpp models_gen.json)
      file(SHA256 "${dir}/${_req_file}" _actual_sha)
      string(JSON _f_type ERROR_VARIABLE _j_err TYPE "${_manifest_txt}" "artifacts_sha256" "${_req_file}")
      string(JSON _f_sha  ERROR_VARIABLE _j_err2 GET  "${_manifest_txt}" "artifacts_sha256" "${_req_file}")
      if(_j_err OR _j_err2 OR NOT _f_type STREQUAL "STRING" OR NOT _f_sha STREQUAL "${_actual_sha}")
        set(${out_reason}
          "provenance manifest checksum mismatch for ${_req_file} in ${dir}"
          PARENT_SCOPE)
        return()
      endif()
    endforeach()
  else()
    # R6-N1: Explicit TVB_CPP_PREGENERATED_DIR validation requires CMake >= 3.19
    # for typed string(JSON ...) schema/digest verification (never fall back to
    # weak substring/partial-regex checks).
    set(${out_reason}
      "TVB_CPP_PREGENERATED_DIR manifest validation requires CMake >= 3.19 (string(JSON)); found ${CMAKE_VERSION}"
      PARENT_SCOPE)
    return()
  endif()

  set(${out_valid} ON PARENT_SCOPE)
  set(${out_reason} "" PARENT_SCOPE)
endfunction()

set(_tvb_have_gen_models OFF)
set(_tvb_have_gen_target OFF)
set(_tvb_gen_include_dir "")
set(_tvb_gen_cpp "")
set(_tvb_gen_kernels "")
set(_tvb_gen_meta_cpp "")

if(TVB_CPP_GENERATE_MODELS AND (NOT _tvb_skip_extension OR TVB_CPP_BUILD_TESTS))
  set(_tvb_bundled_gen_dir "${CMAKE_CURRENT_SOURCE_DIR}/generated")

  # Priority 1: explicit TVB_CPP_PREGENERATED_DIR always wins and MUST pass
  # validation — never silently fall back to live generation or stale files.
  if(NOT "${TVB_CPP_PREGENERATED_DIR}" STREQUAL "")
    _tvb_validate_pregenerated_dir("${TVB_CPP_PREGENERATED_DIR}" _tvb_pregen_ok _tvb_pregen_err)
    if(NOT _tvb_pregen_ok)
      message(FATAL_ERROR
        "TVB_CPP_PREGENERATED_DIR='${TVB_CPP_PREGENERATED_DIR}' failed validation: "
        "${_tvb_pregen_err}. Refusing to fall back silently.")
    endif()
    message(STATUS "Using pre-generated dfuns from ${TVB_CPP_PREGENERATED_DIR}")
    set(_tvb_gen_include_dir "${TVB_CPP_PREGENERATED_DIR}")
    set(_tvb_gen_cpp "${TVB_CPP_PREGENERATED_DIR}/models_gen.cpp")
    set(_tvb_gen_kernels "${TVB_CPP_PREGENERATED_DIR}/models_kernels_gen.hpp")
    set(_tvb_gen_meta_cpp "${TVB_CPP_PREGENERATED_DIR}/models_meta_gen.cpp")
    set(_tvb_have_gen_models ON)
  else()
    set(_tvb_gen_python "${Python_EXECUTABLE}")
    if(NOT _tvb_gen_python AND Python3_EXECUTABLE)
      set(_tvb_gen_python "${Python3_EXECUTABLE}")
    endif()
    if(NOT _tvb_gen_python)
      find_package(Python 3.8 QUIET COMPONENTS Interpreter)
      if(Python_EXECUTABLE)
        set(_tvb_gen_python "${Python_EXECUTABLE}")
      endif()
    endif()
    if(NOT _tvb_gen_python)
      find_package(Python3 QUIET COMPONENTS Interpreter)
      if(Python3_EXECUTABLE)
        set(_tvb_gen_python "${Python3_EXECUTABLE}")
      endif()
    endif()

    # Priority 2: auto-detect bundled generated/ in extracted sdists (presence
    # of PKG-INFO always identifies an extracted sdist even when unpacked inside
    # a parent git checkout, e.g. ./_sdist_pkg) OR outside a git checkout — or
    # when TVB_CPP_USE_PREGENERATED=ON is explicitly requested.
    set(_tvb_in_git_checkout OFF)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/PKG-INFO" AND
       (EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../.git" OR EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git"))
      set(_tvb_in_git_checkout ON)
    endif()

    set(_tvb_use_bundled_gen OFF)
    if(NOT TVB_CPP_FORCE_REGENERATE AND NOT SKBUILD_STATE STREQUAL "editable")
      if(NOT _tvb_in_git_checkout OR TVB_CPP_USE_PREGENERATED)
        if(EXISTS "${_tvb_bundled_gen_dir}")
          _tvb_validate_pregenerated_dir("${_tvb_bundled_gen_dir}" _tvb_bundled_ok _tvb_bundled_err)
          if(_tvb_bundled_ok)
            set(_tvb_use_bundled_gen ON)
          elseif(TVB_CPP_USE_PREGENERATED)
            message(FATAL_ERROR
              "TVB_CPP_USE_PREGENERATED=ON but bundled ${_tvb_bundled_gen_dir} failed validation: "
              "${_tvb_bundled_err}")
          else()
            message(WARNING
              "Bundled ${_tvb_bundled_gen_dir} failed validation (${_tvb_bundled_err}); "
              "falling back to live dfungen generation")
          endif()
        elseif(TVB_CPP_USE_PREGENERATED)
          message(FATAL_ERROR
            "TVB_CPP_USE_PREGENERATED=ON but bundled directory ${_tvb_bundled_gen_dir} does not exist")
        endif()
      endif()
    endif()

    if(_tvb_use_bundled_gen)
      message(STATUS "Using bundled pre-generated dfuns from ${_tvb_bundled_gen_dir}")
      set(_tvb_gen_include_dir "${_tvb_bundled_gen_dir}")
      set(_tvb_gen_cpp "${_tvb_bundled_gen_dir}/models_gen.cpp")
      set(_tvb_gen_kernels "${_tvb_bundled_gen_dir}/models_kernels_gen.hpp")
      set(_tvb_gen_meta_cpp "${_tvb_bundled_gen_dir}/models_meta_gen.cpp")
      set(_tvb_have_gen_models ON)
    elseif(_tvb_gen_python)
      # Priority 3: live dfungen.py generation (pure Python + numpy only).
      # Always emit into ${CMAKE_CURRENT_BINARY_DIR}/_tvb_gen — NEVER into
      # ${CMAKE_CURRENT_SOURCE_DIR}/generated — so inplace editable builds
      # (where binary_dir == source_dir) cannot poison non-editable builds.
      set(_tvb_dfungen ${CMAKE_CURRENT_SOURCE_DIR}/tvb/simulator/backend/cpp/dfungen.py)
      set(_tvb_gen_dir ${CMAKE_CURRENT_BINARY_DIR}/_tvb_gen)
      set(_tvb_gen_cpp ${_tvb_gen_dir}/models_gen.cpp)
      set(_tvb_gen_json ${_tvb_gen_dir}/models_gen.json)
      set(_tvb_gen_kernels ${_tvb_gen_dir}/models_kernels_gen.hpp)
      set(_tvb_gen_meta_cpp ${_tvb_gen_dir}/models_meta_gen.cpp)

      # Regeneration triggers.  CONFIGURE_DEPENDS re-globs at build time, so a
      # model file being added or removed re-runs configure ("GLOB mismatch!").
      # The glob results are then written into a manifest whose mtime the custom
      # command depends on: mtime comparison alone cannot notice a *deleted*
      # dependency, so without the manifest a removed model would leave a stale
      # generated table (and stale model ids) behind.
      file(GLOB _tvb_model_modules CONFIGURE_DEPENDS
           "${CMAKE_CURRENT_SOURCE_DIR}/tvb/simulator/models/*.py")
      file(MAKE_DIRECTORY "${_tvb_gen_dir}")
      set(_tvb_gen_manifest ${_tvb_gen_dir}/models_gen.deps)
      set(_tvb_manifest_changed TRUE)
      if(EXISTS "${_tvb_gen_manifest}")
        file(READ "${_tvb_gen_manifest}" _tvb_old_manifest)
        if(_tvb_old_manifest STREQUAL "${_tvb_model_modules}")
          set(_tvb_manifest_changed FALSE)
        endif()
      endif()
      if(_tvb_manifest_changed)
        file(WRITE "${_tvb_gen_manifest}" "${_tvb_model_modules}")
      endif()

      # dfungen is run as a script, not with -m: importing it as a submodule would
      # execute tvb/simulator/backend/cpp/__init__.py, which imports the
      # very extension being built.  Preserve any existing PYTHONPATH so pip's
      # isolated build overlay remains visible.
      if(CMAKE_HOST_WIN32)
        set(_tvb_pathsep ";")
      else()
        set(_tvb_pathsep ":")
      endif()
      if(DEFINED ENV{PYTHONPATH})
        set(_tvb_pythonpath "${CMAKE_CURRENT_SOURCE_DIR}${_tvb_pathsep}$ENV{PYTHONPATH}")
      else()
        set(_tvb_pythonpath "${CMAKE_CURRENT_SOURCE_DIR}")
      endif()

      add_custom_command(
        OUTPUT "${_tvb_gen_cpp}" "${_tvb_gen_json}" "${_tvb_gen_kernels}" "${_tvb_gen_meta_cpp}"
        COMMAND ${CMAKE_COMMAND} -E env
          "PYTHONPATH=${_tvb_pythonpath}"
          ${_tvb_gen_python} "${_tvb_dfungen}"
          --emit "${_tvb_gen_cpp}"
          --meta "${_tvb_gen_json}"
          --emit-kernels "${_tvb_gen_kernels}"
          --emit-meta-cpp "${_tvb_gen_meta_cpp}"
          --entry-name tvb_builtin_dfun
          --strict
          --only-supported
          --hermetic
        DEPENDS "${_tvb_dfungen}" "${_tvb_gen_manifest}" ${_tvb_model_modules}
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        VERBATIM
        COMMENT "dfungen: emitting expression-driven C++ dfuns, kernels header, and metadata (strict, hermetic, supported set)"
      )

      add_custom_target(tvb_cpp_generated_dfuns
        DEPENDS "${_tvb_gen_cpp}" "${_tvb_gen_json}" "${_tvb_gen_kernels}" "${_tvb_gen_meta_cpp}")

      set(_tvb_gen_include_dir "${_tvb_gen_dir}")
      set(_tvb_have_gen_models ON)
      set(_tvb_have_gen_target ON)
    else()
      message(WARNING "TVB_CPP_GENERATE_MODELS=ON but no Python interpreter or pre-generated dfuns found")
    endif()
  endif()
elseif(NOT TVB_CPP_GENERATE_MODELS)
  message(STATUS "TVB_CPP_GENERATE_MODELS=OFF: no build-time dfun generation")
endif()

if(NOT _tvb_skip_extension OR TVB_CPP_BUILD_TESTS)
  enable_language(C)
  # Vendored hardened AUTO2000 C continuation core (BSD-3-Clause; compiled
  # WITHOUT -DSTATIC_ALLOC for safe multi-dimension re-use).
  set(_tvb_auto2000_dir "${CMAKE_CURRENT_SOURCE_DIR}/tvb/simulator/backend/cpp/third_party/auto2000")
  set(_tvb_auto2000_sources
    "${_tvb_auto2000_dir}/auto.c"
    "${_tvb_auto2000_dir}/auto2000_runtime.c"
    "${_tvb_auto2000_dir}/autlib1.c"
    "${_tvb_auto2000_dir}/autlib2.c"
    "${_tvb_auto2000_dir}/autlib3.c"
    "${_tvb_auto2000_dir}/autlib4.c"
    "${_tvb_auto2000_dir}/autlib5.c"
    "${_tvb_auto2000_dir}/conpar.c"
    "${_tvb_auto2000_dir}/dmatrix.c"
    "${_tvb_auto2000_dir}/eispack.c"
    "${_tvb_auto2000_dir}/reduce.c"
    "${_tvb_auto2000_dir}/setubv.c"
    "${_tvb_auto2000_dir}/libf2c/cabs.c"
    "${_tvb_auto2000_dir}/libf2c/d_imag.c"
    "${_tvb_auto2000_dir}/libf2c/d_lg10.c"
    "${_tvb_auto2000_dir}/libf2c/d_sign.c"
    "${_tvb_auto2000_dir}/libf2c/i_dnnt.c"
    "${_tvb_auto2000_dir}/libf2c/i_nint.c"
    "${_tvb_auto2000_dir}/libf2c/pow_dd.c"
    "${_tvb_auto2000_dir}/libf2c/pow_di.c"
    "${_tvb_auto2000_dir}/libf2c/pow_ii.c"
    "${_tvb_auto2000_dir}/libf2c/r_lg10.c"
    "${_tvb_auto2000_dir}/libf2c/z_abs.c"
    "${_tvb_auto2000_dir}/libf2c/z_exp.c"
    "${_tvb_auto2000_dir}/libf2c/z_log.c"
  )
  add_library(tvb_auto2000 STATIC ${_tvb_auto2000_sources})
  set_target_properties(tvb_auto2000 PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
  )
  target_include_directories(tvb_auto2000 PUBLIC
    "${_tvb_auto2000_dir}/include"
  )
  if(MSVC)
    target_compile_options(tvb_auto2000 PRIVATE /O2 /fp:precise /W0)
  elseif(EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    target_compile_options(tvb_auto2000 PRIVATE -O2 -ffp-contract=off -fPIC -fexceptions -w)
  else()
    target_compile_options(tvb_auto2000 PRIVATE -O2 -ffp-contract=off -w)
  endif()
  if(TVB_CPP_BUILD_TESTS AND TVB_CPP_SANITIZERS AND NOT MSVC)
    # Build a separate sanitized AUTO2000 archive for tvb_ir_unit_tests so
    # enabling TVB_CPP_SANITIZERS never taints the non-sanitized _cpp target.
    add_library(tvb_auto2000_san STATIC ${_tvb_auto2000_sources})
    set_target_properties(tvb_auto2000_san PROPERTIES
      C_STANDARD 11
      C_STANDARD_REQUIRED ON
      POSITION_INDEPENDENT_CODE ON
    )
    target_include_directories(tvb_auto2000_san PUBLIC
      "${_tvb_auto2000_dir}/include"
    )
    target_compile_options(tvb_auto2000_san PRIVATE
      -O2 -ffp-contract=off -w -fsanitize=address,undefined -fno-omit-frame-pointer
    )
  endif()
endif()

if(NOT _tvb_skip_extension)
target_link_libraries(_cpp PRIVATE tvb_auto2000)
set_target_properties(_cpp PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  LIBRARY_OUTPUT_DIRECTORY tvb/simulator/backend/cpp
)
if(APPLE AND NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
  set_target_properties(_cpp PROPERTIES
    OBJCXX_STANDARD 17
    OBJCXX_STANDARD_REQUIRED ON
    OBJCXX_EXTENSIONS OFF
  )
endif()

# Register internal C++ headers so editing any tvb_*.hpp triggers rebuilds.
set(_tvb_cpp_headers)
foreach(_tvb_hdr
  tvb/simulator/backend/cpp/tvb_abi.hpp
  tvb/simulator/backend/cpp/tvb_isa_probe.hpp
  tvb/simulator/backend/cpp/tvb_balloon_windkessel.hpp
  tvb/simulator/backend/cpp/tvb_coupling.hpp
  tvb/simulator/backend/cpp/tvb_dfuns.hpp
  tvb/simulator/backend/cpp/tvb_handwritten_dfuns.inc
  tvb/simulator/backend/cpp/tvb_neural_ode_desc.hpp
  tvb/simulator/backend/cpp/tvb_neural_ode_kernel.inc
  tvb/simulator/backend/cpp/tvb_stim.hpp
  tvb/simulator/backend/cpp/tvb_rng.hpp
  tvb/simulator/backend/cpp/tvb_features.hpp
  tvb/simulator/backend/cpp/src/tvb_enums.hpp
  tvb/simulator/backend/cpp/src/tvb_dual.hpp
  tvb/simulator/backend/cpp/src/tvb_equations.hpp
  tvb/simulator/backend/cpp/src/tvb_isa_dispatch.hpp
  tvb/simulator/backend/cpp/src/tvb_feature_registry.hpp
  tvb/simulator/backend/cpp/src/tvb_model_registry.hpp
  tvb/simulator/backend/cpp/src/tvb_model_node_ad.hpp
  tvb/simulator/backend/cpp/src/tvb_model_ad.hpp
  tvb/simulator/backend/cpp/src/tvb_bifurcation.hpp
  tvb/simulator/backend/cpp/src/nb_bifurcation.hpp
  tvb/simulator/backend/cpp/src/tvb_ir_specs.hpp
  tvb/simulator/backend/cpp/src/tvb_compiled_network.hpp
  tvb/simulator/backend/cpp/src/tvb_monitor_plan.hpp
  tvb/simulator/backend/cpp/src/tvb_monitor_engines.hpp
  tvb/simulator/backend/cpp/src/tvb_runner.hpp
  tvb/simulator/backend/cpp/src/tvb_sweep.hpp
  tvb/simulator/backend/cpp/src/tvb_vk_api.hpp
  tvb/simulator/backend/cpp/src/tvb_gpu_device.hpp
  tvb/simulator/backend/cpp/src/tvb_gpu_sweep_plan.hpp
  tvb/simulator/backend/cpp/src/tvb_dl_metal_msl.hpp
  tvb/simulator/backend/cpp/src/tvb_dl_vk_spv.hpp
  tvb/simulator/backend/cpp/src/tvb_sweep_metal.hpp
  tvb/simulator/backend/cpp/src/tvb_sweep_metal_msl.hpp
  tvb/simulator/backend/cpp/src/tvb_sweep_vk_spv.hpp
  tvb/simulator/backend/cpp/src/tvb_sweep_vulkan.hpp
  tvb/simulator/backend/cpp/src/tvb_sweep_webgpu.hpp
  tvb/simulator/backend/cpp/src/tvb_monitor_ad.hpp
  tvb/simulator/backend/cpp/src/tvb_adjoint.hpp
  tvb/simulator/backend/cpp/src/tvb_features_ad.hpp
  tvb/simulator/backend/cpp/src/tvb_fit_targets.hpp
  tvb/simulator/backend/cpp/src/tvb_optim.hpp
  tvb/simulator/backend/cpp/src/tvb_priors.hpp
  tvb/simulator/backend/cpp/src/tvb_stan_model.hpp
  tvb/simulator/backend/cpp/src/tvb_stan_pathfinder.hpp
  tvb/simulator/backend/cpp/src/tvb_stan_laplace.hpp
  tvb/simulator/backend/cpp/src/tvb_stan_nuts.hpp
  tvb/simulator/backend/cpp/src/tvb_fit_posterior.hpp
  tvb/simulator/backend/cpp/src/tvb_mc_sampler.hpp
  tvb/simulator/backend/cpp/src/tvb_linalg.hpp
  tvb/simulator/backend/cpp/src/tvb_cde.hpp
  tvb/simulator/backend/cpp/src/tvb_infer.hpp
  tvb/simulator/backend/cpp/src/tvb_gdist.hpp
  tvb/simulator/backend/cpp/third_party/geodesic/geodesic_constants.hpp
  tvb/simulator/backend/cpp/third_party/geodesic/geodesic_memory.hpp
  tvb/simulator/backend/cpp/third_party/geodesic/geodesic_mesh_elements.hpp
  tvb/simulator/backend/cpp/third_party/geodesic/geodesic_mesh.hpp
  tvb/simulator/backend/cpp/third_party/geodesic/geodesic_algorithm_exact_elements.hpp
  tvb/simulator/backend/cpp/third_party/geodesic/geodesic_algorithm_exact.hpp
)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_tvb_hdr}")
    list(APPEND _tvb_cpp_headers "${CMAKE_CURRENT_SOURCE_DIR}/${_tvb_hdr}")
  endif()
endforeach()
if(_tvb_cpp_headers)
  target_sources(_cpp PRIVATE ${_tvb_cpp_headers})
  set_source_files_properties(
    tvb/simulator/backend/cpp/src/nb_ir.cpp
    tvb/simulator/backend/cpp/src/nb_cde.cpp
    tvb/simulator/backend/cpp/src/nb_gdist.cpp
    PROPERTIES OBJECT_DEPENDS "${_tvb_cpp_headers}"
  )
  if(_tvb_use_multi_isa_x86)
    set_property(
      SOURCE
        tvb/simulator/backend/cpp/tvb_isa_sse42.cpp
        tvb/simulator/backend/cpp/tvb_isa_avx2.cpp
      APPEND PROPERTY OBJECT_DEPENDS "${_tvb_cpp_headers}"
    )
  endif()
  if(APPLE AND NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    set_property(
      SOURCE tvb/simulator/backend/cpp/src/tvb_sweep_metal.mm
      APPEND PROPERTY OBJECT_DEPENDS "${_tvb_cpp_headers}"
    )
  endif()
endif()

if(_tvb_have_gen_models)
  if(_tvb_have_gen_target)
    add_dependencies(_cpp tvb_cpp_generated_dfuns)
  endif()
  target_sources(_cpp PRIVATE "${_tvb_gen_cpp}" "${_tvb_gen_meta_cpp}")
  target_include_directories(_cpp PRIVATE "${_tvb_gen_include_dir}")
  target_compile_definitions(_cpp PRIVATE
    TVB_HAVE_BUILTIN_GEN=1
    TVB_HAVE_GEN_KERNELS_HPP=1
  )
  set_property(
    SOURCE
      tvb/simulator/backend/cpp/src/nb_ir.cpp
      tvb/simulator/backend/cpp/src/nb_cde.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${_tvb_gen_kernels}"
  )
  if(_tvb_use_multi_isa_x86)
    set_property(
      SOURCE
        tvb/simulator/backend/cpp/tvb_isa_sse42.cpp
        tvb/simulator/backend/cpp/tvb_isa_avx2.cpp
      APPEND PROPERTY OBJECT_DEPENDS "${_tvb_gen_kernels}"
    )
  endif()
  if(APPLE AND NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    set_property(
      SOURCE tvb/simulator/backend/cpp/src/tvb_sweep_metal.mm
      APPEND PROPERTY OBJECT_DEPENDS "${_tvb_gen_kernels}"
    )
  endif()
endif()

# Wheel-build placement (editable mode uses LIBRARY_OUTPUT_DIRECTORY above):
# install the extension side-by-side with the C++ package files.
install(TARGETS _cpp
  LIBRARY DESTINATION tvb/simulator/backend/cpp
  NAMELINK_SKIP
)
endif()  # NOT _tvb_skip_extension

# ---------------------------------------------------------------------------
# Standalone pure-C++ unit tests via CTest (zero Python/nanobind dependency;
# works even with -DTVB_CPP_BUILD_EXTENSION=OFF).
# ---------------------------------------------------------------------------
if(TVB_CPP_BUILD_TESTS)
  enable_language(CXX)
  _tvb_detect_x86_64_multi_isa()
  enable_testing()
  if(NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    find_package(Threads REQUIRED)
  endif()
  set(_tvb_test_omp_simd "")
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(_tvb_test_omp_simd "-fopenmp-simd")
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$" AND NOT MSVC)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-fopenmp-simd" _tvb_test_have_omp_simd)
    if(_tvb_test_have_omp_simd)
      set(_tvb_test_omp_simd "-fopenmp-simd")
    endif()
  endif()

  set(_tvb_test_sources
    tvb/simulator/backend/cpp/tests/test_tvb_unit.cpp
  )
  if(_tvb_use_multi_isa_x86)
    list(APPEND _tvb_test_sources
      tvb/simulator/backend/cpp/tvb_isa_sse42.cpp
      tvb/simulator/backend/cpp/tvb_isa_avx2.cpp
    )
  endif()

  add_executable(tvb_unit_tests ${_tvb_test_sources})
  set_target_properties(tvb_unit_tests PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
  )
  target_include_directories(tvb_unit_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tvb/simulator/backend/cpp
  )

  if(_tvb_use_multi_isa_x86 AND _tvb_have_gen_target)
    add_dependencies(tvb_unit_tests tvb_cpp_generated_dfuns)
  endif()

  if(MSVC)
    target_compile_options(tvb_unit_tests PRIVATE /O2 /fp:precise /wd4068 /GL-)
    if(_tvb_use_multi_isa_x86)
      target_compile_definitions(tvb_unit_tests PRIVATE TVB_MULTI_ISA_X86=1)
      set_source_files_properties(
        tvb/simulator/backend/cpp/tvb_isa_sse42.cpp
        PROPERTIES COMPILE_OPTIONS "/O2;/fp:precise;/wd4068;/GL-"
      )
      set_source_files_properties(
        tvb/simulator/backend/cpp/tvb_isa_avx2.cpp
        PROPERTIES COMPILE_OPTIONS "/O2;/arch:AVX2;/fp:precise;/wd4068;/GL-"
      )
    endif()
  else()
    target_compile_options(tvb_unit_tests PRIVATE
      -O2 -ffp-contract=off -Wno-unknown-pragmas ${_tvb_test_omp_simd}
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
      target_compile_options(tvb_unit_tests PRIVATE -Werror=c++20-extensions)
    endif()
    if(EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
      target_compile_options(tvb_unit_tests PRIVATE -msimd128 -fexceptions)
      target_link_options(tvb_unit_tests PRIVATE -fexceptions)
    endif()
    if(_tvb_use_multi_isa_x86)
      target_compile_definitions(tvb_unit_tests PRIVATE TVB_MULTI_ISA_X86=1)
      set_source_files_properties(
        tvb/simulator/backend/cpp/tvb_isa_sse42.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-msse4.2;-mno-avx;-mno-fma;-ffp-contract=off;-fno-lto"
      )
      set_source_files_properties(
        tvb/simulator/backend/cpp/tvb_isa_avx2.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mno-avx512f;-mno-fma;-ffp-contract=off;-fno-lto"
      )
    endif()
    if(TVB_CPP_SANITIZERS)
      target_compile_options(tvb_unit_tests PRIVATE
        -fsanitize=address,undefined -fno-omit-frame-pointer
      )
      target_link_options(tvb_unit_tests PRIVATE
        -fsanitize=address,undefined
      )
    endif()
  endif()

  if(TARGET Threads::Threads)
    target_link_libraries(tvb_unit_tests PRIVATE Threads::Threads)
  endif()

  add_test(NAME tvb_unit_tests COMMAND tvb_unit_tests)

  set(_tvb_ir_test_sources
    tvb/simulator/backend/cpp/tests/test_tvb_ir_unit.cpp
  )
  if(NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    list(APPEND _tvb_ir_test_sources
      tvb/simulator/backend/cpp/src/tvb_dl_vk_spv.cpp
      tvb/simulator/backend/cpp/src/tvb_sweep_vk_spv.cpp
    )
    set_source_files_properties(
      tvb/simulator/backend/cpp/src/tvb_dl_vk_spv.cpp
      tvb/simulator/backend/cpp/src/tvb_sweep_vk_spv.cpp
      PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF
    )
    if(APPLE)
      enable_language(OBJCXX)
      list(APPEND _tvb_ir_test_sources
        tvb/simulator/backend/cpp/src/tvb_sweep_metal.mm
        tvb/simulator/backend/cpp/src/tvb_dl_metal_msl.cpp
        tvb/simulator/backend/cpp/src/tvb_sweep_metal_msl.cpp
      )
      set_source_files_properties(
        tvb/simulator/backend/cpp/src/tvb_sweep_metal.mm
        PROPERTIES COMPILE_FLAGS "-fno-objc-arc"
      )
      set_source_files_properties(
        tvb/simulator/backend/cpp/src/tvb_dl_metal_msl.cpp
        tvb/simulator/backend/cpp/src/tvb_sweep_metal_msl.cpp
        PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF
      )
    endif()
  endif()
  if(_tvb_use_multi_isa_x86)
    list(APPEND _tvb_ir_test_sources
      tvb/simulator/backend/cpp/tvb_isa_sse42.cpp
      tvb/simulator/backend/cpp/tvb_isa_avx2.cpp
    )
  endif()

  add_executable(tvb_ir_unit_tests ${_tvb_ir_test_sources})
  set_target_properties(tvb_ir_unit_tests PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
  )
  target_include_directories(tvb_ir_unit_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tvb/simulator/backend/cpp
  )
  if(TARGET Threads::Threads)
    target_link_libraries(tvb_ir_unit_tests PRIVATE Threads::Threads)
  endif()
  if(CMAKE_DL_LIBS AND NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    target_link_libraries(tvb_ir_unit_tests PRIVATE ${CMAKE_DL_LIBS})
  endif()
  if(APPLE AND NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
    set_target_properties(tvb_ir_unit_tests PROPERTIES
      OBJCXX_STANDARD 17
      OBJCXX_STANDARD_REQUIRED ON
      OBJCXX_EXTENSIONS OFF
    )
    target_link_libraries(tvb_ir_unit_tests PRIVATE "-framework Metal" "-framework Foundation")
  endif()
  if(TARGET tvb_auto2000_san)
    target_link_libraries(tvb_ir_unit_tests PRIVATE tvb_auto2000_san)
  elseif(TARGET tvb_auto2000)
    target_link_libraries(tvb_ir_unit_tests PRIVATE tvb_auto2000)
  endif()
  if(_tvb_use_multi_isa_x86)
    target_compile_definitions(tvb_ir_unit_tests PRIVATE TVB_MULTI_ISA_X86=1)
  endif()
  if(_tvb_have_gen_models)
    if(_tvb_have_gen_target)
      add_dependencies(tvb_ir_unit_tests tvb_cpp_generated_dfuns)
    endif()
    target_sources(tvb_ir_unit_tests PRIVATE
      "${_tvb_gen_cpp}"
      "${_tvb_gen_meta_cpp}"
    )
    target_include_directories(tvb_ir_unit_tests PRIVATE
      "${_tvb_gen_include_dir}"
    )
    target_compile_definitions(tvb_ir_unit_tests PRIVATE
      TVB_HAVE_BUILTIN_GEN=1
      TVB_HAVE_GEN_KERNELS_HPP=1
    )
    set_property(
      SOURCE tvb/simulator/backend/cpp/tests/test_tvb_ir_unit.cpp
      APPEND PROPERTY OBJECT_DEPENDS "${_tvb_gen_kernels}"
    )
    set_property(
      SOURCE tvb/simulator/backend/cpp/tests/test_tvb_ir_unit.cpp
      APPEND PROPERTY OBJECT_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/tvb/simulator/backend/cpp/src/tvb_stan_model.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tvb/simulator/backend/cpp/src/tvb_stan_pathfinder.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tvb/simulator/backend/cpp/src/tvb_stan_laplace.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tvb/simulator/backend/cpp/src/tvb_linalg.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/tvb/simulator/backend/cpp/src/tvb_fit_posterior.hpp"
    )
    if(APPLE AND NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
      set_property(
        SOURCE tvb/simulator/backend/cpp/src/tvb_sweep_metal.mm
        APPEND PROPERTY OBJECT_DEPENDS "${_tvb_gen_kernels}"
      )
    endif()
    if(_tvb_use_multi_isa_x86)
      set_property(
        SOURCE
          tvb/simulator/backend/cpp/tvb_isa_sse42.cpp
          tvb/simulator/backend/cpp/tvb_isa_avx2.cpp
        APPEND PROPERTY OBJECT_DEPENDS "${_tvb_gen_kernels}"
      )
    endif()
  endif()
  if(MSVC)
    target_compile_options(tvb_ir_unit_tests PRIVATE /O2 /fp:precise /wd4068 /GL-)
    set_source_files_properties(
      tvb/simulator/backend/cpp/src/tvb_sweep_vk_spv.cpp
      tvb/simulator/backend/cpp/src/tvb_dl_vk_spv.cpp
      PROPERTIES COMPILE_OPTIONS "/O2;/GL-"
    )
    if(_tvb_use_multi_isa_x86)
      set_source_files_properties(
        tvb/simulator/backend/cpp/tvb_isa_sse42.cpp
        PROPERTIES COMPILE_OPTIONS "/O2;/fp:precise;/wd4068;/GL-"
      )
      set_source_files_properties(
        tvb/simulator/backend/cpp/tvb_isa_avx2.cpp
        PROPERTIES COMPILE_OPTIONS "/O2;/arch:AVX2;/fp:precise;/wd4068;/GL-"
      )
    endif()
  else()
    target_compile_options(tvb_ir_unit_tests PRIVATE
      -O2 -ffp-contract=off -Wno-unknown-pragmas ${_tvb_test_omp_simd}
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
      target_compile_options(tvb_ir_unit_tests PRIVATE -Werror=c++20-extensions)
      if(NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
        set_source_files_properties(
          tvb/simulator/backend/cpp/src/tvb_sweep_vk_spv.cpp
          tvb/simulator/backend/cpp/src/tvb_dl_vk_spv.cpp
          PROPERTIES COMPILE_OPTIONS "-O2;-fno-lto"
        )
        if(APPLE)
          set_source_files_properties(
            tvb/simulator/backend/cpp/src/tvb_dl_metal_msl.cpp
            tvb/simulator/backend/cpp/src/tvb_sweep_metal_msl.cpp
            PROPERTIES COMPILE_OPTIONS "-O2;-fno-lto"
          )
        endif()
      endif()
    endif()
    if(EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
      target_compile_options(tvb_ir_unit_tests PRIVATE -msimd128 -fexceptions)
      target_link_options(tvb_ir_unit_tests PRIVATE -fexceptions)
    endif()
    if(_tvb_use_multi_isa_x86)
      set_source_files_properties(
        tvb/simulator/backend/cpp/tvb_isa_sse42.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-msse4.2;-mno-avx;-mno-fma;-ffp-contract=off;-fno-lto"
      )
      set_source_files_properties(
        tvb/simulator/backend/cpp/tvb_isa_avx2.cpp
        PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mno-avx512f;-mno-fma;-ffp-contract=off;-fno-lto"
      )
    endif()
    if(TVB_CPP_SANITIZERS)
      target_compile_options(tvb_ir_unit_tests PRIVATE
        -fsanitize=address,undefined -fno-omit-frame-pointer
      )
      target_link_options(tvb_ir_unit_tests PRIVATE
        -fsanitize=address,undefined
      )
    endif()
  endif()
  add_test(NAME tvb_ir_unit_tests COMMAND tvb_ir_unit_tests)

  add_executable(tvb_cde_unit_tests
    tvb/simulator/backend/cpp/tests/test_tvb_cde_unit.cpp
  )
  set_target_properties(tvb_cde_unit_tests PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
  )
  target_include_directories(tvb_cde_unit_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tvb/simulator/backend/cpp
  )
  if(TARGET Threads::Threads)
    target_link_libraries(tvb_cde_unit_tests PRIVATE Threads::Threads)
  endif()
  if(MSVC)
    target_compile_options(tvb_cde_unit_tests PRIVATE /O2 /fp:precise /wd4068 /GL-)
  else()
    target_compile_options(tvb_cde_unit_tests PRIVATE
      -O2 -ffp-contract=off -Wno-unknown-pragmas ${_tvb_test_omp_simd}
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
      target_compile_options(tvb_cde_unit_tests PRIVATE -Werror=c++20-extensions)
    endif()
    if(EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
      target_compile_options(tvb_cde_unit_tests PRIVATE -msimd128 -fexceptions)
      target_link_options(tvb_cde_unit_tests PRIVATE -fexceptions)
    endif()
    if(TVB_CPP_SANITIZERS)
      target_compile_options(tvb_cde_unit_tests PRIVATE
        -fsanitize=address,undefined -fno-omit-frame-pointer
      )
      target_link_options(tvb_cde_unit_tests PRIVATE
        -fsanitize=address,undefined
      )
    endif()
  endif()
  add_test(NAME tvb_cde_unit_tests COMMAND tvb_cde_unit_tests)

  add_executable(tvb_gdist_unit_tests
    tvb/simulator/backend/cpp/tests/test_tvb_gdist_unit.cpp
  )
  set_target_properties(tvb_gdist_unit_tests PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
  )
  target_include_directories(tvb_gdist_unit_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tvb/simulator/backend/cpp
  )
  if(TARGET Threads::Threads)
    target_link_libraries(tvb_gdist_unit_tests PRIVATE Threads::Threads)
  endif()
  if(MSVC)
    target_compile_options(tvb_gdist_unit_tests PRIVATE /O2 /fp:precise /wd4068 /GL-)
  else()
    target_compile_options(tvb_gdist_unit_tests PRIVATE
      -O2 -ffp-contract=off -Wno-unknown-pragmas ${_tvb_test_omp_simd}
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
      target_compile_options(tvb_gdist_unit_tests PRIVATE -Werror=c++20-extensions)
    endif()
    if(EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
      target_compile_options(tvb_gdist_unit_tests PRIVATE -msimd128 -fexceptions)
      target_link_options(tvb_gdist_unit_tests PRIVATE -fexceptions)
    endif()
    if(TVB_CPP_SANITIZERS)
      target_compile_options(tvb_gdist_unit_tests PRIVATE
        -fsanitize=address,undefined -fno-omit-frame-pointer
      )
      target_link_options(tvb_gdist_unit_tests PRIVATE
        -fsanitize=address,undefined
      )
    endif()
  endif()
  add_test(NAME tvb_gdist_unit_tests COMMAND tvb_gdist_unit_tests)
endif()
