cmake_minimum_required(VERSION 3.19...3.26)

project(tvb_cpp VERSION 3.0.0 LANGUAGES C CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# Options (preserve parent-defined values when included via add_subdirectory)
# ---------------------------------------------------------------------------
if(NOT DEFINED TVB_ENABLE_BLAS)
  option(TVB_ENABLE_BLAS
    "Enable Apple Accelerate / CBLAS GEMM dispatch in tvb::core"
    ON)
endif()
if(NOT DEFINED TVB_CPP_NATIVE_ARCH)
  option(TVB_CPP_NATIVE_ARCH
    "Optimize TVB C++ SDK for build host CPU (-march=native)"
    OFF)
endif()
if(NOT DEFINED TVB_CPP_MULTI_ISA)
  option(TVB_CPP_MULTI_ISA
    "Compile SSE4.2 + AVX2 kernel TUs with runtime dispatch on portable x86_64 builds"
    ON)
endif()
if(NOT DEFINED TVB_CPP_SANITIZERS)
  option(TVB_CPP_SANITIZERS
    "Enable ASan/UBSan on standalone C++ unit tests"
    OFF)
endif()
if(NOT DEFINED TVB_CPP_BUILD_TESTS)
  option(TVB_CPP_BUILD_TESTS
    "Build standalone pure-C++ unit tests via CTest"
    OFF)
endif()
if(NOT DEFINED TVB_CPP_LTO)
  set(TVB_CPP_LTO "AUTO" CACHE STRING
    "LTO mode for TVB C++ targets (AUTO|OFF|THIN|FULL)")
  set_property(CACHE TVB_CPP_LTO PROPERTY STRINGS AUTO OFF THIN FULL)
endif()
if(NOT DEFINED TVB_INSTALL_CPP_SDK)
  option(TVB_INSTALL_CPP_SDK
    "Install freestanding TVB C++ SDK headers, static libraries, and CMake config"
    OFF)
endif()
if(NOT DEFINED TVB_CPP_BUILD_DOCS)
  option(TVB_CPP_BUILD_DOCS
    "Build freestanding C++ SDK API documentation (Doxygen or MrDocs)"
    OFF)
endif()

string(TOUPPER "${TVB_CPP_LTO}" _tvb_cpp_lto_mode)
if(NOT _tvb_cpp_lto_mode MATCHES "^(AUTO|OFF|THIN|FULL)$")
  message(FATAL_ERROR
    "Invalid TVB_CPP_LTO='${TVB_CPP_LTO}' (expected AUTO, OFF, THIN, or FULL)")
endif()

# Default macOS deployment target when unset so C++17 aligned new / filesystem work.
if(APPLE AND NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET AND NOT DEFINED ENV{MACOSX_DEPLOYMENT_TARGET})
  set(_tvb_cpp_osx_arch "${CMAKE_OSX_ARCHITECTURES}")
  if(NOT _tvb_cpp_osx_arch)
    set(_tvb_cpp_osx_arch "${CMAKE_HOST_SYSTEM_PROCESSOR}")
  endif()
  if(_tvb_cpp_osx_arch MATCHES "arm64")
    set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "Minimum macOS deployment version")
  else()
    set(CMAKE_OSX_DEPLOYMENT_TARGET "10.15" CACHE STRING "Minimum macOS deployment version")
  endif()
endif()

# ---------------------------------------------------------------------------
# x86_64 multi-ISA detection
# ---------------------------------------------------------------------------
set(_tvb_cpp_proc "${CMAKE_SYSTEM_PROCESSOR}")
if(NOT _tvb_cpp_proc)
  set(_tvb_cpp_proc "${CMAKE_HOST_SYSTEM_PROCESSOR}")
endif()
set(_tvb_cpp_is_x86_64 OFF)
if(NOT EMSCRIPTEN AND NOT CMAKE_SYSTEM_NAME STREQUAL "Emscripten" AND CMAKE_SIZEOF_VOID_P EQUAL 8)
  if(CMAKE_OSX_ARCHITECTURES)
    list(LENGTH CMAKE_OSX_ARCHITECTURES _tvb_cpp_n_osx_arches)
    if(_tvb_cpp_n_osx_arches EQUAL 1 AND CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
      set(_tvb_cpp_is_x86_64 ON)
    endif()
  elseif(_tvb_cpp_proc MATCHES "^(x86_64|AMD64|amd64)$")
    set(_tvb_cpp_is_x86_64 ON)
  endif()
endif()
set(_tvb_cpp_use_multi_isa_x86 OFF)
if(_tvb_cpp_is_x86_64 AND TVB_CPP_MULTI_ISA AND NOT TVB_CPP_NATIVE_ARCH)
  set(_tvb_cpp_use_multi_isa_x86 ON)
endif()

set(_tvb_cpp_is_emscripten OFF)
if(EMSCRIPTEN OR CMAKE_SYSTEM_NAME STREQUAL "Emscripten")
  set(_tvb_cpp_is_emscripten ON)
endif()

set(_tvb_cpp_is_apple_native OFF)
if(APPLE AND NOT _tvb_cpp_is_emscripten)
  set(_tvb_cpp_is_apple_native ON)
  enable_language(OBJCXX)
endif()

if(NOT _tvb_cpp_is_emscripten)
  find_package(Threads REQUIRED)
endif()

# ---------------------------------------------------------------------------
# LTO policy resolution
# ---------------------------------------------------------------------------
set(_tvb_cpp_enable_ipo OFF)
set(_tvb_cpp_thin_lto_flag OFF)
if(NOT _tvb_cpp_is_emscripten AND NOT _tvb_cpp_lto_mode STREQUAL "OFF")
  if(_tvb_cpp_lto_mode STREQUAL "THIN")
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$" AND NOT MSVC)
      set(_tvb_cpp_thin_lto_flag ON)
    else()
      include(CheckIPOSupported)
      check_ipo_supported(RESULT _tvb_cpp_ipo_ok OUTPUT _tvb_cpp_ipo_err LANGUAGES CXX)
      if(_tvb_cpp_ipo_ok)
        set(_tvb_cpp_enable_ipo ON)
      endif()
    endif()
  elseif(_tvb_cpp_lto_mode STREQUAL "FULL")
    include(CheckIPOSupported)
    check_ipo_supported(RESULT _tvb_cpp_ipo_ok OUTPUT _tvb_cpp_ipo_err LANGUAGES CXX)
    if(_tvb_cpp_ipo_ok)
      set(_tvb_cpp_enable_ipo ON)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$" AND NOT MSVC)
      message(WARNING "TVB_CPP_LTO=FULL requested but CheckIPOSupported failed: ${_tvb_cpp_ipo_err}")
    endif()
  elseif(_tvb_cpp_lto_mode STREQUAL "AUTO")
    if(NOT TVB_CPP_SANITIZERS)
      include(CheckIPOSupported)
      check_ipo_supported(RESULT _tvb_cpp_ipo_ok OUTPUT _tvb_cpp_ipo_err LANGUAGES CXX)
      if(_tvb_cpp_ipo_ok)
        set(_tvb_cpp_enable_ipo ON)
      endif()
    endif()
  endif()
endif()

get_directory_property(_tvb_cpp_has_parent PARENT_DIRECTORY)
if(_tvb_cpp_has_parent)
  set(_tvb_cpp_enable_ipo "${_tvb_cpp_enable_ipo}" PARENT_SCOPE)
  set(_tvb_cpp_thin_lto_flag "${_tvb_cpp_thin_lto_flag}" PARENT_SCOPE)
endif()

# ---------------------------------------------------------------------------
# Vendored hardened AUTO2000 C continuation core (BSD-3-Clause; no STATIC_ALLOC)
# ---------------------------------------------------------------------------
set(_tvb_cpp_auto2000_dir "${CMAKE_CURRENT_SOURCE_DIR}/third_party/auto2000")
set(_tvb_cpp_auto2000_sources
  "${_tvb_cpp_auto2000_dir}/auto.c"
  "${_tvb_cpp_auto2000_dir}/auto2000_runtime.c"
  "${_tvb_cpp_auto2000_dir}/autlib1.c"
  "${_tvb_cpp_auto2000_dir}/autlib2.c"
  "${_tvb_cpp_auto2000_dir}/autlib3.c"
  "${_tvb_cpp_auto2000_dir}/autlib4.c"
  "${_tvb_cpp_auto2000_dir}/autlib5.c"
  "${_tvb_cpp_auto2000_dir}/conpar.c"
  "${_tvb_cpp_auto2000_dir}/dmatrix.c"
  "${_tvb_cpp_auto2000_dir}/eispack.c"
  "${_tvb_cpp_auto2000_dir}/reduce.c"
  "${_tvb_cpp_auto2000_dir}/setubv.c"
  "${_tvb_cpp_auto2000_dir}/libf2c/cabs.c"
  "${_tvb_cpp_auto2000_dir}/libf2c/d_imag.c"
  "${_tvb_cpp_auto2000_dir}/libf2c/d_lg10.c"
  "${_tvb_cpp_auto2000_dir}/libf2c/d_sign.c"
  "${_tvb_cpp_auto2000_dir}/libf2c/i_dnnt.c"
  "${_tvb_cpp_auto2000_dir}/libf2c/i_nint.c"
  "${_tvb_cpp_auto2000_dir}/libf2c/pow_dd.c"
  "${_tvb_cpp_auto2000_dir}/libf2c/pow_di.c"
  "${_tvb_cpp_auto2000_dir}/libf2c/pow_ii.c"
  "${_tvb_cpp_auto2000_dir}/libf2c/r_lg10.c"
  "${_tvb_cpp_auto2000_dir}/libf2c/z_abs.c"
  "${_tvb_cpp_auto2000_dir}/libf2c/z_exp.c"
  "${_tvb_cpp_auto2000_dir}/libf2c/z_log.c"
)

include(GNUInstallDirs)

add_library(tvb_auto2000 STATIC ${_tvb_cpp_auto2000_sources})
set_target_properties(tvb_auto2000 PROPERTIES
  EXPORT_NAME auto2000
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(tvb_auto2000 PUBLIC
  $<BUILD_INTERFACE:${_tvb_cpp_auto2000_dir}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/tvb/third_party/auto2000>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/tvb/third_party>
)
if(MSVC)
  target_compile_options(tvb_auto2000 PRIVATE /O2 /fp:precise /W0)
elseif(_tvb_cpp_is_emscripten)
  target_compile_options(tvb_auto2000 PRIVATE -O2 -ffp-contract=off -fPIC -fexceptions -w)
else()
  target_compile_options(tvb_auto2000 PRIVATE -O2 -ffp-contract=off -w)
endif()

if(TVB_CPP_BUILD_TESTS AND TVB_CPP_SANITIZERS AND NOT MSVC AND NOT _tvb_cpp_is_emscripten)
  # Separate sanitized AUTO2000 archive for unit tests so TVB_CPP_SANITIZERS
  # never taints non-sanitized consumers of tvb_auto2000.
  add_library(tvb_auto2000_san STATIC ${_tvb_cpp_auto2000_sources})
  set_target_properties(tvb_auto2000_san PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
  )
  target_include_directories(tvb_auto2000_san PUBLIC
    $<BUILD_INTERFACE:${_tvb_cpp_auto2000_dir}/include>
  )
  target_compile_options(tvb_auto2000_san PRIVATE
    -O2 -ffp-contract=off -w -fsanitize=address,undefined -fno-omit-frame-pointer
  )
endif()

# ---------------------------------------------------------------------------
# Common C++17 target configuration helper
# ---------------------------------------------------------------------------
set(_tvb_cpp_omp_simd "")
set(_tvb_cpp_werror_cxx20 "")
if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$" AND NOT MSVC)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-Werror=c++20-extensions" _tvb_cpp_have_werror_cxx20)
  if(_tvb_cpp_have_werror_cxx20)
    set(_tvb_cpp_werror_cxx20 "-Werror=c++20-extensions")
  endif()
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(_tvb_cpp_omp_simd "-fopenmp-simd")
  else()
    check_cxx_compiler_flag("-fopenmp-simd" _tvb_cpp_have_omp_simd)
    if(_tvb_cpp_have_omp_simd)
      set(_tvb_cpp_omp_simd "-fopenmp-simd")
    endif()
  endif()
endif()

function(_tvb_cpp_configure_cxx_target tgt)
  set_target_properties(${tgt} PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
  )
  if(_tvb_cpp_enable_ipo)
    set_target_properties(${tgt} PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
  endif()
  if(_tvb_cpp_is_emscripten)
    target_compile_options(${tgt} PRIVATE
      -O3 -funroll-loops -ffp-contract=off -msimd128 -fPIC -fexceptions -Wno-unknown-pragmas
    )
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(${tgt} PRIVATE
      -O3 -funroll-loops -fopenmp-simd -ffp-contract=off ${_tvb_cpp_werror_cxx20}
    )
    if(TVB_CPP_NATIVE_ARCH AND NOT CMAKE_CROSSCOMPILING)
      target_compile_options(${tgt} PRIVATE -march=native)
    endif()
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$" AND NOT MSVC)
    target_compile_options(${tgt} PRIVATE
      -O3 -funroll-loops -ffp-contract=off -Wno-unknown-pragmas ${_tvb_cpp_werror_cxx20}
    )
    if(_tvb_cpp_omp_simd)
      target_compile_options(${tgt} PRIVATE ${_tvb_cpp_omp_simd})
    endif()
    set(_n_osx_arches 0)
    if(CMAKE_OSX_ARCHITECTURES)
      list(LENGTH CMAKE_OSX_ARCHITECTURES _n_osx_arches)
    endif()
    if(TVB_CPP_NATIVE_ARCH AND NOT CMAKE_CROSSCOMPILING AND _n_osx_arches LESS_EQUAL 1)
      target_compile_options(${tgt} PRIVATE -march=native)
    endif()
    if(_tvb_cpp_thin_lto_flag)
      target_compile_options(${tgt} PRIVATE -flto=thin)
      target_link_options(${tgt} INTERFACE -flto=thin)
    endif()
  elseif(MSVC)
    target_compile_options(${tgt} PRIVATE /O2 /fp:precise /wd4068)
  endif()
  if(TVB_CPP_SANITIZERS AND NOT MSVC AND NOT _tvb_cpp_is_emscripten)
    target_compile_options(${tgt} PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer
    )
    target_link_options(${tgt} INTERFACE -fsanitize=address,undefined)
  endif()
endfunction()

# ---------------------------------------------------------------------------
# Domain static PIC libraries & tvb::* aliases
# ---------------------------------------------------------------------------

# 1. tvb::core
add_library(tvb_core STATIC
  src/tvb_core.cpp
  src/thread_pool.cpp
)
add_library(tvb::core ALIAS tvb_core)
set_target_properties(tvb_core PROPERTIES EXPORT_NAME core)
_tvb_cpp_configure_cxx_target(tvb_core)
target_include_directories(tvb_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
if(TARGET Threads::Threads)
  target_link_libraries(tvb_core PUBLIC Threads::Threads)
endif()
set(_tvb_need_blas_dep FALSE)
if(TVB_ENABLE_BLAS AND NOT _tvb_cpp_is_emscripten)
  if(APPLE)
    target_compile_definitions(tvb_core PRIVATE TVB_HAVE_CBLAS=1)
    target_link_libraries(tvb_core PRIVATE "-framework Accelerate")
  elseif(NOT MSVC)
    find_package(BLAS QUIET)
    if(BLAS_FOUND)
      include(CheckCXXSourceCompiles)
      set(CMAKE_REQUIRED_LIBRARIES BLAS::BLAS)
      check_cxx_source_compiles("
        #include <cblas.h>
        int main() {
          float a = 1.0f, b = 1.0f, c = 0.0f;
          double da = 1.0, db = 1.0, dc = 0.0;
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 1, 1, 1, 1.0f, &a, 1, &b, 1, 0.0f, &c, 1);
          cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 1, 1, 1, 1.0, &da, 1, &db, 1, 0.0, &dc, 1);
          return 0;
        }
      " _tvb_have_cblas_h)
      unset(CMAKE_REQUIRED_LIBRARIES)
      if(_tvb_have_cblas_h)
        target_compile_definitions(tvb_core PRIVATE TVB_HAVE_CBLAS=1)
        target_link_libraries(tvb_core PRIVATE BLAS::BLAS)
        set(_tvb_need_blas_dep TRUE)
      endif()
    endif()
  endif()
endif()

# 2. tvb::models
add_library(tvb_models STATIC
  src/tvb_models.cpp
  src/expr_vm.cpp
)
add_library(tvb::models ALIAS tvb_models)
set_target_properties(tvb_models PROPERTIES EXPORT_NAME models)
_tvb_cpp_configure_cxx_target(tvb_models)
target_link_libraries(tvb_models PUBLIC tvb_core)

# Multi-ISA x86_64 runtime-dispatched dfun kernels (SSE4.2 / AVX2)
if(_tvb_cpp_use_multi_isa_x86)
  target_sources(tvb_models PRIVATE
    src/tvb_isa_sse42.cpp
    src/tvb_isa_avx2.cpp
  )
  target_compile_definitions(tvb_models PUBLIC TVB_MULTI_ISA_X86=1)
  if(MSVC)
    set_source_files_properties(
      src/tvb_isa_sse42.cpp
      PROPERTIES COMPILE_OPTIONS "/O2;/fp:precise;/wd4068;/GL-"
    )
    set_source_files_properties(
      src/tvb_isa_avx2.cpp
      PROPERTIES COMPILE_OPTIONS "/O2;/arch:AVX2;/fp:precise;/wd4068;/GL-"
    )
  else()
    set_source_files_properties(
      src/tvb_isa_sse42.cpp
      PROPERTIES COMPILE_OPTIONS "-O3;-msse4.2;-mno-avx;-mno-fma;-ffp-contract=off;-fno-lto"
    )
    set_source_files_properties(
      src/tvb_isa_avx2.cpp
      PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mno-avx512f;-mno-fma;-ffp-contract=off;-fno-lto"
    )
  endif()
endif()

# Generated dfun dependency hook (from parent tvb_library/CMakeLists.txt or explicit vars)
set(_tvb_cpp_gen_inc "")
set(_tvb_cpp_gen_srcs "")
set(_tvb_cpp_gen_kern "")
if(TVB_CPP_GEN_INCLUDE_DIR)
  set(_tvb_cpp_gen_inc "${TVB_CPP_GEN_INCLUDE_DIR}")
  if(TVB_CPP_GEN_SOURCES)
    set(_tvb_cpp_gen_srcs ${TVB_CPP_GEN_SOURCES})
  elseif(EXISTS "${_tvb_cpp_gen_inc}/models_gen.cpp" AND EXISTS "${_tvb_cpp_gen_inc}/models_meta_gen.cpp")
    set(_tvb_cpp_gen_srcs
      "${_tvb_cpp_gen_inc}/models_gen.cpp"
      "${_tvb_cpp_gen_inc}/models_meta_gen.cpp"
    )
  endif()
  if(EXISTS "${_tvb_cpp_gen_inc}/models_kernels_gen.hpp")
    set(_tvb_cpp_gen_kern "${_tvb_cpp_gen_inc}/models_kernels_gen.hpp")
  endif()
elseif(DEFINED _tvb_have_gen_models AND _tvb_have_gen_models)
  set(_tvb_cpp_gen_inc "${_tvb_gen_include_dir}")
  set(_tvb_cpp_gen_srcs "${_tvb_gen_cpp}" "${_tvb_gen_meta_cpp}")
  set(_tvb_cpp_gen_kern "${_tvb_gen_kernels}")
elseif(NOT _tvb_cpp_has_parent)
  set(_tvb_cpp_default_gen "${CMAKE_CURRENT_SOURCE_DIR}/../generated")
  if(EXISTS "${_tvb_cpp_default_gen}/models_gen.cpp" AND
     EXISTS "${_tvb_cpp_default_gen}/models_meta_gen.cpp" AND
     EXISTS "${_tvb_cpp_default_gen}/models_kernels_gen.hpp" AND
     EXISTS "${_tvb_cpp_default_gen}/models_manifest.json")
    message(STATUS "TVB C++ SDK standalone build: auto-detected generated dfuns in ${_tvb_cpp_default_gen}")
    set(_tvb_cpp_gen_inc "${_tvb_cpp_default_gen}")
    set(_tvb_cpp_gen_srcs
      "${_tvb_cpp_default_gen}/models_gen.cpp"
      "${_tvb_cpp_default_gen}/models_meta_gen.cpp"
    )
    set(_tvb_cpp_gen_kern "${_tvb_cpp_default_gen}/models_kernels_gen.hpp")
  else()
    message(WARNING
      "TVB C++ SDK standalone build found no generated model kernels "
      "(TVB_CPP_GEN_INCLUDE_DIR is unset and ${_tvb_cpp_default_gen} is incomplete/absent). "
      "Building without built-in generated models (ExprVm-only mode).")
  endif()
endif()

if(_tvb_cpp_gen_inc AND _tvb_cpp_gen_srcs)
  if(TARGET tvb_cpp_generated_dfuns)
    add_dependencies(tvb_models tvb_cpp_generated_dfuns)
  endif()
  target_sources(tvb_models PRIVATE ${_tvb_cpp_gen_srcs})
  target_include_directories(tvb_models PUBLIC
    $<BUILD_INTERFACE:${_tvb_cpp_gen_inc}>
  )
  target_compile_definitions(tvb_models PUBLIC
    TVB_HAVE_BUILTIN_GEN=1
    TVB_HAVE_GEN_KERNELS_HPP=1
  )
  if(_tvb_cpp_gen_kern)
    set_property(
      SOURCE src/tvb_models.cpp
      APPEND PROPERTY OBJECT_DEPENDS "${_tvb_cpp_gen_kern}"
    )
    if(_tvb_cpp_use_multi_isa_x86)
      set_property(
        SOURCE src/tvb_isa_sse42.cpp src/tvb_isa_avx2.cpp
        APPEND PROPERTY OBJECT_DEPENDS "${_tvb_cpp_gen_kern}"
      )
    endif()
  endif()
endif()

# 3. tvb::gpu
set(_tvb_shader_archive_bin
  "${CMAKE_CURRENT_SOURCE_DIR}/../tvb/simulator/backend/cpp/shaders_wgsl/tvb_gpu_shaders.bin"
)
add_library(tvb_gpu STATIC src/tvb_gpu.cpp)
add_library(tvb::gpu ALIAS tvb_gpu)
set_target_properties(tvb_gpu PROPERTIES EXPORT_NAME gpu)
_tvb_cpp_configure_cxx_target(tvb_gpu)
target_link_libraries(tvb_gpu PUBLIC tvb_core)
if(NOT _tvb_cpp_is_emscripten)
  target_sources(tvb_gpu PRIVATE
    src/shader_archive.cpp
  )
  if(TVB_INSTALL_CPP_SDK)
    target_compile_definitions(tvb_gpu PRIVATE
      "TVB_GPU_SHADER_ARCHIVE_INSTALL_PATH=\"${CMAKE_INSTALL_FULL_DATADIR}/tvb/tvb_gpu_shaders.bin\""
    )
  endif()
  if((TVB_CPP_BUILD_TESTS OR NOT SKBUILD) AND EXISTS "${_tvb_shader_archive_bin}")
    target_compile_definitions(tvb_gpu PRIVATE
      "TVB_GPU_SHADER_ARCHIVE_FALLBACK_PATH=\"${_tvb_shader_archive_bin}\""
    )
  endif()
  if(CMAKE_DL_LIBS)
    target_link_libraries(tvb_gpu PUBLIC ${CMAKE_DL_LIBS})
  endif()
endif()
if(_tvb_cpp_is_apple_native)
  target_link_libraries(tvb_gpu PUBLIC "-framework Metal" "-framework Foundation")
endif()

# 4. tvb::sim
add_library(tvb_sim STATIC
  src/tvb_sim.cpp
  src/mosaic_builder.cpp
  src/network_session.cpp
  src/tvb_runner.cpp
  src/tvb_sweep.cpp
  src/tvb_sweep_worker.cpp
  src/tvb_features.cpp
  src/compiled_network.cpp
  src/gpu_sweep_plan.cpp
)
add_library(tvb::sim ALIAS tvb_sim)
set_target_properties(tvb_sim PROPERTIES EXPORT_NAME sim)
_tvb_cpp_configure_cxx_target(tvb_sim)
if(TARGET tvb_cpp_generated_dfuns)
  add_dependencies(tvb_sim tvb_cpp_generated_dfuns)
endif()
if(_tvb_cpp_gen_kern)
  set_property(
    SOURCE src/tvb_sim.cpp src/tvb_runner.cpp src/tvb_sweep.cpp src/tvb_sweep_worker.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${_tvb_cpp_gen_kern}"
  )
endif()
if(_tvb_cpp_is_apple_native)
  set_target_properties(tvb_sim PROPERTIES
    OBJCXX_STANDARD 17
    OBJCXX_STANDARD_REQUIRED ON
    OBJCXX_EXTENSIONS OFF
  )
  target_sources(tvb_sim PRIVATE
    src/tvb_sweep_metal.mm
  )
  set_source_files_properties(
    src/tvb_sweep_metal.mm
    PROPERTIES COMPILE_FLAGS "-fno-objc-arc"
  )
  if(_tvb_cpp_gen_kern)
    set_property(
      SOURCE src/tvb_sweep_metal.mm
      APPEND PROPERTY OBJECT_DEPENDS "${_tvb_cpp_gen_kern}"
    )
  endif()
endif()
target_link_libraries(tvb_sim PUBLIC tvb_models tvb_gpu tvb_gdist)

# 5. tvb::fit
add_library(tvb_fit STATIC
  src/tvb_fit.cpp
  src/tvb_adjoint.cpp
  src/tvb_adjoint_projections.cpp
  src/tvb_adjoint_monitors.cpp
  src/tvb_fit_targets.cpp
  src/tvb_stan.cpp
  src/tvb_posteriors.cpp
)
add_library(tvb::fit ALIAS tvb_fit)
set_target_properties(tvb_fit PROPERTIES EXPORT_NAME fit)
_tvb_cpp_configure_cxx_target(tvb_fit)
if(TARGET tvb_cpp_generated_dfuns)
  add_dependencies(tvb_fit tvb_cpp_generated_dfuns)
endif()
if(_tvb_cpp_gen_kern)
  set_property(
    SOURCE src/tvb_adjoint.cpp src/tvb_adjoint_projections.cpp src/tvb_fit.cpp src/tvb_posteriors.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${_tvb_cpp_gen_kern}"
  )
endif()
target_link_libraries(tvb_fit PUBLIC tvb_sim)

# 6. tvb::bifurcation
add_library(tvb_bifurcation STATIC
  src/tvb_bifurcation.cpp
  src/prc_engine.cpp
  src/phase_plane_engine.cpp
)
add_library(tvb::bifurcation ALIAS tvb_bifurcation)
set_target_properties(tvb_bifurcation PROPERTIES EXPORT_NAME bifurcation)
_tvb_cpp_configure_cxx_target(tvb_bifurcation)
if(TARGET tvb_cpp_generated_dfuns)
  add_dependencies(tvb_bifurcation tvb_cpp_generated_dfuns)
endif()
if(_tvb_cpp_gen_kern)
  set_property(
    SOURCE src/tvb_bifurcation.cpp src/prc_engine.cpp src/phase_plane_engine.cpp
    APPEND PROPERTY OBJECT_DEPENDS "${_tvb_cpp_gen_kern}"
  )
endif()
if(TARGET tvb_auto2000_san)
  target_link_libraries(tvb_bifurcation PUBLIC
    tvb_models
    "$<BUILD_INTERFACE:$<IF:$<BOOL:$<TARGET_PROPERTY:TVB_USE_SANITIZED_AUTO2000>>,tvb_auto2000_san,tvb_auto2000>>"
    "$<INSTALL_INTERFACE:tvb::auto2000>"
  )
else()
  target_link_libraries(tvb_bifurcation PUBLIC tvb_models tvb_auto2000)
endif()

# 7. tvb::ml
add_library(tvb_ml STATIC
  src/tvb_ml.cpp
  src/dl_tape.cpp
)
add_library(tvb::ml ALIAS tvb_ml)
set_target_properties(tvb_ml PROPERTIES EXPORT_NAME ml)
_tvb_cpp_configure_cxx_target(tvb_ml)
target_link_libraries(tvb_ml PUBLIC tvb_core tvb_gpu)

# 8. tvb::sbi
add_library(tvb_sbi STATIC src/tvb_sbi.cpp)
add_library(tvb::sbi ALIAS tvb_sbi)
set_target_properties(tvb_sbi PROPERTIES EXPORT_NAME sbi)
_tvb_cpp_configure_cxx_target(tvb_sbi)
target_link_libraries(tvb_sbi PUBLIC tvb_fit tvb_ml)

# 9. tvb::gdist
add_library(tvb_gdist STATIC src/tvb_gdist.cpp)
add_library(tvb::gdist ALIAS tvb_gdist)
set_target_properties(tvb_gdist PROPERTIES EXPORT_NAME gdist)
_tvb_cpp_configure_cxx_target(tvb_gdist)
target_link_libraries(tvb_gdist PUBLIC tvb_core)
target_include_directories(tvb_gdist PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/tvb/third_party>
)

# ---------------------------------------------------------------------------
# Standalone pure-C++ unit tests via CTest
# ---------------------------------------------------------------------------
if(TVB_CPP_BUILD_TESTS)
  enable_testing()

  function(_tvb_cpp_configure_test_target exe_name)
    set_target_properties(${exe_name} PROPERTIES
      CXX_STANDARD 17
      CXX_STANDARD_REQUIRED ON
      CXX_EXTENSIONS OFF
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    if(MSVC)
      target_compile_options(${exe_name} PRIVATE /O2 /fp:precise /wd4068 /GL-)
    else()
      target_compile_options(${exe_name} PRIVATE
        -O2 -ffp-contract=off -Wno-unknown-pragmas ${_tvb_cpp_omp_simd} ${_tvb_cpp_werror_cxx20}
      )
      if(_tvb_cpp_is_emscripten)
        target_compile_options(${exe_name} PRIVATE -msimd128 -fexceptions)
        target_link_options(${exe_name} PRIVATE -fexceptions)
      elseif(TVB_CPP_SANITIZERS)
        target_compile_options(${exe_name} PRIVATE
          -fsanitize=address,undefined -fno-omit-frame-pointer
        )
        target_link_options(${exe_name} PRIVATE
          -fsanitize=address,undefined
        )
      endif()
    endif()
    add_test(NAME ${exe_name} COMMAND ${exe_name})
  endfunction()

  add_executable(tvb_unit_tests tests/test_tvb_unit.cpp)
  target_link_libraries(tvb_unit_tests PRIVATE tvb::fit)
  _tvb_cpp_configure_test_target(tvb_unit_tests)

  add_executable(tvb_ir_unit_tests tests/test_tvb_ir_unit.cpp)
  if(TARGET tvb_auto2000_san)
    set_target_properties(tvb_ir_unit_tests PROPERTIES TVB_USE_SANITIZED_AUTO2000 TRUE)
  endif()
  target_link_libraries(tvb_ir_unit_tests PRIVATE tvb::sbi tvb::bifurcation)
  if(TARGET tvb_cpp_generated_dfuns)
    add_dependencies(tvb_ir_unit_tests tvb_cpp_generated_dfuns)
  endif()
  if(_tvb_cpp_gen_kern)
    set_property(
      SOURCE tests/test_tvb_ir_unit.cpp
      APPEND PROPERTY OBJECT_DEPENDS "${_tvb_cpp_gen_kern}"
    )
  endif()
  _tvb_cpp_configure_test_target(tvb_ir_unit_tests)

  add_executable(tvb_cde_unit_tests tests/test_tvb_cde_unit.cpp)
  target_link_libraries(tvb_cde_unit_tests PRIVATE tvb::sbi)
  _tvb_cpp_configure_test_target(tvb_cde_unit_tests)

  add_executable(tvb_gdist_unit_tests tests/test_tvb_gdist_unit.cpp)
  target_link_libraries(tvb_gdist_unit_tests PRIVATE tvb::gdist)
  _tvb_cpp_configure_test_target(tvb_gdist_unit_tests)

  add_executable(tvb_workflow_unit_tests tests/test_tvb_workflow_unit.cpp)
  target_link_libraries(tvb_workflow_unit_tests PRIVATE tvb::sbi tvb::bifurcation)
  if(TARGET tvb_cpp_generated_dfuns)
    add_dependencies(tvb_workflow_unit_tests tvb_cpp_generated_dfuns)
  endif()
  if(TARGET tvb_auto2000_san)
    set_target_properties(tvb_workflow_unit_tests PROPERTIES
      TVB_USE_SANITIZED_AUTO2000 TRUE
    )
  endif()
  if(_tvb_cpp_gen_kern)
    set_property(
      SOURCE tests/test_tvb_workflow_unit.cpp
      APPEND PROPERTY OBJECT_DEPENDS "${_tvb_cpp_gen_kern}"
    )
  endif()
  _tvb_cpp_configure_test_target(tvb_workflow_unit_tests)
endif()

# ---------------------------------------------------------------------------
# Freestanding C++ SDK install rules
# ---------------------------------------------------------------------------
if(TVB_INSTALL_CPP_SDK)
  include(CMakePackageConfigHelpers)

  if(EXISTS "${_tvb_shader_archive_bin}")
    install(FILES "${_tvb_shader_archive_bin}"
      DESTINATION "${CMAKE_INSTALL_DATADIR}/tvb"
    )
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/models/catalog/stock_models.json")
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/models/catalog/stock_models.json"
      DESTINATION "${CMAKE_INSTALL_DATADIR}/tvb/models/catalog"
    )
  endif()

  install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/tvb"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  )
  if(_tvb_cpp_gen_kern)
    install(FILES "${_tvb_cpp_gen_kern}"
      DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )
  endif()
  install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/third_party/geodesic"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/tvb/third_party"
  )
  install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/third_party/auto2000/include/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/tvb/third_party/auto2000"
  )

  install(TARGETS
    tvb_auto2000
    tvb_core
    tvb_models
    tvb_gpu
    tvb_sim
    tvb_fit
    tvb_bifurcation
    tvb_ml
    tvb_sbi
    tvb_gdist
    EXPORT tvbTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  )

  install(EXPORT tvbTargets
    FILE tvbTargets.cmake
    NAMESPACE tvb::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/tvb"
  )

  configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tvbConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/tvbConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/tvb"
  )
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/tvbConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
  )
  install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/tvbConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/tvbConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/tvb"
  )
endif()

# ---------------------------------------------------------------------------
# Optional Doxygen / MrDocs C++ API documentation target
# ---------------------------------------------------------------------------
if(TVB_CPP_BUILD_DOCS)
  find_program(_tvb_doxygen_exe NAMES doxygen)
  find_program(_tvb_mrdocs_exe NAMES mrdocs)
  if(_tvb_doxygen_exe)
    set(_tvb_doxyfile_cfg "${CMAKE_CURRENT_BINARY_DIR}/Doxyfile.cmake")
    file(WRITE "${_tvb_doxyfile_cfg}"
      "@INCLUDE = \"${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile\"\n"
      "OUTPUT_DIRECTORY = \"${CMAKE_CURRENT_BINARY_DIR}/doxygen\"\n"
    )
    add_custom_target(tvb_cpp_docs
      COMMAND "${_tvb_doxygen_exe}" "${_tvb_doxyfile_cfg}"
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
      COMMENT "Generating TVB C++ SDK API documentation with Doxygen"
      VERBATIM
    )
    if(TARGET tvb_cpp_generated_dfuns)
      add_dependencies(tvb_cpp_docs tvb_cpp_generated_dfuns)
    endif()
  elseif(_tvb_mrdocs_exe)
    add_custom_target(tvb_cpp_docs
      COMMAND "${_tvb_mrdocs_exe}"
        "--config=${CMAKE_CURRENT_SOURCE_DIR}/mrdocs.yml"
        "--compilation-database=${CMAKE_BINARY_DIR}/compile_commands.json"
        "--output=${CMAKE_CURRENT_BINARY_DIR}/mrdocs-html"
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
      COMMENT "Generating TVB C++ SDK API documentation with MrDocs"
      VERBATIM
    )
    if(TARGET tvb_cpp_generated_dfuns)
      add_dependencies(tvb_cpp_docs tvb_cpp_generated_dfuns)
    endif()
  else()
    message(STATUS "TVB_CPP_BUILD_DOCS=ON, but neither 'doxygen' nor 'mrdocs' executable was found in PATH")
  endif()
endif()
